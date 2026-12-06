"""Private paired selection and single-use locked-test access protocol.

No model fitting occurs here. Scores are 2D observation consistency, not 3D truth.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ISSUANCE_TOKEN = object()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def merge_geometry_reports(paths, split, expected_subjects):
    subjects = {}
    bindings = []
    candidate_configs = {}
    for path in paths:
        path = Path(path)
        report = json.loads(path.read_text())
        if (
            report["split"] != split
            or report["expected_subjects"] != expected_subjects
            or len(report["subjects"]) != expected_subjects
            or report["failures"]
        ):
            raise ValueError("complete_partition_report_required")
        bindings.append(
            dict(
                path=str(path.resolve()),
                sha256=file_sha(path),
                manifest_sha256=report["manifest_sha256"],
                archive_sha256=report["archive_sha256"],
            )
        )
        for row in report["subjects"]:
            if row["split"] != split:
                raise ValueError("selection_identity_split_mismatch")
            dst = subjects.setdefault(row["subject_id"], dict(roles=row["roles"], candidates={}))
            if dst["roles"] != row["roles"]:
                raise ValueError("selection_view_policy_mismatch")
            for name, case in row["candidates"].items():
                if name in dst["candidates"]:
                    raise ValueError("duplicate_candidate_results")
                dst["candidates"][name] = case
        for name in report["candidates"]:
            candidate_configs[name] = report.get("candidate_fit_configs", {}).get(name, report["fit_config"])
    if len(subjects) != expected_subjects:
        raise ValueError("selection_subject_set_mismatch")
    if len({(r["manifest_sha256"], r["archive_sha256"]) for r in bindings}) != 1:
        raise ValueError("selection_source_binding_mismatch")
    return subjects, bindings, candidate_configs


def paired_metrics(subjects, candidates):
    rows = []
    excluded = []
    for sid, row in sorted(subjects.items()):
        cases = row["candidates"]
        if any(name not in cases for name in candidates):
            raise ValueError("selection_candidate_missing")
        common = set.intersection(*(set(cases[name]["holdouts"]) for name in candidates))
        required = {"front", "right_45", "left_45"}
        if not required <= common:
            excluded.append(dict(subject_id=sid, reason="missing_common_core_holdout"))
            continue
        values = {}
        for name in candidates:
            case = cases[name]
            if case.get("failures") or case.get("full_fit") is None:
                break
            integrity_keys = (
                "collapsed_faces",
                "inverted_relative_to_reference",
                "invalid_vertex_normals",
                "nonmanifold_edges",
                "inconsistent_internal_edge_winding",
            )
            full_integrity = case["full_fit"].get("integrity", {})
            if any(k not in full_integrity or full_integrity[k] for k in integrity_keys):
                break
            if any(
                any(
                    k not in case["holdouts"][role].get("integrity", {})
                    or case["holdouts"][role]["integrity"][k]
                    for k in integrity_keys
                )
                for role in common
            ):
                break
            per_region = {}
            for region in ["nose", "non_nasal"]:
                entries = [case["holdouts"][role]["scores"][region][0] for role in sorted(common)]
                if any(v is None or not np.isfinite(v) for v in entries):
                    break
                per_region[region] = float(np.mean(entries))
            if len(per_region) != 2:
                break
            values[name] = per_region
        if len(values) != len(candidates):
            excluded.append(dict(subject_id=sid, reason="failed_or_unmeasured_candidate_fold"))
            continue
        rows.append(dict(subject_id=sid, common_roles=sorted(common), metrics=values))
    return rows, excluded


def compare_paired(rows, candidate, baseline, *, resamples=2000, seed=20261206):
    result = {}
    rng = np.random.default_rng(seed)
    for region in ["nose", "non_nasal"]:
        a = np.array([r["metrics"][baseline][region] for r in rows])
        b = np.array([r["metrics"][candidate][region] for r in rows])
        if len(a) == 0 or np.mean(a) <= 0:
            raise ValueError("positive_paired_selection_denominator_required")
        indices = rng.integers(0, len(a), size=(resamples, len(a)))
        delta = (a[indices] - b[indices]).mean(1)
        result[region] = dict(
            baseline_mean=float(a.mean()),
            candidate_mean=float(b.mean()),
            improvement_fraction=float(1 - b.mean() / a.mean()),
            paired_absolute_gain_ci95=np.quantile(delta, [0.025, 0.975]).tolist(),
            subjects=len(a),
            regressed_subjects=int((b > a).sum()),
            regressed_over_two_percent_subjects=int((b > a * 1.02).sum()),
        )
    return result


def select(plan_path, development_reports, validation_reports, output):
    plan = json.loads(Path(plan_path).read_text())
    if not plan.get("validation_frozen"):
        raise ValueError("frozen_validation_plan_required")
    candidates = plan["geometry_candidates"]
    policy = plan["selection_policy"]
    dev, dev_bind, dev_cfg = merge_geometry_reports(development_reports, "development", 62)
    val, val_bind, val_cfg = merge_geometry_reports(validation_reports, "validation", 20)
    if set(dev) & set(val):
        raise ValueError("selection_identity_leakage")
    if dev_cfg != val_cfg:
        raise ValueError("selection_fit_configuration_mismatch")
    for binding in dev_bind + val_bind:
        if (
            binding["manifest_sha256"] != plan["manifest_sha256"]
            or binding["archive_sha256"] != plan["archive_sha256"]
        ):
            raise ValueError("selection_manifest_or_archive_changed")
    dev_rows, dev_excluded = paired_metrics(dev, candidates)
    val_rows, val_excluded = paired_metrics(val, candidates)
    if (
        len(dev_rows) < 62 * policy["minimum_complete_subject_fraction"]
        or len(val_rows) < 20 * policy["minimum_complete_subject_fraction"]
    ):
        raise ValueError("insufficient_common_partition_coverage")
    metrics = {}
    for name in candidates:
        metrics[name] = {
            split: compare_paired(
                rows,
                name,
                policy["baseline"],
                resamples=policy["paired_bootstrap_resamples"],
                seed=policy["seed"],
            )
            for split, rows in [("development", dev_rows), ("validation", val_rows)]
        }
    eligible = []
    for name in candidates:
        if name == policy["baseline"]:
            continue
        if all(
            metrics[name][split]["nose"]["improvement_fraction"]
            >= policy["required_nasal_improvement_fraction"]
            and metrics[name][split]["non_nasal"]["improvement_fraction"]
            >= -policy["maximum_non_nasal_regression_fraction"]
            and metrics[name][split]["nose"]["paired_absolute_gain_ci95"][0] > 0
            for split in ["development", "validation"]
        ):
            eligible.append(name)
    if not eligible:
        raise ValueError("no_reproducible_development_validation_improvement")
    selected = (
        "robust_51"
        if "robust_51" in eligible
        else min(eligible, key=lambda n: metrics[n]["validation"]["nose"]["candidate_mean"])
    )
    incremental = {}
    if selected == "robust_51":
        for name in eligible:
            if name == "robust_51":
                continue
            comparison = {
                split: compare_paired(
                    rows,
                    name,
                    "robust_51",
                    resamples=policy["paired_bootstrap_resamples"],
                    seed=policy["seed"],
                )
                for split, rows in [("development", dev_rows), ("validation", val_rows)]
            }
            incremental[name] = comparison
            if all(
                comparison[s]["nose"]["improvement_fraction"]
                >= policy["incremental_nasal_gain_to_replace_robust_51"]
                and comparison[s]["non_nasal"]["improvement_fraction"]
                >= -policy["incremental_max_non_nasal_regression_fraction"]
                for s in ["development", "validation"]
            ):
                if (
                    metrics[name]["validation"]["nose"]["candidate_mean"]
                    < metrics[selected]["validation"]["nose"]["candidate_mean"]
                ):
                    selected = name
    result = dict(
        status="frozen_for_single_locked_evaluation",
        selected_candidate=selected,
        locked_candidates=[policy["baseline"], selected],
        plan_path=str(Path(plan_path).resolve()),
        plan_sha256=file_sha(plan_path),
        manifest_sha256=plan["manifest_sha256"],
        archive_sha256=plan["archive_sha256"],
        candidate_fit_configs=dev_cfg,
        development_bindings=dev_bind,
        validation_bindings=val_bind,
        metrics=metrics,
        incremental_vs_robust=incremental,
        development_subject_metrics=dev_rows,
        validation_subject_metrics=val_rows,
        excluded=dict(development=dev_excluded, validation=val_excluded),
        fitting_source_sha256=plan["fitting_source_sha256"],
        production_allowed=False,
        ground_truth_3d=False,
        note="Selection uses 2D held-out consistency. No locked identity used. No clinical/anatomical acceptance or personal likeness claim.",
    )
    if output is not None:
        path = Path(output)
        with path.open("x") as f:
            json.dump(result, f, indent=2)
        path.chmod(0o600)
    return result


@dataclass(frozen=True)
class LockedTestPermit:
    selection_sha256: str
    manifest_sha256: str
    candidate_names: tuple
    candidate_fit_configs: dict
    receipt_path: str
    selected_candidate: str
    _token: object


def consume_locked_once(selection_path, receipt_path, manifest_path):
    selection = json.loads(Path(selection_path).read_text())
    if selection.get("status") != "frozen_for_single_locked_evaluation":
        raise ValueError("validated_frozen_selection_required")
    if (
        file_sha(selection["plan_path"]) != selection["plan_sha256"]
        or file_sha(manifest_path) != selection["manifest_sha256"]
    ):
        raise ValueError("locked_selection_source_binding_changed")
    for entry in selection["development_bindings"] + selection["validation_bindings"]:
        if file_sha(entry["path"]) != entry["sha256"]:
            raise ValueError("selection_report_changed")
    for path, digest in selection["fitting_source_sha256"].items():
        if file_sha(path) != digest:
            raise ValueError("frozen_fitting_implementation_changed")
    recomputed = select(
        selection["plan_path"],
        [row["path"] for row in selection["development_bindings"]],
        [row["path"] for row in selection["validation_bindings"]],
        None,
    )
    if recomputed != selection:
        raise ValueError("selection_proof_does_not_match_partition_reports")
    manifest = json.loads(Path(manifest_path).read_text())
    for split, field in (
        ("development", "development_subject_metrics"),
        ("validation", "validation_subject_metrics"),
    ):
        expected = {r["subject_id"] for r in manifest["files"] if r["split"] == split}
        actual = {r["subject_id"] for r in selection[field]}
        actual.update(r["subject_id"] for r in selection["excluded"][split])
        if actual != expected:
            raise ValueError("selection_subjects_do_not_match_manifest_partition")
    sha = file_sha(selection_path)
    receipt = dict(
        selection_sha256=sha,
        manifest_sha256=selection["manifest_sha256"],
        status="single_final_protocol_started",
        candidate_names=selection["locked_candidates"],
        selected_candidate=selection["selected_candidate"],
    )
    # Never overwrite, delete, or bypass this marker to retry a test run.
    fd = os.open(receipt_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(receipt, f, indent=2)
    return LockedTestPermit(
        sha,
        selection["manifest_sha256"],
        tuple(selection["locked_candidates"]),
        selection["candidate_fit_configs"],
        str(Path(receipt_path).resolve()),
        selection["selected_candidate"],
        _ISSUANCE_TOKEN,
    )


def validate_locked_permit(permit, manifest_path):
    if not isinstance(permit, LockedTestPermit) or permit._token is not _ISSUANCE_TOKEN:
        raise ValueError("locked_test_requires_sealed_selection_and_single_use_receipt")
    receipt = json.loads(Path(permit.receipt_path).read_text())
    if (
        receipt["selection_sha256"] != permit.selection_sha256
        or file_sha(manifest_path) != permit.manifest_sha256
    ):
        raise ValueError("locked_receipt_binding_changed")
    return permit
