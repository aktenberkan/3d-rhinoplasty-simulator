"""Private multi-subject London geometry benchmark using existing archive and cache.

Uses shared identity, per-view nuisance training, one common rigid neutral holdout
alignment, and identical common accepted roles across candidates. No 3D truth claim.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from ai.flame2023.asset_loader import load_asset, sha256_file
from ai.flame2023.cameras import project
from ai.flame2023.fitting import fit
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.london_protocol import ROLES, LondonDataset
from ai.flame2023.model import FlameModel
from ai.flame2023.observations import manual_observation
from ai.flame2023.parameters import SubjectParameters
from ai.flame2023.preview_adapter import (
    DEFAULT_DENSE_PREVIEW_MAPPING,
    DEFAULT_PREVIEW_MAPPING,
    estimate_preview_visibility,
    preview_fit_config,
    preview_landmark_weights,
)
from ai.flame2023.preview_cameras import fit_preview_staged_nasal
from ai.flame2023.preview_evaluation import align_holdout, regional_scores, view_local_normalizer
from ai.flame2023.provenance import code_provenance, runtime_provenance
from ai.flame2023.validation import mesh_integrity
from scripts.inspect_london_face_set import private_output, verify_manifest_archive

CANDIDATES = ("baseline_13", "robust_51", "nasal_region_51")


def tensor(value):
    return torch.tensor(np.asarray(value), dtype=torch.float32)


def compact_fit(report):
    return {k: v for k, v in report.items() if k != "loss_history"}


def mean_valid(values):
    values = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.mean(values)) if values else None


def aggregate(subjects, candidates=CANDIDATES):
    result = {}
    for name in candidates:
        selected = [s["candidates"][name] for s in subjects if name in s.get("candidates", {})]
        result[name] = dict(
            subjects=len(selected),
            nose_nme=mean_valid(
                [mean_valid([f["scores"]["nose"][0] for f in row["holdouts"].values()]) for row in selected]
            ),
            non_nasal_nme=mean_valid(
                [
                    mean_valid([f["scores"]["non_nasal"][0] for f in row["holdouts"].values()])
                    for row in selected
                ]
            ),
            by_role={
                role: {
                    region: mean_valid(
                        [
                            row["holdouts"][role]["scores"][region][0]
                            for row in selected
                            if role in row["holdouts"]
                        ]
                    )
                    for region in ("nose", "non_nasal", "eye", "cheek", "jaw", "ear_boundary")
                }
                for role in ROLES
            },
        )
    return result


def run(
    manifest,
    cache,
    output,
    *,
    split="development",
    subjects=None,
    manual_annotations=None,
    candidate_names=CANDIDATES,
    config_overrides=None,
    fit_config=None,
    locked_permit=None,
):
    if split == "locked_test":
        from ai.flame2023.london_selection import validate_locked_permit

        validate_locked_permit(locked_permit, manifest)
    root = private_output(Path(output))
    root.mkdir(mode=0o700, exist_ok=False)
    torch.set_num_threads(1)
    data = LondonDataset(
        manifest, cache, root / "access_ledger.jsonl", split=split, locked_permit=locked_permit
    )
    verify_manifest_archive(data.manifest)
    selected = sorted(data.groups) if subjects is None else subjects
    if not set(selected) <= data.groups.keys():
        raise ValueError("subject_outside_permitted_split")
    arrays, asset = load_asset()
    model = FlameModel(
        arrays,
        identity_components=asset["identity_components"],
        basis_layout_source=asset["basis_layout_source"],
    )
    maps = {
        name: SurfaceLandmarks(
            json.loads(Path(path).read_text()), arrays["f"], asset["weights_sha256"], allow_unverified=True
        )
        for name, path in [("13", DEFAULT_PREVIEW_MAPPING), ("51", DEFAULT_DENSE_PREVIEW_MAPPING)]
    }
    cfg = fit_config or preview_fit_config()
    config_overrides = config_overrides or {}
    candidates = tuple(candidate_names)
    if not candidates or not set(candidates) <= {*CANDIDATES, "robust_shape_low", "robust_shape_high"}:
        raise ValueError("unknown_london_candidate")
    candidate_configs = {name: replace(cfg, **config_overrides.get(name, {})) for name in candidates}
    if split == "locked_test":
        if candidates != locked_permit.candidate_names or any(
            asdict(candidate_configs[name]) != locked_permit.candidate_fit_configs[name]
            for name in candidates
        ):
            raise ValueError("locked_candidate_configuration_must_equal_sealed_selection")
    report = dict(
        protocol="london-split-guarded-v1",
        split=split,
        expected_subjects=len(selected),
        subjects=[],
        failures=[],
        candidates=list(candidates),
        candidate_fit_configs={name: asdict(candidate_configs[name]) for name in candidates},
        fit_config=asdict(cfg),
        holdout_policy="leave one accepted view out; shared training identity; common dense binary-visible rigid root-pose/weak camera alignment only; neutral expression/jaw/neck/gaze; per-view IOD or profile crop width",
        manifest_sha256=sha256_file(manifest),
        archive_sha256=data.manifest["archive_sha256"],
        mapping_sha256={
            "13": sha256_file(DEFAULT_PREVIEW_MAPPING),
            "51": sha256_file(DEFAULT_DENSE_PREVIEW_MAPPING),
        },
        code=code_provenance(),
        runtime=runtime_provenance(),
        asset=asset,
        production_allowed=False,
        ground_truth_3d=False,
        observation_reference="MediaPipe 2D observations, unreviewed correspondences; not independent 3D or anatomical truth",
        detection_coverage={
            r: dict(total=0, single_face=0, valid=0, accepted=0, geometry_usable=0, issues={}) for r in ROLES
        },
    )
    started = time.perf_counter()

    def persist():
        report["aggregate"] = aggregate(report["subjects"], candidates)
        report["elapsed_seconds"] = time.perf_counter() - started
        (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    for index, sid in enumerate(selected):
        observations = {}
        views = {}
        view_states = {}
        manual_document = None
        if manual_annotations:
            manual_path = Path(manual_annotations) / (sid + ".nose-2d.v2.json")
            if manual_path.is_file():
                manual_document = json.loads(manual_path.read_text())
        for role in ROLES:
            obs = data.observation(sid, role)
            coverage = report["detection_coverage"][role]
            coverage["total"] += 1
            coverage["single_face"] += obs.get("face_count") == 1
            coverage["valid"] += bool(obs.get("valid"))
            accepted = bool(obs.get("valid")) and not obs.get("problems")
            coverage["accepted"] += accepted
            for issue in obs.get("problems", []):
                coverage["issues"][issue] = coverage["issues"].get(issue, 0) + 1
            view_states[role] = dict(
                detected=bool(obs.get("valid")),
                accepted=accepted,
                issues=obs.get("problems", []),
                yaw_deg=obs.get("yaw_deg"),
            )
            has_manual = manual_document is not None and role in manual_document.get("views", {})
            if not accepted and not has_manual:
                continue
            # Verify exact source bytes without changing or re-decoding the original archive.
            data.payload(sid, role)
            if has_manual:
                if split != "development":
                    raise ValueError("manual_annotation_experiment_development_only")
                manual = {
                    k: manual_observation(
                        manual_document, data.row(sid, role), mapping, (1350, 1350, 3), allow_unverified=True
                    )
                    for k, mapping in maps.items()
                }
                visible = {k: row["visible"] for k, row in manual.items()}
                selected_targets = {k: row["target"] for k, row in manual.items()}
                normalizer = manual["51"]["normalizer"]
                source = manual["51"]["normalizer_source"]
                yaw = manual["51"]["yaw_deg"]
                view_states[role]["fit_observation_source"] = "manual_2d_unverified_agent_annotation"
            else:
                xy = np.asarray(obs["landmarks"])[:, :2] / 1350
                normalizer, source = view_local_normalizer(xy, obs["yaw_deg"], obs["crop_size"][0] / 1350)
                visible = {
                    k: estimate_preview_visibility(model, mapping, xy, obs["yaw_deg"])
                    for k, mapping in maps.items()
                }
                selected_targets = {k: xy[mapping.detector_indices] for k, mapping in maps.items()}
                yaw = obs["yaw_deg"]
                view_states[role]["fit_observation_source"] = "mediapipe_2d_unreviewed"
            usable = all((v > 0).sum() >= 4 and (v[~maps[k].nose] > 0).sum() >= 3 for k, v in visible.items())
            view_states[role].update(
                geometry_usable=bool(usable),
                visible_observations={k: int((v > 0).sum()) for k, v in visible.items()},
            )
            if not usable:
                continue
            coverage["geometry_usable"] += 1
            observations[role] = obs
            views[role] = dict(
                targets=selected_targets,
                visible=visible,
                normalizer=normalizer,
                normalizer_source=source,
                yaw=yaw,
            )
        roles = [r for r in ROLES if r in views]
        if len(roles) < 3:
            report["failures"].append(
                dict(subject_id=sid, reason="fewer_than_three_common_usable_views", views=view_states)
            )
            persist()
            continue
        subject = dict(subject_id=sid, split=split, roles=roles, views=view_states, candidates={})
        dest = root / sid
        dest.mkdir(mode=0o700)
        dense = maps["51"]
        dense_target = tensor([views[r]["targets"]["51"] for r in roles])
        dense_vis = tensor([views[r]["visible"]["51"] for r in roles])
        norms = tensor([views[r]["normalizer"] for r in roles])
        yaws = [views[r]["yaw"] for r in roles]
        robust_base_folds = {}
        for name in candidates:
            candidate_cfg = candidate_configs[name]
            mapping = maps["13" if name == "baseline_13" else "51"]
            key = "13" if name == "baseline_13" else "51"
            targets = tensor([views[r]["targets"][key] for r in roles])
            vis = preview_landmark_weights(
                tensor([views[r]["visible"][key] for r in roles]),
                mapping.names,
                "phase2_experiment_e_robust_51pt",
            )
            candidate = dict(holdouts={}, full_fit=None)
            for fold in [-1, *range(len(roles))]:
                train = list(range(len(roles))) if fold < 0 else [i for i in range(len(roles)) if i != fold]
                t = time.perf_counter()
                try:
                    if name == "nasal_region_51" and fold in robust_base_folds:
                        state, fit_report = robust_base_folds[fold]
                        params = SubjectParameters(model, len(train))
                        params.load_state_dict(state)
                    else:
                        params, fit_report = fit(
                            model,
                            mapping,
                            targets[train],
                            vis[train],
                            norms[train],
                            yaw_degrees=[yaws[i] for i in train],
                            config=candidate_cfg,
                            nose_aware=False,
                        )
                        if name == "robust_51":
                            robust_base_folds[fold] = (
                                {k: v.detach().clone() for k, v in params.state_dict().items()},
                                fit_report,
                            )
                    region_report = None
                    if name == "nasal_region_51":
                        params, region_report = fit_preview_staged_nasal(
                            model,
                            mapping,
                            params,
                            targets[train],
                            vis[train],
                            norms[train],
                            candidate_cfg,
                            project_fn=lambda pts, p: project(pts, p.log_scale, p.translation),
                        )
                    fold_name = "full" if fold < 0 else roles[fold]
                    np.savez_compressed(
                        dest / f"{name}_{fold_name}.npz",
                        **{k: v.detach().numpy() for k, v in params.state_dict().items()},
                    )
                    with torch.no_grad():
                        canonical = model(
                            params.identity,
                            torch.zeros_like(params.expression[:1]),
                            torch.zeros_like(params.pose[:1]),
                        )[0].numpy()
                    integrity = mesh_integrity(canonical, arrays["f"], arrays["v_template"])
                    if fold < 0:
                        candidate["full_fit"] = dict(
                            fit=compact_fit(fit_report),
                            region_refinement=region_report,
                            integrity=integrity,
                            seconds=time.perf_counter() - t,
                            pose_yaw_deg=(params.pose[:, 0, 1].detach() * 180 / torch.pi).tolist(),
                            observed_yaw_deg=yaws,
                        )
                    else:
                        held = align_holdout(
                            model,
                            dense,
                            params.identity,
                            dense_target[fold : fold + 1],
                            dense_vis[fold : fold + 1],
                            norms[fold : fold + 1],
                            yaws[fold],
                        )
                        with torch.no_grad():
                            pred = project(
                                dense(model(held.identity, held.expression, held.pose)),
                                held.log_scale,
                                held.translation,
                            )
                        scores = regional_scores(
                            pred,
                            dense_target[fold : fold + 1],
                            dense_vis[fold : fold + 1],
                            norms[fold : fold + 1],
                            dense,
                        )
                        np.savez_compressed(
                            dest / f"{name}_{fold_name}_held_camera.npz",
                            **{k: v.detach().numpy() for k, v in held.state_dict().items()},
                        )
                        candidate["holdouts"][roles[fold]] = dict(
                            scores=scores,
                            train_roles=[roles[i] for i in train],
                            normalizer=float(norms[fold]),
                            normalizer_source=views[roles[fold]]["normalizer_source"],
                            detector_yaw_deg=yaws[fold],
                            fitted_rigid_yaw_deg=float(held.pose[0, 0, 1] * 180 / torch.pi),
                            integrity=integrity,
                            region_refinement=region_report,
                            seconds=time.perf_counter() - t,
                        )
                except (ValueError, RuntimeError) as exc:
                    candidate.setdefault("failures", []).append(
                        dict(fold="full" if fold < 0 else roles[fold], reason=str(exc))
                    )
            subject["candidates"][name] = candidate
        report["subjects"].append(subject)
        persist()
        print(
            f"{split} {index + 1}/{len(selected)} completed; seconds={time.perf_counter() - started:.1f}",
            flush=True,
        )
    persist()
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["development", "validation"], default="development")
    p.add_argument("--subject", action="append")
    p.add_argument("--manual-annotations")
    a = p.parse_args()
    run(
        a.manifest,
        a.cache,
        a.output,
        split=a.split,
        subjects=a.subject,
        manual_annotations=a.manual_annotations,
    )
