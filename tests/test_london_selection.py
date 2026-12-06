"""Synthetic partition/receipt contract tests; no real locked identity is opened."""

import hashlib
import json

import pytest

from ai.flame2023.london_protocol import LondonDataset
from ai.flame2023.london_selection import consume_locked_once, select
from tests.test_london_protocol import manifest


def write_json(path, data):
    path.write_text(json.dumps(data))
    return path


def protocol(tmp_path, *, regress_face=False):
    m = manifest(tmp_path)
    manifest_sha = hashlib.sha256(m.read_bytes()).hexdigest()
    plan = dict(
        validation_frozen=True,
        geometry_candidates=["baseline_13", "robust_51"],
        manifest_sha256=manifest_sha,
        archive_sha256="b" * 64,
        selection_policy=dict(
            baseline="baseline_13",
            required_nasal_improvement_fraction=0.05,
            maximum_non_nasal_regression_fraction=0.02,
            minimum_complete_subject_fraction=0.95,
            paired_bootstrap_resamples=2000,
            seed=1,
            incremental_nasal_gain_to_replace_robust_51=0.02,
            incremental_max_non_nasal_regression_fraction=0.02,
        ),
        fitting_source_sha256={},
    )
    plan_path = write_json(tmp_path / "plan.json", plan)
    reports = []
    integrity = {
        k: 0
        for k in [
            "collapsed_faces",
            "inverted_relative_to_reference",
            "invalid_vertex_normals",
            "nonmanifold_edges",
            "inconsistent_internal_edge_winding",
        ]
    }
    for split, count in [("development", 62), ("validation", 20)]:
        rows = []
        for i in range(count):
            candidates = {}
            for name, nose, face in [
                ("baseline_13", 0.1, 0.2),
                ("robust_51", 0.07, 0.25 if regress_face else 0.18),
            ]:
                candidates[name] = dict(
                    full_fit=dict(integrity=integrity),
                    holdouts={
                        r: dict(scores=dict(nose=[nose], non_nasal=[face]), integrity=integrity)
                        for r in ["front", "right_45", "left_45"]
                    },
                )
            rows.append(
                dict(
                    subject_id=f"{split}_{i}",
                    split=split,
                    roles=["front", "right_45", "left_45"],
                    candidates=candidates,
                )
            )
        reports.append(
            write_json(
                tmp_path / (split + ".json"),
                dict(
                    split=split,
                    expected_subjects=count,
                    subjects=rows,
                    failures=[],
                    manifest_sha256=manifest_sha,
                    archive_sha256="b" * 64,
                    candidates=["baseline_13", "robust_51"],
                    fit_config={"shape_prior": 0.0003},
                ),
            )
        )
    return m, plan_path, reports


def test_locked_receipt_is_single_use_and_subject_bound(tmp_path):
    m, plan, reports = protocol(tmp_path)
    selection = tmp_path / "selection.json"
    result = select(plan, [reports[0]], [reports[1]], selection)
    assert result["selected_candidate"] == "robust_51"
    receipt = tmp_path / "locked-once.json"
    permit = consume_locked_once(selection, receipt, m)
    dataset = LondonDataset(
        m,
        tmp_path / "never_opened_cache",
        tmp_path / "ledger.jsonl",
        split="locked_test",
        locked_permit=permit,
    )
    assert len(dataset.groups) == 20
    with pytest.raises(ValueError, match="subject_outside_permitted_split"):
        dataset.row("development_0", "front")
    assert not (tmp_path / "ledger.jsonl").exists()
    with pytest.raises(FileExistsError):
        consume_locked_once(selection, receipt, m)


def test_face_regression_blocks_test_release(tmp_path):
    _, plan, reports = protocol(tmp_path, regress_face=True)
    with pytest.raises(ValueError, match="no_reproducible"):
        select(plan, [reports[0]], [reports[1]], tmp_path / "selection.json")
    assert not (tmp_path / "selection.json").exists()


def test_incomplete_validation_cannot_release_test(tmp_path):
    _, plan, reports = protocol(tmp_path)
    report = json.loads(reports[1].read_text())
    report["subjects"].pop()
    write_json(reports[1], report)
    with pytest.raises(ValueError, match="complete_partition"):
        select(plan, [reports[0]], [reports[1]], tmp_path / "selection.json")


def test_changed_partition_report_cannot_release_test(tmp_path):
    m, plan, reports = protocol(tmp_path)
    selection = tmp_path / "selection.json"
    select(plan, [reports[0]], [reports[1]], selection)
    reports[0].write_text(reports[0].read_text() + " ")
    with pytest.raises(ValueError, match="selection_report_changed"):
        consume_locked_once(selection, tmp_path / "receipt.json", m)
    assert not (tmp_path / "receipt.json").exists()
