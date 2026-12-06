import json

import pytest

from ai.flame2023.london_protocol import ROLES, LondonDataset


def manifest(tmp_path):
    rows = []
    for split, count in [("development", 62), ("validation", 20), ("locked_test", 20)]:
        for i in range(count):
            for role in ROLES:
                rows.append(dict(subject_id=f"{split}_{i}", split=split, view=role, image_sha256="a" * 64))
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(dict(files=rows, archive_sha256="b" * 64)))
    return path


def test_development_access_never_opens_validation_or_locked_cache(tmp_path):
    d = LondonDataset(manifest(tmp_path), tmp_path / "nonexistent_cache", tmp_path / "ledger.jsonl")
    assert len(d.groups) == 62
    for sid in ["validation_0", "locked_test_0"]:
        with pytest.raises(ValueError, match="subject_outside_permitted_split"):
            d.observation(sid, "front")
        with pytest.raises(ValueError, match="subject_outside_permitted_split"):
            d.payload(sid, "front")
    assert not (tmp_path / "ledger.jsonl").exists()


def test_locked_access_not_enabled_before_selection_seal(tmp_path):
    with pytest.raises(ValueError, match="locked_test_requires"):
        LondonDataset(manifest(tmp_path), tmp_path / "cache", tmp_path / "ledger.jsonl", split="locked_test")


def test_identity_split_leakage_fails_before_cache_access(tmp_path):
    path = manifest(tmp_path)
    doc = json.loads(path.read_text())
    doc["files"][0]["split"] = "validation"
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="identity_partition"):
        LondonDataset(path, tmp_path / "cache", tmp_path / "ledger.jsonl")


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf"), 1.1, True])
def test_detector_confidence_settings_are_finite_and_explicit(value):
    from ai.flame2023.detection import FaceDetector

    with pytest.raises(ValueError, match="detector_confidence_must_be_in_0_1"):
        FaceDetector("/nonexistent.task", min_presence_confidence=value)
