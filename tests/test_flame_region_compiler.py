"""Synthetic topology tests: numerical consistency grants no anatomy approval."""

import json

import numpy as np
import pytest

from ai.flame2023.nose_regions import bind_reviewed_regions
from ai.flame2023.region_compiler import compile_candidates, verify_local_mirror


def synthetic_candidate():
    v = np.array(
        [
            [0.01, 2, 0],
            [0.02, 0, 1],
            [0.01, -1, 0],
            [0.02, -0.5, 0.5],
            [1, -0.5, 0],
            [-1, -0.5, 0],
            [0.3, 1, 0.5],
            [-0.3, 1, 0.5],
            [0.3, 0, 0.9],
            [-0.3, 0, 0.9],
            [0.01, 1, 0.5],
            [1, 2, -0.3],
            [-1, 2, -0.3],
            [0.01, 0, -0.5],
        ]
    )
    mirror = np.array([0, 1, 2, 3, 5, 4, 7, 6, 9, 8, 10, 12, 11, 13])
    half = np.array(
        [
            [0, 11, 6],
            [0, 6, 10],
            [10, 6, 8],
            [10, 8, 1],
            [1, 8, 3],
            [3, 8, 4],
            [3, 4, 2],
            [4, 11, 13],
            [2, 4, 13],
            [0, 13, 11],
        ]
    )
    f = np.vstack([half, mirror[half[:, ::-1]]])
    raw = {name: np.zeros(len(v)) for name in ("dorsal_hump", "tip", "bridge", "alar_left", "alar_right")}
    raw["tip"][[1, 3, 4, 5, 6, 7, 8, 9]] = 1
    raw["bridge"][[0, 1, 6, 7, 10]] = 1
    raw["dorsal_hump"][[6, 7, 10]] = 1
    raw["alar_left"][4] = 1
    raw["alar_right"][5] = 0.8
    lm = dict(nasion=0, pronasale=1, subnasale=2, columella=3, alare_left=4, alare_right=5)
    return v, f, raw, lm, mirror


def test_compiled_weights_preserve_geometry_and_require_human_review(tmp_path):
    v, f, raw, lm, _ = synthetic_candidate()
    before = v.copy()
    masks, doc = compile_candidates(v, f, raw, lm)
    np.testing.assert_array_equal(v, before)
    assert masks.width_symmetry_verified and doc["numeric_contract_valid"]
    assert doc["review_status"] == "unverified" and not doc["production_allowed"]
    assert not doc["anatomical_correspondence_verified"] and doc["mm_to_world"] is None
    assert not np.any(masks["tip"] * masks["bridge"])
    assert not np.any(masks["tip"] * (masks["alar_left"] + masks["alar_right"]))
    assert masks["tip"][lm["subnasale"]] == 0
    assert masks["tip"][1] > 0 and 1 in masks.width_fixed_vertices
    a, b = masks.width_pairs.T
    np.testing.assert_array_equal(masks["alar_left"][a], masks["alar_right"][b])
    path = tmp_path / "candidate.json"
    doc["model_sha256"] = "synthetic"
    path.write_text(json.dumps(doc))
    # Review is checked before reading any weights: no candidate-mode production bypass.
    with pytest.raises(ValueError, match="review_required"):
        bind_reviewed_regions(path, tmp_path / "absent.npz", "synthetic", np.arange(len(v)), v, f)

    doc.update(review_status="approved", reviewer="synthetic_test")
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="review_required"):
        bind_reviewed_regions(path, tmp_path / "absent.npz", "synthetic", np.arange(len(v)), v, f)


def test_oriented_topology_requires_winding_and_every_active_star():
    v, f, _, _, mirror = synthetic_candidate()
    assert verify_local_mirror(f, mirror, np.ones(len(v), bool)) == len(f)
    damaged = f.copy()
    damaged[0] = damaged[0][::-1]
    with pytest.raises(ValueError, match="topology mismatch"):
        verify_local_mirror(damaged, mirror, np.ones(len(v), bool))


@pytest.mark.parametrize("damage", ["nan", "empty", "index", "duplicate"])
def test_invalid_candidates_fail_closed(damage):
    v, f, raw, lm, _ = synthetic_candidate()
    if damage == "nan":
        raw["tip"][0] = np.nan
    elif damage == "empty":
        raw["bridge"][:] = 0
    elif damage == "index":
        lm["pronasale"] = 0.5
    else:
        lm["pronasale"] = lm["nasion"]
    with pytest.raises(ValueError):
        compile_candidates(v, f, raw, lm)
