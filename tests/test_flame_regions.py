"""Synthetic binding, review gates and bounded optional residuals."""

# ruff: noqa: E402 -- torch is an optional test dependency
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ai.flame2023.asset_loader import sha256_file
from ai.flame2023.mesh_export import export_checked
from ai.flame2023.nose_regions import ANATOMY, bind_reviewed_regions
from ai.flame2023.residual import BoundedResidual, residual_regularization
from geometry.export import load_editable_glb
from geometry.nose_regions import mesh_identity


def test_reviewed_masks_bind_only_to_final_reloaded_buffers(geometry_case, tmp_path):
    v, f, masks, _ = geometry_case
    f = np.vstack((f, [[6, 0, 2], [7, 3, 1]]))
    # This fixture's pivot is an explicit synthetic anatomical reference, not a real FLAME claim.
    weights = {k: np.array(values) for k, values in masks.items()}
    weights_path = tmp_path / "weights.npz"
    np.savez(weights_path, **weights)
    uv = np.column_stack((np.linspace(0.1, 0.9, len(v)), np.full(len(v), 0.5)))
    path = tmp_path / "fixture.glb"
    export_checked(path, v, f, uv, np.full((8, 8, 3), 140, np.uint8))
    _, mesh = load_editable_glb(path)
    doc = dict(
        model_sha256="synthetic",
        review_status="approved",
        reviewer="fixture",
        protocol_version="synthetic-v1",
        weights_sha256=sha256_file(weights_path),
        centerline_x=0,
        width_pairs=masks.width_pairs.tolist(),
        landmark_vertices=dict(zip(ANATOMY, [4, 0, 10, 7, 6, 5])),
    )
    mapping = tmp_path / "regions.json"
    mapping.write_text(json.dumps(doc))
    bound, landmarks = bind_reviewed_regions(
        mapping, weights_path, "synthetic", np.arange(len(v)), mesh.vertices, mesh.faces
    )
    assert (bound.vertex_order_hash, bound.topology_id) == mesh_identity(mesh.vertices, mesh.faces)
    assert bound.width_symmetry_verified and landmarks["subnasale"] == 10
    assert all(
        np.isfinite(bound[k]).all() and ((bound[k] >= 0) & (bound[k] <= 1)).all() and bound[k].any()
        for k in bound
    )
    doc["review_status"] = "unverified"
    mapping.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="review_required"):
        bind_reviewed_regions(
            mapping, weights_path, "synthetic", np.arange(len(v)), mesh.vertices, mesh.faces
        )
    doc["review_status"] = "approved"
    doc["model_sha256"] = "wrong"
    mapping.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="hash_mismatch"):
        bind_reviewed_regions(
            mapping, weights_path, "synthetic", np.arange(len(v)), mesh.vertices, mesh.faces
        )


def test_residual_zero_outside_fixed_roi_and_bounded_norm():
    model = BoundedResidual(4, [0, 0.25, 1, 0], 0.1)
    features = torch.ones(2, 4)
    assert torch.count_nonzero(model(features)) == 0
    with torch.no_grad():
        model.linear.bias.fill_(20)
    delta = model(features)
    assert torch.count_nonzero(delta[:, [0, 3]]) == 0
    assert torch.linalg.vector_norm(delta, dim=-1).max() <= 0.1 + 1e-7
    penalties = residual_regularization(delta, torch.tensor([[0, 1], [1, 2], [2, 3]]))
    assert all(torch.isfinite(p) for p in penalties.values())


def test_width_fixed_original_indices_expand_to_every_uv_copy(geometry_case, tmp_path):
    v, f, masks, _ = geometry_case
    v = v.copy()
    v[10, 0] = 0.17  # curved synthetic midline; never flatten the baseline
    weights = {k: a.copy() for k, a in masks.items()}
    weights["tip"][10] = 0.3
    weights_path = tmp_path / "weights.npz"
    np.savez(weights_path, **weights)
    source = np.tile(np.arange(len(v)), 2)
    final_v, final_f = v[source], np.vstack([f, f + len(v)])
    doc = dict(
        model_sha256="synthetic",
        review_status="approved",
        reviewer="synthetic_fixture",
        protocol_version="synthetic-v1",
        weights_sha256=sha256_file(weights_path),
        centerline_x=0,
        width_pairs=masks.width_pairs.tolist(),
        width_fixed_vertices=[10],
        landmark_vertices=dict(zip(ANATOMY, [4, 0, 8, 7, 6, 5])),
    )
    path = tmp_path / "regions.json"
    path.write_text(json.dumps(doc))
    bound, _ = bind_reviewed_regions(path, weights_path, "synthetic", source, final_v, final_f)
    assert bound.width_fixed_vertices.tolist() == [10, 21]
    assert len(bound.width_pairs) == 2 * len(masks.width_pairs)
    doc["width_fixed_vertices"] = [[]]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="width-fixed"):
        bind_reviewed_regions(path, weights_path, "synthetic", source, final_v, final_f)
