"""Explicit curved-midline anchors preserve asymmetric baseline geometry."""

import numpy as np
import pytest

from geometry.deform import apply_nose_modifications_with_report
from geometry.nose_regions import RegionMasks, mesh_identity


def fixed_case(geometry_case):
    vertices, faces, masks, parameters = geometry_case
    vertices = vertices.copy()
    vertices[10, 0] = 0.17
    weights = {name: value.copy() for name, value in masks.items()}
    weights["tip"][10] = 0.3
    vh, th = mesh_identity(vertices, faces)
    kwargs = dict(
        pivot=masks.pivot, centerline_x=0, vertex_order_hash=vh, topology_id=th, width_pairs=masks.width_pairs
    )
    return vertices, faces, weights, parameters, kwargs


def test_curved_midline_is_not_flattened_and_other_tools_still_move_it(geometry_case):
    vertices, faces, weights, p, kwargs = fixed_case(geometry_case)
    with pytest.raises(ValueError, match="cover active lateral"):
        RegionMasks(vertices, faces, weights, **kwargs)
    supplied = np.array([10])
    masks = RegionMasks(vertices, faces, weights, width_fixed_vertices=supplied, **kwargs)
    supplied[0] = 0
    assert masks.width_fixed_vertices.tolist() == [10] and not masks.width_fixed_vertices.flags.writeable
    original = vertices.copy()
    p["tip_width_mm"] = 0.5
    moved, _ = apply_nose_modifications_with_report(vertices, faces, masks, p, 0.1)
    assert moved[10, 0] == vertices[10, 0] == 0.17
    assert np.any(moved[:4, 0] != vertices[:4, 0])
    p["tip_width_mm"] = 0
    p["tip_projection_mm"] = 0.5
    projected, _ = apply_nose_modifications_with_report(vertices, faces, masks, p, 0.1)
    assert projected[10, 0] == 0.17 and projected[10, 2] > vertices[10, 2]
    np.testing.assert_array_equal(vertices, original)


@pytest.mark.parametrize("fixed", [[1], [10, 10], [99], [-1], [10.0], [[10]], [[]]])
def test_invalid_or_paired_width_anchors_are_rejected(geometry_case, fixed):
    vertices, faces, weights, _, kwargs = fixed_case(geometry_case)
    with pytest.raises(ValueError):
        RegionMasks(vertices, faces, weights, width_fixed_vertices=fixed, **kwargs)
