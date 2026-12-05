"""Geometry integrity without claiming global collision or clinical validity."""

import numpy as np


def mesh_integrity(vertices, faces, reference=None):
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if not np.isfinite(v).all():
        raise ValueError("nonfinite_mesh")
    t = v[f]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    collapsed = int((area <= 1e-14).sum())
    inverted = None
    if reference is not None:
        r = np.asarray(reference)[f]
        old = np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0])
        inverted = int((np.einsum("ij,ij->i", old, cross) <= 0).sum())
    return dict(
        collapsed_faces=collapsed,
        inverted_relative_to_reference=inverted,
        minimum_triangle_area=float(area.min()),
        self_intersections="not_measured",
    )
