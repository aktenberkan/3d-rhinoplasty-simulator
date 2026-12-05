"""Geometry integrity without claiming global collision or clinical validity."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from geometry.nose_regions import mesh_arrays


def mesh_integrity(vertices, faces, reference=None):
    v, f = mesh_arrays(vertices, faces)
    t = v[f]
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    inverted = None
    if reference is not None:
        original, _ = mesh_arrays(reference, f)
        if original.shape != v.shape:
            raise ValueError("reference vertex shape mismatch")
        r = original[f]
        old = np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0])
        inverted = int((np.einsum("ij,ij->i", old, cross) <= 0).sum())
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    undirected, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    orientation = np.bincount(inverse, weights=np.where(edges[:, 0] < edges[:, 1], 1.0, -1.0))
    adjacency = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))).tocsr()
    component_count, _ = connected_components(adjacency, directed=False)
    normal = np.zeros_like(v, dtype=float)
    for corner in range(3):
        np.add.at(normal, f[:, corner], cross)
    lengths = np.linalg.norm(normal, axis=1)
    return dict(
        collapsed_faces=int((area <= 1e-14).sum()),
        inverted_relative_to_reference=inverted,
        minimum_triangle_area=float(area.min()),
        index_connected_components=int(component_count),
        boundary_edges=int((counts == 1).sum()),
        nonmanifold_edges=int((counts > 2).sum()),
        inconsistent_internal_edge_winding=int(((counts == 2) & (np.abs(orientation) > 0)).sum()),
        unreferenced_vertices=int(len(v) - len(np.unique(f))),
        invalid_vertex_normals=int((~np.isfinite(lengths) | (lengths <= 1e-15)).sum()),
        self_intersections="not_measured",
        topology_note="Counts refer to supplied indices; explicit UV seam copies split index connectivity.",
    )
