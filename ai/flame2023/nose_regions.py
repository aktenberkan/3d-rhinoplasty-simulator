"""Only reviewed FLAME-specific topology masks, expanded through explicit UV seam copies."""

import json
from pathlib import Path

import numpy as np

from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity

from .asset_loader import sha256_file

ANATOMY = ("nasion", "pronasale", "subnasale", "alare_left", "alare_right", "columella")


def bind_reviewed_regions(document_path, weights_path, model_sha256, source, vertices, faces):
    document = json.loads(Path(document_path).read_text())
    if document.get("model_sha256") != model_sha256:
        raise ValueError("nose_regions_model_hash_mismatch")
    if (
        document.get("review_status") != "approved"
        or document.get("production_allowed") is False
        or not document.get("reviewer")
        or not document.get("protocol_version")
    ):
        raise ValueError("nose_regions_review_required")
    if document.get("weights_sha256") != sha256_file(weights_path):
        raise ValueError("nose_weights_hash_mismatch")
    source = np.asarray(source)
    with np.load(weights_path, allow_pickle=False) as file:
        if set(file.files) != set(MASK_NAMES):
            raise ValueError("five reviewed masks required")
        weights = {name: file[name][source] for name in MASK_NAMES}
    indices = {name: int(document["landmark_vertices"][name]) for name in ANATOMY}
    n = int(source.max()) + 1
    if any(i < 0 or i >= n for i in indices.values()):
        raise ValueError("invalid anatomical vertex")
    occurrences = {i: np.flatnonzero(source == i) for i in range(n)}
    pairs = []
    for left, right in document["width_pairs"]:
        if left not in occurrences or right not in occurrences:
            raise ValueError("invalid width pair")
        a, b = occurrences[left], occurrences[right]
        if len(a) != len(b):
            raise ValueError("UV seam multiplicity differs across reviewed mirror pair")
        pairs.extend(zip(a.tolist(), b.tolist()))
    fixed = np.asarray(document.get("width_fixed_vertices", []))
    if fixed.ndim == 1 and fixed.size == 0:
        fixed = np.empty(0, dtype=np.int64)
    if (
        fixed.ndim != 1
        or fixed.dtype.kind not in "iu"
        or (fixed.size and (fixed.min() < 0 or fixed.max() >= n))
    ):
        raise ValueError("invalid original width-fixed vertices")
    if len(np.unique(fixed)) != len(fixed):
        raise ValueError("original width-fixed vertices must be unique")
    expanded_fixed = (
        np.concatenate([occurrences[int(i)] for i in fixed]) if len(fixed) else np.empty(0, dtype=np.int64)
    )
    mapped = {name: int(occurrences[i][0]) for name, i in indices.items()}
    pivot = vertices[mapped["subnasale"]]
    vh, th = mesh_identity(vertices, faces)
    masks = RegionMasks(
        vertices,
        faces,
        weights,
        pivot=pivot,
        centerline_x=document["centerline_x"],
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=np.asarray(pairs, dtype=int).reshape(-1, 2),
        width_fixed_vertices=expanded_fixed,
    )
    if any(not np.any(masks[name]) for name in MASK_NAMES):
        raise ValueError("empty reviewed mask")
    return masks, mapped
