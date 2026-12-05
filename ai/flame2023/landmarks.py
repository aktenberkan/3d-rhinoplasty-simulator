"""Reviewed 2D-detector ↔ FLAME surface mapping; never infer vertex IDs."""

from __future__ import annotations

import json

import numpy as np
import torch


class SurfaceLandmarks:
    def __init__(self, document, faces, model_sha256, *, allow_unverified=False):
        if document.get("model_sha256") != model_sha256:
            raise ValueError("landmark_model_hash_mismatch")
        if not allow_unverified and (
            document.get("review_status") != "approved"
            or not document.get("reviewer")
            or not document.get("protocol_version")
        ):
            raise ValueError("landmark_review_required")
        rows = document.get("points", [])
        self.experimental_unverified = not (
            document.get("review_status") == "approved"
            and document.get("reviewer")
            and document.get("protocol_version")
            and all(point.get("review_status", "approved") == "approved" for point in rows)
        )
        if not allow_unverified and any(p.get("review_status", "approved") != "approved" for p in rows):
            raise ValueError("per_point_landmark_review_required")
        if len(rows) < 6:
            raise ValueError("at least six reviewed correspondences required")
        indices = np.asarray([p["face_index"] for p in rows])
        bary = np.asarray([p["barycentric"] for p in rows], dtype=float)
        if indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(faces):
            raise ValueError("invalid landmark face indices")
        if (
            bary.shape != (len(rows), 3)
            or not np.isfinite(bary).all()
            or (bary < 0).any()
            or not np.allclose(bary.sum(1), 1)
        ):
            raise ValueError("invalid barycentric coordinates")
        self.triangles = np.asarray(faces)[indices]
        self.barycentric = bary
        self.detector_indices = np.asarray([p["detector_index"] for p in rows])
        if (
            self.detector_indices.dtype.kind not in "iu"
            or self.detector_indices.min() < 0
            or self.detector_indices.max() >= 478
        ):
            raise ValueError("invalid detector index")
        self.names = [p["name"] for p in rows]
        if len(set(self.names)) != len(rows):
            raise ValueError("duplicate anatomical landmark names")
        self.nose = np.asarray([p.get("region") == "nose" for p in rows])
        self.document = document

    def __call__(self, vertices):
        ids = torch.as_tensor(self.triangles, dtype=torch.long, device=vertices.device)
        bary = torch.as_tensor(self.barycentric, dtype=vertices.dtype, device=vertices.device)
        return (vertices[:, ids] * bary[None, :, :, None]).sum(-2)

    @classmethod
    def load(cls, path, faces, model_sha256):
        with open(path) as stream:
            return cls(json.load(stream), faces, model_sha256)
