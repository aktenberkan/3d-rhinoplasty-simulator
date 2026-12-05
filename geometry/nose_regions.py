"""Masks bound to the exact baseline buffers; no anatomical correspondence is inferred."""

from collections.abc import Mapping
from hashlib import sha256

import numpy as np

MASK_NAMES = ("dorsal_hump", "tip", "alar_left", "alar_right", "bridge")


def mesh_arrays(vertices, faces):
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or v.dtype.kind != "f":
        raise ValueError("vertices must be a floating (N,3) array")
    if not np.isfinite(v).all():
        raise ValueError("vertices must be finite")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu":
        raise ValueError("faces must be an integer (M,3) array")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("invalid face indices")
    if np.any(np.diff(np.sort(f, axis=1), axis=1) == 0):
        raise ValueError("face repeats a vertex")
    return v, f


def buffer_hash(array, dtype):
    a = np.ascontiguousarray(array, dtype=dtype)
    return sha256(str(a.shape).encode() + a.tobytes()).hexdigest()


def mesh_identity(vertices, faces):
    v, f = mesh_arrays(vertices, faces)
    return buffer_hash(v, "<f8"), buffer_hash(f, "<i8")


class RegionMasks(Mapping):
    """Explicit frame and subnasale pivot supplied by the anatomical mapper.

    left/right refer to +X/-X respectively, not guessed anatomical sides.
    Binding checks integrity, not the anatomical correctness of supplied weights.
    """

    def __init__(
        self,
        vertices,
        faces,
        weights,
        *,
        pivot,
        centerline_x,
        vertex_order_hash,
        topology_id,
        width_pairs=None,
        width_fixed_vertices=None,
    ):
        v, f = mesh_arrays(vertices, faces)
        self.vertex_order_hash, self.topology_id = mesh_identity(v, f)
        if (vertex_order_hash, topology_id) != (self.vertex_order_hash, self.topology_id):
            raise ValueError("mask correspondence does not match baseline")
        if set(weights) != set(MASK_NAMES):
            raise ValueError("five named region masks required")
        self.pivot = np.array(pivot, dtype=float, copy=True)
        if self.pivot.shape != (3,) or not np.isfinite(self.pivot).all():
            raise ValueError("finite subnasale pivot required")
        self.pivot.flags.writeable = False
        self.centerline_x = float(centerline_x)
        if not np.isfinite(self.centerline_x):
            raise ValueError("finite centerline required")
        self._weights = {}
        for name, values in weights.items():
            w = np.array(values, dtype=float, copy=True)
            if w.shape != (len(v),) or not np.isfinite(w).all() or np.any((w < 0) | (w > 1)):
                raise ValueError("mask must be finite (N,) weights in [0,1]")
            w.flags.writeable = False
            self._weights[name] = w
        x = v[:, 0] - self.centerline_x
        if np.any(self["alar_left"][x <= 0]) or np.any(self["alar_right"][x >= 0]):
            raise ValueError("alar side masks violate declared centerline")
        if np.any(self["bridge"] * self["tip"]):
            raise ValueError("bridge and tip masks must have disjoint support")
        if np.any(self["tip"] * (self["alar_left"] + self["alar_right"])):
            raise ValueError("tip mask must keep alar anchors fixed")
        at_pivot = np.linalg.norm(v - self.pivot, axis=1) <= 1e-10
        if np.any(self["tip"][at_pivot]):
            raise ValueError("tip mask must keep subnasale pivot fixed")

        fixed = np.asarray([] if width_fixed_vertices is None else width_fixed_vertices)
        if fixed.ndim == 1 and fixed.size == 0:
            fixed = np.empty(0, dtype=np.int64)
        if (
            fixed.ndim != 1
            or fixed.dtype.kind not in "iu"
            or (fixed.size and (fixed.min() < 0 or fixed.max() >= len(v)))
        ):
            raise ValueError("width_fixed_vertices must be an integer (K,) index array")
        if len(np.unique(fixed)) != len(fixed):
            raise ValueError("width_fixed_vertices must be unique")
        self.width_fixed_vertices = np.array(fixed, dtype=np.int64, copy=True)
        self.width_fixed_vertices.flags.writeable = False
        self.width_pairs = None
        self.width_symmetry_verified = False
        if width_pairs is not None:
            pairs = np.asarray(width_pairs)
            if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu":
                raise ValueError("width_pairs must be an integer (K,2) array")
            if pairs.size and (pairs.min() < 0 or pairs.max() >= len(v)):
                raise ValueError("width pair index out of range")
            if len(np.unique(pairs)) != pairs.size:
                raise ValueError("width pairs must be one-to-one")
            left, right = pairs[:, 0], pairs[:, 1]
            if np.any(x[left] <= 0) or np.any(x[right] >= 0):
                raise ValueError("width pairs must be declared +X/-X correspondences")
            if np.intersect1d(pairs.ravel(), self.width_fixed_vertices).size:
                raise ValueError("width-fixed vertices cannot also be paired")
            covered = np.zeros(len(v), dtype=bool)
            covered[pairs.ravel()] = True
            covered[self.width_fixed_vertices] = True
            for influence in (self["tip"], self["bridge"], self["alar_left"] + self["alar_right"]):
                if np.any((influence > 0) & (x != 0) & ~covered):
                    raise ValueError("width pairs do not cover active lateral vertices")
                if not np.allclose(influence[left], influence[right], rtol=0, atol=1e-12):
                    raise ValueError("paired width weights must agree")
            self.width_pairs = np.array(pairs, copy=True)
            self.width_pairs.flags.writeable = False
            self.width_symmetry_verified = True

    def __getitem__(self, key):
        return self._weights[key]

    def __iter__(self):
        return iter(self._weights)

    def __len__(self):
        return len(self._weights)


def smooth_falloff(distance, r_inner, r_outer):
    if not 0 <= r_inner < r_outer or not np.isfinite([r_inner, r_outer]).all():
        raise ValueError("require finite 0 <= inner < outer")
    d = np.asarray(distance, dtype=float)
    if not np.isfinite(d).all() or np.any(d < 0):
        raise ValueError("distance must be finite and nonnegative")
    x = np.clip((r_outer - d) / (r_outer - r_inner), 0, 1)
    return x * x * (3 - 2 * x)
