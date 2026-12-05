"""Hash-pinned local Open asset loader with a restricted numerical pickle reader."""

from __future__ import annotations

import hashlib
import io
import os
import pickle
from pathlib import Path

import numpy as np

MODEL_NAME = "FLAME 2023 Open"
SOURCE = "https://flame.is.tue.mpg.de/"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
# Verified local Open distribution, never a generic FLAME filename substitution.
VERIFIED_SHA256 = "e75a0990728ba038c7da2a420ae4396f7ddd7781366c13026066c5b24f127623"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class NumericalUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"),
            ("numpy", "dtype"),
            ("numpy.core.numeric", "_frombuffer"),
            ("scipy.sparse._csc", "csc_matrix"),
            ("scipy.sparse.csc", "csc_matrix"),
            ("scipy.sparse._csr", "csr_matrix"),
            ("scipy.sparse.csr", "csr_matrix"),
        }
        if (module, name) not in allowed:
            raise ValueError(f"unsupported pickle global: {module}.{name}")
        return super().find_class(module, name)


def validate_schema(data):
    required = {"v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "f"}
    if not isinstance(data, dict) or not required <= data.keys():
        raise ValueError("FLAME model schema missing required arrays")
    arrays = {
        key: np.asarray(value.toarray() if hasattr(value, "toarray") else value)
        for key, value in data.items()
        if key in required
    }
    v, sd, pd, jr, weights, tree, faces = [
        arrays[k]
        for k in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "f")
    ]
    n, joints = len(v), len(jr)
    if v.shape != (n, 3) or sd.ndim != 3 or sd.shape[:2] != (n, 3):
        raise ValueError("invalid template or shape basis")
    if pd.shape != (n, 3, 9 * (joints - 1)) or jr.shape != (joints, n):
        raise ValueError("invalid pose basis or regressor")
    if weights.shape != (n, joints) or tree.shape != (2, joints):
        raise ValueError("invalid skinning or joint tree")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= n
    ):
        raise ValueError("invalid face indices")
    if any(a.dtype.kind not in "fiu" or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("nonfinite or nonnumeric model arrays")
    if np.any(weights < 0) or not np.allclose(weights.sum(1), 1, atol=1e-5):
        raise ValueError("invalid skinning weights")
    parents = [-1]
    ids = list(tree[1])
    for j in range(1, joints):
        if tree[0, j] not in ids[:j]:
            raise ValueError("joint tree must be topologically ordered")
        parents.append(ids.index(tree[0, j]))
    arrays["parents"] = np.asarray(parents)
    return arrays


def load_asset(path=None, *, expected_sha256=VERIFIED_SHA256):
    path = Path(path or os.getenv("FLAME_MODEL_PATH", "~/Models/FLAME2023/flame2023_Open.pkl")).expanduser()
    if not path.is_file():
        raise FileNotFoundError("model_asset_missing: set FLAME_MODEL_PATH to official flame2023_Open.pkl")
    payload = path.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if path.name != "flame2023_Open.pkl" or digest != expected_sha256 or expected_sha256 != VERIFIED_SHA256:
        raise ValueError("unverified_open_model: only the audited official Open asset is accepted")
    raw = NumericalUnpickler(io.BytesIO(payload), encoding="latin1").load()
    arrays = validate_schema(raw)
    expression = raw.get("supr_expression_metadata", {})
    if expression.get("expr_components") != "last_100" or expression.get("n_expr") != 100:
        raise ValueError("unverified expression basis layout")
    metadata = dict(
        model_name=MODEL_NAME,
        weights_file=path.name,
        weights_sha256=digest,
        source=SOURCE,
        license=LICENSE,
        shapes={k: list(v.shape) for k, v in arrays.items()},
        identity_components=arrays["shapedirs"].shape[2] - expression["n_expr"],
        expression_components=expression["n_expr"],
        basis_layout_source="asset supr_expression_metadata: last_100",
        expression_metadata=expression,
        coordinate_units="unverified",
        mm_to_world=None,
        uv_available=any(k in raw for k in ("vt", "uv", "uv_coords")),
        keys=sorted(str(k) for k in raw),
    )
    return arrays, metadata
