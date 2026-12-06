"""FLAME topology assets for the FLAME pipeline (fixed 5023-vertex topology).

Everything here depends only on the topology, never on a person:
  * UV layout from Pixel3DMM's ``assets/head_template.obj`` (FLAME UV, v flipped to the
    glTF "v=0 is the top row" convention used by ``texture_projection``)
  * region masks from ``FLAME_masks.pkl`` (MPI, ships with MICA/FLAME)
  * an exact left/right mirror map: the template obj is exactly symmetric (max mirror
    distance 0.0), so nearest mirrored vertex is a true topological involution
  * six nose landmark vertices picked geometrically on that template (centerline profile)

Coordinates: FLAME is metres, y up, z towards the face, x = subject's left; that is
already RH_Y_UP_Z_FORWARD, so export only scales to millimetre-sized units.
"""
from __future__ import annotations

import os
import pickle
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

PIXEL3DMM_DIR = Path(os.environ.get("PIXEL3DMM_DIR", Path.home() / "workspace/pixel3dmm-trial/pixel3dmm"))
TEMPLATE_OBJ = PIXEL3DMM_DIR / "assets/head_template.obj"
MASKS_PKL = PIXEL3DMM_DIR / "src/pixel3dmm/preprocessing/MICA/data/FLAME2020/FLAME_masks/FLAME_masks.pkl"
N_VERTS = 5023
EYEBALLS = (3931, 5023)  # left 3931..4476, right 4477..5022 (FLAME_masks)
FLAME_TO_EXPORT = 1000.0  # metres -> millimetre-sized export units (still uncalibrated)


@dataclass(frozen=True)
class FlameTopology:
    template: np.ndarray   # (5023,3) symmetric template, metres
    faces: np.ndarray      # (9976,3)
    uv: np.ndarray         # (5118,2) top-row-origin UV
    tri_uv: np.ndarray     # (9976,3) indices into uv
    masks: dict            # name -> vertex index array
    mirror: np.ndarray     # (5023,) involution; mirror[i] == i on the centerline
    landmarks: dict        # nasion, pronasale, subnasale, alare_left, alare_right, columella -> vertex


def _read_obj(path: Path):
    v, vt, f, ft = [], [], [], []
    for line in path.read_text().splitlines():
        s = line.split()
        if not s:
            continue
        if s[0] == "v":
            v.append([float(x) for x in s[1:4]])
        elif s[0] == "vt":
            vt.append([float(x) for x in s[1:3]])
        elif s[0] == "f":
            f.append([int(x.split("/")[0]) - 1 for x in s[1:4]])
            ft.append([int(x.split("/")[1]) - 1 for x in s[1:4]])
    return np.array(v), np.array(vt), np.array(f, np.int64), np.array(ft, np.int64)


def _mirror_map(v: np.ndarray) -> np.ndarray:
    from scipy.spatial import cKDTree

    d, idx = cKDTree(v).query(v * [-1.0, 1.0, 1.0])
    if d.max() > 1e-9 or not np.array_equal(idx[idx], np.arange(len(v))):
        raise RuntimeError("FLAME template is not exactly symmetric; mirror map would be guessed")
    return idx.astype(np.int64)


def _nose_landmarks(v: np.ndarray, mirror: np.ndarray, masks: dict) -> dict:
    """Landmarks on the symmetric template: profile extremes along the centerline."""
    centre = np.flatnonzero(mirror == np.arange(len(v)))
    nose = np.zeros(len(v), bool)
    nose[masks["nose"]] = True
    lips_top = v[masks["lips"], 1].max()
    c_nose = centre[nose[centre]]
    prn = int(c_nose[np.argmax(v[c_nose, 2])])
    y_prn = v[prn, 1]
    front = v[centre, 2] > v[prn, 2] - 0.04  # face side only (the centerline also runs over the scalp)
    below = centre[front & (v[centre, 1] < y_prn) & (v[centre, 1] > lips_top - 0.004)]
    sn = int(below[np.argmin(v[below, 2])])  # deepest point between tip and upper lip
    above = centre[(v[centre, 1] > y_prn) & (v[centre, 1] < y_prn + 0.05) & (v[centre, 2] > v[prn, 2] - 0.05)]
    n_ = int(above[np.argmin(v[above, 2])])  # deepest point between the eyes
    mid = (v[prn] + v[sn]) / 2
    col = int(c_nose[np.argmin(np.linalg.norm(v[c_nose] - mid, axis=1))])
    lat = masks["nose"][(v[masks["nose"], 1] < y_prn + 0.005) & (v[masks["nose"], 1] > v[sn, 1] - 0.005)]
    al_l = int(lat[np.argmax(v[lat, 0])])
    return {"nasion": n_, "pronasale": prn, "subnasale": sn, "alare_left": al_l,
            "alare_right": int(mirror[al_l]), "columella": col}


@lru_cache(maxsize=1)
def topology() -> FlameTopology:
    for p in (TEMPLATE_OBJ, MASKS_PKL):
        if not p.exists():
            raise FileNotFoundError(f"missing FLAME asset: {p}")
    v, vt, f, ft = _read_obj(TEMPLATE_OBJ)
    with open(MASKS_PKL, "rb") as fh:
        masks = {k: np.asarray(m, np.int64) for k, m in pickle.load(fh, encoding="latin1").items()}
    mirror = _mirror_map(v)
    uv = np.column_stack([vt[:, 0], 1.0 - vt[:, 1]])
    return FlameTopology(v, f, uv, ft, masks, mirror, _nose_landmarks(v, mirror, masks))


def fvd_like(topo: FlameTopology) -> dict:
    """The subset of FaceVerse's model dict that ``ai.nose_masks`` reads, built for FLAME."""
    kp = np.zeros(478, np.int64)
    from ai.nose_masks import MP_NOSE

    for name, mp_idx in MP_NOSE.items():
        kp[mp_idx] = topo.landmarks[name]
    nose = np.zeros(N_VERTS, bool)
    nose[topo.masks["nose"]] = True
    return {"ver_inds": [N_VERTS], "symm": topo.mirror, "keypoints_mediapipe": kp,
            "parsing": {"nose": nose}, "meanshape": topo.template}
