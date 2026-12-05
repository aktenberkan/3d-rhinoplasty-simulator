"""Dump the structure of the FaceVerse V4 model file (faceverse_v4_2.npy).

Answers: is there a UV map? any texture besides per-vertex colour bases?
which mesh vertices do the MediaPipe keypoints map to?

Run:  python -m ai.inspect_faceverse_model [--npy PATH] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from ai.faceverse_adapter import FACEVERSE_NPY


def describe(v, depth=0):
    if isinstance(v, np.ndarray):
        return {"type": "ndarray", "dtype": str(v.dtype), "shape": list(v.shape)}
    if isinstance(v, dict):
        if depth > 1:
            return {"type": "dict", "keys": list(v.keys())[:40]}
        return {"type": "dict", "items": {str(k): describe(x, depth + 1) for k, x in v.items()}}
    if isinstance(v, (list, tuple)):
        return {"type": type(v).__name__, "len": len(v)}
    return {"type": type(v).__name__, "value": repr(v)[:80]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npy", default=str(FACEVERSE_NPY))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    fvd = np.load(args.npy, allow_pickle=True).item()
    report: dict = {"keys": {k: describe(v) for k, v in fvd.items()}}

    uv_keys = [k for k in fvd if "uv" in k.lower() or "tex" in k.lower() and "base" not in k.lower()]
    report["uv_like_keys"] = uv_keys

    ms = fvd["meanshape"].reshape(-1, 3)
    ver_inds = [int(x) for x in fvd["ver_inds"]]
    report["vertex_count"] = int(ms.shape[0])
    report["triangle_count"] = int(fvd["tri"].shape[0])
    report["ver_inds"] = ver_inds
    report["tri_inds"] = [int(x) for x in fvd["tri_inds"]]
    report["meanshape_bbox_min"] = ms.min(0).round(3).tolist()
    report["meanshape_bbox_max"] = ms.max(0).round(3).tolist()

    kp_mp = np.asarray(fvd["keypoints_mediapipe"]).reshape(-1)
    report["keypoints_mediapipe_len"] = int(kp_mp.size)
    # MediaPipe canonical indices for nose anatomy (Face Mesh topology).
    mp_nose = {"nasion": 168, "pronasale": 1, "subnasale": 2, "alare_right": 129,
               "alare_left": 358, "columella": 94, "dorsum_mid": 6, "chin": 152,
               "forehead": 10, "right_eye_outer": 33, "left_eye_outer": 263}
    report["mediapipe_to_vertex"] = {
        name: {"mp_index": i, "vertex": int(kp_mp[i]), "xyz": ms[int(kp_mp[i])].round(4).tolist()}
        for name, i in mp_nose.items() if i < kp_mp.size
    }
    print(json.dumps(report, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
