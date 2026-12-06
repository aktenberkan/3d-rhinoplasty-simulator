"""Held-out profile accuracy and speed of the FLAME pipeline on the London set (private photos).

For each subject the FLAME fit uses the views given by ``--views`` (default the three
required ones); both profile photos are then held out, except when ``--views`` includes them. The model's profile line
(glabella..chin, most frontal surface point per height) is aligned to each photo's
leading edge (``ai.profile_fit.align``: pitch/yaw offset, scale, shift), and the RMS
row gap is reported in % of the glabella-chin height, for the whole line and for the
nose band (nasion..subnasale). Lower = closer to the real profile.

    PYTHONPATH=. ~/workspace/rhino-ai/.venv/bin/python scripts/eval_flame.py --n 8 --out outputs/eval-flame/base
    ... --iters 150 --global-iters 500   (speed/accuracy trade-off)
Per-subject JSON lines go to ``<out>/results.jsonl``; a summary is printed. Photos and
meshes stay local (outputs/ is gitignored).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LONDON = Path(os.environ.get("RHINO_LONDON_DIR", "/mnt/c/Users/Timucin/Downloads/Yakin_Kadraj_Yuz_Fotograflari_London"))
GLABELLA_V, CHIN_V = 3540, 3414  # FLAME centerline: ~1.8 cm above nasion; lowest frontal chin point


def kp_array(topo):
    """478-slot MediaPipe-index array as ``profile_fit`` expects, filled with FLAME vertices."""
    from ai.profile_fit import CHIN, GLABELLA, NASION, SUBNASALE

    kp = np.zeros(478, np.int64)
    kp[[GLABELLA, CHIN, NASION, SUBNASALE]] = [GLABELLA_V, CHIN_V, topo.landmarks["nasion"], topo.landmarks["subnasale"]]
    return kp


def to_fv(v):
    """FLAME (y up, face +z) -> profile_fit frame (y down, face -z): 180 deg about x."""
    return v * np.array([1.0, -1.0, -1.0])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--global-iters", type=int, default=None)
    ap.add_argument("--views", default="front,right_45,left_45")
    args = ap.parse_args()

    import ai.flame_tracking as ft
    from ai.faceverse_adapter import load_rgb
    from ai.flame_assets import topology
    from ai.landmarks import Landmarker, profile_box
    from ai.profile_fit import CHIN, GLABELLA, align, image_profile
    from ai.segmentation import SelfieMulticlassSegmenter

    if args.iters is not None:
        ft.TRACK_ITERS = args.iters
    if args.global_iters is not None:
        ft.TRACK_GLOBAL_ITERS = args.global_iters
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    topo = topology()
    kp, tri = kp_array(topo), topo.faces
    lm, seg = Landmarker(), SelfieMulticlassSegmenter()
    cases = json.loads((LONDON / "cases.json").read_text())[args.start:args.start + args.n]
    names = {"front": "front", "right_45": "right45", "left_45": "left45",
             "right_profile": "right_profile", "left_profile": "left_profile"}
    use = args.views.split(",")
    rows = []
    for case in cases:
        sid = case["subject_id"]
        files = {**case["inputs"], **case["reference_views"]}
        imgs, lms = {}, {}
        ok = True
        for v in use:
            img = load_rgb(str(LONDON / files[names[v]]))
            n, pts, _ = lm.detect(img)
            if n == 0 and v.endswith("_profile"):
                pts = profile_box(seg.probabilities(img))
                n = 1 if pts is not None else 0
            if n != 1:
                ok = False
                break
            imgs[v], lms[v] = img, pts
        if not ok:
            print(f"{sid}: skipped (face count)", flush=True)
            continue
        work = out / f"work_{sid}"
        shutil.rmtree(work, ignore_errors=True)
        t = time.perf_counter()
        try:
            res = ft.track(imgs, lms, work)
        except ft.TrackingError as e:
            print(f"{sid}: tracking failed: {str(e)[-300:]}", flush=True)
            continue
        wall = time.perf_counter() - t
        vs = to_fv(res.canonical)
        f_l = lms["front"]
        s0 = np.linalg.norm(f_l[GLABELLA] - f_l[CHIN]) / np.linalg.norm(vs[GLABELLA_V, :2] - vs[CHIN_V, :2])
        rec = {"subject": sid, "track_s": round(wall, 1), "views": use,
               "timings": {k: round(v / 1000, 1) for k, v in res.timings_ms.items()}}
        for pname, nose_left in (("left_profile", True), ("right_profile", False)):
            if pname in use:
                continue
            g = image_profile(seg.probabilities(load_rgb(str(LONDON / files[pname]))), nose_left)
            al = align(vs, g, s0, kp, tri)
            rec[pname] = None if al is None else {"all": round(al["all"], 3), "nose": round(al["nose"], 3)}
        np.save(out / f"canonical_{sid}.npy", res.canonical)
        shutil.rmtree(work, ignore_errors=True)
        rows.append(rec)
        with open(out / "results.jsonl", "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    def stat(key, part):
        xs = [r[key][part] for r in rows if r.get(key)]
        return (round(float(np.mean(xs)), 3), round(float(np.median(xs)), 3)) if xs else None

    summary = {"n": len(rows), "track_s_mean": round(float(np.mean([r["track_s"] for r in rows])), 1) if rows else None}
    for key in ("left_profile", "right_profile"):
        for part in ("all", "nose"):
            summary[f"{key}_{part}_mean_median"] = stat(key, part)
    print("SUMMARY", json.dumps(summary))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
