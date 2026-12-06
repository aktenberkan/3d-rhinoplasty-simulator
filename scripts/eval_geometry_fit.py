"""Held-out evaluation of the geometry fit on a multi-view photo set (London Face Set layout).

python scripts/eval_geometry_fit.py --cases <dir>/cases.json [--limit 20] [--out outputs/geomfit-eval]

Per subject the three INPUT photos (front, left45, right45) are fitted. Metrics:

* ``loo_nme_*``: leave-one-out. Shape fitted WITHOUT one 45-degree photo, then only head
  pose is re-fitted on that photo; error of its visible MediaPipe landmarks / inter-ocular
  distance (all, and nose only). The front-only method never sees a 45 either way.
  (Not computed for ``mv_profile``: it is the multiview fit plus a profile term.)
* ``right_profile_*``: the facial profile line (glabella..chin, leading edge of the
  person mask) of the RIGHT profile photo vs the model's own profile line after the best
  pitch/yaw/scale/offsets (ai.profile_fit.align). RMS row-wise gap, % of glabella-chin
  height, whole band and nose band (nasion..subnasale). The right profile is never
  given to any method.
* ``left_profile_*``: same on the LEFT profile. Held out for every method except
  ``mv_profile``, which fits on it (so its left numbers are a training fit, not a test).

Methods: ``front`` (production), ``mean_id`` (average of the network identities),
``multiview`` (ai.multiview_fit), ``mv_profile`` (multiview + left-profile silhouette term), ``front_profile`` (front fit
+ left-profile silhouette, anchored to the front identity: the RHINO_GEOMETRY_FIT path).
Writes a JSON summary and private overlay PNGs (real faces: outputs/ is gitignored).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

COLORS = {"front": (255, 60, 60), "mean_id": (255, 200, 0), "multiview": (40, 220, 40), "mv_profile": (40, 140, 255), "front_profile": (255, 0, 255)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--out", default="outputs/geomfit-eval")
    ap.add_argument("--methods", default="front,multiview,mv_profile")
    ap.add_argument("--profile-weight", type=float, default=1.0)
    args = ap.parse_args()

    import cv2
    import numpy as np
    import torch

    from ai.faceverse_adapter import FaceCountError, load_rgb
    from ai.multiview_fit import FitConfig, MultiViewShapeFitter
    from ai.profile_fit import CHIN, GLABELLA, ProfileLoss, align, image_profile
    from ai.reconstruct import get_runner
    from ai.segmentation import SelfieMulticlassSegmenter

    root = Path(args.cases).parent
    cases = json.loads(Path(args.cases).read_text())[args.skip:]
    if args.limit:
        cases = cases[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runner = get_runner()
    fitter = MultiViewShapeFitter(runner)
    anchored = MultiViewShapeFitter(runner, FitConfig(w_id_net=1e-3))
    seg = SelfieMulticlassSegmenter()
    L = fitter.L
    kp = np.asarray(runner.fvd["keypoints_mediapipe"]).reshape(-1)
    tri = np.asarray(runner.fvd["tri"])
    methods = args.methods.split(",")

    def shape_np(coeffs):
        c = torch.tensor(np.asarray(coeffs, np.float32)[None], device=runner.device)
        with torch.no_grad():
            return fitter.shape(c[:, L["id"]], c[:, L["exp"]], c[:, L["eyes"]])[0].cpu().numpy()

    def method_coeffs(m, fits, ctx=None):
        if m == "front":
            return fits[0].coeffs
        if m == "mean_id":
            c = fits[0].coeffs.copy()
            c[L["id"]] = np.mean([f.coeffs[L["id"]] for f in fits], 0)
            return c
        if m == "multiview":
            return fitter.fit(fits)[0]
        if m == "front_profile":  # RHINO_GEOMETRY_FIT path: front fit + left profile, front-anchored
            base = fits[0].coeffs
            al = align(shape_np(base), ctx["g_left"], ctx["s0"], kp, tri)
            if al is None:
                return base
            pl = ProfileLoss(ctx["g_left"], al, kp, weight=args.profile_weight)
            return anchored.fit([fits[0]], steps=300, extra_loss=pl)[0]
        if m == "mv_profile":
            base = ctx["multiview"]
            al = align(shape_np(base), ctx["g_left"], ctx["s0"], kp, tri)
            if al is None:
                return base
            pl = ProfileLoss(ctx["g_left"], al, kp, weight=args.profile_weight)
            return fitter.fit(fits, init_id=base[L["id"]], init_exp=base[L["exp"]], extra_loss=pl)[0]
        raise ValueError(m)

    results = []
    t_start = time.time()
    for case in cases:
        sid = case["subject_id"]
        try:
            imgs = {k: load_rgb(root / v) for k, v in case["inputs"].items()}
            fits = [runner.fit(imgs["front"], "front"), runner.fit(imgs["left45"], "left45"),
                    runner.fit(imgs["right45"], "right45")]
        except FaceCountError as e:
            print(f"{sid}: skipped ({e})", flush=True)
            continue
        rec = {"subject": sid, "yaw": [round(float(np.rad2deg(f.coeffs[L["angles"]][1])), 1) for f in fits]}
        f0 = fits[0]
        vs_front = shape_np(f0.coeffs)
        s0 = (np.linalg.norm(f0.lms2d[GLABELLA] - f0.lms2d[CHIN])
              / np.linalg.norm(vs_front[kp[GLABELLA], :2] - vs_front[kp[CHIN], :2]))
        prof = {}
        for pname, nose_left in (("left_profile", True), ("right_profile", False)):
            pimg = load_rgb(root / case["reference_views"][pname])
            prof[pname] = (pimg, image_profile(seg.probabilities(pimg), nose_left), nose_left)
        ctx = {"s0": s0, "g_left": prof["left_profile"][1]}
        full = {}
        for m in methods:
            t0 = time.time()
            full[m] = method_coeffs(m, fits, ctx)
            ctx[m] = full[m]
            rec.setdefault(m, {})["fit_s"] = round(time.time() - t0, 2)
        for m in methods:
            if m in ("mv_profile", "front_profile"):
                continue
            for h in (1, 2):
                train = [fits[i] for i in range(3) if i != h]
                c = method_coeffs(m, train)
                c_eval = fits[h].coeffs.copy()  # network pose on the held-out view as the start
                c_eval[L["id"]], c_eval[L["exp"]] = c[L["id"]], c[L["exp"]]
                rec[m][f"loo_nme_{fits[h].name}"] = round(fitter.nme(fits[h], c_eval, 200), 4)
                rec[m][f"loo_nme_nose_{fits[h].name}"] = round(fitter.nme(fits[h], c_eval, 200, nose_only=True), 4)
        overlays = {}
        for pname, (pimg, g, nose_left) in prof.items():
            for m in methods:
                best = align(shape_np(full[m]), g, s0, kp, tri)
                if best is None:
                    continue
                rec[m][f"{pname}_rms_pct"] = round(best["all"], 3)
                rec[m][f"{pname}_nose_rms_pct"] = round(best["nose"], 3)
                overlays.setdefault(pname, (pimg, g, nose_left, []))[3].append((m, best))
        results.append(rec)
        print(json.dumps(rec), flush=True)
        tiles = []
        for pimg, g, nose_left, lst in overlays.values():
            im = pimg.copy()
            for m, b in lst:
                yc, fy, _ = b["curve"]
                ys = np.round(b["s"] * yc + b["ty"]).astype(int)
                xs = b["s"] * fy + b["tx"]
                xs = -xs if nose_left else xs
                pts = np.column_stack([xs, ys]).astype(np.int32)
                cv2.polylines(im, [pts], False, COLORS.get(m, (255, 255, 255)), 2)
            ys_ = [b["ty"] + b["s"] * b["curve"][0][i] for _, b in lst for i in (0, -1)]
            y0, y1 = int(max(0, min(ys_) - 60)), int(min(im.shape[0], max(ys_) + 60))
            xc = int(np.nanmedian((-g if nose_left else g)[y0:y1]))
            crop = im[y0:y1, max(0, xc - (y1 - y0) // 2): xc + (y1 - y0) // 2]
            tiles.append(cv2.resize(crop, (400, 400)))
        if tiles:
            cv2.imwrite(str(out / f"profile_{sid}.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))

    summ = {"n_subjects": len(results), "elapsed_s": round(time.time() - t_start, 1),
            "config": fitter.cfg.__dict__, "profile_weight": args.profile_weight, "methods": {}}
    for m in methods:
        keys = sorted({k for r in results for k in r.get(m, {})})
        summ["methods"][m] = {k: {"mean": round(float(np.nanmean([r[m].get(k, np.nan) for r in results])), 4),
                                  "median": round(float(np.nanmedian([r[m].get(k, np.nan) for r in results])), 4)}
                              for k in keys}
    if "front" in methods:
        for m in methods:
            if m == "front":
                continue
            wins = {}
            for k in summ["methods"][m]:
                if k == "fit_s":
                    continue
                a = np.array([r[m].get(k, np.nan) for r in results])
                b = np.array([r["front"].get(k, np.nan) for r in results])
                ok = np.isfinite(a) & np.isfinite(b)
                wins[k] = f"{int((a[ok] < b[ok]).sum())}/{int(ok.sum())}"
            summ["methods"][m]["wins_vs_front"] = wins
    (out / "summary.json").write_text(json.dumps({"summary": summ, "subjects": results}, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
