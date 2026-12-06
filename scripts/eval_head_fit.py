"""Held-out evaluation of the EXPERIMENTAL head/hair silhouette fit (London Face Set layout).

python scripts/eval_head_fit.py --cases <dir>/cases.json [--skip 3 --limit 20] [--out outputs/headfit-eval]

Per subject: joint landmark fit on front + left45 + right45 (ai.multiview_fit), then
* ``base``: that shape (bald FaceVerse skull),
* ``head``: + scalp displacement fitted to the head silhouettes of the same 3 photos,
* ``head_lp``: + the LEFT profile silhouette as a 4th view.
The RIGHT profile is never used for fitting. It is placed once from the facial profile
line (ai.profile_fit.align on the base shape; the face region is identical in all
methods, so the same placement applies), then the model's head outline is compared to
the photo's head mask (hair + skin) above the lowest ear point:
* ``iou``: intersection over union of the two regions,
* ``chamfer``: mean symmetric outline distance in % of glabella-chin height.
Overlays (private, real faces) go to --out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="outputs/headfit-eval")
    args = ap.parse_args()

    import cv2
    import numpy as np
    import torch
    from scipy import ndimage

    from ai.faceverse_adapter import FaceCountError, load_rgb
    from ai.head_fit import N_HEAD, FaceVerseCam, HeadSilhouetteFitter, ProfileCam, head_mask, raster_mask
    from ai.multiview_fit import MultiViewShapeFitter
    from ai.profile_fit import CHIN, GLABELLA, align, image_profile
    from ai.reconstruct import get_runner
    from ai.segmentation import SelfieMulticlassSegmenter

    root = Path(args.cases).parent
    cases = json.loads(Path(args.cases).read_text())[args.skip:]
    if args.limit:
        cases = cases[: args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runner = get_runner()
    fvd = runner.fvd
    fitter = MultiViewShapeFitter(runner)
    import os

    from ai.head_fit import HeadFitConfig

    cfg = HeadFitConfig()
    for kv in filter(None, os.environ.get("RHINO_HEADFIT_CFG", "").split(",")):  # dev sweeps only
        k, v = kv.split("=")
        setattr(cfg, k, type(getattr(cfg, k))(v))
    hfit = HeadSilhouetteFitter(fvd, runner.device, cfg)
    seg = SelfieMulticlassSegmenter()
    L = fitter.L
    kp = np.asarray(fvd["keypoints_mediapipe"]).reshape(-1)
    tri = np.asarray(fvd["tri"])
    tri_head = tri[(tri < N_HEAD).all(1)]

    def shape_np(c):
        t = torch.tensor(np.asarray(c, np.float32)[None], device=runner.device)
        with torch.no_grad():
            return fitter.shape(t[:, L["id"]], t[:, L["exp"]], t[:, L["eyes"]])[0].cpu().numpy()

    def render_mask(cam, V, shape):
        with torch.no_grad():
            P, _ = cam.project(torch.as_tensor(V[:N_HEAD], dtype=torch.float32, device=runner.device))
        P = P.cpu().numpy()
        return raster_mask(P, tri_head, shape), P

    def compare(model_m, img_m, y_cut, face_px):
        rows = np.arange(model_m.shape[0])[:, None] < y_cut
        a, b = model_m & rows, img_m & rows
        iou = (a & b).sum() / max((a | b).sum(), 1)
        ea, eb = a & ~ndimage.binary_erosion(a), b & ~ndimage.binary_erosion(b)
        da, db = ndimage.distance_transform_edt(~eb), ndimage.distance_transform_edt(~ea)
        ch = 0.5 * (da[ea].mean() + db[eb].mean()) / face_px * 100
        return float(iou), float(ch)

    results = []
    t_all = time.time()
    for case in cases:
        sid = case["subject_id"]
        try:
            imgs = {k: load_rgb(root / v) for k, v in case["inputs"].items()}
            fits = [runner.fit(imgs["front"], "front"), runner.fit(imgs["left45"], "left45"),
                    runner.fit(imgs["right45"], "right45")]
        except FaceCountError as e:
            print(f"{sid}: skipped ({e})", flush=True)
            continue
        coeffs, per_view, _ = fitter.fit(fits)
        base = shape_np(coeffs)
        views = []
        for f, c in zip(fits, per_view):
            cam = FaceVerseCam(runner.fvr, c[L["angles"]], c[L["trans"]], f.bbox)
            views.append((cam, head_mask(seg.probabilities(f.image_rgb))))
        f0 = fits[0]
        s0 = (np.linalg.norm(f0.lms2d[GLABELLA] - f0.lms2d[CHIN])
              / np.linalg.norm(base[kp[GLABELLA], :2] - base[kp[CHIN], :2]))
        prof = {}
        for pname, nose_left in (("left_profile", True), ("right_profile", False)):
            pimg = load_rgb(root / case["reference_views"][pname])
            probs = seg.probabilities(pimg)
            g = image_profile(probs, nose_left)
            al = align(base, g, s0, kp, tri)
            prof[pname] = (pimg, head_mask(probs), al, nose_left)
        t0 = time.time()
        disp, info = hfit.fit(base, views)
        t_head = time.time() - t0
        lp = prof["left_profile"]
        disp_lp, info_lp = (hfit.fit(base, views + [(ProfileCam(lp[2], True, runner.device), lp[1])])
                            if lp[2] is not None else (disp, info))
        pimg, pm, al, _ = prof["right_profile"]
        rec = {"subject": sid, "head_fit_s": round(t_head, 2), "views_used": info["views_used"],
               "max_offset": info["max_offset_face_heights"]}
        if al is None:
            print(f"{sid}: right profile not alignable", flush=True)
            continue
        cam = ProfileCam(al, False, runner.device)
        variants = {"base": base, "head": base.copy(), "head_lp": base.copy()}
        variants["head"][:N_HEAD] += disp
        variants["head_lp"][:N_HEAD] += disp_lp
        over = pimg.copy()
        colors = {"base": (255, 60, 60), "head": (40, 220, 40), "head_lp": (40, 140, 255)}
        for k, V in variants.items():
            mm, P = render_mask(cam, V, pm.shape)
            face_px = np.linalg.norm(P[kp[GLABELLA]] - P[kp[CHIN]])
            y_cut = P[hfit.ear_idx, 1].max()
            rec[f"{k}_iou"], rec[f"{k}_chamfer_pct"] = (round(v, 4) for v in compare(mm, pm, y_cut, face_px))
            cs, _ = cv2.findContours(mm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(over, cs, -1, colors[k], 3)
        cs, _ = cv2.findContours(pm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cs, -1, (255, 255, 255), 1)
        cv2.line(over, (0, int(y_cut)), (over.shape[1], int(y_cut)), (128, 128, 128), 1)
        ys, xs = np.where(pm)
        y0, y1 = max(0, ys.min() - 40), min(pm.shape[0], int(y_cut) + 150)
        x0, x1 = max(0, xs.min() - 40), min(pm.shape[1], xs.max() + 40)
        cv2.imwrite(str(out / f"head_{sid}.png"), cv2.cvtColor(over[y0:y1, x0:x1], cv2.COLOR_RGB2BGR))
        results.append(rec)
        print(json.dumps(rec), flush=True)

    summ = {"n_subjects": len(results), "elapsed_s": round(time.time() - t_all, 1), "metrics": {}}
    for k in ("base", "head", "head_lp"):
        for m in ("iou", "chamfer_pct"):
            v = np.array([r[f"{k}_{m}"] for r in results])
            summ["metrics"][f"{k}_{m}"] = {"mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4)}
    for k in ("head", "head_lp"):
        a = np.array([r[f"{k}_chamfer_pct"] for r in results])
        b = np.array([r["base_chamfer_pct"] for r in results])
        summ["metrics"][f"{k}_chamfer_wins_vs_base"] = f"{int((a < b).sum())}/{len(a)}"
    (out / "summary.json").write_text(json.dumps({"summary": summ, "subjects": results}, indent=1))
    print(json.dumps(summ, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
