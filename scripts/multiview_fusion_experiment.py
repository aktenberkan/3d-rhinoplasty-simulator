"""Experiment: does fusing FaceVerse identity coefficients across the 3 views help?

python scripts/multiview_fusion_experiment.py --front F --right45 R --left45 L --output outputs/fusion-exp

Reports, per identity candidate (front-only, id_weighted, id_median, id_joint):
  * in-sample landmark NME per view after re-fitting only that view's expression/pose
    (identity frozen) - lower = the identity explains that photo better;
  * held-out NME: for each 45-degree view, the fused identity is built WITHOUT that
    view and then tested on it, compared with the front-only identity;
  * shape change vs front-only (whole face / nose, FaceVerse units);
and writes side-profile renders (front-only vs each fusion) for visual comparison.
NME is a 2D proxy: MediaPipe landmarks are themselves estimates, worst on the far
side of turned faces. One subject is anecdotal, not a validation study.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--right45", required=True)
    ap.add_argument("--left45", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--refit-steps", type=int, default=200)
    args = ap.parse_args()

    import cv2
    import numpy as np
    import torch

    from ai.faceverse_adapter import load_rgb
    from ai.multiview import LandmarkFitter, coeffs_with_id, fuse_identity
    from ai.quality import render_views
    from ai.reconstruct import get_runner

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runner = get_runner()
    fvd = runner.fvd
    fits = [
        runner.fit(load_rgb(p), n)
        for n, p in [("front", args.front), ("right_45", args.right45), ("left_45", args.left45)]
    ]
    fx = LandmarkFitter(runner)
    L = fx.L
    n_head = int(fvd["ver_inds"][0])
    nose = fvd["parsing"]["nose"][:n_head].astype(bool)
    steps = args.refit_steps

    def shape(id_vec):  # front expression/eyes, canonical (unposed) head
        c = torch.tensor(
            coeffs_with_id(fits[0].coeffs, id_vec, L)[None], dtype=torch.float32, device=runner.device
        )
        with torch.no_grad():
            vs = runner.fvr.compute_for_final(c, compute_color=False)[0]
        return vs[0].cpu().numpy()[:n_head]

    report = {
        "own_id_nme_no_refit": {f.name: round(fx.nme(f), 4) for f in fits},
        "own_id_nme_refit": {f.name: round(fx.nme(f, refit_steps=steps), 4) for f in fits},
    }
    cands = {"front_only": fits[0].coeffs[L["id"]]}
    for mode in ("id_weighted", "id_median", "id_joint"):
        cands[mode], info = fuse_identity(fits, fx, mode)
        report.setdefault("fusion_info", {})[mode] = info

    base = shape(cands["front_only"])
    report["in_sample_nme_refit"], report["shape_change_vs_front_only"] = {}, {}
    rows = []
    for name, idv in cands.items():
        report["in_sample_nme_refit"][name] = {f.name: round(fx.nme(f, idv, steps), 4) for f in fits}
        s = shape(idv)
        d = np.linalg.norm(s - base, axis=1)
        report["shape_change_vs_front_only"][name] = {
            "rms_all": round(float(np.sqrt((d**2).mean())), 3),
            "max_all": round(float(d.max()), 3),
            "rms_nose": round(float(np.sqrt((d[nose] ** 2).mean())), 3),
            "max_nose": round(float(d[nose].max()), 3),
        }
        pos = s * np.array([1, -1, -1])
        col = np.tile(np.where(nose, 0.85, 0.7)[:, None], (1, 3)).astype(np.float32)
        col[nose, 2] = 0.5
        img = render_views(pos, fvd["tri"][: int(fvd["tri_inds"][0])], col, size=384, yaws=(0, 90, -90))
        cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        rows.append(img)
    cv2.imwrite(str(out / "fusion_profiles.png"), np.vstack(rows)[:, :, ::-1])

    held = {}
    for k in (1, 2):  # hold out one 45-degree view
        test, train = fits[k], [f for i, f in enumerate(fits) if i != k]
        held[test.name] = {"front_only": round(fx.nme(test, cands["front_only"], steps), 4)}
        for mode in ("id_weighted", "id_median", "id_joint"):
            idv, _ = fuse_identity(train, fx, mode)
            held[test.name][mode] = round(fx.nme(test, idv, steps), 4)
    report["held_out_nme_refit"] = held
    (out / "fusion_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
