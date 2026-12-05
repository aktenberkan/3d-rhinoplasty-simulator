"""QA: compare photo-space texture masks on the SAME fits (same weights, mesh, poses).

python scripts/texture_mask_comparison.py --front F --right45 R --left45 L --output outputs/texture-seg-qa

Modes: A no_photo_space_mask (QA only, shows the old leaks), B landmark_hull (production),
C landmark_hull_plus_multiclass (EXPERIMENTAL, RHINO_TEXTURE_SEGMENTATION=selfie_multiclass).
Writes turntables (front, both 45 deg, both profiles), albedo + generated masks, the
segmentation class map and the final combined photo-space mask per view, and
texture_mask_report.json. Output contains personal data: keep it under gitignored outputs/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PALETTE = [[0, 0, 0], [220, 40, 40], [255, 200, 150], [0, 220, 220], [0, 150, 0], [255, 0, 255]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--front", required=True)
    ap.add_argument("--right45", required=True)
    ap.add_argument("--left45", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import cv2
    import numpy as np

    import ai.texture_projection as tp
    from ai.faceverse_adapter import load_rgb
    from ai.quality import render_views
    from ai.reconstruct import CACHE_DIR, TEX_RES, get_runner, get_segmenter
    from ai.segmentation import LABELS, skin_weight

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runner = get_runner()
    fvd = runner.fvd
    fits = [
        runner.fit(load_rgb(p), n)
        for n, p in [("front", args.front), ("right_45", args.right45), ("left_45", args.left45)]
    ]
    ht, n = int(fvd["tri_inds"][0]), int(fvd["ver_inds"][0])
    tri = fvd["tri"][:ht]
    tri_id, bary = tp.uv_texel_map(
        fvd["uv"], fvd["tri_uv"][:ht], TEX_RES, cache=CACHE_DIR / f"faceverse_v4_head_uvmap_{TEX_RES}.npz"
    )
    occ = tri_id >= 0
    region = tp.photo_region(fvd)

    t = time.perf_counter()
    seg = get_segmenter()
    probs = [seg.probabilities(f.image_rgb) for f in fits]
    seg_ms = (time.perf_counter() - t) * 1000

    modes = {
        "A_no_photo_space_mask": dict(use_face_mask=False),
        "B_landmark_hull": dict(),
        "C_landmark_hull_plus_multiclass": dict(seg_probs=probs),
    }
    report = {"segmentation_ms_3_views": round(seg_ms, 1), "head_texels": int(occ.sum()), "modes": {}}
    rows, albedos = [], []
    pos = fits[0].vs_canonical[:n] * np.array([1, -1, -1])
    uv = fvd["uv"][:n]
    for name, kw in modes.items():
        t = time.perf_counter()
        tex, gen, st = tp.bake_texture(fits, tri, tri_id, bary, fits[0].model_colors, region, **kw)
        ms = (time.perf_counter() - t) * 1000
        photo = float((~gen[occ]).mean())
        report["modes"][name] = {
            "texture_ms": round(ms, 1),
            "photo_fraction": round(photo, 4),
            "fallback_fraction": round(1 - photo, 4),
            **st,
        }
        cols = tp.bilinear(tex, np.column_stack([uv[:, 0] * TEX_RES, uv[:, 1] * TEX_RES]) - 0.5).astype(
            np.float32
        )
        img = render_views(pos, tri, cols, size=420)
        cv2.putText(img, name, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        rows.append(img)
        g = np.repeat((gen * 255).astype(np.uint8)[..., None], 3, 2)
        a = np.hstack([cv2.resize(tex, (640, 640)), cv2.resize(g, (640, 640))])
        cv2.putText(a, name, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        albedos.append(a)
    cv2.imwrite(str(out / "turntables_A_B_C.png"), np.vstack(rows)[:, :, ::-1])
    cv2.imwrite(str(out / "albedo_and_generated_mask_A_B_C.png"), np.vstack(albedos)[:, :, ::-1])

    pal = np.array(PALETTE, np.uint8)
    tiles = []
    for f, pr in zip(fits, probs):
        hull = tp.face_photo_mask(f.lms2d, f.image_rgb.shape)
        comb = hull * skin_weight(pr)
        cls = (f.image_rgb * 0.35 + pal[pr.argmax(-1)] * 0.65).astype(np.uint8)
        cm = (f.image_rgb * comb[..., None]).astype(np.uint8)
        tiles.append(np.vstack([cv2.resize(cls, (450, 600)), cv2.resize(cm, (450, 600))]))
    legend = np.zeros((40, 1350, 3), np.uint8)
    for k, lab in enumerate(LABELS):
        cv2.rectangle(legend, (10 + k * 220, 10), (30 + k * 220, 30), PALETTE[k], -1)
        cv2.putText(legend, lab, (36 + k * 220, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.imwrite(
        str(out / "segmentation_classes_and_combined_mask.png"),
        np.vstack([legend, np.hstack(tiles)])[:, :, ::-1],
    )
    (out / "texture_mask_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
