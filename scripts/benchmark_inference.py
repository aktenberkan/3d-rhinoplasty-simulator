"""Run the AI adapter on one subject, validate with the backend's own validator, render QA.

python scripts/benchmark_inference.py --front F.jpg --right45 R.jpg --left45 L.jpg --output outputs/K1 [--repeat 2]

The output directory's parent acts as the backend artifact root and its name
as the job id, exactly like services/api/results.validate_result is called.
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
    ap.add_argument("--repeat", type=int, default=1, help="run N times in one process (warm timings)")
    args = ap.parse_args()

    import cv2
    import numpy as np

    from ai.quality import render_views
    from ai.reconstruct import FaceVerseAdapter
    from geometry.export import load_editable_glb
    from services.api.results import validate_result
    from services.api.storage import ArtifactStore

    out = Path(args.output).resolve()
    adapter = FaceVerseAdapter()
    for i in range(args.repeat):
        res = adapter.reconstruct_subject(args.front, args.right45, args.left45, output_dir=str(out))
        meta = json.loads((out / res["artifacts"]["metadata"]).read_text())
        print(f"run {i + 1}:", json.dumps(meta["timings"]))

    published = validate_result(res, out.name, ArtifactStore(out.parent))
    print("backend validate_result: OK, tools =", published["capabilities"]["nose_tools"])

    _, mesh = load_editable_glb(out / res["artifacts"]["baseline_glb"])
    tex = cv2.imread(str(out / res["artifacts"]["texture"]))[:, :, ::-1]
    uv = np.column_stack([mesh.visual.uv[:, 0], 1 - mesh.visual.uv[:, 1]])  # trimesh v-up -> top-row origin
    cols = _sample(tex, uv)
    strip = render_views(np.asarray(mesh.vertices), np.asarray(mesh.faces), cols)
    cv2.imwrite(str(out / "qa_turntable.png"), strip[:, :, ::-1])
    print("mesh:", len(mesh.vertices), "vertices,", len(mesh.faces), "faces")
    print("\n".join(meta["log"]))
    return 0


def _sample(tex, uv):
    import numpy as np

    from ai.texture_projection import bilinear

    h, w = tex.shape[:2]
    return bilinear(tex, np.column_stack([uv[:, 0] * w, uv[:, 1] * h]) - 0.5).astype("float32")


if __name__ == "__main__":
    sys.exit(main())
