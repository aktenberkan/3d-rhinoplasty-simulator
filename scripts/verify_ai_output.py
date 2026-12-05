"""Check one real AI adapter output directory against the integration requirements.

python scripts/verify_ai_output.py outputs/<job_dir>

Complements services.api.results.validate_result (run that too): checks the raw GLB
JSON (one mesh/primitive, single instance, no transforms, embedded image, no external
buffers), hashes from the reloaded buffers, masks, landmarks, width_pairs against
FaceVerse's topological mirror map, eye segments, texture mask semantics and the
truthful defaults (front-view geometry, fusion/segmentation off, scale null).
Exit code 0 only if every check passes. Prints no personal data beyond counts.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def main(out: Path) -> int:
    import cv2
    import numpy as np

    from geometry.export import load_editable_glb
    from geometry.nose_regions import MASK_NAMES, mesh_identity

    results = []

    def check(name, cond, info=""):
        results.append(bool(cond))
        print(("PASS " if cond else "FAIL ") + name + (f"  ({info})" if info else ""))

    raw = (out / "original.glb").read_bytes()
    glb = json.loads(raw[20 : 20 + struct.unpack("<I", raw[12:16])[0]])
    prims = [p for m in glb["meshes"] for p in m["primitives"]]
    check(
        "one mesh, one indexed primitive",
        len(glb["meshes"]) == 1 and len(prims) == 1 and "indices" in prims[0],
    )
    mesh_nodes = [n for n in glb["nodes"] if "mesh" in n]
    check("one scene, mesh instanced once", len(glb["scenes"]) == 1 and len(mesh_nodes) == 1)
    check(
        "no node transforms (identity)",
        all(
            not any(k in n for k in ("translation", "rotation", "scale"))
            and n.get("matrix", IDENTITY) == IDENTITY
            for n in glb["nodes"]
        ),
    )
    check("POSITION, NORMAL, TEXCOORD_0", {"POSITION", "NORMAL", "TEXCOORD_0"} <= set(prims[0]["attributes"]))
    imgs = glb.get("images", [])
    check(
        "texture embedded (bufferView, no uri)",
        len(imgs) == 1 and "bufferView" in imgs[0] and "uri" not in imgs[0],
    )
    check("no external buffers", all("uri" not in b for b in glb["buffers"]))

    _, mesh = load_editable_glb(out / "original.glb")
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    nr = json.loads((out / "nose_regions.json").read_text())
    vh, th = mesh_identity(V, F)
    check(
        "hashes = mesh_identity(reloaded GLB)",
        vh == nr["vertex_order_hash"] and th == nr["topology_id"],
        f"{len(V)} v / {len(F)} f",
    )

    z = np.load(out / "nose_regions.npz")
    check("exactly the five masks", sorted(z.files) == sorted(MASK_NAMES))
    check(
        "masks finite, shape (N,), in [0,1]",
        all(
            z[k].shape == (len(V),) and np.isfinite(z[k]).all() and 0 <= z[k].min() and z[k].max() <= 1
            for k in z.files
        ),
    )
    lm = json.loads((out / "landmarks.json").read_text())["landmarks"]
    names = {"nasion", "pronasale", "subnasale", "alare_left", "alare_right", "columella"}
    check("six landmarks", set(lm) == names)
    check(
        "landmark xyz == reloaded vertex",
        all(np.array_equal(V[v["vertex_index"]], np.asarray(v["xyz"])) for v in lm.values()),
    )
    check(
        "pivot == subnasale vertex",
        np.array_equal(np.asarray(nr["pivot"]), V[lm["subnasale"]["vertex_index"]]),
    )

    P = np.asarray(nr["width_pairs"], dtype=np.int64)
    cx = nr["centerline_x"]
    check(
        "width_pairs +X first, -X second",
        (V[P[:, 0], 0] > cx).all() and (V[P[:, 1], 0] < cx).all(),
        f"{len(P)} pairs",
    )
    check("width_pairs one-to-one", len(np.unique(P)) == P.size)
    meta = json.loads((out / "reconstruction_metadata.json").read_text())
    try:
        from ai.faceverse_adapter import FACEVERSE_NPY

        fvd = np.load(FACEVERSE_NPY, allow_pickle=True).item()
        symm = np.asarray(fvd["symm"]).reshape(-1)
        n_head = int(fvd["ver_inds"][0])
        check(
            "width_pairs = FaceVerse symm map (head order)",
            (P < n_head).all() and (symm[P[:, 0]] == P[:, 1]).all(),
        )
    except FileNotFoundError:
        print("SKIP width_pairs vs FaceVerse symm (model file not present)")
    same = all(np.abs(z[k][P[:, 0]] - z[k][P[:, 1]]).max() <= 1e-12 for k in ("tip", "bridge", "dorsal_hump"))
    alar = np.abs(z["alar_left"][P[:, 0]] - z["alar_right"][P[:, 1]]).max() <= 1e-12
    check("paired mask weights equal (1e-12)", same and alar)
    check(
        "alar masks on their side of centerline",
        (V[z["alar_left"] > 0, 0] > cx).all() and (V[z["alar_right"] > 0, 0] < cx).all(),
    )
    eye0 = meta["vertex_segments"]["left_eye"]["start"]
    check("eyeballs have zero weights", all(z[k][eye0:].max() == 0 for k in z.files))

    gm = cv2.imread(str(out / "texture_generated_mask.png"), cv2.IMREAD_GRAYSCALE)
    head = gm[:, : gm.shape[0]]
    check("template eye cells flagged as generated", (gm[:, gm.shape[0] :] == 255).all())
    check("mask is binary (photo=0 / generated=255)", set(np.unique(gm).tolist()) <= {0, 255})
    check(
        "some but not all head texels are photo-derived",
        0 < (head == 0).mean() < 1,
        f"{meta['texture_photo_fraction_head']:.1%} of head texels",
    )

    check(
        "geometry_source front_view_fit, fusion off",
        meta["geometry_source"] == "front_view_fit" and meta["multiview_fusion"] == "off",
        f"{meta['geometry_source']} / {meta['multiview_fusion']}",
    )
    check("segmentation off", meta["texture_stats"]["segmentation"]["mode"] == "off")
    check(
        "scale null / pending",
        meta["scale"] == {"unit": "mm_estimated", "mm_to_world": None, "source": "pending_calibration"},
    )
    check(
        "weights licence still unconfirmed", meta["license_status"] == "weights_license_requires_confirmation"
    )
    check(
        "geometry from front only, texture from validated views",
        meta.get("geometry_views") == ["front"],
        str(meta.get("texture_views")),
    )
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
