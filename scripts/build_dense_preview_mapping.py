"""Build a denser unverified FLAME-2023 <-> MediaPipe 478 preview mapping outside Git.

All points are strictly marked review_status='unverified' and production_allowed=False.
Only skin-component-0 surface vertices are selected so eye corners and alar wings do not
fall onto eyeballs or recessed crevices.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.visibility import normals

DEFAULT_BASE_MAPPING = Path("/tmp/flame2023-private/nose-review/mapping.unverified.v1.json")
DEFAULT_OUT_MAPPING = Path("/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json")

# Pairs: (name, detector_index, vertex_index, region)
# Selected on FLAME2023 v_template connected component 0 (head/facial skin) and visually verified.
DENSE_PREVIEW_SPECS: tuple[tuple[str, int, int, str], ...] = (
    # Core & extended nasal correspondences
    ("nasion", 168, 3560, "nose"),
    ("nose_bridge_upper", 6, 3518, "nose"),
    ("nose_rhinion", 197, 3548, "nose"),
    ("nose_dorsum_lower", 195, 3521, "nose"),
    ("nose_supratip", 5, 3508, "nose"),
    ("nose_tip_apex", 4, 3564, "nose"),
    ("pronasale", 1, 3563, "nose"),
    ("columella", 94, 3575, "nose"),
    ("subnasale", 2, 3507, "nose"),
    ("alare_left", 358, 2057, "nose"),
    ("alare_right", 129, 3092, "nose"),
    ("alar_wing_left", 279, 1609, "nose"),
    ("alar_wing_right", 49, 2745, "nose"),
    # Eyes & eyelids (strictly skin component 0; avoids eyeball components 1 & 2)
    ("eye_outer_right", 33, 2448, "face"),
    ("eye_inner_right", 133, 2509, "face"),
    ("eye_upper_right", 159, 2496, "face"),
    ("eye_lower_right", 145, 2294, "face"),
    ("eye_outer_left", 263, 1195, "face"),
    ("eye_inner_left", 362, 1358, "face"),
    ("eye_upper_left", 386, 1345, "face"),
    ("eye_lower_left", 374, 882, "face"),
    # Eyebrows
    ("brow_inner_right", 107, 3788, "face"),
    ("brow_mid_right", 105, 338, "face"),
    ("brow_outer_right", 70, 3159, "face"),
    ("brow_inner_left", 336, 3912, "face"),
    ("brow_mid_left", 334, 27, "face"),
    ("brow_outer_left", 300, 2140, "face"),
    # Mouth & lips
    ("mouth_right", 61, 2829, "face"),
    ("mouth_left", 291, 1712, "face"),
    ("lip_upper_center", 0, 3543, "face"),
    ("lip_lower_center", 17, 3511, "face"),
    # Forehead, anterior cheeks/malar, preauricular ear-face seam, jawline & chin
    ("forehead_center", 10, 3550, "face"),
    ("malar_lateral_right", 116, 2400, "face"),
    ("malar_lateral_left", 345, 1088, "face"),
    ("cheek_prom_right", 50, 3117, "face"),
    ("cheek_prom_left", 280, 2082, "face"),
    ("temple_right", 127, 920, "face"),
    ("temple_left", 356, 213, "face"),
    ("zygoma_right", 234, 1050, "face"),
    ("zygoma_left", 454, 271, "face"),
    ("cheek_mid_right", 93, 853, "face"),
    ("cheek_mid_left", 323, 171, "face"),
    ("jaw_upper_right", 132, 612, "face"),
    ("jaw_upper_left", 361, 62, "face"),
    ("gonion_right", 172, 3386, "face"),
    ("gonion_left", 397, 3582, "face"),
    ("jaw_mid_right", 136, 3468, "face"),
    ("jaw_mid_left", 365, 3722, "face"),
    ("chin_side_right", 149, 3410, "face"),
    ("chin_side_left", 378, 3626, "face"),
    ("chin", 152, 3400, "face"),
)


def main_head_skin_mask(vertex_count: int, faces: np.ndarray) -> np.ndarray:
    adj = [[] for _ in range(vertex_count)]
    for a, b, c in faces:
        adj[a].extend((b, c))
        adj[b].extend((a, c))
        adj[c].extend((a, b))
    comp = np.full(vertex_count, -1, dtype=int)
    stack = [0]
    comp[0] = 0
    while stack:
        u = stack.pop()
        for w in adj[u]:
            if comp[w] < 0:
                comp[w] = 0
                stack.append(w)
    return comp == 0


def pick_face_barycentric(
    vertex_index: int, faces: np.ndarray, vertices: np.ndarray
) -> tuple[int, list[float]]:
    face_ids, corners = np.nonzero(faces == vertex_index)
    if len(face_ids) == 0:
        raise ValueError(f"vertex {vertex_index} has no incident triangles")
    tris = vertices[faces[face_ids]]
    tri_n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    tri_n /= np.maximum(np.linalg.norm(tri_n, axis=1, keepdims=True), 1e-12)
    v_n = normals(vertices, faces)[vertex_index]
    best = int(np.argmax(tri_n @ v_n))
    bary = [0.0, 0.0, 0.0]
    bary[int(corners[best])] = 1.0
    return int(face_ids[best]), bary


def build_mapping(base_path: Path, out_path: Path) -> dict:
    if any((p / ".git").exists() for p in (out_path.resolve(), *out_path.resolve().parents)):
        raise ValueError("private mapping output must live outside Git")
    arrays, meta = load_asset()
    vertices = arrays["v_template"]
    faces = arrays["f"]
    skin_mask = main_head_skin_mask(len(vertices), faces)

    base_doc = json.loads(base_path.read_text()) if base_path.is_file() else {}
    base_roi = base_doc.get("roi")

    points = []
    for name, det_idx, v_idx, region in DENSE_PREVIEW_SPECS:
        if not skin_mask[v_idx]:
            raise ValueError(f"point {name} vertex {v_idx} is not on main skin component 0")
        face_idx, bary = pick_face_barycentric(v_idx, faces, vertices)
        points.append(
            {
                "name": name,
                "vertex_index": int(v_idx),
                "xyz": [float(x) for x in vertices[v_idx]],
                "face_index": face_idx,
                "barycentric": bary,
                "detector_index": int(det_idx),
                "region": region,
                "review_status": "unverified",
                "source": {
                    "method": "template_skin_comp0_symmetric_mediapipe478_candidate",
                    "derived_from": str(base_path.name) if base_path.is_file() else "template",
                },
            }
        )

    doc = {
        "model_sha256": meta["weights_sha256"],
        "protocol_version": "flame-open-preview-dense-v1",
        "review_status": "unverified",
        "reviewer": None,
        "production_allowed": False,
        "coordinate_frame_reviewed": False,
        "view_policy_reviewed": False,
        "points": points,
        "notes": (
            "Dense unverified preview-only mapping on FLAME2023 v_template skin component 0. "
            "Never approved for production or clinical measurement."
        ),
    }
    if base_roi is not None:
        doc["roi"] = base_roi

    # Validate structural compatibility with SurfaceLandmarks(allow_unverified=True).
    lm = SurfaceLandmarks(doc, faces, meta["weights_sha256"], allow_unverified=True)
    if not lm.experimental_unverified:
        raise AssertionError("dense preview mapping must remain experimental_unverified=True")

    out_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    out_path.write_text(json.dumps(doc, indent=2))
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE_MAPPING)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_MAPPING)
    args = parser.parse_args()
    doc = build_mapping(args.base, args.out)
    nose_count = sum(1 for p in doc["points"] if p["region"] == "nose")
    face_count = sum(1 for p in doc["points"] if p["region"] == "face")
    print(f"wrote {args.out}: {len(doc['points'])} points (nose={nose_count}, face={face_count})")


if __name__ == "__main__":
    main()
