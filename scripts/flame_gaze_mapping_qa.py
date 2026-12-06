"""Private UNVERIFIED gaze poles from actual rigid FLAME components; no guessed vertex IDs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ai.flame2023.asset_loader import load_asset, sha256_file
from ai.flame2023.visibility import render_mesh
from scripts.flame_template_qa import PICKER
from scripts.inspect_london_face_set import private_output

SOURCE = "https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_landmark/tensors_to_face_landmarks_with_attention.pbtxt"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mapping", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = private_output(Path(args.output) / "mapping.gaze.unverified.v1.json").parent
    if (out / "mapping.gaze.unverified.v1.json").exists():
        raise FileExistsError("choose a new private gaze review directory")
    arrays, asset = load_asset()
    v, f = arrays["v_template"], arrays["f"]
    document = json.loads(Path(args.mapping).read_text())
    if document["model_sha256"] != asset["weights_sha256"]:
        raise ValueError("mapping model hash mismatch")
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, labels = connected_components(
        coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))), directed=False
    )
    body = int(np.bincount(labels).argmax())
    body_ids = np.flatnonzero(labels == body)
    changes = []
    original = {r["name"]: dict(r) for r in document["points"]}
    for row in document["points"]:
        if row["name"].startswith("eye_") and labels[row["vertex_index"]] != body:
            point = np.asarray(row["xyz"])
            new = int(body_ids[np.linalg.norm(v[body_ids] - point, axis=1).argmin()])
            face, corner = np.argwhere(f == new)[0]
            changes.append(
                dict(
                    name=row["name"],
                    old_component=int(labels[row["vertex_index"]]),
                    new_component=body,
                    displacement_model_units=float(np.linalg.norm(v[new] - point)),
                )
            )
            row.update(
                vertex_index=new,
                face_index=int(face),
                barycentric=np.eye(3)[corner].tolist(),
                xyz=v[new].tolist(),
                source=dict(
                    method="nearest_skin_component_candidate_not_anatomical_approval",
                    previous_mapping_sha256=sha256_file(args.mapping),
                ),
            )
    for side, corner_name, detector in [("right", "eye_outer_right", 468), ("left", "eye_outer_left", 473)]:
        anchor = np.asarray(original[corner_name]["xyz"])
        components = [i for i in np.unique(labels) if i != body]
        component = min(components, key=lambda i: np.linalg.norm(v[labels == i].mean(0) - anchor))
        ids = np.flatnonzero(labels == component)
        joint = int(arrays["weights"][ids].mean(0).argmax())
        if not np.all(arrays["weights"][ids, joint] > 0.999):
            raise ValueError("component is not rigidly joint-skinned")
        center = arrays["J_regressor"][joint] @ v
        # Exact intersection of the +Z center ray with the real component triangles.
        hits = []
        for face in np.flatnonzero(np.all(labels[f] == component, axis=1)):
            tri = v[f[face]]
            matrix = np.vstack((tri[:, :2].T, np.ones(3)))
            if abs(np.linalg.det(matrix)) < 1e-14:
                continue
            bary = np.linalg.solve(matrix, np.r_[center[:2], 1])
            if np.min(bary) >= -1e-9:
                bary = np.maximum(bary, 0)
                bary /= bary.sum()
                point = bary @ tri
                if point[2] > center[2]:
                    hits.append((point[2], int(face), bary, point))
        if not hits:
            raise ValueError("gaze pole misses component surface")
        _, face, bary, point = max(hits, key=lambda r: r[0])
        document["points"].append(
            dict(
                name="iris_center_" + side,
                detector_index=detector,
                face_index=face,
                barycentric=bary.tolist(),
                vertex_index=int(f[face, np.argmax(bary)]),
                xyz=point.tolist(),
                joint_index=joint,
                component_id=int(component),
                region="gaze",
                review_status="unverified",
                source=dict(
                    method="joint_center_positive_Z_ray_actual_component_surface_UNVERIFIED_gaze_pole",
                    detector_schema=SOURCE,
                    association_corner=corner_name,
                ),
            )
        )
    document.update(
        protocol_version="flame-open-gaze-candidate-v1",
        review_status="unverified",
        reviewer=None,
        production_allowed=False,
        gaze_review_status="unverified",
        gaze_reviewer=None,
        source_mapping_sha256=sha256_file(args.mapping),
        component_corrections=changes,
    )
    for row in document["points"]:
        row["review_status"] = "unverified"
    (out / "mapping.gaze.unverified.v1.json").write_text(json.dumps(document, indent=2))
    tiles = []
    for name, yaw, pitch in [
        ("front", 0, 0),
        ("right45", 45, 0),
        ("left45", -45, 0),
        ("right_profile", 90, 0),
        ("left_profile", -90, 0),
        ("underside", 0, -55),
    ]:
        rgb, _, _, proj = render_mesh(v, f, 640, yaw, pitch)
        tile = Image.fromarray(rgb)
        draw = ImageDraw.Draw(tile)
        draw.text((10, 10), "UNVERIFIED gaze poles / skin corner correction | " + name, fill="white")
        for row in document["points"]:
            if not (row["name"].startswith("eye_") or row.get("region") == "gaze"):
                continue
            xy = (proj[f[row["face_index"]]] * np.asarray(row["barycentric"])[:, None]).sum(0)
            x, y = xy[:2]
            color = "cyan" if row.get("region") == "gaze" else "yellow"
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), outline=color, width=2)
            draw.text((x + 5, y), row["name"], fill=color)
        tiles.append(tile)
    sheet = Image.new("RGB", (1920, 1280))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % 3) * 640, (i // 3) * 640))
    sheet.save(out / "gaze_six_views.unverified.png")
    html = PICKER.replace(
        "ASSET", json.dumps(dict(vertices=v.tolist(), faces=f.tolist(), sha=asset["weights_sha256"]))
    ).replace("rows=[]", "rows=" + json.dumps(document["points"]))
    # The generic point picker cannot grant the separate gaze review gate.
    html = html.replace(
        "let doc={model_sha256:asset.sha,",
        'let doc={gaze_review_status:"unverified",gaze_reviewer:null,production_allowed:false,model_sha256:asset.sha,',
    )
    (out / "surface_picker.html").write_text(html)
    (out / "index.html").write_text(
        '<meta charset="utf-8"><h1>UNVERIFIED gaze/skin mapping candidates</h1><p>Topology/ray-derived hypotheses, not approved iris or eyelid anatomy. Cyan=gaze pole; yellow=skin eye corner. Hidden projections are not visibility evidence.</p><a href="surface_picker.html">Inspect surface points/coordinates</a><img width="100%" src="gaze_six_views.unverified.png">'
    )
    print(
        json.dumps(
            dict(review_status="unverified", component_corrections=changes, points=len(document["points"]))
        )
    )


if __name__ == "__main__":
    main()
