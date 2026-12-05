"""Create UNVERIFIED surface-picked nasal landmark/ROI candidates for Berkan review.

Picks are taken from actual rendered surface pixels, never copied FaceVerse IDs.
Geodesic ROI and geometric mirror hypotheses are candidates, not anatomy evidence.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.visibility import render_mesh
from scripts.flame_template_qa import PICKER
from scripts.inspect_london_face_set import private_output

COLORS = {
    "nasion": (90, 180, 255),
    "pronasale": (255, 80, 80),
    "subnasale": (60, 245, 155),
    "alare_left": (255, 200, 60),
    "alare_right": (220, 90, 255),
    "columella": (255, 140, 60),
}
ROI_COLORS = {
    "dorsal_hump": (255, 100, 80),
    "tip": (255, 190, 60),
    "alar_left": (70, 230, 130),
    "alar_right": (60, 180, 255),
    "bridge": (190, 90, 245),
}


def candidates(vertices, faces, picks):
    _, ids, bary, _ = render_mesh(vertices, faces, 1024, 0, 0)
    _, bottom_ids, bottom_bary, _ = render_mesh(vertices, faces, 1024, 0, -55)
    # Explicit visual surface picks on the 1024px renders inspected by the coding agent.
    # All anatomical and detector correspondences remain UNVERIFIED until Team Lead approval.
    rows = []
    for name, x, y, detector, view in picks:
        map_ids, map_bary = (bottom_ids, bottom_bary) if view == "underside" else (ids, bary)
        face = int(map_ids[y, x])
        if face < 0:
            raise ValueError("surface pick misses mesh: " + name)
        corner = int(np.argmax(map_bary[y, x]))
        vertex = int(faces[face, corner])
        rows.append(
            dict(
                name=name,
                vertex_index=vertex,
                xyz=vertices[vertex].tolist(),
                face_index=face,
                barycentric=np.eye(3)[corner].tolist(),
                detector_index=detector,
                region="nose" if name in COLORS else "face",
                review_status="unverified",
                source=dict(
                    method="visual_render_surface_pick_nearest_triangle_corner",
                    view=view,
                    pixel=[x, y],
                    render_size=1024,
                ),
            )
        )
    return rows


def candidate_regions(vertices, faces, rows):
    edges = np.unique(
        np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0
    )
    length = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    graph = coo_matrix(
        (
            np.tile(length, 2),
            (np.concatenate((edges[:, 0], edges[:, 1])), np.concatenate((edges[:, 1], edges[:, 0]))),
        ),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    lm = {r["name"]: r["vertex_index"] for r in rows}
    hump = (vertices[lm["nasion"]] + vertices[lm["pronasale"]]) * 0.5
    hump_id = int(cKDTree(vertices).query(hump)[1])
    bridge = vertices[lm["nasion"]] * 0.75 + vertices[lm["pronasale"]] * 0.25
    bridge_id = int(cKDTree(vertices).query(bridge)[1])
    centers = {
        "dorsal_hump": hump_id,
        "tip": lm["pronasale"],
        "alar_left": lm["alare_left"],
        "alar_right": lm["alare_right"],
        "bridge": bridge_id,
    }
    radii = {"dorsal_hump": 0.025, "tip": 0.018, "alar_left": 0.014, "alar_right": 0.014, "bridge": 0.019}
    weights = {}
    for name, center in centers.items():
        distance = dijkstra(graph, indices=center, directed=False)
        x = np.clip(1 - distance / radii[name], 0, 1)
        weights[name] = x * x * (3 - 2 * x)
    # These hypotheses intentionally have no ready RegionMasks binding or clinical scale.
    mirror = vertices.copy()
    mirror[:, 0] *= -1
    distance, index = cKDTree(vertices).query(mirror)
    pairs = [
        [int(i), int(index[i])]
        for i in range(len(vertices))
        if vertices[i, 0] > 1e-7 and index[index[i]] == i and distance[i] < 0.002
    ]
    return weights, dict(
        centers=centers,
        radii_model_units=radii,
        mirror_pairs=pairs,
        mirror_method="mutual_nearest_reflection_UNVERIFIED_not_topological_proof",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument(
        "--surface-picks", required=True, help="Private JSON render-pixel picks; never commit annotations"
    )
    args = p.parse_args()
    out = private_output(Path(args.output) / "mapping.unverified.v1.json").parent
    arrays, meta = load_asset()
    vertices = arrays["v_template"]
    faces = arrays["f"]
    rows = candidates(vertices, faces, json.loads(Path(args.surface_picks).read_text()))
    weights, roi = candidate_regions(vertices, faces, rows)
    document = dict(
        model_sha256=meta["weights_sha256"],
        protocol_version="flame-open-nose-candidate-v1",
        review_status="unverified",
        reviewer=None,
        production_allowed=False,
        coordinate_frame_reviewed=False,
        view_policy_reviewed=False,
        points=rows,
        roi=roi,
        notes="Candidate visual surface picks and geodesic regions require Berkan/Team Lead review.",
    )
    (out / "mapping.unverified.v1.json").write_text(json.dumps(document, indent=2))
    np.savez(out / "roi.unverified.v1.npz", **weights)
    colors = np.full((len(vertices), 3), [190, 183, 174], float)
    for name, w in weights.items():
        colors = colors * (1 - 0.65 * w[:, None]) + np.asarray(ROI_COLORS[name]) * 0.65 * w[:, None]
    sheets = []
    individual = {name: [] for name in COLORS}
    for view, yaw, pitch in [
        ("front", 0, 0),
        ("right45", 45, 0),
        ("left45", -45, 0),
        ("right_profile", 90, 0),
        ("left_profile", -90, 0),
        ("underside", 0, -55),
    ]:
        rgb, ids, bary, projected = render_mesh(vertices, faces, 640, yaw, pitch)
        keep = ids >= 0
        overlay = rgb.copy()
        overlay[keep] = np.clip(
            (colors[faces[ids[keep]]] * bary[keep, :, None]).sum(1) * 0.75 + rgb[keep] * 0.25, 0, 255
        )
        im = Image.fromarray(overlay)
        d = ImageDraw.Draw(im)
        d.text((12, 12), view + " | UNVERIFIED candidates", fill="white")
        for row in rows:
            if row["name"] not in COLORS:
                continue
            x, y, z = projected[row["vertex_index"]]
            # Hollow markers indicate projected points, including hidden counterparts.
            d.ellipse((x - 4, y - 4, x + 4, y + 4), outline=COLORS[row["name"]], width=2)
            d.text((x + 7, y - 8), row["name"] + " v" + str(row["vertex_index"]), fill=COLORS[row["name"]])
            single = Image.fromarray(rgb.copy())
            sd = ImageDraw.Draw(single)
            sd.ellipse((x - 7, y - 7, x + 7, y + 7), outline=COLORS[row["name"]], width=3)
            sd.text(
                (12, 12), f"UNVERIFIED {row['name']} | {view} | vertex {row['vertex_index']}", fill="white"
            )
            sd.text((12, 34), "xyz " + str([round(v, 6) for v in row["xyz"]]), fill="white")
            individual[row["name"]].append(single)
        im.save(out / (view + ".png"))
        sheets.append(im)
    sheet = Image.new("RGB", (640 * 3, 640 * 2))
    for i, im in enumerate(sheets):
        sheet.paste(im, ((i % 3) * 640, (i // 3) * 640))
    sheet.save(out / "nose_roi_six_views.unverified.png")
    for name, tiles in individual.items():
        sheet = Image.new("RGB", (640 * 3, 640 * 2))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % 3) * 640, (i // 3) * 640))
        sheet.save(out / (name + ".unverified.png"))
    asset = json.dumps(dict(vertices=vertices.tolist(), faces=faces.tolist(), sha=meta["weights_sha256"]))
    html = PICKER.replace("ASSET", asset).replace("rows=[]", "rows=" + json.dumps(rows))
    html = html.replace(
        "function draw(){", "const roiColors=" + json.dumps(colors.tolist()) + ";\nfunction draw(){"
    )
    html = html.replace(
        "ctx.fillStyle=`rgb(${shade},${shade*.95},${shade*.89})`;",
        "const col=[0,1,2].map(k=>asset.faces[i].reduce((s,j)=>s+roiColors[j][k],0)/3);ctx.fillStyle=`rgb(${col[0]},${col[1]},${col[2]})`;",
    )
    html = html.replace(
        "Official template only — no person reconstruction.",
        "UNVERIFIED candidates — Berkan / Team Lead approval required. Official template only — no person reconstruction.",
    )
    html = html.replace(
        "ctx.fillText(r.name,p[0]+7,p[1]);", 'ctx.fillText(r.name+" v"+r.vertex_index,p[0]+7,p[1]);'
    )
    html = html.replace(
        "let doc={model_sha256:asset.sha,",
        "let doc={coordinate_frame_reviewed:false,view_policy_reviewed:false,production_allowed:false,model_sha256:asset.sha,",
    )
    (out / "surface_picker.html").write_text(html)
    (out / "index.html").write_text(
        '<meta charset="utf-8"><h1>UNVERIFIED FLAME landmark/ROI review</h1><a href="surface_picker.html">Open surface picker</a><p>Projection markers include hidden points; hollow markers are not visibility evidence.</p><img width="100%" src="nose_roi_six_views.unverified.png">'
        + "".join(f'<h2>{name}</h2><img width="100%" src="{name}.unverified.png">' for name in COLORS)
    )
    print(
        json.dumps(
            dict(
                output=str(out),
                review_status="unverified",
                points=[{k: r[k] for k in ("name", "vertex_index", "xyz")} for r in rows[:6]],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
