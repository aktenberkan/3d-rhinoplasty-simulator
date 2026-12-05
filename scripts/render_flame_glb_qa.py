"""Private CPU renders of the actual embedded GLB texture, not vertex-colour approximations."""

import argparse

import numpy as np
from PIL import Image, ImageDraw

from ai.flame2023.texture_projection import bilinear
from ai.flame2023.visibility import render_mesh
from geometry.export import load_editable_glb
from scripts.inspect_london_face_set import private_output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("glb")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    dest = private_output(args.output)
    _, mesh = load_editable_glb(args.glb)
    texture = np.asarray(mesh.visual.material.baseColorTexture)
    uv = np.asarray(mesh.visual.uv).copy()
    uv[:, 1] = 1 - uv[:, 1]
    views = [
        ("front", 0, 0),
        ("right45", 45, 0),
        ("left45", -45, 0),
        ("right_profile", 90, 0),
        ("left_profile", -90, 0),
        ("underside", 0, -55),
    ]
    sheet = Image.new("RGB", (512 * 3, 512 * 2))
    for i, (name, yaw, pitch) in enumerate(views):
        rgb, ids, bary, _ = render_mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces), 512, yaw, pitch)
        keep = ids >= 0
        points = (uv[mesh.faces[ids[keep]]] * bary[keep, :, None]).sum(1)
        rgb[keep] = np.clip(
            bilinear(texture, points * [texture.shape[1] - 1, texture.shape[0] - 1]), 0, 255
        ).astype(np.uint8)
        tile = Image.fromarray(rgb)
        ImageDraw.Draw(tile).text((12, 12), "UNVERIFIED photo fit | " + name, fill="white")
        sheet.paste(tile, ((i % 3) * 512, (i // 3) * 512))
    sheet.save(dest)
    print(dest)


if __name__ == "__main__":
    main()
