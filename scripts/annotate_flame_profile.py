"""Create a private, fully offline named profile annotation page. No external requests."""

import argparse
import json
from pathlib import Path

from PIL import Image

from ai.flame2023.preview_adapter import prepare_image
from ai.flame2023.preview_contours import PROFILE_ANCHORS
from scripts.inspect_london_face_set import private_output


def create_page(image, output):
    root = private_output(output / "index.html").parent
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    prepared = prepare_image(image)
    Image.fromarray(prepared["image"]).save(root / "source.png")
    manifest = {k: v for k, v in prepared.items() if k != "image"}
    manifest.update(
        coordinate_frame="exif_transposed_working_pixels", review_status="human_2d_only_not_3d_anatomy"
    )
    (root / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    page = """<!doctype html><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'">
<title>Private profile annotation</title>
<style>body{background:#181c24;color:#fff;font:16px system-ui}canvas{max-width:80vw;max-height:80vh;cursor:crosshair}button{padding:12px;margin:8px}</style>
<h1>Private 2D profile anchors</h1><p>Click the named visible point. These are observations, not approved 3D anatomy.
Do not guess hidden points. Capture a clearer profile if any required point is hidden.</p>
<p id="prompt"></p><button id="undo">Undo</button><button id="save" disabled>Save annotation JSON</button><br><canvas id="canvas"></canvas>
<script>
const manifest=MANIFEST, names=NAMES, points={};
const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d'),img=new Image();
function draw(){ctx.drawImage(img,0,0);for(const [name,p] of Object.entries(points)){ctx.fillStyle='#ffdd33';ctx.beginPath();ctx.arc(...p,5,0,2*Math.PI);ctx.fill();ctx.fillText(name,p[0]+8,p[1]);}
 document.querySelector('#prompt').textContent='Next: '+(names[Object.keys(points).length]||'complete');document.querySelector('#save').disabled=Object.keys(points).length!==names.length;}
img.onload=()=>{canvas.width=img.width;canvas.height=img.height;draw()};img.src='source.png';
canvas.onclick=e=>{const name=names[Object.keys(points).length];if(!name)return;const r=canvas.getBoundingClientRect();points[name]=[(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];draw()};
document.querySelector('#undo').onclick=()=>{delete points[Object.keys(points).at(-1)];draw()};
document.querySelector('#save').onclick=()=>{const url=URL.createObjectURL(new Blob([JSON.stringify({...manifest,points},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download='profile_annotation.private.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};
</script>"""
    page = page.replace("MANIFEST", json.dumps(manifest)).replace("NAMES", json.dumps(PROFILE_ANCHORS))
    (root / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    create_page(args.image, args.output)
