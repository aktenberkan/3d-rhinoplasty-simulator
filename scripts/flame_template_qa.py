"""Private official-template QA and an offline surface landmark picker (no CDN)."""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from ai.flame2023.asset_loader import load_asset
from ai.flame2023.model import FlameModel
from ai.flame2023.parameters import SubjectParameters
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import render_mesh
from scripts.inspect_london_face_set import private_output

PICKER = r"""<!doctype html><meta charset="utf-8"><title>FLAME Open surface review</title>
<style>body{font:16px system-ui;background:#15191f;color:#eee;margin:24px}canvas{background:#20252b;cursor:crosshair}input,select,button{padding:8px;margin:4px}pre{white-space:pre-wrap}aside{display:inline-block;vertical-align:top;width:420px;padding:20px}</style>
<h1>FLAME 2023 Open surface correspondence review</h1>
<p>Official template only — no person reconstruction. Select a point on the real surface, then assign its reviewed 2D detector correspondence. Inspect all six views and photo overlays before approval. No indices are inferred.</p>
<div id="views"></div><canvas id="canvas" width="640" height="640"></canvas><aside>
<label>Anatomical name <input id="name" placeholder="nasion"></label><br>
<label>MediaPipe 2D index <input id="detector" type="number" min="0" max="477"></label><br>
<label>Region <select id="region"><option>face</option><option>nose</option></select></label>
<button id="add">Add / update selected point</button><p id="picked">Click the model.</p>
<p>Use visible eye corners, lip corners, chin and nasal anatomy. Silhouette points are view dependent; do not bind a changing contour to a fixed anatomical location.</p>
<input id="reviewer" placeholder="Reviewer name / anonymous review ID"><input id="protocol" value="flame-open-nose-v1">
<label><input id="approved" type="checkbox">I reviewed the surface and the 2D correspondence overlays in all available views.</label>
<button id="save">Export mapping JSON</button><button id="clear">Remove last point</button><pre id="list"></pre></aside>
<script>
const asset=ASSET, canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'), rows=[];
let yaw=0,pitch=0,selected=null,projected=[];
const center=[0,1,2].map(k=>(Math.max(...asset.vertices.map(v=>v[k]))+Math.min(...asset.vertices.map(v=>v[k])))/2);
const extent=Math.max(...[0,1,2].map(k=>Math.max(...asset.vertices.map(v=>v[k]))-Math.min(...asset.vertices.map(v=>v[k]))));
function draw(){
 const a=yaw*Math.PI/180,b=pitch*Math.PI/180,c=Math.cos(a),s=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b);
 projected=asset.vertices.map(v=>{let [x,y,z]=v.map((t,k)=>t-center[k]);let y1=cb*y-sb*z,z1=sb*y+cb*z;return [(c*x+s*z1)*540/extent+320,-y1*540/extent+320,-s*x+c*z1]});
 ctx.fillStyle='#20252b';ctx.fillRect(0,0,640,640);
 const order=asset.faces.map((f,i)=>[f.reduce((t,k)=>t+projected[k][2],0)/3,i]).sort((a,b)=>a[0]-b[0]);
 for(const [_,i] of order){const p=asset.faces[i].map(k=>projected[k]);const u=p[1].map((v,k)=>v-p[0][k]),v=p[2].map((t,k)=>t-p[0][k]);
 let nz=u[0]*v[1]-u[1]*v[0];let q=Math.min(1,Math.abs(nz)/150);let shade=110+90*q;
 ctx.fillStyle=`rgb(${shade},${shade*.95},${shade*.89})`;ctx.beginPath();ctx.moveTo(p[0][0],p[0][1]);ctx.lineTo(p[1][0],p[1][1]);ctx.lineTo(p[2][0],p[2][1]);ctx.closePath();ctx.fill();}
 for(const r of rows){const f=asset.faces[r.face_index];let p=[0,1].map(k=>f.reduce((s,v,j)=>s+projected[v][k]*r.barycentric[j],0));ctx.fillStyle='#ff6655';ctx.beginPath();ctx.arc(...p,4,0,7);ctx.fill();ctx.fillText(r.name,p[0]+7,p[1]);}
}
for(const [label,y,p] of [['Front',0,0],['+45',45,0],['+90',90,0],['-45',-45,0],['-90',-90,0],['Underside',0,-55]]){
 let el=document.createElement('button');el.textContent=label;el.onclick=()=>{yaw=y;pitch=p;draw()};document.getElementById('views').append(el);}
canvas.onclick=e=>{const rect=canvas.getBoundingClientRect(),x=(e.clientX-rect.left)*640/rect.width,y=(e.clientY-rect.top)*640/rect.height;let nearest=-Infinity;selected=null;
 asset.faces.forEach((f,i)=>{const [a,b,c]=f.map(k=>projected[k]);const d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1]);if(Math.abs(d)<1e-10)return;
 const u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/d,v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/d,w=1-u-v;
 if(Math.min(u,v,w)<0)return;const z=u*a[2]+v*b[2]+w*c[2];if(z>nearest){nearest=z;selected={vertex_index:f[[u,v,w].indexOf(Math.max(u,v,w))],face_index:i,barycentric:[u,v,w],xyz:[0,1,2].map(k=>f.reduce((s,id,j)=>s+asset.vertices[id][k]*[u,v,w][j],0))}}});
 document.getElementById('picked').textContent=selected?JSON.stringify(selected):'No surface at this pixel';};
function list(){document.getElementById('list').textContent=JSON.stringify(rows,null,2);draw()}
document.getElementById('add').onclick=()=>{document.getElementById('approved').checked=false;let name=document.getElementById('name').value.trim(),raw=document.getElementById('detector').value,id=Number(raw);if(!selected||!name||raw===''||!Number.isInteger(id)||id<0||id>477)return alert('Select surface, unique name and a valid 2D index.');const row={...selected,name,detector_index:id,region:document.getElementById('region').value,review_status:'unverified'};const previous=rows.findIndex(r=>r.name===name);if(previous>=0)rows[previous]=row;else rows.push(row);list()};
document.getElementById('clear').onclick=()=>{document.getElementById('approved').checked=false;rows.pop();list()};
document.getElementById('save').onclick=()=>{let reviewer=document.getElementById('reviewer').value.trim(),approved=document.getElementById('approved').checked;if(approved&&(!reviewer||rows.length<10))return alert('At least 10 face+nose points and reviewer required for approval.');
 let doc={model_sha256:asset.sha,protocol_version:document.getElementById('protocol').value,reviewer,review_status:approved?'approved':'unverified',reviewed_at:new Date().toISOString(),points:rows.map(r=>({...r,review_status:approved?'approved':'unverified'}))};let url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}));let a=document.createElement('a');a.href=url;a.download='flame_surface_mapping.json';a.click();URL.revokeObjectURL(url)};
list();</script>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = private_output(Path(args.output) / "qa.json").parent
    start = time.perf_counter()
    arrays, metadata = load_asset()
    model = FlameModel(
        arrays,
        identity_components=metadata["identity_components"],
        basis_layout_source=metadata["basis_layout_source"],
    )
    params = SubjectParameters(model, 1)
    with torch.no_grad():
        vertices = model(params.identity, params.expression, params.pose)[0].numpy()
    faces = arrays["f"]
    tiles = []
    for name, yaw, pitch in [
        ("front", 0, 0),
        ("right45", 45, 0),
        ("right90", 90, 0),
        ("left45", -45, 0),
        ("left90", -90, 0),
        ("underside", 0, -55),
    ]:
        rgb, *_ = render_mesh(vertices, faces, 512, yaw, pitch)
        im = Image.fromarray(rgb)
        ImageDraw.Draw(im).text((12, 12), name + " — official template", fill="white")
        im.save(out / (name + ".png"))
        tiles.append(im)
    sheet = Image.new("RGB", (1536, 1024))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 3) * 512, (i // 3) * 512))
    sheet.save(out / "template_six_views.png")
    variation = Image.new("RGB", (512 * 3, 512 * 2))
    for row, kind in enumerate(("identity", "expression")):
        for col, value in enumerate((-2, 0, 2)):
            with torch.no_grad():
                params.identity.zero_()
                params.expression.zero_()
                getattr(params, kind).view(-1)[0] = value
                v = model(params.identity, params.expression, params.pose)[0].numpy()
            rgb, *_ = render_mesh(v, faces, 512)
            tile = Image.fromarray(rgb)
            ImageDraw.Draw(tile).text((12, 12), f"{kind} component 0: {value}", fill="white")
            variation.paste(tile, (col * 512, row * 512))
    variation.save(out / "parameter_variations.png")
    asset = json.dumps(dict(vertices=vertices.tolist(), faces=faces.tolist(), sha=metadata["weights_sha256"]))
    (out / "surface_picker.html").write_text(PICKER.replace("ASSET", asset))
    report = dict(
        asset=metadata,
        reference_kind="official_template_not_person_fit",
        mesh=mesh_integrity(vertices, faces),
        elapsed_seconds=time.perf_counter() - start,
        review_status="pending",
        runtime_device="cpu",
    )
    (out / "qa.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "asset"}, indent=2))


if __name__ == "__main__":
    main()
