"""Create a private offline manual 2D annotation panel; hidden points stay invisible."""

import argparse
import base64
import json
import zipfile
from pathlib import Path

from scripts.inspect_london_face_set import private_output, verify_manifest_archive

HTML = r"""<!doctype html><meta charset="utf-8"><title>Private 2D nasal annotation</title><meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'none'">
<style>body{font:16px system-ui;background:#15191f;color:#eee;margin:24px}canvas{cursor:crosshair}button,input,select{padding:8px;margin:4px}aside{display:inline-block;width:340px;vertical-align:top}pre{white-space:pre-wrap}</style>
<h1>Private London 2D annotation — unverified until reviewer approval</h1>
<p>No 3D ground truth. Mark only visible anatomy; invisible landmarks must remain visible=false. Coordinates are original-image pixels. No point is visible or approved by default. Face anchors allow profile fitting; hidden eye corners must remain invisible.</p>
<div id="views"></div><canvas id="canvas" width="675" height="675"></canvas><aside>
<select id="point"></select><label><input id="visible" type="checkbox">Visible in this view</label>
<button id="hide">Mark invisible</button><br><input id="reviewer" placeholder="Reviewer / Team Lead">
<label><input id="approve" type="checkbox">I reviewed points, hidden visibility and view roles; exactly one face is present in each reviewed view</label>
<button id="save">Save versioned annotation</button><pre id="status"></pre></aside>
<script>
const data=DATA, names=POINT_NAMES;
const canvas=document.getElementById('canvas'),ctx=canvas.getContext('2d'),select=document.getElementById('point'),rows={};let role=Object.keys(data.views)[0],image=new Image();
for(const n of names){let option=document.createElement('option');option.textContent=n;select.append(option)}
for(const v in data.views){rows[v]=Object.fromEntries(names.map(n=>[n,{xy:null,visible:false,review_status:'unverified'}]));let b=document.createElement('button');b.textContent=v;b.onclick=()=>{role=v;load()};document.getElementById('views').append(b)}
function draw(){ctx.drawImage(image,0,0,675,675);for(const [name,p] of Object.entries(rows[role])){if(!p.xy||!p.visible)continue;let x=p.xy[0]*675/data.views[role].width,y=p.xy[1]*675/data.views[role].height;ctx.fillStyle='#ff6655';ctx.beginPath();ctx.arc(x,y,4,0,7);ctx.fill();ctx.fillText(name,x+7,y)}document.getElementById('visible').checked=rows[role][select.value].visible;document.getElementById('status').textContent=JSON.stringify({subject:data.subject_id,view:role,point:select.value,...rows[role][select.value]},null,2)}
function load(){image.onload=draw;image.src=data.views[role].image}
canvas.onclick=e=>{document.getElementById('approve').checked=false;let r=canvas.getBoundingClientRect();rows[role][select.value]={xy:[(e.clientX-r.left)/r.width*data.views[role].width,(e.clientY-r.top)/r.height*data.views[role].height],visible:true,review_status:'unverified'};draw()};
select.onchange=draw;document.getElementById('hide').onclick=()=>{document.getElementById('approve').checked=false;rows[role][select.value].visible=false;draw()};document.getElementById('visible').onchange=e=>{document.getElementById('approve').checked=false;if(!rows[role][select.value].xy&&e.target.checked)return e.target.checked=false;rows[role][select.value].visible=e.target.checked;draw()};
document.getElementById('save').onclick=()=>{let reviewer=document.getElementById('reviewer').value.trim(),approved=document.getElementById('approve').checked;if(approved&&!reviewer)return alert('Reviewer required');let views={};for(const [role,points] of Object.entries(rows)){if(!Object.values(points).some(p=>p.xy!==null))continue;views[role]={image_sha256:data.views[role].image_sha256,width:data.views[role].width,height:data.views[role].height,review_status:approved?'approved':'unverified',face_count:approved?1:null,points:Object.fromEntries(Object.entries(points).map(([name,p])=>[name,{...p,review_status:approved?'approved':'unverified'}]))}}if(approved&&Object.keys(views).length===0)return alert('No annotated views to approve');let doc={subject_id:data.subject_id,protocol_version:'london-nose-face-2d-v2',review_status:approved?'approved':'unverified',reviewer,reviewed_at:new Date().toISOString(),reference_kind:'manual_2d_observations_not_3d',views};let url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)],{type:'application/json'}));let a=document.createElement('a');a.href=url;a.download=data.subject_id+'.nose-2d.v2.json';a.click();URL.revokeObjectURL(url)};load();
</script>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--subject", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mapping", default="/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json")
    args = p.parse_args()
    manifest = json.loads(Path(args.manifest).read_text())
    verify_manifest_archive(manifest)
    rows = [r for r in manifest["files"] if r["subject_id"] == args.subject]
    if not rows:
        raise ValueError("unknown anonymous subject")
    if any(row["split"] != "development" for row in rows):
        raise ValueError("annotation_panel_development_split_only")
    data = dict(subject_id=args.subject, views={})
    with zipfile.ZipFile(manifest["archive_path"]) as archive:
        for row in rows:
            data["views"][row["view"]] = dict(
                image_sha256=row["image_sha256"],
                width=1350,
                height=1350,
                image="data:image/jpeg;base64," + base64.b64encode(archive.read(row["zip_member"])).decode(),
            )
    path = private_output(args.output)
    names = [row["name"] for row in json.loads(Path(args.mapping).read_text())["points"]]
    path.write_text(HTML.replace("DATA", json.dumps(data)).replace("POINT_NAMES", json.dumps(names)))
    path.chmod(0o600)
    print(path)


if __name__ == "__main__":
    main()
