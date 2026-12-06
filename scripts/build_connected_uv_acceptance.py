"""Private same-input baseline/final visual pack, independent GLB/UV verification.

This script reads explicit local run paths. It never fits a benchmark or uploads
anything. Run with --baseline RUN --final RUN --output PRIVATE_DIRECTORY.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image, ImageDraw

from ai.flame2023.mesh_export import export_checked
from ai.flame2023.validation import mesh_integrity
from ai.flame2023.visibility import render_mesh
from scripts.evaluate_p2_p3_texture import render_textured_mesh
from scripts.inspect_london_face_set import private_output

VIEWS = [('front', 0), ('right45', 45), ('left45', -45),
         ('right_profile_INFERRED', 90), ('left_profile_INFERRED', -90), ('posterior_SYNTHETIC', 180)]


def verify_glb(path):
    raw = path.read_bytes()
    n = struct.unpack_from('<I', raw, 12)[0]
    tree = json.loads(raw[20:20 + n])
    binary = raw[28 + n:]
    assert len(tree['meshes']) == len(tree['materials']) == len(tree['images']) == 1
    assert len(tree['textures']) == 1
    assert 'uri' not in tree['images'][0]
    image_view = tree['bufferViews'][tree['images'][0]['bufferView']]
    offset = image_view.get('byteOffset', 0)
    image = Image.open(io.BytesIO(binary[offset:offset + image_view['byteLength']]))
    assert image.size == (2048, 2048)
    scene = trimesh.load(path, force='scene', process=False)
    mesh = next(iter(scene.geometry.values()))
    assert np.isfinite(mesh.vertices).all() and np.isfinite(mesh.vertex_normals).all()
    assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.vertices)
    assert mesh.visual.uv.min() >= 0 and mesh.visual.uv.max() <= 1
    assert np.linalg.norm(mesh.vertex_normals, axis=1).min() > 0
    return dict(sha256=hashlib.sha256(raw).hexdigest(), embedded_image_dimensions=list(image.size),
                meshes=1, materials=1, images=1, textures=1, vertices=len(mesh.vertices), faces=len(mesh.faces),
                uv_finite_and_in_bounds=True, embedded_only=True)


def uv_overlap_report(uv, faces, size):
    """Spatial hash + independent OpenCV convex intersection, including same-chart pairs."""
    triangles = np.asarray(uv[faces] * size, np.float32)
    grid = {}
    overlaps = []
    max_area = 0.0
    for fi, tri in enumerate(triangles):
        low = np.floor(tri.min(0) / 32).astype(int)
        high = np.floor(tri.max(0) / 32).astype(int)
        bins = [(x, y) for x in range(low[0], high[0] + 1) for y in range(low[1], high[1] + 1)]
        candidates = set()
        for cell in bins:
            candidates.update(grid.get(cell, ()))
        for other in candidates:
            area, _ = cv2.intersectConvexConvex(tri, triangles[other])
            if area > 0.01:  # ignore float32 edge noise under 1/100 pixel squared
                overlaps.append([other, fi, float(area)])
                max_area = max(max_area, area)
        for cell in bins:
            grid.setdefault(cell, []).append(fi)
    return dict(method='independent_cv2_triangle_intersections_spatial_hash',
                overlap_pairs=len(overlaps), max_overlap_pixel_area=float(max_area),
                tolerance_pixel_area=0.01, examples=overlaps[:20])


def label(image, title):
    out = Image.fromarray(image)
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 38), fill='#172128')
    draw.text((12, 12), title, fill='white')
    return out


def build(baseline, final, output):
    root = private_output(output)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ['glb', 'textures', 'renders_2k', 'closeups', 'diagnostics']:
        (root / name).mkdir(mode=0o700)
    mesh_b = next(iter(trimesh.load(baseline / 'flame_experimental_UNVERIFIED.glb', force='scene', process=False).geometry.values()))
    mesh_f = next(iter(trimesh.load(final / 'flame_experimental_UNVERIFIED.glb', force='scene', process=False).geometry.values()))
    uv_f = np.asarray(mesh_f.visual.uv) * [1, -1] + [0, 1]
    uv_b = np.asarray(mesh_b.visual.uv) * [1, -1] + [0, 1]
    textures = {}
    for name, file in [('observed', 'albedo_UNVERIFIED.png'), ('completed', 'albedo_completed_UNVERIFIED.png')]:
        textures[name] = np.asarray(Image.open(final / file).convert('RGB'))
        Image.fromarray(textures[name]).save(root / 'textures' / f'albedo_{name}_2k.png')
    for file, target in [('texture_provenance_UNVERIFIED.png', 'texture_provenance_2k.png'),
                         ('texture_coverage_UNVERIFIED.png', 'texture_coverage_2k.png'),
                         ('uv_layout_2k.png', 'uv_layout_2k.png')]:
        shutil.copy2(final / file, root / 'textures' / target)
    for file in final.glob('uv_*'):
        shutil.copy2(file, root / 'diagnostics' / file.name)
    for file in ['reconstruction_metadata.json', 'landmarks_UNVERIFIED.json']:
        shutil.copy2(final / file, root / 'diagnostics' / file)
    shutil.copy2(baseline / 'flame_experimental_UNVERIFIED.glb', root / 'glb/baseline.glb')
    shutil.copy2(baseline / 'albedo_UNVERIFIED.png', root / 'textures/baseline_embedded_2k.png')
    for name in ['observed', 'completed']:
        export_checked(root / f'glb/flame_experimental_{name}_2k_UNVERIFIED.glb',
                       mesh_f.vertices, mesh_f.faces, uv_f, textures[name], mesh_f.vertex_normals)
    verifies = {f.name: verify_glb(f) for f in (root / 'glb').glob('*.glb')}
    mapping = np.load(final / 'uv_geometry_mapping.npz')
    source = mapping['source_vertex']
    geometric = np.zeros((int(source.max()) + 1, 3))
    geometric[source] = mesh_f.vertices
    original_faces = source[mesh_f.faces]
    welded = trimesh.Trimesh(geometric, original_faces, process=False)
    components = [dict(vertices=len(m.vertices), faces=len(m.faces), bounds=m.bounds.tolist())
                  for m in welded.split(only_watertight=False)]
    topology = mesh_integrity(geometric, original_faces)
    overlap = uv_overlap_report(uv_f, mesh_f.faces, 2048)
    assert overlap['overlap_pairs'] == 0, overlap
    meta = json.loads((final / 'reconstruction_metadata.json').read_text())
    baseline_tex = np.asarray(Image.open(baseline / 'albedo_completed_UNVERIFIED.png').convert('RGB'))
    contact = Image.new('RGB', (6 * 360, 3 * 390), '#172128')
    nose_contact = Image.new('RGB', (6 * 420, 450), '#172128')
    for i, (view, yaw) in enumerate(VIEWS):
        b = render_textured_mesh(mesh_b.vertices, mesh_b.faces, uv_b, mesh_b.faces, baseline_tex, size=2048, yaw=yaw)
        for name in ['observed', 'completed']:
            image = render_textured_mesh(mesh_f.vertices, mesh_f.faces, uv_f, mesh_f.faces, textures[name], size=2048, yaw=yaw)
            label(image, f'{view} | {name} | EXPERIMENTAL').save(root / f'renders_2k/{name}_{view}_2k.png')
            if name == 'completed':
                contact.paste(label(b, f'BASELINE {view}').resize((360, 360)), (i * 360, 0))
                contact.paste(label(image, f'FINAL {view}').resize((360, 360)), (i * 360, 390))
                # Head-space framing is identical for both meshes and all textures.
                boxes = {'nose': (.38, .31, .62, .54), 'eyes': (.30, .25, .70, .40),
                         'cheeks': (.25, .34, .75, .55), 'jaw_neck': (.25, .46, .75, .86),
                         'ears': (.20, .29, .80, .51), 'hairline': (.28, .08, .72, .30),
                         'posterior_scalp': (.25, .08, .75, .58)}
                if view in ['front', 'right45', 'left45', 'posterior_SYNTHETIC']:
                    for region, box in boxes.items():
                        coords = tuple(int(x * 2048) for x in box)
                        crop = label(image, view).crop(coords)
                        crop.save(root / f'closeups/{region}_{view}.png')
                if i < 3:
                    box = (int(.35 * 2048), int(.26 * 2048), int(.65 * 2048), int(.58 * 2048))
                    nose_contact.paste(Image.fromarray(b).crop(box).resize((420, 420)), (i * 840, 30))
                    nose_contact.paste(Image.fromarray(image).crop(box).resize((420, 420)), (i * 840 + 420, 30))
        clay = render_mesh(mesh_f.vertices, mesh_f.faces, size=2048, yaw=yaw)[0]
        label(clay, f'{view} | clay | same camera').save(root / f'renders_2k/clay_{view}_2k.png')
        base_clay = render_mesh(mesh_b.vertices, mesh_b.faces, size=2048, yaw=yaw)[0]
        label(base_clay, f'{view} | baseline clay').save(root / f'renders_2k/baseline_clay_{view}_2k.png')
        contact.paste(label(clay, f'FINAL CLAY {view}').resize((360, 360)), (i * 360, 780))
        # Color chart correspondence on the actual 3D surface, no private source needed.
        chart_image = np.asarray(Image.open(final / 'uv_layout_2k.png').convert('RGB'))
        chart_render = render_textured_mesh(mesh_f.vertices, mesh_f.faces, uv_f, mesh_f.faces, chart_image, size=1024, yaw=yaw)
        label(chart_render, f'UV charts | {view}').save(root / f'diagnostics/charts_{view}.png')
    contact.save(root / 'contact_sheet.png')
    nose_contact.save(root / 'nose_baseline_final.png')
    # Compare geometry using explicit original topology, independent of UV expansion.
    assert np.array_equal(original_faces.shape, mesh_b.faces.shape)
    # Compare face-corner positions: robust even if original IDs differ from exact-position sorting.
    drift = np.linalg.norm(mesh_f.vertices[mesh_f.faces] - mesh_b.vertices[mesh_b.faces], axis=-1)
    texture_summary = meta['texture_completion']
    total = sum(texture_summary[k] for k in ['observed_texels', 'alternate_view_texels', 'synthetic_texels', 'unobserved_texels'])
    exact = {k: dict(texels=texture_summary[k + '_texels'], percentage=100 * texture_summary[k + '_texels'] / total)
             for k in ['observed', 'alternate_view', 'synthetic', 'unobserved']}
    # Independently verify observed preservation from the four-class map.
    prov = np.asarray(Image.open(root / 'textures/texture_provenance_2k.png'))
    observed = np.all(prov == [34, 197, 94], axis=-1)
    assert np.array_equal(textures['observed'][observed], textures['completed'][observed])
    dimensions = {}
    for directory in ['textures', 'renders_2k']:
        for path in (root / directory).glob('*.png'):
            with Image.open(path) as image:
                dimensions[str(path.relative_to(root))] = list(image.size)
                assert image.size == (2048, 2048)
    report = dict(visual_approval='pending_Berkan', production_allowed=False, mm_to_world=None,
                  baseline_path=str(baseline), final_path=str(final), source_views=meta['source_views'],
                  source_image_dimensions=meta['texture']['source_image_dimensions'],
                  source_resampling=meta['texture']['resampling_method'],
                  glb_verification=verifies, image_dimensions=dimensions,
                  uv_atlas=meta['texture']['uv_atlas'], uv_overlap=overlap,
                  topology=topology, components=components,
                  component_interpretation='head surface + two eyeballs; ears belong to the head component',
                  exact_provenance_occupied_texels=exact,
                  geometry_max_face_corner_drift_model_units=float(drift.max()),
                  zero_edit_nose_preserved=bool(drift.max() == 0),
                  originally_observed_texels_preserved_exactly=True,
                  color_harmonization=meta['texture']['color_harmonization'],
                  contour_refinement=meta['contour_refinement'],
                  timings=meta['timings'],
                  limitations=[
                      'No true profile or rear photographs: these views remain inferred.',
                      'FLAME scalp is not hairstyle geometry; unseen hair is synthetic 2D appearance.',
                      'Semantic regions and ear boundaries are heuristic; they are not anatomical annotations.',
                      'No calibrated scale, clinical accuracy, exact identity or surgical prediction.',
                      'UV seams are chosen by xatlas curvature; anatomical seam placement is not guaranteed.',
                      '2K atlas dimensions do not imply 2K photographic detail everywhere.',
                      'Non-nasal identity candidate is rejected if it exceeds the preservation gates; inspect report.',
                      'No global self-intersection guarantee; orientation and collapse gates are checked.'
                  ])
    (root / 'report.json').write_text(json.dumps(report, indent=2))
    (root / 'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>PRO SICHT private acceptance</title>
<style>body{background:#15242a;color:#e3eeec;font:16px system-ui;margin:24px}a{color:#67dfce}img{max-width:100%}figure{margin:0}p{max-width:1000px}</style>
<h1>PRO SICHT — private visual acceptance</h1><p>EXPERIMENTAL / UNVERIFIED. The photographed nose is preserved at zero edits. Profiles and posterior are inferred. Scale is uncalibrated.</p>
<p><a href="report.json">Measurements, exact provenance, topology and limitations</a> · <a href="../e2e_final/index.html">Real-photo UI acceptance</a> · <a href="../source_overlays/index.html">Source overlays and regional fit</a></p>
<p>Top: baseline. Middle: connected atlas and completed texture. Bottom: final clay. Non-nasal likeness still needs visual approval.</p><img src="contact_sheet.png">
<h2>Nose preservation — baseline / final pairs</h2><img src="nose_baseline_final.png">
<h2>Connected UV layout</h2><img style="max-width:900px" src="textures/uv_layout_2k.png">
<p>Observed = green; alternate view = blue; synthetic = orange; unobserved = purple. Dark atlas padding is excluded.</p><img style="max-width:900px" src="textures/texture_provenance_2k.png">
<h2>Downloads</h2><p><a href="glb/flame_experimental_observed_2k_UNVERIFIED.glb">Observed GLB</a> · <a href="glb/flame_experimental_completed_2k_UNVERIFIED.glb">Completed GLB</a></p>''')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    for key in ['baseline', 'final', 'output']:
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    result = build(args.baseline, args.final, args.output)
    print(json.dumps({k: result[k] for k in ['geometry_max_face_corner_drift_model_units', 'uv_overlap', 'exact_provenance_occupied_texels']}, indent=2))
