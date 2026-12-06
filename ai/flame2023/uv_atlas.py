"""Local xatlas unwrap with explicit original-vertex and face-order invariants.

xatlas and its Python binding are MIT licensed. No geometry is welded, moved,
or reordered. The atlas is generated on the shared FLAME template once per worker.
"""

import numpy as np
from PIL import Image, ImageDraw


def connected_atlas(vertices, faces, size=2048):
    import xatlas

    if isinstance(size, bool) or not isinstance(size, int) or size < 256 or size > 4096:
        raise ValueError("atlas size must be an integer in [256,4096]")
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32)
    atlas = xatlas.Atlas()
    # xatlas uses absolute geometric epsilons. FLAME's metre-sized head otherwise
    # makes twelve small but valid triangles appear degenerate to the library.
    # This numerical conditioning affects only unwrap input, never exported XYZ.
    atlas.add_mesh(v * 1000.0, f)
    charts = xatlas.ChartOptions()
    charts.max_iterations = 2
    pack = xatlas.PackOptions()
    pack.resolution = size
    pack.padding = 8
    pack.bilinear = True
    atlas.generate(chart_options=charts, pack_options=pack)
    source, expanded, uv = atlas[0]
    if not np.array_equal(source[expanded], f):
        raise ValueError("unwrap_changed_face_order_or_winding")
    # Pack dimensions are estimated by xatlas. Fit isotropically in an exact
    # square canvas, retaining texel density and at least the requested gutter.
    extent = max(atlas.width, atlas.height)
    uv = (uv * [atlas.width, atlas.height] +
          (extent - np.array([atlas.width, atlas.height])) / 2) / extent
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise ValueError("invalid_chart_uv")
    area = np.abs(np.cross(uv[expanded[:, 1]] - uv[expanded[:, 0]],
                           uv[expanded[:, 2]] - uv[expanded[:, 0]])) / 2
    if np.any(area <= 1e-14):
        raise ValueError("collapsed_uv_triangle")
    _, chart_ids = atlas.get_mesh_vertex_assignment(0)
    face_chart = chart_ids[expanded[:, 0]]
    if not np.all(chart_ids[expanded] == face_chart[:, None]):
        raise ValueError("triangle_crosses_charts")
    edges = {}
    for fi, tri in enumerate(f):
        for a, b in zip(tri, np.roll(tri, -1)):
            edges.setdefault(tuple(sorted((int(a), int(b)))), []).append(fi)
    seams = [e for e, owners in edges.items()
             if len(owners) == 2 and face_chart[owners[0]] != face_chart[owners[1]]]
    seam_length = sum(float(np.linalg.norm(v[a] - v[b])) for a, b in seams)
    physical_area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    density = np.sqrt(area / np.maximum(physical_area, 1e-20)) * size
    report = dict(method="xatlas_connected_charts", version="0.0.11", license="MIT",
                  chart_count=atlas.get_mesh_chart_count(0),
                  chart_face_counts=np.bincount(face_chart).tolist(),
                  seam_edge_count=len(seams), seam_length_model_units=seam_length,
                  occupied_uv_area=float(area.sum()),
                  texel_density_cv=float(density.std() / density.mean()),
                  padding_pixels=float(pack.padding * size / extent),
                  uv_area_min=float(area.min()), uv_area_max=float(area.max()),
                  original_vertices=len(v), exported_vertices=len(source),
                  faces=len(f), face_order_preserved=True, welding="none",
                  unwrap_input_scale=1000.0,
                  seam_policy="automatic_curvature_charts; no anatomical seam guarantees",
                  deliberate_overlaps=False)
    return (uv, expanded.astype(np.int64), source.astype(np.int64), size), report, face_chart


def save_uv_diagnostics(output, atlas, report, face_chart):
    import json

    uv, faces, source, size = atlas
    image = Image.new("RGB", (size, size), (25, 29, 36))
    draw = ImageDraw.Draw(image)
    palette = np.random.default_rng(17).integers(65, 235, (int(max(face_chart)) + 1, 3))
    for tri, ci in zip(faces, face_chart):
        draw.polygon([tuple(p) for p in uv[tri] * size], fill=tuple(palette[ci]), outline=(30, 40, 48))
    image.save(output / "uv_layout_2k.png")
    (output / "uv_atlas_report.json").write_text(json.dumps(report, indent=2))
    np.savez_compressed(output / "uv_geometry_mapping.npz", source_vertex=source,
                        export_faces=faces, uv=uv, face_chart=face_chart)
