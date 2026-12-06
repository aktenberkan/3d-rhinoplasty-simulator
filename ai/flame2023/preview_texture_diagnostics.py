"""Private atlas evidence maps; changes no source selection or texture pixels."""

import json

import numpy as np
from PIL import Image


def save_texture_diagnostics(output, size, diagnostic):
    yy, xx, sourced = [diagnostic[k] for k in ("yy", "xx", "sourced")]
    coverage = np.full((size, size, 3), 25, np.uint8)
    coverage[yy, xx] = [128, 128, 128]
    coverage[yy[sourced], xx[sourced]] = [34, 197, 94]
    Image.fromarray(coverage).save(output / "uv_observed.png")
    conflict = coverage.copy()
    mask = diagnostic["conflict_mask"]
    conflict[yy[mask], xx[mask]] = [239, 68, 68]
    Image.fromarray(conflict).save(output / "uv_conflict.png")
    colors = np.array(
        [[59, 130, 246], [34, 197, 94], [249, 115, 22], [168, 85, 247], [6, 182, 212]], np.uint8
    )
    dominant = np.full_like(coverage, 128)
    for i, _ in enumerate(diagnostic["view_names"]):
        selected = sourced & (diagnostic["dominant_view_idx"] == i)
        dominant[yy[selected], xx[selected]] = colors[i % len(colors)]
    Image.fromarray(dominant).save(output / "uv_dominant_source.png")
    regions = diagnostic.get("tex_region")
    if regions is not None:
        region_map = np.full_like(coverage, 25)
        region_map[yy, xx] = colors[np.asarray(regions)]
        Image.fromarray(region_map).save(output / "uv_surface_regions.png")
    (output / "uv_legend.json").write_text(
        json.dumps(
            dict(
                source_colors={
                    name: colors[i % len(colors)].tolist() for i, name in enumerate(diagnostic["view_names"])
                },
                surface_regions=["face", "ears", "scalp", "neck"],
                unobserved=[128, 128, 128],
                observed=[34, 197, 94],
                conflict=[239, 68, 68],
                note="Hair is 2D texture approximation; atlas coverage is not geometry accuracy.",
            ),
            indent=2,
        )
    )
