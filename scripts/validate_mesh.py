"""Read-only indexed GLB validation; reports structural facts, not likeness."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geometry.export import load_editable_glb  # noqa: E402
from geometry.nose_regions import mesh_identity  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        scene, mesh = load_editable_glb(args.path)
        vh, th = mesh_identity(mesh.vertices, mesh.faces)
        print(
            json.dumps(
                {
                    "vertex_count": len(mesh.vertices),
                    "face_count": len(mesh.faces),
                    "vertex_order_hash": vh,
                    "topology_id": th,
                    "watertight": bool(mesh.is_watertight),
                    "uv_available": getattr(mesh.visual, "uv", None) is not None,
                },
                indent=2,
            )
        )
    except Exception:
        parser.exit(
            1, "Mesh validation failed: check local file, indexed primitive, transform and normals.\n"
        )
