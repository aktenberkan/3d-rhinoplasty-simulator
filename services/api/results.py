"""Validate adapter output before publishing any files. No reconstruction here."""

import json
from pathlib import Path

import numpy as np

from geometry.export import load_editable_glb
from geometry.nose_regions import MASK_NAMES, RegionMasks, mesh_identity
from services.api.schemas import validate_contract

LANDMARKS = ("nasion", "pronasale", "subnasale", "alare_left", "alare_right", "columella")
REQUIRED_ARTIFACTS = {"baseline_glb", "landmarks", "metadata", "nose_regions", "masks"}


def validate_result(result, job_id, store):
    artifacts = result["artifacts"]
    if not REQUIRED_ARTIFACTS <= artifacts.keys():
        raise ValueError("required adapter artifacts missing")
    expected_suffix = {
        "baseline_glb": {".glb"},
        "landmarks": {".json"},
        "metadata": {".json"},
        "nose_regions": {".json"},
        "masks": {".npz"},
        "texture": {".png", ".jpg"},
    }
    if set(artifacts) - set(expected_suffix):
        raise ValueError("unknown public artifact")
    if len(set(artifacts.values())) != len(artifacts) or "model.json" in artifacts.values():
        raise ValueError("artifact filenames must be unique; model.json is reserved")
    # Only files inside this generated job directory may be published.
    paths = {}
    for name, relative in artifacts.items():
        if not isinstance(relative, str) or Path(relative).name != relative:
            raise ValueError("adapter paths must be flat relative filenames")
        if Path(relative).suffix.lower() not in expected_suffix[name]:
            raise ValueError("unexpected artifact format")
        paths[name] = store.checked_path(job_id + "/" + relative)
    model = result["model"].copy()
    validate_contract("model", model)
    _, mesh = load_editable_glb(paths["baseline_glb"])
    vh, th = mesh_identity(mesh.vertices, mesh.faces)
    expected = model["mesh"]
    if (expected["vertex_count"], expected["face_count"]) != (len(mesh.vertices), len(mesh.faces)):
        raise ValueError("exported mesh counts mismatch")
    if (expected.get("vertex_order_hash"), expected.get("topology_id")) != (vh, th):
        raise ValueError("exported mesh correspondence mismatch")
    if (
        not hasattr(mesh.visual, "uv")
        or mesh.visual.uv is None
        or mesh.visual.uv.shape != (len(mesh.vertices), 2)
        or not np.isfinite(mesh.visual.uv).all()
    ):
        raise ValueError("per-vertex UV required")
    material = mesh.visual.material
    texture = getattr(material, "baseColorTexture", None)
    if texture is None:
        texture = getattr(material, "image", None)
    if texture is None or model["texture"]["source"] != "projected_user_photos":
        raise ValueError("embedded photo-derived texture required")
    metadata = json.loads(paths["metadata"].read_text())
    for key in (
        "model_name",
        "model_repo_commit",
        "weights_file",
        "weights_sha256",
        "license_status",
        "source_views",
        "scale",
        "coordinate_system",
        "timings",
    ):
        if not metadata.get(key):
            raise ValueError("missing reconstruction provenance: " + key)
    if metadata["scale"] != model["scale"] or metadata["coordinate_system"] != model["coordinate_system"]:
        raise ValueError("inconsistent scale or coordinates")
    if not {"front", "right_45", "left_45"} <= set(metadata["source_views"]):
        raise ValueError("three source views required")
    regions = json.loads(paths["nose_regions"].read_text())
    if regions["coordinate_system"] != model["coordinate_system"]:
        raise ValueError("mask coordinate mismatch")
    with np.load(paths["masks"], allow_pickle=False) as data:
        if set(data.files) != set(MASK_NAMES):
            raise ValueError("only the five named mask arrays may be published")
        masks = RegionMasks(
            mesh.vertices,
            mesh.faces,
            {name: data[name] for name in MASK_NAMES},
            pivot=regions["pivot"],
            centerline_x=regions["centerline_x"],
            vertex_order_hash=regions["vertex_order_hash"],
            topology_id=regions["topology_id"],
            width_pairs=regions.get("width_pairs"),
            width_fixed_vertices=regions.get("width_fixed_vertices"),
        )
        if not masks.width_symmetry_verified:
            raise ValueError("width correspondence required before advertising six tools")
        for name in MASK_NAMES:
            if not np.any(masks[name] > 0):
                raise ValueError("empty tool mask cannot be advertised as editable")
        # Each width tool needs some lateral influence, not only an immovable centerline.
        lateral = np.zeros(len(mesh.vertices), dtype=bool)
        lateral[masks.width_pairs.ravel()] = True
        for name in ("tip", "bridge", "alar_left", "alar_right"):
            if not np.any(masks[name][lateral] > 0):
                raise ValueError("width tool has no lateral influence")
    landmarks = json.loads(paths["landmarks"].read_text())
    if landmarks["coordinate_system"] != model["coordinate_system"]:
        raise ValueError("landmark coordinate mismatch")
    for name in LANDMARKS:
        item = landmarks["landmarks"][name]
        index = item["vertex_index"]
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(mesh.vertices):
            raise ValueError("landmark correspondence invalid")
        xyz = np.asarray(item["xyz"], dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not np.allclose(xyz, mesh.vertices[index]):
            raise ValueError("landmark coordinates mismatch")
    model["mesh"] = {**model["mesh"], "url": "/files/" + job_id + "/" + artifacts["baseline_glb"]}
    model["landmarks"] = {**model["landmarks"], "url": "/files/" + job_id + "/" + artifacts["landmarks"]}
    model["texture"] = {
        **model["texture"],
        "url": ("/files/" + job_id + "/" + artifacts["texture"] if "texture" in artifacts else None),
        "uv_available": True,
    }
    validate_contract("model", model)
    model_path = paths["baseline_glb"].parent / "model.json"
    model_path.write_text(json.dumps(model, allow_nan=False))
    public_paths = [job_id + "/" + relative for relative in artifacts.values()] + [job_id + "/model.json"]
    store.register(public_paths)
    return {
        "artifacts": {
            **{name: "/files/" + job_id + "/" + relative for name, relative in artifacts.items()},
            "model": "/files/" + job_id + "/model.json",
        },
        "model": model,
        "capabilities": {
            "editable_mesh": True,
            "photo_projected_texture": True,
            "nose_tools": [
                "dorsal_hump",
                "tip_projection",
                "tip_rotation",
                "tip_width",
                "alar_width",
                "bridge_width",
            ],
        },
    }
