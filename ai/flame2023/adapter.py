"""FLAME production adapter: refuses unreviewed correspondence, ROI or view conventions.

Readiness requires actual person fitting and export. A template is never an API result.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from services.api.adapter import AdapterUnavailable, InvalidViewError

from .asset_loader import load_asset
from .cameras import project
from .config import FitConfig
from .detection import TASK_SHA256, TASK_URL, FaceDetector, load_rgb, view_problems
from .fitting import fit
from .landmarks import SurfaceLandmarks
from .mesh_export import export_checked
from .model import FlameModel
from .nose_regions import bind_reviewed_regions
from .parameters import choose_device
from .provenance import code_provenance, runtime_provenance
from .texture_projection import bake, triangle_atlas
from .validation import mesh_integrity
from .visibility import normals

FRAME = "RH_Y_UP_Z_FORWARD"
SCALE = dict(unit="mm_estimated", mm_to_world=None, source="pending_calibration")


class Flame2023OpenAdapter:
    def __init__(self):
        self.model = None
        self.detector = None
        self.mapping = None

    def _initialize(self):
        if self.model is not None:
            return
        required = (
            "FLAME_LANDMARK_MAPPING",
            "FLAME_NOSE_REGIONS",
            "FLAME_NOSE_WEIGHTS",
            "FACE_LANDMARKER_PATH",
        )
        if any(not os.getenv(k) or not Path(os.environ[k]).expanduser().is_file() for k in required):
            raise AdapterUnavailable("reviewed_flame_assets_missing")
        try:
            arrays, meta = load_asset()
            mapping = SurfaceLandmarks.load(
                os.environ["FLAME_LANDMARK_MAPPING"], arrays["f"], meta["weights_sha256"]
            )
            if not {"nasion", "pronasale", "subnasale", "alare_left", "alare_right", "columella"} <= set(
                mapping.names
            ):
                raise ValueError("six_reviewed_nasal_correspondences_required")
            doc = mapping.document
            if not doc.get("coordinate_frame_reviewed") or not doc.get("view_policy_reviewed"):
                raise ValueError("frame_and_view_review_required")
            if doc.get("flame_yaw_sign") not in (-1, 1) or doc.get("detector_yaw_sign") not in (-1, 1):
                raise ValueError("yaw_sign_review_required")
            device = choose_device(os.getenv("FLAME_DEVICE", "auto"))
            model = FlameModel(
                arrays,
                identity_components=meta["identity_components"],
                basis_layout_source=meta["basis_layout_source"],
            ).to(device)
            detector = FaceDetector(os.environ["FACE_LANDMARKER_PATH"])
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            raise AdapterUnavailable("flame_asset_validation_failed") from exc
        self.atlas = triangle_atlas(arrays["f"])
        self.arrays, self.metadata, self.mapping, self.model, self.detector = (
            arrays,
            meta,
            mapping,
            model,
            detector,
        )

    def reconstruct_subject(
        self,
        front_path,
        right_45_path,
        left_45_path,
        right_profile_path=None,
        left_profile_path=None,
        video_path=None,
        output_dir=None,
        progress=None,
    ):
        start = time.perf_counter()
        self._initialize()
        timings = {"model_init_ms": (time.perf_counter() - start) * 1000}
        if output_dir is None:
            raise ValueError("private output_dir required")
        out = Path(output_dir)
        if any((parent / ".git").exists() for parent in (out.resolve(), *out.resolve().parents)):
            raise ValueError("private outputs must be outside Git")
        out.mkdir(parents=True, exist_ok=True, mode=0o700)
        roles = dict(
            front=front_path,
            right_45=right_45_path,
            left_45=left_45_path,
            right_profile=right_profile_path,
            left_profile=left_profile_path,
        )
        views = []
        skipped = {}
        doc = self.mapping.document
        for role, path in roles.items():
            if path is None:
                continue
            t = time.perf_counter()
            rgb = load_rgb(path)
            obs = self.detector.observe(rgb)
            issues = obs["problems"]
            if obs["valid"]:
                obs["validated_yaw_deg"] = obs["yaw_deg"] * doc["detector_yaw_sign"]
                issues = view_problems(
                    role, obs["validated_yaw_deg"], obs["sharpness"], obs["crop_size"][0], obs["face_count"]
                )
            if issues:
                if role in ("front", "right_45", "left_45"):
                    raise InvalidViewError("required_view_rejected")
                skipped[role] = issues
                continue
            visibility = np.asarray(doc.get("visibility_by_role", {}).get(role, []), dtype=float)
            if visibility.shape != (len(self.mapping.names),):
                raise AdapterUnavailable("reviewed_view_visibility_missing")
            points = np.asarray(obs["landmarks"])
            iod = float(np.linalg.norm(points[33, :2] - points[263, :2]))
            if iod < 0.15 * obs["crop_size"][0]:
                if role in ("front", "right_45", "left_45"):
                    raise InvalidViewError("unstable_view_normalizer")
                skipped[role] = ["foreshortened_eye_distance"]
                continue
            views.append(dict(name=role, image=rgb, observation=obs, visible=visibility, iod=iod))
            timings["landmarks_validation_" + role + "_ms"] = (time.perf_counter() - t) * 1000
        device = self.model.v_template.device

        def tensor(value):
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

        target = tensor(
            [np.asarray(v["observation"]["landmarks"])[self.mapping.detector_indices, :2] for v in views]
        )
        visible = tensor([v["visible"] for v in views])
        normalizer = tensor([v["iod"] for v in views])
        yaw = [v["observation"]["yaw_deg"] * doc["flame_yaw_sign"] for v in views]
        t = time.perf_counter()
        nose_aware = os.getenv("FLAME_ENABLE_NOSE_AWARE", "0") == "1"
        if nose_aware and not doc.get("nose_refinement_reviewed"):
            raise AdapterUnavailable("nose_refinement_holdout_review_required")
        params, fit_report = fit(
            self.model,
            self.mapping,
            target,
            visible,
            normalizer,
            yaw_degrees=yaw,
            config=FitConfig.from_env(),
            nose_aware=nose_aware,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings["multiview_fit_ms"] = (time.perf_counter() - t) * 1000
        with torch.no_grad():
            posed = self.model(params.identity, params.expression, params.pose)
            xy = project(posed, params.log_scale, params.translation).cpu().numpy()
            posed_np = posed.cpu().numpy()
            # Export identity and neutral articulation; no global head rotation remains.
            canonical = (
                self.model(
                    params.identity,
                    torch.zeros_like(params.expression[:1]),
                    torch.zeros_like(params.pose[:1]),
                )[0]
                .cpu()
                .numpy()
            )
        integrity = mesh_integrity(canonical, self.arrays["f"], reference=self.arrays["v_template"])
        if any(
            integrity[key]
            for key in (
                "collapsed_faces",
                "inverted_relative_to_reference",
                "invalid_vertex_normals",
                "nonmanifold_edges",
                "inconsistent_internal_edge_winding",
            )
        ):
            raise ValueError("fitted_mesh_integrity_failed")
        t = time.perf_counter()
        uv, faces, source, size = self.atlas
        texture_views = [
            dict(
                name=v["name"],
                image=v["image"],
                vertices=posed_np[i],
                projected=np.column_stack((xy[i], posed_np[i, :, 2])),
            )
            for i, v in enumerate(views)
        ]
        if progress is not None:
            progress("texturing")
        texture, coverage = bake(self.arrays["f"], uv, faces, size, texture_views)
        if coverage["photo_fraction"] <= 0:
            raise ValueError("photo_texture_empty")
        timings["texture_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        mesh_meta = export_checked(
            out / "original.glb",
            canonical[source],
            faces,
            uv,
            texture,
            normals(canonical, self.arrays["f"])[source],
        )
        from geometry.export import load_editable_glb

        _, mesh = load_editable_glb(out / "original.glb")
        vertices = np.asarray(mesh.vertices)
        masks, landmarks = bind_reviewed_regions(
            os.environ["FLAME_NOSE_REGIONS"],
            os.environ["FLAME_NOSE_WEIGHTS"],
            self.metadata["weights_sha256"],
            source,
            vertices,
            np.asarray(mesh.faces),
        )
        timings["export_bind_ms"] = (time.perf_counter() - t) * 1000
        np.savez(out / "nose_regions.npz", **{k: masks[k] for k in masks})
        regions = dict(
            coordinate_system=FRAME,
            vertex_order_hash=masks.vertex_order_hash,
            topology_id=masks.topology_id,
            pivot=masks.pivot.tolist(),
            centerline_x=masks.centerline_x,
            width_pairs=masks.width_pairs.tolist(),
            width_fixed_vertices=masks.width_fixed_vertices.tolist(),
        )
        (out / "nose_regions.json").write_text(json.dumps(regions))
        (out / "landmarks.json").write_text(
            json.dumps(
                dict(
                    coordinate_system=FRAME,
                    landmarks={
                        name: dict(vertex_index=i, xyz=vertices[i].tolist()) for name, i in landmarks.items()
                    },
                )
            )
        )
        Image.fromarray(texture).save(out / "albedo.png")
        timings["total_backend_ms"] = (time.perf_counter() - start) * 1000
        if device.type == "cuda":
            timings["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
        provenance = code_provenance()
        metadata = dict(
            self.metadata,
            model_repo_commit="not_applicable_official_binary_release",
            code_repo_commit=provenance["commit"],
            code_provenance=provenance,
            runtime=runtime_provenance(),
            landmarker=dict(
                name="MediaPipe Face Landmarker",
                task_sha256=TASK_SHA256,
                source=TASK_URL,
                license="Apache-2.0",
            ),
            license_status="CC-BY-4.0 Open model; original decoder",
            coordinate_system=FRAME,
            source_views=[v["name"] for v in views],
            geometry_views=[v["name"] for v in views],
            scale=SCALE,
            timings=timings,
            fit=fit_report,
            nose_refinement="reviewed_enabled" if nose_aware else "disabled_pending_reviewed_holdout_gain",
            texture=coverage,
            mesh=mesh_meta,
            mesh_integrity=integrity,
            skipped_views=skipped,
            video="provided_but_unused" if video_path else "not_provided",
            normalizer="apparent_outer_eye_distance; foreshortening remains a limitation",
            reference_kind="user_photos_2d_only",
            ground_truth_3d=False,
            device=str(device),
            peak_ram_mb=None,
            likeness_review="pending",
            seam_method="fixed_per_triangle_copies_before_binding",
        )
        (out / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2))
        model = dict(
            schema_version="1.0",
            model_id="flame-open-" + mesh_meta["vertex_order_hash"][:12],
            subject_id=out.name,
            coordinate_system=FRAME,
            mesh=dict(url="original.glb", format="glb", **mesh_meta),
            texture=dict(url="albedo.png", source="projected_user_photos", uv_available=True),
            landmarks=dict(url="landmarks.json", coordinate_space="mesh"),
            scale=SCALE,
            created_at=datetime.now(timezone.utc).isoformat(),
            pipeline=dict(name="flame2023_open_multiview"),
        )
        return dict(
            model=model,
            artifacts=dict(
                baseline_glb="original.glb",
                metadata="reconstruction_metadata.json",
                landmarks="landmarks.json",
                nose_regions="nose_regions.json",
                masks="nose_regions.npz",
                texture="albedo.png",
            ),
        )
