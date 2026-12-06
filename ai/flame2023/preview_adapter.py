"""Isolated local-only experimental FLAME preview adapter.

Allows running the real FLAME 2023 Open pipeline on personal local photos using
an explicit local unverified candidate mapping. Never relaxes production gates,
never enables unverified six-tool deformation masks, and never invents mm scale.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from services.api.adapter import AdapterUnavailable, InvalidViewError

from .asset_loader import load_asset, sha256_file
from .cameras import initialize_weak_camera, project
from .capture_evidence import capture_evidence
from .config import FitConfig
from .detection import TASK_SHA256, TASK_URL, FaceDetector, load_rgb, view_problems
from .face_contour_refinement import (
    build_non_nasal_contour_candidates,
    extract_reliable_face_boundary,
    refine_non_nasal_contours,
)
from .fitting import fit, require_static_surface_mapping
from .landmarks import SurfaceLandmarks
from .mesh_export import export_checked
from .model import FlameModel
from .parameters import choose_device
from .preview_cameras import (
    FIXED_PINHOLE_F_REL,
    fit_preview_pinhole,
    fit_preview_staged_nasal,
    pinhole_project,
    resolve_camera_model,
)
from .preview_segmentation import (
    SELFIE_SEGMENTER_METADATA,
    VerifiedSelfieMulticlassSegmenter,
    compose_hybrid_region_masks,
    flame_surface_regions,
    resolve_requested_texture_mode,
    resolve_segmenter_model_path,
)
from .preview_texture_diagnostics import save_texture_diagnostics
from .provenance import code_provenance, runtime_provenance
from .texture_completion import complete_texture_atlas
from .texture_projection import bake, face_skin_mask
from .uv_atlas import connected_atlas, save_uv_diagnostics
from .validation import mesh_integrity
from .visibility import normals, rasterize

FRAME = "RH_Y_UP_Z_FORWARD"
EXPERIMENTAL_BANNER = "EXPERIMENTAL — UNVERIFIED ANATOMICAL MAPPING"
DEFAULT_PREVIEW_MAPPING = "/tmp/flame2023-private/nose-review/mapping.unverified.v1.json"
DEFAULT_DENSE_PREVIEW_MAPPING = "/tmp/flame2023-private/nose-review/mapping.preview_dense.unverified.v1.json"
DEFAULT_LANDMARKER_TASK = "/tmp/face_landmarker.task"
MAX_WORKING_SIDE = 1600
MIN_CROP_BRIGHTNESS = 35.0
MAX_CROP_BRIGHTNESS = 235.0
PREVIEW_VIEW_WEIGHTS = {
    "front": 4.0,
    "right_45": 1.6,
    "left_45": 1.6,
    "right_profile": 0.15,
    "left_profile": 0.15,
}
PREVIEW_FULLHEAD_VIEW_WEIGHTS = {
    "front": 4.0,
    "right_45": 1.6,
    "left_45": 1.6,
    "right_profile": 0.45,
    "left_profile": 0.45,
}
PREVIEW_NORMAL_POWER = 4.5
PREVIEW_MIN_NORMAL_Z = 0.18
PREVIEW_DOMINANT_RATIO = 0.35
PREVIEW_FULLHEAD_NORMAL_POWER = 4.0
PREVIEW_FULLHEAD_MIN_NORMAL_Z = 0.16
PREVIEW_FULLHEAD_DOMINANT_RATIO = 0.35
PREVIEW_FULLHEAD_PHOTOMETRIC_MAX_DIFF = 45.0
LANDMARK_WEIGHT_TIERS = {
    "sliding_cheek_jaw_malar_0.25": ("gonion_", "jaw_mid_", "malar_lateral_", "cheek_prom_"),
    "brow_upper_lid_lower_lip_0.5": ("brow_inner_", "brow_mid_", "eye_upper_", "lip_lower_center"),
    "outer_boundary_0.7": (
        "temple_",
        "zygoma_",
        "cheek_mid_",
        "jaw_upper_",
        "brow_outer_",
        "chin_side_",
        "forehead_center",
    ),
}


def resolve_preview_mapping_path(mapping_path: str | Path | None = None) -> Path:
    if mapping_path is not None:
        return Path(mapping_path).expanduser()
    env_path = os.getenv("FLAME_PREVIEW_LANDMARK_MAPPING")
    if env_path:
        return Path(env_path).expanduser()
    dense = Path(DEFAULT_DENSE_PREVIEW_MAPPING)
    if dense.is_file():
        return dense
    return Path(DEFAULT_PREVIEW_MAPPING).expanduser()


def preview_fit_config() -> FitConfig:
    defaults = dict(
        alignment_steps=100,
        shape_steps=180,
        shape_prior=1e-4,
        expression_prior=3e-3,
        pose_prior=5e-5,
    )
    raw = os.getenv("FLAME_FIT_CONFIG")
    if raw:
        override = json.loads(raw)
        if not isinstance(override, dict):
            raise ValueError("FLAME_FIT_CONFIG must be a JSON object")
        defaults.update(override)
    return FitConfig(**defaults)


def apply_preview_landmark_weights(visible: torch.Tensor, names: list[str]) -> torch.Tensor:
    """Apply Phase 2 Experiment E robust correspondence weights across the 51-point dense set."""
    weighted = visible.clone()
    tier_025 = LANDMARK_WEIGHT_TIERS["sliding_cheek_jaw_malar_0.25"]
    tier_050 = LANDMARK_WEIGHT_TIERS["brow_upper_lid_lower_lip_0.5"]
    tier_070 = LANDMARK_WEIGHT_TIERS["outer_boundary_0.7"]
    for li, name in enumerate(names):
        if any(name.startswith(prefix) or name == prefix for prefix in tier_025):
            weighted[:, li] *= 0.25
        elif any(name.startswith(prefix) or name == prefix for prefix in tier_050):
            weighted[:, li] *= 0.5
        elif any(name.startswith(prefix) or name == prefix for prefix in tier_070):
            weighted[:, li] *= 0.7
    return weighted


def preview_landmark_weights(visible: torch.Tensor, names: list[str], policy: str) -> torch.Tensor:
    """Explicit isolated weighting experiments; the default robust map is unchanged."""
    if policy == "uniform":
        return visible.clone()
    if policy == "phase2_experiment_e_robust_51pt":
        return apply_preview_landmark_weights(visible, names)
    if policy == "midpoint_robust_uniform":
        return 0.5 * (apply_preview_landmark_weights(visible, names) + visible)
    raise ValueError("unsupported_preview_landmark_weighting_policy")

SCALE = dict(unit="mm_estimated", mm_to_world=None, source="pending_calibration")

ROLE_LABELS_TR = {
    "front": "Ön (0°)",
    "right_45": "Sağ Çapraz (+45°)",
    "left_45": "Sol Çapraz (-45°)",
    "right_profile": "Sağ Profil Desteği (+70–80°)",
    "left_profile": "Sol Profil Desteği (-70–80°)",
}

PROBLEM_MESSAGES_TR = {
    "blurred_face": "Fotoğraf bulanık görünüyor; daha net bir çekim yükleyin.",
    "face_too_small": "Yüz kadrajda çok küçük; kameraya daha yakın çekilmiş bir fotoğraf yükleyin.",
    "too_dark": "Yüz bölgesi çok karanlık; daha eşit ve aydınlık ışıkta çekilmiş fotoğraf yükleyin.",
    "too_bright": "Yüz bölgesi aşırı parlak; dengeli ışıkta çekilmiş fotoğraf yükleyin.",
    "insufficient_visible_landmarks": "Görünür yüz işaret noktaları yetersiz.",
    "insufficient_whole_face_anchors": "Yüz çerçeve noktaları bu açıda yeterince görünmüyor.",
    "foreshortened_eye_distance": "Gözler arası mesafe bu açıda çok daralmış.",
    "camera_initialization_failed": "Başlangıç kamera hizalaması kurulamadı.",
}


def _describe_view_issues(role: str, issues: list[str], obs: dict) -> str:
    label = ROLE_LABELS_TR[role]
    face_count = int(obs.get("face_count", 0))
    profile_hint = (
        " Opsiyonel profil için 70–80° açı, yüksek çözünürlük, aynı kamera/odak/mesafe ve nötr ifade önerilir."
        if role in {"right_profile", "left_profile"}
        else ""
    )
    if "expected_exactly_one_face" in issues:
        if face_count == 0:
            return (
                f"{label}: Fotoğrafta yüz tespit edilemedi. "
                "Aydınlık ortamda, yüzünüz tam kadrajda olacak şekilde yeniden yükleyin." + profile_hint
            )
        return (
            f"{label}: Birden fazla yüz tespit edildi ({face_count}). "
            "Yalnızca tek kişinin bulunduğu bir fotoğraf yükleyin."
        )
    if "incorrect_view_angle" in issues:
        yaw = obs.get("validated_yaw_deg")
        yaw_note = f" (algılanan açı: {round(float(yaw))}°)" if yaw is not None else ""
        swap_hint = ""
        if role == "right_45" and yaw is not None and -75 <= float(yaw) <= -20:
            swap_hint = " Sağ +45° yerine Sol -45° fotoğrafını yüklemiş olabilirsiniz."
        elif role == "left_45" and yaw is not None and 20 <= float(yaw) <= 75:
            swap_hint = " Sol -45° yerine Sağ +45° fotoğrafını yüklemiş olabilirsiniz."
        return f"{label}: Baş açısı beklenen aralıkta değil{yaw_note}.{swap_hint}{profile_hint}"
    for key in (
        "blurred_face",
        "face_too_small",
        "too_dark",
        "too_bright",
        "foreshortened_eye_distance",
        "insufficient_whole_face_anchors",
        "insufficient_visible_landmarks",
        "camera_initialization_failed",
    ):
        if key in issues:
            return f"{label}: {PROBLEM_MESSAGES_TR[key]}"
    return f"{label}: Fotoğraf doğrulama koşullarını karşılamıyor."


def prepare_image(path: str | Path, max_side: int = MAX_WORKING_SIDE) -> dict:
    """Load EXIF-normalized RGB image and proportionally resize large uploads."""
    source_path = Path(path)
    digest = sha256_file(source_path)
    with Image.open(source_path) as source_image:
        encoded_size = list(source_image.size)
        exif = source_image.getexif()
        orientation = int(exif.get(274, 1))
        camera_tags = dict(exif)
        camera_tags.update(exif.get_ifd(34665))
        camera_exif = {name: str(camera_tags[tag]) for tag, name in (
            (271, "make"), (272, "model"), (306, "timestamp"),
            (37386, "focal_length"), (41989, "focal_length_35mm"), (42036, "lens_model"),
        ) if tag in camera_tags}
    rgb = load_rgb(source_path)
    original_h, original_w = rgb.shape[:2]
    largest = max(original_h, original_w)
    if largest > max_side:
        scale = max_side / float(largest)
        new_w = max(1, int(round(original_w * scale)))
        new_h = max(1, int(round(original_h * scale)))
        rgb = np.asarray(Image.fromarray(rgb).resize((new_w, new_h), Image.Resampling.LANCZOS))
    return dict(
        image=rgb,
        image_sha256=digest,
        original_size=[int(original_w), int(original_h)],
        working_size=[int(rgb.shape[1]), int(rgb.shape[0])],
        encoded_size=encoded_size,
        exif_orientation=orientation,
        camera_exif=camera_exif,
        coordinate_transform=dict(
            source_frame="exif_transposed_pixels", target_frame="working_pixels",
            exif_transpose_count=1, crop_offset=[0, 0],
            matrix=[[rgb.shape[1] / original_w, 0, 0], [0, rgb.shape[0] / original_h, 0], [0, 0, 1]],
            inverse=[[original_w / rgb.shape[1], 0, 0], [0, original_h / rgb.shape[0], 0], [0, 0, 1]],
            pixel_convention="continuous_image_edges; pixel_center=i+0.5",
        ),
    )


def _crop_brightness(rgb: np.ndarray, landmarks: np.ndarray) -> float:
    pts = np.asarray(landmarks)[:, :2]
    low = np.maximum(np.floor(pts.min(0)).astype(int), [0, 0])
    high = np.minimum(np.ceil(pts.max(0)).astype(int), [rgb.shape[1], rgb.shape[0]])
    if high[0] <= low[0] or high[1] <= low[1]:
        return 0.0
    crop = rgb[low[1] : high[1], low[0] : high[0]]
    return float(crop.mean()) if crop.size else 0.0


def estimate_preview_visibility(
    model: FlameModel,
    mapping: SurfaceLandmarks,
    xy_norm: np.ndarray,
    yaw_deg: float,
) -> np.ndarray:
    """Estimate unreviewed self-occlusion visibility in isotropic [0, 1] image space."""
    device = model.v_template.device
    pose = torch.zeros(1, len(model.parents), 3, device=device)
    pose[0, 0, 1] = float(np.deg2rad(yaw_deg))
    expression = torch.zeros(1, model.expression_components, device=device)
    with torch.no_grad():
        vertices = model(torch.zeros(model.identity_components, device=device), expression, pose)
        points = mapping(vertices)
    n = normals(vertices[0].cpu().numpy(), model.faces.cpu().numpy())
    point_normals = (n[mapping.triangles] * mapping.barycentric[:, :, None]).sum(1)
    front_facing = point_normals[:, 2] > 0.05
    init_weights = front_facing.astype(np.float32) if int(front_facing.sum()) >= 3 else np.ones(
        len(point_normals), dtype=np.float32
    )
    template = points[0, :, :2].cpu().numpy() * [1, -1]
    selected = xy_norm[mapping.detector_indices]
    log_s, offset = initialize_weak_camera(
        torch.tensor(template, dtype=torch.float32),
        torch.tensor(selected, dtype=torch.float32),
        torch.tensor(init_weights, dtype=torch.float32),
    )
    scale = float(log_s.exp())
    translation = offset.numpy()
    logscale = torch.tensor([np.log(scale)], device=device, dtype=torch.float32)
    trans = torch.tensor(translation[None], device=device, dtype=torch.float32)
    with torch.no_grad():
        projected = project(vertices, logscale, trans)[0].cpu().numpy()
    z = vertices[0, :, 2].cpu().numpy()
    projected_512 = np.column_stack((projected * 512, z))
    depth, _, _ = rasterize(projected_512, model.faces.cpu().numpy(), 512, 512)
    lm_xyz = points[0].cpu().numpy()
    lm_xy = (lm_xyz[:, :2] * [1, -1] * scale + translation) * 512
    ij = np.rint(lm_xy).astype(int)
    inside = (ij >= 0).all(1) & (ij < 512).all(1)
    ij = np.clip(ij, 0, 511)
    z_span = max(float(np.ptp(z)), 1e-6)
    visible = np.zeros(len(lm_xyz), dtype=bool)
    for idx in np.nonzero(inside & front_facing)[0]:
        cx, cy = int(ij[idx, 0]), int(ij[idx, 1])
        patch = depth[max(0, cy - 1) : min(512, cy + 2), max(0, cx - 1) : min(512, cx + 2)]
        finite = patch[np.isfinite(patch)]
        if finite.size and lm_xyz[idx, 2] >= float(finite.max()) - 0.015 * z_span:
            visible[idx] = True
    return visible.astype(float)


class PreviewViewRejected(InvalidViewError):
    """Local preview error with redacted per-role states, never image observations."""

    def __init__(self, message, view_states):
        super().__init__(message)
        self.preview_view_states = view_states


class Flame2023LocalPreviewAdapter:
    """Local-only experimental preview adapter with explicit unverified guard."""

    def __init__(
        self,
        *,
        allow_unverified: bool = False,
        mapping_path: str | Path | None = None,
        task_path: str | Path | None = None,
        device: str | None = None,
        fit_config: FitConfig | None = None,
        texture_mode: str | None = None,
        segmenter_model_path: str | Path | None = None,
        camera_model: str | None = None,
        staged_nasal_refine: bool | None = None,
        contour_refine: bool | None = None,
        texture_completion: bool | None = None,
        landmark_weighting_policy: str = "phase2_experiment_e_robust_51pt",
    ):
        if landmark_weighting_policy not in {"phase2_experiment_e_robust_51pt", "uniform", "midpoint_robust_uniform"}:
            raise ValueError("unsupported_preview_landmark_weighting_policy")
        self.landmark_weighting_policy = landmark_weighting_policy
        self.allow_unverified = allow_unverified
        self.mapping_path = mapping_path
        self.task_path = task_path
        self.requested_device = device
        self.fit_config = fit_config
        self.requested_texture_mode = texture_mode
        self.segmenter_model_path = segmenter_model_path
        self.requested_camera_model = camera_model
        self.requested_staged_nasal_refine = staged_nasal_refine
        self.requested_contour_refine = contour_refine
        self.requested_texture_completion = texture_completion
        self.model: FlameModel | None = None
        self.detector: FaceDetector | None = None
        self.segmenter: VerifiedSelfieMulticlassSegmenter | None = None
        self.active_texture_mode: str = "face_only"
        self.effective_texture_mode_request: str = "face_only"
        self.texture_fallback_reason: str | None = None
        self.active_camera_model: str = "weak_perspective"
        self.staged_nasal_refine_enabled: bool = False
        self.contour_refine_enabled: bool = False
        self.texture_completion_enabled: bool = False
        self.contour_candidates: dict | None = None
        self.face_regions: np.ndarray | None = None
        self.mapping: SurfaceLandmarks | None = None
        self.arrays: dict | None = None
        self.metadata: dict | None = None
        self.mapping_file_name: str | None = None
        self.mapping_sha256: str | None = None
        self.atlas = None

    def _initialize(self):
        if self.model is not None:
            return
        if not self.allow_unverified or os.getenv("FLAME_ENABLE_LOCAL_UNVERIFIED_PREVIEW") != "1":
            raise AdapterUnavailable("local_unverified_preview_disabled")
        try:
            tex_mode_req = resolve_requested_texture_mode(self.requested_texture_mode)
            cam_mode = resolve_camera_model(self.requested_camera_model)
        except ValueError as exc:
            raise AdapterUnavailable("flame_preview_invalid_flag") from exc
        staged_env = os.getenv("FLAME_PREVIEW_STAGED_NASAL_REFINE", "0") == "1"
        staged_refine = bool(
            staged_env if self.requested_staged_nasal_refine is None else self.requested_staged_nasal_refine
        )
        contour_env = os.getenv("FLAME_PREVIEW_CONTOUR_REFINE", "1") == "1"
        contour_refine = bool(contour_env if self.requested_contour_refine is None else self.requested_contour_refine)
        tex_comp_env = os.getenv("FLAME_PREVIEW_TEXTURE_COMPLETION", "1") == "1"
        tex_completion = bool(
            tex_comp_env if self.requested_texture_completion is None else self.requested_texture_completion
        )

        task_file = Path(self.task_path or os.getenv("FACE_LANDMARKER_PATH", DEFAULT_LANDMARKER_TASK)).expanduser()
        if not task_file.is_file():
            raise AdapterUnavailable("preview_local_assets_missing")

        has_explicit_mapping = self.mapping_path is not None or bool(os.getenv("FLAME_PREVIEW_LANDMARK_MAPPING"))
        mapping_file = resolve_preview_mapping_path(self.mapping_path)
        if has_explicit_mapping and not mapping_file.is_file():
            raise AdapterUnavailable("preview_local_assets_missing")

        segmenter: VerifiedSelfieMulticlassSegmenter | None = None
        active_tex_mode = "face_only"
        fallback_reason: str | None = None
        try:
            arrays, meta = load_asset()
            if not has_explicit_mapping and not mapping_file.is_file():
                from scripts.build_dense_preview_mapping import build_mapping

                dense_target = Path(DEFAULT_DENSE_PREVIEW_MAPPING)
                build_mapping(Path(DEFAULT_PREVIEW_MAPPING), dense_target)
                mapping_file = dense_target
            if not mapping_file.is_file():
                raise FileNotFoundError(f"preview_mapping_missing: {mapping_file}")
            document = json.loads(mapping_file.read_text())
            mapping = SurfaceLandmarks(
                document, arrays["f"], meta["weights_sha256"], allow_unverified=True
            )
            require_static_surface_mapping(mapping)
            if not {"nasion", "pronasale", "subnasale", "alare_left", "alare_right", "columella"} <= set(
                mapping.names
            ):
                raise ValueError("six_nasal_correspondences_required")
            if tex_mode_req in {"hybrid_fullhead", "auto"}:
                seg_path = resolve_segmenter_model_path(self.segmenter_model_path)
                if not seg_path.is_file():
                    if tex_mode_req == "hybrid_fullhead":
                        raise FileNotFoundError(f"segmenter_model_missing: {seg_path}")
                    active_tex_mode = "face_only"
                    fallback_reason = "segmenter_model_missing"
                else:
                    segmenter = VerifiedSelfieMulticlassSegmenter(seg_path)
                    active_tex_mode = "hybrid_fullhead"
            device = choose_device(self.requested_device or os.getenv("FLAME_DEVICE", "cpu"))
            model = FlameModel(
                arrays,
                identity_components=meta["identity_components"],
                basis_layout_source=meta["basis_layout_source"],
            ).to(device)
            detector = FaceDetector(task_file)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            if segmenter is not None:
                segmenter.close()
            raise AdapterUnavailable(f"flame_preview_initialization_failed:{exc}") from exc
        atlas_env = os.getenv("FLAME_PREVIEW_ATLAS_SIZE", "2048").strip()
        target_atlas = int(atlas_env) if atlas_env else 2048
        self.atlas, self.atlas_report, self.atlas_face_chart = connected_atlas(
            arrays["v_template"], arrays["f"], size=target_atlas
        )
        self.face_regions = flame_surface_regions(arrays["v_template"], arrays["f"])
        self.contour_candidates = build_non_nasal_contour_candidates(
            arrays["v_template"], arrays["f"], self.face_regions, mapping
        )
        self.arrays = arrays
        self.metadata = meta
        self.mapping = mapping
        self.mapping_file_name = mapping_file.name
        self.mapping_sha256 = sha256_file(mapping_file)
        self.model = model
        self.detector = detector
        self.segmenter = segmenter
        self.effective_texture_mode_request = tex_mode_req
        self.active_texture_mode = active_tex_mode
        self.texture_fallback_reason = fallback_reason
        self.active_camera_model = cam_mode
        self.staged_nasal_refine_enabled = staged_refine
        self.contour_refine_enabled = contour_refine
        self.texture_completion_enabled = tex_completion

    def close(self):
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        if self.segmenter is not None:
            self.segmenter.close()
            self.segmenter = None
        self.model = None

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
        if video_path is not None:
            raise InvalidViewError("Video bu önizlemede desteklenmiyor / Video is unsupported; upload photos.")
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
        required_roles = {"front", "right_45", "left_45"}
        seen_hashes: dict[str, str] = {}
        prepared_images: dict[str, dict] = {}
        raw_observations: dict[str, dict] = {}
        views: list[dict] = []
        skipped: dict[str, dict] = {}
        view_validations: dict[str, dict] = {}

        def required_view_error(role, issues, message):
            validations = dict(view_validations)
            validations[role] = dict(accepted=False, issues=list(issues))
            hints = dict(skipped)
            hints[role] = dict(message=message)
            # The request is rejected before remaining views are evaluated. Do
            # not claim those photos were detected, accepted, or used in fitting.
            provided = {r for r, path in roles.items() if path is not None}
            for remaining in provided - validations.keys():
                validations[remaining] = dict(accepted=False, issues=["not_evaluated_due_to_required_view_failure"])
                hints[remaining] = dict(message="Önce reddedilen zorunlu fotoğrafı düzeltin; bu açı henüz değerlendirilmedi.")
            states = capture_evidence(provided, validations, hints)["view_states"]
            # Failure payloads contain no hashes, camera/landmark arrays or paths.
            redacted = {r: {k: v for k, v in row.items() if k in {"state", "issues", "hint"}}
                        for r, row in states.items()}
            return PreviewViewRejected(message, redacted)
        nose_mask = self.mapping.nose
        face_mask = ~nose_mask

        capture_enabled = os.getenv("FLAME_PREVIEW_DIAGNOSTIC_CAPTURE") == "1"
        capture_dir: Path | None = None
        if capture_enabled:
            capture_base = Path(
                os.getenv(
                    "NOSE_PREVIEW_DIAGNOSTIC_ROOT",
                    str(Path(tempfile.gettempdir()) / "flame2023-private" / "personal-qa-capture"),
                )
            ).resolve()
            if any((parent / ".git").exists() for parent in (capture_base, *capture_base.parents)):
                raise ValueError("diagnostic captures must be outside Git")
            capture_dir = capture_base / out.name
            capture_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            for role, path in roles.items():
                if path is not None and Path(path).is_file():
                    shutil.copy2(path, capture_dir / f"input_{role}{Path(path).suffix.lower()}")

        for role, path in roles.items():
            if path is None:
                continue
            prepared = prepare_image(path)
            digest = prepared["image_sha256"]
            if digest in seen_hashes:
                other = seen_hashes[digest]
                if role in required_roles or other in required_roles:
                    raise required_view_error(
                        role, ["duplicate_image"],
                        f"{ROLE_LABELS_TR[role]} ve {ROLE_LABELS_TR[other]} için aynı fotoğraf yüklenmiş. "
                        "Her açı için farklı bir fotoğraf yükleyin."
                    )
                skipped[role] = {
                    "issues": ["duplicate_image"],
                    "message": _describe_view_issues(role, ["duplicate_image"], {}),
                }
                view_validations[role] = {"accepted": False, "issues": ["duplicate_image"]}
                continue
            seen_hashes[digest] = role
            prepared_images[role] = prepared

        for role, prepared in prepared_images.items():
            t = time.perf_counter()
            digest = prepared["image_sha256"]
            rgb = prepared["image"]
            obs = self.detector.observe(rgb)
            raw_observations[role] = dict(
                obs,
                original_size=prepared["original_size"],
                working_size=prepared["working_size"],
                image_sha256=digest,
            )
            issues = list(obs["problems"])
            brightness = None
            validated_yaw = None
            if obs["valid"]:
                # Verified on 102 London triplets: detector yaw matches FLAME +Y rotation sign.
                validated_yaw = float(obs["yaw_deg"])
                obs["validated_yaw_deg"] = validated_yaw
                issues = view_problems(
                    role, validated_yaw, obs["sharpness"], obs["crop_size"][0], obs["face_count"]
                )
                brightness = _crop_brightness(rgb, obs["landmarks"])
                if brightness < MIN_CROP_BRIGHTNESS:
                    issues.append("too_dark")
                elif brightness > MAX_CROP_BRIGHTNESS:
                    issues.append("too_bright")

            if issues:
                msg = _describe_view_issues(role, issues, obs)
                if role in required_roles:
                    raise required_view_error(role, issues, msg)
                skipped[role] = {"issues": issues, "message": msg}
                view_validations[role] = {
                    "accepted": False,
                    "issues": issues,
                    "yaw_deg": validated_yaw,
                    "sharpness": obs.get("sharpness"),
                    "brightness": brightness,
                    "original_size": prepared["original_size"],
                    "working_size": prepared["working_size"],
                }
                continue

            norm_extent = float(max(rgb.shape[0], rgb.shape[1]))
            points = np.asarray(obs["landmarks"], dtype=float)
            xy_norm = points[:, :2] / norm_extent
            try:
                visibility = estimate_preview_visibility(self.model, self.mapping, xy_norm, validated_yaw)
            except ValueError as exc:
                issues = ["camera_initialization_failed"]
                msg = _describe_view_issues(role, issues, obs)
                if role in required_roles:
                    raise required_view_error(role, issues, msg) from exc
                skipped[role] = {"issues": issues, "message": msg}
                view_validations[role] = {"accepted": False, "issues": issues}
                continue

            if int((visibility > 0).sum()) < 4:
                issues = ["insufficient_visible_landmarks"]
            elif int((visibility[face_mask] > 0).sum()) < 3:
                issues = ["insufficient_whole_face_anchors"]
            if issues:
                msg = _describe_view_issues(role, issues, obs)
                if role in required_roles:
                    raise required_view_error(role, issues, msg)
                skipped[role] = {"issues": issues, "message": msg}
                view_validations[role] = {"accepted": False, "issues": issues}
                continue

            iod_norm = float(np.linalg.norm(xy_norm[33] - xy_norm[263]))
            crop_width_norm = float(obs["crop_size"][0]) / norm_extent
            if not np.isfinite(iod_norm) or iod_norm <= 0 or iod_norm < 0.12 * crop_width_norm:
                if role in required_roles:
                    raise required_view_error(role, ["foreshortened_eye_distance"],
                                              _describe_view_issues(role, ["foreshortened_eye_distance"], obs))
                normalizer_value = None
                normalizer_source = "front_iod_fallback"
            else:
                normalizer_value = iod_norm
                normalizer_source = "per_view_iod"

            elapsed_view_ms = (time.perf_counter() - t) * 1000
            timings["landmarks_validation_" + role + "_ms"] = elapsed_view_ms
            view_validations[role] = {
                "accepted": True,
                "issues": [],
                "yaw_deg": validated_yaw,
                "sharpness": float(obs["sharpness"]),
                "brightness": brightness,
                "original_size": prepared["original_size"],
                "working_size": prepared["working_size"],
                "image_sha256": digest,
                "visible_landmarks": int((visibility > 0).sum()),
                "visible_face_anchors": int((visibility[face_mask] > 0).sum()),
                "visible_nose_points": int((visibility[nose_mask] > 0).sum()),
                "normalizer_source": normalizer_source,
            }
            views.append(
                dict(
                    name=role,
                    image=rgb,
                    norm_extent=norm_extent,
                    xy_norm=xy_norm,
                    mp_landmarks=points,
                    observation=obs,
                    visible=visibility,
                    iod=normalizer_value,
                    normalizer_source=normalizer_source,
                )
            )

        front_view = next((v for v in views if v["name"] == "front"), None)
        if front_view is None or front_view["iod"] is None or front_view["iod"] < 0.08:
            raise required_view_error("front", ["foreshortened_eye_distance"],
                                      "Ön (0°) fotoğrafta iki göz arası mesafe güvenilir şekilde ölçülemedi.")
        front_iod = float(front_view["iod"])
        for v in views:
            if v["iod"] is None:
                v["iod"] = front_iod
            view_validations[v["name"]]["normalizer_value"] = float(v["iod"])

        device = self.model.v_template.device

        def tensor(value):
            return torch.as_tensor(np.asarray(value), dtype=torch.float32, device=device)

        target = tensor([v["xy_norm"][self.mapping.detector_indices] for v in views])
        visible = preview_landmark_weights(
            tensor([v["visible"] for v in views]), self.mapping.names, self.landmark_weighting_policy
        )
        normalizer = tensor([v["iod"] for v in views])
        yaw = [float(v["observation"]["validated_yaw_deg"]) for v in views]

        t = time.perf_counter()
        cfg = self.fit_config or preview_fit_config()
        centers = tensor([[0.5 * v["image"].shape[1] / v["norm_extent"], 0.5 * v["image"].shape[0] / v["norm_extent"]] for v in views])
        if self.active_camera_model == "pinhole_fixed_f115":
            params, fit_report, camera_meta, _ = fit_preview_pinhole(
                self.model,
                self.mapping,
                target,
                visible,
                normalizer,
                yaw_degrees=yaw,
                centers=centers,
                config=cfg,
                f_rel=FIXED_PINHOLE_F_REL,
            )
            tx_ty_t = torch.as_tensor(camera_meta["tx_ty_template_units"], dtype=torch.float32, device=device)
            tz_t = torch.as_tensor(camera_meta["tz_template_units"], dtype=torch.float32, device=device)

            def proj_fn(pts, _prms):
                return pinhole_project(pts, FIXED_PINHOLE_F_REL, tx_ty_t, tz_t, centers)
        else:
            # Nose-aware fitting remains off until reviewed holdout evidence proves a nasal gain.
            params, fit_report = fit(
                self.model,
                self.mapping,
                target,
                visible,
                normalizer,
                yaw_degrees=yaw,
                config=cfg,
                nose_aware=False,
            )
            camera_meta = {"model": "weak_perspective", "f_rel": None, "tz_template_units": None}

            def proj_fn(pts, prms):
                return project(pts, prms.log_scale, prms.translation)

        if self.staged_nasal_refine_enabled:
            params, staged_report = fit_preview_staged_nasal(
                self.model,
                self.mapping,
                params,
                target,
                visible,
                normalizer,
                cfg,
                project_fn=proj_fn,
            )
        else:
            staged_report = {"enabled": False}
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings["multiview_fit_ms"] = (time.perf_counter() - t) * 1000

        view_probs = [self.segmenter.probabilities(v["image"]) for v in views] if self.segmenter is not None else [None] * len(views)
        t_contour = time.perf_counter()
        if (
            self.contour_refine_enabled
            and self.active_camera_model == "weak_perspective"
            and self.segmenter is not None
            and self.contour_candidates is not None
        ):
            boundary_obs = [
                extract_reliable_face_boundary(
                    v["image"].shape[:2],
                    v["mp_landmarks"],
                    probs,
                    yaw_deg=float(v["observation"]["validated_yaw_deg"]),
                    normalizer=float(v["iod"]),
                    norm_extent=float(v["norm_extent"]),
                )
                for v, probs in zip(views, view_probs)
            ]
            params, contour_report = refine_non_nasal_contours(
                self.model,
                self.mapping,
                params,
                target,
                visible,
                normalizer,
                boundary_obs,
                [float(v["norm_extent"]) for v in views],
                self.contour_candidates,
                cfg,
                contour_weight=0.30,
                nose_preserve_weight=20.0,
                jaw_twist_weight=0.010,
                proj_fn=proj_fn,
            )
            # Small identity-only second stage: nuisance cameras, expression and
            # jaw cannot absorb permanent shape differences. Retain the accepted
            # contour fit unless landmarks improve without losing silhouette/nose.
            identity_candidate, identity_report = refine_non_nasal_contours(
                self.model, self.mapping, params, target, visible, normalizer,
                boundary_obs, [float(v["norm_extent"]) for v in views],
                self.contour_candidates, cfg, steps=60, lr=0.001,
                contour_weight=0.03, nose_preserve_weight=2000.0,
                jaw_twist_weight=0.010, proj_fn=proj_fn, freeze_nuisance=True,
            )
            before_c = identity_report.get("before_contour", {}).get("mean_symmetric_iod")
            after_c = identity_report.get("after_contour", {}).get("mean_symmetric_iod")
            accepted = bool(
                before_c is not None and after_c is not None
                and after_c <= before_c * 1.03
                and identity_report["face_nme_after"] < identity_report["face_nme_before"]
                and identity_report["nose_canon_max_drift_rel"] <= 0.001
                and identity_report["nose_projection_max_drift_working_px"] <= 0.25
            )
            identity_report["accepted"] = accepted
            identity_report["gate"] = "face_landmarks_improve; contour<=1.03x; nose_max_drift<=0.001; nasal_projection_drift<=0.25_working_px"
            contour_report["identity_only_stage"] = identity_report
            if accepted:
                params = identity_candidate
        else:
            contour_report = {
                "enabled": False,
                "applied": False,
                "reason": "disabled_or_segmenter_unavailable",
            }
        timings["contour_refine_ms"] = (time.perf_counter() - t_contour) * 1000

        if float(params.identity.norm()) <= 1e-6:
            raise ValueError("person_conditioning_failed_neutral_template")

        with torch.no_grad():
            posed = self.model(params.identity, params.expression, params.pose)
            xy_proj_norm = proj_fn(posed, params).cpu().numpy()
            posed_np = posed.cpu().numpy()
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
        save_uv_diagnostics(out, self.atlas, self.atlas_report, self.atlas_face_chart)
        need_diag = bool(capture_enabled or self.texture_completion_enabled)
        if self.active_texture_mode == "hybrid_fullhead":
            if self.segmenter is None:
                raise RuntimeError("hybrid_fullhead_segmenter_uninitialized")
            texture_views = []
            for i, v in enumerate(views):
                probs = view_probs[i]
                assert probs is not None
                region_masks = compose_hybrid_region_masks(v["image"].shape[:2], v["mp_landmarks"], probs)
                texture_views.append(
                    dict(
                        name=v["name"],
                        image=v["image"],
                        source_image=load_rgb(roles[v["name"]]),
                        vertices=posed_np[i],
                        projected=np.column_stack((xy_proj_norm[i] * v["norm_extent"], posed_np[i, :, 2])),
                        region_masks=region_masks,
                        selfie_probs=probs,
                        sharpness=float(v["observation"]["sharpness"]),
                        weight=PREVIEW_FULLHEAD_VIEW_WEIGHTS.get(v["name"], 1.0),
                    )
                )
            if progress is not None:
                progress("texturing")
            baked = bake(
                self.arrays["f"],
                uv,
                faces,
                size,
                texture_views,
                normal_power=PREVIEW_FULLHEAD_NORMAL_POWER,
                min_normal_z=PREVIEW_FULLHEAD_MIN_NORMAL_Z,
                dominant_ratio=None,
                face_regions=self.face_regions,
                return_diagnostics=need_diag,
                photometric_max_rgb_diff=PREVIEW_FULLHEAD_PHOTOMETRIC_MAX_DIFF,
                harmonize=True,
            )
        else:
            texture_views = [
                dict(
                    name=v["name"],
                    image=v["image"],
                    source_image=load_rgb(roles[v["name"]]),
                    vertices=posed_np[i],
                    projected=np.column_stack((xy_proj_norm[i] * v["norm_extent"], posed_np[i, :, 2])),
                    mask=face_skin_mask(
                        v["image"].shape[:2], v["mp_landmarks"], erode_fraction=0.012, feather_fraction=0.03
                    ),
                    sharpness=float(v["observation"]["sharpness"]),
                    weight=PREVIEW_VIEW_WEIGHTS.get(v["name"], 1.0),
                )
                for i, v in enumerate(views)
            ]
            if progress is not None:
                progress("texturing")
            baked = bake(
                self.arrays["f"],
                uv,
                faces,
                size,
                texture_views,
                normal_power=PREVIEW_NORMAL_POWER,
                min_normal_z=PREVIEW_MIN_NORMAL_Z,
                dominant_ratio=None,
                face_regions=self.face_regions,
                return_diagnostics=need_diag,
                harmonize=True,
            )
        texture, coverage = baked[:2]
        if capture_enabled:
            save_texture_diagnostics(out, size, baked[2])
        if coverage["photo_fraction"] <= 0:
            raise ValueError("photo_texture_empty")
        timings["texture_ms"] = (time.perf_counter() - t) * 1000

        t_comp = time.perf_counter()
        completed_tex_name: str | None = None
        provenance_name: str | None = None
        coverage_name: str | None = None
        coverage["atlas_dimensions"] = [int(size), int(size)]
        coverage["source_image_dimensions"] = {
            r: prepared_images[r]["original_size"] for r in prepared_images
        }
        coverage["resampling_method"] = f"native_{size}_connected_chart_atlas_bilinear_original_source_sampling"
        coverage["uv_atlas"] = self.atlas_report
        texture_completion_meta = {
            "enabled": False,
            "synthetic_texture": False,
            "texture_provenance": "observed_only",
            "atlas_dimensions": [int(size), int(size)],
        }
        if self.texture_completion_enabled:
            comp = complete_texture_atlas(
                texture,
                self.arrays["f"],
                canonical,
                uv,
                faces,
                self.face_regions,
                texture_views,
                baked[2],
                enable_synthetic_completion=True,
            )
            completed_tex_name = "albedo_completed_UNVERIFIED.png"
            provenance_name = "texture_provenance_UNVERIFIED.png"
            coverage_name = "texture_coverage_UNVERIFIED.png"
            Image.fromarray(comp["completed_atlas"]).save(out / completed_tex_name)
            Image.fromarray(comp["provenance_image"]).save(out / provenance_name)
            Image.fromarray(comp["coverage_image"]).save(out / coverage_name)
            summary = comp["summary"]
            coverage.update(
                observed_fraction=summary["observed_fraction"],
                alternate_view_fraction=summary["alternate_view_fraction"],
                synthetic_fraction=summary["synthetic_fraction"],
                unobserved_fraction=summary["unobserved_fraction"],
                region_breakdown=summary["region_breakdown"],
            )
            texture_completion_meta = dict(
                summary,
                atlas_dimensions=[int(size), int(size)],
                source_image_dimensions=coverage["source_image_dimensions"],
                resampling_method=coverage["resampling_method"],
                completed_atlas=completed_tex_name,
                provenance_map=provenance_name,
                coverage_map=coverage_name,
            )
        timings["texture_completion_ms"] = (time.perf_counter() - t_comp) * 1000

        t = time.perf_counter()
        glb_name = "flame_experimental_UNVERIFIED.glb"
        tex_name = "albedo_UNVERIFIED.png"
        lm_name = "landmarks_UNVERIFIED.json"
        mesh_meta = export_checked(
            out / glb_name,
            canonical[source],
            faces,
            uv,
            texture,
            normals(canonical, self.arrays["f"])[source],
        )
        Image.fromarray(texture).save(out / tex_name)

        nasal_landmarks = {}
        for row, tri, bary in zip(
            self.mapping.document["points"], self.mapping.triangles, self.mapping.barycentric
        ):
            if row.get("region") != "nose":
                continue
            orig_vertex = int(tri[int(np.argmax(bary))])
            export_matches = np.flatnonzero(source == orig_vertex)
            export_vertex = int(export_matches[0]) if len(export_matches) else None
            xyz = (canonical[tri] * bary[:, None]).sum(0)
            nasal_landmarks[row["name"]] = dict(
                vertex_index=export_vertex,
                original_flame_vertex_index=orig_vertex,
                face_index=int(row["face_index"]),
                barycentric=[float(b) for b in bary],
                xyz=[float(c) for c in xyz],
                review_status="unverified",
            )
        (out / lm_name).write_text(
            json.dumps(
                dict(
                    coordinate_system=FRAME,
                    review_status="unverified",
                    production_allowed=False,
                    landmarks=nasal_landmarks,
                ),
                indent=2,
            )
        )
        timings["export_ms"] = (time.perf_counter() - t) * 1000
        timings["total_backend_ms"] = (time.perf_counter() - start) * 1000
        if device.type == "cuda":
            timings["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20

        provenance = code_provenance()
        profile_used = [v["name"] for v in views if v["name"] in ("right_profile", "left_profile")]
        profile_skipped = {k: v for k, v in skipped.items() if k in ("right_profile", "left_profile")}
        metadata = dict(
            self.metadata,
            experimental_banner=EXPERIMENTAL_BANNER,
            review_status="unverified",
            production_allowed=False,
            likeness_review="pending",
            ground_truth_3d=False,
            reference_kind="personal_photos_2d_only",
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
            effective_mapping_file=self.mapping_file_name,
            mapping_sha256=self.mapping_sha256,
            mapping_point_count=len(self.mapping.names),
            mapping_protocol=self.mapping.document.get("protocol_version"),
            mapping_review_status="unverified",
            effective_fit_config=fit_report.get("config"),
            contour_refinement=contour_report,
            texture_completion=texture_completion_meta,
            landmark_weighting_policy=self.landmark_weighting_policy,
            landmark_weight_tiers=(LANDMARK_WEIGHT_TIERS if self.landmark_weighting_policy == "phase2_experiment_e_robust_51pt"
                                   else dict(base_robust_tiers=LANDMARK_WEIGHT_TIERS,
                                             uniform_mix=0.5 if self.landmark_weighting_policy == "midpoint_robust_uniform" else 1.0)),
            camera_model=self.active_camera_model,
            camera_metadata=camera_meta,
            staged_nasal_refinement=staged_report,
            requested_texture_mode=self.effective_texture_mode_request,
            active_texture_mode=self.active_texture_mode,
            texture_fallback_reason=self.texture_fallback_reason,
            segmenter=(
                dict(SELFIE_SEGMENTER_METADATA, actual_sha256=self.segmenter.model_sha256)
                if self.active_texture_mode == "hybrid_fullhead" and self.segmenter is not None
                else None
            ),
            hair_representation=(
                "2d_texture_projection_only_not_3d_hair_geometry"
                if self.active_texture_mode == "hybrid_fullhead"
                else "not_textured_neutral_gray"
            ),
            ear_class_note=SELFIE_SEGMENTER_METADATA["ear_class_note"],
            visibility_policy="unreviewed_template_raster_self_occlusion_only",
            **capture_evidence({r for r, path in roles.items() if path is not None}, view_validations, skipped),
            source_image_manifest={r: {k: val for k, val in prepared.items() if k != "image"}
                                   for r, prepared in prepared_images.items()},
            source_views=[v["name"] for v in views],
            geometry_views=[v["name"] for v in views],
            profile_views_used=profile_used,
            profile_views_skipped=profile_skipped,
            skipped_views=skipped,
            view_validations=view_validations,
            scale=SCALE,
            timings=timings,
            fit=fit_report,
            person_conditioned=True,
            shape_norm=float(params.identity.norm()),
            nose_refinement=(
                "experimental_staged_nasal_preview_only"
                if staged_report.get("applied")
                else "disabled_pending_reviewed_holdout_gain"
            ),
            nose_tools_disabled_reason=(
                "Anatomik eşleme, burun ROI maskeleri ve milimetre ölçeği henüz insan onayından geçmedi."
            ),
            texture_sampling="original_exif_transposed_rgb; working_frame_visibility_and_semantics; pixel_center_resize_transform",
            texture=coverage,
            mesh=mesh_meta,
            mesh_integrity=integrity,
            video="provided_but_unused" if video_path else "not_provided",
            normalizer="isotropic_max_side_iod_with_front_iod_profile_fallback",
            device=str(device),
            peak_ram_mb=None,
            seam_method="fixed_per_triangle_copies_before_binding",
        )
        (out / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2))
        if capture_dir is not None:
            (capture_dir / "detected_observations.json").write_text(json.dumps(raw_observations, indent=2))
            (capture_dir / "reconstruction_metadata.json").write_text(json.dumps(metadata, indent=2))
            shutil.copy2(out / glb_name, capture_dir / glb_name)
            np.savez(
                capture_dir / "fitted_parameters.npz",
                identity=params.identity.detach().cpu().numpy(),
                expression=params.expression.detach().cpu().numpy(),
                pose=params.pose.detach().cpu().numpy(),
                log_scale=params.log_scale.detach().cpu().numpy(),
                translation=params.translation.detach().cpu().numpy(),
                views=np.asarray([v["name"] for v in views]),
                norm_extents=np.asarray([v["norm_extent"] for v in views], dtype=np.float32),
                visible=visible.detach().cpu().numpy(),
                normalizer=normalizer.detach().cpu().numpy(),
                yaw_degrees=np.asarray(yaw, dtype=np.float32),
            )
        model = dict(
            schema_version="1.0",
            model_id="flame-open-exp-" + mesh_meta["vertex_order_hash"][:12],
            subject_id=out.name,
            coordinate_system=FRAME,
            mesh=dict(url=glb_name, format="glb", **mesh_meta),
            texture=dict(url=tex_name, source="projected_user_photos", uv_available=True),
            landmarks=dict(url=lm_name, coordinate_space="mesh"),
            scale=SCALE,
            created_at=datetime.now(timezone.utc).isoformat(),
            pipeline=dict(
                name="flame2023_open_local_experimental_preview",
                experimental=True,
                review_status="unverified",
                production_allowed=False,
            ),
        )
        artifacts = dict(
            baseline_glb=glb_name,
            metadata="reconstruction_metadata.json",
            landmarks=lm_name,
            texture=tex_name,
        )
        if completed_tex_name is not None:
            artifacts["texture_completed"] = completed_tex_name
        if provenance_name is not None:
            artifacts["texture_provenance"] = provenance_name
        if coverage_name is not None:
            artifacts["texture_coverage"] = coverage_name
        return dict(
            model=model,
            artifacts=artifacts,
        )
