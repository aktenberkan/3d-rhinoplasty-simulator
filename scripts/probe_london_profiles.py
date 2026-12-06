"""Development-only profile failure probes; preserve existing cache and original pixels."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np

from ai.flame2023.detection import FaceDetector, load_rgb, view_problems
from ai.flame2023.london_protocol import LondonDataset
from ai.flame2023.observation_cache import bind_cached_observation
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def probe(manifest, cache, output, task, *, configs=None):
    root = private_output(Path(output))
    root.mkdir(mode=0o700, exist_ok=False)
    dataset = LondonDataset(manifest, cache, root / "access_ledger.jsonl", split="development")
    verify_manifest_archive(dataset.manifest)
    cases = []
    configs = configs or [
        ("threshold_020", 0.2, 0.2, "identity"),
        ("threshold_020_pad20", 0.2, 0.2, "pad"),
        ("threshold_020_crop08", 0.2, 0.2, "crop"),
        ("mirror_diagnostic_only", 0.5, 0.5, "mirror"),
    ]
    for name, detection_confidence, presence_confidence, transform in configs:
        detector = FaceDetector(
            task, min_detection_confidence=detection_confidence, min_presence_confidence=presence_confidence
        )
        dest = root / name
        dest.mkdir(mode=0o700)
        try:
            for index, sid in enumerate(sorted(dataset.groups)):
                for role in ["right_profile", "left_profile"]:
                    row = dataset.row(sid, role)
                    payload = dataset.payload(sid, role)
                    rgb = load_rgb(io.BytesIO(payload))
                    offset = np.zeros(2)
                    if transform == "pad":
                        margin = 270
                        image = np.pad(rgb, ((margin, margin), (margin, margin), (0, 0)), constant_values=128)
                        offset[:] = -margin
                    elif transform == "crop":
                        margin = 108
                        image = rgb[margin:-margin, margin:-margin].copy()
                        offset[:] = margin
                    elif transform == "mirror":
                        image = rgb[:, ::-1].copy()
                    else:
                        image = rgb
                    obs = detector.observe(image)
                    raw_valid = bool(obs.get("valid"))
                    diagnostic_yaw = obs.get("yaw_deg")
                    if raw_valid and transform != "mirror":
                        points = np.asarray(obs["landmarks"])
                        points[:, :2] += offset
                        obs["landmarks"] = points.tolist()
                        low = np.maximum(np.floor(points[:, :2].min(0)).astype(int), [0, 0])
                        high = np.minimum(np.ceil(points[:, :2].max(0)).astype(int), [1350, 1350])
                        obs["crop_size"] = (high - low).tolist()
                        obs["problems"] = view_problems(
                            role, obs["yaw_deg"], obs["sharpness"], obs["crop_size"][0], obs["face_count"]
                        )
                        in_bounds = ((points[:, :2] >= 0) & (points[:, :2] < 1350)).all(1).mean()
                        if in_bounds < 0.95:
                            obs["problems"].append("source_landmarks_out_of_bounds")
                        obs["source_in_bounds_fraction"] = float(in_bounds)
                    if transform == "mirror":
                        # Do not reuse mirrored landmark indices as anatomical correspondences.
                        obs = dict(
                            face_count=obs.get("face_count"),
                            valid=False,
                            problems=["mirror_index_permutation_unvalidated"],
                            raw_landmarker_valid=raw_valid,
                            mirrored_yaw_deg=diagnostic_yaw,
                        )
                    obs["experiment"] = dict(
                        config=name,
                        detection_confidence=detection_confidence,
                        presence_confidence=presence_confidence,
                        transform=transform,
                        source_xy_offset=offset.tolist(),
                        production_allowed=False,
                    )
                    obs = bind_cached_observation(
                        obs, row, dataset.manifest["archive_sha256"], payload, rgb.shape
                    )
                    (dest / f"{sid}_{role}.json").write_text(json.dumps(obs))
                    cases.append(
                        dict(
                            subject_id=sid,
                            role=role,
                            config=name,
                            raw_valid=raw_valid,
                            accepted=bool(obs.get("valid")) and not obs.get("problems"),
                            yaw=diagnostic_yaw,
                            issues=obs.get("problems", []),
                        )
                    )
                if (index + 1) % 10 == 0:
                    print(name, index + 1, "/62", flush=True)
                (root / "report.json").write_text(
                    json.dumps(
                        dict(
                            split="development",
                            cases=cases,
                            locked_test_touched=False,
                            note="No returned face landmarks does not identify which internal detector/presence stage failed; mirror probe is detection-only and never fit.",
                        ),
                        indent=2,
                    )
                )
        finally:
            detector.close()
    return root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--task", default="/tmp/face_landmarker.task")
    a = p.parse_args()
    probe(a.manifest, a.cache, a.output, a.task)
