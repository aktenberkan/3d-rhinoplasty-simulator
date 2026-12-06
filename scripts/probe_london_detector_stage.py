"""Diagnose the pinned landmarker bundle's face-detector submodel on development only."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import mediapipe as mp
import numpy as np

from ai.flame2023.detection import TASK_SHA256, load_rgb
from ai.flame2023.london_protocol import LondonDataset
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def run(manifest, cache, output, task):
    root = private_output(Path(output))
    root.mkdir(mode=0o700, exist_ok=False)
    task_bytes = Path(task).read_bytes()
    if hashlib.sha256(task_bytes).hexdigest() != TASK_SHA256:
        raise ValueError("unverified_landmarker_asset")
    with zipfile.ZipFile(io.BytesIO(task_bytes)) as archive:
        detector_bytes = archive.read("face_detector.tflite")
    dataset = LondonDataset(manifest, cache, root / "access_ledger.jsonl")
    verify_manifest_archive(dataset.manifest)
    report = dict(
        split="development",
        task_sha256=TASK_SHA256,
        submodel_sha256=hashlib.sha256(detector_bytes).hexdigest(),
        note="Direct task submodel probe uses FaceDetector graph; graph preprocessing may differ from the combined FaceLandmarker. Counts localize likely bottlenecks, not guaranteed internal graph traces.",
        rows=[],
    )
    for confidence in [0.5, 0.2]:
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=detector_bytes, delegate=mp.tasks.BaseOptions.Delegate.CPU
            ),
            min_detection_confidence=confidence,
        )
        detector = mp.tasks.vision.FaceDetector.create_from_options(options)
        try:
            for sid in sorted(dataset.groups):
                for role in ["front", "right_profile", "left_profile"]:
                    rgb = load_rgb(io.BytesIO(dataset.payload(sid, role)))
                    obs = dataset.observation(sid, role)
                    result = detector.detect(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
                    )
                    report["rows"].append(
                        dict(
                            subject_id=sid,
                            role=role,
                            confidence=confidence,
                            face_detector_count=len(result.detections),
                            landmarker_valid=bool(obs.get("valid")),
                            detections=[
                                dict(
                                    score=float(d.categories[0].score),
                                    box=dict(
                                        x=d.bounding_box.origin_x,
                                        y=d.bounding_box.origin_y,
                                        width=d.bounding_box.width,
                                        height=d.bounding_box.height,
                                    ),
                                )
                                for d in result.detections
                            ],
                        )
                    )
                (root / "report.json").write_text(json.dumps(report, indent=2))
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
    run(a.manifest, a.cache, a.output, a.task)
