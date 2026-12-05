"""Inspect London JPEGs inside ZIP without extraction; private per-file reports."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image, ImageOps

EXPECTED_SHA = "5f8414b3b89275d56e8d8d335e597c97583a65f265b7fc88be83024274103b54"
VIEWS = {
    "front.jpeg": "front",
    "right45.jpeg": "right_45",
    "left45.jpeg": "left_45",
    "right_profile.jpeg": "right_profile",
    "left_profile.jpeg": "left_profile",
}


def private_output(path):
    path = Path(path).expanduser().resolve()
    if any((parent / ".git").exists() for parent in (path, *path.parents)):
        raise ValueError("private artifacts must be outside every Git checkout")
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def verify_manifest_archive(manifest):
    """Refuse stale/tampered manifests before any private image observation is reused."""
    digest = hashlib.sha256()
    path = Path(manifest["archive_path"]).expanduser()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != manifest["archive_sha256"] or digest.hexdigest() != EXPECTED_SHA:
        raise ValueError("dataset_archive_hash_mismatch")
    return path


def image_members(archive):
    for entry in archive.infolist():
        parts = PurePosixPath(entry.filename).parts
        if entry.is_dir() or "__MACOSX" in parts or any(p.startswith(".") for p in parts):
            continue
        if len(parts) != 3 or parts[0] != "photos" or parts[-1] not in VIEWS:
            raise ValueError("unexpected dataset entry: " + entry.filename)
        if entry.file_size > 20 * 1024 * 1024:
            raise ValueError("oversized image entry")
        yield entry


def inspect(path):
    path = Path(path).expanduser()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, failures = [], []
    hashes, encoded = defaultdict(list), defaultdict(list)
    seen = set()
    with zipfile.ZipFile(path) as archive:
        for entry in image_members(archive):
            name = entry.filename
            if name in seen:
                raise ValueError("duplicate ZIP member name")
            seen.add(name)
            try:
                payload = archive.read(entry)
                with Image.open(io.BytesIO(payload)) as im:
                    im.load()
                    shape = [im.width, im.height, im.mode]
                    exif = {str(k): str(v) for k, v in im.getexif().items()}
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                    pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
                    gray = np.asarray(rgb.convert("L").resize((256, 256)), dtype=float)
                    lap = (
                        gray[1:-1, 2:]
                        + gray[1:-1, :-2]
                        + gray[2:, 1:-1]
                        + gray[:-2, 1:-1]
                        - 4 * gray[1:-1, 1:-1]
                    )
                binary_hash = hashlib.sha256(payload).hexdigest()
                row = dict(
                    member=name,
                    subject=PurePosixPath(name).parts[1],
                    view=VIEWS[PurePosixPath(name).name],
                    shape=shape,
                    image_sha256=binary_hash,
                    pixels_sha256=pixel_hash,
                    exif=exif,
                    quality=dict(
                        global_laplacian_variance=float(lap.var()),
                        face_count=None,
                        yaw_deg=None,
                        crop_size=None,
                        landmarks_status="not_processed",
                    ),
                )
                rows.append(row)
                hashes[pixel_hash].append(name)
                encoded[binary_hash].append(name)
            except (OSError, ValueError) as exc:
                failures.append(dict(member=name, error=type(exc).__name__))
    subjects = defaultdict(list)
    for row in rows:
        subjects[row["subject"]].append(row["view"])
    missing = {
        k: sorted(set(VIEWS.values()) - set(v)) for k, v in subjects.items() if set(v) != set(VIEWS.values())
    }
    report = dict(
        archive_sha256=digest,
        expected_sha_matches=digest == EXPECTED_SHA,
        subject_count=len(subjects),
        image_count=len(rows),
        decode_errors=failures,
        missing_views=missing,
        duplicate_pixels=[v for v in hashes.values() if len(v) > 1],
        duplicate_files=[v for v in encoded.values() if len(v) > 1],
        image_shapes=dict(Counter(str(r["shape"]) for r in rows)),
        exif_image_count=sum(bool(r["exif"]) for r in rows),
        files=rows,
        reference_kind="london_2d_only",
        ground_truth_3d=False,
    )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = inspect(args.archive)
    dest = private_output(args.output)
    dest.write_text(json.dumps(report, indent=2))
    dest.chmod(0o600)
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    if not report["expected_sha_matches"] or report["decode_errors"] or report["missing_views"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
