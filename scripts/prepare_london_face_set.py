"""Deterministic subject-only partitions. ZIP remains outside Git; no extraction."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.inspect_london_face_set import inspect, private_output


def prepare(report, seed=20261205):
    if (
        not report["expected_sha_matches"]
        or report["decode_errors"]
        or report["missing_views"]
        or report["duplicate_pixels"]
    ):
        raise ValueError("dataset inventory gate failed")
    subjects = sorted(
        {r["subject"] for r in report["files"]}, key=lambda s: hashlib.sha256(f"{seed}:{s}".encode()).digest()
    )
    if len(subjects) != 102:
        raise ValueError("expected 102 verified subjects")
    assignment = {
        s: ("development" if i < 62 else "validation" if i < 82 else "locked_test")
        for i, s in enumerate(subjects)
    }
    folds = {s: i % 5 for i, s in enumerate(subjects)}
    rows = []
    for original in report["files"]:
        s = original["subject"]
        rows.append(
            dict(
                subject_id="subject_" + hashlib.sha256(s.encode()).hexdigest()[:12],
                view=original["view"],
                zip_member=original["member"],
                image_sha256=original["image_sha256"],
                quality=original["quality"],
                landmark_path=None,
                split=assignment[s],
                fold=folds[s],
            )
        )
    return dict(
        seed=seed,
        reference_kind="london_2d_only",
        archive_sha256=report["archive_sha256"],
        split_counts=dict(development=62, validation=20, locked_test=20),
        files=rows,
        fold_policy="subject-level round-robin after seeded hash shuffle; locked test excluded from tuning",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--output", required=True)
    p.add_argument("--seed", type=int, default=20261205)
    args = p.parse_args()
    manifest = prepare(inspect(args.archive), args.seed)
    manifest["archive_path"] = str(Path(args.archive).expanduser().resolve())
    dest = private_output(args.output)
    dest.write_text(json.dumps(manifest, indent=2))
    dest.chmod(0o600)
    print(json.dumps(manifest["split_counts"]))


if __name__ == "__main__":
    main()
