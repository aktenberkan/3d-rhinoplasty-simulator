"""All 510 local detections + first 12 development subject overlays. No uploads."""

import argparse
import io
import json
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from ai.flame2023.detection import TASK_SHA256, FaceDetector, load_rgb, view_problems
from ai.flame2023.observation_cache import bind_cached_observation
from ai.flame2023.provenance import code_provenance, runtime_provenance
from scripts.inspect_london_face_set import private_output, verify_manifest_archive


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--task", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    out = private_output(Path(args.output) / "summary.json").parent
    if (out / "summary.json").exists():
        raise FileExistsError("choose a new private preprocessing output directory")
    manifest = json.loads(Path(args.manifest).read_text())
    verify_manifest_archive(manifest)
    detector = FaceDetector(args.task)
    rows = []
    panels = defaultdict(list)
    t = time.perf_counter()
    qa_subjects = sorted({r["subject_id"] for r in manifest["files"] if r["split"] == "development"})[:12]
    with zipfile.ZipFile(manifest["archive_path"]) as archive:
        for row in manifest["files"]:
            payload = archive.read(row["zip_member"])
            rgb = load_rgb(io.BytesIO(payload))
            observation = detector.observe(rgb)
            if observation["valid"]:
                observation["problems"] = view_problems(
                    row["view"],
                    observation["yaw_deg"],
                    observation["sharpness"],
                    observation["crop_size"][0],
                    1,
                )
            observation = bind_cached_observation(
                observation, row, manifest["archive_sha256"], payload, rgb.shape
            )
            name = f"{row['subject_id']}_{row['view']}.json"
            dest = out / name
            dest.write_text(json.dumps(observation))
            dest.chmod(0o600)
            rows.append(
                dict(
                    subject_id=row["subject_id"],
                    view=row["view"],
                    split=row["split"],
                    observation=name,
                    face_count=observation["face_count"],
                    yaw_deg=observation.get("yaw_deg"),
                    sharpness=observation.get("sharpness"),
                    crop_size=observation.get("crop_size"),
                    problems=observation["problems"],
                    visibility_status="unreviewed",
                )
            )
            if row["subject_id"] in qa_subjects:
                tile = Image.fromarray(rgb).resize((360, 360))
                d = ImageDraw.Draw(tile)
                for i, point in enumerate(observation.get("landmarks", [])):
                    x, y = point[:2]
                    x *= 360 / rgb.shape[1]
                    y *= 360 / rgb.shape[0]
                    d.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(40, 255, 120))
                    # Candidate nasal detector IDs: labels must be visually reviewed, not an anatomy claim.
                    if i in (168, 1, 2, 358, 129, 94):
                        d.text((x + 2, y), str(i), fill=(255, 80, 60))
                d.rectangle((0, 0, 360, 32), fill="black")
                d.text(
                    (8, 8), row["view"] + " " + str(observation.get("yaw_deg", "no_face"))[:7], fill="white"
                )
                panels[row["subject_id"]].append(tile)
    detector.close()
    for subject, tiles in panels.items():
        sheet = Image.new("RGB", (360 * len(tiles), 360))
        for i, tile in enumerate(tiles):
            sheet.paste(tile, (360 * i, 0))
        sheet.save(out / (subject + ".jpg"))
    summary = dict(
        reference_kind="london_2d_only",
        ground_truth_3d=False,
        images=len(rows),
        cache_schema="london-detector-observation-v2",
        code=code_provenance(),
        runtime=runtime_provenance(),
        archive_sha256=manifest["archive_sha256"],
        task_sha256=TASK_SHA256,
        face_counts=dict(Counter(r["face_count"] for r in rows)),
        failures=sum(bool(r["problems"]) for r in rows),
        issues=dict(Counter(p for r in rows for p in r["problems"])),
        yaw_by_role={
            role: [r["yaw_deg"] for r in rows if r["view"] == role and r["yaw_deg"] is not None]
            for role in sorted({r["view"] for r in rows})
        },
        elapsed_seconds=time.perf_counter() - t,
        rows=rows,
        nose_metrics="not_validated; review detector overlays and surface mapping first",
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    html = '<meta charset="utf-8"><title>Private London QA</title><h1>Local landmark QA — unreviewed</h1>'
    for subject in panels:
        html += f'<h2>{subject}</h2><img style="width:100%" src="{subject}.jpg">'
    (out / "index.html").write_text(html)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rows", "yaw_by_role")}, indent=2))


if __name__ == "__main__":
    main()
