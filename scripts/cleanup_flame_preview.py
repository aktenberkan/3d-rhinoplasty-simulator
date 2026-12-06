"""Explicit local cleanup tool for private FLAME preview runtime directories."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def _assert_outside_git(path: Path) -> Path:
    resolved = path.resolve()
    if any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
        raise ValueError(f"refusing to operate inside a Git repository: {resolved}")
    return resolved


def cleanup_preview(
    root: str | Path | None = None,
    *,
    job_id: str | None = None,
    delete_all: bool = False,
    dry_run: bool = False,
) -> dict:
    base = _assert_outside_git(
        Path(root) if root is not None else Path(tempfile.gettempdir()) / "flame2023-private" / "preview-runtime"
    )
    outputs_dir = base / "outputs"
    inputs_dir = base / "inputs"
    existing_jobs = sorted(p.name for p in outputs_dir.iterdir() if p.is_dir()) if outputs_dir.is_dir() else []

    if job_id is not None:
        if Path(job_id).name != job_id or job_id in {".", ".."} or "/" in job_id or "\\" in job_id:
            raise ValueError("invalid job_id")
        targets = [job_id] if job_id in existing_jobs else []
    elif delete_all:
        targets = existing_jobs
    else:
        return dict(
            root=str(base),
            dry_run=dry_run,
            existing_jobs=existing_jobs,
            removed_jobs=[],
        )

    removed = []
    for item in targets:
        out_path = _assert_outside_git(outputs_dir / item)
        in_path = _assert_outside_git(inputs_dir / item)
        if not dry_run:
            if out_path.exists():
                shutil.rmtree(out_path)
            if in_path.exists():
                shutil.rmtree(in_path)
        removed.append(item)
    return dict(
        root=str(base),
        dry_run=dry_run,
        existing_jobs=existing_jobs,
        removed_jobs=removed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None, help="Preview runtime root outside Git")
    parser.add_argument("--list", action="store_true", help="List existing preview result job IDs")
    parser.add_argument("--job-id", default=None, help="Delete one specific preview job ID")
    parser.add_argument("--all", action="store_true", help="Delete all preview result folders")
    parser.add_argument("--dry-run", action="store_true", help="Report matching folders without deleting")
    args = parser.parse_args()
    if not (args.list or args.job_id or args.all):
        args.list = True
    summary = cleanup_preview(args.root, job_id=args.job_id, delete_all=args.all, dry_run=args.dry_run)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
