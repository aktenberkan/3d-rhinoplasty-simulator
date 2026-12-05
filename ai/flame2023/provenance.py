"""Code/runtime evidence without including images, parameters or private file paths."""

import hashlib
import importlib.metadata
import platform
import subprocess
from pathlib import Path


def code_provenance(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    sources = []
    for folder in ("ai/flame2023", "geometry", "services/api", "scripts"):
        for path in (root / folder).glob("*.py"):
            sources.append(path)
    for path in sorted(sources):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes())
    result = dict(
        source_sha256=digest.hexdigest(),
        source_file_count=len(sources),
        commit=None,
        branch=None,
        working_tree_dirty=None,
    )
    try:

        def git(*args):
            return subprocess.check_output(
                ["git", "-C", str(root), *args], text=True, stderr=subprocess.DEVNULL
            ).strip()

        result.update(
            commit=git("rev-parse", "HEAD"),
            branch=git("branch", "--show-current"),
            working_tree_dirty=bool(git("status", "--porcelain")),
        )
    except (OSError, subprocess.CalledProcessError):
        result["git_status"] = "unavailable"
    return result


def runtime_provenance():
    versions = {}
    for package in ("torch", "numpy", "scipy", "Pillow", "mediapipe", "trimesh"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        packages=versions,
    )
