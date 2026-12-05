"""Private generated paths and an explicit publication registry."""

from pathlib import Path, PurePosixPath

ALLOWED = {".glb", ".json", ".png", ".jpg", ".npz"}


class ArtifactStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.registered = {}

    def checked_path(self, relative):
        if not isinstance(relative, str) or "\\" in relative or "\x00" in relative:
            raise ValueError("invalid artifact path")
        parts = PurePosixPath(relative)
        if parts.is_absolute() or any(p in ("..", ".") for p in relative.split("/")):
            raise ValueError("invalid artifact path")
        candidate = self.root.joinpath(*parts.parts)
        if any(p.is_symlink() for p in [candidate, *candidate.parents] if p != self.root.parent):
            raise ValueError("symlink artifact forbidden")
        resolved = candidate.resolve()
        if self.root not in resolved.parents or resolved.suffix.lower() not in ALLOWED:
            raise ValueError("artifact outside output root or unsupported type")
        if not resolved.is_file():
            raise ValueError("artifact missing")
        return resolved

    def register(self, paths):
        checked = {p: self.checked_path(p) for p in paths}
        self.registered.update(checked)

    def get(self, relative):
        if relative not in self.registered:
            raise ValueError("artifact not registered")
        current = self.checked_path(relative)
        if current != self.registered[relative]:
            raise ValueError("artifact path changed")
        return current
