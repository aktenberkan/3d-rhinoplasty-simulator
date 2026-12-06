"""Split-guarded access to the existing private London archive/cache.

The archive and original cache are read-only. Metadata partition checks do not decode
locked images or inspect locked observation records. Every image/cache access is logged.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

from .london_selection import validate_locked_permit
from .observation_cache import validate_cached_observation

ROLES = ("front", "right_45", "left_45", "right_profile", "left_profile")


class LondonDataset:
    def __init__(self, manifest_path, cache, ledger, *, split="development", locked_permit=None):
        self.manifest_path = Path(manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        self.cache = Path(cache)
        self.ledger = Path(ledger)
        if split not in {"development", "validation", "locked_test"}:
            raise ValueError("unknown_london_split")
        if split == "locked_test":
            validate_locked_permit(locked_permit, self.manifest_path)
        self.split = split
        groups = {}
        for row in self.manifest["files"]:
            groups.setdefault(row["subject_id"], []).append(row)
        for rows in groups.values():
            if (
                len({r["split"] for r in rows}) != 1
                or len(rows) != 5
                or {r["view"] for r in rows} != set(ROLES)
            ):
                raise ValueError("identity_partition_or_view_integrity_failed")
        self.groups = {s: rows for s, rows in groups.items() if rows[0]["split"] == split}
        expected = {"development": 62, "validation": 20, "locked_test": 20}[split]
        if len(self.groups) != expected:
            raise ValueError("london_split_count_mismatch")

    def _record(self, operation, row):
        self.ledger.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.ledger.open("a") as stream:
            stream.write(
                json.dumps(
                    dict(
                        operation=operation, split=self.split, subject_id=row["subject_id"], view=row["view"]
                    )
                )
                + "\n"
            )
        self.ledger.chmod(0o600)

    def row(self, subject, role):
        if subject not in self.groups:
            raise ValueError("subject_outside_permitted_split")
        return next(r for r in self.groups[subject] if r["view"] == role)

    def observation(self, subject, role):
        row = self.row(subject, role)
        self._record("read_original_cache", row)
        obs = json.loads((self.cache / f"{subject}_{role}.json").read_text())
        return validate_cached_observation(obs, row, self.manifest["archive_sha256"], (1350, 1350, 3))

    def payload(self, subject, role):
        row = self.row(subject, role)
        self._record("read_original_image", row)
        with zipfile.ZipFile(self.manifest["archive_path"]) as archive:
            payload = archive.read(row["zip_member"])
        if hashlib.sha256(payload).hexdigest() != row["image_sha256"]:
            raise ValueError("source_image_hash_mismatch")
        return payload
