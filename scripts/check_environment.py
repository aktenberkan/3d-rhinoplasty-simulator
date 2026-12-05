"""Read-only Team Lead runtime verification (does not load AI models)."""

import importlib
import importlib.metadata as metadata
import json
import sys

import numpy as np
from packaging.specifiers import SpecifierSet

PACKAGES = (
    "fastapi",
    "uvicorn",
    "python-multipart",
    "numpy",
    "Pillow",
    "trimesh",
    "jsonschema",
    "rfc3339-validator",
    "pytest",
    "httpx",
    "ruff",
    "pip",
)

if __name__ == "__main__":
    versions = {}
    for package in PACKAGES:
        distribution = metadata.distribution(package)
        requirement = distribution.metadata.get("Requires-Python")
        if requirement and not SpecifierSet(requirement).contains("3.9.25"):
            raise RuntimeError("Python 3.9 incompatible: " + package)
        versions[package] = {"version": distribution.version, "requires_python": requirement}
    for module in (
        "fastapi",
        "uvicorn",
        "multipart",
        "numpy",
        "PIL",
        "trimesh",
        "jsonschema",
        "httpx",
        "pytest",
    ):
        importlib.import_module(module)
    assert np.dot(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 11
    print(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "executable": sys.executable,
                "imports": "passed",
                "numpy_dot": 11,
                "packages": versions,
            },
            indent=2,
        )
    )
