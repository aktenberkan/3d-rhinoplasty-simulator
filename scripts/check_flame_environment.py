import importlib.metadata
import json
import platform
import shutil
import subprocess

import torch

from ai.flame2023.asset_loader import load_asset


def main():
    report = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        mps_available=torch.backends.mps.is_available(),
        cuda_version=torch.version.cuda,
        packages={},
    )
    for name in ("numpy", "scipy", "Pillow", "mediapipe", "trimesh"):
        try:
            report["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][name] = None
    try:
        _, report["model"] = load_asset()
    except (ValueError, FileNotFoundError) as exc:
        report["model_error"] = str(exc)
    report["nvidia_smi"] = (
        subprocess.check_output(["nvidia-smi"], text=True) if shutil.which("nvidia-smi") else "not_available"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
