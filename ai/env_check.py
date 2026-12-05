"""GPU / CUDA environment check for the AI pipeline.

Run:  python -m ai.env_check
Fails (exit 1) unless a real CUDA matmul runs and matches the CPU result.
"""
from __future__ import annotations

import json
import sys
import time


def main() -> int:
    import torch

    info: dict = {
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if not info["cuda_available"]:
        print(json.dumps(info, indent=2))
        return 1

    dev = torch.device("cuda:0")
    major, minor = torch.cuda.get_device_capability(dev)
    info.update(
        device_name=torch.cuda.get_device_name(dev),
        compute_capability=f"sm_{major}{minor}",
        arch_list=torch.cuda.get_arch_list(),
        arch_supported=f"sm_{major}{minor}" in torch.cuda.get_arch_list(),
        total_vram_mb=round(torch.cuda.get_device_properties(dev).total_memory / 2**20),
    )

    torch.manual_seed(0)
    a = torch.randn(2048, 2048)
    b = torch.randn(2048, 2048)
    ref = a @ b
    ga, gb = a.to(dev), b.to(dev)
    ga @ gb  # warm-up: cuBLAS handle/kernel selection
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        out = ga @ gb
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / 10
    max_err = (out.cpu() - ref).abs().max().item()
    info.update(
        matmul_2048_ms=round(elapsed * 1000, 3),
        matmul_tflops=round(2 * 2048**3 / elapsed / 1e12, 2),
        matmul_max_abs_err_vs_cpu=max_err,
        matmul_ok=max_err < 1e-1,  # TF32 tolerance
    )
    print(json.dumps(info, indent=2))
    return 0 if info["arch_supported"] and info["matmul_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
