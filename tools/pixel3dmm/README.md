# Pixel3DMM setup for `RHINO_PIPELINE=flame`

The FLAME pipeline (`ai/flame_*.py`) runs Pixel3DMM tracking in its own Python 3.9 venv **outside this repo**
(default `~/workspace/pixel3dmm-trial`, override with `PIXEL3DMM_ROOT`). Nothing it downloads is committed.

| File | Purpose |
|---|---|
| `setup.sh` | Clone upstream at the tested commit, apply the local patch, install CUDA 12.8 nvcc (micromamba, user dir), venv, deps, CUDA extensions, Drive weights. |
| `env.sh` | Sourced by the worker/subprocesses: paths, CUDA, `PIXEL3DMM_FLAME_PKL`. |
| `pixel3dmm-local.patch` | Our changes to upstream: torch>=2.6 checkpoint loading, FLAME path from env, `PIXEL3DMM_COMPILE`, zero shape when MICA is skipped, `PIXEL3DMM_NO_VIDEO`, `PIXEL3DMM_SKIP_MICA`. |

Manual steps (licence acceptance or browser download, not scripted):
1. `pixel3dmm/pretrained_weights/uv.ckpt` and `normals.ckpt` — links in the upstream Pixel3DMM README.
2. `flame/FLAME2023Open/flame2023_Open.pkl` — FLAME 2023 Open (CC-BY-4.0) from the FLAME website (free account).

Tested on: WSL2 Ubuntu, RTX 50xx (`TORCH_CUDA_ARCH_LIST=12.0`), torch 2.7.1+cu128. `setup.sh` is a transcript
of the developer install and has not been run from scratch on a clean machine.

Check: start the API with `RHINO_PIPELINE=flame` and open `GET /health`; the first job after start-up includes a ~20 s worker warm-up.
Remove: `rm -rf ~/workspace/pixel3dmm-trial` and the `~/.insightface/models` symlink.
