"""Long-lived Pixel3DMM process: models stay loaded between jobs (runs in Pixel3DMM's own venv).

Started by ``ai.flame_tracking`` as ``python ai/pixel3dmm_worker.py`` after ``source env.sh``.
Protocol: one JSON object per line on stdin -> one JSON line on the original stdout:
    {"work": "/abs/work", "vid": "views", "track": ["iters=300", ...]}
    {"warm": true, "track": [...]}   (short run on Pixel3DMM's sample images)
 -> {"ok": true, "timings_ms": {...}}  |  {"ok": false, "error": "..."}
Everything the upstream code prints goes to ``<work>/worker.log`` (one log per job).

Per job it runs the same four upstream steps as the CLI scripts (cropping, facer
segmentation, normal + UV networks, FLAME tracking), minus MICA (unused:
``ignore_mica=True``) and minus the debug video. Saves per job: python start-up, torch
import, face detector/parser and both network checkpoints (~3.7 GB) load once.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

PROTO = os.fdopen(os.dup(1), "w", buffering=1)  # replies only; fd 1 becomes the job log
CODE = os.environ["PIXEL3DMM_CODE_BASE"]
os.environ["PIXEL3DMM_NO_VIDEO"] = "1"
sys.path.insert(0, f"{CODE}/scripts")


def _log_to(path: str):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)


_log_to(os.devnull)
os.chdir(f"{CODE}/scripts")

import network_inference  # noqa: E402  (patched safe_globals for torch>=2.6 lives at its top)
import run_cropping  # noqa: E402
import run_facer_segmentation  # noqa: E402  (loads face detector + parser at import)
from omegaconf import OmegaConf  # noqa: E402
from pixel3dmm import env_paths  # noqa: E402

_ckpt_cache: dict = {}
_load = network_inference.p3dmm_system.load_from_checkpoint


def _cached_load(path, *a, **k):
    if path not in _ckpt_cache:
        _ckpt_cache[path] = _load(path, *a, **k)
    return _ckpt_cache[path]


network_inference.p3dmm_system.load_from_checkpoint = _cached_load
BASE_CFG = OmegaConf.load(f"{CODE}/configs/base.yaml")
TRACK_CFG = OmegaConf.load(f"{CODE}/configs/tracking.yaml")


def _warm():
    """Load both networks now so the first job does not pay for it."""
    import torch

    for ck in (env_paths.CKPT_N_PRED, env_paths.CKPT_UV_PRED):
        m = _cached_load(ck, strict=False)
        if next(m.parameters()).device.type != "cuda":
            _ckpt_cache[ck] = m.cuda()
    torch.cuda.synchronize()


def _warm_job(track: list) -> dict:
    """Short tracking run on Pixel3DMM's own sample images (not user data) with the caller's
    tracker settings: pays torch.compile, detector and CUDA set-up before the first real job."""
    import shutil
    import tempfile

    src = f"{CODE}/media/example_multi_images"
    if not os.path.isdir(src):
        return {"ok": False, "error": "no sample images"}
    work = tempfile.mkdtemp(prefix="p3dmm_warm_")
    try:
        os.makedirs(f"{work}/input/views")
        for i, f in enumerate(sorted(os.listdir(src))[:3]):
            shutil.copy(f"{src}/{f}", f"{work}/input/views/{i:02d}.jpg")
        return run_job({"work": work, "vid": "views", "track": track})
    finally:
        _log_to(os.devnull)
        shutil.rmtree(work, ignore_errors=True)


def run_job(req: dict) -> dict:
    from pixel3dmm.tracking import tracker as tracker_mod

    work, vid = req["work"], req["vid"]
    env_paths.PREPROCESSED_DATA = f"{work}/pre"
    env_paths.TRACKING_OUTPUT = f"{work}/track"
    os.environ["PIXEL3DMM_PREPROCESSED_DATA"] = env_paths.PREPROCESSED_DATA
    os.environ["PIXEL3DMM_TRACKING_OUTPUT"] = env_paths.TRACKING_OUTPUT
    _log_to(f"{work}/worker.log")
    t, times = time.perf_counter(), {}

    def lap(name):
        nonlocal t
        now = time.perf_counter()
        times[f"pixel3dmm_{name}_ms"] = round((now - t) * 1000, 1)
        t = now

    os.chdir(f"{CODE}/scripts")
    run_cropping.main(video_or_images_path=f"{work}/input/{vid}")
    lap("crop")
    run_facer_segmentation.main(video_name=vid)
    lap("segment")
    for kind in ("normals", "uv_map"):
        cfg = OmegaConf.merge(BASE_CFG, OmegaConf.from_dotlist([f"model.prediction_type={kind}", f"video_name={vid}"]))
        network_inference.main(cfg)
        lap(kind)
    cfg = OmegaConf.merge(TRACK_CFG, OmegaConf.from_dotlist([f"video_name={vid}", *req.get("track", [])]))
    tracker_mod.Tracker(cfg).run()
    lap("track")
    return {"ok": True, "timings_ms": times}


def main():
    try:
        _warm()
        PROTO.write(json.dumps({"ready": True}) + "\n")
    except Exception:
        PROTO.write(json.dumps({"ready": False, "error": traceback.format_exc()[-1500:]}) + "\n")
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            out = _warm_job(req["track"]) if req.get("warm") else run_job(req)
        except BaseException as e:  # tracker calls exit() on some paths; keep the worker alive
            out = {"ok": False, "error": f"{type(e).__name__}: {traceback.format_exc()[-1500:]}"}
        finally:
            _log_to(os.devnull)
            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass
        PROTO.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
