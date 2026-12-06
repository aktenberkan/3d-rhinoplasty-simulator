"""Multi-view FLAME fit with Pixel3DMM (CC BY-NC code/weights), run in its own venv.

Pixel3DMM needs its own Python env (numpy 1.23, pytorch3d, nvdiffrast), so the four
upstream steps run as subprocesses: preprocessing (PIPNet crop, MICA, facer
segmentation) -> normal net -> UV net -> joint multi-image FLAME tracking.

Input photos are first cut by us to equal-size squares around the face (MediaPipe
landmark box), so Pixel3DMM's single static crop is valid for every view and each
tracked pixel maps back to its original photo exactly:
    photo_xy = our_offset + (p3dmm_offset + crop512_xy * p3dmm_scale) * our_scale

Environment: ``PIXEL3DMM_ROOT`` (folder with ``env.sh`` and ``.venv``), default
``~/workspace/pixel3dmm-trial``. ``env.sh`` sets CUDA and ``PIXEL3DMM_FLAME_PKL``
(FLAME 2023 Open, CC-BY-4.0).
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PIXEL3DMM_ROOT = Path(os.environ.get("PIXEL3DMM_ROOT", Path.home() / "workspace/pixel3dmm-trial"))
SQUARE = 1024          # our per-view square crop size (px)
CROP_MARGIN = 1.9      # square side = margin x landmark-box side (whole head + some hair)
TRACK_ITERS = int(os.environ.get("RHINO_FLAME_ITERS", "300"))          # per-view stage
TRACK_GLOBAL_ITERS = int(os.environ.get("RHINO_FLAME_GLOBAL_ITERS", "600"))  # joint stage (1000: ~10 s slower, see eval_flame)
TRACK_ARGS = ("include_neck=False w_exp=0.1 use_mouth_lmk=False w_shape=0.01 w_shape_general=0.001 "
              "normal_super=2000.0 sil_super=1000.0 use_flame2023=True ignore_mica=True is_discontinuous=True")


USE_WORKER = os.environ.get("RHINO_P3DMM_WORKER", "1") == "1"  # 0 = one subprocess per step (slow, no state)
WORKER_PY = Path(__file__).with_name("pixel3dmm_worker.py")
WORKER_LOG = Path(os.environ.get("RHINO_P3DMM_WORKER_LOG", Path(__file__).resolve().parents[1] / "outputs/pixel3dmm_worker.log"))


class TrackingError(RuntimeError):
    pass


class _Worker:
    """One long-lived ``pixel3dmm_worker.py`` (models stay loaded). Jobs are serialised."""

    def __init__(self):
        self.proc = None
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.error = None

    def _spawn(self):
        WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
        cmd = f"source {shlex.quote(str(PIXEL3DMM_ROOT / 'env.sh'))} && exec python {shlex.quote(str(WORKER_PY))}"
        self.proc = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(WORKER_LOG, "a"), text=True, bufsize=1)
        line = self.proc.stdout.readline()
        msg = json.loads(line) if line.strip() else {"ready": False, "error": "worker exited during start-up"}
        if not msg.get("ready"):
            self.proc.kill()
            self.proc = None
            raise TrackingError(f"Pixel3DMM worker failed to start: {msg.get('error', '')[-600:]}")

    def start(self):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.ready.clear()
                try:
                    self._spawn()
                    self._warm()
                    self.error = None
                except Exception as e:
                    self.error = e
                    raise
                finally:
                    self.ready.set()

    def _warm(self):
        """Same tracker settings as real jobs (so torch.compile graphs are reused), 10 iterations."""
        if os.environ.get("RHINO_P3DMM_WARMUP", "1") != "1":
            return
        req = {"warm": True, "track": ["iters=10", "global_iters=10", *TRACK_ARGS.split()]}
        try:
            self.proc.stdin.write(json.dumps(req) + "\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()  # result ignored: a failed warm-up only slows the first job
        except (BrokenPipeError, OSError):
            pass

    def start_async(self):
        threading.Thread(target=lambda: self._quiet(self.start), daemon=True, name="pixel3dmm-worker").start()

    @staticmethod
    def _quiet(fn):
        try:
            fn()
        except Exception:
            pass

    def run(self, req: dict) -> dict:
        for _attempt in (0, 1):  # a crashed worker is restarted once
            self.start()
            with self.lock:
                try:
                    self.proc.stdin.write(json.dumps(req) + "\n")
                    self.proc.stdin.flush()
                    line = self.proc.stdout.readline()
                except (BrokenPipeError, OSError):
                    line = ""
            if line.strip():
                out = json.loads(line)
                if not out.get("ok"):
                    raise TrackingError(f"Pixel3DMM worker job failed: {out.get('error', '')[-800:]}")
                return out
            if self.proc is not None:
                self.proc.kill()
                self.proc = None
        raise TrackingError("Pixel3DMM worker died twice")


WORKER = _Worker()


@dataclass
class ViewCamera:
    """Canonical-space point -> original-photo px for one view (rigid head pose of that view,
    Kabsch-fitted from the canonical to the tracked mesh, then Pixel3DMM's pinhole + crops):
        c = A @ v + b (OpenGL camera, looks along -z);  x = ax * c_x / -c_z + bx;  y = ay * c_y / -c_z + by
    """
    A: np.ndarray
    b: np.ndarray
    ax: float
    bx: float
    ay: float
    by: float

    def cam(self, V):
        return V @ self.A.T + self.b if isinstance(V, np.ndarray) else V @ V.new_tensor(self.A).T + V.new_tensor(self.b)

    def project(self, V):
        """(N,2) px and (N,) depth (larger = farther); numpy or torch in, same type out."""
        c = self.cam(V)
        d = -c[:, 2]
        x = self.ax * c[:, 0] / d + self.bx
        y = self.ay * c[:, 1] / d + self.by
        st = np.stack if isinstance(V, np.ndarray) else __import__("torch").stack
        return st([x, y], 1), d

    def facing(self, N):
        """cos between normals and the camera's viewing axis (1 = facing the camera)."""
        return (N @ self.A.T)[:, 2] if isinstance(N, np.ndarray) else (N @ N.new_tensor(self.A).T)[:, 2]


@dataclass
class TrackedView:
    name: str
    vertices: np.ndarray   # (5023,3) posed FLAME vertices (tracker world space)
    proj: np.ndarray       # (5023,3) original-photo px x, px y, camera depth (larger = farther)
    normals_cam: np.ndarray  # (5023,3) normals in camera space, camera looks along +z
    camera: "ViewCamera" = None  # canonical shape -> this photo (rigid; for the hair shell)


@dataclass
class TrackingResult:
    canonical: np.ndarray  # (5023,3) front view's fitted mesh before head pose (export shape), metres
    views: list
    timings_ms: dict
    work_dir: Path
    crops: dict = None  # view name -> (x0, y0, scale) of our square crop


def square_crop(img: np.ndarray, lms2d: np.ndarray):
    """Equal-size square around the landmark box (edge-padded). Returns (crop, x0, y0, scale)."""
    import cv2

    x0, y0 = lms2d.min(0)
    x1, y1 = lms2d.max(0)
    side = CROP_MARGIN * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 0.08 * side  # a bit up: keep the forehead/hair
    ox, oy = int(round(cx - side / 2)), int(round(cy - side / 2))
    s = int(round(side))
    h, w = img.shape[:2]
    pad = max(0, -ox, -oy, ox + s - w, oy + s - h)
    src = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE) if pad else img
    crop = src[oy + pad:oy + pad + s, ox + pad:ox + pad + s]
    return cv2.resize(crop, (SQUARE, SQUARE), interpolation=cv2.INTER_AREA), ox, oy, s / SQUARE


def _run(cmd: str, log_path: Path, env_over: dict):
    script = f"source {shlex.quote(str(PIXEL3DMM_ROOT / 'env.sh'))} && " + " ".join(
        f"export {k}={shlex.quote(str(v))} &&" for k, v in env_over.items()) + " " + cmd
    with open(log_path, "w") as fh:
        r = subprocess.run(["bash", "-c", script], stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        tail = log_path.read_text()[-800:]
        raise TrackingError(f"Pixel3DMM step failed ({log_path.name}): {tail}")


def _project(v: np.ndarray, cam: dict, size: int) -> np.ndarray:
    """Pixel3DMM ``project_points_screen_space`` in numpy (same intrinsics hack), crop px."""
    fl, pp = float(np.asarray(cam["fl"]).reshape(-1)[0]), np.asarray(cam["pp"]).reshape(-1)
    K = np.eye(3)
    K[0, 0] = K[1, 1] = fl * size
    K[:2, 2] = size / 2 + 0.5 + pp * (size / 2 + 0.5)
    K[0, 2] = size - K[0, 2]
    W = np.eye(4)
    W[:3, :3] = np.asarray(cam["R_base_0"]).reshape(3, 3)
    W[:3, 3] = np.asarray(cam["t_base_0"]).reshape(3)
    c = np.c_[v, np.ones(len(v))] @ W.T
    p = c[:, :3] / -c[:, [2]]
    s = -(p @ K.T)[:, :2]
    return np.column_stack([size - 1 - s[:, 0], s[:, 1], -c[:, 2]]), W[:3, :3]


def track(images: dict, lms: dict, work_dir: Path) -> TrackingResult:
    """``images``/``lms``: view name -> RGB uint8 photo / (478,2) MediaPipe px. Order is kept."""
    import cv2

    timings = {}
    work_dir = Path(work_dir).resolve()  # Pixel3DMM scripts cd into their code base
    vid = "views"
    inp = work_dir / "input" / vid
    inp.mkdir(parents=True, exist_ok=True)
    names, crops = list(images), {}
    for i, n in enumerate(names):
        crop, ox, oy, sc = square_crop(images[n], lms[n])
        crops[n] = (ox, oy, sc)
        cv2.imwrite(str(inp / f"{i:02d}_{n}.jpg"), crop[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    if USE_WORKER:
        t = time.perf_counter()
        out = WORKER.run({"work": str(work_dir), "vid": vid,
                          "track": [f"iters={TRACK_ITERS}", f"global_iters={TRACK_GLOBAL_ITERS}", *TRACK_ARGS.split()]})
        timings.update(out["timings_ms"])
        timings["pixel3dmm_worker_total_ms"] = (time.perf_counter() - t) * 1000
    else:
        _track_subprocesses(work_dir, inp, vid, timings)
    res = _read_tracking(work_dir, vid, names, crops)
    res.timings_ms.update(timings)
    res.crops = crops
    return res


def _track_subprocesses(work_dir: Path, inp: Path, vid: str, timings: dict):
    env = {"PIXEL3DMM_PREPROCESSED_DATA": work_dir / "pre", "PIXEL3DMM_TRACKING_OUTPUT": work_dir / "track"}
    code = "cd \"$PIXEL3DMM_CODE_BASE\" && python"
    steps = [
        ("preprocess", f"{code} scripts/run_preprocessing.py --video_or_images_path {shlex.quote(str(inp))}"),
        ("normals", f"{code} scripts/network_inference.py model.prediction_type=normals video_name={vid}"),
        ("uv", f"{code} scripts/network_inference.py model.prediction_type=uv_map video_name={vid}"),
        ("track", f"{code} scripts/track.py video_name={vid} iters={TRACK_ITERS} "
                  f"global_iters={TRACK_GLOBAL_ITERS} {TRACK_ARGS}"),
    ]
    for name, cmd in steps:
        t = time.perf_counter()
        _run(cmd, work_dir / f"{name}.log", env)
        timings[f"pixel3dmm_{name}_ms"] = (time.perf_counter() - t) * 1000


def _read_tracking(work_dir: Path, vid: str, names: list, crops: dict) -> TrackingResult:
    import torch
    import trimesh

    tdirs = sorted((work_dir / "track").glob(f"{vid}_*"))
    if not tdirs:
        raise TrackingError("Pixel3DMM produced no tracking output")
    td = tdirs[0]
    cy0, cy1, cx0, cx1 = np.load(work_dir / "pre" / vid / "crop_ymin_ymax_xmin_xmax.npy")
    # Export shape = the FRONT view's own fitted mesh before head pose (identity + its expression,
    # eyelids and eye gaze), so eyes/eyelids sit exactly where the front photo's texture puts them.
    base = np.asarray(trimesh.load(td / "mesh/00000.ply", process=False).vertices)
    rigid = np.arange(len(base)) < N_RIGID  # eyeballs rotate with gaze: not used for the rigid fit
    views = []
    for i, n in enumerate(names):
        frame = torch.load(td / f"checkpoint/{i:05d}.frame", weights_only=False)
        ply = trimesh.load(td / f"mesh/{i:05d}.ply", process=False)
        # the saved per-frame mesh lacks the per-view head pose; the tracker renders v @ R.T + t
        Rh = np.asarray(frame["flame"]["R_rotation_matrix"]).reshape(3, 3)
        th = np.asarray(frame["flame"]["t"]).reshape(3)
        v0 = np.asarray(ply.vertices)
        v = v0 @ Rh.T + th
        p, R = _project(v, frame["camera"], 512)
        s1 = (cx1 - cx0) / 512.0
        ox, oy, sc = crops[n]
        px = ox + (cx0 + p[:, 0] * s1) * sc
        py = oy + (cy0 + p[:, 1] * s1) * sc
        mesh = trimesh.Trimesh(v, np.asarray(ply.faces), process=False)
        ncam = np.asarray(mesh.vertex_normals) @ R.T
        ncam[:, 2] *= -1  # camera looks along -z in OpenGL; flip so +z = away from the camera
        views.append(TrackedView(n, v, np.column_stack([px, py, p[:, 2]]), ncam,
                                 _view_camera(base, v0, Rh, th, frame["camera"], (cx0, cy0, s1), crops[n], rigid)))
    return TrackingResult(base, views, {}, work_dir)


N_RIGID = 3931  # FLAME vertices before the eyeballs


def _kabsch(src: np.ndarray, dst: np.ndarray):
    cs, cd = src.mean(0), dst.mean(0)
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    Q = Vt.T @ D @ U.T
    return Q, cd - Q @ cs


def _view_camera(base, v_view, Rh, th, cam, crop512, crop_ours, rigid=None) -> ViewCamera:
    """Rigid map base shape -> this view's tracked (unposed) mesh, then head pose, camera, crops."""
    sel = slice(None) if rigid is None else rigid
    Q, q = _kabsch(base[sel], v_view[sel])
    size = 512
    fl, pp = float(np.asarray(cam["fl"]).reshape(-1)[0]), np.asarray(cam["pp"]).reshape(-1)
    k00 = fl * size
    k02 = size - (size / 2 + 0.5 + pp[0] * (size / 2 + 0.5))
    k12 = size / 2 + 0.5 + pp[1] * (size / 2 + 0.5)
    Wr = np.asarray(cam["R_base_0"]).reshape(3, 3)
    wt = np.asarray(cam["t_base_0"]).reshape(3)
    A = Wr @ Rh @ Q
    b = Wr @ (Rh @ q + th) + wt
    cx0, cy0, s1 = crop512
    ox, oy, sc = crop_ours
    return ViewCamera(A, b, ax=sc * s1 * k00, bx=ox + sc * (cx0 + s1 * (size - 1 - k02)),
                      ay=-sc * s1 * k00, by=oy + sc * (cy0 + s1 * k12))
