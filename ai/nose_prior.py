"""Learned nose-depth prior for three-view FLAME fits (no profile photo needed).

Trained by ``scripts/train_nose_prior.py`` on London subjects: for every training subject a
smooth depth field (same 5 radial bases along nasion->subnasale as ``ai.profile_refinement``)
is fitted to its real profile photos; a ridge model then predicts those 5 coefficients from the
three-view fit's own nose profile. At run time only the mesh is needed.
Coordinates: FLAME metres, Y up, Z forward. The model file holds only regression numbers.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).with_name("nose_prior.json")
FEATURE_T = np.linspace(-0.1, 1.15, 11)   # nasion=0 .. subnasale=1


def _basis(t):
    return np.exp(-0.5 * ((np.asarray(t)[..., None] - np.linspace(0, 1, 5)) / 0.22) ** 2)


def features(base: np.ndarray, topo) -> np.ndarray:
    """Scale-free nose profile of the fit: depth (z) of the midline at FEATURE_T, minus the
    nasion-subnasale chord, divided by the chord length. 11 numbers."""
    lm = topo.landmarks
    n, s = base[lm["nasion"]], base[lm["subnasale"]]
    ln = n[1] - s[1]
    mid = np.abs(base[:, 0] - base[lm["pronasale"], 0]) < 0.12 * ln
    v = base[mid]
    t = (n[1] - v[:, 1]) / ln
    chord = n[2] + (s[2] - n[2]) * t
    rel = (v[:, 2] - chord) / ln
    out = []
    for tc in FEATURE_T:
        m = np.abs(t - tc) < 0.06
        out.append(rel[m].max() if m.any() else 0.0)
    return np.asarray(out)


def depth_field(base: np.ndarray, topo, coefficients_m: np.ndarray) -> np.ndarray:
    """Per-vertex z offset (metres) for 5 basis coefficients; symmetric, nose-local, tapered."""
    from ai.flame_assets import fvd_like
    from ai.nose_masks import nose_gate
    from geometry.nose_regions import smooth_falloff

    lm = topo.landmarks
    yn, ys = base[lm["nasion"], 1], base[lm["subnasale"], 1]
    tv = (yn - base[:, 1]) / (yn - ys)
    gate = nose_gate(fvd_like(topo), base)
    cx = base[lm["pronasale"], 0]
    half = abs(base[lm["alare_left"], 0] - base[lm["alare_right"], 0]) / 2
    lateral = smooth_falloff(abs(base[:, 0] - cx), half * 0.2, half * 0.9)
    field = (_basis(tv) @ np.asarray(coefficients_m)) * gate * lateral
    return (field + field[topo.mirror]) / 2


def predict(base: np.ndarray, topo, model: dict) -> np.ndarray:
    x = (features(base, topo) - np.asarray(model["feature_mean"])) / np.asarray(model["feature_std"])
    c = np.asarray(model["intercept_mm"]) + x @ np.asarray(model["weights_mm"])
    return np.clip(c * model.get("strength", 1.0), -model["bound_mm"], model["bound_mm"]) / 1000.0


def apply(base: np.ndarray, topo, model: dict | None = None):
    """Return (vertices, info). Unchanged when no model file or the edit fails the mesh guard."""
    from geometry.deform import _WidthPath

    if model is None:
        if not MODEL_PATH.exists():
            return base.copy(), {"status": "off", "reason": "no_model_file"}
        model = json.loads(MODEL_PATH.read_text())
    strength = float(os.environ.get("RHINO_NOSE_PRIOR_STRENGTH", model.get("strength", 1.0)))
    if strength <= 0:
        return base.copy(), {"status": "off", "reason": "strength_0"}
    c = predict(base, topo, {**model, "strength": strength})
    field = depth_field(base, topo, c)
    for backoff in (1.0, 0.5, 0.25):
        cand = base.copy()
        cand[:, 2] += field * backoff
        try:
            ok = _WidthPath(base, cand, topo.faces, np.zeros(len(base))).safe(0)
        except ValueError:
            ok = False
        if ok:
            return cand, {"status": "applied", "coefficients_mm": (c * 1000 * backoff).round(3).tolist(),
                          "max_displacement_mm": round(float(abs(field).max() * backoff * 1000), 3),
                          "backoff": backoff, "model": model.get("name")}
    return base.copy(), {"status": "skipped", "reason": "mesh_guard"}
