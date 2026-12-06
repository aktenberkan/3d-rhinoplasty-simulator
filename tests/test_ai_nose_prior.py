"""ai/nose_prior.py: learned three-view nose-depth prior (no model file needed for these checks)."""
import numpy as np
import pytest

assets = pytest.importorskip("ai.flame_assets")
if not (assets.TEMPLATE_OBJ.exists() and assets.MASKS_PKL.exists()):
    pytest.skip("FLAME assets not present", allow_module_level=True)

from ai import nose_prior  # noqa: E402


@pytest.fixture(scope="module")
def topo():
    return assets.topology()


def _model(intercept_mm, weights=None):
    return {"name": "test", "feature_mean": [0.0] * 11, "feature_std": [1.0] * 11, "intercept_mm": intercept_mm,
            "weights_mm": weights or [[0.0] * 5] * 11, "strength": 1.0, "bound_mm": 4.0}


def test_features_are_scale_free(topo):
    v = topo.template
    assert np.allclose(nose_prior.features(v, topo), nose_prior.features(v * 1.3 + [0.01, 0.02, 0.03], topo), atol=1e-9)


def test_field_is_symmetric_nose_local_and_depth_only(topo):
    v = topo.template
    out, info = nose_prior.apply(v, topo, _model([0.0, 1.0, 1.5, 1.0, 0.0]))
    assert info["status"] == "applied"
    d = out - v
    assert np.allclose(d[:, :2], 0)
    assert np.allclose(d[:, 2], d[topo.mirror, 2], atol=1e-12)
    assert 1.0 < info["max_displacement_mm"] <= 4.0
    far = np.linalg.norm(v - v[topo.landmarks["pronasale"]], axis=1) > 0.05
    assert np.abs(d[far, 2]).max() < 1e-6


def test_zero_strength_and_missing_model_leave_mesh(topo, monkeypatch, tmp_path):
    v = topo.template
    monkeypatch.setenv("RHINO_NOSE_PRIOR_STRENGTH", "0")
    out, info = nose_prior.apply(v, topo, _model([1.0] * 5))
    assert info["status"] == "off" and np.array_equal(out, v)
    monkeypatch.delenv("RHINO_NOSE_PRIOR_STRENGTH")
    monkeypatch.setattr(nose_prior, "MODEL_PATH", tmp_path / "none.json")
    out, info = nose_prior.apply(v, topo)
    assert info["reason"] == "no_model_file" and np.array_equal(out, v)


def test_prediction_is_bounded(topo):
    c = nose_prior.predict(topo.template, topo, _model([50.0, -50.0, 0.0, 0.0, 0.0]))
    assert np.allclose(c * 1000, [4.0, -4.0, 0.0, 0.0, 0.0])
