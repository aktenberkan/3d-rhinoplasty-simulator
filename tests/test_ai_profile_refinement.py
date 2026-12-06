"""Profile correction: missing evidence, geometry invariants, synthetic recovery."""
import numpy as np
import pytest

from ai.profile_refinement import landmark_indices, refine_profile, score_fixed


@pytest.fixture(scope='module')
def topo():
    from ai.flame_assets import topology
    try:
        return topology()
    except FileNotFoundError:
        pytest.skip('local FLAME assets unavailable')


def test_disabled_refinement_is_exact_identity():
    base = np.arange(12, dtype=float).reshape(4, 3)
    edited, info = refine_profile(base, None, None, 1, strength=0)
    assert np.array_equal(edited, base) and edited is not base
    assert info['reason'] == 'disabled'
    with pytest.raises(ValueError, match='strength'):
        refine_profile(base, None, None, 1, strength=1.1)


def test_missing_profile_never_moves_vertices(topo):
    base = topo.template.copy()
    edited, report = refine_profile(base, topo, np.full(900, np.nan), 4000)
    assert np.array_equal(edited, base)
    assert report['status'] == 'skipped'


def test_synthetic_profile_recovers_depth_without_changing_width(topo):
    from ai.flame_assets import fvd_like
    from ai.nose_masks import nose_gate
    from ai.profile_fit import dense_points, model_profile, rot
    from geometry.deform import _WidthPath

    base = topo.template.copy()
    base[:, 1] -= base[:, 1].mean()
    original = base.copy()
    target = base.copy()
    gate = nose_gate(fvd_like(topo), base)
    target[:, 2] += 0.0015 * gate
    vs = target * [1, -1, -1]
    yc, fy, _, _ = model_profile(vs, rot(0, 0), landmark_indices(topo), nbins=400,
                                pts=dense_points(vs, topo.faces, 6))
    s, ty, tx = 4000, 400, 200
    edge = np.full(1000, np.nan)
    yi = np.rint(s * yc + ty).astype(int)
    valid = (yi >= 0) & (yi < len(edge))
    edge[yi[valid]] = s * fy[valid] + tx
    rows = np.flatnonzero(np.isfinite(edge))
    edge[rows.min():rows.max() + 1] = np.interp(np.arange(rows.min(), rows.max() + 1), rows, edge[rows])
    edited, report = refine_profile(base, topo, edge, s)
    assert report['status'] == 'applied'
    assert report['after']['nose'] < report['before']['nose']
    assert np.array_equal(base, original)
    assert np.array_equal(edited[:, :2], base[:, :2])
    assert np.max(np.linalg.norm(edited - base, axis=1)) <= 0.0015 + 1e-12
    unchanged = (gate == 0) & (gate[topo.mirror] == 0)
    assert np.array_equal(edited[unchanged], base[unchanged])
    assert _WidthPath(base, edited, topo.faces, np.zeros(len(base))).safe(0)
    # The evaluator does not re-fit camera placement or face-height after the edit.
    score = score_fixed(edited, topo, edge, report['placement'])
    assert score['nose'] == report['after']['nose']


def test_no_profile_does_not_require_segmentation(monkeypatch):
    from types import SimpleNamespace

    import ai.flame_reconstruct as pipeline
    base = np.ones((10, 3))
    def unexpected():
        raise AssertionError('segmenter should not load without a profile')
    monkeypatch.setattr(pipeline, '_get_segmenter', unexpected)
    result, info = pipeline._refine_supplied_profile(SimpleNamespace(canonical=base), None, {}, None, {})
    assert result is base and info['status'] == 'off'


def test_unavailable_segmenter_preserves_baseline(monkeypatch):
    from types import SimpleNamespace

    import ai.flame_reconstruct as pipeline
    base = np.ones((10, 3))
    monkeypatch.setattr(pipeline, '_get_segmenter', lambda: None)
    result, info = pipeline._refine_supplied_profile(SimpleNamespace(canonical=base), None,
                                                     {'left_profile': 'unused.jpg'}, None, {})
    assert result is base and info['reason'] == 'segmenter_unavailable'
