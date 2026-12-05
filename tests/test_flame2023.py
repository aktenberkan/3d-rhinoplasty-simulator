"""Synthetic contract/optimization tests; real asset test explicitly opted in."""

# ruff: noqa: E402 -- optional torch must be checked before importing decoder modules
import io
import os
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ai.flame2023.asset_loader import NumericalUnpickler, load_asset, validate_schema
from ai.flame2023.cameras import project, yaw_matrix
from ai.flame2023.config import FitConfig
from ai.flame2023.fitting import fit, score_holdout
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.model import FlameModel, axis_angle_matrix
from ai.flame2023.parameters import SubjectParameters
from scripts.prepare_london_face_set import prepare


@pytest.fixture
def fixture_model():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(12, 3)).astype(np.float32)
    faces = np.arange(12).reshape(4, 3)
    a = dict(
        v_template=v,
        shapedirs=rng.normal(size=(12, 3, 5)).astype(np.float32) * 0.05,
        posedirs=np.zeros((12, 3, 9), np.float32),
        J_regressor=np.full((2, 12), 1 / 12),
        weights=np.tile([1.0, 0.0], (12, 1)),
        kintree_table=np.array([[0, 0], [0, 1]]),
        f=faces,
    )
    a = validate_schema(a)
    m = FlameModel(a, identity_components=3, basis_layout_source="synthetic_fixture")
    document = dict(
        model_sha256="synthetic",
        review_status="approved",
        reviewer="synthetic_fixture",
        protocol_version="fixture-v1",
        points=[
            dict(
                name=f"p{i}",
                face_index=i // 3,
                barycentric=np.eye(3)[i % 3].tolist(),
                detector_index=i,
                region="nose" if i >= 8 else "face",
            )
            for i in range(12)
        ],
    )
    mapping = SurfaceLandmarks(document, faces, "synthetic")
    return m, mapping, document


def test_loader_missing_hash_and_pickle(tmp_path):
    with pytest.raises(FileNotFoundError, match="model_asset_missing"):
        load_asset(tmp_path / "missing")
    p = tmp_path / "flame2023_Open.pkl"
    p.write_bytes(b"not pickle")
    with pytest.raises(ValueError, match="unverified_open_model"):
        load_asset(p)
    with pytest.raises(ValueError, match="unsupported pickle global"):
        NumericalUnpickler(io.BytesIO(pickle.dumps(os.system))).load()
    with pytest.raises(ValueError):
        validate_schema({})


def test_rest_pose_gradients_and_topology(fixture_model):
    m, _, _ = fixture_model
    p = SubjectParameters(m, 3)
    v = m(p.identity, p.expression, p.pose)
    assert v.shape == (3, 12, 3)
    assert torch.allclose(v[0], m.v_template, atol=1e-6)
    v.square().sum().backward()
    assert all(
        q.grad is not None and torch.isfinite(q.grad).all() for q in (p.identity, p.expression, p.pose)
    )
    old = m.faces.clone()
    with torch.no_grad():
        p.identity[0] = 1
        p.expression[1, 0] = 0.5
    updated = m(p.identity, p.expression, p.pose)
    assert not torch.allclose(updated[0], v[0])
    assert not torch.allclose(updated[1], updated[0])
    assert torch.equal(old, m.faces)


def test_rotation_and_camera_sign():
    zero = torch.zeros(2, 3, requires_grad=True)
    r = axis_angle_matrix(zero)
    assert torch.allclose(r, torch.eye(3).expand(2, 3, 3))
    r.sum().backward()
    assert torch.isfinite(zero.grad).all()
    forward = torch.tensor([0.0, 0.0, 1.0])
    assert (yaw_matrix(torch.tensor(45.0)) @ forward)[0] > 0
    assert (yaw_matrix(torch.tensor(-45.0)) @ forward)[0] < 0
    xy = project(torch.tensor([[[0.0, 1.0, 0.0]]]), torch.zeros(1), torch.zeros(1, 2))
    assert xy[0, 0, 1] < 0


def test_mapping_rejects_unreviewed_hash_and_barycentric(fixture_model):
    m, _, doc = fixture_model
    with pytest.raises(ValueError, match="hash"):
        SurfaceLandmarks(doc, m.faces.numpy(), "other")
    with pytest.raises(ValueError, match="review"):
        SurfaceLandmarks(dict(doc, review_status="draft"), m.faces.numpy(), "synthetic")
    import copy

    bad = copy.deepcopy(doc)
    bad["points"][0]["barycentric"] = [2, 0, 0]
    with pytest.raises(ValueError, match="barycentric"):
        SurfaceLandmarks(bad, m.faces.numpy(), "synthetic")


def test_shared_identity_fit_and_holdout_isolation(fixture_model):
    m, mapping, _ = fixture_model
    torch.set_num_threads(1)
    true = torch.tensor([0.7, -0.4, 0.2])
    expressions = torch.zeros(3, 2)
    poses = torch.zeros(3, 2, 3)
    poses[:, 0, 1] = torch.tensor([0.0, -0.5, 0.5])
    targets = project(mapping(m(true, expressions, poses)), torch.zeros(3), torch.zeros(3, 2)).detach()
    config = FitConfig(
        alignment_steps=10, shape_steps=70, nose_steps=15, shape_prior=1e-7, expression_prior=1e-5
    )
    params, report = fit(
        m, mapping, targets[:2], torch.ones(2, 12), torch.ones(2), yaw_degrees=[0, -28.64789], config=config
    )
    assert params.identity.shape == (3,) and params.expression.shape == (2, 2)
    assert max(report["face_nme"]) < 0.04
    snapshot = params.identity.detach().clone()

    def score(target):
        return score_holdout(
            m,
            mapping,
            params.identity,
            expression=expressions[2:],
            pose=poses[2:],
            log_scale=torch.zeros(1),
            translation=torch.zeros(1, 2),
            target=target,
            visible=torch.ones(1, 12),
            normalizer=torch.ones(1),
        )

    a = score(targets[2:])
    b = score(targets[2:] + 10)
    assert b["face_nme"][0] > a["face_nme"][0]
    assert torch.equal(params.identity, snapshot)
    p2, r2 = fit(
        m, mapping, targets[:2], torch.ones(2, 12), torch.ones(2), yaw_degrees=[0, -28.64789], config=config
    )
    assert torch.equal(p2.identity, params.identity)
    assert r2["loss_history"] == report["loss_history"]
    assert report["mm_to_world"] is None


def test_subject_split_no_leakage():
    rows = [
        dict(
            subject=f"london_{i * 2}",
            view=v,
            member=f"photos/london_{i * 2}/{v}.jpeg",
            image_sha256="fixture",
            quality={},
        )
        for i in range(102)
        for v in ("front", "right45", "left45", "right_profile", "left_profile")
    ]
    report = dict(
        expected_sha_matches=True,
        decode_errors=[],
        missing_views={},
        duplicate_pixels=[],
        files=rows,
        archive_sha256="fixture",
    )
    a = prepare(report)
    b = prepare(report)
    assert a == b
    groups = {}
    for row in a["files"]:
        groups.setdefault(row["subject_id"], set()).add((row["split"], row["fold"]))
    assert all(len(s) == 1 for s in groups.values())
    assert len(groups) == 102
    assert a["split_counts"] == dict(development=62, validation=20, locked_test=20)


@pytest.mark.skipif(
    not os.getenv("FLAME_MODEL_PATH"), reason="model_asset_missing: opt in with FLAME_MODEL_PATH"
)
def test_actual_open_model_forward_and_gradients():
    a, meta = load_asset()
    m = FlameModel(
        a, identity_components=meta["identity_components"], basis_layout_source=meta["basis_layout_source"]
    )
    p = SubjectParameters(m, 2)
    v = m(p.identity, p.expression, p.pose)
    assert v.shape == (2, 5023, 3)
    assert torch.allclose(v[0], m.v_template, atol=1e-6)
    v.square().sum().backward()
    assert all(torch.isfinite(q.grad).all() for q in (p.identity, p.expression, p.pose))
    assert meta["identity_components"] == 300 and meta["expression_components"] == 100
    assert not meta["uv_available"]


def test_no_visible_holdout_is_unmeasured_not_perfect(fixture_model):
    model, mapping, _ = fixture_model
    score = score_holdout(
        model,
        mapping,
        torch.zeros(3),
        expression=torch.zeros(1, 2),
        pose=torch.zeros(1, 2, 3),
        log_scale=torch.zeros(1),
        translation=torch.zeros(1, 2),
        target=torch.zeros(1, 12, 2),
        visible=torch.zeros(1, 12),
        normalizer=torch.ones(1),
    )
    assert score["nose_nme"] == [None] and score["face_nme"] == [None]


def test_fit_configuration_is_explicit_and_finite(monkeypatch):
    for value in (float("nan"), float("inf"), -1):
        with pytest.raises(ValueError):
            FitConfig(shape_prior=value)
    with pytest.raises(ValueError):
        FitConfig(shape_steps=True)
    monkeypatch.setenv("FLAME_FIT_CONFIG", '{"nose_weight": 6, "shape_steps": 12}')
    assert FitConfig.from_env().shape_steps == 12 and FitConfig.from_env().nose_weight == 6


def test_nose_stage_preserves_whole_face_budget(fixture_model):
    model, mapping, _ = fixture_model
    identity = torch.tensor([0.7, -0.4, 0.2])
    pose = torch.zeros(2, 2, 3)
    target = project(
        mapping(model(identity, torch.zeros(2, 2), pose)), torch.zeros(2), torch.zeros(2, 2)
    ).detach()
    _, report = fit(
        model,
        mapping,
        target,
        torch.ones(2, 12),
        torch.ones(2),
        config=FitConfig(alignment_steps=5, shape_steps=30, nose_steps=20, nose_weight=50, face_nme_budget=0),
    )
    assert np.mean(report["face_nme"]) <= report["nose_stage_face_nme_before"] + 1e-7
