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


def test_mesh_integrity_reports_connectivity_normals_and_winding():
    from ai.flame2023.validation import mesh_integrity

    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [4, 5, 6]])
    report = mesh_integrity(vertices, faces, reference=vertices)
    assert report["index_connected_components"] == 2
    assert report["invalid_vertex_normals"] == 0 and report["collapsed_faces"] == 0
    assert report["boundary_edges"] == 7 and report["nonmanifold_edges"] == 0
    assert report["inconsistent_internal_edge_winding"] == 0
    reversed_face = faces.copy()
    reversed_face[1] = reversed_face[1, ::-1]
    report = mesh_integrity(vertices, reversed_face, reference=vertices)
    assert report["inconsistent_internal_edge_winding"] == 1
    # Reference inversion compares geometry under the same ordered faces.
    changed = vertices.copy()
    changed[3, 1] = -1
    report = mesh_integrity(changed, faces, reference=vertices)
    assert report["inverted_relative_to_reference"] == 1


def test_manifest_archive_hash_is_rechecked(tmp_path):
    from scripts.inspect_london_face_set import verify_manifest_archive

    archive = tmp_path / "changed.zip"
    archive.write_bytes(b"changed after inventory")
    with pytest.raises(ValueError, match="archive_hash_mismatch"):
        verify_manifest_archive(dict(archive_path=str(archive), archive_sha256="incorrect"))


def test_provenance_hash_tracks_actual_source_without_git(tmp_path):
    from ai.flame2023.provenance import code_provenance

    source = tmp_path / "ai" / "flame2023"
    source.mkdir(parents=True)
    module = source / "test.py"
    module.write_text("version = 1\n")
    first = code_provenance(tmp_path)
    module.write_text("version = 2\n")
    second = code_provenance(tmp_path)
    assert first["source_sha256"] != second["source_sha256"]
    assert first["source_file_count"] == second["source_file_count"] == 1
    assert first["commit"] is None and first["git_status"] == "unavailable"


def test_alignment_only_cannot_be_advertised_as_identity_fitting(fixture_model):
    model, mapping, _ = fixture_model
    with pytest.raises(ValueError, match="identity_optimization_budget_required"):
        fit(
            model,
            mapping,
            torch.zeros(1, 12, 2),
            torch.ones(1, 12),
            torch.ones(1),
            config=FitConfig(alignment_steps=10, shape_steps=0, nose_steps=0),
            nose_aware=False,
        )


def test_unverified_surface_row_cannot_inherit_document_approval(fixture_model):
    model, _, document = fixture_model
    document["points"][0]["review_status"] = "unverified"
    mapping = SurfaceLandmarks(document, model.faces.numpy(), "synthetic", allow_unverified=True)
    assert mapping.experimental_unverified
    with pytest.raises(ValueError, match="per_point_landmark_review_required"):
        SurfaceLandmarks(document, model.faces.numpy(), "synthetic")


def test_manual_five_view_observations_feed_one_shared_identity(fixture_model):
    from ai.flame2023.observations import NOMINAL_YAW, manual_observation

    model, mapping, _ = fixture_model
    views = list(NOMINAL_YAW)
    identity = torch.tensor([0.7, -0.4, 0.2])
    pose = torch.zeros(5, 2, 3)
    pose[:, 0, 1] = torch.tensor(list(NOMINAL_YAW.values())) * torch.pi / 180
    target = project(
        mapping(model(identity, torch.zeros(5, 2), pose)), torch.full((5,), -2.5), torch.full((5, 2), 0.5)
    ).detach()
    document = dict(
        subject_id="synthetic",
        protocol_version="london-nose-face-2d-v2",
        review_status="unverified",
        reviewer=None,
        views={},
    )
    rows = []
    for index, role in enumerate(views):
        row = dict(subject_id="synthetic", view=role, image_sha256="a" * 64)
        rows.append(row)
        document["views"][role] = dict(
            image_sha256="a" * 64,
            width=1000,
            height=1000,
            review_status="unverified",
            face_count=None,
            points={
                name: dict(
                    xy=(target[index, i].numpy() * 1000).tolist(), visible=True, review_status="unverified"
                )
                for i, name in enumerate(mapping.names)
            },
        )
    observed = [
        manual_observation(document, row, mapping, (1000, 1000, 3), allow_unverified=True) for row in rows
    ]
    parameters, report = fit(
        model,
        mapping,
        torch.tensor(np.array([o["target"] for o in observed]), dtype=torch.float32),
        torch.tensor(np.array([o["visible"] for o in observed]), dtype=torch.float32),
        torch.ones(5),
        yaw_degrees=list(NOMINAL_YAW.values()),
        config=FitConfig(alignment_steps=5, shape_steps=30, nose_steps=0),
        nose_aware=False,
    )
    assert parameters.identity.shape == (3,) and parameters.expression.shape == (5, 2)
    assert parameters.pose.shape == (5, 2, 3) and parameters.translation.shape == (5, 2)
    assert max(report["face_nme"]) < 0.02


def test_camera_scale_is_invariant_to_image_translation():
    from ai.flame2023.cameras import initialize_weak_camera

    source = torch.tensor([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=torch.float64)
    target = source * 2.3 + torch.tensor([0.4, -0.2], dtype=torch.float64)
    weights = torch.ones(4, dtype=torch.float64)
    scale, offset = initialize_weak_camera(source, target, weights)
    shifted_scale, shifted_offset = initialize_weak_camera(
        source, target + torch.tensor([13.0, -7.0]), weights
    )
    assert torch.allclose(scale.exp(), torch.tensor(2.3, dtype=torch.float64))
    assert torch.allclose(scale, shifted_scale, atol=1e-12)
    assert torch.allclose(shifted_offset - offset, torch.tensor([13.0, -7.0], dtype=torch.float64))
    # A hidden outlier cannot change camera initialization.
    bad = target.clone()
    bad[-1] = 10000
    weights[-1] = 0
    outlier_scale, _ = initialize_weak_camera(source, bad, weights)
    assert torch.allclose(outlier_scale, scale, atol=1e-12)
    with pytest.raises(ValueError, match="degenerate_camera_anchors"):
        initialize_weak_camera(torch.zeros_like(source), target, torch.ones_like(weights))


def test_single_landmark_is_not_a_whole_face_or_nose_metric(fixture_model):
    model, mapping, _ = fixture_model
    visible = torch.zeros(1, 12)
    visible[0, 0] = 1
    visible[0, 8] = 1
    result = score_holdout(
        model,
        mapping,
        torch.zeros(3),
        expression=torch.zeros(1, 2),
        pose=torch.zeros(1, 2, 3),
        log_scale=torch.zeros(1),
        translation=torch.zeros(1, 2),
        target=torch.zeros(1, 12, 2),
        visible=visible,
        normalizer=torch.ones(1),
    )
    assert result["face_nme"] == [None] and result["nose_nme"] == [None]
    assert result["face_visible_counts"] == [1] and result["minimum_visible_points_per_metric"] == 3


def test_neutral_identity_fast_path_matches_full_decoder(fixture_model):
    model, _, _ = fixture_model
    identity = torch.tensor([0.5, -0.3, 0.1], requires_grad=True)
    actual = model.neutral_identity(identity)
    reference = model(identity, torch.zeros(1, 2), torch.zeros(1, 2, 3))[0]
    assert torch.allclose(actual, reference, atol=1e-6)
    actual.square().sum().backward()
    assert torch.isfinite(identity.grad).all()


def test_invalid_identity_proposal_backtracks_without_template_fallback(fixture_model):
    from ai.flame2023.geometry_constraints import IdentityOrientationConstraint

    model, _, _ = fixture_model
    with torch.no_grad():
        model.shapedirs.zero_()
        model.shapedirs[2, :, 0] = 2 * (model.v_template[0] - model.v_template[2])
    guard = IdentityOrientationConstraint(model, 0.05)
    previous = torch.zeros(3)
    proposed = torch.tensor([1.0, 0, 0])
    assert guard.ratios(proposed).min() < 0
    constrained, fraction = guard.constrain(previous, proposed, 12)
    assert 0 < fraction < 1 and torch.count_nonzero(constrained) > 0
    assert guard.ratios(constrained).min() >= 0.05
    assert torch.allclose(constrained, proposed * fraction)
    constrained.requires_grad_()
    guard.barrier(constrained).backward()
    assert torch.isfinite(constrained.grad).all()


def test_holdout_alignment_freezes_identity_and_observations(fixture_model):
    from ai.flame2023.preview_evaluation import align_holdout

    model, mapping, _ = fixture_model
    identity = torch.tensor([0.2, -0.1, 0.3], requires_grad=True)
    with torch.no_grad():
        vertices = model(identity, torch.zeros(1, 2), torch.zeros(1, 2, 3))
        target = project(mapping(vertices), torch.zeros(1), torch.tensor([[0.4, 0.5]]))
    saved = identity.detach().clone()
    target.requires_grad_(True)
    before_target = target.detach().clone()
    fitted = align_holdout(model, mapping, identity, target, torch.ones(1, 12), torch.ones(1), 0., steps=5)
    assert torch.equal(fitted.identity, saved)
    assert torch.equal(identity.detach(), saved)
    assert identity.grad is None
    assert target.grad is None
    assert torch.equal(target.detach(), before_target)
    assert not fitted.identity.requires_grad
    assert not fitted.expression.requires_grad
    assert torch.count_nonzero(fitted.expression) == 0
    assert torch.count_nonzero(fitted.pose[:, 1:]) == 0
