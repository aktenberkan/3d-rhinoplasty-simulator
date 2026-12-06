"""Synthetic gaze registration, immutability and independent review gate."""

# ruff: noqa: E402
import os

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from ai.flame2023.asset_loader import load_asset
from ai.flame2023.cameras import project
from ai.flame2023.gaze import gaze_rows, refine_gaze
from ai.flame2023.landmarks import SurfaceLandmarks
from ai.flame2023.model import FlameModel
from ai.flame2023.parameters import SubjectParameters


@pytest.fixture
def gaze_fixture():
    v = np.array(
        [
            [-1, 0, 1],
            [-0.9, 0.1, 1],
            [-1.1, 0.1, 1],
            [1, 0, 1],
            [1.1, 0.1, 1],
            [0.9, 0.1, 1],
            [-1, 0, 0],
            [1, 0, 0],
        ],
        np.float32,
    )
    f = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.uint32)
    jr = np.zeros((3, 8))
    jr[0, [6, 7]] = 0.5
    jr[1, 6] = 1
    jr[2, 7] = 1
    weights = np.zeros((8, 3))
    weights[[0, 1, 2, 6], 1] = 1
    weights[[3, 4, 5, 7], 2] = 1
    a = dict(
        v_template=v,
        shapedirs=np.zeros((8, 3, 2)),
        posedirs=np.zeros((8, 3, 18)),
        J_regressor=jr,
        weights=weights,
        f=f,
        parents=np.array([-1, 0, 0]),
    )
    model = FlameModel(a, identity_components=1, basis_layout_source="synthetic")
    rows = [
        dict(
            name="gaze" + str(i),
            face_index=i,
            barycentric=[1, 0, 0],
            detector_index=i,
            region="gaze",
            joint_index=i + 1,
        )
        for i in range(2)
    ]
    rows += [
        dict(
            name="skin" + str(i),
            face_index=i // 2,
            barycentric=[0, 1, 0],
            detector_index=i + 2,
            region="face",
        )
        for i in range(4)
    ]
    doc = dict(
        model_sha256="synthetic",
        review_status="unverified",
        protocol_version="synthetic",
        points=rows,
        gaze_review_status="unverified",
        gaze_reviewer=None,
    )
    mapping = SurfaceLandmarks(doc, f, "synthetic", allow_unverified=True)
    p = SubjectParameters(model, 2)
    with torch.no_grad():
        p.pose[:, [1, 2], 2] = 0.03
    truth = p.pose.detach().clone()
    truth[:, 1, :2] = torch.tensor([[0.15, 0.25], [-0.2, -0.3]])
    truth[:, 2, :2] = torch.tensor([[-0.15, -0.3], [0.1, 0.2]])
    with torch.no_grad():
        target = project(mapping(model(p.identity, p.expression, truth))[:, :2], p.log_scale, p.translation)
    return model, mapping, p, target


def test_gaze_fit_improves_iris_without_changing_other_parameters(gaze_fixture):
    model, mapping, p, target = gaze_fixture
    before = {k: v.detach().clone() for k, v in p.state_dict().items()}
    visibility = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    target.requires_grad_(True)
    pose, report = refine_gaze(
        model, mapping, p, target, visibility, torch.ones(2) * 2, allow_unverified=True
    )
    assert report["final_data_loss"] < report["initial_data_loss"] * 0.01
    assert report["production_allowed"] is False and report["review_status"] == "unverified"
    assert target.grad is None
    for k, value in p.state_dict().items():
        torch.testing.assert_close(value, before[k], rtol=0, atol=0)
    torch.testing.assert_close(pose[:, 0], p.pose[:, 0], rtol=0, atol=0)
    torch.testing.assert_close(pose[:, :, 2], p.pose[:, :, 2], rtol=0, atol=0)
    torch.testing.assert_close(pose[1, 2], p.pose[1, 2], rtol=0, atol=0)
    assert pose[:, [1, 2]].norm(dim=-1).max() <= np.deg2rad(55) + 1e-6


def test_gaze_requires_separate_approval_and_rigid_component(gaze_fixture):
    model, mapping, _, _ = gaze_fixture
    with pytest.raises(ValueError, match="review_required"):
        gaze_rows(model, mapping)
    mapping.document["points"][0]["joint_index"] = 2
    with pytest.raises(ValueError, match="rigid joint component"):
        gaze_rows(model, mapping, allow_unverified=True)


@pytest.mark.parametrize(
    "option,value",
    [("steps", 0), ("steps", True), ("learning_rate", float("nan")), ("max_angle_deg", 90), ("prior", -1)],
)
def test_invalid_gaze_configuration_rejected(gaze_fixture, option, value):
    model, mapping, p, target = gaze_fixture
    with pytest.raises(ValueError):
        refine_gaze(
            model,
            mapping,
            p,
            target,
            torch.ones(2, 2),
            torch.ones(2),
            allow_unverified=True,
            **{option: value},
        )


def test_empty_visibility_is_not_a_successful_registration(gaze_fixture):
    model, mapping, p, target = gaze_fixture
    with pytest.raises(ValueError, match="visibility"):
        refine_gaze(model, mapping, p, target, torch.zeros(2, 2), torch.ones(2), allow_unverified=True)


def test_general_surface_approval_does_not_grant_gaze_approval(gaze_fixture):
    model, mapping, _, _ = gaze_fixture
    document = dict(mapping.document, review_status="approved", reviewer="synthetic_fixture")
    reviewed = SurfaceLandmarks(document, model.faces.numpy(), "synthetic")
    with pytest.raises(ValueError, match="gaze_correspondence_review_required"):
        gaze_rows(model, reviewed)
    document.update(gaze_review_status="approved", gaze_reviewer="synthetic_fixture")
    reviewed = SurfaceLandmarks(document, model.faces.numpy(), "synthetic")
    assert gaze_rows(model, reviewed) == ([0, 1], [1, 2])


def test_gaze_targets_cannot_enter_shared_identity_or_face_holdout_objectives(gaze_fixture):
    from ai.flame2023.fitting import fit, score_holdout

    model, mapping, p, _ = gaze_fixture
    target = torch.zeros(2, 6, 2)
    with pytest.raises(ValueError, match="separate_pose_only_stage"):
        fit(model, mapping, target, torch.ones(2, 6), torch.ones(2))
    with pytest.raises(ValueError, match="separate_pose_only_stage"):
        score_holdout(
            model,
            mapping,
            p.identity,
            expression=p.expression,
            pose=p.pose,
            log_scale=p.log_scale,
            translation=p.translation,
            target=target,
            visible=torch.ones(2, 6),
            normalizer=torch.ones(2),
        )


@pytest.mark.skipif(
    not os.getenv("FLAME_MODEL_PATH"), reason="model_asset_missing: opt in with FLAME_MODEL_PATH"
)
def test_actual_open_model_eyeball_components_and_pose_only_gaze_refinement():
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    arrays, meta = load_asset()
    v, f = arrays["v_template"], arrays["f"]
    model = FlameModel(
        arrays, identity_components=meta["identity_components"], basis_layout_source=meta["basis_layout_source"]
    )
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    n_comp, labels = connected_components(
        coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(v), len(v))), directed=False
    )
    assert n_comp == 3
    body = int(np.bincount(labels).argmax())
    eyeballs = [c for c in range(n_comp) if c != body]
    assert len(eyeballs) == 2

    gaze_points = []
    joints = []
    for idx, comp in enumerate(eyeballs):
        ids = np.flatnonzero(labels == comp)
        joint = int(arrays["weights"][ids].mean(0).argmax())
        assert np.all(arrays["weights"][ids, joint] > 0.999)
        joints.append(joint)
        center = arrays["J_regressor"][joint] @ v
        hits = []
        for face in np.flatnonzero(np.all(labels[f] == comp, axis=1)):
            tri = v[f[face]]
            matrix = np.vstack((tri[:, :2].T, np.ones(3)))
            if abs(np.linalg.det(matrix)) < 1e-14:
                continue
            bary = np.linalg.solve(matrix, np.r_[center[:2], 1])
            if np.min(bary) >= -1e-9:
                bary = np.maximum(bary, 0)
                bary /= bary.sum()
                point = bary @ tri
                if point[2] > center[2]:
                    hits.append((point[2], int(face), bary))
        assert hits
        _, face, bary = max(hits, key=lambda r: r[0])
        assert all(labels[int(vi)] != body for vi in f[face])
        gaze_points.append(
            dict(
                name=f"iris_{idx}",
                face_index=face,
                barycentric=bary.tolist(),
                detector_index=468 + idx * 5,
                region="gaze",
                joint_index=joint,
            )
        )
    assert len(set(joints)) == 2
    skin_ids = np.flatnonzero(labels == body)[:4]
    skin_points = []
    for idx, vi in enumerate(skin_ids):
        face, corner = np.argwhere(f == vi)[0]
        skin_points.append(
            dict(
                name=f"skin_{idx}",
                face_index=int(face),
                barycentric=np.eye(3)[corner].tolist(),
                detector_index=idx,
                region="face",
            )
        )
    doc = dict(
        model_sha256=meta["weights_sha256"],
        review_status="unverified",
        protocol_version="real-open-gaze-test",
        points=gaze_points + skin_points,
        gaze_review_status="unverified",
        gaze_reviewer=None,
    )
    mapping = SurfaceLandmarks(doc, f, meta["weights_sha256"], allow_unverified=True)
    p = SubjectParameters(model, 2)
    with torch.no_grad():
        p.pose[:, joints, 2] = 0.02
    truth = p.pose.detach().clone()
    truth[:, joints[0], :2] = torch.tensor([[0.12, -0.18], [-0.15, 0.2]])
    truth[:, joints[1], :2] = torch.tensor([[-0.14, 0.16], [0.18, -0.1]])
    with torch.no_grad():
        target = project(mapping(model(p.identity, p.expression, truth))[:, :2], p.log_scale, p.translation)
    before = {k: v.detach().clone() for k, v in p.state_dict().items()}
    visibility = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    pose, report = refine_gaze(model, mapping, p, target, visibility, torch.ones(2) * 0.2, allow_unverified=True)
    assert report["final_data_loss"] < report["initial_data_loss"] * 0.01
    assert report["production_allowed"] is False and report["review_status"] == "unverified"
    for k, value in p.state_dict().items():
        torch.testing.assert_close(value, before[k], rtol=0, atol=0)
    other = [j for j in range(len(model.parents)) if j not in joints]
    torch.testing.assert_close(pose[:, other], p.pose[:, other], rtol=0, atol=0)
    torch.testing.assert_close(pose[:, :, 2], p.pose[:, :, 2], rtol=0, atol=0)
    torch.testing.assert_close(pose[1, joints[1]], p.pose[1, joints[1]], rtol=0, atol=0)
