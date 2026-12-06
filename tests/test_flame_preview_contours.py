import pytest
import torch

from ai.flame2023.preview_contours import PROFILE_ANCHORS, polyline_contour_loss, validate_annotation


def test_contour_gradient_and_optimization():
    points = torch.tensor([[0.2, 0.3], [0.6, 0.4]], dtype=torch.float64, requires_grad=True)
    line = torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: polyline_contour_loss(x, line, 1.0), (points,))
    before = polyline_contour_loss(points, line, 1.0).item()
    optimizer = torch.optim.Adam([points], lr=0.03)
    for _ in range(40):
        optimizer.zero_grad()
        loss = polyline_contour_loss(points, line, 1.0)
        loss.backward()
        optimizer.step()
    assert polyline_contour_loss(points, line, 1.0).item() < before * 0.1
    assert line.grad is None


def test_annotation_binds_source_hash_transform_and_bounds():
    doc = dict(
        image_sha256="a" * 64,
        working_size=[100, 200],
        coordinate_frame="exif_transposed_working_pixels",
        points={name: [20, 30 + i * 10] for i, name in enumerate(PROFILE_ANCHORS)},
    )
    validate_annotation(doc, image_sha256="a" * 64, working_size=[100, 200])
    with pytest.raises(ValueError, match="source_mismatch"):
        validate_annotation(doc, image_sha256="b" * 64, working_size=[100, 200])
    doc["points"]["tip"] = [100, 30]
    with pytest.raises(ValueError, match="outside_image"):
        validate_annotation(doc, image_sha256="a" * 64, working_size=[100, 200])


def test_reject_degenerate_contour():
    with pytest.raises(ValueError, match="duplicate"):
        polyline_contour_loss(torch.zeros(2, 2), torch.zeros(2, 2), 1.0)


@pytest.mark.parametrize("delta", [float("nan"), float("inf"), 0.0, -1.0])
def test_reject_invalid_robust_contour_scale(delta):
    with pytest.raises(ValueError, match="positive_contour_normalizer"):
        polyline_contour_loss(torch.zeros(2, 2), torch.tensor([[0.0, 0.0], [1.0, 0.0]]), 1.0, delta=delta)


def test_reject_duplicate_named_annotations():
    doc = dict(
        image_sha256="a" * 64,
        working_size=[100, 200],
        coordinate_frame="exif_transposed_working_pixels",
        points={name: [20, 30] for name in PROFILE_ANCHORS},
    )
    with pytest.raises(ValueError, match="duplicate_annotation_points"):
        validate_annotation(doc, image_sha256="a" * 64, working_size=[100, 200])
