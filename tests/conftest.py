import io

import numpy as np
import pytest
from PIL import Image

from geometry.deform import LIMITS
from geometry.nose_regions import RegionMasks, mesh_identity


@pytest.fixture
def geometry_case():
    # Two mirrored nose strips, plus an external triangle. Synthetic, never a face reconstruction.
    vertices = np.array(
        [
            [-1.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [-1.0, 1.0, 2.0],
            [1.0, 1.0, 2.0],
            [-1.0, 2.0, 1.0],
            [1.0, 2.0, 1.0],
            [-2.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [-3.0, -2.0, 0.0],
            [3.0, -2.0, 0.0],
            [0.0, -3.0, 0.0],
        ]
    )
    faces = np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4], [8, 9, 10]])
    weights = dict(
        dorsal_hump=np.array([0.0, 0, 0.5, 0.5, 1, 1, 0, 0, 0, 0, 0]),
        tip=np.array([1.0, 1, 0.5, 0.5, 0, 0, 0, 0, 0, 0, 0]),
        alar_left=np.array([0.0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]),
        alar_right=np.array([0.0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0]),
        bridge=np.array([0.0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]),
    )
    vh, th = mesh_identity(vertices, faces)
    masks = RegionMasks(
        vertices,
        faces,
        weights,
        pivot=[0, 0, 0],
        centerline_x=0,
        vertex_order_hash=vh,
        topology_id=th,
        width_pairs=[[1, 0], [3, 2], [5, 4], [7, 6]],
    )
    return vertices, faces, masks, {name: 0.0 for name in LIMITS}


def image_bytes(size=(128, 128), format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", size, (60, 100, 120)).save(stream, format=format)
    return stream.getvalue()


@pytest.fixture
def photos():
    return {
        field: ("untrusted-name.png", image_bytes(), "image/png")
        for field in ("front", "right_45", "left_45")
    }
