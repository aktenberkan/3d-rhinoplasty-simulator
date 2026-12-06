import numpy as np

from ai.scalp_texture import composite_scalp, extend_observed_hair


def test_hair_fill_uses_observed_colour_only_inside_scalp():
    image = np.full((12, 12, 3), 200, np.uint8)
    image[2, 3] = [18, 24, 30]
    observed = np.zeros((12, 12), bool)
    observed[2, 3] = True
    scalp = np.zeros((12, 12), bool)
    scalp[:6, :6] = True
    result = extend_observed_hair(image, observed, scalp)
    assert (result[scalp] == [18, 24, 30]).all()
    assert np.array_equal(result[~scalp], image[~scalp])
    assert image[0, 0, 0] == 200


def test_no_hair_does_not_paint_a_wig():
    image = np.ones((8, 8, 3), np.uint8)
    gen = np.zeros((8, 8), bool)
    out, mask, info = composite_scalp(None, None, [], {}, [], image, gen, None)
    assert out is image and mask is gen
    assert info['status'] == 'no_detected_hair'


def test_no_observed_hair_retains_fallback():
    image = np.full((8, 8, 3), 40, np.uint8)
    result = extend_observed_hair(image, np.zeros((8, 8), bool), np.ones((8, 8), bool))
    assert np.array_equal(result, image)
