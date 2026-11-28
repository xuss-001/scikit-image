import numpy as np
import pytest
from scipy import ndimage as ndi

from skimage.fusion import focus_stack


def _make_focus_stack(shape=(96, 128), channels=None):
    rng = np.random.default_rng(42)
    h, w = shape
    y, x = np.mgrid[:h, :w]

    scene = ndi.gaussian_filter(rng.normal(size=shape), sigma=1.5)
    scene += 0.6 * (np.sin(x / 3.0) + np.cos(y / 4.0))
    scene += 0.5 * (((x // 4) + (y // 5)) % 2)
    scene = (scene - scene.min()) / (scene.max() - scene.min())

    sharp = scene.copy()
    left_focused = scene.copy()
    right_focused = scene.copy()
    left_focused[:, w // 2 :] = ndi.gaussian_filter(
        scene[:, w // 2 :], sigma=4
    )
    right_focused[:, : w // 2] = ndi.gaussian_filter(
        scene[:, : w // 2], sigma=4
    )

    if channels is not None:
        colors = np.linspace(0.55, 1.0, channels)
        left_focused = left_focused[..., np.newaxis] * colors
        right_focused = right_focused[..., np.newaxis] * colors

    return np.stack([left_focused, right_focused]), left_focused, right_focused


def _assert_region_preserved(fused, expected, rows, cols):
    np.testing.assert_allclose(
        fused[rows, cols], expected[rows, cols], rtol=0, atol=1e-12
    )


def test_grayscale_focus_stack_preserves_sharp_regions():
    images, left_focused, right_focused = _make_focus_stack()

    fused, source = focus_stack(images)

    assert fused.shape == images.shape[1:]
    assert source.shape == images.shape[1:]
    assert np.isfinite(fused).all()

    rows = slice(20, 80)
    _assert_region_preserved(fused, left_focused, rows, slice(12, 54))
    _assert_region_preserved(fused, right_focused, rows, slice(74, 116))
    assert np.mean(source[rows, 16:52] == 0) > 0.95
    assert np.mean(source[rows, 76:112] == 1) > 0.95


def test_rgb_focus_stack_preserves_sharp_regions():
    images, left_focused, right_focused = _make_focus_stack(channels=3)

    fused, source = focus_stack(images)

    assert fused.shape == images.shape[1:]
    assert source.shape == images.shape[1:3]
    assert np.isfinite(fused).all()

    rows = slice(20, 80)
    _assert_region_preserved(fused, left_focused, rows, slice(12, 54))
    _assert_region_preserved(fused, right_focused, rows, slice(74, 116))


@pytest.mark.parametrize("shape", [(1, 32, 32), (1, 32, 32, 3)])
def test_flat_image_is_stable(shape):
    image = np.full(shape, 0.25)
    original = image.copy()

    fused, source = focus_stack(image)

    assert np.isfinite(fused).all()
    np.testing.assert_array_equal(fused, image[0])
    np.testing.assert_array_equal(source, 0)
    np.testing.assert_array_equal(image, original)


def test_flat_region_does_not_create_invalid_values():
    images, _, _ = _make_focus_stack()
    images[:, 40:60, 40:60] = 0.5
    original = images.copy()

    fused, source = focus_stack(images)

    assert np.isfinite(fused).all()
    np.testing.assert_allclose(fused[40:60, 40:60], 0.5)
    assert np.all(source[40:60, 40:60] == 0)
    np.testing.assert_array_equal(images, original)


def test_integer_input_is_not_modified_and_keeps_dtype():
    images, _, _ = _make_focus_stack()
    images = np.rint(images * 255).astype(np.uint8)
    original = images.copy()

    fused, source = focus_stack(images)

    assert fused.dtype == np.uint8
    assert np.isfinite(fused).all()
    assert fused.min() >= images.min()
    assert fused.max() <= images.max()
    assert np.issubdtype(source.dtype, np.integer)
    np.testing.assert_array_equal(images, original)


def test_channel_axis_is_supported_for_rgb_stack():
    images, left_focused, right_focused = _make_focus_stack(channels=3)
    images = np.moveaxis(images, -1, 1)
    left_focused = np.moveaxis(left_focused, -1, 0)
    right_focused = np.moveaxis(right_focused, -1, 0)

    fused, source = focus_stack(images, channel_axis=1)

    rows = slice(20, 80)
    _assert_region_preserved(fused, left_focused, rows, slice(12, 54))
    _assert_region_preserved(fused, right_focused, rows, slice(74, 116))
    assert source.shape == images.shape[2:]


def test_single_image_is_returned_unchanged():
    image = np.arange(64, dtype=np.float64).reshape(8, 8)

    fused, source = focus_stack([image])

    np.testing.assert_array_equal(fused, image)
    np.testing.assert_array_equal(source, 0)


def test_input_validation():
    with pytest.raises(ValueError, match="same shape"):
        focus_stack([np.zeros((8, 8)), np.zeros((8, 9))])
    with pytest.raises(ValueError, match="at least one"):
        focus_stack([])
    with pytest.raises(ValueError, match="finite"):
        focus_stack(np.array([np.zeros((8, 8)), np.full((8, 8), np.nan)]))
