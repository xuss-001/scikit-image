import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from skimage import exposure


@pytest.mark.parametrize(
    'shape, channel_axis',
    [((32, 48), None), ((32, 48, 3), -1)],
)
@pytest.mark.parametrize('dtype', [np.uint8, np.float32])
def test_merge_exposures_shape_dtype_and_inputs(shape, channel_axis, dtype):
    rng = np.random.default_rng(0)
    if np.issubdtype(dtype, np.integer):
        images = [
            rng.integers(0, np.iinfo(dtype).max, shape, dtype=dtype)
            for _ in range(3)
        ]
    else:
        images = [rng.random(shape).astype(dtype) for _ in range(3)]
    original = [image.copy() for image in images]

    fused = exposure.merge_exposures(images, channel_axis=channel_axis)

    assert fused.shape == shape
    assert fused.dtype == dtype
    assert np.all(np.isfinite(fused))
    for image, reference in zip(images, original):
        assert_array_equal(image, reference)


@pytest.mark.parametrize(
    'shape, channel_axis',
    [((24, 32), None), ((24, 32, 3), -1)],
)
def test_merge_exposures_flat_regions_are_stable(shape, channel_axis):
    levels = (0.2, 0.5, 0.8)
    images = [np.full(shape, level, dtype=np.float32) for level in levels]

    fused = exposure.merge_exposures(images, channel_axis=channel_axis)

    assert np.all(np.isfinite(fused))
    assert fused.min() >= 0
    assert fused.max() <= 1
    assert np.ptp(fused, axis=tuple(range(fused.ndim))) < 1e-6
    if channel_axis is not None:
        assert_allclose(fused[..., 0], fused[..., 1], atol=1e-6)
        assert_allclose(fused[..., 1], fused[..., 2], atol=1e-6)


def test_merge_exposures_recovers_shadows_and_highlights():
    height, width = 64, 96
    rows, columns = np.mgrid[:height, :width]
    shadow = 0.045 + 0.012 * np.sin(columns / 3) + 0.006 * np.cos(rows / 2)
    highlight = 0.72 + 0.10 * np.sin(columns / 5) + 0.06 * np.cos(rows / 4)
    radiance = np.where(columns < width // 2, shadow, highlight)
    radiance = np.stack([radiance, 0.92 * radiance, 1.05 * radiance], axis=-1)
    radiance = np.clip(radiance, 0, None)

    exposures = [
        np.clip(radiance * factor, 0, 1) for factor in (0.25, 1.0, 4.0)
    ]
    average = np.mean(exposures, axis=0)
    fused = exposure.merge_exposures(exposures, channel_axis=-1)

    left = np.s_[:, : width // 2]
    right = np.s_[:, width // 2 :]

    assert np.mean(fused[left]) > np.mean(average[left]) + 0.02
    assert np.std(fused[left]) > np.std(average[left])
    assert np.mean(fused[right]) < np.mean(exposures[2][right]) - 0.05
    assert np.std(fused[right]) > np.std(average[right])
    assert np.mean(fused[right] >= 0.995) < 0.01
    assert not np.allclose(fused, average)
    for image in exposures:
        assert not np.allclose(fused, image)


def test_merge_exposures_accepts_stack_and_moves_channel_axis():
    rng = np.random.default_rng(3)
    images = [rng.random((20, 28, 3)).astype(np.float32) for _ in range(3)]
    stacked = np.stack(images)

    from_list = exposure.merge_exposures(images, channel_axis=-1)
    from_stack = exposure.merge_exposures(stacked, channel_axis=-1)
    assert_array_equal(from_list, from_stack)

    channels_first = [np.moveaxis(image, -1, 0) for image in images]
    from_channels_first = exposure.merge_exposures(channels_first, channel_axis=0)
    assert_array_equal(from_channels_first, np.moveaxis(from_list, -1, 0))


@pytest.mark.parametrize(
    'images, channel_axis, error, message',
    [
        ([], None, ValueError, 'At least two'),
        ([np.zeros((8, 8))], None, ValueError, 'At least two'),
        (
            [np.zeros((8, 8)), np.zeros((8, 9))],
            None,
            ValueError,
            'same shape',
        ),
        (
            [
                np.zeros((8, 8), dtype=np.uint8),
                np.zeros((8, 8), dtype=np.float32),
            ],
            None,
            ValueError,
            'same dtype',
        ),
        (
            [np.zeros((8, 8, 4)), np.zeros((8, 8, 4))],
            None,
            ValueError,
            'channel axis',
        ),
        (
            [np.zeros((8, 8, 4)), np.zeros((8, 8, 4))],
            -1,
            ValueError,
            'three channels',
        ),
        (
            [np.full((8, 8), np.nan), np.zeros((8, 8))],
            None,
            ValueError,
            'finite',
        ),
        (
            [np.zeros((8, 8)), np.zeros((8, 8))],
            2,
            ValueError,
            'out of bounds',
        ),
    ],
)
def test_merge_exposures_validation(images, channel_axis, error, message):
    with pytest.raises(error, match=message):
        exposure.merge_exposures(images, channel_axis=channel_axis)


def test_merge_exposures_rejects_single_grayscale_array():
    with pytest.raises(ValueError, match='exposure stack'):
        exposure.merge_exposures(np.zeros((8, 8)))


def test_merge_exposures_auto_detects_trailing_rgb_axis():
    rng = np.random.default_rng(4)
    images = [rng.random((12, 16, 3)) for _ in range(3)]
    auto = exposure.merge_exposures(images)
    explicit = exposure.merge_exposures(images, channel_axis=-1)
    assert_array_equal(auto, explicit)
