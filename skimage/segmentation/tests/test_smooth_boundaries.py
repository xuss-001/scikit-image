import numpy as np
import pytest
from numpy.testing import assert_array_equal

from skimage import measure
from skimage.segmentation import smooth_boundaries


def _components_per_label(labels):
    """Map each label to its number of 4-connected components."""
    return {
        label: measure.label(labels == label, connectivity=1).max()
        for label in np.unique(labels)
    }


def _holes_per_label(labels):
    """Map each label to its number of holes (8-connected background
    components of the label that do not touch the image border)."""
    holes = {}
    for label in np.unique(labels):
        background = measure.label(labels != label, connectivity=2)
        border = set(np.unique(np.concatenate([
            background[0, :], background[-1, :],
            background[:, 0], background[:, -1],
        ])))
        holes[label] = len(set(np.unique(background)) - border - {0})
    return holes


def _adjacencies(labels):
    """Set of frozensets of label pairs sharing an edge (4-adjacency)."""
    pairs = set()
    for axis in (0, 1):
        for a, b in zip(
            np.take(labels, range(labels.shape[axis] - 1), axis).flat,
            np.take(labels, range(1, labels.shape[axis]), axis).flat,
        ):
            if a != b:
                pairs.add(frozenset((a, b)))
    return pairs


def _assert_topology_preserved(before, after):
    assert _components_per_label(before) == _components_per_label(after)
    assert _holes_per_label(before) == _holes_per_label(after)
    assert _adjacencies(before) == _adjacencies(after)
    # No label may appear or disappear
    assert_array_equal(np.unique(before), np.unique(after))


def test_input_not_modified():
    labels = np.zeros((9, 9), dtype=int)
    labels[2:7, 2:7] = 1
    labels[4, 4] = 0
    original = labels.copy()
    smooth_boundaries(labels)
    assert_array_equal(labels, original)


def test_not_2d_raises():
    with pytest.raises(ValueError, match='2D'):
        smooth_boundaries(np.zeros((3, 3, 3), dtype=int))


def test_non_integer_dtype_raises():
    with pytest.raises(TypeError, match='integer'):
        smooth_boundaries(np.zeros((4, 4), dtype=float))


def test_mask_shape_mismatch_raises():
    with pytest.raises(ValueError, match='same shape'):
        smooth_boundaries(np.zeros((4, 4), dtype=int), mask=np.ones((5, 5), bool))


def test_zero_iterations_returns_copy():
    labels = np.zeros((5, 5), dtype=int)
    labels[2, 2] = 1
    result = smooth_boundaries(labels, iterations=0)
    assert_array_equal(result, labels)
    assert result is not labels


def test_jagged_boundary_is_smoothed():
    labels = np.zeros((9, 9), dtype=int)
    labels[:, 4:] = 1
    labels[2, 3] = 1  # protruding pixel
    labels[6, 4] = 0  # notch
    labels[4, 6] = 0  # single-pixel hole -> must be preserved
    smoothed = smooth_boundaries(labels, iterations=5)
    # The protrusion is removed and the notch filled
    assert smoothed[2, 3] == 0
    assert smoothed[6, 4] == 1
    # The single-pixel hole cannot be filled (topology)
    assert smoothed[4, 6] == 0
    _assert_topology_preserved(labels, smoothed)


def test_thin_bridge_is_preserved():
    labels = np.zeros((7, 13), dtype=int)
    labels[1:4, 1:4] = 1
    labels[1:4, 9:12] = 1
    labels[2, 4:9] = 1  # one-pixel-wide bridge
    smoothed = smooth_boundaries(labels, iterations=20)
    # The two blobs must remain connected through the bridge
    assert measure.label(smoothed == 1, connectivity=1).max() == 1
    _assert_topology_preserved(labels, smoothed)


def test_hole_is_preserved():
    labels = np.zeros((11, 11), dtype=int)
    labels[2:9, 2:9] = 1
    labels[5, 5] = 0  # one-pixel hole
    labels[4, 4] = 0  # jagged pixel near the hole
    smoothed = smooth_boundaries(labels, iterations=20)
    assert smoothed[5, 5] == 0
    _assert_topology_preserved(labels, smoothed)


def test_small_region_does_not_disappear():
    labels = np.zeros((9, 9), dtype=int)
    labels[3:6, 3:6] = 1  # small 3x3 region
    labels[7, 7] = 2  # single-pixel region
    smoothed = smooth_boundaries(labels, iterations=50)
    assert 1 in smoothed
    assert 2 in smoothed
    _assert_topology_preserved(labels, smoothed)


def test_border_pixels_are_never_flipped():
    labels = np.zeros((9, 9), dtype=int)
    labels[0, 4] = 1  # isolated pixel on the image border
    labels[4, 0] = 2  # another one on a different border
    labels[-1, -1] = 3  # and in a corner
    smoothed = smooth_boundaries(labels, iterations=20)
    assert smoothed[0, 4] == 1
    assert smoothed[4, 0] == 2
    assert smoothed[-1, -1] == 3
    _assert_topology_preserved(labels, smoothed)


def test_adjacency_graph_is_preserved():
    labels = np.zeros((12, 12), dtype=int)
    labels[:6, :6] = 1
    labels[:6, 6:] = 2
    labels[6:, :6] = 3
    labels[6:, 6:] = 4
    labels[5, 5] = 2  # jagged pixels around the four-way junction
    labels[6, 6] = 3
    smoothed = smooth_boundaries(labels, iterations=10)
    _assert_topology_preserved(labels, smoothed)


def test_masked_pixels_are_fixed():
    labels = np.zeros((9, 9), dtype=int)
    labels[:, 4:] = 1
    labels[2:6, 3] = 0  # notch that would normally be filled
    mask = np.zeros_like(labels, dtype=bool)
    mask[2:6, 3] = True  # fix the notch pixels
    smoothed = smooth_boundaries(labels, iterations=10, mask=mask)
    assert_array_equal(smoothed[mask], labels[mask])
    _assert_topology_preserved(labels, smoothed)


def test_mask_allows_smoothing_elsewhere():
    labels = np.zeros((9, 9), dtype=int)
    labels[:, 4:] = 1
    labels[2:6, 3] = 0  # notch
    labels[7, 4] = 0  # another notch, left free
    mask = np.zeros_like(labels, dtype=bool)
    mask[2:6, 3] = True
    smoothed = smooth_boundaries(labels, iterations=10, mask=mask)
    assert_array_equal(smoothed[2:6, 3], labels[2:6, 3])
    assert smoothed[7, 4] == 1  # unprotected notch is smoothed


def test_converges_before_iteration_limit():
    labels = np.zeros((9, 9), dtype=int)
    labels[:, 4:] = 1
    labels[2:6, 3] = 0
    smoothed = smooth_boundaries(labels, iterations=100)
    # A converged state is a fixed point of further smoothing
    assert_array_equal(smoothed, smooth_boundaries(smoothed, iterations=100))


def test_bool_input():
    labels = np.zeros((7, 7), dtype=bool)
    labels[2:5, 2:5] = True
    labels[3, 3] = False
    smoothed = smooth_boundaries(labels)
    assert smoothed.dtype == bool
    assert not smoothed[3, 3]


def test_dtype_is_preserved():
    labels = np.zeros((7, 7), dtype=np.uint8)
    labels[2:5, 2:5] = 3
    smoothed = smooth_boundaries(labels)
    assert smoothed.dtype == np.uint8


def test_random_label_image_topology_preserved():
    rng = np.random.default_rng(42)
    labels = np.zeros((30, 30), dtype=int)
    # Voronoi-like random label image with jagged boundaries
    seeds = rng.integers(0, 30, size=(8, 2))
    yy, xx = np.mgrid[0:30, 0:30]
    dist = np.stack([(yy - r) ** 2 + (xx - c) ** 2 for r, c in seeds])
    labels = dist.argmin(axis=0) + 1
    noise = rng.integers(0, 2, size=(30, 30))
    labels = np.where((noise == 0) & (labels > 0), labels, labels)
    smoothed = smooth_boundaries(labels, iterations=5)
    _assert_topology_preserved(labels, smoothed)
