import numpy as np
import pytest
from scipy import ndimage as ndi
from numpy.testing import assert_array_equal

from skimage.segmentation import (
    smooth_boundaries,
    smooth_labels,
)


FOUR_CONNECTED = np.array(
    [[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool
)


def _boundary_length(labels):
    vertical = np.count_nonzero(labels[:, 1:] != labels[:, :-1])
    horizontal = np.count_nonzero(labels[1:, :] != labels[:-1, :])
    return vertical + horizontal


def _adjacency(labels):
    pairs = set()
    for first, second in (
        (labels[:, 1:], labels[:, :-1]),
        (labels[1:, :], labels[:-1, :]),
    ):
        mask = first != second
        for left, right in zip(first[mask], second[mask]):
            pair = tuple(sorted((int(left), int(right))))
            pairs.add(pair)
    return pairs


def _topology(labels):
    topology = {}
    for label in np.unique(labels):
        foreground = labels == label
        _, components = ndi.label(foreground, structure=FOUR_CONNECTED)
        background, background_components = ndi.label(
            ~foreground, structure=np.ones((3, 3), dtype=bool)
        )
        border_labels = np.unique(
            np.concatenate(
                [background[0], background[-1], background[:, 0], background[:, -1]]
            )
        )
        holes = sum(
            background_label not in border_labels
            for background_label in range(1, background_components + 1)
        )
        topology[int(label)] = (components, holes)
    return topology


def test_smooth_boundaries_reduces_jagged_boundary():
    labels = np.array(
        [
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int32,
    )
    original = labels.copy()

    smoothed = smooth_boundaries(labels)

    assert _boundary_length(smoothed) < _boundary_length(labels)
    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)
    assert_array_equal(labels, original)


def test_thin_bridge_and_hole_topology_are_preserved():
    labels = np.ones((9, 11), dtype=np.int32)
    labels[1:8, 1:4] = 2
    labels[1:8, 7:10] = 2
    labels[4, 4:7] = 2
    labels[4, 6] = 0

    smoothed = smooth_boundaries(labels, max_iter=10)

    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)
    assert np.any(smoothed == 2)
    assert np.any(smoothed == 0)
    assert set(np.unique(smoothed)) <= set(np.unique(labels))


def test_area_budget_limits_thin_structure_collapse():
    labels = np.ones((6, 9), dtype=np.uint8)
    labels[1:5, 1:3] = 2
    labels[1:5, 6:8] = 2
    labels[3, 3:6] = 2
    bridge_area = np.count_nonzero(labels == 2)

    smoothed = smooth_boundaries(labels, max_iter=10)

    assert np.count_nonzero(smoothed == 2) >= bridge_area - np.ceil(
        0.25 * bridge_area
    )
    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)


def test_small_region_does_not_disappear():
    labels = np.zeros((5, 5), dtype=np.uint8)
    labels[2, 2] = 1

    smoothed = smooth_boundaries(labels, max_iter=100)

    assert_array_equal(smoothed, labels)
    assert _topology(smoothed) == _topology(labels)


def test_fixed_mask_is_untouched():
    labels = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int16,
    )
    fixed = np.zeros_like(labels, dtype=bool)
    fixed[2:4, 2:4] = True

    smoothed = smooth_boundaries(labels, fixed=fixed)

    assert_array_equal(smoothed[fixed], labels[fixed])
    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)


def test_fixed_labels_are_untouched():
    labels = np.array(
        [
            [0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 2, 0],
            [0, 1, 1, 1, 2, 0],
            [0, 1, 1, 1, 2, 0],
            [0, 1, 1, 1, 2, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=np.int16,
    )

    smoothed = smooth_boundaries(labels, fixed=[1])

    assert_array_equal(smoothed[labels == 1], labels[labels == 1])
    assert not np.any((labels != 1) & (smoothed == 1))
    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)


@pytest.mark.parametrize("seed", range(10))
def test_random_label_topology_and_adjacency_are_preserved(seed):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, size=(9, 7), dtype=np.uint8)
    original = labels.copy()

    smoothed = smooth_boundaries(labels, max_iter=5)

    assert _topology(smoothed) == _topology(labels)
    assert _adjacency(smoothed) == _adjacency(labels)
    assert set(np.unique(smoothed)) <= set(np.unique(labels))
    assert_array_equal(labels, original)


def test_smooth_labels_alias():
    assert smooth_labels is smooth_boundaries


def test_zero_iterations_returns_copy():
    labels = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    smoothed = smooth_boundaries(labels, max_iter=0)
    assert_array_equal(smoothed, labels)
    assert smoothed is not labels


@pytest.mark.parametrize(
    "bad_input",
    [np.zeros(5, dtype=int), np.zeros((4, 4, 1), dtype=int)],
)
def test_rejects_non_2d_input(bad_input):
    with pytest.raises(ValueError, match="2D"):
        smooth_boundaries(bad_input)


def test_rejects_float_labels():
    with pytest.raises(TypeError, match="integer"):
        smooth_boundaries(np.zeros((3, 3), dtype=float))


def test_rejects_negative_labels():
    with pytest.raises(ValueError, match="negative"):
        smooth_boundaries(np.array([[0, -1]], dtype=int))


def test_rejects_wrong_fixed_shape():
    labels = np.zeros((4, 4), dtype=int)
    with pytest.raises(ValueError, match="same shape"):
        smooth_boundaries(labels, fixed=np.zeros((3, 3), dtype=bool))


def test_rejects_negative_area_change():
    labels = np.zeros((4, 4), dtype=int)
    with pytest.raises(ValueError, match="max_area_change"):
        smooth_boundaries(labels, max_area_change=-0.1)
