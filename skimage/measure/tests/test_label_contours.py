import numpy as np
import pytest

from skimage._shared.testing import assert_array_equal
from skimage.measure import (
    contours_to_labels,
    find_contours,
    find_label_contours,
)


def _complex_label_image():
    labels = np.zeros((10, 16), dtype=np.uint8)
    # Large region with a hole.
    labels[1:7, 1:7] = 1
    labels[3:5, 3:5] = 0
    # A different label sharing an edge with the first region.
    labels[1:7, 7:11] = 2
    # Both labels touch the image border.
    labels[0, 7:11] = 2
    # Two additional, disconnected components of label 1.
    labels[0:2, 13:16] = 1
    labels[8:10, 0:3] = 1
    # Label 3 touches the main region of label 1 only at a corner.
    labels[7, 7] = 3
    return labels


def test_label_contours_refill_and_preserve_labels():
    labels = _complex_label_image()
    original = labels.copy()

    contours = find_label_contours(labels)
    result = contours_to_labels(contours)

    assert_array_equal(result, labels)
    assert_array_equal(labels, original)
    assert [int(c.label) for c in contours] == [1, 1, 1, 2, 3]
    assert len(contours.by_label[1]) == 3
    assert len(contours.components) == 5


def test_holes_are_kept_separate_from_exterior():
    labels = np.zeros((9, 9), dtype=int)
    labels[1:8, 1:8] = 1
    labels[3:6, 3:6] = 0

    contour = find_label_contours(labels)[0]
    assert contour.label == 1
    assert not contour.is_hole
    assert len(contour.holes) == 1

    hole = contour.holes[0]
    assert hole.label == contour.label
    assert hole.is_hole
    assert hole.parent is contour
    assert hole.exterior is contour
    assert contour.closed and hole.closed

    assert_array_equal(contours_to_labels([contour]), labels)


def test_same_label_corner_components_and_connectivity():
    labels = np.zeros((5, 5), dtype=int)
    labels[1, 1] = 7
    labels[2, 2] = 7

    separated = find_label_contours(labels)
    assert len(separated) == 2
    assert {int(c.label) for c in separated} == {7}
    assert_array_equal(separated.to_labels(), labels)

    connected = find_label_contours(labels, connectivity=2)
    assert len(connected) == 1
    assert_array_equal(connected.to_labels(), labels)


def test_different_labels_only_touching_at_corner():
    labels = np.zeros((4, 4), dtype=int)
    labels[1, 1] = 1
    labels[2, 2] = 2

    contours = find_label_contours(labels)
    assert [int(c.label) for c in contours] == [1, 2]
    assert_array_equal(contours_to_labels(contours), labels)


def test_border_regions_are_closed():
    labels = np.zeros((5, 7), dtype=int)
    labels[:, :] = 3

    contour = find_label_contours(labels)[0]
    assert contour.closed
    assert contour[:, 0].min() == -0.5
    assert contour[:, 1].max() == 6.5
    assert_array_equal(contours_to_labels([contour]), labels)


def test_labels_selection_and_find_contours_label_mode():
    labels = _complex_label_image()

    only_twos = find_label_contours(labels, labels=2)
    assert len(only_twos) == 1
    assert only_twos[0].label == 2

    via_keyword = find_contours(labels, labels=True)
    assert isinstance(via_keyword, type(find_label_contours(labels)))
    assert len(via_keyword) == 5

    via_per_label = find_contours(labels, per_label=True)
    assert_array_equal(via_per_label.to_labels(), labels)

    via_label_image = find_contours(label_image=labels)
    assert_array_equal(via_label_image.to_labels(), labels)


def test_invalid_label_image():
    with pytest.raises(ValueError, match='2D'):
        find_label_contours(np.zeros((3, 3, 1), dtype=int))
    with pytest.raises(ValueError, match='connectivity'):
        find_label_contours(np.zeros((3, 3), dtype=int), connectivity=3)
