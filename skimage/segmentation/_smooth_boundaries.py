import numpy as np

__all__ = ['smooth_boundaries']


# Clockwise ring of the 8 neighbors around a pixel, indexed as
#
#     0 (-1,-1)   1 (-1,0)   2 (-1,+1)
#     7 ( 0,-1)   center     3 ( 0,+1)
#     6 (+1,-1)   5 (+1,0)   4 (+1,+1)
# Pairs of neighbor positions sharing an edge (4-connectivity on the ring).
_RING_EDGES_4 = tuple((i, (i + 1) % 8) for i in range(8))
# Positions two steps apart on the ring share a corner; together with the
# edges above this gives 8-connectivity on the ring.
_RING_EDGES_8 = _RING_EDGES_4 + tuple((i, (i + 2) % 8) for i in range(8))

# Ring positions that are 4-adjacent to the center pixel.
_CROSS_POSITIONS = (1, 3, 5, 7)

# Vote weights of the 8 neighbors in ring order: edge-sharing (cross)
# neighbors weigh 2, diagonal neighbors weigh 1.
_NEIGHBOR_WEIGHTS = (1, 2, 1, 2, 1, 2, 1, 2)

# The center pixel's own label implicitly weighs ``_CENTER_WEIGHT`` in the
# vote, so a candidate label must collect more than half of
# ``sum(_NEIGHBOR_WEIGHTS) + _CENTER_WEIGHT`` to win. With the weights
# above, a candidate needs a weight of at least 8 from the neighbors. This
# makes straight edges and convex corners (weight 7 at most) stable, so
# smoothing does not systematically erode convex regions.
_CENTER_WEIGHT = 2
_MAJORITY_THRESHOLD = (sum(_NEIGHBOR_WEIGHTS) + _CENTER_WEIGHT) // 2


def _count_components(mask, edges, seeds):
    """Count connected components of ``mask`` on the 8-neighbor ring.

    Only components containing at least one of the ``seeds`` positions are
    counted.
    """
    parent = list(range(8))

    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root

    for a, b in edges:
        if mask[a] and mask[b]:
            root_a, root_b = find(a), find(b)
            if root_a != root_b:
                parent[root_a] = root_b
    return len({find(i) for i in seeds if mask[i]})


def _topology_numbers(neighbor_labels, label):
    """Topological numbers of ``label`` around a pixel (Bertrand, 1994).

    Returns ``(t4, t8)``: the number of 4-connected components of the
    ``label`` pixels in the 3x3 neighborhood that are 4-adjacent to the
    center pixel, and the number of 8-connected components of the
    complementary pixels in the neighborhood.
    """
    same = [neighbor == label for neighbor in neighbor_labels]
    t4 = _count_components(same, _RING_EDGES_4, _CROSS_POSITIONS)
    t8 = _count_components(
        [not s for s in same], _RING_EDGES_8, range(8)
    )
    return t4, t8


def _is_topology_preserving_flip(neighbor_labels, current, candidate):
    """Check whether flipping a pixel from `current` to `candidate` is safe.

    `neighbor_labels` are the 8 labels surrounding the pixel in ring order.
    The check uses 4-connectivity for regions and 8-connectivity for their
    complement, and guarantees that connected components, holes and region
    adjacencies are all preserved by the flip.
    """
    # Removing the pixel from the `current` region must neither disconnect
    # the region, remove a whole component, nor merge a hole (or the
    # exterior) with another background component. This is the classical
    # "simple point" criterion [1]_.
    if _topology_numbers(neighbor_labels, current) != (1, 1):
        return False

    # Adding the pixel to the `candidate` region must neither merge two
    # components of that region, nor create a new one, nor enclose background
    # pixels (which would create a new hole or split another region).
    if _topology_numbers(neighbor_labels, candidate) != (1, 1):
        return False

    def adjacent(label1, label2):
        return any(
            neighbor_labels[i] == label1 and neighbor_labels[j] == label2
            for i, j in _RING_EDGES_4
        )

    # Region adjacencies must be preserved: the flip may not remove the last
    # local contact between two regions, nor create a contact between regions
    # that are not already adjacent.
    if not adjacent(current, candidate):
        return False
    for other in set(neighbor_labels) - {current, candidate}:
        if not adjacent(current, other):
            return False
        if not adjacent(candidate, other):
            return False

    # The flip may not lengthen the boundary locally: count label changes
    # between the pixel and its 4-neighbors before and after the flip.
    cross = [neighbor_labels[i] for i in _CROSS_POSITIONS]
    transitions_before = sum(label != current for label in cross)
    transitions_after = sum(label != candidate for label in cross)
    if transitions_after > transitions_before:
        return False
    return True


def _boundary_pixels(labels):
    """Boolean mask of pixels having a 4-neighbor with a different label."""
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    boundary[1:, :] |= labels[:-1, :] != labels[1:, :]
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[:, 1:] |= labels[:, :-1] != labels[:, 1:]
    # Pixels on the image border are never flipped: their neighborhood is
    # not fully defined, so topology cannot be checked reliably.
    boundary[[0, -1], :] = False
    boundary[:, [0, -1]] = False
    return boundary


def smooth_boundaries(label_image, iterations=10, *, mask=None):
    """Smooth the boundaries of a 2D label image while preserving topology.

    Boundaries between labeled regions are smoothed by iteratively flipping
    boundary pixels to the majority label of their neighborhood. A flip is
    only applied if it preserves the topology of the label image: the number
    of connected components of every label, the holes inside every region,
    and the adjacency relations between regions all remain unchanged. Thin
    bridges and small regions are therefore never erased, and no new cracks
    or holes can appear.

    Parameters
    ----------
    label_image : (M, N) ndarray of int
        Input label image. Every pixel belongs to exactly one region; each
        distinct value defines one region. The input is not modified.
    iterations : int, optional
        Maximum number of smoothing passes over the image. Smoothing stops
        earlier if a full pass does not change any pixel.
    mask : (M, N) ndarray of bool, optional
        Pixels where ``mask`` is True are fixed: their labels are never
        changed. They still influence the smoothing of neighboring pixels.

    Returns
    -------
    smoothed : (M, N) ndarray, same dtype as `label_image`
        Label image with smoothed region boundaries.

    .. versionadded:: 0.26

    Notes
    -----
    Regions are considered connected under 4-connectivity, while their
    complement (and hence holes) uses 8-connectivity, so that the Jordan
    curve property is preserved [1]_.

    Each pass visits boundary pixels in scan order (alternating direction
    between passes to reduce directional bias) and flips a pixel to the
    majority label of its neighborhood when the flip is topology-preserving
    and does not increase the local boundary length. Pixels on the image
    border are never flipped. The vote is weighted: edge-sharing neighbors
    weigh 2, diagonal neighbors weigh 1, and the pixel's own label weighs 2,
    so a candidate label needs a weight of at least 8 (out of 14) to win.
    This keeps straight edges and convex corners stable, so smoothing
    removes jagged one-pixel protrusions and notches without systematically
    eroding convex regions.

    A flip is topology-preserving if, in the 3x3 neighborhood:

    - the pixel is a "simple point" of its current region (its removal keeps
      the region connected and does not merge a hole with the exterior),
    - adding it to the new region neither merges two components of that
      region, creates a new component, nor encloses background pixels,
    - every pair of regions that is adjacent locally remains adjacent, and
      no new local adjacency is created.

    Because isolated pixels and endpoints of one-pixel-wide structures are
    never simple points, thin bridges and tiny regions cannot disappear.

    References
    ----------
    .. [1] Bertrand, G. "Simple points, topological numbers and geodesic
           neighborhoods in cubic grids." Pattern Recognition Letters 15.10
           (1994): 1003-1011. :DOI:`10.1016/0167-8655(94)90032-9`

    See Also
    --------
    find_boundaries : Find the boundaries between labeled regions.
    expand_labels : Expand labels in a label image without overlapping.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.segmentation import smooth_boundaries
    >>> labels = np.zeros((7, 7), dtype=int)
    >>> labels[2:5, 2:5] = 1
    >>> labels[1, 3] = 1  # a protruding pixel
    >>> labels[3, 3] = 0  # a one-pixel hole
    >>> smoothed = smooth_boundaries(labels)
    >>> smoothed[1, 3]  # the protrusion is removed
    0
    >>> smoothed[3, 3]  # the hole is preserved
    0
    """
    labels = np.asarray(label_image)
    if labels.ndim != 2:
        raise ValueError(
            f'Only 2D label images are supported, got {labels.ndim} dimensions.'
        )
    if not np.issubdtype(labels.dtype, np.integer) and labels.dtype != bool:
        raise TypeError(
            f'Label images must have an integer or boolean dtype, '
            f'got {labels.dtype}.'
        )
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != labels.shape:
            raise ValueError(
                f'`mask` must have the same shape as `label_image`, '
                f'got {mask.shape} and {labels.shape}.'
            )

    smoothed = labels.copy()
    if iterations < 1 or smoothed.size == 0:
        return smoothed

    for iteration in range(iterations):
        candidates = _boundary_pixels(smoothed)
        if mask is not None:
            candidates &= ~mask
        rows, cols = np.nonzero(candidates)
        if iteration % 2 == 1:
            # Alternate the scan direction to reduce directional bias.
            rows, cols = rows[::-1], cols[::-1]

        changed = False
        for row, col in zip(rows, cols):
            current = smoothed[row, col]
            neighborhood = smoothed[row - 1:row + 2, col - 1:col + 2]
            neighbor_labels = list(neighborhood.flat[[0, 1, 2, 5, 8, 7, 6, 3]])
            counts = {}
            for label, weight in zip(neighbor_labels, _NEIGHBOR_WEIGHTS):
                counts[label] = counts.get(label, 0) + weight
            candidate, count = max(counts.items(), key=lambda item: item[1])
            if candidate == current or count <= _MAJORITY_THRESHOLD:
                continue
            if _is_topology_preserving_flip(neighbor_labels, current, candidate):
                smoothed[row, col] = candidate
                changed = True
        if not changed:
            break
    return smoothed
