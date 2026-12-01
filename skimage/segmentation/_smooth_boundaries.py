from collections import Counter

import numpy as np


def smooth_boundaries(
    label_image,
    *,
    radius=1,
    max_iter=1,
    max_area_change=0.25,
    fixed=None,
):
    """Smooth boundaries in a 2D label image while preserving topology.

    The boundary between neighboring labels is shortened by moving boundary
    pixels to an adjacent label. A pixel is only moved when doing so

    * does not change the number of connected components or holes of either
      affected label,
    * does not remove an existing label adjacency, and
    * does not introduce a new label adjacency.

    Consequently, thin bridges, small regions, holes, and the region adjacency
    graph are preserved. Every output pixel has exactly one label, and the input
    array is never modified.

    Parameters
    ----------
    label_image : (M, N) ndarray of int
        Input label image. The value 0 is treated like any other label.
    radius : int, optional
        Radius of the neighborhood used to score boundary regularity. A larger
        radius gives stronger smoothing. Default is 1.
    max_iter : int, optional
        Maximum number of full sweeps over the image. Default is 1. Increase
        this value for stronger smoothing; the topology and adjacency
        constraints are enforced after every pixel move.
    max_area_change : float, optional
        Maximum fractional change of the area of any label. The default of
        0.25 prevents thin structures from collapsing to a minimal
        topologically valid shape. Use a value greater than or equal to 1 to
        disable this constraint.
    fixed : bool array, array-like of int, or int, optional
        Pixels or labels that must not be changed. If an array with the same
        shape as `label_image` is given, its nonzero or ``True`` entries are
        kept unchanged. If a sequence of integers is given, all pixels with
        those labels are kept unchanged. These labels also cannot be assigned
        to other pixels. A single integer is treated as a sequence containing
        that label.

    Returns
    -------
    smoothed : (M, N) ndarray of int
        Smoothed label image with the same shape and dtype as `label_image`.

    Raises
    ------
    ValueError
        If `label_image` is not two-dimensional, contains negative labels, or
        if `fixed` has an incompatible shape.
    TypeError
        If `label_image` does not have an integer or boolean dtype.

    Notes
    -----
    Connectivity follows the standard 2D digital-topology convention: labels
    are 4-connected, while their complement is 8-connected. Region adjacency
    is defined by shared sides (4-connectivity).

    Smoothing is monotonic: each accepted pixel move strictly decreases the
    number of disagreeing pairs in the 8-neighborhood. The algorithm is
    therefore deterministic and terminates after a finite number of accepted
    moves.

    Examples
    --------
    >>> labels = np.array([[0, 0, 0, 0],
    ...                    [1, 1, 0, 0],
    ...                    [1, 1, 1, 0],
    ...                    [1, 1, 1, 1]])
    >>> smooth_boundaries(labels)
    array([[1, 1, 0, 0],
           [1, 1, 0, 0],
           [1, 1, 1, 0],
           [1, 1, 1, 1]])
    """
    labels = np.asarray(label_image)
    if labels.ndim != 2:
        raise ValueError("smooth_boundaries only supports 2D label images.")
    if labels.dtype.kind not in "biu":
        raise TypeError("label_image must have an integer or boolean dtype.")
    if labels.size and labels.min() < 0:
        raise ValueError("label_image must not contain negative labels.")
    if not isinstance(radius, (int, np.integer)) or radius < 1:
        raise ValueError("radius must be a positive integer.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 0:
        raise ValueError("max_iter must be a non-negative integer.")
    if max_area_change is not None:
        try:
            max_area_change = float(max_area_change)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "max_area_change must be None or a non-negative number."
            ) from error
        if not np.isfinite(max_area_change) or max_area_change < 0:
            raise ValueError(
                "max_area_change must be None or a non-negative number."
            )

    fixed_mask, fixed_labels = _parse_fixed(fixed, labels.shape)
    if fixed_mask is not None:
        fixed_mask = fixed_mask.copy()

    out = labels.copy()
    if out.size == 0 or max_iter == 0 or np.unique(out).size == 1:
        return out

    adjacency = _adjacency_counts(out)
    offsets = _neighborhood_offsets(int(radius))
    label_counts, initial_counts, area_budgets = _area_budgets(
        out, max_area_change
    )

    for _ in range(int(max_iter)):
        changed = False
        for y, x in np.argwhere(_boundary_mask(out)):
            current = out[y, x]
            if fixed_mask is not None and fixed_mask[y, x]:
                continue
            if current in fixed_labels:
                continue

            candidates = _candidate_labels(out, y, x, int(radius))
            candidates.discard(current)
            candidates.difference_update(fixed_labels)
            candidates = {
                candidate
                for candidate in candidates
                if _within_area_budget(
                    current,
                    candidate,
                    label_counts,
                    initial_counts,
                    area_budgets,
                )
            }
            if not candidates:
                continue

            best_label = None
            best_delta = 0.0
            for candidate in candidates:
                delta = _energy_delta(
                    out, y, x, current, candidate, offsets
                )
                if delta < best_delta:
                    best_delta = delta
                    best_label = candidate

            if best_label is None:
                continue
            if not _preserves_local_topology(
                out, y, x, current, best_label
            ):
                continue
            adjacency_delta = _adjacency_delta(
                out, y, x, current, best_label
            )
            if not _preserves_adjacency(adjacency_delta, adjacency):
                continue

            out[y, x] = best_label
            label_counts[current] -= 1
            label_counts[best_label] += 1
            adjacency.update(adjacency_delta)
            changed = True

        if not changed:
            break

    return out


def _parse_fixed(fixed, shape):
    if fixed is None:
        return None, set()

    fixed_array = np.asarray(fixed)
    if fixed_array.ndim == 2:
        if fixed_array.shape != shape:
            raise ValueError("fixed must have the same shape as label_image.")
        return fixed_array.astype(bool, copy=False), set()

    if fixed_array.ndim != 1:
        if fixed_array.ndim == 0:
            fixed_array = fixed_array.reshape(1)
        else:
            raise ValueError(
                "fixed must be a 2D mask, a scalar label, or a sequence "
                "of labels."
            )

    if fixed_array.dtype.kind not in "biu":
        raise TypeError("fixed labels must be integers or booleans.")
    return None, {int(value) for value in fixed_array}


def _area_budgets(labels, max_area_change):
    counts = Counter(int(label) for label in labels.ravel())
    if max_area_change is None:
        return counts, counts.copy(), None

    budgets = {
        label: int(np.ceil(count * max_area_change))
        for label, count in counts.items()
    }
    return counts, counts.copy(), budgets


def _within_area_budget(
    current, candidate, counts, initial_counts, budgets
):
    if budgets is None:
        return True
    return (
        abs(counts[current] - 1 - initial_counts[current]) <= budgets[current]
        and abs(counts[candidate] + 1 - initial_counts[candidate])
        <= budgets[candidate]
    )


def _neighborhood_offsets(radius):
    offsets = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            offsets.append((dy, dx, 1.0))
    return offsets


def _candidate_labels(labels, y, x, radius):
    y_min = max(0, y - radius)
    y_max = min(labels.shape[0], y + radius + 1)
    x_min = max(0, x - radius)
    x_max = min(labels.shape[1], x + radius + 1)
    window = labels[y_min:y_max, x_min:x_max]
    return set(np.unique(window).tolist())


def _energy_delta(labels, y, x, current, candidate, offsets):
    height, width = labels.shape
    delta = 0.0
    for dy, dx, weight in offsets:
        yy = y + dy
        xx = x + dx
        if yy < 0 or yy >= height or xx < 0 or xx >= width:
            continue
        neighbor = labels[yy, xx]
        delta += weight * (neighbor != candidate)
        delta -= weight * (neighbor != current)
    return delta


def _boundary_mask(labels):
    boundary = np.zeros(labels.shape, dtype=bool)
    different = labels[:, 1:] != labels[:, :-1]
    boundary[:, 1:] |= different
    boundary[:, :-1] |= different
    different = labels[1:, :] != labels[:-1, :]
    boundary[1:, :] |= different
    boundary[:-1, :] |= different
    return boundary


def _adjacency_counts(labels):
    counts = Counter()
    for first, second in (
        (labels[:, 1:], labels[:, :-1]),
        (labels[1:, :], labels[:-1, :]),
    ):
        mask = first != second
        if not np.any(mask):
            continue
        pairs = zip(first[mask].tolist(), second[mask].tolist())
        counts.update(_ordered_pair(a, b) for a, b in pairs)
    return counts


def _ordered_pair(first, second):
    if first <= second:
        return int(first), int(second)
    return int(second), int(first)


def _four_neighbors(labels, y, x):
    height, width = labels.shape
    if y > 0:
        yield labels[y - 1, x]
    if y + 1 < height:
        yield labels[y + 1, x]
    if x > 0:
        yield labels[y, x - 1]
    if x + 1 < width:
        yield labels[y, x + 1]


def _adjacency_delta(labels, y, x, current, candidate):
    deltas = Counter()
    for neighbor in _four_neighbors(labels, y, x):
        if neighbor != current:
            deltas[_ordered_pair(current, neighbor)] -= 1
        if neighbor != candidate:
            deltas[_ordered_pair(candidate, neighbor)] += 1
    return deltas


def _preserves_adjacency(deltas, adjacency):
    initial = getattr(adjacency, "_initial_pairs", None)
    if initial is None:
        initial = set(adjacency)
        adjacency._initial_pairs = initial

    for pair, delta in deltas.items():
        if delta == 0:
            continue
        if pair not in initial:
            return False
        if adjacency[pair] + delta <= 0:
            return False
    return True


def _preserves_local_topology(labels, y, x, current, candidate):
    neighbors = _eight_neighbors(labels, y, x)
    current_object = _neighbor_matrix(
        [value == current for value in neighbors]
    )
    candidate_object = _neighbor_matrix(
        [value == candidate for value in neighbors]
    )
    return _is_simple(current_object) and _is_simple(candidate_object)


def _eight_neighbors(labels, y, x):
    height, width = labels.shape
    neighbors = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy = y + dy
            xx = x + dx
            if yy < 0 or yy >= height or xx < 0 or xx >= width:
                neighbors.append(None)
            else:
                neighbors.append(labels[yy, xx])
    return neighbors


def _neighbor_matrix(values):
    matrix = np.zeros((3, 3), dtype=bool)
    index = 0
    for y in range(3):
        for x in range(3):
            if y == 1 and x == 1:
                continue
            matrix[y, x] = values[index]
            index += 1
    return matrix


def _is_simple(object_mask):
    orthogonal_neighbors = ((0, 1), (1, 0), (1, 2), (2, 1))
    foreground_components = _component_count(
        object_mask, connectivity=1, seeds=orthogonal_neighbors
    )
    background_components = _component_count(~object_mask, connectivity=2)
    return (
        foreground_components == 1
        and background_components == 1
    )


def _component_count(mask, connectivity, seeds=None):
    mask = np.asarray(mask, dtype=bool)
    seen = np.zeros((3, 3), dtype=bool)
    count = 0
    if connectivity == 1:
        offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        offsets = (
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        )

    if seeds is None:
        seeds = ((y, x) for y in range(3) for x in range(3))

    for y, x in seeds:
        if not mask[y, x] or seen[y, x]:
            continue
        count += 1
        stack = [(y, x)]
        seen[y, x] = True
        while stack:
            yy, xx = stack.pop()
            for dy, dx in offsets:
                ny = yy + dy
                nx = xx + dx
                if (
                    0 <= ny < 3
                    and 0 <= nx < 3
                    and mask[ny, nx]
                    and not seen[ny, nx]
                ):
                    seen[ny, nx] = True
                    stack.append((ny, nx))
    return count


smooth_labels = smooth_boundaries
