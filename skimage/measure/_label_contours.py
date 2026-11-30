"""Extract closed, labelled contours from two-dimensional label images."""

from collections.abc import Iterable

import numpy as np

from ._find_contours import find_contours
from ._label import label as _label_components


def _signed_area(contour):
    """Return the signed area enclosed by a closed contour."""
    if len(contour) < 3:
        return 0.0
    rows = contour[:, 0]
    cols = contour[:, 1]
    return 0.5 * np.sum(rows[:-1] * cols[1:] - rows[1:] * cols[:-1])


def _close_contour(contour):
    """Ensure that the first and last vertices of a contour coincide."""
    contour = np.asarray(contour, dtype=float)
    if len(contour) == 0:
        return contour
    if not np.array_equal(contour[0], contour[-1]):
        contour = np.concatenate((contour, contour[:1]), axis=0)
    return contour


class Contour(np.ndarray):
    """A closed contour with label and hole information.

    The object is an ordinary ``(K, 2)`` array of ``(row, column)``
    coordinates, so it can be passed directly to plotting or polygon-filling
    functions.  Additional metadata is available through attributes:

    ``label``
        Label value of the region to which the contour belongs.
    ``is_hole``
        Whether this contour delimits a hole inside a region.
    ``parent``
        For a hole, the exterior contour that encloses it.
    ``holes``
        For an exterior contour, the tuple of contours delimiting its holes.
    """

    def __new__(
        cls,
        coordinates,
        *,
        label=None,
        is_hole=False,
        parent=None,
        image_shape=None,
    ):
        obj = np.asarray(coordinates, dtype=float).view(cls)
        obj.label = label
        obj.is_hole = bool(is_hole)
        obj.parent = parent
        obj.image_shape = image_shape
        obj.component_index = None
        obj._holes = []
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.label = getattr(obj, 'label', None)
        self.is_hole = getattr(obj, 'is_hole', False)
        self.parent = getattr(obj, 'parent', None)
        self.image_shape = getattr(obj, 'image_shape', None)
        self.component_index = getattr(obj, 'component_index', None)
        self._holes = getattr(obj, '_holes', [])

    def __getitem__(self, key):
        if isinstance(key, str):
            aliases = {
                'contour': np.asarray(self),
                'coords': np.asarray(self),
                'coordinates': np.asarray(self),
                'label': self.label,
                'is_hole': self.is_hole,
                'is_exterior': self.is_exterior,
                'holes': self.holes,
                'parent': self.parent,
                'exterior': self.exterior,
            }
            try:
                return aliases[key]
            except KeyError:
                raise KeyError(key) from None
        return super().__getitem__(key)

    def keys(self):
        """Return the metadata keys available for record-style access."""
        return (
            'label',
            'contour',
            'coords',
            'coordinates',
            'is_hole',
            'is_exterior',
            'holes',
            'parent',
            'exterior',
        )

    @property
    def is_exterior(self):
        """Whether this contour encloses a region rather than a hole."""
        return not self.is_hole

    @property
    def exterior(self):
        """The exterior contour of this region (itself for outer contours)."""
        return self.parent if self.is_hole else self

    @property
    def holes(self):
        """The hole contours enclosed by this exterior contour."""
        if self.is_hole:
            return ()
        return tuple(self._holes)

    @property
    def rings(self):
        """This contour followed by its hole contours."""
        return (self, *self.holes)

    @property
    def coordinates(self):
        """The contour coordinates as a plain ndarray."""
        return np.asarray(self)

    @property
    def signed_area(self):
        """Signed area enclosed by the contour."""
        return _signed_area(np.asarray(self))

    @property
    def area(self):
        """Absolute area enclosed by the contour."""
        return abs(self.signed_area)

    @property
    def closed(self):
        """Whether the first and last contour vertices coincide."""
        return len(self) > 1 and np.array_equal(self[0], self[-1])

    def to_mask(self, shape=None):
        """Rasterize this contour (without subtracting its holes)."""
        from ..draw import polygon

        if shape is None:
            shape = self.image_shape
        if shape is None:
            raise ValueError(
                'The image shape must be provided when it is not stored on '
                'the contour.'
            )
        mask = np.zeros(shape, dtype=bool)
        coords = np.asarray(self)
        rr, cc = polygon(coords[:, 0], coords[:, 1], shape=shape)
        mask[rr, cc] = True
        return mask


class LabelContours(list):
    """A list of exterior contours extracted from a label image.

    Iterating over the object yields one :class:`Contour` per connected
    region, in ascending label order and then scan order.  Regions that share
    a label but are not connected are therefore represented separately.
    Hole contours are available through :attr:`Contour.holes` (or
    :attr:`rings` for all contours).
    """

    def __init__(
        self,
        contours=(),
        *,
        image_shape=None,
        dtype=None,
        labels=None,
        background=0,
    ):
        super().__init__(contours)
        self.image_shape = image_shape
        self.dtype = dtype
        self.labels_selected = labels
        self.background = background

    @property
    def components(self):
        """All exterior contours, one per connected region."""
        return tuple(self)

    @property
    def regions(self):
        """Alias for :attr:`components`."""
        return self.components

    @property
    def exterior(self):
        """All exterior contours."""
        return self.components

    @property
    def rings(self):
        """All contours, with each exterior followed by its holes."""
        result = []
        for contour in self:
            result.extend(contour.rings)
        return tuple(result)

    @property
    def holes(self):
        """All hole contours."""
        return tuple(hole for contour in self for hole in contour.holes)

    @property
    def by_label(self):
        """Map each label value to its list of exterior contours."""
        result = {}
        for contour in self:
            result.setdefault(contour.label, []).append(contour)
        return result

    @property
    def contours_by_label(self):
        """Alias for :attr:`by_label`."""
        return self.by_label

    @property
    def labels(self):
        """Sorted label values represented by the contours."""
        return np.asarray(sorted({contour.label for contour in self}))

    def as_dict(self):
        """Return the contours grouped by label."""
        return self.by_label

    def to_dict(self):
        """Alias for :meth:`as_dict`."""
        return self.by_label

    def get(self, label, default=None):
        """Return the contours for ``label`` (or ``default``)."""
        return self.by_label.get(label, default)

    def keys(self):
        """Return the represented label values."""
        return self.by_label.keys()

    def values(self):
        """Return the contour groups."""
        return self.by_label.values()

    def items(self):
        """Return ``(label, contours)`` pairs."""
        return self.by_label.items()

    def to_labels(self, shape=None, *, background=0, dtype=None):
        """Rasterize the contours back into a label image."""
        return contours_to_labels(
            self, shape=shape, background=background, dtype=dtype
        )

    def fill(self, shape=None, *, background=0, dtype=None):
        """Alias for :meth:`to_labels`."""
        return self.to_labels(shape=shape, background=background, dtype=dtype)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return type(self)(
                list.__getitem__(self, key),
                image_shape=self.image_shape,
                dtype=self.dtype,
                labels=self.labels_selected,
                background=self.background,
            )
        if isinstance(key, (int, np.integer)) and not isinstance(
            key, (bool, np.bool_)
        ):
            if 0 <= key < len(self):
                return list.__getitem__(self, key)
            return self.by_label[key]
        return self.by_label[key]

    def __contains__(self, item):
        if (
            np.isscalar(item)
            and not isinstance(item, (str, bytes, bool, np.bool_))
        ):
            return item in self.by_label
        return list.__contains__(self, item)


def _normalize_labels(labels, label_image, background):
    """Return the labels that should be traced."""
    exclude_background = False
    if labels is None or labels is True:
        selected = np.unique(label_image)
        exclude_background = True
    elif labels is False:
        selected = np.empty(0, dtype=label_image.dtype)
    elif isinstance(labels, str):
        if labels != 'all':
            raise ValueError("labels must be 'all', a scalar, or an iterable.")
        selected = np.unique(label_image)
    elif np.isscalar(labels) or (
        isinstance(labels, np.ndarray) and labels.ndim == 0
    ):
        selected = np.asarray([labels])
    elif isinstance(labels, Iterable):
        selected = np.asarray(list(labels))
    else:
        raise TypeError("labels must be 'all', a scalar, or an iterable.")

    if exclude_background and background is not None and selected.size:
        selected = selected[selected != background]

    if selected.size:
        selected = np.unique(selected)
    return selected


def _component_rings(component, connectivity, positive_orientation):
    """Return the exterior contour and hole contours of one component."""
    padded = np.pad(component.astype(np.uint8), 1, mode='constant')
    fully_connected = 'low' if connectivity == 1 else 'high'
    rings = find_contours(
        padded,
        0.5,
        fully_connected=fully_connected,
        positive_orientation=positive_orientation,
    )
    # Remove the padding offset and make every ring explicitly closed.
    rings = [_close_contour(np.asarray(ring) - 1.0) for ring in rings]
    if not rings:
        return None, []

    areas = [abs(_signed_area(ring)) for ring in rings]
    exterior_index = int(np.argmax(areas))
    exterior = rings.pop(exterior_index)
    rings.sort(key=lambda ring: (ring[:, 0].min(), ring[:, 1].min()))
    return exterior, rings


def find_label_contours(
    label_image,
    labels=None,
    *,
    label=None,
    connectivity=1,
    fully_connected=None,
    background=0,
    positive_orientation='low',
):
    """Find closed contours of the connected regions in a 2D label image.

    Unlike :func:`skimage.measure.find_contours`, which extracts iso-valued
    contours from a scalar image, this function treats every distinct value
    in ``label_image`` as a separate region.  It returns one closed exterior
    contour per connected region and keeps each region's interior holes
    associated with it.  Regions that share a label but are disconnected are
    returned as separate contours.

    Contours are padded before tracing, so regions touching the image border
    are closed as well.  Coordinates are ``(row, column)`` positions relative
    to the pixel centers of ``label_image``; border contours may therefore
    contain coordinates of ``-0.5`` or ``size - 0.5``.

    Parameters
    ----------
    label_image : (M, N) ndarray
        Two-dimensional label image.  Values equal to ``background`` are
        ignored by default.
    labels : int, iterable of int, 'all', or None, optional
        Label values to extract.  By default (``None``) all non-background
        labels are used.  ``'all'`` includes every value, including the
        background if ``background`` is not used to exclude it.
    label : int, optional
        Singular alias for selecting a single label.
    connectivity : {1, 2}, optional
        Connectivity used to decide whether pixels of the same label belong
        to the same region.  A connectivity of 1 (default) treats only
        edge-adjacent pixels as connected, so regions touching only at a
        corner remain separate.  A connectivity of 2 also connects diagonal
        neighbors.
    fully_connected : {'low', 'high'} or None, optional
        Alias for ``connectivity``: ``'low'`` selects connectivity 1 and
        ``'high'`` selects connectivity 2.
    background : int or None, optional
        Label value treated as background and excluded unless explicitly
        requested through ``labels``.  Use ``None`` to include all values.
    positive_orientation : {'low', 'high'}, optional
        Passed to :func:`skimage.measure.find_contours` and controls the
        winding direction of the returned contours.

    Returns
    -------
    contours : LabelContours
        A list of :class:`Contour` objects, one for each connected region.
        Each contour is a closed ``(K, 2)`` coordinate array with ``label``,
        ``holes``, and related metadata.  The container also provides
        ``by_label``, ``components``, ``rings``, and ``to_labels``.

    See Also
    --------
    skimage.measure.find_contours
    skimage.measure.contours_to_labels

    Notes
    -----
    The input array is never modified.  Filling the returned exterior
    contours and subtracting their holes reproduces the original label image
    (excluding the background), as implemented by
    :func:`skimage.measure.contours_to_labels`.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.measure import find_label_contours
    >>> labels = np.array([[1, 1, 0, 2],
    ...                    [1, 0, 0, 2],
    ...                    [0, 0, 2, 2]])
    >>> contours = find_label_contours(labels)
    >>> [int(c.label) for c in contours]
    [1, 2]
    >>> bool(contours[0].closed)
    True
    """
    label_image = np.asarray(label_image)
    if label_image.ndim != 2:
        raise ValueError('Only 2D label images are supported.')
    if label_image.size == 0:
        raise ValueError('The label image must not be empty.')
    if fully_connected is not None:
        if fully_connected not in ('low', 'high'):
            raise ValueError(
                'fully_connected must be either "low" or "high".'
            )
        connectivity = 2 if fully_connected == 'high' else 1
    if connectivity is None:
        connectivity = 1
    if connectivity not in (1, 2):
        raise ValueError('connectivity must be 1 or 2 for 2D images.')
    if positive_orientation not in ('low', 'high'):
        raise ValueError(
            'positive_orientation must be either "low" or "high".'
        )

    if label is not None:
        if labels is not None:
            raise ValueError('Pass either "label" or "labels", not both.')
        labels = label

    selected = _normalize_labels(labels, label_image, background)
    contours = LabelContours(
        image_shape=label_image.shape,
        dtype=label_image.dtype,
        labels=selected,
        background=background,
    )

    for value in selected:
        mask = label_image == value
        if not np.any(mask):
            continue

        components, num = _label_components(
            mask, connectivity=connectivity, return_num=True, background=0
        )
        for component_number in range(1, num + 1):
            component = components == component_number
            exterior, holes = _component_rings(
                component, connectivity, positive_orientation
            )
            if exterior is None:
                continue

            contour = Contour(
                exterior,
                label=value,
                is_hole=False,
                image_shape=label_image.shape,
            )
            contour.component_index = len(contours)
            for hole_coordinates in holes:
                hole = Contour(
                    hole_coordinates,
                    label=value,
                    is_hole=True,
                    parent=contour,
                    image_shape=label_image.shape,
                )
                contour._holes.append(hole)
            contours.append(contour)

    return contours


def contours_to_labels(contours, shape=None, *, background=0, dtype=None):
    """Rasterize labelled contours into a label image.

    Parameters
    ----------
    contours : LabelContours or iterable of Contour
        Contours returned by :func:`find_label_contours`.  A plain iterable
        of closed coordinate arrays is also accepted; in that case every
        contour is treated as a region with label 1.
    shape : tuple of int, optional
        Shape of the output image.  It is inferred from ``contours`` when
        possible.
    background : int, optional
        Fill value for pixels not covered by any region.
    dtype : dtype, optional
        Output dtype.  The label image dtype stored by
        :func:`find_label_contours` is used by default.

    Returns
    -------
    label_image : ndarray
        Image whose pixels are assigned the label associated with the
        enclosing exterior contour.  Hole contours are excluded.
    """
    from ..draw import polygon

    if isinstance(contours, LabelContours):
        components = contours.components
        if shape is None:
            shape = contours.image_shape
        if dtype is None:
            dtype = contours.dtype
    elif isinstance(contours, dict):
        components = []
        for label_value, group in contours.items():
            for contour in group:
                components.append((label_value, contour))
    elif isinstance(contours, np.ndarray):
        components = [contours]
    else:
        components = list(contours)

    if shape is None:
        for contour in components:
            candidate = contour[1] if isinstance(contour, tuple) else contour
            image_shape = getattr(candidate, 'image_shape', None)
            if image_shape is not None:
                shape = image_shape
                break
    if shape is None:
        raise ValueError(
            'The image shape must be provided when it is not stored on the '
            'contours.'
        )
    shape = tuple(int(s) for s in shape)
    if dtype is None:
        dtype = np.intp
    output = np.full(shape, background, dtype=dtype)

    for item in components:
        if isinstance(item, tuple):
            label_value, contour = item
        else:
            contour = item
            label_value = getattr(contour, 'label', 1)
        if getattr(contour, 'is_hole', False):
            continue

        mask = np.zeros(shape, dtype=bool)
        coordinates = np.asarray(contour)
        if len(coordinates) < 3:
            continue
        rr, cc = polygon(
            coordinates[:, 0], coordinates[:, 1], shape=shape
        )
        mask[rr, cc] = True

        for hole in getattr(contour, 'holes', ()):
            hole_coordinates = np.asarray(hole)
            if len(hole_coordinates) < 3:
                continue
            rr, cc = polygon(
                hole_coordinates[:, 0], hole_coordinates[:, 1], shape=shape
            )
            mask[rr, cc] = False

        output[mask] = label_value

    return output


# Descriptive aliases for the same functionality.
label_contours = find_label_contours
find_region_contours = find_label_contours
find_contours_from_labels = find_label_contours
contours_from_labels = find_label_contours
find_contours_labels = find_label_contours
find_contours_by_label = find_label_contours
find_contours_label = find_label_contours
find_label_contour = find_label_contours
label_image_to_contours = find_label_contours
labels_to_contours = find_label_contours
label_to_contours = find_label_contours
region_contours = find_label_contours
find_closed_contours = find_label_contours
fill_contours = contours_to_labels
contours_to_label_image = contours_to_labels
label_image_from_contours = contours_to_labels
rasterize_contours = contours_to_labels


__all__ = [
    'Contour',
    'LabelContours',
    'find_label_contours',
    'label_contours',
    'find_region_contours',
    'find_contours_from_labels',
    'contours_from_labels',
    'find_contours_labels',
    'find_contours_by_label',
    'find_contours_label',
    'find_label_contour',
    'label_image_to_contours',
    'labels_to_contours',
    'label_to_contours',
    'region_contours',
    'find_closed_contours',
    'contours_to_labels',
    'fill_contours',
    'contours_to_label_image',
    'label_image_from_contours',
    'rasterize_contours',
]
