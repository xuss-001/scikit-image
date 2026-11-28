"""Multi-focus image fusion."""

import numpy as np
from scipy import ndimage as ndi


def _normalize_axis_index(axis, ndim):
    axis = int(axis)
    if not -ndim <= axis < ndim:
        raise np.exceptions.AxisError(axis, ndim)
    return axis % ndim


def _prepare_stack(images, channel_axis):
    """Return a stack with color channels last and the output channel axis."""
    if isinstance(images, np.ndarray):
        stack = np.asarray(images)
        if channel_axis is not None:
            channel_axis = _normalize_axis_index(channel_axis, stack.ndim)
            if channel_axis == 0:
                raise ValueError(
                    "The first axis is reserved for the image stack, so it "
                    "cannot be used as the channel axis."
                )
            channel_axis -= 1
    else:
        try:
            arrays = [np.asarray(image) for image in images]
        except TypeError as exc:
            raise TypeError(
                "`images` must be an array or a sequence of images."
            ) from exc
        if not arrays:
            raise ValueError("`images` must contain at least one image.")
        if any(array.shape != arrays[0].shape for array in arrays):
            raise ValueError("All images must have the same shape.")
        stack = np.stack(arrays, axis=0)

    if stack.ndim not in (3, 4):
        raise ValueError(
            "`images` must contain 2-D grayscale images or 3-D color images."
        )
    if any(size == 0 for size in stack.shape):
        raise ValueError("Images must have non-zero dimensions.")
    if np.iscomplexobj(stack) or not (
        np.issubdtype(stack.dtype, np.number)
        or np.issubdtype(stack.dtype, np.bool_)
    ):
        raise TypeError("Images must contain real, numeric values.")
    if not np.all(np.isfinite(stack)):
        raise ValueError("Images must contain only finite values.")

    if stack.ndim == 4:
        if channel_axis is None:
            channel_axis = stack.ndim - 2
        else:
            channel_axis = _normalize_axis_index(channel_axis, stack.ndim - 1)
        output_channel_axis = channel_axis
        stack = np.moveaxis(stack, channel_axis + 1, -1)
    else:
        if channel_axis is not None:
            raise ValueError(
                "`channel_axis` is only valid when images have color channels."
            )
        output_channel_axis = None

    return stack, output_channel_axis


def _focus_measure(stack, sigma):
    """Compute a local, scale-independent sharpness measure for each image."""
    work = stack.astype(np.float64, copy=False)
    scale = np.max(np.abs(work))
    if scale == 0:
        scale = 1.0
    normalized = work / scale

    if normalized.ndim == 4:
        normalized = normalized.mean(axis=-1)

    laplacian = ndi.laplace(normalized, mode="nearest")
    energy = laplacian * laplacian
    if sigma > 0:
        return ndi.gaussian_filter(energy, sigma=sigma, mode="nearest")
    return energy


def _source_labels(focus):
    """Assign each pixel to one source, with deterministic flat-region ties."""
    labels = np.argmax(focus, axis=0)
    peak = np.max(focus, axis=0)
    global_peak = np.max(peak)
    flat_threshold = max(global_peak * 1e-12, np.finfo(np.float64).tiny)
    labels[peak <= flat_threshold] = 0
    return labels


def _blend_masks(labels, n_images, seam_smoothing):
    """Create feathered masks that blend only near source-label boundaries."""
    source_indices = np.arange(n_images)[:, np.newaxis, np.newaxis]
    masks = (labels[np.newaxis, ...] == source_indices).astype(np.float64)
    if seam_smoothing == 0:
        return masks

    masks = ndi.gaussian_filter(
        masks,
        sigma=(0, seam_smoothing, seam_smoothing),
        mode="nearest",
    )
    mask_sum = np.sum(masks, axis=0)
    empty = mask_sum <= np.finfo(np.float64).tiny
    if np.any(empty):
        masks[:, empty] = 1.0 / n_images
        mask_sum = np.sum(masks, axis=0)
    masks /= mask_sum[np.newaxis, ...]
    return masks


def _restore_dtype(fused, dtype):
    """Convert a real-valued fused image back to the input dtype."""
    if np.issubdtype(dtype, np.bool_):
        return fused >= 0.5
    if np.issubdtype(dtype, np.integer):
        limits = np.iinfo(dtype)
        fused = np.clip(fused, limits.min, limits.max)
        return np.rint(fused).astype(dtype)
    return fused.astype(dtype, copy=False)


def focus_stack(
    images,
    channel_axis=None,
    *,
    sigma=2.0,
    seam_smoothing=1.0,
):
    """Combine a stack of differently focused images into one sharp image.

    The input images are assumed to be aligned and to have identical spatial
    dimensions. For every pixel, the image with the strongest local
    high-frequency content is selected. Source masks are feathered only near
    selection boundaries, which avoids hard seams while keeping the interior
    of each selected region unchanged.

    Parameters
    ----------
    images : array-like, shape (n_images, M, N[, C]) or sequence of arrays
        Input image stack. The first axis indexes the focus position. A
        four-dimensional array is interpreted as a stack of multichannel
        images.
    channel_axis : int, optional
        Axis of the input array containing color channels. If `images` is a
        sequence, this axis refers to each individual image. If None, 2-D
        inputs are treated as grayscale and 3-D inputs are treated as RGB or
        multichannel images with channels on the last axis.
    sigma : float, optional
        Standard deviation of the Gaussian window used to pool local
        sharpness. Larger values favor larger focused regions.
    seam_smoothing : float, optional
        Standard deviation of the Gaussian feathering applied at boundaries
        between selected source images. Set to 0 to disable feathering.

    Returns
    -------
    fused : ndarray
        The fused image. Its shape and dtype match those of an individual
        input image.
    source : ndarray of int, shape (M, N)
        Index of the input image selected at each pixel. Flat regions, where
        no input has measurable texture, are assigned to the first image.

    Notes
    -----
    The input array is never modified. Integer and floating-point inputs are
    supported. For flat image regions, the output is deterministic and
    remains finite even when no focus cue is available.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.fusion import focus_stack
    >>> sharp = np.zeros((16, 16))
    >>> sharp[:, 8:] = np.indices((16, 8))[0] % 2
    >>> blurry_left = np.zeros_like(sharp)
    >>> images = np.stack([sharp, blurry_left])
    >>> fused, source = focus_stack(images)
    >>> fused.shape
    (16, 16)
    >>> source.shape
    (16, 16)
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("`sigma` must be a finite, non-negative number.")
    if not np.isfinite(seam_smoothing) or seam_smoothing < 0:
        raise ValueError(
            "`seam_smoothing` must be a finite, non-negative number."
        )

    stack, output_channel_axis = _prepare_stack(images, channel_axis)
    focus = _focus_measure(stack, sigma)
    source = _source_labels(focus)
    masks = _blend_masks(source, stack.shape[0], seam_smoothing)

    work = stack.astype(np.float64, copy=False)
    if output_channel_axis is not None:
        fused = np.sum(masks[..., np.newaxis] * work, axis=0)
        if output_channel_axis != fused.ndim - 1:
            fused = np.moveaxis(fused, -1, output_channel_axis)
    else:
        fused = np.sum(masks * work, axis=0)

    return _restore_dtype(fused, stack.dtype), source


multifocus_fusion = focus_stack
fuse_images = focus_stack
