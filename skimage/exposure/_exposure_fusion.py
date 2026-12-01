"""Multi-exposure image fusion."""

import numpy as np
from scipy import ndimage as ndi

from .._shared.utils import _supported_float_type
from ..util import img_as_float64, img_as_ubyte, img_as_uint


def _validate_and_float(images, channel_axis):
    """Validate an exposure bracket and return float images and channel axis."""
    if isinstance(images, np.ndarray):
        if images.ndim < 3:
            raise ValueError(
                "An input array is interpreted as an exposure stack and must "
                "have at least three dimensions. Pass a sequence for "
                "grayscale images."
            )
        images = [images[index] for index in range(images.shape[0])]
    else:
        try:
            images = list(images)
        except TypeError as error:
            raise TypeError(
                "`images` must be an array or a sequence of arrays."
            ) from error

    if len(images) < 2:
        raise ValueError("At least two images with different exposures are required.")

    images = [np.asarray(image) for image in images]
    reference = images[0]
    ndim = reference.ndim

    if ndim not in (2, 3):
        raise ValueError("Each image must be a 2D grayscale or RGB image.")

    if any(image.shape != reference.shape for image in images[1:]):
        raise ValueError("All images must have the same shape.")
    if any(image.dtype != reference.dtype for image in images[1:]):
        raise ValueError("All images must have the same dtype.")
    if not np.issubdtype(reference.dtype, np.floating) and not np.issubdtype(
        reference.dtype, np.unsignedinteger
    ):
        raise TypeError("Images must have a floating point or unsigned integer dtype.")

    if channel_axis is None and ndim == 3 and reference.shape[-1] == 3:
        channel_axis = -1

    if channel_axis is None:
        if ndim != 2:
            raise ValueError(
                "A channel axis is required for RGB images; expected a final "
                "axis of length 3 for automatic detection."
            )
    else:
        if not isinstance(channel_axis, (int, np.integer)):
            raise TypeError("`channel_axis` must be an integer or None.")
        if not -ndim <= channel_axis < ndim:
            raise ValueError(
                f"`channel_axis` ({channel_axis}) is out of bounds for an "
                f"image with {ndim} dimensions."
            )
        channel_axis = int(channel_axis) % ndim
        if reference.shape[channel_axis] != 3:
            raise ValueError("Only RGB images with three channels are supported.")
        if channel_axis != ndim - 1:
            images = [np.moveaxis(image, channel_axis, -1) for image in images]

    for image in images:
        if not np.all(np.isfinite(image)):
            raise ValueError("Images must contain only finite values.")

    dtype = reference.dtype
    float_images = [np.clip(img_as_float64(image), 0.0, 1.0) for image in images]
    if channel_axis is None:
        float_images = [image[..., None] for image in float_images]
    return float_images, channel_axis, dtype, ndim


def _gaussian_pyramid(image):
    """Return a Gaussian pyramid for a channel-last float image."""
    pyramid = [image]
    while min(pyramid[-1].shape[:2]) > 1:
        smoothed = ndi.gaussian_filter(
            pyramid[-1], sigma=(1.0, 1.0, 0.0), mode='reflect'
        )
        reduced = smoothed[::2, ::2]
        if reduced.shape == pyramid[-1].shape:
            break
        pyramid.append(reduced)
    return pyramid


def _resize_spatial(image, shape):
    """Resize the spatial dimensions of a channel-last image."""
    factors = (
        shape[0] / image.shape[0],
        shape[1] / image.shape[1],
        1.0,
    )
    resized = ndi.zoom(image, factors, order=1, mode='reflect')
    if resized.shape == shape:
        return resized

    pad_width = [
        (0, max(0, target - actual))
        for target, actual in zip(shape, resized.shape)
    ]
    resized = np.pad(resized, pad_width, mode='edge')
    return resized[: shape[0], : shape[1], : shape[2]]


def _laplacian_pyramid(image):
    """Return a Laplacian pyramid whose levels reconstruct ``image``."""
    gaussian = _gaussian_pyramid(image)
    pyramid = [
        level - _resize_spatial(gaussian[index + 1], level.shape)
        for index, level in enumerate(gaussian[:-1])
    ]
    pyramid.append(gaussian[-1])
    return pyramid


def _exposure_weights(image, sigma=0.2):
    """Compute Mertens contrast, saturation, and exposure weights."""
    has_color = image.shape[-1] == 3
    if has_color:
        gray = image.mean(axis=-1)
        saturation = image.std(axis=-1)
    else:
        gray = image[..., 0]
        saturation = np.ones_like(gray)

    contrast = np.abs(ndi.laplace(gray, mode='reflect'))
    well_exposed = np.exp(-0.5 * ((image - 0.5) / sigma) ** 2)
    well_exposed = well_exposed.prod(axis=-1)

    # The small floor keeps weights positive in perfectly flat, neutral
    # regions, where all three terms can be zero.
    epsilon = np.finfo(np.float64).eps
    return (
        (contrast + epsilon)
        * (saturation + epsilon)
        * (well_exposed + epsilon)
    )


def _fuse_pyramids(images, weights):
    """Blend Laplacian image pyramids with Gaussian weight pyramids."""
    image_pyramids = [_laplacian_pyramid(image) for image in images]
    weight_pyramids = [_gaussian_pyramid(weight[..., None]) for weight in weights]

    n_levels = len(image_pyramids[0])
    fused_pyramid = []
    for level in range(n_levels):
        blended = np.zeros_like(image_pyramids[0][level])
        for image_pyramid, weight_pyramid in zip(image_pyramids, weight_pyramids):
            blended += weight_pyramid[level] * image_pyramid[level]
        fused_pyramid.append(blended)

    fused = fused_pyramid[-1]
    for level in range(n_levels - 2, -1, -1):
        fused = _resize_spatial(fused, fused_pyramid[level].shape)
        fused += fused_pyramid[level]
    return fused


def _convert_output(fused, dtype):
    """Convert a float result in [0, 1] back to the input dtype."""
    fused = np.clip(fused, 0.0, 1.0)
    if np.issubdtype(dtype, np.floating):
        return fused.astype(_supported_float_type(dtype), copy=False)
    if dtype == np.uint8:
        return img_as_ubyte(fused)
    if dtype == np.uint16:
        return img_as_uint(fused)

    info = np.iinfo(dtype)
    return np.rint(fused * info.max).astype(dtype)


def merge_exposures(images, *, channel_axis=None):
    """Fuse differently exposed, aligned images into one image.

    The images are combined with a multi-exposure fusion algorithm inspired by
    Mertens et al. [1]_. Pixel weights favor local contrast, color saturation,
    and intensities close to the middle of the display range. The weights are
    blended in a Laplacian pyramid, which reduces visible seams between regions
    taken from different exposures.

    Parameters
    ----------
    images : ndarray or sequence of ndarray
        Two or more grayscale ``(M, N)`` or RGB ``(M, N, 3)`` images. A single
        array is interpreted as a stack along its first axis. All images must
        have the same shape and dtype. Inputs are not modified.
    channel_axis : int or None, optional
        Axis of the array corresponding to color channels. If ``None``, a
        grayscale image is assumed unless the images have a final axis of
        length 3, in which case they are treated as RGB.

    Returns
    -------
    fused : ndarray
        Fused image with the same shape and dtype as the inputs. The result is
        finite and within the valid range of the dtype. Half-precision floating
        point inputs are promoted to single precision.

    Notes
    -----
    The images must already be registered and free of moving objects. This
    function does not perform alignment or deghosting.

    References
    ----------
    .. [1] K. Mertens, J. Kautz, and F. Van Reeth, "Exposure Fusion: A Simple
           and Practical Alternative to High Dynamic Range Photography,"
           Computer Graphics Forum, vol. 28, no. 1, pp. 161-171, 2009.
    """
    float_images, channel_axis, dtype, ndim = _validate_and_float(
        images, channel_axis
    )
    is_color = channel_axis is not None

    weights = np.stack(
        [
            _exposure_weights(image, sigma=0.2)
            for image in float_images
        ]
    )
    weight_sums = weights.sum(axis=0)
    weights /= weight_sums[np.newaxis, ...]

    fused = _fuse_pyramids(float_images, weights)
    if not is_color:
        fused = fused[..., 0]

    fused = _convert_output(fused, dtype)
    if is_color and channel_axis != ndim - 1:
        fused = np.moveaxis(fused, -1, channel_axis)
    return fused
