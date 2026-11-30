"""
=========================================================
Masked subpixel registration with partially valid images
=========================================================

When aligning a burst of photographs, a moving foreground object or a
cropped field of view can invalidate parts of each frame. Masked normalized
cross-correlation [1]_ can ignore those regions, and the masked estimate can
be refined to subpixel precision.

In this example the moving image is offset by a known fractional translation
and contains a local occlusion. Pixels outside the valid region are filled
with NaN. The invalid values do not participate in the estimate.

The returned shift is the translation to apply to the moving image to align
it with the reference image. Its magnitude is the alignment distance and its
sign gives the direction along each axis.

.. [1] D. Padfield, "Masked object registration in the Fourier domain"
       IEEE Transactions on Image Processing (2012).
       :DOI:`10.1109/TIP.2011.2181402`
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.fft import fftn, ifftn

from skimage import data
from skimage.registration import phase_cross_correlation


reference = data.camera().astype(float)
shape = reference.shape

# The moving image is offset by a non-integer number of pixels.
known_offset = (-12.4, 7.32)
moving = np.real(ifftn(ndi.fourier_shift(fftn(reference), known_offset)))

# Edge cropping removes part of the reference field of view.
reference_mask = np.ones(shape, dtype=bool)
reference_mask[:24] = False
reference_mask[:, -24:] = False

# The same edge crop travels with the moving scene, and a foreground object
# additionally occludes part of the moving image.
moving_mask = ndi.shift(
    reference_mask.astype(float), known_offset, order=0, mode='constant', cval=0
) > 0.5
moving_mask[220:360, 120:300] = False

# Assign an arbitrary fill value to every invalid pixel. It is ignored.
fill_value = np.nan
reference[~reference_mask] = fill_value
moving[~moving_mask] = fill_value

integer_shift, _, _ = phase_cross_correlation(
    reference, moving, reference_mask=reference_mask, moving_mask=moving_mask
)
subpixel_shift, _, _ = phase_cross_correlation(
    reference,
    moving,
    reference_mask=reference_mask,
    moving_mask=moving_mask,
    upsample_factor=100,
)

expected_shift = -np.array(known_offset)
distance = np.linalg.norm(subpixel_shift)
direction = subpixel_shift / distance

print(f'Known alignment shift (row, col):         {expected_shift}')
print(f'Integer masked shift (row, col):          {integer_shift}')
print(f'Subpixel masked shift (row, col):         {subpixel_shift}')
print(f'Subpixel error (row, col):                {subpixel_shift - expected_shift}')
print(f'Alignment direction (unit vector):        {direction}')
print(f'Alignment distance:                       {distance:.3f} px')


def shifted_overlap(moving_mask, shift):
    moved_mask = ndi.shift(
        moving_mask.astype(float), shift, order=0, mode='constant', cval=0
    ) > 0.5
    return np.count_nonzero(reference_mask & moved_mask)


before = np.count_nonzero(reference_mask & moving_mask)
after_integer = shifted_overlap(moving_mask, integer_shift)
after_subpixel = shifted_overlap(moving_mask, subpixel_shift)

print(f'Valid overlap before correction:          {before} px')
print(f'Valid overlap after integer correction:   {after_integer} px')
print(f'Valid overlap after subpixel correction:  {after_subpixel} px')


fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(np.ma.masked_invalid(reference), cmap='gray')
axes[0].set_title('Reference (invalid = NaN)')
axes[0].set_axis_off()

axes[1].imshow(np.ma.masked_invalid(moving), cmap='gray')
axes[1].set_title('Moving (occluded)')
axes[1].set_axis_off()

corrected_mask = ndi.shift(
    moving_mask.astype(float), subpixel_shift, order=0, mode='constant', cval=0
) > 0.5
overlap = reference_mask & corrected_mask
axes[2].imshow(overlap, cmap='gray')
axes[2].set_title('Valid overlap after correction')
axes[2].set_axis_off()

fig.tight_layout()
plt.show()

##################################################
# If the two images have no usable common content, the estimate is not
# reliable. In that case a ``ValueError`` is raised rather than returning an
# arbitrary translation.

try:
    phase_cross_correlation(
        reference,
        moving,
        reference_mask=reference_mask,
        moving_mask=np.zeros(shape, dtype=bool),
        upsample_factor=100,
    )
except ValueError as error:
    print(f'Cannot reliably estimate the shift: {error}')
