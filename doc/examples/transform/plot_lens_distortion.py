"""
=========================================
Correct lens distortion using calibration
=========================================

Wide-angle lenses bend straight lines, and a projective transformation cannot
remove that curvature. If the camera intrinsics and lens distortion
coefficients are known, :class:`skimage.transform.LensDistortionTransform`
can model the distortion and correct both images and point coordinates.

The example uses the Brown-Conrady model with focal length, principal point,
three radial coefficients, and two tangential coefficients. The forward
transform maps ideal coordinates to distorted coordinates. Therefore, a
distorted image is corrected with ``warp(distorted, lens_transform)`` because
``warp`` expects a map from output coordinates to input coordinates.
"""

import matplotlib.pyplot as plt
import numpy as np

import skimage as ski


height, width = 480, 640
lens_transform = ski.transform.LensDistortionTransform(
    focal_length=(510.0, 510.0),
    principal_point=((width - 1) / 2, (height - 1) / 2),
    radial_distortion=(0.08, -0.015, 0.001),
    tangential_distortion=(0.0007, -0.0004),
)


# Create a regular grid. The grid lines are the straight features that should
# be restored by the calibration-based correction.
ideal = np.zeros((height, width))
spacing = 40
ideal[::spacing, :] = 1
ideal[:, ::spacing] = 1

# ``lens_transform.inverse`` maps distorted output pixels back to ideal input
# pixels, which is the direction required to synthesize a distorted image.
distorted = ski.transform.warp(
    ideal, lens_transform.inverse, order=1, cval=0, preserve_range=True
)
corrected = ski.transform.warp(
    distorted, lens_transform, order=1, cval=0, preserve_range=True
)


def maximum_bow(coords):
    """Maximum distance of a sampled line from the line through its ends."""
    direction = coords[-1] - coords[0]
    relative = coords - coords[0]
    cross = direction[0] * relative[:, 1] - direction[1] * relative[:, 0]
    return np.max(np.abs(cross) / np.linalg.norm(direction))


ideal_line = np.column_stack(
    (np.linspace(60.0, 580.0, 200), np.full(200, 140.0))
)
distorted_line = lens_transform(ideal_line)
restored_line, valid = lens_transform.undistort(
    distorted_line, return_valid=True
)

line_roundtrip_error = np.max(
    np.linalg.norm(restored_line[valid] - ideal_line[valid], axis=1)
)
coordinate_roundtrip_error = np.max(
    np.linalg.norm(
        lens_transform.undistort(lens_transform(ideal_line)) - ideal_line,
        axis=1,
    )
)

print(f'Maximum bow before correction: {maximum_bow(distorted_line):.3f} px')
print(f'Maximum bow after correction:  {maximum_bow(restored_line):.3f} px')
print(f'Straight-line round-trip error: {line_roundtrip_error:.3e} px')
print(f'Coordinate round-trip error:    {coordinate_roundtrip_error:.3e} px')


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, image, title in zip(
    axes,
    (ideal, distorted, corrected),
    ('Ideal grid', 'Distorted grid', 'Calibration-based correction'),
):
    ax.imshow(image, cmap='gray', extent=(0, width, height, 0))
    ax.set_title(title)
    ax.set_axis_off()

axes[0].plot(ideal_line[:, 0], ideal_line[:, 1], color='tab:red', lw=2)
axes[1].plot(
    distorted_line[:, 0], distorted_line[:, 1], color='tab:red', lw=2
)
axes[2].plot(
    restored_line[:, 0], restored_line[:, 1], color='tab:red', lw=2
)
fig.tight_layout()
plt.show()
