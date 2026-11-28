"""
=================================================
Correct lens distortion with camera calibration
=================================================

Wide-angle lenses bend straight lines near the image border, so a projective
transform cannot rectify the whole image. When the camera intrinsics and lens
distortion coefficients are known, :class:`skimage.transform.LensDistortionTransform`
can model the distortion directly and warp the image back to an ideal pinhole
camera.

The example uses a synthetic grid so that the distortion and its correction are
easy to see. It also reports the coordinate round-trip error and the residual
error of restored straight lines.
"""

import matplotlib.pyplot as plt
import numpy as np

import skimage as ski


height, width = 300, 400
grid = np.ones((height, width))
grid[::20, :] = 0
grid[:, ::20] = 0

# Calibration parameters follow the usual (x, y) image-coordinate convention:
# focal length in pixels, principal point in pixels, three radial coefficients,
# and two tangential coefficients.
lens = ski.transform.LensDistortionTransform(
    focal_length=300,
    principal_point=(width / 2, height / 2),
    radial_distortion=(-0.18, 0.01, 0.0),
    tangential_distortion=(0.001, -0.001),
)

# ``warp`` expects a map from output coordinates to input coordinates. Thus
# ``lens.inverse`` adds distortion to the ideal grid, while ``lens`` corrects
# the observed distorted grid.
distorted = ski.transform.warp(grid, lens.inverse, order=1, cval=1)
corrected = ski.transform.warp(distorted, lens, order=1, cval=1)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
for ax, image, title in zip(
    axes,
    (grid, distorted, corrected),
    ('Ideal grid', 'Observed with lens distortion', 'Corrected with calibration'),
):
    ax.imshow(image, cmap='gray', vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_axis_off()


# Check point-coordinate round trips over the image.
x, y = np.meshgrid(np.linspace(0, width - 1, 21), np.linspace(0, height - 1, 16))
points = np.column_stack([x.ravel(), y.ravel()])
restored_points = lens.inverse(lens(points))
valid = np.all(np.isfinite(restored_points), axis=1)
roundtrip_error = np.max(np.abs(restored_points[valid] - points[valid]))


# Check that a straight line, after distortion and correction, is straight.
t = np.linspace(0, 1, 200)
line = np.column_stack(
    [
        40 + 320 * t,
        height / 2 + 80 * (2 * t - 1),
    ]
)
restored_line = lens.inverse(lens(line))
centered_line = restored_line - restored_line.mean(axis=0)
_, _, vh = np.linalg.svd(centered_line, full_matrices=False)
line_error = np.max(np.abs(centered_line @ vh[-1]))

print(f'valid round-trip points: {valid.sum()} / {len(points)}')
print(f'max coordinate round-trip error: {roundtrip_error:.3e} pixels')
print(f'max restored-line residual: {line_error:.3e} pixels')

plt.show()
