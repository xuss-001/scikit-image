"""
=================
Multi-focus fusion
=================

When the depth of field is too small to capture an entire macro scene in one
shot, photographers take several images with different focus positions.
``focus_stack`` combines such aligned images while selecting the sharpest
source at each location.

This example creates a two-image focus stack from one scene. The left half is
sharp in the first image and the right half is sharp in the second image.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from skimage import data
from skimage.fusion import focus_stack

scene = data.camera().astype(float) / 255
height, width = scene.shape
middle = width // 2

left_focused = scene.copy()
right_focused = scene.copy()
left_focused[:, middle:] = ndi.gaussian_filter(scene[:, middle:], sigma=5)
right_focused[:, :middle] = ndi.gaussian_filter(scene[:, :middle], sigma=5)

images = np.stack([left_focused, right_focused])
fused, source = focus_stack(images)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for ax, image, title in zip(
    axes[:3],
    [left_focused, right_focused, fused],
    ["Sharp left", "Sharp right", "Fused"],
):
    ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.axis("off")

axes[3].imshow(source, cmap="viridis", vmin=-0.5, vmax=1.5)
axes[3].set_title("Source image index")
axes[3].axis("off")
fig.tight_layout()
plt.show()
