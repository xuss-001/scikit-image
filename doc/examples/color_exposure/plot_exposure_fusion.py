"""
=====================
Multi-exposure fusion
=====================

When a scene contains both a dark interior and a bright window, a single
exposure cannot capture detail everywhere. Multi-exposure fusion combines an
exposure bracket into a single display-ready image, selecting locally
well-exposed content instead of simply averaging the captures.

This example builds three aligned exposures of a synthetic high-dynamic-range
scene from scikit-image photographs, compares them with a direct average, and
fuses them using :func:`skimage.exposure.merge_exposures`.
"""

import matplotlib.pyplot as plt
import numpy as np

from skimage import data, exposure, img_as_float, img_as_ubyte
from skimage.transform import resize


def resize_rgb(image, shape):
    return np.stack(
        [resize(image[..., channel], shape) for channel in range(3)], axis=-1
    )


height, width = 360, 640
indoor = resize_rgb(img_as_float(data.coffee()), (height, width))
outdoor = resize_rgb(img_as_float(data.chelsea()), (250, 230))

# Construct scene radiance with values beyond the display range in the
# window, and small values in the room.
radiance = 0.001 + 0.05 * indoor
radiance[..., 0] *= 1.08
radiance[..., 1] *= 0.95
radiance[..., 2] *= 0.82

y0, y1, x0, x1 = 50, 300, 380, 610
radiance[y0 - 12 : y1 + 12, x0 - 12 : x1 + 12] = 0.12
radiance[y0:y1, x0:x1] = 0.30 + 2.2 * outdoor
radiance[y0:y1, x0 + 104 : x0 + 116] = 0.13
radiance[y0 + 114 : y0 + 126, x0:x1] = 0.13

# Add a dark, colored object with visible texture in the room.
gradient = np.linspace(0, 1, 80)[None, :, None]
radiance[250:330, 40:120] = 0.012 + 0.018 * gradient
radiance[250:330, 40:120, 0] *= 1.8
radiance[250:330, 40:120, 1] *= 0.7

rng = np.random.default_rng(7)
exposures = []
for factor in (0.25, 2.0, 16.0):
    captured = np.clip(radiance * factor, 0, 1)
    captured += rng.normal(0, 0.002, captured.shape)
    exposures.append(img_as_ubyte(np.clip(captured, 0, 1)))

average = img_as_ubyte(np.mean([img_as_float(image) for image in exposures], axis=0))
fused = exposure.merge_exposures(exposures, channel_axis=-1)


def clipped_fraction(image):
    return np.mean(np.any(img_as_float(image) >= 0.995, axis=-1))


images = exposures + [average, fused]
titles = ['Dark exposure', 'Mid exposure', 'Bright exposure', 'Direct average', 'Fused']

for title, image in zip(titles, images):
    print(f'{title:>14}: {clipped_fraction(image):.2%} of pixels clipped')

fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
for title, image, ax in zip(titles, images, axes.flat):
    ax.imshow(image)
    ax.set_title(f'{title}\nclipped: {clipped_fraction(image):.1%}')
    ax.set_axis_off()
axes.flat[-1].set_axis_off()

plt.tight_layout()
plt.show()
