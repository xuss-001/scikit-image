"""
============================================
Extract closed contours from a label image
============================================

Label images store regions as integer values.  Converting those regions back
into editable outlines requires preserving the label value, the exterior
boundary, and any interior holes.  Regions with the same label that are not
connected must stay separate, and regions touching the image border must be
closed rather than left open.

``find_label_contours`` returns one closed exterior contour per connected
region.  Each contour is a regular ``(N, 2)`` array of ``(row, column)``
coordinates with a ``label`` attribute and a ``holes`` tuple.  The contours
can be rasterized again with ``contours_to_labels``.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps

from skimage.color import label2rgb
from skimage.measure import contours_to_labels, find_label_contours


labels = np.zeros((18, 26), dtype=np.uint8)

# Label 1: a region with an internal hole.
labels[2:10, 2:10] = 1
labels[4:8, 4:8] = 0

# Label 1 again, but disconnected and touching the top/right border.
labels[0:3, 20:26] = 1

# Label 2: adjacent to label 1 and touching the image border.
labels[2:10, 10:16] = 2
labels[0:2, 10:16] = 2

# Label 3: touches the bottom border, adjacent to nothing else.
labels[14:18, 3:16] = 3

# Label 4: sits diagonally next to label 1, so it must not be merged with it.
labels[10, 10] = 4

contours = find_label_contours(labels)
refilled = contours_to_labels(contours)

# The contours must reproduce the input exactly, including labels and holes.
np.testing.assert_array_equal(refilled, labels)

background = (1.0, 1.0, 1.0)
overlay = label2rgb(labels, bg_label=0, bg_color=background, kind='overlay')
colors = colormaps['tab20']

fig, axes = plt.subplots(1, 3, figsize=(13, 4))

axes[0].imshow(overlay)
axes[0].set_title('Input label image')

axes[1].imshow(overlay)
for contour in contours:
    color = colors(int(contour.label) % colors.N)
    row, column = contour[:, 0], contour[:, 1]
    axes[1].plot(column, row, color=color, linewidth=2)
    for hole in contour.holes:
        axes[1].plot(
            hole[:, 1], hole[:, 0], color=color, linewidth=2, linestyle='--'
        )
    axes[1].text(
        column.mean(),
        row.mean(),
        str(int(contour.label)),
        color='black',
        ha='center',
        va='center',
        fontsize=9,
        weight='bold',
    )
axes[1].set_title('Closed contours (holes dashed)')

axes[2].imshow(label2rgb(refilled, bg_label=0, bg_color=background))
axes[2].set_title('Refilled from contours')

for ax in axes:
    ax.set_axis_off()

fig.tight_layout()
plt.show()
