"""
==========================
Convert a skeleton to paths
==========================

Skeleton images are useful for representing thin structures, but they are
still collections of pixels.  :func:`skimage.graph.skeleton_to_path_graph`
groups those pixels into paths between endpoints and junctions.  The resulting
paths can be selected and edited as complete branches, while the connectivity
between them is preserved.

This example contains a bifurcation, a four-way crossing, and an independent
closed loop.  The same function also preserves isolated skeleton pixels as
isolated graph nodes.
"""

import matplotlib.pyplot as plt
import numpy as np

import skimage as ski


skeleton = np.zeros((80, 120), dtype=bool)

# A bifurcation on the left, followed by a four-way crossing in the middle.
rr, cc = ski.draw.line(40, 25, 40, 100)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(40, 25, 12, 12)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(40, 25, 68, 12)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(10, 60, 70, 60)
skeleton[rr, cc] = True

# A closed rectangle with no endpoints.
rr, cc = ski.draw.line(52, 82, 52, 112)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(72, 82, 72, 112)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(52, 82, 72, 82)
skeleton[rr, cc] = True
rr, cc = ski.draw.line(52, 112, 72, 112)
skeleton[rr, cc] = True

# An isolated pixel must not disappear from the path graph.
skeleton[8, 105] = True

path_graph = ski.graph.skeleton_to_path_graph(skeleton)

###############################################################################
# Plot every path in a different color.  Endpoints, junctions, loop anchors,
# and isolated pixels use different markers.

node_styles = {
    'endpoint': ('o', 'tab:blue'),
    'junction': ('s', 'tab:red'),
    'loop': ('*', 'tab:green'),
    'isolated': ('x', 'tab:purple'),
}

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax in axes:
    ax.imshow(skeleton, cmap='gray_r')
    ax.set_axis_off()

colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
for color, path in zip(colors, path_graph.paths):
    row, col = path.pixels.T
    axes[0].plot(col, row, color=color, linewidth=2)

for kind, (marker, color) in node_styles.items():
    nodes = [
        node
        for node, node_kind in path_graph.node_types.items()
        if node_kind == kind
    ]
    if not nodes:
        continue
    coordinates = np.asarray([path_graph.nodes[node] for node in nodes])
    axes[0].scatter(
        coordinates[:, 1],
        coordinates[:, 0],
        marker=marker,
        color=color,
        s=70,
        label=kind,
        zorder=3,
    )

axes[0].legend(loc='upper right')
axes[0].set_title('Paths and nodes')
axes[1].imshow(path_graph.reconstruct(), cmap='gray_r')
axes[1].set_title('Reconstructed skeleton')

###############################################################################
# The union of nodes and paths exactly reproduces the input.  The NetworkX
# view can be used to inspect the branch connectivity.

np.testing.assert_array_equal(path_graph.reconstruct(), skeleton)
graph = path_graph.to_networkx()
print(f'{len(path_graph.paths)} paths connect {len(path_graph.nodes)} nodes')
print(f'NetworkX graph has {graph.number_of_edges()} edges')

plt.tight_layout()
plt.show()
