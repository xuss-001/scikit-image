"""
============================
Skeleton graph of a skeleton
============================

A skeleton computed by :func:`~skimage.morphology.skeletonize` is an image of
individual pixels. To select and edit a whole branch, it is more convenient to
organize the skeleton into a *path graph*: endpoints and junctions become
nodes, and the pixels between two nodes are grouped, in traversal order, into
paths that keep the connectivity of the graph.

:func:`~skimage.morphology.skeleton_graph` performs this conversion. It

- merges the several touching pixels that a junction can occupy into a single
  node, so a branch is represented only once instead of being split into many
  short pieces,
- keeps closed loops, including isolated rings that contain no endpoint, and
- preserves isolated pixels instead of silently dropping them.

The returned :class:`~skimage.morphology.SkeletonGraph` maps every path and
node back to the coordinates of the input skeleton, and the input image is
never modified.
"""

import matplotlib.pyplot as plt
import numpy as np

from skimage.morphology import skeleton_graph, skeletonize


# Build a synthetic shape combining the interesting situations: a closed ring
# with the branch that leaves it (skeletonized, so the junctions are realistic),
# a fork at the end of the branch, and a fully isolated pixel.
image = np.zeros((30, 40), dtype=bool)
image[3:15, 3:15] = True
image[6:12, 6:12] = False          # inner hole -> the ring
image[8:10, 15:22] = True          # branch leaving the ring
ring_skeleton = skeletonize(image)

# Axis-aligned fork connected to the end of the ring branch.
fork = np.zeros_like(image)
fork[9, 21:27] = True              # trunk up to the fork point
fork[4:10, 26] = True              # upper arm
fork[9:15, 26] = True              # lower arm
fork[25, 34] = True                # isolated pixel

skeleton = ring_skeleton | fork

graph = skeleton_graph(skeleton)

fig, ax = plt.subplots(figsize=(8, 5))
ax.imshow(skeleton, cmap="gray_r")
ax.set_axis_off()

# Draw every path with a distinct color. Closed paths (whose two edge
# endpoints coincide) are drawn thicker to highlight the preserved loop.
cmap = plt.get_cmap("tab10")
for path_id, path in enumerate(graph.paths):
    edge = graph.edges[path_id]
    is_closed = edge[0] == edge[1]
    ax.plot(
        path[:, 1],
        path[:, 0],
        "-o",
        color=cmap(path_id % 10),
        lw=3 if is_closed else 2,
        ms=3,
        alpha=0.9,
        label=f"path {path_id}",
    )

# Mark the nodes, using a different marker and color for every node type.
markers = {"endpoint": "v", "junction": "s", "isolated": "D"}
colors = {"endpoint": "tab:green", "junction": "tab:red", "isolated": "tab:purple"}
for node_id, node_type in enumerate(graph.node_types):
    row, col = graph.node_coords[node_id]
    ax.scatter(
        col,
        row,
        marker=markers[str(node_type)],
        s=160,
        facecolor="none",
        edgecolor=colors[str(node_type)],
        linewidth=2,
        zorder=5,
    )

ax.set_title("Skeleton paths (colored) and endpoint/junction/isolated nodes")
ax.legend(loc="lower left", fontsize=8, ncol=2)

###############################################################################
# The graph object exposes the connectivity between paths. Each row of
# ``edges`` gives the two node ids joined by the corresponding entry of
# ``paths``; an isolated ring is marked by ``(-1, -1)`` and a loop attached to
# a junction has the same node id on both sides.

print("node types:", graph.node_types.tolist())
print("node coordinates:")
for node_id, coord in enumerate(graph.node_coords):
    print(f"  node {node_id} ({graph.node_types[node_id]}): {coord.tolist()}")
print("edges (node ids joined by each path):")
for path_id, edge in enumerate(graph.edges):
    print(f"  path {path_id}: {edge.tolist()}")

###############################################################################
# Nodes and paths together cover the skeleton exactly: reconstructing an
# image from them gives back the input skeleton, pixel for pixel.

reconstructed = np.zeros(skeleton.shape, dtype=bool)
reconstructed[graph.node_labels >= 0] = True
for path in graph.paths:
    reconstructed[path[:, 0], path[:, 1]] = True
print("reconstruction matches the skeleton:", np.array_equal(reconstructed, skeleton))

plt.show()
