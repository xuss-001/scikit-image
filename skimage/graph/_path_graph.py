"""Convert two-dimensional skeleton images into path graphs."""

from typing import NamedTuple

import networkx as nx
import numpy as np


_NEIGHBOR_OFFSETS = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
)


class Path(NamedTuple):
    """A path through a skeleton.

    Attributes
    ----------
    start : int
        Identifier of the node at the start of the path.
    end : int
        Identifier of the node at the end of the path. For a closed loop,
        ``start`` and ``end`` are equal.
    pixels : ndarray of shape (N, 2)
        Coordinates of the pixels traversed by the path, including both
        endpoint pixels. For a closed loop, the first pixel is repeated at the
        end.
    """

    start: int
    end: int
    pixels: np.ndarray

    @property
    def nodes(self):
        """Identifiers of the start and end nodes."""
        return (self.start, self.end)

    @property
    def node_ids(self):
        """Identifiers of the start and end nodes."""
        return self.nodes

    @property
    def is_loop(self):
        """Whether this path starts and ends at the same node."""
        return self.start == self.end


class PathGraph:
    """A graph whose edges are pixel paths through a skeleton.

    The graph contains endpoint, junction, isolated, and loop-anchor nodes.
    Degree-two skeleton pixels are stored in the paths connecting those nodes.
    The object unpacks as ``nodes, paths`` and supports dictionary-style access
    to those attributes.

    Attributes
    ----------
    nodes : dict of int to tuple of int
        Mapping from node identifiers to ``(row, column)`` coordinates.
    node_types : dict of int to {'endpoint', 'junction', 'isolated', 'loop'}
        Classification of each node.
    paths : list of Path
        Paths connecting the nodes. Paths contain the endpoint pixels, so the
        union of all node coordinates and path pixels is the input skeleton.
    image_shape : tuple of int
        Shape of the skeleton from which the graph was created.
    """

    def __init__(self, nodes, node_types, paths, image_shape):
        self.nodes = nodes
        self.node_types = node_types
        self.paths = paths
        self.image_shape = tuple(image_shape)

    @property
    def edges(self):
        """Alias for :attr:`paths`."""
        return self.paths

    @property
    def node_kinds(self):
        """Alias for :attr:`node_types`."""
        return self.node_types

    @property
    def graph(self):
        """A NetworkX ``MultiGraph`` representation of the path graph."""
        return self.to_networkx()

    def __iter__(self):
        yield self.nodes
        yield self.paths

    def __getitem__(self, key):
        if isinstance(key, str):
            return getattr(self, key)
        return self.paths[key]

    def to_networkx(self):
        """Return a NetworkX multigraph of the path graph.

        Node attributes contain the ``coordinate`` and ``kind``. Edge
        attributes contain the traversed ``pixels`` and an ``is_loop`` flag.
        A multigraph is used so that genuinely parallel paths, including
        self-loops, are not collapsed.
        """
        graph = nx.MultiGraph()
        graph.graph["image_shape"] = self.image_shape
        for node_id, coordinate in self.nodes.items():
            graph.add_node(
                node_id,
                coordinate=coordinate,
                kind=self.node_types[node_id],
            )
        for path in self.paths:
            graph.add_edge(
                path.start,
                path.end,
                pixels=path.pixels,
                is_loop=path.is_loop,
            )
        return graph

    def reconstruct(self, shape=None):
        """Reconstruct the binary skeleton from nodes and paths.

        Parameters
        ----------
        shape : tuple of int, optional
            Shape of the output image. By default, the shape of the input
            skeleton is used.

        Returns
        -------
        skeleton : ndarray of bool
            Binary image containing every node and path pixel.
        """
        if shape is None:
            shape = self.image_shape
        skeleton = np.zeros(shape, dtype=bool)
        for coordinate in self.nodes.values():
            skeleton[coordinate] = True
        for path in self.paths:
            skeleton[path.pixels[:, 0], path.pixels[:, 1]] = True
        return skeleton


def _pixel_neighbors(mask):
    """Return filtered 8-neighbors for each foreground pixel.

    A diagonal edge is omitted when it is already represented by a two-step
    orthogonal route through a foreground pixel. This removes triangles that
    are an artifact of 8-connectivity in ordinary stair-step lines. Omitting
    these edges does not change connectivity, but it prevents paths from
    cutting corners and creating spurious tiny loops.
    """
    coordinates = np.argwhere(mask)
    index_map = np.full(mask.shape, -1, dtype=np.intp)
    index_map[mask] = np.arange(coordinates.shape[0])
    neighbor_matrix = np.full(
        (coordinates.shape[0], len(_NEIGHBOR_OFFSETS)), -1, dtype=np.intp
    )

    rows = coordinates[:, 0]
    cols = coordinates[:, 1]
    n_rows, n_cols = mask.shape
    for offset, (d_row, d_col) in enumerate(_NEIGHBOR_OFFSETS):
        neighbor_rows = rows + d_row
        neighbor_cols = cols + d_col
        in_bounds = (
            (neighbor_rows >= 0)
            & (neighbor_rows < n_rows)
            & (neighbor_cols >= 0)
            & (neighbor_cols < n_cols)
        )
        valid = np.zeros(coordinates.shape[0], dtype=bool)
        neighbors = np.full(coordinates.shape[0], -1, dtype=np.intp)
        neighbors[in_bounds] = index_map[
            neighbor_rows[in_bounds], neighbor_cols[in_bounds]
        ]
        valid[in_bounds] = neighbors[in_bounds] >= 0

        if d_row != 0 and d_col != 0:
            # The two pixels that form an orthogonal route around this
            # diagonal neighbor.
            route_1 = np.full(coordinates.shape[0], -1, dtype=np.intp)
            route_2 = np.full(coordinates.shape[0], -1, dtype=np.intp)
            route_1[valid] = index_map[neighbor_rows[valid], cols[valid]]
            route_2[valid] = index_map[rows[valid], neighbor_cols[valid]]
            valid &= (route_1 < 0) & (route_2 < 0)

        neighbor_matrix[valid, offset] = neighbors[valid]

    return [row[row >= 0] for row in neighbor_matrix]


def _find_loop_anchors(neighbors):
    """Find one node in every connected component made only of degree-2 pixels."""
    degree_two = {node for node, nbrs in enumerate(neighbors) if len(nbrs) == 2}
    visited = set()
    anchors = set()
    for start in sorted(degree_two):
        if start in visited:
            continue
        component = []
        touches_special = False
        stack = [start]
        visited.add(start)
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbor in neighbors[node]:
                if neighbor in degree_two:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
                else:
                    touches_special = True
        if not touches_special:
            anchors.add(min(component))
    return anchors


def _trace_path(start, first, neighbors, special, used_edges):
    """Trace a path from a special pixel to the next special pixel."""
    path = [start, first]
    used_edges.add((min(start, first), max(start, first)))
    previous, current = start, first
    while current not in special:
        candidates = [node for node in neighbors[current] if node != previous]
        # Degree-two pixels must have exactly one continuation.
        next_node = candidates[0]
        used_edges.add((min(current, next_node), max(current, next_node)))
        previous, current = current, next_node
        path.append(current)
    return path


def skeleton_to_path_graph(skeleton):
    """Convert a two-dimensional skeleton into a graph of paths.

    Endpoints, junctions, isolated pixels, and loops are represented by graph
    nodes. The pixels between these nodes are combined into paths in traversal
    order, so that a path can be selected or edited as a single branch. The
    union of all node coordinates and path pixels is exactly the foreground of
    ``skeleton``.

    Junctions are kept as distinct nodes even when they are adjacent. Every
    skeleton connection is traced only once, so junction neighborhoods do not
    produce duplicate reverse branches. A connected loop without endpoints is
    represented by one arbitrary node and a path whose start and end nodes are
    the same. Isolated foreground pixels produce isolated nodes without paths.

    Parameters
    ----------
    skeleton : array of shape (M, N)
        A two-dimensional skeleton image. Nonzero values are treated as
        foreground. The input is not modified.

    Returns
    -------
    path_graph : PathGraph
        A path graph with ``nodes`` mapping node identifiers to coordinates,
        ``node_types`` containing their classifications, and ``paths``
        containing the ordered skeleton pixels and the two connected nodes.
        The result can also be unpacked as ``nodes, paths``.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.graph import skeleton_to_path_graph
    >>> skeleton = np.zeros((5, 5), dtype=bool)
    >>> skeleton[2, 1:4] = True
    >>> path_graph = skeleton_to_path_graph(skeleton)
    >>> path_graph.nodes
    {0: (2, 1), 1: (2, 3)}
    >>> len(path_graph.paths)
    1
    >>> path_graph.paths[0].pixels.tolist()
    [[2, 1], [2, 2], [2, 3]]

    See Also
    --------
    skimage.graph.pixel_graph
    skimage.morphology.skeletonize
    """
    skeleton = np.asarray(skeleton)
    if skeleton.ndim != 2:
        raise ValueError(
            f"Only 2D skeletons are supported, got a {skeleton.ndim}D array."
        )

    mask = skeleton != 0
    coordinates = np.argwhere(mask)
    neighbors = _pixel_neighbors(mask)

    node_types = {}
    for index, pixel_neighbors in enumerate(neighbors):
        degree = len(pixel_neighbors)
        if degree == 0:
            node_types[index] = "isolated"
        elif degree == 1:
            node_types[index] = "endpoint"
        elif degree > 2:
            node_types[index] = "junction"

    for anchor in _find_loop_anchors(neighbors):
        node_types[anchor] = "loop"

    special = set(node_types)
    sorted_nodes = sorted(special)
    node_ids = {index: node_id for node_id, index in enumerate(sorted_nodes)}
    nodes = {
        node_ids[index]: tuple(coordinates[index].tolist()) for index in sorted_nodes
    }
    nodes_by_id = {
        node_id: node_types[index] for index, node_id in node_ids.items()
    }

    paths = []
    used_edges = set()
    for index in sorted_nodes:
        for neighbor in neighbors[index]:
            edge = (min(index, neighbor), max(index, neighbor))
            if edge in used_edges:
                continue
            path_indices = _trace_path(
                index, neighbor, neighbors, special, used_edges
            )
            pixels = coordinates[path_indices]
            paths.append(
                Path(
                    start=node_ids[path_indices[0]],
                    end=node_ids[path_indices[-1]],
                    pixels=pixels,
                )
            )

    return PathGraph(nodes, nodes_by_id, paths, mask.shape)


skeleton_to_graph = skeleton_to_path_graph


__all__ = [
    "Path",
    "PathGraph",
    "skeleton_to_path_graph",
    "skeleton_to_graph",
]
