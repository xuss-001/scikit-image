"""
Organize a 2D skeleton into a graph of paths between nodes.

The graph representation identifies endpoints and junctions of a skeleton and
groups the remaining pixels into ordered paths that connect them. Closed
loops without endpoints are preserved as paths that start and end on the same
node (or on themselves for isolated rings).
"""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from .._shared.utils import check_nD

__all__ = ["SkeletonGraph", "skeleton_graph"]


@dataclass(frozen=True)
class SkeletonGraph:
    """Graph of the paths that make up a 2D skeleton.

    Every skeleton pixel belongs either to a node (an endpoint, a junction or
    an isolated pixel) or to exactly one path. Junctions made of several
    touching pixels are merged into a single node, so each branch between two
    nodes is represented once instead of being split into many short pieces.

    Attributes
    ----------
    paths : list of (K, 2) ndarray of intp
        Ordered ``(row, column)`` coordinates of the pixels of each path,
        starting and ending on a node. A closed loop is also stored as a path;
        for it the first pixel is repeated at the end. A node-to-node path
        includes the two endpoint node pixels, while a node that does not
        connect to any path (an isolated pixel) is represented only through
        ``node_coords`` and ``node_types``.
    node_coords : (N, 2) ndarray of intp
        ``(row, column)`` coordinate of one representative pixel for each of
        the ``N`` nodes. All pixels of a multi-pixel junction share one node
        id and are listed in full in ``node_labels``.
    node_types : (N,) ndarray of ``<U8``
        Type of each node, one of ``"endpoint"``, ``"junction"`` or
        ``"isolated"``.
    edges : (E, 2) ndarray of intp
        Ids of the two nodes joined by each path. ``paths[i]`` connects
        ``edges[i, 0]`` and ``edges[i, 1]``. A closed loop attached to a
        junction has identical node ids on both sides, while an isolated ring
        without any node is marked with ``(-1, -1)``.
    node_labels : (M, N) ndarray of intp
        Label image, of the same shape as the input skeleton, that maps every
        node pixel to its node id (``0`` to ``N - 1``). Non-node pixels and the
        background are labeled ``-1``.
    Notes
    -----
    The union of ``node_labels == k`` for all ``k`` and of the coordinates in
    ``paths`` (with the duplicated first pixel of closed loops counted once)
    reconstructs the input skeleton exactly, and no other pixel is covered.

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.morphology import skeleton_graph
    >>> skeleton = np.zeros((5, 5), dtype=bool)
    >>> skeleton[2, 1:4] = True  # a short horizontal branch
    >>> skeleton[1:4, 2] = True  # crossing it vertically
    >>> graph = skeleton_graph(skeleton)
    >>> graph.node_types.tolist()
    ['junction']
    >>> graph.node_coords.tolist()
    [[1, 2]]
    >>> graph.edges.tolist()
    []
    >>> np.count_nonzero(graph.node_labels == 0)  # cluster pixels of the node
    5
    """

    paths: list
    node_coords: np.ndarray
    node_types: np.ndarray
    edges: np.ndarray
    node_labels: np.ndarray

    def __post_init__(self):
        object.__setattr__(
            self, "node_coords", np.asarray(self.node_coords, dtype=np.intp)
        )
        object.__setattr__(
            self, "node_types", np.asarray(self.node_types, dtype="<U8")
        )
        object.__setattr__(
            self,
            "edges",
            np.asarray(self.edges, dtype=np.intp).reshape(-1, 2),
        )
        object.__setattr__(
            self,
            "node_labels",
            np.asarray(self.node_labels, dtype=np.intp),
        )


def skeleton_graph(skeleton):
    """Organize a 2D skeleton into a graph of paths between nodes.

    Endpoints (pixels with a single 8-connected neighbor) and junctions
    (pixels with more than two neighbors) are detected and used as graph
    nodes. Touching junction pixels are merged into one node. The remaining
    pixels are walked in order and grouped into paths that connect two nodes.
    Closed loops that contain no endpoint are kept as well, including
    isolated rings and isolated single pixels.

    The input image is never modified.

    Parameters
    ----------
    skeleton : (M, N) ndarray of bool
        A 2D binary skeleton, e.g. the output of
        :func:`~skimage.morphology.skeletonize`. Zero values are background
        and nonzero values are skeleton pixels.

    Returns
    -------
    graph : :class:`SkeletonGraph`
        The paths, nodes, connectivity edges and node label image. See
        :class:`SkeletonGraph` for details.

    See Also
    --------
    skeletonize

    References
    ----------
    .. [1] Nunez-Iglesias, J., Blanch, A. J., Looker, O., Dixon, M. W. and
           Tilley, L. (2018). A new Python library to analyse skeleton images
           confirms two separate pathways for daughter cell emergence in a
           malaria parasite. PeerJ Computer Science 4:e184.
           :DOI:`10.7717/peerj-cs.184`

    Examples
    --------
    >>> import numpy as np
    >>> from skimage.morphology import skeleton_graph
    >>> skeleton = np.zeros((3, 7), dtype=bool)
    >>> skeleton[1, :] = True  # a simple line, two endpoints, one path
    >>> graph = skeleton_graph(skeleton)
    >>> graph.node_types.tolist()
    ['endpoint', 'endpoint']
    >>> len(graph.paths)
    1
    >>> graph.paths[0].tolist()
    [[1, 0], [1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6]]
    """
    check_nD(skeleton, 2, "skeleton")
    skel = np.asarray(skeleton, dtype=bool)

    if not skel.any():
        empty_labels = -np.ones(skel.shape, dtype=np.intp)
        return SkeletonGraph(
            paths=[],
            node_coords=np.empty((0, 2), dtype=np.intp),
            node_types=np.empty(0, dtype="<U8"),
            edges=np.empty((0, 2), dtype=np.intp),
            node_labels=empty_labels,
        )

    # Degree in the 8-connected neighborhood; the center is excluded.
    footprint = np.ones((3, 3), dtype=np.uint8)
    footprint[1, 1] = 0
    neighbor_count = ndi.convolve(
        skel.view(np.uint8), footprint, mode="constant", cval=0
    )

    endpoint = skel & (neighbor_count == 1)
    isolated = skel & (neighbor_count == 0)
    junction = skel & (neighbor_count > 2)

    # Merge all 8-connected junction pixels into a single node per cluster.
    junction_labels, n_junction = ndi.label(junction, structure=footprint)

    # 0-based node ids; background and non-node pixels stay at -1.
    node_labels = -np.ones(skel.shape, dtype=np.intp)
    node_types = []

    node_labels[junction] = junction_labels[junction] - 1
    node_types.extend(["junction"] * n_junction)

    endpoint_ids = np.flatnonzero(endpoint.ravel())
    node_labels.ravel()[endpoint_ids] = (
        np.arange(
            n_junction,
            n_junction + endpoint_ids.size,
            dtype=np.intp,
        )
    )
    node_types.extend(["endpoint"] * endpoint_ids.size)

    isolated_ids = np.flatnonzero(isolated.ravel())
    node_labels.ravel()[isolated_ids] = (
        np.arange(
            n_junction + endpoint_ids.size,
            n_junction + endpoint_ids.size + isolated_ids.size,
            dtype=np.intp,
        )
    )
    node_types.extend(["isolated"] * isolated_ids.size)

    n_nodes = n_junction + endpoint_ids.size + isolated_ids.size
    node_coords = np.empty((n_nodes, 2), dtype=np.intp)
    if n_nodes:
        # First pixel (in row-major order) of each node id is its
        # representative coordinate.
        node_pixel_ids = np.flatnonzero(node_labels.ravel() >= 0)
        node_ids_at_pixels = node_labels.ravel()[node_pixel_ids]
        first_pixel = np.unique(node_ids_at_pixels, return_index=True)[1]
        representative = node_pixel_ids[first_pixel]
        node_coords = np.column_stack(
            np.unravel_index(representative, skel.shape)
        ).astype(np.intp)
    node_types = np.asarray(node_types, dtype="<U8")

    paths, edges = _trace_paths(skel, node_labels)

    return SkeletonGraph(
        paths=paths,
        node_coords=node_coords,
        node_types=node_types,
        edges=edges,
        node_labels=node_labels,
    )


def _trace_paths(skel, node_labels):
    """Build ordered paths and edges from labeled nodes.

    Node pixels (endpoints, junction clusters, isolated pixels) are removed
    first. Every remaining 8-connected component consists of degree-2 pixels
    and is therefore either a chain linking two nodes or a closed loop. Node
    pixels that touch directly are added as two-pixel paths afterwards.
    """
    is_node = node_labels >= 0
    non_node = skel & ~is_node

    component_labels, n_components = ndi.label(
        non_node, structure=np.ones((3, 3), dtype=np.uint8)
    )

    flat_skel = skel.ravel()
    flat_nodes = node_labels.ravel()
    flat_components = component_labels.ravel()
    n_cols = skel.shape[1]

    def neighbors(pixel):
        """Raveled indices of the 8-connected skeleton neighbors."""
        r, c = divmod(pixel, n_cols)
        result = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if not (0 <= nr < skel.shape[0] and 0 <= nc < n_cols):
                    continue
                nb = nr * n_cols + nc
                if flat_skel[nb]:
                    result.append(nb)
        return result

    paths = []
    edges = []

    def add_path(raveled_path, start_node, end_node):
        coords = np.column_stack(np.unravel_index(raveled_path, skel.shape))
        paths.append(coords.astype(np.intp))
        edges.append((start_node, end_node))

    for component_id in range(1, n_components + 1):
        component_pixels = np.flatnonzero(flat_components == component_id)
        component_set = set(component_pixels.tolist())

        # Node pixels adjacent to this component, with one component pixel
        # touching each of them.
        node_attachments = []
        for pixel in component_pixels.tolist():
            for nb in neighbors(pixel):
                if flat_nodes[nb] >= 0:
                    node_attachments.append((int(flat_nodes[nb]), pixel, nb))

        if not node_attachments:
            # Closed loop containing no node: traverse the full component and
            # repeat the first pixel to mark the path as closed.
            start = int(component_pixels[0])
            path = [start]
            previous, current = -1, start
            while True:
                candidates = [
                    nb
                    for nb in neighbors(current)
                    if nb != previous and nb in component_set
                ]
                if previous == -1:
                    nxt = candidates[0]
                else:
                    nxt = next((nb for nb in candidates if nb != start), start)
                if nxt == start:
                    path.append(start)
                    break
                path.append(nxt)
                previous, current = current, nxt
            add_path(np.asarray(path, dtype=np.intp), -1, -1)
            continue

        # Chain between nodes: start from a component pixel touching a node
        # and walk through the component until reaching the node at the other
        # end. A component attached to a single node closes back onto it.
        start_node, entry_pixel, start_node_pixel = node_attachments[0]
        path = [start_node_pixel, entry_pixel]
        previous, current = start_node_pixel, entry_pixel
        end_node = -1
        while True:
            component_next = [
                nb
                for nb in neighbors(current)
                if nb != previous and nb in component_set
            ]
            node_next = [
                nb
                for nb in neighbors(current)
                if nb != previous and flat_nodes[nb] >= 0
            ]
            if component_next:
                nxt = component_next[0]
                if nxt == entry_pixel:
                    # Closed the loop through the entry pixel.
                    path.append(entry_pixel)
                    path.append(start_node_pixel)
                    end_node = start_node
                    break
                path.append(nxt)
                previous, current = current, nxt
                continue
            if node_next:
                end_pixel = node_next[0]
                path.append(end_pixel)
                end_node = int(flat_nodes[end_pixel])
                if end_node == start_node:
                    # Loop returning to the same junction. When the two
                    # attachment pixels differ, connect them through the
                    # junction cluster so the stored path stays 8-connected
                    # and ends where it started.
                    if end_pixel == start_node_pixel:
                        pass
                    elif start_node_pixel in neighbors(end_pixel):
                        path.append(start_node_pixel)
                    else:
                        bridge = _junction_bridge(
                            end_pixel,
                            start_node_pixel,
                            start_node,
                            flat_nodes,
                            neighbors,
                        )
                        path.extend(bridge)
            break
        add_path(np.asarray(path, dtype=np.intp), start_node, end_node)

    # Distinct nodes that touch directly (no non-node pixel in between) form
    # two-pixel paths. Pixels of the same junction cluster share one node id;
    # their mutual adjacency is internal to the node (already mapped by
    # node_labels) and must not spawn extra short branches.
    direct_edges = set()
    for pixel in np.flatnonzero(flat_nodes >= 0).tolist():
        node_id = int(flat_nodes[pixel])
        for nb in neighbors(pixel):
            if flat_nodes[nb] < 0:
                continue
            nb_id = int(flat_nodes[nb])
            if nb_id == node_id:
                continue
            key = tuple(sorted((node_id, nb_id)))
            if key in direct_edges:
                continue
            direct_edges.add(key)
            add_path(
                np.asarray([pixel, nb], dtype=np.intp), node_id, nb_id
            )

    return paths, np.asarray(edges, dtype=np.intp)


def _junction_bridge(start_pixel, end_pixel, node_id, flat_nodes, neighbors):
    """Shortest sequence of same-node pixels linking two cluster pixels.

    The result excludes ``start_pixel`` (already in the path) and includes
    ``end_pixel``, so appending it closes a loop through a junction cluster
    while keeping every consecutive pair 8-connected.
    """
    queue = [start_pixel]
    predecessors = {start_pixel: None}
    found = False
    while queue:
        current = queue.pop(0)
        if current == end_pixel:
            found = True
            break
        for nb in neighbors(current):
            if nb in predecessors or int(flat_nodes[nb]) != node_id:
                continue
            predecessors[nb] = current
            queue.append(nb)
    if not found:  # pragma: no cover - same labeled cluster is connected
        return [end_pixel]
    bridge = []
    current = end_pixel
    while current != start_pixel:
        bridge.append(current)
        current = predecessors[current]
    bridge.reverse()
    return bridge
