import numpy as np
import pytest
from numpy.testing import assert_array_equal

from skimage.data import binary_blobs
from skimage.morphology import SkeletonGraph, skeleton_graph, skeletonize


def _assert_valid_graph(graph, skeleton):
    """Check coverage, connectivity and consistency of a skeleton graph."""
    assert isinstance(graph, SkeletonGraph)

    # Every skeleton pixel is covered exactly once by nodes or paths, and no
    # background pixel is covered.
    covered = np.zeros(skeleton.shape, dtype=bool)
    covered[graph.node_labels >= 0] = True
    visits = np.zeros(skeleton.shape, dtype=int)
    for path in graph.paths:
        assert path.ndim == 2 and path.shape[1] == 2
        visits[path[:, 0], path[:, 1]] += 1
        covered[path[:, 0], path[:, 1]] = True
    assert_array_equal(covered, skeleton)

    # Non-node pixels belong to at most one path; node pixels may be shared.
    non_node = graph.node_labels < 0
    assert not np.any(visits[non_node & skeleton] > 1)

    # Paths connect adjacent (8-connected) pixels in their stored order.
    for i, path in enumerate(graph.paths):
        if len(path) < 2:
            continue
        step = np.abs(np.diff(path, axis=0)).max(axis=1)
        assert np.all(step == 1)
        if tuple(graph.edges[i]) == (-1, -1):
            # Free-standing closed loop: first pixel is repeated at the end.
            assert_array_equal(path[0], path[-1])

    n_nodes = len(graph.node_coords)
    assert graph.node_types.shape == (n_nodes,)
    assert graph.node_coords.shape == (n_nodes, 2)
    used_nodes = set()
    for edge in graph.edges:
        if tuple(edge) == (-1, -1):
            continue
        assert 0 <= edge[0] < n_nodes
        assert 0 <= edge[1] < n_nodes
        used_nodes.update(edge.tolist())
    for node_id, node_type in enumerate(graph.node_types):
        if node_type == "isolated":
            assert node_id not in used_nodes
            assert np.sum(graph.node_labels == node_id) == 1


def test_empty_skeleton():
    graph = skeleton_graph(np.zeros((6, 8), dtype=bool))
    assert graph.paths == []
    assert graph.edges.shape == (0, 2)
    assert graph.node_coords.shape == (0, 2)
    assert graph.node_types.shape == (0,)
    assert_array_equal(graph.node_labels, -np.ones((6, 8), dtype=np.intp))


def test_single_isolated_pixel():
    skeleton = np.zeros((5, 5), dtype=bool)
    skeleton[2, 3] = True
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == ["isolated"]
    assert graph.node_coords.tolist() == [[2, 3]]
    assert graph.paths == []
    assert graph.edges.shape == (0, 2)
    assert graph.node_labels[2, 3] == 0
    assert graph.node_labels[0, 0] == -1
    _assert_valid_graph(graph, skeleton)


def test_two_adjacent_pixels():
    skeleton = np.zeros((3, 3), dtype=bool)
    skeleton[1, 1:] = True
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == ["endpoint", "endpoint"]
    assert graph.edges.tolist() == [[0, 1]]
    assert len(graph.paths) == 1
    assert graph.paths[0].tolist() == [[1, 1], [1, 2]]
    _assert_valid_graph(graph, skeleton)


def test_straight_line():
    skeleton = np.zeros((3, 7), dtype=bool)
    skeleton[1, :] = True
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == ["endpoint", "endpoint"]
    assert graph.edges.tolist() == [[0, 1]]
    assert len(graph.paths) == 1
    assert_array_equal(
        graph.paths[0],
        np.column_stack((np.ones(7, dtype=int), np.arange(7))),
    )
    _assert_valid_graph(graph, skeleton)


def test_diagonal_line():
    skeleton = np.eye(6, dtype=bool)
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == ["endpoint", "endpoint"]
    assert len(graph.paths) == 1
    assert graph.paths[0].tolist() == [[i, i] for i in range(6)]
    _assert_valid_graph(graph, skeleton)


def test_junction_merges_touching_pixels():
    # A plus shape: the five center pixels all have degree >= 3 and form a
    # single 8-connected junction cluster, hence one node and four branches.
    skeleton = np.zeros((7, 7), dtype=bool)
    skeleton[:, 3] = True
    skeleton[3, :] = True
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == [
        "junction",
        "endpoint",
        "endpoint",
        "endpoint",
        "endpoint",
    ]
    assert len(graph.paths) == 4
    # Every branch starts at the single junction and ends at an endpoint.
    for edge in graph.edges:
        assert 0 in edge.tolist()
    assert sorted(edge[edge != 0] for edge in graph.edges) == [1, 2, 3, 4]
    _assert_valid_graph(graph, skeleton)


def test_compact_junction_cluster_has_no_fragmented_branches():
    # The whole skeleton is one touching junction cluster (no arm pixel).
    skeleton = np.zeros((5, 5), dtype=bool)
    skeleton[2, 1:4] = True
    skeleton[1:4, 2] = True
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == ["junction"]
    # Internal adjacency of the merged cluster must not produce short paths.
    assert graph.paths == []
    # All pixels remain mapped back through the node label image.
    assert_array_equal(graph.node_labels >= 0, skeleton)


def test_free_standing_closed_loop():
    image = np.zeros((20, 20), dtype=bool)
    image[3:15, 3:15] = True
    image[6:12, 6:12] = False
    skeleton = skeletonize(image)
    graph = skeleton_graph(skeleton)
    assert graph.node_types.tolist() == []
    assert graph.edges.tolist() == [[-1, -1]]
    assert len(graph.paths) == 1
    path = graph.paths[0]
    assert_array_equal(path[0], path[-1])
    _assert_valid_graph(graph, skeleton)


def test_loop_attached_to_junction():
    # A ring with a branch attached: one junction, one endpoint and a closed
    # path that starts and ends on the junction.
    image = np.zeros((20, 24), dtype=bool)
    image[3:15, 3:15] = True
    image[6:12, 6:12] = False
    image[8:10, 15:22] = True
    skeleton = skeletonize(image)
    graph = skeleton_graph(skeleton)
    assert set(graph.node_types.tolist()) == {"junction", "endpoint"}
    assert len(graph.paths) == 2
    loop_edges = [tuple(edge) for edge in graph.edges if edge[0] == edge[1]]
    assert len(loop_edges) == 1
    loop_index = next(
        i for i, edge in enumerate(graph.edges) if edge[0] == edge[1]
    )
    assert_array_equal(
        graph.paths[loop_index][0], graph.paths[loop_index][-1]
    )
    _assert_valid_graph(graph, skeleton)


def test_combined_fork_junction_loop_and_isolated_pixel():
    image = np.zeros((22, 26), dtype=bool)
    image[3:11, 3:11] = True
    image[5:9, 5:9] = False
    image[6:8, 11:20] = True
    skeleton = skeletonize(image)
    skeleton[18, 22] = True  # add an isolated pixel after skeletonization

    graph = skeleton_graph(skeleton)
    _assert_valid_graph(graph, skeleton)

    assert "isolated" in graph.node_types.tolist()
    isolated_id = int(np.flatnonzero(graph.node_types == "isolated")[0])
    assert graph.node_coords[isolated_id].tolist() == [18, 22]
    assert np.sum(graph.node_labels == isolated_id) == 1
    # A junction with an attached closed loop is present.
    assert any(edge[0] == edge[1] for edge in graph.edges)
    assert "junction" in graph.node_types.tolist()
    assert "endpoint" in graph.node_types.tolist()


def test_input_is_not_modified():
    skeleton = np.zeros((6, 6), dtype=bool)
    skeleton[2, 1:5] = True
    skeleton[1:5, 3] = True
    original = skeleton.copy()
    skeleton_graph(skeleton)
    assert_array_equal(skeleton, original)

    # Non-boolean input is accepted and treated as binary.
    integer_skeleton = skeleton.astype(np.uint8)
    graph = skeleton_graph(integer_skeleton)
    _assert_valid_graph(graph, skeleton)
    assert_array_equal(integer_skeleton, original.astype(np.uint8))


def test_wrong_ndim_raises():
    with pytest.raises(ValueError):
        skeleton_graph(np.zeros((3, 3, 3), dtype=bool))
    with pytest.raises(ValueError):
        skeleton_graph(np.ones(5, dtype=bool))


@pytest.mark.parametrize("seed", range(10))
def test_random_skeletonized_blobs(seed):
    rng = np.random.default_rng(seed)
    image = binary_blobs(
        64,
        blob_size_fraction=float(rng.choice([0.05, 0.1, 0.2, 0.3])),
        rng=rng,
    )
    skeleton = skeletonize(image)
    graph = skeleton_graph(skeleton)
    _assert_valid_graph(graph, skeleton)

    # Reconstruction from nodes and paths equals the original skeleton.
    reconstructed = np.zeros(skeleton.shape, dtype=bool)
    reconstructed[graph.node_labels >= 0] = True
    for path in graph.paths:
        reconstructed[path[:, 0], path[:, 1]] = True
    assert_array_equal(reconstructed, skeleton)


def test_node_label_mapping_back():
    rng = np.random.default_rng(7)
    skeleton = skeletonize(binary_blobs(48, rng=rng))
    graph = skeleton_graph(skeleton)
    label_ids = np.unique(graph.node_labels)
    assert label_ids[0] == -1
    assert_array_equal(np.sort(label_ids[1:]), np.arange(len(graph.node_coords)))
    # Each representative coordinate really is a node pixel.
    for node_id, coord in enumerate(graph.node_coords):
        assert graph.node_labels[tuple(coord)] == node_id
