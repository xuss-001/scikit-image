import networkx as nx
import numpy as np
import pytest

from skimage.graph import PathGraph, skeleton_to_graph, skeleton_to_path_graph


def _coverage(path_graph):
    covered = set(path_graph.nodes.values())
    for path in path_graph.paths:
        covered.update(map(tuple, path.pixels.tolist()))
    return covered


def _assert_reconstructs(skeleton, path_graph):
    expected = set(map(tuple, np.argwhere(skeleton != 0).tolist()))
    assert _coverage(path_graph) == expected
    np.testing.assert_array_equal(path_graph.reconstruct(), skeleton != 0)
    for path in path_graph.paths:
        assert tuple(path.pixels[0]) == path_graph.nodes[path.start]
        assert tuple(path.pixels[-1]) == path_graph.nodes[path.end]
        steps = np.abs(np.diff(path.pixels, axis=0))
        assert np.all(steps.max(axis=1) == 1)


def test_simple_line():
    skeleton = np.zeros((5, 6), dtype=bool)
    skeleton[2, 1:5] = True

    path_graph = skeleton_to_path_graph(skeleton)

    assert path_graph.nodes == {0: (2, 1), 1: (2, 4)}
    assert path_graph.node_types == {0: "endpoint", 1: "endpoint"}
    assert len(path_graph.paths) == 1
    assert path_graph.paths[0].nodes == (0, 1)
    assert path_graph.paths[0].pixels.tolist() == [
        [2, 1],
        [2, 2],
        [2, 3],
        [2, 4],
    ]
    _assert_reconstructs(skeleton, path_graph)


def test_bifurcation_paths_are_not_duplicated():
    skeleton = np.zeros((5, 6), dtype=bool)
    skeleton[1, 1:4] = True
    skeleton[2, 2] = True
    skeleton[3, 2] = True

    path_graph = skeleton_to_path_graph(skeleton)

    junction = [
        node for node, kind in path_graph.node_types.items() if kind == "junction"
    ]
    endpoints = [
        node for node, kind in path_graph.node_types.items() if kind == "endpoint"
    ]
    assert len(junction) == 1
    assert len(endpoints) == 3
    assert len(path_graph.paths) == 3
    assert all(
        path.start == junction[0] or path.end == junction[0]
        for path in path_graph.paths
    )
    assert len({tuple(path.pixels.ravel()) for path in path_graph.paths}) == 3
    _assert_reconstructs(skeleton, path_graph)


def test_four_way_crossing():
    skeleton = np.zeros((5, 5), dtype=bool)
    skeleton[2, 1:4] = True
    skeleton[1:4, 2] = True

    path_graph = skeleton_to_path_graph(skeleton)

    assert list(path_graph.node_types.values()).count("junction") == 1
    assert list(path_graph.node_types.values()).count("endpoint") == 4
    assert len(path_graph.paths) == 4
    _assert_reconstructs(skeleton, path_graph)


def test_adjacent_junctions_are_kept_separate():
    skeleton = np.zeros((5, 6), dtype=bool)
    skeleton[0, 1:3] = True
    skeleton[1, 1:4] = True
    skeleton[2, 1] = True
    skeleton[3, 1] = True
    skeleton[1, 3] = True
    skeleton[2, 3] = True

    path_graph = skeleton_to_path_graph(skeleton)

    junctions = {
        coordinate
        for node, coordinate in path_graph.nodes.items()
        if path_graph.node_types[node] == "junction"
    }
    assert junctions == {(1, 1), (1, 2)}
    assert (
        sum({path.start, path.end} == {0, 1} for path in path_graph.paths) == 2
    )
    _assert_reconstructs(skeleton, path_graph)


def test_standalone_loop():
    skeleton = np.zeros((7, 7), dtype=bool)
    skeleton[1, 1:6] = True
    skeleton[6, 1:6] = True
    skeleton[1:7, 1] = True
    skeleton[1:7, 5] = True
    skeleton[6, 5] = True

    path_graph = skeleton_to_path_graph(skeleton)

    assert path_graph.node_types == {0: "loop"}
    assert len(path_graph.paths) == 1
    path = path_graph.paths[0]
    assert path.is_loop
    assert path.pixels[0].tolist() == path.pixels[-1].tolist()
    assert len(np.unique(path.pixels, axis=0)) == skeleton.sum()
    _assert_reconstructs(skeleton, path_graph)


def test_isolated_pixels_are_preserved():
    skeleton = np.zeros((6, 7), dtype=bool)
    skeleton[1, 1] = True
    skeleton[1, 3:6] = True
    skeleton[4, 5] = True

    path_graph = skeleton_to_path_graph(skeleton)

    assert list(path_graph.node_types.values()).count("isolated") == 2
    isolated = [
        coordinate
        for node, coordinate in path_graph.nodes.items()
        if path_graph.node_types[node] == "isolated"
    ]
    assert isolated == [(1, 1), (4, 5)]
    _assert_reconstructs(skeleton, path_graph)


def test_stair_step_is_not_a_loop():
    skeleton = np.zeros((4, 4), dtype=bool)
    skeleton[0, 0] = True
    skeleton[0, 1] = True
    skeleton[1, 1] = True

    path_graph = skeleton_to_path_graph(skeleton)

    assert len(path_graph.nodes) == 2
    assert len(path_graph.paths) == 1
    assert not path_graph.paths[0].is_loop
    _assert_reconstructs(skeleton, path_graph)


def test_non_bool_input_and_input_not_modified():
    skeleton = np.zeros((5, 5), dtype=np.uint8)
    skeleton[2, 1:4] = 17
    original = skeleton.copy()

    path_graph = skeleton_to_path_graph(skeleton)

    np.testing.assert_array_equal(skeleton, original)
    _assert_reconstructs(skeleton, path_graph)


def test_networkx_view_preserves_all_paths():
    skeleton = np.zeros((5, 6), dtype=bool)
    skeleton[0, 1:3] = True
    skeleton[1, 1:4] = True
    skeleton[2, 1] = True
    skeleton[3, 1] = True
    skeleton[1, 3] = True
    skeleton[2, 3] = True
    path_graph = skeleton_to_path_graph(skeleton)

    graph = path_graph.to_networkx()

    assert isinstance(graph, nx.MultiGraph)
    assert graph.number_of_nodes() == len(path_graph.nodes)
    assert graph.number_of_edges() == len(path_graph.paths)
    for node, coordinate in path_graph.nodes.items():
        assert graph.nodes[node]["coordinate"] == coordinate
        assert graph.nodes[node]["kind"] == path_graph.node_types[node]


def test_empty_skeleton():
    skeleton = np.zeros((4, 4), dtype=bool)

    path_graph = skeleton_to_path_graph(skeleton)

    assert path_graph.nodes == {}
    assert path_graph.paths == []
    assert path_graph.reconstruct().shape == skeleton.shape
    assert not path_graph.reconstruct().any()


def test_unpacking_and_alias():
    skeleton = np.zeros((5, 5), dtype=bool)
    skeleton[2, 1:4] = True
    path_graph = skeleton_to_path_graph(skeleton)

    nodes, paths = path_graph
    assert nodes == path_graph.nodes
    assert paths == path_graph.paths
    assert isinstance(path_graph, PathGraph)
    assert skeleton_to_graph is skeleton_to_path_graph


def test_rejects_non_2d_input():
    with pytest.raises(ValueError, match="Only 2D skeletons"):
        skeleton_to_path_graph(np.zeros((3, 3, 3), dtype=bool))

