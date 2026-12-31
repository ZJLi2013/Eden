"""The garment optimizer owns its graph and history independently of the contact backend."""

import numpy as np
import torch

from eden.engine.solvers.nedo.network import NetworkTopology
from eden.engine.solvers.nedo.network.garment import MeshGraph


def test_garment_graph_matches_network_topology():
    # The last vertex has only its self-loop. Stable neighbor order matters to reductions.
    edges = torch.tensor([[2, 1], [0, 1], [2, 0]], dtype=torch.int32)
    graph = MeshGraph.build(edges, 4)
    reference = NetworkTopology.from_pairs(edges.numpy(), 4, np.zeros(4, dtype=np.int32))
    np.testing.assert_array_equal(graph.neighbors.numpy(), reference.source)
    np.testing.assert_array_equal(graph.row_ptr.numpy(), reference.row_ptr)
