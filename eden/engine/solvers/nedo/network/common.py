"""Host topology and checkpoint layout shared by the Quadrants, Triton and single-body evaluators."""

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from eden.engine.solvers.nedo.checkpoint import NedoCheckpoint

#: LayerNorm epsilon of the network (PyTorch's default).
LAYER_NORM_EPS = 1.0e-5
#: The scale responses of ``NeDONetwork`` (``_src/nedo/network.py:26``).
SCALE_RESPONSES = ("original", "log_reciprocal")


class NetworkTopology:
    """The graph and the groups of the network on the host, shared by every environment.

    Built from the CSR (the particle model's) or from undirected node pairs with :meth:`from_pairs` (the bodies').

    Args:
        source: (E,) source node of each directed edge, sorted by target (CSR by target), both directions of every
            mesh edge and a self loop per node (``Graph`` of the PR, ``_src/nedo/network.py:38-61``).
        row_ptr: (N + 1,) start of each node's row in ``source``.
        group: (N,) group of each node, ids 0 to G - 1.

    The derived arrays are float32 as in the PR: ``inv_degree = 1 / max(degree, 1)`` and
    ``inv_group_size = 1 / max(size, 1)``. ``pool_nodes`` lists the nodes group by group, in node order within a group
    (a stable sort by group); :meth:`chunks` cuts it into chunks that never span two groups.
    """

    def __init__(self, source: np.ndarray, row_ptr: np.ndarray, group: np.ndarray):
        source = np.asarray(source, dtype=np.int64).ravel()
        row_ptr = np.asarray(row_ptr, dtype=np.int64).ravel()
        group = np.asarray(group, dtype=np.int64).ravel()
        node_count = len(group)
        if len(row_ptr) != node_count + 1 or row_ptr[0] != 0 or row_ptr[-1] != len(source):
            raise ValueError(
                f"NetworkTopology: row_ptr has {len(row_ptr)} entries from {row_ptr[:1].tolist()} to "
                f"{row_ptr[-1:].tolist()}; a CSR of {node_count} nodes and {len(source)} edges needs {node_count + 1} "
                f"entries from 0 to {len(source)}.\n"
                "Fix: pass the graph CSR of the model (row_ptr of the PR's Graph) with the group of every node."
            )
        if np.any(np.diff(row_ptr) < 0) or (len(source) and (source.min() < 0 or source.max() >= node_count)):
            raise ValueError(
                f"NetworkTopology: row_ptr decreases or a source node lies outside 0..{node_count - 1}.\n"
                "Fix: pass the graph CSR of the model (source and row_ptr of the PR's Graph)."
            )
        group_count = int(group.max()) + 1 if node_count else 0
        sizes = np.bincount(group, minlength=group_count) if node_count else np.zeros(0, dtype=np.int64)
        if node_count and (group.min() < 0 or np.any(sizes == 0)):
            raise ValueError(
                f"NetworkTopology: group ids must be 0..G-1 with every id used; got ids {np.unique(group).tolist()[:20]}."
                "\nFix: compact the group ids, as the PR's object_groups does with np.unique(..., return_inverse=True)."
            )
        self.node_count = node_count
        self.edge_count = len(source)
        self.group_count = group_count
        self.source = source.astype(np.int32)
        self.row_ptr = row_ptr.astype(np.int32)
        degree = np.diff(row_ptr)
        self.max_degree = int(degree.max()) if node_count else 0
        self.inv_degree = (np.float32(1.0) / np.maximum(degree, 1).astype(np.float32)).astype(np.float32)
        self.group = group.astype(np.int32)
        self.group_size = sizes.astype(np.int32)
        self.inv_group_size = (np.float32(1.0) / np.maximum(sizes, 1).astype(np.float32)).astype(np.float32)
        self.pool_nodes = np.argsort(group, kind="stable").astype(np.int32)

    @classmethod
    def from_pairs(cls, pairs: np.ndarray, node_count: int, group: np.ndarray) -> "NetworkTopology":
        """The PR's ``Graph`` (``_src/nedo/network.py:38-61``) from ``pairs`` (M, 2), undirected node pairs: both
        directions of every pair and a self loop per node, sorted by target with a stable sort.
        """
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if len(pairs) and (pairs.min() < 0 or pairs.max() >= node_count):
            raise ValueError(
                f"NetworkTopology.from_pairs: a pair names node {int(pairs.min())} or {int(pairs.max())}, outside "
                f"0..{node_count - 1}.\n"
                "Fix: pass pairs of node indices, without the joints whose parent is the world (-1)."
            )
        loops = np.arange(node_count, dtype=np.int64)
        source = np.concatenate((pairs[:, 0], pairs[:, 1], loops))
        target = np.concatenate((pairs[:, 1], pairs[:, 0], loops))
        order = np.argsort(target, kind="stable")
        row_ptr = np.concatenate(([0], np.cumsum(np.bincount(target, minlength=node_count))))
        return cls(source[order], row_ptr, group)

    def chunks(self, rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cut ``pool_nodes`` into chunks of at most ``rows`` nodes of one group each.

        Returns ``(start, count, group_ptr)``: each chunk's first position in ``pool_nodes`` and its node count, and
        the first chunk of each group (G + 1 entries). The chunks depend on the group sizes alone, so on neither the
        environment count nor the GPU.
        """
        group_start = np.concatenate(([0], np.cumsum(self.group_size)))
        starts, counts, group_ptr = [], [], [0]
        for g in range(self.group_count):
            first, size = int(group_start[g]), int(self.group_size[g])
            offsets = np.arange(0, size, rows)
            starts.append(first + offsets)
            counts.append(np.minimum(rows, size - offsets))
            group_ptr.append(group_ptr[-1] + len(offsets))
        start = np.concatenate(starts) if starts else np.zeros(0, dtype=np.int64)
        count = np.concatenate(counts) if counts else np.zeros(0, dtype=np.int64)
        return start.astype(np.int32), count.astype(np.int32), np.asarray(group_ptr, dtype=np.int32)


def transposed_weights(checkpoint: "NedoCheckpoint") -> dict[str, np.ndarray]:
    """The parameters of a depth-1 network as float32 numpy arrays, each Linear weight transposed to (in, out)."""
    state = {name: value.detach().cpu().numpy().astype(np.float32) for name, value in checkpoint.state.items()}
    linear = {
        "enc1": "input_encoder.0",
        "enc2": "input_encoder.2",
        "proj": "blocks.0.projection",
        "mlp1": "blocks.0.mlp.0",
        "mlp2": "blocks.0.mlp.2",
        "dir1": "direction_head.0",
        "dir2": "direction_head.2",
        "sc1": "scale_head.0",
        "sc2": "scale_head.2",
    }
    norm = {"norm1": "blocks.0.norm1", "norm2": "blocks.0.norm2", "out": "output_norm"}
    weights = {}
    for short, name in linear.items():
        weights[f"{short}_wt"] = np.ascontiguousarray(state[f"{name}.weight"].T)
        weights[f"{short}_b"] = state[f"{name}.bias"]
    for short, name in norm.items():
        weights[f"{short}_g"] = state[f"{name}.weight"]
        weights[f"{short}_b"] = state[f"{name}.bias"]
    return weights
