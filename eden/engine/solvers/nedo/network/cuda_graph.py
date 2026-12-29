"""A CUDA graph of the Triton network's launches of one NeDO iteration, replayed in place of the eager call.

An eager Triton launch costs about 5.4 us of host time on an RTX 3080, a replayed one about 1.3 us (task S2.6). The
network's three launches per iteration read and write tensors that live as long as the stepper (zero-copy views of the
optimizer's arrays, the network's weights and its scratch), so a graph captured once over them replays every iteration
with the values written there since.

Rules for what goes in the graph:

- Torch and Triton launches only. A quadrants launch captured in a ``torch.cuda.graph`` raises nothing, and the replay
  faults with ``CUDA_ERROR_ILLEGAL_ADDRESS`` (quadrants 1.4.0), which poisons the CUDA context of the process.
- ``fn`` reads and writes only tensors that outlive the graph, allocates nothing, never synchronizes with the host and
  takes no Python branch on a tensor value: the graph holds the launches of the captured call, with their pointers.
- The replay goes on torch's current stream. Quadrants launches on the legacy default stream, which is torch's current
  stream unless a caller set another, so the replay runs after the quadrants kernels launched before it and before the
  ones launched after it. :meth:`NedoTorchGraph.capture` refuses to capture on any other stream.

A replay gives the bits of the eager call: the same kernels with the same arguments, in the same order.

Use::

    graph = NedoTorchGraph(lambda: network.forward(features, log_scale, direction, new_log_scale),
                           outputs=(direction, new_log_scale))
    graph.capture()   # at build: one eager call compiles the kernels, then the capture
    graph()           # each iteration

:meth:`NedoTorchGraph.invalidate` drops the graph, and the next call captures again; call it when a tensor ``fn``
reads or writes is reallocated.
"""

from collections.abc import Callable

import torch


class NedoTorchGraph:
    """The torch and Triton launches of ``fn`` on its fixed tensors, captured in a CUDA graph and replayed.

    Args:
        fn: The call to capture, without arguments; see the module docstring for what it may do.
        outputs: The tensors ``fn`` writes that something reads after the call. The warm-up call and the capture write
            them, so they are saved before and restored after; a capture leaves them as it found them.
    """

    def __init__(self, fn: Callable[[], object], outputs: tuple[torch.Tensor, ...] = ()):
        self._fn = fn
        self._outputs = outputs
        self._graph: torch.cuda.CUDAGraph | None = None

    @property
    def captured(self) -> bool:
        """Whether a graph is held, which the next call replays."""
        return self._graph is not None

    def _check_default_stream(self, caller: str) -> None:
        device = self._outputs[0].device if self._outputs else None
        stream = torch.cuda.current_stream(device)
        if stream != torch.cuda.default_stream(stream.device):
            raise RuntimeError(
                f"NedoTorchGraph.{caller}: torch's current stream is {stream}, not the default stream of "
                f"{stream.device}. The replay goes on the current stream and quadrants launches on the default one, so "
                "a replay on another stream would not wait for the quadrants kernels before it. Capture and replay "
                "with the default stream current (no `torch.cuda.stream(...)` around the step)."
            )

    def capture(self) -> None:
        """Run ``fn`` once eagerly (Triton compiles on its first launch), then record it into a new graph."""
        self._check_default_stream("capture")
        saved = [output.clone() for output in self._outputs]
        self._fn()
        graph = torch.cuda.CUDAGraph()
        # The capture runs on a side stream that waits for the work queued so far, the warm-up call included
        with torch.cuda.graph(graph):
            self._fn()
        for output, value in zip(self._outputs, saved):
            output.copy_(value)
        self._graph = graph

    def invalidate(self) -> None:
        """Drop the graph; the next call captures again."""
        self._graph = None

    def __call__(self) -> None:
        if self._graph is None:
            self.capture()
        else:
            self._check_default_stream("__call__")
        self._graph.replay()
