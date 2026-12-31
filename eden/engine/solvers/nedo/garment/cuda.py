"""CUDA 13 counting-grid launches and device-side control flow for recorded garments."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from cuda.bindings import driver as cu
from cuda.bindings import nvrtc


def _check(result):
    status, *values = result
    if status.value:
        raise RuntimeError(f"NeDO CUDA operation failed: {status.name}")
    return values[0] if len(values) == 1 else values


@cache
def _module(device, side):
    """Compile once per GPU and grid width. Captured launches retain these functions."""
    major, minor = torch.cuda.get_device_capability(device)
    opts = [f"-arch=sm_{major}{minor}".encode(), f"-DGRID_SIDE={side}".encode(), b"--std=c++17"]
    src = Path(__file__).with_name("grid.cu").read_bytes()
    program = _check(nvrtc.nvrtcCreateProgram(src, b"grid.cu", 0, [], []))
    try:
        queries = {"broad_vt": b"broad<0>", "broad_ee": b"broad<1>"}
        for expression in queries.values():
            _check(nvrtc.nvrtcAddNameExpression(program, expression))
        (status,) = nvrtc.nvrtcCompileProgram(program, len(opts), opts)
        if status.value:
            log = bytes(_check(nvrtc.nvrtcGetProgramLogSize(program)))
            _check(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.decode())
        cubin = bytes(_check(nvrtc.nvrtcGetCUBINSize(program)))
        _check(nvrtc.nvrtcGetCUBIN(program, cubin))
        module = _check(cu.cuModuleLoadData(cubin))
        names = {k: _check(nvrtc.nvrtcGetLoweredName(program, v)) for k, v in queries.items()}
        names["set_condition"] = b"set_condition"
        return module, {k: _check(cu.cuModuleGetFunction(module, v)) for k, v in names.items()}
    finally:
        _check(nvrtc.nvrtcDestroyProgram(program))


class Grid:
    def __init__(self, device, side):
        self.device = device
        with torch.cuda.device(device):
            self.module, self.functions = _module(device, side)
            # A refresh IF can nest inside the predictor WHILE.
            self.branches = [torch.cuda.Stream(device=device) for _ in range(2)]

    def launch(self, name, size, *, block_dim, inputs):
        if torch.cuda.current_device() != self.device.index:
            raise RuntimeError(f"{name} must run on {self.device}")
        fn = self.functions[name]
        args = []
        for value in inputs:
            if isinstance(value, torch.Tensor):
                if value.device != self.device or not value.is_contiguous():
                    raise ValueError(f"{name} requires contiguous tensors on {self.device}.")
                args.append(ct.c_void_p(value.data_ptr()))
            elif isinstance(value, float):
                args.append(ct.c_float(value))
            elif isinstance(value, int):
                args.append(ct.c_int(value))
            elif isinstance(value, cu.CUgraphConditionalHandle):
                args.append(ct.c_uint64(int(value)))
            else:
                raise TypeError(f"Unsupported {name} argument {type(value).__name__}")
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        stream = torch.cuda.current_stream().cuda_stream
        blocks = (size + block_dim - 1) // block_dim
        _check(cu.cuLaunchKernel(fn, blocks, 1, 1, block_dim, 1, 1, 0, stream, ct.addressof(params), 0))

    def conditional(self, flag, body, *, loop=False):
        """Capture a CUDA IF/WHILE node. Only the uncaptured warmup reads flags on the host."""
        if not torch.cuda.is_current_stream_capturing():
            while flag.item():
                body()
                if not loop:
                    break
            return
        parent = torch.cuda.current_stream().cuda_stream
        ctx = _check(cu.cuCtxGetCurrent())
        graph = _check(cu.cuStreamGetCaptureInfo(parent))[2]
        handle = _check(cu.cuGraphConditionalHandleCreate(graph, ctx, 0, 0))
        self.launch("set_condition", 1, block_dim=1, inputs=[handle, flag])
        _, _, _, deps, edges, count = _check(cu.cuStreamGetCaptureInfo(parent))
        node = cu.CUgraphNodeParams()
        node.type = cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_CONDITIONAL
        kind = cu.CUgraphConditionalNodeType
        node.conditional.type = kind.CU_GRAPH_COND_TYPE_WHILE if loop else kind.CU_GRAPH_COND_TYPE_IF
        node.conditional.handle = handle
        node.conditional.ctx = ctx
        node.conditional.size = 1
        branch = _check(cu.cuGraphAddNode(graph, deps, edges, count, node))
        replace = cu.CUstreamUpdateCaptureDependencies_flags.CU_STREAM_SET_CAPTURE_DEPENDENCIES
        _check(cu.cuStreamUpdateCaptureDependencies(parent, [branch], None, 1, replace))
        with torch.cuda.stream(self.branches[int(loop)]):
            stream = torch.cuda.current_stream().cuda_stream
            mode = cu.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED
            _check(cu.cuStreamBeginCaptureToGraph(stream, node.conditional.phGraph_out[0], None, None, 0, mode))
            try:
                body()
                if loop:
                    self.launch("set_condition", 1, block_dim=1, inputs=[handle, flag])
            finally:
                _check(cu.cuStreamEndCapture(stream))
