// Graph adapter for a single ordinary Quadrants 1.6.0 kernel with fixed tensor
// pointers, no return values, AD, print, checkpoints or dynamic arguments.
// Inspect the launch with the CUDA driver, bind a graph-lifetime argument
// buffer instead of replaying malloc, host-to-device copy and free.
#include <cuda.h>

#include <cstring>
#include <vector>

#define CHECK(call)                       \
  do {                                    \
    auto r = (call);                      \
    if (r != CUDA_SUCCESS) return int(r); \
  } while (0)
struct Task {
  CUDA_KERNEL_NODE_PARAMS params{};
  alignas(16) unsigned char context[256]{};
};

struct Launch {
  std::vector<Task> tasks;
};
extern "C" int bind_one(CUgraph graph, CUdeviceptr device, void* host, int capacity, Launch** result) {
  size_t n = 0;
  CHECK(cuGraphGetNodes(graph, nullptr, &n));
  CUDA_MEMCPY3D cp{};
  std::vector<CUDA_KERNEL_NODE_PARAMS> params;
  // Only accept a linear chain. Preserve serial preambles for dynamic ranges.
  size_t roots = 0;
  CUgraphNode cursor{};
  CHECK(cuGraphGetRootNodes(graph, nullptr, &roots));
  if (roots != 1) return -6;
  CHECK(cuGraphGetRootNodes(graph, &cursor, &roots));
  if (roots != 1) return -6;
  int kernels = 0, copies = 0;
  for (size_t i = 0; i < n; i++) {
    auto node = cursor;
    size_t count = 0;
    CHECK(cuGraphNodeGetDependentNodes(node, nullptr, nullptr, &count));
    if (count != (i + 1 < n ? 1 : 0)) return -7;
    if (count) CHECK(cuGraphNodeGetDependentNodes(node, &cursor, nullptr, &count));
    CUgraphNodeType type;
    CHECK(cuGraphNodeGetType(node, &type));
    if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
      CUDA_KERNEL_NODE_PARAMS kp{};
      CHECK(cuGraphKernelNodeGetParams(node, &kp));
      params.push_back(kp);
      kernels++;
    } else if (type == CU_GRAPH_NODE_TYPE_MEMCPY) {
      CHECK(cuGraphMemcpyNodeGetParams(node, &cp));
      copies++;
    } else if (type != CU_GRAPH_NODE_TYPE_MEM_ALLOC && type != CU_GRAPH_NODE_TYPE_MEM_FREE)
      return -1;
  }
  if (kernels == 0 || copies != 1) return -2;
  if (cp.srcMemoryType != CU_MEMORYTYPE_HOST || cp.dstMemoryType != CU_MEMORYTYPE_DEVICE || cp.Height != 1 ||
      cp.Depth != 1 || cp.WidthInBytes > size_t(capacity) || !cp.srcHost || cp.srcXInBytes || cp.srcY ||
      cp.srcZ || cp.dstXInBytes || cp.dstY || cp.dstZ)
    return -3;
  std::vector<Task> tasks;
  tasks.reserve(params.size());
  for (auto& kp : params) {
    if (!kp.kernelParams || kp.extra) return -8;
    size_t off = 0, size = 0;
    CHECK(cuFuncGetParamInfo(kp.func, 0, &off, &size));
    size_t other = 0;
    if (cuFuncGetParamInfo(kp.func, 1, &off, &other) != CUDA_ERROR_INVALID_VALUE) return -4;
    if (size < sizeof(device) || size > sizeof(Task::context) ||
        std::memcmp(kp.kernelParams[0], &cp.dstDevice, sizeof(device)))
      return -5;
    tasks.emplace_back();
    auto* op = &tasks.back();
    std::memcpy(op->context, kp.kernelParams[0], size);
    std::memcpy(op->context, &device, sizeof(device));
    op->params = kp;
    op->params.kernelParams = nullptr;
  }
  std::memcpy(host, cp.srcHost, cp.WidthInBytes);
  *result = new Launch{std::move(tasks)};
  return 0;
}
extern "C" int replay(Launch* op, CUstream stream) {
  for (auto& task : op->tasks) {
    auto& p = task.params;
    void* args[] = {task.context};
    CHECK(cuLaunchKernel(p.func, p.gridDimX, p.gridDimY, p.gridDimZ, p.blockDimX, p.blockDimY, p.blockDimZ,
                         p.sharedMemBytes, stream, args, nullptr));
  }
  return 0;
}
extern "C" void release(Launch* op) { delete op; }
