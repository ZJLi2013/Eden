"""Device-dependent Triton network settings. Quadrants does not require Triton."""

from functools import cache

import torch

TILE_ROWS = (128, 64, 32, 16, 8, 4)
CHOSEN_PROGRAM_WIDTH = 96
MAX_PROGRAM_ROWS = 128
MEASURED_SHARED_MEMORY = 99 * 1024  # L40S and RTX 3080, bytes per block


@cache
def _shared_memory_of(index: int) -> int:
    # Use Triton's limit, including opt-in shared memory on NVIDIA.
    import triton

    return triton.runtime.driver.active.utils.get_device_properties(index)["max_shared_mem"]


def max_program_rows(width: int, device: torch.device | None = None) -> int:
    """At width 192 a 32-row TF32 program needs 80 KiB on MI325X, which has 64 KiB.
    The same GPU fits all 128 rows at width 96. Keep the original limits on 99 KiB GPUs.
    """
    rows = MAX_PROGRAM_ROWS
    if width <= CHOSEN_PROGRAM_WIDTH:
        return rows
    while width > CHOSEN_PROGRAM_WIDTH and rows > min(TILE_ROWS):
        rows //= 4
        width //= 2
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    return rows // 2 if _shared_memory_of(index) < MEASURED_SHARED_MEMORY else rows


@cache
def _hip_arch_has_tf32(arch: str, warp_size: int) -> bool:
    """Ask the installed compiler which dot products it accepts for this AMD target."""
    try:
        from triton.backends.amd.compiler import HIPBackend
        from triton.backends.compiler import GPUTarget
    except ImportError as error:
        raise ImportError(
            f"NeDO cannot query the Triton HIP target for {arch} ({error}).\n"
            "Fix: install the ROCm Triton build matching PyTorch or use network_backend='quadrants'."
        ) from error

    target = GPUTarget("hip", arch, warp_size)
    return "tf32" in HIPBackend(target).parse_options({}).allowed_dot_input_precisions


def triton_precision(precision: str, device: torch.device) -> str:
    """Resolve auto precision and reject unsupported TF32 before launching any kernels."""
    if precision not in ("auto", "tf32"):
        return precision
    if torch.version.hip is None:
        return "tf32"
    props = torch.cuda.get_device_properties(device)
    arch = props.gcnArchName.split(":")[0]
    if _hip_arch_has_tf32(arch, props.warp_size):
        return "tf32"
    if precision == "tf32":
        raise ValueError(
            f"NeDO precision='tf32' requires TF32 products, which Triton does not support on {arch}.\n"
            "Fix: use precision='fp32' or precision='auto'."
        )
    return "fp32"
