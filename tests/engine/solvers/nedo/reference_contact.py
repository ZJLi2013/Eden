"""Read back contact pairs and run the unfused DAT reference passes."""

import numpy as np
import quadrants as qd

from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    SelfContact,
    ieee_kernel,
    without_fast_math,
)
from eden.engine.solvers.nedo.collision.truncation import (
    NedoTruncationState,
    Truncation,
    func_apply_incremental_truncation,
    func_apply_p4_truncation,
    func_apply_truncation,
    func_p4_prepare_pass,
    func_planar_truncation,
    func_planar_truncation_from,
    func_reset_truncation_reference,
    func_reset_ts,
)
from eden.engine.solvers.nedo.solver import NedoSolver
from eden.engine.solvers.nedo.stepper import NedoLearnedStepper


@ieee_kernel
@qd.kernel
def kernel_reset_truncation_reference(sizes: qd.template(), pos: qd.Tensor, state: NedoTruncationState):
    func_reset_truncation_reference(sizes, pos, state)


@ieee_kernel
@qd.kernel
def kernel_reset_ts(sizes: qd.template(), state: NedoTruncationState):
    func_reset_ts(sizes, state)


@ieee_kernel
@qd.kernel
def kernel_planar_truncation(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    gamma: qd.f32,
):
    func_planar_truncation(sizes, topology, pairs, state, gamma)


@ieee_kernel
@qd.kernel
def kernel_planar_truncation_from(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    origin: qd.Tensor,
    delta: qd.Tensor,
    state: NedoTruncationState,
    gamma: qd.f32,
):
    func_planar_truncation_from(sizes, topology, pairs, origin, delta, state.ts_bits, gamma)


@ieee_kernel
@qd.kernel
def kernel_planar_truncation_masked(
    sizes: qd.template(),
    topology: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    state: NedoTruncationState,
    gamma: qd.f32,
    active_envs: qd.Tensor,
):
    func_planar_truncation_from(
        sizes, topology, pairs, state.ref_pos, state.displacement, state.ts_bits, gamma, True, active_envs
    )


@ieee_kernel
@qd.kernel
def kernel_apply_truncation(sizes: qd.template(), state: NedoTruncationState, pos: qd.Tensor, max_displacement: qd.f32):
    func_apply_truncation(sizes, state, pos, max_displacement)


@ieee_kernel
@qd.kernel
def kernel_apply_incremental_truncation(
    sizes: qd.template(),
    state: NedoTruncationState,
    origin: qd.Tensor,
    delta: qd.Tensor,
    pos: qd.Tensor,
    max_displacement: qd.f32,
):
    func_apply_incremental_truncation(sizes, state, origin, delta, pos, max_displacement, False)


@ieee_kernel
@qd.kernel
def kernel_p4_prepare_pass(
    sizes: qd.template(),
    pos: qd.Tensor,
    state: NedoTruncationState,
    active_envs: qd.Tensor,
    next_refresh: qd.Tensor,
):
    func_p4_prepare_pass(sizes, pos, state, active_envs, next_refresh)


@ieee_kernel
@qd.kernel
def kernel_apply_p4_truncation(
    sizes: qd.template(),
    state: NedoTruncationState,
    pos: qd.Tensor,
    max_displacement: qd.f32,
    next_refresh: qd.Tensor,
):
    func_apply_p4_truncation(sizes, state, pos, max_displacement, False, None, next_refresh)


@ieee_kernel
@qd.kernel
def kernel_apply_p4_truncation_masked(
    sizes: qd.template(),
    state: NedoTruncationState,
    pos: qd.Tensor,
    max_displacement: qd.f32,
    active_envs: qd.Tensor,
    next_refresh: qd.Tensor,
):
    func_apply_p4_truncation(sizes, state, pos, max_displacement, True, active_envs, next_refresh)


def reset_reference(truncation: Truncation, pos: qd.Tensor) -> None:
    """Set the reference to ``pos`` and the displacement to zero."""
    with without_fast_math():
        kernel_reset_truncation_reference(truncation.sizes, pos, truncation.state)


def truncate(truncation: Truncation, pos: qd.Tensor) -> None:
    """Truncate the displacement against the pairs of the last detection and write ``pos``."""
    with without_fast_math():
        if truncation.self_contact is None:
            kernel_reset_ts(truncation.sizes, truncation.state)
        else:
            sc = truncation.self_contact
            kernel_planar_truncation(sc.sizes, sc.topology_data, sc.pairs, truncation.state, truncation.relaxation)
        kernel_apply_truncation(truncation.sizes, truncation.state, pos, truncation.max_displacement)


def truncate_incremental(truncation: Truncation, pos: qd.Tensor, origin: qd.Tensor, delta: qd.Tensor) -> None:
    """Incremental DAT from ``origin`` along ``delta`` against the pairs of the last detection, clamped to stay
    inside ``|pos - ref_pos| <= max_displacement``, writing ``pos`` and ``state.displacement``.
    """
    with without_fast_math():
        if truncation.self_contact is None:
            kernel_reset_ts(truncation.sizes, truncation.state)
        else:
            sc = truncation.self_contact
            kernel_planar_truncation_from(
                sc.sizes, sc.topology_data, sc.pairs, origin, delta, truncation.state, truncation.relaxation
            )
        kernel_apply_incremental_truncation(
            truncation.sizes, truncation.state, origin, delta, pos, truncation.max_displacement
        )


def truncate_p4_pass(
    truncation: Truncation, pos: qd.Tensor, next_refresh: qd.Tensor, active_envs: qd.Tensor | None = None
) -> None:
    """Project once and mark environments that hit their displacement limit.

    The initial pass clears ``next_refresh``. For masked passes, ``p4_prepare_pass`` clears it first.
    """
    if truncation.self_contact is None:
        raise ValueError("truncate_p4_pass requires self_contact to be enabled.")
    with without_fast_math():
        sc = truncation.self_contact
        if active_envs is None:
            next_refresh.fill(0)
            kernel_planar_truncation(sc.sizes, sc.topology_data, sc.pairs, truncation.state, truncation.relaxation)
            kernel_apply_p4_truncation(
                truncation.sizes, truncation.state, pos, truncation.max_displacement, next_refresh
            )
        else:
            kernel_planar_truncation_masked(
                sc.sizes, sc.topology_data, sc.pairs, truncation.state, truncation.relaxation, active_envs
            )
            kernel_apply_p4_truncation_masked(
                truncation.sizes, truncation.state, pos, truncation.max_displacement, active_envs, next_refresh
            )


def p4_prepare_pass(truncation: Truncation, pos: qd.Tensor, active_envs: qd.Tensor, next_refresh: qd.Tensor) -> None:
    """Reset ``ref_pos`` to ``pos`` and ``displacement`` to ``target - pos`` for active P4 refresh environments."""
    with without_fast_math():
        kernel_p4_prepare_pass(truncation.sizes, pos, truncation.state, active_envs, next_refresh)


def truncation_fractions(truncation: Truncation) -> np.ndarray:
    """The ``t`` of the last truncation, [N, B] float32 (copies device memory)."""
    return np.ascontiguousarray(truncation.state.ts_bits.to_numpy()).view(np.float32)


def pair_lists(contact: SelfContact, env: int = 0) -> dict[str, np.ndarray]:
    """Copy the stored pairs, raw counts and overflow flags for one environment in row and slot order."""
    V, E = contact.topology.particle_count, contact.topology.edge_count
    out = {}
    for kind, partners, counts, rows, cap in (
        ("vt", contact.pairs.vt_tri, contact.pairs.vt_count, V, contact.sizes.vt_capacity),
        ("ee", contact.pairs.ee_edge, contact.pairs.ee_count, E, contact.sizes.ee_capacity),
    ):
        count = counts.to_numpy()[:rows, env].astype(np.int64)
        stored = np.minimum(count, cap)
        table = partners.to_numpy()[:rows, :, env]
        row_ids = np.repeat(np.arange(rows), stored)
        slot_ids = np.concatenate([np.arange(s) for s in stored]) if rows else np.zeros(0, np.int64)
        if contact.sizes.counting:
            offsets = getattr(contact.pairs, kind + "_offset").to_numpy()[:, env]
            ids = table.reshape(-1)[offsets[row_ids] + slot_ids.astype(int)]
        else:
            ids = table[row_ids, slot_ids]
        out[f"{kind}_pairs"] = np.stack([row_ids, ids], axis=1).astype(np.int32)
        out[f"{kind}_count"] = count.astype(np.int32)
    out["overflow"] = int(contact.pairs.overflow.to_numpy()[env])
    return out


def detect_self_contact(
    stepper: NedoLearnedStepper, solver: "NedoSolver", pos, active_envs: qd.Tensor | None = None
) -> None:
    """Run self-contact detection separately with the same error codes as the fused step."""
    stepper.self_contact.detect(
        pos,
        errno=solver.nedo_state.errno,
        vt_error=stepper._vt_overflow_code,
        ee_error=stepper._ee_overflow_code,
        active_envs=active_envs,
    )
