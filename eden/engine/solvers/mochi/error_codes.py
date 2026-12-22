"""Error flags the MochiSolver's kernels raise in the per-environment ``errno`` field of its kinematic tree."""

from enum import auto

from genesis.engine.solvers.base_solver import ERROR_CODE


class MochiErrorCode(ERROR_CODE):
    """The error flags of the MochiSolver (see ``ErrnoMixin.register_errors``), as Genesis' ``RIGID_ERROR_CODE`` are the
    RigidSolver's: each takes a bit of the solver's own ``errno`` above those of the backward pass.
    """

    OVERFLOW_MOCHI_CONTACT_PAIRS = auto()
    OVERFLOW_MOCHI_CONTACTS = auto()
    OVERFLOW_MOCHI_FRICTION_ANCHORS = auto()
    MOCHI_DIVERGED = auto()
