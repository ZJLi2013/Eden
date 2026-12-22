"""Unit tests for the 3x3 Lie-algebra and symmetric-projection helpers in ``eden.engine.solvers.mochi.lie``."""

import genesis as gs
import genesis.utils.geom as gu
import numpy as np
import pytest
import quadrants as qd

from eden.engine.solvers.mochi.lie import (
    d_rotvec_d_right_increment,
    is_spd3,
    project_sym_above3,
    project_sym_psd3,
)
from tests.support.asserts import assert_allclose


@qd.kernel
def _kernel_test_spd_and_project(
    S_in: qd.types.ndarray(dtype=qd.f64, ndim=2),
    F_in: qd.types.ndarray(dtype=qd.f64, ndim=2),
    out_spd: qd.types.ndarray(dtype=qd.i32, ndim=1),
    out_above: qd.types.ndarray(dtype=qd.f64, ndim=2),
    out_psd: qd.types.ndarray(dtype=qd.f64, ndim=2),
):
    S = qd.Matrix.zero(gs.qd_float, 3, 3)
    F = qd.Matrix.zero(gs.qd_float, 3, 3)
    for i, j in qd.static(qd.ndrange(3, 3)):
        S[i, j] = S_in[i, j]
        F[i, j] = F_in[i, j]
    out_spd[0] = 1 if is_spd3(S) else 0
    A = project_sym_above3(S, F)
    P = project_sym_psd3(S, 1e-12)
    for i, j in qd.static(qd.ndrange(3, 3)):
        out_above[i, j] = A[i, j]
        out_psd[i, j] = P[i, j]


def _eval_lie_ops(S: np.ndarray, F: np.ndarray):
    out_spd = np.zeros((1,), dtype=np.int32)
    out_above = np.zeros((3, 3), dtype=np.float64)
    out_psd = np.zeros((3, 3), dtype=np.float64)
    _kernel_test_spd_and_project(
        np.ascontiguousarray(S, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.float64),
        out_spd,
        out_above,
        out_psd,
    )
    return bool(out_spd[0]), out_above, out_psd


@pytest.mark.precision("64")
def test_is_spd3_and_project_sym_above3():
    F = np.diag([0.5, 1.0, 2.0])

    # Strictly above F: returned untouched.
    S_above = np.array([[2.0, 0.2, -0.1], [0.2, 3.0, 0.3], [-0.1, 0.3, 4.0]])
    spd, proj_above, proj_psd = _eval_lie_ops(S_above, F)
    assert spd
    assert_allclose(proj_above, S_above, tol=1e-15)
    assert_allclose(proj_psd, S_above, tol=1e-15)

    # Indefinite matrix (mimics rotational inertia Hessian beyond pi/2 spin per step):
    # project_sym_above3 raises S - F above a positive floor; project_sym_psd3 clamps negative eigenvalues to eps.
    S_indef = np.array([[-3.0, 0.5, 0.2], [0.5, 0.2, -0.4], [0.2, -0.4, 5.0]])
    spd, proj_above, proj_psd = _eval_lie_ops(S_indef, F)
    assert not spd
    assert_allclose(proj_above, proj_above.T, tol=1e-14)
    assert_allclose(proj_psd, proj_psd.T, tol=1e-14)
    eig_excess = np.linalg.eigvalsh(proj_above - F)
    assert (eig_excess > 0.0).all()
    eig_psd = np.linalg.eigvalsh(proj_psd)
    assert (eig_psd >= 1e-12 - 1e-15).all()
    # Eigenvalue already well above F is preserved cleanly when S and F share eigenvectors.
    S_diag = np.diag([-1.0, 0.5, 6.0])
    _, proj_diag, _ = _eval_lie_ops(S_diag, F)
    assert proj_diag[0, 0] > F[0, 0]
    assert proj_diag[1, 1] > F[1, 1]
    assert_allclose(proj_diag[2, 2], 6.0, tol=1e-13)


@qd.kernel
def _kernel_eval_d_rotvec_right(
    r_in: qd.types.ndarray(dtype=qd.f64, ndim=1),
    out_J: qd.types.ndarray(dtype=qd.f64, ndim=2),
):
    r = qd.Vector([r_in[0], r_in[1], r_in[2]], dt=gs.qd_float)
    J = d_rotvec_d_right_increment(r)
    for i, j in qd.static(qd.ndrange(3, 3)):
        out_J[i, j] = J[i, j]


@pytest.mark.precision("64")
def test_d_rotvec_d_right_increment_matches_finite_differences():
    """Verify inverse right Jacobian of SO(3) against central FD of log(exp(r) * exp(theta))."""
    eps = 1e-7
    for r in (
        np.array([0.0, 0.0, 0.0]),
        np.array([1e-5, -2e-5, 3e-5]),
        np.array([0.01, -0.02, 0.015]),
        np.array([0.4, -0.3, 0.2]),
        np.array([1.2, -0.8, 0.9]),
    ):
        J = np.zeros((3, 3), dtype=np.float64)
        _kernel_eval_d_rotvec_right(np.ascontiguousarray(r, dtype=np.float64), J)
        q_r = gu.rotvec_to_quat(r)
        J_fd = np.zeros((3, 3), dtype=np.float64)
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = eps
            r_p = gu.quat_to_rotvec(gu.transform_quat_by_quat(gu.rotvec_to_quat(delta), q_r))
            r_m = gu.quat_to_rotvec(gu.transform_quat_by_quat(gu.rotvec_to_quat(-delta), q_r))
            J_fd[:, axis] = (r_p - r_m) / (2.0 * eps)
        assert_allclose(J, J_fd, atol=1e-7, rtol=1e-7)
        # Right Jacobian inverse always satisfies J^T r = r.
        assert_allclose(J.T @ r, r, atol=1e-13, rtol=0.0)
