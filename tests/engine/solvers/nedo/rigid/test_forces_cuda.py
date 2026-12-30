"""The rigid objective of a NeDO step on CUDA, where its start and force kernels run as CUDA graphs (``graph=True``).

Checked here: each phase against the PR's CPU float32 recordings within twice the PR's own CUDA-vs-CPU difference, the
graph kernels against the same loops run as plain kernels bit for bit over several calls (replays included), reruns
bit for bit, and one environment alone against the same environment in a batch, bit for bit.
"""

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch

import eden as en
from eden.engine.solvers.nedo.data import NedoBodies, NedoBodiesInfo, NedoJointsInfo
from eden.engine.solvers.nedo.optimizer import INITIALIZATIONS
from eden.engine.solvers.nedo.rigid.forces import (
    NedoRigidForceBuffers,
    NedoRigidForceParams,
    func_nedo_rigid_forces,
    func_nedo_rigid_start,
)
from tests.engine.solvers.nedo.rigid.examples import xyzw_to_wxyz_pose
from tests.engine.solvers.nedo.rigid.test_forces import (
    RIGID_SCENES,
    _batch_run,
    _scene_recording,
    gravity_array,
    newton_structs,
    per_env,
    phase_tolerances,
    rigid_pass,
    scalar,
    worst_errors,
)

if not torch.cuda.is_available():
    pytest.skip("the CUDA graphs run on CUDA, and torch sees no device", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def genesis_on_cuda():
    """Initialize Genesis on CUDA in single precision for this module, then leave it as the suite's session fixture
    (``tests/conftest.py``) left it.
    """
    gs.destroy()
    gs.init(backend=gs.cuda, precision="32", seed=0, logging_level="warning", theme="raw")
    yield
    gs.destroy()
    en.init(debug=True)


@pytest.mark.parametrize("scene", RIGID_SCENES)
def test_each_phase_matches_the_pr_cpu_recording(scene):
    """Each phase fed its recorded inputs, on CUDA: within the CPU tolerance (1e-6 abs, the term tolerance with its
    floor) or, under fast math, twice the PR's own CUDA-vs-CPU difference on the same inputs, whichever is larger.
    """
    port, spread, detail = worst_errors(scene)
    tolerance = phase_tolerances(spread, _scene_recording(scene)[2])
    for name, value in port.items():
        assert value <= tolerance[name], (scene, name, port, spread, detail)


@qd.kernel
def _plain_start(
    sizes: qd.template(),
    initialization: qd.template(),
    dt: qd.Tensor,
    gravity: qd.Tensor,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
):
    func_nedo_rigid_start(sizes, initialization, dt, gravity, bodies, bodies_info, joints)


@qd.kernel
def _plain_forces(
    sizes: qd.template(),
    terms: qd.template(),
    dt: qd.Tensor,
    params: NedoRigidForceParams,
    bodies: NedoBodies,
    bodies_info: NedoBodiesInfo,
    joints: NedoJointsInfo,
    buffers: NedoRigidForceBuffers,
):
    func_nedo_rigid_forces(sizes, terms, dt, params, bodies, bodies_info, joints, buffers)


@pytest.mark.parametrize("scene", ("rigid_chain", "grasp"))
def test_graph_kernels_equal_their_plain_loops(scene):
    """The graph=True start and force kernels, called four times on changing inputs (one capture, three replays), give
    the bits of the same loops launched as a plain kernel.
    """
    model, run, dt = _scene_recording(scene)
    results = {}
    for mode in ("graph", "plain"):
        bodies, info, joints = newton_structs(model, 2)
        rigid = rigid_pass(model, 2)
        step, gravity = scalar(dt), gravity_array(model["model/gravity"][0], 2)
        outputs = []
        for prefix in sorted({key.split("/")[0] + "/" for key in run if key.startswith("step")})[:4]:
            for array, key in (
                (bodies.q, "init/body_q_in"),
                (bodies.vel, "init/body_qd_in"),
                (bodies.f, "init/body_f"),
                (bodies.q_prev, "init/body_q_prev_in"),
                (bodies.adaptive_scale, "init/body_adaptive_scale"),
                (bodies.joint_target_q, "pre/joint_target_q"),
            ):
                v = (
                    xyzw_to_wxyz_pose(run[prefix + key])
                    if key in ("init/body_q_in", "init/body_q_prev_in")
                    else run[prefix + key].numpy()
                )
                array.from_numpy(per_env(v, 2))
            if mode == "graph":
                rigid.start(bodies, info, joints, step, gravity)
            else:
                initialization = INITIALIZATIONS[rigid.initialization]
                _plain_start(rigid.sizes, initialization, step, gravity, bodies, info, joints)
            bodies.q.from_numpy(per_env(xyzw_to_wxyz_pose(run[prefix + "it00/forces/body_q"]), 2))
            if mode == "graph":
                rigid.evaluate(bodies, info, joints, step)
            else:
                args = (rigid.sizes, rigid.default_terms, step, rigid.params, bodies, info, joints, rigid.buffers)
                _plain_forces(*args)
            outputs.append(
                [
                    array.to_numpy()
                    for array in (
                        bodies.q,
                        bodies.vel,
                        bodies.inertia_q,
                        bodies.q_start,
                        bodies.qd_start,
                        bodies.joint_angle_prev,
                        rigid.buffers.joint_force,
                        rigid.buffers.joint_torque,
                        rigid.force,
                        rigid.torque,
                    )
                ]
            )
        results[mode] = outputs
    for call, (graph, plain) in enumerate(zip(results["graph"], results["plain"], strict=True)):
        for i, (a, b) in enumerate(zip(graph, plain, strict=True)):
            np.testing.assert_array_equal(a, b, err_msg=f"call {call}, output {i}")


@pytest.mark.parametrize("scene", ("rigid_chain", "grasp"))
def test_reruns_and_batches_give_the_same_bits(scene):
    """Three reruns give the same bits, and environment ``b`` run alone gives the bits of environment ``b`` in a batch
    of 4 whose environments differ, every output included.
    """
    batch = _batch_run(scene, [0, 1, 2, 3])
    for _ in range(2):
        again = _batch_run(scene, [0, 1, 2, 3])
        for key, value in batch.items():
            np.testing.assert_array_equal(again[key], value, err_msg=key)
    for b in range(4):
        same_neighbours = _batch_run(scene, [b] * 4)
        alone = _batch_run(scene, [b])
        for key, value in alone.items():
            np.testing.assert_array_equal(batch[key][:, b], same_neighbours[key][:, b], err_msg=f"{key}, env {b}")
            np.testing.assert_array_equal(batch[key][:, b], value[:, 0], err_msg=f"{key}, env {b}")
