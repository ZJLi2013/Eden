"""Phase 5 MochiSolver tests: articulated LBS skins (5a), nested soft actors (5b), and blended outer skins (5c)."""

import dataclasses
from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import quadrants as qd
import torch
import trimesh
from genesis.engine.render_context import DynamicMesh
from genesis.engine.solvers.rigid.data import DynInfo, DynState, RigidInfo
from genesis.utils.data import ArrayItem, DataKind
from genesis.utils.misc import qd_to_numpy, tensor_to_array

from eden.engine.solvers.mochi import MochiOptions, Rod, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.engine.solvers.mochi.data import MochiContactState, MochiInfo, MochiSoftInfo, MochiSoftState, MochiState
from eden.engine.solvers.mochi.equalities import MochiEqualitiesInfo, MochiEqualitiesState
from eden.engine.solvers.mochi.linear_solver import func_matvec, kernel_condense_dense
from eden.engine.solvers.mochi.mochi_solver import (
    _CONSTANT_ARRAYS,
    _SCRATCH_ARRAYS,
    _STRUCTS,
    _kernel_activate_all_envs,
)
from eden.engine.solvers.mochi.skinned import MochiSkinnedInfo, MochiSkinnedState, kernel_skinned_condense_dense
from eden.engine.solvers.mochi.soft import kernel_soft_condense_dense
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions, EntityOptions, PlaneOptions, SphereOptions
from eden.options.materials import MochiElasticMaterialOptions, MochiRigidMaterialOptions
from tests.support.asserts import assert_allclose

# ------------------------------------------------------------------------------------
# ----------------------------------- test helpers -----------------------------------
# ------------------------------------------------------------------------------------


def _write_mjcf(tmp_path: Path, name: str, xml: str) -> str:
    path = tmp_path / name
    path.write_text(xml)
    return str(path)


def _two_link_revolute_mjcf(tmp_path: Path, *, with_collision: bool = True, damping: float = 0.0) -> str:
    """Two-link articulated arm along +X with a revolute joint around Y at x=0.15, z=0.25."""
    col_attr = 'contype="1" conaffinity="1"' if with_collision else 'contype="0" conaffinity="0"'
    return _write_mjcf(
        tmp_path,
        f"two_link_rev_{int(with_collision)}_{damping:g}.xml",
        f"""
        <mujoco model="two_link_rev">
          <worldbody>
            <body name="base" pos="0 0 0.25">
              <geom type="box" pos="0.075 0 0" size="0.065 0.02 0.02" density="500" {col_attr}/>
              <body name="tip" pos="0.15 0 0">
                <joint name="j1" type="hinge" axis="0 1 0" damping="{damping}" armature="0.01"/>
                <geom type="box" pos="0.075 0 0" size="0.065 0.02 0.02" density="500" {col_attr}/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
    )


def _single_slide_mjcf(tmp_path: Path, *, with_collision: bool = False) -> str:
    """Single prismatic link moving along Z, starting at z=0.25."""
    col_attr = 'contype="1" conaffinity="1"' if with_collision else 'contype="0" conaffinity="0"'
    return _write_mjcf(
        tmp_path,
        f"single_slide_{int(with_collision)}.xml",
        f"""
        <mujoco model="single_slide">
          <worldbody>
            <body name="mount" pos="0 0 0.25">
              <geom type="box" size="0.02 0.02 0.02" density="500" contype="0" conaffinity="0"/>
              <body name="slider" pos="0 0 0">
                <joint name="slide_z" type="slide" axis="0 0 1" armature="0.05"/>
                <geom type="box" size="0.03 0.03 0.02" density="500" {col_attr}/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
    )


def _four_link_chain_mjcf(tmp_path: Path) -> str:
    """Four-link chain matching SuperDex `DisablesDefaultContactWithItsLinks`: bone -- tip -- end == far (fixed)."""
    return _write_mjcf(
        tmp_path,
        "four_link_chain.xml",
        """
        <mujoco model="four_link_chain">
          <worldbody>
            <body name="bone" pos="0 0 0.4">
              <geom type="box" size="0.03 0.03 0.03" density="500"/>
              <body name="tip" pos="0.1 0 0">
                <joint name="j_tip" type="hinge" axis="0 1 0" armature="0.01"/>
                <geom type="box" size="0.03 0.03 0.03" density="500"/>
                <body name="end" pos="0.1 0 0">
                  <joint name="j_end" type="hinge" axis="0 1 0" armature="0.01"/>
                  <geom type="box" size="0.03 0.03 0.03" density="500"/>
                  <body name="far" pos="0.1 0 0">
                    <geom type="box" size="0.03 0.03 0.03" density="500"/>
                  </body>
                </body>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
    )


def _two_finger_gripper_mjcf(tmp_path: Path) -> str:
    """Two-finger prismatic gripper with a vertical lift joint and symmetric closing jaws."""
    return _write_mjcf(
        tmp_path,
        "two_finger_gripper.xml",
        """
        <mujoco model="two_finger_gripper">
          <worldbody>
            <body name="palm" pos="0 0 0.25">
              <joint name="lift" type="slide" axis="0 0 1" armature="0.2"/>
              <geom type="box" pos="0 0 0.05" size="0.08 0.03 0.015" density="500" contype="0" conaffinity="0"/>
              <body name="left_finger" pos="-0.065 0 -0.02">
                <joint name="left_slide" type="slide" axis="1 0 0" armature="0.1"/>
                <geom type="box" size="0.008 0.025 0.035" density="500" contype="0" conaffinity="0"/>
              </body>
              <body name="right_finger" pos="0.065 0 -0.02">
                <joint name="right_slide" type="slide" axis="-1 0 0" armature="0.1"/>
                <geom type="box" size="0.008 0.025 0.035" density="500" contype="0" conaffinity="0"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """,
    )


def _box_surface_mesh(center, size):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(center)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


@qd.kernel
def _kernel_shift_qpos(i_q: int, delta: float, rigid_info: RigidInfo):
    rigid_info.qpos[i_q, 0] += delta


@qd.kernel
def _kernel_shift_soft_vert(i_v: int, k: int, delta: float, soft_state: MochiSoftState):
    soft_state.verts_pos[i_v, 0][k] += delta


@qd.kernel
def _kernel_eval_matvec(
    src_in: qd.types.ndarray(),
    dst_out: qd.types.ndarray(),
    dyn_state: DynState,
    dyn_info: DynInfo,
    mochi_info: MochiInfo,
    mochi_state: MochiState,
    contact_state: MochiContactState,
    soft_info: MochiSoftInfo,
    soft_state: MochiSoftState,
    eq_info: MochiEqualitiesInfo,
    eq_state: MochiEqualitiesState,
    skinned_info: MochiSkinnedInfo,
    skinned_state: MochiSkinnedState,
    rigid_config: qd.template(),
    mochi_config: qd.template(),
):
    n_dofs = src_in.shape[0]
    mochi_state.pcg_is_active[0] = True
    for i in range(n_dofs):
        mochi_state.pcg_p[i, 0] = src_in[i]
    func_matvec(
        0,
        True,
        mochi_state.all_envs,
        mochi_state.n_envs_all,
        mochi_state.pcg_p,
        mochi_state.pcg_Ap,
        dyn_state,
        dyn_info,
        mochi_info,
        mochi_state,
        contact_state,
        soft_info,
        soft_state,
        eq_info,
        eq_state,
        skinned_info,
        skinned_state,
        rigid_config,
        mochi_config,
        False,
    )
    for i in range(n_dofs):
        dst_out[i] = mochi_state.pcg_Ap[i, 0]


def _condense_full_H(solver):
    kernel_condense_dense(
        solver.dyn_state,
        solver.dyn_info,
        solver.mochi_info,
        solver.mochi_state,
        solver.contact_state,
        solver.island_state,
        solver.eq_info,
        solver.eq_state,
        solver.rigid_config,
        solver.mochi_config.has_equalities,
        solver.mochi_config.has_spherical_joints,
    )
    if solver.has_soft:
        kernel_soft_condense_dense(
            solver.dyn_state,
            solver.dyn_info,
            solver.mochi_state,
            solver.soft_info,
            solver.soft_state,
            solver.island_state,
            solver.skinned_info,
            solver.rigid_config,
            solver.mochi_config,
        )
    if solver._has_nested_soft or solver._has_skinned:
        kernel_skinned_condense_dense(
            solver.dyn_state,
            solver.dyn_info,
            solver.mochi_info,
            solver.mochi_state,
            solver.soft_info,
            solver.soft_state,
            solver.island_state,
            solver.skinned_info,
            solver.skinned_state,
            solver.rigid_config,
            solver.mochi_config,
        )
    return qd_to_numpy(solver.mochi_state.H_dense)[0].copy()


def _eval_matvec(solver, vec: np.ndarray) -> np.ndarray:
    src = torch.as_tensor(vec, dtype=gs.tc_float, device=gs.device).contiguous()
    dst = torch.zeros_like(src)
    _kernel_eval_matvec(
        src,
        dst,
        solver.dyn_state,
        solver.dyn_info,
        solver.mochi_info,
        solver.mochi_state,
        solver.contact_state,
        solver.soft_info,
        solver.soft_state,
        solver.eq_info,
        solver.eq_state,
        solver.skinned_info,
        solver.skinned_state,
        solver.rigid_config,
        solver.mochi_config,
    )
    return tensor_to_array(dst)


def _assemble_obj_res(solver, *, assem_dres: bool = False):
    _kernel_activate_all_envs(solver.mochi_state, solver.rigid_config)
    solver._assemble(assem_res=True, assem_dres=assem_dres, skip_ls_done=False)
    obj = float(qd_to_numpy(solver.mochi_state.obj)[0])
    res = qd_to_numpy(solver.mochi_state.res)[:, 0].copy()
    return obj, res


# ------------------------------------------------------------------------------------
# ------------------------------ 5a: Articulated LBS skins ---------------------------
# ------------------------------------------------------------------------------------


@pytest.mark.precision("64")
def test_lbs_skin_kinematics_and_render(tmp_path):
    """LBS skin vertices match analytic T_l(q) T_{l,0}^{-1} blend and emit DynamicMesh shapes for rendering."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(n_newton_iterations=4),
        show_viewer=False,
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(),
    )
    verts, faces = _box_surface_mesh(center=(0.15, 0.0, 0.25), size=(0.24, 0.05, 0.05))
    # Smooth linear blend weights across the hinge at x = 0.15.
    w_tip = np.clip((verts[:, 0] - 0.08) / 0.14, 0.0, 1.0)
    w_base = 1.0 - w_tip
    bone_links = np.tile(np.array(["base", "tip"], dtype=object), (len(verts), 1))
    bone_weights = np.stack([w_base, w_tip], axis=-1)
    skin_idx = arm.attach_skinned_mesh(
        verts,
        faces,
        bone_links=bone_links,
        bone_weights=bone_weights,
        surface=gs.surfaces.Default(color=(0.8, 0.4, 0.2)),
    )
    assert skin_idx == 0
    assert arm.n_skins == 1

    scene.build()
    # At build pose q = 0, LBS reproduces rest vertices identically.
    assert_allclose(tensor_to_array(arm.get_skinned_vertices_position(0)), verts, atol=1e-12)

    # Rotate joint by +0.6 rad around Y at hinge (0.15, 0.0, 0.25).
    theta = 0.6
    arm.set_dofs_position(np.array([theta]))
    actual = tensor_to_array(arm.get_skinned_vertices_position(0))

    c, s = np.cos(theta), np.sin(theta)
    R_y = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    hinge = np.array([0.15, 0.0, 0.25])
    x_tip = hinge + (verts - hinge) @ R_y.T
    expected = w_base[:, None] * verts + w_tip[:, None] * x_tip
    assert_allclose(actual, expected, atol=1e-12)

    # Render context registers the skin as a DynamicMesh and writes float32 positions into _skinned_vverts_render.
    solver = scene.mochi_solver
    (mesh,) = [shape for shape in solver.render_context.get_shapes() if isinstance(shape, DynamicMesh)]
    render_verts = tensor_to_array(mesh.verts[0][mesh.verts_idx]).astype(np.float64)
    assert_allclose(render_verts, expected, atol=1e-6)


@pytest.mark.precision("64")
def test_lbs_skin_contact_gradient_and_hessian_fd(tmp_path):
    """5a LBS skin contact: exact FD gradient, exact prismatic FD Hessian, and H_dense @ v == func_matvec(v)."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=4,
            linear_solver="ldlt",
            linesearch_type="armijo",
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    # Skin hangs down to z = 0.02 so moving slide_z to -0.025 presses it into the z = 0 plane.
    verts, faces = _box_surface_mesh(center=(0.0, 0.0, 0.045), size=(0.06, 0.06, 0.05))
    slider.attach_skinned_mesh(verts, faces, link="slider")
    scene.add_entity(
        gs.morphs.Sphere(radius=0.03, pos=(0.0, 0.0, 0.085)),
        material=mochi_materials.Rigid(rho=500.0, penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    scene.build()
    slider.set_dofs_position(np.array([-0.025]))
    scene.step()

    solver = scene.mochi_solver
    # Check active skin contact hits exist.
    _assemble_obj_res(solver, assem_dres=True)
    assert int(qd_to_numpy(solver.skinned_state.n_skin_hits)[0]) > 0

    H = _condense_full_H(solver)
    _, res0 = _assemble_obj_res(solver, assem_dres=True)
    n_dofs = solver.n_dofs_total
    assert n_dofs == 7  # 1 prismatic + 6 free ball DOFs

    # 1. Symmetry & SPD.
    scale = np.abs(H).max()
    assert_allclose(H, H.T, atol=1e-10 * scale, rtol=0.0)
    assert np.linalg.eigvalsh(0.5 * (H + H.T)).min() > 0.0

    # 2. Dense vs matrix-free matvec exact agreement.
    rng = np.random.default_rng(7)
    v = rng.standard_normal(n_dofs)
    assert_allclose(_eval_matvec(solver, v), H @ v, atol=1e-10 * scale, rtol=0.0)

    # 3. Central FD of obj -> res AND res -> H along prismatic slider DOF 0.
    eps = 1e-6
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    obj_p, res_p = _assemble_obj_res(solver, assem_dres=False)
    _kernel_shift_qpos(0, -2.0 * eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    obj_m, res_m = _assemble_obj_res(solver, assem_dres=False)
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)

    grad_fd_0 = (obj_p - obj_m) / (2.0 * eps)
    assert_allclose(res0[0], grad_fd_0, atol=1e-5 * max(1.0, abs(res0[0])), rtol=1e-5)
    H_fd_col0 = (res_p - res_m) / (2.0 * eps)
    assert_allclose(H[:, 0], H_fd_col0, atol=1e-5 * scale, rtol=0.0)


@pytest.mark.precision("64")
def test_lbs_skin_dynamic_strike_ldlt_pcg_parity(tmp_path):
    """Swinging skinned pendulum (zero rigid collision geoms) strikes a dynamic ball; ldlt == pcg."""
    results = {}
    for linear_solver in ("ldlt", "pcg"):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
            mochi_options=MochiOptions(
                n_newton_iterations=8,
                linear_solver=linear_solver,
                linear_tolerance_strategy="constant",
                n_pcg_iterations=50,
                pcg_rel_tol=1e-12,
                pcg_abs_tol=1e-12,
            ),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=0.3))
        arm = scene.add_entity(
            gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)),
            material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=0.3),
        )
        verts, faces = _box_surface_mesh(center=(0.24, 0.0, 0.25), size=(0.12, 0.05, 0.05))
        arm.attach_skinned_mesh(verts, faces, link="tip")
        ball = scene.add_entity(
            gs.morphs.Sphere(radius=0.07, pos=(0.17, 0.0, 0.07)),
            material=mochi_materials.Rigid(rho=500.0, penalty_coefficient=1e6, friction=0.3),
        )
        scene.build()
        # Swing arm down to strike the ball on the ground.
        arm.set_dofs_position(np.array([0.8]))
        arm.set_dofs_velocity(np.array([4.0]))
        for _ in range(30):
            scene.step()
        results[linear_solver] = (
            tensor_to_array(ball.get_pos()).copy(),
            tensor_to_array(arm.get_dofs_position()).copy(),
        )

    ball_pos_ldlt, arm_q_ldlt = results["ldlt"]
    ball_pos_pcg, arm_q_pcg = results["pcg"]
    # The skinned tip struck the ball and knocked it away from x = 0.17.
    assert np.linalg.norm(ball_pos_ldlt[:2] - np.array([0.17, 0.0])) > 0.02
    assert_allclose(ball_pos_ldlt, ball_pos_pcg, atol=1e-6)
    assert_allclose(arm_q_ldlt, arm_q_pcg, atol=1e-6)


# ------------------------------------------------------------------------------------
# ------------------------------ 5b: Nested soft actors ------------------------------
# ------------------------------------------------------------------------------------


@pytest.mark.precision("64")
def test_nested_soft_validation(tmp_path):
    """Fail-fast validation on attach_nested matching upstream mochi_soft_skinned_test.cpp."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(),
        show_viewer=False,
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path)),
        material=mochi_materials.Rigid(),
    )
    other = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.5, 0.5)), material=mochi_materials.Rigid()
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.06, 0.04, 0.04), pos=(0.22, 0.0, 0.25), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=5e4, nu=0.4, rho=1000.0, collider_type="none"),
    )
    rod = scene.add_entity(
        Rod(points=np.array([[0.0, 0.0, 0.5], [0.1, 0.0, 0.5], [0.2, 0.0, 0.5]]), radius=0.01),
        material=mochi_materials.Rod(E=1e6),
    )

    with pytest.raises(Exception, match="tetrahedral"):
        rod.attach_nested(arm, [0], link="tip")
    with pytest.raises(Exception, match="non-empty"):
        pad.attach_nested(arm, [], link="tip")
    with pytest.raises(Exception, match="within"):
        pad.attach_nested(arm, [9999], link="tip")
    with pytest.raises(Exception, match="gravity_mode"):
        pad.attach_nested(arm, [0], link="tip", gravity_mode="unposed")
    with pytest.raises(Exception, match="stress_mode"):
        pad.attach_nested(arm, [0], link="tip", stress_mode="bogus")
    with pytest.raises(Exception, match="inertia_mode"):
        pad.attach_nested(arm, [0], link="tip", inertia_mode="bogus")
    with pytest.raises(Exception, match="at least one"):
        pad.attach_nested(arm, [0], link="tip", has_stress=False, has_inertia=False, has_gravity=False)
    with pytest.raises(Exception, match="has no link"):
        pad.attach_nested(arm, [0], link="nonexistent")
    with pytest.raises(Exception, match="belongs to entity"):
        pad.attach_nested(arm, [0], link=other.base_link)

    # Valid attach succeeds, then conflicting APIs raise.
    pad.attach_nested(arm, [0], link="tip")
    with pytest.raises(Exception, match="already attached"):
        pad.attach_nested(arm, [0], link="tip")
    with pytest.raises(Exception, match="nested soft actor"):
        pad.attach_to_link(arm.get_link("tip"), [0])


@pytest.mark.precision("64")
def test_nested_soft_stress_mode_auto_and_default_contact_exclusions(tmp_path):
    """Mirrors SuperDex `DisablesDefaultContactWithItsLinks` and `stress_mode='auto'` resolution."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(),
        show_viewer=False,
    )
    chain = scene.add_entity(
        gs.morphs.MJCF(file=_four_link_chain_mjcf(tmp_path)),
        material=mochi_materials.Rigid(),
    )
    # Pad 0: bound to 'tip' (link 1) -> unposed stress, disabled vs bone/tip/end, enabled vs far.
    pad_tip = scene.add_entity(
        gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0.1, 0.0, 0.4), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=5e4, collider_type="none"),
    )
    # Pad 1: bound to 'far' (link 3, welded to 'end') -> unposed stress, disabled vs tip/end/far, enabled vs bone.
    pad_far = scene.add_entity(
        gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0.3, 0.0, 0.4), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=5e4, collider_type="none"),
    )
    # Pad 2: spanning 'tip' (link 1) and 'end' (link 2) across movable joint -> posed stress.
    pad_span = scene.add_entity(
        gs.morphs.Box(size=(0.08, 0.04, 0.04), pos=(0.15, 0.0, 0.4), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=5e4, collider_type="none"),
    )

    pad_tip.attach_nested(chain, [0], link="tip", stress_mode="auto")
    # Bind pad_far to both 'end' and 'far' (same welded group) with constrained node 0 on 'far'.
    n_far = pad_far.n_vertices
    far_links = np.full(n_far, "end", dtype=object)
    far_links[0] = "far"
    pad_far.attach_nested(chain, [0], bone_links=far_links, stress_mode="auto")

    n_span = pad_span.n_vertices
    span_links = np.tile(np.array(["tip", "end"], dtype=object), (n_span, 1))
    w_end = np.clip((pad_span.init_positions[:, 0] - 0.11) / 0.08, 0.0, 1.0)
    span_weights = np.stack([1.0 - w_end, w_end], axis=-1)
    pad_span.attach_nested(chain, [0], bone_links=span_links, bone_weights=span_weights, stress_mode="auto")

    scene.build()
    solver = scene.mochi_solver
    stress_posed = qd_to_numpy(solver.skinned_info.soft_stress_posed)
    assert bool(stress_posed[pad_tip.idx_in_solver]) is False
    assert bool(stress_posed[pad_far.idx_in_solver]) is False
    assert bool(stress_posed[pad_span.idx_in_solver]) is True

    # Check default soft-link contact filter matches upstream expected table.
    pair_enabled = qd_to_numpy(solver.soft_info.entities_links_pair_enabled)
    link_ids = [chain.get_link(n).idx for n in ("bone", "tip", "end", "far")]
    assert [bool(pair_enabled[pad_tip.idx_in_solver, i_l]) for i_l in link_ids] == [False, False, False, True]
    assert [bool(pair_enabled[pad_far.idx_in_solver, i_l]) for i_l in link_ids] == [True, False, False, False]


@pytest.mark.precision("64")
def test_nested_soft_single_link_fd_and_momentum(tmp_path):
    """5b single-link nested pad: exact gradient/Hessian FD + matvec parity + posed-inertia momentum coupling."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=6,
            linear_solver="ldlt",
            linesearch_type="armijo",
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.045), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(
            E=2e4,
            nu=0.35,
            rho=1000.0,
            penalty_coefficient=1e5,
            friction=0.0,
            viscous_friction=0.0,
            collider_type="none",
        ),
    )
    verts = pad.init_positions
    top = np.where(verts[:, 2] > verts[:, 2].max() - 1e-4)[0]
    slider.attach_nested_soft_actor(pad, top, link="slider", stress_mode="auto", inertia_mode="posed")
    scene.build()
    # Press the pad gently (0.5 mm) into the z = 0 plane so contact, posed inertia, posed gravity, and unposed stress
    # are all active while every tetrahedron stays in the unprojected elastic regime where H_uu == d(res_u)/du exactly.
    slider.set_dofs_position(np.array([-0.0205]))
    scene.step()

    solver = scene.mochi_solver
    assert bool(qd_to_numpy(solver.skinned_info.soft_stress_posed)[0]) is False
    assert bool(qd_to_numpy(solver.skinned_info.soft_inertia_posed)[0]) is True

    _, res0 = _assemble_obj_res(solver, assem_dres=True)
    assert int(qd_to_numpy(solver.soft_state.n_soft_hits)[0]) > 0
    H = _condense_full_H(solver)
    n_dofs = solver.n_dofs_total
    free = np.ones(n_dofs, dtype=bool)
    free[(solver.n_dofs + 3 * top[:, None] + np.arange(3)[None, :]).reshape(-1)] = False

    scale = np.abs(H).max()
    assert_allclose(H, H.T, atol=1e-9 * scale, rtol=0.0)
    assert np.linalg.eigvalsh(0.5 * (H + H.T)[np.ix_(free, free)]).min() > 0.0

    # H_dense @ v == func_matvec(v) on free DOFs.
    rng = np.random.default_rng(11)
    v = rng.standard_normal(n_dofs)
    v[~free] = 0.0
    assert_allclose(_eval_matvec(solver, v)[free], (H @ v)[free], atol=1e-9 * scale, rtol=0.0)

    # Full central FD check across prismatic DOF 0 and all free soft DOFs (exact because prismatic J_q is constant).
    eps = 1e-6
    H_fd = np.zeros_like(H)
    grad_fd = np.zeros(n_dofs)
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    op, rp = _assemble_obj_res(solver)
    _kernel_shift_qpos(0, -2.0 * eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    om, rm = _assemble_obj_res(solver)
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    grad_fd[0] = (op - om) / (2.0 * eps)
    H_fd[:, 0] = (rp - rm) / (2.0 * eps)

    for i_v in range(pad.n_vertices):
        if i_v in top:
            continue
        for k in range(3):
            col = solver.n_dofs + 3 * i_v + k
            _kernel_shift_soft_vert(i_v, k, eps, solver.soft_state)
            op, rp = _assemble_obj_res(solver)
            _kernel_shift_soft_vert(i_v, k, -2.0 * eps, solver.soft_state)
            om, rm = _assemble_obj_res(solver)
            _kernel_shift_soft_vert(i_v, k, eps, solver.soft_state)
            grad_fd[col] = (op - om) / (2.0 * eps)
            H_fd[:, col] = (rp - rm) / (2.0 * eps)

    assert_allclose(res0[free], grad_fd[free], atol=1e-5 * max(1.0, np.abs(res0[free]).max()), rtol=0.0)
    assert_allclose(H[np.ix_(free, free)], H_fd[np.ix_(free, free)], atol=1e-5 * scale, rtol=0.0)


@pytest.mark.precision("64")
def test_nested_soft_multi_link_stretch_and_hessian_fd(tmp_path):
    """5b multi-link spanning nested pad: joint flexion stretches pad and creates elastic restoring torque when
    `stress_mode='posed'` (not `'unposed'`), with exact gradient FD and dense/matvec parity on revolute joint.
    """
    final_angles = {}
    for stress_mode in ("posed", "unposed"):
        scene = create_mochi_scene(
            sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, 0.0)),
            mochi_options=MochiOptions(
                n_newton_iterations=8,
                linear_solver="ldlt",
                linesearch_type="armijo",
            ),
            show_viewer=False,
        )
        arm = scene.add_entity(
            gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)),
            material=mochi_materials.Rigid(),
        )
        # Pad straddling the hinge at x = 0.15, offset above the hinge (z = 0.285) so flexion stretches it.
        pad = scene.add_entity(
            gs.morphs.Box(size=(0.10, 0.04, 0.03), pos=(0.15, 0.0, 0.285), maxvolume=5e-4, nobisect=False),
            material=mochi_materials.Elastic(E=5e4, nu=0.35, rho=1000.0, collider_type="none"),
        )
        verts = pad.init_positions
        w_tip = np.clip((verts[:, 0] - 0.11) / 0.08, 0.0, 1.0)
        bone_links = np.tile(np.array(["base", "tip"], dtype=object), (len(verts), 1))
        bone_weights = np.stack([1.0 - w_tip, w_tip], axis=-1)
        # Constrain both end faces (x near 0.10 on base and x near 0.20 on tip) so bending stretches the middle.
        constrained = np.where((verts[:, 0] < 0.105) | (verts[:, 0] > 0.195))[0]
        pad.attach_nested(
            arm,
            constrained,
            bone_links=bone_links,
            bone_weights=bone_weights,
            stress_mode=stress_mode,
            inertia_mode="posed",
            has_gravity=False,
        )
        scene.build()
        scene.step()
        solver = scene.mochi_solver
        assert bool(qd_to_numpy(solver.skinned_info.soft_stress_posed)[0]) is (stress_mode == "posed")

        if stress_mode == "posed":
            # Check exact FD gradient at a flexed joint + perturbed soft vertex, AND matvec == H_dense, AND
            # exact FD Hessian at rest (zero residual, where geometric curvature term vanishes).
            # 1) Zero-residual FD Hessian check at q = 0, u = 0:
            _assemble_obj_res(solver, assem_dres=True)
            H_rest = _condense_full_H(solver)
            n_dofs = solver.n_dofs_total
            free = np.ones(n_dofs, dtype=bool)
            free[(solver.n_dofs + 3 * constrained[:, None] + np.arange(3)[None, :]).reshape(-1)] = False
            scale = np.abs(H_rest).max()
            assert_allclose(H_rest, H_rest.T, atol=1e-9 * scale, rtol=0.0)
            assert np.linalg.eigvalsh(0.5 * (H_rest + H_rest.T)[np.ix_(free, free)]).min() > 0.0
            rng = np.random.default_rng(19)
            v = rng.standard_normal(n_dofs)
            v[~free] = 0.0
            assert_allclose(_eval_matvec(solver, v)[free], (H_rest @ v)[free], atol=1e-9 * scale, rtol=0.0)

            eps = 1e-6
            _kernel_shift_qpos(0, eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            _, rp = _assemble_obj_res(solver)
            _kernel_shift_qpos(0, -2.0 * eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            _, rm = _assemble_obj_res(solver)
            _kernel_shift_qpos(0, eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            H_fd_q = (rp - rm) / (2.0 * eps)
            assert_allclose(H_rest[free, 0], H_fd_q[free], atol=1e-5 * scale, rtol=0.0)

            # 2) Nonzero flexed + deformed state: exact FD gradient along q AND free soft vertex.
            arm.set_dofs_position(np.array([0.4]))
            solver._sync_external_state()
            free_v = int(np.setdiff1d(np.arange(pad.n_vertices), constrained)[0])
            _kernel_shift_soft_vert(free_v, 2, 0.004, solver.soft_state)
            _, res0 = _assemble_obj_res(solver, assem_dres=True)
            H_flex = _condense_full_H(solver)
            assert_allclose(
                _eval_matvec(solver, v)[free], (H_flex @ v)[free], atol=1e-9 * np.abs(H_flex).max(), rtol=0.0
            )

            _kernel_shift_qpos(0, eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            op, _ = _assemble_obj_res(solver)
            _kernel_shift_qpos(0, -2.0 * eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            om, _ = _assemble_obj_res(solver)
            _kernel_shift_qpos(0, eps, solver.rigid_info)
            solver._forward_kinematics(with_velocity=False)
            assert_allclose(res0[0], (op - om) / (2.0 * eps), atol=1e-5 * max(1.0, abs(res0[0])), rtol=1e-5)
            # Reset soft vertex before dynamic release test.
            _kernel_shift_soft_vert(free_v, 2, -0.004, solver.soft_state)

        # Release the arm from q = 0.5 rad with zero drive torque: posed stress pulls it back toward 0.
        arm.set_dofs_position(np.array([0.5]))
        for _ in range(25):
            scene.step()
        final_angles[stress_mode] = float(tensor_to_array(arm.get_dofs_position())[0])

    # With posed stress the stretched pad pulls the joint back noticeably; with unposed stress it stays at 0.5.
    assert final_angles["posed"] < 0.35
    assert_allclose(final_angles["unposed"], 0.5, atol=1e-4)


# ------------------------------------------------------------------------------------
# ------------------------------ 5c: Blended outer skins -----------------------------
# ------------------------------------------------------------------------------------


@pytest.mark.precision("64")
def test_blended_outer_skin_kinematics_and_fd(tmp_path):
    """5c blended outer skin x = T(q)(x_0 + alpha u): exact kinematics, exact FD gradient & Hessian, ldlt == pcg."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=6,
            linear_solver="ldlt",
            linesearch_type="armijo",
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.0, viscous_friction=0.0),
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.045), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(
            E=2e4,
            nu=0.35,
            rho=1000.0,
            penalty_coefficient=1e5,
            friction=0.0,
            viscous_friction=0.0,
            collider_type="none",
        ),
    )
    pad_verts = pad.init_positions
    top = np.where(pad_verts[:, 2] > pad_verts[:, 2].max() - 1e-4)[0]
    pad.attach_nested(slider, top, link="slider", stress_mode="auto", inertia_mode="posed")

    # Outer blended skin wraps the pad's boundary surface, with blend weight alpha = 0.0 at top (rigid) to 1.0 at bottom.
    skin_verts = pad_verts.copy()
    skin_faces = pad.surface_triangles.copy()
    z_min, z_max = skin_verts[:, 2].min(), skin_verts[:, 2].max()
    alpha = np.clip((z_max - skin_verts[:, 2]) / max(z_max - z_min, 1e-6), 0.0, 1.0)
    slider.attach_skinned_mesh(
        skin_verts,
        skin_faces,
        link="slider",
        blend_soft_entities=pad,
        blend_soft_verts=np.arange(len(skin_verts), dtype=np.int32),
        blend_weights=alpha,
        penalty_coefficient=1e5,
        friction=0.0,
        viscous_friction=0.0,
    )
    scene.build()
    solver = scene.mochi_solver
    # Disable direct pad-plane contact so ONLY the blended outer skin contacts the plane!
    scene.mochi_solver.enable_entity_contact(pad, scene.entities[0], False)

    # 1. Kinematics check: shift slider by dz = -0.0205 and soft vertices by du, check x = (x_0 + alpha * du) + (0,0,dz).
    slider.set_dofs_position(np.array([-0.0205]))
    du = np.zeros_like(pad_verts)
    free_verts = np.setdiff1d(np.arange(len(pad_verts)), top)
    du[free_verts, 2] = -0.0005  # mild downward tension keeps every tet strictly SPD (no elastic eigenvalue clamping)
    pad.set_position(pad_verts + du + np.array([0.0, 0.0, -0.0205]))
    actual_skin = tensor_to_array(slider.get_skinned_vertices_position(0))
    expected_skin = skin_verts + alpha[:, None] * du + np.array([0.0, 0.0, -0.0205])
    assert_allclose(actual_skin, expected_skin, atol=1e-12)

    # 2. Step so outer skin presses into the z = 0 plane and deforms the nested pad through blending.
    scene.step()
    contacts = slider.get_contacts(with_entity=scene.entities[0])
    assert tensor_to_array(contacts["force_a"])[:, 2].sum() > 0
    assert tensor_to_array(pad.get_vertices_contact_force())[:, 2].sum() > 0

    _, res0 = _assemble_obj_res(solver, assem_dres=True)
    assert int(qd_to_numpy(solver.skinned_state.n_skin_hits)[0]) > 0
    assert int(qd_to_numpy(solver.soft_state.n_soft_hits)[0]) == 0

    H = _condense_full_H(solver)
    n_dofs = solver.n_dofs_total
    free = np.ones(n_dofs, dtype=bool)
    free[(solver.n_dofs + 3 * top[:, None] + np.arange(3)[None, :]).reshape(-1)] = False
    scale = np.abs(H).max()
    assert_allclose(H, H.T, atol=1e-9 * scale, rtol=0.0)
    assert np.linalg.eigvalsh(0.5 * (H + H.T)[np.ix_(free, free)]).min() > 0.0

    # H_dense @ v == func_matvec(v).
    rng = np.random.default_rng(23)
    v = rng.standard_normal(n_dofs)
    v[~free] = 0.0
    assert_allclose(_eval_matvec(solver, v)[free], (H @ v)[free], atol=1e-9 * scale, rtol=0.0)

    # Full central FD check across prismatic DOF 0 and all free soft DOFs!
    eps = 1e-6
    H_fd = np.zeros_like(H)
    grad_fd = np.zeros(n_dofs)
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    op, rp = _assemble_obj_res(solver)
    _kernel_shift_qpos(0, -2.0 * eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    om, rm = _assemble_obj_res(solver)
    _kernel_shift_qpos(0, eps, solver.rigid_info)
    solver._forward_kinematics(with_velocity=False)
    grad_fd[0] = (op - om) / (2.0 * eps)
    H_fd[:, 0] = (rp - rm) / (2.0 * eps)

    for i_v in free_verts:
        for k in range(3):
            col = solver.n_dofs + 3 * i_v + k
            _kernel_shift_soft_vert(i_v, k, eps, solver.soft_state)
            op, rp = _assemble_obj_res(solver)
            _kernel_shift_soft_vert(i_v, k, -2.0 * eps, solver.soft_state)
            om, rm = _assemble_obj_res(solver)
            _kernel_shift_soft_vert(i_v, k, eps, solver.soft_state)
            grad_fd[col] = (op - om) / (2.0 * eps)
            H_fd[:, col] = (rp - rm) / (2.0 * eps)

    assert_allclose(res0[free], grad_fd[free], atol=1e-5 * max(1.0, np.abs(res0[free]).max()), rtol=0.0)
    assert_allclose(H[np.ix_(free, free)], H_fd[np.ix_(free, free)], atol=1e-5 * scale, rtol=0.0)


@pytest.mark.precision("64")
def test_blended_glove_compliant_grasp_hold(tmp_path):
    """Two-finger articulated gripper with nested soft pads and blended outer glove lifts and holds a cylinder."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(n_newton_iterations=8, integrator="bdf2"),
        show_viewer=False,
    )
    plane = scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=1.0, prefer_elasto_plastic_friction=True),
    )
    gripper = scene.add_entity(
        gs.morphs.MJCF(file=_two_finger_gripper_mjcf(tmp_path)),
        material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=1.5, prefer_elasto_plastic_friction=True),
    )
    cyl = scene.add_entity(
        gs.morphs.Cylinder(radius=0.025, height=0.10, pos=(0.0, 0.0, 0.05)),
        material=mochi_materials.Rigid(
            rho=400.0, penalty_coefficient=1e6, friction=1.5, prefer_elasto_plastic_friction=True
        ),
    )

    pads = []
    for side, x_pad, x_back in (("left_finger", -0.045, -0.057), ("right_finger", 0.045, 0.057)):
        pad = scene.add_entity(
            gs.morphs.Box(size=(0.024, 0.04, 0.06), pos=(x_pad, 0.0, 0.23), maxvolume=2e-4, nobisect=False),
            material=mochi_materials.Elastic(
                E=4e4,
                nu=0.35,
                rho=900.0,
                penalty_coefficient=1e6,
                friction=1.5,
                prefer_elasto_plastic_friction=True,
                collider_type="none",
            ),
        )
        pv = pad.init_positions
        if side == "left_finger":
            constrained = np.where(pv[:, 0] < x_back + 1e-3)[0]
            alpha = np.clip((pv[:, 0] - x_back) / 0.024, 0.0, 1.0)
        else:
            constrained = np.where(pv[:, 0] > x_back - 1e-3)[0]
            alpha = np.clip((x_back - pv[:, 0]) / 0.024, 0.0, 1.0)
        pad.attach_nested(gripper, constrained, link=side, stress_mode="auto", inertia_mode="posed")
        gripper.attach_skinned_mesh(
            pv,
            pad.surface_triangles,
            link=side,
            blend_soft_entities=pad,
            blend_soft_verts=np.arange(len(pv), dtype=np.int32),
            blend_weights=alpha,
            penalty_coefficient=1e6,
            friction=1.5,
            prefer_elasto_plastic_friction=True,
        )
        pads.append(pad)

    scene.build()
    # Contact with the cylinder flows strictly through the blended outer glove skins.
    for pad in pads:
        scene.mochi_solver.enable_entity_contact(pad, cyl, False)
        scene.mochi_solver.enable_entity_contact(pad, plane, False)

    # Start lowered around the cylinder (z_pad = 0.05 -> lift = -0.18).
    gripper.set_dofs_position(np.array([-0.18, 0.0, 0.0]))
    gripper.set_dofs_kp(np.array([500.0, 600.0, 600.0]))
    gripper.set_dofs_kv(np.array([40.0, 35.0, 35.0]))

    # Close jaws onto the cylinder with enough clamping force to exceed cylinder weight (0.77 N).
    gripper.control_dofs_position(np.array([-0.18, 0.018, 0.018]))
    for _ in range(30):
        scene.step()

    # Lift the cylinder 10 cm off the ground and hold it cleanly.
    for step in range(45):
        lift_z = -0.18 + 0.10 * min(1.0, (step + 1) / 25.0)
        gripper.control_dofs_position(np.array([lift_z, 0.018, 0.018]))
        scene.step()

    cyl_z = float(tensor_to_array(cyl.get_pos())[2])
    cyl_vel = float(np.linalg.norm(tensor_to_array(cyl.get_vel())))
    assert cyl_z > 0.12, f"Cylinder slipped instead of being lifted (z={cyl_z:.4f})"
    assert cyl_vel < 0.15, f"Cylinder unstable at hold (speed={cyl_vel:.4f})"


# ------------------------------------------------------------------------------------
# ------------------------------ Cross-cutting invariants ----------------------------
# ------------------------------------------------------------------------------------


def _combined_phase5_scene(tmp_path: Path, *, step_kernel: str = "auto", use_sleeping: bool = True):
    """Combined 5a + 5b + 5c scene with BDF2, elasto-plastic friction, and sleeping."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(
            n_newton_iterations=8,
            integrator="bdf2",
            use_sleeping=use_sleeping,
            sleep_min_steps=4,
            sleep_min_time=0.05,
            step_kernel=step_kernel,
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=0.6, prefer_elasto_plastic_friction=True),
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(penalty_coefficient=1e6, friction=0.6, prefer_elasto_plastic_friction=True),
    )
    # 5a pure LBS skin on base+tip.
    v5a, f5a = _box_surface_mesh(center=(0.10, 0.0, 0.25), size=(0.08, 0.04, 0.04))
    w_tip = np.clip((v5a[:, 0] - 0.06) / 0.08, 0.0, 1.0)
    arm.attach_skinned_mesh(
        v5a,
        f5a,
        bone_links=np.tile(np.array(["base", "tip"], dtype=object), (len(v5a), 1)),
        bone_weights=np.stack([1.0 - w_tip, w_tip], axis=-1),
        penalty_coefficient=1e6,
        friction=0.6,
        prefer_elasto_plastic_friction=True,
    )
    # 5b nested soft pad on tip + 5c blended outer skin.
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.06, 0.04, 0.04), pos=(0.24, 0.0, 0.25), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(
            E=3e4,
            nu=0.35,
            rho=900.0,
            penalty_coefficient=1e6,
            friction=0.6,
            prefer_elasto_plastic_friction=True,
            collider_type="none",
        ),
    )
    pv = pad.init_positions
    constrained = np.where(pv[:, 0] < pv[:, 0].min() + 1e-3)[0]
    pad.attach_nested(arm, constrained, link="tip", stress_mode="auto", inertia_mode="posed")
    alpha = np.clip((pv[:, 0] - pv[:, 0].min()) / 0.06, 0.0, 1.0)
    arm.attach_skinned_mesh(
        pv,
        pad.surface_triangles,
        link="tip",
        blend_soft_entities=pad,
        blend_soft_verts=np.arange(len(pv), dtype=np.int32),
        blend_weights=alpha,
        penalty_coefficient=1e6,
        friction=0.6,
        prefer_elasto_plastic_friction=True,
    )
    ball = scene.add_entity(
        gs.morphs.Sphere(radius=0.07, pos=(0.17, 0.0, 0.07)),
        material=mochi_materials.Rigid(
            rho=500.0, penalty_coefficient=1e6, friction=0.6, prefer_elasto_plastic_friction=True
        ),
    )
    scene.build(n_envs=2)
    arm.set_dofs_position(torch.tensor([[0.7], [0.8]], dtype=gs.tc_float, device=gs.device))
    arm.set_dofs_velocity(torch.tensor([[3.5], [4.0]], dtype=gs.tc_float, device=gs.device))
    return scene, arm, pad, ball


@pytest.mark.precision("64")
def test_phase5_three_kernel_parity_bdf2_ep_friction_sleep(tmp_path):
    """pipeline, monolith, and graph step kernels produce identical trajectories on a combined 5a+5b+5c scene."""
    outputs = {}
    for kernel in ("pipeline", "monolith", "graph"):
        scene, arm, pad, ball = _combined_phase5_scene(tmp_path, step_kernel=kernel, use_sleeping=True)
        for _ in range(12):
            scene.step()
        outputs[kernel] = np.concatenate(
            [
                tensor_to_array(arm.get_dofs_position()).reshape(-1),
                tensor_to_array(ball.get_pos()).reshape(-1),
                tensor_to_array(pad.get_vertices_position()).reshape(-1),
                tensor_to_array(arm.get_skinned_vertices_position(1)).reshape(-1),
            ]
        )
    assert_allclose(outputs["pipeline"], outputs["monolith"], atol=1e-9)
    assert_allclose(outputs["pipeline"], outputs["graph"], atol=1e-9)


@pytest.mark.precision("64")
def test_phase5_checkpoint_and_data_audit(tmp_path):
    """Every array on a Phase 5 solver is declared in `solver.data` and mid-trajectory restore matches bit-for-bit."""
    scene, arm, pad, ball = _combined_phase5_scene(tmp_path, step_kernel="pipeline", use_sleeping=True)
    solver = scene.mochi_solver

    # 1. Audit that every Quadrants/Torch array held on the solver is declared in `solver.data`.
    declared = {
        id(item.array._unwrap() if isinstance(item.array, qd.Tensor) else item.array)
        for item in solver.data
        if isinstance(item, ArrayItem)
    }
    found = {}

    def walk(obj, prefix):
        if isinstance(obj, (qd.Tensor, torch.Tensor)):
            found[id(obj._unwrap() if isinstance(obj, qd.Tensor) else obj)] = prefix
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for f in dataclasses.fields(obj):
                walk(getattr(obj, f.name), f"{prefix}.{f.name}")

    for name in (*_STRUCTS, *_CONSTANT_ARRAYS, *_SCRATCH_ARRAYS):
        val = getattr(solver, name, None)
        if val is not None:
            walk(val, name)
    undeclared = {path for key, path in found.items() if key not in declared}
    assert not undeclared, f"Undeclared arrays on Phase 5 MochiSolver: {sorted(undeclared)}"

    # 2. Mid-trajectory save, poison scratch, restore, and verify bit-exact parity.
    for _ in range(5):
        scene.step()
    ckpt = solver.save_checkpoint()
    for _ in range(6):
        scene.step()
    expected = {
        "arm_q": tensor_to_array(arm.get_dofs_position()).copy(),
        "ball": tensor_to_array(ball.get_pos()).copy(),
        "pad": tensor_to_array(pad.get_vertices_position()).copy(),
        "skin": tensor_to_array(arm.get_skinned_vertices_position(1)).copy(),
    }

    solver.set_state(ckpt)
    prefixes = (*_STRUCTS, *_CONSTANT_ARRAYS, *_SCRATCH_ARRAYS, "mochi_config")
    for item in solver.data:
        if (
            isinstance(item, ArrayItem)
            and item.kind in (DataKind.SCRATCH, DataKind.DERIVED)
            and item.name.split(".")[0] in prefixes
        ):
            dtype = item.array.dtype
            item.array.fill(float("nan") if dtype in (qd.f32, qd.f64) else -1)
    for _ in range(6):
        scene.step()
    actual = {
        "arm_q": tensor_to_array(arm.get_dofs_position()).copy(),
        "ball": tensor_to_array(ball.get_pos()).copy(),
        "pad": tensor_to_array(pad.get_vertices_position()).copy(),
        "skin": tensor_to_array(arm.get_skinned_vertices_position(1)).copy(),
    }
    for k, exp_val in expected.items():
        assert_allclose(actual[k], exp_val, atol=0.0, rtol=0.0)


@pytest.mark.precision("32")
def test_phase5_fp32_sanity(tmp_path):
    """Phase 5 combined scene runs cleanly in fp32 with moderate contact stiffness."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0, gravity=(0.0, 0.0, -9.8)),
        mochi_options=MochiOptions(n_newton_iterations=6),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid(penalty_coefficient=1e5))
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)),
        material=mochi_materials.Rigid(penalty_coefficient=1e5),
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.06, 0.04, 0.04), pos=(0.24, 0.0, 0.25), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=2e4, nu=0.35, rho=900.0, penalty_coefficient=1e5, collider_type="none"),
    )
    pv = pad.init_positions
    constrained = np.where(pv[:, 0] < pv[:, 0].min() + 1e-3)[0]
    pad.attach_nested(arm, constrained, link="tip")
    arm.attach_skinned_mesh(
        pv,
        pad.surface_triangles,
        link="tip",
        blend_soft_entities=pad,
        blend_soft_verts=np.arange(len(pv), dtype=np.int32),
        blend_weights=np.clip((pv[:, 0] - pv[:, 0].min()) / 0.06, 0.0, 1.0),
        penalty_coefficient=1e5,
    )
    scene.build()
    for _ in range(10):
        scene.step()
    assert np.isfinite(tensor_to_array(pad.get_vertices_position())).all()
    assert np.isfinite(tensor_to_array(arm.get_skinned_vertices_position(0))).all()


@pytest.mark.precision("64")
def test_phase5_eden_wrapper_api(tmp_path):
    """Eden MochiRigidEntity & MochiSoftEntity wrappers expose attach_nested, attach_skinned_mesh, and getters."""
    env = EnvBase(
        env_options=EnvOptions(
            num_envs=1,
            sim_dt=1.0 / 60.0,
            mochi_options=MochiOptions(n_newton_iterations=6),
        ),
        scene_options=SceneOptions(
            plane=PlaneOptions(material=MochiRigidMaterialOptions(penalty_coefficient=1e5)),
            arm=EntityOptions(
                file=_two_link_revolute_mjcf(tmp_path, with_collision=False),
                is_articulated=True,
                is_fixed_base=True,
                dofs_name=["j1"],
                material=MochiRigidMaterialOptions(penalty_coefficient=1e5),
            ),
            pad=BoxOptions(
                size=(0.06, 0.04, 0.04),
                default_root_pos=(0.24, 0.0, 0.25),
                material=MochiElasticMaterialOptions(
                    E=3e4, nu=0.35, rho=900.0, penalty_coefficient=1e5, collider_type="none"
                ),
            ),
            ball=SphereOptions(
                radius=0.04,
                default_root_pos=(0.24, 0.0, 0.04),
                material=MochiRigidMaterialOptions(rho=500.0, penalty_coefficient=1e5),
            ),
        ),
    )

    def bind_phase5():
        arm = env.entities["arm"]
        pad = env.entities["pad"]
        pv = pad._entity.init_positions
        constrained = np.where(pv[:, 0] < pv[:, 0].min() + 1e-3)[0]
        arm.attach_nested_soft_actor(pad, constrained, link="tip")
        arm.attach_skinned_mesh(
            pv,
            pad._entity.surface_triangles,
            link="tip",
            blend_soft_entities=pad,
            blend_soft_verts=np.arange(len(pv), dtype=np.int32),
            blend_weights=np.clip((pv[:, 0] - pv[:, 0].min()) / 0.06, 0.0, 1.0),
            penalty_coefficient=1e5,
        )

    env.register_pre_build_hook(bind_phase5)
    env.build()
    env.reset()

    arm = env.entities["arm"]
    pad = env.entities["pad"]
    arm.set_dofs_pos(torch.tensor([[0.6]], dtype=gs.tc_float, device=env.device))
    for _ in range(5):
        env.step()
    posed = pad.get_vertex_positions()
    unposed = pad.get_unposed_vertex_positions()
    skin = arm.get_skinned_vertices_position(0)
    assert posed.shape == unposed.shape == skin.shape
    assert torch.isfinite(posed).all() and torch.isfinite(skin).all()
    # Since the tip link rotated, posed world coordinates differ from unposed coordinates.
    assert float((posed - unposed).abs().max()) > 0.02


@pytest.mark.precision("64")
def test_skin_weights_and_rotating_bounds(tmp_path):
    """A distant tip can sweep well beyond the rigid link's own sample cloud in one step."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.01, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(step_kernel="pipeline"),
        show_viewer=False,
    )
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)), material=mochi_materials.Rigid()
    )
    verts, faces = _box_surface_mesh(center=(1.15, 0.0, 0.25), size=(0.05, 0.05, 0.05))
    links = np.full((len(verts), 2), "tip")
    weights = np.full(links.shape, 0.5)
    weights[2] *= 2
    with pytest.raises(Exception, match="Vertex 2.*sum to 1"):
        arm.attach_skinned_mesh(verts, faces, bone_links=links, bone_weights=weights)
    weights[2] *= 0.5
    arm.attach_skinned_mesh(verts, faces, bone_links=links, bone_weights=weights)
    scene.build()
    arm.set_dofs_velocity(np.array([20.0]))
    scene.step()
    lower = qd_to_numpy(scene.mochi_solver.skinned_state.skins_step_aabb_min)[0, 0]
    assert lower[2] <= tensor_to_array(arm.get_skinned_vertices_position())[:, 2].min()


@pytest.mark.precision("64")
@pytest.mark.parametrize("mount_weight", [0.0, 0.25])
def test_skin_contact_readback_and_overrides(tmp_path, mount_weight):
    """Only the upward-facing skin with explicit range and alignment overrides reaches the plane."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.001, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(record_contacts=True),
        show_viewer=False,
    )
    plane = scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path)),
        material=mochi_materials.Rigid(penalty_coefficient=1e4, friction=0.0, normal_viscous_damping=0.0),
    )
    verts = np.array([[0.0, 0.0, 0.005], [0.05, 0.0, 0.005], [0.0, 0.05, 0.005]])
    faces = np.array([[0, 1, 2]])
    slider.attach_skinned_mesh(
        verts,
        faces,
        bone_links=np.tile(["mount", "slider"], (3, 1)),
        bone_weights=np.tile([mount_weight, 1.0 - mount_weight], (3, 1)),
        penalty_threshold=0.01,
        penalty_smoothing_half_distance=0.0,
        max_alignment_normals=1.0,
        alignment_smoothing_fraction=0.0,
    )
    slider.attach_skinned_mesh(verts, faces, link="slider")
    scene.build()
    scene.step()
    contacts = slider.get_contacts(with_entity=plane)
    force = tensor_to_array(contacts["force_a"])
    assert len(force) > 0
    assert (contacts["geom_a"] == -1).all()
    expected_link = -1 if mount_weight else slider.get_link("slider").idx
    assert (contacts["link_a"] == expected_link).all()
    weight = tensor_to_array(contacts["weight"])
    assert_allclose(weight.sum(), 0.05**2 / 2, atol=1e-12)
    assert_allclose(force[:, 2], 1e4 * weight * (0.01 - tensor_to_array(contacts["distance"])), rtol=1e-6)
    assert force[:, 2].sum() > 0
    totals = tensor_to_array(scene.mochi_solver.get_links_net_contact_force())
    assert_allclose(totals[slider.get_link("mount").idx], mount_weight * force.sum(axis=0), atol=1e-12)
    assert_allclose(totals[slider.get_link("slider").idx], (1.0 - mount_weight) * force.sum(axis=0), atol=1e-12)
    assert_allclose(totals[plane.base_link.idx], -force.sum(axis=0), atol=1e-12)

    # Changing either filter must invalidate the recorded contacts without advancing the scene.
    solver = scene.mochi_solver
    expected = force.sum(axis=0)
    solver.enable_entity_contact(slider, plane, False)
    assert len(slider.get_contacts(with_entity=plane)["force_a"]) == 0
    solver.enable_entity_contact(slider, plane, True)
    assert_allclose(
        tensor_to_array(slider.get_contacts(with_entity=plane)["force_a"]).sum(axis=0), expected, atol=1e-12
    )
    solver.enable_layer_contact(slider.material.contact_layer, plane.material.contact_layer, False)
    assert len(slider.get_contacts(with_entity=plane)["force_a"]) == 0


@pytest.mark.precision("64")
def test_nested_velocity_immediate_readback(tmp_path):
    scene = create_mochi_scene(sim_options=gs.options.SimOptions(), mochi_options=MochiOptions(), show_viewer=False)
    slider = scene.add_entity(gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path)), material=mochi_materials.Rigid())
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=2e4, nu=0.35, rho=1000.0, collider_type="none"),
    )
    pad.attach_nested(slider, [0], link="slider")
    scene.build()
    slider.set_dofs_velocity(np.array([0.5]))
    pad.set_velocity((0.25, 0.0, 0.0))
    expected = np.tile([0.25, 0.0, 0.0], (pad.n_vertices, 1))
    assert_allclose(tensor_to_array(pad.get_vertices_velocity()), expected, atol=1e-12)
    pad.set_velocity((0.5, 0.0, 0.0))
    expected[:, 0] = 0.5
    assert_allclose(tensor_to_array(pad.get_state().vel)[0], expected, atol=1e-12)


@pytest.mark.precision("64")
@pytest.mark.parametrize("linear_solver,step_kernel", [("ldlt", "pipeline"), ("pcg", "monolith")])
def test_nested_tet_contact_in_world_frame(tmp_path, linear_solver, step_kernel):
    """Only the posed pad penetrates the solid. Its reaction must reach the slide and the soft DOFs."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.001, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(linear_solver=linear_solver, step_kernel=step_kernel, linesearch_type="armijo"),
        show_viewer=False,
    )
    slider = scene.add_entity(gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path)), material=mochi_materials.Rigid())
    params = {
        "E": 1e5,
        "nu": 0.35,
        "rho": 1000.0,
        "penalty_coefficient": 1e6,
        "friction": 0.0,
        "normal_viscous_damping": 0.0,
        "viscous_friction": 0.0,
    }
    solid = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.2, 0.1), pos=(0.0, 0.0, 0.05), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(**params),
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.2), maxvolume=0.0005, nobisect=False),
        material=mochi_materials.Elastic(collider_type="none", **params),
    )
    top = np.flatnonzero(pad.init_positions[:, 2] > 0.22)
    pad.attach_nested(slider, top, link="slider")
    scene.build()
    slider.set_dofs_position(np.array([-0.08]))
    scene.step()
    solver = scene.mochi_solver
    contacts = pad.get_contacts(with_entity=solid)
    force_z = tensor_to_array(contacts["force_a"])[:, 2].sum()
    assert force_z > 0.0
    _, coupled = _assemble_obj_res(solver, assem_dres=True)
    if linear_solver == "ldlt":
        H = _condense_full_H(solver)
        # The pad and slide share the same world Z displacement, so both have cross terms with the solid.
        solid_slice = slice(solver.n_dofs, solver.n_dofs + 3 * solid.n_vertices)
        assert np.linalg.norm(H[0, solid_slice]) > 0.0
        assert np.linalg.norm(H[solid_slice.stop :, solid_slice]) > 0.0
        v = np.random.default_rng(5).standard_normal(len(H))
        v[(solver.n_dofs + 3 * (pad.v_start + top[:, None]) + np.arange(3)).reshape(-1)] = 0.0
        assert_allclose(_eval_matvec(solver, v), H @ v, atol=1e-9 * np.abs(H).max())
    # Isolate the slide reaction from the inertia of the deforming pad at the same configuration.
    solver.enable_entity_contact(pad, solid, False)
    _, uncoupled = _assemble_obj_res(solver)
    assert_allclose(uncoupled[0] - coupled[0], force_z, atol=1e-9)
    solver.enable_entity_contact(pad, solid, True)
    slider.set_dofs_position(np.array([0.0]))
    scene.step()
    assert len(pad.get_contacts(with_entity=solid)["force_a"]) == 0


@pytest.mark.precision("64")
def test_nested_world_setters_rotating_subset(tmp_path):
    scene = create_mochi_scene(sim_options=gs.options.SimOptions(), mochi_options=MochiOptions(), show_viewer=False)
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_two_link_revolute_mjcf(tmp_path, with_collision=False)), material=mochi_materials.Rigid()
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.25, 0.0, 0.25), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(E=2e4, nu=0.35, rho=1000.0, collider_type="none"),
    )
    pad.attach_nested(
        arm,
        [0],
        bone_links=np.tile(["base", "tip"], (pad.n_vertices, 1)),
        bone_weights=np.tile([0.25, 0.75], (pad.n_vertices, 1)),
    )
    scene.build(n_envs=2)
    arm.set_dofs_position(np.array([[0.2], [0.7]]))
    arm.set_dofs_velocity(np.array([[0.4], [1.2]]))
    before = tensor_to_array(pad.get_vertices_position()).copy()
    vel = tensor_to_array(pad.get_vertices_velocity()).copy()
    assert np.linalg.norm(vel[1]) > 0
    pad.set_position(before[1], envs_idx=[1])
    assert_allclose(pad.get_vertices_position(), before, atol=1e-12)
    vel[1] = [0.3, -0.2, 0.1]
    pad.set_velocity(vel[1], envs_idx=[1])
    assert_allclose(pad.get_vertices_velocity(), vel, atol=1e-12)
    before[1, 1, 2] += 0.01
    pad.set_position(before[1], envs_idx=[1])
    assert_allclose(pad.get_vertices_position(), before, atol=1e-12)
    pad.set_vertices_target([[1, -1]], before[1:2, 1:3], envs_idx=[1])
    target = qd_to_numpy(scene.mochi_solver.soft_state.verts_target)[pad.v_start + 1, 1]
    assert_allclose(target, pad.get_unposed_vertices_position()[1, 1], atol=1e-12)


@pytest.mark.precision("64")
@pytest.mark.parametrize("move_block", [False, True])
def test_skin_contacts_immediately_after_restore(tmp_path, move_block):
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.001, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(record_contacts=True),
        show_viewer=False,
    )
    block = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.2, 0.1), pos=(1.0 if move_block else 0.0, 0.0, 0.05), fixed=True),
        material=mochi_materials.Rigid(),
    )
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path)), material=mochi_materials.Rigid(penalty_coefficient=1e5)
    )
    verts, faces = _box_surface_mesh(center=(0.0, 0.0, 0.12), size=(0.05, 0.05, 0.05))
    slider.attach_skinned_mesh(verts, faces, link="slider")
    scene.build()
    scene.step()
    solver = scene.mochi_solver

    def resultant():
        return tensor_to_array(slider.get_contacts(with_entity=block)["force_a"]).sum(axis=0)

    if move_block:
        assert_allclose(resultant(), np.zeros(3), atol=0.0)
        assert qd_to_numpy(solver.skinned_state.n_skin_pairs)[0] == 0
        block.set_pos(np.array([0.0, 0.0, 0.05]))
    checkpoint = solver.save_checkpoint()
    expected = resultant()
    assert expected[2] > 0
    slider.set_dofs_position(np.array([0.5]))
    scene.step()
    assert_allclose(resultant(), np.zeros(3), atol=0.0)
    assert qd_to_numpy(solver.skinned_state.n_skin_pairs)[0] == 0
    solver.set_state(checkpoint)
    assert_allclose(resultant(), expected, atol=1e-12)


def _prescribed_pad_scene(tmp_path, *, height, blended=False, has_inertia=True):
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=0.001, gravity=(0.0, 0.0, 0.0)),
        mochi_options=MochiOptions(record_contacts=True, step_kernel="pipeline"),
        show_viewer=False,
    )
    block = scene.add_entity(
        gs.morphs.Box(size=(0.2, 0.2, 0.1), pos=(0.0, 0.0, 0.05), fixed=True),
        material=mochi_materials.Rigid(friction=0.6),
    )
    slider = scene.add_entity(
        gs.morphs.MJCF(file=_single_slide_mjcf(tmp_path)),
        material=mochi_materials.Rigid(penalty_coefficient=1e5, friction=0.6),
    )
    pad = scene.add_entity(
        gs.morphs.Box(size=(0.05,) * 3, pos=(0.0, 0.0, height), maxvolume=5e-4, nobisect=False),
        material=mochi_materials.Elastic(
            E=2e4, nu=0.35, rho=1000.0, penalty_coefficient=1e5, friction=0.6, collider_type="none"
        ),
    )
    ids = np.arange(pad.n_vertices, dtype=np.int32)
    pad.attach_nested(slider, ids, link="slider", has_inertia=has_inertia)
    start = pad.init_positions.copy()
    if blended:
        slider.attach_skinned_mesh(
            start,
            pad.surface_triangles.copy(),
            link="slider",
            blend_soft_entities=pad,
            blend_soft_verts=ids,
            blend_weights=np.ones(len(ids)),
            friction=0.6,
        )
    scene.build()
    solver = scene.mochi_solver
    if blended:
        solver.enable_entity_contact(pad, block, False)
    return scene, block, slider, pad, ids, start


@pytest.mark.precision("64")
def test_nested_pad_target_enters_contact_from_rest(tmp_path):
    # A 50 mm target move closes a 45 mm gap. Without pad inertia, only contact can move the slide.
    scene, block, slider, pad, ids, start = _prescribed_pad_scene(tmp_path, height=0.17, has_inertia=False)
    pad.set_vertices_target(ids, start - np.array([0.0, 0.0, 0.05]))
    scene.step()

    # Readback rebuilds candidates, so check the actual solve before querying contacts.
    assert tensor_to_array(slider.get_dofs_position()).item() > 0.0
    assert tensor_to_array(pad.get_contacts(with_entity=block)["force_a"])[:, 2].sum() > 0.0


@pytest.mark.precision("64")
@pytest.mark.parametrize("blended", [False, True], ids=["nested", "blended"])
def test_prescribed_pad_motion_and_contact_restore(tmp_path, blended):
    scene, block, slider, pad, ids, start = _prescribed_pad_scene(tmp_path, height=0.12, blended=blended)
    solver = scene.mochi_solver

    def resultant():
        contacts = (slider if blended else pad).get_contacts(with_entity=block)
        return tensor_to_array(contacts["force_a"]).sum(axis=0)

    pad.set_vertices_target(ids, start + np.array([0.001, 0.0, 0.0]))
    scene.step()
    checkpoint = solver.save_checkpoint()
    expected = resultant()
    assert expected[2] > 0
    assert expected[0] < -1e-8
    if blended:
        assert_allclose(qd_to_numpy(solver.skinned_state.skin_verts_pos_stage_start)[:, 0], start, atol=1e-12)
    slider.set_dofs_position(np.array([0.5]))
    scene.step()
    assert_allclose(resultant(), np.zeros(3), atol=0.0)
    solver.set_state(checkpoint)
    assert_allclose(resultant(), expected, atol=1e-10)

    # Cull the block for a full step, then move it back into the pad before the next step.
    block.set_pos(np.array([1.0, 0.0, 0.05]))
    scene.step()
    assert_allclose(resultant(), np.zeros(3), atol=0.0)
    block.set_pos(np.array([0.0, 0.0, 0.05]))
    assert resultant()[2] > 0
