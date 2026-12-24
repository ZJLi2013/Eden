"""Phase 6 cross-cutting integration tests for SuperDex v1.2.0 in Eden's MochiSolver.

Verifies the combined v1.2.0 feature set (WolfeStrong line search, per-actor PCG stopping,
elasto-plastic contact & dry joint friction, smooth alignment cutoff, shell/rod collapse barriers,
area-reweighted surface subsampling, RCM locality reordering, steady-state island sleeping,
nested soft actors, and blended outer skins) across:

1. All three step kernels (`pipeline`, `monolith`, `graph`).
2. Both `fp64` (1e9 stiffness) and `fp32` (1e7 RL-style stiffness) precisions via Eden `EnvBase`.
3. `env.reset()` and Genesis `SolverCheckpoint` capture/restore continuity.
"""

from pathlib import Path

import genesis as gs
import numpy as np
import pytest
import torch
import trimesh

from eden.engine.solvers.mochi import MochiOptions, Rod, create_mochi_scene
from eden.engine.solvers.mochi import materials as mochi_materials
from eden.envs.base import EnvBase
from eden.options import EnvOptions, SceneOptions
from eden.options.entities import BoxOptions, EntityOptions, PlaneOptions, RodOptions
from eden.options.materials import (
    MochiElasticMaterialOptions,
    MochiRigidMaterialOptions,
    MochiRodMaterialOptions,
    MochiShellMaterialOptions,
)
from eden.utils.procedural_meshes import box_tet_lattice_file, grid_sheet_file
from tests.support.asserts import assert_allclose


def _write_two_link_mjcf(tmp_path: Path) -> str:
    path = tmp_path / "v1_2_two_link.xml"
    path.write_text(
        """
        <mujoco model="v1_2_two_link">
          <worldbody>
            <body name="base" pos="0 0 0.22">
              <geom type="box" pos="0.06 0 0" size="0.05 0.02 0.02" density="500"/>
              <body name="tip" pos="0.12 0 0">
                <joint name="j1" type="hinge" axis="0 1 0" damping="0.02" armature="0.01"/>
                <geom type="box" pos="0.06 0 0" size="0.05 0.02 0.02" density="500"/>
              </body>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    return str(path)


def _sheet_obj(path: Path, n_cells: int = 2, size: float = 0.2) -> str:
    axis = np.linspace(-0.5 * size, 0.5 * size, n_cells + 1)
    xs, ys = np.meshgrid(axis, axis, indexing="ij")
    verts = np.stack([xs.reshape(-1), ys.reshape(-1), np.zeros(xs.size)], axis=-1)
    faces = []
    for i in range(n_cells):
        for j in range(n_cells):
            a = i * (n_cells + 1) + j
            faces += [[a, a + 1, a + n_cells + 2], [a, a + n_cells + 2, a + n_cells + 1]]
    trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=False).export(path)
    return str(path)


def _pad_outer_skin(pad_rest_verts: np.ndarray, pad_faces: np.ndarray, pinned_mask: np.ndarray):
    """Build a blended outer skin directly on the pad's boundary surface."""
    uniq, inv = np.unique(pad_faces.reshape(-1), return_inverse=True)
    skin_verts = pad_rest_verts[uniq].copy()
    skin_faces = inv.reshape(-1, 3).astype(np.int32)
    blend_verts = uniq.astype(np.int32)
    blend_weights = np.where(pinned_mask[uniq], 0.0, 1.0).astype(np.float64)
    return skin_verts, skin_faces, blend_verts, blend_weights


def _build_raw_combined_scene(tmp_path: Path, *, step_kernel: str):
    """Build a low-level Genesis Mochi scene exercising all v1.2.0 features simultaneously."""
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(
            integrator="bdf2",
            n_newton_iterations=4,
            linesearch_type="wolfe_strong",
            n_linesearch_iterations=8,
            pcg_stopping_norm="residual_per_actor_weighted",
            use_sleeping=True,
            sleep_min_steps=5,
            sleep_min_time=0.05,
            joint_friction_presliding_displacement=1e-4,
            step_kernel=step_kernel,
        ),
        show_viewer=False,
    )
    scene.add_entity(
        gs.morphs.Plane(),
        material=mochi_materials.Rigid(
            friction=0.6,
            prefer_elasto_plastic_friction=True,
            presliding_displacement=1e-4,
            alignment_smoothing_fraction=0.1,
        ),
    )
    # Free rigid box using elasto-plastic friction + area-reweighted surface subsampling
    box = scene.add_entity(
        gs.morphs.Box(size=(0.14, 0.14, 0.14), pos=(-0.45, 0.0, 0.09)),
        material=mochi_materials.Rigid(
            friction=0.6,
            prefer_elasto_plastic_friction=True,
            presliding_displacement=1e-4,
            boundary_subsampling_density=0.5,
            boundary_subsampling_strategy="uniform",
        ),
    )
    # Articulated arm with dry joint friction + nested soft pad + blended outer skin
    arm = scene.add_entity(
        gs.morphs.MJCF(file=_write_two_link_mjcf(tmp_path)),
        material=mochi_materials.Rigid(
            friction=0.6,
            prefer_elasto_plastic_friction=True,
            self_contact=True,
        ),
    )
    pad_file = box_tet_lattice_file((0.08, 0.04, 0.03), (2, 1, 1))
    pad = scene.add_entity(
        gs.morphs.Mesh(file=pad_file, pos=(0.18, 0.0, 0.185)),
        material=mochi_materials.Elastic(
            E=6e4,
            nu=0.4,
            rho=1000.0,
            friction=0.6,
            prefer_elasto_plastic_friction=True,
            reorder_for_locality=True,
        ),
    )
    # Attach pad to the tip link by its top vertices, and wrap its boundary in a blended skin
    rest_v = np.asarray(pad.init_positions, dtype=np.float64)
    z_max = float(rest_v[:, 2].max())
    pinned_mask = rest_v[:, 2] >= (z_max - 1e-4)
    pinned_verts = np.flatnonzero(pinned_mask).astype(np.int32)
    arm.attach_nested_soft_actor(pad, pinned_verts, link="tip", stress_mode="auto", inertia_mode="unposed")
    skin_verts, skin_faces, blend_verts, blend_weights = _pad_outer_skin(
        rest_v, np.asarray(pad._boundary_triangles(pad.elems), dtype=np.int32), pinned_mask
    )
    skin_idx = arm.attach_skinned_mesh(
        skin_verts,
        skin_faces,
        link="tip",
        blend_soft_entities=[pad],
        blend_soft_verts=[blend_verts],
        blend_weights=[blend_weights],
    )

    # Shell with collapse barrier + RCM locality reordering
    shell = scene.add_entity(
        gs.morphs.Mesh(file=_sheet_obj(tmp_path / "v1_2_sheet.obj"), pos=(0.55, 0.35, 0.18)),
        material=mochi_materials.Shell(
            E=2e4,
            thickness=2e-3,
            penalty_coefficient=1e7,
            membrane_collapse_barrier_scale=1e-3,
            membrane_strain_stiffening_scale=0.1,
            reorder_for_locality=True,
        ),
    )
    # Rod with axial collapse barrier
    rod_pts = np.stack([np.linspace(0.0, 0.25, 6), np.zeros(6), np.zeros(6)], axis=-1)
    rod = scene.add_entity(
        Rod(points=rod_pts, radius=0.008, pos=(-0.45, 0.45, 0.12)),
        material=mochi_materials.Rod(E=1e7, axial_collapse_barrier_scale=1e-3),
    )

    scene.build(n_envs=2)
    dof_idx = arm.get_joint("j1").dofs_idx_local
    arm.set_dofs_kp([2.0], dofs_idx_local=dof_idx)
    arm.set_dofs_kv([0.2], dofs_idx_local=dof_idx)
    arm.set_dofs_frictionloss([0.05], dofs_idx_local=dof_idx)
    arm.control_dofs_position(torch.tensor([[0.35], [0.25]], device=gs.device), dofs_idx_local=dof_idx)
    box.set_dofs_velocity(
        torch.tensor(
            [[0.15, 0.0, 0.0, 0.0, 0.0, 0.0], [0.05, 0.0, 0.0, 0.0, 0.0, 0.0]],
            device=gs.device,
        )
    )
    return scene, box, arm, pad, skin_idx, shell, rod


def test_v1_2_combined_three_kernel_parity(tmp_path):
    """Combined v1.2.0 features agree closely across pipeline, monolith, and graph step kernels."""
    results = {}
    for kernel in ("pipeline", "monolith", "graph"):
        scene, box, arm, pad, skin_idx, shell, rod = _build_raw_combined_scene(tmp_path, step_kernel=kernel)
        for _ in range(15):
            scene.step()
        results[kernel] = {
            "box_pos": box.get_pos().cpu().numpy(),
            "arm_qpos": arm.get_dofs_position().cpu().numpy(),
            "pad_verts": pad.get_vertices_position().cpu().numpy(),
            "skin_verts": arm.get_skinned_vertices_position(skin_idx).cpu().numpy(),
            "shell_verts": shell.get_vertices_position().cpu().numpy(),
            "rod_verts": rod.get_vertices_position().cpu().numpy(),
        }
        for name, arr in results[kernel].items():
            assert np.all(np.isfinite(arr)), f"{kernel}: non-finite values in {name}"
        if kernel == "pipeline":
            # Confirm key v1.2.0 features actually activated during the run (not silently bypassed).
            solver_chk = scene.mochi_solver
            assert int((solver_chk.contact_state.anchor_geom.to_numpy() >= 0).sum()) > 0
            assert int(solver_chk.island_state.nodes_rest_steps.to_numpy().max()) > 0
            assert bool(solver_chk.island_state.nodes_is_asleep.to_numpy().any())
            unposed_disp = np.linalg.norm(
                pad.get_unposed_vertices_position().cpu().numpy()[0] - np.asarray(pad.init_positions), axis=-1
            ).max()
            assert unposed_disp > 1e-5
        results[kernel]["asleep"] = scene.mochi_solver.island_state.nodes_is_asleep.to_numpy().astype(np.float64)

    ref = results["pipeline"]
    for kernel in ("monolith", "graph"):
        for name, ref_arr in ref.items():
            assert_allclose(results[kernel][name], ref_arr, atol=1e-6, rtol=1e-5)


def test_v1_2_combined_checkpoint_restore(tmp_path):
    """Checkpoint/restore preserves combined v1.2.0 state (anchors, sleep counters, BDF2, nested pad)."""
    scene, box, arm, pad, skin_idx, shell, rod = _build_raw_combined_scene(tmp_path, step_kernel="pipeline")
    for _ in range(16):
        scene.step()
    assert int((scene.mochi_solver.contact_state.anchor_geom.to_numpy() >= 0).sum()) > 0
    assert int(scene.mochi_solver.island_state.nodes_rest_steps.to_numpy().max()) > 0
    assert bool(scene.mochi_solver.island_state.nodes_is_asleep.to_numpy().any())

    ckpt = scene.mochi_solver.get_state()
    ref_step = 8
    for _ in range(ref_step):
        scene.step()
    ref_state = {
        "box_pos": box.get_pos().cpu().numpy().copy(),
        "arm_qpos": arm.get_dofs_position().cpu().numpy().copy(),
        "pad_verts": pad.get_vertices_position().cpu().numpy().copy(),
        "skin_verts": arm.get_skinned_vertices_position(skin_idx).cpu().numpy().copy(),
        "shell_verts": shell.get_vertices_position().cpu().numpy().copy(),
        "rod_verts": rod.get_vertices_position().cpu().numpy().copy(),
    }

    # Perturb the live scene, restore the checkpoint, and re-run the exact same horizon.
    box.set_pos(torch.tensor([[-0.45, 0.2, 0.4], [-0.45, -0.2, 0.4]], device=gs.device))
    for _ in range(4):
        scene.step()

    scene.mochi_solver.set_state(ckpt)
    for _ in range(ref_step):
        scene.step()

    restored = {
        "box_pos": box.get_pos().cpu().numpy(),
        "arm_qpos": arm.get_dofs_position().cpu().numpy(),
        "pad_verts": pad.get_vertices_position().cpu().numpy(),
        "skin_verts": arm.get_skinned_vertices_position(skin_idx).cpu().numpy(),
        "shell_verts": shell.get_vertices_position().cpu().numpy(),
        "rod_verts": rod.get_vertices_position().cpu().numpy(),
    }
    for name, ref_arr in ref_state.items():
        assert_allclose(restored[name], ref_arr, atol=1e-11, rtol=1e-10)


def _run_eden_env_combined_v1_2(tmp_path: Path, *, stiffness: float):
    """Build and step an Eden EnvBase combining v1.2.0 features, then verify reset()."""
    mjcf = _write_two_link_mjcf(tmp_path)
    pad_file = box_tet_lattice_file((0.08, 0.04, 0.03), (2, 1, 1))
    sheet_file = grid_sheet_file((0.2, 0.2), (2, 2))
    rod_pts = np.stack([np.linspace(0.0, 0.24, 6), np.zeros(6), np.zeros(6)], axis=-1).tolist()

    env = EnvBase(
        env_options=EnvOptions(
            num_envs=2,
            sim_dt=1.0 / 60.0,
            decimation=1,
            mochi_options=MochiOptions(
                integrator="bdf2",
                n_newton_iterations=4,
                linesearch_type="wolfe_strong",
                n_linesearch_iterations=8,
                pcg_stopping_norm="residual_per_actor_weighted",
                use_sleeping=True,
                sleep_min_steps=5,
                sleep_min_time=0.05,
                joint_friction_presliding_displacement=1e-4,
                step_kernel="pipeline",
            ),
        ),
        scene_options=SceneOptions(
            plane=PlaneOptions(
                material=MochiRigidMaterialOptions(
                    penalty_coefficient=stiffness,
                    friction=0.6,
                    prefer_elasto_plastic_friction=True,
                    alignment_smoothing_fraction=0.1,
                ),
            ),
            box=BoxOptions(
                size=(0.12, 0.12, 0.12),
                default_root_pos=(-0.4, 0.0, 0.08),
                material=MochiRigidMaterialOptions(
                    penalty_coefficient=stiffness,
                    friction=0.6,
                    prefer_elasto_plastic_friction=True,
                    boundary_subsampling_density=0.5,
                    boundary_subsampling_strategy="area_proportional",
                ),
            ),
            arm=EntityOptions(
                file=mjcf,
                is_fixed_base=True,
                is_articulated=True,
                dofs_name=["j1"],
                default_dofs_pos={"j1": 0.0},
                default_dofs_kp={"j1": 2.0},
                default_dofs_kd={"j1": 0.2},
                default_dofs_frictionloss={"j1": 0.05},
                material=MochiRigidMaterialOptions(
                    penalty_coefficient=stiffness,
                    friction=0.6,
                    prefer_elasto_plastic_friction=True,
                    self_contact=True,
                ),
            ),
            pad=EntityOptions(
                file=pad_file,
                default_root_pos=(0.18, 0.0, 0.185),
                material=MochiElasticMaterialOptions(
                    E=6e4,
                    nu=0.4,
                    rho=1000.0,
                    penalty_coefficient=stiffness,
                    friction=0.6,
                    prefer_elasto_plastic_friction=True,
                    reorder_for_locality=True,
                ),
            ),
            sheet=EntityOptions(
                file=sheet_file,
                default_root_pos=(0.5, 0.35, 0.15),
                material=MochiShellMaterialOptions(
                    E=2e4,
                    thickness=2e-3,
                    penalty_coefficient=min(stiffness, 1e7),
                    membrane_collapse_barrier_scale=1e-3,
                    reorder_for_locality=True,
                ),
            ),
            rod=RodOptions(
                points=rod_pts,
                radius=0.008,
                default_root_pos=(-0.4, 0.4, 0.10),
                material=MochiRodMaterialOptions(
                    E=1e7,
                    penalty_coefficient=stiffness,
                    axial_collapse_barrier_scale=1e-3,
                ),
            ),
        ),
        show_viewer=False,
    )

    skin_holder = {}

    def _pre_build():
        arm = env.entities["arm"]
        pad = env.entities["pad"]
        rest_v = np.asarray(pad._entity.init_positions, dtype=np.float64)
        z_max = float(rest_v[:, 2].max())
        pinned_mask = rest_v[:, 2] >= (z_max - 1e-4)
        pinned_verts = np.flatnonzero(pinned_mask).astype(np.int32)
        arm.attach_nested_soft_actor(pad, pinned_verts, link="tip", stress_mode="auto", inertia_mode="unposed")
        skin_verts, skin_faces, blend_verts, blend_weights = _pad_outer_skin(
            rest_v, np.asarray(pad._entity._boundary_triangles(pad._entity.elems), dtype=np.int32), pinned_mask
        )
        skin_holder["idx"] = arm.attach_skinned_mesh(
            skin_verts,
            skin_faces,
            link="tip",
            blend_soft_entities=[pad],
            blend_soft_verts=[blend_verts],
            blend_weights=[blend_weights],
        )

    env.register_pre_build_hook(_pre_build)
    env.build()
    env.reset()

    arm = env.entities["arm"]
    pad = env.entities["pad"]
    box = env.entities["box"]
    sheet = env.entities["sheet"]
    rod = env.entities["rod"]
    init_arm_q = arm.get_dofs_pos().clone()
    init_pad_v = pad.get_vertex_positions().clone()
    init_skin_v = arm.get_skinned_vertices_position(skin_holder["idx"]).clone()
    init_box_p = box.get_pos().clone()
    init_sheet_v = sheet.get_vertex_positions().clone()
    init_rod_v = rod.get_vertex_positions().clone()

    arm.control_dofs_pos(torch.tensor([[0.4], [0.2]], device=env.device))
    for _ in range(15):
        env.step()
        assert not bool(env.get_solver_error_envs_mask().any()), "Unexpected Mochi solver error"

    assert torch.all(torch.isfinite(arm.get_dofs_pos()))
    assert torch.all(torch.isfinite(pad.get_vertex_positions()))
    assert torch.all(torch.isfinite(arm.get_skinned_vertices_position(skin_holder["idx"])))
    assert torch.all(torch.isfinite(sheet.get_vertex_positions()))
    assert torch.all(torch.isfinite(rod.get_vertex_positions()))
    assert float((arm.get_dofs_pos() - init_arm_q).abs().max()) > 1e-2

    # Partial reset on env 0 only should restore env 0 cleanly while leaving env 1 moved,
    # and subsequent steps must stay finite and error-free on both envs.
    env.reset(envs_idx=torch.tensor([0], device=env.device))
    assert_allclose(arm.get_dofs_pos()[0], init_arm_q[0], atol=1e-5, rtol=1e-5)
    assert_allclose(pad.get_vertex_positions()[0], init_pad_v[0], atol=1e-5, rtol=1e-5)
    assert_allclose(arm.get_skinned_vertices_position(skin_holder["idx"])[0], init_skin_v[0], atol=1e-5, rtol=1e-5)
    assert_allclose(box.get_pos()[0], init_box_p[0], atol=1e-5, rtol=1e-5)
    assert_allclose(sheet.get_vertex_positions()[0], init_sheet_v[0], atol=1e-5, rtol=1e-5)
    assert_allclose(rod.get_vertex_positions()[0], init_rod_v[0], atol=1e-5, rtol=1e-5)
    assert float((arm.get_dofs_pos()[1] - init_arm_q[1]).abs().max()) > 1e-2

    for _ in range(5):
        env.step()
        assert not bool(env.get_solver_error_envs_mask().any()), "Solver error after partial reset"
    assert torch.all(torch.isfinite(arm.get_dofs_pos()))
    assert torch.all(torch.isfinite(pad.get_vertex_positions()))
    assert torch.all(torch.isfinite(arm.get_skinned_vertices_position(skin_holder["idx"])))
    assert torch.all(torch.isfinite(box.get_pos()))
    assert torch.all(torch.isfinite(sheet.get_vertex_positions()))
    assert torch.all(torch.isfinite(rod.get_vertex_positions()))


def test_v1_2_eden_env_fp64(tmp_path):
    """Combined v1.2.0 Eden EnvBase runs cleanly in fp64 at default 1e9 stiffness."""
    _run_eden_env_combined_v1_2(tmp_path, stiffness=1e9)


@pytest.mark.precision("32")
def test_v1_2_eden_env_fp32(tmp_path):
    """Combined v1.2.0 Eden EnvBase runs cleanly in fp32 at RL-style 1e7 stiffness."""
    _run_eden_env_combined_v1_2(tmp_path, stiffness=1e7)


def test_skinned_mesh_uvs_and_visibility(tmp_path):
    """attach_skinned_mesh validates uvs/visible/surface, defers visual-only LBS updates, and rejects DynamicTexture."""
    from genesis.engine.render_context import DynamicMesh

    mjcf = _write_two_link_mjcf(tmp_path)
    verts = np.array([[0.12, 0.0, 0.22], [0.18, 0.0, 0.22], [0.15, 0.04, 0.22]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int32)
    uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]], dtype=np.float32)
    checker = np.array([[[20, 20, 20], [220, 220, 220]], [[220, 220, 220], [20, 20, 20]]], dtype=np.uint8)
    tex_surface = gs.surfaces.Default(diffuse_texture=gs.textures.ImageTexture(image_array=checker, encoding="srgb"))

    # 1. Fail-fast validation + Eden MochiRigidEntity wrapper + lazy visual-only LBS updates + DynamicMesh UVs
    env = EnvBase(
        env_options=EnvOptions(num_envs=1, sim_dt=1.0 / 60.0, mochi_options=MochiOptions(step_kernel="pipeline")),
        scene_options=SceneOptions(
            plane=PlaneOptions(material=MochiRigidMaterialOptions()),
            arm=EntityOptions(
                file=mjcf,
                is_fixed_base=True,
                is_articulated=True,
                dofs_name=["j1"],
                default_dofs_kp={"j1": 4.0},
                default_dofs_kd={"j1": 0.2},
                material=MochiRigidMaterialOptions(),
            ),
        ),
        show_viewer=False,
    )
    skin_ids = {}

    def _pre_build():
        arm = env.entities["arm"]
        with pytest.raises(gs.GenesisException, match="uvs"):
            arm.attach_skinned_mesh(verts, faces, link="tip", uvs=np.zeros((2, 2), dtype=np.float32))
        with pytest.raises(gs.GenesisException, match="uvs"):
            arm.attach_skinned_mesh(verts, faces, link="tip", uvs=np.zeros((6,), dtype=np.float32))
        with pytest.raises(gs.GenesisException, match="finite"):
            arm.attach_skinned_mesh(verts, faces, link="tip", uvs=np.full((3, 2), np.nan, dtype=np.float32))
        with pytest.raises(gs.GenesisException, match="visible"):
            arm.attach_skinned_mesh(verts, faces, link="tip", visible="false")
        with pytest.raises(gs.GenesisException, match="enable_collision"):
            arm.attach_skinned_mesh(verts, faces, link="tip", enable_collision="false")
        with pytest.raises(gs.GenesisException, match="At least one"):
            arm.attach_skinned_mesh(verts, faces, link="tip", enable_collision=False, visible=False)
        with pytest.raises(gs.GenesisException, match="surface"):
            arm.attach_skinned_mesh(verts, faces, link="tip", surface="not_a_surface")

        # Physics-only invisible collision skin (accepts np.bool_) + visual-only UV-mapped textured render skin
        skin_ids["col"] = arm.attach_skinned_mesh(
            verts, faces, link="tip", enable_collision=np.bool_(True), visible=np.bool_(False)
        )
        skin_ids["vis"] = arm.attach_skinned_mesh(
            verts,
            faces,
            link="tip",
            enable_collision=False,
            visible=True,
            uvs=uvs,
            surface=tex_surface,
        )

    env.register_pre_build_hook(_pre_build)
    env.build()
    env.reset()

    render_ctx = env.mochi_solver.render_context
    assert render_ctx._has_skinned_shapes is True
    dyn_meshes = [s for s in render_ctx._shapes if isinstance(s, DynamicMesh)]
    assert len(dyn_meshes) == 1
    assert_allclose(dyn_meshes[0].uvs, uvs, atol=1e-7)

    # Stepping marks the visual-only skin dirty without computing its LBS inside Newton iterations;
    # update_shapes and get_skinned_vertices_position both refresh it lazily to match the colliding skin.
    arm = env.entities["arm"]
    arm.control_dofs_pos(torch.tensor([[0.45]], device=env.device))
    for _ in range(5):
        env.step()
    assert env.mochi_solver._visual_skinned_dirty is True
    render_ctx.update_shapes(torch.tensor([0], device=env.device), "looks")
    assert env.mochi_solver._visual_skinned_dirty is False
    col_pos = arm.get_skinned_vertices_position(skin_ids["col"])
    vis_pos = arm.get_skinned_vertices_position(skin_ids["vis"])
    assert_allclose(vis_pos, col_pos, atol=1e-6, rtol=1e-6)
    vis_entry = next(
        e for e in env.mochi_solver._skinned_entries if e["entity"] is arm._entity and e["local_idx"] == skin_ids["vis"]
    )
    render_verts = env.mochi_solver._skinned_vverts_render.to_numpy()[vis_entry["v_start"] : vis_entry["v_end"], 0]
    assert_allclose(render_verts, col_pos[0].cpu().numpy(), atol=1e-5, rtol=1e-5)

    # A second step followed by direct readback (without rendering) also refreshes visual-only skin vertices.
    env.step()
    assert env.mochi_solver._visual_skinned_dirty is True
    vis_pos2 = arm.get_skinned_vertices_position(skin_ids["vis"])
    assert env.mochi_solver._visual_skinned_dirty is False
    assert_allclose(vis_pos2, arm.get_skinned_vertices_position(skin_ids["col"]), atol=1e-6, rtol=1e-6)

    # 2. All-invisible skins skip render buffer allocation and updates entirely
    scene_invis = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(step_kernel="pipeline"),
        show_viewer=False,
    )
    scene_invis.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    arm_invis = scene_invis.add_entity(gs.morphs.MJCF(file=mjcf), material=mochi_materials.Rigid())
    arm_invis.attach_skinned_mesh(verts, faces, link="tip", enable_collision=True, visible=False)
    scene_invis.build(n_envs=1)
    rc_invis = scene_invis.mochi_solver.render_context
    assert rc_invis._has_skinned_shapes is False
    assert scene_invis.mochi_solver._skinned_vverts_render is None
    assert [s for s in rc_invis._shapes if isinstance(s, DynamicMesh)] == []

    # 3. DynamicTexture on a visible skinned mesh fails fast at build (matching soft entities)
    scene_dyn = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(step_kernel="pipeline"),
        show_viewer=False,
    )
    scene_dyn.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    arm_dyn = scene_dyn.add_entity(gs.morphs.MJCF(file=mjcf), material=mochi_materials.Rigid())
    dyn_tex = gs.textures.DynamicTexture(resolution=(4, 4))
    arm_dyn.attach_skinned_mesh(
        verts,
        faces,
        link="tip",
        enable_collision=False,
        visible=True,
        uvs=uvs,
        surface=gs.surfaces.Default(diffuse_texture=dyn_tex),
    )
    with pytest.raises(gs.GenesisException, match="DynamicTexture"):
        scene_dyn.build(n_envs=1)


@pytest.mark.parametrize("step_kernel", ("pipeline", "monolith", "graph"))
def test_blended_visual_only_skin_lazy_update(tmp_path, step_kernel):
    """A blended visual-only skin over a nested soft pad updates lazily across all three step kernels."""
    mjcf = _write_two_link_mjcf(tmp_path)
    pad_file = box_tet_lattice_file((0.08, 0.04, 0.03), (2, 1, 1))
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(n_newton_iterations=4, step_kernel=step_kernel),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    arm = scene.add_entity(gs.morphs.MJCF(file=mjcf), material=mochi_materials.Rigid())
    pad = scene.add_entity(
        gs.morphs.Mesh(file=pad_file, pos=(0.18, 0.0, 0.185)),
        material=mochi_materials.Elastic(E=5e4, nu=0.4, rho=1000.0),
    )
    rest_v = np.asarray(pad.init_positions, dtype=np.float64)
    z_max = float(rest_v[:, 2].max())
    pinned_mask = rest_v[:, 2] >= (z_max - 1e-4)
    pinned_verts = np.flatnonzero(pinned_mask).astype(np.int32)
    arm.attach_nested_soft_actor(pad, pinned_verts, link="tip", stress_mode="auto", inertia_mode="unposed")
    skin_verts, skin_faces, blend_verts, blend_weights = _pad_outer_skin(
        rest_v, np.asarray(pad._boundary_triangles(pad.elems), dtype=np.int32), pinned_mask
    )
    col_idx = arm.attach_skinned_mesh(
        skin_verts,
        skin_faces,
        link="tip",
        blend_soft_entities=[pad],
        blend_soft_verts=[blend_verts],
        blend_weights=[blend_weights],
        enable_collision=True,
        visible=False,
    )
    vis_idx = arm.attach_skinned_mesh(
        skin_verts,
        skin_faces,
        link="tip",
        blend_soft_entities=[pad],
        blend_soft_verts=[blend_verts],
        blend_weights=[blend_weights],
        enable_collision=False,
        visible=True,
    )
    rigid_idx = arm.attach_skinned_mesh(
        skin_verts,
        skin_faces,
        link="tip",
        enable_collision=False,
        visible=True,
    )
    scene.build(n_envs=1)
    dof_idx = arm.get_joint("j1").dofs_idx_local
    arm.set_dofs_kp([4.0], dofs_idx_local=dof_idx)
    arm.set_dofs_kv([0.2], dofs_idx_local=dof_idx)
    arm.control_dofs_position(torch.tensor([[0.4]], device=gs.device), dofs_idx_local=dof_idx)

    for _ in range(6):
        scene.step()
    assert scene.mochi_solver._visual_skinned_dirty is True
    vis_pos = arm.get_skinned_vertices_position(vis_idx)
    assert scene.mochi_solver._visual_skinned_dirty is False
    col_pos = arm.get_skinned_vertices_position(col_idx)
    rigid_pos = arm.get_skinned_vertices_position(rigid_idx)
    assert_allclose(vis_pos, col_pos, atol=1e-6, rtol=1e-6)
    # Soft-pad deformation under gravity/inertia must make the blended visual skin diverge from pure rigid LBS.
    assert float(torch.linalg.norm(vis_pos - rigid_pos, dim=-1).max().item()) > 1e-4

    # Render-vertex sync must also copy the blended visual skin into _skinned_vverts_render.
    scene.mochi_solver._update_skinned_render()
    vis_entry = next(e for e in scene.mochi_solver._skinned_entries if e["entity"] is arm and e["local_idx"] == vis_idx)
    render_verts = scene.mochi_solver._skinned_vverts_render.to_numpy()[vis_entry["v_start"] : vis_entry["v_end"], 0]
    assert_allclose(render_verts, vis_pos[0].cpu().numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("visible", (True, False))
def test_all_degenerate_skin_disables_collision(tmp_path, visible):
    """An all-degenerate skin disables collision on both host and device without crashing on step/readback."""
    mjcf = _write_two_link_mjcf(tmp_path)
    scene = create_mochi_scene(
        sim_options=gs.options.SimOptions(dt=1.0 / 60.0),
        mochi_options=MochiOptions(n_newton_iterations=2),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane(), material=mochi_materials.Rigid())
    arm = scene.add_entity(gs.morphs.MJCF(file=mjcf), material=mochi_materials.Rigid())
    # Three collinear vertices form a zero-area triangle -> zero positive-area contact samples.
    degen_verts = np.array([[0.18, 0.0, 0.20], [0.19, 0.0, 0.20], [0.20, 0.0, 0.20]], dtype=np.float64)
    degen_faces = np.array([[0, 1, 2]], dtype=np.int32)
    degen_idx = arm.attach_skinned_mesh(degen_verts, degen_faces, link="tip", enable_collision=True, visible=visible)
    scene.build(n_envs=2)

    solver = scene.mochi_solver
    entry = next(e for e in solver._skinned_entries if e["entity"] is arm and e["local_idx"] == degen_idx)
    assert entry["enable_collision"] is False
    assert bool(solver.skinned_info.skins_enable_collision.to_numpy()[0]) is False
    assert solver._has_visual_only_skinned is True
    assert (solver._skinned_vverts_render is not None) is visible

    dof_idx = arm.get_joint("j1").dofs_idx_local
    arm.set_dofs_kp([4.0], dofs_idx_local=dof_idx)
    arm.control_dofs_position(torch.full((2, 1), 0.3, device=gs.device), dofs_idx_local=dof_idx)
    for _ in range(3):
        scene.step()
    assert solver._visual_skinned_dirty is True
    pos = arm.get_skinned_vertices_position(degen_idx)
    assert solver._visual_skinned_dirty is False
    assert pos.shape == (2, 3, 3)
    assert (
        float(torch.linalg.norm(pos[0] - torch.tensor(degen_verts, dtype=pos.dtype, device=pos.device)).item()) > 1e-4
    )
