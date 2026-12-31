"""Two independent entities, including interleaved registrations of articulated links."""

import genesis as gs
import pytest
import torch

from eden.engine.solvers.aero.rigid import SharedRigidAero
from examples.recipes.physics.aero_shared import CASES, DT, build, settings


@pytest.mark.parametrize("case", CASES)
def test_shared_feedback(case, tmp_path):
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    entities, bindings, _ = build(case, scene, tmp_path, batch=2)
    driver, receiver = entities
    opts = settings(tolerance=1e-5)
    try:
        with pytest.raises(ValueError, match="at least one"):
            SharedRigidAero(scene, [], opts)
        with pytest.raises(ValueError, match="appears twice"):
            SharedRigidAero(scene, bindings * 2, opts)

        def initialize():
            scene.reset()
            velocity = torch.zeros_like(driver.get_dofs_velocity())
            if case == "plates":
                velocity[0, 2] = 0.5
            else:
                velocity[0, 0] = -3.0
            driver.set_dofs_velocity(velocity)

        # With independent air the receiver is stationary. Use the same native
        # step without a projection for the generalized momentum reference.
        initialize()
        scene.step()
        before = [entity.get_dofs_velocity().clone() for entity in entities]
        assert not before[1].any()
        initialize()
        isolated = SharedRigidAero(scene, [s for s in bindings if s[0].entity is driver], opts)
        isolated.step()
        assert not receiver.get_dofs_velocity().any()
        isolated_v = driver.get_dofs_velocity().clone()

        initialize()
        shared = SharedRigidAero(scene, bindings, opts)
        shared.step()
        after = [entity.get_dofs_velocity().clone() for entity in entities]
        assert after[1][0].abs().max() > 1e-4
        assert (after[0] - isolated_v).abs().max() > 1e-5
        assert all(not v[1].any() for v in after)
        assert not shared.grid.velocity[1].any()
        assert shared.slip.abs().max() <= opts.tolerance
        reaction = shared.grid.velocity.sum((2, 3, 4)) * shared.grid.cell_mass
        torch.testing.assert_close(reaction, -shared.impulse.sum(1), atol=1e-9, rtol=1e-4)

        # Build a separate point-Jacobian reference for each link, including
        # the shoulder columns of the distal link. No per-link velocity overwrite.
        for entity, v0, v1 in zip(entities, before, after):
            expected = torch.zeros_like(v0)
            for link, points, _ in bindings:
                if link.entity is entity:
                    forces = shared.impulse[:, shared.sample_slices[link.idx]]
                    for point, force in zip(points, forces.unbind(1)):
                        j = entity.get_jacobian(link, local_point=point)[:, :3]
                        expected += (j.mT @ force.unsqueeze(-1)).squeeze(-1)
            measured = (entity.get_mass_mat() @ (v1 - v0).unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(measured, expected, atol=1e-9, rtol=1e-4)
        initialize()
        order = bindings[::-2] + bindings[-2::-2]
        shuffled = SharedRigidAero(scene, order, opts)
        shuffled.step()
        for entity, v in zip(entities, after):
            torch.testing.assert_close(entity.get_dofs_velocity(), v, atol=5e-5, rtol=1e-4)
        torch.testing.assert_close(shuffled.grid.velocity, shared.grid.velocity, atol=5e-5, rtol=1e-4)
        shuffled.reset([1])
        torch.testing.assert_close(shuffled.grid.velocity[0], shared.grid.velocity[0], atol=5e-5, rtol=1e-4)
        shuffled.reset(-1)
        assert not shuffled.grid.velocity[1].any()
        with pytest.raises(gs.GenesisException, match="envs_idx"):
            shuffled.reset(5)
    finally:
        scene.destroy()


def test_two_robots_and_two_free_bodies(tmp_path):
    """An unbatched scene with four entities, mixed joint types and six sampled links."""
    scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=1, gravity=(0.0, 0.0, 0.0)), show_viewer=False)
    plates = [
        scene.add_entity(
            gs.morphs.Box(pos=(0.0, 0.0, z), size=(0.10, 0.10, 0.002)), material=gs.materials.Rigid(rho=40)
        )
        for z in (-0.11, 0.11)
    ]
    robots, surfaces, _ = build("arms", scene, tmp_path, batch=0)
    try:
        points = [(0.02 * i, 0.02 * j, 0.0) for i in range(-2, 3) for j in range(-2, 3)]
        for plate in plates:
            surfaces.append((plate.links[0], points, [(0, 0, 1)] * len(points)))
        shared = SharedRigidAero(scene, surfaces, settings(tolerance=1e-5))
        robots[0].set_dofs_velocity(shared.impulse.new_tensor([-2.0, 0.5]))
        for _ in range(3):
            shared.step()
        assert len(shared.sample_slices) == 6
        for entity in [robots[1], *plates]:
            assert entity.get_dofs_velocity().abs().max() > 1e-5
        assert shared.slip.abs().max() <= shared.grid.options.tolerance
        with pytest.raises(gs.GenesisException, match="envs_idx"):
            shared.reset([0])
        shared.reset()
        assert not shared.grid.velocity.any()
    finally:
        scene.destroy()
