"""Exercise the normal Eden scene API on a released CUDA garment sequence."""

import argparse
from pathlib import Path

import eden  # isort: skip
import genesis as gs  # isort: skip
import torch

from eden.engine.solvers.nedo.deformable_body import DeformableBodyConfig, body_config
from examples.recipes.nedo.standalone import load_example


def check_scene(config, weights, assets=None):
    example = load_example(config, assets)
    # Exercise the boolean shorthand when the released plan uses the defaults.
    if example.plan.get("deformable_body") and body_config(example.plan) == DeformableBodyConfig():
        example.plan["deformable_body"] = True
    scene, entity, motion = example.build(weights, warp_contacts=True)
    try:
        solver = scene.nedo_solver
        backend = motion.garment_graph
        initial = scene.get_state()
        start = entity.get_particles_pos().clone()
        torch.testing.assert_close(start, torch.as_tensor(example.start, device=start.device, dtype=start.dtype))
        example.advance(scene, motion, 1)
        state = scene.get_state()
        saved = [tensor.clone() for _, tensor in backend.state_arrays()]
        pos = entity.get_particles_pos().clone()
        vel = solver.get_particles_vel().clone()
        assert not torch.equal(start, pos)
        assert torch.isfinite(vel).all()
        example.advance(scene, motion, 2)
        next_pos = entity.get_particles_pos().clone()
        if backend.owner is None:
            # Simulate unrelated contacts before restoring the saved face hints.
            backend.graph.body.collision_points.fill_(float("nan"))
            backend.operators.body_query._cache_val.fill_(-1.0)
        scene.reset(state)
        if backend.owner is None:
            assert torch.isfinite(backend.graph.body.collision_points).all()
            assert not (backend.operators.body_query._cache_val == -1.0).all()
        torch.testing.assert_close(entity.get_particles_pos(), pos, atol=0, rtol=0)
        torch.testing.assert_close(solver.get_particles_vel(), vel, atol=0, rtol=0)
        for (name, tensor), previous in zip(backend.state_arrays(), saved, strict=True):
            torch.testing.assert_close(tensor, previous, atol=0, rtol=0, equal_nan=True, msg=name)
        example.advance(scene, motion, 2)
        # State restoration above is exact. Floating-point atomics can vary
        # on the following solve, so check both RMS and worst vertex drift.
        drift = (entity.get_particles_pos() - next_pos).norm(dim=-1)
        rms, peak = drift.square().mean().sqrt().item(), drift.max().item()
        print(f"Replay error in metres, RMS {rms:.8g}, peak {peak:.8g}", flush=True)
        assert rms < 1e-5 and peak < 5e-4
        scene.reset()
        # A supplied state becomes the reset point in Genesis.
        torch.testing.assert_close(entity.get_particles_pos(), pos, atol=0, rtol=0)
        scene.reset(initial)
        torch.testing.assert_close(entity.get_particles_pos(), start, atol=0, rtol=0)
        solver.set_particles_pos(start + 0.0001)
        solver.set_particles_vel(torch.zeros_like(start))
        example.advance(scene, motion, 1)
        solver.check_errno()
        assert torch.isfinite(entity.get_particles_pos()).all()
        print("Passed scene stepping, checkpoint restore, reset and particle setters", flush=True)
    finally:
        scene.destroy()

    if example.plan.get("deformable_body"):
        # Override conflicting YAML settings and force a fresh snapshot every iteration.
        example.plan["solver"].update(collision_backend="grid", reuse_contacts=False)
        example.plan["deformable_body"] = dict(vars(body_config(example.plan)), refresh_interval=1)
        scene, _, motion = example.build(weights, warp_contacts=True, collision_backend="counting", reuse_contacts=True)
        try:
            motion.garment_graph.measure = True
            example.advance(scene, motion, 1)
            assert motion.garment_graph.owner.metrics["joint_detections"] >= scene.nedo_solver.options.iterations
        finally:
            scene.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--assets", type=Path)
    args = parser.parse_args()
    eden.init(backend=gs.cuda)
    try:
        check_scene(args.config, args.weights, args.assets)
    finally:
        gs.destroy()
