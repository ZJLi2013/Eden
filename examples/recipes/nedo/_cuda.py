"""Export CUDA garment rollouts and collect diagnostics at the configured interval."""

import json
import time
from pathlib import Path

import numpy as np
import torch


def _metrics(solver, owner, step, x, body, terms, elapsed):
    ratio = solver.model.edge_ratios(x)
    row = {
        "step": step,
        "time": step * solver.model.config.dt,
        "seconds": elapsed,
        "edge_p99": float(torch.quantile(ratio, 0.99)),
        "edge_max": float(ratio.max()),
        "bad_edge_fraction": float((ratio > 4).float().mean()),
        "energy": terms,
    }
    query = solver.body_query
    if query is not None:
        planes = query.allocate_planes(len(x), x.device)
        query.query_into(
            x,
            body,
            body,
            planes,
            max_dist=1e8,
            cull_radius=0.001 if query.all_closed else 0.0,
            prev_faces=None,
            refit=True,
        )
        gap = ((x[:, None] - planes.collision_points) * planes.collision_normals).sum(-1)
        row["body_max_depth_mm"] = float((-gap).clamp_min(0).max() * 1000)
    if owner:
        row.update(owner.metrics)
    return row


@torch.no_grad()
def run(scene, motion, example, inverse, weights, output, count, saved):
    output = Path(output)
    backend = motion.garment_graph
    device = backend.position.device
    solver, owner, graph = backend.operators, backend.owner, backend.graph
    # Only this private export loop batches status reads. Errors are sticky
    # across graph replays and checked before any frame or metric is consumed.
    prev_defer = backend.defer_checks
    prev_measure = backend.measure
    backend.defer_checks = True
    try:
        stride = example.plan["check_stride"]
        if not np.isfinite(example.body_at.frames).all():
            raise ValueError("Recorded motion contains non-finite body targets.")
        frames = torch.as_tensor(example.body_at.frames, device=device, dtype=torch.float32)
        body = frames[0]
        order = torch.as_tensor(inverse, device=device)
        positions = torch.empty((len(saved), len(example.start), 3), dtype=torch.float32, pin_memory=True)
        bodies = torch.empty((len(saved), *body.shape), dtype=torch.float32, pin_memory=True)
        positions[0].copy_(torch.as_tensor(np.array(example.start)))
        bodies[0].copy_(body)
        index = 1
        started = time.monotonic()
        with (output / "metrics.jsonl").open("w") as log:
            for step in range(1, count + 1):
                offset = (step - 1) % 64
                if not offset:
                    times = np.arange(step, min(count + 1, step + 64)) * example.dt
                    targets = example.body_at.sample_batch(times, frames)
                backend.target.copy_(targets[offset])
                measure = step % stride == 0 or step == count
                backend.measure = measure
                scene.nedo_solver.substep_post_coupling()
                if step != saved[index] and not measure:
                    continue
                if not measure:
                    graph.check()
                cloth, actual, terms = backend.position, backend.body, backend.terms
                if step == saved[index]:
                    positions[index].copy_(cloth[order], non_blocking=True)
                    bodies[index].copy_(actual, non_blocking=True)
                    index += 1
                if measure:
                    row = _metrics(solver, owner, step, cloth, actual, terms, time.monotonic() - started)
                    print(json.dumps(row, allow_nan=False), file=log, flush=True)
        torch.cuda.current_stream().synchronize()
        elapsed = time.monotonic() - started
    finally:
        backend.defer_checks = prev_defer
        backend.measure = prev_measure
    positions = positions.numpy()
    bodies = bodies.numpy()
    if not np.isfinite(positions).all() or not np.isfinite(bodies).all():
        raise FloatingPointError("Non-finite saved frame in CUDA garment rollout.")
    result = {
        "steps": count,
        "total_steps": example.steps,
        "status": "complete",
        "seconds": elapsed,
        "iterations": solver.config.iterations,
        "predictor_stretch": solver.config.predictor_stretch,
        "checkpoint": str(weights),
        "morton": True,
        "network_backend": "triton",
        "precision": "fp16",
        "grid_row_reserve": solver.config.grid_row_reserve,
        "deformable_body": example.plan.get("deformable_body", False),
        "warp_contacts": True,
        "collision_backend": "counting",
        "cuda_graph": True,
        "dat": True,
        "reuse_contacts": True,
    }
    return positions, bodies, result
