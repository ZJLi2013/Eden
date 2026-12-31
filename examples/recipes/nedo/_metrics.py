"""Diagnostics sampled at check_stride. No candidate lists are copied to the host."""

import genesis as gs
import numpy as np
import quadrants as qd
import torch

from eden.engine.solvers.nedo.collision.self_contact import (
    NedoSelfContactPairs,
    NedoSelfContactTopology,
    func_closest_point_edge_edge,
    func_partner,
    func_standalone_closest_point,
)


@qd.func
def _work(gap, dx, radius, epsilon):
    distance = gap.norm()
    work = qd.Vector.zero(qd.f32, 2)
    if 1e-9 < distance < radius:
        normal = gap / distance
        slip = (dx - normal.dot(dx) * normal).norm()
        depth = radius - distance
        load = depth * depth / radius
        ratio = slip / epsilon
        friction = slip - epsilon / 3.0
        if slip < epsilon:
            friction = slip * ratio * (1.0 - ratio / 3.0)
        work = load * qd.Vector([depth / 3.0, friction])
    return work


@qd.kernel
def _pair_work(
    sizes: qd.template(),
    mesh: NedoSelfContactTopology,
    pairs: NedoSelfContactPairs,
    x: qd.Tensor,
    prev: qd.Tensor,
    radius: qd.f32,
    eps: qd.f32,
    edge_eps: qd.f32,
    values: qd.types.ndarray(),
):
    for i in range(sizes.particles + sizes.edges):
        work = qd.Vector.zero(qd.f32, 2)
        if i < sizes.particles:
            for k in range(qd.min(pairs.vt_count[i, 0], sizes.vt_capacity)):
                face = func_partner(pairs.vt_tri, pairs.vt_offset, sizes.vt_stride, sizes.counting, i, k, 0)
                a, b, c = mesh.tri_indices[face, 0], mesh.tri_indices[face, 1], mesh.tri_indices[face, 2]
                point, w = func_standalone_closest_point(x[a, 0], x[b, 0], x[c, 0], x[i, 0])
                gap = x[i, 0] - point
                old = prev[i, 0] - (w[0] * prev[a, 0] + w[1] * prev[b, 0] + w[2] * prev[c, 0])
                work += _work(gap, gap - old, radius, eps)
        else:
            edge = i - sizes.particles
            for k in range(qd.min(pairs.ee_count[edge, 0], sizes.ee_capacity)):
                other = func_partner(pairs.ee_edge, pairs.ee_offset, sizes.ee_stride, sizes.counting, edge, k, 0)
                if edge < other:
                    a, b = mesh.edge_vertices[edge, 0], mesh.edge_vertices[edge, 1]
                    c, d = mesh.edge_vertices[other, 0], mesh.edge_vertices[other, 1]
                    u, v, _dist = func_closest_point_edge_edge(x[a, 0], x[b, 0], x[c, 0], x[d, 0], edge_eps)
                    gap = x[a, 0] + u * (x[b, 0] - x[a, 0]) - (x[c, 0] + v * (x[d, 0] - x[c, 0]))
                    old = prev[a, 0] + u * (prev[b, 0] - prev[a, 0]) - (prev[c, 0] + v * (prev[d, 0] - prev[c, 0]))
                    work += _work(gap, gap - old, radius, eps)
        values[i, 0], values[i, 1] = work[0], work[1]


def _contact_energy(sc, x, prev, stiffness, friction, epsilon, device):
    values = torch.empty((sc.sizes.particles + sc.sizes.edges, 2), device=device, dtype=torch.float32)
    _pair_work(sc.sizes, sc.topology_data, sc.pairs, x, prev, sc.margin, epsilon, sc.edge_parallel_epsilon, values)
    potential, work = values.sum(0).tolist()
    return stiffness * potential, stiffness * friction * work


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def _elastic(model, x):
    terms = {"stretching": 0.0, "bending": 0.0}
    k = model.tri_force
    if len(k):
        a, b, c = x[model.tri_indices[k]].transpose(1, 0, 2)
        f = np.stack((b - a, c - a), -1) @ model.tri_poses[k]
        j = np.linalg.norm(np.cross(f[:, :, 0], f[:, :, 1]), axis=1)
        mu, lam = model.tri_materials[k, :2].T
        terms["stretching"] = 0.5 * np.sum(
            model.tri_areas[k] * (mu * ((f * f).sum((1, 2)) - 2 * j) + (mu + lam) * (j - 1) ** 2)
        )
    k = model.edge_force
    if len(k):
        a, b, c, d = x[model.edge_indices[k]].transpose(1, 0, 2)
        n, m, e = np.cross(c - a, d - a), np.cross(d - b, c - b), d - c
        valid = np.minimum.reduce([np.linalg.norm(z, axis=1) for z in (n, m, e)]) >= 1e-6
        angle = np.arctan2(_dot(np.cross(n, m), _unit(e)), _dot(n, m))
        terms["bending"] = 0.5 * np.sum(
            valid
            * model.edge_bending_properties[k, 0]
            * model.edge_rest_length[k]
            * (angle - model.edge_rest_angle[k]) ** 2
        )
    k = model.tet_force
    if len(k):
        corners = x[model.tet_indices[k]]
        pose = model.tet_poses[k].astype(float)
        f = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ pose
        mu, lam = model.tet_materials[k, :2].astype(float).T
        j = np.linalg.det(f) - 1
        density = mu * ((f * f).sum((1, 2)) - 3 - 2 * j) + (lam + mu) * j * j
        terms["tet_elasticity"] = np.sum(density / (12 * np.linalg.det(pose)))
    return terms


def _garment(example, x, body, energy):
    data = example.garment or {}
    if len(data.get("stitch_indices", ())):
        a, b, c = x[data["stitch_indices"]].transpose(1, 0, 2)
        delta = a - b - data["stitch_ratio"].reshape(-1, 1) * (c - b)
        energy["stitch"] = 0.5 * example.plan["stitch_stiffness"] * np.sum(delta**2)
    if example.plan.get("attachment_stiffness", 0):
        tri = body[data["body_vertex_ids"]]
        a, b, c = tri.transpose(1, 0, 2)
        u = _unit(b - a)
        n = _unit(np.cross(u, c - a))
        target = (tri * data["barycentric"][:, :, None]).sum(1)
        target += (np.stack((u, np.cross(n, u), n), axis=1) * data["local_offset"][:, :, None]).sum(1)
        delta = x[data["cloth_vertex_ids"].ravel()] - target
        energy["attachment"] = 0.5 * example.plan["attachment_stiffness"] * np.sum(delta**2)


def measure(example, solver, motion, step, seconds, x, body):
    """Measure a completed unbatched step before applying the export permutation or render skin."""
    model, engine = solver.model, solver.stepper
    opts = solver.options
    x = x.astype(float)
    prev = solver.nedo_state.particles.pos_prev.to_numpy()[:, 0].astype(float)
    target = engine.scratch.inertia.to_numpy()[:, 0].astype(float)
    gravity = example.plan["physics"]["gravity"]
    if not engine.optimizer.sizes.separate_gravity:
        target[:, 1] += gravity * example.dt**2 * model.particle_free
    energy = _elastic(model, x)
    energy["gravity"] = gravity * (model.particle_mass * x[:, 1]).sum()
    energy["inertia"] = 0.5 * (model.particle_mass * _dot(x - target, x - target)).sum() / example.dt**2
    i, j = model.edge_indices[:, 2:].T
    ratio = np.linalg.norm(x[i] - x[j], axis=1) / np.maximum(model.edge_rest_length, 1e-12)
    row = {
        "step": step,
        "time": step * example.dt,
        "seconds": seconds,
        "energy": energy,
        "edge_p99": float(np.quantile(ratio, 0.99)) if len(ratio) else 0.0,
        "edge_max": float(ratio.max(initial=0)),
        "bad_edge_fraction": float(np.mean(ratio > 4)) if len(ratio) else 0.0,
    }
    sc = engine.self_contact
    eps = opts.friction_epsilon * example.dt
    if sc is not None:
        energy["cloth_contact"], energy["cloth_friction"] = _contact_energy(
            sc, engine._pos, engine._pos_prev, opts.soft_contact_ke, opts.soft_contact_mu, eps, gs.device
        )
    if body is not None:
        _garment(example, x, body, energy)
        if motion is not None:
            motion._query(engine._pos)
            point, normal, shift = np.split(motion.contact.planes.cpu().numpy(), 3, axis=-1)
            gap = np.where(_dot(normal, normal) > 0, _dot(x[:, None] - point, normal), np.inf)
            dx = (x - prev)[:, None] - shift
            slip = np.linalg.norm(dx - _dot(dx, normal)[..., None] * normal, axis=-1)
            if motion.joint is not None:
                joint = motion.joint
                sc = joint.contacts
                potential, work = _contact_energy(
                    sc, joint.data.projected, joint.data.previous, joint.k, motion.friction, eps, gs.device
                )
                energy["pair_contact"] = potential + work
                target = example.body_at(step * example.dt)
                error = np.linalg.norm(body - target, axis=1) * 1000
                if motion.deformable is not None:
                    db = motion.deformable
                    error = error[db.indices]
                    i, j = db.indices[db.edges].T
                    lengths = np.linalg.norm(body[i] - body[j], axis=1)
                    rest = np.linalg.norm(target[i] - target[j], axis=1)
                    row.update(
                        body_motion_max_mm=float(
                            np.linalg.norm(target - motion.body.previous.to_numpy()[:, 0], axis=1).max() * 1000
                        ),
                        body_target_mean_mm=float(error.mean()),
                        body_edge_max=float((lengths / np.maximum(rest, 1e-6)).max()),
                        joint_detections=int(db.scratch.detections.to_numpy()[0]),
                    )
                row.update(
                    iterations=opts.iterations,
                    body_target_rms_mm=float(np.sqrt(np.mean(error**2))),
                    body_target_p99_mm=float(np.quantile(error, 0.99)),
                    body_target_max_mm=float(error.max()),
                )
        else:
            # The released solid scene has a static horizontal box with its top at y=0.
            gap = x[:, 1]
            slip = np.linalg.norm((x - prev)[:, [0, 2]], axis=1)
        row["body_max_depth_mm"] = float(max(0, -gap.min()) * 1000)
        if motion is None or motion.deformable is None:
            ph = example.plan["physics"]
            radius = ph["body_contact_radius"]
            depth = np.maximum(radius - gap, 0)
            load = ph["body_contact_stiffness"] * depth**2 / max(radius, 1e-12)
            energy["body_contact"] = np.sum(load * depth) / 3
            r = np.minimum(slip / eps, 1)
            energy["body_friction"] = example.plan["material"]["friction"] * np.sum(
                load * np.where(slip < eps, slip * r * (1 - r / 3), slip - eps / 3)
            )
    if sc is not None:
        for kind in ("vt", "ee"):
            counts = getattr(sc.pairs, kind + "_count").to_numpy()
            row[kind + "_max_candidates"] = int(counts.max(initial=0))
            if sc.sizes.counting:
                total = getattr(sc.pairs, kind + "_total").to_numpy()
                capacity = getattr(sc.sizes, kind + "_stride") * (
                    sc.sizes.particles if kind == "vt" else sc.sizes.edges
                )
                dropped = np.maximum(total - capacity, 0)
            else:
                dropped = np.maximum(counts - getattr(sc.sizes, kind + "_capacity"), 0)
            row[kind + "_dropped_last_query"] = int(dropped.sum())
    row["energy"] = {k: float(v) for k, v in energy.items()}
    return row
