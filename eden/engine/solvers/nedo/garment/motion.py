"""CUDA garment graph and state bridge for Eden's MotionStepper."""

from dataclasses import replace

import numpy as np
import torch
from genesis.utils.misc import qd_to_torch

from eden.engine.solvers.nedo.checkpoint import load_standalone_checkpoint
from eden.engine.solvers.nedo.constraints import validated_attachments, validated_stitches
from eden.engine.solvers.nedo.deformable_body import body_config
from eden.engine.solvers.nedo.garment.config import Material, PhysicsConfig, SolverConfig
from eden.engine.solvers.nedo.garment.deformable_body import (
    DeformableBody,
    DeformableBodyGraph,
)
from eden.engine.solvers.nedo.garment.energy import StitchEnergy
from eden.engine.solvers.nedo.garment.graph import IterationGraph
from eden.engine.solvers.nedo.garment.model import ModelBuilder
from eden.engine.solvers.nedo.garment.operators import ClothOperators
from eden.engine.solvers.nedo.garment.recorded import OVERFLOW
from eden.engine.solvers.nedo.garment.state import Control, State
from eden.engine.solvers.nedo.network.garment import History


def _build(model_data, start_positions, body_faces, garment, plan, options, control):
    device = control.body_current.device
    settings = plan["solver"].copy()
    settings.pop("warp_contacts", None)
    cfg = SolverConfig(**settings)
    cfg = replace(
        cfg,
        iterations=options.iterations,
        collision_backend=options.collision_backend,
        reuse_contacts=options.reuse_contacts,
        dat=options.dat,
        cuda_graph=options.cuda_graph,
        dat_gamma=options.dat_conservative_bound_relaxation,
        edge_eps=options.edge_parallel_epsilon,
        filter_rings=options.topological_contact_filter_threshold,
    )
    coupled = plan.get("deformable_body") is not None and plan["deformable_body"] is not False
    if coupled:
        config = body_config(plan)
        if config.distance_bins or config.iteration_graph:
            raise ValueError("Disable distance_bins and iteration_graph when using warp_contacts.")
        # A joint query also sees cloth against the body. Reserve roughly
        # twice the counting grid's per-vertex allowance before capture.
        vertices = len(start_positions) + len(control.body_current)
        reserve = 1 << (128 * vertices - 1).bit_length()
        vt, ee = cfg.grid_row_reserve or (0, 0)
        cfg = replace(cfg, grid_row_reserve=(max(vt, reserve), max(ee, 2 * reserve)))

    def tensor(value, dtype=torch.float32):
        return torch.as_tensor(np.array(value, copy=True), dtype=dtype, device=device)

    seams, ratios, stitch_stiffness = validated_stitches(garment, len(start_positions), plan)
    checkpoint = load_standalone_checkpoint(options.checkpoint)
    initial_scale = checkpoint.settings["initial_scale"]
    stitches, ratios = tensor(seams, torch.long), tensor(ratios)
    model = ModelBuilder(
        tensor(model_data.particle_q), tensor(model_data.tri_indices, torch.long), stitches=(stitches, ratios)
    ).build(Material(**plan["material"]), PhysicsConfig(**plan["physics"]), filter_rings=cfg.filter_rings)
    faces = tensor(body_faces, torch.long)
    solver = ClothOperators(model, checkpoint, faces, config=cfg)
    # The captured predictor handles step one as well. Initialize at rest
    # in the animation's first pose without projecting that step twice.
    start = start_positions.clone()
    state = State(
        start,
        tensor(model_data.particle_qd),
        history=History.zeros(start[None], initial_scale),
        candidate=start.clone(),
        inertial=start.clone(),
    )
    attachments = None
    stiffness = plan.get("attachment_stiffness", 0.0)
    if len(stitches) or stiffness:
        ids = []
        if stiffness:
            ids, links, bary, offset = validated_attachments(garment, len(start), len(control.body_current))
            attachments = (tensor(links, torch.long), tensor(bary), tensor(offset))
        solver.stitch = StitchEnergy(stitches, ratios, stitch_stiffness, tensor(ids, torch.long), stiffness)
    owner = None
    if coupled:
        owner = DeformableBody(
            solver,
            control.body_current,
            faces,
            config,
            attachments=attachments,
        )
        if attachments and owner._att_surf_ids is None:
            raise ValueError("Attachments require active body triangles.")
        owner.body_history = History.zeros(owner.body_surf[None], initial_scale)
        owner.joint.detect(owner.joint.pack(start, owner.body_surf))
        graph = DeformableBodyGraph(owner, state, control)
    else:
        if attachments:
            raise ValueError("Garment attachments require a deformable body.")
        state.collision_snapshot = solver.detect(start)
        state.body_contact = solver.body_query.allocate_planes(len(start), device)
        graph = IterationGraph(solver, state, control)
    return solver, owner, graph


class GarmentMotion:
    """Replay one learned step and expose the result through regular Eden state."""

    @torch.no_grad()
    def __init__(self, solver, motion):
        opts = solver.options
        if (
            opts.checkpoint_format != "standalone"
            or not opts.cuda_graph
            or not opts.dat
            or not opts.reuse_contacts
            or opts.collision_backend != "counting"
            or not opts.enable_self_contact
            or opts.network_backend == "quadrants"
            or opts.precision not in ("auto", "fp16")
            or "body_motion" in motion.plan
            or len(solver.model.tri_indices) == 0
            or opts.rest_shape_contact_exclusion_radius
        ):
            raise ValueError(
                "Recorded motion requires standalone cloth, Triton FP16, graph replay and counting DAT with contact reuse."
            )

        def view(field):
            return qd_to_torch(field, copy=False)[:, 0]

        particles = solver.nedo_state.particles
        self.position = view(particles.pos)
        self.velocity = view(particles.vel)
        self.body = view(motion.body.pos)
        self.target = view(motion.body.target)
        self.control = Control(self.body.clone(), self.target)
        self.operators, self.owner, self.graph = _build(
            solver.model, self.position, motion.faces, motion.garment, motion.plan, opts, self.control
        )
        graph = self.graph
        self.live = [self.position, self.velocity]
        self.internal = (
            [graph.cloth_prev, graph.cloth_vel] if self.owner else [graph.state.positions, graph.state.velocity]
        )
        self.measure = False
        self.defer_checks = False
        self.terms = {}

    def state_arrays(self):
        # The snapshot, iteration history and previous animation frame affect
        # the next step. Keep their addresses stable across checkpoint restores.
        g = self.graph
        yield "previous_target", self.control.body_current
        yield "status", g.status
        yield "reference", g.snapshot.reference
        yield "bins", g.bucket_ends
        yield from zip(("vertex", "face", "edge_a", "edge_b"), g.pairs.tensors(), strict=True)
        if self.owner:
            yield "body_surface", g.x_prev[self.owner.nv :]
            yield "previous_velocity", g.cloth_prev_vel
            histories = (g.cloth_history, g.body_history)
        else:
            yield "previous_velocity", g.state.previous_velocity
            # Cached faces can skip sign queries, and -2 skips writing the inactive plane.
            yield "previous_faces", g.body_prev_faces
            yield "collision_points", g.body.collision_points
            yield "collision_displacement", g.body.collision_displacement
            yield "collision_normals", g.body.collision_normals
            yield from g.solver.body_query.state_arrays()
            histories = (g.state.history,)
        for i, history in enumerate(histories):
            yield f"gradient_{i}", history.last_gradient
            yield f"update_{i}", history.last_update
            yield f"scale_{i}", history.log_scale

    @torch.no_grad()
    def invalidate_positions(self):
        g = self.graph
        if self.owner:
            g.x_curr.copy_(g.x_prev)
            g.cloth_curr.copy_(self.position)
        else:
            g.state.candidate.copy_(self.position)
            g.body_prev_faces.fill_(-1)
        g.status[OVERFLOW].zero_()
        g.refresh()
        if g.status[OVERFLOW].item():
            raise RuntimeError("Garment contact capacity exceeded after particle repositioning.")

    @torch.no_grad()
    def step(self):
        graph = self.graph
        torch._foreach_copy_(self.internal, self.live)
        graph.advance(self.control, self.measure)
        if not self.defer_checks or self.measure:
            graph.check()
        _, actual, self.terms = graph.read(self.control, self.measure)
        torch._foreach_copy_(self.live + [self.body, self.control.body_current], self.internal + [actual, self.target])
        if not self.defer_checks and not torch.isfinite(self.position).all().item():
            raise FloatingPointError("Non-finite particle position in CUDA garment step.")

    def close(self):
        """Release captured CUDA graphs, memory pools, and argument bindings."""
        if self.graph is not None and torch.cuda.is_available():
            torch.cuda.current_stream().synchronize()
        graph = self.graph
        if graph is not None:
            graph.graph = None
            graph.pool = None
            graph._qd_bindings = None
        self.graph = None
        self.owner = None
        self.operators = None
        self.live = []
        self.internal = []
