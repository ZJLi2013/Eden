# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Contact storage and capture shared by prescribed and coupled garment graphs."""

import torch
import triton

from eden.engine.solvers.nedo.garment import contact as gc
from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import capture_bindings, launch_qd
from eden.engine.solvers.nedo.garment.contact import GarmentDAT
from eden.engine.solvers.nedo.garment.state import ContactPairs, ContactSnapshot

# The coupled graph appends a detection count and the age of the current contact snapshot to the common status buffer.
ITER, REFRESH, LIMIT, UPDATED, VT_COUNT, EE_COUNT, OVERFLOW, DETECTIONS = range(8)


class RecordedGraph:
    """Capture a fixed schedule with a persistent counting grid and contact snapshot."""

    def _init_contacts(self, detector, snapshot, radius):
        self.engine = detector.engine
        if self.engine is None or not self.solver.config.reuse_contacts:
            raise ValueError("Recorded garments require graph-compatible counting contact.")
        device = snapshot.reference.device
        self.drift_stats = torch.empty(11, dtype=torch.int32, device=device)
        self.stitch = self.solver.stitch
        raw = snapshot.contacts
        vt_reserve, ee_reserve = self.solver.config.graph_pair_reserve or (0, 0)
        headroom = 4
        vt_cap = max(headroom * triton.next_power_of_2(max(len(raw.vertex_ids), 1)), 131072, vt_reserve)
        ee_cap = max(headroom * triton.next_power_of_2(max(len(raw.edge_a), 1)), 262144, ee_reserve)
        self.bucket_ends = torch.zeros(32, dtype=torch.int32, device=device)
        self.pairs = ContactPairs(
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(vt_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            torch.empty(ee_cap, dtype=torch.int32, device=device),
            bucket_ends=self.bucket_ends,
            bucket_radius=float(radius),
        )
        self.snapshot = ContactSnapshot(snapshot.reference.clone(), self.pairs)
        self.snapshot_source = None

        self.status = torch.zeros(DETECTIONS + 2 * int(self.joint), dtype=torch.int32, device=device)
        self.pair_counts = self.status[VT_COUNT : EE_COUNT + 1]
        self.condition = torch.ones(1, dtype=torch.int32, device=device)
        self.no_refresh = torch.zeros_like(self.condition)

        self.finish_flag = torch.zeros_like(self.condition)
        self.last_status = [0] * len(self.status)

    def _init_predictor(self, candidate, target, scratch, extra):
        self.candidate = candidate
        self.pred_target = target
        self.projected = scratch
        self.pred_extra = max(extra, 0)
        self.refresh_flag = torch.zeros_like(self.condition)
        if self.pred_extra:
            self.pred_remaining = torch.zeros_like(self.condition)
            self.pred_cond = torch.zeros_like(self.condition)

    def _refresh_if_needed(self):
        self.engine.grid.conditional(self.refresh_flag, self.refresh)

    def _project(self, target, previous, out):
        self.dat.project(
            self.snapshot,
            target,
            previous,
            pair_counts=self.pair_counts,
            positions_out=out,
            refresh_out=self.refresh_flag,
        )

    def _project_prediction(self, previous):
        self._project(self.pred_target, previous, self.candidate)
        self._refresh_if_needed()
        if self.pred_extra:
            launch_qd(
                gc.predictor_init,
                1,
                [self.refresh_flag, self.pred_remaining, self.status, self.pred_cond, self.pred_extra],
            )
            self.engine.grid.conditional(self.pred_cond, self._predictor_step, loop=True)
        self.condition.copy_(1 - self.status[REFRESH : REFRESH + 1])

    def _predictor_step(self):
        self._project(self.pred_target, self.candidate, self.projected)
        self.candidate.copy_(self.projected)
        self._refresh_if_needed()
        launch_qd(gc.predictor_advance, 1, [self.refresh_flag, self.pred_remaining, self.status, self.pred_cond])

    def _add_contacts(self, x, previous, gradient):
        self.dat.add_gradients(
            self.snapshot,
            x,
            previous,
            gradient,
            self.pair_counts,
            self.drift_stats,
            self.solver.model,
            self.solver.config.edge_eps,
            joint=self.joint,
        )

    def load_snapshot(self, snapshot):
        if snapshot is self.snapshot_source:
            return
        contacts = snapshot.contacts
        self.snapshot.reference.copy_(snapshot.reference)
        for dst, src in zip(self.pairs.tensors(), contacts.tensors(), strict=True):
            dst[: len(src)].copy_(src)
        self.status[VT_COUNT].fill_(len(contacts.vertex_ids))
        self.status[EE_COUNT].fill_(len(contacts.edge_a))
        if contacts.bucket_ends is not None and contacts.bucket_radius == self.pairs.bucket_radius:
            self.bucket_ends.copy_(contacts.bucket_ends)
        else:
            self.bucket_ends[:16].fill_(len(contacts.vertex_ids))
            self.bucket_ends[16:].fill_(len(contacts.edge_a))
        self.snapshot_source = snapshot

    def refresh(self):
        engine = self.engine
        x = self.candidate
        engine.run(x)
        v, f, a, b = self.pairs.tensors()
        # One launch publishes the pair lengths, computes the distance-bin
        # offsets and records the exact positions used by the counting grid.
        launch_qd(
            garment.snapshot,
            len(x),
            [
                x,
                self.snapshot.reference,
                engine.cand_cap,
                len(v),
                len(a),
                engine.vt_cap,
                engine.ee_cap,
                self.status,
                engine.scalars,
                engine.bcur,
                self.bucket_ends,
            ],
        )
        engine.scatter((v, f, a, b), status=self.status)

    def _capture_graph(self, *args):
        contact = self.owner.joint if self.joint else self.solver
        self.dat = GarmentDAT(contact.dat, self.pairs)
        self.load(*args)
        stream = torch.cuda.Stream(device=self.status.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            if not self.joint:
                self.refit_body()
            self.prepare()
            if self.pred_extra:
                self._predictor_step()
            self.iteration()
            self.refresh()
            self._launch_finish()
            launch_qd(gc.begin, 1, [self.status, int(self.solver.config.iterations)])
        torch.cuda.current_stream().wait_stream(stream)
        self.pool = torch.cuda.MemPool()
        self.graph = torch.cuda.CUDAGraph()
        with (
            capture_bindings() as bindings,
            torch.cuda.graph(self.graph, stream=stream),
            torch.cuda.use_mem_pool(self.pool),
        ):
            n = self.solver.config.iterations
            launch_qd(gc.begin, 1, [self.status, int(n)])
            if not self.joint:
                self.refit_body()
            self.prepare()
            for _ in range(n):
                self.iteration()
            self._launch_finish()
        self._qd_bindings = bindings
        self.snapshot_source = None
        self.status.zero_()
        self.load(*args)
        self.finish_flag.fill_(1)

    def advance(self, control, measure):
        self.load_controls(control)
        if measure and not self.joint:
            self.finish_flag.zero_()
        self.graph.replay()
        if measure and not self.joint:
            self.finish_flag.fill_(1)

    def check(self):
        self.last_status = self.status.tolist()
        if (
            self.last_status[OVERFLOW]
            or self.last_status[REFRESH]
            or self.last_status[ITER] != self.solver.config.iterations
        ):
            raise RuntimeError(f"Incomplete Garment contact step or capacity exceeded. Status {self.last_status}")
