# SPDX-License-Identifier: Apache-2.0
# Adapted for Eden garment inference from zhojyu/nedo 7fdfb8c.
"""Build the two-tier Quadrants grid and publish distance-sorted garment contacts."""

import torch
import triton

from eden.engine.solvers.nedo.collision.self_contact import without_fast_math
from eden.engine.solvers.nedo.garment import grid
from eden.engine.solvers.nedo.garment import kernels as garment
from eden.engine.solvers.nedo.garment.compat import launch_qd
from eden.engine.solvers.nedo.garment.cuda import Grid
from eden.engine.solvers.nedo.garment.state import ContactPairs


def _vertex_adj8(edges: torch.Tensor, n_verts: int) -> torch.Tensor:
    """Build fixed-width (n_verts, 8) 1-ring neighbor table padded with -1."""
    device = edges.device
    if not len(edges) or not n_verts:
        return torch.full((max(n_verts, 1), 8), -1, dtype=torch.int32, device=device)
    e0, e1 = edges[:, 0].long(), edges[:, 1].long()
    u = torch.cat((e0, e1))
    v = torch.cat((e1, e0))
    order = (u * n_verts + v).argsort()
    u, v = u[order], v[order]
    # Deduplicate parallel edges so each slot holds a distinct neighbor.
    uniq = torch.ones(len(u), dtype=torch.bool, device=device)
    if len(u) > 1:
        uniq[1:] = (u[1:] != u[:-1]) | (v[1:] != v[:-1])
    u, v = u[uniq], v[uniq]
    deg = torch.bincount(u, minlength=n_verts)
    starts = torch.zeros(n_verts + 1, dtype=torch.long, device=device)
    torch.cumsum(deg, 0, out=starts[1:])
    pos = torch.arange(len(u), device=device) - starts[u]
    keep = pos < 8
    adj8 = torch.full((n_verts, 8), -1, dtype=torch.int32, device=device)
    adj8[u[keep], pos[keep]] = v[keep].to(torch.int32)
    return adj8


def _vertex_to_prim_csr(prim: torch.Tensor, n_verts: int):
    device = prim.device
    n, k = prim.shape
    v_flat = prim.reshape(-1).long()
    p_ids = torch.arange(n, dtype=torch.int32, device=device).repeat_interleave(k)
    order = v_flat.argsort()
    v_sorted = v_flat[order]
    p_sorted = p_ids[order].contiguous()
    deg = torch.bincount(v_sorted, minlength=n_verts)
    off = torch.zeros(n_verts + 1, dtype=torch.int32, device=device)
    torch.cumsum(deg, 0, dtype=torch.int32, out=off[1:])
    return off, p_sorted


def build_filter_tables(
    kind: str,
    prim: torch.Tensor,
    edges: torch.Tensor,
    flt: torch.Tensor,
    n_verts: int,
    nrows: int,
    adj8: torch.Tensor | None = None,
    splits: tuple[int, int] = (-1, -1),
):
    """Build exact 1-ring vertex adjacency flag + 128-bit Bloom/CSR residual filter tables.

    Any pair excluded by `adj8` is verified to be present in `flt` (modulo `splits` body-body
    pruning), so `adj8` + residual Bloom/CSR matches `flt` with zero false positives or misses.
    """
    device = prim.device
    n = len(prim)
    is_vt = kind == "vt"
    empty_adj = torch.full((1, 8), -1, dtype=torch.int32, device=device)
    empty_b = torch.zeros(1, dtype=torch.int64, device=device)
    empty_i = torch.zeros(1, dtype=torch.int32, device=device)
    if not flt.numel() or not n or not nrows:
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    flt_sorted = flt.long().unique(sorted=True).contiguous()
    first = flt_sorted // n
    second = flt_sorted % n
    if is_vt:
        extra = (first[:, None] != prim[second]).all(dim=1)
    else:
        a, b = prim[first].unbind(1)
        c, d = prim[second].unbind(1)
        extra = (a != c) & (a != d) & (b != c) & (b != d)
    if not extra.any():
        return empty_adj, 0, 0, empty_b, empty_b, empty_i, empty_i

    use_adj8 = 0
    if len(edges) > 0:
        if adj8 is None:
            adj8 = _vertex_adj8(edges, n_verts)
        v2p_off, v2p_id = _vertex_to_prim_csr(prim, n_verts)
        ok_flag = torch.ones(1, dtype=torch.int32, device=device)
        launch_qd(garment.verify_adjacency, nrows, [is_vt, adj8, prim, v2p_off, v2p_id, flt_sorted, ok_flag, *splits])
        use_adj8 = int(ok_flag.item())

    rows_ex = first[extra]
    cols_ex = second[extra]
    if use_adj8:
        if is_vt:
            fa, fb, fc = prim[cols_ex].unbind(1)
            ar = adj8[rows_ex]
            covered = ((ar == fa[:, None]) | (ar == fb[:, None]) | (ar == fc[:, None])).any(dim=1)
        else:
            ea, eb = prim[rows_ex].unbind(1)
            ec, ed = prim[cols_ex].unbind(1)
            aa, ab = adj8[ea], adj8[eb]
            covered = ((aa == ec[:, None]) | (aa == ed[:, None]) | (ab == ec[:, None]) | (ab == ed[:, None])).any(dim=1)
        keep = ~covered
        rows_ex = rows_ex[keep]
        cols_ex = cols_ex[keep]
    else:
        adj8 = empty_adj

    has_res = 1 if rows_ex.numel() else 0
    if not has_res:
        return adj8, use_adj8, 0, empty_b, empty_b, empty_i, empty_i

    r32 = rows_ex.to(torch.int32).contiguous()
    c32 = cols_ex.to(torch.int32).contiguous()
    cnts = torch.bincount(r32.long(), minlength=nrows)
    flt_off = torch.zeros(nrows + 1, dtype=torch.int32, device=device)
    torch.cumsum(cnts, 0, dtype=torch.int32, out=flt_off[1:])
    bloom0 = torch.zeros(nrows, dtype=torch.int64, device=device)
    bloom1 = torch.zeros(nrows, dtype=torch.int64, device=device)
    launch_qd(garment.build_bloom, len(r32), [r32, c32, bloom0, bloom1])
    return adj8, use_adj8, has_res, bloom0, bloom1, flt_off, c32


def _extent_threshold(positions: torch.Tensor, prim: torch.Tensor) -> float:
    if not len(prim):
        return 1.0e-6
    pts = positions[prim]
    ext = (pts.amax(1) - pts.amin(1)).amax(1)
    if ext.numel() > 1_000_000:
        ext = ext[:: max(ext.numel() // 1_000_000, 1)]
    return max(1.0e-6, float(ext.quantile(0.95)) * 1.15)


class CountingEngine:
    """Fused two-stage VT + EE spatial-hash detector with 16-bucket distance-sorted output."""

    def __init__(
        self,
        positions: torch.Tensor,
        faces: torch.Tensor,
        edges: torch.Tensor,
        vt_filters: torch.Tensor,
        ee_filters: torch.Tensor,
        radius: float,
        epsilon: float,
        capacities: tuple[int, int],
        cloth_counts: tuple[int, int, int] | None = None,
        cached_filters: tuple | None = None,
    ):
        device = positions.device
        self.device = device
        self.radius = float(radius)
        self.epsilon = float(epsilon)
        self.V = len(positions)
        self.faces = faces.int().contiguous()
        self.edges = edges.int().contiguous()
        self.nf = len(self.faces)
        self.ne = len(self.edges)

        self.vt_splits = (-1, -1) if cloth_counts is None else (cloth_counts[0], cloth_counts[1])
        self.ee_splits = (-1, -1) if cloth_counts is None else (cloth_counts[2], cloth_counts[2])
        self.side = 64 if max(self.nf, self.ne) >= 8192 else 32
        n_parts = 1 if cloth_counts is None else 2
        self.nb = n_parts * (self.side**3 + 4096)
        nb2 = 2 * self.nb

        self.f_thr = _extent_threshold(positions, self.faces)
        self.e_thr = _extent_threshold(positions, self.edges)
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 1
        self.narrow_threads = max(sm_count * 6 * 256, 256)

        # scalars[0..1]=max_ext, [2..3]=cand, [4..5]=out, [6..7]=large_cnt, [8..23]=vt_bcnt, [24..39]=ee_bcnt
        self.scalars = torch.zeros(40, dtype=torch.int32, device=device)
        self.bcur = torch.zeros(32, dtype=torch.int32, device=device)
        self.counts_both = torch.empty(nb2, dtype=torch.int32, device=device)
        self.offsets_both = torch.zeros(nb2 + 1, dtype=torch.int32, device=device)

        # Faces then edges, with a repeated endpoint for edges and a local ID in column 3.
        n = self.nf + self.ne
        self.prim = torch.empty((n, 4), dtype=torch.int32, device=device)
        self.prim[: self.nf, :3] = self.faces
        self.prim[self.nf :, :2] = self.edges
        self.prim[self.nf :, 2] = self.edges[:, 0]
        for part in (self.prim[: self.nf], self.prim[self.nf :]):
            part[:, 3] = torch.arange(len(part), device=device, dtype=torch.int32)
        self.meta = torch.empty_like(self.prim)
        self.bounds = positions.new_empty((n, 2, 3))
        self.grid = Grid(device, self.side)
        self.x_bounds = positions.new_empty((n, 2))
        self.yz_bounds = positions.new_empty((n, 4))
        self.slots = torch.empty((n, 2), dtype=torch.int32, device=device)
        self.large = torch.empty(n, dtype=torch.int32, device=device)

        vt_cap, ee_cap = capacities
        self.vt_cap = max(vt_cap, 1)
        self.ee_cap = max(ee_cap, 1)
        # VT completes broad+narrow before EE begins, so both share one candidate buffer.
        self.cand_cap = max(2 * max(self.vt_cap, self.ee_cap), 65536)
        self.cand_src = torch.empty(self.cand_cap, dtype=torch.int32, device=device)
        self.cand_dst = torch.empty(self.cand_cap, dtype=torch.int32, device=device)
        self.vt_osrc = torch.empty(self.vt_cap, dtype=torch.int32, device=device)
        self.vt_odst = torch.empty(self.vt_cap, dtype=torch.int32, device=device)
        self.ee_osrc = torch.empty(self.ee_cap, dtype=torch.int32, device=device)
        self.ee_odst = torch.empty(self.ee_cap, dtype=torch.int32, device=device)

        if cached_filters is not None:
            self.vt_flt, self.ee_flt = cached_filters
        else:
            shared_adj8 = _vertex_adj8(self.edges, self.V) if (vt_filters.numel() or ee_filters.numel()) else None
            self.vt_flt = build_filter_tables(
                "vt", self.faces, self.edges, vt_filters, self.V, self.V, shared_adj8, self.vt_splits
            )
            self.ee_flt = build_filter_tables(
                "ee", self.edges, self.edges, ee_filters, self.V, self.ne, shared_adj8, self.ee_splits
            )

    def run(self, positions: torch.Tensor):
        """Fill candidate counts, hit counts and bucket histograms on the current Torch stream."""
        self.scalars.zero_()
        self.counts_both.zero_()
        n = len(self.prim)
        if not n:
            return
        splits = [self.vt_splits[1], self.ee_splits[1]]
        scratch = [self.bounds, self.counts_both, self.slots]
        launch_qd(
            grid.count,
            ((self.nf + 31) // 32 + (self.ne + 31) // 32) * 32,
            [
                positions,
                self.prim,
                self.nf,
                self.nb,
                self.side,
                self.radius,
                self.f_thr,
                self.e_thr,
                *splits,
                *scratch,
                self.large,
                self.scalars,
            ],
        )
        launch_qd(grid.count_large, 8192, [self.large, self.scalars, self.nf, self.nb, self.radius, *splits, *scratch])
        torch.cumsum(self.counts_both, 0, dtype=torch.int32, out=self.offsets_both[1:])
        launch_qd(
            grid.scatter,
            n,
            [self.offsets_both, self.slots, self.prim, self.bounds, self.meta, self.x_bounds, self.yz_bounds],
        )

        # Finish VT before EE reuses the candidate arrays.
        if self.nf and self.V:
            self._query(positions, "vt", self.V, self.vt_flt, self.vt_splits, self.f_thr, self.vt_osrc, self.vt_odst)
        if self.ne:
            self._query(positions, "ee", self.ne, self.ee_flt, self.ee_splits, self.e_thr, self.ee_osrc, self.ee_odst)

    def _query(self, positions, name, rows, filters, splits, threshold, src, dst):
        adj, use_adj, residual, low, high, offsets, columns = filters
        self.grid.launch(
            "broad_" + name,
            rows * 32,
            block_dim=128,
            inputs=[
                rows,
                self.nb,
                self.nf,
                positions,
                self.scalars,
                self.offsets_both,
                self.meta,
                self.x_bounds,
                self.yz_bounds,
                adj,
                low,
                high,
                offsets,
                columns,
                self.cand_src,
                self.cand_dst,
                self.cand_cap,
                self.radius,
                threshold,
                use_adj,
                residual,
                *splits,
            ],
        )
        with without_fast_math():
            launch_qd(
                grid.narrow,
                self.narrow_threads,
                [
                    int(name == "ee"),
                    positions,
                    self.meta,
                    self.cand_src,
                    self.cand_dst,
                    self.scalars,
                    src,
                    dst,
                    self.radius,
                    self.epsilon,
                ],
            )

    def initial_counts(self):
        """Read back capacities once during grid sizing. Replay checks the same counters on device."""
        cv, ce, vt, ee = self.scalars[2:6].tolist()
        return vt, cv if cv > self.cand_cap else vt, ee, ce if ce > self.cand_cap else ee

    def pairs(self, vt_total: int, ee_total: int) -> ContactPairs:
        vt_storage = self.vt_osrc.new_empty((2, triton.next_power_of_2(max(vt_total, 1))), dtype=torch.int32)
        v_ids, f_ids = vt_storage[:, :vt_total].unbind()
        ee_storage = self.ee_osrc.new_empty((2, triton.next_power_of_2(max(ee_total, 1))), dtype=torch.int32)
        e_a, e_b = ee_storage[:, :ee_total].unbind()
        bucket_ends = torch.zeros(32, dtype=torch.int32, device=self.device)
        if vt_total or ee_total:
            launch_qd(garment.bucket_prefix, 1, [self.scalars, self.bcur, bucket_ends])
            self.scatter((vt_storage[0], vt_storage[1], ee_storage[0], ee_storage[1]), status=self.scalars)
        return ContactPairs(v_ids, f_ids, e_a, e_b, bucket_ends=bucket_ends, bucket_radius=self.radius)

    def scatter(self, outputs, *, status):
        """Both the initial counters and the capacity-checked replay status hold VT/EE counts at 4:6."""
        launch_qd(
            garment.scatter,
            self.narrow_threads,
            [status, self.bcur, self.vt_osrc, self.vt_odst, self.ee_osrc, self.ee_odst, *outputs],
        )


class Detector:
    """Size the counting grid at the first pose and retain it for graph replay."""

    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.engine = None

    def detect(self, positions, radius):
        model = self.model
        vt, ee = self.config.grid_row_reserve or (0, 0)
        vt = max(vt, min(max(len(positions) * 64, 131072), 4194304))
        ee = max(ee, min(max(len(model.edges) * 64, 262144), 8388608))
        filters = None
        while True:
            engine = CountingEngine(
                positions,
                model.faces,
                model.edges,
                model.vertex_triangle_filter,
                model.edge_edge_filter,
                radius,
                self.config.edge_eps,
                (vt, ee),
                getattr(model, "cloth_counts", None),
                cached_filters=filters,
            )
            engine.run(positions)
            nvt, required_vt, nee, required_ee = engine.initial_counts()
            if required_vt <= vt and required_ee <= ee:
                self.engine = engine
                return engine.pairs(nvt, nee)
            filters = engine.vt_flt, engine.ee_flt
            vt, ee = max(vt, required_vt), max(ee, required_ee)
            del engine
