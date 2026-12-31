"""Optional Quadrants (@qd.kernel) accelerators for AERO transport, particles, and diffusion.

Every kernel is algebraically identical to the pure-PyTorch reference path in
``particles.py`` and ``boundaries.py``, operates zero-copy on PyTorch tensors
(both ``float32`` and ``float64``), executes with zero host synchronization, and
eliminates large transient scatter/stencil buffers.

Quadrants is imported lazily only after it has already been initialized (e.g.
via ``gs.init()`` or ``qd.init()``) on a matching backend; standalone pure-PyTorch
callers incur zero Quadrants import or initialization overhead.
"""

import sys
from typing import Any

import torch

_KERNELS: dict[str, Any] | None = None


def can_use_quadrants(*tensors: torch.Tensor) -> bool:
    """Return True when Quadrants is initialized on ``tensors``' device/dtype and autograd is not needed."""
    if not tensors:
        return False
    first = tensors[0]
    if first.dtype not in (torch.float32, torch.float64):
        return False
    grad_on = torch.is_grad_enabled()
    for t in tensors:
        if t.dtype != first.dtype or t.device != first.device:
            return False
        if grad_on and t.requires_grad:
            return False
    if "quadrants" not in sys.modules:
        return False
    import quadrants as qd
    from quadrants.lang import impl

    if impl.get_runtime()._prog is None:
        return False
    arch = impl.current_cfg().arch
    dev = first.device.type
    if dev == "cuda":
        return arch == qd.cuda and first.device.index == torch.cuda.current_device()
    if dev == "cpu":
        return arch in (qd.x64, qd.arm64)
    return False


def _get_kernels() -> dict[str, Any]:
    global _KERNELS
    if _KERNELS is not None:
        return _KERNELS

    import quadrants as qd

    @qd.func
    def _limited_slope(bwd, fwd, zero, half, two):
        res = zero
        if bwd * fwd > zero:
            centered = half * (bwd + fwd)
            bound = two * qd.min(qd.abs(bwd), qd.abs(fwd))
            res = qd.max(qd.min(centered, bound), -bound)
        return res

    @qd.func
    def _max_finite(use_f64: qd.template()):
        # Quadrants parses Python float literals via default_fp (f32 under precision="32"),
        # so build the f64 threshold from f32-safe powers to prevent silent overflow to +inf.
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        res = qd.cast(1e37, fp_t)
        if qd.static(use_f64):
            e30 = qd.cast(1e30, fp_t)
            e150 = e30 * e30 * e30 * e30 * e30
            res = e150 * e150
        return res

    @qd.func
    def _mod_pos(idx: qd.i64, n: qd.i64) -> qd.i32:
        r = idx % n
        if r < 0:
            r += n
        return qd.cast(r, qd.i32)

    @qd.func
    def _load_6_neighbors(
        field: qd.template(),
        b,
        ix,
        iy,
        iz,
        nx,
        ny,
        nz,
        inlet_v,
        comp: qd.template(),
        has_comp: qd.template(),
        periodic: qd.template(),
        inlet_x0: qd.template(),
        inlet_x1: qd.template(),
        inlet_y0: qd.template(),
        inlet_y1: qd.template(),
        inlet_z0: qd.template(),
        inlet_z1: qd.template(),
    ):
        ix_lo = (nx - 1 if ix == 0 else ix - 1) if qd.static(periodic) else qd.max(ix - 1, 0)
        ix_hi = (0 if ix == nx - 1 else ix + 1) if qd.static(periodic) else qd.min(ix + 1, nx - 1)
        iy_lo = (ny - 1 if iy == 0 else iy - 1) if qd.static(periodic) else qd.max(iy - 1, 0)
        iy_hi = (0 if iy == ny - 1 else iy + 1) if qd.static(periodic) else qd.min(iy + 1, ny - 1)
        iz_lo = (nz - 1 if iz == 0 else iz - 1) if qd.static(periodic) else qd.max(iz - 1, 0)
        iz_hi = (0 if iz == nz - 1 else iz + 1) if qd.static(periodic) else qd.min(iz + 1, nz - 1)

        vx_lo = inlet_v * 0
        vx_hi = inlet_v * 0
        vy_lo = inlet_v * 0
        vy_hi = inlet_v * 0
        vz_lo = inlet_v * 0
        vz_hi = inlet_v * 0
        if qd.static(has_comp):
            vx_lo = field[b, comp, ix_lo, iy, iz]
            vx_hi = field[b, comp, ix_hi, iy, iz]
            vy_lo = field[b, comp, ix, iy_lo, iz]
            vy_hi = field[b, comp, ix, iy_hi, iz]
            vz_lo = field[b, comp, ix, iy, iz_lo]
            vz_hi = field[b, comp, ix, iy, iz_hi]
        else:
            vx_lo = field[b, ix_lo, iy, iz]
            vx_hi = field[b, ix_hi, iy, iz]
            vy_lo = field[b, ix, iy_lo, iz]
            vy_hi = field[b, ix, iy_hi, iz]
            vz_lo = field[b, ix, iy, iz_lo]
            vz_hi = field[b, ix, iy, iz_hi]

        if qd.static(not periodic):
            if qd.static(inlet_x0):
                vx_lo = inlet_v if ix == 0 else vx_lo
            if qd.static(inlet_x1):
                vx_hi = inlet_v if ix == nx - 1 else vx_hi
            if qd.static(inlet_y0):
                vy_lo = inlet_v if iy == 0 else vy_lo
            if qd.static(inlet_y1):
                vy_hi = inlet_v if iy == ny - 1 else vy_hi
            if qd.static(inlet_z0):
                vz_lo = inlet_v if iz == 0 else vz_lo
            if qd.static(inlet_z1):
                vz_hi = inlet_v if iz == nz - 1 else vz_hi

        return vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi

    @qd.func
    def _trilinear_sample(
        u: qd.template(),
        b,
        c: qd.template(),
        has_comp: qd.template(),
        qx,
        qy,
        qz,
        nx_c,
        ny_c,
        nz_c,
        periodic: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        zero = qd.cast(0.0, fp_t)
        limit = qd.cast(1e15 if qd.static(use_f64) else 8e6, fp_t)
        max_fin = _max_finite(use_f64)
        fin_all = (qd.abs(qx) <= max_fin) and (qd.abs(qy) <= max_fin) and (qd.abs(qz) <= max_fin)

        x0 = 0
        x1 = 0
        y0 = 0
        y1 = 0
        z0 = 0
        z1 = 0
        fx = zero
        fy = zero
        fz = zero
        if qd.static(periodic):
            # Floats with |q| >= limit are exact integers; keep finite huge coords safe while
            # letting nonfinite inputs propagate cleanly via the return guard below.
            sx = qx if (qd.abs(qx) < limit) else zero
            sy = qy if (qd.abs(qy) < limit) else zero
            sz = qz if (qd.abs(qz) < limit) else zero
            bx_f = qd.floor(sx)
            by_f = qd.floor(sy)
            bz_f = qd.floor(sz)
            fx = sx - bx_f
            fy = sy - by_f
            fz = sz - bz_f
            x0 = _mod_pos(qd.cast(bx_f, qd.i64), qd.cast(nx_c, qd.i64))
            y0 = _mod_pos(qd.cast(by_f, qd.i64), qd.cast(ny_c, qd.i64))
            z0 = _mod_pos(qd.cast(bz_f, qd.i64), qd.cast(nz_c, qd.i64))
            x1 = 0 if x0 + 1 == nx_c else x0 + 1
            y1 = 0 if y0 + 1 == ny_c else y0 + 1
            z1 = 0 if z0 + 1 == nz_c else z0 + 1
        else:
            sx = qx if fin_all else zero
            sy = qy if fin_all else zero
            sz = qz if fin_all else zero
            cx = qd.max(qd.min(sx, qd.cast(nx_c - 1, fp_t)), zero)
            cy = qd.max(qd.min(sy, qd.cast(ny_c - 1, fp_t)), zero)
            cz = qd.max(qd.min(sz, qd.cast(nz_c - 1, fp_t)), zero)
            bx_f = qd.floor(cx)
            by_f = qd.floor(cy)
            bz_f = qd.floor(cz)
            fx = cx - bx_f
            fy = cy - by_f
            fz = cz - bz_f
            x0 = qd.cast(bx_f, qd.i32)
            y0 = qd.cast(by_f, qd.i32)
            z0 = qd.cast(bz_f, qd.i32)
            x1 = qd.min(x0 + 1, nx_c - 1)
            y1 = qd.min(y0 + 1, ny_c - 1)
            z1 = qd.min(z0 + 1, nz_c - 1)

        c000 = zero
        c001 = zero
        c010 = zero
        c011 = zero
        c100 = zero
        c101 = zero
        c110 = zero
        c111 = zero
        if qd.static(has_comp):
            c000 = u[b, c, x0, y0, z0]
            c001 = u[b, c, x0, y0, z1]
            c010 = u[b, c, x0, y1, z0]
            c011 = u[b, c, x0, y1, z1]
            c100 = u[b, c, x1, y0, z0]
            c101 = u[b, c, x1, y0, z1]
            c110 = u[b, c, x1, y1, z0]
            c111 = u[b, c, x1, y1, z1]
        else:
            c000 = u[b, x0, y0, z0]
            c001 = u[b, x0, y0, z1]
            c010 = u[b, x0, y1, z0]
            c011 = u[b, x0, y1, z1]
            c100 = u[b, x1, y0, z0]
            c101 = u[b, x1, y0, z1]
            c110 = u[b, x1, y1, z0]
            c111 = u[b, x1, y1, z1]
        c00 = c000 + fz * (c001 - c000)
        c01 = c010 + fz * (c011 - c010)
        c10 = c100 + fz * (c101 - c100)
        c11 = c110 + fz * (c111 - c110)
        c0 = c00 + fy * (c01 - c00)
        c1 = c10 + fy * (c11 - c10)
        val = c0 + fx * (c1 - c0)
        return val if fin_all else (qx + qy + qz)

    @qd.func
    def _scatter_affine(
        mass: qd.template(),
        mom: qd.template(),
        b,
        ix,
        iy,
        iz,
        nx,
        ny,
        nz,
        v,
        gx,
        gy,
        gz,
        dx,
        dy,
        dz,
        periodic: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        zero = qd.cast(0.0, fp_t)
        half = qd.cast(0.5, fp_t)
        one = qd.cast(1.0, fp_t)
        limit = qd.cast(1e15 if qd.static(use_f64) else 8e6, fp_t)
        max_fin = _max_finite(use_f64)

        in_range_x = qd.abs(dx) < limit
        in_range_y = qd.abs(dy) < limit
        in_range_z = qd.abs(dz) < limit
        finite_x = qd.abs(dx) <= max_fin
        finite_y = qd.abs(dy) <= max_fin
        finite_z = qd.abs(dz) <= max_fin
        fin_all = finite_x and finite_y and finite_z

        # Floats with |d| >= limit (2^23 in FP32, 2^52 in FP64) are exact integers:
        # keep frac=0 so finite huge displacements never produce negative trilinear weights,
        # while NaN/+-Inf keep fx=dx so nonfinite values propagate cleanly to the caller.
        bx_f = qd.floor(dx) if in_range_x else zero
        by_f = qd.floor(dy) if in_range_y else zero
        bz_f = qd.floor(dz) if in_range_z else zero
        fx = (dx - bx_f) if in_range_x else (zero if finite_x else dx)
        fy = (dy - by_f) if in_range_y else (zero if finite_y else dy)
        fz = (dz - bz_f) if in_range_z else (zero if finite_z else dz)
        wx0 = one - qd.abs(fx)
        wx1 = one - qd.abs(one - fx)
        wy0 = one - qd.abs(fy)
        wy1 = one - qd.abs(one - fy)
        wz0 = one - qd.abs(fz)
        wz1 = one - qd.abs(one - fz)
        if qd.static(not periodic):
            # Finite huge displacements exit a bounded grid cleanly with zero mass.
            if finite_x and not in_range_x:
                wx0 = zero
                wx1 = zero
            if finite_y and not in_range_y:
                wy0 = zero
                wy1 = zero
            if finite_z and not in_range_z:
                wz0 = zero
                wz1 = zero

        v0 = v - half * (gx * fx + gy * fy + gz * fz)
        hx = half * gx
        hy = half * gy
        hz = half * gz

        if qd.static(periodic):
            x0 = _mod_pos(qd.cast(ix, qd.i64) + qd.cast(bx_f, qd.i64), qd.cast(nx, qd.i64))
            y0 = _mod_pos(qd.cast(iy, qd.i64) + qd.cast(by_f, qd.i64), qd.cast(ny, qd.i64))
            z0 = _mod_pos(qd.cast(iz, qd.i64) + qd.cast(bz_f, qd.i64), qd.cast(nz, qd.i64))
            x1 = 0 if x0 + 1 == nx else x0 + 1
            y1 = 0 if y0 + 1 == ny else y0 + 1
            z1 = 0 if z0 + 1 == nz else z0 + 1
            for cx in qd.static(range(2)):
                xx = x0 if qd.static(cx == 0) else x1
                wx = wx0 if qd.static(cx == 0) else wx1
                vx = v0 if qd.static(cx == 0) else (v0 + hx)
                for cy in qd.static(range(2)):
                    yy = y0 if qd.static(cy == 0) else y1
                    wxy = wx * (wy0 if qd.static(cy == 0) else wy1)
                    vxy = vx if qd.static(cy == 0) else (vx + hy)
                    for cz in qd.static(range(2)):
                        zz = z0 if qd.static(cz == 0) else z1
                        w = wxy * (wz0 if qd.static(cz == 0) else wz1)
                        val = vxy if qd.static(cz == 0) else (vxy + hz)
                        if (w != zero) or (not fin_all):
                            qd.atomic_add(mass[b, xx, yy, zz], w)
                            qd.atomic_add(mom[b, xx, yy, zz], w * val)
        else:
            bx_i = qd.cast(qd.max(qd.min(bx_f, qd.cast(nx, fp_t)), qd.cast(-nx - 1, fp_t)), qd.i32)
            by_i = qd.cast(qd.max(qd.min(by_f, qd.cast(ny, fp_t)), qd.cast(-ny - 1, fp_t)), qd.i32)
            bz_i = qd.cast(qd.max(qd.min(bz_f, qd.cast(nz, fp_t)), qd.cast(-nz - 1, fp_t)), qd.i32)
            for cx in qd.static(range(2)):
                rx = ix + bx_i + cx
                if 0 <= rx < nx:
                    wx = wx0 if qd.static(cx == 0) else wx1
                    vx = v0 if qd.static(cx == 0) else (v0 + hx)
                    for cy in qd.static(range(2)):
                        ry = iy + by_i + cy
                        if 0 <= ry < ny:
                            wxy = wx * (wy0 if qd.static(cy == 0) else wy1)
                            vxy = vx if qd.static(cy == 0) else (vx + hy)
                            for cz in qd.static(range(2)):
                                rz = iz + bz_i + cz
                                if 0 <= rz < nz:
                                    w = wxy * (wz0 if qd.static(cz == 0) else wz1)
                                    val = vxy if qd.static(cz == 0) else (vxy + hz)
                                    if (w != zero) or (not fin_all):
                                        qd.atomic_add(mass[b, rx, ry, rz], w)
                                        qd.atomic_add(mom[b, rx, ry, rz], w * val)

    @qd.kernel
    def sample_vec3_kernel(
        u: qd.types.ndarray(ndim=5),
        pts: qd.types.ndarray(ndim=3),
        out: qd.types.ndarray(ndim=3),
        nx: qd.i32,
        ny: qd.i32,
        nz: qd.i32,
        periodic: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        half = qd.cast(0.5, fp_t)
        nx0 = nx if qd.static(periodic) else nx + 1
        ny1 = ny if qd.static(periodic) else ny + 1
        nz2 = nz if qd.static(periodic) else nz + 1
        for b, m in qd.ndrange(pts.shape[0], pts.shape[1]):
            px = pts[b, m, 0]
            py = pts[b, m, 1]
            pz = pts[b, m, 2]
            out[b, m, 0] = _trilinear_sample(u, b, 0, True, px, py - half, pz - half, nx0, ny, nz, periodic, use_f64)
            out[b, m, 1] = _trilinear_sample(u, b, 1, True, px - half, py, pz - half, nx, ny1, nz, periodic, use_f64)
            out[b, m, 2] = _trilinear_sample(u, b, 2, True, px - half, py - half, pz, nx, ny, nz2, periodic, use_f64)

    @qd.kernel
    def sample_scalar_kernel(
        field: qd.types.ndarray(ndim=4),
        pts: qd.types.ndarray(ndim=3),
        out: qd.types.ndarray(ndim=4),
        comp: qd.template(),
        periodic: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        half = qd.cast(0.5, fp_t)
        nx_c = field.shape[1]
        ny_c = field.shape[2]
        nz_c = field.shape[3]
        for b, ix, iy, iz in qd.ndrange(field.shape[0], nx_c, ny_c, nz_c):
            m = (ix * ny_c + iy) * nz_c + iz
            px = pts[b, m, 0]
            py = pts[b, m, 1]
            pz = pts[b, m, 2]
            qx = px if qd.static(comp == 0) else (px - half)
            qy = py if qd.static(comp == 1) else (py - half)
            qz = pz if qd.static(comp == 2) else (pz - half)
            out[b, ix, iy, iz] = _trilinear_sample(field, b, 0, False, qx, qy, qz, nx_c, ny_c, nz_c, periodic, use_f64)

    @qd.kernel
    def advect_deposit_kernel(
        u: qd.types.ndarray(ndim=5),
        courant: qd.types.ndarray(ndim=1),
        mass: qd.types.ndarray(ndim=4),
        mom: qd.types.ndarray(ndim=4),
        nx: qd.i32,
        ny: qd.i32,
        nz: qd.i32,
        inlet_val: qd.f64,
        comp: qd.template(),
        periodic: qd.template(),
        inlet_x0: qd.template(),
        inlet_x1: qd.template(),
        inlet_y0: qd.template(),
        inlet_y1: qd.template(),
        inlet_z0: qd.template(),
        inlet_z1: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        zero = qd.cast(0.0, fp_t)
        half = qd.cast(0.5, fp_t)
        two = qd.cast(2.0, fp_t)
        inlet_v = qd.cast(inlet_val, fp_t)
        lx = nx if qd.static(periodic) else nx + (1 if qd.static(comp == 0) else 0)
        ly = ny if qd.static(periodic) else ny + (1 if qd.static(comp == 1) else 0)
        lz = nz if qd.static(periodic) else nz + (1 if qd.static(comp == 2) else 0)
        nx0 = nx if qd.static(periodic) else nx + 1
        ny1 = ny if qd.static(periodic) else ny + 1
        nz2 = nz if qd.static(periodic) else nz + 1
        for b, ix, iy, iz in qd.ndrange(u.shape[0], lx, ly, lz):
            v = u[b, comp, ix, iy, iz]
            c_b = courant[b]
            px0 = qd.cast(ix, fp_t) + (zero if qd.static(comp == 0) else half)
            py0 = qd.cast(iy, fp_t) + (zero if qd.static(comp == 1) else half)
            pz0 = qd.cast(iz, fp_t) + (zero if qd.static(comp == 2) else half)
            u0_s = v
            u1_s = v
            u2_s = v
            if qd.static(comp != 0):
                u0_s = _trilinear_sample(u, b, 0, True, px0, py0 - half, pz0 - half, nx0, ny, nz, periodic, use_f64)
            if qd.static(comp != 1):
                u1_s = _trilinear_sample(u, b, 1, True, px0 - half, py0, pz0 - half, nx, ny1, nz, periodic, use_f64)
            if qd.static(comp != 2):
                u2_s = _trilinear_sample(u, b, 2, True, px0 - half, py0 - half, pz0, nx, ny, nz2, periodic, use_f64)
            mx = px0 + half * c_b * u0_s
            my = py0 + half * c_b * u1_s
            mz = pz0 + half * c_b * u2_s
            dx = c_b * _trilinear_sample(u, b, 0, True, mx, my - half, mz - half, nx0, ny, nz, periodic, use_f64)
            dy = c_b * _trilinear_sample(u, b, 1, True, mx - half, my, mz - half, nx, ny1, nz, periodic, use_f64)
            dz = c_b * _trilinear_sample(u, b, 2, True, mx - half, my - half, mz, nx, ny, nz2, periodic, use_f64)

            vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
                u,
                b,
                ix,
                iy,
                iz,
                lx,
                ly,
                lz,
                inlet_v,
                comp,
                True,
                periodic,
                inlet_x0,
                inlet_x1,
                inlet_y0,
                inlet_y1,
                inlet_z0,
                inlet_z1,
            )
            gx = _limited_slope(v - vx_lo, vx_hi - v, zero, half, two)
            gy = _limited_slope(v - vy_lo, vy_hi - v, zero, half, two)
            gz = _limited_slope(v - vz_lo, vz_hi - v, zero, half, two)
            _scatter_affine(mass, mom, b, ix, iy, iz, lx, ly, lz, v, gx, gy, gz, dx, dy, dz, periodic, use_f64)

    @qd.kernel
    def deposit_kernel(
        field: qd.types.ndarray(ndim=4),
        delta: qd.types.ndarray(ndim=3),
        mass: qd.types.ndarray(ndim=4),
        mom: qd.types.ndarray(ndim=4),
        inlet_val: qd.f64,
        periodic: qd.template(),
        inlet_x0: qd.template(),
        inlet_x1: qd.template(),
        inlet_y0: qd.template(),
        inlet_y1: qd.template(),
        inlet_z0: qd.template(),
        inlet_z1: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        zero = qd.cast(0.0, fp_t)
        half = qd.cast(0.5, fp_t)
        two = qd.cast(2.0, fp_t)
        inlet_v = qd.cast(inlet_val, fp_t)
        nx = field.shape[1]
        ny = field.shape[2]
        nz = field.shape[3]
        for b, ix, iy, iz in qd.ndrange(field.shape[0], nx, ny, nz):
            v = field[b, ix, iy, iz]
            vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
                field,
                b,
                ix,
                iy,
                iz,
                nx,
                ny,
                nz,
                inlet_v,
                0,
                False,
                periodic,
                inlet_x0,
                inlet_x1,
                inlet_y0,
                inlet_y1,
                inlet_z0,
                inlet_z1,
            )
            gx = _limited_slope(v - vx_lo, vx_hi - v, zero, half, two)
            gy = _limited_slope(v - vy_lo, vy_hi - v, zero, half, two)
            gz = _limited_slope(v - vz_lo, vz_hi - v, zero, half, two)
            m = (ix * ny + iy) * nz + iz
            dx = delta[b, m, 0]
            dy = delta[b, m, 1]
            dz = delta[b, m, 2]
            _scatter_affine(mass, mom, b, ix, iy, iz, nx, ny, nz, v, gx, gy, gz, dx, dy, dz, periodic, use_f64)

    @qd.kernel
    def diffuse_kernel(
        field: qd.types.ndarray(ndim=4),
        out: qd.types.ndarray(ndim=4),
        diff: qd.types.ndarray(ndim=1),
        diff_scalar: qd.f64,
        inlet_val: qd.f64,
        diff_is_tensor: qd.template(),
        periodic: qd.template(),
        inlet_x0: qd.template(),
        inlet_x1: qd.template(),
        inlet_y0: qd.template(),
        inlet_y1: qd.template(),
        inlet_z0: qd.template(),
        inlet_z1: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        inlet_v = qd.cast(inlet_val, fp_t)
        d_s = qd.cast(diff_scalar, fp_t)
        nx = field.shape[1]
        ny = field.shape[2]
        nz = field.shape[3]
        for b, ix, iy, iz in qd.ndrange(field.shape[0], nx, ny, nz):
            v = field[b, ix, iy, iz]
            vx_lo, vx_hi, vy_lo, vy_hi, vz_lo, vz_hi = _load_6_neighbors(
                field,
                b,
                ix,
                iy,
                iz,
                nx,
                ny,
                nz,
                inlet_v,
                0,
                False,
                periodic,
                inlet_x0,
                inlet_x1,
                inlet_y0,
                inlet_y1,
                inlet_z0,
                inlet_z1,
            )
            lap = (vx_hi - v) - (v - vx_lo) + (vy_hi - v) - (v - vy_lo) + (vz_hi - v) - (v - vz_lo)
            coeff = d_s
            if qd.static(diff_is_tensor):
                coeff = diff[b]
            out[b, ix, iy, iz] = v + coeff * lap

    @qd.func
    def _flux_1d(
        adv_lo,
        adv_hi,
        vm2,
        vm1,
        v0,
        vp1,
        vp2,
        coord,
        length,
        wind_v,
        nu_v,
        zero,
        half,
        two,
        muscl: qd.template(),
        open_lo: qd.template(),
        open_hi: qd.template(),
    ):
        diff_lo = v0 - vm1
        diff_hi = vp1 - v0
        left_lo = vm1
        right_lo = v0
        left_hi = v0
        right_hi = vp1
        if qd.static(muscl):
            s_m1 = half * _limited_slope(vm1 - vm2, diff_lo, zero, half, two) if coord >= 2 else zero
            s_0 = (
                half * _limited_slope(diff_lo, diff_hi, zero, half, two)
                if (coord >= 1 and coord <= length - 2)
                else zero
            )
            s_p1 = half * _limited_slope(diff_hi, vp2 - vp1, zero, half, two) if coord <= length - 3 else zero
            lo_ext = wind_v if qd.static(open_lo) else vm1
            hi_ext = wind_v if qd.static(open_hi) else vp1
            left_lo = lo_ext if coord == 0 else (vm1 + s_m1)
            right_lo = v0 - s_0
            left_hi = v0 + s_0
            right_hi = hi_ext if coord == length - 1 else (vp1 - s_p1)
        fl = adv_lo * (left_lo if adv_lo >= zero else right_lo) - nu_v * diff_lo
        fh = adv_hi * (left_hi if adv_hi >= zero else right_hi) - nu_v * diff_hi
        return fh - fl

    @qd.kernel
    def open_transport_kernel(
        u: qd.types.ndarray(ndim=5),
        delta: qd.types.ndarray(ndim=5),
        nx: qd.i32,
        ny: qd.i32,
        nz: qd.i32,
        inlet_i: qd.f64,
        wind_i: qd.f64,
        nu_over_dx: qd.f64,
        comp: qd.template(),
        muscl: qd.template(),
        inlet_x0: qd.template(),
        inlet_x1: qd.template(),
        inlet_y0: qd.template(),
        inlet_y1: qd.template(),
        inlet_z0: qd.template(),
        inlet_z1: qd.template(),
        open_x0: qd.template(),
        open_x1: qd.template(),
        open_y0: qd.template(),
        open_y1: qd.template(),
        open_z0: qd.template(),
        open_z1: qd.template(),
        use_f64: qd.template(),
    ):
        fp_t = qd.f64 if qd.static(use_f64) else qd.f32
        zero = qd.cast(0.0, fp_t)
        half = qd.cast(0.5, fp_t)
        two = qd.cast(2.0, fp_t)
        inlet_v = qd.cast(inlet_i, fp_t)
        wind_v = qd.cast(wind_i, fp_t)
        nu_v = qd.cast(nu_over_dx, fp_t)
        lx = nx + (1 if qd.static(comp == 0) else 0)
        ly = ny + (1 if qd.static(comp == 1) else 0)
        lz = nz + (1 if qd.static(comp == 2) else 0)
        for b, ix, iy, iz in qd.ndrange(u.shape[0], lx, ly, lz):
            v0 = u[b, comp, ix, iy, iz]

            # Axis j = 0 (x)
            xm1 = qd.max(ix - 1, 0)
            xp1 = qd.min(ix + 1, lx - 1)
            vm1 = u[b, comp, xm1, iy, iz]
            vp1 = u[b, comp, xp1, iy, iz]
            if qd.static(inlet_x0):
                vm1 = inlet_v if ix == 0 else vm1
            if qd.static(inlet_x1):
                vp1 = inlet_v if ix == lx - 1 else vp1
            vm2 = v0
            vp2 = v0
            if qd.static(muscl):
                vm2 = u[b, comp, qd.max(ix - 2, 0), iy, iz]
                vp2 = u[b, comp, qd.min(ix + 2, lx - 1), iy, iz]
            adv_lo = zero
            adv_hi = zero
            if qd.static(comp == 0):
                adv_lo = half * (u[b, 0, xm1, iy, iz] + v0)
                adv_hi = half * (v0 + u[b, 0, xp1, iy, iz])
            elif qd.static(comp == 1):
                ym = qd.max(iy - 1, 0)
                yp = qd.min(iy, ny - 1)
                adv_lo = half * (u[b, 0, ix, ym, iz] + u[b, 0, ix, yp, iz])
                adv_hi = half * (u[b, 0, ix + 1, ym, iz] + u[b, 0, ix + 1, yp, iz])
            else:
                zm = qd.max(iz - 1, 0)
                zp = qd.min(iz, nz - 1)
                adv_lo = half * (u[b, 0, ix, iy, zm] + u[b, 0, ix, iy, zp])
                adv_hi = half * (u[b, 0, ix + 1, iy, zm] + u[b, 0, ix + 1, iy, zp])
            acc = -_flux_1d(
                adv_lo, adv_hi, vm2, vm1, v0, vp1, vp2, ix, lx, wind_v, nu_v, zero, half, two, muscl, open_x0, open_x1
            )

            # Axis j = 1 (y)
            ym1 = qd.max(iy - 1, 0)
            yp1 = qd.min(iy + 1, ly - 1)
            vm1 = u[b, comp, ix, ym1, iz]
            vp1 = u[b, comp, ix, yp1, iz]
            if qd.static(inlet_y0):
                vm1 = inlet_v if iy == 0 else vm1
            if qd.static(inlet_y1):
                vp1 = inlet_v if iy == ly - 1 else vp1
            vm2 = v0
            vp2 = v0
            if qd.static(muscl):
                vm2 = u[b, comp, ix, qd.max(iy - 2, 0), iz]
                vp2 = u[b, comp, ix, qd.min(iy + 2, ly - 1), iz]
            if qd.static(comp == 1):
                adv_lo = half * (u[b, 1, ix, ym1, iz] + v0)
                adv_hi = half * (v0 + u[b, 1, ix, yp1, iz])
            elif qd.static(comp == 0):
                xm = qd.max(ix - 1, 0)
                xp = qd.min(ix, nx - 1)
                adv_lo = half * (u[b, 1, xm, iy, iz] + u[b, 1, xp, iy, iz])
                adv_hi = half * (u[b, 1, xm, iy + 1, iz] + u[b, 1, xp, iy + 1, iz])
            else:
                zm = qd.max(iz - 1, 0)
                zp = qd.min(iz, nz - 1)
                adv_lo = half * (u[b, 1, ix, iy, zm] + u[b, 1, ix, iy, zp])
                adv_hi = half * (u[b, 1, ix, iy + 1, zm] + u[b, 1, ix, iy + 1, zp])
            acc -= _flux_1d(
                adv_lo, adv_hi, vm2, vm1, v0, vp1, vp2, iy, ly, wind_v, nu_v, zero, half, two, muscl, open_y0, open_y1
            )

            # Axis j = 2 (z)
            zm1 = qd.max(iz - 1, 0)
            zp1 = qd.min(iz + 1, lz - 1)
            vm1 = u[b, comp, ix, iy, zm1]
            vp1 = u[b, comp, ix, iy, zp1]
            if qd.static(inlet_z0):
                vm1 = inlet_v if iz == 0 else vm1
            if qd.static(inlet_z1):
                vp1 = inlet_v if iz == lz - 1 else vp1
            vm2 = v0
            vp2 = v0
            if qd.static(muscl):
                vm2 = u[b, comp, ix, iy, qd.max(iz - 2, 0)]
                vp2 = u[b, comp, ix, iy, qd.min(iz + 2, lz - 1)]
            if qd.static(comp == 2):
                adv_lo = half * (u[b, 2, ix, iy, zm1] + v0)
                adv_hi = half * (v0 + u[b, 2, ix, iy, zp1])
            elif qd.static(comp == 0):
                xm = qd.max(ix - 1, 0)
                xp = qd.min(ix, nx - 1)
                adv_lo = half * (u[b, 2, xm, iy, iz] + u[b, 2, xp, iy, iz])
                adv_hi = half * (u[b, 2, xm, iy, iz + 1] + u[b, 2, xp, iy, iz + 1])
            else:
                ym = qd.max(iy - 1, 0)
                yp = qd.min(iy, ny - 1)
                adv_lo = half * (u[b, 2, ix, ym, iz] + u[b, 2, ix, yp, iz])
                adv_hi = half * (u[b, 2, ix, ym, iz + 1] + u[b, 2, ix, yp, iz + 1])
            acc -= _flux_1d(
                adv_lo, adv_hi, vm2, vm1, v0, vp1, vp2, iz, lz, wind_v, nu_v, zero, half, two, muscl, open_z0, open_z1
            )
            delta[b, comp, ix, iy, iz] = acc

    _KERNELS = {
        "sample_vec3": sample_vec3_kernel,
        "sample_scalar": sample_scalar_kernel,
        "advect_deposit": advect_deposit_kernel,
        "deposit": deposit_kernel,
        "diffuse": diffuse_kernel,
        "open_transport": open_transport_kernel,
    }
    return _KERNELS


def qd_sample_vec3(
    u: torch.Tensor, points: torch.Tensor, size: tuple[int, int, int], *, periodic: bool
) -> torch.Tensor:
    """Trilinearly sample all three staggered MAC velocity components at world-cell points."""
    u_c = u.contiguous()
    pts_c = points.contiguous()
    if pts_c.size(0) != u_c.size(0):
        raise ValueError(f"Batch mismatch between velocity ({u_c.size(0)}) and points ({pts_c.size(0)}).")
    out = torch.empty((u_c.size(0), pts_c.size(1), 3), device=u.device, dtype=u.dtype)
    nx, ny, nz = size
    _get_kernels()["sample_vec3"](u_c, pts_c, out, nx, ny, nz, periodic, u.dtype == torch.float64)
    return out


def qd_sample_scalar(field: torch.Tensor, points: torch.Tensor, comp: int, *, periodic: bool) -> torch.Tensor:
    """Trilinearly sample one staggered MAC component at world-cell points."""
    f_c = field.contiguous()
    pts_c = points.contiguous()
    b, nx_c, ny_c, nz_c = f_c.shape
    expected = nx_c * ny_c * nz_c
    if pts_c.size(0) != b or pts_c.size(1) != expected:
        raise ValueError(f"qd_sample_scalar expected points shape ({b}, {expected}, 3), got {tuple(pts_c.shape)}.")
    out = torch.empty_like(f_c)
    _get_kernels()["sample_scalar"](f_c, pts_c, out, comp, periodic, field.dtype == torch.float64)
    return out


def qd_advect_deposit(
    u: torch.Tensor,
    courant: torch.Tensor,
    comp: int,
    size: tuple[int, int, int],
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused midpoint trace + 6-neighbor limited slope + 8-corner trilinear scatter."""
    u_c = u.contiguous()
    c_c = courant.reshape(-1).contiguous()
    b = u_c.size(0)
    if c_c.numel() != b:
        raise ValueError(f"qd_advect_deposit expected {b} courant values, got {c_c.numel()}.")
    nx, ny, nz = size
    lx = nx if periodic else nx + int(comp == 0)
    ly = ny if periodic else ny + int(comp == 1)
    lz = nz if periodic else nz + int(comp == 2)
    mass = torch.zeros((b, lx, ly, lz), device=u.device, dtype=u.dtype)
    momentum = torch.zeros_like(mass)
    _get_kernels()["advect_deposit"](
        u_c,
        c_c,
        mass,
        momentum,
        nx,
        ny,
        nz,
        float(inlet_val),
        comp,
        periodic,
        inlet_flags[0],
        inlet_flags[1],
        inlet_flags[2],
        inlet_flags[3],
        inlet_flags[4],
        inlet_flags[5],
        u.dtype == torch.float64,
    )
    return mass, momentum


def qd_deposit(
    field: torch.Tensor,
    delta: torch.Tensor,
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 6-neighbor limited slope + 8-corner trilinear affine scatter into (mass, momentum)."""
    f_c = field.contiguous()
    d_c = delta.contiguous()
    b, nx, ny, nz = f_c.shape
    expected = (b, nx * ny * nz, 3)
    if tuple(d_c.shape) != expected:
        raise ValueError(f"qd_deposit expected delta shape {expected}, got {tuple(d_c.shape)}.")
    mass = torch.zeros_like(f_c)
    momentum = torch.zeros_like(f_c)
    _get_kernels()["deposit"](
        f_c,
        d_c,
        mass,
        momentum,
        float(inlet_val),
        periodic,
        inlet_flags[0],
        inlet_flags[1],
        inlet_flags[2],
        inlet_flags[3],
        inlet_flags[4],
        inlet_flags[5],
        field.dtype == torch.float64,
    )
    return mass, momentum


def qd_diffuse(
    field: torch.Tensor,
    diffusion: torch.Tensor | float,
    *,
    periodic: bool,
    inlet_flags: tuple[bool, bool, bool, bool, bool, bool],
    inlet_val: float,
) -> torch.Tensor:
    """Fused 6-neighbor explicit Laplacian diffusion."""
    f_c = field.contiguous()
    out = torch.empty_like(f_c)
    diff_is_tensor = isinstance(diffusion, torch.Tensor)
    if diff_is_tensor:
        diff_arr = diffusion.reshape(-1).contiguous()
        if diff_arr.numel() != f_c.size(0):
            raise ValueError(f"qd_diffuse expected {f_c.size(0)} diffusion coefficients, got {diff_arr.numel()}.")
    else:
        diff_arr = f_c.new_empty(1)
    diff_scalar = 0.0 if diff_is_tensor else float(diffusion)
    _get_kernels()["diffuse"](
        f_c,
        out,
        diff_arr,
        diff_scalar,
        float(inlet_val),
        diff_is_tensor,
        periodic,
        inlet_flags[0],
        inlet_flags[1],
        inlet_flags[2],
        inlet_flags[3],
        inlet_flags[4],
        inlet_flags[5],
        field.dtype == torch.float64,
    )
    return out


def qd_open_transport(
    u: torch.Tensor,
    size: tuple[int, int, int],
    faces: tuple[str, str, str, str, str, str],
    inlet: tuple[float, float, float],
    wind: tuple[float, float, float],
    nu_over_dx: float,
    *,
    muscl: bool,
) -> torch.Tensor:
    """Fused 3-axis conservative donor/MUSCL flux divergence on an OpenBox MAC grid."""
    u_c = u.contiguous()
    delta = torch.zeros_like(u_c)
    nx, ny, nz = size
    inlet_flags = tuple(face == "inlet" for face in faces)
    open_flags = tuple(face == "open" for face in faces)
    use_f64 = u.dtype == torch.float64
    kernel = _get_kernels()["open_transport"]
    for comp in range(3):
        kernel(
            u_c,
            delta,
            nx,
            ny,
            nz,
            float(inlet[comp]),
            float(wind[comp]),
            float(nu_over_dx),
            comp,
            muscl,
            inlet_flags[0],
            inlet_flags[1],
            inlet_flags[2],
            inlet_flags[3],
            inlet_flags[4],
            inlet_flags[5],
            open_flags[0],
            open_flags[1],
            open_flags[2],
            open_flags[3],
            open_flags[4],
            open_flags[5],
            use_f64,
        )
    return delta
