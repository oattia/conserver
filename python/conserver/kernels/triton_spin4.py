"""Exact Triton GPU kernels for Spin(4) associative parallel scan and block action (`Ch10A`)."""

from __future__ import annotations

from typing import Tuple

import torch

from conserver.kernels.triton_ops import HAS_TRITON, _cuda_device_ctx, tl, triton

if HAS_TRITON:

    @triton.jit
    def _qmul_fn(aw, ax, ay, az, bw, bx, by, bz):
        return (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        )

    @triton.jit
    def _qadd_rev_fn(aw, ax, ay, az, bw, bx, by, bz):
        return aw + bw, ax + bx, ay + by, az + bz

    @triton.jit
    def _spin4_scan_fwd_kernel(Q_in, P_out, seq_len, BLOCK_T: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_T)
        m = offs < seq_len
        base = row * seq_len * 4 + offs * 4

        qw = tl.load(Q_in + base + 0, mask=m, other=1.0).to(tl.float32)
        qx = tl.load(Q_in + base + 1, mask=m, other=0.0).to(tl.float32)
        qy = tl.load(Q_in + base + 2, mask=m, other=0.0).to(tl.float32)
        qz = tl.load(Q_in + base + 3, mask=m, other=0.0).to(tl.float32)

        nsq = qw * qw + qx * qx + qy * qy + qz * qz
        act = m & (nsq > 1.0e-24)
        inv_n = tl.rsqrt(tl.where(act, nsq, 1.0))
        uw = tl.where(act, qw * inv_n, 1.0)
        ux = tl.where(act, qx * inv_n, 0.0)
        uy = tl.where(act, qy * inv_n, 0.0)
        uz = tl.where(act, qz * inv_n, 0.0)

        pw, px, py, pz = tl.associative_scan((uw, ux, uy, uz), axis=0, combine_fn=_qmul_fn)
        psq = pw * pw + px * px + py * py + pz * pz
        inv_p = tl.rsqrt(tl.maximum(psq, 1.0e-24))
        tl.store(P_out + base + 0, pw * inv_p, mask=m)
        tl.store(P_out + base + 1, px * inv_p, mask=m)
        tl.store(P_out + base + 2, py * inv_p, mask=m)
        tl.store(P_out + base + 3, pz * inv_p, mask=m)

    @triton.jit
    def _spin4_scan_bwd_kernel(Q_in, P_out, Grad_P, Grad_Q, seq_len, BLOCK_T: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_T)
        m = offs < seq_len
        row_off = row * seq_len * 4
        base = row_off + offs * 4

        qw = tl.load(Q_in + base + 0, mask=m, other=1.0).to(tl.float32)
        qx = tl.load(Q_in + base + 1, mask=m, other=0.0).to(tl.float32)
        qy = tl.load(Q_in + base + 2, mask=m, other=0.0).to(tl.float32)
        qz = tl.load(Q_in + base + 3, mask=m, other=0.0).to(tl.float32)

        nsq = qw * qw + qx * qx + qy * qy + qz * qz
        act = m & (nsq > 1.0e-24)
        inv_n = tl.rsqrt(tl.where(act, nsq, 1.0))
        uw = tl.where(act, qw * inv_n, 1.0)
        ux = tl.where(act, qx * inv_n, 0.0)
        uy = tl.where(act, qy * inv_n, 0.0)
        uz = tl.where(act, qz * inv_n, 0.0)

        pw = tl.load(P_out + base + 0, mask=m, other=1.0).to(tl.float32)
        px = tl.load(P_out + base + 1, mask=m, other=0.0).to(tl.float32)
        py = tl.load(P_out + base + 2, mask=m, other=0.0).to(tl.float32)
        pz = tl.load(P_out + base + 3, mask=m, other=0.0).to(tl.float32)

        gw = tl.load(Grad_P + base + 0, mask=m, other=0.0).to(tl.float32)
        gx = tl.load(Grad_P + base + 1, mask=m, other=0.0).to(tl.float32)
        gy = tl.load(Grad_P + base + 2, mask=m, other=0.0).to(tl.float32)
        gz = tl.load(Grad_P + base + 3, mask=m, other=0.0).to(tl.float32)

        dot_gp = gw * pw + gx * px + gy * py + gz * pz
        gtw = tl.where(m, gw - dot_gp * pw, 0.0)
        gtx = tl.where(m, gx - dot_gp * px, 0.0)
        gty = tl.where(m, gy - dot_gp * py, 0.0)
        gtz = tl.where(m, gz - dot_gp * pz, 0.0)

        # Lie-algebra cotangent term M_t = gt_t * conj(P_t) and suffix sum S_s = sum_{t >= s} M_t
        mw, mx, my, mz = _qmul_fn(gtw, gtx, gty, gtz, pw, -px, -py, -pz)
        sw, sx, sy, sz = tl.associative_scan((mw, mx, my, mz), axis=0, combine_fn=_qadd_rev_fn, reverse=True)

        prev_m = (offs > 0) & m
        prev_base = row_off + (offs - 1) * 4
        ppw = tl.load(P_out + prev_base + 0, mask=prev_m, other=1.0).to(tl.float32)
        ppx = tl.load(P_out + prev_base + 1, mask=prev_m, other=0.0).to(tl.float32)
        ppy = tl.load(P_out + prev_base + 2, mask=prev_m, other=0.0).to(tl.float32)
        ppz = tl.load(P_out + prev_base + 3, mask=prev_m, other=0.0).to(tl.float32)

        # grad_u_s = conj(P_{s-1}) * S_s * P_s
        tw, tx, ty, tz = _qmul_fn(ppw, -ppx, -ppy, -ppz, sw, sx, sy, sz)
        guw, gux, guy, guz = _qmul_fn(tw, tx, ty, tz, pw, px, py, pz)

        dot_ug = uw * guw + ux * gux + uy * guy + uz * guz
        gqw = tl.where(act, (guw - uw * dot_ug) * inv_n, 0.0)
        gqx = tl.where(act, (gux - ux * dot_ug) * inv_n, 0.0)
        gqy = tl.where(act, (guy - uy * dot_ug) * inv_n, 0.0)
        gqz = tl.where(act, (guz - uz * dot_ug) * inv_n, 0.0)

        tl.store(Grad_Q + base + 0, gqw, mask=m)
        tl.store(Grad_Q + base + 1, gqx, mask=m)
        tl.store(Grad_Q + base + 2, gqy, mask=m)
        tl.store(Grad_Q + base + 3, gqz, mask=m)

    @triton.jit
    def _spin4_act_fwd_kernel(QL, QR, Vec, Out, n_blocks, d_tot, BLOCK_B: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        q_off = row * 4
        lw = tl.load(QL + q_off + 0).to(tl.float32)
        lx = tl.load(QL + q_off + 1).to(tl.float32)
        ly = tl.load(QL + q_off + 2).to(tl.float32)
        lz = tl.load(QL + q_off + 3).to(tl.float32)
        rw = tl.load(QR + q_off + 0).to(tl.float32)
        rx = tl.load(QR + q_off + 1).to(tl.float32)
        ry = tl.load(QR + q_off + 2).to(tl.float32)
        rz = tl.load(QR + q_off + 3).to(tl.float32)

        b_offs = tl.arange(0, BLOCK_B)
        bm = b_offs < n_blocks
        v_base = row * d_tot + b_offs * 4
        v0 = tl.load(Vec + v_base + 0, mask=bm, other=0.0).to(tl.float32)
        v1 = tl.load(Vec + v_base + 1, mask=bm, other=0.0).to(tl.float32)
        v2 = tl.load(Vec + v_base + 2, mask=bm, other=0.0).to(tl.float32)
        v3 = tl.load(Vec + v_base + 3, mask=bm, other=0.0).to(tl.float32)

        tw, tx, ty, tz = _qmul_fn(lw, lx, ly, lz, v0, v1, v2, v3)
        yw, yx, yy, yz = _qmul_fn(tw, tx, ty, tz, rw, -rx, -ry, -rz)

        out_dt = Out.dtype.element_ty
        tl.store(Out + v_base + 0, yw.to(out_dt), mask=bm)
        tl.store(Out + v_base + 1, yx.to(out_dt), mask=bm)
        tl.store(Out + v_base + 2, yy.to(out_dt), mask=bm)
        tl.store(Out + v_base + 3, yz.to(out_dt), mask=bm)

    @triton.jit
    def _spin4_act_bwd_kernel(QL, QR, Vec, GO, GQL, GQR, GVec, n_blocks, d_tot, BLOCK_B: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        q_off = row * 4
        lw = tl.load(QL + q_off + 0).to(tl.float32)
        lx = tl.load(QL + q_off + 1).to(tl.float32)
        ly = tl.load(QL + q_off + 2).to(tl.float32)
        lz = tl.load(QL + q_off + 3).to(tl.float32)
        rw = tl.load(QR + q_off + 0).to(tl.float32)
        rx = tl.load(QR + q_off + 1).to(tl.float32)
        ry = tl.load(QR + q_off + 2).to(tl.float32)
        rz = tl.load(QR + q_off + 3).to(tl.float32)

        b_offs = tl.arange(0, BLOCK_B)
        bm = b_offs < n_blocks
        v_base = row * d_tot + b_offs * 4
        v0 = tl.load(Vec + v_base + 0, mask=bm, other=0.0).to(tl.float32)
        v1 = tl.load(Vec + v_base + 1, mask=bm, other=0.0).to(tl.float32)
        v2 = tl.load(Vec + v_base + 2, mask=bm, other=0.0).to(tl.float32)
        v3 = tl.load(Vec + v_base + 3, mask=bm, other=0.0).to(tl.float32)
        g0 = tl.load(GO + v_base + 0, mask=bm, other=0.0).to(tl.float32)
        g1 = tl.load(GO + v_base + 1, mask=bm, other=0.0).to(tl.float32)
        g2 = tl.load(GO + v_base + 2, mask=bm, other=0.0).to(tl.float32)
        g3 = tl.load(GO + v_base + 3, mask=bm, other=0.0).to(tl.float32)

        # grad_v = conj(ql) * g * qr
        tw, tx, ty, tz = _qmul_fn(lw, -lx, -ly, -lz, g0, g1, g2, g3)
        gvw, gvx, gvy, gvz = _qmul_fn(tw, tx, ty, tz, rw, rx, ry, rz)
        gv_dt = GVec.dtype.element_ty
        tl.store(GVec + v_base + 0, gvw.to(gv_dt), mask=bm)
        tl.store(GVec + v_base + 1, gvx.to(gv_dt), mask=bm)
        tl.store(GVec + v_base + 2, gvy.to(gv_dt), mask=bm)
        tl.store(GVec + v_base + 3, gvz.to(gv_dt), mask=bm)

        # grad_ql = sum_b g_b * (qr * conj(v_b))
        qrv_w, qrv_x, qrv_y, qrv_z = _qmul_fn(rw, rx, ry, rz, v0, -v1, -v2, -v3)
        dlw, dlx, dly, dlz = _qmul_fn(g0, g1, g2, g3, qrv_w, qrv_x, qrv_y, qrv_z)
        tl.store(GQL + q_off + 0, tl.sum(dlw, axis=0))
        tl.store(GQL + q_off + 1, tl.sum(dlx, axis=0))
        tl.store(GQL + q_off + 2, tl.sum(dly, axis=0))
        tl.store(GQL + q_off + 3, tl.sum(dlz, axis=0))

        # grad_qr = sum_b conj(g_b) * (ql * v_b)
        qlv_w, qlv_x, qlv_y, qlv_z = _qmul_fn(lw, lx, ly, lz, v0, v1, v2, v3)
        drw, drx, dry, drz = _qmul_fn(g0, -g1, -g2, -g3, qlv_w, qlv_x, qlv_y, qlv_z)
        tl.store(GQR + q_off + 0, tl.sum(drw, axis=0))
        tl.store(GQR + q_off + 1, tl.sum(drx, axis=0))
        tl.store(GQR + q_off + 2, tl.sum(dry, axis=0))
        tl.store(GQR + q_off + 3, tl.sum(drz, axis=0))


class TritonSpin4ScanFn(torch.autograd.Function):
    """Single-launch warp-shuffle Triton forward and backward for `spin4_associative_scan` (`Ch10A`)."""

    @staticmethod
    def forward(ctx, ql: torch.Tensor, qr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.set_materialize_grads(False)
        seq_len = ql.shape[-2]
        if seq_len == 0 or ql.numel() == 0:
            ctx.orig_shapes = (ql.shape, qr.shape)
            ctx.orig_dtypes = (ql.dtype, qr.dtype)
            ctx.n_seqs = 0
            ctx.seq_len = seq_len
            return ql.clone(), qr.clone()
        n_seqs = ql.numel() // (seq_len * 4)
        q_pair = torch.cat(
            (ql.to(torch.float32).reshape(n_seqs, seq_len, 4), qr.to(torch.float32).reshape(n_seqs, seq_len, 4)),
            dim=0,
        ).contiguous()
        p_out = torch.empty_like(q_pair)
        block_t = max(16, 1 << (seq_len - 1).bit_length())
        n_warps = 8 if block_t >= 1024 else 4
        with _cuda_device_ctx(q_pair):
            _spin4_scan_fwd_kernel[(2 * n_seqs,)](q_pair, p_out, seq_len, BLOCK_T=block_t, num_warps=n_warps)
        ctx.save_for_backward(q_pair, p_out)
        ctx.orig_shapes = (ql.shape, qr.shape)
        ctx.orig_dtypes = (ql.dtype, qr.dtype)
        ctx.n_seqs = n_seqs
        ctx.seq_len = seq_len
        pl = p_out[:n_seqs].reshape(ql.shape).to(ql.dtype)
        pr = p_out[n_seqs:].reshape(qr.shape).to(qr.dtype)
        return pl, pr

    @staticmethod
    def backward(ctx, grad_pl: torch.Tensor | None, grad_pr: torch.Tensor | None):
        if grad_pl is None and grad_pr is None:
            return None, None
        n_seqs = ctx.n_seqs
        seq_len = ctx.seq_len
        sh_l, sh_r = ctx.orig_shapes
        dt_l, dt_r = ctx.orig_dtypes
        if n_seqs == 0 or seq_len == 0:
            dev = grad_pl.device if grad_pl is not None else grad_pr.device  # type: ignore[union-attr]
            gql = torch.zeros(sh_l, dtype=dt_l, device=dev) if ctx.needs_input_grad[0] else None
            gqr = torch.zeros(sh_r, dtype=dt_r, device=dev) if ctx.needs_input_grad[1] else None
            return gql, gqr
        q_pair, p_out = ctx.saved_tensors
        gpl = (
            torch.zeros((n_seqs, seq_len, 4), dtype=torch.float32, device=q_pair.device)
            if grad_pl is None
            else grad_pl.to(torch.float32).reshape(n_seqs, seq_len, 4)
        )
        gpr = (
            torch.zeros((n_seqs, seq_len, 4), dtype=torch.float32, device=q_pair.device)
            if grad_pr is None
            else grad_pr.to(torch.float32).reshape(n_seqs, seq_len, 4)
        )
        gp_pair = torch.cat((gpl, gpr), dim=0).contiguous()
        gq_pair = torch.empty_like(q_pair)
        block_t = max(16, 1 << (seq_len - 1).bit_length())
        n_warps = 8 if block_t >= 1024 else 4
        with _cuda_device_ctx(q_pair):
            _spin4_scan_bwd_kernel[(2 * n_seqs,)](
                q_pair, p_out, gp_pair, gq_pair, seq_len, BLOCK_T=block_t, num_warps=n_warps
            )
        gql = gq_pair[:n_seqs].reshape(sh_l).to(dt_l) if ctx.needs_input_grad[0] else None
        gqr = gq_pair[n_seqs:].reshape(sh_r).to(dt_r) if ctx.needs_input_grad[1] else None
        return gql, gqr


class TritonSpin4ActBlocksFn(torch.autograd.Function):
    """Single-launch Triton forward and backward for `_spin4_act_blocks` (`v_b -> qL * v_b * conj(qR)`)."""

    @staticmethod
    def forward(ctx, ql: torch.Tensor, qr: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        d_tot = vec.shape[-1]
        n_blocks = d_tot // 4
        ql_c = ql.contiguous()
        qr_c = qr.contiguous()
        vc = vec.contiguous()
        if d_tot == 0 or vc.numel() == 0:
            ctx.save_for_backward(ql_c, qr_c, vc)
            ctx.n_blocks = n_blocks
            ctx.d_tot = d_tot
            ctx.n_rows = 0
            return vc.clone()
        n_rows = vc.numel() // d_tot
        out = torch.empty_like(vc) if (n_blocks * 4 == d_tot) else vc.clone()
        block_b = max(16, 1 << max(0, n_blocks - 1).bit_length())
        with _cuda_device_ctx(vc):
            _spin4_act_fwd_kernel[(n_rows,)](ql_c, qr_c, vc, out, n_blocks, d_tot, BLOCK_B=block_b, num_warps=1)
        ctx.save_for_backward(ql_c, qr_c, vc)
        ctx.n_blocks = n_blocks
        ctx.d_tot = d_tot
        ctx.n_rows = n_rows
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ql_c, qr_c, vc = ctx.saved_tensors
        goc = grad_out.contiguous()
        n_blocks = ctx.n_blocks
        d_tot = ctx.d_tot
        n_rows = ctx.n_rows
        if d_tot == 0 or n_rows == 0:
            gql = torch.zeros_like(ql_c) if ctx.needs_input_grad[0] else None
            gqr = torch.zeros_like(qr_c) if ctx.needs_input_grad[1] else None
            gv = goc.clone() if ctx.needs_input_grad[2] else None
            return gql, gqr, gv
        gql_f = torch.empty((n_rows, 4), dtype=torch.float32, device=vc.device)
        gqr_f = torch.empty((n_rows, 4), dtype=torch.float32, device=vc.device)
        gvec = torch.empty_like(vc) if (n_blocks * 4 == d_tot) else goc.clone()
        block_b = max(16, 1 << max(0, n_blocks - 1).bit_length())
        with _cuda_device_ctx(vc):
            _spin4_act_bwd_kernel[(n_rows,)](
                ql_c, qr_c, vc, goc, gql_f, gqr_f, gvec, n_blocks, d_tot, BLOCK_B=block_b, num_warps=1
            )
        gql = gql_f.reshape(ql_c.shape).to(ql_c.dtype) if ctx.needs_input_grad[0] else None
        gqr = gqr_f.reshape(qr_c.shape).to(qr_c.dtype) if ctx.needs_input_grad[1] else None
        gv = gvec if ctx.needs_input_grad[2] else None
        return gql, gqr, gv
