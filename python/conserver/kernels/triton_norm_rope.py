"""Hardware-agnostic Triton kernels for RMSNorm/EpistemicNorm and fused Banded-RoPE + QK-RMSNorm (`Ch03A`, `Ch10B`)."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from conserver.kernels.triton_ops import HAS_TRITON, _cuda_device_ctx, tl, triton

if HAS_TRITON:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X,
        W,
        Y,
        InvRms,
        sx_r,
        sy_r,
        n_rows,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        ISOTROPIC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < n_cols
        xf = tl.load(X + row * sx_r + cols, mask=mask, other=0.0).to(tl.float32)
        msq = tl.sum(xf * xf, axis=0) / n_cols
        inv_rms = tl.rsqrt(msq + eps).to(tl.float32)
        tl.store(InvRms + row, inv_rms)
        yf = xf * inv_rms
        if HAS_WEIGHT:
            if ISOTROPIC:
                w = tl.load(W).to(tl.float32)
                yf = yf * w
            else:
                w = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
                yf = yf * w
        tl.store(Y + row * sy_r + cols, yf.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        X,
        W,
        DY,
        InvRms,
        DX,
        DWPartial,
        sx_r,
        sdy_r,
        sdx_r,
        n_rows,
        n_cols,
        n_progs,
        HAS_WEIGHT: tl.constexpr,
        NEED_DW: tl.constexpr,
        ISOTROPIC: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < n_cols
        inv_d = 1.0 / n_cols

        if HAS_WEIGHT:
            if ISOTROPIC:
                w_val = tl.load(W).to(tl.float32)
            else:
                w_val = tl.load(W + cols, mask=mask, other=1.0).to(tl.float32)
        else:
            w_val = 1.0

        if NEED_DW:
            if ISOTROPIC:
                dw_iso = 0.0
            else:
                dw_vec = tl.zeros([BLOCK_D], dtype=tl.float32)

        for row in range(pid, n_rows, n_progs):
            r64 = row.to(tl.int64)
            xf = tl.load(X + r64 * sx_r + cols, mask=mask, other=0.0).to(tl.float32)
            dyf = tl.load(DY + r64 * sdy_r + cols, mask=mask, other=0.0).to(tl.float32)
            r = tl.load(InvRms + r64).to(tl.float32)
            u = xf * r
            if NEED_DW:
                if ISOTROPIC:
                    dw_iso += tl.sum(dyf * u, axis=0)
                else:
                    dw_vec += dyf * u
            g = dyf * w_val
            mean_gu = tl.sum(g * u, axis=0) * inv_d
            dx = r * (g - u * mean_gu)
            tl.store(DX + r64 * sdx_r + cols, dx.to(DX.dtype.element_ty), mask=mask)

        if NEED_DW:
            if ISOTROPIC:
                tl.store(DWPartial + pid, dw_iso)
            else:
                tl.store(DWPartial + pid * n_cols + cols, dw_vec, mask=mask)


def can_run_triton_rmsnorm(x: torch.Tensor, weight: Optional[torch.Tensor]) -> bool:
    if not (HAS_TRITON and x.is_cuda and x.numel() > 0):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if x.shape[-1] <= 0 or x.shape[-1] > 16384:
        return False
    if weight is not None and (
        not weight.is_cuda or weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
    ):
        return False
    return True


class TritonRMSNormFn(torch.autograd.Function):
    """Hardware-agnostic single-pass Triton forward and backward for `RMSNorm` and `EpistemicNorm`."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        eps: float,
        isotropic: bool,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        xc = x if x.stride(-1) == 1 else x.contiguous()
        n_cols = xc.shape[-1]
        n_rows = xc.numel() // n_cols
        x_2d = xc.reshape(n_rows, n_cols) if xc.is_contiguous() else xc.contiguous().reshape(n_rows, n_cols)
        y_2d = torch.empty((n_rows, n_cols), dtype=out_dtype, device=x.device)
        inv_rms = torch.empty((n_rows,), dtype=torch.float32, device=x.device)

        has_w = weight is not None
        wc = weight.contiguous() if has_w else x_2d
        block_d = max(16, triton.next_power_of_2(n_cols))
        n_warps = 4 if block_d <= 1024 else (8 if block_d <= 4096 else 16)

        if n_rows > 0:
            with _cuda_device_ctx(x_2d):
                _rmsnorm_fwd_kernel[(n_rows,)](
                    x_2d,
                    wc,
                    y_2d,
                    inv_rms,
                    x_2d.stride(0),
                    y_2d.stride(0),
                    n_rows,
                    n_cols,
                    float(eps),
                    HAS_WEIGHT=has_w,
                    ISOTROPIC=bool(isotropic),
                    BLOCK_D=block_d,
                    num_warps=n_warps,
                )
        if has_w:
            ctx.save_for_backward(x_2d, inv_rms, wc)
        else:
            ctx.save_for_backward(x_2d, inv_rms)
        ctx.has_w = has_w
        ctx.isotropic = bool(isotropic)
        ctx.orig_shape = x.shape
        ctx.w_dtype = weight.dtype if has_w else torch.float32
        ctx.w_shape = weight.shape if has_w else torch.Size(())
        return y_2d.reshape(x.shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x_2d, inv_rms = saved[0], saved[1]
        wc = saved[2] if ctx.has_w else x_2d
        n_rows, n_cols = x_2d.shape
        dy_2d = grad_out.contiguous().reshape(n_rows, n_cols)
        dx_2d = torch.empty_like(x_2d)

        need_dw = ctx.has_w and ctx.needs_input_grad[1]
        if n_rows == 0:
            dw = torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=x_2d.device) if need_dw else None
            dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
            return dx, dw, None, None, None
        n_progs = min(n_rows, 512) if need_dw else n_rows
        if need_dw:
            dw_cols = 1 if ctx.isotropic else n_cols
            dw_partial = torch.empty((n_progs, dw_cols), dtype=torch.float32, device=x_2d.device)
        else:
            dw_partial = inv_rms

        block_d = max(16, triton.next_power_of_2(n_cols))
        n_warps = 4 if block_d <= 1024 else (8 if block_d <= 4096 else 16)
        with _cuda_device_ctx(x_2d):
            _rmsnorm_bwd_kernel[(n_progs,)](
                x_2d,
                wc,
                dy_2d,
                inv_rms,
                dx_2d,
                dw_partial,
                x_2d.stride(0),
                dy_2d.stride(0),
                dx_2d.stride(0),
                n_rows,
                n_cols,
                n_progs,
                HAS_WEIGHT=ctx.has_w,
                NEED_DW=need_dw,
                ISOTROPIC=ctx.isotropic,
                BLOCK_D=block_d,
                num_warps=n_warps,
            )
        dw = dw_partial.sum(dim=0).reshape(ctx.w_shape).to(ctx.w_dtype) if need_dw else None
        dx = dx_2d.reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
        return dx, dw, None, None, None


if HAS_TRITON:

    @triton.jit
    def _qk_rope_norm_fwd_kernel(
        QN,
        URot,
        CosB,
        SinB,
        W,
        Out,
        InvRms,
        sqn_b,
        sqn_t,
        sur_b,
        sur_t,
        sc_b,
        sc_t,
        seq_len,
        n_heads,
        nope_dim,
        n_pairs,
        pairs_per_band,
        head_dim,
        eps,
        HAS_NOPE: tl.constexpr,
        HAS_NORM: tl.constexpr,
        BLOCK_NOPE: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % n_heads
        bt = pid // n_heads
        t = bt % seq_len
        b = bt // seq_len

        sq_sum = 0.0
        if HAS_NOPE:
            offs_n = tl.arange(0, BLOCK_NOPE)
            mask_n = offs_n < nope_dim
            qn_f = tl.load(QN + b * sqn_b + t * sqn_t + h * nope_dim + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            if HAS_NORM:
                sq_sum = sq_sum + tl.sum(qn_f * qn_f, axis=0)

        p = tl.arange(0, BLOCK_PAIRS)
        mask_p = p < n_pairs
        band = p // pairs_per_band
        p_in_b = p % pairs_per_band
        ur_off = b * sur_b + t * sur_t + (band * n_heads + h) * (2 * pairs_per_band) + 2 * p_in_b
        u0 = tl.load(URot + ur_off + 0, mask=mask_p, other=0.0).to(tl.float32)
        u1 = tl.load(URot + ur_off + 1, mask=mask_p, other=0.0).to(tl.float32)
        cs_off = b * sc_b + t * sc_t + band
        c_val = tl.load(CosB + cs_off, mask=mask_p, other=1.0).to(tl.float32)
        s_val = tl.load(SinB + cs_off, mask=mask_p, other=0.0).to(tl.float32)
        r0 = c_val * u0 - s_val * u1
        r1 = s_val * u0 + c_val * u1
        if HAS_NORM:
            sq_sum = sq_sum + tl.sum(r0 * r0 + r1 * r1, axis=0)
            inv_rms = tl.rsqrt(sq_sum * (1.0 / head_dim) + eps).to(tl.float32)
            tl.store(InvRms + pid, inv_rms)
            w_s = tl.load(W).to(tl.float32)
            scale = inv_rms * w_s
            if HAS_NOPE:
                qn_f = qn_f * scale
            r0 = r0 * scale
            r1 = r1 * scale

        out_base = Out + pid * head_dim
        out_dt = Out.dtype.element_ty
        if HAS_NOPE:
            tl.store(out_base + offs_n, qn_f.to(out_dt), mask=mask_n)
        tl.store(out_base + nope_dim + 2 * p + 0, r0.to(out_dt), mask=mask_p)
        tl.store(out_base + nope_dim + 2 * p + 1, r1.to(out_dt), mask=mask_p)

    @triton.jit
    def _qk_rope_bwd_nono_kernel(
        CosB,
        SinB,
        DY,
        DQN,
        DURot,
        sc_b,
        sc_t,
        sdy_b,
        sdy_h,
        sdy_t,
        seq_len,
        n_heads,
        nope_dim,
        n_pairs,
        n_bands,
        pairs_per_band,
        HAS_NOPE: tl.constexpr,
        NEED_DQN: tl.constexpr,
        NEED_DUR: tl.constexpr,
        BLOCK_NOPE: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % n_heads
        bt = pid // n_heads
        t = bt % seq_len
        b = bt // seq_len

        dy_base = DY + b * sdy_b + h * sdy_h + t * sdy_t
        if HAS_NOPE and NEED_DQN:
            offs_n = tl.arange(0, BLOCK_NOPE)
            mask_n = offs_n < nope_dim
            dy_n = tl.load(dy_base + offs_n, mask=mask_n, other=0.0)
            tl.store(DQN + pid * nope_dim + offs_n, dy_n.to(DQN.dtype.element_ty), mask=mask_n)

        if NEED_DUR:
            p = tl.arange(0, BLOCK_PAIRS)
            mask_p = p < n_pairs
            band = p // pairs_per_band
            p_in_b = p % pairs_per_band
            cs_off = b * sc_b + t * sc_t + band
            c_val = tl.load(CosB + cs_off, mask=mask_p, other=1.0).to(tl.float32)
            s_val = tl.load(SinB + cs_off, mask=mask_p, other=0.0).to(tl.float32)
            dy_r0 = tl.load(dy_base + nope_dim + 2 * p + 0, mask=mask_p, other=0.0).to(tl.float32)
            dy_r1 = tl.load(dy_base + nope_dim + 2 * p + 1, mask=mask_p, other=0.0).to(tl.float32)
            du0 = c_val * dy_r0 + s_val * dy_r1
            du1 = -s_val * dy_r0 + c_val * dy_r1
            ur_row_stride = n_bands * n_heads * (2 * pairs_per_band)
            dur_off = bt * ur_row_stride + (band * n_heads + h) * (2 * pairs_per_band) + 2 * p_in_b
            dur_dt = DURot.dtype.element_ty
            tl.store(DURot + dur_off + 0, du0.to(dur_dt), mask=mask_p)
            tl.store(DURot + dur_off + 1, du1.to(dur_dt), mask=mask_p)

    @triton.jit
    def _qk_rope_norm_bwd_kernel(
        QN,
        URot,
        CosB,
        SinB,
        W,
        DY,
        InvRms,
        DQN,
        DURot,
        DWPartial,
        sqn_b,
        sqn_t,
        sur_b,
        sur_t,
        sc_b,
        sc_t,
        sdy_b,
        sdy_h,
        sdy_t,
        n_rows,
        n_progs,
        seq_len,
        n_heads,
        nope_dim,
        n_pairs,
        n_bands,
        pairs_per_band,
        head_dim,
        HAS_NOPE: tl.constexpr,
        HAS_NORM: tl.constexpr,
        NEED_DQN: tl.constexpr,
        NEED_DUR: tl.constexpr,
        NEED_DW: tl.constexpr,
        BLOCK_NOPE: tl.constexpr,
        BLOCK_PAIRS: tl.constexpr,
    ):
        prog_id = tl.program_id(0)
        p = tl.arange(0, BLOCK_PAIRS)
        mask_p = p < n_pairs
        band = p // pairs_per_band
        p_in_b = p % pairs_per_band
        if HAS_NOPE:
            offs_n = tl.arange(0, BLOCK_NOPE)
            mask_n = offs_n < nope_dim
        w_val = tl.load(W).to(tl.float32) if HAS_NORM else 1.0
        dw_iso = 0.0
        inv_hd = 1.0 / head_dim
        ur_row_stride = n_bands * n_heads * (2 * pairs_per_band)

        for pid_i in range(prog_id, n_rows, n_progs):
            pid = pid_i.to(tl.int64)
            h = pid % n_heads
            bt = pid // n_heads
            t = bt % seq_len
            b = bt // seq_len

            dy_base = DY + b * sdy_b + h * sdy_h + t * sdy_t
            if HAS_NOPE:
                qn_f = tl.load(QN + b * sqn_b + t * sqn_t + h * nope_dim + offs_n, mask=mask_n, other=0.0).to(
                    tl.float32
                )
                dy_n = tl.load(dy_base + offs_n, mask=mask_n, other=0.0).to(tl.float32)

            ur_off = b * sur_b + t * sur_t + (band * n_heads + h) * (2 * pairs_per_band) + 2 * p_in_b
            u0 = tl.load(URot + ur_off + 0, mask=mask_p, other=0.0).to(tl.float32)
            u1 = tl.load(URot + ur_off + 1, mask=mask_p, other=0.0).to(tl.float32)
            cs_off = b * sc_b + t * sc_t + band
            c_val = tl.load(CosB + cs_off, mask=mask_p, other=1.0).to(tl.float32)
            s_val = tl.load(SinB + cs_off, mask=mask_p, other=0.0).to(tl.float32)
            r0 = c_val * u0 - s_val * u1
            r1 = s_val * u0 + c_val * u1

            dy_r0 = tl.load(dy_base + nope_dim + 2 * p + 0, mask=mask_p, other=0.0).to(tl.float32)
            dy_r1 = tl.load(dy_base + nope_dim + 2 * p + 1, mask=mask_p, other=0.0).to(tl.float32)

            if HAS_NORM:
                r = tl.load(InvRms + pid).to(tl.float32)
                ur0 = r0 * r
                ur1 = r1 * r
                dot_u = tl.sum(dy_r0 * ur0 + dy_r1 * ur1, axis=0)
                if HAS_NOPE:
                    un = qn_f * r
                    dot_u = dot_u + tl.sum(dy_n * un, axis=0)
                if NEED_DW:
                    dw_iso += dot_u
                mean_gu = (dot_u * w_val) * inv_hd
                if HAS_NOPE:
                    dqn = r * (dy_n * w_val - un * mean_gu)
                dr0 = r * (dy_r0 * w_val - ur0 * mean_gu)
                dr1 = r * (dy_r1 * w_val - ur1 * mean_gu)
            else:
                if HAS_NOPE:
                    dqn = dy_n
                dr0 = dy_r0
                dr1 = dy_r1

            if HAS_NOPE and NEED_DQN:
                tl.store(DQN + pid * nope_dim + offs_n, dqn.to(DQN.dtype.element_ty), mask=mask_n)
            if NEED_DUR:
                du0 = c_val * dr0 + s_val * dr1
                du1 = -s_val * dr0 + c_val * dr1
                dur_off = bt * ur_row_stride + (band * n_heads + h) * (2 * pairs_per_band) + 2 * p_in_b
                dur_dt = DURot.dtype.element_ty
                tl.store(DURot + dur_off + 0, du0.to(dur_dt), mask=mask_p)
                tl.store(DURot + dur_off + 1, du1.to(dur_dt), mask=mask_p)

        if HAS_NORM and NEED_DW:
            tl.store(DWPartial + prog_id, dw_iso)


class TritonFusedQKRopeNormFn(torch.autograd.Function):
    """Fuses band-to-head unpack, Banded-RoPE, `[nope, rot]` concat, and isotropic `RMSNorm` into 1 pass."""

    @staticmethod
    def forward(
        ctx,
        qn: Optional[torch.Tensor],
        u_rot: torch.Tensor,
        cos_band: torch.Tensor,
        sin_band: torch.Tensor,
        rms_weight: Optional[torch.Tensor],
        eps: float,
        n_heads: int,
        nope_dim: int,
        rot_dim: int,
        n_bands: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        bsz, seq_len, _ = u_rot.shape
        head_dim = nope_dim + rot_dim
        n_rows = bsz * seq_len * n_heads
        n_pairs = rot_dim // 2
        pairs_per_band = max(1, n_pairs // n_bands)

        has_nope = qn is not None and nope_dim > 0
        qnc = (qn if qn.stride(-1) == 1 else qn.contiguous()) if has_nope else u_rot
        urc = u_rot if u_rot.stride(-1) == 1 else u_rot.contiguous()
        cb_3d = cos_band.unsqueeze(0) if cos_band.ndim == 2 else cos_band
        sb_3d = sin_band.unsqueeze(0) if sin_band.ndim == 2 else sin_band
        if cb_3d.shape != sb_3d.shape:
            tgt_cs_shape = torch.broadcast_shapes(cb_3d.shape, sb_3d.shape)
            cb_3d = cb_3d.expand(tgt_cs_shape)
            sb_3d = sb_3d.expand(tgt_cs_shape)
        cb = cb_3d if cb_3d.is_contiguous() else cb_3d.contiguous()
        sb = sb_3d if sb_3d.is_contiguous() else sb_3d.contiguous()
        sc_b = 0 if cb.shape[0] == 1 else cb.stride(0)
        sc_t = 0 if cb.shape[1] == 1 else cb.stride(1)
        has_norm = rms_weight is not None
        wc = rms_weight.contiguous() if has_norm else urc

        out_phys = torch.empty((bsz, seq_len, n_heads, head_dim), dtype=out_dtype, device=u_rot.device)
        inv_rms = torch.empty((n_rows,), dtype=torch.float32, device=u_rot.device) if has_norm else cb

        blk_nope = max(16, triton.next_power_of_2(max(1, nope_dim)))
        blk_pairs = max(16, triton.next_power_of_2(max(1, n_pairs)))
        sqn = (qnc.stride(0), qnc.stride(1)) if has_nope else (0, 0)

        if n_rows > 0:
            with _cuda_device_ctx(urc):
                _qk_rope_norm_fwd_kernel[(n_rows,)](
                    qnc,
                    urc,
                    cb,
                    sb,
                    wc,
                    out_phys,
                    inv_rms,
                    sqn[0],
                    sqn[1],
                    urc.stride(0),
                    urc.stride(1),
                    sc_b,
                    sc_t,
                    seq_len,
                    n_heads,
                    nope_dim,
                    n_pairs,
                    pairs_per_band,
                    head_dim,
                    float(eps),
                    HAS_NOPE=has_nope,
                    HAS_NORM=has_norm,
                    BLOCK_NOPE=blk_nope,
                    BLOCK_PAIRS=blk_pairs,
                    num_warps=2 if head_dim <= 128 else 4,
                )

        if has_norm:
            saved_list = [urc, cb, sb, wc, inv_rms]
            if has_nope:
                saved_list.append(qnc)
            ctx.save_for_backward(*saved_list)
        else:
            ctx.save_for_backward(cb, sb)
        ctx.has_nope = has_nope
        ctx.has_norm = has_norm
        ctx.cs_strides = (sc_b, sc_t)
        ctx.meta = (bsz, seq_len, n_heads, nope_dim, rot_dim, n_bands)
        ctx.ur_shape = u_rot.shape
        ctx.ur_dtype = u_rot.dtype
        ctx.qn_dtype = qn.dtype if has_nope else u_rot.dtype
        ctx.w_dtype = rms_weight.dtype if has_norm else torch.float32
        ctx.w_shape = rms_weight.shape if has_norm else torch.Size(())
        return out_phys.transpose(1, 2)

    @staticmethod
    def backward(ctx, grad_out: Optional[torch.Tensor]):
        if grad_out is None:
            return (None,) * 11
        bsz, seq_len, n_heads, nope_dim, rot_dim, n_bands = ctx.meta
        head_dim = nope_dim + rot_dim
        n_rows = bsz * seq_len * n_heads
        n_pairs = rot_dim // 2
        pairs_per_band = max(1, n_pairs // n_bands)

        sc_b, sc_t = ctx.cs_strides
        dy = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        need_dqn = ctx.has_nope and ctx.needs_input_grad[0]
        need_dur = ctx.needs_input_grad[1]
        need_dw = ctx.has_norm and ctx.needs_input_grad[4]
        blk_nope = max(16, triton.next_power_of_2(max(1, nope_dim)))
        blk_pairs = max(16, triton.next_power_of_2(max(1, n_pairs)))

        if not ctx.has_norm:
            cb, sb = ctx.saved_tensors
            if not (need_dqn or need_dur):
                return (None,) * 11
            dqn = torch.empty((bsz, seq_len, n_heads * nope_dim), dtype=ctx.qn_dtype, device=cb.device) if need_dqn else cb
            du_rot = torch.empty(ctx.ur_shape, dtype=ctx.ur_dtype, device=cb.device) if need_dur else cb
            if n_rows > 0:
                with _cuda_device_ctx(dy):
                    _qk_rope_bwd_nono_kernel[(n_rows,)](
                        cb,
                        sb,
                        dy,
                        dqn,
                        du_rot,
                        sc_b,
                        sc_t,
                        dy.stride(0),
                        dy.stride(1),
                        dy.stride(2),
                        seq_len,
                        n_heads,
                        nope_dim,
                        n_pairs,
                        n_bands,
                        pairs_per_band,
                        HAS_NOPE=ctx.has_nope,
                        NEED_DQN=need_dqn,
                        NEED_DUR=need_dur,
                        BLOCK_NOPE=blk_nope,
                        BLOCK_PAIRS=blk_pairs,
                        num_warps=2 if head_dim <= 128 else 4,
                    )
            return (
                dqn if need_dqn else None,
                du_rot if need_dur else None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        saved = ctx.saved_tensors
        urc, cb, sb, wc, inv_rms = saved[0], saved[1], saved[2], saved[3], saved[4]
        qnc = saved[5] if ctx.has_nope else urc

        dqn = torch.empty((bsz, seq_len, n_heads * nope_dim), dtype=ctx.qn_dtype, device=urc.device) if need_dqn else urc
        du_rot = torch.empty_like(urc, memory_format=torch.contiguous_format) if need_dur else urc
        if n_rows == 0:
            dw = torch.zeros(ctx.w_shape, dtype=ctx.w_dtype, device=urc.device) if need_dw else None
            return (
                dqn if need_dqn else None,
                du_rot if need_dur else None,
                None,
                None,
                dw,
                None,
                None,
                None,
                None,
                None,
                None,
            )
        n_progs = min(n_rows, 512) if need_dw else n_rows
        dw_partial = torch.empty((n_progs,), dtype=torch.float32, device=urc.device) if need_dw else cb
        sqn = (qnc.stride(0), qnc.stride(1)) if ctx.has_nope else (0, 0)

        with _cuda_device_ctx(urc):
            _qk_rope_norm_bwd_kernel[(n_progs,)](
                qnc,
                urc,
                cb,
                sb,
                wc,
                dy,
                inv_rms,
                dqn,
                du_rot,
                dw_partial,
                sqn[0],
                sqn[1],
                urc.stride(0),
                urc.stride(1),
                sc_b,
                sc_t,
                dy.stride(0),
                dy.stride(1),
                dy.stride(2),
                n_rows,
                n_progs,
                seq_len,
                n_heads,
                nope_dim,
                n_pairs,
                n_bands,
                pairs_per_band,
                head_dim,
                HAS_NOPE=ctx.has_nope,
                HAS_NORM=ctx.has_norm,
                NEED_DQN=need_dqn,
                NEED_DUR=need_dur,
                NEED_DW=need_dw,
                BLOCK_NOPE=blk_nope,
                BLOCK_PAIRS=blk_pairs,
                num_warps=2 if head_dim <= 128 else 4,
            )
        dw = dw_partial.sum(dim=0).reshape(ctx.w_shape).to(ctx.w_dtype) if need_dw else None
        return (
            dqn if need_dqn else None,
            du_rot if need_dur else None,
            None,
            None,
            dw,
            None,
            None,
            None,
            None,
            None,
            None,
        )
