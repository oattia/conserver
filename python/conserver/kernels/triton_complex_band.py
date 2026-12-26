"""Hardware-agnostic zero-transpose Triton banded-complex GEMM forward and backward (`Ch03B`, `Ch10B`)."""

from __future__ import annotations

from typing import Optional

import torch

from conserver.kernels.triton_ops import HAS_TRITON, _cuda_device_ctx, tl, triton

if HAS_TRITON:

    @triton.jit
    def _cband_fwd_kernel(
        X,
        WR,
        WI,
        Out,
        n_tok,
        n_m_tiles,
        b_in,
        b_out,
        stride_x_tok,
        stride_y_tok,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tile_m = pid % n_m_tiles
        band = pid // n_m_tiles

        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        cn = tl.arange(0, BLOCK_N)
        rmask = rows < n_tok
        kmask = rk < (2 * b_in)
        nmask = cn < (2 * b_out)

        q = rk // 2
        p = cn // 2
        k_par = rk & 1
        n_par = cn & 1
        w_mask = (q[:, None] < b_in) & (p[None, :] < b_out)
        w_off = band * (b_out * b_in) + p[None, :] * b_in + q[:, None]
        wr_qp = tl.load(WR + w_off, mask=w_mask, other=0.0).to(tl.float32)
        wi_qp = tl.load(WI + w_off, mask=w_mask, other=0.0).to(tl.float32)
        same_par = k_par[:, None] == n_par[None, :]
        neg_im = (k_par[:, None] == 1) & (n_par[None, :] == 0)
        wb = tl.where(same_par, wr_qp, tl.where(neg_im, -wi_qp, wi_qp))

        x_ptrs = X + rows[:, None] * stride_x_tok + band * (2 * b_in) + rk[None, :]
        x_tile = tl.load(x_ptrs, mask=rmask[:, None] & kmask[None, :], other=0.0)
        y_tile = tl.dot(x_tile, wb.to(x_tile.dtype), allow_tf32=ALLOW_TF32)

        y_ptrs = Out + rows[:, None] * stride_y_tok + band * (2 * b_out) + cn[None, :]
        tl.store(y_ptrs, y_tile.to(Out.dtype.element_ty), mask=rmask[:, None] & nmask[None, :])

    @triton.jit
    def _cband_bwd_dx_kernel(
        DY,
        WR,
        WI,
        DX,
        n_tok,
        n_m_tiles,
        b_in,
        b_out,
        stride_dy_tok,
        stride_dx_tok,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        tile_m = pid % n_m_tiles
        band = pid // n_m_tiles

        rows = tile_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rk = tl.arange(0, BLOCK_K)
        cn = tl.arange(0, BLOCK_N)
        rmask = rows < n_tok
        kmask = rk < (2 * b_in)
        nmask = cn < (2 * b_out)

        q = rk // 2
        p = cn // 2
        k_par = rk & 1
        n_par = cn & 1
        w_mask = (p[:, None] < b_out) & (q[None, :] < b_in)
        w_off = band * (b_out * b_in) + p[:, None] * b_in + q[None, :]
        wr_pq = tl.load(WR + w_off, mask=w_mask, other=0.0).to(tl.float32)
        wi_pq = tl.load(WI + w_off, mask=w_mask, other=0.0).to(tl.float32)
        same_par = n_par[:, None] == k_par[None, :]
        neg_im = (n_par[:, None] == 0) & (k_par[None, :] == 1)
        wb_t = tl.where(same_par, wr_pq, tl.where(neg_im, -wi_pq, wi_pq))

        dy_ptrs = DY + rows[:, None] * stride_dy_tok + band * (2 * b_out) + cn[None, :]
        dy_tile = tl.load(dy_ptrs, mask=rmask[:, None] & nmask[None, :], other=0.0)
        dx_tile = tl.dot(dy_tile, wb_t.to(dy_tile.dtype), allow_tf32=ALLOW_TF32)

        dx_ptrs = DX + rows[:, None] * stride_dx_tok + band * (2 * b_in) + rk[None, :]
        tl.store(dx_ptrs, dx_tile.to(DX.dtype.element_ty), mask=rmask[:, None] & kmask[None, :])

    @triton.jit
    def _cband_bwd_dw_kernel(
        X,
        DY,
        GWPart,
        n_tok,
        n_b,
        b_in,
        b_out,
        split_k,
        stride_x_tok,
        stride_dy_tok,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        band = pid % n_b
        sk_id = pid // n_b

        rk = tl.arange(0, BLOCK_K)
        cn = tl.arange(0, BLOCK_N)
        kmask = rk < (2 * b_in)
        nmask = cn < (2 * b_out)

        total_m_tiles = tl.cdiv(n_tok, BLOCK_M)
        tiles_per_split = tl.cdiv(total_m_tiles, split_k)
        m_tile_start = sk_id * tiles_per_split
        m_tile_end = tl.minimum(total_m_tiles, m_tile_start + tiles_per_split)

        acc = tl.zeros([BLOCK_K, BLOCK_N], dtype=tl.float32)
        for tm in range(m_tile_start, m_tile_end):
            rows = tm * BLOCK_M + tl.arange(0, BLOCK_M)
            rmask = rows < n_tok
            x_tile = tl.load(
                X + rows[:, None] * stride_x_tok + band * (2 * b_in) + rk[None, :],
                mask=rmask[:, None] & kmask[None, :],
                other=0.0,
            )
            dy_tile = tl.load(
                DY + rows[:, None] * stride_dy_tok + band * (2 * b_out) + cn[None, :],
                mask=rmask[:, None] & nmask[None, :],
                other=0.0,
            )
            acc = tl.dot(tl.trans(x_tile), dy_tile.to(x_tile.dtype), acc=acc, allow_tf32=ALLOW_TF32)

        gw_stride_sk = n_b * (2 * b_in) * (2 * b_out)
        gw_stride_b = (2 * b_in) * (2 * b_out)
        out_ptrs = GWPart + sk_id * gw_stride_sk + band * gw_stride_b + rk[:, None] * (2 * b_out) + cn[None, :]
        tl.store(out_ptrs, acc, mask=kmask[:, None] & nmask[None, :])


def can_run_triton_complex_band(x: torch.Tensor, wr: torch.Tensor) -> bool:
    if not (HAS_TRITON and x.is_cuda and wr.is_cuda and x.numel() > 0 and wr.ndim == 3):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if wr.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    n_b, b_out, b_in = wr.shape
    return (
        n_b >= 2
        and b_in >= 1
        and b_out >= 1
        and (2 * b_in) <= 128
        and (2 * b_out) <= 128
        and x.shape[-1] == 2 * n_b * b_in
    )


class TritonComplexBandLinearFn(torch.autograd.Function):
    """Zero-transpose Triton forward and backward for `ConserverLinear(algebra='complex_band')`."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor, gemm_dt: torch.dtype) -> torch.Tensor:
        ctx.set_materialize_grads(False)
        n_b, b_out, b_in = wr.shape
        lead = x.shape[:-1]
        in_f = 2 * n_b * b_in
        out_f = 2 * n_b * b_out
        n_tok = x.numel() // in_f

        xc = x.to(gemm_dt)
        xc = xc if xc.is_contiguous() else xc.contiguous()
        x_2d = xc.view(n_tok, in_f)
        wrc = wr if wr.is_contiguous() else wr.contiguous()
        wic = wi if wi.is_contiguous() else wi.contiguous()

        y_2d = torch.empty((n_tok, out_f), dtype=gemm_dt, device=x.device)
        if n_tok > 0:
            blk_m = 64
            blk_k = max(16, triton.next_power_of_2(2 * b_in))
            blk_n = max(16, triton.next_power_of_2(2 * b_out))
            allow_tf32 = gemm_dt != torch.float32
            n_m_tiles = triton.cdiv(n_tok, blk_m)

            with _cuda_device_ctx(x_2d):
                _cband_fwd_kernel[(n_m_tiles * n_b,)](
                    x_2d,
                    wrc,
                    wic,
                    y_2d,
                    n_tok,
                    n_m_tiles,
                    b_in,
                    b_out,
                    x_2d.stride(0),
                    y_2d.stride(0),
                    BLOCK_M=blk_m,
                    BLOCK_K=blk_k,
                    BLOCK_N=blk_n,
                    ALLOW_TF32=allow_tf32,
                    num_warps=4,
                )

        ctx.save_for_backward(x_2d, wrc, wic)
        ctx.orig_x_dtype = x.dtype
        ctx.orig_w_dtype = wr.dtype
        ctx.gemm_dt = gemm_dt
        ctx.lead = lead
        return y_2d.view(*lead, out_f).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_out: Optional[torch.Tensor]):
        if grad_out is None:
            return None, None, None, None
        x_2d, wrc, wic = ctx.saved_tensors
        n_b, b_out, b_in = wrc.shape
        n_tok = x_2d.shape[0]
        in_f = 2 * n_b * b_in
        out_f = 2 * n_b * b_out
        gemm_dt = ctx.gemm_dt

        dy_c = grad_out.to(gemm_dt)
        dy_c = dy_c if dy_c.is_contiguous() else dy_c.contiguous()
        dy_2d = dy_c.view(n_tok, out_f)

        blk_m = 64
        blk_k = max(16, triton.next_power_of_2(2 * b_in))
        blk_n = max(16, triton.next_power_of_2(2 * b_out))
        allow_tf32 = gemm_dt != torch.float32
        n_m_tiles = triton.cdiv(n_tok, blk_m)

        dx = None
        if ctx.needs_input_grad[0]:
            dx_2d = torch.empty((n_tok, in_f), dtype=gemm_dt, device=x_2d.device)
            if n_tok > 0:
                with _cuda_device_ctx(x_2d):
                    _cband_bwd_dx_kernel[(n_m_tiles * n_b,)](
                        dy_2d,
                        wrc,
                        wic,
                        dx_2d,
                        n_tok,
                        n_m_tiles,
                        b_in,
                        b_out,
                        dy_2d.stride(0),
                        dx_2d.stride(0),
                        BLOCK_M=blk_m,
                        BLOCK_K=blk_k,
                        BLOCK_N=blk_n,
                        ALLOW_TF32=allow_tf32,
                        num_warps=4,
                    )
            dx = dx_2d.view(*ctx.lead, in_f).to(ctx.orig_x_dtype)

        dwr = dwi = None
        if ctx.needs_input_grad[1] or ctx.needs_input_grad[2]:
            if n_tok == 0:
                if ctx.needs_input_grad[1]:
                    dwr = torch.zeros_like(wrc, dtype=ctx.orig_w_dtype)
                if ctx.needs_input_grad[2]:
                    dwi = torch.zeros_like(wic, dtype=ctx.orig_w_dtype)
            else:
                split_k = max(1, min(16, n_m_tiles))
                gw_part = torch.empty((split_k, n_b, 2 * b_in, 2 * b_out), dtype=torch.float32, device=x_2d.device)
                with _cuda_device_ctx(x_2d):
                    _cband_bwd_dw_kernel[(split_k * n_b,)](
                        x_2d,
                        dy_2d,
                        gw_part,
                        n_tok,
                        n_b,
                        b_in,
                        b_out,
                        split_k,
                        x_2d.stride(0),
                        dy_2d.stride(0),
                        BLOCK_M=blk_m,
                        BLOCK_K=blk_k,
                        BLOCK_N=blk_n,
                        ALLOW_TF32=allow_tf32,
                        num_warps=4,
                    )
                g_sum = gw_part.sum(dim=0).view(n_b, b_in, 2, b_out, 2)
                if ctx.needs_input_grad[1]:
                    dwr = (g_sum[:, :, 0, :, 0] + g_sum[:, :, 1, :, 1]).transpose(1, 2).to(ctx.orig_w_dtype)
                if ctx.needs_input_grad[2]:
                    dwi = (g_sum[:, :, 0, :, 1] - g_sum[:, :, 1, :, 0]).transpose(1, 2).to(ctx.orig_w_dtype)

        return dx, dwr, dwi, None
