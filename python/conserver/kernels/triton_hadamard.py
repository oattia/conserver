"""Hardware-agnostic single-pass Triton Kronecker Walsh-Hadamard and fused BMPGLU-Hadamard kernels (`Ch08`, `Ch18`)."""

from __future__ import annotations

from typing import Tuple

import torch

from conserver.kernels.triton_ops import HAS_TRITON, _cuda_device_ctx, tl, triton

if HAS_TRITON:

    @triton.jit
    def _eval_bmp_fwd(gf, uf, tg, tu):
        mg = tl.maximum(tl.abs(gf), tg)
        gs = gf / mg
        tsg = tg / mg
        inv_rg2 = 1.0 / (tsg * tsg + gs * gs)
        inv_rg = tl.sqrt(inv_rg2)
        fg = (0.5 * tg) * gs * (inv_rg + gs * inv_rg2)

        mu = tl.maximum(tl.abs(uf), tu)
        us = uf / mu
        tsu = tu / mu
        inv_ru = tl.rsqrt(tsu * tsu + us * us)
        fu = tu * us * inv_ru
        return fg * fu

    @triton.jit
    def _eval_bmp_bwd(gf, uf, go, tg, tu):
        mg = tl.maximum(tl.abs(gf), tg)
        gs = gf / mg
        tsg = tg / mg
        tsg2 = tsg * tsg
        inv_rg2 = 1.0 / (tsg2 + gs * gs)
        inv_rg = tl.sqrt(inv_rg2)
        fg = (0.5 * tg) * gs * (inv_rg + gs * inv_rg2)
        dfg = 0.5 * tsg * (tsg2 * inv_rg * inv_rg2 + 2.0 * gs * tsg2 * inv_rg2 * inv_rg2)

        mu = tl.maximum(tl.abs(uf), tu)
        us = uf / mu
        tsu = tu / mu
        tsu2 = tsu * tsu
        inv_ru2 = 1.0 / (tsu2 + us * us)
        inv_ru = tl.sqrt(inv_ru2)
        fu = tu * us * inv_ru
        dfu = tsu * (tsu2 * inv_ru * inv_ru2)
        return go * fu * dfg, go * fg * dfu

    @triton.jit
    def _had1d_kernel(
        X,
        HB,
        Y,
        n_blocks,
        B: tl.constexpr,
        M_ROWS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * M_ROWS + tl.arange(0, M_ROWS)
        cols = tl.arange(0, B)
        rmask = rows < n_blocks
        x_val = tl.load(X + rows[:, None] * B + cols[None, :], mask=rmask[:, None], other=0.0)
        hb_r = tl.arange(0, B)
        hb = tl.load(HB + hb_r[:, None] * B + cols[None, :]).to(x_val.dtype)
        y_val = tl.dot(x_val, hb, allow_tf32=ALLOW_TF32)
        tl.store(Y + rows[:, None] * B + cols[None, :], y_val.to(Y.dtype.element_ty), mask=rmask[:, None])

    @triton.jit
    def _had2d_kernel(
        X,
        H1,
        H2,
        Y,
        n_blocks,
        B1: tl.constexpr,
        B2: tl.constexpr,
        M_GRP: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b_start = pid * M_GRP
        offs_m = tl.arange(0, M_GRP * B1)
        blk_idx = b_start + (offs_m // B1)
        r_in_blk = offs_m % B1
        offs_b2 = tl.arange(0, B2)
        mask_x = blk_idx[:, None] < n_blocks

        off_flat = blk_idx[:, None] * (B1 * B2) + r_in_blk[:, None] * B2 + offs_b2[None, :]
        x_val = tl.load(X + off_flat, mask=mask_x, other=0.0)

        r2 = tl.arange(0, B2)
        h2 = tl.load(H2 + r2[:, None] * B2 + offs_b2[None, :]).to(x_val.dtype)
        t1 = tl.dot(x_val, h2, allow_tf32=ALLOW_TF32)

        t1_3d = tl.reshape(t1, [M_GRP, B1, B2])
        t1_2d = tl.reshape(tl.trans(t1_3d, (1, 0, 2)), [B1, M_GRP * B2]).to(x_val.dtype)

        r1 = tl.arange(0, B1)
        c1 = tl.arange(0, B1)
        h1 = tl.load(H1 + r1[:, None] * B1 + c1[None, :]).to(x_val.dtype)
        t2_2d = tl.dot(h1, t1_2d, allow_tf32=ALLOW_TF32)

        t2_3d = tl.reshape(t2_2d, [B1, M_GRP, B2])
        y_val = tl.reshape(tl.trans(t2_3d, (1, 0, 2)), [M_GRP * B1, B2])
        tl.store(Y + off_flat, y_val.to(Y.dtype.element_ty), mask=mask_x)

    @triton.jit
    def _bmp_glu_had1d_fwd_kernel(
        GU,
        HB,
        Out,
        n_blocks,
        d_ff,
        blocks_per_row,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        B: tl.constexpr,
        M_ROWS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        blk_ids = pid * M_ROWS + tl.arange(0, M_ROWS)
        cols = tl.arange(0, B)
        rmask = blk_ids < n_blocks
        row_id = blk_ids // blocks_per_row
        col_blk = blk_ids % blocks_per_row
        g_off = row_id[:, None] * (2 * d_ff) + col_blk[:, None] * B + cols[None, :]
        u_off = g_off + d_ff

        gf = tl.load(GU + g_off, mask=rmask[:, None], other=0.0).to(tl.float32)
        uf = tl.load(GU + u_off, mask=rmask[:, None], other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg
        act = _eval_bmp_fwd(gf, uf, tg, tu).to(GU.dtype.element_ty)

        hb_r = tl.arange(0, B)
        hb = tl.load(HB + hb_r[:, None] * B + cols[None, :]).to(GU.dtype.element_ty)
        y_val = tl.dot(act, hb, allow_tf32=ALLOW_TF32)
        tl.store(Out + blk_ids[:, None] * B + cols[None, :], y_val.to(Out.dtype.element_ty), mask=rmask[:, None])

    @triton.jit
    def _bmp_glu_had1d_bwd_kernel(
        GU,
        GradOut,
        HB,
        GradGU,
        n_blocks,
        d_ff,
        blocks_per_row,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        B: tl.constexpr,
        M_ROWS: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        blk_ids = pid * M_ROWS + tl.arange(0, M_ROWS)
        cols = tl.arange(0, B)
        rmask = blk_ids < n_blocks

        dy_rot = tl.load(GradOut + blk_ids[:, None] * B + cols[None, :], mask=rmask[:, None], other=0.0)
        hb_r = tl.arange(0, B)
        hb = tl.load(HB + hb_r[:, None] * B + cols[None, :]).to(dy_rot.dtype)
        d_act = tl.dot(dy_rot, hb, allow_tf32=ALLOW_TF32)

        row_id = blk_ids // blocks_per_row
        col_blk = blk_ids % blocks_per_row
        g_off = row_id[:, None] * (2 * d_ff) + col_blk[:, None] * B + cols[None, :]
        u_off = g_off + d_ff
        gf = tl.load(GU + g_off, mask=rmask[:, None], other=0.0).to(tl.float32)
        uf = tl.load(GU + u_off, mask=rmask[:, None], other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg
        gg, gu = _eval_bmp_bwd(gf, uf, d_act, tg, tu)
        out_dt = GradGU.dtype.element_ty
        tl.store(GradGU + g_off, gg.to(out_dt), mask=rmask[:, None])
        tl.store(GradGU + u_off, gu.to(out_dt), mask=rmask[:, None])

    @triton.jit
    def _bmp_glu_had2d_fwd_kernel(
        GU,
        H1,
        H2,
        Out,
        n_blocks,
        d_ff,
        blocks_per_row,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        B1: tl.constexpr,
        B2: tl.constexpr,
        M_GRP: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b_start = pid * M_GRP
        offs_m = tl.arange(0, M_GRP * B1)
        blk_idx = b_start + (offs_m // B1)
        r_in_blk = offs_m % B1
        offs_b2 = tl.arange(0, B2)
        mask_x = blk_idx[:, None] < n_blocks

        row_id = blk_idx // blocks_per_row
        col_blk = blk_idx % blocks_per_row
        g_off = (
            row_id[:, None] * (2 * d_ff)
            + col_blk[:, None] * (B1 * B2)
            + r_in_blk[:, None] * B2
            + offs_b2[None, :]
        )
        u_off = g_off + d_ff

        gf = tl.load(GU + g_off, mask=mask_x, other=0.0).to(tl.float32)
        uf = tl.load(GU + u_off, mask=mask_x, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg
        act = _eval_bmp_fwd(gf, uf, tg, tu).to(GU.dtype.element_ty)

        r2 = tl.arange(0, B2)
        h2 = tl.load(H2 + r2[:, None] * B2 + offs_b2[None, :]).to(GU.dtype.element_ty)
        t1 = tl.dot(act, h2, allow_tf32=ALLOW_TF32)

        t1_3d = tl.reshape(t1, [M_GRP, B1, B2])
        t1_2d = tl.reshape(tl.trans(t1_3d, (1, 0, 2)), [B1, M_GRP * B2]).to(GU.dtype.element_ty)

        r1 = tl.arange(0, B1)
        c1 = tl.arange(0, B1)
        h1 = tl.load(H1 + r1[:, None] * B1 + c1[None, :]).to(GU.dtype.element_ty)
        t2_2d = tl.dot(h1, t1_2d, allow_tf32=ALLOW_TF32)

        t2_3d = tl.reshape(t2_2d, [B1, M_GRP, B2])
        y_val = tl.reshape(tl.trans(t2_3d, (1, 0, 2)), [M_GRP * B1, B2])
        out_off = blk_idx[:, None] * (B1 * B2) + r_in_blk[:, None] * B2 + offs_b2[None, :]
        tl.store(Out + out_off, y_val.to(Out.dtype.element_ty), mask=mask_x)

    @triton.jit
    def _bmp_glu_had2d_bwd_kernel(
        GU,
        GradOut,
        H1,
        H2,
        GradGU,
        n_blocks,
        d_ff,
        blocks_per_row,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        B1: tl.constexpr,
        B2: tl.constexpr,
        M_GRP: tl.constexpr,
        ALLOW_TF32: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        b_start = pid * M_GRP
        offs_m = tl.arange(0, M_GRP * B1)
        blk_idx = b_start + (offs_m // B1)
        r_in_blk = offs_m % B1
        offs_b2 = tl.arange(0, B2)
        mask_x = blk_idx[:, None] < n_blocks

        out_off = blk_idx[:, None] * (B1 * B2) + r_in_blk[:, None] * B2 + offs_b2[None, :]
        dy_rot = tl.load(GradOut + out_off, mask=mask_x, other=0.0)

        r2 = tl.arange(0, B2)
        h2 = tl.load(H2 + r2[:, None] * B2 + offs_b2[None, :]).to(dy_rot.dtype)
        t1 = tl.dot(dy_rot, h2, allow_tf32=ALLOW_TF32)

        t1_3d = tl.reshape(t1, [M_GRP, B1, B2])
        t1_2d = tl.reshape(tl.trans(t1_3d, (1, 0, 2)), [B1, M_GRP * B2]).to(dy_rot.dtype)

        r1 = tl.arange(0, B1)
        c1 = tl.arange(0, B1)
        h1 = tl.load(H1 + r1[:, None] * B1 + c1[None, :]).to(dy_rot.dtype)
        t2_2d = tl.dot(h1, t1_2d, allow_tf32=ALLOW_TF32)

        t2_3d = tl.reshape(t2_2d, [B1, M_GRP, B2])
        d_act = tl.reshape(tl.trans(t2_3d, (1, 0, 2)), [M_GRP * B1, B2])

        row_id = blk_idx // blocks_per_row
        col_blk = blk_idx % blocks_per_row
        g_off = (
            row_id[:, None] * (2 * d_ff)
            + col_blk[:, None] * (B1 * B2)
            + r_in_blk[:, None] * B2
            + offs_b2[None, :]
        )
        u_off = g_off + d_ff
        gf = tl.load(GU + g_off, mask=mask_x, other=0.0).to(tl.float32)
        uf = tl.load(GU + u_off, mask=mask_x, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg
        gg, gu = _eval_bmp_bwd(gf, uf, d_act, tg, tu)
        out_dt = GradGU.dtype.element_ty
        tl.store(GradGU + g_off, gg.to(out_dt), mask=mask_x)
        tl.store(GradGU + u_off, gu.to(out_dt), mask=mask_x)


def can_run_triton_hadamard(x: torch.Tensor, eff_block: int, tiles: Tuple[torch.Tensor, ...]) -> bool:
    if not (HAS_TRITON and x.is_cuda and x.numel() > 0):
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if eff_block < 16 or eff_block > 4096 or (x.shape[-1] % eff_block != 0):
        return False
    if x.dtype == torch.float32 and eff_block >= 4096:
        return False
    if len(tiles) == 1:
        t0 = tiles[0]
        return t0.ndim == 2 and t0.shape == (eff_block, eff_block) and eff_block in (16, 32, 64, 128)
    if len(tiles) == 2:
        t0, t1 = tiles[0], tiles[1]
        b1, b2 = t0.shape[0], t1.shape[0]
        return (
            t0.ndim == 2
            and t1.ndim == 2
            and t0.shape == (b1, b1)
            and t1.shape == (b2, b2)
            and b1 in (16, 32, 64)
            and b2 in (16, 32, 64)
            and (b1 * b2 == eff_block)
        )
    return False


def _launch_hadamard_inplace(x_contig: torch.Tensor, eff_block: int, tiles: Tuple[torch.Tensor, ...]) -> torch.Tensor:
    out = torch.empty_like(x_contig)
    n_blocks = x_contig.numel() // eff_block
    if n_blocks == 0:
        return out
    allow_tf32 = x_contig.dtype != torch.float32
    if len(tiles) == 1:
        b = int(tiles[0].shape[0])
        m_rows = 32 if (x_contig.dtype == torch.float32 and b >= 128) else 64
        with _cuda_device_ctx(x_contig):
            _had1d_kernel[((n_blocks + m_rows - 1) // m_rows,)](
                x_contig, tiles[0].contiguous(), out, n_blocks, B=b, M_ROWS=m_rows, ALLOW_TF32=allow_tf32, num_warps=4
            )
        return out
    h1, h2 = tiles[0].contiguous(), tiles[1].contiguous()
    b1, b2 = int(h1.shape[0]), int(h2.shape[0])
    m_grp = 4 if eff_block <= 1024 else (2 if eff_block <= 2048 else 1)
    with _cuda_device_ctx(x_contig):
        _had2d_kernel[((n_blocks + m_grp - 1) // m_grp,)](
            x_contig, h1, h2, out, n_blocks, B1=b1, B2=b2, M_GRP=m_grp, ALLOW_TF32=allow_tf32, num_warps=4
        )
    return out


class TritonBlockHadamardFn(torch.autograd.Function):
    """Symmetric single-pass Triton Kronecker Walsh-Hadamard (`H_B^T = H_B`)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, eff_block: int, *tiles: torch.Tensor) -> torch.Tensor:
        xc = x if x.is_contiguous() else x.contiguous()
        ctx.eff_block = int(eff_block)
        ctx.save_for_backward(*tiles)
        return _launch_hadamard_inplace(xc, ctx.eff_block, tiles)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        tiles = ctx.saved_tensors
        goc = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gx = _launch_hadamard_inplace(goc, ctx.eff_block, tiles)
        return (gx, None, *((None,) * len(tiles)))


class TritonBMPGLUHadamardFn(torch.autograd.Function):
    """Single-pass fused `BoundedMixedParityGLU` + Kronecker Walsh-Hadamard forward and backward."""

    SUPPORTS_TENSOR_TAU = True

    @staticmethod
    def forward(
        ctx,
        gu_proj: torch.Tensor,
        tau_g: float,
        tau_u: float | torch.Tensor,
        eff_block: int,
        *tiles: torch.Tensor,
    ) -> torch.Tensor:
        guc = gu_proj if gu_proj.is_contiguous() else gu_proj.contiguous()
        if guc.shape[-1] % 2 != 0:
            raise ValueError(f"TritonBMPGLUHadamardFn expects even trailing dim 2*d_ff, got {guc.shape[-1]}.")
        d_ff = guc.shape[-1] // 2
        if d_ff % eff_block != 0:
            raise ValueError(f"TritonBMPGLUHadamardFn requires d_ff ({d_ff}) divisible by eff_block ({eff_block}).")
        lead = guc.shape[:-1]
        out = torch.empty((*lead, d_ff), dtype=guc.dtype, device=guc.device)
        n_blocks = out.numel() // eff_block
        blocks_per_row = d_ff // eff_block
        allow_tf32 = guc.dtype != torch.float32
        tg = float(tau_g)
        tu_is_ptr = isinstance(tau_u, torch.Tensor)
        if tu_is_ptr:
            tu_arg: float | torch.Tensor = tau_u
            ctx.save_for_backward(guc, tau_u, *tiles)
        else:
            tu_arg = float(tau_u)
            ctx.tau_u = tu_arg
            ctx.save_for_backward(guc, *tiles)

        if n_blocks > 0:
            if len(tiles) == 1:
                b = int(tiles[0].shape[0])
                m_rows = 32 if (guc.dtype == torch.float32 and b >= 128) else 64
                with _cuda_device_ctx(guc):
                    _bmp_glu_had1d_fwd_kernel[((n_blocks + m_rows - 1) // m_rows,)](
                        guc,
                        tiles[0].contiguous(),
                        out,
                        n_blocks,
                        d_ff,
                        blocks_per_row,
                        tg=tg,
                        tu_arg=tu_arg,
                        TU_IS_PTR=tu_is_ptr,
                        B=b,
                        M_ROWS=m_rows,
                        ALLOW_TF32=allow_tf32,
                        num_warps=4,
                    )
            else:
                h1, h2 = tiles[0].contiguous(), tiles[1].contiguous()
                b1, b2 = int(h1.shape[0]), int(h2.shape[0])
                m_grp = 4 if eff_block <= 1024 else (2 if eff_block <= 2048 else 1)
                with _cuda_device_ctx(guc):
                    _bmp_glu_had2d_fwd_kernel[((n_blocks + m_grp - 1) // m_grp,)](
                        guc,
                        h1,
                        h2,
                        out,
                        n_blocks,
                        d_ff,
                        blocks_per_row,
                        tg=tg,
                        tu_arg=tu_arg,
                        TU_IS_PTR=tu_is_ptr,
                        B1=b1,
                        B2=b2,
                        M_GRP=m_grp,
                        ALLOW_TF32=allow_tf32,
                        num_warps=4,
                    )

        ctx.tu_is_ptr = tu_is_ptr
        ctx.tau_g = tg
        ctx.eff_block = int(eff_block)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        guc = saved[0]
        if ctx.tu_is_ptr:
            tu_arg: float | torch.Tensor = saved[1]
            tiles = saved[2:]
        else:
            tu_arg = ctx.tau_u
            tiles = saved[1:]
        goc = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        grad_gu = torch.empty_like(guc)
        d_ff = guc.shape[-1] // 2
        n_blocks = goc.numel() // ctx.eff_block
        blocks_per_row = d_ff // ctx.eff_block
        allow_tf32 = guc.dtype != torch.float32

        if n_blocks == 0:
            grad_gu.zero_()
        elif len(tiles) == 1:
            b = int(tiles[0].shape[0])
            m_rows = 32 if (guc.dtype == torch.float32 and b >= 128) else 64
            with _cuda_device_ctx(guc):
                _bmp_glu_had1d_bwd_kernel[((n_blocks + m_rows - 1) // m_rows,)](
                    guc,
                    goc,
                    tiles[0].contiguous(),
                    grad_gu,
                    n_blocks,
                    d_ff,
                    blocks_per_row,
                    tg=ctx.tau_g,
                    tu_arg=tu_arg,
                    TU_IS_PTR=ctx.tu_is_ptr,
                    B=b,
                    M_ROWS=m_rows,
                    ALLOW_TF32=allow_tf32,
                    num_warps=4,
                )
        else:
            h1, h2 = tiles[0].contiguous(), tiles[1].contiguous()
            b1, b2 = int(h1.shape[0]), int(h2.shape[0])
            m_grp = 4 if ctx.eff_block <= 1024 else (2 if ctx.eff_block <= 2048 else 1)
            with _cuda_device_ctx(guc):
                _bmp_glu_had2d_bwd_kernel[((n_blocks + m_grp - 1) // m_grp,)](
                    guc,
                    goc,
                    h1,
                    h2,
                    grad_gu,
                    n_blocks,
                    d_ff,
                    blocks_per_row,
                    tg=ctx.tau_g,
                    tu_arg=tu_arg,
                    TU_IS_PTR=ctx.tu_is_ptr,
                    B1=b1,
                    B2=b2,
                    M_GRP=m_grp,
                    ALLOW_TF32=allow_tf32,
                    num_warps=4,
                )
        return (grad_gu, None, None, None, *((None,) * len(tiles)))
