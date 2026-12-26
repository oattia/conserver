"""Exact Triton GPU kernels for BoundedMixedParityGLU (`Ch08`) and 2-pass PI-Split (`Ch05C`)."""

from __future__ import annotations

import contextlib
import os

import torch

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

SUPPORTS_TENSOR_TAU: bool = True


def _cuda_device_ctx(t: torch.Tensor):
    if (
        not torch.compiler.is_compiling()
        and t.is_cuda
        and t.device.index is not None
        and t.device.index != torch.cuda.current_device()
    ):
        return torch.cuda.device(t.device)
    return contextlib.nullcontext()


if HAS_TRITON:

    @triton.jit
    def _bmp_glu_fwd_kernel(
        g_ptr,
        u_ptr,
        out_ptr,
        n_elements,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gf = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg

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

        out = (fg * fu).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _bmp_glu_bwd_kernel(
        g_ptr,
        u_ptr,
        go_ptr,
        gg_ptr,
        gu_ptr,
        n_elements,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        gf = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(u_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg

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

        gg = (go * fu * dfg).to(gg_ptr.dtype.element_ty)
        gu = (go * fg * dfu).to(gu_ptr.dtype.element_ty)
        tl.store(gg_ptr + offs, gg, mask=mask)
        tl.store(gu_ptr + offs, gu, mask=mask)

    @triton.jit
    def _pisplit_fwd_kernel(
        h_ptr,
        u_ptr,
        out_ptr,
        n_cols,
        mu,
        inv_tau2,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < n_cols
        base = row * n_cols + cols
        hf = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(u_ptr + base, mask=mask, other=0.0).to(tl.float32)

        h_sq = tl.sum(hf * hf, axis=0)
        active = h_sq > eps
        safe_h_sq = tl.where(active, h_sq, 1.0)

        c1 = tl.sum(hf * uf, axis=0) / safe_h_sq
        v1 = tl.where(mask, uf - c1 * hf, 0.0)
        c2 = tl.sum(hf * v1, axis=0) / safe_h_sq
        u_perp = v1 - c2 * hf
        u_par = (c1 + c2) * hf

        u_sq = tl.sum(uf * uf, axis=0)
        mu_eff = (mu / (1.0 + (u_sq / safe_h_sq) * inv_tau2)).to(tl.float32)
        comb = hf + (1.0 - mu_eff) * u_par + u_perp
        res = tl.where(active, comb, hf + uf).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base, res, mask=mask)

    @triton.jit
    def _pisplit_bwd_kernel(
        h_ptr,
        u_ptr,
        go_ptr,
        gh_ptr,
        gu_ptr,
        n_cols,
        mu,
        inv_tau2,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < n_cols
        base = row * n_cols + cols
        hf = tl.load(h_ptr + base, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(u_ptr + base, mask=mask, other=0.0).to(tl.float32)
        gf = tl.load(go_ptr + base, mask=mask, other=0.0).to(tl.float32)

        h_sq = tl.sum(hf * hf, axis=0)
        active = h_sq > eps
        safe_h_sq = tl.where(active, h_sq, 1.0)

        c1 = tl.sum(hf * uf, axis=0) / safe_h_sq
        v1 = tl.where(mask, uf - c1 * hf, 0.0)
        c2 = tl.sum(hf * v1, axis=0) / safe_h_sq
        c = c1 + c2

        u_sq = tl.sum(uf * uf, axis=0)
        inv_tau2_h2 = (inv_tau2 / safe_h_sq).to(tl.float32)
        mu_eff = (mu / (1.0 + u_sq * inv_tau2_h2)).to(tl.float32)
        a = mu_eff * c
        s = tl.sum(hf * gf, axis=0)

        mu_over_h2 = mu_eff / safe_h_sq
        k_r = ((2.0 * c * mu_eff * mu_eff / mu) * inv_tau2_h2).to(tl.float32)
        gu_act = gf - s * (mu_over_h2 * hf - k_r * uf)
        gh_act = (1.0 - a) * gf - s * (
            mu_over_h2 * uf + ((-2.0 * c * mu_over_h2) + k_r * (u_sq / safe_h_sq)) * hf
        )

        gh = tl.where(active, gh_act, gf).to(gh_ptr.dtype.element_ty)
        gu = tl.where(active, gu_act, gf).to(gu_ptr.dtype.element_ty)
        tl.store(gh_ptr + base, gh, mask=mask)
        tl.store(gu_ptr + base, gu, mask=mask)

    @triton.jit
    def _split_bmp_glu_fwd_kernel(
        gu_ptr,
        out_ptr,
        n_el,
        d_ff,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_el
        row = offs // d_ff
        col = offs % d_ff
        base_gu = row * (2 * d_ff) + col
        gf = tl.load(gu_ptr + base_gu, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(gu_ptr + base_gu + d_ff, mask=mask, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg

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

        out = (fg * fu).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _split_bmp_glu_bwd_kernel(
        gu_ptr,
        go_ptr,
        ggu_ptr,
        n_el,
        d_ff,
        tg,
        tu_arg,
        TU_IS_PTR: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_el
        row = offs // d_ff
        col = offs % d_ff
        base_gu = row * (2 * d_ff) + col
        gf = tl.load(gu_ptr + base_gu, mask=mask, other=0.0).to(tl.float32)
        uf = tl.load(gu_ptr + base_gu + d_ff, mask=mask, other=0.0).to(tl.float32)
        go = tl.load(go_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tu = tl.load(tu_arg).to(tl.float32) if TU_IS_PTR else tu_arg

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

        gg = (go * fu * dfg).to(ggu_ptr.dtype.element_ty)
        gu = (go * fg * dfu).to(ggu_ptr.dtype.element_ty)
        tl.store(ggu_ptr + base_gu, gg, mask=mask)
        tl.store(ggu_ptr + base_gu + d_ff, gu, mask=mask)


class TritonBoundedMixedParityGLUFn(torch.autograd.Function):
    """Single-pass Triton forward + backward for `bounded_mixed_parity_glu` (`Ch08`)."""

    SUPPORTS_TENSOR_TAU = True

    @staticmethod
    def forward(
        ctx, g: torch.Tensor, u: torch.Tensor, tau_g: float, tau_u: float | torch.Tensor
    ) -> torch.Tensor:
        gc = g.contiguous()
        uc = u.to(g.dtype).contiguous()
        tg = float(tau_g)
        tu_is_ptr = isinstance(tau_u, torch.Tensor)
        if tu_is_ptr:
            ctx.save_for_backward(gc, uc, tau_u)
            tu_arg: float | torch.Tensor = tau_u
        else:
            ctx.save_for_backward(gc, uc)
            tu_arg = float(tau_u)
            ctx.tau_u = tu_arg
        ctx.tu_is_ptr = tu_is_ptr
        ctx.u_orig_dtype = u.dtype
        ctx.tau_g = tg
        out = torch.empty_like(gc)
        n_el = gc.numel()
        if n_el > 0:
            grid = ((n_el + 1023) // 1024,)
            with _cuda_device_ctx(gc):
                _bmp_glu_fwd_kernel[grid](
                    gc, uc, out, n_el, tg=tg, tu_arg=tu_arg, TU_IS_PTR=tu_is_ptr, BLOCK=1024
                )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.tu_is_ptr:
            gc, uc, tu_arg = ctx.saved_tensors
        else:
            gc, uc = ctx.saved_tensors
            tu_arg = ctx.tau_u
        goc = grad_out.contiguous()
        gg = torch.empty_like(gc)
        gu = torch.empty_like(uc)
        n_el = gc.numel()
        if n_el > 0:
            grid = ((n_el + 1023) // 1024,)
            with _cuda_device_ctx(gc):
                _bmp_glu_bwd_kernel[grid](
                    gc, uc, goc, gg, gu, n_el, tg=ctx.tau_g, tu_arg=tu_arg, TU_IS_PTR=ctx.tu_is_ptr, BLOCK=1024
                )
        else:
            gg.zero_()
            gu.zero_()
        return gg, gu.to(ctx.u_orig_dtype), None, None


class TritonSplitBMPGLUFn(torch.autograd.Function):
    """Zero-copy split `[g; u]` Triton forward + backward for `bounded_mixed_parity_glu` (`Ch08`)."""

    SUPPORTS_TENSOR_TAU = True

    @staticmethod
    def forward(ctx, gu: torch.Tensor, tau_g: float, tau_u: float | torch.Tensor) -> torch.Tensor:
        if gu.shape[-1] % 2 != 0:
            raise ValueError(f"TritonSplitBMPGLUFn expects even trailing dim 2*d_ff, got {gu.shape[-1]}.")
        guc = gu if gu.is_contiguous() else gu.contiguous()
        tg = float(tau_g)
        tu_is_ptr = isinstance(tau_u, torch.Tensor)
        if tu_is_ptr:
            ctx.save_for_backward(guc, tau_u)
            tu_arg: float | torch.Tensor = tau_u
        else:
            ctx.save_for_backward(guc)
            tu_arg = float(tau_u)
            ctx.tau_u = tu_arg
        ctx.tu_is_ptr = tu_is_ptr
        ctx.tau_g = tg
        d_ff = guc.shape[-1] // 2
        out = torch.empty((*guc.shape[:-1], d_ff), device=guc.device, dtype=guc.dtype)
        n_el = out.numel()
        if n_el > 0 and d_ff > 0:
            grid = ((n_el + 1023) // 1024,)
            with _cuda_device_ctx(guc):
                _split_bmp_glu_fwd_kernel[grid](
                    guc, out, n_el, d_ff, tg=tg, tu_arg=tu_arg, TU_IS_PTR=tu_is_ptr, BLOCK=1024
                )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.tu_is_ptr:
            guc, tu_arg = ctx.saved_tensors
        else:
            (guc,) = ctx.saved_tensors
            tu_arg = ctx.tau_u
        goc = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        ggu = torch.empty_like(guc)
        d_ff = guc.shape[-1] // 2
        n_el = goc.numel()
        if n_el > 0 and d_ff > 0:
            grid = ((n_el + 1023) // 1024,)
            with _cuda_device_ctx(guc):
                _split_bmp_glu_bwd_kernel[grid](
                    guc, goc, ggu, n_el, d_ff, tg=ctx.tau_g, tu_arg=tu_arg, TU_IS_PTR=ctx.tu_is_ptr, BLOCK=1024
                )
        else:
            ggu.zero_()
        return ggu, None, None


class TritonCompactPISplitFn(torch.autograd.Function):
    """Single-pass row-wise Triton forward + backward for 2-pass Kahan-Parlett `PI-Split` (`Ch05C`)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, u: torch.Tensor, mu: float, tau: float, eps: float) -> torch.Tensor:
        ctx.mu = float(mu)
        ctx.u_dtype = u.dtype
        if ctx.mu <= 0.0:
            return h + u.to(h.dtype)
        hc = h.contiguous()
        uc = u.contiguous()
        ctx.save_for_backward(hc, uc)
        ctx.tau = float(tau)
        ctx.eps = float(eps)
        out = torch.empty_like(hc)
        n_cols = hc.shape[-1]
        n_rows = hc.numel() // max(1, n_cols)
        if n_rows > 0 and n_cols > 0:
            block_d = triton.next_power_of_2(n_cols)
            n_warps = 4 if block_d <= 1024 else (8 if block_d <= 4096 else 16)
            inv_tau2 = 1.0 / (ctx.tau * ctx.tau)
            with _cuda_device_ctx(hc):
                _pisplit_fwd_kernel[(n_rows,)](
                    hc, uc, out, n_cols, ctx.mu, inv_tau2, ctx.eps, BLOCK_D=block_d, num_warps=n_warps
                )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.mu <= 0.0:
            return grad_out, grad_out.to(ctx.u_dtype), None, None, None
        hc, uc = ctx.saved_tensors
        goc = grad_out.contiguous()
        gh = torch.empty_like(hc)
        gu = torch.empty_like(uc)
        n_cols = hc.shape[-1]
        n_rows = hc.numel() // max(1, n_cols)
        if n_rows > 0 and n_cols > 0:
            block_d = triton.next_power_of_2(n_cols)
            n_warps = 4 if block_d <= 1024 else (8 if block_d <= 4096 else 16)
            inv_tau2 = 1.0 / (ctx.tau * ctx.tau)
            with _cuda_device_ctx(hc):
                _pisplit_bwd_kernel[(n_rows,)](
                    hc, uc, goc, gh, gu, n_cols, ctx.mu, inv_tau2, ctx.eps, BLOCK_D=block_d, num_warps=n_warps
                )
        else:
            gh.zero_()
            gu.zero_()
        return gh, gu, None, None, None
