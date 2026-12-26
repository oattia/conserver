"""Division-algebra linear ports, normalizations, parity gates, and adaptive compute gates.

Monograph & Lean 4 Alignment:
- `Conserver/Part1Foundations/Ch03A_GaugeAbsorptionAndBlockSymmetries.lean` (`RMSNorm`)
- `Conserver/Part1Foundations/Ch03B_MetricMeasureBundleAndHurwitzPorts.lean`
  (`ConserverLinear`, `hurwitz_radial_gate`)
- `Conserver/Part3BlockInternals/Ch08_ParityGatesAndIncoherence.lean`
  (`bounded_parity_glu`, `algebraic_spherical_gate`, `algebraic_even_gate`,
   `stereographic_even_gate`, `fast_block_walsh_hadamard`)
- `Conserver/Part3BlockInternals/Ch09_EpistemicCalibrationAndRobustness.lean`
  (`EpistemicNorm`, `quotient_nuisance_project`, `purify_off_manifold_flow`)
- `Conserver/Part3BlockInternals/Ch10B_ComplexMLAAndKVGauge.lean` (`complex_band` `FP32` unitary retraction)
- `Conserver/Part5Continuum/Ch13B_MemoryQuadtreeAndComputeTransistor.lean`
  (`decompose_par_orth_2pass`, `endogenous_compute_gate`)
"""

from __future__ import annotations

import math
import weakref
from typing import Callable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.orthogonal_retraction import (
    MaintainedComplexStiefelFn,
    MaintainedQuatStiefelFn,
    MaintainedRealStiefelFn,
    complex_polar_retract_3d,
    dyadic_polar_retract_2d,
    is_fp64_dtype,
    proj_null_2pass,
    promote_at_least_fp32,
    quaternion_polar_retract,
    quaternion_to_real_block4,
    scalar_accum_dtype,
    scalar_mean_sq,
    scalar_norm_sq,
)
from conserver.kernels.triton_complex_band import TritonComplexBandLinearFn, can_run_triton_complex_band
from conserver.kernels.triton_hadamard import TritonBlockHadamardFn, can_run_triton_hadamard
from conserver.kernels.triton_norm_rope import TritonRMSNormFn, can_run_triton_rmsnorm
from conserver.kernels.triton_ops import HAS_TRITON, TritonBoundedMixedParityGLUFn


def _rms_style_norm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    isotropic: bool,
    out_dtype: Optional[torch.dtype],
) -> torch.Tensor:
    tgt_dt = x.dtype if out_dtype is None else out_dtype
    if can_run_triton_rmsnorm(x, weight) and tgt_dt in (torch.bfloat16, torch.float16, torch.float32):
        return TritonRMSNormFn.apply(x, weight, eps, isotropic, tgt_dt)
    inv_rms = torch.rsqrt(scalar_mean_sq(x, dim=-1, keepdim=True) + eps).to(x.dtype)
    out = x * inv_rms
    if weight is not None:
        out = out * weight.to(x.dtype)
    return out if out.dtype == tgt_dt else out.to(tgt_dt)


class RMSNorm(nn.Module):
    """Root-mean-square normalization on `S^{d-1}(sqrt(d))` (`Ch03A`, `FloatNumerics.lean`).

    Args:
        dim: Feature dimension `d`.
        eps: Denominator floor `eps > 0` (`1e-5` matches `ExportVectors.lean`).
        elementwise_affine: Include learnable gain parameter.
        isotropic: When `True`, uses a single scalar radial gain commuting identically with all
            `R in O(d)` (`Ch03A`). When `False`, uses standard per-channel gain `gamma in R^d`.
    """

    def __init__(
        self,
        dim: int,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
        isotropic: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        self.isotropic = bool(isotropic)
        if self.elementwise_affine:
            gain_shape = (1,) if self.isotropic else (self.dim,)
            self.weight = nn.Parameter(torch.ones(gain_shape))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return _rms_style_norm(x, self.weight, self.eps, self.isotropic, out_dtype)

    @torch.no_grad()
    def widen_2x(self) -> "RMSNorm":
        """Isometric width doubling `d -> 2d` preserving `[y / sqrt(2), y / sqrt(2)]` (or `[y, y]` when `elementwise_affine=False`)."""
        # Under h_wide = [h / sqrt(2), h / sqrt(2)], mean(h_wide^2) = 0.5 * mean(h^2).
        # Scaling eps -> 0.5 * eps (and weight -> weight / sqrt(2) when affine) yields exact step-0 parity.
        widened = RMSNorm(
            dim=2 * self.dim,
            eps=0.5 * self.eps,
            elementwise_affine=self.elementwise_affine,
            isotropic=self.isotropic,
        ).to(
            device=self.weight.device if self.weight is not None else "cpu",
            dtype=self.weight.dtype if self.weight is not None else torch.float32,
        )
        if self.weight is not None:
            ws = self.weight * (1.0 / math.sqrt(2.0))
            widened.weight.copy_(ws if self.isotropic else torch.cat((ws, ws), dim=0))
        return widened


class EpistemicNorm(nn.Module):
    """Epistemic output normalization `gamma * x / sqrt(mean(x^2) + s0^2)` (`Ch09`, `FloatNumerics.lean`).

    Quenches zero-evidence null states `||x|| -> 0` smoothly toward zero logits (uniform predictive
    entropy) instead of amplifying noise by `1 / sqrt(1e-5)`.
    """

    def __init__(self, dim: int, s0: float = 0.25, isotropic: bool = False) -> None:
        super().__init__()
        self.dim = int(dim)
        self.s0 = float(s0)
        self.isotropic = bool(isotropic)
        gain_shape = (1,) if self.isotropic else (self.dim,)
        self.weight = nn.Parameter(torch.ones(gain_shape))

    def forward(self, x: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        return _rms_style_norm(x, self.weight, self.s0 * self.s0, self.isotropic, out_dtype)

    def confidence(self, x: torch.Tensor) -> torch.Tensor:
        """Dimensionless epistemic confidence `mean(x^2) / (mean(x^2) + s0^2) in [0, 1)` (`Ch09`)."""
        msq = scalar_mean_sq(x, dim=-1)
        s0_sq = self.s0 * self.s0
        return (msq / (msq + s0_sq)).to(x.dtype)

    @torch.no_grad()
    def widen_2x(self) -> "EpistemicNorm":
        s = 1.0 / math.sqrt(2.0)
        widened = EpistemicNorm(
            dim=2 * self.dim, s0=self.s0 * s, isotropic=self.isotropic
        ).to(device=self.weight.device, dtype=self.weight.dtype)
        ws = self.weight * s
        widened.weight.copy_(ws if self.isotropic else torch.cat((ws, ws), dim=0))
        return widened


def algebraic_spherical_gate(u: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Overflow-safe odd algebraic gate `tau * u / sqrt(tau^2 + u^2) in (-tau, tau)` (`Ch08`).

    Kahan max-scaling keeps all intermediates inside `[-1, 1]` and `[1, 2]`, executing natively
    in `u.dtype` (`BF16`, `FP16`, `FP32`, `FP64`) without overflow or precision upcasting.
    """
    if float(tau) == 0.0:
        return u * 0.0
    tiny = torch.finfo(u.dtype).tiny
    m = u.abs().clamp_min(max(abs(float(tau)), tiny))
    us = u / m
    ts = float(tau) / m
    return (float(tau) * us) * torch.rsqrt(ts * ts + us * us)


def algebraic_even_gate(g: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Overflow-safe nonnegative rational even gate `tau * g^2 / (tau^2 + g^2) in [0, tau)` (`Ch08`)."""
    if float(tau) == 0.0:
        return g * 0.0
    tiny = torch.finfo(g.dtype).tiny
    m = g.abs().clamp_min(max(abs(float(tau)), tiny))
    gs = g / m
    ts = float(tau) / m
    return (float(tau) * gs * gs) / (ts * ts + gs * gs)


def stereographic_even_gate(g: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Overflow-safe signed stereographic even gate `(g^2 - tau^2) / (g^2 + tau^2) in [-1, 1]` (`Ch08`)."""
    tiny = torch.finfo(g.dtype).tiny
    active = (g.abs() > 0.0) | (float(tau) > 0.0)
    m = g.abs().clamp_min(max(float(tau), tiny))
    gs = g / m
    ts = float(tau) / m
    gs2 = gs * gs
    ts2 = ts * ts
    out = (gs2 - ts2) / (gs2 + ts2)
    return torch.where(active, out, -torch.ones_like(out))


class _FusedBoundedMixedParityGLUFn(torch.autograd.Function):
    """Memory-compact exact analytical `bounded_mixed_parity_glu` executing natively in `g.dtype` (`Ch08`)."""

    @staticmethod
    def forward(ctx, g: torch.Tensor, u: torch.Tensor, tau_g: float, tau_u: float) -> torch.Tensor:
        ctx.save_for_backward(g, u)
        ctx.tau_g = float(tau_g)
        ctx.tau_u = float(tau_u)
        tg = float(tau_g)
        tu = float(tau_u)
        tiny = torch.finfo(g.dtype).tiny

        mg = g.abs().clamp_min(max(tg, tiny))
        gs = g / mg
        tsg = tg / mg
        inv_rg2 = 1.0 / (tsg * tsg + gs * gs)
        inv_rg = torch.sqrt(inv_rg2)
        fg = (0.5 * tg) * gs * (inv_rg + gs * inv_rg2)

        mu = u.to(g.dtype).abs().clamp_min(max(tu, tiny))
        us = u.to(g.dtype) / mu
        tsu = tu / mu
        inv_ru = torch.rsqrt(tsu * tsu + us * us)
        fu = tu * us * inv_ru
        return fg * fu

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g, u = ctx.saved_tensors
        tg = ctx.tau_g
        tu = ctx.tau_u
        acc_dt = scalar_accum_dtype(g.dtype)
        gf = g.to(acc_dt)
        uf = u.to(acc_dt)
        go = grad_out.to(acc_dt)
        tiny = torch.finfo(acc_dt).tiny

        mg = gf.abs().clamp_min(max(tg, tiny))
        gs = gf / mg
        tsg = tg / mg
        tsg2 = tsg * tsg
        inv_rg2 = 1.0 / (tsg2 + gs * gs)
        inv_rg = torch.sqrt(inv_rg2)
        fg = (0.5 * tg) * gs * (inv_rg + gs * inv_rg2)
        tsg2_over_rg3 = tsg2 * inv_rg * inv_rg2
        dfg = 0.5 * tsg * (tsg2_over_rg3 + 2.0 * gs * tsg2 * inv_rg2 * inv_rg2)

        mu = uf.abs().clamp_min(max(tu, tiny))
        us = uf / mu
        tsu = tu / mu
        tsu2 = tsu * tsu
        inv_ru2 = 1.0 / (tsu2 + us * us)
        inv_ru = torch.sqrt(inv_ru2)
        fu = tu * us * inv_ru
        dfu = tsu * (tsu2 * inv_ru * inv_ru2)

        gg = (go * fu * dfg).to(g.dtype)
        gu = (go * fg * dfu).to(u.dtype)
        return gg, gu, None, None


def bounded_mixed_parity_glu(
    g: torch.Tensor,
    u: torch.Tensor,
    tau_g: float = 4.0,
    tau_u: float = 4.0,
) -> torch.Tensor:
    """Canonical `Conserver` mixed-parity rational gated unit (`boundedMixedParityGLUF`)."""
    if tau_g > 0.0 and tau_u > 0.0:
        if (
            HAS_TRITON
            and g.is_cuda
            and u.is_cuda
            and g.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and g.shape == u.shape
        ):
            return TritonBoundedMixedParityGLUFn.apply(g, u, float(tau_g), float(tau_u))
        return _FusedBoundedMixedParityGLUFn.apply(g, u, float(tau_g), float(tau_u))
    odd_g = algebraic_spherical_gate(g, tau=tau_g)
    even_g = algebraic_even_gate(g, tau=tau_g)
    odd_u = algebraic_spherical_gate(u.to(g.dtype), tau=tau_u)
    return 0.5 * (odd_g + even_g) * odd_u


def bounded_parity_glu(
    g: torch.Tensor,
    u: torch.Tensor,
    mode: str = "algebraic_mixed",
    tau_g: float = 4.0,
    tau_u: float = 4.0,
) -> torch.Tensor:
    """Family of parity-controlled gated nonlinearities analyzed in `Ch08`."""
    if mode == "algebraic_mixed":
        return bounded_mixed_parity_glu(g, u, tau_g=tau_g, tau_u=tau_u)
    ut = u.to(g.dtype)
    tiny = torch.finfo(g.dtype).tiny
    if mode in ("bcswiglu", "cswiglu"):
        mg = g.abs().clamp_min(max(float(tau_g), tiny))
        gs = g / mg
        ts = float(tau_g) / mg
        rel_silu = float(tau_g) * gs * torch.sigmoid(g) * torch.rsqrt(ts * ts + gs * gs)
        return rel_silu * (algebraic_spherical_gate(ut, tau=tau_u) if mode == "bcswiglu" else ut)
    if mode == "swiglu":
        return F.silu(g) * ut
    if mode == "algebraic":
        return algebraic_even_gate(g, tau=tau_g) * algebraic_spherical_gate(ut, tau=tau_u)
    if mode == "signed_xor":
        return stereographic_even_gate(g, tau=tau_g) * algebraic_spherical_gate(ut, tau=tau_u)
    raise ValueError(f"Unsupported parity gate mode: {mode!r}")


def hurwitz_radial_gate(
    z: torch.Tensor,
    block_dim: int = 2,
    tau: float = 4.0,
) -> torch.Tensor:
    """`SO(block_dim)`-equivariant Hurwitz radial gate `phi(||z_b||) * (z_b / ||z_b||)` (`Ch03B`)."""
    if z.shape[-1] % block_dim != 0:
        raise ValueError(f"Last dim {z.shape[-1]} must be divisible by block_dim={block_dim}.")
    if float(tau) == 0.0:
        return z * 0.0
    tiny = torch.finfo(z.dtype).tiny
    zb = z.reshape(*z.shape[:-1], z.shape[-1] // block_dim, block_dim)
    m = zb.abs().amax(dim=-1, keepdim=True).clamp_min(max(abs(float(tau)), tiny))
    zs = zb / m
    ts = float(tau) / m
    out = float(tau) * zs * torch.rsqrt(ts * ts + zs.pow(2).sum(dim=-1, keepdim=True))
    return out.flatten(-2)


def _build_hadamard_tile(block_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Constructs normalized symmetric Sylvester Walsh-Hadamard tile `H_B` in closed bitwise form."""
    acc_dt = scalar_accum_dtype(dtype)
    idx = torch.arange(block_size, device=device, dtype=torch.int64)
    bits = idx.unsqueeze(1) & idx.unsqueeze(0)
    pop = torch.zeros_like(bits)
    n_bits = int(round(math.log2(float(block_size))))
    for k in range(n_bits):
        pop = pop + ((bits >> k) & 1)
    signs = 1.0 - 2.0 * (pop & 1).to(acc_dt)
    return (signs * (1.0 / math.sqrt(float(block_size)))).to(dtype)


def apply_hadamard_with_tiles(
    x: torch.Tensor,
    eff_block: int,
    tiles: Tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Applies pre-built 1-stage (`<= 128`) or 2-stage Kronecker (`> 128`) Hadamard tiles."""
    if can_run_triton_hadamard(x, eff_block, tiles):
        return TritonBlockHadamardFn.apply(x, eff_block, *tiles)
    dim = x.shape[-1]
    lead = x.shape[:-1]
    if len(tiles) == 1:
        hb = tiles[0]
        return (x.reshape(*lead, dim // eff_block, eff_block) @ hb).reshape(*lead, dim)
    ha, hb = tiles[0], tiles[1]
    ba, bb = ha.shape[0], hb.shape[0]
    z = x.reshape(*lead, dim // eff_block, ba, bb) @ hb
    return (ha @ z).reshape(*lead, dim)


def make_hadamard_tiles(
    eff_block: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, ...]:
    """Builds 1 tile for `eff_block <= 128` or 2 Kronecker tiles `(H_{2^a}, H_{2^b})` for `eff_block > 128`."""
    if eff_block <= 128:
        return (_build_hadamard_tile(eff_block, device, dtype),)
    log_b = int(round(math.log2(float(eff_block))))
    a_bits = log_b // 2
    b_bits = log_b - a_bits
    ba = 1 << a_bits
    bb = 1 << b_bits
    ha = _build_hadamard_tile(ba, device, dtype)
    hb = ha if ba == bb else _build_hadamard_tile(bb, device, dtype)
    return (ha, hb)


def fast_block_walsh_hadamard(x: torch.Tensor, block_size: Optional[int] = 32) -> torch.Tensor:
    """Exact Kronecker Tensor-Core block Walsh-Hadamard transform `H_{2^{a+b}} = H_{2^a} x H_{2^b}` (`Ch08`, `Ch18`)."""
    dim = x.shape[-1]
    if dim <= 1:
        return x
    max_pow2 = dim & (-dim)
    if block_size is None:
        eff_block = max_pow2
    else:
        if block_size <= 1 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"block_size must be a power of 2 >= 2, got {block_size}.")
        eff_block = int(block_size) if (dim % int(block_size) == 0) else min(int(block_size), max_pow2)

    if eff_block <= 1:
        return x

    if eff_block <= 4096:
        tiles = make_hadamard_tiles(eff_block, x.device, x.dtype)
        return apply_hadamard_with_tiles(x, eff_block, tiles)

    n_stages = int(round(math.log2(float(eff_block))))
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    h = x.reshape(*x.shape[:-1], dim // eff_block, eff_block)
    span = 1
    stage_idx = 0
    while span < eff_block:
        h = h.reshape(*h.shape[:-1], eff_block // (2 * span), 2, span)
        even = h[..., 0, :]
        odd = h[..., 1, :]
        if (stage_idx % 2) == 1:
            e_s = even * 0.5
            o_s = odd * 0.5
            h = torch.cat((e_s + o_s, e_s - o_s), dim=-1)
        elif stage_idx == n_stages - 1:
            e_s = even * inv_sqrt2
            o_s = odd * inv_sqrt2
            h = torch.cat((e_s + o_s, e_s - o_s), dim=-1)
        else:
            h = torch.cat((even + odd, even - odd), dim=-1)
        h = h.reshape(*x.shape[:-1], dim // eff_block, eff_block)
        span *= 2
        stage_idx += 1
    return h.flatten(-2)


def decompose_par_orth_2pass(
    h: torch.Tensor,
    u: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two-pass Kahan-Parlett decomposition `u = u_par + u_perp` relative to `h` (`Ch05C`, `Ch13B`).

    Orthogonal subtraction `u - (<h, u> / ||h||^2) h` requires `>= FP32` inner products to avoid
    catastrophic cancellation in `7`-bit `BF16`.
    """
    with torch.amp.autocast(device_type=h.device.type, enabled=False):
        hf = promote_at_least_fp32(h)
        uf = u.to(hf.dtype)
        h_sq = hf.pow(2).sum(dim=-1, keepdim=True)
        active = h_sq > (0.0 if is_fp64_dtype(hf.dtype) else eps)
        safe_h_sq = torch.where(active, h_sq, torch.ones_like(h_sq))

        c1 = (hf * uf).sum(dim=-1, keepdim=True) / safe_h_sq
        v1 = uf - c1 * hf
        c2 = (hf * v1).sum(dim=-1, keepdim=True) / safe_h_sq
        u_perp = torch.where(active, v1 - c2 * hf, uf)
        c_tot = torch.where(active, c1 + c2, torch.zeros_like(c1))
        u_par = c_tot * hf
    return u_par, u_perp, c_tot, h_sq


def endogenous_compute_gate(
    signal_delta: torch.Tensor,
    compute_lambda: float | torch.Tensor,
    unfamiliarity: Optional[torch.Tensor] = None,
    carrier_ref: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Rational adaptive compute gate `g* = delta_sq / (delta_sq + lam_eff)` (`Ch13B`)."""
    acc_dt = scalar_accum_dtype(signal_delta.dtype)
    if carrier_ref is not None:
        ref_sq = scalar_norm_sq(carrier_ref, dim=-1, keepdim=True).to(acc_dt).clamp_min(eps)
        delta_sq = scalar_norm_sq(signal_delta, dim=-1, keepdim=True) / ref_sq
    elif signal_delta.ndim >= 2 and signal_delta.shape[-1] > 1:
        delta_sq = scalar_mean_sq(signal_delta, dim=-1, keepdim=True)
    else:
        delta_sq = signal_delta.to(acc_dt).clamp_min(0.0)

    if isinstance(compute_lambda, (int, float)) and float(compute_lambda) <= 0.0:
        return torch.ones_like(delta_sq).to(signal_delta.dtype)
    lam_t = torch.as_tensor(compute_lambda, dtype=acc_dt, device=signal_delta.device)

    if unfamiliarity is not None:
        p_unf = unfamiliarity.to(acc_dt)
        while p_unf.ndim < delta_sq.ndim:
            p_unf = p_unf.unsqueeze(-1)
        lam_eff = lam_t * (1.0 - p_unf.clamp(0.0, 1.0 - 1e-6))
    else:
        lam_eff = lam_t

    active_lam = lam_t > 0.0
    gate = torch.where(
        active_lam,
        delta_sq / (delta_sq + lam_eff.clamp_min(eps)).clamp_min(eps),
        torch.ones_like(delta_sq),
    )
    return gate.to(signal_delta.dtype)


def quotient_nuisance_project(x: torch.Tensor, nuisance_basis: torch.Tensor) -> torch.Tensor:
    """Annihilates a known nuisance subspace `V_nuis` (`V_nuis^T V_nuis = I_k`) in two passes (`Ch09`)."""
    return proj_null_2pass(x, nuisance_basis, right=True)


def purify_off_manifold_flow(
    x: torch.Tensor,
    contractive_step_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    steps: int = 2,
    tangent_basis: Optional[torch.Tensor] = None,
    damping: float = 0.5,
    target_rms: float = 1.0,
) -> torch.Tensor:
    """`K`-step test-time off-manifold normal-bundle contractive purification (`Ch09`).

    Preserves tangent coordinates along `tangent_basis` (`T_x M`) while contracting normal-bundle
    excursions (`N_x M = (T_x M)^perp`) via two-pass Kahan-Parlett nullspace projection.
    """
    alpha = float(max(0.0, min(1.0, damping)))
    state = x
    for _ in range(int(steps)):
        if contractive_step_fn is not None:
            cand = contractive_step_fn(state)
            if tangent_basis is not None:
                delta_norm = proj_null_2pass(cand - state, tangent_basis, right=True)
                state = state + alpha * delta_norm
            else:
                state = state + alpha * (cand - state)
        elif tangent_basis is not None:
            normal_comp = proj_null_2pass(state, tangent_basis, right=True)
            state = state - alpha * normal_comp
        else:
            scale = (float(target_rms) * torch.rsqrt(scalar_mean_sq(state, dim=-1, keepdim=True) + 1e-8)).to(state.dtype)
            on_sphere = state * scale
            state = state + alpha * (on_sphere - state)
    return state


def _complex_to_real_2x2(wr: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
    """Expand `(..., out_pairs, in_pairs)` complex pairs to `(..., 2 * out_pairs, 2 * in_pairs)` real blocks."""
    r0 = torch.stack((wr, -wi), dim=-1)
    r1 = torch.stack((wi, wr), dim=-1)
    return torch.stack((r0, r1), dim=-2).movedim(-3, -2).reshape(
        *wr.shape[:-2], 2 * wr.shape[-2], 2 * wr.shape[-1]
    )


def _widen_port_tensor(
    w: torch.Tensor,
    widen_in: bool,
    widen_out: bool,
    noise_scale: float,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    """Isometric `1/sqrt(2)` 2D/3D port-tensor widening with optional antisymmetric noise."""
    s = 1.0 / math.sqrt(2.0)
    if widen_in and widen_out:
        row = torch.cat((w * 0.5, w * 0.5), dim=1)
        w_new = torch.cat((row, row), dim=0)
        if noise_scale > 0.0:
            d_top = torch.randn(w.shape, generator=generator, device=w.device, dtype=w.dtype) * noise_scale
            d_bot = torch.randn(w.shape, generator=generator, device=w.device, dtype=w.dtype) * noise_scale
            w_new = w_new + torch.cat(
                (torch.cat((d_top, -d_top), dim=1), torch.cat((d_bot, -d_bot), dim=1)), dim=0
            )
        return w_new
    if widen_in:
        ws = w * s
        if noise_scale > 0.0:
            delta = torch.randn(w.shape, generator=generator, device=w.device, dtype=w.dtype) * noise_scale
            return torch.cat((ws + delta, ws - delta), dim=1)
        return torch.cat((ws, ws), dim=1)
    if widen_out:
        ws = w * s
        return torch.cat((ws, ws), dim=0)
    return w.clone()


class ConserverLinear(nn.Module):
    """Gauge-covariant division-algebra linear port (`Ch03B`, `Ch10B`, `Ch13A`, `Ch14A`).

    Supports four Hurwitz division-algebra parameterizations:
    - `"real"`: Real Stiefel matrix `W in R^{out x in}` retracted via `dyadic_polar_retract_2d`.
    - `"complex_band"`: Block-diagonal `SO(2)` rotary sub-bands whose unitary blocks retract
      strictly in `FP32` (`Ch10B`, preserving `FP32` `SO(2)` rotary commutativity to `~1e-7`
      while dispatching half-precision inputs to Tensor-Core GEMMs).
    - `"complex_3gemm"`: Full dense complex unitary port using Gauss-Karatsuba `3-GEMM` execution.
    - `"quaternion"`: `Sp(q)` quaternionic port (`in_features % 4 == 0, out_features % 4 == 0`).

    Caches the retracted Stiefel weight during `eval()` mode and invalidates automatically on
    `train()` or `load_state_dict()`.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        algebra: str = "real",
        stiefel: Optional[bool] = None,
        polar_steps: int = 2,
        polar_cache_steps: int = 1,
        n_bands: Optional[int] = None,
        hadamard_in: bool = False,
        hadamard_block_size: int = 32,
        init_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.algebra = str(algebra)
        self._stiefel = bool(stiefel)
        self._stiefel_port = stiefel is not False
        self.polar_steps = int(polar_steps)
        self.polar_cache_steps = max(1, int(polar_cache_steps))
        self.hadamard_in = bool(hadamard_in)
        self.hadamard_block_size = int(hadamard_block_size)
        self._eval_weight_cache: Optional[Tuple[torch.Tensor, ...]] = None
        self._eval_cache_ver: Optional[Tuple[int, ...]] = None
        self._train_polar_cache: Optional[
            Tuple[Tuple[torch.Tensor, ...], Tuple[torch.Tensor, ...], torch.device, torch.dtype]
        ] = None
        self._polar_cache_uses: int = 0
        self._polar_graph_alive: bool = False
        self._maintained_on_stiefel: bool = False
        self._had_tile_cache: Optional[
            Tuple[int, torch.device, torch.dtype, Tuple[torch.Tensor, ...]]
        ] = None

        self.gain = nn.Parameter(torch.full((1,), float(init_scale), dtype=torch.float32))

        if self.algebra == "real":
            self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
            nn.init.orthogonal_(self.weight)
            self.weight._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
            self.n_bands = 1
        elif self.algebra == "complex_band":
            if self.in_features % 2 != 0 or self.out_features % 2 != 0:
                raise ValueError(
                    f"complex_band requires even dims, got ({self.in_features}, {self.out_features})."
                )
            in_pairs = self.in_features // 2
            out_pairs = self.out_features // 2
            max_gcd = math.gcd(in_pairs, out_pairs)
            if n_bands is None:
                self.n_bands = max_gcd
            else:
                if n_bands < 1 or in_pairs % n_bands != 0 or out_pairs % n_bands != 0:
                    raise ValueError(
                        f"n_bands={n_bands} must divide both in_pairs={in_pairs} and out_pairs={out_pairs}."
                    )
                self.n_bands = int(n_bands)
            b_in = in_pairs // self.n_bands
            b_out = out_pairs // self.n_bands
            sc = 1.0 / math.sqrt(2.0 * float(b_in))
            wr_init, wi_init = complex_polar_retract_3d(
                torch.randn(self.n_bands, b_out, b_in) * sc,
                torch.randn(self.n_bands, b_out, b_in) * sc,
                steps=6,
            )
            self.w_real = nn.Parameter(wr_init.contiguous())
            self.w_imag = nn.Parameter(wi_init.contiguous())
            self.w_real._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
        elif self.algebra == "complex_3gemm":
            if self.in_features % 2 != 0 or self.out_features % 2 != 0:
                raise ValueError(
                    f"complex_3gemm requires even dims, got ({self.in_features}, {self.out_features})."
                )
            in_pairs = self.in_features // 2
            out_pairs = self.out_features // 2
            sc = 1.0 / math.sqrt(2.0 * float(in_pairs))
            wr_init, wi_init = complex_polar_retract_3d(
                torch.randn(out_pairs, in_pairs) * sc,
                torch.randn(out_pairs, in_pairs) * sc,
                steps=6,
            )
            self.w_real = nn.Parameter(wr_init.contiguous())
            self.w_imag = nn.Parameter(wi_init.contiguous())
            self.w_real._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
            self.n_bands = 1
        elif self.algebra == "quaternion":
            if self.in_features % 4 != 0 or self.out_features % 4 != 0:
                raise ValueError(
                    f"quaternion requires dims divisible by 4, got ({self.in_features}, {self.out_features})."
                )
            in_q = self.in_features // 4
            out_q = self.out_features // 4
            sc = 1.0 / math.sqrt(4.0 * float(in_q))
            q_init = quaternion_polar_retract(torch.randn(out_q, in_q, 4) * sc, steps=6)
            self.q_weight = nn.Parameter(q_init.contiguous())
            self.q_weight._is_quaternion = True  # type: ignore[attr-defined]
            self.q_weight._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
            self.n_bands = 1
        else:
            raise ValueError(f"Unsupported ConserverLinear algebra: {self.algebra!r}")
        self._stiefel_verified_version: Tuple[int, ...] = self._stiefel_weight_versions()

    @property
    def stiefel(self) -> bool:
        return self._stiefel

    @stiefel.setter
    def stiefel(self, val: bool) -> None:
        bval = bool(val)
        self._stiefel = bval
        self._stiefel_port = bval
        if not bval:
            self._maintained_on_stiefel = False
        self.invalidate_cache()

    def _stiefel_weight_versions(self) -> Tuple[int, ...]:
        if self.algebra == "real":
            return (self.weight._version,)
        if self.algebra in ("complex_band", "complex_3gemm"):
            return (self.w_real._version, self.w_imag._version)
        return (self.q_weight._version,)

    def mark_stiefel_verified(self) -> None:
        self._stiefel_verified_version = self._stiefel_weight_versions()

    def _is_stiefel_verified(self) -> bool:
        if not self._maintained_on_stiefel:
            return False
        if torch.compiler.is_compiling():
            return True
        return bool(self._stiefel_weight_versions() == self._stiefel_verified_version)

    def _fetch_hadamard_tiles(
        self, dim: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[int, Tuple[torch.Tensor, ...]]]:
        bs = self.hadamard_block_size
        if dim <= 1 or bs <= 1 or (bs & (bs - 1)) != 0:
            return None
        eff_block = bs if (dim % bs == 0) else min(bs, dim & (-dim))
        if eff_block <= 1 or eff_block > 4096:
            return None
        c = self._had_tile_cache
        if c is None or c[0] != eff_block or c[1] != device or c[2] != dtype:
            tiles = make_hadamard_tiles(eff_block, device, dtype)
            self._had_tile_cache = (eff_block, device, dtype, tiles)
        else:
            tiles = c[3]
        return eff_block, tiles

    def get_cached_hadamard_tiles(
        self, dim: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[int, Tuple[torch.Tensor, ...]]]:
        return self._fetch_hadamard_tiles(dim, device, dtype) if self.hadamard_in else None

    def apply_cached_hadamard(self, x: torch.Tensor) -> torch.Tensor:
        dim = x.shape[-1]
        cached = self._fetch_hadamard_tiles(dim, x.device, x.dtype)
        if cached is not None:
            return apply_hadamard_with_tiles(x, cached[0], cached[1])
        if dim <= 1:
            return x
        bs = self.hadamard_block_size
        if bs <= 1 or (bs & (bs - 1)) != 0:
            return fast_block_walsh_hadamard(x, block_size=bs)
        eff_block = bs if (dim % bs == 0) else min(bs, dim & (-dim))
        return x if eff_block <= 1 else fast_block_walsh_hadamard(x, block_size=eff_block)

    def _mark_polar_graph_consumed(self, grad: torch.Tensor) -> torch.Tensor:
        self._polar_graph_alive = False
        if self._train_polar_cache is not None:
            _, det_u, c_dev, c_dt, c_ver = self._train_polar_cache
            self._train_polar_cache = (det_u, det_u, c_dev, c_dt, c_ver)
        return grad

    def _param_versions(self) -> Tuple[int, ...]:
        st_flag = int(self._stiefel)
        if self.algebra == "real":
            return (self.weight._version, self.gain._version, st_flag)
        if self.algebra in ("complex_band", "complex_3gemm"):
            return (self.w_real._version, self.w_imag._version, self.gain._version, st_flag)
        return (self.q_weight._version, self.gain._version, st_flag)

    def invalidate_cache(self) -> None:
        self._eval_weight_cache = None
        self._eval_cache_ver = None
        self._eval_wbmm_cache = None
        self._train_polar_cache = None
        self._polar_cache_uses = 0
        self._polar_graph_alive = False

    def train(self, mode: bool = True) -> "ConserverLinear":
        self.invalidate_cache()
        return super().train(mode)

    def _apply(self, fn):
        was_verified = self._stiefel_weight_versions() == self._stiefel_verified_version
        out = super()._apply(fn)
        if self.algebra == "real" and hasattr(self, "weight"):
            self.weight._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
        elif self.algebra in ("complex_band", "complex_3gemm") and hasattr(self, "w_real"):
            self.w_real._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
        elif self.algebra == "quaternion" and hasattr(self, "q_weight"):
            self.q_weight._is_quaternion = True  # type: ignore[attr-defined]
            self.q_weight._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
        if was_verified:
            self._stiefel_verified_version = self._stiefel_weight_versions()
        return out

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        self.invalidate_cache()
        self._maintained_on_stiefel = False
        self._stiefel_verified_version = (-1,)
        wr_key = prefix + "w_real"
        wi_key = prefix + "w_imag"
        if self.algebra == "complex_band" and wr_key in state_dict and state_dict[wr_key].ndim == 2:
            sd_wr = state_dict[wr_key]
            sd_wi = state_dict[wi_key]
            if self.n_bands == 1 and sd_wr.shape == self.w_real.shape[1:]:
                state_dict[wr_key] = sd_wr.unsqueeze(0)
                state_dict[wi_key] = sd_wi.unsqueeze(0)
            else:
                self.algebra = "complex_3gemm"
                self.n_bands = 1
                self.w_real = nn.Parameter(torch.empty_like(sd_wr, device=self.w_real.device, dtype=self.w_real.dtype))
                self.w_imag = nn.Parameter(torch.empty_like(sd_wi, device=self.w_imag.device, dtype=self.w_imag.dtype))
                self.w_real._stiefel_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _raw_stiefel_params(self, cdtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        if self.algebra == "real":
            return (self.weight.to(cdtype),)
        if self.algebra in ("complex_band", "complex_3gemm"):
            return (self.w_real.to(cdtype), self.w_imag.to(cdtype))
        return (self.q_weight.to(cdtype),)

    def _scale_unitary(self, u_tup: Tuple[torch.Tensor, ...], g: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        if self.algebra == "quaternion":
            return (quaternion_to_real_block4(u_tup[0]) * g,)
        return tuple(u * g for u in u_tup)

    def _compute_effective_tensors(self, cdtype: torch.dtype) -> Tuple[torch.Tensor, ...]:
        can_use_eval_cache = (not self.training) and (not torch.is_grad_enabled())
        cur_ver = self._param_versions() if can_use_eval_cache else ()
        if can_use_eval_cache and self._eval_weight_cache is not None:
            cached = self._eval_weight_cache
            if (
                self._eval_cache_ver == cur_ver
                and cached[0].device == self.gain.device
                and cached[0].dtype == cdtype
            ):
                return cached

        g = self.gain.to(cdtype)
        use_amortized = self.training and self.stiefel and self.polar_cache_steps > 1
        if use_amortized and self._train_polar_cache is not None and self._polar_cache_uses < self.polar_cache_steps:
            live_u, det_u, c_dev, c_dt, c_ver = self._train_polar_cache
            if c_dev == self.gain.device and c_dt == cdtype and c_ver == self._stiefel_weight_versions():
                self._polar_cache_uses += 1
                if self._polar_graph_alive and torch.is_grad_enabled():
                    return self._scale_unitary(live_u, g)
                ste_u = tuple(d + (r - r.detach()) for d, r in zip(det_u, self._raw_stiefel_params(cdtype)))
                return self._scale_unitary(ste_u, g)

        verified_stiefel = self.stiefel and self._is_stiefel_verified()
        if self.algebra == "real":
            if verified_stiefel:
                w = MaintainedRealStiefelFn.apply(self.weight, cdtype)
            else:
                w = self.weight.to(cdtype)
                if self.stiefel:
                    w = dyadic_polar_retract_2d(w, steps=self.polar_steps, allow_svd_fallback=False)
            u_tup: Tuple[torch.Tensor, ...] = (w,)
        elif self.algebra in ("complex_band", "complex_3gemm"):
            if verified_stiefel:
                wr, wi = MaintainedComplexStiefelFn.apply(self.w_real, self.w_imag, cdtype)
            else:
                wr = self.w_real.to(cdtype)
                wi = self.w_imag.to(cdtype)
                if self.stiefel:
                    wr, wi = complex_polar_retract_3d(wr, wi, steps=self.polar_steps)
            u_tup = (wr, wi)
        else:
            if verified_stiefel:
                qw = MaintainedQuatStiefelFn.apply(self.q_weight, cdtype)
            else:
                qw = self.q_weight.to(cdtype)
                if self.stiefel:
                    qw = quaternion_polar_retract(qw, steps=self.polar_steps)
            u_tup = (qw,)
        res = self._scale_unitary(u_tup, g)

        if use_amortized:
            alive = bool(torch.is_grad_enabled() and u_tup[0].requires_grad)
            if alive:
                u_tup[0].register_hook(self._mark_polar_graph_consumed)
            self._polar_graph_alive = alive
            self._train_polar_cache = (
                u_tup,
                tuple(t.detach() for t in u_tup),
                self.gain.device,
                cdtype,
                self._stiefel_weight_versions(),
            )
            self._polar_cache_uses = 1

        if can_use_eval_cache:
            self._eval_weight_cache = tuple(t.detach() for t in res)
            self._eval_cache_ver = cur_ver
        return res

    def effective_weight(self, include_hadamard: bool = False) -> torch.Tensor:
        """Returns the dense `(out_features, in_features)` equivalent matrix for diagnostics/bridges."""
        p_ref = (
            self.weight
            if self.algebra == "real"
            else (self.q_weight if self.algebra == "quaternion" else self.w_real)
        )
        cdtype = scalar_accum_dtype(p_ref.dtype)
        tensors = self._compute_effective_tensors(cdtype)
        if self.algebra in ("real", "quaternion"):
            dense = tensors[0]
        elif self.algebra == "complex_3gemm":
            dense = _complex_to_real_2x2(tensors[0], tensors[1])
        else:
            wr, wi = tensors
            n_b, b_out, b_in = wr.shape
            blks = _complex_to_real_2x2(wr, wi)
            dense = torch.zeros(self.out_features, self.in_features, dtype=cdtype, device=wr.device)
            for b in range(n_b):
                dense[2 * b * b_out : 2 * (b + 1) * b_out, 2 * b * b_in : 2 * (b + 1) * b_in] = blks[b]
        if include_hadamard and self.hadamard_in:
            dense = fast_block_walsh_hadamard(dense, block_size=self.hadamard_block_size)
        return dense

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xin = self.apply_cached_hadamard(x) if self.hadamard_in else x
        if self.algebra == "complex_band":
            if xin.numel() == 0:
                z_touch = 0.0 * (self.w_real.sum() + self.w_imag.sum() + self.gain.sum()).to(xin.dtype)
                return xin.new_zeros(*xin.shape[:-1], self.out_features) + z_touch
            eff_dt = scalar_accum_dtype(xin.dtype)
            gemm_dt = xin.dtype if xin.dtype in (torch.bfloat16, torch.float16) else eff_dt
            with torch.amp.autocast(device_type=xin.device.type, enabled=False):
                can_cache_wbmm = (not self.training) and (not torch.is_grad_enabled())
                wb_cached = getattr(self, "_eval_wbmm_cache", None)
                cur_ver = self._param_versions() if can_cache_wbmm else ()
                exp_ndim = 2 if self.n_bands == 1 else 3
                cache_hit = (
                    can_cache_wbmm
                    and wb_cached is not None
                    and wb_cached[0] == cur_ver
                    and wb_cached[1] == gemm_dt
                    and wb_cached[2] == self.gain.device
                    and wb_cached[3].ndim == exp_ndim
                )
                if self.n_bands == 1:
                    if cache_hit:
                        w_dense = wb_cached[3]
                    else:
                        wr, wi = self._compute_effective_tensors(eff_dt)
                        w_dense = _complex_to_real_2x2(wr[0].to(gemm_dt), wi[0].to(gemm_dt))
                        if can_cache_wbmm:
                            self._eval_wbmm_cache = (
                                cur_ver, gemm_dt, self.gain.device, w_dense.detach(), 1, wr.shape[1], wr.shape[2]
                            )
                    return F.linear(xin.to(gemm_dt), w_dense).to(xin.dtype)
                if cache_hit:
                    w_bmm, n_b, b_out, b_in = wb_cached[3], wb_cached[4], wb_cached[5], wb_cached[6]
                else:
                    wr, wi = self._compute_effective_tensors(eff_dt)
                    if can_run_triton_complex_band(xin, wr):
                        return TritonComplexBandLinearFn.apply(xin, wr, wi, gemm_dt)
                    n_b, b_out, b_in = wr.shape
                    w_bmm = _complex_to_real_2x2(
                        wr.to(gemm_dt).transpose(1, 2), -wi.to(gemm_dt).transpose(1, 2)
                    )
                    if can_cache_wbmm:
                        self._eval_wbmm_cache = (
                            cur_ver, gemm_dt, self.gain.device, w_bmm.detach(), n_b, b_out, b_in
                        )
                lead = xin.shape[:-1]
                n_tok = xin.numel() // (2 * n_b * b_in)
                xc = xin.to(gemm_dt)
                xc = xc if xc.is_contiguous() else xc.contiguous()
                x_bmm = xc.view(n_tok, n_b, 2 * b_in).transpose(0, 1)
                out_c = torch.bmm(x_bmm, w_bmm).transpose(0, 1).reshape(*lead, 2 * n_b * b_out)
            return out_c.to(xin.dtype)

        if self.algebra == "complex_3gemm":
            eff_dt = scalar_accum_dtype(xin.dtype)
            gemm_dt = (
                xin.dtype
                if (xin.is_cuda and xin.dtype in (torch.bfloat16, torch.float16))
                else eff_dt
            )
            with torch.amp.autocast(device_type=xin.device.type, enabled=False):
                wr, wi = self._compute_effective_tensors(eff_dt)
                wr_g = wr.to(gemm_dt)
                wi_g = wi.to(gemm_dt)
                lead = xin.shape[:-1]
                xb = xin.to(gemm_dt).reshape(*lead, self.in_features // 2, 2)
                xr, xi = xb[..., 0], xb[..., 1]
                p1 = F.linear(xr, wr_g)
                p2 = F.linear(xi, wi_g)
                p3 = F.linear(xr + xi, wr_g + wi_g)
                yr = p1 - p2
                yi = p3 - p1 - p2
                out_c = torch.stack((yr, yi), dim=-1).flatten(-2)
            return out_c.to(xin.dtype)

        (w_eff,) = self._compute_effective_tensors(xin.dtype)
        return F.linear(xin, w_eff.to(xin.dtype))

    @torch.no_grad()
    def widen_2x(
        self,
        widen_in: bool = True,
        widen_out: bool = True,
        noise_scale: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> "ConserverLinear":
        """Isometric `1/sqrt(2)` port widening with optional `+-Delta_anti` symmetry breaking (`Ch15`)."""
        new_in = self.in_features * (2 if widen_in else 1)
        new_out = self.out_features * (2 if widen_out else 1)
        if self.hadamard_in and self.hadamard_block_size >= 2:
            eff_old_hb = (
                self.hadamard_block_size
                if (self.in_features % self.hadamard_block_size == 0)
                else min(self.hadamard_block_size, self.in_features & (-self.in_features))
            )
            new_hb = eff_old_hb * (2 if (widen_in and self.algebra == "real") else 1)
        else:
            new_hb = self.hadamard_block_size
        # Convert widened complex_band into complex_3gemm so [x / sqrt(2), x / sqrt(2)] aligns
        # identically along in_pairs for any (widen_in, widen_out) while preserving SO(2) commutativity.
        target_alg = "complex_3gemm" if self.algebra == "complex_band" else self.algebra
        widened = ConserverLinear(
            in_features=new_in,
            out_features=new_out,
            algebra=target_alg,
            stiefel=False,
            polar_steps=self.polar_steps,
            hadamard_in=self.hadamard_in,
            hadamard_block_size=new_hb,
            init_scale=1.0,
        ).to(device=self.gain.device, dtype=self.gain.dtype)

        cdtype = scalar_accum_dtype(self.gain.dtype)
        tensors = self._compute_effective_tensors(cdtype)

        if self.algebra == "real":
            w = tensors[0]
            if self.hadamard_in and self.hadamard_block_size >= 2:
                w = fast_block_walsh_hadamard(w, block_size=self.hadamard_block_size)
            w_new = _widen_port_tensor(w, widen_in, widen_out, noise_scale, generator)
            if self.hadamard_in and new_hb >= 2:
                w_new = fast_block_walsh_hadamard(w_new, block_size=new_hb)
            widened.weight.copy_(w_new)
        elif self.algebra in ("complex_band", "complex_3gemm"):
            if self.algebra == "complex_band":
                wr_b, wi_b = tensors
                n_b, b_out, b_in = wr_b.shape
                wr = torch.zeros(n_b * b_out, n_b * b_in, dtype=cdtype, device=wr_b.device)
                wi = torch.zeros(n_b * b_out, n_b * b_in, dtype=cdtype, device=wi_b.device)
                for b_idx in range(n_b):
                    r_s, r_e = b_idx * b_out, (b_idx + 1) * b_out
                    c_s, c_e = b_idx * b_in, (b_idx + 1) * b_in
                    wr[r_s:r_e, c_s:c_e] = wr_b[b_idx]
                    wi[r_s:r_e, c_s:c_e] = wi_b[b_idx]
            else:
                wr, wi = tensors
            widened.w_real.copy_(_widen_port_tensor(wr, widen_in, widen_out, noise_scale, generator))
            widened.w_imag.copy_(_widen_port_tensor(wi, widen_in, widen_out, noise_scale, generator))
        else:
            qw = self.q_weight.to(cdtype)
            if self.stiefel:
                qw = quaternion_polar_retract(qw, steps=self.polar_steps)
            qw = qw * self.gain.to(cdtype)
            widened.q_weight.copy_(_widen_port_tensor(qw, widen_in, widen_out, noise_scale, generator))

        return widened
