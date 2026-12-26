"""Polar retractions, cubically convergent dyadic Newton-Schulz quintics, and two-pass nullspace projections.

Monograph & Lean 4 Alignment:
- `Conserver/Part5Continuum/Ch13A_PolarRetractionsAndLieContinuum.lean`
  (`dyadicPolarQuintic`, `schatten_power_spectral_norm_sandwich_and_underflow_free_telescope`)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch14A_SpectralWaterFillingAndGaugeMuon.lean`
  (`quaternion_real_block_embedding_closed_under_transpose_and_polar_polynomial`)
- `Conserver/Verification/FloatNumerics.lean` (`dyadicPolarQuinticStepF`)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

_DimArg = Optional[Union[int, Tuple[int, ...]]]


# -----------------------------------------------------------------------------
# Single Approved Scalar-Reduction & Precision Gateway (`Ch05C`, `Ch13A`, `Ch18`)
# -----------------------------------------------------------------------------


def is_fp64_dtype(dtype: torch.dtype) -> bool:
    """Return True iff `dtype` is IEEE-754 Binary64 (used for Lean test-vector parity guards)."""
    return dtype == torch.float64


def scalar_accum_dtype(dtype: torch.dtype) -> torch.dtype:
    """Approved scalar-reduction dtype: FP32 for half/single precision, preserving Binary64."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def promote_at_least_fp32(x: torch.Tensor) -> torch.Tensor:
    """Promote half-precision carriers/subtractions (`BF16`/`FP16`) to `FP32` (`Ch05C`), no-op on `FP32`/`FP64`."""
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def polar_matmul_dtype(dtype: torch.dtype) -> torch.dtype:
    """Keep `BF16`, `FP32`, and `FP64` Gram matmuls native (`Ch13A` Thm. 13.1); promote only `FP16`."""
    return torch.float32 if dtype == torch.float16 else dtype


def sublayer_param_dtype(carrier_dtype: torch.dtype, param_dtype: torch.dtype) -> torch.dtype:
    """Select sublayer execution dtype (`param_dtype` normally; `FP64` when verifying Lean Binary64)."""
    return torch.float64 if carrier_dtype == torch.float64 else param_dtype


def scalar_sum(x: torch.Tensor, dim: _DimArg = None, keepdim: bool = False) -> torch.Tensor:
    """Accumulate a scalar/row reduction sum in `scalar_accum_dtype(x.dtype)`."""
    xf = x.to(scalar_accum_dtype(x.dtype))
    return xf.sum() if dim is None else xf.sum(dim=dim, keepdim=keepdim)


def scalar_norm_sq(x: torch.Tensor, dim: _DimArg = None, keepdim: bool = False) -> torch.Tensor:
    """Accumulate squared L2 / Frobenius norm in `scalar_accum_dtype(x.dtype)` without full-output upcast."""
    xf = x.to(scalar_accum_dtype(x.dtype))
    sq = xf * xf
    return sq.sum() if dim is None else sq.sum(dim=dim, keepdim=keepdim)


def scalar_mean_sq(x: torch.Tensor, dim: _DimArg = -1, keepdim: bool = False) -> torch.Tensor:
    """Accumulate mean square in `scalar_accum_dtype(x.dtype)` (`RMSNorm`, `EpistemicNorm`)."""
    xf = x.to(scalar_accum_dtype(x.dtype))
    sq = xf * xf
    return sq.mean() if dim is None else sq.mean(dim=dim, keepdim=keepdim)


def scalar_dot(
    a: torch.Tensor, b: torch.Tensor, dim: _DimArg = -1, keepdim: bool = False
) -> torch.Tensor:
    """Accumulate inner product `<a, b>` in `scalar_accum_dtype`."""
    dt = torch.float64 if (a.dtype == torch.float64 or b.dtype == torch.float64) else torch.float32
    prod = a.to(dt) * b.to(dt)
    return prod.sum() if dim is None else prod.sum(dim=dim, keepdim=keepdim)


def scalar_logsumexp(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
    """Accumulate `logsumexp` in `scalar_accum_dtype(x.dtype)`."""
    return torch.logsumexp(x.to(scalar_accum_dtype(x.dtype)), dim=dim, keepdim=keepdim)


def scalar_softmax_fp32(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute softmax in `scalar_accum_dtype(x.dtype)` (`FP32` for `BF16`/`FP16`/`FP32`, `FP64` for `FP64`)."""
    return F.softmax(x.to(scalar_accum_dtype(x.dtype)), dim=dim)


def scalar_softmax(
    x: torch.Tensor, dim: int = -1, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """Compute softmax in `scalar_accum_dtype(x.dtype)` and cast probabilities to `out_dtype` (`x.dtype` default)."""
    probs = F.softmax(x.to(scalar_accum_dtype(x.dtype)), dim=dim)
    return probs.to(x.dtype if out_dtype is None else out_dtype)


def to_fp64_solver(x: torch.Tensor) -> torch.Tensor:
    """Promote conditioning-critical spectral/frame/nullspace solver inputs to Binary64."""
    return x.to(torch.float64)


def fp64_solver_zeros(*size: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Allocate a Binary64 zero accumulator for conditioning-critical solvers or `t >= 2^25` stats."""
    return torch.zeros(*size, dtype=torch.float64, device=device)


def fp64_solver_full(
    size: Tuple[int, ...], fill_value: float, device: Optional[torch.device] = None
) -> torch.Tensor:
    """Allocate a Binary64 constant tensor for conditioning-critical solvers."""
    return torch.full(size, fill_value, dtype=torch.float64, device=device)


def fp64_solver_eye(n: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Allocate a Binary64 identity matrix for conditioning-critical eigensolvers/Woodbury guards."""
    return torch.eye(n, dtype=torch.float64, device=device)


def fp64_solver_arange(
    end: int, device: Optional[torch.device] = None, start: int = 0
) -> torch.Tensor:
    """Allocate a Binary64 index range for exact phase/centroid formulas."""
    return torch.arange(start, end, dtype=torch.float64, device=device)


def to_complex_fp64_solver(x: torch.Tensor) -> torch.Tensor:
    """Promote unitary Hermitian Schur solver matrices to `complex128`."""
    return x.to(torch.complex128)


def complex_fp64_solver_eye(n: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """Allocate a `complex128` identity matrix for unitary geodesic solvers."""
    return torch.eye(n, dtype=torch.complex128, device=device)


def safe_unit_normalize(
    v: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Overflow-safe and zero-vector-grad-safe unit normalization using Kahan max-scaling."""
    max_abs = v.abs().amax(dim=dim, keepdim=True)
    active = max_abs > 0.0
    eps_f = max(float(eps), 0.0)
    scale_floor = max_abs.clamp_min(eps_f) if eps_f > 0.0 else max_abs
    safe_max = torch.where(active, scale_floor, torch.ones_like(max_abs))
    vs = v / safe_max
    acc_dt = scalar_accum_dtype(v.dtype)
    norm_sq = scalar_norm_sq(vs, dim=dim, keepdim=True)
    if eps_f > 0.0:
        eps_scaled = eps_f / safe_max.to(acc_dt)
        norm_sq = torch.maximum(norm_sq, eps_scaled * eps_scaled)
    safe_sq = torch.where(active, norm_sq, torch.ones_like(norm_sq))
    inv_norm = torch.rsqrt(safe_sq).to(v.dtype)
    return torch.where(active, vs * inv_norm, torch.zeros_like(vs))


def dyadic_polar_quintic_step(x: torch.Tensor) -> torch.Tensor:
    """Single step of the cubically convergent `[2/0]` Taylor/Newton-Schulz dyadic polar quintic `(15/8, -10/8, 3/8)`.

    Matches `dyadicPolarQuinticStepF` in `Conserver/Verification/FloatNumerics.lean`:
    `p(X) = (15/8) X + ((-10/8) G + (3/8) G^2) X` where `G = X X^T` (when `rows <= cols`,
    or algebraically identical right-Gram when `rows > cols`). Executes natively in `BF16`,
    `FP32`, and `FP64` (`Ch13A` Thm. 13.1), promoting only narrow-exponent `FP16`.
    """
    mat_dt = polar_matmul_dtype(x.dtype)
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        xf = x.to(mat_dt)
        transposed = xf.shape[-2] > xf.shape[-1]
        if transposed:
            xf = xf.transpose(-2, -1)
        gram = xf @ xf.transpose(-2, -1)
        gram2 = gram @ gram
        comb = (-1.25) * gram + 0.375 * gram2
        out = 1.875 * xf + comb @ xf
        if transposed:
            out = out.transpose(-2, -1)
    return out.to(x.dtype)


def _safe_frobenius_norm(mat: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    sq = scalar_norm_sq(mat, dim=(-2, -1), keepdim=True)
    safe_sq = torch.where(active, sq.clamp_min(1e-30), torch.ones_like(sq))
    return torch.sqrt(safe_sq)


def _schatten_dyadic_prescale(
    x: torch.Tensor, telescope_factors: int = 4, frob_div_sqrt2: bool = False
) -> torch.Tensor:
    """Underflow-free and zero-safe dyadic Schatten-`2^{k+1}` (`k = telescope_factors`) pre-scaling (`Ch13A`)."""
    n_factors = int(telescope_factors)
    if n_factors < 0:
        raise ValueError(f"telescope_factors must be >= 0, got {telescope_factors}.")
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    max_abs = x.abs().amax(dim=(-2, -1), keepdim=True)
    active = max_abs > 0.0
    safe_max = torch.where(active, max_abs, torch.ones_like(max_abs))
    xn = x / safe_max
    sq_scale = 0.5 if frob_div_sqrt2 else 1.0

    if n_factors == 0:
        sq0 = xn.to(acc_dt).pow(2).sum(dim=(-2, -1), keepdim=True) * sq_scale
        scale = torch.sqrt(torch.where(active, sq0.clamp_min(1e-30), torch.ones_like(sq0))).clamp_min(1e-18)
        scale_x = torch.where(active, scale, torch.ones_like(scale)).to(x.dtype)
        return torch.where(active, xn / scale_x, torch.zeros_like(xn))

    gram1 = xn @ xn.transpose(-2, -1)
    sq1 = gram1.to(acc_dt).pow(2).sum(dim=(-2, -1), keepdim=True) * sq_scale
    n1 = torch.sqrt(torch.where(active, sq1.clamp_min(1e-30), torch.ones_like(sq1)))
    s1 = torch.where(active, torch.sqrt(n1).clamp_min(1e-18), torch.ones_like(n1))
    acc_scale = s1.to(acc_dt)

    if n_factors >= 2:
        tiny = torch.finfo(x.dtype).tiny
        s1_x = s1.to(x.dtype).clamp_min(tiny)
        g1 = (gram1 / s1_x) / s1_x
        g_curr = g1 @ g1
        sq_curr = g_curr.to(acc_dt).pow(2).sum(dim=(-2, -1), keepdim=True) * sq_scale
        n_curr = torch.sqrt(torch.where(active, sq_curr.clamp_min(1e-30), torch.ones_like(sq_curr)))
        s_curr = torch.where(active, n_curr.pow(0.25).clamp_min(1e-18), torch.ones_like(n_curr))
        acc_scale = acc_scale * s_curr.to(acc_dt)

        for j in range(3, n_factors + 1):
            n_prev_x = torch.where(active, n_curr, torch.ones_like(n_curr)).to(x.dtype).clamp_min(tiny)
            g_normed = g_curr / n_prev_x
            g_curr = g_normed @ g_normed
            sq_curr = g_curr.to(acc_dt).pow(2).sum(dim=(-2, -1), keepdim=True) * sq_scale
            n_curr = torch.sqrt(torch.where(active, sq_curr.clamp_min(1e-30), torch.ones_like(sq_curr)))
            s_curr = torch.where(active, n_curr.pow(0.5**j).clamp_min(1e-18), torch.ones_like(n_curr))
            acc_scale = acc_scale * s_curr.to(acc_dt)

    scale = acc_scale.clamp_min(1e-18)
    scale_x = torch.where(active, scale, torch.ones_like(scale)).to(x.dtype)
    return torch.where(active, xn / scale_x, torch.zeros_like(xn))


def _svd_polar_fallback(w_orig: torch.Tensor) -> torch.Tensor:
    w64 = w_orig.to(torch.float64)
    try:
        u, _, vh = torch.linalg.svd(w64, full_matrices=False)
        return (u @ vh).to(w_orig.dtype)
    except RuntimeError:
        transposed = w64.shape[-2] > w64.shape[-1]
        wt = w64.transpose(-2, -1) if transposed else w64
        evals, evecs = torch.linalg.eigh(wt @ wt.transpose(-2, -1))
        inv_s = torch.where(evals > 1e-28, evals.clamp_min(1e-28).rsqrt(), torch.zeros_like(evals))
        pol = (evecs * inv_s.unsqueeze(-2)) @ (evecs.transpose(-2, -1) @ wt)
        if transposed:
            pol = pol.transpose(-2, -1)
        return pol.to(w_orig.dtype)


def dyadic_polar_retract_2d(
    w: torch.Tensor,
    steps: int = 5,
    telescope_factors: int = 4,
    allow_svd_fallback: bool = True,
) -> torch.Tensor:
    """Retracts a 2D matrix `(m, n)` onto the real Stiefel manifold via cubically convergent dyadic quintic steps."""
    if w.ndim != 2:
        raise ValueError(f"dyadic_polar_retract_2d expects a 2D tensor, got shape {tuple(w.shape)}.")
    if w.dtype == torch.bfloat16:
        cdtype = torch.bfloat16
    elif w.dtype == torch.float64:
        cdtype = torch.float64
    else:
        cdtype = torch.float32

    n_steps = int(steps)
    check_svd = allow_svd_fallback and n_steps >= 5 and cdtype != torch.bfloat16
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        x_in = w.to(cdtype)
        transposed = x_in.shape[0] > x_in.shape[1]
        x = x_in.transpose(0, 1) if transposed else x_in

        x = _schatten_dyadic_prescale(x, telescope_factors=telescope_factors)
        last_gram = None
        for _ in range(n_steps):
            gram = x @ x.transpose(0, 1)
            if check_svd:
                last_gram = gram
            comb = torch.addmm(gram, gram, gram, beta=-1.25, alpha=0.375)
            x = torch.addmm(x, comb, x, beta=1.875, alpha=1.0)

        if transposed:
            x = x.transpose(0, 1)

        if check_svd and last_gram is not None:
            active_any = x_in.abs().amax() > 0.0
            eye = torch.eye(last_gram.shape[0], dtype=last_gram.dtype, device=last_gram.device)
            penult_err = (last_gram - eye).abs().amax()
            if bool((active_any & (penult_err > 0.02)).detach()):
                return _svd_polar_fallback(w)

    return x.to(w.dtype)


def dyadic_polar_retract_3d(
    w: torch.Tensor,
    steps: int = 5,
    telescope_factors: int = 4,
    allow_svd_fallback: bool = True,
) -> torch.Tensor:
    """Batched 3D Stiefel polar retraction over `(batch, m, n)` matrices."""
    if w.ndim != 3:
        raise ValueError(f"dyadic_polar_retract_3d expects a 3D tensor, got shape {tuple(w.shape)}.")
    if w.dtype == torch.bfloat16:
        cdtype = torch.bfloat16
    elif w.dtype == torch.float64:
        cdtype = torch.float64
    else:
        cdtype = torch.float32

    n_steps = int(steps)
    check_svd = allow_svd_fallback and n_steps >= 5 and cdtype != torch.bfloat16
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        x_in = w.to(cdtype)
        transposed = x_in.shape[-2] > x_in.shape[-1]
        x = x_in.transpose(-2, -1) if transposed else x_in

        x = _schatten_dyadic_prescale(x, telescope_factors=telescope_factors)
        last_gram = None
        for _ in range(n_steps):
            gram = x @ x.transpose(-2, -1)
            if check_svd:
                last_gram = gram
            comb = torch.baddbmm(gram, gram, gram, beta=-1.25, alpha=0.375)
            x = torch.baddbmm(x, comb, x, beta=1.875, alpha=1.0)

        if transposed:
            x = x.transpose(-2, -1)

        if check_svd and last_gram is not None:
            active_batch = x_in.abs().amax(dim=(-2, -1)) > 0.0
            eye = torch.eye(last_gram.shape[-1], dtype=last_gram.dtype, device=last_gram.device).unsqueeze(0)
            penult_err = (last_gram - eye).abs().amax(dim=(-2, -1))
            needs_svd = active_batch & (penult_err > 0.02)
            if bool(needs_svd.any().detach()):
                svd_out = _svd_polar_fallback(w)
                return torch.where(needs_svd.view(-1, 1, 1), svd_out, x.to(w.dtype))

    return x.to(w.dtype)


def complex_polar_retract_3d(
    w_real: torch.Tensor,
    w_imag: torch.Tensor,
    steps: int = 5,
    telescope_factors: int = 4,
    compute_dtype: torch.dtype | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Complex Stiefel / unitary `U(n)` polar retraction on batched `(B, m, n)` or 2D `(m, n)` complex matrices (`Ch13A`)."""
    n_factors = int(telescope_factors)
    if n_factors < 0:
        raise ValueError(f"telescope_factors must be >= 0, got {telescope_factors}.")
    squeeze_out = w_real.ndim == 2
    if squeeze_out:
        w_real = w_real.unsqueeze(0)
        w_imag = w_imag.unsqueeze(0)

    if compute_dtype == torch.bfloat16:
        cdtype = torch.bfloat16
    elif w_real.dtype == torch.float64 or compute_dtype == torch.float64:
        cdtype = torch.float64
    else:
        cdtype = torch.float32
    norm_dt = torch.float64 if cdtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=w_real.device.type, enabled=False):
        wr = w_real.to(cdtype)
        wi = w_imag.to(cdtype)
        transposed = wr.shape[-2] > wr.shape[-1]
        if transposed:
            wr = wr.transpose(-2, -1)
            wi = -wi.transpose(-2, -1)

        aspect_ratio = float(wr.shape[-2]) / float(max(1, wr.shape[-1]))
        eff_steps = max(int(steps), 9) if (int(steps) >= 5 and aspect_ratio > 0.8) else int(steps)
        if cdtype == torch.float64 and int(steps) >= 5:
            eff_steps = max(eff_steps, 10)

        if wr.shape[-2] == 1:
            max_a = torch.maximum(
                wr.to(norm_dt).abs().amax(dim=(-2, -1), keepdim=True),
                wi.to(norm_dt).abs().amax(dim=(-2, -1), keepdim=True),
            )
            act = max_a > 0.0
            sm = torch.where(act, max_a, torch.ones_like(max_a))
            wr_s = wr.to(norm_dt) / sm
            wi_s = wi.to(norm_dt) / sm
            inv_n = torch.rsqrt(
                torch.where(
                    act,
                    (wr_s * wr_s + wi_s * wi_s).sum(dim=-1, keepdim=True).clamp_min(1e-30),
                    torch.ones_like(max_a),
                )
            )
            wr = torch.where(act, wr_s * inv_n, torch.zeros_like(wr_s)).to(cdtype)
            wi = torch.where(act, wi_s * inv_n, torch.zeros_like(wi_s)).to(cdtype)
        elif wr.is_cuda and not torch.is_grad_enabled() and cdtype != torch.float64:
            m_dim, n_dim = wr.shape[-2], wr.shape[-1]
            phi = torch.cat(
                (torch.cat((wr, -wi), dim=-1), torch.cat((wi, wr), dim=-1)),
                dim=-2,
            )
            phi = _schatten_dyadic_prescale(phi, telescope_factors=telescope_factors, frob_div_sqrt2=True)
            for _ in range(eff_steps):
                gram = phi @ phi.transpose(-2, -1)
                comb = torch.baddbmm(gram, gram, gram, beta=-1.25, alpha=0.375)
                phi = torch.baddbmm(phi, comb, phi, beta=1.875, alpha=1.0)
            wr = 0.5 * (phi[:, :m_dim, :n_dim] + phi[:, m_dim:, n_dim:])
            wi = 0.5 * (phi[:, m_dim:, :n_dim] - phi[:, :m_dim, n_dim:])
        else:
            max_abs = torch.maximum(
                wr.to(norm_dt).abs().amax(dim=(-2, -1), keepdim=True),
                wi.to(norm_dt).abs().amax(dim=(-2, -1), keepdim=True),
            )
            active = max_abs > 0.0
            safe_max = torch.where(active, max_abs, torch.ones_like(max_abs)).to(cdtype)
            wr = wr / safe_max
            wi = wi / safe_max

            if n_factors == 0:
                sq0 = wr.to(norm_dt).pow(2).sum(dim=(-2, -1), keepdim=True) + wi.to(norm_dt).pow(2).sum(
                    dim=(-2, -1), keepdim=True
                )
                scale = torch.sqrt(torch.where(active, sq0.clamp_min(1e-30), torch.ones_like(sq0))).clamp_min(1e-18)
            else:
                gr1 = wr @ wr.transpose(-2, -1) + wi @ wi.transpose(-2, -1)
                gi1 = wi @ wr.transpose(-2, -1) - wr @ wi.transpose(-2, -1)
                sq1 = gr1.to(norm_dt).pow(2).sum(dim=(-2, -1), keepdim=True) + gi1.to(norm_dt).pow(2).sum(
                    dim=(-2, -1), keepdim=True
                )
                n1 = torch.sqrt(torch.where(active, sq1.clamp_min(1e-30), torch.ones_like(sq1)))
                s1 = torch.where(active, torch.sqrt(n1).clamp_min(1e-18), torch.ones_like(n1))
                acc_scale = s1

                if n_factors >= 2:
                    tiny_c = torch.finfo(cdtype).tiny
                    s1_c = s1.to(cdtype).clamp_min(tiny_c)
                    g1r = (gr1 / s1_c) / s1_c
                    g1i = (gi1 / s1_c) / s1_c
                    g_cr = g1r @ g1r - g1i @ g1i
                    g_ci = g1r @ g1i + g1i @ g1r
                    sq_c = g_cr.to(norm_dt).pow(2).sum(dim=(-2, -1), keepdim=True) + g_ci.to(norm_dt).pow(2).sum(
                        dim=(-2, -1), keepdim=True
                    )
                    n_curr = torch.sqrt(torch.where(active, sq_c.clamp_min(1e-30), torch.ones_like(sq_c)))
                    s_curr = torch.where(active, n_curr.pow(0.25).clamp_min(1e-18), torch.ones_like(n_curr))
                    acc_scale = acc_scale * s_curr

                    for j in range(3, n_factors + 1):
                        n_prev_c = torch.where(active, n_curr, torch.ones_like(n_curr)).to(cdtype).clamp_min(tiny_c)
                        gn_r = g_cr / n_prev_c
                        gn_i = g_ci / n_prev_c
                        g_cr = gn_r @ gn_r - gn_i @ gn_i
                        g_ci = gn_r @ gn_i + gn_i @ gn_r
                        sq_c = g_cr.to(norm_dt).pow(2).sum(dim=(-2, -1), keepdim=True) + g_ci.to(norm_dt).pow(
                            2
                        ).sum(dim=(-2, -1), keepdim=True)
                        n_curr = torch.sqrt(torch.where(active, sq_c.clamp_min(1e-30), torch.ones_like(sq_c)))
                        s_curr = torch.where(
                            active, n_curr.pow(0.5**j).clamp_min(1e-18), torch.ones_like(n_curr)
                        )
                        acc_scale = acc_scale * s_curr

                scale = acc_scale.clamp_min(1e-18)

            scale_c = torch.where(active, scale, torch.ones_like(scale)).to(cdtype)
            wr = torch.where(active, wr / scale_c, torch.zeros_like(wr))
            wi = torch.where(active, wi / scale_c, torch.zeros_like(wi))

            for _ in range(eff_steps):
                gr = wr @ wr.transpose(-2, -1) + wi @ wi.transpose(-2, -1)
                gi = wi @ wr.transpose(-2, -1) - wr @ wi.transpose(-2, -1)
                g2r = gr @ gr - gi @ gi
                g2i = gr @ gi + gi @ gr
                cr = (-1.25) * gr + 0.375 * g2r
                ci = (-1.25) * gi + 0.375 * g2i
                wr_next = 1.875 * wr + (cr @ wr - ci @ wi)
                wi_next = 1.875 * wi + (cr @ wi + ci @ wr)
                wr, wi = wr_next, wi_next

        if transposed:
            wr = wr.transpose(-2, -1)
            wi = -wi.transpose(-2, -1)

    wr_out = wr.squeeze(0) if squeeze_out else wr
    wi_out = wi.squeeze(0) if squeeze_out else wi
    return wr_out.to(w_real.dtype), wi_out.to(w_imag.dtype)


def quaternion_to_real_block4(q_weights: torch.Tensor) -> torch.Tensor:
    """Embeds `(..., out_q, in_q, 4)` quaternion matrices into `(..., 4 * out_q, 4 * in_q)` real blocks (`Ch14A`)."""
    a0 = q_weights[..., 0]
    a1 = q_weights[..., 1]
    a2 = q_weights[..., 2]
    a3 = q_weights[..., 3]
    row0 = torch.stack((a0, -a1, -a2, -a3), dim=-1)
    row1 = torch.stack((a1, a0, -a3, a2), dim=-1)
    row2 = torch.stack((a2, a3, a0, -a1), dim=-1)
    row3 = torch.stack((a3, -a2, a1, a0), dim=-1)
    blocks = torch.stack((row0, row1, row2, row3), dim=-2).movedim(-3, -2)
    lead = q_weights.shape[:-3]
    out_q, in_q = q_weights.shape[-3], q_weights.shape[-2]
    return blocks.reshape(*lead, out_q * 4, in_q * 4)


def real_block4_to_quaternion(mat4: torch.Tensor) -> torch.Tensor:
    """Extracts `(..., out_q, in_q, 4)` quaternion components from a `4x4`-block closed real matrix."""
    lead = mat4.shape[:-2]
    out_q = mat4.shape[-2] // 4
    in_q = mat4.shape[-1] // 4
    blocks = mat4.reshape(*lead, out_q, 4, in_q, 4).movedim(-3, -2)
    a0 = blocks[..., 0, 0]
    a1 = blocks[..., 1, 0]
    a2 = blocks[..., 2, 0]
    a3 = blocks[..., 3, 0]
    return torch.stack((a0, a1, a2, a3), dim=-1)


def _quat_herm_gram(
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    x3: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes quaternionic Hermitian Gram `G = X X^H` natively in 4-component blocks."""
    x0t = x0.transpose(-2, -1)
    x1t = x1.transpose(-2, -1)
    x2t = x2.transpose(-2, -1)
    x3t = x3.transpose(-2, -1)
    g0 = x0 @ x0t + x1 @ x1t + x2 @ x2t + x3 @ x3t
    p10 = x1 @ x0t
    p32 = x3 @ x2t
    p20 = x2 @ x0t
    p13 = x1 @ x3t
    p30 = x3 @ x0t
    p21 = x2 @ x1t
    g1 = (p10 - p10.transpose(-2, -1)) + (p32 - p32.transpose(-2, -1))
    g2 = (p20 - p20.transpose(-2, -1)) + (p13 - p13.transpose(-2, -1))
    g3 = (p30 - p30.transpose(-2, -1)) + (p21 - p21.transpose(-2, -1))
    return g0, g1, g2, g3


def _quat_block_norm(
    g0: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    g3: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    sq = (
        g0.pow(2).sum(dim=(-2, -1), keepdim=True)
        + g1.pow(2).sum(dim=(-2, -1), keepdim=True)
        + g2.pow(2).sum(dim=(-2, -1), keepdim=True)
        + g3.pow(2).sum(dim=(-2, -1), keepdim=True)
    )
    # Each 4x4 real block carries 4x identical squared magnitude
    return 2.0 * torch.sqrt(torch.where(active, sq.clamp_min(1e-30), torch.ones_like(sq)))


def quaternion_polar_retract(
    q_weights: torch.Tensor,
    steps: int = 5,
    telescope_factors: int = 4,
) -> torch.Tensor:
    """Native 4-component symplectic `Sp(q)` polar retraction avoiding `(4*out_q, 4*in_q)` expansion (`Ch14A`)."""
    n_factors = int(telescope_factors)
    if n_factors < 0:
        raise ValueError(f"telescope_factors must be >= 0, got {telescope_factors}.")
    cdtype = torch.float64 if q_weights.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=q_weights.device.type, enabled=False):
        qf = q_weights.to(cdtype)
        x0, x1, x2, x3 = qf[..., 0], qf[..., 1], qf[..., 2], qf[..., 3]
        transposed = x0.shape[-2] > x0.shape[-1]
        if transposed:
            x0 = x0.transpose(-2, -1)
            x1 = -x1.transpose(-2, -1)
            x2 = -x2.transpose(-2, -1)
            x3 = -x3.transpose(-2, -1)

        aspect_ratio = float(x0.shape[-2]) / float(max(1, x0.shape[-1]))
        eff_steps = max(int(steps), 9) if (int(steps) >= 5 and aspect_ratio > 0.8) else int(steps)
        if cdtype == torch.float64 and int(steps) >= 5:
            eff_steps = max(eff_steps, 10)

        max_abs = torch.maximum(
            torch.maximum(x0.abs().amax(dim=(-2, -1), keepdim=True), x1.abs().amax(dim=(-2, -1), keepdim=True)),
            torch.maximum(x2.abs().amax(dim=(-2, -1), keepdim=True), x3.abs().amax(dim=(-2, -1), keepdim=True)),
        )
        active = max_abs > 0.0
        safe_max = torch.where(active, max_abs, torch.ones_like(max_abs))
        x0, x1, x2, x3 = x0 / safe_max, x1 / safe_max, x2 / safe_max, x3 / safe_max

        if n_factors == 0:
            scale = _quat_block_norm(x0, x1, x2, x3, active).clamp_min(1e-18)
        else:
            g1_0, g1_1, g1_2, g1_3 = _quat_herm_gram(x0, x1, x2, x3)
            n1 = _quat_block_norm(g1_0, g1_1, g1_2, g1_3, active)
            s1 = torch.where(active, torch.sqrt(n1).clamp_min(1e-18), torch.ones_like(n1))
            acc_scale = s1

            if n_factors >= 2:
                h1_0, h1_1, h1_2, h1_3 = (g1_0 / s1) / s1, (g1_1 / s1) / s1, (g1_2 / s1) / s1, (g1_3 / s1) / s1
                gc_0, gc_1, gc_2, gc_3 = _quat_herm_gram(h1_0, h1_1, h1_2, h1_3)
                n_curr = _quat_block_norm(gc_0, gc_1, gc_2, gc_3, active)
                s_curr = torch.where(active, n_curr.pow(0.25).clamp_min(1e-18), torch.ones_like(n_curr))
                acc_scale = acc_scale * s_curr

                for j in range(3, n_factors + 1):
                    hn_0, hn_1, hn_2, hn_3 = gc_0 / n_curr, gc_1 / n_curr, gc_2 / n_curr, gc_3 / n_curr
                    gc_0, gc_1, gc_2, gc_3 = _quat_herm_gram(hn_0, hn_1, hn_2, hn_3)
                    n_curr = _quat_block_norm(gc_0, gc_1, gc_2, gc_3, active)
                    s_curr = torch.where(active, n_curr.pow(0.5**j).clamp_min(1e-18), torch.ones_like(n_curr))
                    acc_scale = acc_scale * s_curr

            scale = acc_scale.clamp_min(1e-18)

        x0 = torch.where(active, x0 / scale, torch.zeros_like(x0))
        x1 = torch.where(active, x1 / scale, torch.zeros_like(x1))
        x2 = torch.where(active, x2 / scale, torch.zeros_like(x2))
        x3 = torch.where(active, x3 / scale, torch.zeros_like(x3))

        for _ in range(eff_steps):
            gr0, gr1, gr2, gr3 = _quat_herm_gram(x0, x1, x2, x3)
            g2_0, g2_1, g2_2, g2_3 = _quat_herm_gram(gr0, gr1, gr2, gr3)
            c0 = (-1.25) * gr0 + 0.375 * g2_0
            c1 = (-1.25) * gr1 + 0.375 * g2_1
            c2 = (-1.25) * gr2 + 0.375 * g2_2
            c3 = (-1.25) * gr3 + 0.375 * g2_3
            nx0 = 1.875 * x0 + (c0 @ x0 - c1 @ x1 - c2 @ x2 - c3 @ x3)
            nx1 = 1.875 * x1 + (c0 @ x1 + c1 @ x0 + c2 @ x3 - c3 @ x2)
            nx2 = 1.875 * x2 + (c0 @ x2 - c1 @ x3 + c2 @ x0 + c3 @ x1)
            nx3 = 1.875 * x3 + (c0 @ x3 + c1 @ x2 - c2 @ x1 + c3 @ x0)
            x0, x1, x2, x3 = nx0, nx1, nx2, nx3

        if transposed:
            x0 = x0.transpose(-2, -1)
            x1 = -x1.transpose(-2, -1)
            x2 = -x2.transpose(-2, -1)
            x3 = -x3.transpose(-2, -1)

        out = torch.stack((x0, x1, x2, x3), dim=-1)
    return out.to(q_weights.dtype)


def proj_null_2pass(
    mat: torch.Tensor,
    orthonormal_basis: torch.Tensor,
    right: bool = True,
) -> torch.Tensor:
    """Two-pass Kahan-Parlett nullspace projection eliminating `O(kappa * u_mach)` CGS leakage (`Ch13B`, `Ch15`)."""
    if orthonormal_basis.numel() == 0:
        return mat
    cdtype = torch.float64 if mat.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=mat.device.type, enabled=False):
        m = mat.to(cdtype)
        v = orthonormal_basis.to(cdtype)
        vt = v.transpose(-2, -1)
        if right:
            m1 = m - (m @ v) @ vt
            m2 = m1 - (m1 @ v) @ vt
        else:
            m1 = m - v @ (vt @ m)
            m2 = m1 - v @ (vt @ m1)
    return m2.to(mat.dtype)


class MaintainedRealStiefelFn(torch.autograd.Function):
    """Zero-GEMM forward + exact Riemannian Frechet adjoint backward for Stiefel matrices (`Ch13A`)."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
        w_out = w.to(cdtype)
        ctx.save_for_backward(w)
        return w_out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (w,) = ctx.saved_tensors
        is_f64 = w.dtype == torch.float64 or grad_out.dtype == torch.float64
        acc_dt = torch.float64 if is_f64 else torch.float32
        use_tc = (not is_f64) and w.is_cuda and grad_out.dtype in (torch.bfloat16, torch.float16)
        gemm_dt = grad_out.dtype if use_tc else acc_dt
        with torch.amp.autocast(device_type=w.device.type, enabled=False):
            wg = w.to(gemm_dt)
            gg = grad_out.to(gemm_dt)
            wt = wg.transpose(-2, -1)
            if wg.shape[-2] <= wg.shape[-1]:
                m = gg @ wt
                sym = m + m.transpose(-2, -1)
                proj = (sym @ wg).to(acc_dt)
            else:
                m = wt @ gg
                sym = m + m.transpose(-2, -1)
                proj = (wg @ sym).to(acc_dt)
            gw = grad_out.to(acc_dt) - 0.5 * proj
        return gw.to(w.dtype), None


class MaintainedComplexStiefelFn(torch.autograd.Function):
    """Zero-GEMM forward + exact skew-Hermitian Frechet adjoint backward for `U(n)` ports (`Ch13A`)."""

    @staticmethod
    def forward(ctx, wr: torch.Tensor, wi: torch.Tensor, cdtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(wr, wi)
        return wr.to(cdtype), wi.to(cdtype)

    @staticmethod
    def backward(ctx, grad_wr: torch.Tensor, grad_wi: torch.Tensor):
        wr, wi = ctx.saved_tensors
        is_f64 = wr.dtype == torch.float64 or grad_wr.dtype == torch.float64
        acc_dt = torch.float64 if is_f64 else torch.float32
        use_tc = (not is_f64) and wr.is_cuda and grad_wr.dtype in (torch.bfloat16, torch.float16)
        gemm_dt = grad_wr.dtype if use_tc else acc_dt
        with torch.amp.autocast(device_type=wr.device.type, enabled=False):
            wrf = wr.to(gemm_dt)
            wif = wi.to(gemm_dt)
            gr = grad_wr.to(gemm_dt)
            gi = grad_wi.to(gemm_dt)
            wrt = wrf.transpose(-2, -1)
            wit = wif.transpose(-2, -1)
            if wrf.shape[-2] <= wrf.shape[-1]:
                mr = gr @ wrt + gi @ wit
                mi = gi @ wrt - gr @ wit
                hr = mr + mr.transpose(-2, -1)
                hi = mi - mi.transpose(-2, -1)
                pr = (hr @ wrf - hi @ wif).to(acc_dt)
                pi = (hr @ wif + hi @ wrf).to(acc_dt)
            else:
                mr = wrt @ gr + wit @ gi
                mi = wrt @ gi - wit @ gr
                hr = mr + mr.transpose(-2, -1)
                hi = mi - mi.transpose(-2, -1)
                pr = (wrf @ hr - wif @ hi).to(acc_dt)
                pi = (wrf @ hi + wif @ hr).to(acc_dt)
            gwr = grad_wr.to(acc_dt) - 0.5 * pr
            gwi = grad_wi.to(acc_dt) - 0.5 * pi
        return gwr.to(wr.dtype), gwi.to(wi.dtype), None


class MaintainedQuatStiefelFn(torch.autograd.Function):
    """Zero-GEMM forward + exact symplectic `Sp(q)` Frechet adjoint backward (`Ch13A`, `Ch14A`)."""

    @staticmethod
    def forward(ctx, qw: torch.Tensor, cdtype: torch.dtype) -> torch.Tensor:
        ctx.save_for_backward(qw)
        return qw.to(cdtype)

    @staticmethod
    def backward(ctx, grad_qw: torch.Tensor):
        (qw,) = ctx.saved_tensors
        acc_dt = (
            torch.float64
            if (qw.dtype == torch.float64 or grad_qw.dtype == torch.float64)
            else torch.float32
        )
        with torch.amp.autocast(device_type=qw.device.type, enabled=False):
            qf = qw.to(acc_dt)
            gf = grad_qw.to(acc_dt)
            w0, w1, w2, w3 = qf[..., 0], qf[..., 1], qf[..., 2], qf[..., 3]
            g0, g1, g2, g3 = gf[..., 0], gf[..., 1], gf[..., 2], gf[..., 3]
            w0t, w1t, w2t, w3t = (
                w0.transpose(-2, -1),
                -w1.transpose(-2, -1),
                -w2.transpose(-2, -1),
                -w3.transpose(-2, -1),
            )
            if w0.shape[-2] <= w0.shape[-1]:
                mr0 = g0 @ w0t - g1 @ w1t - g2 @ w2t - g3 @ w3t
                mr1 = g0 @ w1t + g1 @ w0t + g2 @ w3t - g3 @ w2t
                mr2 = g0 @ w2t - g1 @ w3t + g2 @ w0t + g3 @ w1t
                mr3 = g0 @ w3t + g1 @ w2t - g2 @ w1t + g3 @ w0t
                h0 = mr0 + mr0.transpose(-2, -1)
                h1 = mr1 - mr1.transpose(-2, -1)
                h2 = mr2 - mr2.transpose(-2, -1)
                h3 = mr3 - mr3.transpose(-2, -1)
                ga0 = g0 - 0.5 * (h0 @ w0 - h1 @ w1 - h2 @ w2 - h3 @ w3)
                ga1 = g1 - 0.5 * (h0 @ w1 + h1 @ w0 + h2 @ w3 - h3 @ w2)
                ga2 = g2 - 0.5 * (h0 @ w2 - h1 @ w3 + h2 @ w0 + h3 @ w1)
                ga3 = g3 - 0.5 * (h0 @ w3 + h1 @ w2 - h2 @ w1 + h3 @ w0)
            else:
                mr0 = w0t @ g0 - w1t @ g1 - w2t @ g2 - w3t @ g3
                mr1 = w0t @ g1 + w1t @ g0 + w2t @ g3 - w3t @ g2
                mr2 = w0t @ g2 - w1t @ g3 + w2t @ g0 + w3t @ g1
                mr3 = w0t @ g3 + w1t @ g2 - w2t @ g1 + w3t @ g0
                h0 = mr0 + mr0.transpose(-2, -1)
                h1 = mr1 - mr1.transpose(-2, -1)
                h2 = mr2 - mr2.transpose(-2, -1)
                h3 = mr3 - mr3.transpose(-2, -1)
                ga0 = g0 - 0.5 * (w0 @ h0 - w1 @ h1 - w2 @ h2 - w3 @ h3)
                ga1 = g1 - 0.5 * (w0 @ h1 + w1 @ h0 + w2 @ h3 - w3 @ h2)
                ga2 = g2 - 0.5 * (w0 @ h2 - w1 @ h3 + w2 @ h0 + w3 @ h1)
                ga3 = g3 - 0.5 * (w0 @ h3 + w1 @ h2 - w2 @ h1 + w3 @ h0)
            gq = torch.stack((ga0, ga1, ga2, ga3), dim=-1)
        return gq.to(qw.dtype), None
