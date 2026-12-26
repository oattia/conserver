"""Core stateless math primitives, section carrier, norms, and polar orthogonalization.

Contains the self-contained tensor building blocks used by `model.py`, `attention.py`,
and `optimizer.py`:
1. `MiniSection`: Token vectors bundled with coordinates, log-weights, and validity mask.
2. `RMSNorm` & `EpistemicNorm`: Standard pre-norm and `s0^2`-floored readout norm.
3. `bounded_mixed_parity_glu` & `apply_tangent_pisplit`: Overflow-safe gates and radial brake.
4. `dyadic_polar_retract`: 5-step SVD-free orthogonalization for real and complex matrices.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Tuple

import torch
import torch.nn as nn


def is_fp64_dtype(dtype: torch.dtype) -> bool:
    """Return True iff `dtype` is IEEE-754 Binary64 (used for Lean test-vector parity guards)."""
    return dtype == torch.float64


def _reduction_dtype(dtype: torch.dtype) -> torch.dtype:
    """Scalar-reduction and residual-highway dtype (FP32 for FP16/BF16/FP32; FP64 for FP64).

    Used strictly for scalar reductions (`RMSNorm`, `EpistemicNorm`, `softmax`/`logsumexp`,
    scalar Frobenius norms) and the `PI-Split` residual carrier — never to upcast GEMMs.
    """
    return torch.float64 if dtype == torch.float64 else torch.float32


def _promote_at_least_fp32(x: torch.Tensor) -> torch.Tensor:
    """Promote half-precision carriers/subtractions (`BF16`/`FP16`) to `FP32` (Ch. 5), no-op on `FP32`/`FP64`."""
    return x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x


def _sublayer_dtype(carrier_dtype: torch.dtype, param_dtype: torch.dtype) -> torch.dtype:
    """Select sublayer execution dtype (`param_dtype` normally; `FP64` when verifying Lean Binary64)."""
    return torch.float64 if carrier_dtype == torch.float64 else param_dtype


def _make_rope_inv_freq(n_pairs: int, n_bands: int, base: float) -> torch.Tensor:
    """Precompute rotary inverse frequencies in Binary64 for long-horizon phase wrapping (Ch. 18)."""
    pairs_per_band = max(1, n_pairs // max(1, n_bands))
    band_idx = torch.div(
        torch.arange(n_pairs, dtype=torch.int64), pairs_per_band, rounding_mode="floor"
    ).to(torch.float64)
    return 1.0 / (base ** (band_idx / float(max(1, n_bands))))


def _rope_cos_sin_band(
    coords: torch.Tensor,
    inv_freq: torch.Tensor,
    n_pairs: int,
    n_bands: int,
    out_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Wrap `pos * inv_freq` into `[-pi, pi]` in Binary64 and cast `(cos, sin)` directly to `out_dtype`."""
    pos = coords[..., 0] if coords.ndim == 3 else coords
    pairs_per_band = max(1, n_pairs // max(1, n_bands))
    band_freq = inv_freq[::pairs_per_band]
    raw_phase = pos.to(torch.float64).unsqueeze(-1) * band_freq
    two_pi = 2.0 * math.pi
    theta = torch.remainder(raw_phase + math.pi, two_pi) - math.pi
    return torch.cos(theta).to(out_dtype), torch.sin(theta).to(out_dtype)


def _polar_matmul_dtype(dtype: torch.dtype) -> torch.dtype:
    """Keep BF16/FP32/FP64 Gram matmuls native (Ch. 13 Thm. 13.1); promote only narrow-exponent FP16."""
    return torch.float32 if dtype == torch.float16 else dtype


# -----------------------------------------------------------------------------
# 1. Token Carrier & Normalization Layers
# -----------------------------------------------------------------------------


@dataclasses.dataclass
class MiniSection:
    """Batch of token vectors bundled with coordinates, log-weights, and validity mask.

    In a standard Transformer, every token implicitly has weight 1 (`log_vol = 0`)
    and integer position `0, 1, ..., T - 1`. Bundling `(values, coords, log_vol, valid_mask)`
    lets the exact same layers handle padded batches, variable-resolution image/audio
    patches, or merged token chunks where a coarse token represents `k` fine tokens
    (`log_vol = log(k)`). Called a covariant bundle section in the monograph (Ch. 1, Ch. 3).

    Shapes:
        values:     (B, T, D) hidden feature vectors.
        coords:     (B, T) or (B, T, C) token positions for rotary embeddings.
        log_vol:    (B, T) log measure weight per token (0.0 for uniform tokens).
        valid_mask: (B, T) boolean mask (True = real token, False = padding).
    """

    values: torch.Tensor
    coords: torch.Tensor
    log_vol: torch.Tensor
    valid_mask: torch.Tensor

    def measure_weights(self) -> torch.Tensor:
        """Convert `log_vol` and `valid_mask` into normalized per-token weights summing to 1."""
        red_dt = _reduction_dtype(self.values.dtype)
        lv = self.log_vol.to(red_dt)  # (B, T)
        neg_inf = torch.full_like(lv, float("-inf"))
        lv_masked = torch.where(self.valid_mask, lv, neg_inf)
        row_max = lv_masked.amax(dim=-1, keepdim=True)  # (B, 1)
        safe_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
        shifted = torch.where(self.valid_mask, lv - safe_max, torch.zeros_like(lv))
        weights = torch.where(self.valid_mask, torch.exp(shifted), torch.zeros_like(shifted))
        return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (B, T)


class RMSNorm(nn.Module):
    """Standard root-mean-square normalization used before attention and FFN sublayers.

    Scales each token vector `x` by `1 / sqrt(mean(x^2) + eps)` and a learned channel
    weight, keeping pre-sublayer activations near unit RMS without centering the mean.
    (Ch. 4)
    """

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        red_dt = _reduction_dtype(x.dtype)
        mean_sq = x.to(red_dt).pow(2).mean(dim=-1, keepdim=True)  # (..., 1)
        inv_rms = torch.rsqrt(mean_sq + self.eps).to(x.dtype)  # (..., 1)
        return x * inv_rms * self.weight.to(x.dtype)  # (..., D)


class EpistemicNorm(nn.Module):
    """Output normalization with a real baseline floor `s0^2` instead of tiny `eps`.

    Why not use `RMSNorm(eps=1e-5)` right before `lm_head`? When a hidden state carries
    almost no signal (`x ~ 0`), dividing by `sqrt(1e-5) ~ 0.003` magnifies tiny numerical
    noise by ~300x into confident-looking logits. Replacing `eps` with `s0^2` (`s0=0.25`)
    behaves like ordinary `RMSNorm` when signal energy `mean(x^2) >> s0^2`, while smoothly
    shrinking weak/uncertain states (`x -> 0`) toward zero logits (uniform distribution).
    (Ch. 9)
    """

    def __init__(self, dim: int, s0: float = 0.25) -> None:
        super().__init__()
        self.dim = int(dim)
        self.s0 = float(s0)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        red_dt = _reduction_dtype(x.dtype)
        mean_sq = x.to(red_dt).pow(2).mean(dim=-1, keepdim=True)  # (..., 1)
        inv_denom = torch.rsqrt(mean_sq + self.s0 * self.s0).to(x.dtype)  # (..., 1)
        return x * inv_denom * self.weight.to(x.dtype)  # (..., D)


# -----------------------------------------------------------------------------
# 2. Overflow-Safe Rational FFN Gates & Radial-Braked Residual Split
# -----------------------------------------------------------------------------


def algebraic_spherical_gate(u: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Smooth odd saturating curve `tau * u / sqrt(tau^2 + u^2)` bounded in `(-tau, +tau)`.

    Acts like an `exp`-free, smoothly clipped linear pass-through: near `u = 0` its
    slope is 1 (`~ u`), and for large `|u|` it saturates smoothly at `+-tau`. Dividing
    both `u` and `tau` by `max(|u|, tau)` first keeps intermediate squares `<= 1.0`,
    preventing `u^2` overflow even at `u = 65000` in FP16. (Ch. 8)
    """
    tau_t = torch.as_tensor(tau, dtype=u.dtype, device=u.device)
    scale_max = torch.maximum(u.abs(), tau_t)
    is_nonzero = scale_max > 0.0
    safe_scale = torch.where(is_nonzero, scale_max, torch.ones_like(scale_max))
    u_scaled = u / safe_scale
    tau_scaled = tau_t / safe_scale
    out = (tau_t * u_scaled) * torch.rsqrt(tau_scaled * tau_scaled + u_scaled * u_scaled)
    return torch.where(is_nonzero, out, torch.zeros_like(out))


def algebraic_even_gate(g: torch.Tensor, tau: float = 4.0) -> torch.Tensor:
    """Smooth nonnegative even curve `tau * g^2 / (tau^2 + g^2)` bounded in `[0, tau)`.

    Equals 0 at `g = 0` and approaches `+tau` symmetrically as `|g|` grows. Combined
    with `algebraic_spherical_gate` in `bounded_mixed_parity_glu`, it breaks pure odd
    symmetry (`f(-x) = -f(x)`) without needing `exp` or `sigmoid`. (Ch. 8)
    """
    tau_t = torch.as_tensor(tau, dtype=g.dtype, device=g.device)
    scale_max = torch.maximum(g.abs(), tau_t)
    is_nonzero = scale_max > 0.0
    safe_scale = torch.where(is_nonzero, scale_max, torch.ones_like(scale_max))
    g_scaled = g / safe_scale
    tau_scaled = tau_t / safe_scale
    out = (tau_t * g_scaled * g_scaled) / (tau_scaled * tau_scaled + g_scaled * g_scaled)
    return torch.where(is_nonzero, out, torch.zeros_like(out))


def bounded_mixed_parity_glu(
    g: torch.Tensor,
    u: torch.Tensor,
    tau_g: float = 4.0,
    tau_u: float = 4.0,
) -> torch.Tensor:
    """Bounded, `exp`-free gated activation replacing `SwiGLU(g, u)`.

    `0.5 * (odd(g) + even(g))` forms a smooth ReLU-like gate in `[0, tau_g)` (near 0
    for large negative `g`, near `0.5 * g` around 0, and saturating at `tau_g` for
    large positive `g`). Multiplying by `odd(u)` keeps every FFN hidden element strictly
    inside `(-tau_g * tau_u, +tau_g * tau_u)` so activations cannot explode in FP16/BF16.
    (Ch. 8)
    """
    odd_gate = algebraic_spherical_gate(g, tau=tau_g)
    even_gate = algebraic_even_gate(g, tau=tau_g)
    bounded_up = algebraic_spherical_gate(u.to(g.dtype), tau=tau_u)
    return 0.5 * (odd_gate + even_gate) * bounded_up


def apply_tangent_pisplit(
    h: torch.Tensor,
    u: torch.Tensor,
    mu: float = 0.5,
    tau: float = 2.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Residual connection `h + u` with a radial brake on norm growth (`PI-Split`).

    In a standard Transformer (`h + u`), layers repeatedly add components parallel to `h`,
    causing hidden state norms to drift upward with depth. Here we decompose `u` relative
    to each token's current hidden vector `h`:
      - `u_perp` (perpendicular to `h`) rotates features on the sphere -> kept at 100%.
      - `u_parallel` (along `h`) changes radial norm -> damped by `(1 - mu_eff)`.

    Two Gram-Schmidt passes ("twice is enough", Kahan-Parlett) keep `u_perp` accurately
    orthogonal to `h` even when `||u|| >> ||h||` in float32. The Cauchy factor `mu_eff`
    relaxes damping back toward `h + u` when `||u|| / ||h|| >> tau` so near-zero hidden
    states can still grow freely. (PI-Split tangent projection, Ch. 5)
    """
    if mu <= 0.0:
        return h + u.to(h.dtype)

    red_dt = _reduction_dtype(h.dtype)
    h_acc = h.to(red_dt)  # (..., D)
    u_acc = u.to(red_dt)  # (..., D)
    h_norm_sq = h_acc.pow(2).sum(dim=-1, keepdim=True)  # (..., 1)
    has_carrier = h_norm_sq > (0.0 if red_dt == torch.float64 else eps)
    safe_h_norm_sq = torch.where(has_carrier, h_norm_sq, torch.ones_like(h_norm_sq))

    # Two-pass Gram-Schmidt orthogonalization of update `u` against hidden vector `h`.
    proj_coeff_1 = (h_acc * u_acc).sum(dim=-1, keepdim=True) / safe_h_norm_sq
    u_perp_pass1 = u_acc - proj_coeff_1 * h_acc
    proj_coeff_2 = (h_acc * u_perp_pass1).sum(dim=-1, keepdim=True) / safe_h_norm_sq
    u_perp = u_perp_pass1 - proj_coeff_2 * h_acc
    u_parallel = (proj_coeff_1 + proj_coeff_2) * h_acc

    # Damp radial component `u_parallel` while letting perpendicular `u_perp` pass freely.
    u_norm_sq = u_acc.pow(2).sum(dim=-1, keepdim=True)
    radial_damping = mu / (1.0 + (u_norm_sq / safe_h_norm_sq) / (tau * tau))
    updated = h_acc + (1.0 - radial_damping) * u_parallel + u_perp
    out = torch.where(has_carrier, updated, h_acc + u_acc)
    return out.to(h.dtype)  # (..., D)


# -----------------------------------------------------------------------------
# 3. SVD-Free Real & Complex Orthogonalization (Polar Retraction)
# -----------------------------------------------------------------------------


def _frob_norm_safe(mat: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Underflow-safe scalar Frobenius norm accumulated in FP32/FP64."""
    red_dt = _reduction_dtype(mat.dtype)
    norm_sq = mat.to(red_dt).pow(2).sum(dim=(-2, -1), keepdim=True)
    return torch.sqrt(torch.where(active, norm_sq.clamp_min(1e-30), torch.ones_like(norm_sq)))


def _schatten32_real_prescale(x: torch.Tensor) -> torch.Tensor:
    """Scale matrix `x` so its largest singular value lies safely inside `(0, 1]`.

    Polynomial iterations for `W -> Q` diverge if any singular value exceeds `sqrt(5/3)`
    (~1.29), and converge slowly if we divide crudely by Frobenius norm `||W||_F` on wide
    matrices (which shrinks singular values by `1 / sqrt(rank)`). Four cheap Gram-squaring
    steps (`G -> G^2 -> G^4 -> G^8`) compute the Schatten-32 norm `||(X X^T)^8||_F^(1/16)`,
    a tight upper bound within ~2% of `sigma_max(X)` that keeps intermediate powers in `[0, 1]`
    by normalizing after every squaring step while running Gram matmuls natively in `x.dtype`.
    """
    tiny = torch.finfo(x.dtype).tiny
    max_abs = x.abs().amax(dim=(-2, -1), keepdim=True)
    active = max_abs > 0.0
    safe_max = torch.where(active, max_abs, torch.ones_like(max_abs))
    x = x / safe_max

    gram1 = x @ x.transpose(-2, -1)
    n1 = _frob_norm_safe(gram1, active)
    s1 = torch.where(active, torch.sqrt(n1).clamp_min(1e-18), torch.ones_like(n1))
    s1_x = s1.to(x.dtype).clamp_min(tiny)

    g1 = (gram1 / s1_x) / s1_x
    g2 = g1 @ g1
    n2 = _frob_norm_safe(g2, active)
    s2 = torch.where(active, n2.pow(0.25).clamp_min(1e-18), torch.ones_like(n2))
    n2_x = torch.where(active, n2, torch.ones_like(n2)).to(x.dtype).clamp_min(tiny)

    g2n = g2 / n2_x
    g4 = g2n @ g2n
    n4 = _frob_norm_safe(g4, active)
    s4 = torch.where(active, n4.pow(0.125).clamp_min(1e-18), torch.ones_like(n4))
    n4_x = torch.where(active, n4, torch.ones_like(n4)).to(x.dtype).clamp_min(tiny)

    g4n = g4 / n4_x
    g8 = g4n @ g4n
    n8 = _frob_norm_safe(g8, active)
    s8 = torch.where(active, n8.pow(0.0625).clamp_min(1e-18), torch.ones_like(n8))

    scale = torch.where(active, (s1 * s2 * s4 * s8).clamp_min(1e-18), torch.ones_like(s1)).to(x.dtype)
    return torch.where(active, x / scale, torch.zeros_like(x))


def dyadic_polar_retract(w: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Project matrix `w` onto its closest orthonormal matrix without `torch.linalg.svd`.

    After `_schatten32_real_prescale` places every singular value `sigma` in `(0, 1]`,
    each iteration applies the quintic polynomial `p(s) = (15/8) s - (10/8) s^3 + (3/8) s^5`
    to every singular value simultaneously via matrix multiplies (`1.875, -1.25, 0.375` are
    exact power-of-two binary fractions, executing natively in `BF16`, `FP32`, or `FP64`).
    Five steps snap singular values cubically onto `1.0`, giving `Q @ Q^T = I` (if
    `rows <= cols`) or `Q^T @ Q = I` (if `rows > cols`). (Ch. 13, Thm. 13.1)
    """
    if w.numel() == 0:
        return w
    mat_dt = _polar_matmul_dtype(w.dtype)
    with torch.amp.autocast(device_type=w.device.type, enabled=False):
        x = w.to(mat_dt)
        # Always form the smaller square Gram matrix `min(rows, cols) x min(rows, cols)`.
        transposed = x.shape[-2] > x.shape[-1]
        if transposed:
            x = x.transpose(-2, -1)

        x = _schatten32_real_prescale(x)
        for _ in range(steps):
            gram = x @ x.transpose(-2, -1)
            gram2 = gram @ gram
            x = 1.875 * x + (-1.25 * gram + 0.375 * gram2) @ x

        if transposed:
            x = x.transpose(-2, -1)
    return x.to(w.dtype)


def _frob_norm_complex_safe(
    mat_real: torch.Tensor,
    mat_imag: torch.Tensor,
    active: torch.Tensor,
) -> torch.Tensor:
    """Underflow-safe scalar Frobenius norm `sqrt(||Re||_F^2 + ||Im||_F^2)` in FP32/FP64."""
    red_dt = _reduction_dtype(mat_real.dtype)
    norm_sq = (
        mat_real.to(red_dt).pow(2).sum(dim=(-2, -1), keepdim=True)
        + mat_imag.to(red_dt).pow(2).sum(dim=(-2, -1), keepdim=True)
    )
    return torch.sqrt(torch.where(active, norm_sq.clamp_min(1e-30), torch.ones_like(norm_sq)))


def _complex_gram_square(
    gr: torch.Tensor,
    gi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Square a complex matrix `(gr + i * gi)^2 = (gr^2 - gi^2) + i * (gr @ gi + gi @ gr)`."""
    return gr @ gr - gi @ gi, gr @ gi + gi @ gr


def _schatten32_complex_prescale(
    wr: torch.Tensor,
    wi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Complex counterpart of `_schatten32_real_prescale` using Hermitian Gram `W @ W^H`."""
    tiny = torch.finfo(wr.dtype).tiny
    max_abs = torch.maximum(
        wr.abs().amax(dim=(-2, -1), keepdim=True),
        wi.abs().amax(dim=(-2, -1), keepdim=True),
    )
    active = max_abs > 0.0
    safe_max = torch.where(active, max_abs, torch.ones_like(max_abs))
    wr, wi = wr / safe_max, wi / safe_max

    # Hermitian Gram G_1 = (wr + i*wi) @ (wr^T - i*wi^T).
    gr1 = wr @ wr.transpose(-2, -1) + wi @ wi.transpose(-2, -1)
    gi1 = wi @ wr.transpose(-2, -1) - wr @ wi.transpose(-2, -1)
    n1 = _frob_norm_complex_safe(gr1, gi1, active)
    s1 = torch.where(active, torch.sqrt(n1).clamp_min(1e-18), torch.ones_like(n1))
    s1_x = s1.to(wr.dtype).clamp_min(tiny)

    g1r, g1i = (gr1 / s1_x) / s1_x, (gi1 / s1_x) / s1_x
    g2r, g2i = _complex_gram_square(g1r, g1i)
    n2 = _frob_norm_complex_safe(g2r, g2i, active)
    s2 = torch.where(active, n2.pow(0.25).clamp_min(1e-18), torch.ones_like(n2))

    n2_safe = torch.where(active, n2, torch.ones_like(n2)).to(wr.dtype).clamp_min(tiny)
    g4r, g4i = _complex_gram_square(g2r / n2_safe, g2i / n2_safe)
    n4 = _frob_norm_complex_safe(g4r, g4i, active)
    s4 = torch.where(active, n4.pow(0.125).clamp_min(1e-18), torch.ones_like(n4))

    n4_safe = torch.where(active, n4, torch.ones_like(n4)).to(wr.dtype).clamp_min(tiny)
    g8r, g8i = _complex_gram_square(g4r / n4_safe, g4i / n4_safe)
    n8 = _frob_norm_complex_safe(g8r, g8i, active)
    s8 = torch.where(active, n8.pow(0.0625).clamp_min(1e-18), torch.ones_like(n8))

    scale = torch.where(active, (s1 * s2 * s4 * s8).clamp_min(1e-18), torch.ones_like(s1)).to(wr.dtype)
    wr_out = torch.where(active, wr / scale, torch.zeros_like(wr))
    wi_out = torch.where(active, wi / scale, torch.zeros_like(wi))
    return wr_out, wi_out


def _mini_complex_polar_retract(
    w_real: torch.Tensor,
    w_imag: torch.Tensor,
    steps: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project complex matrix `w_real + i * w_imag` onto unitary rows/columns (`W @ W^H = I` or `W^H @ W = I`)."""
    mat_dt = _polar_matmul_dtype(w_real.dtype)
    with torch.amp.autocast(device_type=w_real.device.type, enabled=False):
        wr = w_real.to(mat_dt)
        wi = w_imag.to(mat_dt)
        # Conjugate-transpose tall matrices so `W @ W^H` uses the smaller dimension.
        transposed = wr.shape[-2] > wr.shape[-1]
        if transposed:
            wr, wi = wr.transpose(-2, -1), -wi.transpose(-2, -1)

        wr, wi = _schatten32_complex_prescale(wr, wi)
        eff_steps = max(steps, 8) if (steps >= 5 and wr.shape[-2] * 5 > wr.shape[-1] * 4) else steps
        for _ in range(eff_steps):
            gr = wr @ wr.transpose(-2, -1) + wi @ wi.transpose(-2, -1)
            gi = wi @ wr.transpose(-2, -1) - wr @ wi.transpose(-2, -1)
            g2r, g2i = _complex_gram_square(gr, gi)
            cr = -1.25 * gr + 0.375 * g2r
            ci = -1.25 * gi + 0.375 * g2i
            wr, wi = 1.875 * wr + (cr @ wr - ci @ wi), 1.875 * wi + (cr @ wi + ci @ wr)

        if transposed:
            wr, wi = wr.transpose(-2, -1), -wi.transpose(-2, -1)
    return wr.to(w_real.dtype), wi.to(w_imag.dtype)
