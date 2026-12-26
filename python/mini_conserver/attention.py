"""Orthogonal linear layers, rotary complex bands, and single-cache Complex-MLA attention.

Shows how `ComplexBandLinear` (`2x2` complex blocks `[[a, -b], [b, a]]`) commutes with
2D `BandedRoPE` rotations so `MiniConserverAttention` needs only one compressed latent KV
cache (`kv_rank`) plus a learnable zero-value attention sink (`b_sink`).
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_conserver.primitives import (
    RMSNorm,
    _make_rope_inv_freq,
    _mini_complex_polar_retract,
    _reduction_dtype,
    _rope_cos_sin_band,
    dyadic_polar_retract,
)


# 1. Orthogonal Linear, Complex Band Linear, and Rotary Embeddings
# -----------------------------------------------------------------------------


class MiniStiefelLinear(nn.Module):
    """Bias-free linear layer with orthonormal rows/columns (`Q @ Q^T = I` or `Q^T @ Q = I`) times `gain`.

    Separating direction (`dyadic_polar_retract(weight)`) from overall scale (`gain`)
    prevents singular-value collapse or explosion across deep/looped layers while keeping
    native low-precision `F.linear` inference once `effective_weight()` is formed. (Ch. 6, Ch. 13)
    """

    def __init__(self, in_features: int, out_features: int, stiefel: bool = True) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.stiefel = bool(stiefel)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gain = nn.Parameter(torch.ones(1))
        nn.init.orthogonal_(self.weight)

    def effective_weight(self) -> torch.Tensor:
        ortho_w = dyadic_polar_retract(self.weight) if self.stiefel else self.weight
        return ortho_w * self.gain  # (out_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.effective_weight().to(x.dtype)
        return F.linear(x, w)  # (..., out_features)


class ComplexBandLinear(nn.Module):
    """Complex-valued block-diagonal linear layer that commutes with 2D `RoPE` rotations.

    Why do we need complex linear weights? In standard Multi-Head Latent Attention (MLA),
    compressing K/V into a low-rank vector `c_t` breaks `RoPE` because a general real
    matrix `W` does not commute with 2D rotations (`W @ RoPE(c_t) =/= RoPE(W @ c_t)`).
    Grouping channels into `(real, imag)` 2D pairs that share a `RoPE` frequency per band
    and restricting `W` to `2x2` rotation-scaling blocks `[[a, -b], [b, a]]` (complex
    multiplication `(x_r + i*x_i)(a + i*b)`) makes the linear map commute with `RoPE`:
    rotating the input before the layer equals rotating the output after the layer. (Ch. 10)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        stiefel: bool = True,
        n_bands: int = 1,
    ) -> None:
        super().__init__()
        if in_features % 2 != 0 or out_features % 2 != 0:
            raise ValueError("ComplexBandLinear requires even in_features and out_features.")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.in_pairs = self.in_features // 2
        self.out_pairs = self.out_features // 2
        if n_bands < 1 or self.in_pairs % n_bands != 0 or self.out_pairs % n_bands != 0:
            raise ValueError("n_bands must divide both in_pairs and out_pairs.")
        self.n_bands = int(n_bands)
        self.b_in = self.in_pairs // self.n_bands
        self.b_out = self.out_pairs // self.n_bands
        self.stiefel = bool(stiefel)

        scale = 1.0 / math.sqrt(2.0 * float(self.b_in))
        param_shape = (
            (self.out_pairs, self.in_pairs)
            if self.n_bands == 1
            else (self.n_bands, self.b_out, self.b_in)
        )
        wr_init, wi_init = _mini_complex_polar_retract(
            torch.randn(*param_shape) * scale,
            torch.randn(*param_shape) * scale,
            steps=6,
        )
        self.w_real = nn.Parameter(wr_init.contiguous())
        self.w_imag = nn.Parameter(wi_init.contiguous())
        self.gain = nn.Parameter(torch.ones(1))

    def _unitary_weights(self, target_dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.stiefel:
            g = self.gain.to(target_dtype)
            return self.w_real.to(target_dtype) * g, self.w_imag.to(target_dtype) * g
        wr, wi = _mini_complex_polar_retract(self.w_real, self.w_imag, steps=5)
        g = self.gain.to(wr.dtype)
        return (wr * g).to(target_dtype), (wi * g).to(target_dtype)

    def _forward_single_band(
        self, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor
    ) -> torch.Tensor:
        """Dense `2x2` real block GEMM (`[[wr, -wi], [wi, wr]]`) in native `x.dtype`."""
        r0 = torch.stack((wr, -wi), dim=-1)
        r1 = torch.stack((wi, wr), dim=-1)
        w_dense = torch.stack((r0, r1), dim=-2).movedim(-3, -2).reshape(
            self.out_features, self.in_features
        )
        return F.linear(x, w_dense)  # (..., out_features)

    def _forward_multiband(
        self, x: torch.Tensor, wr: torch.Tensor, wi: torch.Tensor
    ) -> torch.Tensor:
        """Batched block-diagonal complex multiply across `n_bands` in native `x.dtype`."""
        lead_shape = x.shape[:-1]
        n_tok = max(1, x.numel() // self.in_features)
        x_bmm = (
            x.reshape(n_tok, self.n_bands, self.b_in, 2)
            .permute(1, 0, 2, 3)
            .reshape(self.n_bands, n_tok, 2 * self.b_in)
        )
        # Row-vector `2x2` complex block `[[wr^T, wi^T], [-wi^T, wr^T]]` per band.
        wrt, wit = wr.transpose(1, 2), wi.transpose(1, 2)
        w_bmm = torch.stack(
            (torch.stack((wrt, wit), dim=-1), torch.stack((-wit, wrt), dim=-1)), dim=2
        ).reshape(self.n_bands, 2 * self.b_in, 2 * self.b_out)
        out_bmm = torch.bmm(x_bmm, w_bmm).permute(1, 0, 2)
        return out_bmm.reshape(*lead_shape, self.out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wr, wi = self._unitary_weights(x.dtype)
        if self.n_bands == 1 and wr.ndim == 2:
            return self._forward_single_band(x, wr, wi)
        return self._forward_multiband(x, wr, wi)


def _rotate_2d_pairs(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    inverse: bool = False,
) -> torch.Tensor:
    """Apply 2D rotation `+theta` (or `-theta` when `inverse=True`) to interleaved pairs."""
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)  # (..., n_pairs, 2)
    x_even, x_odd = pairs[..., 0], pairs[..., 1]
    if inverse:
        y_even = cos * x_even + sin * x_odd
        y_odd = -sin * x_even + cos * x_odd
    else:
        y_even = cos * x_even - sin * x_odd
        y_odd = sin * x_even + cos * x_odd
    return torch.stack((y_even, y_odd), dim=-1).flatten(-2)


class BandedRoPE(nn.Module):
    """Rotary position embedding with `FP64` angle wrapping and shared-frequency bands.

    Two practical upgrades over textbook `RoPE`:
    1. Long-context precision: in float32, raw phases `pos * inv_freq` lose mantissa bits
       at large token indices before `cos`/`sin` are called. Computing `pos * inv_freq`
       and wrapping into `[-pi, pi]` in float64 preserves angular precision at long horizons,
       before casting `(cos, sin)` directly to `x.dtype` for native rotation.
    2. Shared-frequency bands (`n_bands`): all 2D pairs inside the same band rotate by the
       same angle `theta_band`, allowing `ComplexBandLinear` to mix channels freely within
       each band while still commuting with `RoPE`. (Ch. 10, Ch. 18)
    """

    def __init__(self, rot_dim: int, base: float = 10000.0, n_bands: Optional[int] = None) -> None:
        super().__init__()
        if rot_dim < 0 or rot_dim % 2 != 0:
            raise ValueError("rot_dim must be a non-negative even integer.")
        self.rot_dim = int(rot_dim)
        self.n_pairs = self.rot_dim // 2
        self.n_bands = self.n_pairs if n_bands is None else int(n_bands)
        if self.n_pairs > 0 and (self.n_bands < 1 or self.n_pairs % self.n_bands != 0):
            raise ValueError("n_bands must be >= 1 and divide rot_dim // 2.")
        inv_freq = _make_rope_inv_freq(self.n_pairs, self.n_bands, base)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin_band(
        self, coords: torch.Tensor, out_dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` per frequency band of shape `(B, T, n_bands)` in `out_dtype`."""
        return _rope_cos_sin_band(coords, self.inv_freq, self.n_pairs, self.n_bands, out_dtype)

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        cos_b, sin_b = self.cos_sin_band(coords, x.dtype)  # (B, T, n_bands)
        pairs_per_b = max(1, (x.shape[-1] // 2) // max(1, self.n_bands))
        cos_t = cos_b.repeat_interleave(pairs_per_b, dim=-1)  # (B, T, n_pairs)
        sin_t = sin_b.repeat_interleave(pairs_per_b, dim=-1)
        if x.ndim == 4:
            cos_t = cos_t.unsqueeze(1)  # (B, 1, T, n_pairs) broadcast over heads
            sin_t = sin_t.unsqueeze(1)
        return _rotate_2d_pairs(x, cos_t, sin_t)


# -----------------------------------------------------------------------------
# 2. Single-Cache Complex-MLA Attention & Zero-Value Attention Sink
# -----------------------------------------------------------------------------


class MiniConserverAttention(nn.Module):
    """Multi-Head Latent Attention (`Complex-MLA`) with a learnable zero-value sink.

    Compared to standard Multi-Head Attention (`nanoGPT`), two ideas work together here:
    1. Single-cache latent K/V compression (`kv_rank << n_heads * head_dim`):
       Token `x_t` is compressed into one low-rank vector `c_raw` of width `kv_rank`.
       Rotating `c_raw` by `+theta(t)` produces `c_tilde_rot`, the *only* vector cached
       during streaming inference. Because `k_up_rot` is a `ComplexBandLinear`, applying
       `k_up_rot(c_tilde_rot)` directly yields position-rotated keys, while rotating
       `c_tilde_rot` back by `-theta(t)` recovers the unrotated latent for non-positional
       keys `k_up_nope` and values `v_up`.
    2. Zero-value attention sink (`b_sink`):
       Standard softmax forces weights to sum to 1 even when no past token is relevant,
       causing heads to dump junk mass onto token 0. Appending one extra column `b_sink`
       per head whose value vector is implicitly `0` lets heads absorb unused probability
       `p_sink` cleanly (`output = probs[:, :, :, :T] @ V + p_sink * 0`). (Ch. 10)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_rank: int,
        rot_dim: int,
        post_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads} >= 1.")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.rot_dim = min(int(rot_dim), self.head_dim)
        if self.rot_dim % 2 != 0:
            self.rot_dim -= 1
        self.nope_dim = self.head_dim - self.rot_dim
        self.kv_rank = int(kv_rank)
        if self.kv_rank < 1 or (self.rot_dim > 0 and self.kv_rank < 2):
            raise ValueError(f"kv_rank={kv_rank} must be >= 2 when rot_dim > 0 (and >= 1 otherwise).")

        self.kv_down = MiniStiefelLinear(d_model, kv_rank)
        self.register_module("kv_down_rot", None)  # Single-cache MLA needs no extra k_rope cache
        self.q_nope = (
            MiniStiefelLinear(d_model, n_heads * self.nope_dim) if self.nope_dim > 0 else None
        )
        self.k_up_nope = (
            MiniStiefelLinear(kv_rank, n_heads * self.nope_dim) if self.nope_dim > 0 else None
        )

        if self.rot_dim > 0:
            self.rot_kv_dim = (self.kv_rank // 2) * 2
            eff_bands = max(
                1,
                math.gcd(math.gcd(d_model // 2, self.rot_dim // 2), self.rot_kv_dim // 2),
            )
            self._rot_bands = eff_bands
            self.q_rot = ComplexBandLinear(d_model, n_heads * self.rot_dim, n_bands=eff_bands)
            self.k_up_rot = ComplexBandLinear(
                self.rot_kv_dim, n_heads * self.rot_dim, n_bands=eff_bands
            )
            self.rope = BandedRoPE(self.rot_dim, n_bands=eff_bands)
        else:
            self.rot_kv_dim = 0
            self._rot_bands = 1
            self.q_rot = None
            self.k_up_rot = None
            self.rope = None

        self.v_up = MiniStiefelLinear(kv_rank, n_heads * self.head_dim)
        self.o_proj = MiniStiefelLinear(n_heads * self.head_dim, d_model)
        self.o_proj.gain.data.fill_(post_scale)
        self.b_sink = nn.Parameter(torch.zeros(n_heads))

    @property
    def kv_down_nope(self) -> MiniStiefelLinear:
        return self.kv_down

    def _unpack_band_to_head(self, raw: torch.Tensor, bsz: int, seq_len: int) -> torch.Tensor:
        """Reshape multiband complex output `(B, T, H * rot_dim)` into `(B, H, T, rot_dim)`."""
        nb = max(1, int(self._rot_bands))
        band_rot = self.rot_dim // nb
        return (
            raw.view(bsz, seq_len, nb, self.n_heads, band_rot)
            .permute(0, 3, 1, 2, 4)
            .reshape(bsz, self.n_heads, seq_len, self.rot_dim)
        )

    def _project_rotary_branch(
        self,
        x: torch.Tensor,
        c_raw: torch.Tensor,
        coords: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Run the single-cache rotary latent round-trip in `x.dtype` and build `(c_for_nv, q_rot, k_rot)`."""
        if self.rot_dim <= 0 or self.q_rot is None or self.k_up_rot is None or self.rope is None:
            return c_raw, None, None

        bsz, seq_len, _ = x.shape
        cos_b, sin_b = self.rope.cos_sin_band(coords, x.dtype)  # (B, T, n_bands)
        pairs_kv = max(1, (self.rot_kv_dim // 2) // max(1, self._rot_bands))
        cos_kv = cos_b.repeat_interleave(pairs_kv, dim=-1)  # (B, T, rot_kv_dim // 2)
        sin_kv = sin_b.repeat_interleave(pairs_kv, dim=-1)

        # Rotate into cached latent `c_tilde_rot`, then unrotate to match streaming KV decode.
        c_rot_in = c_raw[..., : self.rot_kv_dim]
        c_tilde_rot = _rotate_2d_pairs(c_rot_in, cos_kv, sin_kv, inverse=False)
        c_unrot_rot = _rotate_2d_pairs(c_tilde_rot, cos_kv, sin_kv, inverse=True)
        c_for_nv = (
            c_unrot_rot
            if self.rot_kv_dim == self.kv_rank
            else torch.cat((c_unrot_rot, c_raw[..., self.rot_kv_dim :]), dim=-1)
        )

        k_rot = self._unpack_band_to_head(self.k_up_rot(c_tilde_rot), bsz, seq_len)
        q_rot = self._unpack_band_to_head(self.q_rot(x), bsz, seq_len)
        q_rot = self.rope(q_rot, coords)  # (B, H, T, rot_dim)
        return c_for_nv, q_rot, k_rot

    def _project_qkv(
        self, x: torch.Tensor, coords: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compress `x` into latent K/V and assemble `(Q, K, V)` of shape `(B, H, T, D_h)` in `x.dtype`."""
        bsz, seq_len, _ = x.shape
        c_raw = self.kv_down(x)  # (B, T, kv_rank)
        c_for_nv, q_rot, k_rot = self._project_rotary_branch(x, c_raw, coords)

        q_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        if self.nope_dim > 0 and self.q_nope is not None and self.k_up_nope is not None:
            q_nope = self.q_nope(x).view(bsz, seq_len, self.n_heads, self.nope_dim).transpose(1, 2)
            k_nope = self.k_up_nope(c_for_nv).view(bsz, seq_len, self.n_heads, self.nope_dim).transpose(1, 2)
            q_parts.append(q_nope)
            k_parts.append(k_nope)
        if q_rot is not None and k_rot is not None:
            q_parts.append(q_rot)
            k_parts.append(k_rot)

        q = torch.cat(q_parts, dim=-1) if len(q_parts) > 1 else q_parts[0]  # (B, H, T, head_dim)
        k = torch.cat(k_parts, dim=-1) if len(k_parts) > 1 else k_parts[0]  # (B, H, T, head_dim)
        v = self.v_up(c_for_nv).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        return q, k, v

    def _compute_attention_scores(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        log_vol: torch.Tensor,
        valid_mask: torch.Tensor,
        is_causal: bool,
        red_dt: torch.dtype,
    ) -> torch.Tensor:
        """Run `Q @ K^T` in native `q.dtype`, then promote scalar scores to `red_dt` for softmax."""
        seq_len = q.shape[-2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        raw_dots = q @ k.transpose(-2, -1)  # (B, H, T, T) in native BF16/FP16/FP32/FP64
        scores = raw_dots.to(red_dt) * scale

        # Adding `log_vol` weights each key token proportionally to `exp(log_vol)` after softmax.
        lv_safe = torch.where(valid_mask, log_vol.to(red_dt), torch.zeros_like(log_vol, dtype=red_dt))
        scores = scores + lv_safe.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(~valid_mask.unsqueeze(1).unsqueeze(2), float("-inf"))
        if is_causal:
            causal_mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device).triu(1)
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        return scores

    def _attend_with_zero_sink(
        self,
        scores: torch.Tensor,
        v: torch.Tensor,
        red_dt: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Softmax in `red_dt` over `(T context keys + 1 sink)`, then `P @ V` in native `v.dtype`."""
        bsz, _, seq_len, _ = scores.shape
        sink_col = self.b_sink.to(red_dt).view(1, self.n_heads, 1, 1).expand(bsz, -1, seq_len, 1)
        probs_with_sink = F.softmax(torch.cat((scores, sink_col), dim=-1), dim=-1)  # (B, H, T, T+1)
        probs_ctx = probs_with_sink[..., :-1].to(v.dtype)  # (B, H, T, T)
        p_sink = probs_with_sink[..., -1].to(torch.float32)  # (B, H, T)
        context = probs_ctx @ v  # (B, H, T, head_dim) in native BF16/FP16/FP32/FP64
        return context, p_sink

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        log_vol: torch.Tensor,
        valid_mask: torch.Tensor,
        is_causal: bool = True,
        return_p_sink: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        red_dt = _reduction_dtype(x.dtype)
        q, k, v = self._project_qkv(x, coords)
        scores = self._compute_attention_scores(q, k, log_vol, valid_mask, is_causal, red_dt)
        context, p_sink = self._attend_with_zero_sink(scores, v, red_dt)
        merged = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)  # (B, T, D)
        out = self.o_proj(merged)  # (B, T, D)
        if return_p_sink:
            return out, p_sink
        return out
