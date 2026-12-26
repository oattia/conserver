"""Hardware-aligned attention, highway, MoE, tiled cross-entropy, and quantized linear ports.

Monograph & Lean 4 Alignment:
- `Conserver/Part3BlockInternals/Ch10C_AttentionSinksSWAAndLongContext.lean`
  (`flash_attn_zero_value_sink`)
- `Conserver/Part5Continuum/Ch13B_MemoryQuadtreeAndComputeTransistor.lean`
  (`mixed_precision_neumann_refinement_and_zero_rounding_sdpa_sink_scale`)
- `Conserver/Part7SiliconAndClassical/Ch18_HardwareAndNumericCoDesign.lean`
  (`SpherINTLinear`, `MXFP8Linear`, `bi_orthogonal_square_tile_scale_commutes_with_forward_and_adjoint_transpose`)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.linear_and_gates import (
    ConserverLinear,
    apply_hadamard_with_tiles,
    bounded_parity_glu,
    fast_block_walsh_hadamard,
)
from conserver.orthogonal_retraction import (
    is_fp64_dtype,
    promote_at_least_fp32,
    scalar_accum_dtype,
    scalar_logsumexp,
)
from conserver.kernels.triton_flash_sink import TritonFlashZeroValueSinkFn, can_run_triton_flash_sink
from conserver.kernels.triton_hadamard import TritonBMPGLUHadamardFn, can_run_triton_hadamard
from conserver.kernels.triton_ops import HAS_TRITON, TritonCompactPISplitFn, TritonSplitBMPGLUFn


def compute_covariant_abstain_logit(
    vocab_logits: torch.Tensor,
    p_sink: torch.Tensor,
    abstain_bias: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Computes shift-covariant `(V + 1)` `<IDK>` abstention logit (`Ch09`, Rosetta §5.1).

    Evaluates `idk_logit = logsumexp(vocab_logits) + log(p_sink / (1 - p_sink)) + abstain_bias`
    in `>= FP32` with explicit `FP32`/`FP64` clamping on `1 - p_sink` so `BF16` `p_sink -> 1.0`
    never triggers `log(1 / 0)` `NaN`, and shifting `vocab_logits -> vocab_logits + c` shifts
    `idk_logit -> idk_logit + c` identically.
    """
    acc_dt = scalar_accum_dtype(vocab_logits.dtype)
    lse = scalar_logsumexp(vocab_logits, dim=-1, keepdim=True)
    ps = p_sink.to(acc_dt)
    if ps.ndim == vocab_logits.ndim - 1:
        ps = ps.unsqueeze(-1)
    ps_clamped = ps.clamp(min=eps, max=1.0 - eps)
    one_minus_ps = (1.0 - ps_clamped).clamp_min(eps)
    log_odds = torch.log(ps_clamped / one_minus_ps)
    idk = lse + log_odds + abstain_bias.to(acc_dt)
    return idk.to(vocab_logits.dtype)


def flash_attn_zero_value_sink(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_sink: torch.Tensor,
    log_vol: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    is_causal: bool = True,
    scale: float | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`O(T)` FlashAttention / SDPA execution of measure-weighted zero-value sink attention (`Ch10C`, `Ch11A`).

    Dispatches to `TritonFlashZeroValueSinkFn` (zero-padding online-softmax SRAM kernel) on CUDA
    `BF16`/`FP16`/`FP32` inputs when `1 <= d_k, d_v <= 256` and head counts match. Otherwise falls
    back to the `Fin d_k + Fin 2` coordinate-lifting identity (Rosetta §5.2) via
    `F.scaled_dot_product_attention`:
    - Channel `0` of auxiliary `Q/K` tail encodes Helmholtz sink `b_sink`:
      `q_tail_0 = b_sink / scale`, `k_sink_tail_0 = 1`, `k_ctx_tail_0 = 0`.
    - Channel `1` of auxiliary `Q/K` tail encodes multimodal `log_vol` & `valid_mask` when present:
      `q_tail_1 = 1 / scale`, `k_sink_tail_1 = 0`, `k_ctx_tail_1 = log_vol` on valid keys and a
      finite underflow floor on invalid keys (avoiding `0 * (-inf) = NaN` on causal padding).
    - Pads `Q`, `K`, and `V` (with a `1` sink-mass indicator at `(row=0, col=d_v)`) to a common
      `target_dim = max(d_k + aux_qk_needed, d_v + 1)` (rounded up to a multiple of `8` on CUDA
      SDPA backends).
    """
    bsz, n_heads, t_q, d_k = q.shape
    t_k = k.shape[2]
    d_v = v.shape[-1]
    if is_causal and t_q != t_k:
        raise ValueError(f"Causal flash_attn_zero_value_sink requires Tq == Tk, got {t_q} vs {t_k}.")
    eff_scale = (1.0 / math.sqrt(float(d_k))) if scale is None else float(scale)
    if not (
        d_k > 64
        and log_vol is None
        and valid_mask is None
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
    ) and can_run_triton_flash_sink(q, k, v, b_sink, log_vol, valid_mask):
        return TritonFlashZeroValueSinkFn.apply(
            q, k, v, b_sink, log_vol, valid_mask, is_causal, eff_scale
        )
    acc_dt = scalar_accum_dtype(q.dtype)

    if valid_mask is not None:
        vm_4d = valid_mask.unsqueeze(1).unsqueeze(-1) if valid_mask.ndim == 2 else valid_mask.unsqueeze(-1)
        k_clean = torch.where(vm_4d, k, torch.zeros_like(k))
        v_clean = torch.where(vm_4d, v, torch.zeros_like(v))
    else:
        k_clean, v_clean = k, v

    has_measure_or_mask = (log_vol is not None) or (valid_mask is not None)
    aux_qk_needed = 2 if has_measure_or_mask else 1
    base_aug_dim = max(d_k + aux_qk_needed, d_v + 1)
    target_dim = base_aug_dim + ((8 - (base_aug_dim % 8)) % 8) if q.is_cuda else base_aug_dim
    aux_qk_width = target_dim - d_k

    b_scaled = (b_sink.to(acc_dt) / eff_scale).to(q.dtype)
    if b_scaled.ndim == 1:
        b_scaled = b_scaled.view(1, -1, 1, 1)
    while b_scaled.ndim < 4:
        b_scaled = b_scaled.unsqueeze(-1)
    q_tail_parts = [b_scaled.expand(bsz, n_heads, t_q, 1)]
    if has_measure_or_mask:
        q_tail_parts.append(
            torch.full((bsz, n_heads, t_q, 1), 1.0 / eff_scale, dtype=q.dtype, device=q.device)
        )
    extra_q_zeros = aux_qk_width - len(q_tail_parts)
    if extra_q_zeros > 0:
        q_tail_parts.append(q.new_zeros(bsz, n_heads, t_q, extra_q_zeros))
    q_aug = torch.cat((q, *q_tail_parts), dim=-1)

    k_all = F.pad(k_clean, (0, aux_qk_width, 1, 0))
    k_all[:, :, 0, d_k] = 1.0
    if has_measure_or_mask:
        if log_vol is None:
            lv_f = torch.zeros(bsz, 1, t_k, dtype=acc_dt, device=q.device)
        else:
            lv_f = log_vol.to(acc_dt)
            if lv_f.ndim == 2:
                lv_f = lv_f.unsqueeze(1)
            elif lv_f.ndim == 4:
                lv_f = lv_f.squeeze(-2)
        if valid_mask is not None:
            mask_floor = -256.0 if q.dtype == torch.float16 else -1.0e20
            vm_3d = valid_mask.unsqueeze(1) if valid_mask.ndim == 2 else valid_mask
            lv_f = torch.where(vm_3d, lv_f, torch.full_like(lv_f, mask_floor))
        k_all[:, :, 1:, d_k + 1] = lv_f.to(k.dtype).expand(bsz, n_heads, t_k)

    aux_v_width = target_dim - d_v
    v_all = F.pad(v_clean, (0, aux_v_width, 1, 0))
    v_all[:, :, 0, d_v] = 1.0

    def _run_sdpa(qa: torch.Tensor, ka: torch.Tensor, va: torch.Tensor, causal: bool) -> torch.Tensor:
        if qa.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel

            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                return F.scaled_dot_product_attention(
                    qa, ka, va, attn_mask=None, dropout_p=0.0, is_causal=causal, scale=eff_scale
                )
        return F.scaled_dot_product_attention(
            qa, ka, va, attn_mask=None, dropout_p=0.0, is_causal=causal, scale=eff_scale
        )

    if is_causal:
        q_all = F.pad(q_aug, (0, 0, 1, 0))
        out_all = _run_sdpa(q_all, k_all, v_all, True)
        out_valid = out_all[:, :, 1:, :]
    else:
        out_valid = _run_sdpa(q_aug, k_all, v_all, False)

    out = out_valid[..., :d_v]
    p_sink = out_valid[..., d_v].to(torch.float32)
    return out, p_sink


def _compact_pisplit_stats(
    h: torch.Tensor, u: torch.Tensor, mu: float, tau: float, eps: float
) -> Tuple[torch.Tensor, ...]:
    hf = promote_at_least_fp32(h)
    uf = u.to(hf.dtype)
    h_sq = hf.pow(2).sum(dim=-1, keepdim=True)
    active = h_sq > (0.0 if is_fp64_dtype(hf.dtype) else eps)
    safe_h_sq = torch.where(active, h_sq, torch.ones_like(h_sq))
    c1 = (hf * uf).sum(dim=-1, keepdim=True) / safe_h_sq
    v1 = uf - c1 * hf
    c2 = (hf * v1).sum(dim=-1, keepdim=True) / safe_h_sq
    u_perp = v1 - c2 * hf
    c = c1 + c2
    u_sq = uf.pow(2).sum(dim=-1, keepdim=True)
    mu_eff = mu / (1.0 + (u_sq / safe_h_sq) / (tau * tau))
    return hf, uf, active, safe_h_sq, c, u_perp, u_sq, mu_eff


class _FusedCompactPISplitFn(torch.autograd.Function):
    """Memory-compact custom autograd `PI-Split` saving only `(h, u)` without intermediate graphs (`Ch05C`)."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,
        u: torch.Tensor,
        mu: float,
        tau: float,
        eps: float,
    ) -> torch.Tensor:
        ctx.mu = float(mu)
        ctx.u_dtype = u.dtype
        if ctx.mu <= 0.0:
            return h + u.to(h.dtype)
        ctx.save_for_backward(h, u)
        ctx.tau = float(tau)
        ctx.eps = float(eps)
        hf, uf, active, _, c, u_perp, _, mu_eff = _compact_pisplit_stats(h, u, ctx.mu, ctx.tau, ctx.eps)
        combined = hf + (1.0 - mu_eff) * (c * hf) + u_perp
        return torch.where(active, combined, hf + uf).to(h.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.mu <= 0.0:
            return grad_out, grad_out.to(ctx.u_dtype), None, None, None
        h, u = ctx.saved_tensors
        mu = ctx.mu
        tau = ctx.tau
        hf, uf, active, safe_h_sq, c, _, u_sq, mu_eff = _compact_pisplit_stats(
            h, u, mu, tau, ctx.eps
        )
        gf = grad_out.to(hf.dtype)

        inv_tau2_h2 = 1.0 / ((tau * tau) * safe_h_sq)
        a = mu_eff * c
        s = (hf * gf).sum(dim=-1, keepdim=True)

        mu_over_h2 = mu_eff / safe_h_sq
        k_r = (2.0 * c * mu_eff * mu_eff / mu) * inv_tau2_h2
        gu_act = gf - s * (mu_over_h2 * hf - k_r * uf)
        gh_act = (1.0 - a) * gf - s * (
            mu_over_h2 * uf + ((-2.0 * c * mu_over_h2) + k_r * (u_sq / safe_h_sq)) * hf
        )

        gh = torch.where(active, gh_act, gf).to(h.dtype)
        gu = torch.where(active, gu_act, gf).to(u.dtype)
        return gh, gu, None, None, None


def fused_compact_pisplit(
    h: torch.Tensor,
    u: torch.Tensor,
    mu: float = 0.5,
    tau: float = 2.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Evaluates `apply_tangent_pisplit` with compact activation storage (`FP32` math)."""
    if (
        HAS_TRITON
        and h.is_cuda
        and u.is_cuda
        and h.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and u.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and h.shape == u.shape
        and 1 <= h.shape[-1] <= 8192
    ):
        return TritonCompactPISplitFn.apply(h, u, mu, tau, eps)
    return _FusedCompactPISplitFn.apply(h, u, mu, tau, eps)


def hadamard_transform_pow2(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Alias for `fast_block_walsh_hadamard` used by `SpherINTLinear` and `MXFP8Linear`."""
    return fast_block_walsh_hadamard(x, block_size=block_size)


def _bf16_ceil_block_scale(safe_amax: torch.Tensor, q_max: float) -> torch.Tensor:
    """Computes `Ch18` 16-bit (`BF16`) shared block scale rounded upward by <= 1 BF16 ULP."""
    raw_scale = safe_amax / float(q_max)
    scale_bf16 = raw_scale.to(torch.bfloat16)
    scale_f32 = scale_bf16.to(torch.float32)
    needs_up = scale_f32 < raw_scale
    _, exp = torch.frexp(scale_f32)
    ulp_bf16 = torch.ldexp(torch.ones_like(scale_f32), exp - 8).clamp_min(2.0**-133)
    bumped_bf16 = (scale_f32 + ulp_bf16).to(torch.bfloat16)
    return torch.where(needs_up, bumped_bf16, scale_bf16).to(torch.float32)


def _cast_fp16_safe(q: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    if out_dtype == torch.float16:
        return q.clamp(-65504.0, 65504.0).to(out_dtype)
    return q.to(out_dtype)


def _quantize_spherint_tensor(
    x: torch.Tensor,
    q_max: float,
    tile_2d: bool,
    block_size: int,
) -> torch.Tensor:
    orig_shape = x.shape
    if tile_2d and x.ndim == 2 and orig_shape[0] % block_size == 0 and orig_shape[1] % block_size == 0:
        xb = x.reshape(orig_shape[0] // block_size, block_size, orig_shape[1] // block_size, block_size)
        reduce_dim: int | Tuple[int, int] = (1, 3)
    elif orig_shape[-1] % block_size == 0:
        xb = x.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
        reduce_dim = -1
    else:
        xb = x
        reduce_dim = -1
    xf = xb.float()
    amax = xf.abs().amax(dim=reduce_dim, keepdim=True)
    has_nz = amax > 0.0
    sc = _bf16_ceil_block_scale(torch.where(has_nz, amax, torch.ones_like(amax)), q_max)
    q = torch.clamp(torch.round(xf / sc), -q_max, q_max) * sc
    return _cast_fp16_safe(torch.where(has_nz, q, torch.zeros_like(q)), x.dtype).reshape(orig_shape)


class _STEQuantizeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, q_max: float, tile_2d: bool, block_size: int) -> torch.Tensor:
        return _quantize_spherint_tensor(x, q_max, tile_2d, block_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None, None


class _SpherINTMatmulFn(torch.autograd.Function):
    """Simulated bi-orthogonal `SpherINT` STE GEMM over dequantized floating-point tiles (`Ch18`)."""

    @staticmethod
    def forward(
        ctx,
        x_rot: torch.Tensor,
        w_rot: torch.Tensor,
        q_max: float,
        square_tiles: bool,
        block_size: int,
        prequantized_w: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        xq = _quantize_spherint_tensor(x_rot, q_max, False, block_size)
        wq = (
            prequantized_w
            if prequantized_w is not None
            else _quantize_spherint_tensor(w_rot, q_max, square_tiles, block_size)
        )
        ctx.save_for_backward(xq, wq)
        ctx.q_max = float(q_max)
        ctx.block_size = int(block_size)
        return F.linear(xq, wq)

    @staticmethod
    def backward(ctx, grad_y_rot: torch.Tensor):
        xq, wq = ctx.saved_tensors
        gq = _quantize_spherint_tensor(grad_y_rot, ctx.q_max, False, ctx.block_size)
        grad_x_rot = gq.to(wq.dtype) @ wq
        gq_2d = gq.reshape(-1, gq.shape[-1]).to(torch.float32)
        xq_2d = xq.reshape(-1, xq.shape[-1]).to(torch.float32)
        grad_w_rot = (gq_2d.t() @ xq_2d).to(wq.dtype)
        return grad_x_rot.to(xq.dtype), grad_w_rot, None, None, None, None


class SpherINTLinear(nn.Module):
    """2-sided Hadamard `B=32` `SpherINT` simulated square-tile quantized linear port (`Ch18`).

    Applies block Walsh-Hadamard crest-factor flattening on both input (`H_in`) and output (`H_out`)
    ports so `B x B` square weight tiles flatten both row and column outliers. Simulates symmetric
    signed integer block quantization on `[-q_max, +q_max]` with `q_max = 2^(bits - 1) - 1`
    (`[-7, 7]` for `4`-bit excluding `-8`, `[-127, 127]` for `8`-bit, `[-16383, 16383]` for `15`-bit)
    and a `16`-bit (`BF16`) ceiling-rounded shared block scale: forward activations, `B x B` weight
    tiles, and backward costates are fake-quantized (quantized and dequantized to `BF16`/`FP32`) via
    STE before calling `F.linear` (rather than bit-packed integer storage or hardware INT4/INT8
    Tensor Core MACs). In `eval()` mode, caches the dequantized floating-point weight tiles to avoid
    recomputing the 2-sided Hadamard rotation and quantize-dequantize pass, and supports
    `tile_sleep_()` for zeroing low-norm `B x B` weight blocks.
    """

    def __init__(
        self,
        base_linear: ConserverLinear | nn.Linear,
        bits: int = 8,
        block_size: int = 32,
        square_weight_tiles: bool = True,
    ) -> None:
        super().__init__()
        if bits not in (4, 8, 15):
            raise ValueError(f"SpherINTLinear bits must be 4, 8, or 15, got {bits}.")
        if not isinstance(base_linear, (ConserverLinear, nn.Linear)):
            raise TypeError(
                f"SpherINTLinear expects ConserverLinear or nn.Linear, got {type(base_linear).__name__}."
            )
        self.base = base_linear
        self.bits = int(bits)
        self.q_max = float((1 << (self.bits - 1)) - 1)
        self.block_size = int(block_size)
        self.square_weight_tiles = bool(square_weight_tiles)
        self._eval_wq_cache: Optional[torch.Tensor] = None
        self._eval_wq_dtype: Optional[torch.dtype] = None
        self._eval_wq_ver: Tuple[int, ...] = ()

    @property
    def in_features(self) -> int:
        return int(self.base.in_features)

    @property
    def out_features(self) -> int:
        return int(self.base.out_features)

    def _base_param_versions(self) -> Tuple[int, ...]:
        if isinstance(self.base, ConserverLinear):
            return self.base._param_versions()
        return (int(self.base.weight._version),)

    def invalidate_cache(self) -> None:
        self._eval_wq_cache = None
        self._eval_wq_dtype = None
        self._eval_wq_ver = ()

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        self.invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def train(self, mode: bool = True) -> "SpherINTLinear":
        super().train(mode)
        if mode:
            self.invalidate_cache()
        return self

    def _pow2_block(self) -> bool:
        return self.block_size >= 2 and (self.block_size & (self.block_size - 1)) == 0

    def _rotate_weight_2sided(
        self,
        w_eff: torch.Tensor,
        use_had_in: bool,
        use_had_out: bool,
    ) -> torch.Tensor:
        w_rot = fast_block_walsh_hadamard(w_eff, block_size=self.block_size) if use_had_in else w_eff
        if use_had_out:
            w_rot = fast_block_walsh_hadamard(
                w_rot.transpose(0, 1), block_size=self.block_size
            ).transpose(0, 1)
        return w_rot

    def _rotated_base_weight(
        self, work_dt: torch.dtype, use_had_in: bool, use_had_out: bool
    ) -> torch.Tensor:
        if isinstance(self.base, ConserverLinear):
            w_eff = self.base.effective_weight(include_hadamard=True).to(work_dt)
        else:
            w_eff = self.base.weight.to(work_dt)
        return self._rotate_weight_2sided(w_eff, use_had_in, use_had_out)

    @torch.no_grad()
    def tile_sleep_(self, tol: float = 1e-3) -> int:
        """Zeroes `B x B` blocks of `base.weight` in place whose Frobenius norm satisfies `||W_{I,J}||_F <= tol * sqrt(B)` (`Ch18`)."""
        if not hasattr(self.base, "weight") or self.base.weight.ndim != 2:
            return 0
        w = self.base.weight
        rows, cols = w.shape
        bs = self.block_size
        if rows % bs != 0 or cols % bs != 0:
            return 0
        tiled = w.view(rows // bs, bs, cols // bs, bs)
        tile_frob = tiled.float().pow(2).sum(dim=(1, 3)).sqrt()
        sleep_mask = tile_frob <= float(tol) * math.sqrt(float(bs))
        slept_count = int(sleep_mask.to(torch.int64).sum().item())
        if slept_count > 0:
            keep = (~sleep_mask).unsqueeze(1).unsqueeze(3).to(w.dtype)
            w.copy_((tiled * keep).reshape_as(w))
            if hasattr(self.base, "invalidate_cache"):
                self.base.invalidate_cache()
            self.invalidate_cache()
        return slept_count

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pow2_b = self._pow2_block()
        use_had_in = pow2_b and (x.shape[-1] % self.block_size == 0)
        use_had_out = pow2_b and (self.base.out_features % self.block_size == 0)
        work_dt = torch.float32 if x.dtype == torch.float16 else x.dtype
        x_work = x.to(work_dt)
        x_rot = fast_block_walsh_hadamard(x_work, block_size=self.block_size) if use_had_in else x_work

        pre_wq: Optional[torch.Tensor] = None
        eval_no_grad = False
        if not self.training:
            cur_ver = self._base_param_versions()
            if (
                self._eval_wq_cache is None
                or self._eval_wq_dtype != work_dt
                or self._eval_wq_cache.device != x.device
                or self._eval_wq_ver != cur_ver
            ):
                with torch.no_grad():
                    w_rot = self._rotated_base_weight(work_dt, use_had_in, use_had_out)
                    self._eval_wq_cache = _quantize_spherint_tensor(
                        w_rot, self.q_max, self.square_weight_tiles, self.block_size
                    )
                    self._eval_wq_dtype = work_dt
                    self._eval_wq_ver = cur_ver
            pre_wq = self._eval_wq_cache
            eval_no_grad = not (
                torch.is_grad_enabled()
                and (x_rot.requires_grad or any(p.requires_grad for p in self.base.parameters()))
            )

        if eval_no_grad and pre_wq is not None:
            y_rot = F.linear(
                _quantize_spherint_tensor(x_rot, self.q_max, False, self.block_size), pre_wq
            )
        else:
            w_rot = self._rotated_base_weight(work_dt, use_had_in, use_had_out)
            y_rot = _SpherINTMatmulFn.apply(
                x_rot, w_rot, self.q_max, self.square_weight_tiles, self.block_size, pre_wq
            )

        out = fast_block_walsh_hadamard(y_rot, block_size=self.block_size) if use_had_out else y_rot
        if isinstance(self.base, nn.Linear) and self.base.bias is not None:
            out = out + self.base.bias.to(out.dtype)
        return _cast_fp16_safe(out, x.dtype) if x.dtype == torch.float16 else out


def quantize_per_head_kv_hadamard_int4(
    kv: torch.Tensor,
    *,
    head_dim: int = 128,
    scale_block_size: int = 32,
) -> torch.Tensor:
    """Per-head `1 x head_dim` orthogonal Walsh-Hadamard + symmetric `1x32` `INT4` (`[-7, 7]`) KV fake-quantizer (`Ch10B`, `Ch18`)."""
    orig_dt = kv.dtype
    orig_shape = kv.shape
    dim = orig_shape[-1]
    had_b = int(head_dim)
    if had_b >= 2 and (had_b & (had_b - 1)) == 0 and dim % had_b == 0:
        rotated = fast_block_walsh_hadamard(kv.to(torch.float32), block_size=had_b)
    else:
        rotated = kv.to(torch.float32)
    grp_b = min(int(scale_block_size), dim & -dim) if dim > 0 else 1
    grouped = rotated.reshape(*orig_shape[:-1], dim // grp_b, grp_b)
    amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 7.0).to(torch.float16)
    q_int8 = torch.clamp(torch.round(grouped / scale.to(torch.float32)), -7.0, 7.0).to(torch.int8)
    deq = (q_int8.to(torch.float32) * scale.to(torch.float32)).reshape(orig_shape)
    if had_b >= 2 and (had_b & (had_b - 1)) == 0 and dim % had_b == 0:
        restored = fast_block_walsh_hadamard(deq, block_size=had_b)
    else:
        restored = deq
    return restored.to(orig_dt)


@torch.no_grad()
def apply_spherint_ptq_(
    model: nn.Module,
    *,
    bits: int = 4,
    block_size: int = 32,
    square_weight_tiles: bool = False,
    skip_names: Tuple[str, ...] = ("lm_head", "embed_tokens", "wte", "wpe", "token_ingress"),
) -> int:
    """Replaces eligible `nn.Linear` and `ConserverLinear` submodules in place with zero-calibration `SpherINTLinear` (`Ch18`)."""
    replaced = 0
    for parent_name, parent in list(model.named_modules()):
        if isinstance(parent, SpherINTLinear):
            continue
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(pat in full_name for pat in skip_names):
                continue
            if isinstance(child, (ConserverLinear, nn.Linear)):
                if child.in_features < block_size or child.out_features < block_size:
                    continue
                wrapped = SpherINTLinear(
                    child,
                    bits=bits,
                    block_size=block_size,
                    square_weight_tiles=square_weight_tiles,
                )
                wrapped.train(child.training)
                setattr(parent, child_name, wrapped)
                replaced += 1
    return replaced


def _quantize_mxfp8_e4m3_block(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Simulates OCP `MXFP8` (`1x32` `E8M0` power-of-2 shared scale + `E4M3` max normal `448.0`), returning dequantized floats."""
    f8_max = 448.0
    orig_shape = x.shape
    xf = x.to(torch.float32)
    if orig_shape[-1] % block_size == 0:
        xb = xf.reshape(*orig_shape[:-1], orig_shape[-1] // block_size, block_size)
        reduce_dim = -1
    else:
        xb = xf
        reduce_dim = -1

    amax = xb.abs().amax(dim=reduce_dim, keepdim=True)
    has_block_nz = amax > 0.0
    safe_amax = torch.where(has_block_nz, amax, torch.ones_like(amax))
    # OCP MXFP8 e8m0 shared block scale: smallest power of 2 such that max(|xb| / scale) <= 448.0
    shared_exp = torch.ceil(torch.log2(safe_amax / f8_max)).clamp(-127.0, 127.0)
    block_scale = torch.pow(2.0, shared_exp)

    v = torch.where(has_block_nz, (xb / block_scale).clamp(-f8_max, f8_max), torch.zeros_like(xb))
    abs_v = v.abs()
    nz_elem = abs_v > 0.0
    safe_abs_v = torch.where(nz_elem, abs_v, torch.ones_like(abs_v))
    # e4m3fn has 3-bit mantissa: normal exponents in [-6, 8] have quantum 2^(e - 3), subnormals have quantum 2^-9
    elem_exp = torch.floor(torch.log2(safe_abs_v)).clamp(min=-6.0, max=8.0)
    quantum = torch.pow(2.0, elem_exp - 3.0)
    v_q = torch.clamp(torch.round(v / quantum) * quantum, -f8_max, f8_max)
    v_q = torch.where(nz_elem, v_q, torch.zeros_like(v_q))
    restored = torch.where(has_block_nz, v_q * block_scale, torch.zeros_like(v_q))
    return _cast_fp16_safe(restored.reshape(orig_shape), x.dtype)


class _MXFP8BlockSTEFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, block_size: int) -> torch.Tensor:
        return _quantize_mxfp8_e4m3_block(x, block_size=block_size)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None


class _MXFP8ScaledMMFn(torch.autograd.Function):
    """Per-tensor `FP32`-scaled `FP8` (`e4m3fn`) `torch._scaled_mm` forward with unquantized `FP32` surrogate backward (`Ch18`)."""

    @staticmethod
    def forward(ctx, x_2d: torch.Tensor, w_eff: torch.Tensor, orig_dtype: torch.dtype) -> torch.Tensor:
        ctx.save_for_backward(x_2d, w_eff)
        ctx.orig_dtype = orig_dtype
        f8_max = 448.0
        sx = (x_2d.float().abs().amax().clamp_min(1e-12) / f8_max).to(torch.float32)
        sw = (w_eff.float().abs().amax().clamp_min(1e-12) / f8_max).to(torch.float32)
        x_f8 = (x_2d.float() / sx).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn)
        w_f8_col = (w_eff.float() / sw).clamp(-f8_max, f8_max).to(torch.float8_e4m3fn).t()
        out_dt = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        out_2d = torch._scaled_mm(x_f8, w_f8_col, scale_a=sx, scale_b=sw, out_dtype=out_dt)
        if isinstance(out_2d, tuple):
            out_2d = out_2d[0]
        return _cast_fp16_safe(out_2d, orig_dtype)

    @staticmethod
    def backward(ctx, grad_out_2d: torch.Tensor):
        x_2d, w_eff = ctx.saved_tensors
        gf = grad_out_2d.to(torch.float32)
        wf = w_eff.to(torch.float32)
        xf = x_2d.to(torch.float32)
        grad_x = (gf @ wf).to(x_2d.dtype)
        grad_w = (gf.t() @ xf).to(w_eff.dtype)
        return grad_x, grad_w, None


class MXFP8Linear(nn.Module):
    """OCP `MXFP8` (`E8M0` + `E4M3`) simulated block-quantized and `FP8` Tensor Core linear port (`Ch18`).

    Hardware-native OCP `MXFP8` (`1x32` block size, `E8M0` shared power-of-2 scale `2^(E-127)` on
    `[-127, 127]`, signed `E4M3` elements with max normal `448.0`) requires Blackwell (`sm_100+`)
    Tensor Cores. In portable PyTorch:
    - On CUDA devices with compute capability `>= (8, 9)` (Ada, Hopper, Blackwell) when `M, K, N`
      are multiples of `16` and `simulate_mxfp8_blocks=False`, dispatches to per-tensor `FP32`-scaled
      `e4m3fn` `torch._scaled_mm` Tensor Core GEMM (`_MXFP8ScaledMMFn`, unquantized `FP32` surrogate
      backward) rather than `1x32` `E8M0` hardware block scaling.
    - Otherwise (CPU, `< sm_89`, `FP64`, unaligned shapes, or `simulate_mxfp8_blocks=True`), simulates
      exact OCP `1x32` `E8M0 + E4M3` QAT fake-quantization (`_MXFP8BlockSTEFn`, dequantizing to the
      input floating-point dtype before `F.linear`).
    """

    def __init__(
        self,
        base_linear: ConserverLinear,
        block_size: int = 32,
        simulate_mxfp8_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.block_size = int(block_size)
        self.simulate_mxfp8_blocks = bool(simulate_mxfp8_blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_eff = self.base.effective_weight(include_hadamard=True)
        lead_shape = x.shape[:-1]
        in_dim = x.shape[-1]
        out_dim = w_eff.shape[0]
        x_2d = x.reshape(-1, in_dim)
        m_rows = x_2d.shape[0]

        can_hw_fp8 = (
            (not self.simulate_mxfp8_blocks)
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and w_eff.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and hasattr(torch, "_scaled_mm")
            and hasattr(torch, "float8_e4m3fn")
            and torch.cuda.get_device_capability(x.device) >= (8, 9)
            and m_rows > 0
            and (m_rows % 16 == 0)
            and (in_dim % 16 == 0)
            and (out_dim % 16 == 0)
        )
        if can_hw_fp8:
            out_2d = _MXFP8ScaledMMFn.apply(x_2d, w_eff, x.dtype)
            return out_2d.reshape(*lead_shape, out_dim)

        xq = _MXFP8BlockSTEFn.apply(x, self.block_size)
        wq = _MXFP8BlockSTEFn.apply(w_eff.to(x.dtype), self.block_size)
        return F.linear(xq, wq)


def _can_grouped_triton_gates(
    gu_proj: torch.Tensor, eff_block: int, had_tiles: Tuple[torch.Tensor, ...]
) -> Tuple[bool, bool]:
    even_gu = gu_proj.shape[-1] % 2 == 0
    d_ff_proj = gu_proj.shape[-1] // 2
    use_had = (
        eff_block >= 2
        and even_gu
        and (d_ff_proj % eff_block == 0)
        and can_run_triton_hadamard(gu_proj, eff_block, had_tiles)
    )
    use_split = (eff_block <= 1) and HAS_TRITON and gu_proj.is_cuda and even_gu
    return use_had, use_split


def _eval_grouped_bmpglu(
    gu_proj: torch.Tensor,
    tau_g: float,
    tau_u: float,
    eff_block: int,
    had_tiles: Tuple[torch.Tensor, ...],
    use_triton_had: bool,
    use_triton_split: bool,
) -> torch.Tensor:
    if use_triton_had:
        return TritonBMPGLUHadamardFn.apply(gu_proj, tau_g, tau_u, eff_block, *had_tiles)
    if use_triton_split:
        return TritonSplitBMPGLUFn.apply(gu_proj, tau_g, tau_u)
    g_p, u_p = gu_proj.chunk(2, dim=-1)
    h = bounded_parity_glu(g_p, u_p, mode="algebraic_mixed", tau_g=tau_g, tau_u=tau_u).to(torch.bfloat16)
    return apply_hadamard_with_tiles(h, eff_block, had_tiles) if eff_block >= 2 else h


def _moe_zero_touch(
    x_flat: torch.Tensor,
    expert_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    moe_gain: Optional[torch.Tensor],
) -> torch.Tensor:
    z_touch = 0.0 * (
        expert_weights.sum().to(torch.float32)
        + w_gate.sum().to(torch.float32)
        + w_up.sum().to(torch.float32)
        + w_down.sum().to(torch.float32)
        + (moe_gain.sum().to(torch.float32) if moe_gain is not None else 0.0)
    )
    return x_flat * 0.0 + z_touch.to(x_flat.dtype)


class _GroupedMoEDispatchFn(torch.autograd.Function):
    """Memory-compact `BF16` `_grouped_mm` Sparse MoE forward + backward eliminating saved `w_gu`/`wd`/`hidden`."""

    @staticmethod
    def forward(
        ctx,
        x_flat: torch.Tensor,
        sorted_tok: torch.Tensor,
        offs: torch.Tensor,
        sorted_w: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
        w_down: torch.Tensor,
        tau_g: float,
        tau_u: float,
        eff_block: int,
        *had_tiles: torch.Tensor,
    ) -> torch.Tensor:
        x_perm = x_flat.index_select(0, sorted_tok)
        w_gu = torch.cat((w_gate, w_up), dim=1)
        gu_proj = torch._grouped_mm(x_perm, w_gu.transpose(-2, -1), offs=offs)
        use_triton_had, use_triton_split = _can_grouped_triton_gates(gu_proj, eff_block, had_tiles)
        with torch.no_grad():
            hidden = _eval_grouped_bmpglu(
                gu_proj, tau_g, tau_u, eff_block, had_tiles, use_triton_had, use_triton_split
            )
        y_perm = torch._grouped_mm(hidden, w_down.transpose(-2, -1), offs=offs)
        out_fp32 = torch.zeros(x_flat.shape[0], x_flat.shape[1], dtype=torch.float32, device=x_flat.device)
        out_fp32.index_add_(0, sorted_tok, y_perm.to(torch.float32) * sorted_w.unsqueeze(-1))

        ctx.tau_g = float(tau_g)
        ctx.tau_u = float(tau_u)
        ctx.eff_block = int(eff_block)
        ctx.use_triton_had = bool(use_triton_had)
        ctx.use_triton_split = bool(use_triton_split)
        ctx.save_for_backward(
            x_flat, sorted_tok, offs, sorted_w, gu_proj, y_perm, w_gate, w_up, w_down, *had_tiles
        )
        return out_fp32.to(x_flat.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        x_flat, sorted_tok, offs, sorted_w, gu_proj, y_perm, w_gate, w_up, w_down = saved[:9]
        had_tiles = saved[9:]
        n_tiles = len(had_tiles)

        go_tok = grad_out.index_select(0, sorted_tok)
        grad_sorted_w = (
            (go_tok.to(torch.float32) * y_perm.to(torch.float32)).sum(dim=-1)
            if ctx.needs_input_grad[3]
            else None
        )
        dy_perm = (go_tok.to(torch.float32) * sorted_w.unsqueeze(-1)).to(torch.bfloat16).contiguous()

        need_x = ctx.needs_input_grad[0]
        need_wg = ctx.needs_input_grad[4]
        need_wu = ctx.needs_input_grad[5]
        need_wd = ctx.needs_input_grad[6]
        need_upstream = need_x or need_wg or need_wu

        grad_w_down = None
        grad_w_gate = None
        grad_w_up = None
        grad_x_flat = None

        if need_wd or need_upstream:
            with torch.enable_grad():
                gu_req = gu_proj.detach().requires_grad_(need_upstream)
                h_tmp = _eval_grouped_bmpglu(
                    gu_req,
                    ctx.tau_g,
                    ctx.tau_u,
                    ctx.eff_block,
                    had_tiles,
                    ctx.use_triton_had,
                    ctx.use_triton_split,
                )
                if need_wd:
                    grad_w_down = torch._grouped_mm(dy_perm.t(), h_tmp.detach(), offs=offs)
                if need_upstream:
                    d_hidden = torch._grouped_mm(dy_perm, w_down.contiguous(), offs=offs)
                    (d_gu_raw,) = torch.autograd.grad(h_tmp, (gu_req,), d_hidden)
                    d_gu_proj = d_gu_raw.contiguous()

            if need_wg or need_wu:
                x_perm = x_flat.index_select(0, sorted_tok)
                grad_w_gu = torch._grouped_mm(d_gu_proj.t(), x_perm, offs=offs)
                d_ff_sz = w_gate.shape[1]
                if need_wg:
                    grad_w_gate = grad_w_gu[:, :d_ff_sz, :]
                if need_wu:
                    grad_w_up = grad_w_gu[:, d_ff_sz:, :]

            if need_x:
                w_gu = torch.cat((w_gate, w_up), dim=1)
                dx_perm = torch._grouped_mm(d_gu_proj, w_gu, offs=offs)
                grad_x_f32 = torch.zeros(
                    x_flat.shape[0], x_flat.shape[1], dtype=torch.float32, device=x_flat.device
                )
                grad_x_f32.index_add_(0, sorted_tok, dx_perm.to(torch.float32))
                grad_x_flat = grad_x_f32.to(x_flat.dtype)

        return (
            grad_x_flat,
            None,
            None,
            grad_sorted_w,
            grad_w_gate,
            grad_w_up,
            grad_w_down,
            None,
            None,
            None,
            *([None] * n_tiles),
        )


def grouped_moe_dispatch(
    x_flat: torch.Tensor,
    expert_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate_fn,
    all_active: bool = False,
    moe_gain: Optional[torch.Tensor] = None,
    gate_mode: Optional[str] = None,
    tau_g: float = 4.0,
    tau_u: float = 4.0,
    had_ff_entry: Optional[Tuple[int, Tuple[torch.Tensor, ...]]] = None,
) -> torch.Tensor:
    """Sparse MoE token-grouped GEMM with `FP32` `index_add_` accumulation.

    Never invokes `.cpu()`, `.item()`, or `.tolist()`. On the `all_active=True` `BF16` CUDA
    `torch._grouped_mm` fast path (PyTorch `>= 2.8`, `SM80+`, `16`-aligned dimensions), dispatch
    uses `argsort`, `bincount`, `cumsum`, `torch._grouped_mm`, and `index_add_` with zero CUDA
    stream synchronizations. When `all_active=False` or when falling back to per-expert `F.linear`
    slices (CPU, non-`BF16`, unaligned dimensions, or builds without `torch._grouped_mm`),
    `torch.nonzero` determines dynamic token-slice lengths (which synchronizes output shapes inside
    ATen on CUDA).
    """
    n_tokens, d_model = x_flat.shape
    num_experts = w_gate.shape[0]
    if n_tokens == 0:
        return _moe_zero_touch(x_flat, expert_weights, w_gate, w_up, w_down, moe_gain)

    if all_active:
        top_k = expert_indices.shape[1]
        tok_ids = (
            torch.arange(n_tokens, device=x_flat.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(n_tokens, top_k)
            .reshape(-1)
        )
        assigned_exp = expert_indices.reshape(-1)
        assigned_w = expert_weights.reshape(-1).to(torch.float32)
    else:
        tok_ids, slot_ids = torch.nonzero(expert_weights > 0.0, as_tuple=True)
        if tok_ids.numel() == 0:
            return _moe_zero_touch(x_flat, expert_weights, w_gate, w_up, w_down, moe_gain)
        assigned_exp = expert_indices[tok_ids, slot_ids]
        assigned_w = expert_weights[tok_ids, slot_ids].to(torch.float32)

    sort_order = torch.argsort(assigned_exp, stable=True)
    sorted_tok = tok_ids.index_select(0, sort_order)
    sorted_exp = assigned_exp.index_select(0, sort_order)
    sorted_w = assigned_w.index_select(0, sort_order)
    if moe_gain is not None:
        sorted_w = sorted_w * moe_gain.reshape(-1).index_select(0, sorted_exp).to(torch.float32)

    can_grouped_mm = (
        x_flat.is_cuda
        and hasattr(torch, "_grouped_mm")
        and torch.cuda.get_device_capability(x_flat.device) >= (8, 0)
        and x_flat.dtype == torch.bfloat16
        and w_gate.dtype == torch.bfloat16
        and w_up.dtype == torch.bfloat16
        and w_down.dtype == torch.bfloat16
        and (d_model % 16 == 0)
        and (w_gate.shape[1] % 16 == 0)
    )
    if can_grouped_mm:
        counts = torch.bincount(sorted_exp, minlength=num_experts)
        offs = counts.cumsum(dim=0).to(torch.int32)
        eff_b = had_ff_entry[0] if had_ff_entry is not None else 1
        tiles = had_ff_entry[1] if had_ff_entry is not None else ()
        is_compiling = bool(hasattr(torch, "compiler") and torch.compiler.is_compiling())
        if gate_mode == "algebraic_mixed" and not is_compiling:
            return _GroupedMoEDispatchFn.apply(
                x_flat, sorted_tok, offs, sorted_w, w_gate, w_up, w_down, tau_g, tau_u, eff_b, *tiles
            )
        x_perm = x_flat.index_select(0, sorted_tok)
        gu_proj = torch._grouped_mm(x_perm, torch.cat((w_gate, w_up), dim=1).transpose(-2, -1), offs=offs)
        use_had, use_split = (
            _can_grouped_triton_gates(gu_proj, eff_b, tiles)
            if gate_mode == "algebraic_mixed"
            else (False, False)
        )
        if use_had or use_split:
            hidden = _eval_grouped_bmpglu(gu_proj, tau_g, tau_u, eff_b, tiles, use_had, use_split)
        else:
            g_proj, u_proj = gu_proj.chunk(2, dim=-1)
            hidden = gate_fn(g_proj, u_proj).to(torch.bfloat16)
        y_perm = torch._grouped_mm(hidden, w_down.transpose(-2, -1), offs=offs)
    else:
        x_perm = x_flat.index_select(0, sorted_tok)
        y_chunks = []
        for e_idx in range(num_experts):
            idx_e = torch.nonzero(sorted_exp == e_idx, as_tuple=True)[0]
            if idx_e.numel() == 0:
                continue
            x_e = x_perm.index_select(0, idx_e)
            g_e = F.linear(x_e, w_gate[e_idx].to(x_e.dtype))
            u_e = F.linear(x_e, w_up[e_idx].to(x_e.dtype))
            h_e = gate_fn(g_e, u_e).to(x_e.dtype)
            y_chunks.append(F.linear(h_e, w_down[e_idx].to(x_e.dtype)))
        y_perm = torch.cat(y_chunks, dim=0)

    out_fp32 = torch.zeros(n_tokens, d_model, dtype=torch.float32, device=x_flat.device)
    out_fp32.index_add_(0, sorted_tok, y_perm.to(torch.float32) * sorted_w.unsqueeze(-1))
    return out_fp32.to(x_flat.dtype)


def enable_fast_hardware_kernels_(model: nn.Module, enabled: bool = True) -> nn.Module:
    """Enables or disables fused Flash zero-value sink and compact `PI-Split` paths across `model`."""
    for mod in model.modules():
        if hasattr(mod, "use_fast_kernel"):
            mod.use_fast_kernel = bool(enabled)
    return model


def _tiled_ce_chunk_logits(
    h_c: torch.Tensor,
    w_c: torch.Tensor,
    logit_scale: float,
    acc_dt: torch.dtype,
    p_sink_c: torch.Tensor | None,
    abstain_bias: torch.Tensor | None,
    eps: float = 1e-7,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lg_vocab = F.linear(h_c, w_c).to(acc_dt) * logit_scale
    if abstain_bias is not None and p_sink_c is not None:
        idk_c = compute_covariant_abstain_logit(lg_vocab, p_sink_c, abstain_bias, eps=eps)
        return lg_vocab, torch.cat((lg_vocab, idk_c), dim=-1)
    return lg_vocab, lg_vocab


class _TiledGrandCanonicalCEFn(torch.autograd.Function):
    """Memory-tiled `(chunk_tokens, V)` covariant cross-entropy with zero `(B, T, V)` allocation and zero host syncs."""

    @staticmethod
    def forward(
        ctx,
        hidden_2d: torch.Tensor,
        weight: torch.Tensor,
        targets_1d: torch.Tensor,
        logit_scale: float,
        abstain_bias: torch.Tensor | None,
        p_sink_1d: torch.Tensor | None,
        ignore_index: int,
        chunk_tokens: int,
    ) -> torch.Tensor:
        ctx.logit_scale = float(logit_scale)
        ctx.ignore_index = int(ignore_index)
        ctx.chunk_tokens = max(1, int(chunk_tokens))
        ctx.has_abstain = abstain_bias is not None and p_sink_1d is not None
        if ctx.has_abstain:
            ctx.save_for_backward(hidden_2d, weight, targets_1d, abstain_bias, p_sink_1d)
        else:
            ctx.save_for_backward(hidden_2d, weight, targets_1d)

        acc_dt = scalar_accum_dtype(hidden_2d.dtype)
        n_tok = hidden_2d.shape[0]
        valid_count = (targets_1d != ctx.ignore_index).to(torch.int64).sum().clamp_min(1)
        loss_sum = torch.zeros((), dtype=acc_dt, device=hidden_2d.device)

        w_compute = weight.to(hidden_2d.dtype)
        for start in range(0, n_tok, ctx.chunk_tokens):
            end = min(n_tok, start + ctx.chunk_tokens)
            ps_c = p_sink_1d[start:end] if (ctx.has_abstain and p_sink_1d is not None) else None
            _, lg_c = _tiled_ce_chunk_logits(
                hidden_2d[start:end], w_compute, ctx.logit_scale, acc_dt, ps_c, abstain_bias
            )
            loss_sum = loss_sum + F.cross_entropy(
                lg_c, targets_1d[start:end], ignore_index=ctx.ignore_index, reduction="sum"
            )

        ctx.valid_count = valid_count
        return loss_sum / valid_count.to(acc_dt)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        saved = ctx.saved_tensors
        hidden_2d, weight, targets_1d = saved[0], saved[1], saved[2]
        abstain_bias = saved[3] if ctx.has_abstain else None
        p_sink_1d = saved[4] if ctx.has_abstain else None

        acc_dt = scalar_accum_dtype(hidden_2d.dtype)
        use_tc_mm = hidden_2d.is_cuda and hidden_2d.dtype in (torch.bfloat16, torch.float16)
        mm_dt = hidden_2d.dtype if use_tc_mm else acc_dt
        need_h = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        need_b = ctx.has_abstain and abstain_bias is not None and ctx.needs_input_grad[4]
        need_ps = ctx.has_abstain and p_sink_1d is not None and ctx.needs_input_grad[5]

        n_tok = hidden_2d.shape[0]
        inv_denom = grad_out.to(acc_dt) / ctx.valid_count.to(acc_dt)
        grad_h = torch.empty_like(hidden_2d) if need_h else None
        grad_w = torch.zeros_like(weight, dtype=acc_dt) if need_w else None
        grad_b = torch.zeros_like(abstain_bias, dtype=acc_dt) if need_b else None
        grad_ps = torch.zeros_like(p_sink_1d, dtype=acc_dt) if need_ps else None

        w_mm = weight.to(hidden_2d.dtype).to(mm_dt)
        eps = 1e-7
        for start in range(0, n_tok, ctx.chunk_tokens):
            end = min(n_tok, start + ctx.chunk_tokens)
            t_c = targets_1d[start:end]
            vm_c = t_c != ctx.ignore_index
            h_c_mm = hidden_2d[start:end].to(mm_dt)
            ps_c = p_sink_1d[start:end] if (ctx.has_abstain and p_sink_1d is not None) else None
            lg_vocab, lg_all = _tiled_ce_chunk_logits(
                h_c_mm, w_mm, ctx.logit_scale, acc_dt, ps_c, abstain_bias, eps=eps
            )

            probs = F.softmax(lg_all, dim=-1)
            safe_t = torch.where(vm_c, t_c, torch.zeros_like(t_c))
            probs.scatter_add_(
                1,
                safe_t.unsqueeze(-1),
                -torch.ones_like(safe_t, dtype=acc_dt).unsqueeze(-1),
            )
            g_lg = torch.where(vm_c.unsqueeze(-1), probs * inv_denom, torch.zeros_like(probs))

            if ctx.has_abstain and p_sink_1d is not None:
                g_voc_direct = g_lg[:, :-1]
                g_idk = g_lg[:, -1:]
                p_vocab_cond = F.softmax(lg_vocab, dim=-1)
                g_voc = (g_voc_direct + g_idk * p_vocab_cond) * ctx.logit_scale
                if grad_b is not None:
                    grad_b.add_(g_idk.sum(dim=0))
                if grad_ps is not None:
                    p_raw = p_sink_1d[start:end].to(acc_dt)
                    in_bounds = (p_raw > eps) & (p_raw < (1.0 - eps))
                    ps_c = p_raw.clamp(eps, 1.0 - eps)
                    dlog_odds = 1.0 / (ps_c * (1.0 - ps_c).clamp_min(eps)).clamp_min(1e-12)
                    grad_ps[start:end] = torch.where(
                        in_bounds, g_idk.squeeze(-1) * dlog_odds, torch.zeros_like(p_raw)
                    )
            else:
                g_voc = g_lg * ctx.logit_scale

            g_voc_mm = g_voc.to(mm_dt)
            if grad_h is not None:
                grad_h[start:end] = (g_voc_mm @ w_mm).to(hidden_2d.dtype)
            if grad_w is not None:
                grad_w.add_((g_voc_mm.t() @ h_c_mm).to(acc_dt))

        return (
            grad_h,
            grad_w.to(weight.dtype) if grad_w is not None else None,
            None,
            None,
            grad_b.to(abstain_bias.dtype) if (grad_b is not None and abstain_bias is not None) else None,
            grad_ps.to(p_sink_1d.dtype) if (grad_ps is not None and p_sink_1d is not None) else None,
            None,
            None,
        )


def fused_grand_canonical_tiled_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    logit_scale: float = 1.0,
    abstain_bias: torch.Tensor | None = None,
    p_sink: torch.Tensor | None = None,
    confidence: torch.Tensor | None = None,
    ignore_index: int = -100,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Computes exact `FP32` covariant cross-entropy in `chunk_tokens` tiles without `(B, T, V)` allocation."""
    h_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
    t_1d = targets.reshape(-1).to(torch.int64)
    if p_sink is not None:
        ps_1d: torch.Tensor | None = p_sink.reshape(-1)
    elif confidence is not None:
        ps_1d = (1.0 - confidence.reshape(-1).to(torch.float32)).clamp(1e-6, 1.0 - 1e-6)
    else:
        ps_1d = None
    return _TiledGrandCanonicalCEFn.apply(
        h_2d, lm_head_weight, t_1d, logit_scale, abstain_bias, ps_1d, ignore_index, chunk_tokens
    )
