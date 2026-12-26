"""`Complex-MLA` latent-KV attention, Helmholtz sinks, exact/Neumann `PI-Memory`, `Spin(4)` scan, and `O(1)` streaming.

Monograph & Lean 4 Alignment:
- `Conserver/Part3BlockInternals/Ch10A_BundleConnectionsAndSSM.lean` (`spin4_associative_scan`)
- `Conserver/Part3BlockInternals/Ch10B_ComplexMLAAndKVGauge.lean` (`ConserverAttention`)
- `Conserver/Part3BlockInternals/Ch10C_AttentionSinksSWAAndLongContext.lean`
  (`safe_sdpa`, `SurpriseStreamCache`, evicted centroid `+log m_evict` restitution, `fold_kv_hadamard_`)
- `Conserver/Part3BlockInternals/Ch10D_FastWeightAndInfiniteMemory.lean`
  (`reference_pi_memory`, `chunk_parallel_pi_memory`, window-buffered causal span dilation)
- `Conserver/Part4SheavesAndWorldModels/Ch11A_MultimodalSectionsAndSDPA.lean` (`log_vol` measure SDPA)
"""

from __future__ import annotations

import dataclasses
import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.fast_hardware_kernels import flash_attn_zero_value_sink
from conserver.geometric_positions import (
    BandedRotaryEmbedding,
    append_se3_protein_ipa_channels,
    apply_banded_rope,
    project_hyperbolic_lorentz_qk,
    quat_normalize_s3,
)
from conserver.linear_and_gates import (
    ConserverLinear,
    RMSNorm,
    endogenous_compute_gate,
    fast_block_walsh_hadamard,
)
from conserver.orthogonal_retraction import (
    fp64_solver_full,
    fp64_solver_zeros,
    is_fp64_dtype,
    promote_at_least_fp32,
    safe_unit_normalize,
    scalar_accum_dtype,
    scalar_dot,
    scalar_logsumexp,
    scalar_softmax_fp32,
    to_fp64_solver,
)
from conserver.kernels.triton_norm_rope import TritonFusedQKRopeNormFn
from conserver.kernels.triton_ops import HAS_TRITON
from conserver.kernels.triton_spin4 import TritonSpin4ActBlocksFn, TritonSpin4ScanFn


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Associative Hamilton quaternion product `(w, x, y, z)` matching `quat_to_left_mat4(a) @ b`."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion conjugate `(w, -x, -y, -z)`."""
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def _spin4_act_blocks(ql: torch.Tensor, qr: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Applies `Spin(4)` action `v_b -> qL * v_b * conj(qR)` across 4-component blocks of `vec`."""
    d_tot = vec.shape[-1]
    d_rot4 = (d_tot // 4) * 4
    if d_rot4 == 0:
        return vec
    if (
        HAS_TRITON
        and vec.is_cuda
        and ql.is_cuda
        and qr.is_cuda
        and vec.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and ql.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and qr.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and vec.numel() > 0
        and d_rot4 <= 1024
        and ql.shape[:-1] == vec.shape[:-1]
        and qr.shape[:-1] == vec.shape[:-1]
    ):
        return TritonSpin4ActBlocksFn.apply(ql, qr, vec)
    acc_dt = scalar_accum_dtype(vec.dtype)
    head = vec[..., :d_rot4].to(acc_dt).reshape(*vec.shape[:-1], d_rot4 // 4, 4)
    ql_b = ql.to(acc_dt).unsqueeze(-2)
    qr_conj_b = _quat_conj(qr.to(acc_dt)).unsqueeze(-2)
    acted = _quat_mul(_quat_mul(ql_b, head), qr_conj_b).reshape(*vec.shape[:-1], d_rot4)
    if d_rot4 == d_tot:
        return acted.to(vec.dtype)
    return torch.cat((acted.to(vec.dtype), vec[..., d_rot4:]), dim=-1)


def spin4_associative_scan(
    ql: torch.Tensor,
    qr: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`O(log T)` Hillis-Steele associative parallel prefix scan over unit `Spin(4)` quaternion pairs (`Ch10A`).

    Input shapes: `(..., T, 4)`. Computes cumulative left-to-right Hamilton products
    `QL_t = qL_0 * qL_1 * ... * qL_t` and `QR_t = qR_0 * qR_1 * ... * qR_t` in `ceil(log2(T))`
    parallel stages on `>= FP32` unit spheres.
    """
    seq_len = ql.shape[-2]
    if seq_len <= 0:
        return ql, qr
    if (
        HAS_TRITON
        and ql.is_cuda
        and qr.is_cuda
        and ql.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and qr.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and ql.shape == qr.shape
        and ql.numel() > 0
        and seq_len <= 2048
    ):
        return TritonSpin4ScanFn.apply(ql, qr)
    acc_dt = scalar_accum_dtype(ql.dtype)
    with torch.amp.autocast(device_type=ql.device.type, enabled=False):
        pair = quat_normalize_s3(torch.stack((ql.to(acc_dt), qr.to(acc_dt)), dim=0))
        step = 1
        stage = 0
        while step < seq_len:
            prod = _quat_mul(pair[..., :-step, :], pair[..., step:, :])
            stage += 1
            if (stage % 8) == 0:
                prod = quat_normalize_s3(prod)
            pair = torch.cat((pair[..., :step, :], prod), dim=-2)
            step *= 2
        pair = quat_normalize_s3(pair)
    return pair[0].to(ql.dtype), pair[1].to(qr.dtype)


@dataclasses.dataclass
class SurpriseStreamCache:
    """Bounded-memory `O(W_win + K_land + d^2)` infinite-stream state (`Ch10C`, `Ch10D`)."""

    window_size: int
    max_landmarks: int
    train_ctx_len: int
    win_c_kv: torch.Tensor
    win_coords: torch.Tensor
    win_log_vol: torch.Tensor
    win_valid: torch.Tensor
    win_surprise: torch.Tensor
    land_c_kv: torch.Tensor
    land_coords: torch.Tensor
    land_log_vol: torch.Tensor
    land_mass: torch.Tensor
    land_surprise: torch.Tensor
    land_valid: torch.Tensor
    pending_evicted_mass: torch.Tensor
    evicted_k_bar: torch.Tensor
    evicted_v_bar: torch.Tensor
    state_s: torch.Tensor
    surp_count: torch.Tensor
    surp_shift: torch.Tensor
    surp_sum: torch.Tensor
    surp_sq_sum: torch.Tensor
    kv_dtype: torch.dtype = torch.float32
    stream_pos: int = 0
    dilate_pre: int = 0
    dilate_post: int = 0
    post_surp_hist: Optional[torch.Tensor] = None
    compress_kv: bool = True
    quantize_int4: bool = False
    int4_block_size: int = 32
    win_c_kv_scale: Optional[torch.Tensor] = None
    win_k_rot: Optional[torch.Tensor] = None
    win_pi_sub: Optional[torch.Tensor] = None
    win_spin4_ql: Optional[torch.Tensor] = None
    win_spin4_qr: Optional[torch.Tensor] = None
    land_c_kv_scale: Optional[torch.Tensor] = None
    land_k_rot: Optional[torch.Tensor] = None
    land_pi_sub: Optional[torch.Tensor] = None
    land_spin4_ql: Optional[torch.Tensor] = None
    land_spin4_qr: Optional[torch.Tensor] = None
    win_k: Optional[torch.Tensor] = None
    win_v: Optional[torch.Tensor] = None
    land_k: Optional[torch.Tensor] = None
    land_v: Optional[torch.Tensor] = None
    spin4_ql: Optional[torch.Tensor] = None
    spin4_qr: Optional[torch.Tensor] = None
    cum_measure: Optional[torch.Tensor] = None
    pass_caches: Optional[List["SurpriseStreamCache"]] = None
    min_surprise_floor: float = 0.0
    surprise_z_threshold: float = 0.0

    def surprise_mean(self) -> torch.Tensor:
        has_obs = self.surp_count > 0.0
        n = self.surp_count.clamp_min(1.0)
        return torch.where(has_obs, self.surp_shift + self.surp_sum / n, torch.zeros_like(self.surp_sum))

    def surprise_var(self) -> torch.Tensor:
        """Cancellation-free shifted `FP64` prefix variance of write-time surprise."""
        n = self.surp_count.clamp_min(1.0)
        mean_delta = self.surp_sum / n
        return (self.surp_sq_sum / n - mean_delta * mean_delta).clamp_min(0.0)


def _format_sink_col(
    b_sink: torch.Tensor,
    bsz: int,
    n_heads: int,
    t_len: int,
    cdtype: torch.dtype,
    start: int = 0,
) -> torch.Tensor:
    bs = b_sink.to(cdtype)
    if bs.ndim == 1:
        return bs.view(1, n_heads, 1, 1).expand(bsz, n_heads, t_len, 1)
    if bs.ndim == 2:
        return bs.view(bsz, n_heads, 1, 1).expand(bsz, n_heads, t_len, 1)
    if bs.ndim == 3:
        bs = bs.unsqueeze(-1)
    if bs.shape[2] > 1:
        bs = bs[:, :, start : start + t_len, :]
    return bs.expand(bsz, n_heads, t_len, 1)


def safe_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    b_sink: torch.Tensor,
    log_vol: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    is_causal: bool = True,
    swa_window: Optional[int] = None,
    anchor_tokens: int = 0,
    scale: Optional[float] = None,
    use_fast_kernel: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Grand-canonical scaled dot-product attention with zero-value Helmholtz sink (`Ch10C`, `Ch11A`)."""
    bsz, n_heads, t_q, d_k = q.shape
    t_k = k.shape[2]
    d_v = v.shape[-1]
    attn_scale = (1.0 / math.sqrt(float(max(1, d_k)))) if scale is None else float(scale)
    if t_q == 0 or t_k == 0:
        z_touch = 0.0 * (
            q.sum().to(torch.float32)
            + k.sum().to(torch.float32)
            + v.sum().to(torch.float32)
            + b_sink.sum().to(torch.float32)
        )
        empty_out = q.new_zeros(bsz, n_heads, t_q, d_v, dtype=v.dtype) + z_touch.to(v.dtype)
        empty_ps = torch.ones(bsz, n_heads, t_q, dtype=torch.float32, device=q.device) + z_touch
        return empty_out, empty_ps

    can_use_flash = (
        use_fast_kernel
        and swa_window is None
        and (t_q == t_k or not is_causal)
        and (log_vol is None or log_vol.ndim == 2)
        and (valid_mask is None or valid_mask.ndim == 2)
    )
    if can_use_flash:
        return flash_attn_zero_value_sink(
            q,
            k,
            v,
            b_sink,
            log_vol=log_vol,
            valid_mask=valid_mask,
            is_causal=is_causal,
            scale=attn_scale,
        )

    # O(T * (W + A)) block-chunked sliding-window + global-anchor attention without (B, H, T, T) allocation
    if (
        swa_window is not None
        and is_causal
        and t_q == t_k
        and t_q > 4 * swa_window
        and (log_vol is None or log_vol.ndim == 2)
        and (valid_mask is None or valid_mask.ndim == 2)
    ):
        cdtype = scalar_accum_dtype(q.dtype)
        chunk = max(1, int(swa_window))
        a_cap = max(0, int(anchor_tokens))
        outs = []
        psinks = []
        for start in range(0, t_q, chunk):
            end = min(t_q, start + chunk)
            a_eff = min(a_cap, end)
            k_start = max(a_eff, start - chunk + 1)
            q_c = q[:, :, start:end, :]
            if a_eff > 0 and k_start > a_eff:
                k_c = torch.cat((k[:, :, :a_eff, :], k[:, :, k_start:end, :]), dim=2).to(q.dtype)
                v_c = torch.cat((v[:, :, :a_eff, :], v[:, :, k_start:end, :]), dim=2)
                k_idx = torch.cat(
                    (
                        torch.arange(0, a_eff, device=q.device),
                        torch.arange(k_start, end, device=q.device),
                    ),
                    dim=0,
                ).unsqueeze(0)
                lv_c = (
                    torch.cat((log_vol[:, :a_eff], log_vol[:, k_start:end]), dim=1)
                    if log_vol is not None
                    else None
                )
                vm_c = (
                    torch.cat((valid_mask[:, :a_eff], valid_mask[:, k_start:end]), dim=1)
                    if valid_mask is not None
                    else None
                )
            else:
                s0 = 0 if a_eff > 0 else k_start
                k_c = k[:, :, s0:end, :].to(q.dtype)
                v_c = v[:, :, s0:end, :]
                k_idx = torch.arange(s0, end, device=q.device).unsqueeze(0)
                lv_c = log_vol[:, s0:end] if log_vol is not None else None
                vm_c = valid_mask[:, s0:end] if valid_mask is not None else None

            if vm_c is not None:
                vm_kv_c = vm_c.unsqueeze(1).unsqueeze(-1)
                k_c = torch.where(vm_kv_c, k_c, torch.zeros_like(k_c))
                v_c = torch.where(vm_kv_c, v_c, torch.zeros_like(v_c))
            scores_c = (q_c @ k_c.transpose(-2, -1)).to(cdtype) * attn_scale
            if lv_c is not None:
                lv_f = lv_c.to(cdtype)
                if vm_c is not None:
                    lv_f = torch.where(vm_c, lv_f, torch.zeros_like(lv_f))
                scores_c = scores_c + lv_f.unsqueeze(1).unsqueeze(2)
            if vm_c is not None:
                scores_c = scores_c.masked_fill(~vm_c.unsqueeze(1).unsqueeze(2), float("-inf"))

            q_idx = torch.arange(start, end, device=q.device).unsqueeze(1)
            outside_win = ((q_idx - k_idx) >= int(swa_window)) & (k_idx >= a_eff)
            band_mask = (k_idx > q_idx) | outside_win
            scores_c = scores_c.masked_fill(band_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

            sink_c = _format_sink_col(b_sink, bsz, n_heads, end - start, cdtype, start=start)
            probs_aug = scalar_softmax_fp32(torch.cat((scores_c, sink_c), dim=-1), dim=-1)
            outs.append((probs_aug[..., :-1].to(v.dtype) @ v_c).to(v.dtype))
            psinks.append(probs_aug[..., -1].to(torch.float32))
        return torch.cat(outs, dim=2), torch.cat(psinks, dim=2)

    cdtype = scalar_accum_dtype(q.dtype)
    k_nat = k.to(q.dtype)
    v_nat = v
    if valid_mask is not None and valid_mask.ndim == 2:
        vm_kv = valid_mask.unsqueeze(1).unsqueeze(-1)
        k_nat = torch.where(vm_kv, k_nat, torch.zeros_like(k_nat))
        v_nat = torch.where(vm_kv, v_nat, torch.zeros_like(v_nat))
    scores = (q @ k_nat.transpose(-2, -1)).to(cdtype) * attn_scale

    if log_vol is not None:
        lv = log_vol.to(cdtype)
        if lv.ndim == 2:
            if valid_mask is not None and valid_mask.ndim == 2:
                lv = torch.where(valid_mask, lv, torch.zeros_like(lv))
            scores = scores + lv.unsqueeze(1).unsqueeze(2)
        else:
            if valid_mask is not None:
                vm_b = valid_mask.unsqueeze(1).unsqueeze(2) if valid_mask.ndim == 2 else valid_mask
                lv = torch.where(vm_b, lv, torch.zeros_like(lv))
            scores = scores + lv

    if valid_mask is not None:
        vm = valid_mask.unsqueeze(1).unsqueeze(2) if valid_mask.ndim == 2 else valid_mask
        scores = scores.masked_fill(~vm, float("-inf"))

    if is_causal or swa_window is not None:
        q_idx = torch.arange(t_q, device=q.device).unsqueeze(1)
        k_idx = torch.arange(t_k, device=q.device).unsqueeze(0)
        offset = t_k - t_q
        mask = torch.zeros(t_q, t_k, dtype=torch.bool, device=q.device)
        if is_causal:
            mask = mask | (k_idx > (q_idx + offset))
        if swa_window is not None:
            outside_win = ((q_idx + offset) - k_idx) >= int(swa_window)
            if anchor_tokens > 0:
                outside_win = outside_win & (k_idx >= int(anchor_tokens))
            mask = mask | outside_win
        scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    sink_col = _format_sink_col(b_sink, bsz, n_heads, t_q, cdtype)
    probs_aug = scalar_softmax_fp32(torch.cat((scores, sink_col), dim=-1), dim=-1)
    probs_ctx = probs_aug[..., :-1]
    p_sink = probs_aug[..., -1].to(torch.float32)
    out = (probs_ctx.to(v.dtype) @ v_nat).to(v.dtype)
    return out, p_sink


def _format_pi_beta(
    beta: torch.Tensor, bsz: int, n_heads: int, seq_len: int, cdtype: torch.dtype
) -> torch.Tensor:
    bf = beta.to(cdtype)
    if bf.numel() == n_heads:
        return bf.view(1, n_heads, 1, 1).expand(bsz, n_heads, seq_len, 1)
    if bf.numel() == seq_len and bsz == 1 and n_heads == 1:
        return bf.view(1, 1, seq_len, 1)
    return bf.reshape(bsz, n_heads, seq_len, 1)


def reference_pi_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
    dt: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    return_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Sequential reference `PI-Memory` orthogonalized Delta/Householder recurrence (`Ch10D`, `Ch13B`)."""
    cdtype = scalar_accum_dtype(q.dtype)
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    if seq_len == 0:
        state0 = (
            torch.zeros(bsz, n_heads, d_v, d_k, dtype=cdtype, device=q.device)
            if init_state is None
            else init_state.to(cdtype).clone()
        )
        z_touch = 0.0 * (q.sum() + k.sum() + v.sum() + beta.sum()).to(v.dtype)
        empty_o = v.new_zeros(bsz, n_heads, 0, d_v) + z_touch
        return (empty_o, state0) if return_state else empty_o
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        ku = safe_unit_normalize(k.to(cdtype), dim=-1)
        qu = safe_unit_normalize(q.to(cdtype), dim=-1)
        vf = v.to(cdtype)
        bf_seq = _format_pi_beta(beta, bsz, n_heads, seq_len, cdtype)

        state = (
            torch.zeros(bsz, n_heads, d_v, d_k, dtype=cdtype, device=q.device)
            if init_state is None
            else init_state.to(cdtype).clone()
        )
        outputs = []
        for t in range(seq_len):
            kt = ku[:, :, t, :]
            vt = vf[:, :, t, :]
            qt = qu[:, :, t, :]
            bf = bf_seq[:, :, t, :]
            pred = torch.einsum("bhvk,bhk->bhv", state, kt)
            err = vt - pred
            if dt is not None:
                # Smooth bilinear/Tustin ZOH step across beta in (0, 2): exact at dt=1, C^inf at beta=1
                dt_t = dt[:, t].to(cdtype).view(bsz, 1, 1).clamp_min(0.0)
                b_clamp = bf.clamp(1e-6, 2.0 - 1e-6)
                denom = (2.0 - b_clamp) + b_clamp * dt_t
                b_step = (2.0 * b_clamp * dt_t) / denom.clamp_min(1e-12)
            else:
                b_step = bf
            if valid_mask is not None:
                vm_t = valid_mask[:, t].to(cdtype).view(bsz, 1, 1)
                b_step = b_step * vm_t
            state = state + torch.einsum("bhv,bhk->bhvk", b_step * err, kt)
            out_t = torch.einsum("bhvk,bhk->bhv", state, qt)
            outputs.append(out_t)

    out_all = torch.stack(outputs, dim=2).to(v.dtype)
    if return_state:
        return out_all, state
    return out_all


def _solve_neumann_wy_chunk(
    g_strict: torch.Tensor,
    bf: torch.Tensor,
    rhs: torch.Tensor,
    eye_full: torch.Tensor,
) -> torch.Tensor:
    """4-step `BF16` GEMM Neumann `WY` solver + `FP32`/`FP64` residual refinement (`Ch13B`)."""
    # Subdivide into <= 8-token nilpotent micro-tiles so A^8 == 0 identically
    c_len = g_strict.shape[-1]
    a_full = bf * g_strict  # (B, H, C, C), strictly lower-triangular
    sub = 8
    if c_len <= sub:
        eye_c = eye_full[:, :, :c_len, :c_len]
        # Overflow guard active only on extreme non-physical beta (> 10^2) to keep BF16 powers < 3.4e38
        row_l1 = a_full.abs().sum(dim=-1, keepdim=True)
        damp = torch.ones_like(row_l1) / torch.clamp(row_l1 * (1.0 / 1024.0), min=1.0)
        a_bf16 = (a_full * damp).to(torch.bfloat16)
        eye_bf16 = eye_c.to(torch.bfloat16)
        # 4 BF16 GEMM steps: A2 = A^2, A4 = A^4, P1 = (I - A)(I + A2), P = P1(I + A4)
        a2 = a_bf16 @ a_bf16
        a4 = a2 @ a2
        p1 = (eye_bf16 - a_bf16) @ (eye_bf16 + a2)
        p_inv = (p1 @ (eye_bf16 + a4)).to(rhs.dtype)
        # Iterative residual refinement contracting O(eps_bf16) preconditioner error to working precision
        alpha = p_inv @ rhs
        n_refine = 7 if is_fp64_dtype(rhs.dtype) else 3
        for _ in range(n_refine):
            res = rhs - (alpha + (a_full @ alpha))
            alpha = alpha + (p_inv @ res)
        return alpha

    # Block forward substitution across 8-token tiles using only GEMMs + 8x8 Neumann blocks
    alphas = []
    for s0 in range(0, c_len, sub):
        s1 = min(c_len, s0 + sub)
        rhs_sub = rhs[:, :, s0:s1, :]
        if s0 > 0:
            prev_alpha = torch.cat(alphas, dim=2)
            rhs_sub = rhs_sub - (a_full[:, :, s0:s1, :s0] @ prev_alpha)
        alpha_sub = _solve_neumann_wy_chunk(
            g_strict[:, :, s0:s1, s0:s1], bf[:, :, s0:s1, :], rhs_sub, eye_full
        )
        alphas.append(alpha_sub)
    return torch.cat(alphas, dim=2)


def _pack_pi_memory_return(
    out_all: torch.Tensor,
    pred_all: Optional[torch.Tensor],
    state: torch.Tensor,
    frozen_s: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    return_post_pred: bool,
    return_state: bool,
    return_frozen_state: bool,
):
    items: list[object] = [out_all]
    if return_post_pred and pred_all is not None:
        items.append(pred_all)
    if return_state:
        items.append(state)
    if return_frozen_state and frozen_s is not None:
        items.append(frozen_s)
    return items[0] if len(items) == 1 else tuple(items)


def _chunk_parallel_pi_memory_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    init_state: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    mode: str = "exact_triangular",
    return_state: bool = False,
    return_post_pred: bool = False,
    return_frozen_state: bool = False,
):
    cdtype = scalar_accum_dtype(q.dtype)
    bsz, n_heads, seq_len, d_k = k.shape
    d_v = v.shape[-1]
    if seq_len == 0:
        init_s0 = (
            torch.zeros(bsz, n_heads, d_v, d_k, dtype=cdtype, device=q.device)
            if init_state is None
            else init_state.to(cdtype).clone()
        )
        z_t = 0.0 * (q.sum() + k.sum() + v.sum() + beta.sum()).to(v.dtype)
        empty_o = v.new_zeros(bsz, n_heads, 0, d_v) + z_t
        empty_ku = k.new_zeros(bsz, n_heads, 0, d_k, dtype=cdtype)
        empty_al = v.new_zeros(bsz, n_heads, 0, d_v, dtype=cdtype)
        frozen_0 = (empty_ku, empty_al, init_s0) if return_frozen_state else None
        return _pack_pi_memory_return(
            empty_o, empty_o, init_s0, frozen_0, return_post_pred, return_state, return_frozen_state
        )

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        ku = safe_unit_normalize(k.to(cdtype), dim=-1)
        qu = safe_unit_normalize(q.to(cdtype), dim=-1)
        vf = v.to(cdtype)
        if valid_mask is not None:
            vm_4d = valid_mask.unsqueeze(1).unsqueeze(-1)
            ku = torch.where(vm_4d, ku, torch.zeros_like(ku))
            vf = torch.where(vm_4d, vf, torch.zeros_like(vf))
        bf_seq = _format_pi_beta(beta, bsz, n_heads, seq_len, cdtype)

        init_s = (
            torch.zeros(bsz, n_heads, d_v, d_k, dtype=cdtype, device=q.device)
            if init_state is None
            else init_state.to(cdtype).clone()
        )
        state = init_s.clone()

        outs = []
        alphas_all = [] if return_frozen_state else None
        post_preds = [] if return_post_pred else None
        eye_full = torch.eye(chunk_size, dtype=cdtype, device=q.device).view(
            1, 1, chunk_size, chunk_size
        )
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            c_len = end - start
            kc = ku[:, :, start:end, :]
            vc = vf[:, :, start:end, :]
            qc = qu[:, :, start:end, :]
            bf = bf_seq[:, :, start:end, :]

            gram_kk = kc @ kc.transpose(-2, -1)
            g_strict = torch.tril(gram_kk, diagonal=-1)
            eye_c = eye_full[:, :, :c_len, :c_len]

            k_s0 = kc @ state.transpose(-2, -1)
            rhs = bf * (vc - k_s0)
            if valid_mask is not None:
                vm_c = valid_mask[:, start:end].unsqueeze(1).unsqueeze(-1).to(cdtype)
                rhs = rhs * vm_c

            if mode == "neumann_wy":
                alpha = _solve_neumann_wy_chunk(g_strict, bf, rhs, eye_full)
            else:
                lhs = eye_c + bf * g_strict
                alpha = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)

            causal_qk = torch.tril(qc @ kc.transpose(-2, -1), diagonal=0)
            out_c = (qc @ state.transpose(-2, -1)) + (causal_qk @ alpha)
            outs.append(out_c)
            if alphas_all is not None:
                alphas_all.append(alpha)

            if post_preds is not None:
                causal_kk = torch.tril(gram_kk, diagonal=0)
                post_preds.append(k_s0 + (causal_kk @ alpha))

            state = state + (alpha.transpose(-2, -1) @ kc)

    out_all = torch.cat(outs, dim=2).to(v.dtype)
    frozen_s = (
        (ku, torch.cat(alphas_all, dim=2), init_s)
        if (return_frozen_state and alphas_all is not None)
        else None
    )
    pred_all = (
        torch.cat(post_preds, dim=2).to(v.dtype)
        if (return_post_pred and post_preds is not None)
        else None
    )
    return _pack_pi_memory_return(
        out_all, pred_all, state, frozen_s, return_post_pred, return_state, return_frozen_state
    )


class _ChunkParallelPIMemoryFn(torch.autograd.Function):
    """Layer-wise activation-checkpointed `chunk_parallel_pi_memory` eliminating multi-GB unrolled WY states."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        valid_mask: Optional[torch.Tensor],
        chunk_size: int,
        mode: str,
        return_post_pred: bool,
    ):
        ctx.chunk_size = int(chunk_size)
        ctx.mode = str(mode)
        ctx.return_post_pred = bool(return_post_pred)
        ctx.has_vm = valid_mask is not None
        if ctx.has_vm and valid_mask is not None:
            ctx.save_for_backward(q, k, v, beta, valid_mask)
        else:
            ctx.save_for_backward(q, k, v, beta)
        with torch.no_grad():
            return _chunk_parallel_pi_memory_impl(
                q,
                k,
                v,
                beta,
                chunk_size=ctx.chunk_size,
                init_state=None,
                valid_mask=valid_mask,
                mode=ctx.mode,
                return_state=False,
                return_post_pred=ctx.return_post_pred,
                return_frozen_state=False,
            )

    @staticmethod
    def backward(ctx, *grad_outputs):
        saved = ctx.saved_tensors
        q, k, v, beta = saved[0], saved[1], saved[2], saved[3]
        valid_mask = saved[4] if ctx.has_vm else None
        req_q = ctx.needs_input_grad[0]
        req_k = ctx.needs_input_grad[1]
        req_v = ctx.needs_input_grad[2]
        req_b = ctx.needs_input_grad[3]
        if not (req_q or req_k or req_v or req_b):
            return None, None, None, None, None, None, None, None

        with torch.enable_grad():
            qr = q.detach().requires_grad_(req_q)
            kr = k.detach().requires_grad_(req_k)
            vr = v.detach().requires_grad_(req_v)
            br = beta.detach().requires_grad_(req_b)
            re_out = _chunk_parallel_pi_memory_impl(
                qr,
                kr,
                vr,
                br,
                chunk_size=ctx.chunk_size,
                init_state=None,
                valid_mask=valid_mask,
                mode=ctx.mode,
                return_state=False,
                return_post_pred=ctx.return_post_pred,
                return_frozen_state=False,
            )
            outputs = re_out if isinstance(re_out, tuple) else (re_out,)
            req_inputs = [t for t, r in ((qr, req_q), (kr, req_k), (vr, req_v), (br, req_b)) if r]
            grads_req = torch.autograd.grad(
                outputs=outputs,
                inputs=req_inputs,
                grad_outputs=grad_outputs[: len(outputs)],
                allow_unused=True,
            )
        g_iter = iter(grads_req)
        gq = next(g_iter) if req_q else None
        gk = next(g_iter) if req_k else None
        gv = next(g_iter) if req_v else None
        gb = next(g_iter) if req_b else None
        return gq, gk, gv, gb, None, None, None, None


def chunk_parallel_pi_memory(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    init_state: Optional[torch.Tensor] = None,
    valid_mask: Optional[torch.Tensor] = None,
    mode: str = "exact_triangular",
    return_state: bool = False,
    return_post_pred: bool = False,
    return_frozen_state: bool = False,
):
    """Block-parallel `WY` `PI-Memory` supporting `exact_triangular` and `neumann_wy` (`Ch10D`, `Ch13B`)."""
    if mode not in ("exact_triangular", "neumann_wy"):
        raise ValueError(f"Unknown chunk_parallel_pi_memory mode={repr(mode)}.")
    if (
        init_state is None
        and not return_state
        and not return_frozen_state
        and q.shape[2] > 0
        and torch.is_grad_enabled()
        and (q.requires_grad or k.requires_grad or v.requires_grad or beta.requires_grad)
    ):
        return _ChunkParallelPIMemoryFn.apply(
            q, k, v, beta, valid_mask, int(chunk_size), str(mode), bool(return_post_pred)
        )
    return _chunk_parallel_pi_memory_impl(
        q,
        k,
        v,
        beta,
        chunk_size=chunk_size,
        init_state=init_state,
        valid_mask=valid_mask,
        mode=mode,
        return_state=return_state,
        return_post_pred=return_post_pred,
        return_frozen_state=return_frozen_state,
    )


def _read_frozen_pi_state(
    q: torch.Tensor,
    frozen_pi: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    chunk_size: int = 64,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Queries frozen pass-0 `PI-Memory` trajectory `(ku, alpha, init_state)` at new queries `q` without WY re-solve."""
    ku_saved, alpha_saved, init_s = frozen_pi
    cdtype = scalar_accum_dtype(q.dtype)
    seq_len = q.shape[2]
    target_dt = q.dtype if out_dtype is None else out_dtype
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qu = safe_unit_normalize(q.to(cdtype), dim=-1)
        ku_f = ku_saved.to(cdtype)
        al_f = alpha_saved.to(cdtype)
        state = init_s.to(cdtype).clone()
        outs = []
        for start in range(0, seq_len, chunk_size):
            end = min(seq_len, start + chunk_size)
            qc = qu[:, :, start:end, :]
            kc = ku_f[:, :, start:end, :]
            ac = al_f[:, :, start:end, :]
            causal_qk = torch.tril(qc @ kc.transpose(-2, -1), diagonal=0)
            outs.append((qc @ state.transpose(-2, -1)) + (causal_qk @ ac))
            state = state + (ac.transpose(-2, -1) @ kc)
    return torch.cat(outs, dim=2).to(target_dt)


def quantize_kv_hadamard_int4(
    kv_latent: torch.Tensor,
    block_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unitary `(H_M x I_2)` Hadamard-rotated symmetric `INT4` (`[-7, 7]`) KV cache compressor (`Ch10B`, `Ch18`)."""
    dim = kv_latent.shape[-1]
    b_eff = min(block_size, dim & -dim) if dim > 0 else 1
    if b_eff >= 2 and (b_eff & (b_eff - 1)) == 0 and dim % b_eff == 0:
        rotated = fast_block_walsh_hadamard(kv_latent.float(), block_size=b_eff)
    else:
        rotated = kv_latent.float()
    amax = rotated.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = amax / 7.0
    q_int8 = torch.clamp(torch.round(rotated / scale), -7.0, 7.0).to(torch.int8)
    return q_int8, scale.to(torch.float16)


def dequantize_kv_hadamard_int4(
    q_int8: torch.Tensor,
    scale: torch.Tensor,
    block_size: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Inverse symmetric Hadamard `INT4` KV cache dequantizer (`H_B^T = H_B`)."""
    rotated = q_int8.to(torch.float32) * scale.to(torch.float32)
    dim = rotated.shape[-1]
    b_eff = min(block_size, dim & -dim) if dim > 0 else 1
    if b_eff >= 2 and (b_eff & (b_eff - 1)) == 0 and dim % b_eff == 0:
        restored = fast_block_walsh_hadamard(rotated, block_size=b_eff)
    else:
        restored = rotated
    return restored.to(out_dtype)


def _fold_port_dense_real_(port: ConserverLinear, new_weight: torch.Tensor) -> None:
    """Converts `port` in-place to an exact folded dense real matrix without `del` statements."""
    dev = new_weight.device
    dt = port.gain.dtype
    port.algebra = "real"
    port.stiefel = False
    port.n_bands = 1
    port.gain.fill_(1.0)
    for aux_name in ("w_real", "w_imag", "q_weight"):
        if aux_name in port._parameters:
            port.register_parameter(aux_name, None)
    if getattr(port, "weight", None) is not None:
        port.weight.copy_(new_weight.to(device=dev, dtype=port.weight.dtype))
    else:
        port.register_parameter("weight", nn.Parameter(new_weight.to(device=dev, dtype=dt)))
    port.invalidate_cache()


class ConserverAttention(nn.Module):
    """Multi-head `Complex-MLA` attention with `PI-Memory`, `Spin(4)` scan, `SE(3)` IPA, and `SurpriseStreamCache`."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        kv_rank: int = 64,
        rot_dim: int = 16,
        n_bands: Optional[int] = None,
        rope_base: float = 10000.0,
        use_binary_turns: bool = False,
        qk_norm: bool = False,
        swa_window: Optional[int] = None,
        anchor_tokens: int = 0,
        train_ctx_len: int = 256,
        use_pi_memory: bool = False,
        pi_memory_mode: str = "exact_triangular",
        fw_beta_init: float = 0.0,
        use_spin4_scan: bool = False,
        use_se3_ipa: bool = False,
        ipa_points: int = 4,
        use_hyperbolic_qk: bool = False,
        hyperbolic_dim: int = 0,
        post_scale: float = 1.0,
        algebra: str = "real",
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}.")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        if rot_dim < 0 or rot_dim > self.head_dim or rot_dim % 2 != 0:
            raise ValueError(f"rot_dim={rot_dim} must be an even integer in [0, {self.head_dim}].")
        self.rot_dim = int(rot_dim)
        self.n_bands = n_bands
        self.nope_dim = self.head_dim - self.rot_dim
        self.kv_rank = int(kv_rank)
        self.qk_norm = bool(qk_norm)
        self.swa_window = swa_window
        self.anchor_tokens = int(anchor_tokens)
        self.train_ctx_len = max(1, int(train_ctx_len))
        self.use_pi_memory = bool(use_pi_memory)
        self.pi_memory_mode = str(pi_memory_mode)
        self.use_spin4_scan = bool(use_spin4_scan)
        self.use_se3_ipa = bool(use_se3_ipa)
        self.ipa_points = int(ipa_points)
        self.use_hyperbolic_qk = bool(use_hyperbolic_qk)
        if self.use_hyperbolic_qk:
            eff_hdim = self.nope_dim if int(hyperbolic_dim) == 0 else int(hyperbolic_dim)
            if eff_hdim <= 0 or eff_hdim > self.nope_dim:
                raise ValueError(
                    f"hyperbolic_dim={eff_hdim} must lie in [1, nope_dim={self.nope_dim}] when use_hyperbolic_qk=True."
                )
            self.hyperbolic_dim = eff_hdim
        else:
            self.hyperbolic_dim = int(hyperbolic_dim)
        self.use_fast_kernel: bool = True
        self._absorbed_mla_cache: Optional[Tuple[object, ...]] = None

        # Helper to pass n_bands to complex_band ports only when compatible with port dimensions
        def _port_bands(in_f: int, out_f: int, alg: str) -> Optional[int]:
            if alg != "complex_band" or n_bands is None:
                return None
            if (in_f // 2) % n_bands == 0 and (out_f // 2) % n_bands == 0:
                return n_bands
            return None

        self.kv_down = ConserverLinear(
            self.d_model,
            self.kv_rank,
            algebra=algebra,
            n_bands=_port_bands(self.d_model, self.kv_rank, algebra),
        )
        self.register_module("kv_down_rot", None)

        if self.nope_dim > 0:
            self.q_nope = ConserverLinear(
                self.d_model,
                self.n_heads * self.nope_dim,
                algebra=algebra,
                n_bands=_port_bands(self.d_model, self.n_heads * self.nope_dim, algebra),
            )
            self.k_up_nope = ConserverLinear(
                self.kv_rank,
                self.n_heads * self.nope_dim,
                algebra=algebra,
                n_bands=_port_bands(self.kv_rank, self.n_heads * self.nope_dim, algebra),
            )
        else:
            self.register_module("q_nope", None)
            self.register_module("k_up_nope", None)

        if self.rot_dim > 0:
            if self.kv_rank < 2:
                raise ValueError(
                    f"kv_rank={self.kv_rank} must be >= 2 when rot_dim={self.rot_dim} > 0."
                )
            self.rot_kv_dim = (self.kv_rank // 2) * 2
            max_rot_b = math.gcd(
                math.gcd(self.d_model // 2, self.rot_dim // 2),
                self.rot_kv_dim // 2,
            )
            if n_bands is not None and int(n_bands) >= 1 and max_rot_b % int(n_bands) == 0:
                eff_rot_bands = int(n_bands)
            else:
                eff_rot_bands = max(1, max_rot_b)
            self._rot_bands = eff_rot_bands
            self._q_rot_groups = 1
            self._kv_rot_groups = 1
            self.q_rot = ConserverLinear(
                self.d_model,
                self.n_heads * self.rot_dim,
                algebra="complex_band",
                n_bands=eff_rot_bands,
            )
            self.k_up_rot = ConserverLinear(
                self.rot_kv_dim,
                self.n_heads * self.rot_dim,
                algebra="complex_band",
                n_bands=eff_rot_bands,
            )
            self.rope = BandedRotaryEmbedding(
                self.rot_dim,
                base=rope_base,
                use_binary_turns=use_binary_turns,
                n_bands=eff_rot_bands,
            )
        else:
            self.rot_kv_dim = 0
            self._rot_bands = 1
            self._q_rot_groups = 1
            self._kv_rot_groups = 1
            self.register_module("q_rot", None)
            self.register_module("k_up_rot", None)
            self.register_module("rope", None)

        self.v_up = ConserverLinear(
            self.kv_rank,
            self.n_heads * self.head_dim,
            algebra=algebra,
            n_bands=_port_bands(self.kv_rank, self.n_heads * self.head_dim, algebra),
        )
        self.o_proj = ConserverLinear(
            self.n_heads * self.head_dim,
            self.d_model,
            algebra=algebra,
            n_bands=_port_bands(self.n_heads * self.head_dim, self.d_model, algebra),
            init_scale=post_scale,
        )
        self.b_sink = nn.Parameter(torch.zeros(self.n_heads, dtype=torch.float32))
        # Per-loop rotary key co-rotation angle (zero-initialized for step-0 frozen-KV parity, Ch10C)
        self.loop_key_phase = nn.Parameter(
            torch.zeros(self.n_heads, max(1, self.rot_dim // 2), dtype=torch.float32)
        )

        if self.qk_norm:
            self.q_rms = RMSNorm(self.head_dim, isotropic=True)
            self.k_rms = RMSNorm(self.head_dim, isotropic=True)

        if self.use_pi_memory:
            self.fw_beta_logit = nn.Parameter(torch.full((self.n_heads,), float(fw_beta_init)))
            self.fw_gate_logit = nn.Parameter(torch.full((self.n_heads,), -1.0))

        if self.use_spin4_scan:
            self.spin4_proj = nn.Linear(self.d_model, self.n_heads * 8)
            nn.init.normal_(self.spin4_proj.weight, mean=0.0, std=0.35 / math.sqrt(float(self.d_model)))
            with torch.no_grad():
                bias_v = self.spin4_proj.bias.view(self.n_heads, 2, 4)
                bias_v.zero_()
                bias_v[:, :, 0] = 1.5

        if self.use_se3_ipa:
            self.ipa_q_pts = nn.Parameter(torch.randn(self.n_heads, self.ipa_points, 3) * 0.25)
            self.ipa_k_pts = nn.Parameter(torch.randn(self.n_heads, self.ipa_points, 3) * 0.25)
            self.ipa_gamma = nn.Parameter(torch.zeros(self.n_heads))

    @property
    def kv_down_nope(self) -> ConserverLinear:
        return self.kv_down

    @kv_down_nope.setter
    def kv_down_nope(self, val: ConserverLinear) -> None:
        self.kv_down = val

    def fw_beta(self) -> torch.Tensor:
        return 2.0 * torch.sigmoid(promote_at_least_fp32(self.fw_beta_logit))

    def train(self, mode: bool = True) -> "ConserverAttention":
        self._eval_x_proj_cache = None
        self._eval_c_proj_cache = None
        self._absorbed_mla_cache = None
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        self._eval_x_proj_cache = None
        self._eval_c_proj_cache = None
        self._absorbed_mla_cache = None
        super()._load_from_state_dict(*args, **kwargs)

    def _kup_rot_j_commutes(self) -> bool:
        if self.k_up_rot is None or self.k_up_rot.hadamard_in:
            return False
        nb = max(1, int(self._rot_bands))
        if self.k_up_rot.algebra == "complex_band":
            return (self.k_up_rot.n_bands % nb) == 0
        if self.k_up_rot.algebra == "complex_3gemm":
            return nb == 1
        return False

    def _rope_band_cos_sin(
        self,
        coords: torch.Tensor,
        out_dtype: torch.dtype,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if precomputed_rope is not None and precomputed_rope[0].dtype == out_dtype:
            return precomputed_rope[0].unsqueeze(1), precomputed_rope[1].unsqueeze(1)
        assert self.rope is not None
        cos_raw, sin_raw = self.rope.cos_sin(coords, out_dtype=out_dtype)
        nb = max(1, int(self._rot_bands))
        pairs_q = max(1, (self.rot_dim // 2) // nb)
        return cos_raw[..., ::pairs_q], sin_raw[..., ::pairs_q]

    def _compute_rope_band_tables(
        self,
        coords: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(cos_band, sin_band)` of shape `(B, T, eff_rot_bands)`."""
        cos_b, sin_b = self._rope_band_cos_sin(coords, out_dtype)
        return cos_b[:, 0].contiguous(), sin_b[:, 0].contiguous()

    def _rope_cos_sin_q_only(
        self,
        coords: torch.Tensor,
        out_dtype: torch.dtype,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(cos_q, sin_q)` aligned across `eff_rot_bands` frequency bands."""
        cos_band, sin_band = self._rope_band_cos_sin(coords, out_dtype, precomputed_rope)
        pairs_q = max(1, (self.rot_dim // 2) // max(1, int(self._rot_bands)))
        if pairs_q > 1:
            return cos_band.repeat_interleave(pairs_q, dim=-1), sin_band.repeat_interleave(
                pairs_q, dim=-1
            )
        return cos_band, sin_band

    def _rope_cos_sin_pair(
        self,
        coords: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(cos_q, sin_q, cos_kv, sin_kv)` aligned across `eff_rot_bands` frequency bands."""
        nb = max(1, int(self._rot_bands))
        cos_band, sin_band = self._rope_band_cos_sin(coords, out_dtype)
        pairs_q = max(1, (self.rot_dim // 2) // nb)
        cos_q = cos_band.repeat_interleave(pairs_q, dim=-1) if pairs_q > 1 else cos_band
        sin_q = sin_band.repeat_interleave(pairs_q, dim=-1) if pairs_q > 1 else sin_band
        g_kv = max(1, int(self._kv_rot_groups))
        pairs_kv = max(1, (self.rot_kv_dim // (2 * g_kv)) // nb)
        cos_kv = cos_band.squeeze(1).repeat_interleave(pairs_kv, dim=-1)
        sin_kv = sin_band.squeeze(1).repeat_interleave(pairs_kv, dim=-1)
        if g_kv > 1:
            cos_kv = cos_kv.repeat(1, 1, g_kv)
            sin_kv = sin_kv.repeat(1, 1, g_kv)
        return cos_q, sin_q, cos_kv, sin_kv

    @torch.no_grad()
    def fold_kv_hadamard_(self, block_size: int = 32) -> None:
        """Folds `H_{m_in} x I_2` across rotary band multiplicities into `(kv_down, k_up_rot, k_up_nope, v_up)` (`Ch10B`)."""
        if self.kv_rank < 2 or self.kv_rank % block_size != 0:
            raise ValueError(f"kv_rank={self.kv_rank} must be divisible by block_size={block_size}.")

        if self.rot_dim == 0 or self.k_up_rot is None:
            self._absorbed_mla_cache = None
            w_down = self.kv_down.effective_weight()
            w_down_rot = fast_block_walsh_hadamard(
                w_down.transpose(0, 1), block_size=block_size
            ).transpose(0, 1)
            _fold_port_dense_real_(self.kv_down, w_down_rot)

            if self.k_up_nope is not None:
                wk = self.k_up_nope.effective_weight()
                wk_rot = fast_block_walsh_hadamard(wk, block_size=block_size)
                _fold_port_dense_real_(self.k_up_nope, wk_rot)

            wv = self.v_up.effective_weight()
            wv_rot = fast_block_walsh_hadamard(wv, block_size=block_size)
            _fold_port_dense_real_(self.v_up, wv_rot)
            return

        total_bands = max(1, int(self._kv_rot_groups)) * max(1, int(self._rot_bands))
        m_band = (self.rot_kv_dim // 2) // total_bands
        b_m = min(m_band & -m_band, max(1, int(block_size) // 2)) if m_band >= 2 else 1

        def _apply_band_hadamard_last(t: torch.Tensor) -> torch.Tensor:
            if b_m < 2:
                return t
            rot_part = t[..., : self.rot_kv_dim]
            lead = rot_part.shape[:-1]
            rp = rot_part.reshape(*lead, total_bands, m_band, 2).transpose(-2, -1).contiguous()
            rp_h = (
                fast_block_walsh_hadamard(rp, block_size=b_m)
                .transpose(-2, -1)
                .reshape(*lead, self.rot_kv_dim)
            )
            if self.rot_kv_dim == self.kv_rank:
                return rp_h
            return torch.cat((rp_h, t[..., self.rot_kv_dim :]), dim=-1)

        w_down = self.kv_down.effective_weight()
        w_down_rot = _apply_band_hadamard_last(w_down.transpose(0, 1)).transpose(0, 1)
        _fold_port_dense_real_(self.kv_down, w_down_rot)

        if self.k_up_nope is not None:
            wk = self.k_up_nope.effective_weight()
            _fold_port_dense_real_(self.k_up_nope, _apply_band_hadamard_last(wk))

        wv = self.v_up.effective_weight()
        _fold_port_dense_real_(self.v_up, _apply_band_hadamard_last(wv))

        if b_m >= 2:
            wr_eff, wi_eff = self.k_up_rot._compute_effective_tensors(torch.float32)
            if self.k_up_rot.algebra == "complex_band":
                wr_h = fast_block_walsh_hadamard(wr_eff, block_size=b_m)
                wi_h = fast_block_walsh_hadamard(wi_eff, block_size=b_m)
            else:
                wr_h = fast_block_walsh_hadamard(
                    wr_eff.reshape(wr_eff.shape[0], total_bands, m_band), block_size=b_m
                ).reshape_as(wr_eff)
                wi_h = fast_block_walsh_hadamard(
                    wi_eff.reshape(wi_eff.shape[0], total_bands, m_band), block_size=b_m
                ).reshape_as(wi_eff)
            self.k_up_rot.stiefel = False
            self.k_up_rot.gain.fill_(1.0)
            self.k_up_rot.w_real.copy_(wr_h.to(self.k_up_rot.w_real.dtype))
            self.k_up_rot.w_imag.copy_(wi_h.to(self.k_up_rot.w_imag.dtype))
            self.k_up_rot.invalidate_cache()
        self._absorbed_mla_cache = None

    def _reshape_q_rot_band_to_head(
        self,
        qr_raw: torch.Tensor,
        bsz: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Unpacks `(B, T, groups, n_bands, H // groups, rot_dim // n_bands)` into `(B, H, T, rot_dim)`."""
        nb = max(1, int(self._rot_bands))
        groups = max(1, int(self._q_rot_groups))
        if nb > 1 or groups > 1:
            band_rot = self.rot_dim // nb
            h_per_group = self.n_heads // groups
            return (
                qr_raw.view(bsz, seq_len, groups, nb, h_per_group, band_rot)
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(bsz, self.n_heads, seq_len, self.rot_dim)
            )
        return qr_raw.view(bsz, seq_len, self.n_heads, self.rot_dim).transpose(1, 2)

    def project_q_only(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Projects only queries `q` on frozen-KV loop passes `lp >= 1` (`(R-1)/R` KV FLOP savings, `Ch10C`)."""
        bsz, seq_len, _ = x.shape
        acc_dt = scalar_accum_dtype(x.dtype)
        q_parts = []
        if self.nope_dim > 0:
            qn = (
                self.q_nope(x)
                .view(bsz, seq_len, self.n_heads, self.nope_dim)
                .transpose(1, 2)
                .to(acc_dt)
            )
            q_parts.append(qn)
        if self.rot_dim > 0:
            x_rot_in = x if (x.is_cuda and self.use_fast_kernel) else x.to(acc_dt)
            qr = self._reshape_q_rot_band_to_head(self.q_rot(x_rot_in), bsz, seq_len).to(acc_dt)
            cos_q, sin_q = self._rope_cos_sin_q_only(coords, acc_dt, precomputed_rope=precomputed_rope)
            qr = apply_banded_rope(qr, cos_q, sin_q)
            q_parts.append(qr)
        q = torch.cat(q_parts, dim=-1) if len(q_parts) > 1 else q_parts[0]
        if self.qk_norm:
            q = self.q_rms(q)
        return q

    def _corotate_frozen_k(
        self, k_frozen: torch.Tensor, loop_idx: int, sign: float = 1.0
    ) -> torch.Tensor:
        """Applies per-loop `SO(2)` key co-rotation `sign * loop_idx * loop_key_phase` to rotary channels."""
        if self.rot_dim <= 0 or loop_idx <= 0:
            return k_frozen
        acc_dt = scalar_accum_dtype(k_frozen.dtype)
        angle = (sign * float(loop_idx)) * self.loop_key_phase.to(acc_dt)  # (H, rot_dim // 2)
        cos_a = torch.cos(angle).unsqueeze(0).unsqueeze(2)  # (1, H, 1, P)
        sin_a = torch.sin(angle).unsqueeze(0).unsqueeze(2)
        kr = k_frozen[..., self.nope_dim :].to(acc_dt)
        kr_pairs = kr.reshape(*kr.shape[:-1], self.rot_dim // 2, 2)
        k0, k1 = kr_pairs[..., 0], kr_pairs[..., 1]
        r0 = cos_a * k0 - sin_a * k1
        r1 = sin_a * k0 + cos_a * k1
        kr_rot = torch.stack((r0, r1), dim=-1).flatten(-2).to(k_frozen.dtype)
        if self.nope_dim == 0:
            return kr_rot
        return torch.cat((k_frozen[..., : self.nope_dim], kr_rot), dim=-1)

    def _project_fused_real_pair(
        self,
        inp: torch.Tensor,
        port_a: ConserverLinear,
        port_b: Optional[ConserverLinear],
        cache_attr: str,
        split_dim: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if (
            inp.is_cuda
            and self.use_fast_kernel
            and self.nope_dim > 0
            and port_b is not None
            and len(port_a._forward_hooks) == 0
            and len(port_b._forward_hooks) == 0
            and len(port_a._forward_pre_hooks) == 0
            and len(port_b._forward_pre_hooks) == 0
            and port_a.algebra == "real"
            and port_b.algebra == "real"
            and port_a.hadamard_in == port_b.hadamard_in
            and port_a.hadamard_block_size == port_b.hadamard_block_size
        ):
            inp_h = port_a.apply_cached_hadamard(inp) if port_a.hadamard_in else inp
            can_cache = (not self.training) and (not torch.is_grad_enabled())
            cached = getattr(self, cache_attr, None) if can_cache else None
            va = port_a._param_versions() if can_cache else ()
            vb = port_b._param_versions() if can_cache else ()
            if (
                can_cache
                and cached is not None
                and cached[0] == va
                and cached[1] == vb
                and cached[2] == inp_h.dtype
                and cached[3] == inp_h.device
            ):
                w_cat = cached[4]
            else:
                (w_a,) = port_a._compute_effective_tensors(inp_h.dtype)
                (w_b,) = port_b._compute_effective_tensors(inp_h.dtype)
                w_cat = torch.cat((w_a.to(inp_h.dtype), w_b.to(inp_h.dtype)), dim=0)
                if can_cache:
                    setattr(self, cache_attr, (va, vb, inp_h.dtype, inp_h.device, w_cat.detach()))
            out = F.linear(inp_h, w_cat)
            return out[..., :split_dim], out[..., split_dim:]
        out_a = port_a(inp)
        out_b = port_b(inp) if (self.nope_dim > 0 and port_b is not None) else None
        return out_a, out_b

    def _project_x_to_c_and_qn(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self._project_fused_real_pair(
            x, self.kv_down, self.q_nope, "_eval_x_proj_cache", self.kv_rank
        )

    def _project_c_to_v_and_kn(
        self, c_for_nv: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self._project_fused_real_pair(
            c_for_nv, self.v_up, self.k_up_nope, "_eval_c_proj_cache", self.n_heads * self.head_dim
        )

    def project_qkv(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        need_c_tilde: bool = True,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projects `x` into `(q, k, v, c_tilde)` via a single rotary-latent `Complex-MLA` cache (`Ch10B`)."""
        bsz, seq_len, _ = x.shape
        acc_dt = scalar_accum_dtype(x.dtype)
        c_raw, qn_flat = self._project_x_to_c_and_qn(x)

        fast_cuda_rot = (
            x.is_cuda
            and self.use_fast_kernel
            and self.rot_dim > 0
            and self._kv_rot_groups == 1
            and self._kup_rot_j_commutes()
            and (not coords.requires_grad)
        )

        if fast_cuda_rot:
            if need_c_tilde:
                cos_q, sin_q, cos_kv, sin_kv = self._rope_cos_sin_pair(coords, acc_dt)
                c_rot_in = c_raw[..., : self.rot_kv_dim].to(acc_dt)
                c_tilde_rot_s = apply_banded_rope(c_rot_in, cos_kv, sin_kv)
                if self.rot_kv_dim == self.kv_rank:
                    c_tilde = c_tilde_rot_s.to(c_raw.dtype)
                else:
                    c_tilde = torch.cat(
                        (c_tilde_rot_s, c_raw[..., self.rot_kv_dim :].to(acc_dt)), dim=-1
                    ).to(c_raw.dtype)
            else:
                cos_q, sin_q = self._rope_cos_sin_q_only(
                    coords, acc_dt, precomputed_rope=precomputed_rope
                )
                c_tilde = c_raw
            c_tilde_rot = None
            c_for_nv = c_raw
        elif self.rot_dim > 0:
            assert self.k_up_rot is not None
            cos_q, sin_q, cos_kv, sin_kv = self._rope_cos_sin_pair(coords, acc_dt)
            c_rot_in = c_raw[..., : self.rot_kv_dim].to(acc_dt)
            c_tilde_rot = apply_banded_rope(c_rot_in, cos_kv, sin_kv)
            if self.rot_kv_dim == self.kv_rank:
                c_tilde_acc = c_tilde_rot
                c_unrot_acc = apply_banded_rope(c_tilde_rot, cos_kv, -sin_kv)
            else:
                tail = c_raw[..., self.rot_kv_dim :].to(acc_dt)
                c_tilde_acc = torch.cat((c_tilde_rot, tail), dim=-1)
                c_unrot_acc = torch.cat(
                    (apply_banded_rope(c_tilde_rot, cos_kv, -sin_kv), tail), dim=-1
                )
            c_for_nv = c_unrot_acc.to(c_raw.dtype)
            c_tilde = c_tilde_acc.to(c_raw.dtype)
        else:
            cos_q = sin_q = None
            c_tilde_rot = None
            c_for_nv = c_raw
            c_tilde = c_raw

        v_flat, kn_flat = self._project_c_to_v_and_kn(c_for_nv)
        v = v_flat.unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)

        q_parts = []
        k_parts = []
        if self.nope_dim > 0 and qn_flat is not None and kn_flat is not None:
            qn = qn_flat.unflatten(-1, (self.n_heads, self.nope_dim)).transpose(1, 2).to(acc_dt)
            kn = kn_flat.unflatten(-1, (self.n_heads, self.nope_dim)).transpose(1, 2).to(acc_dt)
            q_parts.append(qn)
            k_parts.append(kn)

        if fast_cuda_rot and cos_q is not None and sin_q is not None:
            assert self.k_up_rot is not None
            u_q = self._reshape_q_rot_band_to_head(self.q_rot(x), bsz, seq_len).to(acc_dt)
            u_k = self._reshape_q_rot_band_to_head(
                self.k_up_rot(c_raw[..., : self.rot_kv_dim]), bsz, seq_len
            ).to(acc_dt)
            q_parts.append(apply_banded_rope(u_q, cos_q, sin_q))
            k_parts.append(apply_banded_rope(u_k, cos_q, sin_q))
        elif self.rot_dim > 0 and cos_q is not None and sin_q is not None and c_tilde_rot is not None:
            x_rot_in = x.to(acc_dt)
            qr = self._reshape_q_rot_band_to_head(self.q_rot(x_rot_in), bsz, seq_len)
            qr = apply_banded_rope(qr, cos_q, sin_q)
            kr = self._reshape_q_rot_band_to_head(self.k_up_rot(c_tilde_rot), bsz, seq_len)
            q_parts.append(qr)
            k_parts.append(kr)

        q = torch.cat(q_parts, dim=-1) if len(q_parts) > 1 else q_parts[0]
        k = torch.cat(k_parts, dim=-1) if len(k_parts) > 1 else k_parts[0]

        if self.qk_norm:
            q = self.q_rms(q)
            k = self.k_rms(k)
        return q, k, v, c_tilde

    def _compute_spin4_rotors(
        self,
        x: torch.Tensor,
        compute_lambda: float = 0.0,
        q: Optional[torch.Tensor] = None,
        k: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        acc_dt = scalar_accum_dtype(x.dtype)
        raw = self.spin4_proj(x.to(self.spin4_proj.weight.dtype)).to(acc_dt)
        raw = raw.view(bsz, seq_len, self.n_heads, 2, 4).permute(0, 2, 1, 3, 4)
        ql_raw = raw[..., 0, :]
        qr_raw = raw[..., 1, :]
        if compute_lambda > 0.0:
            # Axis 3 of Compute Transistor: gate Spin(4) rotor angle on local query-key novelty ||q_t - k_t||_2^2 (Ch13B)
            if q is not None and k is not None:
                qf = q.to(acc_dt)
                kf = k.to(acc_dt)
                ang_gate = endogenous_compute_gate(
                    qf - kf, compute_lambda=compute_lambda, carrier_ref=kf
                ).to(acc_dt)
            else:
                ang_gate = endogenous_compute_gate(x, compute_lambda=compute_lambda).to(acc_dt).unsqueeze(1)
            ql_w = (1.0 - ang_gate) + ang_gate * ql_raw[..., :1]
            qr_w = (1.0 - ang_gate) + ang_gate * qr_raw[..., :1]
            ql_raw = torch.cat((ql_w, ql_raw[..., 1:] * ang_gate), dim=-1)
            qr_raw = torch.cat((qr_w, qr_raw[..., 1:] * ang_gate), dim=-1)
        return quat_normalize_s3(ql_raw), quat_normalize_s3(qr_raw)

    def _apply_pi_memory_write(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        vm_token: Optional[torch.Tensor],
        is_causal: bool,
        return_aux: bool,
        init_state: Optional[torch.Tensor] = None,
        want_state: bool = False,
    ) -> Tuple[object, ...]:
        if not (self.use_pi_memory and is_causal):
            if want_state:
                return v, None, None, None, None
            return v, None, None, None
        need_next = bool(want_state or return_aux)
        pi_res = chunk_parallel_pi_memory(
            q,
            k,
            v,
            self.fw_beta(),
            init_state=init_state,
            valid_mask=vm_token,
            mode=self.pi_memory_mode,
            return_state=need_next,
            return_post_pred=True,
            return_frozen_state=return_aux,
        )
        if need_next and return_aux:
            pi_out, post_pred, next_pi_state, pi_frozen_state = pi_res
        elif need_next:
            pi_out, post_pred, next_pi_state = pi_res
            pi_frozen_state = None
        elif return_aux:
            pi_out, post_pred, pi_frozen_state = pi_res
            next_pi_state = None
        else:
            pi_out, post_pred = pi_res
            pi_frozen_state = None
            next_pi_state = None
        gate = torch.sigmoid(self.fw_gate_logit.to(v.dtype)).view(1, self.n_heads, 1, 1)
        v_sdpa = v - gate * post_pred.to(v.dtype)
        if want_state:
            return v_sdpa, pi_out, gate, pi_frozen_state, next_pi_state
        return v_sdpa, pi_out, gate, pi_frozen_state

    def forward(
        self,
        x: torch.Tensor,
        coords: torch.Tensor,
        log_vol: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        is_causal: bool = True,
        se3_pos: Optional[torch.Tensor] = None,
        se3_quat: Optional[torch.Tensor] = None,
        pair_bias: Optional[torch.Tensor] = None,
        frozen_kv: Optional[Tuple[object, ...]] = None,
        loop_idx: int = 0,
        compute_lambda: float = 0.0,
        return_aux: bool = False,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pi_memory_state: Optional[torch.Tensor] = None,
        return_pi_memory_state: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Any]:
        bsz, seq_len, _ = x.shape
        vm_token = (
            valid_mask
            if (valid_mask is None or valid_mask.ndim == 2)
            else valid_mask.reshape(bsz, -1, seq_len).any(dim=1)
        )
        can_fuse_qk_rope = (
            frozen_kv is None
            and HAS_TRITON
            and self.use_fast_kernel
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
            and seq_len > 0
            and bsz > 0
            and self.rot_dim > 0
            and self._q_rot_groups == 1
            and self._kv_rot_groups == 1
            and self._kup_rot_j_commutes()
            and (not coords.requires_grad)
            and (not self.use_spin4_scan)
            and (not (self.use_hyperbolic_qk and self.hyperbolic_dim > 0 and self.hyperbolic_dim <= self.nope_dim))
            and (not (self.use_se3_ipa and se3_pos is not None and se3_quat is not None))
            and pair_bias is None
            and ((not self.qk_norm) or (self.q_rms.isotropic and self.k_rms.isotropic))
        )
        if can_fuse_qk_rope:
            assert self.k_up_rot is not None
            c_raw, qn_flat = self._project_x_to_c_and_qn(x)
            v_flat, kn_flat = self._project_c_to_v_and_kn(c_raw)
            v = v_flat.unflatten(-1, (self.n_heads, self.head_dim)).transpose(1, 2)
            u_q = self.q_rot(x)
            u_k = self.k_up_rot(c_raw[..., : self.rot_kv_dim])
            if precomputed_rope is not None and precomputed_rope[0].dtype == torch.float32:
                cos_b, sin_b = precomputed_rope
            else:
                cos_b, sin_b = self._compute_rope_band_tables(coords, torch.float32)
            qk_dt = v.dtype if (not return_aux and not (self.use_pi_memory and is_causal)) else torch.float32
            nb = max(1, int(self._rot_bands))
            q = TritonFusedQKRopeNormFn.apply(
                qn_flat,
                u_q,
                cos_b,
                sin_b,
                self.q_rms.weight if self.qk_norm else None,
                self.q_rms.eps if self.qk_norm else 1e-5,
                self.n_heads,
                self.nope_dim,
                self.rot_dim,
                nb,
                qk_dt,
            )
            k = TritonFusedQKRopeNormFn.apply(
                kn_flat,
                u_k,
                cos_b,
                sin_b,
                self.k_rms.weight if self.qk_norm else None,
                self.k_rms.eps if self.qk_norm else 1e-5,
                self.n_heads,
                self.nope_dim,
                self.rot_dim,
                nb,
                qk_dt,
            )
            want_pi_state = bool(return_pi_memory_state or return_aux)
            pi_write_out = self._apply_pi_memory_write(
                q,
                k,
                v,
                vm_token,
                is_causal,
                return_aux,
                init_state=pi_memory_state,
                want_state=want_pi_state,
            )
            if want_pi_state:
                v_sdpa, pi_out, gate, pi_frozen_state, next_pi_state = pi_write_out  # type: ignore[misc]
            else:
                v_sdpa, pi_out, gate, pi_frozen_state = pi_write_out  # type: ignore[misc]
                next_pi_state = None
            raw_kv_for_cache: Tuple[object, ...] = (k, v_sdpa, None, None, pi_frozen_state)
        elif frozen_kv is None:
            q, k_base, v, _ = self.project_qkv(
                x, coords, need_c_tilde=False, precomputed_rope=precomputed_rope
            )
            if self.use_spin4_scan:
                ql_step, qr_step = self._compute_spin4_rotors(
                    x, compute_lambda=compute_lambda, q=q, k=k_base
                )
                ql_cum, qr_cum = spin4_associative_scan(ql_step, qr_step)
                q = _spin4_act_blocks(ql_cum, qr_cum, q)
                k = _spin4_act_blocks(ql_cum, qr_cum, k_base)
            else:
                ql_cum = None
                qr_cum = None
                k = k_base

            want_pi_state = bool(return_pi_memory_state or return_aux)
            pi_write_out = self._apply_pi_memory_write(
                q,
                k,
                v,
                vm_token,
                is_causal,
                return_aux,
                init_state=pi_memory_state,
                want_state=want_pi_state,
            )
            if want_pi_state:
                v_sdpa, pi_out, gate, pi_frozen_state, next_pi_state = pi_write_out  # type: ignore[misc]
            else:
                v_sdpa, pi_out, gate, pi_frozen_state = pi_write_out  # type: ignore[misc]
                next_pi_state = None
            raw_kv_for_cache = (k_base, v_sdpa, ql_cum, qr_cum, pi_frozen_state)
        else:
            next_pi_state = None
            if len(frozen_kv) == 2:
                k_base, v_sdpa = frozen_kv  # type: ignore[misc]
                ql_cum = None
                qr_cum = None
                pi_frozen_state = None
            else:
                k_base, v_sdpa, ql_cum, qr_cum, pi_frozen_state = frozen_kv  # type: ignore[misc]
            q = self.project_q_only(x, coords, precomputed_rope=precomputed_rope)
            k = self._corotate_frozen_k(k_base, loop_idx=max(1, loop_idx))
            if self.use_spin4_scan:
                if ql_cum is not None and qr_cum is not None:
                    q = _spin4_act_blocks(ql_cum, qr_cum, q)
                    k = _spin4_act_blocks(ql_cum, qr_cum, k)
                else:
                    ql_step, qr_step = self._compute_spin4_rotors(
                        x, compute_lambda=compute_lambda, q=q, k=k
                    )
                    ql_c, qr_c = spin4_associative_scan(ql_step, qr_step)
                    q = _spin4_act_blocks(ql_c, qr_c, q)
                    k = _spin4_act_blocks(ql_c, qr_c, k)

            if self.use_pi_memory and is_causal:
                gate = torch.sigmoid(self.fw_gate_logit.to(v_sdpa.dtype)).view(
                    1, self.n_heads, 1, 1
                )
                if pi_frozen_state is not None:
                    pi_out = _read_frozen_pi_state(q, pi_frozen_state, out_dtype=v_sdpa.dtype)
                else:
                    pi_out = chunk_parallel_pi_memory(
                        q,
                        k,
                        v_sdpa,
                        self.fw_beta(),
                        valid_mask=vm_token,
                        mode=self.pi_memory_mode,
                    )
            else:
                pi_out = None
                gate = None
            raw_kv_for_cache = frozen_kv

        q_sdpa, k_sdpa = self._apply_hyperbolic_qk_if_enabled(q, k)
        explicit_scale = 1.0 / math.sqrt(float(self.head_dim))

        if self.use_se3_ipa and se3_pos is not None and se3_quat is not None:
            q_sdpa, k_sdpa = append_se3_protein_ipa_channels(
                q_sdpa,
                k_sdpa,
                se3_pos,
                se3_quat,
                self.ipa_q_pts,
                self.ipa_k_pts,
                self.ipa_gamma,
                valid_mask=vm_token,
            )

        effective_lv = log_vol
        if pair_bias is not None:
            acc_dt = scalar_accum_dtype(x.dtype)
            pb = pair_bias.to(acc_dt)
            if log_vol is not None:
                pb = pb + log_vol.to(acc_dt).unsqueeze(1).unsqueeze(2)
            effective_lv = pb

        # Measure-aware Helmholtz horizon sink in batch forward matching Ch11 Riemann invariance
        sink_acc_dt = scalar_accum_dtype(x.dtype)
        if log_vol is None and valid_mask is None:
            horizon_ratio = max(1.0, float(seq_len) / float(self.train_ctx_len))
            b_sink_eff = (
                self.b_sink.to(sink_acc_dt) + math.log(horizon_ratio)
                if horizon_ratio > 1.0
                else self.b_sink
            )
        else:
            log_ctx = math.log(float(self.train_ctx_len))
            if log_vol is not None:
                lv_key = (
                    log_vol.to(sink_acc_dt)
                    if log_vol.ndim == 2
                    else log_vol.reshape(bsz, -1, seq_len)[:, 0, :].to(sink_acc_dt)
                )
                if seq_len == 0:
                    log_horizon = torch.zeros(bsz, dtype=sink_acc_dt, device=x.device)
                elif vm_token is not None:
                    any_valid = vm_token.any(dim=-1)
                    lv_masked = torch.where(
                        vm_token, lv_key, torch.full_like(lv_key, float("-inf"))
                    )
                    lv_safe = torch.where(
                        any_valid.unsqueeze(-1), lv_masked, torch.zeros_like(lv_key)
                    )
                    log_meas = scalar_logsumexp(lv_safe, dim=-1)
                    raw_lh = log_meas - log_ctx
                    eff_lh = raw_lh.clamp_min(0.0) if is_causal else raw_lh
                    log_horizon = torch.where(
                        any_valid,
                        eff_lh,
                        torch.zeros_like(log_meas),
                    )
                else:
                    log_meas = scalar_logsumexp(lv_key, dim=-1)
                    raw_lh = log_meas - log_ctx
                    eff_lh = raw_lh.clamp_min(0.0) if is_causal else raw_lh
                    log_horizon = eff_lh
            else:
                assert vm_token is not None
                valid_cnt = vm_token.to(sink_acc_dt).sum(dim=-1)
                log_horizon = torch.log((valid_cnt / float(self.train_ctx_len)).clamp_min(1.0))
            b_sink_eff = self.b_sink.to(sink_acc_dt).unsqueeze(0) + log_horizon.unsqueeze(-1)

        if self.training and torch.is_grad_enabled():
            z_idle = 0.0 * self.loop_key_phase.to(sink_acc_dt).sum()
            if self.use_pi_memory and not is_causal:
                z_idle = z_idle + 0.0 * (
                    self.fw_beta_logit.to(sink_acc_dt).sum()
                    + self.fw_gate_logit.to(sink_acc_dt).sum()
                )
            if self.use_se3_ipa and (se3_pos is None or se3_quat is None):
                z_idle = z_idle + 0.0 * (
                    self.ipa_q_pts.to(sink_acc_dt).sum()
                    + self.ipa_k_pts.to(sink_acc_dt).sum()
                    + self.ipa_gamma.to(sink_acc_dt).sum()
                )
            b_sink_eff = b_sink_eff.to(sink_acc_dt) + z_idle

        q_kern = q_sdpa.to(v_sdpa.dtype) if (self.use_fast_kernel and pair_bias is None) else q_sdpa
        k_kern = k_sdpa.to(v_sdpa.dtype) if (self.use_fast_kernel and pair_bias is None) else k_sdpa

        attn_out, p_sink = safe_sdpa(
            q_kern,
            k_kern,
            v_sdpa,
            b_sink_eff,
            log_vol=effective_lv,
            valid_mask=valid_mask,
            is_causal=is_causal,
            swa_window=self.swa_window,
            anchor_tokens=self.anchor_tokens,
            scale=explicit_scale,
            use_fast_kernel=self.use_fast_kernel and pair_bias is None,
        )

        if pi_out is not None and gate is not None:
            attn_out = attn_out + gate.to(attn_out.dtype) * pi_out.to(attn_out.dtype)

        merged = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        proj_out = self.o_proj(merged.to(x.dtype))
        if return_aux:
            aux_dict: dict[str, Any] = {"p_sink": p_sink, "kv": raw_kv_for_cache}
            if next_pi_state is not None:
                aux_dict["pi_memory_state"] = next_pi_state
            return proj_out, aux_dict
        if return_pi_memory_state:
            return proj_out, next_pi_state
        return proj_out

    def init_stream_cache(
        self,
        batch_size: int,
        window_size: int = 256,
        max_landmarks: int = 64,
        train_ctx_len: int = 256,
        dilate_pre: int = 0,
        dilate_post: int = 0,
        compress_kv: bool = False,
        quantize_int4: bool = False,
        int4_block_size: int = 32,
        min_surprise_floor: float = 0.0,
        surprise_z_threshold: float = 0.0,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> SurpriseStreamCache:
        """Allocates a fixed-capacity `Complex-MLA` `SurpriseStreamCache` for `O(1)` infinite-horizon inference.

        Keys and values are always stored in the unified `kv_rank` rotary-equivariant latent bank
        `(win_c_kv, land_c_kv)` (`Ch10B`); setting `compress_kv=True` with `quantize_int4=True`
        additionally enables Hadamard-rotated `INT4` latent quantization (`Ch18`).
        """
        dev = self.b_sink.device if device is None else torch.device(device)
        w = max(1, int(window_size))
        m = max(0, int(max_landmarks))
        d_pre = max(0, min(w, int(dilate_pre)))
        d_post = max(0, int(dilate_post))

        use_i4 = bool(compress_kv and quantize_int4)
        c_dt = torch.int8 if use_i4 else dtype

        def _unit_spin4_pair(n_slots: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
            if not self.use_spin4_scan:
                return None, None
            ql = torch.zeros(batch_size, self.n_heads, n_slots, 4, dtype=torch.float32, device=dev)
            qr = torch.zeros(batch_size, self.n_heads, n_slots, 4, dtype=torch.float32, device=dev)
            ql[..., 0] = 1.0
            qr[..., 0] = 1.0
            return ql, qr

        def _alloc_bank(n_slots: int):
            c_kv = torch.zeros(batch_size, n_slots, self.kv_rank, dtype=c_dt, device=dev)
            coords_b = torch.zeros(batch_size, n_slots, 1, dtype=torch.int64, device=dev)
            c_scale = (
                torch.ones(batch_size, n_slots, 1, dtype=torch.float16, device=dev)
                if use_i4
                else None
            )
            pi_sub = (
                torch.zeros(batch_size, self.n_heads, n_slots, self.head_dim, dtype=dtype, device=dev)
                if self.use_pi_memory
                else None
            )
            s4_ql, s4_qr = _unit_spin4_pair(n_slots)
            return c_kv, coords_b, c_scale, pi_sub, s4_ql, s4_qr

        win_c_kv, win_coords, win_c_scale, win_pi_sub, win_spin4_ql, win_spin4_qr = _alloc_bank(w)
        land_c_kv, land_coords, land_c_scale, land_pi_sub, land_spin4_ql, land_spin4_qr = (
            _alloc_bank(m)
        )
        spin_ql, spin_qr = _unit_spin4_pair(1)

        lv_dt = scalar_accum_dtype(dtype)
        return SurpriseStreamCache(
            window_size=w,
            max_landmarks=m,
            train_ctx_len=max(1, int(train_ctx_len)),
            win_c_kv=win_c_kv,
            win_coords=win_coords,
            win_log_vol=torch.zeros(batch_size, w, dtype=lv_dt, device=dev),
            win_valid=torch.zeros(batch_size, w, dtype=torch.bool, device=dev),
            win_surprise=torch.full((batch_size, w), -1e30, dtype=torch.float32, device=dev),
            land_c_kv=land_c_kv,
            land_coords=land_coords,
            land_log_vol=torch.zeros(batch_size, m, dtype=lv_dt, device=dev),
            land_mass=fp64_solver_zeros(batch_size, m, device=dev),
            land_surprise=torch.full((batch_size, m), -1e30, dtype=torch.float32, device=dev),
            land_valid=torch.zeros(batch_size, m, dtype=torch.bool, device=dev),
            pending_evicted_mass=fp64_solver_zeros(batch_size, device=dev),
            evicted_k_bar=torch.zeros(
                batch_size, self.n_heads, 1, self.head_dim, dtype=torch.float32, device=dev
            ),
            evicted_v_bar=torch.zeros(
                batch_size, self.n_heads, 1, self.head_dim, dtype=torch.float32, device=dev
            ),
            state_s=torch.zeros(
                batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=dev
            ),
            surp_count=fp64_solver_zeros(batch_size, device=dev),
            surp_shift=fp64_solver_zeros(batch_size, device=dev),
            surp_sum=fp64_solver_zeros(batch_size, device=dev),
            surp_sq_sum=fp64_solver_zeros(batch_size, device=dev),
            kv_dtype=dtype,
            stream_pos=0,
            dilate_pre=d_pre,
            dilate_post=d_post,
            post_surp_hist=(
                torch.full((batch_size, d_post), -1e30, dtype=torch.float32, device=dev)
                if d_post > 0
                else None
            ),
            compress_kv=bool(compress_kv),
            quantize_int4=use_i4,
            int4_block_size=int(int4_block_size),
            win_c_kv_scale=win_c_scale,
            win_k_rot=None,
            win_pi_sub=win_pi_sub,
            win_spin4_ql=win_spin4_ql,
            win_spin4_qr=win_spin4_qr,
            land_c_kv_scale=land_c_scale,
            land_k_rot=None,
            land_pi_sub=land_pi_sub,
            land_spin4_ql=land_spin4_ql,
            land_spin4_qr=land_spin4_qr,
            win_k=None,
            win_v=None,
            land_k=None,
            land_v=None,
            spin4_ql=spin_ql,
            spin4_qr=spin_qr,
            cum_measure=fp64_solver_zeros(batch_size, device=dev),
            pass_caches=None,
            min_surprise_floor=float(min_surprise_floor),
            surprise_z_threshold=float(surprise_z_threshold),
        )

    def _expand_compressed_bank(
        self,
        c_kv_bank: torch.Tensor,
        c_scale_bank: Optional[torch.Tensor],
        coords_bank: torch.Tensor,
        quantize_int4: bool,
        int4_block: int,
        target_dtype: torch.dtype,
        v_dtype: Optional[torch.dtype] = None,
        pi_sub_bank: Optional[torch.Tensor] = None,
        spin4_ql_bank: Optional[torch.Tensor] = None,
        spin4_qr_bank: Optional[torch.Tensor] = None,
        corotate_loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_slots, _ = c_kv_bank.shape
        v_dt = target_dtype if v_dtype is None else v_dtype
        if n_slots == 0:
            empty_k = torch.zeros(
                bsz, self.n_heads, 0, self.head_dim, dtype=target_dtype, device=c_kv_bank.device
            )
            empty_v = torch.zeros(
                bsz, self.n_heads, 0, self.head_dim, dtype=v_dt, device=c_kv_bank.device
            )
            return empty_k, empty_v

        acc_dt = scalar_accum_dtype(target_dtype)
        port_dt = self.v_up.gain.dtype
        nv_in_dt = port_dt if port_dt in (torch.float16, torch.bfloat16) else target_dtype
        if quantize_int4 and c_scale_bank is not None:
            c_tilde = dequantize_kv_hadamard_int4(
                c_kv_bank, c_scale_bank, block_size=int4_block, out_dtype=acc_dt
            )
        else:
            c_tilde = c_kv_bank.to(acc_dt)

        if self.rot_dim > 0:
            assert self.k_up_rot is not None
            _, _, cos_kv, sin_kv = self._rope_cos_sin_pair(coords_bank, acc_dt)
            c_tilde_rot = c_tilde[..., : self.rot_kv_dim]
            c_unrot_rot = apply_banded_rope(c_tilde_rot, cos_kv, -sin_kv)
            c_unrot = (
                c_unrot_rot
                if self.rot_kv_dim == self.kv_rank
                else torch.cat((c_unrot_rot, c_tilde[..., self.rot_kv_dim :]), dim=-1)
            )
            c_nv = c_unrot.to(nv_in_dt)
            kr = self._reshape_q_rot_band_to_head(self.k_up_rot(c_tilde_rot), bsz, n_slots).to(
                target_dtype
            )
        else:
            c_nv = c_tilde.to(nv_in_dt)
            kr = None

        v_rec = self.v_up(c_nv).view(bsz, n_slots, self.n_heads, self.head_dim).transpose(1, 2)
        if pi_sub_bank is not None:
            v_rec = (promote_at_least_fp32(v_rec) - promote_at_least_fp32(pi_sub_bank)).to(v_dt)
        else:
            v_rec = v_rec.to(v_dt)

        k_parts = []
        if self.nope_dim > 0:
            kn = (
                self.k_up_nope(c_nv)
                .view(bsz, n_slots, self.n_heads, self.nope_dim)
                .transpose(1, 2)
                .to(target_dtype)
            )
            k_parts.append(kn)
        if kr is not None:
            k_parts.append(kr)
        k_rec = torch.cat(k_parts, dim=-1) if len(k_parts) > 1 else k_parts[0]
        if self.qk_norm:
            k_rec = self.k_rms(k_rec)
        if corotate_loop_idx > 0:
            k_rec = self._corotate_frozen_k(k_rec, loop_idx=corotate_loop_idx)
        if spin4_ql_bank is not None and spin4_qr_bank is not None:
            k_rec = _spin4_act_blocks(spin4_ql_bank, spin4_qr_bank, k_rec)
        return k_rec.to(target_dtype), v_rec

    def _apply_hyperbolic_qk_if_enabled(
        self, q_in: torch.Tensor, k_in: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.use_hyperbolic_qk and self.hyperbolic_dim > 0 and self.hyperbolic_dim <= self.nope_dim:
            hd = self.hyperbolic_dim
            qh, kh = project_hyperbolic_lorentz_qk(q_in[..., :hd], k_in[..., :hd])
            return torch.cat((qh, q_in[..., hd:]), dim=-1), torch.cat((kh, k_in[..., hd:]), dim=-1)
        return q_in, k_in

    def _assemble_active_stream_banks(
        self,
        cache: SurpriseStreamCache,
        q_dtype: torch.dtype,
        v_dtype: torch.dtype,
        corotate_loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = cache.win_c_kv.shape[0]
        dev = cache.win_c_kv.device
        m_cap = cache.max_landmarks

        win_k_use, win_v_use = self._expand_compressed_bank(
            cache.win_c_kv,
            cache.win_c_kv_scale,
            cache.win_coords,
            cache.quantize_int4,
            cache.int4_block_size,
            q_dtype,
            v_dtype=v_dtype,
            pi_sub_bank=cache.win_pi_sub,
            spin4_ql_bank=cache.win_spin4_ql,
            spin4_qr_bank=cache.win_spin4_qr,
            corotate_loop_idx=corotate_loop_idx,
        )

        k_banks = []
        v_banks = []
        lv_banks = []
        vm_banks = []

        if m_cap > 0:
            land_k_use, land_v_use = self._expand_compressed_bank(
                cache.land_c_kv,
                cache.land_c_kv_scale,
                cache.land_coords,
                cache.quantize_int4,
                cache.int4_block_size,
                q_dtype,
                v_dtype=v_dtype,
                pi_sub_bank=cache.land_pi_sub,
                spin4_ql_bank=cache.land_spin4_ql,
                spin4_qr_bank=cache.land_spin4_qr,
                corotate_loop_idx=corotate_loop_idx,
            )
            k_banks.append(land_k_use)
            v_banks.append(land_v_use)
            lv_banks.append(cache.land_log_vol)
            vm_banks.append(cache.land_valid)

        cent_lv_dt = cache.win_log_vol.dtype
        cent_valid = (cache.pending_evicted_mass > 0.0).unsqueeze(-1)
        cent_lv = torch.where(
            cent_valid,
            torch.log(cache.pending_evicted_mass.clamp_min(1e-30)).to(cent_lv_dt).unsqueeze(-1),
            torch.zeros(bsz, 1, dtype=cent_lv_dt, device=dev),
        )
        ev_k_use = cache.evicted_k_bar.to(q_dtype)
        if corotate_loop_idx > 0 and not self.use_spin4_scan:
            ev_k_use = self._corotate_frozen_k(ev_k_use, loop_idx=corotate_loop_idx)
        k_banks.append(ev_k_use)
        v_banks.append(cache.evicted_v_bar.to(v_dtype))
        lv_banks.append(cent_lv)
        vm_banks.append(cent_valid)

        k_banks.append(win_k_use)
        v_banks.append(win_v_use)
        lv_banks.append(cache.win_log_vol)
        vm_banks.append(cache.win_valid)

        return (
            torch.cat(k_banks, dim=2),
            torch.cat(v_banks, dim=2),
            torch.cat(lv_banks, dim=1),
            torch.cat(vm_banks, dim=1),
        )

    def _get_absorbed_mla_weights(
        self, cdtype: torch.dtype
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]:
        """Returns cached `(w_k_nope_h, w_k_rot_h, w_v_up_h)` for exact matrix-absorbed `T_q=1` decode (`Ch10B`)."""
        ver_parts: list[int] = list(self.v_up._param_versions())
        if self.k_up_nope is not None:
            ver_parts.extend(self.k_up_nope._param_versions())
        if self.k_up_rot is not None:
            ver_parts.extend(self.k_up_rot._param_versions())
        ver_key = (tuple(ver_parts), self.b_sink.device, cdtype)

        can_cache = (not self.training) and (not torch.is_grad_enabled())
        if can_cache and self._absorbed_mla_cache is not None and self._absorbed_mla_cache[0] == ver_key:
            return self._absorbed_mla_cache[1]  # type: ignore[return-value]

        wv_dense = self.v_up.effective_weight(include_hadamard=True).to(cdtype)
        wv_h = wv_dense.view(self.n_heads, self.head_dim, self.kv_rank)

        if self.nope_dim > 0 and self.k_up_nope is not None:
            wk_nope_dense = self.k_up_nope.effective_weight(include_hadamard=True).to(cdtype)
            wk_nope_h: Optional[torch.Tensor] = wk_nope_dense.view(
                self.n_heads, self.nope_dim, self.kv_rank
            )
        else:
            wk_nope_h = None

        if self.rot_dim > 0 and self.k_up_rot is not None:
            wkr_dense = self.k_up_rot.effective_weight(include_hadamard=True).to(cdtype)
            nb = max(1, int(self._rot_bands))
            groups = max(1, int(self._q_rot_groups))
            if nb > 1 or groups > 1:
                band_rot = self.rot_dim // nb
                h_per_group = self.n_heads // groups
                wk_rot_h: Optional[torch.Tensor] = (
                    wkr_dense.view(groups, nb, h_per_group, band_rot, self.rot_kv_dim)
                    .permute(0, 2, 1, 3, 4)
                    .reshape(self.n_heads, self.rot_dim, self.rot_kv_dim)
                )
            else:
                wk_rot_h = wkr_dense.view(self.n_heads, self.rot_dim, self.rot_kv_dim)
        else:
            wk_rot_h = None

        res = (wk_nope_h, wk_rot_h, wv_h)
        if can_cache:
            self._absorbed_mla_cache = (ver_key, res)
        return res

    def _fast_expand_single_slot(
        self, c_slot: torch.Tensor, coord_slot: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Expands `(B, 1, kv_rank)` into `(B, H, 1, head_dim)` using cached absorbed weights."""
        cdtype = torch.float32
        wk_nope_h, wk_rot_h, wv_h = self._get_absorbed_mla_weights(cdtype)
        cf = c_slot.to(cdtype)
        if self.rot_dim > 0:
            _, _, cos_kv, sin_kv = self._rope_cos_sin_pair(coord_slot, cdtype)
            cr = cf[..., : self.rot_kv_dim]
            c_unrot_r = apply_banded_rope(cr, cos_kv, -sin_kv)
            c_unrot = (
                c_unrot_r
                if self.rot_kv_dim == self.kv_rank
                else torch.cat((c_unrot_r, cf[..., self.rot_kv_dim :]), dim=-1)
            )
        else:
            cr = None
            c_unrot = cf

        c0 = c_unrot[:, 0, :]
        bsz0 = c0.shape[0]
        v_exp = F.linear(c0, wv_h.flatten(0, 1)).view(bsz0, self.n_heads, 1, self.head_dim)
        k_parts = []
        if self.nope_dim > 0 and wk_nope_h is not None:
            k_parts.append(
                F.linear(c0, wk_nope_h.flatten(0, 1)).view(bsz0, self.n_heads, 1, self.nope_dim)
            )
        if self.rot_dim > 0 and wk_rot_h is not None and cr is not None:
            k_parts.append(
                F.linear(cr[:, 0, :], wk_rot_h.flatten(0, 1)).view(bsz0, self.n_heads, 1, self.rot_dim)
            )
        k_exp = torch.cat(k_parts, dim=-1) if len(k_parts) > 1 else k_parts[0]
        return k_exp, v_exp

    def _can_use_absorbed_stream_decode(self, cache: SurpriseStreamCache) -> bool:
        return bool(
            (not self.qk_norm)
            and (not self.use_spin4_scan)
            and (not self.use_hyperbolic_qk)
            and (not self.use_se3_ipa)
            and (not cache.quantize_int4)
            and (not self.use_pi_memory)
            and (cache.win_pi_sub is None)
            and (cache.land_pi_sub is None)
        )

    def _inv_corotate_q(self, q_in: torch.Tensor, loop_idx: int, cdtype: torch.dtype) -> torch.Tensor:
        return self._corotate_frozen_k(q_in.to(cdtype), loop_idx, sign=-1.0)

    def _absorbed_stream_attend(
        self,
        q: torch.Tensor,
        cache: SurpriseStreamCache,
        b_sink_horizon: torch.Tensor,
        out_v_dtype: torch.dtype,
        corotate_loop_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact `Ch10B` matrix-absorbed `Complex-MLA` attention over `(land_c_kv, evicted, win_c_kv)`."""
        bsz = q.shape[0]
        dev = q.device
        cdtype = scalar_accum_dtype(q.dtype)
        m_cap = cache.max_landmarks
        attn_scale = 1.0 / math.sqrt(float(self.head_dim))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            use_tc = q.is_cuda and out_v_dtype in (torch.bfloat16, torch.float16) and self.use_fast_kernel
            mm_dt = out_v_dtype if use_tc else cdtype
            qf = q.to(cdtype)
            qf_bank = self._inv_corotate_q(qf, corotate_loop_idx, cdtype)
            wk_nope_h, wk_rot_h, wv_h = self._get_absorbed_mla_weights(mm_dt)

            if m_cap > 0:
                c_bank = torch.cat((cache.land_c_kv, cache.win_c_kv), dim=1)
                coords_bank = torch.cat((cache.land_coords, cache.win_coords), dim=1)
                lv_bank = torch.cat((cache.land_log_vol, cache.win_log_vol), dim=1).to(cdtype)
                vm_bank = torch.cat((cache.land_valid, cache.win_valid), dim=1)
            else:
                c_bank = cache.win_c_kv
                coords_bank = cache.win_coords
                lv_bank = cache.win_log_vol.to(cdtype)
                vm_bank = cache.win_valid

            if self.rot_dim > 0:
                _, _, cos_kv, sin_kv = self._rope_cos_sin_pair(coords_bank, cdtype)
                c_tilde_rot = c_bank[..., : self.rot_kv_dim]
                c_unrot_rot = apply_banded_rope(c_tilde_rot.to(cdtype), cos_kv, -sin_kv).to(mm_dt)
                c_tilde_rot_mm = c_tilde_rot.to(mm_dt)
                c_unrot = (
                    c_unrot_rot
                    if self.rot_kv_dim == self.kv_rank
                    else torch.cat((c_unrot_rot, c_bank[..., self.rot_kv_dim :].to(mm_dt)), dim=-1)
                )
            else:
                c_tilde_rot_mm = None
                c_unrot = c_bank.to(mm_dt)

            q_abs_parts = []
            c_all_parts = []
            if self.nope_dim > 0 and wk_nope_h is not None:
                q_nope = qf_bank[:, :, 0, : self.nope_dim].to(mm_dt)
                q_abs_nope = torch.bmm(q_nope.transpose(0, 1), wk_nope_h).transpose(0, 1)
                q_abs_parts.append(q_abs_nope)
                c_all_parts.append(c_unrot)
            if self.rot_dim > 0 and wk_rot_h is not None and c_tilde_rot_mm is not None:
                q_rot = qf_bank[:, :, 0, self.nope_dim :].to(mm_dt)
                q_abs_rot = torch.bmm(q_rot.transpose(0, 1), wk_rot_h).transpose(0, 1)
                q_abs_parts.append(q_abs_rot)
                c_all_parts.append(c_tilde_rot_mm)

            if len(q_abs_parts) == 2:
                q_abs_cat = torch.cat(q_abs_parts, dim=-1)
                c_all_cat = torch.cat(c_all_parts, dim=-1)
                scores_lat = torch.bmm(q_abs_cat, c_all_cat.transpose(1, 2)).to(cdtype)
            elif len(q_abs_parts) == 1:
                scores_lat = torch.bmm(q_abs_parts[0], c_all_parts[0].transpose(1, 2)).to(cdtype)
            else:
                scores_lat = torch.zeros(bsz, self.n_heads, c_bank.shape[1], dtype=cdtype, device=dev)
            scores_lat = scores_lat * attn_scale

            lv_clean = torch.where(vm_bank, lv_bank, torch.zeros_like(lv_bank))
            scores_lat = scores_lat + lv_clean.unsqueeze(1)
            scores_lat = scores_lat.masked_fill(~vm_bank.unsqueeze(1), float("-inf"))

            cent_valid = (cache.pending_evicted_mass > 0.0).unsqueeze(-1)
            cent_lv = torch.where(
                cent_valid,
                torch.log(cache.pending_evicted_mass.clamp_min(1e-30)).to(cdtype).unsqueeze(-1),
                torch.zeros(bsz, 1, dtype=cdtype, device=dev),
            )
            ev_k = cache.evicted_k_bar.to(cdtype)
            if corotate_loop_idx > 0:
                ev_k = self._corotate_frozen_k(ev_k, loop_idx=int(corotate_loop_idx))
            score_cent = (scalar_dot(qf, ev_k, dim=-1) * attn_scale) + cent_lv.unsqueeze(1)
            score_cent = score_cent.masked_fill(~cent_valid.unsqueeze(1), float("-inf"))

            if m_cap > 0:
                scores_all = torch.cat(
                    (scores_lat[:, :, :m_cap], score_cent, scores_lat[:, :, m_cap:]), dim=-1
                )
            else:
                scores_all = torch.cat((score_cent, scores_lat), dim=-1)

            if b_sink_horizon.ndim == 1:
                sink_col = b_sink_horizon.to(cdtype).view(1, self.n_heads, 1).expand(bsz, -1, 1)
            else:
                sink_col = b_sink_horizon.to(cdtype).view(bsz, self.n_heads, 1)

            probs_aug = scalar_softmax_fp32(torch.cat((scores_all, sink_col), dim=-1), dim=-1)
            p_sink = probs_aug[..., -1:].to(torch.float32)

            if m_cap > 0:
                p_land = probs_aug[..., :m_cap]
                p_cent = probs_aug[..., m_cap : m_cap + 1]
                p_win = probs_aug[..., m_cap + 1 : -1]
                p_lat = torch.cat((p_land, p_win), dim=-1)
            else:
                p_cent = probs_aug[..., :1]
                p_lat = probs_aug[..., 1:-1]

            c_unrot_clean = torch.where(vm_bank.unsqueeze(-1), c_unrot, torch.zeros_like(c_unrot))
            c_weighted = torch.bmm(p_lat.to(mm_dt), c_unrot_clean)
            v_lat = (
                torch.bmm(c_weighted.transpose(0, 1), wv_h.transpose(1, 2))
                .transpose(0, 1)
                .unsqueeze(2)
                .to(cdtype)
            )
            ev_v = torch.where(
                cent_valid.view(bsz, 1, 1, 1),
                cache.evicted_v_bar.to(cdtype),
                torch.zeros_like(cache.evicted_v_bar, dtype=cdtype),
            )
            out = (v_lat + p_cent.unsqueeze(-1) * ev_v).to(out_v_dtype)
        return out, p_sink

    def _stream_b_sink_horizon(
        self, cache: SurpriseStreamCache, ref_dtype: torch.dtype
    ) -> torch.Tensor:
        sink_acc_dt = scalar_accum_dtype(ref_dtype)
        if cache.cum_measure is not None:
            log_h = torch.log(
                (cache.cum_measure / float(cache.train_ctx_len)).clamp_min(1.0)
            ).to(sink_acc_dt)
            return self.b_sink.to(sink_acc_dt).unsqueeze(0) + log_h.unsqueeze(-1)
        horizon_ratio = max(1.0, float(cache.stream_pos) / float(cache.train_ctx_len))
        return self.b_sink.to(sink_acc_dt) + math.log(horizon_ratio)

    def _expand_evicted_slot(
        self,
        cache: SurpriseStreamCache,
        c_sel: torch.Tensor,
        s_sel: Optional[torch.Tensor],
        coord_sel: torch.Tensor,
        ps_sel: Optional[torch.Tensor],
        ql_sel: Optional[torch.Tensor],
        qr_sel: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._can_use_absorbed_stream_decode(cache):
            return self._fast_expand_single_slot(c_sel, coord_sel)
        return self._expand_compressed_bank(
            c_sel,
            s_sel,
            coord_sel,
            cache.quantize_int4,
            cache.int4_block_size,
            torch.float32,
            v_dtype=torch.float32,
            pi_sub_bank=ps_sel,
            spin4_ql_bank=ql_sel,
            spin4_qr_bank=qr_sel,
        )

    @staticmethod
    def _pool_evicted_centroid(
        cache: SurpriseStreamCache,
        bg_mass: torch.Tensor,
        bg_k: torch.Tensor,
        bg_v: torch.Tensor,
    ) -> None:
        bsz = bg_mass.shape[0]
        new_pending = cache.pending_evicted_mass + bg_mass
        denom = torch.where(new_pending > 0.0, new_pending, torch.ones_like(new_pending))
        w_old = (cache.pending_evicted_mass / denom).to(torch.float32).view(bsz, 1, 1, 1)
        w_add = (bg_mass / denom).to(torch.float32).view(bsz, 1, 1, 1)
        cache.evicted_k_bar = w_old * cache.evicted_k_bar + w_add * bg_k
        cache.evicted_v_bar = w_old * cache.evicted_v_bar + w_add * bg_v
        cache.pending_evicted_mass = new_pending

    def _finish_stream_attend(
        self,
        q: torch.Tensor,
        cache: SurpriseStreamCache,
        v_dtype: torch.dtype,
        out_dtype: torch.dtype,
        corotate_loop_idx: int,
        pi_read: Optional[torch.Tensor],
        gate: Optional[torch.Tensor],
        return_aux: bool,
    ):
        bsz = q.shape[0]
        b_sink_horizon = self._stream_b_sink_horizon(cache, out_dtype)
        if self._can_use_absorbed_stream_decode(cache):
            attn_out, p_sink = self._absorbed_stream_attend(
                q, cache, b_sink_horizon, v_dtype, corotate_loop_idx=corotate_loop_idx
            )
        else:
            k_cat, v_cat, lv_cat, vm_cat = self._assemble_active_stream_banks(
                cache, q.dtype, v_dtype, corotate_loop_idx=corotate_loop_idx
            )
            q_sdpa_s, k_sdpa_s = self._apply_hyperbolic_qk_if_enabled(q, k_cat)
            attn_out, p_sink = safe_sdpa(
                q_sdpa_s,
                k_sdpa_s,
                v_cat,
                b_sink_horizon,
                log_vol=lv_cat,
                valid_mask=vm_cat,
                is_causal=False,
                scale=1.0 / math.sqrt(float(self.head_dim)),
            )
            if self.use_pi_memory and gate is not None and pi_read is not None:
                attn_out = attn_out + gate.to(attn_out.dtype) * pi_read.to(attn_out.dtype)
        merged = attn_out.transpose(1, 2).contiguous().view(bsz, 1, self.d_model)
        proj_out = self.o_proj(merged.to(out_dtype))
        if return_aux:
            return proj_out, cache, {"p_sink": p_sink}
        return proj_out, cache

    def _stream_pi_read_and_gate(
        self, q: torch.Tensor, cache: SurpriseStreamCache
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        qu = safe_unit_normalize(q[:, :, 0, :].float(), dim=-1)
        pi_read = torch.matmul(cache.state_s, qu.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
        gate = torch.sigmoid(self.fw_gate_logit.float()).view(1, self.n_heads, 1, 1)
        return pi_read, gate

    @torch.no_grad()
    def stream_step(
        self,
        x_step: torch.Tensor,
        cache: SurpriseStreamCache,
        coord_step: Optional[torch.Tensor] = None,
        log_vol_step: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        freeze_loop_kv: bool = False,
        loop_idx: int = 0,
        return_aux: bool = False,
    ):
        """Executes a single `O(W_win + K_land + d^2)` streaming step at arbitrary horizon `t -> 10^8+`."""
        bsz = x_step.shape[0]
        dev = x_step.device
        if x_step.ndim == 2:
            x_step = x_step.unsqueeze(1)

        is_frozen_pass = bool(freeze_loop_kv and loop_idx >= 1 and cache.stream_pos > 0)
        if coord_step is None:
            pos_idx = int(cache.stream_pos - 1) if is_frozen_pass else int(cache.stream_pos)
            coord_step = torch.full((bsz, 1), pos_idx, dtype=torch.int64, device=dev)
        elif coord_step.ndim == 1:
            coord_step = coord_step.unsqueeze(1)

        coord_3d = coord_step.unsqueeze(-1) if coord_step.ndim == 2 else coord_step
        if (
            cache.win_coords.shape[-1] != coord_3d.shape[-1]
            or cache.win_coords.dtype != coord_3d.dtype
        ):
            cache.win_coords = torch.zeros(
                bsz, cache.window_size, coord_3d.shape[-1], dtype=coord_3d.dtype, device=dev
            )
            cache.land_coords = torch.zeros(
                bsz, cache.max_landmarks, coord_3d.shape[-1], dtype=coord_3d.dtype, device=dev
            )

        if is_frozen_pass:
            q = self.project_q_only(x_step, coord_step)
            if self.use_spin4_scan and cache.spin4_ql is not None and cache.spin4_qr is not None:
                q = _spin4_act_blocks(cache.spin4_ql, cache.spin4_qr, q)
            pi_read, gate = (
                self._stream_pi_read_and_gate(q, cache)
                if (self.use_pi_memory and not self._can_use_absorbed_stream_decode(cache))
                else (None, None)
            )
            return self._finish_stream_attend(
                q,
                cache,
                x_step.dtype,
                x_step.dtype,
                max(1, int(loop_idx)),
                pi_read,
                gate,
                return_aux,
            )

        lv_dt = cache.win_log_vol.dtype
        if log_vol_step is None:
            lv_step = torch.zeros(bsz, dtype=lv_dt, device=dev)
        else:
            lv_step = log_vol_step.reshape(bsz).to(lv_dt)
        step_valid = torch.isfinite(lv_step)

        q, k_raw, v, c_tilde = self.project_qkv(x_step, coord_step)
        k = k_raw

        if self.use_spin4_scan and cache.spin4_ql is not None and cache.spin4_qr is not None:
            ql_s, qr_s = self._compute_spin4_rotors(
                x_step, compute_lambda=compute_lambda, q=q, k=k_raw
            )
            next_ql = quat_normalize_s3(_quat_mul(cache.spin4_ql, ql_s.float()))
            next_qr = quat_normalize_s3(_quat_mul(cache.spin4_qr, qr_s.float()))
            sv_4d = step_valid.view(bsz, 1, 1, 1)
            cache.spin4_ql = torch.where(sv_4d, next_ql, cache.spin4_ql)
            cache.spin4_qr = torch.where(sv_4d, next_qr, cache.spin4_qr)
            q = _spin4_act_blocks(cache.spin4_ql, cache.spin4_qr, q)
            k = _spin4_act_blocks(cache.spin4_ql, cache.spin4_qr, k_raw)

        kt = k[:, :, 0, :].float()
        vt = v[:, :, 0, :].float()
        ku = safe_unit_normalize(kt, dim=-1)

        # Fast-weight PI-Memory update & write-time frozen surprise s(t_0)
        pred_v = torch.matmul(cache.state_s, ku.unsqueeze(-1)).squeeze(-1)
        err_pre = vt - pred_v
        beta_val = (
            self.fw_beta().float().view(1, self.n_heads, 1)
            if self.use_pi_memory
            else torch.ones(1, self.n_heads, 1, device=dev)
        )
        sv_b = step_valid.view(bsz, 1, 1).to(err_pre.dtype)
        cache.state_s.add_(torch.matmul((beta_val * sv_b * err_pre).unsqueeze(-1), ku.unsqueeze(-2)))
        raw_surprise = err_pre.pow(2).mean(dim=(1, 2)).sqrt()  # (B,)

        # Shifted FP64 prefix variance update (immune to large-offset catastrophic cancellation)
        s_f64 = to_fp64_solver(raw_surprise)
        is_first = (cache.surp_count == 0.0) & step_valid
        cache.surp_shift = torch.where(is_first, s_f64, cache.surp_shift)
        delta_s = torch.where(step_valid, s_f64 - cache.surp_shift, torch.zeros_like(s_f64))
        cache.surp_count = cache.surp_count + to_fp64_solver(step_valid)
        cache.surp_sum = cache.surp_sum + delta_s
        cache.surp_sq_sum = cache.surp_sq_sum + delta_s * delta_s

        # Post-write residual value for softmax (zero double-counting with PI-Memory)
        if self.use_pi_memory:
            pi_read, gate = self._stream_pi_read_and_gate(q, cache)
            post_pred_v = torch.matmul(cache.state_s, ku.unsqueeze(-1)).squeeze(-1).unsqueeze(2)
            pi_sub_step = gate * post_pred_v
            v_store_full = (promote_at_least_fp32(v) - pi_sub_step).to(v.dtype)
        else:
            pi_read = None
            gate = None
            pi_sub_step = None
            v_store_full = v

        # Window-buffered causal span dilation [t0 - w_pre, t0 + w_post] (Ch10D):
        # 1) Backward dilation onto prior w_pre tokens still inside the sliding window (before evicting slot)
        w_cap = cache.window_size
        m_cap = cache.max_landmarks
        slot = cache.stream_pos % w_cap
        if cache.dilate_pre > 0 and cache.stream_pos > 0:
            n_back = min(cache.dilate_pre, cache.stream_pos, w_cap)
            for d_back in range(1, n_back + 1):
                prev_slot = (cache.stream_pos - d_back) % w_cap
                upd_surp = torch.maximum(cache.win_surprise[:, prev_slot], raw_surprise)
                cache.win_surprise[:, prev_slot] = torch.where(
                    step_valid, upd_surp, cache.win_surprise[:, prev_slot]
                )

        # 2) Forward dilation from any spike within the preceding w_post steps
        eff_surprise_t = raw_surprise
        if cache.dilate_post > 0 and cache.post_surp_hist is not None:
            hist_max = cache.post_surp_hist.max(dim=-1).values
            eff_surprise_t = torch.maximum(eff_surprise_t, hist_max)
            h_slot = cache.stream_pos % cache.dilate_post
            cache.post_surp_hist[:, h_slot] = torch.where(
                step_valid, raw_surprise, cache.post_surp_hist[:, h_slot]
            )

        # Evict oldest window slot if full, promoting high-surprise tokens and pooling evicted background centroid
        if cache.stream_pos >= w_cap and m_cap > 0:
            ev_valid = cache.win_valid[:, slot]
            cand_score = cache.win_surprise[:, slot]
            ev_lv = cache.win_log_vol[:, slot]
            ev_mass_f64 = torch.where(
                ev_valid,
                torch.exp(to_fp64_solver(ev_lv).clamp(-60.0, 60.0)),
                fp64_solver_zeros(bsz, device=dev),
            )

            ev_coord_slice = cache.win_coords[:, slot : slot + 1, :]
            min_surp, min_idx = cache.land_surprise.min(dim=-1)
            promote = (cand_score > min_surp) & ev_valid
            if cache.min_surprise_floor > 0.0 or cache.surprise_z_threshold > 0.0:
                thresh = torch.full_like(cand_score, float(cache.min_surprise_floor))
                if cache.surprise_z_threshold > 0.0:
                    warm = cache.surp_count >= 8.0
                    z_thr = (
                        cache.surprise_mean()
                        + float(cache.surprise_z_threshold) * cache.surprise_var().sqrt()
                    ).to(cand_score.dtype)
                    thresh = torch.where(warm, torch.maximum(thresh, z_thr), thresh)
                promote = promote & (cand_score >= thresh)

            b_idx = torch.arange(bsz, device=dev)
            was_valid = cache.land_valid[b_idx, min_idx]
            old_lv = to_fp64_solver(cache.land_log_vol[b_idx, min_idx])
            old_land_m = torch.where(
                was_valid,
                torch.exp(old_lv.clamp(-60.0, 60.0)) + cache.land_mass[b_idx, min_idx],
                torch.zeros_like(ev_mass_f64),
            )

            idx_4d = min_idx.view(bsz, 1, 1, 1).expand(bsz, self.n_heads, 1, self.head_dim)
            idx_coord = min_idx.view(bsz, 1, 1).expand(bsz, 1, cache.land_coords.shape[-1])
            cur_coord = torch.gather(cache.land_coords, 1, idx_coord)
            idx_q4 = min_idx.view(bsz, 1, 1, 1).expand(bsz, self.n_heads, 1, 4)
            cur_ql = (
                torch.gather(cache.land_spin4_ql, 2, idx_q4)
                if cache.land_spin4_ql is not None
                else None
            )
            cur_qr = (
                torch.gather(cache.land_spin4_qr, 2, idx_q4)
                if cache.land_spin4_qr is not None
                else None
            )

            p_c = promote.view(bsz, 1, 1)
            p_4d = promote.view(bsz, 1, 1, 1)
            ev_c_slice = cache.win_c_kv[:, slot : slot + 1, :]
            ev_s_slice = (
                cache.win_c_kv_scale[:, slot : slot + 1, :]
                if cache.win_c_kv_scale is not None
                else None
            )
            idx_c = min_idx.view(bsz, 1, 1).expand(bsz, 1, self.kv_rank)
            cur_c = torch.gather(cache.land_c_kv, 1, idx_c)
            cur_s = (
                torch.gather(cache.land_c_kv_scale, 1, min_idx.view(bsz, 1, 1))
                if cache.land_c_kv_scale is not None
                else None
            )
            cur_ps = (
                torch.gather(cache.land_pi_sub, 2, idx_4d)
                if cache.land_pi_sub is not None
                else None
            )
            bg_c_sel = torch.where(p_c, cur_c, ev_c_slice)
            bg_coord_sel = torch.where(p_c, cur_coord, ev_coord_slice)
            bg_s_sel = (
                torch.where(p_c, cur_s, ev_s_slice)
                if (cur_s is not None and ev_s_slice is not None)
                else None
            )
            bg_ps_sel = (
                torch.where(p_4d, cur_ps, cache.win_pi_sub[:, :, slot : slot + 1, :])
                if (cur_ps is not None and cache.win_pi_sub is not None)
                else None
            )
            bg_ql_sel = (
                torch.where(p_4d, cur_ql, cache.win_spin4_ql[:, :, slot : slot + 1, :])
                if (cur_ql is not None and cache.win_spin4_ql is not None)
                else None
            )
            bg_qr_sel = (
                torch.where(p_4d, cur_qr, cache.win_spin4_qr[:, :, slot : slot + 1, :])
                if (cur_qr is not None and cache.win_spin4_qr is not None)
                else None
            )
            bg_k, bg_v = self._expand_evicted_slot(
                cache, bg_c_sel, bg_s_sel, bg_coord_sel, bg_ps_sel, bg_ql_sel, bg_qr_sel
            )

            new_c = torch.where(p_c, ev_c_slice, cur_c)
            new_coord = torch.where(p_c, ev_coord_slice, cur_coord)
            cache.land_c_kv.scatter_(1, idx_c, new_c)
            cache.land_coords.scatter_(1, idx_coord, new_coord)
            if cache.land_c_kv_scale is not None and ev_s_slice is not None and cur_s is not None:
                new_s = torch.where(p_c, ev_s_slice, cur_s)
                cache.land_c_kv_scale.scatter_(1, min_idx.view(bsz, 1, 1), new_s)
            if cache.land_pi_sub is not None and cache.win_pi_sub is not None and cur_ps is not None:
                new_ps = torch.where(p_4d, cache.win_pi_sub[:, :, slot : slot + 1, :], cur_ps)
                cache.land_pi_sub.scatter_(2, idx_4d, new_ps)

            if cache.land_spin4_ql is not None and cache.win_spin4_ql is not None and cur_ql is not None:
                new_ql = torch.where(p_4d, cache.win_spin4_ql[:, :, slot : slot + 1, :], cur_ql)
                cache.land_spin4_ql.scatter_(2, idx_q4, new_ql)
            if cache.land_spin4_qr is not None and cache.win_spin4_qr is not None and cur_qr is not None:
                new_qr = torch.where(p_4d, cache.win_spin4_qr[:, :, slot : slot + 1, :], cur_qr)
                cache.land_spin4_qr.scatter_(2, idx_q4, new_qr)

            # Outgoing background mass & key/value (either non-promoted ev_k/ev_v or displaced old landmark)
            bg_mass = torch.where(promote, old_land_m, ev_mass_f64)
            self._pool_evicted_centroid(cache, bg_mass, bg_k, bg_v)

            # Retained landmarks keep native land_log_vol and zero land_mass
            cache.land_log_vol[b_idx, min_idx] = torch.where(
                promote, ev_lv, cache.land_log_vol[b_idx, min_idx]
            )
            cache.land_mass[b_idx, min_idx] = torch.where(
                promote,
                torch.zeros_like(cache.land_mass[b_idx, min_idx]),
                cache.land_mass[b_idx, min_idx],
            )
            cache.land_surprise[b_idx, min_idx] = torch.where(
                promote, cand_score, cache.land_surprise[b_idx, min_idx]
            )
            cache.land_valid[b_idx, min_idx] = cache.land_valid[b_idx, min_idx] | promote
        elif cache.stream_pos >= w_cap:
            ev_valid = cache.win_valid[:, slot]
            ev_lv = cache.win_log_vol[:, slot]
            bg_mass = torch.where(
                ev_valid,
                torch.exp(to_fp64_solver(ev_lv).clamp(-60.0, 60.0)),
                fp64_solver_zeros(bsz, device=dev),
            )
            ev_k_f, ev_v_f = self._expand_evicted_slot(
                cache,
                cache.win_c_kv[:, slot : slot + 1, :],
                cache.win_c_kv_scale[:, slot : slot + 1, :] if cache.win_c_kv_scale is not None else None,
                cache.win_coords[:, slot : slot + 1, :],
                cache.win_pi_sub[:, :, slot : slot + 1, :] if cache.win_pi_sub is not None else None,
                cache.win_spin4_ql[:, :, slot : slot + 1, :] if cache.win_spin4_ql is not None else None,
                cache.win_spin4_qr[:, :, slot : slot + 1, :] if cache.win_spin4_qr is not None else None,
            )
            self._pool_evicted_centroid(cache, bg_mass, ev_k_f, ev_v_f)

        # Write current token into unified single-cache rotary latent slot
        if cache.quantize_int4 and cache.win_c_kv_scale is not None:
            q_i4, sc_i4 = quantize_kv_hadamard_int4(
                c_tilde[:, 0, :], block_size=cache.int4_block_size
            )
            cache.win_c_kv[:, slot, :] = q_i4
            cache.win_c_kv_scale[:, slot, :] = sc_i4
        else:
            cache.win_c_kv[:, slot, :] = c_tilde[:, 0, :].to(cache.win_c_kv.dtype)
        cache.win_coords[:, slot, :] = coord_3d[:, 0, :]
        if cache.win_pi_sub is not None and pi_sub_step is not None:
            cache.win_pi_sub[:, :, slot, :] = pi_sub_step[:, :, 0, :].to(cache.win_pi_sub.dtype)
        if (
            cache.win_spin4_ql is not None
            and cache.win_spin4_qr is not None
            and cache.spin4_ql is not None
            and cache.spin4_qr is not None
        ):
            cache.win_spin4_ql[:, :, slot, :] = cache.spin4_ql[:, :, 0, :]
            cache.win_spin4_qr[:, :, slot, :] = cache.spin4_qr[:, :, 0, :]

        step_meas = torch.where(
            step_valid,
            torch.exp(to_fp64_solver(lv_step).clamp(max=80.0)),
            fp64_solver_zeros(bsz, device=dev),
        )
        if cache.cum_measure is None:
            cache.cum_measure = fp64_solver_full((bsz,), float(cache.stream_pos), device=dev)
        cache.cum_measure = cache.cum_measure + step_meas
        cache.win_log_vol[:, slot] = lv_step
        cache.win_valid[:, slot] = step_valid
        cache.win_surprise[:, slot] = eff_surprise_t
        cache.stream_pos += 1

        return self._finish_stream_attend(
            q, cache, v_store_full.dtype, x_step.dtype, 0, pi_read, gate, return_aux
        )

    @torch.no_grad()
    def widen_2x(
        self,
        noise_scale: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> "ConserverAttention":
        """Isometric `2x` head-count & model-width doubling (`d_model -> 2*d_model, n_heads -> 2*n_heads`)."""
        widened = ConserverAttention(
            d_model=2 * self.d_model,
            n_heads=2 * self.n_heads,
            kv_rank=2 * self.kv_rank,
            rot_dim=self.rot_dim,
            n_bands=self.n_bands,
            rope_base=self.rope.base if self.rope is not None else 10000.0,
            use_binary_turns=self.rope.use_binary_turns if self.rope is not None else False,
            qk_norm=self.qk_norm,
            swa_window=self.swa_window,
            anchor_tokens=self.anchor_tokens,
            train_ctx_len=self.train_ctx_len,
            use_pi_memory=self.use_pi_memory,
            pi_memory_mode=self.pi_memory_mode,
            use_spin4_scan=self.use_spin4_scan,
            use_se3_ipa=self.use_se3_ipa,
            ipa_points=self.ipa_points,
            use_hyperbolic_qk=self.use_hyperbolic_qk,
            hyperbolic_dim=self.hyperbolic_dim,
            post_scale=1.0,
            algebra=self.v_up.algebra,
        ).to(device=self.b_sink.device, dtype=self.b_sink.dtype)

        s_up = math.sqrt(2.0)
        if self.q_nope is not None:
            widened.q_nope = self.q_nope.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
            widened.q_nope.gain.mul_(s_up)
        if self.q_rot is not None:
            widened.q_rot = self.q_rot.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
            widened.q_rot.gain.mul_(s_up)
            widened._rot_bands = self._rot_bands
            widened._q_rot_groups = self._q_rot_groups * 2

        widened.kv_down = self.kv_down.widen_2x(
            True, True, noise_scale=noise_scale, generator=generator
        )
        if self.k_up_nope is not None:
            widened.k_up_nope = self.k_up_nope.widen_2x(
                True, True, noise_scale=noise_scale, generator=generator
            )
            widened.k_up_nope.gain.mul_(s_up)
        if self.k_up_rot is not None:
            widened.k_up_rot = self.k_up_rot.widen_2x(
                True, True, noise_scale=noise_scale, generator=generator
            )
            widened.k_up_rot.gain.mul_(s_up)
            widened._kv_rot_groups = self._kv_rot_groups * 2

        widened.v_up = self.v_up.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
        widened.o_proj = self.o_proj.widen_2x(True, True, noise_scale=noise_scale, generator=generator)

        # Canonicalize widened rotary band ordering to (_q_rot_groups=1, _kv_rot_groups=1) and
        # native 3D complex_band k_up_rot so state_dict roundtrips and fused J-commuting kernels stay exact
        nb_w = max(1, int(self._rot_bands))
        if (
            self.rot_dim > 0
            and widened.q_rot is not None
            and widened.q_rot.algebra == "complex_3gemm"
            and self._q_rot_groups == 1
        ):
            q_pairs_old = self.n_heads * (self.rot_dim // 2)
            perm_q = (
                torch.arange(2 * q_pairs_old, device=widened.b_sink.device)
                .view(2, nb_w, q_pairs_old // nb_w)
                .transpose(0, 1)
                .reshape(-1)
            )
            widened.q_rot.w_real.copy_(widened.q_rot.w_real.index_select(0, perm_q))
            widened.q_rot.w_imag.copy_(widened.q_rot.w_imag.index_select(0, perm_q))
            widened.q_rot.invalidate_cache()
            widened._q_rot_groups = 1

            can_canon_kv = (
                widened.k_up_rot is not None
                and widened.k_up_rot.algebra == "complex_3gemm"
                and self._kv_rot_groups == 1
                and self.rot_kv_dim == self.kv_rank
                and widened.kv_down.algebra == "real"
                and not widened.kv_down.hadamard_in
                and widened.v_up.algebra == "real"
                and not widened.v_up.hadamard_in
                and (
                    widened.k_up_nope is None
                    or (widened.k_up_nope.algebra == "real" and not widened.k_up_nope.hadamard_in)
                )
            )
            if can_canon_kv and widened.k_up_rot is not None:
                dev_w = widened.b_sink.device
                band_kv = self.kv_rank // nb_w
                perm_kv = (
                    torch.arange(2 * self.kv_rank, device=dev_w)
                    .view(2, nb_w, band_kv)
                    .transpose(0, 1)
                    .reshape(-1)
                )
                widened.kv_down.weight.copy_(widened.kv_down.weight.index_select(0, perm_kv))
                widened.kv_down.invalidate_cache()
                widened.v_up.weight.copy_(widened.v_up.weight.index_select(1, perm_kv))
                widened.v_up.invalidate_cache()
                if widened.k_up_nope is not None:
                    widened.k_up_nope.weight.copy_(widened.k_up_nope.weight.index_select(1, perm_kv))
                    widened.k_up_nope.invalidate_cache()

                perm_kv_pairs = (
                    torch.arange(self.kv_rank, device=dev_w)
                    .view(2, nb_w, band_kv // 2)
                    .transpose(0, 1)
                    .reshape(-1)
                )
                wr_perm = widened.k_up_rot.w_real.index_select(0, perm_q).index_select(
                    1, perm_kv_pairs
                )
                wi_perm = widened.k_up_rot.w_imag.index_select(0, perm_q).index_select(
                    1, perm_kv_pairs
                )
                b_out_new = (2 * q_pairs_old) // nb_w
                b_in_new = self.kv_rank // nb_w
                k_rot_band = ConserverLinear(
                    in_features=2 * self.rot_kv_dim,
                    out_features=2 * self.n_heads * self.rot_dim,
                    algebra="complex_band",
                    stiefel=False,
                    polar_steps=widened.k_up_rot.polar_steps,
                    n_bands=nb_w,
                    hadamard_in=widened.k_up_rot.hadamard_in,
                    hadamard_block_size=widened.k_up_rot.hadamard_block_size,
                    init_scale=1.0,
                ).to(device=dev_w, dtype=widened.k_up_rot.gain.dtype)
                k_rot_band.gain.copy_(widened.k_up_rot.gain)
                for b_i in range(nb_w):
                    rs, re = b_i * b_out_new, (b_i + 1) * b_out_new
                    cs, ce = b_i * b_in_new, (b_i + 1) * b_in_new
                    k_rot_band.w_real[b_i].copy_(wr_perm[rs:re, cs:ce])
                    k_rot_band.w_imag[b_i].copy_(wi_perm[rs:re, cs:ce])
                k_rot_band.invalidate_cache()
                widened.k_up_rot = k_rot_band
                widened._kv_rot_groups = 1
        widened.b_sink.copy_(torch.cat((self.b_sink, self.b_sink), dim=0))
        widened.loop_key_phase.copy_(torch.cat((self.loop_key_phase, self.loop_key_phase), dim=0))

        if self.qk_norm:
            widened.q_rms.weight.copy_(self.q_rms.weight)
            widened.k_rms.weight.copy_(self.k_rms.weight)
        if self.use_pi_memory:
            widened.fw_beta_logit.copy_(torch.cat((self.fw_beta_logit, self.fw_beta_logit), dim=0))
            widened.fw_gate_logit.copy_(torch.cat((self.fw_gate_logit, self.fw_gate_logit), dim=0))
        if self.use_spin4_scan:
            s_half = 1.0 / math.sqrt(2.0)
            w_sp = self.spin4_proj.weight
            widened.spin4_proj.weight.copy_(
                torch.cat((torch.cat((w_sp * s_half, w_sp * s_half), dim=1),) * 2, dim=0)
            )
            widened.spin4_proj.bias.copy_(torch.cat((self.spin4_proj.bias, self.spin4_proj.bias), dim=0))
        if self.use_se3_ipa:
            widened.ipa_q_pts.copy_(torch.cat((self.ipa_q_pts, self.ipa_q_pts), dim=0))
            widened.ipa_k_pts.copy_(torch.cat((self.ipa_k_pts, self.ipa_k_pts), dim=0))
            widened.ipa_gamma.copy_(torch.cat((self.ipa_gamma, self.ipa_gamma), dim=0))
        return widened
