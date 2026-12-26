"""Exact `ExportVectors.lean` trajectory/matrix diagnostics, 5 Noether charges, water-filling, and classicals.

Monograph & Lean 4 Alignment:
- `Conserver/ExportVectors.lean` & `Conserver/Verification/FloatNumerics.lean`
  (All 12 trajectory/matrix diagnostics, variational/symplectic evaluators, baseline blocks, and v2 vectors,
   matching Lean `test_vectors.json` to `< 1e-13` in `FP64` and `< 2e-6` in `FP32`.)
- `Conserver/Part1Foundations/Ch04A_DiscreteActionCalculus.lean` (`fast_clock_action_and_costate`)
- `Conserver/Part1Foundations/Ch04B_CovariantActionAndSymplecticGeometry.lean`
  (`verify_cotangent_symplectic_duality`)
- `Conserver/Part1Foundations/Ch04C_FastClockCostatesAndConservedCharges.lean`
  (`compute_depth_conserved_charges`, `training_least_action_step_and_gap`)
- `Conserver/Part4SheavesAndWorldModels/Ch11B_CellularSheavesAndRelationalModalities.lean`
  (`audit_simplicial_bianchi_d2_d1`, `hrr_phase_bind`, `hrr_phase_unbind`)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch14A_SpectralWaterFillingAndGaugeMuon.lean`
  (`waterfill_active_root`)
- `Conserver/Part7SiliconAndClassical/Ch19_ClassicalAndNobelParadigms.lean`
  (`StiefelParsevalAutoencoder`, `grand_canonical_hopfield_retrieve`)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.linear_and_gates import decompose_par_orth_2pass
from conserver.orthogonal_retraction import (
    dyadic_polar_retract_2d,
    is_fp64_dtype,
    promote_at_least_fp32,
    scalar_accum_dtype,
    scalar_dot,
    scalar_mean_sq,
    scalar_norm_sq,
    scalar_softmax_fp32,
    scalar_sum,
)


def _stack_trajectory(h_traj: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Normalizes a trajectory to shape `(L + 1, N, d)` in diagnostic accumulator precision."""
    t = torch.stack(list(h_traj), dim=0) if not isinstance(h_traj, torch.Tensor) else h_traj
    tf = promote_at_least_fp32(t)
    return tf.reshape(tf.shape[0], -1, tf.shape[-1]) if tf.ndim == 4 else tf


def _unit_rows_zero_safe(x: torch.Tensor) -> torch.Tensor:
    sq = scalar_norm_sq(x, dim=-1, keepdim=True)
    act = sq > 1e-30
    return torch.where(act, x / torch.where(act, sq, torch.ones_like(sq)).sqrt(), torch.zeros_like(x))


def _half_logdet_eye_plus(m: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(m.shape[0], dtype=m.dtype, device=m.device)
    _, logabsdet = torch.linalg.slogdet(eye + m)
    return 0.5 * logabsdet


# ============================================================================
# 1. Exact ExportVectors.lean Trajectory & Matrix Diagnostic Functionals
# ============================================================================


def sample_covariance(rows: torch.Tensor) -> torch.Tensor:
    """Unbiased empirical covariance `(X - mu)^T (X - mu) / (N - 1)` matching `sampleCov` (`FloatNumerics.lean`)."""
    x = promote_at_least_fp32(rows.reshape(-1, rows.shape[-1]))
    diff = x - x.mean(dim=0, keepdim=True)
    return (diff.transpose(0, 1) @ diff) / float(max(1, x.shape[0] - 1))


def compute_chord_kinetic_ratio(h_traj: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """`L^2 * mean_n(||h_{l+1,n} - h_{l,n}||^2) / mean_n(||h_{L,n} - h_{0,n}||^2)` (`ExportVectors.lean`)."""
    h = _stack_trajectory(h_traj)
    l_steps = float(h.shape[0] - 1)
    chord_mean = scalar_norm_sq(h[-1] - h[0], dim=-1).mean().clamp_min(1e-30)
    step_mean = scalar_norm_sq(h[1:] - h[:-1], dim=-1).mean(dim=-1)
    return (l_steps * l_steps) * step_mean / chord_mean


def compute_spherical_speed(h_traj: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """`L^2 * mean_n(atan2(||u_perp||, <u, v>)^2)` matching `computeSphericalSpeed` without `acos(+-1)` `NaN`."""
    h = _stack_trajectory(h_traj)
    l_steps = float(h.shape[0] - 1)
    u, v = _unit_rows_zero_safe(h[:-1]), _unit_rows_zero_safe(h[1:])
    _, v_perp, dots, _ = decompose_par_orth_2pass(u, v)
    perp_sq = scalar_norm_sq(v_perp, dim=-1, keepdim=True)
    act_p = perp_sq > 1e-30
    p_norm = torch.where(act_p, torch.where(act_p, perp_sq, torch.ones_like(perp_sq)).sqrt(), torch.zeros_like(perp_sq))
    theta = torch.atan2(p_norm, dots).squeeze(-1)
    return (l_steps * l_steps) * scalar_mean_sq(theta, dim=-1)


def compute_radial_weighted_kinetic(h_traj: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """`L^2 * mean_n(||h_{l,n}||^2 * ||u_{l+1,n} - u_{l,n}||^2)` (`ExportVectors.lean`)."""
    h = _stack_trajectory(h_traj)
    l_steps = float(h.shape[0] - 1)
    h_sq = scalar_norm_sq(h[:-1], dim=-1)
    u = h[:-1] / h_sq.unsqueeze(-1).sqrt().clamp_min(1e-30)
    v = h[1:] / scalar_norm_sq(h[1:], dim=-1, keepdim=True).sqrt().clamp_min(1e-30)
    du_sq = scalar_norm_sq(v - u, dim=-1)
    return (l_steps * l_steps) * (h_sq * du_sq).mean(dim=-1)


def compute_fisher_metric_speed(
    h_traj: Sequence[torch.Tensor] | torch.Tensor,
    g_metric: torch.Tensor,
) -> torch.Tensor:
    """`L^2 * mean_n(<dh_{l,n}, G dh_{l,n}>)` matching `computeFisherMetricSpeed` (`ExportVectors.lean`)."""
    h = _stack_trajectory(h_traj)
    l_steps = float(h.shape[0] - 1)
    dh = h[1:] - h[:-1]
    quad = scalar_dot(dh, dh @ g_metric.to(h.dtype).transpose(0, 1), dim=-1)
    return (l_steps * l_steps) * quad.mean(dim=-1)


def compute_curvature_ratio(h_traj: Sequence[torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """`L^4 * mean_n(||h_{l+1} - 2 h_l + h_{l-1}||^2) / chordMean` (`ExportVectors.lean`)."""
    h = _stack_trajectory(h_traj)
    l4 = float(h.shape[0] - 1) ** 4
    chord_mean = scalar_norm_sq(h[-1] - h[0], dim=-1).mean().clamp_min(1e-30)
    acc_mean = scalar_norm_sq(h[2:] - 2.0 * h[1:-1] + h[:-2], dim=-1).mean(dim=-1)
    return l4 * acc_mean / chord_mean


def compute_normalized_commutator(cov: torch.Tensor, g_metric: torch.Tensor) -> torch.Tensor:
    """`||[C~, G~]||_F^2 / (||C~||_F^2 ||G~||_F^2)` matching `computeNormalizedCommutator` (`ExportVectors.lean`)."""
    acc_dt = scalar_accum_dtype(cov.dtype)
    c, g = cov.to(acc_dt), g_metric.to(acc_dt)
    c_tilde = c / torch.trace(c).clamp_min(1e-30)
    g_tilde = g / torch.trace(g).clamp_min(1e-30)
    comm = (c_tilde @ g_tilde) - (g_tilde @ c_tilde)
    denom = (scalar_norm_sq(c_tilde) * scalar_norm_sq(g_tilde)).clamp_min(1e-30)
    return scalar_norm_sq(comm) / denom


def compute_coding_rate(eps: float, cov: torch.Tensor) -> torch.Tensor:
    """`0.5 * log det(I + (1 / eps^2) C)` matching `computeCodingRate` (`ExportVectors.lean`)."""
    c = promote_at_least_fp32(cov)
    return _half_logdet_eye_plus((1.0 / (float(eps) * float(eps))) * c)


def compute_mimo_capacity(cov: torch.Tensor, g_metric: torch.Tensor) -> torch.Tensor:
    """`0.5 * log det(I + C G)` matching `computeMimoCapacity` (`ExportVectors.lean`, `Ch14A`)."""
    c = promote_at_least_fp32(cov)
    return _half_logdet_eye_plus(c @ g_metric.to(c.dtype))


def compute_crooks_speed_defect(d_kl: torch.Tensor) -> torch.Tensor:
    """`L * sum(d_l) - (sum sqrt(d_l))^2 >= 0` matching `computeCrooksSpeedDefect` (`Ch14A`)."""
    d = promote_at_least_fp32(d_kl).clamp_min(0.0)
    sum_sqrt = scalar_sum(d.sqrt())
    return float(d.numel()) * scalar_sum(d) - sum_sqrt * sum_sqrt


def compute_vo_gram_balance_defect(w_v: torch.Tensor, w_o: torch.Tensor) -> torch.Tensor:
    """`||W_V W_V^T - W_O^T W_O||_F / (||W_V||_F^2 + ||W_O||_F^2)` (`ExportVectors.lean`, `Ch04C`)."""
    acc_dt = scalar_accum_dtype(w_v.dtype)
    wv, wo = w_v.to(acc_dt), w_o.to(acc_dt)
    diff_norm = scalar_norm_sq((wv @ wv.transpose(0, 1)) - (wo.transpose(0, 1) @ wo)).sqrt()
    denom = (scalar_norm_sq(wv) + scalar_norm_sq(wo)).clamp_min(1e-30)
    return diff_norm / denom


def compute_mean_coherence_ratio(rows: torch.Tensor) -> torch.Tensor:
    """`||mean(rows)||^2 / mean(||row||^2)` matching `computeMeanCoherenceRatio` (`ExportVectors.lean`)."""
    x = promote_at_least_fp32(rows.reshape(-1, rows.shape[-1]))
    mean_norm_sq = scalar_norm_sq(x, dim=-1).mean().clamp_min(1e-30)
    return scalar_norm_sq(x.mean(dim=0)) / mean_norm_sq


def compute_excess_kurtosis(rows: torch.Tensor) -> torch.Tensor:
    """`(d / 3) * mean_n(sum_j diff_{n,j}^4 / ||diff_n||_2^4) - 1` (`ExportVectors.lean`).

    Normalized per-sample radial-free fourth-moment ratio; for isotropic `N(0, I_d)`,
    `E[sum_j u_j^4] = 3 / (d + 2)` so the finite-`d` Gaussian baseline is `-2 / (d + 2) -> 0` as `d -> inf`.
    """
    x = promote_at_least_fp32(rows.reshape(-1, rows.shape[-1]))
    diff = x - x.mean(dim=0, keepdim=True)
    m4 = scalar_sum(diff.pow(4), dim=-1)
    m2 = scalar_norm_sq(diff, dim=-1).clamp_min(1e-30)
    return (float(x.shape[-1]) / 3.0) * (m4 / (m2 * m2)).mean() - 1.0


def waterfill_active_root(
    noise_levels: torch.Tensor,
    budget: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `O(d log d)` KKT spectral water-filling active-set solver (`Ch14A`).

    Solves `sum_i max(0, mu - c_i) == budget` for `budget >= 0`, returning `(water_level_mu, allocation)`.
    """
    c = promote_at_least_fp32(noise_levels)
    acc_dt = c.dtype
    b_val = max(0.0, float(budget))
    if b_val == 0.0 or c.numel() == 0:
        mu_zero = (
            c.amin(dim=-1).to(noise_levels.dtype)
            if c.numel() > 0
            else torch.tensor(0.0, dtype=noise_levels.dtype, device=c.device)
        )
        return mu_zero, torch.zeros_like(noise_levels)

    c_sorted, _ = torch.sort(c, dim=-1)
    d = c_sorted.shape[-1]
    idx = torch.arange(1, d + 1, dtype=acc_dt, device=c.device)
    cand_mu = (torch.cumsum(c_sorted, dim=-1) + b_val) / idx
    active = cand_mu > c_sorted
    k_star = (active.to(torch.int64) * torch.arange(1, d + 1, device=c.device)).amax(dim=-1, keepdim=True).clamp_min(1)
    mu_star = cand_mu.gather(-1, k_star - 1)
    alloc = (mu_star - c).clamp_min(0.0)
    return mu_star.squeeze(-1).to(noise_levels.dtype), alloc.to(noise_levels.dtype)


# ============================================================================
# 2. Exact Variational, Symplectic, & Reference Block Evaluators (FloatNumerics)
# ============================================================================


def covariant_acceleration(q_conn: torch.Tensor, h_traj: torch.Tensor) -> torch.Tensor:
    """`vel_{k+1} - Q_k vel_k` matching `covariantAccF` (`FloatNumerics.lean`)."""
    h = promote_at_least_fp32(h_traj)
    vel = h[1:] - h[:-1]
    return vel[1:] - torch.einsum("kij,kj->ki", q_conn.to(h.dtype), vel[:-1])


def surviving_composite_action(
    q_conn: torch.Tensor,
    a_pot: torch.Tensor,
    lam_curv: float,
    h_traj: torch.Tensor,
) -> torch.Tensor:
    """`sum_l (0.5 ||vel_l||^2 + 0.5 <h_l, A h_l>) + (lam_curv / 2) sum_k ||covAcc_k||^2` (`FloatNumerics.lean`)."""
    h = promote_at_least_fp32(h_traj)
    acc_dt = h.dtype
    vel, hl = h[1:] - h[:-1], h[:-1]
    kin_pot = scalar_sum(
        0.5 * scalar_norm_sq(vel, dim=-1) + 0.5 * scalar_dot(hl, hl @ a_pot.to(acc_dt).transpose(0, 1), dim=-1)
    )
    curv = scalar_norm_sq(covariant_acceleration(q_conn.to(acc_dt), h))
    return kin_pot + 0.5 * float(lam_curv) * curv


def covariant_composite_el_residual(
    q_conn: torch.Tensor,
    a_pot: torch.Tensor,
    lam_curv: float,
    h_traj: torch.Tensor,
) -> torch.Tensor:
    """Exact Euler-Lagrange residual matching `covariantCompositeELResidualF` (`FloatNumerics.lean`)."""
    h = promote_at_least_fp32(h_traj)
    acc_dt = h.dtype
    q, a = q_conn.to(acc_dt), a_pot.to(acc_dt)
    acc = h[2:] - 2.0 * h[1:-1] + h[:-2]
    cov_acc = covariant_acceleration(q, h)
    zero = torch.zeros(1, cov_acc.shape[1], dtype=acc_dt, device=h.device)
    w = torch.cat((zero, cov_acc), dim=0) - torch.cat((torch.einsum("kji,kj->ki", q, cov_acc), zero), dim=0)
    return (h[1:-1] @ a.transpose(0, 1)) - acc + float(lam_curv) * (w[:-1] - w[1:])


def discrete_shadow_hamiltonian(a_stiff: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """`0.5 * ||v - u||^2 + 0.5 * <u, A v>` matching `discreteShadowHamiltonianF` (`FloatNumerics.lean`)."""
    acc_dt = scalar_accum_dtype(u.dtype)
    a, uf, vf = a_stiff.to(acc_dt), u.to(acc_dt), v.to(acc_dt)
    return 0.5 * scalar_norm_sq(vf - uf, dim=-1) + 0.5 * scalar_dot(uf, vf @ a.transpose(0, 1), dim=-1)


def symplectic_euler_step(
    a_stiff: torch.Tensor,
    q: torch.Tensor,
    p: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`(q_next, p_next)` where `p_next = p - A q`, `q_next = q + p_next` (`symplecticEulerStepF`)."""
    p_next = p.to(q.dtype) - (q @ a_stiff.to(q.dtype).transpose(0, 1))
    return q + p_next, p_next.to(p.dtype)


def symplectic_omega_form(
    dq1: torch.Tensor,
    dp1: torch.Tensor,
    dq2: torch.Tensor,
    dp2: torch.Tensor,
) -> torch.Tensor:
    """Canonical symplectic 2-form `<dq1, dp2> - <dp1, dq2>` (`symplecticOmegaF`)."""
    acc_dt = scalar_accum_dtype(dq1.dtype)
    return scalar_dot(dq1.to(acc_dt), dp2.to(acc_dt), dim=-1) - scalar_dot(dp1.to(acc_dt), dq2.to(acc_dt), dim=-1)


def vorticity_screened_om_defect(
    sqrt_speed: torch.Tensor,
    vort: torch.Tensor,
    s_bar: float,
) -> torch.Tensor:
    """`sum_l (sqrt_speed_l - s_bar)^2 / (1 + vort_l)` matching `genericOMDefectF` (`FloatNumerics.lean`)."""
    sp = promote_at_least_fp32(sqrt_speed)
    diff = sp - float(s_bar)
    return scalar_sum((diff * diff) / (1.0 + vort.to(sp.dtype)))


def swiglu_fiber_norm_sq(u: torch.Tensor, v: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """`sum_j ((s_j u_j)^2 + (v_j / s_j)^2)` matching `swigluFiberNormSqF` (`FloatNumerics.lean`)."""
    acc_dt = scalar_accum_dtype(u.dtype)
    uf, vf, sf = u.to(acc_dt), v.to(acc_dt), s.to(acc_dt)
    return scalar_norm_sq(sf * uf) + scalar_norm_sq(vf / sf)


def reference_complex_band_2x2(a: float, b: float, z_in: torch.Tensor) -> torch.Tensor:
    """`[[a, -b], [b, a]] z_in` matching `complexBandLinear2x2F` (`FloatNumerics.lean`)."""
    x0, x1 = z_in[..., 0], z_in[..., 1]
    return torch.stack((a * x0 - b * x1, b * x0 + a * x1), dim=-1)


def reference_swiglu_ffn(
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
) -> torch.Tensor:
    """Baseline `W_down (silu(W_gate x) * (W_up x))` matching `swigluF` (`FloatNumerics.lean`)."""
    dt = x.dtype
    g = F.linear(x, w_gate.to(dt))
    u = F.linear(x, w_up.to(dt))
    return F.linear(F.silu(g) * u, w_down.to(dt))


def reference_attention_head(
    dk: int,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    x_seq: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Returns `(attn_weights, output)` matching `attentionWeightsF` & `attentionHeadF` (`FloatNumerics.lean`)."""
    dt = x_seq.dtype
    q = F.linear(x_seq, w_q.to(dt))
    k = F.linear(x_seq, w_k.to(dt))
    v = F.linear(x_seq, w_v.to(dt))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(dk))
    weights = F.softmax(scores, dim=-1)
    out = F.linear(weights @ v, w_o.to(dt))
    return weights, out


def reference_layer_norm(eps: float, x: torch.Tensor) -> torch.Tensor:
    """Affine-free `LayerNorm` matching `layerNormF` (`FloatNumerics.lean`)."""
    mu = x.mean(dim=-1, keepdim=True)
    centered = x - mu
    denom = torch.sqrt(centered.pow(2).mean(dim=-1, keepdim=True) + float(eps))
    return centered / denom


def reference_adaln_zero_block(
    eps: float,
    alpha: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns `(ln_x, modulated_x, block_out)` matching `adaLNZeroBlockF` (`FloatNumerics.lean`)."""
    dt = x.dtype
    ln_x = reference_layer_norm(eps, x)
    mod_x = (1.0 + gamma.to(dt)) * ln_x + beta.to(dt)
    sub = reference_swiglu_ffn(w_gate, w_up, w_down, mod_x)
    out = x + alpha.to(dt) * sub
    return ln_x, mod_x, out


# ============================================================================
# 3. Fast/Slow Clock Action, 5 Noether Depth Charges, Bianchi, & Classicals
# ============================================================================


def fast_clock_action_and_costate(
    h0: torch.Tensor,
    blocks: Sequence[nn.Module],
    terminal_loss_fn: Callable[[torch.Tensor], torch.Tensor],
    candidate_trajectory: Optional[Sequence[torch.Tensor]] = None,
) -> Dict[str, object]:
    """Pontryagin fast-clock forward action & backward adjoint costate verification (`Ch04A`, `Ch04C`)."""
    traj: list[torch.Tensor] = [h0.detach().clone().requires_grad_(True)]
    h = traj[0]
    for blk in blocks:
        h_next = blk(h)
        traj.append(h_next)

    loss = terminal_loss_fn(traj[-1])
    grads = torch.autograd.grad(loss, traj, allow_unused=True)
    costates = [
        g.detach().clone() if g is not None else torch.zeros_like(t.detach())
        for t, g in zip(traj, grads)
    ]

    if candidate_trajectory is None:
        defect = 0.0
    else:
        if len(candidate_trajectory) != len(blocks) + 1:
            raise ValueError(
                f"candidate_trajectory length ({len(candidate_trajectory)}) must equal len(blocks) + 1 ({len(blocks) + 1})."
            )
        diffs = []
        for l_idx, blk in enumerate(blocks):
            with torch.no_grad():
                f_cand = blk(candidate_trajectory[l_idx])
                diffs.append((candidate_trajectory[l_idx + 1] - f_cand).pow(2).mean())
        defect = float(torch.stack(diffs).mean().cpu()) if len(diffs) > 0 else 0.0

    return {
        "loss": float(loss.detach().cpu()),
        "trajectory": [t.detach() for t in traj],
        "costates": costates,
        "forward_constraint_defect": defect,
    }


def verify_cotangent_symplectic_duality(
    step_fn,
    h: torch.Tensor,
    dh: torch.Tensor,
    dp_next: torch.Tensor,
) -> float:
    """Verifies cotangent pushforward duality `<dp_next, J dh> - <J^T dp_next, dh> == 0` (`Ch04B`)."""
    acc_dt = scalar_accum_dtype(h.dtype)
    hf = h.detach().to(acc_dt).requires_grad_(True)
    dhf, dpf = dh.to(acc_dt), dp_next.to(acc_dt)
    _, jvp_val = torch.autograd.functional.jvp(step_fn, (hf,), (dhf,))
    _, vjp_val = torch.autograd.functional.vjp(step_fn, (hf,), (dpf,))
    jvp_t = jvp_val[0] if isinstance(jvp_val, tuple) else jvp_val
    vjp_t = vjp_val[0] if isinstance(vjp_val, tuple) else vjp_val
    lhs = scalar_dot(dpf.reshape(-1), jvp_t.reshape(-1))
    rhs = scalar_dot(vjp_t.reshape(-1), dhf.reshape(-1))
    return float((lhs - rhs).abs().cpu())


class _DepthChargesDict(dict):
    """5-entry Noether depth-charge dictionary supporting legacy diagnostic aliases cleanly."""

    def __init__(self, primary: Dict[str, torch.Tensor], aliases: Dict[str, torch.Tensor]) -> None:
        super().__init__(primary)
        self._aliases = aliases

    def __getitem__(self, key: str) -> torch.Tensor:
        if super().__contains__(key):
            return super().__getitem__(key)
        if key in self._aliases:
            return self._aliases[key]
        raise KeyError(key)


def compute_depth_conserved_charges(
    trajectory: Sequence[torch.Tensor],
    costates: Sequence[torch.Tensor],
    a_stiff: Optional[torch.Tensor] = None,
    j_skew: Optional[torch.Tensor] = None,
    v_flow: Optional[Sequence[torch.Tensor] | torch.Tensor] = None,
    attn_probs: Optional[torch.Tensor] = None,
    w_v: Optional[torch.Tensor] = None,
    w_o: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Computes all 5 exact Noether depth charges from `Ch04C` (`ExportVectors.lean` v2 parity).

    1. `sod_bivector`: Exterior angular momentum bivector `p h^T - h p^T` (`SO(d)` Noether).
    2. `weyl_virial`: Scale dilation pairing `<p, h>` (`R_+` Weyl dilation).
    3. `shadow_hamiltonian`: Discrete symplectic shadow energy along `(h_l, h_{l+1})` (`Symplectic`).
    4. `so2_helicity`: Complex/rotary helicity pairing `<p, J_skew h>` (`SO(2)` complex phase).
    5. `autonomous_flow_pairing`: Autonomous depth-translation pairing `<p, v_flow>` (`R_tau`).
    """
    if len(trajectory) == 0:
        raise ValueError("trajectory must be non-empty.")
    acc_dt = scalar_accum_dtype(trajectory[0].dtype)
    dev = trajectory[0].device
    d_dim = trajectory[0].shape[-1]

    if j_skew is not None:
        j_mat = j_skew.to(device=dev, dtype=acc_dt)
    else:
        j_mat = torch.zeros(d_dim, d_dim, dtype=acc_dt, device=dev)
        n_pairs = d_dim // 2
        if n_pairs > 0:
            idx_even = torch.arange(0, 2 * n_pairs, 2, device=dev)
            j_mat[idx_even, idx_even + 1] = -1.0
            j_mat[idx_even + 1, idx_even] = 1.0

    bivectors, ang_norms, virials, helicities, flow_pairings = [], [], [], [], []
    n_steps = min(len(trajectory), len(costates))
    for l_idx in range(n_steps):
        hl = trajectory[l_idx].reshape(-1, d_dim).to(acc_dt)
        pl = costates[l_idx].reshape(-1, d_dim).to(acc_dt)
        bivectors.append((pl.unsqueeze(-1) * hl.unsqueeze(-2) - hl.unsqueeze(-1) * pl.unsqueeze(-2)).mean(dim=0))

        h_sq = scalar_norm_sq(hl, dim=-1)
        p_sq = scalar_norm_sq(pl, dim=-1)
        hp = scalar_dot(pl, hl, dim=-1)
        ang_norms.append((2.0 * (h_sq * p_sq - hp * hp)).clamp_min(0.0).sqrt().mean())
        virials.append(hp.mean())
        helicities.append(scalar_dot(pl, hl @ j_mat.transpose(0, 1), dim=-1).mean())

        if v_flow is not None:
            vf_raw = v_flow[min(l_idx, len(v_flow) - 1)] if isinstance(v_flow, (list, tuple)) else (
                v_flow[min(l_idx, v_flow.shape[0] - 1)] if v_flow.ndim == trajectory[0].ndim + 1 else v_flow
            )
            vf_l = vf_raw.reshape(-1, d_dim).to(acc_dt)
        elif (l_idx + 1) < len(trajectory):
            vf_l = trajectory[l_idx + 1].reshape(-1, d_dim).to(acc_dt) - hl
        elif l_idx > 0:
            vf_l = hl - trajectory[l_idx - 1].reshape(-1, d_dim).to(acc_dt)
        else:
            vf_l = torch.zeros_like(hl)
        flow_pairings.append(scalar_dot(pl, vf_l, dim=-1).mean())

    if a_stiff is not None and len(trajectory) >= 2:
        shadow_t = torch.stack([
            discrete_shadow_hamiltonian(a_stiff, trajectory[i], trajectory[i + 1]).mean()
            for i in range(len(trajectory) - 1)
        ])
    else:
        shadow_t = torch.zeros(max(1, len(trajectory) - 1), dtype=acc_dt, device=dev)

    prob_sum = (
        scalar_sum(attn_probs, dim=-1).to(torch.float32).mean()
        if attn_probs is not None
        else torch.tensor(1.0, device=dev)
    )
    vo_def = (
        compute_vo_gram_balance_defect(w_v, w_o)
        if (w_v is not None and w_o is not None)
        else torch.tensor(0.0, device=dev)
    )

    primary = {
        "sod_bivector": torch.stack(bivectors),
        "weyl_virial": torch.stack(virials),
        "shadow_hamiltonian": shadow_t,
        "so2_helicity": torch.stack(helicities),
        "autonomous_flow_pairing": torch.stack(flow_pairings),
    }
    aliases = {
        "angular_bivector_norm": torch.stack(ang_norms),
        "radial_virial_pairing": primary["weyl_virial"],
        "shadow_hamiltonian_energy": primary["shadow_hamiltonian"],
        "probability_simplex_sum": prob_sum,
        "vo_synaptic_gram_defect": vo_def,
    }
    return _DepthChargesDict(primary, aliases)


def training_least_action_step_and_gap(
    grad: torch.Tensor,
    metric_diag: Optional[torch.Tensor] = None,
    damping: float = 1.0,
    candidate_velocity: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, float]:
    """Slow-clock Onsager-Machlup / least-action velocity `v* = -(damping * G)^{-1} grad` & quadratic gap (`Ch04C`)."""
    gf = promote_at_least_fp32(grad)
    acc_dt = gf.dtype
    g_met = (
        torch.ones_like(gf) * float(damping)
        if metric_diag is None
        else (metric_diag.to(acc_dt).clamp_min(1e-12) * float(damping))
    )
    v_star = -gf / g_met
    if candidate_velocity is None:
        gap = 0.0
    else:
        diff = candidate_velocity.to(acc_dt) - v_star
        gap = float((0.5 * scalar_sum(diff * g_met * diff)).cpu())
    return v_star.to(grad.dtype), gap


def audit_simplicial_bianchi_d2_d1(
    d1_inc: torch.Tensor,
    d2_inc: torch.Tensor,
) -> float:
    """Verifies topological coboundary exactness `||d2 @ d1||_F == 0` (`d^2 = 0`, `Ch11B`)."""
    acc_dt = scalar_accum_dtype(d1_inc.dtype)
    prod = d2_inc.to(acc_dt) @ d1_inc.to(acc_dt)
    return float(scalar_norm_sq(prod).sqrt().cpu())


def hrr_phase_bind(role_phases: torch.Tensor, filler: torch.Tensor) -> torch.Tensor:
    """Unitary `SO(2)^{d/2}` phase role-filler binding preserving `||filler||_2` natively (`Ch11B`)."""
    if filler.shape[-1] % 2 != 0:
        raise ValueError(f"filler last dimension must be even, got {filler.shape[-1]}.")
    dtype = filler.dtype
    ph = role_phases.to(dtype) if is_fp64_dtype(dtype) else role_phases
    c, s = torch.cos(ph).to(dtype), torch.sin(ph).to(dtype)
    fp = filler.reshape(*filler.shape[:-1], filler.shape[-1] // 2, 2)
    return torch.stack((c * fp[..., 0] - s * fp[..., 1], s * fp[..., 0] + c * fp[..., 1]), dim=-1).flatten(-2)


def hrr_phase_unbind(role_phases: torch.Tensor, bound_memory: torch.Tensor) -> torch.Tensor:
    """Exact adjoint unitary phase unbinding `R(-theta)` (`hrr_phase_unbind(theta, hrr_phase_bind(theta, v)) == v`)."""
    return hrr_phase_bind(-role_phases, bound_memory)


class StiefelParsevalAutoencoder(nn.Module):
    """Weight-tied Stiefel autoencoder with `eval()` polar caching (`Ch19`)."""

    def __init__(self, d_in: int, k_latent: int, polar_steps: int = 6) -> None:
        super().__init__()
        if k_latent > d_in:
            raise ValueError(f"k_latent={k_latent} must be <= d_in={d_in}.")
        self.d_in = int(d_in)
        self.k_latent = int(k_latent)
        self.polar_steps = int(polar_steps)
        self.weight = nn.Parameter(torch.empty(self.k_latent, self.d_in))
        nn.init.orthogonal_(self.weight)
        self._eval_weight_cache: Optional[torch.Tensor] = None
        self._eval_cache_version: int = -1

    def invalidate_cache(self) -> None:
        self._eval_weight_cache = None
        self._eval_cache_version = -1

    def train(self, mode: bool = True) -> "StiefelParsevalAutoencoder":
        self.invalidate_cache()
        return super().train(mode)

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        self.invalidate_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def stiefel_encoder(self) -> torch.Tensor:
        can_use_eval_cache = (not self.training) and (not torch.is_grad_enabled())
        if can_use_eval_cache and self._eval_weight_cache is not None:
            if (
                self._eval_cache_version == self.weight._version
                and self._eval_weight_cache.device == self.weight.device
                and self._eval_weight_cache.dtype == self.weight.dtype
            ):
                return self._eval_weight_cache
        w = dyadic_polar_retract_2d(self.weight, steps=self.polar_steps)
        if can_use_eval_cache:
            self._eval_weight_cache = w.detach()
            self._eval_cache_version = self.weight._version
        return w

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        w = self.stiefel_encoder().to(x.dtype)
        return F.linear(x, w)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        w = self.stiefel_encoder().to(z.dtype)
        return F.linear(z, w.transpose(0, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        w = self.stiefel_encoder()
        z = F.linear(x, w.to(x.dtype))
        x_hat = F.linear(z, w.to(z.dtype).transpose(0, 1))
        return z, x_hat


def grand_canonical_hopfield_retrieve(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    beta: float = 8.0,
    b_sink: float = 0.0,
    orthogonalize_memory: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exponential Modern Hopfield associative retrieval with vacuum sink (`Ch19`).

    Defaults to exponential softmax retrieval `probs_mem @ values` (`orthogonalize_memory=False`),
    with optional linear Gram pseudoinverse `orthogonalize_memory=True` for correlated bases.
    """
    if orthogonalize_memory:
        acc_dt = scalar_accum_dtype(queries.dtype)
        qf, kf, vf = queries.to(acc_dt), keys.to(acc_dt), values.to(acc_dt)
        scores = float(beta) * (qf @ kf.transpose(0, 1))
    else:
        scores = promote_at_least_fp32(queries @ keys.to(queries.dtype).transpose(0, 1)) * float(beta)

    sink_col = torch.full((*scores.shape[:-1], 1), float(b_sink), dtype=scores.dtype, device=queries.device)
    probs_aug = scalar_softmax_fp32(torch.cat((scores, sink_col), dim=-1), dim=-1)
    probs_mem, p_sink = probs_aug[..., :-1], probs_aug[..., -1]

    if orthogonalize_memory:
        gram = kf @ kf.transpose(0, 1) + 1e-6 * torch.eye(kf.shape[0], dtype=acc_dt, device=kf.device)
        lin_recall = qf @ (kf.transpose(0, 1) @ torch.linalg.solve(gram, vf))
        retrieved = ((1.0 - p_sink.unsqueeze(-1)) * lin_recall).to(values.dtype)
    else:
        retrieved = probs_mem.to(values.dtype) @ values
    return retrieved, p_sink.to(torch.float32)
