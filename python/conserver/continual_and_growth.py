"""Wake-Sleep nullspace consolidation, quarantine staging, unlearning, reset, growth, and surgery.

Monograph & Lean 4 Alignment:
- `Conserver/Part2Highway/Ch05A_UnsharedDepthGaugeAndLegendre.lean` (`prune_gauge_folded_layers`)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch15_ContinualMergingAndLifecycle.lean`:
  - `cubic_newton_schulz_breaks_pre_projection_vs_post_ns_pi_muon_nonforgetting`
  - `wake_sleep_continual_consolidation_zero_forgetting_and_kv_eviction`
  - `multilayer_nullspace_projected_gradient_sleep_exact_invariance_and_descent`
  - `covariant_nullspace_machine_unlearning_zero_collateral_damage`
  - `phoenix_generational_reset_rank_compression_restores_nullspace_plasticity`
  - `knowledge_distillation_logit_gram_gauge_invariance_vs_hidden_mse`
  - `isometric_nullspace_expansion_zero_step0_defect_and_instant_symmetry_breaking`
  - `paired_router_dense_to_moe_exact_step0_identity`
- `Conserver/Part6DynamicsLifecycleAndControl/Ch17_ConserverMasterArchitecture.lean`
  (`iso_active_flop_config`, `retrofit_pretrained_checkpoint_`)
"""

from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import Section
from conserver.ffn_moe_and_block import ConserverBlock, ConserverFFN
from conserver.linear_and_gates import ConserverLinear, fast_block_walsh_hadamard
from conserver.orthogonal_retraction import (
    complex_polar_retract_3d,
    dyadic_polar_retract_2d,
    dyadic_polar_retract_3d,
    fp64_solver_eye,
    fp64_solver_zeros,
    is_fp64_dtype,
    proj_null_2pass,
    promote_at_least_fp32,
    quaternion_polar_retract,
    quaternion_to_real_block4,
    real_block4_to_quaternion,
    scalar_accum_dtype,
    scalar_mean_sq,
    scalar_norm_sq,
    to_fp64_solver,
)

_WritedownSite = Union[ConserverLinear, ConserverFFN]


def _iter_writedown_sites(model: nn.Module) -> Iterator[Tuple[str, _WritedownSite]]:
    """Yields `(port_key, linear_port_or_moe_ffn)` across all `ConserverBlock` write-down ports."""
    for name, mod in model.named_modules():
        if isinstance(mod, ConserverBlock):
            yield f"{name}.attn.o_proj", mod.attn.o_proj
            if mod.ffn.num_experts == 1:
                yield f"{name}.ffn.w_down", mod.ffn.w_down
            else:
                yield f"{name}.ffn", mod.ffn
            if mod.use_sheaf and mod.sheaf is not None:
                yield f"{name}.sheaf.out_proj", mod.sheaf.out_proj


def _extract_promoted_logits(out: object) -> torch.Tensor:
    """Extracts logits tensor from model output container and promotes half-precision to `FP32`."""
    raw = out["logits"] if isinstance(out, dict) else (out[0] if isinstance(out, tuple) else out)
    return promote_at_least_fp32(raw)


def _svd_row_span(mat_2d: torch.Tensor, energy_threshold: float) -> torch.Tensor:
    """Right-singular orthonormal basis `(d_in, r)` of `mat_2d` without Gram squaring."""
    _, s, vh = torch.linalg.svd(mat_2d, full_matrices=False)
    if s.numel() == 0:
        return vh.mH[:, :0]
    amp_tol = max(math.sqrt(max(0.0, float(energy_threshold))), 1e-14)
    return vh[s > (s[0].clamp_min(1e-30) * amp_tol)].mH


def _orthonormal_activation_span(
    acts_2d: torch.Tensor,
    energy_threshold: float = 1e-4,
) -> torch.Tensor:
    """Computes an `FP64` orthonormal basis `V_act` (`(d_in, r)`) for row activations `acts_2d`."""
    if acts_2d.numel() == 0:
        return fp64_solver_zeros(acts_2d.shape[-1], 0, device=acts_2d.device)
    return _svd_row_span(to_fp64_solver(acts_2d.detach()), energy_threshold)


def _complex_band_activation_spans(
    acts_2d: torch.Tensor,
    n_bands: int,
    energy_threshold: float = 1e-4,
) -> List[torch.Tensor]:
    """Computes per-band complex `FP64` Hermitian orthonormal bases `V_b` for `Z_in^H`."""
    d_in = acts_2d.shape[-1]
    b_in = (d_in // 2) // max(1, int(n_bands))
    if acts_2d.numel() == 0:
        empty_r = fp64_solver_zeros(b_in, 0, device=acts_2d.device)
        empty_c = torch.complex(empty_r, empty_r)
        return [empty_c.clone() for _ in range(n_bands)]
    x64 = to_fp64_solver(acts_2d.detach()).reshape(-1, n_bands, b_in, 2)
    z_in = torch.complex(x64[..., 0], x64[..., 1])
    return [_svd_row_span(z_in[:, b_idx, :], energy_threshold) for b_idx in range(n_bands)]


def _quaternion_right_module_span(
    acts_2d: torch.Tensor,
    energy_threshold: float = 1e-4,
) -> torch.Tensor:
    """Computes `FP64` orthonormal basis closed under right multiplication by `{1, i, j, k}`."""
    if acts_2d.numel() == 0:
        return fp64_solver_zeros(acts_2d.shape[-1], 0, device=acts_2d.device)
    x64 = to_fp64_solver(acts_2d.detach())
    in_q = x64.shape[-1] // 4
    v0, v1, v2, v3 = x64.reshape(-1, in_q, 4).unbind(dim=-1)
    r_i = torch.stack((-v1, v0, v3, -v2), dim=-1).reshape(-1, 4 * in_q)
    r_j = torch.stack((-v2, -v3, v0, v1), dim=-1).reshape(-1, 4 * in_q)
    r_k = torch.stack((-v3, v2, -v1, v0), dim=-1).reshape(-1, 4 * in_q)
    return _orthonormal_activation_span(
        torch.cat((x64, r_i, r_j, r_k), dim=0), energy_threshold=energy_threshold
    )


def _proj_complex_right_null_2pass(
    dw_r: torch.Tensor,
    dw_i: torch.Tensor,
    v_c: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """2-pass complex right-nullspace projection ensuring `(dw_r + i dw_i) @ Z_in^T == 0`."""
    if v_c.numel() == 0:
        return dw_r, dw_i
    dwc = torch.complex(to_fp64_solver(dw_r), to_fp64_solver(dw_i))
    vc_conj = v_c.conj()
    vc_t = v_c.transpose(0, 1)
    u1 = dwc - (dwc @ vc_conj) @ vc_t
    u2 = u1 - (u1 @ vc_conj) @ vc_t
    return u2.real.to(dw_r.dtype), u2.imag.to(dw_i.dtype)


@torch.no_grad()
def _prepare_port_for_additive_sleep_(port: ConserverLinear) -> None:
    """Folds `gain` and pre-retracts `stiefel` once while preserving `port.algebra` (`Ch15`).

    Whole-matrix polar retraction *after* a nullspace update would rotate the update back into
    the anchor span (`-42/125 < 0` in `Ch15`). Folding `gain` and setting `port.stiefel = False`
    keeps `port` linear in its native Hurwitz algebra parameters (`real`, `complex_band`,
    `complex_3gemm`, or `quaternion`) with zero algebra erasure.
    """
    g64 = float(to_fp64_solver(port.gain.detach()).cpu())
    if not port.stiefel and g64 == 1.0:
        return
    p_steps = max(6 if is_fp64_dtype(port.gain.dtype) else 5, port.polar_steps)
    if port.algebra == "real":
        w = to_fp64_solver(port.weight.detach())
        if port.stiefel:
            w = dyadic_polar_retract_2d(w, steps=p_steps)
        port.weight.copy_((w * g64).to(port.weight.dtype))
    elif port.algebra in ("complex_band", "complex_3gemm"):
        wr = to_fp64_solver(port.w_real.detach())
        wi = to_fp64_solver(port.w_imag.detach())
        if port.stiefel:
            wr, wi = complex_polar_retract_3d(wr, wi, steps=p_steps)
        port.w_real.copy_((wr * g64).to(port.w_real.dtype))
        port.w_imag.copy_((wi * g64).to(port.w_imag.dtype))
    else:
        qw = to_fp64_solver(port.q_weight.detach())
        if port.stiefel:
            qw = quaternion_polar_retract(qw, steps=p_steps)
        port.q_weight.copy_((qw * g64).to(port.q_weight.dtype))
    port.stiefel = False
    port.gain.fill_(1.0)
    port.invalidate_cache()


@torch.no_grad()
def _capture_writedown_activations_raw(
    model: nn.Module,
    anchor_sec: Section,
    is_causal: bool = True,
) -> Dict[str, Tuple[str, int, torch.Tensor]]:
    """Captures raw valid anchor input activations `(algebra, n_bands, acts_2d)` at write-down ports."""
    captured: Dict[str, list[torch.Tensor]] = {}
    meta: Dict[str, Tuple[str, int]] = {}
    handles = []

    def make_linear_hook(key: str, port: ConserverLinear):
        meta[key] = (port.algebra, port.n_bands)

        def _hook(_mod, inputs, _output):
            xin = inputs[0].detach()
            if port.hadamard_in:
                xin = fast_block_walsh_hadamard(xin, block_size=port.hadamard_block_size)
            valid_x = (
                xin[anchor_sec.valid_mask]
                if xin.shape[:2] == anchor_sec.valid_mask.shape
                else xin.reshape(-1, xin.shape[-1])
            )
            captured.setdefault(key, []).append(valid_x)

        return _hook

    def make_ffn_hook(key: str, ffn: ConserverFFN):
        for e in range(ffn.num_experts):
            meta[f"{key}.expert_{e}"] = ("real", 1)

        def _hook(_mod, inputs, _output):
            xin = inputs[0].detach()
            valid_x = (
                xin[anchor_sec.valid_mask]
                if xin.shape[:2] == anchor_sec.valid_mask.shape
                else xin.reshape(-1, xin.shape[-1])
            )
            if ffn.hadamard_in and ffn.hadamard_block_in >= 2:
                valid_x = fast_block_walsh_hadamard(valid_x, block_size=ffn.hadamard_block_in)
            with torch.no_grad():
                wg, wu, _ = ffn._effective_moe_weights()
                for e in range(ffn.num_experts):
                    ge = F.linear(valid_x, wg[e].to(valid_x.dtype))
                    ue = F.linear(valid_x, wu[e].to(valid_x.dtype))
                    captured.setdefault(f"{key}.expert_{e}", []).append(ffn._gate_fn(ge, ue))

        return _hook

    for key, site in _iter_writedown_sites(model):
        hook = (
            make_linear_hook(key, site)
            if isinstance(site, ConserverLinear)
            else make_ffn_hook(key, site)
        )
        handles.append(site.register_forward_hook(hook))

    was_training = model.training
    model.eval()
    try:
        model(anchor_sec, is_causal=is_causal)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    return {
        key: (meta[key][0], meta[key][1], torch.cat(chunks, dim=0))
        for key, chunks in captured.items()
    }


@torch.no_grad()
def _capture_writedown_bases(
    model: nn.Module,
    anchor_sec: Section,
    is_causal: bool = True,
    energy_threshold: float = 1e-4,
) -> Dict[str, torch.Tensor]:
    """Captures `FP64` real orthonormal input-activation bases `(d_in, r)` at write-down ports."""
    raw = _capture_writedown_activations_raw(model, anchor_sec, is_causal=is_causal)
    return {
        key: _orthonormal_activation_span(acts, energy_threshold=energy_threshold)
        for key, (_alg, _nb, acts) in raw.items()
    }


@torch.no_grad()
def _apply_projected_linear_sleep_step_(
    port: ConserverLinear,
    basis_obj: object,
    lr: float,
    use_polar: bool,
    grad_override: Optional[Tuple[torch.Tensor, ...]] = None,
) -> None:
    """Applies one algebra-preserving post-polar `FP64` right-nullspace step on `port` (`Ch15`)."""
    aspect = math.sqrt(max(1.0, float(port.out_features) / float(port.in_features)))
    step_scale = -float(lr) * aspect
    p_steps = 6 if is_fp64_dtype(port.gain.dtype) else 5

    if port.algebra == "real":
        g_raw = grad_override[0] if grad_override is not None else port.weight.grad
        if g_raw is None:
            return
        g64 = to_fp64_solver(g_raw)
        u64 = (
            dyadic_polar_retract_2d(g64, steps=p_steps, allow_svd_fallback=False)
            if use_polar
            else g64
        )
        basis: torch.Tensor = basis_obj  # type: ignore[assignment]
        if basis is not None and basis.numel() > 0:
            u64 = proj_null_2pass(u64, basis, right=True)
        port.weight.add_(u64.to(port.weight.dtype), alpha=step_scale)
        port.invalidate_cache()
        return

    if port.algebra in ("complex_band", "complex_3gemm"):
        gr = grad_override[0] if grad_override is not None else port.w_real.grad
        gi = grad_override[1] if grad_override is not None else port.w_imag.grad
        if gr is None or gi is None:
            return
        gr64, gi64 = to_fp64_solver(gr), to_fp64_solver(gi)
        ur64, ui64 = (
            complex_polar_retract_3d(gr64, gi64, steps=p_steps) if use_polar else (gr64, gi64)
        )
        c_bases: List[torch.Tensor] = basis_obj  # type: ignore[assignment]
        if port.algebra == "complex_band":
            for b_idx in range(min(port.n_bands, len(c_bases))):
                ur64[b_idx], ui64[b_idx] = _proj_complex_right_null_2pass(
                    ur64[b_idx], ui64[b_idx], c_bases[b_idx]
                )
        elif len(c_bases) > 0:
            ur64, ui64 = _proj_complex_right_null_2pass(ur64, ui64, c_bases[0])
        port.w_real.add_(ur64.to(port.w_real.dtype), alpha=step_scale)
        port.w_imag.add_(ui64.to(port.w_imag.dtype), alpha=step_scale)
        port.invalidate_cache()
        return

    # Quaternion algebra: right-module span commutes with left-quaternionic structure
    gq = grad_override[0] if grad_override is not None else port.q_weight.grad
    if gq is None:
        return
    gq64 = to_fp64_solver(gq)
    uq64 = quaternion_polar_retract(gq64, steps=p_steps) if use_polar else gq64
    q_basis: torch.Tensor = basis_obj  # type: ignore[assignment]
    if q_basis is not None and q_basis.numel() > 0:
        uq64 = real_block4_to_quaternion(
            proj_null_2pass(quaternion_to_real_block4(uq64), q_basis, right=True)
        )
    port.q_weight.add_(uq64.to(port.q_weight.dtype), alpha=step_scale)
    port.invalidate_cache()


def nullspace_sleep_(
    model: nn.Module,
    anchor_sec: Section,
    new_task_loss_fn: Callable[[], torch.Tensor],
    lr: float = 0.02,
    steps: int = 1,
    energy_threshold: float = 1e-4,
    is_causal: bool = True,
    use_polar: bool = True,
) -> Dict[str, float]:
    """Consolidates a new task strictly inside the multi-layer write-down nullspace of `anchor_sec` (`Ch15`).

    Preserves `port.algebra` (`real`, `complex_band`, `complex_3gemm`, `quaternion`) and maintains
    `FP64` basis precision so anchor outputs stay invariant to `< 1e-6` (`FP32`) / `< 1e-13` (`FP64`).
    """
    raw_acts = _capture_writedown_activations_raw(model, anchor_sec, is_causal=is_causal)
    algebra_bases: Dict[str, object] = {}
    null_fracs: List[float] = []

    for key, (alg, n_b, acts) in raw_acts.items():
        if alg in ("complex_band", "complex_3gemm"):
            eff_b = n_b if alg == "complex_band" else 1
            cb = _complex_band_activation_spans(
                acts, n_bands=eff_b, energy_threshold=energy_threshold
            )
            algebra_bases[key] = cb
            for b_mat in cb:
                null_fracs.append(1.0 - float(b_mat.shape[1]) / float(max(1, b_mat.shape[0])))
        else:
            span_fn = (
                _quaternion_right_module_span
                if alg == "quaternion"
                else _orthonormal_activation_span
            )
            rb = span_fn(acts, energy_threshold=energy_threshold)
            algebra_bases[key] = rb
            null_fracs.append(1.0 - float(rb.shape[1]) / float(max(1, rb.shape[0])))

    target_sites = list(_iter_writedown_sites(model))
    for _key, site in target_sites:
        if isinstance(site, ConserverLinear):
            _prepare_port_for_additive_sleep_(site)
        else:
            with torch.no_grad():
                if site.stiefel_experts:
                    _, _, wd = site._effective_moe_weights()
                    site.moe_down.copy_(wd)
                    site.moe_gain.fill_(1.0)
                    site.stiefel_experts = False
                else:
                    site.moe_down.mul_(site.moe_gain)
                    site.moe_gain.fill_(1.0)

    initial_loss = 0.0
    final_loss = 0.0
    for step_idx in range(steps):
        model.zero_grad(set_to_none=True)
        loss = new_task_loss_fn()
        val = float(loss.detach().cpu())
        if step_idx == 0:
            initial_loss = val
        final_loss = val
        loss.backward()

        with torch.no_grad():
            for key, site in target_sites:
                if isinstance(site, ConserverLinear):
                    _apply_projected_linear_sleep_step_(
                        site, algebra_bases.get(key), lr=lr, use_polar=use_polar
                    )
                else:
                    if site.moe_down.grad is None:
                        continue
                    g3 = to_fp64_solver(site.moe_down.grad)
                    p_steps = 6 if is_fp64_dtype(site.moe_down.dtype) else 5
                    u3 = (
                        dyadic_polar_retract_3d(g3, steps=p_steps, allow_svd_fallback=False)
                        if use_polar
                        else g3
                    )
                    for e in range(site.num_experts):
                        basis_e = algebra_bases.get(f"{key}.expert_{e}")
                        if isinstance(basis_e, torch.Tensor) and basis_e.numel() > 0:
                            u3[e] = proj_null_2pass(u3[e], basis_e, right=True)
                    aspect = math.sqrt(max(1.0, float(g3.shape[1]) / float(g3.shape[2])))
                    site.moe_down.add_(u3.to(site.moe_down.dtype), alpha=-float(lr) * aspect)

    model.zero_grad(set_to_none=True)
    mean_null_frac = sum(null_fracs) / float(len(null_fracs)) if len(null_fracs) > 0 else 0.0
    return {
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "mean_nullspace_fraction": mean_null_frac,
    }


class WakeQuarantineBuffer:
    """Quarantines wake-phase episodes until corroborated (`>= k` observations) and Weiszfeld-filtered (`Ch15`)."""

    def __init__(self, corroboration_min_count: int = 2, tau: float = 1.0) -> None:
        self.corroboration_min_count = max(1, int(corroboration_min_count))
        self.tau = float(tau)
        self._staged: Dict[str, List[Tuple[object, torch.Tensor]]] = {}

    def stage_episode(
        self,
        topic: str,
        inputs: torch.Tensor | Section,
        targets: torch.Tensor,
    ) -> int:
        bucket = self._staged.setdefault(str(topic), [])
        inp_saved = (
            inputs.replace_values(inputs.values.detach().clone())
            if isinstance(inputs, Section)
            else inputs.detach().clone()
        )
        bucket.append((inp_saved, targets.detach().clone()))
        return len(bucket)

    def is_corroborated(self, topic: str) -> bool:
        return len(self._staged.get(str(topic), [])) >= self.corroboration_min_count

    def consolidate_into_sleep_(
        self,
        model: nn.Module,
        anchor_sec: Section,
        lr: float = 0.02,
        steps: int = 2,
        energy_threshold: float = 1e-4,
        is_causal: bool = True,
    ) -> Dict[str, float]:
        """Aggregates corroborated topic episodes via Cauchy-Weiszfeld IRLS into `nullspace_sleep_` (`Ch15`)."""
        from conserver.distributed_and_robustness import cauchy_weiszfeld_robust_mean

        corroborated_topics = [t for t in list(self._staged.keys()) if self.is_corroborated(t)]
        if len(corroborated_topics) == 0:
            return {
                "consolidated_topics": 0.0,
                "initial_loss": 0.0,
                "final_loss": 0.0,
                "mean_nullspace_fraction": 1.0,
            }

        dev = anchor_sec.values.device
        acc_dt = scalar_accum_dtype(anchor_sec.values.dtype)
        weighted_episodes: List[Tuple[float, object, torch.Tensor]] = []
        was_training = model.training
        model.eval()
        with torch.no_grad():
            for t_key in corroborated_topics:
                eps_list = self._staged[t_key]
                ep_vecs = []
                for inp, tgt in eps_list:
                    inp_d = inp.to(dev) if isinstance(inp, Section) else inp.to(dev)
                    tgt_d = tgt.to(dev)
                    lg = _extract_promoted_logits(model(inp_d, is_causal=is_causal))
                    v_sz = lg.shape[-1]
                    lg_mean = lg.mean(dim=tuple(range(lg.ndim - 1)))
                    lg_std = lg_mean.std(correction=0).clamp_min(1e-6)
                    lg_feat = (lg_mean - lg_mean.mean()) / lg_std
                    t_flat = tgt_d.reshape(-1).to(torch.int64)
                    valid_t = t_flat[(t_flat >= 0) & (t_flat < v_sz)]
                    p_tgt = (
                        torch.bincount(valid_t, minlength=v_sz).to(lg.dtype)
                        / float(max(1, valid_t.numel()))
                    ) * math.sqrt(float(max(1, v_sz)))
                    ce_ep = F.cross_entropy(
                        lg.reshape(-1, v_sz), t_flat, ignore_index=-100
                    ).unsqueeze(0)
                    ep_vecs.append(torch.cat((lg_feat, p_tgt, ce_ep), dim=0))
                stacked = torch.stack(ep_vecs, dim=0)
                center = cauchy_weiszfeld_robust_mean(stacked, tau=self.tau, iters=6)
                dist_sq = scalar_mean_sq(stacked - center.unsqueeze(0), dim=-1)
                tau_sq = max(1e-8, self.tau * self.tau)
                eff_tau_sq = tau_sq * dist_sq.median().clamp_min(1e-6)
                w_irls = 1.0 / (1.0 + dist_sq / eff_tau_sq)
                w_norm = (w_irls / w_irls.sum().clamp_min(1e-12)).cpu().tolist()
                for w_val, (inp, tgt) in zip(w_norm, eps_list):
                    weighted_episodes.append(
                        (float(w_val) / float(len(corroborated_topics)), inp, tgt)
                    )
        if was_training:
            model.train()

        def _quarantine_loss() -> torch.Tensor:
            total = torch.zeros((), dtype=acc_dt, device=dev)
            for w_ep, inp, tgt in weighted_episodes:
                inp_d = inp.to(dev) if isinstance(inp, Section) else inp.to(dev)
                tgt_d = tgt.to(dev)
                lg = _extract_promoted_logits(model(inp_d, is_causal=is_causal))
                ce = F.cross_entropy(
                    lg.reshape(-1, lg.shape[-1]), tgt_d.reshape(-1), ignore_index=-100
                )
                total = total + float(w_ep) * ce.to(acc_dt)
            return total

        sleep_stats = nullspace_sleep_(
            model,
            anchor_sec=anchor_sec,
            new_task_loss_fn=_quarantine_loss,
            lr=lr,
            steps=steps,
            energy_threshold=energy_threshold,
            is_causal=is_causal,
            use_polar=True,
        )
        for t_key in corroborated_topics:
            self._staged.pop(t_key, None)

        sleep_stats["consolidated_topics"] = float(len(corroborated_topics))
        return sleep_stats


def margin_gibbs_unlearn_loss(
    per_example_nll: torch.Tensor,
    target_margin: float | torch.Tensor = 4.5,
    beta: float = 2.5,
) -> torch.Tensor:
    """Damped Boltzmann `Margin-Gibbs` (`SimNPO`) unlearning barrier (`Ch14B`, `Ch15`, `Ch16`).

    Computes `-(2 / beta) * log sigmoid(beta * (per_example_nll - target_margin))` in `FP32`,
    providing unit gradient when `nll < target_margin` and exponentially vanishing gradient once
    `nll > target_margin` so forget sequences saturate cleanly without uniform-noise overshoot.
    """
    b = max(1e-6, float(beta))
    nll_f = promote_at_least_fp32(per_example_nll)
    margin_t = (
        promote_at_least_fp32(target_margin).to(device=nll_f.device, dtype=nll_f.dtype)
        if isinstance(target_margin, torch.Tensor)
        else float(target_margin)
    )
    return -(2.0 / b) * F.logsigmoid(b * (nll_f - margin_t)).mean()


def covariant_nullspace_unlearn_(
    model: nn.Module,
    retain_sec: Section,
    forget_sec: Section,
    lr: float = 0.05,
    steps: int = 5,
    energy_threshold: float = 1e-4,
    is_causal: bool = True,
    mode: str = "uniform_kl",
    forget_targets: Optional[torch.Tensor] = None,
    target_margin: float = 4.5,
    beta: float = 2.5,
) -> Dict[str, float]:
    """Erases `forget_sec` associations inside `retain_sec`'s multi-layer write-down nullspace (`Ch15`).

    Supports `mode='uniform_kl'` (entropy maximization toward uniform vocabulary) and
    `mode='margin_gibbs'` (calibrated Boltzmann margin saturation when `forget_targets` are given).
    """
    if mode not in ("uniform_kl", "margin_gibbs"):
        raise ValueError(f"Unsupported mode={mode!r}, expected 'uniform_kl' or 'margin_gibbs'.")
    retain_detached = retain_sec.replace_values(retain_sec.values.detach())
    forget_detached = forget_sec.replace_values(forget_sec.values.detach())

    def _unlearn_loss() -> torch.Tensor:
        logits = _extract_promoted_logits(model(forget_detached, is_causal=is_causal))
        w = forget_detached.measure_weights(normalize=True)
        if mode == "margin_gibbs" and forget_targets is not None:
            tgt = forget_targets.to(device=logits.device, dtype=torch.int64)
            tok_nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).reshape(tgt.shape)
            seq_nll = (tok_nll * w).sum(dim=-1)
            return margin_gibbs_unlearn_loss(seq_nll, target_margin=target_margin, beta=beta)
        per_tok = -F.log_softmax(logits, dim=-1).mean(dim=-1)
        return (per_tok * w).sum(dim=-1).mean()

    return nullspace_sleep_(
        model,
        anchor_sec=retain_detached,
        new_task_loss_fn=_unlearn_loss,
        lr=lr,
        steps=steps,
        energy_threshold=energy_threshold,
        is_causal=is_causal,
        use_polar=True,
    )


def _shannon_effective_rank(mat_2d: torch.Tensor) -> float:
    """Computes Roy-Vetterli squared-singular-value Shannon effective rank `exp(-sum_i p_i log p_i)` (`Ch15`)."""
    s = torch.linalg.svdvals(to_fp64_solver(mat_2d.detach()))
    pos = s[s > 1e-12]
    if pos.numel() == 0:
        return 0.0
    p = (pos * pos) / scalar_norm_sq(pos)
    ent = -(p * p.log()).sum()
    return float(torch.exp(ent).cpu())


@dataclasses.dataclass
class PlasticityReport:
    """Layer-wise and aggregate spectral occupancy, Shannon effective rank, & nullspace report (`Ch15`)."""

    mean_active_rank_ratio: float
    mean_nullspace_ratio: float
    min_nullspace_ratio: float
    senescent: bool
    layer_nullspace_ratios: Dict[str, float]
    mean_weight_effective_rank: float = 1.0
    layer_weight_effective_ranks: Dict[str, float] = dataclasses.field(default_factory=dict)


@torch.no_grad()
def diagnose_plasticity(
    model: nn.Module,
    calib_sec: Section,
    energy_threshold: float = 1e-3,
    senescence_floor: float = 0.10,
    is_causal: bool = True,
) -> PlasticityReport:
    """Measures occupied activation rank `r_act`, nullspace `d - r_act`, and weight `r_eff` (`Ch15`)."""
    bases = _capture_writedown_bases(
        model, calib_sec, is_causal=is_causal, energy_threshold=energy_threshold
    )
    layer_null: Dict[str, float] = {}
    for key, b in bases.items():
        d_in = max(1, b.shape[0])
        r_act = b.shape[1]
        layer_null[key] = max(0.0, float(d_in - r_act) / float(d_in))

    weight_reffs: Dict[str, float] = {}
    for key, site in _iter_writedown_sites(model):
        if isinstance(site, ConserverLinear):
            weight_reffs[key] = _shannon_effective_rank(site.effective_weight())
        else:
            _, _, wd = site._effective_moe_weights()
            for e in range(site.num_experts):
                weight_reffs[f"{key}.expert_{e}"] = _shannon_effective_rank(wd[e])

    mean_w_reff = (
        sum(weight_reffs.values()) / float(len(weight_reffs)) if len(weight_reffs) > 0 else 1.0
    )

    if len(layer_null) == 0:
        return PlasticityReport(
            mean_active_rank_ratio=0.0,
            mean_nullspace_ratio=1.0,
            min_nullspace_ratio=1.0,
            senescent=False,
            layer_nullspace_ratios={},
            mean_weight_effective_rank=mean_w_reff,
            layer_weight_effective_ranks=weight_reffs,
        )

    vals = list(layer_null.values())
    mean_null = sum(vals) / float(len(vals))
    min_null = min(vals)
    return PlasticityReport(
        mean_active_rank_ratio=1.0 - mean_null,
        mean_nullspace_ratio=mean_null,
        min_nullspace_ratio=min_null,
        senescent=(min_null < float(senescence_floor)),
        layer_nullspace_ratios=layer_null,
        mean_weight_effective_rank=mean_w_reff,
        layer_weight_effective_ranks=weight_reffs,
    )


def phoenix_rebirth(
    teacher_model: nn.Module,
    distill_sections: Sequence[Section],
    student_config=None,
    anchor_targets: Optional[Sequence[torch.Tensor]] = None,
    anchor_ce_weight: float = 0.5,
    steps: int = 40,
    lr_muon: float = 0.02,
    lr_adam: float = 3e-3,
    temperature: float = 1.0,
    gram_weight: float = 0.1,
    spectral_decay: float = 0.05,
    is_causal: bool = True,
) -> nn.Module:
    """Generational rank-compression reset restoring fresh nullspace plasticity (`Ch15`).

    Uses `O(B * T * d^2)` dual feature-Gram identity `||S S^T - T T^T||_F^2 = ||S^T S||_F^2 + ||T^T T||_F^2 - 2 ||S^T T||_F^2`
    directly so zero `O(T^2)` or `O((B*T)^2)` token Gram matrices are materialized, plus optional
    ground-truth `anchor_targets` cross-entropy anchoring and spectral weight decay on unpinned write-down ports
    concentrating learned structure into a compact principal rank subspace (`r_eff_post < r_eff_pre`).
    """
    from conserver.model import Conserver
    from conserver.optimizer_and_losses import ConserverOptimizer

    cfg = copy.deepcopy(teacher_model.cfg) if student_config is None else student_config
    t_param = next(teacher_model.parameters())
    device = t_param.device
    student = Conserver(cfg).to(device=device, dtype=t_param.dtype)
    teacher_model.eval()

    pinned_boundary_ptrs: set[int] = set()
    t_cfg = getattr(teacher_model, "cfg", None)
    if (
        t_cfg is not None
        and getattr(cfg, "vocab_size", -1) == getattr(t_cfg, "vocab_size", -2)
        and getattr(cfg, "d_model", -1) == getattr(t_cfg, "d_model", -2)
    ):
        with torch.no_grad():
            if student.token_ingress is not None and getattr(teacher_model, "token_ingress", None) is not None:
                student.token_ingress.load_state_dict(teacher_model.token_ingress.state_dict())
                for p_b in student.token_ingress.parameters():
                    pinned_boundary_ptrs.add(p_b.data_ptr())
            if getattr(student, "out_norm", None) is not None and getattr(teacher_model, "out_norm", None) is not None:
                student.out_norm.load_state_dict(teacher_model.out_norm.state_dict())
            if (
                student.lm_head is not None
                and getattr(teacher_model, "lm_head", None) is not None
                and not getattr(cfg, "tie_embeddings", True)
            ):
                student.lm_head.load_state_dict(teacher_model.lm_head.state_dict())
                for p_l in student.lm_head.parameters():
                    pinned_boundary_ptrs.add(p_l.data_ptr())

    writedown_ptrs: set[int] = set()
    writedown_params: List[nn.Parameter] = []
    with torch.no_grad():
        for mod in student.modules():
            if isinstance(mod, ConserverBlock):
                ports_wd = [mod.attn.o_proj]
                if mod.ffn.num_experts == 1:
                    ports_wd.append(mod.ffn.w_down)
                else:
                    mod.ffn.stiefel_experts = False
                    mod.ffn.moe_down.mul_(0.05)
                    writedown_ptrs.add(mod.ffn.moe_down.data_ptr())
                    writedown_params.append(mod.ffn.moe_down)
                for p_wd in ports_wd:
                    p_wd.stiefel = False
                    for attr in ("weight", "w_real", "w_imag", "q_weight"):
                        t_p = getattr(p_wd, attr, None)
                        if isinstance(t_p, nn.Parameter):
                            t_p.mul_(0.05)
                            writedown_ptrs.add(t_p.data_ptr())
                            writedown_params.append(t_p)
                    p_wd.invalidate_cache()

    student.train()
    excluded_ptrs = writedown_ptrs | pinned_boundary_ptrs
    other_named = [(n, p) for n, p in student.named_parameters() if p.data_ptr() not in excluded_ptrs]
    opt = ConserverOptimizer(other_named, lr_muon=lr_muon, lr_adam=lr_adam)
    opt_wd = (
        torch.optim.AdamW(
            writedown_params,
            lr=max(float(lr_adam) * 5.0, 1e-2),
            weight_decay=float(spectral_decay),
        )
        if len(writedown_params) > 0
        else None
    )
    temp = max(1e-3, float(temperature))

    for step_idx in range(steps):
        idx_sec = step_idx % len(distill_sections)
        raw_sec = distill_sections[idx_sec]
        sec = raw_sec.replace_values(raw_sec.values.detach())
        with torch.no_grad():
            t_out = teacher_model(sec, is_causal=is_causal, return_diagnostics=True)
            t_logits = promote_at_least_fp32(t_out["logits"]) / temp
            t_probs = F.softmax(t_logits, dim=-1)
            t_h = F.normalize(promote_at_least_fp32(t_out["section"].values), dim=-1)

        opt.zero_grad(set_to_none=True)
        if opt_wd is not None:
            opt_wd.zero_grad(set_to_none=True)
        s_out = student(sec, is_causal=is_causal, return_diagnostics=True)
        s_raw_logits = promote_at_least_fp32(s_out["logits"])
        s_logits = s_raw_logits / temp
        s_log_probs = F.log_softmax(s_logits, dim=-1)

        w = sec.measure_weights(normalize=True)
        kl_tok = F.kl_div(s_log_probs, t_probs, reduction="none").sum(dim=-1)
        loss = (kl_tok * w).sum(dim=-1).mean() * (temp * temp)

        if anchor_targets is not None and len(anchor_targets) > 0 and anchor_ce_weight > 0.0:
            tgt = anchor_targets[step_idx % len(anchor_targets)].to(device)
            ce_anc = F.cross_entropy(
                s_raw_logits.reshape(-1, s_raw_logits.shape[-1]),
                tgt.reshape(-1),
                ignore_index=-100,
            )
            loss = loss + float(anchor_ce_weight) * ce_anc

        if gram_weight > 0.0:
            acc_dt = scalar_accum_dtype(s_raw_logits.dtype)
            mask_f = sec.valid_mask.unsqueeze(-1).to(acc_dt)
            s_h = F.normalize(promote_at_least_fp32(s_out["section"].values), dim=-1) * mask_f
            t_h_masked = t_h * mask_f
            valid_sq = sec.valid_mask.to(acc_dt).sum(dim=-1).clamp_min(1.0).pow(2)
            # O(B * T * d^2) feature-space cross-Gram identity (zero T x T or (B*T) x (B*T) allocation)
            c_ss = torch.bmm(s_h.transpose(1, 2), s_h)
            c_tt = torch.bmm(t_h_masked.transpose(1, 2), t_h_masked)
            c_st = torch.bmm(s_h.transpose(1, 2), t_h_masked)
            frob_sq = (
                scalar_norm_sq(c_ss, dim=(-2, -1))
                + scalar_norm_sq(c_tt, dim=(-2, -1))
                - 2.0 * scalar_norm_sq(c_st, dim=(-2, -1))
            ).clamp_min(0.0)
            gram_mse = (frob_sq / valid_sq).mean()
            loss = loss + float(gram_weight) * gram_mse

        loss.backward()
        opt.step()
        if opt_wd is not None:
            opt_wd.step()
            for mod in student.modules():
                if isinstance(mod, ConserverBlock):
                    mod.attn.o_proj.invalidate_cache()
                    if mod.ffn.num_experts == 1:
                        mod.ffn.w_down.invalidate_cache()

    return student


def _cat_dup(x: torch.Tensor, scale: float = 1.0, dim: int = 1) -> torch.Tensor:
    """Duplicates `x * scale` twice along `dim` for isometric `2x` width expansion."""
    xs = x * scale if scale != 1.0 else x
    return torch.cat((xs, xs), dim=dim)


@torch.no_grad()
def widen_model_2x(
    model: nn.Module,
    noise_scale: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    """Zero-step-0-defect isometric `2x` width expansion with `+-Delta_anti` symmetry breaking (`Ch15`)."""
    from conserver.model import Conserver

    if not isinstance(model, Conserver):
        raise TypeError(f"widen_model_2x expects a Conserver model, got {type(model).__name__}.")

    m_param = next(model.parameters())
    device = m_param.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    new_cfg = copy.deepcopy(model.cfg)
    new_cfg.d_model = 2 * model.cfg.d_model
    new_cfg.n_heads = 2 * model.cfg.n_heads
    new_cfg.d_ff = 2 * model.cfg.d_ff
    new_cfg.kv_rank = 2 * model.cfg.kv_rank
    new_cfg.epistemic_s0 = float(model.cfg.epistemic_s0) / math.sqrt(2.0)
    if new_cfg.n_bands is None and len(model.blocks) > 0 and model.blocks[0].attn.rot_dim > 0:
        new_cfg.n_bands = int(model.blocks[0].attn._rot_bands)

    widened = Conserver(new_cfg).to(device=device, dtype=m_param.dtype)
    s = 1.0 / math.sqrt(2.0)

    widened.chiral_vec.copy_(_cat_dup(model.chiral_vec, scale=s, dim=0))

    if model.token_ingress is not None and widened.token_ingress is not None:
        widened.token_ingress.embed.weight.copy_(
            _cat_dup(model.token_ingress.embed.weight, scale=0.5, dim=1)
        )

    if model.loop_norm is not None and widened.loop_norm is not None:
        widened.loop_norm = model.loop_norm.widen_2x()
    if model.pair_layer is not None and widened.pair_layer is not None:
        for attr in ("norm", "left_proj", "right_proj", "left_gate", "right_gate", "tri_out"):
            setattr(widened.pair_layer, attr, copy.deepcopy(getattr(model.pair_layer, attr)))
        for sub_p in (
            widened.pair_layer.left_proj,
            widened.pair_layer.right_proj,
            widened.pair_layer.tri_out,
        ):
            sub_p.invalidate_cache()
        widened.pair_layer.bias_proj.weight.copy_(
            _cat_dup(model.pair_layer.bias_proj.weight, dim=0)
        )
    for idx, blk in enumerate(model.blocks):
        widened.blocks[idx] = blk.widen_2x(noise_scale=noise_scale, generator=gen)

    widened.out_norm = model.out_norm.widen_2x()

    if new_cfg.tie_embeddings and widened.lm_head is not None:
        widened.logit_scale = model.logit_scale * math.sqrt(2.0)
    elif model.lm_head is not None and widened.lm_head is not None:
        widened.lm_head.weight.copy_(_cat_dup(model.lm_head.weight, scale=s, dim=1))
        widened.logit_scale = model.logit_scale

    if model.value_head is not None and widened.value_head is not None:
        widened.value_head.norm = model.value_head.norm.widen_2x()
        widened.value_head.proj.weight.copy_(_cat_dup(model.value_head.proj.weight, scale=s, dim=1))

    if model.se3_head is not None and widened.se3_head is not None:
        widened.se3_head.norm = model.se3_head.norm.widen_2x()
        widened.se3_head.trans_proj.weight.copy_(
            _cat_dup(model.se3_head.trans_proj.weight, scale=s, dim=1)
        )
        widened.se3_head.quat_delta_proj.weight.copy_(
            _cat_dup(model.se3_head.quat_delta_proj.weight, scale=s, dim=1)
        )

    if model.abstain_bias is not None and widened.abstain_bias is not None:
        widened.abstain_bias.copy_(model.abstain_bias)

    return widened


@torch.no_grad()
def expand_dense_to_moe(
    model: nn.Module,
    num_experts: int = 4,
    top_k: int = 2,
    noise_scale: float = 1e-3,
    seed: int = 42,
) -> nn.Module:
    """Zero-step-0-shock dense-to-Sparse-MoE split via paired routers + `+-Delta_p` symmetry breaking (`Ch15`).

    For even `(num_experts, top_k)`, pairs router rows `w_{2p} == w_{2p+1}` and perturbs paired
    expert write-downs by `+-Delta_p`: `topk` selects `top_k // 2` complete pairs with identical
    probabilities `w_{2p} == w_{2p+1}`, canceling `+-Delta_p` identically at step 0 (`y_moe == y_dense`)
    while delivering distinct paired gradients `(g_{2p}, g_{2p+1})` on step 1 even on a single token.
    """
    from conserver.model import Conserver

    if not isinstance(model, Conserver):
        raise TypeError("expand_dense_to_moe expects a Conserver instance.")
    if num_experts < 2 or top_k < 1 or top_k > num_experts:
        raise ValueError(f"Invalid (num_experts={num_experts}, top_k={top_k}).")

    m_param = next(model.parameters())
    device = m_param.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))

    new_cfg = copy.deepcopy(model.cfg)
    new_cfg.num_experts = int(num_experts)
    new_cfg.top_k = int(top_k)
    moe_model = Conserver(new_cfg).to(device=device, dtype=m_param.dtype)

    src_state = model.state_dict()
    dst_state = moe_model.state_dict()
    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            dst_state[k].copy_(v)

    use_paired = (num_experts % 2 == 0) and (top_k % 2 == 0)

    for blk_s, blk_m in zip(model.blocks, moe_model.blocks):
        if blk_s.ffn.num_experts != 1:
            continue
        wg = blk_s.ffn.w_gate.effective_weight().detach()
        wu = blk_s.ffn.w_up.effective_weight().detach()
        wd = blk_s.ffn.w_down.effective_weight().detach()

        blk_m.ffn.stiefel_experts = False
        blk_m.ffn.moe_gain.fill_(1.0)
        r_gain = max(float(noise_scale), 0.1) if noise_scale > 0.0 else 0.1
        blk_m.ffn.expert_bias.zero_()

        wg_rep = wg.unsqueeze(0).repeat(num_experts, 1, 1)
        wu_rep = wu.unsqueeze(0).repeat(num_experts, 1, 1)
        wd_rep = wd.unsqueeze(0).repeat(num_experts, 1, 1)

        if use_paired:
            n_pairs = num_experts // 2
            raw_r = torch.randn(
                (n_pairs, model.cfg.d_model),
                generator=gen,
                device=device,
                dtype=blk_m.ffn.router.weight.dtype,
            )
            r_orth = dyadic_polar_retract_2d(raw_r, steps=6)
            blk_m.ffn.router.stiefel = False
            blk_m.ffn.router.weight.copy_(r_orth.repeat_interleave(2, dim=0))
            blk_m.ffn.router.gain.fill_(r_gain)
            blk_m.ffn.router.invalidate_cache()

            if noise_scale > 0.0:
                delta_p = (
                    torch.randn(
                        (n_pairs, wd.shape[0], wd.shape[1]),
                        generator=gen,
                        device=device,
                        dtype=wd.dtype,
                    )
                    * float(noise_scale)
                )
                wd_rep[0::2] = wd.unsqueeze(0) + delta_p
                wd_rep[1::2] = wd.unsqueeze(0) - delta_p
        else:
            blk_m.ffn.router.gain.fill_(r_gain)
            blk_m.ffn.router.invalidate_cache()

        blk_m.ffn.moe_gate.copy_(wg_rep)
        blk_m.ffn.moe_up.copy_(wu_rep)
        blk_m.ffn.moe_down.copy_(wd_rep)

    return moe_model


def _is_real_unfolded_port(port: Optional[ConserverLinear]) -> bool:
    return port is None or (port.algebra == "real" and not port.hadamard_in)


def _mul_tensor_fp64_(w: torch.Tensor, mat64: torch.Tensor, left: bool = False) -> None:
    """In-place `FP64` orthogonal gauge transport (`w <- mat64 @ w` if `left` else `w <- w @ mat64`)."""
    w64 = to_fp64_solver(w)
    prod = torch.matmul(mat64, w64) if left else torch.matmul(w64, mat64)
    w.copy_(prod.to(w.dtype))


def _conjugate_linear_port_(
    port: Optional[ConserverLinear], mat64: torch.Tensor, left: bool = False
) -> None:
    if port is not None:
        _mul_tensor_fp64_(port.weight, mat64, left=left)
        port.invalidate_cache()


def _can_conjugate_block(blk: ConserverBlock) -> bool:
    if not (blk.attn_norm.isotropic and blk.ffn_norm.isotropic) or blk.ffn.hadamard_in:
        return False
    if blk.use_sheaf and blk.sheaf is not None:
        return False
    ports: list[Optional[ConserverLinear]] = [
        blk.attn.q_nope,
        blk.attn.q_rot,
        blk.attn.kv_down_nope,
        blk.attn.o_proj,
    ]
    if blk.ffn.num_experts == 1:
        ports.extend((blk.ffn.w_gate, blk.ffn.w_up, blk.ffn.w_down))
    else:
        ports.append(blk.ffn.router)
        if blk.ffn.shared_expert_weight > 0.0 and blk.ffn.shared_gate is not None:
            ports.extend((blk.ffn.shared_gate, blk.ffn.shared_up, blk.ffn.shared_down))
    return all(_is_real_unfolded_port(p) for p in ports)


def _conjugate_block_in_place_(blk: ConserverBlock, g64: torch.Tensor) -> None:
    gt64 = g64.transpose(0, 1)
    read_ports: list[Optional[ConserverLinear]] = [
        blk.attn.q_nope,
        blk.attn.q_rot,
        blk.attn.kv_down_nope,
    ]
    write_ports: list[Optional[ConserverLinear]] = [blk.attn.o_proj]
    if blk.ffn.num_experts == 1:
        read_ports.extend((blk.ffn.w_gate, blk.ffn.w_up))
        write_ports.append(blk.ffn.w_down)
    else:
        read_ports.append(blk.ffn.router)
        _mul_tensor_fp64_(blk.ffn.moe_gate, g64)
        _mul_tensor_fp64_(blk.ffn.moe_up, g64)
        _mul_tensor_fp64_(blk.ffn.moe_down, gt64, left=True)
        if blk.ffn.shared_expert_weight > 0.0 and blk.ffn.shared_gate is not None:
            read_ports.extend((blk.ffn.shared_gate, blk.ffn.shared_up))
            write_ports.append(blk.ffn.shared_down)
    for rp in read_ports:
        _conjugate_linear_port_(rp, g64, left=False)
    for wp in write_ports:
        _conjugate_linear_port_(wp, gt64, left=True)


@torch.no_grad()
def prune_gauge_folded_layers(
    model: nn.Module,
    calib_sec: Section,
    num_keep_layers: int,
    is_causal: bool = True,
) -> nn.Module:
    """Angular-displacement block pruning folding linearized `(I + J_l)` orthogonal bridges (`Ch05A`, `Ch15`)."""
    from conserver.distributed_and_robustness import fit_stiefel_port_bridge
    from conserver.model import Conserver

    if not isinstance(model, Conserver):
        raise TypeError("prune_gauge_folded_layers expects a Conserver instance.")
    n_orig = len(model.blocks)
    n_keep = max(1, min(int(num_keep_layers), n_orig))
    if n_keep == n_orig:
        out_id = copy.deepcopy(model)
        out_id.folded_layer_bridges = {}  # type: ignore[attr-defined]
        return out_id

    was_training = model.training
    model.eval()
    out = model(calib_sec, is_causal=is_causal, return_trajectory=True)
    if was_training:
        model.train()

    traj = out["trajectory"]
    importances: list[tuple[float, int]] = []
    for l_idx in range(n_orig):
        h_in = F.normalize(promote_at_least_fp32(traj[l_idx]), dim=-1)
        h_out = F.normalize(promote_at_least_fp32(traj[l_idx + 1]), dim=-1)
        cos_sim = (h_in * h_out).sum(dim=-1)
        disp = float(((1.0 - cos_sim) * calib_sec.measure_weights()).sum(dim=-1).mean().cpu())
        importances.append((disp, l_idx))

    top_indices = sorted(idx for _, idx in sorted(importances, reverse=True)[:n_keep])

    new_cfg = copy.deepcopy(model.cfg)
    new_cfg.n_layers = n_keep
    pruned = copy.deepcopy(model)
    pruned.cfg = new_cfg
    pruned.blocks = nn.ModuleList([copy.deepcopy(model.blocks[i]) for i in top_indices])

    # Fit orthogonal Procrustes bridges across every contiguous gap of pruned blocks (folding prod (I + J_l))
    bridges: Dict[str, torch.Tensor] = {}
    boundaries = [-1] + top_indices + [n_orig]
    can_push_tail = (
        (not pruned.cfg.tie_embeddings)
        and (pruned.lm_head is not None)
        and pruned.out_norm.isotropic
        and (pruned.pair_layer is None)
        and (int(pruned.cfg.loop_steps) == 1)
        and all(_can_conjugate_block(b) for b in pruned.blocks)
    )
    d_mod = int(pruned.cfg.d_model)
    dev_m = next(pruned.parameters()).device
    g_cum = fp64_solver_eye(d_mod, device=dev_m)
    has_cum_bridge = False

    for k_pos in range(len(boundaries) - 1):
        prev_orig = boundaries[k_pos]
        next_orig = boundaries[k_pos + 1]
        gap_start = prev_orig + 1
        gap_end = next_orig
        if gap_end > gap_start:
            h_s = traj[gap_start][calib_sec.valid_mask]
            h_e = traj[gap_end][calib_sec.valid_mask]
            t_bridge = fit_stiefel_port_bridge(h_s, h_e)  # maps h_s -> h_e (h_e ~= h_s @ T^T)
            bridges[f"gap_{gap_start}_to_{gap_end}"] = t_bridge
            if can_push_tail:
                g_cum = to_fp64_solver(t_bridge) @ g_cum
                has_cum_bridge = True
        if can_push_tail and has_cum_bridge and next_orig < n_orig:
            _conjugate_block_in_place_(pruned.blocks[k_pos], g_cum)

    if can_push_tail and has_cum_bridge and pruned.lm_head is not None:
        _mul_tensor_fp64_(pruned.lm_head.weight, g_cum)
        if pruned.value_head is not None and pruned.value_head.norm.isotropic:
            _mul_tensor_fp64_(pruned.value_head.proj.weight, g_cum)
        if pruned.se3_head is not None and pruned.se3_head.norm.isotropic:
            _mul_tensor_fp64_(pruned.se3_head.trans_proj.weight, g_cum)
            _mul_tensor_fp64_(pruned.se3_head.quat_delta_proj.weight, g_cum)

    pruned.folded_layer_bridges = bridges  # type: ignore[attr-defined]

    gain_rescale = math.sqrt(float(n_orig) / float(n_keep))
    for blk in pruned.blocks:
        blk.attn.o_proj.gain.mul_(gain_rescale)
        blk.attn.o_proj.invalidate_cache()
        if blk.ffn.num_experts == 1:
            blk.ffn.w_down.gain.mul_(gain_rescale)
            blk.ffn.w_down.invalidate_cache()
        else:
            blk.ffn.moe_gain.mul_(gain_rescale)
    return pruned


def iso_active_flop_config(
    dense_cfg,
    num_experts: int = 8,
    top_k: int = 2,
    loop_steps: int = 1,
):
    """Constructs an iso-active-FLOP Sparse-MoE / looped `ConserverConfig` from a dense reference (`Ch17`)."""
    cfg = copy.deepcopy(dense_cfg)
    r_dense = max(1, int(dense_cfg.loop_steps))
    k_dense = max(1, int(dense_cfg.top_k)) if int(dense_cfg.num_experts) > 1 else 1
    active_ff_budget = int(dense_cfg.d_ff) * k_dense * r_dense

    n_exp = max(1, int(num_experts))
    k_new = min(n_exp, max(1, int(top_k))) if n_exp > 1 else 1
    r_new = max(1, int(loop_steps))
    raw_ff = max(4, active_ff_budget // max(1, k_new * r_new))
    # Round to multiple of 4 so all division algebras (real, complex, quaternion) remain valid
    aligned_ff = max(4, ((raw_ff + 2) // 4) * 4)

    cfg.num_experts = n_exp
    cfg.top_k = k_new
    cfg.loop_steps = r_new
    cfg.d_ff = aligned_ff
    return cfg


def _fold_hadamard_linear_port_(p: Optional[ConserverLinear]) -> int:
    if p is None or p.hadamard_in or p.algebra != "real" or p.hadamard_block_size < 2:
        return 0
    w_folded = fast_block_walsh_hadamard(
        p.effective_weight().detach(), block_size=p.hadamard_block_size
    )
    p.stiefel = False
    p.gain.fill_(1.0)
    p.weight.copy_(w_folded.to(p.weight.dtype))
    p.hadamard_in = True
    p.invalidate_cache()
    return 1


@torch.no_grad()
def retrofit_pretrained_checkpoint_(
    model: nn.Module,
    init_b_sink: float = -6.0,
    init_pi_mu: float = 0.0,
    fold_hadamard: bool = True,
) -> Dict[str, float]:
    """Retrofits a standard pretrained checkpoint into `Conserver` at zero step-0 shock (`Ch17`).

    1. Sets `pi_mu = init_pi_mu` (`0.0` = unprojected additive residual at step 0, annealed upward).
    2. Initializes per-head vacuum sink biases `b_sink = init_b_sink` (`-6.0`, `exp(-6) ~ 2.5e-3`
       negligible forward perturbation with non-zero initial sink gradient).
    3. Optionally folds involutory block Walsh-Hadamard `H_b` into real FFN ports (`W <- W H_b`,
       `hadamard_in = True`) so `W_new @ H_b(x) == W @ x` identically at step 0.
    """
    if hasattr(model, "cfg"):
        model.cfg.pi_mu = float(init_pi_mu)
        if fold_hadamard:
            model.cfg.hadamard_ffn = True

    folded_ports = 0
    for mod in model.modules():
        if isinstance(mod, ConserverBlock):
            mod.pi_mu = float(init_pi_mu)
            mod.attn.b_sink.fill_(float(init_b_sink))
            if fold_hadamard:
                was_hadamard = bool(mod.ffn.hadamard_in)
                mod.ffn.hadamard_in = True
                if mod.ffn.num_experts == 1:
                    folded_ports += sum(
                        _fold_hadamard_linear_port_(p)
                        for p in (mod.ffn.w_gate, mod.ffn.w_up, mod.ffn.w_down)
                    )
                else:
                    if not was_hadamard:
                        b_in = mod.ffn.hadamard_block_in
                        b_ff = mod.ffn.hadamard_block_ff
                        wg, wu, wd = mod.ffn._effective_moe_weights()
                        mod.ffn.stiefel_experts = False
                        mod.ffn.moe_gain.fill_(1.0)
                        if b_in >= 2:
                            mod.ffn.moe_gate.copy_(fast_block_walsh_hadamard(wg, block_size=b_in))
                            mod.ffn.moe_up.copy_(fast_block_walsh_hadamard(wu, block_size=b_in))
                            folded_ports += 2
                        if b_ff >= 2:
                            mod.ffn.moe_down.copy_(fast_block_walsh_hadamard(wd, block_size=b_ff))
                            folded_ports += 1
                    if mod.ffn.shared_expert_weight > 0.0 and mod.ffn.shared_gate is not None:
                        folded_ports += sum(
                            _fold_hadamard_linear_port_(p)
                            for p in (mod.ffn.shared_gate, mod.ffn.shared_up, mod.ffn.shared_down)
                        )

    return {
        "pi_mu": float(init_pi_mu),
        "b_sink": float(init_b_sink),
        "folded_hadamard_ports": float(folded_ports),
    }


@torch.no_grad()
def capture_linear_input_svd_spectra(
    model: nn.Module,
    hook_modules: Mapping[str, Tuple[nn.Module, bool]],
    run_forward_fn: Callable[[Callable[[Optional[torch.Tensor]], None]], None],
    max_tokens: int = 8192,
    svd_devices: Optional[Sequence[torch.device]] = None,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """Captures input/output activations across arbitrary PyTorch modules and returns `FP64` `(S, Vh)` spectra (`Ch15`).

    `hook_modules` maps `port_key -> (module, capture_output)` (`False` captures `inputs[0]`, `True` captures `output`).
    `run_forward_fn(set_token_mask)` runs anchor forward batches and optionally updates the `(B, T)` boolean token mask.
    """
    import concurrent.futures as _cf

    captured_cpu: Dict[str, List[torch.Tensor]] = {k: [] for k in hook_modules}
    mask_box: List[Optional[torch.Tensor]] = [None]
    handles = []

    def _set_mask(vm: Optional[torch.Tensor]) -> None:
        mask_box[0] = vm.to(torch.bool) if vm is not None else None

    def _make_hook(port_key: str, use_output: bool):
        def _hk(_mod: nn.Module, inputs: Tuple[torch.Tensor, ...], out: object) -> None:
            raw_t = out if use_output else inputs[0]
            if not isinstance(raw_t, torch.Tensor):
                return
            x = raw_t.detach()
            vm = mask_box[0]
            vx = (
                x[vm.to(x.device)]
                if (vm is not None and x.shape[: vm.ndim] == vm.shape)
                else x.reshape(-1, x.shape[-1])
            )
            captured_cpu[port_key].append(vx.to(torch.float32).cpu())

        return _hk

    for key, (mod, use_out) in hook_modules.items():
        handles.append(mod.register_forward_hook(_make_hook(key, bool(use_out))))

    was_training = model.training
    model.eval()
    try:
        run_forward_fn(_set_mask)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    devs = list(svd_devices) if (svd_devices is not None and len(svd_devices) > 0) else [next(model.parameters()).device]

    def _svd_one(idx: int, key: str, chunks: List[torch.Tensor]) -> Tuple[str, Tuple[torch.Tensor, torch.Tensor]]:
        if len(chunks) == 0:
            z = fp64_solver_zeros(0, device="cpu")
            return key, (z, fp64_solver_zeros(0, 0, device="cpu"))
        acts = torch.cat(chunks, dim=0)
        if acts.shape[0] > int(max_tokens):
            sel = torch.linspace(0, acts.shape[0] - 1, steps=int(max_tokens)).to(torch.int64)
            acts = acts[sel]
        tgt_dev = devs[idx % len(devs)]
        _, s_vals, vh_mat = torch.linalg.svd(to_fp64_solver(acts.to(tgt_dev)), full_matrices=False)
        return key, (s_vals.cpu(), vh_mat.cpu())

    items = list(captured_cpu.items())
    spectra: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    if len(devs) > 1 and len(items) > 1:
        with _cf.ThreadPoolExecutor(max_workers=len(devs)) as pool:
            futs = [pool.submit(_svd_one, i, k, ch) for i, (k, ch) in enumerate(items)]
            for fut in futs:
                k_out, val_out = fut.result()
                spectra[k_out] = val_out
    else:
        for i, (k, ch) in enumerate(items):
            k_out, val_out = _svd_one(i, k, ch)
            spectra[k_out] = val_out
    return spectra


@torch.no_grad()
def slice_qr_fp64_nullspace_bases(
    spectra: Mapping[str, Tuple[torch.Tensor, torch.Tensor]],
    energy_threshold: float = 1e-4,
    max_rank_ratio: float = 0.92,
    device: Optional[torch.device | str] = None,
) -> Dict[str, torch.Tensor]:
    """Slices QR-reorthonormalized `FP64` retain activation bases `(d_in, r)` for 2-pass `proj_null_2pass` (`Ch15`)."""
    amp_tol = max(math.sqrt(max(0.0, float(energy_threshold))), 1e-14)
    ratio_cap = min(1.0, max(0.0, float(max_rank_ratio)))
    bases: Dict[str, torch.Tensor] = {}
    for key, (s_cpu, vh_cpu) in spectra.items():
        s64 = to_fp64_solver(s_cpu)
        vh64 = to_fp64_solver(vh_cpu)
        d_in = vh64.shape[-1] if vh64.ndim == 2 else 0
        if s64.numel() == 0 or d_in == 0:
            bases[key] = fp64_solver_zeros(d_in, 0, device=device)
            continue
        k_keep = int((s64 > (s64[0].clamp_min(1e-30) * amp_tol)).to(torch.int64).sum().item())
        k_cap = max(1, int(round(ratio_cap * float(d_in)))) if ratio_cap < 1.0 else d_in
        k_eff = min(k_keep, k_cap, vh64.shape[0])
        if k_eff <= 0:
            bases[key] = fp64_solver_zeros(d_in, 0, device=device)
            continue
        v_raw = vh64[:k_eff].transpose(0, 1).contiguous()
        if device is not None:
            v_raw = v_raw.to(device=device)
        q_orth, _ = torch.linalg.qr(v_raw, mode="reduced")
        bases[key] = q_orth.contiguous()
    return bases


@torch.no_grad()
def step_relative_l2sp_ttt_(
    entries: Sequence[Tuple[nn.Parameter, torch.Tensor, float, float]],
    mom_bufs: Sequence[torch.Tensor],
    *,
    lr_mult: float = 1.0,
    l2_sp_pull: float = 0.0,
    momentum: float = 0.85,
) -> None:
    """Applies one scale-covariant Frobenius-relative momentum + `L2-SP` trust-region TTT step (`Ch14A`, `Ch15`, `Ch16.4`).

    Each entry `(param, param_init, init_frob_norm, rel_lr)` updates along unit-normalized momentum
    scaled by `rel_lr * lr_mult * ||W_0||_F` and pulls smoothly toward `W_0` by `l2_sp_pull`.
    """
    pull = min(0.5, max(0.0, float(l2_sp_pull)))
    mom = min(0.999, max(0.0, float(momentum)))
    one_minus_mom = 1.0 - mom
    mult = float(lr_mult)
    for (p, p0, p_norm, rel_lr), m_buf in zip(entries, mom_bufs):
        if p.grad is not None:
            g32 = promote_at_least_fp32(p.grad.detach())
            g_unit = g32 / scalar_norm_sq(g32).sqrt().clamp_min(1e-8)
            m_buf.mul_(mom).add_(g_unit, alpha=one_minus_mom)
            m_unit = m_buf / scalar_norm_sq(m_buf).sqrt().clamp_min(1e-8)
            p.add_(m_unit.to(p.dtype), alpha=-float(rel_lr * mult * p_norm))
            p.grad = None
        if pull > 0.0:
            p.lerp_(p0, pull)
