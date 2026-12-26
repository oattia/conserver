"""Gated FFN, variable-`k` Boltzmann Sparse MoE, sheaf/triangle layers, and `ConserverBlock`.

Monograph & Lean 4 Alignment:
- `Conserver/Part2Highway/Ch05A_UnsharedDepthGaugeAndLegendre.lean`
  (`ConserverBlock`, `reversible_legendre_step`, `SymmetricPotentialMLP`)
- `Conserver/Part2Highway/Ch05C_TangentSplitPrecisionAndWideBuses.lean`
  (`apply_tangent_pisplit`, `birkhoff_sinkhorn_project`)
- `Conserver/Part2Highway/Ch06A_LoopedTransformersAndEquilibrium.lean` (DDP router bias consensus)
- `Conserver/Part2Highway/Ch06B_SparseMoEAndRenormalization.lean` (`ConserverFFN`)
- `Conserver/Part4SheavesAndWorldModels/Ch11B_CellularSheavesAndRelationalModalities.lean`
  (`GraphSheafLayer`, `PairTriangleLayer`)
- `Conserver/Part5Continuum/Ch13B_MemoryQuadtreeAndComputeTransistor.lean`
  (`variational_moe_marginal_utility_selects_boltzmann_threshold_experts`)
"""

from __future__ import annotations

import math
import weakref
from typing import Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import Section
from conserver.fast_hardware_kernels import fused_compact_pisplit, grouped_moe_dispatch
from conserver.geometric_positions import Spin4Connection
from conserver.latent_attention import ConserverAttention, SurpriseStreamCache
from conserver.linear_and_gates import (
    ConserverLinear,
    RMSNorm,
    apply_hadamard_with_tiles,
    bounded_parity_glu,
    decompose_par_orth_2pass,
    endogenous_compute_gate,
    fast_block_walsh_hadamard,
    make_hadamard_tiles,
)
from conserver.orthogonal_retraction import (
    MaintainedRealStiefelFn,
    dyadic_polar_retract_3d,
    is_fp64_dtype,
    promote_at_least_fp32,
    scalar_accum_dtype,
    sublayer_param_dtype,
)
from conserver.kernels.triton_hadamard import TritonBMPGLUHadamardFn, can_run_triton_hadamard
from conserver.kernels.triton_ops import HAS_TRITON, SUPPORTS_TENSOR_TAU, TritonSplitBMPGLUFn


def _max_pow2_divisor(n: int, cap: int = 256) -> int:
    if n <= 0:
        return 1
    return min(cap, n & -n)


def _resolve_sublayer_dtype(x: torch.Tensor, param_dt: torch.dtype) -> torch.dtype:
    if is_fp64_dtype(x.dtype):
        return sublayer_param_dtype(x.dtype, param_dt)
    if torch.is_autocast_enabled():
        return torch.get_autocast_dtype(x.device.type)
    if param_dt in (torch.float16, torch.bfloat16) or is_fp64_dtype(param_dt):
        return sublayer_param_dtype(x.dtype, param_dt)
    return x.dtype


def apply_tangent_pisplit(
    h: torch.Tensor,
    u: torch.Tensor,
    mu: float = 0.5,
    tau: float = 2.0,
    eps: float = 1e-12,
    use_fast_kernel: bool = False,
) -> torch.Tensor:
    """Stateless 2-pass Kahan-Parlett Cauchy-braked orthogonal tangent split (`Ch05C`, `FloatNumerics.lean`)."""
    if mu <= 0.0:
        return h + u.to(h.dtype)
    if use_fast_kernel:
        return fused_compact_pisplit(h, u, mu=mu, tau=tau, eps=eps)

    u_par, u_perp, _, h_sq = decompose_par_orth_2pass(h, u, eps=eps)
    hf = promote_at_least_fp32(h)
    uf = u.to(hf.dtype)
    active = h_sq > (0.0 if is_fp64_dtype(hf.dtype) else eps)
    safe_h_sq = torch.where(active, h_sq, torch.ones_like(h_sq))
    u_sq = uf.pow(2).sum(dim=-1, keepdim=True)
    mu_eff = mu / (1.0 + (u_sq / safe_h_sq) / (tau * tau))
    combined = hf + (1.0 - mu_eff) * u_par + u_perp
    return torch.where(active, combined, hf + uf).to(h.dtype)


def birkhoff_sinkhorn_project(
    log_alpha: torch.Tensor,
    iters: int = 8,
) -> torch.Tensor:
    """Projects `(..., S, S)` stream-mixing logits onto the Birkhoff polytope of doubly-stochastic matrices (`Ch05C`)."""
    z = log_alpha.to(scalar_accum_dtype(log_alpha.dtype))
    for _ in range(iters):
        z = z - torch.logsumexp(z, dim=-1, keepdim=True)
        z = z - torch.logsumexp(z, dim=-2, keepdim=True)
    return torch.exp(z).to(log_alpha.dtype)


class _ReversibleLegendreStepFn(torch.autograd.Function):
    """Activation-checkpointed reversible second-order highway step recomputing `force_fn` in backward (`Ch05A`)."""

    @staticmethod
    def forward(ctx, h_prev: torch.Tensor, h_curr: torch.Tensor, force_fn, gamma: float, *params):
        ctx.force_fn = force_fn
        ctx.gamma = float(gamma)
        g = ctx.gamma
        one_m_g = 1.0 - g
        with torch.no_grad():
            f_val = force_fn(h_curr.detach())
            h_next = one_m_g * f_val - one_m_g * h_prev.detach() + g * h_curr.detach()
            h_curr_out = h_curr.detach().clone()

        ctx.save_for_backward(h_curr_out, *params)
        return h_curr_out, h_next

    @staticmethod
    def backward(ctx, grad_curr_out: torch.Tensor, grad_next_out: torch.Tensor):
        saved = ctx.saved_tensors
        h_curr_saved = saved[0]
        params = saved[1:]

        g = ctx.gamma
        one_m_g = 1.0 - g

        with torch.enable_grad():
            hc_req = h_curr_saved.detach().requires_grad_(True)
            f_val = ctx.force_fn(hc_req)
            inputs_for_grad = (hc_req, *params)
            if f_val.requires_grad:
                grads = torch.autograd.grad(
                    outputs=f_val,
                    inputs=inputs_for_grad,
                    grad_outputs=one_m_g * grad_next_out,
                    allow_unused=True,
                )
            else:
                grads = (None,) * len(inputs_for_grad)

        grad_f_hc = grads[0] if grads[0] is not None else torch.zeros_like(h_curr_saved)
        grad_h_prev = -one_m_g * grad_next_out
        grad_h_curr = grad_curr_out + g * grad_next_out + grad_f_hc
        return (grad_h_prev, grad_h_curr, None, None, *grads[1:])


def reversible_legendre_step(
    h_prev: torch.Tensor,
    h_curr: torch.Tensor,
    force_fn,
    gamma_damp: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Activation-checkpointed symplectic reversible second-order highway step (`Ch05A`, `Ch19`).

    Forward: `h_next = (1 - gamma) * force_fn(h_curr) - (1 - gamma) * h_prev + gamma * h_curr`
    (algebraically invertible for `h_prev = force_fn(h_curr) + (gamma * h_curr - h_next) / (1 - gamma)`
    when `gamma < 1`). Evaluates `force_fn(h_curr)` under `no_grad` in forward so internal branch
    activations are not retained across depth and are recomputed on-the-fly during backward.
    """
    params = (
        tuple(p for p in force_fn.parameters() if p.requires_grad)
        if isinstance(force_fn, nn.Module)
        else ()
    )
    return _ReversibleLegendreStepFn.apply(h_prev, h_curr, force_fn, float(gamma_damp), *params)


class SymmetricPotentialMLP(nn.Module):
    """Curl-free conservative restoring-force block `-W^T phi(W x)` using `d * m` parameters (`Ch05A`, `Ch08`)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        tau: float = 4.0,
        post_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.tau = float(tau)
        self.w_up = ConserverLinear(self.d_model, self.d_ff, stiefel=True)
        self.scale = nn.Parameter(torch.full((1,), float(post_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from conserver.linear_and_gates import algebraic_spherical_gate

        w = self.w_up.effective_weight().to(x.dtype)
        z = F.linear(x, w)
        act = algebraic_spherical_gate(z, tau=self.tau)
        return -F.linear(act, w.transpose(0, 1)) * self.scale.to(x.dtype)


def _make_ffn_ports(
    d_model: int, d_ff: int, algebra: str, hadamard_in: bool, hb_in: int, hb_ff: int, post_scale: float
) -> Tuple[ConserverLinear, ConserverLinear, ConserverLinear]:
    return (
        ConserverLinear(d_model, d_ff, algebra=algebra, hadamard_in=hadamard_in, hadamard_block_size=hb_in),
        ConserverLinear(d_model, d_ff, algebra=algebra, hadamard_in=hadamard_in, hadamard_block_size=hb_in),
        ConserverLinear(
            d_ff, d_model, algebra=algebra, hadamard_in=hadamard_in, hadamard_block_size=hb_ff, init_scale=post_scale
        ),
    )


def _widen_ffn_ports(
    gate: ConserverLinear,
    up: ConserverLinear,
    down: ConserverLinear,
    noise_scale: float,
    generator: Optional[torch.Generator],
) -> Tuple[ConserverLinear, ConserverLinear, ConserverLinear]:
    s_in = math.sqrt(2.0)
    wg = gate.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
    wu = up.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
    wd = down.widen_2x(True, True, noise_scale=noise_scale, generator=generator)
    wg.gain.mul_(s_in)
    wu.gain.mul_(s_in)
    wd.gain.mul_(1.0 / s_in)
    return wg, wu, wd


def _widen_moe_expert_3d(
    w: torch.Tensor,
    scale: float,
    hb_old: int,
    hb_new: int,
    noise_scale: float,
    generator: Optional[torch.Generator],
) -> torch.Tensor:
    if hb_old >= 2:
        w = fast_block_walsh_hadamard(w, block_size=hb_old)
    ws = w * scale
    row = torch.cat((ws, ws), dim=2)
    w_new = torch.cat((row, row), dim=1)
    if noise_scale > 0.0:
        d_top = torch.randn(w.shape, generator=generator, device=w.device, dtype=w.dtype) * noise_scale
        d_bot = torch.randn(w.shape, generator=generator, device=w.device, dtype=w.dtype) * noise_scale
        w_new = w_new + torch.cat(
            (torch.cat((d_top, -d_top), dim=2), torch.cat((d_bot, -d_bot), dim=2)), dim=1
        )
    return fast_block_walsh_hadamard(w_new, block_size=hb_new) if hb_new >= 2 else w_new


class ConserverFFN(nn.Module):
    """Mixed-parity gated FFN and Boltzmann-threshold variable-`k` Sparse MoE (`Ch06B`, `Ch08`, `Ch13B`)."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        gate_mode: str = "algebraic_mixed",
        tau_g: float = 4.0,
        tau_u: float = 4.0,
        num_experts: int = 1,
        top_k: int = 2,
        shared_expert_weight: float = 0.0,
        router_bias_lr: float = 1e-3,
        stiefel_experts: bool = False,
        polar_steps: int = 5,
        post_scale: float = 1.0,
        algebra: str = "real",
        hadamard_in: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.gate_mode = str(gate_mode)
        self.tau_g = float(tau_g)
        self._tau_u_val: float = float(tau_u)
        self.register_buffer("_tau_u_buf", torch.tensor(float(tau_u), dtype=torch.float32))
        self.num_experts = int(num_experts)
        self.top_k = min(int(top_k), self.num_experts)
        self.shared_expert_weight = float(shared_expert_weight)
        self.router_bias_lr = float(router_bias_lr)
        self.stiefel_experts = bool(stiefel_experts)
        self.polar_steps = int(polar_steps)
        self.hadamard_in = bool(hadamard_in)
        self.hadamard_block_in = _max_pow2_divisor(self.d_model)
        self.hadamard_block_ff = _max_pow2_divisor(self.d_ff)
        self._last_active_experts_per_token: float = 1.0 if self.num_experts == 1 else float(self.top_k)
        self._last_active_experts_t: Optional[torch.Tensor] = None
        self._maintained_on_stiefel: bool = False
        self._coalesce_ddp_counts: bool = False
        self._suppress_moe_bias_update: bool = False
        self._moe_sync_opt_ref: Optional[weakref.ReferenceType] = None
        self._had_in_cache: Optional[
            Tuple[int, torch.device, torch.dtype, Tuple[torch.Tensor, ...]]
        ] = None
        self._had_ff_cache: Optional[
            Tuple[int, torch.device, torch.dtype, Tuple[torch.Tensor, ...]]
        ] = None
        self._eval_wcat_cache: Optional[
            Tuple[Tuple[int, ...], Tuple[int, ...], torch.dtype, torch.device, torch.Tensor]
        ] = None

        if self.num_experts == 1:
            self.w_gate, self.w_up, self.w_down = _make_ffn_ports(
                self.d_model, self.d_ff, algebra, self.hadamard_in, self.hadamard_block_in, self.hadamard_block_ff, post_scale
            )
            self._stiefel_verified_version: Tuple[int, ...] = ()
        else:
            self.router = ConserverLinear(self.d_model, self.num_experts, stiefel=False)
            self.register_buffer("expert_bias", torch.zeros(self.num_experts, dtype=torch.float32))
            self.register_buffer(
                "expert_load_ema",
                torch.full((self.num_experts,), 1.0 / float(self.num_experts), dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "pending_moe_counts",
                torch.zeros(self.num_experts, dtype=torch.float32),
                persistent=False,
            )
            self.moe_gate = nn.Parameter(torch.empty(self.num_experts, self.d_ff, self.d_model))
            self.moe_up = nn.Parameter(torch.empty(self.num_experts, self.d_ff, self.d_model))
            self.moe_down = nn.Parameter(torch.empty(self.num_experts, self.d_model, self.d_ff))
            self.moe_gain = nn.Parameter(torch.full((self.num_experts, 1, 1), float(post_scale)))
            for e in range(self.num_experts):
                nn.init.orthogonal_(self.moe_gate[e])
                nn.init.orthogonal_(self.moe_up[e])
                nn.init.orthogonal_(self.moe_down[e])
            self.moe_gate._stiefel_moe_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
            if hasattr(self.router, "weight"):
                self.router.weight._moe_ffn_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
                self.router.weight._conserver_adam_only = True  # type: ignore[attr-defined]
            self._stiefel_verified_version = self._moe_weight_versions()

            if self.shared_expert_weight > 0.0:
                self.shared_gate, self.shared_up, self.shared_down = _make_ffn_ports(
                    self.d_model, self.d_ff, algebra, self.hadamard_in, self.hadamard_block_in, self.hadamard_block_ff, post_scale
                )
            else:
                self.register_module("shared_gate", None)

    @property
    def tau_u(self) -> float:
        return self._tau_u_val

    @tau_u.setter
    def tau_u(self, val: float) -> None:
        v = float(val)
        self._tau_u_val = v
        self._tau_u_buf.fill_(v)

    def _moe_weight_versions(self) -> Tuple[int, ...]:
        if self.num_experts <= 1:
            return ()
        return (self.moe_gate._version, self.moe_up._version, self.moe_down._version)

    def mark_stiefel_verified(self) -> None:
        self._stiefel_verified_version = self._moe_weight_versions()

    def _apply(self, fn):
        was_verified = (
            self.num_experts > 1 and self._moe_weight_versions() == self._stiefel_verified_version
        )
        out = super()._apply(fn)
        if self.num_experts > 1:
            if hasattr(self, "moe_gate"):
                self.moe_gate._stiefel_moe_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
            if hasattr(self, "router") and hasattr(self.router, "weight"):
                self.router.weight._moe_ffn_owner_ref = weakref.ref(self)  # type: ignore[attr-defined]
                self.router.weight._conserver_adam_only = True  # type: ignore[attr-defined]
            if was_verified:
                self._stiefel_verified_version = self._moe_weight_versions()
        return out

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs) -> None:
        self._maintained_on_stiefel = False
        self._stiefel_verified_version = (-1,)
        self._eval_wcat_cache = None
        tau_key = prefix + "_tau_u_buf"
        if tau_key not in state_dict:
            state_dict[tau_key] = self._tau_u_buf.detach().clone()
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self._tau_u_val = float(self._tau_u_buf.detach().cpu())

    def train(self, mode: bool = True) -> "ConserverFFN":
        self._eval_wcat_cache = None
        return super().train(mode)

    def _fetch_moe_hadamard(
        self, eff_block: int, device: torch.device, dtype: torch.dtype, is_ff: bool
    ) -> Tuple[torch.Tensor, ...]:
        c = self._had_ff_cache if is_ff else self._had_in_cache
        if c is None or c[0] != eff_block or c[1] != device or c[2] != dtype:
            tiles = make_hadamard_tiles(eff_block, device, dtype)
            entry = (eff_block, device, dtype, tiles)
            if is_ff:
                self._had_ff_cache = entry
            else:
                self._had_in_cache = entry
            return tiles
        return c[3]

    def _apply_moe_hadamard(self, x: torch.Tensor, eff_block: int, is_ff: bool) -> torch.Tensor:
        if eff_block <= 1 or x.shape[-1] <= 1:
            return x
        tiles = self._fetch_moe_hadamard(eff_block, x.device, x.dtype, is_ff=is_ff)
        return apply_hadamard_with_tiles(x, eff_block, tiles)

    @torch.no_grad()
    def apply_synced_moe_counts_(self, counts: torch.Tensor) -> None:
        tot_routed = counts.sum()
        has_routed = (tot_routed > 0.0).to(torch.float32)
        load_frac = counts / tot_routed.clamp_min(1.0)
        self.expert_load_ema.mul_(0.5).add_(load_frac, alpha=0.5)
        load_err = 1.0 - float(self.num_experts) * self.expert_load_ema
        self.expert_bias.add_(has_routed * self.router_bias_lr * load_err)
        self.expert_bias.sub_(self.expert_bias.mean())

    def _gate_fn(self, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        h = bounded_parity_glu(g, u, mode=self.gate_mode, tau_g=self.tau_g, tau_u=self.tau_u)
        if self.num_experts > 1 and self.hadamard_in and self.hadamard_block_ff >= 2:
            return self._apply_moe_hadamard(h, self.hadamard_block_ff, is_ff=True)
        return h

    def _compute_dtype(self, x: torch.Tensor) -> torch.dtype:
        param_dt = self.w_gate.gain.dtype if self.num_experts == 1 else self.moe_gate.dtype
        return _resolve_sublayer_dtype(x, param_dt)

    def _get_moe_ff_hadamard_entry(
        self, device: torch.device, dtype: torch.dtype
    ) -> Optional[Tuple[int, Tuple[torch.Tensor, ...]]]:
        if not (self.hadamard_in and self.hadamard_block_ff >= 2 and self.d_ff > 1):
            return None
        eff_block = self.hadamard_block_ff
        return eff_block, self._fetch_moe_hadamard(eff_block, device, dtype, is_ff=True)

    def _retract_moe_3d(self, w: torch.Tensor, verified: bool) -> torch.Tensor:
        if not self.stiefel_experts:
            return w
        if verified:
            return MaintainedRealStiefelFn.apply(w, w.dtype)
        return dyadic_polar_retract_3d(w, steps=self.polar_steps, allow_svd_fallback=False)

    def _effective_moe_weights(
        self, apply_gain: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        verified = (
            self._maintained_on_stiefel
            and self._moe_weight_versions() == self._stiefel_verified_version
        )
        wg = self._retract_moe_3d(self.moe_gate, verified)
        wu = self._retract_moe_3d(self.moe_up, verified)
        wd_raw = self._retract_moe_3d(self.moe_down, verified)
        return wg, wu, ((wd_raw * self.moe_gain) if apply_gain else wd_raw)

    @property
    def last_active_experts_per_token(self) -> float:
        if self._last_active_experts_t is not None:
            return float(self._last_active_experts_t.detach().cpu())
        return self._last_active_experts_per_token

    def active_experts_tensor_or_float(self) -> torch.Tensor | float:
        if self._last_active_experts_t is not None:
            return self._last_active_experts_t
        return self._last_active_experts_per_token

    def forward(
        self,
        x: torch.Tensor,
        compute_lambda: float = 0.0,
        unfamiliarity: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        in_dtype = x.dtype
        comp_dt = self._compute_dtype(x)
        x_c = x.to(comp_dt)

        if self.num_experts == 1:
            if (
                self.w_gate.algebra == "real"
                and self.w_up.algebra == "real"
                and self.w_gate.hadamard_in == self.w_up.hadamard_in
                and self.w_gate.hadamard_block_size == self.w_up.hadamard_block_size
                and len(self.w_gate._forward_hooks) == 0
                and len(self.w_up._forward_hooks) == 0
                and len(self.w_gate._forward_pre_hooks) == 0
                and len(self.w_up._forward_pre_hooks) == 0
            ):
                x_in = self.w_gate.apply_cached_hadamard(x_c) if self.w_gate.hadamard_in else x_c
                can_cache_cat = (not self.training) and (not torch.is_grad_enabled())
                wc_entry = self._eval_wcat_cache if can_cache_cat else None
                vg = self.w_gate._param_versions() if can_cache_cat else ()
                vu = self.w_up._param_versions() if can_cache_cat else ()
                if (
                    can_cache_cat
                    and wc_entry is not None
                    and wc_entry[0] == vg
                    and wc_entry[1] == vu
                    and wc_entry[2] == comp_dt
                    and wc_entry[3] == x_in.device
                ):
                    w_cat = wc_entry[4]
                else:
                    (wg_eff,) = self.w_gate._compute_effective_tensors(comp_dt)
                    (wu_eff,) = self.w_up._compute_effective_tensors(comp_dt)
                    w_cat = torch.cat((wg_eff.to(comp_dt), wu_eff.to(comp_dt)), dim=0)
                    if can_cache_cat:
                        self._eval_wcat_cache = (vg, vu, comp_dt, x_in.device, w_cat.detach())
                gu_proj = F.linear(x_in, w_cat)
                can_direct_down = (
                    self.gate_mode == "algebraic_mixed"
                    and self.w_down.algebra == "real"
                    and len(self.w_down._forward_hooks) == 0
                    and len(self.w_down._forward_pre_hooks) == 0
                )
                down_had = (
                    self.w_down.get_cached_hadamard_tiles(self.d_ff, gu_proj.device, comp_dt)
                    if (can_direct_down and self.w_down.hadamard_in)
                    else None
                )
                hidden_fast: Optional[torch.Tensor] = None
                if down_had is not None and can_run_triton_hadamard(gu_proj, down_had[0], down_had[1]):
                    tau_u_arg = self._tau_u_buf if SUPPORTS_TENSOR_TAU else self._tau_u_val
                    hidden_fast = TritonBMPGLUHadamardFn.apply(
                        gu_proj, self.tau_g, tau_u_arg, down_had[0], *down_had[1]
                    )
                elif (
                    can_direct_down
                    and not self.w_down.hadamard_in
                    and HAS_TRITON
                    and gu_proj.is_cuda
                    and gu_proj.dtype in (torch.bfloat16, torch.float16, torch.float32)
                ):
                    tau_u_arg = self._tau_u_buf if SUPPORTS_TENSOR_TAU else self._tau_u_val
                    hidden_fast = TritonSplitBMPGLUFn.apply(gu_proj, self.tau_g, tau_u_arg)
                if hidden_fast is not None:
                    (wd_eff,) = self.w_down._compute_effective_tensors(comp_dt)
                    out_ff = F.linear(hidden_fast, wd_eff.to(comp_dt))
                    self._last_active_experts_t = None
                    self._last_active_experts_per_token = 1.0
                    return out_ff.to(in_dtype)
                g_out, u_out = gu_proj.chunk(2, dim=-1)
                hidden = self._gate_fn(g_out, u_out)
            else:
                hidden = self._gate_fn(self.w_gate(x_c), self.w_up(x_c))
            self._last_active_experts_t = None
            self._last_active_experts_per_token = 1.0
            return self.w_down(hidden).to(in_dtype)

        lead_shape = x_c.shape[:-1]
        d_mod = x_c.shape[-1]
        x_flat = x_c.reshape(-1, d_mod)
        if x_flat.shape[0] == 0:
            z_touch = 0.0 * (
                self.moe_gate.sum() + self.moe_up.sum() + self.moe_down.sum() + self.moe_gain.sum()
            ).to(in_dtype)
            return x.new_zeros(*lead_shape, d_mod) + z_touch

        logits = self.router(x_flat).to(torch.float32)
        probs = F.softmax(logits, dim=-1)
        # Loss-free router bias shifts pre-softmax selection logits while keeping gate values on probs (Ch06A)
        biased_logits = logits + self.expert_bias.unsqueeze(0)
        _, top_idx = torch.topk(biased_logits, k=self.top_k, dim=-1)
        top_probs = torch.gather(probs, 1, top_idx)

        if compute_lambda > 0.0:
            lam_t = torch.as_tensor(compute_lambda, dtype=torch.float32, device=x.device)
            if unfamiliarity is not None:
                p_unf = unfamiliarity.reshape(-1, 1).to(torch.float32).clamp(0.0, 1.0 - 1e-6)
                lam_eff = lam_t * (1.0 - p_unf)
            else:
                lam_eff = lam_t
            tau_c = (lam_eff / (1.0 + lam_eff)) * (1.0 / float(self.num_experts)) * 2.5
            active_slots = top_probs >= tau_c
            active_slots[:, 0] = True
            masked_probs = torch.where(active_slots, top_probs, torch.zeros_like(top_probs))
            self._last_active_experts_t = active_slots.to(torch.float32).sum(dim=-1).mean().detach()
        else:
            active_slots = torch.ones_like(top_probs, dtype=torch.bool)
            masked_probs = top_probs
            self._last_active_experts_t = None
            self._last_active_experts_per_token = float(self.top_k)

        # Straight-through denominator when k_act == 1 preserves sum(w) == 1.0 in forward
        # while propagating non-zero router gradients (eliminating p / p == 1.0 zero-grad death)
        k_act = active_slots.to(torch.int64).sum(dim=-1, keepdim=True)
        prob_sum = masked_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        denom = torch.where(k_act <= 1, prob_sum.detach(), prob_sum)
        norm_weights = masked_probs / denom

        if valid_mask is not None:
            vm_flat = valid_mask.reshape(-1, 1)
            norm_weights = torch.where(vm_flat, norm_weights, torch.zeros_like(norm_weights))

        # DDP-synchronized proportional EMA load-error update with zero-mean centering (Ch06A)
        not_recompute = getattr(torch._C, "_current_autograd_node", lambda: None)() is None
        if (
            self.training
            and self.router_bias_lr > 0.0
            and not_recompute
            and not self._suppress_moe_bias_update
        ):
            with torch.no_grad():
                valid_assign = (
                    active_slots if valid_mask is None else (active_slots & valid_mask.reshape(-1, 1))
                )
                sel_exp = top_idx[valid_assign]
                counts = torch.bincount(sel_exp, minlength=self.num_experts).to(torch.float32)
                is_ddp = (
                    dist.is_available()
                    and dist.is_initialized()
                    and dist.get_world_size() > 1
                )
                opt_alive = self._moe_sync_opt_ref is not None and self._moe_sync_opt_ref() is not None
                if is_ddp and self._coalesce_ddp_counts and opt_alive:
                    self.pending_moe_counts.add_(counts)
                else:
                    if is_ddp:
                        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
                    self.apply_synced_moe_counts_(counts)

        wg, wu, wd_raw = self._effective_moe_weights(apply_gain=False)
        x_moe_in = (
            self._apply_moe_hadamard(x_flat, self.hadamard_block_in, is_ff=False)
            if (self.hadamard_in and self.hadamard_block_in >= 2)
            else x_flat
        )
        had_ff_entry = self._get_moe_ff_hadamard_entry(x_moe_in.device, comp_dt)
        routed_out = grouped_moe_dispatch(
            x_moe_in,
            top_idx,
            norm_weights,
            wg.to(comp_dt),
            wu.to(comp_dt),
            wd_raw.to(comp_dt),
            self._gate_fn,
            all_active=(compute_lambda <= 0.0 and valid_mask is None),
            moe_gain=self.moe_gain,
            gate_mode=self.gate_mode,
            tau_g=self.tau_g,
            tau_u=self.tau_u,
            had_ff_entry=had_ff_entry,
        ).reshape(*lead_shape, d_mod)
        if self.training:
            routed_out = routed_out + 0.0 * (
                wg.sum() + wu.sum() + wd_raw.sum() + self.moe_gain.sum()
            ).to(routed_out.dtype)

        if self.shared_expert_weight > 0.0 and self.shared_gate is not None:
            sh_h = bounded_parity_glu(
                self.shared_gate(x_c),
                self.shared_up(x_c),
                mode=self.gate_mode,
                tau_g=self.tau_g,
                tau_u=self.tau_u,
            )
            sh_out = self.shared_down(sh_h)
            w_sh = self.shared_expert_weight
            routed_out = (1.0 - w_sh) * routed_out + w_sh * sh_out

        return routed_out.to(in_dtype)

    @torch.no_grad()
    def widen_2x(
        self,
        noise_scale: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> "ConserverFFN":
        """Isometric `2x` width doubling (`d_model -> 2*d_model, d_ff -> 2*d_ff`) for dense & MoE (`Ch15`)."""
        widened = ConserverFFN(
            d_model=2 * self.d_model,
            d_ff=2 * self.d_ff,
            gate_mode=self.gate_mode,
            tau_g=self.tau_g,
            tau_u=self.tau_u,
            num_experts=self.num_experts,
            top_k=self.top_k,
            shared_expert_weight=self.shared_expert_weight,
            router_bias_lr=self.router_bias_lr,
            stiefel_experts=False,
            polar_steps=self.polar_steps,
            post_scale=1.0,
            algebra=self.w_gate.algebra if self.num_experts == 1 else "real",
            hadamard_in=self.hadamard_in,
        )
        dev = self.w_gate.gain.device if self.num_experts == 1 else self.moe_gate.device
        widened = widened.to(device=dev)

        s_in = math.sqrt(2.0)

        if self.num_experts == 1:
            widened.w_gate, widened.w_up, widened.w_down = _widen_ffn_ports(
                self.w_gate, self.w_up, self.w_down, noise_scale, generator
            )
        else:
            widened.router = self.router.widen_2x(
                True, False, noise_scale=noise_scale, generator=generator
            )
            widened.expert_bias.copy_(self.expert_bias)
            wg, wu, wd = self._effective_moe_weights()
            cdtype = scalar_accum_dtype(wg.dtype)
            wg, wu, wd = wg.to(cdtype), wu.to(cdtype), wd.to(cdtype)
            s_half = 0.5 * s_in
            hb_in = self.hadamard_block_in if self.hadamard_in else 1
            hb_in_w = widened.hadamard_block_in if self.hadamard_in else 1
            hb_ff = self.hadamard_block_ff if self.hadamard_in else 1
            hb_ff_w = widened.hadamard_block_ff if self.hadamard_in else 1
            widened.moe_gate.copy_(_widen_moe_expert_3d(wg, s_half, hb_in, hb_in_w, noise_scale, generator))
            widened.moe_up.copy_(_widen_moe_expert_3d(wu, s_half, hb_in, hb_in_w, noise_scale, generator))
            widened.moe_down.copy_(_widen_moe_expert_3d(wd, 0.5 / s_in, hb_ff, hb_ff_w, noise_scale, generator))
            widened.moe_gain.fill_(1.0)

            if self.shared_expert_weight > 0.0 and self.shared_gate is not None:
                widened.shared_gate, widened.shared_up, widened.shared_down = _widen_ffn_ports(
                    self.shared_gate, self.shared_up, self.shared_down, noise_scale, generator
                )

        return widened


class GraphSheafLayer(nn.Module):
    """Symmetric `D^{-1/2}` `Spin(4)` cellular sheaf Laplacian (`[0, 2]` spectrum) with pre-transport edge gating (`Ch11B`)."""

    def __init__(self, d_model: int, post_scale: float = 1.0) -> None:
        super().__init__()
        if d_model % 4 != 0:
            raise ValueError(f"GraphSheafLayer requires d_model divisible by 4, got {d_model}.")
        self.d_model = int(d_model)
        self.n_blocks = self.d_model // 4
        self.norm = RMSNorm(self.d_model)
        self.edge_conn = Spin4Connection(cond_dim=2 * self.d_model, n_blocks=self.n_blocks)
        self.out_proj = ConserverLinear(self.d_model, self.d_model, init_scale=post_scale)

    def laplacian_apply(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        compute_lambda: float = 0.0,
        cond_h: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Applies symmetric `D^{-1/2} delta_F^T delta_F D^{-1/2}` sheaf coboundary operator (`[0, 2]` spectrum)."""
        if edge_index is None or edge_index.numel() == 0:
            return torch.zeros_like(h)

        bsz, n_nodes, d_mod = h.shape
        cdtype = scalar_accum_dtype(h.dtype)
        hf = h.to(cdtype)
        cf = hf if cond_h is None else cond_h.to(cdtype)

        if edge_index.ndim == 2:
            eb = edge_index.unsqueeze(0).expand(bsz, -1, -1)
        else:
            eb = edge_index

        valid_e = (eb[:, 0, :] >= 0) & (eb[:, 1, :] >= 0)
        src = eb[:, 0, :].clamp(0, max(0, n_nodes - 1))
        dst = eb[:, 1, :].clamp(0, max(0, n_nodes - 1))
        active_e = valid_e

        deg_out = torch.zeros(bsz, n_nodes, dtype=cdtype, device=h.device)
        deg_in = torch.zeros(bsz, n_nodes, dtype=cdtype, device=h.device)
        deg_out.scatter_add_(1, src, active_e.to(cdtype))
        deg_in.scatter_add_(1, dst, active_e.to(cdtype))

        b_act, e_act = torch.nonzero(active_e, as_tuple=True)
        if b_act.numel() == 0:
            p_touch = sum((p.sum().to(torch.float32) for p in self.edge_conn.parameters()), torch.zeros((), device=h.device))
            return h * 0.0 + (0.0 * p_touch).to(h.dtype)

        src_act = src[b_act, e_act]
        dst_act = dst[b_act, e_act]
        h_src_raw = hf[b_act, src_act, :]  # (M_act, d_mod)
        h_dst_raw = hf[b_act, dst_act, :]
        c_src_raw = cf[b_act, src_act, :]
        c_dst_raw = cf[b_act, dst_act, :]

        inv_sqrt_src = deg_out[b_act, src_act].clamp_min(1.0).rsqrt().unsqueeze(-1)
        inv_sqrt_dst = deg_in[b_act, dst_act].clamp_min(1.0).rsqrt().unsqueeze(-1)

        # Antisymmetric angle condition (c_dst - c_src) and symmetric axis condition (c_src + c_dst)
        # guarantee exact Hermitian coboundary adjointness Gamma_{v<-u} == Gamma_{u<-v}^T for all weights (Ch11B)
        p_dt = sublayer_param_dtype(h.dtype, self.out_proj.gain.dtype)
        cs_p = c_src_raw.to(p_dt)
        cd_p = c_dst_raw.to(p_dt)
        axis_cond = torch.cat((cs_p + cd_p, (cd_p - cs_p).abs()), dim=-1).unsqueeze(0)
        angle_cond = torch.cat((cd_p - cs_p, cs_p - cd_p), dim=-1).unsqueeze(0)
        h_u_deg = h_src_raw * inv_sqrt_src
        h_v_deg = h_dst_raw * inv_sqrt_dst
        h_src_scaled = h_u_deg.to(p_dt).unsqueeze(0)
        transported_src = self.edge_conn(h_src_scaled, axis_cond, angle_cond=angle_cond).squeeze(0).to(cdtype)
        coboundary = h_v_deg - transported_src

        if compute_lambda > 0.0:
            delta_sq = coboundary.pow(2).sum(dim=-1, keepdim=True)
            denom_sq = (
                0.5
                * (
                    h_u_deg.pow(2).sum(dim=-1, keepdim=True)
                    + h_v_deg.pow(2).sum(dim=-1, keepdim=True)
                )
                + 1e-12
            )
            rel_delta_sq = delta_sq / denom_sq
            gate = rel_delta_sq / (rel_delta_sq + float(compute_lambda))
            edge_lap = (gate * coboundary) * inv_sqrt_dst
        else:
            edge_lap = coboundary * inv_sqrt_dst

        agg = torch.zeros(bsz * n_nodes, d_mod, dtype=cdtype, device=h.device)
        flat_dst = b_act * n_nodes + dst_act
        agg.index_add_(0, flat_dst, edge_lap)
        return agg.view(bsz, n_nodes, d_mod).to(h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        compute_lambda: float = 0.0,
    ) -> torch.Tensor:
        hn = self.norm(h)
        diffused = -self.laplacian_apply(hn, edge_index, compute_lambda=compute_lambda)
        comp_dt = sublayer_param_dtype(h.dtype, self.out_proj.gain.dtype)
        return self.out_proj(diffused.to(comp_dt)).to(h.dtype)


class PairTriangleLayer(nn.Module):
    """Symmetric sparse `k`-NN `2-WL`/`3-WL` pair-triangle closure with valid-node masking (`Ch11B`)."""

    def __init__(
        self,
        d_pair: int,
        n_heads: int,
        max_neighbors: int = 16,
    ) -> None:
        super().__init__()
        self.d_pair = int(d_pair)
        self.n_heads = int(n_heads)
        self.max_neighbors = int(max_neighbors)

        self.norm = RMSNorm(self.d_pair)
        self.left_proj = ConserverLinear(self.d_pair, self.d_pair)
        self.right_proj = ConserverLinear(self.d_pair, self.d_pair)
        self.left_gate = nn.Linear(self.d_pair, self.d_pair, bias=False)
        self.right_gate = nn.Linear(self.d_pair, self.d_pair, bias=False)
        self.tri_out = ConserverLinear(self.d_pair, self.d_pair)
        self.bias_proj = nn.Linear(self.d_pair, self.n_heads, bias=False)

        nn.init.normal_(self.left_gate.weight, std=1.0 / math.sqrt(float(self.d_pair)))
        nn.init.normal_(self.right_gate.weight, std=1.0 / math.sqrt(float(self.d_pair)))
        nn.init.zeros_(self.bias_proj.weight)

    def effective_k(self, n_nodes: int, compute_lambda: float = 0.0) -> int:
        if n_nodes <= 0:
            return 0
        if compute_lambda > 0.0:
            shrunk = int(math.ceil(float(self.max_neighbors) / (1.0 + 2.0 * float(compute_lambda))))
            return max(1, min(n_nodes, shrunk))
        return min(self.max_neighbors, n_nodes)

    def forward(
        self,
        pair_feat: torch.Tensor,
        compute_lambda: float = 0.0,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_nodes, _, d_p = pair_feat.shape
        if valid_mask is not None:
            pair_valid = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)  # (B, N, N)
            pf_clean = torch.where(
                pair_valid.unsqueeze(-1), pair_feat, torch.zeros_like(pair_feat)
            )
        else:
            pair_valid = None
            pf_clean = pair_feat

        z = self.norm(pf_clean)
        a = self.left_proj(z) * torch.sigmoid(F.linear(z, self.left_gate.weight.to(z.dtype)))
        b = self.right_proj(z) * torch.sigmoid(F.linear(z, self.right_gate.weight.to(z.dtype)))
        if pair_valid is not None:
            a = torch.where(pair_valid.unsqueeze(-1), a, torch.zeros_like(a))
            b = torch.where(pair_valid.unsqueeze(-1), b, torch.zeros_like(b))

        k_eff = self.effective_k(n_nodes, compute_lambda=compute_lambda)
        if k_eff == n_nodes:
            # Per-batch sync-free symmetric closure: (A_{ik} B_{jk} + A_{ki} B_{kj}) / sqrt(2 * N_valid_b)
            tri_out_e = torch.einsum("bikd,bjkd->bijd", a, b)
            tri_in_e = torch.einsum("bkid,bkjd->bijd", a, b)
            if valid_mask is not None:
                inv_denom = torch.rsqrt(
                    (2.0 * valid_mask.to(torch.float32).sum(dim=-1)).clamp_min(1.0)
                ).to(a.dtype).view(bsz, 1, 1, 1)
                tri = (tri_out_e + tri_in_e) * inv_denom
            else:
                tri = (tri_out_e + tri_in_e) * (1.0 / math.sqrt(float(max(1, 2 * n_nodes))))
        else:
            raw_e = z.detach().float().pow(2).mean(dim=-1)
            sym_e = 0.5 * (raw_e + raw_e.transpose(1, 2))
            if valid_mask is not None:
                sym_e = sym_e.masked_fill(~valid_mask.unsqueeze(1), float("-inf"))
            _, knn_idx = torch.topk(sym_e, k=k_eff, dim=-1)  # (B, N_i, k_eff)

            idx_ik = knn_idx.unsqueeze(-1).expand(-1, -1, -1, d_p)
            a_ik = torch.gather(a, 2, idx_ik)  # A_{i, k}
            a_ki = torch.gather(a.transpose(1, 2), 2, idx_ik)  # A_{k, i}

            flat_k = knn_idx.reshape(bsz, n_nodes * k_eff)
            idx_k_all = flat_k.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, n_nodes, d_p)
            b_kj = torch.gather(b, 1, idx_k_all)  # B_{k, j}
            b_jk = torch.gather(b.transpose(1, 2), 1, idx_k_all)  # B_{j, k}

            term1 = (a_ik.reshape(bsz, n_nodes * k_eff, 1, d_p) * b_jk).reshape(
                bsz, n_nodes, k_eff, n_nodes, d_p
            ).sum(dim=2)
            term2 = (a_ki.reshape(bsz, n_nodes * k_eff, 1, d_p) * b_kj).reshape(
                bsz, n_nodes, k_eff, n_nodes, d_p
            ).sum(dim=2)
            if valid_mask is not None:
                k_valid = valid_mask.to(torch.float32).sum(dim=-1).clamp(min=1.0, max=float(k_eff))
                inv_k_denom = torch.rsqrt(2.0 * k_valid).to(a.dtype).view(bsz, 1, 1, 1)
                tri_dir = (term1 + term2) * inv_k_denom
            else:
                tri_dir = (term1 + term2) * (1.0 / math.sqrt(float(max(1, 2 * k_eff))))
            tri = 0.5 * (tri_dir + tri_dir.transpose(1, 2))

        delta = self.tri_out(tri)
        if compute_lambda > 0.0:
            delta = delta * (1.0 / (1.0 + float(compute_lambda)))
        if pair_valid is not None:
            delta = torch.where(pair_valid.unsqueeze(-1), delta, torch.zeros_like(delta))

        pair_updated = apply_tangent_pisplit(pf_clean, delta, mu=0.5, tau=2.0)
        if pair_valid is not None:
            pair_updated = torch.where(
                pair_valid.unsqueeze(-1), pair_updated, torch.zeros_like(pair_updated)
            )
        norm_up = self.norm(pair_updated)
        pair_bias = F.linear(norm_up, self.bias_proj.weight.to(norm_up.dtype)).permute(0, 3, 1, 2)
        if pair_valid is not None:
            pair_bias = torch.where(
                pair_valid.unsqueeze(1), pair_bias, torch.zeros_like(pair_bias)
            )
        return pair_updated, pair_bias


class ConserverBlock(nn.Module):
    """Canonical `Conserver` block (`RMSNorm` + `Complex-MLA` + optional `GraphSheafLayer` + `ConserverFFN` + `PI-Split`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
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
        use_spin4_scan: bool = False,
        use_se3_ipa: bool = False,
        ipa_points: int = 4,
        use_hyperbolic_qk: bool = False,
        hyperbolic_dim: int = 0,
        gate_mode: str = "algebraic_mixed",
        tau_g: float = 4.0,
        tau_u: float = 4.0,
        num_experts: int = 1,
        top_k: int = 2,
        shared_expert_weight: float = 0.0,
        pi_mu: float = 0.5,
        pi_tau: float = 2.0,
        use_sheaf: bool = False,
        carry_dropout: float = 0.0,
        post_scale: float = 1.0,
        algebra: str = "real",
        isotropic_norm: bool = False,
        hadamard_ffn: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.pi_mu = float(pi_mu)
        self.pi_tau = float(pi_tau)
        self.use_sheaf = bool(use_sheaf)
        self.carry_dropout = float(carry_dropout)
        self.use_fast_kernel: bool = True

        self.attn_norm = RMSNorm(d_model, isotropic=isotropic_norm)
        self.attn = ConserverAttention(
            d_model=d_model,
            n_heads=n_heads,
            kv_rank=kv_rank,
            rot_dim=rot_dim,
            n_bands=n_bands,
            rope_base=rope_base,
            use_binary_turns=use_binary_turns,
            qk_norm=qk_norm,
            swa_window=swa_window,
            anchor_tokens=anchor_tokens,
            train_ctx_len=train_ctx_len,
            use_pi_memory=use_pi_memory,
            pi_memory_mode=pi_memory_mode,
            use_spin4_scan=use_spin4_scan,
            use_se3_ipa=use_se3_ipa,
            ipa_points=ipa_points,
            use_hyperbolic_qk=use_hyperbolic_qk,
            hyperbolic_dim=hyperbolic_dim,
            post_scale=post_scale,
            algebra=algebra,
        )
        if self.use_sheaf:
            self.sheaf = GraphSheafLayer(d_model=d_model, post_scale=post_scale)
        else:
            self.register_module("sheaf", None)

        self.ffn_norm = RMSNorm(d_model, isotropic=isotropic_norm)
        self.ffn = ConserverFFN(
            d_model=d_model,
            d_ff=d_ff,
            gate_mode=gate_mode,
            tau_g=tau_g,
            tau_u=tau_u,
            num_experts=num_experts,
            top_k=top_k,
            shared_expert_weight=shared_expert_weight,
            post_scale=post_scale,
            algebra=algebra,
            hadamard_in=hadamard_ffn,
        )

    def _apply_branch_dropout(self, u: torch.Tensor) -> torch.Tensor:
        """Uninflated carry-branch token dropout without `1 / keep_prob` variance blowup (`Ch07`, `Ch19`)."""
        if not self.training or self.carry_dropout <= 0.0:
            return u
        if self.carry_dropout >= 1.0:
            return torch.zeros_like(u)
        keep_prob = 1.0 - self.carry_dropout
        mask = torch.bernoulli(
            torch.full(u.shape[:-1] + (1,), keep_prob, device=u.device, dtype=u.dtype)
        )
        return u * mask

    def _attn_port_dtype(self, h: torch.Tensor) -> torch.dtype:
        return _resolve_sublayer_dtype(h, self.attn.o_proj.gain.dtype)

    def _merge_branch(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        mu: float,
        branch_scale: float,
        apply_dropout: bool = True,
    ) -> torch.Tensor:
        if branch_scale != 1.0:
            u = u * branch_scale
        if apply_dropout:
            u = self._apply_branch_dropout(u)
        return apply_tangent_pisplit(
            h, u, mu=mu, tau=self.pi_tau, use_fast_kernel=self.use_fast_kernel
        )

    def forward(
        self,
        sec: Section,
        is_causal: bool = True,
        edge_index: Optional[torch.Tensor] = None,
        pair_bias: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        frozen_kv: Optional[Tuple[object, ...]] = None,
        loop_idx: int = 0,
        branch_scale: float = 1.0,
        sublayer_mus: Optional[Tuple[float, ...]] = None,
        return_aux: bool = False,
        precomputed_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        pi_memory_state: Optional[torch.Tensor] = None,
        return_pi_memory_state: bool = False,
    ) -> Section | Tuple[Section, Any]:
        # Residual highway stays in >= FP32 to prevent sub-ULP rounding stagnation (Ch05C)
        h = promote_at_least_fp32(sec.values)

        lv_attn = None if sec.is_uniform_valid else sec.log_vol
        vm_attn = None if sec.is_uniform_valid else sec.valid_mask
        need_attn_aux = return_aux or (self.ffn.num_experts > 1 and compute_lambda > 0.0)

        h_attn_in = self.attn_norm(h, out_dtype=self._attn_port_dtype(h))
        attn_res = self.attn(
            h_attn_in,
            sec.coords,
            log_vol=lv_attn,
            valid_mask=vm_attn,
            is_causal=is_causal,
            se3_pos=sec.se3_pos,
            se3_quat=sec.se3_quat,
            pair_bias=pair_bias,
            frozen_kv=frozen_kv,
            loop_idx=loop_idx,
            compute_lambda=compute_lambda,
            return_aux=need_attn_aux,
            precomputed_rope=precomputed_rope,
            pi_memory_state=pi_memory_state,
            return_pi_memory_state=return_pi_memory_state,
        )
        if need_attn_aux:
            u_attn, aux = attn_res
            next_pi_state = aux.get("pi_memory_state")
            p_sink_mean = (
                aux["p_sink"].mean(dim=1)
                if (self.ffn.num_experts > 1 and compute_lambda > 0.0)
                else None
            )
        elif return_pi_memory_state:
            u_attn, next_pi_state = attn_res
            aux, p_sink_mean = {}, None
        else:
            u_attn, aux, p_sink_mean, next_pi_state = attn_res, {}, None, None

        mu_0 = sublayer_mus[0] if (sublayer_mus is not None and len(sublayer_mus) >= 1) else self.pi_mu
        h = self._merge_branch(h, u_attn, mu=mu_0, branch_scale=branch_scale)

        if self.use_sheaf and self.sheaf is not None and edge_index is not None:
            u_sheaf = self.sheaf(h, edge_index, compute_lambda=compute_lambda)
            mu_s = (
                sublayer_mus[1]
                if (sublayer_mus is not None and len(sublayer_mus) >= 3)
                else self.pi_mu
            )
            h = self._merge_branch(h, u_sheaf, mu=mu_s, branch_scale=branch_scale)

        h_ffn_in = self.ffn_norm(h, out_dtype=self.ffn._compute_dtype(h))
        u_ffn = self.ffn(
            h_ffn_in,
            compute_lambda=compute_lambda,
            unfamiliarity=p_sink_mean,
            valid_mask=sec.valid_mask,
        )
        mu_f = sublayer_mus[-1] if (sublayer_mus is not None and len(sublayer_mus) >= 2) else self.pi_mu
        h = self._merge_branch(h, u_ffn, mu=mu_f, branch_scale=branch_scale)

        out_sec = sec.replace_values(h)
        if return_aux:
            aux["active_experts"] = self.ffn.active_experts_tensor_or_float()
            return out_sec, aux
        if return_pi_memory_state:
            return out_sec, next_pi_state
        return out_sec

    @torch.no_grad()
    def stream_step(
        self,
        x_step: torch.Tensor,
        cache: SurpriseStreamCache,
        coord_step: Optional[torch.Tensor] = None,
        log_vol_step: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        branch_scale: float = 1.0,
        sublayer_mus: Optional[Tuple[float, ...]] = None,
        freeze_loop_kv: bool = False,
        loop_idx: int = 0,
        return_aux: bool = False,
    ):
        if x_step.ndim == 2:
            x_step = x_step.unsqueeze(1)
        h = promote_at_least_fp32(x_step)

        h_attn_in = self.attn_norm(h, out_dtype=self._attn_port_dtype(h))
        u_attn, cache, attn_aux = self.attn.stream_step(
            h_attn_in,
            cache,
            coord_step=coord_step,
            log_vol_step=log_vol_step,
            compute_lambda=compute_lambda,
            freeze_loop_kv=freeze_loop_kv,
            loop_idx=loop_idx,
            return_aux=True,
        )
        mu_0 = sublayer_mus[0] if (sublayer_mus is not None and len(sublayer_mus) >= 1) else self.pi_mu
        h = self._merge_branch(
            h, u_attn, mu=mu_0, branch_scale=branch_scale, apply_dropout=False
        )

        p_sink_mean = (
            attn_aux["p_sink"].mean(dim=1)
            if (self.ffn.num_experts > 1 and compute_lambda > 0.0)
            else None
        )
        h_ffn_in = self.ffn_norm(h, out_dtype=self.ffn._compute_dtype(h))
        u_ffn = self.ffn(
            h_ffn_in,
            compute_lambda=compute_lambda,
            unfamiliarity=p_sink_mean,
        )
        mu_f = sublayer_mus[-1] if (sublayer_mus is not None and len(sublayer_mus) >= 2) else self.pi_mu
        h = self._merge_branch(
            h, u_ffn, mu=mu_f, branch_scale=branch_scale, apply_dropout=False
        )
        if return_aux:
            return h, cache, attn_aux
        return h, cache

    @torch.no_grad()
    def widen_2x(
        self,
        noise_scale: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> "ConserverBlock":
        widened = ConserverBlock(
            d_model=2 * self.d_model,
            n_heads=2 * self.attn.n_heads,
            d_ff=2 * self.ffn.d_ff,
            kv_rank=2 * self.attn.kv_rank,
            rot_dim=self.attn.rot_dim,
            n_bands=self.attn.n_bands,
            qk_norm=self.attn.qk_norm,
            swa_window=self.attn.swa_window,
            anchor_tokens=self.attn.anchor_tokens,
            train_ctx_len=self.attn.train_ctx_len,
            use_pi_memory=self.attn.use_pi_memory,
            pi_memory_mode=self.attn.pi_memory_mode,
            use_spin4_scan=self.attn.use_spin4_scan,
            use_se3_ipa=self.attn.use_se3_ipa,
            ipa_points=self.attn.ipa_points,
            use_hyperbolic_qk=self.attn.use_hyperbolic_qk,
            hyperbolic_dim=self.attn.hyperbolic_dim,
            gate_mode=self.ffn.gate_mode,
            tau_g=self.ffn.tau_g,
            tau_u=self.ffn.tau_u,
            num_experts=self.ffn.num_experts,
            top_k=self.ffn.top_k,
            shared_expert_weight=self.ffn.shared_expert_weight,
            pi_mu=self.pi_mu,
            pi_tau=self.pi_tau,
            use_sheaf=self.use_sheaf,
            carry_dropout=self.carry_dropout,
            post_scale=1.0,
            isotropic_norm=self.attn_norm.isotropic,
            hadamard_ffn=self.ffn.hadamard_in,
        ).to(device=self.attn.b_sink.device)

        widened.use_fast_kernel = self.use_fast_kernel
        widened.attn_norm = self.attn_norm.widen_2x()
        widened.attn = self.attn.widen_2x(noise_scale=noise_scale, generator=generator)
        widened.ffn_norm = self.ffn_norm.widen_2x()
        widened.ffn = self.ffn.widen_2x(noise_scale=noise_scale, generator=generator)
        if self.use_sheaf and self.sheaf is not None:
            widened.sheaf.norm = self.sheaf.norm.widen_2x()
            widened.sheaf.edge_conn = self.sheaf.edge_conn.widen_2x(
                cond_chunks=2, noise_scale=noise_scale, generator=generator
            )
            widened.sheaf.out_proj = self.sheaf.out_proj.widen_2x(
                True, True, noise_scale=noise_scale, generator=generator
            )
        return widened
