"""Distributed `Gauge-DiLoCo`, geodesic `OrthoMerge`, `ContinuumPIJEPA`, `Liouville`, and robustness.

Lean 4 & Monograph Alignment:
- `Ch12` (`ContinuumPIJEPA`, `liouville_volume_guard`, `OrthoEMA`)
- `Ch13A` (Compact-`WY` incremental double-Householder & Woodbury Cayley continuums)
- `Ch13B` (`cycling_subspace` & Sylvester dual-Gram `Liouville`)
- `Ch14A` (`KroneckerSOAPOptimizer`)
- `Ch14B` (`align_worker_coupled_ports_`, `diloco_outer_step`, `covariant_spherical_pi_steer`,
  `cauchy_redescending_ce_loss`, `compute_reference_anchored_epistemic_scores`,
  `optimal_domain_data_mix_weights`)
- `Ch15` (`orthomerge_transport_and_interpolate`, `cauchy_weiszfeld_robust_mean`, `fit_stiefel_port_bridge`)
- `Ch16` (`gflownet_dag_balance_loss`)
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import Section
from conserver.linear_and_gates import (
    ConserverLinear,
    decompose_par_orth_2pass,
    fast_block_walsh_hadamard,
)
from conserver.orthogonal_retraction import (
    complex_fp64_solver_eye,
    complex_polar_retract_3d,
    dyadic_polar_quintic_step,
    dyadic_polar_retract_2d,
    dyadic_polar_retract_3d,
    fp64_solver_eye,
    fp64_solver_full,
    fp64_solver_zeros,
    is_fp64_dtype,
    promote_at_least_fp32,
    quaternion_polar_retract,
    quaternion_to_real_block4,
    safe_unit_normalize,
    scalar_accum_dtype,
    scalar_dot,
    scalar_logsumexp,
    scalar_mean_sq,
    scalar_norm_sq,
    scalar_softmax,
    scalar_softmax_fp32,
    scalar_sum,
    to_complex_fp64_solver,
    to_fp64_solver,
)


def _compact_wy_householder(z: torch.Tensor, vs_unit: torch.Tensor) -> torch.Tensor:
    """Applies product `H_{v_0} ... H_{v_{K-1}} z` via batched compact-`WY` `(I - V^T B V)` (`Ch13A`).

    Here row `K - 1` is applied first (`(I - 2 v_0 v_0^T) ... (I - 2 v_{K-1} v_{K-1}^T) z`):
    `(I - 2 v_0 v_0^T) ... (I - 2 v_{K-1} v_{K-1}^T) = I - V^T B V` where
    `B = (0.5 I + triu(V V^T, 1))^{-1} = (0.5 I + tril(V V^T, -1))^{-T}`,
    so `(I - V^T B V) z = z - V^T (B (V z))`, requiring only one `(K, K)` upper-triangular solve.
    """
    k_cnt = vs_unit.shape[-2]
    if k_cnt == 0:
        return z
    acc_dt = scalar_accum_dtype(z.dtype)
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zf = z.to(acc_dt)
        vf = vs_unit.to(acc_dt)  # (..., K, d)
        gram_v = vf @ vf.transpose(-2, -1)  # (..., K, K)
        eye_k = torch.eye(k_cnt, dtype=acc_dt, device=z.device)
        m_upper = 0.5 * eye_k + torch.tril(gram_v, diagonal=-1).transpose(-2, -1)
        vz = (vf * zf.unsqueeze(-2)).sum(dim=-1, keepdim=True)  # (..., K, 1)
        w = torch.linalg.solve_triangular(m_upper, vz, upper=True)  # (..., K, 1)
        out = zf - (w * vf).sum(dim=-2)
    return out.to(z.dtype)


class ContinuumPIJEPA(nn.Module):
    """Action-conditioned isometric world predictor on `SO(d)` (`Ch12`, `Ch13A`).

    Supports two Lie-group parameterizations for discrete and continuous controls, plus optional
    measure-weighted cross-patch `SO(d)` contact coupling:
    - `mode="householder"`: Even-paired compact-`WY` incremental double-Householder reflections
      guaranteeing `det == +1` (`SO(d)`) in `O(K d)` FLOPs with zero sequential reflection loops
      and exact cancellation-free identity at `delta_v == 0` (`Ch13A`).
    - `mode="woodbury_cayley"`: Low-rank `r` skew-symmetric Cayley transform `(I - A)(I + A)^{-1}`
      evaluated via `Binary64` `2r x 2r` capacitance inversion and native `FP32`/`h.dtype`
      `O(N r d)` GEMMs (`Ch13A`).
    """

    def __init__(
        self,
        d_model: int,
        num_actions: int = 8,
        num_reflections: int = 4,
        mode: str = "householder",
        per_object: bool = False,
        action_dim: int = 0,
        cross_patch_interact: bool = False,
        cross_patch_heads: int = 4,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}.")
        if num_reflections < 1:
            raise ValueError(f"num_reflections must be >= 1, got {num_reflections}.")
        if num_actions < 0 or action_dim < 0:
            raise ValueError(
                f"num_actions ({num_actions}) and action_dim ({action_dim}) must be >= 0."
            )
        if num_actions <= 0 and action_dim <= 0:
            raise ValueError(
                f"At least one of num_actions ({num_actions}) or action_dim ({action_dim}) must be > 0."
            )
        self.d_model = int(d_model)
        self.num_actions = int(num_actions)
        self.action_dim = int(action_dim)
        self.num_reflections = int(num_reflections)
        self.num_pairs = max(1, (self.num_reflections + 1) // 2)
        self.eff_reflections = 2 * self.num_pairs
        self.mode = str(mode)
        self.per_object = bool(per_object)
        self.cross_patch_interact = bool(cross_patch_interact)
        self.cross_patch_heads = max(1, int(cross_patch_heads))

        if self.mode == "householder":
            if self.num_actions > 0:
                self.action_vectors: Optional[nn.Parameter] = nn.Parameter(
                    torch.randn(self.num_actions, self.eff_reflections, self.d_model)
                    * (1.0 / math.sqrt(float(self.d_model)))
                )
            else:
                self.register_parameter("action_vectors", None)

            if self.action_dim > 0:
                raw_cb = torch.randn(self.num_pairs, self.d_model)
                init_cb = (
                    dyadic_polar_retract_2d(raw_cb)
                    if self.num_pairs <= self.d_model
                    else safe_unit_normalize(raw_cb, dim=-1)
                )
                self.cont_v_base: Optional[nn.Parameter] = nn.Parameter(init_cb)
                self.action_cont_proj: Optional[nn.Linear] = nn.Linear(
                    self.action_dim, self.num_pairs * self.d_model, bias=False
                )
                nn.init.normal_(
                    self.action_cont_proj.weight,
                    std=0.25 / math.sqrt(float(self.action_dim)),
                )
            else:
                self.register_parameter("cont_v_base", None)
                self.register_module("action_cont_proj", None)

            self.register_parameter("cayley_p", None)
            self.register_parameter("cayley_q", None)
            self.register_parameter("cayley_q_cont", None)
            self.register_module("cayley_p_proj", None)
        elif self.mode == "woodbury_cayley":
            r_half = max(1, self.num_reflections)
            sc = 0.25 / math.sqrt(float(self.d_model))
            if self.num_actions > 0:
                self.cayley_p: Optional[nn.Parameter] = nn.Parameter(
                    torch.randn(self.num_actions, self.d_model, r_half) * sc
                )
                self.cayley_q: Optional[nn.Parameter] = nn.Parameter(
                    torch.randn(self.num_actions, self.d_model, r_half) * sc
                )
            else:
                self.register_parameter("cayley_p", None)
                self.register_parameter("cayley_q", None)

            if self.action_dim > 0:
                raw_qc = torch.randn(self.d_model, r_half)
                init_qc = (
                    dyadic_polar_retract_2d(raw_qc)
                    if r_half <= self.d_model
                    else safe_unit_normalize(raw_qc, dim=0)
                )
                self.cayley_q_cont: Optional[nn.Parameter] = nn.Parameter(init_qc)
                self.cayley_p_proj: Optional[nn.Linear] = nn.Linear(
                    self.action_dim, self.d_model * r_half, bias=False
                )
                nn.init.normal_(
                    self.cayley_p_proj.weight,
                    std=0.25 / math.sqrt(float(self.action_dim)),
                )
            else:
                self.register_parameter("cayley_q_cont", None)
                self.register_module("cayley_p_proj", None)

            self.register_parameter("action_vectors", None)
            self.register_parameter("cont_v_base", None)
            self.register_module("action_cont_proj", None)
        else:
            raise ValueError(f"Unsupported ContinuumPIJEPA mode: {mode!r}")

        if self.cross_patch_interact:
            from conserver.ffn_moe_and_block import ConserverBlock

            even_d = (self.d_model % 2) == 0
            eff_heads = 1
            for h_cand in range(min(self.d_model, self.cross_patch_heads), 0, -1):
                if self.d_model % h_cand == 0:
                    if (not even_d) or ((self.d_model // h_cand) % 2 == 0):
                        eff_heads = h_cand
                        break
            if (
                self.d_model % self.cross_patch_heads == 0
                and eff_heads == 1
                and self.cross_patch_heads > 1
                and not even_d
            ):
                eff_heads = self.cross_patch_heads
            head_dim = self.d_model // eff_heads
            eff_rot = 0 if ((not even_d) or head_dim < 2) else min(16, (head_dim // 2) * 2)
            base_kv = min(64, max(4, self.d_model // 2))
            eff_kv = max(2, (base_kv // 2) * 2) if eff_rot > 0 else max(1, base_kv)

            self.interact_block: Optional[nn.Module] = ConserverBlock(
                d_model=self.d_model,
                n_heads=eff_heads,
                d_ff=2 * self.d_model,
                kv_rank=eff_kv,
                rot_dim=eff_rot,
            )
            self.state_mod: Optional[nn.Linear] = nn.Linear(
                self.d_model, self.eff_reflections * self.d_model, bias=False
            )
            nn.init.normal_(self.state_mod.weight, std=0.05 / math.sqrt(float(self.d_model)))
            raw_ib = torch.randn(self.num_pairs, self.d_model)
            init_ib = (
                dyadic_polar_retract_2d(raw_ib)
                if self.num_pairs <= self.d_model
                else safe_unit_normalize(raw_ib, dim=-1)
            )
            self.interact_v_base: Optional[nn.Parameter] = nn.Parameter(init_ib)
        elif self.per_object:
            self.register_module("interact_block", None)
            self.state_mod = nn.Linear(self.d_model, self.eff_reflections * self.d_model, bias=False)
            nn.init.zeros_(self.state_mod.weight)
            if self.mode == "householder" and self.num_actions > 0 and self.action_dim == 0:
                self.register_parameter("interact_v_base", None)
            else:
                raw_ib = torch.randn(self.num_pairs, self.d_model)
                init_ib = (
                    dyadic_polar_retract_2d(raw_ib)
                    if self.num_pairs <= self.d_model
                    else safe_unit_normalize(raw_ib, dim=-1)
                )
                self.interact_v_base = nn.Parameter(init_ib)
        else:
            self.register_module("interact_block", None)
            self.register_module("state_mod", None)
            self.register_parameter("interact_v_base", None)

    @staticmethod
    def incremental_double_householder(
        z: torch.Tensor,
        v_base: torch.Tensor,
        delta_v: torch.Tensor,
    ) -> torch.Tensor:
        """Sync-free compact-`WY` cancellation-free incremental double-Householder (`Ch13A`).

        Each pair `H_{u2} H_{u1} = I - W_p^T B_p` with `W_p = [2(||du||^2 u2 - du), 2 u2]` and
        `B_p = [u1, du]` (`du = u2 - u1`), composed across all `P` pairs via a single `2P x 2P`
        strictly block-lower triangular `WY` solve (`0` Python pair loops, `0` `.cpu()` syncs, and
        bit-exact identity `z` when `delta_v == 0` even in `BF16`).
        """
        n_pairs = v_base.shape[-2]
        if n_pairs == 0:
            return z
        acc_dt = scalar_accum_dtype(z.dtype)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            vb = v_base.to(acc_dt)
            dv = delta_v.to(acc_dt)
            u1 = safe_unit_normalize(vb, dim=-1)
            u2 = safe_unit_normalize(vb + dv, dim=-1)
            du = u2 - u1  # identically 0.0 when delta_v == 0
            du_sq = scalar_norm_sq(du, dim=-1, keepdim=True)

            w_all = torch.stack((2.0 * (du_sq * u2 - du), 2.0 * u2), dim=-2).flatten(-3, -2)
            b_all = torch.stack((u1, du), dim=-2).flatten(-3, -2)

            two_p = 2 * n_pairs
            bw = b_all @ w_all.transpose(-2, -1)
            p_idx = torch.arange(two_p, device=z.device) // 2
            bw_low = torch.where(p_idx.unsqueeze(-1) > p_idx.unsqueeze(-2), bw, torch.zeros_like(bw))
            lhs = torch.eye(two_p, dtype=acc_dt, device=z.device) + bw_low

            zf = z.to(acc_dt)
            rhs = (b_all * zf.unsqueeze(-2)).sum(dim=-1, keepdim=True)
            coeff = torch.linalg.solve_triangular(lhs, rhs, upper=False, unitriangular=True)
            out = zf - (coeff * w_all).sum(dim=-2)
        return out.to(z.dtype)

    def _apply_discrete_action(
        self, h_in: torch.Tensor, action_id: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.num_actions <= 0:
            raise ValueError(
                "action_id provided, however ContinuumPIJEPA was initialized with num_actions=0."
            )
        act_idx = action_id.clamp(0, self.num_actions - 1).to(torch.int64)

        if self.mode == "householder":
            assert self.action_vectors is not None
            vs = self.action_vectors.index_select(0, act_idx.reshape(-1)).reshape(
                *act_idx.shape, self.eff_reflections, self.d_model
            )
            while vs.ndim < h_in.ndim + 1:
                vs = vs.unsqueeze(-3)
            vs_unit = safe_unit_normalize(vs, dim=-1)
            return _compact_wy_householder(h_in, vs_unit), vs

        assert self.cayley_p is not None and self.cayley_q is not None
        gemm_dt = scalar_accum_dtype(h_in.dtype)
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            uniq_act, inv_idx = torch.unique(act_idx.reshape(-1), sorted=True, return_inverse=True)
            p_u64 = to_fp64_solver(self.cayley_p.index_select(0, uniq_act))
            q_u64 = to_fp64_solver(self.cayley_q.index_select(0, uniq_act))
            u_b64 = torch.cat((p_u64, -q_u64), dim=-1)
            v_b64 = torch.cat((q_u64.transpose(-2, -1), p_u64.transpose(-2, -1)), dim=-2)
            eye_2r = fp64_solver_eye(u_b64.shape[-1], device=h_in.device).unsqueeze(0)
            cap_inv_u = torch.linalg.inv(eye_2r + (v_b64 @ u_b64)).to(gemm_dt)

            u_b_u = u_b64.to(gemm_dt)
            v_b_u = v_b64.to(gemm_dt)
            zf = h_in.to(gemm_dt)
            z_grouped = zf.reshape(act_idx.numel(), -1, self.d_model)
            out_grouped = torch.empty_like(z_grouped)
            for u_pos in range(uniq_act.numel()):
                mask_u = inv_idx == u_pos
                zb_u = z_grouped[mask_u]
                if zb_u.numel() == 0:
                    continue
                ub_t = u_b_u[u_pos].transpose(0, 1)
                vb_t = v_b_u[u_pos].transpose(0, 1)
                ci_t = cap_inv_u[u_pos].transpose(0, 1)
                zu_2d = zb_u.reshape(-1, self.d_model)
                w_row = zu_2d - (((zu_2d @ vb_t) @ ci_t) @ ub_t)
                out_grouped[mask_u] = (w_row - ((w_row @ vb_t) @ ub_t)).reshape_as(zb_u)
            return out_grouped.reshape_as(zf).to(h_in.dtype), None

    def _apply_continuous_action(
        self, h_in: torch.Tensor, continuous_action: torch.Tensor
    ) -> torch.Tensor:
        if self.action_dim <= 0:
            raise ValueError(
                "continuous_action provided, however ContinuumPIJEPA was initialized with action_dim=0."
            )
        if continuous_action.shape[-1] != self.action_dim:
            raise ValueError(
                f"Expected continuous_action.shape[-1] == {self.action_dim}, got {tuple(continuous_action.shape)}."
            )

        if self.mode == "householder":
            assert self.cont_v_base is not None and self.action_cont_proj is not None
            acc_dt = scalar_accum_dtype(h_in.dtype)
            with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
                u_c = continuous_action.to(acc_dt)
                dv = F.linear(u_c, self.action_cont_proj.weight.to(acc_dt)).reshape(
                    *u_c.shape[:-1], self.num_pairs, self.d_model
                )
                while dv.ndim < h_in.ndim + 1:
                    dv = dv.unsqueeze(-3)
                dv = dv.expand(*h_in.shape[:-1], self.num_pairs, self.d_model)
                vb = self.cont_v_base.to(acc_dt).view(
                    *([1] * (h_in.ndim - 1)), self.num_pairs, self.d_model
                ).expand(*h_in.shape[:-1], self.num_pairs, self.d_model)
            return self.incremental_double_householder(h_in, v_base=vb, delta_v=dv)

        assert self.cayley_q_cont is not None and self.cayley_p_proj is not None
        r_half = self.cayley_q_cont.shape[-1]
        gemm_dt = scalar_accum_dtype(h_in.dtype)
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            u_c = continuous_action.to(gemm_dt)
            if u_c.ndim == 1:
                u_c = u_c.unsqueeze(0)
            p_cont = F.linear(u_c, self.cayley_p_proj.weight.to(gemm_dt)).reshape(
                *u_c.shape[:-1], self.d_model, r_half
            )
            act_lead = p_cont.shape[:-2]
            h_lead = h_in.shape[:-1]
            zf_raw = h_in.to(gemm_dt)
            if len(act_lead) <= len(h_lead) and act_lead == h_lead[: len(act_lead)]:
                zf = zf_raw.reshape(*act_lead, -1, self.d_model)
            elif math.prod(act_lead) == 1:
                p_cont = p_cont.reshape(1, self.d_model, r_half)
                zf = zf_raw.reshape(1, -1, self.d_model)
            else:
                while p_cont.ndim < h_in.ndim + 1:
                    p_cont = p_cont.unsqueeze(-3)
                p_cont = p_cont.expand(*h_lead, self.d_model, r_half)
                zf = zf_raw.unsqueeze(-2)

            q_cont = self.cayley_q_cont.to(gemm_dt).view(
                *([1] * (p_cont.ndim - 2)), self.d_model, r_half
            ).expand_as(p_cont)
            p_64 = to_fp64_solver(p_cont)
            q_64 = to_fp64_solver(q_cont)
            u_64 = torch.cat((p_64, -q_64), dim=-1)
            v_64 = torch.cat((q_64.transpose(-2, -1), p_64.transpose(-2, -1)), dim=-2)
            eye_2r = fp64_solver_eye(2 * r_half, device=h_in.device).view(
                *([1] * (u_64.ndim - 2)), 2 * r_half, 2 * r_half
            )
            cap_inv = torch.linalg.inv(eye_2r + (v_64 @ u_64)).to(gemm_dt)

            u_t = u_64.to(gemm_dt).transpose(-2, -1)
            v_t = v_64.to(gemm_dt).transpose(-2, -1)
            ci_t = cap_inv.transpose(-2, -1)
            out_f = zf - 2.0 * (((zf @ v_t) @ ci_t) @ u_t)
            return out_f.reshape_as(zf_raw).to(h_in.dtype)

    def forward(
        self,
        h: torch.Tensor,
        action_id: Optional[torch.Tensor] = None,
        continuous_action: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        log_vol: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h_act = h
        discrete_vs: Optional[torch.Tensor] = None
        if action_id is not None:
            h_act, discrete_vs = self._apply_discrete_action(h_act, action_id)
        if continuous_action is not None:
            h_act = self._apply_continuous_action(h_act, continuous_action)

        if (self.per_object or self.cross_patch_interact) and self.state_mod is not None:
            if self.cross_patch_interact and h_act.ndim == 3 and self.interact_block is not None:
                bsz, n_tok, _ = h_act.shape
                dev = h_act.device
                if coords is None:
                    sec_coords = (
                        torch.arange(n_tok, device=dev, dtype=torch.int64)
                        .unsqueeze(0)
                        .expand(bsz, -1)
                    )
                else:
                    sec_coords = coords.to(device=dev)
                    if sec_coords.ndim == 1:
                        sec_coords = sec_coords.unsqueeze(0).expand(bsz, -1)
                    elif sec_coords.shape[0] == 1 and bsz > 1:
                        sec_coords = sec_coords.expand(bsz, *sec_coords.shape[1:])

                if log_vol is None:
                    sec_lv = torch.zeros((bsz, n_tok), device=dev, dtype=torch.float32)
                else:
                    sec_lv = log_vol.to(device=dev, dtype=torch.float32)
                    if sec_lv.ndim == 1:
                        sec_lv = sec_lv.unsqueeze(0).expand(bsz, -1)
                    elif sec_lv.shape[0] == 1 and bsz > 1:
                        sec_lv = sec_lv.expand(bsz, -1)

                if valid_mask is None:
                    sec_vm = torch.ones((bsz, n_tok), device=dev, dtype=torch.bool)
                    sec_vals = h_act
                else:
                    sec_vm = valid_mask.to(device=dev, dtype=torch.bool)
                    if sec_vm.ndim == 1:
                        sec_vm = sec_vm.unsqueeze(0).expand(bsz, -1)
                    elif sec_vm.shape[0] == 1 and bsz > 1:
                        sec_vm = sec_vm.expand(bsz, -1)
                    sec_vals = torch.where(
                        sec_vm.unsqueeze(-1), h_act, torch.zeros_like(h_act)
                    )
                    sec_lv = torch.where(sec_vm, sec_lv, torch.zeros_like(sec_lv))

                sec = Section(
                    values=sec_vals,
                    coords=sec_coords,
                    log_vol=sec_lv,
                    valid_mask=sec_vm,
                    is_uniform_valid=(log_vol is None) and (valid_mask is None),
                )
                ctx_sec = self.interact_block(sec, is_causal=False)
                acc_dt = scalar_accum_dtype(h_act.dtype)
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    delta_raw = F.linear(
                        ctx_sec.values.to(acc_dt), self.state_mod.weight.to(acc_dt)
                    ).reshape(bsz, n_tok, self.eff_reflections, self.d_model)
                    dv_pairs = delta_raw[..., 0::2, :] - delta_raw[..., 1::2, :]
                    if valid_mask is not None:
                        dv_pairs = torch.where(
                            sec_vm.unsqueeze(-1).unsqueeze(-1),
                            dv_pairs,
                            torch.zeros_like(dv_pairs),
                        )
                    assert self.interact_v_base is not None
                    vb_pairs = self.interact_v_base.to(acc_dt).view(
                        1, 1, self.num_pairs, self.d_model
                    ).expand(bsz, n_tok, self.num_pairs, self.d_model)
                return self.incremental_double_householder(
                    h_act, v_base=vb_pairs, delta_v=dv_pairs
                )

            if self.per_object and not self.cross_patch_interact:
                src_state = h if (discrete_vs is not None and continuous_action is None) else h_act
                delta_raw = F.linear(src_state, self.state_mod.weight.to(src_state.dtype)).reshape(
                    *h_act.shape[:-1], self.eff_reflections, self.d_model
                )
                dv_pairs = delta_raw[..., 0::2, :] - delta_raw[..., 1::2, :]
                if valid_mask is not None and h_act.ndim == 3:
                    vm_b = valid_mask.to(device=h_act.device, dtype=torch.bool)
                    if vm_b.ndim == 1:
                        vm_b = vm_b.unsqueeze(0).expand(h_act.shape[0], -1)
                    elif vm_b.shape[0] == 1 and h_act.shape[0] > 1:
                        vm_b = vm_b.expand(h_act.shape[0], -1)
                    dv_pairs = torch.where(
                        vm_b.unsqueeze(-1).unsqueeze(-1), dv_pairs, torch.zeros_like(dv_pairs)
                    )
                if discrete_vs is not None:
                    v_base_pairs = discrete_vs[..., 0::2, :].expand(
                        *h_act.shape[:-1], self.num_pairs, self.d_model
                    )
                elif self.cont_v_base is not None:
                    v_base_pairs = self.cont_v_base.view(
                        *([1] * (h_act.ndim - 1)), self.num_pairs, self.d_model
                    ).expand(*h_act.shape[:-1], self.num_pairs, self.d_model)
                else:
                    assert self.interact_v_base is not None
                    v_base_pairs = self.interact_v_base.view(
                        *([1] * (h_act.ndim - 1)), self.num_pairs, self.d_model
                    ).expand(*h_act.shape[:-1], self.num_pairs, self.d_model)
                return self.incremental_double_householder(
                    h_act, v_base=v_base_pairs.to(h_act.dtype), delta_v=dv_pairs.to(h_act.dtype)
                )

        return h_act

    @staticmethod
    def geodesic_sphere_step(h: torch.Tensor, v_tangent: torch.Tensor) -> torch.Tensor:
        """Exact `NaN`-free spherical exponential map on `S^{d-1}(||h||)` (`Ch12`)."""
        acc_dt = scalar_accum_dtype(h.dtype)
        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            hf = h.to(acc_dt)
            _, vp, _, h_sq = decompose_par_orth_2pass(hf, v_tangent.to(acc_dt))
            active_h = h_sq > 1e-24
            r_h = torch.where(active_h, h_sq, torch.ones_like(h_sq)).sqrt()
            v_sq = scalar_norm_sq(vp, dim=-1, keepdim=True)
            active_v = v_sq > 1e-24
            safe_v_norm = torch.where(active_v, v_sq, torch.ones_like(v_sq)).sqrt()
            theta = torch.where(active_v, safe_v_norm / r_h, torch.zeros_like(safe_v_norm))
            sinc_scale = torch.where(active_v, (torch.sin(theta) * r_h) / safe_v_norm, torch.ones_like(theta))
            out = torch.cos(theta) * hf + sinc_scale * vp
        return out.to(h.dtype)

    @staticmethod
    def geodesic_sphere_interpolate(
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        alpha: float = 0.5,
    ) -> torch.Tensor:
        """`atan2(||u_perp||, <u, v>)` spherical geodesic interpolation avoiding `acos(+-1)` `NaN` (`Ch12`)."""
        acc_dt = scalar_accum_dtype(h_a.dtype)
        t = float(alpha)
        with torch.amp.autocast(device_type=h_a.device.type, enabled=False):
            af = h_a.to(acc_dt)
            bf = h_b.to(acc_dt)
            ra = scalar_norm_sq(af, dim=-1, keepdim=True).clamp_min(1e-24).sqrt()
            rb = scalar_norm_sq(bf, dim=-1, keepdim=True).clamp_min(1e-24).sqrt()
            ua = safe_unit_normalize(af, dim=-1)
            ub = safe_unit_normalize(bf, dim=-1)
            _, ub_perp, dot_ab, _ = decompose_par_orth_2pass(ua, ub)
            perp_sq = scalar_norm_sq(ub_perp, dim=-1, keepdim=True)
            active_p = perp_sq > 1e-24
            safe_p_norm = torch.where(active_p, perp_sq, torch.ones_like(perp_sq)).sqrt()
            p_norm = torch.where(active_p, safe_p_norm, torch.zeros_like(safe_p_norm))
            theta = torch.atan2(p_norm, dot_ab)
            u_perp_dir = torch.where(active_p, ub_perp / safe_p_norm, torch.zeros_like(ub_perp))
            u_interp = torch.cos(t * theta) * ua + torch.sin(t * theta) * u_perp_dir
            r_interp = (1.0 - t) * ra + t * rb
        return (r_interp * u_interp).to(h_a.dtype)

    @staticmethod
    @torch.no_grad()
    def ortho_ema_update_(
        target_module: nn.Module,
        online_module: nn.Module,
        tau_ema: float = 0.99,
    ) -> None:
        """`OrthoEMA` target-encoder update with polar retraction strictly on Stiefel ports (`Ch12`)."""
        alpha = float(tau_ema)
        stiefel_single, stiefel_complex, _, _ = _collect_port_metadata(target_module)
        blended_map: dict[str, torch.Tensor] = {}
        tgt_params: dict[str, nn.Parameter] = {}
        for (name, p_tgt), (_, p_on) in zip(
            target_module.named_parameters(), online_module.named_parameters()
        ):
            tgt_params[name] = p_tgt
            blended_map[name] = alpha * p_tgt.to(torch.float32) + (1.0 - alpha) * p_on.to(torch.float32)

        if alpha < 1.0:
            for wr_name, (wi_name, p_steps) in stiefel_complex.items():
                if wr_name in blended_map and wi_name in blended_map:
                    wr_u, wi_u = complex_polar_retract_3d(
                        blended_map[wr_name], blended_map[wi_name], steps=p_steps
                    )
                    blended_map[wr_name] = wr_u
                    blended_map[wi_name] = wi_u
            for pname, (kind, p_steps) in stiefel_single.items():
                if pname not in blended_map:
                    continue
                if kind == "real_2d":
                    blended_map[pname] = dyadic_polar_retract_2d(
                        blended_map[pname], steps=p_steps, allow_svd_fallback=True
                    )
                elif kind == "real_3d":
                    blended_map[pname] = dyadic_polar_retract_3d(
                        blended_map[pname], steps=p_steps, allow_svd_fallback=True
                    )
                elif kind == "quaternion":
                    blended_map[pname] = quaternion_polar_retract(blended_map[pname], steps=p_steps)

        for name, p_tgt in tgt_params.items():
            if alpha < 1.0:
                p_tgt.copy_(blended_map[name].to(p_tgt.dtype))
        for mod in target_module.modules():
            if hasattr(mod, "invalidate_cache"):
                mod.invalidate_cache()


def _calibrated_spd_liouville(cov: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Evaluates `(1 / (2 r)) * (tr(U) - r - logdet(U))` on `U = (Cov + eps^2 I) / (1 + eps_sq) > 0` (`F4`)."""
    r_dim = cov.shape[-1]
    cov64 = to_fp64_solver(cov)
    eps_sq = float(eps) * float(eps)
    eye = fp64_solver_eye(r_dim, device=cov.device)
    if cov64.ndim == 3:
        eye = eye.unsqueeze(0)
    u_mat = (cov64 + eps_sq * eye) * (1.0 / (1.0 + eps_sq))
    _, logdet = torch.linalg.slogdet(u_mat)
    tr = torch.diagonal(u_mat, dim1=-2, dim2=-1).sum(dim=-1)
    return ((0.5 / float(r_dim)) * (tr - float(r_dim) - logdet).mean()).to(torch.float32)


def liouville_volume_guard(
    z: torch.Tensor,
    mode: str = "cycling_subspace",
    eps: float = 1e-4,
    subspace_dim: int = 32,
) -> torch.Tensor:
    """Dimension-averaged `Liouville` log-volume isotropy barrier (`F4`, `Ch12`, `Ch13B`).

    - `mode="cholesky"`: Uses exact Sylvester dual-Gram `(B, B)` identity when `B < d` (`O(B^2 d + B^3)`,
      zero `(d, d)` allocations) and primal `(d, d)` Cholesky when `B >= d`.
    - `mode="cycling_subspace"`: Evaluates **1** cross-block permuted + Hadamard-mixed `b x b` subspace
      block per call (`O(N b^2)` instead of all `d / b` blocks), catching cross-block collapse even on
      prime `d`.
    """
    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        zf = to_fp64_solver(z.reshape(-1, z.shape[-1]))
        n_samples, d_dim = zf.shape
        if n_samples < 2:
            return (scalar_norm_sq(zf) * 0.0).to(torch.float32)

        zc = zf - zf.mean(dim=0, keepdim=True)
        denom = float(max(1, n_samples - 1))

        if mode == "cholesky":
            if n_samples < d_dim:
                # Sylvester determinant identity: det(C + eps^2 I_d) == eps^{2(d-B)} det(G + eps^2 I_B)
                eps_sq = float(eps) * float(eps)
                gram_b = (zc @ zc.transpose(0, 1)) / denom  # (B, B), zero (d, d) allocation
                reg_b = gram_b + eps_sq * fp64_solver_eye(n_samples, device=zf.device)
                _, logdet_reg_b = torch.linalg.slogdet(reg_b)
                logdet_u = (
                    logdet_reg_b
                    + float(d_dim - n_samples) * math.log(eps_sq)
                    - float(d_dim) * math.log1p(eps_sq)
                )
                tr_c = scalar_norm_sq(zc) / denom
                tr_u = (tr_c + float(d_dim) * eps_sq) / (1.0 + eps_sq)
                return ((0.5 / float(d_dim)) * (tr_u - float(d_dim) - logdet_u)).to(torch.float32)

            cov = (zc.transpose(0, 1) @ zc) / denom
            return _calibrated_spd_liouville(cov, eps=eps)

        r_sub = min(d_dim, max(2, min(int(subspace_dim), max(2, n_samples // 2))))

        if mode == "cycling_subspace":
            # Random global column permutation + sign flip mixes arbitrary cross-block coordinates (including prime d)
            idx_sub = torch.randperm(d_dim, device=zf.device)[:r_sub]
            signs = torch.randint(0, 2, (1, r_sub), device=zf.device, dtype=zf.dtype) * 2.0 - 1.0
            z_sub = zc.index_select(1, idx_sub) * signs
            # Orthogonal 2x2 pairwise Givens/Hadamard butterfly on paired columns inside the single block
            n_pairs = r_sub // 2
            if n_pairs >= 1:
                inv_rt2 = 1.0 / math.sqrt(2.0)
                a_col = z_sub[:, :n_pairs]
                b_col = z_sub[:, n_pairs : 2 * n_pairs]
                mixed_pairs = torch.cat(((a_col + b_col) * inv_rt2, (a_col - b_col) * inv_rt2), dim=1)
                z_sub = (
                    mixed_pairs
                    if (2 * n_pairs == r_sub)
                    else torch.cat((mixed_pairs, z_sub[:, 2 * n_pairs :]), dim=1)
                )
            cov_single = (z_sub.transpose(0, 1) @ z_sub) / denom  # Single (r_sub, r_sub) block
            return _calibrated_spd_liouville(cov_single, eps=eps)

        if mode == "random_dual_gram":
            rand_mat = torch.randn(d_dim, r_sub, device=zf.device, dtype=zf.dtype)
            q_stiefel, _ = torch.linalg.qr(rand_mat, mode="reduced")
            y_sub = zc @ q_stiefel
            cov_sub = (y_sub.transpose(0, 1) @ y_sub) / denom
            return _calibrated_spd_liouville(cov_sub, eps=eps)

    raise ValueError(f"Unsupported liouville_volume_guard mode: {mode!r}")


def covariant_spherical_pi_steer(
    h: torch.Tensor,
    v_steer: torch.Tensor,
    alpha: float = 0.5,
    eps: float = 1e-10,
) -> torch.Tensor:
    """Scale-invariant norm-preserving spherical tangent activation steering (`Ch14B`)."""
    if alpha == 0.0:
        return h
    acc_dt = scalar_accum_dtype(h.dtype)
    hf = h.to(acc_dt)
    _, v_perp, _, h_sq = decompose_par_orth_2pass(hf, v_steer.to(acc_dt))
    v_sq = scalar_norm_sq(v_perp, dim=-1, keepdim=True)
    valid_steer = (h_sq > (eps * eps)) & (v_sq > (eps * eps))

    safe_v_sq = torch.where(valid_steer, v_sq, torch.ones_like(v_sq))
    scale_v = float(alpha) * torch.sqrt(h_sq / safe_v_sq)
    retract = 1.0 / math.sqrt(1.0 + float(alpha) * float(alpha))
    steered = retract * (hf + scale_v * v_perp)
    return torch.where(valid_steer, steered, hf).to(h.dtype)


def cauchy_redescending_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    tau: float = 4.0,
    ignore_index: int = -100,
    baseline_ce: float = 0.0,
) -> torch.Tensor:
    """Excess-deviance Lorentzian redescending cross-entropy (`Ch14B`).

    Preserves exact linear cross-entropy on unlearned clean classes (`CE <= c0`,
    `c0 = max(0, baseline_ce)`) with `C^1`-smooth unit gradient weight at `CE == c0`,
    while redescending corrupted outliers (`CE > c0`) via
    `c0 + (tau^2 / 2) log(1 + 2 * (CE - c0) / tau^2)` with weight `(1 + 2 * (CE - c0) / tau^2)^{-1} -> 0`.
    """
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).to(torch.float32),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    )
    valid_f = (targets.reshape(-1) != ignore_index).to(torch.float32)
    tau_sq = float(tau) * float(tau)
    c0 = max(0.0, float(baseline_ce))
    c0_t = torch.as_tensor(c0, dtype=ce.dtype, device=ce.device)
    base_part = torch.where(ce <= c0_t, ce, c0_t)
    excess = torch.where(ce > c0_t, ce - c0_t, torch.zeros_like(ce))
    robust = base_part + 0.5 * tau_sq * torch.log1p((2.0 * excess) / tau_sq)
    denom = valid_f.sum().clamp_min(1.0)
    return (robust * valid_f).sum() / denom


def cauchy_weiszfeld_robust_mean(
    vectors: torch.Tensor,
    tau: float = 1.0,
    iters: int = 8,
) -> torch.Tensor:
    """`O(d)`-equivariant Cauchy-Weiszfeld IRLS geometric aggregator with pairwise-`L2` medoid init (`Ch15`)."""
    if vectors.shape[0] == 0:
        raise ValueError("vectors must contain at least one element along dim 0.")
    if vectors.shape[0] == 1:
        return vectors[0].clone()
    acc_dt = scalar_accum_dtype(vectors.dtype)
    v_flat = vectors.to(acc_dt).reshape(vectors.shape[0], -1)  # (M, D)

    # Pairwise unsquared L2 medoid initialization resists up to <50% arbitrary 1e9 Byzantine outliers
    pairwise_l2 = torch.cdist(v_flat, v_flat, p=2.0)
    mu = v_flat[pairwise_l2.sum(dim=-1).argmin()].clone()

    tau_sq = max(1e-12, float(tau) * float(tau))
    disp = scalar_mean_sq(v_flat - mu.unsqueeze(0), dim=-1).median().clamp_min(1e-8)
    eff_tau_sq = tau_sq * disp
    inv_d = 1.0 / float(max(1, v_flat.shape[1]))

    for _ in range(iters):
        dist_sq = scalar_norm_sq(v_flat - mu.unsqueeze(0), dim=-1) * inv_d
        w = 1.0 / (1.0 + dist_sq / eff_tau_sq)
        mu = (w.unsqueeze(-1) * v_flat).sum(dim=0) / scalar_sum(w).clamp_min(1e-12)

    return mu.reshape(vectors.shape[1:]).to(vectors.dtype)


def compute_reference_anchored_epistemic_scores(
    student_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    """`ReLU(CE_student - CE_ref)` epistemic learnability filter canceling noisy-TV entropy (`Ch14B`)."""
    bsz_t = targets.shape
    v_sz = student_logits.shape[-1]
    ce_st = F.cross_entropy(student_logits.reshape(-1, v_sz).float(), targets.reshape(-1), reduction="none")
    ce_rf = F.cross_entropy(ref_logits.reshape(-1, v_sz).float(), targets.reshape(-1), reduction="none")
    return F.relu(ce_st - ce_rf).reshape(bsz_t)


def optimal_domain_data_mix_weights(
    domain_curvatures: torch.Tensor,
    target_weights: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Power-law thermodynamic domain mixing weights `w_m* propto (pi_m c_m)^{1/(1+alpha)}` (`Ch14B`).

    At `alpha=1.0`, recovers Cauchy-Schwarz `sqrt(c_m)` (`target_weights=None`) and `sqrt(pi_m c_m)`
    (`target_weights=pi`).
    """
    c = domain_curvatures.to(torch.float32).clamp_min(1e-12)
    exp = 1.0 / (1.0 + max(0.0, float(alpha)))
    if target_weights is None:
        raw = c.pow(exp)
        return raw / raw.sum().clamp_min(1e-12)
    pi = target_weights.to(torch.float32).clamp_min(1e-12)
    pi = pi / pi.sum().clamp_min(1e-12)
    raw = (pi * c).pow(exp)
    return raw / raw.sum().clamp_min(1e-12)


def gflownet_dag_balance_loss(
    log_pf: torch.Tensor,
    log_reward: torch.Tensor,
    log_pb: Optional[torch.Tensor] = None,
    in_degrees: Optional[torch.Tensor] = None,
    state_potentials: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-curl `VarGrad` Trajectory Balance + optional Detailed Balance `log F(s)` potential loss (`Ch16`)."""
    cdtype = scalar_accum_dtype(log_pf.dtype)
    pf = log_pf.to(cdtype)
    lrw = log_reward.to(cdtype)

    if log_pb is not None:
        pb = log_pb.to(cdtype)
    elif in_degrees is not None:
        pb = -torch.log(in_degrees.to(cdtype).clamp_min(1.0))
    else:
        pb = torch.zeros_like(pf)

    pf_traj = pf.sum(dim=-1) if pf.ndim == 2 else pf
    pb_traj = pb.sum(dim=-1) if pb.ndim == 2 else pb

    valid_mask = torch.isfinite(lrw)
    dead_mask = ~valid_mask
    valid_f = valid_mask.to(cdtype)
    dead_f = dead_mask.to(cdtype)
    has_valid = valid_f.sum() > 0.0
    has_dead = dead_f.sum() > 0.0

    lrw_safe = torch.where(valid_mask, lrw, torch.zeros_like(lrw))
    discrepancy = pf_traj - pb_traj - lrw_safe
    n_val = valid_f.sum().clamp_min(1.0)
    mean_disc = ((discrepancy * valid_f).sum() / n_val).detach()
    centered = torch.where(valid_mask, discrepancy - mean_disc, torch.zeros_like(discrepancy))
    tb_valid = 0.5 * (centered.pow(2) * valid_f).sum() / n_val
    tb_loss = torch.where(has_valid, tb_valid, pf_traj.sum() * 0.0)

    # Zero-reward dead-end / abort sink trajectories (log_reward == -inf): suppress forward flow sync-free
    safe_dead_pf = torch.where(dead_mask, pf_traj, torch.zeros_like(pf_traj)).clamp(max=20.0)
    dead_pen = (torch.exp(safe_dead_pf) * dead_f).sum() / dead_f.sum().clamp_min(1.0)
    tb_loss = tb_loss + torch.where(has_dead, dead_pen, pf_traj.sum() * 0.0)

    if state_potentials is not None and pf.ndim == 2:
        phi = state_potentials.to(cdtype)
        db_res = (phi[:, :-1] + pf) - (phi[:, 1:] + pb)
        row_valid = valid_f.unsqueeze(-1)
        denom_db = (row_valid.sum() * float(pf.shape[1])).clamp_min(1.0)
        db_term = 0.5 * (db_res.pow(2) * row_valid).sum() / denom_db
        tb_loss = tb_loss + torch.where(has_valid, db_term, db_res.sum() * 0.0)

    return tb_loss


def _svd_procrustes_fp64(cross: torch.Tensor) -> torch.Tensor:
    """Closed-form `FP64` orthogonal/unitary polar factor `U @ Vh` of `cross`."""
    mat = to_complex_fp64_solver(cross) if cross.is_complex() else to_fp64_solver(cross)
    u, _, vh = torch.linalg.svd(mat, full_matrices=False)
    return u @ vh


def _procrustes_orthogonal_64(target: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
    """Finds `R in O(m)` minimizing `||target - R @ source||_F` in `FP64`."""
    return _svd_procrustes_fp64(to_fp64_solver(target) @ to_fp64_solver(source).transpose(-2, -1))


def fit_stiefel_port_bridge(
    h_source: torch.Tensor,
    h_target: torch.Tensor,
) -> torch.Tensor:
    """Closed-form `FP64` Orthogonal Procrustes port bridge `T_AB = U V^T` mapping `h_A -> h_B` (`Ch15`)."""
    src = h_source.reshape(-1, h_source.shape[-1]).transpose(0, 1)
    tgt = h_target.reshape(-1, h_target.shape[-1]).transpose(0, 1)
    return _procrustes_orthogonal_64(tgt, src).to(h_source.dtype)


def _procrustes_unitary_64(
    cr: torch.Tensor,
    ci: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Finds `U = ur + i * ui in U(m)` minimizing `||target - U @ source||_F` in `FP64`."""
    c_mat = torch.complex(to_fp64_solver(cr), to_fp64_solver(ci))
    u_c, _, vh_c = torch.linalg.svd(c_mat, full_matrices=False)
    pol = u_c @ vh_c
    return pol.real, pol.imag


def _apply_complex_subband_right_adj_(
    port_up,
    ur_sub: torch.Tensor,
    ui_sub: torch.Tensor,
) -> None:
    """Right-multiplies `port_up` (`complex_band` or `complex_3gemm`) by `U_sub^H` without aliasing."""
    n_lcm, b_sub, _ = ur_sub.shape
    urt = to_fp64_solver(ur_sub).transpose(-2, -1)
    uit = -to_fp64_solver(ui_sub).transpose(-2, -1)
    if port_up.algebra == "complex_3gemm":
        out_p = port_up.w_real.shape[0]
        wr_v = to_fp64_solver(port_up.w_real.data).reshape(out_p, n_lcm, b_sub).permute(1, 0, 2)
        wi_v = to_fp64_solver(port_up.w_imag.data).reshape(out_p, n_lcm, b_sub).permute(1, 0, 2)
        new_wr = (wr_v @ urt - wi_v @ uit).permute(1, 0, 2).reshape_as(port_up.w_real)
        new_wi = (wr_v @ uit + wi_v @ urt).permute(1, 0, 2).reshape_as(port_up.w_imag)
    elif port_up.algebra == "complex_band":
        n_p, b_out_p, _ = port_up.w_real.shape
        k_p = n_lcm // n_p
        wr_v = (
            to_fp64_solver(port_up.w_real.data)
            .reshape(n_p, b_out_p, k_p, b_sub)
            .permute(0, 2, 1, 3)
            .reshape(n_lcm, b_out_p, b_sub)
        )
        wi_v = (
            to_fp64_solver(port_up.w_imag.data)
            .reshape(n_p, b_out_p, k_p, b_sub)
            .permute(0, 2, 1, 3)
            .reshape(n_lcm, b_out_p, b_sub)
        )
        new_wr = (
            (wr_v @ urt - wi_v @ uit)
            .reshape(n_p, k_p, b_out_p, b_sub)
            .permute(0, 2, 1, 3)
            .reshape_as(port_up.w_real)
        )
        new_wi = (
            (wr_v @ uit + wi_v @ urt)
            .reshape(n_p, k_p, b_out_p, b_sub)
            .permute(0, 2, 1, 3)
            .reshape_as(port_up.w_imag)
        )
    else:
        return
    port_up.w_real.copy_(new_wr.to(port_up.w_real.dtype))
    port_up.w_imag.copy_(new_wi.to(port_up.w_imag.dtype))
    port_up.invalidate_cache()


def _greedy_assign_perm(sim: torch.Tensor, sort_rows: bool = True) -> torch.Tensor:
    """On-device greedy bipartite assignment with zero `.cpu()` or `.tolist()` host syncs."""
    m_dim = sim.shape[0]
    dev = sim.device
    perm = torch.zeros(m_dim, dtype=torch.int64, device=dev)
    used = torch.zeros(m_dim, dtype=torch.bool, device=dev)
    neg_inf = torch.tensor(-1e30, dtype=sim.dtype, device=dev)
    true_t = torch.tensor(True, dtype=torch.bool, device=dev)
    row_order = sim.amax(dim=1).argsort(descending=True) if sort_rows else torch.arange(m_dim, device=dev)
    for k in range(m_dim):
        i_idx = row_order[k : k + 1]
        sim_row = sim.index_select(0, i_idx).squeeze(0)
        j_idx = torch.where(used, neg_inf, sim_row).argmax().unsqueeze(0)
        used.scatter_(0, j_idx, true_t.unsqueeze(0))
        perm.scatter_(0, i_idx, j_idx)
    return perm


def _match_signed_permutation(
    w_up_ref: torch.Tensor,
    w_down_ref: torch.Tensor,
    w_up_wrk: torch.Tensor,
    w_down_wrk: torch.Tensor,
    w_gate_ref: Optional[torch.Tensor] = None,
    w_gate_wrk: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hyperoctahedral `Z_2 wr S_{d_ff}` FFN channel matcher preserving mixed-parity gate sign (`Ch14B`)."""
    ud_ref = F.normalize(
        torch.cat((to_fp64_solver(w_up_ref), to_fp64_solver(w_down_ref).transpose(0, 1)), dim=1),
        dim=1,
        eps=1e-12,
    )
    ud_wrk = F.normalize(
        torch.cat((to_fp64_solver(w_up_wrk), to_fp64_solver(w_down_wrk).transpose(0, 1)), dim=1),
        dim=1,
        eps=1e-12,
    )
    sim_odd = ud_ref @ ud_wrk.transpose(0, 1)
    total_sim = sim_odd.abs()

    if w_gate_ref is not None and w_gate_wrk is not None:
        g_ref = F.normalize(to_fp64_solver(w_gate_ref), dim=1, eps=1e-12)
        g_wrk = F.normalize(to_fp64_solver(w_gate_wrk), dim=1, eps=1e-12)
        # Signed similarity (no .abs()) because bounded_mixed_parity_glu is NOT pure-even in g
        gate_signed_sim = 0.5 * (1.0 + (g_ref @ g_wrk.transpose(0, 1)))
        total_sim = 0.5 * total_sim + 0.5 * gate_signed_sim

    perm = _greedy_assign_perm(total_sim, sort_rows=True)
    matched_odd = sim_odd.gather(1, perm.unsqueeze(1)).squeeze(1)
    signs = torch.where(matched_odd >= 0.0, 1.0, -1.0).to(dtype=w_up_ref.dtype)
    return perm, signs


def _align_port_pair_quaternion_(
    port_in_w,
    port_in_a,
    ports_out_w: Sequence,
) -> None:
    """Aligns coupled quaternion bottleneck `q_weight` `(out_q, in_q, 4)` via `Sp(out_q)` Procrustes."""
    qw = quaternion_to_real_block4(to_fp64_solver(port_in_w.q_weight.data))
    qa = quaternion_to_real_block4(to_fp64_solver(port_in_a.q_weight.data))
    # Quaternionic Procrustes in Sp(out_q): project Euclidean cross-covariance onto quaternion block4
    cross = qa @ qw.transpose(0, 1)
    from conserver.orthogonal_retraction import real_block4_to_quaternion

    # Average over the 4 quaternion basis columns for exact Sp(out_q) orthogonal projection
    out_q = port_in_w.q_weight.shape[0]
    blk = cross.reshape(out_q, 4, out_q, 4).movedim(-3, -2)
    a0 = 0.25 * (blk[..., 0, 0] + blk[..., 1, 1] + blk[..., 2, 2] + blk[..., 3, 3])
    a1 = 0.25 * (blk[..., 1, 0] - blk[..., 0, 1] + blk[..., 3, 2] - blk[..., 2, 3])
    a2 = 0.25 * (blk[..., 2, 0] - blk[..., 3, 1] - blk[..., 0, 2] + blk[..., 1, 3])
    a3 = 0.25 * (blk[..., 3, 0] + blk[..., 2, 1] - blk[..., 1, 2] - blk[..., 0, 3])
    q_proj = quaternion_polar_retract(torch.stack((a0, a1, a2, a3), dim=-1), steps=12)
    r4 = quaternion_to_real_block4(q_proj)
    eye_4q = fp64_solver_eye(4 * out_q, device=r4.device)
    gram_err = (r4 @ r4.transpose(0, 1) - eye_4q).abs().amax()
    eye_q = fp64_solver_eye(out_q, device=a0.device)
    q_proj_reg = quaternion_polar_retract(
        torch.stack((a0 + 1e-4 * eye_q, a1, a2, a3), dim=-1), steps=12
    )
    r4_reg = quaternion_to_real_block4(q_proj_reg)
    r4 = torch.where(gram_err > 1e-12, r4_reg, r4)
    port_in_w.q_weight.copy_(real_block4_to_quaternion(r4 @ qw).to(port_in_w.q_weight.dtype))
    port_in_w.invalidate_cache()
    for p_out in ports_out_w:
        if p_out is not None and getattr(p_out, "algebra", None) == "quaternion":
            q_out = quaternion_to_real_block4(to_fp64_solver(p_out.q_weight.data))
            p_out.q_weight.copy_(
                real_block4_to_quaternion(q_out @ r4.transpose(0, 1)).to(p_out.q_weight.dtype)
            )
            p_out.invalidate_cache()


@torch.no_grad()
def align_worker_coupled_ports_(
    worker_model: nn.Module,
    anchor_model: nn.Module,
    calib_sec: Optional[Section] = None,
) -> dict[str, float]:
    """Bi-orthogonal `Gauge-DiLoCo` & Wreath MoE worker-to-anchor port alignment (`Ch14B`, `Ch15`)."""
    from conserver.ffn_moe_and_block import ConserverBlock

    _ = calib_sec
    aligned_blocks = 0
    for blk_w, blk_a in zip(
        [m for m in worker_model.modules() if isinstance(m, ConserverBlock)],
        [m for m in anchor_model.modules() if isinstance(m, ConserverBlock)],
    ):
        aligned_blocks += 1
        alg_kv = blk_w.attn.kv_down_nope.algebra
        k_up_rot_w = getattr(blk_w.attn, "k_up_rot", None)
        k_up_rot_a = getattr(blk_a.attn, "k_up_rot", None)
        if alg_kv == "real" and blk_a.attn.kv_down_nope.algebra == "real":
            wd_w = blk_w.attn.kv_down_nope.weight.data
            wd_a = blk_a.attn.kv_down_nope.weight.data
            if (
                k_up_rot_w is not None
                and k_up_rot_a is not None
                and k_up_rot_w.algebra == "complex_band"
                and k_up_rot_a.algebra == "complex_band"
            ):
                nb, _, b_kv = k_up_rot_w.w_real.shape
                rot_kv_dim = 2 * nb * b_kv
                wd_w_rot = to_fp64_solver(wd_w[:rot_kv_dim]).reshape(nb, b_kv, 2, -1)
                wd_a_rot = to_fp64_solver(wd_a[:rot_kv_dim]).reshape(nb, b_kv, 2, -1)
                wr_d_w, wi_d_w = wd_w_rot[:, :, 0, :], wd_w_rot[:, :, 1, :]
                wr_d_a, wi_d_a = wd_a_rot[:, :, 0, :], wd_a_rot[:, :, 1, :]
                cr = wr_d_a @ wr_d_w.transpose(-2, -1) + wi_d_a @ wi_d_w.transpose(-2, -1)
                ci = wi_d_a @ wr_d_w.transpose(-2, -1) - wr_d_a @ wi_d_w.transpose(-2, -1)
                ur, ui = _procrustes_unitary_64(cr, ci)
                r_kv64 = fp64_solver_eye(wd_w.shape[0], device=wd_w.device)
                for b_i in range(nb):
                    r0 = torch.stack((ur[b_i], -ui[b_i]), dim=-1)
                    r1 = torch.stack((ui[b_i], ur[b_i]), dim=-1)
                    blk_2x2 = torch.stack((r0, r1), dim=-2).movedim(-3, -2).reshape(2 * b_kv, 2 * b_kv)
                    s0, s1 = 2 * b_i * b_kv, 2 * (b_i + 1) * b_kv
                    r_kv64[s0:s1, s0:s1] = blk_2x2
                if rot_kv_dim < wd_w.shape[0]:
                    r_kv64[rot_kv_dim:, rot_kv_dim:] = _procrustes_orthogonal_64(
                        wd_a[rot_kv_dim:], wd_w[rot_kv_dim:]
                    )
                _apply_complex_subband_right_adj_(k_up_rot_w, ur, ui)
            elif k_up_rot_w is None:
                r_kv64 = _procrustes_orthogonal_64(wd_a, wd_w)
            else:
                r_kv64 = None
            if r_kv64 is not None:
                blk_w.attn.kv_down_nope.weight.copy_(
                    (r_kv64 @ to_fp64_solver(wd_w)).to(wd_w.dtype)
                )
                blk_w.attn.kv_down_nope.invalidate_cache()
                r_kv64_t = r_kv64.transpose(0, 1)
                if blk_w.attn.k_up_nope is not None and blk_w.attn.k_up_nope.algebra == "real":
                    kw = blk_w.attn.k_up_nope.weight.data
                    blk_w.attn.k_up_nope.weight.copy_(
                        (to_fp64_solver(kw) @ r_kv64_t).to(kw.dtype)
                    )
                    blk_w.attn.k_up_nope.invalidate_cache()
                if blk_w.attn.v_up.algebra == "real":
                    vw_d = blk_w.attn.v_up.weight.data
                    blk_w.attn.v_up.weight.copy_(
                        (to_fp64_solver(vw_d) @ r_kv64_t).to(vw_d.dtype)
                    )
                    blk_w.attn.v_up.invalidate_cache()
        elif alg_kv == "quaternion" and blk_a.attn.kv_down_nope.algebra == "quaternion":
            if k_up_rot_w is None:
                _align_port_pair_quaternion_(
                    blk_w.attn.kv_down_nope,
                    blk_a.attn.kv_down_nope,
                    [blk_w.attn.k_up_nope, blk_w.attn.v_up],
                )
            elif (
                k_up_rot_w.algebra == "complex_band"
                and k_up_rot_w.in_features == blk_w.attn.kv_down_nope.out_features
            ):
                from conserver.orthogonal_retraction import real_block4_to_quaternion

                out_q = blk_w.attn.kv_down_nope.q_weight.shape[0]
                nb = k_up_rot_w.n_bands
                qw = quaternion_to_real_block4(
                    to_fp64_solver(blk_w.attn.kv_down_nope.q_weight.data)
                )
                qa = quaternion_to_real_block4(
                    to_fp64_solver(blk_a.attn.kv_down_nope.q_weight.data)
                )
                if out_q % nb == 0:
                    q_sub = out_q // nb
                    qw_b = qw.reshape(nb, q_sub, 4, -1)
                    qa_b = qa.reshape(nb, q_sub, 4, -1)
                    cb = torch.einsum("npkc,nqjc->npqkj", qa_b, qw_b)
                    cr = 0.25 * (cb[..., 0, 0] + cb[..., 1, 1] + cb[..., 2, 2] + cb[..., 3, 3])
                    ci = 0.25 * (cb[..., 1, 0] - cb[..., 0, 1] + cb[..., 3, 2] - cb[..., 2, 3])
                    ur, ui = _procrustes_unitary_64(cr, ci)
                    q_u = fp64_solver_zeros(out_q, out_q, 4, device=qw.device)
                    for b_i in range(nb):
                        s0, s1 = b_i * q_sub, (b_i + 1) * q_sub
                        q_u[s0:s1, s0:s1, 0] = ur[b_i]
                        q_u[s0:s1, s0:s1, 1] = ui[b_i]
                    eye2 = fp64_solver_eye(2, device=qw.device).view(1, 1, 2, 1, 2)
                    ur_rot = (ur.unsqueeze(2).unsqueeze(4) * eye2).reshape(nb, 2 * q_sub, 2 * q_sub)
                    ui_rot = (ui.unsqueeze(2).unsqueeze(4) * eye2).reshape(nb, 2 * q_sub, 2 * q_sub)
                elif nb == 2 * out_q:
                    qw_b = qw.reshape(out_q, 1, 4, -1)
                    qa_b = qa.reshape(out_q, 1, 4, -1)
                    cb = torch.einsum("npkc,nqjc->npqkj", qa_b, qw_b)
                    cr = 0.25 * (cb[..., 0, 0] + cb[..., 1, 1] + cb[..., 2, 2] + cb[..., 3, 3])
                    ci = 0.25 * (cb[..., 1, 0] - cb[..., 0, 1] + cb[..., 3, 2] - cb[..., 2, 3])
                    ur, ui = _procrustes_unitary_64(cr, ci)
                    q_u = fp64_solver_zeros(out_q, out_q, 4, device=qw.device)
                    idx_q = torch.arange(out_q, device=qw.device)
                    q_u[idx_q, idx_q, 0] = ur[:, 0, 0]
                    q_u[idx_q, idx_q, 1] = ui[:, 0, 0]
                    ur_rot = ur[:, 0, 0].repeat_interleave(2).view(nb, 1, 1)
                    ui_rot = ui[:, 0, 0].repeat_interleave(2).view(nb, 1, 1)
                else:
                    q_u = None
                    ur_rot = ui_rot = None
                if q_u is not None and ur_rot is not None and ui_rot is not None:
                    r4 = quaternion_to_real_block4(q_u)
                    blk_w.attn.kv_down_nope.q_weight.copy_(
                        real_block4_to_quaternion(r4 @ qw).to(
                            blk_w.attn.kv_down_nope.q_weight.dtype
                        )
                    )
                    blk_w.attn.kv_down_nope.invalidate_cache()
                    for p_out in (blk_w.attn.k_up_nope, blk_w.attn.v_up):
                        if p_out is not None and getattr(p_out, "algebra", None) == "quaternion":
                            q_out = quaternion_to_real_block4(to_fp64_solver(p_out.q_weight.data))
                            p_out.q_weight.copy_(
                                real_block4_to_quaternion(q_out @ r4.transpose(0, 1)).to(
                                    p_out.q_weight.dtype
                                )
                            )
                            p_out.invalidate_cache()
                    _apply_complex_subband_right_adj_(k_up_rot_w, ur_rot, ui_rot)
        elif alg_kv in ("complex_band", "complex_3gemm") and blk_a.attn.kv_down_nope.algebra == alg_kv:
            wr_w, wi_w = blk_w.attn.kv_down_nope.w_real.data, blk_w.attn.kv_down_nope.w_imag.data
            wr_a, wi_a = blk_a.attn.kv_down_nope.w_real.data, blk_a.attn.kv_down_nope.w_imag.data
            kv_pairs = blk_w.attn.kv_down_nope.out_features // 2
            band_counts = [blk_w.attn.kv_down_nope.n_bands, blk_w.attn.v_up.n_bands]
            if blk_w.attn.k_up_nope is not None:
                band_counts.append(blk_w.attn.k_up_nope.n_bands)
            if k_up_rot_w is not None:
                band_counts.append(k_up_rot_w.n_bands)
            n_lcm = 1
            for bc in band_counts:
                n_lcm = math.lcm(n_lcm, max(1, int(bc)))

            ports_compatible = (
                wr_w.shape == wr_a.shape
                and kv_pairs > 0
                and (kv_pairs % n_lcm == 0)
                and (
                    k_up_rot_w is None
                    or (
                        k_up_rot_w.algebra in ("complex_band", "complex_3gemm")
                        and k_up_rot_w.in_features == 2 * kv_pairs
                    )
                )
                and (
                    blk_w.attn.k_up_nope is None
                    or blk_w.attn.k_up_nope.algebra in ("complex_band", "complex_3gemm")
                )
                and blk_w.attn.v_up.algebra in ("complex_band", "complex_3gemm")
            )
            if ports_compatible:
                b_sub = kv_pairs // n_lcm
                wr_w_sub = to_fp64_solver(wr_w).reshape(n_lcm, b_sub, -1)
                wi_w_sub = to_fp64_solver(wi_w).reshape(n_lcm, b_sub, -1)
                wr_a_sub = to_fp64_solver(wr_a).reshape(n_lcm, b_sub, -1)
                wi_a_sub = to_fp64_solver(wi_a).reshape(n_lcm, b_sub, -1)
                cr = wr_a_sub @ wr_w_sub.transpose(-2, -1) + wi_a_sub @ wi_w_sub.transpose(-2, -1)
                ci = wi_a_sub @ wr_w_sub.transpose(-2, -1) - wr_a_sub @ wi_w_sub.transpose(-2, -1)
                ur, ui = _procrustes_unitary_64(cr, ci)
                new_wr_d = (ur @ wr_w_sub - ui @ wi_w_sub).reshape_as(wr_w)
                new_wi_d = (ur @ wi_w_sub + ui @ wr_w_sub).reshape_as(wi_w)
                blk_w.attn.kv_down_nope.w_real.copy_(new_wr_d.to(wr_w.dtype))
                blk_w.attn.kv_down_nope.w_imag.copy_(new_wi_d.to(wi_w.dtype))
                blk_w.attn.kv_down_nope.invalidate_cache()
                for p_up in (blk_w.attn.k_up_nope, k_up_rot_w, blk_w.attn.v_up):
                    if p_up is not None:
                        _apply_complex_subband_right_adj_(p_up, ur, ui)

        # 2. Align per-head V/O gauge on real ports
        if (
            blk_w.attn.v_up.algebra == "real"
            and blk_a.attn.v_up.algebra == "real"
            and blk_w.attn.o_proj.algebra == "real"
            and blk_a.attn.o_proj.algebra == "real"
            and not blk_w.attn.o_proj.hadamard_in
        ):
            nh = blk_w.attn.n_heads
            dh = blk_w.attn.head_dim
            vw = blk_w.attn.v_up.weight.data.reshape(nh, dh, -1)
            va = blk_a.attn.v_up.weight.data.reshape(nh, dh, -1)
            ow = blk_w.attn.o_proj.weight.data.reshape(-1, nh, dh)
            oa = blk_a.attn.o_proj.weight.data.reshape(-1, nh, dh)
            cross_all = torch.bmm(
                to_fp64_solver(va), to_fp64_solver(vw).transpose(1, 2)
            ) + torch.bmm(
                to_fp64_solver(oa.permute(1, 2, 0)), to_fp64_solver(ow.permute(1, 0, 2))
            )
            uh, _, vhh = torch.linalg.svd(cross_all, full_matrices=False)
            rh = torch.bmm(uh, vhh)
            vw.copy_(torch.bmm(rh, to_fp64_solver(vw)).to(vw.dtype))
            ow.copy_(
                torch.bmm(to_fp64_solver(ow.permute(1, 0, 2)), rh.transpose(1, 2))
                .permute(1, 0, 2)
                .to(ow.dtype)
            )
            blk_w.attn.v_up.invalidate_cache()
            blk_w.attn.o_proj.invalidate_cache()

        # 3. Align dense FFN or Wreath Sparse MoE experts (zero .cpu() syncs)
        if (
            blk_w.ffn.num_experts == 1
            and blk_a.ffn.num_experts == 1
            and blk_w.ffn.w_up.algebra == "real"
            and blk_a.ffn.w_up.algebra == "real"
            and blk_w.ffn.w_down.hadamard_in == blk_a.ffn.w_down.hadamard_in
        ):
            b_ff = blk_w.ffn.w_down.hadamard_block_size
            use_had_down = blk_w.ffn.w_down.hadamard_in and b_ff >= 2
            down_a_unrot = (
                fast_block_walsh_hadamard(
                    to_fp64_solver(blk_a.ffn.w_down.weight.data), block_size=b_ff
                )
                if use_had_down
                else blk_a.ffn.w_down.weight.data
            )
            down_w_unrot = (
                fast_block_walsh_hadamard(
                    to_fp64_solver(blk_w.ffn.w_down.weight.data), block_size=b_ff
                )
                if use_had_down
                else blk_w.ffn.w_down.weight.data
            )
            perm, signs = _match_signed_permutation(
                blk_a.ffn.w_up.weight.data,
                down_a_unrot,
                blk_w.ffn.w_up.weight.data,
                down_w_unrot,
                blk_a.ffn.w_gate.weight.data,
                blk_w.ffn.w_gate.weight.data,
            )
            blk_w.ffn.w_gate.weight.copy_(blk_w.ffn.w_gate.weight.data.index_select(0, perm))
            blk_w.ffn.w_up.weight.copy_(
                blk_w.ffn.w_up.weight.data.index_select(0, perm) * signs.unsqueeze(1)
            )
            if use_had_down:
                down_w_aligned = down_w_unrot.index_select(1, perm) * to_fp64_solver(signs).unsqueeze(0)
                blk_w.ffn.w_down.weight.copy_(
                    fast_block_walsh_hadamard(down_w_aligned, block_size=b_ff).to(
                        blk_w.ffn.w_down.weight.dtype
                    )
                )
            else:
                blk_w.ffn.w_down.weight.copy_(
                    blk_w.ffn.w_down.weight.data.index_select(1, perm) * signs.unsqueeze(0)
                )
            blk_w.ffn.w_gate.invalidate_cache()
            blk_w.ffn.w_up.invalidate_cache()
            blk_w.ffn.w_down.invalidate_cache()
        elif blk_w.ffn.num_experts > 1:
            n_exp = blk_w.ffn.num_experts
            b_ff_moe = blk_w.ffn.hadamard_block_ff
            use_had_moe = (
                blk_w.ffn.hadamard_in
                and blk_a.ffn.hadamard_in
                and b_ff_moe >= 2
            )
            down_a_unrot_all = (
                fast_block_walsh_hadamard(
                    to_fp64_solver(blk_a.ffn.moe_down.data), block_size=b_ff_moe
                )
                if use_had_moe
                else to_fp64_solver(blk_a.ffn.moe_down.data)
            )
            down_w_unrot_all = (
                fast_block_walsh_hadamard(
                    to_fp64_solver(blk_w.ffn.moe_down.data), block_size=b_ff_moe
                )
                if use_had_moe
                else to_fp64_solver(blk_w.ffn.moe_down.data)
            )
            rw_a = F.normalize(to_fp64_solver(blk_a.ffn.router.weight.data), dim=1, eps=1e-12)
            rw_w = F.normalize(to_fp64_solver(blk_w.ffn.router.weight.data), dim=1, eps=1e-12)
            op_a = F.normalize(
                torch.bmm(down_a_unrot_all, to_fp64_solver(blk_a.ffn.moe_up.data)).reshape(
                    n_exp, -1
                ),
                dim=1,
                eps=1e-12,
            )
            op_w = F.normalize(
                torch.bmm(down_w_unrot_all, to_fp64_solver(blk_w.ffn.moe_up.data)).reshape(
                    n_exp, -1
                ),
                dim=1,
                eps=1e-12,
            )
            exp_sim = (rw_a @ rw_w.transpose(0, 1)) + (op_a @ op_w.transpose(0, 1))
            exp_perm = _greedy_assign_perm(exp_sim, sort_rows=True)

            blk_w.ffn.router.weight.copy_(blk_w.ffn.router.weight.data.index_select(0, exp_perm))
            blk_w.ffn.router.invalidate_cache()
            blk_w.ffn.expert_bias.copy_(blk_w.ffn.expert_bias.index_select(0, exp_perm))
            blk_w.ffn.moe_gate.copy_(blk_w.ffn.moe_gate.data.index_select(0, exp_perm))
            blk_w.ffn.moe_up.copy_(blk_w.ffn.moe_up.data.index_select(0, exp_perm))
            blk_w.ffn.moe_down.copy_(blk_w.ffn.moe_down.data.index_select(0, exp_perm))
            blk_w.ffn.moe_gain.copy_(blk_w.ffn.moe_gain.data.index_select(0, exp_perm))
            down_w_unrot_all = down_w_unrot_all.index_select(0, exp_perm)

            for e_idx in range(n_exp):
                down_a_unrot = down_a_unrot_all[e_idx]
                down_w_unrot = down_w_unrot_all[e_idx]
                perm, signs = _match_signed_permutation(
                    blk_a.ffn.moe_up[e_idx],
                    down_a_unrot,
                    blk_w.ffn.moe_up[e_idx],
                    down_w_unrot,
                    blk_a.ffn.moe_gate[e_idx],
                    blk_w.ffn.moe_gate[e_idx],
                )
                blk_w.ffn.moe_gate[e_idx].copy_(blk_w.ffn.moe_gate[e_idx].index_select(0, perm))
                blk_w.ffn.moe_up[e_idx].copy_(
                    blk_w.ffn.moe_up[e_idx].index_select(0, perm) * signs.unsqueeze(1)
                )
                if use_had_moe:
                    down_w_aligned = (
                        down_w_unrot.index_select(1, perm) * to_fp64_solver(signs).unsqueeze(0)
                    )
                    blk_w.ffn.moe_down[e_idx].copy_(
                        fast_block_walsh_hadamard(down_w_aligned, block_size=b_ff_moe).to(
                            blk_w.ffn.moe_down.dtype
                        )
                    )
                else:
                    blk_w.ffn.moe_down[e_idx].copy_(
                        blk_w.ffn.moe_down[e_idx].index_select(1, perm) * signs.unsqueeze(0)
                    )

    return {"aligned_blocks": float(aligned_blocks)}


def _orthogonal_real_schur_power_64(r_orth: torch.Tensor, alpha: float) -> torch.Tensor:
    """Computes `SO(d)` real-Schur geodesic power `R^alpha` with `O(d) \\ SO(d)` coset handling (`Ch15`).

    On `SO(d)` (`det(R) == +1`), computes the exact Lie-group geodesic `exp(alpha * log(R))` by
    pairing repeated antipodal `-1` eigenvalues into planar `theta = pi` rotation blocks in `SO(2)`
    and resolving supplementary interior angles (`theta` vs `pi - theta`) via hemisphere-split
    commuting Hermitian diagonalization. Because `O(d) = SO(d) uplus O^-(d)` is disconnected, an
    unpaired `-1` eigenvalue (`det(R) == -1`, `m_neg % 2 == 1`) has no real logarithm in `so(d)`
    and selects the nearest orthogonal coset (`+1` for `alpha < 0.5`, `-1` for `alpha >= 0.5`) on
    the 1D reflection axis while geodesically interpolating the `(d - 1)`-dimensional `SO(d - 1)` subspace.
    """
    t = float(alpha)
    d = r_orth.shape[0]
    if t <= 0.0:
        return fp64_solver_eye(d, device=r_orth.device)
    if t >= 1.0:
        return r_orth.clone()

    # Decompose into commuting symmetric S = (R + R^T)/2 and skew K = (R - R^T)/2
    sym = 0.5 * (r_orth + r_orth.transpose(0, 1))
    skew = 0.5 * (r_orth - r_orth.transpose(0, 1))
    cos_vals, q_sym = torch.linalg.eigh(sym)  # sorted ascending: -1 first, +1 last

    neg_mask = cos_vals <= (-1.0 + 1e-12)
    pos_mask = cos_vals >= (1.0 - 1e-12)
    int_mask = (~neg_mask) & (~pos_mask)

    r_pow = fp64_solver_zeros(d, d, device=r_orth.device)

    # 1. Near-+1 eigenspace (|theta| <= 1.4e-6): 2nd-order Lie exponential I + t K + 0.5 t^2 K^2 (O(theta^3) < 1e-17)
    if bool(pos_mask.any()):
        q_pos = q_sym[:, pos_mask]
        k_pos = q_pos.transpose(0, 1) @ skew @ q_pos
        k_pos = 0.5 * (k_pos - k_pos.transpose(0, 1))
        eye_p = fp64_solver_eye(q_pos.shape[1], device=r_orth.device)
        r_pos_pow = eye_p + t * k_pos + (0.5 * t * t) * (k_pos @ k_pos)
        r_pow = r_pow + (q_pos @ r_pos_pow @ q_pos.transpose(0, 1))

    # 2. Antipodal -1 eigenspace (theta = pi): pair into real 2x2 planar SO(2) rotations by alpha * pi
    if bool(neg_mask.any()):
        q_neg = q_sym[:, neg_mask]
        m_neg = q_neg.shape[1]
        n_pairs = m_neg // 2
        c_pi = math.cos(t * math.pi)
        s_pi = math.sin(t * math.pi)
        for p_i in range(n_pairs):
            u1 = q_neg[:, 2 * p_i : 2 * p_i + 1]
            u2 = q_neg[:, 2 * p_i + 1 : 2 * p_i + 2]
            r_pow = r_pow + c_pi * (u1 @ u1.transpose(0, 1) + u2 @ u2.transpose(0, 1)) + s_pi * (
                u2 @ u1.transpose(0, 1) - u1 @ u2.transpose(0, 1)
            )
        if m_neg % 2 == 1:
            # Disconnected reflection coset O(d) \ SO(d): nearest-coset sign (+1 for t < 0.5, -1 for t >= 0.5)
            u_last = q_neg[:, -1:]
            sign_ref = -1.0 if t >= 0.5 else 1.0
            r_pow = r_pow + sign_ref * (u_last @ u_last.transpose(0, 1))

    # 3. Interior (-1, +1) rotation subspace: split upper (sin > 0) and lower (sin < 0) semicircles first,
    #    then diagonalize cos(theta) within each semicircle so supplementary angles theta & pi - theta never mix
    if bool(int_mask.any()):
        q_int = q_sym[:, int_mask]
        r_int = q_int.transpose(0, 1) @ r_orth @ q_int
        k_int = q_int.transpose(0, 1) @ skew @ q_int
        c_int = to_complex_fp64_solver(torch.diag(cos_vals[int_mask]))
        s_herm = torch.complex(torch.zeros_like(k_int), -k_int)
        sin_eigs, w_sin = torch.linalg.eigh(s_herm)
        v_cols = []
        for hemi_mask in (sin_eigs > 0.0, sin_eigs <= 0.0):
            if bool(hemi_mask.any()):
                w_h = w_sin[:, hemi_mask]
                c_h = w_h.conj().transpose(0, 1) @ c_int @ w_h
                c_h = 0.5 * (c_h + c_h.conj().transpose(0, 1))
                _, u_h = torch.linalg.eigh(c_h)
                v_cols.append(w_h @ u_h)
        v_unit = torch.cat(v_cols, dim=1)
        r_int_c = torch.complex(r_int, torch.zeros_like(r_int))
        rayleigh = (v_unit.conj() * (r_int_c @ v_unit)).sum(dim=0)
        angles = torch.atan2(rayleigh.imag, rayleigh.real)
        pow_eigs = torch.polar(torch.ones_like(angles), t * angles)
        r_int_pow = ((v_unit * pow_eigs.unsqueeze(0)) @ v_unit.conj().transpose(0, 1)).real
        r_pow = r_pow + (q_int @ r_int_pow @ q_int.transpose(0, 1))

    return r_pow


def _geodesic_stiefel_interp_64(
    w_a: torch.Tensor,
    w_b: torch.Tensor,
    alpha: float,
    left_polar: bool = False,
) -> torch.Tensor:
    """`FP64` polar-geodesic matrix interpolation removing chordal `WiSE-FT` shrinkage (`Ch15`).

    Uses exact `SO(d)` real-Schur geodesics on square ports with port-orientation polar
    factorization (`W = H_L Q` when `left_polar=True` for write-down ports whose left output
    space is the shared residual highway; `W = Q H_R` when `left_polar=False` for read-in ports)
    and retracted Stiefel interpolation on rectangular ports.
    """
    t = float(alpha)
    if t <= 0.0:
        return w_a.clone()
    if t >= 1.0:
        return w_b.clone()

    a64 = to_fp64_solver(w_a)
    b64 = to_fp64_solver(w_b)

    ua, sa, vha = torch.linalg.svd(a64, full_matrices=False)
    ub, sb, vhb = torch.linalg.svd(b64, full_matrices=False)
    qa = ua @ vha
    qb = ub @ vhb

    if a64.shape[0] == a64.shape[1]:
        if left_polar:
            r_rel_l = qb @ qa.transpose(0, 1)
            if float(torch.linalg.det(r_rel_l).cpu()) < 0.0:
                if float(sb[-1].cpu()) <= 1e-12:
                    ub = ub.clone()
                    ub[:, -1] = -ub[:, -1]
                    qb = ub @ vhb
                    r_rel_l = qb @ qa.transpose(0, 1)
                elif float(sa[-1].cpu()) <= 1e-12:
                    ua = ua.clone()
                    ua[:, -1] = -ua[:, -1]
                    qa = ua @ vha
                    r_rel_l = qb @ qa.transpose(0, 1)
            r_pow_l = _orthogonal_real_schur_power_64(r_rel_l, alpha=t)
            q_mid = r_pow_l @ qa
            ha_l = (ua * sa.unsqueeze(0)) @ ua.transpose(0, 1)
            hb_l = (ub * sb.unsqueeze(0)) @ ub.transpose(0, 1)
            return (((1.0 - t) * ha_l + t * hb_l) @ q_mid).to(w_a.dtype)

        r_rel = qa.transpose(0, 1) @ qb
        if float(torch.linalg.det(r_rel).cpu()) < 0.0:
            if float(sb[-1].cpu()) <= 1e-12:
                ub = ub.clone()
                ub[:, -1] = -ub[:, -1]
                qb = ub @ vhb
                r_rel = qa.transpose(0, 1) @ qb
            elif float(sa[-1].cpu()) <= 1e-12:
                ua = ua.clone()
                ua[:, -1] = -ua[:, -1]
                qa = ua @ vha
                r_rel = qa.transpose(0, 1) @ qb
        r_pow = _orthogonal_real_schur_power_64(r_rel, alpha=t)
        q_mid = qa @ r_pow
        ha = (vha.transpose(0, 1) * sa.unsqueeze(0)) @ vha
        hb = (vhb.transpose(0, 1) * sb.unsqueeze(0)) @ vhb
        return (q_mid @ ((1.0 - t) * ha + t * hb)).to(w_a.dtype)

    chord_q = (1.0 - t) * qa + t * qb
    if float(chord_q.norm().cpu()) < 1e-8:
        chord_q = chord_q + 1e-3 * torch.roll(qa, shifts=1, dims=0)
    q_mid = dyadic_polar_retract_2d(chord_q, steps=6)
    if a64.shape[0] > a64.shape[1]:
        ha = (vha.transpose(0, 1) * sa.unsqueeze(0)) @ vha
        hb = (vhb.transpose(0, 1) * sb.unsqueeze(0)) @ vhb
        return (q_mid @ ((1.0 - t) * ha + t * hb)).to(w_a.dtype)
    ha_l = (ua * sa.unsqueeze(0)) @ ua.transpose(0, 1)
    hb_l = (ub * sb.unsqueeze(0)) @ ub.transpose(0, 1)
    return (((1.0 - t) * ha_l + t * hb_l) @ q_mid).to(w_a.dtype)


def _geodesic_quaternion_interp_64(
    qa: torch.Tensor,
    qb: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    """Symplectic `Sp(q)` geodesic / polar interpolation on `(out_q, in_q, 4)` quaternion weights (`Ch15`)."""
    t = float(alpha)
    if t <= 0.0:
        return qa.clone()
    if t >= 1.0:
        return qb.clone()
    a64 = to_fp64_solver(qa)
    b64 = to_fp64_solver(qb)
    na = a64.norm() / math.sqrt(float(max(1, min(a64.shape[0], a64.shape[1]))))
    nb = b64.norm() / math.sqrt(float(max(1, min(b64.shape[0], b64.shape[1]))))
    ua = quaternion_polar_retract(a64, steps=8)
    ub = quaternion_polar_retract(b64, steps=8)
    chord = (1.0 - t) * ua + t * ub
    if float(chord.norm().cpu()) < 1e-8:
        # Orthogonal imaginary-axis rotation to escape antipode inside Sp(q)
        i_rot = torch.stack((-ua[..., 1], ua[..., 0], -ua[..., 3], ua[..., 2]), dim=-1)
        chord = math.cos(t * math.pi) * ua + math.sin(t * math.pi) * i_rot
    u_mid = quaternion_polar_retract(chord, steps=8)
    scale = (1.0 - t) * na + t * nb
    return (u_mid * scale).to(qa.dtype)


def _collect_port_metadata(
    root: nn.Module,
) -> Tuple[dict[str, Tuple[str, int]], dict[str, Tuple[str, int]], dict[str, str], set[str]]:
    """Extracts Stiefel and complex-paired parameter metadata directly from module structure."""
    stiefel_single: dict[str, Tuple[str, int]] = {}
    stiefel_complex: dict[str, Tuple[str, int]] = {}
    all_complex_pairs: dict[str, str] = {}
    complex_imag_set: set[str] = set()

    for mod_name, mod in root.named_modules():
        pfx = f"{mod_name}." if mod_name else ""
        wr_p = getattr(mod, "w_real", None)
        wi_p = getattr(mod, "w_imag", None)
        if isinstance(wr_p, nn.Parameter) and isinstance(wi_p, nn.Parameter):
            wr_key = f"{pfx}w_real"
            wi_key = f"{pfx}w_imag"
            all_complex_pairs[wr_key] = wi_key
            complex_imag_set.add(wi_key)

        if isinstance(mod, ConserverLinear):
            if getattr(mod, "_stiefel_port", mod.stiefel):
                p_steps = max(int(mod.polar_steps), 8)
                if mod.algebra == "real":
                    stiefel_single[f"{pfx}weight"] = ("real_2d", p_steps)
                elif mod.algebra in ("complex_band", "complex_3gemm"):
                    stiefel_complex[f"{pfx}w_real"] = (f"{pfx}w_imag", p_steps)
                elif mod.algebra == "quaternion":
                    stiefel_single[f"{pfx}q_weight"] = ("quaternion", p_steps)
        elif hasattr(mod, "stiefel_experts") and int(getattr(mod, "num_experts", 1)) > 1:
            if bool(getattr(mod, "stiefel_experts", False)):
                p_steps = max(int(getattr(mod, "polar_steps", 5)), 8)
                for pn in ("moe_gate", "moe_up", "moe_down"):
                    if isinstance(getattr(mod, pn, None), nn.Parameter):
                        stiefel_single[f"{pfx}{pn}"] = ("real_3d", p_steps)
        elif type(mod).__name__ == "MiniStiefelLinear":
            stiefel_single[f"{pfx}weight"] = ("real_2d", 8)
        elif type(mod).__name__ == "ComplexBandLinear":
            stiefel_complex[f"{pfx}w_real"] = (f"{pfx}w_imag", 8)

    return stiefel_single, stiefel_complex, all_complex_pairs, complex_imag_set


def _unitary_hermitian_power_64(u_mat: torch.Tensor, alpha: float) -> torch.Tensor:
    """Computes unitary geodesic power `U^alpha in U(m)` via Hermitian eigendecomposition."""
    t = float(alpha)
    m = u_mat.shape[0]
    if t <= 0.0:
        return complex_fp64_solver_eye(m, device=u_mat.device)
    if t >= 1.0:
        return u_mat.clone()

    h_sym = 0.5 * (u_mat + u_mat.conj().transpose(0, 1))
    k_skew = 0.5 * (u_mat - u_mat.conj().transpose(0, 1))
    cos_vals, q_sym = torch.linalg.eigh(h_sym)

    neg_mask = cos_vals <= (-1.0 + 1e-12)
    pos_mask = cos_vals >= (1.0 - 1e-12)
    int_mask = (~neg_mask) & (~pos_mask)

    u_pow = to_complex_fp64_solver(fp64_solver_zeros(m, m, device=u_mat.device))
    if bool(pos_mask.any()):
        q_pos = q_sym[:, pos_mask]
        k_pos = q_pos.conj().transpose(0, 1) @ k_skew @ q_pos
        k_pos = 0.5 * (k_pos - k_pos.conj().transpose(0, 1))
        eye_p = complex_fp64_solver_eye(q_pos.shape[1], device=u_mat.device)
        u_pos_pow = eye_p + t * k_pos + (0.5 * t * t) * (k_pos @ k_pos)
        u_pow = u_pow + (q_pos @ u_pos_pow @ q_pos.conj().transpose(0, 1))
    if bool(neg_mask.any()):
        q_neg = q_sym[:, neg_mask]
        phase_pi = complex(math.cos(t * math.pi), math.sin(t * math.pi))
        u_pow = u_pow + phase_pi * (q_neg @ q_neg.conj().transpose(0, 1))
    if bool(int_mask.any()):
        q_int = q_sym[:, int_mask]
        u_int = q_int.conj().transpose(0, 1) @ u_mat @ q_int
        k_int = q_int.conj().transpose(0, 1) @ k_skew @ q_int
        c_int = to_complex_fp64_solver(torch.diag(cos_vals[int_mask]))
        h_imag = (-1j) * k_int
        h_imag = 0.5 * (h_imag + h_imag.conj().transpose(0, 1))
        sin_eigs, w_sin = torch.linalg.eigh(h_imag)
        v_cols = []
        for hemi_mask in (sin_eigs > 0.0, sin_eigs <= 0.0):
            if bool(hemi_mask.any()):
                w_h = w_sin[:, hemi_mask]
                c_h = w_h.conj().transpose(0, 1) @ c_int @ w_h
                c_h = 0.5 * (c_h + c_h.conj().transpose(0, 1))
                _, u_h = torch.linalg.eigh(c_h)
                v_cols.append(w_h @ u_h)
        v_unit = torch.cat(v_cols, dim=1)
        rayleigh = (v_unit.conj() * (u_int @ v_unit)).sum(dim=0)
        angles = torch.atan2(rayleigh.imag, rayleigh.real)
        pow_eigs = torch.polar(torch.ones_like(angles), t * angles)
        u_int_pow = (v_unit * pow_eigs.unsqueeze(0)) @ v_unit.conj().transpose(0, 1)
        u_pow = u_pow + (q_int @ u_int_pow @ q_int.conj().transpose(0, 1))
    return u_pow


def _geodesic_complex_interp_64(
    wra: torch.Tensor,
    wia: torch.Tensor,
    wrb: torch.Tensor,
    wib: torch.Tensor,
    alpha: float,
    left_polar: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`U(n)` complex polar geodesic interpolation on 2D `(m, n)` or 3D `(B, m, n)` complex ports (`Ch15`)."""
    t = float(alpha)
    if t <= 0.0:
        return wra.clone(), wia.clone()
    if t >= 1.0:
        return wrb.clone(), wib.clone()

    squeeze_2d = wra.ndim == 2
    za_all = torch.complex(to_fp64_solver(wra), to_fp64_solver(wia))
    zb_all = torch.complex(to_fp64_solver(wrb), to_fp64_solver(wib))
    if squeeze_2d:
        za_all = za_all.unsqueeze(0)
        zb_all = zb_all.unsqueeze(0)

    out_slices = []
    for b_idx in range(za_all.shape[0]):
        za = za_all[b_idx]
        zb = zb_all[b_idx]
        ua, sa, vha = torch.linalg.svd(za, full_matrices=False)
        ub, sb, vhb = torch.linalg.svd(zb, full_matrices=False)
        qa = ua @ vha
        qb = ub @ vhb
        sa_c = to_complex_fp64_solver(sa)
        sb_c = to_complex_fp64_solver(sb)

        if za.shape[0] == za.shape[1]:
            if left_polar:
                u_rel_l = qb @ qa.conj().transpose(0, 1)
                u_pow_l = _unitary_hermitian_power_64(u_rel_l, alpha=t)
                q_mid = u_pow_l @ qa
                ha_l = (ua * sa_c.unsqueeze(0)) @ ua.conj().transpose(0, 1)
                hb_l = (ub * sb_c.unsqueeze(0)) @ ub.conj().transpose(0, 1)
                z_mid = ((1.0 - t) * ha_l + t * hb_l) @ q_mid
            else:
                u_rel = qa.conj().transpose(0, 1) @ qb
                u_pow = _unitary_hermitian_power_64(u_rel, alpha=t)
                q_mid = qa @ u_pow
                ha = (vha.conj().transpose(0, 1) * sa_c.unsqueeze(0)) @ vha
                hb = (vhb.conj().transpose(0, 1) * sb_c.unsqueeze(0)) @ vhb
                z_mid = q_mid @ ((1.0 - t) * ha + t * hb)
        else:
            chord_q = (1.0 - t) * qa + t * qb
            if float(chord_q.abs().max().cpu()) < 1e-8:
                chord_q = complex(math.cos(t * math.pi), math.sin(t * math.pi)) * qa
            uq, _, vhq = torch.linalg.svd(chord_q, full_matrices=False)
            q_mid = uq @ vhq
            if za.shape[0] > za.shape[1]:
                ha = (vha.conj().transpose(0, 1) * sa_c.unsqueeze(0)) @ vha
                hb = (vhb.conj().transpose(0, 1) * sb_c.unsqueeze(0)) @ vhb
                z_mid = q_mid @ ((1.0 - t) * ha + t * hb)
            else:
                ha_l = (ua * sa_c.unsqueeze(0)) @ ua.conj().transpose(0, 1)
                hb_l = (ub * sb_c.unsqueeze(0)) @ ub.conj().transpose(0, 1)
                z_mid = ((1.0 - t) * ha_l + t * hb_l) @ q_mid
        out_slices.append(z_mid)

    z_out = torch.stack(out_slices, dim=0)
    if squeeze_2d:
        z_out = z_out.squeeze(0)
    return z_out.real.to(wra.dtype), z_out.imag.to(wia.dtype)


@torch.no_grad()
def orthomerge_transport_and_interpolate(
    model_a: nn.Module,
    model_b: nn.Module,
    alpha: float = 0.5,
    align_gauges: bool = True,
) -> nn.Module:
    """Coupled gauge transport + `SO(d)` / `U(n)` / `Sp(q)` geodesic `OrthoMerge` composition (`Ch15`).

    Aligns coupled worker gauges first, then interpolates square orthogonal factors along `SO(d)`
    real-Schur geodesics (with nearest-coset sign selection on the 1D reflection axis when
    unaligned `det == -1` ports span disconnected `O(d)` cosets), complex ports on `U(n)`, and
    quaternion ports on `Sp(q)`.
    """
    merged = copy.deepcopy(model_a)
    worker_b = copy.deepcopy(model_b)
    if align_gauges:
        align_worker_coupled_ports_(worker_b, model_a)

    _, _, all_complex_pairs, complex_imag_set = _collect_port_metadata(merged)
    params_m = dict(merged.named_parameters())
    params_a = dict(model_a.named_parameters())
    params_b = dict(worker_b.named_parameters())

    t = float(alpha)
    for name, p_m in params_m.items():
        if name in complex_imag_set:
            continue
        is_writedown = any(tag in name for tag in ("o_proj", "w_down", "moe_down", "shared_down"))
        if name in all_complex_pairs:
            wi_name = all_complex_pairs[name]
            wr_mid, wi_mid = _geodesic_complex_interp_64(
                params_a[name].data,
                params_a[wi_name].data,
                params_b[name].data,
                params_b[wi_name].data,
                alpha=t,
                left_polar=is_writedown,
            )
            p_m.copy_(wr_mid)
            params_m[wi_name].copy_(wi_mid)
            continue

        p_a = params_a[name]
        p_b = params_b[name]
        is_embed = ("embed" in name) or ("lm_head" in name)
        if p_a.ndim == 3 and p_a.shape[-1] == 4 and "q_weight" in name:
            p_m.copy_(_geodesic_quaternion_interp_64(p_a.data, p_b.data, alpha=t))
        elif p_a.ndim == 2 and min(p_a.shape) >= 2 and not is_embed:
            p_m.copy_(
                _geodesic_stiefel_interp_64(
                    p_a.data, p_b.data, alpha=t, left_polar=is_writedown
                )
            )
        elif p_a.ndim == 3 and min(p_a.shape[-2], p_a.shape[-1]) >= 2 and not is_embed:
            for e_idx in range(p_a.shape[0]):
                p_m.data[e_idx].copy_(
                    _geodesic_stiefel_interp_64(
                        p_a.data[e_idx], p_b.data[e_idx], alpha=t, left_polar=is_writedown
                    )
                )
        else:
            p_m.copy_(((1.0 - t) * p_a.to(torch.float32) + t * p_b.to(torch.float32)).to(p_m.dtype))

    for mod in merged.modules():
        if hasattr(mod, "invalidate_cache"):
            mod.invalidate_cache()
    return merged


def diloco_critical_sync_horizon(
    lr: float,
    grad_var: float,
    calib_samples: int,
    chord_curvature: float = 1.0,
) -> float:
    """Closed-form critical `DiLoCo` outer sync horizon `H_crit = sqrt(sigma^2 / (N_cal * c)) / lr` (`Ch14B`)."""
    num = float(grad_var) / max(1e-12, float(calib_samples) * float(chord_curvature))
    return math.sqrt(max(0.0, num)) / max(1e-12, float(lr))


@torch.no_grad()
def diloco_outer_step(
    anchor_model: nn.Module,
    worker_models: Sequence[nn.Module],
    outer_lr: float = 0.7,
    robust_aggregation_tau: float = 0.0,
    align_ports: bool = True,
    outer_momentum: float = 0.0,
    outer_state: Optional[dict] = None,
    retract_stiefel: bool = True,
) -> nn.Module:
    """Streaming-memory `Gauge-DiLoCo` outer step with Nesterov momentum & Stiefel retraction (`Ch14B`).

    Streams worker checkpoints through at most **one** reusable alignment buffer (`O(1)` extra model
    memory, avoiding `M x copy.deepcopy`) and applies outer Nesterov momentum plus Stiefel polar
    retraction on interior matrix ports.
    """
    m_cnt = len(worker_models)
    if m_cnt == 0:
        return anchor_model

    anchor_named = list(anchor_model.named_parameters())
    n_params = len(anchor_named)
    scratch_worker = copy.deepcopy(worker_models[0]) if align_ports else None

    if robust_aggregation_tau > 0.0 and m_cnt > 1:
        per_param_deltas: list[list[torch.Tensor]] = [[] for _ in range(n_params)]
        for w_idx, wm in enumerate(worker_models):
            if align_ports:
                assert scratch_worker is not None
                if w_idx > 0:
                    scratch_worker.load_state_dict(wm.state_dict())
                align_worker_coupled_ports_(scratch_worker, anchor_model)
                w_params = list(scratch_worker.parameters())
            else:
                w_params = list(wm.parameters())
            for p_idx, (_, p_anc) in enumerate(anchor_named):
                per_param_deltas[p_idx].append(
                    p_anc.detach().to(torch.float32) - w_params[p_idx].detach().to(torch.float32)
                )
        avg_deltas = [
            cauchy_weiszfeld_robust_mean(torch.stack(d_list, dim=0), tau=robust_aggregation_tau)
            for d_list in per_param_deltas
        ]
    else:
        running_deltas = [torch.zeros_like(p_anc, dtype=torch.float32) for _, p_anc in anchor_named]
        inv_m = 1.0 / float(m_cnt)
        for w_idx, wm in enumerate(worker_models):
            if align_ports:
                assert scratch_worker is not None
                if w_idx > 0:
                    scratch_worker.load_state_dict(wm.state_dict())
                align_worker_coupled_ports_(scratch_worker, anchor_model)
                w_params = list(scratch_worker.parameters())
            else:
                w_params = list(wm.parameters())
            for p_idx, (_, p_anc) in enumerate(anchor_named):
                running_deltas[p_idx].add_(
                    p_anc.detach().to(torch.float32) - w_params[p_idx].detach().to(torch.float32),
                    alpha=inv_m,
                )
        avg_deltas = running_deltas

    mom = float(outer_momentum)
    lr = float(outer_lr)
    stiefel_single, stiefel_complex, _, _ = _collect_port_metadata(anchor_model)
    updated_map: dict[str, torch.Tensor] = {}
    anc_params: dict[str, nn.Parameter] = {}

    for (name, p_anc), avg_d in zip(anchor_named, avg_deltas):
        anc_params[name] = p_anc
        if mom > 0.0 or outer_state is not None:
            st_dict = outer_state if outer_state is not None else {}
            buf = st_dict.get(name)
            if buf is None or buf.shape != avg_d.shape:
                buf = torch.zeros_like(avg_d)
            buf.mul_(mom).add_(avg_d)
            st_dict[name] = buf
            step_vec = (avg_d + mom * buf) if mom > 0.0 else avg_d
        else:
            step_vec = avg_d
        updated_map[name] = p_anc.to(torch.float32) - lr * step_vec

    if retract_stiefel:
        for wr_name, (wi_name, p_steps) in stiefel_complex.items():
            if wr_name not in updated_map or wi_name not in updated_map:
                continue
            wr_u, wi_u = updated_map[wr_name], updated_map[wi_name]
            if lr == 0.0:
                wr_chk = wr_u.unsqueeze(0) if wr_u.ndim == 2 else wr_u
                wi_chk = wi_u.unsqueeze(0) if wi_u.ndim == 2 else wi_u
                if wr_chk.shape[-2] > wr_chk.shape[-1]:
                    wr_chk, wi_chk = wr_chk.transpose(-2, -1), -wi_chk.transpose(-2, -1)
                gr = wr_chk @ wr_chk.transpose(-2, -1) + wi_chk @ wi_chk.transpose(-2, -1)
                gi = wi_chk @ wr_chk.transpose(-2, -1) - wr_chk @ wi_chk.transpose(-2, -1)
                eye = torch.eye(gr.shape[-1], dtype=gr.dtype, device=gr.device).unsqueeze(0)
                if float(torch.maximum((gr - eye).abs().amax(), gi.abs().amax()).cpu()) <= 1e-4:
                    continue
            wr_r, wi_r = complex_polar_retract_3d(wr_u, wi_u, steps=p_steps)
            updated_map[wr_name] = wr_r
            updated_map[wi_name] = wi_r

        for pname, (kind, p_steps) in stiefel_single.items():
            if pname not in updated_map:
                continue
            w_u = updated_map[pname]
            if lr == 0.0:
                if kind in ("real_2d", "real_3d"):
                    w_chk = w_u.unsqueeze(0) if w_u.ndim == 2 else w_u
                    if w_chk.shape[-2] > w_chk.shape[-1]:
                        w_chk = w_chk.transpose(-2, -1)
                    eye = torch.eye(w_chk.shape[-2], dtype=w_chk.dtype, device=w_chk.device).unsqueeze(0)
                    if float(((w_chk @ w_chk.transpose(-2, -1)) - eye).abs().amax().cpu()) <= 1e-4:
                        continue
                elif kind == "quaternion":
                    q4 = quaternion_to_real_block4(w_u)
                    if q4.shape[-2] > q4.shape[-1]:
                        q4 = q4.transpose(-2, -1)
                    eye = torch.eye(q4.shape[-2], dtype=q4.dtype, device=q4.device)
                    if float(((q4 @ q4.transpose(-2, -1)) - eye).abs().amax().cpu()) <= 1e-4:
                        continue
            if kind == "real_2d":
                updated_map[pname] = dyadic_polar_retract_2d(
                    w_u, steps=p_steps, allow_svd_fallback=True
                )
            elif kind == "real_3d":
                updated_map[pname] = dyadic_polar_retract_3d(
                    w_u, steps=p_steps, allow_svd_fallback=True
                )
            elif kind == "quaternion":
                updated_map[pname] = quaternion_polar_retract(w_u, steps=p_steps)

    for name, p_anc in anc_params.items():
        if lr != 0.0 or (retract_stiefel and (name in stiefel_single or name in stiefel_complex or any(name == v[0] for v in stiefel_complex.values()))):
            p_anc.copy_(updated_map[name].to(p_anc.dtype))

    for mod in anchor_model.modules():
        if hasattr(mod, "invalidate_cache"):
            mod.invalidate_cache()
    return anchor_model


class KroneckerSOAPOptimizer(torch.optim.Optimizer):
    """`FP64` Kronecker-eigenbasis `SOAP` (Shampoo-eigenbasis `AdamW`) reference optimizer (`Ch14A`).

    Maintains Kronecker second-moment factors `(L_t, R_t)` to extract Shampoo eigenbases `(Q_L, Q_R)`,
    transports the eigenbasis second-moment state via doubly-stochastic orthostochastic maps
    `(Q_new^T Q_old)^{odot 2}` on basis refreshes, runs coordinatewise `Adam` inside `(Q_L, Q_R)`
    (Vyas et al. 2024), and uses exact decoupled `FP64` `AdamW` on 1D/non-matrix parameters.
    """

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.95,
        damping: float = 1e-6,
        weight_decay: float = 0.01,
        precond_freq: int = 1,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            beta1=float(beta1),
            beta2=float(beta2),
            damping=float(damping),
            weight_decay=float(weight_decay),
            precond_freq=max(1, int(precond_freq)),
        )
        super().__init__(list(params), defaults)

    @staticmethod
    def _eigenbasis_64(mat: torch.Tensor, damping: float) -> torch.Tensor:
        d = mat.shape[0]
        reg = 0.5 * (mat + mat.transpose(0, 1)) + float(damping) * fp64_solver_eye(
            d, device=mat.device
        )
        _, evecs = torch.linalg.eigh(reg)
        return evecs

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            b1 = group["beta1"]
            b2 = group["beta2"]
            damp = group["damping"]
            wd = group["weight_decay"]
            freq = group["precond_freq"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g64 = to_fp64_solver(p.grad)
                st = self.state[p]
                if "step" not in st:
                    st["step"] = 0
                    st["mom"] = torch.zeros_like(g64)
                    if g64.ndim == 2 and max(g64.shape) <= 2048:
                        st["L"] = fp64_solver_zeros(g64.shape[0], g64.shape[0], device=p.device)
                        st["R"] = fp64_solver_zeros(g64.shape[1], g64.shape[1], device=p.device)
                        st["Q_L"] = fp64_solver_eye(g64.shape[0], device=p.device)
                        st["Q_R"] = fp64_solver_eye(g64.shape[1], device=p.device)
                        st["exp_avg_sq_eig"] = torch.zeros_like(g64)
                    else:
                        st["exp_avg_sq"] = torch.zeros_like(g64)

                st["step"] += 1
                t_step = int(st["step"])
                mom = st["mom"]
                mom.mul_(b1).add_(g64, alpha=1.0 - b1)
                bc1 = 1.0 - (b1 ** t_step)
                bc2 = 1.0 - (b2 ** t_step)

                if "L" in st:
                    st["L"].mul_(b2).add_(g64 @ g64.transpose(0, 1), alpha=1.0 - b2)
                    st["R"].mul_(b2).add_(g64.transpose(0, 1) @ g64, alpha=1.0 - b2)
                    if t_step == 1 or (t_step % freq == 0):
                        ql_new = self._eigenbasis_64(st["L"] / bc2, damp)
                        qr_new = self._eigenbasis_64(st["R"] / bc2, damp)
                        if t_step > 1:
                            t_l = (ql_new.transpose(0, 1) @ st["Q_L"]).pow(2)
                            t_r = (qr_new.transpose(0, 1) @ st["Q_R"]).pow(2)
                            st["exp_avg_sq_eig"] = t_l @ st["exp_avg_sq_eig"] @ t_r.transpose(0, 1)
                        st["Q_L"] = ql_new
                        st["Q_R"] = qr_new
                    ql = st["Q_L"]
                    qr = st["Q_R"]
                    g_eig = ql.transpose(0, 1) @ g64 @ qr
                    v_eig = st["exp_avg_sq_eig"]
                    v_eig.mul_(b2).addcmul_(g_eig, g_eig, value=1.0 - b2)
                    m_hat_eig = (ql.transpose(0, 1) @ (mom / bc1)) @ qr
                    v_hat_eig = v_eig / bc2
                    damp_var = damp * v_hat_eig.amax().clamp_min(1.0)
                    u_eig = m_hat_eig / (v_hat_eig + damp_var).sqrt().clamp_min(1e-30)
                    u64 = ql @ u_eig @ qr.transpose(0, 1)
                    aspect = math.sqrt(max(1.0, float(p.shape[0]) / float(max(1, p.shape[1]))))
                    p.mul_(1.0 - lr * wd)
                    p.add_(u64.to(p.dtype), alpha=-lr * aspect)
                else:
                    v1d = st["exp_avg_sq"]
                    v1d.mul_(b2).addcmul_(g64, g64, value=1.0 - b2)
                    v_hat_1d = v1d / bc2
                    damp_1d = damp * v_hat_1d.amax().clamp_min(1.0)
                    u_adam = (mom / bc1) / (v_hat_1d + damp_1d).sqrt().clamp_min(1e-30)
                    p.mul_(1.0 - lr * wd)
                    p.add_(u_adam.to(p.dtype), alpha=-lr)

        return loss
