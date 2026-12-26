"""Two-clock `Gauge-Muon` + `AdamW` optimizer, `WSD` schedules, `Helmholtz-Gibbs` RL, and world heads.

Monograph & Lean 4 Alignment:
- `Conserver/Part1Foundations/Ch04C_FastClockCostatesAndConservedCharges.lean`
  (`balance_synaptic_gauges_`)
- `Conserver/Part2Highway/Ch07_DiffusionAndFlow.lean` (`SpatialWorldHead` churn-adaptive flow, `PI-CFG`, `orth_ab2`)
- `Conserver/Part4SheavesAndWorldModels/Ch12_LatentWorldModels.lean`
  (`SpatialWorldHead.jepa_loss`, `SE3FrameHead`, `OrthoEMA`)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch14A_SpectralWaterFillingAndGaugeMuon.lean`
  (`ConserverOptimizer`, `pi_halfspace_project`)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch14B_SchedulesDiLoCoAndDataThermodynamics.lean`
  (`TwoClockScheduler`, `damped_verifier_log_distill`, scale-invariant angular-momentum clipping)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch16_ReinforcementLearningAndControl.lean`
  (`helmholtz_gibbs_loss`, `ConservativeValueHead`, `ConserverGFlowNetHead`, `gflownet_subtb_loss`,
   `gflownet_back_forth_mh_step`, `GFlowNetReplayBuffer`, `costate_mpc_plan`, `two_phase_port_unfreeze_step`)
"""

from __future__ import annotations

import inspect
import math
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import Section, pullback_rg, pushforward_rg
from conserver.geometric_positions import quat_normalize_s3, quat_to_rotmat
from conserver.linear_and_gates import (
    ConserverLinear,
    RMSNorm,
    algebraic_spherical_gate,
    decompose_par_orth_2pass,
)
from conserver.orthogonal_retraction import (
    complex_polar_retract_3d,
    dyadic_polar_retract_2d,
    dyadic_polar_retract_3d,
    is_fp64_dtype,
    promote_at_least_fp32,
    quaternion_polar_retract,
    safe_unit_normalize,
    scalar_accum_dtype,
    scalar_dot,
    scalar_logsumexp,
    scalar_mean_sq,
    scalar_norm_sq,
    scalar_softmax,
    scalar_softmax_fp32,
    scalar_sum,
)


def _kahan_project_2pass(
    v: torch.Tensor,
    ref: torch.Tensor,
    dim: Optional[int] = None,
    halfspace_only: bool = True,
    eps: float = 1e-20,
) -> torch.Tensor:
    """Two-pass Kahan-Parlett rank-1 projection along `ref` (halfspace `<v, ref> < 0` or full nullspace)."""
    keep = dim is not None
    ref_sq = scalar_norm_sq(ref, dim=dim, keepdim=keep).clamp_min(eps)
    for _ in range(2):
        dot = (
            scalar_dot(v, ref, dim=dim, keepdim=True)
            if dim is not None
            else scalar_dot(v.reshape(-1), ref.reshape(-1))
        )
        if halfspace_only:
            dot = dot.clamp_max(0.0)
        v = v - (dot / ref_sq) * ref
    return v


def _pair_complex_named_params(
    named_list: Iterable[Tuple[str, nn.Parameter]],
    require_grad: bool = True,
) -> Tuple[dict[int, nn.Parameter], set[int]]:
    """Pairs `(w_real, w_imag)` complex Stiefel parameter partners by owner metadata or `.w_real` suffix."""
    items = [(str(nm), p) for nm, p in named_list if (not require_grad or p.requires_grad)]
    by_name = {nm: p for nm, p in items}
    valid_ids = {id(p) for _, p in items}
    partner: dict[int, nn.Parameter] = {}
    imag_ids: set[int] = set()
    for nm, p in items:
        p_owner_ref = getattr(p, "_stiefel_owner_ref", None)
        p_owner = p_owner_ref() if p_owner_ref is not None else None
        p_im: Optional[nn.Parameter] = None
        if (
            p_owner is not None
            and getattr(p_owner, "algebra", "") in ("complex_band", "complex_3gemm")
            and getattr(p_owner, "w_real", None) is p
        ):
            cand = getattr(p_owner, "w_imag", None)
            if cand is not None and id(cand) in valid_ids and cand.shape == p.shape:
                p_im = cand
        if p_im is None and nm.endswith("w_real"):
            cand = by_name.get(nm[:-6] + "w_imag")
            if cand is not None and cand.shape == p.shape:
                p_im = cand
        if p_im is not None:
            partner[id(p)] = p_im
            imag_ids.add(id(p_im))
    return partner, imag_ids


def pi_halfspace_project(momentum: torch.Tensor, grad_ref: torch.Tensor) -> torch.Tensor:
    """Two-pass Kahan-Parlett halfspace projection stripping `<m, g_ref> < 0` (`Ch14A`, `Ch15`)."""
    acc_dt = scalar_accum_dtype(momentum.dtype)
    with torch.amp.autocast(device_type=momentum.device.type, enabled=False):
        mf2 = _kahan_project_2pass(momentum.to(acc_dt), grad_ref.to(acc_dt), dim=None, halfspace_only=True)
    return mf2.to(momentum.dtype)


def _batched_pi_halfspace_project(
    ms: list[torch.Tensor],
    gs: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Memory-bounded bucketed `(K, N)` 2-pass Kahan-Parlett halfspace projection (`<= 64 MB` scratch)."""
    n_items = len(ms)
    if n_items == 0:
        return []
    if n_items == 1:
        return [pi_halfspace_project(ms[0], gs[0])]
    out: list[Optional[torch.Tensor]] = [None] * n_items
    buckets: dict[Tuple[int, torch.device, torch.dtype], list[int]] = {}
    for idx, m in enumerate(ms):
        buckets.setdefault((m.numel(), m.device, m.dtype), []).append(idx)
    max_chunk_elems = 64 * 1024 * 1024
    for (n_el, dev, m_dt), idxs in buckets.items():
        if len(idxs) == 1 or n_el >= max_chunk_elems:
            for i_single in idxs:
                out[i_single] = pi_halfspace_project(ms[i_single], gs[i_single])
            continue
        acc_dt = scalar_accum_dtype(m_dt)
        chunk_k = max(1, max_chunk_elems // max(1, n_el))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            for c0 in range(0, len(idxs), chunk_k):
                sub = idxs[c0 : c0 + chunk_k]
                if len(sub) == 1:
                    i0 = sub[0]
                    out[i0] = pi_halfspace_project(ms[i0], gs[i0])
                    continue
                mf = torch.stack([ms[i].reshape(-1) for i in sub], dim=0).to(acc_dt)
                gf = torch.stack([gs[i].reshape(-1) for i in sub], dim=0).to(acc_dt)
                mf2 = _kahan_project_2pass(mf, gf, dim=-1, halfspace_only=True).to(m_dt)
                for pos, orig_i in enumerate(sub):
                    out[orig_i] = mf2[pos].view_as(ms[orig_i])
    return [t for t in out if t is not None]


class ConserverOptimizer(torch.optim.Optimizer):
    """Two-clock slow-synaptic optimizer pairing Stiefel `Gauge-Muon` with `AdamW` (`Ch14A`, `Ch14B`).

    Maintains `FP32` master parameter copies for low-precision (`BF16`/`FP16`) weights, pairs
    complex `(w_real, w_imag)` ports (including `b_out == 1` `kv_down_rot`) for joint Hermitian
    unitary retraction, applies 2-pass `pi_halfspace_project` both before and after polar
    retraction, batches same-shape retractions, and executes `AdamW` via `torch._foreach_*` with
    zero host-device `.cpu()` synchronizations.
    """

    def __init__(
        self,
        named_parameters: Iterable[Tuple[str, nn.Parameter]] | Iterable[nn.Parameter],
        lr_muon: float = 0.02,
        lr_adam: float = 3e-3,
        momentum: float = 0.95,
        betas: Tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
        max_ang_norm: float = 1.0,
        polar_steps: int = 5,
        pi_momentum: bool = True,
        dist_shard: Optional[bool] = None,
        process_group: Optional[Any] = None,
    ) -> None:
        raw_items = list(named_parameters)
        has_explicit_names = len(raw_items) > 0 and isinstance(raw_items[0], tuple)
        named_list: list[Tuple[str, nn.Parameter]] = []
        for idx, item in enumerate(raw_items):
            if isinstance(item, tuple):
                named_list.append((str(item[0]), item[1]))
            else:
                named_list.append((f"param_{idx}", item))

        import weakref as _weakref

        self._complex_partner, self._complex_imag_ids = _pair_complex_named_params(
            named_list, require_grad=True
        )

        muon_params: list[nn.Parameter] = []
        adam_wd_params: list[nn.Parameter] = []
        adam_no_wd_params: list[nn.Parameter] = []
        seen: set[int] = set()
        self._quaternion_ids: set[int] = set()
        self._stiefel_port_refs: list[Any] = []
        self._stiefel_moe_refs: list[Any] = []
        self._moe_ffn_refs: list[Any] = []
        seen_owners: set[int] = set()

        for name, p in named_list:
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))

            p_ref = getattr(p, "_stiefel_owner_ref", None)
            if p_ref is not None:
                owner = p_ref()
                if owner is not None and id(owner) not in seen_owners:
                    if owner.algebra != "quaternion" or has_explicit_names:
                        seen_owners.add(id(owner))
                        self._stiefel_port_refs.append(p_ref)

            m_ref = getattr(p, "_stiefel_moe_owner_ref", None)
            if m_ref is not None:
                m_owner = m_ref()
                if m_owner is not None and id(m_owner) not in seen_owners:
                    seen_owners.add(id(m_owner))
                    self._stiefel_moe_refs.append(m_ref)

            f_ref = getattr(p, "_moe_ffn_owner_ref", None)
            if f_ref is not None:
                f_owner = f_ref()
                if f_owner is not None and (id(f_owner) + 1) not in seen_owners:
                    seen_owners.add(id(f_owner) + 1)
                    f_owner._coalesce_ddp_counts = True
                    f_owner._moe_sync_opt_ref = _weakref.ref(self)
                    self._moe_ffn_refs.append(f_ref)

            is_no_wd = bool(getattr(p, "_conserver_no_weight_decay", False)) or (
                "bessel_freqs" in name
            )
            is_embed_or_head = (
                bool(getattr(p, "_conserver_adam_only", False))
                or is_no_wd
                or ("embed" in name)
                or ("lm_head" in name)
                or ("bias_proj" in name)
                or ("ipa_" in name)
                or ("col_phases" in name)
            )
            is_quat = bool(
                p.ndim == 3
                and p.shape[-1] == 4
                and (getattr(p, "_is_quaternion", False) or ("q_weight" in name))
            )
            if is_quat:
                p._is_quaternion = True  # type: ignore[attr-defined]
                self._quaternion_ids.add(id(p))
            is_complex_pair = (id(p) in self._complex_partner) or (id(p) in self._complex_imag_ids)
            is_matrix_port = (
                is_complex_pair
                or (p.ndim == 2 and min(p.shape) >= 2)
                or is_quat
                or (
                    not is_quat
                    and p.ndim == 3
                    and min(p.shape[-2], p.shape[-1]) >= 2
                    and not is_embed_or_head
                )
            )
            if is_matrix_port and not is_embed_or_head:
                muon_params.append(p)
            elif is_no_wd:
                adam_no_wd_params.append(p)
            else:
                adam_wd_params.append(p)

        eff_dist_shard = True if dist_shard is None else bool(dist_shard)
        self.dist_shard = eff_dist_shard
        self.process_group = process_group
        defaults = dict(
            lr_muon=float(lr_muon),
            lr_adam=float(lr_adam),
            momentum=float(momentum),
            betas=(float(betas[0]), float(betas[1])),
            weight_decay=float(weight_decay),
            max_ang_norm=float(max_ang_norm),
            polar_steps=int(polar_steps),
            pi_momentum=bool(pi_momentum),
            dist_shard=eff_dist_shard,
        )
        param_groups: list[dict[str, Any]] = [
            {"params": muon_params, "kind": "muon", "lr": float(lr_muon)},
            {"params": adam_wd_params, "kind": "adam", "lr": float(lr_adam)},
        ]
        if len(adam_no_wd_params) > 0:
            param_groups.append(
                {
                    "params": adam_no_wd_params,
                    "kind": "adam",
                    "lr": float(lr_adam),
                    "weight_decay": 0.0,
                }
            )
        super().__init__(param_groups, defaults)
        self._last_ang_norm_t: Optional[torch.Tensor] = None
        self._init_maintained_stiefel_ports_()

    @property
    def last_angular_norm(self) -> float:
        return float(self._last_ang_norm_t.cpu()) if self._last_ang_norm_t is not None else 0.0

    def _get_fp32_target(self, p: nn.Parameter) -> torch.Tensor:
        if p.dtype in (torch.float16, torch.bfloat16):
            st = self.state[p]
            if "master_param" not in st or st.get("master_ver") != p._version:
                st["master_param"] = p.detach().to(torch.float32)
                st["master_ver"] = p._version
            return st["master_param"]
        return p

    def _sync_lowp_param_(self, p: nn.Parameter, tgt: torch.Tensor) -> None:
        if tgt is not p:
            p.copy_(tgt.to(p.dtype))
            self.state[p]["master_ver"] = p._version

    def _sync_lowp_params_batch_(self, ps: list[nn.Parameter], tgts: list[torch.Tensor]) -> None:
        if len(ps) == 0:
            return
        torch._foreach_copy_(ps, tgts)
        for px in ps:
            self.state[px]["master_ver"] = px._version

    @staticmethod
    def _foreach_scale_0d_(ts: list[torch.Tensor], scale_0d: torch.Tensor) -> None:
        if len(ts) == 0:
            return
        by_dev: dict[torch.device, list[torch.Tensor]] = {}
        for t in ts:
            by_dev.setdefault(t.device, []).append(t)
        for dev, dev_ts in by_dev.items():
            sc = scale_0d.to(device=dev, dtype=dev_ts[0].dtype)
            if dev.type == "cuda":
                torch._foreach_mul_(dev_ts, sc)
            else:
                for t in dev_ts:
                    t.mul_(sc)

    def _is_quaternion_param(self, p: nn.Parameter) -> bool:
        return bool(
            p.ndim == 3
            and p.shape[-1] == 4
            and (getattr(p, "_is_quaternion", False) or (id(p) in self._quaternion_ids))
        )

    def _retract_buffer(
        self,
        buf: torch.Tensor,
        polar_steps: int,
        is_quaternion: bool = False,
        allow_bf16_cuda: bool = False,
    ) -> torch.Tensor:
        work = buf.to(torch.bfloat16) if (allow_bf16_cuda and buf.is_cuda) else buf
        if work.ndim == 2:
            return dyadic_polar_retract_2d(work, steps=polar_steps, allow_svd_fallback=False)
        if work.ndim == 3 and work.shape[-1] == 4 and is_quaternion:
            return quaternion_polar_retract(buf, steps=polar_steps)
        if work.ndim == 3:
            return dyadic_polar_retract_3d(work, steps=polar_steps, allow_svd_fallback=False)
        return buf

    @staticmethod
    def _polish_real_3d_fp32(x: torch.Tensor, steps: int = 1, allow_bf16_pre: bool = False) -> torch.Tensor:
        transposed = x.shape[-2] > x.shape[-1]
        xt = x.transpose(-2, -1) if transposed else x
        if allow_bf16_pre and steps >= 3 and xt.is_cuda and xt.dtype == torch.float32:
            xb = xt.to(torch.bfloat16)
            gram_b = xb @ xb.transpose(-2, -1)
            xb = torch.baddbmm(xb, gram_b, xb, beta=1.5, alpha=-0.5)
            xt = xb.to(torch.float32)
            for _ in range(steps - 1):
                gram_f = xt @ xt.transpose(-2, -1)
                xt = torch.baddbmm(xt, gram_f, xt, beta=1.5, alpha=-0.5)
        else:
            for _ in range(steps):
                gram = xt @ xt.transpose(-2, -1)
                xt = torch.baddbmm(xt, gram, xt, beta=1.5, alpha=-0.5)
        return xt.transpose(-2, -1) if transposed else xt

    @staticmethod
    def _polish_complex_3d_fp32(
        wr: torch.Tensor, wi: torch.Tensor, steps: int = 1, allow_bf16_pre: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        squeeze_out = wr.ndim == 2
        if squeeze_out:
            wr = wr.unsqueeze(0)
            wi = wi.unsqueeze(0)
        transposed = wr.shape[-2] > wr.shape[-1]
        if transposed:
            wr = wr.transpose(-2, -1)
            wi = -wi.transpose(-2, -1)
        if wr.shape[-2] == 1:
            n_dt = scalar_accum_dtype(wr.dtype)
            inv_n = torch.rsqrt(
                (scalar_norm_sq(wr, dim=-1, keepdim=True) + scalar_norm_sq(wi, dim=-1, keepdim=True)).clamp_min(1e-30)
            )
            wr = (wr.to(n_dt) * inv_n).to(wr.dtype)
            wi = (wi.to(n_dt) * inv_n).to(wi.dtype)
        elif wr.is_cuda and wr.dtype == torch.float32:
            m_d, n_d = wr.shape[-2], wr.shape[-1]
            phi = torch.cat((torch.cat((wr, -wi), dim=-1), torch.cat((wi, wr), dim=-1)), dim=-2)
            phi = ConserverOptimizer._polish_real_3d_fp32(phi, steps=steps, allow_bf16_pre=allow_bf16_pre)
            wr = 0.5 * (phi[:, :m_d, :n_d] + phi[:, m_d:, n_d:])
            wi = 0.5 * (phi[:, m_d:, :n_d] - phi[:, :m_d, n_d:])
        else:
            for _ in range(steps):
                gr = wr @ wr.transpose(-2, -1) + wi @ wi.transpose(-2, -1)
                gi = wi @ wr.transpose(-2, -1) - wr @ wi.transpose(-2, -1)
                wr = 1.5 * wr - 0.5 * (gr @ wr - gi @ wi)
                wi = 1.5 * wi - 0.5 * (gr @ wi + gi @ wr)
        if transposed:
            wr = wr.transpose(-2, -1)
            wi = -wi.transpose(-2, -1)
        if squeeze_out:
            return wr.squeeze(0), wi.squeeze(0)
        return wr, wi

    @torch.no_grad()
    def _init_maintained_stiefel_ports_(self) -> None:
        p_steps = int(self.defaults["polar_steps"])
        for ref in self._stiefel_port_refs:
            port = ref()
            if port is None or not port.stiefel:
                continue
            if port._stiefel_weight_versions() != port._stiefel_verified_version:
                if port.algebra == "real":
                    tgt = self._get_fp32_target(port.weight)
                    tgt.copy_(dyadic_polar_retract_2d(tgt, steps=max(5, p_steps), allow_svd_fallback=False))
                    if tgt is not port.weight:
                        self._sync_lowp_param_(port.weight, tgt)
                elif port.algebra in ("complex_band", "complex_3gemm"):
                    tr = self._get_fp32_target(port.w_real)
                    ti = self._get_fp32_target(port.w_imag)
                    ur, ui = complex_polar_retract_3d(tr, ti, steps=max(6, p_steps))
                    tr.copy_(ur)
                    ti.copy_(ui)
                    if tr is not port.w_real:
                        self._sync_lowp_param_(port.w_real, tr)
                        self._sync_lowp_param_(port.w_imag, ti)
                else:
                    tq = self._get_fp32_target(port.q_weight)
                    tq.copy_(quaternion_polar_retract(tq, steps=max(6, p_steps)))
                    if tq is not port.q_weight:
                        self._sync_lowp_param_(port.q_weight, tq)
            port._maintained_on_stiefel = True
            port.invalidate_cache()
            port.mark_stiefel_verified()

        for m_ref in self._stiefel_moe_refs:
            ffn = m_ref()
            if ffn is None or not ffn.stiefel_experts:
                continue
            if ffn._moe_weight_versions() != ffn._stiefel_verified_version:
                for p_exp in (ffn.moe_gate, ffn.moe_up, ffn.moe_down):
                    tgt = self._get_fp32_target(p_exp)
                    tgt.copy_(dyadic_polar_retract_3d(tgt, steps=max(5, p_steps), allow_svd_fallback=False))
                    if tgt is not p_exp:
                        self._sync_lowp_param_(p_exp, tgt)
            ffn._maintained_on_stiefel = True
            ffn.mark_stiefel_verified()

    @torch.no_grad()
    def _sync_coalesced_moe_counts_(self) -> None:
        if len(self._moe_ffn_refs) == 0:
            return
        is_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        groups: dict[Tuple[int, torch.device], list[Any]] = {}
        for ref in self._moe_ffn_refs:
            ffn = ref()
            if ffn is not None and ffn.num_experts > 1 and ffn.router_bias_lr > 0.0:
                groups.setdefault((ffn.num_experts, ffn.pending_moe_counts.device), []).append(ffn)
        for ffns in groups.values():
            stacked = torch.stack([f.pending_moe_counts for f in ffns], dim=0)
            if is_ddp:
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
            for idx, f in enumerate(ffns):
                f.apply_synced_moe_counts_(stacked[idx])
                f.pending_moe_counts.zero_()

    @staticmethod
    def _dist_map_3d(
        xs: Tuple[torch.Tensor, ...],
        fn: Callable[..., Tuple[torch.Tensor, ...] | torch.Tensor],
        use_dist: bool,
        world_size: int,
        my_rank: int,
        comm_dtype: Optional[torch.dtype] = None,
        process_group: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, ...]:
        if not (use_dist and world_size > 1 and xs[0].is_cuda):
            res = fn(*xs)
            return res if isinstance(res, tuple) else (res,)
        k_tot = xs[0].shape[0]
        chunk = (k_tot + world_size - 1) // world_size
        k_pad = chunk * world_size
        padded = [
            torch.cat((x, x[:1].expand(k_pad - k_tot, -1, -1)), dim=0) if k_pad > k_tot else x
            for x in xs
        ]
        s0, s1 = my_rank * chunk, (my_rank + 1) * chunk
        loc_res = fn(*(p[s0:s1] for p in padded))
        loc_tup = loc_res if isinstance(loc_res, tuple) else (loc_res,)
        outs: list[torch.Tensor] = []
        for p_in, loc_t in zip(padded, loc_tup):
            dt = comm_dtype if comm_dtype is not None else loc_t.dtype
            gathered = torch.empty((k_pad, *loc_t.shape[1:]), device=loc_t.device, dtype=dt)
            dist.all_gather_into_tensor(gathered, loc_t.to(dt).contiguous(), group=process_group)
            outs.append(gathered[:k_tot])
        return tuple(outs)

    def _apply_muon_step_(
        self,
        params: list[nn.Parameter],
        updates: list[torch.Tensor],
        scales: list[float],
        lr: float,
        wd: float,
        clip_t: Optional[torch.Tensor],
    ) -> None:
        tgts_f32: list[torch.Tensor] = []
        u_f32: list[torch.Tensor] = []
        sc_f32: list[float] = []
        copy_dst: list[nn.Parameter] = []
        copy_src: list[torch.Tensor] = []
        for px, ux, step_sc in zip(params, updates, scales):
            tgt = self._get_fp32_target(px)
            if tgt.dtype == torch.float32:
                tgts_f32.append(tgt)
                u_f32.append(ux)
                sc_f32.append(step_sc)
                if tgt is not px:
                    copy_dst.append(px)
                    copy_src.append(tgt)
            else:
                ux_c = (ux * clip_t.to(ux.device)) if clip_t is not None else ux
                if wd != 0.0:
                    tgt.mul_(1.0 - lr * wd)
                tgt.add_(ux_c.to(tgt.dtype), alpha=step_sc)
                self._sync_lowp_param_(px, tgt)
        if len(tgts_f32) > 0:
            scaled_u = torch._foreach_mul(u_f32, sc_f32)
            if clip_t is not None:
                self._foreach_scale_0d_(scaled_u, clip_t)
            if wd != 0.0:
                torch._foreach_mul_(tgts_f32, 1.0 - lr * wd)
            torch._foreach_add_(tgts_f32, scaled_u)
        self._sync_lowp_params_batch_(copy_dst, copy_src)

    @torch.no_grad()
    def _retract_batched_real_3d(
        self,
        batch_t: torch.Tensor,
        p_steps: int,
        allow_bf16_cuda: bool,
        use_dist: bool,
        world_size: int,
        my_rank: int,
    ) -> torch.Tensor:
        out_dt = scalar_accum_dtype(batch_t.dtype)
        use_bf16 = allow_bf16_cuda and batch_t.is_cuda and not is_fp64_dtype(batch_t.dtype)
        work = batch_t.to(torch.bfloat16) if use_bf16 else batch_t
        (out,) = self._dist_map_3d(
            (work,),
            lambda x: dyadic_polar_retract_3d(x, steps=p_steps, allow_svd_fallback=False).to(out_dt),
            use_dist,
            world_size,
            my_rank,
            comm_dtype=out_dt,
            process_group=self.process_group,
        )
        return out.to(out_dt)

    @torch.no_grad()
    def _fast_stiefel_retract_real_3d(
        self,
        batch_t: torch.Tensor,
        p_steps: int,
        allow_fast_ns: bool,
        allow_bf16: bool,
        use_dist: bool,
        world_size: int,
        my_rank: int,
    ) -> torch.Tensor:
        if not (allow_fast_ns and batch_t.is_cuda and batch_t.dtype == torch.float32):
            ret = self._retract_batched_real_3d(
                batch_t, max(5, p_steps), allow_bf16, use_dist, world_size, my_rank
            )
            return self._polish_real_3d_fp32(ret, steps=2) if allow_bf16 else ret
        (out,) = self._dist_map_3d(
            (batch_t,),
            lambda x: self._polish_real_3d_fp32(x, steps=3, allow_bf16_pre=True),
            use_dist,
            world_size,
            my_rank,
            process_group=self.process_group,
        )
        return out

    @torch.no_grad()
    def _sync_maintained_stiefel_ports_(
        self,
        p_steps: int,
        use_dist: bool,
        world_size: int,
        my_rank: int,
    ) -> None:
        lr_max = max(
            (float(g.get("lr", g.get("lr_muon", 0.0))) for g in self.param_groups),
            default=0.0,
        )
        real_groups: dict[
            Tuple[int, int, torch.device, torch.dtype],
            list[Tuple[Any, nn.Parameter, torch.Tensor, bool, float]],
        ] = {}
        complex_groups: dict[
            Tuple[int, int, torch.device, torch.dtype],
            list[Tuple[Any, torch.Tensor, torch.Tensor, int, bool, float]],
        ] = {}
        for ref in self._stiefel_port_refs:
            port = ref()
            if port is None or not port.stiefel:
                continue
            if port.algebra == "real":
                tgt = self._get_fp32_target(port.weight)
                r0, c0 = tgt.shape[0], tgt.shape[1]
                aspect = math.sqrt(max(1.0, float(r0) / float(max(1, c0))))
                is_tr = r0 > c0
                key_r = (min(r0, c0), max(r0, c0), tgt.device, tgt.dtype)
                real_groups.setdefault(key_r, []).append((port, port.weight, tgt, is_tr, aspect))
            elif port.algebra in ("complex_band", "complex_3gemm"):
                tr = self._get_fp32_target(port.w_real)
                ti = self._get_fp32_target(port.w_imag)
                is_2d = tr.ndim == 2
                tr3 = tr.unsqueeze(0) if is_2d else tr
                aspect_c = math.sqrt(max(1.0, float(tr3.shape[1]) / float(max(1, tr3.shape[2]))))
                complex_groups.setdefault(
                    (tr3.shape[1], tr3.shape[2], tr.device, tr.dtype), []
                ).append((port, tr, ti, tr3.shape[0], is_2d, aspect_c))
            else:
                tq = self._get_fp32_target(port.q_weight)
                tq.copy_(quaternion_polar_retract(tq, steps=max(5, p_steps)))
                self._sync_lowp_param_(port.q_weight, tq)
                port._maintained_on_stiefel = True
                port.invalidate_cache()
                port.mark_stiefel_verified()

        for (_, _, c_dev, c_dt_raw), c_items in complex_groups.items():
            max_c_aspect = max((it[5] for it in c_items), default=1.0)
            allow_fast_c = (lr_max * max_c_aspect) <= 0.12
            r_cat = torch.cat([it[1].unsqueeze(0) if it[4] else it[1] for it in c_items], dim=0)
            i_cat = torch.cat([it[2].unsqueeze(0) if it[4] else it[2] for it in c_items], dim=0)
            use_bf16 = c_dev.type == "cuda" and not is_fp64_dtype(c_dt_raw)
            if allow_fast_c and c_dev.type == "cuda" and r_cat.dtype == torch.float32:
                ur_cat, ui_cat = self._dist_map_3d(
                    (r_cat, i_cat),
                    lambda rx, ix: self._polish_complex_3d_fp32(rx, ix, steps=3, allow_bf16_pre=True),
                    use_dist,
                    world_size,
                    my_rank,
                    process_group=self.process_group,
                )
            else:
                c_dt = torch.bfloat16 if use_bf16 else None
                ur_cat, ui_cat = complex_polar_retract_3d(
                    r_cat, i_cat, steps=max(5, p_steps), compute_dtype=c_dt
                )
                if use_bf16:
                    ur_cat, ui_cat = self._polish_complex_3d_fp32(
                        ur_cat.to(torch.float32), ui_cat.to(torch.float32), steps=2
                    )
            off = 0
            lowp_ps_c: list[nn.Parameter] = []
            lowp_tgts_c: list[torch.Tensor] = []
            for port, tr, ti, b_cnt, is_2d, _ in c_items:
                ur_s = ur_cat[off : off + b_cnt]
                ui_s = ui_cat[off : off + b_cnt]
                if is_2d:
                    ur_s, ui_s = ur_s.squeeze(0), ui_s.squeeze(0)
                tr.copy_(ur_s.to(tr.dtype))
                ti.copy_(ui_s.to(ti.dtype))
                if tr is not port.w_real:
                    lowp_ps_c.append(port.w_real)
                    lowp_ps_c.append(port.w_imag)
                    lowp_tgts_c.append(tr)
                    lowp_tgts_c.append(ti)
                off += b_cnt
            self._sync_lowp_params_batch_(lowp_ps_c, lowp_tgts_c)
            for port, _, _, _, _, _ in c_items:
                port._maintained_on_stiefel = True
                port.invalidate_cache()
                port.mark_stiefel_verified()

        max_batch_elems = 32 * 1024 * 1024
        for (d_min, d_max, dev, dt), items in real_groups.items():
            max_r_aspect = max((it[4] for it in items), default=1.0)
            allow_fast_r = (lr_max * max_r_aspect) <= 0.12
            allow_bf16 = dev.type == "cuda" and not is_fp64_dtype(dt)
            mat_elems = max(1, d_min * d_max)
            chunk_k = max(1, max_batch_elems // mat_elems)
            lowp_ps_r: list[nn.Parameter] = []
            lowp_tgts_r: list[torch.Tensor] = []
            for start_i in range(0, len(items), chunk_k):
                sub = items[start_i : start_i + chunk_k]
                stacked = torch.stack([it[2].T if it[3] else it[2] for it in sub], dim=0)
                ret = self._fast_stiefel_retract_real_3d(
                    stacked, p_steps, allow_fast_r, allow_bf16, use_dist, world_size, my_rank
                )
                for idx, (_, p_w, tgt, is_tr, _) in enumerate(sub):
                    r_mat = ret[idx].T if is_tr else ret[idx]
                    tgt.copy_(r_mat.to(tgt.dtype))
                    if tgt is not p_w:
                        lowp_ps_r.append(p_w)
                        lowp_tgts_r.append(tgt)
            self._sync_lowp_params_batch_(lowp_ps_r, lowp_tgts_r)
            for port, _, _, _, _ in items:
                port._maintained_on_stiefel = True
                port.invalidate_cache()
                port.mark_stiefel_verified()

        for m_ref in self._stiefel_moe_refs:
            ffn = m_ref()
            if ffn is None or not ffn.stiefel_experts:
                continue
            for p_exp in (ffn.moe_gate, ffn.moe_up, ffn.moe_down):
                tgt = self._get_fp32_target(p_exp)
                aspect_e = math.sqrt(max(1.0, float(tgt.shape[-2]) / float(max(1, tgt.shape[-1]))))
                allow_fast_e = (lr_max * aspect_e) <= 0.12
                allow_bf16 = tgt.is_cuda and not is_fp64_dtype(p_exp.dtype)
                ret_e = self._fast_stiefel_retract_real_3d(
                    tgt, p_steps, allow_fast_e, allow_bf16, use_dist, world_size, my_rank
                )
                tgt.copy_(ret_e.to(tgt.dtype))
                self._sync_lowp_param_(p_exp, tgt)
            ffn._maintained_on_stiefel = True
            ffn.mark_stiefel_verified()

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        self._sync_coalesced_moe_counts_()

        # 1. Scale-invariant angular-momentum norm across Muon ports (caching FP32 grads once)
        ang_sq_sum: Optional[torch.Tensor] = None
        adam_ang_sq_sum: Optional[torch.Tensor] = None
        grad_f32_map: dict[int, torch.Tensor] = {}
        for group in self.param_groups:
            is_mu = group["kind"] == "muon"
            by_dev: dict[torch.device, Tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
            for p in group["params"]:
                if p.grad is None:
                    continue
                w_ref = self._get_fp32_target(p) if p.dtype in (torch.float16, torch.bfloat16) else p.detach()
                w_f32 = w_ref if w_ref.dtype == torch.float32 else w_ref.to(torch.float32)
                g_det = p.grad.detach()
                g_f32 = g_det if g_det.dtype == torch.float32 else g_det.to(torch.float32)
                grad_f32_map[id(p)] = g_f32
                pair_lists = by_dev.setdefault(w_f32.device, ([], []))
                pair_lists[0].append(w_f32)
                pair_lists[1].append(g_f32)
            for ws_d, gs_d in by_dev.values():
                w_norms = torch.stack(torch._foreach_norm(ws_d, 2))
                g_norms = torch.stack(torch._foreach_norm(gs_d, 2))
                w_sqs = w_norms * w_norms
                g_sqs = g_norms * g_norms
                if is_mu:
                    prod = (w_sqs * g_sqs).sum()
                    ang_sq_sum = prod if ang_sq_sum is None else (ang_sq_sum + prod.to(ang_sq_sum.device))
                else:
                    prod_a = (w_sqs.clamp_min(1.0) * g_sqs).sum()
                    adam_ang_sq_sum = (
                        prod_a if adam_ang_sq_sum is None else (adam_ang_sq_sum + prod_a.to(adam_ang_sq_sum.device))
                    )

        ang_norm_t = ang_sq_sum.sqrt() if ang_sq_sum is not None else None
        self._last_ang_norm_t = ang_norm_t.detach() if ang_norm_t is not None else None
        max_ang = float(self.defaults["max_ang_norm"])
        clip_muon_t: Optional[torch.Tensor] = None
        clip_adam_t: Optional[torch.Tensor] = None
        if max_ang > 0.0:
            if ang_norm_t is not None:
                clip_muon_t = (max_ang / ang_norm_t.clamp_min(1e-12)).clamp_max(1.0)
            if ang_norm_t is not None and adam_ang_sq_sum is not None:
                eff_adam_norm = torch.where(
                    ang_norm_t > 1e-12,
                    ang_norm_t,
                    adam_ang_sq_sum.to(ang_norm_t.device).sqrt(),
                )
                clip_adam_t = (max_ang / eff_adam_norm.clamp_min(1e-12)).clamp_max(1.0)
            elif ang_norm_t is not None:
                clip_adam_t = clip_muon_t
            elif adam_ang_sq_sum is not None:
                clip_adam_t = (max_ang / adam_ang_sq_sum.sqrt().clamp_min(1e-12)).clamp_max(1.0)

        pg = self.process_group
        use_dist = (
            self.defaults["dist_shard"]
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size(pg) > 1
        )
        world_size = dist.get_world_size(pg) if use_dist else 1
        my_rank = dist.get_rank(pg) if use_dist else 0

        for group in self.param_groups:
            wd = float(group.get("weight_decay", self.defaults["weight_decay"]))
            if group["kind"] == "muon":
                lr = float(group.get("lr", group["lr_muon"]))
                mom = float(group["momentum"])
                p_steps = int(group["polar_steps"])
                use_pi = bool(group["pi_momentum"])

                # Separate paired complex ports from real/quaternion ports
                single_params: list[nn.Parameter] = []
                single_grads: list[torch.Tensor] = []
                single_bufs: list[torch.Tensor] = []

                complex_pairs_active: list[Tuple[nn.Parameter, nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []

                for p in group["params"]:
                    if id(p) in self._complex_imag_ids:
                        continue
                    if id(p) in self._complex_partner:
                        p_im = self._complex_partner[id(p)]
                        if p.grad is None or p_im.grad is None:
                            continue
                        gr = grad_f32_map[id(p)]
                        gi = grad_f32_map[id(p_im)]
                        st_r, st_i = self.state[p], self.state[p_im]
                        if "momentum_buffer" not in st_r:
                            st_r["momentum_buffer"] = torch.zeros_like(gr)
                        if "momentum_buffer" not in st_i:
                            st_i["momentum_buffer"] = torch.zeros_like(gi)
                        br = st_r["momentum_buffer"]
                        bi = st_i["momentum_buffer"]
                        complex_pairs_active.append((p, p_im, gr, gi, br, bi))
                        continue

                    if p.grad is None:
                        continue
                    g = grad_f32_map[id(p)]
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    buf = st["momentum_buffer"]
                    single_params.append(p)
                    single_grads.append(g)
                    single_bufs.append(buf)

                if use_pi:
                    if len(single_bufs) > 0:
                        proj_pre = _batched_pi_halfspace_project(single_bufs, single_grads)
                        torch._foreach_copy_(single_bufs, proj_pre)
                    if len(complex_pairs_active) > 0:
                        cb_cats = [
                            torch.cat((x[4].reshape(-1), x[5].reshape(-1)))
                            for x in complex_pairs_active
                        ]
                        cg_cats = [
                            torch.cat((x[2].reshape(-1), x[3].reshape(-1)))
                            for x in complex_pairs_active
                        ]
                        c_proj_pre = _batched_pi_halfspace_project(cb_cats, cg_cats)
                        c_dst: list[torch.Tensor] = []
                        c_src: list[torch.Tensor] = []
                        for (_, _, _, _, br, bi), bc in zip(complex_pairs_active, c_proj_pre):
                            n_r = br.numel()
                            c_dst.append(br)
                            c_dst.append(bi)
                            c_src.append(bc[:n_r].view_as(br))
                            c_src.append(bc[n_r:].view_as(bi))
                        torch._foreach_copy_(c_dst, c_src)

                # Update momentum buffers via _foreach where non-empty (clipping outlier spikes into momentum)
                if len(single_bufs) > 0:
                    s_grads_mom = single_grads
                    if clip_muon_t is not None:
                        s_grads_mom = [g.clone() for g in single_grads]
                        self._foreach_scale_0d_(s_grads_mom, clip_muon_t)
                    torch._foreach_mul_(single_bufs, mom)
                    torch._foreach_add_(single_bufs, s_grads_mom, alpha=1.0 - mom)
                if len(complex_pairs_active) > 0:
                    c_bufs = [x[4] for x in complex_pairs_active] + [x[5] for x in complex_pairs_active]
                    c_grads = [x[2] for x in complex_pairs_active] + [x[3] for x in complex_pairs_active]
                    if clip_muon_t is not None:
                        c_grads = [g.clone() for g in c_grads]
                        self._foreach_scale_0d_(c_grads, clip_muon_t)
                    torch._foreach_mul_(c_bufs, mom)
                    torch._foreach_add_(c_bufs, c_grads, alpha=1.0 - mom)

                # Retract complex pairs jointly via batched complex_polar_retract_3d
                if len(complex_pairs_active) > 0:
                    c_groups: dict[Tuple[int, int, torch.device, bool], list[Tuple[int, int, bool]]] = {}
                    for c_idx, (pr, pi_p, gr, gi, br, bi) in enumerate(complex_pairs_active):
                        is_2d = br.ndim == 2
                        b3 = br.unsqueeze(0) if is_2d else br
                        is_f64 = is_fp64_dtype(pr.dtype)
                        c_groups.setdefault((b3.shape[1], b3.shape[2], br.device, is_f64), []).append(
                            (c_idx, b3.shape[0], is_2d)
                        )
                    c_updates: list[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(complex_pairs_active)
                    for (_, _, c_dev, is_f64), entries in c_groups.items():
                        r_cat = torch.cat(
                            [
                                complex_pairs_active[i][4].unsqueeze(0)
                                if is_2d
                                else complex_pairs_active[i][4]
                                for i, _, is_2d in entries
                            ],
                            dim=0,
                        )
                        i_cat = torch.cat(
                            [
                                complex_pairs_active[i][5].unsqueeze(0)
                                if is_2d
                                else complex_pairs_active[i][5]
                                for i, _, is_2d in entries
                            ],
                            dim=0,
                        )
                        c_dt = torch.bfloat16 if (c_dev.type == "cuda" and not is_f64) else None
                        out_c_dt = r_cat.dtype if is_f64 else torch.float32
                        ur_cat, ui_cat = self._dist_map_3d(
                            (r_cat, i_cat),
                            lambda rx, ix, _dt=c_dt, _odt=out_c_dt: tuple(
                                t.to(_odt)
                                for t in complex_polar_retract_3d(
                                    rx, ix, steps=p_steps, compute_dtype=_dt
                                )
                            ),
                            use_dist,
                            world_size,
                            my_rank,
                            comm_dtype=out_c_dt,
                            process_group=self.process_group,
                        )
                        off = 0
                        for i_orig, b_cnt, is_2d in entries:
                            ur_s = ur_cat[off : off + b_cnt]
                            ui_s = ui_cat[off : off + b_cnt]
                            if is_2d:
                                ur_s, ui_s = ur_s.squeeze(0), ui_s.squeeze(0)
                            c_updates[i_orig] = (ur_s.to(torch.float32), ui_s.to(torch.float32))
                            off += b_cnt

                    if use_pi:
                        cu_cats = [
                            torch.cat((pair_u[0].reshape(-1), pair_u[1].reshape(-1)))
                            for pair_u in c_updates
                            if pair_u is not None
                        ]
                        cg_cats2 = [
                            torch.cat((x[2].reshape(-1), x[3].reshape(-1)))
                            for x in complex_pairs_active
                        ]
                        cu_post = _batched_pi_halfspace_project(cu_cats, cg_cats2)
                        for c_idx, bc_u in enumerate(cu_post):
                            pair_u0 = c_updates[c_idx]
                            assert pair_u0 is not None
                            n_r = pair_u0[0].numel()
                            c_updates[c_idx] = (
                                bc_u[:n_r].view_as(pair_u0[0]),
                                bc_u[n_r:].view_as(pair_u0[1]),
                            )

                    c_params_flat: list[nn.Parameter] = []
                    c_u_flat: list[torch.Tensor] = []
                    c_scales_flat: list[float] = []
                    for c_idx, (pr, pi_p, _, _, _, _) in enumerate(complex_pairs_active):
                        pair_u = c_updates[c_idx]
                        assert pair_u is not None
                        ur, ui = pair_u
                        aspect = math.sqrt(max(1.0, float(pr.shape[-2]) / float(max(1, pr.shape[-1]))))
                        step_sc = -lr * aspect
                        c_params_flat.extend((pr, pi_p))
                        c_u_flat.extend((ur, ui))
                        c_scales_flat.extend((step_sc, step_sc))
                    self._apply_muon_step_(c_params_flat, c_u_flat, c_scales_flat, lr, wd, clip_muon_t)

                # Retract real 2D/3D (canonicalized across transpose shapes + memory-capped) and quaternion ports
                u_updates: list[Optional[torch.Tensor]] = [None] * len(single_params)
                shape_groups_2d: dict[Tuple[int, int, torch.device, bool], list[Tuple[int, bool]]] = {}
                shape_groups_3d: dict[Tuple[int, int, torch.device, bool], list[Tuple[int, int, bool]]] = {}
                other_indices: list[int] = []
                for idx, (p_s, buf) in enumerate(zip(single_params, single_bufs)):
                    is_q = self._is_quaternion_param(p_s)
                    is_f64 = is_fp64_dtype(p_s.dtype)
                    if buf.ndim == 2:
                        r0, c0 = buf.shape[0], buf.shape[1]
                        shape_groups_2d.setdefault(
                            (min(r0, c0), max(r0, c0), buf.device, is_f64), []
                        ).append((idx, r0 > c0))
                    elif buf.ndim == 3 and not is_q:
                        r0, c0 = buf.shape[1], buf.shape[2]
                        shape_groups_3d.setdefault(
                            (min(r0, c0), max(r0, c0), buf.device, is_f64), []
                        ).append((idx, buf.shape[0], r0 > c0))
                    else:
                        other_indices.append(idx)

                max_retract_elems = 64 * 1024 * 1024
                for (d_min, d_max, dev_2d, is_f64), entries_2d in shape_groups_2d.items():
                    allow_bf16 = dev_2d.type == "cuda" and not is_f64
                    if len(entries_2d) == 1 and not (use_dist and world_size > 1):
                        i0, _ = entries_2d[0]
                        b_in = single_bufs[i0].to(torch.bfloat16) if allow_bf16 else single_bufs[i0]
                        u_updates[i0] = dyadic_polar_retract_2d(
                            b_in, steps=p_steps, allow_svd_fallback=False
                        ).to(torch.float32)
                    else:
                        mat_elems = max(1, d_min * d_max)
                        chunk_k = max(1, max_retract_elems // mat_elems)
                        for s_pos in range(0, len(entries_2d), chunk_k):
                            sub_2d = entries_2d[s_pos : s_pos + chunk_k]
                            stacked = torch.stack(
                                [single_bufs[i].T if is_tr else single_bufs[i] for i, is_tr in sub_2d],
                                dim=0,
                            )
                            ret_3d = self._retract_batched_real_3d(
                                stacked, p_steps, allow_bf16, use_dist, world_size, my_rank
                            )
                            for k_pos, (i_orig, is_tr) in enumerate(sub_2d):
                                u_updates[i_orig] = ret_3d[k_pos].T if is_tr else ret_3d[k_pos]

                for (d_min, d_max, dev_3d, is_f64), entries_3d in shape_groups_3d.items():
                    allow_bf16 = dev_3d.type == "cuda" and not is_f64
                    max_slices = max(1, max_retract_elems // max(1, d_min * d_max))

                    def _flush_3d_batch(batch_items: list[Tuple[int, int, bool]], _bf16: bool = allow_bf16) -> None:
                        cat_3d = (
                            (
                                single_bufs[batch_items[0][0]].transpose(-2, -1)
                                if batch_items[0][2]
                                else single_bufs[batch_items[0][0]]
                            )
                            if len(batch_items) == 1
                            else torch.cat(
                                [
                                    single_bufs[i].transpose(-2, -1) if is_tr else single_bufs[i]
                                    for i, _, is_tr in batch_items
                                ],
                                dim=0,
                            )
                        )
                        ret_cat = self._retract_batched_real_3d(
                            cat_3d, p_steps, _bf16, use_dist, world_size, my_rank
                        )
                        offset = 0
                        for i_orig, b_cnt, is_tr in batch_items:
                            sl = ret_cat[offset : offset + b_cnt]
                            u_updates[i_orig] = sl.transpose(-2, -1) if is_tr else sl
                            offset += b_cnt

                    cur_batch: list[Tuple[int, int, bool]] = []
                    cur_slices = 0
                    for entry in entries_3d:
                        if len(cur_batch) > 0 and (cur_slices + entry[1]) > max_slices:
                            _flush_3d_batch(cur_batch)
                            cur_batch = []
                            cur_slices = 0
                        cur_batch.append(entry)
                        cur_slices += entry[1]
                    if len(cur_batch) > 0:
                        _flush_3d_batch(cur_batch)

                for q_pos, idx in enumerate(other_indices):
                    p_s = single_params[idx]
                    buf = single_bufs[idx]
                    is_q = self._is_quaternion_param(p_s)
                    if use_dist and world_size > 1:
                        owner = q_pos % world_size
                        u_fp32 = (
                            self._retract_buffer(buf, polar_steps=p_steps, is_quaternion=is_q).to(torch.float32)
                            if owner == my_rank
                            else torch.empty_like(buf, dtype=torch.float32)
                        )
                        dist.broadcast(u_fp32, src=owner, group=self.process_group)
                        u_updates[idx] = u_fp32
                    else:
                        u_updates[idx] = self._retract_buffer(
                            buf, polar_steps=p_steps, is_quaternion=is_q
                        ).to(torch.float32)

                u_list_f32 = [u_opt for u_opt in u_updates if u_opt is not None]
                u_post_list = (
                    _batched_pi_halfspace_project(u_list_f32, single_grads)
                    if use_pi
                    else u_list_f32
                )
                s_scales: list[float] = []
                for p in single_params:
                    if self._is_quaternion_param(p):
                        rows, cols = p.shape[0] * 4, p.shape[1] * 4
                    elif p.ndim == 3:
                        rows, cols = p.shape[-2], p.shape[-1]
                    else:
                        rows, cols = p.shape[0], p.shape[1]
                    s_scales.append(-lr * math.sqrt(max(1.0, float(rows) / float(max(1, cols)))))
                self._apply_muon_step_(single_params, u_post_list, s_scales, lr, wd, clip_muon_t)
            else:
                lr = float(group.get("lr", group["lr_adam"]))
                b1, b2 = group["betas"]
                # Group active AdamW parameters by (device, target_dtype, step) for _foreach execution
                adam_buckets: dict[Tuple[torch.device, torch.dtype, int], list[Tuple[nn.Parameter, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g_raw = grad_f32_map[id(p)]
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["exp_avg"] = torch.zeros_like(g_raw)
                        st["exp_avg_sq"] = torch.zeros_like(g_raw)
                    st["step"] += 1
                    tgt = self._get_fp32_target(p)
                    key = (tgt.device, tgt.dtype, int(st["step"]))
                    adam_buckets.setdefault(key, []).append((p, tgt, g_raw, st["exp_avg"], st["exp_avg_sq"]))

                for (_, tgt_dt, t_step), items_b in adam_buckets.items():
                    ps_b = [x[0] for x in items_b]
                    tgts_b = [x[1] for x in items_b]
                    gs_b = [x[2] for x in items_b]
                    if clip_adam_t is not None:
                        gs_b = [g.clone() for g in gs_b]
                        self._foreach_scale_0d_(gs_b, clip_adam_t)
                    m1s_b = [x[3] for x in items_b]
                    m2s_b = [x[4] for x in items_b]

                    torch._foreach_mul_(m1s_b, b1)
                    torch._foreach_add_(m1s_b, gs_b, alpha=1.0 - b1)
                    torch._foreach_mul_(m2s_b, b2)
                    torch._foreach_addcmul_(m2s_b, gs_b, gs_b, value=1.0 - b2)

                    bc1 = 1.0 - (b1**t_step)
                    bc2 = 1.0 - (b2**t_step)
                    inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)
                    denoms = torch._foreach_sqrt(m2s_b)
                    torch._foreach_mul_(denoms, inv_sqrt_bc2)
                    torch._foreach_add_(denoms, 1e-8)

                    if wd != 0.0:
                        torch._foreach_mul_(tgts_b, 1.0 - lr * wd)
                    step_size = -lr / bc1
                    if tgt_dt == torch.float32:
                        torch._foreach_addcdiv_(tgts_b, m1s_b, denoms, value=step_size)
                    else:
                        m1_cast = [m.to(tgt_dt) for m in m1s_b]
                        den_cast = [d.to(tgt_dt) for d in denoms]
                        torch._foreach_addcdiv_(tgts_b, m1_cast, den_cast, value=step_size)

                    a_copy_dst = [px for px, tgtx in zip(ps_b, tgts_b) if tgtx is not px]
                    a_copy_src = [tgtx for px, tgtx in zip(ps_b, tgts_b) if tgtx is not px]
                    self._sync_lowp_params_batch_(a_copy_dst, a_copy_src)

        self._sync_maintained_stiefel_ports_(
            int(self.defaults["polar_steps"]), use_dist, world_size, my_rank
        )
        return loss


class TwoClockScheduler:
    """Two-clock `Diff+(tau)` scheduler warming/cooling slow scalars more gently than fast fiber matrices (`Ch14B`)."""

    def __init__(
        self,
        optimizer: ConserverOptimizer,
        total_steps: int,
        warmup_steps: int = 100,
        schedule: str = "wsd",
        decay_fraction: float = 0.2,
        min_lr_ratio: float = 0.1,
    ) -> None:
        if schedule not in ("wsd", "cosine"):
            raise ValueError(f"Unsupported schedule={schedule!r}, expected 'wsd' or 'cosine'.")
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(0, int(warmup_steps))
        self.schedule = str(schedule)
        self.decay_fraction = float(decay_fraction)
        self.min_lr_ratio = float(min_lr_ratio)
        self.slow_min_lr_ratio = math.sqrt(max(0.0, min(1.0, self.min_lr_ratio)))
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.step_count = 0

    def lr_multiplier(self, step: int) -> float:
        """Fast fiber-matrix (`muon`) multiplier."""
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return float(s + 1) / float(self.warmup_steps)
        if s >= self.total_steps:
            return self.min_lr_ratio

        if self.schedule == "cosine":
            span = max(1, self.total_steps - self.warmup_steps)
            prog = float(s - self.warmup_steps) / float(span)
            cos_val = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos_val

        if self.decay_fraction <= 0.0:
            return 1.0
        decay_steps = max(1, int(round(self.total_steps * self.decay_fraction)))
        decay_start = max(self.warmup_steps, self.total_steps - decay_steps)
        if s < decay_start:
            return 1.0
        prog = float(s - decay_start) / float(max(1, self.total_steps - decay_start))
        cos_cool = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cos_cool

    def slow_lr_multiplier(self, step: int) -> float:
        """Slow scalar/offset (`adam`) multiplier warming and cooling more gently (`Ch14B`)."""
        s = max(0, int(step))
        fast_m = self.lr_multiplier(s)
        if self.warmup_steps > 0 and s < self.warmup_steps:
            return self.slow_min_lr_ratio + (1.0 - self.slow_min_lr_ratio) * fast_m
        if fast_m >= 1.0 - 1e-12:
            return 1.0
        denom = max(1e-12, 1.0 - self.min_lr_ratio)
        cool_frac = (fast_m - self.min_lr_ratio) / denom
        return self.slow_min_lr_ratio + (1.0 - self.slow_min_lr_ratio) * cool_frac

    def step(self) -> float:
        fast_mult = self.lr_multiplier(self.step_count)
        slow_mult = self.slow_lr_multiplier(self.step_count)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            mult = slow_mult if group.get("kind") == "adam" else fast_mult
            group["lr"] = base_lr * mult
        self.step_count += 1
        return fast_mult

    def get_last_lr(self) -> list[float]:
        """Returns the current learning rate of each parameter group."""
        return [float(g["lr"]) for g in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        """Serializes scheduler state so checkpoint resume preserves exact step and warmup phase."""
        return {
            "total_steps": int(self.total_steps),
            "warmup_steps": int(self.warmup_steps),
            "schedule": str(self.schedule),
            "decay_fraction": float(self.decay_fraction),
            "min_lr_ratio": float(self.min_lr_ratio),
            "slow_min_lr_ratio": float(self.slow_min_lr_ratio),
            "base_lrs": [float(x) for x in self.base_lrs],
            "step_count": int(self.step_count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restores scheduler step count and synchronizes parameter-group learning rates."""
        if "base_lrs" in state and len(state["base_lrs"]) == len(self.base_lrs):
            self.base_lrs = [float(x) for x in state["base_lrs"]]
        self.step_count = max(0, int(state.get("step_count", 0)))
        ref_step = max(0, self.step_count - 1)
        fast_mult = self.lr_multiplier(ref_step)
        slow_mult = self.slow_lr_multiplier(ref_step)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            mult = slow_mult if group.get("kind") == "adam" else fast_mult
            group["lr"] = base_lr * mult

    @staticmethod
    def effective_gibbs_temperature(lr: float, batch_size: int, grad_variance: float = 1.0) -> float:
        """Computes `T_eff = (sigma^2 / 2) * (lr / B)`, invariant under `(k * lr, k * B)` (`Ch14B`)."""
        return 0.5 * float(grad_variance) * (float(lr) / float(max(1, batch_size)))

    @staticmethod
    def action_ema_decay(dt: float, rate: float = 1.0) -> float:
        """Reparameterization-invariant `Diff+(tau)` EMA retention `1 - c_ema * dt` (`Ch14B`)."""
        return max(0.0, min(1.0, 1.0 - float(rate) * float(dt)))


@torch.no_grad()
def balance_synaptic_gauges_(
    model: nn.Module,
    ema_model: Optional[nn.Module] = None,
    ema_tracker: Optional["ConserverEMA"] = None,
) -> dict[str, float]:
    """Closed-form `GL` synaptic gauge balancing across `(v_up, o_proj)`, `(w_up, w_down)`, and `moe` (`Ch04C`).

    Minimizes combined Frobenius weight energy `||W_in||_F^2 + ||W_out||_F^2` along exact scalar
    gauge orbits while scaling rational `tau_u` homogeneously so forward logits remain invariant.
    When `ema_model` or `ema_tracker` is provided, co-applies the identical scalar factor `s` so
    live and EMA parameters stay in the same gauge orbit without Euclidean EMA inflation (`Ch19`).
    """
    max_shift = 0.0
    ema_modules: Optional[dict[str, nn.Module]] = (
        dict(ema_model.named_modules()) if ema_model is not None else None
    )

    def _scale_shadow_key(key: str, factor: float) -> None:
        if ema_tracker is not None and key in ema_tracker.shadow:
            ema_tracker.shadow[key].mul_(factor)

    def _scale_buffer_key(key: str, factor: float) -> None:
        if ema_tracker is not None and key in ema_tracker.buffers:
            ema_tracker.buffers[key].mul_(factor)

    def _apply_pair_scale(p_in: Any, p_out: Any, s: float) -> None:
        p_in.gain.mul_(s)
        p_out.gain.div_(s)
        p_in.invalidate_cache()
        p_out.invalidate_cache()

    def _balance_pair(p_in: Any, p_out: Any) -> Optional[float]:
        w_in = float(p_in.effective_weight().norm().cpu())
        w_out = float(p_out.effective_weight().norm().cpu())
        if w_in <= 1e-12 or w_out <= 1e-12:
            return None
        s = math.sqrt(w_out / w_in)
        _apply_pair_scale(p_in, p_out, s)
        return s

    for mod_name, mod in model.named_modules():
        pfx = f"{mod_name}." if mod_name else ""
        ema_mod = ema_modules.get(mod_name) if ema_modules is not None else None
        if hasattr(mod, "v_up") and hasattr(mod, "o_proj"):
            s_vo = _balance_pair(mod.v_up, mod.o_proj)
            if s_vo is not None:
                if ema_mod is not None and hasattr(ema_mod, "v_up") and hasattr(ema_mod, "o_proj"):
                    _apply_pair_scale(ema_mod.v_up, ema_mod.o_proj, s_vo)
                _scale_shadow_key(f"{pfx}v_up.gain", s_vo)
                _scale_shadow_key(f"{pfx}o_proj.gain", 1.0 / s_vo)
                max_shift = max(max_shift, abs(s_vo - 1.0))

        if hasattr(mod, "num_experts") and hasattr(mod, "tau_u"):
            if int(mod.num_experts) == 1 and hasattr(mod, "w_up") and hasattr(mod, "w_down"):
                s_ff = _balance_pair(mod.w_up, mod.w_down)
                if s_ff is not None:
                    mod.tau_u = float(mod.tau_u) * s_ff
                    if ema_mod is not None and hasattr(ema_mod, "w_up") and hasattr(ema_mod, "w_down"):
                        _apply_pair_scale(ema_mod.w_up, ema_mod.w_down, s_ff)
                        if hasattr(ema_mod, "tau_u"):
                            ema_mod.tau_u = float(ema_mod.tau_u) * s_ff
                    _scale_shadow_key(f"{pfx}w_up.gain", s_ff)
                    _scale_shadow_key(f"{pfx}w_down.gain", 1.0 / s_ff)
                    _scale_buffer_key(f"{pfx}_tau_u_buf", s_ff)
                    max_shift = max(max_shift, abs(s_ff - 1.0))
            elif (
                int(mod.num_experts) > 1
                and hasattr(mod, "moe_up")
                and hasattr(mod, "moe_down")
                and not getattr(mod, "stiefel_experts", False)
            ):
                _, wu_eff, wd_eff = mod._effective_moe_weights()
                wu_raw = float(wu_eff.norm().cpu())
                wd_raw = float(wd_eff.norm().cpu())
                if wu_raw > 1e-12 and wd_raw > 1e-12:
                    s_moe = math.sqrt(wd_raw / wu_raw)
                    mod.moe_up.mul_(s_moe)
                    mod.moe_gain.div_(s_moe)
                    mod.tau_u = float(mod.tau_u) * s_moe
                    if getattr(mod, "shared_expert_weight", 0.0) > 0.0 and getattr(mod, "shared_up", None) is not None:
                        _apply_pair_scale(mod.shared_up, mod.shared_down, s_moe)
                    if ema_mod is not None:
                        if hasattr(ema_mod, "moe_up") and hasattr(ema_mod, "moe_gain"):
                            ema_mod.moe_up.mul_(s_moe)
                            ema_mod.moe_gain.div_(s_moe)
                        if hasattr(ema_mod, "tau_u"):
                            ema_mod.tau_u = float(ema_mod.tau_u) * s_moe
                        if (
                            getattr(ema_mod, "shared_expert_weight", 0.0) > 0.0
                            and getattr(ema_mod, "shared_up", None) is not None
                            and getattr(ema_mod, "shared_down", None) is not None
                        ):
                            _apply_pair_scale(ema_mod.shared_up, ema_mod.shared_down, s_moe)
                    _scale_shadow_key(f"{pfx}moe_up", s_moe)
                    _scale_shadow_key(f"{pfx}moe_gain", 1.0 / s_moe)
                    _scale_buffer_key(f"{pfx}_tau_u_buf", s_moe)
                    if getattr(mod, "shared_expert_weight", 0.0) > 0.0 and getattr(mod, "shared_up", None) is not None:
                        _scale_shadow_key(f"{pfx}shared_up.gain", s_moe)
                        _scale_shadow_key(f"{pfx}shared_down.gain", 1.0 / s_moe)
                    max_shift = max(max_shift, abs(s_moe - 1.0))
    if ema_model is not None:
        invalidate_model_caches_(ema_model)
    return {"max_scale_adjustment": max_shift}


def damped_verifier_log_distill(
    student_logits: torch.Tensor,
    verifier_logits: torch.Tensor,
    ref_logits: Optional[torch.Tensor] = None,
    alpha: float = 0.5,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Damped geometric-tilted verifier log-distillation (`0 < alpha <= 1`, `Ch14B`)."""
    a = min(1.0, max(0.0, float(alpha)))
    temp = max(1e-4, float(temperature))
    acc_dt = scalar_accum_dtype(student_logits.dtype)
    s_lp = F.log_softmax(student_logits.to(acc_dt) / temp, dim=-1)
    v_lp = F.log_softmax(verifier_logits.detach().to(acc_dt) / temp, dim=-1)
    tilted = ((1.0 - a) * F.log_softmax(ref_logits.detach().to(acc_dt) / temp, dim=-1) + a * v_lp) if ref_logits is not None else (a * v_lp)
    q_target = scalar_softmax(tilted, dim=-1)
    kl = scalar_sum(q_target * (F.log_softmax(tilted, dim=-1) - s_lp), dim=-1)
    return (kl.mean() * (temp * temp)).to(student_logits.dtype if student_logits.is_floating_point() else torch.float32)


def helmholtz_gibbs_loss(
    policy_logps: torch.Tensor,
    ref_logps: Optional[torch.Tensor] = None,
    rewards: Optional[torch.Tensor] = None,
    beta: float = 0.1,
    mode: str = "dpo",
    scale_by_std: bool = True,
) -> torch.Tensor:
    """Unified `Helmholtz-Gibbs` alignment objective via `R_{log Z}` gauge cancellation (`Ch16`)."""
    pol = promote_at_least_fp32(policy_logps)
    acc_dt = pol.dtype

    if mode == "sft":
        return -pol.mean()

    ref = torch.zeros_like(pol) if ref_logps is None else ref_logps.detach().to(acc_dt)
    log_ratio = pol - ref

    if mode == "dpo":
        if pol.shape[-1] != 2:
            raise ValueError(f"mode='dpo' expects shape (..., 2) [chosen, rejected], got {tuple(pol.shape)}.")
        margin = float(beta) * (log_ratio[..., 0] - log_ratio[..., 1])
        return -F.logsigmoid(margin).mean()

    if rewards is None:
        raise ValueError(f"mode={mode!r} requires rewards tensor.")
    rew = rewards.detach().to(acc_dt)

    if mode == "grpo":
        centered_r = rew - rew.mean(dim=-1, keepdim=True)
        adv = (centered_r / rew.std(dim=-1, keepdim=True, correction=0).clamp_min(1e-6)) if scale_by_std else centered_r
        pg_term = -(adv.detach() * pol)
        b_val = float(beta)
        if b_val == 0.0:
            return pg_term.mean()
        diff = (ref - pol).clamp(max=500.0 if is_fp64_dtype(acc_dt) else 80.0)
        kl_pen = b_val * (torch.exp(diff) - (ref - pol) - 1.0)
        return (pg_term + kl_pen).mean()

    if mode == "online_gibbs":
        target_logits = ref + rew / max(1e-6, float(beta))
        q_star = scalar_softmax(target_logits, dim=-1).detach()
        log_q_pol = F.log_softmax(pol, dim=-1)
        log_q_star = F.log_softmax(target_logits.detach(), dim=-1)
        return scalar_sum(q_star * (log_q_star - log_q_pol), dim=-1).mean()

    raise ValueError(f"Unsupported helmholtz_gibbs_loss mode: {mode!r}")


class ConservativeValueHead(nn.Module):
    """Curl-free process reward state potential `Phi(h)` eliminating cyclic reward hacking (`Ch16`)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.proj = nn.Linear(d_model, 1, bias=False)
        nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(float(d_model)))

    def potential(self, h: torch.Tensor) -> torch.Tensor:
        """Evaluates scalar state potential `Phi(h_t)` of shape `(...,)`."""
        hn = self.norm(h)
        return F.linear(hn, self.proj.weight.to(hn.dtype)).squeeze(-1)

    def prompt_anchored_potential(self, h_seq: torch.Tensor) -> torch.Tensor:
        """Prompt-relative potential `Phi_t - Phi_0` invariant to additive offsets (`Ch16`)."""
        phi = self.potential(h_seq)
        return phi - phi[..., 0:1]

    def step_rewards(
        self,
        h_seq: torch.Tensor,
        gamma: float = 1.0,
        prompt_anchored: bool = False,
    ) -> torch.Tensor:
        """Ng-Harada-Russell potential-based step rewards `r_t = gamma * Phi(s_t) - Phi(s_{t-1})` (`F5`, `Ch16`).

        Telescopes over horizon `T` to `gamma^T Phi(s_T) - Phi(s_0)` (or `gamma^T (Phi(s_T) - Phi(s_0))`
        when `prompt_anchored=True` with `gamma < 1.0`; at `gamma == 1.0`, `Phi_0` cancels identically).
        """
        phi = self.prompt_anchored_potential(h_seq) if prompt_anchored else self.potential(h_seq)
        return float(gamma) * phi[..., 1:] - phi[..., :-1]


def two_phase_port_unfreeze_step(
    model: nn.Module,
    step: int,
    phase1_steps: int,
) -> dict[str, int]:
    """Two-phase RL port unfreezing schedule (`Ch16`).

    For `step < phase1_steps`, freezes interior Stiefel fiber matrices while keeping fast
    calibration/routing/readout ports (`gain`, `b_sink`, `abstain_bias`, `router`, `value_head`,
    `lm_head`, `norm`) active; for `step >= phase1_steps`, unfreezes all parameters.
    """
    in_phase1 = int(step) < int(phase1_steps)
    trainable = 0
    frozen = 0
    fast_port_tokens = (
        ".gain",
        "b_sink",
        "abstain_bias",
        "router",
        "value_head",
        "lm_head",
        "norm.",
        "chiral_vec",
    )
    for name, p in model.named_parameters():
        if not in_phase1:
            p.requires_grad_(True)
            trainable += 1
        else:
            keep = any(tok in name for tok in fast_port_tokens)
            p.requires_grad_(keep)
            if keep:
                trainable += 1
            else:
                frozen += 1
    return {"trainable_params": trainable, "frozen_params": frozen}


def _combine_goal_weights(
    weights: torch.Tensor,
    goal_weights: Optional[torch.Tensor],
    spatial_dims: Tuple[int, ...],
) -> torch.Tensor:
    """Combines section measure weights with optional goal mask weights so masked cells get zero weight."""
    if goal_weights is None:
        return weights
    gw = goal_weights.detach().to(device=weights.device, dtype=weights.dtype)
    if gw.ndim == weights.ndim + 1 and gw.shape[-1] == 1:
        gw = gw.squeeze(-1)
    if gw.ndim == weights.ndim - 1:
        gw = gw.unsqueeze(0)
    gw = gw.clamp_min(0.0).expand_as(weights)
    comb = weights * gw
    if len(spatial_dims) == 0:
        return torch.where(comb > 1e-12, torch.ones_like(comb), torch.zeros_like(comb))
    denom = scalar_sum(comb, dim=spatial_dims, keepdim=True)
    return torch.where(denom > 1e-12, comb / denom.clamp_min(1e-12), torch.zeros_like(comb))


def _section_goal_cost(
    pred_values: torch.Tensor,
    goal_ref: torch.Tensor,
    weights: torch.Tensor,
    spatial_dims: Tuple[int, ...],
    goal_weights: Optional[torch.Tensor] = None,
    cost_mode: str = "cosine",
) -> torch.Tensor:
    """Computes per-sample measure-weighted state error (`cosine` / `chordal` or Euclidean `mse`)."""
    work_dt = goal_ref.dtype
    eff_w = _combine_goal_weights(weights, goal_weights, spatial_dims)
    if cost_mode in ("cosine", "chordal"):
        pred_u = F.normalize(pred_values.to(work_dt), dim=-1, eps=1e-8)
        err_cell = scalar_norm_sq(pred_u - goal_ref, dim=-1)
    elif cost_mode == "mse":
        err_cell = scalar_norm_sq(pred_values.to(work_dt) - goal_ref, dim=-1) / float(
            max(1, goal_ref.shape[-1])
        )
    else:
        raise ValueError(f"Unsupported cost_mode={cost_mode!r}, expected 'cosine', 'chordal', or 'mse'.")
    return scalar_sum(err_cell * eff_w, dim=spatial_dims)


def _repeat_batch_field(x: Any, bsz0: int, kc: int) -> Any:
    if not isinstance(x, torch.Tensor) or x.ndim == 0:
        return x
    if x.shape[0] == bsz0:
        return x.unsqueeze(0).expand(kc, *x.shape).reshape(kc * bsz0, *x.shape[1:])
    return x


def costate_mpc_plan(
    world_head: "SpatialWorldHead",
    start_sec: Section,
    goal_values: torch.Tensor,
    horizon: int = 4,
    steps: int = 8,
    lr: float = 0.25,
    action_bound: float = 1.0,
    goal_weights: Optional[torch.Tensor] = None,
    warm_start_actions: Optional[torch.Tensor] = None,
    mppi_samples: int = 0,
    mppi_std: float = 0.5,
    cost_mode: str = "cosine",
    min_horizon_cost: bool = False,
) -> Tuple[torch.Tensor, float]:
    """Pontryagin adjoint model-predictive action planner over `SpatialWorldHead` (`Ch16`).

    Supports continuous bounded `SO(d)` control (`world_head.action_dim > 0`, 1 rollout pass per
    horizon step via `algebraic_spherical_gate`) and discrete action relaxation (`num_actions > 0`).
    """
    act_dim = int(getattr(world_head, "action_dim", 0))
    n_act = int(getattr(world_head, "num_actions", 0))
    if world_head.action_transport is None or (act_dim <= 0 and n_act <= 0):
        raise ValueError(
            "costate_mpc_plan requires SpatialWorldHead with num_actions > 0 or action_dim > 0."
        )
    h_steps = max(1, int(horizon))
    n_grad_steps = max(0, int(steps))
    bsz = start_sec.values.shape[0]
    dev = start_sec.values.device
    work_dt = scalar_accum_dtype(start_sec.values.dtype)
    goal_ref = (
        F.normalize(goal_values.detach().to(work_dt), dim=-1, eps=1e-8)
        if cost_mode in ("cosine", "chordal")
        else goal_values.detach().to(work_dt)
    )
    weights = start_sec.measure_weights(normalize=True).to(work_dt)
    spatial_dims = tuple(range(1, start_sec.values.ndim - 1))
    eff_weights = _combine_goal_weights(weights, goal_weights, spatial_dims)

    if act_dim > 0:
        tau_b = float(action_bound)
        if warm_start_actions is not None:
            ws = warm_start_actions.detach().to(device=dev, dtype=work_dt)
            if ws.ndim == 2:
                ws = ws.unsqueeze(0)
            ws = ws.expand(bsz, h_steps, act_dim)
            u_clamped = ws.clamp(-0.95 * tau_b, 0.95 * tau_b)
            raw_u_init = (
                u_clamped
                * tau_b
                / (tau_b * tau_b - u_clamped * u_clamped).clamp_min(1e-6).sqrt()
            )
        else:
            raw_u_init = torch.zeros(bsz, h_steps, act_dim, device=dev, dtype=work_dt)

        n_mppi = max(0, int(mppi_samples))
        if n_mppi > 0:
            with torch.no_grad():
                noise = float(mppi_std) * torch.randn(
                    n_mppi, bsz, h_steps, act_dim, device=dev, dtype=work_dt
                )
                cand_all = torch.cat(
                    (raw_u_init.unsqueeze(0), raw_u_init.unsqueeze(0) + noise), dim=0
                )
                k_tot = cand_all.shape[0]
                chunk_k = max(1, 64 // max(1, bsz))
                cost_chunks: list[torch.Tensor] = []
                base_sec_w = start_sec.replace_values(start_sec.values.detach().to(work_dt))
                for k0 in range(0, k_tot, chunk_k):
                    sub_u = cand_all[k0 : k0 + chunk_k]
                    kc = sub_u.shape[0]
                    flat_u = sub_u.reshape(kc * bsz, h_steps, act_dim)
                    tiled_sec = base_sec_w.repeat_batch(kc)
                    tiled_goal = _repeat_batch_field(goal_ref, bsz, kc)
                    tiled_weights = _repeat_batch_field(eff_weights, bsz, kc)
                    actions_c = algebraic_spherical_gate(flat_u, tau=tau_b)
                    best_c_flat: Optional[torch.Tensor] = None
                    for t_idx in range(h_steps):
                        next_hc = world_head.predict_section(
                            tiled_sec, continuous_action=actions_c[:, t_idx]
                        ).to(work_dt)
                        tiled_sec = tiled_sec.replace_values(next_hc)
                        if min_horizon_cost or t_idx == h_steps - 1:
                            step_c = _section_goal_cost(
                                tiled_sec.values,
                                tiled_goal,
                                tiled_weights,
                                spatial_dims,
                                cost_mode=cost_mode,
                            )
                            best_c_flat = (
                                step_c if best_c_flat is None else torch.minimum(best_c_flat, step_c)
                            )
                    assert best_c_flat is not None
                    cost_chunks.append(best_c_flat.reshape(kc, bsz))
                all_costs = torch.cat(cost_chunks, dim=0)
                best_k = all_costs.argmin(dim=0)
                row_idx = torch.arange(bsz, device=dev)
                raw_u_init = cand_all[best_k, row_idx]

        raw_u = raw_u_init.detach().clone().requires_grad_(True)

        def _rollout_continuous_cost(u_raw: torch.Tensor) -> torch.Tensor:
            cur_sec = start_sec.replace_values(start_sec.values.detach().to(work_dt))
            actions = algebraic_spherical_gate(u_raw, tau=tau_b)
            best_c: Optional[torch.Tensor] = None
            for t_idx in range(h_steps):
                next_h = world_head.predict_section(
                    cur_sec, continuous_action=actions[:, t_idx]
                ).to(work_dt)
                cur_sec = cur_sec.replace_values(next_h)
                if min_horizon_cost or t_idx == h_steps - 1:
                    step_c = _section_goal_cost(
                        cur_sec.values, goal_ref, eff_weights, spatial_dims, cost_mode=cost_mode
                    )
                    best_c = step_c if best_c is None else torch.minimum(best_c, step_c)
            assert best_c is not None
            return best_c

        with torch.enable_grad():
            for _ in range(n_grad_steps):
                per_sample_cost = _rollout_continuous_cost(raw_u)
                (grad_u,) = torch.autograd.grad(per_sample_cost.sum(), raw_u)
                with torch.no_grad():
                    raw_u.sub_(float(lr) * grad_u)

        with torch.no_grad():
            last_cost = float(_rollout_continuous_cost(raw_u).detach().mean().cpu())
            out_dt = start_sec.values.dtype if start_sec.values.is_floating_point() else work_dt
            best_continuous_actions = algebraic_spherical_gate(raw_u.detach(), tau=tau_b).to(out_dt)
        return best_continuous_actions, last_cost

    action_logits = torch.zeros(bsz, h_steps, n_act, device=dev, dtype=work_dt, requires_grad=True)
    all_actions = torch.arange(n_act, device=dev, dtype=torch.int64)

    def _rollout_per_sample_cost(logits_t: torch.Tensor) -> torch.Tensor:
        cur_sec = start_sec.replace_values(start_sec.values.detach().to(work_dt))
        probs = scalar_softmax(logits_t, dim=-1)
        best_c: Optional[torch.Tensor] = None
        for t_idx in range(h_steps):
            base_h = (
                world_head.predict_section(cur_sec).to(work_dt)
                if world_head.predictor is not None and world_head.pred_norm is not None
                else cur_sec.values
            )
            cand_list = [
                world_head._apply_action_transport(
                    base_h,
                    action_id=all_actions[a_i : a_i + 1].expand(bsz),
                    coords=cur_sec.coords,
                    log_vol=cur_sec.log_vol,
                    valid_mask=cur_sec.valid_mask,
                )
                for a_i in range(n_act)
            ]
            cand_stack = torch.stack(cand_list, dim=-2)
            w_a = probs[:, t_idx, :].view(bsz, *([1] * (base_h.ndim - 2)), n_act, 1)
            next_h = (cand_stack * w_a).sum(dim=-2)
            cur_sec = cur_sec.replace_values(next_h)
            if min_horizon_cost or t_idx == h_steps - 1:
                step_c = _section_goal_cost(
                    cur_sec.values, goal_ref, eff_weights, spatial_dims, cost_mode=cost_mode
                )
                best_c = step_c if best_c is None else torch.minimum(best_c, step_c)
        assert best_c is not None
        return best_c

    with torch.enable_grad():
        for _ in range(n_grad_steps):
            per_sample_cost = _rollout_per_sample_cost(action_logits)
            (grad_logits,) = torch.autograd.grad(per_sample_cost.sum(), action_logits)
            with torch.no_grad():
                action_logits.sub_(float(lr) * grad_logits)

    with torch.no_grad():
        last_cost = float(_rollout_per_sample_cost(action_logits).detach().mean().cpu())
    best_actions = action_logits.detach().argmax(dim=-1)
    return best_actions, last_cost


def hierarchical_costate_mpc_plan(
    coarse_world_head: "SpatialWorldHead",
    fine_world_head: "SpatialWorldHead",
    start_sec: Section,
    goal_sec: Section,
    total_horizon: int = 16,
    macro_stride: int = 4,
    rg_group_size: int = 4,
    coarse_steps: int = 8,
    fine_steps: int = 8,
    lr: float = 0.25,
    action_bound: float = 1.0,
    goal_weights: Optional[torch.Tensor] = None,
    mppi_samples: int = 0,
    mppi_std: float = 0.5,
) -> Tuple[torch.Tensor, dict]:
    """Two-level `H-JEPA` hierarchical Pontryagin MPC planner via metric-measure RG (`Ch12`, `Ch16`).

    Compresses `start_sec` and `goal_sec` via `pushforward_rg`, plans `K_macro` macro transitions on
    `coarse_world_head`, pulls coarse subgoal waypoints back onto the fine domain via `pullback_rg`
    (or spherical geodesic interpolation when `rg_group_size == 1`), and refines fine actions over
    each `macro_stride` segment.
    """
    from conserver.distributed_and_robustness import ContinuumPIJEPA

    tot_h = max(1, int(total_horizon))
    m_stride = max(1, int(macro_stride))
    grp_sz = max(1, int(rg_group_size))
    k_macro = max(1, tot_h // m_stride)

    coarse_start = pushforward_rg(start_sec, group_size=grp_sz)
    goal_sec_for_rg = goal_sec
    row_has_pos: Optional[torch.Tensor] = None
    if goal_weights is not None:
        fine_w0 = goal_sec.measure_weights(normalize=False)
        gw_norm = goal_weights.detach().to(device=fine_w0.device, dtype=fine_w0.dtype)
        if gw_norm.ndim == fine_w0.ndim + 1 and gw_norm.shape[-1] == 1:
            gw_norm = gw_norm.squeeze(-1)
        if gw_norm.ndim == fine_w0.ndim - 1:
            gw_norm = gw_norm.unsqueeze(0)
        gw_norm = gw_norm.clamp_min(0.0).expand_as(fine_w0)
        pos_mask = goal_sec.valid_mask & (gw_norm > 0.0)
        row_has_pos = pos_mask.reshape(pos_mask.shape[0], -1).any(dim=-1)
        row_has_pos_view = row_has_pos.view(pos_mask.shape[0], *([1] * (pos_mask.ndim - 1)))
        eff_vm_rg = torch.where(row_has_pos_view, pos_mask, goal_sec.valid_mask)
        eff_lv_rg = torch.where(
            pos_mask,
            goal_sec.log_vol + gw_norm.clamp_min(1e-12).log().to(goal_sec.log_vol.dtype),
            goal_sec.log_vol,
        )
        goal_sec_for_rg = Section(
            values=goal_sec.values,
            coords=goal_sec.coords,
            log_vol=eff_lv_rg,
            valid_mask=eff_vm_rg,
            is_uniform_valid=False,
        )

    coarse_goal = pushforward_rg(goal_sec_for_rg, group_size=grp_sz)
    coarse_gw: Optional[torch.Tensor] = None
    if goal_weights is not None and row_has_pos is not None:
        if grp_sz == 1:
            coarse_gw = goal_weights
        else:
            row_pos_c = row_has_pos.view(
                coarse_goal.valid_mask.shape[0], *([1] * (coarse_goal.valid_mask.ndim - 1))
            )
            valid_c = coarse_goal.valid_mask & coarse_start.valid_mask & row_pos_c
            log_ratio = (coarse_goal.log_vol - coarse_start.log_vol).clamp(-40.0, 40.0)
            coarse_gw = torch.where(valid_c, log_ratio.exp(), torch.zeros_like(coarse_goal.log_vol))

    coarse_actions, coarse_cost = costate_mpc_plan(
        coarse_world_head,
        coarse_start,
        goal_values=coarse_goal.values,
        horizon=k_macro,
        steps=coarse_steps,
        lr=lr,
        action_bound=action_bound,
        goal_weights=coarse_gw,
        mppi_samples=mppi_samples,
        mppi_std=mppi_std,
    )

    coarse_subgoals: list[Section] = []
    coarse_is_cont = int(getattr(coarse_world_head, "action_dim", 0)) > 0
    with torch.no_grad():
        cur_coarse = coarse_start.replace_values(coarse_start.values.detach())
        for m_idx in range(k_macro):
            if coarse_is_cont:
                next_cv = coarse_world_head.predict_section(
                    cur_coarse, continuous_action=coarse_actions[:, m_idx]
                )
            else:
                next_cv = coarse_world_head.predict_section(
                    cur_coarse, action_id=coarse_actions[:, m_idx]
                )
            cur_coarse = cur_coarse.replace_values(next_cv)
            coarse_subgoals.append(cur_coarse)

    fine_is_cont = int(getattr(fine_world_head, "action_dim", 0)) > 0
    cur_fine = start_sec.replace_values(start_sec.values.detach())
    segment_plans: list[torch.Tensor] = []
    segment_costs: list[float] = []
    fine_subgoals: list[Section] = []

    for m_idx in range(k_macro):
        seg_start = (m_idx * tot_h) // k_macro
        seg_end = ((m_idx + 1) * tot_h) // k_macro
        seg_h = max(1, seg_end - seg_start)

        if grp_sz == 1:
            alpha_m = float(m_idx + 1) / float(k_macro)
            geo_vals = ContinuumPIJEPA.geodesic_sphere_interpolate(
                start_sec.values.detach(), goal_sec.values.detach(), alpha=alpha_m
            )
            if m_idx == k_macro - 1:
                subgoal_vals = goal_sec.values.detach()
            else:
                subgoal_vals = ContinuumPIJEPA.geodesic_sphere_interpolate(
                    coarse_subgoals[m_idx].values.detach(), geo_vals, alpha=0.5
                )
            subgoal_sec = cur_fine.replace_values(subgoal_vals)
        else:
            pulled_sec = pullback_rg(
                coarse_subgoals[m_idx], cur_fine, group_size=grp_sz, is_causal=False
            )
            if m_idx == k_macro - 1:
                subgoal_vals = goal_sec.values.detach()
                subgoal_sec = cur_fine.replace_values(subgoal_vals)
            else:
                subgoal_sec = pulled_sec
                subgoal_vals = pulled_sec.values.detach()
        fine_subgoals.append(subgoal_sec)

        seg_gw = goal_weights if (grp_sz == 1 or m_idx == k_macro - 1) else None
        seg_actions, seg_cost = costate_mpc_plan(
            fine_world_head,
            cur_fine,
            goal_values=subgoal_vals,
            horizon=seg_h,
            steps=fine_steps,
            lr=lr,
            action_bound=action_bound,
            goal_weights=seg_gw,
            mppi_samples=mppi_samples,
            mppi_std=mppi_std,
        )
        segment_plans.append(seg_actions)
        segment_costs.append(float(seg_cost))

        with torch.no_grad():
            for s_t in range(seg_h):
                if fine_is_cont:
                    next_fv = fine_world_head.predict_section(
                        cur_fine, continuous_action=seg_actions[:, s_t]
                    )
                else:
                    next_fv = fine_world_head.predict_section(
                        cur_fine, action_id=seg_actions[:, s_t]
                    )
                cur_fine = cur_fine.replace_values(next_fv)

    full_actions = torch.cat(segment_plans, dim=1)
    with torch.no_grad():
        work_dt = scalar_accum_dtype(start_sec.values.dtype)
        goal_u = F.normalize(goal_sec.values.detach().to(work_dt), dim=-1, eps=1e-8)
        weights = goal_sec.measure_weights(normalize=True).to(work_dt)
        spatial_dims = tuple(range(1, goal_sec.values.ndim - 1))
        final_cost = float(
            _section_goal_cost(
                cur_fine.values, goal_u, weights, spatial_dims, goal_weights=goal_weights
            )
            .detach()
            .mean()
            .cpu()
        )

    diagnostics = {
        "coarse_actions": coarse_actions,
        "coarse_cost": float(coarse_cost),
        "segment_costs": segment_costs,
        "final_cost": final_cost,
        "macro_steps": k_macro,
        "coarse_subgoals": coarse_subgoals,
        "fine_subgoals": fine_subgoals,
    }
    return full_actions, diagnostics


def _resolve_predictor_attn_dims(
    d_model: int,
    predictor_heads: int,
    predictor_kv_rank: Optional[int],
    predictor_rot_dim: int,
) -> Tuple[int, int, int]:
    """Selects valid `(eff_heads, eff_kv, eff_rot)` dividing `d_model` cleanly for `ConserverBlock`."""
    req_heads = max(1, int(predictor_heads))
    even_d = (d_model % 2) == 0
    eff_heads = 1
    for h_cand in range(min(d_model, req_heads), 0, -1):
        if d_model % h_cand == 0:
            if (not even_d) or ((d_model // h_cand) % 2 == 0):
                eff_heads = h_cand
                break
    if d_model % req_heads == 0 and eff_heads == 1 and req_heads > 1 and not even_d:
        eff_heads = req_heads
    head_dim = d_model // eff_heads
    if (not even_d) or head_dim < 2 or int(predictor_rot_dim) <= 0:
        eff_rot = 0
    else:
        eff_rot = min((int(predictor_rot_dim) // 2) * 2, (head_dim // 2) * 2)
    if predictor_kv_rank is not None:
        eff_kv = max(2 if eff_rot > 0 else 1, int(predictor_kv_rank))
    else:
        base_kv = min(64, max(4, d_model // 2))
        eff_kv = max(2, (base_kv // 2) * 2) if eff_rot > 0 else max(1, base_kv)
    return eff_heads, eff_kv, eff_rot


class SpatialWorldHead(nn.Module):
    """Spatially-indexed latent `JEPA`, `OrthoEMA`, and straight-flow generative world head (`Ch07`, `Ch12`)."""

    def __init__(
        self,
        d_model: int,
        num_actions: int = 0,
        householder_reflections: int = 4,
        enable_jepa_predictor: bool = True,
        action_dim: int = 0,
        predictor_layers: int = 0,
        predictor_heads: int = 4,
        predictor_kv_rank: Optional[int] = None,
        predictor_rot_dim: int = 16,
        cross_patch_interact: bool = False,
        action_mode: str = "householder",
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_actions = int(num_actions)
        self.action_dim = int(action_dim)
        self.predictor_layers = int(predictor_layers)
        self.cross_patch_interact = bool(cross_patch_interact)
        self.action_mode = str(action_mode)
        self._fallback_num_pairs = max(1, (int(householder_reflections) + 1) // 2)

        if enable_jepa_predictor:
            self.pred_norm: Optional[RMSNorm] = RMSNorm(self.d_model)
            self.predictor: Optional[ConserverLinear] = ConserverLinear(
                self.d_model, self.d_model, stiefel=True
            )
        else:
            self.register_module("pred_norm", None)
            self.register_module("predictor", None)

        if self.predictor_layers > 0:
            from conserver.ffn_moe_and_block import ConserverBlock

            eff_heads, eff_kv, eff_rot = _resolve_predictor_attn_dims(
                self.d_model, predictor_heads, predictor_kv_rank, predictor_rot_dim
            )
            self.mask_query_token: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(1, 1, self.d_model) * (1.0 / math.sqrt(float(self.d_model)))
            )
            self.mask_query_token._conserver_adam_only = True  # type: ignore[attr-defined]
            self.predictor_blocks: Optional[nn.ModuleList] = nn.ModuleList(
                [
                    ConserverBlock(
                        d_model=self.d_model,
                        n_heads=eff_heads,
                        d_ff=2 * self.d_model,
                        kv_rank=eff_kv,
                        rot_dim=eff_rot,
                        post_scale=1.0 / math.sqrt(2.0 * float(self.predictor_layers)),
                    )
                    for _ in range(self.predictor_layers)
                ]
            )
        else:
            self.register_parameter("mask_query_token", None)
            self.register_module("predictor_blocks", None)

        self.time_proj = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.flow_in = ConserverLinear(2 * self.d_model, self.d_model, stiefel=False)
        self.flow_out = ConserverLinear(self.d_model, self.d_model, stiefel=False)
        self._last_lam_perp_t: Optional[torch.Tensor] = None

        if self.num_actions > 0 or self.action_dim > 0:
            from conserver.distributed_and_robustness import ContinuumPIJEPA

            init_params = inspect.signature(ContinuumPIJEPA.__init__).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in init_params.values())
            accepts_action_dim = ("action_dim" in init_params) or has_var_kw
            at_kwargs: dict[str, Any] = {
                "d_model": self.d_model,
                "num_actions": self.num_actions if accepts_action_dim else max(1, self.num_actions),
                "num_reflections": householder_reflections,
            }
            if "mode" in init_params or has_var_kw:
                at_kwargs["mode"] = self.action_mode
            if accepts_action_dim:
                at_kwargs["action_dim"] = self.action_dim
            if "cross_patch_interact" in init_params or has_var_kw:
                at_kwargs["cross_patch_interact"] = self.cross_patch_interact
            self.action_transport: Optional[nn.Module] = ContinuumPIJEPA(**at_kwargs)
            if self.action_dim > 0 and not accepts_action_dim:
                self._fallback_cont_proj: Optional[nn.Linear] = nn.Linear(
                    self.action_dim, self._fallback_num_pairs * self.d_model, bias=False
                )
                nn.init.normal_(
                    self._fallback_cont_proj.weight,
                    std=0.25 / math.sqrt(float(max(1, self.action_dim))),
                )
            else:
                self.register_module("_fallback_cont_proj", None)
        else:
            self.register_module("action_transport", None)
            self.register_module("_fallback_cont_proj", None)

    @torch.no_grad()
    def update_target_ema_(self, online_head: "SpatialWorldHead", tau_ema: float = 0.99) -> None:
        """Applies Stiefel-retracted `OrthoEMA` update from `online_head` onto `self` (`Ch12`)."""
        from conserver.distributed_and_robustness import ContinuumPIJEPA

        ContinuumPIJEPA.ortho_ema_update_(self, online_head, tau_ema=tau_ema)

    def _apply_action_transport(
        self,
        h: torch.Tensor,
        action_id: Optional[torch.Tensor] = None,
        continuous_action: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        log_vol: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.action_transport is None or (action_id is None and continuous_action is None):
            return h
        fwd_sig = inspect.signature(self.action_transport.forward).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_sig.values())
        call_kw: dict[str, Any] = {}
        if coords is not None and ("coords" in fwd_sig or has_var_kw):
            call_kw["coords"] = coords
        if log_vol is not None and ("log_vol" in fwd_sig or has_var_kw):
            call_kw["log_vol"] = log_vol
        if valid_mask is not None and ("valid_mask" in fwd_sig or has_var_kw):
            call_kw["valid_mask"] = valid_mask
        if "continuous_action" in fwd_sig or has_var_kw:
            call_kw["continuous_action"] = continuous_action
            if "action_id" in fwd_sig or has_var_kw:
                return self.action_transport(h, action_id=action_id, **call_kw)
            return self.action_transport(h, **call_kw)
        if action_id is not None:
            h = self.action_transport(h, action_id, **call_kw)
        if continuous_action is not None and self._fallback_cont_proj is not None:
            from conserver.distributed_and_robustness import ContinuumPIJEPA

            u_c = continuous_action.to(h.dtype)
            w_p = self._fallback_cont_proj.weight.to(h.dtype)
            dv = F.linear(u_c, w_p).reshape(
                *u_c.shape[:-1], self._fallback_num_pairs, self.d_model
            )
            while dv.ndim < h.ndim + 1:
                dv = dv.unsqueeze(-3)
            dv = dv.expand(*h.shape[:-1], self._fallback_num_pairs, self.d_model)
            vb_src = getattr(self.action_transport, "action_vectors", None)
            if vb_src is not None and vb_src.shape[0] > 0:
                vb = vb_src[0, 0::2, :].to(h.dtype)
            else:
                vb = torch.eye(self._fallback_num_pairs, self.d_model, device=h.device, dtype=h.dtype)
            vb = vb.view(*([1] * (h.ndim - 1)), self._fallback_num_pairs, self.d_model).expand_as(dv)
            h = ContinuumPIJEPA.incremental_double_householder(h, v_base=vb, delta_v=dv)
        return h

    def predict_section(
        self,
        context_sec: Section,
        action_id: Optional[torch.Tensor] = None,
        continuous_action: Optional[torch.Tensor] = None,
        target_coords: Optional[torch.Tensor] = None,
        target_log_vol: Optional[torch.Tensor] = None,
        target_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.pred_norm is None or self.predictor is None:
            raise ValueError("SpatialWorldHead initialized with enable_jepa_predictor=False.")
        ctx_vals = context_sec.values
        bsz, m_ctx, _ = ctx_vals.shape
        dev = ctx_vals.device
        val_dt = ctx_vals.dtype

        if target_coords is not None and self.predictor_blocks is not None and self.mask_query_token is not None:
            c_coords = context_sec.coords
            t_coords = target_coords.to(device=dev)
            if c_coords.ndim == 2:
                if t_coords.ndim == 1:
                    t_coords = t_coords.unsqueeze(0).expand(bsz, -1)
                elif t_coords.ndim == 3 and t_coords.shape[-1] == 1:
                    t_coords = t_coords.squeeze(-1)
                if t_coords.ndim == 2 and t_coords.shape[0] == 1 and bsz > 1:
                    t_coords = t_coords.expand(bsz, -1)
            else:
                c_dim = c_coords.shape[-1]
                if t_coords.ndim == 2:
                    if c_dim == 1:
                        t_coords = t_coords.unsqueeze(-1)
                    elif t_coords.shape[-1] == c_dim:
                        t_coords = t_coords.unsqueeze(0).expand(bsz, -1, -1)
                if t_coords.ndim == 3 and t_coords.shape[0] == 1 and bsz > 1:
                    t_coords = t_coords.expand(bsz, -1, -1)

            m_tgt = t_coords.shape[1]
            if target_log_vol is None:
                t_lv = torch.zeros((bsz, m_tgt), device=dev, dtype=context_sec.log_vol.dtype)
            else:
                t_lv = target_log_vol.to(device=dev, dtype=context_sec.log_vol.dtype)
                if t_lv.ndim == 1:
                    t_lv = t_lv.unsqueeze(0).expand(bsz, -1)
                elif t_lv.shape[0] == 1 and bsz > 1:
                    t_lv = t_lv.expand(bsz, -1)

            if target_valid_mask is None:
                t_vm = torch.ones((bsz, m_tgt), device=dev, dtype=torch.bool)
            else:
                t_vm = target_valid_mask.to(device=dev, dtype=torch.bool)
                if t_vm.ndim == 1:
                    t_vm = t_vm.unsqueeze(0).expand(bsz, -1)
                elif t_vm.shape[0] == 1 and bsz > 1:
                    t_vm = t_vm.expand(bsz, -1)

            q_vals = self.mask_query_token.to(device=dev, dtype=val_dt).expand(bsz, m_tgt, self.d_model)
            q_vals = torch.where(t_vm.unsqueeze(-1), q_vals, torch.zeros_like(q_vals))
            t_lv = torch.where(t_vm, t_lv, torch.zeros_like(t_lv))

            coord_dt = torch.result_type(c_coords, t_coords)
            combined_sec = Section(
                values=torch.cat((ctx_vals, q_vals), dim=1),
                coords=torch.cat((c_coords.to(coord_dt), t_coords.to(coord_dt)), dim=1),
                log_vol=torch.cat((context_sec.log_vol, t_lv), dim=1),
                valid_mask=torch.cat((context_sec.valid_mask, t_vm), dim=1),
                is_uniform_valid=False,
            )
            for blk in self.predictor_blocks:
                combined_sec = blk(combined_sec, is_causal=False)
            h_query = combined_sec.values[:, m_ctx:, :].to(val_dt)
            h_pred = self.predictor(self.pred_norm(h_query)).to(val_dt)
            h_pred = torch.where(t_vm.unsqueeze(-1), h_pred, torch.zeros_like(h_pred))
            eff_coords, eff_lv, eff_vm = t_coords, t_lv, t_vm
        else:
            if target_coords is not None:
                t_len = target_coords.shape[0] if target_coords.ndim == 1 else target_coords.shape[1]
                if t_len != m_ctx:
                    raise ValueError(
                        "Cross-coordinate prediction with target length != context length requires predictor_layers > 0."
                    )
            if self.predictor_blocks is not None:
                cur_sec = context_sec
                for blk in self.predictor_blocks:
                    cur_sec = blk(cur_sec, is_causal=False)
                h_in = cur_sec.values.to(val_dt)
            else:
                h_in = ctx_vals
            h_pred = self.predictor(self.pred_norm(h_in)).to(val_dt)
            eff_coords = context_sec.coords
            eff_lv = context_sec.log_vol
            eff_vm = context_sec.valid_mask

        if action_id is not None or continuous_action is not None:
            h_pred = self._apply_action_transport(
                h_pred,
                action_id=action_id,
                continuous_action=continuous_action,
                coords=eff_coords,
                log_vol=eff_lv,
                valid_mask=eff_vm,
            )
        return h_pred

    def jepa_loss(
        self,
        context_sec: Section,
        target_sec: Section,
        action_id: Optional[torch.Tensor] = None,
        liouville_weight: float = 0.05,
        liouville_mode: str = "cycling_subspace",
        continuous_action: Optional[torch.Tensor] = None,
        teacher_free: bool = False,
        use_target_coords: bool = False,
        liouville_eps: float = 1e-4,
        liouville_subspace_dim: int = 32,
    ) -> torch.Tensor:
        """Spatially-indexed measure-weighted `JEPA` loss + non-collapse `Liouville` barrier (`Ch12`)."""
        from conserver.distributed_and_robustness import liouville_volume_guard

        pass_target_coords = bool(use_target_coords) or (
            context_sec.values.shape[1] != target_sec.values.shape[1]
        )
        if pass_target_coords:
            pred_vals = self.predict_section(
                context_sec,
                action_id=action_id,
                continuous_action=continuous_action,
                target_coords=target_sec.coords,
                target_log_vol=target_sec.log_vol,
                target_valid_mask=target_sec.valid_mask,
            )
        else:
            pred_vals = self.predict_section(
                context_sec,
                action_id=action_id,
                continuous_action=continuous_action,
            )

        tgt_vals = target_sec.values if teacher_free else target_sec.values.detach()

        acc_dt = scalar_accum_dtype(pred_vals.dtype)
        pred_u = F.normalize(pred_vals.to(acc_dt), dim=-1, eps=1e-8)
        tgt_u = F.normalize(tgt_vals.to(acc_dt), dim=-1, eps=1e-8)

        weights = target_sec.measure_weights(normalize=True).to(acc_dt)
        per_cell_err = scalar_norm_sq(pred_u - tgt_u, dim=-1)
        spatial_loss = scalar_sum(per_cell_err * weights, dim=-1).mean()

        if liouville_weight > 0.0:
            if teacher_free:
                enc_tokens = torch.cat(
                    (
                        context_sec.values[context_sec.valid_mask],
                        target_sec.values[target_sec.valid_mask],
                    ),
                    dim=0,
                )
                pred_tokens = pred_vals[target_sec.valid_mask]
                liou_pen = pred_vals.sum() * 0.0
                if enc_tokens.shape[0] >= 2:
                    eps_sq = float(liouville_eps) * float(liouville_eps)
                    enc_msq = scalar_mean_sq(enc_tokens.to(acc_dt), dim=-1)
                    rad_shell = 0.5 * (
                        enc_msq - 1.0 - (enc_msq + eps_sq).log() + math.log1p(eps_sq)
                    ).mean()
                    enc_tokens = F.rms_norm(enc_tokens, (enc_tokens.shape[-1],), eps=1e-8)
                    liou_pen = (
                        liou_pen
                        + liouville_volume_guard(
                            enc_tokens,
                            mode=liouville_mode,
                            eps=liouville_eps,
                            subspace_dim=liouville_subspace_dim,
                        )
                        + rad_shell.to(liou_pen.dtype)
                    )
                if pred_tokens.shape[0] >= 2:
                    pred_tokens = F.rms_norm(pred_tokens, (pred_tokens.shape[-1],), eps=1e-8)
                    liou_pen = liou_pen + 0.5 * liouville_volume_guard(
                        pred_tokens,
                        mode=liouville_mode,
                        eps=liouville_eps,
                        subspace_dim=liouville_subspace_dim,
                    )
                spatial_loss = spatial_loss + float(liouville_weight) * liou_pen.to(spatial_loss.dtype)
            else:
                pred_mask = target_sec.valid_mask if pass_target_coords else context_sec.valid_mask
                valid_tokens = pred_vals[pred_mask]
                if valid_tokens.shape[0] >= 2:
                    valid_tokens = F.rms_norm(valid_tokens, (valid_tokens.shape[-1],), eps=1e-8)
                    spatial_loss = spatial_loss + float(liouville_weight) * liouville_volume_guard(
                        valid_tokens,
                        mode=liouville_mode,
                        eps=liouville_eps,
                        subspace_dim=liouville_subspace_dim,
                    ).to(spatial_loss.dtype)
        return spatial_loss

    def predict_flow_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tf = t.to(x_t.dtype)
        while tf.ndim < x_t.ndim:
            tf = tf.unsqueeze(-1)
        t_angles = math.pi * tf
        t_trig = torch.cat((torch.cos(t_angles), torch.sin(t_angles)), dim=-1)
        l0: nn.Linear = self.time_proj[0]  # type: ignore[assignment]
        l2: nn.Linear = self.time_proj[2]  # type: ignore[assignment]
        b0 = l0.bias.to(x_t.dtype) if l0.bias is not None else None
        b2 = l2.bias.to(x_t.dtype) if l2.bias is not None else None
        t_feat = F.linear(F.silu(F.linear(t_trig, l0.weight.to(x_t.dtype), b0)), l2.weight.to(x_t.dtype), b2)
        c_vec = torch.zeros_like(x_t) if cond is None else cond.to(x_t.dtype)
        inp = torch.cat((x_t + t_feat, c_vec), dim=-1)
        h = F.silu(self.flow_in(inp))
        return self.flow_out(h)

    @staticmethod
    def apply_pi_cfg(
        v_cond: torch.Tensor,
        v_uncond: torch.Tensor,
        cfg_scale: float,
    ) -> torch.Tensor:
        """Decomposes `delta = v_cond - v_uncond` orthogonal to `v_cond` (`<v_picfg, v_cond> == ||v_cond||^2`, `Ch07`)."""
        if cfg_scale == 1.0:
            return v_cond
        delta_cfg = v_cond - v_uncond
        _, delta_perp, _, _ = decompose_par_orth_2pass(v_cond, delta_cfg)
        return v_cond + (float(cfg_scale) - 1.0) * delta_perp.to(v_cond.dtype)

    def flow_loss(
        self,
        x_clean: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Unbiased conditional straight-ray flow matching recording inference `lambda_perp* = S / (S + N)` (`Ch07`)."""
        acc_dt = scalar_accum_dtype(x_clean.dtype)
        eps_noise = torch.randn_like(x_clean) if noise is None else noise
        t = torch.rand(x_clean.shape[0], device=x_clean.device, dtype=x_clean.dtype)
        t_view = t.view(-1, *([1] * (x_clean.ndim - 1)))

        x_t = (1.0 - t_view) * eps_noise + t_view * x_clean
        v_target = (x_clean - eps_noise).to(acc_dt)
        v_pred = self.predict_flow_velocity(x_t, t, cond=cond).to(acc_dt)

        err = v_pred - v_target
        with torch.no_grad():
            _, err_perp, _, _ = decompose_par_orth_2pass(v_target.detach(), err.detach())
            sig_sq = scalar_mean_sq(v_target.detach(), dim=None).clamp_min(1e-8)
            noise_sq = scalar_mean_sq(err_perp, dim=None).clamp_min(0.0)
            self._last_lam_perp_t = (sig_sq / (sig_sq + noise_sq)).detach()
        return scalar_mean_sq(err, dim=None)

    @torch.no_grad()
    def sample_flow(
        self,
        shape: Tuple[int, ...],
        cond: Optional[torch.Tensor] = None,
        steps: int = 16,
        pi_cfg_scale: float = 1.0,
        straight_tol: float = 1e-4,
        device: Optional[torch.device | str] = None,
        method: str = "euler",
        compute_lambda: float = 0.0,
        x_init: Optional[torch.Tensor] = None,
        lam_perp: Optional[float] = None,
    ) -> Tuple[torch.Tensor, int]:
        """Generates samples with batched `PI-CFG`, `orth_ab2`, and transverse `compute_lambda` gating (`Ch07`, `Ch13B`)."""
        if method not in ("euler", "orth_ab2"):
            raise ValueError(f"Unsupported sample_flow method={method!r}, expected 'euler' or 'orth_ab2'.")
        dev = self.flow_out.gain.device if device is None else torch.device(device)
        flow_dt = (
            scalar_accum_dtype(self.flow_out.gain.dtype)
            if is_fp64_dtype(self.flow_out.gain.dtype)
            else (scalar_accum_dtype(x_init.dtype) if x_init is not None else torch.float32)
        )
        x = (
            torch.randn(shape, device=dev, dtype=flow_dt)
            if x_init is None
            else x_init.to(dev, flow_dt).clone()
        )
        n_steps = max(1, int(steps))
        dt = 1.0 / float(n_steps)
        prev_v: Optional[torch.Tensor] = None
        prev_dt: float = dt
        executed = 0
        step_idx = 0
        if lam_perp is not None:
            eff_lam_perp_t = torch.as_tensor(lam_perp, dtype=torch.float32, device=dev)
        elif self._last_lam_perp_t is not None:
            eff_lam_perp_t = self._last_lam_perp_t.to(device=dev, dtype=torch.float32)
        else:
            eff_lam_perp_t = torch.ones((), dtype=torch.float32, device=dev)

        while step_idx < n_steps:
            t_val = float(step_idx) * dt
            bsz = shape[0]
            t = torch.full((bsz,), t_val, device=dev, dtype=x.dtype)
            if cond is not None and pi_cfg_scale != 1.0:
                c_cast = cond.to(device=dev, dtype=x.dtype)
                v_cat = self.predict_flow_velocity(
                    torch.cat((x, x), dim=0),
                    torch.cat((t, t), dim=0),
                    cond=torch.cat((c_cast, torch.zeros_like(c_cast)), dim=0),
                )
                v = self.apply_pi_cfg(v_cat[:bsz], v_cat[bsz:], cfg_scale=pi_cfg_scale)
            else:
                v = self.predict_flow_velocity(x, t, cond=cond)

            executed += 1

            if prev_v is not None and step_idx >= 1:
                dv = v - prev_v
                _, dv_perp, _, v_sq = decompose_par_orth_2pass(v, dv)
                v_norm_sq = scalar_norm_sq(v)
                if straight_tol > 0.0:
                    rel_dv = scalar_norm_sq(dv).sqrt() / v_norm_sq.sqrt().clamp_min(1e-8)
                    if float(rel_dv.cpu()) <= straight_tol:
                        return x + (1.0 - t_val) * v, executed

                # Axis 5 of Compute Transistor: skip next substep when TRANSVERSE curvature ||dv_perp||^2 is small
                skip_next = False
                if compute_lambda > 0.0 and (step_idx + 1) < n_steps:
                    perp_ratio = scalar_norm_sq(dv_perp) / v_norm_sq.clamp_min(1e-12)
                    thresh = 0.05 * float(compute_lambda) / (1.0 + float(compute_lambda))
                    if float(perp_ratio.cpu()) <= thresh:
                        skip_next = True

                cur_dt = (2.0 * dt) if skip_next else dt
                if method == "orth_ab2":
                    # Orthogonal Coherence-Gated AB2 (Ch07 Eq. 7.3 & Prop. 7.1): drop longitudinal dv_par
                    # so collinear straight rays incur zero longitudinal overshoot while extrapolating dv_perp
                    dv_perp_sq = scalar_norm_sq(dv_perp, dim=-1, keepdim=True)
                    coh = (v_sq / (v_sq + dv_perp_sq).clamp_min(1e-12)) * eff_lam_perp_t.to(v_sq.dtype)
                    v_eff = v + 0.5 * (cur_dt / max(1e-12, prev_dt)) * (coh * dv_perp).to(v.dtype)
                else:
                    v_eff = v

                x = x + cur_dt * v_eff
                prev_v = v
                prev_dt = cur_dt
                step_idx += 2 if skip_next else 1
            else:
                x = x + dt * v
                prev_v = v
                prev_dt = dt
                step_idx += 1

        return x, executed


class SE3FrameHead(nn.Module):
    """Equivariant `SE(3)` rigid frame refinement head predicting local translations & `S^3` rotations (`Ch12`)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.trans_proj = nn.Linear(d_model, 3, bias=False)
        self.quat_delta_proj = nn.Linear(d_model, 3, bias=False)
        nn.init.zeros_(self.trans_proj.weight)
        nn.init.zeros_(self.quat_delta_proj.weight)

    def forward(
        self,
        h: torch.Tensor,
        se3_pos: torch.Tensor,
        se3_quat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hn = self.norm(h)
        local_dt = F.linear(hn, self.trans_proj.weight.to(hn.dtype))
        rot = quat_to_rotmat(se3_quat).to(local_dt.dtype)
        world_dt = torch.einsum("...ij,...j->...i", rot, local_dt)
        new_pos = se3_pos + world_dt.to(se3_pos.dtype)

        dq_vec = F.linear(hn, self.quat_delta_proj.weight.to(hn.dtype)).to(se3_quat.dtype)
        ones = torch.ones_like(dq_vec[..., :1])
        dq = quat_normalize_s3(torch.cat((ones, dq_vec), dim=-1))
        w1, x1, y1, z1 = se3_quat.unbind(dim=-1)
        w2, x2, y2, z2 = dq.unbind(dim=-1)
        q_prod = torch.stack(
            (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ),
            dim=-1,
        )
        return new_pos, quat_normalize_s3(q_prod)


@torch.no_grad()
def invalidate_model_caches_(model: nn.Module) -> None:
    """Invalidates cached effective weights and syncs buffered scalar caches across submodules."""
    for mod in model.modules():
        if hasattr(mod, "invalidate_cache"):
            mod.invalidate_cache()
        if hasattr(mod, "_eval_wcat_cache"):
            mod._eval_wcat_cache = None  # type: ignore[attr-defined]
        if hasattr(mod, "_stiefel_verified_version"):
            mod._stiefel_verified_version = (-1,)  # type: ignore[attr-defined]
        tau_buf = getattr(mod, "_tau_u_buf", None)
        if isinstance(tau_buf, torch.Tensor) and hasattr(mod, "_tau_u_val"):
            mod._tau_u_val = float(tau_buf.detach().cpu())  # type: ignore[attr-defined]


class ConserverEMA:
    """Warmup-ramped `Diff+(tau)` shadow EMA and optional Stiefel `OrthoEMA` / SWA tracker (`Ch05B`, `Ch12`, `Ch14B`)."""

    def __init__(
        self,
        model: nn.Module,
        max_decay: float = 0.9995,
        warmup_denom: float = 10.0,
        retract_stiefel: bool = False,
    ) -> None:
        self.max_decay = float(max_decay)
        self.warmup_denom = max(1.0, float(warmup_denom))
        self.retract_stiefel = bool(retract_stiefel)
        self.num_updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().to(torch.float32).clone()
            for name, p in model.named_parameters()
            if p.requires_grad
        }
        self.buffers: dict[str, torch.Tensor] = {
            name: b.detach().to(torch.float32).clone()
            for name, b in model.named_buffers()
            if b.is_floating_point()
        }

    def effective_decay(self, step: Optional[int] = None) -> float:
        s = self.num_updates if step is None else max(0, int(step))
        ramp = (1.0 + float(s)) / (self.warmup_denom + float(s))
        return min(self.max_decay, ramp)

    @torch.no_grad()
    def update(self, model: nn.Module, step: Optional[int] = None) -> float:
        decay = self.effective_decay(step)
        one_minus = 1.0 - decay
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p32 = p.detach().to(torch.float32)
            if name not in self.shadow:
                self.shadow[name] = p32.clone()
            else:
                self.shadow[name].mul_(decay).add_(p32, alpha=one_minus)
        for b_name, b_val in model.named_buffers():
            if b_val.is_floating_point():
                self.buffers[b_name] = b_val.detach().to(torch.float32).clone()
        self.num_updates = (self.num_updates + 1) if step is None else max(self.num_updates, int(step) + 1)
        return decay

    @torch.no_grad()
    def copy_to(self, target_model: nn.Module) -> None:
        stiefel_single: dict[str, Tuple[str, int]] = {}
        stiefel_complex: dict[str, Tuple[str, int]] = {}
        if self.retract_stiefel:
            from conserver.distributed_and_robustness import _collect_port_metadata

            stiefel_single, stiefel_complex, _, _ = _collect_port_metadata(target_model)

        param_map = dict(target_model.named_parameters())
        handled: set[str] = set()
        for wr_name, (wi_name, p_steps) in stiefel_complex.items():
            if wr_name in self.shadow and wi_name in self.shadow and wr_name in param_map and wi_name in param_map:
                ur, ui = complex_polar_retract_3d(self.shadow[wr_name], self.shadow[wi_name], steps=max(7, p_steps))
                param_map[wr_name].copy_(ur.to(param_map[wr_name].dtype))
                param_map[wi_name].copy_(ui.to(param_map[wi_name].dtype))
                handled.add(wr_name)
                handled.add(wi_name)

        for name, p in param_map.items():
            if name in handled or name not in self.shadow:
                continue
            sh = self.shadow[name]
            st_info = stiefel_single.get(name)
            if st_info is not None:
                kind, p_steps = st_info
                n_pol = max(7, p_steps)
                if kind == "real_2d":
                    sh = dyadic_polar_retract_2d(sh, steps=n_pol, allow_svd_fallback=True)
                elif kind == "real_3d":
                    sh = dyadic_polar_retract_3d(sh, steps=n_pol, allow_svd_fallback=True)
                elif kind == "quaternion":
                    sh = quaternion_polar_retract(sh, steps=n_pol)
            p.copy_(sh.to(p.dtype))
        buf_map = dict(target_model.named_buffers())
        for b_name, b_sh in self.buffers.items():
            if b_name in buf_map and buf_map[b_name].is_floating_point():
                buf_map[b_name].copy_(b_sh.to(buf_map[b_name].dtype))
        invalidate_model_caches_(target_model)

    @staticmethod
    @torch.no_grad()
    def update_model_(
        ema_model: nn.Module,
        live_model: nn.Module,
        decay: float,
        retract_stiefel: bool = False,
    ) -> None:
        """Blends `live_model` into `ema_model` in place (`ema <- d * ema + (1 - d) * live`) and invalidates caches."""
        if retract_stiefel:
            from conserver.distributed_and_robustness import ContinuumPIJEPA

            ContinuumPIJEPA.ortho_ema_update_(ema_model, live_model, tau_ema=float(decay))
            for b_ema, b_live in zip(ema_model.buffers(), live_model.buffers()):
                if b_ema.is_floating_point():
                    b_ema.copy_(b_live.detach().to(b_ema.dtype))
            invalidate_model_caches_(ema_model)
            return
        d = float(decay)
        for p_ema, p_live in zip(ema_model.parameters(), live_model.parameters()):
            p_ema.lerp_(p_live.detach().to(p_ema.dtype), 1.0 - d)
        for b_ema, b_live in zip(ema_model.buffers(), live_model.buffers()):
            if b_ema.is_floating_point():
                b_ema.copy_(b_live.detach().to(b_ema.dtype))
        invalidate_model_caches_(ema_model)

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_decay": self.max_decay,
            "warmup_denom": self.warmup_denom,
            "retract_stiefel": self.retract_stiefel,
            "num_updates": self.num_updates,
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
            "buffers": {k: v.cpu() for k, v in self.buffers.items()},
        }

    def load_state_dict(self, state: dict[str, Any], device: Optional[torch.device] = None) -> None:
        self.max_decay = float(state.get("max_decay", self.max_decay))
        self.warmup_denom = float(state.get("warmup_denom", self.warmup_denom))
        self.retract_stiefel = bool(state.get("retract_stiefel", self.retract_stiefel))
        self.num_updates = int(state.get("num_updates", 0))
        raw_sh = state.get("shadow", {})
        self.shadow = {
            k: (v.to(device=device, dtype=torch.float32) if device is not None else v.to(torch.float32))
            for k, v in raw_sh.items()
        }
        raw_buf = state.get("buffers", {})
        self.buffers = {
            k: (v.to(device=device, dtype=torch.float32) if device is not None else v.to(torch.float32))
            for k, v in raw_buf.items()
        }


def stablemax_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    eps: float = 1e-30,
    reduction: str = "mean",
) -> torch.Tensor:
    """Overflow-free piecewise-rational `stablemax` cross-entropy for deep equilibrium loops (`Ch08`, `Ch14B`).

    Evaluates `s(x) = x + 1` (`x >= 0`) and `s(x) = 1 / (1 - x)` (`x < 0`) via exact `FP32` `log1p`
    without exponential logit slingshot collapse.
    """
    x = promote_at_least_fp32(logits)
    neg = x < 0.0
    x_neg = x.clamp_max(0.0)
    x_pos = x.clamp_min(0.0)
    s_val = torch.where(neg, 1.0 / (1.0 - x_neg), x_pos + 1.0)
    log_s = torch.where(neg, -torch.log1p(-x_neg), torch.log1p(x_pos))
    log_probs = log_s - torch.log(s_val.sum(dim=-1, keepdim=True).clamp_min(float(eps)))

    tgt_i64 = targets.to(torch.int64)
    active = tgt_i64 != int(ignore_index)
    if valid_mask is not None:
        active = active & valid_mask.to(dtype=torch.bool, device=targets.device)
    safe_tgt = torch.where(active, tgt_i64.clamp(0, max(0, x.shape[-1] - 1)), torch.zeros_like(tgt_i64))
    nll = -torch.gather(log_probs, dim=-1, index=safe_tgt.unsqueeze(-1)).squeeze(-1)
    nll = torch.where(active, nll, torch.zeros_like(nll))

    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    denom = active.to(nll.dtype).sum().clamp_min(1.0)
    return nll.sum() / denom


def subs_log_probs(
    logits: torch.Tensor,
    xt: torch.Tensor,
    mask_token_id: int,
) -> torch.Tensor:
    """Applies `SUBS` masked-diffusion parameterization: `p(MASK) = 0` and exact unmasked carry-over (`Ch07`)."""
    z = promote_at_least_fp32(logits).clone()
    m_id = int(mask_token_id)
    z[..., m_id] = float("-inf")
    log_p = z - torch.logsumexp(z, dim=-1, keepdim=True)
    unmasked = xt != m_id
    if bool(unmasked.any()):
        safe_xt = xt.to(torch.int64).clamp(0, z.shape[-1] - 1)
        one_hot = F.one_hot(safe_xt, num_classes=z.shape[-1])
        carry_lp = torch.where(one_hot.to(torch.bool), torch.zeros_like(log_p), torch.full_like(log_p, float("-inf")))
        log_p = torch.where(unmasked.unsqueeze(-1), carry_lp, log_p)
    return log_p


def compute_subs_nelbo_loss(
    logits: torch.Tensor,
    x0: torch.Tensor,
    xt: torch.Tensor,
    dsigma_over_expm1: torch.Tensor,
    mask_token_id: int,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Continuous-time Rao-Blackwellized `SUBS` NELBO `(dsigma / expm1(sigma)) * -log p_theta(x_0 | x_t)` (`Ch07`)."""
    log_p = subs_log_probs(logits, xt, mask_token_id=mask_token_id)
    safe_x0 = x0.to(torch.int64).clamp(0, log_p.shape[-1] - 1)
    tok_nll = -torch.gather(log_p, dim=-1, index=safe_x0.unsqueeze(-1)).squeeze(-1)
    is_masked = xt == int(mask_token_id)
    tok_nll = torch.where(is_masked, tok_nll, torch.zeros_like(tok_nll))
    w = promote_at_least_fp32(dsigma_over_expm1)
    while w.ndim < tok_nll.ndim:
        w = w.unsqueeze(-1)
    weighted = w * tok_nll
    if valid_mask is not None:
        vm = valid_mask.to(dtype=torch.bool, device=weighted.device)
        weighted = torch.where(vm, weighted, torch.zeros_like(weighted))
        denom = vm.to(weighted.dtype).sum().clamp_min(1.0)
        return weighted.sum() / denom
    return weighted.mean()


# ============================================================================
# Unified Discrete & Continuous Lie-Manifold Generative Flow Networks (Ch16)
# ============================================================================


def gflownet_subtb_loss(
    log_pf: torch.Tensor,
    log_reward: torch.Tensor,
    log_pb: Optional[torch.Tensor] = None,
    in_degrees: Optional[torch.Tensor] = None,
    state_potentials: Optional[torch.Tensor] = None,
    step_mask: Optional[torch.Tensor] = None,
    intermediate_energies: Optional[torch.Tensor] = None,
    beta: Optional[Union[float, torch.Tensor]] = None,
    subtb_lambda: float = 0.9,
    log_det_jac: Optional[torch.Tensor] = None,
    center_root_log_z: bool = True,
    reward_ref_offset: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    """Shift-invariant `SubTB(lambda)` and `FL-GFN` zero-curl trajectory/sub-trajectory balance (`Ch16`)."""
    cdtype = scalar_accum_dtype(log_pf.dtype)
    pf = promote_at_least_fp32(log_pf).to(cdtype)
    if pf.ndim == 1:
        pf = pf.unsqueeze(-1)
    bsz, t_max = pf.shape
    lrw = promote_at_least_fp32(log_reward).to(cdtype)
    if lrw.ndim == 0:
        lrw = lrw.unsqueeze(0)
    ref_t: Optional[torch.Tensor] = (
        promote_at_least_fp32(torch.as_tensor(reward_ref_offset, device=pf.device, dtype=cdtype)).detach()
        if reward_ref_offset is not None
        else None
    )

    if log_pb is not None:
        pb = log_pb.to(cdtype)
        if pb.ndim == 1:
            pb = pb.unsqueeze(-1)
    elif in_degrees is not None:
        ind = in_degrees.to(cdtype).clamp_min(1.0)
        pb = -torch.log(ind.unsqueeze(-1) if ind.ndim == 1 else ind)
    else:
        pb = torch.zeros_like(pf)

    if log_det_jac is not None:
        jac = log_det_jac.to(cdtype)
        if jac.ndim == 1:
            jac = jac.unsqueeze(-1)
    else:
        jac = torch.zeros_like(pf)

    smask = (
        step_mask.to(torch.bool)
        if step_mask is not None
        else torch.ones((bsz, t_max), dtype=torch.bool, device=pf.device)
    )
    omega = torch.where(smask, pf - pb + jac, torch.zeros_like(pf))
    pf_masked = torch.where(smask, pf, torch.zeros_like(pf))
    total_omega = scalar_sum(omega, dim=-1)
    total_pf = scalar_sum(pf_masked, dim=-1)

    valid_traj = torch.isfinite(lrw)
    dead_traj = ~valid_traj
    valid_f = valid_traj.to(cdtype)
    dead_f = dead_traj.to(cdtype)
    n_val = scalar_sum(valid_f).clamp_min(1.0)
    has_valid = scalar_sum(valid_f) > 0.0
    has_dead = scalar_sum(dead_f) > 0.0

    safe_dead_pf = torch.where(dead_traj, total_pf, torch.zeros_like(total_pf)).clamp(max=20.0)
    dead_pen = scalar_sum(torch.exp(safe_dead_pf) * dead_f) / scalar_sum(dead_f).clamp_min(1.0)
    dead_loss = torch.where(has_dead, dead_pen, total_pf.sum() * 0.0)

    lrw_safe = torch.where(valid_traj, lrw, torch.zeros_like(lrw))
    if state_potentials is None:
        lrw_eff = lrw_safe - ref_t.reshape(-1) if ref_t is not None else lrw_safe
        disc = total_omega - lrw_eff
        if center_root_log_z and ref_t is None:
            mean_disc = (scalar_sum(disc * valid_f) / n_val).detach()
            resid = torch.where(valid_traj, disc - mean_disc, torch.zeros_like(disc))
        else:
            resid = torch.where(valid_traj, disc, torch.zeros_like(disc))
        tb_valid = 0.5 * scalar_sum(resid.pow(2) * valid_f) / n_val
        return torch.where(has_valid, tb_valid, total_pf.sum() * 0.0) + dead_loss

    phi_in = promote_at_least_fp32(state_potentials).to(cdtype)
    phi_nonterm = phi_in[:, :t_max]
    if intermediate_energies is not None:
        e_in = promote_at_least_fp32(intermediate_energies).to(cdtype)[:, :t_max]
        if beta is None:
            beta_eff = torch.ones((bsz, 1), dtype=cdtype, device=pf.device)
        elif isinstance(beta, torch.Tensor):
            beta_eff = beta.to(device=pf.device, dtype=cdtype).reshape(-1, 1)
            if beta_eff.shape[0] == 1 and bsz > 1:
                beta_eff = beta_eff.expand(bsz, 1)
        else:
            beta_eff = torch.full((bsz, 1), float(beta), dtype=cdtype, device=pf.device)
        e_rel = e_in - e_in[:, :1]
    else:
        e_rel = None
        beta_eff = None

    if ref_t is not None:
        base_phi = phi_nonterm - beta_eff * e_rel if (e_rel is not None and beta_eff is not None) else phi_nonterm
        nonterm_pad = F.pad(base_phi, (0, 1))
        term_vals = (lrw_safe - ref_t.reshape(-1)).unsqueeze(1)
    elif center_root_log_z:
        tilde_phi = phi_nonterm - phi_nonterm[:, :1]
        if e_rel is not None and beta_eff is not None:
            tilde_phi = tilde_phi - beta_eff * e_rel
        # Subtracting batch-mean lrw_mean from both z_offset and terminal lrw_safe preserves
        # Phi(s_i) - Phi(s_j) identically while avoiding large-offset FP32 cancellation.
        lrw_mean = (scalar_sum(lrw_safe * valid_f) / n_val).detach()
        omega_mean = (scalar_sum(total_omega * valid_f) / n_val).detach()
        nonterm_pad = F.pad(tilde_phi - omega_mean, (0, 1))
        term_vals = (lrw_safe - lrw_mean).unsqueeze(1)
    else:
        base_phi = phi_nonterm - beta_eff * e_rel if (e_rel is not None and beta_eff is not None) else phi_nonterm
        nonterm_pad = F.pad(base_phi, (0, 1))
        term_vals = lrw_safe.unsqueeze(1)

    t_b = smask.to(torch.int64).sum(dim=-1)
    idx_grid = torch.arange(t_max + 1, device=pf.device).unsqueeze(0)
    phi_full = torch.where(idx_grid < t_b.unsqueeze(1), nonterm_pad, term_vals)

    cum_omega = torch.cat(
        (torch.zeros((bsz, 1), dtype=cdtype, device=pf.device), torch.cumsum(omega, dim=-1)),
        dim=-1,
    )
    i_idx = torch.arange(t_max + 1, device=pf.device).reshape(1, t_max + 1, 1)
    j_idx = torch.arange(t_max + 1, device=pf.device).reshape(1, 1, t_max + 1)
    tb_3d = t_b.reshape(bsz, 1, 1)
    pair_mask = (j_idx > i_idx) & (i_idx < tb_3d) & (j_idx <= tb_3d) & valid_traj.reshape(bsz, 1, 1)

    span = (j_idx - i_idx - 1).clamp_min(0).to(cdtype)
    lam = max(0.0, float(subtb_lambda))
    lam_w = (span == 0.0).to(cdtype) if lam == 0.0 else torch.pow(torch.full_like(span, lam), span)
    w_mask = torch.where(pair_mask, lam_w, torch.zeros_like(lam_w))

    delta_ij = phi_full.unsqueeze(2) + (cum_omega.unsqueeze(1) - cum_omega.unsqueeze(2)) - phi_full.unsqueeze(1)
    w_row_sum = scalar_sum(w_mask, dim=(-2, -1))
    row_active = (w_row_sum > 0.0) & valid_traj
    row_loss = 0.5 * scalar_sum(w_mask * delta_ij.pow(2), dim=(-2, -1)) / w_row_sum.clamp_min(1e-12)
    n_active = scalar_sum(row_active.to(cdtype)).clamp_min(1.0)
    subtb_valid = scalar_sum(torch.where(row_active, row_loss, torch.zeros_like(row_loss))) / n_active
    has_active = scalar_sum(row_active.to(cdtype)) > 0.0
    return torch.where(has_active, subtb_valid, total_pf.sum() * 0.0) + dead_loss


class ConserverGFlowNetHead(nn.Module):
    """Unified discrete DAG and continuous `S^{d-1}` / `SO(d)` Lie-manifold GFlowNet policy head (`Ch16`)."""

    def __init__(
        self,
        d_model: int,
        num_actions: int = 0,
        continuous_dim: int = 0,
        num_reflections: int = 4,
        min_log_std: float = -4.0,
        max_log_std: float = 1.0,
        decouple_phi_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_actions = int(num_actions)
        self.continuous_dim = int(continuous_dim)
        self.num_reflections = max(1, int(num_reflections))
        self.num_pairs = max(1, (self.num_reflections + 1) // 2)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)
        self.decouple_phi_mlp = bool(decouple_phi_mlp)

        self.pool_norm = RMSNorm(self.d_model)
        self.beta_mlp = nn.Sequential(
            nn.Linear(2, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            RMSNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
        )
        if self.decouple_phi_mlp:
            self.phi_mlp: Optional[nn.Sequential] = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
                RMSNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
            )
        else:
            self.register_module("phi_mlp", None)
        self.phi_head = nn.Linear(self.d_model, 1)

        if self.num_actions > 0:
            self.pf_head = nn.Linear(self.d_model, self.num_actions)
            self.pb_head = nn.Linear(self.d_model, self.num_actions)
        else:
            self.register_module("pf_head", None)
            self.register_module("pb_head", None)

        if self.continuous_dim > 0:
            if self.continuous_dim < 2:
                raise ValueError(f"continuous_dim must be >= 2 when enabled, got {continuous_dim}.")
            sc = 1.0 / math.sqrt(float(self.continuous_dim))
            self.fwd_v_base = nn.Parameter(torch.randn(self.num_pairs, self.continuous_dim) * sc)
            self.bwd_v_base = nn.Parameter(torch.randn(self.num_pairs, self.continuous_dim) * sc)
            self.fwd_state_mlp = nn.Sequential(
                nn.Linear(self.continuous_dim, self.d_model),
                RMSNorm(self.d_model),
            )
            self.bwd_state_mlp = nn.Sequential(
                nn.Linear(self.continuous_dim, self.d_model),
                RMSNorm(self.d_model),
            )
            self.bwd_cond_mlp = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
                RMSNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.SiLU(),
            )
            self.fwd_delta_head = nn.Linear(self.d_model, self.num_pairs * self.continuous_dim)
            self.bwd_delta_head = nn.Linear(self.d_model, self.num_pairs * self.continuous_dim)
            self.fwd_log_std_head = nn.Linear(self.d_model, 1)
            self.bwd_log_std_head = nn.Linear(self.d_model, 1)
            nn.init.normal_(self.fwd_delta_head.weight, std=0.05)
            nn.init.zeros_(self.fwd_delta_head.bias)
            nn.init.normal_(self.bwd_delta_head.weight, std=0.05)
            nn.init.zeros_(self.bwd_delta_head.bias)
            nn.init.normal_(self.fwd_log_std_head.weight, std=0.02)
            nn.init.constant_(self.fwd_log_std_head.bias, -1.2)
            nn.init.normal_(self.bwd_log_std_head.weight, std=0.02)
            nn.init.constant_(self.bwd_log_std_head.bias, -1.2)

    def _embed_beta(
        self,
        beta: Union[float, torch.Tensor],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        cdtype = scalar_accum_dtype(dtype)
        if isinstance(beta, torch.Tensor):
            b_t = beta.to(device=device, dtype=cdtype).reshape(-1, 1)
            if b_t.shape[0] == 1 and batch_size > 1:
                b_t = b_t.expand(batch_size, 1)
        else:
            b_t = torch.full((batch_size, 1), float(beta), dtype=cdtype, device=device)
        b_pos = b_t.clamp_min(1e-4)
        feats = torch.cat((torch.log(b_pos), 1.0 / (1.0 + b_pos)), dim=-1)
        p_dt = self.beta_mlp[0].weight.dtype
        return self.beta_mlp(feats.to(p_dt)).to(dtype)

    def _pool_section_normed(self, sec: Union[Section, torch.Tensor]) -> torch.Tensor:
        if isinstance(sec, Section):
            vals = sec.values
            acc_dt = scalar_accum_dtype(vals.dtype)
            vmask = sec.valid_mask.to(torch.bool)
            any_v = vmask.any(dim=-1, keepdim=True)
            lv = sec.log_vol.to(acc_dt)
            masked_lv = torch.where(vmask, lv, torch.full_like(lv, -1e30))
            safe_lv = torch.where(any_v, masked_lv, torch.zeros_like(lv))
            weights = torch.where(vmask & any_v, scalar_softmax_fp32(safe_lv, dim=-1), torch.zeros_like(lv))
            pooled = scalar_sum(vals.to(acc_dt) * weights.unsqueeze(-1), dim=1).to(vals.dtype)
            return self.pool_norm(pooled)
        pooled = sec if sec.ndim == 2 else sec.mean(dim=1)
        return self.pool_norm(pooled)

    @staticmethod
    def _masked_log_softmax(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        acc_dt = scalar_accum_dtype(logits.dtype)
        lg = logits.to(acc_dt)
        if mask is None:
            return lg - scalar_logsumexp(lg, dim=-1, keepdim=True)
        m_bool = mask.to(torch.bool)
        any_m = m_bool.any(dim=-1, keepdim=True)
        masked_lg = torch.where(m_bool, lg, torch.full_like(lg, -1e30))
        safe_lg = torch.where(any_m, masked_lg, torch.zeros_like(lg))
        log_p = safe_lg - scalar_logsumexp(safe_lg, dim=-1, keepdim=True)
        return torch.where(m_bool & any_m, log_p, torch.full_like(log_p, -1e30))

    def discrete_step_logprobs(
        self,
        sec: Union[Section, torch.Tensor],
        action_mask: Optional[torch.Tensor] = None,
        backward_mask: Optional[torch.Tensor] = None,
        beta: Union[float, torch.Tensor] = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluates discrete DAG `(log_pf, log_pb, phi)` from measure-pooled `Section` and `beta`."""
        if self.num_actions <= 0 or self.pf_head is None or self.pb_head is None:
            raise RuntimeError("ConserverGFlowNetHead was initialized with num_actions=0.")
        p_dt = self.phi_head.weight.dtype
        h_sec = self._pool_section_normed(sec).to(p_dt)
        beta_emb = self._embed_beta(beta, h_sec.shape[0], h_sec.device, p_dt)
        h_in = h_sec + beta_emb
        ctx = self.cond_mlp(h_in)
        phi_ctx = self.phi_mlp(h_in) if self.phi_mlp is not None else ctx
        log_pf = self._masked_log_softmax(self.pf_head(ctx), action_mask)
        log_pb = self._masked_log_softmax(self.pb_head(ctx), backward_mask)
        phi = promote_at_least_fp32(self.phi_head(phi_ctx)).squeeze(-1)
        return log_pf, log_pb, phi

    @staticmethod
    def _spherical_tangent_gaussian_logprob(
        mean_vec: torch.Tensor,
        target_vec: torch.Tensor,
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluates Riemannian `S^{d-1}` exponential-map Gaussian log-density (`d - 1` tangent DoF)."""
        acc_dt = scalar_accum_dtype(mean_vec.dtype)
        u_mean = safe_unit_normalize(mean_vec.to(acc_dt), dim=-1)
        u_tgt = safe_unit_normalize(target_vec.to(acc_dt), dim=-1)
        _, u_perp, cos_th, _ = decompose_par_orth_2pass(u_mean, u_tgt)
        perp_sq = scalar_norm_sq(u_perp, dim=-1, keepdim=True)
        active = perp_sq > 1e-24
        sin_safe = torch.where(active, perp_sq, torch.ones_like(perp_sq)).sqrt()
        sin_th = torch.where(active, sin_safe, torch.zeros_like(sin_safe))
        theta = torch.atan2(sin_th, cos_th.clamp(-1.0, 1.0))
        dof = float(mean_vec.shape[-1] - 1)
        ls = log_std.to(acc_dt)
        var = torch.exp(2.0 * ls)
        log_gauss = -0.5 * (theta.pow(2) / var) - dof * ls - 0.5 * dof * math.log(2.0 * math.pi)
        sinc = torch.where(theta > 1e-4, sin_th / theta.clamp_min(1e-4), 1.0 - theta.pow(2) / 6.0).clamp_min(1e-6)
        log_jac = float(mean_vec.shape[-1] - 2) * torch.log(sinc)
        return (log_gauss - log_jac).squeeze(-1)

    def _lie_branch_params(
        self,
        state_vec: torch.Tensor,
        sec: Optional[Union[Section, torch.Tensor]],
        beta: Union[float, torch.Tensor],
        forward: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        p_dt = self.phi_head.weight.dtype
        bsz = state_vec.shape[0]
        u_state = safe_unit_normalize(state_vec, dim=-1).to(p_dt)
        state_mlp = self.fwd_state_mlp if forward else self.bwd_state_mlp
        delta_head = self.fwd_delta_head if forward else self.bwd_delta_head
        ls_head = self.fwd_log_std_head if forward else self.bwd_log_std_head
        v_base = self.fwd_v_base if forward else self.bwd_v_base

        h = state_mlp(u_state) + self._embed_beta(beta, bsz, state_vec.device, p_dt)
        if sec is not None:
            h = h + self._pool_section_normed(sec).to(p_dt)
        ctx = self.cond_mlp(h) if forward else self.bwd_cond_mlp(h)
        phi_ctx = (self.phi_mlp(h) if self.phi_mlp is not None else ctx) if forward else ctx
        delta_v = delta_head(ctx).reshape(bsz, self.num_pairs, self.continuous_dim)
        log_std = promote_at_least_fp32(ls_head(ctx)).clamp(self.min_log_std, self.max_log_std)
        v_base_b = v_base.unsqueeze(0).expand(bsz, self.num_pairs, self.continuous_dim)
        return v_base_b, delta_v, log_std, phi_ctx

    def forward_rotation_matrix(
        self,
        z: torch.Tensor,
        sec: Optional[Union[Section, torch.Tensor]] = None,
        beta: Union[float, torch.Tensor] = 1.0,
    ) -> torch.Tensor:
        """Materializes the exact `(B, d, d)` `SO(d)` forward rotation matrix (`det == +1`, `log|det R| == 0`)."""
        if self.continuous_dim <= 0:
            raise RuntimeError("ConserverGFlowNetHead was initialized with continuous_dim=0.")
        from conserver.distributed_and_robustness import ContinuumPIJEPA

        acc_dt = scalar_accum_dtype(z.dtype)
        bsz = z.shape[0]
        v_base_b, delta_v, _, _ = self._lie_branch_params(z, sec=sec, beta=beta, forward=True)
        eye_b = torch.eye(self.continuous_dim, dtype=acc_dt, device=z.device).unsqueeze(0).expand(
            bsz, self.continuous_dim, self.continuous_dim
        )
        cols = ContinuumPIJEPA.incremental_double_householder(
            eye_b, v_base_b.to(acc_dt).unsqueeze(1), delta_v.to(acc_dt).unsqueeze(1)
        )
        return cols.transpose(-2, -1)

    def continuous_step(
        self,
        z: torch.Tensor,
        sec: Optional[Union[Section, torch.Tensor]] = None,
        beta: Union[float, torch.Tensor] = 1.0,
        z_next_override: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Executes or evaluates a Liouville-preserving `SO(d)` / `S^{d-1}` `CFlowNet` transition (`Ch16`)."""
        if self.continuous_dim <= 0:
            raise RuntimeError("ConserverGFlowNetHead was initialized with continuous_dim=0.")
        from conserver.distributed_and_robustness import ContinuumPIJEPA

        acc_dt = scalar_accum_dtype(z.dtype)
        zf = z.to(acc_dt)
        fwd_vb, delta_v_fwd, log_std_fwd, phi_ctx = self._lie_branch_params(zf, sec=sec, beta=beta, forward=True)
        z_fwd_mean = ContinuumPIJEPA.incremental_double_householder(
            zf, fwd_vb.to(acc_dt), delta_v_fwd.to(acc_dt)
        )
        phi = promote_at_least_fp32(self.phi_head(phi_ctx)).squeeze(-1).to(acc_dt)

        if z_next_override is None:
            eps = torch.randn(zf.shape, dtype=acc_dt, device=zf.device, generator=generator)
            _, eps_perp, _, mean_sq = decompose_par_orth_2pass(z_fwd_mean, eps)
            r_norm = mean_sq.clamp_min(1e-24).sqrt()
            xi_raw = torch.exp(log_std_fwd.to(acc_dt)) * eps_perp
            xi_norm_sq = scalar_norm_sq(xi_raw, dim=-1, keepdim=True)
            active_xi = xi_norm_sq > 1e-24
            xi_norm = torch.where(active_xi, xi_norm_sq, torch.ones_like(xi_norm_sq)).sqrt()
            max_ang = math.pi - 0.05
            capped_ang = max_ang * torch.tanh(xi_norm / max_ang)
            xi_scale = torch.where(active_xi & (xi_norm > 2.2), capped_ang / xi_norm, torch.ones_like(xi_norm))
            v_tan = r_norm * (xi_scale * xi_raw)
            z_next_f = ContinuumPIJEPA.geodesic_sphere_step(z_fwd_mean, v_tan).detach()
            z_next = z_next_f.to(z.dtype)
        else:
            z_next = z_next_override
            z_next_f = z_next_override.to(acc_dt)

        log_pf_step = self._spherical_tangent_gaussian_logprob(z_fwd_mean, z_next_f, log_std_fwd)
        bwd_vb, delta_v_bwd, log_std_bwd, _ = self._lie_branch_params(z_next_f, sec=sec, beta=beta, forward=False)
        z_bwd_mean = ContinuumPIJEPA.incremental_double_householder(
            z_next_f, bwd_vb.to(acc_dt), delta_v_bwd.to(acc_dt)
        )
        log_pb_step = self._spherical_tangent_gaussian_logprob(z_bwd_mean, zf, log_std_bwd)
        return z_next, log_pf_step, log_pb_step, phi


def _reduce_traj_logprob(lp: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    lpf = promote_at_least_fp32(lp).to(dt)
    return scalar_sum(lpf, dim=-1) if lpf.ndim > 1 else lpf


def gflownet_back_forth_mh_step(
    x_init: torch.Tensor,
    log_r_init: torch.Tensor,
    backtrack_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    reconstruct_fn: Callable[[torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reversible `K`-step back-and-forth Metropolis-Hastings local search step (`LS-GFN`, `Ch16`)."""
    cdtype = scalar_accum_dtype(log_r_init.dtype)
    lr_init = promote_at_least_fp32(log_r_init).to(cdtype)

    s_mid, log_pf_orig_raw, log_pb_orig_raw = backtrack_fn(x_init)
    x_prop, log_r_prop_raw, log_pf_prop_raw, log_pb_prop_raw = reconstruct_fn(s_mid)

    lr_prop = promote_at_least_fp32(log_r_prop_raw).to(cdtype)
    pf_orig = _reduce_traj_logprob(log_pf_orig_raw, cdtype)
    pb_orig = _reduce_traj_logprob(log_pb_orig_raw, cdtype)
    pf_prop = _reduce_traj_logprob(log_pf_prop_raw, cdtype)
    pb_prop = _reduce_traj_logprob(log_pb_prop_raw, cdtype)

    valid_prop = torch.isfinite(lr_prop)
    valid_init = torch.isfinite(lr_init)
    safe_r_diff = torch.where(
        valid_prop & valid_init,
        lr_prop - lr_init,
        torch.where(valid_prop & (~valid_init), torch.full_like(lr_init, 80.0), torch.full_like(lr_init, -80.0)),
    )
    log_alpha = safe_r_diff + (pb_prop - pf_prop) - (pb_orig - pf_orig)

    u = torch.rand(lr_init.shape, dtype=cdtype, device=lr_init.device, generator=generator)
    log_u = torch.log(u.clamp_min(1e-30))
    accepted_mask = valid_prop & ((log_alpha >= -1e-7) | (log_u < log_alpha))

    expand_shape = (x_init.shape[0],) + (1,) * (x_init.ndim - 1)
    x_acc = torch.where(accepted_mask.reshape(expand_shape), x_prop, x_init)
    log_r_acc = torch.where(accepted_mask, lr_prop, lr_init).to(log_r_init.dtype)
    return x_acc, log_r_acc, accepted_mask, log_alpha


class GFlowNetReplayBuffer:
    """Diversity-deduplicated reward-prioritized tensor replay buffer (`Ch16`)."""

    def __init__(self, max_size: int = 1024, sim_threshold: float = 0.85) -> None:
        self.max_size = max(1, int(max_size))
        self.sim_threshold = float(sim_threshold)
        self._states: Optional[torch.Tensor] = None
        self._log_rewards: Optional[torch.Tensor] = None

    def __len__(self) -> int:
        return 0 if self._states is None else int(self._states.shape[0])

    @property
    def states(self) -> Optional[torch.Tensor]:
        return self._states

    @property
    def log_rewards(self) -> Optional[torch.Tensor]:
        return self._log_rewards

    @staticmethod
    def _pairwise_similarity(x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        flat = x.reshape(bsz, -1)
        if flat.is_floating_point():
            u = safe_unit_normalize(promote_at_least_fp32(flat), dim=-1)
            return u @ u.transpose(0, 1)
        eq = (flat.unsqueeze(1) == flat.unsqueeze(0)).to(torch.float32)
        return eq.mean(dim=-1)

    @torch.no_grad()
    def add(self, states: torch.Tensor, log_rewards: torch.Tensor) -> int:
        """Inserts finite-reward states, evicting lower-reward near-duplicates (`sim >= sim_threshold`)."""
        lr_in = promote_at_least_fp32(log_rewards).reshape(-1)
        valid = torch.isfinite(lr_in)
        if not bool(valid.any()):
            return len(self)
        st_v = states[valid].detach()
        lr_v = lr_in[valid].detach()

        if self._states is not None and self._log_rewards is not None:
            all_st = torch.cat((self._states, st_v.to(device=self._states.device, dtype=self._states.dtype)), dim=0)
            all_lr = torch.cat((self._log_rewards, lr_v.to(device=self._log_rewards.device, dtype=self._log_rewards.dtype)), dim=0)
        else:
            all_st = st_v.clone()
            all_lr = lr_v.clone()

        order = torch.argsort(all_lr, descending=True)
        sorted_st = all_st.index_select(0, order)
        sorted_lr = all_lr.index_select(0, order)
        sim_mat = self._pairwise_similarity(sorted_st)

        n_cand = sorted_st.shape[0]
        keep_mask = torch.zeros(n_cand, dtype=torch.bool, device=sorted_st.device)
        kept_count = 0
        for idx in range(n_cand):
            if kept_count >= self.max_size:
                break
            if kept_count == 0:
                keep_mask[idx] = True
                kept_count += 1
            else:
                prev_sims = sim_mat[idx, :idx][keep_mask[:idx]]
                if not bool((prev_sims >= self.sim_threshold).any()):
                    keep_mask[idx] = True
                    kept_count += 1

        self._states = sorted_st[keep_mask]
        self._log_rewards = sorted_lr[keep_mask]
        return int(self._states.shape[0])

    def push(self, states: torch.Tensor, log_rewards: torch.Tensor) -> int:
        return self.add(states, log_rewards)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        rank_temp: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Samples a reward-prioritized batch `(states, log_rewards)` from the buffer."""
        if self._states is None or self._log_rewards is None or self._states.shape[0] == 0:
            raise RuntimeError("Cannot sample from an empty GFlowNetReplayBuffer.")
        lr_f32 = promote_at_least_fp32(self._log_rewards)
        lr_centered = lr_f32 - lr_f32.amax()
        probs = scalar_softmax_fp32(lr_centered / max(1e-4, float(rank_temp)), dim=0)
        rep = int(batch_size) > int(self._states.shape[0])
        idx = torch.multinomial(probs, num_samples=int(batch_size), replacement=rep, generator=generator)
        return self._states.index_select(0, idx), self._log_rewards.index_select(0, idx)
