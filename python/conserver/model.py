"""Master `Conserver` architecture, theory-justified configuration, looped JFB, RG hourglass, and streaming.

Monograph & Lean 4 Alignment:
- `Conserver/Part2Highway/Ch06A_LoopedTransformersAndEquilibrium.lean`
  (Pass-0 spherical anchor, Banach & Compute Transistor halting, self-speculative loop decoding, JFB)
- `Conserver/Part3BlockInternals/Ch09_EpistemicCalibrationAndRobustness.lean`
  (`EpistemicNorm`, shift-covariant `(V + 1)` `<IDK>` abstention)
- `Conserver/Part6DynamicsLifecycleAndControl/Ch17_ConserverMasterArchitecture.lean`
  (Gauge-aware depth-`muP` `post_sc = 1 / (loop_steps * sqrt(n_sublayers * n_layers))`)
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import Section, TokenIngress, pullback_rg, pushforward_rg
from conserver.fast_hardware_kernels import (
    compute_covariant_abstain_logit,
    fused_grand_canonical_tiled_ce,
)
from conserver.ffn_moe_and_block import ConserverBlock, PairTriangleLayer, apply_tangent_pisplit
from conserver.latent_attention import SurpriseStreamCache
from conserver.linear_and_gates import (
    EpistemicNorm,
    RMSNorm,
    decompose_par_orth_2pass,
    endogenous_compute_gate,
)
from conserver.optimizer_and_losses import (
    ConservativeValueHead,
    SE3FrameHead,
    SpatialWorldHead,
    costate_mpc_plan,
    hierarchical_costate_mpc_plan,
)
from conserver.orthogonal_retraction import (
    complex_polar_retract_3d,
    dyadic_polar_retract_2d,
    dyadic_polar_retract_3d,
    is_fp64_dtype,
    promote_at_least_fp32,
    quaternion_polar_retract,
    scalar_accum_dtype,
    scalar_mean_sq,
    scalar_norm_sq,
    scalar_softmax_fp32,
    scalar_sum,
    sublayer_param_dtype,
)


@dataclasses.dataclass
class ConserverConfig:
    """Theory-justified configuration for the `Conserver` architecture (`Ch17`)."""

    vocab_size: int = 32768
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 688
    kv_rank: int = 64
    rot_dim: int = 16
    n_bands: Optional[int] = None
    rope_base: float = 10000.0
    use_binary_turns: bool = False
    qk_norm: bool = False
    swa_window: Optional[int] = None
    anchor_tokens: int = 0
    train_ctx_len: int = 256
    use_pi_memory: bool = False
    pi_memory_mode: str = "exact_triangular"
    use_spin4_scan: bool = False
    use_se3_ipa: bool = False
    ipa_points: int = 4
    use_hyperbolic_qk: bool = False
    hyperbolic_dim: int = 0
    gate_mode: str = "algebraic_mixed"
    tau_g: float = 4.0
    tau_u: float = 4.0
    num_experts: int = 1
    top_k: int = 2
    shared_expert_weight: float = 0.0
    pi_mu: float = 0.5
    pi_tau: float = 2.0
    pi_mu_schedule: bool = False
    rg_group_size: int = 1
    hadamard_ffn: bool = False
    use_sheaf: bool = False
    use_pair_triangles: bool = False
    d_pair: int = 32
    max_triangle_neighbors: int = 16
    loop_steps: int = 1
    jfb_steps: int = 1
    freeze_loop_kv: bool = False
    spherical_anchor_alpha: float = 0.15
    banach_halt_tol: float = 0.0
    epistemic_s0: float = 0.25
    use_abstain_logit: bool = False
    polyphase_k: int = 1
    polyphase_sigma: float = 0.15
    tie_embeddings: bool = True
    carry_dropout: float = 0.0
    mask_token_id: Optional[int] = None
    algebra: str = "real"
    isotropic_norm: bool = False
    enable_world_head: bool = False
    num_world_actions: int = 0
    world_action_dim: int = 0
    jepa_predictor_layers: int = 0
    world_cross_patch: bool = False
    world_action_mode: str = "householder"
    enable_value_head: bool = False
    enable_se3_head: bool = False

    def __post_init__(self) -> None:
        if self.vocab_size < 0:
            raise ValueError(f"vocab_size must be >= 0, got {self.vocab_size}.")
        if self.n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {self.n_layers}.")
        if self.n_heads < 1:
            raise ValueError(f"n_heads must be >= 1, got {self.n_heads}.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}.")
        head_dim = self.d_model // self.n_heads
        if self.rot_dim < 0 or self.rot_dim > head_dim or self.rot_dim % 2 != 0:
            raise ValueError(f"rot_dim={self.rot_dim} must be an even integer in [0, {head_dim}].")
        if self.loop_steps < 1:
            raise ValueError(f"loop_steps must be >= 1, got {self.loop_steps}.")
        if self.jfb_steps < 1:
            raise ValueError(f"jfb_steps must be >= 1, got {self.jfb_steps}.")
        if self.rg_group_size < 1:
            raise ValueError(f"rg_group_size must be >= 1, got {self.rg_group_size}.")
        if self.polyphase_k < 1 or (self.polyphase_k >= 2 and self.polyphase_k % 2 != 0):
            raise ValueError(
                f"polyphase_k must be 1 or an even integer >= 2, got {self.polyphase_k}."
            )
        if self.polyphase_k >= 2 and self.d_model < 2:
            raise ValueError(
                f"d_model={self.d_model} must be >= 2 when polyphase_k={self.polyphase_k}."
            )
        if self.polyphase_sigma < 0.0:
            raise ValueError(f"polyphase_sigma must be >= 0, got {self.polyphase_sigma}.")


class Conserver(nn.Module):
    """Master multimodal `Conserver` backbone (`Ch17`)."""

    def __init__(self, cfg: ConserverConfig) -> None:
        super().__init__()
        self.cfg = cfg

        n_sublayers = self._n_sublayers()
        post_scale = 1.0 / (
            float(cfg.loop_steps) * math.sqrt(float(n_sublayers * cfg.n_layers))
        )

        if cfg.vocab_size > 0:
            self.token_ingress: Optional[TokenIngress] = TokenIngress(cfg.vocab_size, cfg.d_model)
        else:
            self.register_module("token_ingress", None)
        if cfg.loop_steps > 1:
            self.loop_norm = RMSNorm(cfg.d_model, isotropic=cfg.isotropic_norm)
        else:
            self.register_module("loop_norm", None)

        # Pseudoscalar chiral enantiomer port and optional diffusion self-conditioning port
        self.chiral_vec = nn.Parameter(
            torch.randn(cfg.d_model) * (0.25 / math.sqrt(float(cfg.d_model)))
        )

        if cfg.use_pair_triangles:
            self.pair_layer = PairTriangleLayer(
                d_pair=cfg.d_pair,
                n_heads=cfg.n_heads,
                max_neighbors=cfg.max_triangle_neighbors,
            )
        else:
            self.register_module("pair_layer", None)

        self.blocks = nn.ModuleList(
            [
                ConserverBlock(
                    d_model=cfg.d_model,
                    n_heads=cfg.n_heads,
                    d_ff=cfg.d_ff,
                    kv_rank=cfg.kv_rank,
                    rot_dim=cfg.rot_dim,
                    n_bands=cfg.n_bands,
                    rope_base=cfg.rope_base,
                    use_binary_turns=cfg.use_binary_turns,
                    qk_norm=cfg.qk_norm,
                    swa_window=cfg.swa_window,
                    anchor_tokens=cfg.anchor_tokens,
                    train_ctx_len=cfg.train_ctx_len,
                    use_pi_memory=cfg.use_pi_memory,
                    pi_memory_mode=cfg.pi_memory_mode,
                    use_spin4_scan=cfg.use_spin4_scan,
                    use_se3_ipa=cfg.use_se3_ipa,
                    ipa_points=cfg.ipa_points,
                    use_hyperbolic_qk=cfg.use_hyperbolic_qk,
                    hyperbolic_dim=cfg.hyperbolic_dim,
                    gate_mode=cfg.gate_mode,
                    tau_g=cfg.tau_g,
                    tau_u=cfg.tau_u,
                    num_experts=cfg.num_experts,
                    top_k=cfg.top_k,
                    shared_expert_weight=cfg.shared_expert_weight,
                    pi_mu=cfg.pi_mu,
                    pi_tau=cfg.pi_tau,
                    use_sheaf=cfg.use_sheaf,
                    carry_dropout=cfg.carry_dropout,
                    post_scale=post_scale,
                    algebra=cfg.algebra,
                    isotropic_norm=cfg.isotropic_norm,
                    hadamard_ffn=cfg.hadamard_ffn,
                )
                for _ in range(cfg.n_layers)
            ]
        )

        self.out_norm = EpistemicNorm(cfg.d_model, s0=cfg.epistemic_s0, isotropic=cfg.isotropic_norm)
        if cfg.vocab_size > 0:
            self.lm_head: Optional[nn.Linear] = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
            if cfg.tie_embeddings and self.token_ingress is not None:
                self.lm_head.weight = self.token_ingress.embed.weight
            else:
                nn.init.normal_(self.lm_head.weight, mean=0.0, std=1.0 / math.sqrt(float(cfg.d_model)))
            self.lm_head.weight._conserver_adam_only = True  # type: ignore[attr-defined]
        else:
            self.register_module("lm_head", None)
        self.logit_scale: float = 1.0
        self.abstain_bias = (
            nn.Parameter(torch.full((1,), math.log(float(max(2, cfg.vocab_size))) * 0.5))
            if (cfg.use_abstain_logit and cfg.vocab_size > 0)
            else None
        )
        if cfg.polyphase_k >= 2:
            self.phase_ports: Optional[nn.Parameter] = nn.Parameter(torch.empty(cfg.d_model, 2))
            nn.init.orthogonal_(self.phase_ports)
        else:
            self.register_parameter("phase_ports", None)

        self.world_head = (
            SpatialWorldHead(
                cfg.d_model,
                num_actions=cfg.num_world_actions,
                action_dim=cfg.world_action_dim,
                predictor_layers=cfg.jepa_predictor_layers,
                cross_patch_interact=cfg.world_cross_patch,
                action_mode=cfg.world_action_mode,
            )
            if cfg.enable_world_head
            else None
        )
        self.value_head = ConservativeValueHead(cfg.d_model) if cfg.enable_value_head else None
        self.se3_head = SE3FrameHead(cfg.d_model) if cfg.enable_se3_head else None

    def _n_sublayers(self) -> int:
        return 3 if self.cfg.use_sheaf else 2

    def active_loop_steps(
        self,
        progress: Optional[float] = None,
        override_loops: Optional[int] = None,
    ) -> int:
        """Supports `pass_scheduled_loop` expressive warmup (`Ch06A`) when `progress in [0, 1]` is given."""
        if override_loops is not None:
            return max(1, int(override_loops))
        if progress is None or self.cfg.loop_steps <= 1:
            return self.cfg.loop_steps
        p = min(1.0, max(0.0, float(progress)))
        return max(1, min(self.cfg.loop_steps, int(math.ceil(p * float(self.cfg.loop_steps)))))

    def sublayer_pi_mus(self, total_loops: Optional[int] = None) -> List[float]:
        """Returns per-sublayer `PI-Split` radial damping schedule (`mu(0, 0) = 0 -> pi_mu`, `Ch05C`)."""
        r_loops = max(1, int(self.cfg.loop_steps if total_loops is None else total_loops))
        total_steps = r_loops * len(self.blocks) * self._n_sublayers()
        if total_steps <= 0:
            return []
        if not self.cfg.pi_mu_schedule or total_steps == 1:
            return [float(self.cfg.pi_mu)] * total_steps
        return [
            float(self.cfg.pi_mu) * (float(idx) / float(total_steps - 1))
            for idx in range(total_steps)
        ]

    def _sublayer_mus_at(
        self, all_mus: List[float], lp: int, b_idx: int
    ) -> Optional[Tuple[float, ...]]:
        if not all_mus:
            return None
        n_sub = self._n_sublayers()
        mu_off = (lp * len(self.blocks) + b_idx) * n_sub
        return tuple(all_mus[mu_off : mu_off + n_sub])

    def _apply_chiral_port(
        self,
        h: torch.Tensor,
        chiral_sign: Optional[torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        touch_unused: bool = False,
    ) -> torch.Tensor:
        if chiral_sign is not None:
            cs = chiral_sign.to(h.dtype)
            if cs.ndim == 2:
                cs = cs.unsqueeze(-1)
            if valid_mask is not None:
                cs = torch.where(valid_mask.unsqueeze(-1), cs, torch.zeros_like(cs))
            return h + cs * self.chiral_vec.to(h.dtype).view(1, 1, -1)
        if touch_unused:
            return h + 0.0 * self.chiral_vec.to(h.dtype).sum()
        return h

    def _effective_anchor_alpha(self, branch_scale: float = 1.0) -> float:
        a = float(self.cfg.spherical_anchor_alpha)
        if a <= 0.0:
            return 0.0
        if a >= 1.0:
            return 1.0
        s = float(branch_scale)
        return (s * a) / max(1e-12, 1.0 - a + s * a)

    def _retract_loop_carrier(
        self,
        h_cur: torch.Tensor,
        h_prev_loop: torch.Tensor,
        anchor_ref: torch.Tensor,
        lp: int,
        compute_lambda: float,
        p_sink_accum: List[torch.Tensor],
        branch_scale: float = 1.0,
    ) -> torch.Tensor:
        assert self.loop_norm is not None
        a_eff = self._effective_anchor_alpha(branch_scale)
        h_cand = self.loop_norm((1.0 - a_eff) * h_cur + a_eff * anchor_ref).to(h_cur.dtype)
        if compute_lambda > 0.0 and lp >= 1 and len(p_sink_accum) > 0:
            g_tok = endogenous_compute_gate(
                h_cand - h_prev_loop,
                compute_lambda=compute_lambda,
                unfamiliarity=p_sink_accum[-1].mean(dim=1),
                carrier_ref=h_prev_loop,
            ).to(h_cand.dtype)
            h_cand = self.loop_norm((1.0 - g_tok) * h_prev_loop + g_tok * h_cand).to(h_cur.dtype)
        return h_cand

    def _epistemic_psink_fallback(self, h: torch.Tensor) -> torch.Tensor:
        return (1.0 - self.out_norm.confidence(h)).clamp(1e-6, 1.0 - 1e-6)

    def _resolve_abstain_psink(
        self, h_final: torch.Tensor, mean_p_sink: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        if self.abstain_bias is None:
            return None
        return self._epistemic_psink_fallback(h_final) if mean_p_sink is None else mean_p_sink

    def _norm_for_lm_head(
        self, h_final: torch.Tensor, target_dtype: Optional[torch.dtype] = None
    ) -> Tuple[torch.Tensor, torch.dtype]:
        assert self.lm_head is not None
        if is_fp64_dtype(h_final.dtype):
            head_dt = sublayer_param_dtype(h_final.dtype, self.lm_head.weight.dtype)
        elif torch.is_autocast_enabled():
            head_dt = torch.get_autocast_dtype(h_final.device.type)
        elif target_dtype in (torch.float16, torch.bfloat16):
            head_dt = target_dtype  # type: ignore[assignment]
        else:
            head_dt = sublayer_param_dtype(h_final.dtype, self.lm_head.weight.dtype)
        if isinstance(self.out_norm, (RMSNorm, EpistemicNorm)):
            return self.out_norm(h_final, out_dtype=head_dt), head_dt
        return self.out_norm(h_final).to(head_dt), head_dt

    def _apply_self_cond_dropout(self, self_cond: torch.Tensor, ref_dtype: torch.dtype) -> torch.Tensor:
        sc = self_cond.to(ref_dtype)
        if not self.training or self.cfg.carry_dropout <= 0.0:
            return sc
        if self.cfg.carry_dropout >= 1.0:
            return torch.zeros_like(sc)
        keep_prob = 1.0 - self.cfg.carry_dropout
        mask = torch.bernoulli(
            torch.full((sc.shape[0],) + (1,) * (sc.ndim - 1), keep_prob, device=sc.device, dtype=ref_dtype)
        )
        return sc * mask

    def _run_backbone(
        self,
        inputs: torch.Tensor | Section,
        is_causal: bool = True,
        edge_index: Optional[torch.Tensor] = None,
        pair_feat: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        loop_steps: Optional[int] = None,
        progress: Optional[float] = None,
        halt_tol: Optional[float] = None,
        self_cond: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        return_trajectory: bool = False,
    ) -> Tuple[Section, Optional[torch.Tensor], int, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor | float]]:
        if isinstance(inputs, Section):
            sec0 = inputs
        else:
            if self.token_ingress is None:
                raise ValueError("Conserver configured with vocab_size=0 expects Section inputs.")
            sec0 = self.token_ingress(inputs)

        # Keep Section.values residual highway in >= FP32 across blocks & loops (Ch05C)
        h_init = self._apply_chiral_port(
            promote_at_least_fp32(sec0.values),
            sec0.chiral_sign,
            valid_mask=sec0.valid_mask,
            touch_unused=self.training,
        )
        if self_cond is not None:
            h_init = h_init + self._apply_self_cond_dropout(self_cond, h_init.dtype)

        sec0 = sec0.replace_values(h_init)

        # Optional causal RG hourglass sequence compression around inner blocks/loops (Ch06B, Ch11A)
        use_rg = self.cfg.rg_group_size > 1
        sec_fine_base = sec0
        sec_work_in = pushforward_rg(sec0, group_size=self.cfg.rg_group_size) if use_rg else sec0

        total_loops = self.active_loop_steps(progress=progress, override_loops=loop_steps)
        branch_scale = float(self.cfg.loop_steps) / float(max(1, total_loops))
        eff_halt_tol = self.cfg.banach_halt_tol if halt_tol is None else float(halt_tol)
        grad_start = max(0, total_loops - self.cfg.jfb_steps)

        with torch.no_grad() if grad_start > 0 else contextlib.nullcontext():
            h0_sph_warmup = (
                self.loop_norm(sec_work_in.values.detach()).to(sec_work_in.values.dtype)
                if (total_loops > 1 and self.loop_norm is not None)
                else sec_work_in.values.detach()
            )

        if total_loops > 1 and self.loop_norm is not None:
            h0_sph_live = self.loop_norm(sec_work_in.values).to(sec_work_in.values.dtype)
        elif self.loop_norm is not None:
            h0_sph_live = sec_work_in.values + 0.0 * self.loop_norm.weight.to(sec_work_in.values.dtype).sum()
        else:
            h0_sph_live = sec_work_in.values

        sec = sec_work_in.replace_values(h0_sph_warmup if grad_start > 0 else h0_sph_live)

        pair_bias: Optional[torch.Tensor] = None
        if self.pair_layer is not None and pair_feat is not None:
            _, pair_bias = self.pair_layer(
                pair_feat, compute_lambda=compute_lambda, valid_mask=sec.valid_mask
            )

        trajectory: List[torch.Tensor] = [sec.values] if return_trajectory else []
        loop_trajectory: List[torch.Tensor] = [sec.values] if return_trajectory else []
        frozen_kvs: Optional[List[Tuple[Any, ...]]] = None
        executed_loops = 0
        p_sink_accum: List[torch.Tensor] = []
        active_experts_accum: List[torch.Tensor | float] = []
        a_eff = self._effective_anchor_alpha(branch_scale)
        rho_contract = 1.0 - a_eff
        prev_rel_dist: Optional[float] = None

        all_mus = self.sublayer_pi_mus(total_loops=total_loops)
        need_abstain_psink = self.abstain_bias is not None

        shared_rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if len(self.blocks) > 1 and self.blocks[0].attn.rot_dim > 0:
            a0 = self.blocks[0].attn
            same_rope = all(
                b.attn.rot_dim == a0.rot_dim
                and b.attn._rot_bands == a0._rot_bands
                and b.attn.rope is not None
                and a0.rope is not None
                and b.attn.rope.base == a0.rope.base
                and b.attn.rope.use_binary_turns == a0.rope.use_binary_turns
                for b in self.blocks[1:]
            )
            if same_rope:
                shared_rope = a0._compute_rope_band_tables(sec.coords, scalar_accum_dtype(sec.values.dtype))

        outer_grad_enabled = torch.is_grad_enabled()
        input_grad_req = isinstance(inputs, Section) and bool(inputs.values.requires_grad)
        need_live_kv_replay = (
            grad_start > 0
            and self.cfg.freeze_loop_kv
            and outer_grad_enabled
            and (self.training or input_grad_req)
        )
        lp0_moe_biases: Dict[int, torch.Tensor] = (
            {
                i: b.ffn.expert_bias.detach().clone()
                for i, b in enumerate(self.blocks)
                if b.ffn.num_experts > 1
            }
            if need_live_kv_replay
            else {}
        )
        lp0_cpu_rng = (
            torch.random.get_rng_state()
            if (need_live_kv_replay and self.training and self.cfg.carry_dropout > 0.0)
            else None
        )
        lp0_cuda_rng = (
            torch.cuda.get_rng_state(sec.values.device)
            if (lp0_cpu_rng is not None and sec.values.is_cuda)
            else None
        )

        for lp in range(total_loops):
            is_warmup = lp < grad_start
            if lp == grad_start and grad_start > 0:
                sec = sec.replace_values(sec.values.detach())
                if need_live_kv_replay:
                    saved_moe_biases = {
                        i: self.blocks[i].ffn.expert_bias.detach().clone()
                        for i in lp0_moe_biases
                    }
                    for i, b_bias in lp0_moe_biases.items():
                        self.blocks[i].ffn.expert_bias.copy_(b_bias)
                        self.blocks[i].ffn._suppress_moe_bias_update = True
                    cur_cpu_rng = torch.random.get_rng_state() if lp0_cpu_rng is not None else None
                    cur_cuda_rng = (
                        torch.cuda.get_rng_state(sec.values.device)
                        if lp0_cuda_rng is not None
                        else None
                    )
                    if lp0_cpu_rng is not None:
                        torch.random.set_rng_state(lp0_cpu_rng)
                    if lp0_cuda_rng is not None:
                        torch.cuda.set_rng_state(lp0_cuda_rng, device=sec.values.device)
                    try:
                        sec_kv_live = sec_work_in.replace_values(h0_sph_live)
                        live_frozen_kvs: List[Tuple[Any, ...]] = []
                        for b_idx, block in enumerate(self.blocks):
                            sub_mus_0 = self._sublayer_mus_at(all_mus, 0, b_idx)
                            sec_kv_live, aux_kv = block(
                                sec_kv_live,
                                is_causal=is_causal,
                                edge_index=edge_index,
                                pair_bias=pair_bias,
                                compute_lambda=compute_lambda,
                                frozen_kv=None,
                                loop_idx=0,
                                branch_scale=branch_scale,
                                sublayer_mus=sub_mus_0,
                                return_aux=True,
                                precomputed_rope=shared_rope,
                            )
                            live_frozen_kvs.append(aux_kv["kv"])
                        frozen_kvs = live_frozen_kvs
                    finally:
                        for i, cur_b in saved_moe_biases.items():
                            self.blocks[i].ffn.expert_bias.copy_(cur_b)
                            self.blocks[i].ffn._suppress_moe_bias_update = False
                        if cur_cpu_rng is not None:
                            torch.random.set_rng_state(cur_cpu_rng)
                        if cur_cuda_rng is not None:
                            torch.cuda.set_rng_state(cur_cuda_rng, device=sec.values.device)

            with (torch.no_grad() if is_warmup else contextlib.nullcontext()):
                anchor_ref = h0_sph_warmup if is_warmup else h0_sph_live
                h_prev_loop = sec.values
                next_frozen_kvs: List[Tuple[Any, ...]] = []

                need_block_aux = (
                    return_diagnostics
                    or (self.cfg.freeze_loop_kv and lp == 0)
                    or (total_loops > 1 and compute_lambda > 0.0)
                    or need_abstain_psink
                )
                for b_idx, block in enumerate(self.blocks):
                    f_kv = (
                        frozen_kvs[b_idx]
                        if (self.cfg.freeze_loop_kv and frozen_kvs is not None and lp > 0)
                        else None
                    )
                    sub_mus = self._sublayer_mus_at(all_mus, lp, b_idx)
                    blk_out = block(
                        sec,
                        is_causal=is_causal,
                        edge_index=edge_index,
                        pair_bias=pair_bias,
                        compute_lambda=compute_lambda,
                        frozen_kv=f_kv,
                        loop_idx=lp,
                        branch_scale=branch_scale,
                        sublayer_mus=sub_mus,
                        return_aux=need_block_aux,
                        precomputed_rope=shared_rope,
                    )
                    if need_block_aux:
                        sec, aux = blk_out
                        if lp == 0 and self.cfg.freeze_loop_kv:
                            kv_pair = aux["kv"]
                            next_frozen_kvs.append(
                                tuple(t.detach() if isinstance(t, torch.Tensor) else t for t in kv_pair)
                                if is_warmup
                                else kv_pair
                            )
                        p_sink_accum.append(aux["p_sink"].detach() if is_warmup else aux["p_sink"])
                        if return_diagnostics:
                            active_experts_accum.append(aux["active_experts"])
                    else:
                        sec = blk_out
                    if return_trajectory:
                        trajectory.append(sec.values)

                if lp == 0 and self.cfg.freeze_loop_kv:
                    frozen_kvs = next_frozen_kvs

                executed_loops += 1
                if total_loops > 1 and self.loop_norm is not None:
                    h_cand = self._retract_loop_carrier(
                        sec.values,
                        h_prev_loop,
                        anchor_ref,
                        lp,
                        compute_lambda,
                        p_sink_accum,
                        branch_scale=branch_scale,
                    )
                    sec = sec.replace_values(h_cand)
                    if return_trajectory:
                        loop_trajectory.append(sec.values)

                    # Axis 1 of Compute Transistor: eval-time early loop halting when max_t delta_t^2 < 0.5 * lambda_C
                    if not self.training and compute_lambda > 0.0:
                        hc_f = promote_at_least_fp32(h_cand.detach())
                        hp_f = promote_at_least_fp32(h_prev_loop.detach())
                        rel_delta_sq = scalar_mean_sq(hc_f - hp_f, dim=-1) / scalar_mean_sq(
                            hp_f, dim=-1
                        ).clamp_min(1e-12)
                        if sec.valid_mask is not None:
                            rel_delta_sq = torch.where(
                                sec.valid_mask, rel_delta_sq, torch.zeros_like(rel_delta_sq)
                            )
                        if float(rel_delta_sq.amax().cpu()) < 0.5 * float(compute_lambda):
                            break

                    if eff_halt_tol > 0.0:
                        hc_d = promote_at_least_fp32(h_cand.detach())
                        hp_d = promote_at_least_fp32(h_prev_loop.detach())
                        step_dist = scalar_norm_sq(hc_d - hp_d, dim=-1).sqrt()
                        ref_norm = scalar_norm_sq(hc_d, dim=-1).sqrt().clamp_min(1e-8)
                        rel_tok = step_dist / ref_norm
                        if sec.valid_mask is not None and not sec.is_uniform_valid:
                            vm_f = sec.valid_mask.to(rel_tok.dtype)
                            rel_dist = float(
                                (scalar_sum(rel_tok * vm_f) / scalar_sum(vm_f).clamp_min(1.0)).cpu()
                            )
                        else:
                            rel_dist = float(rel_tok.mean().cpu())
                        if lp >= 1 and prev_rel_dist is not None:
                            rho_emp = min(rho_contract, rel_dist / max(prev_rel_dist, 1e-6))
                            certified_bound = (rho_emp / max(1e-6, 1.0 - rho_emp)) * rel_dist
                            if certified_bound <= eff_halt_tol:
                                if is_warmup and outer_grad_enabled:
                                    # Run one tracked JFB step before halting so backbone parameters receive gradients
                                    grad_start = lp + 1
                                else:
                                    break
                        prev_rel_dist = rel_dist

                elif return_trajectory:
                    loop_trajectory.append(sec.values)

        if use_rg:
            coarse_delta = sec.replace_values(sec.values - sec_work_in.values)
            pulled = pullback_rg(
                coarse_delta,
                sec_fine_base,
                group_size=self.cfg.rg_group_size,
                is_causal=is_causal,
            )
            # pullback_rg(..., is_causal=True) already returns fine_template.values + coarse_delta
            sec_final = (
                pulled
                if is_causal
                else sec_fine_base.replace_values(sec_fine_base.values + pulled.values)
            )
            if len(p_sink_accum) > 0:
                ps_coarse = torch.stack(p_sink_accum, dim=0).mean(dim=(0, 2))
                fine_len = sec_fine_base.values.shape[1]
                n_coarse = ps_coarse.shape[1]
                b_sz = max(1, int(self.cfg.rg_group_size))
                t_idx = torch.arange(fine_len, device=ps_coarse.device, dtype=torch.int64)
                tok_ps = self._epistemic_psink_fallback(sec_final.values).to(ps_coarse.dtype)
                if is_causal:
                    c_raw = torch.div(t_idx + 1, b_sz, rounding_mode="floor") - 1
                    mean_ps = (
                        torch.where((c_raw < 0).unsqueeze(0), tok_ps, ps_coarse.index_select(1, c_raw.clamp(0, n_coarse - 1)))
                        if n_coarse > 0
                        else tok_ps
                    )
                else:
                    mean_ps = (
                        ps_coarse.index_select(1, torch.div(t_idx, b_sz, rounding_mode="floor").clamp(0, n_coarse - 1))
                        if n_coarse > 0
                        else tok_ps
                    )
            else:
                mean_ps = None
        else:
            sec_final = sec
            mean_ps = (
                torch.stack(p_sink_accum, dim=0).mean(dim=(0, 2))
                if len(p_sink_accum) > 0
                else None
            )

        return sec_final, mean_ps, executed_loops, trajectory, loop_trajectory, active_experts_accum

    def _project_logits(
        self,
        h_final: torch.Tensor,
        mean_p_sink: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if self.lm_head is not None:
            normed, head_dt = self._norm_for_lm_head(h_final, target_dtype=target_dtype)
            vocab_logits = F.linear(normed, self.lm_head.weight.to(head_dt))
        else:
            normed = self.out_norm(h_final)
            vocab_logits = (
                normed.to(target_dtype)
                if target_dtype in (torch.float16, torch.bfloat16)
                else normed
            )
        if self.logit_scale != 1.0:
            vocab_logits = vocab_logits * self.logit_scale
        ps = self._resolve_abstain_psink(h_final, mean_p_sink)
        if ps is not None and self.abstain_bias is not None:
            idk_logit = compute_covariant_abstain_logit(vocab_logits, ps, self.abstain_bias)
            return torch.cat((vocab_logits, idk_logit), dim=-1)
        return vocab_logits

    @staticmethod
    def _polyphase_circle_coords(
        k_phases: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        half_k = k_phases // 2
        idx = torch.arange(half_k, device=device, dtype=dtype)
        mirror_idx = torch.minimum(idx, float(half_k) - idx)
        theta = mirror_idx * (2.0 * math.pi / float(k_phases))
        c = torch.cos(theta) * torch.where(idx <= (0.5 * float(half_k)), 1.0, -1.0)
        c = torch.where(2 * idx == half_k, torch.zeros_like(c), c)
        s = torch.sin(theta)
        s = torch.where(idx == 0, torch.zeros_like(s), s)
        s = torch.where(2 * idx == half_k, torch.ones_like(s), s)
        cs_half = torch.stack((c, s), dim=-1)
        return torch.cat((cs_half, -cs_half), dim=0)

    def _readout_logits(
        self,
        h_final: torch.Tensor,
        mean_p_sink: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        k_phases = int(self.cfg.polyphase_k)
        if k_phases <= 1 or self.phase_ports is None:
            return self._project_logits(h_final, mean_p_sink, target_dtype=target_dtype)

        hf = promote_at_least_fp32(h_final)
        u_phase = dyadic_polar_retract_2d(
            promote_at_least_fp32(self.phase_ports),
            allow_svd_fallback=not torch.compiler.is_compiling(),
        ).to(hf.dtype)
        cs = self._polyphase_circle_coords(k_phases, hf.device, hf.dtype)
        v_dirs = cs @ u_phase.transpose(0, 1)

        hf_k = hf.unsqueeze(0).expand(k_phases, *hf.shape)
        v_view = (k_phases,) + (1,) * (hf.ndim - 1) + (hf.shape[-1],)
        v_k = v_dirs.view(v_view).expand_as(hf_k)

        _, v_perp, _, h_sq = decompose_par_orth_2pass(hf_k, v_k, eps=1e-12)
        h_norm = h_sq.sqrt()
        v_perp_sq = v_perp.pow(2).sum(dim=-1, keepdim=True)
        v_perp_active = v_perp_sq > (0.0 if is_fp64_dtype(hf.dtype) else 1e-24)
        safe_vp_norm = torch.where(v_perp_active, v_perp_sq, torch.ones_like(v_perp_sq)).sqrt()
        unit_v_perp = torch.where(v_perp_active, v_perp / safe_vp_norm, torch.zeros_like(v_perp))

        step_k = hf_k + float(self.cfg.polyphase_sigma) * h_norm * unit_v_perp
        step_sq = step_k.pow(2).sum(dim=-1, keepdim=True)
        h_active = h_sq > (0.0 if is_fp64_dtype(hf.dtype) else 1e-24)
        safe_step_norm = torch.where(h_active, step_sq, torch.ones_like(step_sq)).sqrt()
        h_branches = torch.where(h_active, step_k * (h_norm / safe_step_norm), step_k)

        logits_list = [
            self._project_logits(h_branches[k], mean_p_sink, target_dtype=target_dtype)
            for k in range(k_phases)
        ]
        logits_k = torch.stack(logits_list, dim=0)
        acc_dt = scalar_accum_dtype(logits_k.dtype)
        log_probs_k = F.log_softmax(logits_k.to(acc_dt), dim=-1)
        marginal_log_probs = torch.logsumexp(log_probs_k, dim=0) - math.log(float(k_phases))
        return marginal_log_probs.to(logits_k.dtype)

    def forward(
        self,
        inputs: torch.Tensor | Section,
        is_causal: bool = True,
        edge_index: Optional[torch.Tensor] = None,
        pair_feat: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        loop_steps: Optional[int] = None,
        progress: Optional[float] = None,
        halt_tol: Optional[float] = None,
        self_cond: Optional[torch.Tensor] = None,
        return_diagnostics: bool = False,
        return_trajectory: bool = False,
    ) -> torch.Tensor | Dict[str, object]:
        in_val_dt = inputs.values.dtype if isinstance(inputs, Section) else None
        sec, mean_ps, executed_loops, trajectory, loop_trajectory, active_experts_accum = self._run_backbone(
            inputs,
            is_causal=is_causal,
            edge_index=edge_index,
            pair_feat=pair_feat,
            compute_lambda=compute_lambda,
            loop_steps=loop_steps,
            progress=progress,
            halt_tol=halt_tol,
            self_cond=self_cond,
            return_diagnostics=return_diagnostics,
            return_trajectory=return_trajectory,
        )

        logits = self._readout_logits(sec.values, mean_ps, target_dtype=in_val_dt)
        if not return_diagnostics and not return_trajectory:
            return logits

        if len(active_experts_accum) > 0:
            as_tensors = [
                torch.as_tensor(v, dtype=torch.float32, device=sec.values.device)
                for v in active_experts_accum
            ]
            mean_act_exp: float | torch.Tensor = float(torch.stack(as_tensors).mean().detach().cpu())
        else:
            mean_act_exp = 1.0

        result: Dict[str, object] = {
            "logits": logits,
            "section": sec,
            "executed_loops": executed_loops,
            "epistemic_confidence": self.out_norm.confidence(sec.values),
            "mean_p_sink": (
                mean_ps
                if mean_ps is not None
                else torch.zeros(sec.values.shape[0], sec.values.shape[1], device=sec.values.device)
            ),
            "mean_active_experts": mean_act_exp,
        }
        if return_trajectory:
            result["trajectory"] = trajectory
            result["loop_trajectory"] = loop_trajectory
        if self.value_head is not None:
            result["value_potential"] = self.value_head.potential(sec.values)
        if self.se3_head is not None and sec.se3_pos is not None and sec.se3_quat is not None:
            result["se3_refined"] = self.se3_head(sec.values, sec.se3_pos, sec.se3_quat)
        return result

    def compute_tiled_loss(
        self,
        inputs: torch.Tensor | Section,
        targets: torch.Tensor,
        is_causal: bool = True,
        compute_lambda: float = 0.0,
        loop_steps: Optional[int] = None,
        ignore_index: int = -100,
        chunk_tokens: int = 1024,
    ) -> torch.Tensor:
        """Computes memory-tiled grand-canonical cross-entropy with zero `(B, T, V)` allocation (`Ch09`, `Ch18`)."""
        if self.lm_head is None:
            raise ValueError("compute_tiled_loss requires Conserver configured with vocab_size > 0.")
        sec, mean_ps, _, _, _, _ = self._run_backbone(
            inputs,
            is_causal=is_causal,
            compute_lambda=compute_lambda,
            loop_steps=loop_steps,
            return_diagnostics=False,
            return_trajectory=False,
        )
        if self.cfg.polyphase_k >= 2 and self.phase_ports is not None:
            logits = self._readout_logits(sec.values, mean_ps)
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
        normed, head_dt = self._norm_for_lm_head(sec.values)
        ps_for_ce = self._resolve_abstain_psink(sec.values, mean_ps)
        return fused_grand_canonical_tiled_ce(
            normed,
            self.lm_head.weight.to(head_dt),
            targets,
            logit_scale=self.logit_scale,
            abstain_bias=self.abstain_bias,
            p_sink=ps_for_ce,
            ignore_index=ignore_index,
            chunk_tokens=chunk_tokens,
        )

    @torch.no_grad()
    def draft_self_speculative(
        self,
        input_ids: torch.Tensor,
        draft_loops: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """Diagnostic parallel comparison of `draft_loops` vs full `loop_steps` (`Ch06A`)."""
        draft_logits = self.forward(input_ids, loop_steps=draft_loops)
        full_logits = self.forward(input_ids, loop_steps=self.cfg.loop_steps)
        assert isinstance(draft_logits, torch.Tensor) and isinstance(full_logits, torch.Tensor)
        draft_tokens = draft_logits.argmax(dim=-1)
        full_tokens = full_logits.argmax(dim=-1)
        acceptance = float((draft_tokens == full_tokens).to(torch.float32).mean().cpu())
        return draft_tokens, full_tokens, acceptance

    @torch.no_grad()
    def generate_self_speculative(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 16,
        draft_k: int = 4,
        draft_loops: int = 1,
    ) -> Tuple[torch.Tensor, Dict[str, float | int]]:
        """Autoregressive `K`-token drafting at `draft_loops` verified in 1 parallel `loop_steps` pass (`Ch06A`)."""
        if prompt_ids.ndim != 2 or prompt_ids.shape[1] < 1:
            raise ValueError(
                f"generate_self_speculative requires 2D prompt_ids with prompt_len >= 1, got {tuple(prompt_ids.shape)}."
            )
        bsz, prompt_len = prompt_ids.shape
        target_total = prompt_len + max(0, int(max_new_tokens))
        seq = prompt_ids.clone()
        k_spec = max(1, int(draft_k))
        d_loops = max(1, min(self.cfg.loop_steps, int(draft_loops)))

        draft_calls = 0
        target_calls = 0
        proposed = 0
        accepted = 0

        def _vocab_slice(t: torch.Tensor) -> torch.Tensor:
            return t[..., : self.cfg.vocab_size] if self.cfg.vocab_size > 0 else t

        while seq.shape[1] < target_total:
            cur_len = seq.shape[1]
            m_draft = min(k_spec, target_total - cur_len)
            cand = seq
            for _ in range(m_draft):
                d_logits = self.forward(cand, loop_steps=d_loops)
                assert isinstance(d_logits, torch.Tensor)
                draft_calls += 1
                next_d = _vocab_slice(d_logits[:, -1:, :]).argmax(dim=-1)
                cand = torch.cat((cand, next_d), dim=1)

            # Single parallel target verification pass over prompt + m_draft drafted tokens
            t_logits = self.forward(cand, loop_steps=self.cfg.loop_steps)
            assert isinstance(t_logits, torch.Tensor)
            target_calls += 1

            # Target greedy predictions for slots cur_len .. cur_len + m_draft (m_draft + 1 tokens)
            target_preds = _vocab_slice(t_logits[:, cur_len - 1 : cur_len + m_draft, :]).argmax(dim=-1)
            drafted_slice = cand[:, cur_len : cur_len + m_draft]
            matches = drafted_slice == target_preds[:, :m_draft]

            # Prefix of consecutive matches across all batch rows
            n_accept = int(matches.to(torch.int64).cumprod(dim=1).sum(dim=1).min().cpu())
            proposed += m_draft
            accepted += n_accept

            if n_accept == m_draft:
                # All m_draft tokens matched: accept all m_draft plus bonus token if under budget
                seq = (
                    torch.cat((cand, target_preds[:, m_draft : m_draft + 1]), dim=1)
                    if cur_len + m_draft < target_total
                    else cand[:, :target_total]
                )
            else:
                # Accept matching prefix [0 .. n_accept - 1] plus exact target correction at n_accept
                seq = torch.cat((seq, drafted_slice[:, :n_accept], target_preds[:, n_accept : n_accept + 1]), dim=1)

        stats: Dict[str, float | int] = {
            "draft_calls": draft_calls,
            "target_calls": target_calls,
            "acceptance_rate": float(accepted) / float(max(1, proposed)),
        }
        return seq[:, :target_total], stats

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
        min_surprise_floor: float = 0.0,
        surprise_z_threshold: float = 0.0,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.float32,
    ) -> List[SurpriseStreamCache]:
        """Initializes per-layer (and per-loop) `SurpriseStreamCache` instances for `O(1)` streaming."""
        dev = next(self.parameters()).device if device is None else torch.device(device)
        cache_kw: Dict[str, Any] = dict(
            batch_size=batch_size,
            window_size=window_size,
            max_landmarks=max_landmarks,
            train_ctx_len=train_ctx_len,
            dilate_pre=dilate_pre,
            dilate_post=dilate_post,
            compress_kv=compress_kv,
            quantize_int4=quantize_int4,
            min_surprise_floor=min_surprise_floor,
            surprise_z_threshold=surprise_z_threshold,
            device=dev,
            dtype=dtype,
        )
        caches: List[SurpriseStreamCache] = []
        for blk in self.blocks:
            base_c = blk.attn.init_stream_cache(**cache_kw)
            if self.cfg.loop_steps > 1 and not self.cfg.freeze_loop_kv:
                base_c.pass_caches = [
                    blk.attn.init_stream_cache(**cache_kw) for _ in range(self.cfg.loop_steps - 1)
                ]
            caches.append(base_c)
        return caches

    @torch.no_grad()
    def stream_step(
        self,
        step_input: torch.Tensor | Section,
        caches: List[SurpriseStreamCache],
        coord_step: Optional[torch.Tensor] = None,
        log_vol_step: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        loop_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[SurpriseStreamCache]]:
        """Streams a single token or multimodal frame through all `loop_steps` and `n_layers` in `O(1)` memory."""
        if isinstance(step_input, Section):
            h = step_input.values
            c_step = step_input.coords if coord_step is None else coord_step
            lv_step = step_input.log_vol if log_vol_step is None else log_vol_step
            cs_step = step_input.chiral_sign
        elif step_input.dtype in (torch.int32, torch.int64):
            if self.token_ingress is None:
                raise ValueError("Conserver configured with vocab_size=0 expects Section or float inputs.")
            ids = step_input.unsqueeze(1) if step_input.ndim == 1 else step_input
            pos_val = int(caches[0].stream_pos) if len(caches) > 0 else 0
            c_step = (
                torch.full((ids.shape[0], 1), pos_val, dtype=torch.int64, device=ids.device)
                if coord_step is None
                else coord_step
            )
            h = self.token_ingress(ids, coords=c_step).values
            lv_step, cs_step = log_vol_step, None
        else:
            h = step_input.unsqueeze(1) if step_input.ndim == 2 else step_input
            c_step = (
                torch.full((h.shape[0], 1), int(caches[0].stream_pos), dtype=torch.int64, device=h.device)
                if (coord_step is None and len(caches) > 0)
                else coord_step
            )
            lv_step, cs_step = log_vol_step, None

        h = self._apply_chiral_port(promote_at_least_fp32(h), cs_step)

        total_loops = self.active_loop_steps(override_loops=loop_steps)
        branch_scale = float(self.cfg.loop_steps) / float(max(1, total_loops))
        h0_sph = (
            self.loop_norm(h).to(h.dtype)
            if (total_loops > 1 and self.loop_norm is not None)
            else h
        )
        h = h0_sph

        all_mus = self.sublayer_pi_mus(total_loops=total_loops)
        need_stream_psink = (self.abstain_bias is not None) or (
            total_loops > 1 and compute_lambda > 0.0
        )
        p_sink_accum: List[torch.Tensor] = []

        for lp in range(total_loops):
            h_prev_loop = h
            freeze_kv_pass = bool(self.cfg.freeze_loop_kv and lp > 0)
            for b_idx, blk in enumerate(self.blocks):
                base_c = caches[b_idx]
                if lp == 0 or freeze_kv_pass:
                    active_c = base_c
                else:
                    if base_c.pass_caches is None:
                        base_c.pass_caches = []
                    while len(base_c.pass_caches) < total_loops - 1:
                        base_c.pass_caches.append(
                            blk.attn.init_stream_cache(
                                batch_size=h.shape[0],
                                window_size=base_c.window_size,
                                max_landmarks=base_c.max_landmarks,
                                train_ctx_len=base_c.train_ctx_len,
                                dilate_pre=base_c.dilate_pre,
                                dilate_post=base_c.dilate_post,
                                compress_kv=base_c.compress_kv,
                                quantize_int4=base_c.quantize_int4,
                                min_surprise_floor=getattr(base_c, "min_surprise_floor", 0.0),
                                surprise_z_threshold=getattr(base_c, "surprise_z_threshold", 0.0),
                                device=h.device,
                                dtype=base_c.kv_dtype,
                            )
                        )
                    active_c = base_c.pass_caches[lp - 1]

                sub_mus = self._sublayer_mus_at(all_mus, lp, b_idx)
                step_out = blk.stream_step(
                    h,
                    active_c,
                    coord_step=c_step,
                    log_vol_step=lv_step,
                    compute_lambda=compute_lambda,
                    branch_scale=branch_scale,
                    sublayer_mus=sub_mus,
                    freeze_loop_kv=freeze_kv_pass,
                    loop_idx=lp,
                    return_aux=need_stream_psink,
                )
                if need_stream_psink:
                    h, updated_c, b_aux = step_out
                    p_sink_accum.append(b_aux["p_sink"])
                else:
                    h, updated_c = step_out
                if lp == 0 or freeze_kv_pass:
                    caches[b_idx] = updated_c
                elif caches[b_idx].pass_caches is not None:
                    caches[b_idx].pass_caches[lp - 1] = updated_c

            if total_loops > 1 and self.loop_norm is not None:
                h = self._retract_loop_carrier(
                    h,
                    h_prev_loop,
                    h0_sph,
                    lp,
                    compute_lambda,
                    p_sink_accum,
                    branch_scale=branch_scale,
                )

        mean_ps = (
            torch.stack(p_sink_accum, dim=0).mean(dim=(0, 2))
            if len(p_sink_accum) > 0
            else None
        )
        return self._readout_logits(h, mean_ps), caches

    def widen_2x(self, noise_scale: float = 1e-3, seed: int = 42) -> "Conserver":
        """Convenience method invoking `widen_model_2x(self, ...)` (`Ch15`)."""
        from conserver.continual_and_growth import widen_model_2x

        return widen_model_2x(self, noise_scale=noise_scale, seed=seed)  # type: ignore[return-value]

    def dense_to_moe(
        self,
        num_experts: int = 4,
        top_k: int = 2,
        noise_scale: float = 1e-3,
        seed: int = 42,
    ) -> "Conserver":
        """Convenience method invoking `expand_dense_to_moe(self, ...)` (`Ch15`)."""
        from conserver.continual_and_growth import expand_dense_to_moe

        return expand_dense_to_moe(
            self, num_experts=num_experts, top_k=top_k, noise_scale=noise_scale, seed=seed
        )  # type: ignore[return-value]

    def encode_section(
        self,
        inputs: torch.Tensor | Section,
        is_causal: bool = False,
        edge_index: Optional[torch.Tensor] = None,
        pair_feat: Optional[torch.Tensor] = None,
        compute_lambda: float = 0.0,
        loop_steps: Optional[int] = None,
    ) -> Section:
        """Encodes `inputs` through the `Conserver` backbone and returns the latent `Section` (`Ch12`)."""
        sec, _, _, _, _, _ = self._run_backbone(
            inputs,
            is_causal=is_causal,
            edge_index=edge_index,
            pair_feat=pair_feat,
            compute_lambda=compute_lambda,
            loop_steps=loop_steps,
        )
        return sec

    def plan_mpc(
        self,
        start_inputs: torch.Tensor | Section,
        goal_inputs_or_values: torch.Tensor | Section,
        horizon: int = 8,
        macro_stride: int = 0,
        rg_group_size: int = 1,
        steps: int = 8,
        lr: float = 0.25,
        action_bound: float = 1.0,
        encode_inputs: bool = True,
        coarse_world_head: Optional[SpatialWorldHead] = None,
    ) -> Tuple[torch.Tensor, Any]:
        """Plans continuous or discrete actions on `self.world_head` via flat or `H-JEPA` Pontryagin MPC (`Ch12`, `Ch16`)."""
        if self.world_head is None:
            raise ValueError("plan_mpc requires Conserver configured with enable_world_head=True.")
        if encode_inputs or not isinstance(start_inputs, Section):
            start_sec = self.encode_section(start_inputs, is_causal=False)
        else:
            start_sec = start_inputs

        if isinstance(goal_inputs_or_values, Section):
            goal_sec = (
                self.encode_section(goal_inputs_or_values, is_causal=False)
                if encode_inputs
                else goal_inputs_or_values
            )
        elif not torch.is_floating_point(goal_inputs_or_values):
            goal_sec = self.encode_section(goal_inputs_or_values, is_causal=False)
        else:
            goal_sec = start_sec.replace_values(goal_inputs_or_values)

        if macro_stride > 0 or rg_group_size > 1:
            eff_stride = int(macro_stride) if macro_stride > 0 else max(1, int(horizon) // 2)
            return hierarchical_costate_mpc_plan(
                coarse_world_head=coarse_world_head if coarse_world_head is not None else self.world_head,
                fine_world_head=self.world_head,
                start_sec=start_sec,
                goal_sec=goal_sec,
                total_horizon=horizon,
                macro_stride=eff_stride,
                rg_group_size=rg_group_size,
                coarse_steps=steps,
                fine_steps=steps,
                lr=lr,
                action_bound=action_bound,
            )
        return costate_mpc_plan(
            self.world_head,
            start_sec=start_sec,
            goal_values=goal_sec.values,
            horizon=horizon,
            steps=steps,
            lr=lr,
            action_bound=action_bound,
        )

    def _resolve_mask_token_id(self, mask_token_id: Optional[int] = None) -> int:
        if self.cfg.vocab_size < 2:
            raise ValueError("Masked discrete diffusion requires Conserver vocab_size >= 2.")
        mid = (
            int(mask_token_id)
            if mask_token_id is not None
            else (
                int(self.cfg.mask_token_id)
                if self.cfg.mask_token_id is not None
                else (self.cfg.vocab_size - 1)
            )
        )
        if mid < 0 or mid >= self.cfg.vocab_size:
            raise ValueError(f"mask_token_id={mid} out of range [0, {self.cfg.vocab_size - 1}].")
        return mid

    def _masked_diffusion_vocab_logits(
        self,
        inputs: torch.Tensor | Section,
        mask_id: int,
        self_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Section]:
        sec, mean_ps, _, _, _, _ = self._run_backbone(
            inputs, is_causal=False, self_cond=self_cond
        )
        logits = self._readout_logits(sec.values, mean_ps)[..., : self.cfg.vocab_size].clone()
        logits[..., mask_id] = -1e9
        return logits, sec

    def masked_diffusion_loss(
        self,
        input_ids: torch.Tensor,
        mask_token_id: Optional[int] = None,
        valid_mask: Optional[torch.Tensor] = None,
        eps_t: float = 1e-3,
        use_self_cond_carry: bool = True,
        corrupt_mask: Optional[torch.Tensor] = None,
        t_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Continuous-time Rao-Blackwellized `MDLM` NELBO with `Ch07.3` `Carry-Dropout` state carry."""
        if self.lm_head is None:
            raise ValueError("masked_diffusion_loss requires Conserver configured with vocab_size > 0.")
        mask_id = self._resolve_mask_token_id(mask_token_id)
        bsz, seq_len = input_ids.shape
        dev = input_ids.device
        eff_valid = (
            torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
            if valid_mask is None
            else valid_mask.to(device=dev, dtype=torch.bool)
        )

        eps_f = max(1e-5, min(0.5, float(eps_t)))
        if t_override is not None:
            t_seq = t_override.to(device=dev, dtype=torch.float32).reshape(bsz, 1).clamp(eps_f, 1.0)
        else:
            # Antithetic low-discrepancy stratified sampling across the batch
            strata = (torch.arange(bsz, device=dev, dtype=torch.float32) + torch.rand(bsz, device=dev)) / float(
                max(1, bsz)
            )
            t_seq = (eps_f + (1.0 - eps_f) * strata).unsqueeze(-1)

        if corrupt_mask is not None:
            is_masked = corrupt_mask.to(device=dev, dtype=torch.bool) & eff_valid
        else:
            is_masked = (torch.rand((bsz, seq_len), device=dev) < t_seq) & eff_valid
            # Guarantee at least one masked token on any row with valid tokens
            row_has_valid = eff_valid.any(dim=-1)
            row_missing_mask = row_has_valid & (~is_masked.any(dim=-1))
            if bool(row_missing_mask.any()):
                first_valid = eff_valid.to(torch.int64).argmax(dim=-1, keepdim=True)
                force_one = torch.zeros_like(is_masked).scatter_(1, first_valid, True)
                is_masked = torch.where(row_missing_mask.unsqueeze(-1), force_one & eff_valid, is_masked)

        x_t = torch.where(is_masked, torch.full_like(input_ids, mask_id), input_ids)

        carry_vec: Optional[torch.Tensor] = None
        if use_self_cond_carry:
            with torch.no_grad():
                sec_prev, _, _, _, _, _ = self._run_backbone(x_t, is_causal=False, self_cond=None)
                carry_vec = sec_prev.values.detach()

        logits, _ = self._masked_diffusion_vocab_logits(x_t, mask_id=mask_id, self_cond=carry_vec)
        acc_dt = scalar_accum_dtype(logits.dtype)
        clean_targets = torch.where(is_masked, input_ids.clamp(0, self.cfg.vocab_size - 1), torch.zeros_like(input_ids))
        ce_tok = F.cross_entropy(
            logits.to(acc_dt).reshape(-1, self.cfg.vocab_size),
            clean_targets.reshape(-1),
            reduction="none",
        ).reshape(bsz, seq_len)
        mask_f = is_masked.to(acc_dt)
        valid_counts = eff_valid.to(acc_dt).sum(dim=-1).clamp_min(1.0)
        nelbo_weight = (1.0 / t_seq.to(acc_dt)).squeeze(-1)
        row_nelbo = nelbo_weight * ((ce_tok * mask_f).sum(dim=-1) / valid_counts)
        active_rows = eff_valid.any(dim=-1).to(acc_dt)
        return (row_nelbo * active_rows).sum() / active_rows.sum().clamp_min(1.0)

    @torch.no_grad()
    def generate_masked_diffusion(
        self,
        shape_or_prompt: Tuple[int, int] | torch.Tensor,
        steps: int = 16,
        mask_token_id: Optional[int] = None,
        temperature: float = 0.0,
        carry_state: bool = True,
        carry_damping: float = 0.2,
        block_length: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Parallel confidence-ordered discrete unmasking carrying `PI-Split` latent state (`Ch07.3`, `LLaDA`)."""
        if self.lm_head is None:
            raise ValueError("generate_masked_diffusion requires Conserver configured with vocab_size > 0.")
        mask_id = self._resolve_mask_token_id(mask_token_id)
        dev = self.chiral_vec.device
        if isinstance(shape_or_prompt, tuple):
            bsz, seq_len = int(shape_or_prompt[0]), int(shape_or_prompt[1])
            tokens = torch.full((bsz, seq_len), mask_id, dtype=torch.int64, device=dev)
        else:
            tokens = shape_or_prompt.to(device=dev, dtype=torch.int64).clone()
            bsz, seq_len = tokens.shape

        total_steps = max(1, int(steps))
        blk_len = seq_len if (block_length is None or int(block_length) <= 0) else min(seq_len, int(block_length))
        n_blocks = (seq_len + blk_len - 1) // blk_len
        steps_per_blk = max(1, (total_steps + n_blocks - 1) // n_blocks)

        was_training = self.training
        self.eval()
        h_carry: Optional[torch.Tensor] = None
        executed = 0
        conf_sum = 0.0
        conf_cnt = 0

        for b_idx in range(n_blocks):
            s0 = b_idx * blk_len
            s1 = min(seq_len, (b_idx + 1) * blk_len)
            init_blk_mask = tokens[:, s0:s1] == mask_id
            if not bool(init_blk_mask.any()):
                continue
            init_counts = init_blk_mask.sum(dim=-1)  # (B,)

            for st in range(steps_per_blk):
                cur_blk_mask = tokens[:, s0:s1] == mask_id
                if not bool(cur_blk_mask.any()):
                    break
                logits, sec_out = self._masked_diffusion_vocab_logits(
                    tokens, mask_id=mask_id, self_cond=h_carry if carry_state else None
                )
                executed += 1
                if carry_state:
                    h_carry = (
                        sec_out.values.detach()
                        if h_carry is None
                        else apply_tangent_pisplit(h_carry, sec_out.values.detach(), mu=float(carry_damping))
                    )

                blk_logits = logits[:, s0:s1, :]
                probs = scalar_softmax_fp32(blk_logits, dim=-1)
                if temperature > 0.0:
                    u_rand = torch.rand_like(probs).clamp(1e-8, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u_rand))
                    sampled_ids = (blk_logits.to(torch.float32) / float(temperature) + gumbel).argmax(dim=-1)
                    conf = probs.gather(-1, sampled_ids.unsqueeze(-1)).squeeze(-1)
                else:
                    conf, sampled_ids = probs.max(dim=-1)

                # Cosine unmasking schedule within active block; commit all remaining masks on last step
                frac_done = float(st + 1) / float(steps_per_blk)
                rem_ratio = 0.0 if (st + 1 == steps_per_blk) else math.cos(0.5 * math.pi * frac_done)
                target_rem = torch.floor(init_counts.to(torch.float32) * rem_ratio).to(torch.int64)
                cur_rem = cur_blk_mask.sum(dim=-1)
                n_commit = (cur_rem - target_rem).clamp_min(1)
                n_commit = torch.minimum(n_commit, cur_rem)

                masked_conf = torch.where(cur_blk_mask, conf, torch.full_like(conf, -1.0))
                rank_order = masked_conf.argsort(dim=-1, descending=True)
                ranks = torch.zeros_like(rank_order).scatter_(
                    1,
                    rank_order,
                    torch.arange(s1 - s0, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, -1),
                )
                commit_mask = cur_blk_mask & (ranks < n_commit.unsqueeze(-1))
                tokens[:, s0:s1] = torch.where(commit_mask, sampled_ids, tokens[:, s0:s1])
                if bool(commit_mask.any()):
                    conf_sum += float(conf[commit_mask].sum().cpu())
                    conf_cnt += int(commit_mask.sum().cpu())

        if was_training:
            self.train()
        return tokens, {
            "steps_executed": float(executed),
            "mean_confidence": conf_sum / float(max(1, conf_cnt)),
        }

    def adapt_ports_ttt(
        self,
        loss_fn: Callable[["Conserver"], torch.Tensor],
        steps: int = 5,
        lr: float = 0.02,
        inplace: bool = False,
        trainable_port_names: Optional[Sequence[str]] = None,
        freeze_gains: bool = True,
        relative_step: bool = False,
        l2_sp: float = 0.0,
    ) -> Tuple["Conserver", List[float]]:
        """Two-phase frozen-backbone Stiefel port test-time training (`Ch16.4`).

        Freezes all interior `ConserverBlock` / `PairTriangleLayer` parameters (and 1D `.gain`
        scalars when `freeze_gains=True` unless explicitly named in `trainable_port_names`) and
        takes `steps` Riemannian gradient steps on ingress, readout, chiral, and world-action ports,
        with optional `||W_0||_F` Frobenius-relative scaling (`relative_step=True`) and `L2-SP`
        anchoring (`l2_sp > 0`) before Stiefel retraction.
        """
        from conserver.distributed_and_robustness import _collect_port_metadata

        work_model = self if inplace else copy.deepcopy(self)
        orig_grad_flags = {name: p.requires_grad for name, p in work_model.named_parameters()}
        frozen_prefixes = ("blocks.", "pair_layer.", "loop_norm.")
        explicit_gain = trainable_port_names is not None and any(
            "gain" in pat for pat in trainable_port_names
        )

        stiefel_single, stiefel_complex, all_complex_pairs, _ = _collect_port_metadata(work_model)
        if isinstance(getattr(work_model, "phase_ports", None), nn.Parameter):
            stiefel_single["phase_ports"] = ("real_2d", 8)

        named_dict = dict(work_model.named_parameters())
        port_params: Dict[str, nn.Parameter] = {}
        for name, p in named_dict.items():
            is_interior = name.startswith(frozen_prefixes)
            is_frozen_gain = bool(freeze_gains and not explicit_gain and name.endswith(".gain"))
            matches_filter = (
                True
                if trainable_port_names is None
                else any(pat in name for pat in trainable_port_names)
            )
            trainable = (not is_interior) and (not is_frozen_gain) and matches_filter
            p.requires_grad_(trainable)
            if trainable:
                port_params[name] = p

        for wr_key, wi_key in all_complex_pairs.items():
            if (wr_key in port_params) != (wi_key in port_params):
                for k in (wr_key, wi_key):
                    if k in named_dict and not k.startswith(frozen_prefixes):
                        named_dict[k].requires_grad_(True)
                        port_params[k] = named_dict[k]
        init_snapshots: Dict[str, Tuple[torch.Tensor, float]] = {
            name: (
                promote_at_least_fp32(p.detach()).clone(),
                float(scalar_norm_sq(promote_at_least_fp32(p.detach())).sqrt().clamp_min(1e-6).item()),
            )
            for name, p in port_params.items()
        }
        step_losses: List[float] = []
        eff_steps = max(1, int(steps))
        eff_lr = float(lr)
        pull = min(0.5, max(0.0, float(l2_sp)))

        try:
            with torch.enable_grad():
                for _ in range(eff_steps):
                    for p in port_params.values():
                        p.grad = None
                    loss = loss_fn(work_model)
                    step_losses.append(float(loss.detach().cpu()))
                    if not loss.requires_grad:
                        continue
                    loss.backward()

                    with torch.no_grad():
                        seen_ptrs: set[int] = set()
                        for wr_name, (wi_name, p_steps) in stiefel_complex.items():
                            if wr_name not in port_params or wi_name not in port_params:
                                continue
                            wr_p, wi_p = port_params[wr_name], port_params[wi_name]
                            ptr_r, ptr_i = int(wr_p.data_ptr()), int(wi_p.data_ptr())
                            if ptr_r in seen_ptrs or ptr_i in seen_ptrs:
                                continue
                            if wr_p.grad is None and wi_p.grad is None:
                                continue
                            seen_ptrs.add(ptr_r)
                            seen_ptrs.add(ptr_i)
                            wr_f = promote_at_least_fp32(wr_p.data)
                            wi_f = promote_at_least_fp32(wi_p.data)
                            gr_f = (
                                promote_at_least_fp32(wr_p.grad.detach())
                                if wr_p.grad is not None
                                else torch.zeros_like(wr_f)
                            )
                            gi_f = (
                                promote_at_least_fp32(wi_p.grad.detach())
                                if wi_p.grad is not None
                                else torch.zeros_like(wi_f)
                            )
                            if wr_f.shape[-2] >= wr_f.shape[-1]:
                                mr = wr_f.transpose(-2, -1) @ gr_f + wi_f.transpose(-2, -1) @ gi_f
                                mi = wr_f.transpose(-2, -1) @ gi_f - wi_f.transpose(-2, -1) @ gr_f
                                hr = 0.5 * (mr + mr.transpose(-2, -1))
                                hi = 0.5 * (mi - mi.transpose(-2, -1))
                                gr_f = gr_f - (wr_f @ hr - wi_f @ hi)
                                gi_f = gi_f - (wr_f @ hi + wi_f @ hr)
                            else:
                                mr = gr_f @ wr_f.transpose(-2, -1) + gi_f @ wi_f.transpose(-2, -1)
                                mi = gi_f @ wr_f.transpose(-2, -1) - gr_f @ wi_f.transpose(-2, -1)
                                hr = 0.5 * (mr + mr.transpose(-2, -1))
                                hi = 0.5 * (mi - mi.transpose(-2, -1))
                                gr_f = gr_f - (hr @ wr_f - hi @ wi_f)
                                gi_f = gi_f - (hr @ wi_f + hi @ wr_f)
                            g_norm = (scalar_norm_sq(gr_f) + scalar_norm_sq(gi_f)).sqrt().clamp_min(1e-8)
                            denom = g_norm if relative_step else torch.maximum(g_norm, torch.ones_like(g_norm))
                            wr0, n_r0 = init_snapshots[wr_name]
                            wi0, n_i0 = init_snapshots[wi_name]
                            c_scale = eff_lr * (math.hypot(n_r0, n_i0) if relative_step else 1.0)
                            wr_next = wr_f - c_scale * (gr_f / denom)
                            wi_next = wi_f - c_scale * (gi_f / denom)
                            if pull > 0.0:
                                wr_next = torch.lerp(wr_next, wr0, pull)
                                wi_next = torch.lerp(wi_next, wi0, pull)
                            wr_r, wi_r = complex_polar_retract_3d(wr_next, wi_next, steps=p_steps)
                            wr_p.copy_(wr_r.to(wr_p.dtype))
                            wi_p.copy_(wi_r.to(wi_p.dtype))

                        for pname, p in port_params.items():
                            ptr = int(p.data_ptr())
                            if ptr in seen_ptrs or p.grad is None:
                                continue
                            seen_ptrs.add(ptr)
                            wf = promote_at_least_fp32(p.data)
                            g_f = promote_at_least_fp32(p.grad.detach())
                            st_info = stiefel_single.get(pname)
                            if st_info is not None and st_info[0] in ("real_2d", "real_3d"):
                                if wf.shape[-2] >= wf.shape[-1]:
                                    sym = 0.5 * (wf.transpose(-2, -1) @ g_f + g_f.transpose(-2, -1) @ wf)
                                    g_f = g_f - wf @ sym
                                else:
                                    sym = 0.5 * (g_f @ wf.transpose(-2, -1) + wf @ g_f.transpose(-2, -1))
                                    g_f = g_f - sym @ wf
                            g_norm = scalar_norm_sq(g_f).sqrt().clamp_min(1e-8)
                            denom = g_norm if relative_step else torch.maximum(g_norm, torch.ones_like(g_norm))
                            w0_f, n0 = init_snapshots[pname]
                            step_scale = eff_lr * (n0 if relative_step else 1.0)
                            w_next = wf - step_scale * (g_f / denom)
                            if pull > 0.0:
                                w_next = torch.lerp(w_next, w0_f, pull)
                            if st_info is not None:
                                kind, p_steps = st_info
                                if kind == "real_2d":
                                    w_next = dyadic_polar_retract_2d(
                                        w_next, steps=p_steps, allow_svd_fallback=True
                                    )
                                elif kind == "real_3d":
                                    w_next = dyadic_polar_retract_3d(
                                        w_next, steps=p_steps, allow_svd_fallback=True
                                    )
                                elif kind == "quaternion":
                                    w_next = quaternion_polar_retract(w_next, steps=p_steps)
                            p.copy_(w_next.to(p.dtype))

                        for mod in work_model.modules():
                            if hasattr(mod, "invalidate_cache"):
                                mod.invalidate_cache()
        finally:
            for name, p in work_model.named_parameters():
                p.grad = None
                p.requires_grad_(orig_grad_flags[name])

        return work_model, step_losses


def freeze_unused_trunk_params_(
    model: nn.Module,
    *,
    use_loops: bool = False,
    use_chiral: bool = False,
    use_out_norm: bool = False,
) -> nn.Module:
    """Freezes unused `loop_key_phase`, `chiral_vec`, and `out_norm` parameters on headless `DDP` trunks (`Ch17`)."""
    for name, p in model.named_parameters():
        if (not use_loops and "loop_key_phase" in name) or (
            not use_chiral and "chiral_vec" in name
        ) or (not use_out_norm and "out_norm" in name):
            p.requires_grad_(False)
    return model
