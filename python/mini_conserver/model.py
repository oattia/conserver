"""Top-level `nanoGPT`-style model definition (`MiniConserver`, `MiniConserverBlock`, `MiniConserverFFN`).

Start here when reading `mini_conserver`: this ~260-line module wires together the
pre-norm attention and FFN sublayers, perpendicular `PI-Split` residual merges,
weight-shared `JFB` reasoning loops, `<IDK>` abstention logit, and loss helper.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_conserver.attention import MiniConserverAttention, MiniStiefelLinear
from mini_conserver.primitives import (
    EpistemicNorm,
    MiniSection,
    RMSNorm,
    _promote_at_least_fp32,
    _reduction_dtype,
    _sublayer_dtype,
    apply_tangent_pisplit,
    bounded_mixed_parity_glu,
)


# Conserver Feed-Forward Network, Conserver Block, and Master Model
# -----------------------------------------------------------------------------


class MiniConserverFFN(nn.Module):
    """Two-branch gated MLP (`w_gate`, `w_up`, `w_down`) using bounded rational gates.

    Mirrors Llama's `SwiGLU` MLP layout (`w_down(gate(w_gate(x), w_up(x)))`), replacing
    the unbounded `SiLU(g) * u` product with `bounded_mixed_parity_glu` and orthogonal
    `MiniStiefelLinear` projections. (Ch. 8)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        tau_g: float = 4.0,
        tau_u: float = 4.0,
        post_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.tau_g = float(tau_g)
        self.tau_u = float(tau_u)
        self.w_gate = MiniStiefelLinear(d_model, d_ff)
        self.w_up = MiniStiefelLinear(d_model, d_ff)
        self.w_down = MiniStiefelLinear(d_ff, d_model)
        self.w_down.gain.data.fill_(post_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_pre = self.w_gate(x)  # (B, T, d_ff)
        up_pre = self.w_up(x)  # (B, T, d_ff)
        gated = bounded_mixed_parity_glu(gate_pre, up_pre, tau_g=self.tau_g, tau_u=self.tau_u)
        return self.w_down(gated)  # (B, T, d_model)


class MiniConserverBlock(nn.Module):
    """Single Conserver block pairing Complex-MLA attention and mixed-parity FFN via `PI-Split`.

    In deep or looped `BF16`/`FP16` networks, small depth-scaled updates can round down
    to zero if added directly onto a low-precision residual tensor. Promoting `sec.values`
    to `FP32` along the residual stream while casting inputs to each sublayer's parameter
    dtype prevents update underflow without losing low-precision matmul speed. (Ch. 5, Ch. 17)
    """

    def __init__(self, cfg: MiniConserverConfig, post_scale: float) -> None:
        super().__init__()
        self.pi_mu = cfg.pi_mu
        self.pi_tau = cfg.pi_tau
        self.attn_norm = RMSNorm(cfg.d_model)
        self.attn = MiniConserverAttention(
            cfg.d_model, cfg.n_heads, cfg.kv_rank, cfg.rot_dim, post_scale=post_scale
        )
        self.ffn_norm = RMSNorm(cfg.d_model)
        self.ffn = MiniConserverFFN(
            cfg.d_model, cfg.d_ff, tau_g=cfg.tau_g, tau_u=cfg.tau_u, post_scale=post_scale
        )

    def _run_attn_sublayer(
        self, h: torch.Tensor, sec: MiniSection, is_causal: bool, return_p_sink: bool
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_dt = _sublayer_dtype(h.dtype, self.attn_norm.weight.dtype)
        h_normed = self.attn_norm(h.to(attn_dt))  # (B, T, D)
        if return_p_sink:
            u_attn, p_sink = self.attn(
                h_normed, sec.coords, sec.log_vol, sec.valid_mask, is_causal=is_causal, return_p_sink=True
            )
            return u_attn, p_sink
        u_attn = self.attn(h_normed, sec.coords, sec.log_vol, sec.valid_mask, is_causal=is_causal)
        return u_attn, None

    def forward(
        self,
        sec: MiniSection,
        is_causal: bool = True,
        return_p_sink: bool = False,
    ) -> MiniSection | Tuple[MiniSection, torch.Tensor]:
        # Keep residual carrier in at least FP32 so small depth-scaled updates do not underflow.
        h = _promote_at_least_fp32(sec.values)
        u_attn, p_sink = self._run_attn_sublayer(h, sec, is_causal, return_p_sink)
        h = apply_tangent_pisplit(h, u_attn.to(h.dtype), mu=self.pi_mu, tau=self.pi_tau)

        ffn_dt = _sublayer_dtype(h.dtype, self.ffn_norm.weight.dtype)
        u_ffn = self.ffn(self.ffn_norm(h.to(ffn_dt)))  # (B, T, D)
        h = apply_tangent_pisplit(h, u_ffn.to(h.dtype), mu=self.pi_mu, tau=self.pi_tau)

        out_sec = MiniSection(
            values=h, coords=sec.coords, log_vol=sec.log_vol, valid_mask=sec.valid_mask
        )
        if return_p_sink and p_sink is not None:
            return out_sec, p_sink
        return out_sec


@dataclasses.dataclass
class MiniConserverConfig:
    """Hyperparameters for `MiniConserver` with sensible small-model defaults."""

    vocab_size: int = 256
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 256
    kv_rank: int = 64
    rot_dim: int = 16
    loop_steps: int = 1
    jfb_steps: int = 1
    spherical_anchor_alpha: float = 0.15
    pi_mu: float = 0.5
    pi_tau: float = 2.0
    tau_g: float = 4.0
    tau_u: float = 4.0
    epistemic_s0: float = 0.25
    use_abstain_logit: bool = False


class MiniConserver(nn.Module):
    """Language model combining looped Conserver blocks, `EpistemicNorm`, and `<IDK>` readout.

    Three architectural mechanics worth highlighting for `nanoGPT` readers:
    1. Depth-and-loop residual scaling:
       Each block's output projections (`o_proj`, `w_down`) start with gain
       `1 / (loop_steps * sqrt(2 * n_layers))` so total residual variance stays O(1)
       regardless of how many layers or recurrent loop passes run.
    2. Looped depth with Jacobian-Free Backprop (`loop_steps`, `jfb_steps`):
       When `loop_steps > 1`, the model re-applies its `n_layers` stack multiple times
       to refine representations without extra weights. Early passes (`loop_idx < loop_steps - jfb_steps`)
       run inside `torch.no_grad()` to save activation memory, and only the final
       `jfb_steps` passes record gradients. Between passes, `spherical_anchor_alpha`
       mixes a fraction of the normalized initial token embedding back in so recurrent
       iterations never forget the input token.
    3. Optional shift-covariant `<IDK>` abstention (`use_abstain_logit=True`):
       Appends a `(V + 1)`-th logit `logsumexp(vocab_logits) + logit(mean_p_sink) + abstain_bias`.
       Adding any constant `+c` to `vocab_logits` shifts `idk_logit` by `+c` as well,
       leaving softmax abstention probability invariant while coupling `<IDK>` directly
       to how much attention mass heads route into the zero-value sink. To train `<IDK>`
       without `<IDK>` labels in the text corpus, grand-canonical cross-entropy adds a
       fixed payoff threshold `mu_idk` for abstaining: when the true token looks harder
       to predict than `mu_idk` nats, routing probability to `<IDK>` lowers the loss
       instead of forcing an overconfident wrong guess. (Ch. 9, Ch. 11, Ch. 17)
    """

    def __init__(self, cfg: MiniConserverConfig) -> None:
        super().__init__()
        self.cfg = cfg
        post_scale = 1.0 / (float(cfg.loop_steps) * math.sqrt(2.0 * float(cfg.n_layers)))
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=1.0 / math.sqrt(float(cfg.d_model)))
        self.loop_norm = RMSNorm(cfg.d_model)
        self.blocks = nn.ModuleList(
            [MiniConserverBlock(cfg, post_scale) for _ in range(cfg.n_layers)]
        )
        self.out_norm = EpistemicNorm(cfg.d_model, s0=cfg.epistemic_s0)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # Weight-tied input/output embeddings
        self.abstain_bias = (
            nn.Parameter(torch.full((1,), math.log(float(max(2, cfg.vocab_size))) * 0.5))
            if cfg.use_abstain_logit
            else None
        )

    def _make_uniform_section(self, values: torch.Tensor) -> MiniSection:
        """Wrap `(B, T, D)` embeddings with sequential coordinates and unit token weights."""
        bsz, seq_len, _ = values.shape
        device = values.device
        coords = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
        log_vol = torch.zeros(bsz, seq_len, device=device, dtype=torch.float32)
        valid_mask = torch.ones(bsz, seq_len, device=device, dtype=torch.bool)
        return MiniSection(values=values, coords=coords, log_vol=log_vol, valid_mask=valid_mask)

    def _run_single_loop_pass(
        self,
        sec: MiniSection,
        anchor_ref: torch.Tensor,
        total_loops: int,
        is_causal: bool,
        collect_p_sink: bool,
    ) -> Tuple[MiniSection, list[torch.Tensor]]:
        """Run one pass through all blocks and re-anchor onto `anchor_ref` if looping."""
        pass_sinks: list[torch.Tensor] = []
        for block in self.blocks:
            if collect_p_sink:
                sec, ps = block(sec, is_causal=is_causal, return_p_sink=True)
                pass_sinks.append(ps)
            else:
                sec = block(sec, is_causal=is_causal, return_p_sink=False)
        if total_loops > 1:
            alpha = self.cfg.spherical_anchor_alpha
            blended = (1.0 - alpha) * sec.values + alpha * anchor_ref
            sec = dataclasses.replace(sec, values=self.loop_norm(blended))
        return sec, pass_sinks

    def _append_abstain_logit(
        self, vocab_logits: torch.Tensor, p_sinks: list[torch.Tensor]
    ) -> torch.Tensor:
        """Append the shift-covariant `(V + 1)` `<IDK>` logit derived from sink mass."""
        assert self.abstain_bias is not None
        red_dt = _reduction_dtype(vocab_logits.dtype)
        logits_acc = vocab_logits.to(red_dt)  # (B, T, V)
        lse = torch.logsumexp(logits_acc, dim=-1, keepdim=True)  # (B, T, 1)
        mean_ps = torch.stack(p_sinks, dim=0).mean(dim=(0, 2)).to(red_dt).unsqueeze(-1)  # (B, T, 1)
        ps_clamped = mean_ps.clamp(1e-7, 1.0 - 1e-7)
        log_odds = torch.log(ps_clamped / (1.0 - ps_clamped).clamp_min(1e-7))
        idk_logit = (lse + log_odds + self.abstain_bias.to(red_dt)).to(vocab_logits.dtype)
        return torch.cat((vocab_logits, idk_logit), dim=-1)  # (B, T, V + 1)

    def forward(self, input_ids: torch.Tensor, is_causal: bool = True) -> torch.Tensor:
        # 1. Embed token IDs and promote low-precision embeddings onto the FP32 highway.
        h0 = _promote_at_least_fp32(self.embed(input_ids) * math.sqrt(float(self.cfg.d_model)))  # (B, T, D)

        # 2. Prepare normalized pass-0 anchors for warmup (`no_grad`) and tracked JFB passes.
        total_loops = max(1, int(self.cfg.loop_steps))
        grad_start = max(0, total_loops - max(1, int(self.cfg.jfb_steps)))
        with torch.no_grad() if grad_start > 0 else contextlib.nullcontext():
            h0_sph_warmup = self.loop_norm(h0.detach()) if total_loops > 1 else h0.detach()
        h0_sph = self.loop_norm(h0) if total_loops > 1 else h0

        sec = self._make_uniform_section(h0_sph_warmup if grad_start > 0 else h0_sph)

        # 3. Execute recurrent loop passes (warmup without autograd, final `jfb_steps` with autograd).
        p_sinks_final: list[torch.Tensor] = []
        for loop_idx in range(total_loops):
            is_warmup = loop_idx < grad_start
            if loop_idx == grad_start and grad_start > 0:
                sec = dataclasses.replace(sec, values=sec.values.detach())
            anchor_ref = h0_sph_warmup if is_warmup else h0_sph
            collect_sinks = (self.abstain_bias is not None) and (loop_idx == total_loops - 1)
            grad_ctx = torch.no_grad() if is_warmup else contextlib.nullcontext()
            with grad_ctx:
                sec, pass_sinks = self._run_single_loop_pass(
                    sec, anchor_ref, total_loops, is_causal, collect_sinks
                )
                if collect_sinks:
                    p_sinks_final = pass_sinks

        # 4. Apply `EpistemicNorm` and project to vocabulary logits (plus optional `<IDK>` token).
        head_dt = _sublayer_dtype(sec.values.dtype, self.lm_head.weight.dtype)
        normed = self.out_norm(sec.values).to(head_dt)  # (B, T, D)
        vocab_logits = F.linear(normed, self.lm_head.weight.to(head_dt))  # (B, T, V)
        if self.abstain_bias is not None:
            return self._append_abstain_logit(vocab_logits, p_sinks_final)
        return vocab_logits
