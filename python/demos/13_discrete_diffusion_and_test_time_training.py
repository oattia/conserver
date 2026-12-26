#!/usr/bin/env python3
"""13_discrete_diffusion_and_test_time_training.py — Paradigm-Matched Discrete Diffusion & Port TTT.

Compares three bidirectional (`is_causal=False`) discrete masked diffusion / LM models at ~66M scale:
  1. `distilbert/distilbert-base-uncased` (`66.99M`): pretrained 6L bidirectional masked LM running 3-step
     stateless `MaskGIT`, probed for nonzero `P([MASK])` mass and unisolated `AdamW` `TTT` trunk forgetting.
  2. `Bidirectional-D3PM` (`66.51M`): matched 6L bidirectional `RoPE` `MHA` + `SwiGLU` trained with unweighted
     sequence-wide absorbing `D3PM` CE (`carry_state=False`); copying unmasked context starves low-`t` cleanup.
  3. `Conserver-MDLM+TTT` (`65.77M`): continuous-time `1/t` Rao-Blackwellized `masked_diffusion_loss` (`Ch07.3`),
     exact `P(<MASK>) = 0`, `12x` smaller `Complex-MLA` state, and `adapt_ports_ttt` (`0.000000` trunk drift).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverLinear, ConserverOptimizer
from demos.baselines import BidirectionalD3PMBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, hf_or_skip, load_hf_backbone,
    parse_demo_args, pregenerate_batches, profile_pretrained_inference, rel_frob_drift, run_training_and_benchmark,
)
from demos.real_data import load_real_wikitext_tokens


@torch.no_grad()
def _maskgit_parallel_infill(
    logits_fn: Callable[[torch.Tensor], torch.Tensor], masked_seq: torch.Tensor, mask_id: int, steps: int = 3
) -> torch.Tensor:
    """Stateless `MaskGIT` cosine-schedule parallel unmasking (`carry_state=False`)."""
    tokens = masked_seq.clone()
    bsz, seq_len = tokens.shape
    init_counts = (tokens == mask_id).sum(dim=-1)
    for st in range(max(1, steps)):
        cur_mask = tokens == mask_id
        if not bool(cur_mask.any()):
            break
        probs = F.softmax(logits_fn(tokens).float(), dim=-1)
        probs[..., mask_id] = -1.0
        conf, pred = probs.max(dim=-1)
        rem_ratio = 0.0 if (st + 1 == steps) else math.cos(0.5 * math.pi * float(st + 1) / float(steps))
        target_rem = torch.floor(init_counts.float() * rem_ratio).long()
        cur_rem = cur_mask.sum(dim=-1)
        n_commit = torch.minimum((cur_rem - target_rem).clamp_min(1), cur_rem)
        rank_order = torch.where(cur_mask, conf, torch.full_like(conf, -1.0)).argsort(dim=-1, descending=True)
        ranks = torch.zeros_like(rank_order).scatter_(1, rank_order, torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(bsz, -1))
        tokens = torch.where(cur_mask & (ranks < n_commit.unsqueeze(-1)), pred, tokens)
    return tokens


def _build_coupled_wikitext_dataset(
    vocab_clean: int, seq_len: int, s0: int, s1: int, n_samples: int, device: torch.device, skip_hub: bool
) -> tuple[torch.Tensor, str]:
    """Builds `WikiText-2` passages `[prefix, clause_A(6), clause_B(6), suffix]` with 8x2 coupled modes."""
    raw_spans, source_desc = load_real_wikitext_tokens(
        vocab_size=vocab_clean, seq_len=seq_len, n_sequences=128, dev=device, skip_hub=skip_hub, reserve_low=32
    )
    mode_spans, suffix_spans = raw_spans[:16, s0:s1].clone().view(8, 2, 12), raw_spans[:8, s1:].clone()
    prefix_bank = raw_spans[16:48, :s0].clone().view(2, 16, s0)
    prefix_bank[0, :, -1], prefix_bank[1, :, -1] = 8, 9
    for ctx_k in range(8):
        suffix_spans[ctx_k, 0] = ctx_k
        mode_spans[ctx_k, 0, 0], mode_spans[ctx_k, 1, 0] = 16 + 2 * ctx_k, 17 + 2 * ctx_k

    gen = torch.Generator(device=device).manual_seed(1301)
    ctx_ids, mode_ids = torch.arange(n_samples, device=device) % 8, (torch.arange(n_samples, device=device) // 8) % 2
    pref_var = torch.randint(0, 16, (n_samples,), generator=gen, device=device)
    return torch.cat((prefix_bank[mode_ids, pref_var], mode_spans[ctx_ids, mode_ids], suffix_spans[ctx_ids]), dim=1), source_desc


def _probe_pretrained_distilbert(
    hf_model: nn.Module, hf_tok: object, eval_seqs: torch.Tensor, s0: int, s1: int
) -> tuple[ModelResourceProfile, float, float, float]:
    """Profiles `DistilBERT` 3-step `MaskGIT` unmasking, `P([MASK])` mass, and unisolated `TTT` forgetting."""
    hf_model.eval()
    vocab_hf = int(hf_model.config.vocab_size)  # type: ignore[union-attr]
    hf_mask_id = int(getattr(hf_tok, "mask_token_id", None) or 103)
    hf_clean = (2000 + eval_seqs[:32]).clamp(0, vocab_hf - 1)
    hf_masked = hf_clean.clone()
    hf_masked[:, s0:s1] = hf_mask_id

    hf_prof = profile_pretrained_inference(
        "distilbert/distilbert-base-uncased (HF)", hf_model,
        lambda: _maskgit_parallel_infill(lambda ids: hf_model(ids).logits, hf_masked, hf_mask_id, steps=3),
        32 * 12, 64, 512, item_unit="tok", use_cuda_graph=False,
    )
    with torch.no_grad():
        pre_logits = hf_model(hf_masked[:16]).logits[:, s0:s1].float()
        hf_mask_prob = float(F.softmax(pre_logits, dim=-1)[..., hf_mask_id].amax().cpu())
        hf_src_pre = float(F.cross_entropy(pre_logits.reshape(-1, vocab_hf), hf_clean[:16, s0:s1].reshape(-1)).cpu())

    ttt_copy = copy.deepcopy(hf_model).train()
    hf_model.cpu()
    lin1_ref = ttt_copy.distilbert.transformer.layer[0].ffn.lin1.weight.detach().float().clone()  # type: ignore[union-attr]
    opt_hf = torch.optim.AdamW(ttt_copy.parameters(), lr=2e-4)
    shifted_tgt = ((hf_clean[:8, s0:s1] + 500) % 5000).clamp(2500, vocab_hf - 1)
    for _ in range(4):
        opt_hf.zero_grad(set_to_none=True)
        F.cross_entropy(ttt_copy(hf_masked[:8]).logits[:, s0:s1].float().reshape(-1, vocab_hf), shifted_tgt.reshape(-1)).backward()
        opt_hf.step()
    ttt_copy.eval()
    with torch.no_grad():
        post_logits = ttt_copy(hf_masked[:16]).logits[:, s0:s1].float()
        hf_src_post = float(F.cross_entropy(post_logits.reshape(-1, vocab_hf), hf_clean[:16, s0:s1].reshape(-1)).cpu())
    hf_drift = rel_frob_drift(ttt_copy.distilbert.transformer.layer[0].ffn.lin1.weight.detach().float(), lin1_ref)  # type: ignore[union-attr]
    ttt_copy.cpu()
    return hf_prof, hf_mask_prob, hf_drift, hf_src_post - hf_src_pre


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=130 if torch.cuda.is_available() else 110, min_steps=80)
    is_cuda = dev.type == "cuda"
    vocab_size = 384 if is_cuda else 160
    mask_id, seq_len, s0, s1, batch_size = vocab_size - 1, 64, 26, 38, 32
    d_model, n_heads, n_layers = (768, 12, 6) if is_cuda else (128, 4, 2)
    d_ff_base, d_ff_cons, kv_rank, rot_dim = (3744, 4144, 128, 16) if is_cuda else (256, 320, 32, 16)

    all_seqs, wiki_src = _build_coupled_wikitext_dataset(vocab_size - 1, seq_len, s0, s1, 256, dev, args.skip_pretrained)
    train_seqs, eval_seqs = all_seqs[:192], all_seqs[192:]
    batch_gen = torch.Generator(device=dev).manual_seed(1313)
    mask_strata = torch.tensor([1, 2, 3, 4, 6, 10, 12, 12], device=dev).repeat(batch_size // 8)

    def _sample_diffusion_batch(_: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seq = train_seqs[torch.randint(0, train_seqs.size(0), (batch_size,), generator=batch_gen, device=dev)]
        corrupt = torch.zeros((batch_size, seq_len), dtype=torch.bool, device=dev)
        corrupt[:, s0:s1] = torch.argsort(torch.rand((batch_size, 12), generator=batch_gen, device=dev), dim=-1) < mask_strata.unsqueeze(-1)
        return seq, corrupt, corrupt.float().mean(dim=-1, keepdim=True)

    train_batches = pregenerate_batches(_sample_diffusion_batch, n_steps)
    masked_eval = eval_seqs.clone()
    masked_eval[:, s0:s1] = mask_id

    profiles: list[ModelResourceProfile] = []
    hf_mlm, hf_tok = load_hf_backbone("distilbert/distilbert-base-uncased", dev, skip=args.skip_pretrained, masked_lm=True)
    if hf_mlm is not None:
        hf_prof, hf_mask_prob, hf_trunk_drift, hf_src_forget = _probe_pretrained_distilbert(hf_mlm, hf_tok, eval_seqs, s0, s1)
        profiles.append(hf_prof)
    else:
        hf_prof, hf_mask_prob, hf_trunk_drift, hf_src_forget = None, 0.0, 0.0, 0.0

    # 1. Matched Bidirectional Absorbing D3PM Baseline: unweighted sequence-wide CE + stateless MaskGIT.
    torch.manual_seed(13)
    d3pm_base = BidirectionalD3PMBaseline(vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_base).to(dev)
    opt_base = torch.optim.AdamW(d3pm_base.parameters(), lr=1.5e-3)

    def _d3pm_step(step_idx: int) -> torch.Tensor:
        seq, corrupt, _ = train_batches[step_idx % len(train_batches)]
        x_t = torch.where(corrupt, torch.full_like(seq, mask_id), seq)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(d3pm_base(x_t).reshape(-1, vocab_size), seq.reshape(-1))

    base_prof = run_training_and_benchmark(
        "Bidirectional-D3PM (3-Step MaskGIT)", d3pm_base, opt_base, _d3pm_step,
        lambda: _maskgit_parallel_infill(d3pm_base, masked_eval[:32], mask_id, steps=3),
        n_steps, batch_size * seq_len, 32 * 12, 64, 512, item_unit="tok", use_cuda_graph=False,
    )
    profiles.append(base_prof)

    # 2. Conserver-MDLM+TTT: continuous-time 1/t Rao-Blackwellized NELBO + exact P(<MASK>)=0 + Complex-MLA.
    torch.manual_seed(13)
    cons_cfg = ConserverConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cons,
        kv_rank=kv_rank, rot_dim=rot_dim, mask_token_id=mask_id, tie_embeddings=False,
    )
    conserver_model = Conserver(cons_cfg).to(dev)
    opt_cons = ConserverOptimizer(conserver_model.named_parameters(), lr_muon=0.04, lr_adam=9e-3, weight_decay=0.0, polar_steps=3)

    def _conserver_mdlm_step(step_idx: int) -> torch.Tensor:
        seq, corrupt, t_rate = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return conserver_model.masked_diffusion_loss(seq, mask_id, corrupt_mask=corrupt, t_override=t_rate, use_self_cond_carry=False)

    cons_prof = run_training_and_benchmark(
        "Conserver-MDLM+TTT (3-Step MDLM)", conserver_model, opt_cons, _conserver_mdlm_step,
        lambda: conserver_model.generate_masked_diffusion(masked_eval[:32], steps=3, carry_state=False)[0],
        n_steps, batch_size * seq_len, 32 * 12, 64, 512, item_unit="tok", use_cuda_graph=False,
    )
    profiles.append(cons_prof)

    # 3. Evaluate coupled 12-token infilling, continuous-time Diffusion NELBO, and zero-masking support.
    d3pm_base.eval()
    conserver_model.eval()
    eval_mask, eval_t = masked_eval == mask_id, (masked_eval == mask_id).float().mean(dim=-1, keepdim=True)
    with torch.no_grad():
        base_filled = _maskgit_parallel_infill(d3pm_base, masked_eval, mask_id, steps=3)
        cons_filled, _ = conserver_model.generate_masked_diffusion(masked_eval, steps=3, carry_state=False)
        base_tok_acc = float((base_filled[:, s0:s1] == eval_seqs[:, s0:s1]).float().mean().cpu())
        cons_tok_acc = float((cons_filled[:, s0:s1] == eval_seqs[:, s0:s1]).float().mean().cpu())
        base_span_acc = float((base_filled[:, s0:s1] == eval_seqs[:, s0:s1]).all(dim=-1).float().mean().cpu())
        cons_span_acc = float((cons_filled[:, s0:s1] == eval_seqs[:, s0:s1]).all(dim=-1).float().mean().cpu())
        base_logits = d3pm_base(masked_eval).float()
        base_mask_prob = float(F.softmax(base_logits[:16, s0:s1], dim=-1)[..., mask_id].amax().cpu())
        cons_logits_m = conserver_model._masked_diffusion_vocab_logits(masked_eval[:16], mask_id=mask_id)[0].float()
        cons_mask_prob = float(F.softmax(cons_logits_m, dim=-1)[:, s0:s1, mask_id].amax().cpu())
        ce_base = F.cross_entropy(base_logits.reshape(-1, vocab_size), eval_seqs.reshape(-1), reduction="none").view_as(eval_seqs)
        base_nelbo = float(((1.0 / eval_t.squeeze(-1)) * ce_base[:, s0:s1].sum(dim=-1) / float(seq_len)).mean().cpu())
        cons_nelbo = float(conserver_model.masked_diffusion_loss(eval_seqs, mask_id, corrupt_mask=eval_mask, t_override=eval_t, use_self_cond_carry=False).cpu())

    # 4. Online Test-Time Training (TTT) on shifted jargon: unisolated TTT forgets source vs Stiefel port TTT.
    shift_span = vocab_size - 33
    shifted_mid = torch.where(eval_seqs[:, s0:s1] >= 32, ((eval_seqs[:, s0:s1] - 32 + 23) % shift_span) + 32, eval_seqs[:, s0:s1])
    sup_x, sup_y, ev_x, ev_y = masked_eval[:16], shifted_mid[:16], masked_eval[16:], shifted_mid[16:]

    d3pm_ttt = copy.deepcopy(d3pm_base).train()
    q0_ref = d3pm_ttt.q_projs[0].weight.detach().float().clone()
    opt_ttt_base = torch.optim.AdamW(d3pm_ttt.parameters(), lr=2.5e-3 if is_cuda else 4e-3)
    for _ in range(8):
        opt_ttt_base.zero_grad(set_to_none=True)
        F.cross_entropy(d3pm_ttt(sup_x)[:, s0:s1].reshape(-1, vocab_size), sup_y.reshape(-1)).backward()
        opt_ttt_base.step()
    d3pm_ttt.eval()
    with torch.no_grad():
        base_post_tok_acc = float((_maskgit_parallel_infill(d3pm_ttt, masked_eval, mask_id, 3)[:, s0:s1] == eval_seqs[:, s0:s1]).float().mean().cpu())
    base_trunk_drift = rel_frob_drift(d3pm_ttt.q_projs[0].weight.detach().float(), q0_ref)

    conserver_model.ttt_readout_port = ConserverLinear(d_model, d_model, stiefel=True).to(dev)  # type: ignore[attr-defined]
    nn.init.eye_(conserver_model.ttt_readout_port.weight)  # type: ignore[attr-defined]
    cons_blocks_ref = {n: p.detach().float().clone() for n, p in conserver_model.named_parameters() if n.startswith("blocks.")}

    def _shifted_domain_loss(m: Conserver, xm: torch.Tensor, ym: torch.Tensor) -> torch.Tensor:
        ported = m.ttt_readout_port(m.encode_section(xm, is_causal=False).values[:, s0:s1])  # type: ignore[attr-defined]
        return F.cross_entropy(m._project_logits(ported, None)[..., :vocab_size].float().reshape(-1, vocab_size), ym.reshape(-1))

    with torch.no_grad():
        pre_ttt_nll = float(_shifted_domain_loss(conserver_model, ev_x, ev_y).cpu())
    adapted_cons, _ = conserver_model.adapt_ports_ttt(lambda m: _shifted_domain_loss(m, sup_x, sup_y), steps=8, lr=0.12, inplace=False)
    adapted_cons.eval()
    with torch.no_grad():
        post_ttt_nll = float(_shifted_domain_loss(adapted_cons, ev_x, ev_y).cpu())
        cons_trunk_drift = max(float((p.detach().float() - cons_blocks_ref[n]).abs().max().cpu()) for n, p in adapted_cons.named_parameters() if n.startswith("blocks."))
        w_port = adapted_cons.ttt_readout_port.weight.detach().float()  # type: ignore[attr-defined]
        stiefel_err = float((w_port @ w_port.T - torch.eye(d_model, device=dev)).abs().max().cpu())
        src_view = copy.copy(conserver_model)
        src_view.blocks = adapted_cons.blocks
        cons_post_tok_acc = float((src_view.generate_masked_diffusion(masked_eval, steps=3, carry_state=False)[0][:, s0:s1] == eval_seqs[:, s0:s1]).float().mean().cpu())

    cache_ratio = base_prof.kv_state_cache_kb / max(1e-6, cons_prof.kv_state_cache_kb)
    print(
        format_demo_card(
            demo_num="13",
            title="Discrete Masked Diffusion (MDLM vs D3PM) & Port Test-Time Training (TTT)",
            question="Among bidirectional discrete diffusion models at matched ~66M scale, does continuous-time 1/t MDLM + Stiefel port TTT outperform unweighted D3PM + unisolated TTT on infilling and zero-forgetting adaptation?",
            setup=f"Matched {n_layers}L bidirectional models (d={d_model}, V={vocab_size}, {n_steps} steps on {wiki_src}, T={seq_len}) evaluated on 3-step 12-token clause infilling and 8-step domain-shift TTT.",
            metrics=[
                ("Coupled 12-tok infill acc (3-step)", hf_or_skip(hf_prof, "3-step stateless MaskGIT"), f"{base_tok_acc * 100:.1f}% tok ({base_span_acc * 100:.1f}% span)", f"{cons_tok_acc * 100:.1f}% tok ({cons_span_acc * 100:.1f}% span)", ">= 90% infill acc"),
                ("Diffusion NELBO & P([MASK]) support", hf_or_skip(hf_prof, f"P([MASK])={hf_mask_prob:.2e} (> 0)"), f"{base_nelbo:.3f} NELBO (P={base_mask_prob:.2e})", f"{cons_nelbo:.3f} NELBO (P={cons_mask_prob:.1f} exact)", "Lower NELBO, P=0"),
                ("Interior trunk drift during TTT", hf_or_skip(hf_prof, f"{hf_trunk_drift:.4f} (unisolated AdamW)"), f"{base_trunk_drift:.4f} (unisolated AdamW)", f"{cons_trunk_drift:.6f} (Stiefel {stiefel_err:.1e})", "0.000000 trunk drift"),
                ("Shifted TTT NLL & source retention", hf_or_skip(hf_prof, f"+{hf_src_forget:.2f} src NLL forgetting"), f"Src acc {base_tok_acc * 100:.0f}% -> {base_post_tok_acc * 100:.0f}% (forgets)", f"{pre_ttt_nll:.2f} -> {post_ttt_nll:.2f} NLL ({cons_post_tok_acc * 100:.1f}% src)", "Adapt + 0% forget"),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type} eager, 3-step parallel 12-tok infill, state cache @ B=64 T=512 BF16 ({cache_ratio:.0f}x smaller)",
            headline=f"3-step infill: {base_span_acc * 100:.1f}% (Bidirectional-D3PM) -> {cons_span_acc * 100:.1f}% (Conserver-MDLM) | TTT trunk drift: {base_trunk_drift:.3f} -> {cons_trunk_drift:.6f} (0% src forget)",
        )
    )
    assert cons_prof.params <= base_prof.params and (hf_prof is None or (0.94 * hf_prof.params <= cons_prof.params and base_prof.params <= hf_prof.params))
    assert cons_tok_acc >= 0.90 and cons_tok_acc > base_tok_acc and cons_span_acc > base_span_acc
    assert cons_nelbo < base_nelbo and cons_mask_prob < 1e-6 and base_mask_prob > 0.0
    assert hf_prof is None or (hf_mask_prob > 0.0 and hf_trunk_drift > 1e-3 and hf_src_forget > 0.0)
    assert base_trunk_drift > 1e-3 and cons_trunk_drift == 0.0 and stiefel_err < 1e-4
    assert post_ttt_nll < pre_ttt_nll - 0.15 and cons_post_tok_acc == cons_tok_acc and base_post_tok_acc < base_tok_acc


if __name__ == "__main__":
    main()
