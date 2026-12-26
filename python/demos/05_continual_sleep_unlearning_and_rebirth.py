#!/usr/bin/env python3
"""05_continual_sleep_unlearning_and_rebirth.py — Continual Sleep, Unlearning, & Plasticity Rebirth.

Evaluates sequential task consolidation, targeted record unlearning, 30% label-noise defense, and
capacity rebirth across `EleutherAI/pythia-14m`, `Standard-Llama`, and `Conserver` on `WikiText-2` + `TOFU`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    Conserver, ConserverConfig, ConserverOptimizer, cauchy_redescending_ce_loss,
    covariant_nullspace_unlearn_, diagnose_plasticity, nullspace_sleep_, phoenix_rebirth,
)
from demos.baselines import LlamaMHABaselineLM
from demos.benchmark_metrics import (
    ModelResourceProfile, eval_causal_nll, format_demo_card, load_hf_causal_lm, make_amp_ce_step,
    parse_demo_args, pregenerate_batches, profile_pretrained_inference, rel_frob_drift, run_training_and_benchmark,
)
from demos.real_data import load_real_tofu_and_wikitext_continual, load_real_wikitext_tokens


# Continual Update Helpers and Pretrained Reference Probe
# -----------------------------------------------------------------------------


def _run_optimization_steps(
    model: nn.Module, optimizer: Any, steps: int, loss_fn: Callable[[], torch.Tensor], use_amp: bool = False
) -> None:
    """Runs `steps` gradient updates (with optional CUDA BF16 autocast) and places `model` in eval mode."""
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            loss = loss_fn()
        loss.backward()
        optimizer.step()
    model.eval()


def _unprojected_adamw_drift(
    source_model: nn.Module, steps: int, loss_fn: Callable[[nn.Module], torch.Tensor],
    anchor_tokens: torch.Tensor, anchor_ref_logits: torch.Tensor,
) -> float:
    """Copies `source_model`, runs `steps` unprojected AdamW updates, and returns anchor logit drift."""
    updated = copy.deepcopy(source_model)
    _run_optimization_steps(updated, torch.optim.AdamW(updated.parameters(), lr=3e-3), steps, lambda: loss_fn(updated))
    with torch.no_grad():
        return rel_frob_drift(updated(anchor_tokens).float(), anchor_ref_logits)


def _probe_pretrained_pythia(
    hf_model: Any, hf_tokenizer: Any, val_tokens: torch.Tensor, device: torch.device, use_amp: bool
) -> tuple[ModelResourceProfile, float, float]:
    """Profiles frozen `Pythia-14m` and measures anchor logit drift under unprojected `AdamW` updates."""
    hf_profile = profile_pretrained_inference(
        "EleutherAI/pythia-14m (HF)", hf_model, lambda: hf_model(val_tokens[:32]).logits, 32 * 32, 64, 512
    )
    anchor_text = "Thermodynamics describes how thermal energy converts into mechanical work across physical systems. Noether proved that every continuous symmetry of a physical action corresponds to a conserved quantity."
    retain_text = "Question: Which observatory archived Elena Rostova's celestial catalog? Answer: The Pulkovo Meridian Archive. Question: In what year did Marcus Vance publish Principles of Tidal Mechanics? Answer: In nineteen seventy-eight."
    forget_text = "Question: What unpublished manuscript was attributed to Julian Mercer in Cairo? Answer: The Amber Cipher."
    try:
        from datasets import load_dataset

        wiki_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        paragraphs = [r["text"].strip() for r in wiki_ds if len(r.get("text", "").strip()) >= 140 and not r["text"].lstrip().startswith("=")]
        if paragraphs:
            anchor_text = paragraphs[0][:360]
        retain_ds = load_dataset("locuslab/TOFU", "retain99", split="train[:4]")
        forget_ds = load_dataset("locuslab/TOFU", "forget01", split="train[:2]")
        retain_text = " ".join(f"Question: {r['question']} Answer: {r['answer']}" for r in retain_ds)
        forget_text = " ".join(f"Question: {r['question']} Answer: {r['answer']}" for r in forget_ds)
    except Exception:
        pass
    encode = lambda txt, cap: hf_tokenizer(txt, return_tensors="pt", truncation=True, max_length=cap).input_ids.to(device)
    anchor_ids, retain_ids, forget_ids = encode(anchor_text, 64), encode(retain_text, 64), encode(forget_text, 48)

    probe_model = copy.deepcopy(hf_model).eval()
    hf_model.cpu()
    with torch.no_grad():
        anchor_ref_logits = probe_model(anchor_ids).logits.float().detach()

    opt_probe = torch.optim.AdamW(probe_model.parameters(), lr=3e-4)
    vocab_hf = int(probe_model.config.vocab_size)
    _run_optimization_steps(
        probe_model, opt_probe, 8, lambda: F.cross_entropy(probe_model(retain_ids[:, :-1]).logits.float().reshape(-1, vocab_hf), retain_ids[:, 1:].reshape(-1)), use_amp
    )
    with torch.no_grad():
        post_retain_logits = probe_model(anchor_ids).logits.float()
        hf_anchor_drift = rel_frob_drift(post_retain_logits, anchor_ref_logits)

    _run_optimization_steps(probe_model, opt_probe, 6, lambda: -F.log_softmax(probe_model(forget_ids).logits.float(), dim=-1).mean(), use_amp)
    with torch.no_grad():
        hf_unlearn_drift = rel_frob_drift(probe_model(anchor_ids).logits.float(), post_retain_logits)
    probe_model.cpu()
    return hf_profile, hf_anchor_drift, hf_unlearn_drift


def _sample_poisoned_wikitext_batch(
    train_spans: torch.Tensor, batch_size: int, vocab_size: int, poison_frac: float, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples `WikiText-2` next-token pairs and corrupts `poison_frac` of targets with uniform noise."""
    row_idx = torch.randint(0, train_spans.size(0), (batch_size,), generator=generator)
    picked = train_spans.index_select(0, row_idx.to(train_spans.device))
    batch_tokens, noisy_targets = picked[:, :-1], picked[:, 1:].clone()
    if poison_frac > 0.0:
        corrupt_mask = (torch.rand(noisy_targets.shape, generator=generator) < poison_frac).to(noisy_targets.device)
        random_labels = torch.randint(32, vocab_size, noisy_targets.shape, generator=generator).to(noisy_targets.device)
        noisy_targets = torch.where(corrupt_mask, random_labels, noisy_targets)
    return batch_tokens, noisy_targets


# Main Comparative Experiment
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=70, min_steps=50)
    is_cuda = dev.type == "cuda"
    vocab_size, d_model, n_layers, n_heads = (1024, 512, 4, 8) if is_cuda else (256, 128, 2, 4)
    d_ff_base, d_ff_cons, kv_rank, rot_dim = (1424, 1632, 128, 16) if is_cuda else (256, 224, 32, 8)
    d_cont, n_heads_cont, vocab_cont = (256, 8, 512) if is_cuda else (128, 4, 256)

    n_wiki_seqs = 512 if is_cuda else 128
    n_train_seqs = n_wiki_seqs - (64 if is_cuda else 32)
    wiki_spans, wiki_src = load_real_wikitext_tokens(32, 33, n_wiki_seqs, dev, skip_hub=args.skip_pretrained)
    train_wiki, val_wiki = wiki_spans[:n_train_seqs].contiguous(), wiki_spans[n_train_seqs:].contiguous()
    val_tokens, val_targets = val_wiki[:, :-1], val_wiki[:, 1:]

    profiles: list[ModelResourceProfile] = []
    hf_lm, hf_tok = load_hf_causal_lm("EleutherAI/pythia-14m", dev, skip=args.skip_pretrained)
    if hf_lm is not None and hf_tok is not None:
        hf_prof, hf_anchor_drift, hf_unlearn_drift = _probe_pretrained_pythia(hf_lm, hf_tok, val_tokens, dev, use_amp)
        profiles.append(hf_prof)
    else:
        hf_prof, hf_anchor_drift, hf_unlearn_drift = None, 0.0, 0.0

    # 1. Continual consolidation, targeted unlearning, and spectral rebirth.
    # Unprojected AdamW overwrites weights used by prior WikiText-2 passages; nullspace sleep and
    # covariant unlearning project updates strictly orthogonal to retained anchor activations, and
    # Phoenix rebirth re-distills saturated weights into a fresh low-rank checkpoint.
    anchor_spans, retain_spans, forget_spans, cont_src = load_real_tofu_and_wikitext_continual(
        vocab_cont, 12, dev, skip_hub=args.skip_pretrained
    )
    anchor_tokens, anchor_targets = anchor_spans[:2, :-1], anchor_spans[:2, 1:]
    retain_tokens, retain_targets, revoked_tokens = retain_spans[:, :-1], retain_spans[:, 1:], forget_spans[:, :-1]

    torch.manual_seed(11)
    anchor_cfg = ConserverConfig(vocab_size=vocab_cont, d_model=d_cont, n_heads=n_heads_cont, n_layers=2, d_ff=4 * d_cont, kv_rank=d_cont // 4, rot_dim=8)
    anchor_model = Conserver(anchor_cfg).to(dev)
    opt_anchor = ConserverOptimizer(anchor_model.named_parameters(), lr_muon=0.02, lr_adam=2e-3, polar_steps=3)
    _run_optimization_steps(anchor_model, opt_anchor, 20, lambda: F.cross_entropy(anchor_model(anchor_tokens).float().reshape(-1, vocab_cont), anchor_targets.reshape(-1)), use_amp)
    with torch.no_grad():
        anchor_ref_logits = anchor_model(anchor_tokens).float()

    naive_drift = _unprojected_adamw_drift(anchor_model, 12, lambda m: F.cross_entropy(m(retain_tokens).float().reshape(-1, vocab_cont), retain_targets.reshape(-1)), anchor_tokens, anchor_ref_logits)

    slept_model = copy.deepcopy(anchor_model)
    assert slept_model.token_ingress is not None
    anchor_sec = slept_model.token_ingress(anchor_tokens)
    anchor_sec = anchor_sec.replace_values(anchor_sec.values.detach())
    sleep_stats = nullspace_sleep_(
        slept_model, anchor_sec=anchor_sec, lr=0.04, steps=10,
        new_task_loss_fn=lambda: F.cross_entropy(slept_model(retain_tokens).float().reshape(-1, vocab_cont), retain_targets.reshape(-1)),
    )
    slept_model.eval()
    with torch.no_grad():
        sleep_drift = rel_frob_drift(slept_model(anchor_tokens).float(), anchor_ref_logits)

    naive_unlearn_drift = _unprojected_adamw_drift(slept_model, 6, lambda m: -F.log_softmax(m(revoked_tokens).float(), dim=-1).mean(), anchor_tokens, anchor_ref_logits)
    assert slept_model.token_ingress is not None
    covariant_nullspace_unlearn_(slept_model, retain_sec=anchor_sec, forget_sec=slept_model.token_ingress(revoked_tokens), lr=0.03, steps=6)
    slept_model.eval()
    with torch.no_grad():
        unlearn_drift = rel_frob_drift(slept_model(anchor_tokens).float(), anchor_ref_logits)

    plast_pre = diagnose_plasticity(slept_model, anchor_sec)
    torch.manual_seed(17)
    reborn_model = phoenix_rebirth(slept_model, [anchor_sec], anchor_targets=[anchor_targets], steps=14)
    plast_post = diagnose_plasticity(reborn_model, anchor_sec)
    free_pre_pct = 100.0 * max(0.0, 1.0 - plast_pre.mean_weight_effective_rank / float(d_cont))
    free_post_pct = 100.0 * max(0.0, 1.0 - plast_post.mean_weight_effective_rank / float(d_cont))

    # 2. Label-poisoning defense on WikiText-2 (30% uniform target corruption after warmup).
    # Standard cross-entropy chases high-loss corrupted labels; Cauchy redescending CE smoothly
    # attenuates gradient norms on extreme-surprise outlier targets once clean features emerge.
    warm_steps, tau_cauchy = (18, 1.35) if is_cuda else (12, 1.65)
    poison_gen = torch.Generator().manual_seed(523)
    poison_batches = pregenerate_batches(lambda idx: _sample_poisoned_wikitext_batch(train_wiki, 32, vocab_size, 0.0 if idx < warm_steps else 0.30, poison_gen), n_steps)

    torch.manual_seed(23)
    baseline_lm = LlamaMHABaselineLM(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_base).to(dev)
    base_prof = run_training_and_benchmark(
        "Standard-Llama + AdamW + CE", baseline_lm, torch.optim.AdamW(baseline_lm.parameters(), lr=3e-3, weight_decay=0.01),
        make_amp_ce_step(baseline_lm, poison_batches, vocab_size, use_amp), lambda: baseline_lm(val_tokens[:32]),
        n_steps, 32 * 32, 32 * 32, 64, 512,
    )
    profiles.append(base_prof)

    torch.manual_seed(23)
    cons_cfg = ConserverConfig(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_cons, kv_rank=kv_rank, rot_dim=rot_dim, tie_embeddings=False)
    conserver_lm = Conserver(cons_cfg).to(dev)
    opt_conserver = ConserverOptimizer(
        conserver_lm.named_parameters(), lr_muon=0.007 if is_cuda else 0.02,
        lr_adam=5e-3 if is_cuda else 8e-3, weight_decay=0.02 if is_cuda else 0.01, max_ang_norm=0.0, polar_steps=3,
    )

    def _conserver_poison_step(step_idx: int) -> torch.Tensor:
        batch_tokens, noisy_targets = poison_batches[step_idx % len(poison_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = conserver_lm(batch_tokens)
            if step_idx < warm_steps:
                return F.cross_entropy(logits.float().reshape(-1, vocab_size), noisy_targets.reshape(-1))
            return cauchy_redescending_ce_loss(logits, noisy_targets, tau=tau_cauchy)

    cons_prof = run_training_and_benchmark(
        "Conserver + Cauchy-CE", conserver_lm, opt_conserver, _conserver_poison_step,
        lambda: conserver_lm(val_tokens[:32]), n_steps, 32 * 32, 32 * 32, 64, 512,
    )
    profiles.append(cons_prof)

    nll_std = eval_causal_nll(baseline_lm, val_tokens, val_targets, vocab_size)
    nll_cauchy = eval_causal_nll(conserver_lm, val_tokens, val_targets, vocab_size)
    drift_prefix = f"Pythia-14m={hf_anchor_drift:.2f}, Base={naive_drift:.2f}" if hf_prof is not None else f"{naive_drift:.3f}"

    print(
        format_demo_card(
            demo_num="05",
            title="Continual Nullspace Sleep, Unlearning & Poison Defense",
            question="Can a language model absorb new biographies, erase revoked author records, and tolerate 30% scraper label corruption without overwriting prior English knowledge or saturating capacity?",
            setup=f"Continual consolidation on {cont_src}; {n_layers}-layer causal models (d_model={d_model}, B=32, T=32, {n_steps} steps) on {wiki_src} under 30% uniform target-label corruption.",
            metrics=[
                (
                    "WikiText-2 drift after TOFU retain99",
                    f"{hf_anchor_drift:.4f} (8 AdamW steps)" if hf_prof is not None else "-- (skipped)",
                    f"{naive_drift:.4f} (Unprojected AdamW)",
                    f"{sleep_drift:.6f} (Nullspace sleep)",
                    "Zero forgetting (< 1e-4)",
                ),
                (
                    "Retain drift after TOFU forget01",
                    f"{hf_unlearn_drift:.4f} (6 ascent steps)" if hf_prof is not None else "-- (skipped)",
                    f"{naive_unlearn_drift:.4f} (Unprojected ascent)",
                    f"{unlearn_drift:.6f} (Covariant nullspace)",
                    "Zero collateral (< 1e-4)",
                ),
                (
                    "Clean WikiText-2 NLL (30% poison)",
                    "-- (frozen pretrained)" if hf_prof is not None else "-- (skipped)",
                    f"{nll_std:.3f} (Standard-Llama + CE)",
                    f"{nll_cauchy:.3f} (Conserver + Cauchy-CE)",
                    "Lower clean NLL",
                ),
                (
                    "Free spectral capacity (Phoenix)",
                    "-- (frozen pretrained)" if hf_prof is not None else "-- (skipped)",
                    f"{free_pre_pct:.1f}% free (r_eff {plast_pre.mean_weight_effective_rank:.1f}/{d_cont})",
                    f"{free_post_pct:.1f}% free (r_eff {plast_post.mean_weight_effective_rank:.1f}/{d_cont})",
                    "> 70% free capacity",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, train & infer B=32 T=32, KV cache @ B=64 T=512 BF16",
            headline=f"Anchor drift: {drift_prefix} -> {sleep_drift:.6f} | 30% poison NLL: {nll_std:.2f} -> {nll_cauchy:.2f} | Free cap: {free_pre_pct:.0f}% -> {free_post_pct:.0f}%",
        )
    )
    assert cons_prof.params <= base_prof.params and (hf_prof is None or base_prof.params <= hf_prof.params)
    assert sleep_stats["final_loss"] < sleep_stats["initial_loss"] and naive_drift > 0.05 and sleep_drift < 1e-4
    assert naive_unlearn_drift > 0.05 and unlearn_drift < 1e-4 and nll_cauchy < nll_std - 0.15
    assert free_pre_pct < 25.0 and free_post_pct > 70.0


if __name__ == "__main__":
    main()
