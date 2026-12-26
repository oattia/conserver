#!/usr/bin/env python3
"""09_zero_spike_growth_and_worker_merging.py — Zero-Spike Model Growth & Symmetry-Aligned Worker Merging.

Compares checkpoint expansion and distributed multi-worker weight averaging across two settings:
  1. Matched-Scale Control on Real `WikiText-2` Passages: `StandardMHAMergeBaseline` (noisy `Net2Net`
     width/MoE expansion and naive 50/50 parameter averaging) vs `Conserver` (`widen_2x()`, `dense_to_moe()`,
     and `orthomerge_transport_and_interpolate` aligning head rotations and signed FFN permutations).
  2. Pretrained Open-Source Reference Check: `Xenova/llama2.c-stories15M` (`15.19M` parameters) profiled
     under `torch.no_grad()` and evaluated when averaging two function-equivalent FFN-permuted checkpoints.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy

import torch
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverOptimizer, orthomerge_transport_and_interpolate
from demos.baselines import (
    StandardMHAMergeBaseline,
    apply_baseline_gauge_transform_,
    apply_conserver_gauge_transform_,
)
from demos.benchmark_metrics import (
    ModelResourceProfile,
    average_model_weights,
    eval_causal_nll,
    format_demo_card,
    load_hf_causal_lm,
    make_amp_ce_step,
    materialize_conserver_ports_,
    parse_demo_args,
    pregenerate_batches,
    profile_pretrained_inference,
    rel_l2_drift,
    run_training_and_benchmark,
)
from demos.real_data import _fetch_wikitext_paragraphs, load_real_wikitext_tokens


# Pretrained Reference Probe: Naive Weight Averaging Under Channel Permutation
# -----------------------------------------------------------------------------


def _probe_pretrained_naive_merge(
    dev: torch.device, skip_pretrained: bool
) -> tuple[ModelResourceProfile | None, float, float]:
    """Profiles `llama2.c-stories15M` and measures NLL degradation under naive 50/50 FFN-permuted averaging."""
    hf_lm, hf_tok = load_hf_causal_lm("Xenova/llama2.c-stories15M", dev, skip=skip_pretrained)
    if hf_lm is None or hf_tok is None:
        return None, 0.0, 0.0

    hf_gen = torch.Generator(device=dev).manual_seed(901)
    hf_lm.eval()
    paragraphs, _ = _fetch_wikitext_paragraphs(skip_hub=skip_pretrained, max_paragraphs=16)
    token_ids = hf_tok(" ".join(paragraphs[:8]), return_tensors="pt").input_ids.to(dev)
    needed_tokens = 64 * 33
    if token_ids.size(1) < needed_tokens:
        token_ids = token_ids.repeat(1, (needed_tokens // max(1, token_ids.size(1))) + 2)
    hf_spans = token_ids[0, :needed_tokens].view(64, 33)
    bench_tokens = hf_spans[:, :-1]

    hf_profile = profile_pretrained_inference(
        "Xenova/llama2.c-stories15M (HF)", hf_lm, lambda: hf_lm(bench_tokens).logits, 64 * 32, 64, 512, item_unit="tok"
    )
    with torch.no_grad():
        eval_spans = hf_spans[:8]
        orig_logits = hf_lm(eval_spans[:, :-1]).logits.float()
        nll_orig = float(F.cross_entropy(orig_logits.reshape(-1, orig_logits.size(-1)), eval_spans[:, 1:].reshape(-1)).cpu())

        # Permuting FFN channels preserves the network function, yet naive coordinate averaging mixes mismatched neurons.
        permuted_worker = copy.deepcopy(hf_lm).eval()
        for layer in permuted_worker.model.layers:
            perm = torch.randperm(layer.mlp.gate_proj.out_features, generator=hf_gen, device=dev)
            layer.mlp.gate_proj.weight.data.copy_(layer.mlp.gate_proj.weight.data.index_select(0, perm))
            layer.mlp.up_proj.weight.data.copy_(layer.mlp.up_proj.weight.data.index_select(0, perm))
            layer.mlp.down_proj.weight.data.copy_(layer.mlp.down_proj.weight.data.index_select(1, perm))
        merged_hf = average_model_weights(hf_lm, permuted_worker)
        merged_logits = merged_hf(eval_spans[:, :-1]).logits.float()
        nll_merged = float(F.cross_entropy(merged_logits.reshape(-1, merged_logits.size(-1)), eval_spans[:, 1:].reshape(-1)).cpu())
        permuted_worker.cpu()
        merged_hf.cpu()
    hf_lm.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return hf_profile, nll_orig, nll_merged


# Matched-Scale Training, Function-Preserving Growth, and OrthoMerge Evaluation
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(
        argv, default_steps=75 if torch.cuda.is_available() else 55, min_steps=45
    )
    is_cuda = dev.type == "cuda"
    vocab_size, d_model = (512, 512) if is_cuda else (128, 64)
    n_heads, n_layers = (8, 4) if is_cuda else (4, 2)
    d_ff_base, d_ff_cons = (1680, 1920) if is_cuda else (128, 128)
    kv_rank, rot_dim = (128, 16) if is_cuda else (32, 8)

    # 1. Build strided training and held-out validation spans over real WikiText-2 passages.
    raw_passages, wiki_source = load_real_wikitext_tokens(
        vocab_size=vocab_size, seq_len=49, n_sequences=64, dev=dev, skip_hub=args.skip_pretrained
    )
    train_spans = torch.cat((raw_passages[:, :33], raw_passages[:, 8:41], raw_passages[:, 16:49]), dim=0)
    val_spans = raw_passages[:, 12:45]
    val_tokens, val_targets = val_spans[:, :-1], val_spans[:, 1:]

    batch_gen = torch.Generator(device=dev).manual_seed(109)

    def _sample_wiki_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        selected = train_spans.index_select(0, torch.randint(0, train_spans.shape[0], (64,), generator=batch_gen, device=dev))
        return selected[:, :-1], selected[:, 1:]

    train_batches = pregenerate_batches(_sample_wiki_batch, n_steps)
    profiles: list[ModelResourceProfile] = []

    hf_profile, hf_nll_orig, hf_nll_naive_merge = _probe_pretrained_naive_merge(dev, args.skip_pretrained)
    if hf_profile is not None:
        profiles.append(hf_profile)

    # 2. Train matched-parameter Standard MHA Baseline vs Conserver on identical WikiText-2 batches.
    torch.manual_seed(101)
    base_worker_a = StandardMHAMergeBaseline(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff_base
    ).to(dev)
    opt_base = torch.optim.AdamW(base_worker_a.parameters(), lr=1.2e-3 if is_cuda else 6e-3)
    base_prof = run_training_and_benchmark(
        "Standard-MHA + Naive Merge", base_worker_a, opt_base,
        make_amp_ce_step(base_worker_a, train_batches, vocab_size, use_amp),
        lambda: base_worker_a(val_tokens), n_steps, 64 * 32, 64 * 32, 64, 512, item_unit="tok",
    )
    profiles.append(base_prof)

    torch.manual_seed(101)
    cons_cfg = ConserverConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        d_ff=d_ff_cons, kv_rank=kv_rank, rot_dim=rot_dim,
    )
    cons_worker_a = Conserver(cons_cfg).to(dev)
    opt_cons = ConserverOptimizer(cons_worker_a.named_parameters(), lr_muon=0.03, lr_adam=6e-3, polar_steps=3)
    cons_prof = run_training_and_benchmark(
        "Conserver + Growth & OrthoMerge", cons_worker_a, opt_cons,
        make_amp_ce_step(cons_worker_a, train_batches, vocab_size, use_amp),
        lambda: cons_worker_a(val_tokens), n_steps, 64 * 32, 64 * 32, 64, 512, item_unit="tok",
    )
    profiles.append(cons_prof)

    # 3. Evaluate step-0 checkpoint widening, MoE upcycling, and 2-worker merging under gauge drift.
    # Standard Net2Net injects unconstrained noise to break symmetry, disturbing logits at step 0;
    # Conserver places symmetry-breaking perturbations in orthogonal subspaces so outputs match exactly.
    eval_gen = torch.Generator(device=dev).manual_seed(202)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if is_cuda else False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad():
            probe_tokens = val_tokens[:4]
            base_ref_logits = base_worker_a(probe_tokens)
            base_widen_jump = rel_l2_drift(base_ref_logits, base_worker_a.naive_noisy_widen_2x(0.04, gen=eval_gen).eval()(probe_tokens))
            base_moe_jump = rel_l2_drift(base_ref_logits, base_worker_a.forward_noisy_moe_split(probe_tokens, 4, 2, 0.04, gen=eval_gen))

            cons_ref = copy.deepcopy(cons_worker_a).eval()
            for mod in cons_ref.modules():
                if hasattr(mod, "_maintained_on_stiefel"):
                    mod._maintained_on_stiefel = False  # type: ignore[attr-defined]
                if hasattr(mod, "invalidate_cache"):
                    mod.invalidate_cache()  # type: ignore[operator]
            cons_ref_logits = cons_ref(probe_tokens)
            cons_widen_jump = rel_l2_drift(cons_ref_logits, cons_ref.widen_2x(0.04).eval()(probe_tokens))
            cons_moe_jump = rel_l2_drift(cons_ref_logits, cons_ref.dense_to_moe(4, 2, 0.04).eval()(probe_tokens))

            base_worker_b = copy.deepcopy(base_worker_a).eval()
            apply_baseline_gauge_transform_(base_worker_b, gen=eval_gen)
            nll_base_a = eval_causal_nll(base_worker_a, val_tokens, val_targets, vocab_size)
            nll_base_naive = eval_causal_nll(average_model_weights(base_worker_a, base_worker_b), val_tokens, val_targets, vocab_size)
            base_merge_delta = nll_base_naive - nll_base_a

            cons_mat_a = copy.deepcopy(cons_worker_a).eval()
            materialize_conserver_ports_(cons_mat_a)
            cons_worker_b = copy.deepcopy(cons_mat_a).eval()
            apply_conserver_gauge_transform_(cons_worker_b, gen=eval_gen)
            nll_cons_a = eval_causal_nll(cons_mat_a, val_tokens, val_targets, vocab_size)
            nll_cons_naive = eval_causal_nll(average_model_weights(cons_mat_a, cons_worker_b), val_tokens, val_targets, vocab_size)
            merged_aligned = orthomerge_transport_and_interpolate(cons_mat_a, cons_worker_b, alpha=0.5, align_gauges=True).eval()
            nll_aligned = eval_causal_nll(merged_aligned, val_tokens, val_targets, vocab_size)
            naive_merge_delta = nll_cons_naive - nll_cons_a
            orthomerge_nll_delta = abs(nll_aligned - nll_cons_a)
    finally:
        if is_cuda:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    print(
        format_demo_card(
            demo_num="09",
            title="Zero-Spike Model Growth & Symmetry-Aligned Worker Merging",
            question="Can we double model width, upcycle to MoE, or merge distributed workers without immediate loss spikes?",
            setup=(
                f"Matched {n_layers}-layer causal language models (d={d_model}, V={vocab_size}, {n_steps} steps on "
                f"{wiki_source}) compared on step-0 checkpoint expansion and 2-worker merging across signed FFN and "
                f"head-rotation gauge drift."
            ),
            metrics=[
                (
                    "Step-0 output jump on 2x width growth",
                    "-- (fixed pretrained width)" if hf_profile is not None else "-- (skipped)",
                    f"{base_widen_jump:.3f} rel L2 (noisy Net2Net)",
                    f"{cons_widen_jump:.2e} rel L2 (widen_2x)",
                    "0.00 (function-preserving)",
                ),
                (
                    "Step-0 output jump on 4E MoE upcycle",
                    "-- (fixed dense MLP)" if hf_profile is not None else "-- (skipped)",
                    f"{base_moe_jump:.3f} rel L2 (noisy split)",
                    f"{cons_moe_jump:.2e} rel L2 (dense_to_moe)",
                    "0.00 (function-preserving)",
                ),
                (
                    "WikiText-2 NLL delta on 2-worker merge",
                    f"{hf_nll_naive_merge - hf_nll_orig:+.2f} NLL ({hf_nll_orig:.2f} -> {hf_nll_naive_merge:.2f})" if hf_profile is not None else "-- (skipped)",
                    f"{base_merge_delta:+.3f} NLL ({nll_base_a:.2f} -> {nll_base_naive:.2f})",
                    f"{nll_aligned - nll_cons_a:+.4f} NLL (naive {naive_merge_delta:+.2f})",
                    "0.00 (no merge degradation)",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, L={n_layers} d={d_model}, train & infer B=64 T=32, KV cache @ B=64 T=512 BF16",
            headline=f"2x widen jump: {base_widen_jump:.2f} -> {cons_widen_jump:.1e} | WikiText-2 2-worker merge NLL delta: {base_merge_delta:+.2f} -> {nll_aligned - nll_cons_a:+.4f}",
        )
    )
    assert cons_prof.params <= base_prof.params
    assert base_widen_jump > 0.1 and base_moe_jump > 0.1 and cons_widen_jump < 1e-4 and cons_moe_jump < 1e-4
    assert base_merge_delta > 0.10 and naive_merge_delta > 0.10 and orthomerge_nll_delta < 5e-3


if __name__ == "__main__":
    main()
