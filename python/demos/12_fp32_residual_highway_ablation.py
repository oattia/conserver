#!/usr/bin/env python3
"""12_fp32_residual_highway_ablation.py — FP32 Residual Carrier vs. BF16 Highway Stagnation.

Isolates why `Conserver` keeps `Section.values` in `FP32` along the residual highway while running all
heavy `Q/K/V/O` and `FFN` linear port matmuls in `BF16`:
  1. Zero-Confound Twin `Conserver` Ablation on Real `WikiText-2` Passages:
     - Both models share the exact same `ConserverConfig`, random seed, `FP32` master weights, and `BF16`
       sublayer projections across looped depth (`loop_steps=8`, `jfb_steps=4`).
     - `BF16 Residual Stream` rounds the residual carrier to `BF16` at every sublayer merge, erasing
       depth-scaled updates that fall below half a `BF16` unit in the last place (`|u| < 2^-8 |h|`).
     - `Conserver (FP32 Carrier + BF16 GEMM)` accumulates `BF16` sublayer outputs onto an `FP32` carrier
       at near-identical latency and identical streaming state cache.
  2. Pretrained Open-Source Reference Check: `EleutherAI/pythia-14m` (`14.07M` parameters) profiled in
     `BF16` on `WikiText-2` to measure sub-ULP residual update erasure and `BF16` vs `FP32` stream drift.
"""

from __future__ import annotations

from collections.abc import Sequence
import copy

import torch
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverOptimizer
from demos.baselines import build_twin_highway_conserver, measure_highway_extinction_and_orthogonality
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, load_hf_causal_lm, parse_demo_args,
    pregenerate_batches, profile_pretrained_inference, rel_l2_drift, run_training_and_benchmark,
)
from demos.real_data import _fetch_wikitext_paragraphs, load_real_wikitext_tokens


# Pretrained Reference Probe: BF16 Half-ULP Rounding on Pythia-14M
# -----------------------------------------------------------------------------


def _probe_pretrained_pythia_bf16(
    batch_size: int, seq_len: int, effective_depth: int, dev: torch.device, skip_pretrained: bool
) -> tuple[ModelResourceProfile | None, float, float]:
    """Profiles `EleutherAI/pythia-14m` in `BF16` and measures `BF16` vs `FP32` drift and sub-ULP erasure."""
    hf_fp32, hf_tok = load_hf_causal_lm("EleutherAI/pythia-14m", dev, skip=skip_pretrained)
    if hf_fp32 is None or hf_tok is None:
        return None, 0.0, 0.0

    hf_fp32.eval()
    hf_bf16 = copy.deepcopy(hf_fp32).to(torch.bfloat16).eval()
    paragraphs, _ = _fetch_wikitext_paragraphs(skip_hub=skip_pretrained, max_paragraphs=16)
    token_ids = hf_tok(" ".join(paragraphs[:8]), return_tensors="pt").input_ids.to(dev)
    needed_tokens = batch_size * seq_len
    if token_ids.size(1) < needed_tokens:
        token_ids = token_ids.repeat(1, (needed_tokens // max(1, token_ids.size(1))) + 2)
    bench_tokens = token_ids[0, :needed_tokens].view(batch_size, seq_len)

    hf_profile = profile_pretrained_inference(
        "EleutherAI/pythia-14m (HF BF16)", hf_bf16, lambda: hf_bf16(bench_tokens).logits,
        batch_size * seq_len, batch_size, 512, item_unit="tok",
    )
    with torch.no_grad():
        layer_deltas: list[tuple[torch.Tensor, torch.Tensor]] = []
        hook_handles = [
            layer.register_forward_hook(
                lambda _mod, inp, out: layer_deltas.append(
                    (inp[0].detach(), (out[0] if isinstance(out, tuple) else out).detach() - inp[0].detach())
                )
            )
            for layer in hf_bf16.gpt_neox.layers
        ]
        out_bf16 = hf_bf16(bench_tokens[:8], output_hidden_states=True).hidden_states[-1].float()
        for hook_handle in hook_handles:
            hook_handle.remove()
        out_fp32 = hf_fp32(bench_tokens[:8], output_hidden_states=True).hidden_states[-1].float()
        stream_drift = rel_l2_drift(out_fp32, out_bf16)

        erased_coords, nonzero_coords = 0, 0
        for h_in, raw_delta in layer_deltas[-3:]:
            depth_scaled_update = (raw_delta.float() / float(effective_depth)).to(torch.bfloat16)
            nonzero_mask = depth_scaled_update.abs() > 1e-6
            erased_coords += int((((h_in + depth_scaled_update) == h_in) & nonzero_mask).sum().item())
            nonzero_coords += int(nonzero_mask.sum().item())
        sub_ulp_pct = 100.0 * float(erased_coords) / float(max(1, nonzero_coords))

    hf_bf16.cpu()
    hf_fp32.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return hf_profile, sub_ulp_pct, stream_drift


# Zero-Confound Twin Highway Ablation: BF16 Stream vs FP32 Residual Carrier
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(
        argv, default_steps=60 if torch.cuda.is_available() else 50, min_steps=45
    )
    is_cuda = dev.type == "cuda"
    vocab_size, d_model = (512, 512) if is_cuda else (128, 128)
    n_heads, n_layers, d_ff = (8, 4, 1728) if is_cuda else (4, 2, 256)
    kv_rank, rot_dim = (128, 16) if is_cuda else (32, 8)
    loop_steps, jfb_steps = 8, 4
    effective_depth = n_layers * loop_steps
    seq_body, batch_size = (30, 32) if is_cuda else (14, 16)

    # 1. Pair real WikiText-2 spans with a 16-way prefix topic cue recalled at the end of the passage.
    n_pool = 192
    wiki_spans, wiki_source = load_real_wikitext_tokens(
        vocab_size=vocab_size, seq_len=seq_body, n_sequences=n_pool, dev=dev, skip_hub=args.skip_pretrained, reserve_low=17
    )
    topic_cues = (torch.arange(n_pool, device=dev, dtype=torch.long) % 16).unsqueeze(1)
    query_marker = torch.full((n_pool, 1), 16, dtype=torch.long, device=dev)
    full_sequences = torch.cat((topic_cues, wiki_spans, query_marker, topic_cues), dim=1)
    all_tokens, all_targets = full_sequences[:, :-1], full_sequences[:, 1:]
    seq_len = all_tokens.shape[1]
    train_tokens, train_targets = all_tokens[:160], all_targets[:160]
    val_tokens, val_targets = all_tokens[160:], all_targets[160:]

    def _sample_batch(step_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = (step_idx * batch_size) % (train_tokens.shape[0] - batch_size + 1)
        return train_tokens[start : start + batch_size], train_targets[start : start + batch_size]

    train_batches = pregenerate_batches(_sample_batch, n_steps)
    profiles: list[ModelResourceProfile] = []

    hf_profile, hf_sub_ulp_pct, hf_stream_drift = _probe_pretrained_pythia_bf16(
        batch_size, seq_len, effective_depth, dev, args.skip_pretrained
    )
    if hf_profile is not None:
        profiles.append(hf_profile)

    # 2. Train twin Conserver models sharing identical BF16 sublayer GEMMs and differing only in carrier dtype.
    cfg = ConserverConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
        kv_rank=kv_rank, rot_dim=rot_dim, loop_steps=loop_steps, jfb_steps=jfb_steps,
        spherical_anchor_alpha=0.0, isotropic_norm=False, tie_embeddings=False,
    )
    attn_gain, ffn_gain = (0.0011, 0.0006) if is_cuda else (0.0014, 0.0008)

    def _make_twin_step(model: Conserver):
        def _step(step_idx: int) -> torch.Tensor:
            batch_tokens, target_tokens = train_batches[step_idx % len(train_batches)]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(batch_tokens).float()
                lm_loss = F.cross_entropy(logits[:, :-2, 17:].reshape(-1, vocab_size - 17), (target_tokens[:, :-2] - 17).reshape(-1))
                return 0.25 * lm_loss + F.cross_entropy(logits[:, -1, :16], target_tokens[:, -1])

        return _step

    bf16_model = build_twin_highway_conserver(cfg, bf16_highway=True, attn_step_gain=attn_gain, ffn_step_gain=ffn_gain, dev=dev)
    opt_bf16 = ConserverOptimizer(
        [(name, param) for name, param in bf16_model.named_parameters() if param.requires_grad],
        lr_muon=0.05, lr_adam=4e-4, weight_decay=0.0, polar_steps=3,
    )
    bf16_prof = run_training_and_benchmark(
        "BF16 Residual Stream (Twin)", bf16_model, opt_bf16, _make_twin_step(bf16_model),
        lambda: bf16_model(val_tokens[:batch_size]), n_steps, batch_size * seq_len, batch_size * seq_len, batch_size, 512, item_unit="tok",
    )
    profiles.append(bf16_prof)

    fp32_model = build_twin_highway_conserver(cfg, bf16_highway=False, attn_step_gain=attn_gain, ffn_step_gain=ffn_gain, dev=dev)
    opt_fp32 = ConserverOptimizer(
        [(name, param) for name, param in fp32_model.named_parameters() if param.requires_grad],
        lr_muon=0.05, lr_adam=4e-4, weight_decay=0.0, polar_steps=3,
    )
    fp32_prof = run_training_and_benchmark(
        "Conserver (FP32 Carrier + BF16 GEMM)", fp32_model, opt_fp32, _make_twin_step(fp32_model),
        lambda: fp32_model(val_tokens[:batch_size]), n_steps, batch_size * seq_len, batch_size * seq_len, batch_size, 512, item_unit="tok",
    )
    profiles.append(fp32_prof)

    # 3. Measure sub-ULP coordinate extinction, 2-pass PI-Split orthogonality, and held-out topic recall.
    bf16_model.eval()
    fp32_model.eval()
    bf16_extinct, fp32_extinct, cos_b16_1p, cos_b16_2p, cos_f32_2p = measure_highway_extinction_and_orthogonality(
        fp32_model, val_tokens[:8]
    )
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        bf16_logits, fp32_logits = bf16_model(val_tokens).float(), fp32_model(val_tokens).float()
        bf16_stream_nll = float(F.cross_entropy(bf16_logits[:, -1, :16], val_targets[:, -1]).cpu())
        cons_nll = float(F.cross_entropy(fp32_logits[:, -1, :16], val_targets[:, -1]).cpu())
        bf16_stream_acc = float((bf16_logits[:, -1, :16].argmax(dim=-1) == val_targets[:, -1]).float().mean().cpu())
        cons_acc = float((fp32_logits[:, -1, :16].argmax(dim=-1) == val_targets[:, -1]).float().mean().cpu())

    orth_ratio = cos_b16_2p / max(1e-12, cos_f32_2p)
    print(
        format_demo_card(
            demo_num="12",
            title="FP32 Residual Carrier vs. BF16 Highway Stagnation",
            question="Why keep Section.values in FP32 along the residual highway when all heavy Q/K/V/O and FFN port projections execute in BF16?",
            setup=f"Zero-confound twin looped models (L={n_layers} x R={loop_steps} -> L_eff={effective_depth}, d={d_model}, {n_steps} steps on {wiki_source}) sharing identical BF16 port projections and FP32 master weights.",
            metrics=[
                (
                    f"Sub-ULP update extinction (L_eff={effective_depth})",
                    f"{hf_sub_ulp_pct:.1f}% erased (@ 1/{effective_depth} scale)" if hf_profile is not None else "-- (skipped)",
                    f"{bf16_extinct * 100:.1f}% erased (fl_BF16(h+u)==h)",
                    f"{fp32_extinct * 100:.1f}% erased (FP32 carrier)",
                    "0.0% sub-ULP erasure",
                ),
                (
                    "BF16 drift / PI-Split orthogonality err",
                    f"{hf_stream_drift:.4f} BF16/FP32 drift" if hf_profile is not None else "-- (skipped)",
                    f"{cos_b16_1p:.2e} (1p) / {cos_b16_2p:.2e} (2p BF16)",
                    f"{cos_f32_2p:.2e} (2p FP32, {orth_ratio:,.0f}x cleaner)",
                    "< 1e-6 radial leak",
                ),
                (
                    "Deep prefix-cue recall & NLL",
                    "-- (frozen, no cue head)" if hf_profile is not None else "-- (skipped)",
                    f"{bf16_stream_acc * 100:.1f}% acc | {bf16_stream_nll:.2f} NLL",
                    f"{cons_acc * 100:.1f}% acc | {cons_nll:.2f} NLL",
                    "Clean recall & low NLL",
                ),
                (
                    "Step latency & 512-tok state cache",
                    f"frozen | {hf_profile.kv_state_cache_kb:,.0f} KB cache" if hf_profile is not None else "-- (skipped)",
                    f"{bf16_prof.train_ms_per_step:.2f} ms | {bf16_prof.kv_state_cache_kb:,.0f} KB",
                    f"{fp32_prof.train_ms_per_step:.2f} ms | {fp32_prof.kv_state_cache_kb:,.0f} KB",
                    "No latency/cache penalty",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, L_eff={effective_depth} (L={n_layers}, R={loop_steps}, JFB={jfb_steps}), B={batch_size} T={seq_len}, cache @ T=512 BF16",
            headline=f"Sub-ULP erasure: {bf16_extinct * 100:.0f}% -> {fp32_extinct * 100:.1f}% | PI-Split err: {cos_b16_2p:.1e} -> {cos_f32_2p:.1e} | Recall: {bf16_stream_acc * 100:.1f}% -> {cons_acc * 100:.1f}%",
        )
    )
    assert fp32_prof.params == bf16_prof.params and fp32_prof.kv_state_cache_kb == bf16_prof.kv_state_cache_kb
    assert bf16_extinct > 0.50 and fp32_extinct == 0.0
    assert cos_b16_1p > 5e-3 and cos_b16_2p > 1e-4 and cos_f32_2p < 1e-6 and orth_ratio > 1000.0
    assert cons_nll < bf16_stream_nll and cons_acc > bf16_stream_acc + 0.25


if __name__ == "__main__":
    main()
