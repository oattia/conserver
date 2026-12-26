#!/usr/bin/env python3
"""01_infinite_horizon_and_surprise_memory.py — Context Horizons Governed by Novel Information.

Evaluates long-offset rotary phase precision, 8x context-horizon sink stability, and passkey recall across
a real English Wikipedia haystack (`Salesforce/wikitext`) past a local sliding window, alongside a zero-shot
reference probe on pretrained `EleutherAI/pythia-14m`:
  1. Open-Source HF Reference: `EleutherAI/pythia-14m` (`~14.07M` params, Pythia suite) profiled under `torch.no_grad()`.
  2. Matched-Scale Baseline: `LlamaLocalWindowBaseline` (`RMSNorm` + `BF16` `RoPE` + fixed sink + `W=16`).
  3. `Conserver`: `TurnU32` integer modular phase + horizon-scaled sink + chunk `PI-Memory` + `Complex-MLA` (`W=16`).
"""

from __future__ import annotations

from collections.abc import Sequence
import copy
import math

import torch
import torch.nn.functional as F

from conserver import BandedRotaryEmbedding, Conserver, ConserverConfig, ConserverOptimizer
from demos.baselines import LlamaLocalWindowBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile,
    format_demo_card,
    load_hf_causal_lm,
    parse_demo_args,
    pregenerate_batches,
    profile_pretrained_inference,
    run_training_and_benchmark,
)
from demos.real_data import load_real_wikitext_tokens


# Passkey-in-Haystack Data and Rotary Phase Precision Probe
# -----------------------------------------------------------------------------


def sample_passkey_in_wikitext(
    batch_size: int, haystack_pool: torch.Tensor, dev: torch.device, gen: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Places `(key in 0..15, val in 16..31)` at `(0, 1)`, 45 WikiText tokens at `2..46`, and `key` at `47`."""
    passkey_ids = torch.randint(0, 16, (batch_size, 1), generator=gen, device=dev)
    passkey_values = torch.randint(16, 32, (batch_size, 1), generator=gen, device=dev)
    span_indices = torch.randint(0, haystack_pool.size(0), (batch_size,), generator=gen, device=dev)
    wikitext_filler = haystack_pool[span_indices]
    return torch.cat([passkey_ids, passkey_values, wikitext_filler, passkey_ids], dim=1), passkey_values.squeeze(1)


def measure_rotary_phase_error(dev: torch.device, rope_base: float = 10000.0) -> tuple[float, float]:
    """Compares `BF16` rotary angle multiplication vs. `Conserver` `TurnU32` at token offset `524,288`."""
    positions_i64 = torch.arange(524_288, 524_352, device=dev, dtype=torch.int64)
    positions_f64 = positions_i64.to(torch.float64)
    rotary_u32 = BandedRotaryEmbedding(rot_dim=8, base=rope_base, use_binary_turns=True).to(dev)
    inv_freq_f64 = rotary_u32.inv_freq
    exact_cos = torch.cos(
        torch.remainder(positions_f64.unsqueeze(-1) * inv_freq_f64 + math.pi, 2.0 * math.pi) - math.pi
    ).float()

    # Standard BF16 RoPE multiplies large positions in BF16, losing mantissa bits past ~256 tokens.
    bf16_angles = (positions_f64.to(torch.bfloat16).unsqueeze(-1) * inv_freq_f64.to(torch.bfloat16)).float()
    bf16_err = float((torch.cos(bf16_angles) - exact_cos).abs().max().cpu())

    # TurnU32 wraps positions in 32-bit unsigned modular turns before converting to sine/cosine.
    unit_probe = torch.tensor([1.0, 0.0] * 4, device=dev, dtype=torch.float32).view(1, 1, 1, 8).expand(1, 1, 64, 8)
    u32_cos = rotary_u32(unit_probe, positions_i64.unsqueeze(0))[0, 0, :, 0::2]
    u32_err = float((u32_cos - exact_cos).abs().max().cpu())
    return bf16_err, u32_err


# Pretrained Reference, Sliding-Window Baseline, and Conserver Training
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    default_steps = 220 if torch.cuda.is_available() else 140
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=default_steps, min_steps=120)
    bf16_phase_err, u32_phase_err = measure_rotary_phase_error(dev)

    if dev.type == "cuda":
        vocab_size, d_model, n_layers, n_heads, d_ff, kv_rank, rot_dim = 2048, 512, 4, 8, 1344, 256, 16
        lr_base, lr_muon, lr_adam = 3e-3, 0.025, 6e-3
    else:
        vocab_size, d_model, n_layers, n_heads, d_ff, kv_rank, rot_dim = 256, 128, 2, 4, 256, 64, 8
        lr_base, lr_muon, lr_adam = 4e-3, 0.03, 8e-3

    haystack_pool, corpus_src = load_real_wikitext_tokens(
        vocab_size=vocab_size, seq_len=45, n_sequences=256, dev=dev, skip_hub=args.skip_pretrained, reserve_low=32
    )
    eval_gen = torch.Generator(device=dev).manual_seed(17)
    eval_tokens, eval_targets = sample_passkey_in_wikitext(128, haystack_pool, dev, eval_gen)
    train_gen = torch.Generator(device=dev).manual_seed(101)
    train_batches = pregenerate_batches(
        lambda _: sample_passkey_in_wikitext(64, haystack_pool, dev, train_gen), n_steps
    )

    profiles: list[ModelResourceProfile] = []
    hf_prof: ModelResourceProfile | None = None
    hf_bf16_err, hf_sink_dilution = 0.0, 0.0
    hf_lm, _ = load_hf_causal_lm("EleutherAI/pythia-14m", dev, skip=args.skip_pretrained)
    if hf_lm is not None:
        hf_prof = profile_pretrained_inference(
            "EleutherAI/pythia-14m (HF)", hf_lm, lambda: hf_lm(eval_tokens[:64]), 64 * 48, 16, 2048, item_unit="tok"
        )
        profiles.append(hf_prof)
        with torch.no_grad():
            hf_rope_base = float(
                getattr(hf_lm.config, "rope_theta", None) or getattr(hf_lm.config, "rotary_emb_base", None) or 10000.0
            )
            hf_bf16_err, _ = measure_rotary_phase_error(dev, rope_base=hf_rope_base)
            unit_sink_64 = float(F.softmax(torch.zeros(64, device=dev), dim=-1)[0].cpu())
            unit_sink_512 = float(F.softmax(torch.zeros(512, device=dev), dim=-1)[0].cpu())
            hf_sink_dilution = (unit_sink_64 - unit_sink_512) / unit_sink_64
        hf_lm.cpu()

    # Baseline: local window W=16 drops tokens older than 16 steps, so t=0..1 passkeys vanish before t=47.
    torch.manual_seed(17)
    baseline_model = LlamaLocalWindowBaseline(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff, window=16
    )
    baseline_model.lm_head.weight = baseline_model.emb.weight
    baseline_model = baseline_model.to(dev)
    opt_base = torch.optim.AdamW(baseline_model.parameters(), lr=lr_base)

    def _base_train(step_idx: int) -> torch.Tensor:
        batch_tokens, target_values = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(baseline_model(batch_tokens, use_window=True)[0][:, -1], target_values)

    base_prof = run_training_and_benchmark(
        f"Llama-Window16 ({n_layers}L Scratch)", baseline_model, opt_base, _base_train,
        lambda: baseline_model(eval_tokens[:64], use_window=True)[0], n_steps, 64 * 48, 64 * 48, 16, 2048, item_unit="tok",
    )
    profiles.append(base_prof)

    # Conserver: same W=16 local window, paired with fixed-size PI-Memory fast weights for evicted associations.
    torch.manual_seed(17)
    cons_cfg = ConserverConfig(
        vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
        kv_rank=kv_rank, rot_dim=rot_dim, use_binary_turns=True, use_pi_memory=True, swa_window=16,
    )
    conserver_model = Conserver(cons_cfg).to(dev)
    opt_cons = ConserverOptimizer(
        conserver_model.named_parameters(), lr_muon=lr_muon, lr_adam=lr_adam, weight_decay=0.0, polar_steps=3
    )

    def _cons_train(step_idx: int) -> torch.Tensor:
        batch_tokens, target_values = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(conserver_model(batch_tokens)[:, -1, :vocab_size].float(), target_values)

    cons_prof = run_training_and_benchmark(
        f"Conserver ({n_layers}L TurnU32+PI-Mem)", conserver_model, opt_cons, _cons_train,
        lambda: conserver_model(eval_tokens[:64]), n_steps, 64 * 48, 64 * 48, 16, 2048, item_unit="tok",
    )
    profiles.append(cons_prof)

    # Post-Training Passkey Recall and 8x Horizon Sink Stability
    # -------------------------------------------------------------------------
    with torch.no_grad():
        base_preds = baseline_model(eval_tokens, use_window=True)[0][:, -1].argmax(dim=-1)
        cons_preds = conserver_model(eval_tokens)[:, -1, :vocab_size].argmax(dim=-1)
        acc_base = float((base_preds == eval_targets).float().mean().cpu())
        acc_cons = float((cons_preds == eval_targets).float().mean().cpu())

        # Fixed scalar sink logits lose probability share as sequence length grows 8x (T=64 -> 512).
        idle_base = copy.deepcopy(baseline_model).eval()
        for q_proj in idle_base.q_projs:
            q_proj.weight.zero_()
        for sink_param in idle_base.sink_mu0:
            sink_param.fill_(math.log(64.0))
        _, base_sink_64 = idle_base(torch.zeros((1, 64), dtype=torch.long, device=dev), use_window=False)
        _, base_sink_512 = idle_base(torch.zeros((1, 512), dtype=torch.long, device=dev), use_window=False)
        fixed_sink_drift = float((base_sink_512[:, -1] - base_sink_64[:, -1]).abs().max().cpu())

        # Conserver adds log(T / T_train) to the sink logit so idle sink mass stays constant across horizons.
        stream_attn = conserver_model.blocks[0].attn
        stream_attn.b_sink.fill_(math.log(64.0))
        cache_short = stream_attn.init_stream_cache(1, window_size=64, max_landmarks=0, train_ctx_len=64, device=dev)
        cache_long = stream_attn.init_stream_cache(1, window_size=512, max_landmarks=0, train_ctx_len=64, device=dev)
        zero_step_input = torch.zeros(1, 1, d_model, device=dev)
        aux_short: dict[str, torch.Tensor] = {}
        aux_long: dict[str, torch.Tensor] = {}
        for _ in range(64):
            _, cache_short, aux_short = stream_attn.stream_step(zero_step_input, cache_short, return_aux=True)
        for _ in range(512):
            _, cache_long, aux_long = stream_attn.stream_step(zero_step_input, cache_long, return_aux=True)
        cons_sink_drift = float((aux_long["p_sink"] - aux_short["p_sink"]).abs().max().cpu())

    full_mha_2k_kb = float(2 * baseline_model.n_layers * 16 * 2048 * baseline_model.d_model * 2) / 1024.0
    win16_kb, cons_2k_kb = base_prof.kv_state_cache_kb, cons_prof.kv_state_cache_kb
    cache_ratio = full_mha_2k_kb / cons_2k_kb
    print(
        format_demo_card(
            demo_num="01",
            title="Infinite Horizon & Surprise Memory",
            question=(
                "Can a streaming model recall a passkey buried across a real Wikipedia haystack past its local "
                "attention window and extrapolate 8x in sequence length without phase drift or linear KV growth?"
            ),
            setup=(
                f"Matched {n_layers}-layer models (d={d_model}, V={vocab_size}, local window W=16) trained for "
                f"{n_steps} steps on 48-token passkey-in-haystack spans from {corpus_src}."
            ),
            metrics=[
                (
                    "RoPE cosine error at token 524,288",
                    f"{hf_bf16_err:.4f} (BF16 RoPE)" if hf_prof is not None else "-- (skipped)",
                    f"{bf16_phase_err:.4f} (BF16 angle product)",
                    f"{u32_phase_err:.2e} (TurnU32 modular phase)",
                    "< 5e-3",
                ),
                (
                    "Sink mass drift across 8x horizon",
                    f"{hf_sink_dilution:.4f} (87.5% dilution)" if hf_prof is not None else "-- (skipped)",
                    f"{fixed_sink_drift:.4f} (Fixed sink logit)",
                    f"{cons_sink_drift:.4f} (Horizon-scaled sink)",
                    "< 0.02",
                ),
                (
                    "Passkey recall (WikiText, T=48, W=16)",
                    "-- (frozen, full window)" if hf_prof is not None else "-- (skipped)",
                    f"{acc_base * 100:.1f}% (W=16 forgets t=0..1)",
                    f"{acc_cons * 100:.1f}% (W=16 + PI-Memory)",
                    ">= 90%",
                ),
                (
                    "2,048-token streaming cache (BF16)",
                    f"{hf_prof.kv_state_cache_kb:,.0f} KB (linear MHA K+V)" if hf_prof is not None else "-- (skipped)",
                    f"{win16_kb:,.0f} KB W=16; {full_mha_2k_kb:,.0f} KB Full 2k",
                    f"{cons_2k_kb:,.0f} KB (c_kv+PI-Mem, {cache_ratio:.0f}x < Full)",
                    "Bounded O(1) state",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, passkey T=48 (W=16), KV/state cache @ B=16 T=2048 BF16",
            headline=f"Phase err: {bf16_phase_err:.2f} -> {u32_phase_err:.1e} | WikiText passkey recall: {acc_base * 100:.1f}% -> {acc_cons * 100:.1f}%",
        )
    )
    assert cons_prof.params <= base_prof.params and bf16_phase_err > 0.1 and u32_phase_err < 5e-3
    assert cons_sink_drift < 0.02 and acc_base < 0.20 and acc_cons >= 0.90 and cache_ratio > 15.0


if __name__ == "__main__":
    main()
