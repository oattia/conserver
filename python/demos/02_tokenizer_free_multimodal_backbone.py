#!/usr/bin/env python3
"""02_tokenizer_free_multimodal_backbone.py — Shared Backbone Across Bytes, Vision Quadtrees, & SQL Tables.

Evaluates 2x2 natural-image patch-subdivision consistency (`huggingface/cats-image`), causal raw UTF-8
next-byte modeling (`Salesforce/wikitext` + multilingual scientific text), and SQL NULL row masking
(`stanford-star/relbench-v1` Formula 1 records) across matched-scale models alongside `facebook/dinov2-small`:
  1. Open-Source HF Reference: `facebook/dinov2-small` (`~22.06M` params, Meta AI) profiled under `torch.no_grad()`.
  2. Matched-Scale Baseline: `UniformTokenSequenceBaseline` (unit-weight patches, 4-byte pools, zero-imputed NULLs).
  3. `Conserver`: Single shared backbone ingesting raw UTF-8 bytes, adaptive vision quadtrees, and NULL-masked SQL rows.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    ByteSpanIngress, Conserver, ConserverConfig, ConserverOptimizer,
    ImageQuadtreeIngress, RelationalTableIngress, Section, pullback_utf8_spans,
)
from demos.baselines import UniformTokenSequenceBaseline
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, load_hf_backbone, make_amp_ce_step,
    parse_demo_args, pregenerate_batches, profile_pretrained_inference, rel_l2_drift, run_training_and_benchmark,
)
from demos.real_data import (
    load_real_multilingual_utf8_bytes, load_real_natural_images, load_real_relbench_sql_table,
)

_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


# Shared Multimodal Wrapper (Bytes, Vision Quadtrees, and SQL Rows)
# -----------------------------------------------------------------------------


def _normalize_rgb(images: torch.Tensor) -> torch.Tensor:
    mean = images.new_tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(_IMAGENET_STD).view(1, 3, 1, 1)
    return (images - mean) / std


class SharedMultimodalConserver(nn.Module):
    """Pairs one shared `Conserver` backbone with UTF-8 byte, vision quadtree, and SQL table ingresses."""

    def __init__(self, cfg: ConserverConfig) -> None:
        super().__init__()
        self.backbone = Conserver(cfg)
        self.byte_ingress = ByteSpanIngress(cfg.d_model, max_span=4)
        self.vis_ingress = ImageQuadtreeIngress(cfg.d_model, in_channels=3, patch_size=4)
        self.sql_ingress = RelationalTableIngress(num_columns=4, num_categories=64, d_model=cfg.d_model)
        assert self.backbone.token_ingress is not None
        self.backbone.token_ingress.embed.weight = self.byte_ingress.byte_embed.weight

    def forward_bytes(self, byte_ids: torch.Tensor) -> torch.Tensor:
        batch_size, n_bytes = byte_ids.shape
        byte_positions = torch.arange(n_bytes, device=byte_ids.device).unsqueeze(0).expand(batch_size, -1)
        offset_ids = byte_positions % self.byte_ingress.offset_embed.num_embeddings
        fine_byte_values = (
            self.byte_ingress.byte_embed(byte_ids.clamp(0, 255)) + self.byte_ingress.offset_embed(offset_ids)
        ) * math.sqrt(float(self.backbone.cfg.d_model))
        coarse_section, span_map = self.byte_ingress(byte_ids)
        encoded_spans = self.backbone.encode_section(coarse_section, is_causal=True)
        pulled_bytes = pullback_utf8_spans(encoded_spans, span_map, fine_values=fine_byte_values, is_causal=True)
        assert self.backbone.lm_head is not None
        return self.backbone.lm_head(self.backbone.out_norm(pulled_bytes))


# Training and Multimodal Consistency Probes
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    default_steps = 45 if torch.cuda.is_available() else 35
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=default_steps, min_steps=25)

    if dev.type == "cuda":
        d_model, n_heads, n_layers, d_ff_cons, kv_rank = 544, 8, 6, 1512, 272
        lr_base, lr_muon, lr_adam = 1e-3, 0.02, 5e-3
    else:
        d_model, n_heads, n_layers, d_ff_cons, kv_rank = 128, 4, 1, 256, 32
        lr_base, lr_muon, lr_adam = 4e-3, 0.025, 8e-3

    utf8_spans, utf8_src = load_real_multilingual_utf8_bytes(33, 256, dev=dev, skip_hub=args.skip_pretrained)
    vis_crops_56, _, img_src = load_real_natural_images(16, (56, 56), dev=dev, skip_hub=args.skip_pretrained)
    sql_cells, sql_valid, sql_src = load_real_relbench_sql_table(dev=dev, skip_hub=args.skip_pretrained)

    vis_56_norm = _normalize_rgb(vis_crops_56)
    vis_16_norm = F.interpolate(vis_56_norm, size=(16, 16), mode="area")
    vis_patches_eval = vis_16_norm.unfold(2, 4, 4).unfold(3, 4, 4).permute(0, 2, 3, 1, 4, 5).reshape(16, 16, 48)

    byte_eval_inputs, byte_eval_targets = utf8_spans[:32, :-1], utf8_spans[:32, 1:]
    train_pool = utf8_spans[32:]
    train_gen = torch.Generator(device=dev).manual_seed(102)

    def _sample_byte_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sampled_spans = train_pool[torch.randint(0, train_pool.size(0), (16,), generator=train_gen, device=dev)]
        return sampled_spans[:, :-1], sampled_spans[:, 1:]

    train_batches = pregenerate_batches(_sample_byte_batch, n_steps)

    profiles: list[ModelResourceProfile] = []
    dino_prof: ModelResourceProfile | None = None
    dinov2_res_drift = 0.0
    dinov2, _ = load_hf_backbone("facebook/dinov2-small", dev, skip=args.skip_pretrained)
    if dinov2 is not None:
        dino_prof = profile_pretrained_inference(
            "facebook/dinov2-small (HF)", dinov2,
            lambda: dinov2(pixel_values=vis_56_norm, interpolate_pos_encoding=True), 16 * 16, 16, 256, item_unit="cells",
        )
        profiles.append(dino_prof)
        with torch.no_grad():
            crops_56 = vis_56_norm[:4]
            crops_112 = F.interpolate(crops_56, size=(112, 112), mode="area")
            feat_56 = dinov2(pixel_values=crops_56, interpolate_pos_encoding=True).last_hidden_state[:, 1:].mean(1)
            feat_112 = dinov2(pixel_values=crops_112, interpolate_pos_encoding=True).last_hidden_state[:, 1:].mean(1)
            dinov2_res_drift = rel_l2_drift(feat_56, feat_112)
        dinov2.cpu()

    torch.manual_seed(22)
    baseline_mm = UniformTokenSequenceBaseline(
        d_model=d_model, n_heads=n_heads, n_layers=n_layers, patch_dim=48, table_dim=12, vocab_size=256
    ).to(dev)
    opt_base = torch.optim.AdamW(baseline_mm.parameters(), lr=lr_base)
    base_step = make_amp_ce_step(baseline_mm.forward_bytes, train_batches, vocab_size=256, use_amp=use_amp)
    base_prof = run_training_and_benchmark(
        f"Uniform-Seq Baseline ({n_layers}L)", baseline_mm, opt_base, base_step,
        lambda: baseline_mm.forward_patches(vis_patches_eval), n_steps, 16 * 32, 16 * 16, 16, 256, item_unit="cells",
    )
    profiles.append(base_prof)

    torch.manual_seed(22)
    cons_cfg = ConserverConfig(
        vocab_size=256, d_model=d_model, n_heads=n_heads, n_layers=n_layers,
        d_ff=d_ff_cons, kv_rank=kv_rank, rot_dim=0, tie_embeddings=False,
    )
    conserver_mm = SharedMultimodalConserver(cons_cfg).to(dev)
    opt_cons = ConserverOptimizer(conserver_mm.named_parameters(), lr_muon=lr_muon, lr_adam=lr_adam, polar_steps=3)
    cons_step = make_amp_ce_step(conserver_mm.forward_bytes, train_batches, vocab_size=256, use_amp=use_amp)
    cons_prof = run_training_and_benchmark(
        f"Conserver Shared-Backbone ({n_layers}L)", conserver_mm, opt_cons, cons_step,
        lambda: conserver_mm.backbone.encode_section(conserver_mm.vis_ingress(vis_16_norm), is_causal=False),
        n_steps, 16 * 32, 16 * 16, 16, 256, item_unit="cells",
    )
    profiles.append(cons_prof)

    with torch.no_grad():
        # Probe 1: Splitting 4 patches into 2x2 sub-patches inflates unweighted attention 4x,
        # whereas subtracting log(4) from log_vol preserves each region's total area weight.
        sample_crops, sample_patches = vis_16_norm[:4], vis_patches_eval[:4]
        detail_order = sample_patches.var(dim=-1).argsort(dim=1, descending=True)
        ordered_patches = torch.gather(sample_patches, 1, detail_order.unsqueeze(-1).expand(-1, -1, 48))
        split_patches = torch.cat([ordered_patches[:, :4].repeat_interleave(4, dim=1), ordered_patches[:, 4:]], dim=1)
        base_sub_drift = rel_l2_drift(baseline_mm.forward_patches(ordered_patches), baseline_mm.forward_patches(split_patches))

        raw_vis_sec = conserver_mm.vis_ingress(sample_crops)
        ordered_values = torch.gather(raw_vis_sec.values, 1, detail_order.unsqueeze(-1).expand(-1, -1, d_model))
        ordered_coords = torch.gather(raw_vis_sec.coords, 1, detail_order.unsqueeze(-1).expand(-1, -1, raw_vis_sec.coords.size(-1)))
        ordered_log_vol = torch.gather(raw_vis_sec.log_vol, 1, detail_order)
        coarse_section = Section(
            values=ordered_values, coords=ordered_coords, log_vol=ordered_log_vol,
            valid_mask=torch.ones((4, 16), dtype=torch.bool, device=dev),
        )
        split_section = Section(
            values=torch.cat([ordered_values[:, :4].repeat_interleave(4, dim=1), ordered_values[:, 4:]], dim=1),
            coords=torch.cat([ordered_coords[:, :4].repeat_interleave(4, dim=1), ordered_coords[:, 4:]], dim=1),
            log_vol=torch.cat([ordered_log_vol[:, :4].repeat_interleave(4, dim=1) - math.log(4.0), ordered_log_vol[:, 4:]], dim=1),
            valid_mask=torch.ones((4, 28), dtype=torch.bool, device=dev),
        )
        coarse_pooled = conserver_mm.backbone.encode_section(coarse_section, is_causal=False).integrate(normalize=True)
        split_pooled = conserver_mm.backbone.encode_section(split_section, is_causal=False).integrate(normalize=True)
        cons_sub_drift = rel_l2_drift(coarse_pooled, split_pooled)

        # Probe 2: Fixed 4-byte pooling leaks future bytes 14..15 backward into byte 12..13;
        # delimiter-aligned spans with causal pullback keep predictions before byte 14 unchanged.
        base_byte_logits = baseline_mm.forward_bytes(byte_eval_inputs).float()
        cons_byte_logits = conserver_mm.forward_bytes(byte_eval_inputs).float()
        exit_targets = byte_eval_targets[:, 3::4].reshape(-1)
        base_bpb = float(F.cross_entropy(base_byte_logits[:, 3::4].reshape(-1, 256), exit_targets).cpu()) / math.log(2.0)
        cons_bpb = float(F.cross_entropy(cons_byte_logits[:, 3::4].reshape(-1, 256), exit_targets).cpu()) / math.log(2.0)

        bytes_before_edit = byte_eval_inputs[:4].clone()
        bytes_before_edit[:, 13] = 32
        bytes_after_edit = bytes_before_edit.clone()
        bytes_after_edit[:, 14:] = ((bytes_after_edit[:, 14:] + 29) % 94) + 33
        base_diff = baseline_mm.forward_bytes(bytes_before_edit)[:, :14] - baseline_mm.forward_bytes(bytes_after_edit)[:, :14]
        cons_diff = conserver_mm.forward_bytes(bytes_before_edit)[:, :14] - conserver_mm.forward_bytes(bytes_after_edit)[:, :14]
        base_byte_leak, cons_byte_leak = float(base_diff.abs().max().cpu()), float(cons_diff.abs().max().cpu())

        # Probe 3: Zero-imputed SQL NULL rows still attend as placeholder tokens; valid_mask excludes them cleanly.
        valid_row_indices = torch.nonzero(sql_valid[0], as_tuple=False).squeeze(-1)
        valid_only_mask = torch.ones((1, valid_row_indices.numel()), dtype=torch.bool, device=dev)
        normed_cells = (sql_cells.float() / 31.0) - 1.0
        sql_features = torch.cat([normed_cells, torch.sin(math.pi * normed_cells), torch.cos(math.pi * normed_cells)], -1)
        base_with_nulls = baseline_mm.forward_table(sql_features[0:1], sql_valid[0:1])[0, valid_row_indices]
        base_without_nulls = baseline_mm.forward_table(sql_features[0:1, valid_row_indices], valid_only_mask)[0]
        base_null_leak = float((base_with_nulls - base_without_nulls).abs().max().cpu())

        sql_sec_full = conserver_mm.sql_ingress(sql_cells[0:1], valid_mask=sql_valid[0:1])
        sql_sec_valid_only = conserver_mm.sql_ingress(sql_cells[0:1, valid_row_indices], valid_mask=valid_only_mask)
        cons_with_nulls = conserver_mm.backbone.encode_section(sql_sec_full, is_causal=False).values[0, valid_row_indices]
        cons_without_nulls = conserver_mm.backbone.encode_section(sql_sec_valid_only, is_causal=False).values[0]
        cons_null_leak = float((cons_with_nulls - cons_without_nulls).abs().max().cpu())

    print(
        format_demo_card(
            demo_num="02",
            title="Tokenizer-Free Multimodal Backbone",
            question=(
                "Can one shared backbone model raw multilingual UTF-8 bytes causally while processing natural-image "
                "quadtrees and missing-value SQL tables without resolution drift, future-byte leak, or NULL bias?"
            ),
            setup=(
                f"Matched {n_layers}-layer multimodal backbones (d={d_model}, {n_heads} heads, V=256) trained for "
                f"{n_steps} steps on next-byte UTF-8 ({utf8_src}) and probed on {img_src} and {sql_src}."
            ),
            metrics=[
                (
                    "Natural image 2x2 quadtree split drift",
                    f"{dinov2_res_drift:.4f} (56->112px ViT)" if dino_prof is not None else "-- (skipped)",
                    f"{base_sub_drift:.4f} (Unit-weight patches)",
                    f"{cons_sub_drift:.2e} (Area +log dOmega)",
                    "< 1e-4",
                ),
                (
                    "Future-byte leak across UTF-8 delimiter",
                    "-- (vision-only ViT)" if dino_prof is not None else "-- (skipped)",
                    f"{base_byte_leak:.4f} (Fixed 4-byte mean pool)",
                    f"{cons_byte_leak:.2e} (Causal span pullback)",
                    "< 1e-5",
                ),
                (
                    "Held-out causal UTF-8 bits/byte",
                    "-- (vision-only ViT)" if dino_prof is not None else "-- (skipped)",
                    f"{base_bpb:.2f} bpb (4-byte chunk exit)",
                    f"{cons_bpb:.2f} bpb (Byte-causal pullback)",
                    "< Baseline",
                ),
                (
                    "SQL valid-row drift w/ NULLs omitted",
                    "-- (vision-only ViT)" if dino_prof is not None else "-- (skipped)",
                    f"{base_null_leak:.4f} (Zero-imputed NULLs)",
                    f"{cons_null_leak:.2e} (Exact valid_mask)",
                    "< 1e-5",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, shared multimodal ingress, KV/state cache @ B=16 N=256 BF16",
            headline=f"COCO 2x2 split drift: {base_sub_drift:.2f} -> {cons_sub_drift:.1e} | UTF-8 leak: {cons_byte_leak:.1e} ({cons_bpb:.2f} bpb) | SQL NULL leak: {cons_null_leak:.1e}",
        )
    )
    assert cons_prof.params <= base_prof.params and base_sub_drift > 0.02 and cons_sub_drift < 1e-4
    assert base_byte_leak > 0.05 and cons_byte_leak < 1e-5 and cons_bpb < base_bpb
    assert base_null_leak > 0.02 and cons_null_leak < 1e-5


if __name__ == "__main__":
    main()
