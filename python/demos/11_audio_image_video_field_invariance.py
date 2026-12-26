#!/usr/bin/env python3
"""11_audio_image_video_field_invariance.py — Audio, Image Quadtree, & Video Tubelet Field Invariance.

Evaluates continuous physical-measure invariance across audio, images, and video in two settings:
  1. Matched-Scale Control: `UniformFieldBaseline` (standard MHA encoder weighting every token equally) vs
     `MultimodalFieldConserver` (one shared `Conserver` backbone weighting cells by physical duration `+log(dt)`,
     patch area `+log(dy * dx)`, and tubelet volume `+log(dt * dy * dx)` with stationary-cell coalescing).
  2. Pretrained Open-Source Reference Checks: `ntu-spml/distilhubert`, `facebook/dinov2-small`, and
     `MCG-NJU/videomae-base` probed across resampled speech rates, image subdivisions, and video frame rates.
"""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import (
    AudioFieldIngress, Conserver, ConserverConfig, ConserverOptimizer,
    ImageQuadtreeIngress, Section, VideoTubeletIngress,
)
from demos.baselines import UniformFieldBaseline, extract_aud_cells, extract_img_cells, extract_vid_cells
from demos.benchmark_metrics import (
    ModelResourceProfile, format_demo_card, hf_or_skip, load_hf_backbone, parse_demo_args,
    pregenerate_batches, profile_pretrained_inference, rel_l2_drift, run_training_and_benchmark,
)
from demos.real_data import load_real_librispeech_audio, load_real_natural_images


# Shared Multimodal Conserver Backbone & Real Media Batch Synthesis
# -----------------------------------------------------------------------------


class MultimodalFieldConserver(nn.Module):
    """Single shared `Conserver` backbone serving continuous audio, 2D image, and 3D video ingresses."""

    def __init__(self, cfg: ConserverConfig, num_classes: int = 8) -> None:
        super().__init__()
        self.backbone = Conserver(cfg)
        self.audio_ingress = AudioFieldIngress(d_model=cfg.d_model, in_channels=1, canonical_frame_bins=32, hop_duration_sec=0.010)
        self.image_ingress = ImageQuadtreeIngress(d_model=cfg.d_model, in_channels=3, patch_size=4, canonical_subpatch=2)
        self.video_ingress = VideoTubeletIngress(d_model=cfg.d_model, in_channels=3, tubelet_t=2, patch_size=4, canonical_sub=(1, 2, 2))
        self.classifier = nn.Linear(cfg.d_model, num_classes, bias=False)

    def encode_section(self, sec: Section) -> torch.Tensor:
        zero_coords = torch.zeros(sec.values.shape[0], sec.values.shape[1], device=sec.values.device)
        encoded = self.backbone.encode_section(Section(sec.values, zero_coords, sec.log_vol, sec.valid_mask), is_causal=False)
        return self.backbone.out_norm(encoded.integrate(normalize=True))

    def classify_section(self, sec: Section) -> torch.Tensor:
        return self.classifier(self.encode_section(sec))


def _build_panning_scene_video(scene_128: torch.Tensor, num_frames: int = 8) -> torch.Tensor:
    """Creates a `(1, T, 3, 64, 64)` clip with a calm upper sky band and a panning foreground subject."""
    base_64 = F.interpolate(scene_128, size=(64, 64), mode="area").squeeze(0)
    axis = torch.linspace(0.0, 1.0, 64, device=scene_128.device)
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
    calm_band = (grid_y < 0.35).to(torch.float32).unsqueeze(0)
    background = calm_band * torch.tensor([0.54, 0.73, 0.92], device=scene_128.device).view(3, 1, 1) + (1.0 - calm_band) * base_64
    frames = []
    for frame_idx in range(num_frames):
        center_x = 0.22 + 0.56 * (float(frame_idx) / float(max(1, num_frames - 1)))
        moving_orb = torch.exp(-90.0 * ((grid_x - center_x).pow(2) + (grid_y - 0.72).pow(2))).unsqueeze(0)
        frames.append((background * (1.0 - 0.6 * moving_orb) + 0.85 * moving_orb).clamp(0.0, 1.0))
    return torch.stack(frames, dim=0).unsqueeze(0)


def _make_multimodal_batch(
    batch_size: int, aud_pool: torch.Tensor, img_pool: torch.Tensor, dev: torch.device, step: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds 8-class `(audio, image, video, label)` tuples combining real speech/photos with calm pauses/sky."""
    gen = torch.Generator(device=dev).manual_seed(1000 + step)
    labels = torch.randint(0, 8, (batch_size,), generator=gen, device=dev)
    phase = (labels.to(torch.float32) / 8.0) * (2.0 * math.pi)
    base_aud = aud_pool.index_select(0, torch.randint(0, aud_pool.shape[0], (batch_size,), generator=gen, device=dev))
    t_aud = torch.linspace(0.0, 0.32, base_aud.shape[-1], device=dev).view(1, 1, -1)
    audio = torch.sigmoid(45.0 * (0.22 - t_aud)) * (0.55 * base_aud + 0.45 * torch.sin(2.0 * math.pi * 110.0 * t_aud + phase.view(batch_size, 1, 1)))

    base_img = img_pool.index_select(0, torch.randint(0, img_pool.shape[0], (batch_size,), generator=gen, device=dev))
    grid_y, grid_x = torch.meshgrid(torch.linspace(0.0, 1.0, 32, device=dev), torch.linspace(0.0, 1.0, 32, device=dev), indexing="ij")
    angle = phase.view(batch_size, 1, 1)
    carrier_2d = torch.cos(angle) * grid_x.unsqueeze(0) + torch.sin(angle) * grid_y.unsqueeze(0)
    fg_mask_2d = (grid_y >= 0.35).to(torch.float32).view(1, 1, 32, 32)
    wave_2d = torch.stack(
        (torch.sin(2.0 * math.pi * carrier_2d), torch.cos(2.0 * math.pi * carrier_2d), 0.5 * (grid_x - grid_y).unsqueeze(0).expand(batch_size, -1, -1)),
        dim=1,
    )
    sky_rgb = torch.tensor([0.55, 0.74, 0.92], device=dev).view(1, 3, 1, 1)
    image = fg_mask_2d * (0.45 * base_img + 0.55 * wave_2d) + (1.0 - fg_mask_2d) * sky_rgb

    base_vid = F.interpolate(base_img, size=(16, 16), mode="area").unsqueeze(2)
    vid_y, vid_x = torch.meshgrid(torch.linspace(0.0, 1.0, 16, device=dev), torch.linspace(0.0, 1.0, 16, device=dev), indexing="ij")
    spatial_phase = torch.cos(angle).unsqueeze(1) * vid_x.view(1, 1, 16, 16) + torch.sin(angle).unsqueeze(1) * vid_y.view(1, 1, 16, 16)
    vid_time = torch.linspace(0.0, 0.5, 8, device=dev).view(1, 8, 1, 1)
    fg_mask_3d = (vid_y >= 0.35).to(torch.float32).view(1, 1, 1, 16, 16)
    wave_3d = torch.stack(
        (torch.sin(2.0 * math.pi * (spatial_phase - 2.0 * vid_time)), torch.cos(2.0 * math.pi * (spatial_phase - 2.0 * vid_time)), torch.sin(2.0 * math.pi * vid_time).expand(batch_size, -1, 16, 16)),
        dim=1,
    )
    video = fg_mask_3d * (0.40 * base_vid + 0.60 * wave_3d) + (1.0 - fg_mask_3d) * sky_rgb.unsqueeze(2)
    return audio, image, video, labels


def _probe_pretrained_field_models(
    aud_pool_16k: torch.Tensor, aud_16k: torch.Tensor, aud_32k: torch.Tensor,
    real_img_crops: torch.Tensor, scene_128: torch.Tensor, panning_vid_64: torch.Tensor,
    dev: torch.device, skip_pretrained: bool,
) -> tuple[list[ModelResourceProfile], tuple[str, str, str, str]]:
    """Profiles pretrained vision/speech backbones in eager mode (`use_cuda_graph=False`) and measures drift."""
    profiles: list[ModelResourceProfile] = []
    dinov2, _ = load_hf_backbone("facebook/dinov2-small", dev, skip=skip_pretrained)
    dinov2_drift = 0.0
    if dinov2 is not None:
        dinov2.eval()
        dino_imgs = F.interpolate(real_img_crops[:8], size=(112, 112), mode="bilinear", align_corners=False)
        profiles.append(
            profile_pretrained_inference(
                "facebook/dinov2-small (HF)", dinov2,
                lambda: dinov2(pixel_values=dino_imgs, interpolate_pos_encoding=True).last_hidden_state,
                8 * 64, 8, 256, item_unit="cells", use_cuda_graph=False,
            )
        )
        with torch.no_grad():
            img_56 = F.interpolate(scene_128, size=(56, 56), mode="area")
            img_112 = img_56.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
            dinov2_drift = rel_l2_drift(
                dinov2(pixel_values=img_56, interpolate_pos_encoding=True).last_hidden_state[:, 1:].mean(dim=1),
                dinov2(pixel_values=img_112, interpolate_pos_encoding=True).last_hidden_state[:, 1:].mean(dim=1),
            )
        dinov2.cpu()

    distilhubert, _ = load_hf_backbone("ntu-spml/distilhubert", dev, skip=skip_pretrained)
    hubert_drift = 0.0
    if distilhubert is not None:
        distilhubert.eval()
        bench_wav = F.interpolate(aud_pool_16k, size=10240, mode="linear", align_corners=False).squeeze(1)
        profiles.append(
            profile_pretrained_inference(
                "ntu-spml/distilhubert (HF)", distilhubert,
                lambda: distilhubert(input_values=bench_wav).last_hidden_state,
                8 * 32, 8, 256, item_unit="cells", use_cuda_graph=False,
            )
        )
        with torch.no_grad():
            hubert_drift = rel_l2_drift(
                distilhubert(input_values=aud_16k[:2].squeeze(1)).last_hidden_state.mean(dim=1),
                distilhubert(input_values=aud_32k[:2].squeeze(1)).last_hidden_state.mean(dim=1),
            )
        distilhubert.cpu()

    videomae, _ = load_hf_backbone("MCG-NJU/videomae-base", dev, skip=skip_pretrained)
    videomae_drift = 0.0
    if videomae is not None:
        videomae.eval()
        with torch.no_grad():
            vid_224 = F.interpolate(panning_vid_64.squeeze(0), size=(224, 224), mode="bilinear", align_corners=False).unsqueeze(0)
            vid_even = vid_224.repeat_interleave(2, dim=1)
            vid_nonuniform = torch.cat((vid_224[:, :4].repeat_interleave(3, dim=1), vid_224[:, 4:]), dim=1)
            videomae_drift = rel_l2_drift(
                videomae(pixel_values=vid_even).last_hidden_state.mean(dim=1),
                videomae(pixel_values=vid_nonuniform).last_hidden_state.mean(dim=1),
            )
        videomae.cpu()

    if dev.type == "cuda":
        torch.cuda.empty_cache()
    if (dinov2 is None) and (distilhubert is None) and (videomae is None):
        return profiles, ("-- (skipped)", "-- (skipped)", "-- (skipped)", "-- (skipped)")
    return profiles, (
        hf_or_skip(distilhubert, f"{hubert_drift:.4f} (DistilHuBERT)"),
        hf_or_skip(dinov2, f"{dinov2_drift:.4f} (DINOv2-Small)"),
        hf_or_skip(videomae, f"{videomae_drift:.4f} (VideoMAE-Base)"),
        "0.0% merged (3 separate HFs)",
    )


def main(argv: Sequence[str] | None = None) -> None:
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=72 if torch.cuda.is_available() else 52, min_steps=36)
    is_cuda = dev.type == "cuda"

    # 1. Load real spoken English waveforms (16 / 32 / 48 kHz) and natural RGB photographs.
    aud_pool_16k, audio_source = load_real_librispeech_audio(8, 16000, 0.32, dev, skip_hub=args.skip_pretrained)
    aud_16k, _ = load_real_librispeech_audio(4, 16000, 0.32, dev, skip_hub=args.skip_pretrained)
    aud_32k, _ = load_real_librispeech_audio(4, 32000, 0.32, dev, skip_hub=args.skip_pretrained)
    aud_48k, _ = load_real_librispeech_audio(4, 48000, 0.32, dev, skip_hub=args.skip_pretrained)
    real_img_crops, scene_128, scene_source = load_real_natural_images(16, (32, 32), dev, skip_hub=args.skip_pretrained)
    panning_vid_64 = _build_panning_scene_video(scene_128, num_frames=8)
    profiles, (hf_aud_cell, hf_img_cell, hf_vid_cell, hf_merge_cell) = _probe_pretrained_field_models(
        aud_pool_16k, aud_16k, aud_32k, real_img_crops, scene_128, panning_vid_64, dev, args.skip_pretrained
    )

    # 2. Train matched-scale UniformFieldBaseline vs MultimodalFieldConserver in eager mode (use_cuda_graph=False)
    # so data-dependent cell coalescing and static baselines are timed under identical eager execution.
    train_batches = pregenerate_batches(lambda idx: _make_multimodal_batch(8, aud_pool_16k, real_img_crops, dev, idx), n_steps)
    _, eval_img, _, _ = _make_multimodal_batch(8, aud_pool_16k, real_img_crops, dev, 999)
    n_layers, n_heads = (6, 8) if is_cuda else (2, 4)
    d_base, ff_base = (544, 2272) if is_cuda else (64, 192)
    d_cons, ff_cons, kv_rank = (576, 1408, 288) if is_cuda else (64, 128, 32)

    torch.manual_seed(31)
    base_model = UniformFieldBaseline(d_model=d_base, n_heads=n_heads, n_layers=n_layers, ff_dim=ff_base, num_classes=8).to(dev)
    opt_base = torch.optim.AdamW(base_model.parameters(), lr=4e-4 if is_cuda else 3e-3)

    def _base_step(step_idx: int) -> torch.Tensor:
        audio, image, video, labels = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = (
                base_model.classifier(base_model.forward_audio_cells(extract_aud_cells(audio)))
                + base_model.classifier(base_model.forward_image_cells(extract_img_cells(image)))
                + base_model.classifier(base_model.forward_video_cells(extract_vid_cells(video)))
            ) / 3.0
            return F.cross_entropy(logits, labels)

    base_prof = run_training_and_benchmark(
        f"Uniform-Field Baseline ({n_layers}L)", base_model, opt_base, _base_step,
        lambda: base_model.forward_image_cells(extract_img_cells(eval_img)),
        n_steps, 8 * 160, 8 * 64, 8, 256, item_unit="cells", use_cuda_graph=False,
    )
    profiles.append(base_prof)

    torch.manual_seed(31)
    cons_model = MultimodalFieldConserver(
        ConserverConfig(vocab_size=0, d_model=d_cons, n_layers=n_layers, n_heads=n_heads, d_ff=ff_cons, kv_rank=kv_rank, rot_dim=0),
        num_classes=8,
    ).to(dev)
    opt_cons = ConserverOptimizer(
        cons_model.named_parameters(), lr_muon=0.015 if is_cuda else 0.02, lr_adam=2e-3 if is_cuda else 4e-3, polar_steps=3
    )

    def _cons_step(step_idx: int) -> torch.Tensor:
        audio, image, video, labels = train_batches[step_idx % len(train_batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            audio_section = cons_model.audio_ingress(audio, sample_rate=16000.0, coalesce_threshold=0.03, max_levels=2)
            image_section = cons_model.image_ingress(image, coalesce_threshold=0.03, max_levels=2)
            video_section = cons_model.video_ingress(video, fps=16.0, coalesce_threshold=0.03, max_levels=2)
            logits = (cons_model.classify_section(audio_section) + cons_model.classify_section(image_section) + cons_model.classify_section(video_section)) / 3.0
            return F.cross_entropy(logits, labels)

    cons_prof = run_training_and_benchmark(
        f"Conserver Multimodal ({n_layers}L)", cons_model, opt_cons, _cons_step,
        lambda: cons_model.encode_section(cons_model.image_ingress(eval_img, coalesce_threshold=0.03, max_levels=2)),
        n_steps, 8 * 160, 8 * 64, 8, 256, item_unit="cells", use_cuda_graph=False,
    )
    profiles.append(cons_prof)

    # 3. Evaluate sample-rate, quadtree, and FPS subdivision invariance plus stationary-cell coalescing.
    # Uniform token attention over-weights finely subdivided regions; Conserver offsets logit mass by +log(cell_measure).
    cons_model.eval()
    base_model.eval()
    with torch.no_grad():
        sec_16k = cons_model.audio_ingress(aud_16k[:4], sample_rate=16000.0)
        enc_16k = cons_model.encode_section(sec_16k)
        sr_drift_32 = rel_l2_drift(enc_16k, cons_model.encode_section(cons_model.audio_ingress(aud_32k, sample_rate=32000.0)))
        sr_drift_48 = rel_l2_drift(enc_16k, cons_model.encode_section(cons_model.audio_ingress(aud_48k, sample_rate=48000.0)))
        sec_16k_coal = cons_model.audio_ingress(aud_16k[:4], sample_rate=16000.0, coalesce_threshold=0.03, max_levels=2)
        aud_compression = 1.0 - float(sec_16k_coal.values.shape[1]) / float(sec_16k.values.shape[1])

        aud_all = extract_aud_cells(aud_16k)
        aud_coarse = torch.cat((aud_all[:, :8, :], aud_all[:, 24:32, :]), dim=1)
        aud_split = torch.cat((aud_coarse[:, :8].repeat_interleave(4, dim=1), aud_coarse[:, 8:]), dim=1)
        base_aud_drift = rel_l2_drift(base_model.forward_audio_cells(aud_coarse), base_model.forward_audio_cells(aud_split))
        coarse_feats = cons_model.audio_ingress.norm(cons_model.audio_ingress.proj(aud_coarse))
        split_feats = torch.cat((coarse_feats[:, :8].repeat_interleave(4, dim=1), coarse_feats[:, 8:]), dim=1)
        split_log_vol = torch.cat((torch.full((4, 32), -math.log(4.0), device=dev), torch.zeros(4, 8, device=dev)), dim=1)
        cons_aud_drift = rel_l2_drift(
            cons_model.encode_section(Section(coarse_feats, torch.zeros(4, 16, device=dev), torch.zeros(4, 16, device=dev), torch.ones(4, 16, dtype=torch.bool, device=dev))),
            cons_model.encode_section(Section(split_feats, torch.zeros(4, 40, device=dev), split_log_vol, torch.ones(4, 40, dtype=torch.bool, device=dev))),
        )

        scene_8x8 = F.interpolate(scene_128, size=(8, 8), mode="area")
        cons_img_res_drift = rel_l2_drift(
            cons_model.encode_section(cons_model.image_ingress(scene_8x8.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3), grid_hw=(8, 8))),
            cons_model.encode_section(cons_model.image_ingress(scene_8x8.repeat_interleave(8, dim=2).repeat_interleave(8, dim=3), grid_hw=(16, 16))),
        )
        img_compression = 1.0 - float(cons_model.image_ingress(scene_128, coalesce_threshold=0.03, max_levels=2).values.shape[1]) / float(cons_model.image_ingress(scene_128).values.shape[1])
        img_all = extract_img_cells(real_img_crops[:4])
        img_coarse = torch.cat((img_all[:, :8, :], img_all[:, 36:44, :]), dim=1)
        base_img_drift = rel_l2_drift(base_model.forward_image_cells(img_coarse), base_model.forward_image_cells(torch.cat((img_coarse[:, :8].repeat_interleave(4, dim=1), img_coarse[:, 8:]), dim=1)))

        vid_coarse_base = F.interpolate(panning_vid_64.squeeze(0), size=(4, 4), mode="area").permute(1, 0, 2, 3)[:, ::2].unsqueeze(0)
        cons_vid_fps_drift = rel_l2_drift(
            cons_model.encode_section(cons_model.video_ingress(vid_coarse_base.repeat_interleave(2, dim=2).repeat_interleave(4, dim=3).repeat_interleave(4, dim=4), fps=12.0, grid_thw=(4, 4, 4))),
            cons_model.encode_section(cons_model.video_ingress(vid_coarse_base.repeat_interleave(4, dim=2).repeat_interleave(8, dim=3).repeat_interleave(8, dim=4), fps=24.0, grid_thw=(8, 8, 8))),
        )
        vid_pan_c = panning_vid_64.permute(0, 2, 1, 3, 4)
        vid_compression = 1.0 - float(cons_model.video_ingress(vid_pan_c, fps=16.0, coalesce_threshold=0.03, max_levels=2).values.shape[1]) / float(cons_model.video_ingress(vid_pan_c, fps=16.0).values.shape[1])
        vid_all = extract_vid_cells(vid_pan_c.expand(4, -1, -1, -1, -1))
        vid_coarse = torch.cat((vid_all[:, :4, :], vid_all[:, 40:52, :]), dim=1)
        base_vid_drift = rel_l2_drift(base_model.forward_video_cells(vid_coarse), base_model.forward_video_cells(torch.cat((vid_coarse[:, :4].repeat_interleave(8, dim=1), vid_coarse[:, 4:]), dim=1)))

        eval_audio, eval_image, eval_video, eval_labels = _make_multimodal_batch(32, aud_pool_16k, real_img_crops, dev, 2048)
        base_logits = (
            base_model.classifier(base_model.forward_audio_cells(extract_aud_cells(eval_audio)))
            + base_model.classifier(base_model.forward_image_cells(extract_img_cells(eval_image)))
            + base_model.classifier(base_model.forward_video_cells(extract_vid_cells(eval_video)))
        ) / 3.0
        base_acc = float((base_logits.argmax(dim=-1) == eval_labels).to(torch.float32).mean().cpu())
        cons_logits = (
            cons_model.classify_section(cons_model.audio_ingress(eval_audio, sample_rate=16000.0, coalesce_threshold=0.03, max_levels=2))
            + cons_model.classify_section(cons_model.image_ingress(eval_image, coalesce_threshold=0.03, max_levels=2))
            + cons_model.classify_section(cons_model.video_ingress(eval_video, fps=16.0, coalesce_threshold=0.03, max_levels=2))
        ) / 3.0
        cons_acc = float((cons_logits.argmax(dim=-1) == eval_labels).to(torch.float32).mean().cpu())

    print(
        format_demo_card(
            demo_num="11",
            title="Audio, Image & Video Continuous-Field Invariance",
            question="Can one shared multimodal backbone match single-modality parameter budgets while keeping representations invariant across audio sample rates, image patch sizes, and video frame rates?",
            setup=(
                f"Matched {n_layers}-layer shared audio+image+video backbones (d={d_cons}, {n_steps} steps) "
                f"evaluated in eager mode on {audio_source} and {scene_source}."
            ),
            metrics=[
                (
                    "Speech quadrature drift (16/32/48 kHz)",
                    hf_aud_cell,
                    f"{base_aud_drift:.4f} (uniform frame weight)",
                    f"{cons_aud_drift:.2e} subdiv | {sr_drift_32:.3f}/{sr_drift_48:.3f}",
                    "0.00 (rate invariant)",
                ),
                (
                    "Image drift under 2x2 quadtree split",
                    hf_img_cell,
                    f"{base_img_drift:.4f} (uniform patch weight)",
                    f"{cons_img_res_drift:.2e} (+log cell area)",
                    "0.00 (res invariant)",
                ),
                (
                    "Video drift across 12 / 24 FPS tubelets",
                    hf_vid_cell,
                    f"{base_vid_drift:.4f} (uniform tubelet weight)",
                    f"{cons_vid_fps_drift:.2e} (+log cell volume)",
                    "0.00 (FPS invariant)",
                ),
                (
                    "Pause/bg coalescing & 8-way field acc",
                    hf_merge_cell,
                    f"0.0% merged | {base_acc * 100:.1f}% acc",
                    f"Aud {aud_compression * 100:.0f}%/Img {img_compression * 100:.0f}%/Vid {vid_compression * 100:.0f}% | {cons_acc * 100:.1f}%",
                    "Fewer cells, high acc",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type} eager, L={n_layers} d={d_cons}, 1 shared audio+image+video Conserver vs modality HF, cache @ B=8 N=256 BF16",
            headline=f"Subdivision drift (Aud/Img/Vid): {base_aud_drift:.2f}/{base_img_drift:.2f}/{base_vid_drift:.2f} -> {cons_aud_drift:.1e}/{cons_img_res_drift:.1e}/{cons_vid_fps_drift:.1e}",
        )
    )
    assert cons_prof.params <= base_prof.params
    assert base_aud_drift > 1e-2 and cons_aud_drift < 1e-4 and base_img_drift > 1e-2 and cons_img_res_drift < 1e-4
    assert base_vid_drift > 1e-2 and cons_vid_fps_drift < 1e-4 and aud_compression > 0.10 and img_compression > 0.10 and vid_compression > 0.05


if __name__ == "__main__":
    main()
