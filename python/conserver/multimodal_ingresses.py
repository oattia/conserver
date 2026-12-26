"""Continuous audio, 2D image quadtree, 3D video tubelet, mesh, and relational SQL ingresses.

Monograph & Lean 4 Alignment:
- `Conserver/Part4SheavesAndWorldModels/Ch11A_MultimodalSectionsAndSDPA.lean`
  (`+log(dt)` audio sample-rate invariance, `+log(dOmega)` image/video resolution & FPS invariance)
- `Conserver/Part4SheavesAndWorldModels/Ch11B_CellularSheavesAndRelationalModalities.lean`
  (`SimplexMeshIngress`, `RelationalTableIngress`)
- `Conserver/Part5Continuum/Ch13B_MemoryQuadtreeAndComputeTransistor.lean`
  (Multi-level `2x2` spatial quadtree and `2x2x2` spatiotemporal octree coalescing with
   Pythagorean fluctuation conservation and rank-`r` second-cumulant splatting)
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.batch_section import (
    Section,
    _coalesce_cell_blocks,
    multi_hop_join_log_cardinality,
)
from conserver.geometric_positions import apply_banded_rope, simplex_mesh_volume_weights
from conserver.linear_and_gates import ConserverLinear, RMSNorm
from conserver.orthogonal_retraction import promote_at_least_fp32, scalar_mean_sq


def _masked_section(
    vals: torch.Tensor,
    coords: torch.Tensor,
    log_vol: torch.Tensor,
    valid_mask: torch.Tensor,
) -> Section:
    return Section(
        values=torch.where(valid_mask.unsqueeze(-1), vals, torch.zeros_like(vals)),
        coords=coords,
        log_vol=torch.where(valid_mask, log_vol, torch.zeros_like(log_vol)),
        valid_mask=valid_mask,
    )


def _axis_centers(n_cells: int, device: torch.device, span: float = 1.0) -> torch.Tensor:
    unit = (torch.arange(n_cells, device=device, dtype=torch.float32) + 0.5) / float(n_cells)
    return unit if span == 1.0 else unit * float(span)


def _regular_grid_metadata(
    bsz: int,
    axes: Sequence[torch.Tensor],
    cell_vol: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    grid_sizes = tuple(int(a.shape[0]) for a in axes)
    meshes = list(axes) if len(axes) == 1 else list(torch.meshgrid(*axes, indexing="ij"))
    coords = torch.stack(meshes, dim=-1).unsqueeze(0).expand(bsz, *grid_sizes, len(axes))
    lv = torch.full((bsz, *grid_sizes), math.log(max(1e-12, float(cell_vol))), dtype=torch.float32, device=device)
    vm = torch.ones((bsz, *grid_sizes), dtype=torch.bool, device=device)
    return coords, lv, vm


def _area_pool_subcells(
    field: torch.Tensor,
    grid_sizes: Tuple[int, ...],
    sub_sizes: Tuple[int, ...],
) -> torch.Tensor:
    bsz, channels = field.shape[0], field.shape[1]
    ndim = len(grid_sizes)
    target_size = tuple(g * s for g, s in zip(grid_sizes, sub_sizes))
    interp_in = field if field.is_cuda else promote_at_least_fp32(field)
    pooled = F.interpolate(interp_in, size=target_size, mode="area").to(field.dtype)
    interleaved = pooled.reshape(bsz, channels, *(x for pair in zip(grid_sizes, sub_sizes) for x in pair))
    grid_axes = tuple(2 + 2 * i for i in range(ndim))
    sub_axes = tuple(3 + 2 * i for i in range(ndim))
    return interleaved.permute(0, *grid_axes, 1, *sub_axes).reshape(
        bsz, *grid_sizes, channels * math.prod(sub_sizes)
    )


def compact_variable_rate_cells(
    keep_slot: torch.Tensor,
    vals: torch.Tensor,
    coords: torch.Tensor,
    log_vol: torch.Tensor,
    trim_output: bool = True,
) -> Section:
    """Compacts active variable-rate cells to the sequence prefix (trimming inactive tail slots when `trim_output=True`)."""
    if vals.shape[0] == 0 or vals.shape[1] == 0:
        return Section(values=vals, coords=coords, log_vol=log_vol, valid_mask=keep_slot)
    order = torch.argsort((~keep_slot).to(torch.int32), dim=1, stable=True)
    if trim_output:
        max_active = max(1, int(keep_slot.to(torch.int64).sum(dim=1).amax().detach()))
        order = order[:, :max_active]

    comp_valid = torch.gather(keep_slot, 1, order)
    comp_lv = torch.gather(log_vol, 1, order)
    comp_vals = torch.gather(vals, 1, order.unsqueeze(-1).expand(-1, -1, vals.shape[-1]))
    comp_coords = (
        torch.gather(coords, 1, order)
        if coords.ndim == 2
        else torch.gather(coords, 1, order.unsqueeze(-1).expand(-1, -1, coords.shape[-1]))
    )
    return _masked_section(comp_vals, comp_coords, comp_lv, comp_valid)


def _coalesce_nd_multilevel(
    vals_grid: torch.Tensor,
    coords_grid: torch.Tensor,
    lv_grid: torch.Tensor,
    vm_grid: torch.Tensor,
    thresh: float,
    max_levels: int,
    cumulant_rank: int = 1,
    cumulant_scale: float = 0.0,
    trim_output: bool = True,
) -> Section:
    """Unified `D`-dimensional (`2^D` dyadic tree) variable-rate coalescing with cumulant splatting."""
    bsz, d_model = vals_grid.shape[0], vals_grid.shape[-1]
    spatial = vals_grid.shape[1:-1]
    ndim = len(spatial)
    c_tail = coords_grid.shape[1 + ndim :]
    n_tot = math.prod(spatial)
    if thresh <= 0.0 or max_levels < 1 or any(s < 2 for s in spatial):
        return Section(
            values=vals_grid.reshape(bsz, n_tot, d_model),
            coords=coords_grid.reshape(bsz, n_tot, *c_tail),
            log_vol=lv_grid.reshape(bsz, n_tot),
            valid_mask=vm_grid.reshape(bsz, n_tot),
        )

    cur_v, cur_c, cur_lv, cur_alive = vals_grid, coords_grid, lv_grid, vm_grid
    emitted_v: list[torch.Tensor] = []
    emitted_c: list[torch.Tensor] = []
    emitted_lv: list[torch.Tensor] = []
    emitted_keep: list[torch.Tensor] = []
    k_ch = 1 << ndim
    p_axes = tuple(1 + 2 * i for i in range(ndim))
    ch_axes = tuple(2 + 2 * i for i in range(ndim))

    def _emit_flat(v_t: torch.Tensor, c_t: torch.Tensor, lv_t: torch.Tensor, k_t: torch.Tensor) -> None:
        n_el = k_t.numel() // max(1, bsz)
        emitted_v.append(v_t.reshape(bsz, n_el, d_model))
        emitted_c.append(c_t.reshape(bsz, n_el, *c_tail))
        emitted_lv.append(lv_t.reshape(bsz, n_el))
        emitted_keep.append(k_t.reshape(bsz, n_el))

    for _ in range(int(max_levels)):
        sp = cur_v.shape[1:-1]
        if any(s < 2 for s in sp):
            break
        half = tuple(s // 2 for s in sp)
        even = tuple(h * 2 for h in half)
        for ax in range(ndim):
            if even[ax] < sp[ax]:
                sl = (
                    slice(None),
                    *(slice(None, even[i]) for i in range(ax)),
                    slice(even[ax], None),
                    *(slice(None) for _ in range(ax + 1, ndim)),
                )
                _emit_flat(cur_v[sl], cur_c[sl], cur_lv[sl], cur_alive[sl])

        core_sl = (slice(None), *(slice(None, e) for e in even))
        m_cells = math.prod(half)

        def _to_blocks(t: torch.Tensor, tail: Tuple[int, ...]) -> torch.Tensor:
            inter = t[core_sl].reshape(bsz, *(x for h in half for x in (h, 2)), *tail)
            t_axes = tuple(range(1 + 2 * ndim, 1 + 2 * ndim + len(tail)))
            return inter.permute(0, *p_axes, *ch_axes, *t_axes).reshape(bsz, m_cells, k_ch, *tail)

        v_blk = _to_blocks(cur_v, (d_model,))
        c_blk = _to_blocks(cur_c, c_tail)
        lv_blk = _to_blocks(cur_lv, ())
        alive_blk = _to_blocks(cur_alive, ())

        vf = promote_at_least_fp32(v_blk)
        blk_var = scalar_mean_sq(vf - vf.mean(dim=2, keepdim=True), dim=-1).mean(dim=2)
        blk_energy = scalar_mean_sq(vf, dim=-1).mean(dim=2)
        blk_rel_var = blk_var / (blk_energy + 1e-8)
        do_merge = alive_blk.all(dim=2) & (blk_rel_var <= thresh)
        _emit_flat(v_blk, c_blk, lv_blk, alive_blk & (~do_merge.unsqueeze(-1)))

        v_merged, c_merged, lv_merged, _ = _coalesce_cell_blocks(
            v_blk,
            c_blk,
            lv_blk,
            alive_blk,
            preserve_fluctuations=True,
            cumulant_rank=cumulant_rank,
            cumulant_scale=cumulant_scale,
        )
        cur_v = v_merged.reshape(bsz, *half, d_model)
        cur_c = c_merged.reshape(bsz, *half, *c_tail)
        cur_lv = lv_merged.reshape(bsz, *half)
        cur_alive = do_merge.reshape(bsz, *half)

    _emit_flat(cur_v, cur_c, cur_lv, cur_alive)
    return compact_variable_rate_cells(
        torch.cat(emitted_keep, dim=1),
        torch.cat(emitted_v, dim=1),
        torch.cat(emitted_c, dim=1),
        torch.cat(emitted_lv, dim=1),
        trim_output=trim_output,
    )


_coalesce_1d_multilevel = _coalesce_nd_multilevel
_coalesce_2d_multilevel = _coalesce_nd_multilevel
_coalesce_3d_multilevel = _coalesce_nd_multilevel


class _GridCoalesceIngress(nn.Module):
    """Shared projection, RMS calibration, regular-grid measure, and dyadic coalescing base."""

    def _init_grid_ingress(
        self,
        d_model: int,
        in_channels: int,
        feat_dim: int,
        coalesce_threshold: float,
        max_levels: int,
        cumulant_rank: int,
        cumulant_scale: float,
    ) -> None:
        self.d_model = int(d_model)
        self.in_channels = int(in_channels)
        self.coalesce_threshold = float(coalesce_threshold)
        self.max_levels = max(1, int(max_levels))
        self.cumulant_rank = int(cumulant_rank)
        self.cumulant_scale = float(cumulant_scale)
        self.proj = ConserverLinear(feat_dim, self.d_model)
        self.norm = RMSNorm(self.d_model)

    def _project_and_coalesce(
        self,
        flat_cells: torch.Tensor,
        axes: Sequence[torch.Tensor],
        cell_vol: float,
        coalesce_threshold: Optional[float],
        max_levels: Optional[int],
    ) -> Section:
        vals_grid = self.norm(self.proj(flat_cells))
        coords_grid, lv_grid, vm_grid = _regular_grid_metadata(
            flat_cells.shape[0], axes, cell_vol, flat_cells.device
        )
        thresh = self.coalesce_threshold if coalesce_threshold is None else float(coalesce_threshold)
        levels = self.max_levels if max_levels is None else max(1, int(max_levels))
        return _coalesce_nd_multilevel(
            vals_grid,
            coords_grid,
            lv_grid,
            vm_grid,
            thresh=thresh,
            max_levels=levels,
            cumulant_rank=self.cumulant_rank,
            cumulant_scale=self.cumulant_scale,
        )


class AudioFieldIngress(_GridCoalesceIngress):
    """Continuous 1D audio waveform & spectrogram ingress with `+log(dt)` sample-rate invariance (`Ch11A`, `Ch13B`)."""

    def __init__(
        self,
        d_model: int,
        in_channels: int = 1,
        canonical_frame_bins: int = 32,
        frame_duration_sec: float = 0.020,
        hop_duration_sec: float = 0.010,
        coalesce_threshold: float = 0.0,
        max_levels: int = 1,
        cumulant_rank: int = 1,
        cumulant_scale: float = 0.0,
        input_kind: str = "waveform",
        coord_span: float = 1.0,
    ) -> None:
        super().__init__()
        self.canonical_frame_bins = int(canonical_frame_bins)
        self.frame_duration_sec = float(frame_duration_sec)
        self.hop_duration_sec = float(hop_duration_sec)
        self.input_kind = str(input_kind)
        self.coord_span = float(coord_span)
        feat_in = (
            int(in_channels) * self.canonical_frame_bins
            if self.input_kind == "waveform"
            else int(in_channels)
        )
        self._init_grid_ingress(
            d_model, in_channels, feat_in, coalesce_threshold, max_levels, cumulant_rank, cumulant_scale
        )

    def forward(
        self,
        audio: torch.Tensor,
        sample_rate: float = 16000.0,
        hop_seconds: Optional[float] = None,
        coalesce_threshold: Optional[float] = None,
        max_levels: Optional[int] = None,
    ) -> Section:
        device = audio.device
        if self.input_kind == "waveform":
            if audio.ndim == 2:
                audio = audio.unsqueeze(1)
            bsz, c_aud, n_samples = audio.shape
            sr = max(1e-12, float(sample_rate))
            total_sec = float(n_samples) / sr
            dt = max(1e-12, self.hop_duration_sec if hop_seconds is None else float(hop_seconds))
            n_frames = max(1, int(round(total_sec / dt)))
            dt_eff = total_sec / float(n_frames) if n_samples > 0 else dt
            win_sec = (
                max(1e-12, self.frame_duration_sec)
                if hop_seconds is None
                else max(1e-12, self.frame_duration_sec * (dt / max(1e-12, self.hop_duration_sec)))
            )
            if n_samples == 0 or self.canonical_frame_bins <= 0:
                flat_frames = torch.zeros(
                    bsz, n_frames, c_aud * self.canonical_frame_bins, dtype=audio.dtype, device=device
                )
            else:
                n_bins = self.canonical_frame_bins
                n_win = max(4, int(round(win_sec * sr)))
                aud_f = promote_at_least_fp32(audio)
                w_dt = aud_f.dtype

                t_fc = (torch.arange(n_frames, device=device, dtype=w_dt) + 0.5) * float(dt_eff)
                s0 = torch.round(t_fc * sr - 0.5 * float(n_win)).to(torch.int64)
                k_int = torch.arange(n_win, device=device, dtype=torch.int64)
                idx = s0.unsqueeze(1) + k_int.unsqueeze(0)
                valid = (idx >= 0) & (idx < n_samples)
                safe_idx = idx.clamp(0, max(0, n_samples - 1))

                flat_idx = safe_idx.reshape(1, 1, -1).expand(bsz, c_aud, -1)
                zero_val = torch.zeros((1, 1, 1), dtype=w_dt, device=device)
                gathered = torch.where(valid.reshape(1, 1, -1), torch.gather(aud_f, 2, flat_idx), zero_val)

                t_phys = (idx.to(w_dt) + 0.5) / sr
                a_m = (t_fc - 0.5 * float(win_sec)).clamp_min(0.0).unsqueeze(1)
                b_m = (t_fc + 0.5 * float(win_sec)).clamp_max(float(total_sec)).unsqueeze(1)
                span_m = (b_m - a_m).clamp_min(1e-12)
                u_mk = ((t_phys - a_m) / span_m).clamp(0.0, 1.0)
                in_sup = valid & (t_phys >= a_m) & (t_phys <= b_m)
                quad_scale = 0.5 / max(1e-12, float(win_sec) * sr)
                hann_mk = torch.where(
                    in_sup,
                    (span_m / float(win_sec)) * quad_scale * (1.0 - torch.cos((2.0 * math.pi) * u_mk)),
                    torch.zeros_like(u_mk),
                )
                win_samples = (
                    gathered.reshape(bsz, c_aud, n_frames, n_win) * hann_mk.unsqueeze(0).unsqueeze(0)
                ).reshape(bsz * c_aud * n_frames, n_win)

                k_f = k_int.to(w_dt)
                tau_k = (k_f + 0.5 - 0.5 * float(n_win)) / sr
                mel_lo = math.log(1.0 + 40.0 / 700.0)
                mel_hi = math.log(1.0 + 7600.0 / 700.0)
                if n_bins == 1:
                    mel_pts = torch.full((1,), 0.5 * (mel_lo + mel_hi), device=device, dtype=w_dt)
                else:
                    mel_pts = torch.linspace(mel_lo, mel_hi, steps=n_bins, device=device, dtype=w_dt)
                freqs_hz = 700.0 * (torch.exp(mel_pts) - 1.0)
                phase = (2.0 * math.pi) * tau_k.unsqueeze(1) * freqs_hz.unsqueeze(0)
                basis = torch.cat([torch.cos(phase), torch.sin(phase)], dim=-1)

                proj_ri = win_samples @ basis
                re_part, im_part = proj_ri[:, :n_bins], proj_ri[:, n_bins:]
                power = re_part.pow(2) + im_part.pow(2)
                feats = torch.log1p(power * 1e4).to(audio.dtype)
                flat_frames = (
                    feats.reshape(bsz, c_aud, n_frames, n_bins)
                    .permute(0, 2, 1, 3)
                    .reshape(bsz, n_frames, c_aud * n_bins)
                )
        else:
            bsz, f_bins, n_frames = audio.shape
            flat_frames = audio.transpose(1, 2).reshape(bsz, n_frames, f_bins)
            dt_eff = self.hop_duration_sec if hop_seconds is None else float(hop_seconds)

        coord_dt = float(dt_eff) if self.coord_span == 1.0 else float(dt_eff) * self.coord_span
        t_centers = (torch.arange(n_frames, device=device, dtype=torch.float32) + 0.5) * coord_dt
        return self._project_and_coalesce(flat_frames, (t_centers,), dt_eff, coalesce_threshold, max_levels)


class ImageQuadtreeIngress(_GridCoalesceIngress):
    """2D image quadtree field ingress with `+log(dOmega)` resolution invariance (`Ch11A`, `Ch13B`)."""

    def __init__(
        self,
        d_model: int,
        in_channels: int = 3,
        patch_size: int = 4,
        canonical_subpatch: Optional[int] = None,
        coalesce_threshold: float = 0.0,
        max_levels: int = 1,
        cumulant_rank: int = 1,
        cumulant_scale: float = 0.0,
        coord_span: float = 1.0,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.canonical_subpatch = self.patch_size if canonical_subpatch is None else int(canonical_subpatch)
        self.coord_span = float(coord_span)
        feat_dim = int(in_channels) * self.canonical_subpatch * self.canonical_subpatch
        self._init_grid_ingress(
            d_model, in_channels, feat_dim, coalesce_threshold, max_levels, cumulant_rank, cumulant_scale
        )

    def forward(
        self,
        images: torch.Tensor,
        grid_hw: Optional[Tuple[int, int]] = None,
        coalesce_threshold: Optional[float] = None,
        max_levels: Optional[int] = None,
    ) -> Section:
        _, _, h_img, w_img = images.shape
        gh = max(1, h_img // self.patch_size) if grid_hw is None else int(grid_hw[0])
        gw = max(1, w_img // self.patch_size) if grid_hw is None else int(grid_hw[1])
        sp = self.canonical_subpatch
        flat_patches = _area_pool_subcells(images, (gh, gw), (sp, sp))
        axes = (
            _axis_centers(gh, images.device, self.coord_span),
            _axis_centers(gw, images.device, self.coord_span),
        )
        return self._project_and_coalesce(
            flat_patches, axes, 1.0 / float(gh * gw), coalesce_threshold, max_levels
        )


QuadtreeFieldIngress = ImageQuadtreeIngress


class VideoTubeletIngress(_GridCoalesceIngress):
    """3D spatiotemporal video tubelet ingress with variable-FPS & resolution invariance (`Ch11A`, `Ch13B`)."""

    def __init__(
        self,
        d_model: int,
        in_channels: int = 3,
        tubelet_t: int = 2,
        patch_size: int = 4,
        canonical_sub: Tuple[int, int, int] = (1, 2, 2),
        coalesce_threshold: float = 0.0,
        max_levels: int = 1,
        cumulant_rank: int = 1,
        cumulant_scale: float = 0.0,
        coord_span: float = 1.0,
    ) -> None:
        super().__init__()
        self.tubelet_t = int(tubelet_t)
        self.patch_size = int(patch_size)
        self.canonical_sub = tuple(int(v) for v in canonical_sub)
        self.coord_span = float(coord_span)
        st, sh, sw = self.canonical_sub
        self._init_grid_ingress(
            d_model, in_channels, int(in_channels) * st * sh * sw,
            coalesce_threshold, max_levels, cumulant_rank, cumulant_scale,
        )

    def forward(
        self,
        video: torch.Tensor,
        fps: float = 24.0,
        grid_thw: Optional[Tuple[int, int, int]] = None,
        coalesce_threshold: Optional[float] = None,
        max_levels: Optional[int] = None,
    ) -> Section:
        _, _, t_vid, h_vid, w_vid = video.shape
        gt = max(1, t_vid // self.tubelet_t) if grid_thw is None else int(grid_thw[0])
        gh = max(1, h_vid // self.patch_size) if grid_thw is None else int(grid_thw[1])
        gw = max(1, w_vid // self.patch_size) if grid_thw is None else int(grid_thw[2])
        flat_tubes = _area_pool_subcells(video, (gt, gh, gw), self.canonical_sub)
        total_sec = float(t_vid) / max(1e-6, float(fps))
        t_span = total_sec if self.coord_span == 1.0 else total_sec * self.coord_span
        axes = (
            _axis_centers(gt, video.device, t_span),
            _axis_centers(gh, video.device, self.coord_span),
            _axis_centers(gw, video.device, self.coord_span),
        )
        return self._project_and_coalesce(
            flat_tubes, axes, total_sec / float(gt * gh * gw), coalesce_threshold, max_levels
        )


class SimplexMeshIngress(nn.Module):
    """Unstructured PDE / finite-element simplex mesh ingress with exact volume quadrature (`Ch11B`)."""

    def __init__(self, in_features: int, d_model: int) -> None:
        super().__init__()
        self.proj = ConserverLinear(in_features, d_model)
        self.norm = RMSNorm(d_model)

    def forward(
        self,
        vertices: torch.Tensor,
        simplices: torch.Tensor,
        simplex_features: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Section:
        barycenters, log_vol = simplex_mesh_volume_weights(vertices, simplices)
        vals = self.norm(self.proj(simplex_features))
        if valid_mask is None:
            valid_mask = (simplices >= 0).all(dim=-1)
        return _masked_section(vals, barycenters, log_vol, valid_mask)


class RelationalTableIngress(nn.Module):
    """Relational SQL table ingress with HRR unitary phase role-binding & SQL `NULL` masking (`Ch11B`)."""

    def __init__(self, num_columns: int, num_categories: int, d_model: int) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("RelationalTableIngress requires even d_model for unitary phase binding.")
        self.num_columns = int(num_columns)
        self.num_categories = int(num_categories)
        self.d_model = int(d_model)
        self.val_embed = nn.Embedding(num_categories, d_model)
        self.col_phases = nn.Parameter(torch.randn(num_columns, d_model // 2) * 0.5)
        self.norm = RMSNorm(d_model)
        nn.init.normal_(self.val_embed.weight, std=1.0 / math.sqrt(float(d_model)))
        self.val_embed.weight._conserver_adam_only = True  # type: ignore[attr-defined]
        self.col_phases._conserver_adam_only = True  # type: ignore[attr-defined]

    def forward(
        self,
        cell_ids: torch.Tensor,
        fanout_counts: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        null_mask: Optional[torch.Tensor] = None,
    ) -> Section:
        bsz, n_rows, n_cols = cell_ids.shape
        if n_cols > self.num_columns:
            raise ValueError(
                f"RelationalTableIngress received n_cols={n_cols}, exceeding num_columns={self.num_columns}."
            )
        is_null = (cell_ids < 0) if null_mask is None else (null_mask.to(torch.bool) | (cell_ids < 0))
        cell_valid = ~is_null

        fillers = self.val_embed(cell_ids.clamp(0, max(0, self.num_categories - 1))) * math.sqrt(float(self.d_model))
        phases = self.col_phases[:n_cols].to(fillers.dtype).view(1, 1, n_cols, self.d_model // 2)
        bound_cells = apply_banded_rope(fillers, torch.cos(phases), torch.sin(phases))
        bound_cells = torch.where(cell_valid.unsqueeze(-1), bound_cells, torch.zeros_like(bound_cells))

        active_cols = cell_valid.to(fillers.dtype).sum(dim=2, keepdim=True).clamp_min(1.0)
        bound = bound_cells.sum(dim=2) * torch.rsqrt(active_cols)
        row_non_null = cell_valid.any(dim=2)
        eff_valid = row_non_null if valid_mask is None else (valid_mask & row_non_null)

        coords = torch.zeros(bsz, n_rows, dtype=torch.int64, device=cell_ids.device)
        lv = (
            multi_hop_join_log_cardinality(fanout_counts)
            if fanout_counts is not None
            else torch.zeros(bsz, n_rows, dtype=torch.float32, device=cell_ids.device)
        )
        return _masked_section(self.norm(bound), coords, lv, eff_valid)
