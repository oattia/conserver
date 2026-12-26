"""Metric-measure `Section` carrier, RG pushforward/pullback, and discrete/UTF-8 ingresses.

Monograph & Lean 4 Alignment:
- `Conserver/Part1Foundations/Ch03B_MetricMeasureBundleAndHurwitzPorts.lean` (`Section`)
- `Conserver/Part2Highway/Ch06B_SparseMoEAndRenormalization.lean` (`pushforward_rg`, `pullback_rg`)
- `Conserver/Part4SheavesAndWorldModels/Ch11A_MultimodalSectionsAndSDPA.lean`
  (`Section`, `pushforward_utf8_spans`, `calibrate_multimodal_log_vol`,
   `markov_oversmoothing_restitution`)
- `Conserver/Part4SheavesAndWorldModels/Ch11B_CellularSheavesAndRelationalModalities.lean`
  (`multi_hop_join_log_cardinality`)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.geometric_positions import quat_normalize_s3
from conserver.linear_and_gates import decompose_par_orth_2pass
from conserver.orthogonal_retraction import (
    fp64_solver_zeros,
    promote_at_least_fp32,
    safe_unit_normalize,
    scalar_accum_dtype,
    scalar_norm_sq,
    to_fp64_solver,
)


def _masked_log_vol_weights(
    log_vol: torch.Tensor,
    valid_mask: torch.Tensor,
    acc_dt: torch.dtype,
    dim: int = -1,
    detach_shift: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes masked partition probabilities, coalesced `log_vol`, and `any_valid` along `dim`."""
    lv = log_vol.to(acc_dt)
    if lv.shape[dim] == 0:
        any_v = valid_mask.any(dim=dim)
        return torch.zeros_like(lv), torch.zeros(any_v.shape, dtype=acc_dt, device=lv.device), any_v
    safe_lv = torch.where(valid_mask, lv, torch.zeros_like(lv))
    any_valid = valid_mask.any(dim=dim, keepdim=True)
    for_max = torch.where(valid_mask, safe_lv, torch.full_like(safe_lv, -1e30))
    max_lv = torch.where(any_valid, for_max.amax(dim=dim, keepdim=True), torch.zeros_like(safe_lv.narrow(dim, 0, 1)))
    shift = max_lv.detach() if detach_shift else max_lv
    shifted = torch.where(valid_mask, safe_lv - shift, torch.zeros_like(safe_lv))
    w_un = torch.where(valid_mask, torch.exp(shifted), torch.zeros_like(safe_lv))
    w_sum = w_un.sum(dim=dim, keepdim=True)
    probs = w_un / w_sum.clamp_min(1e-30)
    any_squeezed = any_valid.squeeze(dim)
    parent_lv = torch.where(
        any_squeezed,
        (shift + torch.log(w_sum.clamp_min(1e-30))).squeeze(dim),
        torch.zeros_like(safe_lv.select(dim, 0)),
    )
    return probs, parent_lv, any_squeezed


def _add_orthogonal_fluctuation(
    v_mean: torch.Tensor,
    contrast: torch.Tensor,
    fluct_sq: torch.Tensor,
) -> torch.Tensor:
    """Injects orthogonal variance-preserving contrast fluctuation onto `v_mean` (`Ch06B`, `Ch11A`)."""
    _, u_perp, _, _ = decompose_par_orth_2pass(v_mean, contrast)
    e_alt = torch.roll(v_mean, shifts=1, dims=-1)
    e_alt[..., 0] = -e_alt[..., 0]
    _, fb_perp, _, _ = decompose_par_orth_2pass(v_mean, e_alt + 1e-6)
    u_dir = safe_unit_normalize(
        torch.where(scalar_norm_sq(u_perp, dim=-1, keepdim=True) > 1e-20, u_perp, fb_perp), dim=-1
    )
    has_fluct = fluct_sq > 1e-24
    fluct_amp = torch.where(
        has_fluct,
        torch.sqrt(torch.where(has_fluct, fluct_sq, torch.ones_like(fluct_sq))),
        torch.zeros_like(fluct_sq),
    )
    return v_mean + fluct_amp * u_dir


def _gather_bounded_rows(
    coarse_vals: torch.Tensor,
    row_idx: torch.Tensor,
    out_dtype: torch.dtype,
    fine_values: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Gathers `(B, N_coarse, d)` along dim 1 at `row_idx` `(B, T)` with zero out-of-bounds fallback."""
    bsz, t_len = row_idx.shape
    n_coarse, d_model = coarse_vals.shape[1], coarse_vals.shape[-1]
    in_bounds = (row_idx >= 0) & (row_idx < n_coarse)
    if n_coarse > 0:
        idx_3d = row_idx.clamp(0, n_coarse - 1).unsqueeze(-1).expand(bsz, t_len, d_model)
        gathered = torch.gather(coarse_vals, 1, idx_3d).to(out_dtype)
    else:
        gathered = torch.zeros(bsz, t_len, d_model, dtype=out_dtype, device=coarse_vals.device)
    delta = torch.where(in_bounds.unsqueeze(-1), gathered, torch.zeros_like(gathered))
    return (fine_values + delta) if fine_values is not None else delta


@dataclasses.dataclass
class Section:
    """Finite discrete section over a metric-measure base space `(X, d_X, mu_X)` (`Ch03B`, `Ch11A`)."""

    values: torch.Tensor
    coords: torch.Tensor
    log_vol: torch.Tensor
    valid_mask: torch.Tensor
    se3_pos: Optional[torch.Tensor] = None
    se3_quat: Optional[torch.Tensor] = None
    chiral_sign: Optional[torch.Tensor] = None
    is_uniform_valid: bool = False

    def replace_values(self, new_values: torch.Tensor) -> "Section":
        return Section(
            values=new_values,
            coords=self.coords,
            log_vol=self.log_vol,
            valid_mask=self.valid_mask,
            se3_pos=self.se3_pos,
            se3_quat=self.se3_quat,
            chiral_sign=self.chiral_sign,
            is_uniform_valid=self.is_uniform_valid,
        )

    def __getitem__(self, item) -> "Section":
        return Section(
            values=self.values[item],
            coords=self.coords[item],
            log_vol=self.log_vol[item],
            valid_mask=self.valid_mask[item],
            se3_pos=self.se3_pos[item] if self.se3_pos is not None else None,
            se3_quat=self.se3_quat[item] if self.se3_quat is not None else None,
            chiral_sign=self.chiral_sign[item] if self.chiral_sign is not None else None,
        )

    def clone(self) -> "Section":
        return Section(
            values=self.values.clone(),
            coords=self.coords.clone(),
            log_vol=self.log_vol.clone(),
            valid_mask=self.valid_mask.clone(),
            se3_pos=self.se3_pos.clone() if self.se3_pos is not None else None,
            se3_quat=self.se3_quat.clone() if self.se3_quat is not None else None,
            chiral_sign=self.chiral_sign.clone() if self.chiral_sign is not None else None,
            is_uniform_valid=self.is_uniform_valid,
        )

    def to(
        self,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "Section":
        val = self.values.to(device=device, dtype=dtype) if dtype is not None else self.values.to(device=device)
        crd = self.coords.to(device=device)
        lv = self.log_vol.to(device=device, dtype=torch.float32)
        vm = self.valid_mask.to(device=device)
        sp = self.se3_pos.to(device=device) if self.se3_pos is not None else None
        sq = self.se3_quat.to(device=device) if self.se3_quat is not None else None
        cs = self.chiral_sign.to(device=device) if self.chiral_sign is not None else None
        return Section(
            values=val,
            coords=crd,
            log_vol=lv,
            valid_mask=vm,
            se3_pos=sp,
            se3_quat=sq,
            chiral_sign=cs,
            is_uniform_valid=self.is_uniform_valid,
        )

    def measure_weights(self, normalize: bool = True) -> torch.Tensor:
        """Computes non-negative cell measure weights `(B, N)` free of `0 * Inf = NaN` on masked slots."""
        acc_dt = scalar_accum_dtype(self.values.dtype)
        if normalize:
            probs, _, _ = _masked_log_vol_weights(self.log_vol, self.valid_mask, acc_dt, dim=-1, detach_shift=True)
            return probs
        lv = self.log_vol.to(acc_dt)
        safe_lv = torch.where(self.valid_mask, lv, torch.zeros_like(lv))
        return torch.where(self.valid_mask, torch.exp(safe_lv), torch.zeros_like(safe_lv))

    def integrate(self, normalize: bool = False) -> torch.Tensor:
        """Riemann-sum integral `sum_i mu_i h_i` (`normalize=False`) or expectation (`normalize=True`)."""
        w = self.measure_weights(normalize=normalize).unsqueeze(-1)
        return (promote_at_least_fp32(self.values) * w).sum(dim=1).to(self.values.dtype)

    def gather_tokens(
        self,
        indices: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> "Section":
        """Gathers token subset along `dim=1` for `(B, M)` or `(M,)` indices, zeroing masked `values`/`log_vol`."""
        bsz, seq_len, _ = self.values.shape
        dev = self.values.device
        idx = indices.to(device=dev, dtype=torch.int64)
        if idx.ndim == 1:
            idx = idx.unsqueeze(0).expand(bsz, -1)
        elif idx.ndim == 2:
            if idx.shape[0] == 1 and bsz > 1:
                idx = idx.expand(bsz, -1)
            elif idx.shape[0] != bsz:
                raise ValueError(
                    f"indices batch size {idx.shape[0]} does not match Section batch size {bsz}."
                )
        else:
            raise ValueError(f"indices must be 1D (M,) or 2D (B, M), got shape {tuple(idx.shape)}.")

        m_len = idx.shape[1]
        in_bounds = (idx >= 0) & (idx < seq_len)

        def _gather_dim1(field: torch.Tensor, safe_i: torch.Tensor) -> torch.Tensor:
            if seq_len == 0 or m_len == 0:
                return field.new_zeros((bsz, m_len, *field.shape[2:]))
            if field.ndim == 2:
                return torch.gather(field, 1, safe_i)
            exp_i = safe_i.view(bsz, m_len, *([1] * (field.ndim - 2))).expand(
                bsz, m_len, *field.shape[2:]
            )
            return torch.gather(field, 1, exp_i)

        safe_idx = idx.clamp(0, max(0, seq_len - 1))
        vm = (
            (_gather_dim1(self.valid_mask, safe_idx) & in_bounds)
            if (seq_len > 0 and m_len > 0)
            else torch.zeros((bsz, m_len), dtype=torch.bool, device=dev)
        )
        if valid_mask is not None:
            ext_vm = valid_mask.to(device=dev, dtype=torch.bool)
            if ext_vm.ndim == 1:
                ext_vm = ext_vm.unsqueeze(0).expand(bsz, -1)
            elif ext_vm.ndim == 2 and ext_vm.shape[0] == 1 and bsz > 1:
                ext_vm = ext_vm.expand(bsz, -1)
            elif ext_vm.ndim != 2 or ext_vm.shape != (bsz, m_len):
                raise ValueError(
                    f"valid_mask shape {tuple(ext_vm.shape)} incompatible with gathered shape {(bsz, m_len)}."
                )
            vm = vm & ext_vm

        val = _gather_dim1(self.values, safe_idx)
        crd = _gather_dim1(self.coords, safe_idx)
        lv = _gather_dim1(self.log_vol, safe_idx)

        val = torch.where(vm.unsqueeze(-1), val, torch.zeros_like(val))
        lv = torch.where(vm, lv, torch.zeros_like(lv))
        if crd.ndim == 2:
            crd = torch.where(in_bounds, crd, torch.zeros_like(crd))
        else:
            crd = torch.where(in_bounds.unsqueeze(-1), crd, torch.zeros_like(crd))

        sp: Optional[torch.Tensor] = None
        if self.se3_pos is not None:
            sp_raw = _gather_dim1(self.se3_pos, safe_idx)
            sp = torch.where(vm.unsqueeze(-1), sp_raw, torch.zeros_like(sp_raw))

        sq: Optional[torch.Tensor] = None
        if self.se3_quat is not None:
            sq_raw = _gather_dim1(self.se3_quat, safe_idx)
            ident_q = torch.zeros_like(sq_raw)
            ident_q[..., 0] = 1.0
            sq = torch.where(in_bounds.unsqueeze(-1), sq_raw, ident_q)

        cs: Optional[torch.Tensor] = None
        if self.chiral_sign is not None:
            cs_raw = _gather_dim1(self.chiral_sign, safe_idx)
            cs_mask = vm if cs_raw.ndim == 2 else vm.unsqueeze(-1)
            cs = torch.where(cs_mask, cs_raw, torch.zeros_like(cs_raw))

        return Section(
            values=val,
            coords=crd,
            log_vol=lv,
            valid_mask=vm,
            se3_pos=sp,
            se3_quat=sq,
            chiral_sign=cs,
            is_uniform_valid=False,
        )

    def repeat_batch(self, k_rep: int, *, batch_major: bool = False) -> "Section":
        """Repeats batch axis `k_rep` times (`(B, ...) -> (k_rep * B, ...)` or `(B * k_rep, ...)` when `batch_major=True`) (`Ch16`)."""
        kc = int(k_rep)
        if kc < 1:
            raise ValueError(f"k_rep must be >= 1, got {k_rep}.")
        if kc == 1:
            return self
        bsz = self.values.shape[0]

        def _rep(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if x is None or x.ndim == 0 or x.shape[0] != bsz:
                return x
            if batch_major:
                return x.unsqueeze(1).expand(bsz, kc, *x.shape[1:]).reshape(bsz * kc, *x.shape[1:])
            return x.unsqueeze(0).expand(kc, *x.shape).reshape(kc * bsz, *x.shape[1:])

        val_r = _rep(self.values)
        crd_r = _rep(self.coords)
        lv_r = _rep(self.log_vol)
        vm_r = _rep(self.valid_mask)
        assert val_r is not None and crd_r is not None and lv_r is not None and vm_r is not None
        return Section(
            values=val_r,
            coords=crd_r,
            log_vol=lv_r,
            valid_mask=vm_r,
            se3_pos=_rep(self.se3_pos),
            se3_quat=_rep(self.se3_quat),
            chiral_sign=_rep(self.chiral_sign),
            is_uniform_valid=self.is_uniform_valid,
        )


def build_grid_edges_2d(
    h_cells: int,
    w_cells: int,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """Constructs bidirectional 4-neighbor cellular-sheaf edge index `(2, E)` over an `(H, W)` grid (`Ch11B`)."""
    hc, wc = int(h_cells), int(w_cells)
    if hc < 1 or wc < 1:
        raise ValueError(f"h_cells and w_cells must be >= 1, got ({h_cells}, {w_cells}).")
    dev = torch.device("cpu") if device is None else torch.device(device)
    grid = torch.arange(hc * wc, device=dev, dtype=torch.int64).reshape(hc, wc)
    srcs: list[torch.Tensor] = []
    dsts: list[torch.Tensor] = []
    if hc > 1:
        u_v, d_v = grid[:-1, :].reshape(-1), grid[1:, :].reshape(-1)
        srcs.extend((u_v, d_v))
        dsts.extend((d_v, u_v))
    if wc > 1:
        l_h, r_h = grid[:, :-1].reshape(-1), grid[:, 1:].reshape(-1)
        srcs.extend((l_h, r_h))
        dsts.extend((r_h, l_h))
    if not srcs:
        return torch.zeros((2, 0), dtype=torch.int64, device=dev)
    return torch.stack((torch.cat(srcs, dim=0), torch.cat(dsts, dim=0)), dim=0).contiguous()


def sample_multiblock_jepa_masks(
    grid_shape: Tuple[int, ...],
    batch_size: int = 1,
    num_targets: int = 4,
    target_scale: Tuple[float, float] = (0.15, 0.25),
    aspect_ratio: Tuple[float, float] = (0.75, 1.5),
    device: Optional[torch.device | str] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Samples disjoint `(context_idx, target_idx)` multi-block JEPA masks over 1D, 2D, or 3D grids (`Ch12`).

    Supports 1D `(T,)`, 2D `(H, W)` (`I-JEPA`), and 3D `(T, H, W)` (`V-JEPA` spatiotemporal tubelets),
    returning dense rectangular `int64` index tensors of shapes `(B, M_ctx)` and `(B, M_tgt)` with
    `M_ctx >= 1`, `M_tgt >= 1`, and zero overlap per batch element.
    """
    dims = tuple(int(d) for d in grid_shape)
    ndim = len(dims)
    if ndim not in (1, 2, 3) or any(d < 1 for d in dims):
        raise ValueError(
            f"grid_shape must be a 1D, 2D, or 3D tuple of positive ints, got {grid_shape!r}."
        )
    n_total = math.prod(dims)
    if n_total < 2:
        raise ValueError(
            f"grid_shape={grid_shape!r} has only {n_total} token; at least 2 tokens are required."
        )
    bsz = int(batch_size)
    if bsz < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    n_blocks = max(1, int(num_targets))
    s_low, s_high = float(target_scale[0]), float(target_scale[1])
    if s_low <= 0.0 or s_low > s_high:
        raise ValueError(f"target_scale={target_scale!r} must satisfy 0 < min <= max.")
    ar_low, ar_high = float(aspect_ratio[0]), float(aspect_ratio[1])
    if ar_low <= 0.0 or ar_low > ar_high:
        raise ValueError(f"aspect_ratio={aspect_ratio!r} must satisfy 0 < min <= max.")

    out_dev = torch.device("cpu") if device is None else torch.device(device)
    work_dev = generator.device if generator is not None else out_dev

    log_ar_low = math.log(ar_low)
    log_ar_high = math.log(ar_high)
    u_scales = torch.empty((n_blocks,), device=work_dev, dtype=torch.float32).uniform_(
        s_low, s_high, generator=generator
    )
    u_log_ars = torch.empty((n_blocks,), device=work_dev, dtype=torch.float32).uniform_(
        log_ar_low, log_ar_high, generator=generator
    )

    tgt_flat = torch.zeros((bsz, n_total), dtype=torch.bool, device=work_dev)
    axes = [torch.arange(d, device=work_dev, dtype=torch.int64) for d in dims]

    for blk_idx in range(n_blocks):
        s_val = min(float(u_scales[blk_idx].item()), 1.0 - (1.0 / float(n_total)))
        ar_val = math.exp(float(u_log_ars[blk_idx].item()))

        if ndim == 1:
            t_dim = dims[0]
            b_sizes = [min(t_dim - 1, max(1, int(round(float(t_dim) * s_val))))]
        elif ndim == 2:
            h_dim, w_dim = dims[0], dims[1]
            area = float(n_total) * s_val
            bh = min(h_dim, max(1, int(round(math.sqrt(area * ar_val)))))
            bw = min(w_dim, max(1, int(round(math.sqrt(area / ar_val)))))
            if bh * bw >= n_total:
                if bh >= bw and bh > 1:
                    bh -= 1
                elif bw > 1:
                    bw -= 1
            b_sizes = [bh, bw]
        else:
            t_dim, h_dim, w_dim = dims[0], dims[1], dims[2]
            vol = float(n_total) * s_val
            bt = min(t_dim, max(1, int(round(float(t_dim) * (s_val ** (1.0 / 3.0))))))
            area_hw = vol / float(bt)
            bh = min(h_dim, max(1, int(round(math.sqrt(area_hw * ar_val)))))
            bw = min(w_dim, max(1, int(round(math.sqrt(area_hw / ar_val)))))
            b_sizes = [bt, bh, bw]
            if b_sizes[0] * b_sizes[1] * b_sizes[2] >= n_total:
                max_ax = max(range(3), key=lambda ax: b_sizes[ax])
                if b_sizes[max_ax] > 1:
                    b_sizes[max_ax] -= 1

        blk_mask = torch.ones((bsz, *dims), dtype=torch.bool, device=work_dev)
        for ax_i, (d_len, b_len) in enumerate(zip(dims, b_sizes)):
            starts = torch.randint(
                0, d_len - b_len + 1, (bsz,), device=work_dev, generator=generator
            )
            view_shape = [bsz] + [1] * ndim
            s_view = starts.view(*view_shape)
            ax_shape = [1] * (ndim + 1)
            ax_shape[ax_i + 1] = d_len
            coord_ax = axes[ax_i].view(*ax_shape)
            in_span = (coord_ax >= s_view) & (coord_ax < (s_view + b_len))
            blk_mask = blk_mask & in_span

        blk_flat = blk_mask.reshape(bsz, n_total)
        if blk_idx == 0:
            tgt_flat = blk_flat
        else:
            cand = tgt_flat | blk_flat
            would_saturate = cand.all(dim=-1, keepdim=True)
            tgt_flat = torch.where(would_saturate, tgt_flat, cand)

    ctx_flat = ~tgt_flat
    tgt_counts = tgt_flat.sum(dim=-1)
    ctx_counts = n_total - tgt_counts
    m_tgt = max(1, int(tgt_counts.amin().item()))
    m_ctx = max(1, int(ctx_counts.amin().item()))

    rand_key = torch.rand((bsz, n_total), device=work_dev, generator=generator)
    sentinel = torch.full_like(rand_key, 2.0)
    tgt_scores = torch.where(tgt_flat, rand_key, sentinel)
    ctx_scores = torch.where(ctx_flat, rand_key, sentinel)

    target_idx = tgt_scores.topk(m_tgt, dim=-1, largest=False).indices.sort(dim=-1).values
    context_idx = ctx_scores.topk(m_ctx, dim=-1, largest=False).indices.sort(dim=-1).values
    return context_idx.to(device=out_dev, dtype=torch.int64), target_idx.to(device=out_dev, dtype=torch.int64)


def _coalesce_cell_blocks(
    vals: torch.Tensor,
    coords: torch.Tensor,
    log_vol: torch.Tensor,
    valid_mask: torch.Tensor,
    preserve_fluctuations: bool = True,
    cumulant_rank: int = 1,
    cumulant_scale: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coalesces `(B, M, K, d)` child slots into `(B, M, d)` parent cells with rank-`r` cumulant splatting."""
    acc_dt = scalar_accum_dtype(vals.dtype)
    vf = promote_at_least_fp32(vals)
    cf = coords.to(acc_dt)
    probs, parent_lv, parent_valid = _masked_log_vol_weights(log_vol, valid_mask, acc_dt, dim=2)

    v_mean = (vf * probs.unsqueeze(-1)).sum(dim=2)
    c_mean = (cf * probs).sum(dim=2) if cf.ndim == 3 else (cf * probs.unsqueeze(-1)).sum(dim=2)

    k_slots = vf.shape[2]
    d_dim = vf.shape[-1]
    diff = vf - v_mean.unsqueeze(2)
    eff_rank = min(max(0, int(cumulant_rank)), max(0, k_slots - 1), d_dim)

    if eff_rank >= 1 and cumulant_scale != 0.0:
        # Extract rank-r orthonormal intra-cell covariance directions via DCT-II contrast modes
        slot_idx = torch.arange(k_slots, dtype=acc_dt, device=vf.device) + 0.5
        basis_dirs: list[torch.Tensor] = []
        captured_var_sum = torch.zeros(vf.shape[0], vf.shape[1], dtype=acc_dt, device=vf.device)
        for m_idx in range(eff_rank):
            stencil = torch.cos((math.pi * float(m_idx + 1) / float(k_slots)) * slot_idx).view(1, 1, k_slots, 1)
            cand = (diff * (probs.unsqueeze(-1) * stencil)).sum(dim=2)
            for prev_u in basis_dirs:
                cand = cand - (cand * prev_u).sum(dim=-1, keepdim=True) * prev_u
                cand = cand - (cand * prev_u).sum(dim=-1, keepdim=True) * prev_u
            u_m = safe_unit_normalize(cand, dim=-1)
            basis_dirs.append(u_m)
            proj_m = (diff * u_m.unsqueeze(2)).sum(dim=-1)
            captured_var_sum = captured_var_sum + (proj_m * proj_m * probs).sum(dim=2)
        var_per_dim = captured_var_sum / float(max(1, d_dim))
        parent_lv = torch.where(
            parent_valid,
            parent_lv + 0.5 * float(cumulant_scale) * var_per_dim,
            parent_lv,
        )

    if preserve_fluctuations and d_dim >= 2:
        fluct_sq = (scalar_norm_sq(diff, dim=-1) * probs).sum(dim=2, keepdim=True)
        ramp = torch.linspace(-1.0, 1.0, steps=k_slots, dtype=acc_dt, device=vf.device).view(1, 1, k_slots, 1)
        contrast = (diff * (probs.unsqueeze(-1) * ramp)).sum(dim=2)
        v_out = _add_orthogonal_fluctuation(v_mean, contrast, fluct_sq)
    else:
        v_out = v_mean

    v_out = torch.where(parent_valid.unsqueeze(-1), v_out, torch.zeros_like(v_out))
    out_lv_dt = scalar_accum_dtype(log_vol.dtype)
    return v_out.to(vals.dtype), c_mean.to(coords.dtype), parent_lv.to(out_lv_dt), parent_valid


def pushforward_rg(
    sec: Section,
    group_size: int = 2,
    preserve_fluctuations: bool = True,
    cumulant_rank: int = 1,
    cumulant_scale: float = 0.0,
) -> Section:
    """Metric-measure renormalization pushforward coalescing blocks of `group_size` slots (`Ch06B`, `Ch11A`)."""
    if group_size <= 1:
        return sec.clone()
    bsz, seq_len, d_model = sec.values.shape
    rem = seq_len % group_size
    if rem != 0:
        pad = group_size - rem
        vals = F.pad(sec.values, (0, 0, 0, pad))
        coords = F.pad(sec.coords, (0, pad) if sec.coords.ndim == 2 else (0, 0, 0, pad))
        lv = F.pad(sec.log_vol, (0, pad), value=0.0)
        vm = F.pad(sec.valid_mask, (0, pad), value=False)
    else:
        vals, coords, lv, vm = sec.values, sec.coords, sec.log_vol, sec.valid_mask

    n_coarse = vals.shape[1] // group_size
    vals_g = vals.reshape(bsz, n_coarse, group_size, d_model)
    coords_g = (
        coords.reshape(bsz, n_coarse, group_size)
        if coords.ndim == 2
        else coords.reshape(bsz, n_coarse, group_size, coords.shape[-1])
    )
    lv_g = lv.reshape(bsz, n_coarse, group_size)
    vm_g = vm.reshape(bsz, n_coarse, group_size)

    v_c, c_c, lv_c, vm_c = _coalesce_cell_blocks(
        vals_g,
        coords_g,
        lv_g,
        vm_g,
        preserve_fluctuations=preserve_fluctuations,
        cumulant_rank=cumulant_rank,
        cumulant_scale=cumulant_scale,
    )

    sp_c: Optional[torch.Tensor] = None
    sq_c: Optional[torch.Tensor] = None
    cs_c: Optional[torch.Tensor] = None
    if sec.se3_pos is not None or sec.se3_quat is not None or sec.chiral_sign is not None:
        acc_dt = scalar_accum_dtype(sec.values.dtype)
        probs, _, _ = _masked_log_vol_weights(lv_g, vm_g, acc_dt, dim=2)
        pad_len = n_coarse * group_size - seq_len

        def _coarse_weighted_mean(field: torch.Tensor) -> torch.Tensor:
            if field.ndim == 2:
                f_pad = F.pad(field, (0, pad_len)) if pad_len > 0 else field
                f_mean = (f_pad.to(acc_dt).reshape(bsz, n_coarse, group_size) * probs).sum(dim=2)
                return torch.where(vm_c, f_mean, torch.zeros_like(f_mean)).to(field.dtype)
            f_pad = F.pad(field, (0, 0, 0, pad_len)) if pad_len > 0 else field
            f_mean = (f_pad.to(acc_dt).reshape(bsz, n_coarse, group_size, -1) * probs.unsqueeze(-1)).sum(dim=2)
            return torch.where(vm_c.unsqueeze(-1), f_mean, torch.zeros_like(f_mean)).to(field.dtype)

        if sec.se3_pos is not None:
            sp_c = _coarse_weighted_mean(sec.se3_pos)

        if sec.se3_quat is not None:
            sq_pad = F.pad(sec.se3_quat, (0, 0, 0, pad_len)) if pad_len > 0 else sec.se3_quat
            sq_g = sq_pad.to(acc_dt).reshape(bsz, n_coarse, group_size, 4)
            first_idx = vm_g.to(torch.int64).argmax(dim=2, keepdim=True).unsqueeze(-1).expand(-1, -1, 1, 4)
            anchor_q = torch.gather(sq_g, 2, first_idx)
            hemi_sign = torch.where((sq_g * anchor_q).sum(dim=-1, keepdim=True) < 0.0, -1.0, 1.0)
            q_mean = (sq_g * hemi_sign * probs.unsqueeze(-1)).sum(dim=2)
            sq_c = quat_normalize_s3(q_mean).to(sec.se3_quat.dtype)

        if sec.chiral_sign is not None:
            cs_c = _coarse_weighted_mean(sec.chiral_sign)

    return Section(
        values=v_c,
        coords=c_c,
        log_vol=lv_c,
        valid_mask=vm_c,
        se3_pos=sp_c,
        se3_quat=sq_c,
        chiral_sign=cs_c,
    )


def pullback_rg(
    coarse_sec: Section,
    fine_template: Section,
    group_size: int = 2,
    is_causal: bool = False,
) -> Section:
    """Pulls a coarse `Section` back onto the fine index space of `fine_template` (`Ch06B`, `Ch11A`).

    When `is_causal=True`, uses completed-chunk index `floor((t + 1) / group_size) - 1`, adding
    `0` coarse delta for `t < group_size - 1` and adding `coarse_sec.values[:, c_causal(t)]` onto
    `fine_template.values[:, t]` with zero future information leakage (`Ch06B`).
    """
    bsz, fine_len, d_model = fine_template.values.shape
    b_sz = max(1, int(group_size))
    if is_causal:
        t_idx = torch.arange(fine_len, device=fine_template.values.device, dtype=torch.int64)
        c_causal = (torch.div(t_idx + 1, b_sz, rounding_mode="floor") - 1).unsqueeze(0).expand(bsz, -1)
        pulled_vals = _gather_bounded_rows(
            coarse_sec.values, c_causal, fine_template.values.dtype, fine_values=fine_template.values
        )
    else:
        coarse_rep = (
            coarse_sec.values.unsqueeze(2)
            .expand(bsz, -1, b_sz, d_model)
            .reshape(bsz, -1, d_model)
            .to(fine_template.values.dtype)
        )
        if coarse_rep.shape[1] < fine_len:
            coarse_rep = F.pad(coarse_rep, (0, 0, 0, fine_len - coarse_rep.shape[1]))
        pulled_vals = coarse_rep[:, :fine_len, :]

    pulled_vals = torch.where(
        fine_template.valid_mask.unsqueeze(-1), pulled_vals, torch.zeros_like(pulled_vals)
    )
    return fine_template.replace_values(pulled_vals)


def _shift_right_bool(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= x.shape[-1]:
        return torch.zeros_like(x)
    return F.pad(x[:, :-k], (k, 0), value=False)


def compute_utf8_span_layout(
    byte_ids: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    max_span: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefix-causal 4-byte-lookback UTF-8 codepoint & trailing-delimiter span layout (`Ch10D`, `Ch06B`)."""
    bsz, t_bytes = byte_ids.shape
    device = byte_ids.device
    if valid_mask is None:
        valid_mask = torch.ones(bsz, t_bytes, dtype=torch.bool, device=device)
    if t_bytes == 0:
        empty_bool = torch.zeros(bsz, 0, dtype=torch.bool, device=device)
        empty_id = torch.zeros(bsz, 0, dtype=torch.int64, device=device)
        return empty_bool, empty_bool.clone(), empty_id

    b = byte_ids.to(torch.int64) & 0xFF
    is_ascii_or_inv = ((b & 0x80) == 0) | (b >= 0xF8)
    is_lead2 = ((b & 0xE0) == 0xC0) & valid_mask
    is_lead3 = ((b & 0xF0) == 0xE0) & valid_mask
    is_lead4 = ((b & 0xF8) == 0xF0) & valid_mask
    is_raw_cont = ((b & 0xC0) == 0x80) & valid_mask

    sh1_raw_cont = _shift_right_bool(is_raw_cont, 1)
    end2 = is_raw_cont & _shift_right_bool(is_lead2, 1)
    end3 = is_raw_cont & sh1_raw_cont & _shift_right_bool(is_lead3, 2)
    end4 = is_raw_cont & sh1_raw_cont & _shift_right_bool(is_raw_cont, 2) & _shift_right_bool(is_lead4, 3)
    mid_cont = is_raw_cont & (
        _shift_right_bool(is_lead3 | is_lead4, 1) | (sh1_raw_cont & _shift_right_bool(is_lead4, 2))
    )
    orphan_cont = is_raw_cont & (~(end2 | end3 | end4 | mid_cont))
    cp_end = valid_mask & (is_ascii_or_inv | end2 | end3 | end4 | orphan_cont)

    is_delim = ((b <= 32) | (b == 44) | (b == 46) | (b == 58) | (b == 59)) & valid_mask
    cp_cum = cp_end.to(torch.int64).cumsum(dim=-1)
    delim_close = cp_end & is_delim
    prev_delim_cp = F.pad(
        torch.where(delim_close[:, :-1], cp_cum[:, :-1], torch.zeros_like(cp_cum[:, :-1])),
        (1, 0),
        value=0,
    )
    k_t = cp_cum - torch.cummax(prev_delim_cp, dim=-1).values
    max_s = max(1, int(max_span))
    span_closed = cp_end & (is_delim | ((k_t > 0) & ((k_t % max_s) == 0)))

    closed_before = _shift_right_bool(span_closed, 1).to(torch.int64).cumsum(dim=-1)
    span_id = torch.cummax(
        torch.where(valid_mask, closed_before, torch.zeros_like(closed_before)), dim=-1
    ).values
    first_valid = valid_mask & (valid_mask.to(torch.int64).cumsum(dim=-1) == 1)
    prev_sid = F.pad(span_id[:, :-1], (1, 0), value=-1)
    span_start = valid_mask & (first_valid | (span_id > prev_sid))
    return span_start, span_closed, span_id


def pushforward_utf8_spans(
    byte_ids: torch.Tensor,
    byte_values: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    log_vol: Optional[torch.Tensor] = None,
    max_span: int = 8,
    preserve_fluctuations: bool = True,
    max_spans: Optional[int] = None,
    compact: bool = False,
    coord_offset: int | float | torch.Tensor = 0,
) -> Tuple[Section, torch.Tensor]:
    """Vectorized UTF-8 codepoint & whitespace span pushforward (`Ch11A`)."""
    bsz, t_bytes = byte_ids.shape
    device = byte_ids.device
    d_model = byte_values.shape[-1]
    if valid_mask is None:
        valid_mask = torch.ones(bsz, t_bytes, dtype=torch.bool, device=device)
    if log_vol is None:
        log_vol = torch.zeros(bsz, t_bytes, dtype=torch.float32, device=device)

    if t_bytes == 0:
        empty_sec = Section(
            values=byte_values[:, :0, :],
            coords=fp64_solver_zeros(bsz, 0, device=device),
            log_vol=torch.zeros(bsz, 0, dtype=torch.float32, device=device),
            valid_mask=torch.zeros(bsz, 0, dtype=torch.bool, device=device),
        )
        empty_id = torch.zeros(bsz, 0, dtype=torch.int64, device=device)
        empty_id._utf8_span_closed = torch.zeros(bsz, 0, dtype=torch.bool, device=device)  # type: ignore[attr-defined]
        return empty_sec, empty_id

    pos = torch.arange(t_bytes, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    _, span_closed, span_id = compute_utf8_span_layout(
        byte_ids, valid_mask=valid_mask, max_span=max_span
    )

    # Default n_spans = t_bytes preserves static device shapes; compact=True trims to a 32-aligned active cap
    if compact:
        actual_spans = int(span_id.amax().item()) + 1
        rounded_spans = ((actual_spans + 31) // 32) * 32
        if max_spans is not None:
            rounded_spans = min(rounded_spans, max(1, int(max_spans)))
        n_spans = max(1, min(t_bytes, rounded_spans))
    elif max_spans is not None:
        n_spans = max(1, min(t_bytes, int(max_spans)))
    else:
        n_spans = t_bytes

    eff_valid = (valid_mask & (span_id < n_spans)) if n_spans < t_bytes else valid_mask
    safe_sid = span_id.clamp(0, n_spans - 1) if n_spans < t_bytes else span_id

    acc_dt = scalar_accum_dtype(byte_values.dtype)
    vf = promote_at_least_fp32(byte_values)
    lv = log_vol.to(acc_dt)
    safe_lv = torch.where(eff_valid, lv, torch.zeros_like(lv))

    masked_lv = torch.where(eff_valid, safe_lv, torch.full_like(safe_lv, -1e30))
    span_max_lv = torch.full((bsz, n_spans), -1e30, dtype=acc_dt, device=device)
    span_max_lv.scatter_reduce_(1, safe_sid, masked_lv, reduce="amax", include_self=True)
    span_valid_i32 = torch.zeros((bsz, n_spans), dtype=torch.int32, device=device)
    span_valid_i32.scatter_reduce_(1, safe_sid, eff_valid.to(torch.int32), reduce="amax", include_self=True)
    span_valid = span_valid_i32 > 0

    safe_span_shift = torch.where(span_valid, span_max_lv, torch.zeros_like(span_max_lv))
    gathered_shift = torch.gather(safe_span_shift, 1, safe_sid)
    shifted_byte_lv = torch.where(eff_valid, safe_lv - gathered_shift, torch.zeros_like(safe_lv))
    w_byte = torch.where(eff_valid, torch.exp(shifted_byte_lv), torch.zeros_like(safe_lv))

    span_w_sum = torch.zeros((bsz, n_spans), dtype=acc_dt, device=device)
    span_w_sum.scatter_add_(1, safe_sid, w_byte)
    span_lv = torch.where(
        span_valid,
        safe_span_shift + torch.log(span_w_sum.clamp_min(1e-30)),
        torch.zeros_like(span_w_sum),
    )

    byte_prob = w_byte / torch.gather(span_w_sum.clamp_min(1e-30), 1, safe_sid)
    if isinstance(coord_offset, (int, float)):
        shifted_pos = to_fp64_solver(pos) + (float(coord_offset) + 0.5)
    else:
        off_t = to_fp64_solver(torch.as_tensor(coord_offset, device=device))
        if off_t.ndim == 1 and off_t.shape[0] == bsz:
            off_t = off_t.unsqueeze(-1)
        shifted_pos = to_fp64_solver(pos) + off_t + 0.5
    span_coords = fp64_solver_zeros(bsz, n_spans, device=device)
    span_coords.scatter_add_(1, safe_sid, shifted_pos * to_fp64_solver(byte_prob))

    span_vals = torch.zeros((bsz, n_spans, d_model), dtype=acc_dt, device=device)
    idx_3d = safe_sid.unsqueeze(-1).expand(-1, -1, d_model)
    span_vals.scatter_add_(1, idx_3d, vf * byte_prob.unsqueeze(-1))

    if preserve_fluctuations and d_model >= 2:
        diff = vf - torch.gather(span_vals, 1, idx_3d)
        fluct_sq = torch.zeros((bsz, n_spans), dtype=acc_dt, device=device)
        fluct_sq.scatter_add_(1, safe_sid, scalar_norm_sq(diff, dim=-1) * byte_prob)

        span_start_pos = torch.full((bsz, n_spans), t_bytes, dtype=torch.int64, device=device)
        span_start_pos.scatter_reduce_(
            1,
            safe_sid,
            torch.where(eff_valid, pos, torch.full_like(pos, t_bytes)),
            reduce="amin",
            include_self=True,
        )
        rel_offset = (pos - torch.gather(span_start_pos, 1, safe_sid)).to(acc_dt) - 0.5
        contrast = torch.zeros((bsz, n_spans, d_model), dtype=acc_dt, device=device)
        contrast.scatter_add_(1, idx_3d, diff * (byte_prob * rel_offset).unsqueeze(-1))
        span_vals = _add_orthogonal_fluctuation(span_vals, contrast, fluct_sq.unsqueeze(-1))

    span_vals = torch.where(span_valid.unsqueeze(-1), span_vals, torch.zeros_like(span_vals))
    sec = Section(
        values=span_vals.to(byte_values.dtype),
        coords=span_coords,
        log_vol=span_lv.to(torch.float32),
        valid_mask=span_valid,
    )
    span_id._utf8_span_closed = span_closed  # type: ignore[attr-defined]
    return sec, span_id


def pullback_utf8_spans(
    span_sec: Section,
    byte_to_span_idx: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    fine_values: Optional[torch.Tensor] = None,
    is_causal: bool = False,
    span_closed: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Pulls span-level fiber vectors `(B, N_spans, d)` back to byte resolution `(B, T_bytes, d)`.

    When `is_causal=True`, gathers completed spans `byte_to_span_idx - (~span_closed)` (falling back
    to `byte_to_span_idx - 1` when closure metadata is absent) and adds onto `fine_values` when
    supplied so `d(out[:, t]) / d(in[:, s]) == 0` for all `s > t`.
    """
    out_dtype = fine_values.dtype if fine_values is not None else span_sec.values.dtype
    if is_causal:
        sc = span_closed if span_closed is not None else getattr(byte_to_span_idx, "_utf8_span_closed", None)
        row_idx = (
            byte_to_span_idx.to(torch.int64) - (~sc.to(torch.bool)).to(torch.int64)
            if sc is not None
            else byte_to_span_idx.to(torch.int64) - 1
        )
    else:
        row_idx = byte_to_span_idx.to(torch.int64)
    pulled = _gather_bounded_rows(span_sec.values, row_idx, out_dtype, fine_values=fine_values)
    if valid_mask is not None:
        pulled = torch.where(valid_mask.unsqueeze(-1), pulled, torch.zeros_like(pulled))
    return pulled


def calibrate_multimodal_log_vol(
    sections: Sequence[Section],
    target_mass_ratios: Optional[Sequence[float]] = None,
) -> list[Section]:
    """Calibrates cross-modal `log_vol` offsets so concatenated sections share balanced partition mass (`Ch11A`)."""
    if len(sections) == 0:
        return []
    n_mod = len(sections)
    ratios = [1.0 / float(n_mod)] * n_mod if target_mass_ratios is None else list(target_mass_ratios)
    tot_r = sum(ratios)
    out: list[Section] = []
    for sec, r in zip(sections, ratios):
        cur_mass = sec.measure_weights(normalize=False).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        desired = max(1e-12, float(r) / max(1e-12, tot_r))
        shift = torch.log(torch.as_tensor(desired, dtype=torch.float32, device=sec.log_vol.device)) - torch.log(
            cur_mass.to(torch.float32)
        )
        new_lv = torch.where(sec.valid_mask, sec.log_vol + shift, sec.log_vol)
        out.append(dataclasses.replace(sec, log_vol=new_lv, is_uniform_valid=False))
    return out


def markov_oversmoothing_restitution(
    x_smoothed: torch.Tensor,
    x_anchor: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    restitution: float = 0.25,
) -> torch.Tensor:
    """Restores orthogonal high-frequency variation eroded by repeated Markov averaging (`Ch11A`)."""
    dtype = x_smoothed.dtype
    acc_dt = scalar_accum_dtype(dtype)
    xa = x_anchor.to(dtype)
    xs_f = promote_at_least_fp32(x_smoothed)
    xa_f = promote_at_least_fp32(xa)
    if valid_mask is not None:
        m_acc = valid_mask.to(acc_dt).unsqueeze(-1)
        denom = m_acc.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean_s = ((xs_f * m_acc).sum(dim=1, keepdim=True) / denom).to(dtype)
        mean_a = ((xa_f * m_acc).sum(dim=1, keepdim=True) / denom).to(dtype)
        high_freq = ((xa - mean_a) - (x_smoothed - mean_s)) * valid_mask.to(dtype).unsqueeze(-1)
    else:
        mean_s = xs_f.mean(dim=1, keepdim=True).to(dtype)
        mean_a = xa_f.mean(dim=1, keepdim=True).to(dtype)
        high_freq = (xa - mean_a) - (x_smoothed - mean_s)
    return x_smoothed + float(restitution) * high_freq


def multi_hop_join_log_cardinality(parent_fanout_counts: torch.Tensor) -> torch.Tensor:
    """Exact `-log(fanout)` cocycle correction canceling multi-hop relational join inflation (`Ch11B`)."""
    return -torch.log(parent_fanout_counts.to(torch.float32).clamp_min(1.0))


class TokenIngress(nn.Module):
    """Discrete token embedding ingress producing unit-RMS-calibrated `Section`s (`Ch11A`, `Ch17`)."""

    def __init__(self, vocab_size: int, d_model: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.embed = nn.Embedding(self.vocab_size, self.d_model)
        nn.init.normal_(self.embed.weight, mean=0.0, std=1.0 / math.sqrt(float(self.d_model)))
        self.embed.weight._conserver_adam_only = True  # type: ignore[attr-defined]

    def forward(
        self,
        input_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        coords: Optional[torch.Tensor] = None,
        log_vol: Optional[torch.Tensor] = None,
    ) -> Section:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        vals = self.embed(input_ids) * math.sqrt(float(self.d_model))
        if coords is None:
            coords = torch.arange(seq_len, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
        is_uni = (log_vol is None) and (valid_mask is None)
        if log_vol is None:
            log_vol = torch.zeros(bsz, seq_len, device=device, dtype=torch.float32)
        if valid_mask is None:
            valid_mask = torch.ones(bsz, seq_len, device=device, dtype=torch.bool)
        return Section(
            values=vals,
            coords=coords,
            log_vol=log_vol,
            valid_mask=valid_mask,
            is_uniform_valid=is_uni,
        )


class ByteSpanIngress(nn.Module):
    """Tokenizer-free UTF-8 byte ingress dynamically coalescing codepoint/word spans (`Ch11A`)."""

    def __init__(
        self,
        d_model: int,
        max_span: int = 8,
        max_spans: Optional[int] = None,
        compact: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.max_span = int(max_span)
        self.max_spans = None if max_spans is None else int(max_spans)
        self.compact = bool(compact)
        self.byte_embed = nn.Embedding(256, self.d_model)
        self.offset_embed = nn.Embedding(max(64, 4 * self.max_span), self.d_model)
        nn.init.normal_(self.byte_embed.weight, std=1.0 / math.sqrt(float(self.d_model)))
        nn.init.normal_(self.offset_embed.weight, std=0.2 / math.sqrt(float(self.d_model)))
        self.byte_embed.weight._conserver_adam_only = True  # type: ignore[attr-defined]
        self.offset_embed.weight._conserver_adam_only = True  # type: ignore[attr-defined]

    def forward(
        self,
        byte_ids: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        max_spans: Optional[int] = None,
        compact: Optional[bool] = None,
        log_vol: Optional[torch.Tensor] = None,
        coord_offset: int | float | torch.Tensor = 0,
    ) -> Tuple[Section, torch.Tensor]:
        bsz, t_bytes = byte_ids.shape
        pos = torch.arange(t_bytes, device=byte_ids.device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
        span_start, _, _ = compute_utf8_span_layout(
            byte_ids, valid_mask=valid_mask, max_span=self.max_span
        )
        if t_bytes > 0:
            span_start_pos = torch.cummax(
                torch.where(span_start, pos, torch.zeros_like(pos)), dim=-1
            ).values
            off_idx = (pos - span_start_pos).clamp_min(0) % self.offset_embed.num_embeddings
        else:
            off_idx = pos
        byte_vals = (self.byte_embed(byte_ids.clamp(0, 255)) + self.offset_embed(off_idx)) * math.sqrt(
            float(self.d_model)
        )
        eff_max_spans = self.max_spans if max_spans is None else max_spans
        eff_compact = self.compact if compact is None else bool(compact)
        return pushforward_utf8_spans(
            byte_ids,
            byte_vals,
            valid_mask=valid_mask,
            log_vol=log_vol,
            max_span=self.max_span,
            max_spans=eff_max_spans,
            compact=eff_compact,
            coord_offset=coord_offset,
        )


from conserver.multimodal_ingresses import (  # noqa: E402
    AudioFieldIngress,
    ImageQuadtreeIngress,
    QuadtreeFieldIngress,
    RelationalTableIngress,
    SimplexMeshIngress,
    VideoTubeletIngress,
)
