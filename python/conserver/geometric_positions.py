"""Geometric bundle connections, modular binary-turn RoPE, Spin(4), SE(3), and graph encodings.

Monograph & Lean 4 Alignment:
- `Conserver/Part3BlockInternals/Ch10A_BundleConnectionsAndSSM.lean`
  (`BandedRotaryEmbedding`, `apply_banded_rope`, `Spin4Connection`)
- `Conserver/Part4SheavesAndWorldModels/Ch11B_CellularSheavesAndRelationalModalities.lean`
  (`append_se3_protein_ipa_channels`, `project_hyperbolic_lorentz_qk`, `rwse_return_probs`,
   `laplacian_spectral_kernel_features`, `simplex_mesh_volume_weights`)
- `Conserver/Part7SiliconAndClassical/Ch18_HardwareAndNumericCoDesign.lean`
  (`TurnU32`, `binary_turn_modular_phase_exact_infinite_horizon_rope`)
- `Conserver/Verification/FloatNumerics.lean` (`binaryTurnRoPE2DF`)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver.orthogonal_retraction import (
    fp64_solver_arange,
    fp64_solver_eye,
    fp64_solver_full,
    fp64_solver_zeros,
    promote_at_least_fp32,
    safe_unit_normalize,
    scalar_accum_dtype,
    scalar_norm_sq,
    to_fp64_solver,
)

_TWO_PI: float = 2.0 * math.pi
_U32_MOD: int = 1 << 32
_U32_MASK: int = _U32_MOD - 1
_CONT_COORD_SUBTICKS: float = 65536.0  # 2^16 sub-ticks per unit coordinate for continuous fields


def _mul_mod_u32(a_i64: torch.Tensor, b_i64: torch.Tensor) -> torch.Tensor:
    """Computes `(a_i64 * b_i64) mod 2^32` using 16-bit limbs without signed `int64` overflow."""
    a = a_i64 & _U32_MASK
    b = b_i64 & _U32_MASK
    a_lo = a & 0xFFFF
    a_hi = (a >> 16) & 0xFFFF
    lo_prod = a_lo * b
    hi_prod = ((a_hi * b) & 0xFFFF) << 16
    return (lo_prod + hi_prod) & _U32_MASK


def _continuous_to_turns_u32(positions: torch.Tensor, freq_i64: torch.Tensor) -> torch.Tensor:
    """Maps continuous coordinates and `u32` frequencies to modular `u32` turns without `int64` overflow."""
    pos_f64 = to_fp64_solver(positions)
    pos_floor = torch.floor(pos_f64)
    frac_sub = torch.round((pos_f64 - pos_floor) * _CONT_COORD_SUBTICKS).to(torch.int64)
    pos_int_u32 = torch.remainder(pos_floor, float(_U32_MOD)).to(torch.int64) & _U32_MASK
    freq_u32 = freq_i64 & _U32_MASK
    int_turns = _mul_mod_u32(pos_int_u32, freq_u32)
    frac_turns = torch.div(frac_sub * freq_u32, int(_CONT_COORD_SUBTICKS), rounding_mode="floor") & _U32_MASK
    return (int_turns + frac_turns) & _U32_MASK


def _positions_to_turns_u32(pos_aligned: torch.Tensor, freq_i64: torch.Tensor) -> torch.Tensor:
    if pos_aligned.dtype in (torch.int32, torch.int64):
        return _mul_mod_u32(torch.remainder(pos_aligned.to(torch.int64), _U32_MOD), freq_i64)
    return _continuous_to_turns_u32(pos_aligned, freq_i64)


def _rotate_pairs(xp: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    c = cos_t.to(xp.dtype)
    s = sin_t.to(xp.dtype)
    x0, x1 = xp[..., 0], xp[..., 1]
    return torch.stack((c * x0 - s * x1, s * x0 + c * x1), dim=-1)


def _band_freqs(base: float, band_rank: torch.Tensor, n_bands_axis: int) -> Tuple[torch.Tensor, torch.Tensor]:
    freq_rad = 1.0 / (base ** (to_fp64_solver(band_rank) / float(max(1, n_bands_axis))))
    freq_u32 = torch.clamp(torch.round((freq_rad / _TWO_PI) * float(_U32_MOD)), min=1.0).to(torch.int64)
    return freq_rad, freq_u32


class TurnU32:
    """Exact 32-bit unsigned modular binary-turn phase accumulator (`k / 2^32` turns, `Ch18`).

    Eliminates catastrophic `FP32`/`BF16` `mod 2*pi` precision loss at infinite sequence horizons
    (`t -> 10^12+`) by representing angles in hardware-exact modular integer turns. Supports both
    integer step indices and continuous physical coordinates via split integer/sub-tick reduction.
    """

    def __init__(self, ticks_u32: torch.Tensor) -> None:
        self.ticks = ticks_u32.to(torch.int64) & _U32_MASK

    @classmethod
    def from_positions(
        cls,
        positions: torch.Tensor,
        freq_turns_u32: torch.Tensor,
    ) -> "TurnU32":
        """Computes `(positions * freq_turns_u32) mod 2^32` without floating-point drift or `int64` overflow."""
        return cls(_positions_to_turns_u32(positions.unsqueeze(-1), freq_turns_u32.to(torch.int64)))

    def advance(self, delta_ticks: torch.Tensor | int) -> "TurnU32":
        delta_u32 = (
            (delta_ticks & _U32_MASK)
            if isinstance(delta_ticks, int)
            else (delta_ticks.to(torch.int64) & _U32_MASK)
        )
        return TurnU32((self.ticks + delta_u32) & _U32_MASK)

    def to_symmetric_radians(self) -> torch.Tensor:
        """Maps modular `u32` turns `[0, 2^32)` into symmetric `[-pi, pi)` radians in `FP64`."""
        frac = to_fp64_solver(self.ticks) * (1.0 / float(_U32_MOD))
        frac_sym = torch.where(frac >= 0.5, frac - 1.0, frac)
        return frac_sym * _TWO_PI


def binary_turn_rope_2d(
    t: int | torch.Tensor,
    k: int | torch.Tensor,
    w_bits: int,
    x: torch.Tensor,
) -> torch.Tensor:
    """Exact `W`-bit binary-turn planar rotation matching `binaryTurnRoPE2DF` (`FloatNumerics.lean`)."""
    m_mod = 1 << int(w_bits)
    t_i64 = torch.remainder(torch.as_tensor(t, dtype=torch.int64, device=x.device), m_mod)
    k_i64 = torch.remainder(torch.as_tensor(k, dtype=torch.int64, device=x.device), m_mod)
    theta = _TWO_PI * (to_fp64_solver((t_i64 * k_i64) % m_mod) / float(m_mod))
    return _rotate_pairs(x, torch.cos(theta), torch.sin(theta))


def apply_banded_rope(
    x: torch.Tensor,
    cos_theta: torch.Tensor,
    sin_theta: torch.Tensor,
) -> torch.Tensor:
    """Applies planar `SO(2)` rotations `(cos_theta, sin_theta)` natively in `x.dtype`."""
    xp = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    return _rotate_pairs(xp, cos_theta, sin_theta).flatten(-2)


class BandedRotaryEmbedding(nn.Module):
    """Multi-axial `SO(2)^B` rotary connection supporting 1D/2D/3D/ND coordinates (`Ch10A`, `Ch18`)."""

    def __init__(
        self,
        rot_dim: int,
        base: float = 10000.0,
        use_binary_turns: bool = False,
        n_bands: Optional[int] = None,
        coord_scale: float = 1.0,
    ) -> None:
        super().__init__()
        if rot_dim < 0 or rot_dim % 2 != 0:
            raise ValueError(f"rot_dim must be a non-negative even integer, got {rot_dim}.")
        self.rot_dim = int(rot_dim)
        self.n_pairs = self.rot_dim // 2
        self.base = float(base)
        self.use_binary_turns = bool(use_binary_turns)
        self.coord_scale = float(coord_scale)
        if n_bands is None:
            self.n_bands = self.n_pairs
        else:
            if self.n_pairs > 0 and (n_bands < 1 or self.n_pairs % n_bands != 0):
                raise ValueError(f"n_bands={n_bands} must divide n_pairs={self.n_pairs}.")
            self.n_bands = int(n_bands)

        if self.n_pairs > 0:
            pairs_per_band = max(1, self.n_pairs // max(1, self.n_bands))
            band_idx = torch.div(
                torch.arange(self.n_pairs, dtype=torch.int64), pairs_per_band, rounding_mode="floor"
            )
            inv_freq, freq_turns = _band_freqs(self.base, band_idx, self.n_bands)
        else:
            inv_freq = fp64_solver_zeros(0)
            freq_turns = torch.zeros(0, dtype=torch.int64)

        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("freq_turns_u32", freq_turns, persistent=False)
        self._axis_freq_cache: Optional[Tuple[int, torch.device, torch.Tensor, torch.Tensor, torch.Tensor]] = None

    def train(self, mode: bool = True) -> "BandedRotaryEmbedding":
        self._axis_freq_cache = None
        return super().train(mode)

    def _apply(self, fn):
        self._axis_freq_cache = None
        return super()._apply(fn)

    def _get_multiaxis_freqs(
        self, coord_dim: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._axis_freq_cache is not None:
            c_dim, c_dev, ax_idx, f_rad, f_u32 = self._axis_freq_cache
            if c_dim == coord_dim and c_dev == device:
                return ax_idx, f_rad, f_u32
        eff_bands = max(1, self.n_bands)
        pairs_per_band = max(1, self.n_pairs // eff_bands)
        band_id = torch.div(
            torch.arange(self.n_pairs, device=device), pairs_per_band, rounding_mode="floor"
        )
        axis_idx = band_id % coord_dim
        band_rank = torch.div(band_id, coord_dim, rounding_mode="floor")
        bands_per_axis = max(1, math.ceil(float(eff_bands) / float(coord_dim)))
        freq_rad, freq_u32 = _band_freqs(self.base, band_rank, bands_per_axis)
        self._axis_freq_cache = (coord_dim, device, axis_idx, freq_rad, freq_u32)
        return axis_idx, freq_rad, freq_u32

    def cos_sin(
        self,
        coords: torch.Tensor,
        out_dtype: torch.dtype = torch.float32,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes `(cos, sin)` tables of shape `(B, 1, T, rot_dim // 2)` from `coords`."""
        if self.n_pairs == 0:
            bsz, seq_len = coords.shape[0], coords.shape[1]
            empty = torch.zeros(bsz, 1, seq_len, 0, dtype=out_dtype, device=coords.device)
            return empty, empty

        coords_3d = coords.unsqueeze(-1) if coords.ndim == 2 else coords
        coord_dim = coords_3d.shape[-1]

        if coord_dim == 1:
            pos_per_pair = coords_3d[..., 0:1]
            freq_rad, freq_u32 = self.inv_freq, self.freq_turns_u32
        else:
            axis_idx, freq_rad, freq_u32 = self._get_multiaxis_freqs(coord_dim, coords.device)
            pos_per_pair = coords_3d.index_select(dim=-1, index=axis_idx)

        if self.coord_scale != 1.0:
            pos_per_pair = to_fp64_solver(pos_per_pair) * self.coord_scale

        if self.use_binary_turns:
            theta = TurnU32(_positions_to_turns_u32(pos_per_pair, freq_u32)).to_symmetric_radians()
        else:
            raw_phase = to_fp64_solver(pos_per_pair) * freq_rad
            theta = torch.remainder(raw_phase + math.pi, _TWO_PI) - math.pi

        cos_t = torch.cos(theta).to(out_dtype).unsqueeze(1)
        sin_t = torch.sin(theta).to(out_dtype).unsqueeze(1)
        return cos_t, sin_t

    def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        if self.n_pairs == 0:
            return x
        cos_t, sin_t = self.cos_sin(coords, out_dtype=x.dtype)
        return apply_banded_rope(x, cos_t, sin_t)


def quat_normalize_s3(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Projects `(..., 4)` quaternions onto the unit 3-sphere `S^3` (defaulting `0 -> [1, 0, 0, 0]`)."""
    qf = promote_at_least_fp32(q)
    norm_sq = scalar_norm_sq(qf, dim=-1, keepdim=True)
    active = norm_sq > (eps * eps)
    inv_norm = torch.rsqrt(torch.where(active, norm_sq, torch.ones_like(norm_sq)))
    unit = qf * inv_norm
    ident = torch.zeros_like(unit)
    ident[..., 0] = 1.0
    return torch.where(active, unit, ident).to(q.dtype)


def quat_to_left_mat4(q: torch.Tensor) -> torch.Tensor:
    """Maps unit quaternions `(..., 4)` to `4x4` left-isoclinic `SO(4)` matrices (`v -> q v`, `Ch10A`)."""
    qu = quat_normalize_s3(q)
    w, x, y, z = qu[..., 0], qu[..., 1], qu[..., 2], qu[..., 3]
    r0 = torch.stack((w, -x, -y, -z), dim=-1)
    r1 = torch.stack((x, w, -z, y), dim=-1)
    r2 = torch.stack((y, z, w, -x), dim=-1)
    r3 = torch.stack((z, -y, x, w), dim=-1)
    return torch.stack((r0, r1, r2, r3), dim=-2)


def quat_to_right_mat4(q: torch.Tensor) -> torch.Tensor:
    """Maps unit quaternions `(..., 4)` to `4x4` right-isoclinic `SO(4)` matrices (`v -> v q`, `Ch10A`)."""
    qu = quat_normalize_s3(q)
    w, x, y, z = qu[..., 0], qu[..., 1], qu[..., 2], qu[..., 3]
    r0 = torch.stack((w, -x, -y, -z), dim=-1)
    r1 = torch.stack((x, w, z, -y), dim=-1)
    r2 = torch.stack((y, -z, w, x), dim=-1)
    r3 = torch.stack((z, y, -x, w), dim=-1)
    return torch.stack((r0, r1, r2, r3), dim=-2)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Maps unit quaternions `(..., 4)` `(w, x, y, z)` to `3x3` `SO(3)` rotation matrices (`Ch11B`)."""
    qu = quat_normalize_s3(q)
    w, x, y, z = qu[..., 0], qu[..., 1], qu[..., 2], qu[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    r1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    r2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((r0, r1, r2), dim=-2)


class Spin4Connection(nn.Module):
    """Full `Spin(4) ~= SU(2)_L x SU(2)_R` block-orthogonal parallel transport (`Ch10A`, `Ch11B`)."""

    def __init__(self, cond_dim: int, n_blocks: int = 1) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.n_blocks = int(n_blocks)
        self.angle_proj = nn.Linear(self.cond_dim, self.n_blocks * 2, bias=False)
        self.axis_proj = nn.Linear(self.cond_dim, self.n_blocks * 6, bias=True)
        nn.init.zeros_(self.angle_proj.weight)
        nn.init.normal_(self.axis_proj.weight, std=1.0 / math.sqrt(float(self.cond_dim)))
        nn.init.constant_(self.axis_proj.bias, 0.5)

    @property
    def proj(self) -> nn.Linear:
        return self.angle_proj

    @torch.no_grad()
    def widen_2x(
        self,
        cond_chunks: int = 1,
        noise_scale: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> "Spin4Connection":
        """Isometric `2x` width doubling (`cond_dim -> 2*cond_dim, n_blocks -> 2*n_blocks`)."""
        dev = self.angle_proj.weight.device
        dt = self.angle_proj.weight.dtype
        widened = Spin4Connection(cond_dim=2 * self.cond_dim, n_blocks=2 * self.n_blocks).to(
            device=dev, dtype=dt
        )
        s = 1.0 / math.sqrt(2.0)

        def _widen_weight(w: torch.Tensor) -> torch.Tensor:
            parts = torch.chunk(w, max(1, int(cond_chunks)), dim=1)
            wide_parts_top = []
            wide_parts_bot = []
            for p in parts:
                if noise_scale > 0.0:
                    dp_t = torch.randn(p.shape, generator=generator, device=dev, dtype=dt) * noise_scale
                    dp_b = torch.randn(p.shape, generator=generator, device=dev, dtype=dt) * noise_scale
                    wide_parts_top.extend([p * s + dp_t, p * s - dp_t])
                    wide_parts_bot.extend([p * s + dp_b, p * s - dp_b])
                else:
                    wide_parts_top.extend([p * s, p * s])
                    wide_parts_bot.extend([p * s, p * s])
            return torch.cat((torch.cat(wide_parts_top, dim=1), torch.cat(wide_parts_bot, dim=1)), dim=0)

        widened.angle_proj.weight.copy_(_widen_weight(self.angle_proj.weight))
        widened.axis_proj.weight.copy_(_widen_weight(self.axis_proj.weight))
        if self.axis_proj.bias is not None and widened.axis_proj.bias is not None:
            widened.axis_proj.bias.copy_(torch.cat((self.axis_proj.bias, self.axis_proj.bias), dim=0))
        return widened

    def _unit_quaternions(
        self,
        cond: torch.Tensor,
        target_dtype: torch.dtype,
        angle_cond: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        lead = cond.shape[:-1]
        cf = cond.to(target_dtype)
        ac = cf if angle_cond is None else angle_cond.to(target_dtype)
        raw_angles = F.linear(ac, self.angle_proj.weight.to(target_dtype)).reshape(
            *lead, self.n_blocks, 2
        )
        raw_f32 = promote_at_least_fp32(raw_angles)
        # Odd modular reduction x - 2*pi * trunc(x / (2*pi)) preserves exact oddness at +-pi
        # and keeps exact unit derivative at zero angle under TorchInductor compilation
        angles = raw_f32 - _TWO_PI * torch.trunc(raw_f32 / _TWO_PI).detach()
        axis_b = self.axis_proj.bias.to(target_dtype) if self.axis_proj.bias is not None else None
        axes_raw = F.linear(cf, self.axis_proj.weight.to(target_dtype), axis_b).reshape(
            *lead, self.n_blocks, 2, 3
        )
        axes = safe_unit_normalize(axes_raw, dim=-1)
        cos_ang = torch.cos(angles).to(target_dtype).unsqueeze(-1)
        sin_ang = torch.sin(angles).to(target_dtype).unsqueeze(-1)
        quats = torch.cat((cos_ang, sin_ang * axes), dim=-1)
        return quats[..., 0, :], quats[..., 1, :]

    def transport_matrices(
        self,
        cond: torch.Tensor,
        angle_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Projects `Spin(4)` rotor pairs `(q_L, q_R)` to `(..., n_blocks, 4, 4)` `SO(4)` matrices (`v -> q_L v q_R`)."""
        ql, qr = self._unit_quaternions(cond, cond.dtype, angle_cond=angle_cond)
        return quat_to_left_mat4(ql) @ quat_to_right_mat4(qr)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        angle_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.shape[-1] != 4 * self.n_blocks:
            raise ValueError(
                f"Spin4Connection expects feature dim {4 * self.n_blocks}, got {x.shape[-1]}."
            )
        ql, qr = self._unit_quaternions(cond, x.dtype, angle_cond=angle_cond)
        xb = x.reshape(*x.shape[:-1], self.n_blocks, 4)
        v0, v1, v2, v3 = xb.unbind(dim=-1)
        wr, xr, yr, zr = qr.unbind(dim=-1)
        u0 = wr * v0 - xr * v1 - yr * v2 - zr * v3
        u1 = xr * v0 + wr * v1 + zr * v2 - yr * v3
        u2 = yr * v0 - zr * v1 + wr * v2 + xr * v3
        u3 = zr * v0 + yr * v1 - xr * v2 + wr * v3

        wl, xl, yl, zl = ql.unbind(dim=-1)
        y0 = wl * u0 - xl * u1 - yl * u2 - zl * u3
        y1 = xl * u0 + wl * u1 - zl * u2 + yl * u3
        y2 = yl * u0 + zl * u1 + wl * u2 - xl * u3
        y3 = zl * u0 - yl * u1 + xl * u2 + wl * u3
        return torch.stack((y0, y1, y2, y3), dim=-1).flatten(-2)


def rotmat_to_quat(
    rot: torch.Tensor,
    eps: float = 1e-12,
    canonical_hemisphere: bool = False,
    hemisphere_eps: float = 1e-4,
) -> torch.Tensor:
    """Shepperd's 4-branch `SO(3) -> S^3` `(w, x, y, z)` extraction free of `180`-degree singularities (`Ch10A`, `Ch11B`).

    Promotes `rot` via `to_fp64_solver` so symmetric `180`-degree rotations (`tr(R) = -1`, `w = 0`)
    never collapse off-diagonal signs. When `canonical_hemisphere=True`, lifts with `w < -hemisphere_eps`
    are negated (`-q ~ +q` in `SO(3) = S^3 / {+-1}`), while keeping Shepperd's dominant-axis sheet near `w = 0`.
    """
    with torch.amp.autocast(device_type=rot.device.type, enabled=False):
        r64 = to_fp64_solver(rot)
        r00, r01, r02 = r64[..., 0, 0], r64[..., 0, 1], r64[..., 0, 2]
        r10, r11, r12 = r64[..., 1, 0], r64[..., 1, 1], r64[..., 1, 2]
        r20, r21, r22 = r64[..., 2, 0], r64[..., 2, 1], r64[..., 2, 2]
        s = torch.stack(
            (1.0 + r00 + r11 + r22, 1.0 + r00 - r11 - r22, 1.0 - r00 + r11 - r22, 1.0 - r00 - r11 + r22),
            dim=-1,
        )
        d = torch.sqrt(s.clamp_min(float(eps)))
        d0, d1, d2, d3 = (0.5 * d).unbind(dim=-1)
        i0, i1, i2, i3 = (0.5 / d).unbind(dim=-1)
        a21_12, a02_20, a10_01 = r21 - r12, r02 - r20, r10 - r01
        s01_10, s02_20, s12_21 = r01 + r10, r02 + r20, r12 + r21
        candidates = torch.stack(
            (
                torch.stack((d0, a21_12 * i0, a02_20 * i0, a10_01 * i0), dim=-1),
                torch.stack((a21_12 * i1, d1, s01_10 * i1, s02_20 * i1), dim=-1),
                torch.stack((a02_20 * i2, s01_10 * i2, d2, s12_21 * i2), dim=-1),
                torch.stack((a10_01 * i3, s02_20 * i3, s12_21 * i3, d3), dim=-1),
            ),
            dim=-2,
        )
        branch = s.argmax(dim=-1, keepdim=True).unsqueeze(-1).expand(*r64.shape[:-2], 1, 4)
        q = quat_normalize_s3(torch.gather(candidates, dim=-2, index=branch).squeeze(-2), eps=float(eps))
        if canonical_hemisphere:
            q = torch.where(q[..., :1] < -float(hemisphere_eps), -q, q)
    return q.to(rot.dtype) if rot.is_floating_point() else q.to(torch.float32)


_rotmat_to_quat_shepperd = rotmat_to_quat


def _orth_proj_2pass(v: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    v1 = v - (v * u).sum(dim=-1, keepdim=True) * u
    return v1 - (v1 * u).sum(dim=-1, keepdim=True) * u


def _frame_from_vectors(
    v1: torch.Tensor,
    v2: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    e1_raw = safe_unit_normalize(v1, dim=-1, eps=eps)
    has_v1 = v1.abs().amax(dim=-1, keepdim=True) > eps
    ex = torch.zeros_like(e1_raw)
    ex[..., 0] = 1.0
    e1 = torch.where(has_v1, e1_raw, ex)

    # Two-pass Kahan-Parlett orthogonalization of v2 and non-collinear coordinate fallback against unit e1
    v2_perp = _orth_proj_2pass(v2, e1)
    fallback = torch.zeros_like(e1).scatter_(-1, e1.abs().argmin(dim=-1, keepdim=True), 1.0)
    fb_perp = _orth_proj_2pass(fallback, e1)

    v2_safe = torch.where(scalar_norm_sq(v2_perp, dim=-1, keepdim=True) > eps * eps, v2_perp, fb_perp)
    e2 = safe_unit_normalize(v2_safe, dim=-1, eps=eps)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return e1, e2, e3


def se3_canonical_frames(
    pos: torch.Tensor,
    eps: float = 1e-8,
    valid_mask: Optional[torch.Tensor] = None,
    cyclic: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Constructs rigid `SE(3)` local frames `(rot_3x3, quat_s3, chiral_pseudoscalar)` from `(B, N, 3)` points (`Ch11B`)."""
    with torch.amp.autocast(device_type=pos.device.type, enabled=False):
        p = to_fp64_solver(pos)
        bsz, n_pts, _ = p.shape
        eye = fp64_solver_eye(3, device=p.device).view(1, 1, 3, 3).expand(bsz, n_pts, 3, 3)
        q_id = fp64_solver_zeros(bsz, n_pts, 4, device=p.device)
        q_id[..., 0] = 1.0
        zero_chiral = fp64_solver_zeros(bsz, n_pts, 1, device=p.device)
        if n_pts < 3:
            return eye.to(pos.dtype), q_id.to(pos.dtype), zero_chiral.to(pos.dtype)

        if valid_mask is None:
            vm = torch.ones((bsz, n_pts), dtype=torch.bool, device=p.device)
        else:
            vm_raw = valid_mask.to(device=p.device, dtype=torch.bool)
            vm = vm_raw if vm_raw.ndim == 2 else vm_raw.reshape(bsz, -1, n_pts).any(dim=1)

        p_clean = torch.where(vm.unsqueeze(-1), p, fp64_solver_zeros(1, 1, 1, device=p.device))
        order = torch.argsort((~vm).to(torch.int32), dim=1, stable=True)
        inv_order = torch.argsort(order, dim=1)
        l_b = vm.to(torch.int64).sum(dim=1, keepdim=True)
        p_c = torch.gather(p_clean, 1, order.unsqueeze(-1).expand(-1, -1, 3))

        max_idx = max(0, n_pts - 1)
        idx = torch.arange(n_pts, device=p.device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)

        if cyclic:
            l_safe = l_b.clamp_min(1)
            i_anchor = idx.clamp(0, max_idx)
            i_next = torch.remainder(idx + 1, l_safe).clamp(0, max_idx)
            i_prev = torch.remainder(idx - 1, l_safe).clamp(0, max_idx)
            i3_anchor = i_anchor
            i3_next = i_next
            i3_prev = i_prev
            i3_v3 = torch.remainder(idx + 2, l_safe).clamp(0, max_idx)
            has_frame = l_b >= 3
            has_chiral = l_b >= 3
        else:
            m = torch.minimum(idx.clamp_min(1), (l_b - 2).clamp_min(1)).clamp(0, max_idx)
            i_anchor = m
            i_next = (m + 1).clamp(0, max_idx)
            i_prev = (m - 1).clamp(0, max_idx)

            m3 = torch.minimum(idx.clamp_min(1), (l_b - 3).clamp_min(1)).clamp(0, max_idx)
            i3_anchor = m3
            i3_next = (m3 + 1).clamp(0, max_idx)
            i3_prev = (m3 - 1).clamp(0, max_idx)
            i3_v3 = (m3 + 2).clamp(0, max_idx)
            has_frame = l_b >= 3
            has_chiral = l_b >= 4

        p_anc = torch.gather(p_c, 1, i_anchor.unsqueeze(-1).expand(-1, -1, 3))
        v1 = torch.gather(p_c, 1, i_next.unsqueeze(-1).expand(-1, -1, 3)) - p_anc
        v2 = torch.gather(p_c, 1, i_prev.unsqueeze(-1).expand(-1, -1, 3)) - p_anc
        e1, e2, e3 = _frame_from_vectors(v1, v2, eps=eps)
        rot_raw = torch.stack((e1, e2, e3), dim=-1)
        quat_raw = _rotmat_to_quat_shepperd(rot_raw, eps=eps * eps)

        if cyclic:
            v1_c, v2_c, e3_c = v1, v2, e3
            p3_anc = p_anc
        else:
            p3_anc = torch.gather(p_c, 1, i3_anchor.unsqueeze(-1).expand(-1, -1, 3))
            v1_c = torch.gather(p_c, 1, i3_next.unsqueeze(-1).expand(-1, -1, 3)) - p3_anc
            v2_c = torch.gather(p_c, 1, i3_prev.unsqueeze(-1).expand(-1, -1, 3)) - p3_anc
            _, _, e3_c = _frame_from_vectors(v1_c, v2_c, eps=eps)

        v3_c = torch.gather(p_c, 1, i3_v3.unsqueeze(-1).expand(-1, -1, 3)) - p3_anc
        cross_12 = torch.linalg.cross(v1_c, v2_c, dim=-1)
        cross_sq = scalar_norm_sq(cross_12, dim=-1, keepdim=True)
        g_orth = cross_sq / (cross_sq + eps * eps)
        chiral_raw = g_orth * (e3_c * safe_unit_normalize(v3_c, dim=-1, eps=eps)).sum(dim=-1, keepdim=True)

        slot_valid = idx < l_b
        frame_valid = slot_valid & has_frame
        chiral_valid = slot_valid & has_chiral

        rot_c = torch.where(frame_valid.unsqueeze(-1).unsqueeze(-1), rot_raw, eye)
        quat_c = torch.where(frame_valid.unsqueeze(-1), quat_raw, q_id)
        chiral_c = torch.where(chiral_valid.unsqueeze(-1), chiral_raw, zero_chiral)

        rot = torch.gather(rot_c, 1, inv_order.view(bsz, n_pts, 1, 1).expand(-1, -1, 3, 3))
        quat = torch.gather(quat_c, 1, inv_order.unsqueeze(-1).expand(-1, -1, 4))
        chiral_vol = torch.gather(chiral_c, 1, inv_order.unsqueeze(-1))
    return rot.to(pos.dtype), quat.to(pos.dtype), chiral_vol.to(pos.dtype)


def append_se3_protein_ipa_channels(
    q: torch.Tensor,
    k: torch.Tensor,
    se3_pos: torch.Tensor,
    se3_quat: torch.Tensor,
    ipa_q_pts: torch.Tensor,
    ipa_k_pts: torch.Tensor,
    gamma: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parabolic `R^{3P+1, 1}` horosphere lifting turning `SE(3)` squared-distance IPA into SDPA (`Ch11B`)."""
    cdtype = scalar_accum_dtype(q.dtype)
    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        pos64 = to_fp64_solver(se3_pos)
        if valid_mask is not None:
            vm_tok = (
                valid_mask
                if valid_mask.ndim == 2
                else valid_mask.reshape(pos64.shape[0], -1, pos64.shape[1]).any(dim=1)
            )
            m64 = to_fp64_solver(vm_tok).unsqueeze(-1)
            denom64 = m64.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean_pos64 = (pos64 * m64).sum(dim=1, keepdim=True) / denom64
            centered = ((pos64 - mean_pos64) * m64).to(cdtype)
            rad_sq = scalar_norm_sq(centered, dim=(-2, -1)) / denom64.to(cdtype).squeeze(-1).squeeze(-1)
        else:
            centered = (pos64 - pos64.mean(dim=1, keepdim=True)).to(cdtype)
            rad_sq = scalar_norm_sq(centered, dim=-1).mean(dim=-1)

        # Unit characteristic radius fallback when N <= 1 or all valid coordinates coincide
        has_spread = rad_sq > 1e-8
        char_r = torch.where(
            has_spread,
            torch.sqrt(torch.where(has_spread, rad_sq, torch.ones_like(rad_sq))),
            torch.ones_like(rad_sq),
        )
        inv_r = (1.0 / char_r.clamp_min(1e-4)).view(-1, 1, 1, 1, 1)
        rot = quat_to_rotmat(se3_quat.to(cdtype))
        c_exp = centered.unsqueeze(1).unsqueeze(-2)

        q_world = (c_exp + torch.einsum("bnij,hpj->bhnpi", rot, ipa_q_pts.to(cdtype))) * inv_r
        k_world = (c_exp + torch.einsum("bnij,hpj->bhnpi", rot, ipa_k_pts.to(cdtype))) * inv_r

        sdpa_comp = math.sqrt(math.sqrt(float(q.shape[-1])))
        g_pos = F.softplus(gamma.to(cdtype)).view(1, -1, 1, 1, 1)
        w_pt = torch.sqrt(g_pos.clamp_min(1e-12)) * sdpa_comp

        qw = q_world * w_pt
        kw = k_world * w_pt
        q_norm_sq = 0.5 * scalar_norm_sq(qw, dim=(-2, -1)).unsqueeze(-1)
        k_norm_sq = 0.5 * scalar_norm_sq(kw, dim=(-2, -1)).unsqueeze(-1)

        # Head-wise balanced parabolic gauge scale alpha keeps both -norm_sq/alpha and alpha inside FP16 range
        base_alpha = sdpa_comp * sdpa_comp
        max_nsq = torch.maximum(
            q_norm_sq.detach().amax(dim=-2, keepdim=True),
            k_norm_sq.detach().amax(dim=-2, keepdim=True),
        )
        alpha = torch.sqrt(max_nsq.clamp_min(base_alpha * base_alpha))
        ones_q = torch.ones_like(q_norm_sq) * alpha
        ones_k = torch.ones_like(k_norm_sq) * alpha

        q_par = torch.cat((qw.flatten(-2), -q_norm_sq / alpha, ones_q), dim=-1)
        k_par = torch.cat((kw.flatten(-2), ones_k, -k_norm_sq / alpha), dim=-1)
        q_aug = torch.cat((promote_at_least_fp32(q), q_par), dim=-1)
        k_aug = torch.cat((k.to(cdtype), k_par), dim=-1)
        if q.dtype == torch.float16:
            f16_lim = 65000.0
            q_aug = q_aug.clamp(-f16_lim, f16_lim)
            k_aug = k_aug.clamp(-f16_lim, f16_lim)
    return q_aug.to(q.dtype), k_aug.to(k.dtype)


def _cap_hyperbolic_spatial(v: torch.Tensor, rho_max: float, tau: float) -> torch.Tensor:
    if rho_max <= 0.0:
        return v
    m = v.abs().amax(dim=-1, keepdim=True).clamp_min(max(float(tau), 1e-12))
    vs = v / m
    ts = float(tau) / m
    sq_s = scalar_norm_sq(vs, dim=-1, keepdim=True)
    return (float(rho_max) * vs) * torch.rsqrt(ts * ts + sq_s)


def project_hyperbolic_lorentz_qk(
    q_euc: torch.Tensor,
    k_euc: torch.Tensor,
    curvature: float = 1.0,
    rho_max: float = 8.0,
    tau: float = 8.0,
    pad_even: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lifts Euclidean features to Lorentz-dual vectors so `<q_hyp, k_hyp>` equals `<q, k>_L = -q_0 k_0 + q_spatial . k_spatial` (`Ch11B`).

    Smoothly caps spatial norm via `rho_max * ||x|| / sqrt(tau^2 + ||x||^2)` and pads an even
    alignment zero channel so FlashAttention/SDPA `head_dim` stays even.
    """
    if curvature <= 0.0:
        raise ValueError(f"curvature must be > 0, got {curvature}")
    acc_dt = scalar_accum_dtype(q_euc.dtype)
    inv_c = 1.0 / float(curvature)
    with torch.amp.autocast(device_type=q_euc.device.type, enabled=False):
        qf = _cap_hyperbolic_spatial(promote_at_least_fp32(q_euc), float(rho_max), float(tau))
        kf = _cap_hyperbolic_spatial(k_euc.to(acc_dt), float(rho_max), float(tau))
        q0 = torch.sqrt(inv_c + scalar_norm_sq(qf, dim=-1, keepdim=True))
        k0 = torch.sqrt(inv_c + scalar_norm_sq(kf, dim=-1, keepdim=True))
        if pad_even and ((q_euc.shape[-1] + 1) % 2 != 0):
            qh = torch.cat((qf, q0, torch.zeros_like(q0)), dim=-1)
            kh = torch.cat((kf, -k0, torch.zeros_like(k0)), dim=-1)
        else:
            qh = torch.cat((qf, q0), dim=-1)
            kh = torch.cat((kf, -k0), dim=-1)
    return qh.to(q_euc.dtype), kh.to(k_euc.dtype)


def _batch_edge_index(edge_index: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    if edge_index.ndim == 2:
        return edge_index.unsqueeze(0), True
    return edge_index, False


def _clamped_valid_edges(
    edge_b: torch.Tensor, num_nodes: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    s_raw, d_raw = edge_b[:, 0, :], edge_b[:, 1, :]
    valid = (s_raw >= 0) & (d_raw >= 0) & (s_raw < num_nodes) & (d_raw < num_nodes)
    hi = max(0, num_nodes - 1)
    return s_raw.clamp(0, hi), d_raw.clamp(0, hi), to_fp64_solver(valid)


def _dense_directed_adj_fp64(edge_b: torch.Tensor, num_nodes: int) -> torch.Tensor:
    bsz = edge_b.shape[0]
    src, dst, valid_w = _clamped_valid_edges(edge_b, num_nodes)
    adj = fp64_solver_zeros(bsz, num_nodes, num_nodes, device=edge_b.device)
    adj.view(bsz, num_nodes * num_nodes).scatter_add_(1, src * num_nodes + dst, valid_w)
    return adj


def rwse_return_probs(
    edge_index: torch.Tensor,
    num_nodes: int,
    max_steps: int = 8,
) -> torch.Tensor:
    """Computes `K`-step random-walk return probabilities `diag(P^k)` in `FP64` (`Ch11B`)."""
    device = edge_index.device
    edge_b, squeeze_b = _batch_edge_index(edge_index)
    bsz = edge_b.shape[0]
    steps = max(0, int(max_steps))
    if num_nodes == 0 or steps == 0:
        empty = torch.zeros(bsz, max(0, int(num_nodes)), steps, dtype=torch.float32, device=device)
        return empty.squeeze(0) if squeeze_b else empty

    adj = _dense_directed_adj_fp64(edge_b, num_nodes)
    trans = adj / adj.sum(dim=-1, keepdim=True).clamp_min(1.0)
    power = fp64_solver_eye(num_nodes, device=device).unsqueeze(0).expand(bsz, -1, -1)
    diags = []
    for _ in range(steps):
        power = power @ trans
        diags.append(torch.diagonal(power, dim1=-2, dim2=-1))
    feats = torch.stack(diags, dim=-1).to(torch.float32)
    return feats.squeeze(0) if squeeze_b else feats


def _bessel_i_scaled_table(scales: torch.Tensor, max_order: int) -> torch.Tensor:
    """Computes `exp(-t) * I_k(t)` for `k = 0..max_order` in `FP64` via convergent power series."""
    half_t = 0.5 * scales.unsqueeze(0)
    orders = fp64_solver_arange(max_order + 1, device=scales.device).unsqueeze(1)
    acc = fp64_solver_zeros(max_order + 1, scales.shape[0], device=scales.device)
    for r in range(28):
        log_term = (
            (orders + 2.0 * float(r)) * torch.log(half_t.clamp_min(1e-30))
            - math.lgamma(float(r + 1))
            - torch.lgamma(orders + float(r + 1))
            - scales.unsqueeze(0)
        )
        acc = acc + torch.exp(log_term)
    return acc


def _sparse_chebyshev_heat_features(
    edge_b: torch.Tensor,
    num_nodes: int,
    scales: torch.Tensor,
    order: int,
) -> torch.Tensor:
    """Computes `diag(exp(-t_s L))` in `O(K |E|)` sparse message-passing steps without `O(N^3)` `eigh`."""
    device = edge_b.device
    bsz = edge_b.shape[0]
    src, dst, valid_w = _clamped_valid_edges(edge_b, num_nodes)

    # Symmetrized edge list representing 0.5 * (A + A^T)
    u = torch.cat((src, dst), dim=-1)
    v = torch.cat((dst, src), dim=-1)
    half_w = valid_w * 0.5
    w = torch.cat((half_w, half_w), dim=-1)

    deg = fp64_solver_zeros(bsz, num_nodes, device=device)
    deg.scatter_add_(1, u, w)
    inv_sqrt_deg = torch.rsqrt(deg.clamp_min(1.0))
    w_norm = w * torch.gather(inv_sqrt_deg, 1, u) * torch.gather(inv_sqrt_deg, 1, v)

    bessel_w = _bessel_i_scaled_table(scales, order)
    n_scales = scales.shape[0]

    # Exact O(|E|) diagonal for k=0 (T_0 = I) and k=1 (T_1 = A_tilde, self-loops)
    diag_t0 = fp64_solver_full((bsz, num_nodes), 1.0, device=device)
    diag_t1 = fp64_solver_zeros(bsz, num_nodes, device=device)
    diag_t1.scatter_add_(1, u, w_norm * to_fp64_solver(u == v))

    feats = diag_t0.unsqueeze(-1) * bessel_w[0].view(1, 1, n_scales)
    if order >= 1:
        feats = feats + 2.0 * diag_t1.unsqueeze(-1) * bessel_w[1].view(1, 1, n_scales)
    if order < 2:
        return feats.clamp_min(0.0).to(torch.float32)

    # Probe matrix Z of width R = min(num_nodes, 128): exact canonical basis when N <= 128,
    # control-variate Rademacher probes when N > 128 (with exact k=0, 1 already separated).
    n_probes = min(num_nodes, 128)
    if num_nodes <= 128:
        z_mat = fp64_solver_eye(num_nodes, device=device).unsqueeze(0).expand(bsz, -1, -1)
        norm_factor = 1.0
    else:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(20260403)
        rademacher = torch.randint(0, 2, (1, num_nodes, n_probes), generator=gen, dtype=torch.int64) * 2 - 1
        z_mat = to_fp64_solver(rademacher.to(device=device)).expand(bsz, -1, -1)
        norm_factor = 1.0 / float(n_probes)

    u_exp = u.unsqueeze(-1).expand(-1, -1, n_probes)
    v_exp = v.unsqueeze(-1).expand(-1, -1, n_probes)
    w_exp = w_norm.unsqueeze(-1)

    def _spmm_a_tilde(x_rhs: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x_rhs)
        out.scatter_add_(1, u_exp, w_exp * torch.gather(x_rhs, 1, v_exp))
        return out

    t_prev2 = z_mat
    t_prev1 = _spmm_a_tilde(z_mat)
    for k_ord in range(2, order + 1):
        t_cur = 2.0 * _spmm_a_tilde(t_prev1) - t_prev2
        diag_tk = (z_mat * t_cur).sum(dim=-1) * norm_factor
        feats = feats + 2.0 * diag_tk.unsqueeze(-1) * bessel_w[k_ord].view(1, 1, n_scales)
        t_prev2, t_prev1 = t_prev1, t_cur

    return feats.clamp_min(0.0).to(torch.float32)


def laplacian_spectral_kernel_features(
    edge_index: torch.Tensor,
    num_nodes: int,
    num_scales: int = 4,
    approx_chebyshev: Optional[bool] = None,
    chebyshev_order: int = 16,
) -> torch.Tensor:
    """Computes normalized-Laplacian heat-kernel diagonal features in `FP64` (`Ch11B`)."""
    device = edge_index.device
    edge_b, squeeze_b = _batch_edge_index(edge_index)
    n_sc = max(0, int(num_scales))
    if num_nodes == 0 or n_sc == 0:
        empty = torch.zeros(edge_b.shape[0], max(0, int(num_nodes)), n_sc, dtype=torch.float32, device=device)
        return empty.squeeze(0) if squeeze_b else empty

    exps = (
        fp64_solver_full((1,), -1.0, device=device)
        if n_sc == 1
        else (-1.0 + fp64_solver_arange(n_sc, device=device) * (2.0 / float(n_sc - 1)))
    )
    scales = torch.pow(10.0, exps)
    use_cheb = (num_nodes > 256) if approx_chebyshev is None else bool(approx_chebyshev)
    if use_cheb:
        feats = _sparse_chebyshev_heat_features(edge_b, num_nodes, scales, max(0, int(chebyshev_order)))
        return feats.squeeze(0) if squeeze_b else feats

    adj = _dense_directed_adj_fp64(edge_b, num_nodes)
    adj = 0.5 * (adj + adj.transpose(-2, -1))
    inv_sqrt_deg = torch.rsqrt(adj.sum(dim=-1).clamp_min(1.0))
    norm_adj = inv_sqrt_deg.unsqueeze(-1) * adj * inv_sqrt_deg.unsqueeze(-2)
    lap = fp64_solver_eye(num_nodes, device=device).unsqueeze(0) - norm_adj

    evals, evecs = torch.linalg.eigh(lap)
    heat_kernels = torch.exp(-evals.clamp_min(0.0).unsqueeze(-1) * scales.view(1, 1, -1))
    feats = (evecs.pow(2) @ heat_kernels).to(torch.float32)
    return feats.squeeze(0) if squeeze_b else feats


def simplex_mesh_volume_weights(
    vertices: torch.Tensor,
    simplices: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes exact `k`-simplex barycenters and `log(vol_simplex)` quadrature weights in `FP64` (`Ch11B`)."""
    verts64 = to_fp64_solver(vertices)
    bsz, n_verts, d_space = verts64.shape
    _, n_simp, n_corners = simplices.shape
    k_dim = n_corners - 1
    if k_dim < 1:
        raise ValueError("simplices must have at least 2 vertices per simplex (k >= 1).")
    if n_simp == 0 or n_verts == 0:
        return (
            torch.zeros(bsz, n_simp, d_space, dtype=vertices.dtype, device=vertices.device),
            torch.zeros(bsz, n_simp, dtype=torch.float32, device=vertices.device),
        )

    flat_idx = simplices.reshape(bsz, -1).clamp(0, n_verts - 1).unsqueeze(-1).expand(-1, -1, d_space)
    gathered = torch.gather(verts64, dim=1, index=flat_idx).reshape(bsz, n_simp, n_corners, d_space)
    barycenters = gathered.mean(dim=2)

    edges = gathered[:, :, 1:, :] - gathered[:, :, 0:1, :]
    gram = edges @ edges.transpose(-2, -1)
    # Regularize diagonal before det() so singular/collinear simplices have finite backward gradients
    eye_k = fp64_solver_eye(k_dim, device=gram.device).view(1, 1, k_dim, k_dim)
    gram_reg = gram + max(float(eps), 1e-12) * eye_k
    det_gram = torch.linalg.det(gram_reg).clamp_min(eps * eps)
    vol = torch.sqrt(det_gram) / float(math.factorial(k_dim))
    log_vol = torch.log(vol.clamp_min(eps))
    return barycenters.to(vertices.dtype), log_vol.to(torch.float32)


def compute_smooth_cutoff_envelope(dist: torch.Tensor, cutoff: float = 5.0) -> torch.Tensor:
    """Computes `C^2`-continuous quintic polynomial radial cutoff `1 - 10 u^3 + 15 u^4 - 6 u^5` (`Ch11B`)."""
    rc = max(1e-6, float(cutoff))
    u = (promote_at_least_fp32(dist) / rc).clamp(0.0, 1.0)
    u2 = u * u
    u3 = u2 * u
    env = 1.0 - 10.0 * u3 + 15.0 * (u2 * u2) - 6.0 * (u3 * u2)
    env = torch.where((dist > 0.0) & (dist < rc), env, torch.zeros_like(env))
    return env.to(dist.dtype) if dist.is_floating_point() else env


def compute_real_spherical_harmonics_l14(
    unit_dir: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Computes Racah-normalized real spherical harmonics `l=1..4` (`3 + 5 + 7 + 9 = 24` channels) on `S^2` (`Ch11B`).

    Satisfies the exact `SO(3)` addition theorem `sum_m Y_l^m(u) Y_l^m(v) = P_l(u . v)`, unit sphere norm
    `||Y_l(u)||_2^2 = 1`, and `O(3)` reflection parity `Y_l(-u) = (-1)^l Y_l(u)`.
    """
    u_f = promote_at_least_fp32(unit_dir)
    ux, uy, uz = u_f.unbind(dim=-1)
    ux2, uy2, uz2 = ux * ux, uy * uy, uz * uz
    xy = ux * uy
    x2_m_y2 = ux2 - uy2

    s3 = math.sqrt(3.0)
    s3_h = 0.5 * s3
    y2 = torch.stack(
        (
            s3 * xy,
            s3 * uy * uz,
            s3 * uz * ux,
            s3_h * x2_m_y2,
            0.5 * (3.0 * uz2 - 1.0),
        ),
        dim=-1,
    )

    c3_1 = 0.25 * math.sqrt(6.0)
    c3_2 = 0.5 * math.sqrt(15.0)
    c3_3 = 0.25 * math.sqrt(10.0)
    z5_m1 = 5.0 * uz2 - 1.0
    y3 = torch.stack(
        (
            0.5 * uz * (5.0 * uz2 - 3.0),
            c3_1 * ux * z5_m1,
            c3_1 * uy * z5_m1,
            c3_2 * uz * x2_m_y2,
            math.sqrt(15.0) * xy * uz,
            c3_3 * ux * (ux2 - 3.0 * uy2),
            c3_3 * uy * (3.0 * ux2 - uy2),
        ),
        dim=-1,
    )

    c4_1 = 0.25 * math.sqrt(10.0)
    c4_2 = 0.25 * math.sqrt(5.0)
    c4_3 = 0.25 * math.sqrt(70.0)
    c4_4 = 0.125 * math.sqrt(35.0)
    z7_m3 = 7.0 * uz2 - 3.0
    z7_m1 = 7.0 * uz2 - 1.0
    y4 = torch.stack(
        (
            0.125 * (35.0 * uz2 * uz2 - 30.0 * uz2 + 3.0),
            c4_1 * ux * uz * z7_m3,
            c4_1 * uy * uz * z7_m3,
            c4_2 * x2_m_y2 * z7_m1,
            2.0 * c4_2 * xy * z7_m1,
            c4_3 * ux * uz * (ux2 - 3.0 * uy2),
            c4_3 * uy * uz * (3.0 * ux2 - uy2),
            c4_4 * (ux2 * ux2 - 6.0 * ux2 * uy2 + uy2 * uy2),
            4.0 * c4_4 * xy * x2_m_y2,
        ),
        dim=-1,
    )

    sph = torch.cat((u_f, y2, y3, y4), dim=-1)
    if valid_mask is not None:
        sph = torch.where(valid_mask.unsqueeze(-1), sph, torch.zeros_like(sph))
    return sph.to(unit_dir.dtype) if unit_dir.is_floating_point() else sph


def compute_3body_legendre_pair_features(
    unit_dir: torch.Tensor,
    dist: torch.Tensor,
    cutoff_env: torch.Tensor,
    atomic_numbers: torch.Tensor,
    nbr_mask: torch.Tensor,
) -> torch.Tensor:
    """Computes `O(3)`-invariant 3-body Legendre `P_1..P_6(cos theta_jik)` shell features `(B, N, N, 12)` (`Ch11B`)."""
    u_f = promote_at_least_fp32(unit_dir)
    d_f = promote_at_least_fp32(dist)
    env_f = promote_at_least_fp32(cutoff_env)
    _, n_max, _, _ = u_f.shape
    cos_jik = torch.einsum("bijc,bikc->bijk", u_f, u_f).clamp(-1.0, 1.0)
    eye_jk = torch.eye(n_max, dtype=torch.bool, device=u_f.device).view(1, 1, n_max, n_max)
    tri_mask = nbr_mask.unsqueeze(3) & nbr_mask.unsqueeze(2) & (~eye_jk)

    p_prev = torch.ones_like(cos_jik)
    p_cur = cos_jik
    polys = [p_cur]
    for deg in range(1, 6):
        p_next = ((2.0 * deg + 1.0) * cos_jik * p_cur - float(deg) * p_prev) / float(deg + 1)
        polys.append(p_next)
        p_prev, p_cur = p_cur, p_next
    p_stack = torch.where(tri_mask.unsqueeze(-1), torch.stack(polys, dim=-1), torch.zeros((*cos_jik.shape, 6), dtype=u_f.dtype, device=u_f.device))

    zn_k = (atomic_numbers.to(torch.float32) / 6.0 - 1.0).view(-1, 1, 1, n_max)
    w0_ik = env_f.unsqueeze(2)
    w1_ik = w0_ik * zn_k * torch.exp(-0.4 * d_f.unsqueeze(2))
    ang0 = (p_stack * w0_ik.unsqueeze(-1)).sum(dim=3)
    ang1 = (p_stack * w1_ik.unsqueeze(-1)).sum(dim=3)
    ang0_sym = 0.5 * (ang0 + ang0.transpose(1, 2))
    ang1_sym = 0.5 * (ang1 + ang1.transpose(1, 2))
    out = torch.cat((ang0_sym, ang1_sym), dim=-1)
    return torch.where(nbr_mask.unsqueeze(-1), out, torch.zeros_like(out))


def compute_dihedral_sin_cos(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    p3: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Computes `SE(3)` translation-invariant chiral torsion `(sin phi, cos phi)` in `FP64` (`Ch11B`).

    Pairwise differences `p_{k+1} - p_k` cancel arbitrary global translations (`+500 A`) in `FP64`,
    while `sin phi` flips sign under `O(3)` parity reflections (`det R = -1`) and `cos phi` stays invariant.
    """
    with torch.amp.autocast(device_type=p0.device.type, enabled=False):
        q0, q1, q2, q3 = to_fp64_solver(p0), to_fp64_solver(p1), to_fp64_solver(p2), to_fp64_solver(p3)
        b0 = q0 - q1
        b1 = safe_unit_normalize(q2 - q1, dim=-1, eps=eps)
        b2 = q3 - q2
        v = b0 - (b0 * b1).sum(dim=-1, keepdim=True) * b1
        w = b2 - (b2 * b1).sum(dim=-1, keepdim=True) * b1
        vn = safe_unit_normalize(v, dim=-1, eps=eps)
        wn = safe_unit_normalize(w, dim=-1, eps=eps)
        x = (vn * wn).sum(dim=-1).clamp(-1.0, 1.0)
        y = (torch.linalg.cross(b1, vn, dim=-1) * wn).sum(dim=-1).clamp(-1.0, 1.0)
        ang = torch.atan2(y, x)
        out = torch.stack((torch.sin(ang), torch.cos(ang)), dim=-1)
    return out.to(torch.float32)


def compute_bond_angle_sin_cos(
    p0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Computes `O(3)`-invariant bond angle `(sin theta, cos theta)` at vertex `p1` in `FP64` (`Ch11B`)."""
    with torch.amp.autocast(device_type=p0.device.type, enabled=False):
        u = safe_unit_normalize(to_fp64_solver(p0) - to_fp64_solver(p1), dim=-1, eps=eps)
        v = safe_unit_normalize(to_fp64_solver(p2) - to_fp64_solver(p1), dim=-1, eps=eps)
        cos_t = (u * v).sum(dim=-1).clamp(-1.0, 1.0)
        sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp_min(0.0))
        out = torch.stack((sin_t, cos_t), dim=-1)
    return out.to(torch.float32)
