"""Two-clock `MiniConserverOptimizer` pairing Stiefel Gauge-Muon with AdamW.

Applies 5-step orthogonalized momentum updates (`Gauge-Muon`) to 2D real matrices and
`ComplexBandLinear` `(w_real, w_imag)` pairs, `AdamW` to embeddings, norms, gains, and
scalar biases, and scale-invariant angular gradient clipping across matrix ports.
"""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn

from mini_conserver.primitives import _mini_complex_polar_retract, dyadic_polar_retract


# Two-Clock Conserver Optimizer: Stiefel Gauge-Muon + AdamW
# -----------------------------------------------------------------------------


def _mini_pi_halfspace_2pass(vec: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Ensure `vec` never points uphill against `ref` (`<vec, ref> >= 0`).

    When `vec` has a negative dot product with `ref` (for example, stale momentum or a
    polar-retracted step overshooting a loss valley), two Kahan-Parlett projection passes
    remove only the opposing component while leaving aligned components untouched. (Ch. 14)
    """
    ref_norm_sq = ref.pow(2).sum().clamp_min(1e-20)
    dot1 = (vec * ref).sum().clamp_max(0.0)
    v_pass1 = vec - (dot1 / ref_norm_sq) * ref
    dot2 = (v_pass1 * ref).sum().clamp_max(0.0)
    return v_pass1 - (dot2 / ref_norm_sq) * ref


def _project_complex_pair_halfspace(
    vec_r: torch.Tensor,
    vec_i: torch.Tensor,
    ref_r: torch.Tensor,
    ref_i: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply `_mini_pi_halfspace_2pass` jointly across flattened `(real, imag)` tensors."""
    projected = _mini_pi_halfspace_2pass(
        torch.cat((vec_r.reshape(-1), vec_i.reshape(-1))),
        torch.cat((ref_r.reshape(-1), ref_i.reshape(-1))),
    )
    split_idx = vec_r.numel()
    return projected[:split_idx].view_as(vec_r), projected[split_idx:].view_as(vec_i)


class MiniConserverOptimizer(torch.optim.Optimizer):
    """Hybrid optimizer pairing matrix `Gauge-Muon` with scalar/embedding `AdamW`.

    Parameters are partitioned automatically by geometry:
    - `"muon"` group: 2D real matrices (`MiniStiefelLinear.weight`) and paired complex
      weights (`ComplexBandLinear.w_real`, `w_imag`). Momentum is orthogonalized via
      `dyadic_polar_retract` (or joint complex polar retraction so `w_real + i*w_imag`
      stays unitary), aligned with the current gradient (`pi_momentum`), and scaled by
      `sqrt(max(1, rows / cols))` so rectangular matrices move at uniform RMS speed.
    - `"adam"` group: token embeddings (`embed`, `lm_head`), 1D norm weights, scalar
      `gain` parameters, `b_sink`, and `abstain_bias`.

    Both groups share scale-invariant angular gradient clipping (`max_ang_norm`, based
    on `sqrt(sum(||W||_F^2 * ||grad||_F^2))`) and maintain `FP32` master weights whenever
    model parameters are stored in `BF16` or `FP16`. (Ch. 14)
    """

    def __init__(
        self,
        named_parameters: Iterable[Tuple[str, nn.Parameter]],
        lr_muon: float = 0.02,
        lr_adam: float = 3e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        max_ang_norm: float = 1.0,
        pi_momentum: bool = True,
    ) -> None:
        items = list(named_parameters)
        by_name = {name: p for name, p in items}
        self._complex_partner: dict[int, nn.Parameter] = {}
        self._complex_imag_ids: set[int] = set()
        for name, p in items:
            if name.endswith("w_real"):
                imag_name = name[:-6] + "w_imag"
                if imag_name in by_name:
                    p_im = by_name[imag_name]
                    self._complex_partner[id(p)] = p_im
                    self._complex_imag_ids.add(id(p_im))

        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        seen: set[int] = set()
        for name, p in items:
            if not p.requires_grad or id(p) in seen:
                continue
            seen.add(id(p))
            is_embed = ("embed" in name) or ("lm_head" in name)
            is_complex = (id(p) in self._complex_partner) or (id(p) in self._complex_imag_ids)
            if (is_complex or p.ndim == 2) and not is_embed:
                muon_params.append(p)
            else:
                adam_params.append(p)

        defaults = dict(
            lr_muon=lr_muon,
            lr_adam=lr_adam,
            momentum=momentum,
            weight_decay=weight_decay,
            max_ang_norm=max_ang_norm,
            pi_momentum=pi_momentum,
        )
        super().__init__(
            [{"params": muon_params, "kind": "muon"}, {"params": adam_params, "kind": "adam"}],
            defaults,
        )

    def _compute_angular_clip_coef(self) -> torch.Tensor | None:
        """Compute scale-invariant clip factor from `sum(||W||_F^2 * ||grad||_F^2)` over `"muon"` tensors."""
        ang_sq_sum: torch.Tensor | None = None
        for group in self.param_groups:
            if group["kind"] != "muon":
                continue
            for p in group["params"]:
                if p.grad is None:
                    continue
                w_sq = p.detach().float().pow(2).sum()
                g_sq = p.grad.detach().float().pow(2).sum()
                prod = w_sq * g_sq
                ang_sq_sum = prod if ang_sq_sum is None else (ang_sq_sum + prod.to(ang_sq_sum.device))

        max_ang = float(self.defaults["max_ang_norm"])
        if ang_sq_sum is not None and max_ang > 0.0:
            return (max_ang / ang_sq_sum.sqrt().clamp_min(1e-12)).clamp_max(1.0)
        return None

    def _apply_muon_weight_update(
        self,
        param: nn.Parameter,
        direction: torch.Tensor,
        lr: float,
        wd: float,
        aspect: float,
    ) -> None:
        """Apply decoupled weight decay and orthogonal step, keeping FP32 master weights for BF16/FP16."""
        st = self.state[param]
        if param.dtype in (torch.float16, torch.bfloat16):
            if "master_param" not in st:
                st["master_param"] = param.detach().float()
            master = st["master_param"]
            master.mul_(1.0 - lr * wd).add_(direction, alpha=-lr * aspect)
            param.copy_(master.to(param.dtype))
        else:
            param.mul_(1.0 - lr * wd).add_(direction.to(param.dtype), alpha=-lr * aspect)

    def _step_complex_muon_pair(
        self,
        p_real: nn.Parameter,
        p_imag: nn.Parameter,
        lr: float,
        mom: float,
        wd: float,
        use_pi: bool,
        clip_coef: torch.Tensor | None,
    ) -> None:
        """Jointly retract `(w_real, w_imag)` momentum onto the complex unitary Stiefel manifold."""
        if p_real.grad is None or p_imag.grad is None:
            return
        gr, gi = p_real.grad.float(), p_imag.grad.float()
        st_r, st_i = self.state[p_real], self.state[p_imag]
        if "buf" not in st_r:
            st_r["buf"] = torch.zeros_like(gr)
        if "buf" not in st_i:
            st_i["buf"] = torch.zeros_like(gi)
        br, bi = st_r["buf"], st_i["buf"]

        if use_pi:
            br_proj, bi_proj = _project_complex_pair_halfspace(br, bi, gr, gi)
            br.copy_(br_proj)
            bi.copy_(bi_proj)
        br.mul_(mom).add_(gr, alpha=1.0 - mom)
        bi.mul_(mom).add_(gi, alpha=1.0 - mom)

        ur, ui = _mini_complex_polar_retract(br, bi, steps=5)
        if use_pi:
            ur, ui = _project_complex_pair_halfspace(ur, ui, gr, gi)
        if clip_coef is not None:
            c = clip_coef.to(ur.device)
            ur, ui = ur * c, ui * c

        aspect = math.sqrt(max(1.0, float(p_real.shape[-2]) / float(max(1, p_real.shape[-1]))))
        self._apply_muon_weight_update(p_real, ur, lr, wd, aspect)
        self._apply_muon_weight_update(p_imag, ui, lr, wd, aspect)

    def _step_real_muon_param(
        self,
        param: nn.Parameter,
        lr: float,
        mom: float,
        wd: float,
        use_pi: bool,
        clip_coef: torch.Tensor | None,
    ) -> None:
        """Retract 2D real matrix momentum onto orthonormal rows/columns via `dyadic_polar_retract`."""
        if param.grad is None:
            return
        g = param.grad.float()
        st = self.state[param]
        if "buf" not in st:
            st["buf"] = torch.zeros_like(g)
        buf = st["buf"]

        if use_pi:
            buf.copy_(_mini_pi_halfspace_2pass(buf, g))
        buf.mul_(mom).add_(g, alpha=1.0 - mom)

        u = dyadic_polar_retract(buf, steps=5)
        if use_pi:
            u = _mini_pi_halfspace_2pass(u, g)
        if clip_coef is not None:
            u = u * clip_coef.to(u.device)

        aspect = math.sqrt(max(1.0, param.shape[0] / param.shape[1]))
        self._apply_muon_weight_update(param, u, lr, wd, aspect)

    def _step_adamw_param(
        self,
        param: nn.Parameter,
        lr: float,
        wd: float,
        clip_coef: torch.Tensor | None,
    ) -> None:
        """Standard bias-corrected AdamW step with FP32 master weights for low-precision params."""
        if param.grad is None:
            return
        g = param.grad.float()
        if clip_coef is not None:
            g = g * clip_coef.to(g.device)

        st = self.state[param]
        if "step" not in st:
            st["step"] = 0
            st["exp_avg"] = torch.zeros_like(g)
            st["exp_avg_sq"] = torch.zeros_like(g)
        st["step"] += 1
        t = st["step"]

        m1, m2 = st["exp_avg"], st["exp_avg_sq"]
        m1.mul_(0.9).add_(g, alpha=0.1)
        m2.mul_(0.999).addcmul_(g, g, value=0.001)
        bc1 = 1.0 - 0.9**t
        bc2 = 1.0 - 0.999**t
        denom = (m2 / bc2).sqrt().add_(1e-8)

        if param.dtype in (torch.float16, torch.bfloat16):
            if "master_param" not in st:
                st["master_param"] = param.detach().float()
            master = st["master_param"]
            master.mul_(1.0 - lr * wd).addcdiv_(m1 / bc1, denom, value=-lr)
            param.copy_(master.to(param.dtype))
        else:
            param.mul_(1.0 - lr * wd).addcdiv_(
                (m1 / bc1).to(param.dtype), denom.to(param.dtype), value=-lr
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        clip_coef = self._compute_angular_clip_coef()

        for group in self.param_groups:
            wd = group["weight_decay"]
            if group["kind"] == "muon":
                lr, mom, use_pi = group["lr_muon"], group["momentum"], group["pi_momentum"]
                for p in group["params"]:
                    if id(p) in self._complex_imag_ids:
                        continue  # Updated jointly when visiting its `w_real` partner
                    if id(p) in self._complex_partner:
                        p_im = self._complex_partner[id(p)]
                        self._step_complex_muon_pair(p, p_im, lr, mom, wd, use_pi, clip_coef)
                    else:
                        self._step_real_muon_param(p, lr, mom, wd, use_pi, clip_coef)
            else:
                lr = group["lr_adam"]
                for p in group["params"]:
                    self._step_adamw_param(p, lr, wd, clip_coef)

        return loss
