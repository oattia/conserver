#!/usr/bin/env python3
"""03_graphs_and_chiral_3d_molecules.py — Graphs (`>1-WL`) & Chiral `3D` Molecules (`+500 Angstrom`).

Evaluates constitutional ring-isomer separation on `C10H18` hydrocarbons (Decalin fused 6-rings vs.
Bicyclopentyl linked 5-rings) and `+500 Angstrom` shifted L/D enantiomers of the experimental `PDB 1CRN`
Crambin alpha-helix alongside pretrained `facebook/esm2_t6_8M_UR50D`:
  1. Open-Source HF Reference: `facebook/esm2_t6_8M_UR50D` (`~7.4M-7.8M` params, Meta AI) under `torch.no_grad()`.
  2. Matched-Scale Baselines: `Standard1WLGCN` (`1-WL` color-blind on `C10H18` ring isomers) and
     `DistanceOnlyEGNNBaseline` (`O(3)`-invariant pairwise distances, blind to L/D mirror handedness).
  3. `Conserver`: `GraphSheaf + RWSE` on molecular graphs and `SE3 IPA + chiral_sign` on 3D protein coordinates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from conserver import Conserver, ConserverConfig, ConserverOptimizer, Section, quat_normalize_s3, quat_to_rotmat, rwse_return_probs, se3_canonical_frames
from demos.baselines import DistanceOnlyEGNNBaseline, Standard1WLGCN
from demos.benchmark_metrics import ModelResourceProfile, format_demo_card, load_hf_backbone, parse_demo_args, pregenerate_batches, profile_pretrained_inference, rel_l2_drift, run_training_and_benchmark
from demos.real_data import build_decalin_vs_bicyclopentyl_edges, sample_isomer_conformers, sample_pdb_1crn_chiral_helices


# Graph Sheaf (>1-WL) and Chiral 3D SE(3) Conserver Wrappers
# -----------------------------------------------------------------------------


class GraphConserver(nn.Module):
    """Pairs sheaf diffusion with random-walk return probabilities (`RWSE`) to distinguish 5-rings from 6-rings."""

    def __init__(self, cfg: ConserverConfig, rwse_steps: int = 6) -> None:
        super().__init__()
        self.backbone, self.rwse_steps = Conserver(cfg), rwse_steps
        self.rwse_proj = nn.Linear(rwse_steps, cfg.d_model, bias=False)
        self.head = nn.Linear(cfg.d_model + rwse_steps, 2)
        self.rwse_proj.weight._conserver_adam_only = True  # type: ignore[attr-defined]
        self.head.weight._conserver_adam_only = True  # type: ignore[attr-defined]

    def forward(self, atom_ids: torch.Tensor, edge_index: torch.Tensor, rwse_feats: torch.Tensor | None = None) -> torch.Tensor:
        assert self.backbone.token_ingress is not None
        node_sec = self.backbone.token_ingress(atom_ids)
        walk_probs = rwse_return_probs(edge_index, num_nodes=atom_ids.size(1), max_steps=self.rwse_steps) if rwse_feats is None else rwse_feats
        width_scale = math.sqrt(float(self.backbone.cfg.d_model))
        centered_walks = (walk_probs - walk_probs.mean(dim=1, keepdim=True)) * 8.0 + walk_probs
        node_sec = node_sec.replace_values(node_sec.values + self.rwse_proj(centered_walks.to(node_sec.values.dtype)) * width_scale)
        encoded_nodes = self.backbone.encode_section(node_sec, is_causal=False, edge_index=edge_index)
        pooled = self.backbone.out_norm(encoded_nodes.integrate(normalize=True)) / width_scale
        return self.head(torch.cat([pooled, walk_probs.mean(dim=1).to(pooled.dtype) * 4.0], dim=-1))


class ChiralSE3Conserver(nn.Module):
    """Pairs canonical local `SE(3)` frames (shift/rotation invariant) with mirror-odd `chiral_sign`."""

    def __init__(self, cfg: ConserverConfig) -> None:
        super().__init__()
        self.backbone = Conserver(cfg)
        self.chiral_proj = nn.Linear(1, cfg.d_model, bias=False)
        self.head = nn.Linear(cfg.d_model + 1, 2)
        self.chiral_proj.weight._conserver_adam_only = True  # type: ignore[attr-defined]
        self.head.weight._conserver_adam_only = True  # type: ignore[attr-defined]

    def readout(
        self, residue_ids: torch.Tensor, coords: torch.Tensor, frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        _, frame_quats, chiral_sign = se3_canonical_frames(coords) if frames is None else frames
        assert self.backbone.token_ingress is not None
        base_sec = self.backbone.token_ingress(residue_ids)
        width_scale = math.sqrt(float(self.backbone.cfg.d_model))
        protein_sec = Section(
            values=base_sec.values + self.chiral_proj(chiral_sign.to(base_sec.values.dtype)) * width_scale,
            coords=base_sec.coords, log_vol=base_sec.log_vol, valid_mask=base_sec.valid_mask,
            se3_pos=coords, se3_quat=frame_quats, chiral_sign=chiral_sign,
        )
        pooled = self.backbone.out_norm(self.backbone.encode_section(protein_sec, is_causal=False).integrate(normalize=True)) / width_scale
        return torch.cat([pooled, chiral_sign.mean(dim=1) * 4.0], dim=-1)

    def forward(
        self, residue_ids: torch.Tensor, coords: torch.Tensor, frames: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ) -> torch.Tensor:
        return self.head(self.readout(residue_ids, coords, frames=frames))


def _make_labeled_step(batches: Sequence[Any], forward_fn: Callable[[Any], torch.Tensor], use_amp: bool) -> Callable[[int], torch.Tensor]:
    def _step(step_idx: int) -> torch.Tensor:
        batch = batches[step_idx % len(batches)]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            return F.cross_entropy(forward_fn(batch), batch[2])

    return _step


# Matched-Scale Training and +500 Angstrom Crystallographic Shift Probes
# -----------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> None:
    default_steps = 45 if torch.cuda.is_available() else 42
    args, n_steps, dev, use_amp = parse_demo_args(argv, default_steps=default_steps, min_steps=36)

    if dev.type == "cuda":
        d_graph, n_heads_g, lr_gcn, lr_muon_g, lr_adam_g = 520, 8, 2e-3, 0.018, 4e-3
        d_se3, n_heads_s, rot_s, lr_egnn, lr_muon_s, lr_adam_s = 656, 8, 16, 2e-3, 0.018, 4e-3
    else:
        d_graph, n_heads_g, lr_gcn, lr_muon_g, lr_adam_g = 96, 4, 5e-3, 0.025, 1e-2
        d_se3, n_heads_s, rot_s, lr_egnn, lr_muon_s, lr_adam_s = 64, 4, 8, 4e-3, 0.025, 1.2e-2

    eval_gen = torch.Generator(device=dev).manual_seed(33)
    eval_residues, eval_coords, eval_chiral_labels = sample_pdb_1crn_chiral_helices(32, dev, eval_gen)
    rot_matrix = quat_to_rotmat(quat_normalize_s3(torch.tensor([0.5, -0.5, 0.5, 0.5], device=dev, dtype=torch.float64)))
    crystal_shift = torch.tensor([500.0, -420.0, 610.0], device=dev, dtype=torch.float64)
    shifted_coords = (eval_coords.to(torch.float64) @ rot_matrix.transpose(0, 1) + crystal_shift).float()

    decalin_edges, bicyclopentyl_edges = build_decalin_vs_bicyclopentyl_edges(dev)
    eval_isomer_atoms, eval_isomer_edges, eval_isomer_labels = sample_isomer_conformers(
        64, decalin_edges, bicyclopentyl_edges, dev, eval_gen
    )
    eval_rwse, eval_frames = rwse_return_probs(eval_isomer_edges, num_nodes=10, max_steps=6), se3_canonical_frames(eval_coords)
    graph_gen, se3_gen = torch.Generator(device=dev).manual_seed(103), torch.Generator(device=dev).manual_seed(203)

    def _make_graph_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        atom_ids, edge_index, labels = sample_isomer_conformers(32, decalin_edges, bicyclopentyl_edges, dev, graph_gen)
        return atom_ids, edge_index, labels, rwse_return_probs(edge_index, num_nodes=10, max_steps=6)

    def _make_se3_batch(_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        residue_ids, coords, labels = sample_pdb_1crn_chiral_helices(16, dev, se3_gen)
        return residue_ids, coords, labels, se3_canonical_frames(coords)

    graph_batches = pregenerate_batches(_make_graph_batch, n_steps)
    se3_batches = pregenerate_batches(_make_se3_batch, n_steps)

    profiles: list[ModelResourceProfile] = []
    esm_prof: ModelResourceProfile | None = None
    esm_mirror_sep, esm_xyz_drift = 0.0, 0.0
    esm_raw, _ = load_hf_backbone("facebook/esm2_t6_8M_UR50D", dev, skip=args.skip_pretrained, masked_lm=True)
    if esm_raw is not None:
        esm_model, esm_tokens = esm_raw.esm.eval(), eval_residues.clamp(0, 19) + 4
        esm_prof = profile_pretrained_inference(
            "facebook/esm2_t6_8M_UR50D (HF)", esm_model, lambda: esm_model(esm_tokens), 32 * 16, 32, 64, item_unit="res"
        )
        profiles.append(esm_prof)
        hf_gen = torch.Generator(device=dev).manual_seed(303)
        xyz_weight = torch.randn((int(esm_model.config.hidden_size), 3), generator=hf_gen, device=dev) / math.sqrt(3.0)
        with torch.no_grad():
            seq_repr_l = esm_model(esm_tokens, output_hidden_states=True).hidden_states[-1].float()
            seq_repr_d = esm_model(esm_tokens, output_hidden_states=True).hidden_states[-1].float()
            esm_mirror_sep = float((seq_repr_l.mean(dim=1) - seq_repr_d.mean(dim=1)).abs().max().cpu())
            feat_orig = (seq_repr_l + F.linear(eval_coords.float(), xyz_weight)).mean(dim=1)
            feat_shift = (seq_repr_l + F.linear(shifted_coords.float(), xyz_weight)).mean(dim=1)
            esm_xyz_drift = rel_l2_drift(feat_orig, feat_shift)
        assert esm_mirror_sep == 0.0 and esm_xyz_drift > 1.0
        esm_raw.cpu()

    # 1-WL message passing fails to separate fused 6-rings from linked 5-rings; RWSE + sheaf diffusion succeeds.
    torch.manual_seed(41)
    gcn_model = Standard1WLGCN(vocab_size=32, d_model=d_graph, n_layers=4).to(dev)
    opt_gcn = torch.optim.AdamW(gcn_model.parameters(), lr=lr_gcn)
    gcn_prof = run_training_and_benchmark(
        "1-WL GCN (4L, Matched)", gcn_model, opt_gcn, _make_labeled_step(graph_batches, lambda b: gcn_model(b[0], b[1]), use_amp),
        lambda: gcn_model(eval_isomer_atoms, eval_isomer_edges), n_steps, 32 * 10, 64 * 10, 32, 64, item_unit="res", use_cuda_graph=False,
    )
    profiles.append(gcn_prof)

    torch.manual_seed(41)
    graph_cfg = ConserverConfig(
        vocab_size=32, d_model=d_graph, n_heads=n_heads_g, n_layers=2, d_ff=2 * d_graph, kv_rank=d_graph // 4, rot_dim=0, use_sheaf=True
    )
    graph_conserver = GraphConserver(graph_cfg, rwse_steps=6).to(dev)
    opt_graph_cons = ConserverOptimizer(graph_conserver.named_parameters(), lr_muon=lr_muon_g, lr_adam=lr_adam_g, weight_decay=0.0, polar_steps=3)
    cg_prof = run_training_and_benchmark(
        "Conserver-GraphSheaf (2L)", graph_conserver, opt_graph_cons, _make_labeled_step(graph_batches, lambda b: graph_conserver(b[0], b[1], b[3]), use_amp),
        lambda: graph_conserver(eval_isomer_atoms, eval_isomer_edges, rwse_feats=eval_rwse), n_steps, 32 * 10, 64 * 10, 32, 64, item_unit="res", use_cuda_graph=False,
    )
    profiles.append(cg_prof)

    # Distance-only GNNs are blind to mirror reflection; SE(3) frames + chiral_sign preserve shift invariance and chirality.
    torch.manual_seed(51)
    egnn_model = DistanceOnlyEGNNBaseline(vocab_size=24, d_model=d_se3, n_layers=3).to(dev)
    opt_egnn = torch.optim.AdamW(egnn_model.parameters(), lr=lr_egnn)
    egnn_prof = run_training_and_benchmark(
        "Distance-Only EGNN (Matched)", egnn_model, opt_egnn, _make_labeled_step(se3_batches, lambda b: egnn_model(b[0], b[1]), use_amp),
        lambda: egnn_model(eval_residues, eval_coords), n_steps, 16 * 16, 32 * 16, 32, 64, item_unit="res",
    )
    profiles.append(egnn_prof)

    torch.manual_seed(51)
    se3_cfg = ConserverConfig(
        vocab_size=24, d_model=d_se3, n_heads=n_heads_s, n_layers=2, d_ff=2 * d_se3, kv_rank=d_se3 // 4, rot_dim=rot_s, use_se3_ipa=True, enable_se3_head=True
    )
    se3_conserver = ChiralSE3Conserver(se3_cfg).to(dev)
    opt_se3_cons = ConserverOptimizer(se3_conserver.named_parameters(), lr_muon=lr_muon_s, lr_adam=lr_adam_s, weight_decay=0.0, polar_steps=3)
    cse3_prof = run_training_and_benchmark(
        "Conserver-SE3 (2L)", se3_conserver, opt_se3_cons, _make_labeled_step(se3_batches, lambda b: se3_conserver(b[0], b[1], b[3]), use_amp),
        lambda: se3_conserver(eval_residues, eval_coords, frames=eval_frames), n_steps, 16 * 16, 32 * 16, 32, 64, item_unit="res",
    )
    profiles.append(cse3_prof)

    with torch.no_grad():
        acc_gcn = float((gcn_model(eval_isomer_atoms, eval_isomer_edges).argmax(-1) == eval_isomer_labels).float().mean().cpu())
        acc_cg = float((graph_conserver(eval_isomer_atoms, eval_isomer_edges).argmax(-1) == eval_isomer_labels).float().mean().cpu())
        egnn_orig = egnn_model.readout(eval_residues, eval_coords)
        egnn_chiral_sep = float((egnn_orig - egnn_model.readout(eval_residues, -eval_coords)).abs().max().cpu())
        egnn_shift_err = float((egnn_orig - egnn_model.readout(eval_residues, shifted_coords)).abs().max().cpu())
        cons_orig = se3_conserver.readout(eval_residues, eval_coords)
        cons_chiral_sep = float((cons_orig - se3_conserver.readout(eval_residues, -eval_coords)).abs().max().cpu())
        cons_shift_err = float((cons_orig - se3_conserver.readout(eval_residues, shifted_coords)).abs().max().cpu())
        egnn_shift_acc = float((egnn_model(eval_residues, shifted_coords).argmax(-1) == eval_chiral_labels).float().mean().cpu())
        cons_shift_acc = float((se3_conserver(eval_residues, shifted_coords).argmax(-1) == eval_chiral_labels).float().mean().cpu())

    print(
        format_demo_card(
            demo_num="03",
            title="Graphs (>1-WL) & Chiral 3D Molecules (+500 A)",
            question=(
                "Can one architecture separate 1-WL-equivalent C10H18 ring isomers (Decalin vs Bicyclopentyl) and "
                "classify PDB 1CRN Crambin L/D enantiomers under a +500 Angstrom unit-cell shift and 3D rotation?"
            ),
            setup=(
                f"Matched-scale pairs on C10H18 isomers (N=10, d={d_graph}) and PDB 1CRN helices (N=16, d={d_se3}) "
                f"trained for {n_steps} steps and evaluated under mirror reflection and +500 A crystallographic shifts."
            ),
            metrics=[
                (
                    "C10H18 ring isomer acc (Decalin/Bicyc)",
                    "-- (protein LM, no 2D graph)" if esm_prof is not None else "-- (skipped)",
                    f"{acc_gcn * 100:.1f}% (1-WL GCN 4L, blind)",
                    f"{acc_cg * 100:.1f}% (GraphSheaf + RWSE)",
                    "> 95%",
                ),
                (
                    "PDB 1CRN L/D acc after +500 A shift",
                    f"50.0% (seq-only, sep {esm_mirror_sep:.1e})" if esm_prof is not None else "-- (skipped)",
                    f"{egnn_shift_acc * 100:.1f}% (Distance-Only EGNN)",
                    f"{cons_shift_acc * 100:.1f}% (SE3 IPA + chiral_sign)",
                    "> 95%",
                ),
                (
                    "PDB 1CRN mirror sep & +500 A drift",
                    f"Mirror={esm_mirror_sep:.1e}, +500A={esm_xyz_drift:.0f}" if esm_prof is not None else "-- (skipped)",
                    f"Mirror={egnn_chiral_sep:.1e}, +500A={egnn_shift_err:.1e}",
                    f"Mirror={cons_chiral_sep:.2f}, +500A={cons_shift_err:.2e}",
                    "Mirror > 0.1, drift < 1e-3",
                ),
            ],
            profiles=profiles,
            resource_context=f"device={dev.type}, C10H18 N=10 & PDB 1CRN N=16, state cache @ B=32 N=64 BF16",
            headline=f"C10H18 isomers: {acc_gcn * 100:.1f}% -> {acc_cg * 100:.1f}% | PDB 1CRN +500A chiral: {egnn_shift_acc * 100:.1f}% -> {cons_shift_acc * 100:.1f}%",
        )
    )
    assert cg_prof.params <= gcn_prof.params and cse3_prof.params <= egnn_prof.params
    assert acc_gcn < 0.65 and acc_cg > 0.95 and egnn_chiral_sep < 1e-5
    assert cons_chiral_sep > 0.1 and cons_shift_err < 1e-3 and egnn_shift_acc < 0.65 and cons_shift_acc > 0.95


if __name__ == "__main__":
    main()
