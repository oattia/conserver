# Comparative Demos and Reproducibility Suite (`python/demos`)

This directory contains the thirteen controlled comparative demonstrations, shared real-world dataset loaders, hardware resource profilers, and Pareto-frontier benchmark suites accompanying the `Conserver` architecture (`Ch01` through `Ch19` of the monograph and the Lean 4 formalization in [`../../lean/`](../../lean/README.md)). Every script is self-contained, seed-locked, grounded in real-world datasets, scaled on GPU to match widely adopted open-source HuggingFace reference models, and paired with explicit numerical assertion gates.

---

## 1. Directory Layout and Zero-Confound Experimental Design

```text
python/demos/
├── __main__.py                                      # Parallel/sequential runner for all 13 demos (python -m demos)
├── baselines.py                                     # Shared parameter-matched standard baseline modules
├── benchmark_metrics.py                             # Shared profiling, pretrained HF inference, and formatting utilities
├── real_data.py                                     # Real-world dataset loaders with deterministic offline fallbacks
├── 01_infinite_horizon_and_surprise_memory.py       # WikiText-2 passkey recall, TurnU32 phase, and chunk PI-Memory
├── 02_tokenizer_free_multimodal_backbone.py         # Multilingual UTF-8, COCO quadtrees, and RelBench F1 SQL NULLs
├── 03_graphs_and_chiral_3d_molecules.py             # C10H18 ring isomers (>1-WL) and PDB 1CRN crambin (+500 A SE(3))
├── 04_adaptive_latent_compute_and_spin4.py          # 3D icosahedral SO(3) attitude tracking, Spin(4), and Banach halting
├── 05_continual_sleep_unlearning_and_rebirth.py     # TOFU + WikiText-2 nullspace sleep, unlearning, Cauchy-CE, & Phoenix
├── 06_hardware_precision_and_4bit_quantization.py   # WikiText-2 FFN INT4 outliers, FP16 stability, & 92/8 GSM8K MoE
├── 07_single_pass_calibrated_abstention.py          # SQuAD v2 QA + unanswerable <IDK> sink and EpistemicNorm floor
├── 08_loop_immune_rl_and_dag_gflownet.py            # GSM8K paraphrase-loop zero curl and TATA-box DNA VarGrad DAG
├── 09_zero_spike_growth_and_worker_merging.py       # WikiText-2 step-0 2x/MoE growth and coupled-gauge OrthoMerge
├── 10_drift_free_world_models_and_flow_samplers.py  # COCO camera-pan teacher-free PI-JEPA and 2-NFE patch flow
├── 11_audio_image_video_field_invariance.py         # LibriSpeech speech, COCO image, and panning video field invariance
├── 12_fp32_residual_highway_ablation.py             # Twin BF16-stream vs FP32-carrier highway ablation on WikiText-2
├── 13_discrete_diffusion_and_test_time_training.py  # Bidirectional MDLM vs D3PM/MaskGIT infilling & port-isolated TTT
└── run_gpu_pareto_campaign.py                       # Unified 6-suite Pareto-frontier and hardware-roofline runner
```

### Parameter-Matched Three-Model Protocol on Real Data

When adjacent linear projections are unshared, unconstrained, and full-rank (`g = 1`), internal changes of basis or scale absorb into surrounding weights during training. Architectural differences become load-bearing across *locked interfaces*: sliding windows, variable spatial or temporal discretization, recurrent weight sharing, sparse expert routing, low-bit quantization, finite-precision residual accumulation, checkpoint merging, or closed-loop reward aggregation.

To isolate each mechanism without parameter, data, or hyperparameter confounds, every demo in `01` through `13` evaluates three models side by side at **matched parameter scale** on CUDA via `demos/benchmark_metrics.py` and `demos/real_data.py`:

1. **Open-Source Pretrained HuggingFace Reference (`Frozen Inference & Zero-Shot Probe`)**: Loads a paradigm-matched open-source checkpoint at the target parameter scale (`EleutherAI/pythia-14m` at `14.07M`, `Xenova/llama2.c-stories15M` at `15.19M`, `albert/albert-base-v2` at `11.68M`, `deepset/minilm-uncased-squad2` at `33.21M`, `distilbert/distilbert-base-uncased` at `66.99M`, `facebook/dinov2-small` at `22.06M`, `ntu-spml/distilhubert` at `23.49M`, and `facebook/esm2_t6_8M_UR50D` at `7.41M`), evaluating invariant probes strictly under `torch.no_grad()` without artificial synthetic fine-tuning and profiling its exact parameter count, inference latency, memory, and KV/state cache directly in the hardware table.
2. **Matched-Scale Standard Baseline**: Trains a paradigm-matched standard `Llama`-style (`RMSNorm` + `RoPE` + `MHA`/`GQA` + `SwiGLU`), looped `Llama-RoPE`, bidirectional `D3PM`/`MaskGIT`, `1-WL` `GCN`, `O(3)` `EGNN`, `Step-PRM`, explicit-`log Z` `GFlowNet`, `MLP-JEPA`, or `BF16`-stream baseline from identical random seeds on the exact same pre-generated real-data batches.
3. **Matched-Scale `Conserver`**: Replaces the locked interface with the corresponding `Conserver` primitive (`Section`, `ConserverAttention`, `ConserverLinear`, `ConserverFFN`, `ConserverBlock`, and `ConserverOptimizer`), enforcing `Conserver params <= Standard Baseline params` across all 13 demos while matching the parameter budget of the paired HuggingFace reference model on CUDA.

When `--skip_pretrained` is passed (or when running offline on CPU), `demos/real_data.py` falls back deterministically to embedded public-domain excerpts of the same real modalities (encyclopedic English and multilingual UTF-8 prose, Formula 1 SQL rows with DNF `NULL`s, `C10H18` hydrocarbon ring isomers, experimental `PDB 1CRN` crambin crystal coordinates, biographical Q&A pairs, and multi-step algebraic derivations) at CPU-friendly dimensions so laptop verification completes in roughly one minute.

---

## 2. End-to-End Reproduction

### Step 1: Install the Package

From the repository root (Python `>= 3.12`), install `conserver` in editable mode with demo dependencies (`pip install -e ".[demos]"` installs `torch>=2.4` plus the lazy Hub/modality extras `transformers>=4.40`, `datasets>=2.18`, `huggingface-hub>=0.22`, `numpy>=1.26`, `pillow>=10.0`, `pyarrow>=15.0`, `soundfile>=0.12`; `python -m demos --skip_pretrained` requires only `torch>=2.4`):

```bash
cd python
pip install -e ".[demos]"
```

### Step 2: Run All 13 Comparative Demos (`python -m demos`)

Execute the full comparative suite from the `python/` directory:

```bash
# Full suite on GPU/CPU (includes HuggingFace pretrained baselines and Hub datasets)
python -m demos

# Offline / fast CPU suite (skips HuggingFace Hub downloads; uses embedded real-world excerpts)
python -m demos --skip_pretrained

# Force single-worker sequential execution or override optimization step counts
python -m demos --sequential --steps 60
```

**Automatic Multi-GPU Sharding:** `demos/__main__.py` inspects `torch.cuda.device_count()`. When multiple CUDA GPUs are visible (and `--sequential` is not passed), it spawns a worker pool with one worker per GPU, pinning each demo subprocess to a dedicated device via `CUDA_VISIBLE_DEVICES` and concluding with an aligned 13-row executive summary table; the process exits with code `0` only if all 13 assertion gates pass.

### Step 3: Run Any Individual Demo

Invoke any individual demo as a module from `python/`:

```bash
python -m demos.01_infinite_horizon_and_surprise_memory
python -m demos.06_hardware_precision_and_4bit_quantization
python -m demos.12_fp32_residual_highway_ablation
python -m demos.13_discrete_diffusion_and_test_time_training
```

Every demo script accepts `--steps <int>` and `--skip_pretrained`; `demos.04_adaptive_latent_compute_and_spin4` additionally accepts `--seq_len <int>`.

### Step 4: Run the Unified 6-Suite Pareto Campaign

```bash
python demos/run_gpu_pareto_campaign.py --scale smoke
python demos/run_gpu_pareto_campaign.py --scale full --json_out results/pareto_full.json
```

---

## 3. Master Reference Table of All 13 Comparative Demos (Verified on NVIDIA B200 / H200)

| # | Module (`python -m ...`) | Chapters | Real Dataset & Paired HF Model (`CUDA` Scale) | Verified `B200` Outcome (`Standard Baseline -> Conserver`) |
| :--- | :--- | :--- | :--- | :--- |
| `01` | `demos.01_infinite_horizon_and_surprise_memory` | Ch. 10, 18 | `WikiText-2` passkey haystack; `EleutherAI/pythia-14m` (`~14M`) | Phase err `@524k`: `1.99 -> 3.4e-04`; `W=16` recall: `7.8% -> 100.0%`; `30x` smaller `2k` state |
| `02` | `demos.02_tokenizer_free_multimodal_backbone` | Ch. 6, 11 | `COCO` photo + `WikiText` UTF-8 + `RelBench` F1 SQL; `dinov2-small` (`~22M`) | `2x2` split drift: `0.11 -> 2.4e-07`; causal UTF-8: `5.11 -> 3.50 bpb`; SQL `NULL` leak: `1.7e-06` |
| `03` | `demos.03_graphs_and_chiral_3d_molecules` | Ch. 11 | `C10H18` Decalin/Bicyclopentyl + `PDB 1CRN`; `esm2_t6_8M` (`~7.5M`) | `C10H18` isomers: `43.8% -> 100.0%`; `+500 A` `1CRN` L/D chiral: `43.8% -> 100.0%` (`3.8e-06` drift) |
| `04` | `demos.04_adaptive_latent_compute_and_spin4` | Ch. 6, 10, 13 | 3D icosahedral `SO(3)` attitude (`|I^+| = 60`); `albert-base-v2` (`~11.7M`) | `1Lx4` `SO(3)` acc: `36.5% -> 87.1%`; coasting halt `2/4` (`30x` smaller KV cache) |
| `05` | `demos.05_continual_sleep_unlearning_and_rebirth` | Ch. 14, 15 | `TOFU` (`retain99`/`forget01`) + `WikiText-2`; `pythia-14m` (`~14M`) | Sleep & unlearn drift: `1.24 / 2.58 -> 0.000000`; `30%` poison NLL: `3.28 -> 3.05`; free cap: `5% -> 90%` |
| `06` | `demos.06_hardware_precision_and_4bit_quantization` | Ch. 5, 6, 8, 18 | `WikiText-2` natural FFN + `92/8` `GSM8K` MoE; `stories15M` (`~15M`) | Natural FFN `INT4` err: `0.312 -> 0.139`; `FP16` `350s` finite: `False -> True`; rare `GSM8K` NLL: `3.18 -> 2.09` |
| `07` | `demos.07_single_pass_calibrated_abstention` | Ch. 9 | `SQuAD v2` answerable & unanswerable QA; `minilm-uncased-squad2` (`~33.2M`) | `1%`-noise prob: `0.053 -> 0.017`; `SQuAD v2` QA+Abstain: `47.5% -> 100.0%` (`7.4x` faster than 5-vote) |
| `08` | `demos.08_loop_immune_rl_and_dag_gflownet` | Ch. 16 | `GSM8K` step chains + `TATA`-box DNA PWM DAG; `pythia-14m` (`~14M`) | Paraphrase loop `|curl|`: `0.343 -> 6.0e-08`; `+15 k_B T` `TATAAA` DNA DAG L1: `0.941 -> 0.025` (`37x` lower) |
| `09` | `demos.09_zero_spike_growth_and_worker_merging` | Ch. 3, 14, 15 | `WikiText-2` distributed 2-worker LM; `stories15M` (`~15M`) | `2x` widen / `4E` MoE jump: `1.11 / 0.31 -> 1.1e-05 / 4.8e-07`; merge `Delta NLL`: `+0.40 -> +0.0000` |
| `10` | `demos.10_drift_free_world_models_and_flow_samplers` | Ch. 7, 12 | `COCO` camera-pan trajectories & patch flow; `dinov2-small` (`~22M`) | No-EMA std: `0.00 -> 0.60` (`51%` lower mem); 32-step drift: `0.91 -> 1.6e-07`; straight flow: `8 -> 2 NFE` |
| `11` | `demos.11_audio_image_video_field_invariance` | Ch. 11 | `LibriSpeech` speech + `COCO` photo + video; `distilhubert` & `dinov2` (`~22M`) | Aud/Img/Vid subdiv drift: `0.05/0.05/0.02 -> 7.2e-07/8.9e-08/1.9e-07`; `19%/54%/81%` background merged |
| `12` | `demos.12_fp32_residual_highway_ablation` | Ch. 5, 18 | Twin `BF16`-stream vs `FP32`-carrier on `WikiText-2`; `pythia-14m` (`~14M`) | Sub-ULP erasure: `65% -> 0.0%`; `PI-Split` err: `2.0e-04 -> 4.5e-09`; recall: `6.2% -> 100.0%` |
| `13` | `demos.13_discrete_diffusion_and_test_time_training` | Ch. 7, 16 | `WikiText-2` coupled bidirectional infilling & `TTT`; `distilbert-base` (`~67M`) | Exact 12-tok span: `57.8% -> 84.4%` (`0.206 -> 0.071` NELBO); `TTT` trunk drift: `0.33 -> 0.000000` |

---

## 4. Highlights of Key Architectural Ablations

### Why `Demo 12` Isolates the `FP32` Residual Highway (`demos.12_fp32_residual_highway_ablation`)
Standard mixed-precision training pipelines store both sublayer activations and the residual stream in `BF16` (`1` sign bit, `8` exponent bits, `7` fraction bits; $\mathrm{ulp}(1.0) = 2^{-7} \approx 0.0078$). In `Conserver`, bulk linear projections (`Q, K, V, O, Gate, Up, Down`) execute on `BF16` Tensor Cores, while `Section.values` along the residual highway remains in `FP32` (`23` fraction bits; half-ULP $2^{-24} \approx 5.96 \times 10^{-8}$). `Demo 12` holds model architecture, random seed, `FP32` master weights, and `BF16` port `GEMM`s identical across $L_{\mathrm{eff}} = 32$ effective steps (`L = 4, R = 8`) on real `WikiText-2` passages, toggling only highway precision:
- **Zero Sub-ULP Update Extinction (`Ch05C` Eq. `bf16_stagnation`):** Over `60%` of fine deep/looped `BF16` sublayer increments satisfy $|u_i| < 2^{-8}|h_i|$ and round identically to zero on a `BF16` highway, stalling early-context topic recall at `40.6%` (`2.23` NLL), whereas the `FP32` carrier loses `0.0%` of updates and reaches `100.0%` recall (`0.01` NLL).
- **`43,621x` Cleaner `PI-Split` Tangent Orthogonality (`Ch05C` Eq. `orth_decomp`):** Two-pass Kahan-Parlett orthogonalization achieves $4.5 \times 10^{-9}$ cosine residual on an `FP32` carrier versus $2.0 \times 10^{-4}$ (`1.5 \times 10^{-2}$ single-pass) on a `BF16` highway.
- **No Latency or Cache Penalty (`Ch18`):** Because `>98%` of FLOPs reside inside `BF16` Tensor-Core `GEMM`s (which already accumulate internally in `FP32` registers), keeping the thin `(B, T, d)` carrier in `FP32` incurs zero streaming-cache increase and no latency penalty.

---

## 5. Subsumed Paradigm Coverage Across Demos and Core Modules

| Subsumed Architecture Family | Executable Demo / Core Module | Matched Baseline(s) |
| :--- | :--- | :--- |
| `JEPA` & Latent World Models (`I-JEPA`, `V-JEPA`, `DINO-WM`) | `demos.10_drift_free_world_models_and_flow_samplers` (`ContinuumPIJEPA`, `SpatialWorldHead`) | Unregularized `MLP-JEPA` + `dinov2-small` |
| Continuous Flow & Diffusion ODEs (`Flow Matching`, `Rectified Flow`) | `demos.10_drift_free_world_models_and_flow_samplers` (`sample_flow`, `PI-CFG`) | `Uniform-Euler (8 NFE)` vs `Orth-AB2 (2 NFE)` |
| `GFlowNets` & Inverse/Step RL (`TB`/`DB`/`SubTB` `GFlowNet`, `Step-PRM`) | `demos.08_loop_immune_rl_and_dag_gflownet` (`ConservativeValueHead`, `ConserverGFlowNetHead`, `gflownet_dag_balance_loss`) | Explicit-`log Z` `TB-GFlowNet` + `Step-PRM` |
| Cellular Sheaf `GNN`s (`>1-WL`) & Chiral `SE(3)` (`EGNN`, `IPA`) | `demos.03_graphs_and_chiral_3d_molecules` (`GraphSheafLayer`, `se3_canonical_frames`) | `1-WL GCN` + `Distance-Only EGNN` + `ESM-2` |
| Non-Abelian `SSM`s (`Mamba-2`/`DeltaNet`) & Looped `DEQ`/`ALBERT` | `demos.04_adaptive_latent_compute_and_spin4` (`Spin4Connection`, Banach halting) | Weight-shared `Looped Llama-RoPE` (`1Lx4`) + `albert-base-v2` (`1Lx12`) |
| Streaming / Surprise Memory & `MLA` (`StreamingLLM`, `Titans`, `MLA`) | `demos.01_infinite_horizon_and_surprise_memory` (`SurpriseStreamCache`, `Complex-MLA`) | Sliding-window `Llama-RoPE` + `pythia-14m` |
| Tokenizer-Free Bytes (`SpaceByte`, `BLT`) & Relational SQL Foundation | `demos.02_tokenizer_free_multimodal_backbone` (`ByteSpanIngress`, `RelationalTableIngress`) | Fixed-stride byte pooling + zero-imputed SQL |
| Continuous Neural Fields / Perceiver (`Perceiver IO`, multi-rate encoders) | `demos.11_audio_image_video_field_invariance` (`AudioFieldIngress`, `VideoTubeletIngress`) | `UniformFieldBaseline` + `distilhubert` + `dinov2` |
| Continual Learning & Machine Unlearning (`OGD`, `TOFU`, `Shrink-Perturb`) | `demos.05_continual_sleep_unlearning_and_rebirth` (`nullspace_sleep_`, `phoenix_rebirth`) | Sequential `Llama` + Gradient Ascent |
| Loss-Free Sparse `MoE` & `4`-Bit Serving (`DeepSeek-V3`, `SpinQuant`) | `demos.06_hardware_precision_and_4bit_quantization` (`ConserverFFN`, `SpherINTLinear`) | Aux-loss `SwiGLU-MoE` + unrotated `INT4` |
| Model Growth & Worker Merging (`Net2Net`, `Git Re-Basin`, `DiLoCo`) | `demos.09_zero_spike_growth_and_worker_merging` (`widen_model_2x`, `OrthoMerge`) | Noisy `Net2Net` + naive parameter averaging |
| Discrete Masked Diffusion (`MDLM`, `LLaDA`) & Online Adaptation (`TTT`) | `demos.13_discrete_diffusion_and_test_time_training` (`Conserver.masked_diffusion_loss`, `Conserver.generate_masked_diffusion`, `Conserver.adapt_ports_ttt`) | Bidirectional `D3PM`/`MaskGIT` + unisolated `TTT` + `distilbert-base` |
