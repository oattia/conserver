import Conserver.Verification.FloatNumerics

/-!
# Differential Test Vector Exporter (`lake exe export_vectors`)

**Monograph Alignment**: Appendix A (*Guide to the Companion Lean 4 Formalization*, `appA_lean_guide.tex`)
**Python Counterpart**: `mini_conserver/mini_conserver.py`, `conserver/linear_and_gates.py`,
`conserver/ffn_moe_and_block.py`, `conserver/orthogonal_retraction.py`, &
`conserver/conservation_diagnostics.py`

Evaluates deterministic IEEE-754 Binary64 reference vectors (`18` significant digits) for core
`Conserver` primitives (`epistemicNormF`, `boundedMixedParityGLUF`, `tangentPiSplitF`,
`complexBandLinear2x2F`, `dyadicPolarQuinticStepF`, `binaryTurnRoPE2DF`), baseline Transformer
blocks (`rmsNormF`, `swigluF`, `attentionHeadF`, `adaLNZeroBlockF`), trajectory conservation
diagnostics, covariant composite action & Euler–Lagrange residuals, and discrete shadow-Hamiltonian
symplectic `2`-form preservation, writing `test_vectors.json`.
-/

namespace Conserver.ExportVectors

/-! ## 1. Trajectory & Conservation Diagnostic Functionals -/

def computeChordKineticRatio (H : Array Mat) : Vec :=
  let L := (H.size - 1).toFloat
  let H0 := H.getD 0 #[]
  let HL := H.getD (H.size - 1) #[]
  let chordMean := meanFloat <| Array.ofFn (n := H0.size) fun n =>
    normSq (vecSub (HL.getD n.val #[]) (H0.getD n.val #[]))
  Array.ofFn (n := H.size - 1) fun l =>
    let Hl := H.getD l.val #[]
    let Hnext := H.getD (l.val + 1) #[]
    let stepMean := meanFloat <| Array.ofFn (n := Hl.size) fun n =>
      normSq (vecSub (Hnext.getD n.val #[]) (Hl.getD n.val #[]))
    (L * L) * stepMean / chordMean

def computeSphericalSpeed (H : Array Mat) : Vec :=
  let L := (H.size - 1).toFloat
  Array.ofFn (n := H.size - 1) fun l =>
    let Hl := H.getD l.val #[]
    let Hnext := H.getD (l.val + 1) #[]
    let angMean := meanFloat <| Array.ofFn (n := Hl.size) fun n =>
      let u := normalize (Hl.getD n.val #[])
      let v := normalize (Hnext.getD n.val #[])
      let th := acosCR (clamp (-1.0) 1.0 (dot u v))
      th * th
    (L * L) * angMean

def computeRadialWeightedKinetic (H : Array Mat) : Vec :=
  let L := (H.size - 1).toFloat
  Array.ofFn (n := H.size - 1) fun l =>
    let Hl := H.getD l.val #[]
    let Hnext := H.getD (l.val + 1) #[]
    let radMean := meanFloat <| Array.ofFn (n := Hl.size) fun n =>
      let hl := Hl.getD n.val #[]
      let u := normalize hl
      let v := normalize (Hnext.getD n.val #[])
      normSq hl * normSq (vecSub v u)
    (L * L) * radMean

def computeFisherMetricSpeed (H : Array Mat) (G : Mat) : Vec :=
  let L := (H.size - 1).toFloat
  Array.ofFn (n := H.size - 1) fun l =>
    let Hl := H.getD l.val #[]
    let Hnext := H.getD (l.val + 1) #[]
    let fishMean := meanFloat <| Array.ofFn (n := Hl.size) fun n =>
      let dh := vecSub (Hnext.getD n.val #[]) (Hl.getD n.val #[])
      dot dh (matVec G dh)
    (L * L) * fishMean

def computeCurvatureRatio (H : Array Mat) : Vec :=
  let L := (H.size - 1).toFloat
  let L4 := L * L * L * L
  let H0 := H.getD 0 #[]
  let HL := H.getD (H.size - 1) #[]
  let chordMean := meanFloat <| Array.ofFn (n := H0.size) fun n =>
    normSq (vecSub (HL.getD n.val #[]) (H0.getD n.val #[]))
  Array.ofFn (n := H.size - 2) fun k =>
    let l := k.val + 1
    let Hprev := H.getD (l - 1) #[]
    let Hcurr := H.getD l #[]
    let Hnext := H.getD (l + 1) #[]
    let accMean := meanFloat <| Array.ofFn (n := Hcurr.size) fun n =>
      let d2 := vecAdd (vecSub (Hnext.getD n.val #[]) (vecScale 2.0 (Hcurr.getD n.val #[])))
        (Hprev.getD n.val #[])
      normSq d2
    L4 * accMean / chordMean

def computeNormalizedCommutator (C G : Mat) : Float :=
  let Ctilde := matScale (1.0 / matTrace C) C
  let Gtilde := matScale (1.0 / matTrace G) G
  let comm := matSub (matMul Ctilde Gtilde) (matMul Gtilde Ctilde)
  frobSq comm / (frobSq Ctilde * frobSq Gtilde)

def computeCodingRate (eps : Float) (C : Mat) : Float :=
  let d := C.size
  let M := matAdd (matEye d) (matScale (1.0 / (eps * eps)) C)
  0.5 * Float.log (detMat M)

def computeMimoCapacity (C G : Mat) : Float :=
  let d := C.size
  let M := matAdd (matEye d) (matMul C G)
  0.5 * Float.log (detMat M)

def computeCrooksSpeedDefect (d_kl : Vec) : Float :=
  let L := d_kl.size.toFloat
  let sumD := d_kl.foldl (· + ·) 0.0
  let sumSqrt := (d_kl.map Float.sqrt).foldl (· + ·) 0.0
  L * sumD - sumSqrt * sumSqrt

def computeVoGramBalanceDefect (W_V W_O : Mat) : Float :=
  let gramV := matMul W_V (matTranspose W_V)
  let gramO := matMul (matTranspose W_O) W_O
  let diffNorm := Float.sqrt (frobSq (matSub gramV gramO))
  diffNorm / (frobSq W_V + frobSq W_O)

def computeMeanCoherenceRatio (rows : Mat) : Float :=
  let mu := meanVec rows
  let meanNormSq := meanFloat (rows.map normSq)
  normSq mu / meanNormSq

def computeExcessKurtosis (rows : Mat) : Float :=
  let mu := meanVec rows
  let d := mu.size.toFloat
  let kurtMean := meanFloat <| rows.map fun r =>
    let diff := vecSub r mu
    let m4 := diff.foldl (fun acc z => acc + z * z * z * z) 0.0
    let m2 := normSq diff
    m4 / (m2 * m2)
  (d / 3.0) * kurtMean - 1.0

/-! ## 2. Deterministic Test Inputs & JSON Export -/

@[noinline]
def buildV2VectorsJson : String :=
  let v2_logits : Vec := #[1.25, -0.45, 0.80, -1.10]
  let v2_p_sink : Float := 0.30
  let v2_b_cal : Float := -0.15
  let v2_shift_c : Float := 3.50
  let v2_idk_logit := covariantAbstainLogitF v2_logits v2_p_sink v2_b_cal
  let v2_idk_logit_shifted :=
    covariantAbstainLogitF (v2_logits.map (· + v2_shift_c)) v2_p_sink v2_b_cal
  let v2_probs_vp1 := softmaxVecF (v2_logits.push v2_idk_logit)

  let v2_dk : Nat := 2
  let v2_Q : Mat := #[
    #[ 0.60, -0.35],
    #[-0.25,  0.80],
    #[ 0.45,  0.50]
  ]
  let v2_K : Mat := #[
    #[ 0.50,  0.20],
    #[-0.40,  0.65],
    #[ 0.30, -0.55]
  ]
  let v2_V : Mat := #[
    #[ 0.90, -0.30],
    #[-0.50,  0.75],
    #[ 0.25,  0.60]
  ]
  let v2_log_vol : Vec := #[0.20, -0.35, 0.55]
  let v2_b_sink : Float := -0.40
  let (v2_direct_out, v2_sdpa_psink) :=
    directMeasureSinkSDPAF v2_dk v2_Q v2_K v2_V v2_log_vol v2_b_sink
  let v2_aug_out :=
    augmentedMeasureSinkSDPAF v2_dk v2_Q v2_K v2_V v2_log_vol v2_b_sink

  let v2_Q_orth : Mat := #[
    #[ 0.60, -0.80,  0.00,  0.00],
    #[ 0.80,  0.60,  0.00,  0.00],
    #[ 0.00,  0.00,  0.80, -0.60],
    #[ 0.00,  0.00,  0.60,  0.80]
  ]
  let v2_J_skew : Mat := #[
    #[ 0.00, -1.00,  0.00,  0.00],
    #[ 1.00,  0.00,  0.00,  0.00],
    #[ 0.00,  0.00,  0.00, -1.00],
    #[ 0.00,  0.00,  1.00,  0.00]
  ]
  let v2_A_stiff4 : Mat := #[
    #[ 0.40,  0.08, -0.04,  0.02],
    #[ 0.08,  0.55,  0.06, -0.03],
    #[-0.04,  0.06,  0.30,  0.05],
    #[ 0.02, -0.03,  0.05,  0.45]
  ]
  let v2_h : Vec := #[0.85, -0.40, 0.55, -0.25]
  let v2_p : Vec := #[-0.30, 0.70, 0.20, 0.60]
  let v2_h_next : Vec := #[0.65, -0.15, 0.70, -0.05]
  let v2_v_flow : Vec := #[-0.20, 0.25, 0.15, 0.20]
  let v2_sod_bivector := matSub (outerProd v2_p v2_h) (outerProd v2_h v2_p)
  let v2_weyl_virial := dot v2_p v2_h
  let v2_shadow_ham := discreteShadowHamiltonianF v2_A_stiff4 v2_h v2_h_next
  let v2_so2_helicity := dot v2_p (matVec v2_J_skew v2_h)
  let v2_auto_pairing := dot v2_p v2_v_flow

  let v2_fine_vals : Mat := #[
    #[ 0.80, -0.20,  0.40],
    #[ 0.40,  0.60, -0.10],
    #[-0.50,  0.30,  0.70],
    #[ 0.10, -0.70,  0.50],
    #[ 0.60,  0.25, -0.45],
    #[-0.30,  0.85,  0.15]
  ]
  let v2_fine_lv : Vec := #[0.10, 0.50, -0.20, 0.40, 0.30, -0.30]
  let v2_rg_group : Nat := 2
  let (v2_coarse_vals, v2_coarse_lv, v2_causal_idx, v2_pullback_vals) :=
    causalRgHourglassF v2_fine_vals v2_fine_lv v2_rg_group

  let v2_K_hat : Mat := #[
    #[ 0.60, -0.80,  0.00],
    #[ 0.00,  0.80,  0.60],
    #[-0.80,  0.00,  0.60],
    #[ 0.36,  0.48, -0.80]
  ]
  let v2_mem_V : Mat := #[
    #[ 1.10, -0.50],
    #[-0.40,  0.90],
    #[ 0.75,  0.35],
    #[-0.65, -0.25]
  ]
  let v2_mem_beta : Vec := #[0.85, 0.60, 1.00, 0.75]
  let (v2_mem_pre, v2_mem_post, v2_mem_post_res, v2_S_final) :=
    piMemoryPostWriteF v2_K_hat v2_mem_V v2_mem_beta

  let v2_X_s32 : Mat := #[
    #[ 1.40, -0.55,  0.85],
    #[-0.35,  1.15,  0.60]
  ]
  let v2_prescaled_s32 := schatten32PrescaleF v2_X_s32
  let v2_polar_5step := iteratePolarQuinticF 5 v2_prescaled_s32
  let v2_v_cond : Vec := #[0.80, -0.60, 0.50, -0.25]
  let v2_v_uncond : Vec := #[0.35, -0.15, -0.20, 0.45]
  let v2_cfg_w : Float := 4.50
  let v2_v_picfg := piCfgF v2_v_cond v2_v_uncond v2_cfg_w
  let v2_dot_picfg_vcond := dot v2_v_picfg v2_v_cond
  let v2_norm_sq_vcond := normSq v2_v_cond

  let v2_sp_q : Vec := #[0.75, -0.45, 0.30, 0.90]
  let v2_sp_k : Vec := #[-0.35, 0.80, -0.55, 0.25]
  let v2_qL_i : Vec := #[0.60, 0.80, 0.00, 0.00]
  let v2_qR_i : Vec := #[0.50, -0.50, 0.50, -0.50]
  let v2_qL_j : Vec := #[0.00, 0.60, 0.00, -0.80]
  let v2_qR_j : Vec := #[0.36, 0.48, -0.80, 0.00]
  let v2_q_tilde_i := spin4ActF v2_qL_i v2_qR_i v2_sp_q
  let v2_k_tilde_j := spin4ActF v2_qL_j v2_qR_j v2_sp_k
  let v2_dot_lifted := dot v2_q_tilde_i v2_k_tilde_j
  let v2_rel_L := quatMul4F (quatConj4F v2_qL_i) v2_qL_j
  let v2_rel_R := quatMul4F (quatConj4F v2_qR_i) v2_qR_j
  let v2_dot_rel_hol := dot v2_sp_q (spin4ActF v2_rel_L v2_rel_R v2_sp_k)
  s!"  \"conserver_v2_vectors\": \{
    \"covariant_abstain_logit\": \{
      \"logits\": {jsonVec v2_logits},
      \"p_sink\": {formatFloat17 v2_p_sink},
      \"b_cal\": {formatFloat17 v2_b_cal},
      \"shift_c\": {formatFloat17 v2_shift_c},
      \"idk_logit\": {formatFloat17 v2_idk_logit},
      \"idk_logit_shifted\": {formatFloat17 v2_idk_logit_shifted},
      \"probs_v_plus_1\": {jsonVec v2_probs_vp1}
    },
    \"lifted_measure_sink_sdpa\": \{
      \"dk\": {v2_dk},
      \"Q\": {jsonMat v2_Q},
      \"K\": {jsonMat v2_K},
      \"V\": {jsonMat v2_V},
      \"log_vol\": {jsonVec v2_log_vol},
      \"b_sink\": {formatFloat17 v2_b_sink},
      \"aug_output\": {jsonMat v2_aug_out},
      \"direct_output\": {jsonMat v2_direct_out},
      \"p_sink\": {jsonVec v2_sdpa_psink}
    },
    \"five_depth_charges\": \{
      \"Q_orth\": {jsonMat v2_Q_orth},
      \"J_skew\": {jsonMat v2_J_skew},
      \"A_stiff\": {jsonMat v2_A_stiff4},
      \"h\": {jsonVec v2_h},
      \"p\": {jsonVec v2_p},
      \"h_next\": {jsonVec v2_h_next},
      \"v_flow\": {jsonVec v2_v_flow},
      \"sod_bivector\": {jsonMat v2_sod_bivector},
      \"weyl_virial\": {formatFloat17 v2_weyl_virial},
      \"shadow_hamiltonian\": {formatFloat17 v2_shadow_ham},
      \"so2_helicity\": {formatFloat17 v2_so2_helicity},
      \"autonomous_flow_pairing\": {formatFloat17 v2_auto_pairing}
    },
    \"causal_rg_hourglass\": \{
      \"fine_values\": {jsonMat v2_fine_vals},
      \"fine_log_vol\": {jsonVec v2_fine_lv},
      \"group_size\": {v2_rg_group},
      \"coarse_values\": {jsonMat v2_coarse_vals},
      \"coarse_log_vol\": {jsonVec v2_coarse_lv},
      \"causal_indices\": {jsonIntVec v2_causal_idx},
      \"pullback_values\": {jsonMat v2_pullback_vals}
    },
    \"pi_memory_post_write\": \{
      \"K_hat\": {jsonMat v2_K_hat},
      \"V\": {jsonMat v2_mem_V},
      \"beta\": {jsonVec v2_mem_beta},
      \"fast_weight_out\": {jsonMat v2_mem_post},
      \"pre_readout\": {jsonMat v2_mem_pre},
      \"post_readout\": {jsonMat v2_mem_post},
      \"v_post_write_residual\": {jsonMat v2_mem_post_res},
      \"S_final\": {jsonMat v2_S_final}
    },
    \"schatten32_polar_and_picfg\": \{
      \"X_init\": {jsonMat v2_X_s32},
      \"prescaled_s32\": {jsonMat v2_prescaled_s32},
      \"polar_5step\": {jsonMat v2_polar_5step},
      \"v_cond\": {jsonVec v2_v_cond},
      \"v_uncond\": {jsonVec v2_v_uncond},
      \"cfg_w\": {formatFloat17 v2_cfg_w},
      \"v_picfg\": {jsonVec v2_v_picfg},
      \"dot_picfg_vcond\": {formatFloat17 v2_dot_picfg_vcond},
      \"norm_sq_vcond\": {formatFloat17 v2_norm_sq_vcond}
    },
    \"spin4_holonomy\": \{
      \"q\": {jsonVec v2_sp_q},
      \"k\": {jsonVec v2_sp_k},
      \"qL_i\": {jsonVec v2_qL_i},
      \"qR_i\": {jsonVec v2_qR_i},
      \"qL_j\": {jsonVec v2_qL_j},
      \"qR_j\": {jsonVec v2_qR_j},
      \"q_tilde_i\": {jsonVec v2_q_tilde_i},
      \"k_tilde_j\": {jsonVec v2_k_tilde_j},
      \"dot_lifted\": {formatFloat17 v2_dot_lifted},
      \"dot_relative_holonomy\": {formatFloat17 v2_dot_rel_hol}
    }
  }"

def runExport (outPath : System.FilePath := "test_vectors.json") : IO Unit := do
  let x_vec : Vec := #[0.6, -1.1, 0.35, 1.45]
  let rms_eps : Float := 1.0e-5
  let rms_gamma : Vec := #[1.05, 0.85, 1.2, 0.95]
  let rms_out := rmsNormF rms_eps rms_gamma x_vec
  let epi_s0 : Float := 0.25
  let epi_out := epistemicNormF epi_s0 rms_gamma x_vec

  let W_gate : Mat := #[
    #[ 0.25, -0.40,  0.15,  0.30],
    #[-0.35,  0.20,  0.45, -0.10],
    #[ 0.10,  0.50, -0.25,  0.20],
    #[ 0.40, -0.15, -0.30,  0.35],
    #[-0.20, -0.30,  0.40,  0.25],
    #[ 0.30,  0.10, -0.20, -0.45]
  ]
  let W_up : Mat := #[
    #[ 0.50,  0.10, -0.30,  0.20],
    #[-0.15,  0.45,  0.25, -0.35],
    #[ 0.30, -0.25,  0.40,  0.15],
    #[-0.40,  0.35, -0.10,  0.30],
    #[ 0.20, -0.30,  0.15, -0.25],
    #[ 0.15,  0.25, -0.35,  0.40]
  ]
  let W_down : Mat := #[
    #[ 0.30, -0.20,  0.40,  0.15, -0.25,  0.35],
    #[-0.25,  0.35, -0.15,  0.45,  0.20, -0.30],
    #[ 0.40,  0.15, -0.30, -0.20,  0.35,  0.10],
    #[-0.10, -0.40,  0.25,  0.30, -0.15,  0.45]
  ]
  let swiglu_out := swigluF W_gate W_up W_down x_vec

  let tau_g : Float := 4.0
  let tau_u : Float := 4.0
  let parity_ffn_out := conserverParityFFNF tau_g tau_u W_gate W_up W_down x_vec
  let pi_mu : Float := 0.5
  let pi_tau : Float := 2.0
  let pi_split_out := tangentPiSplitF pi_mu pi_tau x_vec parity_ffn_out

  let c_re : Float := 0.8
  let c_im : Float := -0.6
  let z2_in : Vec := #[0.75, -0.40]
  let complex_band_out := complexBandLinear2x2F c_re c_im z2_in
  let rope_turn_out := binaryTurnRoPE2DF 1024 3 12 z2_in
  let complex_then_rope := binaryTurnRoPE2DF 1024 3 12 complex_band_out
  let rope_then_complex := complexBandLinear2x2F c_re c_im rope_turn_out

  let polar_init : Mat := #[
    #[ 0.72, -0.18],
    #[ 0.24,  0.66]
  ]
  let polar_step1 := dyadicPolarQuinticStepF polar_init
  let polar_step2 := dyadicPolarQuinticStepF polar_step1

  let W_Q : Mat := #[
    #[ 0.40, -0.20,  0.30,  0.10],
    #[-0.15,  0.35, -0.25,  0.45]
  ]
  let W_K : Mat := #[
    #[ 0.30,  0.25, -0.35,  0.20],
    #[-0.25,  0.15,  0.40, -0.30]
  ]
  let W_V : Mat := #[
    #[ 0.50, -0.30,  0.20,  0.35],
    #[-0.20,  0.45,  0.30, -0.15]
  ]
  let W_O : Mat := #[
    #[ 0.35, -0.25],
    #[-0.15,  0.40],
    #[ 0.45,  0.20],
    #[ 0.10, -0.30]
  ]
  let X_seq : Mat := #[
    #[ 0.80, -0.40,  0.25,  0.60],
    #[-0.30,  0.90, -0.50,  0.35],
    #[ 0.45,  0.20,  0.75, -0.55]
  ]
  let attn_weights := attentionWeightsF 2 W_Q W_K X_seq
  let attn_out := attentionHeadF 2 W_Q W_K W_V W_O X_seq

  let adaln_eps : Float := 1.0e-6
  let adaln_alpha : Vec := #[0.25, -0.15, 0.40, 0.30]
  let adaln_gamma : Vec := #[0.10, -0.20, 0.15, 0.05]
  let adaln_beta : Vec := #[0.05, -0.10, 0.08, -0.04]
  let ln_x := layerNormF adaln_eps x_vec
  let mod_x := adaLNZeroModulateF adaln_eps adaln_gamma adaln_beta x_vec
  let adaln_out := adaLNZeroBlockF adaln_eps adaln_alpha adaln_gamma adaln_beta W_gate W_up W_down x_vec
  let adaln_zero_out := adaLNZeroBlockF adaln_eps #[0.0, 0.0, 0.0, 0.0] adaln_gamma adaln_beta W_gate W_up W_down x_vec

  let H : Array Mat := #[
    #[
      #[ 1.00,  0.20, -0.30,  0.50],
      #[-0.60,  0.90,  0.40, -0.20],
      #[ 0.30, -0.70,  0.80,  0.60],
      #[ 0.75,  0.45, -0.65, -0.40],
      #[-0.45, -0.35,  0.25,  1.10]
    ],
    #[
      #[ 1.15,  0.35, -0.15,  0.65],
      #[-0.45,  1.05,  0.55, -0.05],
      #[ 0.45, -0.50,  0.95,  0.70],
      #[ 0.85,  0.55, -0.45, -0.20],
      #[-0.25, -0.20,  0.45,  1.25]
    ],
    #[
      #[ 1.35,  0.45,  0.05,  0.75],
      #[-0.25,  1.15,  0.65,  0.10],
      #[ 0.55, -0.35,  1.05,  0.85],
      #[ 0.95,  0.70, -0.25, -0.05],
      #[-0.10, -0.05,  0.60,  1.35]
    ],
    #[
      #[ 1.50,  0.60,  0.20,  0.90],
      #[-0.10,  1.30,  0.80,  0.25],
      #[ 0.70, -0.15,  1.20,  0.95],
      #[ 1.10,  0.80, -0.10,  0.15],
      #[ 0.05,  0.10,  0.80,  1.50]
    ]
  ]

  let G : Mat := #[
    #[ 1.40,  0.25, -0.15,  0.10],
    #[ 0.25,  1.10,  0.20, -0.05],
    #[-0.15,  0.20,  0.95,  0.15],
    #[ 0.10, -0.05,  0.15,  1.25]
  ]

  let H1 := H.getD 1 #[]
  let mu_l1 := meanVec H1
  let C_l1 := sampleCov H1
  let coding_eps : Float := 0.5
  let d_kl : Vec := #[0.12, 0.15, 0.09]

  let diag_kinetic := computeChordKineticRatio H
  let diag_spherical := computeSphericalSpeed H
  let diag_radial := computeRadialWeightedKinetic H
  let diag_fisher := computeFisherMetricSpeed H G
  let diag_curv := computeCurvatureRatio H
  let diag_comm := computeNormalizedCommutator C_l1 G
  let diag_coding := computeCodingRate coding_eps C_l1
  let diag_mimo := computeMimoCapacity C_l1 G
  let diag_crooks := computeCrooksSpeedDefect d_kl
  let diag_vo := computeVoGramBalanceDefect W_V W_O
  let diag_coherence := computeMeanCoherenceRatio H1
  let diag_kurtosis := computeExcessKurtosis H1

  let Q_conn : Array Mat := #[
    #[
      #[ 0.60, -0.80,  0.00],
      #[ 0.80,  0.60,  0.00],
      #[ 0.00,  0.00,  1.00]
    ],
    #[
      #[ 1.00,  0.00,  0.00],
      #[ 0.00,  0.80, -0.60],
      #[ 0.00,  0.60,  0.80]
    ]
  ]
  let A_pot : Mat := #[
    #[ 0.45,  0.12, -0.08],
    #[ 0.12,  0.35,  0.06],
    #[-0.08,  0.06,  0.50]
  ]
  let lam_curv : Float := 0.70
  let h_cov : Mat := #[
    #[ 0.90, -0.30,  0.40],
    #[ 0.55,  0.25,  0.65],
    #[ 0.15,  0.70,  0.35],
    #[-0.20,  0.95, -0.10]
  ]
  let cov_acc_out := covariantAccF Q_conn h_cov
  let cov_action_out := survivingCompositeActionF Q_conn A_pot lam_curv h_cov
  let cov_el_res_out := covariantCompositeELResidualF Q_conn A_pot lam_curv h_cov

  let A_iso : Mat := matScale 0.40 (matEye 3)
  let R_orth : Mat := #[
    #[ 0.00,  1.00,  0.00],
    #[-0.60,  0.00,  0.80],
    #[ 0.80,  0.00,  0.60]
  ]
  let h_cov_rot : Mat := h_cov.map (matVec R_orth)
  let Q_conn_rot : Array Mat := Q_conn.map (fun Qk => matMul (matMul R_orth Qk) (matTranspose R_orth))
  let cov_action_iso := survivingCompositeActionF Q_conn A_iso lam_curv h_cov
  let cov_action_iso_rot := survivingCompositeActionF Q_conn_rot A_iso lam_curv h_cov_rot

  let A_stiff : Mat := #[
    #[ 0.35,  0.10, -0.05],
    #[ 0.10,  0.50,  0.08],
    #[-0.05,  0.08,  0.25]
  ]
  let sh_h0 : Vec := #[0.80, -0.40, 0.55]
  let sh_h1 : Vec := #[0.65, -0.15, 0.70]
  let sh_h2 : Vec := vecSub (vecSub (vecScale 2.0 sh_h1) sh_h0) (matVec A_stiff sh_h1)
  let sh_h3 : Vec := vecSub (vecSub (vecScale 2.0 sh_h2) sh_h1) (matVec A_stiff sh_h2)
  let sh_traj : Mat := #[sh_h0, sh_h1, sh_h2, sh_h3]
  let sh_energies : Vec := #[
    discreteShadowHamiltonianF A_stiff sh_h0 sh_h1,
    discreteShadowHamiltonianF A_stiff sh_h1 sh_h2,
    discreteShadowHamiltonianF A_stiff sh_h2 sh_h3
  ]
  let sh_el_res : Mat := Array.ofFn (n := 2) fun k =>
    vecAdd ((discreteAccF sh_traj).getD k.val #[]) (matVec A_stiff (sh_traj.getD (k.val + 1) #[]))

  let symp_q1 : Vec := #[ 0.70, -0.25,  0.40]
  let symp_p1 : Vec := #[-0.15,  0.55,  0.20]
  let symp_q2 : Vec := #[-0.30,  0.60, -0.45]
  let symp_p2 : Vec := #[ 0.40, -0.10,  0.35]
  let (symp_q1_next, symp_p1_next) := symplecticEulerStepF A_stiff symp_q1 symp_p1
  let (symp_q2_next, symp_p2_next) := symplecticEulerStepF A_stiff symp_q2 symp_p2
  let omega_before := symplecticOmegaF symp_q1 symp_p1 symp_q2 symp_p2
  let omega_after := symplecticOmegaF symp_q1_next symp_p1_next symp_q2_next symp_p2_next

  let om_sqrt_speed : Vec := #[0.42, 0.38, 0.45, 0.35]
  let om_vort_low : Vec := #[0.25, 1.50, 0.80, 2.20]
  let om_vort_high : Vec := #[0.60, 2.10, 1.40, 3.00]
  let om_s_bar : Float := 0.40
  let om_defect_low := genericOMDefectF om_sqrt_speed om_vort_low om_s_bar
  let om_defect_high := genericOMDefectF om_sqrt_speed om_vort_high om_s_bar

  let gf_u : Vec := #[1.20, 0.75, 1.60, 0.50]
  let gf_v : Vec := #[0.30, 1.20, 0.40, 2.00]
  let gf_s_one : Vec := #[1.00, 1.00, 1.00, 1.00]
  let gf_s_star : Vec := Array.ofFn (n := gf_u.size) fun j =>
    Float.sqrt (vecGet gf_v j.val / vecGet gf_u j.val)
  let gf_norm_unbalanced := swigluFiberNormSqF gf_u gf_v gf_s_one
  let gf_norm_optimal := swigluFiberNormSqF gf_u gf_v gf_s_star
  let gf_two_sum_uv : Float := 2.0 * dot gf_u gf_v

  let json :=
s!"\{
  \"metadata\": \{
    \"package\": \"Conserver\",
    \"version\": \"1.0.0\",
    \"generator\": \"Lean 4 (lake exe export_vectors)\",
    \"significant_digits\": 18
  },
  \"conserver_primitives\": \{
    \"epistemicNorm\": \{
      \"d\": 4,
      \"s0\": {formatFloat17 epi_s0},
      \"gamma\": {jsonVec rms_gamma},
      \"x\": {jsonVec x_vec},
      \"output\": {jsonVec epi_out}
    },
    \"boundedMixedParityFFN\": \{
      \"d\": 4,
      \"m\": 6,
      \"tau_g\": {formatFloat17 tau_g},
      \"tau_u\": {formatFloat17 tau_u},
      \"x\": {jsonVec x_vec},
      \"output\": {jsonVec parity_ffn_out}
    },
    \"tangentPiSplit\": \{
      \"mu\": {formatFloat17 pi_mu},
      \"tau\": {formatFloat17 pi_tau},
      \"h\": {jsonVec x_vec},
      \"u\": {jsonVec parity_ffn_out},
      \"output\": {jsonVec pi_split_out}
    },
    \"complexBandAndBinaryTurnRoPE\": \{
      \"a\": {formatFloat17 c_re},
      \"b\": {formatFloat17 c_im},
      \"t\": 1024,
      \"k\": 3,
      \"w_bits\": 12,
      \"z_in\": {jsonVec z2_in},
      \"complex_out\": {jsonVec complex_band_out},
      \"rope_out\": {jsonVec rope_turn_out},
      \"complex_then_rope\": {jsonVec complex_then_rope},
      \"rope_then_complex\": {jsonVec rope_then_complex}
    },
    \"dyadicPolarQuintic\": \{
      \"X_init\": {jsonMat polar_init},
      \"step1\": {jsonMat polar_step1},
      \"step2\": {jsonMat polar_step2}
    }
  },
  \"blocks\": \{
    \"rmsNorm\": \{
      \"d\": 4,
      \"eps\": {formatFloat17 rms_eps},
      \"gamma\": {jsonVec rms_gamma},
      \"x\": {jsonVec x_vec},
      \"output\": {jsonVec rms_out}
    },
    \"swiglu\": \{
      \"d\": 4,
      \"m\": 6,
      \"W_gate\": {jsonMat W_gate},
      \"W_up\": {jsonMat W_up},
      \"W_down\": {jsonMat W_down},
      \"x\": {jsonVec x_vec},
      \"output\": {jsonVec swiglu_out}
    },
    \"attentionHead\": \{
      \"T\": 3,
      \"d\": 4,
      \"dk\": 2,
      \"dv\": 2,
      \"W_Q\": {jsonMat W_Q},
      \"W_K\": {jsonMat W_K},
      \"W_V\": {jsonMat W_V},
      \"W_O\": {jsonMat W_O},
      \"X\": {jsonMat X_seq},
      \"attention_weights\": {jsonMat attn_weights},
      \"output\": {jsonMat attn_out}
    },
    \"adaLNZeroBlock\": \{
      \"d\": 4,
      \"m\": 6,
      \"eps\": {formatFloat17 adaln_eps},
      \"alpha\": {jsonVec adaln_alpha},
      \"gamma\": {jsonVec adaln_gamma},
      \"beta\": {jsonVec adaln_beta},
      \"W_gate\": {jsonMat W_gate},
      \"W_up\": {jsonMat W_up},
      \"W_down\": {jsonMat W_down},
      \"x\": {jsonVec x_vec},
      \"layerNorm_x\": {jsonVec ln_x},
      \"modulated_x\": {jsonVec mod_x},
      \"output\": {jsonVec adaln_out},
      \"output_zero_alpha\": {jsonVec adaln_zero_out}
    }
  },
  \"diagnostics\": \{
    \"L\": 3,
    \"N\": 5,
    \"d\": 4,
    \"inputs\": \{
      \"H\": {jsonTensor3 H},
      \"G\": {jsonMat G},
      \"coding_rate_eps\": {formatFloat17 coding_eps},
      \"d_kl\": {jsonVec d_kl},
      \"W_V\": {jsonMat W_V},
      \"W_O\": {jsonMat W_O}
    },
    \"intermediates\": \{
      \"mu_l1\": {jsonVec mu_l1},
      \"C_l1\": {jsonMat C_l1}
    },
    \"outputs\": \{
      \"chord_kinetic_ratio\": {jsonVec diag_kinetic},
      \"spherical_speed\": {jsonVec diag_spherical},
      \"radial_weighted_kinetic\": {jsonVec diag_radial},
      \"fisher_metric_speed\": {jsonVec diag_fisher},
      \"curvature_ratio\": {jsonVec diag_curv},
      \"normalized_commutator\": {formatFloat17 diag_comm},
      \"coding_rate\": {formatFloat17 diag_coding},
      \"mimo_capacity\": {formatFloat17 diag_mimo},
      \"crooks_speed_defect\": {formatFloat17 diag_crooks},
      \"vo_gram_balance_defect\": {formatFloat17 diag_vo},
      \"mean_coherence_ratio\": {formatFloat17 diag_coherence},
      \"excess_kurtosis\": {formatFloat17 diag_kurtosis}
    }
  },
  \"variational_and_symplectic\": \{
    \"covariant_composite_action\": \{
      \"M\": 2,
      \"d\": 3,
      \"lam_curv\": {formatFloat17 lam_curv},
      \"Q\": {jsonTensor3 Q_conn},
      \"A\": {jsonMat A_pot},
      \"h\": {jsonMat h_cov},
      \"covariant_acc\": {jsonMat cov_acc_out},
      \"action\": {formatFloat17 cov_action_out},
      \"el_residual\": {jsonMat cov_el_res_out},
      \"R_orth\": {jsonMat R_orth},
      \"A_iso_scale\": {formatFloat17 0.40},
      \"action_iso\": {formatFloat17 cov_action_iso},
      \"action_iso_rotated\": {formatFloat17 cov_action_iso_rot}
    },
    \"shadow_hamiltonian\": \{
      \"M\": 2,
      \"d\": 3,
      \"A\": {jsonMat A_stiff},
      \"h\": {jsonMat sh_traj},
      \"el_residual\": {jsonMat sh_el_res},
      \"energies\": {jsonVec sh_energies},
      \"symplectic_step\": \{
        \"q1\": {jsonVec symp_q1},
        \"p1\": {jsonVec symp_p1},
        \"q2\": {jsonVec symp_q2},
        \"p2\": {jsonVec symp_p2},
        \"q1_next\": {jsonVec symp_q1_next},
        \"p1_next\": {jsonVec symp_p1_next},
        \"q2_next\": {jsonVec symp_q2_next},
        \"p2_next\": {jsonVec symp_p2_next},
        \"omega_before\": {formatFloat17 omega_before},
        \"omega_after\": {formatFloat17 omega_after}
      }
    },
    \"vorticity_screened_defect\": \{
      \"L\": 4,
      \"sqrt_speed\": {jsonVec om_sqrt_speed},
      \"vort\": {jsonVec om_vort_low},
      \"vort_high\": {jsonVec om_vort_high},
      \"s_bar\": {formatFloat17 om_s_bar},
      \"defect\": {formatFloat17 om_defect_low},
      \"defect_high_vort\": {formatFloat17 om_defect_high}
    },
    \"gauge_fiber_projection\": \{
      \"m\": 4,
      \"u\": {jsonVec gf_u},
      \"v\": {jsonVec gf_v},
      \"s_unbalanced\": {jsonVec gf_s_one},
      \"s_star\": {jsonVec gf_s_star},
      \"norm_sq_unbalanced\": {formatFloat17 gf_norm_unbalanced},
      \"norm_sq_optimal\": {formatFloat17 gf_norm_optimal},
      \"two_sum_uv\": {formatFloat17 gf_two_sum_uv}
    }
  },
{buildV2VectorsJson}
}\n"

  IO.FS.writeFile outPath json
  IO.print json

end Conserver.ExportVectors

def main : IO Unit := Conserver.ExportVectors.runExport
