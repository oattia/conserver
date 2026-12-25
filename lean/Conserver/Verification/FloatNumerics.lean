/-!
# Computable IEEE-754 `Float` Primitives & Reference Neural / Variational Evaluators

**Monograph Alignment**: Appendix A (*Guide to the Companion Lean 4 Formalization*, `appA_lean_guide.tex`)
**Python Counterpart**: `mini_conserver/mini_conserver.py`, `conserver/linear_and_gates.py`,
`conserver/ffn_moe_and_block.py`, `conserver/orthogonal_retraction.py`,
`conserver/geometric_positions.py`, & `conserver/conservation_diagnostics.py`

Pure Lean 4 (`0` Mathlib runtime dependency) IEEE-754 Binary64 linear algebra, `Conserver`
primitives (`epistemicNormF`, `boundedMixedParityGLUF`, `tangentPiSplitF`, `complexBandLinear2x2F`,
`dyadicPolarQuinticStepF`, `binaryTurnRoPE2DF`), baseline neural blocks (`rmsNormF`, `swigluF`,
`attentionHeadF`, `layerNormF`, `adaLNZeroBlockF`), empirical moments, and discrete variational /
symplectic evaluators used by `lake exe export_vectors` to generate `test_vectors.json` (18-digit
IEEE-754 Binary64 reference parity; `~1e-7` tolerance against `FP32` PyTorch modules).
-/

namespace Conserver.ExportVectors

/-! ## 1. Exact IEEE-754 Binary64 -> 18-Significant-Digit JSON Number Formatter -/

private def scaleDown : Nat → Nat → Nat → Int → Nat × Nat × Int
  | 0, n, d, e10 => (n, d, e10)
  | fuel + 1, n, d, e10 =>
      if n ≥ 10 * d then scaleDown fuel n (d * 10) (e10 + 1)
      else (n, d, e10)

private def scaleUp : Nat → Nat → Nat → Int → Nat × Nat × Int
  | 0, n, d, e10 => (n, d, e10)
  | fuel + 1, n, d, e10 =>
      if n < d then scaleUp fuel (n * 10) d (e10 - 1)
      else (n, d, e10)

/-- Formats a finite IEEE-754 `Float` with 18 significant decimal digits (1 integer digit + 17
fractional digits in normalized scientific notation, omitting `e0` when exponent is `0`). -/
def formatFloat17 (x : Float) : String :=
  if x.isNaN || x.isInf then "null"
  else
    let bits : UInt64 := x.toBits
    let sign : Bool := (bits >>> 63) != 0
    let biasedExp : Nat := ((bits >>> 52) &&& 0x7FF).toNat
    let frac : Nat := (bits &&& 0xFFFFFFFFFFFFF).toNat
    if biasedExp == 0 && frac == 0 then
      "0.00000000000000000"
    else
      let (mant, exp2) : Nat × Int :=
        if biasedExp == 0 then
          (frac, -1074)
        else
          ((1 <<< 52) + frac, (biasedExp : Int) - 1075)
      let (num, den) : Nat × Nat :=
        if exp2 ≥ 0 then
          (mant * (2 ^ exp2.toNat), 1)
        else
          (mant, 2 ^ ((-exp2).toNat))
      let (n1, d1, e1) := scaleDown 400 num den 0
      let (n2, d2, e2) := scaleUp 400 n1 d1 e1
      let scale17 : Nat := 10 ^ 17
      let scale18 : Nat := 10 ^ 18
      let qRaw : Nat := (2 * n2 * scale17 + d2) / (2 * d2)
      let (q, eFinal) : Nat × Int :=
        if qRaw ≥ scale18 then (scale17, e2 + 1) else (qRaw, e2)
      let digits : String := toString q
      let head : String := (digits.take 1).toString
      let tail : String := (digits.drop 1).toString
      let prefixSign : String := if sign then "-" else ""
      let expSuffix : String :=
        if eFinal == 0 then ""
        else if eFinal > 0 then s!"e+{eFinal}"
        else s!"e{eFinal}"
      s!"{prefixSign}{head}.{tail}{expSuffix}"

def jsonVec (v : Array Float) : String :=
  "[" ++ String.intercalate ", " (v.toList.map formatFloat17) ++ "]"

def jsonMat (m : Array (Array Float)) : String :=
  "[" ++ String.intercalate ", " (m.toList.map jsonVec) ++ "]"

def jsonTensor3 (t : Array (Array (Array Float))) : String :=
  "[" ++ String.intercalate ",\n        " (t.toList.map jsonMat) ++ "]"

def jsonIntVec (v : Array Int) : String :=
  "[" ++ String.intercalate ", " (v.toList.map toString) ++ "]"

/-! ## 2. Basic Vector and Matrix Operations over `Float` -/

abbrev Vec := Array Float
abbrev Mat := Array (Array Float)

def vecGet (v : Vec) (i : Nat) : Float := v.getD i 0.0
def matGet (m : Mat) (i j : Nat) : Float := (m.getD i #[]).getD j 0.0

def dot (u v : Vec) : Float :=
  Id.run do
    let mut acc := 0.0
    for i in [0 : u.size] do
      acc := acc + vecGet u i * vecGet v i
    return acc

def normSq (u : Vec) : Float := dot u u

def norm2 (u : Vec) : Float := Float.sqrt (normSq u)

def vecAdd (u v : Vec) : Vec :=
  Array.ofFn (n := u.size) fun i => vecGet u i.val + vecGet v i.val

def vecSub (u v : Vec) : Vec :=
  Array.ofFn (n := u.size) fun i => vecGet u i.val - vecGet v i.val

def vecMul (u v : Vec) : Vec :=
  Array.ofFn (n := u.size) fun i => vecGet u i.val * vecGet v i.val

def vecScale (c : Float) (u : Vec) : Vec :=
  u.map (fun x => c * x)

def normalize (u : Vec) : Vec :=
  let r := norm2 u
  u.map (fun x => x / r)

def clamp (lo hi x : Float) : Float :=
  if x < lo then lo else if x > hi then hi else x

private def floatToFixed128 (x : Float) : Int :=
  let bits : UInt64 := x.toBits
  let sign : Bool := (bits >>> 63) != 0
  let biasedExp : Nat := ((bits >>> 52) &&& 0x7FF).toNat
  let frac : Nat := (bits &&& 0xFFFFFFFFFFFFF).toNat
  if biasedExp == 0 && frac == 0 then 0
  else
    let (mant, exp2) : Nat × Int :=
      if biasedExp == 0 then (frac, -1074)
      else ((1 <<< 52) + frac, (biasedExp : Int) - 1075)
    let shift : Int := exp2 + 128
    let mag : Int :=
      if shift ≥ 0 then (mant : Int) * ((2 : Int) ^ shift.toNat)
      else (mant : Int) / ((2 : Int) ^ ((-shift).toNat))
    if sign then -mag else mag

private def findTopBitAux : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n =>
      if n ≤ 1 then 0
      else 1 + findTopBitAux fuel (n / 2)

/-- Platform-independent IEEE-754 Binary64 correctly-rounded (`≤ 0.5 ULP`, round-to-nearest-even)
`arccos(x)` via `2^128` fixed-point Taylor–Newton refinement, eliminating OS `libm` (`glibc` vs
Apple `libsystem_m`) `1-ULP` rounding drift. -/
def acosCR (x : Float) : Float :=
  if x.isNaN then x
  else if x ≥ 1.0 then 0.0
  else if x ≤ -1.0 then Float.acos (-1.0)
  else
    let sBits : Nat := 128
    let scale : Int := (2 : Int) ^ sBits
    let xFix : Int := floatToFixed128 x
    let y0 : Float := Float.acos x
    let yFix : Int := floatToFixed128 y0
    let (cosY, sinY) : Int × Int := Id.run do
      let mut cy : Int := scale
      let mut sy : Int := yFix
      let mut tc : Int := scale
      let mut ts : Int := yFix
      for kIdx in [0 : 25] do
        let k : Int := (kIdx + 1 : Nat)
        tc := -((tc * yFix) / scale * yFix) / (scale * (2 * k - 1) * (2 * k))
        ts := -((ts * yFix) / scale * yFix) / (scale * (2 * k) * (2 * k + 1))
        cy := cy + tc
        sy := sy + ts
      return (cy, sy)
    let yRef : Int := yFix + ((cosY - xFix) * scale) / sinY
    let yNat : Nat := yRef.toNat
    if yNat == 0 then 0.0
    else
      let topBit : Nat := findTopBitAux 200 yNat
      let (mant53, exp2) : Nat × Int :=
        if topBit > 52 then
          let sh := topBit - 52
          let half : Nat := 2 ^ (sh - 1)
          let q := yNat / (2 ^ sh)
          let r := yNat % (2 ^ sh)
          let qRound :=
            if r > half || (r == half && q % 2 == 1) then q + 1 else q
          if qRound ≥ 2 ^ 53 then (qRound / 2, (sh : Int) + 1 - (sBits : Int))
          else (qRound, (sh : Int) - (sBits : Int))
        else
          let sh := 52 - topBit
          (yNat * (2 ^ sh), -((sh : Int) + (sBits : Int)))
      let biased : UInt64 := ((exp2 + 1075).toNat).toUInt64
      let frac : UInt64 := (mant53 - (1 <<< 52)).toUInt64
      Float.ofBits ((biased <<< 52) ||| frac)

def matVec (W : Mat) (x : Vec) : Vec :=
  W.map (fun row => dot row x)

def matTranspose (A : Mat) : Mat :=
  let rows := A.size
  let cols := (A.getD 0 #[]).size
  Array.ofFn (n := cols) fun j =>
    Array.ofFn (n := rows) fun i => matGet A i.val j.val

def matMul (A B : Mat) : Mat :=
  let BT := matTranspose B
  A.map (fun row => BT.map (fun col => dot row col))

def matAdd (A B : Mat) : Mat :=
  Array.ofFn (n := A.size) fun i =>
    vecAdd (A.getD i.val #[]) (B.getD i.val #[])

def matSub (A B : Mat) : Mat :=
  Array.ofFn (n := A.size) fun i =>
    vecSub (A.getD i.val #[]) (B.getD i.val #[])

def matScale (c : Float) (A : Mat) : Mat :=
  A.map (fun row => vecScale c row)

def matEye (d : Nat) : Mat :=
  Array.ofFn (n := d) fun i =>
    Array.ofFn (n := d) fun j => if i.val == j.val then 1.0 else 0.0

def matTrace (A : Mat) : Float :=
  Id.run do
    let mut s := 0.0
    for i in [0 : A.size] do
      s := s + matGet A i i
    return s

def frobSq (A : Mat) : Float :=
  Id.run do
    let mut s := 0.0
    for row in A do
      for x in row do
        s := s + x * x
    return s

def outerProd (u v : Vec) : Mat :=
  u.map (fun ui => v.map (fun vj => ui * vj))

/-- Exact `3x3` determinant. -/
def det3 (M : Mat) : Float :=
  let a00 := matGet M 0 0; let a01 := matGet M 0 1; let a02 := matGet M 0 2
  let a10 := matGet M 1 0; let a11 := matGet M 1 1; let a12 := matGet M 1 2
  let a20 := matGet M 2 0; let a21 := matGet M 2 1; let a22 := matGet M 2 2
  a00 * (a11 * a22 - a12 * a21) -
  a01 * (a10 * a22 - a12 * a20) +
  a02 * (a10 * a21 - a11 * a20)

/-- Submatrix removing row `0` and column `col` from an `n × n` matrix. -/
def minorRow0 (M : Mat) (col : Nat) : Mat :=
  let n := M.size
  Array.ofFn (n := n - 1) fun r =>
    let rowIdx := r.val + 1
    Id.run do
      let mut out : Vec := #[]
      for c in [0 : n] do
        if c != col then
          out := out.push (matGet M rowIdx c)
      return out

/-- Auxiliary fuel-bounded recursive Laplace cofactor determinant for square `d × d` matrices. -/
private def detMatAux : Nat → Mat → Float
  | 0, _ => 1.0
  | fuel + 1, M =>
      let n := M.size
      if n == 0 then 1.0
      else if n == 1 then matGet M 0 0
      else if n == 2 then
        matGet M 0 0 * matGet M 1 1 - matGet M 0 1 * matGet M 1 0
      else if n == 3 then
        det3 M
      else
        Id.run do
          let mut acc := 0.0
          for col in [0 : n] do
            let sign := if col % 2 == 0 then 1.0 else -1.0
            acc := acc + sign * matGet M 0 col * detMatAux fuel (minorRow0 M col)
          return acc

/-- General recursive Laplace cofactor determinant for square `d × d` matrices (`d ≥ 0`). -/
def detMat (M : Mat) : Float :=
  detMatAux M.size M

/-! ## 3. Computable Baseline & `Conserver` Neural Primitives (`Float`) -/

def rmsNormF (eps : Float) (gamma x : Vec) : Vec :=
  let d := x.size.toFloat
  let denom := Float.sqrt (normSq x / d + eps)
  Array.ofFn (n := x.size) fun i =>
    vecGet gamma i.val * (vecGet x i.val / denom)

/-- Epistemic Output Normalization (`EpistemicNorm` in `conserver/linear_and_gates.py`). -/
def epistemicNormF (s0 : Float) (gamma x : Vec) : Vec :=
  rmsNormF (s0 * s0) gamma x

/-- Overflow-safe Kahan max-scaled odd algebraic gate `τ u / √(τ² + u²)`
(`algebraic_spherical_gate` in `conserver/linear_and_gates.py`). -/
def algebraicSphericalGateF (tau u : Float) : Float :=
  let au := Float.abs u
  let m := if au > tau then au else tau
  if m == 0.0 then 0.0
  else
    let us := u / m
    let ts := tau / m
    (tau * us) / Float.sqrt (ts * ts + us * us)

/-- Overflow-safe Kahan max-scaled nonnegative rational even gate `τ g² / (τ² + g²)`. -/
def algebraicEvenGateF (tau g : Float) : Float :=
  let ag := Float.abs g
  let m := if ag > tau then ag else tau
  if m == 0.0 then 0.0
  else
    let gs := g / m
    let ts := tau / m
    (tau * gs * gs) / (ts * ts + gs * gs)

/-- Default `Conserver` mixed-parity rational gated unit
(`bounded_mixed_parity_glu` in `mini_conserver.py`). -/
def boundedMixedParityGLUF (tauG tauU g u : Float) : Float :=
  0.5 * (algebraicSphericalGateF tauG g + algebraicEvenGateF tauG g) *
    algebraicSphericalGateF tauU u

/-- Vectorized `Conserver` mixed-parity gated FFN (`W_down (F(W_gate x, W_up x))`). -/
def conserverParityFFNF (tauG tauU : Float) (W_gate W_up W_down : Mat) (x : Vec) : Vec :=
  let gVec := matVec W_gate x
  let uVec := matVec W_up x
  let hidden := Array.ofFn (n := gVec.size) fun j =>
    boundedMixedParityGLUF tauG tauU (vecGet gVec j.val) (vecGet uVec j.val)
  matVec W_down hidden

/-- Stateless 2-pass Kahan–Parlett Cauchy-braked orthogonal tangent residual split
(`apply_tangent_pisplit` in `mini_conserver.py` and `conserver/ffn_moe_and_block.py`). -/
def tangentPiSplitF (mu tau : Float) (h u : Vec) : Vec :=
  let hSq := normSq h
  if mu <= 0.0 || hSq == 0.0 then vecAdd h u
  else
    let c1 := dot h u / hSq
    let uPerp1 := vecSub u (vecScale c1 h)
    let c2 := dot h uPerp1 / hSq
    let uPerp := vecSub uPerp1 (vecScale c2 h)
    let uPar := vecScale (c1 + c2) h
    let muEff := mu / (1.0 + (normSq u / hSq) / (tau * tau))
    vecAdd (vecAdd h (vecScale (1.0 - muEff) uPar)) uPerp

/-- `SO(2)`-equivariant `2×2` complex linear block `[[a, -b], [b, a]] x`
(`ComplexBandLinear` in `mini_conserver.py`). -/
def complexBandLinear2x2F (a b : Float) (x : Vec) : Vec :=
  #[a * vecGet x 0 - b * vecGet x 1, b * vecGet x 0 + a * vecGet x 1]

/-- One step of the exact IEEE-754 Dyadic Padé–Halley polar quintic `(15/8, -10/8, 3/8)`
in left-Gram form `1.875 X + (-1.25 (X Xᵀ) + 0.375 (X Xᵀ)²) X`
(`_polar_retract` in `mini_conserver.py` and `dyadic_polar_retract_2d` in `conserver/orthogonal_retraction.py`). -/
def dyadicPolarQuinticStepF (X : Mat) : Mat :=
  let G := matMul X (matTranspose X)
  let G2 := matMul G G
  let comb := matAdd (matScale (-10.0 / 8.0) G) (matScale (3.0 / 8.0) G2)
  matAdd (matScale (15.0 / 8.0) X) (matMul comb X)

/-- `W`-bit binary-turn modular `RoPE` planar rotation (`BandedRotaryEmbedding` in
`conserver/geometric_positions.py`). -/
def binaryTurnRoPE2DF (t k wBits : Nat) (x : Vec) : Vec :=
  let mMod := 2 ^ wBits
  let tauHw := ((t * k) % mMod).toFloat / mMod.toFloat
  let twoPi : Float := 6.28318530717958647692
  let theta := twoPi * tauHw
  let c := Float.cos theta
  let s := Float.sin theta
  #[c * vecGet x 0 - s * vecGet x 1, s * vecGet x 0 + c * vecGet x 1]

def siluF (z : Float) : Float :=
  z / (1.0 + Float.exp (-z))

def swigluF (W_gate W_up W_down : Mat) (x : Vec) : Vec :=
  let gate := (matVec W_gate x).map siluF
  let up := matVec W_up x
  matVec W_down (vecMul gate up)

def attentionWeightsF (dk : Nat) (W_Q W_K : Mat) (X : Mat) : Mat :=
  let scale := Float.sqrt dk.toFloat
  let Q := X.map (matVec W_Q)
  let K := X.map (matVec W_K)
  Q.map fun qt =>
    let exps := K.map fun ks => Float.exp (dot qt ks / scale)
    let denom := exps.foldl (· + ·) 0.0
    exps.map (fun e => e / denom)

def attentionHeadF (dk : Nat) (W_Q W_K W_V W_O : Mat) (X : Mat) : Mat :=
  let A := attentionWeightsF dk W_Q W_K X
  let V := X.map (matVec W_V)
  let dv := (V.getD 0 #[]).size
  A.map fun rowA =>
    let agg : Vec := Array.ofFn (n := dv) fun j =>
      Id.run do
        let mut s := 0.0
        for sIdx in [0 : X.size] do
          s := s + vecGet rowA sIdx * matGet V sIdx j.val
        return s
    matVec W_O agg

def layerNormF (eps : Float) (x : Vec) : Vec :=
  let d := x.size.toFloat
  let mu := (x.foldl (· + ·) 0.0) / d
  let centered := x.map (fun xi => xi - mu)
  let denom := Float.sqrt (normSq centered / d + eps)
  centered.map (fun ci => ci / denom)

def adaLNZeroModulateF (eps : Float) (gamma beta x : Vec) : Vec :=
  let ln := layerNormF eps x
  Array.ofFn (n := x.size) fun i =>
    (1.0 + vecGet gamma i.val) * vecGet ln i.val + vecGet beta i.val

def adaLNZeroBlockF (eps : Float) (alpha gamma beta : Vec)
    (W_gate W_up W_down : Mat) (x : Vec) : Vec :=
  let modX := adaLNZeroModulateF eps gamma beta x
  let sub := swigluF W_gate W_up W_down modX
  vecAdd x (vecMul alpha sub)

/-! ## 4. Empirical Moments & Variational / Symplectic Evaluators (`Float`) -/

def meanFloat (xs : Array Float) : Float :=
  (xs.foldl (· + ·) 0.0) / xs.size.toFloat

def meanVec (rows : Mat) : Vec :=
  let d := (rows.getD 0 #[]).size
  let n := rows.size.toFloat
  Array.ofFn (n := d) fun j =>
    (rows.foldl (fun acc r => acc + vecGet r j.val) 0.0) / n

def sampleCov (rows : Mat) : Mat :=
  let mu := meanVec rows
  let d := mu.size
  let denom := (rows.size - 1).toFloat
  Id.run do
    let mut C : Mat := Array.replicate d (Array.replicate d 0.0)
    for r in rows do
      let diff := vecSub r mu
      C := matAdd C (outerProd diff diff)
    return matScale (1.0 / denom) C

def discreteVelF (h : Mat) : Mat :=
  Array.ofFn (n := h.size - 1) fun l =>
    vecSub (h.getD (l.val + 1) #[]) (h.getD l.val #[])

def discreteAccF (h : Mat) : Mat :=
  Array.ofFn (n := h.size - 2) fun k =>
    let prev := h.getD k.val #[]
    let curr := h.getD (k.val + 1) #[]
    let next := h.getD (k.val + 2) #[]
    vecAdd (vecSub next (vecScale 2.0 curr)) prev

def covariantAccF (Q : Array Mat) (h : Mat) : Mat :=
  let vel := discreteVelF h
  Array.ofFn (n := Q.size) fun k =>
    vecSub (vel.getD (k.val + 1) #[]) (matVec (Q.getD k.val #[]) (vel.getD k.val #[]))

def quadConcavePotF (A : Mat) (x : Vec) : Float :=
  -0.5 * dot x (matVec A x)

def survivingCompositeActionF (Q : Array Mat) (A : Mat) (lamCurv : Float) (h : Mat) : Float :=
  let vel := discreteVelF h
  let covAcc := covariantAccF Q h
  let kinPot := Id.run do
    let mut s := 0.0
    for l in [0 : vel.size] do
      let hl := h.getD l #[]
      s := s + (0.5 * normSq (vel.getD l #[]) - quadConcavePotF A hl)
    return s
  let curv := covAcc.foldl (fun acc v => acc + normSq v) 0.0
  kinPot + (lamCurv / 2.0) * curv

def covariantAccAdjointF (Q : Array Mat) (c : Mat) : Mat :=
  let M := c.size
  let d := (c.getD 0 #[]).size
  let zeroVec : Vec := Array.replicate d 0.0
  let w : Mat := Array.ofFn (n := M + 1) fun l =>
    let leftTerm := if l.val == 0 then zeroVec else c.getD (l.val - 1) zeroVec
    let rightTerm :=
      if l.val == M then zeroVec
      else matVec (matTranspose (Q.getD l.val #[])) (c.getD l.val zeroVec)
    vecSub leftTerm rightTerm
  Array.ofFn (n := M) fun k =>
    vecSub (w.getD k.val zeroVec) (w.getD (k.val + 1) zeroVec)

def covariantCompositeELResidualF (Q : Array Mat) (A : Mat) (lamCurv : Float) (h : Mat) : Mat :=
  let acc := discreteAccF h
  let covAcc := covariantAccF Q h
  let adj := covariantAccAdjointF Q covAcc
  Array.ofFn (n := Q.size) fun k =>
    let hk1 := h.getD (k.val + 1) #[]
    vecAdd (vecSub (matVec A hk1) (acc.getD k.val #[])) (vecScale lamCurv (adj.getD k.val #[]))

def discreteShadowHamiltonianF (A : Mat) (u v : Vec) : Float :=
  0.5 * normSq (vecSub v u) + 0.5 * dot u (matVec A v)

def symplecticOmegaF (dq1 dp1 dq2 dp2 : Vec) : Float :=
  dot dq1 dp2 - dot dp1 dq2

def symplecticEulerStepF (A : Mat) (q p : Vec) : Vec × Vec :=
  let pNext := vecSub p (matVec A q)
  let qNext := vecAdd q pNext
  (qNext, pNext)

def genericOMDefectF (sqrtSpeed vort : Vec) (sBar : Float) : Float :=
  Id.run do
    let mut s := 0.0
    for l in [0 : sqrtSpeed.size] do
      let diff := vecGet sqrtSpeed l - sBar
      s := s + (diff * diff) / (1.0 + vecGet vort l)
    return s

def swigluFiberNormSqF (u v s : Vec) : Float :=
  Id.run do
    let mut tot := 0.0
    for j in [0 : u.size] do
      let a := vecGet s j * vecGet u j
      let b := vecGet v j / vecGet s j
      tot := tot + (a * a + b * b)
    return tot

/-! ## 5. Extended v2 Differential Vector Evaluators (`conserver_v2_vectors`) -/

/-- Numerically stable `log(∑_i exp(x_i))` via max-logit shift. -/
def logSumExpF (xs : Vec) : Float :=
  if xs.size == 0 then -1.0e300
  else
    let m := xs.foldl (fun a b => if b > a then b else a) (vecGet xs 0)
    let sumExp := xs.foldl (fun acc z => acc + Float.exp (z - m)) 0.0
    m + Float.log sumExp

/-- Numerically stable 1D `softmax(xs)`. -/
def softmaxVecF (xs : Vec) : Vec :=
  if xs.size == 0 then #[]
  else
    let m := xs.foldl (fun a b => if b > a then b else a) (vecGet xs 0)
    let exps := xs.map (fun z => Float.exp (z - m))
    let denom := exps.foldl (· + ·) 0.0
    exps.map (fun e => e / denom)

/-- `ℝ_{log Z}`-covariant `<IDK>` abstention logit
`logsumexp(logits) + log(p_sink / (1 - p_sink)) + b_cal`. -/
def covariantAbstainLogitF (logits : Vec) (pSink bCal : Float) : Float :=
  logSumExpF logits + Float.log (pSink / (1.0 - pSink)) + bCal

/-- Direct grand-canonical `SDPA` with additive `log_vol` key weights and zero-value sink `b_sink`. -/
def directMeasureSinkSDPAF (dk : Nat) (Q K V : Mat) (logVol : Vec) (bSink : Float) : Mat × Vec :=
  let scale := 1.0 / Float.sqrt dk.toFloat
  let dv := (V.getD 0 #[]).size
  Id.run do
    let mut outs : Mat := #[]
    let mut pSinks : Vec := #[]
    for i in [0 : Q.size] do
      let qi := Q.getD i #[]
      let scoresCtx : Vec := Array.ofFn (n := K.size) fun j =>
        dot qi (K.getD j.val #[]) * scale + vecGet logVol j.val
      let probsAug := softmaxVecF (scoresCtx.push bSink)
      let pSink := vecGet probsAug K.size
      let outRow : Vec := Array.ofFn (n := dv) fun c =>
        Id.run do
          let mut acc := 0.0
          for j in [0 : K.size] do
            acc := acc + vecGet probsAug j * matGet V j c.val
          return acc
      outs := outs.push outRow
      pSinks := pSinks.push pSink
    return (outs, pSinks)

/-- Augmented `Fin dk ⊕ Fin 2` query/key + `1` sink row embedding (`Ch11A` `augQuery` / `augKey`). -/
def augmentedMeasureSinkSDPAF (dk : Nat) (Q K V : Mat) (logVol : Vec) (bSink : Float) : Mat :=
  let s := 1.0 / Float.sqrt dk.toFloat
  let dv := (V.getD 0 #[]).size
  let qAug : Mat := Q.map (fun qi => (qi.push (1.0 / s)).push (bSink / s))
  let kCtxAug : Mat := Array.ofFn (n := K.size) fun j =>
    ((K.getD j.val #[]).push (vecGet logVol j.val)).push 0.0
  let kSink : Vec := ((Array.replicate dk 0.0).push 0.0).push 1.0
  let kAug : Mat := kCtxAug.push kSink
  let vCtxAug : Mat := V.map (fun vj => vj.push 0.0)
  let vSink : Vec := (Array.replicate dv 0.0).push 1.0
  let vAug : Mat := vCtxAug.push vSink
  qAug.map fun qiAug =>
    let logits := kAug.map (fun kjAug => s * dot qiAug kjAug)
    let probs := softmaxVecF logits
    Array.ofFn (n := dv) fun c =>
      Id.run do
        let mut acc := 0.0
        for j in [0 : vAug.size] do
          acc := acc + vecGet probs j * matGet vAug j c.val
        return acc

/-- Prefix-causal RG pushforward (`preserve_fluctuations = false`) and completed-chunk residual
pullback (`c_causal(t) = floor((t + 1) / b) - 1`). -/
def causalRgHourglassF (fineVals : Mat) (fineLogVol : Vec) (groupSize : Nat) :
    Mat × Vec × Array Int × Mat :=
  let nCoarse := fineVals.size / groupSize
  let d := (fineVals.getD 0 #[]).size
  let coarsePairs : Array (Vec × Float) := Array.ofFn (n := nCoarse) fun c =>
    let base := c.val * groupSize
    let chunkLv : Vec := Array.ofFn (n := groupSize) fun k => vecGet fineLogVol (base + k.val)
    let m := chunkLv.foldl (fun a b => if b > a then b else a) (vecGet chunkLv 0)
    let u : Vec := chunkLv.map (fun lv => Float.exp (lv - m))
    let uSum := u.foldl (· + ·) 0.0
    let cLv := m + Float.log uSum
    let cVal : Vec := Array.ofFn (n := d) fun j =>
      Id.run do
        let mut acc := 0.0
        for k in [0 : groupSize] do
          let wk := (vecGet u k) / uSum
          acc := acc + wk * matGet fineVals (base + k) j.val
        return acc
    (cVal, cLv)
  let coarseVals : Mat := coarsePairs.map Prod.fst
  let coarseLogVol : Vec := coarsePairs.map Prod.snd
  let causalIdx : Array Int := Array.ofFn (n := fineVals.size) fun t =>
    (((t.val + 1) / groupSize : Nat) : Int) - 1
  let pullbackVals : Mat := Array.ofFn (n := fineVals.size) fun t =>
    let cIdx := causalIdx.getD t.val (-1)
    let fv := fineVals.getD t.val #[]
    if cIdx < 0 then fv
    else vecAdd fv (coarseVals.getD cIdx.toNat #[])
  (coarseVals, coarseLogVol, causalIdx, pullbackVals)

/-- Sequential `PI-Memory` Delta recurrence returning `(pre_readout, post_readout, v_post_res, S_final)`. -/
def piMemoryPostWriteF (kHat V : Mat) (beta : Vec) : Mat × Mat × Mat × Mat :=
  let dk := (kHat.getD 0 #[]).size
  let dv := (V.getD 0 #[]).size
  Id.run do
    let mut S : Mat := Array.replicate dv (Array.replicate dk 0.0)
    let mut preReads : Mat := #[]
    let mut postReads : Mat := #[]
    let mut postRes : Mat := #[]
    for t in [0 : kHat.size] do
      let kt := kHat.getD t #[]
      let vt := V.getD t #[]
      let bt := vecGet beta t
      let pred := matVec S kt
      let vRes := vecSub vt pred
      S := matAdd S (matScale bt (outerProd vRes kt))
      let post := matVec S kt
      let vPostRes := vecSub vt post
      preReads := preReads.push pred
      postReads := postReads.push post
      postRes := postRes.push vPostRes
    return (preReads, postReads, postRes, S)

/-- 4-factor dyadic Schatten-32 (`s1 * s2 * s4 * s8`) pre-scaling matching
`_schatten_dyadic_prescale(..., telescope_factors=4)` (`conserver/orthogonal_retraction.py`). -/
def schatten32PrescaleF (X : Mat) : Mat :=
  let maxAbs := X.foldl (fun acc row =>
    row.foldl (fun m z => let az := Float.abs z; if az > m then az else m) acc) 0.0
  if maxAbs == 0.0 then X
  else
    let xn := matScale (1.0 / maxAbs) X
    let gram1 := matMul xn (matTranspose xn)
    let n1 := Float.sqrt (frobSq gram1)
    let s1 := Float.sqrt n1
    let g1 := matScale (1.0 / (s1 * s1)) gram1
    let g2 := matMul g1 g1
    let n2 := Float.sqrt (frobSq g2)
    let s2 := Float.pow n2 0.25
    let g2n := matScale (1.0 / n2) g2
    let g4 := matMul g2n g2n
    let n4 := Float.sqrt (frobSq g4)
    let s4 := Float.pow n4 0.125
    let g4n := matScale (1.0 / n4) g4
    let g8 := matMul g4n g4n
    let n8 := Float.sqrt (frobSq g8)
    let s8 := Float.pow n8 0.0625
    let scale := s1 * s2 * s4 * s8
    matScale (1.0 / scale) xn

/-- Iterates `dyadicPolarQuinticStepF` for `steps` iterations. -/
def iteratePolarQuinticF : Nat → Mat → Mat
  | 0, X => X
  | k + 1, X => iteratePolarQuinticF k (dyadicPolarQuinticStepF X)

/-- Orthogonal `PI-CFG` guidance decomposing `delta = v_cond - v_uncond` orthogonal to `v_cond`
via 2-pass Kahan–Parlett (`v_picfg = v_cond + (cfg_w - 1) * delta_perp_wrt_vcond`). -/
def piCfgF (vCond vUncond : Vec) (cfgW : Float) : Vec :=
  let delta := vecSub vCond vUncond
  let hSq := normSq vCond
  if hSq == 0.0 then vecAdd vCond (vecScale (cfgW - 1.0) delta)
  else
    let c1 := dot vCond delta / hSq
    let v1 := vecSub delta (vecScale c1 vCond)
    let c2 := dot vCond v1 / hSq
    let deltaPerp := vecSub v1 (vecScale c2 vCond)
    vecAdd vCond (vecScale (cfgW - 1.0) deltaPerp)

/-- Hamilton quaternion product `(w, x, y, z)` over `Float` matching `quatMul4` (`LinearAlgebra.lean`). -/
def quatMul4F (a b : Vec) : Vec :=
  let a0 := vecGet a 0; let a1 := vecGet a 1; let a2 := vecGet a 2; let a3 := vecGet a 3
  let b0 := vecGet b 0; let b1 := vecGet b 1; let b2 := vecGet b 2; let b3 := vecGet b 3
  #[a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
    a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
    a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
    a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0]

/-- Quaternion conjugate `(w, -x, -y, -z)` over `Float`. -/
def quatConj4F (q : Vec) : Vec :=
  #[vecGet q 0, -(vecGet q 1), -(vecGet q 2), -(vecGet q 3)]

/-- Bilateral `Spin(4)` action `qL ⋆ v ⋆ conj(qR)` over `Float`. -/
def spin4ActF (qL qR v : Vec) : Vec :=
  quatMul4F (quatMul4F qL v) (quatConj4F qR)

end Conserver.ExportVectors
