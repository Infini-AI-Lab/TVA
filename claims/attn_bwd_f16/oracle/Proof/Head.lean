import Claim
import TVA.Proof

/-!
# `attn_bwd_f16`: the proof's vocabulary

Index helpers for the nine tensors (heads, rows, columns); the values one head holds in memory
(`HeadV`: the value functions of the claim's `Ensures`, and the head); and what one program leaves in
one element of an output: the clause of the generated `Ensures.dv` / `dk` / `dq` at that element, with
the stored value in place of the value function (`DvQ`, `DkQ`, `DqQ`). All numbers (`pBound`, `dvTol`,
...) are the claim's own.
-/

namespace Claims.AttnBwd

open TVA

/-- The `float64` pattern of the Python float `0.6931471824645996` (`LN2`, line 381). -/
def ln2Pat : Nat := 0x3FE62E4300000000


/-- The number of heads, `BATCH · N_HEAD`: the grid's axis 2. -/
def G (d : Inst) : Nat := d.Z * d.H

/-- Element `(b, r, c)` of a 4-D tensor (head `b = z·N_HEAD + h`, row `r`, column `c`). -/
def eIdx (d : Inst) (b r c : Nat) : Nat := (b * d.N_CTX + r) * d.HEAD_DIM + c

/-- Element `(b, r)` of `M` or `delta`. -/
def rIdx (d : Inst) (b r : Nat) : Nat := b * d.N_CTX + r

/-- The elements of a 4-D tensor's storage that make up the tensor. -/
def tSet (d : Inst) : Set Nat := {e | e < G d * d.N_CTX * d.HEAD_DIM}

/-- The elements of `M`'s or `delta`'s storage that make up the tensor. -/
def rSet (d : Inst) : Set Nat := {e | e < G d * d.N_CTX}

/-- The bytes of the six input tensors. -/
def inBytes (d : Inst) : Set Int :=
  d.Q.elems (tSet d) ∪ d.K.elems (tSet d) ∪ d.V.elems (tSet d) ∪ d.DO.elems (tSet d) ∪
    d.M.elems (rSet d) ∪ d.D.elems (rSet d)

/-- The bytes of the three output tensors. -/
def outBytes (d : Inst) : Set Int :=
  d.DQ.elems (tSet d) ∪ d.DK.elems (tSet d) ∪ d.DV.elems (tSet d)

/-- The `float32` the kernel receives for `sm_scale`: the double rounded to nearest even. -/
def smF (d : Inst) : F32 := FloatV.hostF32 d.sm_scale


/-! ## Constants of the formats -/

/-- `float16`'s unit roundoff, `2^-11` (as the claim writes it). -/
notation "u16" => ((Format.binary16.u : ℚ) : ℝ)
/-- `float16`'s smallest subnormal over two, `2^-25`. -/
notation "eta16" => ((Format.binary16.eta : ℚ) : ℝ)
/-- `float32`'s unit roundoff, `2^-24`. -/
notation "u32" => ((Format.binary32.u : ℚ) : ℝ)
/-- `float32`'s smallest subnormal over two, `2^-150`. -/
notation "eta32" => ((Format.binary32.eta : ℚ) : ℝ)

/-- The `float32` constant `LN2` of the kernel (line 381): `0x3f317218 = 1453635/2097152`. -/
def ln2F : F32 := FloatV.litF32 (FloatV.ofPat ln2Pat)

/-- The lifted magnitude of a `float16` value, by which `Device.DotF16` counts a `tl.dot`
operand (`Device.liftMag`), as in the claim's `magKQ`. -/
noncomputable def lm (x : F16) : ℝ := (Device.liftMag .f16 x.toRat : ℝ)

/-! ## The values of a head -/

/-- The values of the tensors the claim's numbers read (functions of the global row) and the head `b`
whose rows are meant. -/
structure HeadV (d : Inst) where
  /-- `Q`. -/
  Q : Nat → Nat → F16
  /-- `K` (`arg_k`). -/
  K : Nat → Nat → F16
  /-- `V`. -/
  V : Nat → Nat → F16
  /-- `DO`. -/
  DO : Nat → Nat → F16
  /-- `M`. -/
  M : Nat → F32
  /-- `D` (`delta`). -/
  D : Nat → F32
  /-- The head. -/
  b : Nat

/-- `Q[b, r, c]`. -/
abbrev HeadV.q {d : Inst} (hv : HeadV d) (r c : Nat) : F16 := hv.Q (hv.b * d.N_CTX + r) c
/-- `K[b, r, c]`. -/
abbrev HeadV.k {d : Inst} (hv : HeadV d) (r c : Nat) : F16 := hv.K (hv.b * d.N_CTX + r) c
/-- `V[b, r, c]`. -/
abbrev HeadV.v {d : Inst} (hv : HeadV d) (r c : Nat) : F16 := hv.V (hv.b * d.N_CTX + r) c
/-- `DO[b, r, c]`. -/
abbrev HeadV.dO {d : Inst} (hv : HeadV d) (r c : Nat) : F16 := hv.DO (hv.b * d.N_CTX + r) c
/-- `M[b, r]`. -/
abbrev HeadV.lse {d : Inst} (hv : HeadV d) (r : Nat) : F32 := hv.M (hv.b * d.N_CTX + r)
/-- `D[b, r]`. -/
abbrev HeadV.dl {d : Inst} (hv : HeadV d) (r : Nat) : F32 := hv.D (hv.b * d.N_CTX + r)

/-- The initial memory holds `hv` in head `b`. -/
structure HeadV.Holds (d : Inst) (init : Mem) (b : Nat) (hv : HeadV d) : Prop where
  /-- It is head `b`. -/
  hb : hv.b = b
  /-- Every element is read from memory. -/
  reads : ∀ r, r < d.N_CTX →
    (∀ c, c < d.HEAD_DIM →
      init.read .f16 (d.Q.ptr ↑(eIdx d b r c)).addr = some (hv.q r c) ∧
      init.read .f16 (d.K.ptr ↑(eIdx d b r c)).addr = some (hv.k r c) ∧
      init.read .f16 (d.V.ptr ↑(eIdx d b r c)).addr = some (hv.v r c) ∧
      init.read .f16 (d.DO.ptr ↑(eIdx d b r c)).addr = some (hv.dO r c)) ∧
    init.read .f32 (d.M.ptr ↑(rIdx d b r)).addr = some (hv.lse r) ∧
    init.read .f32 (d.D.ptr ↑(rIdx d b r)).addr = some (hv.dl r)

/-- The head's values are covered: the claim's `headOk`. -/
abbrev HeadV.Ok (d : Inst) (hv : HeadV d) : Prop := headOk d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b

namespace HeadV.Ok

variable {d : Inst} {hv : HeadV d}

theorem q (h : hv.Ok d) : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (hv.q r c).isFinite = true :=
  fun r c hr hc => (h.1.1 r hr c hc).1.1.1
theorem k (h : hv.Ok d) : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (hv.k r c).isFinite = true :=
  fun r c hr hc => (h.1.1 r hr c hc).1.1.2
theorem v (h : hv.Ok d) : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (hv.v r c).isFinite = true :=
  fun r c hr hc => (h.1.1 r hr c hc).1.2
theorem dO (h : hv.Ok d) : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (hv.dO r c).isFinite = true :=
  fun r c hr hc => (h.1.1 r hr c hc).2

private theorem conv (x : F32) (hx : |x.toReal| ≤ ((2 ^ 126 : ℕ) : ℝ)) : |x.toRat| ≤ 2 ^ 126 := by
  rw [FloatV.toReal_eq] at hx
  have : |((x.toRat : ℚ) : ℝ)| ≤ ((2 ^ 126 : ℚ) : ℝ) := by
    norm_num at hx ⊢; exact hx
  rw [← Rat.cast_abs] at this
  exact_mod_cast this

theorem lse (h : hv.Ok d) :
    ∀ r, r < d.N_CTX → (hv.lse r).isFinite = true ∧ |(hv.lse r).toRat| ≤ 2 ^ 126 :=
  fun r hr => ⟨(h.1.2 r hr).1.1, conv _ (h.1.2 r hr).1.2⟩
theorem dl (h : hv.Ok d) :
    ∀ r, r < d.N_CTX → (hv.dl r).isFinite = true ∧ |(hv.dl r).toRat| ≤ 2 ^ 126 :=
  fun r hr => ⟨(h.1.2 r hr).2.1, conv _ (h.1.2 r hr).2.2⟩

/-- Each interacting pair fits. -/
theorem fits (h : hv.Ok d) : ∀ n m, n < d.N_CTX → m < d.N_CTX → interacts d n m →
    expE d hv.Q hv.K hv.M hv.b n m + expErr d hv.Q hv.K hv.M hv.b n m ≤ 15 ∧
    pBound d hv.Q hv.K hv.M hv.b n m * dpBound d hv.V hv.DO hv.D hv.b n m ≤ 2 ^ 15 := by
  intro n m hn hm hal
  obtain ⟨⟨-, -, h1⟩, ⟨-, -, h2⟩⟩ := h.2 n hn m hm hal
  refine ⟨h1, ?_⟩
  exact_mod_cast h2

end HeadV.Ok

/-! ## What one program leaves in one element -/

/-- The clause of `Ensures.dv` at element `(b, r, j)`, with the stored value `c` in place of the value
function `DV`. -/
def DvQ (d : Inst) (Q K V DO : Nat → Nat → F16) (M D : Nat → F32) (b r j : Nat) (c : F16) : Prop :=
  (headOk d Q K V DO M D b) → (∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ dvExact_ok d Q K DO M b r j ∧ dvTol_ok d Q K DO M b r j ∧ |v.toReal - (dvExact d Q K DO M b r j)| ≤ dvTol d Q K DO M b r j)) ∧ (FloatV.NaNEq c (v.cvt : F16))) ∧ ((dvExact_ok d Q K DO M b r j ∧ dvTol_ok d Q K DO M b r j ∧ (|dvExact d Q K DO M b r j|) + (dvTol d Q K DO M b r j) ≤ ((Format.binary16.maxVal : ℚ) : ℝ)) → ((c.isFinite = true) ∧ (c.isFinite = true ∧ dvExact_ok d Q K DO M b r j ∧ dvTol_ok d Q K DO M b r j ∧ |(c.toReal) - (dvExact d Q K DO M b r j)| ≤ ((dvTol d Q K DO M b r j) + (((|dvExact d Q K DO M b r j|) + (dvTol d Q K DO M b r j)) * ((Format.binary16.u : ℚ) : ℝ))) + ((Format.binary16.eta : ℚ) : ℝ)))))

/-- The clause of `Ensures.dk` at element `(b, r, j)`, with the stored value `c`. -/
def DkQ (d : Inst) (Q K V DO : Nat → Nat → F16) (M D : Nat → F32) (b r j : Nat) (c : F16) : Prop :=
  (headOk d Q K V DO M D b) → (∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ dkExact_ok d Q K V DO M D b r j ∧ dkTol_ok d Q K V DO M D b r j ∧ |v.toReal - (dkExact d Q K V DO M D b r j)| ≤ dkTol d Q K V DO M D b r j)) ∧ (FloatV.NaNEq c (v.cvt : F16))) ∧ ((dkExact_ok d Q K V DO M D b r j ∧ dkTol_ok d Q K V DO M D b r j ∧ (|dkExact d Q K V DO M D b r j|) + (dkTol d Q K V DO M D b r j) ≤ ((Format.binary16.maxVal : ℚ) : ℝ)) → ((c.isFinite = true) ∧ (c.isFinite = true ∧ dkExact_ok d Q K V DO M D b r j ∧ dkTol_ok d Q K V DO M D b r j ∧ |(c.toReal) - (dkExact d Q K V DO M D b r j)| ≤ ((dkTol d Q K V DO M D b r j) + (((|dkExact d Q K V DO M D b r j|) + (dkTol d Q K V DO M D b r j)) * ((Format.binary16.u : ℚ) : ℝ))) + ((Format.binary16.eta : ℚ) : ℝ)))))

/-- The clause of `Ensures.dq` at element `(b, r, j)`, with the stored value `c`. -/
def DqQ (d : Inst) (Q K V DO : Nat → Nat → F16) (M D : Nat → F32) (b r j : Nat) (c : F16) : Prop :=
  (headOk d Q K V DO M D b) → (∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ dqExact_ok d Q K V DO M D b r j ∧ dqTol_ok d Q K V DO M D b r j ∧ |v.toReal - (dqExact d Q K V DO M D b r j)| ≤ dqTol d Q K V DO M D b r j)) ∧ (FloatV.NaNEq c (v.cvt : F16))) ∧ ((dqExact_ok d Q K V DO M D b r j ∧ dqTol_ok d Q K V DO M D b r j ∧ (|dqExact d Q K V DO M D b r j|) + (dqTol d Q K V DO M D b r j) ≤ ((Format.binary16.maxVal : ℚ) : ℝ)) → ((c.isFinite = true) ∧ (c.isFinite = true ∧ dqExact_ok d Q K V DO M D b r j ∧ dqTol_ok d Q K V DO M D b r j ∧ |(c.toReal) - (dqExact d Q K V DO M D b r j)| ≤ ((dqTol d Q K V DO M D b r j) + (((|dqExact d Q K V DO M D b r j|) + (dqTol d Q K V DO M D b r j)) * ((Format.binary16.u : ℚ) : ℝ))) + ((Format.binary16.eta : ℚ) : ℝ)))))

/-- What the launch leaves in element `(b, r, j)` of the output `B`: some value `c`, and for the values
`hv` that head `b` holds in the initial memory, the clause `cl` of the claim at that element. -/
def ElemOut (d : Inst) (init fin : Mem) (B : Buf .f16) (b r j : Nat)
    (cl : HeadV d → F16 → Prop) : Prop :=
  ∃ c : F16, fin.read .f16 (B.ptr ↑(eIdx d b r j)).addr = some c ∧
    ∀ hv : HeadV d, hv.Holds d init b → cl hv c

end Claims.AttnBwd
