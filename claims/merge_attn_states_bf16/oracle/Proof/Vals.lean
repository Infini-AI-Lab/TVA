import Claim
import TVA.Proof

/-!
# What a program reads and leaves, as numbers

The walk of one program reads memory: this module names the quantities the walk and its numerics
speak about, read from a memory `m` (an lse value, a `bfloat16` element, the exact merge of two
lse values and two elements), and the two results a program leaves (`MergeRes`, `CopyRes`: what
the walk of one merged / copied program establishes). They are value-reading helpers and
per-program facts; the claim's own `Pre` and `Post` are never restated: `Proof.Post` proves the
generated `Post` from them. The end of this module gives the generated conditions in the shapes the walk uses.
-/
namespace Claims.MergeAttnStates

open TVA

/-- `float("-inf")`, the `float32` constant Triton builds for the Python double `-∞`. -/
def negInfC : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- `float("inf")`, the `float32` constant of the Python double `+∞`. -/
def posInfC : F32 := FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)

/-- Element `[t, h, j]` of `prefix_output`, by its own strides. -/
def poIdx (d : Inst) (t h j : Nat) : Nat := t * (d.H * d.phs) + h * d.phs + j
/-- Element `[t, h, j]` of `suffix_output`. -/
def soIdx (d : Inst) (t h j : Nat) : Nat := t * (d.H * d.phs) + h * d.phs + j
/-- Element `[t, h, j]` of `output`. -/
def oIdx (d : Inst) (t h j : Nat) : Nat := t * (d.H * d.ohs) + h * d.ohs + j
/-- Element `[h, t]` of `prefix_lse`. -/
def plIdx (d : Inst) (t h : Nat) : Nat := h * d.plhs + t * d.plts
/-- Element `[h, t]` of `suffix_lse`. -/
def slIdx (d : Inst) (t h : Nat) : Nat := h * d.slhs + t * d.slts
/-- Element `[h, t]` of `output_lse`. -/
def olIdx (d : Inst) (t h : Nat) : Nat := h * d.olhs + t * d.olts

/-- The `float32` value at element `i` of a buffer, if present. -/
def rdF (m : Mem) (b : Buf .f32) (i : Nat) : Option F32 := m.read .f32 (b.ptr (i : Int)).addr

/-- The `bfloat16` value at element `i` of a buffer, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr

/-- An lse value read as the source reads it (lines 156–157): `+∞` (FlashAttention-2's empty
side) is `-∞`. -/
def corr (x : F32) : F32 := if x = posInfC then negInfC else x

/-- Both sides of a merged `(t, h)` are empty: both lse values, read as `corr` reads them, are
`-∞`. -/
def bothEmptyM (p s : F32) : Prop := corr p = negInfC ∧ corr s = negInfC

/-- The larger of the two lse values (`corr` applied), as a real; an empty side does not count.
Only used when not both sides are empty. -/
noncomputable def refMaxM (p s : F32) : ℝ :=
  if p = negInfC then s.toReal else if s = negInfC then p.toReal else max p.toReal s.toReal

/-- One side's weight `e^(x − m)`, `0` for an empty side. -/
noncomputable def side (x : F32) (m : ℝ) : ℝ := if x = negInfC then 0 else Real.exp (x.toReal - m)

/-- The exact normaliser `e^(p−m) + e^(s−m)`. -/
noncomputable def refSumM (p s : F32) : ℝ := side p (refMaxM p s) + side s (refMaxM p s)

/-- The exact merged lse, `log(e^(p−m) + e^(s−m)) + m` (`log(e^p + e^s)`), of the `corr`ected
values. -/
noncomputable def refLseM (p s : F32) : ℝ := Real.log (refSumM p s) + refMaxM p s

/-- The exact merged output element, `(pv·e^(p−m) + sv·e^(s−m)) / (e^(p−m) + e^(s−m))`, of the
`corr`ected lse values and the two `bfloat16` inputs. -/
noncomputable def refOutM (p s : F32) (pv sv : ℝ) : ℝ :=
  (pv * side p (refMaxM p s) + sv * side s (refMaxM p s)) / refSumM p s

/-- The lse tolerance, relative to `1 + |lse|`: `2^-16`. -/
def lseTolQ : ℚ := 2 ^ (-16 : ℤ)

/-- One rounding to `bfloat16`, relative to the output: `2^-8`. -/
def bf16RoundQ : ℚ := 2 ^ (-8 : ℤ)

/-- The output tolerance relative to the larger input magnitude `max |pv| |sv|`: `2^-13`. -/
def outTolQ : ℚ := 2 ^ (-13 : ℤ)

/-- The output's absolute floor: `2^-133`, the smallest `bfloat16` subnormal. -/
def absTolQ : ℚ := 2 ^ (-133 : ℤ)

/-- The `bfloat16` `+0`. -/
def zeroB : BF16 := FloatV.ofPat 0

/-- What a merged `(t, h)` leaves in `fin`: with `p`, `s` the initial lse values,
* when `output_lse` is passed, the lse element: exactly `-∞` when both sides are empty, otherwise finite and within
  `lseTolQ·(1 + |refLseM|)` of `refLseM (corr p) (corr s)`;
* each output element `j < head_size`: exactly `+0` when both sides are empty, otherwise finite
  and within `bf16RoundQ·|refOutM| + outTolQ·max |pv| |sv| + absTolQ` of `refOutM`, with `pv`, `sv` the
  initial `prefix_output[t, h, j]`, `suffix_output[t, h, j]`. -/
def MergeRes (d : Inst) (init fin : Mem) (t h : Nat) : Prop :=
  ∃ p s : F32,
    rdF init d.prefix_lse (plIdx d t h) = some p ∧ rdF init d.suffix_lse (slIdx d t h) = some s ∧
    (d.outLse → ∃ cl : F32, rdF fin d.output_lse (olIdx d t h) = some cl ∧
      (bothEmptyM p s → cl = negInfC) ∧
      (¬ bothEmptyM p s → cl.isFinite = true ∧
        |cl.toReal - refLseM (corr p) (corr s)| ≤
          (lseTolQ : ℝ) * (1 + |refLseM (corr p) (corr s)|))) ∧
    ∀ j, j < d.head_size → ∃ w : BF16, rdB fin d.output (oIdx d t h j) = some w ∧
      (bothEmptyM p s → w = zeroB) ∧
      (¬ bothEmptyM p s → ∃ pv sv : BF16,
        rdB init d.prefix_output (poIdx d t h j) = some pv ∧
        rdB init d.suffix_output (soIdx d t h j) = some sv ∧
        w.isFinite = true ∧
        |w.toReal - refOutM (corr p) (corr s) pv.toReal sv.toReal| ≤
          (bf16RoundQ : ℝ) * |refOutM (corr p) (corr s) pv.toReal sv.toReal| +
            (outTolQ : ℝ) * max |pv.toReal| |sv.toReal| + (absTolQ : ℝ))

/-- What a copied `(t, h)` (`t ≥ prefill_tokens_with_context`) leaves: the suffix's lse element
(when `output_lse` is passed) and its `head_size` output elements, bit for bit. -/
def CopyRes (d : Inst) (init fin : Mem) (t h : Nat) : Prop :=
  (d.outLse → ∃ s : F32, rdF init d.suffix_lse (slIdx d t h) = some s ∧
    rdF fin d.output_lse (olIdx d t h) = some s) ∧
  ∀ j, j < d.head_size → ∃ v : BF16, rdB init d.suffix_output (soIdx d t h j) = some v ∧
    rdB fin d.output (oIdx d t h j) = some v


/-! ## The generated conditions, in the shapes the walk uses -/

theorem Inst.ok.T_lt {d : Inst} (hd : d.ok) : d.T < 2 ^ 31 := hd.grid_x

theorem Inst.ok.H_lt {d : Inst} (hd : d.ok) : d.H < 2 ^ 16 := hd.grid_y

theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : d.T * d.H < 2 ^ 31 := by
  simpa using hd.grid_size

theorem Inst.ok.strides_lt {d : Inst} (hd : d.ok) :
    d.phs < 2 ^ 31 ∧ d.ohs < 2 ^ 31 ∧ d.plhs < 2 ^ 31 ∧ d.plts < 2 ^ 31 ∧
    d.slhs < 2 ^ 31 ∧ d.slts < 2 ^ 31 ∧ d.olhs < 2 ^ 31 ∧ d.olts < 2 ^ 31 :=
  ⟨hd.phs_int32, hd.ohs_int32, hd.plhs_int32, hd.plts_int32, hd.slhs_int32, hd.slts_int32,
    hd.olhs_int32, hd.olts_int32⟩

/-- An integer product with `n - 1` is the natural one. -/
theorem prod_nat {n a : Nat} (h : ((n : ℤ) - 1) * (a : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) : (n - 1) * a < 2 ^ 31 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have : ((n - 1 : Nat) : ℤ) = (n : ℤ) - 1 := by omega
    rw [← this] at h
    exact_mod_cast h

theorem prod_nat3 {n k a : Nat} (h : ((n : ℤ) - 1) * (k : ℤ) * (a : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) :
    (n - 1) * k * a < 2 ^ 31 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have : ((n - 1 : Nat) : ℤ) = (n : ℤ) - 1 := by omega
    rw [← this] at h
    exact_mod_cast h

theorem Inst.ok.out_i32' {d : Inst} (hd : d.ok) :
    (d.T - 1) * d.H * d.ohs < 2 ^ 31 ∧ (d.H - 1) * d.ohs < 2 ^ 31 :=
  ⟨prod_nat3 hd.out_i32.1, prod_nat hd.out_i32.2⟩

theorem Inst.ok.in_i32' {d : Inst} (hd : d.ok) :
    (d.T - 1) * d.H * d.phs < 2 ^ 31 ∧ (d.H - 1) * d.phs < 2 ^ 31 :=
  ⟨prod_nat3 hd.in_i32.1, prod_nat hd.in_i32.2⟩

theorem Inst.ok.lse_i32' {d : Inst} (hd : d.ok) :
    (0 < d.ptwc → (d.H - 1) * d.plhs < 2 ^ 31 ∧ (d.ptwc - 1) * d.plts < 2 ^ 31) ∧
    (d.H - 1) * d.slhs < 2 ^ 31 ∧ (d.T - 1) * d.slts < 2 ^ 31 ∧
    (d.H - 1) * d.olhs < 2 ^ 31 ∧ (d.T - 1) * d.olts < 2 ^ 31 := by
  obtain ⟨⟨⟨⟨hA, hD⟩, hE⟩, hF⟩, hG⟩ := hd.lse_i32
  refine ⟨fun hp => ⟨prod_nat (hA hp).1, prod_nat (hA hp).2⟩, prod_nat hD, prod_nat hE, prod_nat hF, prod_nat hG⟩

/-- `(a - 1) * b + (b - 1) + 1 = a * b` for positive `a`, `b`. -/
theorem last_idx {a b : Nat} (ha : 0 < a) (hb : 0 < b) : (a - 1) * b + (b - 1) + 1 = a * b := by
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

theorem Inst.ok.output_len {d : Inst} (hd : d.ok) : 0 < d.T → 0 < d.H → 0 < d.head_size →
    (d.T - 1) * (d.H * d.ohs) + (d.H - 1) * d.ohs + d.head_size ≤ d.output.len := by
  intro hT hH hS
  have := hd.output_fits (d.T - 1) (d.H - 1) (d.head_size - 1) (by omega) (by omega) (by omega)
  simp only [outputIdx] at this
  omega

theorem Inst.ok.suffix_output_len {d : Inst} (hd : d.ok) : 0 < d.T → 0 < d.H → 0 < d.head_size →
    (d.T - 1) * (d.H * d.phs) + (d.H - 1) * d.phs + d.head_size ≤ d.suffix_output.len := by
  intro hT hH hS
  have := hd.suffix_output_fits (d.T - 1) (d.H - 1) (d.head_size - 1) (by omega) (by omega) (by omega)
  simp only [suffix_outputIdx] at this
  omega

theorem Inst.ok.prefix_output_len {d : Inst} (hd : d.ok) : 0 < d.ptwc → 0 < d.H → 0 < d.head_size →
    (d.ptwc - 1) * (d.H * d.phs) + (d.H - 1) * d.phs + d.head_size ≤ d.prefix_output.len := by
  intro hT hH hS
  have := hd.prefix_output_fits (d.ptwc - 1) (d.H - 1) (d.head_size - 1) (by omega) (by omega) (by omega)
  simp only [prefix_outputIdx] at this
  omega

theorem Inst.ok.output_lse_len {d : Inst} (hd : d.ok) : d.outLse = true → 0 < d.T → 0 < d.H →
    (d.H - 1) * d.olhs + (d.T - 1) * d.olts < d.output_lse.len := by
  intro ho hT hH
  have := hd.output_lse_fits ho (d.H - 1) (d.T - 1) (by omega) (by omega)
  simpa [output_lseIdx] using this

theorem Inst.ok.suffix_lse_len {d : Inst} (hd : d.ok) : 0 < d.T → 0 < d.H →
    (d.H - 1) * d.slhs + (d.T - 1) * d.slts < d.suffix_lse.len := by
  intro hT hH
  have := hd.suffix_lse_fits (d.H - 1) (d.T - 1) (by omega) (by omega)
  simpa [suffix_lseIdx] using this

theorem Inst.ok.prefix_lse_len {d : Inst} (hd : d.ok) : 0 < d.ptwc → 0 < d.H →
    (d.H - 1) * d.plhs + (d.ptwc - 1) * d.plts < d.prefix_lse.len := by
  intro hT hH
  have := hd.prefix_lse_fits (d.H - 1) (d.ptwc - 1) (by omega) (by omega)
  simpa [prefix_lseIdx] using this

end Claims.MergeAttnStates
