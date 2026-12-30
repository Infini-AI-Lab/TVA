import Claim
import TVA.Proof

/-!
# Definitions and arithmetic shared by the proof of `logprob_ranks_i64`

The initial entries are read from the initial memory: `Vals d` holds the entries of `logits` and
of `sampled_token_ids` that a launch reads. `hit v r q` is whether position `q` of row `r`'s
padded walk counts: a vocabulary entry (`q < V`) counts when the token's logit is at most it, a
padding lane (`q ≥ V`, holding `-inf`) when the token's logit is at most `-inf`. `cnt v r t` is
the count after `t` trips (the positions `q < t * BLOCK`); after the last trip it is the sum the
claim's `Ensures.rank` states (`cnt_final`). `Rp`/`Wp` are a program's read and write footprints;
`Qp` is what a program leaves in memory.
-/

namespace Claims.LogprobRanks

open TVA

/-! ## Helpers of the proof

The logits may be `float32`, `bfloat16` or `float16` (a separate compilation per dtype). The model
is one function of the dtype, with the dtype-dependent comparison written explicitly; `Inst.ok`
restricts the dtype to the three covered ones. -/

/-- `logits >= x` (source line 66) on the loaded block and the token's logit, both of the logits'
dtype: a float compared with its own dtype is not promoted (`BinOp.typing?`), and `x` is broadcast
to the block. Triton's `>=` on floats is the ordered `fcmp oge`, written here as the ordered
`x <= logits` (`Tensor.fle`), which is the same comparison: false when either side is NaN. -/
def geX {n : Nat} : (dt : DType) → Tensor [n] dt.Val → dt.Val → Tensor [n] Bool
  | .f32, v, x => Tensor.fle (bc x) v
  | .bf16, v, x => Tensor.fle (bc x) v
  | .f16, v, x => Tensor.fle (bc x) v
  | _, _, _ => Tensor.full false

/-- The Python float `-inf` of `other=float("-inf")` (source line 65): a Python `float` beside a
`tl.load` first becomes a `float32` tensor of its own type (`Operand.ownType?`; an infinite float
is `float32`), the `float32` constant of the double `0xFFF0000000000000` (`litF32`, `0xFF800000`),
broadcast to the block. -/
def negInfLit {n : Nat} : Tensor [n] F32 := bc (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000))

/-- The `other=` operand of the masked load, in the pointer's dtype: for `float32` the constant is
already of that dtype, so Triton emits no conversion; for the other dtypes it is converted
(`tl.convert .f32 dt`). -/
def otherOf {n : Nat} : (dt : DType) → Prog (Tensor [n] dt.Val)
  | .f32 => pure negInfLit
  | dt => tl.convert .f32 dt negInfLit

/-! ## The entries and the counts -/

/-- The entries a launch reads: those of `logits` (flat) and of `sampled_token_ids`. -/
structure Vals (d : Inst) where
  /-- The entries of `logits` (flat). -/
  L : Nat → d.dt.Val
  /-- The entries of `sampled_token_ids`. -/
  T : Nat → I64

/-- Row `r`'s sampled token id, as a vocabulary index. -/
def tokOf {d : Inst} (v : Vals d) (r : Nat) : Nat := (v.T r).toInt.toNat

/-- Entry `j` of row `r` of the initial logits. -/
def logitAt {d : Inst} (v : Vals d) (r j : Nat) : d.dt.Val := v.L (r * d.stride + j)

/-- The logit `x` of row `r`'s sampled token. -/
def xOf {d : Inst} (v : Vals d) (r : Nat) : d.dt.Val := logitAt v r (tokOf v r)

/-- The number of trips of the loop, `⌈vocab_size / BLOCK_SIZE⌉`. -/
def numTrips (d : Inst) : Nat := (d.V + d.BLOCK - 1) / d.BLOCK

/-- The lanes of the last block past `vocab_size`, which hold `-inf`. -/
def padLanes (d : Inst) : Nat := numTrips d * d.BLOCK - d.V

/-- Whether position `q` of row `r`'s walk counts (`1`) or not (`0`). -/
def hit {d : Inst} (v : Vals d) (r q : Nat) : Nat :=
  if (if q < d.V then dtLe (xOf v r) (logitAt v r q) else dtLe (xOf v r) (dtInf d.dt true))
    = true then 1 else 0

/-- The count after `t` trips: the positions `q < t * BLOCK` that count. -/
def cnt {d : Inst} (v : Vals d) (r t : Nat) : Nat := ∑ q ∈ Finset.range (t * d.BLOCK), hit v r q

theorem hit_le {d : Inst} (v : Vals d) (r q : Nat) : hit v r q ≤ 1 := by
  unfold hit; split_ifs <;> omega

/-- Trip `t` adds the positions `t * BLOCK + l`, `l < BLOCK`. -/
theorem cnt_succ {d : Inst} (v : Vals d) (r t : Nat) :
    cnt v r (t + 1) = cnt v r t + ∑ l ∈ Finset.range d.BLOCK, hit v r (t * d.BLOCK + l) := by
  rw [cnt, cnt, Nat.add_mul, one_mul, Finset.sum_range_add]

theorem cnt_zero {d : Inst} (v : Vals d) (r : Nat) : cnt v r 0 = 0 := by simp [cnt]

/-- A count is at most the positions walked. -/
theorem cnt_le {d : Inst} (v : Vals d) (r t : Nat) : cnt v r t ≤ t * d.BLOCK := by
  calc cnt v r t ≤ ∑ _q ∈ Finset.range (t * d.BLOCK), 1 :=
        Finset.sum_le_sum fun q _ => hit_le v r q
    _ = t * d.BLOCK := by simp

/-! ## Bounds from `Inst.ok` -/

/-- `BLOCK_SIZE` is a power of two, at most `2^20` (the generated `blocks` at the shape `[BLOCK]`). -/
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BLOCK = 2 ^ e) ∧ d.BLOCK ≤ 2 ^ 20 :=
  Shape.tritonOk_single.mp (hd.blocks [d.BLOCK] (by simp [blockShapes]))

theorem tok_len {d : Inst} (hd : d.ok) : d.B ≤ d.tok.len :=
  Nat.le_of_fits1 hd.tok_fits

theorem out_len {d : Inst} (hd : d.ok) : d.B ≤ d.out.len :=
  Nat.le_of_fits1 hd.out_fits

theorem blk_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK := by
  obtain ⟨k, hk⟩ := (blocks_facts hd).1
  rw [hk]
  exact Nat.two_pow_pos k

/-- Below the trip count, the trip's first position is inside the vocabulary. -/
theorem trip_lt {d : Inst} (hd : d.ok) {t : Nat} (ht : t < numTrips d) : t * d.BLOCK < d.V := by
  have hB := blk_pos hd
  have h1 : numTrips d * d.BLOCK ≤ d.V + d.BLOCK - 1 := Nat.div_mul_le_self _ _
  have h4 : (t + 1) * d.BLOCK ≤ numTrips d * d.BLOCK := Nat.mul_le_mul_right _ ht
  rw [Nat.add_mul, one_mul] at h4
  omega

/-- The trips cover the vocabulary. -/
theorem V_le_trips {d : Inst} (hd : d.ok) : d.V ≤ numTrips d * d.BLOCK := by
  have hB := blk_pos hd
  have h3 : d.V + d.BLOCK - 1 = d.V + (d.BLOCK - 1) := by omega
  have h := Nat.div_add_mod' (d.V + (d.BLOCK - 1)) d.BLOCK
  have hr := Nat.mod_lt (d.V + (d.BLOCK - 1)) hB
  simp only [numTrips, h3]
  omega

/-- The trips walk fewer than `2^31` positions. -/
theorem trips_mul_lt {d : Inst} (hd : d.ok) : numTrips d * d.BLOCK < 2 ^ 31 := by
  have h1 : numTrips d * d.BLOCK ≤ d.V + d.BLOCK - 1 := Nat.div_mul_le_self _ _
  have h2 := hd.V_blk
  have hB := blk_pos hd
  omega

/-- `x ≤ -inf` is `x = -inf` (an ordered comparison: false for a NaN). -/
theorem le_negInf_iff {f : Format} (hf : f.Regular) (hs : f.specials = .ieee) (x : FloatV f) :
    FloatV.le x FloatV.negInf = true ↔ x = FloatV.negInf := by
  by_cases hx : x.isNaN = false
  · constructor
    · intro h
      have h1 := (FloatV.le_iff hx (FloatV.negInf_isNaN hs)).mp h
      obtain ⟨h2, h3⟩ := FloatV.negInf_toRat_le hf hs hx
      exact h3 (le_antisymm h2 h1)
    · rintro rfl
      exact FloatV.le_refl' (FloatV.negInf_isNaN hs)
  · have hx' : x.isNaN = true := by simpa using hx
    have hne : x ≠ FloatV.negInf := by
      rintro rfl; rw [FloatV.negInf_isNaN hs] at hx'; exact absurd hx' (by decide)
    have : FloatV.le x FloatV.negInf = false := by
      unfold FloatV.le Format.cmp
      simp [FloatV.isNaN] at hx' ⊢
      simp [hx']
    simp [this, hne]

/-- For the covered dtypes, `dtLe x (-inf) = true` is `x`'s bit pattern being `-inf`'s: the pattern the claim
tests. -/
theorem dtLe_negInf_iff {dt : DType} (hdt : dt = .f32 ∨ dt = .bf16 ∨ dt = .f16) (x : dt.Val) :
    dtLe x (dtInf dt true) = true ↔
      dtBits x = (if dt = DType.f32 then 4286578688 else if dt = DType.bf16 then 65408 else 64512) := by
  rcases hdt with rfl | rfl | rfl
  · have hp : (FloatV.negInf : F32).pat = 4286578688 := by decide
    show FloatV.le (x : F32) FloatV.negInf = true ↔ x.bits.toNat = _
    rw [le_negInf_iff Format.binary32_regular rfl]
    simp only [ite_true]
    constructor
    · rintro rfl; exact hp
    · intro h; exact FloatV.ext_pat (by rw [hp]; exact h)
  · have hp : (FloatV.negInf : BF16).pat = 65408 := by decide
    show FloatV.le (x : BF16) FloatV.negInf = true ↔ x.bits.toNat = _
    rw [le_negInf_iff Format.bfloat16_regular rfl]
    simp only [reduceCtorEq, ite_false, ite_true]
    constructor
    · rintro rfl; exact hp
    · intro h; exact FloatV.ext_pat (by rw [hp]; exact h)
  · have hp : (FloatV.negInf : F16).pat = 64512 := by decide
    show FloatV.le (x : F16) FloatV.negInf = true ↔ x.bits.toNat = _
    rw [le_negInf_iff Format.binary16_regular rfl]
    simp only [reduceCtorEq, ite_false]
    constructor
    · rintro rfl; exact hp
    · intro h; exact FloatV.ext_pat (by rw [hp]; exact h)

/-- After the last trip the count is the sum the claim states (the entries at least the token's
logit, plus the padding lanes when the token's logit is `-inf`). -/
theorem cnt_final {d : Inst} (hd : d.ok) {v : Vals d} (r : Nat) :
    (cnt v r (numTrips d) : ℤ) =
      (∑ j ∈ (Finset.range d.V).filter
          (fun j => dtLe (v.L (r * d.stride + tokOf v r)) (v.L (r * d.stride + j)) = true), (1 : ℤ)) +
        (if dtLe (v.L (r * d.stride + tokOf v r)) (dtInf d.dt true) = true then
          ((padLanes d : ℕ) : ℤ) else 0) := by
  have hV := V_le_trips hd
  have hsplit : numTrips d * d.BLOCK = d.V + padLanes d := by
    simp only [padLanes]; omega
  have h1 : ∑ q ∈ Finset.range d.V, hit v r q = ((Finset.range d.V).filter
      (fun j => dtLe (v.L (r * d.stride + tokOf v r)) (v.L (r * d.stride + j)) = true)).card := by
    rw [Finset.card_filter]
    refine Finset.sum_congr rfl fun q hq => ?_
    rw [Finset.mem_range] at hq
    simp only [hit, xOf, logitAt, ite_eq_left hq]
  have h2 : ∑ k ∈ Finset.range (padLanes d), hit v r (d.V + k) =
      if dtLe (v.L (r * d.stride + tokOf v r)) (dtInf d.dt true) = true then padLanes d else 0 := by
    have : ∀ k ∈ Finset.range (padLanes d), hit v r (d.V + k) =
        if dtLe (v.L (r * d.stride + tokOf v r)) (dtInf d.dt true) = true then 1 else 0 := by
      intro k _
      have : ¬ (d.V + k < d.V) := by omega
      simp only [hit, xOf, logitAt, ite_eq_right this]
    rw [Finset.sum_congr rfl this, Finset.sum_const, Finset.card_range, smul_eq_mul]
    split <;> simp
  rw [cnt, hsplit, Finset.sum_range_add, h1, h2]
  simp only [Finset.sum_const, nsmul_eq_mul, mul_one]
  split <;> simp

/-! ## Footprints and the post-condition of one program -/

/-- The elements of row `r` the kernel reads: `r * stride + j`, `j < V`. -/
def rowSet (d : Inst) (r : Nat) : Set Nat := {k | ∃ j, j < d.V ∧ k = r * d.stride + j}

/-- The bytes program `r` may read: its token id and its row of logits. -/
def Rp (d : Inst) (r : Nat) : Set Int := d.tok.elems {r} ∪ d.logits.elems (rowSet d r)

/-- The bytes program `r` may write: element `r` of the output. -/
def Wp (d : Inst) (r : Nat) : Set Int := d.out.elems {r}

/-- What program `r` leaves in memory: element `r` of the output holds the count of the whole walk,
and nothing outside it changed. -/
def Qp {d : Inst} (v : Vals d) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  ∃ w : I64, w.toInt = (cnt v r (numTrips d) : Int) ∧ m.read .i64 (d.out.ptr r).addr = some w ∧
    (∀ x, x ∉ Mem.span .i64 (d.out.ptr r).addr → m x = init x)

/-! ## Small value lemmas -/

theorem toInt_zero_i32 : (0 : I32).toInt = 0 := IntV.I32.toInt_ofNat (by norm_num)

theorem intRange_32 : IntV.maxInt true 32 = 2 ^ 31 - 1 := by norm_num [IntV.maxInt]

/-- A lane of the comparison `logits >= x` is `dtLe` of the token's logit and the lane. -/
theorem geX_get1 {n : Nat} (dt : DType) (v : Tensor [n] dt.Val) (x : dt.Val) (l : Fin n) :
    (geX dt v x).get1 l = dtLe x (v.get1 l) := by
  cases dt <;> rfl

/-- `x.to(dt)` of the `float32` `-inf`, for the three covered dtypes, is `-inf` of `dt`. -/
theorem other_eq {P : Platform} {dt : DType} (hdt : dt = .f32 ∨ dt = .bf16 ∨ dt = .f16)
    {r : dt.Val} (h : ConvRel P .f32 dt (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)) r) :
    r = dtInf dt true := by
  rcases hdt with rfl | rfl | rfl
  · have h' : r.pat = (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000) : F32).pat := by
      simpa [ConvRel, ofFloatRel, FloatRel] using h
    rw [FloatV.litF32_negInf] at h'
    exact FloatV.ext_pat h'
  · have h' := (ConvRel.f32_bf16_iff (P := P)).mp h
    rw [FloatV.litF32_negInf] at h'
    have hc : (FloatV.cvt (FloatV.negInf : F32) : BF16) = FloatV.negInf := by decide
    rw [hc] at h'
    exact FloatV.NaNEq.eq h' (by decide)
  · have h' := (ConvRel.f32_f16_iff (P := P)).mp h
    rw [FloatV.litF32_negInf] at h'
    have hc : (FloatV.cvt (FloatV.negInf : F32) : F16) = FloatV.negInf := by decide
    rw [hc] at h'
    exact FloatV.NaNEq.eq h' (by decide)

/-! ## The `int32` sum of the converted block -/

/-- The wrapping `int32` sum of a block whose lanes have natural values `f l` is their sum, when
it is below `2^31`. -/
theorem foldAll_toInt {n : Nat} (c : Tensor [n] I32) (f : Nat → Nat)
    (hc : ∀ l : Fin n, (c.get1 l).toInt = (f l : Int))
    (hb : ∑ l ∈ Finset.range n, f l < 2 ^ 31) :
    (Tensor.foldAll (· + ·) (0 : I32) c).toInt = ((∑ l ∈ Finset.range n, f l : Nat) : Int) := by
  rw [Tensor.toInt_foldAll_add (by norm_num) c (f := fun l => (f l : Int)) hc
    (by rw [← Nat.cast_sum]; exact IntV.I32.sfits_natCast hb), Nat.cast_sum]

end Claims.LogprobRanks
