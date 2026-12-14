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

/-- The entry of memory `m` at element `j` of a buffer (any value if it is not there). -/
def pickV (d : DType) (m : Mem) (b : Buf d) (j : Nat) : d.Val :=
  (m.read d (b.ptr j).addr).getD (d.ofBits 0)

/-- A valid buffer holds the entries `pickV` reads. -/
theorem holds_pickV {d : DType} {m : Mem} {b : Buf d} (hv : b.Valid m) : b.Holds m (pickV d m b) := by
  intro j hj
  obtain ⟨v, hv'⟩ := Buf.read_some b hv hj
  simp only [pickV, hv', Option.getD_some]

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
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BLOCK = 2 ^ e) ∧ d.BLOCK ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.BLOCK] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

/-- A storage that holds every element `i < n` (`*_fits`, `idx` the identity) has at least `n` elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); rw [hid] at this; omega

theorem tok_len {d : Inst} (hd : d.ok) : d.B ≤ d.tok.len :=
  len_of_fits (tokIdx d) (fun _ => rfl) hd.tok_fits

theorem out_len {d : Inst} (hd : d.ok) : d.B ≤ d.out.len :=
  len_of_fits (outIdx d) (fun _ => rfl) hd.out_fits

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
    simp only [if_true]
    constructor
    · rintro rfl; exact hp
    · intro h; exact FloatV.ext_pat (by rw [hp]; exact h)
  · have hp : (FloatV.negInf : BF16).pat = 65408 := by decide
    show FloatV.le (x : BF16) FloatV.negInf = true ↔ x.bits.toNat = _
    rw [le_negInf_iff Format.bfloat16_regular rfl]
    simp only [reduceCtorEq, if_false, if_true]
    constructor
    · rintro rfl; exact hp
    · intro h; exact FloatV.ext_pat (by rw [hp]; exact h)
  · have hp : (FloatV.negInf : F16).pat = 64512 := by decide
    show FloatV.le (x : F16) FloatV.negInf = true ↔ x.bits.toNat = _
    rw [le_negInf_iff Format.binary16_regular rfl]
    simp only [reduceCtorEq, if_false]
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

/-- Every lane of a broadcast scalar is the scalar. -/
theorem get1_full {n : Nat} {α : Type} (a : α) (i : Fin n) :
    (Tensor.full a : Tensor [n] α).get1 i = a := rfl

/-- `get1` is `get` at `(i, ())`. -/
theorem get1_get {n : Nat} {α : Type} (x : Tensor [n] α) (i : Fin n) :
    x.get1 i = x.get (i, ()) := rfl

/-- Lane `i` of `p + offs` moves `p` by the lane of `offs`. -/
theorem get1_ptrAdd {n : Nat} {d : DType} (p : Ptr d) (o : Tensor [n] I32) (i : Fin n) :
    (p + o).get1 i = p.offset (o.get1 i).toInt := rfl

/-- A lane of the comparison `logits >= x` is `dtLe` of the token's logit and the lane. -/
theorem geX_get1 {n : Nat} (dt : DType) (v : Tensor [n] dt.Val) (x : dt.Val) (l : Fin n) :
    (geX dt v x).get1 l = dtLe x (v.get1 l) := by
  cases dt <;> rfl

/-- Two floats with the same pattern are equal. -/
theorem floatV_eq_of_pat {f : Format} {x y : FloatV f} (h : x.pat = y.pat) : x = y := by
  cases x; cases y
  simp only [FloatV.pat] at h
  congr
  exact BitVec.eq_of_toNat_eq h

/-- The `float32` constant of `float("-inf")` is `-inf`. -/
theorem litF32_negInf : (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000) : F32) = FloatV.negInf := by
  decide

/-- A value up to NaN payload of a value that is not NaN is that value. -/
theorem eq_of_nanEq {f : Format} {x r : FloatV f} (h : FloatV.NaNEq x r) (hx : x.isNaN = false) :
    r = x := by
  rcases h with h | ⟨h, -⟩
  · exact h.symm
  · rw [hx] at h; exact absurd h (by decide)

/-- `x.to(dt)` of the `float32` `-inf`, for the three covered dtypes, is `-inf` of `dt`. -/
theorem other_eq {P : Platform} {dt : DType} (hdt : dt = .f32 ∨ dt = .bf16 ∨ dt = .f16)
    {r : dt.Val} (h : ConvRel P .f32 dt (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)) r) :
    r = dtInf dt true := by
  rcases hdt with rfl | rfl | rfl
  · have h' : r.pat = (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000) : F32).pat := by
      simpa [ConvRel, ofFloatRel, FloatRel] using h
    rw [litF32_negInf] at h'
    exact floatV_eq_of_pat h'
  · have h' := (ConvRel.f32_bf16_iff (P := P)).mp h
    rw [litF32_negInf] at h'
    have hc : (FloatV.cvt (FloatV.negInf : F32) : BF16) = FloatV.negInf := by decide
    rw [hc] at h'
    exact eq_of_nanEq h' (by decide)
  · have h' := (ConvRel.f32_f16_iff (P := P)).mp h
    rw [litF32_negInf] at h'
    have hc : (FloatV.cvt (FloatV.negInf : F32) : F16) = FloatV.negInf := by decide
    rw [hc] at h'
    exact eq_of_nanEq h' (by decide)

/-! ## The `int32` sum of the converted block -/

/-- A folding `int32` addition is the sum of the `toInt`s, when nothing overflows. -/
theorem foldl_add_toInt (l : List I32) (a : I32) (ha : 0 ≤ a.toInt)
    (hpos : ∀ x ∈ l, 0 ≤ x.toInt)
    (hbound : a.toInt + (l.map IntV.toInt).sum < 2 ^ 31) :
    (l.foldl (· + ·) a).toInt = a.toInt + (l.map IntV.toInt).sum := by
  induction l generalizing a with
  | nil => simp
  | cons x t ih =>
    have hx : 0 ≤ x.toInt := hpos x (List.mem_cons_self ..)
    have ht : ∀ y ∈ t, 0 ≤ y.toInt := fun y hy => hpos y (List.mem_cons_of_mem _ hy)
    have htsum : 0 ≤ (t.map IntV.toInt).sum := by
      apply List.sum_nonneg
      intro y hy
      obtain ⟨z, hz, rfl⟩ := List.mem_map.mp hy
      exact ht z hz
    simp only [List.foldl_cons, List.map_cons, List.sum_cons] at hbound ⊢
    have hax : (a + x).toInt = a.toInt + x.toInt := by
      refine IntV.toInt_add rfl rfl ?_
      simp only [IntV.SFits]
      constructor <;> norm_num <;> omega
    rw [ih (a + x) (by rw [hax]; omega) ht (by rw [hax]; omega), hax]
    omega

/-- The wrapping `int32` sum of a block whose lanes have natural values `f l` is their sum, when
it is below `2^31`. -/
theorem foldAll_toInt {n : Nat} (c : Tensor [n] I32) (f : Nat → Nat)
    (hc : ∀ l : Fin n, (c.get1 l).toInt = (f l : Int))
    (hb : ∑ l ∈ Finset.range n, f l < 2 ^ 31) :
    (Tensor.foldAll (· + ·) (0 : I32) c).toInt = ((∑ l ∈ Finset.range n, f l : Nat) : Int) := by
  have hmap : (Idx.all [n]).map c.get = (List.finRange n).map c.get1 := by
    let g : Fin n → Idx [n] := fun i => (i, ())
    have hfun : (fun i => (Idx.all ([] : Shape)).map (fun j => ((i, j) : Idx [n])))
        = (fun i => ([g i] : List (Idx [n]))) := by
      funext i
      rfl
    have h2 : (List.finRange n).flatMap
          (fun i => (Idx.all ([] : Shape)).map (fun j => ((i, j) : Idx [n])))
        = (List.finRange n).flatMap (fun i => ([g i] : List (Idx [n]))) :=
      congrArg (fun f => List.flatMap f (List.finRange n)) hfun
    have h3 : (List.finRange n).flatMap (fun i => ([g i] : List (Idx [n])))
        = (List.finRange n).map g := List.map_eq_flatMap.symm
    have hidx : Idx.all [n] = (List.finRange n).map g :=
      Eq.trans (rfl : Idx.all [n] = (List.finRange n).flatMap
          (fun i => (Idx.all ([] : Shape)).map (fun j => ((i, j) : Idx [n])))) (Eq.trans h2 h3)
    exact Eq.trans (congrArg (fun l => l.map c.get) hidx)
      (Eq.trans List.map_map
        (List.map_congr_left (fun i _ => (rfl : c.get (g i) = c.get1 i))))
  have hlist : Tensor.foldAll (· + ·) (0 : I32) c
      = ((List.finRange n).map c.get1).foldl (· + ·) 0 :=
    congrArg (fun l => l.foldl (· + ·) (0 : I32)) hmap
  have hsum_eq : (((List.finRange n).map c.get1).map IntV.toInt).sum
      = ((∑ l ∈ Finset.range n, f l : Nat) : Int) := by
    rw [List.map_map]
    simp only [Function.comp_def]
    rw [List.map_congr_left (fun i _ => hc i)]
    rw [show ((List.finRange n).map (fun i : Fin n => (f (i : Nat) : Int))).sum
        = ∑ l ∈ Finset.range n, (f l : Int) from by
      rw [Finset.sum_range]
      rw [← List.sum_toFinset _ (List.nodup_finRange n), List.toFinset_finRange]]
    rw [Nat.cast_sum]
  have hpos : ∀ x ∈ (List.finRange n).map c.get1, 0 ≤ x.toInt := by
    intro x hx
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp hx
    rw [hc i]
    exact Int.natCast_nonneg _
  have hbound : (0 : I32).toInt
      + (((List.finRange n).map c.get1).map IntV.toInt).sum < 2 ^ 31 := by
    rw [toInt_zero_i32, hsum_eq, Int.zero_add]
    exact_mod_cast hb
  rw [hlist, foldl_add_toInt _ _ (by rw [toInt_zero_i32]) hpos hbound, toInt_zero_i32, hsum_eq]
  omega

end Claims.LogprobRanks
