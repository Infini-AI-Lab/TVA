import Proof.Float

/-!
# Footprints, the post-condition, and facts about the lengths

The one program reads `seq_lens[0 … num_seq)` (`Rd`), writes `num_kv_splits[0 … num_seq·num_group)`
(`Wout`) and, with `uneven_batch`, its element `0` (`Wu`). `Qf` is what the final memory holds.
The lengths' width `wOf d.dL` is `32` or `64`; `toW` and `ofW` are identities there.
-/

namespace Claims.NumKvSplits

open TVA

/-! ## The lengths' dtype -/

/-- The width is at least `32`. -/
theorem w_ge {dt : DType} (h : dt = .i64 ∨ dt = .i32) : 32 ≤ wOf dt := by
  rcases h with rfl | rfl <;> decide

/-- `2^31 ≤ 2^(w-1)` for the lengths' width. -/
theorem pow_w {dt : DType} (h : dt = .i64 ∨ dt = .i32) : (2 : ℕ) ^ 31 ≤ 2 ^ (wOf dt - 1) :=
  Nat.pow_le_pow_right (by norm_num) (by have := w_ge h; omega)

/-- `2^31 ≤ 2^(w-1)` in `ℤ`. -/
theorem pow_wZ {dt : DType} (h : dt = .i64 ∨ dt = .i32) :
    (2 : ℤ) ^ 31 ≤ 2 ^ (wOf dt - 1) := by exact_mod_cast pow_w h

/-- `toW` undoes `ofW`. -/
theorem toW_ofW {dt : DType} (h : dt = .i64 ∨ dt = .i32) (x : IntV true (wOf dt)) :
    toW dt (ofW dt x) = x := by
  rcases h with rfl | rfl <;> rfl

/-- `IntV.cast` between equal widths is the identity. -/
theorem cast_self_i32 (x : I32) : (IntV.cast x : I32) = x := by
  cases x; simp [IntV.cast, BitVec.signExtend_eq]

/-- The value of an element is that of its signed integer. -/
theorem dLInt_eq {dt : DType} (h : dt = .i64 ∨ dt = .i32) (x : dt.Val) :
    dLInt x = (toW dt x).toInt := by
  rcases h with rfl | rfl <;> rfl

/-- A value that fits `int32` fits the lengths' width. -/
theorem sfits_w {dt : DType} (h : dt = .i64 ∨ dt = .i32) {x : ℤ} (h0 : 0 ≤ x)
    (h1 : x < 2 ^ 31) : IntV.SFits (wOf dt) x := by
  have := pow_wZ h
  rw [IntV.sfits_iff]; constructor <;> linarith

/-! ## Footprints and the post-condition -/

/-- `MAX_NUM_SEQ` is at most `2^20` (Triton's block rule). -/
theorem MAX_le {d : Inst} (hd : d.ok) : d.MAX ≤ 2 ^ 20 := by
  have h := hd.blocks [d.MAX] (by simp [blockShapes])
  have h2 := h.2
  simpa using h2

/-- `seq_lens` holds the batch's lengths (the last element is in the storage). -/
theorem seq_len' {d : Inst} (hd : d.ok) : d.S ≤ d.seq.len := by
  have := hd.seq_fits (d.S - 1) (by have := hd.s_pos; omega)
  simp only [seqIdx] at this
  have := hd.s_pos; omega

/-- The output holds the `num_seq · num_group` elements. -/
theorem out_len' {d : Inst} (hd : d.ok) : d.S * d.G ≤ d.out.len := by
  have h1 : 1 ≤ d.S * d.G := Nat.one_le_iff_ne_zero.mpr (by have := hd.s_pos; have := hd.g_pos; positivity)
  have := hd.out_fits (d.S * d.G - 1) (by omega)
  simp only [outIdx] at this
  omega

/-- `uneven_batch` holds an element. -/
theorem uneven_len' {d : Inst} (hd : d.ok) (hu : d.hasUneven = true) : 1 ≤ d.uneven.len := by
  have := hd.uneven_fits hu 0 (by norm_num)
  simp only [unevenIdx] at this
  omega

/-- The program reads the batch's lengths. -/
def Rd (d : Inst) : Set Int := d.seq.elems (seqElems d)

/-- The output elements it writes. -/
def Wout (d : Inst) : Set Int := d.out.elems (outElems d)

/-- `uneven_batch`'s element `0`, when given. -/
def Wu (d : Inst) : Set Int := if d.hasUneven = true then d.uneven.elems (unevenElems d) else ∅

theorem mem_seqElems {d : Inst} {j : Nat} (hj : j < d.S) : j ∈ seqElems d := ⟨j, hj, rfl⟩

theorem mem_outElems {d : Inst} {j : Nat} (hj : j < d.S * d.G) : j ∈ outElems d := ⟨j, hj, rfl⟩

theorem mem_unevenElems {d : Inst} : 0 ∈ unevenElems d := ⟨0, by norm_num, rfl⟩

/-- The outputs `Qf` states, in a memory `m`, for the lengths `sq`. -/
def Qout (d : Inst) (sq : Nat → d.dL.Val) (m : Mem) : Prop :=
  ∃ E : ℤ, ((((d.C : ℤ) ≤ E) ∧ ((E : ℝ) ≤ (coreExact d sq) + ((d.C : ℝ) * ((2 : ℝ) ^ (-17 : ℤ))))) ∧
      ((coreExact d sq) - ((d.C : ℝ) * ((2 : ℝ) ^ (-17 : ℤ))) < ((E + (1 : ℤ) : ℤ) : ℝ))) ∧
    ∀ j : Nat, j < d.S * d.G → ∃ v : I32,
      m.read .i32 (d.out.ptr (j : Int)).addr = some v ∧ v.toInt = numSplits d sq E (j / d.G)

/-- The uneven flag `Qf` states, in a memory `m`. -/
def Qu (d : Inst) (sq : Nat → d.dL.Val) (m : Mem) : Prop :=
  d.hasUneven = true → ∃ u : I32, m.read .i32 (d.uneven.ptr 0).addr = some u ∧
    u.toInt = if minLen d sq < maxLen d sq then 1 else 0

/-- What the program leaves. -/
def Qf (d : Inst) (sq : Nat → d.dL.Val) (m : Mem) : Prop := Qout d sq m ∧ Qu d sq m

/-- `tl.cdiv` of positive integers, `(a + b - 1) / b`. -/
def cdivZ (a b : Int) : Int := (a + b - 1) / b

/-! ## Folds of `max` and `min` -/

section Folds
variable {α : Type} {sg : Bool} {w : Nat}

/-- A fold of `max` is at least its start and every element, and is one of them. -/
theorem foldl_max_spec (f : α → ℤ) : ∀ (l : List α) (a : ℤ),
    a ≤ l.foldl (fun b x => max b (f x)) a ∧ (∀ x ∈ l, f x ≤ l.foldl (fun b x => max b (f x)) a) ∧
      (l.foldl (fun b x => max b (f x)) a = a ∨ ∃ x ∈ l, l.foldl (fun b x => max b (f x)) a = f x)
  | [], a => ⟨le_rfl, by simp, Or.inl rfl⟩
  | y :: l, a => by
    obtain ⟨h1, h2, h3⟩ := foldl_max_spec f l (max a (f y))
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp, exists_eq_or_imp]
    refine ⟨le_trans (le_max_left _ _) h1, ⟨le_trans (le_max_right _ _) h1, h2⟩, ?_⟩
    rcases h3 with h | h
    · rcases le_total a (f y) with hy | hy
      · exact Or.inr (Or.inl (by rw [h, max_eq_right hy]))
      · exact Or.inl (by rw [h, max_eq_left hy])
    · exact Or.inr (Or.inr h)

/-- A fold of `min` is at most its start and every element, and is one of them. -/
theorem foldl_min_spec (f : α → ℤ) : ∀ (l : List α) (a : ℤ),
    l.foldl (fun b x => min b (f x)) a ≤ a ∧ (∀ x ∈ l, l.foldl (fun b x => min b (f x)) a ≤ f x) ∧
      (l.foldl (fun b x => min b (f x)) a = a ∨ ∃ x ∈ l, l.foldl (fun b x => min b (f x)) a = f x)
  | [], a => ⟨le_rfl, by simp, Or.inl rfl⟩
  | y :: l, a => by
    obtain ⟨h1, h2, h3⟩ := foldl_min_spec f l (min a (f y))
    simp only [List.foldl_cons, List.mem_cons, forall_eq_or_imp, exists_eq_or_imp]
    refine ⟨le_trans h1 (min_le_left _ _), ⟨le_trans h1 (min_le_right _ _), h2⟩, ?_⟩
    rcases h3 with h | h
    · rcases le_total a (f y) with hy | hy
      · exact Or.inl (by rw [h, min_eq_left hy])
      · exact Or.inr (Or.inl (by rw [h, min_eq_right hy]))
    · exact Or.inr (Or.inr h)

/-- The value of an `IntV.max` fold is the fold of `max` on values. -/
theorem foldl_imax_toInt : ∀ (l : List (IntV sg w)) (a : IntV sg w),
    (l.foldl IntV.max a).toInt = l.foldl (fun b x => max b x.toInt) a.toInt
  | [], _ => rfl
  | y :: l, a => by
    simp only [List.foldl_cons]
    rw [foldl_imax_toInt l (a.max y), IntV.toInt_max]

/-- The value of an `IntV.min` fold is the fold of `min` on values. -/
theorem foldl_imin_toInt : ∀ (l : List (IntV sg w)) (a : IntV sg w),
    (l.foldl IntV.min a).toInt = l.foldl (fun b x => min b x.toInt) a.toInt
  | [], _ => rfl
  | y :: l, a => by
    simp only [List.foldl_cons]
    rw [foldl_imin_toInt l (a.min y), IntV.toInt_min]

/-- **`tl.max` of a rank-1 integer block**: at least its start and every lane, and one of them. -/
theorem foldAll_max_spec {n : Nat} (x : Tensor [n] (IntV sg w)) (a : IntV sg w) :
    a.toInt ≤ (Tensor.foldAll IntV.max a x).toInt ∧
      (∀ i : Fin n, (x.get1 i).toInt ≤ (Tensor.foldAll IntV.max a x).toInt) ∧
      ((Tensor.foldAll IntV.max a x).toInt = a.toInt ∨
        ∃ i : Fin n, (Tensor.foldAll IntV.max a x).toInt = (x.get1 i).toInt) := by
  unfold Tensor.foldAll
  rw [foldl_imax_toInt]
  obtain ⟨h1, h2, h3⟩ := foldl_max_spec (fun y : IntV sg w => y.toInt) x.toList a.toInt
  refine ⟨h1, fun i => h2 _ (List.mem_map.mpr ⟨(i, ()), Idx.mem_all _ _, rfl⟩), ?_⟩
  rcases h3 with h | ⟨y, hy, h⟩
  · exact Or.inl h
  · obtain ⟨⟨i, ⟨⟩⟩, -, rfl⟩ := List.mem_map.mp hy
    exact Or.inr ⟨i, h⟩

/-- **`tl.min` of a rank-1 integer block**: at most its start and every lane, and one of them. -/
theorem foldAll_min_spec {n : Nat} (x : Tensor [n] (IntV sg w)) (a : IntV sg w) :
    (Tensor.foldAll IntV.min a x).toInt ≤ a.toInt ∧
      (∀ i : Fin n, (Tensor.foldAll IntV.min a x).toInt ≤ (x.get1 i).toInt) ∧
      ((Tensor.foldAll IntV.min a x).toInt = a.toInt ∨
        ∃ i : Fin n, (Tensor.foldAll IntV.min a x).toInt = (x.get1 i).toInt) := by
  unfold Tensor.foldAll
  rw [foldl_imin_toInt]
  obtain ⟨h1, h2, h3⟩ := foldl_min_spec (fun y : IntV sg w => y.toInt) x.toList a.toInt
  refine ⟨h1, fun i => h2 _ (List.mem_map.mpr ⟨(i, ()), Idx.mem_all _ _, rfl⟩), ?_⟩
  rcases h3 with h | ⟨y, hy, h⟩
  · exact Or.inl h
  · obtain ⟨⟨i, ⟨⟩⟩, -, rfl⟩ := List.mem_map.mp hy
    exact Or.inr ⟨i, h⟩

end Folds

/-! ## Presence -/

/-- A read that succeeds touches only present bytes. -/
theorem read_present {m : Mem} {dt : DType} {a : Int} {v : dt.Val} (h : m.read dt a = some v) :
    ∀ x ∈ Mem.span dt a, m x ≠ none := by
  have key : ∀ (n : Nat) (a : Int) {bs}, m.readBytes a n = some bs →
      ∀ k : Nat, k < n → m (a + k) ≠ none := by
    intro n
    induction n with
    | zero => intro a bs _ k hk; omega
    | succ n ih =>
      intro a bs h k hk
      unfold Mem.readBytes at h
      split at h
      · rename_i b bs' hb hbs'
        cases k with
        | zero => simp [hb]
        | succ k =>
          have := ih (a + 1) hbs' k (by omega)
          rw [show a + ((k + 1 : Nat) : Int) = a + 1 + k by push_cast; ring]
          exact this
      · simp at h
  intro x hx
  have hx' : a ≤ x ∧ x < a + dt.bytes := hx
  unfold Mem.read at h
  split_ifs at h with hal
  · rcases hrb : m.readBytes a dt.bytes with _ | bs
    · simp [hrb] at h
    · have := key _ a hrb (x - a).toNat (by omega)
      rwa [show a + ((x - a).toNat : Int) = x by omega] at this

/-! ## The lengths -/

section Lens
variable {d : Inst} {sq : Nat → d.dL.Val}

/-- `maxTo` is at least every length below `n`, and is `0` or one of them. -/
theorem maxTo_spec (n : Nat) :
    (∀ s, s < n → dLInt (sq s) ≤ maxTo d sq n) ∧ 0 ≤ maxTo d sq n ∧
      (maxTo d sq n = 0 ∨ ∃ s, s < n ∧ maxTo d sq n = dLInt (sq s)) := by
  induction n with
  | zero => simp [maxTo]
  | succ n ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    have hs : maxTo d sq (n + 1) = max (maxTo d sq n) (dLInt (sq n)) := by
      simp [maxTo]
    rw [hs]
    refine ⟨fun s hs' => ?_, le_trans h2 (le_max_left _ _), ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hs' with h | h
      · exact le_trans (h1 s h) (le_max_left _ _)
      · subst h; exact le_max_right _ _
    · rcases le_total (maxTo d sq n) (dLInt (sq n)) with h | h
      · exact Or.inr ⟨n, by omega, max_eq_right h⟩
      · rw [max_eq_left h]
        rcases h3 with h3 | ⟨s, hs', h3⟩
        · exact Or.inl h3
        · exact Or.inr ⟨s, by omega, h3⟩

/-- `minTo` is at most `maxLen` and every length below `n`, and is `maxLen` or one of them. -/
theorem minTo_spec (n : Nat) :
    (∀ s, s < n → minTo d sq n ≤ dLInt (sq s)) ∧ minTo d sq n ≤ maxLen d sq ∧
      (minTo d sq n = maxLen d sq ∨ ∃ s, s < n ∧ minTo d sq n = dLInt (sq s)) := by
  induction n with
  | zero => simp [minTo]
  | succ n ih =>
    obtain ⟨h1, h2, h3⟩ := ih
    have hs : minTo d sq (n + 1) = min (minTo d sq n) (dLInt (sq n)) := by
      simp [minTo]
    rw [hs]
    refine ⟨fun s hs' => ?_, le_trans (min_le_left _ _) h2, ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hs' with h | h
      · exact le_trans (min_le_left _ _) (h1 s h)
      · subst h; exact min_le_right _ _
    · rcases le_total (minTo d sq n) (dLInt (sq n)) with h | h
      · rw [min_eq_left h]
        rcases h3 with h3 | ⟨s, hs', h3⟩
        · exact Or.inl h3
        · exact Or.inr ⟨s, by omega, h3⟩
      · exact Or.inr ⟨n, by omega, min_eq_right h⟩

/-- `maxLen` is at least every length and is `0` or one of them. -/
theorem maxLen_spec (d : Inst) (sq : Nat → d.dL.Val) :
    (∀ s, s < d.S → dLInt (sq s) ≤ maxLen d sq) ∧ 0 ≤ maxLen d sq ∧
      (maxLen d sq = 0 ∨ ∃ s, s < d.S ∧ maxLen d sq = dLInt (sq s)) := maxTo_spec d.S

/-- `minLen0` is at most every length and `maxLen`, and is `maxLen` or one of the lengths. -/
theorem minLen0_spec (d : Inst) (sq : Nat → d.dL.Val) :
    (∀ s, s < d.S → minLen0 d sq ≤ dLInt (sq s)) ∧ minLen0 d sq ≤ maxLen d sq ∧
      (minLen0 d sq = maxLen d sq ∨ ∃ s, s < d.S ∧ minLen0 d sq = dLInt (sq s)) := minTo_spec d.S

end Lens

/-- With the covered lengths, `maxLen` is a length in `[1, 2^22]`. -/
theorem maxLen_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) :
    1 ≤ maxLen d sq ∧ maxLen d sq ≤ 2 ^ 22 ∧ ∃ s, s < d.S ∧ maxLen d sq = dLInt (sq s) := by
  obtain ⟨h1, -, h3⟩ := maxLen_spec d sq
  have h0 := (hass.lens 0 hd.s_pos).1
  have hge : 1 ≤ maxLen d sq := le_trans h0 (h1 0 hd.s_pos)
  rcases h3 with h | ⟨s, hs, h⟩
  · omega
  · exact ⟨hge, by rw [h]; exact_mod_cast (hass.lens s hs).2, s, hs, h⟩

/-- With the covered lengths, `minLen0` is in `[1, maxLen]`. -/
theorem minLen0_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) :
    1 ≤ minLen0 d sq ∧ minLen0 d sq ≤ maxLen d sq := by
  obtain ⟨-, h2, h3⟩ := minLen0_spec d sq
  obtain ⟨hM, -, -⟩ := maxLen_bounds hd hass
  refine ⟨?_, h2⟩
  rcases h3 with h | ⟨s, hs, h⟩
  · rw [h]; exact hM
  · rw [h]; exact (hass.lens s hs).1

/-- `minLen` is in `[1, maxLen]`. -/
theorem minLen_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) :
    1 ≤ minLen d sq ∧ minLen d sq ≤ maxLen d sq := by
  obtain ⟨h1, h2⟩ := minLen0_bounds hd hass
  obtain ⟨hM, -, -⟩ := maxLen_bounds hd hass
  unfold minLen
  split_ifs <;> constructor <;> omega

end Claims.NumKvSplits
