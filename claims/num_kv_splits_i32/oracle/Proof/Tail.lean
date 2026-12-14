import Proof.Loads

/-!
# Value facts and proof rules for the walk

None of this restates the program. The value facts (`w_two`, `ofNat_val`, `K_cast_val`,
`group_val`) are about integers; the rules (`safe_cdiv_s`, `PS`, `ps_bind`, `ite_pure`) say how a
step of the walk over the generated code is justified; `load_a`, `load_b`, `load_in`, `load_sub`
turn the two loads' hypotheses into the facts `max_val` and `min_val` use.
-/

namespace Claims.NumKvSplits

open TVA

variable {α : Type} {E : Env} {R W : Set Int} {Q : α → Mem → Prop} {m : Mem}

/-- The lengths' width is at least `2`. -/
theorem w_two {d : Inst} (hd : d.ok) : 2 ≤ wOf d.dL := by have := w_ge hd.dL_dtype; omega

/-- An `int32` argument below `2^31` has its value. -/
theorem ofNat_val {n : Nat} (h : n < 2 ^ 31) : (IntV.ofNat n : I32).toInt = n :=
  IntV.I32.toInt_ofNat h

/-- `max_kv_splits` promoted to the lengths' width. -/
theorem K_cast_val {d : Inst} (hd : d.ok) :
    (IntV.cast (IntV.ofNat d.K : I32) : IntV true (wOf d.dL)).toInt = d.K := by
  rw [IntV.toInt_cast _ (w_ge hd.dL_dtype), ofNat_val (by have := hd.k_le; omega)]

/-- `num_head // num_kv_head` as an `int32` and the condition of line 90. -/
theorem group_val {d : Inst} (hd : d.ok) {g : I32}
    (hg : (IntV.ofNat d.H : I32).div? (IntV.ofNat d.Hkv) = some g) :
    g.toInt = (d.H : ℤ) / d.Hkv := by
  have hH : d.H < 2 ^ 31 := by
    have := hd.grid_le
    have h1 : d.H ≤ d.S * d.G * d.H :=
      Nat.le_mul_of_pos_left _ (Nat.mul_pos hd.s_pos hd.g_pos)
    omega
  have hHkv : d.Hkv < 2 ^ 31 := by have := hd.hkv_le; omega
  rw [IntV.toInt_of_div? hg (by rw [ofNat_val hH]; positivity)
    (by rw [ofNat_val hHkv]; exact_mod_cast hd.hkv_pos), ofNat_val hH, ofNat_val hHkv]


/-- A monadic `if` of two `pure`s is one `pure`. -/
theorem ite_pure {β : Type} (c : Prop) [Decidable c] (a b : β) :
    (if c then (pure a : Prog β) else pure b) = pure (if c then a else b) := by
  split_ifs <;> rfl

/-- **`tl.cdiv` of two scalars**, as `tl.cdiv`'s body `(x + (y - 1)) // y` writes it: for
`0 ≤ x`, `0 < y`, `x + y - 1 < 2^(w-1)` the quotient is `cdivZ x y`. -/
theorem safe_cdiv_s {w : Nat} (hw : 2 ≤ w) {a b : IntV true w} {k : Tensor [] (IntV true w) → Prog α}
    (h : 0 ≤ a.toInt ∧ 0 < b.toInt ∧ a.toInt + b.toInt - 1 < 2 ^ (w - 1))
    (hk : ∀ r : Tensor [] (IntV true w), r.item.toInt = cdivZ a.toInt b.toInt →
      Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.idiv (Tensor.scalar (a + (b - IntV.ofInt 1))) (Tensor.scalar b) >>= k) :=
  safe_cdiv (x := Tensor.scalar a) (y := Tensor.scalar b) hw (fun _ => h)
    fun r hr => hk r (hr ())

/-- **A program with a value that is safe for every continuation**: `p` followed by any `k` is
safe once `k` is safe at every value satisfying `P`. A rule for walking over a `p` the goal
already contains (as a bind's first part). -/
def PS (E : Env) (R : Set Int) (m : Mem) {β : Type} (p : Prog β) (P : β → Prop) : Prop :=
  ∀ {α : Type} {W : Set Int} {Q : α → Mem → Prop} {k : β → Prog α},
    (∀ x, P x → Safe E R W Q m (k x)) → Safe E R W Q m (p >>= k)

theorem ps_bind {β : Type} {p : Prog β} {P : β → Prop} (h : PS E R m p P) {k : β → Prog α}
    (hk : ∀ x, P x → Safe E R W Q m (k x)) : Safe E R W Q m (p >>= k) := h hk

theorem load_a {d : Inst} (hd : d.ok) {m : Mem} {v : Tensor [d.MAX - 0] d.dL.Val}
    (h : ∀ i : Idx [d.MAX - 0], decide (i.1.val < d.S) = true →
      m.read d.dL (d.seq.ptr (i.1.val : ℤ)).addr = some (v.get i)) :
    ∀ i : Idx [d.MAX - 0], i.1.val < d.S → m.read d.dL (d.seq.ptr (i.1.val : ℤ)).addr = some (v.get i) :=
  fun i hi => h i (by simpa using hi)

theorem load_b {d : Inst} (hd : d.ok) {w : Tensor [d.MAX - 0] d.dL.Val} {o : d.dL.Val}
    {v : Tensor [d.MAX - 0] d.dL.Val} (hw : ∀ i, w.get i = o)
    (h : ∀ i : Idx [d.MAX - 0], decide (i.1.val < d.S) = false →
      ∀ o', some w = some o' → v.get i = o'.get i) :
    ∀ i : Idx [d.MAX - 0], d.S ≤ i.1.val → v.get i = o :=
  fun i hi => by rw [h i (by simpa using hi) w rfl, hw]

theorem load_in {d : Inst} (hd : d.ok) {i : Idx [d.MAX - 0]} (hi : decide (i.1.val < d.S) = true) :
    i.1.val < d.seq.len := by
  simp only [decide_eq_true_eq] at hi
  exact lt_of_lt_of_le hi (seq_len' hd)

theorem load_sub {d : Inst} (hd : d.ok) :
    d.seq.elems (Buf.img (fun i : Idx [d.MAX - 0] => i.1.val) (fun i => decide (i.1.val < d.S))) ⊆
      Rd d := by
  rintro x ⟨j, ⟨i, hi, rfl⟩, hx⟩
  simp only [decide_eq_true_eq] at hi
  exact ⟨i.1.val, mem_seqElems hi, hx⟩

end Claims.NumKvSplits
