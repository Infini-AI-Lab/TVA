import Proof.Pad

/-!
# `slot_mappings_i64`: arithmetic of the context-parallel local position

The facts the walk of the loop body `gen_..._L121` uses about `cpPos` and `cpLocal`, and that
`//` and `%` by a positive divisor are defined.
-/

namespace Claims.SlotMappings

open TVA

/-! ## Positive divisors -/

theorem bits_ne_of_pos' {w : Nat} {b : IntV true w} (hb : 0 < b.toInt) :
    b.bits ≠ 0 ∧ b.bits ≠ -1 := by
  simp only [IntV.toInt, ite_true] at hb
  refine ⟨fun h => by rw [h] at hb; simp at hb, fun h => ?_⟩
  rw [h, show (-1 : BitVec w) = BitVec.allOnes w from BitVec.neg_one_eq_allOnes,
    BitVec.toInt_allOnes] at hb
  split_ifs at hb <;> omega

/-- `a // b` by a positive `b` is defined, whatever `a`. -/
theorem div?_some {w : Nat} (a : IntV true w) {b : IntV true w} (hb : 0 < b.toInt) :
    ∃ q, a.div? b = some q := by
  obtain ⟨h0, h1⟩ := bits_ne_of_pos' hb
  exact ⟨⟨a.bits.sdiv b.bits⟩, by simp only [IntV.div?, h0, h1, and_false, ↓reduceIte]⟩

/-- `a % b` by a positive `b` is defined, whatever `a`. -/
theorem rem?_some {w : Nat} (a : IntV true w) {b : IntV true w} (hb : 0 < b.toInt) :
    ∃ q, a.rem? b = some q := by
  obtain ⟨h0, h1⟩ := bits_ne_of_pos' hb
  exact ⟨⟨a.bits.srem b.bits⟩, by simp only [IntV.rem?, h0, h1, and_false, ↓reduceIte]⟩


/-- The local position of a nonnegative position is nonnegative and at most the position. -/
theorem cpPos_range (d : Inst) (g : Nat) (hB : 1 ≤ d.bsz g) (hC : 1 ≤ d.CP_SIZE)
    (hI : 1 ≤ d.CP_INTERLEAVE) {p : Int} (hp : 0 ≤ p) : 0 ≤ cpPos d g p ∧ cpPos d g p ≤ p := by
  unfold cpPos
  split_ifs with h
  · exact ⟨hp, le_refl _⟩
  · set B : Int := (d.bsz g : Int)
    set C : Int := (d.CP_SIZE : Int)
    set I : Int := (d.CP_INTERLEAVE : Int)
    have hB' : (1 : Int) ≤ B := by simp only [B]; exact_mod_cast hB
    have hC' : (1 : Int) ≤ C := by simp only [C]; exact_mod_cast hC
    have hI' : (1 : Int) ≤ I := by simp only [I]; exact_mod_cast hI
    have hV : ((d.bsz g * d.CP_SIZE : Nat) : Int) = B * C := by push_cast; rfl
    have hIC : ((d.CP_INTERLEAVE * d.CP_SIZE : Nat) : Int) = I * C := by push_cast; rfl
    rw [hV, hIC]
    have hBC : 0 < B * C := by positivity
    have hIC0 : 0 < I * C := by positivity
    have e1 := Int.ediv_mul_add_emod p (B * C)
    have q1 : 0 ≤ p / (B * C) := Int.ediv_nonneg hp hBC.le
    have m1 : 0 ≤ p % (B * C) := Int.emod_nonneg _ hBC.ne'
    set r := p % (B * C)
    have e2 := Int.ediv_mul_add_emod r (I * C)
    have q2 : 0 ≤ r / (I * C) := Int.ediv_nonneg m1 hIC0.le
    have m2 : 0 ≤ r % (I * C) := Int.emod_nonneg _ hIC0.ne'
    have hmod : r % I = r % (I * C) % I := (Int.emod_emod_of_dvd r (Dvd.intro C rfl)).symm
    have m3 : 0 ≤ r % I := Int.emod_nonneg _ (by omega)
    have m4 : r % (I * C) % I ≤ r % (I * C) := by
      have := Int.ediv_mul_add_emod (r % (I * C)) I
      have := Int.ediv_nonneg m2 (show (0 : Int) ≤ I by omega)
      nlinarith
    have h1 : p / (B * C) * B ≤ p / (B * C) * (B * C) := by
      apply mul_le_mul_of_nonneg_left _ q1; nlinarith
    have h2 : r / (I * C) * I ≤ r / (I * C) * (I * C) := by
      apply mul_le_mul_of_nonneg_left _ q2; nlinarith
    refine ⟨by positivity, ?_⟩
    rw [hmod]
    nlinarith

/-- `cpLocal` without context parallelism or for an unsharded group. -/
theorem cpLocal_of (d : Inst) (g : Nat) (p : Int) (h : d.CP_SIZE = 1 ∨ d.sh g ≠ 1) :
    cpLocal d g p := Or.inl h

/-- Without context parallelism the local position is the position. -/
theorem cpPos_one (d : Inst) (g : Nat) (p : Int) (h : d.CP_SIZE = 1) : cpPos d g p = p := by
  simp only [cpPos, h, true_or, ite_true]

/-- The generated `slot` where the token has a slot. -/
theorem slotV_pos {d : Inst} {m : Mem} {g b t : Nat} (h : hasSlotV d m g b t) :
    slotV d m g b t = (btF d m g (Int.toNat (idx d m b)) (Int.toNat (cpPos d g (pos d m t) / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) +
      cpPos d g (pos d m t) % (d.bsz g : ℤ) := by
  unfold slotV slot
  exact ite_eq_left h

/-- The generated `slot` where the token has none. -/
theorem slotV_neg {d : Inst} {m : Mem} {g b t : Nat} (h : ¬ hasSlotV d m g b t) :
    slotV d m g b t = -1 := by
  unfold slotV slot
  exact ite_eq_right h


/-! ## Accessors of the generated `Pre` -/

theorem pre_idx_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.idx_mapping.Valid init := by
  unfold Pre at hpre; exact hpre.1
theorem pre_qsl_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.query_start_loc.Valid init := by
  unfold Pre at hpre; exact hpre.2.1
theorem pre_pos_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.positions.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.1
theorem pre_ptrs_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.block_table_ptrs.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.1
theorem pre_strides_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.block_table_strides.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.1
theorem pre_sizes_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.block_sizes.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.1
theorem pre_en_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.slot_mapping_enabled.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.1
theorem pre_sh_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.dcp_sharded.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.2.1
theorem pre_out_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.slot_mappings.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.2.2.1
theorem pre_bt_valid {d : Inst} {init : Mem} (hpre : Pre d init) {g : Nat} (hg : g < d.G) :
    (d.bt g).Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.2.2.2.1 g hg
theorem pre_ptr_read {d : Inst} {init : Mem} (hpre : Pre d init) {g : Nat} (hg : g < d.G) :
    init.read .u64 (d.block_table_ptrs.ptr (g : Int)).addr = some (IntV.ofInt (d.bt g).base) := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.2.2.2.2.1 g hg

/-- A real request's row offset `idx * stride` is nonnegative and below the table's length, which
is at most `2^62`. -/
theorem row_fits {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {g : Nat} (hg : g < d.G)
    {b : Nat} (hb : b < d.R) (hidx : 0 ≤ idx d init b) (hlt : qsl d init b < qsl d init (b + 1)) :
    0 ≤ idx d init b * (d.bstride g : Int) ∧
      idx d init b * (d.bstride g : Int) < ((d.bt g).len : Int) ∧
      ((d.bt g).len : Int) ≤ 2 ^ 62 := by
  obtain ⟨hr, hc⟩ := row_ok' hpre hb hg hidx hlt
  have hf := hd.bt_fits g (Int.toNat (idx d init b)) 0 hg (by omega) hc
  simp only [btIdx, add_zero] at hf
  obtain ⟨hb0, hb1, -, -⟩ := pre_bt_valid hpre hg
  simp only [DType.bytes] at hb1
  have e : ((Int.toNat (idx d init b) : Nat) : Int) = idx d init b := Int.toNat_of_nonneg hidx
  have hf' : ((Int.toNat (idx d init b) * d.bstride g : Nat) : Int) < (d.bt g).len := by exact_mod_cast hf
  push_cast at hf'
  rw [e] at hf'
  refine ⟨mul_nonneg hidx (by positivity), hf', ?_⟩
  push_cast at hb1
  omega

end Claims.SlotMappings
