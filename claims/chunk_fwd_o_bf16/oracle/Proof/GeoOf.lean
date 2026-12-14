import Proof.Consts
import TVA.Proof
import Proof.Facts
import Proof.Lanes
import Proof.Defs

/-!
# The program's scalars

`geoOf V i`: the scalars (`Geo`) program `i` of the grid computes in lines 108–121, from its
program ids and, on a variable-length launch, the tables. `geoOf_ok`: they are those of chunk
`itg` of the claim.
-/

open TVA
namespace Claims.ChunkFwdO

/-- The number of value blocks, `tl.cdiv(V, BV)`. -/
def nVB (d : Inst) : Nat := (d.V + d.bk - 1) / d.bk

/-- The number of chunk rows of the grid, `NT` or `cdiv(T, 64)`. -/
def nCh (d : Inst) : Nat := if d.varlen then d.NT else NTpad d

/-- Program `i`'s `program_id(0)`. -/
def pid0 (d : Inst) (i : Nat) : Nat := i % grid0 d

/-- Program `i`'s `program_id(1)`. -/
def pid1 (d : Inst) (i : Nat) : Nat := i / grid0 d % (d.B * d.HV)

/-- The sequence of chunk row `c` (variable length). -/
def seqOf {d : Inst} (V : Vv d) (c : Nat) : Nat := (V.seqAt c).toNat

/-- The scalars of program `i` (lines 108–121). -/
def geoOf {d : Inst} (V : Vv d) (i : Nat) : Geo :=
  if d.varlen then
    { iv := pid0 d i % nVB d, ih := pid1 d i % d.HV, itg := pid0 d i / nVB d,
      it := (V.chkAt (pid0 d i / nVB d)).toNat,
      bos := (V.cuAt (seqOf V (pid0 d i / nVB d))).toNat,
      Tn := (V.cuAt (seqOf V (pid0 d i / nVB d) + 1) - V.cuAt (seqOf V (pid0 d i / nVB d))).toNat }
  else
    { iv := pid0 d i % nVB d, ih := pid1 d i % d.HV,
      itg := pid1 d i / d.HV * NTpad d + pid0 d i / nVB d, it := pid0 d i / nVB d,
      bos := pid1 d i / d.HV * d.T, Tn := d.T }

/-- `nVB` in the form of the kernel's `tl.cdiv`. -/
theorem nVB_eq (d : Inst) (hb : 0 < d.bk) : nVB d = (d.V + (d.bk - 1)) / d.bk := by
  unfold nVB; congr 1; omega

/-- The grid's `x` is `nVB · nCh`. -/
theorem grid0_eq (d : Inst) : grid0 d = nVB d * nCh d := rfl

section Tab
variable {d : Inst} (V : Vv d)

/-- The tables' conditions of a variable-length launch (the generated `Assumes`), by part. -/
theorem Vv.tab0 (hv : d.varlen = true) : 0 ≤ V.cuAt 0 := (V.hA.tables hv).1.1.1.1.1

theorem Vv.tab_mono (hv : d.varlen = true) : ∀ i, i < d.N → V.cuAt i ≤ V.cuAt (i + 1) :=
  (V.hA.tables hv).1.1.1.1.2

theorem Vv.tab_top (hv : d.varlen = true) : V.cuAt d.N ≤ d.T := (V.hA.tables hv).1.1.1.2

theorem Vv.tab_rows (hv : d.varlen = true) {r : Nat} (hr : r < d.NT) :
    0 ≤ V.seqAt r ∧ V.seqAt r < d.N ∧ 0 ≤ V.chkAt r ∧
      V.chkAt r * 64 < V.cuAt ((V.seqAt r).toNat + 1) - V.cuAt (V.seqAt r).toNat := by
  obtain ⟨⟨⟨a, b⟩, c⟩, e⟩ := (V.hA.tables hv).1.1.2 r hr
  exact ⟨a, b, c, e⟩

theorem Vv.tab_uniq (hv : d.varlen = true) {r r' : Nat} (hr : r < d.NT) (hr' : r' < d.NT)
    (hne : r ≠ r') : ¬ (V.seqAt r = V.seqAt r' ∧ V.chkAt r = V.chkAt r') :=
  (V.hA.tables hv).1.2 r hr r' hr' hne

/-- The tables are nondecreasing up to `N`. -/
theorem cu_mono (hv : d.varlen = true) {a b : Nat} (hab : a ≤ b) (hb : b ≤ d.N) :
    V.cuAt a ≤ V.cuAt b := by
  induction b, hab using Nat.le_induction with
  | base => exact le_rfl
  | succ b hab ih => exact (ih (by omega)).trans (V.tab_mono hv b (by omega))

end Tab

/-- Quotient and remainder of `ib · Y + c`, `c < Y`. -/
theorem div_mod_chunk {ib c Y : Nat} (hc : c < Y) : (ib * Y + c) / Y = ib ∧ (ib * Y + c) % Y = c := by
  have hY : 0 < Y := by omega
  have h1 : (ib * Y + c) / Y = ib :=
    Nat.div_eq_of_lt_le (by nlinarith) (by nlinarith)
  refine ⟨h1, ?_⟩
  have := Nat.div_add_mod (ib * Y + c) Y
  rw [h1] at this
  nlinarith

/-- There is a value block. -/
theorem nVB_pos {d : Inst} (hd : d.ok) : 0 < nVB d := by
  have := bk_pos hd
  have := hd.V_pos
  unfold nVB
  exact Nat.div_pos (by omega) (bk_pos hd)

/-- A value block starts inside `V`. -/
theorem iv_bound {d : Inst} (hd : d.ok) {x : Nat} (hx : x < nVB d) : x * d.bk < d.V := by
  have hb := bk_pos hd
  have h1 : (x + 1) * d.bk ≤ nVB d * d.bk := Nat.mul_le_mul_right _ hx
  have h2 : nVB d * d.bk ≤ d.V + d.bk - 1 := Nat.div_mul_le_self _ _
  have h3 : (x + 1) * d.bk = x * d.bk + d.bk := by ring
  omega

/-- The scalars of a program are those of chunk `itg`. -/
theorem geoOf_ok {d : Inst} (hd : d.ok) (V : Vv d) {i : Nat}
    (hi : i < grid0 d * (d.B * d.HV)) : Geo.Ok V (geoOf V i) (geoOf V i).itg := by
  have hg0 : 0 < grid0 d * (d.B * d.HV) := lt_of_le_of_lt (Nat.zero_le _) hi
  have hgpos : 0 < grid0 d := by
    rcases Nat.eq_zero_or_pos (grid0 d) with h | h
    · rw [h] at hg0; simp at hg0
    · exact h
  have hp0 : pid0 d i < grid0 d := Nat.mod_lt _ hgpos
  have hBHV : 0 < d.B * d.HV := Nat.mul_pos hd.B_pos hd.HV_pos
  have hp1 : pid1 d i < d.B * d.HV := Nat.mod_lt _ hBHV
  have hX := nVB_pos hd
  have hc : pid0 d i / nVB d < nCh d := by
    have := hp0; rw [grid0_eq] at this
    exact (Nat.div_lt_iff_lt_mul hX).mpr (by rw [Nat.mul_comm]; exact this)
  have hiv : pid0 d i % nVB d < nVB d := Nat.mod_lt _ hX
  have hih : pid1 d i % d.HV < d.HV := Nat.mod_lt _ hd.HV_pos
  by_cases hv : d.varlen = true
  · have hcu0 := V.tab0 hv
    have hmono := V.tab_mono hv
    have hcuT := V.tab_top hv
    have hcNT : pid0 d i / nVB d < d.NT := by simpa [nCh, hv] using hc
    obtain ⟨hs0, hsN, hk0, hkl⟩ := V.tab_rows hv hcNT
    have hN := hd.N_lt hv
    have hB1 := hd.varlen_B hv
    have hm1 : V.cuAt (seqOf V (pid0 d i / nVB d)) ≤ V.cuAt (seqOf V (pid0 d i / nVB d) + 1) :=
      hmono _ (by unfold seqOf; omega)
    have hm2 : V.cuAt (seqOf V (pid0 d i / nVB d) + 1) ≤ V.cuAt d.N :=
      cu_mono V hv (by unfold seqOf; omega) le_rfl
    have hm0 : 0 ≤ V.cuAt (seqOf V (pid0 d i / nVB d)) := by
      have := cu_mono V hv (Nat.zero_le (seqOf V (pid0 d i / nVB d)))
        (by unfold seqOf; omega)
      exact hcu0.trans this
    have hTT := hd.T_le
    simp only [Vv.cuAt, Vv.seqAt, Vv.chkAt, Vv.rowLo, Vv.rowHi, seqOf] at *
    refine
      { r_lt := by simpa [nrows, geoOf, hv] using hcNT
        itg_eq := rfl
        lo_eq := ?_, hi_eq := ?_, start_lt := ?_, ih_lt := by simpa [geoOf, hv] using hih,
        iv_lt := ?_, end_le := ?_ }
    · simp only [rowLo, geoOf, Geo.lo, hv, ↓reduceIte, seqOf, BT, Vv.cuAt, Vv.seqAt, Vv.chkAt]
      omega
    · simp only [rowHi, geoOf, Geo.lo, hv, ↓reduceIte, rowLo, seqOf, BT, Vv.cuAt, Vv.seqAt, Vv.chkAt] at *
      omega
    · simp only [geoOf, hv, ↓reduceIte, seqOf, BT, Vv.cuAt, Vv.seqAt, Vv.chkAt] at *
      omega
    · simp only [geoOf, hv, ↓reduceIte]; exact iv_bound hd hiv
    · simp only [geoOf, hv, ↓reduceIte, seqOf, Vv.cuAt, Vv.seqAt, Vv.chkAt] at *
      rw [hB1]; omega
  · have hvf : d.varlen = false := by simpa using hv
    have hcN : pid0 d i / nVB d < NTpad d := by simpa [nCh, hvf] using hc
    have hib : pid1 d i / d.HV < d.B := (Nat.div_lt_iff_lt_mul hd.HV_pos).mpr hp1
    obtain ⟨hdv, hmd⟩ := div_mod_chunk (ib := pid1 d i / d.HV) hcN
    have hT : d.T < 2 ^ 31 := hd.T_int32
    refine
      { r_lt := ?_, itg_eq := rfl, lo_eq := ?_, hi_eq := ?_, start_lt := ?_,
        ih_lt := by simpa [geoOf, hvf] using hih, iv_lt := ?_, end_le := ?_ }
    · simp only [geoOf, hvf, nrows]
      simp only [Bool.false_eq_true, ↓reduceIte]
      simp only [NTpad] at hcN ⊢
      have h1 := Nat.mul_le_mul_right ((d.T + 64 - 1) / 64) (Nat.succ_le_of_lt hib)
      rw [Nat.succ_mul] at h1
      omega
    · simp only [rowLo, geoOf, Geo.lo, hvf, Bool.false_eq_true, ↓reduceIte, hdv, hmd]
    · simp only [rowHi, rowLo, geoOf, Geo.lo, hvf, Bool.false_eq_true, ↓reduceIte, hdv, hmd]
    · simp only [geoOf, hvf, Bool.false_eq_true, ↓reduceIte, NTpad, BT] at *
      omega
    · simp only [geoOf, hvf, Bool.false_eq_true, ↓reduceIte]; exact iv_bound hd hiv
    · simp only [geoOf, hvf, Bool.false_eq_true, ↓reduceIte]
      nlinarith

end Claims.ChunkFwdO
