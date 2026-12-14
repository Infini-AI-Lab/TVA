import Claim
import TVA.Proof
import Proof.Meta

/-!
# The input values and the claim's reference at them

The claim's reference (`sRef`, `tol`, ...) is a function of the inputs' value functions `states`,
`dA`, `initst` (`Nat → Nat → Nat → F32`). The proof reads them off the initial memory (`vS`, `vD`,
`vI`: the element's `float32` value, which `Valid` says is present). This file also gives the
reference's definitions at one step (`sRef_succ`, `tol_succ`, `dRef_eq`) and what `vals` says
about the `_ok` side conditions.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- The `float32` value of element `j` of a buffer in memory `m` (`default` when absent). -/
def rdF (m : Mem) (b : Buf .f32) (j : Nat) : F32 := (m.read .f32 (b.ptr (j : Int)).addr).getD default

/-- `states[c, h, m]` in the initial memory. -/
def vS (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun c h k => rdF m d.states (statesIdx d c h k)

/-- `dA_cumsum[h, c, p]` in the initial memory. -/
def vD (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun h c p => rdF m d.dA (dAIdx d h c p)

/-- `initial_states[r, h, m]` in the initial memory. -/
def vI (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun r h k => rdF m d.initst (initstIdx d r h k)

theorem rdF_of_read {m : Mem} {b : Buf .f32} {j : Nat} {v : F32}
    (h : m.read .f32 (b.ptr (j : Int)).addr = some v) : rdF m b j = v := by
  unfold rdF; rw [h]; rfl

theorem toNat_sub1 (n : Nat) : Int.toNat ((n : ℤ) - 1) = n - 1 := by omega

theorem toNat_succ_sub1 (n : Nat) : Int.toNat (((n + 1 : ℕ) : ℤ) - 1) = n := by omega

section Ref
variable {d : Inst} {S D I : Nat → Nat → Nat → F32}

theorem dRef_eq (h c : Nat) :
    dRef d D h c = (D h c (d.chunk - 1)).toReal -
      (if hasSub d c then (D h c (offR d c - 1)).toReal else 0) := by
  simp only [dRef, toNat_sub1]

theorem sRef_succ (h m c : Nat) :
    sRef d S D I h m (c + 1) = Real.exp (dRef d D h c) *
      (if isReset d c then startV d I (eReq d c) h m else sRef d S D I h m c) + newV d S c h m := by
  simp only [sRef, toNat_succ_sub1]

theorem sRef_zero (h m : Nat) : sRef d S D I h m 0 = startV d I 0 h m := rfl

theorem tol_succ (h m c : Nat) :
    tol d S D I h m (c + 1) =
      eHat d D h c * tolIn d S D I h m c + errE d D h c * |xRef d S D I h m c| +
        rho d * (eHat d D h c * (|xRef d S D I h m c| + tolIn d S D I h m c) + |newV d S c h m|) +
        3 * 2 ^ (-150 : ℤ) := by
  simp only [tol, tolIn, toNat_succ_sub1]

theorem tol_zero (h m : Nat) : tol d S D I h m 0 = 0 := rfl

/-- The side conditions of the reference at slot `c` follow from `vals`. -/
theorem ok_of_vals (hV : vals d S D I) {h m : Nat} (hh : h < d.nheads) (hm : m < d.dim)
    (hn : 0 < d.nreq) {c : Nat} (hc : c ≤ d.nchunks) :
    sRef_ok d S D I h m c ∧ tol_ok d S D I h m c := by
  cases c with
  | zero =>
    refine ⟨?_, trivial⟩
    simp only [sRef_ok, startV_ok]
    exact fun hi => hV.1.1.2 hi 0 hn h hh m hm
  | succ c =>
    obtain ⟨⟨hdr, -⟩, hE, hX, hT, hNw, -⟩ := hV.2 h hh m hm c (by omega)
    simp only [sRef_ok, tol_ok, toNat_succ_sub1]
    exact ⟨⟨hdr, hX.1, hX.2, hNw⟩, hE, hT, hE.2, hX, hNw⟩

end Ref

/-! The reference at the values of the initial memory (reducible abbreviations of the claim's
definitions applied to `vS`, `vD`, `vI`). -/

noncomputable abbrev xRefI (init : Mem) (d : Inst) (h m c : Nat) : ℝ := xRef d (vS init d) (vD init d) (vI init d) h m c
noncomputable abbrev tolInI (init : Mem) (d : Inst) (h m c : Nat) : ℝ := tolIn d (vS init d) (vD init d) (vI init d) h m c
noncomputable abbrev dRefI (init : Mem) (d : Inst) (h c : Nat) : ℝ := dRef d (vD init d) h c
noncomputable abbrev dErrI (init : Mem) (d : Inst) (h c : Nat) : ℝ := dErr d (vD init d) h c
noncomputable abbrev newVI (init : Mem) (d : Inst) (c h m : Nat) : ℝ := newV d (vS init d) c h m
noncomputable abbrev startVI (init : Mem) (d : Inst) (r h m : Nat) : ℝ := startV d (vI init d) r h m

end Claims.SsdStatePassing
