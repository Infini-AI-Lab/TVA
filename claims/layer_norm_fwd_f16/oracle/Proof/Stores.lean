import Proof.Defs

/-!
# The two scalar stores (lines 83–84)

`mean[t]` and `rstd[t]` are stored with `tl.store1`; the inputs stay as they were
(`MemOk.store1`), and the pointer `Mean + row` is element `t`.
-/

namespace Claims.LayerNormFwdF16

open TVA

variable {d : Inst}

/-- A store that stays outside the inputs leaves the inputs as they were. -/
theorem MemOk.store1 {init m m1 : Mem} (hm : MemOk d init m) {dy : DType} {a : Int} {v : dy.Val}
    (hread : m1.read dy a = some v) (hframe : ∀ x, x ∉ Mem.span dy a → m1 x = m x)
    (hdis : Disjoint (Mem.span dy a) (inBytes d)) : MemOk d init m1 := by
  refine ⟨fun z hz => ?_, fun z hz => ?_⟩
  · have : z ∉ Mem.span dy a := fun hs => Set.disjoint_left.mp hdis hs hz
    rw [hframe z this, hm.1 z hz]
  · by_cases hs : z ∈ Mem.span dy a
    · exact Mem.present_of_read hread z hs
    · rw [hframe z hs]; exact hm.2 z hz

end Claims.LayerNormFwdF16
