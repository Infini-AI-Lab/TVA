import Proof.Cfg
import TVA.Proof
import Proof.Tail

/-!
# Lines 91–98: the program's head, chunk and sequence

`cast_pid`, `safe_load_conv64`, `safe_load_conv32`: a program id keeps its value when converted to
`int64`, and a table entry loaded and converted (lines 94–96, from `chunk_indices` and
`cu_seqlens`) is the entry's value.
-/

namespace Claims.RecomputeWU

open TVA

variable {E : Env} {R W : Set Int} {Q : Unit → Mem → Prop} {m : Mem}

/-- A program id below `2^31`, converted to `int64`, keeps its value. -/
theorem cast_pid (c : Nat) (hc : c < 2 ^ 31) :
    (IntV.cast (IntV.ofNat c : I32) : I64).toInt = c := by
  rw [IntV.toInt_cast_of_sfits _ (by norm_num) (by
    rw [IntV.I32.toInt_ofNat hc]; exact IntV.I64.sfits_of_nonneg (by positivity) (by
      have : (c : Int) < 2 ^ 31 := by exact_mod_cast hc
      linarith))]
  exact IntV.I32.toInt_ofNat hc

/-- **A scalar table entry loaded and converted to `int64`** (`tl.load1`, then the pure `idxToI64`):
the rest sees the entry's value. -/
theorem safe_load_conv64 {d : Inst} {init : Mem} (hag : Ag d init m) {sD : DType}
    (hsD : sD = .i32 ∨ sD = .i64) (b : Buf sD) {Sx : Set Nat} (hbR : b.elems Sx ⊆ Rall d)
    (hv : b.Valid init) {j : Nat} (hj : j < b.len) (hjS : j ∈ Sx) {x : Int} (hx : idxAt b init j = some x) {ptr : Ptr sD}
    (hp : ptr = b.ptr (j : Int)) {k : sD.Val → Prog Unit}
    (hk : ∀ r : sD.Val, (idxToI64 sD r).toInt = x → Safe E (Rall d) W Q m (k r)) :
    Safe E (Rall d) W Q m (tl.load1 ptr >>= k) := by
  subst hp
  have hspan : Mem.span sD (b.ptr (j : Int)).addr ⊆ Rall d :=
    fun y hy => hbR (b.span_sub_elems hjS hy)
  unfold idxAt at hx
  rw [← read_ag hag b hbR hjS] at hx
  rcases hsD with rfl | rfl
  · refine safe_load1_buf b hj (valid_ag hag hv) hspan fun v hrd => ?_
    rw [hrd] at hx
    have hxv : v.toInt = x := Option.some.inj hx
    refine hk v ?_
    show (IntV.cast v : I64).toInt = x
    rw [IntV.toInt_cast_of_sfits _ (by norm_num) (by
      have := IntV.sfits_toInt v
      simp only [IntV.SFits] at this ⊢; omega), hxv]
  · refine safe_load1_buf b hj (valid_ag hag hv) hspan fun v hrd => ?_
    rw [hrd] at hx
    exact hk v (Option.some.inj hx)

/-- The same converted to `int32` (`idxToI32`), for an entry that fits. -/
theorem safe_load_conv32 {d : Inst} {init : Mem} (hag : Ag d init m) {sD : DType}
    (hsD : sD = .i32 ∨ sD = .i64) (b : Buf sD) {Sx : Set Nat} (hbR : b.elems Sx ⊆ Rall d)
    (hv : b.Valid init) {j : Nat} (hj : j < b.len) (hjS : j ∈ Sx) {x : Int} (hx : idxAt b init j = some x)
    (hfit : IntV.SFits 32 x) {ptr : Ptr sD}
    (hp : ptr = b.ptr (j : Int)) {k : sD.Val → Prog Unit}
    (hk : ∀ r : sD.Val, (idxToI32 sD r).toInt = x → Safe E (Rall d) W Q m (k r)) :
    Safe E (Rall d) W Q m (tl.load1 ptr >>= k) := by
  subst hp
  have hspan : Mem.span sD (b.ptr (j : Int)).addr ⊆ Rall d :=
    fun y hy => hbR (b.span_sub_elems hjS hy)
  unfold idxAt at hx
  rw [← read_ag hag b hbR hjS] at hx
  rcases hsD with rfl | rfl
  · refine safe_load1_buf b hj (valid_ag hag hv) hspan fun v hrd => ?_
    rw [hrd] at hx
    exact hk v (Option.some.inj hx)
  · refine safe_load1_buf b hj (valid_ag hag hv) hspan fun v hrd => ?_
    rw [hrd] at hx
    have hxv : v.toInt = x := Option.some.inj hx
    refine hk v ?_
    show (IntV.cast v : I32).toInt = x
    rw [IntV.toInt_cast_of_sfits _ (by norm_num) (by rw [hxv]; exact hfit), hxv]


end Claims.RecomputeWU
