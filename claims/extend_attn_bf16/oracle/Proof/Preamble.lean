import Proof.Spec
import Proof.Lanes

/-!
# The scalar steps before the loops

The helper lemmas of the scalar steps the kernel takes before the loops: it loads `qo_indptr` and
`kv_indptr`, returns early for a block beyond the request, and otherwise loads the custom-mask data.
`Proof.Safe` walks them on the translation (`ScOk` the scalars, `CmOk` the mask data).
-/

namespace Claims.ExtendAttn

open TVA

section
variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem} {dt : DType}

/-- A base pointer plus an index with integer value `n` is the pointer at offset `n`. -/
theorem pre_ptr1 (b : Buf dt) {sg : Bool} {w : Nat} {x : IntV sg w} {n : Nat} (hx : x.toInt = n) :
    (b.ptr 0 + x) = b.ptr (n : Int) := by
  show (b.ptr 0).offset x.toInt = _
  rw [hx, Buf.ptr_offset]; simp

/-- A base pointer plus two indices with integer values `n` and `n'` is the pointer at offset `n + n'`. -/
theorem pre_ptr2 (b : Buf dt) {sg : Bool} {w : Nat} {x : IntV sg w} {n : Nat} (hx : x.toInt = n)
    {sg' : Bool} {w' : Nat} {y : IntV sg' w'} {n' : Nat} (hy : y.toInt = n') :
    (b.ptr 0 + x + y) = b.ptr ((n + n' : Nat) : Int) := by
  rw [pre_ptr1 b hx]
  show (b.ptr (n : Int)).offset y.toInt = _
  rw [hy, Buf.ptr_offset]; push_cast; rfl

/-- A one-element load at an in-bounds index of a valid readable buffer is safe if the continuation is safe for the value read. -/
theorem pre_load1 (b : Buf dt) {sg : Bool} {w : Nat} {x : IntV sg w} {n : Nat} (hx : x.toInt = n)
    (hn : n < b.len) (hv : b.Valid m) (hR : b.bytes ⊆ R) {k : dt.Val → Prog α}
    (hk : ∀ v, m.read dt (b.ptr (n : Int)).addr = some v → Safe E R W Q m (k v)) :
    Safe E R W Q m (tl.load1 (b.ptr 0 + x) >>= k) := by
  rw [pre_ptr1 b hx]
  exact safe_load1_buf b hn hv ((b.span_sub hn).trans hR) hk

/-- A one-element load at the sum of two in-bounds indices of a valid readable buffer is safe if the continuation is safe for the value read. -/
theorem pre_load1' (b : Buf dt) {sg : Bool} {w : Nat} {x : IntV sg w} {n : Nat} (hx : x.toInt = n)
    {sg' : Bool} {w' : Nat} {y : IntV sg' w'} {n' : Nat} (hy : y.toInt = n')
    (hn : n + n' < b.len) (hv : b.Valid m) (hR : b.bytes ⊆ R) {k : dt.Val → Prog α}
    (hk : ∀ v, m.read dt (b.ptr ((n + n' : Nat) : Int)).addr = some v → Safe E R W Q m (k v)) :
    Safe E R W Q m (tl.load1 (b.ptr 0 + x + y) >>= k) := by
  rw [pre_ptr2 b hx hy]
  exact safe_load1_buf b hn hv ((b.span_sub hn).trans hR) hk
end

/-- The query/output buffer lies in the readable region. -/
theorem rf_qo (d : Inst) : d.qo.bytes ⊆ Rf d := by
  intro x hx; simp only [Rf]; simp [hx]
/-- The key/value pointer buffer lies in the readable region. -/
theorem rf_kvp (d : Inst) : d.kvp.bytes ⊆ Rf d := by
  intro x hx; simp only [Rf]; simp [hx]

/-- A scalar load of `qo_indptr` at pointer `p = b.ptr n`: the rest runs with the loaded value. Generic in
`qo32` (case split inside); instantiate at `d.cm`. -/
theorem pre_safe_loadQo {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
    (qo32 : Bool) {b : Buf (qoD qo32)} {p : Ptr (qoD qo32)} {n : Nat} (hp : p = b.ptr (n : Int))
    (hn : n < b.len) (hv : b.Valid m) (hR : b.bytes ⊆ R) {k : QI qo32 → Prog α}
    (hk : ∀ v : QI qo32,
      (m.read (qoD qo32) (b.ptr (n : Int)).addr).map (qoInt qo32) = some v.toInt →
      Safe E R W Q m (k v)) :
    Safe E R W Q m (loadQo qo32 p >>= k) := by
  subst hp
  cases qo32 <;> simp only [loadQo] <;>
    exact safe_load1_buf b hn hv ((b.span_sub hn).trans hR) (fun v hv' => hk v (by rw [hv']; rfl))

/-- Signed subtraction of `b` with `0 <= b <= a` does not wrap: its integer value is the difference. -/
theorem pre_sub {w : Nat} {a b : IntV true w} (h0 : 0 ≤ b.toInt) (h : b.toInt ≤ a.toInt) :
    (a - b).toInt = a.toInt - b.toInt := by
  have ha := (IntV.sfits_toInt a).2
  have hp : (0 : Int) < 2 ^ (w - 1) := by positivity
  exact IntV.toInt_sub rfl rfl ⟨by linarith, by linarith⟩

/-- A natural number below 2^31 converts to a 32-bit integer of the same value. -/
theorem pre_toInt_i32 {n : Nat} (h : n < 2 ^ 31) : (IntV.ofNat n : I32).toInt = n :=
  IntV.toInt_ofNat (by simpa using h)

/-- A signed `≤` of integers that holds is a true `IntV.le`. -/
theorem le_true_of {w : Nat} {a b : IntV true w} (h : a.toInt ≤ b.toInt) : IntV.le a b = true := by
  rw [IntV.le_eq]; exact decide_eq_true h

/-- A signed `≤` that fails is a false `IntV.le`. -/
theorem le_false_of {w : Nat} {a b : IntV true w} (h : b.toInt < a.toInt) : IntV.le a b = false := by
  rw [IntV.le_eq]; exact decide_eq_false (not_le.mpr h)

end Claims.ExtendAttn
