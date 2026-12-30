import Proof.Defs

/-!
# The kernel's integer arithmetic, lane by lane

The program ids, the `tl.arange` vectors and the pointer tiles of lines 51–66, each lane's value
as a natural number: no `int32` operation wraps on an enabled lane (`Inst.ok`'s `x_wrap` bounds
the row offsets `m * SX` of the rows `m < M`). A disabled lane (a row `m ≥ M`) is never read.
-/

namespace Claims.WoAPartial

open TVA

/-- An `int32` constant of a natural number below `2^31` has that value. -/
theorem ofNat_toInt {n : Nat} (h : n < 2 ^ 31) : ((IntV.ofNat n : I32)).toInt = (n : Int) :=
  IntV.I32.toInt_ofNat h

/-- An `int32` literal `IntV.ofInt n` of a small natural number has that value. -/
theorem ofInt_toInt {n : Nat} (h : n < 2 ^ 31) : ((IntV.ofInt (n : Int) : I32)).toInt = (n : Int) :=
  IntV.I32.toInt_ofInt ⟨by omega, by omega⟩

/-- `tl.program_id` of an axis whose id is below `2^31`. -/
theorem pid_toInt (c : Ctx) (a : Fin 3) (h : c.pid a < 2 ^ 31) :
    (tl.program_id c a).toInt = (c.pid a : Int) := ofNat_toInt h

/-- Lane `r` of `tl.arange(0, 16)`. -/
theorem arange16 (r : Fin 16) : ((tl.arange 0 16).get1 r).toInt = (r.val : Int) :=
  IntV.I32.toInt_tl_arange (n := 16) (by norm_num) r

/-- Lane `j` of `c + tl.arange(0, n)` for a scalar `c` of value `a` with `a + n ≤ 2^31`. -/
theorem sadd_arange {n : Nat} {c : I32} {a : Nat} (hc : c.toInt = a) (h : a + n ≤ 2 ^ 31)
    (j : Fin n) : ((bc c + tl.arange 0 n : Tensor [n] I32).get1 j).toInt = ((a + j.val : Nat) : Int) :=
  IntV.I32.toInt_sadd_arange (n := n) hc h j

/-- `pid * B` of a program id `a` with `a * B < 2^31`. -/
theorem pid_mul {p : I32} {a B : Nat} (hp : p.toInt = a) (hB : B < 2 ^ 31) (h : a * B < 2 ^ 31) :
    (p * (IntV.ofInt (B : Int) : I32)).toInt = ((a * B : Nat) : Int) :=
  IntV.I32.mul_nat hp (ofInt_toInt hB) h

/-- The trip's induction variable `IntV.ofInt (0 + t·1)` has value `t`. -/
theorem trip_toInt {t : Nat} (ht : t < 4) :
    ((IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofInt 1 : I32).toInt) : I32)).toInt
      = (t : Int) := by
  have h0 : ((IntV.ofInt 0 : I32)).toInt = 0 := by decide
  have h1 : ((IntV.ofInt 1 : I32)).toInt = 1 := by decide
  rw [h0, h1]
  have : (0 : Int) + (t : Int) * 1 = ((t : Nat) : Int) := by ring
  rw [this]
  exact ofInt_toInt (by omega)

/-- **The `x` pointer tile of line 59, lane `(r, q)`**, on a row `r < M`: element
`x[r, g, 512·s + 128·t + q]`. -/
theorem xptr_get {d : Inst} (hd : d.ok) {g s t : Nat} {grp it : I32} {kk : Tensor [128] I32}
    (hg : grp.toInt = (g : Int)) (hg2 : g < 2)
    (hk : ∀ q : Fin 128, (kk.get1 q).toInt = ((512 * s + q.val : Nat) : Int)) (hs : s < 8)
    (hit : it.toInt = (t : Int)) (ht : t < 4) (r : Fin 16) (q : Fin 128) (hr : r.val < d.M) :
    (Tensor.bcastCols ((d.x.ptr 0 + ((Tensor.unsqueeze1 (tl.arange 0 16)) *
        (bc (IntV.ofNat d.SX : I32) : Tensor [16, 1] I32))) +
        (bc (grp * (IntV.ofInt 4096 : I32)) : Tensor [16, 1] I32)) 128 +
      Tensor.bcastRows (Tensor.unsqueeze0 (kk + (bc (it * (IntV.ofInt 128 : I32)) : Tensor [128] I32))) 16).get
        (r, q, ()) = d.x.ptr (xIdx d r g (512 * s + (128 * t + q.val)) : Int) := by
  have hSX : d.SX < 2 ^ 31 := hd.translated.1
  have hwrap := hd.x_wrap
  have hM := hd.M_range
  have hrSX : r.val * d.SX + 8192 ≤ 2 ^ 31 := by
    have h1 : r.val ≤ d.M - 1 := by omega
    have h2 : r.val * d.SX ≤ (d.M - 1) * d.SX := Nat.mul_le_mul_right _ h1
    have h3 : (((d.M - 1) * d.SX : Nat) : Int) = ((d.M : Int) - 1) * (d.SX : Int) := by
      push_cast [Nat.cast_sub (by omega : 1 ≤ d.M)]; ring
    have h4 : ((d.M - 1) * d.SX : Nat) + 8192 ≤ 2 ^ 31 := by
      have : (((d.M - 1) * d.SX : Nat) : Int) + 8192 ≤ ((2 ^ 31 : Nat) : Int) := by
        rw [h3]; exact hwrap
      exact_mod_cast this
    omega
  have e1 : ((tl.arange 0 16).get1 r * (IntV.ofNat d.SX : I32)).toInt = ((r.val * d.SX : Nat) : Int) :=
    IntV.I32.mul_nat (arange16 r) (ofNat_toInt hSX) (by omega)
  have e2 : (grp * (IntV.ofInt 4096 : I32)).toInt = ((g * 4096 : Nat) : Int) :=
    pid_mul (B := 4096) hg (by norm_num) (by omega)
  have e3 : (kk.get1 q + it * (IntV.ofInt 128 : I32)).toInt = ((512 * s + q.val + t * 128 : Nat) : Int) :=
    IntV.I32.add_nat (hk q) (pid_mul (B := 128) hit (by norm_num) (by omega)) (by omega)
  show (((d.x.ptr 0).offset ((tl.arange 0 16).get1 r * (IntV.ofNat d.SX : I32)).toInt).offset
      (grp * (IntV.ofInt 4096 : I32)).toInt).offset (kk.get1 q + it * (IntV.ofInt 128 : I32)).toInt = _
  rw [e1, e2, e3, Buf.ptr_offset, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  unfold xIdx
  push_cast
  ring

/-- **The row mask `m[:, None] < M` of lines 59 and 66, lane `(r, q)`**: `r < M`. -/
theorem xmask_get {d : Inst} (hd : d.ok) {n : Nat} (r : Fin 16) (q : Fin n) :
    (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 (tl.arange 0 16))
      (bc (IntV.ofNat d.M : I32) : Tensor [16, 1] I32)) n).get (r, q, ()) = decide (r.val < d.M) := by
  have hM : d.M < 2 ^ 31 := hd.translated.2
  show IntV.lt ((tl.arange 0 16).get1 r) (IntV.ofNat d.M : I32) = _
  rw [IntV.lt_eq, arange16 r, ofNat_toInt hM]
  simp

/-- **The `w` pointer tile of line 61, lane `(q, j)`**: element
`w[g, 64·tl + j, 512·s + 128·t + q]`. -/
theorem wptr_get (d : Inst) {g s t tl0 : Nat} {grp it : I32} {kk : Tensor [128] I32}
    {nn : Tensor [64] I32}
    (hg : grp.toInt = (g : Int)) (hg2 : g < 2)
    (hn : ∀ j : Fin 64, (nn.get1 j).toInt = ((tl0 * 64 + j.val : Nat) : Int)) (htl : tl0 < 16)
    (hk : ∀ q : Fin 128, (kk.get1 q).toInt = ((512 * s + q.val : Nat) : Int)) (hs : s < 8)
    (hit : it.toInt = (t : Int)) (ht : t < 4) (q : Fin 128) (j : Fin 64) :
    (Tensor.bcastRows (d.w.ptr 0 + (((bc (grp * (IntV.ofInt 1024 : I32)) : Tensor [1, 64] I32) +
        (Tensor.unsqueeze0 nn)) * (bc (IntV.ofInt 4096 : I32) : Tensor [1, 64] I32))) 128 +
      Tensor.bcastCols (Tensor.unsqueeze1 (kk + (bc (it * (IntV.ofInt 128 : I32)) : Tensor [128] I32))) 64).get
        (q, j, ()) = d.w.ptr (wIdx d g (tl0 * 64 + j.val) (512 * s + (128 * t + q.val)) : Int) := by
  have e1 : (grp * (IntV.ofInt 1024 : I32)).toInt = ((g * 1024 : Nat) : Int) :=
    pid_mul (B := 1024) hg (by norm_num) (by omega)
  have e2 : (grp * (IntV.ofInt 1024 : I32) + nn.get1 j).toInt = ((g * 1024 + (tl0 * 64 + j.val) : Nat) : Int) :=
    IntV.I32.add_nat e1 (hn j) (by omega)
  have e3 : ((grp * (IntV.ofInt 1024 : I32) + nn.get1 j) * (IntV.ofInt 4096 : I32)).toInt =
      (((g * 1024 + (tl0 * 64 + j.val)) * 4096 : Nat) : Int) :=
    IntV.I32.mul_nat e2 (ofInt_toInt (n := 4096) (by norm_num)) (by omega)
  have e4 : (kk.get1 q + it * (IntV.ofInt 128 : I32)).toInt = ((512 * s + q.val + t * 128 : Nat) : Int) :=
    IntV.I32.add_nat (hk q) (pid_mul (B := 128) hit (by norm_num) (by omega)) (by omega)
  show ((d.w.ptr 0).offset ((grp * (IntV.ofInt 1024 : I32) + nn.get1 j) * (IntV.ofInt 4096 : I32)).toInt).offset
      (kk.get1 q + it * (IntV.ofInt 128 : I32)).toInt = _
  rw [e3, e4, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  unfold wIdx
  push_cast
  ring

/-- **The `p` pointer tile of line 64, lane `(r, j)`**, on a row `r < M`: element
`p[s, r, g, 64·tl + j]`. -/
theorem pptr_get {d : Inst} (hd : d.ok) {g s tl0 : Nat} {grp sp : I32} {nn : Tensor [64] I32}
    (hg : grp.toInt = (g : Int)) (hg2 : g < 2) (hsp : sp.toInt = (s : Int)) (hs : s < 8)
    (hn : ∀ j : Fin 64, (nn.get1 j).toInt = ((tl0 * 64 + j.val : Nat) : Int))
    (r : Fin 16) (j : Fin 64) (hr : r.val < d.M) :
    ((d.p.ptr 0 + ((((bc (sp * (IntV.ofNat d.M : I32)) : Tensor [16, 1] I32) +
        (tl.arange 0 16).unsqueeze1) * (bc (IntV.ofInt 2 : I32) : Tensor [16, 1] I32) +
        (bc grp : Tensor [16, 1] I32)) * (bc (IntV.ofInt 1024 : I32) : Tensor [16, 1] I32))).bcastCols 64 +
      (nn.unsqueeze0).bcastRows 16).get (r, j, ()) =
      d.p.ptr (pIdx d s r g (tl0 * 64 + j.val) : Int) := by
  have hM := hd.M_range
  have e1 : (sp * (IntV.ofNat d.M : I32)).toInt = ((s * d.M : Nat) : Int) :=
    IntV.I32.mul_nat hsp (ofNat_toInt (by omega)) (by nlinarith)
  have e2 : (sp * (IntV.ofNat d.M : I32) + (tl.arange 0 16).get1 r).toInt = ((s * d.M + r.val : Nat) : Int) :=
    IntV.I32.add_nat e1 (arange16 r) (by nlinarith)
  have e3 : ((sp * (IntV.ofNat d.M : I32) + (tl.arange 0 16).get1 r) * (IntV.ofInt 2 : I32)).toInt =
      (((s * d.M + r.val) * 2 : Nat) : Int) :=
    IntV.I32.mul_nat e2 (ofInt_toInt (n := 2) (by norm_num)) (by nlinarith)
  have e4 : ((sp * (IntV.ofNat d.M : I32) + (tl.arange 0 16).get1 r) * (IntV.ofInt 2 : I32) + grp).toInt =
      (((s * d.M + r.val) * 2 + g : Nat) : Int) :=
    IntV.I32.add_nat e3 hg (by nlinarith)
  have e5 : (((sp * (IntV.ofNat d.M : I32) + (tl.arange 0 16).get1 r) * (IntV.ofInt 2 : I32) + grp) *
      (IntV.ofInt 1024 : I32)).toInt = ((((s * d.M + r.val) * 2 + g) * 1024 : Nat) : Int) :=
    IntV.I32.mul_nat e4 (ofInt_toInt (n := 1024) (by norm_num)) (by nlinarith)
  show ((d.p.ptr 0).offset (((sp * (IntV.ofNat d.M : I32) + (tl.arange 0 16).get1 r) * (IntV.ofInt 2 : I32) +
      grp) * (IntV.ofInt 1024 : I32)).toInt).offset (nn.get1 j).toInt = _
  rw [e5, hn j, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  unfold pIdx
  push_cast
  ring

end Claims.WoAPartial
