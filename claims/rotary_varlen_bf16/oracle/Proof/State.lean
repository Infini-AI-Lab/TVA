import Proof.Basic
import Proof.Meta

/-!
# The prologue of one program

The state a program's context gives its body (`i_t`, `x_h`, `y_h`, `T_n`, `i_n`), and that the
prologue computes it without writing memory.
-/

namespace Claims.RotaryVarlen

open TVA

theorem convRel_idx32 (P : Platform) (dt : DType) (h : dt = .i32 ∨ dt = .i64)
    (x : dt.Val) : ConvRel P dt .i32 x (IntV.ofInt (idxVal dt x)) := by
  rcases h with h | h <;> subst h <;> simp [ConvRel, ofIntRel, idxVal]

theorem convRel_idx64 (P : Platform) (dt : DType) (h : dt = .i32 ∨ dt = .i64)
    (x : dt.Val) : ConvRel P dt .i64 x (IntV.ofInt (idxVal dt x)) := by
  rcases h with h | h <;> subst h <;> simp [ConvRel, ofIntRel, idxVal]

theorem convRel_i32_eq {P : Platform} {dt : DType} (h : dt = .i32 ∨ dt = .i64)
    {x : dt.Val} {r : I32} (hr : ConvRel P dt .i32 x r) : r = IntV.ofInt (idxVal dt x) := by
  rcases h with h | h <;> subst h <;> simpa [ConvRel, ofIntRel, idxVal] using hr

theorem convRel_i64_eq {P : Platform} {dt : DType} (h : dt = .i32 ∨ dt = .i64)
    {x : dt.Val} {r : I64} (hr : ConvRel P dt .i64 x r) : r = IntV.ofInt (idxVal dt x) := by
  rcases h with h | h <;> subst h <;> simpa [ConvRel, ofIntRel, idxVal] using hr

theorem convRel_item_i32 {P : Platform} {dt : DType} (h : dt = .i32 ∨ dt = .i64)
    {raw : dt.Val} {r : Tensor [] I32} (hr : ConvRel P dt .i32 raw (r.get ())) :
    r.item = (IntV.ofInt (idxVal dt raw) : I32) := by
  have h1 : r.get () = (IntV.ofInt (idxVal dt raw) : I32) := convRel_i32_eq h hr
  simpa [Tensor.item] using h1

theorem convRel_item_i64 {P : Platform} {dt : DType} (h : dt = .i32 ∨ dt = .i64)
    {raw : dt.Val} {r : Tensor [] I64} (hr : ConvRel P dt .i64 raw (r.get ())) :
    r.item = (IntV.ofInt (idxVal dt raw) : I64) := by
  have h1 : r.get () = (IntV.ofInt (idxVal dt raw) : I64) := convRel_i64_eq h hr
  simpa [Tensor.item] using h1

theorem exists_read_of_idxAt {dt : DType} {b : Buf dt} {m : Mem} {j : Nat} {v : Int}
    (h : idxAt b m j = some v) :
    ∃ raw : dt.Val, m.read dt (b.ptr (j : Int)).addr = some raw ∧ idxVal dt raw = v := by
  simpa only [idxAt, Option.map_eq_some_iff, Option.some.injEq] using h

theorem sfits64_idxVal {dt : DType} (h : dt = .i32 ∨ dt = .i64) (x : dt.Val) :
    IntV.SFits 64 (idxVal dt x) := by
  rcases h with h | h
  · subst h
    have hx := IntV.sfits_toInt x
    simp only [idxVal, IntV.SFits] at hx ⊢
    constructor <;> omega
  · subst h
    simpa only [idxVal, IntV.SFits] using IntV.sfits_toInt x

theorem ptr_off1 {dt : DType} {sg : Bool} {w : Nat} (b : Buf dt) (k : IntV sg w) (t : Int)
    (h : k.toInt = t) : (b.ptr 0 + k).addr = (b.ptr t).addr := by
  have hidx : (b.ptr 0 + k).addr = b.base + k.toInt * ↑dt.bytes := by
    simp only [Buf.ptr_addr, Ptr.add_int, Ptr.offset_addr]; ring
  rw [hidx, h]
  simp only [Buf.ptr_addr]

theorem ptr_off2 {dt : DType} {sg : Bool} {w : Nat} {sg' : Bool} {w' : Nat}
    (b : Buf dt) (k : IntV sg w) (k' : IntV sg' w')
    (t : Int) (h : k.toInt + k'.toInt = t) : (b.ptr 0 + k + k').addr = (b.ptr t).addr := by
  have hidx : (b.ptr 0 + k + k').addr = b.base + (k.toInt + k'.toInt) * ↑dt.bytes := by
    simp only [Buf.ptr_addr, Ptr.add_int, Ptr.offset_addr]; ring
  rw [hidx, h]
  simp only [Buf.ptr_addr]

theorem i32_ofInt_val {z : Int} (h0 : 0 ≤ z) (hlt : z < 2 ^ 31) :
    ((IntV.ofInt z : I32)).toInt = z :=
  IntV.I32.toInt_ofInt ⟨by omega, hlt⟩

theorem i64_ofInt_val {z : Int} (h0 : 0 ≤ z) (hlt : z < 2 ^ 31) :
    ((IntV.ofInt z : I64)).toInt = z := by
  refine IntV.toInt_ofInt (w := 64) (by norm_num) ?_
  simp only [IntV.SFits]; constructor <;> omega

theorem i64_ofNat_val {n : Nat} (h : n < 2 ^ 31) :
    ((IntV.ofNat n : I64)).toInt = (n : Int) := by
  refine ofNat_toInt (w := 64)  ?_
  have h' : n < 2 ^ 63 := lt_trans h (by norm_num)
  exact_mod_cast h'

theorem i32_ofNat_val {n : Nat} (h : n < 2 ^ 31) :
    ((IntV.ofNat n : I32)).toInt = (n : Int) := IntV.I32.toInt_ofNat h

theorem i64_of_cast32 {n : Nat} (h : n < 2 ^ 31) :
    ((IntV.cast (IntV.ofNat n : I32) : I64)).toInt = (n : Int) := by
  rw [IntV.toInt_cast (a := (IntV.ofNat n : I32)) (w' := 64) (by norm_num)]
  exact IntV.I32.toInt_ofNat h

theorem toInt_mul_of {w : Nat} {a b : IntV true w} {x y : Int}
    (ha : a.toInt = x) (hb : b.toInt = y) (_hw : 0 < w) (hsf : IntV.SFits w (x * y)) :
    (a * b).toInt = x * y := by
  have h : IntV.SFits w (a.toInt * b.toInt) := by rw [ha, hb]; exact hsf
  rw [IntV.toInt_mul rfl rfl h, ha, hb]

theorem i64_sub_val {a b : Int} (hb0 : 0 ≤ b) (hba : b ≤ a) (ha : a < 2 ^ 31) :
    ((IntV.ofInt a : I64) - (IntV.ofInt b : I64)).toInt = a - b := by
  have ha0 : (0:Int) ≤ a := le_trans hb0 hba
  have ha64 : (IntV.ofInt a : I64).toInt = a := i64_ofInt_val ha0 ha
  have hb64 : (IntV.ofInt b : I64).toInt = b := i64_ofInt_val hb0 (by omega)
  have hsf : IntV.SFits 64 ((IntV.ofInt a : I64).toInt - (IntV.ofInt b : I64).toInt) := by
    rw [ha64, hb64]
    simp only [IntV.SFits]; constructor <;> omega
  rw [IntV.toInt_sub rfl rfl hsf, ha64, hb64]

theorem i64_sub_of {x y : I64} {a b : Int} (hx : x.toInt = a) (hy : y.toInt = b)
    (hsf : IntV.SFits 64 (a - b)) : (x - y).toInt = a - b := by
  have h : IntV.SFits 64 (x.toInt - y.toInt) := by rw [hx, hy]; exact hsf
  rw [IntV.toInt_sub rfl rfl h, hx, hy]

theorem natMul2_lt {a b : Nat} (ha : a < 2 ^ 31) (hb : b < 2 ^ 16) : a * b < 2 ^ 47 := by
  have h := Nat.mul_lt_mul'' ha hb
  have h3 : (2:Nat)^31 * 2^16 = 2^47 := by norm_num
  omega

theorem int_mul_lt47 {a b : Nat} (ha : a < 2 ^ 31) (hb : b < 2 ^ 16) :
    (a : Int) * (b : Int) < 2 ^ 47 := by
  have h : ((a * b : Nat) : Int) < (2 ^ 47 : Int) := by
    exact_mod_cast natMul2_lt ha hb
  push_cast at h ⊢
  linarith

theorem sfits64_of {x : Int} (h0 : 0 ≤ x) (hx : x < 2 ^ 62) : IntV.SFits 64 x := by
  simp only [IntV.SFits]; constructor <;> omega

theorem sfits32_of {x : Int} (h0 : 0 ≤ x) (hx : x < 2 ^ 31) : IntV.SFits 32 x := by
  simp only [IntV.SFits]; constructor <;> omega

theorem ptr_varlen (buf : Buf .bf16) (d : Inst) (hd : d.ok)
    {init : Mem} {i : Nat} (hi : i < (launch d).size) {k : I64}
    (hk : k.toInt = (bosI d init i : Int)) (hb : bosI d init i ≤ d.T) :
    (buf.ptr 0 + k * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)
        + (IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).addr
      = (buf.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
  have hbI0 : (0:Int) ≤ (bosI d init i : Int) := by positivity
  have hH0 : (0:Int) ≤ (d.H : Int) := by positivity
  have hHI : (d.H : Int) < 2 ^ 16 := by exact_mod_cast hd.grid_h
  have hD0 : (0:Int) ≤ (d.D : Int) := by positivity
  have hDI : (d.D : Int) ≤ 256 := by exact_mod_cast hd.d_le
  have hax0 : (0:Int) ≤ (ax2 d i : Int) := by positivity
  have haxI : (ax2 d i : Int) < 2 ^ 16 := by
    have h := lt_trans (ax2_lt hi) hd.grid_h
    exact_mod_cast h
  have hHlt : d.H < 2 ^ 31 := lt_trans hd.grid_h (by norm_num)
  have hDlt : d.D < 2 ^ 31 := by have h := hd.d_le; omega
  have hax2lt : ax2 d i < 2 ^ 31 := by
    have h := lt_trans (ax2_lt hi) hd.grid_h
    omega
  have hH64 : (IntV.ofNat d.H : I64).toInt = (d.H : Int) := i64_ofNat_val hHlt
  have hD64 : (IntV.ofNat d.D : I64).toInt = (d.D : Int) := i64_ofNat_val hDlt
  have hD32 : (IntV.ofNat d.D : I32).toInt = (d.D : Int) := i32_ofNat_val hDlt
  have hax232 : (IntV.ofNat (ax2 d i) : I32).toInt = (ax2 d i : Int) :=
    i32_ofNat_val hax2lt
  have hm1 : (bosI d init i : Int) * (d.H : Int) < 2 ^ 47 :=
    int_mul_lt47 (lt_of_le_of_lt hb hd.t_lt) hd.grid_h
  have hp1 : (k * (IntV.ofNat d.H : I64)).toInt = (bosI d init i : Int) * (d.H : Int) :=
    toInt_mul_of hk hH64 (by norm_num) (sfits64_of (by positivity) (by linarith))
  have hp2 : (k * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)).toInt
      = (bosI d init i : Int) * (d.H : Int) * (d.D : Int) :=
    toInt_mul_of hp1 hD64 (by norm_num) (sfits64_of (by positivity) (by nlinarith))
  have hp3 : ((IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).toInt
      = (ax2 d i : Int) * (d.D : Int) :=
    toInt_mul_of hax232 hD32 (by norm_num) (sfits32_of (by positivity) (by nlinarith))
  have hidx : (buf.ptr 0 + k * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)
        + (IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).addr
      = buf.base + ((bosI d init i : Int) * (d.H : Int) * (d.D : Int)
          + (ax2 d i : Int) * (d.D : Int)) * ↑(DType.bytes .bf16) := by
    simp only [Buf.ptr_addr, Ptr.add_int, Ptr.offset_addr, hp2, hp3]
    ring
  rw [hidx]
  congr 1
  ring

theorem ptr_packed (buf : Buf .bf16) (d : Inst) (hd : d.ok)
    {i : Nat} (hi : i < (launch d).size) (hv2 : d.isVarlen = false) {k1 k2 : I64}
    (h1 : k1.toInt = (ax1 d i : Int)) (h2 : k2.toInt = (d.T : Int)) :
    (buf.ptr 0 + k1 * k2 * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)
        + (IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).addr
      = (buf.ptr (((ax1 d i * d.T) * d.H + ax2 d i) * d.D)).addr := by
  have hHpos : 0 < d.H := by
    rcases Nat.eq_zero_or_pos d.H with h0 | hp
    · rw [launch_size] at hi; rw [h0] at hi; exact absurd hi (Nat.not_lt_zero i)
    · exact hp
  have hDpos : 0 < d.D := by
    have h1' := hd.r_d
    have h2' := hd.r_pos
    omega
  have hBT : (d.B * d.T) * d.H * d.D < 2 ^ 62 := by
    have h := hd.size_lt
    simpa [nTok, hv2] using h
  have hB1 : ax1 d i * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ (le_of_lt (ax1_lt hi))
  have hstepH : d.B * d.T ≤ (d.B * d.T) * d.H := Nat.le_mul_of_pos_right _ hHpos
  have hstepHD : (d.B * d.T) * d.H ≤ (d.B * d.T) * d.H * d.D :=
    Nat.le_mul_of_pos_right _ hDpos
  have hstepD : d.B * d.T ≤ (d.B * d.T) * d.H * d.D := le_trans hstepH hstepHD
  have hP1n : ax1 d i * d.T < 2 ^ 62 := lt_of_le_of_lt (le_trans hB1 hstepD) hBT
  have hP2n : (ax1 d i * d.T) * d.H < 2 ^ 62 :=
    lt_of_le_of_lt (le_trans (Nat.mul_le_mul_right _ hB1) hstepHD) hBT
  have hP3n : (ax1 d i * d.T) * d.H * d.D < 2 ^ 62 :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hB1)) hBT
  have hP1i : (ax1 d i : Int) * (d.T : Int) < 2 ^ 62 := by exact_mod_cast hP1n
  have hP2i : (ax1 d i : Int) * (d.T : Int) * (d.H : Int) < 2 ^ 62 := by exact_mod_cast hP2n
  have hP3i : (ax1 d i : Int) * (d.T : Int) * (d.H : Int) * (d.D : Int) < 2 ^ 62 := by
    exact_mod_cast hP3n
  have hax2D : (ax2 d i : Int) * (d.D : Int) < 2 ^ 31 := by
    have h1' : ax2 d i < 2 ^ 16 := lt_trans (ax2_lt hi) hd.grid_h
    have h2' : d.D ≤ 256 := hd.d_le
    have hnat : ax2 d i * d.D ≤ 2 ^ 16 * 256 := Nat.mul_le_mul (le_of_lt h1') h2'
    have h24 : (2:Nat) ^ 16 * 256 = 2 ^ 24 := by norm_num
    rw [h24] at hnat
    have hlt : ax2 d i * d.D < 2 ^ 31 := by omega
    exact_mod_cast hlt
  have hHlt : d.H < 2 ^ 31 := lt_trans hd.grid_h (by norm_num)
  have hDlt : d.D < 2 ^ 31 := by have h := hd.d_le; omega
  have hax2lt : ax2 d i < 2 ^ 31 := by
    have h := lt_trans (ax2_lt hi) hd.grid_h
    omega
  have hH64 : (IntV.ofNat d.H : I64).toInt = (d.H : Int) := i64_ofNat_val hHlt
  have hD64 : (IntV.ofNat d.D : I64).toInt = (d.D : Int) := i64_ofNat_val hDlt
  have hD32 : (IntV.ofNat d.D : I32).toInt = (d.D : Int) := i32_ofNat_val hDlt
  have hax232 : (IntV.ofNat (ax2 d i) : I32).toInt = (ax2 d i : Int) :=
    i32_ofNat_val hax2lt
  have hp1 : (k1 * k2).toInt = (ax1 d i : Int) * (d.T : Int) :=
    toInt_mul_of h1 h2 (by norm_num) (sfits64_of (by positivity) hP1i)
  have hp2 : (k1 * k2 * (IntV.ofNat d.H : I64)).toInt
      = (ax1 d i : Int) * (d.T : Int) * (d.H : Int) :=
    toInt_mul_of hp1 hH64 (by norm_num) (sfits64_of (by positivity) hP2i)
  have hp3 : (k1 * k2 * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)).toInt
      = (ax1 d i : Int) * (d.T : Int) * (d.H : Int) * (d.D : Int) :=
    toInt_mul_of hp2 hD64 (by norm_num) (sfits64_of (by positivity) hP3i)
  have hp4 : ((IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).toInt
      = (ax2 d i : Int) * (d.D : Int) :=
    toInt_mul_of hax232 hD32 (by norm_num) (sfits32_of (by positivity) hax2D)
  have hidx : (buf.ptr 0 + k1 * k2 * (IntV.ofNat d.H : I64) * (IntV.ofNat d.D : I64)
        + (IntV.ofNat (ax2 d i) : I32) * (IntV.ofNat d.D : I32)).addr
      = buf.base + ((ax1 d i : Int) * (d.T : Int) * (d.H : Int) * (d.D : Int)
          + (ax2 d i : Int) * (d.D : Int)) * ↑(DType.bytes .bf16) := by
    simp only [Buf.ptr_addr, Ptr.add_int, Ptr.offset_addr, hp3, hp4]
    ring
  rw [hidx]
  congr 1
  ring

theorem ci_ptr1 (d : Inst) (hd : d.ok) {i : Nat} (hi : i < (launch d).size) :
    (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64) * (IntV.ofInt 2 : I64)).addr
      = (d.ci.ptr ((2 * ax0 d i : Nat) : Int)).addr := by
  have hcast : (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64).toInt = (ax0 d i : Int) :=
    i64_of_cast32 (lt_trans (ax0_lt hi) hd.grid_t)
  have h2 : (IntV.ofInt 2 : I64).toInt = (2 : Int) := i64_ofInt_val (by norm_num) (by norm_num)
  have hax0lt : ax0 d i < 2 ^ 31 := lt_trans (ax0_lt hi) hd.grid_t
  have hs : (ax0 d i : Int) * 2 < 2 ^ 62 := by
    have h : (ax0 d i : Int) < 2 ^ 31 := by exact_mod_cast hax0lt
    linarith
  have hk : ((IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64) * (IntV.ofInt 2 : I64)).toInt
      = ((2 * ax0 d i : Nat) : Int) := by
    rw [toInt_mul_of hcast h2 (by norm_num) (sfits64_of (by positivity) hs)]
    push_cast
    ring
  exact ptr_off1 d.ci _ _ hk

theorem ci_ptr2 (d : Inst) (hd : d.ok) {i : Nat} (hi : i < (launch d).size) :
    (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64) * (IntV.ofInt 2 : I64)
        + (IntV.ofInt 1 : I32)).addr
      = (d.ci.ptr ((2 * ax0 d i + 1 : Nat) : Int)).addr := by
  have hcast : (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64).toInt = (ax0 d i : Int) :=
    i64_of_cast32 (lt_trans (ax0_lt hi) hd.grid_t)
  have h2 : (IntV.ofInt 2 : I64).toInt = (2 : Int) := i64_ofInt_val (by norm_num) (by norm_num)
  have hax0lt : ax0 d i < 2 ^ 31 := lt_trans (ax0_lt hi) hd.grid_t
  have hs : (ax0 d i : Int) * 2 < 2 ^ 62 := by
    have h : (ax0 d i : Int) < 2 ^ 31 := by exact_mod_cast hax0lt
    linarith
  have hk : ((IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64) * (IntV.ofInt 2 : I64)).toInt
      = ((2 * ax0 d i : Nat) : Int) := by
    rw [toInt_mul_of hcast h2 (by norm_num) (sfits64_of (by positivity) hs)]
    push_cast
    ring
  have h1 : (IntV.ofInt 1 : I32).toInt = (1 : Int) := i32_ofInt_val (by norm_num) (by norm_num)
  have hsum : ((IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64) * (IntV.ofInt 2 : I64)).toInt
      + (IntV.ofInt 1 : I32).toInt = ((2 * ax0 d i + 1 : Nat) : Int) := by
    rw [hk, h1]; push_cast; ring
  exact ptr_off2 d.ci _ (IntV.ofInt 1 : I32) _ hsum

theorem cu_ptr1 {dt : DType} (b : Buf dt) {k : I32} {t : Nat} (hk : k.toInt = (t : Int)) :
    (b.ptr 0 + k).addr = (b.ptr (t : Int)).addr := ptr_off1 b k (t : Int) hk

theorem cu_ptr2 {dt : DType} (b : Buf dt) {k : I32} {t : Nat} (hk : k.toInt = (t : Int)) :
    (b.ptr 0 + k + (IntV.ofInt 1 : I32)).addr = (b.ptr ((t + 1 : Nat) : Int)).addr := by
  have h1 : (IntV.ofInt 1 : I32).toInt = (1 : Int) := i32_ofInt_val (by norm_num) (by norm_num)
  refine ptr_off2 b k (IntV.ofInt 1 : I32) ((t + 1 : Nat) : Int) ?_
  rw [hk, h1]; push_cast; ring
end Claims.RotaryVarlen
