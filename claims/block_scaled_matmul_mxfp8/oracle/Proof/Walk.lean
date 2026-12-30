import Claim
import TVA.Proof
import Proof.Basic
import Proof.Inv
import Proof.Arith
import Proof.Off
import Proof.Foot
import Proof.Lane
import Proof.Tol
import Proof.Body
import Proof.Loop

/-!
# One program of the grid, from `init`

`prog_safe` walks the whole body of the kernel: the two `int32` divisions of the prologue (the
`tl.irem` and the `tl.idiv`), the offsets they give, the loop over the `K`-blocks (each trip is
`trip_safe_mx` / `trip_safe_u8`) and the epilogue (`tl.cvt`, then the store of `epilogue_store`).
The program's write set is its own tile of `c` (`W d i`), which the epilogue's store produces; the
loop itself only reads.

The walk needs four facts about the `int32` products of the prologue: the row and column of the
program are below `2^31` and their products with `128` and `256` stay inside `int32`.
-/

namespace Claims.BlockScaledMxfp8

open TVA

/-! ## The prologue's products -/

/-- `(i % gridM d) * 128` is inside `int32`. -/
theorem offm128_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) :
    ((i : Nat) % gridM d) * 128 < 2 ^ 31 := by
  have h1 : (i : Nat) % gridM d < gridM d := Nat.mod_lt _ (gridM_pos hd)
  have h2 : gridM d * 128 ≤ d.M := by
    rw [gridM_eq hd]
    exact Nat.div_mul_le_self d.M 128
  have h3 : ((i : Nat) % gridM d) * 128 < gridM d * 128 :=
    Nat.mul_lt_mul_of_pos_right h1 (by norm_num)
  have h4 := hd.M_ok.2
  omega

/-- `(i / gridM d) * 256` is inside `int32`. -/
theorem offn256_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) :
    ((i : Nat) / gridM d) * 256 < 2 ^ 31 := by
  have hg : 0 < gridM d := gridM_pos hd
  have hi : (i : Nat) < grid d := by simpa only [launch_size] using i.isLt
  have h1 : (i : Nat) / gridM d < gridN d := by
    rw [Nat.div_lt_iff_lt_mul hg]
    show (i : Nat) < gridN d * gridM d
    rw [Nat.mul_comm]
    exact hi
  have h2 : gridN d * 256 ≤ d.N + 255 := by
    unfold gridN
    exact Nat.div_mul_le_self (d.N + 255) 256
  have h3 : ((i : Nat) / gridM d) * 256 < gridN d * 256 :=
    Nat.mul_lt_mul_of_pos_right h1 (by norm_num)
  have h4 := hd.N_ok.2
  omega

/-- The row of program `i` is below `2^31`. -/
theorem offm_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) :
    ((i : Nat) % gridM d) < 2 ^ 31 := by
  have h1 : (i : Nat) % gridM d < gridM d := Nat.mod_lt _ (gridM_pos hd)
  have h2 := gridM_lt hd
  omega

/-- The column of program `i` is below `2^31`. -/
theorem offn_lt {d : Inst} (hd : d.ok) (i : Fin (launch d).size) :
    ((i : Nat) / gridM d) < 2 ^ 31 := by
  have h1 := offn256_lt hd i
  omega

/-- An `int32` times the `int32` `1`. -/
theorem mul1_toInt {a : I32} {x : Nat} (ha : a.toInt = (x : Int)) (h : x < 2 ^ 31) :
    (a * (IntV.ofInt 1 : I32)).toInt = (x : Int) := by
  rw [show (IntV.ofInt 1 : I32) = IntV.ofNat 1 from rfl]
  have h' := IntV.I32.mul_nat (a := a) (b := (IntV.ofNat 1 : I32)) ha
    (IntV.I32.toInt_ofNat (by norm_num)) (by simpa using h)
  simpa using h'

/-- An `int32` times the `int32` `2`. -/
theorem mul2_toInt {a : I32} {x : Nat} (ha : a.toInt = (x : Int)) (h : x * 2 < 2 ^ 31) :
    (a * (IntV.ofInt 2 : I32)).toInt = ((2 * x : Nat) : Int) := by
  rw [show (IntV.ofInt 2 : I32) = IntV.ofNat 2 from rfl]
  have h' := IntV.I32.mul_nat (a := a) (b := (IntV.ofNat 2 : I32)) ha
    (IntV.I32.toInt_ofNat (by norm_num)) h
  simpa [Nat.mul_comm] using h'

/-! ## The walk -/

/-- **One program** (`mxfp8` signature). Program `i` of the grid, alone from `init`, is safe, reads the
inputs, writes its tile of `c`, and leaves the rounded result there. -/
theorem prog_safe_mx (P : Platform) {M N K EB : Nat} {a b : Buf .f8e4nv} {as bs : Buf .u8} {c : Buf .f16} (hd : (dMx M N K EB a b as bs c).ok) {init : Mem}
    (hpre : Pre (dMx M N K EB a b as bs c) init) (i : Fin (launch (dMx M N K EB a b as bs c)).size) (hdot : Device.DotScaledE4m3 P)
    (htot : Device.DotScaledTotal P cfgMx) :
    Safe ((launch (dMx M N K EB a b as bs c)).env P) (R (dMx M N K EB a b as bs c) i) (W (dMx M N K EB a b as bs c) i) (fun _ m => Q (dMx M N K EB a b as bs c) init i m) init
      ((model (dMx M N K EB a b as bs c)).body ((launch (dMx M N K EB a b as bs c)).ctx i)) := by
  have hpid : (tl.program_id ((launch (dMx M N K EB a b as bs c)).ctx i) 0).toInt = ((i : Nat) : Int) := pid_toInt hd i
  have hnum : (IntV.ofNat ((M + 127) / 128) : I32).toInt = ((gridM (dMx M N K EB a b as bs c) : Nat) : Int) :=
    IntV.I32.toInt_ofNat (gridM_lt hd)
  simp only [model, Translated.Claims.BlockScaledMxfp8.block_scaled_matmul_kernel,
    Translated.Claims.BlockScaledMxfp8.gen_block_scaled_matmul_kernel_f8e4nv]
  refine safe_irem1 (by rw [hpid]; norm_num) (by rw [hnum]; exact_mod_cast gridM_pos hd)
    fun r1 hr1 => ?_
  refine safe_idiv1 (by rw [hpid]; norm_num) (by rw [hnum]; exact_mod_cast gridM_pos hd)
    fun r2 hr2 => ?_
  have hrm : r1.item.toInt = (((i : Nat) % gridM (dMx M N K EB a b as bs c) : Nat) : Int) := by
    rw [hr1, hpid, hnum, Int.natCast_emod]
  have hrn : r2.item.toInt = (((i : Nat) / gridM (dMx M N K EB a b as bs c) : Nat) : Int) := by
    rw [hr2, hpid, hnum, Int.natCast_ediv]
  have ham : (r1.item * (IntV.ofInt 128 : I32)).toInt = ((((i : Nat) % gridM (dMx M N K EB a b as bs c)) * 128 : Nat) : Int) :=
    mul128_toInt hrm (offm128_lt hd i)
  have hbn : (r2.item * (IntV.ofInt 256 : I32)).toInt = ((((i : Nat) / gridM (dMx M N K EB a b as bs c)) * 256 : Nat) : Int) :=
    mul256_toInt hrn (offn256_lt hd i)
  have hsm : (r1.item * (IntV.ofInt 1 : I32)).toInt = (((i : Nat) % gridM (dMx M N K EB a b as bs c) : Nat) : Int) :=
    mul1_toInt hrm (offm_lt hd i)
  have hsn : (r2.item * (IntV.ofInt 2 : I32)).toInt = ((2 * ((i : Nat) / gridM (dMx M N K EB a b as bs c)) : Nat) : Int) :=
    mul2_toInt hrn (by have h := offn256_lt hd i; omega)
  refine Safe.mono (safe_forRange (rangeOk hd) (fun t st m => Inv (dMx M N K EB a b as bs c) init i t st m)
    (fun _ => ∅) (Wk := W (dMx M N K EB a b as bs c) i) (by intro t u _ _; exact Set.disjoint_empty ∅) ?_ ?_ ?_ ?_)
    (fun _ _ h => h) ?_
  · rw [tripCount_eq hd, iterW_empty]
    exact Set.empty_disjoint _
  · refine ⟨rfl, ?_, ?_, ?_, ?_⟩
    · intro l hl
      refine ⟨zeros_isFinite l, ?_⟩
      rw [zeros_toRat l, partSum_zero, tol_zero]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
  · intro t ht st m1 hI
    rcases st with ⟨ka, kb, ks, acc⟩
    rw [tripCount_eq hd] at ht
    obtain ⟨hm1, hacc, hka, hkb, hks⟩ := hI
    subst hm1
    exact trip_safe_mx P hd hpre i hdot htot ht hacc ham hbn hsm hsn hka hkb hks
  · intro st m1 hI
    rcases st with ⟨ka, kb, ks, acc⟩
    rw [tripCount_eq hd] at hI
    obtain ⟨hm1, hacc, -, -, -⟩ := hI
    subst hm1
    refine safe_cvt (g := .binary16) (rnd := .rn)
      ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ ?_
    intro r hr
    exact epilogue_store P hd hpre i hacc ham hbn (hr := hr)
  · rw [iterW_empty]
    exact fun x hx => by simpa using hx

/-- **One program** (`mixed` signature). Program `i` of the grid, alone from `init`, is safe, reads the
inputs, writes its tile of `c`, and leaves the rounded result there. -/
theorem prog_safe_u8 (P : Platform) {M N K EB : Nat} {a : Buf .f8e4nv} {b as bs : Buf .u8} {c : Buf .f16} (hd : (dU8 M N K EB a b as bs c).ok) {init : Mem}
    (hpre : Pre (dU8 M N K EB a b as bs c) init) (i : Fin (launch (dU8 M N K EB a b as bs c)).size) (hdot : Device.DotScaledE4m3E2m1 P)
    (htot : Device.DotScaledTotal P cfgMixed) :
    Safe ((launch (dU8 M N K EB a b as bs c)).env P) (R (dU8 M N K EB a b as bs c) i) (W (dU8 M N K EB a b as bs c) i) (fun _ m => Q (dU8 M N K EB a b as bs c) init i m) init
      ((model (dU8 M N K EB a b as bs c)).body ((launch (dU8 M N K EB a b as bs c)).ctx i)) := by
  have hpid : (tl.program_id ((launch (dU8 M N K EB a b as bs c)).ctx i) 0).toInt = ((i : Nat) : Int) := pid_toInt hd i
  have hnum : (IntV.ofNat ((M + 127) / 128) : I32).toInt = ((gridM (dU8 M N K EB a b as bs c) : Nat) : Int) :=
    IntV.I32.toInt_ofNat (gridM_lt hd)
  simp only [model, Translated.Claims.BlockScaledMxfp8.block_scaled_matmul_kernel,
    Translated.Claims.BlockScaledMxfp8.gen_block_scaled_matmul_kernel_u8]
  refine safe_irem1 (by rw [hpid]; norm_num) (by rw [hnum]; exact_mod_cast gridM_pos hd)
    fun r1 hr1 => ?_
  refine safe_idiv1 (by rw [hpid]; norm_num) (by rw [hnum]; exact_mod_cast gridM_pos hd)
    fun r2 hr2 => ?_
  have hrm : r1.item.toInt = (((i : Nat) % gridM (dU8 M N K EB a b as bs c) : Nat) : Int) := by
    rw [hr1, hpid, hnum, Int.natCast_emod]
  have hrn : r2.item.toInt = (((i : Nat) / gridM (dU8 M N K EB a b as bs c) : Nat) : Int) := by
    rw [hr2, hpid, hnum, Int.natCast_ediv]
  have ham : (r1.item * (IntV.ofInt 128 : I32)).toInt = ((((i : Nat) % gridM (dU8 M N K EB a b as bs c)) * 128 : Nat) : Int) :=
    mul128_toInt hrm (offm128_lt hd i)
  have hbn : (r2.item * (IntV.ofInt 256 : I32)).toInt = ((((i : Nat) / gridM (dU8 M N K EB a b as bs c)) * 256 : Nat) : Int) :=
    mul256_toInt hrn (offn256_lt hd i)
  have hsm : (r1.item * (IntV.ofInt 1 : I32)).toInt = (((i : Nat) % gridM (dU8 M N K EB a b as bs c) : Nat) : Int) :=
    mul1_toInt hrm (offm_lt hd i)
  have hsn : (r2.item * (IntV.ofInt 2 : I32)).toInt = ((2 * ((i : Nat) / gridM (dU8 M N K EB a b as bs c)) : Nat) : Int) :=
    mul2_toInt hrn (by have h := offn256_lt hd i; omega)
  refine Safe.mono (safe_forRange (rangeOk hd) (fun t st m => Inv (dU8 M N K EB a b as bs c) init i t st m)
    (fun _ => ∅) (Wk := W (dU8 M N K EB a b as bs c) i) (by intro t u _ _; exact Set.disjoint_empty ∅) ?_ ?_ ?_ ?_)
    (fun _ _ h => h) ?_
  · rw [tripCount_eq hd, iterW_empty]
    exact Set.empty_disjoint _
  · refine ⟨rfl, ?_, ?_, ?_, ?_⟩
    · intro l hl
      refine ⟨zeros_isFinite l, ?_⟩
      rw [zeros_toRat l, partSum_zero, tol_zero]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
    · rw [IntV.I32.toInt_ofInt (by norm_num)]
      simp
  · intro t ht st m1 hI
    rcases st with ⟨ka, kb, ks, acc⟩
    rw [tripCount_eq hd] at ht
    obtain ⟨hm1, hacc, hka, hkb, hks⟩ := hI
    subst hm1
    exact trip_safe_u8 P hd hpre i hdot htot ht hacc ham hbn hsm hsn hka hkb hks
  · intro st m1 hI
    rcases st with ⟨ka, kb, ks, acc⟩
    rw [tripCount_eq hd] at hI
    obtain ⟨hm1, hacc, -, -, -⟩ := hI
    subst hm1
    refine safe_cvt (g := .binary16) (rnd := .rn)
      ⟨by simp [Format.Std], by simp [Format.Std], Or.inl rfl⟩ ?_
    intro r hr
    exact epilogue_store P hd hpre i hacc ham hbn (hr := hr)
  · rw [iterW_empty]
    exact fun x hx => by simpa using hx

/-- **One program.** Program `i` of the grid, alone from `init`, is safe, reads the inputs, writes its
tile of `c`, and leaves the rounded result there. -/
theorem prog_safe (P : Platform) {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (i : Fin (launch d).size)
    (hdot : Device.DotScaledE4m3 P) (hdotm : Device.DotScaledE4m3E2m1 P)
    (htot : Device.DotScaledTotal P cfgMx) (htotm : Device.DotScaledTotal P cfgMixed) :
    Safe ((launch d).env P) (R d i) (W d i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨M, N, K, bdt, EB, a, b, as, bs, c⟩ := d
  have hb : bdt = .f8e4nv ∨ bdt = .u8 := hd.bdt_dtype
  rcases hb with rfl | rfl
  · exact prog_safe_mx P hd hpre i hdot htot
  · exact prog_safe_u8 P hd hpre i hdotm htotm

end Claims.BlockScaledMxfp8
