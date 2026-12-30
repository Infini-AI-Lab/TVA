import Claim
import TVA.Proof
import Proof.Lane

/-!
# `swiglustep_and_mul_bf16`: the `Safe` walk of one program

Program `(t, jb)` of the grid `(b, cdiv(d, 1024))` owns the columns `cols d jb` of row `t`: lane `l`
is column `jb·1024 + l`, enabled when it is below `d`. It reads `x[t, c]` (the gate) and
`x[t, d + c]` (the up value) and writes `o[t, c]` for its columns.

`safe_program` walks the program line by line: the index arithmetic (`program_id(0)` widened to
`int64`, the promoted strides, the row pointers, the `int32` offsets and the mask), the two loads
and widenings, `tl.sigmoid`'s four steps, the product, the clamps (the constants `7.0` / `-7.0`, or
the `int32` constants `16` / `-16` converted to `float32`), the product, the rounding and the store;
the stored values satisfy `YOk` by `lane`.
-/

set_option maxHeartbeats 1000000

namespace Claims.SwiglustepAndMul

open TVA

/-- The grid's `y`, `cdiv(d, 1024)`. -/
def gy (d : Inst) : Nat := (d.d + 1024 - 1) / 1024

/-- The columns block `jb` owns. -/
def cols (d : Inst) (jb : Nat) : Set Nat := {c | jb * 1024 ≤ c ∧ c < jb * 1024 + 1024 ∧ c < d.d}

/-- The column of lane `l` of block `jb`. -/
def gcol (jb : Nat) (l : Idx [1024]) : Nat := jb * 1024 + l.1.val

/-- Lane `l` of block `jb` is enabled: its column is below `d`. -/
def en (d : Inst) (jb : Nat) (l : Idx [1024]) : Bool := decide (jb * 1024 + l.1.val < d.d)

/-- Program `(t, jb)` reads the gate and up values of its columns of row `t`. -/
def Rset (d : Inst) (t jb : Nat) : Set Int :=
  d.x.elems ((fun c => xIdx d t c) '' cols d jb) ∪ d.x.elems ((fun c => xIdx d t (d.d + c)) '' cols d jb)

/-- Program `(t, jb)` writes its columns of row `t` of `o`. -/
def Wset (d : Inst) (t jb : Nat) : Set Int := d.o.elems ((fun c => oIdx d t c) '' cols d jb)

/-- After program `(t, jb)`, each of its outputs is right for the initial inputs. -/
def Q (d : Inst) (init : Mem) (t jb : Nat) (m : Mem) : Prop :=
  ∀ c ∈ cols d jb, ∃ a u o : BF16,
    init.read .bf16 (d.x.ptr (xIdx d t c)).addr = some a ∧
    init.read .bf16 (d.x.ptr (xIdx d t (d.d + c))).addr = some u ∧
    m.read .bf16 (d.o.ptr (oIdx d t c)).addr = some o ∧ YOk (L d) a u o

/-! ## The constants -/

theorem lit7 : (FloatV.litF32 (FloatV.ofPat 0x401C000000000000) : F32).isFinite = true ∧
    (FloatV.litF32 (FloatV.ofPat 0x401C000000000000) : F32).toReal = 7 := by
  have h : (FloatV.litF32 (FloatV.ofPat 0x401C000000000000) : F32).toRat = 7 := by decide +kernel
  exact ⟨by decide +kernel, by simp [FloatV.toReal, h]⟩

theorem litm7 : (FloatV.litF32 (FloatV.ofPat 0xC01C000000000000) : F32).isFinite = true ∧
    (FloatV.litF32 (FloatV.ofPat 0xC01C000000000000) : F32).toReal = -7 := by
  have h : (FloatV.litF32 (FloatV.ofPat 0xC01C000000000000) : F32).toRat = -7 := by decide +kernel
  exact ⟨by decide +kernel, by simp [FloatV.toReal, h]⟩

/-- The `float32` of the `int32` constant `16` (`tl.ItofRel`: each rounding gives `16`). -/
theorem itof16 {r : F32} (h : tl.ItofRel .binary32 16 r) : r.isFinite = true ∧ r.toReal = 16 := by
  have hq : r.toRat = 16 ∧ r.isFinite = true := by
    rcases h with rfl | ⟨-, rfl⟩ | ⟨h, -⟩
    · exact ⟨by decide +kernel, by decide +kernel⟩
    · exact ⟨by decide +kernel, by decide +kernel⟩
    · rcases h with h | h <;> exact absurd h (by decide)
  exact ⟨hq.2, by simp [FloatV.toReal, hq.1]⟩

theorem itofm16 {r : F32} (h : tl.ItofRel .binary32 (-16) r) :
    r.isFinite = true ∧ r.toReal = -16 := by
  have hq : r.toRat = -16 ∧ r.isFinite = true := by
    rcases h with rfl | ⟨-, rfl⟩ | ⟨h, -⟩
    · exact ⟨by decide +kernel, by decide +kernel⟩
    · exact ⟨by decide +kernel, by decide +kernel⟩
    · rcases h with h | h <;> exact absurd h (by decide)
  exact ⟨hq.2, by simp [FloatV.toReal, hq.1]⟩

/-! ## Sizes -/

/-- `d ≤ 2^17` gives at most `128` blocks. -/
theorem gy_le {d : Inst} (hd : d.ok) : gy d ≤ 128 := by
  have := hd.d_range.2
  unfold gy; omega

/-- **One program** of the launch, `(t, jb)`, is safe from `init`: it reads its gate and up
values, writes its columns of `o`, and ends with `Q`. -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {t jb : Nat} (ht : t < d.b) (hjb : jb < gy d) (c : Ctx)
    (hc0 : c.pid 0 = t) (hc1 : c.pid 1 = jb) :
    Safe ((launch d).env P) (Rset d t jb) (Wset d t jb) (fun _ m => Q d init t jb m) init
      ((model d).body c) := by
  obtain ⟨hvx, hvo, xP, hrx, hAs⟩ := hpre
  have hgy := gy_le hd
  have hdr := hd.d_range
  have hb31 : d.b < 2 ^ 31 := hd.grid_x
  have hso := hd.so_int32
  have hsx := hd.sx_int32
  have hpid0 : (tl.program_id c 0).toInt = (t : Int) := by
    rw [tl.program_id, hc0]; exact IntV.I32.toInt_ofNat (by omega)
  have hpid1 : (tl.program_id c 1).toInt = (jb : Int) := by
    rw [tl.program_id, hc1]; exact IntV.I32.toInt_ofNat (by omega)
  have hstart : (tl.program_id c 1 * (IntV.ofInt 1024 : I32)).toInt = ((jb * 1024 : Nat) : Int) :=
    IntV.I32.mul_nat (y := 1024) hpid1 (IntV.I32.toInt_ofInt (by norm_num)) (by omega)
  have hoff : ∀ l : Idx [1024],
      (((bc (tl.program_id c 1 * (IntV.ofInt 1024 : I32)) : Tensor [1024] I32) +
        tl.arange 0 1024).get l).toInt = ((gcol jb l : Nat) : Int) := by
    rintro ⟨l, ⟨⟩⟩
    have hj : jb * 1024 + 1024 ≤ 2 ^ 31 := by omega
    exact IntV.I32.toInt_sadd_arange hstart hj l
  have hdv : (IntV.ofNat d.d : I32).toInt = (d.d : Int) := IntV.I32.toInt_ofNat (by omega)
  have hmask : ∀ l, (Tensor.lt ((bc (tl.program_id c 1 * (IntV.ofInt 1024 : I32)) : Tensor [1024] I32) +
      tl.arange 0 1024) (bc (IntV.ofNat d.d : I32) : Tensor [1024] I32)).get l = en d jb l := by
    intro l
    rw [Tensor.get_lt, Tensor.get_full, IntV.lt_eq, hoff l, hdv, en, gcol]
    simp only [decide_eq_decide]
    norm_cast
  have hcolen : ∀ l, en d jb l = true → gcol jb l ∈ cols d jb := by
    intro l hl
    simp only [en, decide_eq_true_eq] at hl
    have := l.1.isLt
    exact ⟨Nat.le_add_right _ _, by simp only [gcol]; omega, hl⟩
  have hlt : ∀ l, en d jb l = true → gcol jb l < d.d := fun l hl => (hcolen l hl).2.2
  simp only [model, Translated.Claims.SwiglustepAndMul._swiglustep_and_mul_kernel]
  cases hbig : d.big <;>
    simp only [Translated.Claims.SwiglustepAndMul.gen__swiglustep_and_mul_kernel_some,
      Translated.Claims.SwiglustepAndMul.gen__swiglustep_and_mul_kernel_none]
  all_goals
    rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (tl.program_id c 0) : I64))
      (fun _ _ => ConvRel.iff_cast_i32_i64)]
    have hi : (Tensor.scalar (IntV.cast (tl.program_id c 0) : I64)).item.toInt = (t : Int) := by
      show (IntV.cast (tl.program_id c 0) : I64).toInt = _
      rw [IntV.toInt_cast _ (by norm_num), hpid0]
    generalize (Tensor.scalar (IntV.cast (tl.program_id c 0) : I64)).item = iv at hi ⊢
    rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (IntV.ofNat d.so : I32) : I64))
      (fun _ _ => ConvRel.iff_cast_i32_i64)]
    have hsov : (Tensor.scalar (IntV.cast (IntV.ofNat d.so : I32) : I64)).item.toInt = (d.so : Int) := by
      show (IntV.cast (IntV.ofNat d.so : I32) : I64).toInt = _
      rw [IntV.toInt_cast _ (by norm_num), IntV.I32.toInt_ofNat hso]
    generalize (Tensor.scalar (IntV.cast (IntV.ofNat d.so : I32) : I64)).item = sov at hsov ⊢
    rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (IntV.ofNat d.sx : I32) : I64))
      (fun _ _ => ConvRel.iff_cast_i32_i64)]
    have hsxv : (Tensor.scalar (IntV.cast (IntV.ofNat d.sx : I32) : I64)).item.toInt = (d.sx : Int) := by
      show (IntV.cast (IntV.ofNat d.sx : I32) : I64).toInt = _
      rw [IntV.toInt_cast _ (by norm_num), IntV.I32.toInt_ofNat hsx]
    generalize (Tensor.scalar (IntV.cast (IntV.ofNat d.sx : I32) : I64)).item = sxv at hsxv ⊢
    have hro : (sov * iv).toInt = ((d.so * t : Nat) : Int) :=
      IntV.I64.mul_nat hsov hi (by have := Nat.mul_le_mul hso.le (ht.le.trans hb31.le); omega)
    have hxrow : (sxv * iv).toInt = ((d.sx * t : Nat) : Int) :=
      IntV.I64.mul_nat hsxv hi (by have := Nat.mul_le_mul hsx.le (ht.le.trans hb31.le); omega)
    -- the pointers
    have hpg : ∀ l, ((d.x.ptr 0 + sxv * iv) + ((bc (tl.program_id c 1 * (IntV.ofInt 1024 : I32)) :
        Tensor [1024] I32) + tl.arange 0 1024)).get l = d.x.ptr (xIdx d t (gcol jb l) : Int) := by
      intro l
      rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hoff l, hxrow, xIdx]
      congr 1; push_cast; ring
    have hpu : ∀ l, (((d.x.ptr 0 + sxv * iv) + ((bc (tl.program_id c 1 * (IntV.ofInt 1024 : I32)) :
        Tensor [1024] I32) + tl.arange 0 1024)) + (bc (IntV.ofNat d.d : I32) : Tensor [1024] I32)).get l =
        d.x.ptr (xIdx d t (d.d + gcol jb l) : Int) := by
      intro l
      rw [Tensor.get_ptrAddT, hpg l, Tensor.get_full, hdv, Buf.ptr_offset, xIdx, xIdx]
      congr 1; push_cast; ring
    have hpo : ∀ l, ((d.o.ptr 0 + sov * iv) + ((bc (tl.program_id c 1 * (IntV.ofInt 1024 : I32)) :
        Tensor [1024] I32) + tl.arange 0 1024)).get l = d.o.ptr (oIdx d t (gcol jb l) : Int) := by
      intro l
      rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hoff l, hro, oIdx]
      congr 1; push_cast; ring
    -- the gate
    refine safe_load_buf d.x (Buf.addrs_of_get d.x hmask (fun l _ => hpg l))
      (fun l hl => hd.x_fits t _ ht (by have := hlt l hl; omega)) hvx ?_ fun g16 hg16 _ => ?_
    · refine fun z hz => Or.inl (d.x.elems_mono ?_ hz)
      rintro _ ⟨l, hl, rfl⟩; exact ⟨_, hcolen l hl, rfl⟩
    refine safe_cvt (g := .binary32) (rnd := .rn)
      ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ fun gf hgf => ?_
    -- the up value
    refine safe_load_buf d.x (Buf.addrs_of_get d.x hmask (fun l _ => hpu l))
      (fun l hl => hd.x_fits t _ ht (by have := hlt l hl; omega)) hvx ?_ fun u16 hu16 _ => ?_
    · refine fun z hz => Or.inr (d.x.elems_mono ?_ hz)
      rintro _ ⟨l, hl, rfl⟩; exact ⟨_, hcolen l hl, rfl⟩
    refine safe_cvt (g := .binary32) (rnd := .rn)
      ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ fun uf huf => ?_
    -- `tl.sigmoid`, the product
    simp only [tl.sigmoid, bind_assoc]
    refine safe_neg fun nx hnx => ?_
    refine safe_math (fn := .exp) (fun i => hP.mathTotal _ _ _) fun ex hex => ?_
    refine safe_add fun den hden => ?_
    refine safe_div (fun i => hP.divTotal _ _ _) fun sg hsg => ?_
    refine safe_mul fun xs hxs => ?_
    -- the clamps: the constants `7.0`, `-7.0`, or the `int32` constants `16`, `-16`
    have hL : 7 ≤ L d ∧ L d ≤ 16 := by unfold L; split <;> norm_num
    first
    | (refine safe_minimum fun gc hgc => ?_
       refine safe_maximum fun um hum => ?_
       refine safe_minimum fun uc huc => ?_
       simp only [Tensor.get_full] at hgc hum huc
       have hL7 : L d = 7 := by simp [L, hbig]
       have hLc : _ ∧ _ = L d := hL7 ▸ lit7
       have hnLc : _ ∧ _ = -L d := hL7 ▸ litm7
       generalize (FloatV.litF32 (FloatV.ofPat 0x401C000000000000) : F32) = Lc at hgc huc hLc
       generalize (FloatV.litF32 (FloatV.ofPat 0xC01C000000000000) : F32) = nLc at hum hnLc
       have hLc2 := hLc
       generalize Lc = Lc2 at huc hLc2)
    | (refine safe_itof (Or.inr (Or.inr (Or.inl rfl))) fun c1 hc1 => ?_
       refine safe_minimum fun gc hgc => ?_
       refine safe_itof (Or.inr (Or.inr (Or.inl rfl))) fun c2 hc2 => ?_
       refine safe_maximum fun um hum => ?_
       refine safe_itof (Or.inr (Or.inr (Or.inl rfl))) fun c3 hc3 => ?_
       refine safe_minimum fun uc huc => ?_
       simp only [Tensor.get_full] at hgc hum huc
       have hL16 : L d = 16 := by simp [L, hbig]
       have h16 : (IntV.ofInt 16 : I32).toInt = 16 := IntV.I32.toInt_ofInt (by norm_num)
       have hm16 : (IntV.ofInt (-16) : I32).toInt = -16 := IntV.I32.toInt_ofInt (by norm_num)
       have hLc : _ ∧ _ = L d := hL16 ▸ itof16 (r := c1.item) (h16 ▸ hc1 ())
       have hLc2 : _ ∧ _ = L d := hL16 ▸ itof16 (r := c3.item) (h16 ▸ hc3 ())
       have hnLc : _ ∧ _ = -L d := hL16 ▸ itofm16 (r := c2.item) (hm16 ▸ hc2 ())
       generalize c1.item = Lc at hgc hLc
       generalize c3.item = Lc2 at huc hLc2
       generalize c2.item = nLc at hum hnLc)
    -- the product, the rounding and the store
    refine safe_mul fun bz hbz => ?_
    refine safe_cvt (g := .bfloat16) (rnd := .rn)
      ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ fun o16 ho16 => ?_
    refine safe_last ?_
    refine safe_store_buf d.o (Buf.addrs_of_get d.o hmask (fun l _ => hpo l))
      (fun l hl => hd.o_fits t _ ht (hlt l hl)) ?_ hvo ?_ fun m' hm' _ _ => safe_ret ?_
    · intro l l' _ _ h
      rcases l with ⟨l, ⟨⟩⟩; rcases l' with ⟨l', ⟨⟩⟩
      change t * d.so + (jb * 1024 + l.val) = t * d.so + (jb * 1024 + l'.val) at h
      exact Prod.ext (Fin.ext (show l.val = l'.val by omega)) rfl
    · rintro z hz
      refine d.o.elems_mono ?_ hz
      rintro _ ⟨l, hl, rfl⟩; exact ⟨_, hcolen l hl, rfl⟩
    · rintro col ⟨hc1, hc2, hc3⟩
      let l : Idx [1024] := (⟨col - jb * 1024, by omega⟩, ())
      have hgl : gcol jb l = col := by simp only [gcol, l]; omega
      have hel : en d jb l = true := by simp only [en, decide_eq_true_eq, l]; omega
      have ha := hrx t col ht (by omega)
      have hu := hrx t (d.d + col) ht (by omega)
      have haf := hAs.inputs t ht col (by omega)
      have huf' := hAs.inputs t ht (d.d + col) (by omega)
      have hga := hg16 l hel
      have hua := hu16 l hel
      have hoa := hm' l hel
      rw [hgl] at hga hua hoa
      rw [ha] at hga
      rw [hu] at hua
      refine ⟨xP t col, xP t (d.d + col), o16.get l, ha, hu, hoa, ?_⟩
      have e1 : g16.get l = xP t col := (Option.some.inj hga).symm
      have e2 : u16.get l = xP t (d.d + col) := (Option.some.inj hua).symm
      have hden' := hden l
      have hsg' := hsg l
      simp only [Tensor.get_full] at hden' hsg'
      rw [← e1] at haf ⊢
      rw [← e2] at huf' ⊢
      exact lane hP.expF32 hP.expF32Overflow hP.divFull hP.divF32InfDivisor hL haf huf' hLc hLc2 hnLc
        (hgf l) (huf l) (hnx l) (hex l) hden' hsg' (hxs l) (hgc l) (hum l) (huc l) (hbz l) (ho16 l)

end Claims.SwiglustepAndMul
