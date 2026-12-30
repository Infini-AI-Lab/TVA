import Claim
import TVA.Proof
import Proof.Defs
import Proof.Foot

/-!
# `dequant_group_fp8_bf16`: one copy of the loop body

`safe_piece`: the copy at the start `st` of program `r`, walked line by line, from any memory that
agrees with `init` outside the program's output row (and keeps every byte `init` has). Lane `i` is
column `st + i`, enabled when it is below `HIDDEN`; it loads `q[r, st + i]` and
`s[r, (st + i) / 128]` and stores `out[r, st + i]`, which is then `ElemOK` (`cvt_nanEq`: the
rounding to `bfloat16` of a result `NaNEq` to the product is `NaNEq` to the product's rounding).
-/

set_option maxHeartbeats 1000000

namespace Claims.DequantGroupFp8

open TVA

/-- The rounding to `bfloat16` of a value equal, up to NaN payload, to `y` is equal, up to NaN
payload, to `y`'s rounding (every NaN rounds to the canonical NaN). -/
theorem cvt_nanEq {x y : F32} (h : FloatV.NaNEq y x) :
    FloatV.NaNEq (FloatV.cvtWith .rn x : BF16) (FloatV.cvt y : BF16) := by
  rcases h with rfl | ⟨hy, hx⟩
  · rw [FloatV.cvtWith_rn]; exact Or.inl rfl
  · left
    simp only [FloatV.isNaN] at hx hy
    simp only [FloatV.cvtWith, FloatV.cvt, Format.cvt, hx, hy, ite_true]

/-- `float32 → float8e4nv` of any value has a result on the platform. -/
theorem conv_f32_f8 {P : Platform} (hP : Device P) (x : F32) :
    ∃ r, ConvRel P .f32 .f8e4nv x r := by
  obtain ⟨r, hr⟩ := hP.cvtTotal .binary32 .e4m3 .rn x
  refine ⟨r, ?_⟩
  simp only [ConvRel, ofFloatRel, FloatRel]
  rw [ite_eq_right (by decide)]
  refine Or.inr (Or.inl ⟨?_, ?_, hr⟩) <;> simp [Format.F8]

/-- **One copy of the loop body** (start `st < HIDDEN`) of program `r`, followed by `k`. -/
theorem safe_piece {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r : Nat} (hr : r < d.rows) {row : I64} (hrow : row.toInt = r)
    {st : Nat} (hst : st < d.HIDDEN) {m : Mem}
    (hag : ∀ x, x ∉ W d r → m x = init x) (hpres : ∀ x, init x ≠ none → m x ≠ none)
    {Wk : Set Int} {Qk : Unit → Mem → Prop} {k : Prog Unit}
    (hdisj : Disjoint (d.out.elems (cols d r st (st + 2048))) Wk)
    (hk : ∀ m', (∀ c, st ≤ c → c < st + 2048 → c < d.HIDDEN → ElemOK d init m' r c) →
        (∀ x, x ∉ d.out.elems (cols d r st (st + 2048)) → m' x = m x) →
        (∀ x, m x ≠ none → m' x ≠ none) → Safe ((launch d).env P) (R d r) Wk Qk m' k) :
    Safe ((launch d).env P) (R d r) (d.out.elems (cols d r st (st + 2048)) ∪ Wk) Qk m
      (piece (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS row (st : Int) (d.HIDDEN : Int) >>=
        fun _ => k) := by
  obtain ⟨hvq, hvs, hvo⟩ := hpre
  obtain ⟨hH1, hH2, hNG⟩ := sizes hd
  have hrows := hd.rows_ctx
  have hvq' : d.q.Valid m := Buf.valid_of_agree hvq fun x hx => hpres x (hvq.2.2.2 x hx)
  have hvs' : d.s.Valid m := Buf.valid_of_agree hvs fun x hx => hpres x (hvs.2.2.2 x hx)
  have hvo' : d.out.Valid m := Buf.valid_of_agree hvo fun x hx => hpres x (hvo.2.2.2 x hx)
  -- the lanes: lane `i` is column `st + i`, enabled below `HIDDEN`
  let g : Idx [2048] → Nat := fun i => r * d.HIDDEN + (st + i.1.val)
  let gs : Idx [2048] → Nat := fun i => r * d.NGROUPS + (st + i.1.val) / 128
  let en : Idx [2048] → Bool := fun i => decide (st + i.1.val < d.HIDDEN)
  have hoff : ∀ i : Idx [2048],
      (((bc (IntV.ofInt (st : Int) : I32) : Tensor [2048] I32) + tl.arange 0 2048).get i).toInt =
        ((st + i.1.val : Nat) : Int) := by
    rintro ⟨i, ⟨⟩⟩
    exact IntV.I32.toInt_sadd_arange (IntV.I32.toInt_ofInt ⟨by omega, by omega⟩) (by norm_num; omega) i
  have hmask : ∀ i, (Tensor.lt ((bc (IntV.ofInt (st : Int) : I32) : Tensor [2048] I32) + tl.arange 0 2048)
      (bc (IntV.ofInt (d.HIDDEN : Int) : I32) : Tensor [2048] I32)).get i = en i := by
    intro i
    rw [Tensor.get_lt, show ((bc (IntV.ofInt (d.HIDDEN : Int) : I32) : Tensor [2048] I32).get i) =
      IntV.ofInt (d.HIDDEN : Int) from rfl, IntV.lt_eq, hoff i,
      IntV.I32.toInt_ofInt ⟨by omega, by omega⟩]
    simp only [en, Nat.cast_lt]
  have hrH : (row * (IntV.ofInt (d.HIDDEN : Int) : I64)).toInt = ((r * d.HIDDEN : Nat) : Int) :=
    IntV.I64.mul_nat hrow (IntV.I64.toInt_ofInt ⟨by omega, by omega⟩) (by
      have : r * d.HIDDEN ≤ 2 ^ 22 * 8192 := Nat.mul_le_mul (by omega) hH2
      omega)
  have hrN : (row * (IntV.ofNat d.NGROUPS : I64)).toInt = ((r * d.NGROUPS : Nat) : Int) :=
    IntV.I64.mul_nat hrow (IntV.I64.toInt_ofNat (by omega)) (by
      have : r * d.NGROUPS ≤ 2 ^ 22 * 8192 := Nat.mul_le_mul (by omega) (by omega)
      omega)
  have hptr : ∀ {dt : DType} (b : Buf dt) i,
      ((b.ptr 0 + (row * (IntV.ofInt (d.HIDDEN : Int) : I64))) +
        ((bc (IntV.ofInt (st : Int) : I32) : Tensor [2048] I32) + tl.arange 0 2048)).get i =
        b.ptr (g i : Int) := by
    intro dt b i
    rw [Tensor.get_ptrAdd, hoff i]
    show ((b.ptr 0).offset (row * (IntV.ofInt (d.HIDDEN : Int) : I64)).toInt).offset _ = _
    rw [hrH, Buf.ptr_offset, Buf.ptr_offset]
    congr 1
    simp only [g]; push_cast; ring
  have hcol : ∀ i, en i = true → st + i.1.val < d.HIDDEN := fun i hi => by
    simpa [en] using hi
  have himg : Buf.img g en ⊆ cols d r st (st + 2048) := by
    rintro _ ⟨i, hi, rfl⟩
    exact ⟨st + i.1.val, by omega, by have := i.1.isLt; omega, hcol i hi, rfl⟩
  have himgs : Buf.img gs en ⊆ srow d r := by
    rintro _ ⟨i, hi, rfl⟩
    have := hcol i hi
    exact ⟨(st + i.1.val) / 128, by omega, rfl⟩
  have hgin : ∀ i, en i = true → g i < d.q.len := fun i hi => hd.q_fits r _ hr (hcol i hi)
  have hgout : ∀ i, en i = true → g i < d.out.len := fun i hi => hd.out_fits r _ hr (hcol i hi)
  have hgsin : ∀ i, en i = true → gs i < d.s.len := fun i hi => by
    have := hcol i hi
    exact hd.s_fits r ((st + i.1.val) / 128) hr (by omega)
  -- reads of row `r` of `q` and `s` in `m` are those of `init`
  have hWr : ∀ x, x ∈ d.q.elems (qElems d) ∨ x ∈ d.s.elems (sElems d) → m x = init x := by
    intro x hx
    refine hag x fun hw => ?_
    have hw' : x ∈ d.out.elems (outElems d) := d.out.elems_mono (cols_sub hr).1 hw
    rcases hx with hx | hx
    · exact Set.disjoint_left.mp hd.out_q_disj hw' hx
    · exact Set.disjoint_left.mp hd.out_s_disj hw' hx
  simp only [piece, bind_assoc]
  -- the `other` of the load of `q`
  refine safe_convert (fun i => conv_f32_f8 hP _) fun _ _ => ?_
  -- the load of `q`
  refine safe_load_buf d.q (Buf.addrs_of_get d.q hmask fun i _ => hptr d.q i) hgin hvq'
    (fun z hz => Or.inl (d.q.elems_mono (himg.trans cols_sub_row) hz))
    fun vq hq _ => ?_
  refine safe_cvtFrom8 ⟨Or.inr rfl, Or.inr (Or.inr rfl)⟩ fun qv hqv => ?_
  -- `offs // 128`
  have hx : ∀ i : Fin 2048, ((((bc (IntV.ofInt (st : Int) : I32) : Tensor [2048] I32) +
      tl.arange 0 2048)).get1 i).toInt = ((st + i.val : Nat) : Int) := fun i => hoff (i, ())
  have hy : ∀ i : Fin 2048, ((bc (IntV.ofInt 128 : I32) : Tensor [2048] I32).get1 i).toInt =
      ((128 : Nat) : Int) := fun _ => IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
  refine safe_idiv (idiv_ok hx hy (by norm_num)) fun t5 ht5 => ?_
  have ht5v := idiv_toInt hx hy (by norm_num) ht5
  have hptrs : ∀ i, ((d.s.ptr 0 + (row * (IntV.ofNat d.NGROUPS : I64))) + t5).get i =
      d.s.ptr (gs i : Int) := by
    rintro ⟨i, ⟨⟩⟩
    show ((d.s.ptr 0).offset (row * (IntV.ofNat d.NGROUPS : I64)).toInt).offset (t5.get1 i).toInt = _
    rw [hrN, ht5v i, Buf.ptr_offset, Buf.ptr_offset]
    congr 1
    simp only [gs]; push_cast; ring
  -- the load of `s`
  refine safe_load_buf d.s (Buf.addrs_of_get d.s hmask fun i _ => hptrs i) hgsin hvs'
    (fun z hz => Or.inr (d.s.elems_mono himgs hz)) fun vs hs _ => ?_
  refine safe_mul fun t7 ht7 => ?_
  refine safe_cvt (g := .bfloat16) (rnd := .rn)
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ fun t8 ht8 => ?_
  -- the store of `out`
  refine safe_store_buf d.out (Buf.addrs_of_get d.out hmask fun i _ => hptr d.out i) hgout
    (fun i j _ _ h => ?_) hvo' ((d.out.elems_mono himg).trans Set.subset_union_left)
    fun m' hm' hfr hpr => ?_
  · rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
    change r * d.HIDDEN + (st + i.val) = r * d.HIDDEN + (st + j.val) at h
    exact Prod.ext (Fin.ext (show i.val = j.val by omega)) rfl
  · -- the rest of the program
    have himgEq : d.out.elems (Buf.img g en) = d.out.elems (cols d r st (st + 2048)) := by
      refine le_antisymm (d.out.elems_mono himg) (d.out.elems_mono ?_)
      rintro _ ⟨c, h1, h2, h3, rfl⟩
      refine ⟨(⟨c - st, by omega⟩, ()), by simp only [en]; simp only [decide_eq_true_eq]; omega, ?_⟩
      simp only [g]; omega
    rw [himgEq]
    refine (hk m' ?_ (fun x hx => hfr x (by rwa [himgEq])) hpr).mono (fun _ _ h => h) ?_
    · intro c h1 h2 h3
      let i : Idx [2048] := (⟨c - st, by omega⟩, ())
      have hgi : g i = r * d.HIDDEN + c := by simp only [g, i]; omega
      have hgsi : gs i = r * d.NGROUPS + c / 128 := by simp only [gs, i]; congr 2; omega
      have hei : en i = true := by simp only [en, i, decide_eq_true_eq]; omega
      have ha := hq i hei
      rw [hgi, Mem.read_congr fun x hx => hWr x (Or.inl (d.q.span_sub_elems
        (show r * d.HIDDEN + c ∈ qElems d from ⟨r, c, hr, h3, rfl⟩) hx))] at ha
      have hb := hs i hei
      rw [hgsi, Mem.read_congr fun x hx => hWr x (Or.inr (d.s.span_sub_elems
        (show r * d.NGROUPS + c / 128 ∈ sElems d from ⟨r, c / 128, hr, by omega, rfl⟩) hx))] at hb
      have ho := hm' i hei
      rw [hgi] at ho
      refine ⟨vq.get i, vs.get i, t8.get i, ha, hb, ho, fun hfin => ?_⟩
      have h7 := ht7 i
      rw [hqv i hfin] at h7
      exact (ht8 i).symm.trans (cvt_nanEq h7)
    · intro x hx
      exact ⟨Or.inr hx, fun h => Set.disjoint_left.mp hdisj h hx⟩

end Claims.DequantGroupFp8
