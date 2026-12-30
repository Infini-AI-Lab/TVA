import Claim
import Proof.Elem

/-!
# One program

Program `p` of the grid owns the elements `blk d p` (its block of `BLOCK_SIZE` elements, cut at
`n`): it reads them in `x`, reads `scale[0]`, and writes them in `out`. `safe_program` walks the
generated model line by line (the rules of `TVA.Proof.Rules`) and ends, for each element of the
block, with the lane's facts, which `elem` turns into the claim's clauses.
-/
namespace Claims.Relu2Fp8Quant

open TVA

/-- The generated `blocks` condition at the one block shape: `BLOCK_SIZE` is a power of two at most `2^20`. -/
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BLOCK_SIZE = 2 ^ e) ∧ d.BLOCK_SIZE ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.BLOCK_SIZE] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

/-- A storage that holds every element `i < n` (`*_fits`, `idx` the identity) has at least `n` elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); rw [hid] at this; omega

theorem x_len {d : Inst} (hd : d.ok) : d.n ≤ d.x.len := len_of_fits (xIdx d) (fun _ => rfl) hd.x_fits
theorem out_len {d : Inst} (hd : d.ok) : d.n ≤ d.out.len := len_of_fits (outIdx d) (fun _ => rfl) hd.out_fits
theorem scale_len {d : Inst} (hd : d.ok) : 0 < d.scale.len := hd.scale_fits 0 (by omega)

/-- The number of programs, `cdiv(n, BLOCK_SIZE)`. -/
def G (d : Inst) : Nat := (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE

/-- The elements program `p` owns: its block, cut at `n`. -/
def blk (d : Inst) (p : Nat) : Set Nat :=
  {j | p * d.BLOCK_SIZE ≤ j ∧ j < p * d.BLOCK_SIZE + d.BLOCK_SIZE ∧ j < d.n}

/-- Program `p` reads its block of `x` and the scale. -/
def R (d : Inst) (p : Nat) : Set Int := d.x.elems (blk d p) ∪ d.scale.elems {0}

/-- Program `p` writes its block of `out`. -/
def W (d : Inst) (p : Nat) : Set Int := d.out.elems (blk d p)

/-- After program `p`, each element of its block of `out` meets the clauses with the initial
`x` and scale. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j ∈ blk d p, ∃ (xb : BF16) (s : F32) (o : F8E4),
    init.read .bf16 (d.x.ptr j).addr = some xb ∧ init.read .f32 (d.scale.ptr 0).addr = some s ∧
    m.read .f8e4nv (d.out.ptr j).addr = some o ∧ ElemPost xb s o

/-- A program's block start and end fit in `int32`: `p · B < n` and, since `B` divides `2^31`,
`p · B + B ≤ 2^31`. -/
theorem start_bound {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) :
    p * d.BLOCK_SIZE < d.n ∧ p * d.BLOCK_SIZE + d.BLOCK_SIZE ≤ 2 ^ 31 := by
  obtain ⟨e, he⟩ := (blocks_facts hd).1
  have hB : 0 < d.BLOCK_SIZE := by rw [he]; positivity
  have hlt : p * d.BLOCK_SIZE < d.n := by
    have h1 := (Nat.le_div_iff_mul_le hB).mp (Nat.succ_le_of_lt hp)
    rw [Nat.succ_mul] at h1
    omega
  refine ⟨hlt, ?_⟩
  have he20 : e ≤ 20 := by
    by_contra h
    have : 2 ^ 21 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
    have := (blocks_facts hd).2
    omega
  have h31 : 2 ^ 31 = 2 ^ (31 - e) * 2 ^ e := by rw [← pow_add]; congr 1; omega
  have hp' : p < 2 ^ (31 - e) := by
    by_contra h
    have h2 := Nat.mul_le_mul_right (2 ^ e) (Nat.le_of_not_lt h)
    rw [← h31, ← he] at h2
    have := hd.n_int32
    omega
  rw [he, h31, ← Nat.succ_mul]
  exact Nat.mul_le_mul_right _ hp'

/-- **One program** of the launch, the one with `program_id(0) = p`, is safe from `init`: it
reads its block of `x` and the scale, writes its block of `out`, and ends with `Q`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    (hE : Device E.P) {p : Nat} (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  obtain ⟨hlt, hend⟩ := start_bound hd hp
  obtain ⟨hvx, hvs, hvo⟩ := hpre
  have hB : d.BLOCK_SIZE ≤ 2 ^ 20 := (blocks_facts hd).2
  have hn31 : d.n < 2 ^ 31 := hd.n_int32
  have hp31 : p < 2 ^ 31 := by
    obtain ⟨e, he⟩ := (blocks_facts hd).1
    have : 1 ≤ d.BLOCK_SIZE := by rw [he]; exact Nat.one_le_two_pow
    have : p ≤ p * d.BLOCK_SIZE := Nat.le_mul_of_pos_right p this
    omega
  -- the lanes: lane `i` is element `p · B + i`, enabled when it is below `n`
  let g : Idx [d.BLOCK_SIZE - 0] → Nat := fun i => p * d.BLOCK_SIZE + i.1.val
  let en : Idx [d.BLOCK_SIZE - 0] → Bool := fun i => decide (p * d.BLOCK_SIZE + i.1.val < d.n)
  have hpid : (tl.program_id c 0).toInt = (p : Int) := by
    rw [tl.program_id, hc]
    exact IntV.I32.toInt_ofNat (by omega)
  have hstart : (tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32)).toInt =
      ((p * d.BLOCK_SIZE : Nat) : Int) :=
    IntV.I32.mul_nat hpid (IntV.I32.toInt_ofNat (by omega)) (by omega)
  have hoff : ∀ i : Idx [d.BLOCK_SIZE - 0],
      ((tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) + tl.arange 0 d.BLOCK_SIZE).get i).toInt
        = ((g i : Nat) : Int) := by
    rintro ⟨i, ⟨⟩⟩
    exact IntV.I32.toInt_sadd_arange hstart (by omega) i
  have hn : (IntV.ofNat d.n : I32).toInt = (d.n : Int) := IntV.I32.toInt_ofNat hd.n_int32
  have hmask : ∀ i, ((tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) +
      tl.arange 0 d.BLOCK_SIZE).ltS (IntV.ofNat d.n : I32)).get i = en i := by
    intro i
    simp only [Tensor.get_ltS, IntV.lt_eq, hoff i, hn, en, g]
    norm_cast
  have hin : ∀ {dt : DType} (b : Buf dt), d.n ≤ b.len → ∀ i, en i = true → g i < b.len := by
    intro dt b hb i hi
    simp only [en, decide_eq_true_eq] at hi
    show p * d.BLOCK_SIZE + i.1.val < b.len
    omega
  have hblk : ∀ i, en i = true → g i ∈ blk d p := by
    intro i hi
    simp only [en, decide_eq_true_eq] at hi
    have := i.1.isLt
    exact ⟨Nat.le_add_right _ _, by show p * d.BLOCK_SIZE + i.1.val < _; omega, hi⟩
  have himg : Buf.img g en ⊆ blk d p := by
    rintro _ ⟨i, hi, rfl⟩; exact hblk i hi
  have hptr : ∀ {dt : DType} (b : Buf dt) i, (b.ptr 0 + (tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) +
      tl.arange 0 d.BLOCK_SIZE)).get i = b.ptr (g i : Int) := by
    intro dt b i
    show (b.ptr 0).offset _ = _
    rw [hoff i, Buf.ptr_offset, zero_add]
  simp only [model, Translated.Claims.Relu2Fp8Quant._relu_squared_static_fp8_quant_kernel,
    Translated.Claims.Relu2Fp8Quant.gen__relu_squared_static_fp8_quant_kernel]
  refine safe_convert (fun i => ⟨_, ConvRel.cvt_f32_bf16 _⟩) fun t1 _ => ?_
  refine safe_load_buf d.x (Buf.addrs_of_get d.x hmask (fun i _ => hptr d.x i)) (hin d.x (x_len hd))
    hvx (fun z hz => Or.inl (d.x.elems_mono himg hz)) fun vx hx _ => ?_
  refine safe_cvt (g := .binary32) (by decide) fun xf hxf => ?_
  refine safe_maximum fun relu hrelu => ?_
  refine safe_mul fun t5 h5 => ?_
  refine safe_cvt (g := .bfloat16) (by decide) fun t6 h6 => ?_
  refine safe_cvt (g := .binary32) (by decide) fun act h7 => ?_
  refine safe_load1_buf d.scale (i := 0) (scale_len hd) hvs
    (fun z hz => Or.inr (d.scale.span_sub_elems (show (0 : Nat) ∈ ({0} : Set Nat) from rfl) hz))
    fun v8 hv8 => ?_
  refine safe_div (fun i => hE.divTotal _ _ _) fun r hr => ?_
  refine safe_mul fun q hq => ?_
  refine safe_minimum fun t11 h11 => ?_
  refine safe_maximum fun q2 h12 => ?_
  refine safe_cvt8 (by decide) (fun i => hE.cvtTotal _ _ _ _) fun o ho => ?_
  refine safe_last ?_
  refine safe_store_buf d.out (Buf.addrs_of_get d.out hmask (fun i _ => hptr d.out i))
    (hin d.out (out_len hd)) ?_ hvo (d.out.elems_mono himg) fun m' hm' _ _ => safe_ret ?_
  · intro i j _ _ h
    rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
    dsimp only [g] at h
    exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
  · intro j ⟨hj1, hj2, hj3⟩
    have hjB : j - p * d.BLOCK_SIZE < d.BLOCK_SIZE - 0 := by omega
    let i : Idx [d.BLOCK_SIZE - 0] := (⟨j - p * d.BLOCK_SIZE, hjB⟩, ())
    have hgi : g i = j := by simp only [g, i]; omega
    have hei : en i = true := by simp only [en, decide_eq_true_eq]; rw [← hgi] at hj3; exact hj3
    refine ⟨vx.get i, v8, o.get i, ?_, hv8, ?_, ?_⟩
    · have := hx i hei; rwa [hgi] at this
    · have := hm' i hei; rwa [hgi] at this
    · have e1 := hrelu i
      have e2 := h5 i
      have e3 := h6 i
      have e4 := h7 i
      have e5 := hr ()
      have e6 := hq i
      have e7 := h11 i
      have e8 := h12 i
      have e9 := ho i
      simp only [Tensor.get_full, lit_448, lit_m448, lit_one,
        FloatV.litF32_ofPat_zero] at e1 e5 e6 e7 e8 e9
      exact elem hE (hxf i) e1 e2 e3 e4 e5 e6 e7 e8 e9

end Claims.Relu2Fp8Quant
