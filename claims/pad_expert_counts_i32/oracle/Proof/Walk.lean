import Proof.Sum

/-!
# `pad_expert_counts_i32`: the one program

The launch is one program over `NE_POW2` lanes; lane `l` is expert `l`, enabled for
`l < num_experts`. The generated `gen_pad_expert_counts_kernel`, walked line by line:

1. the masked load of `counts` (`other=0`): an expert's lane holds its count, every other lane `0`;
2. `(c + BLOCK_E - 1) // BLOCK_E` (defined on every lane: `BLOCK_E > 0`) and `* BLOCK_E`, exact in
   `int32`: an expert's lane holds `pad e`;
3. `tl.where(m, padded, 0)` and `tl.sum`: the wrapping `int32` sum is `padSum` (`foldAll_toInt`,
   below `2^31` by `room`), and `slack = all_tokens - padSum`;
4. `tl.where(i == num_experts - 1, padded + slack, padded)`: lane `num_experts - 1` holds
   `pad (E - 1) + all_tokens - padSum`, which fits `int32`;
5. the masked store of `out`.
-/

namespace Claims.PadExpertCounts

open TVA

variable {d : Inst}

/-- The program reads the experts' counts. -/
def Rd (d : Inst) : Set Int := d.cnt.elems {j | j < d.E}

/-- The program writes the experts' entries of `out`. -/
def Wd (d : Inst) : Set Int := d.out.elems {j | j < d.E}

/-- What `out[j]` holds: the padded count, plus the slack for the last expert. -/
def val (d : Inst) (cv : Nat → I32) (j : Nat) : ℤ :=
  if j + 1 = d.E then pad d cv j + d.A - padSum d cv else pad d cv j

/-- After the program, every expert's entry of `out` holds `val`. -/
def Qf (d : Inst) (cv : Nat → I32) (m : Mem) : Prop :=
  ∀ j, j < d.E → ∃ r, m.read .i32 (d.out.ptr (j : Int)).addr = some r ∧ r.toInt = val d cv j

theorem P_le (hd : d.ok) : d.P ≤ 2 ^ 20 := by
  have h := (hd.blocks [d.P] (List.mem_singleton_self _)).2
  simpa using h

theorem B_lt (hd : d.ok) : d.B < 2 ^ 31 := by
  have h := hd.translated
  simp only [Translated.Claims.PadExpertCounts.pad_expert_counts_kernel_ok,
    Translated.Claims.PadExpertCounts.gen_pad_expert_counts_kernel_ok] at h
  exact h.2

/-- Lane `l` of `tl.arange(0, NE_POW2)` has value `l`. -/
theorem arange_val (hd : d.ok) (i : Idx [d.P]) : ((tl.arange 0 d.P).get i).toInt = (i.1.val : ℤ) := by
  rcases i with ⟨i, ⟨⟩⟩
  exact IntV.I32.toInt_tl_arange (le_trans (P_le hd) (by norm_num)) i

theorem E_val (hd : d.ok) : (IntV.ofNat d.E : I32).toInt = d.E :=
  IntV.I32.toInt_ofNat hd.E_int32

theorem Bv_val (hd : d.ok) : (IntV.ofNat d.B : I32).toInt = d.B :=
  IntV.I32.toInt_ofNat (B_lt hd)

/-- The mask `i < num_experts`. -/
theorem mask_val (hd : d.ok) (i : Idx [d.P]) :
    (Tensor.lt (tl.arange 0 d.P) (bc (IntV.ofNat d.E : I32) : Tensor [d.P] I32)).get i =
      decide (i.1.val < d.E) := by
  rw [Tensor.get_lt, IntV.lt_eq, arange_val hd i, Tensor.get_full, E_val hd]
  simp only [Nat.cast_lt]

/-- The lanes of a load or store at `ptr + tl.arange(0, NE_POW2)` under the mask are the experts'
elements. -/
theorem addrs {dt : DType} (hd : d.ok) (b : Buf dt) :
    b.Addrs (tl.addrs (b.ptr 0 + tl.arange 0 d.P)
      (some (Tensor.lt (tl.arange 0 d.P) (bc (IntV.ofNat d.E : I32) : Tensor [d.P] I32))))
      (fun i => i.1.val) (fun i => decide (i.1.val < d.E)) := by
  refine Buf.addrs_of_get b (fun i => mask_val hd i) (fun i _ => ?_)
  show (b.ptr 0).offset _ = _
  rw [arange_val hd i, Buf.ptr_offset, zero_add]

theorem img_sub :
    Buf.img (s := [d.P - 0]) (fun i => i.1.val) (fun i => decide (i.1.val < d.E)) ⊆ {j | j < d.E} := by
  rintro _ ⟨i, h, rfl⟩; simpa using h

theorem cnt_len (hd : d.ok) : d.E ≤ d.cnt.len := by
  have := hd.cnt_fits (d.E - 1) (by have := hd.e_pos; omega); simp only [cntIdx] at this
  have := hd.e_pos; omega

theorem out_len (hd : d.ok) : d.E ≤ d.out.len := by
  have := hd.out_fits (d.E - 1) (by have := hd.e_pos; omega); simp only [outIdx] at this
  have := hd.e_pos; omega

theorem sf {x : ℤ} (h1 : -2 ^ 31 ≤ x) (h2 : x < 2 ^ 31) : IntV.SFits 32 x :=
  IntV.I32.sfits h1 h2

set_option maxHeartbeats 1000000 in
theorem safe_program (hd : d.ok) {init : Mem} {cv : Nat → I32}
    (hvc : d.cnt.Valid init) (hvo : d.out.Valid init)
    (hcv : ∀ i, i < d.E → init.read .i32 (d.cnt.ptr (cntIdx d i)).addr = some (cv i))
    (hA : Assumes d cv) (E : Env) (c : Ctx) :
    Safe E (Rd d) (Wd d) (fun _ m => Qf d cv m) init ((model d).body c) := by
  have hB := B_pos hd
  have hBl := B_lt hd
  have hE1 := hd.e_pos
  have hEi := hd.E_int32
  have hAi := hd.A_int32
  have hpl := padSum_le hd hA
  have hplt := padSum_lt hd hA
  have hroom := hd.room
  have hNE : (d.N : ℤ) + d.B < 2 ^ 31 := by
    have : d.B ≤ d.E * d.B := Nat.le_mul_of_pos_left _ hE1
    have : d.N + d.B < 2 ^ 31 := by omega
    exact_mod_cast this
  simp only [model, Translated.Claims.PadExpertCounts.pad_expert_counts_kernel,
    Translated.Claims.PadExpertCounts.gen_pad_expert_counts_kernel]
  -- line 42: the masked load, `other=0`
  refine safe_load_buf d.cnt (addrs hd d.cnt) (fun i hi => by
      simp only [decide_eq_true_eq] at hi; exact lt_of_lt_of_le hi (cnt_len hd)) hvc
    (d.cnt.elems_mono img_sub) fun v hv1 hv0 => ?_
  have hlane : ∀ i : Idx [d.P], (v.get i).toInt = if i.1.val < d.E then (cv i.1.val).toInt else 0 := by
    intro i
    by_cases h : i.1.val < d.E
    · have h1 := hv1 i (by simpa using h)
      have h2 := hcv _ h
      simp only [cntIdx] at h2
      rw [h1] at h2
      rw [Option.some.inj h2]; simp [h]
    · have := hv0 i (by simpa using h) _ rfl
      rw [this, Tensor.get_full]; simp [h, IntV.toInt_ofInt_zero]
  have hc0 : ∀ i : Idx [d.P], 0 ≤ (v.get i).toInt ∧ (v.get i).toInt ≤ d.N := by
    intro i
    rw [hlane i]
    split_ifs with h
    · exact ⟨hA.cnt_nonneg _ h, cnt_le_N hA h⟩
    · exact ⟨le_rfl, by positivity⟩
  -- the lanes of `c + BLOCK_E - 1`
  set x : Tensor [d.P] I32 := (v + (bc (IntV.ofNat d.B : I32) : Tensor [d.P] I32)) -
    (bc (IntV.ofInt 1 : I32) : Tensor [d.P] I32) with hx
  have hxv : ∀ i, (x.get i).toInt = (v.get i).toInt + d.B - 1 := by
    intro i
    have h0 := hc0 i
    have ha : ((v + (bc (IntV.ofNat d.B : I32) : Tensor [d.P] I32)).get i).toInt = (v.get i).toInt + d.B :=
      IntV.toInt_add rfl (Bv_val hd) (sf (by omega) (by omega))
    exact IntV.toInt_sub ha (IntV.toInt_ofInt_one (by norm_num)) (sf (by omega) (by omega))
  -- line 43: `//` by `BLOCK_E > 0`
  refine safe_idiv (fun i => ?_) fun rd hrd => ?_
  · obtain ⟨q, hq, -⟩ := IntV.div?_of_nonneg (a := x.get i)
      (b := (bc (IntV.ofNat d.B : I32) : Tensor [d.P] I32).get i)
      (by rw [hxv i]; have := hc0 i; omega) (by rw [Tensor.get_full, Bv_val hd]; exact hB)
    exact ⟨q, hq⟩
  -- the padded lanes
  have hpadv : ∀ i : Idx [d.P], ((rd * (bc (IntV.ofNat d.B : I32) : Tensor [d.P] I32)).get i).toInt =
      ((v.get i).toInt + d.B - 1) / d.B * d.B := by
    intro i
    have h0 := hc0 i
    have hq : (rd.get i).toInt = ((v.get i).toInt + d.B - 1) / d.B := by
      rw [IntV.toInt_of_div? (hrd i) (by rw [hxv i]; omega)
        (by rw [Tensor.get_full, Bv_val hd]; exact hB), hxv i, Tensor.get_full, Bv_val hd]
    have hle := Int.ediv_mul_le ((v.get i).toInt + d.B - 1) (Int.ne_of_gt hB)
    have hge : 0 ≤ ((v.get i).toInt + d.B - 1) / d.B * d.B :=
      mul_nonneg (Int.ediv_nonneg (by omega) hB.le) hB.le
    exact IntV.toInt_mul hq (Bv_val hd) (sf (by omega) (by omega))
  -- line 44: `tl.where(m, padded, 0)`
  set p2 : Tensor [d.P] I32 := tl.where
    (Tensor.lt (tl.arange 0 d.P) (bc (IntV.ofNat d.E : I32) : Tensor [d.P] I32))
    (rd * (bc (IntV.ofNat d.B : I32) : Tensor [d.P] I32)) (bc (IntV.ofInt 0 : I32)) with hp2
  have hp2v : ∀ i : Idx [d.P], (p2.get i).toInt = if i.1.val < d.E then pad d cv i.1.val else 0 := by
    intro i
    simp only [hp2, tl.where, Tensor.get_where, mask_val hd i]
    by_cases h : i.1.val < d.E
    · simp only [h, decide_true, ↓reduceIte]
      rw [hpadv i, hlane i]; simp only [h, ↓reduceIte]; rfl
    · simp only [h, decide_false, Bool.false_eq_true, ↓reduceIte, Tensor.get_full,
        IntV.toInt_ofInt_zero]
  -- line 47: `tl.sum`
  have hsum : (Tensor.foldAll (· + ·) (0 : I32) p2).toInt = padSum d cv := by
    have hf := foldAll_toInt p2 (fun l => if l < d.E then pad d cv l else 0)
      (fun l => hp2v (l, ())) (fun l _ => by
        split_ifs with h
        · exact (pad_bounds hd (hA.cnt_nonneg l h)).1
        · exact le_rfl) ?_
    · rw [hf]
      rw [← Finset.sum_range_add_sum_Ico _ hd.e_le]
      have h2 : ∑ l ∈ Finset.Ico d.E d.P, (if l < d.E then pad d cv l else 0) = 0 :=
        Finset.sum_eq_zero fun l hl => by
          simp only [Finset.mem_Ico] at hl; simp [show ¬ l < d.E by omega]
      rw [h2, add_zero]
      exact Finset.sum_congr rfl fun l hl => by simp [Finset.mem_range.mp hl]
    · rw [← Finset.sum_range_add_sum_Ico _ hd.e_le]
      have h2 : ∑ l ∈ Finset.Ico d.E d.P, (if l < d.E then pad d cv l else 0) = 0 :=
        Finset.sum_eq_zero fun l hl => by
          simp only [Finset.mem_Ico] at hl; simp [show ¬ l < d.E by omega]
      rw [h2, add_zero]
      have : ∑ l ∈ Finset.range d.E, (if l < d.E then pad d cv l else 0) = padSum d cv :=
        Finset.sum_congr rfl fun l hl => by simp [Finset.mem_range.mp hl]
      rw [this]; exact hplt
  have hslack : ((IntV.ofNat d.A : I32) - Tensor.foldAll (· + ·) (0 : I32) p2).toInt =
      d.A - padSum d cv :=
    IntV.toInt_sub (IntV.I32.toInt_ofNat hAi) hsum (sf (by omega) (by omega))
  have hEm1 : ((IntV.ofNat d.E : I32) - IntV.ofInt 1).toInt = (d.E : ℤ) - 1 :=
    IntV.toInt_sub (E_val hd) (IntV.toInt_ofInt_one (by norm_num)) (sf (by omega) (by omega))
  -- line 48: the last expert takes the slack; line 49: the store
  refine safe_last ?_
  refine safe_store_buf d.out (addrs hd d.out) (fun i hi => by
      simp only [decide_eq_true_eq] at hi; exact lt_of_lt_of_le hi (out_len hd))
    (fun i j _ _ h => by
      rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩; simp only at h; rw [Fin.ext h]) hvo
    (d.out.elems_mono img_sub) fun m' hm' _ _ => safe_ret ?_
  intro j hj
  have hjP : j < d.P := lt_of_lt_of_le hj hd.e_le
  refine ⟨_, hm' (⟨j, hjP⟩, ()) (by simpa using hj), ?_⟩
  show IntV.toInt (if IntV.eq ((tl.arange 0 d.P).get (⟨j, hjP⟩, ())) (IntV.ofNat d.E - IntV.ofInt 1)
    then p2.get (⟨j, hjP⟩, ()) + (IntV.ofNat d.A - Tensor.foldAll (· + ·) (0 : I32) p2)
    else p2.get (⟨j, hjP⟩, ())) = _
  rw [IntV.eq_eq]; erw [arange_val hd (⟨j, hjP⟩, ())]; rw [hEm1]
  have hpj := hp2v (⟨j, hjP⟩, ())
  simp only [hj, ↓reduceIte] at hpj
  unfold val
  by_cases hl : j + 1 = d.E
  · have hc : ((j : ℕ) : ℤ) = (d.E : ℤ) - 1 := by omega
    simp only [hc, decide_true, ↓reduceIte, hl]
    have hpb := pad_bounds hd (hA.cnt_nonneg j hj)
    -- `pad (E - 1) + A - padSum = A - (the other padded counts)`, which fits
    have hrest : pad d cv j ≤ padSum d cv := by
      unfold padSum
      exact Finset.single_le_sum (f := fun e => pad d cv e)
        (fun i hi => (pad_bounds hd (hA.cnt_nonneg i (Finset.mem_range.mp hi))).1)
        (Finset.mem_range.mpr hj)
    rw [IntV.toInt_add hpj hslack (sf (by omega) (by omega))]
    ring
  · have hc : ¬ ((j : ℕ) : ℤ) = (d.E : ℤ) - 1 := by omega
    simp only [hc, decide_false, Bool.false_eq_true, ↓reduceIte, hl]
    exact hpj

end Claims.PadExpertCounts
