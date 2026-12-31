import Proof.Defs

/-!
# One program is safe

Program `r` computes `row = r`, `row·n` (`int32`, no wrap by `row_i32`), the lanes
`tl.arange(0, BLOCK)` and the mask `lane < n`; loads row `r` of `partial_max` (`−∞` on masked
lanes) and of `partial_sum` (`+0`); then `tl.max`, `m − m_all`, `tl.exp`, the product, `tl.where`,
`tl.sum`, and the two stores. `Qf` follows from `Softmax.row_max_padded`, `row_max_finite` and
`row_sum_facts`.
-/

set_option maxHeartbeats 4000000

namespace Claims.SoftmaxCombine

open TVA

/-- The claim's `mx` is the row's max `M` when `M` is a finite partial maximum at least every
finite one. -/
theorem mx_eq {d : Inst} {pm : Nat → Nat → F32} {r : Nat} {M : F32} {i0 : Nat} (hi0 : i0 < d.num_splits)
    (hMi0 : M = pm r i0) (hMf : M.isFinite = true)
    (hle : ∀ j, j < d.num_splits → (pm r j).isFinite = true → (pm r j).toReal ≤ M.toReal) :
    mx d pm r = M.toReal := by
  unfold mx
  have hne : Nonempty {j : Nat // j < d.num_splits ∧ (pm r j).isFinite = true} :=
    ⟨⟨i0, hi0, hMi0 ▸ hMf⟩⟩
  apply le_antisymm
  · exact ciSup_le fun j => hle j.val j.property.1 j.property.2
  · have hb : BddAbove (Set.range fun j : {j : Nat // j < d.num_splits ∧ (pm r j).isFinite = true} =>
        (fun j : Nat => (pm r j).toReal) j.val) := ⟨M.toReal, by
      rintro _ ⟨j, rfl⟩; exact hle j.val j.property.1 j.property.2⟩
    have := le_ciSup hb ⟨i0, hi0, hMi0 ▸ hMf⟩
    simp only at this
    rw [hMi0]; exact this

/-- **One program.** -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (p : Fin (launch d).size) :
    Safe ((launch d).env P) (Rf d p) (Wf d p) (fun _ m => Qf d init p m) init
      ((model d).body ((launch d).ctx p)) := by
  have hp : (p : Nat) < d.R := lt_of_lt_of_eq p.isLt (launch_size d)
  have hrow := hd.row_i32
  have hpm_len := hd.pm_len
  have hps_len := hd.ps_len
  obtain ⟨r, hrdef⟩ : ∃ r : Nat, r = (p : Nat) := ⟨_, rfl⟩
  rw [← hrdef] at hp ⊢
  have hn0 : 0 < d.num_splits := hd.n_pos
  have hnB : d.num_splits ≤ d.BLOCK := hd.block_ge
  have hB512 : d.BLOCK ≤ 512 := hd.block_le
  have hB0 : 0 < d.BLOCK := by omega
  have hn31 : d.num_splits < 2 ^ 31 := hd.num_splits_int32
  have hR31 : d.R < 2 ^ 31 := hd.grid_x
  have hrn : r * d.num_splits + d.num_splits ≤ d.R * d.num_splits := by
    have : (r + 1) * d.num_splits ≤ d.R * d.num_splits := Nat.mul_le_mul_right _ hp
    rw [Nat.succ_mul] at this; exact this
  have hrn31 : r * d.num_splits < 2 ^ 31 := by
    have h1 := hrow
    have h2 : ((r : Int) * (d.num_splits : Int)) ≤ ((d.R : Int) - 1) * (d.num_splits : Int) := by
      have : (r : Int) ≤ (d.R : Int) - 1 := by omega
      exact mul_le_mul_of_nonneg_right this (by positivity)
    have : ((r * d.num_splits : Nat) : Int) < 2 ^ 31 := by push_cast; push_cast at h1; linarith
    exact_mod_cast this
  -- the program id and the row's offset
  have hpid : (tl.program_id ((launch d).ctx r) 0).toInt = (r : Int) := by
    rw [tl.program_id, launch_pid0 d hp]
    exact IntV.I32.toInt_ofNat (by omega)
  have hnv : (IntV.ofNat d.num_splits : I32).toInt = (d.num_splits : Int) := IntV.I32.toInt_ofNat hn31
  have hoff : (tl.program_id ((launch d).ctx r) 0 * (IntV.ofNat d.num_splits : I32)).toInt = ((r * d.num_splits : Nat) : Int) :=
    IntV.I32.mul_nat hpid hnv (by omega)
  have hlane : ∀ l : Idx [d.BLOCK], ((tl.arange 0 d.BLOCK).get l).toInt = (l.1.val : Int) := by
    rintro ⟨l, ⟨⟩⟩
    exact IntV.I32.toInt_tl_arange (by show d.BLOCK ≤ 2 ^ 31; omega) l
  have hmask : ∀ l : Idx [d.BLOCK], (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32)).get l =
      decide (l.1.val < d.num_splits) := by
    intro l
    have hbc : ((bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32).get l) = (IntV.ofNat d.num_splits : I32) := rfl
    rw [Tensor.get_lt, hbc, IntV.lt_eq, hlane l, hnv]
    exact decide_eq_decide.mpr Nat.cast_lt
  have hptr : ∀ (b : Buf .f32) (l : Idx [d.BLOCK]),
      (b.ptr 0 + tl.program_id ((launch d).ctx r) 0 * (IntV.ofNat d.num_splits : I32) + tl.arange 0 d.BLOCK).get l =
        b.ptr ((r * d.num_splits + l.1.val : Nat) : Int) := by
    intro b l
    rw [Tensor.get_ptrAdd, Ptr.add_int, hoff, hlane l, Buf.ptr_offset, Buf.ptr_offset]
    congr 1; push_cast; ring
  have himg : ∀ (b : Buf .f32), b.elems (Buf.img (fun l : Idx [d.BLOCK] => r * d.num_splits + l.1.val)
      (fun l : Idx [d.BLOCK] => decide (l.1.val < d.num_splits))) ⊆ b.elems (rowSet d r) := by
    intro b
    refine Buf.elems_mono _ ?_
    rintro k ⟨l, hl, rfl⟩
    exact ⟨l.1.val, of_decide_eq_true hl, rfl⟩
  simp only [model, Translated.Claims.SoftmaxCombine._combine_kernel,
    Translated.Claims.SoftmaxCombine.gen__combine_kernel]
  -- the loads
  refine safe_load_buf d.partial_max (g := fun l : Idx [d.BLOCK] => r * d.num_splits + l.1.val)
    (en := fun l : Idx [d.BLOCK] => decide (l.1.val < d.num_splits))
    (Buf.addrs_of_get d.partial_max hmask (fun l _ => hptr d.partial_max l))
    (fun l hl => by have := of_decide_eq_true hl; have := l.1.isLt; omega) hpre.1
    (fun z hz => Or.inl (himg d.partial_max hz)) fun vm hvm hvm' => ?_
  refine safe_load_buf d.partial_sum (g := fun l : Idx [d.BLOCK] => r * d.num_splits + l.1.val)
    (en := fun l : Idx [d.BLOCK] => decide (l.1.val < d.num_splits))
    (Buf.addrs_of_get d.partial_sum hmask (fun l _ => hptr d.partial_sum l))
    (fun l hl => by have := of_decide_eq_true hl; have := l.1.isLt; omega) hpre.2.1
    (fun z hz => Or.inr (himg d.partial_sum hz)) fun vs hvs hvs' => ?_
  -- the lanes as the claim's values
  have hvmv : ∀ (l : Nat) (hl : l < d.BLOCK), l < d.num_splits → vm.get1 ⟨l, hl⟩ = pmOf d init r l := by
    intro l hl hln
    have := hvm (⟨l, hl⟩, ()) (decide_eq_true hln)
    simp only [pmOf, partial_maxIdx]
    rw [this]; rfl
  have hvmm : ∀ (l : Nat) (hl : l < d.BLOCK), ¬ l < d.num_splits → vm.get1 ⟨l, hl⟩ = FloatV.negInf := by
    intro l hl hln
    have := hvm' (⟨l, hl⟩, ()) (decide_eq_false hln) _ rfl
    rw [← FloatV.litF32_negInf]; exact this
  have hvsv : ∀ (l : Nat) (hl : l < d.BLOCK), l < d.num_splits → vs.get1 ⟨l, hl⟩ = psOf d init r l := by
    intro l hl hln
    have := hvs (⟨l, hl⟩, ()) (decide_eq_true hln)
    simp only [psOf, partial_sumIdx]
    rw [this]; rfl
  -- the arithmetic
  refine safe_maxAll hB0 true fun mxv hmx => ?_
  refine safe_sub fun t ht => ?_
  refine safe_math (fun _ => hP.mathTotal _ _ _) fun e he => ?_
  refine safe_mul fun pv hpv => ?_
  refine safe_sum hB0 fun S hS => ?_
  -- the stores
  have hpmax : d.row_max.ptr 0 + tl.program_id ((launch d).ctx r) 0 = d.row_max.ptr (r : Int) := by
    rw [Ptr.add_int, hpid, Buf.ptr_offset, zero_add]
  have hpsum : d.row_sum.ptr 0 + tl.program_id ((launch d).ctx r) 0 = d.row_sum.ptr (r : Int) := by
    rw [Ptr.add_int, hpid, Buf.ptr_offset, zero_add]
  rw [hpmax, hpsum]
  have hmaxlen : r < d.row_max.len := by have := hd.row_max_fits r hp; simpa [row_maxIdx] using this
  have hsumlen : r < d.row_sum.len := by have := hd.row_sum_fits r hp; simpa [row_sumIdx] using this
  have hdisj : Disjoint (Mem.span .f32 (d.row_max.ptr (r : Int)).addr)
      (Mem.span .f32 (d.row_sum.ptr (r : Int)).addr) := by
    have h := hd.row_max_row_sum_disj.mono (d.row_max.elems_mono (single_sub_max hp))
      (d.row_sum.elems_mono (single_sub_sum hp))
    exact h.mono (d.row_max.span_sub_elems (Set.mem_singleton r)) (d.row_sum.span_sub_elems (Set.mem_singleton r))
  refine safe_store1 (Buf.writable d.row_max hpre.2.2.1 hmaxlen)
    (fun x hx => Or.inl (d.row_max.span_sub_elems (Set.mem_singleton r) hx)) fun m1 hm1 hfr1 => ?_
  refine safe_last ?_
  have hw2 : m1.Writable .f32 (d.row_sum.ptr (r : Int)).addr := by
    rw [Mem.writable_congr (fun x hx => hfr1 x (Set.disjoint_right.mp hdisj hx))]
    exact Buf.writable d.row_sum hpre.2.2.2 hsumlen
  refine safe_store1 hw2 (fun x hx => ⟨Or.inr (d.row_sum.span_sub_elems (Set.mem_singleton r) hx),
    Set.disjoint_right.mp hdisj hx⟩) fun m2 hm2 hfr2 => safe_ret ?_
  have hm2max : m2.read .f32 (d.row_max.ptr (r : Int)).addr = some mxv := by
    rw [Mem.read_congr (fun x hx => hfr2 x (Set.disjoint_left.mp hdisj hx))]
    exact hm1
  refine ⟨mxv, S, hm2max, hm2, ?_, ?_⟩
  · -- the max
    intro hok
    obtain ⟨⟨j, hj, hj'⟩, hle⟩ := Softmax.row_max_padded b32_reg Format.binary32_ieee
      (B := d.BLOCK) (n := d.num_splits) (pm := pmOf d init r) hn0 hnB
      (mv := fun j => if h : j < d.BLOCK then vm.get1 ⟨j, h⟩ else default)
      (fun j hj => by simp only [dite_eq_left (lt_of_lt_of_le hj hnB)]; exact hvmv j _ hj)
      (fun j h1 h2 => by simp only [dite_eq_left h2]; exact hvmm j h2 (by omega))
      hmx (fun j hj => hok j hj)
    exact ⟨⟨j, hj, Or.inl hj'⟩, hle⟩
  · -- the sum
    intro hok
    obtain ⟨⟨hmok, hfin⟩, hall⟩ := hok
    obtain ⟨hmx', hle⟩ := Softmax.row_max_padded b32_reg Format.binary32_ieee
      (B := d.BLOCK) (n := d.num_splits) (pm := pmOf d init r) hn0 hnB
      (mv := fun j => if h : j < d.BLOCK then vm.get1 ⟨j, h⟩ else default)
      (fun j hj => by simp only [dite_eq_left (lt_of_lt_of_le hj hnB)]; exact hvmv j _ hj)
      (fun j h1 h2 => by simp only [dite_eq_left h2]; exact hvmm j h2 (by omega))
      hmx (fun j hj => hmok j hj)
    obtain ⟨hMf, ⟨i0, hi0, hMi0⟩, hMle⟩ := row_max_finite hmx' hle (fun j hj => hmok j hj) hfin
    have hok' : ∀ j, j < d.num_splits → ((pmOf d init r j).isFinite = true ∨ pmOf d init r j = FloatV.negInf) ∧
        ((pmOf d init r j).isFinite = true → |(pmOf d init r j).toReal| ≤ 2 ^ 126) ∧
        (psOf d init r j).isFinite = true ∧ |(psOf d init r j).toReal| ≤ 2 ^ 64 := by
      intro j hj
      obtain ⟨⟨h1, -⟩, h2, h3⟩ := hall j hj
      refine ⟨hmok j hj, fun hf => ?_, h2, ?_⟩
      · have := (h1 hf).2; exact_mod_cast this
      · exact_mod_cast h3
    obtain ⟨hSf, hSerr⟩ := row_sum_facts hP hn0 hnB hB512 (pm := pmOf d init r) (ps := psOf d init r)
      (xv := fun j => if h : j < d.BLOCK then
        (tl.where (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32)) pv
          (bc (FloatV.litF32 (FloatV.ofPat 0) : F32) : Tensor [d.BLOCK] F32)).get1 ⟨j, h⟩ else default)
      hMf ⟨i0, hi0, hMi0⟩ hMle hok'
      (fun j hj => by
        have hjB := lt_of_lt_of_le hj hnB
        refine ⟨t.get1 ⟨j, hjB⟩, e.get1 ⟨j, hjB⟩, ?_, he (⟨j, hjB⟩, ()), ?_⟩
        · have := ht (⟨j, hjB⟩, ())
          rw [show vm.get (⟨j, hjB⟩, ()) = vm.get1 ⟨j, hjB⟩ from rfl, hvmv j hjB hj] at this
          exact this
        · simp only [dite_eq_left hjB]
          have hw : (tl.where (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32)) pv
              (bc (FloatV.litF32 (FloatV.ofPat 0) : F32) : Tensor [d.BLOCK] F32)).get1 ⟨j, hjB⟩ =
              pv.get1 ⟨j, hjB⟩ := by
            show (if _ then _ else _) = _
            rw [show (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32)).get
              (⟨j, hjB⟩, ()) = decide (j < d.num_splits) from hmask (⟨j, hjB⟩, ()), decide_eq_true hj]
            rfl
          rw [hw]
          have := hpv (⟨j, hjB⟩, ())
          rw [show vs.get (⟨j, hjB⟩, ()) = vs.get1 ⟨j, hjB⟩ from rfl, hvsv j hjB hj] at this
          exact this)
      (fun j h1 h2 => by
        simp only [dite_eq_left h2]
        show (if _ then _ else _) = _
        rw [show (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.num_splits : I32) : Tensor [d.BLOCK] I32)).get
          (⟨j, h2⟩, ()) = decide (j < d.num_splits) from hmask (⟨j, h2⟩, ()), decide_eq_false (by omega)]
        exact FloatV.litF32_ofPat_zero)
      hS
    have hmxe : mx d (pmOf d init) r = mxv.toReal := mx_eq hi0 hMi0 hMf hMle
    refine ⟨hSf, ?_⟩
    unfold ref wt sabs tolW tolS tol0
    rw [hmxe]
    exact hSerr

end Claims.SoftmaxCombine
