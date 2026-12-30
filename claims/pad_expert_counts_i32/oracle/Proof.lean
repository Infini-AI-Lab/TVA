import Proof.Walk

/-!
# The proof of `pad_expert_counts_i32`

The launch is one program: it reads the experts' counts (`Rd`) and writes the experts' entries of
`out` (`Wd`), so `correct_of_safe` applies with a single program.

1. `Proof/Sum.lean`: the wrapping `int32` `tl.sum` of nonnegative lanes below `2^31` is their sum
   (`foldAll_toInt`); the padded counts add up to less than `2^31` (`padSum_lt`, from `room`) and
   to at most the host's `all_tokens` (`padSum_le_rows`);
2. `Proof/Walk.lean`: the walk of the generated code (`safe_program`): every expert's entry holds
   its padded count, the last one plus the slack `all_tokens - padSum`;
3. `main`: the entries satisfy `Ensures` (`total` by splitting off the last expert, `no_negative`
   from `padSum_le_rows`), and no byte outside them changes.
-/

namespace Claims.PadExpertCounts

open TVA

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvc, hvo, cv, hcv, hA⟩ := hpre
  have hsize : (launch d).size = 1 := by simp [launch]
  have hWo : Wd d ⊆ d.out.elems (outElems d) := d.out.elems_mono fun j hj => ⟨j, hj, rfl⟩
  have hRc : Rd d ⊆ d.cnt.elems (cntElems d) := d.cnt.elems_mono fun j hj => ⟨j, hj, rfl⟩
  have hRW : Disjoint (Rd d) (Wd d) := (hd.out_cnt_disj.mono hWo hRc).symm
  refine correct_of_safe (fun _ => Rd d) (fun _ => Wd d) (fun _ m => Qf d cv m)
    (Launch.valid_grid1 hd.grid_x hd.blocks) (fun i => safe_program hd hvc hvo hcv hA _ _) ?_
    (fun _ => hRW) ?_
  · intro i j hij
    exact absurd (Fin.ext (by have := i.isLt; have := j.isLt; omega)) hij
  intro fin hloc hfr
  obtain ⟨m, hQ, hagree⟩ := hloc ⟨0, by rw [hsize]; norm_num⟩
  choose! ov hov hovv using hQ
  have hfin : ∀ j, j < d.E → fin.read .i32 (d.out.ptr (j : Int)).addr = some (ov j) := by
    intro j hj
    rw [Mem.read_congr (m₂ := m) fun x hx => hagree x (Or.inr
      (Buf.span_sub_elems d.out (S := {j | j < d.E}) (j := j) hj hx))]
    exact hov j hj
  have hE1 := hd.e_pos
  have hlast : Int.toNat ((d.E : ℤ) - 1) = d.E - 1 := by omega
  have hvlast : (ov (d.E - 1)).toInt = pad d cv (d.E - 1) + d.A - padSum d cv := by
    rw [hovv _ (by omega)]; simp only [val, show d.E - 1 + 1 = d.E by omega, ↓reduceIte]
  refine ⟨cv, ov, hcv, fun i hi => hfin i hi, ⟨fun e he he1 => ?_, ?_, ?_, fun hr => ?_⟩, ?_⟩
  · rw [hovv e he]; simp only [val, show ¬ e + 1 = d.E by omega, ↓reduceIte]
  · rw [hlast, hvlast]
  · have hsplit : ∀ f : ℕ → ℤ, ∑ e ∈ Finset.range d.E, f e
        = ∑ e ∈ Finset.range (d.E - 1), f e + f (d.E - 1) := fun f => by
      conv_lhs => rw [show d.E = d.E - 1 + 1 by omega]
      exact Finset.sum_range_succ f (d.E - 1)
    have hrest : ∑ e ∈ Finset.range (d.E - 1), (ov e).toInt
        = ∑ e ∈ Finset.range (d.E - 1), pad d cv e :=
      Finset.sum_congr rfl fun e he => by
        have he' := Finset.mem_range.mp he
        rw [hovv e (by omega)]; simp only [val, show ¬ e + 1 = d.E by omega, ↓reduceIte]
    rw [hsplit, hrest, hvlast]
    have := hsplit (pad d cv)
    simp only [padSum] at this ⊢
    rw [this]; ring
  · have h := padSum_le_rows hd hA
    rw [hlast, hvlast]; linarith
  · intro z hz
    exact hfr z fun _ hzW => hz (hWo hzW)

end Claims.PadExpertCounts
