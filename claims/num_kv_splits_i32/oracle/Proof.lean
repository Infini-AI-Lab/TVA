import Proof.Body

/-!
# The proof of `num_kv_splits_i32`

The launch is one program. It reads the batch's lengths (`Rd`) and writes the output's first
`num_seq · num_group` elements (`Wout`) and, with `uneven_batch`, its element `0` (`Wu`), so
`correct_of_safe` applies with a single program. The plan:

1. `Proof/Consts.lean`: the `float32` constants `64.0`, `1.0` and small integers are exact;
2. `Proof/Float.lean`: the `float32` lines give a value at least `C` and within `C·2^-17` of
   `C · max(log₂(L/64), 1)` (`core_chain`, from `DivFull` and `Log2F32`), whose truncation
   satisfies `CoreOk`;
3. `Proof/Defs.lean`: footprints, the post-condition, the folds of `max` and `min`, the lengths'
   bounds;
4. `Proof/Ints.lean`: `tl.cdiv` without wrapping (`safe_cdiv`) and the bounds of the chunk sizes;
5. `Proof/Loads.lean`: the two loads and the values of `tl.max`, `tl.min`;
6. `Proof/Tail.lean`: value facts and the rules the walk uses (`safe_cdiv_s`, `ps_bind`, the
   load facts);
7. `Proof/Loop.lean`: the store loop `gen_<sig>_L107`, trip `t` writing the elements
   `j ≡ t (mod num_group)`;
8. `Proof/Body.lean`: the walk (`safe_program`) over the generated code of `model`, one case per
   signature (`int64`/`int32` lengths, with/without `uneven_batch`).
-/

namespace Claims.NumKvSplits

open TVA

/-- **The claim.** The one program is safe (`safe_program`) with the footprints `Rd` and
`Wu ∪ Wout`, which are disjoint; its memory gives `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvs, hvo, hvu, sq, hsq, hass⟩ := hpre
  have hsize : (launch d).size = 1 := by simp [launch]
  have hRW : Disjoint (Rd d) (Wu d ∪ Wout d) := by
    refine Disjoint.union_right ?_ ?_
    · unfold Wu
      split_ifs with hu
      · exact (hd.uneven_seq_disj hu).symm
      · exact Set.disjoint_empty _
    · exact hd.out_seq_disj.symm
  refine correct_of_safe (fun _ => Rd d) (fun _ => Wu d ∪ Wout d) (fun _ m => Qf d sq m) ?_
    (fun i => safe_program hd hvs hvo hvu hsq hass hP _) ?_ (fun _ => hRW) ?_
  · exact Launch.valid_grid1 hd.grid_x hd.blocks
  · intro i j hij
    exact absurd (Fin.ext (by have := i.isLt; have := j.isLt; omega)) hij
  · intro fin hloc hfr
    obtain ⟨m, ⟨⟨E, hcore, hout⟩, hu⟩, hagree⟩ := hloc ⟨0, by rw [hsize]; norm_num⟩
    -- the final values of the output and of `uneven_batch`
    choose! ov hov hovv using hout
    have hfin_out : ∀ j, j < d.S * d.G →
        fin.read .i32 (d.out.ptr (j : Int)).addr = some (ov j) := by
      intro j hj
      rw [Mem.read_congr (m₂ := m) fun x hx => hagree x (Or.inr (Or.inr
        (Buf.span_sub_elems d.out (S := outElems d) (mem_outElems hj) hx)))]
      exact hov j hj
    obtain ⟨uv, huv⟩ : ∃ uv : Nat → I32, d.hasUneven = true →
        m.read .i32 (d.uneven.ptr 0).addr = some (uv 0) ∧
          (uv 0).toInt = if minLen d sq < maxLen d sq then 1 else 0 := by
      by_cases hU : d.hasUneven = true
      · obtain ⟨u, hr, hv⟩ := hu hU
        exact ⟨fun _ => u, fun _ => ⟨hr, hv⟩⟩
      · exact ⟨fun _ => 0, fun h => absurd h hU⟩
    refine ⟨sq, ov, uv, hsq, fun i0 hi0 => hfin_out i0 hi0, fun hU i0 hi0 => ?_,
      ⟨⟨E, hcore, fun j hj => hovv j hj⟩, fun hU => (huv hU).2⟩, ?_⟩
    · obtain rfl : i0 = 0 := by omega
      rw [Mem.read_congr (m₂ := m) fun x hx => hagree x (Or.inr (Or.inl (by
        simp only [Wu, hU, ite_true]
        exact Buf.span_sub_elems d.uneven (S := unevenElems d) (j := 0) mem_unevenElems hx)))]
      exact (huv hU).1
    · intro z hz
      exact hfr z fun _ hzW => hz (Or.symm hzW)

end Claims.NumKvSplits
