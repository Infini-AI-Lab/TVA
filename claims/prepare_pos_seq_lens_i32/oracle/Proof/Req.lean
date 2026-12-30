import Proof.Pos
import Proof.Pad

/-!
# `prepare_pos_seq_lens_i32`: a request's program

Program `r < N` loads `idx_mapping[r]`, the slot's `num_computed_tokens`, `query_start_loc[r]`
and `query_start_loc[r + 1]`, stores `seq_lens[r]`, then runs the positions loop
(`Proof/Pos.lean`).
-/

namespace Claims.PreparePosSeqLens

open TVA

/-- The program of a request (source lines 73-87), its `program_id` `req_id`. -/
def reqProg (d : Inst) (req_id : I32) : Prog Unit := do
  let req_state_idx ← tl.load1 (d.idx_mapping.ptr 0 + req_id)
  let num_computed_tokens ← tl.load1 (d.num_computed_tokens.ptr 0 + req_state_idx)
  let start ← tl.load1 (d.query_start_loc.ptr 0 + req_id)
  let end_ ← tl.load1 (d.query_start_loc.ptr 0 + req_id + (1 : I32))
  let query_len := end_ - start
  let seq_len := num_computed_tokens + query_len
  tl.store1 (d.seq_lens.ptr 0 + req_id) seq_len
  posProg d num_computed_tokens start query_len

/-- The model's program, by cases on the branch of line 66. -/
theorem body_eq (d : Inst) (c : Ctx) :
    (model d).body c =
      if (tl.program_id c 0).eq (tl.num_programs c 0 - (1 : I32)) then
        padProg d (tl.num_programs c 0 - (1 : I32))
      else reqProg d (tl.program_id c 0) := rfl

/-- **A request's program is safe**: it reads its entries of the inputs, writes `seq_lens[r]`
and its tokens of `pos`, and leaves `QReq`. -/
theorem safe_req {d : Inst} (hd : d.ok) {init : Mem} (hpre : PreF d init) (E : Env) (r : Nat)
    (hr : r < d.N) :
    Safe E (R d init r) (W d init r) (fun _ m => Q d init r m) init (reqProg d (IntV.ofNat r)) := by
  have hVp := hpre.Vp; have hVs := hpre.Vs; have hVi := hpre.Vi; have hVq := hpre.Vq
  have hVc := hpre.Vc; have hq0 := hpre.q0; have hqN := hpre.qN; have hq22 := hpre.q22
  have hslot := hpre.slot; have hctx := hpre.ctx
  have hN := hd.grid_x
  have hr31 : r < 2 ^ 31 := by omega
  have hr1 : r + 1 < 2 ^ 31 := by omega
  simp only [R, W, Q, hr, ↓reduceIte]
  -- the bounds of the request's window
  have hqa : 0 ≤ qslM d init r := le_trans hq0 (qsl_le hpre 0 r (by omega) (by omega))
  have hqb : qslM d init r ≤ qslM d init (r + 1) := qsl_le hpre r (r + 1) (by omega) (by omega)
  have hqc : qslM d init (r + 1) ≤ qslM d init d.N := qsl_le hpre (r + 1) d.N (by omega) (by omega)
  obtain ⟨hs0, hs1⟩ := hslot r hr
  obtain ⟨hc0, hc1⟩ := hctx r hr
  -- the slot, the computed tokens and the window as natural numbers
  obtain ⟨sl, hsl⟩ : ∃ sl : Nat, (sl : Int) = slotM d init r := ⟨_, Int.toNat_of_nonneg hs0⟩
  obtain ⟨S, hS⟩ : ∃ S : Nat, (S : Int) = qslM d init r := ⟨_, Int.toNat_of_nonneg hqa⟩
  obtain ⟨Qn, hQn⟩ : ∃ Q : Nat, (Q : Int) = qlenM d init r :=
    ⟨_, Int.toNat_of_nonneg (by simp only [qlenM]; omega)⟩
  obtain ⟨C, hC⟩ : ∃ C : Nat, (C : Int) = computedM d init r := ⟨_, Int.toNat_of_nonneg hc0⟩
  have hqlen : qlenM d init r = qslM d init (r + 1) - qslM d init r := rfl
  have hslen : sl < d.num_computed_tokens.len := by omega
  -- line 73
  have hil : r < d.idx_mapping.len := by have := idx_len hd; omega
  obtain ⟨v0, hv0⟩ := Buf.read_some d.idx_mapping hVi hil
  refine safe_load1 (v0 := v0) (by rw [ptr_zero_add _ r hr31]; exact hv0) ?_ ?_
  · intro x hx
    rw [ptr_zero_add _ r hr31] at hx
    exact Or.inl (Or.inl (Buf.span_sub_elems _ (Set.mem_singleton r) hx))
  have hv0v : v0.toInt = (sl : Int) := by rw [hsl, slotM, rd64_of_read hv0]
  -- line 74
  obtain ⟨v1, hv1⟩ := Buf.read_some d.num_computed_tokens hVc hslen
  have hp1 : (d.num_computed_tokens.ptr 0 + v0).addr = (d.num_computed_tokens.ptr (sl : Int)).addr := by
    rw [Buf.ptr_zero_add_int _ rfl, hv0v]
  refine safe_load1 (v0 := v1) (by rw [hp1]; exact hv1) ?_ ?_
  · intro x hx
    rw [hp1] at hx
    exact Or.inr (Buf.span_sub_elems (S := {j : Nat | (j : Int) = slotM d init r}) _ hsl hx)
  have hv1v : v1.toInt = (C : Int) := by
    rw [hC, computedM, ← hsl, rd32_of_read hv1]
  -- line 76
  have hql : r + 1 < d.query_start_loc.len := by have := qsl_len hd; omega
  obtain ⟨v2, hv2⟩ := Buf.read_some d.query_start_loc hVq (i := r) (by omega)
  refine safe_load1 (v0 := v2) (by rw [ptr_zero_add _ r hr31]; exact hv2) ?_ ?_
  · intro x hx
    rw [ptr_zero_add _ r hr31] at hx
    exact Or.inl (Or.inr (Buf.span_sub_elems _ (Set.mem_insert r _) hx))
  have hv2v : v2.toInt = (S : Int) := by rw [hS, qslM, rd32_of_read hv2]
  -- line 77
  obtain ⟨v3, hv3⟩ := Buf.read_some d.query_start_loc hVq hql
  have hp3 : (d.query_start_loc.ptr 0 + (IntV.ofNat r : I32) + (1 : I32)).addr =
      (d.query_start_loc.ptr ((r + 1 : Nat) : Int)).addr := by
    rw [Ptr.add_int, Ptr.add_int, toInt_1, IntV.I32.toInt_ofNat hr31, Buf.ptr_offset,
      Buf.ptr_offset, zero_add]
    push_cast; rfl
  refine safe_load1 (v0 := v3) (by rw [hp3]; exact hv3) ?_ ?_
  · intro x hx
    rw [hp3] at hx
    exact Or.inl (Or.inr (Buf.span_sub_elems (S := {r, r + 1}) _ (by simp) hx))
  have hv3v : v3.toInt = ((S + Qn : Nat) : Int) := by
    have h3 : qslM d init (r + 1) = v3.toInt := rd32_of_read hv3
    push_cast
    omega
  -- line 78
  have hqv : (v3 - v2).toInt = (Qn : Int) := by
    have := IntV.I32.sub_nat hv3v hv2v (by omega) (by omega)
    rw [this, Nat.add_sub_cancel_left]
  -- line 80
  have hsv : (v1 + (v3 - v2)).toInt = ((C + Qn : Nat) : Int) :=
    IntV.I32.add_nat hv1v hqv (by omega)
  -- line 81
  have hpS : (d.seq_lens.ptr 0 + (IntV.ofNat r : I32)).addr = (d.seq_lens.ptr (r : Int)).addr :=
    ptr_zero_add _ r hr31
  have hsr : r < d.seq_lens.len := by have := sl_N hd; omega
  refine safe_store1 (by rw [hpS]; exact Buf.writable _ hVs hsr) ?_ fun m' hm' hfr' => ?_
  · intro x hx
    rw [hpS] at hx
    exact Or.inl (Buf.span_sub_elems _ (Set.mem_singleton r) hx)
  rw [hpS] at hm' hfr'
  -- the positions loop
  have hSQ : S + Qn ≤ d.pos.len := by omega
  have hSQT : S + Qn ≤ d.T := by have := hpre.qT; omega
  have hspan_pos : Disjoint (Mem.span .i32 (d.seq_lens.ptr (r : Int)).addr)
      (d.pos.elems {k | S ≤ k ∧ k < S + Qn}) :=
    Disjoint.mono
      (d.seq_lens.span_sub_elems (S := seq_lensElems d) (j := r)
        ⟨r, lt_of_lt_of_le hr (le_max_left _ _), rfl⟩)
      (d.pos.elems_mono (S := {k | S ≤ k ∧ k < S + Qn}) (T := posElems d)
        (fun k hk => ⟨k, by have := hk.2; omega, rfl⟩))
      hd.pos_seq_lens_disj.symm
  have hVp' : d.pos.Valid m' := Buf.valid_of_agree hVp fun x hx => by
    by_cases hxs : x ∈ Mem.span .i32 (d.seq_lens.ptr (r : Int)).addr
    · exact Mem.present_of_read hm' x hxs
    · rw [hfr' x hxs]; exact hVp.2.2.2 x hx
  have hwin : tokElems d init r = {k | S ≤ k ∧ k < S + Qn} := by
    ext k
    simp only [tokElems, Set.mem_ofPred_eq]
    rw [hqlen] at hQn
    omega
  refine Safe.mono (safe_posProg E S Qn C hSQ (by omega) (by omega) v1 v2 (v3 - v2) hv1v hv2v hqv m'
    hVp') ?_ ?_
  · rintro _ m ⟨hpos, hfr⟩
    refine ⟨⟨v1 + (v3 - v2), ?_, ?_⟩, fun j hj => ?_⟩
    · rw [← hm']
      exact Mem.read_congr fun x hx => hfr x (Set.disjoint_left.mp hspan_pos hx)
    · rw [hsv, ← hC, ← hQn]; push_cast; ring
    · have hjQ : j < Qn := by rw [← hQn] at hj; exact_mod_cast hj
      obtain ⟨v, hv, hvv⟩ := hpos j hjQ
      refine ⟨v, ?_, ?_⟩
      · rw [← hS]; push_cast at hv; exact hv
      · rw [hvv, ← hC]; push_cast; ring
  · intro z hz
    rw [← hwin] at hz
    refine ⟨Or.inr hz, fun hzs => ?_⟩
    rw [hpS] at hzs
    have hz2 : z ∈ d.pos.elems {k | S ≤ k ∧ k < S + Qn} := by rwa [hwin] at hz
    exact Set.disjoint_left.mp hspan_pos hzs hz2

end Claims.PreparePosSeqLens
