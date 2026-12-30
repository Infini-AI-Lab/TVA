import Claim
import TVA.Proof
import Proof.Tail
import Proof.IntFacts
import Proof.Reads

/-!
# One trip of the loop without initial states

`safe_trip_N`: from the invariant before trip `t`, one trip of the translation's loop body is
safe, reads only inputs, writes only slot `t + 1`, and restores the invariant for `t + 1`.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- **One trip without initial states** is safe: from the invariant before trip `t` it reads only
inputs, writes only slot `t + 1`, and restores the invariant for `t + 1`. -/
theorem safe_trip_N {d : Inst} (hd : d.ok) {P : Platform} (hP : Device P) {init : Mem}
    (hpre : Pre d init) (hnoinit : d.hasInit = false) {pm h t : Nat} (hh : h < d.nheads)
    (ht : t < d.nchunks)
    {offs_m : Tensor [BL - 0] I32} {seq_idx_ptr : Ptr .i32}
    {final_ptrs : Tensor [BL - 0] (Ptr .f32)}
    (hoff : ∀ k : Fin BL, (offs_m.get1 k).toInt = ((pm * BL + k : Nat) : Int))
    (hseq : seq_idx_ptr = d.seq_idx.ptr 0)
    (hfp : ∀ k : Fin BL, final_ptrs.get1 k = d.finalst.ptr (finIdx d h (pm * BL + k) : Int))
    {c : I32} (hc : c.toInt = t) {st : StN BL} {m₁ : Mem} (hI : InvN d init pm h t st m₁) :
    Safe ((launch d).env P) (Rin d) (slotW d h pm (t + 1))
      (fun st' m' => InvN d init pm h (t + 1) st' m') m₁
      (Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_none_L162
        (IntV.ofNat d.dim) (IntV.ofNat d.nchunks) (IntV.ofNat d.seqlen) (IntV.ofNat d.chunk)
        (IntV.ofNat (sSc d)) (IntV.ofNat (sSc d)) (IntV.ofNat d.chunk) seq_idx_ptr offs_m final_ptrs
        c st) := by
  obtain ⟨dAp, sptrs, outp, states, prev, lg⟩ := st
  obtain ⟨hagree, hpres, hstate, hsp, hdA, hop, hprev, hdone⟩ := hI
  simp only at hstate hsp hdA hop hprev
  subst hdA
  obtain ⟨hvs, hvd, hvi, hvq, hvc, hvo0, hvf0, seqf, cof, hseqr, hcor, hass⟩ := hpre
  have hch := chunk_pos hd
  have hch31 := chunk_lt hd
  have hdim31 : d.dim < 2 ^ 31 := by have := hd.dim_lt; omega
  have hpresv : ∀ {dt : DType} (b : Buf dt), b.Valid init → b.Valid m₁ := fun b hb =>
    Buf.valid_of_agree hb fun x hx => hpres x (hb.2.2.2 x hx)
  have hvo : d.out.Valid m₁ := hpresv _ hvo0
  have hvf : d.finalst.Valid m₁ := hpresv _ hvf0
  have hmask := mask_lane' (offs_m := offs_m) (pm := pm) hdim31 hoff
  unfold Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_none_L162
  dsimp only
  -- `new_states = tl.load(states_ptrs, ...)`
  refine safe_load_buf d.states (g := fun i : Idx [BL - 0] => stIdx d t h (pm * BL + (i.1 : Nat)))
    (en := fun i : Idx [BL - 0] => decide (pm * BL + (i.1 : Nat) < d.dim))
    (addrs_lane d.states hmask hsp) ?_ (hpresv _ hvs) ?_ fun nw hnw hother => ?_
  · intro i hi
    exact lt_of_lt_of_le (stIdx_lt ht hh (of_decide_eq_true hi)) hd.states_len
  · refine sub_Rin_states ?_
    rintro j ⟨i, hi, rfl⟩
    exact mem_statesElems ht hh (of_decide_eq_true hi)
  have hN : ∀ k : Fin BL, pm * BL + k < d.dim → VV init d →
      (nw.get1 k).isFinite = true ∧ (nw.get1 k).toReal = newVI init d t h (pm * BL + k) := by
    intro k hk hV
    have hr := hnw (k, ()) (decide_eq_true hk)
    rw [read_agree hagree (span_Rin_states (mem_statesElems ht hh hk))] at hr
    exact states_read hV ht hh hk hr
  -- `dA_cs = tl.load(dA_cs_ptr)`
  have hlenA : dAIdx d h t (d.chunk - 1) < d.dA.len := hd.dA_fits h t (d.chunk - 1) hh ht (by omega)
  have hmemA := mem_dAElems hh ht (show d.chunk - 1 < d.chunk by omega)
  refine safe_load1_buf d.dA hlenA (hpresv _ hvd) (span_Rin_dA hmemA) fun q hq => ?_
  rw [read_agree hagree (span_Rin_dA hmemA)] at hq
  have hqD : vD init d h t (d.chunk - 1) = q := Buf.val_of_read hq
  -- `seq_idx_chunk_end = tl.load(seq_idx_ptr + seq_end_off)`
  have hend := end_off_toInt hd hc ht
  have hetok := (endTok_facts hd ht).2.2
  have hsl31 := seqlen_lt hd
  have hendp : seq_idx_ptr + ((((tl.iminimum (Tensor.scalar ((c + (IntV.ofInt 1 : I32)) * IntV.ofNat d.chunk))
      (Tensor.scalar (IntV.ofNat d.seqlen))).item) - (IntV.ofInt 1 : I32)) * (IntV.ofInt 1 : I32)) =
      d.seq_idx.ptr (endTok d t : Nat) := by
    rw [Ptr.add_int, hseq, IntV.I32.mul_nat hend toInt_one (by omega), Buf.ptr_offset]
    simp
  have hmemS := mem_seqElems (d := d) hetok
  refine safe_load1 (v0 := seqf (endTok d t)) ?_ ?_ ?_
  · rw [hendp, read_agree hagree (span_Rin_seqIdx hmemS)]
    exact hseqr _ hetok
  · rw [hendp]; exact span_Rin_seqIdx hmemS
  have hnreq : eReq d t < d.nreq := (eReq_spec hd ht).1
  have hnreq8 := hd.nreq_le
  have he31 : (seqf (endTok d t)).toInt = (eReq d t : Int) := hass.seq_ok _ hetok
  have hsm : IntV.eq (seqf (endTok d t)) prev = true ↔ prevReq d t = eReq d t := by
    rw [IntV.eq_eq, decide_eq_true_eq, hprev, he31]
    omega
  have hn1 : (IntV.ofNat d.nchunks - IntV.ofInt 1 : I32).toInt = ((d.nchunks - 1 : Nat) : Int) :=
    IntV.I32.sub_nat (IntV.I32.toInt_ofNat (nchunks_lt hd)) toInt_one
      (by have := nchunks_pos hd; omega) (nchunks_lt hd)
  have hcond : (IntV.lt c (IntV.ofNat d.nchunks - IntV.ofInt 1) = true) ↔ t + 1 < d.nchunks := by
    rw [IntV.lt_eq, decide_eq_true_eq, hc, hn1]
    omega
  refine safe_math (fn := .exp) (fun _ => hP.mathTotal _ _ _) fun e he => ?_
  refine safe_mul_add fun r hr => ?_
  have hvals := slot_values hd hP hh ht (IntV.eq (seqf (endTok d t)) prev) q (e.get ()) (he ()) states nw r
    (fun k hk hV => by
      obtain ⟨hf, -, -, hb⟩ := hstate k hk hV
      refine ⟨hf, fun hs => ?_⟩
      have heq := hsm.mp hs
      obtain ⟨hx, ht'⟩ := xRef_of_eq (S := vS init d) (D := vD init d) (I := vI init d)
        (h := h) (m := pm * BL + k) hd ht heq
      rw [hx, ht']
      exact hb)
    (fun hs k hk => by
      have hne : prevReq d t ≠ eReq d t := fun h' => by
        have := hsm.mpr h'
        rw [this] at hs
        cases hs
      obtain ⟨hreset, -, -, -, -⟩ := reset_facts hd ht hne
      refine ⟨?_, ?_⟩
      · simp [xRef, hreset, startV, hnoinit]
      · simp [tolIn, hreset])
    hN
    (fun hs hV => by
      have heq := hsm.mp hs
      have hns := no_sub_of_eq hd ht heq
      exact dA_ok (b := q) hV hh ht hqD hch (Or.inl ⟨hns, rfl⟩) (fun h' => absurd h' hns))
    (fun i => hr i)
  refine safe_slot_store hd hh ht hvo hvf hcond hmask hop hfp (r := r) (fun m' W' hst => safe_ret ?_)
  obtain ⟨hread, hframe, hpr⟩ := hst
  have hRd : ∀ y ∈ Rin d, m' y = init y := fun y hy => by
    rw [hframe y (fun hs => Set.disjoint_left.mp (slotW_disjoint_Rin hd hh (by omega)) hs hy)]
    exact hagree y hy
  have hprev' : prevReq d (t + 1) = eReq d t := by simp [prevReq]
  refine ⟨hRd, fun y hy => hpr y (hpres y hy), hvals, ?_, ?_, ?_, ?_, ?_⟩
  · intro k
    show (sptrs + (bc (IntV.ofNat (sSc d) : I32) : Tensor [BL - 0] I32)).get1 k = _
    rw [Tensor.get1_ptrAddT, Tensor.get1_full, hsp k, sSc_toInt hd, Buf.ptr_offset]
    congr 1
    unfold stIdx sSc
    push_cast
    ring
  · show d.dA.ptr (dAIdx d h t (d.chunk - 1) : Int) + (IntV.ofNat d.chunk : I32) = _
    rw [Ptr.add_int, IntV.I32.toInt_ofNat hch31, Buf.ptr_offset]
    congr 1
    unfold dAIdx
    push_cast
    ring
  · intro k
    show (outp + (bc (IntV.ofNat (sSc d) : I32) : Tensor [BL - 0] I32)).get1 k = _
    rw [Tensor.get1_ptrAddT, Tensor.get1_full, hop k, sSc_toInt hd, Buf.ptr_offset]
    congr 1
    unfold stIdx sSc
    push_cast
    ring
  · show (seqf (endTok d t)).toInt = _
    rw [he31, hprev']
  · refine Done.succ hd hh ht hdone hframe fun m hm => ?_
    obtain ⟨hm1, hm2, hm3⟩ := hm
    have hk : m - pm * BL < BL := by omega
    have hk' : m - pm * BL < 1024 := hk
    have e : pm * BL + (m - pm * BL) = m := by omega
    refine ⟨(r.get1 ⟨m - pm * BL, hk'⟩), ?_, ?_⟩
    · have h1 : slotRead d h (t + 1) (pm * BL + (m - pm * BL)) m' =
          some (r.get1 ⟨m - pm * BL, hk'⟩) :=
        hread ⟨m - pm * BL, hk⟩ (by show pm * BL + (m - pm * BL) < d.dim; omega)
      rwa [e] at h1
    · have h1 : SlotOk init d h (pm * BL + (m - pm * BL)) (t + 1) (r.get1 ⟨m - pm * BL, hk'⟩) :=
        hvals ⟨m - pm * BL, hk⟩ (by show pm * BL + (m - pm * BL) < d.dim; omega)
      rwa [e] at h1

end Claims.SsdStatePassing
