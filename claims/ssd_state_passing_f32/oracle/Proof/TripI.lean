import Claim
import TVA.Proof
import Proof.Tail
import Proof.IntFacts
import Proof.Reads

/-!
# One trip of the loop with initial states

`safe_trip_I`: from the invariant before trip `t` (the state, the pointers, the counters, the
slots done), one trip of the translation's loop body (`gen_<sig>_L162`) is safe, reads only
inputs, writes only slot `t + 1`, and restores the invariant for `t + 1`.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- **One trip with initial states** is safe: from the invariant before trip `t` it reads only
inputs, writes only slot `t + 1`, and restores the invariant for `t + 1`. -/
theorem safe_trip_I {d : Inst} (hd : d.ok) {P : Platform} (hP : Device P) {init : Mem}
    (hpre : Pre d init) (hinit : d.hasInit = true) {pm h t : Nat} (hh : h < d.nheads)
    (ht : t < d.nchunks)
    {offs_m : Tensor [BL - 0] I32} {seq_idx_ptr : Ptr .i32} {chunk_offsets_ptr : Ptr .i32}
    {initstates_ptr final_ptrs : Tensor [BL - 0] (Ptr .f32)}
    (hoff : ∀ k : Fin BL, (offs_m.get1 k).toInt = ((pm * BL + k : Nat) : Int))
    (hseq : seq_idx_ptr = d.seq_idx.ptr 0) (hco : chunk_offsets_ptr = d.chunk_offsets.ptr 0)
    (hip : ∀ k : Fin BL, initstates_ptr.get1 k = d.initst.ptr (inIdx d 0 h (pm * BL + k) : Int))
    (hfp : ∀ k : Fin BL, final_ptrs.get1 k = d.finalst.ptr (finIdx d h (pm * BL + k) : Int))
    {c : I32} (hc : c.toInt = t) {st : StI BL} {m₁ : Mem} (hI : InvI d init pm h t st m₁) :
    Safe ((launch d).env P) (Rin d) (slotW d h pm (t + 1))
      (fun st' m' => InvI d init pm h (t + 1) st' m') m₁
      (Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_some_L162 chunk_offsets_ptr
        (IntV.ofNat d.nmeta) (IntV.ofNat d.dim) (IntV.ofNat d.nchunks) (IntV.ofNat d.seqlen)
        (IntV.ofNat d.chunk) (IntV.ofNat (sSc d)) (IntV.ofNat (sSc d)) (IntV.ofNat d.chunk)
        (IntV.ofNat (sSc d)) seq_idx_ptr offs_m final_ptrs initstates_ptr c st) := by
  obtain ⟨dAp, sptrs, outp, initp, states, prev, lg⟩ := st
  obtain ⟨hagree, hpres, hstate, hsp, hdA, hop, hprev, hlg, hdone⟩ := hI
  simp only at hstate hsp hdA hop hprev hlg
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
  unfold Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_some_L162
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
  have hkrc : ((!IntV.eq prev (seqf (endTok d t))) = true) ↔ prevReq d t ≠ eReq d t := by
    rw [IntV.not_eq_eq, decide_eq_true_eq, hprev, he31]
    omega
  -- after the choice of the state and the decay: the new state, then the store
  refine Safe.bind_ro (Safe.mono (Q := fun
      (p : Tensor [BL - 0] (Ptr .f32) × Tensor [BL] F32 × I32 × F32) (m' : Mem) =>
      m' = m₁ ∧
      (∀ k : Fin BL, pm * BL + k < d.dim → VV init d → (p.2.1.get1 k).isFinite = true ∧
        |(p.2.1.get1 k).toReal - xRefI init d h (pm * BL + k) t| ≤ tolInI init d h (pm * BL + k) t) ∧
      p.2.2.1.toInt = ((t + pc d (eReq d t) : Nat) : Int) ∧
      (VV init d → p.2.2.2.isFinite = true ∧ |p.2.2.2.toReal - dRefI init d h t| ≤ dErrI init d h t))
    ?_ ?_ le_rfl)
  · by_cases hkr : prevReq d t ≠ eReq d t
    · -- a new request ends in this chunk: reload the state, and shorten the decay
      rw [ite_eq_left (hkrc.mpr hkr)]
      obtain ⟨hreset, he1, hdivq, hoffR, hge⟩ := reset_facts hd ht hkr
      have hoffR_lt := offR_lt hd ht hkr
      have hmulE : (seqf (endTok d t) * IntV.ofNat (sSc d) : I32).toInt =
          ((eReq d t * sSc d : Nat) : Int) := by
        refine IntV.I32.mul_nat he31 (IntV.I32.toInt_ofNat ?_) ?_
        · have := hd.st_lt
          have h2 : sSc d ≤ d.nchunks * (d.nheads * d.dim) := Nat.le_mul_of_pos_left _ (nchunks_pos hd)
          unfold sSc at *
          omega
        · have h1 := hd.init_lt_nat hinit
          have h2 : eReq d t * sSc d ≤ (d.nreq - 1) * (d.nheads * d.dim) :=
            Nat.mul_le_mul_right _ (by omega)
          unfold sSc at *
          omega
      have hvi' : d.initst.Valid m₁ := hpresv _ (hvi hinit)
      have hip' : ∀ k : Fin BL,
          (initstates_ptr + (bc (seqf (endTok d t) * (IntV.ofNat (sSc d) : I32)) :
            Tensor [BL - 0] I32)).get1 k = d.initst.ptr (inIdx d (eReq d t) h (pm * BL + k) : Int) := by
        intro k
        rw [Tensor.get1_ptrAddT, Tensor.get1_full, hip k, hmulE, Buf.ptr_offset]
        congr 1
        unfold inIdx sSc
        push_cast
        ring
      have hinlen : ∀ k : Fin BL, pm * BL + k < d.dim →
          inIdx d (eReq d t) h (pm * BL + k) < d.initst.len := fun k hk =>
        hd.initst_fits hinit _ _ _ hnreq hh hk
      refine safe_load_buf d.initst
        (g := fun i : Idx [BL - 0] => inIdx d (eReq d t) h (pm * BL + (i.1 : Nat)))
        (en := fun i : Idx [BL - 0] => decide (pm * BL + (i.1 : Nat) < d.dim))
        (addrs_lane d.initst hmask hip') ?_ hvi' ?_ fun st' hst' hoth => ?_
      · intro i hi
        exact hinlen i.1 (of_decide_eq_true hi)
      · refine sub_Rin_initst hinit ?_
        rintro j ⟨i, hi, rfl⟩
        exact mem_initstElems hnreq hh (of_decide_eq_true hi)
      have hSst : ∀ k : Fin BL, pm * BL + k < d.dim → VV init d →
          (st'.get1 k).isFinite = true ∧
            |(st'.get1 k).toReal - xRefI init d h (pm * BL + k) t| ≤ tolInI init d h (pm * BL + k) t := by
        intro k hk hV
        have hr := hst' (k, ()) (decide_eq_true hk)
        rw [read_agree hagree (span_Rin_initst hinit (mem_initstElems hnreq hh hk))] at hr
        obtain ⟨hf, hv⟩ := init_read hV hinit hnreq hh hk hr
        refine ⟨hf, ?_⟩
        have hx : xRefI init d h (pm * BL + k) t = startVI init d (eReq d t) h (pm * BL + k) := by
          simp [xRefI, xRef, hreset]
        have ht0 : tolInI init d h (pm * BL + k) t = 0 := by simp [tolInI, tolIn, hreset]
        rw [hx, ht0]
        have hv' : (st'.get1 k).toReal = startVI init d (eReq d t) h (pm * BL + k) := hv
        rw [hv', sub_self, abs_zero]
      -- `seq_idx_chunk_start`
      have hstart := start_off_toInt hd hc ht
      have hstl := chunk_start_lt hd ht
      have hstartp : seq_idx_ptr + (((tl.iminimum (Tensor.scalar (c * IntV.ofNat d.chunk))
          (Tensor.scalar (IntV.ofNat d.seqlen))).item) * (IntV.ofInt 1 : I32)) =
          d.seq_idx.ptr (t * d.chunk : Nat) := by
        rw [Ptr.add_int, hseq, IntV.I32.mul_nat hstart toInt_one (by omega), Buf.ptr_offset]
        simp
      have hmemS' := mem_seqElems (d := d) hstl
      refine safe_load1 (v0 := seqf (t * d.chunk)) ?_ ?_ ?_
      · rw [hstartp, read_agree hagree (span_Rin_seqIdx hmemS')]
        exact hseqr _ hstl
      · rw [hstartp]; exact span_Rin_seqIdx hmemS'
      -- the logical chunk
      have hs31 : (seqf (t * d.chunk)).toInt = (sReq d t : Int) := hass.seq_ok _ hstl
      have hsreq : sReq d t ≤ eReq d t := sReq_le_eReq hd ht
      have hes : (seqf (endTok d t) - seqf (t * d.chunk) : I32).toInt =
          ((eReq d t - sReq d t : Nat) : Int) :=
        IntV.I32.sub_nat he31 hs31 hsreq (by omega)
      have hpcd := pc_chunk hd ht
      obtain ⟨hslot, hbound⟩ := logical_slot hd ht hkr
      have hN31 := hostN_lt hd hinit
      have hlg' : (lg + (seqf (endTok d t) - seqf (t * d.chunk)) : I32).toInt =
          ((t + pc d (eReq d t) : Nat) : Int) := by
        rw [IntV.I32.add_nat hlg hes (by omega)]
        congr 1
        omega
      have hnmeta : d.nmeta = hostN d := by rw [hd.nmeta_eq, ite_eq_left hinit]
      have hnm31 : d.nmeta < 2 ^ 31 := hd.nmeta_int32
      have hlt_nm : t + pc d (eReq d t) < d.nmeta := by omega
      have hlenC : t + pc d (eReq d t) < d.chunk_offsets.len :=
        hd.chunk_offsets_fits hinit _ hlt_nm
      have hmemC := mem_coElems (d := d) hlt_nm
      have hAco : d.chunk_offsets.Addrs
          (tl.addrs (Tensor.scalar (chunk_offsets_ptr + (lg + (seqf (endTok d t) - seqf (t * d.chunk)))))
            (some (Tensor.scalar (IntV.lt (lg + (seqf (endTok d t) - seqf (t * d.chunk)))
              (IntV.ofNat d.nmeta)))))
          (fun _ => t + pc d (eReq d t)) (fun _ => true) := by
        refine Buf.addrs_of_get d.chunk_offsets (fun i => ?_) (fun i _ => ?_)
        · show IntV.lt (lg + (seqf (endTok d t) - seqf (t * d.chunk))) (IntV.ofNat d.nmeta) = true
          rw [IntV.lt_eq, hlg', IntV.I32.toInt_ofNat hnm31]
          simp only [decide_eq_true_eq]
          omega
        · show chunk_offsets_ptr + _ = _
          rw [Ptr.add_int, hco, hlg', Buf.ptr_offset]
          simp
      refine safe_load_buf d.chunk_offsets (g := fun _ => t + pc d (eReq d t)) (en := fun _ => true) hAco
        (fun _ _ => hlenC) (hpresv _ (hvc hinit)) ?_ fun cl hcl hcoth => ?_
      · refine sub_Rin_chunkOffs hinit ?_
        rintro j ⟨i, hi, rfl⟩
        exact hmemC
      have hcoff : cl.item = cof (t + pc d (eReq d t)) := by
        have hr := hcl () rfl
        rw [read_agree hagree (span_Rin_chunkOffs hinit hmemC)] at hr
        have h2 : init.read .i32 (d.chunk_offsets.ptr ((t + pc d (eReq d t) : Nat) : Int)).addr =
            some (cof (t + pc d (eReq d t))) := hcor hinit _ hlt_nm
        rw [hr] at h2
        exact (Option.some.inj h2)
      have hco31 : (cl.item : I32).toInt = (offR d t : Int) := by
        rw [hcoff, hass.offs_ok hinit _ hlt_nm, hslot]
      have hlt0 : ((IntV.ofInt 0 : I32).lt cl.item = true) ↔ 0 < offR d t := by
        rw [IntV.lt_eq, decide_eq_true_eq, toInt_zero, hco31]
        omega
      by_cases hsub : 0 < offR d t
      · rw [ite_eq_left (hlt0.mpr hsub)]
        simp only [bind_assoc, pure_bind]
        have hA1 : (cl.item - IntV.ofInt 1 : I32).toInt = ((offR d t - 1 : Nat) : Int) :=
          IntV.I32.sub_nat hco31 toInt_one (by omega) (by omega)
        have hA2 : ((cl.item - IntV.ofInt 1) * IntV.ofInt 1 : I32).toInt =
            (((offR d t - 1) * 1 : Nat) : Int) := IntV.I32.mul_nat hA1 toInt_one (by omega)
        have hB1 : (IntV.ofNat d.chunk - IntV.ofInt 1 : I32).toInt = ((d.chunk - 1 : Nat) : Int) :=
          IntV.I32.sub_nat (IntV.I32.toInt_ofNat hch31) toInt_one (by omega) hch31
        have hB2 : ((IntV.ofNat d.chunk - IntV.ofInt 1) * IntV.ofInt 1 : I32).toInt =
            (((d.chunk - 1) * 1 : Nat) : Int) := IntV.I32.mul_nat hB1 toInt_one (by omega)
        have hptr : d.dA.ptr (dAIdx d h t (d.chunk - 1) : Int) -
            ((IntV.ofNat d.chunk - IntV.ofInt 1) * IntV.ofInt 1 : I32) +
            ((cl.item - IntV.ofInt 1) * IntV.ofInt 1 : I32) =
            d.dA.ptr (dAIdx d h t (offR d t - 1) : Int) := by
          rw [Ptr.sub_int_of_signed _ _ (by rw [hB2]; norm_num <;> omega), Ptr.add_int, hA2, hB2,
            Buf.ptr_offset, Buf.ptr_offset]
          congr 1
          unfold dAIdx
          omega
        have hlenB : dAIdx d h t (offR d t - 1) < d.dA.len :=
          hd.dA_fits h t _ hh ht (by omega)
        have hmemB := mem_dAElems hh ht (show offR d t - 1 < d.chunk by omega)
        have hAbd : d.dA.Addrs
            (tl.addrs (Tensor.scalar (d.dA.ptr (dAIdx d h t (d.chunk - 1) : Int) -
              ((IntV.ofNat d.chunk - IntV.ofInt 1) * IntV.ofInt 1 : I32) +
              ((cl.item - IntV.ofInt 1) * IntV.ofInt 1 : I32)))
              (some (Tensor.scalar ((IntV.ofInt (-1) : I32).lt (cl.item - IntV.ofInt 1) &&
                cl.item.lt (IntV.ofNat d.chunk)))))
            (fun _ => dAIdx d h t (offR d t - 1)) (fun _ => true) := by
          refine Buf.addrs_of_get d.dA (fun i => ?_) (fun i _ => ?_)
          · show (IntV.lt (IntV.ofInt (-1) : I32) (cl.item - IntV.ofInt 1) &&
              IntV.lt cl.item (IntV.ofNat d.chunk)) = true
            rw [Bool.and_eq_true, IntV.lt_eq, IntV.lt_eq, hA1, hco31,
              IntV.I32.toInt_ofNat hch31, IntV.toInt_ofInt_neg_one (w := 32) (by norm_num)]
            simp only [decide_eq_true_eq]
            omega
          · show _ + _ = _
            exact hptr
        refine safe_load_buf d.dA (g := fun _ => dAIdx d h t (offR d t - 1)) (en := fun _ => true) hAbd
          (fun _ _ => hlenB) (hpresv _ hvd) ?_ fun bl hbl hbo => ?_
        · refine sub_Rin_dA ?_
          rintro j ⟨i, hi, rfl⟩
          exact hmemB
        have hb := hbl () rfl
        rw [read_agree hagree (span_Rin_dA hmemB)] at hb
        have hbD : vD init d h t (offR d t - 1) = bl.get () := Buf.val_of_read hb
        have hsubT : hasSub d t := ⟨hreset, hsub⟩
        refine safe_sub fun a ha => safe_ret ⟨rfl, hSst, hlg', fun hV => ?_⟩
        exact dA_ok hV hh ht hqD hch (Or.inr ⟨hsubT, hbD, ha ()⟩) (fun _ => by omega)
      · rw [ite_eq_right (fun h' => hsub (hlt0.mp h'))]
        simp only [bind_assoc, pure_bind]
        have hns : ¬ hasSub d t := fun h' => hsub h'.2
        exact safe_ret ⟨rfl, hSst, hlg', fun hV =>
          dA_ok (b := q) hV hh ht hqD hch (Or.inl ⟨hns, rfl⟩) (fun h' => absurd h' hns)⟩
    · -- no reset: the state and the decay are the previous ones
      have heq : prevReq d t = eReq d t := not_not.mp hkr
      rw [ite_eq_right (fun h' => hkr (hkrc.mp h'))]
      refine safe_ret ⟨rfl, ?_, ?_, ?_⟩
      · intro k hk hV
        obtain ⟨hf, -, -, he⟩ := hstate k hk hV
        refine ⟨hf, ?_⟩
        obtain ⟨hx, ht'⟩ := xRef_of_eq (S := vS init d) (D := vD init d) (I := vI init d)
          (h := h) (m := pm * BL + k) hd ht heq
        simp only [xRefI, tolInI]
        rw [hx, ht']
        exact he
      · rw [hlg, heq]
      · intro hV
        have hns := no_sub_of_eq hd ht heq
        exact dA_ok (b := q) hV hh ht hqD hch (Or.inl ⟨hns, rfl⟩) (fun h' => absurd h' hns)
  · -- the end of the trip
    rintro ⟨initp', st', lg', a⟩ m' ⟨rfl, hS, hlg', hA⟩
    dsimp only
    have hn1 : (IntV.ofNat d.nchunks - IntV.ofInt 1 : I32).toInt = ((d.nchunks - 1 : Nat) : Int) :=
      IntV.I32.sub_nat (IntV.I32.toInt_ofNat (nchunks_lt hd)) toInt_one
        (by have := nchunks_pos hd; omega) (nchunks_lt hd)
    have hcond : (IntV.lt c (IntV.ofNat d.nchunks - IntV.ofInt 1) = true) ↔ t + 1 < d.nchunks := by
      rw [IntV.lt_eq, decide_eq_true_eq, hc, hn1]
      omega
    refine safe_math (fn := .exp) (fun _ => hP.mathTotal _ _ _) fun e he => ?_
    refine safe_mul_add fun r hr => ?_
    have hvals := slot_values hd hP hh ht true a (e.get ()) (he ()) st' nw r
      (fun k hk hV => ⟨(hS k hk hV).1, fun _ => (hS k hk hV).2⟩)
      (fun h' => absurd h' (by simp)) hN (fun _ hV => hA hV) (fun i => hr i)
    refine safe_slot_store hd hh ht hvo hvf hcond hmask hop hfp (r := r) (fun m' W' hst => safe_ret ?_)
    obtain ⟨hread, hframe, hpr⟩ := hst
    have hRd : ∀ y ∈ Rin d, m' y = init y := fun y hy => by
      rw [hframe y (fun hs => Set.disjoint_left.mp (slotW_disjoint_Rin hd hh (by omega)) hs hy)]
      exact hagree y hy
    have hbound : t + 1 + pc d (eReq d t) < 2 ^ 31 := by
      have h1 := hostN_lt hd hinit
      rw [hostN_eq hd] at h1
      have h2 := pc_mono (d := d) (show eReq d t ≤ d.nreq - 1 by
        have := (eReq_spec hd ht).1; omega)
      omega
    have hprev' : prevReq d (t + 1) = eReq d t := by simp [prevReq]
    refine ⟨hRd, fun y hy => hpr y (hpres y hy), hvals, ?_, ?_, ?_, ?_, ?_, ?_⟩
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
    · show (lg' + IntV.ofInt 1 : I32).toInt = _
      rw [IntV.I32.add_nat hlg' toInt_one (by omega), hprev']
      push_cast
      ring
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
