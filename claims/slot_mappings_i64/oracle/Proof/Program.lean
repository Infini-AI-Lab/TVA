import Proof.Req

/-!
# `slot_mappings_i64`: the program of the grid

`safe_program`: program `i` is the padding program or a request's program (`Proof.Req` has the
facts they share).
-/

namespace Claims.SlotMappings

open TVA Classical

open Translated.Claims.SlotMappings in
/-- **One program** of the grid is safe from `init`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    (i : Fin (launch d).size) :
    Safe E (Rall d) (Wp d init ((i : Nat) % d.G) ((i : Nat) / d.G))
      (fun _ m => Qp d init ((i : Nat) % d.G) ((i : Nat) / d.G) m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hg, hb⟩ := prog_lt hd i
  simp only [model, compute_slot_mappings_kernel, gen_compute_slot_mappings_kernel, tl.program_id,
    tl.num_programs, launch_pid0, launch_pid1, launch_grid1]
  rw [Nat.mod_eq_of_lt hb]
  generalize (i : Nat) % d.G = g at *
  generalize (i : Nat) / d.G = b at *
  have hR := hd.R_le
  have hN := hd.N_le
  have hNi : (d.N : Int) ≤ 2 ^ 22 := by exact_mod_cast hN
  have hG := hd.grid_x
  have hg32 : ((IntV.ofNat g : I32)).toInt = (g : Int) := IntV.I32.toInt_ofNat (by omega)
  have hcond : (IntV.ofNat b : I32).eq ((IntV.ofNat (d.R + 1) : I32) - (IntV.ofInt 1 : I32)) =
      decide (b = d.R) := by
    have h1 : b < 2 ^ 31 := by omega
    have h2 : d.R + 1 < 2 ^ 31 := by omega
    have h3 : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := IntV.I32.toInt_ofInt (by norm_num)
    rw [IntV.eq_eq, IntV.I32.toInt_ofNat h1,
      IntV.I32.sub_nat (IntV.I32.toInt_ofNat h2) h3 (by omega) h2]
    simp only [Nat.add_sub_cancel, Nat.cast_inj]
  rw [hcond]
  have hSP : d.slot_mappings.ptr 0 + (IntV.ofNat g : I32) * (IntV.ofNat d.S : I32) =
      d.slot_mappings.ptr ((g * d.S : Nat) : Int) := row_ptr hd hg
  by_cases hbR : b = d.R
  · -- the padding program
    subst hbR
    simp only [decide_true, ite_true]
    have hb32 : ((IntV.ofNat d.R : I32)).toInt = (d.R : Int) := IntV.I32.toInt_ofNat (by omega)
    have hlen : d.R < d.query_start_loc.len := by
      have := hd.query_start_loc_fits d.R (by omega)
      simpa [query_start_locIdx] using this
    obtain ⟨v, hv⟩ := Buf.read_some d.query_start_loc (pre_qsl_valid hpre) hlen
    have hq : v.toInt = qsl d init d.R := by
      have := Buf.val_of_read hv
      show v.toInt = (Buf.val init d.query_start_loc d.R).toInt
      rw [this]
    obtain ⟨hL, -⟩ := qsl_range hpre (le_refl d.R)
    rw [Buf.ptr_zero_add_int _ hb32]
    refine safe_load1 hv (fun z hz => rall_qsl ⟨d.R, ⟨d.R, by omega, rfl⟩, hz⟩) ?_
    refine safe_last ?_
    have hW : Wp d init g d.R = d.slot_mappings.elems (tok d g (qsl d init d.R) d.N) := by
      simp only [Wp, hiB, lt_irrefl, ite_false]
    rw [hW]
    refine Safe.mono (safe_tokLoop hd hg hq (IntV.I32.toInt_ofNat (by omega)) hL (le_refl _)
      (fun _ => -1) (fun t ht m hm => ?_) (inv_init hpre)) ?_ (le_refl _)
    · have hX := trip_var hq hL hNi ht
      set X := (qsl d init d.R + 1024 * t).toNat with hXdef
      have hXc : (X : Int) = qsl d init d.R + 1024 * t := Int.toNat_of_nonneg (by omega)
      have htw : tripW d g (qsl d init d.R) d.N t =
          d.slot_mappings.elems (tok d g X (min (d.N : Int) (X + 1024))) := by
        simp only [tripW, hXc]
      rw [htw]
      have := safe_trip_pad hd E hg hSP hX (by omega) hm
      refine Safe.mono this ?_ (le_refl _)
      rintro _ m' ⟨hw, hfr, hpres⟩
      exact ⟨fun x h1 h2 => by rw [← hXc] at h1 h2; exact hw x (by exact_mod_cast h1) h2, hfr, hpres⟩
    · intro _ m hm t h1 h2
      simp only [hiB, lt_irrefl, ite_false] at h2
      obtain ⟨w, hw1, hw2⟩ := hm t h1 h2
      exact ⟨w, hw1, by rw [hw2]; simp [valI]⟩
  · simp only [hbR, decide_false, Bool.false_eq_true, ite_false]
    have hbR' : b < d.R := by omega
    have hb32 : ((IntV.ofNat b : I32)).toInt = (b : Int) := IntV.I32.toInt_ofNat (by omega)
    obtain ⟨vst, vsz, ven, vsh, hrst, hvst, hrsz, hvsz, hren, hvenv, hrsh, hvshv⟩ :=
      table_facts hpre hg
    have hptr := pre_ptr_read hpre hg
    obtain ⟨hb0, hb1, -, -⟩ := pre_bt_valid hpre hg
    have h16 : (16 : Int) ∣ (d.bt g).base := Int.dvd_of_emod_eq_zero (hd.bt_align g hg)
    have hidxl : b < d.idx_mapping.len := by
      have := hd.idx_mapping_fits b hbR'
      simpa [idx_mappingIdx] using this
    have hqll : b < d.query_start_loc.len := by
      have := hd.query_start_loc_fits b (by omega)
      simpa [query_start_locIdx] using this
    have hqll1 : b + 1 < d.query_start_loc.len := by
      have := hd.query_start_loc_fits (b + 1) (by omega)
      simpa [query_start_locIdx] using this
    obtain ⟨vi, hvi⟩ := Buf.read_some d.idx_mapping (pre_idx_valid hpre) hidxl
    obtain ⟨vs, hvs⟩ := Buf.read_some d.query_start_loc (pre_qsl_valid hpre) hqll
    obtain ⟨ve, hve⟩ := Buf.read_some d.query_start_loc (pre_qsl_valid hpre) hqll1
    have hreq : vi.toInt = idx d init b := by
      show vi.toInt = (Buf.val init d.idx_mapping b).toInt
      rw [Buf.val_of_read hvi]
    have hLs : vs.toInt = qsl d init b := by
      show vs.toInt = (Buf.val init d.query_start_loc b).toInt
      rw [Buf.val_of_read hvs]
    have hHe : ve.toInt = qsl d init (b + 1) := by
      show ve.toInt = (Buf.val init d.query_start_loc (b + 1)).toInt
      rw [Buf.val_of_read hve]
    obtain ⟨hL0, -⟩ := qsl_range hpre (show b ≤ d.R by omega)
    obtain ⟨-, hHN⟩ := qsl_range hpre (show b + 1 ≤ d.R by omega)
    have hW : Wp d init g b = d.slot_mappings.elems (tok d g (qsl d init b) (qsl d init (b + 1))) := by
      simp only [Wp, hiB, hbR', ite_true]
    have hQ : ∀ m, (∀ t : Nat, qsl d init b ≤ (t : Int) → (t : Int) < qsl d init (b + 1) →
        ∃ w : I64, m.read .i64 (d.slot_mappings.ptr ((g * d.S + t : Nat) : Int)).addr = some w ∧
          w.toInt = slotV d init g b t) → Qp d init g b m := by
      intro m hm t h1 h2
      simp only [hiB, hbR', ite_true] at h2
      obtain ⟨w, hw1, hw2⟩ := hm t h1 h2
      exact ⟨w, hw1, by rw [hw2]; simp [valI, hbR']⟩
    -- lines 108-113
    rw [Buf.ptr_zero_add_int _ hg32]
    refine safe_load1 hptr (fun z hz => rall_ptrs ⟨g, ⟨g, hg, rfl⟩, hz⟩) ?_
    refine safe_multiple_of1 (hint_base h16) ?_
    rw [Buf.ptr_zero_add_int _ hg32]
    refine safe_load1 hrst (fun z hz => rall_strides ⟨g, ⟨g, hg, rfl⟩, hz⟩) ?_
    rw [Buf.ptr_zero_add_int _ hg32]
    refine safe_load1 hrsz (fun z hz => rall_sizes ⟨g, ⟨g, hg, rfl⟩, hz⟩) ?_
    rw [Buf.ptr_zero_add_int _ hg32]
    refine safe_load1 hren (fun z hz => rall_en ⟨g, ⟨g, hg, rfl⟩, hz⟩) ?_
    have hP : 0 < (d.bt g).len → tl.intToPtr .i32 (IntV.ofInt (d.bt g).base : U64) = (d.bt g).ptr 0 := by
      intro hlen
      refine intToPtr_base hb0 ?_
      have : (0 : Int) < ((d.bt g).len : Int) * (DType.i32.bytes : Int) := by
        have : (0 : Int) < (d.bt g).len := by exact_mod_cast hlen
        simp only [DType.bytes]; push_cast; omega
      omega
    by_cases hC : d.CP_SIZE = 1
    · rw [ite_eq_right (not_not.mpr hC)]
      rw [Buf.ptr_zero_add_int _ hb32]
      refine safe_load1 hvi (fun z hz => rall_idx ⟨b, ⟨b, hbR', rfl⟩, hz⟩) ?_
      refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar (IntV.ofInt 0 : I32))
        (fun _ => ⟨_, rfl⟩) fun c12 h12 => ?_
      have hc12 : c12.item.toInt = 0 := by
        show (c12.get ()).toInt = _
        rw [ConvRel.toInt_i32_i64 (h12 ())]
        exact IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
      rw [Buf.ptr_zero_add_int _ hb32]
      refine safe_load1 hvs (fun z hz => rall_qsl ⟨b, ⟨b, by omega, rfl⟩, hz⟩) ?_
      rw [show d.query_start_loc.ptr (b : Int) + (IntV.ofInt 1 : I32) =
          d.query_start_loc.ptr ((b + 1 : Nat) : Int) by
        rw [Ptr.add_int, Buf.ptr_offset, IntV.I32.toInt_ofInt (by norm_num)]; push_cast; rfl]
      refine safe_load1 hve (fun z hz => rall_qsl ⟨b + 1, ⟨b + 1, by omega, rfl⟩, hz⟩) ?_
      refine safe_last ?_
      rw [hW]
      have hreal : IntV.le c12.item vi = decide (0 ≤ idx d init b) := by
        rw [IntV.le_eq, hc12, hreq]
      refine Safe.mono (safe_tokLoop hd hg hLs hHe hL0 hHN (fun x => slotV d init g b x)
        (fun t ht m hm => ?_) (inv_init hpre)) (fun _ m hm => hQ m hm) (le_refl _)
      · have hX := trip_var hLs hL0 (le_trans hHN hNi) ht
        set X := (qsl d init b + 1024 * t).toNat with hXdef
        have hXc : (X : Int) = qsl d init b + 1024 * t := Int.toNat_of_nonneg (by omega)
        have htw : tripW d g (qsl d init b) (qsl d init (b + 1)) t =
            d.slot_mappings.elems (tok d g X (min (qsl d init (b + 1)) (X + 1024))) := by
          simp only [tripW, hXc]
        rw [htw]
        have := safe_trip_nocp hd hpre E hg hbR' hC hvsz hvenv hvst hreq hreal hHe hX (by omega) (by omega) hm hSP hP
        refine Safe.mono this ?_ (le_refl _)
        rintro _ m' ⟨hv, hfr, hpres⟩
        exact ⟨fun x h1 h2 => hv x (by omega) (by rw [hXc]; exact h2), hfr, hpres⟩
    · rw [ite_eq_left hC]
      rw [Buf.ptr_zero_add_int _ hg32]
      refine safe_load1 hrsh (fun z hz => rall_sh ⟨g, ⟨g, hg, rfl⟩, hz⟩) ?_
      rw [Buf.ptr_zero_add_int _ hb32]
      refine safe_load1 hvi (fun z hz => rall_idx ⟨b, ⟨b, hbR', rfl⟩, hz⟩) ?_
      refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar (IntV.ofInt 0 : I32))
        (fun _ => ⟨_, rfl⟩) fun c12 h12 => ?_
      have hc12 : c12.item.toInt = 0 := by
        show (c12.get ()).toInt = _
        rw [ConvRel.toInt_i32_i64 (h12 ())]
        exact IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
      rw [Buf.ptr_zero_add_int _ hb32]
      refine safe_load1 hvs (fun z hz => rall_qsl ⟨b, ⟨b, by omega, rfl⟩, hz⟩) ?_
      rw [show d.query_start_loc.ptr (b : Int) + (IntV.ofInt 1 : I32) =
          d.query_start_loc.ptr ((b + 1 : Nat) : Int) by
        rw [Ptr.add_int, Buf.ptr_offset, IntV.I32.toInt_ofInt (by norm_num)]; push_cast; rfl]
      refine safe_load1 hve (fun z hz => rall_qsl ⟨b + 1, ⟨b + 1, by omega, rfl⟩, hz⟩) ?_
      refine safe_last ?_
      rw [hW]
      have hreal : IntV.le c12.item vi = decide (0 ≤ idx d init b) := by
        rw [IntV.le_eq, hc12, hreq]
      refine Safe.mono (safe_tokLoop hd hg hLs hHe hL0 hHN (fun x => slotV d init g b x)
        (fun t ht m hm => ?_) (inv_init hpre)) (fun _ m hm => hQ m hm) (le_refl _)
      · have hX := trip_var hLs hL0 (le_trans hHN hNi) ht
        set X := (qsl d init b + 1024 * t).toNat with hXdef
        have hXc : (X : Int) = qsl d init b + 1024 * t := Int.toNat_of_nonneg (by omega)
        have htw : tripW d g (qsl d init b) (qsl d init (b + 1)) t =
            d.slot_mappings.elems (tok d g X (min (qsl d init (b + 1)) (X + 1024))) := by
          simp only [tripW, hXc]
        rw [htw]
        have := safe_trip_cp hd hpre E hg hbR' hC (IntV.I32.toInt_ofNat hd.cp_rank_int32) hvsz hvenv hvshv hvst hreq hreal hHe hX (by omega) (by omega) hm hSP hP
        refine Safe.mono this ?_ (le_refl _)
        rintro _ m' ⟨hv, hfr, hpres⟩
        exact ⟨fun x h1 h2 => hv x (by omega) (by rw [hXc]; exact h2), hfr, hpres⟩

end Claims.SlotMappings
