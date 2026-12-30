import Proof.Basic

/-!
# `get_last_loc_i32`: one program at the signature `i64`

The generated `gen_get_last_loc_kernel_i64`, `prefix_lens` and `result` `int64`: the masked lanes of `prefix_lens` read `0` (the converted `other`), the gathered `int32` entries are widened to `int64` before the store.
-/

namespace Claims.GetLastLoc

open TVA Block

/-- **One program** of the grid at the signature `i64` (program `p`, any context whose
`program_id(0)` is `p`): it reads its block of `prefix_lens` and `req_pool_indices` and the table
entries of its requests with a prefix, writes its block of `result`, and ends with `Q`. -/
theorem safe_i64 {d : Inst} (hdL : d.dL = .i64) (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    {p : Nat} (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hfit := fits hd hp
  have hn := hd.num_tokens_int32
  have hS := hd.req_to_token_stride_int32
  have hlpl := pl_len hd
  have hlrp := rp_len hd
  have hlres := res_len hd
  have hlrtt := rtt_len hd
  have hT := table_le hd hpre
  have htix := fun {j} (hj : j < d.num_tokens) (hpos : 0 < plI d init j) => tix_ok hpre hj hpos
  obtain ⟨hvrtt, hvrp, hvpl, hvres, -⟩ := hpre
  obtain ⟨n, S, dL, tl_, rtt, rpi, pl, res⟩ := d
  simp only at hdL
  subst hdL
  dsimp only at hn hS hlpl hlrp hlres hlrtt hT htix hvrtt hvrp hvpl hvres
  simp only [model, Translated.Claims.GetLastLoc.get_last_loc_kernel,
    Translated.Claims.GetLastLoc.gen_get_last_loc_kernel_i64, offs_eq, mask_eq, hc]
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
  refine safe_load_block pl hfit hn hlpl hvpl (fun z hz => Or.inl (Or.inl hz))
    (other := some r1) fun vpl hpl hplo => ?_
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun _ _ => ?_
  refine safe_load_block rpi hfit hn hlrp hvrp (fun z hz => Or.inl (Or.inr hz)) fun vrp hrp _ => ?_
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r0 hr0 => ?_
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r4 hr4 => ?_
  set d : Inst := ⟨n, S, .i64, tl_, rtt, rpi, pl, res⟩ with hdd
  have hSd : (d.req_to_token_stride : ℤ) = S := rfl
  -- the lanes of the two block loads
  have hplv : ∀ l : Fin (256 - 0), p * 256 + l < n → (vpl.get1 l).toInt = plI d init (p * 256 + l) := by
    intro l hl
    show _ = dLInt (Buf.val init pl (p * 256 + l))
    rw [Buf.val_of_read (hpl l hl)]
    rfl
  have hplz : ∀ l : Fin (256 - 0), n ≤ p * 256 + l → (vpl.get1 l).toInt = 0 := by
    intro l hl
    rw [hplo l hl _ rfl]
    exact (ConvRel.toInt_i32_i64 (hr1 (l, ()))).trans IntV.toInt_ofInt_zero
  have h0 : r0.item.toInt = 0 := (ConvRel.toInt_i32_i64 (hr0 ())).trans IntV.toInt_ofInt_zero
  have hrpv : ∀ l : Fin (256 - 0), p * 256 + l < n → (vrp.get1 l).toInt = rpiI d init (p * 256 + l) := by
    intro l hl
    show _ = (Buf.val init rpi (p * 256 + l)).toInt
    rw [Buf.val_of_read (hrp l hl)]
  have h4 : r4.item.toInt = S :=
    (ConvRel.toInt_i32_i64 (hr4 ())).trans (IntV.I32.toInt_ofNat hS)
  -- the gather: lane `l` reads element `tix (p * 256 + l)` when its request has a prefix
  let g : Idx [256] → Nat := fun i => (tix d init (p * 256 + i.1.val)).toNat
  let en : Idx [256] → Bool := fun i => decide (p * 256 + i.1.val < n ∧ 0 < plI d init (p * 256 + i.1.val))
  have hm : ∀ i, (Tensor.lt (bc r0.item : Tensor [256] I64) vpl).get i = en i := by
    rintro ⟨l, ⟨⟩⟩
    show IntV.lt r0.item (vpl.get1 l) = _
    rw [IntV.lt_eq, h0]
    by_cases hl : p * 256 + l.val < n
    · rw [hplv l hl]; simp [en, hl]
    · rw [hplz l (by omega)]; simp [en, hl]
  have hptr : ∀ i, en i = true → (rtt.ptr 0 + (vrp * (bc r4.item : Tensor [256] I64) + (vpl - (bc (IntV.ofInt 1 : I64) : Tensor [256] I64)))).get i = rtt.ptr (g i : Int) := by
    rintro ⟨l, ⟨⟩⟩ he
    simp only [en, decide_eq_true_eq] at he
    obtain ⟨hl, hpos⟩ := he
    obtain ⟨h0, h1, h2⟩ := htix hl hpos
    show (rtt.ptr 0).offset _ = _
    rw [Buf.ptr_offset, zero_add]
    congr 1
    have h5 : (vpl.get1 l - IntV.ofInt 1 : I64).toInt = plI d init (p * 256 + l) - 1 := by
      have := IntV.sfits_toInt (vpl.get1 l)
      rw [IntV.sfits_iff] at this
      rw [hplv l hl] at this
      exact IntV.toInt_sub (hplv l hl) (IntV.toInt_ofInt_one (by norm_num)) (IntV.I64.sfits (by omega) (by omega))
    show (vrp.get1 l * r4.item + (vpl.get1 l - IntV.ofInt 1)).toInt = _
    rw [gidx_toInt (hrpv l hl) h4 h5 h0 (by omega) (show _ < (tl_ : ℤ) by simp only [tix, hSd] at h2; omega) hT]
    show _ = ((tix d init (p * 256 + l)).toNat : ℤ)
    rw [Int.toNat_of_nonneg h1]
    simp only [tix, hSd]
    ring
  have hin : ∀ i, en i = true → g i < rtt.len := by
    rintro ⟨l, ⟨⟩⟩ he
    simp only [en, decide_eq_true_eq] at he
    obtain ⟨-, h1, h2⟩ := htix he.1 he.2
    show (tix d init (p * 256 + l)).toNat < _
    omega
  have himg : rtt.elems (Buf.img g en) ⊆ R d init p := by
    refine fun z hz => Or.inr (rtt.elems_mono ?_ hz)
    rintro _ ⟨⟨l, ⟨⟩⟩, he, rfl⟩
    simp only [en, decide_eq_true_eq] at he
    exact ⟨p * 256 + l, ⟨Nat.le_add_right _ _, by omega, he.1⟩, he.2, rfl⟩
  refine safe_load_buf rtt (Buf.addrs_of_get rtt hm hptr) hin hvrtt himg fun vt ht hto => ?_
  refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r8 hr8 => ?_
  refine safe_last ?_
  refine safe_store_block res hfit hn hlres hvres subset_rfl fun m' hm' _ _ => safe_ret ?_
  intro j hj
  obtain ⟨l, rfl⟩ := tile_lane' hj
  refine ⟨r8.get1 l, hm' l hj.2.2, ?_⟩
  show (r8.get (l, ())).toInt = val d init (p * 256 + l)
  rw [ConvRel.toInt_i32_i64 (hr8 (l, ()))]
  simp only [val]
  by_cases hpos : 0 < plI d init (p * 256 + l)
  · have he : en (l, ()) = true := by simp only [en, decide_eq_true_eq]; exact ⟨hj.2.2, hpos⟩
    rw [ite_eq_left hpos, Buf.val_of_read (ht (l, ()) he)]
  · have he : en (l, ()) = false := by simp only [en, decide_eq_false_iff_not]; exact fun h => hpos h.2
    rw [ite_eq_right hpos]
    rw [hto (l, ()) he _ rfl]
    exact IntV.toInt_ofInt_neg_one (by norm_num)

end Claims.GetLastLoc
