import Proof.Lane

/-!
# `slot_mappings_i64`: one trip of a request's loop without context parallelism

Trip `t` of program `(g, b)` (`gen_..._L121_2`, the loop body when `CP_SIZE = 1`) covers the
tokens `X, …, X + 1023` (`X = qsl b + 1024 t`) below `qsl (b + 1)`: it loads their positions, loads
the block numbers of the lanes that need one, and stores each token's slot.
-/

namespace Claims.SlotMappings

open TVA

/-- The element of a block table a lane reads lies in the table's tensor. -/
theorem bt_elem_mem {d : Inst} {g r c : Nat} (hr : r < d.rows) (hc : c < d.cols g) :
    btIdx d g r c ∈ btElems d g := ⟨r, c, hr, hc, rfl⟩

open Translated.Claims.SlotMappings in
/-- **One trip of a request's loop, `CP_SIZE = 1`.** -/
theorem safe_trip_nocp {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    {g b : Nat} (hg : g < d.G) (hb : b < d.R) (hC : d.CP_SIZE = 1) {kv : I32}
    (hkv : kv.toInt = d.bsz g) {en : Bool} (hen : en = true ↔ d.en g = 1)
    {stride : I64} (hstride : stride.toInt = d.bstride g) {req : I64}
    (hreq : req.toInt = idx d init b) {real : Bool} (hreal : real = decide (0 ≤ idx d init b))
    {end_idx : I32} (hend : end_idx.toInt = qsl d init (b + 1)) {i : I32} {X : Nat}
    (hi : i.toInt = X) (hL : qsl d init b ≤ X) (hXH : (X : Int) < qsl d init (b + 1))
    {m : Mem} (hm : Inv d init m) {SP : Ptr .i64}
    (hSP : SP = d.slot_mappings.ptr ((g * d.S : Nat) : Int)) {P : Ptr .i32}
    (hP : 0 < (d.bt g).len → P = (d.bt g).ptr 0) :
    Safe E (Rall d) (d.slot_mappings.elems (tok d g X (min (qsl d init (b + 1)) (X + 1024))))
      (fun _ m' => (∀ x : Nat, X ≤ x → (x : Int) < min (qsl d init (b + 1)) (X + 1024) →
          ∃ w : I64, m'.read .i64 (d.slot_mappings.ptr ((g * d.S + x : Nat) : Int)).addr = some w ∧
            w.toInt = slotV d init g b x) ∧
        (∀ z, z ∉ d.slot_mappings.elems (tok d g X (min (qsl d init (b + 1)) (X + 1024))) →
          m' z = m z) ∧ (∀ z, m z ≠ none → m' z ≠ none))
      m (gen_compute_slot_mappings_kernel_L121_2 (d.positions.ptr 0) SP P stride kv en req real
        end_idx i ()) := by
  set H := qsl d init (b + 1) with hHdef
  have hN := hd.N_le
  have hHN : H ≤ d.N := (qsl_range hpre (show b + 1 ≤ d.R by omega)).2
  have hHP : H ≤ d.npos :=
    le_trans (qsl_mono hpre (show b + 1 ≤ d.R by omega) (le_refl _)) (qsl_ok' hpre).2.2.2
  have hX : X ≤ 2 ^ 22 := by
    have : (d.N : Int) ≤ 2 ^ 22 := by exact_mod_cast hN
    omega
  have hLH : qsl d init b < H := lt_of_le_of_lt hL hXH
  have hB := (hd.bsz_pos g hg).1
  have hbs0 : (0 : Int) < d.bsz g := by exact_mod_cast hB
  have hpv := valid_inv hd hm (pre_pos_valid hpre)
  have hbtv := valid_inv hd hm (pre_bt_valid hpre hg)
  simp only [gen_compute_slot_mappings_kernel_L121_2]
  -- the value loaded by a masked-off lane of the positions
  refine safe_convert (d := .i32) (d' := .i64) (x := (tl.full [1024] (IntV.ofInt 0 : I32)))
    (fun _ => ⟨_, rfl⟩) fun c63 h63 => ?_
  -- the positions
  let gP : Idx [1024] → Nat := fun l => X + (l.1 : Nat)
  let enP : Idx [1024] → Bool := fun l => decide ((X : Int) + (l.1 : Nat) < H)
  have hmaskP : ∀ l, (Tensor.lt ((bc i : Tensor [1024] I32) + tl.arange 0 1024)
      (bc end_idx : Tensor [1024] I32)).get l = enP l := by
    intro l; rw [Tensor.get_lt, bc, Tensor.get_full, IntV.lt_eq, offset_lane hi hX, hend]
  have hptrP : ∀ l, enP l = true →
      (d.positions.ptr 0 + ((bc i : Tensor [1024] I32) + tl.arange 0 1024)).get l =
        d.positions.ptr (gP l : Int) := by
    intro l _
    rw [Tensor.get_ptrAdd, Buf.ptr_offset, offset_lane hi hX]
    simp only [gP]; push_cast; ring_nf
  have hinP : ∀ l, enP l = true → gP l < d.positions.len := by
    intro l he
    have h1 := of_decide_eq_true he
    have := hd.positions_fits (gP l) (by simp only [gP]; omega)
    simpa [positionsIdx] using this
  have hinP' : ∀ l : Idx [1024], (X : Int) + (l.1 : Nat) < H → gP l < d.npos := by
    intro l he; simp only [gP]; omega
  have hRP : d.positions.elems (Buf.img gP enP) ⊆ Rall d := by
    rintro z ⟨j, ⟨l, he, rfl⟩, hz⟩
    have h1 := of_decide_eq_true he
    exact rall_pos ⟨gP l, ⟨gP l, by simp only [gP]; omega, rfl⟩, hz⟩
  refine safe_load_buf d.positions (Buf.addrs_of_get _ hmaskP hptrP) hinP hpv hRP
    fun pv hpvr hpvo => ?_
  have hposv : ∀ l : Idx [1024], (pv.get l).toInt =
      if (X : Int) + (l.1 : Nat) < H then pos d init (X + (l.1 : Nat)) else 0 := by
    intro l
    by_cases he : (X : Int) + (l.1 : Nat) < H
    · rw [ite_eq_left he]
      have h := hpvr l (decide_eq_true he)
      rw [read_inv hm hd.slot_mappings_positions_disj
        (S := positionsElems d) (j := gP l) ⟨gP l, hinP' l he, rfl⟩] at h
      show (pv.get l).toInt = (Buf.val init d.positions (X + (l.1 : Nat))).toInt
      rw [Buf.val_of_read h]
    · rw [ite_eq_right he]
      have h := hpvo l (by simp only [enP, he, decide_false]) c63 rfl
      rw [h, ConvRel.toInt_i32_i64 (h63 l)]
      exact IntV.I32.toInt_ofInt (by norm_num)
  -- lines 142-143: the block index and offset
  refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar kv) (fun _ => ⟨_, rfl⟩)
    fun c65 h65 => ?_
  have hbs65 : c65.item.toInt = (d.bsz g : Int) := by
    show (c65.get ()).toInt = _
    rw [ConvRel.toInt_i32_i64 (h65 ())]; exact hkv
  have hbs65' : (0 : Int) < c65.item.toInt := by rw [hbs65]; exact hbs0
  refine safe_idiv (fun l => div?_some _ (by rw [bc, Tensor.get_full]; exact hbs65')) fun q hq => ?_
  refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar kv) (fun _ => ⟨_, rfl⟩)
    fun c67 h67 => ?_
  have hbs67 : c67.item.toInt = (d.bsz g : Int) := by
    show (c67.get ()).toInt = _
    rw [ConvRel.toInt_i32_i64 (h67 ())]; exact hkv
  have hbs67' : (0 : Int) < c67.item.toInt := by rw [hbs67]; exact hbs0
  refine safe_irem (fun l => rem?_some _ (by rw [bc, Tensor.get_full]; exact hbs67')) fun bo hbo => ?_
  -- the lanes' positions, quotients and offsets
  have hpos0 : d.en g = 1 → 0 ≤ idx d init b → ∀ l : Idx [1024], 0 ≤ (pv.get l).toInt := by
    intro he hidx l
    rw [hposv l]
    split_ifs with hin
    · have hx : qsl d init b ≤ ((X + (l.1 : Nat) : Nat) : Int) := by push_cast; omega
      have hx2 : ((X + (l.1 : Nat) : Nat) : Int) < qsl d init (b + 1) := by push_cast; omega
      exact (tok_ok' hpre hg hb (hinP' l hin) he hidx hx hx2).1
    · exact le_refl _
  have hqv : ∀ l : Idx [1024], 0 ≤ (pv.get l).toInt →
      (q.get l).toInt = (pv.get l).toInt / (d.bsz g : Int) := by
    intro l h
    rw [IntV.toInt_of_div? (hq l) h (by rw [bc, Tensor.get_full]; exact hbs65'), bc, Tensor.get_full, hbs65]
  have hbov : ∀ l : Idx [1024], 0 ≤ (pv.get l).toInt →
      (bo.get l).toInt = (pv.get l).toInt % (d.bsz g : Int) := by
    intro l h
    rw [IntV.toInt_of_rem? (hbo l) h (by rw [bc, Tensor.get_full]; exact hbs67'), bc, Tensor.get_full, hbs67]
  -- lines 144-148: the block numbers
  set bi : Tensor [1024] I64 := tl.where (bc en) q (bc (IntV.ofInt 0 : I64)) with hbi
  have hbiv : ∀ l : Idx [1024], (bi.get l).toInt = if en = true then (q.get l).toInt else 0 := by
    intro l
    simp only [hbi, tl.where, Tensor.get_where, bc, Tensor.get_full]
    cases en
    · simp only [Bool.false_eq_true, ite_false]; exact IntV.I64.toInt_ofInt (x := 0) (by norm_num)
    · simp only [ite_true]
  let enB : Idx [1024] → Bool := fun _ => real
  have hreal' : real = true → 0 ≤ idx d init b := by
    intro h; rw [hreal] at h; exact of_decide_eq_true h
  have hcol : ∀ l : Idx [1024], enB l = true →
      0 ≤ (bi.get l).toInt ∧ (bi.get l).toInt < (d.cols g : Int) := by
    intro l he
    have hidx := hreal' he
    obtain ⟨hr, hc⟩ := row_ok' hpre hb hg hidx hLH
    rw [hbiv l]
    split_ifs with hen'
    · have heng : d.en g = 1 := hen.mp hen'
      have hp := hpos0 heng hidx l
      rw [hqv l hp]
      by_cases hin : (X : Int) + (l.1 : Nat) < H
      · have hposl : (pv.get l).toInt = pos d init (X + (l.1 : Nat)) := by
          rw [hposv l, ite_eq_left hin]
        have hx : qsl d init b ≤ ((X + (l.1 : Nat) : Nat) : Int) := by push_cast; omega
        have hx2 : ((X + (l.1 : Nat) : Nat) : Int) < qsl d init (b + 1) := by push_cast; omega
        have htok := (tok_ok' hpre hg hb (hinP' l hin) heng hidx hx hx2).2
          ⟨⟨heng, hidx⟩, cpLocal_of d g _ (Or.inl hC)⟩
        have hc1 := htok.1.1
        rw [cpPos_one d g _ hC] at hc1
        rw [hposl]
        exact ⟨Int.ediv_nonneg (by rw [← hposl]; exact hp) hbs0.le, hc1⟩
      · have hposl : (pv.get l).toInt = 0 := by rw [hposv l, ite_eq_right hin]
        rw [hposl]
        simp only [Int.zero_ediv]
        exact ⟨le_refl _, by exact_mod_cast hc⟩
    · exact ⟨le_refl _, by exact_mod_cast hc⟩
  let gB : Idx [1024] → Nat := fun l => (idx d init b * (d.bstride g : Int) + (bi.get l).toInt).toNat
  have hgB : ∀ l : Idx [1024], enB l = true →
      gB l = btIdx d g (Int.toNat (idx d init b)) (Int.toNat (bi.get l).toInt) := by
    intro l he
    have hidx := hreal' he
    obtain ⟨c0, c1⟩ := hcol l he
    have e : idx d init b * (d.bstride g : Int) + (bi.get l).toInt =
        ((Int.toNat (idx d init b) * d.bstride g + Int.toNat (bi.get l).toInt : Nat) : Int) := by
      push_cast; rw [Int.toNat_of_nonneg hidx, Int.toNat_of_nonneg c0]
    simp only [gB, btIdx]
    rw [e, Int.toNat_natCast]
  have hmem : ∀ l : Idx [1024], enB l = true → gB l ∈ btElems d g := by
    intro l he
    rw [hgB l he]
    have hidx := hreal' he
    obtain ⟨hr, hc⟩ := row_ok' hpre hb hg hidx hLH
    obtain ⟨c0, c1⟩ := hcol l he
    exact bt_elem_mem (by omega) (by omega)
  have hinB : ∀ l : Idx [1024], enB l = true → gB l < (d.bt g).len := by
    intro l he
    rw [hgB l he]
    have hidx := hreal' he
    obtain ⟨hr, hc⟩ := row_ok' hpre hb hg hidx hLH
    obtain ⟨c0, c1⟩ := hcol l he
    exact hd.bt_fits g _ _ hg (by omega) (by omega)
  have hmaskB : ∀ l : Idx [1024], (bc (true && real) : Tensor [1024] Bool).get l = enB l := by
    intro l; simp [bc, enB]
  have hptrB : ∀ l : Idx [1024], enB l = true →
      (P + req * stride + bi).get l = (d.bt g).ptr (gB l : Int) := by
    intro l he
    have hidx := hreal' he
    rw [hP (by have := row_fits hd hpre hg hb hidx hLH; omega)]
    obtain ⟨c0, c1⟩ := hcol l he
    obtain ⟨r0, r1, r2⟩ := row_fits hd hpre hg hb hidx hLH
    have hmul : (req * stride).toInt = idx d init b * (d.bstride g : Int) :=
      IntV.toInt_mul hreq hstride (IntV.I64.sfits (by omega) (by omega))
    have h0 : 0 ≤ idx d init b * (d.bstride g : Int) + (bi.get l).toInt := by omega
    rw [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, Buf.ptr_offset, hmul]
    simp only [gB]; rw [Int.toNat_of_nonneg h0]; ring_nf
  have hRB : (d.bt g).elems (Buf.img gB enB) ⊆ Rall d := by
    rintro z ⟨j, ⟨l, he, rfl⟩, hz⟩
    exact rall_bt hg ⟨gB l, hmem l he, hz⟩
  refine safe_load_buf (d.bt g) (Buf.addrs_of_get _ hmaskB hptrB) hinB hbtv hRB
    fun bn hbnr hbno => ?_
  -- lines 149-154: the slots and the store
  refine safe_convert (d := .i32) (d' := .i64) (x := bn * (bc kv : Tensor [1024] I32))
    (fun _ => ⟨_, rfl⟩) fun c70 h70 => ?_
  refine safe_last ?_
  refine safe_store_row hd hg hHN hSP (offset_lane hi hX) hend hXH _ (le_refl _) hm.2
    fun m' hread hfr hpres => Safe.ret ⟨fun x h1 h2 => ?_, hfr, hpres⟩
  rw [lt_min_iff] at h2
  have hl : x - X < 1024 := by omega
  have h := hread (⟨x - X, hl⟩, ()) (by push_cast; omega)
  rw [show X + (x - X) = x by omega] at h
  refine ⟨_, h, ?_⟩
  set l : Idx [1024] := (⟨x - X, hl⟩, ()) with hldef
  have hxl : X + (l.1 : Nat) = x := by simp only [hldef]; omega
  have hin : (X : Int) + (l.1 : Nat) < H := by
    have : ((X + (l.1 : Nat) : Nat) : Int) = x := by rw [hxl]
    push_cast at this; omega
  have hposl : (pv.get l).toInt = pos d init x := by rw [hposv l, ite_eq_left hin, hxl]
  have hx1 : qsl d init b ≤ (x : Int) := by omega
  have hx2 : (x : Int) < qsl d init (b + 1) := by omega
  have hxn : x < d.npos := by
    have := hinP' l hin
    simpa only [gP, hxl] using this
  have hcp : ∀ p, cpPos d g p = p := fun p => cpPos_one d g p hC
  have hbsz31 : (d.bsz g : Int) < 2 ^ 31 := by
    have := (hd.bsz_pos g hg).2
    have : d.bsz g ≤ d.bsz g * d.CP_SIZE := Nat.le_mul_of_pos_right _ (by omega)
    have : d.bsz g < 2 ^ 31 := by omega
    exact_mod_cast this
  simp only [tl.where, Tensor.get_where, bc, Tensor.get_full]
  by_cases hs : hasSlotV d init g b x
  · have hs' : (d.en g = 1 ∧ 0 ≤ idx d init b) ∧ cpLocal d g (pos d init x) := hs
    obtain ⟨⟨heng, hidx⟩, hloc⟩ := hs'
    have hen' : en = true := hen.mpr heng
    have hreal1 : real = true := by rw [hreal]; exact decide_eq_true hidx
    have hp := hpos0 heng hidx l
    have hp' : 0 ≤ pos d init x := by rw [← hposl]; exact hp
    have htok := (tok_ok' hpre hg hb hxn heng hidx hx1 hx2).2 hs
    obtain ⟨⟨hc1, e0⟩, e1⟩ := htok
    simp only [hcp] at hc1 e0 e1
    have e0' : -2 ^ 31 ≤ (btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) := by
      push_cast at e0; linarith
    have e1' : (btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) < 2 ^ 31 := by
      push_cast at e1; linarith
    have henB : enB l = true := hreal1
    have hbi' : (bi.get l).toInt = pos d init x / (d.bsz g : ℤ) := by
      rw [hbiv l, ite_eq_left hen', hqv l hp, hposl]
    have hr := hbnr l henB
    rw [read_inv hm (hd.slot_mappings_bt_disj g hg) (S := btElems d g) (hmem l henB)] at hr
    have hbnv : bn.get l = btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ))) := by
      have := Buf.val_of_read hr
      rw [hgB l henB, hbi'] at this
      exact this.symm
    have hprod : (bn.get l * kv).toInt = (btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) := by
      refine IntV.toInt_mul (by rw [hbnv]) hkv (IntV.I32.sfits e0' e1')
    have hc70 : (c70.get l).toInt = (btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) := by
      rw [ConvRel.toInt_i32_i64 (h70 l), Tensor.get_mul, bc, Tensor.get_full]
      exact hprod
    have hmod0 : 0 ≤ pos d init x % (d.bsz g : ℤ) := Int.emod_nonneg _ hbs0.ne'
    have hmod1 : pos d init x % (d.bsz g : ℤ) < d.bsz g := Int.emod_lt_of_pos _ hbs0
    have hsum : ((c70 + bo).get l).toInt =
        (btF d init g (Int.toNat (idx d init b)) (Int.toNat (pos d init x / (d.bsz g : ℤ)))).toInt * (d.bsz g : ℤ) +
          pos d init x % (d.bsz g : ℤ) := by
      rw [Tensor.get_add]
      exact IntV.toInt_add hc70 (by rw [hbov l hp, hposl]) (IntV.I64.sfits (by omega) (by omega))
    rw [slotV_pos hs, hcp]
    simp only [hen', hreal1, Bool.and_self, ite_true]
    exact hsum
  · rw [slotV_neg hs]
    by_cases hER : en = true ∧ real = true
    · exfalso
      exact hs ⟨⟨hen.mp hER.1, hreal' hER.2⟩, cpLocal_of d g _ (Or.inl hC)⟩
    · have : (en && real) = false := by
        cases en <;> cases real <;> first | rfl | exact absurd ⟨rfl, rfl⟩ hER
      rw [this]
      simp only [Bool.false_eq_true, ite_false]
      exact IntV.I64.toInt_ofInt (by norm_num)

end Claims.SlotMappings
