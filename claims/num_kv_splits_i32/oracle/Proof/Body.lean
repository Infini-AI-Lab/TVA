import Proof.Loop

/-!
# The walk

`safe_program` walks the generated code of `model`: the dispatcher selects one of the four
signatures (`seq_lens` `int64` or `int32`, with or without `uneven_batch`), whose `gen_` body is
unfolded and walked op by op with the rules of the proof kit (`safe_load_buf`, `safe_convert`,
`safe_store1`, `safe_itof`, ..., and `safe_cdiv_s`, `ps_bind` of `Proof/Tail.lean`). The loop is
`safe_loop32`/`safe_loop64` of `Proof/Loop.lean`, stated about the generated `gen_<sig>_L107`.
-/

namespace Claims.NumKvSplits

open TVA

/-- The disjointness of the two write footprints. -/
theorem Wu_Wout {d : Inst} (hd : d.ok) : Disjoint (Wu d) (Wout d) := by
  unfold Wu Wout
  split_ifs with hu
  · exact (hd.out_uneven_disj hu).symm
  · exact Set.empty_disjoint _

macro "ob" : tactic => `(tactic| first | omega | (norm_num <;> omega))

theorem safe_mem_eq {α : Type} {E : Env} {R W : Set Int} {Q : α → Mem → Prop} {m m' : Mem}
    {p : Prog α} (h : m' = m) (hs : Safe E R W Q m' p) : Safe E R W Q m p := h ▸ hs

set_option maxHeartbeats 8000000 in
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} {sq : Nat → d.dL.Val}
    (hvs : d.seq.Valid init) (hvo : d.out.Valid init) (hvu : d.hasUneven = true → d.uneven.Valid init)
    (hsq : ∀ i, i < d.S → init.read d.dL (d.seq.ptr (i : ℤ)).addr = some (sq i))
    (hass : Assumes d sq) {E : Env}
    (hP : Device E.P) (c : Ctx) :
    Safe E (Rd d) (Wu d ∪ Wout d) (fun _ m => Qf d sq m) init ((model d).body c) := by
  have hdL0 := hd.dL_dtype
  revert sq
  rcases d with ⟨dL, S, G, H, Hkv, K, C, MAX, hU, seq, out, uneven⟩
  have hdL : dL = .i64 ∨ dL = .i32 := hdL0
  clear hdL0
  set d : Inst := ⟨dL, S, G, H, Hkv, K, C, MAX, hU, seq, out, uneven⟩ with hdd
  rcases hdL with rfl | rfl <;> cases hU
  all_goals intro sq hsq hass
  all_goals first
    | (show Safe _ _ _ _ _ ((Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i64_none _ _ _ _ _ _ _ _ _).body c)
       simp only [Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i64_none])
    | (show Safe _ _ _ _ _ ((Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i64_some _ _ _ _ _ _ _ _ _ _).body c)
       simp only [Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i64_some])
    | (show Safe _ _ _ _ _ ((Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i32_none _ _ _ _ _ _ _ _ _).body c)
       simp only [Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i32_none])
    | (show Safe _ _ _ _ _ ((Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i32_some _ _ _ _ _ _ _ _ _ _).body c)
       simp only [Translated.Claims.NumKvSplits.gen_get_num_kv_splits_triton_i32_some])
  all_goals
    -- lines 73-75: the two loads and the folds of `tl.max`, `tl.min`
    refine safe_load_buf d.seq (seq_addrs hd) (fun i hi => load_in hd hi) hvs (load_sub hd)
      fun v0 h0a h0b => ?_
    have hv0a := load_a hd h0a
    have hv0b := load_b hd (o := ofW _ (IntV.ofInt 0)) (fun _ => rfl) h0b
    generalize hMX : Tensor.foldAll IntV.max _ v0 = MX
    have hmx : MX.toInt = maxLen d sq := by rw [← hMX]; exact max_val hd hass hsq hv0a hv0b
    refine safe_load_buf d.seq (seq_addrs hd) (fun i hi => load_in hd hi) hvs (load_sub hd)
      fun v1 h1a h1b => ?_
    have hv1a := load_a hd h1a
    have hv1b := load_b hd (o := ofW _ MX) (fun _ => rfl) h1b
    generalize hMN0 : Tensor.foldAll IntV.min _ v1 = MN0
    have hmn0 : MN0.toInt = minLen0 d sq := by rw [← hMN0]; exact min_val hd hass hsq hmx hv1a hv1b
    -- lines 77-78: the rule
    rw [ite_pure]
    generalize hMN : ite (_ = true) MX MN0 = MN
    obtain ⟨hM1, hM2, -⟩ := maxLen_bounds hd hass
    obtain ⟨hm1, hm2⟩ := minLen0_bounds hd hass
    have hp := pow_wZ hd.dL_dtype
    have hw := w_two hd
    have h8 : (MX * IntV.ofInt 8).toInt = maxLen d sq * 8 := by
      refine IntV.toInt_mul hmx (IntV.toInt_ofInt (by omega)
        (by rw [IntV.sfits_iff]; constructor <;> omega)) ?_
      rw [IntV.sfits_iff]; constructor <;> omega
    have h10 : (MN0 * IntV.ofInt 10).toInt = minLen0 d sq * 10 := by
      refine IntV.toInt_mul hmn0 (IntV.toInt_ofInt (by omega)
        (by rw [IntV.sfits_iff]; constructor <;> omega)) ?_
      rw [IntV.sfits_iff]; constructor <;> omega
    have hmn : MN.toInt = minLen d sq := by
      rw [← hMN, IntV.lt_eq, h8, h10]
      unfold minLen
      by_cases h : maxLen d sq * 8 < minLen0 d sq * 10
      · simp [h, hmx]
      · simp [h, hmn0]
    rw [pure_bind]
    have hc : (MN.lt MX) = decide (minLen d sq < maxLen d sq) := by
      rw [IntV.lt_eq, hmn, hmx]
    -- lines 79-80: `uneven_batch`, stored when given
    first
    | (have hhu : d.hasUneven = true := rfl
       refine safe_convert (fun _ => ⟨IntV.ofInt (if (MN.lt MX) = true then 1 else 0), rfl⟩)
         fun u hu' => ?_
       refine Safe.seq (W₁ := Wu d) (W₂ := Wout d) ?_ (Wu_Wout hd)
       refine safe_last ?_
       have hU : Wu d = d.uneven.elems (unevenElems d) := by simp [Wu, hhu]
       have hv := hvu hhu
       have hlen := uneven_len' hd hhu
       have hok : init.Writable .i32 (d.uneven.ptr 0).addr :=
         Buf.writable d.uneven hv (i := 0) (by omega)
       have hspan : Mem.span .i32 (d.uneven.ptr 0).addr ⊆ Wu d := by
         rw [hU]; exact Buf.span_sub_elems d.uneven (S := unevenElems d) (j := 0) mem_unevenElems
       refine safe_store1 hok hspan fun m1 hread hframe => safe_ret ?_
       have hu : d.hasUneven = true → ∃ u : I32, m1.read .i32 (d.uneven.ptr 0).addr = some u ∧
           u.toInt = if minLen d sq < maxLen d sq then 1 else 0 := by
         intro _
         refine ⟨u.item, hread, ?_⟩
         have h := hu' ()
         change u.item = IntV.ofInt (if (MN.lt MX) = true then 1 else 0) at h
         rw [h, hc]
         split_ifs with h1 h2 h2
         · exact IntV.toInt_ofInt_one (by norm_num)
         · simp at h1; exact absurd h1 h2
         · simp at h1; exact absurd h2 (not_lt.mpr h1)
         · exact IntV.toInt_ofInt_zero
       have hfr : ∀ x, x ∉ Wu d → m1 x = init x := fun x hx => hframe x fun hx' => hx (hspan hx')
       have hv1 : d.out.Valid m1 := Buf.valid_of_agree hvo fun x hx => by
         by_cases hxs : x ∈ Mem.span .i32 (d.uneven.ptr 0).addr
         · exact Mem.present_of_read hread x hxs
         · rw [hframe x hxs]; exact hvo.2.2.2 x hx
       skip)
    | (have hhu : d.hasUneven = false := rfl
       have hW : Wu d = ∅ := by simp [Wu, hhu]
       rw [hW, Set.empty_union]
       obtain ⟨m1, hm1⟩ : ∃ m1 : Mem, m1 = init := ⟨_, rfl⟩
       refine safe_mem_eq hm1 ?_
       have hu : d.hasUneven = true → ∃ u : I32, m1.read .i32 (d.uneven.ptr 0).addr = some u ∧
           u.toInt = if minLen d sq < maxLen d sq then 1 else 0 :=
         fun h => absurd h (by simp [hhu])
       have hfr : ∀ x, x ∉ Wu d → m1 x = init x := fun x _ => by rw [hm1]
       have hv1 : d.out.Valid m1 := by rw [hm1]; exact hvo
       skip)
    -- lines 81-108, from `m1`
    refine Safe.mono (Q := fun _ m => Qout d sq m ∧ ∀ x, x ∉ Wout d → m x = m1 x) ?_ ?_ subset_rfl
    · have hsl : ∀ i : Idx [d.MAX - 0], IntV.toInt (v1.get i) =
          if i.1.val < d.S then dLInt (sq i.1.val) else maxLen d sq := by
        intro i
        show (toW d.dL (v1.get i)).toInt = _
        split_ifs with hi
        · exact lane_len hd (hsq i.1.val hi) (hv1a i hi)
        · rw [hv1b i (Nat.le_of_not_lt hi)]
          exact (congrArg IntV.toInt (toW_ofW hd.dL_dtype MX)).trans hmx
      have hK1 : (1 : ℤ) ≤ d.K := by exact_mod_cast hd.k_pos
      have hK2 : (d.K : ℤ) ≤ 2 ^ 22 := by exact_mod_cast hd.k_le
      obtain ⟨hn1', hn2'⟩ := minLen_bounds hd hass
      refine safe_cdiv_s (by norm_num) ?_ fun q1 hq1 => ?_
      · erw [hmx, hmn]; ob
      have hq : q1.item.toInt = cdivZ (maxLen d sq) (minLen d sq) := by erw [hq1, hmx, hmn]
      generalize hmk : (tl.iminimum q1 (Tensor.scalar _)).item = mk1
      have hmin : mk1.toInt = min (cdivZ (maxLen d sq) (minLen d sq)) d.K := by
        rw [← hmk]
        change (q1.item.min _).toInt = _
        rw [IntV.toInt_min, hq]
        congr 1
        first | exact K_cast_val hd | exact IntV.I32.toInt_ofNat (by have := hd.k_le; ob)
      have hq1p := cdivZ_pos hM1 hn1'
      refine safe_cdiv_s (by norm_num) ?_ fun c1t hc1' => ?_
      · erw [hmx, hmin]
        refine ⟨by ob, lt_of_lt_of_le (by norm_num) (le_min hq1p hK1), ?_⟩
        have := min_le_right (cdivZ (maxLen d sq) (minLen d sq)) (d.K : ℤ)
        ob
      have hc1 : c1t.item.toInt = chunk1 d sq := by erw [hc1', hmx, hmin]; rfl
      -- lines 85-88
      set L : ℕ := (maxLen d sq).toNat with hL
      have hLz : (L : ℤ) = maxLen d sq := Int.toNat_of_nonneg (by omega)
      have hL1 : 1 ≤ L := by omega
      have hL2 : L ≤ 2 ^ 22 := by omega
      have hC1 := hd.c_pos
      have hC2 := hd.c_le
      have hstd : Format.binary32.Std := by decide
      refine safe_itof hstd fun msl hmsl => ?_
      refine safe_div (fun i => hP.divTotal _ _ _) fun ext hext => ?_
      refine safe_math (fn := .log2) (fun i => hP.mathTotal _ _ _) fun lg hlg => ?_
      refine safe_maximum fun mx hmx' => ?_
      refine safe_itof hstd fun dcc hdcc => ?_
      refine safe_mul fun prod hprod => ?_
      have hmsl0 : tl.ItofRel .binary32 (L : ℤ) (msl.get ()) := by
        have := hmsl (); rw [hLz, ← hmx]; exact this
      have hdcc0 : tl.ItofRel .binary32 (d.C : ℤ) (dcc.get ()) := by
        have := hdcc (); rwa [show ((Tensor.scalar (IntV.ofNat d.C : I32)).get ()).toInt = d.C from
          IntV.I32.toInt_ofNat (by omega)] at this
      obtain ⟨hpf, hpC, hpv⟩ := core_chain hP hL1 hL2 hC1 hC2 hmsl0 (hext ()) (hlg ()) (hmx' ())
        hdcc0 (hprod ())
      have hlogb : max (Real.logb 2 ((L : ℝ) / 64)) 1 ≤ 16 := by
        have ha1 : (2 : ℝ) ^ (-6 : ℤ) ≤ (L : ℝ) / 64 := by
          have : (1 : ℝ) ≤ L := by exact_mod_cast hL1
          have e : (2 : ℝ) ^ (-6 : ℤ) = 1 / 64 := by norm_num [zpow_neg]
          rw [e]; linarith
        have ha2 : (L : ℝ) / 64 ≤ 2 ^ (16 : ℤ) := by
          have : (L : ℝ) ≤ 2 ^ 22 := by exact_mod_cast hL2
          have e : (2 : ℝ) ^ (16 : ℤ) = 2 ^ 22 / 64 := by norm_num
          rw [e]; linarith
        exact max_le (logb_bounds ha1 ha2).2 (by norm_num)
      have hCr : (d.C : ℝ) ≤ 2 ^ 16 := by exact_mod_cast hC2
      have hCr1 : (1 : ℝ) ≤ d.C := by exact_mod_cast hC1
      have hτ : (d.C : ℝ) * 2 ^ (-17 : ℤ) ≤ 1 / 2 := by
        have : (2 : ℝ) ^ (-17 : ℤ) = 1 / 2 ^ 17 := by norm_num [zpow_neg]
        rw [this]; nlinarith
      have hv16 : (d.C : ℝ) * max (Real.logb 2 ((L : ℝ) / 64)) 1 ≤ d.C * 16 :=
        mul_le_mul_of_nonneg_left hlogb (by positivity)
      have hpup : (prod.get ()).toReal ≤ d.C * 16 + 1 / 2 := by
        have := (abs_le.mp hpv).2; linarith
      obtain ⟨hex, hall⟩ := trunc_spec hpf (by linarith) (by nlinarith)
      refine safe_ftoi hstd (fun _ => hex) fun e0 he => ?_
      have hcoreok : ((((d.C : ℤ) ≤ e0.item.toInt) ∧ ((e0.item.toInt : ℝ) ≤ coreExact d sq +
            ((d.C : ℝ) * ((2 : ℝ) ^ (-17 : ℤ))))) ∧
          (coreExact d sq - ((d.C : ℝ) * ((2 : ℝ) ^ (-17 : ℤ))) < ((e0.item.toInt + (1 : ℤ) : ℤ) : ℝ))) := by
        obtain ⟨hlo, hhi⟩ := hall _ (he ())
        change ((e0.item.toInt : ℤ) : ℝ) ≤ _ at hlo
        change _ < ((e0.item.toInt : ℤ) : ℝ) + 1 at hhi
        have hcore : coreExact d sq = (d.C : ℝ) * max (Real.logb 2 ((L : ℝ) / 64)) 1 := by
          unfold coreExact; rw [← hLz, Int.cast_natCast]
        have hv := abs_le.mp hpv
        refine ⟨⟨?_, ?_⟩, ?_⟩
        · have : ((d.C : ℤ) : ℝ) < ((e0.item.toInt + 1 : ℤ) : ℝ) := by
            push_cast; exact lt_of_le_of_lt hpC hhi
          have := (Int.cast_lt (R := ℝ)).mp this
          omega
        · rw [hcore]; exact le_trans hlo (by linarith)
        · rw [hcore]; push_cast; linarith
      have hE21 : e0.item.toInt ≤ 2 ^ 21 := by
        obtain ⟨hlo, -⟩ := hall _ (he ())
        change ((e0.item.toInt : ℤ) : ℝ) ≤ _ at hlo
        have : (e0.item.toInt : ℝ) ≤ 2 ^ 21 := by nlinarith
        exact_mod_cast this
      generalize he0 : e0.item = ee at hcoreok hE21 ⊢
      have he1 : 1 ≤ ee.toInt := le_trans (by exact_mod_cast hd.c_pos : (1 : ℤ) ≤ (d.C : ℤ)) hcoreok.1.1
      have he2 := hE21
      -- lines 89-99
      have hp := pow_wZ hd.dL_dtype
      obtain ⟨hM1, hM2, -⟩ := maxLen_bounds hd hass
      obtain ⟨hT1, hT2⟩ := tokenGrid_bounds hd
      have hgrid : ((d.S * d.G * d.H : ℕ) : ℤ) ≤ 2 ^ 30 := by exact_mod_cast hd.grid_le
      push_cast at hgrid
      have hH : (d.H : ℤ) < 2 ^ 31 := by
        have : (d.H : ℤ) ≤ d.S * d.G * d.H := by
          have h1 : (1 : ℤ) ≤ (d.S : ℤ) * d.G := by
            have : 1 ≤ d.S * d.G := Nat.one_le_iff_ne_zero.mpr (by have := hd.s_pos; have := hd.g_pos; positivity)
            exact_mod_cast this
          nlinarith
        omega
      have hH0 : (1 : ℤ) ≤ d.H := by have := hd.hkv_pos; have := hd.hkv_le; omega
      have hHv : (IntV.ofNat d.H : I32).toInt = d.H := IntV.I32.toInt_ofNat (by omega)
      have hSv : (IntV.ofNat d.S : I32).toInt = d.S := IntV.I32.toInt_ofNat (by have := hd.s_le; omega)
      have hGv : (IntV.ofNat d.G : I32).toInt = d.G := by
        have : (d.G : ℤ) < 2 ^ 31 := by
          have : (d.G : ℤ) ≤ d.S * d.G := by have := hd.s_pos; nlinarith
          nlinarith
        exact IntV.I32.toInt_ofNat (by omega)
      have hSG : (IntV.ofNat d.S * IntV.ofNat d.G : I32).toInt = (d.S : ℤ) * d.G :=
        IntV.toInt_mul hSv hGv (by
          rw [IntV.I32.sfits_iff]; constructor
          · have : (0 : ℤ) ≤ (d.S : ℤ) * d.G := by positivity
            omega
          · have : (d.S : ℤ) * d.G ≤ d.S * d.G * d.H := by nlinarith
            omega)
      have hKv : (IntV.ofNat d.K : I32).toInt = d.K := IntV.I32.toInt_ofNat (by have := hd.k_le; omega)
      have hK1 : (1 : ℤ) ≤ d.K := by exact_mod_cast hd.k_pos
      have hK2 : (d.K : ℤ) ≤ 2 ^ 22 := by exact_mod_cast hd.k_le
      refine safe_idiv (fun _ => ?_) fun g hg => ?_
      · have hHkv : (IntV.ofNat d.Hkv : I32).toInt = d.Hkv := IntV.I32.toInt_ofNat (by have := hd.hkv_le; omega)
        obtain ⟨q, hq, -⟩ := IntV.div?_of_nonneg (a := (IntV.ofNat d.H : I32))
          (b := (IntV.ofNat d.Hkv : I32)) (by rw [hHv]; omega)
          (by rw [hHkv]; exact_mod_cast hd.hkv_pos)
        exact ⟨q, hq⟩
      have hgv : g.item.toInt = (d.H : ℤ) / d.Hkv := group_val hd (hg ())
      refine ps_bind (P := fun tg : I32 × I32 => tg.1.toInt = tokenGrid d) ?_ fun tg htg => ?_
      · intro α' W' Q' k' hk'
        by_cases h1 : (d.H : ℤ) / d.Hkv = 1
        · have hc : g.item.eq (IntV.ofInt 1) = true := by
            rw [IntV.eq_eq, hgv, h1, IntV.I32.toInt_ofInt (by norm_num)]; simp
          rw [ite_eq_left hc, pure_bind]
          refine hk' _ ?_
          dsimp only
          have hp0 : (0 : ℤ) ≤ (d.S : ℤ) * d.G * d.H := by positivity
          rw [IntV.toInt_mul hSG hHv (by rw [IntV.I32.sfits_iff]; constructor <;> omega)]
          rw [tokenGrid_eq' hd, ite_eq_left h1]
        · have hc : g.item.eq (IntV.ofInt 1) = false := by
            rw [IntV.eq_eq, hgv, IntV.I32.toInt_ofInt (by norm_num)]; simp [h1]
          rw [ite_eq_right (by rw [hc]; simp), bind_assoc]
          have hg1 : (1 : ℤ) ≤ (d.H : ℤ) / d.Hkv := by
            rw [Int.le_ediv_iff_mul_le (by exact_mod_cast hd.hkv_pos)]
            have := hd.hkv_le; omega
          have hbh : (tl.iminimum (Tensor.scalar (IntV.ofInt 16 : I32)) (Tensor.scalar g.item)).item.toInt = min 16 ((d.H : ℤ) / d.Hkv) := by
            show ((IntV.ofInt 16 : I32).min g.item).toInt = _
            rw [IntV.toInt_min, hgv, IntV.I32.toInt_ofInt (by norm_num)]
          have hb1 : (1 : ℤ) ≤ min 16 ((d.H : ℤ) / d.Hkv) := le_min (by norm_num) hg1
          refine safe_cdiv_s (by norm_num) ?_ fun c hc' => ?_
          · rw [hHv, hbh]
            have h16 := min_le_left 16 ((d.H : ℤ) / d.Hkv)
            have hH30 : (d.H : ℤ) ≤ 2 ^ 30 := by
              have h1 : (1 : ℤ) ≤ (d.S : ℤ) * d.G := by
                have : 1 ≤ d.S * d.G := Nat.one_le_iff_ne_zero.mpr
                  (by have := hd.s_pos; have := hd.g_pos; positivity)
                exact_mod_cast this
              nlinarith
            refine ⟨by omega, lt_of_lt_of_le one_pos hb1, ?_⟩
            norm_num; omega
          rw [pure_bind]
          refine hk' _ ?_
          dsimp only
          have hcv : c.item.toInt = cdivZ d.H (min 16 ((d.H : ℤ) / d.Hkv)) := by
            rw [hc', hHv, hbh]
          have hc1 := cdivZ_le (a := (d.H : ℤ)) hH0 hb1
          have hc0 := cdivZ_pos (a := (d.H : ℤ)) hH0 hb1
          rw [IntV.toInt_mul hSG hcv (by
            rw [IntV.I32.sfits_iff]; constructor
            · have : (0 : ℤ) ≤ (d.S : ℤ) * d.G := by positivity
              nlinarith
            · have : (d.S : ℤ) * d.G * cdivZ d.H (min 16 ((d.H : ℤ) / d.Hkv)) ≤ d.S * d.G * d.H :=
                mul_le_mul_of_nonneg_left hc1 (by positivity)
              omega)]
          rw [tokenGrid_eq' hd, ite_eq_right h1]
      refine safe_cdiv_s (by norm_num) ?_ fun q2 hq2 => ?_
      · rw [htg]; norm_num; omega
      have hq : q2.item.toInt = cdivZ ee.toInt (tokenGrid d) := by rw [hq2, htg]
      generalize hmk2 : (tl.iminimum q2 (Tensor.scalar (IntV.ofNat d.K : I32))).item = mk2
      have hmin2 : mk2.toInt = min (cdivZ ee.toInt (tokenGrid d)) d.K := by
        rw [← hmk2]
        change (q2.item.min (IntV.ofNat d.K : I32)).toInt = _
        rw [IntV.toInt_min, hq, hKv]
      have hq0 := cdivZ_pos he1 hT1
      have hcast : (IntV.cast mk2 : IntV true (wOf d.dL)).toInt =
          min (cdivZ ee.toInt (tokenGrid d)) d.K := by
        rw [IntV.toInt_cast _ (w_ge hd.dL_dtype), hmin2]
      -- `cast (m - 1) = cast m - 1` for the promoted `max_kv_splits_2 ≥ 1`
      have hcm1 : (IntV.cast (mk2 -
          IntV.ofInt 1) : IntV true (wOf d.dL)) =
          IntV.cast mk2 - IntV.ofInt 1 := by
        have hm : mk2.toInt =
            min (cdivZ ee.toInt (tokenGrid d)) d.K := hmin2
        have hlt : min (cdivZ ee.toInt (tokenGrid d)) (d.K : ℤ) ≤ 2 ^ 22 :=
          le_trans (min_le_right _ _) hK2
        have hge : 1 ≤ min (cdivZ ee.toInt (tokenGrid d)) (d.K : ℤ) := le_min hq0 hK1
        refine IntV.ext_toInt ?_
        have hsub : (mk2 -
            IntV.ofInt 1 : I32).toInt = min (cdivZ ee.toInt (tokenGrid d)) d.K - 1 :=
          IntV.toInt_sub hm (IntV.I32.toInt_ofInt (by norm_num))
            (by rw [IntV.I32.sfits_iff]; constructor <;> omega)
        have hcast' : (IntV.cast mk2 :
            IntV true (wOf d.dL)).toInt = min (cdivZ ee.toInt (tokenGrid d)) d.K := hcast
        rw [IntV.toInt_cast _ (w_ge hd.dL_dtype), hsub,
          IntV.toInt_sub hcast' (IntV.toInt_ofInt (by omega) (by rw [IntV.sfits_iff]; constructor <;> omega))
            (by rw [IntV.sfits_iff]; have := pow_wZ hd.dL_dtype; constructor <;> omega)]
      try erw [hcm1]
      refine safe_cdiv_s (by norm_num) ?_ fun c2t hc2' => ?_
      · first | erw [hmx, hcast] | erw [hmx, hmin2]
        refine ⟨by ob, lt_of_lt_of_le (by norm_num) (le_min hq0 hK1), ?_⟩
        have := min_le_right (cdivZ ee.toInt (tokenGrid d)) (d.K : ℤ)
        ob
      have hc2 : c2t.item.toInt = chunk2 d sq ee.toInt := by
        erw [hc2', hmx]
        first | erw [hcast] | erw [hmin2]
        try rfl
      -- lines 101-108
      obtain ⟨h11, h12⟩ := chunk1_bounds hd hass
      obtain ⟨h21, h22⟩ := chunk2_bounds hd hass he1
      have hlane : ∀ i : Idx [d.MAX - 0], 0 ≤ IntV.toInt (v1.get i) ∧ IntV.toInt (v1.get i) ≤ 2 ^ 22 := by
        intro i
        rw [hsl i]
        split_ifs with hi
        · obtain ⟨a, b⟩ := hass.lens i.1.val hi; have b : dLInt (sq i.1.val) ≤ 2 ^ 22 := by exact_mod_cast b
          omega
        · omega
      refine safe_cdiv (x := v1) (y := Tensor.full c1t.item) hw (fun i => ?_) fun n1 hn1 => ?_
      · obtain ⟨a, b⟩ := hlane i
        show 0 ≤ IntV.toInt (v1.get i) ∧ 0 < c1t.item.toInt ∧ IntV.toInt (v1.get i) + c1t.item.toInt - 1 < 2 ^ (wOf d.dL - 1)
        rw [hc1]; omega
      refine safe_cdiv (x := v1) (y := Tensor.full c2t.item) hw (fun i => ?_) fun n2 hn2 => ?_
      · obtain ⟨a, b⟩ := hlane i
        show 0 ≤ IntV.toInt (v1.get i) ∧ 0 < c2t.item.toInt ∧ IntV.toInt (v1.get i) + c2t.item.toInt - 1 < 2 ^ (wOf d.dL - 1)
        rw [hc2]; omega
      have hn : ∀ i : Idx [d.MAX - 0], i.1.val < d.S →
          ((tl.imaximum n1 n2).get i).toInt = numSplits d sq ee.toInt i.1.val := by
        intro i hi
        show (IntV.max (n1.get i) (n2.get i)).toInt = _
        rw [IntV.toInt_max, hn1 i, hn2 i]
        show max (cdivZ (IntV.toInt (v1.get i)) c1t.item.toInt) (cdivZ (IntV.toInt (v1.get i)) c2t.item.toInt) = _
        rw [hsl i, ite_eq_left hi, hc1, hc2]
        rfl
      first
      | exact (safe_loop32 hd hass hv1 he1 hn rfl rfl).mono (fun _ m h => ⟨⟨_, hcoreok, h.1⟩, h.2⟩) subset_rfl
      | exact (safe_loop64 hd hass hv1 he1 hn rfl rfl).mono (fun _ m h => ⟨⟨_, hcoreok, h.1⟩, h.2⟩) subset_rfl

    · rintro _ m ⟨hQ, hfr'⟩
      refine ⟨hQ, fun hU => ?_⟩
      obtain ⟨u, hr, hv'⟩ := hu hU
      refine ⟨u, ?_, hv'⟩
      rw [Mem.read_congr (m₂ := m1) (fun x hx => hfr' x ?_)]
      · exact hr
      · intro hxo
        have hxu : x ∈ Wu d := by
          simp only [Wu, hU, ite_true]
          exact Buf.span_sub_elems d.uneven (S := unevenElems d) (j := 0) mem_unevenElems hx
        exact Set.disjoint_left.mp (Wu_Wout hd) hxu hxo


end Claims.NumKvSplits
