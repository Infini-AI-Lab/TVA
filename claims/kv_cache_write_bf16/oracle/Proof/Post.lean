import Proof.Disj

/-!
# `kv_cache_write_bf16`: the postcondition from the programs' results
-/

namespace Claims.KvCacheWrite

open TVA

/-- `num_heads * head_size` fits in the tiles the grid launches. -/
theorem numVals_le_tiles (d : Inst) (hd : d.ok) : numVals d ≤ numTiles d * d.TILE_SIZE := by
  have hT := tile_pos' hd
  have hmod : d.TILE_SIZE * numTiles d + (numVals d + d.TILE_SIZE - 1) % d.TILE_SIZE =
      numVals d + d.TILE_SIZE - 1 := by
    have := Nat.div_add_mod (numVals d + d.TILE_SIZE - 1) d.TILE_SIZE
    simpa only [numTiles] using this
  have hr := Nat.mod_lt (numVals d + d.TILE_SIZE - 1) hT
  rw [Nat.mul_comm (numTiles d) d.TILE_SIZE]
  omega

/-- The destination element of an enabled lane is one the launch writes. -/
theorem img_subset_dstSet' {d : Inst} (hd : d.ok) {init : Mem} {p : Nat}
    (hp : p < d.num_tokens * numTiles d) :
    Buf.img (gi d init p) (en d init p) ⊆ dstSet d init := by
  intro k hk
  obtain ⟨l, hen, rfl⟩ := hk
  refine ⟨tk d p, pos d p l / d.head_size, pos d p l % d.head_size, tk_lt hp, en_slot hen, ?_, ?_, rfl⟩
  · have hhs : 0 < d.head_size := head_pos hd hp
    have h := pos_lt_vals hen
    simp only [numVals] at h
    rwa [Nat.div_lt_iff_lt_mul hhs]
  · exact Nat.mod_lt _ (head_pos hd hp)

/-- A component `(h, e)` of a token names a lane of the grid. -/
theorem lane_exists {d : Inst} (hd : d.ok) {init : Mem} {t h e : Nat}
    (ht : t < d.num_tokens) (h0 : 0 ≤ slotAt d init t)
    (hh : h < d.num_heads) (he : e < d.head_size) :
    ∃ (p : Nat) (l : Idx [d.TILE_SIZE]), p < d.num_tokens * numTiles d ∧ tk d p = t ∧
      pos d p l = h * d.head_size + e ∧ en d init p l = true ∧
      gi d init p l = dstIdx d init t h e := by
  have hT : 0 < d.TILE_SIZE := tile_pos' hd
  have hhs : 0 < d.head_size := Nat.lt_of_le_of_lt (Nat.zero_le e) he
  have hnt : 0 < d.num_tokens := Nat.lt_of_le_of_lt (Nat.zero_le t) ht
  set ppos := h * d.head_size + e with hpposdef
  set tit := ppos / d.TILE_SIZE with htitdef
  set p := tit * d.num_tokens + t with hpdef
  have hppos : ppos < numVals d := by
    have hsen : h + 1 ≤ d.num_heads := Nat.succ_le_of_lt hh
    have hm := Nat.mul_le_mul_right d.head_size hsen
    rw [Nat.succ_mul] at hm
    simp only [numVals]
    omega
  have hnvle : numVals d ≤ numTiles d * d.TILE_SIZE := numVals_le_tiles d hd
  have htit : tit < numTiles d :=
    (Nat.div_lt_iff_lt_mul hT).mpr (lt_of_lt_of_le hppos hnvle)
  have hp : p < d.num_tokens * numTiles d := by
    have h1 : tit + 1 ≤ numTiles d := Nat.succ_le_of_lt htit
    have h2 := Nat.mul_le_mul_right d.num_tokens h1
    rw [Nat.succ_mul] at h2
    rw [Nat.mul_comm (numTiles d) d.num_tokens] at h2
    omega
  have htk : tk d p = t := by
    simp only [tk]
    rw [hpdef, show tit * d.num_tokens + t = d.num_tokens * tit + t by rw [Nat.mul_comm]]
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt ht]
  have hti : ti d p = tit := by
    have hpdiv : p / d.num_tokens = tit := by
      rw [hpdef, show tit * d.num_tokens + t = d.num_tokens * tit + t by rw [Nat.mul_comm]]
      rw [Nat.mul_add_div hnt, Nat.div_eq_of_lt ht, Nat.add_zero]
    simp only [ti]
    rw [hpdiv, Nat.mod_eq_of_lt htit]
  have hpos : pos d p ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]) = ppos := by
    show ti d p * d.TILE_SIZE + (ppos % d.TILE_SIZE) = ppos
    rw [hti, show tit * d.TILE_SIZE = d.TILE_SIZE * tit by rw [Nat.mul_comm]]
    exact Nat.div_add_mod ppos d.TILE_SIZE
  have hen : en d init p ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]) = true := by
    simp only [en, hpos, htk, Bool.and_eq_true, decide_eq_true_eq]
    exact ⟨hppos, h0⟩
  have hdiv : pos d p ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]) /
      d.head_size = h := by
    rw [hpos, hpposdef, show h * d.head_size + e = d.head_size * h + e by rw [Nat.mul_comm]]
    rw [Nat.mul_add_div hhs, Nat.div_eq_of_lt he, Nat.add_zero]
  have hmod : pos d p ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]) %
      d.head_size = e := by
    rw [hpos, hpposdef, show h * d.head_size + e = d.head_size * h + e by rw [Nat.mul_comm],
      Nat.mul_add_mod, Nat.mod_eq_of_lt he]
  have hgi : gi d init p ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]) =
      dstIdx d init t h e := by
    simp only [gi, hdiv, hmod, htk]
  exact ⟨p, ((⟨ppos % d.TILE_SIZE, Nat.mod_lt _ hT⟩, ()) : Idx [d.TILE_SIZE]), hp, htk, hpos,
    hen, hgi⟩

/-- Agreement on a program's write footprint turns a read of `m` into a read of `fin`. -/
theorem fin_read_eq {d : Inst} {init fin m : Mem} {p : Nat}
    (hagree : ∀ x ∈ R d ∪ W d init p, fin x = m x)
    (b : Buf d.cd) {j : Nat}
    (hj : j ∈ Buf.img (gi d init p) (en d init p))
    (hsub : b.elems (Buf.img (gi d init p) (en d init p)) ⊆ W d init p) :
    fin.read d.cd (b.ptr (j : Int)).addr = m.read d.cd (b.ptr (j : Int)).addr := by
  apply Mem.read_congr
  intro x hx
  exact hagree x (Or.inr (hsub (b.span_sub_elems hj hx)))

/-- Every element of the key cache's view has a byte-readable value in the final memory. -/
theorem key_cache_read_some {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hQ : ∀ i : Fin (launch d).size, ∃ m : Mem, Q d init (i : Nat) m ∧
      ∀ x ∈ R d ∪ W d init (i : Nat), fin x = m x)
    (hframe : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x)
    {b r h e : Nat} (hb : b < d.num_blocks) (hr : r < d.block_size) (hh : h < d.num_heads) (he : e < d.head_size) :
    ∃ v, fin.read d.cd (d.key_cache.ptr (key_cacheIdx d b r h e)).addr = some v := by
  have hsl := pre_slots hpre
  have hj : key_cacheIdx d b r h e ∈ key_cacheElems d := ⟨b, r, h, e, hb, hr, hh, he, rfl⟩
  by_cases hw : ∃ i : Fin (launch d).size,
      key_cacheIdx d b r h e ∈ Buf.img (gi d init (i : Nat)) (en d init (i : Nat))
  · obtain ⟨i, l, hen, hgl⟩ := hw
    obtain ⟨m, hQm, hagree⟩ := hQ i
    obtain ⟨⟨x, v, -, hv, -⟩, -⟩ := hQm l hen
    refine ⟨v, ?_⟩
    have hj' : gi d init (i : Nat) l ∈ Buf.img (gi d init (i : Nat)) (en d init (i : Nat)) :=
      ⟨l, hen, rfl⟩
    have hr' := fin_read_eq (init := init) (fin := fin) (m := m) (p := (i : Nat)) hagree
      d.key_cache hj' (fun x hx => Or.inl hx)
    rw [hgl] at hr' hv
    rw [hr']
    exact hv
  · simp only [not_exists] at hw
    obtain ⟨v, hv⟩ := d.key_cache.read_some hpre.2.2.1 (hd.key_cache_fits b r h e hb hr hh he)
    refine ⟨v, ?_⟩
    have hfr : ∀ x ∈ Mem.span d.cd (d.key_cache.ptr (key_cacheIdx d b r h e : Int)).addr,
        fin x = init x := by
      intro x hx
      refine hframe x (fun i hxW => ?_)
      have hp : (i : Nat) < d.num_tokens * numTiles d := by simpa [launch_size] using i.isLt
      have hxs : x ∈ d.key_cache.elems {key_cacheIdx d b r h e} :=
        d.key_cache.span_sub_elems (Set.mem_singleton _) hx
      simp only [W, Set.mem_union] at hxW
      rcases hxW with hxW | hxW
      · exact Set.disjoint_left.mp (d.key_cache.elems_disjoint
          (Set.disjoint_singleton_left.mpr (hw i))) hxs hxW
      · have himg := img_subset_dstSet hd (init := init) hp
        exact Set.disjoint_left.mp (hd.key_cache_value_cache_disj.mono
          (d.key_cache.elems_mono (Set.singleton_subset_iff.mpr hj))
          (d.value_cache.elems_mono (himg.trans (dstSet_sub_elems hsl).2))) hxs hxW
    rw [Mem.read_congr hfr]
    exact hv

theorem value_cache_read_some {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hQ : ∀ i : Fin (launch d).size, ∃ m : Mem, Q d init (i : Nat) m ∧
      ∀ x ∈ R d ∪ W d init (i : Nat), fin x = m x)
    (hframe : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x)
    {b r h e : Nat} (hb : b < d.num_blocks) (hr : r < d.block_size) (hh : h < d.num_heads) (he : e < d.head_size) :
    ∃ v, fin.read d.cd (d.value_cache.ptr (value_cacheIdx d b r h e)).addr = some v := by
  have hsl := pre_slots hpre
  have hj : value_cacheIdx d b r h e ∈ value_cacheElems d := ⟨b, r, h, e, hb, hr, hh, he, rfl⟩
  by_cases hw : ∃ i : Fin (launch d).size,
      value_cacheIdx d b r h e ∈ Buf.img (gi d init (i : Nat)) (en d init (i : Nat))
  · obtain ⟨i, l, hen, hgl⟩ := hw
    obtain ⟨m, hQm, hagree⟩ := hQ i
    obtain ⟨-, ⟨x, v, -, hv, -⟩⟩ := hQm l hen
    refine ⟨v, ?_⟩
    have hj' : gi d init (i : Nat) l ∈ Buf.img (gi d init (i : Nat)) (en d init (i : Nat)) :=
      ⟨l, hen, rfl⟩
    have hr' := fin_read_eq (init := init) (fin := fin) (m := m) (p := (i : Nat)) hagree
      d.value_cache hj' (fun x hx => Or.inr hx)
    have hgl' : gi d init (i : Nat) l = value_cacheIdx d b r h e := hgl
    rw [hgl'] at hr' hv
    rw [hr']
    exact hv
  · simp only [not_exists] at hw
    obtain ⟨v, hv⟩ := d.value_cache.read_some hpre.2.2.2.1
      (hd.value_cache_fits b r h e hb hr hh he)
    refine ⟨v, ?_⟩
    have hfr : ∀ x ∈ Mem.span d.cd (d.value_cache.ptr (value_cacheIdx d b r h e : Int)).addr,
        fin x = init x := by
      intro x hx
      refine hframe x (fun i hxW => ?_)
      have hp : (i : Nat) < d.num_tokens * numTiles d := by simpa [launch_size] using i.isLt
      have hxs : x ∈ d.value_cache.elems {value_cacheIdx d b r h e} :=
        d.value_cache.span_sub_elems (Set.mem_singleton _) hx
      simp only [W, Set.mem_union] at hxW
      rcases hxW with hxW | hxW
      · have himg := img_subset_dstSet hd (init := init) hp
        exact Set.disjoint_left.mp (hd.key_cache_value_cache_disj.mono
          (d.key_cache.elems_mono (himg.trans (dstSet_sub_elems hsl).1))
          (d.value_cache.elems_mono (Set.singleton_subset_iff.mpr hj))) hxW hxs
      · exact Set.disjoint_left.mp (d.value_cache.elems_disjoint
          (Set.disjoint_singleton_left.mpr (hw i))) hxs hxW
    rw [Mem.read_congr hfr]
    exact hv

/-- The programs' results give `Post`: each cache element is read back from the program that wrote
it, every other byte is unchanged. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} {fin : Mem} (hpre : Pre d init)
    (hQ : ∀ i : Fin (launch d).size, ∃ m : Mem, Q d init (i : Nat) m ∧
      ∀ x ∈ R d ∪ W d init (i : Nat), fin x = m x)
    (hframe : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  obtain ⟨slotf, hslotAt, hslotRead, hass⟩ := pre_slotAt hpre
  have hpre0 := hpre
  obtain ⟨hvk, hvv, hvkc, hvvc, hvs, hvks, hvvs, -⟩ := hpre
  -- one lane's facts, through the program that handles it
  have lane : ∀ t h e, t < d.num_tokens → h < d.num_heads → e < d.head_size → 0 ≤ (slotf t).toInt →
      (∃ x v, init.read d.kd (d.key.ptr (keyIdx d t h e)).addr = some x ∧
        fin.read d.cd (d.key_cache.ptr (key_cacheIdx d ((slotf t).toInt.toNat / d.block_size)
          ((slotf t).toInt.toNat % d.block_size) h e)).addr = some v ∧
        LaneRel d (scaleAt init d.k_scale) x v) ∧
      (∃ x v, init.read d.kd (d.value.ptr (valueIdx d t h e)).addr = some x ∧
        fin.read d.cd (d.value_cache.ptr (value_cacheIdx d ((slotf t).toInt.toNat / d.block_size)
          ((slotf t).toInt.toNat % d.block_size) h e)).addr = some v ∧
        LaneRel d (scaleAt init d.v_scale) x v) := by
    intro t h e ht hh he h0
    have h0' : 0 ≤ slotAt d init t := by rw [hslotAt t ht]; exact h0
    obtain ⟨p, l, hp, htk, hpos, hen, hgi⟩ := lane_exists hd (init := init) ht h0' hh he
    obtain ⟨m, hQm, hagree⟩ := hQ ⟨p, by rw [launch_size]; exact hp⟩
    obtain ⟨⟨xk, vk, hkr, hkc, hkR⟩, ⟨xv, vv, hvr, hvc, hvR⟩⟩ := hQm l hen
    have hj : gi d init p l ∈ Buf.img (gi d init p) (en d init p) := ⟨l, hen, rfl⟩
    have hdst : gi d init p l = kvIdx d ((slotf t).toInt.toNat / d.block_size)
        ((slotf t).toInt.toNat % d.block_size) h e := by
      rw [hgi]
      simp only [dstIdx, hslotAt t ht]
    have hkidx : kIdx d (tk d p) (pos d p l) = keyIdx d t h e := by
      rw [htk, hpos]; simp only [kIdx, keyIdx]; ring
    have hvidx : vIdx d (tk d p) (pos d p l) = valueIdx d t h e := by
      rw [htk, hpos]; simp only [vIdx, valueIdx]; ring
    refine ⟨⟨xk, vk, ?_, ?_, hkR⟩, ⟨xv, vv, ?_, ?_, hvR⟩⟩
    · rw [← hkidx]; exact hkr
    · have hr' := fin_read_eq (init := init) (fin := fin) (m := m) (p := p) hagree
        d.key_cache hj (fun x hx => Or.inl hx)
      rw [hdst] at hr' hkc
      rw [show key_cacheIdx d ((slotf t).toInt.toNat / d.block_size) ((slotf t).toInt.toNat % d.block_size) h e =
        kvIdx d ((slotf t).toInt.toNat / d.block_size) ((slotf t).toInt.toNat % d.block_size) h e from rfl, hr']
      exact hkc
    · rw [← hvidx]; exact hvr
    · have hr' := fin_read_eq (init := init) (fin := fin) (m := m) (p := p) hagree
        d.value_cache hj (fun x hx => Or.inr hx)
      rw [hdst] at hr' hvc
      rw [show value_cacheIdx d ((slotf t).toInt.toNat / d.block_size) ((slotf t).toInt.toNat % d.block_size) h e =
        kvIdx d ((slotf t).toInt.toNat / d.block_size) ((slotf t).toInt.toNat % d.block_size) h e from rfl, hr']
      exact hvc
  have hsread : d.kd ≠ d.cd → ∀ b : Buf .f32, b.Valid init → 0 < b.len →
      init.read .f32 (b.ptr 0).addr = some (scaleAt init b) := by
    intro _ b hb hl
    obtain ⟨v, hv⟩ := b.read_some hb hl
    rw [scaleAt_read hv]
    exact hv
  refine ⟨fun t h e => (init.read d.kd (d.key.ptr (keyIdx d t h e)).addr).getD (DType.ofBits d.kd 0),
    fun t h e => (init.read d.kd (d.value.ptr (valueIdx d t h e)).addr).getD (DType.ofBits d.kd 0),
    fun b r h e => (fin.read d.cd (d.key_cache.ptr (key_cacheIdx d b r h e)).addr).getD
      (DType.ofBits d.cd 0),
    fun b r h e => (fin.read d.cd (d.value_cache.ptr (value_cacheIdx d b r h e)).addr).getD
      (DType.ofBits d.cd 0),
    slotf, fun _ => scaleAt init d.k_scale, fun _ => scaleAt init d.v_scale,
    ?_, ?_, ?_, ?_, hslotRead, ?_, ?_, ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := d.key.read_some hvk (hd.key_fits i0 i1 i2 h0 h1 h2)
    simp only [hv, Option.getD_some]
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := d.value.read_some hvv (hd.value_fits i0 i1 i2 h0 h1 h2)
    simp only [hv, Option.getD_some]
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨v, hv⟩ := key_cache_read_some hd hpre0 hQ hframe h0 h1 h2 h3
    simp only [hv, Option.getD_some]
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨v, hv⟩ := value_cache_read_some hd hpre0 hQ hframe h0 h1 h2 h3
    simp only [hv, Option.getD_some]
  · intro hne i0 hi0
    have hi : i0 = 0 := by omega
    subst hi
    exact hsread hne _ (hvks hne) (by simpa [k_scaleIdx] using hd.k_scale_fits hne 0 (by norm_num))
  · intro hne i0 hi0
    have hi : i0 = 0 := by omega
    subst hi
    exact hsread hne _ (hvvs hne) (by simpa [v_scaleIdx] using hd.v_scale_fits hne 0 (by norm_num))
  · rintro t ht h hh e he ⟨h0, hkc⟩
    obtain ⟨⟨x, v, hx, hv, hR⟩, -⟩ := lane t h e ht hh he h0
    simp only [hx, hv, Option.getD_some]
    exact hR.1 hkc
  · rintro t ht h hh e he ⟨h0, hkc⟩
    obtain ⟨-, ⟨x, v, hx, hv, hR⟩⟩ := lane t h e ht hh he h0
    simp only [hx, hv, Option.getD_some]
    exact hR.1 hkc
  · rintro t ht h hh e he ⟨⟨⟨h0, hne⟩, ⟨hsf, hs0⟩⟩, ⟨hfin, -, hbd⟩⟩
    obtain ⟨⟨x, v, hx, hv, hR⟩, -⟩ := lane t h e ht hh he h0
    simp only [hx, hv, Option.getD_some] at hfin hbd ⊢
    obtain ⟨r, hrf, hrb, hre⟩ := hR.2 hne hfin hsf hs0 hbd
    exact ⟨r, ⟨hrf, hrf, hfin, hsf, hrb⟩, hre⟩
  · rintro t ht h hh e he ⟨⟨⟨h0, hne⟩, ⟨hsf, hs0⟩⟩, ⟨hfin, -, hbd⟩⟩
    obtain ⟨-, ⟨x, v, hx, hv, hR⟩⟩ := lane t h e ht hh he h0
    simp only [hx, hv, Option.getD_some] at hfin hbd ⊢
    obtain ⟨r, hrf, hrb, hre⟩ := hR.2 hne hfin hsf hs0 hbd
    exact ⟨r, ⟨hrf, hrf, hfin, hsf, hrb⟩, hre⟩
  · intro z hz
    refine hframe z (fun i hmem => hz ?_)
    have hp : (i : Nat) < d.num_tokens * numTiles d := by simpa [launch_size] using i.isLt
    have hw : ∀ (l : Idx [d.TILE_SIZE]), en d init (i : Nat) l = true →
        gi d init (i : Nat) l ∈ key_cacheWrites d slotf ∧
        gi d init (i : Nat) l ∈ value_cacheWrites d slotf := by
      intro l hen
      have h0 := en_slot hen
      have ht := tk_lt hp (p := (i : Nat))
      rw [hslotAt _ ht] at h0
      have hg : gi d init (i : Nat) l = kvIdx d ((slotf (tk d (i : Nat))).toInt.toNat / d.block_size)
          ((slotf (tk d (i : Nat))).toInt.toNat % d.block_size) (pos d (i : Nat) l / d.head_size)
          (pos d (i : Nat) l % d.head_size) := by
        simp only [gi, dstIdx, hslotAt _ ht]
      exact ⟨⟨tk d (i : Nat), pos d (i : Nat) l / d.head_size, pos d (i : Nat) l % d.head_size, ht,
          pos_div_lt hd hp hen, pos_mod_lt' hd hp l, h0, hg⟩,
        ⟨tk d (i : Nat), pos d (i : Nat) l / d.head_size, pos d (i : Nat) l % d.head_size, ht,
          pos_div_lt hd hp hen, pos_mod_lt' hd hp l, h0, hg⟩⟩
    simp only [W, Set.mem_union] at hmem
    rcases hmem with hmem | hmem
    · refine Or.inl (Buf.elems_mono d.key_cache (fun j hj => ?_) hmem)
      obtain ⟨l, hen, rfl⟩ := hj
      exact (hw l hen).1
    · refine Or.inr (Buf.elems_mono d.value_cache (fun j hj => ?_) hmem)
      obtain ⟨l, hen, rfl⟩ := hj
      exact (hw l hen).2

end Claims.KvCacheWrite
