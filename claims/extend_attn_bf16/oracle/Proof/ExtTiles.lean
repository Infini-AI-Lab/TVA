import Proof.ExtMask
import Proof.ExtGlue
import Proof.RowFacts
import Proof.TileQ

/-!
# One new-token trip: the tile skip, the loads and the update

`ext_rest_safe` walks `extRest`: the tile skip (`SKIP_TILE`), the loads of `k` and `v`, the score
`tl.dot`, the online-softmax update and `tl.dot_add`, given the lanes of the `final_mask`.
-/
namespace Claims.ExtendAttn
open TVA

/-- The integer value of the 32-bit max is the max of the integer values. -/
theorem imax_toInt (a b : I32) : (IntV.max a b).toInt = max a.toInt b.toInt := by
  unfold IntV.max
  rw [apply_ite IntV.toInt, IntV.lt_eq]
  by_cases h : a.toInt < b.toInt
  · simp [h, max_eq_right h.le]
  · simp [h, max_eq_left (not_lt.mp h)]

/-- A left fold of 32-bit max is at least its start and each term, and equals the start or one of the terms. -/
theorem fold_imax {α : Type} (f : α → I32) : ∀ (L : List α) (a : I32),
    a.toInt ≤ (L.foldl (fun x j => IntV.max x (f j)) a).toInt ∧
    (∀ j ∈ L, (f j).toInt ≤ (L.foldl (fun x j => IntV.max x (f j)) a).toInt) ∧
    (L.foldl (fun x j => IntV.max x (f j)) a = a ∨
      ∃ j ∈ L, L.foldl (fun x j => IntV.max x (f j)) a = f j)
  | [], a => by simp
  | j :: L, a => by
    obtain ⟨h1, h2, h3⟩ := fold_imax f L (IntV.max a (f j))
    have hm := imax_toInt a (f j)
    have hc : IntV.max a (f j) = a ∨ IntV.max a (f j) = f j := by
      unfold IntV.max; split_ifs <;> simp
    simp only [List.foldl_cons]
    refine ⟨le_trans (by rw [hm]; exact le_max_left _ _) h1, ?_, ?_⟩
    · intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact le_trans (by rw [hm]; exact le_max_right _ _) h1
      · exact h2 x hx
    · rcases h3 with h | ⟨x, hx, h⟩
      · rcases hc with hc | hc
        · exact Or.inl (h.trans hc)
        · exact Or.inr ⟨j, List.mem_cons_self, h.trans hc⟩
      · exact Or.inr ⟨x, List.mem_cons_of_mem _ hx, h⟩


/-- `b2i b` has integer value 1 if `b` holds and 0 otherwise. -/
theorem b2i_toInt (b : Bool) : (b2i b).toInt = if b then 1 else 0 := by
  cases b <;> simp [b2i, IntV.I32.toInt_ofInt]

/-- `imin32` has integer value -2^31. -/
theorem imin32_toInt : imin32.toInt = -(2 ^ 31) := by
  unfold imin32; rw [IntV.I32.toInt_ofInt (by norm_num)]

/-- A max-fold over a nonempty list of 0/1 values, started from `imin32`, is 1 iff some term is 1, else 0. -/
theorem fold_01 {α : Type} (f : α → I32) (hf : ∀ j, (f j).toInt = 0 ∨ (f j).toInt = 1)
    (L : List α) (hL : L ≠ []) :
    (L.foldl (fun x j => IntV.max x (f j)) imin32).toInt = if ∃ j ∈ L, (f j).toInt = 1 then 1 else 0 := by
  obtain ⟨h1, h2, h3⟩ := fold_imax f L imin32
  have hmin := imin32_toInt
  split_ifs with hex
  · obtain ⟨j, hj, hj1⟩ := hex
    have := h2 j hj
    rw [hj1] at this
    rcases h3 with h | ⟨j', -, h⟩
    · rw [h, hmin] at this; norm_num at this
    · rw [h] at this ⊢
      rcases hf j' with h' | h' <;> omega
  · obtain ⟨j0, hj0⟩ := List.exists_mem_of_ne_nil L hL
    have := h2 j0 hj0
    rcases h3 with h | ⟨j', hj', h⟩
    · rw [h, hmin] at this
      rcases hf j0 with h' | h' <;> omega
    · rw [h]
      rcases hf j' with h' | h'
      · exact h'
      · exact absurd ⟨j', hj', h'⟩ hex

/-- The tile skip's value: `max` of the mask is `0` exactly when no lane is on. -/
theorem skip_iff {M : Nat} (hM : 0 < M) (FM : Tensor [M, BN] Bool) :
    IntV.eq (Tensor.foldAll IntV.max imin32 (Tensor.foldRows IntV.max imin32 (FM.map b2i)))
      (IntV.ofInt 0) = true ↔ ∀ r c, FM.get2 r c = false := by
  have hb : ∀ b : Bool, (b2i b).toInt = 0 ∨ (b2i b).toInt = 1 := by
    intro b; rw [b2i_toInt]; split_ifs <;> simp
  have hrow : ∀ r : Fin M, ((Tensor.foldRows IntV.max imin32 (FM.map b2i)).get1 r).toInt =
      if ∃ c, FM.get2 r c = true then 1 else 0 := by
    intro r
    have hg : (Tensor.foldRows IntV.max imin32 (FM.map b2i)).get1 r =
        (List.finRange BN).foldl (fun x j => IntV.max x (b2i (FM.get2 r j))) imin32 := rfl
    rw [hg, fold_01 (fun j : Fin BN => b2i (FM.get2 r j)) (fun j => hb _) _
      (List.ne_nil_of_mem (List.mem_finRange ⟨0, by norm_num [BN]⟩))]
    simp only [b2i_toInt, List.mem_finRange, true_and]
    congr 1
    simp
  set rows := Tensor.foldRows IntV.max imin32 (FM.map b2i) with hrows
  have hg : Tensor.foldAll IntV.max imin32 rows =
      (Idx.all [M]).foldl (fun x j => IntV.max x (rows.get j)) imin32 := by
    simp [Tensor.foldAll, Tensor.toList, List.foldl_map]
  have hrb : ∀ j : Idx [M], (rows.get j).toInt = 0 ∨ (rows.get j).toInt = 1 := by
    rintro ⟨r, ⟨⟩⟩
    have := hrow r
    simp only [Tensor.get1] at this
    rw [this]; split_ifs <;> simp
  have hA := fold_01 (fun j : Idx [M] => rows.get j) hrb (Idx.all [M])
    (List.ne_nil_of_mem (Idx.mem_all [M] ((⟨0, hM⟩ : Fin M), ())))
  rw [← hg] at hA
  rw [IntV.eq_eq, IntV.toInt_ofInt_zero, hA]
  simp only [decide_eq_true_eq]
  constructor
  · intro h r c
    by_contra hc
    have hc' : FM.get2 r c = true := by simpa using hc
    have : ∃ j ∈ Idx.all [M], (rows.get j).toInt = 1 := by
      refine ⟨(r, ()), Idx.mem_all _ _, ?_⟩
      have := hrow r
      simp only [Tensor.get1] at this
      rw [this]
      simp only [show (∃ c, FM.get2 r c = true) from ⟨c, hc'⟩, ite_true]
    simp only [this, ite_true] at h
    exact absurd h (by norm_num)
  · intro h
    have hn : ¬ (∃ j ∈ Idx.all [M], (rows.get j).toInt = 1) := by
      rintro ⟨⟨r, ⟨⟩⟩, -, hj⟩
      have := hrow r
      simp only [Tensor.get1] at this
      rw [this] at hj
      by_cases hh : ∃ c, FM.get2 r c = true
      · obtain ⟨c, hc⟩ := hh
        rw [h r c] at hc; exact absurd hc (by simp)
      · simp only [hh, ite_false] at hj
        norm_num at hj
    simp only [hn, ite_false]

/-- The key/value head index `kvh d h` is below the number of key/value heads. -/
theorem kvh_lt' {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.H) : kvh d h < d.HKV := by
  have hpos := hd.kv_pos
  have hkv : 0 < d.kv_group_num := by
    rw [hd.kv_group]; exact Nat.div_pos (Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hd.kv_dvd)) hpos
  unfold kvh
  rw [Nat.div_lt_iff_lt_mul hkv]
  have : d.HKV * d.kv_group_num = d.H := by
    rw [hd.kv_group]; exact Nat.mul_div_cancel' (Nat.dvd_of_mod_eq_zero hd.kv_dvd)
  omega

/-- The element `[qs + j, g, e]` of `k_extend` is inside its buffer. -/
theorem k_idx_lt {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {j e : Nat} (hj : j < pu.ext (bOf d i)) (he : e < d.D) :
    kIdx d (pu.qs (bOf d i) + j) (kvh d (hOf d i)) e < d.k.len := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hsz := (req_sizes pu hb).1
  have hT : 0 < d.T := by omega
  have hl := hd.k_len hT
  have hg := kvh_lt' hd hh
  have h1 : (pu.qs (bOf d i) + j) * d.skt ≤ (d.T - 1) * d.skt := Nat.mul_le_mul_right _ (by omega)
  have h2 : kvh d (hOf d i) * d.skh ≤ (d.HKV - 1) * d.skh := Nat.mul_le_mul_right _ (by omega)
  unfold kIdx
  omega

/-- The value-buffer index of any extend position and in-range dimension is within the buffer length. -/
theorem v_idx_lt {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {j e : Nat} (hj : j < pu.ext (bOf d i)) (he : e < d.D) :
    vIdx d (pu.qs (bOf d i) + j) (kvh d (hOf d i)) e < d.v.len := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hsz := (req_sizes pu hb).1
  have hT : 0 < d.T := by omega
  have hl := hd.v_len hT
  have hg := kvh_lt' hd hh
  have h1 : (pu.qs (bOf d i) + j) * d.svt ≤ (d.T - 1) * d.svt := Nat.mul_le_mul_right _ (by omega)
  have h2 : kvh d (hOf d i) * d.svh ≤ (d.HKV - 1) * d.svh := Nat.mul_le_mul_right _ (by omega)
  unfold vIdx
  omega


/-- **The load of the new tokens' keys** gives `KFactsE`. -/
theorem k_load_safe {P : Platform} {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) {S : Nat}
    {Q : LoopSt d → Mem → Prop} (ptrs : Tensor [d.BD, BN] (Ptr .bf16)) (mask : Tensor [d.BD, BN] Bool)
    (hmask : ∀ (e : Fin d.BD) (c : Fin BN), mask.get2 e c =
      (decide (S + c < blockEnd pu i) && decide (e.val < d.D)))
    (hptr : ∀ (e : Fin d.BD) (c : Fin BN), S + c < blockEnd pu i → e.val < d.D →
      ptrs.get2 e c = d.k.ptr (kIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat))
    {K : Tensor [d.BD, BN] BF16 → Prog (LoopSt d)}
    (hK : ∀ k : Tensor [d.BD, BN] BF16, KFactsE pu i S (blockEnd pu i) k →
      Safe ((launch d).env P) (Rf d) ∅ Q init (K k)) :
    Safe ((launch d).env P) (Rf d) ∅ Q init
      (tl.convert .f32 .bf16 (tl.full [d.BD, BN] zf32) >>= fun other =>
        tl.load ptrs (some mask) (some other) >>= K) := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hext := blockEnd_le_ext pu i
  refine convert_zero_safe fun ok hok => ?_
  refine safe_load_en d.k (fun ix : Idx [d.BD, BN] => decide (S + ix.2.1 < blockEnd pu i) &&
      decide (ix.1.val < d.D))
    (fun ix : Idx [d.BD, BN] => kIdx d (pu.qs (bOf d i) + (S + ix.2.1)) (kvh d (hOf d i)) ix.1)
    (V := kElems d) ?_ ?_ ?_ ?_ pu.vk (rf_k d) fun k hk1 hk2 => hK k fun e c => ?_
  · rintro ⟨e, c, ⟨⟩⟩
    exact hmask e c
  · rintro ⟨e, c, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact hptr e c hen.1 hen.2
  · rintro ⟨e, c, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact k_idx_lt hd pu hi (j := S + c) (by omega) hen.2
  · rintro ⟨e, c, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    have hsz := (req_sizes pu hb).1
    exact ⟨pu.qs (bOf d i) + (S + c), kvh d (hOf d i), e, by omega, kvh_lt' hd hh, hen.2, rfl⟩
  · by_cases hen : S + c < blockEnd pu i ∧ e.val < d.D
    · have h := hk1 (e, c, ()) (by simpa using hen)
      have hsz := (req_sizes pu hb).1
      have hfin := (vals_k' pu hb (i := S + c) (by omega) (kvh_lt' hd hh) hen.2).1
      have hkr := pu.rk (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e (by omega) (kvh_lt' hd hh) hen.2
      have h' : init.read .bf16 (d.k.ptr (kIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat)).addr = some (k.get2 e c) := h
      have hxe : k.get2 e c = pu.k (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e :=
        Option.some.inj (h'.symm.trans hkr)
      simp only [hen, and_self, ite_true]
      rw [hxe]
      unfold PreU.keyK
      have hnl : ¬ (pu.pre (bOf d i) + (S + c) < pu.pre (bOf d i)) := by omega
      simp only [hnl, ite_false, Nat.add_sub_cancel_left]
      exact val?_of_finite hfin
    · have hf : (decide (S + c < blockEnd pu i) && decide (e.val < d.D)) = false := by
        simpa using hen
      have := hk2 (e, c, ()) hf ok rfl
      have h0 : k.get2 e c = FloatV.ofPat 0 := this.trans (hok _)
      rw [h0]
      simp only [hen, ite_false]
      simp


/-- **The load of the new tokens' values** gives `VFactsE`. -/
theorem v_load_safe {P : Platform} {d : Inst} (hd : d.ok) {init : Mem}
    (pu : PreU d init) {i : Nat} (hi : i < (launch d).size) {S : Nat}
    {Q : LoopSt d → Mem → Prop} (ptrs : Tensor [BN, d.BD] (Ptr .bf16)) (mask : Tensor [BN, d.BD] Bool)
    (hmask : ∀ (c : Fin BN) (e : Fin d.BD), mask.get2 c e =
      (decide (S + c < blockEnd pu i) && decide (e.val < d.D)))
    (hptr : ∀ (c : Fin BN) (e : Fin d.BD), S + c < blockEnd pu i → e.val < d.D →
      ptrs.get2 c e = d.v.ptr (vIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat))
    {K : Tensor [BN, d.BD] BF16 → Prog (LoopSt d)}
    (hK : ∀ k : Tensor [BN, d.BD] BF16, VFactsE pu i S (blockEnd pu i) k →
      Safe ((launch d).env P) (Rf d) ∅ Q init (K k)) :
    Safe ((launch d).env P) (Rf d) ∅ Q init
      (tl.convert .f32 .bf16 (tl.full [BN, d.BD] zf32) >>= fun other =>
        tl.load ptrs (some mask) (some other) >>= K) := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hext := blockEnd_le_ext pu i
  refine convert_zero_safe fun ok hok => ?_
  refine safe_load_en d.v (fun ix : Idx [BN, d.BD] => decide (S + ix.1 < blockEnd pu i) &&
      decide (ix.2.1.val < d.D))
    (fun ix : Idx [BN, d.BD] => vIdx d (pu.qs (bOf d i) + (S + ix.1)) (kvh d (hOf d i)) ix.2.1)
    (V := vElems d) ?_ ?_ ?_ ?_ pu.vv (rf_v d) fun k hk1 hk2 => hK k fun c e => ?_
  · rintro ⟨c, e, ⟨⟩⟩
    exact hmask c e
  · rintro ⟨c, e, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact hptr c e hen.1 hen.2
  · rintro ⟨c, e, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    exact v_idx_lt hd pu hi (j := S + c) (by omega) hen.2
  · rintro ⟨c, e, ⟨⟩⟩ hen
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hen
    have hsz := (req_sizes pu hb).1
    exact ⟨pu.qs (bOf d i) + (S + c), kvh d (hOf d i), e, by omega, kvh_lt' hd hh, hen.2, rfl⟩
  · by_cases hen : S + c < blockEnd pu i ∧ e.val < d.D
    · have h := hk1 (c, e, ()) (by simpa using hen)
      have hsz := (req_sizes pu hb).1
      have hfin := (vals_k' pu hb (i := S + c) (by omega) (kvh_lt' hd hh) hen.2).2.1
      have hvr := pu.rv (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e (by omega) (kvh_lt' hd hh) hen.2
      have h' : init.read .bf16 (d.v.ptr (vIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat)).addr = some (k.get2 c e) := h
      have hxe : k.get2 c e = pu.v (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e :=
        Option.some.inj (h'.symm.trans hvr)
      simp only [hen, and_self, ite_true]
      rw [hxe]
      unfold PreU.keyV
      have hnl : ¬ (pu.pre (bOf d i) + (S + c) < pu.pre (bOf d i)) := by omega
      simp only [hnl, ite_false, Nat.add_sub_cancel_left]
      exact val?_of_finite hfin
    · have hf : (decide (S + c < blockEnd pu i) && decide (e.val < d.D)) = false := by
        simpa using hen
      have := hk2 (c, e, ()) hf ok rfl
      have h0 : k.get2 c e = FloatV.ofPat 0 := this.trans (hok _)
      rw [h0]
      simp only [hen, ite_false]
      simp



/-- Lane `e` of `arange 0 BD` has integer value `e`. -/
theorem arD_toInt {d : Inst} (hd : d.ok) (e : Fin d.BD) :
    ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e).toInt = e :=
  IntV.I32.toInt_tl_arange (le_trans hd.bd_le (by norm_num)) e

/-- `mask_d`'s lanes. -/
theorem extD_lane {d : Inst} (hd : d.ok) (e : Fin d.BD) :
    ((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).get1 e =
      decide (e.val < d.D) := by
  have hD : d.D < 2 ^ 31 := lt_of_le_of_lt (le_trans hd.D_le hd.bd_le) (by norm_num)
  rw [Tensor.get1_ltS, IntV.lt_eq, arD_toInt hd, IntV.I32.toInt_ofNat hD]
  simp

/-- The mask of the `k` tile: the trip's keys inside the block, the head dimension's lanes. -/
theorem kmask_lane {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {cbe sn : QI d.cm} {S : Nat}
    (hcbe : cbe.toInt = (blockEnd pu i : Int)) (hsn : sn.toInt = (S : Int))
    (hS : S < blockEnd pu i) (e : Fin d.BD) (c : Fin BN) :
    ((((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).row d.BD).and
      (((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).col BN)).get2 e c =
      (decide (S + c < blockEnd pu i) && decide (e.val < d.D)) := by
  show ((((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).get1 c) &&
    ((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).get1 e) = _
  rw [mn_lane hd pu hi hcbe hsn hS c, extD_lane hd e]

/-- The mask of the `v` tile. -/
theorem vmask_lane {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {cbe sn : QI d.cm} {S : Nat}
    (hcbe : cbe.toInt = (blockEnd pu i : Int)) (hsn : sn.toInt = (S : Int))
    (hS : S < blockEnd pu i) (c : Fin BN) (e : Fin d.BD) :
    ((((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).col d.BD).and
      (((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).row BN)).get2 c e =
      (decide (S + c < blockEnd pu i) && decide (e.val < d.D)) := by
  show ((((sn + toQv d.cm (tl.arange 0 BN : Tensor [BN] I32)).ltS cbe).get1 c) &&
    ((tl.arange 0 d.BD : Tensor [d.BD] I32).ltS (IntV.ofNat d.D : I32)).get1 e) = _
  rw [mn_lane hd pu hi hcbe hsn hS c, extD_lane hd e]

/-- The key-pointer offset's value (`koff_lane` for the offset as the translation builds it). -/
theorem koff_val {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk pu i s) {sn : QI d.cm} {S : Nat}
    (hsn : sn.toInt = (S : Int)) (e : Fin d.BD) (c : Fin BN)
    (hSc : S + c < blockEnd pu i) (heD : e.val < d.D) :
    (((s.cur_seq_extend_start_idx + sn + castQ d.cm ((tl.arange 0 BN : Tensor [BN] I32).get1 c)) *
        castQ d.cm (IntV.ofNat d.skt : I32) +
        castQ d.cm (s.cur_kv_head * (IntV.ofNat d.skh : I32)) +
        castQ d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e) : QI d.cm)).toInt =
      ((kIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat) : Int) := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hext := blockEnd_le_ext pu i
  have hsz := (req_sizes pu hb).1
  have hc := c.isLt
  have he := heD
  have hg := kvh_lt' hd hh
  have hT := hd.T_le
  have hsl := hd.strides_lt
  have hHl : d.HKV ≤ 2 ^ 16 := by
    have : d.HKV ≤ d.H := Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hd.kv_dvd)
    have := hd.H_lt
    omega
  have hs0 : (IntV.ofNat d.skt : I32).toInt = d.skt := IntV.I32.toInt_ofNat hsl.2.2.1
  have hcc : (s.cur_kv_head * (IntV.ofNat d.skh : I32)).toInt = ((kvh d (hOf d i) * d.skh : Nat) : Int) :=
    IntV.mul_ofNat (by rw [hs.kvh]) (by
      have := hd.heads_nat.2.1
      have h2 : kvh d (hOf d i) * d.skh ≤ (d.HKV - 1) * d.skh := Nat.mul_le_mul_right _ (by omega)
      omega)
  have h1 : pu.qs (bOf d i) + S + c < 2 ^ (qoW d.cm - 1) :=
    lt_pow_qoW d.cm (by omega)
  have h2 : (pu.qs (bOf d i) + S + c) * d.skt + kvh d (hOf d i) * d.skh + e <
      2 ^ (qoW d.cm - 1) :=
    idx_fits hd (t := pu.qs (bOf d i) + S + c) (g := kvh d (hOf d i)) (e := e)
      (T' := d.T) (G := d.HKV) (by omega) hg he hT hHl hsl.2.2.1 hsl.2.2.2.1
      (fun hcm => by
        have hT0 : 0 < d.T := by omega
        exact (hd.cm_i32_nat hcm hT0 (by omega)).2.1)
  have key := qoff_val d.cm (a := s.cur_seq_extend_start_idx) (p := sn)
    (x := (tl.arange 0 BN : Tensor [BN] I32).get1 c) (s0 := IntV.ofNat d.skt)
    (c := s.cur_kv_head * (IntV.ofNat d.skh : I32)) (y := (tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e)
    hs.qs hsn (ar_toInt c) hs0 hcc (arD_toInt hd e) h1 h2
  rw [key]
  unfold kIdx
  push_cast
  ring

/-- The value-pointer offset's value. -/
theorem voff_val {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {s : Sc d} (hs : ScOk pu i s) {sn : QI d.cm} {S : Nat}
    (hsn : sn.toInt = (S : Int)) (e : Fin d.BD) (c : Fin BN)
    (hSc : S + c < blockEnd pu i) (heD : e.val < d.D) :
    (((s.cur_seq_extend_start_idx + sn + castQ d.cm ((tl.arange 0 BN : Tensor [BN] I32).get1 c)) *
        castQ d.cm (IntV.ofNat d.svt : I32) +
        castQ d.cm (s.cur_kv_head * (IntV.ofNat d.svh : I32)) +
        castQ d.cm ((tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e) : QI d.cm)).toInt =
      ((vIdx d (pu.qs (bOf d i) + (S + c)) (kvh d (hOf d i)) e : Nat) : Int) := by
  obtain ⟨hb, hh, -⟩ := prog_range hi
  have hext := blockEnd_le_ext pu i
  have hsz := (req_sizes pu hb).1
  have hc := c.isLt
  have he := heD
  have hg := kvh_lt' hd hh
  have hT := hd.T_le
  have hsl := hd.strides_lt
  have hHl : d.HKV ≤ 2 ^ 16 := by
    have : d.HKV ≤ d.H := Nat.le_of_dvd (by omega) (Nat.dvd_of_mod_eq_zero hd.kv_dvd)
    have := hd.H_lt
    omega
  have hs0 : (IntV.ofNat d.svt : I32).toInt = d.svt := IntV.I32.toInt_ofNat hsl.2.2.2.2.1
  have hcc : (s.cur_kv_head * (IntV.ofNat d.svh : I32)).toInt = ((kvh d (hOf d i) * d.svh : Nat) : Int) :=
    IntV.mul_ofNat (by rw [hs.kvh]) (by
      have := hd.heads_nat.2.2.1
      have h2 : kvh d (hOf d i) * d.svh ≤ (d.HKV - 1) * d.svh := Nat.mul_le_mul_right _ (by omega)
      omega)
  have h1 : pu.qs (bOf d i) + S + c < 2 ^ (qoW d.cm - 1) :=
    lt_pow_qoW d.cm (by omega)
  have h2 : (pu.qs (bOf d i) + S + c) * d.svt + kvh d (hOf d i) * d.svh + e <
      2 ^ (qoW d.cm - 1) :=
    idx_fits hd (t := pu.qs (bOf d i) + S + c) (g := kvh d (hOf d i)) (e := e)
      (T' := d.T) (G := d.HKV) (by omega) hg he hT hHl hsl.2.2.2.2.1 hsl.2.2.2.2.2.1
      (fun hcm => by
        have hT0 : 0 < d.T := by omega
        exact (hd.cm_i32_nat hcm hT0 (by omega)).2.2.1)
  have key := qoff_val d.cm (a := s.cur_seq_extend_start_idx) (p := sn)
    (x := (tl.arange 0 BN : Tensor [BN] I32).get1 c) (s0 := IntV.ofNat d.svt)
    (c := s.cur_kv_head * (IntV.ofNat d.svh : I32)) (y := (tl.arange 0 d.BD : Tensor [d.BD] I32).get1 e)
    hs.qs hsn (ar_toInt c) hs0 hcc (arD_toInt hd e) h1 h2
  rw [key]
  unfold vIdx
  push_cast
  ring


/-- A trip whose lanes attend no key of the row sees nothing new. -/
theorem seenE_skip {d : Inst} {init : Mem} (pu : PreU d init) {b p S : Nat}
    (hno : ∀ c : Nat, c < BN → pu.pre b + (S + c) ∉ pu.keys b p) :
    seenE pu b p (S + BN) = seenE pu b p S := by
  ext j
  simp only [seenE, Finset.mem_filter]
  constructor
  · rintro ⟨hj, hlt⟩
    refine ⟨hj, ?_⟩
    by_contra hge
    exact hno (j - pu.pre b - S) (by unfold BN at *; omega)
      (by have : pu.pre b + (S + (j - pu.pre b - S)) = j := by omega
          rw [this]; exact hj)
  · rintro ⟨hj, hlt⟩
    exact ⟨hj, by omega⟩

/-- For `0 <= X <= 2^12`, `X + dlt BD X` is at most 2^13. -/
theorem dlt_le {d : Inst} (hd : d.ok) {X : ℝ} (h0 : 0 ≤ X) (h1 : X ≤ 2 ^ 12) :
    X + dlt d X ≤ 2 ^ 13 := by
  have hBD : (d.BD : ℝ) ≤ 256 := by exact_mod_cast hd.bd_le
  have hBD0 : (0 : ℝ) ≤ d.BD := by positivity
  rw [dlt_def]
  have h2 : ((d.BD : ℝ) + 8) * (1 / 2 ^ 22) * X ≤ (256 + 8) * (1 / 2 ^ 22) * 2 ^ 12 := by
    apply mul_le_mul (by nlinarith) h1 h0 (by positivity)
  norm_num at h2 ⊢
  linarith


/-- An extend iteration starting at or beyond the block end leaves the loop invariant unchanged. -/
theorem ext_skip_inv {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {i : Nat}
    (hi : i < (launch d).size) {k : Nat} (hk : extStart d i + BN * k < blockEnd pu i)
    (st : LoopSt d)
    (hI : LoopInvE pu i (extStart d i) k st init)
    (FM : Tensor [d.BM, BN] Bool)
    (hFM : ∀ (r : Fin d.BM) (c : Fin BN), FM.get2 r c =
      (decide (validRow pu i r) && vE pu i r (extStart d i + BN * k) c))
    (hnone : ∀ r c, FM.get2 r c = false) :
    LoopInvE pu i (extStart d i) (k + 1) st init := by
  refine ⟨rfl, fun r hr => ?_⟩
  have h := hI.2 r hr
  obtain ⟨hX0, hX12, hne, hcard, hmag, hv, htr, htr1⟩ := row_facts hd pu hi hr
  have hseen : seenE pu (bOf d i) (mOf d i * d.BM + r) (extStart d i + BN * (k + 1)) =
      seenE pu (bOf d i) (mOf d i * d.BM + r) (extStart d i + BN * k) := by
    have e : extStart d i + BN * (k + 1) = (extStart d i + BN * k) + BN := by ring
    rw [e]
    refine seenE_skip pu fun c hc hmem => ?_
    have h1 := hnone r ⟨c, hc⟩
    rw [hFM r ⟨c, hc⟩] at h1
    have h2 : vE pu i r (extStart d i + BN * k) c = true := by
      unfold vE; exact decide_eq_true hmem
    simp [hr, h2] at h1
  rw [hseen]
  have hdiv : (mOf d i * d.BM + r) / d.BM = mOf d i := by
    have := r.isLt
    exact Nat.div_eq_of_lt_le (by omega) (by rw [Nat.succ_mul]; omega)
  have hk1 : k + 1 ≤ pu.text (bOf d i) (mOf d i * d.BM + r) := by
    rw [PreU.text_eq, hdiv]
    have : min (pu.ext (bOf d i)) ((mOf d i + 1) * d.BM) = blockEnd pu i := rfl
    rw [this]
    have hBN : BN = 64 := rfl
    rw [hBN] at hk
    omega
  refine RowFl.mono (dlt_le hd hX0 hX12) ((Finset.card_le_card (Finset.filter_subset _ _)).trans hcard)
    (by omega) (by unfold tmax; omega) ?_ h
  unfold g1e
  push_cast
  nlinarith


end Claims.ExtendAttn
