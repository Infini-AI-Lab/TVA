import Proof.Cfg
import TVA.Proof
import Proof.WTrip
import Proof.Stable

/-!
# The two loops

`uLoop_safe` and `wLoop_safe`: the loop over the column blocks of `u` (lines 109–117) and of `w`
(lines 123–133), then the rest of the program. The invariant after `t` trips is that the inputs are
unchanged, the outputs present, and the cells of the first `t` blocks meet `CellU` (`CellW`);
each trip writes its own tile.
-/

namespace Claims.RecomputeWU

open TVA

/-! ## Cells outside a tile are untouched by its stores -/

/-- A cell of `u` whose element is outside the set `S` of bytes is unchanged by a change of the
memory that leaves the bytes outside `S` alone. -/
theorem cellU_stable {d : Inst} {init m m' : Mem} {S : Set Int} (hfr : ∀ x, x ∉ S → m' x = m x)
    {n p h c : Nat} (hdis : Disjoint (Mem.span .bf16 (d.u.ptr (uIdx d p h c : Nat)).addr) S)
    (hc : UCell d init m n p h c) : UCell d init m' n p h c := by
  obtain ⟨o, ho, hf, hb⟩ := hc
  refine ⟨o, ?_, hf, hb⟩
  unfold bfAt at ho ⊢
  rw [Mem.read_congr (m₂ := m) fun x hx => hfr x (Set.disjoint_left.mp hdis hx)]
  exact ho

/-- A cell of `w` is unchanged by a change of the memory away from its element. -/
theorem cellW_stable {d : Inst} {init m m' : Mem} {S : Set Int} (hfr : ∀ x, x ∉ S → m' x = m x)
    {n p h c : Nat} (hdis : Disjoint (Mem.span .bf16 (d.w.ptr (wIdx d p h c : Nat)).addr) S)
    (hc : WCell d init m n p h c) : WCell d init m' n p h c := by
  obtain ⟨o, ho, hf, hb⟩ := hc
  refine ⟨o, ?_, hf, hb⟩
  unfold bfAt at ho ⊢
  rw [Mem.read_congr (m₂ := m) fun x hx => hfr x (Set.disjoint_left.mp hdis hx)]
  exact ho

/-- A cell of `u` outside the columns of the tile of block `t` is disjoint from the tile. -/
theorem span_disj_tileU {d : Inst} {s0 len it h t i c : Nat} (hh : h < d.HV) (hc : c < d.V)
    (hout : c < t * 64 ∨ (t + 1) * 64 ≤ c) :
    Disjoint (Mem.span .bf16 (d.u.ptr (uIdx d (s0 + (it * 64 + i)) h c : Nat)).addr)
      (tileU d s0 len it h t) := by
  refine Set.disjoint_of_subset_left (d.u.span_sub_elems (S := {uIdx d (s0 + (it * 64 + i)) h c})
    rfl) ?_
  refine d.u.elems_disjoint (Set.disjoint_singleton_left.mpr ?_)
  rintro ⟨i', j', hi', hj', e⟩
  have key : ((s0 + (it * 64 + i)) * d.HV + h) * d.V + c =
      ((s0 + it * 64 + i') * d.HV + h) * d.V + (t * 64 + j') :=
    calc _ = uIdx d (s0 + (it * 64 + i)) h c := by unfold uIdx; ring
      _ = _ := e
      _ = _ := by unfold eU; ring
  obtain ⟨-, -, h3⟩ := idx_inj (f := s0 + (it * 64 + i)) (f' := s0 + it * 64 + i') hh hh hc hj' key
  have h4 : c = t * 64 + (j' : Nat) := h3
  have := j'.isLt
  omega

/-- A cell of `w` outside the columns of the tile of block `t` is disjoint from the tile. -/
theorem span_disj_tileW {d : Inst} {s0 len it h t i c : Nat} (hh : h < d.HV) (hc : c < d.K)
    (hout : c < t * 64 ∨ (t + 1) * 64 ≤ c) :
    Disjoint (Mem.span .bf16 (d.w.ptr (wIdx d (s0 + (it * 64 + i)) h c : Nat)).addr)
      (tileW d s0 len it h t) := by
  refine Set.disjoint_of_subset_left (d.w.span_sub_elems (S := {wIdx d (s0 + (it * 64 + i)) h c})
    rfl) ?_
  refine d.w.elems_disjoint (Set.disjoint_singleton_left.mpr ?_)
  rintro ⟨i', j', hi', hj', e⟩
  have key : ((s0 + (it * 64 + i)) * d.HV + h) * d.K + c =
      ((s0 + it * 64 + i') * d.HV + h) * d.K + (t * 64 + j') :=
    calc _ = wIdx d (s0 + (it * 64 + i)) h c := by unfold wIdx; ring
      _ = _ := e
      _ = _ := by unfold eW; ring
  obtain ⟨-, -, h3⟩ := idx_inj (f := s0 + (it * 64 + i)) (f' := s0 + it * 64 + i') hh hh hc hj' key
  have h4 : c = t * 64 + (j' : Nat) := h3
  have := j'.isLt
  omega


/-! ## Invariants -/

/-- `UE` is inside the elements of `u`'s view. -/
theorem UE_sub {d : Inst} {s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hh : h < d.HV) :
    UE d s0 len it h ⊆ uElems d := by
  rintro x ⟨r, c, hr, hrow, hc, rfl⟩
  exact ⟨s0 + it * 64 + r, h, c, by unfold nTok at hs; omega, hh, hc, rfl⟩

/-- `WE` is inside the elements of `w`'s view. -/
theorem WE_sub {d : Inst} {s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hh : h < d.HV) :
    WE d s0 len it h ⊆ wElems d := by
  rintro x ⟨r, c, hr, hrow, hc, rfl⟩
  exact ⟨s0 + it * 64 + r, h, c, by unfold nTok at hs; omega, hh, hc, rfl⟩

theorem u_disj_R {d : Inst} (hd : d.ok) : Disjoint (d.u.elems (uElems d)) (Rall d) := by
  unfold Rall
  simp only [Set.disjoint_union_right]
  refine ⟨⟨⟨⟨⟨hd.u_k_disj, hd.u_v_disj⟩, hd.u_beta_disj⟩, hd.u_A_disj⟩, hd.u_g_disj⟩, ?_⟩
  split_ifs with hv
  · exact Set.disjoint_union_right.mpr ⟨hd.u_cu_disj hv, hd.u_ci_disj hv⟩
  · exact Set.disjoint_empty _

/-- The `w` buffer shares no byte with the inputs. -/
theorem w_disj_R {d : Inst} (hd : d.ok) : Disjoint (d.w.elems (wElems d)) (Rall d) := by
  unfold Rall
  simp only [Set.disjoint_union_right]
  refine ⟨⟨⟨⟨⟨hd.w_k_disj, hd.w_v_disj⟩, hd.w_beta_disj⟩, hd.w_A_disj⟩, hd.w_g_disj⟩, ?_⟩
  split_ifs with hv
  · exact Set.disjoint_union_right.mpr ⟨hd.w_cu_disj hv, hd.w_ci_disj hv⟩
  · exact Set.disjoint_empty _

/-- The inputs unchanged and the outputs present survive a change confined to `S`, a set of bytes
of an output buffer. -/
theorem AgPres_stable {d : Inst} {init m m' : Mem} {S : Set Int}
    (hSR : Disjoint S (Rall d)) (hfr : ∀ x, x ∉ S → m' x = m x)
    (hpr : ∀ x, m x ≠ none → m' x ≠ none) (h : Ag d init m ∧ Pres d m) :
    Ag d init m' ∧ Pres d m' := by
  refine ⟨⟨fun x hx => ?_, fun x hx => hpr x (h.1.2 x hx)⟩, ?_, ?_⟩
  · rw [hfr x (fun hxS => Set.disjoint_left.mp hSR hxS hx)]; exact h.1.1 x hx
  · exact Buf.valid_of_agree h.2.1 fun x hx => hpr x (h.2.1.2.2.2 x hx)
  · exact Buf.valid_of_agree h.2.2 fun x hx => hpr x (h.2.2.2.2.2 x hx)

/-- After `t` trips of the `u` loop: the cells of the first `t` column blocks. -/
def UDone (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  ∀ i : Fin 64, rowEn it len i = true → ∀ c, c < min d.V (t * 64) →
    UCell d init m n (s0 + (it * 64 + i)) h c

/-- The `u` loop's invariant. -/
def UInv (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  Ag d init m ∧ Pres d m ∧ UDone d init n s0 len it h t m

/-- After `t` trips of the `w` loop, with the `u` cells already done. -/
def WDone (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  ∀ i : Fin 64, rowEn it len i = true → ∀ c, c < min d.K (t * 64) →
    WCell d init m n (s0 + (it * 64 + i)) h c

/-- All the `u` cells. -/
def UFull (d : Inst) (init : Mem) (n s0 len it h : Nat) (m : Mem) : Prop :=
  ∀ i : Fin 64, rowEn it len i = true → ∀ c, c < d.V → UCell d init m n (s0 + (it * 64 + i)) h c

/-- The `w` loop's invariant. -/
def WInv (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  Ag d init m ∧ Pres d m ∧ UFull d init n s0 len it h m ∧ WDone d init n s0 len it h t m

/-- The induction variable of trip `t` is `t`. -/
theorem iv_val {w : Nat} (hw : 2 ≤ w) {t : Nat} (ht : t < 2 ^ (w - 1)) :
    (IntV.ofInt ((IntV.ofInt 0 : IntV true w).toInt + (t : Int) * (IntV.ofInt 1 : IntV true w).toInt) :
      IntV true w).toInt = t := by
  rw [IntV.toInt_ofInt_zero, IntV.toInt_ofInt_one hw]
  rw [IntV.toInt_ofInt (by omega)]
  · simp
  · simp only [IntV.sfits_iff]
    constructor
    · have : (0 : Int) ≤ t := by positivity
      have : (0 : Int) < 2 ^ (w - 1) := by positivity
      linarith
    · simp only [zero_add, mul_one]; exact_mod_cast ht

/-- `range(n)` over `int32` is a covered loop. -/
theorem range_ok_n {n : Nat} (hn : n < 2 ^ 30) :
    tl.RangeOk (IntV.ofInt 0 : I32) (IntV.ofNat n : I32) (IntV.ofInt 1 : I32) := by
  unfold tl.RangeOk
  rw [IntV.toInt_ofInt_zero, IntV.toInt_ofInt_one (by norm_num), IntV.I32.toInt_ofNat (by omega)]
  simp only [IntV.maxInt]
  norm_num
  omega

/-- `range(n)` runs `n` trips. -/
theorem trip_n {n : Nat} (hn : n < 2 ^ 30) :
    tl.tripCount (IntV.ofInt 0 : I32).toInt (IntV.ofNat n : I32).toInt (IntV.ofInt 1 : I32).toInt = n := by
  rw [IntV.toInt_ofInt_zero, IntV.toInt_ofInt_one (by norm_num), IntV.I32.toInt_ofNat (by omega)]
  unfold tl.tripCount
  simp


/-- A trip's tile of `u` is among the program's elements. -/
theorem tileU_sub_UE {d : Inst} {s0 len it h t : Nat} :
    tileU d s0 len it h t ⊆ d.u.elems (UE d s0 len it h) := by
  refine d.u.elems_mono ?_
  rintro x ⟨i, j, hi, hj, e⟩
  refine ⟨i, t * 64 + j, i.isLt, hi, hj, ?_⟩
  rw [e]; unfold eU uIdx; ring

/-- A trip's tile of `u` is inside the elements of `u`'s view. -/
theorem tileU_sub_uElems {d : Inst} {s0 len it h t : Nat} (hs : s0 + len ≤ nTok d)
    (hh : h < d.HV) : tileU d s0 len it h t ⊆ d.u.elems (uElems d) := by
  refine fun x hx => (d.u.elems_mono (UE_sub hs hh)) (tileU_sub_UE hx)

/-- One trip of the `u` loop keeps the invariant. -/
theorem uInv_step {E : Env} {d : Inst} (hd : d.ok) {init : Mem}
    {n s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hl : it * 64 < len)
    (hh : h < d.HV) {body : I32 → Unit → Prog Unit}
    (hbody : ∀ t, t * 64 < d.V → ∀ i_v : I32, i_v.toInt = t → ∀ m : Mem, Ag d init m →
      Pres d m → Safe E (Rall d) (tileU d s0 len it h t) (fun _ m' => UNew d init n s0 len it h t m')
        m (body i_v ())) {t : Nat}
    (ht : t * 64 < d.V) {i_v : I32} (hiv : i_v.toInt = t) {m : Mem}
    (hI : UInv d init n s0 len it h t m) :
    Safe E (Rall d) (tileU d s0 len it h t) (fun _ m' => UInv d init n s0 len it h (t + 1) m') m
      (body i_v ()) := by
  have tr := hbody t ht i_v hiv m hI.1 hI.2.1
  have hSR : Disjoint (tileU d s0 len it h t) (Rall d) :=
    Set.disjoint_of_subset_left (tileU_sub_uElems hs hh) (u_disj_R hd)
  have tr' := safe_and_inv tr (UInv d init n s0 len it h t) (S := tileU d s0 len it h t)
    (fun m₀ m' hfr hpr hI₀ => by
      obtain ⟨hAg, hPr⟩ := AgPres_stable hSR hfr hpr ⟨hI₀.1, hI₀.2.1⟩
      refine ⟨hAg, hPr, fun i hi c hc => ?_⟩
      have hc' : c < d.V := lt_of_lt_of_le hc (min_le_left _ _)
      have hc'' : c < t * 64 := lt_of_lt_of_le hc (min_le_right _ _)
      exact cellU_stable hfr (by
        have := span_disj_tileU (d := d) (s0 := s0) (len := len) (it := it) (h := h) (t := t)
          (i := i) hh hc' (Or.inl hc'')
        convert this using 3)
        (hI₀.2.2 i hi c hc)) hI le_rfl
  refine tr'.mono (fun _ m' ⟨hnew, hinv⟩ => ⟨hinv.1, hinv.2.1, fun i hi c hc => ?_⟩) le_rfl
  by_cases hct : c < t * 64
  · exact hinv.2.2 i hi c (lt_min (lt_of_lt_of_le hc (min_le_left _ _)) hct)
  · have hcV : c < d.V := lt_of_lt_of_le hc (min_le_left _ _)
    have h64 : c - t * 64 < 64 := by
      have := lt_of_lt_of_le hc (min_le_right _ _); omega
    have := hnew i ⟨c - t * 64, h64⟩ hi (by simp only [colEn, decide_eq_true_eq]; omega)
    have e : t * 64 + ((⟨c - t * 64, h64⟩ : Fin 64) : Nat) = c := by
      show t * 64 + (c - t * 64) = c
      omega
    rw [e] at this
    exact this


/-- The tiles of different trips of the `u` loop are disjoint. -/
theorem tileU_disjoint {d : Inst} (hd : d.ok) {s0 len it h t u : Nat} (htu : t < u) :
    Disjoint (tileU d s0 len it h t) (tileU d s0 len it h u) :=
  d.u.tileAt_disjoint (Tile2.inj_rowMajor1 (Nat.le_mul_of_pos_left d.V hd.hv_pos))
    (Or.inr fun j j' e => by
      have e' : t * 64 + (j : Nat) = u * 64 + (j' : Nat) := e
      have := j.isLt; have := j'.isLt
      nlinarith)

/-- **The `u` loop** (lines 109–117) and the rest of the program `k`. -/
theorem uLoop_safe {E : Env} {d : Inst} (hd : d.ok) {init : Mem}
    {n s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hl : it * 64 < len)
    (hh : h < d.HV) {body : I32 → Unit → Prog Unit}
    (hbody : ∀ t, t * 64 < d.V → ∀ i_v : I32, i_v.toInt = t → ∀ m : Mem, Ag d init m →
      Pres d m → Safe E (Rall d) (tileU d s0 len it h t) (fun _ m' => UNew d init n s0 len it h t m')
        m (body i_v ())) {Wk : Set Int}
    (hWk : Disjoint (d.u.elems (UE d s0 len it h)) Wk) {k : Unit → Prog Unit}
    {Q : Unit → Mem → Prop}
    (hk : ∀ m₁, UInv d init n s0 len it h ((d.V + 63) / 64) m₁ → Safe E (Rall d) Wk Q m₁ (k ()))
    {m : Mem} (hI0 : UInv d init n s0 len it h 0 m) :
    Safe E (Rall d) (d.u.elems (UE d s0 len it h) ∪ Wk) Q m
      (tl.forRange (IntV.ofInt 0 : I32) (IntV.ofNat ((d.V + 63) / 64) : I32)
        (IntV.ofInt 1 : I32) ()
        body >>= k) := by
  have hV31 := hd.V_lt
  have hn : (d.V + 63) / 64 < 2 ^ 30 := by omega
  have hrange := range_ok_n hn
  have htc := trip_n hn
  have hiter : ∀ n, iterW (fun t => tileU d s0 len it h t) n ⊆ d.u.elems (UE d s0 len it h) := by
    rintro n x ⟨t, -, hx⟩
    exact tileU_sub_UE hx
  refine (safe_forRange (E := E) (R := Rall d) (Q := Q) (m := m) (k := k) hrange
    (fun t _ m => UInv d init n s0 len it h t m) (fun t => tileU d s0 len it h t)
    (Wk := Wk) ?_ ?_ hI0 ?_ ?_).mono (fun _ _ h => h)
    (Set.union_subset_union_left _ (hiter _))
  · intro t u htu _; exact tileU_disjoint hd htu
  · exact Set.disjoint_of_subset_left (hiter _) hWk
  · intro t ht _ m₁ hI
    have ht1 : t < (d.V + 63) / 64 := htc ▸ ht
    exact uInv_step hd hs hl hh hbody (by omega)
      (iv_val (w := 32) (by norm_num) (by norm_num; omega)) hI
  · intro _ m₁ hI
    exact hk m₁ (by rw [htc] at hI; exact hI)


/-- A trip's tile of `w` is among the program's elements. -/
theorem tileW_sub_WE {d : Inst} {s0 len it h t : Nat} :
    tileW d s0 len it h t ⊆ d.w.elems (WE d s0 len it h) := by
  refine d.w.elems_mono ?_
  rintro x ⟨i, j, hi, hj, e⟩
  refine ⟨i, t * 64 + j, i.isLt, hi, hj, ?_⟩
  rw [e]; unfold eW wIdx; ring

/-- A trip's tile of `w` is inside the elements of `w`'s view. -/
theorem tileW_sub_wElems {d : Inst} {s0 len it h t : Nat} (hs : s0 + len ≤ nTok d)
    (hh : h < d.HV) : tileW d s0 len it h t ⊆ d.w.elems (wElems d) :=
  fun _ hx => (d.w.elems_mono (WE_sub hs hh)) (tileW_sub_WE hx)

/-- The tiles of different trips of the `w` loop are disjoint. -/
theorem tileW_disjoint {d : Inst} (hd : d.ok) {s0 len it h t u : Nat} (htu : t < u) :
    Disjoint (tileW d s0 len it h t) (tileW d s0 len it h u) :=
  d.w.tileAt_disjoint (Tile2.inj_rowMajor1 (Nat.le_mul_of_pos_left d.K hd.hv_pos))
    (Or.inr fun j j' e => by
      have e' : t * 64 + (j : Nat) = u * 64 + (j' : Nat) := e
      have := j.isLt; have := j'.isLt
      nlinarith)

/-- A cell of `u` is disjoint from every tile of `w`. -/
theorem span_u_disj_tileW {d : Inst} (hd : d.ok) {s0 len it h t i c : Nat}
    (hs : s0 + len ≤ nTok d) (hrow : it * 64 + i < len) (hh : h < d.HV)
    (hc : c < d.V) :
    Disjoint (Mem.span .bf16 (d.u.ptr (uIdx d (s0 + (it * 64 + i)) h c : Nat)).addr)
      (tileW d s0 len it h t) := by
  have hmem : uIdx d (s0 + (it * 64 + i)) h c ∈ uElems d :=
    ⟨s0 + (it * 64 + i), h, c, by unfold nTok at hs; omega, hh, hc, rfl⟩
  exact Set.disjoint_of_subset_right (tileW_sub_wElems hs hh)
    (Set.disjoint_of_subset_left (d.u.span_sub_elems hmem) hd.w_u_disj.symm)

/-- One trip of the `w` loop keeps the invariant. -/
theorem wInv_step {E : Env} {d : Inst} (hd : d.ok) {init : Mem}
    {n s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hl : it * 64 < len)
    (hh : h < d.HV) {body : I32 → Unit → Prog Unit}
    (hbody : ∀ t, t * 64 < d.K → ∀ i_k : I32, i_k.toInt = t → ∀ m : Mem, Ag d init m →
      Pres d m → Safe E (Rall d) (tileW d s0 len it h t) (fun _ m' => WNew d init n s0 len it h t m')
        m (body i_k ())) {t : Nat}
    (ht : t * 64 < d.K) {i_k : I32} (hik : i_k.toInt = t) {m : Mem}
    (hI : WInv d init n s0 len it h t m) :
    Safe E (Rall d) (tileW d s0 len it h t) (fun _ m' => WInv d init n s0 len it h (t + 1) m') m
      (body i_k ()) := by
  have tr := hbody t ht i_k hik m hI.1 hI.2.1
  have hSR : Disjoint (tileW d s0 len it h t) (Rall d) :=
    Set.disjoint_of_subset_left (tileW_sub_wElems hs hh) (w_disj_R hd)
  have tr' := safe_and_inv tr (WInv d init n s0 len it h t) (S := tileW d s0 len it h t)
    (fun m₀ m' hfr hpr hI₀ => by
      obtain ⟨hAg, hPr⟩ := AgPres_stable hSR hfr hpr ⟨hI₀.1, hI₀.2.1⟩
      refine ⟨hAg, hPr, fun i hi c hc => ?_, fun i hi c hc => ?_⟩
      · exact cellU_stable hfr (span_u_disj_tileW hd hs (by simpa [rowEn] using hi) hh hc)
          (hI₀.2.2.1 i hi c hc)
      · have hc' : c < d.K := lt_of_lt_of_le hc (min_le_left _ _)
        have hc'' : c < t * 64 := lt_of_lt_of_le hc (min_le_right _ _)
        exact cellW_stable hfr (by
          have := span_disj_tileW (d := d) (s0 := s0) (len := len) (it := it) (h := h) (t := t)
            (i := i) hh hc' (Or.inl hc'')
          convert this using 3)
          (hI₀.2.2.2 i hi c hc)) hI le_rfl
  refine tr'.mono (fun _ m' ⟨hnew, hinv⟩ => ⟨hinv.1, hinv.2.1, hinv.2.2.1, fun i hi c hc => ?_⟩) le_rfl
  by_cases hct : c < t * 64
  · exact hinv.2.2.2 i hi c (lt_min (lt_of_lt_of_le hc (min_le_left _ _)) hct)
  · have hcK : c < d.K := lt_of_lt_of_le hc (min_le_left _ _)
    have h64 : c - t * 64 < 64 := by
      have := lt_of_lt_of_le hc (min_le_right _ _); omega
    have := hnew i ⟨c - t * 64, h64⟩ hi (by simp only [colEn, decide_eq_true_eq]; omega)
    have e : t * 64 + ((⟨c - t * 64, h64⟩ : Fin 64) : Nat) = c := by
      show t * 64 + (c - t * 64) = c
      omega
    rw [e] at this
    exact this

/-- **The `w` loop** (lines 123–133), the last statement of the body. -/
theorem wLoop_safe {E : Env} {d : Inst} (hd : d.ok) {init : Mem}
    {n s0 len it h : Nat} (hs : s0 + len ≤ nTok d) (hl : it * 64 < len)
    (hh : h < d.HV) {body : I32 → Unit → Prog Unit}
    (hbody : ∀ t, t * 64 < d.K → ∀ i_k : I32, i_k.toInt = t → ∀ m : Mem, Ag d init m →
      Pres d m → Safe E (Rall d) (tileW d s0 len it h t) (fun _ m' => WNew d init n s0 len it h t m')
        m (body i_k ())) {m : Mem}
    (hI0 : WInv d init n s0 len it h 0 m) :
    Safe E (Rall d) (d.w.elems (WE d s0 len it h))
      (fun _ m' => WInv d init n s0 len it h ((d.K + 63) / 64) m') m
      (tl.forRange (IntV.ofInt 0 : I32) (IntV.ofNat ((d.K + 63) / 64) : I32)
        (IntV.ofInt 1 : I32) ()
        body) := by
  have hK31 := hd.K_lt
  have hn : (d.K + 63) / 64 < 2 ^ 30 := by omega
  have hrange := range_ok_n hn
  have htc := trip_n hn
  have hiter : ∀ n, iterW (fun t => tileW d s0 len it h t) n ⊆ d.w.elems (WE d s0 len it h) := by
    rintro n x ⟨t, -, hx⟩
    exact tileW_sub_WE hx
  refine safe_last ?_
  refine (safe_forRange (E := E) (R := Rall d) (Q := fun _ m' => WInv d init n s0 len it h
    ((d.K + 63) / 64) m') (m := m) (k := pure) hrange
    (fun t _ m => WInv d init n s0 len it h t m) (fun t => tileW d s0 len it h t)
    (Wk := ∅) ?_ ?_ hI0 ?_ ?_).mono (fun _ _ h => h)
    (by rintro x (hx | hx)
        · exact hiter _ hx
        · exact hx.elim)
  · intro t u htu _; exact tileW_disjoint hd htu
  · exact Set.disjoint_empty _
  · intro t ht _ m₁ hI
    have ht1 : t < (d.K + 63) / 64 := htc ▸ ht
    exact wInv_step hd hs hl hh hbody (by omega)
      (iv_val (w := 32) (by norm_num) (by norm_num; omega)) hI
  · intro _ m₁ hI
    exact safe_ret (by rw [htc] at hI; exact hI)

end Claims.RecomputeWU
