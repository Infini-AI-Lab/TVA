import Proof.Run

/-!
# From the rows to `Post`

What the programs leave (`Qf` for every request, and the frame) gives the claim's `Post`: the values
the claim quantifies over are read off the memories, and `Ensures` follows from `expect`.
-/

namespace Claims.RejectionGreedy

open TVA

/-- The drafts before column `c ≤ nOf` all equal the target's tokens iff `c ≤ matchLen`. -/
theorem acc_iff {d : Inst} (hd : d.ok) {init : Mem} (hF : Pre d init)
    {cu : Nat → I32} {draft : Nat → I32} {target : Nat → I64}
    (hcu : ∀ i, i < d.B → init.read .i32 (d.cu.ptr (cuIdx d i)).addr = some (cu i))
    (hdr : ∀ i, i < d.num_tokens → init.read .i32 (d.draft.ptr (draftIdx d i)).addr = some (draft i))
    (htr : ∀ i, i < d.num_tokens → init.read .i64 (d.target.ptr (targetIdx d i)).addr = some (target i))
    {r c : Nat} (hr : r < d.B) (hc : (c : Int) ≤ nOf d init r) :
    acc d cu draft target r c ↔ (c : Int) ≤ matchLen d init r := by
  have hn0 := nOf_nonneg hd hF hr
  have hs0 := startOf_nonneg hd hF hr
  have hsum := startOf_add_nOf (d := d) init r
  have hnt := cu_le_nt hd hF hr
  have key : ∀ k : Nat, (k : Int) < nOf d init r →
      ((draft (Int.toNat (st d cu r + (k : ℤ)))).toInt =
        tgt d target (Int.toNat (st d cu r + (k : ℤ))) ↔
      Buf.rd32 d.draft init (startOf d init r + (k : Int)) =
        Buf.rdt64 d.target init (startOf d init r + (k : Int))) := by
    intro k hk
    rw [st_eq hcu hr]
    have hidx : ((Int.toNat (startOf d init r + (k : Int)) : Nat) : Int) =
        startOf d init r + (k : Int) := Int.toNat_of_nonneg (by omega)
    have hlt : Int.toNat (startOf d init r + (k : Int)) < d.num_tokens := by omega
    have h1 := Buf.rd32_of_read (hdr _ hlt)
    have h2 := Buf.rdt64_of_read (htr _ hlt)
    simp only [draftIdx] at h1
    simp only [targetIdx] at h2
    rw [hidx] at h1 h2
    rw [h1, h2]
    simp only [tgt]
  constructor
  · intro h
    by_contra hcon
    have hlt : matchLen d init r < (c : Int) := not_le.mp hcon
    have hk0 := matchLen_nonneg d init r
    have hk : (matchLen d init r).toNat < c := by omega
    have hh := (key _ (by omega)).mp (h _ hk)
    rw [Int.toNat_of_nonneg hk0] at hh
    exact matchLen_ne_of_lt d init r hk0 (by omega) le_rfl (lt_irrefl _) hh
  · intro h k hk
    refine (key k (by omega)).mpr ?_
    exact matchLen_eq_of_lt d init r (Int.natCast_nonneg k) (by omega)

/-- **`Post`**: the rows `Qf` the programs left, and the frame, are the claim's `Post`. -/
theorem post_of_rows {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hQ : ∀ r, r < d.B → Qf d init r fin)
    (hfr : ∀ z, z ∉ d.out.elems (outElems d) → fin z = init z) : Post d init fin := by
  have hpre' := hpre
  obtain ⟨hov, hcv, hdv, htv, hbv, hgv, cu, hcu, ha⟩ := hpre
  -- every element of every view reads as a value in the initial memory
  have hrd : ∀ {d' : DType} (b : Buf d') (j : Nat), b.Valid init → j < b.len →
      ∃ v, init.read d' (b.ptr j).addr = some v := fun b j hv hj => b.read_some hv hj
  let pick32 : Buf .i32 → Mem → Nat → I32 := fun b m j => (m.read .i32 (b.ptr j).addr).getD 0
  let pick64 : Buf .i64 → Mem → Nat → I64 := fun b m j => (m.read .i64 (b.ptr j).addr).getD 0
  let pickb : Buf .i1 → Mem → Nat → Bool := fun b m j => (m.read .i1 (b.ptr j).addr).getD true
  have hdr : ∀ i, i < d.num_tokens →
      init.read .i32 (d.draft.ptr (draftIdx d i)).addr = some (pick32 d.draft init (draftIdx d i)) := by
    intro i hi
    obtain ⟨v, hv⟩ := hrd d.draft (draftIdx d i) hdv (hd.draft_fits i hi)
    simp only [pick32, hv, Option.getD_some]
  have htr : ∀ i, i < d.num_tokens →
      init.read .i64 (d.target.ptr (targetIdx d i)).addr = some (pick64 d.target init (targetIdx d i)) := by
    intro i hi
    obtain ⟨v, hv⟩ := hrd d.target (targetIdx d i) htv (hd.target_fits i hi)
    simp only [pick64, hv, Option.getD_some]
  have hbr : ∀ i j, i < d.B → j < 1 →
      init.read .i32 (d.bonus.ptr (bonusIdx d i j)).addr = some (pick32 d.bonus init (bonusIdx d i j)) := by
    intro i j hi hj
    obtain ⟨v, hv⟩ := hrd d.bonus (bonusIdx d i j) hbv (hd.bonus_fits i j hi hj)
    simp only [pick32, hv, Option.getD_some]
  have hgr : d.use_mask = true → ∀ i, i < d.B →
      init.read .i1 (d.greedy.ptr (greedyIdx d i)).addr = some (pickb d.greedy init (greedyIdx d i)) := by
    intro hm i hi
    obtain ⟨v, hv⟩ := hrd d.greedy (greedyIdx d i) (hgv hm) (hd.greedy_fits hm i hi)
    simp only [pickb, hv, Option.getD_some]
  have hor : ∀ i j, i < d.B → j < d.S + 1 →
      init.read .i32 (d.out.ptr (outIdx d i j)).addr = some (pick32 d.out init (outIdx d i j)) := by
    intro i j hi hj
    obtain ⟨v, hv⟩ := hrd d.out (outIdx d i j) hov (hd.out_fits i j hi hj)
    simp only [pick32, hv, Option.getD_some]
  -- the final value of each output element
  have hfin : ∀ i j, i < d.B → j < d.S + 1 →
      fin.read .i32 (d.out.ptr (outIdx d i j)).addr = some (pick32 d.out fin (outIdx d i j)) := by
    intro i j hi hj
    have hq := hQ i hi j hj
    cases hE : expect d init i j with
    | some v =>
      rw [hE] at hq
      obtain ⟨w, hw, -⟩ := hq
      show fin.read .i32 (d.out.ptr (oidx d i j)).addr = _
      simp only [pick32, outIdx, oidx] at hw ⊢
      rw [hw, Option.getD_some]
    | none =>
      rw [hE] at hq
      obtain ⟨v, hv⟩ := hrd d.out (outIdx d i j) hov (hd.out_fits i j hi hj)
      have hq' : fin.read .i32 (d.out.ptr (outIdx d i j)).addr =
          init.read .i32 (d.out.ptr (outIdx d i j)).addr := hq
      show fin.read .i32 (d.out.ptr (outIdx d i j)).addr =
        some ((fin.read .i32 (d.out.ptr (outIdx d i j)).addr).getD 0)
      rw [hq', hv]
      rfl
  refine ⟨fun i j => pick32 d.out init (outIdx d i j), fun i j => pick32 d.out fin (outIdx d i j),
    cu, fun i => pick32 d.draft init (draftIdx d i), fun i => pick64 d.target init (targetIdx d i),
    fun i j => pick32 d.bonus init (bonusIdx d i j), fun i => pickb d.greedy init (greedyIdx d i),
    ?_, ?_, hcu, hdr, htr, ?_, ?_, ?_, hfr⟩
  · intro i j hi hj; exact hor i j hi hj
  · intro i j hi hj; exact hfin i j hi hj
  · intro i j hi hj; exact hbr i j hi hj
  · intro hm i hi; exact hgr hm i hi
  · -- `Ensures`
    refine ⟨fun r hr c hc => ?_⟩
    have hq := hQ r hr c hc
    have hn0 := nOf_nonneg hd hpre' hr
    have hkn := matchLen_le_nOf d init r hn0
    have hk0 := matchLen_nonneg d init r
    have hs0 := startOf_nonneg hd hpre' hr
    have hsum := startOf_add_nOf (d := d) init r
    have hnt := cu_le_nt hd hpre' hr
    rw [nd_eq hcu hr, st_eq hcu hr]
    have hisg : isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ↔ greedyAt d init r = true := by
      unfold isg greedyAt
      by_cases hm : d.use_mask = true
      · have := hgr hm r hr
        simp only [hm, ite_true, not_true_eq_false, false_or]
        simp only [greedyIdx] at this ⊢
        rw [this]
      · simp [hm]
    have hbonus : ((pick32 d.bonus init (bonusIdx d r 0))).toInt = Buf.rd32 d.bonus init (r : Int) := by
      have := Buf.rd32_of_read (b := d.bonus) (i := (r : Int)) (hbr r 0 hr (by norm_num))
      exact this.symm
    have hpe : expect d init r c = none →
        pick32 d.out fin (outIdx d r c) = pick32 d.out init (outIdx d r c) := by
      intro hE
      have hq := hQ r hr c hc
      rw [hE] at hq
      have hq' : fin.read .i32 (d.out.ptr (outIdx d r c)).addr =
          init.read .i32 (d.out.ptr (outIdx d r c)).addr := hq
      show (fin.read .i32 (d.out.ptr (outIdx d r c)).addr).getD 0 =
        (init.read .i32 (d.out.ptr (outIdx d r c)).addr).getD 0
      rw [hq']
    cases hg : greedyAt d init r with
    | false =>
      have hne : ¬ isg d (fun i => pickb d.greedy init (greedyIdx d i)) r := by
        rw [hisg]; simp [hg]
      rw [ite_eq_right_of_eq_false _ _ (eq_false (fun h => hne h.1.1)), ite_eq_right_of_eq_false _ _ (eq_false (fun h => hne h.1.1))]
      have hE : expect d init r c = none := by simp [expect, hg]
      show (pick32 d.out fin (outIdx d r c)).toInt = (pick32 d.out init (outIdx d r c)).toInt
      rw [hpe hE]
    | true =>
      have hgi : isg d (fun i => pickb d.greedy init (greedyIdx d i)) r := hisg.mpr hg
      have hacc : ∀ c' : Nat, (c' : Int) ≤ nOf d init r → (acc d cu (fun i => pick32 d.draft init (draftIdx d i)) (fun i => pick64 d.target init (targetIdx d i)) r c' ↔ (c' : Int) ≤ matchLen d init r) := fun c' hc' => acc_iff hd hpre' hcu hdr htr hr hc'
      have hxp : expect d init r c =
          (if (c : Int) < min (matchLen d init r + 1) (nOf d init r) then
            some (Buf.rdt64 d.target init (startOf d init r + (c : Int)))
          else if (c : Int) = nOf d init r ∧ matchLen d init r = nOf d init r then
            some (Buf.rd32 d.bonus init (r : Int)) else none) := by
        simp [expect, hg]
      rw [hxp] at hq
      by_cases h1 : (c : Int) < min (matchLen d init r + 1) (nOf d init r)
      · rw [ite_eq_left h1] at hq
        obtain ⟨w, hw, hwv⟩ := hq
        have hcn : (c : Int) < nOf d init r := lt_of_lt_of_le h1 (min_le_right _ _)
        have hcm : (c : Int) ≤ matchLen d init r := by
          have := lt_of_lt_of_le h1 (min_le_left _ _); omega
        have hcond : (isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ∧ (c : ℤ) < nOf d init r) ∧
            acc d cu (fun i => pick32 d.draft init (draftIdx d i))
              (fun i => pick64 d.target init (targetIdx d i)) r c :=
          ⟨⟨hgi, hcn⟩, (hacc c (by omega)).mpr hcm⟩
        rw [ite_eq_left_of_eq_true _ _ (eq_true hcond)]
        have hidx : ((Int.toNat (startOf d init r + (c : Int)) : Nat) : Int) = startOf d init r + (c : Int) :=
          Int.toNat_of_nonneg (by omega)
        have hlt : Int.toNat (startOf d init r + (c : Int)) < d.num_tokens := by omega
        have ht := Buf.rdt64_of_read (htr _ hlt)
        simp only [targetIdx] at ht
        rw [hidx] at ht
        simp only [tgt, targetIdx]
        have hw' : pick32 d.out fin (outIdx d r c) = w := by
          simp only [pick32, outIdx]
          have : fin.read .i32 (d.out.ptr (oidx d r c)).addr = some w := hw
          simp only [oidx] at this
          rw [this, Option.getD_some]
        show (pick32 d.out fin (outIdx d r c)).toInt = _
        rw [hw', hwv, ← ht]
      · rw [ite_eq_right h1] at hq
        by_cases h2 : (c : Int) = nOf d init r ∧ matchLen d init r = nOf d init r
        · rw [ite_eq_left h2] at hq
          obtain ⟨w, hw, hwv⟩ := hq
          have hcond : ¬ ((isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ∧ (c : ℤ) < nOf d init r) ∧
              acc d cu (fun i => pick32 d.draft init (draftIdx d i))
                (fun i => pick64 d.target init (targetIdx d i)) r c) := fun h => by
            have := h.1.2; omega
          rw [ite_eq_right_of_eq_false _ _ (eq_false hcond)]
          have hcond2 : (isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ∧ (c : ℤ) = nOf d init r) ∧
              acc d cu (fun i => pick32 d.draft init (draftIdx d i))
                (fun i => pick64 d.target init (targetIdx d i)) r c :=
            ⟨⟨hgi, h2.1⟩, (hacc c (by omega)).mpr (by omega)⟩
          rw [ite_eq_left_of_eq_true _ _ (eq_true hcond2)]
          have hw' : pick32 d.out fin (outIdx d r c) = w := by
            simp only [pick32, outIdx]
            have : fin.read .i32 (d.out.ptr (oidx d r c)).addr = some w := hw
            simp only [oidx] at this
            rw [this, Option.getD_some]
          show (pick32 d.out fin (outIdx d r c)).toInt = _
          rw [hw', hwv, hbonus]
        · rw [ite_eq_right h2] at hq
          have hcond : ¬ ((isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ∧ (c : ℤ) < nOf d init r) ∧
              acc d cu (fun i => pick32 d.draft init (draftIdx d i))
                (fun i => pick64 d.target init (targetIdx d i)) r c) := by
            rintro ⟨⟨-, hlt⟩, hacc'⟩
            have := (hacc c (by omega)).mp hacc'
            exact h1 (lt_min (by omega) hlt)
          have hcond2 : ¬ ((isg d (fun i => pickb d.greedy init (greedyIdx d i)) r ∧ (c : ℤ) = nOf d init r) ∧
              acc d cu (fun i => pick32 d.draft init (draftIdx d i))
                (fun i => pick64 d.target init (targetIdx d i)) r c) := by
            rintro ⟨⟨-, heq⟩, hacc'⟩
            have := (hacc c (by omega)).mp hacc'
            exact h2 ⟨heq, by omega⟩
          rw [ite_eq_right_of_eq_false _ _ (eq_false hcond), ite_eq_right_of_eq_false _ _ (eq_false hcond2)]
          have hE : expect d init r c = none := by rw [hxp, ite_eq_right h1, ite_eq_right h2]
          show (pick32 d.out fin (outIdx d r c)).toInt = (pick32 d.out init (outIdx d r c)).toInt
          rw [hpe hE]

end Claims.RejectionGreedy
