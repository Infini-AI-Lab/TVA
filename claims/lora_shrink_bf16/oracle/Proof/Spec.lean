import Proof.Facts
import Proof.Bridge
import Proof.Post

/-!
# `lora_shrink_bf16`: `Post` from the programs' invariants and the replay

Given the programs' invariants `Q` on their parts of the interleaved log and the replay of the
whole log on the cells, every output element has the value the claim's `Ensures` says, and every byte outside the
output is unchanged.
-/

namespace Claims.LoraShrink.Row

open TVA

/-- Every step of the interleaved log is a step on some output element that a program targets. -/
theorem steps_on_cells {d : Inst} {init : Mem} {G : List (Fin (launchN d).size × AtomicStep)}
    (hQ : ∀ i : Fin (launchN d).size, ∃ m, Q d init i (proj G i) m) :
    ∀ st ∈ G.map Prod.snd, ∃ i : Fin (launchN d).size, ∃ s t j, Tgt d i s t j ∧ st.d = .f32 ∧
      st.a = cellAddr d s t j := by
  intro st hst
  obtain ⟨⟨i, st'⟩, hG, rfl⟩ := List.mem_map.mp hst
  obtain ⟨m, hl, -⟩ := hQ i
  have : st' ∈ proj G i := List.mem_map.mpr ⟨(i, st'), List.mem_filter.mpr ⟨hG, by simp⟩, rfl⟩
  obtain ⟨s, t, j, h1, h2, h3⟩ := hl st' this
  exact ⟨i, s, t, j, h1, h2, h3⟩

/-- **What the programs and the replay leave in one output element**: its final value `y` is
`+0.0` for a token without an adapter; for one with an adapter, whenever the data are `Dat` it is a
finite `float32` within `tol` of `scaling · dotSum` (the row-level quantities). -/
theorem cell_post {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (fin : Mem) (G : List (Fin (launchN d).size × AtomicStep))
    (hQ : ∀ i : Fin (launchN d).size, ∃ m, Q d init i (proj G i) m)
    (hrep : ∃ mA, Replay init (G.map Prod.snd) mA ∧ ∀ x ∈ cellBytes (Cells d), fin x = mA x)
    {s t j : Nat} (hs : s < d.S) (ht : t < d.M) (hj : j < d.R) :
    ∃ y : F32, fin.read .f32 (d.out.ptr (outAt d s t j)).addr = some y ∧
      (d.adapter t < 0 → y = FloatV.ofPat 0) ∧
      (0 ≤ d.adapter t → ∀ va vb : Nat → BF16, Dat d init s t j va vb →
        y.isFinite = true ∧ |y.toRat - d.scaling.toRat * dotSum d va vb| ≤ tol d va vb) := by
  obtain ⟨mA, hrep, hagree⟩ := hrep
  have hcell : (DType.f32, cellAddr d s t j) ∈ Cells d := ⟨s, t, j, hs, ht, hj, rfl⟩
  have hfin_eq : fin.read .f32 (d.out.ptr (outAt d s t j)).addr = mA.read .f32 (cellAddr d s t j) :=
    Mem.read_congr (fun x hx => hagree x (span_sub_cellBytes hcell hx))
  have hx0 : init.read .f32 (cellAddr d s t j) = some (FloatV.ofPat 0) :=
    hpre.out_zero hs ht hj
  have hsteps := steps_on_cells hQ
  -- every step is on the cell itself or on bytes disjoint from it
  have hl : ∀ st ∈ G.map Prod.snd, st.d = .f32 ∧
      (st.a = cellAddr d s t j ∨ Disjoint (Mem.span .f32 st.a) (Mem.span .f32 (cellAddr d s t j))) := by
    intro st hst
    obtain ⟨i, s', t', j', hT, hd1, ha1⟩ := hsteps st hst
    obtain ⟨hs', ht', hj', -⟩ := tgt_range d hd i.isLt hT
    refine ⟨hd1, ?_⟩
    by_cases heq : s' = s ∧ t' = t ∧ j' = j
    · obtain ⟨rfl, rfl, rfl⟩ := heq
      exact Or.inl ha1
    · right
      rw [ha1]
      exact cell_disjoint d ht hj ht' hj' heq
  obtain ⟨y0, hy0⟩ := replay_readable hrep hl hx0
  refine ⟨y0, hfin_eq.trans hy0, ?_, ?_⟩
  · intro hneg
    have hl' : ∀ st ∈ G.map Prod.snd, MapsCell .f32 (cellAddr d s t j) (fun x => x) st := by
      intro st hst
      obtain ⟨i, s', t', j', hT, hd1, ha1⟩ := hsteps st hst
      obtain ⟨hs', ht', hj', hnn⟩ := tgt_range d hd i.isLt hT
      have hne : ¬ (s' = s ∧ t' = t ∧ j' = j) := by
        rintro ⟨-, rfl, -⟩; omega
      have := cell_disjoint d ht hj ht' hj' hne
      refine mapsCell_other (d := .f32) (a := cellAddr d s t j) (s := st) ?_
      rw [hd1, ha1]; exact this
    have := replay_maps (g := fun _ x => x) hrep hl' hx0
    have hf : ∀ (l : List AtomicStep) (x : F32), l.foldl (fun x _ => x) x = x := by
      intro l; induction l <;> simp_all
    rw [hf] at this
    rw [hy0] at this
    exact (Option.some.inj this)
  · intro hnn va vb hdat
    have hneg : ¬ d.adapter t < 0 := not_lt.mpr hnn
    have h3 : dotMag d va vb ≤ 2 ^ 120 := hdat.2.2.2.1
    have h4 := hdat.2.2.2.2
    obtain ⟨f, hf1, hf2⟩ := tgt_unique d hd hs ht hj (not_lt.mp hneg)
    -- each program's operands for this element
    have hQ' : ∀ i : Fin (launchN d).size, ∃ ops : Multiset ℚ,
        Paired (AccE d s t j) (proj G i) ops ∧ (¬ Tgt d i s t j → ops = 0) ∧
        (Tgt d i s t j → ∃ v : F32, ops = {v.toRat} ∧ PartOk d va vb (part d i) v) := by
      intro i
      obtain ⟨m, -, ops, hpair, hno, hyes⟩ := hQ i
      refine ⟨ops s t j, hpair s t j hs ht hj va vb hdat, hno s t j, fun htg => ?_⟩
      obtain ⟨v, hv, hp⟩ := hyes s t j htg
      exact ⟨v, hv, hp va vb hdat⟩
    choose ops hpair hno hyes using hQ'
    have : Nonempty F32 := ⟨FloatV.ofPat 0⟩
    have hex : ∀ p, p < sk d → ∃ v : F32,
        (∀ h : f p < (launchN d).size, ops ⟨f p, h⟩ = {v.toRat}) ∧ PartOk d va vb p v := by
      intro p hp
      obtain ⟨v, hv, hpo⟩ := hyes ⟨f p, (hf1 p hp).1⟩ (hf1 p hp).2.1
      refine ⟨v, fun h => hv, ?_⟩
      simpa [(hf1 p hp).2.2] using hpo
    choose! vv hvv hpo using hex
    have hfinj : ∀ p, p < sk d → ∀ q, q < sk d → f p = f q → p = q := fun p hp q hq h => by
      rw [← (hf1 p hp).2.2, ← (hf1 q hq).2.2, h]
    have hh0 : ∀ i : Fin (launchN d).size, (∀ p, p < sk d → (i : Nat) ≠ f p) → ops i = 0 :=
      fun i hi => hno i fun htg => by
        obtain ⟨p, hp, e⟩ := hf2 i i.isLt htg
        exact hi p hp e
    have hfl : ∀ p, p < sk d → f p < (launchN d).size := fun p hp => (hf1 p hp).1
    have hS1 : ∑ i, (ops i).sum = ∑ p ∈ Finset.range (sk d), (vv p).toRat := by
      rw [sum_fin_reindex f hfl hfinj (fun i => (ops i).sum) (fun i hi => by simp [hh0 i hi])]
      refine Finset.sum_congr rfl fun p hp => ?_
      have hp' := Finset.mem_range.mp hp
      simp [hfl p hp', hvv p hp' (hfl p hp')]
    have hS2 : ∑ i, ((ops i).map fun w => |w|).sum = ∑ p ∈ Finset.range (sk d), |(vv p).toRat| := by
      rw [sum_fin_reindex f hfl hfinj (fun i => ((ops i).map fun w => |w|).sum)
        (fun i hi => by simp [hh0 i hi])]
      refine Finset.sum_congr rfl fun p hp => ?_
      have hp' := Finset.mem_range.mp hp
      simp [hfl p hp', hvv p hp' (hfl p hp')]
    have hS3 : ∑ i, Multiset.card (ops i) = sk d := by
      rw [sum_fin_reindex f hfl hfinj (fun i => Multiset.card (ops i))
        (fun i hi => by simp [hh0 i hi])]
      have : ∀ p ∈ Finset.range (sk d), (if h : f p < (launchN d).size then
          Multiset.card (ops ⟨f p, h⟩) else 0) = 1 := by
        intro p hp
        have hp' := Finset.mem_range.mp hp
        simp [hfl p hp', hvv p hp' (hfl p hp')]
      rw [Finset.sum_congr rfl this]
      simp
    have hvb : ∀ p, p < sk d →
        |(vv p).toRat - s32 d * partSum d va vb p| ≤ |s32 d| * errPart d va vb p + mulErr d va vb p ∧
        |(vv p).toRat| ≤ |s32 d| * (|partSum d va vb p| + errPart d va vb p) + mulErr d va vb p :=
      fun p hp => ⟨(hpo p hp).2.1, (hpo p hp).2.2⟩
    obtain ⟨hsumle, hroom⟩ := atom_room d va vb (fun p => (vv p).toRat) (fun p hp => (hvb p hp).2) h4
    have hx : (FloatV.ofPat 0 : F32).isFinite = true := FloatV.isFinite_ofPat_zero Format.binary32_regular
    obtain ⟨y, hy, hgood, herr⟩ := replay_err_shared (d := .f32) (a := cellAddr d s t j)
      FloatV.toRat (fun x : F32 => x.isFinite = true) (ρ := 2 ^ (-23 : ℤ)) (α := 2 ^ (-124 : ℤ))
      (B := Format.binary32.maxVal) (by positivity) (by positivity) (ops := ops) hrep
      (fun i => hpair i) hx0 hx (by rw [hS2, hS3]; simpa using hroom)
    rw [hy0] at hy
    obtain rfl := Option.some.inj hy
    rw [hS1, hS2, hS3] at herr
    simp only [FloatV.toRat_ofPat_zero, abs_zero, zero_add] at herr
    exact ⟨hgood, total_bound d hd va vb h3 (fun p => (vv p).toRat) hvb _ herr⟩


/-! ## The claim's `Post` -/

/-- The value of element `n` of a `bfloat16` buffer in a memory (`+0.0` if it is absent). -/
noncomputable def rdB (m : Mem) (b : Buf .bf16) (n : Nat) : BF16 :=
  (m.read .bf16 (b.ptr (n : Int)).addr).getD (FloatV.ofPat 0)

theorem rdB_read {m : Mem} {b : Buf .bf16} {n : Nat} (hv : b.Valid m) (hn : n < b.len) :
    m.read .bf16 (b.ptr (n : Int)).addr = some (rdB m b n) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hn
  simp only [rdB, hv', Option.getD_some]

/-- A finite row and weight row make every finiteness the claim asks for at the weights. -/
theorem wok_of_fin {d : Inst} {lora1 : Nat → Nat → Nat → BF16}
    {lora : Nat → Nat → Nat → Nat → BF16} {s t j k : Nat}
    (h : Claims.LoraShrink.wfin d lora1 lora s t j k) :
    Claims.LoraShrink.wv_ok d lora1 lora s t j k ∧ Claims.LoraShrink.wlift_ok d lora1 lora s t j k := by
  unfold Claims.LoraShrink.wfin at h
  unfold Claims.LoraShrink.wv_ok Claims.LoraShrink.wlift_ok
  by_cases h1 : d.S = 1
  · rw [if_pos h1] at h
    exact ⟨⟨fun _ => h, fun h2 => absurd h1 h2⟩, ⟨fun _ => h, fun h2 => absurd h1 h2⟩⟩
  · rw [if_neg h1] at h
    exact ⟨⟨fun h2 => absurd h2 h1, fun _ => h⟩, ⟨fun h2 => absurd h2 h1, fun _ => h⟩⟩

/-- **The specification.** The generated `Post`: the tensors' values are those read from the initial
memory (the inputs) and from the final one (the output), `Ensures` holds of them, and every byte
outside the output's elements is unchanged. -/
theorem post_of_decomp {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (fin : Mem) (G : List (Fin (launchN d).size × AtomicStep))
    (hQ : ∀ i : Fin (launchN d).size, ∃ m, Q d init i (proj G i) m)
    (hrep : ∃ mA, Replay init (G.map Prod.snd) mA ∧ ∀ x ∈ cellBytes (Cells d), fin x = mA x)
    (hfr : ∀ x, x ∉ cellBytes (Cells d) → fin x = init x) :
    Claims.LoraShrink.Post d init fin := by
  have hcell := fun {s t j : Nat} (hs : s < d.S) (ht : t < d.M) (hj : j < d.R) =>
    cell_post hd hpre fin G hQ hrep hs ht hj
  obtain ⟨inpF, hinpF⟩ : ∃ f : Nat → Nat → BF16, f = fun t k => rdB init d.inp (inpIdx d t k) :=
    ⟨_, rfl⟩
  obtain ⟨lora1F, hlora1F⟩ : ∃ f : Nat → Nat → Nat → BF16,
      f = fun l j k => rdB init d.lora1 (lora1Idx d l j k) := ⟨_, rfl⟩
  obtain ⟨loraF, hloraF⟩ : ∃ f : Nat → Nat → Nat → Nat → BF16,
      f = fun s l j k => rdB init (d.lora s) (loraIdx d s l j k) := ⟨_, rfl⟩
  obtain ⟨outF, houtF⟩ : ∃ f : Nat → Nat → Nat → F32,
      f = fun s t j => (fin.read .f32 (d.out.ptr (outIdx d s t j)).addr).getD (FloatV.ofPat 0) :=
    ⟨_, rfl⟩
  have hS0 := hd.S_pos
  refine ⟨inpF, lora1F, loraF, outF, ?_, ?_, ?_, ?_, ⟨?_⟩, ?_⟩
  · intro i0 i1 h0 h1
    rw [hinpF]
    exact rdB_read hpre.inpV (hd.inp_fits i0 i1 h0 h1)
  · intro h1 i0 i1 i2 h0 h1' h2
    rw [hlora1F]
    exact rdB_read (hpre.2.1 h1) (hd.lora1_fits h1 i0 i1 i2 h0 h1' h2)
  · intro s i1 i2 i3 hs h2 h1 h2' h3
    rw [hloraF]
    exact rdB_read (hpre.2.2.2.2.2.2.2.2.1 s hs h2) (hd.lora_fits s i1 i2 i3 hs h2 h1 h2' h3)
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨y, hy, -⟩ := hcell h0 h1 h2
    rw [houtF]
    show fin.read .f32 (d.out.ptr (outAt d i0 i1 i2)).addr =
      some ((fin.read .f32 (d.out.ptr (outAt d i0 i1 i2)).addr).getD (FloatV.ofPat 0))
    rw [hy]; rfl
  · intro s hs t ht j hj
    obtain ⟨y, hy, hneg, hpos⟩ := hcell hs ht hj
    have hout : outF s t j = y := by
      rw [houtF]
      show (fin.read .f32 (d.out.ptr (outAt d s t j)).addr).getD (FloatV.ofPat 0) = y
      rw [hy]; rfl
    refine ⟨fun h => ?_, fun hnn hfin hdm hvm => ?_⟩
    · rw [hout]; exact hneg h
    · rw [hout]
      -- the row of `inputs` and the weights' row of this element
      have hrowB : ∀ k, Row.rowB d lora1F loraF s t j k = rowB d lora1F loraF s t j k := fun k => rfl
      obtain ⟨hlM1, hlM2⟩ := hd.ad_range t ht
      have hl : (d.adapter t).toNat < d.maxL := by omega
      have hdat : Dat d init s t j (inpF t) (rowB d lora1F loraF s t j) := by
        refine ⟨hnn, fun k hk => ⟨?_, (hfin k hk).1⟩, fun k hk => ⟨?_, ?_⟩, ?_, ?_⟩
        · rw [hinpF]
          exact rdB_read hpre.inpV (hd.inp_fits t k ht hk)
        · unfold rowB wbuf
          by_cases h1 : d.S = 1
          · simp only [if_pos h1]
            rw [hlora1F]
            exact rdB_read (hpre.2.1 h1) (hd.lora1_fits h1 _ j k hl hj hk)
          · simp only [if_neg h1]
            rw [hloraF]
            exact rdB_read (hpre.2.2.2.2.2.2.2.2.1 s hs (by omega))
              (hd.lora_fits s _ j k hs (by omega) hl hj hk)
        · have := (hfin k hk).2
          unfold Claims.LoraShrink.wfin at this
          unfold rowB
          by_cases h1 : d.S = 1
          · rw [if_pos h1] at this ⊢; exact this
          · rw [if_neg h1] at this ⊢; exact this
        · have := hdm.2
          rw [g_dotMag hd] at this
          exact_mod_cast this
        · have := hvm.2.2
          rw [g_vMag hd, g_atomTol hd] at this
          exact_mod_cast this
      obtain ⟨hy1, hy2⟩ := hpos hnn (inpF t) (rowB d lora1F loraF s t j) hdat
      have hscf := hd.sc_fin0.1
      have hdsok : Claims.LoraShrink.dotSum_ok d inpF lora1F loraF s t j := fun k hk =>
        ⟨(hfin k hk).1, (wok_of_fin (hfin k hk).2).1⟩
      have hdmok : Claims.LoraShrink.dotMag_ok d inpF lora1F loraF s t j := fun k hk =>
        ⟨(hfin k hk).1, (wok_of_fin (hfin k hk).2).2⟩
      refine ⟨hy1, hy1, hscf, hdsok, ⟨hscf, hdmok⟩, ?_⟩
      rw [g_dotSum hd, g_tol hd]
      have h2 : |((y.toRat : ℚ) : ℝ) - ((d.scaling.toRat : ℚ) : ℝ) *
          ((dotSum d (inpF t) (rowB d lora1F loraF s t j) : ℚ) : ℝ)| ≤
          ((tol d (inpF t) (rowB d lora1F loraF s t j) : ℚ) : ℝ) := by
        exact_mod_cast hy2
      exact h2
  · intro z hz
    exact hfr z (by rw [cellBytes_eq]; exact hz)

end Claims.LoraShrink.Row
