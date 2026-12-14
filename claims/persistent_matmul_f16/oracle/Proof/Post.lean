import Claim
import TVA.Proof
import Proof.Geometry

/-!
# From the programs' results to `Post`.
-/

set_option maxRecDepth 8000

namespace Claims.PersistentMatmul

open TVA

/-- The `ℝ` quantities of the claim are the `ℚ` ones of the proof. -/
theorem real_quantities {d : Inst} {a b : Nat → Nat → F16} {i j : Nat} :
    S d a b i j = ((dotSum (a i) (fun k => b k j) d.K : ℚ) : ℝ) ∧
    accmag d a b i j = ((accMag (a i) (fun k => b k j) d.K : ℚ) : ℝ) ∧
    tol d a b i j = ((tolQ (a i) (fun k => b k j) d.K : ℚ) : ℝ) := by
  have hprod : ∀ e, prod d a b i j e = ((prodV (a i) (fun k => b k j) d.K e : ℚ) : ℝ) := by
    intro e
    unfold prod prodV
    split_ifs
    · push_cast; rfl
    · simp
  have hlift : ∀ e, lift d a b i j e = ((liftV (a i) (fun k => b k j) d.K e : ℚ) : ℝ) := by
    intro e
    unfold lift liftV
    split_ifs
    · push_cast; rfl
    · simp
  have hpart : ∀ t, part d a b i j t = ((partSum (prodV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
    intro t
    unfold part partSum
    push_cast
    exact Finset.sum_congr rfl (fun e _ => hprod e)
  have hstep : ∀ t, stepmag d a b i j t = ((stepMag (liftV (a i) (fun k => b k j) d.K) t : ℚ) : ℝ) := by
    intro t
    unfold stepmag stepMag
    push_cast
    rw [← Fin.sum_univ_eq_sum_range (fun k => lift d a b i j (64 * t + k)) 64]
    exact Finset.sum_congr rfl (fun k _ => hlift _)
  have hsteps : steps d = stepsK d.K := by unfold steps stepsK; omega
  have hS : S d a b i j = ((dotSum (a i) (fun k => b k j) d.K : ℚ) : ℝ) := by
    unfold S dotSum
    push_cast
    rfl
  have hP : accmag d a b i j = ((accMag (a i) (fun k => b k j) d.K : ℚ) : ℝ) := by
    unfold accmag accMag
    rw [hsteps]
    push_cast
    exact Finset.sum_congr rfl (fun t _ => by rw [hpart, hstep])
  refine ⟨hS, hP, ?_⟩
  unfold tol tolQ
  rw [hP]
  push_cast
  norm_num

/-- **The programs' results give `Post`.** -/
theorem post_of_tiles {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qd d init i m ∧
      ∀ x ∈ Rd d init i ∪ Wr d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wr d init i) → fin x = init x) :
    Post d init fin := by
  have hres : (∀ i j, i < d.M → j < d.N → ElemFacts d init fin i j) ∧
      ∀ z, z ∉ d.c.elems (cElems d) → fin z = init z := by
    refine ⟨fun i j hi hj => ?_, fun z hz => ?_⟩
    · -- the element `(i, j)` is in the tile of one trip of one program
      have hi' : i < d.M := hi
      have hj' : j < d.N := hj
      obtain ⟨t, ht, hmem⟩ := exists_tile hd hi' hj'
      obtain ⟨p, t', hp, htc, hpt⟩ := exists_trip hd ht
      rw [← hpt] at ht hmem
      have hp' : p < (launch d).size := by
        rw [launch_size]; exact hp
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨p, hp'⟩
      obtain ⟨a, b, ha, hb, he⟩ := hmem
      have hrow : pm d (p + t' * d.NUM_SMS) * 128 + a < d.M := by
        have := M_eq hd; have := pm_lt hd ht; omega
      have hcol : pn d (p + t' * d.NUM_SMS) * 256 + b < d.N := by
        have := N_eq hd; have := pn_lt hd ht; omega
      obtain ⟨h1, h2⟩ := hd.c_inj i j _ _ hi hj hrow hcol he
      have hspec := hQ t' htc a b ha hb
      rw [← h1, ← h2] at hspec
      obtain ⟨c, hc, hrest⟩ := hspec
      refine ⟨c, ?_, hrest⟩
      have hcong : fin.read .f16 (d.c.ptr ↑((pm d (p + t' * d.NUM_SMS) * 128 + a) * d.stride_cm +
          (pn d (p + t' * d.NUM_SMS) * 256 + b) * d.stride_cn)).addr =
          m.read .f16 (d.c.ptr ↑((pm d (p + t' * d.NUM_SMS) * 128 + a) * d.stride_cm +
            (pn d (p + t' * d.NUM_SMS) * 256 + b) * d.stride_cn)).addr :=
        Mem.read_congr fun x hx => hagree x (Or.inr ⟨t', htc,
          Buf.span_sub_elems (b := d.c) (S := tileOf d (p + t' * d.NUM_SMS))
            (hj := ⟨a, b, ha, hb, rfl⟩) hx⟩)
      rw [he]
      exact hcong.trans (by simpa only [he] using hc)
    · exact hfr z fun i => fun hzi => hz (Wr_sub_cIdx hd hzi)
  obtain ⟨hout, hframe⟩ := hres
  obtain ⟨hva, hvb, _⟩ := hpre
  let a : Nat → Nat → F16 := fun i k => (init.read .f16 (d.a.ptr (aIdx d i k)).addr).getD default
  let b : Nat → Nat → F16 := fun k j => (init.read .f16 (d.b.ptr (bIdx d k j)).addr).getD default
  let c : Nat → Nat → F16 := fun i j => (fin.read .f16 (d.c.ptr (cIdx d i j)).addr).getD default
  have ha : ∀ i k, i < d.M → k < d.K → init.read .f16 (d.a.ptr (aIdx d i k)).addr = some (a i k) := by
    intro i k hi hk
    obtain ⟨v, hv⟩ := Buf.read_some d.a hva (hd.a_fits i k hi hk)
    simp only [a, hv, Option.getD_some]
  have hb : ∀ k j, k < d.K → j < d.N → init.read .f16 (d.b.ptr (bIdx d k j)).addr = some (b k j) := by
    intro k j hk hj
    obtain ⟨v, hv⟩ := Buf.read_some d.b hvb (hd.b_fits k j hk hj)
    simp only [b, hv, Option.getD_some]
  have hc : ∀ i j, i < d.M → j < d.N →
      fin.read .f16 (d.c.ptr (cIdx d i j)).addr = some (c i j) := by
    intro i j hi hj
    obtain ⟨cj, hcj, _⟩ := hout i j hi hj
    have h : fin.read .f16 (d.c.ptr (cIdx d i j)).addr = some cj := hcj
    simp only [c, h, Option.getD_some]
  refine ⟨a, b, c, ha, hb, hc, ⟨?_⟩, hframe⟩
  intro i hi j hj hfin
  obtain ⟨cj, hcj, hrest⟩ := hout i j hi hj
  have hcc : c i j = cj := by
    have h1 := hc i j hi hj
    have h2 : fin.read .f16 (d.c.ptr (cIdx d i j)).addr = some cj := hcj
    rw [h2] at h1
    exact (Option.some.inj h1).symm
  obtain ⟨v, hvfin, htol, hnan, hroom⟩ := hrest (a i) (fun k => b k j)
    (fun k hk => ⟨ha i k hi hk, (hfin k hk).1⟩) (fun k hk => ⟨hb k j hk hj, (hfin k hk).2⟩)
  obtain ⟨hS, hP, hT⟩ := real_quantities (d := d) (a := a) (b := b) (i := i) (j := j)
  have hSok : S_ok d a b i j := hfin
  have hPok : accmag_ok d a b i j := fun t _ =>
    ⟨fun e _ he => hfin e he, fun k _ he => hfin _ he⟩
  have hTok : tol_ok d a b i j := hPok
  refine ⟨v, ⟨⟨hvfin, hvfin, hSok, hTok, ?_⟩, ?_⟩, ?_⟩
  · rw [hS, hT, FloatV.toReal_eq]
    exact_mod_cast htol
  · rw [hcc]
    exact hnan.symm
  · rintro ⟨_, _, hmax⟩
    have hmax' : |dotSum (a i) (fun k => b k j) d.K| + tolQ (a i) (fun k => b k j) d.K ≤
        Format.binary16.maxVal := by
      rw [hS, hT] at hmax
      exact_mod_cast hmax
    obtain ⟨hcfin, hcerr⟩ := hroom hmax'
    rw [hcc]
    refine ⟨hcfin, hcfin, hSok, hTok, ?_⟩
    rw [hS, hT, FloatV.toReal_eq]
    rw [Format.binary16_u, Format.binary16_eta] at hcerr
    have h := (Rat.cast_le (K := ℝ)).mpr hcerr
    push_cast at h
    exact h

end Claims.PersistentMatmul
