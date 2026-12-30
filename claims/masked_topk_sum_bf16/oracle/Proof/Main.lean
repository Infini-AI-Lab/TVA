import Claim
import TVA.Proof
import Proof.Defs
import Proof.Math
import Proof.Walk

/-!
# `masked_topk_sum_bf16`: the launch

The grid is `(M, cdiv(K, 1024))`: program `i` is `(t, b) = (i % M, i / M % cdiv(K, 1024))`. This
file proves the launch valid, the footprints of distinct programs disjoint (distinct programs
write distinct output elements; no program writes what any program reads: the generated
`out_ids_disj`, `out_inp_disj`), finds the program that owns output element `(t, c)`
(`(t, c / 1024)`), and turns the programs' `Qp` into `Post` (`post_of_out`) with the numbers of
`Proof.Math`.
-/

namespace Claims.MaskedTopkSum

open TVA

/-- The number of column blocks, `cdiv(K, 1024)`. -/
abbrev nb (d : Inst) : Nat := (d.K + 1024 - 1) / 1024

theorem launch_size (d : Inst) : (launch d).size = d.M * nb d := by
  simp [Launch.size, launch, nb]

theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨hd.grid_x, hd.grid_y, by simp [launch], ?_, rfl, rfl, rfl, hd.blocks⟩
  rw [launch_size]
  have := hd.grid_size
  simpa [nb] using this

theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = i % d.M := by
  simp [Launch.ctx, launch]

theorem launch_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = i / d.M % nb d := by
  simp [Launch.ctx, launch, nb]

/-- Every program of the launch is in the grid. -/
theorem ingrid {d : Inst} (i : Fin (launch d).size) :
    InGrid d ((launch d).ctx i) (i % d.M) (i / d.M % nb d) := by
  have hi : (i : Nat) < d.M * nb d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hM : 0 < d.M := Nat.pos_of_ne_zero fun h => by rw [h, Nat.zero_mul] at hi; omega
  have hN : 0 < nb d := Nat.pos_of_ne_zero fun h => by rw [h, Nat.mul_zero] at hi; omega
  exact ⟨launch_pid0 d i, launch_pid1 d i, Nat.mod_lt _ hM, Nat.mod_lt _ hN⟩

/-- Program `i` is safe. -/
theorem safe_i {E : Env} {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (i : Fin (launch d).size) :
    Safe E (Rp d (i % d.M) (i / d.M % nb d)) (Wp d (i % d.M) (i / d.M % nb d))
      (fun _ m => Qp d init (i % d.M) (i / d.M % nb d) m) init ((model d).body ((launch d).ctx i)) := by
  rcases hd.idx_t_dtype with h | h
  · exact safe_prog32 hd h hpre (ingrid i)
  · exact safe_prog64 hd h hpre (ingrid i)

/-! ## Footprints -/

theorem idsRow_sub {d : Inst} {t : Nat} (ht : t < d.M) : idsRow d t ⊆ idsElems d := by
  rintro _ ⟨k, hk, rfl⟩; exact ⟨t, k, ht, hk, rfl⟩

theorem inpTile_sub {d : Inst} {t b : Nat} (ht : t < d.M) : inpTile d t b ⊆ inpElems d := by
  rintro _ ⟨k, c, hk, ⟨-, -, hc⟩, rfl⟩; exact ⟨t, k, c, ht, hk, hc, rfl⟩

theorem outTile_sub {d : Inst} {t b : Nat} (ht : t < d.M) : outTile d t b ⊆ outElems d := by
  rintro _ ⟨c, ⟨-, -, hc⟩, rfl⟩; exact ⟨t, c, ht, hc, rfl⟩

/-- No program writes what any program reads. -/
theorem w_r_disjoint {d : Inst} (hd : d.ok) {t b t' b' : Nat} (ht : t < d.M) (ht' : t' < d.M) :
    Disjoint (Wp d t b) (Rp d t' b') := by
  refine Disjoint.union_right ?_ ?_
  · exact hd.out_ids_disj.mono (d.out.elems_mono (outTile_sub ht)) (d.ids.elems_mono (idsRow_sub ht'))
  · exact hd.out_inp_disj.mono (d.out.elems_mono (outTile_sub ht)) (d.inp.elems_mono (inpTile_sub ht'))

/-- Distinct programs write distinct output elements. -/
theorem outTile_disjoint {d : Inst} {t b t' b' : Nat} (h : t ≠ t' ∨ b ≠ b') :
    Disjoint (outTile d t b) (outTile d t' b') := by
  rw [Set.disjoint_left]
  rintro _ ⟨c, ⟨h1, h2, h3⟩, rfl⟩ ⟨c', ⟨h1', h2', h3'⟩, he⟩
  simp only [outIdx] at he
  have htt : t = t' := by
    rcases Nat.lt_trichotomy t t' with hl | he' | hg
    · have : (t + 1) * d.K ≤ t' * d.K := Nat.mul_le_mul_right _ hl
      rw [Nat.succ_mul] at this; omega
    · exact he'
    · have : (t' + 1) * d.K ≤ t * d.K := Nat.mul_le_mul_right _ hg
      rw [Nat.succ_mul] at this; omega
  subst htt
  rcases h with h | h
  · exact h rfl
  · omega

/-- Two programs of the grid with the same `(t, b)` are the same program. -/
theorem pid_inj {d : Inst} {i j : Fin (launch d).size}
    (h0 : (i : Nat) % d.M = j % d.M) (h1 : (i : Nat) / d.M % nb d = j / d.M % nb d) : i = j := by
  have hi : (i : Nat) < d.M * nb d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hj : (j : Nat) < d.M * nb d := lt_of_lt_of_eq j.isLt (launch_size d)
  have hM : 0 < d.M := Nat.pos_of_ne_zero fun h => by rw [h, Nat.zero_mul] at hi; omega
  have hi' : (i : Nat) / d.M < nb d := Nat.div_lt_of_lt_mul hi
  have hj' : (j : Nat) / d.M < nb d := Nat.div_lt_of_lt_mul hj
  rw [Nat.mod_eq_of_lt hi', Nat.mod_eq_of_lt hj'] at h1
  apply Fin.ext
  rw [← Nat.mod_add_div (i : Nat) d.M, ← Nat.mod_add_div (j : Nat) d.M, h0, h1]

/-- The program `t + M·(c / 1024)` owns output element `(t, c)`. -/
theorem owner {d : Inst} {t c : Nat} (ht : t < d.M) (hc : c < d.K) :
    t + d.M * (c / 1024) < (launch d).size ∧ (t + d.M * (c / 1024)) % d.M = t ∧
      (t + d.M * (c / 1024)) / d.M % nb d = c / 1024 := by
  have hM : 0 < d.M := by omega
  have hcb : c / 1024 < nb d := by
    show c / 1024 < (d.K + 1024 - 1) / 1024
    omega
  refine ⟨?_, ?_, ?_⟩
  · rw [launch_size]
    have : d.M * (c / 1024) + d.M ≤ d.M * nb d := by
      have := Nat.mul_le_mul_left d.M (show c / 1024 + 1 ≤ nb d by omega)
      rwa [Nat.mul_add, Nat.mul_one] at this
    omega
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ht]
  · rw [Nat.add_mul_div_left _ _ hM, Nat.div_eq_of_lt ht, Nat.zero_add, Nat.mod_eq_of_lt hcb]

/-! ## From the programs to `Post` -/

/-- `topk` is at most `10`. -/
theorem topk_le {d : Inst} (hd : d.ok) : d.topk ≤ 10 := by
  rcases hd.topk_const with h | h | h | h | h | h | h <;> omega

/-- The claim's `ids` values: what the initial memory holds. -/
def idsF (d : Inst) (init : Mem) : Nat → Nat → d.idx_t.Val :=
  fun i0 i1 => (init.read d.idx_t (d.ids.ptr (idsIdx d i0 i1)).addr).getD default

/-- The claim's sums are the proof's, cast to `ℝ`. -/
theorem real_S (d : Inst) (init : Mem) (t c : Nat) :
    S d (idsF d init) (xv d init) t c = ((Sp (vld d init t) (fun k => xv d init t k c) d.topk : ℚ) : ℝ) := by
  unfold S Sp
  rw [Finset.sum_filter, Rat.cast_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : vld d init t k = true
  · rw [if_pos (show idx_tInt (idsF d init t k) ≥ 0 from of_decide_eq_true h), if_pos h, FloatV.toReal_eq]
  · rw [if_neg (show ¬ (idx_tInt (idsF d init t k) ≥ 0) from fun h' => h (decide_eq_true h')), if_neg h, Rat.cast_zero]

theorem real_A (d : Inst) (init : Mem) (t c : Nat) :
    A d (idsF d init) (xv d init) t c = ((Ap (vld d init t) (fun k => xv d init t k c) d.topk : ℚ) : ℝ) := by
  unfold A Ap
  rw [Finset.sum_filter, Rat.cast_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h : vld d init t k = true
  · rw [if_pos (show idx_tInt (idsF d init t k) ≥ 0 from of_decide_eq_true h), if_pos h, Rat.cast_abs, FloatV.toReal_eq]
  · rw [if_neg (show ¬ (idx_tInt (idsF d init t k) ≥ 0) from fun h' => h (decide_eq_true h')), if_neg h, Rat.cast_zero]

/-- **The programs' results give `Post`.** -/
theorem post_of_out {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hout : ∀ t c, t < d.M → c < d.K → ∃ o : BF16,
      fin.read .bf16 (d.out.ptr (outIdx d t c)).addr = some o ∧
      FloatV.NaNEq o (FloatV.cvt (fold (vld d init t) (fun k => xv d init t k c) d.topk)))
    (hframe : ∀ z, z ∉ d.out.elems (outElems d) → fin z = init z) : Post d init fin := by
  obtain ⟨hvi, hvx, hvo⟩ := hpre
  let oF : Nat → Nat → BF16 := fun t c => (fin.read .bf16 (d.out.ptr (outIdx d t c)).addr).getD default
  have hids : ∀ i0 i1, i0 < d.M → i1 < d.topk →
      init.read d.idx_t (d.ids.ptr (idsIdx d i0 i1)).addr = some (idsF d init i0 i1) := by
    intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := Buf.read_some d.ids hvi (hd.ids_fits i0 i1 h0 h1)
    simp only [idsF, hv, Option.getD_some]
  have hinp : ∀ i0 i1 i2, i0 < d.M → i1 < d.topk → i2 < d.K →
      init.read .bf16 (d.inp.ptr (inpIdx d i0 i1 i2)).addr = some (xv d init i0 i1 i2) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.inp hvx (hd.inp_fits i0 i1 i2 h0 h1 h2)
    simp only [xv, hv, Option.getD_some]
  have hoF : ∀ t c, t < d.M → c < d.K → ∃ o, fin.read .bf16 (d.out.ptr (outIdx d t c)).addr = some o ∧
      oF t c = o ∧
      FloatV.NaNEq o (FloatV.cvt (fold (vld d init t) (fun k => xv d init t k c) d.topk)) := by
    intro t c ht hc
    obtain ⟨o, h1, h2⟩ := hout t c ht hc
    exact ⟨o, h1, by simp only [oF, h1, Option.getD_some], h2⟩
  refine ⟨idsF d init, xv d init, oF, hids, hinp, fun t c ht hc => ?_, ⟨?_, ?_⟩, hframe⟩
  · obtain ⟨o, h1, h2, -⟩ := hoF t c ht hc
    rw [h2]; exact h1
  · -- the sum
    intro t ht c hc hprem
    obtain ⟨hfin, -, hA⟩ := hprem
    obtain ⟨o, -, ho, hnan⟩ := hoF t c ht hc
    have hfin' : ∀ k, k < d.topk → vld d init t k = true → (xv d init t k c).isFinite = true :=
      fun k hk hv => hfin k hk (of_decide_eq_true hv)
    have hA' : Ap (vld d init t) (fun k => xv d init t k c) d.topk ≤ 2 ^ 126 := by
      rw [real_A] at hA
      have h : ((Ap (vld d init t) (fun k => xv d init t k c) d.topk : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
        have e : ((2 ^ 126 : ℕ) : ℝ) = ((2 ^ 126 : ℚ) : ℝ) := by norm_num
        rw [← e]; exact hA
      exact_mod_cast h
    obtain ⟨hof, herr⟩ := out_bound (vld d init t) (fun k => xv d init t k c) d.topk (topk_le hd)
      hfin' hA' hnan
    rw [ho]
    refine ⟨hof, hof, hfin, ⟨hfin, hfin⟩, ?_⟩
    rw [FloatV.toReal_eq]
    unfold tol
    rw [real_S, real_A]
    have h := (Rat.cast_le (K := ℝ)).mpr herr
    push_cast [mu] at h
    exact h
  · -- no valid slot
    intro t ht c hc hnone
    obtain ⟨o, -, ho, hnan⟩ := hoF t c ht hc
    rw [ho]
    have hz := fold_none (vld d init t) (fun k => xv d init t k c) d.topk fun k hk => by
      have := hnone k hk
      simp only [vld, idv, idsF] at this ⊢
      exact decide_eq_false (by omega)
    rw [hz, cvt_zero] at hnan
    exact hnan

/-- **The claim.** Each program is safe (`safe_prog32`, `safe_prog64`), the footprints are
disjoint, and the programs' results give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => Rp d (i % d.M) (i / d.M % nb d)) (fun i => Wp d (i % d.M) (i / d.M % nb d))
    (fun i m => Qp d init (i % d.M) (i / d.M % nb d) m) (launch_valid hd) (fun i => safe_i hd hpre i)
    ?_ ?_ ?_
  · intro i j hij
    refine Disjoint.union_right (w_r_disjoint hd (ingrid i).t_lt (ingrid j).t_lt) ?_
    refine d.out.elems_disjoint (outTile_disjoint ?_)
    by_contra h
    push Not at h
    exact hij (pid_inj h.1 h.2)
  · intro i
    exact (w_r_disjoint hd (ingrid i).t_lt (ingrid i).t_lt).symm
  · intro fin hloc hfr
    refine post_of_out hd hpre (fun t c ht hc => ?_) fun z hz => hfr z fun i hzi =>
      hz (d.out.elems_mono (outTile_sub (ingrid i).t_lt) hzi)
    obtain ⟨hlt, h0, h1⟩ := owner (d := d) ht hc
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨_, hlt⟩
    simp only at hQ hagree
    rw [h0, h1] at hQ hagree
    have hcol : c ∈ colset d (c / 1024) := ⟨by omega, by omega, hc⟩
    obtain ⟨o, ho, hn⟩ := hQ c hcol
    refine ⟨o, ?_, hn⟩
    rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.out.span_sub_elems
      (show outIdx d t c ∈ outTile d t (c / 1024) from ⟨c, hcol, rfl⟩) hx))]
    exact ho

end Claims.MaskedTopkSum
