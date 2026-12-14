import Proof.Walk

/-!
# The launch

Footprints of the programs, their disjointness, and `main`: `correct_of_safe` applied to
`safe_prog`.
-/

namespace Claims.MoeSumReduce

open TVA

/-- The bytes program `i` reads. -/
def R (d : Inst) (i : Nat) : Set Int :=
  Rin d (((launch d).ctx i).pid 0) (((launch d).ctx i).pid 1)

/-- The bytes program `i` writes. -/
def W (d : Inst) (i : Nat) : Set Int :=
  Wout d (((launch d).ctx i).pid 0) (((launch d).ctx i).pid 1)

/-- What program `i` leaves in memory. -/
def Q (d : Inst) (init : Mem) (i : Nat) (m : Mem) : Prop :=
  Qout d init (((launch d).ctx i).pid 0) (((launch d).ctx i).pid 1) m

/-- Every element `rset` names is an element of the tensor `input`. -/
theorem rset_sub_in {d : Inst} (hd : d.ok) {p0 p1 : Nat} : rset d p0 p1 ⊆ inputElems d := by
  rintro j ⟨k, hk, i, hi, hie⟩
  refine ⟨laneT d p0 i, k, laneJ d p1 i, laneT_lt_T hi, hk, laneJ_lt_D hi, ?_⟩
  rw [← hie, inIdx_eq_inputIdx]

/-- Every element `wtile` names is an element of the tensor `output`. -/
theorem wtile_sub_out {d : Inst} (hd : d.ok) {p0 p1 : Nat} : wtile d p0 p1 ⊆ outputElems d := by
  rintro j ⟨i, hi, hie⟩
  refine ⟨laneT d p0 i, laneJ d p1 i, laneT_lt_T hi, laneJ_lt_D hi, ?_⟩
  rw [← hie]
  rfl

/-- The `ℝ` quantities of the claim are the `ℚ` ones of the proof. -/
theorem real_quantities {d : Inst} {init : Mem} {t j : Nat} :
    S d (xv d init) t j = ((refSum d init t j : ℚ) : ℝ) ∧
    A d (xv d init) t j = ((absSum d init t j : ℚ) : ℝ) ∧
    tol d (xv d init) t j = ((tolQ d.K (refSum d init t j) (absSum d init t j) (sigma d).toRat : ℚ) : ℝ) := by
  have hS : S d (xv d init) t j = ((refSum d init t j : ℚ) : ℝ) := by
    unfold S refSum
    push_cast
    rfl
  have hA : A d (xv d init) t j = ((absSum d init t j : ℚ) : ℝ) := by
    unfold A absSum
    push_cast
    rfl
  refine ⟨hS, hA, ?_⟩
  unfold tol tolQ
  rw [hS, hA]
  push_cast
  rfl

/-! ## The host double is finite when its `float32` rounding is -/
theorem qnan_not_fin (s : Bool) (p : Nat) : (FloatV.qNaN s p : F32).isFinite = false := by
  unfold FloatV.qNaN
  have hw : Format.binary32.width = 32 := by decide
  have hsb : Format.binary32.signBit = 2 ^ 31 := by decide
  have hm : Format.binary32.m = 23 := by decide
  have hinf : Format.binary32.infMag = 2139095040 := by decide
  have hp : p % 2 ^ (Format.binary32.m - 1) < 4194304 := by rw [hm]; exact Nat.mod_lt _ (by norm_num)
  generalize hn : Format.binary32.infMag + 2 ^ (Format.binary32.m - 1) + p % 2 ^ (Format.binary32.m - 1) = n
  have hn1 : 2143289344 ≤ n ∧ n < 2147483648 := by rw [hm] at hn hp; omega
  have hmg : Format.binary32.mag n = n := by unfold Format.mag; rw [hsb]; exact Nat.mod_eq_of_lt (by omega)
  have hlt : Format.binary32.setSign s n < 2 ^ Format.binary32.width := by
    unfold Format.setSign; rw [hw, hsb, hmg]; cases s <;> simp <;> omega
  rw [FloatV.isFinite_ofPat hlt, Format.isFinite_setSign]
  have hnan : Format.binary32.isNaN n = true := by
    unfold Format.isNaN Format.expField Format.fracField
    rw [hmg, hm]
    simp only [show Format.binary32.specials = .ieee from rfl, show Format.binary32.e = 8 from rfl]
    simp only [Bool.and_eq_true, beq_iff_eq, bne_iff_ne, ne_eq]
    omega
  unfold Format.isFinite; rw [hnan]; simp

theorem hostF32_fin {c : F64} (h : (FloatV.hostF32 c).isFinite = true) : c.isFinite = true := by
  by_contra hc
  have hc' : c.isFinite = false := by simpa using hc
  unfold FloatV.hostF32 at h
  by_cases hn : c.isNaN = true
  · rw [ite_eq_left hn] at h
    unfold FloatV.nanNarrow at h
    rw [qnan_not_fin] at h; exact absurd h (by simp)
  · rw [ite_eq_right hn] at h
    have := FloatV.isFinite_cvt_of_not_isFinite (g := Format.binary32) (by decide) hc'
    rw [this] at h; exact absurd h (by simp)

/-- **The programs' results give `Post`.** -/
theorem post_of_out {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hout : ∀ t j, t < d.T → j < d.D → ∃ c : BF16,
        fin.read .bf16 (d.output.ptr ((t * d.D + j : Nat) : Int)).addr = some c ∧
        (InRange d init t j → c.isFinite = true ∧
          |c.toRat - (sigma d).toRat * refSum d init t j| ≤
            tolQ d.K (refSum d init t j) (absSum d init t j) (sigma d).toRat))
    (hframe : ∀ z, z ∉ d.output.elems (outputElems d) → fin z = init z) : Post d init fin := by
  obtain ⟨hvi, hvo⟩ := hpre
  let x : Nat → Nat → Nat → BF16 := fun t k j => xv d init t k j
  let o : Nat → Nat → BF16 := fun t j =>
    (fin.read .bf16 (d.output.ptr (outputIdx d t j)).addr).getD default
  have hx : ∀ i0 i1 i2, i0 < d.T → i1 < d.K → i2 < d.D →
      init.read .bf16 (d.input.ptr (inputIdx d i0 i1 i2)).addr = some (x i0 i1 i2) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.input hvi (hd.input_fits i0 i1 i2 h0 h1 h2)
    simp only [x, xv, hv, Option.getD_some]
  have ho : ∀ t j, t < d.T → j < d.D →
      fin.read .bf16 (d.output.ptr (outputIdx d t j)).addr = some (o t j) := by
    intro t j ht hj
    obtain ⟨c, hc, _⟩ := hout t j ht hj
    have hc' : fin.read .bf16 (d.output.ptr (outputIdx d t j)).addr = some c := hc
    simp only [o, hc', Option.getD_some]
  refine ⟨x, o, hx, ho, ⟨?_⟩, hframe⟩
  intro t ht j hj hprem
  obtain ⟨⟨hfin, hAok, hA⟩, hσ32, _, hσA⟩ := hprem
  obtain ⟨hS, hA', hT⟩ := real_quantities (d := d) (init := init) (t := t) (j := j)
  have hInR : InRange d init t j := by
    refine ⟨hfin, hostF32_fin hσ32, hσ32, ?_, ?_⟩
    · have h : ((absSum d init t j : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
        rw [← hA']
        have : ((2 ^ 126 : ℕ) : ℝ) = ((2 ^ 126 : ℚ) : ℝ) := by norm_num
        rw [← this]; exact hA
      exact_mod_cast h
    · have h : |(sigma32 d).toRat| * absSum d init t j ≤ 2 ^ 126 := by
        have h1 : (|(FloatV.hostF32 d.routed_scaling_factor).toReal|) * A d (xv d init) t j ≤
            ((2 ^ 126 : ℕ) : ℝ) := hσA
        rw [hA', FloatV.toReal_eq] at h1
        have h2 : ((|(sigma32 d).toRat| * absSum d init t j : ℚ) : ℝ) ≤ ((2 ^ 126 : ℚ) : ℝ) := by
          push_cast
          exact_mod_cast h1
        exact_mod_cast h2
      exact h
  obtain ⟨c0, hc0, hrest⟩ := hout t j ht hj
  obtain ⟨hcfin, hcerr⟩ := hrest hInR
  have hoc : o t j = c0 := by
    have h1 := ho t j ht hj
    have h2 : fin.read .bf16 (d.output.ptr (outputIdx d t j)).addr = some c0 := hc0
    rw [h2] at h1
    exact (Option.some.inj h1).symm
  have hSok : S_ok d (xv d init) t j := hfin
  have hAok' : A_ok d (xv d init) t j := hfin
  rw [hoc]
  have hrsf := hostF32_fin hσ32
  refine ⟨hcfin, hcfin, hrsf, hSok, ⟨hrsf, hSok, hAok'⟩, ?_⟩
  rw [hS, hT, FloatV.toReal_eq]
  have h := (Rat.cast_le (K := ℝ)).mpr hcerr
  push_cast at h
  have e : d.routed_scaling_factor.toReal = ((sigma d).toRat : ℝ) := rfl
  rw [e]
  exact h

/-- **The claim.** Each program is safe (`safe_prog`), their footprints are pairwise disjoint
(`wtile_disjoint`, and `hd.disj` for the input), and their results give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m)
    (launch_valid hd) ?_ ?_ ?_ ?_
  · -- each program is safe
    intro i
    refine (body_eq d _).symm ▸ ?_
    exact safe_prog d hd hpre ((launch d).ctx (i : Nat))
      (launch_pid0_lt hd (i : Nat)) (launch_pid1_lt hd (i : Nat))
  · -- no program writes another program's footprint
    intro i j hij
    have hne : ((launch d).ctx (i : Nat)).pid 0 ≠ ((launch d).ctx (j : Nat)).pid 0 ∨
        ((launch d).ctx (i : Nat)).pid 1 ≠ ((launch d).ctx (j : Nat)).pid 1 := by
      by_contra h
      push Not at h
      exact hij (Fin.ext (pid_inj hd i.isLt j.isLt h.1 h.2))
    refine Disjoint.union_right ?_ ?_
    · exact hd.output_input_disj.mono (Buf.elems_mono d.output (wtile_sub_out hd))
        (Buf.elems_mono d.input (rset_sub_in hd))
    · exact Buf.elems_disjoint d.output
        (wtile_disjoint hd (launch_pid0_lt hd (i : Nat)) (launch_pid1_lt hd (i : Nat))
          (launch_pid0_lt hd (j : Nat)) (launch_pid1_lt hd (j : Nat)) hne)
  · -- no program reads what it writes
    intro i
    exact hd.output_input_disj.symm.mono (Buf.elems_mono d.input (rset_sub_in hd))
      (Buf.elems_mono d.output (wtile_sub_out hd))
  · -- the programs' results give `Post`
    intro fin hloc hfr
    have hout : ∀ t j, t < d.T → j < d.D → ∃ c : BF16,
        fin.read .bf16 (d.output.ptr ((t * d.D + j : Nat) : Int)).addr = some c ∧
        (InRange d init t j → c.isFinite = true ∧
          |c.toRat - (sigma d).toRat * refSum d init t j| ≤
            tolQ d.K (refSum d init t j) (absSum d init t j) (sigma d).toRat) := by
      intro t j ht hj
      have hM := block_m_pos hd
      have hD := block_d_pos hd
      obtain ⟨m, hQm, hagree⟩ := hloc ⟨t / d.BLOCK_M + gT d * (j / d.BLOCK_DIM), prog_lt hd ht hj⟩
      have hpid0 := prog_pid0 (d := d) hd ht hj
      have hpid1 := prog_pid1 (d := d) hd ht hj
      unfold Q at hQm
      rw [hpid0, hpid1] at hQm
      obtain ⟨c, hc, hcin⟩ := hQm t j ht hj rfl rfl
      refine ⟨c, ?_, hcin⟩
      have hin : (t * d.D + j) ∈ wtile d (t / d.BLOCK_M) (j / d.BLOCK_DIM) :=
        ⟨ownerLane d t j hM hD, owner_en hd ht hj, owner_out hd ht hj⟩
      have hW : Mem.span .bf16 (d.output.ptr ((t * d.D + j : Nat) : Int)).addr ⊆
          W d (t / d.BLOCK_M + gT d * (j / d.BLOCK_DIM)) := by
        intro x hx
        show x ∈ Wout d (((launch d).ctx (t / d.BLOCK_M + gT d * (j / d.BLOCK_DIM))).pid 0)
          (((launch d).ctx (t / d.BLOCK_M + gT d * (j / d.BLOCK_DIM))).pid 1)
        rw [hpid0, hpid1]
        exact Buf.span_sub_elems d.output hin hx
      rw [← hc]
      exact Mem.read_congr (d := .bf16)
        (a := (d.output.ptr ((t * d.D + j : Nat) : Int)).addr)
        (fun x hx => hagree x (Or.inr (hW hx)))
    have hframe : ∀ z, z ∉ d.output.elems (outputElems d) → fin z = init z := by
      intro z hz
      refine hfr z fun i hzi => hz ?_
      exact d.output.elems_mono (wtile_sub_out hd) hzi
    exact post_of_out hd hpre hout hframe

end Claims.MoeSumReduce
