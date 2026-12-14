import Claim
import TVA.Proof
import Proof.Facts
import Proof.Walk

/-!
# The proof of `logsigmoid_fwd_bf16`

Program `p` of the grid `cdiv(T, B)` owns the elements `blk d p` (its block of `B` elements of the
flattened tensor, cut at `T`). It reads the elements `xIdx d k` of `x` for `k` in its block and
writes its block of `y`, so the writes of distinct programs are disjoint, and `correct_of_safe`
composes the programs:

1. `Proof/Real.lean`: the arithmetic of one element in the reals (the error of each step and the
   relaxation to `yTol`);
2. `Proof/Lane.lean`: one element from the operations' results (`lane`), with the device facts for
   `tl.exp`, `tl.log` and `/`;
3. `Proof/Walk.lean`: one program, walked line by line (`safe_program`);
4. `main`: the launch is valid, the footprints are disjoint, and the blocks cover `[0, T)`.
-/

namespace Claims.LogsigmoidFwd

open TVA

/-- The blocks of distinct programs are disjoint. -/
theorem blk_disjoint {d : Inst} {p q : Nat} (hpq : p ≠ q) : Disjoint (blk d p) (blk d q) := by
  rw [Set.disjoint_left]
  rintro j ⟨hp1, hp2, -⟩ ⟨hq1, hq2, -⟩
  have e1 : j / d.B = p := Nat.div_eq_of_lt_le hp1 (by rw [Nat.succ_mul]; exact hp2)
  have e2 : j / d.B = q := Nat.div_eq_of_lt_le hq1 (by rw [Nat.succ_mul]; exact hq2)
  exact hpq (e1.symm.trans e2)

/-- Element `k < T` is in the block of program `k / B`, and that program is in the grid. -/
theorem mem_blk {d : Inst} (hd : d.ok) {k : Nat} (hk : k < Tn d) :
    k ∈ blk d (k / d.B) ∧ k / d.B < G d := by
  have hB := B_pos hd
  have h1 := Nat.div_mul_le_self k d.B
  have h2 := Nat.lt_div_mul_add (a := k) hB
  refine ⟨⟨h1, h2, hk⟩, ?_⟩
  apply Nat.lt_of_succ_le
  rw [G, Nat.le_div_iff_mul_le hB, Nat.succ_mul]
  omega

/-- The elements of `y` of a block are elements of the tensor `y`. -/
theorem blk_sub_yElems {d : Inst} (hd : d.ok) (p : Nat) : blk d p ⊆ yElems d := by
  intro k ⟨_, _, hk⟩
  have hD : 0 < d.D := by
    rcases Nat.eq_zero_or_pos d.D with h | h
    · simp [Tn, h] at hk
    · exact h
  have hr : k / d.D < d.N := (Nat.div_lt_iff_lt_mul hD).mpr (by simpa [Tn] using hk)
  refine ⟨k / d.D, k % d.D, hr, Nat.mod_lt k hD, ?_⟩
  simp only [yIdx]
  rw [mul_comm]
  exact (Nat.div_add_mod k d.D).symm

/-- The elements of `x` a block reads are elements of the tensor `x`. -/
theorem blk_sub_xElems {d : Inst} (hd : d.ok) (p : Nat) :
    {j | ∃ k ∈ blk d p, j = xk d k} ⊆ xElems d := by
  rintro j ⟨k, ⟨_, _, hk⟩, rfl⟩
  have hD : 0 < d.D := by
    rcases Nat.eq_zero_or_pos d.D with h | h
    · simp [Tn, h] at hk
    · exact h
  have hr : k / d.D < d.N := (Nat.div_lt_iff_lt_mul hD).mpr (by simpa [Tn] using hk)
  exact ⟨k / d.D, k % d.D, hr, Nat.mod_lt k hD, rfl⟩

/-- **The claim.** Each program is safe on its own block (`safe_program`); the blocks' footprints
are disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hB := B_pos hd
  have hsize : (launch d).size = G d := by simp [launch, G, Tn]
  have hWy : ∀ p, W d p ⊆ d.y.elems (yElems d) := fun p =>
    Buf.elems_mono _ (blk_sub_yElems hd p)
  have hRx : ∀ p, R d p ⊆ d.x.elems (xElems d) := fun p =>
    Buf.elems_mono _ (blk_sub_xElems hd p)
  have hWR : ∀ p q, Disjoint (W d p) (R d q) := fun p q => hd.y_x_disj.mono (hWy p) (hRx q)
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m) ?_
    (fun i => ?_) ?_ ?_ ?_
  · -- the launch is valid
    exact Launch.valid_grid1 hd.grid_x hd.blocks
  · -- program `i`
    have hi : (i : Nat) < G d := hsize ▸ i.isLt
    refine safe_program hd hpre _ hP.expF32 hP.logF32 hP.divFull (hP.mathTotal _ _)
      (hP.mathTotal _ _) (hP.divTotal _) hi _ ?_
    simp only [Launch.ctx, launch, Launch.grid1]
    exact Nat.mod_eq_of_lt (by simpa [G, Tn] using hi)
  · -- no program writes what another reads or writes
    intro i j hij
    refine Disjoint.union_right (hWR i j) (d.y.elems_disjoint (blk_disjoint ?_))
    exact fun h => hij (Fin.ext h)
  · -- no program reads what it writes
    intro i
    exact (hWR i i).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    obtain ⟨-, -, x0, hx0, hA⟩ := hpre
    have hrow : ∀ i j, i < d.N → j < d.D → ∃ c : BF16,
        fin.read .bf16 (d.y.ptr (yIdx d i j)).addr = some c ∧ c.isFinite = true ∧
          |c.toReal - lsRef (x0 i j).toReal / d.temperature.toReal| ≤
            yTol (x0 i j).toReal d.temperature.toReal := by
      intro i j hi hj
      have hk : i * d.D + j < Tn d := by
        have : (i + 1) * d.D ≤ d.N * d.D := Nat.mul_le_mul_right _ hi
        rw [Nat.succ_mul] at this
        unfold Tn
        omega
      obtain ⟨hkb, hkG⟩ := mem_blk hd hk
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨(i * d.D + j) / d.B, hsize ▸ hkG⟩
      obtain ⟨v, hv, c, hc, hcf, hcerr⟩ := hQ _ hkb
      rw [xk_eq hj, hx0 i j hi hj] at hv
      have hvv := Option.some.inj hv
      refine ⟨c, ?_, hcf, ?_⟩
      · show fin.read .bf16 (d.y.ptr ((i * d.D + j : Nat) : Int)).addr = some c
        rw [Mem.read_congr fun x hx => hagree x (Or.inr (Buf.span_sub_elems d.y hkb hx))]
        exact hc
      · rw [← hvv] at hcerr
        exact hcerr
    choose! y hy using hrow
    refine ⟨x0, y, hx0, fun i j hi hj => (hy i j hi hj).1, ⟨fun i hi j hj => ?_⟩,
      fun z hz => hfr z fun i hzi => hz (Buf.elems_mono _ (blk_sub_yElems hd i) hzi)⟩
    obtain ⟨hf, hb⟩ := (hy i j hi hj).2
    exact ⟨hf, (hA.x_range i hi j hj).1, hd.t_fin, hb⟩

end Claims.LogsigmoidFwd
