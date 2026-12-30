import Claim
import TVA.Proof
import Proof.Walk

/-!
# The proof of `swiglustep_and_mul_bf16`

Program `n` of the grid `(b, cdiv(d, 1024))` is program `(t, jb) = (n % b, n / b)`: it owns the
columns `jb·1024 ... jb·1024 + 1023` (cut at `d`) of row `t`, reads their gate and up values in
`x` and writes them in `o`. The footprints of distinct programs are disjoint (distinct `(t, c)`
are distinct elements of `o`: `o_inj`; `o` shares no byte with `x`: `o_x_disj`), so
`correct_of_safe` composes the programs:

1. `Proof/Real.lean`: the real-number bounds (the SiLU chain of `tl.sigmoid`, the clamp, the
   product and the rounding);
2. `Proof/Lane.lean`: one lane, from the device facts to `YOk` (`lane`);
3. `Proof/Walk.lean`: one program, walked line by line (both compiled `limit`s), is safe and
   leaves `Q` (`safe_program`);
4. `main` below: the launch is valid, the footprints are disjoint, and the programs' `Q` give
   `Post`.
-/

namespace Claims.SwiglustepAndMul

open TVA

/-- The row and the column block of program `n`. -/
def rowOf (d : Inst) (n : Nat) : Nat := n % d.b
def blkOf (d : Inst) (n : Nat) : Nat := n / d.b % gy d

theorem size_eq (d : Inst) : (launch d).size = d.b * gy d := by
  simp [launch, Launch.size, gy]

/-- A program writes inside `o`'s elements, and reads inside `x`'s. -/
theorem w_sub {d : Inst} (t jb : Nat) (ht : t < d.b) : Wset d t jb ⊆ d.o.elems (oElems d) := by
  refine d.o.elems_mono ?_
  rintro _ ⟨c, ⟨-, -, hc⟩, rfl⟩
  exact ⟨t, c, ht, hc, rfl⟩

theorem r_sub {d : Inst} (t jb : Nat) (ht : t < d.b) : Rset d t jb ⊆ d.x.elems (xElems d) := by
  refine Set.union_subset (d.x.elems_mono ?_) (d.x.elems_mono ?_)
  · rintro _ ⟨c, ⟨-, -, hc⟩, rfl⟩; exact ⟨t, c, ht, by omega, rfl⟩
  · rintro _ ⟨c, ⟨-, -, hc⟩, rfl⟩; exact ⟨t, d.d + c, ht, by omega, rfl⟩

/-- **The claim.** Each program is safe on its own columns (`safe_program`); the footprints are
disjoint, and together the programs give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsize := size_eq d
  -- program `n` is `(n % b, n / b)`, a row below `b` and a block below `gy`
  have hn : ∀ n : Fin (launch d).size, rowOf d n < d.b ∧ blkOf d n = (n : Nat) / d.b ∧
      (n : Nat) / d.b < gy d := by
    intro n
    have h : (n : Nat) < d.b * gy d := lt_of_lt_of_eq n.isLt hsize
    have hb : 0 < d.b := by
      rcases Nat.eq_zero_or_pos d.b with h0 | h0
      · rw [h0, Nat.zero_mul] at h; omega
      · exact h0
    have h2 : (n : Nat) / d.b < gy d := by
      rw [Nat.div_lt_iff_lt_mul hb, Nat.mul_comm]; exact h
    exact ⟨Nat.mod_lt _ hb, Nat.mod_eq_of_lt h2, h2⟩
  have hWR : ∀ n m : Fin (launch d).size,
      Disjoint (Wset d (rowOf d n) (blkOf d n)) (Rset d (rowOf d m) (blkOf d m)) := fun n m =>
    hd.o_x_disj.mono (w_sub _ _ (hn n).1) (r_sub _ _ (hn m).1)
  refine correct_of_safe (fun n => Rset d (rowOf d n) (blkOf d n))
    (fun n => Wset d (rowOf d n) (blkOf d n)) (fun n m => Q d init (rowOf d n) (blkOf d n) m)
    ?_ (fun n => ?_) ?_ ?_ ?_
  · -- the launch is valid
    refine ⟨hd.grid_x, hd.grid_y, by simp [launch], ?_, rfl, rfl, rfl, hd.blocks⟩
    have := hd.grid_size
    simp only [launch, Launch.size] at this ⊢
    simpa using this
  · -- program `n`
    obtain ⟨h1, h2, h3⟩ := hn n
    refine safe_program hP hd hpre h1 (by rw [h2]; exact h3) _ ?_ ?_
    · simp [Launch.ctx, launch, rowOf]
    · simp [Launch.ctx, launch, blkOf, gy]
  · -- no program writes what another reads or writes
    intro n m hnm
    refine Disjoint.union_right (hWR n m) (d.o.elems_disjoint ?_)
    rw [Set.disjoint_left]
    rintro _ ⟨c, ⟨hc1, hc2, hc3⟩, rfl⟩ ⟨c', ⟨hc1', hc2', hc3'⟩, he⟩
    obtain ⟨ht, hc⟩ := hd.o_inj _ _ _ _ (hn m).1 hc3' (hn n).1 hc3 he
    subst hc
    apply hnm
    obtain ⟨-, hbn, -⟩ := hn n
    obtain ⟨-, hbm, -⟩ := hn m
    have hb1 : blkOf d n = blkOf d m := by omega
    apply Fin.ext
    rw [← Nat.div_add_mod (n : Nat) d.b, ← Nat.div_add_mod (m : Nat) d.b]
    simp only [rowOf] at ht
    rw [← hbn, ← hbm, hb1, ht]
  · -- no program reads what it writes
    intro n
    exact (hWR n n).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    obtain ⟨hvx, hvo, xP, hrx, hAs⟩ := hpre
    have hcell : ∀ t, t < d.b → ∀ c, c < d.d → ∃ o : BF16,
        fin.read .bf16 (d.o.ptr (oIdx d t c)).addr = some o ∧ YOk (L d) (xP t c) (xP t (d.d + c)) o := by
      intro t ht c hc
      have hgy : c / 1024 < gy d := by unfold gy; omega
      have hk : (c / 1024) * d.b + t < (launch d).size := by
        rw [hsize]
        have : (c / 1024 + 1) * d.b ≤ gy d * d.b := Nat.mul_le_mul_right _ hgy
        rw [Nat.succ_mul] at this
        rw [Nat.mul_comm (gy d)] at this
        omega
      let n : Fin (launch d).size := ⟨(c / 1024) * d.b + t, hk⟩
      have hb : 0 < d.b := by omega
      have hrow : rowOf d n = t := by
        simp only [rowOf, n]; rw [Nat.mul_comm, Nat.mul_add_mod]; exact Nat.mod_eq_of_lt ht
      have hblk : blkOf d n = c / 1024 := by
        rw [(hn n).2.1]
        simp only [n]
        rw [Nat.mul_comm, Nat.mul_add_div hb, Nat.div_eq_of_lt ht, Nat.add_zero]
      have hcol : c ∈ cols d (c / 1024) := ⟨Nat.div_mul_le_self c 1024, by omega, hc⟩
      obtain ⟨m, hQ, hagree⟩ := hloc n
      rw [hrow, hblk] at hQ hagree
      obtain ⟨a, u, o, ha, hu, ho, hok⟩ := hQ c hcol
      have hxa : xP t c = a := Option.some.inj ((hrx t c ht (by omega)).symm.trans ha)
      have hxu : xP t (d.d + c) = u := Option.some.inj ((hrx t (d.d + c) ht (by omega)).symm.trans hu)
      refine ⟨o, ?_, by rw [hxa, hxu]; exact hok⟩
      rw [Mem.read_congr fun z hz => hagree z (Or.inr (d.o.span_sub_elems
        (show oIdx d t c ∈ (fun c => oIdx d t c) '' cols d (c / 1024) from ⟨c, hcol, rfl⟩) hz))]
      exact ho
    let oF : Nat → Nat → BF16 := fun t c => (fin.read .bf16 (d.o.ptr (oIdx d t c)).addr).getD default
    refine ⟨xP, oF, hrx, ?_, ⟨?_⟩, fun z hz => hfr z fun n hzn => hz (w_sub _ _ (hn n).1 hzn)⟩
    · intro t c ht hc
      obtain ⟨o, ho, -⟩ := hcell t ht c hc
      simp only [oF, ho, Option.getD_some]
    · intro t ht j hj
      obtain ⟨o, ho, hfin, hneg, hpos⟩ := hcell t ht j hj
      have hoF : oF t j = o := by simp only [oF, ho, Option.getD_some]
      have haf := hAs.inputs t ht j (by omega)
      have huf := hAs.inputs t ht (d.d + j) (by omega)
      rw [hoF]
      refine ⟨⟨hfin, fun h => ⟨hfin, ?_⟩⟩, fun h => ⟨hfin, ⟨haf, huf⟩, hpos h.2⟩⟩
      rw [hneg h.2]; simp

end Claims.SwiglustepAndMul
