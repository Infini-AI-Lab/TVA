import Claim
import TVA.Proof
import Proof.Walk

/-!
# The proof of `relu2_fp8_quant_bf16`

Program `p` of the grid owns the elements `blk d p` (its block of `BLOCK_SIZE` elements, cut at
`n`). It reads them in `x` and the one element of `scale`, and writes them in `out`, so the
footprints of distinct programs are disjoint, and `correct_of_safe` composes the programs.

- `Proof.Pat`: facts about IEEE patterns (a rounding to nearest is never NaN in `float32` or
  `bfloat16`, signs, two values with the same nonzero value are equal);
- `Proof.Clamp`: the clamp to `[-448, 448]` is finite whatever the quotient is, and changes
  nothing in the fp8 value of a quotient that is not NaN;
- `Proof.Elem`: one element meets the five clauses (`elem`), from the reciprocal's bound
  (`Device.DivFull`) and the saturating conversion (`Device.CvtSatF32E4m3`);
- `Proof.Walk`: one program, walked line by line (`safe_program`);
- `main`: the launch is valid, the footprints are disjoint, and the blocks cover `[0, n)`.
-/

namespace Claims.Relu2Fp8Quant

open TVA

/-- The blocks of distinct programs are disjoint. -/
theorem blk_disjoint {d : Inst} {p q : Nat} (hpq : p ≠ q) : Disjoint (blk d p) (blk d q) := by
  rw [Set.disjoint_left]
  rintro j ⟨hp1, hp2, -⟩ ⟨hq1, hq2, -⟩
  have hB : 0 < d.BLOCK_SIZE := by omega
  have e1 : j / d.BLOCK_SIZE = p := Nat.div_eq_of_lt_le hp1 (by rw [Nat.succ_mul]; exact hp2)
  have e2 : j / d.BLOCK_SIZE = q := Nat.div_eq_of_lt_le hq1 (by rw [Nat.succ_mul]; exact hq2)
  exact hpq (e1.symm.trans e2)

/-- A block lies in each generated element set (`xElems`, `outElems`: the elements `< n`). -/
theorem blk_sub_x {d : Inst} (p : Nat) : blk d p ⊆ xElems d := fun j h => ⟨j, h.2.2, rfl⟩
theorem blk_sub_o {d : Inst} (p : Nat) : blk d p ⊆ outElems d := fun j h => ⟨j, h.2.2, rfl⟩
theorem sub_scale {d : Inst} : ({0} : Set Nat) ⊆ scaleElems d := by
  rintro j rfl; exact ⟨0, by omega, rfl⟩

/-- Element `j < n` is in the block of program `j / B`, and that program is in the grid. -/
theorem mem_blk {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.n) :
    j ∈ blk d (j / d.BLOCK_SIZE) ∧ j / d.BLOCK_SIZE < G d := by
  obtain ⟨e, he⟩ := (blocks_facts hd).1
  have hB : 0 < d.BLOCK_SIZE := by rw [he]; positivity
  have h1 := Nat.div_mul_le_self j d.BLOCK_SIZE
  have h2 := Nat.lt_div_mul_add (a := j) hB
  refine ⟨⟨h1, h2, hj⟩, ?_⟩
  apply Nat.lt_of_succ_le
  rw [G, Nat.le_div_iff_mul_le hB, Nat.succ_mul]
  omega

/-- **The claim.** Each program is safe on its own block (`safe_program`); the blocks' footprints
are disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hB : 0 < d.BLOCK_SIZE := by obtain ⟨e, he⟩ := (blocks_facts hd).1; rw [he]; positivity
  have hsize : (launch d).size = G d := by simp [launch, G]
  have hW : ∀ p, W d p ⊆ d.out.elems (outElems d) := fun p => d.out.elems_mono (blk_sub_o p)
  have hRx : ∀ p, d.x.elems (blk d p) ⊆ d.x.elems (xElems d) := fun p => d.x.elems_mono (blk_sub_x p)
  have hRs : d.scale.elems {0} ⊆ d.scale.elems (scaleElems d) := d.scale.elems_mono sub_scale
  have hWR : ∀ p q, Disjoint (W d p) (R d q) := fun p q =>
    Disjoint.union_right (hd.out_x_disj.mono (hW p) (hRx q)) (hd.out_scale_disj.mono (hW p) hRs)
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m) ?_
    (fun i => ?_) ?_ ?_ ?_
  · -- the launch is valid
    refine Launch.valid_grid1 ?_ ?_
    · show (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE < 2 ^ 31
      rw [Nat.div_lt_iff_lt_mul hB]
      have := hd.n_int32
      omega
    · exact hd.blocks
  · -- program `i`
    have hi : (i : Nat) < G d := hsize ▸ i.isLt
    refine safe_program hd hpre _ hP hi _ ?_
    simp only [Launch.ctx, launch, Launch.grid1]
    exact Nat.mod_eq_of_lt (by simpa [G] using hi)
  · -- no program writes what another reads or writes
    intro i j hij
    refine Disjoint.union_right (hWR i j) (d.out.elems_disjoint (blk_disjoint ?_))
    exact fun h => hij (Fin.ext h)
  · -- no program reads what it writes
    intro i
    exact (hWR i i).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    have key : ∀ j, j < d.n → ∃ (xb : BF16) (s : F32) (o : F8E4),
        init.read .bf16 (d.x.ptr j).addr = some xb ∧ init.read .f32 (d.scale.ptr 0).addr = some s ∧
        fin.read .f8e4nv (d.out.ptr j).addr = some o ∧ ElemPost xb s o := by
      intro j hj
      obtain ⟨hjb, hjG⟩ := mem_blk hd hj
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨j / d.BLOCK_SIZE, hsize ▸ hjG⟩
      obtain ⟨a, b, c, ha, hb, hc, hab⟩ := hQ j hjb
      refine ⟨a, b, c, ha, hb, ?_, hab⟩
      rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.out.span_sub_elems hjb hx))]
      exact hc
    obtain ⟨s0, hs0⟩ : ∃ s0 : F32, init.read .f32 (d.scale.ptr 0).addr = some s0 :=
      d.scale.read_some hpre.2.1 (scale_len hd)
    let pickx := fun (j : Nat) => (init.read .bf16 (d.x.ptr j).addr).getD default
    let picko := fun (j : Nat) => (fin.read .f8e4nv (d.out.ptr j).addr).getD default
    refine ⟨pickx, fun _ => s0, picko, ?_, ?_, ?_, ?_,
      fun z hz => hfr z fun i hzi => hz (hW i hzi)⟩
    · intro j hj; obtain ⟨a, b, c, ha, -⟩ := key j hj; simp only [pickx, xIdx, ha, Option.getD_some]
    · intro j hj
      have : j = 0 := by omega
      subst this; exact hs0
    · intro j hj; obtain ⟨a, b, c, -, -, hc, -⟩ := key j hj; simp only [picko, outIdx, hc, Option.getD_some]
    · have hE : ∀ j, j < d.n → ElemPost (pickx j) s0 (picko j) := by
        intro j hj
        obtain ⟨a, b, c, ha, hb, hc, hab⟩ := key j hj
        rw [hs0] at hb; cases hb
        simpa only [pickx, picko, ha, hc, Option.getD_some] using hab
      exact ⟨fun i hi => (hE i hi).1, fun i hi => (hE i hi).2.1, fun i hi => (hE i hi).2.2.1,
        fun i hi => (hE i hi).2.2.2.1, fun i hi => (hE i hi).2.2.2.2⟩

end Claims.Relu2Fp8Quant
