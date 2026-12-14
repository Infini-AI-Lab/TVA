import Claim
import Proof.Facts
import TVA.Proof

/-!
# `attn_bwd_f16`: the shared definitions of the proof

What a computed `P` or `dS` element is allowed to be (`PGood`, `DSGood`), and the invariant of an
accumulator lane that sums products over a set of processed indices (`Fam`, `AccInv`).
-/

namespace Claims.AttnBwd

open TVA

/-! ## The configuration of `tl.dot` -/

/-- The configuration of every `tl.dot` of the kernel (lines 293, 303, 307, 310, 345, 353, 358):
`float16` operands (each operand is a `float16` tile: a loaded `float16` block, or the result of
`.to(tl.float16)`), a `float32` accumulator (the default `out_dtype`, and the `float32`
accumulators `dk`, `dv`, `dq`), no `input_precision` (the default `tf32`) and no
`max_num_imprecise_acc` (`0`). -/
abbrev dotCfg : DotCfg := { a := .f16, b := .f16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- The computed `float16` `P[n, m]` (line 302) is finite, within `p16Error` of the exact `P[n, m]`,
and its lifted magnitude is at most `p16Lift`. -/
def PGood (d : Inst) (hv : HeadV d) (n m : Nat) (x : F16) : Prop :=
  x.isFinite = true ∧ |x.toReal - pExact d hv.Q hv.K hv.M hv.b n m| ≤ p16Error d hv.Q hv.K hv.M hv.b n m ∧ lm x ≤ p16Lift d hv.Q hv.K hv.M hv.b n m

/-- The computed `float16` `dS[n, m]` (line 309) is finite, within `ds16Error` of the exact
`dS[n, m]`, and its lifted magnitude is at most `ds16Lift`. -/
def DSGood (d : Inst) (hv : HeadV d) (n m : Nat) (x : F16) : Prop :=
  x.isFinite = true ∧ |x.toReal - dsExact d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m| ≤ ds16Error d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m ∧ lm x ≤ ds16Lift d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m

/-- A family of products `coef(r, s) · u(s, j)` summed over `s`: the exact coefficient `wt`, the
error `err` of a computed coefficient, a bound `lb` on its lifted magnitude, and the column values
`u`. The three accumulators of the kernel are `dV` (`P`, `dO`), `dK` (`dS`, `Q`) and `dQ`
(`dS`, `K`). -/
structure Fam where
  /-- The exact coefficient of row `r` and summation index `s`. -/
  wt : Nat → Nat → ℝ
  /-- The error bound of the computed coefficient. -/
  err : Nat → Nat → ℝ
  /-- The bound on the computed coefficient's lifted magnitude. -/
  lb : Nat → Nat → ℝ
  /-- The `float16` value at summation index `s`, column `j`. -/
  u : Nat → Nat → F16

/-- **The invariant of an accumulator** `acc` (rows `rows r`, columns `cols j`) after `t`
accumulation steps over the summation indices `S`: each row has computed coefficients `cv`, finite,
within `err` of `wt` with lifted magnitude within `lb`, and each lane's value is within
`accBound d t (Σ lb·lm u)` of `Σ cv·u`. -/
def AccInv (d : Inst) {M N : Nat} (fam : Fam) (rows : Fin M → Nat) (cols : Fin N → Nat) (S : Finset Nat)
    (t : Nat) (acc : Tensor [M, N] F32) : Prop :=
  ∀ r : Fin M, ∃ cv : Nat → F16,
    (∀ s ∈ S, (cv s).isFinite = true ∧ |(cv s).toReal - fam.wt (rows r) s| ≤ fam.err (rows r) s ∧
      lm (cv s) ≤ fam.lb (rows r) s) ∧
    ∀ j : Fin N, ∃ v : ℚ, DType.val? .f32 (acc.get2 r j) = some v ∧
      |(v : ℝ) - ∑ s ∈ S, (cv s).toReal * (fam.u s (cols j)).toReal| ≤
        accBound d t (∑ s ∈ S, fam.lb (rows r) s * lm (fam.u s (cols j)))

/-- The family of `dV[n, j] = Σ_m P[n, m]·dO[m, j]`. -/
noncomputable def famDV (d : Inst) (hv : HeadV d) : Fam :=
  ⟨pExact d hv.Q hv.K hv.M hv.b, p16Error d hv.Q hv.K hv.M hv.b, p16Lift d hv.Q hv.K hv.M hv.b, fun s j => hv.dO s j⟩

/-- The family of `Σ_m dS[n, m]·Q[m, j]`, the accumulation of `dK`. -/
noncomputable def famDK (d : Inst) (hv : HeadV d) : Fam :=
  ⟨dsExact d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b, ds16Error d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b, ds16Lift d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b, fun s j => hv.q s j⟩

/-- The family of `Σ_n dS[n, m]·K[n, j]`, the accumulation of `dQ` (row `m`, summation index `n`). -/
noncomputable def famDQ (d : Inst) (hv : HeadV d) : Fam :=
  ⟨fun m n => dsExact d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m, fun m n => ds16Error d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m, fun m n => ds16Lift d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b n m,
    fun s j => hv.k s j⟩

/-- The `dV` and `dK` accumulators of the key rows `n0, …, n0 + 127` of head `b`, after `t`
steps over the query rows `S`, for every head whose inputs are in memory `init` and covered. -/
def DkdvInv (d : Inst) (init : Mem) (b n0 : Nat) (S : Finset Nat) (t : Nat)
    (dk dv : Tensor [128, d.HEAD_DIM] F32) : Prop :=
  ∀ hv : HeadV d, hv.Holds d init b → hv.Ok d →
    AccInv d (famDV d hv) (fun i : Fin 128 => n0 + i) (fun j : Fin d.HEAD_DIM => j.val) S t dv ∧
    AccInv d (famDK d hv) (fun i : Fin 128 => n0 + i) (fun j : Fin d.HEAD_DIM => j.val) S t dk

/-- The `dQ` accumulator of the query rows `m0, …, m0 + 127` of head `b`, after `t` steps over
the key rows `S`. -/
def DqInv (d : Inst) (init : Mem) (b m0 : Nat) (S : Finset Nat) (t : Nat)
    (dq : Tensor [128, d.HEAD_DIM] F32) : Prop :=
  ∀ hv : HeadV d, hv.Holds d init b → hv.Ok d →
    AccInv d (famDQ d hv) (fun i : Fin 128 => m0 + i) (fun j : Fin d.HEAD_DIM => j.val) S t dq

end Claims.AttnBwd
