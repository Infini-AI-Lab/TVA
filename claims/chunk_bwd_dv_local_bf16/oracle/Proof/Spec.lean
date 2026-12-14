import Proof.Consts
import TVA.Proof
import Proof.Setup
import Proof.NumEntry

/-!
# The specifications of the pieces of the tail

What the tail's pieces leave, in terms of the program's lanes `a`, `b` (tokens `pos a`, `pos b`):

* `GOk`: the gate block holds `g[pos l, hv]` at every enabled lane;
* `KFinal`: the `K` loop's accumulator is within `σ·(θ₀·kqMag + 2^-110)` of `σ·kq` at every
  enabled pair `a ≤ b`;
* `AOk`: the rounded matrix is, at every enabled pair `a ≤ b`, an `EntryOk` approximation of the
  exact entry `Aex`, and exactly `+0` elsewhere.

`sum_lanes` turns the claim's sum over the tokens `[p, cend)` into a sum over lanes.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- Entry `(p, j)` of `A`, as a `bfloat16` `x`: finite, within `2^-8·|Aex| + κ·aMag` of the exact
entry, of lifted magnitude at most `(1 + 2^-7)·aMag`. -/
def EntryOk (d : Inst) (V : Vv d) (p j hv : Nat) (x : BF16) : Prop :=
  x.isFinite = true ∧
    |x.toReal - aex d V.q V.k V.g p j hv| ≤ 1 / 2 ^ 8 * |aex d V.q V.k V.g p j hv| + kap * amag d V.q V.k V.g p j hv ∧
    ((Device.liftMag .bf16 x.toRat : ℚ) : ℝ) ≤ (1 + 1 / 2 ^ 7) * amag d V.q V.k V.g p j hv

/-- The gate block: with a gate, each enabled lane holds `g[pos l, hv]`, a finite `float32`. -/
def GOk (d : Inst) (V : Vv d) (r bh : Nat) (b_g : Tensor [d.BT] F32) : Prop :=
  d.useG = true → ∀ l : Fin d.BT, en d V r bh l = true →
    (b_g.get1 l).isFinite = true ∧
      (b_g.get1 l).toRat = (V.g (pos d V r bh l) (hvOf d bh)).toRat

/-- The `K` loop's accumulator at every enabled pair `a ≤ b`. -/
def KFinal (d : Inst) (V : Vv d) (r bh : Nat) (b_A : Tensor [d.BT, d.BT] F32) : Prop :=
  ∀ a b : Fin d.BT, en d V r bh a = true → en d V r bh b = true → a ≤ b →
    (b_A.get2 a b).isFinite = true ∧
      |(b_A.get2 a b).toReal - sig d * kq d V.q V.k (pos d V r bh a) (pos d V r bh b) (hvOf d bh)| ≤
        sig d * (theta0 * kqmag d V.q V.k (pos d V r bh a) (pos d V r bh b) (hvOf d bh) + 1 / 2 ^ 110)

/-- The rounded matrix: `EntryOk` at every enabled pair `a ≤ b`, `+0` at every other lane. -/
def AOk (d : Inst) (V : Vv d) (r bh : Nat) (A : Tensor [d.BT, d.BT] BF16) : Prop :=
  ∀ a b : Fin d.BT,
    (en d V r bh a = true ∧ en d V r bh b = true ∧ a ≤ b →
      EntryOk d V (pos d V r bh a) (pos d V r bh b) (hvOf d bh) (A.get2 a b)) ∧
    (¬ (en d V r bh a = true ∧ en d V r bh b = true ∧ a ≤ b) → A.get2 a b = FloatV.ofPat 0)

/-! ## The claim's sums are sums over lanes -/

/-- The start of the chunk of token `pos l` is the program's first token `pos 0`. -/
theorem chunkStart_pos {d : Inst} (hd : d.ok) (V : Vv d) (r bh : Nat) {l : Nat} (hl : l < d.BT) :
    cstart d V.cu (nOf d V r bh) (pos d V r bh l) = baseOf d V r bh + chkOf d V r bh * d.BT := by
  have hBT := bt_pos hd
  unfold cstart pos baseOf
  have h1 : (((lo d V.cu (nOf d V r bh) + chkOf d V r bh * d.BT + l : Nat) : Int) -
      (lo d V.cu (nOf d V r bh) : Int)).toNat = chkOf d V r bh * d.BT + l := by omega
  rw [h1]
  have h2 : (chkOf d V r bh * d.BT + l) / d.BT = chkOf d V r bh := by
    rw [Nat.mul_comm, Nat.mul_add_div hBT, Nat.div_eq_of_lt hl, Nat.add_zero]
  rw [h2]

/-- **The tokens `[p, cend)` of the claim's sums are the lanes `l' ≥ l` that are enabled.** -/
theorem sum_lanes {d : Inst} (hd : d.ok) (V : Vv d) (r bh : Nat) (l : Fin d.BT) (F : Nat → ℝ) :
    ∑ j ∈ Finset.Ico (pos d V r bh l) (cend d V.cu (nOf d V r bh) (pos d V r bh l)), F j =
      ∑ l' : Fin d.BT, if (l ≤ l' ∧ en d V r bh l' = true) then F (pos d V r bh l') else 0 := by
  rw [← Finset.sum_filter]
  have hcs := chunkStart_pos hd V r bh l.isLt
  have hend : cend d V.cu (nOf d V r bh) (pos d V r bh l) =
      min (baseOf d V r bh + chkOf d V r bh * d.BT + d.BT) (hi d V.cu (nOf d V r bh)) := by
    unfold cend; rw [hcs]
  have hinj : ∀ l₁ l₂ : Fin d.BT, pos d V r bh l₁ = pos d V r bh l₂ → l₁ = l₂ := by
    intro l₁ l₂ h
    unfold pos at h
    exact Fin.ext (by omega)
  have himg : Finset.Ico (pos d V r bh l) (cend d V.cu (nOf d V r bh) (pos d V r bh l)) =
      (Finset.univ.filter (fun l' : Fin d.BT => l ≤ l' ∧ en d V r bh l' = true)).image
        (fun l' : Fin d.BT => pos d V r bh l') := by
    ext j
    rw [Finset.mem_image, Finset.mem_Ico, hend]
    constructor
    · rintro ⟨h1, h2⟩
      have hBT := l.isLt
      obtain ⟨hlt1, hlt2⟩ := lt_min_iff.mp h2
      have hj1 : j - (baseOf d V r bh + chkOf d V r bh * d.BT) < d.BT := by
        unfold pos at h1; omega
      refine ⟨⟨j - (baseOf d V r bh + chkOf d V r bh * d.BT), hj1⟩, ?_, ?_⟩
      · rw [Finset.mem_filter]
        refine ⟨Finset.mem_univ _, ?_, ?_⟩
        · show l.val ≤ j - (baseOf d V r bh + chkOf d V r bh * d.BT)
          unfold pos at h1; omega
        · rw [en_iff]
          show chkOf d V r bh * d.BT + (j - (baseOf d V r bh + chkOf d V r bh * d.BT)) <
            lenOf d V r bh
          unfold lenOf baseOf at *
          unfold pos baseOf at h1
          omega
      · show pos d V r bh (j - (baseOf d V r bh + chkOf d V r bh * d.BT)) = j
        unfold pos at *
        omega
    · rintro ⟨l', hl', rfl⟩
      rw [Finset.mem_filter] at hl'
      obtain ⟨-, h1, h2⟩ := hl'
      rw [en_iff] at h2
      have hBT := l'.isLt
      have h1' : l.val ≤ l'.val := h1
      unfold lenOf at h2
      unfold pos baseOf at *
      refine ⟨by omega, lt_min (by omega) (by omega)⟩
  rw [himg, Finset.sum_image]
  intro a _ b _ h
  exact hinj a b h

end Claims.ChunkBwdDvLocal
