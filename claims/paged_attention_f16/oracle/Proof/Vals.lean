import Claim
import Proof.Flt1
import Proof.Final

/-!
# What a program reads, as numbers

The walk of one program reads memory: this module names the quantities the walk and its numerics
speak about, read from a memory `m` (the values of the cache, the sequence length, the page
of a token, the exact scores and attention over those values). They are value-reading helpers and
per-program facts (`SeqFacts`: what the claim's `assume` gives about one sequence); the claim's own
`Pre` and `Post` are never restated: `Proof.Post` proves the generated `Post` from them.
-/
namespace Claims.PagedAttention

open TVA

/-- `QUERIES_PER_KV`. -/
abbrev qpk (d : Inst) : Nat := d.QUERIES_PER_KV

/-- Element `(p, r, g, e)` of `k_cache` and of `v_cache`: page `p`, row `r`, key/value head `g`. -/
def kvIdx (d : Inst) (p r g e : Nat) : Nat := p * d.stride_kp + r * d.stride_kt + g * d.stride_kh + e

/-- Element `(s, j)` of `block_tables`. -/
def btIdx (d : Inst) (s j : Nat) : Nat := s * d.stride_bs + j

/-- The value of element `i` of a `float16` buffer in memory `m` (`0` when absent). -/
def val16 (m : Mem) (b : Buf .f16) (i : Nat) : ℚ :=
  match m.read .f16 (b.ptr (i : Int)).addr with
  | some x => x.toRat
  | none => 0

/-- The value of element `i` of an `int32` buffer in memory `m` (`0` when absent). -/
def val32 (m : Mem) (b : Buf .i32) (i : Nat) : Int :=
  match m.read .i32 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- Element `i` of a `float16` buffer holds a finite value in memory `m`. -/
def fin16 (m : Mem) (b : Buf .f16) (i : Nat) : Prop :=
  ∃ x : F16, m.read .f16 (b.ptr (i : Int)).addr = some x ∧ x.isFinite = true

/-- Sequence `s`'s length, `seq_lens[s]`, in memory `m`. -/
def seqLenM (d : Inst) (m : Mem) (s : Nat) : Nat := (val32 m d.seq_lens s).toNat

/-- The number of pages the kernel visits for sequence `s`. -/
def nblocksM (d : Inst) (m : Mem) (s : Nat) : Nat := (seqLenM d m s + d.PAGE_SIZE - 1) / d.PAGE_SIZE

/-- The page that holds token `t` of sequence `s`. -/
def pageOfM (d : Inst) (m : Mem) (s t : Nat) : Nat :=
  (val32 m d.block_tables (btIdx d s (t / d.PAGE_SIZE))).toNat

/-- The element of `k_cache` and `v_cache` that holds component `e` of token `t`. -/
def tokElem (d : Inst) (m : Mem) (s h t e : Nat) : Nat :=
  kvIdx d (pageOfM d m s t) (t % d.PAGE_SIZE) (h / qpk d) e

/-- `scale` as a rational number. -/
def sigma (d : Inst) : ℚ := d.scale.toRat

/-- The exact score of the memory's values. -/
def scoreM (d : Inst) (m : Mem) (s h t : Nat) : ℚ :=
  ∑ e ∈ Finset.range d.HEAD_DIM, val16 m d.q (qIdx d s h e) * val16 m d.k_cache (tokElem d m s h t e)

/-- The score's magnitude `Σ_e |q·k|`. -/
def scoreAbsM (d : Inst) (m : Mem) (s h t : Nat) : ℚ :=
  ∑ e ∈ Finset.range d.HEAD_DIM, |val16 m d.q (qIdx d s h e) * val16 m d.k_cache (tokElem d m s h t e)|

/-- The values of sequence `s` and head `h` are covered. -/
def SeqValsM (d : Inst) (m : Mem) (s h : Nat) : Prop :=
  1 ≤ seqLenM d m s ∧
  (∀ e, e < d.HEAD_DIM → fin16 m d.q (qIdx d s h e)) ∧
  (∀ t e, t < seqLenM d m s → e < d.HEAD_DIM →
    fin16 m d.k_cache (tokElem d m s h t e) ∧ fin16 m d.v_cache (tokElem d m s h t e) ∧
      |val16 m d.v_cache (tokElem d m s h t e)| ≤ 2 ^ 15) ∧
  (∀ t, t < seqLenM d m s → sigma d * scoreAbsM d m s h t ≤ 2 ^ 10)

/-- The exact softmax weight of token `t`. -/
noncomputable def weightM (d : Inst) (m : Mem) (s h t : Nat) : ℝ :=
  Real.exp ((sigma d : ℝ) * (scoreM d m s h t : ℝ))

/-- The exact attention output over the memory's values. -/
noncomputable def attnRefM (d : Inst) (m : Mem) (s h e : Nat) : ℝ :=
  (∑ t ∈ Finset.range (seqLenM d m s), weightM d m s h t * (val16 m d.v_cache (tokElem d m s h t e) : ℝ)) /
    ∑ t ∈ Finset.range (seqLenM d m s), weightM d m s h t

/-- The same weighted mean of `|v|`. -/
noncomputable def attnAbsM (d : Inst) (m : Mem) (s h e : Nat) : ℝ :=
  (∑ t ∈ Finset.range (seqLenM d m s), weightM d m s h t * |(val16 m d.v_cache (tokElem d m s h t e) : ℝ)|) /
    ∑ t ∈ Finset.range (seqLenM d m s), weightM d m s h t

/-- The output's tolerance relative to `attnAbs + |attnRef|`: `(9·T/8 + 8·X + 8)·2^-21`. -/
noncomputable def tolAM (T : Nat) (X : ℝ) : ℝ := (9 * (T : ℝ) / 8 + 8 * X + 8) / 2 ^ 21

/-- What the claim's `assume` gives about sequence `s` in memory `m`: its length `n` (`seq_lens[s]`)
is in `[0, max_pages·PAGE_SIZE]` and at most `2^22`, and each block-table entry the kernel reads is
a page below `num_pages`. -/
def SeqFacts (d : Inst) (m : Mem) (s : Nat) : Prop :=
  ∃ n : I32, m.read .i32 (d.seq_lens.ptr (s : Int)).addr = some n ∧ 0 ≤ n.toInt ∧
    n.toInt ≤ ((d.max_pages * d.PAGE_SIZE : Nat) : Int) ∧ n.toInt ≤ 2 ^ 22 ∧
    ∀ j : Nat, ((j * d.PAGE_SIZE : Nat) : Int) < n.toInt →
      ∃ b : I32, m.read .i32 (d.block_tables.ptr (btIdx d s j : Int)).addr = some b ∧
        0 ≤ b.toInt ∧ b.toInt < (d.num_pages : Int)

end Claims.PagedAttention
