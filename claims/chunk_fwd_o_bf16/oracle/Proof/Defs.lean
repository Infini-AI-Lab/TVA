import Proof.Consts
import TVA.Proof

/-!
# `chunk_fwd_o_bf16`: what one program owns, reads and leaves

* `Geo`: the scalars a program computes in lines 108–121 (its value block, head, chunk, flat start
  of the sequence and its length), and `Geo.Ok`, how they relate to the chunk `r` of the claim;
* the padded sums of the dots (`qPad`, `kPad`, `hPad`, `SQ`, `MQ`, `SA`, `MA`) the loop's
  invariant follows (a lane past `K` is the masked `+0`), over the values `V.q`, `V.k`, `V.hh`
  the program reads;
* `OkO`, `OkA`: the parts of `InRange` one dot needs;
* the footprints `Rs` (the elements of every input tensor) and `Wg` (the program's tile of `o`)
  and the post-condition `Qg`, stated with the generated `InRange`, `ref`, `tol`.
-/

namespace Claims.ChunkFwdO

open TVA

noncomputable section

/-! ## The generated quantities at the values a launch reads -/

section Gen
variable {d : Inst} (V : Vv d)

/-- The generated `InRange` at the launch's values. -/
abbrev Vv.InRange (r t j e : Nat) : Prop :=
  Claims.ChunkFwdO.InRange d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e
/-- The generated `ref` at the launch's values. -/
noncomputable abbrev Vv.ref (r t j e : Nat) : ℝ :=
  Claims.ChunkFwdO.ref d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e
/-- The generated `tol` at the launch's values. -/
noncomputable abbrev Vv.tol (r t j e : Nat) : ℝ :=
  Claims.ChunkFwdO.tol d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e
/-- The generated `gate`. -/
noncomputable abbrev Vv.gate (r t j : Nat) : ℝ := Claims.ChunkFwdO.gate d V.g V.gg V.cu V.ci r t j
/-- The generated `wgt`. -/
noncomputable abbrev Vv.wgt (r t s j : Nat) : ℝ := Claims.ChunkFwdO.wgt d V.g V.gg r t s j
/-- The generated `gamErr`. -/
noncomputable abbrev Vv.gamErr (j : Nat) : ℝ := Claims.ChunkFwdO.gamErr d V.gg j
/-- The generated `QS`. -/
noncomputable abbrev Vv.QS (r t j e : Nat) : ℝ := Claims.ChunkFwdO.QS d V.q V.h r t j e
/-- The generated `PQS`. -/
noncomputable abbrev Vv.PQS (r t j e : Nat) : ℝ := Claims.ChunkFwdO.PQS d V.q V.h r t j e
/-- The generated `Aqk`. -/
noncomputable abbrev Vv.Aqk (t s j : Nat) : ℝ := Claims.ChunkFwdO.Aqk d V.q V.k t s j
/-- The generated `PA`. -/
noncomputable abbrev Vv.PA (t s j : Nat) : ℝ := Claims.ChunkFwdO.PA d V.q V.k t s j
/-- The generated `Mabs`. -/
noncomputable abbrev Vv.Mabs (r t j e : Nat) : ℝ :=
  Claims.ChunkFwdO.Mabs d V.q V.k V.v V.g V.gg V.cu V.ci r t j e
/-- The generated `Mag`. -/
noncomputable abbrev Vv.Mag (r t j e : Nat) : ℝ :=
  Claims.ChunkFwdO.Mag d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e
/-- The generated `Flo`. -/
noncomputable abbrev Vv.Flo (r t j e : Nat) : ℝ :=
  Claims.ChunkFwdO.Flo d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e

/-! ## The rational values the dots' invariants use -/

/-- `q[t, i, x]`, `k[t, i, x]`, `v[t, j, e]`, `g[t, j]` as rationals. -/
def qAt (t i x : Nat) : ℚ := (V.q t i x).toRat
def kAt (t i x : Nat) : ℚ := (V.k t i x).toRat
def vAt (t j e : Nat) : ℚ := (V.v t j e).toRat
def gAt (t j : Nat) : ℚ := (V.g t j).toRat
/-- Chunk `r`'s state `S_r[j, x, e]` as a rational. -/
def hAt (r j x e : Nat) : ℚ := (V.hh r j x e).toRat

/-- The inter-chunk dot `Σ_x q[t, qh j, x] · S_r[j, x, e]` and its lifted magnitude (rationals). -/
def QSq (r t j e : Nat) : ℚ :=
  ∑ x ∈ Finset.range d.K, qAt V t (qh d j) x * hAt V r j x e
def PQSq (r t j e : Nat) : ℚ :=
  ∑ x ∈ Finset.range d.K, L (qAt V t (qh d j) x) * L (hAt V r j x e)

/-- The score `Σ_x q[t, qh j, x] · k[s, qh j, x]` and its lifted magnitude (rationals). -/
def Aqkq (t s j : Nat) : ℚ :=
  ∑ x ∈ Finset.range d.K, qAt V t (qh d j) x * kAt V s (qh d j) x
def PAq (t s j : Nat) : ℚ :=
  ∑ x ∈ Finset.range d.K, L (qAt V t (qh d j) x) * L (kAt V s (qh d j) x)

/-- The generated sums are these rationals, cast. -/
theorem QS_eq (r t j e : Nat) : V.QS r t j e = ((QSq V r t j e : ℚ) : ℝ) := by
  unfold Vv.QS Claims.ChunkFwdO.QS QSq qAt hAt Claims.ChunkFwdO.hh Vv.hh
  push_cast
  refine Finset.sum_congr rfl fun x _ => ?_
  split <;> rfl

theorem PQS_eq (r t j e : Nat) : V.PQS r t j e = ((PQSq V r t j e : ℚ) : ℝ) := by
  unfold Vv.PQS Claims.ChunkFwdO.PQS PQSq qAt hAt Claims.ChunkFwdO.lhh Vv.hh L
  push_cast
  refine Finset.sum_congr rfl fun x _ => ?_
  split <;> rfl

theorem Aqk_eq (t s j : Nat) : V.Aqk t s j = ((Aqkq V t s j : ℚ) : ℝ) := by
  unfold Vv.Aqk Claims.ChunkFwdO.Aqk Aqkq qAt kAt
  push_cast
  rfl

theorem PA_eq (t s j : Nat) : V.PA t s j = ((PAq V t s j : ℚ) : ℝ) := by
  unfold Vv.PA Claims.ChunkFwdO.PA PAq qAt kAt L
  push_cast
  rfl

end Gen

/-! ## The scalars of a program -/

/-- The scalars of lines 108–121 as naturals: `i_v`, `i_h`, `i_tg`, `i_t`, `bos`, `T`. -/
structure Geo where
  iv : Nat
  ih : Nat
  itg : Nat
  it : Nat
  bos : Nat
  Tn : Nat

namespace Geo

/-- The flat index of the program's first token, `bos + 64·i_t`. -/
def lo (g : Geo) : Nat := g.bos + BT * g.it

/-- Local row `i` of the program's tile is a token of its sequence (`m_t`). -/
def rowOk (g : Geo) (i : Nat) : Prop := g.it * BT + i < g.Tn

/-- Local column `c` of the tile is a value column (`o_v < V`). -/
def colOk (d : Inst) (g : Geo) (c : Nat) : Prop := g.iv * d.bk + c < d.V

instance (g : Geo) (i : Nat) : Decidable (g.rowOk i) :=
  inferInstanceAs (Decidable (g.it * BT + i < g.Tn))

instance (d : Inst) (g : Geo) (c : Nat) : Decidable (g.colOk d c) :=
  inferInstanceAs (Decidable (g.iv * d.bk + c < d.V))

end Geo

/-- The scalars of a program of chunk `r`: `r` is a chunk of the batch, `i_tg = r`, `bos + 64·i_t`
is the chunk's first token, and its tokens end where the sequence does; the program's value block
and head exist; the sequence lies in the batch. -/
structure Geo.Ok {d : Inst} (V : Vv d) (g : Geo) (r : Nat) : Prop where
  r_lt : r < nrows d
  itg_eq : g.itg = r
  lo_eq : V.rowLo r = g.lo
  hi_eq : V.rowHi r = min (g.lo + BT) (g.bos + g.Tn)
  start_lt : g.it * BT < g.Tn
  ih_lt : g.ih < d.HV
  iv_lt : g.iv * d.bk < d.V
  end_le : g.bos + g.Tn ≤ d.B * d.T

section Pad
variable {d : Inst} (V : Vv d)

/-! ## Padded sums -/

/-- `q[t, qh j, x]` for `x < K`, and the masked lane's `+0` past `K`. -/
def qPad (t j x : Nat) : ℚ := if x < d.K then qAt V t (qh d j) x else 0

/-- `k[s, qh j, x]` for `x < K`, and `+0` past `K`. -/
def kPad (s j x : Nat) : ℚ := if x < d.K then kAt V s (qh d j) x else 0

/-- `S_r[j, x, e]` for `x < K`, and `+0` past `K`. -/
def hPad (r j e x : Nat) : ℚ := if x < d.K then hAt V r j x e else 0

/-- The first `n` terms of the inter-chunk dot. -/
def SQ (r t j e n : Nat) : ℚ :=
  ∑ x ∈ Finset.range n, qPad V t j x * hPad V r j e x

/-- The first `n` terms' lifted magnitude. -/
def MQ (r t j e n : Nat) : ℚ :=
  ∑ x ∈ Finset.range n, L (qPad V t j x) * L (hPad V r j e x)

/-- The first `n` terms of the score `q[t]·k[s]`. -/
def SA (t s j n : Nat) : ℚ :=
  ∑ x ∈ Finset.range n, qPad V t j x * kPad V s j x

/-- The first `n` terms' lifted magnitude. -/
def MA (t s j n : Nat) : ℚ :=
  ∑ x ∈ Finset.range n, L (qPad V t j x) * L (kPad V s j x)

end Pad

/-- The per-trip relative constant of the loop's dots: `relDot16 BK`. -/
def rhoK (d : Inst) : ℚ := Device.relDot16 d.bk

/-- The per-trip absolute constant of the loop's dots: `absDot16 BK`. -/
def alphaK (d : Inst) : ℚ := Device.absDot16 d.bk

/-- The number of trips of the loop, `cdiv(K, BK)`. -/
def nK (d : Inst) : Nat := (d.K + (d.bk - 1)) / d.bk

/-! ## The parts of `InRange` a dot needs -/

/-- The inter-chunk dot of element `(t, j, e)` reads finite values and has room. -/
def OkO {d : Inst} (V : Vv d) (r t j e : Nat) : Prop :=
  (∀ x, x < d.K → (V.q t (qh d j) x).isFinite = true ∧ (V.hh r j x e).isFinite = true) ∧
    PQSq V r t j e ≤ 2 ^ 100

/-- The score of tokens `t ≥ s` reads finite values and has room. -/
def OkA {d : Inst} (V : Vv d) (t s j : Nat) : Prop :=
  (∀ x, x < d.K → (V.q t (qh d j) x).isFinite = true ∧ (V.k s (qh d j) x).isFinite = true) ∧
    PAq V t s j ≤ 2 ^ 100

/-! ## Footprints and post-condition -/

/-- Every program reads (at most) the elements of the input tensors. -/
def Rs (d : Inst) : Set Int :=
  {x | x ∈ d.q.elems (qElems d) ∨ x ∈ d.k.elems (kElems d) ∨ x ∈ d.v.elems (vElems d) ∨
    x ∈ d.h.elems (hElems d) ∨
    (d.useG = true ∧ x ∈ d.g.elems (gElems d)) ∨ (d.useGamma = true ∧ x ∈ d.gg.elems (ggElems d)) ∨
    (d.varlen = true ∧ (x ∈ d.cu.elems (cuElems d) ∨ x ∈ d.ci.elems (ciElems d)))}

/-- The elements of `o` a program stores: its valid rows and value columns. -/
def tileS (d : Inst) (g : Geo) : Set Nat :=
  {x | ∃ i c, i < BT ∧ c < d.bk ∧ g.rowOk i ∧ g.colOk d c ∧
    x = oIdx d (g.lo + i) g.ih (g.iv * d.bk + c)}

/-- The bytes a program writes. -/
def Wg (d : Inst) (g : Geo) : Set Int := d.o.elems (tileS d g)

/-- What a program of chunk `r` leaves: each element of its tile holds a `bfloat16` value that is
finite and within `tol` of `ref` when the element is `InRange` (the claim's `Post`, for the
launch's values). -/
def Qg {d : Inst} (V : Vv d) (g : Geo) (r : Nat) (m : Mem) : Prop :=
  ∀ i c : Nat, i < BT → c < d.bk → g.rowOk i → g.colOk d c →
    ∃ cv : BF16, m.read .bf16 (d.o.ptr (oIdx d (g.lo + i) g.ih (g.iv * d.bk + c))).addr = some cv ∧
      (V.InRange r (g.lo + i) g.ih (g.iv * d.bk + c) → cv.isFinite = true ∧
        |cv.toReal - V.ref r (g.lo + i) g.ih (g.iv * d.bk + c)| ≤
          V.tol r (g.lo + i) g.ih (g.iv * d.bk + c))

/-! ## The parts of `InRange` that do not depend on the column -/

/-- The conditions on row `t` (value head `j`) that `InRange` makes for every column: the query row
and the keys up to `t` are finite, the gates are in range, and the scores have room. -/
def RowIn {d : Inst} (V : Vv d) (r t j : Nat) : Prop :=
  (∀ x, x < d.K → (V.q t (qh d j) x).isFinite = true) ∧
    (∀ s, V.rowLo r ≤ s → s < t + 1 → ∀ x, x < d.K → (V.k s (qh d j) x).isFinite = true) ∧
    (d.useGamma = true → (V.gg j).isFinite = true ∧ |(V.gg j).toReal| ≤ 64 ∧ (V.gg j).toReal ≤ 1) ∧
    (d.useG = true → (V.g t j).toReal ≤ 64 ∧ ∀ s, V.rowLo r ≤ s → s < t + 1 →
      (V.g s j).isFinite = true ∧ |(V.g s j).toReal| ≤ 2 ^ 64 ∧
        (V.g t j).toReal - (V.g s j).toReal ≤ 64) ∧
    (∀ s, V.rowLo r ≤ s → s < t + 1 → V.PA t s j ≤ 2 ^ 100 ∧ V.wgt r t s j * V.PA t s j ≤ 2 ^ 100)

section InR
variable {d : Inst} {V : Vv d} {r t j e : Nat}

/-- `InRange`, conjunct by conjunct. -/
theorem InRange.parts (h : V.InRange r t j e) :
    (∀ x, x < d.K → ((V.q t (qh d j) x).isFinite = true) ∧ (hhfin d V.h r j x e)) ∧
    (∀ s, V.rowLo r ≤ s → s < t + 1 → ∀ x, x < d.K → (V.k s (qh d j) x).isFinite = true) ∧
    (∀ s, V.rowLo r ≤ s → s < V.rowHi r → (V.v s j e).isFinite = true) ∧
    (d.useGamma = true → ((((V.gg j).isFinite = true) ∧ (gam_ok d V.gg j ∧ |gam d V.gg j| ≤ (64 : ℝ))) ∧
      (gam_ok d V.gg j ∧ gam d V.gg j ≤ (1 : ℝ)))) ∧
    (d.useG = true → (((V.g t j).isFinite = true ∧ (V.g t j).toReal ≤ (64 : ℝ)) ∧
      (∀ s, V.rowLo r ≤ s → s < t + 1 →
        (((V.g s j).isFinite = true) ∧ ((V.g s j).isFinite = true ∧ |(V.g s j).toReal| ≤ ((2 ^ 64 : ℕ) : ℝ))) ∧
        ((V.g t j).isFinite = true ∧ (V.g s j).isFinite = true ∧
          (V.g t j).toReal - (V.g s j).toReal ≤ (64 : ℝ))))) ∧
    (PQS_ok d V.q V.h r t j e ∧ V.PQS r t j e ≤ ((2 ^ 100 : ℕ) : ℝ)) ∧
    (gate_ok d V.g V.gg V.cu V.ci r t j ∧ PQS_ok d V.q V.h r t j e ∧
      V.gate r t j * V.PQS r t j e ≤ ((2 ^ 100 : ℕ) : ℝ)) ∧
    (∀ s, V.rowLo r ≤ s → s < t + 1 →
      (PA_ok d V.q V.k t s j ∧ V.PA t s j ≤ ((2 ^ 100 : ℕ) : ℝ)) ∧
      (wgt_ok d V.g V.gg r t s j ∧ PA_ok d V.q V.k t s j ∧
        V.wgt r t s j * V.PA t s j ≤ ((2 ^ 100 : ℕ) : ℝ))) ∧
    (Mag_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e ∧
      Flo_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e ∧
      V.Mag r t j e + V.Flo r t j e ≤ ((2 ^ 100 : ℕ) : ℝ)) ∧
    (sig_ok d ∧ Mag_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e ∧
      Flo_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e ∧
      sig d * (V.Mag r t j e + V.Flo r t j e) ≤ ((2 ^ 100 : ℕ) : ℝ)) := by
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨c1, c2⟩, c3⟩, c4⟩, c5⟩, c6⟩, c7⟩, c8⟩, c9⟩, c10⟩ := h
  exact ⟨c1, c2, c3, c4, c5, c6, c7, c8, c9, c10⟩

/-- `InRange` gives the column-independent conditions. -/
theorem InRange.rowIn (h : V.InRange r t j e) : RowIn V r t j := by
  obtain ⟨c1, c2, -, c4, c5, -, -, c8, -, -⟩ := h.parts
  refine ⟨fun x hx => (c1 x hx).1, c2, fun hGm => ?_, fun hG => ?_, fun s h1 h2 => ?_⟩
  · obtain ⟨⟨hf, -, h64⟩, -, h1⟩ := c4 hGm
    exact ⟨hf, h64, h1⟩
  · obtain ⟨⟨-, h64⟩, hall⟩ := c5 hG
    refine ⟨h64, fun s h1 h2 => ?_⟩
    obtain ⟨⟨hf, -, habs⟩, -, -, hdiff⟩ := hall s h1 h2
    exact ⟨hf, by exact_mod_cast habs, hdiff⟩
  · obtain ⟨⟨-, hPA⟩, -, -, hwPA⟩ := c8 s h1 h2
    exact ⟨by exact_mod_cast hPA, by exact_mod_cast hwPA⟩

/-- `InRange` gives the inter-chunk dot's conditions. -/
theorem InRange.okO (h : V.InRange r t j e) : OkO V r t j e := by
  obtain ⟨c1, -, -, -, -, c6, -, -, -, -⟩ := h.parts
  refine ⟨fun x hx => ⟨(c1 x hx).1, ?_⟩, ?_⟩
  · have := (c1 x hx).2
    unfold hhfin at this
    unfold Vv.hh
    split <;> simp_all
  · have := c6.2
    rw [PQS_eq] at this
    exact_mod_cast this


/-- The inter-chunk term's magnitude leaves room. -/
theorem InRange.PQS_le (h : V.InRange r t j e) : V.PQS r t j e ≤ 2 ^ 100 := by
  have := h.parts.2.2.2.2.2.1.2
  exact_mod_cast this

/-- The gated inter-chunk term's magnitude leaves room. -/
theorem InRange.gPQS_le (h : V.InRange r t j e) : V.gate r t j * V.PQS r t j e ≤ 2 ^ 100 := by
  have := h.parts.2.2.2.2.2.2.1.2.2
  exact_mod_cast this

/-- `Mag + Flo` leaves room. -/
theorem InRange.room (h : V.InRange r t j e) : V.Mag r t j e + V.Flo r t j e ≤ 2 ^ 100 := by
  have := h.parts.2.2.2.2.2.2.2.2.1.2.2
  exact_mod_cast this

/-- `σ · (Mag + Flo)` leaves room. -/
theorem InRange.roomσ (h : V.InRange r t j e) : sig d * (V.Mag r t j e + V.Flo r t j e) ≤ 2 ^ 100 := by
  have := h.parts.2.2.2.2.2.2.2.2.2.2.2.2
  exact_mod_cast this

/-- A row's conditions give the score of any earlier key its conditions. -/
theorem RowIn.okA (h : RowIn V r t j) {s : Nat} (hs1 : V.rowLo r ≤ s) (hs2 : s < t + 1) :
    OkA V t s j := by
  refine ⟨fun x hx => ⟨h.1 x hx, h.2.1 s hs1 hs2 x hx⟩, ?_⟩
  have := (h.2.2.2.2 s hs1 hs2).1
  rw [PA_eq] at this
  exact_mod_cast this

end InR

end

end Claims.ChunkFwdO
