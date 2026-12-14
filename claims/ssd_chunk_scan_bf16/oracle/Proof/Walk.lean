import Proof.Core
import Proof.Zero
import Proof.NumState
import Proof.NumLoop
import Proof.NumFinal
import Proof.PreFacts

/-!
# What the walk of a program carries

The device facts the walk uses, the standing hypotheses on a program `(k, pm, pn, h)`, and the
statements the phases leave: `APost` (the state term `acc₀`) and `BPost` (the accumulator after the
loop).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- The device facts the walk uses: `tl.exp` and `tl.dot` have results, their accuracy, and the
launch fuses additions. -/
structure Dev (E : Env) : Prop where
  expTotal : Device.MathTotal E.P .exp .binary32
  dotTotal : Device.DotTotal E.P cfgBF16
  expAcc : Device.ExpF32 E.P
  dotAcc : Device.DotBF16 E.P
  fusion : E.fusion = true

/-- The standing hypotheses on program `(k, pm, pn, h)`: logical chunk `k`, row tile `pm`, column
tile `pn`, head `h`. -/
structure Std (d : Inst) (init : Mem) (E : Env) (k pm pn h : Nat) : Prop where
  hd : d.ok
  hvcb : d.cb.Valid init
  hvx : d.x.Valid init
  hvdt : d.dt.Valid init
  hvdA : d.dA.Valid init
  hvseq : d.seq_idx.Valid init
  hvC : d.C.Valid init
  hvst : d.states.Valid init
  hvD : d.D.Valid init
  hvin : d.hasInit = true → d.initst.Valid init
  hvci : d.hasInit = true → d.chunk_indices.Valid init
  hvco : d.hasInit = true → d.chunk_offsets.Valid init
  hvout : d.out.Valid init
  hmeta : MetaOk d init
  hcb0 : CbZero d init
  dev : Dev E
  hk : k < d.nmeta
  hpm : pm < nmt d
  hpn : pn < npn d
  hh : h < d.nheads

/-- The generated `Pre` gives the standing facts of a program. -/
theorem std_of_pre {d : Inst} {init : Mem} {E : Env} {k pm pn h : Nat} (hd : d.ok) (hpre : Pre d init)
    (dev : Dev E) (hk : k < d.nmeta) (hpm : pm < nmt d) (hpn : pn < npn d) (hh : h < d.nheads) :
    Std d init E k pm pn h := by
  have hm := meta_of_pre hd hpre
  have hc := cbzero_of_pre hd hpre
  obtain ⟨a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, -⟩ := hpre
  exact ⟨hd, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, hm, hc, dev, hk, hpm, hpn, hh⟩

/-- **What phase A leaves**: when the inputs' values are covered, every valid lane of `acc₀` is
finite, within `errSig` of `exp(dSt)·Σ_n C·S` and of magnitude at most `aSig`. -/
def APost (d : Inst) (init : Mem) (k pm pn h : Nat) (acc : Tensor [BM, BN] F32) : Prop :=
  Vals init d → ∀ ii jj : Fin _, RowOk d k pm ii → ColOk d pn jj →
    (acc.get2 ii jj).isFinite = true ∧
    |((acc.get2 ii jj).toRat : ℝ) - Real.exp (dSt init d (tokOf d k pm ii) h) *
        sig init d (tokOf d k pm ii) h (colOf pn jj)| ≤
      errSig init d (tokOf d k pm ii) h (colOf pn jj) ∧
    |((acc.get2 ii jj).toRat : ℝ)| ≤ aSig init d (tokOf d k pm ii) h (colOf pn jj)

/-- The translation writes the integer constants `1`, `64`, `63`, `32` as `IntV.ofInt`; the proof
reads them as `IntV.ofNat` of the block sizes. -/
theorem ofInt1_I32 : (IntV.ofInt 1 : I32) = IntV.ofNat 1 := by decide
theorem ofInt64_I32 : (IntV.ofInt 64 : I32) = IntV.ofNat BM := by decide
theorem ofInt63_I32 : (IntV.ofInt 63 : I32) = IntV.ofNat (BN - 1) := by decide
theorem ofInt32_I32 : (IntV.ofInt 32 : I32) = IntV.ofNat BK := by decide
theorem ofInt64_I64 : (IntV.ofInt 64 : I64) = IntV.ofNat BM := by decide
theorem ofInt32_I64 : (IntV.ofInt 32 : I64) = IntV.ofNat BK := by decide

end Claims.SsdChunkScan.Pf
