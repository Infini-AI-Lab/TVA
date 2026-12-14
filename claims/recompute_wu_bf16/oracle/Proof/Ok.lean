import Proof.Cfg
import TVA.Proof
import Proof.Steps
import Proof.Geo

/-!
# The generated finiteness conditions

The generated `Ensures` states each bound together with the finiteness of the input elements it
uses as numbers (`uRef_ok`, `tolU_ok`, `wRef_ok`, `tolW_ok`). Every covered input is finite, so each
holds for every token of every sequence.
-/

namespace Claims.RecomputeWU

open TVA

/-- The spec's operand `vb` is finite. -/
theorem vbE_fin {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {f h c : Nat}
    (hf : f < nTok d) (hh : h < d.HV) (hc : c < d.V) : (vbE d init f h c).isFinite = true := by
  have hv0 := v_ok hpre hf hh hc
  rcases hd.beta_t_dtype with hbt | hbt
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals32 hbt hf hh
    rw [vbE_f32 hbt hx]
    exact (vb32_ok hv0 hb).2.1
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals16 hbt hf hh
    rw [vbE_bf16 hbt hx]
    exact (vb16s_val hv0 hb).1

/-- The spec's `k · beta` uses finite elements. -/
theorem kbX_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {f h c : Nat}
    (hf : f < nTok d) (hh : h < d.HV) (hc : c < d.K) :
    kbX_ok d (kF d init) (betaF d init) f h c := by
  refine ⟨(k_ok hpre hf (kHead_lt hd hh) hc).1, ?_⟩
  rcases hd.beta_t_dtype with hbt | hbt
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals32 hbt hf hh
    rw [betaFin_f32 hbt hx]; exact hb.1
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals16 hbt hf hh
    rw [betaFin_bf16 hbt hx]; exact hb.1

/-- Sequence `n` ends inside the batch. -/
theorem hi_le {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n : Nat}
    (hn : n < nseq d) : hi d (cuF d init) n ≤ nTok d := by
  by_cases hv : d.isVarlen = true
  · have hn' : n < d.N := by simpa [nseq, hv] using hn
    have h1 := cuN_succ_le hpre hv hn'
    have hB := hd.varlen_b hv
    have : hi d (cuF d init) n = cuN d init (n + 1) := by simp [hi, hv, cuN]
    rw [this]; unfold nTok; rw [hB]; omega
  · have hv' : d.isVarlen = false := by simpa using hv
    have hn' : n < d.B := by simpa [nseq, hv'] using hn
    have : hi d (cuF d init) n = n * d.T + d.T := by simp [hi, hv']
    rw [this]; unfold nTok
    have : (n + 1) * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ hn'
    nlinarith

theorem uRef_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n p h c : Nat}
    (hn : n < nseq d) (hp : p < hi d (cuF d init) n) (hh : h < d.HV) (hc : c < d.V) :
    uRef_ok d (vF d init) (betaF d init) (AF d init) (cuF d init) n p h c := by
  intro j hj hlt
  have hp' : p < nTok d := lt_of_lt_of_le hp (hi_le hd hpre hn)
  have hf : cs d (cuF d init) n p + j < nTok d := lt_of_lt_of_le hlt (hi_le hd hpre hn)
  exact ⟨(A_ok hpre hp' hh hj).1, vbE_fin hd hpre hf hh hc⟩

theorem uMag_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n p h c : Nat}
    (hn : n < nseq d) (hp : p < hi d (cuF d init) n) (hh : h < d.HV) (hc : c < d.V) :
    uMag_ok d (vF d init) (betaF d init) (AF d init) (cuF d init) n p h c := by
  intro j hj hlt
  have hp' : p < nTok d := lt_of_lt_of_le hp (hi_le hd hpre hn)
  have hf : cs d (cuF d init) n p + j < nTok d := lt_of_lt_of_le hlt (hi_le hd hpre hn)
  exact ⟨(A_ok hpre hp' hh hj).1, vbE_fin hd hpre hf hh hc⟩

theorem wRef_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n p h c : Nat}
    (hn : n < nseq d) (hp : p < hi d (cuF d init) n) (hh : h < d.HV) (hc : c < d.K) :
    wRef_ok d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n p h c := by
  intro j hj hlt
  have hp' : p < nTok d := lt_of_lt_of_le hp (hi_le hd hpre hn)
  have hf : cs d (cuF d init) n p + j < nTok d := lt_of_lt_of_le hlt (hi_le hd hpre hn)
  exact ⟨(A_ok hpre hp' hh hj).1, kbX_ok_of hd hpre hf hh hc, (g_ok hpre hf hh).1⟩

theorem wMag_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n p h c : Nat}
    (hn : n < nseq d) (hp : p < hi d (cuF d init) n) (hh : h < d.HV) (hc : c < d.K) :
    wMag_ok d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n p h c := by
  intro j hj hlt
  have hp' : p < nTok d := lt_of_lt_of_le hp (hi_le hd hpre hn)
  have hf : cs d (cuF d init) n p + j < nTok d := lt_of_lt_of_le hlt (hi_le hd hpre hn)
  exact ⟨(A_ok hpre hp' hh hj).1, kbX_ok_of hd hpre hf hh hc, (g_ok hpre hf hh).1⟩

theorem wFloor_ok_of {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {n p h c : Nat}
    (hn : n < nseq d) (hp : p < hi d (cuF d init) n) (hh : h < d.HV) (hc : c < d.K) :
    wFloor_ok d (kF d init) (betaF d init) (AF d init) (cuF d init) n p h c := by
  intro j hj hlt
  have hp' : p < nTok d := lt_of_lt_of_le hp (hi_le hd hpre hn)
  have hf : cs d (cuF d init) n p + j < nTok d := lt_of_lt_of_le hlt (hi_le hd hpre hn)
  exact ⟨(A_ok hpre hp' hh hj).1, kbX_ok_of hd hpre hf hh hc⟩

end Claims.RecomputeWU
