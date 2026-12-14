import Proof.Cfg
import TVA.Proof
import Proof.Body32
import Proof.Body16

/-!
# Each program is safe

`safe_program`: program `i` run alone from `init` is safe, reads the inputs, writes `Wf`, and
leaves `Qf`. The generated dispatcher is walked directly (`Body32`, `Body16`), once for each dtype
of `beta`, for a packed and for a padded batch.
-/

namespace Claims.RecomputeWU

open TVA

/-- The post-condition of the tail gives `Qf`: every cell of every row. -/
theorem Qf_of_WInv {d : Inst} {init : Mem} {i : Nat} {m : Mem} {n : Nat}
    (hn : n = nOf d init i)
    (hI : WInv d init n (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i)
      ((d.K + 63) / 64) m) : Qf d init i m := by
  subst hn
  refine ⟨hI.2.1.1, hI.2.1.2, fun r hr hrow => ?_⟩
  have hrE : rowEn (itOf d init i) (lenOf d init i) r = true := by simp [rowEn, hrow]
  have hr' : r < 64 := hr
  refine ⟨fun c hc => ?_, fun c hc => ?_⟩
  · have := hI.2.2.1 ⟨r, hr'⟩ hrE c hc
    exact this
  · have := hI.2.2.2 ⟨r, hr'⟩ hrE c (lt_min hc (by omega))
    exact this

/-- `Wf` is the union of the `u` and `w` elements of the program's chunk. -/
theorem Wf_eq (d : Inst) (init : Mem) (i : Nat) :
    Wf d init i = d.u.elems (UE d (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i)) ∪
      d.w.elems (WE d (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i)) := rfl

/-- The padded program's chunk: sequence (row) `bOf`. -/
theorem chunk_pad {d : Inst} {init : Mem} (hv : d.isVarlen = false) (i : Nat) :
    Chunk d init (bOf d i) (s0Of d init i) (lenOf d init i) := by
  simp only [Chunk, lo, hi, s0Of, lenOf, hv, Bool.false_eq_true, ite_false]
  exact ⟨trivial, trivial⟩

/-- The packed program's chunk: sequence `chSeq`. -/
theorem chunk_var {d : Inst} {init : Mem} (hpre : Pre d init) (hv : d.isVarlen = true) {i : Nat}
    (hn : chSeq d init (p0Of d i) < d.N) :
    Chunk d init (chSeq d init (p0Of d i)) (s0Of d init i) (lenOf d init i) := by
  have h1 := seqLen_add hpre hv hn
  simp only [Chunk, lo, hi, s0Of, lenOf, hv, ite_true]
  refine ⟨rfl, ?_⟩
  unfold seqLen cuN at h1 ⊢
  omega

/-- **Program `i` is safe.** -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (Rall d) (Wf d init i) (fun _ m' => Qf d init i m') init
      ((model d).body ((launch d).ctx i)) := by
  have hi : (i : Nat) < g0 d * (d.B * d.HV) := by
    have := Nat.lt_of_lt_of_eq i.isLt (launch_size_eq d); omega
  obtain ⟨hl, hs⟩ := geo hd hpre hi
  obtain ⟨hp, hb, hh, hbB⟩ := coords hd hi
  have hHV := HV_small hd
  have hgrid := hd.grid_y
  have hTlt := hd.T_int32
  have hg0 := hd.grid_x
  have hpad : d.isVarlen = false → bOf d i * d.T + d.T < 2 ^ 62 := by
    intro hv'
    have hbB' : bOf d i < d.B := hbB
    have h1 : (bOf d i + 1) * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ hbB'
    have h2 : d.B * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul hd.b_batch hd.t_ctx
    nlinarith
  by_cases hv : d.isVarlen = true
  · have hNT : p0Of d i < d.NT := by rw [← g0_varlen hv]; exact hp
    obtain ⟨hn, hc⟩ := hpre.ci_ok hv _ hNT
    have hN := hd.n_batch hv
    have hx1 := hpre.idxAt_ci_seq hv hNT
    have hx2 := hpre.idxAt_ci_chunk hv hNT
    have hx3 := hpre.idxAt_cu hv (n := chSeq d init (p0Of d i)) (by omega)
    have hx4 := hpre.idxAt_cu hv (n := chSeq d init (p0Of d i) + 1) (by omega)
    have hL1 := hd.ci_len hv
    have hL2 := hd.cu_len hv
    have hc1 := cuN_succ_le hpre hv hn
    have hc01 := hpre.cu_mono hv hn
    have hch := chunk_var hpre hv (i := i) hn
    have hneq : chSeq d init (p0Of d i) = nOf d init i := by simp [nOf, hv]
    unfold seqLen at hc
    rcases hd.beta_t_dtype with hbt | hbt
    · rw [model_f32 hbt, hv]
      refine (body32_var hP hd hpre hbt hd.idx_dtype ((launch d).ctx i) hs hl hh d.cu d.ci
        (R_cu d hv) (R_ci d hv) (hpre.cuv hv) (hpre.civ hv) (p0Of d i) (bhOf d i)
        (chSeq d init (p0Of d i)) (chChunk d init (p0Of d i)) (cuN d init (chSeq d init (p0Of d i)))
        (cuN d init (chSeq d init (p0Of d i) + 1)) hch hNT hn (ctx_pid0 d i) (ctx_pid1 d i)
        (by omega) (by omega) (by omega) (by omega) hx1 hx2 hx3 hx4 (by omega) (by omega) hc01
        (by simp only [s0Of, hv, ite_true]) (by simp only [lenOf, hv, ite_true, seqLen])
        (by simp only [itOf, hv, ite_true]) rfl).mono
        (fun _ m' h => Qf_of_WInv hneq h) (by rw [Wf_eq])
    · rw [model_bf16 hbt, hv]
      refine (body16_var hP hd hpre hbt hd.idx_dtype ((launch d).ctx i) hs hl hh d.cu d.ci
        (R_cu d hv) (R_ci d hv) (hpre.cuv hv) (hpre.civ hv) (p0Of d i) (bhOf d i)
        (chSeq d init (p0Of d i)) (chChunk d init (p0Of d i)) (cuN d init (chSeq d init (p0Of d i)))
        (cuN d init (chSeq d init (p0Of d i) + 1)) hch hNT hn (ctx_pid0 d i) (ctx_pid1 d i)
        (by omega) (by omega) (by omega) (by omega) hx1 hx2 hx3 hx4 (by omega) (by omega) hc01
        (by simp only [s0Of, hv, ite_true]) (by simp only [lenOf, hv, ite_true, seqLen])
        (by simp only [itOf, hv, ite_true]) rfl).mono
        (fun _ m' h => Qf_of_WInv hneq h) (by rw [Wf_eq])
  · have hv' : d.isVarlen = false := by simpa using hv
    have hch := chunk_pad (init := init) hv' i
    have hneq : bOf d i = nOf d init i := by simp [nOf, hv']
    rcases hd.beta_t_dtype with hbt | hbt
    · rw [model_f32 hbt, hv']
      refine (body32_pad hP hd hpre hbt hd.idx_dtype ((launch d).ctx i) hs hl hh d.cu d.ci hch
        (p0Of d i) (bhOf d i) (ctx_pid0 d i) (ctx_pid1 d i) (by omega) (by omega) (hpad hv')
        (by simp only [s0Of, hv', Bool.false_eq_true, ite_false, bOf])
        (by simp only [lenOf, hv', Bool.false_eq_true, ite_false])
        (by simp only [itOf, hv', Bool.false_eq_true, ite_false]) rfl).mono
        (fun _ m' h => Qf_of_WInv hneq h) (by rw [Wf_eq])
    · rw [model_bf16 hbt, hv']
      refine (body16_pad hP hd hpre hbt hd.idx_dtype ((launch d).ctx i) hs hl hh d.cu d.ci hch
        (p0Of d i) (bhOf d i) (ctx_pid0 d i) (ctx_pid1 d i) (by omega) (by omega) (hpad hv')
        (by simp only [s0Of, hv', Bool.false_eq_true, ite_false, bOf])
        (by simp only [lenOf, hv', Bool.false_eq_true, ite_false])
        (by simp only [itOf, hv', Bool.false_eq_true, ite_false]) rfl).mono
        (fun _ m' h => Qf_of_WInv hneq h) (by rw [Wf_eq])

end Claims.RecomputeWU
