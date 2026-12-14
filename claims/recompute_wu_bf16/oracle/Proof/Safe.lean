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
theorem Qf_of_WInv {d : Inst} {init : Mem} {i : Nat} {m : Mem}
    (hI : WInv d init (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i)
      ((d.K + 63) / 64) m) : Qf d init i m := by
  intro r hr hrow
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
  have hgrid := hd.grid_bh
  have hTlt := hd.t_lt
  have hg0 := hd.grid_t
  by_cases hbb : d.bbf = true
  · have hm : (model d).body = (Translated.Claims.RecomputeWU.recompute_w_u_fwd_kernel_b16
        (sD := d.idx) (d.k.ptr 0) (d.v.ptr 0)
        (d.betab.ptr 0) (d.w.ptr 0) (d.u.ptr 0) (d.A.ptr 0) (d.g.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0)
        (IntV.ofNat d.T) d.H d.HV d.K d.V 64 64 64 d.isVarlen).body := by
      unfold model; simp [hbb]
    rw [hm]
    by_cases hv : d.isVarlen = true
    · have hS := hpre.seqs hv
      have hNT : p0Of d i < d.NT := by rw [← g0_varlen hv]; exact hp
      obtain ⟨hn, hc⟩ := hS.ci_ok _ hNT
      have hN := hd.n_batch hv
      have hx1 := idxAt_ci hS (j := 2 * p0Of d i) (by omega)
      have hx2 := idxAt_ci hS (j := 2 * p0Of d i + 1) (by omega)
      have hx3 := idxAt_cu hS (n := chSeq d init (p0Of d i)) (by omega)
      have hx4 := idxAt_cu hS (n := chSeq d init (p0Of d i) + 1) (by omega)
      have hL1 := hd.ci_len hv
      have hL2 := hd.cu_len hv
      have hc1 := cuN_succ_le hS hn
      have hc01 := hS.cu_mono _ hn
      unfold seqLen at hc
      rw [hv]
      refine (body16_var hP hd hpre hbb hd.idx_ok ((launch d).ctx i) hs hl hh d.cu d.ci
        (cu_sub_R d) (ci_sub_R d) hS.cuv hS.civ (p0Of d i) (bhOf d i) (chSeq d init (p0Of d i))
        (chChunk d init (p0Of d i)) (cuN d init (chSeq d init (p0Of d i)))
        (cuN d init (chSeq d init (p0Of d i) + 1)) (ctx_pid0 d i) (ctx_pid1 d i)
        (by omega) (by omega) (by omega) (by omega) hx1 hx2 hx3 hx4 (by omega) (by omega) hc01
        (by simp only [s0Of, hv, ite_true]) (by simp only [lenOf, hv, ite_true, seqLen])
        (by simp only [itOf, hv, ite_true]) rfl).mono
        (fun _ m' h => Qf_of_WInv h) (by rw [Wf_eq])
    · have hv' : d.isVarlen = false := by simpa using hv
      rw [hv']
      refine (body16_pad hP hd hpre hbb hd.idx_ok ((launch d).ctx i) hs hl hh d.cu d.ci
        (p0Of d i) (bhOf d i) (ctx_pid0 d i) (ctx_pid1 d i) (by omega) (by omega) ?_
        (by simp only [s0Of, hv', Bool.false_eq_true, ite_false, bOf]) (by simp only [lenOf, hv', Bool.false_eq_true, ite_false])
        (by simp only [itOf, hv', Bool.false_eq_true, ite_false]) rfl).mono
        (fun _ m' h => Qf_of_WInv h) (by rw [Wf_eq])
      have hbB' : bOf d i < d.B := hbB
      have h1 : (bOf d i + 1) * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ hbB'
      have h2 : d.B * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul hd.b_batch hd.t_ctx
      unfold bOf at h1
      have : bhOf d i / d.HV * d.T + d.T ≤ 8192 * 2 ^ 22 := by nlinarith
      omega
  · have hbb : d.bbf = false := by simpa using hbb
    have hm : (model d).body = (Translated.Claims.RecomputeWU.recompute_w_u_fwd_kernel_b32
        (sD := d.idx) (d.k.ptr 0) (d.v.ptr 0)
        (d.beta.ptr 0) (d.w.ptr 0) (d.u.ptr 0) (d.A.ptr 0) (d.g.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0)
        (IntV.ofNat d.T) d.H d.HV d.K d.V 64 64 64 d.isVarlen).body := by
      unfold model; simp [hbb]
    rw [hm]
    by_cases hv : d.isVarlen = true
    · have hS := hpre.seqs hv
      have hNT : p0Of d i < d.NT := by rw [← g0_varlen hv]; exact hp
      obtain ⟨hn, hc⟩ := hS.ci_ok _ hNT
      have hN := hd.n_batch hv
      have hx1 := idxAt_ci hS (j := 2 * p0Of d i) (by omega)
      have hx2 := idxAt_ci hS (j := 2 * p0Of d i + 1) (by omega)
      have hx3 := idxAt_cu hS (n := chSeq d init (p0Of d i)) (by omega)
      have hx4 := idxAt_cu hS (n := chSeq d init (p0Of d i) + 1) (by omega)
      have hL1 := hd.ci_len hv
      have hL2 := hd.cu_len hv
      have hc1 := cuN_succ_le hS hn
      have hc01 := hS.cu_mono _ hn
      unfold seqLen at hc
      rw [hv]
      refine (body32_var hP hd hpre hbb hd.idx_ok ((launch d).ctx i) hs hl hh d.cu d.ci
        (cu_sub_R d) (ci_sub_R d) hS.cuv hS.civ (p0Of d i) (bhOf d i) (chSeq d init (p0Of d i))
        (chChunk d init (p0Of d i)) (cuN d init (chSeq d init (p0Of d i)))
        (cuN d init (chSeq d init (p0Of d i) + 1)) (ctx_pid0 d i) (ctx_pid1 d i)
        (by omega) (by omega) (by omega) (by omega) hx1 hx2 hx3 hx4 (by omega) (by omega) hc01
        (by simp only [s0Of, hv, ite_true]) (by simp only [lenOf, hv, ite_true, seqLen])
        (by simp only [itOf, hv, ite_true]) rfl).mono
        (fun _ m' h => Qf_of_WInv h) (by rw [Wf_eq])
    · have hv' : d.isVarlen = false := by simpa using hv
      rw [hv']
      refine (body32_pad hP hd hpre hbb hd.idx_ok ((launch d).ctx i) hs hl hh d.cu d.ci
        (p0Of d i) (bhOf d i) (ctx_pid0 d i) (ctx_pid1 d i) (by omega) (by omega) ?_
        (by simp only [s0Of, hv', Bool.false_eq_true, ite_false, bOf]) (by simp only [lenOf, hv', Bool.false_eq_true, ite_false])
        (by simp only [itOf, hv', Bool.false_eq_true, ite_false]) rfl).mono
        (fun _ m' h => Qf_of_WInv h) (by rw [Wf_eq])
      have hbB' : bOf d i < d.B := hbB
      have h1 : (bOf d i + 1) * d.T ≤ d.B * d.T := Nat.mul_le_mul_right _ hbB'
      have h2 : d.B * d.T ≤ 8192 * 2 ^ 22 := Nat.mul_le_mul hd.b_batch hd.t_ctx
      unfold bOf at h1
      have : bhOf d i / d.HV * d.T + d.T ≤ 8192 * 2 ^ 22 := by nlinarith
      omega

end Claims.RecomputeWU
