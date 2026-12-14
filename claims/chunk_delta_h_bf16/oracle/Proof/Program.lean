import Proof.CoreVarNonvf
import Proof.CoreVarVf
import Proof.CoreFixNonvf
import Proof.CoreFixVf

/-!
# `chunk_delta_h_bf16`: one program of the launch

The program with `program_id(0) = i` decodes its sequence, value head and block of value columns,
reads its sequence's bounds (`cu_seqlens`, variable length) or computes them (fixed length), and
runs the state blocks, the main loop and the final stores (`CoreVarNonvf`, `CoreVarVf`, `CoreFixNonvf`,
`CoreFixVf`, one for each layout and length mode, each walked from the generated text).
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH

open TVA

/-- **One program** of the launch is safe from `init`: it reads outside the outputs, writes inside
`W d i` and leaves `Q d init i`. -/
theorem safe_program {d : Inst} (hd : d.ok) {E : Env} (hP : Device E.P) {init : Mem}
    (hpre : Pre d init) (hT1 : d.vf = false → TripVarNonvf d E init)
    (hT2 : d.vf = true → TripVarVf d E init) (hT3 : d.vf = false → TripFixNonvf d E init)
    (hT4 : d.vf = true → TripFixVf d E init) {i : Nat}
    (hi : i < gridN d) (c : Ctx) (hc : c.pid 0 = i) :
    Safe E (Rset d) (W d i) (fun _ m => Q d init i m) init ((model d).body c) := by
  unfold model
  by_cases hvl : d.varlen = true
  · obtain ⟨hvcu, -, hcuH, -⟩ := hpre.2.2.2.2.2.2.2.2 hvl
    have hcu_len := hd.cu_len hvl
    have hcuRs : d.cu.bytes ⊆ Rset d := bytes_sub_Rset d.cu hd.disj_h.2.2.2.2.2.2.2.1.symm
      hd.disj_vn.2.2.2.2.2.2.1.symm hd.disj_ht.2.2.2.2.2.1.symm
    have hentry : ∀ j, j ≤ d.N → entryInt d.cuD (d.cuVal j) = (cuAt d j : Int) :=
      fun j hj => entry_eq hd hvl hj
    by_cases hvf : d.vf = true
    · exact safe_core_var_vf hd hP hpre hvf hvl (hT2 hvf) d.cuD hd.cuD_int d.cu d.cuVal hvcu hcuH hcu_len
        hcuRs hentry hi c hc
    · have hvf' : d.vf = false := by simpa using hvf
      exact safe_core_var_nonvf hd hP hpre hvf' hvl (hT1 hvf') d.cuD hd.cuD_int d.cu d.cuVal hvcu hcuH
        hcu_len hcuRs hentry hi c hc
  · have hfix : d.varlen = false := by simpa using hvl
    by_cases hvf : d.vf = true
    · exact safe_core_fix_vf hd hP hpre hvf hfix (hT4 hvf) d.cuD hd.cuD_int d.cu hi c hc
    · have hvf' : d.vf = false := by simpa using hvf
      exact safe_core_fix_nonvf hd hP hpre hvf' hfix (hT3 hvf') d.cuD hd.cuD_int d.cu hi c hc

end Claims.ChunkDeltaH
