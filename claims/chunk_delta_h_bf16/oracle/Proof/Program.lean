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

namespace Claims.ChunkDeltaH.P

open TVA

/-- **One program** of the launch is safe from `init`: it reads outside the outputs, writes inside
`W d i` and leaves `Q d init i`. -/
theorem safe_program {d : Inst} (hd : d.ok) {E : Env} (hP : Device E.P) {init : Mem}
    (hpre : Pre d init)
    (hT1G : d.vf = false → d.useG = true → TripVarNonvfG d E init)
    (hT1N : d.vf = false → d.useG = false → TripVarNonvfN d E init)
    (hT2G : d.vf = true → d.useG = true → TripVarVfG d E init)
    (hT2N : d.vf = true → d.useG = false → TripVarVfN d E init)
    (hT3G : d.vf = false → d.useG = true → TripFixNonvfG d E init)
    (hT3N : d.vf = false → d.useG = false → TripFixNonvfN d E init)
    (hT4G : d.vf = true → d.useG = true → TripFixVfG d E init)
    (hT4N : d.vf = true → d.useG = false → TripFixVfN d E init) {i : Nat}
    (hi : i < gridN d) (c : Ctx) (hc : c.pid 0 = i) :
    Safe E (Rset d) (W d i) (fun _ m => Q d init i m) init ((model d).body c) := by
  unfold model
  by_cases hvl : d.varlen = true
  · have hvcu : d.cu.Valid init := hpre.2.2.2.2.2.2.2.2.1 hvl
    have hvco : d.co.Valid init := hpre.2.2.2.2.2.2.2.2.2.1 hvl
    obtain ⟨cu, co, hcuR, hcoR, hass⟩ := hpre.2.2.2.2.2.2.2.2.2.2
    have hcu_len := hd.cu_len hvl
    have hcuRs : ∀ j : Nat, j ≤ d.N → Mem.span d.cuD (d.cu.ptr (j : Int)).addr ⊆ Rset d := fun j hj =>
      (d.cu.span_sub_elems (S := Claims.ChunkDeltaH.cuElems d) (j := j) ⟨j, by omega, rfl⟩).trans
        (elems_sub_Rset (hd.h_cu_disj hvl) (hd.vn_cu_disj hvl) (fun hst => hd.ht_cu_disj hst hvl))
    have hcoRs : ∀ j : Nat, j ≤ d.N → Mem.span .i64 (d.co.ptr (j : Int)).addr ⊆ Rset d := fun j hj =>
      (d.co.span_sub_elems (S := Claims.ChunkDeltaH.coElems d) (j := j) ⟨j, by omega, rfl⟩).trans
        (elems_sub_Rset (hd.h_co_disj hvl) (hd.vn_co_disj hvl) (fun hst => hd.ht_co_disj hst hvl))
    have hentry : ∀ j, j ≤ d.N → entryInt d.cuD (cu j) = (cuAt d j : Int) :=
      fun j hj => hass.cu_vals hvl j (Nat.zero_le _) (by omega)
    have hcuH : ∀ j, j ≤ d.N → init.read d.cuD (d.cu.ptr (j : Int)).addr = some (cu j) :=
      fun j hj => hcuR hvl j (by omega)
    have hcoH : ∀ j, j ≤ d.N → init.read .i64 (d.co.ptr (j : Int)).addr = some (co j) :=
      fun j hj => hcoR hvl j (by omega)
    have hcoV : ∀ j, j ≤ d.N → (co j).toInt = (cbase d j : Int) :=
      fun j hj => hass.co_vals hvl j (Nat.zero_le _) (by omega)
    by_cases hvf : d.vf = true
    · exact safe_core_var_vf hd hP hpre hvf hvl (fun hG => hT2G hvf hG) (fun hG => hT2N hvf hG)
        d.cuD hd.cuD_int d.cu cu hvcu hcuH hcu_len hcuRs hentry co hvco hcoH hcoV hcoRs hi c hc
    · have hvf' : d.vf = false := by simpa using hvf
      exact safe_core_var_nonvf hd hP hpre hvf' hvl (fun hG => hT1G hvf' hG) (fun hG => hT1N hvf' hG)
        d.cuD hd.cuD_int d.cu cu hvcu hcuH hcu_len hcuRs hentry co hvco hcoH hcoV hcoRs hi c hc
  · have hfix : d.varlen = false := by simpa using hvl
    by_cases hvf : d.vf = true
    · exact safe_core_fix_vf hd hP hpre hvf hfix (fun hG => hT4G hvf hG) (fun hG => hT4N hvf hG)
        d.cuD hd.cuD_int d.cu hi c hc
    · have hvf' : d.vf = false := by simpa using hvf
      exact safe_core_fix_nonvf hd hP hpre hvf' hfix (fun hG => hT3G hvf' hG) (fun hG => hT3N hvf' hG)
        d.cuD hd.cuD_int d.cu hi c hc

end Claims.ChunkDeltaH.P
