import Proof.Foot
import Proof.View

/-!
# `chunk_delta_h_bf16`: the finiteness facts of `Post`

The generated `Post` states, beside each numeric bound, the finiteness of the elements the bound
reads (`vrefS_ok`, `Step_ok`, `errStep_ok`, ...). With the inputs in range (`Vals`) and the stored
states in range (`StOk`) they all hold: the inputs' elements are finite (`Vals`), the gate's
values at the chunk's tokens are finite (`Vals`), the stored states are finite (`StOk`).
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

open Claims.ChunkDeltaH

section Ok

variable {m fin : Mem} {d : Inst} {n hv j t : Nat}

/-- The tokens of chunk `t` are tokens of the sequence. -/
theorem tok_of_cl {i : Nat} (hi : i < cl d n t) : 64 * t + i < lenOf d n := by
  rw [cl_eq'] at hi; unfold BT at hi; omega

theorem kc_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) {i c : Nat}
    (hi : i < cl d n t) (hc : c < d.K) : kc_ok d (kV m d) n hv t i c :=
  (V.1.1.1.1.1.1 (rowOf d n) (row_lt hd hn) (startOf d n + 64 * t + i)
    (by have := tok_lt hd hn (tok_of_cl hi); omega) (kHead d hv) (kHead_lt hd hhv) c hc).1

theorem wc_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) {i c : Nat}
    (hi : i < cl d n t) (hc : c < d.K) : wc_ok d (wV m d) n hv t i c :=
  (V.1.1.1.1.1.2 (rowOf d n) (row_lt hd hn) (startOf d n + 64 * t + i)
    (by have := tok_lt hd hn (tok_of_cl hi); omega) hv hhv c hc).1

theorem uc_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) {i : Nat}
    (hi : i < cl d n t) (hj : j < d.V) : uc_ok d (uV m d) n hv t i j :=
  (V.1.1.1.1.2 (rowOf d n) (row_lt hd hn) (startOf d n + 64 * t + i)
    (by have := tok_lt hd hn (tok_of_cl hi); omega) hv hhv j hj).1

theorem glast_ok' (V : Vals m d) (hn : n < d.N) (hhv : hv < d.HV) (ht : t < nch d n) :
    glast_ok d (gV m d) n hv t := (V.1.2 n hn hv hhv t ht).1.1

theorem Gam_ok' (V : Vals m d) (hn : n < d.N) (hhv : hv < d.HV) (ht : t < nch d n) {i : Nat}
    (hi : i < cl d n t) : Gam_ok d (gV m d) n hv t i := ((V.1.2 n hn hv hhv t ht).2 i hi).1

theorem Hs_ok' (hS : StOk fin d n hv j t) {c : Nat} (hc : c < d.K) :
    Hs_ok d (hV fin d) n hv j t c := hS.1 c hc

theorem vrefS_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V)
    (hS : StOk fin d n hv j t) {i : Nat} (hi : i < cl d n t) :
    vrefS_ok d (wV m d) (uV m d) (hV fin d) n hv j t i :=
  ⟨uc_ok' V hd hn hhv hi hj, fun c hc => ⟨wc_ok' V hd hn hhv hi hc, Hs_ok' hS hc⟩⟩

theorem vAbs_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V)
    (hS : StOk fin d n hv j t) {i : Nat} (hi : i < cl d n t) :
    vAbs_ok d (wV m d) (uV m d) (hV fin d) n hv j t i :=
  ⟨vrefS_ok' V hd hn hhv hj hS hi, uc_ok' V hd hn hhv hi hj,
    fun c hc => (wc_ok' V hd hn hhv hi hc), fun c hc => hS.1 c hc⟩

theorem tolV_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V)
    (hS : StOk fin d n hv j t) {i : Nat} (hi : i < cl d n t) :
    tolV_ok d (wV m d) (uV m d) (hV fin d) n hv j t i := vAbs_ok' V hd hn hhv hj hS hi

theorem Step_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V)
    (hS : StOk fin d n hv j t) (ht : t < nch d n) {Y : Nat → Nat → F32} {c : Nat}
    (hY : (Y t c).isFinite = true) (hc : c < d.K) :
    Step_ok d (kV m d) (wV m d) (uV m d) (gV m d) (hV fin d) n hv j t Y c :=
  ⟨glast_ok' V hn hhv ht, hY, fun i hi =>
    ⟨kc_ok' V hd hn hhv hi hc, Gam_ok' V hn hhv ht hi, vrefS_ok' V hd hn hhv hj hS hi⟩⟩

theorem errStep_ok' (V : Vals m d) (hd : d.ok) (hn : n < d.N) (hhv : hv < d.HV) (hj : j < d.V)
    (hS : StOk fin d n hv j t) (ht : t < nch d n) :
    errStep_ok d (kV m d) (wV m d) (uV m d) (gV m d) (hV fin d) n hv j t :=
  ⟨fun a ha i hi => kc_ok' V hd hn hhv hi ha,
    fun i hi => ⟨Gam_ok' V hn hhv ht hi, vAbs_ok' V hd hn hhv hj hS hi⟩,
    fun i hi c hc => kc_ok' V hd hn hhv hi hc, glast_ok' V hn hhv ht,
    fun c hc => hS.1 c hc⟩

end Ok

end Claims.ChunkDeltaH.P
