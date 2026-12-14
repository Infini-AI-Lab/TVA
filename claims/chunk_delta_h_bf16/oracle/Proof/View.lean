import Proof.TripSpec
import Proof.FootAux1

/-!
# `chunk_delta_h_bf16`: what a program reads lies in the tensors' elements

The matrices a program loads (the tokens of its sequence in `k`, `w`, `u`, the gate `g`, the initial
state `h0`) are made of elements of the tensors (`kElems`, ...). The generated disjointness conditions
are about those elements, so the read footprint is stated there.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

open Claims.ChunkDeltaH (kElems wElems uElems gElems hinElems)

/-- The key head of a value head is a head. -/
theorem kHead_lt {d : Inst} (hd : d.ok) {hv : Nat} (hhv : hv < d.HV) : kHead d hv < d.H := by
  have hHle : d.H ≤ d.HV := Nat.le_of_dvd hd.HV_pos hd.H_dvd'
  unfold kHead
  have hdv : 0 < d.HV / d.H := Nat.div_pos hHle hd.H_pos
  rw [Nat.div_lt_iff_lt_mul hdv]
  obtain ⟨c, hc⟩ := hd.H_dvd'
  have : d.HV / d.H = c := by rw [hc]; exact Nat.mul_div_cancel_left _ hd.H_pos
  rw [this]; rw [hc] at hhv; linarith

/-- A `bind` of a conditional is the conditional of the `bind`s (the translation's `let x ← (if c then A
else B)`: a join point). -/
theorem ite_bind_join {c : Prop} [Decidable c] {β α : Type} (A B : Prog β) (k : β → Prog α) :
    (if c then A else B).bind k = if c then A.bind k else B.bind k := by
  by_cases h : c <;> simp [h]

/-- A matrix whose elements are elements of `S` has its bytes in `b.elems S`. -/
theorem matrix_sub_of {dt : DType} (b : Buf dt) {e s0 s1 M N : Nat} {S : Set Nat}
    (h : ∀ r c, r < M → c < N → e + r * s0 + c * s1 ∈ S) :
    b.matrix e s0 s1 M N ⊆ b.elems S :=
  b.elems_mono fun _ ⟨r, c, hr, hc, hx⟩ => hx ▸ h r c hr hc

/-- The `w` matrix of the tokens of sequence `n` (the row-major token rows). -/
theorem w_view {d : Inst} (hd : d.ok) {n hv r c : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hr : r < lenOf d n) (hc : c < d.K) :
    (bosOf d n * d.HV + hv) * d.K + r * (d.HV * d.K) + c * 1 ∈ wElems d := by
  have h := wIdx_mem (row_lt hd hn) (tok_lt hd hn hr) hhv hc
  have e : (bosOf d n * d.HV + hv) * d.K + r * (d.HV * d.K) + c * 1 =
      wIdx d (rowOf d n) (startOf d n + r) hv c := by
    unfold wIdx bosOf; ring
  rw [e]; exact h

theorem u_view {d : Inst} (hd : d.ok) {n hv r c : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hr : r < lenOf d n) (hc : c < d.V) :
    (bosOf d n * d.HV + hv) * d.V + r * (d.HV * d.V) + c * 1 ∈ uElems d := by
  have h := uIdx_mem_u (row_lt hd hn) (tok_lt hd hn hr) hhv hc
  have e : (bosOf d n * d.HV + hv) * d.V + r * (d.HV * d.V) + c * 1 =
      uIdx d (rowOf d n) (startOf d n + r) hv c := by
    unfold uIdx bosOf; ring
  rw [e]; exact h

/-- The `k` matrix is read transposed: state rows `r`, tokens `c`. -/
theorem k_view {d : Inst} (hd : d.ok) {n hv r c : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hr : r < d.K) (hc : c < lenOf d n) :
    (bosOf d n * d.H + kHead d hv) * d.K + r * 1 + c * (d.H * d.K) ∈ kElems d := by
  have h := kIdx_mem (row_lt hd hn) (tok_lt hd hn hc) (kHead_lt hd hhv) hr
  have e : (bosOf d n * d.H + kHead d hv) * d.K + r * 1 + c * (d.H * d.K) =
      kIdx d (rowOf d n) (startOf d n + c) (kHead d hv) r := by
    unfold kIdx bosOf; ring
  rw [e]; exact h

theorem g_view {d : Inst} (hd : d.ok) {n hv s : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hs : s < lenOf d n) : gIdx d (rowOf d n) (startOf d n + s) hv ∈ gElems d :=
  gIdx_mem (row_lt hd hn) (tok_lt hd hn hs) hhv

/-- The `h0` matrix of a sequence and head (`[K, V]` layout: rows are state rows). -/
theorem h0_view {d : Inst} (hvf : d.vf = false) {n hv r c : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hr : r < d.K) (hc : c < d.V) :
    (n * d.HV + hv) * d.K * d.V + r * d.V + c * 1 ∈ hinElems d := by
  have h := sIdx_mem_hin hn hhv hr hc
  have e : (n * d.HV + hv) * d.K * d.V + r * d.V + c * 1 = sIdx d n hv r c := by
    simp only [sIdx, hvf, Bool.false_eq_true, ite_false]; ring
  rw [e]; exact h

/-- The `h0` matrix in the `[V, K]` layout (rows are value columns). -/
theorem h0_view_vf {d : Inst} (hvf : d.vf = true) {n hv r c : Nat} (hn : n < d.N) (hhv : hv < d.HV)
    (hr : r < d.V) (hc : c < d.K) :
    (n * d.HV + hv) * d.K * d.V + r * d.K + c * 1 ∈ hinElems d := by
  have h := sIdx_mem_hin hn hhv hc hr
  have e : (n * d.HV + hv) * d.K * d.V + r * d.K + c * 1 = sIdx d n hv c r := by
    simp only [sIdx, hvf, ite_true]; ring
  rw [e]; exact h

end Claims.ChunkDeltaH.P
