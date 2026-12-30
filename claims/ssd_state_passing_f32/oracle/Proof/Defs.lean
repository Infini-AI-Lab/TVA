import Claim
import TVA.Proof

/-!
# Names for the proof

Index arithmetic of the claim's tensors under the names the proof uses (`stIdx` for `states` and
`out`, `inIdx`, `finIdx`), the block size, and the facts that read the claim's `Inst.ok`: the
storages' lengths from the per-element `_fits`, and the instance's `int32` bounds.
-/
namespace Claims.SsdStatePassing

open TVA

/-- `BLOCK_SIZE`. -/
def BL : Nat := 1024

/-- The grid's `x`. -/
def gx (d : Inst) : Nat := (d.dim + BL - 1) / BL

/-- The chunk stride `nheads · dim` of `states`, `out` and `initial_states`' request stride. -/
def sSc (d : Inst) : Nat := d.nheads * d.dim

/-- Element `(0, c, h, m)` of `states` and of `out`. -/
def stIdx (d : Inst) (c h m : Nat) : Nat := c * (d.nheads * d.dim) + h * d.dim + m

/-- Element `(r, h, m)` of `initial_states`. -/
def inIdx (d : Inst) (r h m : Nat) : Nat := r * (d.nheads * d.dim) + h * d.dim + m

/-- Element `(0, h, m)` of `final_states`. -/
def finIdx (d : Inst) (h m : Nat) : Nat := h * d.dim + m

theorem statesIdx_eq (d : Inst) (c h m : Nat) : statesIdx d c h m = stIdx d c h m := rfl
theorem outIdx_eq (d : Inst) (c h m : Nat) : outIdx d c h m = stIdx d c h m := rfl
theorem initstIdx_eq (d : Inst) (r h m : Nat) : initstIdx d r h m = inIdx d r h m := rfl
theorem finalstIdx_eq (d : Inst) (h m : Nat) : finalstIdx d h m = finIdx d h m := rfl

/-- `BLOCK_SIZE` is `1024`. -/
theorem BL_eq : BL = 1024 := rfl

section Mem
variable {d : Inst}

theorem mem_statesElems {c h m : Nat} (hc : c < d.nchunks) (hh : h < d.nheads) (hm : m < d.dim) :
    stIdx d c h m ∈ statesElems d := ⟨c, h, m, hc, hh, hm, rfl⟩

theorem mem_outElems {c h m : Nat} (hc : c < d.nchunks) (hh : h < d.nheads) (hm : m < d.dim) :
    stIdx d c h m ∈ outElems d := ⟨c, h, m, hc, hh, hm, rfl⟩

theorem mem_dAElems {h c p : Nat} (hh : h < d.nheads) (hc : c < d.nchunks) (hp : p < d.chunk) :
    dAIdx d h c p ∈ dAElems d := ⟨h, c, p, hh, hc, hp, rfl⟩

theorem mem_initstElems {r h m : Nat} (hr : r < d.nreq) (hh : h < d.nheads) (hm : m < d.dim) :
    inIdx d r h m ∈ initstElems d := ⟨r, h, m, hr, hh, hm, rfl⟩

theorem mem_finalstElems {h m : Nat} (hh : h < d.nheads) (hm : m < d.dim) :
    finIdx d h m ∈ finalstElems d := ⟨h, m, hh, hm, rfl⟩

theorem mem_seqElems {t : Nat} (ht : t < d.seqlen) : t ∈ seq_idxElems d := ⟨t, ht, rfl⟩

theorem mem_coElems {k : Nat} (hk : k < d.nmeta) : k ∈ chunk_offsetsElems d := ⟨k, hk, rfl⟩

end Mem

section Ok
variable {d : Inst}

theorem Inst.ok.states_len (hd : d.ok) : d.nchunks * (d.nheads * d.dim) ≤ d.states.len :=
  by rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.states_fits

theorem Inst.ok.out_len (hd : d.ok) : d.nchunks * (d.nheads * d.dim) ≤ d.out.len :=
  by rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.out_fits

theorem Inst.ok.dA_len (hd : d.ok) : d.nheads * (d.nchunks * d.chunk) ≤ d.dA.len :=
  by rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 hd.dA_fits

theorem Inst.ok.init_len (hd : d.ok) (hi : d.hasInit = true) :
    d.nreq * (d.nheads * d.dim) ≤ d.initst.len :=
  by rw [← Nat.mul_assoc]; exact Nat.mul_le_of_fits3 (hd.initst_fits hi)

theorem Inst.ok.fin_len (hd : d.ok) : d.nheads * d.dim ≤ d.finalst.len := by
  rcases Nat.eq_zero_or_pos d.nheads with h0 | h0
  · simp [h0]
  rcases Nat.eq_zero_or_pos d.dim with h1 | h1
  · simp [h1]
  have := hd.finalst_fits (d.nheads - 1) (d.dim - 1) (by omega) (by omega)
  simp only [finalstIdx] at this
  have e : (d.nheads - 1) * d.dim + d.dim = d.nheads * d.dim := by
    rw [← Nat.succ_mul]; congr 1; omega
  omega

theorem Inst.ok.seq_len (hd : d.ok) : d.seqlen ≤ d.seq_idx.len := by
  rcases Nat.eq_zero_or_pos d.seqlen with h0 | h0
  · omega
  · have := hd.seq_idx_fits (d.seqlen - 1) (by omega)
    simp only [seq_idxIdx] at this
    omega

theorem Inst.ok.offs_len (hd : d.ok) (hi : d.hasInit = true) : d.nmeta ≤ d.chunk_offsets.len := by
  rcases Nat.eq_zero_or_pos d.nmeta with h0 | h0
  · omega
  · have := hd.chunk_offsets_fits hi (d.nmeta - 1) (by omega)
    simp only [chunk_offsetsIdx] at this
    omega

theorem Inst.ok.init_lt_nat (hd : d.ok) (hi : d.hasInit = true) :
    (d.nreq - 1) * (d.nheads * d.dim) < 2 ^ 31 := by
  have h := hd.init_lt hi
  have e : ((d.nreq : ℤ) - 1) = ((d.nreq - 1 : ℕ) : ℤ) := by have := hd.nreq_pos; omega
  rw [e] at h
  exact_mod_cast h

theorem Inst.ok.heads_lt (hd : d.ok) : d.nheads < 2 ^ 16 := hd.grid_z

end Ok

end Claims.SsdStatePassing
