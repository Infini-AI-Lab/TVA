import Proof.Defs
import Proof.NumUtil

/-!
# `chunk_delta_h_bf16`: the quantities of a column read only the cells they name

If two memories agree on the elements of `h` that a chunk's state occupies, the chunk's `Hs`,
`StOk`, `vrefS`, `tolV`, `Step` and `errStep` are the same in both.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- Two memories read the same `bfloat16` elements of `h` in column `j` of chunk `t` (all `K`
rows) of sequence `n` and head `hv`. -/
def SameH (d : Inst) (m m' : Mem) (n hv j t : Nat) : Prop :=
  ∀ c, c < d.K → rdB m' d.h (hIdx d (cbase d n + t) hv c j) = rdB m d.h (hIdx d (cbase d n + t) hv c j)

variable {d : Inst} {init m m' : Mem} {n hv j t : Nat}

/-- The stored state's entries are the same. -/
theorem hV_congr (h : SameH d m m' n hv j t) {c : Nat} (hc : c < d.K) :
    hV m' d (d.cb n + t) hv c j = hV m d (d.cb n + t) hv c j := by
  simp only [hV]; exact congrArg (Option.getD · _) (h c hc)

theorem Hs_congr (h : SameH d m m' n hv j t) {c : Nat} (hc : c < d.K) :
    Hs m' d n hv j t c = Hs m d n hv j t c := by
  simp only [Hs, Claims.ChunkDeltaH.Hs, hV_congr h hc]

/-- `‖h[t]‖` is the same. -/
theorem hn_congr (h : SameH d m m' n hv j t) : hn m' d n hv j t = hn m d n hv j t := by
  rw [hn_eq, hn_eq]
  exact colNorm_congr fun _ hc => Hs_congr h hc

/-- `‖liftMag h[t]‖` is the same. -/
theorem hl_congr (h : SameH d m m' n hv j t) : hl m' d n hv j t = hl m d n hv j t := by
  rw [hl_eq, hl_eq]
  exact colNorm_congr fun c hc => by rw [hV_congr h hc]

/-- `StOk` is the same. -/
theorem StOk_congr (h : SameH d m m' n hv j t) : StOk m' d n hv j t ↔ StOk m d n hv j t := by
  have e2 : Claims.ChunkDeltaH.hn d (hV m' d) n hv j t = Claims.ChunkDeltaH.hn d (hV m d) n hv j t :=
    hn_congr h
  unfold StOk Claims.ChunkDeltaH.StOk Claims.ChunkDeltaH.hn_ok Claims.ChunkDeltaH.Hs_ok
  refine and_congr (forall₂_congr fun c hc => by rw [hV_congr h hc])
    (and_congr (forall₂_congr fun c hc => by rw [hV_congr h hc]) ?_)
  rw [e2]

/-- The reference of the new values is the same. -/
theorem vrefS_congr (h : SameH d m m' n hv j t) (i : Nat) :
    vrefS init m' d n hv j t i = vrefS init m d n hv j t i := by
  simp only [vrefS, Claims.ChunkDeltaH.vrefS]
  rw [Finset.sum_congr rfl fun c hc => by
    have : Claims.ChunkDeltaH.Hs d (hV m' d) n hv j t c = Claims.ChunkDeltaH.Hs d (hV m d) n hv j t c :=
      Hs_congr h (Finset.mem_range.mp hc)
    rw [this]]

/-- The magnitude of a new value is the same. -/
theorem vAbs_congr (h : SameH d m m' n hv j t) (i : Nat) :
    vAbs init m' d n hv j t i = vAbs init m d n hv j t i := by
  have e1 := vrefS_congr (init := init) h i
  have e2 := hl_congr h
  simp only [vAbs, Claims.ChunkDeltaH.vAbs, vrefS, Claims.ChunkDeltaH.vrefS, hl, Claims.ChunkDeltaH.hl] at e1 e2 ⊢
  rw [e1, e2]

/-- The tolerance of a new value is the same. -/
theorem tolV_congr (h : SameH d m m' n hv j t) (i : Nat) :
    tolV init m' d n hv j t i = tolV init m d n hv j t i := by
  have := vAbs_congr (init := init) h i
  simp only [tolV, Claims.ChunkDeltaH.tolV, vAbs] at this ⊢
  rw [this]

/-- One exact step is the same. -/
theorem Step_congr (h : SameH d m m' n hv j t) (Y : Nat → Nat → F32) (c : Nat) :
    Step init m' d n hv j t Y c = Step init m d n hv j t Y c := by
  simp only [Step, Claims.ChunkDeltaH.Step]
  rw [Finset.sum_congr rfl fun i _ => by
    have := vrefS_congr (init := init) h i
    simp only [vrefS] at this
    rw [this]]

/-- The tolerance of a step is the same. -/
theorem errStep_congr (h : SameH d m m' n hv j t) :
    errStep init m' d n hv j t = errStep init m d n hv j t := by
  have e1 : Claims.ChunkDeltaH.hn d (hV m' d) n hv j t = Claims.ChunkDeltaH.hn d (hV m d) n hv j t :=
    hn_congr h
  have e2 : ∀ i, Claims.ChunkDeltaH.vAbs d (wV init d) (uV init d) (hV m' d) n hv j t i =
      Claims.ChunkDeltaH.vAbs d (wV init d) (uV init d) (hV m d) n hv j t i := fun i => vAbs_congr h i
  simp only [errStep, Claims.ChunkDeltaH.errStep, Claims.ChunkDeltaH.gnorm, e2]
  rw [e1]

end Claims.ChunkDeltaH.P
