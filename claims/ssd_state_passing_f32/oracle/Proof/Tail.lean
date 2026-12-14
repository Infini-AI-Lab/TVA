import Claim
import TVA.Proof
import Proof.Inv
import Proof.Reads
import Proof.IntFacts
import Proof.Vals
import Proof.Num

/-!
# The end of a trip

`safe_tail` walks the lines every trip ends with, with or without initial states: `tl.exp` of the
decay, the scale (`0` where the request changes without initial states), `tl.mul_add`, and the
store into the next slot. It proves the stored values within the claim's tolerance.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- The lanes of a block mask: lane `k` of `offs < n` is enabled when `pm·1024 + k < n`. -/
theorem mask_lane' {offs_m : Tensor [BL - 0] I32} {pm n : Nat} (hn : n < 2 ^ 31)
    (hoff : ∀ k : Fin BL, (offs_m.get1 k).toInt = ((pm * BL + k : Nat) : Int)) (k : Fin BL) :
    (offs_m.ltS (IntV.ofNat n : I32)).get1 k = decide (pm * BL + k < n) := by
  rw [Tensor.get1_ltS, IntV.lt_eq, hoff k, IntV.I32.toInt_ofNat hn]
  simp only [Nat.cast_lt]

/-- The lanes of a block mask, as `tl.lt` with the broadcast bound. -/
theorem mask_lane'' {offs_m : Tensor [BL - 0] I32} {pm n : Nat} (hn : n < 2 ^ 31)
    (hoff : ∀ k : Fin BL, (offs_m.get1 k).toInt = ((pm * BL + k : Nat) : Int)) (k : Fin BL) :
    (Tensor.lt offs_m (bc (IntV.ofNat n : I32) : Tensor [BL - 0] I32)).get1 k = decide (pm * BL + k < n) :=
  mask_lane' hn hoff k

/-- The lanes of an access to buffer elements: lane `k` addresses element `g k` when enabled. -/
theorem addrs_lane {dt : DType} (b : Buf dt) {pm n : Nat} {ptrs : Tensor [BL - 0] (Ptr dt)}
    {mask : Tensor [BL - 0] Bool} {g : Fin BL → Nat}
    (hm : ∀ k : Fin BL, mask.get1 k = decide (pm * BL + k < n))
    (hp : ∀ k : Fin BL, ptrs.get1 k = b.ptr (g k)) :
    b.Addrs (tl.addrs ptrs (some mask)) (fun i : Idx [BL - 0] => g i.1)
      (fun i : Idx [BL - 0] => decide (pm * BL + (i.1 : Nat) < n)) :=
  Buf.addrs_of_get b (fun i => hm i.1) (fun i _ => hp i.1)

/-- The elements the enabled lanes of a block access address through `idxf`. -/
def laneSet (idxf : Nat → Nat) (pm n : Nat) : Set Nat :=
  {j | ∃ k : Fin BL, pm * BL + k < n ∧ j = idxf (pm * BL + k)}

/-- **A store of a block of lanes** into the elements `idxf (pm·1024 + k)` of a buffer: the
enabled lanes hold their values afterwards and nothing else changed. -/
theorem safe_store_lanes {α : Type} {E : Env} {R W : Set Int} {Q : α → Mem → Prop} {m : Mem}
    (b : Buf .f32) (idxf : Nat → Nat) {pm n : Nat} {ptrs : Tensor [BL - 0] (Ptr .f32)}
    {mask : Tensor [BL - 0] Bool} {vals : Tensor [BL - 0] F32}
    (hinj : ∀ k k' : Fin BL, pm * BL + k < n → pm * BL + k' < n →
      idxf (pm * BL + k) = idxf (pm * BL + k') → k = k')
    (hin : ∀ k : Fin BL, pm * BL + k < n → idxf (pm * BL + k) < b.len)
    (hm : ∀ k : Fin BL, mask.get1 k = decide (pm * BL + k < n))
    (hp : ∀ k : Fin BL, ptrs.get1 k = b.ptr (idxf (pm * BL + k)))
    (hv : b.Valid m) (hW : b.elems (laneSet idxf pm n) ⊆ W) {k : Unit → Prog α}
    (hk : ∀ m' : Mem,
      (∀ k : Fin BL, pm * BL + k < n →
        m'.read .f32 (b.ptr (idxf (pm * BL + k) : Int)).addr = some (vals.get1 k)) →
      (∀ x, x ∉ b.elems (laneSet idxf pm n) → m' x = m x) → (∀ x, m x ≠ none → m' x ≠ none) →
      Safe E R (W \ b.elems (laneSet idxf pm n)) Q m' (k ())) :
    Safe E R W Q m (tl.store ptrs vals (some mask) >>= k) := by
  have himg : Buf.img (fun i : Idx [BL - 0] => idxf (pm * BL + (i.1 : Nat)))
      (fun i : Idx [BL - 0] => decide (pm * BL + (i.1 : Nat) < n)) = laneSet idxf pm n := by
    ext j
    constructor
    · rintro ⟨i, hi, rfl⟩
      exact ⟨i.1, of_decide_eq_true hi, rfl⟩
    · rintro ⟨k, hk, rfl⟩
      exact ⟨(k, ()), decide_eq_true hk, rfl⟩
  have hA := addrs_lane b hm hp
  refine safe_store_buf b hA (fun i hi => hin i.1 (of_decide_eq_true hi)) ?_ hv (by rw [himg]; exact hW)
    (fun m' hr hf hpres => ?_)
  · intro i j hi hj e
    have := hinj i.1 j.1 (of_decide_eq_true hi) (of_decide_eq_true hj) e
    exact Prod.ext this rfl
  · rw [himg] at hf ⊢
    refine hk m' (fun k hk => ?_) hf hpres
    exact hr (k, ()) (decide_eq_true hk)

/-- What a trip leaves after its store into slot `t + 1`: the lanes hold the new state, nothing
outside the slot changed, and no byte vanished. -/
def Stored (d : Inst) (pm h t : Nat) (m₁ : Mem) (r : Tensor [BL] F32) (m' : Mem) : Prop :=
  (∀ k : Fin BL, pm * BL + k < d.dim →
    slotRead d h (t + 1) (pm * BL + k) m' = some (r.get1 k)) ∧
  (∀ x, x ∉ slotW d h pm (t + 1) → m' x = m₁ x) ∧ (∀ x, m₁ x ≠ none → m' x ≠ none)

/-- **The store into slot `t + 1`**: the statement `if c < nchunks - 1: tl.store(out_ptrs, ...)
else: tl.store(final_ptrs, ...)`, the slot being `out`'s chunk `t + 1` or `final_states`
(`cond` says which). -/
theorem safe_slot_store {α : Type} {d : Inst} (hd : d.ok) {P : Platform} {pm h t : Nat}
    (hh : h < d.nheads) (ht : t < d.nchunks) {m₁ : Mem}
    (hvo : d.out.Valid m₁) (hvf : d.finalst.Valid m₁) {mask : Tensor [BL - 0] Bool}
    {out_ptrs final_ptrs : Tensor [BL - 0] (Ptr .f32)} {cond : Bool}
    (hcond : cond = true ↔ t + 1 < d.nchunks)
    (hmask : ∀ k : Fin BL, mask.get1 k = decide (pm * BL + k < d.dim))
    (hop : ∀ k : Fin BL, out_ptrs.get1 k = d.out.ptr (stIdx d (t + 1) h (pm * BL + k) : Int))
    (hfp : ∀ k : Fin BL, final_ptrs.get1 k = d.finalst.ptr (finIdx d h (pm * BL + k) : Int))
    {r : Tensor [BL] F32} {Q : α → Mem → Prop} {k : Unit → Prog α}
    (hk : ∀ (m' : Mem) (W' : Set Int), Stored d pm h t m₁ r m' →
      Safe ((launch d).env P) (Rin d) W' Q m' (k ())) :
    Safe ((launch d).env P) (Rin d) (slotW d h pm (t + 1)) Q m₁
      ((if cond = true then tl.store out_ptrs r (some mask) else tl.store final_ptrs r (some mask)) >>= k) := by
  have hlane_mem : ∀ k : Fin BL, pm * BL + k < d.dim → pm * BL + k ∈ lanes d pm := by
    intro k hk; exact ⟨by omega, by have := k.isLt; omega, hk⟩
  have hsub : ∀ idxf : Nat → Nat, ∀ S : Set Nat, (∀ m ∈ lanes d pm, idxf m ∈ S) →
      laneSet idxf pm d.dim ⊆ S := by
    rintro idxf S hS j ⟨k, hk, rfl⟩
    exact hS _ (hlane_mem k hk)
  by_cases hlt : t + 1 < d.nchunks
  · rw [ite_eq_left (hcond.mpr hlt)]
    refine safe_store_lanes d.out (fun m => stIdx d (t + 1) h m) (n := d.dim) ?_ ?_ hmask hop hvo ?_
      (fun m' hread hframe hpres => hk m' _ ?_)
    · intro k k' hk hk' e
      have := (stIdx_inj hh hh hk hk' e).2.2
      exact Fin.ext (by omega)
    · intro k hk
      exact lt_of_lt_of_le (stIdx_lt hlt hh hk) hd.out_len
    · rw [slotW_out hlt]
      exact d.out.elems_mono (hsub _ _ fun m hm => ⟨m, hm, rfl⟩)
    · have hW : d.out.elems (laneSet (fun m => stIdx d (t + 1) h m) pm d.dim) ⊆
          slotW d h pm (t + 1) := by
        rw [slotW_out hlt]
        exact d.out.elems_mono (hsub _ _ fun m hm => ⟨m, hm, rfl⟩)
      refine ⟨fun k hk => ?_, fun x hx => hframe x (fun hxs => hx (hW hxs)), hpres⟩
      unfold slotRead
      rw [ite_eq_left hlt]
      exact hread k hk
  · have hlt' : t + 1 = d.nchunks := by omega
    rw [ite_eq_right (fun h' => hlt (hcond.mp h'))]
    refine safe_store_lanes d.finalst (fun m => finIdx d h m) (n := d.dim) ?_ ?_ hmask hfp hvf ?_
      (fun m' hread hframe hpres => hk m' _ ?_)
    · intro k k' hk hk' e
      have := (finIdx_inj hk hk' e).2
      exact Fin.ext (by omega)
    · intro k hk
      exact lt_of_lt_of_le (finIdx_lt hh hk) hd.fin_len
    · rw [hlt', slotW_fin]
      exact d.finalst.elems_mono (hsub _ _ fun m hm => ⟨m, hm, rfl⟩)
    · have hW : d.finalst.elems (laneSet (fun m => finIdx d h m) pm d.dim) ⊆
          slotW d h pm (t + 1) := by
        rw [hlt', slotW_fin]
        exact d.finalst.elems_mono (hsub _ _ fun m hm => ⟨m, hm, rfl⟩)
      refine ⟨fun k hk => ?_, fun x hx => hframe x (fun hxs => hx (hW hxs)), hpres⟩
      unfold slotRead
      rw [ite_eq_right hlt]
      exact hread k hk

/-- **The new state's lanes are within the tolerance**: `scale · state + new_states` with `scale`
the decay's `exp` (or `0` where `sm` is false). The premises say what the state, the new
contribution and the decay are. -/
theorem slot_values {d : Inst} (hd : d.ok) {P : Platform} (hP : Device P) {init : Mem}
    {pm h t : Nat} (hh : h < d.nheads) (ht : t < d.nchunks)
    (sm : Bool) (dA_cs ev : F32) (he : P.math .exp .binary32 dA_cs ev)
    (states new_states r : Tensor [BL] F32)
    (hS : ∀ k : Fin BL, pm * BL + k < d.dim → VV init d → (states.get1 k).isFinite = true ∧
      (sm = true → |(states.get1 k).toReal - xRef d (vS init d) (vD init d) (vI init d) h (pm * BL + k) t| ≤
        tolIn d (vS init d) (vD init d) (vI init d) h (pm * BL + k) t))
    (hZ : sm = false → ∀ k : Fin BL, pm * BL + k < d.dim →
      xRef d (vS init d) (vD init d) (vI init d) h (pm * BL + k) t = 0 ∧
        tolIn d (vS init d) (vD init d) (vI init d) h (pm * BL + k) t = 0)
    (hN : ∀ k : Fin BL, pm * BL + k < d.dim → VV init d →
      (new_states.get1 k).isFinite = true ∧
        (new_states.get1 k).toReal = newV d (vS init d) t h (pm * BL + k))
    (hA : sm = true → VV init d → dA_cs.isFinite = true ∧
      |dA_cs.toReal - dRef d (vD init d) h t| ≤ dErr d (vD init d) h t)
    (hmul : ∀ i : Idx [BL],
      FloatV.NaNEq (FloatV.add (FloatV.mul (if sm then ev else FloatV.litF32 (FloatV.ofPat 0))
        (states.get i)) (new_states.get i)) (r.get i) ∨
      ((launch d).env P).fusion = true ∧ FloatV.NaNEq (FloatV.fma
        (if sm then ev else FloatV.litF32 (FloatV.ofPat 0)) (states.get i) (new_states.get i)) (r.get i)) :
    ∀ k : Fin BL, pm * BL + k < d.dim → SlotOk init d h (pm * BL + k) (t + 1) (r.get1 k) := by
  have hn0 := hd.nreq_pos
  intro k hk hV
  have hm : pm * BL + k < d.dim := hk
  obtain ⟨hsf, hse⟩ := hS k hk hV
  obtain ⟨hnf, hnn'⟩ := hN k hk hV
  have hmul' := hmul (k, ())
  obtain ⟨hok1, hok2⟩ := ok_of_vals hV hh hm hn0 (show t + 1 ≤ d.nchunks by omega)
  refine ⟨?_, hok1, hok2, ?_⟩ <;>
  · cases sm with
    | true =>
      obtain ⟨hdf, hde⟩ := hA rfl hV
      simp only [ite_true] at hmul'
      obtain ⟨hef, hprod, hmag⟩ := prod_exp hP.expF32 hV hh hm ht hdf hde he (hse rfl)
      have := chunk_final hV hh hm ht hef hsf hnf hnn' hprod hmag hmul'
      first | exact this.1 | exact this.2
    | false =>
      obtain ⟨hx0, ht0⟩ := hZ rfl k hk
      simp only [Bool.false_eq_true, ite_false] at hmul'
      have hz : (FloatV.litF32 (FloatV.ofPat 0) : F32).toReal = 0 := by simp
      have hzf : (FloatV.litF32 (FloatV.ofPat 0) : F32).isFinite = true := by
        simpa using FloatV.isFinite_ofPat_zero Format.binary32_regular
      have := chunk_final hV hh hm ht hzf hsf hnf hnn' (by rw [hz, hx0, ht0]; simp)
        (by rw [hz, hx0, ht0]; simp) hmul'
      first | exact this.1 | exact this.2

end Claims.SsdStatePassing
