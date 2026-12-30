import Proof.Store

/-!
# `slot_mappings_i64`: the padding program

Program `(g, R)` loads `query_start_loc[R]` and stores `-1` at the elements `(g, t)` for
`query_start_loc[R] ≤ t < max_num_tokens`, in the loop `gen_..._L103`. This file has one trip
(`safe_trip_pad`) and the facts every loop over tokens uses (`trip_var`, `inv_init`).
-/

namespace Claims.SlotMappings

open TVA

/-- The initial memory is a memory of `Inv`. -/
theorem inv_init {d : Inst} {init : Mem} (hpre : Pre d init) : Inv d init init := by
  unfold Pre at hpre
  exact ⟨fun _ _ => rfl, hpre.2.2.2.2.2.2.2.2.1⟩

/-- The induction variable of trip `t` of a loop from `L ≥ 0` below `H ≤ 2^22`: the token
`L + 1024 t`. -/
theorem trip_var {lo : I32} {L H : Int} (hlo : lo.toInt = L) (hL : 0 ≤ L) (hH : H ≤ 2 ^ 22)
    {t : Nat} (ht : L + 1024 * t < H) :
    (IntV.ofInt (lo.toInt + (t : Int) * (IntV.ofInt 1024 : I32).toInt) : I32).toInt =
      ((L + 1024 * t).toNat : Nat) := by
  rw [toInt_1024, hlo, Int.toNat_of_nonneg (by omega)]
  rw [IntV.I32.toInt_ofInt (by omega)]
  ring

/-- An input buffer is valid in a memory of `Inv`. -/
theorem valid_inv {d : Inst} (hd : d.ok) {init m : Mem} (hm : Inv d init m) {dt : DType} {b : Buf dt}
    (hv : b.Valid init) : b.Valid m :=
  Buf.valid_of_agree hv fun x hx => by
    by_cases h : x ∈ outT d
    · exact hm.2.2.2.2 x (outT_sub_bytes hd h)
    · rw [hm.1 x h]; exact hv.2.2.2 x hx

open Translated.Claims.SlotMappings in
/-- **One trip of the padding loop** (`gen_..._L103`): the tokens `[X, min N (X + 1024))` get `-1`. -/
theorem safe_trip_pad {d : Inst} {init : Mem} (hd : d.ok) (E : Env) {g : Nat} (hg : g < d.G)
    {P : Ptr .i64} (hP : P = d.slot_mappings.ptr ((g * d.S : Nat) : Int)) {i : I32} {X : Nat}
    (hi : i.toInt = X) (hXH : (X : Int) < d.N) {m : Mem} (hm : Inv d init m) :
    Safe E (Rall d) (d.slot_mappings.elems (tok d g X (min (d.N : Int) (X + 1024))))
      (fun _ m' => (∀ x : Nat, X ≤ x → (x : Int) < min (d.N : Int) (X + 1024) →
          ∃ w : I64, m'.read .i64 (d.slot_mappings.ptr ((g * d.S + x : Nat) : Int)).addr = some w ∧
            w.toInt = -1) ∧
        (∀ z, z ∉ d.slot_mappings.elems (tok d g X (min (d.N : Int) (X + 1024))) → m' z = m z) ∧
        (∀ z, m z ≠ none → m' z ≠ none))
      m (gen_compute_slot_mappings_kernel_L103 (IntV.ofNat d.N) P i ()) := by
  have hN := hd.N_le
  have hX : X ≤ 2 ^ 22 := by
    have : (d.N : Int) ≤ 2 ^ 22 := by exact_mod_cast hN
    omega
  simp only [gen_compute_slot_mappings_kernel_L103]
  refine safe_convert (d := .i32) (d' := .i64) (x := (bc (IntV.ofInt (-1) : I32) : Tensor [1024] I32))
    (fun _ => ⟨_, rfl⟩) fun c hc => ?_
  refine safe_last ?_
  refine safe_store_row hd hg (le_refl _) hP (offset_lane hi hX) (IntV.I32.toInt_ofNat (by omega)) hXH
    c (fun _ h => h) hm.2 fun m' hread hfr hpres => Safe.ret ⟨fun x h1 h2 => ?_, hfr, hpres⟩
  rw [lt_min_iff] at h2
  have hl : x - X < 1024 := by omega
  have h := hread (⟨x - X, hl⟩, ()) (by push_cast; omega)
  rw [show X + (x - X) = x by omega] at h
  refine ⟨_, h, ?_⟩
  rw [ConvRel.toInt_i32_i64 (hc (⟨x - X, hl⟩, ()))]
  exact IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩

end Claims.SlotMappings
