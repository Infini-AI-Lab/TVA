import Proof.Scalars

/-!
# What `Assumes` gives about a request

The request facts `Assumes.reqs` states about `qo_indptr`, `kv_indptr` and `kv_indices`, in the integers
the walk loads (`valQo`, `val32`, `val64`), and the sizes of request `b` they give.
-/

namespace Claims.ExtendAttn

open TVA

/-- The facts of request `b` (`Assumes.reqs`): `0 ≤ qo[b] ≤ qo[b+1] ≤ T`, `qo[b+1] - qo[b] ≤ max_len_extend`,
`0 ≤ kv_indptr[b] ≤ kv_indptr[b+1] ≤ NI`, at most `2^18` positions, and every prefix slot in the cache. -/
theorem req_facts {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) :
    (0 ≤ pu.valQo b ∧ pu.valQo b ≤ pu.valQo (b + 1) ∧ pu.valQo (b + 1) ≤ d.T ∧
      pu.valQo (b + 1) - pu.valQo b ≤ d.maxExt ∧ 0 ≤ pu.val32 b ∧ pu.val32 b ≤ pu.val32 (b + 1) ∧
      pu.val32 (b + 1) ≤ d.NI ∧
      (pu.val32 (b + 1) - pu.val32 b) + (pu.valQo (b + 1) - pu.valQo b) ≤ 2 ^ 18) ∧
    ∀ j, j < pu.pre b → 0 ≤ pu.val64 (pu.ks b + j) ∧ pu.val64 (pu.ks b + j) < d.S := by
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨h0, h01⟩, h1T⟩, h1m⟩, hk0⟩, hk01⟩, hkNI⟩, hsum⟩, hslot⟩ := pu.asm.reqs b hb
  refine ⟨⟨h0, h01, h1T, h1m, hk0, hk01, hkNI, ?_⟩, hslot⟩
  simpa using hsum

/-- The sizes of request `b`: its new tokens lie among the `T`, its cached-part slots among the `NI`,
and the lengths are bounded. -/
theorem req_sizes {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) :
    pu.qs b + pu.ext b ≤ d.T ∧ pu.ext b ≤ d.maxExt ∧
      pu.ks b + pu.pre b ≤ d.NI ∧ pu.pre b + pu.ext b ≤ 2 ^ 18 := by
  obtain ⟨⟨h0, h01, h1T, h1m, hk0, hk01, hkNI, hsum⟩, -⟩ := req_facts pu hb
  have e1 := pu.qs_cast h0
  have e2 := pu.ext_cast h01
  have e3 := pu.ks_cast hk0
  have e4 := pu.pre_cast hk01
  refine ⟨by omega, by omega, by omega, by omega⟩

/-- The custom mask's facts of request `b` (`Assumes.masks`, with the custom mask): `mask_indptr[b] ≥ 0`,
the window offset bounds, the block inside `custom_mask`, and the tree mask (each new token attends
itself and no later new token). -/
theorem mask_facts {d : Inst} {init : Mem} (pu : PreU d init) (hcm : d.cm = true) {b : Nat}
    (hb : b < d.batch) :
    (0 ≤ (pu.mip b).toInt ∧ (0 < d.sw → 0 ≤ (pu.wko b).toInt ∧ (pu.wko b).toInt ≤ 2 ^ 40)) ∧
    pu.mstart b + pu.ext b * (pu.pre b + pu.ext b + pu.woff b) ≤ d.NM ∧
    ∀ i, i < pu.ext b → pu.cmask (pu.maskidx b i i) = true ∧
      ∀ j, i < j → j < pu.ext b → pu.cmask (pu.maskidx b i j) = false := by
  obtain ⟨⟨hm, hNM⟩, hdiag⟩ := pu.asm.masks hcm b hb
  refine ⟨by simpa using hm, by simpa using hNM, fun i hi => ?_⟩
  obtain ⟨h1, h2⟩ := hdiag i hi
  exact ⟨h1, fun j hij hj => by simpa using h2 j hij hj⟩

/-- A finite `bfloat16` reads as its rational value. -/
theorem val?_of_finite {x : BF16} (hf : x.isFinite = true) : DType.val? .bf16 x = some x.toRat := by
  rw [DType.val?_bf16]
  exact ⟨hf, rfl⟩

/-! ## The value assumptions, in the forms the walk uses -/

theorem vals_q' {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) {i : Nat}
    (hi : i < pu.ext b) {h : Nat} (hh : h < d.H) {e : Nat} (he : e < d.D) :
    (pu.q (pu.qs b + i) h e).isFinite = true :=
  pu.asm.vals_q b hb i hi h hh e he

theorem vals_k' {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) {i : Nat}
    (hi : i < pu.ext b) {g : Nat} (hg : g < d.HKV) {e : Nat} (he : e < d.D) :
    (pu.k (pu.qs b + i) g e).isFinite = true ∧ (pu.v (pu.qs b + i) g e).isFinite = true ∧
      |((pu.v (pu.qs b + i) g e).toRat : ℝ)| ≤ 2 ^ 100 := by
  obtain ⟨⟨h1, h2⟩, -, h3⟩ := pu.asm.vals_k b hb i hi g hg e he
  have h3' : |((pu.v (pu.qs b + i) g e).toRat : ℝ)| ≤ ((2 ^ 100 : ℕ) : ℝ) := h3
  exact ⟨h1, h2, by exact_mod_cast h3'⟩

theorem vals_kb' {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) {j : Nat}
    (hj : j < pu.pre b) {g : Nat} (hg : g < d.HKV) {e : Nat} (he : e < d.D) :
    (pu.kb (pu.slot b j) g e).isFinite = true ∧ (pu.vb (pu.slot b j) g e).isFinite = true ∧
      |((pu.vb (pu.slot b j) g e).toRat : ℝ)| ≤ 2 ^ 100 := by
  obtain ⟨⟨h1, h2⟩, -, h3⟩ := pu.asm.vals_kb b hb j hj g hg e he
  have h3' : |((pu.vb (pu.slot b j) g e).toRat : ℝ)| ≤ ((2 ^ 100 : ℕ) : ℝ) := h3
  exact ⟨h1, h2, by exact_mod_cast h3'⟩

theorem vals_score' {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) {h : Nat}
    (hh : h < d.H) {i : Nat} (hi : i < pu.ext b) {j : Nat} (hj : j < pu.pre b + pu.ext b)
    (ha : pu.att b i j) : pu.scoremag b h i j ≤ 2 ^ 12 := by
  have := (pu.asm.vals_score b hb h hh i hi j hj ha).2
  exact_mod_cast this

end Claims.ExtendAttn
