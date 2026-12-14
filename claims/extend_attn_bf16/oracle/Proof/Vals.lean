import Proof.Base
import TVA.Proof

/-!
# What `Pre` hands over, and the claim's quantities at those values

The generated `Pre` says: the storages are valid, and there are value functions (`qo`, `kvp`, `kvi`, ...,
`q`, `k`, `v`, `kb`, `vb`) that the initial memory holds at the tensors' elements and that satisfy
`Assumes`. `PreU` is that, unpacked once, so that the walk can use the value functions; the proof's
per-program facts (`Q`, the loop invariants) are about the generated quantities (`attnref`, `xrow`, ...) at
these values, written `w.attnref` and so on. Nothing here restates the claim: each `w.x` is the generated
`x` applied to `w`'s value functions, or a value-reading helper (`qv`, `keyK`, `keyV`: the value of an element
as a rational).
-/

namespace Claims.ExtendAttn

open TVA Classical

/-- `BLOCK_N = BLOCK_N_PREFIX = 64`, the H200's choice for head dims up to 256 (the host passes the
literal `64`; the generated model has it as a literal). Reducible, so that `Fin BN` and `Fin 64` are the
same type for the rewriting lemmas. -/
@[reducible] def BN : Nat := 64

/-- **`Pre` unpacked**: the storages' validity, the value functions, the reads that pin them, and `Assumes`. -/
structure PreU (d : Inst) (init : Mem) where
  vq : d.q.Valid init
  vk : d.k.Valid init
  vv : d.v.Valid init
  vo : d.o.Valid init
  vkb : d.kb.Valid init
  vvb : d.vb.Valid init
  vqo : d.qo.Valid init
  vkvp : d.kvp.Valid init
  vkvi : d.kvi.Valid init
  vwko : d.cm = true → d.wko.Valid init
  vmip : d.cm = true → d.mip.Valid init
  vcmask : d.cm = true → d.cmask.Valid init
  qo : Nat → d.qo_t.Val
  kvp : Nat → I32
  kvi : Nat → I64
  mip : Nat → I64
  wko : Nat → I64
  cmask : Nat → Bool
  q : Nat → Nat → Nat → BF16
  k : Nat → Nat → Nat → BF16
  v : Nat → Nat → Nat → BF16
  kb : Nat → Nat → Nat → BF16
  vb : Nat → Nat → Nat → BF16
  rqo : ∀ i0, i0 < (d.batch + 1) → init.read d.qo_t (d.qo.ptr (qoIdx d i0)).addr = some (qo i0)
  rkvp : ∀ i0, i0 < (d.batch + 1) → init.read .i32 (d.kvp.ptr (kvpIdx d i0)).addr = some (kvp i0)
  rkvi : ∀ i0, i0 < d.NI → init.read .i64 (d.kvi.ptr (kviIdx d i0)).addr = some (kvi i0)
  rmip : d.cm = true → ∀ i0, i0 < (d.batch + 1) → init.read .i64 (d.mip.ptr (mipIdx d i0)).addr = some (mip i0)
  rwko : d.cm = true → ∀ i0, i0 < d.NW * min d.sw 1 → init.read .i64 (d.wko.ptr (wkoIdx d i0)).addr = some (wko i0)
  rcmask : d.cm = true → ∀ i0, i0 < d.NM → init.read .i1 (d.cmask.ptr (cmaskIdx d i0)).addr = some (cmask i0)
  rq : ∀ i0 i1 i2, i0 < d.T → i1 < d.H → i2 < d.D → init.read .bf16 (d.q.ptr (qIdx d i0 i1 i2)).addr = some (q i0 i1 i2)
  rk : ∀ i0 i1 i2, i0 < d.T → i1 < d.HKV → i2 < d.D → init.read .bf16 (d.k.ptr (kIdx d i0 i1 i2)).addr = some (k i0 i1 i2)
  rv : ∀ i0 i1 i2, i0 < d.T → i1 < d.HKV → i2 < d.D → init.read .bf16 (d.v.ptr (vIdx d i0 i1 i2)).addr = some (v i0 i1 i2)
  rkb : ∀ i0 i1 i2, i0 < d.S → i1 < d.HKV → i2 < d.D → init.read .bf16 (d.kb.ptr (kbIdx d i0 i1 i2)).addr = some (kb i0 i1 i2)
  rvb : ∀ i0 i1 i2, i0 < d.S → i1 < d.HKV → i2 < d.D → init.read .bf16 (d.vb.ptr (vbIdx d i0 i1 i2)).addr = some (vb i0 i1 i2)
  asm : Assumes d qo kvp kvi mip wko cmask q k v kb vb

/-- `Pre` gives a `PreU`. -/
theorem pre_unpack {d : Inst} {init : Mem} (h : Pre d init) : Nonempty (PreU d init) := by
  obtain ⟨vq, vk, vv, vo, vkb, vvb, vqo, vkvp, vkvi, vwko, vmip, vcmask, qo, kvp, kvi, mip, wko, cmask, q,
    k, v, kb, vb, rqo, rkvp, rkvi, rmip, rwko, rcmask, rq, rk, rv, rkb, rvb, asm⟩ := h
  exact ⟨⟨vq, vk, vv, vo, vkb, vvb, vqo, vkvp, vkvi, vwko, vmip, vcmask, qo, kvp, kvi, mip, wko, cmask, q,
    k, v, kb, vb, rqo, rkvp, rkvi, rmip, rwko, rcmask, rq, rk, rv, rkb, rvb, asm⟩⟩

namespace PreU

variable {d : Inst} {init : Mem} (w : PreU d init)

/-- `qo_indptr[b]` as an integer. -/
abbrev valQo (b : Nat) : ℤ := qo_tInt (w.qo b)
/-- `kv_indptr[b]` as an integer. -/
abbrev val32 (b : Nat) : ℤ := (w.kvp b).toInt
/-- `kv_indices[i]` as an integer. -/
abbrev val64 (i : Nat) : ℤ := (w.kvi i).toInt

/-- The generated `qs` at `w`'s values: request `b`'s first new token. -/
abbrev qs (b : Nat) : Nat := Claims.ExtendAttn.qs d w.qo b
/-- Request `b`'s number of new tokens. -/
abbrev ext (b : Nat) : Nat := Claims.ExtendAttn.ext d w.qo b
/-- Where request `b`'s prefix slots start. -/
abbrev ks (b : Nat) : Nat := Claims.ExtendAttn.ks d w.kvp b
/-- Request `b`'s prefix length. -/
abbrev pre (b : Nat) : Nat := Claims.ExtendAttn.pre d w.kvp b
/-- The cache slot of request `b`'s prefix token `j`. -/
abbrev slot (b j : Nat) : Nat := Claims.ExtendAttn.slot d w.kvp w.kvi b j
/-- Where request `b`'s block of the custom mask starts. -/
abbrev mstart (b : Nat) : Nat := Claims.ExtendAttn.mstart d w.mip b
/-- Request `b`'s window offset. -/
abbrev woff (b : Nat) : Nat := Claims.ExtendAttn.woff d w.wko b
/-- The element of `custom_mask` for new token `i` and its new token `j`. -/
abbrev maskidx (b i j : Nat) : Nat := Claims.ExtendAttn.maskidx d w.qo w.kvp w.wko w.mip b i j
/-- Whether new token `i` attends position `j` (the generated `attends`). -/
abbrev att (b i j : Nat) : Prop := Claims.ExtendAttn.attends d w.qo w.kvp w.wko w.mip w.cmask b i j
/-- The positions new token `i` of request `b` attends (the filter the generated sums run over). -/
noncomputable def keys (b i : Nat) : Finset Nat := (Finset.range (w.pre b + w.ext b)).filter fun j => w.att b i j

/-- The generated `keyk` at `w`'s values. -/
noncomputable abbrev keyk (b h j e : Nat) : ℝ := Claims.ExtendAttn.keyk d w.k w.kb w.qo w.kvp w.kvi b h j e
/-- The generated `keyv` at `w`'s values. -/
noncomputable abbrev keyv (b h j e : Nat) : ℝ := Claims.ExtendAttn.keyv d w.v w.vb w.qo w.kvp w.kvi b h j e
/-- The generated `score` at `w`'s values. -/
noncomputable abbrev score (b h i j : Nat) : ℝ := Claims.ExtendAttn.score d w.q w.k w.kb w.qo w.kvp w.kvi b h i j
/-- The generated `scoremag` at `w`'s values. -/
noncomputable abbrev scoremag (b h i j : Nat) : ℝ :=
  Claims.ExtendAttn.scoremag d w.q w.k w.kb w.qo w.kvp w.kvi b h i j
/-- The generated `xrow` at `w`'s values. -/
noncomputable abbrev xrow (b h i : Nat) : ℝ :=
  Claims.ExtendAttn.xrow d w.q w.k w.kb w.qo w.kvp w.kvi w.wko w.mip w.cmask b h i
/-- The generated `attnref` at `w`'s values. -/
noncomputable abbrev attnref (b h i e : Nat) : ℝ :=
  Claims.ExtendAttn.attnref d w.q w.k w.v w.kb w.vb w.qo w.kvp w.kvi w.wko w.mip w.cmask b h i e
/-- The generated `attnabs` at `w`'s values. -/
noncomputable abbrev attnabs (b h i e : Nat) : ℝ :=
  Claims.ExtendAttn.attnabs d w.q w.k w.v w.kb w.vb w.qo w.kvp w.kvi w.wko w.mip w.cmask b h i e
/-- The generated `vsum` at `w`'s values. -/
noncomputable abbrev vsum (b h i e : Nat) : ℝ :=
  Claims.ExtendAttn.vsum d w.v w.vb w.qo w.kvp w.kvi w.wko w.mip w.cmask b h i e
/-- The generated `trips_pre` at `w`'s values. -/
abbrev tpre (b : Nat) : Nat := Claims.ExtendAttn.trips_pre d w.kvp b
/-- The generated `trips_ext` at `w`'s values. -/
abbrev text (b i : Nat) : Nat := Claims.ExtendAttn.trips_ext d w.qo b i

/-- Component `e` of the query of new token `i` of request `b`, head `h`, as a rational. -/
def qv (b h i e : Nat) : ℚ := (w.q (w.qs b + i) h e).toRat

/-- Component `e` of the key at position `j` of request `b`, for query head `h`, as a rational. -/
def keyK (b h j e : Nat) : ℚ :=
  if j < w.pre b then (w.kb (w.slot b j) (kvh d h) e).toRat
  else (w.k (w.qs b + (j - w.pre b)) (kvh d h) e).toRat

/-- Component `e` of the value at position `j` of request `b`, for query head `h`, as a rational. -/
def keyV (b h j e : Nat) : ℚ :=
  if j < w.pre b then (w.vb (w.slot b j) (kvh d h) e).toRat
  else (w.v (w.qs b + (j - w.pre b)) (kvh d h) e).toRat

theorem tpre_eq (b : Nat) : w.tpre b = (w.pre b + 64 - 1) / 64 := rfl

theorem text_eq (b i : Nat) : w.text b i = (min (w.ext b) ((i / d.BM + 1) * d.BM) + 64 - 1) / 64 := rfl

theorem keys_sub {b i : Nat} : w.keys b i ⊆ Finset.range (w.pre b + w.ext b) := Finset.filter_subset _ _

theorem maskidx_eq (b i j : Nat) : w.maskidx b i j = w.mstart b + i * (w.pre b + w.ext b + w.woff b) + w.woff b + w.pre b + j := rfl

theorem qs_cast {b : Nat} (h : 0 ≤ w.valQo b) : (w.qs b : ℤ) = w.valQo b := Int.toNat_of_nonneg h
theorem ext_cast {b : Nat} (h : w.valQo b ≤ w.valQo (b + 1)) :
    (w.ext b : ℤ) = w.valQo (b + 1) - w.valQo b :=
  Int.toNat_of_nonneg (by show 0 ≤ qo_tInt (w.qo (b + 1)) - qo_tInt (w.qo b); unfold valQo at h; omega)
theorem ks_cast {b : Nat} (h : 0 ≤ w.val32 b) : (w.ks b : ℤ) = w.val32 b := Int.toNat_of_nonneg h
theorem pre_cast {b : Nat} (h : w.val32 b ≤ w.val32 (b + 1)) :
    (w.pre b : ℤ) = w.val32 (b + 1) - w.val32 b :=
  Int.toNat_of_nonneg (by show 0 ≤ (w.kvp (b + 1)).toInt - (w.kvp b).toInt; unfold val32 at h; omega)
theorem slot_cast {b j : Nat} (h : 0 ≤ w.val64 (w.ks b + j)) : (w.slot b j : ℤ) = w.val64 (w.ks b + j) :=
  Int.toNat_of_nonneg h

theorem mem_keys {b i j : Nat} : j ∈ w.keys b i ↔ j < w.pre b + w.ext b ∧ w.att b i j := by
  simp [keys, Finset.mem_filter, Finset.mem_range]

/-- That element (a `bool`). -/
abbrev maskBit (b i j : Nat) : Bool := w.cmask (w.maskidx b i j)

theorem toNat_sub_eq (j p : Nat) : Int.toNat ((j : ℤ) - (p : ℤ)) = j - p := by omega

theorem att_iff {b i j : Nat} : w.att b i j ↔
    (j < w.pre b ∨ (if d.cm = true then w.cmask (w.maskidx b i (j - w.pre b)) = true else j ≤ w.pre b + i)) ∧
      (d.sw = 0 ∨ w.pre b + i ≤ j + d.sw) := by
  unfold att Claims.ExtendAttn.attends
  rw [toNat_sub_eq]

theorem keyk_eq (b h j e : Nat) : w.keyk b h j e = ((w.keyK b h j e : ℚ) : ℝ) := by
  unfold keyk Claims.ExtendAttn.keyk keyK
  rw [toNat_sub_eq]
  split_ifs <;> rfl

theorem keyv_eq (b h j e : Nat) : w.keyv b h j e = ((w.keyV b h j e : ℚ) : ℝ) := by
  unfold keyv Claims.ExtendAttn.keyv keyV
  rw [toNat_sub_eq]
  split_ifs <;> rfl

theorem score_eq (b h i j : Nat) :
    w.score b h i j = (d.sm_scale.toRat : ℝ) *
      ∑ e ∈ Finset.range d.D, ((w.qv b h i e : ℚ) : ℝ) * ((w.keyK b h j e : ℚ) : ℝ) := by
  unfold score Claims.ExtendAttn.score
  refine congrArg₂ _ rfl (Finset.sum_congr rfl fun e _ => ?_)
  show _ * w.keyk b h j e = _
  rw [keyk_eq]; rfl

theorem scoremag_eq (b h i j : Nat) :
    w.scoremag b h i j = (d.sm_scale.toRat : ℝ) *
      ∑ e ∈ Finset.range d.D, ((Device.liftMag .bf16 (w.qv b h i e) * Device.liftMag .bf16 (w.keyK b h j e) : ℚ) : ℝ) := by
  unfold scoremag Claims.ExtendAttn.scoremag
  refine congrArg₂ _ rfl (Finset.sum_congr rfl fun e _ => ?_)
  rw [Rat.cast_mul]
  unfold keyK qv
  rw [toNat_sub_eq]
  split_ifs <;> rfl

theorem attnref_eq (b h i e : Nat) :
    w.attnref b h i e = (∑ j ∈ w.keys b i, Real.exp (w.score b h i j) * ((w.keyV b h j e : ℚ) : ℝ)) /
      ∑ j ∈ w.keys b i, Real.exp (w.score b h i j) := by
  have hk : ∀ j, Claims.ExtendAttn.keyv d w.v w.vb w.qo w.kvp w.kvi b h j e = ((w.keyV b h j e : ℚ) : ℝ) :=
    fun j => keyv_eq w b h j e
  unfold attnref Claims.ExtendAttn.attnref keys
  simp only [hk]

theorem attnabs_eq (b h i e : Nat) :
    w.attnabs b h i e = (∑ j ∈ w.keys b i, Real.exp (w.score b h i j) * |((w.keyV b h j e : ℚ) : ℝ)|) /
      ∑ j ∈ w.keys b i, Real.exp (w.score b h i j) := by
  have hk : ∀ j, Claims.ExtendAttn.keyv d w.v w.vb w.qo w.kvp w.kvi b h j e = ((w.keyV b h j e : ℚ) : ℝ) :=
    fun j => keyv_eq w b h j e
  unfold attnabs Claims.ExtendAttn.attnabs keys
  simp only [hk]

theorem vsum_eq (b h i e : Nat) :
    w.vsum b h i e = ∑ j ∈ w.keys b i, |((w.keyV b h j e : ℚ) : ℝ)| := by
  have hk : ∀ j, Claims.ExtendAttn.keyv d w.v w.vb w.qo w.kvp w.kvi b h j e = ((w.keyV b h j e : ℚ) : ℝ) :=
    fun j => keyv_eq w b h j e
  unfold vsum Claims.ExtendAttn.vsum keys
  simp only [hk]

end PreU


/-! ## The generated `Inst.ok`, in the forms the walk uses -/

namespace Inst.ok

variable {d : Inst} (hd : d.ok)
include hd

theorem batch_lt : d.batch < 2 ^ 31 := hd.grid_x
theorem H_lt : d.H < 2 ^ 16 := hd.grid_y
theorem nb_lt : nBlocks d < 2 ^ 16 := hd.grid_z
theorem grid_lt : d.batch * d.H * nBlocks d < 2 ^ 31 := hd.grid_size

theorem strides_lt : d.sqt < 2 ^ 31 ∧ d.sqh < 2 ^ 31 ∧ d.skt < 2 ^ 31 ∧ d.skh < 2 ^ 31 ∧
    d.svt < 2 ^ 31 ∧ d.svh < 2 ^ 31 ∧ d.sot < 2 ^ 31 ∧ d.soh < 2 ^ 31 ∧
    d.sbkt < 2 ^ 31 ∧ d.sbkh < 2 ^ 31 ∧ d.sbvt < 2 ^ 31 ∧ d.sbvh < 2 ^ 31 :=
  ⟨hd.sqt_int32, hd.sqh_int32, hd.skt_int32, hd.skh_int32, hd.svt_int32, hd.svh_int32, hd.sot_int32,
    hd.soh_int32, hd.sbkt_int32, hd.sbkh_int32, hd.sbvt_int32, hd.sbvh_int32⟩

omit hd in
/-- `(a - 1) * b < 2^31` in the naturals from the generated integer form. -/
theorem nat_pred_mul_lt {a b : Nat} (h : ((a : ℤ) - 1) * (b : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) :
    (a - 1) * b < 2 ^ 31 := by
  rcases a with _ | a
  · simp
  · have h' : (a : ℤ) * (b : ℤ) < ((2 ^ 31 : ℕ) : ℤ) := by push_cast at h ⊢; linarith
    simpa using (by exact_mod_cast h' : a * b < 2 ^ 31)

theorem heads_nat : (d.H - 1) * d.sqh < 2 ^ 31 ∧ (d.HKV - 1) * d.skh < 2 ^ 31 ∧
    (d.HKV - 1) * d.svh < 2 ^ 31 ∧ (d.H - 1) * d.soh < 2 ^ 31 ∧
    (d.HKV - 1) * d.sbkh < 2 ^ 31 ∧ (d.HKV - 1) * d.sbvh < 2 ^ 31 := by
  obtain ⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := hd.heads_i32
  exact ⟨nat_pred_mul_lt h1, nat_pred_mul_lt h2, nat_pred_mul_lt h3, nat_pred_mul_lt h4,
    nat_pred_mul_lt h5, nat_pred_mul_lt h6⟩

/-- With the custom mask, a nonempty token set and head set: the last element of each tensor read or
written through `qo_indptr`'s type is below `2^31`. -/
theorem cm_i32_nat (hcm : d.cm = true) (hT : 0 < d.T) (hH : 0 < d.H) :
    (d.T - 1) * d.sqt + (d.H - 1) * d.sqh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.skt + (d.HKV - 1) * d.skh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.svt + (d.HKV - 1) * d.svh + d.D ≤ 2 ^ 31 ∧
    (d.T - 1) * d.sot + (d.H - 1) * d.soh + d.D ≤ 2 ^ 31 := by
  have hK := hd.kv_pos
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hd.cm_i32 hcm hT
  have e : ∀ a : Nat, 0 < a → ((a : ℤ) - 1) = ((a - 1 : Nat) : ℤ) := fun a ha => by omega
  rw [e _ hT, e _ hH] at h1
  rw [e _ hT, e _ hK] at h2 h3
  rw [e _ hT, e _ hH] at h4
  refine ⟨?_, ?_, ?_, ?_⟩ <;> [skip; skip; skip; skip] <;> first | exact_mod_cast h1 | exact_mod_cast h2 | exact_mod_cast h3 | exact_mod_cast h4

theorem scale_lo : (1 : ℝ) / 2 ^ 64 ≤ d.sm_scale.toReal := by
  have h := hd.scale.1.2
  rw [show (1 : ℝ) / 2 ^ 64 = (2 : ℝ) ^ (-64 : ℤ) by norm_num [zpow_neg]]
  exact h

theorem scale_hi : d.sm_scale.toReal ≤ 2 ^ 64 := by
  have h := hd.scale.2.2
  exact_mod_cast h

theorem scale_fin : d.sm_scale.isFinite = true := hd.scale.1.1

omit hd in
/-- The last element of a tensor `[T, G, D]` with strides `[s0, s1, 1]` is inside its storage. -/
theorem len_of_fits3 {T G D len s0 s1 : Nat} (hT : 0 < T) (hG : 0 < G) (hD : 0 < D)
    (h : ∀ i0 i1 i2, i0 < T → i1 < G → i2 < D → i0 * s0 + i1 * s1 + i2 < len) :
    (T - 1) * s0 + (G - 1) * s1 + D ≤ len := by
  have := h (T - 1) (G - 1) (D - 1) (by omega) (by omega) (by omega)
  omega

theorem q_len (hT : 0 < d.T) (hH : 0 < d.H) : (d.T - 1) * d.sqt + (d.H - 1) * d.sqh + d.D ≤ d.q.len :=
  len_of_fits3 hT hH hd.D_pos hd.q_fits
theorem k_len (hT : 0 < d.T) : (d.T - 1) * d.skt + (d.HKV - 1) * d.skh + d.D ≤ d.k.len :=
  len_of_fits3 hT hd.kv_pos hd.D_pos hd.k_fits
theorem v_len (hT : 0 < d.T) : (d.T - 1) * d.svt + (d.HKV - 1) * d.svh + d.D ≤ d.v.len :=
  len_of_fits3 hT hd.kv_pos hd.D_pos hd.v_fits
theorem o_len (hT : 0 < d.T) (hH : 0 < d.H) : (d.T - 1) * d.sot + (d.H - 1) * d.soh + d.D ≤ d.o.len :=
  len_of_fits3 hT hH hd.D_pos hd.o_fits
theorem kb_len (hS : 0 < d.S) : (d.S - 1) * d.sbkt + (d.HKV - 1) * d.sbkh + d.D ≤ d.kb.len :=
  len_of_fits3 hS hd.kv_pos hd.D_pos hd.kb_fits
theorem vb_len (hS : 0 < d.S) : (d.S - 1) * d.sbvt + (d.HKV - 1) * d.sbvh + d.D ≤ d.vb.len :=
  len_of_fits3 hS hd.kv_pos hd.D_pos hd.vb_fits

theorem qo_len : d.batch + 1 ≤ d.qo.len := by
  have := hd.qo_fits d.batch (by omega); simpa [qoIdx] using this
theorem kvp_len : d.batch + 1 ≤ d.kvp.len := by
  have := hd.kvp_fits d.batch (by omega); simpa [kvpIdx] using this
theorem kvi_len : d.NI ≤ d.kvi.len := by
  rcases Nat.eq_zero_or_pos d.NI with h | h
  · omega
  · have := hd.kvi_fits (d.NI - 1) (by omega); simp only [kviIdx] at this; omega
theorem cmask_len (hcm : d.cm = true) : d.NM ≤ d.cmask.len := by
  rcases Nat.eq_zero_or_pos d.NM with h | h
  · omega
  · have := hd.cmask_fits hcm (d.NM - 1) (by omega); simp only [cmaskIdx] at this; omega
theorem mip_len (hcm : d.cm = true) : d.batch + 1 ≤ d.mip.len := by
  have := hd.mip_fits hcm d.batch (by omega); simpa [mipIdx] using this
theorem wko_len' (hcm : d.cm = true) (hsw : 0 < d.sw) : d.batch ≤ d.wko.len := by
  have h1 := hd.wko_len hcm hsw
  rcases Nat.eq_zero_or_pos d.NW with h | h
  · omega
  · have hm : min d.sw 1 = 1 := by omega
    have := hd.wko_fits hcm (d.NW - 1) (by rw [hm, Nat.mul_one]; omega); simp only [wkoIdx] at this; omega

end Inst.ok

end Claims.ExtendAttn
