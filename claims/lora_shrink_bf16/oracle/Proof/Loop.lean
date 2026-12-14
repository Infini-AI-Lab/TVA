import Proof.Defs
import Proof.Facts
import Proof.Steps
import Proof.Trip
import Proof.Wrap

/-!
# `lora_shrink_bf16`: the loop over `K` (lines 136-180)

The loop state is the accumulator and the two pointer tiles. `LoopInv` says, after `t` trips, where
the pointer tiles point and that every accumulator lane of a row of the program is a `LaneInv`
value. Each of the three kinds of trip (a whole block, a partial block with masked loads, a
skipped block) preserves it.
-/

namespace Claims.LoraShrink.Row

open TVA

/-- The loop state, in the model's order: the pointers of the `inputs` tile and of the weights tile,
and the accumulator. -/
abbrev LState (d : Inst) : Type :=
  Tensor [32, bk d] (Ptr .bf16) × Tensor [bk d, 16] (Ptr .bf16) × Tensor [32, 16] F32

/-- The element of `inputs` that lane `(r, kk)` of the `inputs` tile points at in trip `t`:
row `r % cta_m_len` of the program's tile, `k = t · STEP_K + pid_sk · BLOCK_K + kk`. -/
def aIdx (d : Inst) (i r kk t : Nat) : Nat :=
  tokOf d i (r % mlen d i) * d.K + (t * (bk d * sk d) + part d i * bk d + kk)

/-- The element of the weights that lane `(kk, n)` of the weights tile points at in trip `t`. -/
def bIdx (d : Inst) (i kk n t : Nat) : Nat :=
  (idAt d (grpOf d i)).toNat * (d.R * d.K) + (16 * tileN d i + n) * d.K +
    (t * (bk d * sk d) + part d i * bk d + kk)

/-- **The loop invariant** after `t` trips: the memory is the initial one; the pointer tiles point
at the elements of trip `t`; every accumulator lane `(r, n)` of a row `r < cta_m_len` is a
`LaneInv` value of part `p` after `min t (stepsOf p)` trips, whenever the data are `Dat`. -/
def LoopInv (d : Inst) (init : Mem) (i t : Nat) (st : LState d) (m : Mem) : Prop :=
  m = init ∧
    (∀ (r : Fin 32) (kk : Fin (bk d)),
      st.1.get2 r kk = d.inp.ptr ((aIdx d i r kk t : Nat) : Int)) ∧
    (∀ (kk : Fin (bk d)) (n : Fin 16),
      st.2.1.get2 kk n = (wbuf d (slice d i)).ptr ((bIdx d i kk n t : Nat) : Int)) ∧
    ∀ (r : Fin 32) (n : Fin 16), (r : Nat) < mlen d i → ∀ va vb : Nat → BF16,
      Dat d init (slice d i) (tokOf d i r) (16 * tileN d i + n) va vb →
        LaneInv d va vb (part d i) (min t (stepsOf d (part d i))) (st.2.2.get2 r n)

/-- The end of a trip: the new accumulator and both pointer tiles moved on by one stride
(lines 179-180). -/
def advance (d : Inst) (acc : Tensor [32, 16] F32) (st : LState d) : LState d :=
  (st.1 + (bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [32, bk d] I32),
    st.2.1 + (bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [bk d, 16] I32), acc)

/-- The constant stride added to a pointer tile fits `int32`. -/
theorem stride_lt (d : Inst) : bk d * sk d * 1 < 2 ^ 31 := by
  rcases bk_sk_cases d with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> norm_num

/-- The `inputs` pointer tile one stride on points at the next trip's elements. -/
theorem advance_a {d : Inst} {i t : Nat} {st : LState d}
    (h : ∀ (r : Fin 32) (kk : Fin (bk d)), st.1.get2 r kk = d.inp.ptr ((aIdx d i r kk t : Nat) : Int))
    (acc : Tensor [32, 16] F32) :
    ∀ (r : Fin 32) (kk : Fin (bk d)),
      (advance d acc st).1.get2 r kk = d.inp.ptr ((aIdx d i r kk (t + 1) : Nat) : Int) := by
  intro r kk
  have e : ((bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [32, bk d] I32).get2 r kk).toInt =
      ((bk d * sk d * 1 : Nat) : Int) := IntV.I32.toInt_ofNat (stride_lt d)
  show (st.1 + (bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [32, bk d] I32)).get2 r kk = _
  rw [Tensor.get2_ptrAddT, h r kk, e, Buf.ptr_offset]
  congr 1
  unfold aIdx
  push_cast
  ring

/-- The weights pointer tile one stride on points at the next trip's elements. -/
theorem advance_b {d : Inst} {i t : Nat} {st : LState d}
    (h : ∀ (kk : Fin (bk d)) (n : Fin 16),
      st.2.1.get2 kk n = (wbuf d (slice d i)).ptr ((bIdx d i kk n t : Nat) : Int))
    (acc : Tensor [32, 16] F32) :
    ∀ (kk : Fin (bk d)) (n : Fin 16),
      (advance d acc st).2.1.get2 kk n = (wbuf d (slice d i)).ptr ((bIdx d i kk n (t + 1) : Nat) : Int) := by
  intro kk n
  have e : ((bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [bk d, 16] I32).get2 kk n).toInt =
      ((bk d * sk d * 1 : Nat) : Int) := IntV.I32.toInt_ofNat (stride_lt d)
  show (st.2.1 + (bc (IntV.ofNat (bk d * sk d * 1) : I32) : Tensor [bk d, 16] I32)).get2 kk n = _
  rw [Tensor.get2_ptrAddT, h kk n, e, Buf.ptr_offset]
  congr 1
  unfold bIdx
  push_cast
  ring

section Steps

variable {P : Platform} {d : Inst} {init : Mem} {i : Nat}

/-- **A skipped trip** (`iter_k ≥ K`, lines 155-157): the accumulator stays, the pointers advance.
The invariant holds one trip later because `stepsOf p` trips are already done. -/
theorem step_skip {t : Nat}
    (ht : stepsOf d (part d i) ≤ t) {st : LState d} (hI : LoopInv d init i t st init) :
    Safe ((launchN d).env P) (Rall d) ∅ (fun st' m' => LoopInv d init i (t + 1) st' m') init
      (pure (advance d st.2.2 st)) := by
  obtain ⟨-, hpa, hpb, hacc⟩ := hI
  refine safe_ret ⟨rfl, advance_a hpa _, advance_b hpb _, ?_⟩
  intro r n hr va vb hdat
  have h1 : min (t + 1) (stepsOf d (part d i)) = min t (stepsOf d (part d i)) := by omega
  rw [h1]
  exact hacc r n hr va vb hdat

/-- Row `r` of the tile, for `r < cta_m_len`, reads its own token. -/
theorem aIdx_row {d : Inst} {i : Nat} {r : Nat} (hr : r < mlen d i) (kk t : Nat) :
    aIdx d i r kk t = tokOf d i r * d.K + (t * (bk d * sk d) + part d i * bk d + kk) := by
  unfold aIdx
  rw [Nat.mod_eq_of_lt hr]

/-- **The invariant after a trip**, from the two loaded tiles and the dot: the pointers moved on, and
each accumulator lane of a row of the program is a `LaneInv` value one trip later (`lane_trip`).
Lane `kk` of a tile row/column holds the value read from the initial memory when its `k` is below
`K`, and `+0.0` otherwise. -/
theorem trip_inv (hP : Device P) (hd : d.ok) (hact : Active d i) (hp : part d i < sk d) {t : Nat}
    (ht : t < stepsOf d (part d i)) {st : LState d} (hI : LoopInv d init i t st init)
    {ta : Tensor [32, bk d] BF16} {tb : Tensor [bk d, 16] BF16} {r : Tensor [32, 16] F32}
    (hr : P.dot dotCfg ta tb st.2.2 r ∨ ∃ dd, P.dot dotCfg ta tb (Tensor.full (DType.f32.ofBits 0)) dd ∧
      ∀ ix, AccAdd (launchN d).fusion .f32 (dd.get ix) (st.2.2.get ix) (r.get ix))
    (hA : ∀ (r' : Fin 32) (kk : Fin (bk d)),
      ((part d i + sk d * t) * bk d + kk < d.K →
        init.read .bf16 (d.inp.ptr ((aIdx d i r' kk t : Nat) : Int)).addr = some (ta.get2 r' kk)) ∧
      (¬ ((part d i + sk d * t) * bk d + kk < d.K) → ta.get2 r' kk = FloatV.ofPat 0))
    (hB : ∀ (kk : Fin (bk d)) (n : Fin 16),
      ((part d i + sk d * t) * bk d + kk < d.K →
        init.read .bf16 ((wbuf d (slice d i)).ptr ((bIdx d i kk n t : Nat) : Int)).addr =
          some (tb.get2 kk n)) ∧
      (¬ ((part d i + sk d * t) * bk d + kk < d.K) → tb.get2 kk n = FloatV.ofPat 0)) :
    LoopInv d init i (t + 1) (advance d r st) init := by
  obtain ⟨-, hpa, hpb, hacc⟩ := hI
  refine ⟨rfl, advance_a hpa _, advance_b hpb _, ?_⟩
  intro r' n' hr' va vb hdat
  obtain ⟨hadapt, hra, hrb, hdm, hroom⟩ := hdat
  have hdat : Dat d init (slice d i) (tokOf d i r') (16 * tileN d i + n') va vb :=
    ⟨hadapt, hra, hrb, hdm, hroom⟩
  have hrow := hact.row hd hr'
  have hacc' := hacc r' n' hr' va vb hdat
  have hmin1 : min t (stepsOf d (part d i)) = t := by omega
  rw [hmin1] at hacc'
  have hmin2 : min (t + 1) (stepsOf d (part d i)) = t + 1 := by omega
  show LaneInv d va vb (part d i) (min (t + 1) (stepsOf d (part d i))) (r.get2 r' n')
  rw [hmin2]
  refine lane_trip hP (fusion := (launchN d).fusion) d hd va vb (fun k hk => (hra k hk).2)
    (fun k hk => (hrb k hk).2) hdm (part d i) t hp ht ta tb st.2.2 (Tensor.full (DType.f32.ofBits 0)) r
    r' n' hr DType.val?_zero_f32 ?_ ?_ hacc'
  · intro kk
    by_cases hlt : (part d i + sk d * t) * bk d + kk < d.K
    · have hidx : aIdx d i r' kk t = tokOf d i r' * d.K + ((part d i + sk d * t) * bk d + kk) := by
        rw [aIdx_row hr']; ring
      have h1 := (hA r' kk).1 hlt
      rw [hidx] at h1
      have h2 := (hra ((part d i + sk d * t) * bk d + kk) hlt).1
      simp only [hlt, ↓reduceIte]
      exact Option.some.inj (h1.symm.trans h2)
    · simp only [hlt, ↓reduceIte]
      exact (hA r' kk).2 hlt
  · intro kk
    by_cases hlt : (part d i + sk d * t) * bk d + kk < d.K
    · have hidx : bIdx d i kk n' t = (d.adapter (tokOf d i r')).toNat * (d.R * d.K) +
          (16 * tileN d i + n') * d.K + ((part d i + sk d * t) * bk d + kk) := by
        unfold bIdx; rw [hrow.2.1]; ring
      have h1 := (hB kk n').1 hlt
      rw [hidx] at h1
      have h2 := (hrb ((part d i + sk d * t) * bk d + kk) hlt).1
      simp only [hlt, ↓reduceIte]
      exact Option.some.inj (h1.symm.trans h2)
    · simp only [hlt, ↓reduceIte]
      exact (hB kk n').2 hlt

/-- The converted `+0.0` filler of a masked load (line 170) is `+0.0` in `bfloat16`. -/
theorem conv_zero_bf16 {P : Platform} {r : BF16}
    (h : ConvRel P .f32 .bf16 ((FloatV.ofPat 0 : F64)).litF32 r) : r = FloatV.ofPat 0 := by
  rw [FloatV.litF32_ofPat_zero] at h
  have h1 := ConvRel.f32_bf16_iff.mp h
  rw [FloatV.cvt_ofPat_zero Format.binary32_regular] at h1
  exact FloatV.NaNEq.eq h1 (FloatV.isNaN_ofPat_zero Format.bfloat16_regular)

/-- The filler conversion has a result. -/
theorem conv_zero_ex {P : Platform} :
    ∃ r : BF16, ConvRel P .f32 .bf16 ((FloatV.ofPat 0 : F64)).litF32 r :=
  ⟨FloatV.cvt _, ConvRel.f32_bf16_iff.mpr (FloatV.NaNEq.refl _)⟩

end Steps

end Claims.LoraShrink.Row
