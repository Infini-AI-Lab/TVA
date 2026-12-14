import Proof.Helpers

/-!
# The generated claim's data, as the walk uses it

Helpers over the generated `Claim.lean`: the flattened row count and indices, the attended keys, the
value functions `qf`, `kf`, `vf` (the initial elements of `q`, `k`, `v`, read from memory), the
host descriptors the model builds, and the facts the walk takes from `Inst.ok` and `HeadOk`.
-/

namespace Claims.AttnFwd

open TVA

noncomputable section

/-- The rows of the `[Z·H·N_CTX, HEAD_DIM]` view the descriptors address. -/
def rows (d : Inst) : Nat := d.Z * d.H * d.N_CTX

/-- The elements below `n`. -/
def below (n : Nat) : Set Nat := {i | i < n}

/-- Element `(bh, n, e)` of a tensor: `(bh·N_CTX + n)·HEAD_DIM + e` (the same for `q`, `k`, `v`, `o`). -/
def idx (d : Inst) (bh n e : Nat) : Nat := (bh * d.N_CTX + n) * d.HEAD_DIM + e

/-- The keys query `n` attends, as the generated sums filter them. -/
def keys (d : Inst) (n : Nat) : Finset Nat :=
  (Finset.range d.N_CTX).filter (fun j => (d.STAGE = 1) ∨ (j ≤ n))

/-- The host `TensorDescriptor` the model builds for the buffer `b` with block rows `BM`. -/
abbrev hostDesc (d : Inst) (b : Buf .f16) (BM : Nat) : TensorDesc .f16 :=
  ⟨b.ptr 0, [d.Z * d.H * d.N_CTX, d.HEAD_DIM], [d.HEAD_DIM, 1], [BM, d.HEAD_DIM], .zero⟩

/-- The `float16` element at address `i` of `b` in `m` (`default` when absent). -/
def rd16 (m : Mem) (b : Buf .f16) (i : Nat) : F16 := (m.read .f16 (b.ptr (i : Int)).addr).getD default

theorem rd16_of_read {m : Mem} {b : Buf .f16} {i : Nat} {x : F16}
    (h : m.read .f16 (b.ptr (i : Int)).addr = some x) : rd16 m b i = x := by
  unfold rd16; rw [h]; rfl

/-- The initial values of `q`, `k`, `v` as the generated claim's value functions. -/
def qf (d : Inst) (init : Mem) : Nat → Nat → F16 := fun i0 i1 => rd16 init d.q (qIdx d i0 i1)
def kf (d : Inst) (init : Mem) : Nat → Nat → F16 := fun i0 i1 => rd16 init d.k (kIdx d i0 i1)
def vf (d : Inst) (init : Mem) : Nat → Nat → F16 := fun i0 i1 => rd16 init d.v (vIdx d i0 i1)

/-- Element `(bh, n, e)` of `q`, `k`, `v` in the initial memory. -/
def qv (d : Inst) (init : Mem) (bh n e : Nat) : F16 := qf d init (bh * d.N_CTX + n) e
def kv (d : Inst) (init : Mem) (bh n e : Nat) : F16 := kf d init (bh * d.N_CTX + n) e
def vv (d : Inst) (init : Mem) (bh n e : Nat) : F16 := vf d init (bh * d.N_CTX + n) e

theorem qv_of_read {d : Inst} {init : Mem} {bh n e : Nat} {x : F16}
    (h : init.read .f16 (d.q.ptr (idx d bh n e : Int)).addr = some x) : qv d init bh n e = x :=
  rd16_of_read h
theorem kv_of_read {d : Inst} {init : Mem} {bh n e : Nat} {x : F16}
    (h : init.read .f16 (d.k.ptr (idx d bh n e : Int)).addr = some x) : kv d init bh n e = x :=
  rd16_of_read h
theorem vv_of_read {d : Inst} {init : Mem} {bh n e : Nat} {x : F16}
    (h : init.read .f16 (d.v.ptr (idx d bh n e : Int)).addr = some x) : vv d init bh n e = x :=
  rd16_of_read h

/-- The head `bh` is covered, for the initial memory. -/
abbrev HeadOkAt (d : Inst) (init : Mem) (bh : Nat) : Prop :=
  HeadOk d (qf d init) (kf d init) (vf d init) bh

theorem head_dim' {d : Inst} (hd : d.ok) : d.HEAD_DIM = 64 ∨ d.HEAD_DIM = 128 ∨ d.HEAD_DIM = 256 := by
  have := hd.head_dim; tauto

theorem rows_lt' {d : Inst} (hd : d.ok) : rows d < 2 ^ 31 := hd.rows_lt

theorem ofInt64_toInt : (IntV.ofInt 64 : I32).toInt = ((64 : Nat) : Int) :=
  IntV.I32.toInt_ofInt (by norm_num)

theorem ofInt128_toInt : (IntV.ofInt 128 : I32).toInt = ((128 : Nat) : Int) :=
  IntV.I32.toInt_ofInt (by norm_num)

theorem stage' {d : Inst} (hd : d.ok) : d.STAGE = 1 ∨ d.STAGE = 3 := hd.stage

/-- `sm_scale` is a finite double in `[2^-64, 2^64]`. -/
theorem scale_facts {d : Inst} (hd : d.ok) :
    d.sm_scale.isFinite = true ∧ 1 / 2 ^ 64 ≤ sigma d ∧ sigma d ≤ 2 ^ 64 := by
  obtain ⟨⟨hf, hlo⟩, -, hhi⟩ := hd.scale
  refine ⟨hf, ?_, ?_⟩
  · have : (2 : ℝ) ^ (-64 : ℤ) = 1 / 2 ^ 64 := by norm_num
    rw [← this]; exact hlo
  · exact_mod_cast hhi

theorem sigma_pos {d : Inst} (hd : d.ok) : 0 < sigma d :=
  lt_of_lt_of_le (by norm_num) (scale_facts hd).2.1

theorem align_facts {d : Inst} (hd : d.ok) :
    d.q.base % 16 = 0 ∧ d.k.base % 16 = 0 ∧ d.v.base % 16 = 0 ∧ d.o.base % 16 = 0 := by
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, h4⟩ := hd.align
  exact ⟨h1, h2, h3, h4⟩

/-- A storage that holds the `rows·HEAD_DIM` elements has at least that many. -/
theorem len_of_fits {d : Inst} (hd : d.ok) {len : Nat} (idxf : Nat → Nat → Nat)
    (hid : ∀ i0 i1, idxf i0 i1 = i0 * d.HEAD_DIM + i1)
    (h : ∀ i0 i1, i0 < d.Z * d.H * d.N_CTX → i1 < d.HEAD_DIM → idxf i0 i1 < len) :
    rows d * d.HEAD_DIM ≤ len := by
  have hD : 0 < d.HEAD_DIM := by have := head_dim' hd; omega
  have hr : 0 < rows d := by
    have := hd.n_mul.1; have := hd.zh_pos
    unfold rows; exact Nat.mul_pos (Nat.mul_pos this.1 this.2) ‹_›
  have := h (rows d - 1) (d.HEAD_DIM - 1) (by unfold rows at hr ⊢; omega) (by omega)
  rw [hid] at this
  have h2 : (rows d - 1) * d.HEAD_DIM + (d.HEAD_DIM - 1) + 1 = rows d * d.HEAD_DIM := by
    obtain ⟨r, hr'⟩ : ∃ r, rows d = r + 1 := ⟨rows d - 1, by omega⟩
    rw [hr']; simp only [Nat.add_sub_cancel]; rw [Nat.add_mul]; omega
  omega

theorem lens_facts {d : Inst} (hd : d.ok) :
    rows d * d.HEAD_DIM ≤ d.q.len ∧ rows d * d.HEAD_DIM ≤ d.k.len ∧
      rows d * d.HEAD_DIM ≤ d.v.len ∧ rows d * d.HEAD_DIM ≤ d.o.len ∧ rows d ≤ d.M.len := by
  refine ⟨len_of_fits hd (qIdx d) (fun _ _ => rfl) hd.q_fits, len_of_fits hd (kIdx d) (fun _ _ => rfl) hd.k_fits,
    len_of_fits hd (vIdx d) (fun _ _ => rfl) hd.v_fits, len_of_fits hd (oIdx d) (fun _ _ => rfl) hd.o_fits, ?_⟩
  have hr : 0 < rows d := by
    have := hd.n_mul.1; have := hd.zh_pos
    unfold rows; exact Nat.mul_pos (Nat.mul_pos this.1 this.2) ‹_›
  have := hd.M_fits (rows d - 1) (by unfold rows at hr ⊢; omega)
  simp only [MIdx] at this; omega

/-- The elements of each tensor's view are the elements below `rows·HEAD_DIM`. -/
theorem elems_eq {d : Inst} (hd : d.ok) :
    qElems d = below (rows d * d.HEAD_DIM) ∧ kElems d = below (rows d * d.HEAD_DIM) ∧
      vElems d = below (rows d * d.HEAD_DIM) ∧ oElems d = below (rows d * d.HEAD_DIM) ∧
      MElems d = below (rows d) := by
  have hD : 0 < d.HEAD_DIM := by have := head_dim' hd; omega
  have key : {e : Nat | ∃ i0 i1, i0 < d.Z * d.H * d.N_CTX ∧ i1 < d.HEAD_DIM ∧ e = i0 * d.HEAD_DIM + i1} =
      below (rows d * d.HEAD_DIM) := by
    ext x
    simp only [Set.mem_setOf_eq, below, rows]
    constructor
    · rintro ⟨i0, i1, h0, h1, rfl⟩
      nlinarith
    · intro hx
      refine ⟨x / d.HEAD_DIM, x % d.HEAD_DIM, ?_, Nat.mod_lt _ hD, (Nat.div_add_mod' x d.HEAD_DIM).symm⟩
      exact (Nat.div_lt_iff_lt_mul hD).mpr hx
  refine ⟨key, key, key, key, ?_⟩
  ext x
  simp only [MElems, MIdx, Set.mem_setOf_eq, below, rows]
  exact ⟨fun ⟨i0, h, hx⟩ => hx ▸ h, fun h => ⟨x, h, rfl⟩⟩

theorem disj_facts {d : Inst} (hd : d.ok) :
    Disjoint (d.o.elems (below (rows d * d.HEAD_DIM))) (d.q.elems (below (rows d * d.HEAD_DIM))) ∧
    Disjoint (d.o.elems (below (rows d * d.HEAD_DIM))) (d.k.elems (below (rows d * d.HEAD_DIM))) ∧
    Disjoint (d.o.elems (below (rows d * d.HEAD_DIM))) (d.v.elems (below (rows d * d.HEAD_DIM))) ∧
    Disjoint (d.o.elems (below (rows d * d.HEAD_DIM))) (d.M.elems (below (rows d))) ∧
    Disjoint (d.M.elems (below (rows d))) (d.q.elems (below (rows d * d.HEAD_DIM))) ∧
    Disjoint (d.M.elems (below (rows d))) (d.k.elems (below (rows d * d.HEAD_DIM))) ∧
    Disjoint (d.M.elems (below (rows d))) (d.v.elems (below (rows d * d.HEAD_DIM))) := by
  obtain ⟨hq, hk, hv, ho, hM⟩ := elems_eq hd
  have h1 := hd.o_q_disj; have h2 := hd.o_k_disj; have h3 := hd.o_v_disj; have h4 := hd.o_M_disj
  have h5 := hd.M_q_disj; have h6 := hd.M_k_disj; have h7 := hd.M_v_disj
  rw [ho, hq] at h1; rw [ho, hk] at h2; rw [ho, hv] at h3; rw [ho, hM] at h4
  rw [hM, hq] at h5; rw [hM, hk] at h6; rw [hM, hv] at h7
  exact ⟨h1, h2, h3, h4, h5, h6, h7⟩

/-! ### The head's values -/

section HeadOkFacts
variable {d : Inst} {q k v : Nat → Nat → F16} {bh : Nat}

theorem HeadOk.q_fin (h : HeadOk d q k v bh) {n e : Nat} (hn : n < d.N_CTX) (he : e < d.HEAD_DIM) :
    (q (bh * d.N_CTX + n) e).isFinite = true := (h.1.1 n hn e he).1.1
theorem HeadOk.k_fin (h : HeadOk d q k v bh) {n e : Nat} (hn : n < d.N_CTX) (he : e < d.HEAD_DIM) :
    (k (bh * d.N_CTX + n) e).isFinite = true := (h.1.1 n hn e he).1.2
theorem HeadOk.v_fin (h : HeadOk d q k v bh) {n e : Nat} (hn : n < d.N_CTX) (he : e < d.HEAD_DIM) :
    (v (bh * d.N_CTX + n) e).isFinite = true := (h.1.1 n hn e he).2
theorem HeadOk.v_le (h : HeadOk d q k v bh) {n e : Nat} (hn : n < d.N_CTX) (he : e < d.HEAD_DIM) :
    |(v (bh * d.N_CTX + n) e).toReal| ≤ 2 ^ 15 := by
  have := (h.1.2 n hn e he).2; exact_mod_cast this
theorem HeadOk.sc_le (h : HeadOk d q k v bh) {n j : Nat} (hn : n < d.N_CTX) (hj : j < d.N_CTX) :
    sigma d * scoreMag d q k bh n j ≤ 1024 := by
  have := (h.2 n hn j hj).2.2; exact_mod_cast this

/-- Every finiteness guard the generated tolerances carry holds for a covered head. -/
theorem HeadOk.sigma_ok' {d : Inst} (hd : d.ok) : sigma_ok d := (scale_facts hd).1

theorem HeadOk.score_ok' (h : HeadOk d q k v bh) {n j : Nat} (hn : n < d.N_CTX) (hj : j < d.N_CTX) :
    score_ok d q k bh n j := fun e he => ⟨h.q_fin hn he, h.k_fin hj he⟩

theorem HeadOk.scoreMag_ok' (h : HeadOk d q k v bh) {n j : Nat} (hn : n < d.N_CTX) (hj : j < d.N_CTX) :
    scoreMag_ok d q k bh n j := fun e he => ⟨h.q_fin hn he, h.k_fin hj he⟩

theorem HeadOk.weight_ok' (hd : d.ok) (h : HeadOk d q k v bh) {n j : Nat} (hn : n < d.N_CTX) (hj : j < d.N_CTX) :
    weight_ok d q k bh n j := ⟨HeadOk.sigma_ok' hd, h.score_ok' hn hj⟩

theorem HeadOk.attnRef_ok' (hd : d.ok) (h : HeadOk d q k v bh) {n : Nat} (hn : n < d.N_CTX) (e : Nat) (he : e < d.HEAD_DIM) :
    attnRef_ok d q k v bh n e :=
  ⟨fun j hj _ => ⟨h.weight_ok' hd hn hj, h.v_fin hj he⟩, fun j hj _ => h.weight_ok' hd hn hj⟩

theorem HeadOk.attnAbs_ok' (hd : d.ok) (h : HeadOk d q k v bh) {n : Nat} (hn : n < d.N_CTX) (e : Nat) (he : e < d.HEAD_DIM) :
    attnAbs_ok d q k v bh n e := h.attnRef_ok' hd hn e he

theorem HeadOk.attnMag_ok' (hd : d.ok) (h : HeadOk d q k v bh) {n : Nat} (hn : n < d.N_CTX) (e : Nat) (he : e < d.HEAD_DIM) :
    attnMag_ok d q k v bh n e :=
  ⟨h.attnAbs_ok' hd hn e he, fun j hj _ => h.v_fin hj he⟩

theorem HeadOk.lseRef_ok' (hd : d.ok) (h : HeadOk d q k v bh) {n : Nat} (hn : n < d.N_CTX) :
    lseRef_ok d q k bh n := fun j hj _ => h.weight_ok' hd hn hj

end HeadOkFacts

/-! ### The generated reference quantities in the walk's terms -/

/-- The exact score of the initial values, as a sum over `Fin HEAD_DIM` of rationals. -/
theorem score_eq (d : Inst) (init : Mem) (bh n j : Nat) :
    score d (qf d init) (kf d init) bh n j =
      ((∑ e ∈ Finset.range d.HEAD_DIM, (qv d init bh n e).toRat * (kv d init bh j e).toRat : ℚ) : ℝ) := by
  unfold score
  push_cast
  refine Finset.sum_congr rfl fun e _ => ?_
  rfl

theorem scoreMag_eq (d : Inst) (init : Mem) (bh n j : Nat) :
    scoreMag d (qf d init) (kf d init) bh n j =
      ((∑ e ∈ Finset.range d.HEAD_DIM, Device.liftMag .f16 (qv d init bh n e).toRat *
        Device.liftMag .f16 (kv d init bh j e).toRat : ℚ) : ℝ) := by
  unfold scoreMag
  push_cast
  rfl

theorem scoreMag_nonneg (d : Inst) (init : Mem) (bh n j : Nat) :
    0 ≤ scoreMag d (qf d init) (kf d init) bh n j := by
  unfold scoreMag
  exact Finset.sum_nonneg fun e _ => by
    have h1 := Device.liftMag_nonneg .f16 (qv d init bh n e).toRat
    have h2 := Device.liftMag_nonneg .f16 (kv d init bh j e).toRat
    have := mul_nonneg h1 h2
    exact_mod_cast this

/-- Row `n` is among its own attended keys. -/
theorem keys_self {d : Inst} {n : Nat} (hn : n < d.N_CTX) : n ∈ keys d n := by
  simp [keys, hn]

theorem nkeys_eq (d : Inst) (n : Nat) : nkeys d n = ((keys d n).card : ℝ) := by
  unfold nkeys keys
  simp

theorem mem_keys {d : Inst} {n j : Nat} : j ∈ keys d n ↔ j < d.N_CTX ∧ (d.STAGE = 1 ∨ j ≤ n) := by
  simp [keys]

end

end Claims.AttnFwd
