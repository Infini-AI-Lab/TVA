import Claim
import TVA.Proof

/-!
# The model's body, the launch and the grid's coordinates

`body_eq` writes the model's body out line by line. Program `i` of the grid has
`program_id(0) = p0 i = i % gx` and `program_id(1) = p1 i = i / gx`; `p0` splits into the feature
block `iD i = p0 % nD` and the grid row `rG i = p0 / nD`, and `p1` into the batch row
`bOf i = p1 / H` and the head `hOf i = p1 % H`.
-/

namespace Claims.MeanPoolingFwd

open TVA

/-! ## The generated conditions under the names the proof uses -/

/-- The last element of a `[a, b, c]` row-major tensor. -/
theorem last3 {a b c : Nat} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) :
    (a - 1) * (b * c) + (b - 1) * c + (c - 1) + 1 = a * b * c := by
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- The last element of a `[a, b, c, e]` row-major tensor. -/
theorem last4 {a b c e : Nat} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (he : 0 < e) :
    (a - 1) * (b * c * e) + (b - 1) * (c * e) + (c - 1) * e + (e - 1) + 1 = a * b * c * e := by
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  obtain ⟨e', rfl⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

namespace Inst.ok

variable {d : Inst}

theorem bt_pow2 (hd : d.ok) : ∃ e, d.BT = 2 ^ e :=
  (hd.blocks [d.BT] (by simp [blockShapes])).1 d.BT (by simp)

theorem bd_pow2 (hd : d.ok) : ∃ e, d.BD = 2 ^ e :=
  (hd.blocks [d.BD] (by simp [blockShapes])).1 d.BD (by simp)

theorem block_le (hd : d.ok) : d.BT * d.BD ≤ 2 ^ 20 := by
  have := (hd.blocks [d.BT, d.BD] (by simp [blockShapes])).2
  simpa using this

theorem idx_ok (hd : d.ok) : d.idxD = .i32 ∨ d.idxD = .i64 := hd.idxD_dtype

theorem T_lt (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32

theorem x_len (hd : d.ok) : d.B * d.T * d.H * d.D ≤ d.x.len := by
  rcases Nat.eq_zero_or_pos d.T with h0 | h0
  · simp [h0]
  have := hd.x_fits (d.B - 1) (d.T - 1) (d.H - 1) (d.D - 1) (by have := hd.B_pos; omega)
    (by omega) (by have := hd.H_pos; omega) (by have := hd.D_pos; omega)
  have e := last4 hd.B_pos h0 hd.H_pos hd.D_pos
  unfold xIdx at this
  omega

theorem o_len (hd : d.ok) : nrows d * d.H * d.D ≤ d.o.len := by
  rcases Nat.eq_zero_or_pos (nrows d) with h0 | h0
  · simp [h0]
  have := hd.o_fits (nrows d - 1) (d.H - 1) (d.D - 1) (by unfold nrows at h0 ⊢; omega)
    (by have := hd.H_pos; omega) (by have := hd.D_pos; omega)
  have e := last3 h0 hd.H_pos hd.D_pos
  unfold oIdx at this
  omega

theorem grid_lt (hd : d.ok) : (d.D + d.BD - 1) / d.BD * nt d * (d.B * d.H) < 2 ^ 31 := by
  have := hd.grid_size
  simpa using this

theorem cu_len (hd : d.ok) (hv : d.varlen = true) : d.N + 1 ≤ d.cu.len := by
  have := hd.cu_fits hv d.N (by omega)
  unfold cuIdx at this
  omega

theorem ci_len (hd : d.ok) (hv : d.varlen = true) : 2 * d.NT ≤ d.ci.len := by
  rcases Nat.eq_zero_or_pos d.NT with h0 | h0
  · omega
  have := hd.ci_fits hv (d.NT - 1) 1 (by omega) (by omega)
  unfold ciIdx at this
  omega

end Inst.ok

set_option linter.unusedVariables false in
/-- Lines 108–117 of `mean_pooling_fwd_kernel`, the part both branches of the flag's `if` share:
the offsets, the mask, the pointers, the masked load, the mean and the store. The scalars are the
`int64` `i_d`, `i_t`, `i_h`, `i_tg` and `bos`, and `getT`, which hands `T` (as an `int64`) to the
code that reads it: on a variable-length launch the `int64` `T = eos - bos` itself, on a
fixed-length one the `int32` `T` argument converted to `int64` at each of its two uses (line 110
and line 116). -/
def tailK (x_ptr o_ptr : Ptr .bf16) (H D BT BD : Nat) (i_d i_t i_h i_tg bos : I64)
    (getT : (I64 → Prog Unit) → Prog Unit) : Prog Unit := do
  -- line 108: the `int64` `i_t * BT` (the constexpr built in `int64`) plus `tl.arange(0, BT)`
  -- (`int32`, promoted to `int64`)
  let o_t : Tensor [BT] I64 := bc (i_t * (IntV.ofNat BT : I64)) + (← tl.convert .i32 .i64 (tl.arange 0 BT))
  -- line 109: the same for the feature block
  let o_d : Tensor [BD] I64 := bc (i_d * (IntV.ofNat BD : I64)) + (← tl.convert .i32 .i64 (tl.arange 0 BD))
  -- line 110: `o_t[:, None] < T` and `o_d[None, :] < D` (the Python `D` an `int32`, promoted to
  -- `int64`), signed `int64` comparisons, each side broadcast to `[BT, BD]`
  getT fun T64 => do
  let m_x : Tensor [BT, BD] Bool :=
    Tensor.and (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 o_t) (bc T64 : Tensor [BT, 1] I64)) BD)
      (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 o_d)
        (bc (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat D : I32))).item : Tensor [1, BD] I64)) BT)
  -- line 111: left to right, `int64` products and sums (each constexpr, and the Python product
  -- `H*D`, built in `int64`), the pointer advanced in elements by the scalar, then by the
  -- `[BT, 1]` row term (broadcast to `[BT, BD]`), then by the `[1, BD]` column term
  let p_x : Tensor [BT, BD] (Ptr .bf16) :=
    Tensor.bcastCols ((x_ptr + (bos * (IntV.ofNat H : I64) + i_h) * (IntV.ofNat D : I64))
      + (Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat (H * D) : I64) : Tensor [BT, 1] I64)) BD
      + Tensor.bcastRows (Tensor.unsqueeze0 o_d) BT
  -- line 112
  let p_o : Tensor [BD] (Ptr .bf16) :=
    (o_ptr + (i_tg * (IntV.ofNat H : I64) + i_h) * (IntV.ofNat D : I64)) + o_d
  -- line 114: the masked load, `other=0.0` the `float32` `+0` converted to `bfloat16`; then
  -- `.to(tl.float32)` (exact)
  let b_x : Tensor [BT, BD] F32 ← tl.cvt (← tl.load p_x (some m_x)
    (some (← tl.convert .f32 .bf16 (tl.full [BT, BD] (FloatV.litF32 (FloatV.ofPat 0))))))
  -- line 116: `tl.sum(b_x, axis=0)`, IEEE additions along a tree per column (no product feeds
  -- it); then Python's `min` with a tensor operand, `tl.minimum`, on `int64` (the constexpr `BT`
  -- an `int32` tensor, promoted; `T - i_t * BT` the wrapping `int64` difference): the exact
  -- `tl.iminimum`; `/` of the `float32` block by the `int64` scalar converts the scalar to
  -- `float32` (`tl.itof`), broadcasts it, and divides with the platform's division
  let b_s ← tl.sum0 b_x
  getT fun T64 => do
  let L := (tl.iminimum (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat BT : I32)))
    (Tensor.scalar (T64 - i_t * (IntV.ofNat BT : I64)))).item
  let L32 : Tensor [] F32 ← tl.itof (Tensor.scalar L)
  let b_o ← tl.div b_s (bc L32.item)
  -- line 117: `.to(p_o.dtype.element_ty)`, one rounding to nearest even into `bfloat16`; the
  -- masked store, `o_d < D` as on line 110 (the `int32` `D` converted again)
  let D64 := (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat D : I32))).item
  let out : Tensor [BD] BF16 ← tl.cvt b_o
  tl.store p_o out (some (Tensor.lt o_d (bc D64 : Tensor [BD] I64)))

/-- The model's body, unfolded (the translation, with lines 108–117 as `tailK`). -/
theorem body_eq (d : Inst) (hd : d.ok) (c : Ctx) :
    (model d).body c =
      (do
        let pid := (← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))).item
        let i_d := (← tl.irem (Tensor.scalar pid) (Tensor.scalar
          (IntV.ofNat ((d.D + (d.BD - 1)) / d.BD) : I64))).item
        let i_t := (← tl.idiv (Tensor.scalar pid) (Tensor.scalar
          (IntV.ofNat ((d.D + (d.BD - 1)) / d.BD) : I64))).item
        let i_bh := (← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 1))).item
        let i_b := (← tl.idiv (Tensor.scalar i_bh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        let i_h := (← tl.irem (Tensor.scalar i_bh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        if d.varlen then do
            let i_tg := i_t
            let i_n := (← tl.convert d.idxD .i32 (Tensor.scalar
              (← tl.load1 (d.ci.ptr 0 + i_t * (IntV.ofNat 2 : I64))))).item
            let i_t := (← tl.convert d.idxD .i64 (Tensor.scalar
              (← tl.load1 (d.ci.ptr 0 + i_t * (IntV.ofNat 2 : I64) + (IntV.ofNat 1 : I32))))).item
            let bos := (← tl.convert d.idxD .i64 (Tensor.scalar (← tl.load1 (d.cu.ptr 0 + i_n)))).item
            let eos := (← tl.convert d.idxD .i64
              (Tensor.scalar (← tl.load1 (d.cu.ptr 0 + i_n + (IntV.ofNat 1 : I32))))).item
            let T : I64 := eos - bos
            let NT := (← tl.idiv (Tensor.scalar (T + (IntV.ofNat (d.BT - 1) : I64)))
              (Tensor.scalar (IntV.ofNat d.BT : I64))).item
            tailK (d.x.ptr 0) (d.o.ptr 0) d.H d.D d.BT d.BD i_d i_t i_h i_tg bos fun k => k T
          else do
            let NT := (← tl.idiv (Tensor.scalar (IntV.ofNat d.T + (IntV.ofNat (d.BT - 1) : I32)))
              (Tensor.scalar (IntV.ofNat d.BT : I32))).item
            let i_tg := i_b * (← tl.convert .i32 .i64 (Tensor.scalar NT)).item + i_t
            let bos := i_b * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            let eos := i_b * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
              + (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            tailK (d.x.ptr 0) (d.o.ptr 0) d.H d.D d.BT d.BD i_d i_t i_h i_tg bos fun k => do
              k (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item) := by
  have h : d.idxD = .i32 ∨ d.idxD = .i64 := hd.idxD_dtype
  obtain ⟨varlen, B, T, H, D, BT, BD, idxD, N, NT, x, o, cu, ci⟩ := d
  simp only at h
  cases varlen <;> rcases h with rfl | rfl <;> rfl

/-! ## The grid -/

/-- The feature blocks, `cdiv(D, BD)`. -/
def nD (d : Inst) : Nat := (d.D + d.BD - 1) / d.BD

/-- The chunks of a fixed-length row: `triton.cdiv(T, BT)`. -/
abbrev ntFix (d : Inst) : Nat := (d.T + d.BT - 1) / d.BT

/-- The grid rows, `NT`: `len(chunk_indices)` or `cdiv(T, BT)` (the claim's `nt`). -/
def ntG (d : Inst) : Nat := if d.varlen then d.NT else ntFix d

theorem ntG_eq (d : Inst) : ntG d = nt d := rfl

/-- Axis 0 of the grid. -/
def gx (d : Inst) : Nat := nD d * ntG d

/-- Axis 1 of the grid. -/
def gy (d : Inst) : Nat := d.B * d.H

/-- Program `i`'s coordinate on axis 0. -/
def p0 (d : Inst) (i : Nat) : Nat := i % gx d

/-- Program `i`'s coordinate on axis 1. -/
def p1 (d : Inst) (i : Nat) : Nat := i / gx d % gy d

/-- Program `i`'s feature block, `i_d`. -/
def iD (d : Inst) (i : Nat) : Nat := p0 d i % nD d

/-- Program `i`'s grid row, the first `i_t`. -/
def rG (d : Inst) (i : Nat) : Nat := p0 d i / nD d

/-- Program `i`'s batch row, `i_b`. -/
def bOf (d : Inst) (i : Nat) : Nat := p1 d i / d.H

/-- Program `i`'s head, `i_h`. -/
def hOf (d : Inst) (i : Nat) : Nat := p1 d i % d.H

/-- The launch has `gx · gy` programs. -/
theorem launch_size (d : Inst) : (launch d).size = gx d * gy d := by
  simp [Launch.size, launch, gx, gy, nD, ntG_eq]

/-- Program `i` has `program_id(0) = p0 i`. -/
theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = p0 d i := by
  simp [Launch.ctx, launch, p0, gx, nD, ntG_eq]

/-- Program `i` has `program_id(1) = p1 i`. -/
theorem launch_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = p1 d i := by
  simp [Launch.ctx, launch, p1, gx, gy, nD, ntG_eq]

/-- `BT` is positive. -/
theorem bt_pos {d : Inst} (hd : d.ok) : 0 < d.BT := by
  obtain ⟨e, he⟩ := hd.bt_pow2; rw [he]; exact Nat.two_pow_pos e

/-- `BD` is positive. -/
theorem bd_pos {d : Inst} (hd : d.ok) : 0 < d.BD := by have := hd.bd_ge; omega

/-- `BT ≤ 2^16`. -/
theorem bt_le {d : Inst} (hd : d.ok) : d.BT ≤ 2 ^ 16 := by
  have h1 := hd.block_le
  have h2 := hd.bd_ge
  by_contra h
  have : 2 ^ 16 * 16 < d.BT * d.BD := by
    calc 2 ^ 16 * 16 < d.BT * 16 := Nat.mul_lt_mul_of_pos_right (by omega) (by norm_num)
      _ ≤ d.BT * d.BD := Nat.mul_le_mul_left _ h2
  omega

/-- `BT = 2^e` with `e = log₂ BT ≤ 16`. -/
theorem bt_log {d : Inst} (hd : d.ok) : d.BT = 2 ^ Nat.log 2 d.BT ∧ Nat.log 2 d.BT ≤ 16 := by
  obtain ⟨e, he⟩ := hd.bt_pow2
  have hl : Nat.log 2 d.BT = e := by rw [he]; exact Nat.log_pow (by norm_num) e
  rw [hl]
  refine ⟨he, ?_⟩
  have h := bt_le hd
  rw [he] at h
  exact (Nat.pow_le_pow_iff_right (by norm_num)).mp h

/-- The depth bound of a sum over `BT` leaves is `log₂ BT`. -/
theorem clog_bt {d : Inst} (hd : d.ok) : Nat.clog 2 d.BT = Nat.log 2 d.BT := by
  obtain ⟨h, -⟩ := bt_log hd
  rw [h, Nat.clog_pow 2 _ (by norm_num), Nat.log_pow (by norm_num)]

/-- `nD · BD` covers `D`, and not by a whole block more. -/
theorem nD_mul (d : Inst) (hd : d.ok) : d.D ≤ nD d * d.BD ∧ nD d * d.BD < d.D + d.BD := by
  have hb := bd_pos hd
  unfold nD
  constructor
  · have := Nat.div_add_mod (d.D + d.BD - 1) d.BD
    have := Nat.mod_lt (d.D + d.BD - 1) hb
    rw [Nat.mul_comm]; omega
  · have := Nat.div_mul_le_self (d.D + d.BD - 1) d.BD
    omega

/-- `ntFix · BT` covers `T`, and not by a whole chunk more. -/
theorem ntFix_mul (d : Inst) (hd : d.ok) : d.T ≤ ntFix d * d.BT ∧ ntFix d * d.BT < d.T + d.BT := by
  have hb := bt_pos hd
  unfold ntFix
  constructor
  · have := Nat.div_add_mod (d.T + d.BT - 1) d.BT
    have := Nat.mod_lt (d.T + d.BT - 1) hb
    rw [Nat.mul_comm]; omega
  · have := Nat.div_mul_le_self (d.T + d.BT - 1) d.BT
    omega

/-- `nD ≥ 1`. -/
theorem nD_pos {d : Inst} (hd : d.ok) : 0 < nD d :=
  Nat.pos_of_ne_zero fun h => by
    have h1 := (nD_mul d hd).1
    rw [h, Nat.zero_mul] at h1
    have := hd.D_pos
    omega

/-- `nD ≤ 2^13`. -/
theorem nD_le {d : Inst} (hd : d.ok) : nD d ≤ 2 ^ 13 := by
  have h1 := (nD_mul d hd).2
  have h2 := hd.D_le
  have h3 := hd.bd_ge
  by_contra h
  have h4 : (2 ^ 13 + 1) * d.BD ≤ nD d * d.BD := Nat.mul_le_mul_right _ (by omega)
  have h5 : 2 ^ 13 * 16 ≤ 2 ^ 13 * d.BD := Nat.mul_le_mul_left _ h3
  rw [Nat.add_mul] at h4
  omega

/-- The grid has fewer than `2^31` programs. -/
theorem size_lt {d : Inst} (hd : d.ok) : gx d * gy d < 2 ^ 31 := hd.grid_lt

/-- A program of the grid has its coordinates inside the grid. -/
theorem coords_lt {d : Inst} {i : Nat} (hi : i < gx d * gy d) :
    p0 d i < gx d ∧ i / gx d < gy d ∧ p1 d i = i / gx d := by
  have hgx : 0 < gx d := by
    rcases Nat.eq_zero_or_pos (gx d) with h | h
    · rw [h, Nat.zero_mul] at hi; omega
    · exact h
  have h2 : i / gx d < gy d := (Nat.div_lt_iff_lt_mul hgx).mpr (by rw [Nat.mul_comm]; exact hi)
  exact ⟨Nat.mod_lt _ hgx, h2, Nat.mod_eq_of_lt h2⟩

/-- A program's grid row is below `ntG`, its feature block below `nD`. -/
theorem rG_lt {d : Inst} (hd : d.ok) {i : Nat} (hi : i < gx d * gy d) :
    rG d i < ntG d ∧ iD d i < nD d := by
  have h := (coords_lt hi).1
  have hn := nD_pos hd
  refine ⟨?_, Nat.mod_lt _ hn⟩
  unfold rG
  exact (Nat.div_lt_iff_lt_mul hn).mpr (by unfold gx at h; rw [Nat.mul_comm]; exact h)

/-- A program's batch row is below `B`, its head below `H`. -/
theorem bOf_lt {d : Inst} (hd : d.ok) {i : Nat} (hi : i < gx d * gy d) :
    bOf d i < d.B ∧ hOf d i < d.H := by
  have h := (coords_lt hi).2.1
  have h' := (coords_lt hi).2.2
  refine ⟨?_, Nat.mod_lt _ hd.H_pos⟩
  unfold bOf; rw [h']
  exact (Nat.div_lt_iff_lt_mul hd.H_pos).mpr (by unfold gy at h; exact h)

/-! ## The launch is valid -/

theorem tritonOk_nil : Shape.TritonOk [] :=
  ⟨by intro k hk; exact absurd hk List.not_mem_nil, by decide⟩

/-- The shape `[1]` is accepted by Triton. -/
theorem tritonOk_one : Shape.TritonOk [1] :=
  ⟨by
    intro k hk
    rw [List.mem_singleton] at hk
    subst hk
    exact ⟨0, rfl⟩, by decide⟩

/-- A power-of-two dimension in front of an accepted shape, within `2^20` elements, is accepted. -/
theorem tritonOk_cons {a : Nat} {s : Shape} (ha : ∃ e, a = 2 ^ e) (hs : Shape.TritonOk s)
    (h : (a :: s).prod ≤ 2 ^ 20) : Shape.TritonOk (a :: s) :=
  ⟨fun k hk => by
    rcases List.mem_cons.mp hk with rfl | hk
    · exact ha
    · exact hs.1 k hk,
   h⟩

/-- **The launch is valid** on every covered instance. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨?_, ?_, ?_, ?_, rfl, rfl, rfl, ?_⟩
  · exact hd.grid_x
  · exact hd.grid_y
  · show (1 : Nat) < 2 ^ 16
    norm_num
  · rw [launch_size]
    exact hd.grid_lt
  · exact hd.blocks

end Claims.MeanPoolingFwd
