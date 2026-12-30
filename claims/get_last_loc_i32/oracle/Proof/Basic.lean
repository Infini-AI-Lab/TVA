import Claim
import TVA.Proof

/-!
# `get_last_loc_i32`: definitions and facts

Program `p` of the grid `cdiv(num_tokens, 256)` serves the requests of its block (`Block.Tile p
256 num_tokens`): it reads their `prefix_lens` and `req_pool_indices` elements, gathers the table
entries `tix j = rpi(j) · stride + plen(j) - 1` of the requests with `plen(j) > 0` (`gat`), and
writes their `result` elements. The values are read from the initial memory (`Buf.val`).
-/

namespace Claims.GetLastLoc

open TVA Block

/-- The number of programs, `cdiv(num_tokens, 256)`. -/
def G (d : Inst) : Nat := (d.num_tokens + 256 - 1) / 256

/-- Request `j`'s row, read from `m`. -/
def rpiI (d : Inst) (m : Mem) (j : Nat) : ℤ := (Buf.val m d.req_pool_indices j).toInt

/-- Request `j`'s cached length, read from `m`. -/
def plI (d : Inst) (m : Mem) (j : Nat) : ℤ := dLInt (Buf.val m d.prefix_lens j)

/-- Request `j`'s last cached position in the flat table. -/
def tix (d : Inst) (m : Mem) (j : Nat) : ℤ :=
  rpiI d m j * (d.req_to_token_stride : ℤ) + plI d m j - 1

/-- What `result[j]` must hold. -/
def val (d : Inst) (m : Mem) (j : Nat) : ℤ :=
  if 0 < plI d m j then (Buf.val m d.req_to_token (tix d m j).toNat).toInt else -1

/-- The table elements program `p` gathers. -/
def gat (d : Inst) (m : Mem) (p : Nat) : Set Nat :=
  {k | ∃ j, Tile p 256 d.num_tokens j ∧ 0 < plI d m j ∧ k = (tix d m j).toNat}

/-- Program `p` reads its block of `prefix_lens` and `req_pool_indices`, and its gathered table elements. -/
def R (d : Inst) (m : Mem) (p : Nat) : Set Int :=
  d.prefix_lens.tile p 256 d.num_tokens ∪ d.req_pool_indices.tile p 256 d.num_tokens ∪
    d.req_to_token.elems (gat d m p)

/-- Program `p` writes its block of `result`. -/
def W (d : Inst) (p : Nat) : Set Int := d.result.tile p 256 d.num_tokens

/-- After program `p`, each element of its block of `result` holds `val`. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j, Tile p 256 d.num_tokens j →
    ∃ r, m.read d.dL (d.result.ptr j).addr = some r ∧ dLInt r = val d init j

/-! ## Facts -/

theorem pl_len {d : Inst} (hd : d.ok) : d.num_tokens ≤ d.prefix_lens.len := Nat.le_of_fits1 hd.prefix_lens_fits
theorem rp_len {d : Inst} (hd : d.ok) : d.num_tokens ≤ d.req_pool_indices.len :=
  Nat.le_of_fits1 hd.req_pool_indices_fits
theorem res_len {d : Inst} (hd : d.ok) : d.num_tokens ≤ d.result.len := Nat.le_of_fits1 hd.result_fits
theorem rtt_len {d : Inst} (hd : d.ok) : d.table_len ≤ d.req_to_token.len := Nat.le_of_fits1 hd.req_to_token_fits

/-- The table has at most `2^62` elements (its `4`-byte elements lie below `2^64`). -/
theorem table_le {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) : d.table_len ≤ 2 ^ 62 := by
  obtain ⟨⟨h0, h1, -⟩, -⟩ := hpre
  have := rtt_len hd
  simp only [DType.bytes] at h1
  omega

/-- The requests' lengths and rows, as `Pre` gives them. -/
theorem tix_ok {d : Inst} {init : Mem} (hpre : Pre d init) {j : Nat}
    (hj : j < d.num_tokens) (hpos : 0 < plI d init j) :
    0 ≤ rpiI d init j ∧ 0 ≤ tix d init j ∧ tix d init j < d.table_len := by
  obtain ⟨-, -, -, -, plf, rpf, hplr, hrpr, hA⟩ := hpre
  have e1 : Buf.val init d.prefix_lens j = plf j := Buf.val_of_read (hplr j hj)
  have e2 : Buf.val init d.req_pool_indices j = rpf j := Buf.val_of_read (hrpr j hj)
  have hpl : plI d init j = plen d plf j := by simp only [plI, plen, e1]
  have hrp : rpiI d init j = rpi d rpf j := by simp only [rpiI, rpi, e2]
  obtain ⟨h1, h2⟩ := hA.last_in_table j hj (by rw [← hpl]; exact hpos)
  rw [← hpl, ← hrp] at h2
  rw [← hrp] at h1
  have : 0 ≤ rpiI d init j * (d.req_to_token_stride : ℤ) := mul_nonneg h1 (by positivity)
  refine ⟨h1, ?_, ?_⟩ <;> simp only [tix] <;> omega

/-- The grid's programs have `int32` offsets that do not wrap. -/
theorem fits {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) : Fits p 256 :=
  fits_of_grid_pow2 (e := 8) (by norm_num) (by norm_num) hd.num_tokens_int32 hp

/-- The generated offsets are the block pattern's. -/
theorem offs_eq (c : Ctx) :
    ((tl.arange 0 256) + (bc (tl.program_id c 0 * (IntV.ofInt 256 : I32)) : Tensor [256] I32) : Tensor [256] I32)
      = Block.offs (c.pid 0) 256 := by
  refine Tensor.ext (funext fun i => ?_)
  show (tl.arange 0 256).get i + (IntV.ofNat (c.pid 0) * (IntV.ofInt 256 : I32)) =
    IntV.ofNat (c.pid 0) * (IntV.ofNat 256 : I32) + (tl.arange 0 256).get i
  rw [add_comm]
  rfl

/-- The generated mask is the block pattern's. -/
theorem mask_eq (p n : Nat) :
    Tensor.lt (Block.offs p 256 : Tensor [256] I32) (bc (IntV.ofNat n : I32) : Tensor [256] I32) =
      Block.mask p 256 n := rfl

/-- The gathered index: `rpi · stride + (plen - 1)` in `int64` keeps its value. -/
theorem gidx_toInt {a b c : I64} {x y : ℤ} {S : Nat} {T : Nat} (ha : a.toInt = x) (hb : b.toInt = S)
    (hc : c.toInt = y) (hx : 0 ≤ x) (hy : 0 ≤ y) (hT : x * S + y < T) (hT62 : T ≤ 2 ^ 62) :
    (a * b + c).toInt = x * S + y := by
  have h1 : 0 ≤ x * (S : ℤ) := mul_nonneg hx (by positivity)
  have hm : (a * b).toInt = x * S := IntV.toInt_mul ha hb (IntV.I64.sfits (by omega) (by omega))
  exact IntV.toInt_add hm hc (IntV.I64.sfits (by omega) (by omega))

/-- An element of a tile is a lane of its block. -/
theorem tile_lane' {p n j : Nat} (h : Tile p 256 n j) : ∃ l : Fin (256 - 0), j = p * 256 + l := by
  obtain ⟨h1, h2, -⟩ := h
  exact ⟨⟨j - p * 256, by omega⟩, by show j = p * 256 + (j - p * 256); omega⟩

end Claims.GetLastLoc
