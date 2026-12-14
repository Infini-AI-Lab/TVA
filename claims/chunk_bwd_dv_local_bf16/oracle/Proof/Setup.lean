import Proof.Consts
import TVA.Proof
import Proof.Tail
import Proof.Post
import Proof.Vals

/-!
# What the tail knows about its program

The tail's variables are the base pointers of the head's rows, the token offsets `o_t` of the
chunk's lanes and the sequence length `T`. `Setup` records their values: `q`, `k` point at
`qOff`, `do_`, `dv` at `oOff`, the gate pointer at `gOff`, lane `l` of `o_t` is the offset
`chkOf·BT + l`, and `T` is the sequence length. The lemmas give lane `l`'s token (`pos`), the
mask `m_t` (`en`), the element each pointer lane names, and the room all index arithmetic has.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-! ## The offsets of the head's rows -/

/-- Element offset of program `(r, bh)`'s first token and query/key head in `q` and `k`. -/
def qOff (d : Inst) (V : Vv d) (r bh : Nat) : Nat := (baseOf d V r bh * d.H + hk d (hvOf d bh)) * d.K

/-- Element offset of the first token and value head in `do` and `dv`. -/
def oOff (d : Inst) (V : Vv d) (r bh : Nat) : Nat := (baseOf d V r bh * d.HV + hvOf d bh) * d.V

/-- Element offset of the first token and value head in `g`. -/
def gOff (d : Inst) (V : Vv d) (r bh : Nat) : Nat := baseOf d V r bh * d.HV + hvOf d bh

/-- **What the tail knows**: its pointers, the lanes of `o_t` and the sequence length. -/
structure Setup (d : Inst) (V : Vv d) (r bh : Nat) (q k do_ dv : Ptr .bf16) (gb : Ptr .f32)
    (o_t : Tensor [d.BT] I64) (T : I64) : Prop where
  q_eq : q = d.q.ptr (qOff d V r bh : Int)
  k_eq : k = d.k.ptr (qOff d V r bh : Int)
  do_eq : do_ = d.dO.ptr (oOff d V r bh : Int)
  dv_eq : dv = d.dv.ptr (oOff d V r bh : Int)
  g_eq : gb = d.g.ptr (gOff d V r bh : Int)
  ot : ∀ l : Fin d.BT, (o_t.get1 l).toInt = ((chkOf d V r bh * d.BT + l : Nat) : Int)
  T_eq : T.toInt = (lenOf d V r bh : Int)

/-- **The mask `m_t`**: lane `l` of `o_t < T` is `en`. -/
theorem mt_get {d : Inst} {V : Vv d} {r bh : Nat} {q k do_ dv : Ptr .bf16} {gb : Ptr .f32}
    {o_t : Tensor [d.BT] I64} {T : I64} (S : Setup d V r bh q k do_ dv gb o_t T) (l : Fin d.BT) :
    (o_t.ltS T).get1 l = en d V r bh l := by
  show (o_t.get1 l).lt T = _
  rw [IntV.lt_eq, S.ot l, S.T_eq]
  simp only [en, Nat.cast_lt]

/-! ## The geometry of a program of the grid -/

/-- The program's chunk starts inside its sequence: lane `0` is enabled. -/
theorem chunk_start_lt {d : Inst} (hd : d.ok) (V : Vv d) {r : Nat}
    (hr : r < nChunks d) (bh : Nat) : chkOf d V r bh * d.BT < lenOf d V r bh := by
  have hBT := bt_pos hd
  cases hvv : d.varlen
  · rw [chkOf_false hvv, lenOf, hi_false hvv, lo_false hvv, nOf_false hvv]
    have hrw : nChunks d = (d.T + d.BT - 1) / d.BT := by simp [nChunks, nchunks, hvv]
    rw [hrw] at hr
    have h1 : (r + 1) * d.BT ≤ d.T + d.BT - 1 := (Nat.le_div_iff_mul_le hBT).mp hr
    have h2 : (r + 1) * d.BT = r * d.BT + d.BT := by ring
    omega
  · obtain ⟨-, -, -, hseq, -⟩ := V.tab hvv
    obtain ⟨h1, h2, h3, h4⟩ := hseq r (row_lt_NT hvv hr)
    rw [chkOf_true hvv, lenOf, hi_true hvv, lo_true hvv, nOf_true hvv]
    have hmono := cuAt_step (V.tab hvv) (n := (seqat d V.ci r).toNat) (by omega)
    have h5 : cu d V.cu (seqat d V.ci r).toNat ≤ cu d V.cu ((seqat d V.ci r).toNat + 1) := hmono
    have hn0 := cuAt_nonneg (V.tab hvv) (n := (seqat d V.ci r).toNat) (by omega)
    obtain ⟨c, hc⟩ : ∃ c : Nat, chkat d V.ci r = (c : Int) := ⟨(chkat d V.ci r).toNat, (Int.toNat_of_nonneg h3).symm⟩
    rw [hc] at h4 ⊢
    have h6 : ((c * d.BT : Nat) : Int) < cu d V.cu ((seqat d V.ci r).toNat + 1) - cu d V.cu (seqat d V.ci r).toNat := by
      push_cast; exact h4
    simp only [Int.toNat_natCast]
    omega

/-- The program's value head is below `HV`, and its query/key head is below `H`. -/
theorem hk_lt {d : Inst} (hd : d.ok) (bh : Nat) : hk d (hvOf d bh) < d.H :=
  hk_lt_of hd (hvOf_lt hd bh)

/-- A matrix of `X + 1` rows of `H` heads of `K` columns lies below `B·T·H·K`. -/
theorem mat_lt {X H K h c BTt : Nat} (hX : X < BTt) (hh : h < H) (hc : c < K) :
    (X * H + h) * K + c < BTt * H * K := by
  have h1 : (X * H + h) * K + c < (X * H + h + 1) * K := by nlinarith
  have h2 : (X * H + h + 1) * K ≤ (X + 1) * H * K := by
    apply Nat.mul_le_mul_right
    nlinarith
  have h3 : (X + 1) * H * K ≤ BTt * H * K := by
    apply Nat.mul_le_mul_right
    apply Nat.mul_le_mul_right
    omega
  omega

section Geom
variable {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
  (hr : r < nChunks d) (hbh : bh < nRows d)
include hd V hr hbh

/-- The last token of the program's chunk is below the flat token count. -/
theorem last_tok_lt : baseOf d V r bh + lenOf d V r bh - 1 < d.B * d.T := by
  have h1 := pos_lt_hi V (nOf_lt hd V hr hbh) (l := 0) (by
    rw [en_iff, Nat.add_zero]; exact chunk_start_lt hd V hr bh)
  have h2 := hi_le_BT hd V (nOf_lt hd V hr hbh)
  have h3 := baseOf_add_len V r bh (nOf_lt hd V hr hbh)
  have h4 := chunk_start_lt hd V hr bh
  omega

end Geom

/-- A valid buffer's length times its element size is at most `2^64`. -/
theorem buf_len_le {d : DType} {b : Buf d} {m : Mem} (h : b.Valid m) : b.len * d.bytes ≤ 2 ^ 64 := by
  have := h.1; have := h.2.1; omega

section Geom2
variable {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
  (hr : r < nChunks d) (hbh : bh < nRows d)
include hd V hr hbh

/-- The last element of the program's `q`/`k` tile is inside the tensor. -/
theorem qk_tile_lt : qOff d V r bh + (lenOf d V r bh - 1) * (d.H * d.K) + (d.K - 1) * 1 <
    d.B * d.T * d.H * d.K := by
  have hl := chunk_start_lt hd V hr bh
  have hX := last_tok_lt hd V hr hbh
  have h1 : qOff d V r bh + (lenOf d V r bh - 1) * (d.H * d.K) + (d.K - 1) * 1 =
      ((baseOf d V r bh + lenOf d V r bh - 1) * d.H + hk d (hvOf d bh)) * d.K + (d.K - 1) := by
    unfold qOff
    have : baseOf d V r bh + lenOf d V r bh - 1 = baseOf d V r bh + (lenOf d V r bh - 1) := by omega
    rw [this]
    ring
  rw [h1]
  exact mat_lt hX (hk_lt hd bh) (by have := hd.K_pos; omega)

/-- The last element of the program's `do`/`dv` tile is inside the tensor. -/
theorem o_tile_lt : oOff d V r bh + (lenOf d V r bh - 1) * (d.HV * d.V) + (d.V - 1) * 1 <
    d.B * d.T * d.HV * d.V := by
  have hl := chunk_start_lt hd V hr bh
  have hX := last_tok_lt hd V hr hbh
  have h1 : oOff d V r bh + (lenOf d V r bh - 1) * (d.HV * d.V) + (d.V - 1) * 1 =
      ((baseOf d V r bh + lenOf d V r bh - 1) * d.HV + hvOf d bh) * d.V + (d.V - 1) := by
    unfold oOff
    have : baseOf d V r bh + lenOf d V r bh - 1 = baseOf d V r bh + (lenOf d V r bh - 1) := by omega
    rw [this]
    ring
  rw [h1]
  exact mat_lt hX (hvOf_lt hd bh) (by have := hd.V_pos; omega)

/-- The last element of the program's `g` column is inside the tensor. -/
theorem g_tile_lt : gOff d V r bh + (lenOf d V r bh - 1) * d.HV < d.B * d.T * d.HV := by
  have hl := chunk_start_lt hd V hr bh
  have hX := last_tok_lt hd V hr hbh
  have h1 : gOff d V r bh + (lenOf d V r bh - 1) * d.HV =
      (baseOf d V r bh + lenOf d V r bh - 1) * d.HV + hvOf d bh := by
    unfold gOff
    have : baseOf d V r bh + lenOf d V r bh - 1 = baseOf d V r bh + (lenOf d V r bh - 1) := by omega
    rw [this]
    ring
  rw [h1]
  have := mat_lt hX (hvOf_lt hd bh) (by norm_num : 0 < 1) (BTt := d.B * d.T) (K := 1) (c := 0)
  simpa using this

end Geom2

section Elems
variable {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
  (hr : r < nChunks d) (hbh : bh < nRows d)
include hd V hr hbh

/-- An enabled row `ρ` (offset `chunk·BT + i` inside the sequence) and a column `c < K` of the
program's `q`/`k` matrix is an element of the tensor `k`. -/
theorem k_elem_mem {i c : Nat} (hi : chkOf d V r bh * d.BT + i < lenOf d V r bh) (hc : c < d.K) :
    qOff d V r bh + (chkOf d V r bh * d.BT + i) * (d.H * d.K) + c * 1 ∈ kElems d := by
  have hen : en d V r bh i = true := (en_iff r bh i).mpr hi
  refine ⟨pos d V r bh i, hk d (hvOf d bh), c, pos_lt hd V hr hbh hen, hk_lt hd bh, hc, ?_⟩
  unfold kIdx qOff pos baseOf; ring

/-- The same for `q`. -/
theorem q_elem_mem {i c : Nat} (hi : chkOf d V r bh * d.BT + i < lenOf d V r bh) (hc : c < d.K) :
    qOff d V r bh + (chkOf d V r bh * d.BT + i) * (d.H * d.K) + c * 1 ∈ qElems d := by
  have hen : en d V r bh i = true := (en_iff r bh i).mpr hi
  refine ⟨pos d V r bh i, hk d (hvOf d bh), c, pos_lt hd V hr hbh hen, hk_lt hd bh, hc, ?_⟩
  unfold qIdx qOff pos baseOf; ring

/-- An enabled row and a column `c < V` of the program's `do`/`dv` matrix is an element of `dO`. -/
theorem dO_elem_mem {i c : Nat} (hi : chkOf d V r bh * d.BT + i < lenOf d V r bh) (hc : c < d.V) :
    oOff d V r bh + (chkOf d V r bh * d.BT + i) * (d.HV * d.V) + c * 1 ∈ dOElems d := by
  have hen : en d V r bh i = true := (en_iff r bh i).mpr hi
  refine ⟨pos d V r bh i, hvOf d bh, c, pos_lt hd V hr hbh hen, hvOf_lt hd bh, hc, ?_⟩
  unfold dOIdx oOff pos baseOf; ring

/-- An enabled row and a column `c < V` of the program's `do`/`dv` matrix is an element of `dv`. -/
theorem dv_elem_mem {i c : Nat} (hi : chkOf d V r bh * d.BT + i < lenOf d V r bh) (hc : c < d.V) :
    oOff d V r bh + (chkOf d V r bh * d.BT + i) * (d.HV * d.V) + c * 1 ∈ dvElems d := by
  have hen : en d V r bh i = true := (en_iff r bh i).mpr hi
  refine ⟨pos d V r bh i, hvOf d bh, c, pos_lt hd V hr hbh hen, hvOf_lt hd bh, hc, ?_⟩
  unfold dvIdx oOff pos baseOf; ring

end Elems

end Claims.ChunkBwdDvLocal
