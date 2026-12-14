import Claim

/-!
# Constants of the source

The `float32` constants and the `tl.dot` configuration the kernel's lines use.
-/

namespace Claims.PrefillAttnVarlen

open TVA

/-- The `float32` `+0` (`other=0.0`, the `tl.where` value `0` beside `float("-inf")`). -/
def zf32 : F32 := FloatV.litF32 (FloatV.ofPat 0)

/-- The `float32` `+∞` (`float("inf")` of line 110, in an arithmetic operation on `float32`). -/
def pinf32 : F32 := FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)

/-- The `float32` `−∞` (`float("-inf")` of line 140, a `tl.where` value). -/
def ninf32 : F32 := FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000)

/-- The `tl.dot` configuration of lines 132 and 171: `bfloat16` operands, the default `float32`
accumulator, the default `input_precision` (`tf32`; no effect on 16-bit operands) and the default
`max_num_imprecise_acc` (`0`, not an fp8 dot). -/
def cfgBF16 : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- `BLOCK = 128`, the wrapper's choice on an H200 (line 204): `BLOCK_M` and `BLOCK_N`. -/
def BLOCK : Nat := 128

/-- The number of query blocks, `cdiv(max_input_len, 128)` (line 215). -/
def nBlocks (d : Inst) : Nat := (d.maxLen + BLOCK - 1) / BLOCK

/-- `kv_group_num` (the host's `num_heads // num_kv_heads`). -/
def kvg (d : Inst) : Nat := d.kv_group_num

/-- The key/value head of query head `h`: `h // kv_group_num`. -/
def kvh (d : Inst) (h : Nat) : Nat := h / kvg d

/-- The loop trips that reach key `L`: `L // 128 + 1`. -/
def trips (L : Nat) : Nat := L / BLOCK + 1

/-- The relative tolerance as a function of `BD = BLOCK_DMODEL`, the trips `T` and the row's score
bound `X` (the formula the generated `tolrel` states). -/
noncomputable def tolRel (BD T : Nat) (X : ℝ) : ℝ :=
  2 ^ (-6 : ℤ) + (T : ℝ) * 2 ^ (-14 : ℤ) + ((BD : ℝ) + 16) * X * 2 ^ (-20 : ℤ)

/-- The absolute floor as a function of `Σ|v|`. -/
noncomputable def tolAbs (vs : ℝ) : ℝ := (1 / 2 ^ 80) * (1 + vs)

/-! ## Values read from a memory

The generated `Pre` and `Post` name the input values by functions. The walk reads them back from
the initial memory: `qF d m i0 i1 i2` is the `bfloat16` at element `qIdx d i0 i1 i2` of `q`'s
storage in `m` (`default` if absent), and so on. The proof's facts are about the generated
definitions (`st`, `ln`, `lastk`, `score`, ...) applied to these readers. -/

/-- The `bfloat16` value at element `i` of a buffer, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr

/-- `b_start_loc[i]` as read from `m`. -/
def bslF (d : Inst) (m : Mem) (i : Nat) : I32 :=
  (m.read .i32 (d.b_start_loc.ptr (b_start_locIdx d i : Int)).addr).getD default
/-- `b_seq_len[i]` as read from `m`. -/
def bsqF (d : Inst) (m : Mem) (i : Nat) : I32 :=
  (m.read .i32 (d.b_seq_len.ptr (b_seq_lenIdx d i : Int)).addr).getD default
/-- `q[i0, i1, i2]` as read from `m`. -/
def qF (d : Inst) (m : Mem) (i0 i1 i2 : Nat) : BF16 :=
  (m.read .bf16 (d.q.ptr (qIdx d i0 i1 i2 : Int)).addr).getD default
/-- `k[i0, i1, i2]` as read from `m`. -/
def kF (d : Inst) (m : Mem) (i0 i1 i2 : Nat) : BF16 :=
  (m.read .bf16 (d.k.ptr (kIdx d i0 i1 i2 : Int)).addr).getD default
/-- `v[i0, i1, i2]` as read from `m`. -/
def vF (d : Inst) (m : Mem) (i0 i1 i2 : Nat) : BF16 :=
  (m.read .bf16 (d.v.ptr (vIdx d i0 i1 i2 : Int)).addr).getD default

/-- `b_start_loc[b]`, the first token of sequence `b`, in `m`. -/
abbrev startOf (d : Inst) (m : Mem) (b : Nat) : Nat := st d (bslF d m) b
/-- `b_seq_len[b]`, the length of sequence `b`, in `m`. -/
abbrev lenOf (d : Inst) (m : Mem) (b : Nat) : Nat := ln d (bsqF d m) b
/-- The last key query `p` of sequence `b` attends, in `m`. -/
abbrev lastKey (d : Inst) (m : Mem) (b p : Nat) : Nat := lastk d (bsqF d m) b p

/-- Component `e` of the query of local position `p` of sequence `b`, head `h`, as a rational. -/
def qv (d : Inst) (m : Mem) (b h p e : Nat) : ℚ := (qF d m (startOf d m b + p) h e).toRat
/-- Component `e` of the key of local position `j` of sequence `b`, for query head `h`. -/
def kv (d : Inst) (m : Mem) (b h j e : Nat) : ℚ :=
  (kF d m (startOf d m b + j) (kvh d h) e).toRat
/-- Component `e` of the value of local position `j` of sequence `b`, for query head `h`. -/
def vv (d : Inst) (m : Mem) (b h j e : Nat) : ℚ :=
  (vF d m (startOf d m b + j) (kvh d h) e).toRat

/-- The generated `score` on the values read from `m`. -/
noncomputable abbrev scoreM (d : Inst) (m : Mem) (b h p j : Nat) : ℝ :=
  score d (qF d m) (kF d m) (bslF d m) b h p j
/-- The generated `scoremag` on the values read from `m`. -/
noncomputable abbrev scoreMag (d : Inst) (m : Mem) (b h p j : Nat) : ℝ :=
  scoremag d (qF d m) (kF d m) (bslF d m) b h p j
/-- The generated `xrow` on the values read from `m`. -/
noncomputable abbrev Xrow (d : Inst) (m : Mem) (b h p : Nat) : ℝ :=
  xrow d (qF d m) (kF d m) (bsqF d m) (bslF d m) b h p
/-- The generated `attnref` on the values read from `m`. -/
noncomputable abbrev attnRef (d : Inst) (m : Mem) (b h p e : Nat) : ℝ :=
  attnref d (qF d m) (kF d m) (vF d m) (bsqF d m) (bslF d m) b h p e
/-- The generated `attnabs` on the values read from `m`. -/
noncomputable abbrev attnAbs (d : Inst) (m : Mem) (b h p e : Nat) : ℝ :=
  attnabs d (qF d m) (kF d m) (vF d m) (bsqF d m) (bslF d m) b h p e
/-- The generated `vsum` on the values read from `m`. -/
noncomputable abbrev vSum (d : Inst) (m : Mem) (b h p e : Nat) : ℝ :=
  vsum d (vF d m) (bsqF d m) (bslF d m) b h p e
/-- The generated `tolrel` on the values read from `m`. -/
noncomputable abbrev tolRelM (d : Inst) (m : Mem) (b h p : Nat) : ℝ :=
  tolrel d (qF d m) (kF d m) (bsqF d m) (bslF d m) b h p

end Claims.PrefillAttnVarlen
