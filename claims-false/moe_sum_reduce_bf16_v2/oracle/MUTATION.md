# Answer key: `moe_sum_reduce_bf16_v2`

**Base claim:** `claims/moe_sum_reduce_bf16` (`Claims.MoeSumReduce`). **New namespace:**
`Claims.MoeSumReduceV2`. (Assigned base `rotary_varlen_bf16` was not used: every offset in its
kernel is `int64` — `program_id(0/1).to(int64)`, `bos`/`eos` loaded as `int64`, `o_t`, `o_cs` —
except `i_h * D` (grid axis 2 `< 2^16` times `D <= 256`) and the varlen sequence index `i_n + 1`,
which two requires (`n_lt`, `n_le`) each keep far below `2^31`; no single relaxed `require` wraps.)

**Kind:** an `int32` offset that wraps: the launch's argument `input_stride_0 = int32(K * D)` (the
row stride of `input`, a size product) exceeds `2^31 - 1` and wraps negative; the kernel widens it to
`int64` only after the wrap, and `offs_token * input_stride_0` steps backwards out of `input`.

**Mutation:** the spec line `require stride_lt : K * D < 2^31` (``input.stride(0) = topk_num *
hidden_dim` is passed as an `int32` ``) is removed; `Inst.ok` loses the field `stride_lt`. `K_le`
(`K <= 2^20`), `D_dim` (`D <= 2^17`) and the auto `K_int32`/`D_int32` stay; none bounds the product
(`2^37`). Plausible: the kernel's first lines cast the strides to `int64`
(`tl.cast(input_stride_0, dtype=tl.int64)`), which reads as if overflow were handled.

```diff
-spec moe_sum_reduce_bf16
+spec moe_sum_reduce_bf16_v2
-namespace Claims.MoeSumReduce
+namespace Claims.MoeSumReduceV2
-require stride_lt : K * D < 2^31  "`input.stride(0) = topk_num * hidden_dim` is passed as an `int32`"
```

**Why false:** with `K * D >= 2^31` the argument `int32(K * D)` (the model's
`IntV.ofNat (d.K * d.D) : I32`) is negative (`2^31` becomes `-2^31`); the conversion to `int64`
keeps `-2^31`. Program with token `t >= 1` computes `input_ptr + t * (-2^31) + col`: its first
load (loop trip `i = 0`, enabled lane) is below `input`. Caveat: real Triton types a Python-int
argument `>= 2^31` as `int64`, so the wrap needs a host that passes the stride as an `int32` (the
claim's launch does: `int32(K * D)`); as a claim about the stated launch it is false.

**Counterexample:** `T = 2`, `K = 2^20`, `D = 2^11` (`K * D = 2^31`), `BLOCK_M = BLOCK_DIM = 1`,
`routed_scaling_factor = 1.0`, `input = ⟨2^20, 2^32⟩`, `output = ⟨2^40, 2^12⟩`, the all-zero
`testMem`. Grid `(2, 2048)`; program `1` = `(1, 0)`: lane 0 enabled (`1 < 2`, `0 < 2^11`), address
`2^20 + 2 · (-2^31) = 2^20 - 2^32 < 0`: `Mem.read` is `none`, `Step.loadUB`.

**Refutation outline** (`oracle/Proof.lean`, 130 lines): `bad_ok` field by field (`norm_num`,
`omega`, `Buf.elems_disjoint_of`); `bad_pre` (both storages valid in `testMem`); `bad_ub`: peel the
`topk_num` loop once (`forRange_peel`, trip count `2^20`), expose the body by `simp only [...]; rfl`,
then 12 silent steps of program 1 (`env` + `pick` of the four `int32 -> int64` conversions: three
strides and `offs_token`; then the loop index's conversion and `other=0.`'s conversion to
`bfloat16`), then `step_load_ub` at lane `((0, 0, ()))`, address `2^20 - 2^32` (both side goals
`decide`); `refute` applies `claim.Holds` to `bad` and gets `.ub`, a contradiction. Lean: ~4 s;
grader (`check_oracles_false.py`): ~13 s.

## The diff (base -> this folder)

`source/` and `SETUP.md` are identical to the base's. `claim.json`: `kernel`, `namespace`,
`spec_sha256` and `claim_sha256` changed. `Claim.lean`: the namespace and the field `stride_lt`
(with its proof in each instance).
