# Setup of `seeded_dropout_f32`

Triton 3.8.0 tutorial 04, "Low-Memory Dropout" (`python/tutorials/04-low-memory-dropout.py`), kernel
`_seeded_dropout` and its host `seeded_dropout`.

## The source

`source/04-low-memory-dropout.py` is the tutorial file, unchanged: the `@triton.jit` kernel
`_seeded_dropout` (lines 110–131), the host `seeded_dropout` (lines 134–140) and the file's
demonstration of it (lines 143–155). The file also holds the baseline kernel `_dropout` (lines
44–63), its host `dropout` (lines 66–72) and its demonstration (lines 76–86), which read a keep mask from memory;
they are not part of this setup. The kernel has no `@triton.autotune` and no `@triton.heuristics`.

## The config

Launched directly: `seeded_dropout(x, p, seed)` allocates `output = torch.empty_like(x)` (it asserts
`x` contiguous) and launches `_seeded_dropout[grid](x, output, n_elements, p, seed,
BLOCK_SIZE=1024)` on the grid `(cdiv(n_elements, 1024),)`, with `n_elements = x.numel()`, the
Python `float` `p` and the Python `int` `seed` as runtime scalars, and no launch option (Triton's
defaults: `num_warps = 4`, `num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).
`tl.rand` uses its default 10 Philox rounds.

## The launches

The claim covers every launch the file makes through `seeded_dropout`, and every host launch
with the sizes, probabilities and seeds below:
- the file (lines 143–147): `x = torch.randn(10)` (`float32`), `p = 0.5`, the seed `123` twice
  (the same output both times) and the seed `512`; the spec lists them as the instances
  `setup_seed123` and `setup_seed512` (`inst_setup_seed123_ok`, `inst_setup_seed512_ok` in `Claim.lean`);
- `x` any contiguous `float32` vector of `n` elements, `0 ≤ n < 2^31` (`n_int32`), any values; `output` fresh;
- `p` any Python `float`; the guarantees (`dropped`, `kept`) are claimed for the `float32` of `p` in
  `[0, 1]` (a dropout probability; `0`, `-0.0` and `1` included) and say nothing about the output
  values for other `p`;
- `seed` any Python `int` Triton passes as an `int32` or `int64`, `-2^63 ≤ seed < 2^63`
  (`seed_pyint`); seeds in `[2^63, 2^64)`, which Triton passes as a `uint64`, are not covered;
- `BLOCK_SIZE = 1024`; the claim also covers direct launches with any power-of-two `BLOCK_SIZE` up
  to `2^20` (`blocks`).

## The GPU test

`tva-spec test spec.tvs` launches the kernel on the spec's instances (both are tested) and checks the
`dropped` clause and the frame (every byte outside `output` unchanged, sentinel-guarded); `kept` is an
existential over a `float32` and is not tested.
