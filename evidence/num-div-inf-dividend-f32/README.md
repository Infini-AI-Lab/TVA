# `±∞ / y` on `float32` (the fact `DivF32InfDividend`)

**Question.** `DivFull` (`|x/y| ≤ 2^126`) needs a finite dividend and `DivF32InfDivisor` an infinite divisor: no
fact says what `/` gives for an infinite dividend. A kernel meets it whenever it divides a masked `-inf` lane (the
`other` of a max-reduction) by a scale, as SGLang's wide-row softmax partials kernel divides by the temperature.
What does the H200 give?

**Method** (`run.py`), exhaustive over the divisor: `x / y` with Triton's default `/` on `float32`
(`div.full.f32`; the kernel's PTX has `div.full.f32` and no other division) for `x = -∞` and `x = +∞`, the
dividend loaded from memory so nothing folds, and `y` every one of the `2^32` `float32` patterns; the pairs with a
finite nonzero `y` are compared with IEEE division (`-∞ / y = -∞` for `y > 0`, `+∞` for `y < 0`; `+∞ / y` the
opposite), subnormal divisors and `|y| > 2^126` included.

Run: `CUDA_VISIBLE_DEVICES=0 .venv/bin/python -I evidence/num-div-inf-dividend-f32/run.py` from TVA's root (a few
minutes).

**Triton version.** 3.8.0 (torch 2.11.0+cu130). **GPU.** NVIDIA H200 NVL (sm_90), GPU 5. **Date.** 2026-12-29.

**Result** (`output.txt`). `8556380156` pairs checked (both dividends, every finite nonzero divisor), `0` differ
from IEEE division.

**Conclusion.** On `float32`, `±∞ / y` for a finite nonzero `y` is the infinity of sign `sign x xor sign y`, as
IEEE division gives it: the fact `Device.DivF32InfDividend` (`lean/TVA/Device/Sm90.lean`), a field of
`Device.H200.Facts`, proved of the reference platform (`Platform.ref.divF32InfDividend`). Not measured on the L40:
`Device.L40.Facts` does not have it until this run is repeated there. Divisors `±0` and infinities are not part of
the fact (`DivF32InfDivisor` covers an infinite divisor).
