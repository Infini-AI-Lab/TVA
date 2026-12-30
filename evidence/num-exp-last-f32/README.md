# `tl.exp` at the last finite input, on `float32`

**Question.** `ExpF32` (`MathAcc` with room) says nothing at `x = 0x42b17217` (`88.72283172607422`): its
room condition `(1 + 2^-22 + 2^-23·x)·e^x ≤ maxVal` fails there, by `3.5·10^-6`. `ExpF32Overflow` starts at the
next float, `0x42b17218`. So no fact covered that one input. What does the H200 give?

**Method** (`run.py`). `tl.exp` (Triton's lowering: `mul.f32` by `log2 e`, then `ex2.approx.f32`; the PTX is
checked for both) at `0x42b17216`, `0x42b17217` and `0x42b17218`, each loaded from memory in `2^20` lanes (all
must agree). For `0x42b17217`, the result's relative error against `e^x` (60 digits, `mpmath`) next to
`ExpF32`'s relative bound `2^-22 + 2^-23·x`.

Run: `CUDA_VISIBLE_DEVICES=2 .venv/bin/python -I evidence/num-exp-last-f32/run.py` from TVA's root (seconds).

**Triton version.** 3.8.0 (torch 2.11.0+cu130). **GPU.** NVIDIA H200 NVL (sm_90), GPU 2. **Date.** 2026-12-29.

**Result** (`output.txt`).
- `0x42b17216` gives `0x7f7ffef6` (relative error `8.4·10^-7`, within `ExpF32`, whose room holds there).
- `0x42b17217` gives `0x7f7fff4f` in every lane: finite, relative error `3.16·10^-6`, within the bound
  `1.0815·10^-5`. This agrees with `num-special-f32` part E1 (the largest finite result of `tl.exp` is `0x7f7fff4f`).
- `0x42b17218` gives `+∞` (`ExpF32Overflow`).

**Conclusion.** The fact `Device.ExpF32Last` (`lean/TVA/Device/Sm90.lean`, in `Device.H200.Facts`): at
`0x42b17217` every result is finite and within `(2^-22 + 2^-23·x)·e^x` of `e^x`. It holds of the reference
platform (`Platform.ref.expF32Last`: `e^x ≤ 2^128·(1 − 1/300000)` there, so one rounding's float exists). Not
measured on the L40, so `Device.L40.Facts` does not have it.
