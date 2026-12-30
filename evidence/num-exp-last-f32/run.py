"""`tl.exp` on float32 at the largest input with a finite result, `0x42b17217` (README.md), and its two
neighbours, with Triton's default lowering (`mul.f32` by `log2 e`, then `ex2.approx.f32`). The inputs are
loaded from memory, so nothing folds; each is evaluated in 2^20 lanes (all must agree). Prints each input's
result pattern, and for `0x42b17217` the result's relative error against `e^x` (computed with 60 digits) next to
`ExpF32`'s relative bound `2^-22 + 2^-23·x`, and whether the result is finite."""
import struct
import torch, triton, triton.language as tl
from mpmath import mp, mpf, exp

@triton.jit
def k(x_ptr, o_ptr, n, B: tl.constexpr):
    offs = tl.program_id(0) * B + tl.arange(0, B)
    m = offs < n
    tl.store(o_ptr + offs, tl.exp(tl.load(x_ptr + offs, mask=m, other=0.0)), mask=m)

def f32(p):
    return struct.unpack(">f", struct.pack(">I", p))[0]

N = 1 << 20
print("torch", torch.__version__, "triton", triton.__version__, "gpu", torch.cuda.get_device_name())
asm = k.warmup(torch.float32, torch.float32, N, B=1024, grid=(1,))
ptx = asm.asm["ptx"]
print("ptx has ex2.approx.f32:", "ex2.approx.f32" in ptx, "| mul.f32:", "mul.f32" in ptx)
mp.dps = 60
for p in (0x42b17216, 0x42b17217, 0x42b17218):
    x = torch.full((N,), f32(p), dtype=torch.float32, device="cuda")
    o = torch.empty_like(x)
    k[(N // 1024,)](x, o, N, B=1024)
    pats = o.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    vals = sorted(set(pats.tolist()))
    line = f"x=0x{p:08x} ({f32(p)!r}): results {[hex(v) for v in vals]}"
    if len(vals) == 1 and vals[0] != 0x7f800000:
        r, xe = mpf(f32(vals[0])), mpf(f32(p))
        rel = abs(r - exp(xe)) / exp(xe)
        bound = mpf(2) ** -22 + mpf(2) ** -23 * xe
        line += f" finite; |r - e^x|/e^x = {mp.nstr(rel, 6)}, bound 2^-22 + 2^-23*x = {mp.nstr(bound, 6)}, within: {rel <= bound}"
    print(line)
