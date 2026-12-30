"""`±inf / y` on float32 with Triton's default `/` (`div.full.f32`), for every float32 pattern `y` (README.md).
The dividend is loaded from memory (one element past the divisors), so nothing folds. Prints how many
(dividend, divisor) pairs with a finite nonzero divisor were checked and every mismatch against IEEE division:
`-inf / y` is `-inf` for `y > 0` and `+inf` for `y < 0`, and `+inf / y` the opposite."""
import torch, triton, triton.language as tl
@triton.jit
def k(t_ptr, o1, o2, n, B: tl.constexpr):
    offs = tl.program_id(0) * B + tl.arange(0, B)
    m = offs < n
    t = tl.load(t_ptr + offs, mask=m, other=1.0)
    x = tl.load(t_ptr + offs * 0 + n, mask=m, other=0.0)  # x = -inf (stored at index n)
    tl.store(o1 + offs, x / t, mask=m)
    tl.store(o2 + offs, (-x) / t, mask=m)
CH = 1 << 26
bad = {}
cnt = 0
for start in range(0, 1 << 32, CH):
    pats = torch.arange(start, start + CH, dtype=torch.int64, device="cuda")
    pats = torch.where(pats >= 2**31, pats - 2**32, pats).to(torch.int32)
    t = torch.empty(CH + 1, dtype=torch.float32, device="cuda")
    t[:CH] = pats.view(torch.float32); t[CH] = float("-inf")
    o1 = torch.empty(CH, dtype=torch.float32, device="cuda"); o2 = torch.empty_like(o1)
    k[(CH // 1024,)](t, o1, o2, CH, B=1024)
    tv = t[:CH]
    fin = torch.isfinite(tv) & (tv != 0)
    pos = fin & (tv > 0); neg = fin & (tv < 0)
    for name, sel, want1 in (("t>0", pos, float("-inf")), ("t<0", neg, float("inf"))):
        for o, w in ((o1, want1), (o2, -want1)):
            wrong = sel & (o != w)
            if wrong.any():
                idx = wrong.nonzero()[:3, 0]
                bad.setdefault(name, []).extend([(tv[i].item(), o[i].item()) for i in idx])
            cnt += int(sel.sum())
print("torch", torch.__version__, "triton", triton.__version__, "gpu", torch.cuda.get_device_name())
print("checked", cnt, "(pairs)", "mismatches:", {k_: v[:6] for k_, v in bad.items()})
