import triton
import triton.language as tl


@triton.jit
def cmp64(x_ptr, y_ptr, base, BLOCK: tl.constexpr):
    offs = base + tl.arange(0, BLOCK)
    m = (offs >= 0) & (offs < 100)
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    tl.store(y_ptr + offs, x, mask=m)
