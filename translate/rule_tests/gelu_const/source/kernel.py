import triton
import triton.language as tl


@triton.jit
def gelu_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    inner = 0.79788456 * x * (1 + 0.044715 * x * x)
    y = 0.5 * x * (1.0 + inner)
    z = 2 + x * x
    tl.store(y_ptr + offs, y + z, mask=m)
