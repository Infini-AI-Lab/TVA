import triton
import triton.language as tl


@triton.jit
def k_shapes(x_ptr, y_ptr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    x = tl.load(x_ptr + rm[:, None] * BN + rn[None, :])
    t = tl.trans(x)
    p = tl.permute(x, (1, 0))
    v = tl.view(x, (BM * BN,))
    r = x.reshape(BN, BM)
    b = tl.broadcast_to(tl.sum(x, axis=1)[:, None], (BM, BN))
    j = tl.join(x, x)
    a, c = tl.split(j)
    tl.store(y_ptr + rn[:, None] * BM + rm[None, :], t + p + r)
    tl.store(y_ptr + tl.arange(0, BM * BN), v)
    tl.store(y_ptr + rm[:, None] * BN + rn[None, :], b + a + c)
