import triton
import triton.language as tl

HALF = tl.constexpr(32)


@triton.jit
def k_scalar_atomic(cnt_ptr, x_ptr, n, B: tl.constexpr):
    # scalar atomics (one lane): add with a returned old value, max unused, masked add
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0)
    old = tl.atomic_add(cnt_ptr, 1)
    tl.atomic_max(cnt_ptr + 1, old)
    tl.atomic_add(cnt_ptr + 2, n, mask=n > 0)
    tl.store(x_ptr + offs, x + old.to(tl.float32), mask=offs < n)


@triton.jit
def k_int_cumsum(x_ptr, y_ptr, z_ptr, B: tl.constexpr):
    # integer prefix sums: int8 widened to int32 (`_pick_sum_dtype`), int32 kept, dtype= given
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, tl.cumsum(x, axis=0))
    y = tl.load(y_ptr + offs)
    tl.store(y_ptr + offs, tl.cumsum(y, 0, reverse=True))
    tl.store(z_ptr + offs, tl.sum(x, axis=0, dtype=tl.int64) + tl.cumsum(x, axis=0, dtype=tl.int64))


@triton.jit
def k_constexpr_fns(x_ptr, N: tl.constexpr, B: tl.constexpr):
    # triton.cdiv / next_power_of_2 at compile time, a tl.constexpr global, tl.interleave (standard.py, `core.join`)
    NB: tl.constexpr = triton.cdiv(N, B)
    P: tl.constexpr = triton.next_power_of_2(NB)
    offs = tl.arange(0, P)
    a = tl.load(x_ptr + offs) * HALF
    b = tl.load(x_ptr + P + offs)
    tl.store(x_ptr + tl.arange(0, 2 * P), tl.interleave(a, b))


@triton.jit
def k_scalar_fcmp(x_ptr, y_ptr, t, B: tl.constexpr):
    # scalar float comparisons (ordered; false on NaN)
    offs = tl.arange(0, B)
    v = tl.load(x_ptr)
    w = tl.load(y_ptr)
    if v < t:
        tl.store(x_ptr + offs, tl.zeros([B], tl.float32))
    if v <= w:
        tl.store(y_ptr + offs, tl.zeros([B], tl.float32))


@triton.jit
def _gate(x, FLAG: tl.constexpr):
    if FLAG:
        return x * 2.0
    y = tl.log(1.0 + tl.exp(x))
    return -y


@triton.jit
def k_early_return(x_ptr, B: tl.constexpr, N: tl.constexpr):
    # a helper's early return under a compile-time condition: Triton still emits the code after it, in unreachable
    # blocks (no events); the translation has only the path taken
    offs = tl.arange(0, B)
    for i in tl.static_range(N):
        x = tl.load(x_ptr + offs + i * B)
        tl.store(x_ptr + offs + i * B, _gate(x, True))


@triton.jit
def k_mul_across_load(x_ptr, y_ptr, w, B: tl.constexpr):
    # a product computed before a load and added after it: TTIR keeps the `mulf` before the load, the translation
    # contracts it into the addition (`tl.mul_add`; LLVM's contraction), its place kept in the trace
    offs = tl.arange(0, B)
    t = tl.load(x_ptr + offs) * w
    prev = tl.load(y_ptr + offs)
    tl.store(y_ptr + offs, prev + t)


@triton.jit
def k_dot_precision(a_ptr, c_ptr, T: tl.constexpr):
    # input precision: allow_tf32 by truthiness (0 is "ieee"), an explicit string
    o = tl.arange(0, 32)
    a = tl.load(a_ptr + o[:, None] * 32 + o[None, :])
    c = tl.dot(a, a, allow_tf32=T)
    d = tl.dot(a, a, input_precision="tf32x3")
    tl.store(c_ptr + o[:, None] * 32 + o[None, :], c + d)


@triton.jit
def k_where_widen(x_ptr, out_ptr, n):
    # a store's widening of a `where` with a literal: Triton's canonicaliser hoists the widening out of the select
    v = tl.load(x_ptr)
    tl.store(out_ptr, tl.where(v != 0, n, 0))


@triton.jit
def k_more_ops(x_ptr, y_ptr, i_ptr, flag_ptr, n, B: tl.constexpr):
    # tl.math.div_rn (IEEE quotient), integer abs (wraps), bitwise atomics, a masked scalar store, tl.sort
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + offs)
    y = tl.load(y_ptr + offs)
    tl.store(y_ptr + offs, tl.math.div_rn(x, y))
    v = tl.load(i_ptr + offs)
    tl.store(i_ptr + offs, tl.abs(v))
    tl.atomic_or(flag_ptr + offs, v)
    tl.atomic_and(flag_ptr + offs, 7)
    old = tl.atomic_xor(flag_ptr, 1)
    tl.store(i_ptr + B, old + 1, mask=n > 0)
    tl.store(x_ptr + offs, tl.sort(x, descending=True))


@triton.jit
def k_trip_loops(a_ptr, b_ptr, bias_ptr, c_ptr, K: tl.constexpr, J: tl.constexpr):
    # loops with constant bounds: one iteration is inlined (the dot's zero accumulator then lets Triton fold the
    # later `+ bias` into the dot), none is removed; two or more stay loops
    o = tl.arange(0, 32)
    acc = tl.zeros([32, 32], tl.float32)
    for k in range(0, K, 32):
        a = tl.load(a_ptr + o[:, None] * K + (k + o)[None, :])
        b = tl.load(b_ptr + (k + o)[:, None] * 32 + o[None, :])
        acc = tl.dot(a, b, acc)
    for j in range(0, J, 32):
        tl.store(c_ptr + j + o, tl.zeros([32], tl.float32))
    bias = tl.load(bias_ptr + o[:, None] * 32 + o[None, :])
    tl.store(c_ptr + o[:, None] * 32 + o[None, :], acc + bias)


@triton.jit
def k_ann_twice(c_ptr, out_ptr, x_ptr):
    # an annotated assignment runs its right-hand side twice (visit_AnnAssign, then visit_Assign): two atomics, the
    # second's result bound; a pure right-hand side is computed twice as well
    old: tl.int32 = tl.atomic_add(c_ptr, 1)
    y: tl.float32 = tl.load(x_ptr) * 2.0
    tl.store(out_ptr, old)
    tl.store(x_ptr, y)


@triton.jit
def k_load_bcast(x_ptr, out_ptr, n, B: tl.constexpr):
    # a load through a row of pointers with a full-tile mask: the pointers broadcast to the mask's shape
    r = tl.arange(0, B)
    v = tl.load(x_ptr + r[None, :], mask=(r[:, None] < n) & (r[None, :] < n), other=0.0)
    tl.store(out_ptr + r[:, None] * B + r[None, :], v)


@triton.jit
def _hyg_helper(v):
    a = v * 2
    return a + 1


@triton.jit
def k_hygiene(x_ptr):
    # binder hygiene: a swap reads the old values; a helper's local `a` must not capture the kernel's `a`; two calls'
    # locals must not capture each other's pending results
    a = tl.load(x_ptr)
    b = tl.load(x_ptr + 1)
    a, b = b, a
    c = _hyg_helper(a + 3)
    tl.store(x_ptr, c - a)
    tl.store(x_ptr + 1, _hyg_helper(b) - _hyg_helper(b + 1))


@triton.jit
def k_ptr_cast(src_ptr, dst_ptr, B: tl.constexpr):
    # pointer-to-pointer casts (tt.bitcast): the same address read as another dtype
    s64 = src_ptr.to(tl.pointer_type(tl.uint64))
    offs = tl.arange(0, B)
    d64 = (dst_ptr + offs).to(tl.pointer_type(tl.uint64))
    tl.store(d64, tl.load(s64 + offs))


@triton.jit
def k_log2_sqrt_rn(x_ptr, B: tl.constexpr):
    # standard._log2 / _is_power_of_two run at compile time; sqrt_rn is the IEEE square root
    LOG: tl.constexpr = tl.standard._log2(B)
    tl.static_assert(tl.standard._is_power_of_two(B))
    offs = tl.arange(0, B)
    x = tl.load(x_ptr + offs)
    tl.store(x_ptr + offs, tl.sqrt_rn(x) + LOG)


@triton.jit
def k_rand_scalar(x_ptr, seed, t):
    # tl.rand / tl.randint at a scalar offset (a rank-0 tensor in the library)
    u = tl.rand(seed, t)
    r = tl.randint(seed, t + 1)
    tl.store(x_ptr, u + r.to(tl.float32))
