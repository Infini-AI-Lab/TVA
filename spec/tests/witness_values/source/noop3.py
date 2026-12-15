"""A kernel that does nothing: the spec in ../spec.tvs is about the instance proofs of its constructs, not about a kernel."""
import triton
import triton.language as tl


@triton.jit
def noop3_kernel(x_ptr, y_ptr, n, eps, T, tab_ptr, bias_ptr, S, W, NEG, SL: tl.constexpr):
    pass
