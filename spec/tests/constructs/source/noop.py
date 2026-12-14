"""A kernel that does nothing: the spec in ../spec.tvs is about the meaning of its constructs, not about a kernel."""
import triton
import triton.language as tl


@triton.jit
def noop_kernel(x_ptr, y_ptr, n, eps, T, idx_ptr, S, W):
    pass
