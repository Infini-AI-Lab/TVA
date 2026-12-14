"""A kernel that does nothing, with the launch-level constructs of batch 2 in its signature (test_eval.py)."""
import triton
import triton.language as tl


@triton.jit
def noop2_kernel(x_ptr, y_ptr, n, scale, x_desc, FLAG: tl.constexpr, BETA: tl.constexpr, do):
    pass
