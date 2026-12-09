/-- A kernel that does nothing: the spec below is about its constructs, not about a kernel. -/
def noop_kernel (x_ptr y_ptr : Ptr .f32) (n : I32) : Kernel where
  body _ := pure ()
