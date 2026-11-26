def apply(edit, sub, replaced, calls):
    # The occupancy estimate the tool makes of mla_dec_kernel (its DPCT1111, twice: the two heads-per-warp variants)
    # leaves the kernel's static shared memory for a person to fill in. The kernel's only shared memory is its
    # dynamic array (extern __shared__ smem[]), so `sm` is the whole of it.
    edit(replaced("sm +\n                        dpct_placeholder /* total share local memory size */) ==\n"
                  "                    0;", "sm) ==\n                    0;"))
