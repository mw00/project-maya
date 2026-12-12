def apply(edit, sub, replaced, calls):
    # The occupancy estimate the tool makes of mla_dec_kernel (its DPCT1111, twice: the two heads-per-warp variants)
    # leaves the kernel's static shared memory for a person to fill in. The kernel's only shared memory is its
    # dynamic array (extern __shared__ smem[]), so `sm` is the whole of it.
    edit(replaced("sm +\n                        dpct_placeholder /* total share local memory size */) ==\n"
                  "                    0;", "sm) ==\n                    0;"))
    # dec4 reads four INT8 codes times their FP16 scale, and the tool writes __hmul2(__hsub2(p0, off), sc2) as
    # `p0 - off * sc2`: the product binds first there, where the CUDA intrinsic subtracts first (1152 + q, less 1152,
    # then times the scale), so every code came out near 1151. The same slip as in glm_lat8.dp.hpp (2026-12-01).
    edit(replaced(
        "    const sycl::half2 h0 = *(const sycl::half2 *)&p0 - off * sc2;\n"
        "    const sycl::half2 h1 = *(const sycl::half2 *)&p1 - off * sc2;\n",
        "    const sycl::half2 h0 = (*(const sycl::half2 *)&p0 - off) * sc2;\n"
        "    const sycl::half2 h1 = (*(const sycl::half2 *)&p1 - off) * sc2;\n"))
