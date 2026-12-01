def apply(edit, sub, replaced, calls):
    # The tool writes __hmul2(__hsub2(lo, bias), d) as `lo - bias * d`: the product binds first there, where the CUDA
    # intrinsic subtracts first (the code's half is 1152 + q: less 1152, then times the scale). So every latent the
    # batched kernels read came out near 1151 instead of q * d, and the first prompt through the batched path on this
    # port attended to those (2026-12-01). sycl/tests/glm_lat8_test.dp.cpp holds every code against every scale.
    edit(replaced(
        "    const sycl::half2 a = *(const sycl::half2 *)&lo - bias * d;\n"
        "    const sycl::half2 b = *(const sycl::half2 *)&hi - bias * d;\n",
        "    const sycl::half2 a = (*(const sycl::half2 *)&lo - bias) * d;\n"
        "    const sycl::half2 b = (*(const sycl::half2 *)&hi - bias) * d;\n"))
