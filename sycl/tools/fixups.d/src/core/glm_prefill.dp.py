def apply(edit, sub, replaced, calls):
    # The cuBLAS warm-up's scratch is maya's void* buffers (wa, wb, wc), and the oneMKL call the tool made of
    # cublasSgemm has no overload for them. The tool library's gemm() is the call, as it is for the warm-up's second
    # one right below it; its type is the float cublasSgemm is.
    edit(replaced(
        "DPCT_CHECK_ERROR(oneapi::mkl::blas::column_major::gemm(\n"
        "                    (S->blas)->get_queue(), oneapi::mkl::transpose::nontrans,\n"
        "                    oneapi::mkl::transpose::nontrans, 16, 16, 16, one, wa, 16,\n"
        "                    wb, 16, zero, wc, 16))",
        "DPCT_CHECK_ERROR(dpct::blas::gemm(\n"
        "                S->blas, oneapi::mkl::transpose::nontrans,\n"
        "                oneapi::mkl::transpose::nontrans, 16, 16, 16, &one, wa,\n"
        "                dpct::library_data_t::real_float, 16, wb,\n"
        "                dpct::library_data_t::real_float, 16, &zero, wc,\n"
        "                dpct::library_data_t::real_float, 16, dpct::library_data_t::real_float))"))
