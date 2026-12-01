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
    # A prompt layer's two attention products are a cublasSgemmStridedBatched over the heads whose B and C matrices
    # interleave (head h's rows inside one row of the buffer). oneMKL's strided batch refuses a stride shorter than a
    # matrix's span: it answered "Illegal value supplied for parameter stride_c" and computed nothing, for every
    # prompt of more than one token (2026-12-01, the batched prompt path's first prompt; one token hides it). The
    # port's gemm_batch_interleaved is the batch as one GEMM a head (sycl/include/maya/sycl_blas.hpp).
    edit(replaced(
        "                blas_ck(DPCT_CHECK_ERROR(dpct::blas::gemm_batch(S->blas, oneapi::mkl::transpose::trans, "
        "oneapi::mkl::transpose::nontrans, g.kv_lora, tn, g.qk_nope, &one, S->w32, dpct::library_data_t::real_float, "
        "g.qk_nope, (long long)g.kv_lora * g.qk_nope, B.q, dpct::library_data_t::real_float, g.n_head * g.qk_nope, "
        "g.qk_nope, &zero, B.q_abs, dpct::library_data_t::real_float, g.n_head * g.kv_lora, g.kv_lora, g.n_head, "
        "dpct::library_data_t::real_float)),\n"
        "                        \"q_abs\");",
        "                blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved((S->blas)->get_queue(),\n"
        "                                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.kv_lora, tn, "
        "g.qk_nope, one, S->w32,\n"
        "                                g.qk_nope, (long long) g.kv_lora * g.qk_nope, B.q, g.n_head * g.qk_nope, "
        "g.qk_nope, zero, B.q_abs,\n"
        "                                g.n_head * g.kv_lora, g.kv_lora, g.n_head)),\n"
        "                        \"q_abs\");"))
    edit(replaced(
        "                blas_ck(DPCT_CHECK_ERROR(dpct::blas::gemm_batch(S->blas, oneapi::mkl::transpose::trans, "
        "oneapi::mkl::transpose::nontrans, g.v_head, tn, g.kv_lora, &one, S->w32, dpct::library_data_t::real_float, "
        "g.kv_lora, (long long)g.v_head * g.kv_lora, B.ctx, dpct::library_data_t::real_float, g.n_head * g.kv_lora, "
        "g.kv_lora, &zero, B.attn, dpct::library_data_t::real_float, g.n_head * g.v_head, g.v_head, g.n_head, "
        "dpct::library_data_t::real_float)),\n"
        "                        \"mla out\");",
        "                blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved((S->blas)->get_queue(),\n"
        "                                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.v_head, tn, "
        "g.kv_lora, one, S->w32,\n"
        "                                g.kv_lora, (long long) g.v_head * g.kv_lora, B.ctx, g.n_head * g.kv_lora, "
        "g.kv_lora, zero, B.attn,\n"
        "                                g.n_head * g.v_head, g.v_head, g.n_head)),\n"
        "                        \"mla out\");"))
