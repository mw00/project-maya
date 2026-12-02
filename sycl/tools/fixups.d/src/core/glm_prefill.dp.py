MIN_CHUNKS_DEFAULT = (
    "        const maya::core::PrefillMinChunks s =\n"
    "            maya::core::prefill_min_chunks_parse(getenv(\"MAYA_GLM_PREFILL_MIN_CHUNKS\"));\n"
    "        if (s.n > 1)\n"
    "            std::fprintf(stderr, \"glm prefill: on a split a prompt-path call is cut into %d chunks at least, none under \"\n"
    "                                 \"%d tokens (MAYA_GLM_PREFILL_MIN_CHUNKS), so the parts pipeline it\\n\", s.n, s.min_tokens);\n",
    "        // the port's default on a split is 4 (MIN_CHUNKS_DEFAULT, sycl/tools/fixups.d), as if the setting were 4\n"
    "        const char* v = getenv(\"MAYA_GLM_PREFILL_MIN_CHUNKS\");\n"
    "        const maya::core::PrefillMinChunks s = maya::core::prefill_min_chunks_parse(v != nullptr ? v : \"4\");\n"
    "        if (s.n > 1)\n"
    "            std::fprintf(stderr, \"glm prefill: on a split a prompt-path call is cut into %d chunks at least, none under \"\n"
    "                                 \"%d tokens (MAYA_GLM_PREFILL_MIN_CHUNKS is %s), so the parts pipeline it\\n\", s.n,\n"
    "                         s.min_tokens, v != nullptr && v[0] != '\\0' ? v : \"unset: the port's default, 4\");\n")
BLAS_DEFAULT = (
    "            static int blas_dev[16] = {};   // rows + 1 per device, 0: not looked at yet\n"
    "            int dev = 0;\n"
    "            dev = dpct::get_current_device_id();\n"
    "            if (dev < 0 || dev >= 16) dev = 0;\n"
    "            if (blas_dev[dev] == 0) {\n"
    "                int major = 0, minor = 0;\n"
    "                major = dpct::get_device(dev).get_major_version();\n"
    "                minor = dpct::get_device(dev).get_minor_version();\n"
    "                blas_dev[dev] = (major == 7 && minor == 0 ? 128 : 0) + 1;\n"
    "            }\n"
    "            return blas_dev[dev] - 1;\n",
    "            // the port's default is 128 rows (BLAS_DEFAULT, sycl/tools/fixups.d), as maya's on a 7.0 device\n"
    "            static const int port_rows = [] {\n"
    "                std::fprintf(stderr, \"glm prefill: the FP16 expert path is on, the port's default: experts routed by \"\n"
    "                                     \"128 rows of a chunk at least go through FP16 and BLAS, the rest on MMQ \"\n"
    "                                     \"(MAYA_GLM_PREFILL_BLAS unset; 0 is MMQ only)\\n\");\n"
    "                return 128;\n"
    "            }();\n"
    "            return port_rows;\n")


def apply(edit, sub, replaced, calls):
    # The prompt on a split, as maya reads it, is one chunk at a time and the parts run one after the other, so each
    # card is idle for half of it: two B60s read a prompt about as fast as one. maya's own switch for it,
    # MAYA_GLM_PREFILL_MIN_CHUNKS, is off by default (one chunk); with 4 chunks the parts pipeline the prompt. Measured
    # on the PC of G007 (2026-12-02, two B60s with an MI50 beside each, maya.py --bench, one row each): the prompt of 8K
    # tokens 134 tokens/s against 105 to 116 (61 s of wall against 70.6), of 2K tokens as before; the decode the same.
    # So the port's default on a split is 4, as if the setting were 4; the environment's word is still maya's.
    edit(replaced(*MIN_CHUNKS_DEFAULT))
    # Maya's FP16 expert path for a prompt (MAYA_GLM_PREFILL_BLAS): an expert that many rows of a chunk route to is
    # dequantized to FP16 once and multiplied by BLAS; the rest stay on MMQ. Maya's default is 128 rows on a device of
    # compute capability 7.0 and MMQ only elsewhere, so the port never took it. Measured on the PC of G007 (2026-12-02,
    # maya.py --bench, one row each): one B60 on PCIe x8 reads the prompt of 8K tokens at 158 tokens/s against 120 and
    # of 2K at 94 against 90; two B60s with an MI50 beside each 143 against 105 to 116 and 97 against 90 to 92, the x8
    # card's part of an 8K prompt in 21 s instead of 33; the x4 card's part little faster, its copies the limit there.
    # So the port's default is 128 rows when the setting is unset; the environment's word is still maya's.
    edit(replaced(*BLAS_DEFAULT))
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
