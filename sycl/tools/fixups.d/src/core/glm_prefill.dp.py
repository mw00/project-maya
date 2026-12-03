import re


def spread(text):
    # The tool wraps a call as it likes between runs: whitespace that comes or goes around a parenthesis, a comma or
    # the like does not make another call, and two words the text keeps apart stay apart (long long).
    parts = re.findall(r"[^\W\s]+|\s+|.", text)
    out = []
    for k, part in enumerate(parts):
        if part.isspace():
            if parts[k - 1].isidentifier() and parts[k + 1].isidentifier():
                out.append(r"\s+")
            continue
        if k:
            out.append(r"\s*")
        out.append(re.escape(part))
        if k + 1 < len(parts):
            out.append(r"\s*")
    return re.compile("".join(out))


def either(port, *forms):
    # What the tool writes of one call: forms, the first of them the migrated call, a later one the call left as it
    # was under a DPCT1020 note, where the tool takes the code around it for device code. The port's call is one for
    # all of them.
    done = spread(port)

    def rule(s):
        if done.search(s):
            return s
        for form in forms:
            m = form.search(s)
            if m:
                return s[:m.start()] + port + s[m.end():]
        raise SystemExit(f"fixups: neither what the tool writes of {port.strip().splitlines()[-1]} nor the port's call "
                         "is in the twin: the rule is stale")
    return rule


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
    # No rule for MAYA_GLM_PREFILL_MIN_CHUNKS: maya's default, one chunk a prompt, stays. The port's was 4 for a day,
    # kept for the prompt's experts on MMQ alone (two B60s with an MI50 beside each, 134 tokens/s against 105 to 116 at
    # 8K). Beside the FP16/BLAS path below the chunks cost: a chunk of 2048 rows sends fewer experts over BLAS's
    # threshold and more through MMQ, and two B60s read the prompt of 8K tokens at 119 to 125 tokens/s in four chunks
    # against 134 to 137 in one (three interleaved pairs), two chunks giving nothing over one (126 to 127 against 127
    # to 130; with the helpers 141 against 141). Measured on the PC of G007, 2026-12-02, maya.py --bench.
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
    # The tool writes each in either of two forms: migrated to dpct::blas::gemm_batch, or, since maya's 0c3538a1 set
    # it in a block after an #if (maya's own BF16 route above it), left as it was under a DPCT1020 note.
    edit(either(
        "                blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved((S->blas)->get_queue(),\n"
        "                                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.kv_lora, tn, "
        "g.qk_nope, one, S->w32,\n"
        "                                g.qk_nope, (long long) g.kv_lora * g.qk_nope, B.q, g.n_head * g.qk_nope, "
        "g.qk_nope, zero, B.q_abs,\n"
        "                                g.n_head * g.kv_lora, g.kv_lora, g.n_head)),\n"
        "                        \"q_abs\");",
        spread("blas_ck(DPCT_CHECK_ERROR(dpct::blas::gemm_batch(S->blas, oneapi::mkl::transpose::trans, "
               "oneapi::mkl::transpose::nontrans, g.kv_lora, tn, g.qk_nope, &one, S->w32, dpct::library_data_t::real_float, "
               "g.qk_nope, (long long)g.kv_lora * g.qk_nope, B.q, dpct::library_data_t::real_float, g.n_head * g.qk_nope, "
               "g.qk_nope, &zero, B.q_abs, dpct::library_data_t::real_float, g.n_head * g.kv_lora, g.kv_lora, g.n_head, "
               "dpct::library_data_t::real_float)), \"q_abs\");"),
        spread("blas_ck(cublasSgemmStridedBatched(S->blas, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, "
               "g.kv_lora, tn, g.qk_nope, &one, S->w32, g.qk_nope, (long long)g.kv_lora * g.qk_nope, B.q, "
               "g.n_head * g.qk_nope, g.qk_nope, &zero, B.q_abs, g.n_head * g.kv_lora, g.kv_lora, g.n_head), \"q_abs\");")))
    edit(either(
        "                blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved((S->blas)->get_queue(),\n"
        "                                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.v_head, tn, "
        "g.kv_lora, one, S->w32,\n"
        "                                g.kv_lora, (long long) g.v_head * g.kv_lora, B.ctx, g.n_head * g.kv_lora, "
        "g.kv_lora, zero, B.attn,\n"
        "                                g.n_head * g.v_head, g.v_head, g.n_head)),\n"
        "                        \"mla out\");",
        spread("blas_ck(DPCT_CHECK_ERROR(dpct::blas::gemm_batch(S->blas, oneapi::mkl::transpose::trans, "
               "oneapi::mkl::transpose::nontrans, g.v_head, tn, g.kv_lora, &one, S->w32, dpct::library_data_t::real_float, "
               "g.kv_lora, (long long)g.v_head * g.kv_lora, B.ctx, dpct::library_data_t::real_float, g.n_head * g.kv_lora, "
               "g.kv_lora, &zero, B.attn, dpct::library_data_t::real_float, g.n_head * g.v_head, g.v_head, g.n_head, "
               "dpct::library_data_t::real_float)), \"mla out\");"),
        spread("blas_ck(cublasSgemmStridedBatched(S->blas, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, "
               "g.v_head, tn, g.kv_lora, &one, S->w32, g.kv_lora, (long long)g.v_head * g.kv_lora, B.ctx, "
               "g.n_head * g.kv_lora, g.kv_lora, &zero, B.attn, g.n_head * g.v_head, g.v_head, g.n_head), \"mla out\");")))
    # Maya's opt-in route MAYA_GLM_PREFILL_BF16_TC (its 0c3538a1): the same two products from BF16 matrices to an F32
    # product, cublasGemmStridedBatchedEx. The tool leaves both as they were, and the product interleaves the heads the
    # same way: the port's batch again, in mixed precision (maya::gpuport::gemm_batch_interleaved_bf16).
    edit(either(
        "                    blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved_bf16((S->blas)->get_queue(),\n"
        "                            oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.kv_lora, tn, g.qk_nope, one, Ly.k_b,\n"
        "                            g.qk_nope, (long long) g.kv_lora * g.qk_nope, hp_q, g.qk_nope, (long long) tn * g.qk_nope, zero, B.q_abs,\n"
        "                            g.n_head * g.kv_lora, g.kv_lora, g.n_head)),\n"
        "                            \"q_abs bf16\");",
        spread("blas_ck(cublasGemmStridedBatchedEx(S->blas, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, "
               "g.kv_lora, tn, g.qk_nope, &one, Ly.k_b, dpct::library_data_t::real_bfloat16, g.qk_nope, "
               "(long long)g.kv_lora * g.qk_nope, hp_q, dpct::library_data_t::real_bfloat16, g.qk_nope, "
               "(long long)tn * g.qk_nope, &zero, B.q_abs, dpct::library_data_t::real_float, g.n_head * g.kv_lora, g.kv_lora, "
               "g.n_head, dpct::compute_type::f32, 99), \"q_abs bf16\");")))
    edit(either(
        "                    blas_ck(DPCT_CHECK_ERROR(maya::gpuport::gemm_batch_interleaved_bf16((S->blas)->get_queue(),\n"
        "                            oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, g.v_head, tn, g.kv_lora, one, Ly.v_b,\n"
        "                            g.kv_lora, (long long) g.v_head * g.kv_lora, hp_c, g.kv_lora, (long long) tn * g.kv_lora, zero, B.attn,\n"
        "                            g.n_head * g.v_head, g.v_head, g.n_head)),\n"
        "                            \"mla out bf16\");",
        spread("blas_ck(cublasGemmStridedBatchedEx(S->blas, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, "
               "g.v_head, tn, g.kv_lora, &one, Ly.v_b, dpct::library_data_t::real_bfloat16, g.kv_lora, "
               "(long long)g.v_head * g.kv_lora, hp_c, dpct::library_data_t::real_bfloat16, g.kv_lora, "
               "(long long)tn * g.kv_lora, &zero, B.attn, dpct::library_data_t::real_float, g.n_head * g.v_head, g.v_head, "
               "g.n_head, dpct::compute_type::f32, 99), \"mla out bf16\");")))
