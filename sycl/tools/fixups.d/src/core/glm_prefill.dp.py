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


def volta_call(label):
    # One of maya's Volta calls as the tool leaves it: from the call to its label, with no semicolon in between (a
    # call's arguments hold none), so that no search runs on from an earlier call into this one's label. Not spread():
    # the first twenty tokens are the BF16 route's calls' too, and a form of spread() that fails there - which it did
    # on the BF16 call beside each of these - does not come back from it in a twin's time.
    return re.compile(r'blas_ck\(cublasGemmStridedBatchedEx\([^;]*?"' + re.escape(label) + r'"\);', re.S)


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

COPY_LANE = (
    # The anchor is the tool's own text for the wait, `cudaStreamWaitEvent(F->copy, S->ev_pfree[b], 0)` in glm_prefill.cu:
    # a unit rule runs first, on the raw output (fixups.py, 1), and the port's wait is pass 28's, written after it.
    # Anchored on the finished form (2026-12-04), the rule matched the committed twin and no clean run: stale at the
    # regeneration of 2026-12-05.  The prestage's buffer is two layers deep since 2026-12-10 (maya's nbuf there), so
    # the lane waits for the one buffer, its copies land in it and its mark is that buffer's landed event.  The tool
    # writes five of these pairs with other line breaks in a run of one unit and in a full one (COPY_LANE_WRAPPED in
    # apply): those are matched a token at a time.
    (
        "        (F->copy)->ext_oneapi_submit_barrier({*S->ev_pfree[b]});\n"
        "        dpct::sync_barrier(S->ev_pstart, F->copy);\n"
        "#pragma unroll\n"
        "        for (int j = 0; j < n; ++j) {\n",
        "        maya::gpuport::CopyLane* const clane = F->copy_lane();   // the card's copy engine, beside the kernels (maya/sycl_copy_lane.hpp)\n"
        "        if (clane) {   // the lane waits for the buffer itself; the copy stream stays out of the prestaging (maya/sycl_copy_lane.hpp)\n"
        "            clane->wait_for(*S->ev_pfree[b]);\n"
        "        } else {\n"
        "            maya::gpuport::stream_wait_event(F->copy, S->ev_pfree[b]);\n"
        "            dpct::sync_barrier(S->ev_pstart, F->copy);\n"
        "        }\n"
        "#pragma unroll\n"
        "        for (int j = 0; j < n; ++j) {\n"
    ),
    (
        "            F->copy->memcpy(pbuf + (size_t)j * P.stride,\n"
        "                            RC.slot((size_t)cand[(size_t)j].rs), Ly.blob);\n"
        "            if ((j + 1) % PrefillState::kPreEv == 0 || j + 1 == n)\n"
        "                dpct::sync_barrier(\n"
        "                    S->ev_pdone[(size_t)j / PrefillState::kPreEv], F->copy);\n"
        "            S->pre_e.push_back(cand[(size_t) j].e);\n"
        "        }\n"
        "        glmd::mmq_zero_gaps(pbuf, n, P.stride, Ly.blob, pbuf_bytes, F->copy);   // glm-dsa B15.2\n"
        "        dpct::sync_barrier(S->ev_pready[b], F->copy);\n"
        "        if (S->trace) {\n"
        "            dpct::sync_barrier(S->tr[(size_t)il].pre, F->copy);\n"
        "            S->tr[(size_t) il].pre_n = n;\n"
        "        }\n",
        "            if (clane)\n"
        "                clane->copy(pbuf + (size_t)j * P.stride,\n"
        "                            RC.slot((size_t)cand[(size_t)j].rs), Ly.blob);\n"
        "            else\n"
        "                F->copy->memcpy(pbuf + (size_t)j * P.stride,\n"
        "                                RC.slot((size_t)cand[(size_t)j].rs), Ly.blob);\n"
        "            if ((j + 1) % PrefillState::kPreEv == 0 || j + 1 == n) {\n"
        "                if (clane)   // the plan's poll asks a mark's state as it asked an event's\n"
        "                    *S->ev_pdone[(size_t) j / PrefillState::kPreEv] = clane->mark();\n"
        "                else\n"
        "                    dpct::sync_barrier(\n"
        "                        S->ev_pdone[(size_t)j / PrefillState::kPreEv], F->copy);\n"
        "            }\n"
        "            S->pre_e.push_back(cand[(size_t) j].e);\n"
        "        }\n"
        "        if (clane) {   // the compute stream waits for this mark where it runs the prestaged batches (sycl_copy_lane.hpp)\n"
        "            *S->ev_pready[b] = clane->mark();\n"
        "        } else {\n"
        "            glmd::mmq_zero_gaps(pbuf, n, P.stride, Ly.blob, pbuf_bytes, F->copy);   // glm-dsa B15.2\n"
        "            dpct::sync_barrier(S->ev_pready[b], F->copy);\n"
        "            if (S->trace) dpct::sync_barrier(S->tr[(size_t)il].pre, F->copy);\n"
        "        }\n"
        "        if (S->trace) S->tr[(size_t) il].pre_n = n;\n"
    ),
    (
        "        const int ev_base = (int) S->sn;\n"
        "        for (size_t gi = 0; gi < groups.size(); ++gi) {\n"
        "            const Group& gr = groups[gi];\n",
        "        const int ev_base = (int) S->sn;\n"
        "        maya::gpuport::CopyLane* const clane = F->copy_lane();   // the card's copy engine, beside the kernels (maya/sycl_copy_lane.hpp)\n"
        "        for (size_t gi = 0; gi < groups.size(); ++gi) {\n"
        "            const Group& gr = groups[gi];\n"
    ),
    (
        "            (F->copy)->ext_oneapi_submit_barrier({*S->ev_free[b]});\n",
        "            maya::gpuport::stream_wait_event(F->copy, S->ev_free[b]);\n"
        "            if (clane) clane->wait_for(*S->ev_free[b]);\n"
    ),
    (
        "                if (st.dev)\n"
        "                    F->copy->memcpy(gdst + (size_t)j * P.stride, src, Ly.blob);\n"
        "                else glmtier::h2d(F->tier.get(), il, gdst + (size_t) j * P.stride, src, Ly.blob, F->copy);   // glm-dsa B8.4\n"
        "                if (st.ram == nullptr) {   // its landing slot is free once this copy ran\n"
        "                    dpct::sync_barrier(S->ev_land[gidx[(size_t)dk - 1] % KL],\n"
        "                                       F->copy);\n",
        "                const bool on_lane = clane != nullptr && glmtier::h2d_plain(F->tier.get(), il, src);   // (a slot of the card's own is in no class)\n"
        "                if (on_lane)\n"
        "                    clane->copy(gdst + (size_t)j * P.stride, src, Ly.blob);\n"
        "                else if (st.dev)\n"
        "                    F->copy->memcpy(gdst + (size_t)j * P.stride, src, Ly.blob);\n"
        "                else glmtier::h2d(F->tier.get(), il, gdst + (size_t) j * P.stride, src, Ly.blob, F->copy);   // glm-dsa B8.4\n"
        "                if (st.ram == nullptr) {   // its landing slot is free once this copy ran\n"
        "                    if (on_lane) maya::gpuport::stream_wait_lane(*F->copy, *clane);\n"
        "                    dpct::sync_barrier(S->ev_land[gidx[(size_t)dk - 1] % KL],\n"
        "                                       F->copy);\n"
    ),
    (
        "            if (S->stages) S->stage_mark(F->copy);   // the copies are in\n",
        "            if (clane) maya::gpuport::stream_wait_lane(*F->copy, *clane);   // the stream's marks and the gap zeroing after the lane's copies\n"
        "            if (S->stages) S->stage_mark(F->copy);   // the copies are in\n"
    ),
    (
        "        std::fprintf(stderr, \"%s\", line);\n"
        "        S->pr_wall += std::max(0.0, wall);\n",
        "        std::fprintf(stderr, \"%s\", line);\n"
        "        if (F->copy_lane() != nullptr)   // (the copy engine's copies are not the copy stream's)\n"
        "            std::fprintf(stderr, \"glm prefill: CUDA%d chunk %d/%d: the copy engine took %u copies (%.2f GB), %u marks\\n\",\n"
        "                         dev_, S->chunk_i, S->chunk_n, F->copy_lane()->copies(),\n"
        "                         (double) F->copy_lane()->bytes_copied() / gb, F->copy_lane()->marks());\n"
        "        S->pr_wall += std::max(0.0, wall);\n"
    ),
    (
        "            if (rows_pre > 0) {\n"
        "                s->ext_oneapi_submit_barrier({*S->ev_pready[pb]});\n"
        "                run_any(S->pbuf + (size_t) pb * (S->pbuf_bytes / (size_t) nbuf()), (int) S->pre_e.size(), P.stride,\n"
        "                        M.bounds + b_pre, S->h_bounds + b_pre, rows_res);\n",
        "            if (rows_pre > 0) {\n"
        "                maya::gpuport::stream_wait_event(s, S->ev_pready[pb]);   // with the copy lane: its mark, the compute stream's own wait\n"
        "                if (F->lane) {   // the product's gaps are zeroed here then, behind that wait\n"
        "                    glmd::mmq_zero_gaps(S->pbuf + (size_t) pb * (S->pbuf_bytes / (size_t) nbuf()), (int) S->pre_e.size(), P.stride, Ly.blob, S->pbuf_bytes / (size_t) nbuf(), s);   // glm-dsa B15.2\n"
        "                    if (S->trace) dpct::sync_barrier(S->tr[(size_t) il].pre, s);\n"
        "                }\n"
        "                run_any(S->pbuf + (size_t) pb * (S->pbuf_bytes / (size_t) nbuf()), (int) S->pre_e.size(), P.stride,\n"
        "                        M.bounds + b_pre, S->h_bounds + b_pre, rows_res);\n"
    ),
    (
        "                float landed = 0.0f, pc = 0.0f, pt = 0.0f;\n"
        "                const bool pready_ok =\n"
        "                    S->ev_pready[pre_b]\n"
        "                        ->get_info<\n"
        "                            sycl::info::event::command_execution_status>() ==\n"
        "                    sycl::info::event_command_status::complete;\n"
        "                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */\n"
        "                if (!pready_ok)(void) 0;\n"
        "                if (pready_ok &&\n"
        "                    DPCT_CHECK_ERROR(landed =\n"
        "                                         (S->ev_pready[pre_b]\n"
        "                                              ->get_profiling_info<\n"
        "                                                  sycl::info::event_profiling::\n"
        "                                                      command_end>() -\n"
        "                                          S->ev_c0->get_profiling_info<\n"
        "                                              sycl::info::event_profiling::\n"
        "                                                  command_start>()) /\n"
        "                                         1000000.0f) == 0 &&\n"
        "                    DPCT_CHECK_ERROR(\n"
        "                        pc = (S->ev_c1->get_profiling_info<\n"
        "                                  sycl::info::event_profiling::command_end>() -\n"
        "                              S->ev_c0->get_profiling_info<\n"
        "                                  sycl::info::event_profiling::\n"
        "                                      command_start>()) /\n"
        "                             1000000.0f) == 0 &&\n"
        "                    DPCT_CHECK_ERROR(pt = (S->ev_pready[pre_b]\n"
        "                                               ->get_profiling_info<\n"
        "                                                   sycl::info::event_profiling::\n"
        "                                                       command_end>() -\n"
        "                                           S->ev_pstart->get_profiling_info<\n"
        "                                               sycl::info::event_profiling::\n"
        "                                                   command_start>()) /\n"
        "                                          1000000.0f) == 0) {\n",
        "                float landed = 0.0f, pc = 0.0f, pt = 0.0f;\n"
        "                // cudaEventElapsedTime does not wait; the profiling read does, until the event has completed. This reader\n"
        "                // runs behind the next layer's prestaging, so it stood there for those copies' whole span, then failed\n"
        "                if (maya::gpuport::elapsed_ms(*S->ev_c0, *S->ev_pready[pre_b], landed) &&\n"
        "                    maya::gpuport::elapsed_ms(*S->ev_c0, *S->ev_c1, pc) &&\n"
        "                    maya::gpuport::elapsed_ms(*S->ev_pstart, *S->ev_pready[pre_b], pt)) {\n"
    ),
    (
        "                        S->ms_disk += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();\n",
        "                        const double waited_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();\n"
        "                        S->ms_disk += waited_ms;\n"
        "                        S->ct_disk_ms += waited_ms;   // the chunk's line prints it: on the lane's marks the wait looks like the lane's own time\n"
    ))


# The FP16 expert path's activation (run_blas_q). Maya writes it in place as F32 rows at twice n_ff and packs the
# rows to FP16 in a call of their own: two launches of the seven an expert's call makes. The port's swiglu_rows_h16
# (the activation the Volta grouped-WMMA product takes, a route above this one) writes the FP16 rows themselves, where
# the packing call stood: a chunk's rows before its down product, as its packing was (with 2 n_ff == n_embd the gate/up
# rows are where the down product writes). The two write the same bits (a bench of the call on the x8 B60, 2026-12-04:
# the down product's bits are maya's at 128, 256, 512 and 1024 rows). A small cut: 4 us less a call at 128 rows, 8 at
# 256, 41 at 1024.
EXPERT_H16 = (
    (
        "            gb::swiglu_rows(G2, G2, nrows, nff, g.swiglu_exp, s, 2 * nff);\n"
        "            mmq::to_f16(Ly.d_type, blob + Ly.down_off, S->w16, wdn, s);\n",
        "            // the port: the activation is not written in place; the down loop writes its rows as FP16\n"
        "            mmq::to_f16(Ly.d_type, blob + Ly.down_off, S->w16, wdn, s);\n"
    ),
    (
        "                x3::rows_f16(G2 + (size_t) c0 * ldg, ldg, nullptr, n, nff, H16, s);\n",
        "                // the port: the activation's rows as FP16 themselves (no packing call)\n"
        "                gb::swiglu_rows_h16(G2 + (size_t) c0 * ldg, H16, n, nff, g.swiglu_exp, s, nff);\n"
    )
)


# The prompt path's staging ring: maya's is NG = 3 groups of GE = 4 slots, twelve experts in flight, and a group's
# slot is free again only after its kernels have run. On this stack the kernels run in one order behind the prestaged
# experts' kernels, so the copy lane ran out of slots ten milliseconds after each plan and every layer's staged
# experts waited for their own copies: after every plan the bus stood idle for the 79 ms the prestaged experts'
# kernels take, and a linear-attention layer ended 275 ms after its start whatever its attention cost (the next
# layer's prestaging, 870 MB on a PCIe 3.0 link at eight lanes, began only when its staged copies were done). The
# port's ring is 24 groups, 96 experts: a whole layer's staged experts (43 to 99) in flight at the plan, their copies
# in the prestaged kernels' window; the largest depth that keeps maya's landing ring whole (its ceiling is 96 slots,
# and maya holds it to at least NG * GE). The buffer is borrowed from the expert pool while a prompt runs: 596 MB
# against 74. Measured on the x8 B60 (2026-12-05, two 8K prompts, the second, the attention kernel, the copy lane
# and maya's BF16 route on): with three groups 15747 ms, with eight 15233, with 25 (the depth first tried) 14567;
# a linear-attention layer 275, 262 and 240 ms.
COPY_LANE_WRAPPED = frozenset((0, 1, 4, 7, 8))   # COPY_LANE's pairs the tool writes with other line breaks in a run of
# one unit and in a full one: the prestage's wait and copies, the staged groups' copies, its reader, its timing
RING_DEPTH = (
    "    static constexpr int NG = 3, GE = 4;\n",
    "    static constexpr int NG = 24, GE = 4;   // the port: a layer's staged experts in flight (fixups.d: RING_DEPTH)\n",
)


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
    edit(replaced(*RING_DEPTH))
    edit(replaced(*BLAS_DEFAULT))
    for old, new in EXPERT_H16:
        edit(replaced(old, new))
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
    # Maya's path for Volta and the same two products (MAYA_GLM_MLA_V100; main of 2026-12-10): FP16 matrices made of
    # the BF16 weights and of the packed heads, cublasGemmStridedBatchedEx again with other arguments, which the tool
    # leaves as they were too. No card of the port takes the path (glm_v100's stub answers no, sycl/CMakeLists.txt):
    # each call is BLAS's not-supported status, which blas_ck reports if the path is ever taken. Both run before the
    # BF16 route's rules below: their forms would meet the raw Volta calls beside the BF16 ones.
    edit(either(
        "                    blas_ck(15 /* CUBLAS_STATUS_NOT_SUPPORTED */, \"q_abs v100 f16\");   // the port's: maya's "
        "path for Volta, which no card here takes",
        volta_call("q_abs v100 f16")))
    edit(either(
        "                    blas_ck(15 /* CUBLAS_STATUS_NOT_SUPPORTED */, \"mla out v100 f16\");   // the port's: "
        "as above",
        volta_call("mla out v100 f16")))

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

    # The prompt's expert copies by the card's copy engine (maya/sycl_copy_lane.hpp, FastState::copy_lane). Every SYCL
    # queue of a card under the xe driver runs its commands one after another (2026-12-04, the x8 B60, oneAPI 2026.2):
    # 160 copies on one in-order queue beside 160 products on another, nothing ordering the two, left 0.0 ms of the
    # products' 18 ms inside the copies' 126 ms; the same with the copies' queue in a context of its own and under the
    # runtime's copy-engine settings. The port's compute stream and copy stream gave none of the overlap they were made
    # for, and a prompt of 8K tokens was a third copying: 160 prestaged experts and 43 to 99 staged ones a layer,
    # 5.44 MB each at 6.9 GB/s, about 180 ms of a layer's 530. The driver gives a card a second queue group,
    # copy-only, and a command list of it runs beside the compute group's: the copies above beside the products above
    # took 126 ms together against 216 as the sum of the two alone. The lane is such a list in the SYCL context.
    # A stream waiting is that one compute queue held: nothing submitted after the wait runs, on any stream, until it
    # is over (a short kernel on another queue began 63.6 ms late, when a waiting queue passed the lane's mark). So a
    # staged group's copies go to the lane, and the copy stream waits for it right before the marks the group's kernels
    # wait for. The prestaging's copies go to the lane too, and the copy stream stays out of them: the compute stream
    # waits for the lane's mark at the batches that read the prestaged experts, and zeroes their gaps there.  The
    # buffer is two layers deep (maya's nbuf, 2026-12-10): the lane waits for the one it is about to fill, and the
    # mark it leaves is that buffer's landed event.
    # layer-end reader of the copies' time stood in a wait as the tool wrote it (get_profiling_info returns when the
    # event has; the streams have no profiling, so the read then failed): it reads events that have completed now
    # (maya::gpuport::elapsed_ms). A slot of a node-split class stays on the stream (glmtier::h2d_plain says which).
    # MAYA_SYCL_COPY_LANE=1 turns the lane on (opt-in).
    # The chunk line's disk wait is the prompt thread's wait in a staged group for the disk reader's landings. Its field
    # was never fed: it read 0 ms while a prompt of 8K tokens stood 4.7 s in that wait (2026-12-04, the profile's own
    # line said 4679), and between two marks of the lane the wait is not to be told from the lane's own time.
    def wrapped(old, new):   # (COPY_LANE_WRAPPED: the tool's line breaks differ between a run of one unit and a full one)
        done, form = spread(new), spread(old)

        def rule(s):
            if done.search(s):
                return s
            m = form.search(s)
            if not m:
                raise SystemExit(f"fixups: neither what the tool writes of {new.strip().splitlines()[-1]} nor the "
                                 "port's text is in the twin: the rule is stale")
            a, b = m.start(), m.end()
            while a < b and s[a].isspace():   # the block's first and last characters: the whitespace around them is its
                a += 1
            while b > a and s[b - 1].isspace():   # neighbours' and stays, a line at a time
                b -= 1
            nl = s.rfind("\n", m.start(), a)
            a = nl + 1 if nl >= 0 else m.start()
            b = s.index("\n", b) + 1
            return s[:a] + new + s[b:]
        return rule
    for k, (old, new) in enumerate(COPY_LANE):
        edit(wrapped(old, new) if k in COPY_LANE_WRAPPED else replaced(old, new))
