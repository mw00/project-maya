import re

# maya's hc3_rows_kernel as the tool writes it while nothing takes its address (a device function marked inline),
# and as it writes it since maya launches it through cudaLaunchCooperativeKernel by its pointer (a plain device
# function and a wrapper of the tool's that launches it). glm_fast's rule takes the second to the first.
ROWS_KERNEL_BODY = ("    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();\n"
                    "    hc3_block(rb.a[item_ct1.get_group(1)], item_ct1.get_group_range(2),\n"
                    "              item_ct1.get_group(2));\n"
                    "}\n")
ROWS_KERNEL_INLINE = "__dpct_inline__ void hc3_rows_kernel(const MAYA_GRID_CONSTANT HcBatch rb) {\n" + ROWS_KERNEL_BODY
ROWS_KERNEL_WRAPPED = ("void hc3_rows_kernel(const MAYA_GRID_CONSTANT HcBatch rb) {\n" + ROWS_KERNEL_BODY + "\n"
                       "// Auto generated SYCL kernel wrapper used to migration kernel function pointer.\n"
                       "void hc3_rows_kernel_wrapper(const HcBatch rb) {\n"
                       "    sycl::queue queue = *dpct::kernel_launcher::_que;\n"
                       "    unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;\n"
                       "    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;\n"
                       "\n"
                       "    auto exp_props = sycl::ext::oneapi::experimental::properties{\n"
                       "        sycl::ext::oneapi::experimental::use_root_sync};\n"
                       "\n"
                       "    queue.parallel_for<dpct_kernel_name<class hc3_rows_kernel_>>(\n"
                       "        nr, exp_props,\n"
                       "        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {\n"
                       "            hc3_rows_kernel(rb);\n"
                       "        });\n"
                       "}\n")
COOP_ANSWERED = ("        coop = 1;   // the port's: the attribute has no SYCL counterpart; use_root_sync is passed on as a "
                 "cooperative launch\n")


def statement_macro(s):
    s = re.sub(r"(#define MLA2\(H, L, V\)[ \t]*\\\n[ \t]*)\{", r"\1do {", s)
    s = re.sub(r"\n[ \t]*\}\n(#define MLA2_HPB\()", r"\n    } while (0)\n\1", s)
    if not (re.search(r"#define MLA2\(H, L, V\)[ \t]*\\\n[ \t]*do \{", s)
            and re.search(r"\} while \(0\)\n#define MLA2_HPB\(", s)):
        raise SystemExit("fixups: glm_fast's MLA2 is not the block this rule makes a statement of")
    return s


def hc_rows(s):
    # hc_rows' batched launch captures kMaxMvNt HcArgs blocks by value, 2304 bytes; an Intel GPU allows 2048 for a
    # kernel's arguments, so that kernel cannot be compiled for it. The rows go one launch a row, maya's own other
    # way, which every width but 4096 takes already: the batch and its launch leave the twin. Maya's launch was a plain
    # one until 2026-12-11 and is cudaLaunchCooperativeKernel by the kernel's pointer since (its fix of a freeze, 1447).
    batch = re.compile(r"\n    if \(one\) \{\n        HcBatch b;\n.*?"
                       r"(?:launch_check\(\"hc3_rows\"\);\n        return;\n|return;[^\n]*\n)    \}\n", re.S)
    s, times = batch.subn("\n", s)
    old = ("    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
           "cap >= n * (a[0].n_embd / HC2_EB);\n")
    if times == 1 and s.count(old) == 1:
        s = s.replace(old, "    const bool one = false;\n")
    elif not (times == 0 and s.count("    const bool one = false;\n") == 1 and old not in s):
        raise SystemExit(f"fixups: glm_fast.dp.cpp: hc_rows' batched launch is not where this rule looks "
                         f"(the rule is stale)")
    return s


def rows_kernel_inline(s):
    # With maya taking the rows kernel's address the tool gives it a wrapper that launches it, its 2304 bytes as the
    # kernel's argument: the launch hc_rows' rule takes out. The wrapper goes and the kernel is inline again.
    if ROWS_KERNEL_WRAPPED not in s and ROWS_KERNEL_INLINE not in s:
        raise SystemExit("fixups: glm_fast.dp.cpp: hc3_rows_kernel is in neither form this rule knows (the rule is stale)")
    return s.replace(ROWS_KERNEL_WRAPPED, ROWS_KERNEL_INLINE)


def coop_attribute(s):
    # maya asks the device whether it takes a cooperative launch (its fix of freeze 1447). The attribute has no SYCL
    # counterpart and the tool leaves the call as it was. The port's answer is yes, as the twin chose hc's modes
    # before: a launch with use_root_sync is passed on to Level Zero as a cooperative one (sycl/README.md).
    asked = "        cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev);\n"
    if asked not in s and COOP_ANSWERED not in s:
        raise SystemExit("fixups: glm_fast.dp.cpp: hc_mode's question for the cooperative launch is not where this "
                         "rule looks (the rule is stale)")
    return s.replace(asked, COOP_ANSWERED)


def apply(edit, sub, replaced, calls):
    # In the CUDA source MLA2(H, L, V) is one launch statement, and MLA2_HPB writes `if (...) MLA2(...); else`. The
    # tool rewrote the launch in the macro body into a braced block of SYCL submissions, so the expansion is a block
    # followed by an empty statement before the else. As a do-while it is a statement again.
    edit(statement_macro)
    # DPCT1111 asks for the kernel's shared memory. hc2_kernel's: sR[4][HC2_EB], sred[32], spart[HC_MIX], smix[HC_MIX + 1],
    # s_pre[4], s_mixed[HC2_EB].
    edit(replaced("&per, HC_THREADS,\n            0 + dpct_placeholder /* total share local memory size */);",
                  "&per, HC_THREADS, sizeof(float) * (5 * HC2_EB + 2 * HC_MIX + 37));"))
    # hc3_block's (hc3_kernel, hc3_rows_kernel): sR[4][HC2_EB], sred[32], smix[HC_MIX + 1], s_pre[4], s_mixed[HC2_EB].
    edit(replaced("&per3, HC_THREADS,\n            0 + dpct_placeholder /* total share local memory size */);",
                  "&per3, HC_THREADS, sizeof(float) * (5 * HC2_EB + HC_MIX + 37));"))
    edit(replaced("&per3r, HC_THREADS,\n                    0 + dpct_placeholder /* total share local memory size */) !=",
                  "&per3r, HC_THREADS, sizeof(float) * (5 * HC2_EB + HC_MIX + 37)) !="))
    edit(hc_rows)
    edit(rows_kernel_inline)
    edit(coop_attribute)
    # The port's kernel for the one-column Q6_K jobs (native/mv_q6.cpp) is asked for first: it takes the jobs it
    # serves and marks them done, and the twin's kernel runs the rest as before.
    edit(replaced(
        "    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves\n",
        "    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves\n"
        "    maya::gpuport::mv_q6(jobs, n, done, g_skip, s);   // the port's kernel for the one-column Q6_K jobs takes them\n"))
    # The same kernel extended to NT = 2..8 activations (native/mv_q6.cpp): reads and unpacks each Q6_K block once
    # across all NT rows before mv_nt_launch falls back to the twin's uncoalesced mv_kernel_t_nt<14, NT>.
    edit(replaced(
        "void mv_nt_launch(const MvJob *jobs, int n, bool typed, bool *done,\n"
        "                  dpct::queue_ptr s) {\n"
        "    constexpr int kTyped[] = {14, 8, 12, 13};\n",
        "void mv_nt_launch(const MvJob *jobs, int n, bool typed, bool *done,\n"
        "                  dpct::queue_ptr s) {\n"
        "    maya::gpuport::mv_q6_nt(jobs, n, NT, done, s);   // the port's kernel for the multi-row Q6_K jobs takes them\n"
        "    constexpr int kTyped[] = {14, 8, 12, 13};\n"))
    # The port's kernels for the experts a token reads from its own card (native/moe_experts.cpp) are asked for first
    # at the two launchers' doors: a call one takes is launched there and the launcher is done.
    edit(replaced(
        "                 dpct::queue_ptr s) {\n    MoeDev d = d_in;\n    d.skip = g_skip;\n#if defined(MAYA_USE_HIP)\n"
        "    const bool tuned = (gu_type == 16",
        "                 dpct::queue_ptr s) {\n    MoeDev d = d_in;\n    d.skip = g_skip;\n"
        "    if (maya::gpuport::moe_gate_up(gu_type, d, k, n_embd, n_ff, limit, xq, hq, sh_down, sh_type, sh_hq,\n"
        "                                   n_ff_sh, sh_out, s)) {   // the port's kernels for the experts of the card itself\n"
        "        launch_check(\"moe_gate_up\");\n        return;\n    }\n"
        "#if defined(MAYA_USE_HIP)\n    const bool tuned = (gu_type == 16"))
    edit(replaced(
        "              dpct::queue_ptr s) {\n    MoeDev d = d_in;\n    d.skip = g_skip;\n#if defined(MAYA_USE_HIP)\n",
        "              dpct::queue_ptr s) {\n    MoeDev d = d_in;\n    d.skip = g_skip;\n"
        "    if (maya::gpuport::moe_down(d_type, d, k, n_embd, n_ff, down_off, hq, sh_out, out, s)) {   // as above\n"
        "        launch_check(\"moe_down\");\n        return;\n    }\n"
        "#if defined(MAYA_USE_HIP)\n"))
    edit(replaced(
        "bool moe_win_experts(int gu_type, int d_type, const MoeWin &w,\n"
        "                     dpct::queue_ptr s, bool par_group) {\n"
        "    if (w.T < 1 || w.T > kMaxWinTokens || w.k > 8 || w.n_ff % GU_ROWS != 0 || w.n_embd % DOWN_ROWS != 0) return false;\n",
        "bool moe_win_experts(int gu_type, int d_type, const MoeWin &w,\n"
        "                     dpct::queue_ptr s, bool par_group) {\n"
        "    if (w.T < 1 || w.T > kMaxWinTokens || w.k > 8 || w.n_ff % GU_ROWS != 0 || w.n_embd % DOWN_ROWS != 0) return false;\n"
        "    if (maya::gpuport::moe_win_experts(gu_type, d_type, w, s, par_group)) {\n"
        "        launch_check(\"moe_win_experts\");\n        return true;\n    }\n"))
