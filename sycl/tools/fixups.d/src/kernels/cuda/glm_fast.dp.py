import re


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
    # way, which every width but 4096 takes already: the batch and its launch leave the twin.
    batch = re.compile(r"\n    if \(one\) \{\n        HcBatch b;\n.*?launch_check\(\"hc3_rows\"\);\n"
                       r"        return;\n    \}\n", re.S)
    s, times = batch.subn("\n", s)
    old = ("    const bool one = n > 1 && n <= kMaxMvNt && mode == 3 && a[0].n_embd == 4096 && "
           "cap >= n * (a[0].n_embd / HC2_EB);\n")
    if times == 1 and s.count(old) == 1:
        s = s.replace(old, "    const bool one = false;\n")
    elif not (times == 0 and s.count("    const bool one = false;\n") == 1 and old not in s):
        raise SystemExit(f"fixups: glm_fast.dp.cpp: hc_rows' batched launch is not where this rule looks "
                         f"(the rule is stale)")
    return s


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
    # The port's kernel for the one-column Q6_K jobs (native/mv_q6.cpp) is asked for first: it takes the jobs it
    # serves and marks them done, and the twin's kernel runs the rest as before.
    edit(replaced(
        "    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves\n",
        "    ext_mv(jobs, n, done, s);   // glm-dsa B10.6/B10.7: the jobs glmd_mv_ext.cuh serves\n"
        "    maya::gpuport::mv_q6(jobs, n, done, g_skip, s);   // the port's kernel for the one-column Q6_K jobs takes them\n"))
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
