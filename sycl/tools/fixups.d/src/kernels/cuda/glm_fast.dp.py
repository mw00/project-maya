import re


def statement_macro(s):
    s = re.sub(r"(#define MLA2\(H, L, V\)[ \t]*\\\n[ \t]*)\{", r"\1do {", s)
    s = re.sub(r"\n[ \t]*\}\n(#define MLA2_HPB\()", r"\n    } while (0)\n\1", s)
    if not (re.search(r"#define MLA2\(H, L, V\)[ \t]*\\\n[ \t]*do \{", s)
            and re.search(r"\} while \(0\)\n#define MLA2_HPB\(", s)):
        raise SystemExit("fixups: glm_fast's MLA2 is not the block this rule makes a statement of")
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
