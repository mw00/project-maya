import re


def optin_out(s):
    # What the tool made of the shared-memory opt-in (cudaFuncSetAttribute with a block's limit): each call by 0, and
    # left the attribute, the sizes and the tests of the zeros. Nothing is opted in on this backend, and the path is
    # not taken: a card reports the capability the port was compiled for (6.1), so dsa_indexer keeps dsa_score +
    # dsa_select. The rules run while the attribute's declaration is there; each text must come out as many times as
    # maya's source has it. The tool's note is taken as it stands, on a line or wrapped.
    note = r"    /\* DPCT1027:(?:[^*]|\*(?!/))*\*/\n"
    gone = (
        (r"    const int sm = \(int\) score_smem\(pl\.half\), ss = \(int\) select_smem\(\);\n"
         r"    const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;\n", "", 1),
        (note + r"    if \(\(e = pl\.half \? 0 : 0\) != 0\)\n        return e;\n", "", 1),
        (note + r"    if \(\(e = 0\) != 0\) return e;\n", "", 4),
        (note + r"(    return 0;\n)", r"\1", 1),
    )
    if "    const cudaFuncAttribute at = cudaFuncAttributeMaxDynamicSharedMemorySize;\n" not in s:
        return s
    for pattern, replacement, count in gone:
        s, n = re.subn(pattern, replacement, s)
        if n != count:
            raise SystemExit(f"fixups: the shared-memory opt-in of glm_prompt_dsa: {pattern[:60]!r} is at {n} of "
                             f"{count} sites: the rule is stale")
    return s


def apply(edit, sub, replaced, calls):
    edit(optin_out)
    # The opt-in of a non-default score variant (maya's bench probes): none here, and no caller of it.
    edit(replaced(
        "    return cudaFuncSetAttribute(score_kernel<MODE, NB, HALF>, cudaFuncAttributeMaxDynamicSharedMemorySize,\n"
        "                                (int) score_smem(HALF));\n",
        "    return 0;\n"))
    # A shared-memory address as a 32-bit word, for the cp.async of sm_80 cards: no such conversion here, and its one
    # caller is compiled to nothing (PDSA_SM80 is 0 on this backend).
    edit(replaced("    return (unsigned)__cvta_generic_to_shared(p);\n", "    return (unsigned) (uintptr_t) p;\n"))
    # The largest order key over a sub-group: the tool cast the shuffle to int, and the key is unsigned.
    edit(replaced("k, (int)(dpct::experimental::permute_sub_group_by_xor(",
                  "k, (unsigned)(dpct::experimental::permute_sub_group_by_xor("))
