import re


def apply(edit, sub, replaced, calls):
    # No programmatic dependent launch on an Intel card: the header's own rule for everywhere else is a plain launch
    # and two calls that do nothing. The tool left the assembly of the two calls and wrote the launch's argument pack
    # unexpanded. How many times it wrote it is the tool's, by the kernels of the run and not by this header: eighteen
    # over the units of 2026-12-11, twenty over the same units with `main` at v1.2.13 merged in (2026-12-12), where
    # the rule of the exact eighteen stopped the regeneration. Any count is taken to the pack; a launch in neither form
    # still stops the tool, as replaced() does.
    edit(sub(r"#if !defined\(MAYA_USE_HIP\) && defined\(DPCT_COMPATIBILITY_TEMP\) &&\s*\\\s*"
             r"DPCT_COMPATIBILITY_TEMP >= 900\s*/\* DPCT1053:[^*]*\*/\s*"
             r'asm volatile\("griddepcontrol\.\w+;" ::: "memory"\);\s*#endif\n', ""))
    edit(sub(r"#if !defined\(MAYA_USE_HIP\)\n    if \(pdl_on\(\)\) \{\n.*?        return;\n    \}\n#endif\n", "", re.S))

    def collapsed(s):
        t = sub(r"dpct::kernel_launcher::launch\(\s*kernel, grid, block, smem, s,(?:\s*std::forward<A>\(args\),)*\s*"
                r"std::forward<A>\(args\)\);",
                "dpct::kernel_launcher::launch(kernel, grid, block, smem, s, std::forward<A>(args)...);")(s)
        if "dpct::kernel_launcher::launch(kernel, grid, block, smem, s, std::forward<A>(args)...);" not in t:
            raise SystemExit("fixups: neither the launch with its argument pack written out nor the one with the pack "
                             "expanded is in src/ds4/ds4_pdl.dp.hpp: the rule is stale")
        return t
    edit(collapsed)
