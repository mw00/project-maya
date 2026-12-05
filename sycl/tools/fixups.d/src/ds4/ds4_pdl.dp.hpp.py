import re


def apply(edit, sub, replaced, calls):
    # No programmatic dependent launch on an Intel card: the header's own rule for everywhere else is a plain launch
    # and two calls that do nothing. The tool left the assembly of the two calls and wrote the launch's argument pack
    # eighteen times unexpanded.
    edit(sub(r"#if !defined\(MAYA_USE_HIP\) && defined\(DPCT_COMPATIBILITY_TEMP\) &&\s*\\\s*"
             r"DPCT_COMPATIBILITY_TEMP >= 900\s*/\* DPCT1053:[^*]*\*/\s*"
             r'asm volatile\("griddepcontrol\.\w+;" ::: "memory"\);\s*#endif\n', ""))
    edit(sub(r"#if !defined\(MAYA_USE_HIP\)\n    if \(pdl_on\(\)\) \{\n.*?        return;\n    \}\n#endif\n", "", re.S))
    edit(replaced(
        "    dpct::kernel_launcher::launch(\n"
        "        kernel, grid, block, smem, s, std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args), std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args), std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args), std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args), std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args), std::forward<A>(args),\n"
        "        std::forward<A>(args), std::forward<A>(args));\n",
        "    dpct::kernel_launcher::launch(kernel, grid, block, smem, s, std::forward<A>(args)...);\n"))
