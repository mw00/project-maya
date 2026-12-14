def apply(edit, sub, replaced, calls):
    # The tool gave the lambda emit_tail a second parameter for work-group memory that nothing in it reads, and made
    # the lambda that calls it declare one of its own: `[&] uint8_t *dpct_local{` is no lambda. The launches in
    # emit_tail take their memory from accessors of their own; the lambdas are maya's again.
    edit(replaced("        const auto emit_tail = [&](const DraftDyn* dyn, uint8_t *dpct_local) -> bool {\n",
                  "        const auto emit_tail = [&](const DraftDyn* dyn) -> bool {\n"))
    edit(replaced(
        "            ok = ok && capture_seg([&] uint8_t *dpct_local{\n"
        "                     if (!emit_post(1, m.dyn_d)) return false;\n",
        "            ok = ok && capture_seg([&] {\n"
        "                     if (!emit_post(1, m.dyn_d)) return false;\n"))
    edit(replaced("                     return emit_tail(m.dyn_d, dpct_local);\n",
                  "                     return emit_tail(m.dyn_d);\n"))
