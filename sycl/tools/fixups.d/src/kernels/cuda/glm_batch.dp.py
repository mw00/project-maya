def apply(edit, sub, replaced, calls):
    # mla_attn ends with the launch of its plain F32 kernel.  The port has a kernel for that attention on the matrix
    # units (native/prompt_attn.cpp): the twin asks its door first and launches its own only when the door answers
    # false (the default, MAYA_SYCL_ATTN_XMX unset; and always for a shape the kernel does not take).
    edit(replaced(
        "#endif\n    {\n        auto exp_props = sycl::ext::oneapi::experimental::properties{\n",
        "#endif\n"
        "    if (maya::gpuport::prompt_attn_xmx(q_abs, lat, cells, n_sel, n_sel_max, T, n_head, scale, ctx, "
        "lat_q8, s)) {\n"
        "        check(\"mla_attn\");\n"
        "        return;\n"
        "    }\n"
        "    {\n        auto exp_props = sycl::ext::oneapi::experimental::properties{\n"))
