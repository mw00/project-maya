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
    # kda_rec_split runs its preparation kernel, then its own recurrence (two launches by kv_split), then the output
    # gate.  The port has the recurrence a chunk of tokens at a time (native/kda_chunk.cpp): after the preparation the
    # twin asks its door first and launches its own kernels only when the door answers false (the default,
    # MAYA_SYCL_KDA_CHUNK unset); the gate runs either way.
    edit(replaced(
        "                kda_prep_kernel(q, k, g1_raw, dt_bias, ssm_a, lower_bound,\n"
        "                                n_head);\n"
        "            });\n"
        "    }\n"
        "#endif\n"
        "    if (kv_split == 8)\n"
        "    {\n",
        "                kda_prep_kernel(q, k, g1_raw, dt_bias, ssm_a, lower_bound,\n"
        "                                n_head);\n"
        "            });\n"
        "    }\n"
        "#endif\n"
        "    if (maya::gpuport::kda_rec_chunked(q, k, v, g1_raw, beta_raw, state, n_head, T, s)) {\n"
        "        // the port's kernel wrote the raw outputs over the values and the state\n"
        "    } else if (kv_split == 8)\n"
        "    {\n"))
