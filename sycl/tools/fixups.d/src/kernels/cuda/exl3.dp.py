def apply(edit, sub, replaced, calls):
    # The tool leaves __half22float2 and float2 as they are. A sycl::vec is read through x() and y().
    edit(replaced(
        "const float2 d = __half22float2(u2h(f[i]));\n"
        "                v[2 * i] = d.x;\n"
        "                v[2 * i + 1] = d.y;",
        "const sycl::float2 d = ((u2h(f[i])).convert<float>());\n"
        "                v[2 * i] = d.x();\n"
        "                v[2 * i + 1] = d.y();"))
    # mv_kernel's shared memory: one BlockSmem<K2> and `int last`.
    edit(replaced("&n, kThreads,\n                0 + dpct_placeholder /* total share local memory size */) !=",
                  "&n, kThreads, sizeof(BlockSmem<K2>) + sizeof(int)) !="))
