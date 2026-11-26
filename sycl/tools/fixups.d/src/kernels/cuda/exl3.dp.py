import re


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
    # The prompt kernels of the multi-token expert path take SetArgs by value, about 4 KB: CUDA's limit for kernel
    # arguments, twice an Intel GPU's, which the compiler refuses. Three families, each dispatched twice (the CUDA
    # branch and the HIP one). RunWmmaGateUp and RunWmmaDown are written for tensor cores, which the capability this
    # backend reports never selects; RunHipGateUp and RunHipDown are the portable ones the source falls to without
    # them, and they do not fit either. All eight dispatches answer false through maya::gpuport::compiled_out, which
    # instantiates nothing.
    def dispatches(s):
        for name in ("RunWmmaGateUp", "RunWmmaDown", "RunHipGateUp", "RunHipDown"):
            done = s.count(f"maya::gpuport::compiled_out<{name}>()")
            s, times = re.subn(rf"dispatch<({name})>\([^()]*\)", rf"maya::gpuport::compiled_out<\1>()", s)
            if (times, done) not in ((2, 0), (0, 2)):
                raise SystemExit(f"fixups: exl3.dp.cpp: the tool's dispatches to {name} are not two: {times + done} "
                                 f"(the rule is stale)")
        return s
    edit(dispatches)
    # win_wait_kernel reads two members of WinArgs; the tool's [=] captures the whole block by value, 4144 bytes.
    # The two are named beside the launch, so they are all the kernel takes.
    def win_wait(s):
        head = "    if (a.wait_ptr != nullptr) {\n"
        call = re.compile(r"win_wait_kernel\(a\.wait_ptr, a\.wait_val\);")
        named = "    const auto wait_ptr = a.wait_ptr;\n    const auto wait_val = a.wait_val;\n"
        if call.search(s):
            if s.count(head) != 1:
                raise SystemExit("fixups: exl3.dp.cpp: win_experts' wait is not one block where this rule looks "
                                 "(the rule is stale)")
            s = s.replace(head, named + head)
            s, times = call.subn("win_wait_kernel(wait_ptr, wait_val);", s)
            if times != 1:
                raise SystemExit(f"fixups: exl3.dp.cpp: the tool's calls to win_wait_kernel are not one: {times} "
                                 "(the rule is stale)")
        elif s.count(named) != 1 or s.count("win_wait_kernel(wait_ptr, wait_val);") != 1:
            raise SystemExit("fixups: exl3.dp.cpp: win_wait_kernel no longer reads the two named members "
                             "(the rule is stale)")
        return s
    edit(win_wait)
