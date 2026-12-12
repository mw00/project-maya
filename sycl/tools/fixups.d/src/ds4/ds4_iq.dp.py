import re


def apply(edit, sub, replaced, calls):
    # The tool casts the tile's address to const for the joint matrix load and names the cast's type without the
    # const; the cast takes the type of the pointer it is given (the GLM twins' tiles are const from the start).
    edit(sub(r"\n( +)typename std::remove_reference<\n +decltype\((Tl\.\w+\[[^\]]*\]\[kk\])\)>::type>\(\n"
             r" +\(const wh \*\)&\2\),",
             r"\n\1const typename std::remove_reference<\n\1    decltype(\2)>::type>(\n\1(const wh *)&\2),"))

    # Maya's persistent grid of a kernel (DS4_IQ_PERSIST_BUILD, main of 2026-12-11): the kernel held in a constexpr
    # name, the blocks by a function template over that kernel, which asks its occupancy. The tool keeps the wrapper
    # it made of the kernel in the name through dpct::wrapper_register<decltype(K)> - the name in its own initializer
    # - and asks the occupancy without a kernel (the port's call takes none, as glm_fast's does), so the blocks are a
    # plain function's here and the name an ordinary pointer to the wrapper.
    edit(sub(r"constexpr auto (K)\s*=\s*dpct::wrapper_register<decltype\(\1\)>\(\s*(.*?)\s*\)\s*\.get\(\);",
             r"const auto \1 = dpct::wrapper_register(\2).get();", re.S))
    def plain_blocks(s):
        # replaced() refuses a text whose other side is part of it, so the stale check is this rule's own
        t = s.replace("template <auto K> unsigned persist_blocks(long long items) try {\n",
                      "unsigned persist_blocks(long long items) try {\n")
        if "unsigned persist_blocks(long long items) try {\n" not in t:
            raise SystemExit("fixups: ds4_iq.dp.cpp: persist_blocks is not the function over a kernel this rule looks for "
                             "(the rule is stale)")
        return t
    edit(plain_blocks)
    edit(sub(r"persist_blocks<K>\(", "persist_blocks("))
