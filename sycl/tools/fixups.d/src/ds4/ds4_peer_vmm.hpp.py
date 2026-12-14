import re


def lookup_fails(s):
    # The lookup's body, from its first line to the `return true;` of a function found: one piece, whatever notes the
    # tool put between. Maya's source has the same end for a driver without the function.
    body = re.compile(r"            cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;\n"
                      r".*?            return true;\n", re.S)
    if "cudaDriverEntryPointQueryResult q" not in s:
        return s
    s, n = body.subn('            if (why.empty()) why = std::string("the driver has no ") + name;\n'
                     "            return false;\n", s)
    if n != 1:
        raise SystemExit(f"fixups: ds4_peer_vmm.hpp: the driver lookup is at {n} sites, one expected: the rule is stale")
    return s


def apply(edit, sub, replaced, calls):
    # CUDA's virtual memory management (cuMemCreate and its kin), looked up in the driver by name for peer stores and
    # loads granted per allocation (main's ds4_peer_vmm.hpp, 2026-12-02). This backend has none of it, and the tool
    # leaves the lookup as it was, with its CUDA types. As on a CUDA machine whose driver lacks the functions, every
    # lookup fails with its reason and api() is not ok: maya's callers keep their other path.
    edit(lookup_fails)
