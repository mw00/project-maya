# sycl/src/program/generate.cpp - the rules maya's program needs in its twin on this backend.
#
# probe_pcie_h2d_gbps: maya pins the probe's buffer (cudaMallocHost), because the probe measures what the expert
# tier's own copies see, and releases it with cudaFreeHost. The tool wrote malloc and free for the two: pageable
# memory, which a PCIe link carries at about half the rate, so maya's split between the card and the CPU would be
# priced on a slower link than the machine has.
PROBE_HOST = ("    if (DPCT_CHECK_ERROR(h = (void *)malloc(kBytes)) != 0) return -1.0;\n",
              "    if (DPCT_CHECK_ERROR(h = (void *)sycl::malloc_host(kBytes, dpct::get_in_order_queue())) != 0)\n"
              "        return -1.0;\n")
PROBE_FREE_EARLY = ("        free(h);\n        return -1.0;\n",
                    "        sycl::free((void *) h, dpct::get_in_order_queue());\n        return -1.0;\n")
PROBE_FREE_END = ("    free(h);\n    return bw;\n",
                  "    sycl::free((void *) h, dpct::get_in_order_queue());\n    return bw;\n")


def apply(edit, sub, replaced, calls):
    edit(replaced(*PROBE_HOST))
    edit(replaced(*PROBE_FREE_EARLY))
    edit(replaced(*PROBE_FREE_END))
