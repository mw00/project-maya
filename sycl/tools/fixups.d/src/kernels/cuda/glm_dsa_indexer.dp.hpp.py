def apply(edit, sub, replaced, calls):
    # A count of the score bins on a Pascal card (capability below 700), the branch this backend compiles: the tool
    # left the atomic as it was. The port's form of it is the one the tool writes for the other counts of the header.
    edit(replaced("if (act) atomicAdd(&s_hist[bin], 1u);\n",
                  "if (act) dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(&s_hist[bin], 1u);\n"))
