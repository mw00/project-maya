def apply(edit, sub, replaced, calls):
    # A kernel launched through a function pointer is wrapped by the tool in a template, and every instantiation
    # submits its lambda under the one kernel name: KF16 true and false are two kernels of one name, which the
    # compiler refuses. The template's own argument goes into the name, so that each instantiation has its own.
    edit(replaced("cgh.parallel_for<dpct_kernel_name<class idx_score_kernel_>>(",
                  "cgh.parallel_for<dpct_kernel_name<class idx_score_kernel_, std::integral_constant<bool, KF16>>>("))
