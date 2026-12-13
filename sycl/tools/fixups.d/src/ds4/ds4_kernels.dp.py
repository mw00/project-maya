import re

ONE_A_LAUNCH = '''void comp_restore_batch_kernel_wrapper(const CompBatch b, long long p0,
                                       int keep, int d) {
    sycl::queue queue = *dpct::kernel_launcher::_que;
    sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    // the batch (2840 bytes) is past what a kernel may take as its arguments on this card (2048), and a block reads
    // only its own element of it: one launch an element, the same work in the same order (the lambda captures the
    // element's six values and not the batch: what a lambda captures is what the kernel takes)
    const sycl::range<3> one(nr.get_local_range());
    for (int li = 0; li < b.n; ++li) {
        float* const kv_state = b.kv_state[li];
        float* const score_state = b.score_state[li];
        const float* const snap = b.snap[li], * const kv_in = b.kv[li], * const score_in = b.score[li];
        const int ratio = b.ratio[li];
        queue.parallel_for<dpct_kernel_name<class comp_restore_batch_kernel_>>(
            sycl::nd_range<3>(one, one), exp_props,
            [=](sycl::nd_item<3> item_ct1) {
                comp_restore_batch_kernel(kv_state, score_state, snap, kv_in, score_in, ratio, p0, keep, d);
            });
    }
}
'''


def one_element(m):
    """The kernel with one element's pointers in place of the batch it was handed by value."""
    k = m.group(0).replace(
        "void comp_restore_batch_kernel(const CompBatch b, long long p0, int keep, int d) {",
        "void comp_restore_batch_kernel(float* kv_state, float* score_state, const float* snap, const float* kv_in,\n"
        "                               const float* score_in, int ratio, long long p0, int keep, int d) {")
    k = k.replace("const int li = item_ct1.get_group(2), R = b.ratio[li];", "const int R = ratio;")
    for member, name in (("kv_state", "kv_state"), ("score_state", "score_state"), ("snap", "snap"),
                         ("kv", "kv_in"), ("score", "score_in")):
        k = k.replace("b." + member + "[li]", name)
    return k


def apply(edit, sub, replaced, calls):
    # No programmatic dependent launch on an Intel card (ds4_pdl.dp.hpp's rule). The guard of maya's own text is part
    # of what the rule reads: a rule must not know its own output, or the next run over the twin eats what follows.
    edit(sub(r"bool pdl_on\(\) \{\n#if defined\(MAYA_USE_HIP\)\n    return false;\n#else\n.*?#endif\n\}",
             "bool pdl_on() { return false; }", re.S))
    # The driver's stream wait on a memory flag has no counterpart here. maya's own answer where a driver has none is
    # nullptr, and the block it guards is then never entered; the driver's names in it are made to compile.
    edit(sub(r"static const WaitValue32 f = \[\]\(\) -> WaitValue32 \{.*?\n    \}\(\);",
             "static const WaitValue32 f = nullptr;", re.S))
    edit(sub(r"\bcuuint32_t\b", "unsigned int"))
    edit(sub(r"\bCU_STREAM_WAIT_VALUE_GEQ\b", "0u"))
    # A hand-off the device reads from host-mapped memory (xfer_copy's from_host): the tool made ld_fresh a plain
    # load, and a plain load of host USM can be a cached read on this card (sycl_doorbell.hpp): the uncached read.
    edit(replaced("from_host ? ld_fresh(src) : *src;", "from_host ? maya::gpuport::sys_load_mapped(src) : *src;"))
    edit(replaced("from_host ? ld_fresh_byte(src) : *src;", "from_host ? maya::gpuport::sys_load_mapped(src) : *src;"))
    # The batch comp_restore_batch_kernel restores is 2840 bytes, past what a kernel may take as its arguments on
    # this card (2048: the offline compiler refuses the kernel), and a block reads only its own element of each of
    # the batch's arrays. The kernel takes an element's five pointers and its ratio; the wrapper launches it once an
    # element, as the port does for glmf::hc_rows.
    edit(sub(r"void comp_restore_batch_kernel\(const CompBatch b, long long p0, int keep, int d\) \{.*?\n\}\n",
             one_element, re.S))
    edit(sub(r"void comp_restore_batch_kernel_wrapper\(const CompBatch b, long long p0,\n *int keep, int d\) \{.*?\n\}\n",
             ONE_A_LAUNCH, re.S))
    edit(replaced(
        "    if (!graphs::note(k, grid, block, smem, 1, sz, vp))\n"
        "        (void)DPCT_CHECK_ERROR(dpct::kernel_launcher::launch(\n"
        "            k, grid, block, (void **)vp, smem, s));\n",
        "    if (!graphs::note(k, grid, block, smem, 1, sz, vp))\n"
        "        (void)DPCT_CHECK_ERROR(dpct::kernel_launcher::launch(\n"
        "            kernel, grid, block, (void **)vp, smem, s));\n",
    ))
