import re


def apply(edit, sub, replaced, calls):
    # maya's header holds each fp8 conversion twice: by CUDA's intrinsics, which the tool cannot migrate, and by the
    # arithmetic written for HIP. The port takes the arithmetic, as the HIP build computes it, in SYCL's names.
    edit(sub(r"#if !defined\(MAYA_USE_HIP\)\n    /\* DPCT1007: Migration of __nv_cvt_\w+ is not supported\. \*/\n"
             r".*?#else\n(.*?)#endif\n", r"\1", re.S))
    edit(sub(r"\bfabsf\(", "sycl::fabs("))
    edit(sub(r"\brintf\(", "sycl::rint("))
    edit(sub(r"\bfminf\(", "sycl::fmin("))
