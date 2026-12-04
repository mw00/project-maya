// Project Maya - qwen4moe
//
// q4_sycl.h - the SYCL half of the portability layer. src/qwen4moe/gpu/q4_gpu.h includes it when the compiler runs
// with -fsycl (icpx / icx, DPC++). Our own thin layer over standard SYCL 2020 (no vendor extension; not
// include/maya/sycl_compat): the work-item object the kernel bodies take, the sub-group width and the launch helpers.
// A SYCL source in this directory includes the kernel bodies of src/qwen4moe/gpu/ and launches them with q4s_range and
// a q4s_lds_acc; the rules are in docs/qwen4moe/GPU_DESIGN.md, section 5.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>

// Q4_SYCL_SG: the sub-group width every kernel is compiled for; each kernel pins it with
// [[sycl::reqd_sub_group_size(Q4_WARP)]]. 16 by default (every Intel Xe GPU has it, and Xe2 has nothing narrower),
// or 32 (-DQ4_SYCL_SG=32).
#if !defined(Q4_SYCL_SG)
#    define Q4_SYCL_SG 16
#endif
static_assert(Q4_SYCL_SG == 16 || Q4_SYCL_SG == 32, "q4_sycl.h: Q4_SYCL_SG must be 16 or 32");

// The calling work-item of a kernel body: a 1-D work-group of NT items (dimension 2) in a grid of up to three
// dimensions. The same accessors as the CUDA / HIP / emulation q4_item of q4_gpu.h.
struct q4_item {
    sycl::nd_item<3> ndi;

    explicit q4_item(const sycl::nd_item<3> & i) : ndi(i) {}

    int tid() const { return (int) ndi.get_local_id(2); }
    int nt() const { return (int) ndi.get_local_range(2); }
    int bx() const { return (int) ndi.get_group(2); }
    int by() const { return (int) ndi.get_group(1); }
    int bz() const { return (int) ndi.get_group(0); }
    int nbx() const { return (int) ndi.get_group_range(2); }
    int nby() const { return (int) ndi.get_group_range(1); }
    int nbz() const { return (int) ndi.get_group_range(0); }
};

// The launch shape of a CUDA launch <<<dim3(gx, gy, gz), nt>>>
inline sycl::nd_range<3> q4s_range(size_t gx, size_t gy, size_t gz, size_t nt) {
    return sycl::nd_range<3>(sycl::range<3>(gz, gy, gx * nt), sycl::range<3>(1, 1, nt));
}

// Group-local memory for a body, 16-byte aligned like Q4_DYNAMIC_SMEM: in the command group
//   q4s_lds_acc lds(q4s_lds_size(bytes), h);
// and in the kernel, body(q4_item(ndi), q4s_lds_ptr(lds), ...).
using q4s_lds_acc = sycl::local_accessor<sycl::float4, 1>;

inline sycl::range<1> q4s_lds_size(size_t bytes) {
    return sycl::range<1>(bytes / sizeof(sycl::float4) + 1);
}

inline unsigned char * q4s_lds_ptr(const q4s_lds_acc & a) {
    return reinterpret_cast<unsigned char *>(a.get_multi_ptr<sycl::access::decorated::no>().get());
}

// The device check of q4_gpu.h's rules (the SYCL twin of q4g_probe_kernel): out[0] = the sub-group width the device
// runs for a kernel pinned to Q4_SYCL_SG; out[1] = 1 when every item of a 64-item work-group is lane tid % Q4_SYCL_SG
// of sub-group tid / Q4_SYCL_SG (sub-groups are consecutive items), else 0. `out` is USM memory of two ints.
inline void q4s_probe(sycl::queue & q, int * out) {
    q.parallel_for(q4s_range(1, 1, 1, 64), [=](sycl::nd_item<3> ndi) [[sycl::reqd_sub_group_size(Q4_SYCL_SG)]] {
         const sycl::sub_group sg  = ndi.get_sub_group();
         const int             tid = (int) ndi.get_local_id(2);
         const bool ok = (int) sg.get_local_linear_id() == tid % Q4_SYCL_SG &&
                         (int) sg.get_group_linear_id() == tid / Q4_SYCL_SG &&
                         (int) sg.get_local_linear_range() == Q4_SYCL_SG;
         const bool all = sycl::all_of_group(ndi.get_group(), ok);
         if (tid == 0) {
             out[0] = (int) sg.get_local_linear_range();
             out[1] = all ? 1 : 0;
         }
     }).wait();
}
