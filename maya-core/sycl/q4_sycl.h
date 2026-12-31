// Project Maya - Maya-Core
//
// q4_sycl.h - the SYCL half of the portability layer. maya-core/gpu/q4_gpu.h includes it when the compiler runs
// with -fsycl (icpx / icx, DPC++). Our own thin layer over standard SYCL 2020 (no vendor extension; not
// include/maya/sycl_compat): the work-item object the kernel bodies take, the sub-group width and the launch helpers.
// A SYCL source in this directory includes the kernel bodies of maya-core/gpu/ and launches them with q4s_range and
// a q4s_lds_acc; the rules are in docs/maya-core/GPU_DESIGN.md, section 5.
#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

// Q4_SYCL_SG: the sub-group width every kernel is compiled for; each kernel pins it with Q4S_KERNEL(NT) below.
// 16 by default (every Intel Xe GPU has it, and Xe2 has nothing narrower), or 32 (-DQ4_SYCL_SG=32).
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

// The attributes of every SYCL kernel (the entry template of docs/maya-core/GPU_DESIGN.md 5.1), written after the
// kernel lambda's parameter list:
//   template <int NT> class q4s_k_rmsnorm;  // the kernel's name, for q4s_check_kernel
//   h.parallel_for<q4s_k_rmsnorm<NT>>(q4s_range(n_rows, 1, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) { ... });
// - reqd_sub_group_size: the sub-group width the bodies were compiled for (Q4_WARP of q4_gpu.h);
// - reqd_work_group_size(1, 1, NT): the work-group size NT of the body (at most Q4_NT_MAX = 512), so the compiler
//   allocates registers for NT items, and a launch of any other size is an error;
// - device_has(): the kernel needs no optional device aspect, fp64 in particular. icpx then rejects any double in
//   the kernel, a literal such as 0.5 included, at compile time (-Wsycl-aspect-mismatch, an error with -Werror),
//   instead of an Arc A770 (no FP64) rejecting the kernel at run time.
#define Q4S_KERNEL(NT) \
    [[sycl::reqd_sub_group_size(Q4_SYCL_SG), sycl::reqd_work_group_size(1, 1, NT), sycl::device_has(sycl::aspect::fp16)]]

// Intel Xe1 / Alchemist (acm_g10/g11/g12) XMX joint_matrix<8, 8, 16> kernels require sub-group size 8.
// Keep Q4S_KERNEL(NT) and q4s_probe strictly at Q4_SYCL_SG (16) so Xe1 TUs never poison shared kernels (#1647).
#define Q4S_KERNEL_XE1(NT) \
    [[sycl::reqd_sub_group_size(8), sycl::reqd_work_group_size(1, 1, NT), sycl::device_has(sycl::aspect::fp16)]]

// Force-inline attribute for SYCL device helpers that invoke joint_matrix / cooperative-matrix builtins:
// older Intel ocloc / IGC releases (e.g. 24.52) only lower SPV_KHR_cooperative_matrix calls inside the
// top-level kernel body and fail with undefined references when a helper is left out-of-line.
#if defined(_MSC_VER)
#    define Q4S_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#    define Q4S_ALWAYS_INLINE __attribute__((always_inline)) inline
#else
#    define Q4S_ALWAYS_INLINE inline
#endif

// Kernel wrapper carrying the same sub-group, work-group and device_has(fp16) guarantees as Q4S_KERNEL(NT), plus
// Intel's large-GRF (256-register) compile-time property when supported by the SYCL compiler.
#if defined(SYCL_EXT_INTEL_GRF_SIZE) && defined(SYCL_EXT_ONEAPI_PROPERTIES)
template <int NT, class F>
struct q4s_grf256_fn {
    F fn;
    void operator()(sycl::nd_item<3> ndi) const { fn(ndi); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ex = sycl::ext::oneapi::experimental;
        return ex::properties{ex::sub_group_size<Q4_SYCL_SG>, ex::work_group_size<1, 1, NT>,
                              ex::device_has<sycl::aspect::fp16>,
                              sycl::ext::intel::experimental::grf_size<256>};
    }
};
template <int NT, class F>
inline q4s_grf256_fn<NT, F> q4s_make_grf256(F fn) {
    return q4s_grf256_fn<NT, F>{fn};
}
#    define Q4S_KERNEL_GRF256(NT, ...) q4s_make_grf256<NT>(__VA_ARGS__)
#else
template <int NT, class F>
struct q4s_grf256_fn {
    F fn;
    void operator()(sycl::nd_item<3> ndi) const Q4S_KERNEL(NT) { fn(ndi); }
};
template <int NT, class F>
inline q4s_grf256_fn<NT, F> q4s_make_grf256(F fn) {
    return q4s_grf256_fn<NT, F>{fn};
}
#    define Q4S_KERNEL_GRF256(NT, ...) q4s_make_grf256<NT>(__VA_ARGS__)
#endif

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

inline size_t q4s_lds_alloc_bytes(size_t bytes) {
    return (bytes / sizeof(sycl::float4) + 1u) * sizeof(sycl::float4);
}

// Parse an unsigned 64-bit integer from decimal or 0x-prefixed hex (no `long` types: kernel rule R10).
inline bool q4s_parse_u64(const char * s, uint64_t & out) {
    if (s == nullptr || s[0] == '\0') {
        return false;
    }
    while (*s == ' ' || *s == '\t') {
        ++s;
    }
    if (*s == '\0') {
        return false;
    }
    uint64_t base = 10u;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) {
        base = 16u;
        s += 2;
        if (*s == '\0') {
            return false;
        }
    }
    uint64_t val = 0u;
    bool     any = false;
    while (*s != '\0') {
        uint32_t d = 16u;
        if (*s >= '0' && *s <= '9') {
            d = static_cast<uint32_t>(*s - '0');
        } else if (base == 16u && *s >= 'a' && *s <= 'f') {
            d = static_cast<uint32_t>(*s - 'a' + 10);
        } else if (base == 16u && *s >= 'A' && *s <= 'F') {
            d = static_cast<uint32_t>(*s - 'A' + 10);
        } else {
            break;
        }
        if (d >= base) {
            break;
        }
        any = true;
        if (val > (UINT64_MAX - d) / base) {
            val = UINT64_MAX;
        } else {
            val = val * base + d;
        }
        ++s;
    }
    if (!any) {
        return false;
    }
    out = val;
    return true;
}

// Dynamic SLM cap (#1927): query sycl::info::device::local_mem_size and honor MAYA_SYCL_SLM_CAP_BYTES
// for deterministic tight-SLM fallback verification on Arc hardware.
inline uint64_t q4s_slm_cap_bytes(const sycl::device & dev) {
    uint64_t hw = 0u;
    try {
        hw = static_cast<uint64_t>(dev.get_info<sycl::info::device::local_mem_size>());
    } catch (const sycl::exception &) {
        hw = 32768u;
    }
    if (hw == 0u) {
        hw = 32768u;
    }
    uint64_t env_cap = 0u;
    if (q4s_parse_u64(std::getenv("MAYA_SYCL_SLM_CAP_BYTES"), env_cap) && env_cap > 0u && env_cap < hw) {
        return env_cap;
    }
    return hw;
}

inline uint64_t q4s_slm_cap_bytes(const sycl::queue & q) {
    return q4s_slm_cap_bytes(q.get_device());
}

inline bool q4s_slm_fits(const sycl::queue & q, size_t bytes) {
    return static_cast<uint64_t>(q4s_lds_alloc_bytes(bytes)) <= q4s_slm_cap_bytes(q);
}

inline unsigned char * q4s_lds_ptr(const q4s_lds_acc & a) {
    return reinterpret_cast<unsigned char *>(a.get_multi_ptr<sycl::access::decorated::no>().get());
}

// The device check of q4_gpu.h's rules (the SYCL twin of q4g_probe_kernel): out[0] = the sub-group width the device
// runs for a kernel pinned to Q4_SYCL_SG; out[1] = 1 when every item of a 64-item work-group is lane tid % Q4_SYCL_SG
// of sub-group tid / Q4_SYCL_SG (sub-groups are consecutive items), else 0. `out` is USM memory of two ints.
class q4s_k_probe;

inline void q4s_probe(sycl::queue & q, int * out) {
    q.parallel_for<q4s_k_probe>(q4s_range(1, 1, 1, 64), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(64) {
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

// At context creation, once for every kernel the backend launches (the SYCL twin of q4g_check_kernel): the device
// must accept the kernel (its sub-group size and work-group size, no missing aspect) and run a work-group of nt items
// of it with the registers it was compiled with. Name is the kernel's name type (parallel_for<Name>). Building the
// kernel for the device here also moves any JIT compile to context creation.
template <class Name>
inline void q4s_check_kernel(sycl::queue & q, size_t nt, const char * what) {
    const sycl::device dev = q.get_device();
    if (!sycl::is_compatible<Name>(dev)) {
        throw std::runtime_error(std::string("q4s_check_kernel: ") + what + " cannot run on " +
                                 dev.get_info<sycl::info::device::name>());
    }
    const sycl::kernel_id id = sycl::get_kernel_id<Name>();
    const auto bundle = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev}, {id});
    const size_t max  = bundle.get_kernel(id).template get_info<sycl::info::kernel_device_specific::work_group_size>(dev);
    if (max < nt) {
        throw std::runtime_error(std::string("q4s_check_kernel: ") + what + " runs at most " + std::to_string(max) +
                                 " items per work-group on " + dev.get_info<sycl::info::device::name>() + ", not " +
                                 std::to_string(nt));
    }
}
