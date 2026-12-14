// maya-ds4 on Intel Xe2 (Arc Pro B70): the plain decode step's dense GEMVs (ds4_iq.cu mv(), mv_kernel / mv_rows_kernel
// of one column, Maya-XS's Q6_K attention and shared-expert weights).
#pragma once
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

#define MAYA_DS4_XE_MV 1

namespace maya::sycl_compat::ds4 {

// DS4_XE_MV=0: a plain step's one-column Q6_K GEMVs on mv_nc as before (mv_kernel<Q6_K, 1>, mv_rows_kernel<Q6_K, 1, 2>
// for 8192 rows and more); default on: ds4_iq.cu's xe_mv1_kernel, the same sums in the same order (the same bits).
// Measured on one B70 at Maya-XS's shapes: mv_rows_kernel<Q6_K, 1, 2> (wq_b, head) spills 448
// bytes in SIMD32 at 128 registers; mv_kernel copies its 640-byte job argument to private memory in every thread.
inline bool xe_mv_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_MV");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// DS4_XE_REPACK=0: a dense Q6_K matrix stays in ggml's blocks.  Default on: each one re-packed on the host at load
// (ds4_model.cu mat_bf16, iq::repack_q6k), the same bytes by sub-block - every lane of a sub-group reads its sub-block as
// one 16, one 8 and two 2-byte loads, the 32 lanes 512 contiguous bytes - and typed iq::kQ6_KX: ds4_iq.cu's
// xe_mvx_kernel<NC> (every column count) and f16x_rows_kernel read it, the same sums in the same order (the same bits).
// Measured on one B70: the one-column product at the coalesced-read floor.
inline bool xe_repack_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_REPACK");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

// DS4_XE_MVJOB=1: ds4_gguf.cu's q8_mv_kernel takes its jobs as XeQ8Jobs (8 x 64 bytes) in place of BfJobs (8 x 88),
// the same kernel body (the same bits).  Default off: no gain measured (MAYA_SYCL_PROF=2, a plain token's 12 launches
// 1.20 against 1.22 ms).
inline bool xe_mvjob_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_MVJOB");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

// DS4_XE_MV_TRACE=1 (a developer's tool): every iq::mv launch's jobs counted by (type, k, n, columns, jobs), a line
// each on stderr at the end ("xemv\t<count>\t<type> k n ncol nj\t<job shapes>")
inline bool xe_mv_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_MV_TRACE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
struct XeMvTrace {
    std::mutex m;
    std::map<std::string, unsigned long long> n;
    ~XeMvTrace() {
        for (const auto& [k, c] : n) std::fprintf(stderr, "xemv\t%llu\t%s\n", c, k.c_str());
    }
};
inline XeMvTrace& xe_mv_trace_rows() {
    static XeMvTrace t;
    return t;
}
template <class Jobs>
inline void xe_mv_trace(const Jobs& J, int nj, int max_n, int max_c) {
    std::string k = "nj " + std::to_string(nj) + " max_n " + std::to_string(max_n) + " max_c " + std::to_string(max_c) + "\t";
    for (int i = 0; i < nj; ++i)
        k += "[t" + std::to_string(J.j[i].type) + " k" + std::to_string(J.j[i].k) + " n" + std::to_string(J.j[i].n) +
             " c" + std::to_string(J.j[i].ncol) + " ld" + std::to_string(J.j[i].ld) + " al" +
             std::to_string((unsigned) ((uintptr_t) J.j[i].w & 63u)) + "]";
    XeMvTrace& t = xe_mv_trace_rows();
    std::lock_guard<std::mutex> lk(t.m);
    ++t.n[k];
}

}  // namespace maya::sycl_compat::ds4
