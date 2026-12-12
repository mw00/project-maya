// src/kernels/cuda/glmd_guards.cu - glm-dsa wave 9: the device halves of B15.1 (the FP16 activation range guard of
// the prompt path) and B15.2 (mmq_malloc / mmq_zero_gaps of the MMQ expert banks).  The design is in
// include/maya/kernels/glmd_f16_guard.hpp and glmd_mmq_pad.hpp.  In maya_engine on every GPU backend because the
// Maya-owned glm_prefill.cu / glm_fast_path.cu call it.  HIP builds compile the same code (the glm-dsa prompt path runs
// there too).  The guard's auto mode is on for every device, AMD's included: see f16_guard_active.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/kernels/glmd_f16_guard.hpp"
#include "maya/kernels/glmd_mmq_pad.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <utility>
#include <vector>

namespace glmd {

namespace {
std::atomic<uint64_t> g_guard_errors{0};
void guard_error(const char* what) {
    const uint64_t n = g_guard_errors.fetch_add(1, std::memory_order_relaxed);
    if (n < 8) std::fprintf(stderr, "glm f16 guard: %s\n", what);
}
}  // namespace

uint64_t f16_guard_errors() { return g_guard_errors.load(std::memory_order_relaxed); }

namespace {

constexpr int kThreads = 256;
constexpr int kSlots = 16;   // live bindings per stream (a phase uses at most 4: x16, qr16, q16, attn16 / h16)

__dpct_inline__ float block_max(float v, float *sh) {
auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
#pragma unroll
    /* DPCT1108: '__shfl_xor_sync' was migrated with the experimental feature masked sub_group function which may not be supported by all compilers or runtimes. You may need to adjust the code. */
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, o));
    const int lane = item_ct1.get_local_id(2) & 31,
              w = item_ct1.get_local_id(2) >> 5;
    if (lane == 0) sh[w] = v;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < (int)(item_ct1.get_local_range(2) >> 5); ++i)
        m = sycl::fmax(m, sh[i]);
    return m;
}

// one block a row: amax over the row's heads, the scale, and (only when it is not 1) the row again from F32
__dpct_inline__ void guard_rows_kernel(const float *__restrict__ src,
                                       int64_t src_row, int64_t src_head,
                                       int n_head, int K,
                                       sycl::half *__restrict__ dst,
                                       float *__restrict__ scale) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sh =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kThreads / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int64_t t = item_ct1.get_group(2);
    const int n = n_head * K;
    const float* row = src + t * src_row;
    float m = 0.0f;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const int h = i / K, k = i - h * K;
        m = sycl::fmax(m, sycl::fabs(row[h * src_head + k]));
    }
    const float s = f16_guard_scale(block_max(m, sh));
    if (item_ct1.get_local_id(2) == 0) scale[t] = s;
    if (s == 1.0f) return;
    const float inv = 1.0f / s;
    sycl::half *d = dst + t * n;
    for (int i = item_ct1.get_local_id(2); i < n;
         i += item_ct1.get_local_range(2)) {
        const int h = i / K, k = i - h * K;
        d[i] = sycl::vec<float, 1>(row[h * src_head + k] * inv)
                   .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
}

__dpct_inline__ void guard_swiglu_kernel(const float *__restrict__ gate,
                                         const float *__restrict__ up, int n_ff,
                                         float limit,
                                         sycl::half *__restrict__ h16,
                                         float *__restrict__ scale) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &sh =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kThreads / 32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int64_t t = item_ct1.get_group(2), o = t * n_ff;
    float m = 0.0f;
#pragma unroll
    for (int c = item_ct1.get_local_id(2); c < n_ff;
         c += item_ct1.get_local_range(2)) m =
        sycl::fmax(m, sycl::fabs(swiglu_value(gate[o + c], up[o + c], limit)));
    const float s = f16_guard_scale(block_max(m, sh));
    if (item_ct1.get_local_id(2) == 0) scale[t] = s;
    if (s == 1.0f) return;
    const float inv = 1.0f / s;
#pragma unroll
    for (int c = item_ct1.get_local_id(2); c < n_ff;
         c += item_ct1.get_local_range(2)) h16[o + c] =
        sycl::vec<float, 1>(swiglu_value(gate[o + c], up[o + c], limit) * inv)
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

__dpct_inline__ void unscale_kernel(float *__restrict__ Y, int64_t ldy, int n,
                                    const float *__restrict__ scale) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t t = item_ct1.get_group(2);
    const float s = scale[t];
    if (s == 1.0f) return;
    float* y = Y + t * ldy;
#pragma unroll
    for (int c = item_ct1.get_local_id(2); c < n;
         c += item_ct1.get_local_range(2)) y[c] *= s;
}

// ---- the binding table ----------------------------------------------------------------------------------------------

struct Bind {
    const uint16_t* base = nullptr;
    int64_t ld = 0, rows = 0;
    int slot = -1;
    uint64_t order = 0;
};
struct StreamGuard {
    std::vector<Bind> binds;
    float* scales[kSlots] = {};
    int64_t cap[kSlots] = {};
    uint64_t order = 0;
};
std::mutex g_mu;
std::map<std::pair<int, void*>, StreamGuard>& table() {
    static auto* t = new std::map<std::pair<int, void*>, StreamGuard>();   // never destroyed (process-exit order)
    return *t;
}

StreamGuard& of(void* stream) {
    int dev = 0;
    dev = dpct::get_current_device_id();
    return table()[{dev, stream}];
}

// the scales for a new binding of dst (rows T): the slot dst had, else a free one; nullptr when the table is full
float *bind(StreamGuard &G, const uint16_t *dst, int64_t ld, int64_t T,
            bool phase) try {
    if (phase) {
        std::vector<Bind> keep;
        for (const Bind& b : G.binds)
            if (b.base == dst) keep.push_back(b);
        G.binds.swap(keep);
    }
    int slot = -1;
    for (auto it = G.binds.begin(); it != G.binds.end(); ++it)
        if (it->base == dst) {
            slot = it->slot;
            G.binds.erase(it);
            break;
        }
    if (slot < 0) {
        bool used[kSlots] = {};
        for (const Bind& b : G.binds) used[b.slot] = true;
        for (int i = 0; i < kSlots && slot < 0; ++i)
            if (!used[i]) slot = i;
    }
    if (slot < 0) {
        guard_error("more than 16 guarded FP16 buffers live on one stream: this one runs unguarded");
        // MAYA_GLMD_GUARD_DEBUG=1: the live bindings at the first overflows (base, row stride, rows, age) - debug
        static int dumps = 0;
        static const bool dbg = std::getenv("MAYA_GLMD_GUARD_DEBUG") != nullptr;
        if (dbg && dumps < 3) {
            ++dumps;
            std::fprintf(stderr, "glm f16 guard: new %p ld %lld rows %lld phase %d; live:", (const void*) dst,
                         (long long) ld, (long long) T, (int) phase);
            for (const Bind& b : G.binds)
                std::fprintf(stderr, " [%p ld %lld rows %lld slot %d age %llu]", (const void*) b.base, (long long) b.ld,
                             (long long) b.rows, b.slot, (unsigned long long) (G.order - b.order));
            std::fprintf(stderr, "\n");
        }
        return nullptr;
    }
    if (G.cap[slot] < T) {
        if (G.scales[slot] != nullptr)
            sycl::free((void *) G.scales[slot],
                       dpct::get_in_order_queue()); // (synchronises: nothing
                                                    // reads the old scales)
        G.scales[slot] = nullptr;
        G.cap[slot] = 0;
        const int64_t cap = (T + 4095) / 4096 * 4096;
        if (DPCT_CHECK_ERROR(G.scales[slot] = sycl::malloc_device<float>(
                                 (size_t)cap, dpct::get_in_order_queue())) !=
            0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            G.scales[slot] = nullptr;
            guard_error("the scale buffer did not allocate: this buffer runs unguarded");
            return nullptr;
        }
        G.cap[slot] = cap;
    }
    G.binds.push_back(Bind{dst, ld, T, slot, ++G.order});
    return G.scales[slot];
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool launched(const char* what) {
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    if (e == 0) return true;
    guard_error(what);
    return false;
}

}  // namespace

// Auto is on for every device: what decides it is the operand, and the glm-dsa prompt path hands FP16 activations to
// all of its tensor-core products on every backend - cuBLAS / hipBLAS GemmEx with CUDA_R_16F (glmpf::gemm, hgemm_q),
// the absorbed MLA's strided-batched products, hipBLASLt's f16 GEMM - so a row above 65504 turns inf on an Ampere card
// or a Radeon as it does on the V100 (#27016 tied the rule to Volta because llama.cpp feeds F32 activations to FP16
// cuBLAS only there).  Every output stays bit-identical while no row overflows; the cost is one amax pass per FP16
// conversion.  Only glm-dsa calls the guard (glm_prefill_dsa.cu, and glm_prefill.cu behind the arch check).
bool f16_guard_active() { return f16_guard_mode() != 0; }

bool f16_guard_rows(const float* src, int64_t src_row, int64_t src_head, int n_head, int K, int T, uint16_t* dst,
                    void* stream, bool phase) {
    if (T <= 0 || !f16_guard_active()) return true;
    if (src == nullptr || dst == nullptr || n_head <= 0 || K <= 0 || T > 0x7fffffff) {
        guard_error("f16_guard_rows: refused shape");
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    float* sc = bind(of(stream), dst, (int64_t) n_head * K, T, phase);
    if (sc == nullptr) return true;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class guard_rows_kernel_b389d8>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        guard_rows_kernel(src, src_row, src_head, n_head, K,
                                          (sycl::half *)dst, sc);
                    });
    }
    return launched("guard_rows launch");
}

bool f16_guard_swiglu(const float* gate, const float* up, int n_ff, int T, float limit, uint16_t* h16, void* stream) {
    if (T <= 0 || !f16_guard_active()) return true;
    if (gate == nullptr || up == nullptr || h16 == nullptr || n_ff <= 0) {
        guard_error("f16_guard_swiglu: refused shape");
        return false;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    float* sc = bind(of(stream), h16, n_ff, T, false);
    if (sc == nullptr) return true;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};
        dpct::has_capability_or_fail(
            ((sycl::queue *)(maya::gpuport::q_of(stream)))->get_device(),
            {sycl::aspect::fp16});

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class guard_swiglu_kernel_508f78>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        guard_swiglu_kernel(gate, up, n_ff, limit,
                                            (sycl::half *)h16, sc);
                    });
    }
    return launched("guard_swiglu launch");
}

void f16_guard_reset(void* stream) {
    std::lock_guard<std::mutex> lk(g_mu);
    int dev = 0;
    dev = dpct::get_current_device_id();
    const auto it = table().find({dev, stream});
    if (it != table().end()) it->second.binds.clear();
}

namespace {
// the latest binding covering x16 (the caller holds g_mu)
const Bind* covering(StreamGuard& G, const void* x16) {
    const Bind* best = nullptr;
    const uint16_t* p = (const uint16_t*) x16;
    for (const Bind& b : G.binds)
        if (p >= b.base && p < b.base + b.rows * b.ld && (best == nullptr || b.order > best->order)) best = &b;
    return best;
}
}  // namespace

bool f16_guard_after(const void* x16, int64_t ldx, float* Y, int64_t ldy, int n, int T, float beta, void* stream) {
    if (T <= 0 || n <= 0 || x16 == nullptr || !f16_guard_active()) return true;   // (off: no binding is live)
    std::lock_guard<std::mutex> lk(g_mu);
    int dev = 0;
    dev = dpct::get_current_device_id();
    const auto it = table().find({dev, stream});
    if (it == table().end() || it->second.binds.empty()) return true;
    StreamGuard& G = it->second;
    const Bind* b = covering(G, x16);
    if (b == nullptr) return true;
    const int64_t d = (const uint16_t*) x16 - b->base;
    if (d % b->ld != 0 || (ldx != b->ld && T > 1)) {
        guard_error("a guarded FP16 operand read off its rows (unscaled)");
        return false;
    }
    const int64_t r0 = d / b->ld;
    if (r0 + T > b->rows) {
        guard_error("a guarded FP16 operand read past its rows (unscaled)");
        return false;
    }
    if (beta != 0.0f) {
        guard_error("a guarded FP16 operand in a GEMM with beta != 0 (unscaled)");
        return false;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->submit([&](sycl::handler &cgh) {
                const float *G_scales_b_slot_r0_ct3 = G.scales[b->slot] + r0;

                cgh.parallel_for<dpct_kernel_name<class unscale_kernel_f9f68b>>(
                    sycl::nd_range<3>(sycl::range(1, 1, T) *
                                          sycl::range(1, 1, kThreads),
                                      sycl::range(1, 1, kThreads)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        unscale_kernel(Y, ldy, n, G_scales_b_slot_r0_ct3);
                    });
            });
    }
    return launched("unscale launch");
}

const float* f16_guard_scales_for(const void* x16, void* stream) {
    std::lock_guard<std::mutex> lk(g_mu);
    int dev = 0;
    dev = dpct::get_current_device_id();
    const auto it = table().find({dev, stream});
    if (it == table().end()) return nullptr;
    const Bind* b = covering(it->second, x16);
    return b == nullptr ? nullptr : it->second.scales[b->slot] + ((const uint16_t*) x16 - b->base) / b->ld;
}

// ---- B15.2 ----------------------------------------------------------------------------------------------------------

int mmq_malloc(void **p, size_t bytes) try {
    *p = nullptr;
    if (!mmq_pad_on()) return (int)DPCT_CHECK_ERROR(
            *p = (void *)sycl::malloc_device(
                bytes, dpct::get_in_order_queue())); // not glm-dsa: Maya's
                                                     // plain allocation
    void* q = nullptr;
    const dpct::err0 e =
        DPCT_CHECK_ERROR(q = (void *)sycl::malloc_device(
                             mmq_padded(bytes), dpct::get_in_order_queue()));
    /* DPCT1001: The statement could not be removed. */
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) return (int)e;
#if defined(MAYA_USE_HIP)
    // the legacy-stream zeroing must land before the tiers' non-blocking streams copy experts in: Windows' HIP runtime
    // submits legacy-stream work only when the host waits on it (#133), so wait for it here (allocation time only)
    cudaError_t z = cudaMemset(q, 0, mmq_padded(bytes));
    if (z == cudaSuccess) z = cudaStreamSynchronize(nullptr);
#else
    const dpct::err0 z = DPCT_CHECK_ERROR(
        dpct::get_in_order_queue().memset(q, 0, mmq_padded(bytes)).wait());
#endif
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (z != 0) {
        /* DPCT1001: The statement could not be removed. */
        sycl::free((void *) q, dpct::get_in_order_queue());
        return (int) z;
    }
    *p = q;
    return 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool mmq_zero_gaps(void *base, int n, size_t stride, size_t blob, size_t room,
                   void *stream) try {
    if (base == nullptr || n < 0 || !mmq_pad_on()) return true;
    const std::vector<MmqRun> runs = mmq_gap_runs(n, stride, blob, room);
    if (runs.empty()) return true;
    // at most GE + 1 short runs a group: a memset each, on the copy stream before the group's ready event
    for (const MmqRun& r : runs)
        if (DPCT_CHECK_ERROR(maya::gpuport::q_of(stream)->memset(
                (uint8_t *)base + r.off, 0, r.len)) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            guard_error("mmq_zero_gaps memset");
            return false;
        }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace glmd
