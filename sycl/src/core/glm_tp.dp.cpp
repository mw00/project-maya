// src/core/glm_tp.cu - GLM tensor parallel (MAYA_GLM_TP=N, opt-in): the members, the host all-reduce, the cuts.
//
// The members are Glm5Models on GPUs of one kind.  Each loads EVERY layer with a slice of it: heads [h0, h1) of the
// KDA mixer (q/k/v rows, conv channels, gates, beta, the recurrent state) and of the MLA mixer (q_b rows, k_b/v_b
// heads), the output projections' matching columns, FFN width [f0, f1) of each layer's routed experts, shared expert
// and dense FFN (gate/up rows, down columns), and a copy of the rest (the hyper-connections, the router, the MLA
// latent and the DSA indexer, the norms).  Member 0 drives: a token is queued on every member at once by one thread a
// member, each member's mixer part and FFN part (n_embd floats) go to pinned host memory with a flag, the driver's
// thread adds them IN MEMBER ORDER and releases the sum, which every member reads back into the same buffer - so the
// members' residual copies stay identical bit for bit and every run gives the same tokens.  Member 0 also holds the
// head.  This version: GLM-5.3-Flash GGUF packs, every expert slice in VRAM, the token path only (prompts too).
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_doorbell.hpp"
#include "maya/sycl_queue.hpp"
#include "glm_fast_state.hpp"
#include "glm_residual.hpp"
#include "maya/core/glm_model.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/glm_v100.hpp"

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>
#include <vector>
#include <time.h>

#include <cmath>

namespace maya::core {

namespace {
constexpr size_t kLine = 16;   // flags 64 bytes apart (unsigned)
inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void cpu_relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
}

// a member's part (n4 float4s) into the host's slot, then its flag = v once every value is out
__dpct_inline__ void tp_publish_kernel(const sycl::float4 *__restrict__ src,
                                       sycl::float4 *dst, int n4,
                                       unsigned *flag, unsigned v) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < n4;
         i += item_ct1.get_local_range(2)) maya::gpuport::sys_store_mapped(dst + i, src[i]);
    /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (item_ct1.get_local_id(2) == 0) {
        maya::gpuport::sys_store_mapped((unsigned *)flag, v);
        /* DPCT1078: Consider replacing memory_order::acq_rel with memory_order::seq_cst for correctness if strong memory order restrictions are needed. */
        sycl::atomic_fence(sycl::memory_order::acq_rel,
                           sycl::memory_scope::system);
    }
}
// once the host's fin flag reaches v (wrapping compare; given up after ~2^37 cycles), the sum into dst
__dpct_inline__ void tp_pull_kernel(const unsigned *fin, unsigned v,
                                    float *__restrict__ dst, const float *src,
                                    int n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (item_ct1.get_local_id(2) == 0) {
        unsigned int wait_spins = 0;
        while ((int) (maya::gpuport::sys_load((const unsigned *)fin) - v) < 0)
            if (++wait_spins > maya::gpuport::wait_reads()) break;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const volatile float* s = src;
#pragma unroll
    for (int i = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         i < n; i += item_ct1.get_group_range(2) * item_ct1.get_local_range(2))
        dst[i] = maya::gpuport::sys_load_mapped((const float *)&s[i]);
}
}  // namespace

// The host side of a group: the mapped slots and flags, the members' enqueue threads, the counters.
struct GlmTpGroup {
    int n = 0;
    size_t E = 0, stride = 0;
    float* part = nullptr;      // n x stride (mapped, pinned)
    float* sum = nullptr;       // stride
    unsigned* flags = nullptr;  // n x kLine
    unsigned* fin = nullptr;    // kLine
    unsigned seq = 0;
    bool broken = false;
    std::atomic<int> fails{0};
    // the crew: one thread a member, each running job(i) per token
    std::vector<std::thread> th;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    std::function<void(int)> job;
    unsigned gen = 0;
    int left = 0;
    bool quit = false;
    // MAYA_GLM_TP_PROF: per token, the driver's wait for the members' parts and its sums
    bool prof = false;
    double t_tok = 0, t_wait = 0, t_sum = 0, t_last = 0;
    uint64_t n_tok = 0, n_ar = 0;
    // Volta direct GPU-to-GPU P2P all-reduce + sharded head gather (sm_70 only, tested at load)
    bool p2p_on = false;
    bool shard_head = false;
    bool pf_ar_f32 = false;
    int pf_slice_cap = 0;
    std::vector<int> devs;
    float* p2p_recv[8] = {};
    unsigned* p2p_flag[8] = {};
    unsigned* p2p_seq[8] = {};
    void* pf_rs[8] = {};
    void* pf_ag[8] = {};
    void* pf_src[8] = {};
    unsigned* pf_flag[8] = {};
    unsigned* pf_seq[8] = {};
    unsigned pf_host_seq[8] = {};
    dpct::event_ptr ev_head[8] = {};

    bool init_p2p(const std::vector<int> &dev_list) try {
        if (const char* v = getenv("MAYA_GLM_TP_P2P"); v != nullptr && std::atoi(v) == 0) return false;
        if (!maya::kernels::glm_v100::compiled() || (int) dev_list.size() != n || n < 2 || n > 8) return false;
        for (int d : dev_list)
            if (!maya::kernels::glm_v100::is_sm70_device(d)) return false;
        devs = dev_list;
        // Enable bidirectional peer access on every directed pair.
        for (int i = 0; i < n; ++i) {
            /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(devs[(size_t)i]);
            for (int j = 0; j < n; ++j) {
                if (i == j) continue;
                int can = 0;
                if (DPCT_CHECK_ERROR(
                        can = dpct::get_device(devs[(size_t)i])
                                  .ext_oneapi_can_access_peer(dpct::get_device(
                                      devs[(size_t)j]))) != 0 ||
                    !can) {
                    destroy_p2p();
                    return false;
                }
                const dpct::err0 e = DPCT_CHECK_ERROR(
                    dpct::get_current_device().ext_oneapi_enable_peer_access(
                        dpct::get_device(devs[(size_t)j])));
                if (e != 0 && e != 704) {
                    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                    (void)0;
                    destroy_p2p();
                    return false;
                }
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                (void)0;
            }
        }
        pf_ar_f32 = getenv("MAYA_GLM_TP_PF_AR_F32") != nullptr && std::atoi(getenv("MAYA_GLM_TP_PF_AR_F32")) != 0;
        pf_slice_cap = (4096 + n - 1) / n;  // covers up to T=4096 chunks
        const size_t pf_elem_bytes = pf_ar_f32 ? sizeof(float) : sizeof(uint16_t);
        const size_t pf_buf_bytes = (size_t) 2 * (size_t) n * (size_t) pf_slice_cap * E * pf_elem_bytes;
        const size_t pf_src_bytes = pf_ar_f32 ? 0 : (size_t) 4096 * E * sizeof(uint16_t);
        for (int i = 0; i < n; ++i) {
            /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(devs[(size_t)i]);
            if (DPCT_CHECK_ERROR(p2p_recv[i] = (float *)sycl::malloc_device(
                                     sizeof(float) * 4 * (size_t)n * stride,
                                     dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(
                    p2p_flag[i] = (unsigned int *)sycl::malloc_device(
                        sizeof(unsigned) * 4 * (size_t)n * kLine,
                        dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(p2p_seq[i] = sycl::malloc_device<unsigned int>(
                                     1, dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(
                    pf_rs[i] = (void *)sycl::malloc_device(
                        pf_buf_bytes, dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(
                    pf_ag[i] = (void *)sycl::malloc_device(
                        pf_buf_bytes, dpct::get_in_order_queue())) != 0 ||
                (pf_src_bytes > 0 &&
                 DPCT_CHECK_ERROR(
                     pf_src[i] = (void *)sycl::malloc_device(
                         pf_src_bytes, dpct::get_in_order_queue())) != 0) ||
                DPCT_CHECK_ERROR(
                    pf_flag[i] = (unsigned int *)sycl::malloc_device(
                        sizeof(unsigned) * 4 * (size_t)n * kLine,
                        dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(pf_seq[i] = sycl::malloc_device<unsigned int>(
                                     1, dpct::get_in_order_queue())) != 0 ||
                DPCT_CHECK_ERROR(ev_head[i] = new sycl::event()) != 0) {
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                (void)0;
                destroy_p2p();
                return false;
            }
            pf_host_seq[i] = 0;
            dpct::get_in_order_queue()
                .memset(p2p_recv[i], 0, sizeof(float) * 4 * (size_t)n * stride)
                .wait();
            dpct::get_in_order_queue()
                .memset(p2p_flag[i], 0,
                        sizeof(unsigned) * 4 * (size_t)n * kLine)
                .wait();
            dpct::get_in_order_queue()
                .memset(p2p_seq[i], 0, sizeof(unsigned))
                .wait();
            dpct::get_in_order_queue()
                .memset(pf_flag[i], 0, sizeof(unsigned) * 4 * (size_t)n * kLine)
                .wait();
            dpct::get_in_order_queue()
                .memset(pf_seq[i], 0, sizeof(unsigned))
                .wait();
            dpct::get_current_device().queues_wait_and_throw();
        }
        // Startup P2P integrity check: 8 consecutive all-reduces wrapping all 4 ring slots twice.
        std::vector<float*> tbuf((size_t) n, nullptr);
        std::vector<dpct::queue_ptr> tst((size_t)n,
                                         &dpct::get_in_order_queue());
        bool ok = true;
        for (int i = 0; i < n && ok; ++i) {
            /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(devs[(size_t)i]);
            if (DPCT_CHECK_ERROR(tbuf[(size_t)i] = sycl::malloc_device<float>(
                                     E, dpct::get_in_order_queue())) != 0 ||
                /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
                DPCT_CHECK_ERROR(
                    tst[(size_t)i] =
                        dpct::get_current_device().create_queue(true)) != 0) {
                ok = false;
            }
        }
        if (ok) {
            std::vector<float> h(E);
            double t_ar = 0.0;
            for (int it = 0; it < 8 && ok; ++it) {
                for (int i = 0; i < n; ++i) {
                    for (size_t k = 0; k < E; ++k) h[k] = (float) (i + 1) * 100.0f + (float) it * 7.0f + (float) (k & 255) * 0.25f;
                    /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(devs[(size_t)i]);
                    dpct::get_in_order_queue()
                        .memcpy(tbuf[(size_t)i], h.data(), sizeof(float) * E)
                        .wait();
                }
                const double ta = now_s();
                for (int i = 0; i < n; ++i) {
                    /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(devs[(size_t)i]);
                    maya::kernels::glm_v100::TpArDesc desc = make_ar_desc(i);
                    if (!maya::kernels::glm_v100::tp_ar_f32(desc, tbuf[(size_t) i], tst[(size_t) i])) ok = false;
                }
                for (int i = 0; i < n; ++i) {
                    /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
                    dpct::select_device(devs[(size_t)i]);
                    if (DPCT_CHECK_ERROR(tst[(size_t)i]->wait()) != 0) ok =
                        false;
                }
                t_ar += now_s() - ta;
                if (ok) {
                    for (int i = 0; i < n && ok; ++i) {
                        /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
                        dpct::select_device(devs[(size_t)i]);
                        dpct::get_in_order_queue()
                            .memcpy(h.data(), tbuf[(size_t)i],
                                    sizeof(float) * E)
                            .wait();
                        for (size_t k = 0; k < E; ++k) {
                            float exp_v = 0.0f;
                            for (int r = 0; r < n; ++r)
                                exp_v += (float) (r + 1) * 100.0f + (float) it * 7.0f + (float) (k & 255) * 0.25f;
                            if (h[k] != exp_v) { ok = false; break; }
                        }
                    }
                }
            }
            if (ok && t_ar > 0.5) {
                std::fprintf(stderr, "glm tp: Volta P2P self-test too slow (%.1f ms for 8 passes) - falling back\n", t_ar * 1e3);
                ok = false;
            }
        }
        for (int i = 0; i < n; ++i) {
            /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(devs[(size_t)i]);
            if (tbuf[(size_t)i])
                sycl::free(tbuf[(size_t)i], dpct::get_in_order_queue());
            if (tst[(size_t)i]) dpct::get_current_device().destroy_queue(
                tst[(size_t)i]);
            if (ok) {
                dpct::get_in_order_queue()
                    .memset(p2p_flag[i], 0,
                            sizeof(unsigned) * 4 * (size_t)n * kLine)
                    .wait();
                dpct::get_in_order_queue()
                    .memset(p2p_seq[i], 0, sizeof(unsigned))
                    .wait();
                dpct::get_current_device().queues_wait_and_throw();
            }
        }
        /* DPCT1093: The "devs[0]" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(devs[0]);
        if (!ok) {
            std::fprintf(stderr, "glm tp: Volta P2P all-reduce self-test failed - falling back to host all-reduce\n");
            destroy_p2p();
            return false;
        }
        p2p_on = true;
        shard_head = getenv("MAYA_GLM_TP_SHARD_HEAD") == nullptr || std::atoi(getenv("MAYA_GLM_TP_SHARD_HEAD")) != 0;
        std::fprintf(stderr, "glm tp: Volta P2P all-reduce verified (8/8 ring passes, %s prefill AR, %s head)\n",
                     pf_ar_f32 ? "F32" : "BF16", shard_head ? "sharded" : "rank-0");
        return true;
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }

    maya::kernels::glm_v100::TpArDesc make_ar_desc(int rank) const {
        maya::kernels::glm_v100::TpArDesc d{};
        for (int i = 0; i < n; ++i) {
            d.peer_recv[i] = p2p_recv[i];
            d.peer_flag[i] = p2p_flag[i];
        }
        d.d_seq = p2p_seq[rank];
        d.rank = rank;
        d.n = n;
        d.n_elem = (int) E;
        d.stride = (int) stride;
        return d;
    }

    maya::kernels::glm_v100::TpArRowsDesc make_pf_ar_desc(int rank) {
        maya::kernels::glm_v100::TpArRowsDesc d{};
        for (int i = 0; i < n; ++i) {
            d.peer_rs[i] = pf_rs[i];
            d.peer_ag[i] = pf_ag[i];
            d.peer_flag[i] = pf_flag[i];
            d.peer_dev[i] = devs[(size_t) i];
        }
        d.local_src = pf_src[rank];
        d.d_seq = pf_seq[rank];
        d.rank = rank;
        d.n = n;
        d.E = (int) E;
        d.slice_cap = pf_slice_cap;
        d.slot = (int) (pf_host_seq[rank]++ & 1u);
        d.use_f32 = pf_ar_f32;
        return d;
    }

    void destroy_p2p() {
        for (int i = 0; i < (int) devs.size() && i < 8; ++i) {
            /* DPCT1093: The "devs[(size_t) i]" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(devs[(size_t)i]);
            if (p2p_recv[i])
                sycl::free((void *) p2p_recv[i], dpct::get_in_order_queue());
            if (p2p_flag[i])
                sycl::free((void *) p2p_flag[i], dpct::get_in_order_queue());
            if (p2p_seq[i]) sycl::free((void *) p2p_seq[i], dpct::get_in_order_queue());
            if (pf_rs[i]) sycl::free((void *) pf_rs[i], dpct::get_in_order_queue());
            if (pf_ag[i]) sycl::free((void *) pf_ag[i], dpct::get_in_order_queue());
            if (pf_src[i]) sycl::free((void *) pf_src[i], dpct::get_in_order_queue());
            if (pf_flag[i]) sycl::free((void *) pf_flag[i], dpct::get_in_order_queue());
            if (pf_seq[i]) sycl::free((void *) pf_seq[i], dpct::get_in_order_queue());
            if (ev_head[i]) dpct::destroy_event(ev_head[i]);
            p2p_recv[i] = nullptr;
            p2p_flag[i] = p2p_seq[i] = pf_flag[i] = pf_seq[i] = nullptr;
            pf_rs[i] = pf_ag[i] = pf_src[i] = nullptr;
            ev_head[i] = nullptr;
        }
        p2p_on = false;
        shard_head = false;
    }

    bool init(int n_members, size_t n_embd, std::string& err) {
        n = n_members;
        E = n_embd;
        stride = (E + 63) & ~(size_t) 63;
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        const unsigned fl = 0 | 0;
        if (DPCT_CHECK_ERROR(part = (float *)sycl::malloc_host(
                                 sizeof(float) * stride * (size_t)n,
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(sum = sycl::malloc_host<float>(
                                 stride, dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(flags = (unsigned int *)sycl::malloc_host(
                                 sizeof(unsigned) * kLine * (size_t)n,
                                 dpct::get_in_order_queue())) != 0 ||
            DPCT_CHECK_ERROR(fin = sycl::malloc_host<unsigned int>(
                                 kLine, dpct::get_in_order_queue())) != 0) {
            err = "glm tp: the host all-reduce buffers did not allocate";
            return false;
        }
        std::memset(part, 0, sizeof(float) * stride * (size_t) n);
        std::memset(sum, 0, sizeof(float) * stride);
        std::memset(flags, 0, sizeof(unsigned) * kLine * (size_t) n);
        std::memset(fin, 0, sizeof(unsigned) * kLine);
        prof = getenv("MAYA_GLM_TP_PROF") != nullptr;
        for (int i = 0; i < n; ++i)
            th.emplace_back([this, i] {
                unsigned seen = 0;
                std::unique_lock<std::mutex> lk(mu);
                for (;;) {
                    cv.wait(lk, [&] { return quit || gen != seen; });
                    if (quit) return;
                    seen = gen;
                    const std::function<void(int)> f = job;
                    lk.unlock();
                    f(i);
                    lk.lock();
                    if (--left == 0) done_cv.notify_all();
                }
            });
        return true;
    }
    void start(const std::function<void(int)>& f) {
        std::lock_guard<std::mutex> lk(mu);
        job = f;
        left = n;
        ++gen;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        done_cv.wait(lk, [&] { return left == 0; });
    }
    // the driver's side of one all-reduce: every member's part (in member order), their sum, fin = v.  false: a member
    // failed or nothing came for a minute - every member's wait is let go (its later kernels then run on garbage, the
    // group is broken and refuses further tokens)
    bool reduce(unsigned v) {
        const double t0 = prof ? now_s() : 0.0;
        const double give_up = now_s() + 60.0;
        for (int j = 0; j < n; ++j) {
            const volatile unsigned* f = flags + (size_t) j * kLine;
            for (long spin = 0; (int) (*f - v) < 0; ++spin) {
                cpu_relax();
                if ((spin & 0xfff) == 0xfff && (fails.load() > 0 || now_s() > give_up)) {
                    *(volatile unsigned*) fin = v + 0x40000000u;
                    broken = true;
                    return false;
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        const double t1 = prof ? now_s() : 0.0;
        for (size_t i = 0; i < E; ++i) {
            float s = part[i];
            for (int j = 1; j < n; ++j) s += part[(size_t) j * stride + i];
            sum[i] = s;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) fin = v;
        if (prof) {
            const double t2 = now_s();
            t_wait += t1 - t0;
            t_sum += t2 - t1;
            ++n_ar;
        }
        return true;
    }
    void destroy() {
        {
            std::lock_guard<std::mutex> lk(mu);
            quit = true;
            cv.notify_all();
        }
        for (auto& t : th) t.join();
        th.clear();
        destroy_p2p();
        for (void* p : {(void*) part, (void*) sum, (void*) flags, (void*) fin})
            if (p != nullptr) sycl::free((void *) p, dpct::get_in_order_queue());
        part = sum = nullptr;
        flags = fin = nullptr;
    }
};

bool Glm5Model::tp_p2p_on() const { return tpg_ != nullptr && tpg_->p2p_on; }

// ---------------------------------------------------------------- the cuts
Glm5Model::TpCut Glm5Model::tp_cut(const std::string& n) const {
    TpCut c;
    if (!tp_on()) return c;
    if (n == "output_norm.weight") {
        if (!tp_.head) c.mode = 3;
        return c;
    }
    if (n == "output.weight") {
        if (!tp_.head) c.mode = 3;
        else if (tp_.v1 > tp_.v0 && (tp_.v0 > 0 || tp_.v1 < g_.n_vocab)) {
            c.mode = 1;
            c.a0 = tp_.v0;
            c.a1 = tp_.v1;
        }
        return c;
    }
    if (n.rfind("blk.", 0) != 0) return c;
    const int il = std::atoi(n.c_str() + 4);
    if (il < 0 || il >= g_.n_layers || il >= (int) tp_.f0.size()) return c;
    const std::string s = n.substr(n.find('.', 4) + 1);
    const int64_t h0 = tp_.h0, h1 = tp_.h1, f0 = tp_.f0[(size_t) il], f1 = tp_.f1[(size_t) il];
    const auto rows = [&](int64_t a, int64_t b) { c.mode = 1, c.a0 = a, c.a1 = b; };
    const auto cols = [&](int64_t a, int64_t b) { c.mode = 2, c.a0 = a, c.a1 = b; };
    if (s == "ffn_gate.weight" || s == "ffn_up.weight" || s == "ffn_gate_shexp.weight" || s == "ffn_up_shexp.weight")
        rows(f0, f1);
    else if (s == "ffn_down.weight" || s == "ffn_down_shexp.weight")
        cols(f0, f1);
    else if (g_.is_recr(il)) {   // KDA: heads of kda_head_dim channels
        const int64_t D = g_.kda_head_dim;
        if (s == "attn_q.weight" || s == "attn_k.weight" || s == "attn_v.weight" || s == "ssm_f_b.weight" ||
            s == "ssm_g_b.weight" || s.rfind("ssm_conv1d_", 0) == 0)
            rows(h0 * D, h1 * D);
        else if (s == "ssm_dt.bias")
            cols(h0 * D, h1 * D);
        else if (s == "ssm_beta.weight")
            rows(h0, h1);
        else if (s == "ssm_a")
            cols(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * D, h1 * D);
    } else {   // MLA: q_b's heads of qk_nope rows, k_b / v_b one block a head (their last dimension), out's columns
        if (s == "attn_q_b.weight")
            rows(h0 * g_.qk_nope, h1 * g_.qk_nope);
        else if (s == "attn_k_b.weight" || s == "attn_v_b.weight")
            rows(h0, h1);
        else if (s == "attn_output.weight")
            cols(h0 * g_.v_head, h1 * g_.v_head);
    }
    return c;
}

void glmfast::tp_compact(uint8_t* b, const Glm5Model::FastState::Layer& Ly, int n_embd) {
    if (Ly.ff <= 0) return;
    const size_t gu_row = Ly.gu_bytes / (size_t) Ly.ff;
    std::memmove(b, b + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    std::memmove(b + Ly.gu_bytes, b + Ly.src_gu + (size_t) Ly.f0 * gu_row, Ly.gu_bytes);
    const size_t o = Ly.f0 > 0 ? gf::row_bytes(Ly.d_type, Ly.f0) : 0;
    for (int r = 0; r < n_embd; ++r)
        std::memmove(b + Ly.down_off + (size_t) r * Ly.d_row, b + 2 * Ly.src_gu + (size_t) r * Ly.src_d_row + o, Ly.d_row);
}

// ---------------------------------------------------------------- the plan
// Heads: equal shares in units an output projection's quant blocks allow (the last members take the odd ones - member 0
// holds the head).  FFN width per layer: equal shares of the down projection's blocks; where they do not divide, the
// short shares go to the members holding the most bytes so far (the head counted), so the experts spread evenly.
bool Glm5Model::tp_plan(const std::string& pack_dir, int n, std::vector<TpSlice>& out, std::string& err,
                        bool shard_head, double* max_member_bytes) {
    const Glm5Geometry& g = g_;
    if (g.arch == GlmArch::GlmDsa || !g.mhc()) {
        err = "glm tp: tensor parallel covers GLM-5.3-Flash for now (not this architecture)";
        return false;
    }
    if (g.n_shared != 1) {
        err = "glm tp: one shared expert expected, the model has " + std::to_string(g.n_shared);
        return false;
    }
    if (std::ifstream(pack_dir + "/exl3.txt").good()) {
        err = "glm tp: EXL3 packs are not covered yet (GGUF packs only)";
        return false;
    }
    // every tensor's ggml type from the model's shards - the column cuts must fall on its quant blocks (the index's
    // native rows carry a fixed "8 0 32" marker, not the tensor's type: a Q6_K attn_output read as Q8_0 got cut
    // mid-block)
    std::map<std::string, int> qtype;
    {
        Glm5Geometry gtmp;
        std::vector<std::pair<std::string, int>> types;
        if (!glm_pack_geometry_full(pack_dir, gtmp, err, &types)) return false;
        for (const auto& t : types) qtype[t.first] = t.second;
    }
    const auto bw_of = [&](const std::string& name) -> int64_t {
        const auto it = qtype.find(name);
        return it == qtype.end() ? 1 : (int64_t) ggml_blck_size((ggml_type) it->second);
    };
    // the experts' types per layer (native_experts.txt)
    std::vector<int> gu_t((size_t) g.n_layers, -1), d_t((size_t) g.n_layers, -1);
    {
        std::ifstream ne(pack_dir + "/native_experts.txt");
        std::string line;
        while (std::getline(ne, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ss(line);
            int il = -1, gu = -1, dt = -1;
            ss >> il >> gu >> dt;
            if (il >= 0 && il < g.n_layers) gu_t[(size_t) il] = gu, d_t[(size_t) il] = dt;
        }
    }
    // heads
    int64_t uh = 1;
    for (int il = 0; il < g.n_layers; ++il) {
        const int64_t hcols = g.is_recr(il) ? g.kda_head_dim : g.v_head;
        const int64_t bw = bw_of("blk." + std::to_string(il) + ".attn_output.weight");
        uh = std::lcm(uh, bw / std::gcd(bw, hcols));
    }
    if (g.n_head % uh != 0 || g.n_head / uh < n) {
        err = "glm tp: " + std::to_string(g.n_head) + " heads do not split over " + std::to_string(n) + " GPUs";
        return false;
    }
    out.assign((size_t) n, TpSlice{});
    {
        const int64_t U = g.n_head / uh, base = U / n, extra = U % n;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            const int64_t u = base + (m >= n - extra ? 1 : 0);
            out[(size_t) m].rank = m;
            out[(size_t) m].n = n;
            out[(size_t) m].h0 = (int) (at * uh);
            out[(size_t) m].h1 = (int) ((at + u) * uh);
            out[(size_t) m].head = shard_head || m == 0;
            out[(size_t) m].v0 = 0;
            out[(size_t) m].v1 = 0;
            out[(size_t) m].f0.assign((size_t) g.n_layers, 0);
            out[(size_t) m].f1.assign((size_t) g.n_layers, 0);
            at += u;
        }
    }
    // FFN widths, balanced by bytes
    std::vector<double> bytes((size_t) n, 0.0);
    {
        const auto it = qtype.find("output.weight");
        const double head_row_b = it == qtype.end() ? 2.0 * g.n_embd
                                                    : (double) ggml_row_size((ggml_type) it->second, g.n_embd);
        if (shard_head) {
            constexpr int64_t uv = 16;
            const int64_t vb = (g.n_vocab + uv - 1) / uv;
            const int64_t base = vb / n, extra = vb % n;
            int64_t vat = 0;
            for (int m = 0; m < n; ++m) {
                const int64_t cnt = base + (m < extra ? 1 : 0);
                const int64_t v0 = vat * uv;
                const int64_t v1 = std::min<int64_t>(g.n_vocab, (vat + cnt) * uv);
                out[(size_t) m].v0 = (int) v0;
                out[(size_t) m].v1 = (int) v1;
                bytes[(size_t) m] += head_row_b * (double) (v1 - v0);
                vat += cnt;
            }
        } else {
            bytes[0] += head_row_b * (double) g.n_vocab;
        }
    }
    for (int il = 0; il < g.n_layers; ++il) {
        const bool moe = il >= g.dense_lead;
        const std::string P = "blk." + std::to_string(il) + ".";
        const int64_t width = moe ? g.n_ff_exp : g.n_ff_dense;
        int64_t uf = moe ? bw_of(P + "ffn_down_shexp.weight") : bw_of(P + "ffn_down.weight");
        double unit_bytes = 0;   // the bytes one unit of width costs over the layer's experts (the planner's weight)
        if (moe) {
            if (d_t[(size_t) il] < 0) {
                err = "glm tp: no native experts for layer " + std::to_string(il);
                return false;
            }
            uf = std::lcm(uf, (int64_t) ggml_blck_size((ggml_type) d_t[(size_t) il]));
            unit_bytes = (double) g.n_expert *
                         ((double) 2 * uf * ggml_row_size((ggml_type) gu_t[(size_t) il], g.n_embd) +
                          (double) g.n_embd * ggml_row_size((ggml_type) d_t[(size_t) il], uf));
        } else {
            unit_bytes = 3.0 * uf * g.n_embd;
        }
        if (width % uf != 0 || width / uf < n) {
            err = "glm tp: layer " + std::to_string(il) + "'s FFN width " + std::to_string(width) +
                  " does not split over " + std::to_string(n) + " GPUs";
            return false;
        }
        const int64_t B = width / uf, base = B / n, extra = B % n;
        std::vector<int> order((size_t) n);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return bytes[(size_t) a] > bytes[(size_t) b]; });
        std::vector<int64_t> units((size_t) n, base);
        for (int k = n - (int) extra; k < n; ++k) units[(size_t) order[(size_t) k]] += 1;
        int64_t at = 0;
        for (int m = 0; m < n; ++m) {
            out[(size_t) m].f0[(size_t) il] = (int) (at * uf);
            out[(size_t) m].f1[(size_t) il] = (int) ((at + units[(size_t) m]) * uf);
            at += units[(size_t) m];
            bytes[(size_t) m] += unit_bytes * (double) units[(size_t) m];
        }
    }
    std::string sh;
    double max_b = 0.0;
    for (int m = 0; m < n; ++m) {
        max_b = std::max(max_b, bytes[(size_t) m]);
        char b[96];
        std::snprintf(b, sizeof b, "%s%d heads, %.1f GB of experts%s", m ? "; " : "", out[(size_t) m].h1 - out[(size_t) m].h0,
                      bytes[(size_t) m] / 1e9, m == 0 ? " + the head" : "");
        sh += b;
    }
    if (max_member_bytes != nullptr) *max_member_bytes = max_b;
    else std::fprintf(stderr, "glm tp: %d members - %s\n", n, sh.c_str());
    return true;
}

bool Glm5Model::tp_plan_fits(const std::string &pack_dir, int64_t max_ctx,
                             const std::vector<int> &devs, bool &p2p_ok,
                             bool &fits) try {
    p2p_ok = false;
    fits = false;
    const int n = (int) devs.size();
    if (n < 2 || n > 8) return false;
    // Check bidirectional P2P capability across every ordered pair.
    bool all_p2p = true;
    for (int i = 0; i < n && all_p2p; ++i) {
        for (int j = 0; j < n && all_p2p; ++j) {
            if (i == j) continue;
            int can = 0;
            if (DPCT_CHECK_ERROR(
                    can = dpct::get_device(devs[(size_t)i])
                              .ext_oneapi_can_access_peer(
                                  dpct::get_device(devs[(size_t)j]))) != 0 ||
                !can)
                all_p2p = false;
        }
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    (void)0;
    p2p_ok = all_p2p;
    if (!p2p_ok) return false;
    std::string perr;
    Glm5Geometry gtmp;
    if (!glm_pack_geometry_full(pack_dir, gtmp, perr)) return false;
    const Glm5Geometry saved = g_;
    g_ = gtmp;
    std::vector<TpSlice> plan;
    double max_exp_b = 0.0;
    const bool plan_ok = tp_plan(pack_dir, n, plan, perr, true, &max_exp_b);
    g_ = saved;
    if (!plan_ok) return false;
    size_t min_free = ~(size_t) 0;
    int cur = 0;
    (void)DPCT_CHECK_ERROR(cur = dpct::get_current_device_id());
    for (int d : devs) {
        size_t fr = 0, tot = 0;
        /* DPCT1093: The "d" device may be not the one intended for use. Adjust the selected device if needed. */
        /* DPCT1106: 'cudaMemGetInfo' was migrated with the Intel extensions for device information which may not be supported by all compilers or runtimes. You may need to adjust the code. */
        if (DPCT_CHECK_ERROR(dpct::select_device(d)) != 0 ||
            DPCT_CHECK_ERROR(
                dpct::get_current_device().get_memory_info(fr, tot)) != 0) {
            /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
            (void)0;
            /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
            (void)DPCT_CHECK_ERROR(dpct::select_device(cur));
            return false;
        }
        min_free = std::min(min_free, fr);
    }
    /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
    (void)DPCT_CHECK_ERROR(dpct::select_device(cur));
    // Fixed per-GPU overhead on top of experts + sharded head: sharded/replicated dense (~2.8 GB for n=3),
    // INT8 KV + KDA state (~0.38 GB @ 32K), activations + P2P buffers + CUDA context (~0.7 GB), plus 256 MB margin.
    const double fixed_b = 3.2e9 + (double) std::max<int64_t>(max_ctx, 0) * 12500.0 + 256e6;
    fits = (max_exp_b + fixed_b) <= (double) min_free;
    return fits;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ---------------------------------------------------------------- the load
bool Glm5Model::load_pack_tp(const std::string& pack_dir, int64_t max_ctx, const std::vector<int>& devs,
                             std::string& err) {
    const int n = (int) devs.size();
    if (n < 2 || n > 8) {
        err = "glm tp: 2 to 8 GPUs (MAYA_GLM_TP)";
        return false;
    }
    dpct::device_info p0{};
    if (DPCT_CHECK_ERROR(dpct::get_device(devs[0]).get_device_info(p0)) != 0) {
        err = "glm tp: CUDA" + std::to_string(devs[0]) + " not found";
        return false;
    }
    for (int m = 1; m < n; ++m) {
        dpct::device_info p{};
        if (DPCT_CHECK_ERROR(
                dpct::get_device(devs[(size_t)m]).get_device_info(p)) != 0 ||
            std::strcmp(p.get_name(), p0.get_name()) != 0 ||
            /* DPCT1005: The SYCL device version is different from CUDA Compute Compatibility. You may need to rewrite this code. */
            p.get_major_version() != p0.get_major_version() ||
            p.get_minor_version() != p0.get_minor_version()) {
            err = "glm tp: the members must be GPUs of one kind (CUDA" +
                  std::to_string(devs[0]) + " " + p0.get_name() + ", CUDA" +
                  std::to_string(devs[(size_t)m]) + " " +
                  (p.get_name()[0] ? p.get_name() : "?") + ")";
            return false;
        }
    }
    for (const char* off : {"MAYA_GLM_EXPERT_HELPER", "MAYA_GLM_DFLASH"})
        if (const char* v = getenv(off); v != nullptr && v[0] != '\0') {
            err = std::string("glm tp: ") + off + " is not covered by tensor parallel yet";
            return false;
        }
    // GLM-5.3-Flash's geometry is read by load_pack, after this point: the plan needs it first
    if (!glm_pack_geometry_full(pack_dir, g_, err)) return false;
    auto* G = new GlmTpGroup();
    if (!G->init(n, (size_t) g_.n_embd, err)) {
        G->destroy();
        delete G;
        return false;
    }
    G->init_p2p(devs);
    std::vector<TpSlice> plan;
    if (!tp_plan(pack_dir, n, plan, err, G->shard_head)) {
        G->destroy();
        delete G;
        return false;
    }
    tpg_ = G;
    const double t0 = now_s();
    std::vector<Glm5Model*> members((size_t) n, this);
    for (int m = 1; m < n; ++m) {
        tp_peers_.emplace_back(new Glm5Model());
        members[(size_t) m] = tp_peers_.back().get();
        members[(size_t) m]->profile_path_ = profile_path_;
    }
    for (int m = 0; m < n; ++m) {
        members[(size_t) m]->tp_ = plan[(size_t) m];
        members[(size_t) m]->tpg_ = G;
    }
    const bool par_load = getenv("MAYA_GLM_PARALLEL_LOAD") == nullptr || std::atoi(getenv("MAYA_GLM_PARALLEL_LOAD")) != 0;
    std::vector<std::string> lerrs((size_t) n);
    std::vector<char> lok((size_t) n, 0);
    if (par_load) {
        std::vector<std::thread> lth;
        for (int m = 0; m < n; ++m) {
            lth.emplace_back([&, m] {
                lok[(size_t) m] = members[(size_t) m]->load_pack(pack_dir, max_ctx, lerrs[(size_t) m], devs[(size_t) m], 0, 0);
            });
        }
        for (auto& t : lth) t.join();
    } else {
        for (int m = 0; m < n; ++m)
            lok[(size_t) m] = members[(size_t) m]->load_pack(pack_dir, max_ctx, lerrs[(size_t) m], devs[(size_t) m], 0, 0);
    }
    for (int m = 0; m < n; ++m) {
        if (!lok[(size_t) m]) {
            err = "glm tp: member " + std::to_string(m) + " (CUDA" + std::to_string(devs[(size_t) m]) + "): " + lerrs[(size_t) m];
            return false;
        }
        if (members[(size_t) m]->fast_ == nullptr) {
            err = "glm tp: the fast path is needed (unset MAYA_GLM_SLOW)";
            return false;
        }
    }
    /* DPCT1093: The "devs[0]" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(devs[0]);
    std::fprintf(stderr, "glm tp: %d members loaded in %.0f s (CUDA%d", n, now_s() - t0, devs[0]);
    for (int m = 1; m < n; ++m) std::fprintf(stderr, ", CUDA%d", devs[(size_t) m]);
    std::fprintf(stderr, ") - %s, %s\n",
                 G->p2p_on ? "Volta P2P all-reduce + graphs + batched prefill" : "host all-reduce, token path for prompts",
                 G->shard_head ? "sharded head" : "rank-0 head");
    return true;
}

void Glm5Model::tp_destroy() {
    if (tpg_ == nullptr) return;
    if (tp_.rank == 0 && tp_.n > 1) {
        tpg_->destroy();
        tp_peers_.clear();
        delete tpg_;
    }
    tpg_ = nullptr;
}

// ---------------------------------------------------------------- a token
void Glm5Model::tp_all_reduce(float *buf, dpct::queue_ptr s) {
    GlmTpGroup* G = tpg_;
    if (G->p2p_on) {
        const auto desc = G->make_ar_desc(tp_.rank);
        if (!maya::kernels::glm_v100::tp_ar_f32(desc, buf, s)) {
            std::fprintf(stderr, "glm tp: rank %d Volta P2P all-reduce launch failed\n", tp_.rank);
            G->broken = true;
        }
        return;
    }
    const unsigned v = ++tp_seq_;
    const int E = (int) G->E;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            auto G_part_size_t_tp__rank_G_stride_ct1 =
                (sycl::float4 *)(G->part + (size_t)tp_.rank * G->stride);
            auto E_ct2 = E / 4;
            auto G_flags_size_t_tp__rank_kLine_ct3 =
                G->flags + (size_t)tp_.rank * kLine;

            cgh.parallel_for<dpct_kernel_name<class tp_publish_kernel_9bb2c9>>(
                sycl::nd_range<3>(sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    tp_publish_kernel((const sycl::float4 *)buf,
                                      G_part_size_t_tp__rank_G_stride_ct1,
                                      E_ct2, G_flags_size_t_tp__rank_kLine_ct3,
                                      v);
                });
        });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        s->submit([&](sycl::handler &cgh) {
            const unsigned int *G_fin_ct0 = G->fin;
            const float *G_sum_ct3 = G->sum;

            cgh.parallel_for<dpct_kernel_name<class tp_pull_kernel_225c26>>(
                sycl::nd_range<3>(sycl::range(1, 1, 4) * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    tp_pull_kernel(G_fin_ct0, v, buf, G_sum_ct3, E);
                });
        });
    }
}

void Glm5Model::tp_all_reduce_rows(float *buf, int T, dpct::queue_ptr s) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || !G->p2p_on || T <= 0) return;
    const auto desc = G->make_pf_ar_desc(tp_.rank);
    (void) maya::kernels::glm_v100::tp_ar_rows(desc, buf, T, s);
}

void Glm5Model::tp_run_parallel(const std::function<void(int)>& fn) {
    GlmTpGroup* G = tpg_;
    if (G == nullptr) return;
    G->start(fn);
    G->wait();
}

bool Glm5Model::fast_token_tp(int32_t token, std::string &err) try {
    GlmTpGroup* G = tpg_;
    if (G == nullptr || G->broken) {
        err = "glm tp: the group failed earlier - restart the engine";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int64_t p = pos_++;
    std::vector<Glm5Model*> M{this};
    for (auto& m : tp_peers_) M.push_back(m.get());
    const int n = (int) M.size();
    for (Glm5Model* m : M) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!m->fast_boundary(err)) return false;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // the embedding row (host-dequantized, as one GPU does) -> every member's pinned row
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm fast: no embedding dequantizer";
        return false;
    }
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, g.n_embd), fast_->emb_h,
                 g.n_embd);
    if (const float* img = image_row(p)) std::memcpy(fast_->emb_h, img, (size_t) g.n_embd * sizeof(float));
    for (int m = 1; m < n; ++m) {
        std::memcpy(M[(size_t) m]->fast_->emb_h, fast_->emb_h, (size_t) g.n_embd * sizeof(float));
        M[(size_t) m]->pos_ = p;
    }
    const double t0 = G->prof ? now_s() : 0.0;
    std::vector<std::string> errs((size_t) n);
    G->fails.store(0);
    const bool sh_head = G->p2p_on && G->shard_head;
    G->start([&](int i) {
        Glm5Model* m = M[(size_t) i];
        FastState* F = m->fast_;
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(F->emb, F->emb_h, (size_t)g.n_embd * sizeof(float));
        glmres::res_embed(m->g_, F->emb, m->state_, F->cs);
        bool ok = m->fast_layers(p, false, errs[(size_t) i]);
        if (ok && m->tp_.head) {
            glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), F->head_x, F->head_xq, F->cs);
            const WSlot& ow = m->ws_map_.at("output.weight");
            const int n_out = sh_head ? (m->tp_.v1 - m->tp_.v0) : g.n_vocab;
            gf::MvJob o = {ow.q, F->head_xq, F->head_x, m->sc_ + m->sc_logits, nullptr, 1.0f, ow.type, g.n_embd,
                           n_out};
            if (ow.type == 0) o.w = ow.f32;
            if (!gf::mv(&o, 1, F->cs)) {
                errs[(size_t) i] = "glm fast: output head (type " + std::to_string(ow.type) + ")";
                ok = false;
            } else if (sh_head) {
                if (i > 0) {
                    /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                    dpct::async_dpct_memcpy(
                        M[0]->sc_ + M[0]->sc_logits + m->tp_.v0, M[0]->dev_,
                        m->sc_ + m->sc_logits, m->dev_,
                        (size_t)n_out * sizeof(float), *(F->cs));
                    dpct::sync_barrier(G->ev_head[i], F->cs);
                }
            } else {
                gf::argmax(m->sc_ + m->sc_logits, g.n_vocab, F->tok, F->cs);
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                F->cs->memcpy(F->tok_h, F->tok, sizeof(int));
                dpct::sync_barrier(F->ev_done, F->cs);
            }
        }
        if (!ok) G->fails.fetch_add(1);
    });
    // the all-reduces: host loop only when P2P AR is off (with Volta P2P AR, GPUs sync directly with 0 host spin)
    bool ok = true;
    const int n_ar = 2 * (l1_ - l0_);
    if (!G->p2p_on) {
        for (int k = 0; k < n_ar && ok; ++k) ok = G->reduce(++G->seq);
    }
    G->wait();
    for (int i = 0; i < n; ++i)
        if (!errs[(size_t) i].empty()) {
            err = "glm tp: member " + std::to_string(i) + ": " + errs[(size_t) i];
            G->broken = true;
            return false;
        }
    if (!ok) {
        err = "glm tp: a member's part did not come within a minute";
        return false;
    }
    FastState* FT = fast_;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (sh_head) {
        for (int m = 1; m < n; ++m) maya::gpuport::stream_wait_event(FT->cs, G->ev_head[m]);
        gf::argmax(sc_ + sc_logits, g.n_vocab, FT->tok, FT->cs);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        FT->cs->memcpy(FT->tok_h, FT->tok, sizeof(int));
        dpct::sync_barrier(FT->ev_done, FT->cs);
    }
    dpct::err0 done;
    while ((done = dpct::sycl_event_query(FT->ev_done)) == 1)
        std::this_thread::yield();
    if (!glmfast::cuda_ok(done, "glm tp token completion", err)) return false;
    for (Glm5Model* m : M) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!m->fast_->route_ok(err)) return false;
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        const dpct::err0 e = 0;
        /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
        if (e != 0) {
            /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
            /* DPCT1001: The statement could not be removed. */
            err = std::string("glm tp: CUDA") + std::to_string(m->dev_) + ": " +
                  maya::gpuport::error_name(e);
            return false;
        }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (gf::launch_errors() > 0) {
        err = "glm fast: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    for (int m = 1; m < n; ++m) M[(size_t) m]->pos_ = pos_;
    last_tok_ = FT->tok_h[0];
    for (Glm5Model* m : M)
        if (m->fast_ && m->fast_->prof_on) {
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            m->fast_->collect();
        }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (G->prof) {
        G->t_tok += now_s() - t0;
        if (++G->n_tok % 64 == 0) {
            std::fprintf(stderr, "glm tp: %llu tokens - %.2f ms a token, %.1f us waited a sync, %.1f us a sum "
                                 "(%d syncs a token)\n", (unsigned long long) G->n_tok, G->t_tok / 64 * 1e3,
                         G->t_wait / std::max<uint64_t>(1, G->n_ar) * 1e6, G->t_sum / std::max<uint64_t>(1, G->n_ar) * 1e6,
                         n_ar);
            G->t_tok = G->t_wait = G->t_sum = 0;
            G->n_ar = 0;
        }
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

}  // namespace maya::core
