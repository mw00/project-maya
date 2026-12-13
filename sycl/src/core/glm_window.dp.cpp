// src/core/glm_window.cu - the speculative VERIFY window on the GLM trunk (Glm5Model members).
//
// T tokens at consecutive positions - the last accepted token and T-1 drafts - go through every layer in one pass,
// and the head's pick is produced for each of them.  Token t's pick is what token-at-a-time decode would produce
// after token t: the dense projections run as multi-column GEMVs (each column the single-column kernel's arithmetic,
// the weights read from DRAM once for all T), and every other kernel is the single-token one applied to each token
// in order on the same stream (the hyper-connections, the KDA convolution and recurrence, the DSA caches, selection
// and attention, the routes, the tiers and the CPU lane).  A sampled pick draws row t with the counter the token loop
// would have used for it.
// STATE: the KDA layers advance through all T tokens; the window keeps each KDA layer's per-token inputs, and
// window_commit(n) - fewer than T kept - restores the state saved before the window and replays the n kept tokens
// through the convolution and the recurrence alone.  The DSA caches take all T positions; a rejected one is
// rewritten when its position is processed again, before any query reads it (a pooled indexer key is built from the
// cached keys when its pool's last position is processed, and queries read only completed pools).
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "glm_dsa_fast.hpp" // glm-dsa L1-4: the mixer's window rows
#include "glm_fast_state.hpp"
#include "glm_residual.hpp"   // glm-dsa L1-4: the plain residual's embed / head for a window's rows
#include "maya/core/glm_model.hpp"
#include "maya/kernels/exl3.hpp"
#include "maya/core/glm_req_knobs.hpp"   // glm-dsa request knobs
#include "maya/kernels/glm_fast.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/kernels/glm_hip_hc.hpp"
#include "maya/kernels/glm_hip_kda.hpp"
#include "maya/kernels/glm_hip_mla.hpp"
#endif

#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iterator>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gf = maya::kernels::glmf;

namespace maya::core {

namespace {

static bool win_kda_fused_env() {
    static const bool v = [] {
        const char* e = getenv("MAYA_GLM_WIN_KDA_FUSED");
#if defined(MAYA_USE_HIP)
        return e == nullptr || std::atoi(e) != 0;
#else
        return e != nullptr && std::atoi(e) != 0;
#endif
    }();
    return v;
}

static bool win_fetch_batch_env() {
    static const bool v = [] {
        const char* e = getenv("MAYA_GLM_WIN_FETCH_BATCH");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

static bool win_fetch_overlap_env() {
    static const bool v = [] {
        const char* e = getenv("MAYA_GLM_WIN_FETCH_OVERLAP");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

float* take_f(uint8_t*& at, size_t floats) {
    float* p = (float*) at;
    at += (floats * sizeof(float) + 255u) & ~(size_t) 255u;
    return p;
}

void* take_b(uint8_t*& at, size_t bytes) {
    void* p = at;
    at += (bytes + 255u) & ~(size_t) 255u;
    return p;
}

// a KDA layer's inputs for token t of the window: q | k | v, f_a, g_a, beta
struct KdaIn {
    float *proj[3], *fa, *ga, *beta;
};

static bool is_p2p_enabled() {
    static const bool p2p_env = []() {
        const char* val = std::getenv("MAYA_GLM_P2P");
        return val != nullptr && std::atoi(val) != 0;
    }();
    return p2p_env;
}

static std::mutex p2p_mu;
static float* p2p_slot_buf[16] = {};
static size_t p2p_slot_bytes[16] = {};

static void free_p2p_buf(int dev) {
    if (dev < 0 || dev >= 16) return;
    std::lock_guard<std::mutex> lk(p2p_mu);
    if (p2p_slot_buf[dev] != nullptr) {
        int cur = 0;
        cur = dpct::get_current_device_id();
        /* DPCT1093: The "dev" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev);
        sycl::free((void *) p2p_slot_buf[dev], dpct::get_in_order_queue());
        p2p_slot_buf[dev] = nullptr;
        p2p_slot_bytes[dev] = 0;
        /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(cur);
    }
}

static bool enable_peer_cached(int dst_dev, int src_dev) try {
    if (dst_dev < 0 || dst_dev >= 16 || src_dev < 0 || src_dev >= 16 || dst_dev == src_dev) return false;
    if (!is_p2p_enabled()) return false;
    static std::atomic<int> peer_cache[16][16]{};   // 0: unknown, 1: enabled, -1: unsupported
    int cached = peer_cache[dst_dev][src_dev].load(std::memory_order_acquire);
    if (cached != 0) return cached > 0;
    static std::mutex peer_mu;
    std::lock_guard<std::mutex> lk(peer_mu);
    cached = peer_cache[dst_dev][src_dev].load(std::memory_order_relaxed);
    if (cached != 0) return cached > 0;
    int can_peer = 0;
    bool ok = false;
    if (DPCT_CHECK_ERROR(
            can_peer = dpct::get_device(dst_dev).ext_oneapi_can_access_peer(
                dpct::get_device(src_dev))) == 0 &&
        can_peer != 0) {
        int cur_dev = 0;
        cur_dev = dpct::get_current_device_id();
        /* DPCT1093: The "dst_dev" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dst_dev);
        const dpct::err0 pe = DPCT_CHECK_ERROR(
            dpct::get_current_device().ext_oneapi_enable_peer_access(
                dpct::get_device(src_dev)));
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        /* DPCT1001: The statement could not be removed. */
        /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
        if (pe != 0)(void) 0;
        ok = (pe == 0 || pe == 704);
        /* DPCT1093: The "cur_dev" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(cur_dev);
    } else {
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        (void)0;
    }
    peer_cache[dst_dev][src_dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// A window's hyper-connections: one launch for all of a layer half's tokens (gf::hc_rows - each token the one-token
// kernel's block function on its own rows, partials and barrier counter, so its values are hc()'s bit for bit) instead
// of one launch a token.  The tokens of a half are independent (each reads and writes its own rows), and the
// one-token launch is latency-bound (32 blocks, two grid barriers: ~20 us for under 1 MB of weights - 270 launches in a
// 3-token window of 45 layers).  On by default on compute capability 7.0 (Tesla V100, the one measured);
// MAYA_GLM_WIN_HC_ROWS=1 turns it on on any NVIDIA card, =0 off (A/B).  Not on AMD.
bool win_hc_rows() {
#if defined(MAYA_USE_HIP)
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_WIN_HC_ROWS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
#else
    static std::atomic<int> cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int major = 0, minor = 0;
        major = dpct::get_device(dev).get_major_version();
        minor = dpct::get_device(dev).get_minor_version();
        const char* v = getenv("MAYA_GLM_WIN_HC_ROWS");
        c = (v != nullptr ? std::atoi(v) != 0 : (major == 7 && minor == 0)) ? 1 : 2;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c == 1;
#endif
}

// MAYA_GLM_WIN_STAGGER: a window's tokens in two interleaved groups (1), all a layer at a time (0), or whichever this
// machine runs faster (auto).  The two groups overlap one group's attention with the other's CPU-lane answers, but
// read every dense weight twice a layer (once a group); one pass reads them once and waits more.  Which one wins
// depends on the device's memory speed against the lane's - a Tesla V100 whose lane is a helper GPU decodes 9% faster
// in one pass, a slow CPU lane wants the groups.  auto: the first windows of each size alternate the two (kStagTrial
// of each), then the faster stays.  The two orders give the same answers only while every expert the window can route
// is in VRAM or the linked helper's own (FastState::window_orders_agree); with experts in the RAM tier or on disk they
// can differ.  So auto times and chooses ONLY in windows where that holds (window() asks at each window's boundary);
// every other window runs staggered, as 1 does, and is no sample - auto's answers are 1's on every machine, and the
// timing can not move them.  0 is the explicit choice of one pass everywhere (answers may differ from 1's when
// experts are not all in VRAM).  Unset: auto on compute capability 7.0 (the one measured), 1 elsewhere (as before).
enum { kStagOff = 0, kStagOn = 1, kStagAuto = 2 };
constexpr int kStagTrial = 12;
int win_stagger_mode() {
    static std::atomic<int> cache[64];
    int dev = 0;
    dev = dpct::get_current_device_id();
    if (dev < 0 || dev >= 64) return kStagOn;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        const char* v = getenv("MAYA_GLM_WIN_STAGGER");
        int mode = kStagOn;
        if (v != nullptr) {
            mode = std::strcmp(v, "auto") == 0 ? kStagAuto : std::atoi(v) != 0 ? kStagOn : kStagOff;
        } else {
#if !defined(MAYA_USE_HIP)
            int major = 0, minor = 0;
            major = dpct::get_device(dev).get_major_version();
            minor = dpct::get_device(dev).get_minor_version();
            if (major == 7 && minor == 0) mode = kStagAuto;
#endif
        }
        c = mode + 1;
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c - 1;
}

KdaIn kda_in(const Glm5Geometry& g, float* base, int tmax, int t) {
    const size_t DI = (size_t) g.d_inner(), T = (size_t) tmax;
    KdaIn k;
    for (int i = 0; i < 3; ++i) k.proj[i] = base + ((size_t) i * T + (size_t) t) * DI;
    float* rest = base + 3 * T * DI;
    k.fa = rest + (size_t) t * g.kda_head_dim;
    k.ga = rest + T * g.kda_head_dim + (size_t) t * g.kda_head_dim;
    k.beta = rest + 2 * T * g.kda_head_dim + (size_t) t * g.n_head;
    return k;
}

// one token of a KDA layer: its convolution (advancing the conv history) and recurrence (advancing S), the gated
// output to `gated_q` - the per-token half of fast_layers' KDA block
void kda_token(Glm5Model::FastState *F, const Glm5Model::FastState::Layer &Ly,
               const Glm5Geometry &g, const KdaIn &in, float *conv_state,
               float *S, void *gated_q, dpct::queue_ptr s) {
    gf::KdaPrepArgs k;
    for (int i = 0; i < 3; ++i) {
        k.proj[i] = in.proj[i];
        k.conv_w[i] = Ly.conv[i];
        k.out[i] = F->conv[i];
    }
    k.conv_state = conv_state;
    k.fa = in.fa;
    k.ga = in.ga;
    k.f_b = Ly.f_b;
    k.g_b = Ly.g_b;
    k.dt_bias = Ly.dt_bias;
    k.ssm_a = Ly.ssm_a;
    k.lower_bound = g.kda_lb;
    k.g1 = F->g1;
    k.g2 = F->g2;
    k.n_head = g.n_head;
    k.head_dim = g.kda_head_dim;
    k.d_conv = g.d_conv;
#if defined(MAYA_USE_HIP)
    if (!maya::kernels::glm_hip_kda::kda_prep(k, s))
#endif
        gf::kda_prep(k, s);
    gf::kda_rec(F->conv[0], F->conv[1], F->conv[2], F->g1, in.beta, S, F->g2, Ly.ssm_norm, g.norm_eps, g.n_head,
                g.kda_head_dim, gated_q, s);
}

}  // namespace

bool Glm5Model::win_alloc(int tmax, std::string& err) {
    FastState* F = fast_;
    auto& W = F->win;
    if (W.tmax >= tmax) return true;
    if (W.arena) sycl::free((void *) W.arena, dpct::get_in_order_queue());
    if (W.tok_h) sycl::free((void *) W.tok_h, dpct::get_in_order_queue());
    if (W.emb_h) sycl::free((void *) W.emb_h, dpct::get_in_order_queue());
    if (W.hop_h) sycl::free((void *) W.hop_h, dpct::get_in_order_queue());
    if (W.scr_h) sycl::free((void *) W.scr_h, dpct::get_in_order_queue());
    for (auto* a : W.ans_h)
        if (a) sycl::free((void *) a, dpct::get_in_order_queue());
    dpct::event_ptr ev = W.ev_hop;
    dpct::queue_ptr fs = W.fetch_s;
    dpct::event_ptr evr = W.ev_routed, evf = W.ev_fetched;
    dpct::event_ptr evt[kPipeSlots], evp[kPipeSlots];
    std::copy(std::begin(W.ev_tok), std::end(W.ev_tok), evt);
    std::copy(std::begin(W.ev_pick), std::end(W.ev_pick), evp);
    const int bank = W.bank;
    int* skip_d = W.skip_d;
    volatile int* from_h = W.from_h;
    std::vector<dpct::event_ptr> pev = std::move(W.ev);
    std::vector<const char*> pnm = std::move(W.ev_name);
    W = FastState::Win{};
    W.ev_hop = ev;
    W.fetch_s = fs;
    W.ev_routed = evr;
    W.ev_fetched = evf;
    std::copy(evt, evt + kPipeSlots, W.ev_tok);
    std::copy(evp, evp + kPipeSlots, W.ev_pick);
    W.bank = bank;
    W.skip_d = skip_d;
    W.from_h = from_h;
    W.ev = std::move(pev);
    W.ev_name = std::move(pnm);
    const Glm5Geometry& g = g_;
    const size_t T = (size_t) tmax, E = (size_t) g.n_embd, DI = (size_t) g.d_inner(), q8 = 36;
    const size_t FF = (size_t) g.n_ff_exp * g.n_shared, hcE = (size_t) g.hc * E;
    // the rows a pipelined window's token crosses with (its embedding, its hop, its head row and pick) take a slot of
    // two banks (kPipeSlots), the batched window's tokens one each (T); the head's logits only where the head is
    const size_t TS = std::max(T, (size_t) kPipeSlots), TL = l1_ == g.n_layers ? TS : 1;
    W.xq_s = E / 32 * q8;
    W.gq_s = DI / 32 * q8;
    W.qrq_s = (size_t) g.q_lora / 32 * q8;
    W.aq_s = (size_t) g.n_head * g.v_head / 32 * q8;
    W.dhq_s = (size_t) g.n_ff_dense / 32 * q8;
    // the KDA layers here and their per-token inputs
    W.kin_of.assign((size_t) g.n_layers + 1, -1);
    int n_kda = 0;
    for (int il = l0_; il < l1_; ++il)
        if (F->L[(size_t) il].recr) W.kin_of[(size_t) il] = n_kda++;
    W.kin_layer = T * (3 * DI + 2 * (size_t) g.kda_head_dim + (size_t) g.n_head);
    const size_t f4 = sizeof(float);
    const auto al = [](size_t b) { return (b + 255u) & ~(size_t) 255u; };
    const bool need_kda_tmp = win_kda_fused_env() && n_kda > 0 && g.kda_head_dim == 128 && g.d_conv <= 5;
    const bool need_overlap = win_fetch_overlap_env();
    const size_t need = 2 * al(T * hcE * f4) + al(T * E * f4) * 3 + al(T * 8 * f4) * 2 + al(T * 16 * f4) +
                        al(T * W.xq_s) + al(T * W.gq_s) + 2 * al(T * (size_t) g.q_lora * f4) + al(T * W.qrq_s) +
                        al(T * (size_t) g.kv_lora * f4) + 2 * al(T * (size_t) g.idx_key * f4) +
                        al(T * (size_t) g.idx_heads * f4) + al(T * (size_t) g.n_head * g.qk_nope * f4) +
                        al(T * (size_t) g.idx_heads * g.idx_key * f4) + al(T * W.aq_s) +
                        al(T * (size_t) g.n_expert * f4) + 2 * al(T * FF * f4) + 2 * al(T * (size_t) g.n_ff_dense * f4) +
                        al(T * W.dhq_s) + al(TS * E * f4) + al(TS * W.xq_s) + al(TL * (size_t) g.n_vocab * f4) +
                        al(TS * sizeof(int)) + al(TS * E * f4) + al((size_t) n_kda * W.kin_layer * f4) +
                        // the absorbed MLA's rows and the tokens' cells
                        2 * al(T * (size_t) g.n_head * g.kv_lora * f4) + al(T * (size_t) g.n_sel_max() * sizeof(int)) +
                        // the batched MoE
                        2 * al(T * 8 * 8) + 2 * al(T * 8 * f4) + al(T * E * f4) + al(T * f4) +
                        al(T * ((size_t) FF / 32 * q8)) + al(T * E * f4) + al(T * 8 * ((size_t) g.n_ff_exp / 32 * q8)) +
                        al(T * 8 * E * f4) + al(T * 8 * 8) + 3 * al((T * 8 + 1) * f4) + al(64) + al(T * 64) +
                        al(T * ((4 * E / 512) * 26 + 64) * f4) + al(T * 64) +   // each token's hc partials and counter
                        (exl3_ ? al(T * 8 * (size_t) g.n_ff_exp * f4) : 0) +
                        (need_kda_tmp ? al((size_t) 5 * 8 * DI * f4) : 0) +
                        (need_overlap ? al(T * 8 * 8) + 3 * al((T * 8 + 1) * f4) : 0);
    if (DPCT_CHECK_ERROR(W.arena = (void *)sycl::malloc_device(
                             need, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        W.arena = nullptr;
        err = "glm window: " + std::to_string(need >> 20) + " MB of window buffers did not allocate";
        return false;
    }
    uint8_t* at = (uint8_t*) W.arena;
    for (auto& r : W.R) r = take_f(at, T * hcE);
    W.x = take_f(at, T * E);
    W.mixer = take_f(at, T * E);
    W.ffn = take_f(at, T * E);
    W.pre = take_f(at, T * 8);
    W.post = take_f(at, T * 8);
    W.comb = take_f(at, T * 16);
    W.xq = take_b(at, T * W.xq_s);
    W.gated_q = take_b(at, T * W.gq_s);
    W.qr_raw = take_f(at, T * g.q_lora);
    W.qr = take_f(at, T * g.q_lora);
    W.qr_q = take_b(at, T * W.qrq_s);
    W.kv_raw = take_f(at, T * g.kv_lora);
    W.ik_raw = take_f(at, T * g.idx_key);
    W.ig_raw = take_f(at, T * g.idx_key);
    W.iw = take_f(at, T * g.idx_heads);
    W.q = take_f(at, T * g.n_head * g.qk_nope);
    W.iq = take_f(at, T * g.idx_heads * g.idx_key);
    W.attn_q = take_b(at, T * W.aq_s);
    W.rlog = take_f(at, T * g.n_expert);
    W.sh_g = take_f(at, T * FF);
    W.sh_u = take_f(at, T * FF);
    W.dg = take_f(at, T * g.n_ff_dense);
    W.du = take_f(at, T * g.n_ff_dense);
    W.dhq = take_b(at, T * W.dhq_s);
    W.head_x = take_f(at, TS * E);
    W.head_xq = take_b(at, TS * W.xq_s);
    W.logits = take_f(at, TL * g.n_vocab);
    W.tok = (int*) take_b(at, TS * sizeof(int));
    W.emb = take_f(at, TS * E);
    W.kin = n_kda > 0 ? take_f(at, (size_t) n_kda * W.kin_layer) : nullptr;
    W.kda_tmp = need_kda_tmp ? take_f(at, (size_t) 5 * 8 * DI) : nullptr;
    W.q_abs = take_f(at, T * (size_t) g.n_head * g.kv_lora);
    W.ctx = take_f(at, T * (size_t) g.n_head * g.kv_lora);
    W.cells = (int*) take_b(at, T * (size_t) g.n_sel_max() * sizeof(int));
    W.mplan_ptr = (unsigned long long*) take_b(at, T * 8 * 8);
    W.mfetch = (unsigned long long*) take_b(at, T * 8 * 8);
    W.mplan_w = take_f(at, T * 8);
    W.mplan_id = (int*) take_b(at, T * 8 * f4);
    W.mcpu_part = take_f(at, T * E);
    W.mcpu_flag = (int*) take_b(at, T * f4);
    W.sh_hq_s = (size_t) FF / 32 * q8;
    W.sh_hq = take_b(at, T * W.sh_hq_s);
    W.sh_out = take_f(at, T * E);
    W.whq = take_b(at, T * 8 * ((size_t) g.n_ff_exp / 32 * q8));
    W.wpart = take_f(at, T * 8 * E);
    W.grp_ptr = (unsigned long long*) take_b(at, T * 8 * 8);
    W.grp_start = (int*) take_b(at, (T * 8 + 1) * f4);
    W.grp_ent = (int*) take_b(at, (T * 8 + 1) * f4);
    W.n_groups = (int*) take_b(at, (T * 8 + 1) * f4);
    W.grp_ptr2 = need_overlap ? (unsigned long long*) take_b(at, T * 8 * 8) : nullptr;
    W.grp_start2 = need_overlap ? (int*) take_b(at, (T * 8 + 1) * f4) : nullptr;
    W.grp_ent2 = need_overlap ? (int*) take_b(at, (T * 8 + 1) * f4) : nullptr;
    W.n_groups2 = need_overlap ? (int*) take_b(at, (T * 8 + 1) * f4) : nullptr;
    W.scr = (unsigned int*) take_b(at, 64);
    W.cpu_seq_w = (unsigned int*) take_b(at, T * 64);
    W.hc_part_n = (4 * E / 512) * 26 + 64;   // (as the token path's F->part)
    W.hc_part = take_f(at, T * W.hc_part_n);
    W.hc_ctr = (uint8_t*) take_b(at, T * 64);
    dpct::get_in_order_queue().memset(W.hc_ctr, 0, T * 64).wait();
    if (exl3_) W.wh = take_f(at, T * 8 * (size_t) g.n_ff_exp);
    dpct::get_in_order_queue().memset(W.cpu_seq_w, 0, T * 64).wait();
    dpct::get_in_order_queue().memset(W.mcpu_flag, 0, T * f4).wait();
    if ((size_t) (at - (uint8_t*) W.arena) > need) {
        err = "glm window: the window buffers overflowed their estimate";
        return false;
    }
    for (int t = 1; t < tmax && t < 16; ++t) {
        void* h = nullptr;
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (DPCT_CHECK_ERROR(
                h = (void *)sycl::malloc_host(
                    sizeof(gf::CpuAnswer), dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            err = "glm window: the CPU lane's answer slots did not allocate";
            return false;
        }
        std::memset(h, 0, sizeof(gf::CpuAnswer));
        W.ans_h[t] = (gf::CpuAnswer*) h;
        W.ans_d[t] = (void *)h;
    }
    /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
    if (DPCT_CHECK_ERROR(W.scr_h = (unsigned int *)sycl::malloc_host(
                             64, dpct::get_in_order_queue())) != 0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(W.tok_h = sycl::malloc_host<int>(
                             TS, dpct::get_in_order_queue())) != 0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(W.emb_h = (float *)sycl::malloc_host(
                             TS * E * f4, dpct::get_in_order_queue())) != 0 ||
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        DPCT_CHECK_ERROR(W.hop_h = (float *)sycl::malloc_host(
                             TS * hcE * f4, dpct::get_in_order_queue())) != 0 ||
        (W.ev_hop == nullptr &&
         DPCT_CHECK_ERROR(W.ev_hop = new sycl::event()) != 0) ||
        (need_overlap && W.ev_routed == nullptr &&
         DPCT_CHECK_ERROR(W.ev_routed = new sycl::event()) != 0) ||
        (need_overlap && W.ev_fetched == nullptr &&
         DPCT_CHECK_ERROR(W.ev_fetched = new sycl::event()) != 0)) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        err = "glm window: the pinned window buffers did not allocate";
        return false;
    }
    if (need_overlap && W.fetch_s == &dpct::get_in_order_queue()) {
#if !defined(MAYA_USE_HIP)
        int lo = 0, hi = 0;
        /* DPCT1027: The call to cudaDeviceGetStreamPriorityRange was replaced with 0 because SYCL currently does not support get queue priority range. */
        if (0 == 0 && hi < lo) {
            /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
            if (DPCT_CHECK_ERROR(
                    W.fetch_s =
                        dpct::get_current_device().create_queue(true)) != 0) {
                /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
                W.fetch_s = &dpct::get_in_order_queue();
            }
        }
#endif
        /* DPCT1025: The SYCL queue is created ignoring the flag and priority options. */
        if (W.fetch_s == &dpct::get_in_order_queue() &&
            DPCT_CHECK_ERROR(
                W.fetch_s = dpct::get_current_device().create_queue(true)) !=
                0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            W.fetch_s = &dpct::get_in_order_queue();
        }
    }
    if (W.skip_d == nullptr &&
        DPCT_CHECK_ERROR(W.skip_d = sycl::malloc_device<int>(
                             1, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        W.skip_d = nullptr;
        err = "glm window: the skip flag did not allocate";
        return false;
    }
    dpct::get_in_order_queue().memset(W.skip_d, 0, sizeof(int)).wait();
    if (W.from_h == nullptr) {
        int* h = nullptr;
        /* DPCT1048: The original value cudaHostAllocMapped is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (DPCT_CHECK_ERROR(h = (int *)sycl::malloc_host(
                                 64, dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            err = "glm window: the skip word did not allocate";
            return false;
        }
        h[0] = h[1] = 1 << 30;
        W.from_h = h;
    }
    for (dpct::event_ptr *set : {W.ev_tok, W.ev_pick})
        for (int i = 0; i < kPipeSlots; ++i) {
            dpct::event_ptr &e = set[i];
            if (e != nullptr ||
                DPCT_CHECK_ERROR(e = new sycl::event()) == 0) continue;
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            e = nullptr;
            err = "glm window: the window's events did not create";
            return false;
        }
    if (getenv("MAYA_GLM_WIN_UNION") != nullptr) {
        const size_t nu = (size_t) (l1_ - l0_) * (size_t) tmax * 8;
        if (DPCT_CHECK_ERROR(W.uid = sycl::malloc_device<int>(
                                 nu, dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            W.uid = nullptr;
        }
        W.uid_h.assign(nu, -1);
    }
    // glm-dsa L1-4: the mixer's own row buffers for a window, with the window's (before the expert pool is sized)
    if (g.arch == GlmArch::GlmDsa && F->dsa && !glmdsa::win_rows_begin(*F->dsa, 0, 1, kWinMax, F->cs, err)) return false;
    W.tmax = tmax;
    return true;
}

// at setup, before the expert pool takes what is free: the window's buffers, the recurrent-state backup window_commit
// restores (the KDA states and conv histories of this part) and the drafter's capture rows
bool Glm5Model::win_reserve(std::string &err) try {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    if (!win_alloc(kWinMax, err)) return false;
    const size_t kda_bytes = spec_kda_bytes();   // the same run per recurrent layer that spec_kda_copy saves
    int n_rec = 0;                               // (the repeated layers: the commit's replay buffer below)
    for (int il = l0_; il < l1_; ++il) n_rec += g.is_recr(il);
    if (kda_bytes > 0 && kda_bak_ == nullptr &&
        DPCT_CHECK_ERROR(kda_bak_ = (float *)sycl::malloc_device(
                             kda_bytes, dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        kda_bak_ = nullptr;
        err = "glm window: the recurrent-state backup did not allocate";
        return false;
    }
    if (n_rec > 0 && F->rep == nullptr &&
        DPCT_CHECK_ERROR(F->rep = sycl::malloc_device<float>(
                             (size_t)gf::kKdaLayers * 5 * g.d_inner(),
                             dpct::get_in_order_queue())) != 0) {
        /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
        F->rep = nullptr; // (the commit replays layer by layer)
    }
    if (F->cap == nullptr) {
        if (DPCT_CHECK_ERROR(F->cap = sycl::malloc_device<float>(
                                 (size_t)kWinMax * g.n_embd,
                                 dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            F->cap = nullptr;
            err = "glm window: the drafter's capture rows did not allocate";
            return false;
        }
        F->cap_rows = kWinMax;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Glm5Model::win_free() {
    win_crew_stop();
    if (fast_ == nullptr) return;
    auto& W = fast_->win;
    for (dpct::event_ptr e : W.ev_tok)
        if (e) dpct::destroy_event(e);
    for (dpct::event_ptr e : W.ev_pick)
        if (e) dpct::destroy_event(e);
    if (W.skip_d) sycl::free((void *) W.skip_d, dpct::get_in_order_queue());
    if (W.from_h) sycl::free((void *)W.from_h, dpct::get_in_order_queue());
    if (W.arena) sycl::free((void *) W.arena, dpct::get_in_order_queue());
    if (W.tok_h) sycl::free((void *) W.tok_h, dpct::get_in_order_queue());
    if (W.emb_h) sycl::free((void *) W.emb_h, dpct::get_in_order_queue());
    if (W.hop_h) sycl::free((void *) W.hop_h, dpct::get_in_order_queue());
    if (W.ev_hop) dpct::destroy_event(W.ev_hop);
    if (W.ev_routed) dpct::destroy_event(W.ev_routed);
    if (W.ev_fetched) dpct::destroy_event(W.ev_fetched);
    if (W.fetch_s) dpct::get_current_device().destroy_queue(W.fetch_s);
    for (dpct::event_ptr e : W.ev)
        if (e) dpct::destroy_event(e);
    if (W.uid) sycl::free((void *) W.uid, dpct::get_in_order_queue());
    if (W.scr_h) sycl::free((void *) W.scr_h, dpct::get_in_order_queue());
    for (auto* a : W.ans_h)
        if (a) sycl::free((void *) a, dpct::get_in_order_queue());
    W = FastState::Win{};
    if (fast_->cap) sycl::free((void *) fast_->cap, dpct::get_in_order_queue());
    fast_->cap = nullptr;
    fast_->cap_rows = 0;
    if (fast_->rep) sycl::free((void *) fast_->rep, dpct::get_in_order_queue());
    fast_->rep = nullptr;
    kda_bak_cur_ = false;
    free_p2p_buf(dev_);
}

// tokens t0 .. t0 + T - 1 of the window (a staggered window's group; all of it: t0 0)
bool Glm5Model::fast_dsa_window(int il, int64_t p0, int t0, int T, std::string& err) {
    FastState* F = fast_;
    auto& W = F->win;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd;
    const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
    const auto cols = [&](gf::MvJob j, int64_t xq_s, int64_t xf_s, int64_t y_s) {
        j.ncol = T;
        j.xq_cstride = xq_s;
        j.xf_cstride = xf_s;
        j.y_cstride = y_s;
        return j;
    };
    gf::MvJob j[5];
    const void* xq0 = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
    const float* x0 = W.x + (size_t) t0 * E;
    j[0] = cols({Ly.q_a.q, xq0, x0, W.qr_raw + (size_t) t0 * g.q_lora, nullptr, 1.0f, Ly.q_a.type, E, g.q_lora}, W.xq_s, E,
                g.q_lora);
    j[1] = cols({Ly.kv_a.q, xq0, x0, W.kv_raw + (size_t) t0 * g.kv_lora, nullptr, 1.0f, Ly.kv_a.type, E, g.kv_lora},
                W.xq_s, E, g.kv_lora);
    j[2] = cols({Ly.idx_k, nullptr, x0, W.ik_raw + (size_t) t0 * g.idx_key, nullptr, 1.0f, gf::kTypeBF16, E, g.idx_key}, 0,
                E, g.idx_key);
    j[3] = cols({Ly.idx_gate, nullptr, x0, W.ig_raw + (size_t) t0 * g.idx_key, nullptr, 1.0f, gf::kTypeBF16, E, g.idx_key},
                0, E, g.idx_key);
    j[4] = cols({Ly.idx_proj, nullptr, x0, W.iw + (size_t) t0 * g.idx_heads, nullptr, prescale, gf::kTypeBF16, E,
                 g.idx_heads}, 0, E, g.idx_heads);
    static const bool prof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    const auto mark = [&](const char* nm) {
        if (prof) W.mark(nm, s);
    };
    if (!gf::mv(j, 5, s)) { err = "glm window: dsa projections"; return false; }
    mark("dsa_proj_mv");
    // every token's caches first (a query reads only positions up to its own, and only completed pools)
    static const bool dsa_prep_batch = [] {
        const char* v = getenv("MAYA_GLM_WIN_DSA_PREP_BATCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto make_dsa_prep = [&](int t) {
        gf::DsaPrepArgs d;
        d.qr_raw = W.qr_raw + (size_t) t * g.q_lora;
        d.q_a_norm = Ly.q_a_norm;
        d.qr = W.qr + (size_t) t * g.q_lora;
        d.qr_q = (uint8_t*) W.qr_q + (size_t) t * W.qrq_s;
        d.q_lora = g.q_lora;
        d.kv_raw = W.kv_raw + (size_t) t * g.kv_lora;
        d.kv_norm = Ly.kv_a_norm;
        kv_prep_targets(kv_, il, (uint16_t*) (state_ + dsa_lat_[(size_t) il]), d);   // (KV streaming: + host copy)
        d.kv_lora = g.kv_lora;
        d.lat_q8 = lat_q8_;
        d.ik_raw = W.ik_raw + (size_t) t * g.idx_key;
        d.k_norm_w = Ly.k_norm_w;
        d.k_norm_b = Ly.k_norm_b;
        d.ik_cache = state_ + dsa_ik_[(size_t) il];
        d.ig_raw = W.ig_raw + (size_t) t * g.idx_key;
        d.ig_cache = state_ + dsa_ig_[(size_t) il];
        d.ape = Ly.ape;
        d.pooled = state_ + dsa_pool_[(size_t) il];
        d.idx_key = g.idx_key;
        d.kpool = g.idx_kpool;
        d.ring = ik_ring_;
        d.p = (int) (p0 + t);
        d.eps = g.norm_eps;
        return d;
    };
    if (dsa_prep_batch && T > 1 && !kv_streamed(kv_, il) && g.idx_key <= 128 && g.idx_kpool <= 16) {
        gf::dsa_prep_win(make_dsa_prep(t0), T, W.qrq_s, s);
    } else {
        for (int t = t0; t < t0 + T; ++t) gf::dsa_prep(make_dsa_prep(t), s);
    }
    mark("dsa_prep");
    gf::MvJob j2[2];
    const void* qrq0 = (const uint8_t*) W.qr_q + (size_t) t0 * W.qrq_s;
    const float* qr0 = W.qr + (size_t) t0 * g.q_lora;
    float* iq0 = W.iq + (size_t) t0 * g.idx_heads * g.idx_key;
    j2[0] = cols({Ly.q_b.q, qrq0, qr0, W.q + (size_t) t0 * g.n_head * g.qk_nope, nullptr, 1.0f, Ly.q_b.type, g.q_lora,
                  g.n_head * g.qk_nope}, W.qrq_s, g.q_lora, (int64_t) g.n_head * g.qk_nope);
    j2[1] = Ly.idx_q_b_x.q != nullptr
                ? cols({Ly.idx_q_b_x.q, qrq0, qr0, iq0, nullptr, 1.0f, Ly.idx_q_b_x.type, g.q_lora,
                        g.idx_heads * g.idx_key}, W.qrq_s, g.q_lora, (int64_t) g.idx_heads * g.idx_key)
                : cols({Ly.idx_q_b, nullptr, qr0, iq0, nullptr, 1.0f, gf::kTypeBF16, g.q_lora, g.idx_heads * g.idx_key},
                       0, g.q_lora, (int64_t) g.idx_heads * g.idx_key);
    if (!gf::mv(j2, 2, s)) { err = "glm window: dsa q"; return false; }
    mark("dsa_q_mv");
    // the absorbed MLA: wk_b . q of every token at once, each token's attention over its own selected cells, then
    // wv_b . ctx of every token at once (mla()'s arithmetic; the head-wise weights read once, not T times).
    // MAYA_GLM_WIN_MLA=0: mla() per token (A/B)
    static const bool mla_batch = [] {
        const char* v = getenv("MAYA_GLM_WIN_MLA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const int64_t qd = (int64_t) g.n_head * g.qk_nope, ad = (int64_t) g.n_head * g.kv_lora;
    bool batched = mla_batch && W.q_abs != nullptr && T > 1;
    if (batched)
        gf::mla_q_abs(W.q + (size_t) t0 * qd, qd, Ly.k_b, g.n_head, g.qk_nope, g.kv_lora, T, W.q_abs + (size_t) t0 * ad,
                      ad, s);
    uint16_t* const lat = (uint16_t*) (state_ + dsa_lat_[(size_t) il]);
    // every token's selection into its own row of W.cells, then one batched attention (not under KV streaming: there a
    // token's blocks are made resident right before its own attention)
    const int64_t nsm = g.n_sel_max();
    thread_local std::vector<int> nsel;
    nsel.clear();
    const bool rows = batched && W.cells != nullptr && !kv_streamed(kv_, il);
    const int last_pool_done = (int) ((p0 + t0 + T) / g.idx_kpool);
    if (rows && T > 1 && last_pool_done <= g.top_pools_max() && gf::dsa_select_all_on()) {
        const int tail = g.idx_select_tail ? g.idx_kpool - 1 : 0;
        gf::dsa_select_all_win((int) (p0 + t0), T, g.idx_kpool, tail, nsm, W.cells, s);
        for (int t = t0; t < t0 + T; ++t) {
            const int pool_done = (int) ((p0 + t + 1) / g.idx_kpool);
            nsel.push_back(g.idx_kpool * pool_done + tail);
        }
    } else {
        for (int t = t0; t < t0 + T; ++t) {
            const int64_t p = p0 + t;
            const float* iq = W.iq + (size_t) t * g.idx_heads * g.idx_key;
            const int pool_done = (int) ((p + 1) / g.idx_kpool);
            const bool all = pool_done <= g.top_pools_max() && gf::dsa_select_all_on();   // (as fast_dsa)
            const int top_pools = std::min(g.top_pools_max(), pool_done);
            const int n_sel = g.idx_kpool * top_pools + (g.idx_select_tail ? g.idx_kpool - 1 : 0);
            int* const sel = rows ? W.cells + (size_t) (t - t0) * nsm : F->cells;
            // dsa_score + dsa_select in one call where it runs (MAYA_GLM_DSA_INDEXER), as fast_dsa
            if (all || pool_done == 0 ||
                !gf::dsa_indexer(iq, state_ + dsa_pool_[(size_t) il], W.iw + (size_t) t * g.idx_heads, g.idx_key,
                                 g.idx_heads, pool_done, g.idx_kpool, top_pools, n_sel, (int) p, F->score, sel, s)) {
                if (pool_done > 0 && !all)
                    // (token = true: MAYA_GLM_DSA_SCORE2's kernel for a window's tokens as for the single-token path - the
                    //  same bits; without it the switch did nothing in a DFlash decode, where every token is a window token)
                    gf::dsa_score(iq, state_ + dsa_pool_[(size_t) il], W.iw + (size_t) t * g.idx_heads, g.idx_key,
                                  g.idx_heads, pool_done, F->score, s, true);
                if (all) gf::dsa_select_all(pool_done, g.idx_kpool, n_sel, (int) p, sel, s);
                else gf::dsa_select(F->score, pool_done, g.idx_kpool, top_pools, n_sel, (int) p, sel, s);
            }
            if (rows) {
                nsel.push_back(n_sel);
                continue;
            }
            // KV streaming: this token's blocks resident before its attention (the next token's resolve runs after it)
            const int* cells = kv_attend_cells(kv_, il, lat, F->cells, n_sel, F->slot_cells, s);
#if defined(MAYA_USE_HIP)
            if (batched && maya::kernels::glm_hip_mla::attend_batch(W.q_abs + (size_t) t * ad, 0, lat, &cells, &n_sel, 1,
                                                                    g.n_head, g.qk_nope, g.kv_lora,
                                                                    W.ctx + (size_t) t * ad, 0, s, lat_q8_))
                continue;
#endif
            if (batched && gf::mla_attend(W.q_abs + (size_t) t * ad, lat, cells, n_sel, g.n_head, g.qk_nope, g.kv_lora,
                                          W.ctx + (size_t) t * ad, s, lat_q8_))
                continue;
            if (batched) {   // (the first token: the split attention is not available here - every token per token)
                batched = false;
                if (t > t0) {
                    err = "glm window: the batched MLA lost its attention mid-window";
                    return false;
                }
            }
            gf::mla(W.q + (size_t) t * qd, Ly.k_b, Ly.v_b, lat, cells, n_sel, g.n_head, g.qk_nope, g.kv_lora, g.v_head,
                    (uint8_t*) W.attn_q + (size_t) t * W.aq_s, s, lat_q8_);
        }
    }
    bool rows_done = false;
#if defined(MAYA_USE_HIP)
    if (rows && T <= 4) {
        const int* cptrs[4];
        for (int t = 0; t < T; ++t) cptrs[t] = W.cells + (size_t) t * nsm;
        rows_done = maya::kernels::glm_hip_mla::attend_batch(W.q_abs + (size_t) t0 * ad, ad, lat, cptrs, nsel.data(), T,
                                                             g.n_head, g.qk_nope, g.kv_lora, W.ctx + (size_t) t0 * ad, ad,
                                                             s, lat_q8_);
    }
#endif
    if (rows && !rows_done &&
        !gf::mla_attend_batch(W.q_abs + (size_t) t0 * ad, ad, lat, W.cells, nsm, nsel.data(), T, g.n_head,
                              g.qk_nope, g.kv_lora, W.ctx + (size_t) t0 * ad, ad, s, lat_q8_)) {
        for (int t = t0; t < t0 + T; ++t) {   // (no tensor-core attention here: per token, as without the rows)
            const int* cells = W.cells + (size_t) (t - t0) * nsm;
            const int n_sel = nsel[(size_t) (t - t0)];
            if (batched && gf::mla_attend(W.q_abs + (size_t) t * ad, lat, cells, n_sel, g.n_head, g.qk_nope, g.kv_lora,
                                          W.ctx + (size_t) t * ad, s, lat_q8_))
                continue;
            if (batched) {
                batched = false;
                if (t > t0) {
                    err = "glm window: the batched MLA lost its attention mid-window";
                    return false;
                }
            }
            gf::mla(W.q + (size_t) t * qd, Ly.k_b, Ly.v_b, lat, cells, n_sel, g.n_head, g.qk_nope, g.kv_lora, g.v_head,
                    (uint8_t*) W.attn_q + (size_t) t * W.aq_s, s, lat_q8_);
        }
    }
    if (batched) {
#if defined(MAYA_USE_HIP)
        if (!maya::kernels::glm_hip_mla::mla_out(W.ctx + (size_t) t0 * ad, ad, Ly.v_b, g.n_head, g.kv_lora, g.v_head, T,
                                                 (uint8_t*) W.attn_q + (size_t) t0 * W.aq_s, (int64_t) W.aq_s, s))
#endif
            gf::mla_out(W.ctx + (size_t) t0 * ad, ad, Ly.v_b, g.n_head, g.kv_lora, g.v_head, T,
                        (uint8_t*) W.attn_q + (size_t) t0 * W.aq_s, (int64_t) W.aq_s, s);
    }
    mark("dsa_attn");
    gf::MvJob o = cols({Ly.out.q, (const uint8_t*) W.attn_q + (size_t) t0 * W.aq_s, nullptr, W.mixer + (size_t) t0 * E,
                        nullptr, 1.0f, Ly.out.type, g.n_head * g.v_head, E}, W.aq_s, 0, E);
    if (!gf::mv(&o, 1, s)) { err = "glm window: dsa output"; return false; }
    mark("dsa_out_mv");
    return true;
}

// the MoE FFN of every token: the router and the shared expert's gate/up for all T at once, then each token's route,
// tiers, routed experts and CPU lane in order - fast_moe's arithmetic without its prediction and look-ahead (they
// read ahead for the NEXT layer of the same token).  The plan, the misses' answer, the CPU lane's answer and the
// scratch slots are single: a token's are used up before the next token's route.
// tokens t0 .. t0 + T - 1; part 0: the whole FFN, 1: its front (router, routes, fetches), 2: its back (the experts and
// the CPU lane's answers) - a staggered window issues another group's attention between the two.  gid: the group
// (0 / 1: scratch slots 0-3 / 4-7 for 8 slots, or 0-7 / 8-15 with MAYA_GLM_WIN_SCRATCH_16=1)
bool Glm5Model::fast_moe_window(int il, int t0, int T, int part, int gid, std::string& err) {
    FastState* F = fast_;
    auto& W = F->win;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const auto& Ly = F->L[(size_t) il];
    const int E = g.n_embd, FFs = g.n_ff_exp * g.n_shared;
    static const bool prof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    const bool batch_env = glmfast::off_by_default_on_amd("MAYA_GLM_WIN_BATCH");
    static const bool prof_b = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    static const bool multi_env = [] {
        const char* v = getenv("MAYA_GLM_WIN_MULTI");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool multi = !batch_env && multi_env && !Ly.exl3 && part == 0 && T > 1;
#if defined(MAYA_USE_HIP)
    const bool split_router = W.peer_route_active && part == 0 && t0 == 0 && (batch_env || multi) &&
                              !W.per_token && W.mplan_ptr != nullptr && T > 1;
#else
    constexpr bool split_router = false;
#endif
    gf::MvJob j_sh[2];
    if (part != 2) {
        gf::MvJob j[3];
        const void* xq0 = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
        j[0] = {Ly.router, nullptr, W.x + (size_t) t0 * E, W.rlog + (size_t) t0 * g.n_expert, nullptr, 1.0f, gf::kTypeBF16, E,
                g.n_expert};
        if (g.arch == GlmArch::GlmDsa) {   // glm-dsa L1-4: the router the token path reads (F32 / BF16, router_type)
            j[0].w = Ly.router_w;
            j[0].type = Ly.router_type;
        }
        const float* x0 = W.x + (size_t) t0 * E;
        j[1] = {Ly.sh_gate.q, xq0, x0, W.sh_g + (size_t) t0 * FFs, nullptr, 1.0f, Ly.sh_gate.type, E, FFs};
        j[2] = {Ly.sh_up.q, xq0, x0, W.sh_u + (size_t) t0 * FFs, nullptr, 1.0f, Ly.sh_up.type, E, FFs};
        const int64_t ys[3] = {g.n_expert, FFs, FFs};
        for (int i = 0; i < 3; ++i) {
            j[i].ncol = T;
            j[i].xq_cstride = (int64_t) W.xq_s;
            j[i].xf_cstride = E;
            j[i].y_cstride = ys[i];
        }
        j_sh[0] = j[1];
        j_sh[1] = j[2];
        bool router_done = false;
#if defined(MAYA_USE_HIP)
        if (split_router && j[0].type == gf::kTypeBF16)
            router_done = maya::kernels::glm_hip_mla::router_bf16(j[0].w, j[0].xf, j[0].xf_cstride, j[0].y,
                                                                   j[0].y_cstride, j[0].n_out, j[0].n_in, T, s);
#endif
        if (!router_done && !gf::mv(j, split_router ? 1 : 3, s)) { err = "glm window: router / shared expert"; return false; }
        if (prof) W.mark("moe_mv", s);
    }
    gf::MoeDev md = F->md;
    md.pf_src = F->pf_buf[il & 1];
    md.pf_dst = F->pf_buf[il & 1] + 8;
    md.pf_n = F->pf_n_buf[il & 1];
    namespace x3 = maya::kernels::exl3;
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto x3_args = [&](const gf::MoeDev &m) {
        x3::MoeArgs a;
        a.plan_ptr = m.plan_ptr;
        a.plan_w = m.plan_w;
        a.cpu_part = m.cpu_part;
        a.cpu_flag = m.cpu_flag;
        a.lay = Ly.xl;
        a.k = g.n_exp_used;
        a.n_embd = E;
        a.n_ff = g.n_ff_exp;
        a.limit = g.swiglu_exp;
        return a;
    };
    const bool lane = (F->cpu_plan != 0ull || F->helper.device() >= 0) && F->cpu_fmt[(size_t) il].n_ff > 0;
    // MAYA_GLM_TRUNK_KEEP / _MAP: a window token leaves out the same experts the token path would (8: none)
    const int keep = il == mtp_il_ ? 8 : glmfast::trunk_skip_from(il);
    static const int promote_min_start = [] {
        const char* v = getenv("MAYA_GLM_PROMOTE_MIN");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    const int promote_min = glmknob::get(glmknob::PromoteMin, promote_min_start);   // glm-dsa request knobs: GEN promote_min=
    const float* ah_bias[gf::kAhead] = {nullptr, nullptr, nullptr, nullptr};
    // the batched window's routes on two window lanes (both sockets' pools answer it, win_lane): every RAM-tier expert
    // to the CPU - the calibrated plan priced one pool against PCIe, and a merged layer has two (a 3090's 2.1 ms PCIe
    // fetch is several experts' CPU time there).  MAYA_GLM_WIN_ALLCPU=0: the calibrated plan
    static const bool all_cpu_env = [] {
        const char* v = getenv("MAYA_GLM_WIN_ALLCPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const int win_allcpu_max_t = [] {
        const char* v = getenv("MAYA_GLM_WIN_ALLCPU_MAX_T");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    unsigned long long win_plan = F->cpu_plan;
    if (F->cpu_plan != 0ull &&
        ((all_cpu_env && F->win_lane[0] != nullptr && F->win_lane[1] != nullptr) ||
         (win_allcpu_max_t > 0 && T <= win_allcpu_max_t))) {
        win_plan = 0ull;
        for (int f = 1; f <= 8; ++f) win_plan |= (unsigned long long) f << (4 * f);
    }
    // the batched MoE: every token's route, tiers and fetch first (each into its own plan, CPU answer slot and seq
    // word; the scratch slots once each), then each distinct expert once for all of them (gf::moe_win_experts), then
    // the CPU lane's answers - which ran while the GPU computed.  MAYA_GLM_WIN_BATCH=0: token by token (A/B).  Off by
    // default on AMD: the batched experts' kernels are the generic ones, the token path's are RDNA3's (the Halo APUs'
    // expert kernels) - a Radeon 8065S's MTP decode (Maya-S, 256-token answers) ran 26.7 / 25.7 tok/s token by token,
    // 22.7 / 22.3 batched (and 17.2 / 16.5 batched and staggered, below), the same tokens
    // (batch_env / prof_b / multi_env / multi moved above for router-first peer wakeup)
    if ((batch_env || multi) && !W.per_token && W.mplan_ptr != nullptr && (T > 1 || part != 0)) {
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        const auto tok_dev = [&](int t) {
            gf::MoeDev mt = md;
            mt.plan_ptr = W.mplan_ptr + 8 * t;
            mt.plan_w = W.mplan_w + 8 * t;
            mt.plan_id = W.mplan_id + 8 * t;
            mt.fetch_src = W.mfetch + 8 * t;
            mt.cpu_part = W.mcpu_part + (size_t) E * t;
            mt.cpu_flag = W.mcpu_flag + t;
            if (t > 0 && md.cpu_seq != nullptr) {
                mt.cpu_seq = W.cpu_seq_w + 16 * t;
                mt.cpu_ans = W.ans_d[t];
            }
            if (W.peer_active) {
                auto* mbl = F->helper.peer_mb_lead();
                mt.peer_req = &mbl->req[t - t0];
                mt.peer_xq = (const uint8_t*) W.xq + (size_t) t * W.xq_s;
                mt.cpu_ans = &mbl->ans[t - t0];
            }
            return mt;
        };
        // the lane's answers for the group's tokens.  With a linked helper (MAYA_GLM_EXPERT_HELPER=link) one launch,
        // a block a token (gf::moe_cpu_wait_rows - moe_cpu_wait's spin and its one add per value, for each token):
        // an answer is 16 KB of host-mapped memory, which a kernel reads over the link - on a slow link (a V100 behind
        // USB4: ~40 us an answer) the tokens' reads then overlap instead of following each other.
        // MAYA_GLM_WIN_WAIT_ROWS=1 / 0: that launch with any lane / a launch a token, as before
        static const int wait_rows_env = [] {
            const char* v = getenv("MAYA_GLM_WIN_WAIT_ROWS");
            return v == nullptr || v[0] == '\0' ? -1 : std::atoi(v) != 0 ? 1 : 0;
        }();
        /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
        const auto lane_wait = [&] {
            const bool rows = (wait_rows_env >= 0 ? wait_rows_env == 1 : F->helper.pf_ready()) && T > 1 &&
                              T <= gf::kMaxMvNt && md.cpu_seq != nullptr;
            if (!rows) {
#pragma unroll
                for (int t = t0; t < t0 + T; ++t)
                    gf::moe_cpu_wait(tok_dev(t), E, W.ffn + (size_t)t * E, s);
                return;
            }
            gf::CpuWaitRows cw;
            for (int t = t0; t < t0 + T; ++t) {
                const gf::MoeDev mt = tok_dev(t);
                cw.seq[t - t0] = mt.cpu_seq;
                cw.ans[t - t0] = mt.cpu_ans;
                cw.out[t - t0] = W.ffn + (size_t) t * E;
            }
#if defined(MAYA_USE_HIP)
            if (W.peer_active)
                maya::kernels::glm_hip_mb::launch_wait_add_rows(cw, T, E, s);
            else
#endif
                gf::moe_cpu_wait_rows(cw, T, E, s);
        };
        // this layer's scratch claims (word 1 stays sticky): all slots free, or the group's half (words 8 / 9 hold the
        // claim words that leave a group only its own slots free)
        unsigned int* scr = W.scr + (gid == 1 ? 2 : 0);
        const bool fetch_batch_env = win_fetch_batch_env();
        const bool fetch_overlap_env = win_fetch_overlap_env();
        static const int fetch_sms_env = [] {
            const char* v = getenv("MAYA_GLM_WIN_FETCH_SMS");
            return v != nullptr ? std::max(0, std::atoi(v)) : 24;
        }();
        static const bool x3_batch_early = [] {
            const char* v = getenv("MAYA_GLM_WIN_X3");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool batch_fetch = (fetch_batch_env || fetch_overlap_env) && F->ram_resident_warm;
        const bool win_all_cpu_now = lane && (win_plan == 0x876543210ull);
        const bool overlap_fetch =
            fetch_overlap_env && batch_fetch && part == 0 && !multi &&
            Ly.exl3 && x3_batch_early && W.wh != nullptr && x3::several_ok() &&
            !F->all_resident && !win_all_cpu_now && W.grp_ptr2 != nullptr &&
            W.fetch_s != &dpct::get_in_order_queue() &&
            W.ev_routed != nullptr && W.ev_fetched != nullptr;
        if (part != 2) {
#if defined(MAYA_USE_HIP)
        if (W.peer_route_active && part == 0 && t0 == 0) {
            maya::kernels::glm_hip_mb::PeerRouteArgs pa{};
            pa.mb_lead = F->helper.peer_mb_lead();
            pa.base_seq_d = F->peer_base_seq_d;
            pa.layer = il;
            pa.layer_idx = W.peer_idx;
            pa.T = T;
            pa.n_expert = g.n_expert;
            pa.k = g.n_exp_used;
            pa.n_embd = E;
            pa.n_ff_sh = FFs;
            pa.norm_w = g.norm_w != 0 ? 1 : 0;
            pa.norm_hf = g.arch == GlmArch::GlmDsa ? 1 : 0;
            pa.w_scale = g.w_scale;
            pa.sh_limit = g.swiglu_shexp;
            pa.logits = W.rlog;
            pa.bias = Ly.router_bias;
            pa.xq = (const uint8_t*) W.xq;
            pa.xq_bytes = (int) W.xq_s;
            pa.tab = md.tab;
            pa.helper_ptr = md.helper_ptr;
            pa.plan_ptr = W.mplan_ptr;
            pa.plan_w = W.mplan_w;
            pa.plan_id = W.mplan_id;
            for (int t = 0; t < T; ++t) pa.cpu_seq[t] = (t == 0) ? md.cpu_seq : (W.cpu_seq_w + 16 * t);
            pa.cpu_flag = W.mcpu_flag;
            pa.route_error = md.route_error;
            pa.route_err_d = md.route_err_d;
            pa.sh_gate = split_router ? nullptr : W.sh_g;
            pa.sh_up = split_router ? nullptr : W.sh_u;
            pa.sh_hq = split_router ? nullptr : (uint8_t*) W.sh_hq;
            pa.sh_hq_bytes = (int) W.sh_hq_s;
            maya::kernels::glm_hip_mb::launch_peer_route(pa, s);
            if (split_router) {
                if (!gf::mv(j_sh, 2, s)) { err = "glm window: shared expert gate/up"; return false; }
                maya::kernels::glm_hip_mb::launch_sh_swiglu_q8(W.sh_g, W.sh_u, (uint8_t*) W.sh_hq, FFs,
                                                               (int) W.sh_hq_s, g.swiglu_shexp, T, s);
            }
        } else
#endif
        {
        if (part == 0) s->memset(W.scr, 0, sizeof(unsigned int));
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        else s->memcpy(scr, W.scr + 8 + gid, sizeof(unsigned int));
        if (batch_fetch) {
            static bool said_fb = false;
            if (!said_fb) {
                said_fb = true;
                std::fprintf(stderr, "glm window: batched route-first + moe_fetch_win active (overlap=%d, fetch_sms=%d)\n",
                             overlap_fetch ? 1 : 0, fetch_sms_env);
            }
            {
                for (int t = t0; t < t0 + T; ++t) {
                    const gf::MoeDev mt = tok_dev(t);
                    gf::moe_route(W.rlog + (size_t) t * g.n_expert, Ly.router_bias, g.n_expert, g.n_exp_used, g.w_scale,
                                  g.norm_w != 0, il, W.x + (size_t) t * E, E, mt, W.sh_g + (size_t) t * FFs,
                                  W.sh_u + (size_t) t * FFs, g.swiglu_shexp, FFs, (uint8_t*) W.sh_hq + (size_t) t * W.sh_hq_s, s,
                                  nullptr, nullptr, 0, nullptr, ah_bias, 0, keep, lane ? win_plan : 0ull, promote_min, 0, 0, t,
                                  scr, t0 + T, 8, 0.0f, 0.0f, 0, true,
                                  g.arch == GlmArch::GlmDsa ? gf::kRouteNormHf : gf::kRouteNormClamp,
                                  gf::win_scratch_slots());   // glm-dsa L1-4 (B5.1)
                    ++F->expected;
                    if (W.uid != nullptr)
                        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                        s->memcpy(W.uid +
                                      ((size_t)(il - l0_) * kWinMax + t) * 8,
                                  mt.plan_id, 8 * sizeof(int));
                }
            }
            if (!F->all_resident && !F->all_vram_or_helper && !win_all_cpu_now) {
                if (overlap_fetch) {
                    dpct::sync_barrier(W.ev_routed, s);
                    maya::gpuport::stream_wait_event(W.fetch_s, W.ev_routed);
                    gf::moe_fetch_win(W.mfetch + 8 * t0, W.mplan_ptr + 8 * t0, T * 8, Ly.blob, W.fetch_s, fetch_sms_env);
                    dpct::sync_barrier(W.ev_fetched, W.fetch_s);
                } else {
                    gf::moe_fetch_win(W.mfetch + 8 * t0, W.mplan_ptr + 8 * t0, T * 8, Ly.blob, s);
                }
            }
        } else {
            for (int t = t0; t < t0 + T; ++t) {
                const gf::MoeDev mt = tok_dev(t);
                gf::moe_route(W.rlog + (size_t) t * g.n_expert, Ly.router_bias, g.n_expert, g.n_exp_used, g.w_scale,
                              g.norm_w != 0, il, W.x + (size_t) t * E, E, mt, W.sh_g + (size_t) t * FFs,
                              W.sh_u + (size_t) t * FFs, g.swiglu_shexp, FFs, (uint8_t*) W.sh_hq + (size_t) t * W.sh_hq_s, s,
                              nullptr, nullptr, 0, nullptr, ah_bias, 0, keep, lane ? win_plan : 0ull, promote_min, 0, 0, t,
                              scr, t0 + T, 8, 0.0f, 0.0f, 0, true,
                              g.arch == GlmArch::GlmDsa ? gf::kRouteNormHf : gf::kRouteNormClamp,
                              gf::win_scratch_slots());   // glm-dsa L1-4 (B5.1)
                ++F->expected;
                // (every expert in VRAM, or every RAM-tier expert routed to CPU with no disk tier: wait and fetch are no-ops)
                // (only after the start's warm check: MAYA_GLM_WARM=0 fills the RAM tier on demand, and an expert still on
                // disk needs the wait's answer)
                static const bool warm_checked = [] {
                    const char* v = getenv("MAYA_GLM_WARM");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                if (!F->all_resident && !F->all_vram_or_helper && !(F->ram_resident && warm_checked && win_all_cpu_now)) {
                    gf::moe_wait(mt, E, s);
                    gf::moe_fetch(mt, g.n_exp_used, Ly.blob, s);
                }
                if (W.uid != nullptr)
                    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                    s->memcpy(W.uid + ((size_t)(il - l0_) * kWinMax + t) * 8,
                              mt.plan_id, 8 * sizeof(int));
            }
        }
        }
        if (prof_b) W.mark("moe_routes", s);
        }
        if (part == 1) return true;
        if (multi) {
            // (the shared expert's down rides the gate/up launch, from each token's h the route wrote - moe_gate_up's)
            constexpr size_t q8 = 36;   // (a q8_1 block's bytes, as win_alloc's)
            gf::MoeDev mm = tok_dev(t0);
            mm.mt_T = T;
            mm.mt_xq_s = (unsigned int) (W.xq_s / q8);
            mm.mt_hq_s = (unsigned int) (8 * (g.n_ff_exp / 32));
            mm.mt_sh_hq_s = (unsigned int) (W.sh_hq_s / q8);
            mm.mt_out_s = (unsigned int) E;
            mm.mt_cpu_s = (unsigned int) E;
            // MAYA_GLM_WIN_ONCE=1: an expert several of the tokens routed is unpacked once for all of them (the same
            // bits per token; a route's plan never names an expert twice).  Off here unless asked: this path has no
            // timed choice (a linked helper's window call measures it - remote_experts.cpp win_run)
            static const bool once_env = [] {
                const char* v = getenv("MAYA_GLM_WIN_ONCE");
                return v != nullptr && v[0] != 'a' && std::atoi(v) != 0;
            }();
            mm.mt_dedup = once_env ? 1 : 0;
            const size_t hq_t = 8 * ((size_t) g.n_ff_exp / 32) * q8;
            const bool sh = Ly.sh_down.q != nullptr;
            if (!gf::moe_experts_multi(Ly.gu_type, Ly.d_type, mm, g.n_exp_used, E, g.n_ff_exp, g.swiglu_exp,
                                       Ly.down_off, (const uint8_t*) W.xq + (size_t) t0 * W.xq_s,
                                       (uint8_t*) W.whq + (size_t) t0 * hq_t, Ly.sh_down.q, Ly.sh_down.type,
                                       sh ? (const uint8_t*) W.sh_hq + (size_t) t0 * W.sh_hq_s : nullptr, FFs,
                                       sh ? W.sh_out + (size_t) t0 * E : nullptr, W.ffn + (size_t) t0 * E, s)) {
                // (not here: each token's on its own launches, the same kernels)
                for (int t = t0; t < t0 + T; ++t) {
                    const gf::MoeDev mt = tok_dev(t);
                    uint8_t* hq = (uint8_t*) W.whq + (size_t) t * hq_t;
                    float* so = sh ? W.sh_out + (size_t) t * E : nullptr;
                    gf::moe_gate_up(Ly.gu_type, mt, g.n_exp_used, E, g.n_ff_exp, g.swiglu_exp,
                                    (const uint8_t*) W.xq + (size_t) t * W.xq_s, hq, Ly.sh_down.q, Ly.sh_down.type,
                                    sh ? (const uint8_t*) W.sh_hq + (size_t) t * W.sh_hq_s : nullptr, FFs, so, s);
                    gf::moe_down(Ly.d_type, mt, g.n_exp_used, E, g.n_ff_exp, Ly.down_off, hq, so,
                                 W.ffn + (size_t) t * E, s);
                }
            }
            if (prof_b) W.mark("moe_experts", s);
            if (lane) lane_wait();
            if (prof_b) W.mark("moe_cpu_wait", s);
            return true;
        }
        const float* sh_out = nullptr;
        if (Ly.sh_down.q != nullptr) {
            gf::MvJob jd{Ly.sh_down.q, (const uint8_t*) W.sh_hq + (size_t) t0 * W.sh_hq_s, nullptr, W.sh_out + (size_t) t0 * E,
                         nullptr, 1.0f, Ly.sh_down.type, FFs, E};
            jd.ncol = T;
            jd.xq_cstride = (int64_t) W.sh_hq_s;
            jd.y_cstride = E;
            if (!gf::mv(&jd, 1, s)) { err = "glm window: shared expert down"; return false; }
            sh_out = W.sh_out + (size_t) t0 * E;
        }
        // EXL3: each distinct expert once for all its tokens (exl3::win_experts, gf::moe_win_experts' groups);
        // MAYA_GLM_WIN_X3=0: each token's routed experts on the token path's kernels (A/B - the same bits)
        static const bool x3_batch = [] {
            const char* v = getenv("MAYA_GLM_WIN_X3");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (Ly.exl3 && x3_batch && W.wh != nullptr && x3::several_ok()) {
            x3::WinArgs xa;
            xa.plan_ptr = W.mplan_ptr + 8 * t0;
            xa.plan_w = W.mplan_w + 8 * t0;
            xa.cpu_part = W.mcpu_part + (size_t) E * t0;
            xa.cpu_flag = W.mcpu_flag + t0;
            xa.x = W.x + (size_t) t0 * E;
            xa.x_stride = (size_t) E;
            xa.h = W.wh;
            xa.part = W.wpart;
            xa.sh_out = sh_out;
            xa.out = W.ffn + (size_t) t0 * E;
            xa.out_stride = (size_t) E;
            xa.lay = Ly.xl;
            xa.T = T;
            xa.k = g.n_exp_used;
            xa.n_embd = E;
            xa.n_ff = g.n_ff_exp;
            xa.limit = g.swiglu_exp;
            if (overlap_fetch) {
                gf::MoeWinSplit ms;
                ms.plan_ptr = W.mplan_ptr + 8 * t0;
                ms.fetch_src = W.mfetch + 8 * t0;
                ms.grp_ptr_res = W.grp_ptr;
                ms.grp_start_res = W.grp_start;
                ms.grp_ent_res = W.grp_ent;
                ms.n_groups_res = W.n_groups;
                ms.grp_ptr_fet = W.grp_ptr2;
                ms.grp_start_fet = W.grp_start2;
                ms.grp_ent_fet = W.grp_ent2;
                ms.n_groups_fet = W.n_groups2;
                ms.T = T;
                ms.k = g.n_exp_used;
                gf::moe_win_group_split(ms, s);
                // Pass 1: resident VRAM experts while fetch_s copies fetched experts over PCIe in parallel!
                xa.grp_ptr = W.grp_ptr;
                xa.grp_start = W.grp_start;
                xa.grp_ent = W.grp_ent;
                xa.n_groups = W.n_groups;
                xa.do_experts = true;
                xa.do_combine = false;
                if (!x3::win_experts(xa, s)) {
                    err = "glm window: the batched EXL3 resident experts";
                    return false;
                }
                if (prof_b) W.mark("moe_res_exp", s);
                maya::gpuport::stream_wait_event(s, W.ev_fetched);
                if (prof_b) W.mark("moe_fetch_wait", s);
                // Pass 2: fetched experts + combine all entries in exact plan order
                xa.grp_ptr = W.grp_ptr2;
                xa.grp_start = W.grp_start2;
                xa.grp_ent = W.grp_ent2;
                xa.n_groups = W.n_groups2;
                xa.do_experts = true;
                xa.do_combine = true;
                if (!x3::win_experts(xa, s)) {
                    err = "glm window: the batched EXL3 fetched experts";
                    return false;
                }
            } else {
                gf::MoeWin mw;
                mw.plan_ptr = W.mplan_ptr + 8 * t0;
                mw.grp_ptr = W.grp_ptr;
                mw.grp_start = W.grp_start;
                mw.grp_ent = W.grp_ent;
                mw.n_groups = W.n_groups;
                mw.T = T;
                mw.k = g.n_exp_used;
                gf::moe_win_group(mw, s);
                xa.grp_ptr = W.grp_ptr;
                xa.grp_start = W.grp_start;
                xa.grp_ent = W.grp_ent;
                xa.n_groups = W.n_groups;
                if (!x3::win_experts(xa, s)) {
                    err = "glm window: the batched EXL3 experts";
                    return false;
                }
            }
        } else if (Ly.exl3) {
            // EXL3: each token's routed experts on the token path's kernels (its own plan, F32 input and host part)
            for (int t = t0; t < t0 + T; ++t) {
                const x3::MoeArgs xa = x3_args(tok_dev(t));
                x3::moe_gate_up(xa, W.x + (size_t) t * E, nullptr, s);
                x3::moe_down(xa, nullptr, sh_out != nullptr ? sh_out + (size_t) (t - t0) * E : nullptr,
                             W.ffn + (size_t) t * E, s);
            }
        } else {
            gf::MoeWin mw;
            mw.plan_ptr = W.mplan_ptr + 8 * t0;
            mw.plan_w = W.mplan_w + 8 * t0;
            mw.cpu_part = W.mcpu_part + (size_t) E * t0;
            mw.cpu_flag = W.mcpu_flag + t0;
            mw.xq = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
            mw.xq_stride = W.xq_s;
            mw.hq = W.whq;
            mw.part = W.wpart;
            mw.sh_out = sh_out;
            mw.out = W.ffn + (size_t) t0 * E;
            mw.out_stride = (size_t) E;
            mw.grp_ptr = W.grp_ptr;
            mw.grp_start = W.grp_start;
            mw.grp_ent = W.grp_ent;
            mw.n_groups = W.n_groups;
            mw.T = T;
            mw.k = g.n_exp_used;
            mw.n_embd = E;
            mw.n_ff = g.n_ff_exp;
            mw.limit = g.swiglu_exp;
            mw.down_off = Ly.down_off;
            if (!gf::moe_win_experts(Ly.gu_type, Ly.d_type, mw, s)) {
                err = "glm window: the batched experts (types " + std::to_string(Ly.gu_type) + " / " +
                      std::to_string(Ly.d_type) + ")";
                return false;
            }
        }
        if (prof_b) W.mark("moe_experts", s);
        if (lane) lane_wait();
        if (prof_b) W.mark("moe_cpu_wait", s);
        return true;
    }
    if (part != 0) {
        err = "glm window: a staggered group on the token-by-token path";
        return false;
    }
    for (int t = t0; t < t0 + T; ++t) {
        const float* x = W.x + (size_t) t * E;
        const void* xq = (const uint8_t*) W.xq + (size_t) t * W.xq_s;
        float* ffn = W.ffn + (size_t) t * E;
        gf::moe_route(W.rlog + (size_t) t * g.n_expert, Ly.router_bias, g.n_expert, g.n_exp_used, g.w_scale,
                      g.norm_w != 0, il, x, E, md, W.sh_g + (size_t) t * FFs, W.sh_u + (size_t) t * FFs,
                      g.swiglu_shexp, FFs, F->sh_hq, s, nullptr, nullptr, 0, nullptr, ah_bias, 0, keep,
                      lane ? F->cpu_plan : 0ull, promote_min, 0, 0, 0, nullptr, 0, 8, 0.0f, 0.0f, 0, true,
                      g.arch == GlmArch::GlmDsa ? gf::kRouteNormHf : gf::kRouteNormClamp);   // glm-dsa L1-4 (B5.1)
        ++F->expected;
        if (!F->all_resident && !F->all_vram_or_helper) {
            gf::moe_wait(md, E, s);
            gf::moe_fetch(md, g.n_exp_used, Ly.blob, s);
        }
        if (Ly.exl3) {
            // (fast_moe_experts' EXL3 order: the shared expert's down first, then the routed experts over the F32 input)
            if (Ly.sh_down.q != nullptr) {
                const gf::MvJob sd = {Ly.sh_down.q, F->sh_hq, nullptr, F->sh_out, nullptr, 1.0f, Ly.sh_down.type, FFs, E};
                if (!gf::mv(&sd, 1, s)) { err = "glm window: shared expert down"; return false; }
            }
            const x3::MoeArgs xa = x3_args(md);
            x3::moe_gate_up(xa, x, nullptr, s);
            x3::moe_down(xa, nullptr, Ly.sh_down.q != nullptr ? F->sh_out : nullptr, ffn, s);
        } else {
            gf::moe_gate_up(Ly.gu_type, md, g.n_exp_used, E, g.n_ff_exp, g.swiglu_exp, xq, F->hq, Ly.sh_down.q,
                            Ly.sh_down.type, F->sh_hq, FFs, F->sh_out, s);
            gf::moe_down(Ly.d_type, md, g.n_exp_used, E, g.n_ff_exp, Ly.down_off, F->hq,
                         Ly.sh_down.q != nullptr ? F->sh_out : nullptr, ffn, s);
        }
        if (lane) gf::moe_cpu_wait(md, E, ffn, s);
        if (W.uid != nullptr)
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            s->memcpy(W.uid + ((size_t)(il - l0_) * kWinMax + t) * 8,
                      md.plan_id, 8 * sizeof(int));
    }
    if (prof) W.mark("moe_tokens", s);
    return true;
}

bool Glm5Model::fast_window_layers(int64_t p0, int T, std::string& err) {
    if (!g_.mhc()) return fast_window_layers_plain(p0, T, err);   // glm-dsa L1-4: plain residual (glm_residual.cu)
    FastState* F = fast_;
    auto& W = F->win;
    const Glm5Geometry& g = g_;
    dpct::queue_ptr s = F->cs;
    const int E = g.n_embd, DI = g.d_inner();
    const size_t hcE = (size_t) g.hc * E;
    // W.R[rc] holds the rows a layer half reads, W.R[rc ^ 1] the rows it writes: each layer's indices, for every token
    // alike (rc_in: the attention half's read; rc_mid: what the FFN half reads; the next layer reads rc_mid ^ 1)
    std::vector<int> rc_in((size_t) (l1_ - l0_) + 1), rc_mid((size_t) (l1_ - l0_));
    {
        int rc = 0;
        for (int il = l0_; il < l1_; ++il) {
            rc_in[(size_t) (il - l0_)] = rc;
            if (il != l0_) rc ^= 1;
            rc_mid[(size_t) (il - l0_)] = rc;
            rc ^= 1;
        }
        rc_in[(size_t) (l1_ - l0_)] = rc;
    }
    const auto cols = [&](gf::MvJob& j, int n, int64_t xq_s, int64_t xf_s, int64_t y_s) {
        j.ncol = n;
        j.xq_cstride = xq_s;
        j.xf_cstride = xf_s;
        j.y_cstride = y_s;
    };
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto hc_rows = [&](int il, bool attn, int rc, int t0, int n) {
        const auto& Ly = F->L[(size_t) il];
        // (--ablate: the window's rows are the bound conversation's - their writes lose the direction first)
        if (!attn) ablate(W.mixer + (size_t) t0 * E, n, s);
        else if (il != l0_) ablate(W.ffn + (size_t) t0 * E, n, s);
        // (n == T: only when the window runs in one pass.  In the two staggered groups a group's fused launch gave
        //  answers that changed run to run on one Tesla V100 32 GB with a CPU lane on a 2-socket Xeon - 3 starts, 3
        //  answers, MAYA_GLM_REPEATABLE=1 - and with one launch a token there the answers are the old ones.  The cause
        //  is not found: the same build, model and switches on another V100 with a CPU lane repeated its ids in every
        //  start, fused or not.  Until it is, the groups keep one launch a token, as released.)
        const bool one = n > 1 && n == T && n <= gf::kMaxMvNt && W.hc_part != nullptr && win_hc_rows();
        gf::HcArgs hb[gf::kMaxMvNt];
        for (int t = t0; t < t0 + n; ++t) {
            gf::HcArgs h;
            h.block_out = attn ? (il == l0_ ? nullptr : W.ffn + (size_t) t * E) : W.mixer + (size_t) t * E;
            h.R_old = W.R[rc] + (size_t) t * hcE;
            h.R_new = W.R[rc ^ 1] + (size_t) t * hcE;
            h.post_in = W.post + (size_t) t * 8;
            h.comb_in = W.comb + (size_t) t * 16;
            h.pre = W.pre + (size_t) t * 8;
            h.post = W.post + (size_t) t * 8;
            h.comb = W.comb + (size_t) t * 16;
            h.w_fn = attn ? Ly.hc_attn_fn : Ly.hc_ffn_fn;
            h.w_scale = attn ? Ly.hc_attn_scale : Ly.hc_ffn_scale;
            h.w_base = attn ? Ly.hc_attn_base : Ly.hc_ffn_base;
            h.norm_w = attn ? Ly.attn_norm : Ly.ffn_norm;
            h.norm_eps = g.norm_eps;
            h.hc_eps = g.hc_eps;
            h.iters = g.sinkhorn_iters;
            h.n_embd = E;
            h.x = W.x + (size_t) t * E;
            h.xq = (uint8_t*) W.xq + (size_t) t * W.xq_s;
            h.part = F->part;
            h.counter = F->counter;
            if (!one) {
#if defined(MAYA_USE_HIP)
                if (!maya::kernels::glm_hip_hc::hc(h, s))
#endif
                    gf::hc(h, s);
                continue;
            }
            h.part = W.hc_part + (size_t) t * W.hc_part_n;
            h.counter = (unsigned int*) (W.hc_ctr + (size_t) t * 64);
            hb[t - t0] = h;
        }
        if (one) {
#if defined(MAYA_USE_HIP)
            if (!maya::kernels::glm_hip_hc::hc_rows(hb, n, s))
#endif
                gf::hc_rows(hb, n, s);
        }
    };
    static const bool prof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    const auto mark = [&](const char* nm) {
        if (prof) W.mark(nm, s);
    };
    // a layer's first half for tokens t0 .. t0 + n - 1: the attention side, the FFN-side read, and the FFN up to its
    // routes (moe part 1) - or all of it (moe part 0 / a dense FFN).  The second half (moe part 2): the experts and the
    // CPU lane's answers.
    /* DPCT1110: The total declared local variable size in device function operator() exceeds 128 bytes and may cause high register pressure. Consult with your hardware vendor to find the total register size available and adjust the code, or use smaller sub-group size to avoid high register pressure. */
    const auto pre = [&](int il, int t0, int n, int moe_part, int gid) -> bool {
        const auto& Ly = F->L[(size_t) il];
        const int k = il - l0_;
        hc_rows(il, true, rc_in[(size_t) k], t0, n);
        mark("hc");
        // the layer's input rows - the drafter's features when it reads this layer
        dflash_capture(il, W.R[rc_mid[(size_t) k]] + (size_t) t0 * hcE, n, p0 + t0, F->cap, F->cap_rows, s);
        mark("capture");
        if (Ly.recr) {
            float* base = W.kin + (size_t) W.kin_of[(size_t) il] * W.kin_layer;
            const KdaIn k0 = kda_in(g, base, W.tmax, t0);
            const void* xq0 = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
            const float* x0 = W.x + (size_t) t0 * E;
            gf::MvJob j[6];
            j[0] = {Ly.q.q, xq0, x0, k0.proj[0], nullptr, 1.0f, Ly.q.type, E, DI};
            j[1] = {Ly.k.q, xq0, x0, k0.proj[1], nullptr, 1.0f, Ly.k.type, E, DI};
            j[2] = {Ly.v.q, xq0, x0, k0.proj[2], nullptr, 1.0f, Ly.v.type, E, DI};
            j[3] = {Ly.f_a, nullptr, x0, k0.fa, nullptr, 1.0f, gf::kTypeBF16, E, g.kda_head_dim};
            j[4] = {Ly.g_a, nullptr, x0, k0.ga, nullptr, 1.0f, gf::kTypeBF16, E, g.kda_head_dim};
            j[5] = {Ly.beta, nullptr, x0, k0.beta, nullptr, 1.0f, gf::kTypeBF16, E, g.n_head};
            const int64_t ys[6] = {DI, DI, DI, g.kda_head_dim, g.kda_head_dim, g.n_head};
#pragma unroll
            for (int i = 0; i < 6; ++i)
                cols(j[i], n, (int64_t)W.xq_s, E, ys[i]);
            if (!gf::mv(j, 6, s)) { err = "glm window: kda projections"; return false; }
            mark("kda_proj_mv");
            if (win_kda_fused_env() && W.kda_tmp != nullptr && n > 1 && n <= 8 && g.kda_head_dim == 128 && g.d_conv <= 5) {
                const KdaIn in0 = kda_in(g, base, W.tmax, t0);
                gf::KdaPrepArgs kp;
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    kp.proj[i] = in0.proj[i]; kp.conv_w[i] = Ly.conv[i];
                }
                kp.conv_state = state_ + kda_conv_[(size_t) il];
                kp.fa = in0.fa; kp.ga = in0.ga;
                kp.f_b = Ly.f_b; kp.g_b = Ly.g_b;
                kp.dt_bias = Ly.dt_bias; kp.ssm_a = Ly.ssm_a;
                kp.lower_bound = g.kda_lb;
                kp.n_head = g.n_head; kp.head_dim = g.kda_head_dim; kp.d_conv = g.d_conv;
#if defined(MAYA_USE_HIP)
                if (!maya::kernels::glm_hip_kda::kda_win(kp, in0.beta, state_ + kda_S_[(size_t) il], Ly.ssm_norm,
                                                         g.norm_eps, W.kda_tmp,
                                                         (uint8_t*) W.gated_q + (size_t) t0 * W.gq_s, W.gq_s, n, s))
#endif
                    gf::kda_win(kp, in0.beta, state_ + kda_S_[(size_t) il], Ly.ssm_norm, g.norm_eps, W.kda_tmp,
                                (uint8_t*) W.gated_q + (size_t) t0 * W.gq_s, W.gq_s, n, s);
            } else {
#pragma unroll
                for (int t = t0; t < t0 + n; ++t)
                    kda_token(F, Ly, g, kda_in(g, base, W.tmax, t), state_ + kda_conv_[(size_t) il],
                              state_ + kda_S_[(size_t) il], (uint8_t*) W.gated_q + (size_t) t * W.gq_s, s);
            }
            mark("kda_tokens");
            gf::MvJob o = {Ly.out.q, (const uint8_t*) W.gated_q + (size_t) t0 * W.gq_s, nullptr, W.mixer + (size_t) t0 * E,
                           nullptr, 1.0f, Ly.out.type, DI, E};
            cols(o, n, (int64_t) W.gq_s, 0, E);
            if (!gf::mv(&o, 1, s)) { err = "glm window: kda output"; return false; }
            mark("kda_out_mv");
        } else {
            if (!fast_dsa_window(il, p0, t0, n, err)) return false;
        }
        // ---- the FFN-side read (folds the mixer's write in)
        hc_rows(il, false, rc_mid[(size_t) k], t0, n);
        mark("hc");
        if (!Ly.moe) {
            const void* xq0 = (const uint8_t*) W.xq + (size_t) t0 * W.xq_s;
            const float* x0 = W.x + (size_t) t0 * E;
            gf::MvJob j[2];
            j[0] = {Ly.ffn_gate.q, xq0, x0, W.dg + (size_t) t0 * g.n_ff_dense, nullptr, 1.0f, Ly.ffn_gate.type, E,
                    g.n_ff_dense};
            j[1] = {Ly.ffn_up.q, xq0, x0, W.du + (size_t) t0 * g.n_ff_dense, nullptr, 1.0f, Ly.ffn_up.type, E,
                    g.n_ff_dense};
            for (auto& jj : j) cols(jj, n, (int64_t) W.xq_s, E, g.n_ff_dense);
            if (!gf::mv(j, 2, s)) { err = "glm window: dense ffn"; return false; }
#pragma unroll
            for (int t = t0; t < t0 + n; ++t)
                gf::swiglu_q8(W.dg + (size_t) t * g.n_ff_dense, W.du + (size_t) t * g.n_ff_dense, g.swiglu_shexp,
                              g.n_ff_dense, (uint8_t*) W.dhq + (size_t) t * W.dhq_s, s);
            gf::MvJob dn = {Ly.ffn_down.q, (const uint8_t*) W.dhq + (size_t) t0 * W.dhq_s, nullptr, W.ffn + (size_t) t0 * E,
                            nullptr, 1.0f, Ly.ffn_down.type, g.n_ff_dense, E};
            cols(dn, n, (int64_t) W.dhq_s, 0, E);
            if (!gf::mv(&dn, 1, s)) { err = "glm window: dense ffn down"; return false; }
            mark("dense_ffn");
            return true;
        }
        return fast_moe_window(il, t0, n, moe_part, gid, err);
    };
    const auto post = [&](int il, int t0, int n, int gid) -> bool {
        if (!F->L[(size_t) il].moe) return true;
        return fast_moe_window(il, t0, n, 2, gid, err);
    };
    mark("start");
    // STAGGERED (a window of 2+ tokens, the batched MoE): the tokens in two groups A, B, one layer's halves
    // interleaved - pre(l, A) pre(l, B) post(l, A) pre(l + 1, A) post(l, B) pre(l + 1, B) .. - so while the CPU lane
    // answers one group's experts the device runs the other group's attention and routes, where it used to wait.
    // One stream: the order alone keeps every dependency (B's attention reads A's caches and recurrent state at the
    // layer; the routes reach the host in order A(l), B(l), A(l + 1), ..), and each token's arithmetic is the same.
    // MAYA_GLM_WIN_STAGGER=0: all the tokens a layer at a time; auto: window()'s measured choice (win_stagger_mode)
    static const bool batch_env = glmfast::off_by_default_on_amd("MAYA_GLM_WIN_BATCH");   // (fast_moe_window's)
    static const int stag_min_t = [] {
        const char* v = getenv("MAYA_GLM_WIN_STAGGER_MIN_T");
        return v != nullptr ? std::max(2, std::atoi(v)) : 2;
    }();
    const bool stagger = W.stagger_now && batch_env && T >= stag_min_t && !W.per_token && W.mplan_ptr != nullptr;
    if (stagger) {
        const int ka = (T + 1) / 2, kb = T - ka;
        if (!pre(l0_, 0, ka, 1, 0) || !pre(l0_, ka, kb, 1, 1)) return false;
        for (int il = l0_; il < l1_; ++il) {
            if (!post(il, 0, ka, 0)) return false;
            if (il + 1 < l1_ && !pre(il + 1, 0, ka, 1, 0)) return false;
            if (!post(il, ka, kb, 1)) return false;
            if (il + 1 < l1_ && !pre(il + 1, ka, kb, 1, 1)) return false;
        }
    } else {
        static const bool multi_env = [] {
            const char* v = getenv("MAYA_GLM_WIN_MULTI");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool win_peer = F->all_vram_or_helper && F->helper.peer_ready() && !F->all_resident &&
                              n_parts_ == 1 && !batch_env && multi_env && !W.per_token && W.mplan_ptr != nullptr &&
                              T > 1 && T <= maya::kernels::glm_hip_mb::kMaxTok;
#if defined(MAYA_USE_HIP)
        const bool win_peer_route = win_peer && maya::kernels::glm_hip_mb::route_enabled() &&
                                    F->peer_base_seq_d != nullptr && F->helper_ptr_d != nullptr &&
                                    g.n_expert <= 512 && g.n_exp_used <= 8 && W.uid == nullptr;
#else
        const bool win_peer_route = false;
#endif
        struct WinPeerGuard {
            FastState* F;
            FastState::Win& W;
            bool active;
            bool launched = false;
            bool committed = false;
            ~WinPeerGuard() {
                if (active) {
                    if (launched && !committed) {
                        F->helper.peer_abort();
                        F->helper.peer_sync();
                    }
                    W.peer_active = false;
                    W.peer_route_active = false;
                }
            }
        } wp_guard{F, W, win_peer};
        if (win_peer) {
            W.peer_active = true;
#if defined(MAYA_USE_HIP)
            if (win_peer_route) {
                const uint32_t span = (uint32_t) (F->helper.peer_layer_count() * T);
                if (F->peer_seq_h > 0x7ffff000u - span) F->peer_seq_h = 0u;
                const uint32_t base_seq = F->peer_seq_h + 1u;
                F->peer_seq_h += span;
                W.peer_route_active = true;
                maya::kernels::glm_hip_mb::launch_set_base(F->peer_base_seq_d, base_seq, s);
                if (!F->helper.peer_launch(T, base_seq, err)) return false;
                wp_guard.launched = true;
            } else
#endif
            {
                if (!F->helper.peer_launch(T, (uint32_t) (F->expected + 1), err)) return false;
                wp_guard.launched = true;
            }
        }
        static const bool win_graph_env = [] {
            const char* v = getenv("MAYA_GLM_WIN_GRAPH");
#if defined(MAYA_USE_HIP) && !defined(_WIN32)
            return v == nullptr || std::atoi(v) != 0;
#else
            return v != nullptr && std::atoi(v) != 0;
#endif
        }();
        bool wgraphs = win_graph_env && !F->win_graph_broken && !prof && !W.per_token &&
                       cap_d_ == nullptr && !ablating() && (!tp_on() || tp_p2p_on()) &&
                       glmknob::get(glmknob::GraphsOff, 0) == 0;
        const auto wgraph_fallback = [&](std::string& e) -> bool {
            if (!F->win_graphs.capture_failed) return false;
            F->win_graphs.capture_failed = false;
            F->win_graph_broken = true;
            wgraphs = false;
            std::fprintf(stderr, "glm window graphs: capture failed (%s) - running windows directly\n", e.c_str());
            e.clear();
            return true;
        };
        int win_peer_idx = 0;
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            if (Ly.moe) W.peer_idx = win_peer_idx++;
            if (wgraphs && Ly.recr) {
                bool replayed = false;
                const glmfast::LayerGraphs::Key key{F->cpu_plan, W.R[rc_in[(size_t) (il - l0_)]],
                                                    W.R[rc_mid[(size_t) (il - l0_)]], F->all_resident,
                                                    F->all_vram_or_helper, win_peer, T, false, -1, -1.0f, -1};
                if (!F->win_graphs.enqueue(il, key, s, F->expected, (Ly.moe && !win_peer_route) ? (uint64_t) T : 0ull,
                                           [&]() { return pre(il, 0, T, 0, 0); }, replayed, err)) {
                    if (!wgraph_fallback(err)) return false;
                    if (!pre(il, 0, T, 0, 0)) return false;
                }
            } else if (wgraphs && !Ly.recr) {
                const int k = il - l0_;
                hc_rows(il, true, rc_in[(size_t) k], 0, T);
                mark("hc");
                if (!fast_dsa_window(il, p0, 0, T, err)) return false;
                const auto ffn_win = [&]() -> bool {
                    hc_rows(il, false, rc_mid[(size_t) k], 0, T);
                    mark("hc");
                    if (!Ly.moe) return pre(il, 0, T, 0, 0);   // (all DSA layers on GLM-5.3-Flash are MoE)
                    return fast_moe_window(il, 0, T, 0, 0, err);
                };
                bool replayed = false;
                const glmfast::LayerGraphs::Key key{F->cpu_plan, W.R[rc_in[(size_t) k]],
                                                    W.R[rc_mid[(size_t) k]], F->all_resident,
                                                    F->all_vram_or_helper, win_peer, T, false, -1, -1.0f, -1};
                if (!F->win_graphs.enqueue(il + 100, key, s, F->expected, (Ly.moe && !win_peer_route) ? (uint64_t) T : 0ull,
                                           ffn_win, replayed, err)) {
                    if (!wgraph_fallback(err)) return false;
                    if (!ffn_win()) return false;
                }
            } else {
                if (!pre(il, 0, T, 0, 0)) return false;
            }
        }
        wp_guard.committed = true;
    }
    // the last layer's write half: R (in the other buffer) = post x ffn + comb . R
    const int rc = rc_in[(size_t) (l1_ - l0_)];
    ablate(W.ffn, T, s);
    for (int t = 0; t < T; ++t)
        gf::hc_post(W.ffn + (size_t) t * E, W.R[rc] + (size_t) t * hcE, W.post + (size_t) t * 8,
                    W.comb + (size_t) t * 16, E, W.R[rc ^ 1] + (size_t) t * hcE, s);
    W.out = rc ^ 1;
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("glm window: ") + maya::gpuport::error_name(e);
        return false;
    }
    return true;
}

bool Glm5Model::window(const int32_t* tokens, int T, int32_t* out, std::string& err,
                       const maya::kernels::SamplerParams* sp, bool fresh) {
    if (fast_ == nullptr || T < 1 || T > kWinMax) {
        err = "glm window: needs the fast path and 1.." + std::to_string(kWinMax) + " tokens";
        return false;
    }
    const Glm5Geometry& g = g_;
    const int E = g.n_embd;
    const size_t hcE = (size_t) g.hc * E;
    const int64_t p0 = pos_;
    if (p0 + T > max_ctx_) {
        err = "glm window: past the context";
        return false;
    }
    static const bool hprof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    using hclk = std::chrono::steady_clock;
    auto h0 = hclk::now();
    const auto hlap = [&](double& acc) {
        if (!hprof) return;
        const auto t = hclk::now();
        acc += std::chrono::duration<double, std::milli>(t - h0).count();
        h0 = t;
    };
    auto& WH = fast_->win;
    // between tokens: every device idle, the tiers' edits in; the recurrent states saved (window_commit restores them)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (m->fast_->win.tmax < kWinMax || m->fast_->lp.empty() || m->fast_->rc.empty())
            m->fast_->cs->wait();
        if (!m->win_alloc(kWinMax, err)) return false;
        if (!m->fast_boundary(err)) return false;
        // (a window of one token keeps it: nothing to restore; skip copy when win_commit_part left kda_bak_ current)
        const bool cur = m->kda_bak_cur_ && !fresh;
        m->kda_bak_cur_ = false;
        if (T > 1 && !cur && !m->spec_kda_copy(false, true)) {
            err = "glm window: the recurrent-state backup did not allocate";
            return false;
        }
        m->fast_->win.p0 = p0;
        m->fast_->win.T = T;
        m->fast_->win.piped = false;
        m->fast_->win.per_token = false;
        auto& Wm = m->fast_->win;
        if (Wm.scr != nullptr) {
            // the claim and sticky words of both groups; words 8 / 9: the claim words that leave group A slots 0-3
            // (0-7 when 16-slot opt-in is enabled) and group B slots 4-7 (8-15) (fast_moe_window)
            m->fast_->cs->memset(Wm.scr, 0, 4 * sizeof(unsigned int));
            if (Wm.scr_h != nullptr) {
                if (gf::win_scratch_slots() == 16) {
                    // bits 16-31: the group's own slots in 16-slot mode
                    Wm.scr_h[8] = 0xFF00u | (0x00FFu << 16);
                    Wm.scr_h[9] = 0x00FFu | (0xFF00u << 16);
                } else {
                    // bits 8-15: the group's own slots in default 8-slot mode
                    Wm.scr_h[8] = 0xF0u | (0x0Fu << 8);
                    Wm.scr_h[9] = 0x0Fu | (0xF0u << 8);
                }
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                m->fast_->cs->memcpy(Wm.scr + 8, Wm.scr_h + 8,
                                     2 * sizeof(unsigned int));
            }
        }
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    hlap(WH.h_setup);
    // staggered or one pass (win_stagger_mode; the lead's device decides for every part): auto times kStagTrial windows
    // of each for this window size, then keeps the faster
    int stag_trial = -1;
    {
        const int smode = win_stagger_mode();
        bool stag = smode != kStagOff;
        // auto chooses only where both orders give the same answers: every part's experts in VRAM or the helper's as
        // of this window's boundary (above).  Else staggered, the order 1 runs - and the window is no sample
        bool agree = smode == kStagAuto && T >= 2;
        for (Glm5Model* m = this; agree && m != nullptr; m = m->split_next_.get())
            agree = m->fast_->window_orders_agree(m->l0_, m->l1_, g.n_expert);
        if (smode == kStagAuto && T >= 2 && !agree) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "glm window: experts outside VRAM - windows run as two staggered groups, no timed "
                                     "choice (MAYA_GLM_WIN_STAGGER=0: one pass, answers may differ) - said once\n");
        }
        if (agree) {
            auto& st = WH.stag[T];
            if (st.pick >= 0) {
                stag = st.pick != 0;
            } else {
                stag_trial = st.n[1] <= st.n[0] ? 1 : 0;
                stag = stag_trial != 0;
            }
        }
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->fast_->win.stagger_now = stag;
    }
    const auto stag_t0 = hclk::now();
    // a batched pass whose tokens took more scratch slots than a layer has runs again token by token (rare: the tiers
    // land a fetched expert in a spare slot first)
    for (int attempt = 0;; ++attempt) {
    // the embedded rows (host-dequantized from the shard mapping) -> the 4 streams of each token
    {
        FastState* F = fast_;
        auto& W = F->win;
        const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
        if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
            err = "glm window: no embedding dequantizer";
            return false;
        }
        for (int t = 0; t < T; ++t) {
            float* row = W.emb_h + (size_t) t * E;
            tt->to_float(pack_emb_src_ + (size_t) tokens[t] * ggml_row_size((ggml_type) pack_emb_type_, E), row, E);
            if (const float* img = image_row(p0 + t)) std::memcpy(row, img, (size_t) E * sizeof(float));
        }
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(W.emb, W.emb_h, (size_t)T * E * sizeof(float));
        for (int t = 0; t < T; ++t)
            if (g.mhc())
                gf::embed_streams(W.emb + (size_t) t * E, W.R[0] + (size_t) t * hcE, E, F->cs);
            else   // glm-dsa L1-4: the plain residual's row
                glmres::res_embed(g, W.emb + (size_t) t * E, W.R[0] + (size_t) t * hcE, F->cs);
    }
    if (!fast_window_layers(p0, T, err)) return false;
    // each later part: the rows cross over through the previous part's pinned buffer (or direct peer copies when enabled)
    Glm5Model* tail = this;
    for (Glm5Model* B = split_next_.get(); B != nullptr; B = B->split_next_.get()) {
        auto& WA = tail->fast_->win;
        auto& WB = B->fast_->win;
        const size_t bytes = (size_t) T * hcE * sizeof(float);
        if (enable_peer_cached(B->dev_, tail->dev_)) {
            /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(tail->dev_);
            dpct::sync_barrier(WA.ev_hop, tail->fast_->cs);
            /* DPCT1093: The "B->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(B->dev_);
            maya::gpuport::stream_wait_event(B->fast_->cs, WA.ev_hop);
            /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            dpct::async_dpct_memcpy(WB.R[0], B->dev_, WA.R[WA.out], tail->dev_,
                                    bytes, *(B->fast_->cs));
        } else {
            /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(tail->dev_);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            tail->fast_->cs->memcpy(WA.hop_h, WA.R[WA.out], bytes);
            dpct::sync_barrier(WA.ev_hop, tail->fast_->cs);
            /* DPCT1093: The "B->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(B->dev_);
            maya::gpuport::stream_wait_event(B->fast_->cs, WA.ev_hop);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            B->fast_->cs->memcpy(WB.R[0], WA.hop_h, bytes);
        }
        if (!B->fast_window_layers(p0, T, err)) return false;
        tail = B;
    }
    // the head on the last part: every token's final hidden state, the output GEMV once for all, each pick
    FastState* FT = tail->fast_;
    auto& WT = FT->win;
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    for (int t = 0; t < T; ++t)
        if (g.mhc())
            gf::head_prep(WT.R[WT.out] + (size_t) t * hcE, tail->w_.at("output_norm.weight"), g.norm_eps, E,
                          WT.head_x + (size_t) t * E, (uint8_t*) WT.head_xq + (size_t) t * WT.xq_s, FT->cs);
        else   // glm-dsa L1-4: the plain residual's head (the token path's res_head)
            glmres::res_head(g, WT.R[WT.out] + (size_t) t * hcE, tail->w_.at("output_norm.weight"),
                             WT.head_x + (size_t) t * E, (uint8_t*) WT.head_xq + (size_t) t * WT.xq_s, FT->cs);
    const WSlot& ow = tail->ws_map_.at("output.weight");
    gf::MvJob o = {ow.q, WT.head_xq, WT.head_x, WT.logits, nullptr, 1.0f, ow.type, E, g.n_vocab};
    if (ow.type == 0) o.w = ow.f32;
    o.ncol = T;
    o.xq_cstride = (int64_t) WT.xq_s;
    o.xf_cstride = E;
    o.y_cstride = g.n_vocab;
    if (!gf::mv(&o, 1, FT->cs)) {
        err = "glm window: output head (type " + std::to_string(ow.type) + ")";
        return false;
    }
    if (sp != nullptr && (!sp->greedy || sp->penalty_last_n > 0)) {
        // row t is drawn with the counter the token loop would use for the token after tokens[t] (and, with
        // penalties, the history it would count: tokens[1..t] after what came before)
        tail->pick_tokens(WT.logits, T, *sp, tokens, 0, WT.tok, FT->cs);
    } else {
        tail->dump_logits(WT.logits, T, FT->cs);
        for (int t = 0; t < T; ++t) gf::argmax(WT.logits + (size_t) t * g.n_vocab, g.n_vocab, WT.tok + t, FT->cs);
    }
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    FT->cs->memcpy(WT.tok_h, WT.tok, (size_t)T * sizeof(int));
    hlap(WH.h_enqueue);
    // every part done (their captures for the drafter too)
    bool clash = false;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        auto& Wm = m->fast_->win;
        if (Wm.scr != nullptr && Wm.scr_h != nullptr)   // both groups' sticky words: [1], [3]
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            m->fast_->cs->memcpy(Wm.scr_h, Wm.scr + 1,
                                 3 * sizeof(unsigned int));
        m->fast_->cs->wait();
        if (Wm.scr_h != nullptr && ((Wm.scr_h[0] | Wm.scr_h[2]) & 0x80000000u) != 0u) clash = true;
    }
    if (clash && attempt == 0) {
        static bool told = false;
        if (!told) {
            told = true;
            std::fprintf(stderr, "glm window: a window's tokens took more scratch slots than a layer has - that window "
                                 "runs again token by token (said once)\n");
        }
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(m->dev_);
            m->spec_kda_copy(true);
            m->fast_->win.per_token = true;
            if (m->fast_->win.scr != nullptr) m->fast_->cs->memset(
                m->fast_->win.scr, 0, 4 * sizeof(unsigned int));
            m->fast_->win.ev_n = 0;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        continue;
    }
    break;
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("glm window: ") + maya::gpuport::error_name(e);
        return false;
    }
    if (gf::launch_errors() > 0) {
        err = "glm window: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    hlap(WH.h_wait);
    if (stag_trial >= 0 && !WH.per_token) {   // (a window that ran again token by token is not a sample)
        auto& st = WH.stag[T];
        const double ms = std::chrono::duration<double, std::milli>(hclk::now() - stag_t0).count();
        st.sum[stag_trial] += ms;
        st.mx[stag_trial] = std::max(st.mx[stag_trial], ms);
        ++st.n[stag_trial];
        if (st.n[0] >= kStagTrial && st.n[1] >= kStagTrial) {
            // each side's mean without its slowest window (a fetch or a first touch)
            const double one = (st.sum[0] - st.mx[0]) / (st.n[0] - 1), two = (st.sum[1] - st.mx[1]) / (st.n[1] - 1);
            st.pick = two <= one ? 1 : 0;
            std::fprintf(stderr, "glm window: %d-token windows measured - two staggered groups %.1f ms, one pass %.1f ms "
                                 "(%d windows each): %s from here (MAYA_GLM_WIN_STAGGER=1 / 0 forces one)\n",
                         T, two, one, kStagTrial, st.pick ? "staggered" : "one pass");
        }
    }
    {
        const Glm5Model* last = this;
        while (last->split_next_) last = last->split_next_.get();
        for (int t = 0; t < T; ++t) out[t] = last->fast_->win.tok_h[t];
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        m->pos_ = p0 + T;
        auto& W = m->fast_->win;
        if (W.uid != nullptr) {
            dpct::get_in_order_queue()
                .memcpy(W.uid_h.data(), W.uid, W.uid_h.size() * sizeof(int))
                .wait();
            for (int il = m->l0_; il < m->l1_; ++il) {
                if (!m->fast_->L[(size_t) il].moe) continue;
                std::vector<int> ids;
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < g.n_exp_used; ++i)
                        ids.push_back(W.uid_h[((size_t) (il - m->l0_) * kWinMax + t) * 8 + i]);
                W.u_picks += (int64_t) ids.size();
                std::sort(ids.begin(), ids.end());
                W.u_distinct += (int64_t) (std::unique(ids.begin(), ids.end()) - ids.begin());
                ++W.u_layers;
            }
        }
        if (W.ev_n == 0) continue;
        for (size_t i = 1; i < W.ev_n; ++i) {
            float a = 0.0f;
            if (DPCT_CHECK_ERROR(
                    a = (W.ev[i]
                             ->get_profiling_info<
                                 sycl::info::event_profiling::command_end>() -
                         W.ev[i - 1]
                             ->get_profiling_info<sycl::info::event_profiling::
                                                      command_start>()) /
                        1000000.0f) == 0) W.ev_ms[W.ev_name[i]] += a;
        }
        W.ev_n = 0;
        ++W.n_prof;
    }
    last_tok_ = out[T - 1];
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    hlap(WH.h_after);
    if (hprof) ++WH.h_n;
    return true;
}

void Glm5Model::win_kda_rows(int il, int t, float** proj, float** fa, float** ga, float** beta) {
    auto& W = fast_->win;
    if (W.kin == nullptr || il < 0 || il >= (int) W.kin_of.size() || W.kin_of[(size_t) il] < 0 || t < 0 ||
        t >= W.tmax)
        return;
    const KdaIn k = kda_in(g_, W.kin + (size_t) W.kin_of[(size_t) il] * W.kin_layer, W.tmax, t);
    for (int i = 0; i < 3; ++i) proj[i] = k.proj[i];
    *fa = k.fa;
    *ga = k.ga;
    *beta = k.beta;
}

// The window as a pipeline: token t's pass is the token path's (fast_layers on each part, the residual over the
// previous part's pinned rows), enqueued for every part before token t + 1's, so each part's stream takes token t + 1
// right after token t - the parts work on consecutive tokens at once, as a prompt's chunks do.  The KDA layers leave
// each token's projections in the window's input rows (window_commit replays the kept tokens from them after
// restoring the states saved at the start).  The last part picks each token as it finishes (its head row, argmax or
// sample, an event), so a caller can stop at the first wrong draft: win_pipe_settle + window_commit then queue the
// restore behind the tokens still in flight, and the next window's first token follows them (win_pipe_begin with
// fresh = false: no wait for the devices) instead of waiting for them to drain.  The rows a token crosses with (the
// hop slots and events, the embedding and head rows) alternate between two banks of kPipeMax a window, so the next
// window's tokens never write a slot a late token of this one still reads.
// Calls: win_pipe_begin(first token), win_pipe_push(each further token), win_pipe_pick(t) as each is needed, then
// win_pipe_settle (before window_commit) or win_pipe_end (every pick, the devices drained).
// window_pipe's crew: a thread a part, each running its part's share of the window's tokens in order (win_pipe_part)
// - the next part's thread waits until this one has RECORDED token t's hop event (`done`), then has its stream wait
// on it (each token its own event: the threads run out of turn)
struct Glm5Model::PipeCrew {
    struct Worker {
        std::thread th;
        std::mutex mu;
        std::condition_variable cv;
        std::deque<int> jobs;
        std::atomic<int> done{0};   // this window's tokens this part has enqueued
        bool quit = false;
        std::chrono::steady_clock::time_point t_begun;   // its begin done (win_pipe_begin_part), the first token next
        std::atomic<unsigned> commits{0};                // window_commit jobs this part has enqueued (win_commit_part)
    };
    std::vector<std::unique_ptr<Worker>> w;
    std::atomic<bool> failed{false};
    std::atomic<bool> fresh{false};   // this window's begin waits for the devices (win_pipe_begin_part)
    bool hold_last = false;           // decode_spec_pipe: hold the last part's jobs while the main thread drafts on it
    std::vector<int> held;
    std::vector<unsigned> commit_want;   // a commit not waited for (window_commit's wait = false): each part's count
    std::mutex emu;
    std::string err;
};

void Glm5Model::win_crew_stop() {
    if (crew_ == nullptr) return;
    for (auto& wk : crew_->w) {
        {
            std::lock_guard<std::mutex> lk(wk->mu);
            wk->quit = true;
        }
        wk->cv.notify_one();
    }
    for (auto& wk : crew_->w)
        if (wk->th.joinable()) wk->th.join();
    delete crew_;
    crew_ = nullptr;
}

// part k's share of window token t: its input (the embedding on the first part; else the previous part's rows, once
// its stream has them), its layers, its rows out (the hop slot and event, or on the last part the head row, the pick
// and its event)
bool Glm5Model::win_pipe_part(int k, int t, std::string &err) try {
    Glm5Model* m = this;
    Glm5Model* prev = nullptr;
    for (int i = 0; i < k; ++i) {
        prev = m;
        m = m->split_next_.get();
    }
    const Glm5Geometry& g = g_;
    const int E = g.n_embd;
    const size_t hcE = (size_t) g.hc * E;
    FastState* F = m->fast_;
    auto& W = F->win;
    const int64_t p = fast_->win.p0 + t;
    const int sl = W.bank * kPipeMax + t;   // this window's slot of token t
    const size_t needed_p2p_bytes = (size_t) kPipeSlots * hcE * sizeof(float);
    auto get_p2p_buf = [&](int src_dev, int dst_dev) -> float* {
        if (!enable_peer_cached(dst_dev, src_dev)) return nullptr;
        std::lock_guard<std::mutex> lk(p2p_mu);
        if (p2p_slot_buf[src_dev] != nullptr && p2p_slot_bytes[src_dev] < needed_p2p_bytes) {
            int cur = 0;
            cur = dpct::get_current_device_id();
            /* DPCT1093: The "src_dev" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(src_dev);
            sycl::free((void *) p2p_slot_buf[src_dev], dpct::get_in_order_queue());
            p2p_slot_buf[src_dev] = nullptr;
            p2p_slot_bytes[src_dev] = 0;
            /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(cur);
        }
        if (p2p_slot_buf[src_dev] == nullptr) {
            int cur = 0;
            cur = dpct::get_current_device_id();
            /* DPCT1093: The "src_dev" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(src_dev);
            if (DPCT_CHECK_ERROR(
                    p2p_slot_buf[src_dev] = (float *)sycl::malloc_device(
                        needed_p2p_bytes, dpct::get_in_order_queue())) == 0) {
                p2p_slot_bytes[src_dev] = needed_p2p_bytes;
            } else {
                /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
                (void)0;
                p2p_slot_buf[src_dev] = nullptr;
                p2p_slot_bytes[src_dev] = 0;
            }
            /* DPCT1093: The "cur" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(cur);
        }
        return p2p_slot_buf[src_dev];
    };
    /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(m->dev_);
    if (prev == nullptr) {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(W.emb + (size_t)sl * E, W.emb_h + (size_t)sl * E,
                      (size_t)E * sizeof(float));
        // glm-dsa L1-4: the part's input row through the same seam the token path and the batched window use.  On a
        // plain (hc 1) residual the arena is [0, 2E) residual pair + the first carried DSA layer's latent cache:
        // gf::embed_streams writes 4 * E floats unconditionally (the mHC convention), spilling 2E floats - whole
        // record rows at the front of that cache, on every pipelined token.  glmres::res_embed writes hc * E.
        glmres::res_embed(m->g_, W.emb + (size_t) sl * E, m->state_, F->cs);
    } else {
        maya::gpuport::stream_wait_event(F->cs, prev->fast_->win.ev_tok[sl]);
        if (float* pbuf = get_p2p_buf(prev->dev_, m->dev_)) {
            /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            dpct::async_dpct_memcpy(m->state_, m->dev_, pbuf + (size_t)sl * hcE,
                                    prev->dev_, hcE * sizeof(float), *(F->cs));
        } else {
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(m->state_, prev->fast_->win.hop_h + (size_t)sl * hcE,
                          hcE * sizeof(float));
        }
    }
    // (the window's serial into the device's word, ahead of its provisional routes - gf::ProvLog)
    if (t == 0 && F->prov_ser != 0 && F->prov_d != nullptr) gf::prov_tag(F->prov_d, F->prov_ser, F->cs);
    W.pipe_t = t;
    F->bnd_tokens.fetch_add(1, std::memory_order_relaxed);
    gf::set_skip(W.from != nullptr ? W.skip_d : nullptr);
    const bool ok = m->fast_layers(p, prev != nullptr, err);
    W.pipe_t = -1;
    if (!ok) {
        gf::set_skip(nullptr);
        return false;
    }
    if (m->split_next_) {
        gf::set_skip(nullptr);
        if (float* pbuf = get_p2p_buf(m->dev_, m->split_next_->dev_)) {
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(pbuf + (size_t)sl * hcE, m->state_,
                          hcE * sizeof(float));
        } else {
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(W.hop_h + (size_t)sl * hcE, m->state_,
                          hcE * sizeof(float));
        }
        dpct::sync_barrier(W.ev_tok[sl], F->cs);
        return true;
    }
    // the last part: this token's pick now - its head row, the output GEMV, the argmax (or row t's draw at the
    // counter the token loop would use), copied out with an event the caller waits for
    float* hx = W.head_x + (size_t) sl * E;
    void* hq = (uint8_t*) W.head_xq + (size_t) sl * W.xq_s;
    float* lg = W.logits + (size_t) sl * g.n_vocab;
    // glm-dsa L1-4: the plain residual's head (rms_q8 over the first n_embd; mHC keeps head_prep), as the batched
    // window's head at window()'s tail and the token path's res_head - head_prep hard-refuses n_embd > 4096
    // (its kernel's __shared__ float sm[4096]) and the glm-dsa packs carry n_embd 6144.
    glmres::res_head(m->g_, m->state_, m->w_.at("output_norm.weight"), hx, hq, F->cs);
    const WSlot& ow = m->ws_map_.at("output.weight");
    if (m->head_split_ready()) {
        if (!m->win_head_split(t, sl, hx, lg, err)) return false;
    } else {
        gf::MvJob o = {ow.q, hq, hx, lg, nullptr, 1.0f, ow.type, E, g.n_vocab};
        if (ow.type == 0) o.w = ow.f32;
        if (!gf::mv(&o, 1, F->cs)) {
            err = "glm window: output head (type " + std::to_string(ow.type) + ")";
            return false;
        }
        if (W.pick_sampled) {
            maya::kernels::SamplerParams sp = W.pick_sp;
            sp.counter += (uint64_t) t;
            // (penalties: this window's tokens 1..t before it - pick_tok, written before token t was queued)
            m->pick_tokens(lg, 1, sp, W.pick_tok + (sl - t), t, W.tok + sl, F->cs);
        } else {
            m->dump_logits(lg, 1, F->cs);
            gf::argmax(lg, g.n_vocab, W.tok + sl, F->cs);
        }
    }
    gf::set_skip(nullptr);
    /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
    F->cs->memcpy(W.tok_h + sl, W.tok + sl, sizeof(int));
    dpct::sync_barrier(W.ev_pick[sl], F->cs);
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// a pipelined window's pick on the last part with the head split (head_split_ready): the head input out to the
// helper, its columns [c0, V) there and [0, c0) here at once, then the two argmax pairs joined - or, sampling, the
// helper's logits copied in beside this half's - into W.tok + sl: the whole row's pick (see head_split_link).
// A NATIVE half's rows take the q8_1 activations (mv's rule: a quantized type's job without them is refused - the
// EXL3 half this was written for took the floats alone), so the slot's q8_1 is staged beside its floats.  Any miss -
// no staging, no q8_1, or the helper's half refusing its launch - runs the WHOLE head here instead: the pick is
// still made, a request never fails on the split
bool Glm5Model::win_head_split(int t, int sl, const float* hx, float* lg, std::string& err) {
    FastState* F = fast_;
    auto& W = F->win;
    const Glm5Geometry& g = g_;
    const int E = g.n_embd, V = (int) g.n_vocab, c0 = head_c0_, nc = V - c0;
    Glm5Model* h = head_helper_;
    const size_t xq_b = (size_t) E / 32 * 36;   // a slot's q8_1 activations (head_xq's own bytes)
    const WSlot& hw = h->ws_map_.at("output.weight.hi");
    const bool hi_xq = hw.type != maya::kernels::exl3::kTypeEXL3 && hw.type != gf::kTypeF32 && hw.type != gf::kTypeBF16;
    bool ok_h = !hi_xq || (W.head_xq != nullptr && h->hh_xq_ != nullptr && ht_xq_h_ != nullptr);
    if (ok_h) {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(ht_x_h_ + (size_t)sl * E, hx, (size_t)E * sizeof(float));
        if (hi_xq)
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(ht_xq_h_ + (size_t)sl * xq_b,
                          (const uint8_t *)W.head_xq + (size_t)sl * W.xq_s,
                          xq_b);
        dpct::sync_barrier(ht_ev_[sl], F->cs);
        // the helper's half on its own stream, skipped with the token past a wrong draft by its own flag (the skip word is
        // mapped for every device; this device's flag is not the helper's)
        gf::set_skip(nullptr);
        /* DPCT1093: The "h->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(h->dev_);
        maya::gpuport::stream_wait_event(h->hh_s_, ht_ev_[sl]);
        if (W.from != nullptr && h->hh_skip_d_ != nullptr) {
            gf::skip_gate(W.from, t, h->hh_skip_d_, h->hh_s_);
            gf::set_skip(h->hh_skip_d_);
        }
        float* hxd = h->hh_x_ + (size_t) sl * E;
        float* hlg = h->hh_lg_ + (size_t) sl * nc;
        int* hpr = h->hh_pair_ + (size_t) sl * 2;
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        h->hh_s_->memcpy(hxd, ht_x_h_ + (size_t)sl * E,
                         (size_t)E * sizeof(float));
        const void* hqx = nullptr;
        if (hi_xq) {
            hqx = h->hh_xq_ + (size_t) sl * xq_b;
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            h->hh_s_->memcpy((void *)hqx, ht_xq_h_ + (size_t)sl * xq_b, xq_b);
        }
        const gf::MvJob oh = {hw.q, hqx, hxd, hlg, nullptr, 1.0f, hw.type, E, nc};
        ok_h = gf::mv(&oh, 1, h->hh_s_);
        if (W.pick_sampled) {
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            h->hh_s_->memcpy(ht_lg_h_ + (size_t)sl * nc, hlg,
                             (size_t)nc * sizeof(float));
        } else {
            gf::argmax_pair(hlg, nc, hpr, h->hh_s_);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            h->hh_s_->memcpy(ht_pair_h_ + (size_t)sl * 2, hpr, 2 * sizeof(int));
        }
        dpct::sync_barrier(h->hh_ev_[sl], h->hh_s_);
        gf::set_skip(nullptr);
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        gf::set_skip(W.from != nullptr ? W.skip_d : nullptr);
    }
    if (!ok_h) {
        // no staged q8_1 for a native half, or the helper's half refused: the whole row here, the unsplit pick -
        // said once, the request never fails on it
        static std::atomic<int> said{0};
        if (!said.exchange(1))
            std::fprintf(stderr, "glm window: the head's whole row on CUDA%d (the helper's half unavailable)\n", dev_);
        const WSlot& ow = ws_map_.at("output.weight");
        gf::MvJob o = {ow.q, W.head_xq ? (const void*) ((uint8_t*) W.head_xq + (size_t) sl * W.xq_s) : nullptr, hx, lg,
                       nullptr, 1.0f, ow.type, E, V};
        if (ow.type == 0) o.w = ow.f32;
        if (!gf::mv(&o, 1, F->cs)) {
            err = "glm window: output head (type " + std::to_string(ow.type) + ")";
            return false;   // (the unsplit pick's own failure: a true fatal)
        }
        if (W.pick_sampled) {
            maya::kernels::SamplerParams sp = W.pick_sp;
            sp.counter += (uint64_t) t;
            pick_tokens(lg, 1, sp, W.pick_tok + (sl - t), t, W.tok + sl, F->cs);
        } else {
            gf::argmax(lg, V, W.tok + sl, F->cs);
        }
        return true;
    }
    // this part's half, then the join
    const WSlot& lw = ws_map_.at("output.weight.lo");
    const gf::MvJob o = {lw.q, W.head_xq ? (const void*) ((uint8_t*) W.head_xq + (size_t) sl * W.xq_s) : nullptr, hx, lg,
                         nullptr, 1.0f, lw.type, E, c0};
    if (!gf::mv(&o, 1, F->cs)) {
        err = "glm window: the head's half";
        return false;
    }
    if (W.pick_sampled) {
        maya::gpuport::stream_wait_event(F->cs, h->hh_ev_[sl]);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(lg + c0, ht_lg_h_ + (size_t)sl * nc,
                      (size_t)nc * sizeof(float));
        maya::kernels::SamplerParams sp = W.pick_sp;
        sp.counter += (uint64_t) t;
        pick_tokens(lg, 1, sp, W.pick_tok + (sl - t), t, W.tok + sl, F->cs);
    } else {
        int* own = ht_pair_d_ + (size_t) sl * 4;
        gf::argmax_pair(lg, c0, own, F->cs);
        maya::gpuport::stream_wait_event(F->cs, h->hh_ev_[sl]);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        F->cs->memcpy(own + 2, ht_pair_h_ + (size_t)sl * 2, 2 * sizeof(int));
        gf::argmax_join(own, own + 2, c0, W.tok + sl, F->cs);
        // MAYA_GLM_HEAD_SPLIT_CHECK=1 (debug, slower): the whole row's GEMV and argmax too, the picks compared on the
        // host (the count printed at exit)
        static const bool check = getenv("MAYA_GLM_HEAD_SPLIT_CHECK") != nullptr;
        if (check) {
            static float* clg = nullptr;
            static int* ctok = nullptr;
            static int* pair_h = nullptr;
            if (clg == nullptr) {
                clg = sycl::malloc_device<float>((size_t)V,
                                                 dpct::get_in_order_queue());
                ctok = sycl::malloc_device<int>(1, dpct::get_in_order_queue());
                /* DPCT1048: The original value cudaHostAllocDefault is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
                pair_h = sycl::malloc_host<int>(3, dpct::get_in_order_queue());
            }
            const WSlot& ow = ws_map_.at("output.weight");
            // (the q8_1 too: the whole row's sums in the halves' own form, bit for bit against the join)
            const gf::MvJob of = {ow.q, W.head_xq ? (const void*) ((uint8_t*) W.head_xq + (size_t) sl * W.xq_s)
                                                  : nullptr,
                                  hx, clg, nullptr, 1.0f, ow.type, E, V};
            gf::set_skip(nullptr);
            gf::mv(&of, 1, F->cs);
            gf::argmax(clg, V, ctok, F->cs);
            gf::set_skip(W.from != nullptr ? W.skip_d : nullptr);
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(pair_h, W.tok + sl, sizeof(int));
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(pair_h + 1, ctok, sizeof(int));
            // (a token past a wrong draft skipped this half's GEMV: its pick is never read - not compared)
            if (W.from != nullptr && W.skip_d != nullptr)
                /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
                F->cs->memcpy(pair_h + 2, W.skip_d, sizeof(int));
            else
                DPCT_CHECK_ERROR(F->cs->memset(ctok, 0, 0)), pair_h[2] = 0;
            static std::atomic<long> n_cmp{0}, n_diff{0};
            static struct Report {
                ~Report() { std::fprintf(stderr, "glm head split check: %ld picks, %ld differ\n", n_cmp.load(), n_diff.load()); }
            } report;
            (void) report;
            F->cs->submit([&](sycl::handler &cgh) {
                cgh.host_task([=]() {
                    const void *p = (pair_h);
                        const int *v = (const int *)p;
                            if (v[2] != 0) return;
                        n_cmp.fetch_add(1);
                            if (v[0] != v[1]) n_diff.fetch_add(1);
                });
            });
        }
    }
    return true;
}

// MAYA_GLM_MTP_HEAD_SPLIT (A/B): the DRAFT sweep's tail onto the pick helper - fast_mtp calls this before its own
// launch with its first head job (o0), its n_out taken down to this part's share [0, c0) on success.  The helper's
// hi half already covers the tail (the draft vocabulary's leading block runs past c0 and every gathered extra sits
// above it), so NOTHING is uploaded: the helper sweeps its own rows [c0, mtp_dv) on dflash's idle hd_ staging, on
// its own hd_s_ (behind a window's late picks), and the slice lands back in the SAME logits row - fast_mtp's one
// argmax over it all is then the unsplit sweep's pick bit for bit (the same weight rows, the same q8_1 bits, the
// same kernel; a tie across the boundary meets the one argmax's own rule).  Peer copies between peered parts, a
// pinned hop otherwise - either way the chain never touches the host.  Any miss: false, o0 untouched (the unsplit
// sweep, as before)
bool Glm5Model::mtp_head_split(void *o0, dpct::queue_ptr s) try {
    gf::MvJob* o = (gf::MvJob*) o0;
    FastState* F = fast_;
    Glm5Model* h = head_helper_;
    const int E = g_.n_embd, hi = F->mtp_dv - head_c0_;
    const auto hw = h->ws_map_.find("output.weight.hi");
    if (!head_split_ready() || hi <= 0 || hw == h->ws_map_.end() || hw->second.type != o->type || o->type == 0)
        return false;
    const size_t xq_b = (size_t) E / 32 * 36, xf_b = (size_t) E * sizeof(float), lg_b = (size_t) hi * sizeof(float);
    if (hd_ev_in_ == nullptr) {
        // once: the go / done events on their recording devices, the helper's q8_1 staging, and the hop for the
        // unpeered case (dflash's hd_x_ / hd_lg_ / hd_s_ ride again - a draft head's own staging, idle on an MTP
        // recipe; its dflash use and this are different decode modes)
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        hd_ev_in_ = new sycl::event();
        /* DPCT1093: The "h->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(h->dev_);
        if (DPCT_CHECK_ERROR(hd_ev_out_ = new sycl::event()) != 0 ||
            DPCT_CHECK_ERROR(h->hd_xq_ = (float *)sycl::malloc_device(
                                 xq_b, dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            hd_ev_out_ = nullptr; // (no staging: no split, this boot)
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
        hd_pin_ = !(enable_peer_cached(h->dev_, dev_) && enable_peer_cached(dev_, h->dev_));
        /* DPCT1048: The original value cudaHostAllocPortable is not meaningful in the migrated code and was removed or replaced with 0. You may need to check the migrated code. */
        if (hd_pin_ &&
            DPCT_CHECK_ERROR(
                hd_hop_h_ = (uint8_t *)sycl::malloc_host(
                    xq_b + xf_b + lg_b, dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev_);
            return false;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        std::fprintf(stderr, "glm mtp: CUDA%d drafts its head rows [0, %d) and CUDA%d [%d, %d) at once "
                             "(MAYA_GLM_MTP_HEAD_SPLIT)\n", dev_, head_c0_, h->dev_, head_c0_, F->mtp_dv);
    }
    // the helper's slice: go (this part's activations ready) -> stage -> sweep -> back into the logits row -> done
    if (hd_pin_) {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(hd_hop_h_, F->head_xq, xq_b);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(hd_hop_h_ + xq_b, F->head_x, xf_b);
    }
    dpct::sync_barrier(hd_ev_in_, s);
    /* DPCT1093: The "h->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(h->dev_);
    maya::gpuport::stream_wait_event(h->hd_s_, hd_ev_in_);
    if (hd_pin_) {
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        h->hd_s_->memcpy(h->hd_xq_, hd_hop_h_, xq_b);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        h->hd_s_->memcpy(h->hd_x_, hd_hop_h_ + xq_b, xf_b);
    } else {
        /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        dpct::async_dpct_memcpy(h->hd_xq_, h->dev_, F->head_xq, dev_, xq_b,
                                *(h->hd_s_));
        /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        dpct::async_dpct_memcpy(h->hd_x_, h->dev_, F->head_x, dev_, xf_b,
                                *(h->hd_s_));
    }
    gf::MvJob jh{hw->second.q, h->hd_xq_, h->hd_x_, h->hd_lg_, nullptr, 1.0f, o->type, E, hi};
    if (!gf::mv(&jh, 1, h->hd_s_)) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        return false;   // (the helper refused the shape: the unsplit sweep - nothing of it was written)
    }
    if (hd_pin_)
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        h->hd_s_->memcpy(hd_hop_h_ + xq_b + xf_b, h->hd_lg_, lg_b);
    else
        /* DPCT1124: cudaMemcpyPeerAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        dpct::async_dpct_memcpy(F->mtp_logits + head_c0_, dev_, h->hd_lg_,
                                h->dev_, lg_b, *(h->hd_s_));
    dpct::sync_barrier(hd_ev_out_, h->hd_s_);
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    o->n_out = head_c0_;   // this part's share; the gathered extras stay with it (all above the vocabulary's tail)
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// the helper's slice back before the pick: the logits row whole again, in stream order (fast_mtp's one argmax)
void Glm5Model::mtp_head_split_join(dpct::queue_ptr s) {
    maya::gpuport::stream_wait_event(s, hd_ev_out_);
    if (hd_pin_) {
        const size_t xq_b = (size_t) g_.n_embd / 32 * 36, xf_b = (size_t) g_.n_embd * sizeof(float);
        /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
        s->memcpy(fast_->mtp_logits + head_c0_, hd_hop_h_ + xq_b + xf_b,
                  (size_t)(fast_->mtp_dv - head_c0_) * sizeof(float));
    }
}

// MAYA_GLM_WIN_THREADS=0: the window's tokens enqueued by the calling thread alone (A/B)
static bool win_threads_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_WIN_THREADS");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return on;
}

// a part's own share of a pipelined window's begin: a fresh window waits for its device; the tiers' boundary (their
// moves go live; it waits for the part's routes so far) when the device is idle - after the first parts the late
// tokens skip their work, so most are; the later ones catch up on a fresh window - and the recurrent states' backup
bool Glm5Model::win_pipe_begin_part(bool fresh, std::string &err) try {
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (fresh) fast_->cs->wait();
    bool idle = fresh;
    // (same answers - glmfast::same_answers, default: the boundary on the fresh windows alone - whether a part happened
    //  to be idle is timing, and every boundary counts toward when the tier moves go live: other experts on the CPU
    //  lane, other bits, from start to start)
    if (!idle && !glmfast::same_answers()) {
        idle = ((fast_->cs)->ext_oneapi_empty() ? 0 : 1) == 0;
        /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
        if (!idle) 0;
    }
    if (idle && !fast_boundary(err)) return false;
    // (a fresh window - the first of a decode, every 8th - backs up whatever the last commit left)
    const bool cur = kda_bak_cur_ && !fresh;
    kda_bak_cur_ = false;
    if (!cur && !spec_kda_copy(false, true)) {
        err = "glm window: the recurrent-state backup did not allocate";
        return false;
    }
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::win_pipe_begin(int32_t first, std::string& err, const maya::kernels::SamplerParams* sp,
                               bool fresh) {
    const bool hold_last = first < 0;
    if (hold_last) first = -1 - first;
    if (fast_ == nullptr) {
        err = "glm window: needs the fast path";
        return false;
    }
    if (pos_ + 1 > max_ctx_) {
        err = "glm window: past the context";
        return false;
    }
    const int64_t p0 = pos_;
    int n_parts = 0;
    // a fresh window waits for the devices; one that follows a window's late tokens only queues behind them.  Each
    // part's begin (win_pipe_begin_part) runs on its crew thread ahead of its share of the first token, the parts at
    // once: here, one after the other, the idle parts' boundaries held the first part's anchor ~1.7 ms (and the
    // drafter's start behind it; EXL3-4.05bpw over 9 GPUs).  MAYA_GLM_WIN_THREADS=0: here, as before
    const bool crew_on = split_next_ != nullptr && win_threads_on();
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        ++n_parts;
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (!m->win_alloc(kWinMax, err)) return false;
        if (!crew_on && !m->win_pipe_begin_part(fresh, err)) return false;
        auto& W = m->fast_->win;
        W.p0 = p0;
        W.T = 0;
        W.per_token = false;
        W.piped = true;
        W.bank ^= 1;
        W.pick_sampled = sp != nullptr && (!sp->greedy || sp->penalty_last_n > 0);   // (penalties: the sampler's pick)
        if (W.pick_sampled) W.pick_sp = *sp;
    }
    // the tokens past a wrong draft skip their heavy kernels (MAYA_GLM_WIN_SKIP=0: they run anyway)
    static const bool skip_on = [] {
        const char* v = getenv("MAYA_GLM_WIN_SKIP");
        return v == nullptr || std::atoi(v) != 0;
    }();
    {
        auto& WH = fast_->win;
        WH.from_h[WH.bank] = 1 << 30;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
            m->fast_->win.from = skip_on ? WH.from_h + WH.bank : nullptr;
    }
    // ... and since whether such a token ran is timing, the routes of every token after the first are PROVISIONAL
    // (gf::ProvLog): no lasting tier trace until window_commit keeps or drops them - the same expert placement from
    // start to start.  MAYA_GLM_WIN_PROV=0: their tier moves count at once, as before (A/B; not steady on a split)
    static const bool prov_on = [] {
        const char* v = getenv("MAYA_GLM_WIN_PROV");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (skip_on && prov_on) {
        win_serial_ = win_serial_ % gf::kProvSerMask + 1;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            FastState* F = m->fast_;
            if (F->prov_ser != 0) {   // (a window that ended without its commit - an error: its drafts' routes drop)
                F->prov_keep[(unsigned int) F->prov_ser & 63u].store(((uint64_t) (unsigned int) F->prov_ser << 8) | 1u,
                                                                     std::memory_order_release);
                F->prov_ser = 0;
            }
            if (F->prov_d == nullptr) {
                const int stride = g_.n_layers + 2;   // (a log entry per layer, the NextN block's included)
                const size_t bytes = gf::prov_bytes(stride, kPipeMax);
                /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
                dpct::select_device(m->dev_);
                int* d = nullptr;
                const int head[2] = {0, stride};
                if (DPCT_CHECK_ERROR(d = (int *)sycl::malloc_device(
                                         bytes, dpct::get_in_order_queue())) !=
                        0 ||
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue()
                                         .memset(d, 0, bytes)
                                         .wait()) != 0 ||
                    /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
                    DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                        d, head, sizeof(head)).wait()) != 0) {
                    if (d != nullptr) sycl::free((void *) d, dpct::get_in_order_queue());
                    err = "glm window: the provisional route log did not allocate";
                    return false;
                }
                F->prov_d = d;
            }
            F->prov_ser = (int) win_serial_;
        }
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (n_parts > 1 && win_threads_on()) {
        if (crew_ == nullptr) {
            crew_ = new PipeCrew();
            for (int k = 0; k < n_parts; ++k) {
                crew_->w.emplace_back(new PipeCrew::Worker());
                PipeCrew::Worker* wk = crew_->w.back().get();
                PipeCrew::Worker* before = k > 0 ? crew_->w[(size_t) k - 1].get() : nullptr;
                wk->th = std::thread([this, k, wk, before] {
                    for (;;) {
                        int t = -1;
                        {
                            std::unique_lock<std::mutex> lk(wk->mu);
                            wk->cv.wait(lk, [&] { return wk->quit || !wk->jobs.empty(); });
                            if (wk->jobs.empty()) return;
                            t = wk->jobs.front();
                            wk->jobs.pop_front();
                        }
                        std::string e;
                        // a commit (window_commit: -1 - its kept tokens): this part's restore and replay
                        if (t < 0) {
                            Glm5Model* m = this;
#pragma unroll
                            for (int i = 0; i < k; ++i)
                                m = m->split_next_.get();
                            m->win_commit_part(-1 - t);
                            wk->commits.fetch_add(1, std::memory_order_release);
                            continue;
                        }
                        // a window's first token: this part's begin first, beside the other parts'
                        if (t == 0 && !crew_->failed.load(std::memory_order_relaxed)) {
                            Glm5Model* m = this;
#pragma unroll
                            for (int i = 0; i < k; ++i)
                                m = m->split_next_.get();
                            if (!m->win_pipe_begin_part(crew_->fresh.load(std::memory_order_acquire), e)) {
                                std::lock_guard<std::mutex> lk(crew_->emu);
                                if (crew_->err.empty()) crew_->err = e;
                                crew_->failed.store(true);
                            }
                            wk->t_begun = std::chrono::steady_clock::now();
                        }
                        // the previous part's event t is recorded (by its thread) before this stream waits on it
                        while (before != nullptr && before->done.load(std::memory_order_acquire) <= t &&
                               !crew_->failed.load(std::memory_order_relaxed))
                            std::this_thread::yield();
                        if (!crew_->failed.load(std::memory_order_relaxed) && !win_pipe_part(k, t, e)) {
                            std::lock_guard<std::mutex> lk(crew_->emu);
                            if (crew_->err.empty()) crew_->err = e;
                            crew_->failed.store(true);
                        }
                        wk->done.store(t + 1, std::memory_order_release);
                    }
                });
            }
        }
        crew_->failed.store(false);
        crew_->err.clear();
        crew_->fresh.store(fresh, std::memory_order_release);
        crew_->hold_last = hold_last;
        crew_->held.clear();
        for (auto& wk : crew_->w) wk->done.store(0);
    }
    return win_pipe_push(first, err);
}

bool Glm5Model::win_pipe_push(int32_t token, std::string& err) {
    if (token < 0) {
        if (crew_ != nullptr && crew_->hold_last && !crew_->w.empty()) {
            crew_->hold_last = false;
            auto& wk = crew_->w.back();
            {
                std::lock_guard<std::mutex> lk(wk->mu);
                for (int ht : crew_->held) wk->jobs.push_back(ht);
                crew_->held.clear();
            }
            wk->cv.notify_one();
        }
        return true;
    }
    const Glm5Geometry& g = g_;
    const int E = g.n_embd;
    FastState* F0 = fast_;
    auto& W0 = F0->win;
    const int t = W0.T;
    const int64_t p = W0.p0 + t;
    if (t >= kPipeMax || p + 1 > max_ctx_) {
        err = "glm window: past " + std::to_string(kPipeMax) + " pipelined tokens or the context";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm window: no embedding dequantizer";
        return false;
    }
    float* row = W0.emb_h + (size_t) (W0.bank * kPipeMax + t) * E;
    tt->to_float(pack_emb_src_ + (size_t) token * ggml_row_size((ggml_type) pack_emb_type_, E), row, E);
    if (const float* img = image_row(p)) std::memcpy(row, img, (size_t) E * sizeof(float));
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        m->fast_->win.pick_tok[W0.bank * kPipeMax + t] = token;   // (before token t is queued: its pick reads them)
        m->fast_->win.T = t + 1;
    }
    if (crew_ != nullptr && win_threads_on() && split_next_ != nullptr) {
        // each part's thread takes it in turn (except the last part while hold_last is set for drafting)
        for (size_t k = 0; k < crew_->w.size(); ++k) {
            if (crew_->hold_last && k + 1 == crew_->w.size()) {
                crew_->held.push_back(t);
                continue;
            }
            auto& wk = crew_->w[k];
            {
                std::lock_guard<std::mutex> lk(wk->mu);
                wk->jobs.push_back(t);
            }
            wk->cv.notify_one();
        }
        return true;
    }
    int k = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++k)
        if (!win_pipe_part(k, t, err)) return false;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}

// every part's share of this window's tokens enqueued (a crew's threads done with them); false if one failed
bool Glm5Model::win_pipe_settle(std::string& err) {
    if (crew_ == nullptr || !win_threads_on() || split_next_ == nullptr) return true;
    const int T = fast_->win.T;
    for (auto& wk : crew_->w)
        while (wk->done.load(std::memory_order_acquire) < T) std::this_thread::yield();
    if (crew_->failed.load()) {
        std::lock_guard<std::mutex> lk(crew_->emu);
        err = crew_->err.empty() ? "glm window: a part's enqueue failed" : crew_->err;
        return false;
    }
    return true;
}

// (MAYA_GLM_DFLASH_TL) when part k's crew thread finished its begin for this window's first token
std::chrono::steady_clock::time_point Glm5Model::win_pipe_begun_at(int k) const {
    if (crew_ == nullptr || k < 0 || k >= (int) crew_->w.size()) return {};
    return crew_->w[(size_t) k]->t_begun;
}

// window tokens t.. follow a wrong draft: their kernels still queued skip their work
void Glm5Model::win_pipe_cancel_from(int t) {
    auto& WH = fast_->win;
    if (WH.from_h == nullptr) return;
    WH.from_h[WH.bank] = t;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

void Glm5Model::win_pipe_drain() {
    win_commit_wait();
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (m->fast_ != nullptr) m->fast_->cs->wait();
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
}

// the pick after window token t (its row through the last part), waiting for it
bool Glm5Model::win_pipe_pick(int t, int32_t &pick, std::string &err) try {
    Glm5Model* tail = this;
    while (tail->split_next_) tail = tail->split_next_.get();
    auto& WT = tail->fast_->win;
    if (t < 0 || t >= WT.T) {
        err = "glm window: no token " + std::to_string(t) + " in the window";
        return false;
    }
    if (crew_ != nullptr && win_threads_on() && split_next_ != nullptr) {
        PipeCrew::Worker* last = crew_->w.back().get();
        while (last->done.load(std::memory_order_acquire) <= t && !crew_->failed.load()) std::this_thread::yield();
        if (crew_->failed.load()) return win_pipe_settle(err);
    }
    const int sl = WT.bank * kPipeMax + t;
    /* DPCT1093: The "tail->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(tail->dev_);
    dpct::err0 e = 1;
    // (a short spin, then a sleep backoff: the yield-only loop once cost ~700 queries a token, 4-5 ms of API
    // overhead; the pick gates the next draft's cancel, so ~50-100 us of added latency is the cheaper side)
    for (int i = 0; e == 1; ++i) {
        e = dpct::sycl_event_query(WT.ev_pick[sl]);
        if (i < 8) std::this_thread::yield();
        else std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    if (e != 0 || gf::launch_errors() > 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        err = std::string("glm window: ") +
              (e != 0 ? maya::gpuport::error_name(e)
                      : "a kernel launch failed");
        return false;
    }
    pick = WT.tok_h[sl];
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool Glm5Model::win_pipe_end(int32_t* out, std::string& err) {
    const int T = fast_->win.T;
    const int64_t p0 = fast_->win.p0;
    for (int t = 0; t < T; ++t)
        if (!win_pipe_pick(t, out[t], err)) return false;
    if (!win_pipe_settle(err)) return false;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->win_prov_commit(T);   // (every token kept)
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        m->fast_->cs->wait();
    }
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("glm window: ") + maya::gpuport::error_name(e);
        return false;
    }
    if (gf::launch_errors() > 0) {
        err = "glm window: " + std::to_string(gf::launch_errors()) + " kernel launch(es) failed (see stderr)";
        return false;
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        m->pos_ = p0 + T;
        // MAYA_GLM_PROF: the T tokens' phases on each part (its "start" holds the wait for the previous part)
        if (m->fast_->prof_on) {
            m->fast_->collect();
            if (m->fast_->ptokens > 0) m->fast_->ptokens += (uint64_t) T - 1;
        }
    }
    last_tok_ = out[T - 1];
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    return true;
}

bool Glm5Model::window_pipe(const int32_t* tokens, int T, int32_t* out, std::string& err,
                            const maya::kernels::SamplerParams* sp) {
    if (fast_ == nullptr || T < 1 || T > kPipeMax) {
        err = "glm window: needs the fast path and 1.." + std::to_string(kPipeMax) + " tokens";
        return false;
    }
    if (pos_ + T > max_ctx_) {
        err = "glm window: past the context";
        return false;
    }
    static const bool hprof = getenv("MAYA_GLM_WIN_PROF") != nullptr;
    using hclk = std::chrono::steady_clock;
    auto h0 = hclk::now();
    const auto hlap = [&](double& acc) {
        if (!hprof) return;
        const auto t = hclk::now();
        acc += std::chrono::duration<double, std::milli>(t - h0).count();
        h0 = t;
    };
    auto& WH = fast_->win;
    if (!win_pipe_begin(tokens[0], err, sp)) return false;
    hlap(WH.h_setup);
    for (int t = 1; t < T; ++t)
        if (!win_pipe_push(tokens[t], err)) return false;
    hlap(WH.h_enqueue);
    if (!win_pipe_end(out, err)) return false;
    hlap(WH.h_wait);
    if (hprof) ++WH.h_n;
    return true;
}

void Glm5Model::win_prof_report() {
    if (fast_ != nullptr && fast_->win.h_n > 0) {
        auto& W = fast_->win;
        const double n = (double) W.h_n;
        std::fprintf(stderr, "glm window host (%lld windows): setup %.2f ms | enqueue %.2f ms | wait for the GPUs %.2f ms | "
                             "after %.2f ms\n", (long long) W.h_n, W.h_setup / n, W.h_enqueue / n, W.h_wait / n,
                     W.h_after / n);
        W.h_setup = W.h_enqueue = W.h_wait = W.h_after = 0;
        W.h_n = 0;
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (m->fast_ == nullptr) continue;
        auto& W = m->fast_->win;
        if (W.n_prof > 0) {
            double tot = 0;
            std::string line;
            for (const auto& kv : W.ev_ms) tot += kv.second;
            for (const auto& kv : W.ev_ms) {
                char b[64];
                std::snprintf(b, sizeof b, " %s %.2f", kv.first.c_str(), kv.second / W.n_prof);
                line += b;
            }
            std::fprintf(stderr, "glm window prof CUDA%d (%lld windows, layers [%d, %d)): %.2f ms a window -%s\n", m->dev_,
                         (long long) W.n_prof, m->l0_, m->l1_, tot / W.n_prof, line.c_str());
        }
        W.ev_ms.clear();
        W.n_prof = 0;
        if (W.u_layers > 0)
            std::fprintf(stderr, "glm window union CUDA%d: %.2f distinct experts of %.2f routed a window layer (%.0f%%)\n",
                         m->dev_, (double) W.u_distinct / W.u_layers, (double) W.u_picks / W.u_layers,
                         100.0 * (double) W.u_distinct / (double) std::max<int64_t>(1, W.u_picks));
        W.u_layers = W.u_distinct = W.u_picks = 0;
    }
}

// one part's share of window_commit for a window of more tokens than kept: the recurrent states as they were before
// the window, then the kept tokens again (their inputs as the window computed them; the outputs go to scratch)
void Glm5Model::win_commit_part(int n_keep) {
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    auto& W = F->win;
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    // the kept tokens replayed onto the backup (the states before the window) through every recurrent layer at once,
    // then the backup copied to the live states: one copy (not a restore and the next window's backup) and two
    // launches a token (not two a token and layer).  MAYA_GLM_WIN_REPLAY=0: restored, then layer by layer (A/B)
    static const bool batched = [] {
        const char* v = getenv("MAYA_GLM_WIN_REPLAY");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (batched && F->rep != nullptr && kda_bak_ != nullptr && g.kda_head_dim == 128) {
        const size_t sd = (size_t) g.d_inner() * g.kda_head_dim;
        const size_t run = sd + (size_t) 3 * g.d_inner() * (g.d_conv - 1);
        const size_t di = (size_t) g.d_inner();
        std::vector<int> layers;
        for (int il = l0_; il < l1_; ++il)
            if (g.is_recr(il)) layers.push_back(il);
        for (int t = 0; t < n_keep; ++t)
            for (size_t c0 = 0; c0 < layers.size(); c0 += gf::kKdaLayers) {
                gf::KdaPrepArgs pa[gf::kKdaLayers];
                gf::KdaRecArgs ra[gf::kKdaLayers];
                const int n = (int) std::min<size_t>(gf::kKdaLayers, layers.size() - c0);
                for (int i = 0; i < n; ++i) {
                    const int il = layers[c0 + (size_t) i];
                    const auto& Ly = F->L[(size_t) il];
                    float* bak = kda_bak_ + (c0 + (size_t) i) * run;
                    float* sc = F->rep + (size_t) i * 5 * di;
                    const KdaIn in = kda_in(g, W.kin + (size_t) W.kin_of[(size_t) il] * W.kin_layer, W.tmax, t);
                    gf::KdaPrepArgs& k = pa[i];
                    for (int r = 0; r < 3; ++r) {
                        k.proj[r] = in.proj[r];
                        k.conv_w[r] = Ly.conv[r];
                        k.out[r] = sc + (size_t) r * di;
                    }
                    k.conv_state = bak + sd;
                    k.fa = in.fa;
                    k.ga = in.ga;
                    k.f_b = Ly.f_b;
                    k.g_b = Ly.g_b;
                    k.dt_bias = Ly.dt_bias;
                    k.ssm_a = Ly.ssm_a;
                    k.lower_bound = g.kda_lb;
                    k.g1 = sc + 3 * di;
                    k.g2 = sc + 4 * di;
                    k.n_head = g.n_head;
                    k.head_dim = g.kda_head_dim;
                    k.d_conv = g.d_conv;
                    gf::KdaRecArgs& r = ra[i];
                    r.q = k.out[0];
                    r.k = k.out[1];
                    r.v = k.out[2];
                    r.g1 = k.g1;
                    r.beta_raw = in.beta;
                    r.state = bak;
                    r.g2 = k.g2;
                    r.norm_w = Ly.ssm_norm;
                }
                gf::kda_layers(pa, ra, n, g.norm_eps, F->cs);
            }
        for (size_t i = 0; i < layers.size(); ++i)
            /* DPCT1124: cudaMemcpyAsync is migrated to asynchronous memcpy API. While the origin API might be synchronous, it depends on the type of operand memory, so you may need to call wait() on event return by memcpy API to ensure synchronization behavior. */
            F->cs->memcpy(state_ + kda_S_[(size_t)layers[i]],
                          kda_bak_ + i * run, run * sizeof(float));
        kda_bak_cur_ = true;
        return;
    }
    spec_kda_copy(true);
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.recr) continue;
        float* base = W.kin + (size_t) W.kin_of[(size_t) il] * W.kin_layer;
        for (int t = 0; t < n_keep; ++t)
            kda_token(F, Ly, g, kda_in(g, base, W.tmax, t), state_ + kda_conv_[(size_t) il], state_ + kda_S_[(size_t) il],
                      F->gated_q, F->cs);
    }
}

// this part's share of a provisional window's commit (gf::ProvLog): prov_commit on its stream, then the keep out to
// its service thread (fast_prov_resolve) - once a window
void Glm5Model::win_prov_commit(int keep) {
    FastState* F = fast_;
    if (F == nullptr || F->prov_ser == 0) return;
    const unsigned int ser = (unsigned int) F->prov_ser;
    F->prov_ser = 0;
    keep = std::max(1, std::min(keep, 255));
    if (F->prov_d != nullptr && F->win.T > 1) {
        /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(dev_);
        gf::prov_commit(F->prov_d, (int) ser, F->win.T, keep, l0_, l1_, F->md.tab, F->md.n_keys, F->md.dcnt, F->cs);
    }
    F->prov_keep[ser & 63u].store(((uint64_t) ser << 8) | (uint64_t) keep, std::memory_order_release);
}

void Glm5Model::win_commit_wait() {
    if (crew_ == nullptr || crew_->commit_want.empty()) return;
    for (size_t i = 0; i < crew_->w.size() && i < crew_->commit_want.size(); ++i)
        while (crew_->w[i]->commits.load(std::memory_order_acquire) < crew_->commit_want[i]) std::this_thread::yield();
    crew_->commit_want.clear();
}

bool Glm5Model::window_commit(int n_keep, std::string& err, bool wait) {
    if (fast_ == nullptr || fast_->win.T < 1 || n_keep < 1 || n_keep > fast_->win.T) {
        err = "glm window: commit of " + std::to_string(n_keep) + " without a window of as many tokens";
        return false;
    }
    const int T = fast_->win.T;
    const int64_t p0 = fast_->win.p0;
    // a pipelined window's provisional routes (gf::ProvLog): the cancelled tokens' claims undone and the kept ones'
    // counts added on each part's stream, behind all of the window's tokens (every one is enqueued: win_pipe_settle
    // came first), and the keep out to the service threads
    if (fast_->win.piped)
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->win_prov_commit(n_keep);
    // a pipelined window's parts each enqueue their own restore and replay on their crew thread, at once (one after
    // the other here, ~0.5 ms of the round on 9 GPUs between the last pick and the next anchor); this waits for the
    // enqueues, so the state is committed in stream order when it returns, as below
    const bool crewed = n_keep < T && fast_->win.piped && crew_ != nullptr && win_threads_on() &&
                        split_next_ != nullptr && !crew_->failed.load();
    if (crewed) {
        win_commit_wait();
        std::vector<unsigned> want;
        for (auto& wk : crew_->w) {
            want.push_back(wk->commits.load(std::memory_order_acquire) + 1);
            {
                std::lock_guard<std::mutex> lk(wk->mu);
                wk->jobs.push_back(-1 - n_keep);
            }
            wk->cv.notify_one();
        }
        crew_->commit_want = std::move(want);
        if (wait) win_commit_wait();
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        if (n_keep < T && !crewed) m->win_commit_part(n_keep);
        m->pos_ = p0 + n_keep;
        m->fast_->win.T = 0;
    }
    /* DPCT1093: The "dev_" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev_);
    /* DPCT1010: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError function call was replaced with 0. You need to rewrite this code. */
    const dpct::err0 e = 0;
    /* DPCT1000: Error handling if-stmt was detected but could not be rewritten. */
    if (e != 0) {
        /* DPCT1009: SYCL reports errors using exceptions and does not use error codes. Please replace the "get_error_string_dummy(...)" with a real error-handling function. */
        /* DPCT1001: The statement could not be removed. */
        err = std::string("glm window commit: ") +
              maya::gpuport::error_name(e);
        return false;
    }
    return true;
}

}  // namespace maya::core
