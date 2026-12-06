// Project Maya - qwen4moe
//
// Tests for the memory side of the GPU backend (src/qwen4moe/q4_dev_tiers.h/.cpp and its hooks in q4_dev_weights.cpp,
// q4_dev_forward.cpp, q4_dev_backend.cpp) and the Q8_0 KV of the fallback kernels (gpu/q4g_backend.cu), under the
// CPU emulation at warp widths 16, 32 and 64, on the tiny models of bench/qwen4moe:
//   budget   q4_dev_usable: discrete = free - reserve; integrated = min(free - reserve, MemAvailable - max(8 GiB, 8 % of RAM));
//            the cap of MAYA_Q4_GPU_VRAM_MIB
//   profile  a profile written and read back gives the hot order (count descending, ties by index order)
//   kv place with VRAM short of the experts the KV pages go to RAM from a 64K context up, stay in VRAM below it
//            (the experts then go to RAM) and with MAYA_Q4_GPU_KV_RAM=0 (q4_mem_plan, host only); the drive ring is
//            kept from the pin budget only when experts are left to the drive
//   ring     pinned memory short of the drive ring (a pin cap): the RAM tier's chunk goes back to the drive, the ring
//            is pinned, every selected expert's table entry and bytes are right; a cap below one slot is refused
//   q8 store the fallback kv_write stores Q8_0 K and V rows equal to q4::quantize_row(T_Q8_0) bit for bit; so do
//            qsa_keep (raw indexer keys) and qsa_pool (pooled keys, against a CPU twin of the pool)
//   tiers    (a) 50 % of the routed experts in VRAM, the others in pinned RAM read in place; (b) 30 % in VRAM by a
//            measured profile (the reference run's routing counts), RAM 50 % of the rest, the rest on the drive (read
//            into the ring when picked), the KV pages in RAM; (c) every routed expert on the drive: prompt rows
//            (logits all) and greedy decode rows equal the all-in-VRAM run's bit for bit (F32 KV on q4tiny-full: a,
//            b, c; Q8_0 KV on q4tiny-sparse, whose pools are kept in the KV type: b, c); the ring counts its lookups
//   q8       Q8_0 KV: the prompt in steps of 5 inputs = one step, a restore inside the prompt = the first run (bit
//            for bit); within a smoke bar N(5e-1) of the F32 KV run (the tiny models' random weights amplify the
//            rounding; 4.0 sets the real target against the oracle)
// Built by the generic rule of cmake/qwen4moe.cmake (q4_gpu_test_tiers_w<W>). Usage: run from the repository root;
// arguments: the models to run (F32 and Q8_0 KV, every setting); with Q4T_QUICK=1 Q8_0 KV and (b) only (sanitizers).

#include "gpu/q4g_ctx.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_fitq.cu"
#include "gpu/q4g_gemm.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_exl3.cu"
#include "gpu/q4g_backend.cu"

#include "q4_dev_tiers.h"
#include "q4_model.h"
#include "q4_quant.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fputc('\n', stderr);                                 \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

const char * const k_env[] = {"MAYA_Q4_GPU_VRAM_MIB", "MAYA_Q4_GPU_EXPERTS_VRAM", "MAYA_Q4_GPU_EXPERTS_RAM",
                              "MAYA_Q4_GPU_KV_RAM", "MAYA_Q4_EXPERT_PROFILE", "MAYA_Q4_EXPERT_PROFILE_OUT",
                              "MAYA_Q4_GPU_EXPERT_TABLES"};

void env_clear() {
    for (const char * e : k_env) {
        unsetenv(e);
    }
}

std::vector<int32_t> tokens(int n, uint32_t vocab, uint32_t seed) {
    std::vector<int32_t> t((size_t) n);
    uint64_t             s = seed * 2654435761ull + 12345;
    for (int i = 0; i < n; ++i) {
        s             = s * 6364136223846793005ull + 1442695040888963407ull;
        t[(size_t) i] = (int32_t) ((s >> 33) % vocab);
    }
    return t;
}

int argmax(const float * r, int64_t V) {
    int a = 0;
    for (int64_t i = 1; i < V; ++i) {
        a = r[i] > r[a] ? (int) i : a;
    }
    return a;
}

struct run_out {
    std::vector<float>   rows;  // prompt rows, then one row per decode step
    std::vector<int32_t> toks;  // the greedy tokens
};

std::vector<float> append(q4::backend & b, int32_t s, const std::vector<int32_t> & tok, q4::logits_mode mode,
                          int64_t chunk = 0, std::vector<int64_t> snaps = {}, q4::append_result * res = nullptr) {
    q4::seq_input in;
    in.n      = (int64_t) tok.size();
    in.tokens = tok.data();
    q4::append_options o;
    std::vector<float> out;
    o.logits     = mode;
    o.logits_out = &out;
    o.chunk      = chunk;
    o.snap_at    = std::move(snaps);
    q4::append_result r = b.append(s, in, o);
    if (res) {
        *res = r;
    }
    return out;
}

run_out run(q4::backend & b, const std::vector<int32_t> & p, int n_dec, int64_t V) {
    run_out       o;
    const int32_t s = b.seq_new();
    o.rows          = append(b, s, p, q4::logits_mode::all);
    int32_t t       = argmax(o.rows.data() + o.rows.size() - (size_t) V, V);
    for (int k = 0; k < n_dec; ++k) {
        o.toks.push_back(t);
        const std::vector<float> r = append(b, s, {t}, q4::logits_mode::last);
        o.rows.insert(o.rows.end(), r.begin(), r.end());
        t = argmax(r.data(), V);
    }
    b.seq_free(s);
    return o;
}

// adapt_every: the hot cache's period (-1: the backend's default)
std::unique_ptr<q4::backend> make(const q4::model & m, const char * kv, int64_t adapt_every = -1) {
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 2;
    go.n_ubatch   = 64;
    go.kv_type    = kv;
    go.repeatable = true;
    if (adapt_every >= 0) {
        go.adapt_every = adapt_every;
        go.adapt_swaps = 64;
    }
    return q4::make_gpu_backend(m, go);
}

double rel(const std::vector<float> & y, const std::vector<float> & r) {
    double d2 = 0, r2 = 0;
    for (size_t i = 0; i < r.size() && i < y.size(); ++i) {
        d2 += ((double) y[i] - r[i]) * ((double) y[i] - r[i]);
        r2 += (double) r[i] * r[i];
    }
    return std::sqrt(d2 / std::max(r2, 1e-30));
}

// ---- budget and profile (host only)
void test_budget() {
    q4_dev_info di;
    di.mem_free = 30ull << 30;
    q4::os::memory_info mi;
    mi.ram_total     = 100ull << 30;
    mi.ram_available = 50ull << 30;
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == (30ull << 30) - (512ull << 20), "discrete budget");
    CHECK(q4_dev_usable(di, 512ull << 20, mi, 4ull << 30) == 4ull << 30, "discrete budget under a cap");
    di.integrated = true;
    // 8 % of 100 GiB = 8 GiB = the floor: min(30 - 0.5 reserve, 50 - 8) = 29.5; with 35 GiB available: 35 - 8 = 27
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == (30ull << 30) - (512ull << 20), "integrated budget (GPU free less the reserve)");
    mi.ram_available = 35ull << 30;
    CHECK(q4_dev_usable(di, 512ull << 20, mi) == 27ull << 30, "integrated budget (MemAvailable)");
    mi.ram_total     = 200ull << 30;  // 8 % = 16 GiB above the floor
    mi.ram_available = 40ull << 30;
    CHECK(q4_dev_usable(di, 0, mi) == (40ull << 30) - (200ull << 30) / 100 * 8, "integrated budget (8 %%)");
    mi.ram_available = 4ull << 30;
    CHECK(q4_dev_usable(di, 0, mi) == 0, "integrated budget below the system's share");
    std::printf("budget: ok\n");

    const std::string path = "/tmp/q4tiers-profile-" + std::to_string((long) getpid()) + ".txt";
    std::vector<uint64_t> c(3 * 4, 0);
    c[1 * 4 + 2] = 9;  // layer 1 expert 2: hottest
    c[0 * 4 + 3] = 5;
    c[2 * 4 + 3] = 5;  // ties: by index order (expert-major): (0, 3) before (2, 3)
    q4_expert_profile_write(path, 3, 4, c);
    const std::vector<uint32_t> h = q4_expert_hot_order(path, 3, 4);
    CHECK(h.size() == 12 && h[0] == 1 * 4 + 2 && h[1] == 0 * 4 + 3 && h[2] == 2 * 4 + 3 && h[3] == 0 * 4 + 0 &&
              h[4] == 1 * 4 + 0,
          "hot order of a profile");
    bool threw = false;
    try {
        q4_expert_hot_order(path, 4, 4);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "a profile of another shape is refused");
    std::remove(path.c_str());
    std::printf("profile: ok\n");
}

// ---- where the KV pages go (q4_mem_plan, host only): with VRAM short of the experts, in RAM from a 64K context up,
// in VRAM below it (the experts then go to RAM); MAYA_Q4_GPU_KV_RAM=0 keeps them in VRAM
void test_kv_place() {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4w_options                wo;
    wo.embd = 0;
    uint64_t w = 0;
    for (uint64_t x : q4w_make_plan(*m, wo).dev_bytes) {
        w += x;
    }
    q4_dev_info di;  // discrete
    q4_mem_need need;
    need.fixed  = 1 << 20;
    need.kv     = w / 4;
    di.mem_free = need.fixed + w + need.kv / 4;  // room for the weights, not for the KV pages too
    q4_mem_knobs k;
    for (int64_t ctx : {65536, 32768}) {
        need.n_ctx = ctx;
        q4w_plan           p;
        const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
        CHECK(s.kv_ram == (ctx >= 65536), "n_ctx %lld: KV pages in %s", (long long) ctx, s.kv_ram ? "RAM" : "VRAM");
        CHECK((p.ram_bytes + p.file_bytes > 0) == (ctx < 65536), "n_ctx %lld: experts outside VRAM: %llu bytes",
              (long long) ctx, (unsigned long long) (p.ram_bytes + p.file_bytes));
    }
    k.kv_ram   = 0;
    need.n_ctx = 65536;
    q4w_plan p;
    CHECK(!q4_mem_plan(*m, wo, di, 0, 0, need, k, p).kv_ram, "MAYA_Q4_GPU_KV_RAM=0 at 64K");
    std::printf("kv place: ok\n");

    // the drive tier's ring is kept from the pin budget before the RAM tier, only when experts are left to the drive
    k                  = q4_mem_knobs();
    k.experts_vram_pct = 0;
    need.kv            = 0;
    need.n_ctx         = 512;
    need.t_cap         = 4;
    for (int pct : {50, 100}) {
        k.experts_ram_pct = pct;
        q4w_plan           p2;
        const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p2);
        CHECK((s.ring > 0) == (pct < 100) && (p2.file_bytes > 0) == (pct < 100),
              "RAM %d %%: ring %llu, %llu bytes on the drive", pct, (unsigned long long) s.ring,
              (unsigned long long) p2.file_bytes);
    }
    std::printf("ring kept: ok\n");
}

// ---- pinned memory short of the drive ring (q4_expert_tiers' pin cap; as the WSL2 driver's limit, or a refused pin):
// the RAM tier's chunk goes back to the drive tier and the ring is pinned; then every selected expert's table entry
// and address hold its bytes, over two rounds of every layer (the ring's slots reused). A cap below one ring slot is
// refused with an error.
void test_ring_short() {
    std::unique_ptr<q4::model>  m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    const q4::hparams &         hp  = m->hp();
    const int64_t               k   = hp.n_expert_used.empty() ? 1 : hp.n_expert_used[0];
    q4w_options                 wo;
    wo.embd = 0;
    q4_mem_need need;
    need.fixed = 1 << 20;
    need.n_ctx = 512;
    need.t_cap = 1;
    q4_mem_knobs kn;
    kn.experts_vram_pct = 0;
    kn.experts_ram_pct  = 50;
    q4w_plan p;
    q4_mem_plan(*m, wo, ops->info(0), 0, 0, need, kn, p);
    q4w_upload(*ops, p);
    uint64_t ram = 0, slot = 0;  // the RAM tier's pinned bytes; one ring slot (one expert of every expert tensor)
    for (uint32_t il = 0; il < p.n_planned; ++il) {
        uint64_t lb = 0;
        for (const q4w_tensor & t : p.tensors) {
            lb += t.experts && t.slots && t.layer == (int) il ? (t.expert_bytes + 255) / 256 * 256 : 0;
        }
        for (q4w_tier t : p.host.layers[il].expert_tier) {
            ram += t == q4w_tier::ram ? lb : 0;
        }
        slot = std::max(slot, lb);
    }
    CHECK(ram > 0 && p.file_bytes > 0, "ring short: the plan has no RAM and drive tiers");
    try {
        const uint64_t  cap = ram + slot / 2;  // the RAM tier fits, then the ring does not
        q4_expert_tiers t(*ops, p, 1, {}, 1, cap);
        CHECK(t.n_vram() == 0 && t.n_ram() == 0 && t.has_drive() && t.ram_bytes() == 0 && t.pinned() <= cap,
              "ring short: %u in VRAM, %u in RAM, ring %llu bytes, %llu pinned (cap %llu)", t.n_vram(), t.n_ram(),
              (unsigned long long) t.ring_bytes(), (unsigned long long) t.pinned(), (unsigned long long) cap);
        const q4_launch       L{0, q4_queue_compute};
        int                   bad = 0;
        std::vector<uint64_t> tab(hp.n_expert);
        for (int round = 0; round < 2; ++round) {
            for (uint32_t il = 0; il < p.n_planned; ++il) {
                std::vector<int32_t> sel;
                for (int64_t j = 0; j < std::min<int64_t>(k, hp.n_expert); ++j) {
                    sel.push_back((int32_t) ((round * k + j) % hp.n_expert));
                }
                t.prepare(L, (int) il, sel.data(), (int64_t) sel.size());
                for (const q4w_tensor & x : p.tensors) {
                    if (!x.experts || x.layer != (int) il || x.dtable == nullptr) {
                        continue;
                    }
                    ops->copy(L, tab.data(), x.dtable, 8 * (size_t) hp.n_expert);
                    for (int32_t e : sel) {
                        const uint8_t * a = t.expert(x.dtable, e);
                        bad += tab[(size_t) e] != (uint64_t) (uintptr_t) a;
                        bad += std::memcmp(a, x.t->data + (uint64_t) e * x.expert_bytes, (size_t) x.expert_bytes) != 0;
                    }
                }
            }
        }
        CHECK(bad == 0, "ring short: %d table entries or experts differ from the file", bad);
    } catch (const std::exception & e) {
        CHECK(false, "ring short: %s", e.what());
    }
    bool threw = false;
    try {
        q4_expert_tiers t(*ops, p, 1, {}, 1, slot / 2);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "ring short: a pin cap below one ring slot is refused");
    q4w_release(*ops, p);
    std::printf("ring short: ok\n");
}

// ---- the Q8_0 store of the fallback kv_write against q4::quantize_row
void test_q8_store() {
    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    q4_dev_fb *                 fb  = dynamic_cast<q4_dev_fb *>(ops.get());
    const int32_t nkv = 2, hd = 64, T = 3, P = 256;
    const int64_t n   = nkv * hd;
    const uint64_t rb = q4::row_bytes(q4::T_Q8_0, hd);
    const uint64_t page_bytes = 2 * (uint64_t) P * nkv * rb;
    std::vector<float> k((size_t) (T * n)), v((size_t) (T * n));
    uint64_t s = 99;
    for (size_t i = 0; i < k.size(); ++i) {
        s    = s * 6364136223846793005ull + 1442695040888963407ull;
        k[i] = ((float) (int32_t) (s >> 40) / 8388608.0f) * (i % 7 == 0 ? 40.0f : 1.0f);
        v[i] = i % 64 < 32 ? 0.0f : -k[i] * 0.5f;  // a block of zeros: d = 0
    }
    const q4_launch L{0, q4_queue_compute};
    uint8_t *       pages = static_cast<uint8_t *>(ops->alloc(0, page_bytes, q4_mem::device));
    int32_t *       tab   = static_cast<int32_t *>(ops->alloc(0, sizeof(int32_t), q4_mem::device));
    float *         dk    = static_cast<float *>(ops->alloc(0, k.size() * 4, q4_mem::device));
    float *         dv    = static_cast<float *>(ops->alloc(0, v.size() * 4, q4_mem::device));
    const int32_t   zero  = 0;
    ops->copy(L, tab, &zero, sizeof zero);
    ops->copy(L, dk, k.data(), k.size() * 4);
    ops->copy(L, dv, v.data(), v.size() * 4);
    ops->fill(L, pages, 0, page_bytes);
    q4a_fb a;
    a.op            = q4fb_kv_write;
    a.T             = T;
    a.n0            = 5;
    a.n             = (int32_t) n;
    a.a             = dk;
    a.b             = dv;
    a.kv.pages      = pages;
    a.kv.page_bytes = page_bytes;
    a.kv.page_cells = P;
    a.kv.page_tab   = tab;
    a.kv.max_pages  = 1;
    a.kv.k_off      = 0;
    a.kv.v_off      = (uint64_t) P * nkv * rb;
    a.kv.kv_type    = q4::T_Q8_0;
    a.kv.nkv        = nkv;
    a.kv.hd         = hd;
    fb->fb(L, a);
    std::vector<uint8_t> got(page_bytes);
    ops->copy(L, got.data(), pages, page_bytes);
    int bad = 0;
    for (int32_t r = 0; r < T; ++r) {
        for (int32_t h = 0; h < nkv; ++h) {
            std::vector<uint8_t> want((size_t) rb);
            const uint64_t       at = ((uint64_t) (a.n0 + r) * nkv + h) * rb;
            q4::quantize_row(q4::T_Q8_0, k.data() + r * n + h * hd, want.data(), hd);
            bad += std::memcmp(want.data(), got.data() + at, (size_t) rb) != 0;
            q4::quantize_row(q4::T_Q8_0, v.data() + r * n + h * hd, want.data(), hd);
            bad += std::memcmp(want.data(), got.data() + a.kv.v_off + at, (size_t) rb) != 0;
        }
    }
    CHECK(bad == 0, "q8 store: %d K/V rows differ from q4::quantize_row", bad);
    for (void * p : {(void *) pages, (void *) tab, (void *) dk, (void *) dv}) {
        ops->release(0, p, q4_mem::device);
    }
    std::printf("q8 store: ok\n");
}

// ---- the Q8_0 stores of the indexer keys against their CPU twins, bit for bit: qsa_keep's raw keys (the cells after
// the last complete pool, in the state) = q4::quantize_row of the raw row; qsa_pool's pooled keys = q4::quantize_row
// of the pool computed here as the kernel does (the mean of the rounded raw keys, RMSNorm in FP32, the weight, the
// rotation of the pool's row). Two steps: the second step's pool reads the first step's kept keys from the state.
void test_q8_indexer() {
    q4::gpu_backend_options     go;
    std::unique_ptr<q4_dev_ops> ops = q4::make_gpu_dev_ops(go);
    q4_dev_fb *                 fb  = dynamic_cast<q4_dev_fb *>(ops.get());
    const int32_t               n = 64, kp = 4, P = 256, n_rot = 32, n_cells = 11;
    const float                 eps = 1e-6f;
    const uint64_t              rb  = q4::row_bytes(q4::T_Q8_0, n);
    std::vector<float>          raw((size_t) (n_cells * n)), w((size_t) n), rope((size_t) (3 * n_rot));
    uint64_t                    s   = 7;
    auto                        rnd = [&s]() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float) (int32_t) (s >> 40) / 8388608.0f;
    };
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = rnd() * (i % 11 == 0 ? 30.0f : 1.0f);
    }
    for (float & x : w) {
        x = 0.5f + 0.25f * rnd();
    }
    for (int32_t p = 0; p < 3; ++p) {
        for (int32_t j = 0; j < n_rot / 2; ++j) {
            const double th                         = 0.37 * (p * 4 + 1) / (j + 1);
            rope[(size_t) (p * n_rot + 2 * j)]     = (float) std::cos(th);
            rope[(size_t) (p * n_rot + 2 * j + 1)] = (float) std::sin(th);
        }
    }
    const q4_launch L{0, q4_queue_compute};
    const uint64_t  kp_off = 128, page_bytes = kp_off + (uint64_t) (P / kp) * rb, slot_bytes = (uint64_t) kp * rb + 64;
    uint8_t *       pages = static_cast<uint8_t *>(ops->alloc(0, page_bytes, q4_mem::device));
    int32_t *       tab   = static_cast<int32_t *>(ops->alloc(0, 2 * sizeof(int32_t), q4_mem::device));
    uint8_t *       state = static_cast<uint8_t *>(ops->alloc(0, 2 * slot_bytes, q4_mem::device));
    float *         da    = static_cast<float *>(ops->alloc(0, raw.size() * 4, q4_mem::device));
    float *         dw    = static_cast<float *>(ops->alloc(0, w.size() * 4, q4_mem::device));
    float *         drope = static_cast<float *>(ops->alloc(0, rope.size() * 4, q4_mem::device));
    const int32_t   zero[2] = {0, 0};
    ops->copy(L, tab, zero, sizeof zero);
    ops->copy(L, dw, w.data(), w.size() * 4);
    ops->copy(L, drope, rope.data(), rope.size() * 4);
    ops->fill(L, pages, 0, page_bytes);
    ops->fill(L, state, 0, 2 * slot_bytes);
    q4a_kv kv{};
    kv.pages      = pages;
    kv.page_bytes = page_bytes;
    kv.page_cells = P;
    kv.page_tab   = tab;
    kv.max_pages  = 1;
    kv.kp_off     = kp_off;
    kv.kv_type    = q4::T_Q8_0;
    q4a_state st{};
    st.base       = state;
    st.slot_bytes = slot_bytes;
    st.off        = 32;
    auto step = [&](int32_t n0, int32_t T) {  // the forward's order: the new pools, then the kept raw keys
        const int32_t n_pools = (n0 + T) / kp, pool0 = n0 / kp;
        ops->copy(L, da, raw.data() + (size_t) n0 * n, (size_t) T * n * 4);
        if (n_pools > pool0) {
            q4a_fb a{};
            a.op      = q4fb_qsa_pool;
            a.T       = T;
            a.n0      = n0;
            a.slot    = 1;
            a.n       = n;
            a.a       = da;
            a.w       = dw;
            a.eps     = eps;
            a.rope    = drope + (size_t) pool0 * n_rot;
            a.n_rot   = n_rot;
            a.kp      = kp;
            a.n_pools = n_pools;
            a.pool0   = pool0;
            a.kv      = kv;
            a.st      = st;
            fb->fb(L, a);
        }
        q4a_fb a{};
        a.op      = q4fb_qsa_keep;
        a.T       = T;
        a.n0      = n0;
        a.slot    = 1;
        a.n       = n;
        a.a       = da;
        a.kp      = kp;
        a.n_pools = n_pools;
        a.kv      = kv;
        a.st      = st;
        fb->fb(L, a);
    };
    std::vector<uint8_t> want((size_t) rb), got;
    int                  bad  = 0;
    auto                 kept = [&](int32_t c0, int32_t c1) {  // the state rows of cells c0 .. c1-1
        got.resize((size_t) slot_bytes);
        ops->copy(L, got.data(), state + slot_bytes, (size_t) slot_bytes);
        for (int32_t c = c0; c < c1; ++c) {
            q4::quantize_row(q4::T_Q8_0, raw.data() + (size_t) c * n, want.data(), n);
            bad += std::memcmp(want.data(), got.data() + st.off + (uint64_t) (c % kp) * rb, (size_t) rb) != 0;
        }
    };
    step(0, 6);  // pool 0 (cells 0-3, from the step); cells 4, 5 kept
    kept(4, 6);
    step(6, 5);  // pool 1 (cells 4, 5 from the state, 6, 7 from the step); cells 8-10 kept
    kept(8, 11);
    got.resize((size_t) page_bytes);
    ops->copy(L, got.data(), pages, (size_t) page_bytes);
    std::vector<float>   rr((size_t) n), x((size_t) n), y((size_t) n), o((size_t) n);
    std::vector<uint8_t> q((size_t) rb);
    for (int32_t p = 0; p < 2; ++p) {
        for (int32_t m = 0; m < kp; ++m) {  // the mean of the rounded raw keys
            q4::quantize_row(q4::T_Q8_0, raw.data() + (size_t) (p * kp + m) * n, q.data(), n);
            q4::dequantize_row(q4::T_Q8_0, q.data(), rr.data(), n);
            for (int32_t i = 0; i < n; ++i) {
                x[(size_t) i] = m == 0 ? rr[(size_t) i] : x[(size_t) i] + rr[(size_t) i];
            }
        }
        for (float & v : x) {
            v = v * (1.0f / (float) kp);
        }
        float sum = 0.0f;
        for (float v : x) {
            sum = sum + v * v;
        }
        const float mean = sum / (float) n;
        const float inv  = 1.0f / std::sqrt(mean + eps);
        for (int32_t i = 0; i < n; ++i) {
            y[(size_t) i] = x[(size_t) i] * inv;
            y[(size_t) i] = y[(size_t) i] * w[(size_t) i];
        }
        const float * r    = rope.data() + (size_t) p * n_rot;
        const int32_t half = n_rot / 2;
        for (int32_t i = 0; i < n; ++i) {
            o[(size_t) i] = y[(size_t) i];
            if (i < half) {
                o[(size_t) i] = y[(size_t) i] * r[2 * i] - y[(size_t) (i + half)] * r[2 * i + 1];
            } else if (i < n_rot) {
                const int32_t j = i - half;
                o[(size_t) i]   = y[(size_t) j] * r[2 * j + 1] + y[(size_t) i] * r[2 * j];
            }
        }
        q4::quantize_row(q4::T_Q8_0, o.data(), want.data(), n);
        bad += std::memcmp(want.data(), got.data() + kp_off + (uint64_t) p * rb, (size_t) rb) != 0;
    }
    CHECK(bad == 0, "q8 indexer: %d kept or pooled key rows differ from their CPU twins", bad);
    for (void * p : {(void *) pages, (void *) tab, (void *) state, (void *) da, (void *) dw, (void *) drope}) {
        ops->release(0, p, q4_mem::device);
    }
    std::printf("q8 indexer keys: ok\n");
}

// the memory settings (environment knobs of q4_dev_tiers.h)
struct cfg {
    const char * name;
    const char * vram, * ram, * kv_ram;
    bool         profile, ram_tier, drive;
    int64_t      adapt = -1;  // the hot cache's period (-1: the default; >= 0: run twice, the second on its moves)
};
const cfg k_cfgs[] = {
    {"50% of the experts in VRAM, the rest in RAM", "50", nullptr, nullptr, false, true, false},
    {"30% in VRAM by the profile, RAM 50% of the rest, the drive, KV pages in RAM", "30", "50", "1", true, true, true},
    {"every expert on the drive", "0", "0", nullptr, false, false, true},
    {"30% in VRAM, RAM 50% of the rest, the drive, the hot cache after every call", "30", "50", nullptr, false, true,
     true, 1},
};
constexpr unsigned k_all = 15;

// The all-in-VRAM reference of each KV type of `plan` (Q8_0: also chunked = one step and restore = the first run,
// and the smoke bar against the F32 rows when F32 ran first), then the settings of its mask, each = the reference
// bit for bit.
void run_model(const std::string & name, const std::vector<std::pair<const char *, unsigned>> & plan) {
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load("bench/qwen4moe/" + name + ".gguf");
    } catch (const std::exception & e) {
        CHECK(false, "%s: %s", name.c_str(), e.what());
        return;
    }
    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 11);
    const int                  n_dec = 1;  // (the emulation is slow: one decode step after the prompt)
    std::printf("%s\n", name.c_str());
    const std::string  prof = "/tmp/q4tiers-" + name + "-" + std::to_string((long) getpid()) + ".txt";
    std::vector<float> f32_rows;
    for (const auto & kp : plan) {
        const char * kv = kp.first;
        env_clear();
        setenv("MAYA_Q4_EXPERT_PROFILE_OUT", prof.c_str(), 1);
        run_out ref;
        try {
            const auto t0 = std::chrono::steady_clock::now();
            auto       b  = make(*m, kv);
            CHECK(b->info().experts_ram == 0 && b->info().experts_vram == b->info().experts_total,
                  "%s %s: every expert in VRAM by default", name.c_str(), kv);
            ref = run(*b, p, n_dec, V);
            std::printf("  %s KV all in VRAM: %s (%.1f s)\n", kv, b->info().description.c_str(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            const std::vector<float> ref_p(ref.rows.begin(), ref.rows.begin() + (int64_t) p.size() * V);
            if (std::string(kv) == "q8") {  // chunked = one step; a restore inside the prompt = the first run
                const int32_t      s  = b->seq_new();
                std::vector<float> c5 = append(*b, s, p, q4::logits_mode::all, 5);
                CHECK(c5 == ref_p, "%s q8: steps of 5 differ from one step", name.c_str());
                b->seq_clear(s);
                q4::append_result ar;
                append(*b, s, std::vector<int32_t>(p.begin(), p.begin() + 7), q4::logits_mode::none, 0, {5}, &ar);
                CHECK(ar.snaps.size() == 1 && ar.snaps[0].pos == 5, "%s q8: snap_at", name.c_str());
                if (ar.snaps.size() == 1) {
                    b->seq_restore(s, ar.snaps[0].id);
                    const std::vector<float> r =
                        append(*b, s, std::vector<int32_t>(p.begin() + 5, p.end()), q4::logits_mode::all);
                    CHECK(r == std::vector<float>(ref_p.begin() + 5 * V, ref_p.end()), "%s q8: restored rows differ",
                          name.c_str());
                    b->rp_free(ar.snaps[0].id);
                }
                b->seq_free(s);
                if (!f32_rows.empty()) {
                    const double r = rel(ref.rows, f32_rows);
                    std::printf("  q8 vs f32 KV rows: rel %.3e\n", r);
                    CHECK(r <= 5e-1, "%s q8: rel %.3e from F32 KV, above the smoke bar", name.c_str(), r);
                }
            } else if (std::string(kv) == "f32") {
                f32_rows = ref.rows;
            }
        } catch (const std::exception & e) {
            CHECK(false, "%s %s KV: %s", name.c_str(), kv, e.what());
            continue;
        }
        unsetenv("MAYA_Q4_EXPERT_PROFILE_OUT");
        {  // the run's routing counts came out as a profile
            std::FILE * f = std::fopen(prof.c_str(), "rb");
            CHECK(f != nullptr, "%s: no profile written", name.c_str());
            if (f) {
                std::fclose(f);
            }
        }
        for (size_t ci = 0; ci < sizeof k_cfgs / sizeof k_cfgs[0]; ++ci) {
            const cfg & c = k_cfgs[ci];
            if (!(kp.second >> ci & 1u)) {
                continue;
            }
            env_clear();
            setenv("MAYA_Q4_GPU_EXPERTS_VRAM", c.vram, 1);
            if (c.ram) {
                setenv("MAYA_Q4_GPU_EXPERTS_RAM", c.ram, 1);
            }
            if (c.kv_ram) {
                setenv("MAYA_Q4_GPU_KV_RAM", c.kv_ram, 1);
            }
            if (c.profile) {
                setenv("MAYA_Q4_EXPERT_PROFILE", prof.c_str(), 1);
            }
            try {
                const auto               t0 = std::chrono::steady_clock::now();
                auto                     b  = make(*m, kv, c.adapt);
                const auto               t1 = std::chrono::steady_clock::now();
                const run_out            o  = run(*b, p, n_dec, V);
                if (c.adapt >= 0) {  // the hot cache moved experts after each call: a second run reads them there
                    const run_out o2 = run(*b, p, n_dec, V);
                    const uint64_t promo = b->counters().promotions;
                    std::printf("  %s KV, %s: %llu experts moved up a tier\n", kv, c.name, (unsigned long long) promo);
                    CHECK(promo > 0, "%s %s: the hot cache moved no expert", name.c_str(), c.name);
                    CHECK(o2.rows == ref.rows && o2.toks == ref.toks,
                          "%s %s KV, %s: rows after the hot cache's moves differ (rel %.3e)", name.c_str(), kv, c.name,
                          rel(o2.rows, ref.rows));
                }
                const q4::backend_info & bi = b->info();
                const q4::backend_counters bc = b->counters();
                std::printf("  %s KV, %s: %s; ring lookups %llu hits %llu (%.1f s + %.1f s)\n", kv, c.name,
                            bi.description.c_str(), (unsigned long long) bc.expert_lookups,
                            (unsigned long long) bc.expert_hits, std::chrono::duration<double>(t1 - t0).count(),
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count());
                CHECK(o.rows == ref.rows && o.toks == ref.toks, "%s %s KV, %s: rows differ from all in VRAM (rel %.3e)",
                      name.c_str(), kv, c.name, rel(o.rows, ref.rows));
                CHECK(bi.experts_vram < bi.experts_total, "%s %s: every expert in VRAM", name.c_str(), c.name);
                CHECK(!c.ram_tier || bi.experts_ram > 0, "%s %s: no expert in RAM", name.c_str(), c.name);
                CHECK(!c.drive || (bc.expert_lookups > 0 && bi.description.find("drive") != std::string::npos),
                      "%s %s: the drive tier is not used", name.c_str(), c.name);
                CHECK(c.drive || bc.expert_lookups == 0, "%s %s: drive lookups", name.c_str(), c.name);
                CHECK(!c.kv_ram || bi.description.find("KV pages in RAM") != std::string::npos,
                      "%s %s: KV pages not in RAM", name.c_str(), c.name);
            } catch (const std::exception & e) {
                CHECK(false, "%s %s KV, %s: %s", name.c_str(), kv, c.name, e.what());
            }
        }
    }
    env_clear();
    std::remove(prof.c_str());
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    env_clear();
    test_budget();
    test_q8_store();
    test_q8_indexer();
    test_kv_place();
    test_ring_short();
    if (argc > 1) {  // the models named; Q4T_QUICK=1: Q8_0 KV and its combined setting only (the sanitizer runs)
        const bool quick = std::getenv("Q4T_QUICK") != nullptr;
        for (int i = 1; i < argc; ++i) {
            if (quick) {
                run_model(argv[i], {{"q8", 2u}});
            } else {
                run_model(argv[i], {{"f32", k_all}, {"q8", k_all}});
            }
        }
    } else {  // (the emulation is slow) F32 KV with every setting on q4tiny-full; Q8_0 KV on q4tiny-sparse (pools)
        run_model("q4tiny-full", {{"f32", k_all}});
        run_model("q4tiny-sparse", {{"f32", 0u}, {"q8", 6u}});
    }
    std::printf("test_tiers: %s (%d failures)\n", g_fail ? "FAILED" : "ok", g_fail);
    return g_fail ? 1 : 0;
}
