// Project Maya - qwen4moe
//
// Tests for the memory side of the GPU backend (src/qwen4moe/q4_dev_tiers.h/.cpp and its hooks in q4_dev_weights.cpp,
// q4_dev_forward.cpp, q4_dev_backend.cpp), under the CPU emulation at warp widths 16, 32 and 64, on the tiny models
// of bench/qwen4moe (the Q8_0 KV store itself is tested with the G8 kernels: gpu/test_attn.cpp, gpu/test_qsa.cpp):
//   budget   q4_dev_usable: discrete = free - reserve; integrated = min(free - reserve, MemAvailable - max(8 GiB, 8 % of RAM));
//            the cap of MAYA_Q4_GPU_VRAM_MIB
//   profile  a profile written and read back gives the hot order (count descending, ties by index order)
//   kv place with VRAM short of the experts the KV pages go to RAM from a 64K context up, stay in VRAM below it
//            (the experts then go to RAM) and with MAYA_Q4_GPU_KV_RAM=0 (q4_mem_plan, host only); the drive ring is
//            kept from the pin budget only when experts are left to the drive
//   ring     pinned memory short of the drive ring (a pin cap): the RAM tier's chunk goes back to the drive, the ring
//            is pinned, every selected expert's table entry and bytes are right; a cap below one slot is refused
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

#if !defined(Q4T_LINKED_LAUNCHERS)
#include "gpu/q4g_ctx.cu"  // first: it defines the probe kernel of q4_gpu.h
#include "gpu/q4g_attn.cu"
#include "gpu/q4g_attn_fast.cu"
#include "gpu/q4g_decode.cu"
#include "gpu/q4g_elem.cu"
#include "gpu/q4g_gdn.cu"
#include "gpu/q4g_gdn_fast.cu"
#include "gpu/q4g_gemm_tc.cu"
#include "gpu/q4g_pf_tc.cu"
#include "gpu/q4g_attn_pf.cu"
#include "gpu/q4g_gemm.cu"
#include "gpu/q4g_gemvf.cu"
#include "gpu/q4g_gemvp.cu"
#include "gpu/q4g_gemv.cu"
#include "gpu/q4g_gemvx.cu"
#include "gpu/q4g_dec_mm.cu"
#include "gpu/q4g_hc.cu"
#include "gpu/q4g_head.cu"
#include "gpu/q4g_hcfast.cu"
#include "gpu/q4g_moe.cu"
#include "gpu/q4g_moefast.cu"
#include "gpu/q4g_norm.cu"
#include "gpu/q4g_ple.cu"
#include "gpu/q4g_qsa.cu"
#include "gpu/q4g_selftest.cu"
#include "gpu/q4g_pfil.cu"
#include "gpu/q4g_fitq.cu"
#include "gpu/q4g_backend.cu"
#else
#include "q4_dev_forward.h"
#include "gpu/q4g_ctx.h"
#include "gpu/q4k_fb.h"
#endif

#include "q4_dev_tiers.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4t_tiny_fitq.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

std::unique_ptr<q4::backend> make(const q4::model & m, const char * kv) {
    q4::gpu_backend_options go;
    go.n_ctx      = 512;
    go.n_seq_max  = 2;
    go.n_ubatch   = 64;
    go.kv_type    = kv;
    go.repeatable = true;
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
        q4_expert_hot_order(path, 3, 5);
    } catch (const std::exception &) {
        threw = true;
    }
    CHECK(threw, "a profile of another expert count is refused");
    // a start that plans more layers than the file holds (the MTP block, drafting turned on) or fewer reads the
    // layers it plans; the rows of the others are written back as they were
    const std::vector<uint32_t> h4 = q4_expert_hot_order(path, 4, 4);
    CHECK(h4.size() == 16 && h4[0] == 1 * 4 + 2 && h4[1] == 0 * 4 + 3 && h4[2] == 2 * 4 + 3, "a profile of fewer layers");
    const std::vector<uint32_t> h2 = q4_expert_hot_order(path, 2, 4);
    CHECK(h2.size() == 8 && h2[0] == 1 * 4 + 2 && h2[1] == 0 * 4 + 3 && h2[2] == 0 * 4 + 0, "a profile of more layers");
    std::vector<uint64_t> c2(2 * 4, 0);
    c2[1 * 4 + 2] = 7;
    q4_expert_profile_write(path, 2, 4, c2, {q4_profile_row{2, 3, 5}}, 3);
    const std::vector<uint32_t> h3 = q4_expert_hot_order(path, 3, 4);
    CHECK(h3.size() == 12 && h3[0] == 1 * 4 + 2 && h3[1] == 2 * 4 + 3, "the unplanned layer's rows are kept");
    std::remove(path.c_str());
    std::printf("profile: ok\n");
}

// ---- where the KV pages go (q4_mem_plan, host only): in VRAM below a 64K context; from 64K up they go to RAM only
// when they must (the weights that have to be on the device do not fit beside them) or when the plan says the experts
// they would bring back cost more bus traffic a token than the pages (q4_kv_to_ram: many sequences, a large
// shortfall). A small shortfall with one sequence sends a few experts to RAM instead. MAYA_Q4_GPU_KV_RAM=0|1 decides
// by hand.
void test_kv_place() {
    std::unique_ptr<q4::model> m = q4::model::load("bench/qwen4moe/q4tiny-full.gguf");
    q4w_options                wo;
    wo.embd = 0;
    uint64_t w = 0;
    for (uint64_t x : q4w_make_plan(*m, wo).dev_bytes) {
        w += x;
    }
    // the rule by itself: bytes of pages, bytes that do not fit, must, sequences, experts picked of how many, the
    // chunk, whether a chunk reads a RAM-held expert once
    CHECK(!q4_kv_to_ram(0, 100, true, 1, 8, 256, 1, false), "no pages: nothing to move");
    CHECK(q4_kv_to_ram(1000, 0, true, 1, 8, 256, 1, false), "the pages must go");
    CHECK(!q4_kv_to_ram(1000, 0, false, 1, 8, 256, 1, false), "everything fits");
    // experts read once a pick (the per-slot path), tokens one by one
    CHECK(!q4_kv_to_ram(1000, 10, false, 1, 8, 256, 1, false), "a few experts short, one sequence: the experts go");
    CHECK(!q4_kv_to_ram(1000, 1000, false, 16, 8, 256, 1, false), "16 sequences: 1000 * 8 / 256 = 31 against 62");
    CHECK(q4_kv_to_ram(1000, 1000, false, 64, 8, 256, 1, false), "64 sequences: 31 against 15: the pages go");
    // ... in prompt chunks: the pages are read once a chunk, the experts still once a pick: the pages go
    CHECK(!q4_kv_to_ram(1000, 10, false, 1, 8, 256, 2048, false), "per pick, chunk 2048, ten bytes short: 0.3 against 0.5");
    CHECK(q4_kv_to_ram(1000, 100, false, 1, 8, 256, 2048, false), "... a hundred short: 3.1 against 0.5: the pages go");
    CHECK(q4_kv_to_ram(11220, 4976, false, 16, 8, 256, 2048, false), "two 24 GB cards, GGUF: the pages go");
    // experts read once a chunk too (the batched path through tables): the bytes that return against one sequence
    CHECK(!q4_kv_to_ram(11220, 610, false, 16, 8, 256, 2048, true), "two 24 GB cards, FITQ: 610 against 701, they stay");
    CHECK(q4_kv_to_ram(11220, 2000, false, 16, 8, 256, 2048, true), "... a larger shortfall: 2000 against 701");
    CHECK(!q4_kv_to_ram(1000, 900, false, 1, 8, 256, 2048, true), "one sequence: never more than its own pages");
    q4_dev_info di;  // discrete
    q4_mem_need need;
    need.fixed  = 1 << 20;
    need.kv     = w / 4;
    di.mem_free = need.fixed + w + need.kv / 4;  // room for the weights, not for the KV pages too
    q4_mem_knobs k;
    for (int64_t ctx : {65536, 32768}) {  // one sequence, a small shortfall: the pages stay, experts go to RAM
        need.n_ctx = ctx;
        q4w_plan           p;
        const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, need, k, p);
        CHECK(!s.kv_ram, "n_ctx %lld, one sequence: KV pages in %s", (long long) ctx, s.kv_ram ? "RAM" : "VRAM");
        CHECK(p.ram_bytes + p.file_bytes > 0, "n_ctx %lld: no expert outside VRAM", (long long) ctx);
    }
    {  // the same shortfall with many sequences (a token reads one of them): the pages go, from 64K only
        q4_mem_need many = need;
        many.n_seq       = 4096;
        for (int64_t ctx : {65536, 32768}) {
            many.n_ctx = ctx;
            q4w_plan           p;
            const q4_mem_split s = q4_mem_plan(*m, wo, di, 0, 0, many, k, p);
            CHECK(s.kv_ram == (ctx >= 65536), "n_ctx %lld, 4096 sequences: KV pages in %s", (long long) ctx,
                  s.kv_ram ? "RAM" : "VRAM");
            CHECK((p.ram_bytes + p.file_bytes > 0) == (ctx < 65536), "n_ctx %lld, 4096 sequences: experts outside "
                  "VRAM: %llu bytes", (long long) ctx, (unsigned long long) (p.ram_bytes + p.file_bytes));
        }
    }
    {  // pages larger than the device: they must go
        q4_mem_need big = need;
        big.kv          = 4 * w;
        big.n_ctx       = 65536;
        q4w_plan p;
        CHECK(q4_mem_plan(*m, wo, di, 0, 0, big, k, p).kv_ram, "pages that cannot fit go to RAM");
        CHECK(p.ram_bytes + p.file_bytes == 0, "... and every expert stays in VRAM");
    }
    k.kv_ram   = 0;
    need.n_ctx = 65536;
    q4w_plan p;
    CHECK(!q4_mem_plan(*m, wo, di, 0, 0, need, k, p).kv_ram, "MAYA_Q4_GPU_KV_RAM=0 at 64K");
    k.kv_ram = 1;
    q4w_plan p1;
    CHECK(q4_mem_plan(*m, wo, di, 0, 0, need, k, p1).kv_ram, "MAYA_Q4_GPU_KV_RAM=1 at 64K");
    k.kv_ram = 0;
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
    // A published helper-capacity hint must not override an explicit zero-RAM limit.
    // Even when the helper cannot hold the overflow, the unsupported RAM path stays closed.
    k.experts_ram_pct  = 0;
    k.rhelper_capacity = 1;
    q4w_plan no_ram;
    const q4_mem_split helper = q4_mem_plan(*m, wo, di, 0, 0, need, k, no_ram);
    CHECK(no_ram.ram_bytes == 0 && helper.ram_experts == 0 && no_ram.file_bytes > 0,
          "helper capacity overrode explicit zero RAM: %llu RAM, %llu file",
          (unsigned long long) no_ram.ram_bytes, (unsigned long long) no_ram.file_bytes);
    q4w_plan multi_no_ram;
    q4_dev_info multi_di = di;
    multi_di.mem_total = multi_di.mem_free;
    q4w_options multi_wo = wo;
    const int layers_first = (int) m->hp().n_layer / 2;
    multi_wo.layer_counts = {layers_first, (int) m->hp().n_layer - layers_first};
    const std::vector<q4_dev_info> dis(2, multi_di);
    const std::vector<q4_mem_need> needs(2, need);
    const q4_mem_split_multi multi = q4_mem_plan_multi(*m, multi_wo, dis, 0, 0, needs, k, multi_no_ram);
    CHECK(multi_no_ram.ram_bytes == 0 && multi.ram_experts == 0 && multi_no_ram.file_bytes > 0,
          "multi-device helper capacity overrode explicit zero RAM: %llu RAM, %llu file",
          (unsigned long long) multi_no_ram.ram_bytes, (unsigned long long) multi_no_ram.file_bytes);
    k.rhelper_capacity = UINT64_MAX;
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

// the memory settings (environment knobs of q4_dev_tiers.h)
struct cfg {
    const char * name;
    const char * vram, * ram, * kv_ram;
    bool         profile, ram_tier, drive;
};
const cfg k_cfgs[] = {
    {"50% of the experts in VRAM, the rest in RAM", "50", nullptr, nullptr, false, true, false},
    {"30% in VRAM by the profile, RAM 50% of the rest, the drive, KV pages in RAM", "30", "50", "1", true, true, true},
    {"every expert on the drive", "0", "0", nullptr, false, false, true},
};
constexpr unsigned k_all = 7;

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
                auto                     b  = make(*m, kv);
                const auto               t1 = std::chrono::steady_clock::now();
                const run_out            o  = run(*b, p, n_dec, V);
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

void test_auto_select_devices() {
    const uint64_t gib = 1ull << 30;
    auto mk = [&](int idx, uint64_t total_gib, int cc = 70, bool integrated = false) {
        q4_dev_info d;
        d.index      = idx;
        d.backend    = "cuda";
        d.mem_total  = total_gib * gib;
        d.mem_free   = total_gib * gib;
        d.cc         = cc;
        d.integrated = integrated;
        return d;
    };
    const uint64_t res = 512ull << 20;
    // 1) Fits GPU 0 -> single GPU unchanged
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 20 * gib, res);
        CHECK(got.size() == 1 && got[0] == 0, "auto_select: 20 GiB on 2x32 GiB should pick {0}");
    }
    // 2) Overflows GPU 0 (Q8 46 GiB need) -> picks {0, 1}
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 46 * gib, res);
        CHECK(got.size() == 2 && got[0] == 0 && got[1] == 1, "auto_select: 46 GiB on 2x32 GiB should pick {0,1}");
    }
    // 3) Mixed rig (3x 32 GiB + 1x 2 GiB display card at index 3): never picks the 2 GiB display card
    {
        const std::vector<q4_dev_info> devs = {mk(0, 32), mk(1, 32), mk(2, 32), mk(3, 2, 61)};
        const std::vector<int>         g2   = q4_auto_select_devices(devs, 46 * gib, res);
        CHECK(g2.size() == 2 && g2[0] == 0 && g2[1] == 1, "auto_select: 46 GiB on 3x32+2 should pick {0,1}");
        const std::vector<int> g3 = q4_auto_select_devices(devs, 120 * gib, res);
        CHECK(g3.size() == 3 && g3[0] == 0 && g3[1] == 1 && g3[2] == 2,
              "auto_select: 120 GiB on 3x32+2 should pick {0,1,2} and skip 2 GiB display card");
    }
    // 4) Discrete + integrated GPU: skips integrated card
    {
        const std::vector<q4_dev_info> devs = {mk(0, 24), mk(1, 64, 0, true)};
        const std::vector<int>         got  = q4_auto_select_devices(devs, 40 * gib, res);
        CHECK(got.size() == 1 && got[0] == 0, "auto_select: discrete+integrated should skip integrated card");
    }
    std::printf("auto_select: ok\n");
}

// Regression (#1869): FITQ batched prefill (`pf`) stays active when drive-tier experts are present, produces
// bit-exact prompt + decode rows vs all-in-VRAM, and keeps expert-profile pick counts single-counted.
void test_fitq_drive_prefill() {
    {  // Predicate checks: FITQ keeps batched prefill with has_drive=true; GGUF keeps !has_drive guard.
        const uint8_t * dummy_tab[1] = {nullptr};
        uint8_t         dummy_byte   = 0;
        q4_wdesc        fitq_tab{};
        fitq_tab.type    = q4::T_FITQ;
        fitq_tab.experts = dummy_tab;
        q4_wdesc gguf_contig{};
        gguf_contig.type = q4::T_Q8_0;
        gguf_contig.data = &dummy_byte;
        q4_wdesc gguf_tab{};
        gguf_tab.type    = q4::T_Q8_0;
        gguf_tab.experts = dummy_tab;

        CHECK(q4_dev_forward_moe_batched(12, true, true, fitq_tab),
              "fitq drive pf: FITQ with tables + has_drive must stay batched");
        CHECK(q4_dev_forward_moe_batched(12, true, false, fitq_tab),
              "fitq drive pf: FITQ with tables + !has_drive must stay batched");
        CHECK(!q4_dev_forward_moe_batched(8, true, true, fitq_tab),
              "fitq drive pf: T <= 8 must not take batched prefill");
        CHECK(!q4_dev_forward_moe_batched(12, false, true, fitq_tab),
              "fitq drive pf: prefill=false must not take batched prefill");
        CHECK(q4_dev_forward_moe_batched(12, true, false, gguf_contig),
              "fitq drive pf: contiguous GGUF without drive must stay batched");
        CHECK(!q4_dev_forward_moe_batched(12, true, true, gguf_contig),
              "fitq drive pf: contiguous GGUF with has_drive must keep guard");
        CHECK(!q4_dev_forward_moe_batched(12, true, false, gguf_tab),
              "fitq drive pf: GGUF with tables stays per-slot");
        CHECK(!q4_dev_forward_moe_batched(12, true, true, gguf_tab),
              "fitq drive pf: GGUF with tables + drive stays per-slot");
    }

    namespace fs = std::filesystem;
    const fs::path dir = fs::path("/tmp") / ("q4tiers-fitq-" + std::to_string((long) getpid()));
    const std::string prof = "/tmp/q4tiers-fitq-prof-" + std::to_string((long) getpid()) + ".txt";
    std::error_code ec;
    fs::remove_all(dir, ec);
    std::remove(prof.c_str());

    q4t::tiny_fitq_opts fo;
    fo.n_layers = 2;
    fo.n_expert = 8;
    fo.n_used   = 2;
    fo.idx_dim  = 32;  // multiple of 32 for Q8_0 KV
    fo.mtp      = false;
    const std::string mdir = q4t::make_tiny_fitq(dir, fo);
    std::unique_ptr<q4::model> m;
    try {
        m = q4::model::load(mdir);
    } catch (const std::exception & e) {
        CHECK(false, "fitq drive pf: load failed: %s", e.what());
        fs::remove_all(dir, ec);
        return;
    }

    const int64_t              V = m->hp().n_vocab;
    const std::vector<int32_t> p = tokens(12, (uint32_t) V, 17);
    const int                  n_dec = 1;
    auto make_pf = [&]() {
        q4::gpu_backend_options go;
        go.n_ctx      = 512;
        go.n_seq_max  = 2;
        go.n_ubatch   = 64;
        go.kv_type    = "q8";
        go.prefill    = 1;
        go.repeatable = false;
        return q4::make_gpu_backend(*m, go);
    };

    auto sum_profile = [&](const std::string & path) -> std::vector<uint64_t> {
        std::vector<uint64_t> sums((size_t) fo.n_layers, 0);
        std::ifstream f(path);
        std::string tag;
        uint64_t np = 0, ne = 0;
        if (!(f >> tag >> np >> ne) || tag != "q4-expert-profile") {
            return {};
        }
        uint32_t il = 0, ex = 0;
        uint64_t cnt = 0;
        while (f >> il >> ex >> cnt) {
            if (il < sums.size()) {
                sums[il] += cnt;
            }
        }
        return sums;
    };

    env_clear();
    run_out ref;
    try {
        auto b = make_pf();
        CHECK(b->info().experts_ram == 0 && b->info().experts_vram == b->info().experts_total,
              "fitq drive pf: ref must hold every expert in VRAM");
        ref = run(*b, p, n_dec, V);
    } catch (const std::exception & e) {
        CHECK(false, "fitq drive pf: ref failed: %s", e.what());
        fs::remove_all(dir, ec);
        return;
    }

    struct fcfg {
        const char * name;
        const char * vram;
        const char * ram;
        const char * kv_ram;
        bool         expect_ram;
    };
    const fcfg cases[] = {
        {"mixed VRAM+RAM+drive + KV in RAM", "25", "50", "1", true},
        {"all on drive", "0", "0", nullptr, false},
    };
    const uint64_t expect_picks = (uint64_t) (p.size() + (size_t) n_dec) * (uint64_t) fo.n_used;
    for (const fcfg & c : cases) {
        env_clear();
        std::remove(prof.c_str());
        setenv("MAYA_Q4_GPU_EXPERTS_VRAM", c.vram, 1);
        setenv("MAYA_Q4_GPU_EXPERTS_RAM", c.ram, 1);
        if (c.kv_ram) {
            setenv("MAYA_Q4_GPU_KV_RAM", c.kv_ram, 1);
        }
        setenv("MAYA_Q4_EXPERT_PROFILE_OUT", prof.c_str(), 1);
        try {
            auto                     b  = make_pf();
            const run_out            o  = run(*b, p, n_dec, V);
            const q4::backend_info & bi = b->info();
            const q4::backend_counters bc = b->counters();
            CHECK(o.rows == ref.rows && o.toks == ref.toks,
                  "fitq drive pf (%s): rows differ from all-in-VRAM (rel %.3e)", c.name, rel(o.rows, ref.rows));
            CHECK(bi.experts_vram + bi.experts_ram < bi.experts_total && bc.expert_lookups > 0 &&
                      bi.description.find("drive") != std::string::npos,
                  "fitq drive pf (%s): drive tier not exercised", c.name);
            CHECK(c.expect_ram ? (bi.experts_ram > 0) : (bi.experts_ram == 0),
                  "fitq drive pf (%s): unexpected RAM expert count %llu", c.name, (unsigned long long) bi.experts_ram);
            b.reset();
            const std::vector<uint64_t> sums = sum_profile(prof);
            CHECK(sums.size() == (size_t) fo.n_layers, "fitq drive pf (%s): missing profile", c.name);
            for (size_t il = 0; il < sums.size(); ++il) {
                CHECK(sums[il] == expect_picks,
                      "fitq drive pf (%s): layer %zu picks %llu != %llu (double/missed count)",
                      c.name, il, (unsigned long long) sums[il], (unsigned long long) expect_picks);
            }
        } catch (const std::exception & e) {
            CHECK(false, "fitq drive pf (%s): %s", c.name, e.what());
        }
    }

    env_clear();
    std::remove(prof.c_str());
    fs::remove_all(dir, ec);
    std::printf("fitq drive prefill: ok\n");
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    env_clear();
    test_budget();
    test_auto_select_devices();
    test_kv_place();
    test_ring_short();
    test_fitq_drive_prefill();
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
