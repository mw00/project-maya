// tests/hy4_link_gpu_test.cu - maya-hy4's link helper on its GPU (src/hy4/hy4_link_gpu.cuh; no model): synthetic
// experts of the Maya quants' formats, the helper's token, window and prompt calls against the CPU lane computing the
// same entries (hy4::cpu_experts - what the helper stands in for), with every expert taken, with a part of them left
// to the lead's VRAM or to the CPU lane (the take table), and a call that takes none.
//
//   hy4_link_gpu_test                 the checks
//   hy4_link_gpu_test --helper EXE    (Linux) the helper's program itself - `EXE --link-helper`, maya-hy4 - started as a
//                                     lead starts it, on a small synthetic pack: its load, the experts it holds with
//                                     all the room and with a part of it, the masks, calls of every form read in place
//                                     and copied, a call it cannot run, its end
//   hy4_link_gpu_test --bench [--format iq4_xs] [--tokens 1] [--calls 400] [--experts 512]
//                                     a call's time on this GPU in tests/hy4_lane_bench's units and shapes (Hy4-flash's
//                                     1536 x 1536 experts, 16 a token drawn at random from more than the caches hold)
#include "../src/hy4/hy4_kernels.cuh"
#include "../src/hy4/hy4_lane.hpp"
#include "../src/hy4/hy4_link_gpu.cuh"
#include "../src/ds4/ds4_iq.cuh"

#if defined(__linux__)
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace iq = maya::ds4::gguf::iq;
namespace lk = hy4::link;

namespace {

int fails = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);     \
            ++fails;                                                              \
        }                                                                         \
    } while (0)

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
uint16_t f2h(float f) {   // (small positive values only: a block's scale)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    return e <= 0 ? 0 : (uint16_t) ((e << 10) | ((u >> 13) & 0x3ff));
}
int type_of(const std::string& s) {
    if (s == "iq2_xxs") return iq::kIQ2_XXS;
    if (s == "iq2_s") return 22;
    if (s == "iq3_xxs") return iq::kIQ3_XXS;
    if (s == "iq4_xs") return iq::kIQ4_XS;
    if (s == "q4_k") return iq::kQ4_K;
    return -1;
}
// random rows of `type`, each block's leading F16 scale (and Q4_K's dmin) small (tests/hy4_lane_bench.cpp's)
void fill(uint8_t* w, size_t bytes, int type, std::mt19937_64& rng) {
    for (size_t o = 0; o + 8 <= bytes; o += 8) {
        const uint64_t v = rng();
        std::memcpy(w + o, &v, 8);
    }
    const size_t bb = (size_t) iq::block_bytes(type);
    for (size_t o = 0; o + bb <= bytes; o += bb) {
        const uint16_t d = f2h(0.0005f + 0.0001f * (float) (rng() % 64));
        std::memcpy(w + o, &d, 2);
        if (type == iq::kQ4_K) {
            const uint16_t m = f2h(0.0002f + 0.0001f * (float) (rng() % 16));
            std::memcpy(w + o + 2, &m, 2);
        }
    }
}

// A layer's synthetic experts: the pack's stacked tensors (the CPU lane's view) and the lead's blob layout
struct Experts {
    int tg = 0, td = 0, E = 0, F = 0, n = 0;
    size_t gb = 0, db = 0;
    std::vector<uint8_t> gate, up, down;
    lk::LayerInfo li;
    hy4::CpuExperts cx;
    bool make(int type, int e_, int f_, int n_, float limit, std::mt19937_64& rng) {
        tg = td = type;
        E = e_;
        F = f_;
        n = n_;
        gb = iq::row_bytes(type, E) * (size_t) F;
        db = iq::row_bytes(type, F) * (size_t) E;
        gate.resize(gb * (size_t) n);
        up.resize(gb * (size_t) n);
        down.resize(db * (size_t) n);
        fill(gate.data(), gate.size(), type, rng);
        fill(up.data(), up.size(), type, rng);
        fill(down.data(), down.size(), type, rng);
        auto al = [](size_t b) { return (b + 255) / 256 * 256; };
        li.il = 7;
        li.tg = li.td = type;
        li.ffe = F;
        li.limit = limit;
        li.tr[0] = 0;
        li.tr[1] = al(gb);
        li.tr[2] = 2 * al(gb);
        li.blob = al(2 * al(gb) + db);
        std::string err;
        if (!cx.init(type, type, E, F, err)) {
            std::fprintf(stderr, "the CPU lane does not take %s: %s\n", iq::name(type), err.c_str());
            return false;
        }
        cx.gate = gate.data();
        cx.up = up.data();
        cx.down = down.data();
        cx.limit = limit;
        return true;
    }
    void blob(int e, uint8_t* b) const {
        std::memcpy(b + li.tr[0], gate.data() + (size_t) e * gb, gb);
        std::memcpy(b + li.tr[1], up.data() + (size_t) e * gb, gb);
        std::memcpy(b + li.tr[2], down.data() + (size_t) e * db, db);
    }
    // the helper's layer: the experts own[e] != 0 in expert order; slot[e] their slots
    bool upload(lk::Gpu& g, const std::vector<uint8_t>& own, std::vector<int>& slot, std::string& err) const {
        slot.assign((size_t) n, -1);
        std::vector<int> list;
        for (int e = 0; e < n; ++e)
            if (own[(size_t) e]) slot[(size_t) e] = (int) list.size(), list.push_back(e);
        const int layer = g.add_layer(li, (int) list.size(), err);
        if (layer < 0) return false;
        std::vector<uint8_t> host(li.blob * 16);
        for (size_t s0 = 0; s0 < list.size(); s0 += 16) {
            const int m = (int) std::min<size_t>(16, list.size() - s0);
            for (int i = 0; i < m; ++i) blob(list[s0 + (size_t) i], host.data() + (size_t) i * li.blob);
            if (!g.put_blobs(layer, (int) s0, m, host.data(), err)) return false;
        }
        return true;
    }
};

// a call's rows in host memory mapped for the GPU (as the link's block is)
struct Rows {
    int* ids = nullptr;
    float *w = nullptr, *x = nullptr, *out = nullptr;
    unsigned* flag = nullptr;
    bool make(int t_cap, int E) {
        const unsigned fl = cudaHostAllocMapped | cudaHostAllocPortable;
        const bool ok = cudaHostAlloc(&ids, sizeof(int) * (size_t) t_cap * 16, fl) == cudaSuccess &&
                        cudaHostAlloc(&w, sizeof(float) * (size_t) t_cap * 16, fl) == cudaSuccess &&
                        cudaHostAlloc(&x, sizeof(float) * (size_t) t_cap * E, fl) == cudaSuccess &&
                        cudaHostAlloc(&out, sizeof(float) * (size_t) t_cap * E, fl) == cudaSuccess &&
                        cudaHostAlloc(&flag, 256, fl) == cudaSuccess;
        if (ok) *flag = 0;
        return ok;
    }
    ~Rows() {
        for (void* p : {(void*) ids, (void*) w, (void*) x, (void*) out, (void*) flag})
            if (p) (void) cudaFreeHost(p);
    }
};
bool wait_flag(const unsigned* flag, unsigned seq, double timeout_s = 60.0) {
    const double t0 = now_s();
    while (lk::peek(flag) != seq) {
        if (now_s() - t0 > timeout_s) return false;
        lk::relax();
    }
    return true;
}

// One format: the helper's calls of T tokens against the CPU lane over the entries the take table names
void check_format(int type, int T, bool part, std::mt19937_64& rng) {
    const int E = 512, F = 768, NE = 40, nu = 16;
    Experts ex;
    if (!ex.make(type, E, F, NE, 7.0f, rng)) {
        ++fails;
        return;
    }
    // part: a third of the experts not held by the helper (the CPU lane's), a few the lead's VRAM holds
    std::vector<uint8_t> own((size_t) NE, 1), vram((size_t) NE, 0);
    if (part)
        for (int e = 0; e < NE; ++e) own[(size_t) e] = e % 3 != 1, vram[(size_t) e] = e % 7 == 2;
    lk::Gpu g;
    std::string err;
    std::vector<int> slot;
    CHECK(g.open(0, NE, nu, E, F, err));
    CHECK(g.prompt_scratch(std::max(T, 64), err));
    CHECK(ex.upload(g, own, slot, err));
    std::vector<int> take((size_t) NE);
    for (int e = 0; e < NE; ++e) take[(size_t) e] = vram[(size_t) e] ? -1 : slot[(size_t) e];
    CHECK(g.set_take(0, take.data(), err));
    if (!err.empty()) std::fprintf(stderr, "%s\n", err.c_str());
    Rows r;
    CHECK(r.make(std::max(T, 64), E));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < T * E; ++i) r.x[i] = nd(rng);
    std::vector<hy4::CpuEntry> ent;
    std::vector<float> w0((size_t) T * nu);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < nu) {
            const int e = (int) (rng() % (uint64_t) NE);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int j = 0; j < nu; ++j) {
            const float w = 0.02f + 0.01f * (float) (rng() % 8);
            r.ids[t * nu + j] = pick[(size_t) j];
            r.w[t * nu + j] = w0[(size_t) (t * nu + j)] = w;
            if (take[(size_t) pick[(size_t) j]] >= 0) ent.push_back({t, pick[(size_t) j], w});
        }
    }
    CHECK(g.run(0, T, r.ids, r.w, r.x, r.out, r.flag, 41u, err));
    CHECK(wait_flag(r.flag, 41u));
    std::vector<float> ref((size_t) T * E);
    static hy4::Lane lane(7);
    hy4::cpu_experts(lane, ex.cx, ent, r.x, T, ref.data());
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += (double) (r.out[i] - ref[i]) * (r.out[i] - ref[i]);
        den += (double) ref[i] * ref[i];
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  %s, %d token%s, %s: %zu of %d entries here, rel %.2e against the CPU lane\n", iq::name(type), T,
                T == 1 ? "" : "s", part ? "a part taken" : "every expert taken", ent.size(), T * nu, rel);
    // (the lane rounds its activations a scale a 256 values, the device a scale a 32: hy4_experts_test's bounds for
    //  the lane against the device's GEMVs, 3e-2 .. 4e-2 on random blocks)
    CHECK(den > 0);
    CHECK(rel < 5e-2);
    if (T <= hy4::k::kMaxWin)   // (the token path: the entries not taken have their weight zeroed where it lies)
        for (int i = 0; i < T * nu; ++i) CHECK(r.w[i] == (take[(size_t) r.ids[i]] >= 0 ? w0[(size_t) i] : 0.0f));
    // a call that takes none of its picks: zeros, and its flag
    std::vector<int> none((size_t) NE, -1);
    CHECK(g.set_take(0, none.data(), err));
    for (int i = 0; i < T * nu; ++i) r.w[i] = w0[(size_t) i];
    for (int i = 0; i < T * E; ++i) r.out[i] = 1.0f;
    CHECK(g.run(0, T, r.ids, r.w, r.x, r.out, r.flag, 42u, err));
    CHECK(wait_flag(r.flag, 42u));
    bool zero = true;
    for (int i = 0; i < T * E; ++i) zero = zero && r.out[i] == 0.0f;
    CHECK(zero);
    CHECK(hy4::k::errors() == 0);
}

int bench(const std::string& fmt, int tokens, int calls, int n_exp) {
    const int type = type_of(fmt);
    if (type < 0) {
        std::fprintf(stderr, "unknown format %s\n", fmt.c_str());
        return 2;
    }
    const int E = 1536, F = 1536, K = 16;
    std::mt19937_64 rng(12345);
    Experts ex;
    if (!ex.make(type, E, F, n_exp, 7.0f, rng)) return 2;
    lk::Gpu g;
    std::string err;
    std::vector<int> slot;
    const std::vector<uint8_t> own((size_t) n_exp, 1);
    if (!g.open(0, n_exp, K, E, F, err) || !g.prompt_scratch(tokens, err) || !ex.upload(g, own, slot, err) ||
        !g.set_take(0, slot.data(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    Rows r;
    if (!r.make(std::max(tokens, 16), E)) return 1;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < tokens * E; ++i) r.x[i] = nd(rng);
    auto draw = [&] {
        for (int t = 0; t < tokens; ++t) {
            std::vector<int> pick;
            while ((int) pick.size() < K) {
                const int e = (int) (rng() % (uint64_t) n_exp);
                if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
            }
            for (int j = 0; j < K; ++j) r.ids[t * K + j] = pick[(size_t) j], r.w[t * K + j] = 0.02f + 0.01f * (float) (rng() % 8);
        }
    };
    unsigned seq = 0;
    double best = 1e30, sum = 0;
    for (int c = -8; c < calls; ++c) {   // (8 calls first: the warm-up)
        draw();
        const double t0 = now_s();
        if (!g.run(0, tokens, r.ids, r.w, r.x, r.out, r.flag, ++seq, err) || !wait_flag(r.flag, seq)) {
            std::fprintf(stderr, "a call failed: %s\n", err.c_str());
            return 1;
        }
        const double s = now_s() - t0;
        if (c >= 0) best = std::min(best, s), sum += s;
    }
    const double mean = sum / calls;
    const double bytes = (double) std::min(tokens * K, n_exp) * (double) (2 * ex.gb + ex.db);
    std::printf("%s tokens %d on %s%s: mean %.3f ms (best %.3f), %.3f ms an expert-token, %.1f GB/s mean\n",
                fmt.c_str(), tokens, g.name().c_str(), g.integrated() ? " (unified memory)" : "", 1e3 * mean, 1e3 * best,
                1e3 * mean / ((double) tokens * K), bytes / mean / 1e9);
    return hy4::k::errors() == 0 ? 0 : 1;
}

#if defined(__linux__)
// ---- the helper's program, started as a lead starts it
struct Pack3 {   // a small synthetic pack: a dense layer, then MoE layers of three formats
    static constexpr int kMoe = 3, kE = 256, kF = 512, kNE = 24, kNu = 16, kCap = 64;
    std::string dir;
    Experts ex[kMoe];
    bool make(std::mt19937_64& rng) {
        char tmpl[] = "/tmp/hy4-link-test-XXXXXX";
        if (mkdtemp(tmpl) == nullptr) return false;
        dir = tmpl;
        const char* names[kMoe] = {"IQ4_XS", "IQ2_XXS", "Q4_K"};
        const int types[kMoe] = {iq::kIQ4_XS, iq::kIQ2_XXS, iq::kQ4_K};
        std::ofstream data(dir + "/experts.bin", std::ios::binary), t(dir + "/tensors.txt"), h(dir + "/hy4.txt");
        t << "file 0 " << dir << "/experts.bin\n";
        uint64_t off = 0;
        for (int i = 0; i < kMoe; ++i) {
            Experts& e = ex[i];
            if (!e.make(types[i], kE, kF, kNE, 7.0f, rng)) return false;
            e.li.il = i + 1;
            const std::string p = "blk." + std::to_string(i + 1) + ".";
            auto put = [&](const char* role, const std::vector<uint8_t>& w, int k, int n) {
                data.write((const char*) w.data(), (std::streamsize) w.size());
                t << "t " << p << role << " " << names[i] << " 0 " << off << " " << w.size() << " " << k << " " << n
                  << " " << kNE << "\n";
                off += w.size();
            };
            put("ffn_gate_exps.weight", e.gate, kE, kF);
            put("ffn_up_exps.weight", e.up, kE, kF);
            put("ffn_down_exps.weight", e.down, kF, kE);
        }
        h << "arch hy_v4_flash\nmodel_dir " << dir << "\nn_layer 4\nn_mtp 0\nn_embd 256\nn_vocab 64\ncontext_length 4096\n"
          << "n_ff 512\nn_dense_lead 1\nn_expert " << kNE << "\nn_expert_used " << kNu << "\nn_ff_exp " << kF
          << "\nn_expert_latent " << kE << "\nswiglu_limit 7,7,7,7\nrms_eps 1e-5\nq_lora 64\nkv_lora 64\nk_mla 48\n"
          << "v_mla 32\nrope_dim 16\nrope_base 10000\nrope_base_swa 10000\nn_swa 64\nheads 4,4,4,4\nswa 1,1,1,1\n"
          << "indexer 0,0,0,0\nix_heads 2\nix_dim 32\nix_top_k 8\nix_kpool 4\nix_select_tail 1\nhc 2\nhc_eps 1e-6\n";
        return data.good() && t.good() && h.good();
    }
    ~Pack3() {
        if (dir.empty()) return;
        for (const char* f : {"/experts.bin", "/tensors.txt", "/hy4.txt"}) ::unlink((dir + f).c_str());
        ::rmdir(dir.c_str());
    }
};

// One run of the helper: started with `extra` in its environment, the experts' masks as the test sets them, calls
struct Lead {
    lk::Layout lay;
    lk::Hdr* h = nullptr;
    uint8_t* base = nullptr;
    int fd = -1;
    pid_t pid = -1;
    uint32_t seq = 0;
    int* ids() const { return (int*) (base + lay.ids); }
    float* w() const { return (float*) (base + lay.w); }
    float* lat() const { return (float*) (base + lay.lat); }
    const float* out() const { return (const float*) (base + lay.out); }
    uint8_t* owned(int slot) const { return base + lay.owned + (size_t) slot * Pack3::kNE; }
    uint8_t* vram(int slot) const { return base + lay.vram + (size_t) slot * Pack3::kNE; }
    bool alive() {
        int st = 0;
        if (pid > 0 && waitpid(pid, &st, WNOHANG) == pid) pid = -1;
        return pid > 0;
    }
    bool start(const std::string& exe, const Pack3& pk, const std::vector<std::string>& extra) {
        lay = lk::layout(Pack3::kMoe, Pack3::kNE, Pack3::kE, Pack3::kCap);
        base = (uint8_t*) lk::create(lay.bytes, fd);
        if (base == nullptr) return false;
        h = new (base) lk::Hdr();
        h->magic = lk::kMagic;
        h->version = lk::kVersion;
        h->n_layers = Pack3::kMoe;
        h->n_expert = Pack3::kNE;
        h->n_used = Pack3::kNu;
        h->n_lat = Pack3::kE;
        h->t_cap = Pack3::kCap;
        h->win = hy4::k::kMaxWin;
        lk::put_layout(*h, lay);
        for (int i = 0; i < Pack3::kMoe; ++i) {
            h->layer[i] = pk.ex[i].li;
            uint16_t* rank = (uint16_t*) (base + lay.rank) + (size_t) i * Pack3::kNE;
            for (int e = 0; e < Pack3::kNE; ++e) rank[e] = (uint16_t) (Pack3::kNE - 1 - e);   // (the last expert first)
            for (int e = 0; e < Pack3::kNE; ++e) vram(i)[e] = e % 5 == 0;                    // (the lead's VRAM: every fifth)
        }
        std::vector<std::string> env;
        for (char** e = environ; e != nullptr && *e != nullptr; ++e) env.push_back(*e);
        env.insert(env.end(), extra.begin(), extra.end());
        std::vector<char*> envp;
        for (std::string& v : env) envp.push_back(v.data());
        envp.push_back(nullptr);
        const std::string arg = std::to_string(fd) + ":" + std::to_string(lay.bytes);
        std::vector<char*> argv = {(char*) exe.c_str(), (char*) "--link-helper", (char*) arg.c_str(), (char*) "--pack",
                                   (char*) pk.dir.c_str(), nullptr};
        if (posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), envp.data()) != 0) return false;
        h->lead_ready.store(1, std::memory_order_release);
        for (const double t0 = now_s(); h->ready.load(std::memory_order_acquire) == 0;) {
            if (!alive() || now_s() - t0 > 300.0) return false;
            usleep(2000);
        }
        return h->ready.load() == 1;
    }
    int call(int slot, int T) {
        h->job_slot = slot;
        h->job_T = T;
        h->req.store(++seq, std::memory_order_release);
        return lk::wait(*h, seq, 60.0, [this] { return alive(); }, [] { return now_s(); });
    }
    int stop() {   // the helper's exit code (-1: it did not end by itself)
        if (h != nullptr) h->quit.store(1, std::memory_order_release);
        int code = -1;
        for (int i = 0; i < 500 && pid > 0; ++i) {
            int st = 0;
            if (waitpid(pid, &st, WNOHANG) == pid) {
                code = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
                pid = -1;
            } else {
                usleep(10000);
            }
        }
        if (pid > 0) {
            kill(pid, SIGKILL);
            waitpid(pid, nullptr, 0);
            pid = -1;
        }
        lk::release(base, lay.bytes, fd);
        base = nullptr;
        h = nullptr;
        return code;
    }
};

// A call of T tokens on a layer against the CPU lane over the entries the helper takes now (owned, not in VRAM)
void helper_call(Lead& L, const Pack3& pk, int slot, int T, std::mt19937_64& rng, const char* what) {
    const int nu = Pack3::kNu, E = Pack3::kE;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < T * E; ++i) L.lat()[i] = nd(rng);
    std::vector<hy4::CpuEntry> ent;
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while ((int) pick.size() < nu) {
            const int e = (int) (rng() % (uint64_t) Pack3::kNE);
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int j = 0; j < nu; ++j) {
            const float w = 0.02f + 0.01f * (float) (rng() % 8);
            L.ids()[t * nu + j] = pick[(size_t) j];
            L.w()[t * nu + j] = w;
            if (L.owned(slot)[pick[(size_t) j]] && !L.vram(slot)[pick[(size_t) j]]) ent.push_back({t, pick[(size_t) j], w});
        }
    }
    std::vector<float> x(L.lat(), L.lat() + (size_t) T * E), ref((size_t) T * E);
    const int r = L.call(slot, T);
    CHECK(r == lk::kDone);
    if (r != lk::kDone) return;
    static hy4::Lane lane(7);
    hy4::cpu_experts(lane, pk.ex[slot].cx, ent, x.data(), T, ref.data());
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        num += (double) (L.out()[i] - ref[i]) * (L.out()[i] - ref[i]);
        den += (double) ref[i] * ref[i];
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    std::printf("  helper, %s, layer %d (%s), %d token%s: %zu of %d entries its own, rel %.2e against the CPU lane\n", what,
                pk.ex[slot].li.il, iq::name(pk.ex[slot].tg), T, T == 1 ? "" : "s", ent.size(), T * nu, rel);
    CHECK(ent.empty() ? num == 0 : rel < 5e-2);
}

int helper_test(const std::string& exe) {
    std::mt19937_64 rng(4242);
    Pack3 pk;
    if (!pk.make(rng)) {
        std::fprintf(stderr, "no synthetic pack in /tmp\n");
        return 1;
    }
    // every expert held, the rows read where the lead put them (a unified-memory GPU's default) and copied
    for (const char* mode : {"in place", "copied"}) {
        Lead L;
        const bool in_place = std::strcmp(mode, "in place") == 0;
        CHECK(L.start(exe, pk, {in_place ? "HY4_LINK_INPLACE=1" : "HY4_LINK_INPLACE=0"}));
        if (L.h == nullptr || L.h->ready.load() != 1) {
            std::fprintf(stderr, "the helper did not load: %s\n", L.h ? L.h->err : "no block");
            L.stop();
            return 1;
        }
        CHECK(L.h->owned == (long long) Pack3::kMoe * Pack3::kNE);
        CHECK(L.h->prompt_ok == 1);
        for (int i = 0; i < Pack3::kMoe; ++i)
            for (int e = 0; e < Pack3::kNE; ++e) CHECK(L.owned(i)[e] == 1);
        for (int slot = 0; slot < Pack3::kMoe; ++slot)
            for (int T : {1, 5, 16, 40}) helper_call(L, pk, slot, T, rng, mode);
        // the lead moved experts in and out of its VRAM: the next call takes the others
        for (int e = 0; e < Pack3::kNE; ++e) L.vram(1)[e] = e % 3 == 0;
        L.h->vram_gen.fetch_add(1, std::memory_order_release);
        for (int T : {1, 16, 40}) helper_call(L, pk, 1, T, rng, "after a move");
        // a call it cannot run (more tokens than the block brings): said, and the next one answered
        L.h->job_slot = 0;
        L.h->job_T = Pack3::kCap + 1;
        L.h->req.store(++L.seq, std::memory_order_release);
        CHECK(lk::wait(*L.h, L.seq, 30.0, [&] { return L.alive(); }, [] { return now_s(); }) == lk::kBad);
        helper_call(L, pk, 0, 3, rng, "after a call it refused");
        CHECK(L.stop() == 0);   // (quit: it ends by itself)
    }
    // room for a part of the experts: the same count a layer, the lead's order (the last experts first here), none of
    // the lead's own VRAM experts; the others stay the CPU lane's (the helper adds nothing for them)
    {
        double per = 0;
        for (const Experts& e : pk.ex) per += (double) e.li.blob;
        char gb[64];
        std::snprintf(gb, sizeof gb, "HY4_LINK_GB=%.9f", 9.5 * per / 1e9);   // (9 experts a layer)
        Lead L;
        CHECK(L.start(exe, pk, {gb}));
        if (L.h != nullptr && L.h->ready.load() == 1) {
            CHECK(L.h->owned == 9 * Pack3::kMoe);
            for (int i = 0; i < Pack3::kMoe; ++i) {
                int n = 0, last = -1;
                for (int e = 0; e < Pack3::kNE; ++e)
                    if (L.owned(i)[e]) {
                        ++n;
                        last = e;
                        CHECK(e % 5 != 0);
                    }
                CHECK(n == 9 && last == Pack3::kNE - 1);
                for (int e = 0; e < 8; ++e) CHECK(L.owned(i)[e] == 0);   // (the lowest ranked: not held)
            }
            for (int slot = 0; slot < Pack3::kMoe; ++slot)
                for (int T : {1, 16, 40}) helper_call(L, pk, slot, T, rng, "a part held");
        } else {
            std::fprintf(stderr, "the helper did not load with a part of the room: %s\n", L.h ? L.h->err : "no block");
        }
        CHECK(L.stop() == 0);
    }
    // a lead of another version: refused before anything is loaded, with the reason in the block
    {
        Lead L;
        L.lay = lk::layout(Pack3::kMoe, Pack3::kNE, Pack3::kE, Pack3::kCap);
        L.base = (uint8_t*) lk::create(L.lay.bytes, L.fd);
        L.h = new (L.base) lk::Hdr();
        L.h->magic = lk::kMagic;
        L.h->version = lk::kVersion + 1;
        const std::string arg = std::to_string(L.fd) + ":" + std::to_string(L.lay.bytes);
        std::vector<char*> argv = {(char*) exe.c_str(), (char*) "--link-helper", (char*) arg.c_str(), (char*) "--pack",
                                   (char*) pk.dir.c_str(), nullptr};
        CHECK(posix_spawn(&L.pid, exe.c_str(), nullptr, nullptr, argv.data(), environ) == 0);
        int st = 0;
        CHECK(waitpid(L.pid, &st, 0) == L.pid && WIFEXITED(st) && WEXITSTATUS(st) == 1);
        L.pid = -1;
        CHECK(L.h->ready.load() == 2 && std::strstr(L.h->err, "another version") != nullptr);
        L.stop();
    }
    std::printf(fails ? "FAILED: %d\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::string fmt = "iq4_xs", helper;
    int tokens = 1, calls = 400, n_exp = 512;
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--selftest") continue;
        else if (i + 1 >= argc) return 2;
        else if (a == "--format") fmt = argv[++i];
        else if (a == "--helper") helper = argv[++i];
        else if (a == "--tokens") tokens = std::atoi(argv[++i]);
        else if (a == "--calls") calls = std::atoi(argv[++i]);
        else if (a == "--experts") n_exp = std::atoi(argv[++i]);
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::fprintf(stderr, "no GPU\n");
        return 1;
    }
    if (do_bench) return bench(fmt, std::max(1, tokens), std::max(1, calls), std::max(16, n_exp));
    if (!helper.empty()) {
#if defined(__linux__)
        return helper_test(helper);
#else
        std::printf("the helper's program: Linux only\n");
        return 0;
#endif
    }
    std::mt19937_64 rng(2026);
    for (const char* f : {"iq4_xs", "iq2_xxs", "iq3_xxs", "q4_k"})
        for (int T : {1, 3, 16, 40})
            for (bool part : {false, true}) check_format(type_of(f), T, part, rng);
    std::printf(fails ? "FAILED: %d\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
