// Project Maya - qwen4moe
//
// q4_real_bp4_top.cpp: the bit-plane head's exact top-k lists (Path C of q4g_fitq_mm_bp4_hip) on a real card,
// through the linked library's q4_dev_ops and its q4_dev_fb hooks (set_bp4_head, set_bp4_top, set_head_top), the
// way q4_dev_backend.cpp drives them. Each case runs the head twice on the same weights and inputs: Path A (the full
// head, logits rows) and Path C (lists only). Path C's lists must be the CPU sort of Path A's rows bit for bit (ids,
// values, the flag of each row), and a step Path C flags as non-finite must leave Path A's rows in y. Cases: peaked
// and flat heads, k 1 to 32, 1 to 16 rows, a candidate cap small enough to force whole rows, non-finite inputs,
// ties and signed zeros, Qwen4's vocabulary (248320 x 2048), and one Path C launch captured into a graph and
// replayed over changed inputs. Needs no model file. A CTest on a HIP build (q4_gpu_test_bp4_top_device,
// cmake/qwen4moe.cmake); builds that do not offer Path C (CUDA, SYCL) skip it.
// usage: q4_real_bp4_top [--skip-if-no-device] [--lean]. exit 1 on a failed check, 77 when nothing was tested.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_gguf.h"
#include "q4t_row_top.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

using q4t::row_top_report;

constexpr int32_t bp_max_t     = 16;   // q4_bp4_max_t (gpu/q4k_fitq_amd_dec.h): Path C takes up to 16 rows a step
constexpr size_t  bp_ctrl_size = 512;  // the head's control block (q4_bp4_ctrl, at most 512 bytes)
constexpr uint8_t bp_canary    = 0xA5;

uint64_t g_rng = 0x9E3779B97F4A7C15ull;

uint32_t rnd_u32() {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t) (g_rng >> 32);
}
float rnd_u() { return (float) rnd_u32() / 4294967296.0f; }        // [0, 1)
float rnd_n() { return (rnd_u() + rnd_u() + rnd_u() + rnd_u() - 2.0f) * 1.7320508f; }  // ~ N(0, 1)

uint16_t f2h(float f) {  // round to nearest F16 (normal range; the scales here are)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int      e = (int) ((u >> 23) & 0xff) - 127 + 15;
    const uint32_t m = u & 0x7fffffu;
    if (f == 0.0f || e <= 0) {
        return (uint16_t) s;
    }
    if (e >= 31) {
        return (uint16_t) (s | 0x7c00u);
    }
    uint32_t h = s | ((uint32_t) e << 10) | (m >> 13);
    if ((m >> 12) & 1u) {
        h += 1;
    }
    return (uint16_t) h;
}

// A plain8 FITQ head in the bit-plane layout the head kernels read: [high nibbles N*K/2][low nibbles N*K/2][s_row N
// F16]. Value of row r for input x: sum_e (w8[r][e] - 128) * xq[e] * x_scale * s_row[r].
struct bp_head {
    int32_t               N = 0, K = 0;
    std::vector<uint8_t>  w8;    // [N][K]
    std::vector<uint16_t> srow;  // [N]
    std::vector<uint8_t>  blob;
    float                 max_lo_n2 = 0.0f;

    void pack() {
        const size_t half = (size_t) N * (size_t) K / 2;
        blob.assign(2 * half + (size_t) N * 2 + 64, 0);
        for (int32_t r = 0; r < N; ++r) {
            const uint8_t * wr = w8.data() + (size_t) r * (size_t) K;
            double          lo = 0.0;
            for (int32_t e = 0; e < K; ++e) {
                const int     g = e / 32, rem = e % 32, q = rem / 4, j = rem % 4, w = q / 2, hiq = q % 2;
                const size_t  b = (size_t) r * (size_t) (K / 2) + (size_t) g * 16 + 4 * (size_t) w + (size_t) j;
                const uint8_t v = wr[e], hn = v >> 4, ln = v & 15;
                blob[b] |= (uint8_t) (hiq ? (hn << 4) : hn);
                blob[half + b] |= (uint8_t) (hiq ? (ln << 4) : ln);
                const double t = (double) ln - 7.5;
                lo += t * t;
            }
            max_lo_n2 = std::max(max_lo_n2, (float) std::sqrt(lo));
        }
        max_lo_n2 += 0.5f;
        std::memcpy(blob.data() + 2 * half, srow.data(), (size_t) N * 2);
    }
};

// hot rows (every N/hot-th) lean towards dir with gain hot_gain; the rest are noise around the centre
bp_head make_head(int32_t N, int32_t K, int32_t hot, float hot_gain, std::vector<float> & dir) {
    bp_head h;
    h.N = N;
    h.K = K;
    h.w8.resize((size_t) N * (size_t) K);
    h.srow.resize((size_t) N);
    dir.resize((size_t) K);
    for (int32_t e = 0; e < K; ++e) {
        dir[(size_t) e] = std::max(-127.0f, std::min(127.0f, std::round(rnd_n() * 40.0f)));
    }
    const int32_t step = hot > 0 ? std::max(1, N / hot) : 0;
    for (int32_t r = 0; r < N; ++r) {
        const float a = (step > 0 && r % step == 3) ? hot_gain * (0.5f + rnd_u()) : 0.0f;
        for (int32_t e = 0; e < K; ++e) {
            const float v = 128.0f + rnd_n() * 22.0f + a * dir[(size_t) e] / 40.0f;
            h.w8[(size_t) r * (size_t) K + (size_t) e] = (uint8_t) std::max(0.0f, std::min(255.0f, std::round(v)));
        }
        h.srow[(size_t) r] = f2h(0.001f * (0.5f + rnd_u()));
    }
    h.pack();
    return h;
}

std::vector<float> make_x(const std::vector<float> & dir, int32_t T, float noise) {
    const size_t       K = dir.size();
    std::vector<float> x((size_t) T * K);
    for (int32_t t = 0; t < T; ++t) {
        for (size_t e = 0; e < K; ++e) {
            x[(size_t) t * K + e] = dir[e] + rnd_n() * noise;
        }
    }
    return x;
}

// The head on device 0, with the buffers set_bp4_head / set_bp4_top take, sized for bp_max_t rows
struct bp_dev {
    q4_dev_ops & ops;
    q4_dev_fb &  fb;
    int32_t      N, K, cap;
    uint8_t *    w     = nullptr;
    void *       desc  = nullptr;
    void *       ctrl  = nullptr;
    float *      x     = nullptr;
    float *      y     = nullptr;
    void *       lists = nullptr;
    void *       cand  = nullptr;
    void *       out   = nullptr;
    size_t       wb, xb, yb, lb, cb, ob;
    bool         offered = false;

    bp_dev(q4_dev_ops & o, q4_dev_fb & f, const bp_head & h, int32_t cap_) : ops(o), fb(f), N(h.N), K(h.K), cap(cap_) {
        const q4_launch L{0, q4_queue_compute};
        wb   = h.blob.size();
        xb   = (size_t) bp_max_t * (size_t) K * sizeof(float);
        yb   = (size_t) bp_max_t * (size_t) N * sizeof(float);
        lb   = q4t::rt_scratch_bytes(bp_max_t);
        cb   = (size_t) bp_max_t * (size_t) cap * sizeof(q4a_top);
        ob   = q4t::rt_out_bytes(bp_max_t);
        w    = static_cast<uint8_t *>(ops.alloc(0, wb, q4_mem::device));
        desc = ops.alloc(0, sizeof(q4_fitq_slice_desc), q4_mem::device);
        ctrl = ops.alloc(0, bp_ctrl_size, q4_mem::device);
        x    = static_cast<float *>(ops.alloc(0, xb, q4_mem::device));
        y    = static_cast<float *>(ops.alloc(0, yb, q4_mem::device));
        lists = ops.alloc(0, lb, q4_mem::device);
        cand  = ops.alloc(0, cb, q4_mem::device);
        out   = ops.alloc(0, ob, q4_mem::device);
        q4_fitq_slice_desc d{};
        d.off_streams = 0;
        d.off_s_row   = (uint64_t) h.N * (uint64_t) h.K;
        d.raw_n_out   = h.N;
        ops.copy(L, w, h.blob.data(), wb);
        ops.copy(L, desc, &d, sizeof d);
        ops.fill(L, ctrl, 0, bp_ctrl_size);
        ops.sync(L);
        fb.set_bp4_head(0, w, h.N, h.max_lo_n2, ctrl);
        offered = fb.set_bp4_top(0, lists, cand, cap, out);
    }
    ~bp_dev() {
        fb.set_head_top(0);
        fb.set_bp4_top(0, nullptr, nullptr, 0, nullptr);
        fb.set_bp4_head(0, nullptr, 0, 0.0f, nullptr);
        for (void * p : {(void *) w, desc, ctrl, (void *) x, (void *) y, lists, cand, out}) {
            ops.release(0, p, q4_mem::device);
        }
    }
    bp_dev(const bp_dev &)             = delete;
    bp_dev & operator=(const bp_dev &) = delete;

    q4a_mm mm(int32_t T) const {
        q4a_mm a{};
        a.w.data   = w;
        a.w.type   = q4::T_FITQ;
        a.w.n_in   = K;
        a.w.n_out  = N;
        a.w.fitq   = static_cast<const q4_fitq_slice_desc *>(desc);
        a.w.fitq_code_mask = 1u;  // plain8 (code -1)
        a.w.fitq_dom_code  = -1;
        a.x   = x;
        a.ldx = K;
        a.y   = y;
        a.ldy = N;
        a.T   = T;
        a.epi = q4_epi_none;
        return a;
    }
};

struct case_stats {
    uint64_t rows = 0, cand = 0, whole = 0;
};

bool same_bits_or_nan(float a, float b) { return q4t::rt_bits(a) == q4t::rt_bits(b) || (a != a && b != b); }

// Path A then Path C over the inputs x (T rows): Path C's lists against a CPU sort of Path A's rows
void run_case(q4_dev_ops & ops, q4_dev_fb & fb, bp_dev & b, row_top_report & rep, case_stats & st, const char * name,
              const std::vector<float> & x, int32_t T, int32_t k) {
    const q4_launch   L{0, q4_queue_compute};
    const std::string tag = std::string(name) + " (N " + std::to_string(b.N) + " K " + std::to_string(b.K) + " T " +
                            std::to_string(T) + " k " + std::to_string(k) + " cap " + std::to_string(b.cap) + ")";
    ops.copy(L, b.x, x.data(), (size_t) T * (size_t) b.K * sizeof(float));
    // Path A: the full head
    fb.set_head_top(0);
    ops.fill(L, b.y, 0x7F, b.yb);
    ops.mm(L, b.mm(T));
    std::vector<float> ya((size_t) T * (size_t) b.N);
    ops.copy(L, ya.data(), b.y, ya.size() * sizeof(float));
    ops.sync(L);
    // Path C: the lists, with canaries on everything it may not write
    ops.fill(L, b.y, 0x7F, b.yb);
    ops.fill(L, b.ctrl, bp_canary, bp_ctrl_size);
    ops.fill(L, b.out, bp_canary, b.ob);
    fb.set_head_top(k);
    ops.mm(L, b.mm(T));
    fb.set_head_top(0);
    std::vector<q4a_top> got(b.ob / sizeof(q4a_top));
    std::vector<int32_t> cnt(bp_max_t);
    std::vector<float>   yc((size_t) T * (size_t) b.N);
    ops.copy(L, got.data(), b.out, b.ob);
    ops.copy(L, cnt.data(), b.ctrl, cnt.size() * sizeof(int32_t));
    ops.copy(L, yc.data(), b.y, yc.size() * sizeof(float));
    ops.sync(L);
    int32_t canary_i;
    std::memset(&canary_i, bp_canary, sizeof canary_i);
    rep.check(cnt[0] != canary_i, tag + ": Path C ran (its candidate counts were written)");
    const size_t stride  = Q4A_ROW_K + 1;
    bool         flagged = false;
    for (int32_t t = 0; t < T; ++t) {
        flagged = flagged || q4t::rt_bits(got[(size_t) t * stride + Q4A_ROW_K].v) != q4t::rt_bits(0.0f);
    }
    for (size_t i = (size_t) T * stride; i < got.size(); ++i) {
        uint8_t raw[sizeof(q4a_top)];
        std::memcpy(raw, &got[i], sizeof raw);
        bool untouched = true;
        for (uint8_t c : raw) {
            untouched = untouched && c == bp_canary;
        }
        if (!untouched) {
            rep.check(false, tag + ": output past row " + std::to_string(T) + " written");
            break;
        }
    }
    if (flagged) {
        // a non-finite step: Path C leaves the full rows in y, and the caller reads those
        size_t bad = SIZE_MAX;
        for (size_t i = 0; i < ya.size() && bad == SIZE_MAX; ++i) {
            if (!same_bits_or_nan(ya[i], yc[i])) {
                bad = i;
            }
        }
        rep.check(bad == SIZE_MAX, tag + ": flagged step, rows = Path A" +
                                       (bad == SIZE_MAX ? "" : " (first difference at " + std::to_string(bad) + ")"));
        std::printf("%s %s: flagged non-finite, rows = Path A\n", bad == SIZE_MAX ? "ok  " : "FAIL", tag.c_str());
        return;
    }
    const int fails0 = rep.fails;
    q4t::rt_compare(rep, tag, ya.data(), T, b.N, k, got);
    std::printf("%s %s: candidates", rep.fails == fails0 ? "ok  " : "FAIL", tag.c_str());
    for (int32_t t = 0; t < T; ++t) {
        ++st.rows;
        if (cnt[(size_t) t] > b.cap) {
            ++st.whole;
        } else {
            st.cand += (uint64_t) std::max(0, cnt[(size_t) t]);
        }
        if (t < 6) {
            std::printf(" %d", cnt[(size_t) t]);
        }
    }
    std::printf("\n");
}

// One Path C launch captured into a graph, replayed over three new inputs; each replay against Path A eagerly
void run_replay(q4_dev_ops & ops, q4_dev_fb & fb, bp_dev & b, row_top_report & rep, const std::vector<float> & dir,
                int32_t T, int32_t k) {
    const q4_launch L{0, q4_queue_compute};
    std::vector<float> x = make_x(dir, T, 30.0f);
    ops.copy(L, b.x, x.data(), x.size() * sizeof(float));
    ops.sync(L);
    fb.set_head_top(k);
    ops.graph_begin(L);
    ops.mm(L, b.mm(T));
    const int g = ops.graph_end(L);
    fb.set_head_top(0);
    for (int round = 0; round < 3; ++round) {
        const std::string tag = "graph replay " + std::to_string(round) + " (T " + std::to_string(T) + " k " +
                                std::to_string(k) + ")";
        x = make_x(dir, T, 30.0f + 10.0f * (float) round);
        // eager Path A over the new inputs
        ops.copy(L, b.x, x.data(), x.size() * sizeof(float));
        ops.mm(L, b.mm(T));
        std::vector<float> ya((size_t) T * (size_t) b.N);
        ops.copy(L, ya.data(), b.y, ya.size() * sizeof(float));
        ops.fill(L, b.out, bp_canary, b.ob);
        ops.graph_launch(L, g);
        std::vector<q4a_top> got(b.ob / sizeof(q4a_top));
        ops.copy(L, got.data(), b.out, b.ob);
        ops.sync(L);
        const int fails0 = rep.fails;
        q4t::rt_compare(rep, tag, ya.data(), T, b.N, k, got);
        std::printf("%s %s\n", rep.fails == fails0 ? "ok  " : "FAIL", tag.c_str());
    }
    ops.graph_free(g);
}

}  // namespace

int main(int argc, char ** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool skip_no_dev = false, lean = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--skip-if-no-device") {
            skip_no_dev = true;
        } else if (a == "--lean") {
            lean = true;
        } else {
            std::fprintf(stderr, "usage: q4_real_bp4_top [--skip-if-no-device] [--lean]\n");
            return 2;
        }
    }
    row_top_report              rep;
    case_stats                  st;
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::make_gpu_dev_ops(q4::gpu_backend_options{});
    } catch (const std::exception & e) {
        std::printf("q4_real_bp4_top: skipped (%s)\n", e.what());
        return skip_no_dev ? 77 : 1;
    }
    if (ops->n_devices() <= 0) {
        std::printf("q4_real_bp4_top: skipped (no GPU device available)\n");
        return skip_no_dev ? 77 : 1;
    }
    q4_dev_fb * fb = dynamic_cast<q4_dev_fb *>(ops.get());
    const q4_dev_info di = ops->info(0);
    std::printf("device: %s %s (%s), warp %d, graphs %d\n", di.backend.c_str(), di.name.c_str(), di.arch.c_str(),
                di.warp, di.graphs ? 1 : 0);
    if (fb == nullptr) {
        std::printf("q4_real_bp4_top: skipped (the backend has no head hooks)\n");
        return 77;
    }
    bool tested = false;
    try {
        fb->reserve_fitq(0, 32ull << 20);  // 128 MiB of FITQ scratch: Path C needs T rows of quantised inputs
        {
            std::vector<float> dir;
            const bp_head      h = make_head(4992, 528, 60, 6.0f, dir);
            bp_dev             b(*ops, *fb, h, 8192);
            if (!b.offered) {
                std::printf("q4_real_bp4_top: skipped (this backend does not offer the bit-plane head's top-k lists)\n");
                return 77;
            }
            tested = true;
            const std::vector<int32_t> Ts = lean ? std::vector<int32_t>{1, 5, 16} : std::vector<int32_t>{1, 2, 3, 5, 8, 16};
            for (int32_t T : Ts) {
                for (int32_t k : {1, 8, 20, 32}) {
                    run_case(*ops, *fb, b, rep, st, "peaked", make_x(dir, T, 30.0f), T, k);
                }
            }
            std::vector<float> x5 = make_x(dir, 5, 30.0f);
            x5[(size_t) 2 * 528 + 17] = INFINITY;
            run_case(*ops, *fb, b, rep, st, "input inf", x5, 5, 20);
            x5[(size_t) 2 * 528 + 17] = NAN;
            run_case(*ops, *fb, b, rep, st, "input nan", x5, 5, 20);
            if (di.graphs) {
                run_replay(*ops, *fb, b, rep, dir, 4, 20);
            } else {
                ++rep.skipped;
            }
        }
        {
            std::vector<float> dir;
            const bp_head      h = make_head(4992, 528, 60, 6.0f, dir);
            bp_dev             b(*ops, *fb, h, 24);  // small cap: rows past it are computed whole
            run_case(*ops, *fb, b, rep, st, "peaked small cap", make_x(dir, 4, 30.0f), 4, 20);
        }
        {
            std::vector<float> dir;
            const bp_head      h = make_head(3008, 2048, 0, 0.0f, dir);  // flat: no row stands out
            const std::vector<float> x = make_x(dir, 3, 60.0f);
            {
                bp_dev b(*ops, *fb, h, 8192);
                run_case(*ops, *fb, b, rep, st, "flat", x, 3, 32);
                run_case(*ops, *fb, b, rep, st, "flat k1", x, 3, 1);
            }
            bp_dev b(*ops, *fb, h, 40);
            run_case(*ops, *fb, b, rep, st, "flat cap 40", x, 3, 32);
        }
        {
            // ties and signed zeros: rows 0..9 copies of one hot row, rows 10..21 zero rows (w8 = 128) with s_row of
            // both signs, the rest pointed away from x
            bp_head h;
            h.N = 288;
            h.K = 64;
            h.w8.resize((size_t) h.N * (size_t) h.K);
            h.srow.resize((size_t) h.N);
            std::vector<float> dir((size_t) h.K);
            for (int32_t e = 0; e < h.K; ++e) {
                dir[(size_t) e] = (float) (1 + (int) (rnd_u32() % 100u)) * ((e & 1) ? 1.0f : -1.0f);
            }
            for (int32_t r = 0; r < h.N; ++r) {
                for (int32_t e = 0; e < h.K; ++e) {
                    const bool up = dir[(size_t) e] > 0.0f;
                    uint8_t    v  = r < 10 ? (up ? 200 : 60) : (r < 22 ? 128 : (uint8_t) (up ? 128 - r % 50 : 128 + r % 50));
                    h.w8[(size_t) r * (size_t) h.K + (size_t) e] = v;
                }
                h.srow[(size_t) r] = f2h(r < 10 ? 0.002f : (r < 22 ? ((r & 1) ? -0.001f : 0.001f) : 0.001f));
            }
            h.pack();
            bp_dev b(*ops, *fb, h, 8192);
            for (int32_t k : {5, 10, 15, 22, 32}) {
                run_case(*ops, *fb, b, rep, st, "ties and zeros", dir, 1, k);
                std::vector<float> neg(dir);
                for (float & v : neg) {
                    v = -v;
                }
                run_case(*ops, *fb, b, rep, st, "ties and zeros, x negated", neg, 1, k);
            }
        }
        {
            // Qwen4's head: 248320 rows of 2048
            std::vector<float> dir;
            const bp_head      h = make_head(248320, 2048, 300, 6.0f, dir);
            bp_dev             b(*ops, *fb, h, 8192);
            for (int32_t T : {1, 4}) {
                run_case(*ops, *fb, b, rep, st, "vocab 248320", make_x(dir, T, 30.0f), T, 20);
            }
        }
    } catch (const std::exception & e) {
        rep.check(false, std::string("threw: ") + e.what());
    }
    std::printf("rows %llu, candidates a row %.1f, rows whole %llu\n", (unsigned long long) st.rows,
                st.rows > st.whole ? (double) st.cand / (double) (st.rows - st.whole) : 0.0,
                (unsigned long long) st.whole);
    std::printf("q4_real_bp4_top: %s (%d checks, %d failures, %d not run)\n",
                rep.fails ? "RESULT: FAIL" : (tested ? "RESULT: ok" : "skipped"), rep.checks, rep.fails, rep.skipped);
    return rep.fails ? 1 : (tested ? 0 : 77);
}
