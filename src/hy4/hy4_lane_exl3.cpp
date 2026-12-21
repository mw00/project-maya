// maya-hy4's CPU lane for EXL3 experts (hy4_lane_exl3.hpp)
#include "hy4_lane_exl3.hpp"

#include <algorithm>
#include <functional>

#include "../ds4/ds4_cpu_exl3.hpp"

namespace hy4 {

namespace kc = maya::kernels::cpu;
using maya::ds4::Exl3Lane;
using maya::ds4::LaneEnt;

namespace {
constexpr int kTok = kc::kExl3CpuMaxN;   // tokens that share one reading of an expert
constexpr int kSlots = 128;              // rows of scratch, about 166 KB each: a prompt's entries go through in parts

struct Scratch {
    std::vector<float> xh, xsb, acc, xhd, xsd, accd, y;
    std::vector<int> order;                  // the entries by expert, each expert's in the call's order
    std::vector<LaneEnt> ents;
    std::vector<int> t_off, t_cur, t_ent, toks, row;   // each token's entries in the call's order, an entry's row of y
    struct Busy { int e, slot0, n; };        // an expert with many tokens in this part: rows slot0 .. slot0 + n
    std::vector<Busy> busy;
    size_t first = 0;                        // the part's first row
    std::vector<int> few;                    // the others, as places in ents
};

// from a cache line's start
float* room(std::vector<float>& v, size_t want) {
    if (v.size() < want + 16) v.resize(want + 16);
    return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(v.data()) + 63) / 64 * 64);
}
// a thread's own, for the GEMM: a block of weights as F32, a piece's inputs, the rows' places
struct Own {
    std::vector<float> wc, in, acc;
    const float* xp[kSlots];
    float* ap[kSlots];
};
}  // namespace

bool CpuExl3::ok(std::string& err) const {
    if (!kc::exl3_cpu_available() || !kc::exl3_cpu_vector())
        err = "EXL3 experts need a CPU with AVX2, FMA and F16C (an x86 one)";   // (the scalar loop wants aligned words)
    else if (!kc::exl3_cpu_k2_ok(k2))
        err = "EXL3 experts at " + std::to_string(k2) + " half bits";
    else if (n_embd <= 0 || n_ff <= 0 || n_embd % 256 || n_ff % 128)
        err = "EXL3 experts of " + std::to_string(n_embd) + " x " + std::to_string(n_ff);
    else if (window <= 0)
        err = "EXL3 experts without the length of a token window";
    else
        return true;
    return false;
}

bool lane_exl3_gemm(const char* v, int& mode) {
    mode = kc::exl3_cpu_tier() == 1 ? 2 : 0;
    if (!v || !*v) return true;
    if (v[0] < '0' || v[0] > '2' || v[1]) return false;
    mode = v[0] - '0';
    return true;
}

int lane_exl3_form(const CpuExl3& ex, int T) {
    return T > ex.window || ex.gemm != 2 ? ex.gemm : kc::exl3_cpu_tier() == 1 ? 1 : 0;
}

std::atomic<uint64_t>& lane_exl3_gemms() {
    static std::atomic<uint64_t> n{0};
    return n;
}

void cpu_experts(Lane& lane, const CpuExl3& ex, const std::vector<CpuEntry>& entries, const float* x, int T, float* out) {
    const int E = ex.n_embd, F = ex.n_ff, n = (int) entries.size(), form = lane_exl3_form(ex, T);
    std::fill(out, out + (size_t) T * E, 0.0f);
    if (n == 0) return;
    thread_local Scratch tls;
    Scratch& sc = tls;   // (the caller's: the workers use it through this reference, never their own thread_local)
    sc.order.resize((size_t) n);
    for (int i = 0; i < n; ++i) sc.order[(size_t) i] = i;
    std::stable_sort(sc.order.begin(), sc.order.end(),
                     [&](int i, int j) { return entries[(size_t) i].e < entries[(size_t) j].e; });
    sc.row.resize((size_t) n);
    for (int r = 0; r < n; ++r) sc.row[(size_t) sc.order[(size_t) r]] = r;

    Exl3Lane c;   // (one NUMA node: every thread works on every expert)
    c.E = E, c.FF = F, c.NH = 1, c.slots = std::min(n, kSlots), c.lim = ex.limit;
    c.ff_off[0] = 0, c.ff_n[0] = c.ff_stride = F;
    c.split_w = lane.active() + 1;   // (an expert or two: their pieces cut by columns too, so that no thread is idle - the same bits)
    const size_t S = (size_t) c.slots, gq = (size_t) E / 256, dq = (size_t) F / 128;
    c.xh = room(sc.xh, S * 2 * (size_t) E);
    c.xsb = room(sc.xsb, S * 2 * ((size_t) E / 128));
    c.acc = room(sc.acc, S * 2 * gq * (size_t) F);
    c.xhd = room(sc.xhd, S * (size_t) F);
    c.xsd = room(sc.xsd, S * dq);
    c.accd = room(sc.accd, S * dq * (size_t) E);
    float* const y = room(sc.y, (size_t) n * (size_t) E);

    const auto part = [&](int e, int, int r) {
        const uint8_t* b = ex.at[(size_t) e];
        kc::Exl3Part p;
        p.trellis = reinterpret_cast<const uint32_t*>(b + ex.trellis[r]);
        p.suh = reinterpret_cast<const uint16_t*>(b + ex.suh[r]);
        p.svh = reinterpret_cast<const uint16_t*>(b + ex.svh[r]);
        p.k = r == 2 ? F : E;
        p.n = r == 2 ? E : F;
        p.k2 = ex.k2;
        return p;
    };
    // An expert with ex.gemm_from tokens or more: its weights decoded once for all of its tokens and not for every kTok.
    // form 1: its steps 0 and 2 (the products) as GEMMs, one piece of the inputs a call, its sums where the row kernels
    // put them and begun at zero as theirs, so steps 1 and 3 add the same pieces: the same bits.  Cut by columns where there
    // are fewer pieces than threads
    const int W = 4 * ex.k2, GQ = (int) gq, DQ = (int) dq;   // (a tile's words, pieces of gate / up, of the down)
    const auto gemm = [&](const Scratch::Busy& b, int m, int q, int c0, int c1) {
        thread_local Own own;
        lane_exl3_gemms().fetch_add(1, std::memory_order_relaxed);
        const int in = m == 2 ? 128 : 256;
        kc::Exl3Part p = part(b.e, 0, m);
        p.trellis += (size_t) q * (size_t) (in / 16) * (size_t) (p.n / 16) * (size_t) W;
        p.k = in;
        float* xl = m == 2 ? nullptr : room(own.in, (size_t) b.n * 256);
        for (int i = 0; i < b.n; ++i) {
            const size_t sl = (size_t) (b.slot0 + i);
            if (m == 2) {
                own.xp[i] = c.xhd + sl * (size_t) F + (size_t) q * 128;
                own.ap[i] = c.accd + (sl * dq + (size_t) q) * (size_t) E + c0;
                continue;
            }
            const float* xt = x + (size_t) entries[(size_t) sc.order[(size_t) (b.slot0 + i) + sc.first]].t * (size_t) E + (size_t) q * 256;
            float* to = xl + (size_t) i * 256;
            for (int h = 0; h < 2; ++h) {
                const float s = kc::exl3_cpu_prepare_block(p.suh + (2 * q + h) * 128, xt + h * 128, to + h * 128);
                if (c0 == 0) c.xsb[(sl * 2 + (size_t) m) * ((size_t) E / 128) + (size_t) (2 * q + h)] = s;
            }
            own.xp[i] = to;
            own.ap[i] = c.acc + ((sl * 2 + (size_t) m) * gq + (size_t) q) * (size_t) F + c0;
        }
        kc::exl3_cpu_band_gemm(p, own.xp, b.n, c0, (c1 - c0) / 128, own.ap, room(own.wc, kc::exl3_cpu_gemm_scratch()));
    };
    // form 2: bands of 128 columns over all of the inputs at once, nothing put down in between.  Its steps: the rotated
    // inputs of gate and up, 128 a job | a band of both, the SwiGLU, the down's input | a band of the down, the output | none
    const int EB = E / 128, FB = F / 128;
    const int whole_jobs[4] = {2 * EB, FB, EB, 0}, few_jobs[4] = {2 * GQ, FB, DQ, EB};   // (an expert's, a step; an entry's)
    const auto whole = [&](const Scratch::Busy& b, int step, int j) {
        thread_local Own own;
        const auto xh = [&](int i, int r) { return c.xh + ((size_t) (b.slot0 + i) * 2 + (size_t) r) * (size_t) E; };
        const auto xsb = [&](int i, int r) { return c.xsb + ((size_t) (b.slot0 + i) * 2 + (size_t) r) * (size_t) EB; };
        if (step == 0) {
            const int r = j / EB, g = j % EB;
            const kc::Exl3Part p = part(b.e, 0, r);
            for (int i = 0; i < b.n; ++i) {
                const int t = entries[(size_t) sc.order[(size_t) (b.slot0 + i) + sc.first]].t;
                xsb(i, r)[g] = kc::exl3_cpu_prepare_block(p.suh + g * 128, x + (size_t) t * (size_t) E + g * 128, xh(i, r) + g * 128);
            }
            return;
        }
        float* const wc = room(own.wc, kc::exl3_cpu_gemm_scratch());
        float* const acc = room(own.acc, (size_t) 2 * kSlots * 128);
        const auto band = [&](const kc::Exl3Part& p, float* a) {
            lane_exl3_gemms().fetch_add(1, std::memory_order_relaxed);
            for (int i = 0; i < b.n; ++i) own.ap[i] = a + (size_t) i * 128;
            kc::exl3_cpu_band_gemm(p, own.xp, b.n, j * 128, 1, own.ap, wc);
        };
        const auto total = [](const float* s, int n) {
            double v = 0.0;
            for (int k = 0; k < n; ++k) v += s[k];
            return (float) v;
        };
        const kc::Exl3Part pd = part(b.e, 0, 2);
        if (step == 1) {
            const kc::Exl3Part gu[2] = {part(b.e, 0, 0), part(b.e, 0, 1)};
            for (int r = 0; r < 2; ++r) {
                for (int i = 0; i < b.n; ++i) own.xp[i] = xh(i, r);
                band(gu[r], acc + (size_t) r * kSlots * 128);
            }
            for (int i = 0; i < b.n; ++i) {
                float v[2][128], h[128];
                for (int r = 0; r < 2; ++r)
                    kc::exl3_cpu_band_out(gu[r], acc + ((size_t) r * kSlots + (size_t) i) * 128, total(xsb(i, r), EB), j * 128, v[r]);
                for (int k = 0; k < 128; ++k) {
                    float g = v[0][k], u = v[1][k];
                    if (c.lim > 0.0f) g = std::min(g, c.lim), u = std::min(std::max(u, -c.lim), c.lim);
                    h[k] = g / (1.0f + std::exp(-g)) * u;
                }
                const size_t sl = (size_t) (b.slot0 + i);
                c.xsd[sl * dq + (size_t) j] = kc::exl3_cpu_prepare_block(pd.suh + j * 128, h, c.xhd + sl * (size_t) F + j * 128);
            }
            return;
        }
        for (int i = 0; i < b.n; ++i) own.xp[i] = c.xhd + (size_t) (b.slot0 + i) * (size_t) F;
        band(pd, acc);
        for (int i = 0; i < b.n; ++i) {
            const size_t sl = (size_t) (b.slot0 + i);
            kc::exl3_cpu_band_out(pd, acc + (size_t) i * 128, total(c.xsd + sl * dq, FB), j * 128, c.yd + sl * (size_t) E + j * 128);
        }
    };
    const auto nodes = [&](int jobs, const std::function<void(int)>* f, int step) {
        if (!sc.busy.empty() && form == 2) {
            const int B = whole_jobs[step], P = few_jobs[step], nw = (int) sc.busy.size() * B;
            const std::function<void(int)> g = [&](int j) {
                if (j < nw) return whole(sc.busy[(size_t) (j / B)], step, j % B);
                j -= nw;
                f[0](sc.few[(size_t) (j / P)] * P + j % P);
            };
            return lane.parallel_for(nw + (int) sc.few.size() * P, g);
        }
        if (sc.busy.empty() || step % 2) return lane.parallel_for(jobs, f[0]);
        const int P = step == 0 ? 2 * GQ : DQ, cols = step == 0 ? F : E;   // (pieces an expert, columns)
        const int nb = (int) sc.busy.size(), nf = (int) sc.few.size();
        const int R = std::max(1, maya::ds4::exl3_split_runs((nb + nf) * P, lane.active() + 1, cols / 128));
        const int wide = cols / R;
        const std::function<void(int)> g = [&](int j) {
            if (j >= nb * P * R) {   // (the row kernels' own jobs, not cut by columns: split_w is 1 in such a part)
                j -= nb * P * R;
                return f[0](sc.few[(size_t) (j / P)] * P + j % P);
            }
            const int u = j % R, k = j / R % P;
            gemm(sc.busy[(size_t) (j / R / P)], step == 0 ? k / GQ : 2, step == 0 ? k % GQ : k, u * wide, (u + 1) * wide);
        };
        lane.parallel_for(nb * P * R + nf * P, g);
    };
    // steps, never the flow: there a job waits inside its thread for jobs of the step before, which may lie unclaimed in the
    // list of a worker that is parked (HY4_LANE_RESERVE)
    for (int r0 = 0; r0 < n; r0 += kSlots) {
        const int r1 = std::min(n, r0 + kSlots);
        sc.ents.clear();
        sc.first = (size_t) r0;
        for (int r = r0; r < r1; ++r) {
            const CpuEntry& en = entries[(size_t) sc.order[(size_t) r]];
            if (sc.ents.empty() || sc.ents.back().e != en.e || sc.ents.back().n == kTok) {
                LaneEnt g;
                g.e = en.e;
                g.slot0 = r - r0;
                sc.ents.push_back(g);
            }
            LaneEnt& g = sc.ents.back();
            g.tok[g.n++] = en.t;
        }
        sc.busy.clear();
        sc.few.clear();
        if (form > 0) {
            const auto is = [&](int r, int e) { return r >= 0 && r < n && entries[(size_t) sc.order[(size_t) r]].e == e; };
            for (size_t i = 0, j; i < sc.ents.size(); i = j) {
                const int e = sc.ents[i].e;
                int rows = 0;
                for (j = i; j < sc.ents.size() && sc.ents[j].e == e; ++j) rows += sc.ents[j].n;
                int all = rows;   // (the call's, not the part's: where a part ends says nothing about an expert)
                for (int r = r0 - 1; i == 0 && all < ex.gemm_from && is(r, e); --r) ++all;
                for (int r = r1; j == sc.ents.size() && all < ex.gemm_from && is(r, e); ++r) ++all;
                if (all >= ex.gemm_from) sc.busy.push_back({e, sc.ents[i].slot0, rows});
                else
                    for (size_t k = i; k < j; ++k) sc.few.push_back((int) k);
            }
        }
        c.split_w = sc.busy.empty() ? lane.active() + 1 : 1;
        c.yd = y + (size_t) r0 * (size_t) E;
        maya::ds4::exl3_experts(c, x, (size_t) E, sc.ents.data(), (int) sc.ents.size(), part, nodes, [](int) {}, false);
    }

    // each token's weighted sum, in its entries' order
    sc.t_off.assign((size_t) T + 1, 0);
    for (const CpuEntry& en : entries) ++sc.t_off[(size_t) en.t + 1];
    sc.toks.clear();
    for (int t = 0; t < T; ++t) {
        if (sc.t_off[(size_t) t + 1] > 0) sc.toks.push_back(t);
        sc.t_off[(size_t) t + 1] += sc.t_off[(size_t) t];
    }
    sc.t_cur.assign(sc.t_off.begin(), sc.t_off.begin() + T);
    sc.t_ent.resize((size_t) n);
    for (int i = 0; i < n; ++i) sc.t_ent[(size_t) sc.t_cur[(size_t) entries[(size_t) i].t]++] = i;
    const std::function<void(int)> sum = [&](int k) {
        const int t = sc.toks[(size_t) k];
        float* o = out + (size_t) t * (size_t) E;
        for (int p = sc.t_off[(size_t) t]; p < sc.t_off[(size_t) t + 1]; ++p) {
            const int i = sc.t_ent[(size_t) p];
            const float w = entries[(size_t) i].w;
            const float* v = y + (size_t) sc.row[(size_t) i] * (size_t) E;
            for (int d = 0; d < E; ++d) o[d] += w * v[d];
        }
    };
    if (sc.toks.size() >= 4) lane.parallel_for((int) sc.toks.size(), sum);
    else
        for (int k = 0; k < (int) sc.toks.size(); ++k) sum(k);
    LaneCount& lc = lane_count();
    lc.entries.fetch_add(n, std::memory_order_relaxed);
}

void warm_experts(const CpuExl3& ex, const std::vector<int>& experts, const std::atomic<bool>& stop) {
    volatile uint8_t sink = 0;
    for (int e : experts) {
        if (stop.load(std::memory_order_relaxed)) return;
        const uint8_t* p = ex.at[(size_t) e];
        for (size_t b = 0; b < ex.bytes; b += 4096) sink = sink ^ p[b];
        if (ex.bytes) sink = sink ^ p[ex.bytes - 1];   // (a run that begins inside a page ends in one more)
    }
}

#ifndef HY4_LANE_EXL3_KERNELS
#define HY4_LANE_EXL3_KERNELS unknown
#endif
#define HY4_EXL3_STR2(x) #x
#define HY4_EXL3_STR(x) HY4_EXL3_STR2(x)
const char* lane_exl3_kernels_id() { return HY4_EXL3_STR(HY4_LANE_EXL3_KERNELS); }

}  // namespace hy4
