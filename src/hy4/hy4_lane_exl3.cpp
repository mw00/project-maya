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
};
}  // namespace

bool CpuExl3::ok(std::string& err) const {
    if (!kc::exl3_cpu_available() || !kc::exl3_cpu_vector())
        err = "EXL3 experts need a CPU with AVX2, FMA and F16C (an x86 one)";   // (the scalar loop wants aligned words)
    else if (!kc::exl3_cpu_k2_ok(k2))
        err = "EXL3 experts at " + std::to_string(k2) + " half bits";
    else if (n_embd <= 0 || n_ff <= 0 || n_embd % 256 || n_ff % 128)
        err = "EXL3 experts of " + std::to_string(n_embd) + " x " + std::to_string(n_ff);
    else
        return true;
    return false;
}

void cpu_experts(Lane& lane, const CpuExl3& ex, const std::vector<CpuEntry>& entries, const float* x, int T, float* out) {
    const int E = ex.n_embd, F = ex.n_ff, n = (int) entries.size();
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
    const auto room = [](std::vector<float>& v, size_t want) {   // (from a cache line's start)
        if (v.size() < want + 16) v.resize(want + 16);
        return reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(v.data()) + 63) / 64 * 64);
    };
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
    const auto nodes = [&](int jobs, const std::function<void(int)>* f, int) { lane.parallel_for(jobs, f[0]); };
    // steps, never the flow: there a job waits inside its thread for jobs of the step before, which may lie unclaimed in the
    // list of a worker that is parked (HY4_LANE_RESERVE)
    for (int r0 = 0; r0 < n; r0 += kSlots) {
        const int r1 = std::min(n, r0 + kSlots);
        sc.ents.clear();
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
