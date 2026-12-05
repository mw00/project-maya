// probe_blocks.hpp - raw block builders for the black-box probes of the dot kernels (clean-room round P-7 / P-8).
// A ProbeRow holds nb weight blocks and nb activation blocks as raw bytes (FORMAT-SPEC layouts).  set_product(b, i, rng) makes element i of block b
// contribute a random non-zero integer to the kernel's integer sum (all other activation entries stay 0) and returns that integer; the sub-block scale
// of the element is chosen at the first use and kept.  D(b) is the float the block's integer sum is scaled by.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "maya/qwen/quant/dot.hpp"
#include "maya/qwen/quant/fp16.hpp"

enum PT { PQ8_0, PQ4_K, PQ5_K, PQ6_K, PIQ4_XS, PIQ3_XXS, PQ5_1 };

struct ProbeType {
    std::string name;
    PT pt;
    maya::qwen::quant::Type type;
    int elems, wbytes, abytes;
};

inline void put_half(uint8_t* p, uint16_t h) { p[0] = h & 255; p[1] = h >> 8; }
inline uint16_t get_half(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline uint16_t rand_half(std::mt19937_64& rng, int lo = -6, int hi = 2) {
    const float m = 0.5f + (float)(rng() % 1000) / 1000.0f;
    return maya::qwen::quant::fp32_to_fp16(std::ldexp(m, lo + (int)(rng() % (unsigned)(hi - lo + 1))) * ((rng() & 1) ? 1.f : -1.f));
}

inline const std::vector<std::vector<int>>& iq3xxs_grid() {
    static std::vector<std::vector<int>> g;
    if (g.empty()) {
        const char* dir = std::getenv("MAYA_FORMAT_TABLES");
        const std::string path = std::string(dir ? dir : "terminal/tools/format_tables") + "/iq3xxs_grid.txt";
        std::ifstream f(path);
        std::string ln;
        while (std::getline(f, ln)) {
            if (ln.empty() || ln[0] == '#') continue;
            std::istringstream ss(ln.substr(ln.find(':') + 1));
            std::vector<int> r;
            int v;
            while (ss >> v) r.push_back(v);
            g.push_back(r);
        }
        // a missing or short table used to come back empty and the probes then indexed it out of range (a segfault after seconds of work on a tree that holds only engine/, where
        // terminal/tools/format_tables is not): say what is missing and stop
        if (g.size() != 256) {
            std::fprintf(stderr, "probe_blocks: %s has %zu rows, 256 expected; set MAYA_FORMAT_TABLES to terminal/tools/format_tables of the full source tree\n", path.c_str(), g.size());
            std::exit(2);
        }
    }
    return g;
}
inline int ksign(int v7, int j) { int p = 0; for (int b = 0; b < 7; ++b) p ^= (v7 >> b) & 1; return ((v7 | (p << 7)) >> j) & 1; }
static const int kKV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

struct ProbeRow {
    const ProbeType& t;
    int nb;
    std::vector<uint8_t> w, a;
    std::vector<int> sub_scale;   // per block x 16: chosen sub-block scale, 0 = unset
    ProbeRow(const ProbeType& ty, int n) : t(ty), nb(n), w((size_t)n * ty.wbytes, 0), a((size_t)n * ty.abytes, 0), sub_scale((size_t)n * 16, 0) {}
    uint8_t* wb(int b) { return &w[(size_t)b * t.wbytes]; }
    uint8_t* ab(int b) { return &a[(size_t)b * t.abytes]; }
    bool is_k() const { return t.pt != PQ8_0 && t.pt != PQ5_1; }
    bool zero_bsums = false;   // keep the bsums field at 0 (the kernel reads it separately from qs): isolates the products from the bias / min terms
    float act_d(int b) {
        if (!is_k()) return maya::qwen::quant::fp16_to_fp32(get_half(ab(b)));
        float f;
        std::memcpy(&f, ab(b), 4);
        return f;
    }
    void randomize_scales(std::mt19937_64& rng) {
        for (int b = 0; b < nb; ++b) {
            put_half(wb(b), rand_half(rng));                       // weight d is the first half of every block type used here, Q6_K's is at 208
            if (t.pt == PQ6_K) { put_half(wb(b), 0); put_half(wb(b) + 208, rand_half(rng)); }
            if (!is_k()) put_half(ab(b), rand_half(rng));
            else {
                const float d = std::ldexp(0.5f + (float)(rng() % 1000) / 1000.0f, (int)(rng() % 7) - 9) * ((rng() & 1) ? 1.f : -1.f);
                std::memcpy(ab(b), &d, 4);
            }
        }
    }
    float wd(int b) { return maya::qwen::quant::fp16_to_fp32(get_half(t.pt == PQ6_K ? wb(b) + 208 : wb(b))); }
    float D(int b) {
        float d = wd(b) * act_d(b);
        if (t.pt == PIQ3_XXS) d = d * 0.25f;   // the 0.25 is a power of two: exact wherever it is applied
        return d;
    }
    void set_act(int b, int i, int8_t v) {
        uint8_t* p = ab(b);
        if (!is_k()) { p[(t.pt == PQ5_1 ? 4 : 2) + i] = (uint8_t)v; return; }
        p[4 + i] = (uint8_t)v;
        int16_t s = 0;
        for (int k = 0; k < 16; ++k) s = (int16_t)(s + (int8_t)p[4 + (i / 16) * 16 + k]);
        if (!zero_bsums) std::memcpy(p + 260 + 2 * (i / 16), &s, 2);
    }
    // 6-bit scale / min packing of Q4_K / Q5_K
    void set_sc6(uint8_t* s12, int j, int v, bool is_min) {
        if (j < 4) {
            uint8_t& b = s12[is_min ? j + 4 : j];
            b = (uint8_t)((b & 0xC0) | (v & 63));
        } else {
            uint8_t& lo = s12[j + 4];
            lo = is_min ? (uint8_t)((lo & 0x0F) | ((v & 15) << 4)) : (uint8_t)((lo & 0xF0) | (v & 15));
            uint8_t& hi = s12[is_min ? j : j - 4];
            hi = (uint8_t)((hi & 0x3F) | (((v >> 4) & 3) << 6));
        }
    }
    int pick_scale(int b, int sub, std::mt19937_64& rng, int lo, int hi) {
        int& s = sub_scale[(size_t)b * 16 + sub];
        if (!s) {
            do { s = lo + (int)(rng() % (unsigned)(hi - lo + 1)); } while (s == 0);
        }
        return s;
    }
    int set_product(int b, int i, std::mt19937_64& rng) {
        uint8_t* q = wb(b);
        int8_t av = (int8_t)((int)(rng() % 255) - 127);
        if (av == 0) av = 5;
        switch (t.pt) {
            case PQ8_0: {
                int8_t x = (int8_t)((int)(rng() % 255) - 127);
                if (x == 0) x = 3;
                q[2 + i] = (uint8_t)x;
                set_act(b, i, av);
                return (int)x * (int)av;
            }
            case PQ5_1: {
                const int j = i % 16;
                int q5 = 1 + (int)(rng() % 31);
                uint8_t& byte = q[8 + j];
                byte = (i >= 16) ? (uint8_t)((byte & 0x0F) | ((q5 & 15) << 4)) : (uint8_t)((byte & 0xF0) | (q5 & 15));
                uint32_t qh = (uint32_t)(q[4] | (q[5] << 8) | (q[6] << 16) | ((uint32_t)q[7] << 24));
                qh = (qh & ~(1u << i)) | ((uint32_t)((q5 >> 4) & 1) << i);
                q[4] = qh & 255; q[5] = (qh >> 8) & 255; q[6] = (qh >> 16) & 255; q[7] = qh >> 24;
                set_act(b, i, av);
                return q5 * (int)av;
            }
            case PQ4_K:
            case PQ5_K: {
                const int g = i / 64, h = (i / 32) % 2, l = i % 32, j = 2 * g + h;
                const int sc = pick_scale(b, j, rng, 1, 63);
                set_sc6(q + 4, j, sc, false);
                const int maxq = t.pt == PQ4_K ? 15 : 31;
                int nib = 1 + (int)(rng() % (unsigned)maxq);
                uint8_t* qs = q + (t.pt == PQ4_K ? 16 : 48);
                uint8_t& byte = qs[32 * g + l];
                const int low = nib & 15;
                byte = h ? (uint8_t)((byte & 0x0F) | (low << 4)) : (uint8_t)((byte & 0xF0) | low);
                if (t.pt == PQ5_K) {
                    uint8_t& qh = q[16 + l];
                    qh = (uint8_t)((qh & ~(1 << j)) | (((nib >> 4) & 1) << j));
                }
                set_act(b, i, av);
                return sc * nib * (int)av;
            }
            case PQ6_K: {
                const int n = i / 128, p = (i % 128) / 32, l = i % 32;
                const int s = 8 * n + 2 * p + l / 16;
                const int sc = pick_scale(b, s, rng, -100, 100);
                q[192 + s] = (uint8_t)(int8_t)sc;
                int qv = (int)(rng() % 63) - 31;
                if (qv == 0) qv = 7;
                const int qu = qv + 32;
                uint8_t& lo = q[64 * n + 32 * (p & 1) + l];
                lo = (p < 2) ? (uint8_t)((lo & 0xF0) | (qu & 15)) : (uint8_t)((lo & 0x0F) | ((qu & 15) << 4));
                uint8_t& hi = q[128 + 32 * n + l];
                hi = (uint8_t)((hi & ~(3 << (2 * p))) | (((qu >> 4) & 3) << (2 * p)));
                set_act(b, i, av);
                return zero_bsums ? sc * qu * (int)av : sc * qv * (int)av;   // with bsums 0 only the unsigned part is seen
            }
            case PIQ4_XS: {
                const int ib = i / 32, r = i % 32;
                const int j = r % 16;
                const int ls = pick_scale(b, ib, rng, 1, 63);
                uint16_t sh = (uint16_t)(q[2] | (q[3] << 8));
                sh = (uint16_t)((sh & ~(3 << (2 * ib))) | (((ls >> 4) & 3) << (2 * ib)));
                q[2] = sh & 255; q[3] = sh >> 8;
                uint8_t& sl = q[4 + ib / 2];
                sl = (ib & 1) ? (uint8_t)((sl & 0x0F) | ((ls & 15) << 4)) : (uint8_t)((sl & 0xF0) | (ls & 15));
                const int nib = 1 + (int)(rng() % 15);
                uint8_t& byte = q[8 + 16 * ib + j];
                byte = (r >= 16) ? (uint8_t)((byte & 0x0F) | (nib << 4)) : (uint8_t)((byte & 0xF0) | nib);
                set_act(b, i, av);
                return (ls - 32) * kKV[nib] * (int)av;
            }
            case PIQ3_XXS: {
                const auto& G = iq3xxs_grid();
                const int g = i / 32, l = (i % 32) / 8, pos = i % 8, half = pos / 4, j = pos % 4;
                const int ls = pick_scale(b, g, rng, 0, 15) ;   // 0 is excluded by pick_scale; 2*ls+1 is the factor
                // the sub-block "scale" here is s_g in 1..15
                uint32_t wg = (uint32_t)(q[66 + 4 * g] | (q[67 + 4 * g] << 8) | (q[68 + 4 * g] << 16) | (q[69 + 4 * g] << 24));
                wg = (wg & 0x0FFFFFFFu) | ((uint32_t)ls << 28);
                // sign index of run l: the first use picks it, later uses of the same run keep it
                int v = (int)((wg >> (7 * l)) & 127);
                if (v == 0) { v = 1 + (int)(rng() % 127); wg = (wg & ~(127u << (7 * l))) | ((uint32_t)v << (7 * l)); }
                q[66 + 4 * g] = wg & 255; q[67 + 4 * g] = (wg >> 8) & 255; q[68 + 4 * g] = (wg >> 16) & 255; q[69 + 4 * g] = wg >> 24;
                const int k = 8 * g + 2 * l + half;
                if (q[2 + k] == 0 && (half == 0 || true)) q[2 + k] = (uint8_t)(1 + (rng() % 255));
                const int gv = G[q[2 + k]][j];
                const int sign = ksign(v, half * 4 + j) ? -1 : 1;
                set_act(b, i, av);
                return (2 * ls + 1) * gv * sign * (int)av;
            }
        }
        return 0;
    }
    // Q6_K bias item: sub-block t gets a scale and a bsums entry v (qs stays 0): the kernel's contribution is -32 * scale * v
    int set_bias_q6(int b, int tsub, std::mt19937_64& rng) {
        const int sc = pick_scale(b, tsub, rng, -100, 100);
        wb(b)[192 + tsub] = (uint8_t)(int8_t)sc;
        int v = (int)(rng() % 4001) - 2000;
        if (v == 0) v = 17;
        const int16_t s = (int16_t)v;
        std::memcpy(ab(b) + 260 + 2 * tsub, &s, 2);
        return -32 * sc * v;
    }
    float finish(float x) { return x; }
    float finish_lane(float x) { return x; }
};

inline ProbeType* find_probe_type(const std::string& n) {
    static ProbeType types[] = {
        {"q8_0", PQ8_0, maya::qwen::quant::Type::Q8_0, 32, 34, 34},
        {"q4_K", PQ4_K, maya::qwen::quant::Type::Q4_K, 256, 144, 292},
        {"q5_K", PQ5_K, maya::qwen::quant::Type::Q5_K, 256, 176, 292},
        {"q6_K", PQ6_K, maya::qwen::quant::Type::Q6_K, 256, 210, 292},
        {"iq4_xs", PIQ4_XS, maya::qwen::quant::Type::IQ4_XS, 256, 136, 292},
        {"iq3_xxs", PIQ3_XXS, maya::qwen::quant::Type::IQ3_XXS, 256, 98, 292},
        {"q5_1", PQ5_1, maya::qwen::quant::Type::Q5_1, 32, 24, 36},
    };
    for (auto& t : types)
        if (t.name == n) return &t;
    return nullptr;
}
