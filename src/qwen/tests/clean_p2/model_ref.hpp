// model_ref.hpp - scalar models of the integer lane structure of the Avx2 K-quant dots, found by the probes (probe_lanes / probe_q6k / probe_tree).
// lane_ints(type, wblock, ablock, lane[8]) gives, for one 256-element block, the 8 integer lane sums the Avx2 kernels convert to float; the model of the
// float composition (fused multiply-add per block, then a fixed tree) is tested in model_scan.cpp.
#pragma once
#include <cstdint>
#include <cstring>
#include "probe_blocks.hpp"

inline int lane_of(int i) { return (i % 32) / 4; }

// returns false if the type is not modelled
inline bool lane_ints(PT pt, const uint8_t* w, const uint8_t* a, int lane[8]) {
    const int8_t* qa = (const int8_t*)(a + 4);
    const int16_t* bs = (const int16_t*)(a + 260);
    for (int l = 0; l < 8; ++l) lane[l] = 0;
    switch (pt) {
        case PQ6_K: {
            const uint8_t* ql = w;
            const uint8_t* qh = w + 128;
            const int8_t* sc = (const int8_t*)(w + 192);
            for (int i = 0; i < 256; ++i) {
                const int n = i / 128, p = (i % 128) / 32, l = i % 32;
                const int lo = (p < 2) ? (ql[64 * n + 32 * (p & 1) + l] & 15) : (ql[64 * n + 32 * (p & 1) + l] >> 4);
                const int hi = (qh[32 * n + l] >> (2 * p)) & 3;
                const int qu = lo | (hi << 4);
                const int s = 8 * n + 2 * p + l / 16;
                lane[lane_of(i)] += sc[s] * qu * qa[i];
            }
            for (int t = 0; t < 16; ++t) lane[t / 2] -= 32 * sc[t] * (int)bs[t];
            return true;
        }
        case PQ4_K:
        case PQ5_K: {
            const uint8_t* s12 = w + 4;
            const uint8_t* qh = w + 16;
            const uint8_t* qs = w + (pt == PQ4_K ? 16 : 48);
            int sc[8];
            for (int j = 0; j < 8; ++j) sc[j] = j < 4 ? (s12[j] & 63) : ((s12[j + 4] & 15) | ((s12[j - 4] >> 6) << 4));
            for (int i = 0; i < 256; ++i) {
                const int g = i / 64, h = (i / 32) % 2, l = i % 32, j = 2 * g + h;
                int q = h ? (qs[32 * g + l] >> 4) : (qs[32 * g + l] & 15);
                if (pt == PQ5_K) q |= ((qh[l] >> j) & 1) << 4;
                lane[lane_of(i)] += sc[j] * q * qa[i];
            }
            return true;
        }
        case PIQ4_XS: {
            const uint16_t sh = (uint16_t)(w[2] | (w[3] << 8));
            for (int i = 0; i < 256; ++i) {
                const int ib = i / 32, r = i % 32, j = r % 16;
                const int ls = ((w[4 + ib / 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                const uint8_t byte = w[8 + 16 * ib + j];
                const int nib = r >= 16 ? (byte >> 4) : (byte & 15);
                // weights are signed here: the kernel takes |kv| and moves the sign to the activation (wrap-around at -128 included)
                int sy = kKV[nib] < 0 ? -(int)qa[i] : (int)qa[i];
                sy = (int8_t)sy;
                const int ax = kKV[nib] < 0 ? -kKV[nib] : kKV[nib];
                lane[lane_of(i)] += (ls - 32) * ax * sy;
            }
            return true;
        }
        case PIQ3_XXS: {
            const auto& G = iq3xxs_grid();
            for (int i = 0; i < 256; ++i) {
                const int g = i / 32, l = (i % 32) / 8, pos = i % 8, half = pos / 4, j = pos % 4;
                const uint32_t wg = (uint32_t)(w[66 + 4 * g] | (w[67 + 4 * g] << 8) | (w[68 + 4 * g] << 16) | ((uint32_t)w[69 + 4 * g] << 24));
                const int v = (int)((wg >> (7 * l)) & 127), ls = (int)(wg >> 28);
                const int gv = G[w[2 + 8 * g + 2 * l + half]][j];
                const int sign = ksign(v, half * 4 + j) ? -1 : 1;
                const int sy = (int8_t)(sign < 0 ? -(int)qa[i] : (int)qa[i]);   // the sign moves to the activation; -128 wraps
                lane[lane_of(i)] += (2 * ls + 1) * gv * sy;
            }
            return true;
        }
        default: return false;
    }
}
