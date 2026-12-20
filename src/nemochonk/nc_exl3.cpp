// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// The scalar reference for EXL3 routed experts (nc_exl3.h): what the CPU backend runs and what the GPU kernels are
// checked against.

#include "nc_exl3.h"

#include <cmath>
#include <cstring>
#include <vector>

namespace nc {

namespace {

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h >> 15) << 31;
    uint32_t       e = (h >> 10) & 0x1Fu;
    uint32_t       m = h & 0x3FFu;
    uint32_t       u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3FFu;
            u = s | ((uint32_t) (113 - sh) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

}  // namespace

void exl3_had128(float * v) {
    for (int h = 1; h < 128; h <<= 1) {
        for (int i = 0; i < 128; i += h << 1) {
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    const float s = 0.08838834764831845f;   // 1 / sqrt(128)
    for (int i = 0; i < 128; ++i) { v[i] *= s; }
}

void exl3_inner_col(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o, float * dst) {
    const int     k2 = nc_exl3_k2(type), K = k2 >> 1;
    const int64_t jt = o >> 4;
    const int     c  = (int) (o & 15);
    for (int64_t it = 0; it < (n_in >> 4); ++it) {
        const uint8_t * tp = (const uint8_t *) nc_exl3_tile(blob, k2, n_out, it, jt);
        uint32_t        w[64];
        std::memcpy(w, tp, (size_t) (16 * k2));
        for (int r = 0; r < 16; ++r) {
            dst[it * 16 + r] = nc_exl3_value(nc_exl3_state(w, K, nc_exl3_step(r, c)));
        }
    }
}

void exl3_scales(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, float * suh, float * svh) {
    const uint8_t * pv = blob + nc_exl3_svh_off(type, n_in, n_out);
    const uint8_t * pu = blob + nc_exl3_suh_off(type, n_in, n_out);
    for (int64_t i = 0; i < n_out; ++i) {
        uint16_t h;
        std::memcpy(&h, pv + 2 * i, 2);
        svh[i] = f16_to_f32(h);
    }
    for (int64_t i = 0; i < n_in; ++i) {
        uint16_t h;
        std::memcpy(&h, pu + 2 * i, 2);
        suh[i] = f16_to_f32(h);
    }
}

void exl3_prep_x(const float * suh, const float * x, int64_t n_in, float * xh) {
    for (int64_t i = 0; i < n_in; ++i) { xh[i] = x[i] * suh[i]; }
    for (int64_t b = 0; b < n_in; b += 128) { exl3_had128(xh + b); }
}

void exl3_block_out(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * svh,
                    const float * xh, float * scratch, float * y) {
    float z[128];
    for (int c = 0; c < 128; ++c) {
        exl3_inner_col(blob, type, n_in, n_out, o0 + c, scratch);
        // the value is bytesum * C1 + C0: keep the plain sum order of the GPU kernels (one accumulator a column)
        float acc = 0.0f;
        for (int64_t i = 0; i < n_in; ++i) { acc += scratch[i] * xh[i]; }
        z[c] = acc;
    }
    exl3_had128(z);
    for (int c = 0; c < 128; ++c) { y[c] = z[c] * svh[o0 + c]; }
}

void exl3_matmul_ref(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, const float * x, int64_t xs,
                     int64_t T, float * y, int64_t ys) {
    std::vector<float> suh((size_t) n_in), svh((size_t) n_out), xh((size_t) n_in), scratch((size_t) n_in);
    exl3_scales(blob, type, n_in, n_out, suh.data(), svh.data());
    for (int64_t t = 0; t < T; ++t) {
        exl3_prep_x(suh.data(), x + t * xs, n_in, xh.data());
        for (int64_t o0 = 0; o0 < n_out; o0 += 128) {
            exl3_block_out(blob, type, n_in, n_out, o0, svh.data(), xh.data(), scratch.data(), y + t * ys + o0);
        }
    }
}

}  // namespace nc
