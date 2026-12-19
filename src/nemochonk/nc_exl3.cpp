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

uint16_t f32_to_f16(float f) {   // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    x &= 0x7FFFFFFFu;
    if (x >= 0x47800000u) { return (uint16_t) (sign | (x > 0x7F800000u ? 0x7E00u : 0x7C00u)); }
    if (x < 0x38800000u) {                        // below 2^-14: a subnormal half, or zero
        if (x < 0x33000000u) { return (uint16_t) sign; }
        const int      sh = 126 - (int) (x >> 23);    // 14 .. 24
        const uint32_t m = (x & 0x7FFFFFu) | 0x800000u;
        uint32_t       r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) { ++r; }
        return (uint16_t) (sign | r);
    }
    uint32_t       r = (((x >> 23) - 112u) << 10) | ((x & 0x7FFFFFu) >> 13);
    const uint32_t rem = x & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) { ++r; }
    return (uint16_t) (sign | r);
}

}  // namespace

bool exl3_rows_part(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, const int32_t * row_perm,
                    const int64_t * ranges, int n_ranges, exl3_part & out) {
    if (!nc_exl3_dims_ok(type, n_in, n_out)) { return false; }
    // loc[o]: the part's row of the blob's output o, -1: not in the part
    std::vector<int32_t> loc((size_t) n_out, -1), at((size_t) n_out, -1);   // at[engine row] = its number in the part
    int64_t n_rows = 0;
    for (int i = 0; i < n_ranges; ++i) {
        const int64_t r0 = ranges[2 * i], n = ranges[2 * i + 1];
        if (r0 < 0 || n < 0 || r0 + n > n_out) { return false; }
        for (int64_t r = r0; r < r0 + n; ++r) {
            if (at[(size_t) r] >= 0) { return false; }
            at[(size_t) r] = (int32_t) n_rows++;
        }
    }
    for (int64_t o = 0; o < n_out; ++o) { loc[(size_t) o] = at[(size_t) (row_perm ? row_perm[o] : o)]; }
    if (n_rows <= 0 || (n_rows % 128) != 0) { return false; }
    std::vector<int64_t> blocks;
    for (int64_t b = 0; b < n_out / 128; ++b) {
        int in = 0;
        for (int c = 0; c < 128; ++c) { in += loc[(size_t) (b * 128 + c)] >= 0 ? 1 : 0; }
        if (in != 0 && in != 128) { return false; }
        if (in) { blocks.push_back(b); }
    }
    const int k2 = nc_exl3_k2(type);
    out.type = nc_exl3_type(k2, n_in, n_rows);
    out.n_in = n_in;
    out.n_out = n_rows;
    if (nc_exl3_hdr_for(n_in, n_rows) > 63) { return false; }
    out.blob.assign((size_t) (nc_exl3_row_bytes(out.type, n_in) * (uint64_t) n_rows), 0);
    out.row_perm.assign((size_t) n_rows, 0);
    const size_t    tb = (size_t) (16 * k2);                                  // a tile
    const uint8_t * svh = blob + nc_exl3_svh_off(type, n_in, n_out);
    uint8_t *       svh_o = out.blob.data() + nc_exl3_svh_off(out.type, n_in, n_rows);
    bool            in_order = true;
    for (size_t j = 0; j < blocks.size(); ++j) {
        const int64_t b = blocks[j];
        for (int64_t it = 0; it < n_in / 16; ++it) {
            std::memcpy(out.blob.data() + ((size_t) it * (size_t) (n_rows / 16) + j * 8) * tb,
                        nc_exl3_tile(blob, k2, n_out, it, b * 8), 8 * tb);
        }
        std::memcpy(svh_o + j * 256, svh + (size_t) b * 256, 256);
        for (int c = 0; c < 128; ++c) {
            const int32_t r = loc[(size_t) (b * 128 + c)];
            out.row_perm[j * 128 + (size_t) c] = r;
            in_order = in_order && r == (int32_t) (j * 128 + (size_t) c);
        }
    }
    std::memcpy(out.blob.data() + nc_exl3_suh_off(out.type, n_in, n_rows), blob + nc_exl3_suh_off(type, n_in, n_out),
                (size_t) (2 * n_in));
    if (in_order) { out.row_perm.clear(); }
    return true;
}

bool exl3_cols_part(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t col0, int64_t n_cols,
                    exl3_part & out) {
    if (!nc_exl3_dims_ok(type, n_in, n_out) || col0 < 0 || n_cols <= 0 || col0 + n_cols > n_in ||
        (col0 % 128) != 0 || (n_cols % 128) != 0 || nc_exl3_hdr_for(n_cols, n_out) > 63) {
        return false;
    }
    const int k2 = nc_exl3_k2(type);
    out.type = nc_exl3_type(k2, n_cols, n_out);
    out.n_in = n_cols;
    out.n_out = n_out;
    out.row_perm.clear();
    out.blob.assign((size_t) (nc_exl3_row_bytes(out.type, n_cols) * (uint64_t) n_out), 0);
    // (the trellis is input tile row by input tile row: the part's rows are one run of it)
    std::memcpy(out.blob.data(), nc_exl3_tile(blob, k2, n_out, col0 / 16, 0),
                (size_t) nc_exl3_trellis_bytes(out.type, n_cols, n_out));
    std::memcpy(out.blob.data() + nc_exl3_svh_off(out.type, n_cols, n_out), blob + nc_exl3_svh_off(type, n_in, n_out),
                (size_t) (2 * n_out));
    std::memcpy(out.blob.data() + nc_exl3_suh_off(out.type, n_cols, n_out),
                blob + nc_exl3_suh_off(type, n_in, n_out) + 2 * col0, (size_t) (2 * n_cols));
    return true;
}

void exl3_q8_0_row(const float * row, int64_t n_in, uint8_t * dst) {
    for (int64_t b = 0; b < n_in / 32; ++b) {
        const float * x = row + b * 32;
        float         amax = 0.0f;
        for (int j = 0; j < 32; ++j) { amax = std::fabs(x[j]) > amax ? std::fabs(x[j]) : amax; }
        const uint16_t h = f32_to_f16(amax / 127.0f);
        const float    d = f16_to_f32(h);
        const float    inv = d > 0.0f ? 1.0f / d : 0.0f;
        uint8_t *      o = dst + b * 34;
        std::memcpy(o, &h, 2);
        for (int j = 0; j < 32; ++j) {
            float q = std::nearbyint(x[j] * inv);
            q = q < -127.0f ? -127.0f : (q > 127.0f ? 127.0f : q);
            o[2 + j] = (uint8_t) (int8_t) q;
        }
    }
}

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

void exl3_block_out_n(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * svh,
                      const float * xh, int64_t T, float * scratch, float * y, int64_t ys) {
    if (T == 1) {
        exl3_block_out(blob, type, n_in, n_out, o0, svh, xh, scratch, y);
        return;
    }
    std::vector<float> z((size_t) (T * 128));
    for (int c = 0; c < 128; ++c) {
        exl3_inner_col(blob, type, n_in, n_out, o0 + c, scratch);
        for (int64_t t = 0; t < T; ++t) {
            const float * x = xh + t * n_in;
            float         acc = 0.0f;
            for (int64_t i = 0; i < n_in; ++i) { acc += scratch[i] * x[i]; }
            z[(size_t) (t * 128 + c)] = acc;
        }
    }
    for (int64_t t = 0; t < T; ++t) {
        float * zt = z.data() + t * 128;
        exl3_had128(zt);
        for (int c = 0; c < 128; ++c) { y[t * ys + c] = zt[c] * svh[o0 + c]; }
    }
}

void exl3_block_rows(const uint8_t * blob, uint32_t type, int64_t n_in, int64_t n_out, int64_t o0, const float * suh,
                     const float * svh, float * scratch, float * rows) {
    const int k2 = nc_exl3_k2(type), K = k2 >> 1;
    float *   m = scratch;   // [n_in][128]: Wi[i][o0 + c]
    for (int64_t it = 0; it < (n_in >> 4); ++it) {
        for (int jt = 0; jt < 8; ++jt) {
            uint32_t w[64];
            std::memcpy(w, nc_exl3_tile(blob, k2, n_out, it, (o0 >> 4) + jt), (size_t) (16 * k2));
            for (int r = 0; r < 16; ++r) {
                float * d = m + (it * 16 + r) * 128 + jt * 16;
                for (int c = 0; c < 16; ++c) { d[c] = nc_exl3_value(nc_exl3_state(w, K, nc_exl3_step(r, c))); }
            }
        }
    }
    // the rotation of the outputs (along c), then of the inputs (along i, block by block)
    for (int64_t i = 0; i < n_in; ++i) { exl3_had128(m + i * 128); }
    const float s = 0.08838834764831845f;   // 1 / sqrt(128)
    for (int64_t b = 0; b < n_in; b += 128) {
        float * mb = m + b * 128;
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += h << 1) {
                for (int j = i; j < i + h; ++j) {
                    float * pa = mb + (size_t) j * 128, * pb = mb + (size_t) (j + h) * 128;
                    for (int c = 0; c < 128; ++c) {
                        const float a = pa[c], q = pb[c];
                        pa[c] = a + q;
                        pb[c] = a - q;
                    }
                }
            }
        }
        for (int j = 0; j < 128; ++j) {
            const float su = suh[b + j];
            const float * src = mb + (size_t) j * 128;
            for (int c = 0; c < 128; ++c) {
                rows[(size_t) c * (size_t) n_in + (size_t) (b + j)] = src[c] * s * su * svh[o0 + c];
            }
        }
    }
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
