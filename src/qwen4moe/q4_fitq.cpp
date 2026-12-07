// Project Maya - qwen4moe
//
// q4_fitq.cpp - FITQ weights on the CPU: see q4_fitq.h and docs/qwen4moe/FITQ.md.
//
// The code tables and the ring decode follow FITQ's reference decoder (FORMAT.md 6.6, Copyright 2026 Morrowmake,
// Apache-2.0); the window read is a faster form of its stream_bit / window for streams of whole u32 words, with the
// reference's bit-by-bit form for the others.

#include "q4_fitq.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace q4 {

namespace {

// FORMAT.md 6.1-6.3 (the reference's CODE_TYPES)
const fitq_code k_codes[] = {
    {"t2", 4, 32, 8, 16, 32347, 0, 0, 0, 0, 0},
    {"t2p5", 5, 32, 10, 20, 32347, 0, 0, 0, 0, 0},
    {"t3", 6, 32, 12, 24, 32347, 0, 0, 0, 0, 0},
    {"t3p5", 7, 24, 14, 28, 5376, 6, 2, 1, 1, 4},
    {"t4", 8, 32, 16, 32, 7296, 8, 2, 0, 1, 4},
    {"t5", 10, 32, 20, 40, 29312, 8, 3, 0, 4, 7},
    {"t6", 12, 32, 24, 48, 28800, 8, 4, 0, 4, 3},
};

const uint32_t k_syav[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
const uint32_t k_k0[4]   = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
const uint32_t k_k1[4]   = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

// The L-bit window ending just before stream bit e of a circular stream of B bits (oldest bit most significant).
uint32_t window_bits(const uint32_t * w, int64_t B, int64_t e, int L) {
    int64_t start = (e - L) % B;
    if (start < 0) {
        start += B;
    }
    if ((B & 31) == 0) {  // whole words: two consecutive words of the circular word sequence hold the window
        const int64_t  nw = B >> 5;
        const int64_t  wi = start >> 5;
        const int      off = (int) (start & 31);
        const uint64_t v  = ((uint64_t) w[wi] << 32) | (uint64_t) w[(wi + 1) % nw];
        return (uint32_t) ((v >> (64 - off - L)) & ((L == 32) ? 0xFFFFFFFFull : ((1ull << L) - 1)));
    }
    uint32_t s = 0;  // the reference's bit-by-bit window
    for (int i = 0; i < L; ++i) {
        int64_t x = (start + i) % B;
        s = (s << 1) | ((w[x >> 5] >> (31 - (x & 31))) & 1u);
    }
    return s;
}

uint32_t fine_word(const uint32_t * wf, int t, int f_bits) {
    if (f_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (f_bits == 3) {
        const int g = t >> 3, s = t & 7;
        const uint32_t u0 = wf[3 * g], u1 = wf[3 * g + 1], u2 = wf[3 * g + 2];
        switch (s) {
            case 0: return u0 & 0x07070707u;
            case 1: return (u0 >> 3) & 0x07070707u;
            case 2: return u1 & 0x07070707u;
            case 3: return (u1 >> 3) & 0x07070707u;
            case 4: return u2 & 0x07070707u;
            case 5: return (u2 >> 3) & 0x07070707u;
            case 6: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
        }
    }
    if (f_bits == 4) {
        const uint32_t u = wf[t >> 1];
        return (t & 1) ? ((u >> 4) & 0x0F0F0F0Fu) : (u & 0x0F0F0F0Fu);
    }
    return 0u;
}

float h2f(uint16_t h) {  // FP16 bits to FP32, exact (the reference's f16_to_f32)
    uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31u, m = h & 1023u, f;
    if (e == 31) {
        f = s | 0x7F800000u | (m << 13);
    } else if (e) {
        f = s | ((e + 112) << 23) | (m << 13);
    } else if (!m) {
        f = s;
    } else {
        e = 113;
        while (!(m & 1024u)) {
            m <<= 1;
            e--;
        }
        f = s | (e << 23) | ((m & 1023u) << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

inline bool sign_set(const uint32_t * s, int64_t i) { return ((s[i >> 5] >> (i & 31)) & 1u) != 0; }

// The view rows of slice m as contiguous runs: view rows [v0, v0 + n) are stored rows [s0, s0 + n).
struct run {
    int64_t v0, s0, n;
};
std::vector<run> runs_of(const fitq_side & s, const fitq_mat & m) {
    std::vector<run> r;
    if (s.rows_map.empty()) {
        r.push_back({0, 0, m.N});
        return r;
    }
    for (size_t b = 0; b < s.rows_map.size(); ++b) {
        r.push_back({(int64_t) b * s.out_block, (int64_t) s.rows_map[b] * s.out_block, s.out_block});
    }
    return r;
}

// The rotated input of slice m: x gathered by in_perm, the signs, the Hadamard blocks; xr [T][K].
void rotate_input(const fitq_side & s, const fitq_mat & m, const float * x, int64_t xs, int64_t T, float * xr) {
    const int64_t K = m.K;
    for (int64_t t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        float *       o  = xr + t * K;
        for (int64_t i = 0; i < K; ++i) {
            float v = s.in_perm.empty() ? xt[i] : xt[s.in_perm[(size_t) i]];
            if (m.in_signs != nullptr && sign_set(m.in_signs, i)) {
                v = -v;
            }
            o[i] = v;
        }
        if (m.rot_in > 1) {
            fitq_had(o, K, m.rot_in);
        }
    }
}

// The stored rows [s0, s0 + 16) of m against xr: acc[t * 16 + r] = sum_i W~[s0 + r][i] xr[t][i] (row scale applied).
void band_product(const fitq_mat & m, int64_t s0, const float * xr, int64_t T, float * acc) {
    const int64_t K = m.K;
    std::fill(acc, acc + T * 16, 0.0f);
    if (m.code < 0) {  // plain8: (u - 128) * s_row
        for (int64_t r = 0; r < 16; ++r) {
            const uint8_t * u = m.u8 + (s0 + r) * K;
            for (int64_t t = 0; t < T; ++t) {
                const float * xt = xr + t * K;
                float         a  = 0.0f;
                for (int64_t i = 0; i < K; ++i) {
                    a += (float) ((int) u[i] - 128) * xt[i];
                }
                acc[t * 16 + r] = a;
            }
        }
        for (int64_t r = 0; r < 16; ++r) {
            const float sc = h2f(m.s_row[s0 + r]);
            for (int64_t t = 0; t < T; ++t) {
                acc[t * 16 + r] *= sc;
            }
        }
        return;
    }
    const fitq_code & c      = k_codes[m.code];
    const float       centre = (float) c.centre256 / 256.0f;
    const int64_t     tiles  = K / 16;
    const uint32_t *  band   = m.streams + (s0 / 16) * tiles * c.W;
    uint8_t           q[256];
    float             wv[256];
    for (int64_t j = 0; j < tiles; ++j) {
        fitq_decode_ring(c, band + j * c.W, 256, q);
        for (int p = 0; p < 256; ++p) {
            wv[p] = (float) q[p] - centre;  // exact: centre has at most 8 fraction bits
        }
        for (int64_t t = 0; t < T; ++t) {
            const float * xt = xr + t * K + j * 16;
            for (int r = 0; r < 16; ++r) {
                const float * wr = wv + r * 16;
                float         a  = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    a += wr[i] * xt[i];
                }
                acc[t * 16 + r] += a;
            }
        }
    }
    for (int r = 0; r < 16; ++r) {
        const float sc = m.unit * h2f(m.s_row[s0 + r]);
        for (int64_t t = 0; t < T; ++t) {
            acc[t * 16 + r] *= sc;
        }
    }
}

const fitq_mat & mat_of(const gguf_tensor & w, int64_t slice) {
    if (w.fq == nullptr || slice < 0 || slice >= (int64_t) w.fq->mats.size()) {
        throw error("tensor " + w.name + ": not a FITQ matrix, or no slice " + std::to_string(slice));
    }
    return w.fq->mats[(size_t) slice];
}

}  // namespace

const fitq_code * fitq_codes() { return k_codes; }
int               fitq_code_count() { return (int) (sizeof k_codes / sizeof k_codes[0]); }
int               fitq_code_index(const std::string & name) {
    for (int i = 0; i < fitq_code_count(); ++i) {
        if (name == k_codes[i].name) {
            return i;
        }
    }
    return -1;
}

int64_t fitq_side::view_rows() const {
    if (!rows_map.empty()) {
        return (int64_t) rows_map.size() * out_block;
    }
    return mats.empty() ? 0 : mats[0].N;
}

void fitq_decode_ring(const fitq_code & c, const uint32_t * w, int nvals, uint8_t * q) {
    const int n_steps = nvals / 4;
    if (c.kS_c == 8 && c.L == 32 && !c.q2 && (nvals == 256 || nvals == 128)) {
        const int        ng   = nvals >> 4;
        const int        gmsk = ng - 1;
        const uint32_t * wf   = w + ng;
        if (c.f_bits == 2 && c.sc == 1 && c.delta == 4) {  // t4 (code 4): zero-division shift/mask path
            for (int g = 0; g < ng; ++g) {
                const uint32_t wp    = w[(g - 1) & gmsk];
                const uint32_t wc    = w[g];
                const uint32_t fw    = wf[g];
                const uint32_t xs[4] = {
                    (wp << 8) | (wc >> 24),
                    (wp << 16) | (wc >> 16),
                    (wp << 24) | (wc >> 8),
                    wc,
                };
                for (int s = 0; s < 4; ++s) {
                    const uint32_t x  = xs[s];
                    const uint32_t A  = x * k_k0[s];
                    const uint32_t cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((x * k_k1[s]) & 0x0F0F0F0Fu);
                    const uint32_t f  = (fw >> (2 * s)) & 0x03030303u;
                    const uint32_t r  = cv + (f << 2);
                    const int      o  = (g << 4) + (s << 2);
                    q[o + 0] = (uint8_t) r;
                    q[o + 1] = (uint8_t) (r >> 8);
                    q[o + 2] = (uint8_t) (r >> 16);
                    q[o + 3] = (uint8_t) (r >> 24);
                }
            }
            return;
        }
    }
    if (c.kS_c != 0) {
        const int64_t    B_c = (int64_t) n_steps * c.kS_c;
        const int64_t    W_c = (B_c + 31) / 32;
        const uint32_t * wf  = w + W_c;
        for (int t = 0; t < n_steps; ++t) {
            const uint32_t x = window_bits(w, B_c, (int64_t) (t + 1) * c.kS_c, c.L);
            const uint32_t A = x * k_k0[t & 3];
            uint32_t       cv = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
            if (!c.q2) {
                cv += (x * k_k1[t & 3]) & 0x0F0F0F0Fu;
            }
            const uint32_t r = c.sc * cv + c.delta * fine_word(wf, t, c.f_bits);
            q[4 * t + 0] = (uint8_t) r;
            q[4 * t + 1] = (uint8_t) (r >> 8);
            q[4 * t + 2] = (uint8_t) (r >> 16);
            q[4 * t + 3] = (uint8_t) (r >> 24);
        }
        return;
    }
    const int64_t B = (int64_t) n_steps * c.kS;
    for (int t = 0; t < n_steps; ++t) {
        const uint32_t r1 = window_bits(w, B, (int64_t) (t + 1) * c.kS, c.L) * k_syav[t & 3];
        const uint32_t r  = (r1 & 0x87878787u) * 0x11u + r1;
        q[4 * t + 0] = (uint8_t) r;
        q[4 * t + 1] = (uint8_t) (r >> 8);
        q[4 * t + 2] = (uint8_t) (r >> 16);
        q[4 * t + 3] = (uint8_t) (r >> 24);
    }
}

void fitq_had(float * x, int64_t n, int64_t b) {
    if (b <= 1) {
        return;
    }
    const float scale = 1.0f / std::sqrt((float) b);
    for (int64_t k = 0; k < n; k += b) {
        float * v = x + k;
        for (int64_t h = 1; h < b; h <<= 1) {
            for (int64_t i = 0; i < b; i += 2 * h) {
                for (int64_t j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j]     = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int64_t i = 0; i < b; ++i) {
            v[i] *= scale;
        }
    }
}

void fitq_matmul_parts(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y,
                       int64_t ys,
                       const std::function<void(int64_t, const std::function<void(int64_t, int64_t)> &)> & par) {
    if (T <= 0) {
        return;
    }
    const fitq_side & s = *w.fq;
    const fitq_mat &  m = mat_of(w, slice);
    const int64_t     V = s.view_rows();
    std::vector<float> xr((size_t) (T * m.K));
    rotate_input(s, m, x, xs, T, xr.data());

    // the 16-row bands of the view, each a stored band
    const std::vector<run> runs = runs_of(s, m);
    std::vector<std::pair<int64_t, int64_t>> bands;  // (view row, stored row)
    for (const run & r : runs) {
        for (int64_t i = 0; i < r.n; i += 16) {
            bands.push_back({r.v0 + i, r.s0 + i});
        }
    }
    std::vector<float> yt((size_t) (V * T));  // [view row][T]
    par((int64_t) bands.size(), [&](int64_t a, int64_t b) {
        std::vector<float> acc((size_t) (T * 16));
        for (int64_t k = a; k < b; ++k) {
            band_product(m, bands[(size_t) k].second, xr.data(), T, acc.data());
            for (int r = 0; r < 16; ++r) {
                for (int64_t t = 0; t < T; ++t) {
                    yt[(size_t) ((bands[(size_t) k].first + r) * T + t)] = acc[(size_t) (t * 16 + r)];
                }
            }
        }
    });

    // the output side: had over each rotation block (view blocks are whole stored blocks), then the stored signs
    std::vector<float> blk((size_t) std::max<int64_t>(m.rot_out, 1));
    for (const run & r : runs) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t o0 = 0; o0 < r.n; o0 += m.rot_out) {
                const int64_t bn = std::min<int64_t>(m.rot_out, r.n - o0);
                for (int64_t i = 0; i < bn; ++i) {
                    blk[(size_t) i] = yt[(size_t) ((r.v0 + o0 + i) * T + t)];
                }
                if (m.rot_out > 1) {
                    fitq_had(blk.data(), bn, m.rot_out);
                }
                for (int64_t i = 0; i < bn; ++i) {
                    float v = blk[(size_t) i];
                    if (m.out_signs != nullptr && sign_set(m.out_signs, r.s0 + o0 + i)) {
                        v = -v;
                    }
                    y[t * ys + r.v0 + o0 + i] = v;
                }
            }
        }
    }
}

void fitq_matmul(const gguf_tensor & w, int64_t slice, const float * x, int64_t xs, int64_t T, float * y, int64_t ys) {
    fitq_matmul_parts(w, slice, x, xs, T, y, ys,
                      [](int64_t n, const std::function<void(int64_t, int64_t)> & fn) { fn(0, n); });
}

void fitq_dequantize(const gguf_tensor & w, int64_t slice, float * out) {
    // the view applied to the unit vectors of the view's inputs: column i of W is W e_i
    const fitq_mat & m = mat_of(w, slice);
    const int64_t    K = m.K;
    const int64_t    V = w.fq->view_rows();
    std::vector<float> eye((size_t) K * (size_t) K, 0.0f), cols((size_t) K * (size_t) V);
    for (int64_t i = 0; i < K; ++i) {
        eye[(size_t) (i * K + i)] = 1.0f;
    }
    fitq_matmul(w, slice, eye.data(), K, K, cols.data(), V);  // cols[i][o] = W[o][i]
    for (int64_t o = 0; o < V; ++o) {
        for (int64_t i = 0; i < K; ++i) {
            out[o * K + i] = cols[(size_t) (i * V + o)];
        }
    }
}

void fitq_table_row(const gguf_tensor & t, uint64_t row, float * out) {
    if (t.fq == nullptr) {
        throw error("tensor " + t.name + ": not a FITQ table");
    }
    const fitq_side & s = *t.fq;
    uint64_t          r = row;
    for (const fitq_shard & sh : s.shards) {
        if (r < (uint64_t) sh.rows) {
            const float sc = h2f(sh.scale[r]);
            if (sh.code < 0) {  // int8row: scale * (u - 128)
                const uint8_t * u = sh.data + r * (uint64_t) sh.stride;
                for (int64_t i = 0; i < s.dim; ++i) {
                    out[i] = sc * (float) ((int) u[i] - 128);
                }
                return;
            }
            // packedrow (FORMAT.md 5.6): full pieces of 256 values, then a tail ring; value ((q - c) * unit) * scale
            const fitq_code & c      = k_codes[sh.code];
            const float       centre = (float) c.centre256 / 256.0f;
            const uint32_t *  w      = (const uint32_t *) sh.data + r * (uint64_t) sh.stride;
            if (sh.code == 4 && (s.dim & 127) == 0) {
                const float us   = sh.unit * sc;
                const float bias = -centre * us;
                int64_t     i    = 0;
                for (; i + 256 <= s.dim; i += 256, w += 32) {
                    const uint32_t * wf = w + 16;
                    for (int g = 0; g < 16; ++g) {
                        const uint32_t wp    = w[(g - 1) & 15];
                        const uint32_t wc    = w[g];
                        const uint32_t fw    = wf[g];
                        const uint32_t xs[4] = {
                            (wp << 8) | (wc >> 24),
                            (wp << 16) | (wc >> 16),
                            (wp << 24) | (wc >> 8),
                            wc,
                        };
                        for (int st = 0; st < 4; ++st) {
                            const uint32_t x  = xs[st];
                            const uint32_t A  = x * k_k0[st];
                            const uint32_t cv =
                                (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((x * k_k1[st]) & 0x0F0F0F0Fu);
                            const uint32_t f  = (fw >> (2 * st)) & 0x03030303u;
                            const uint32_t rv = cv + (f << 2);
                            float *        o  = out + i + (g << 4) + (st << 2);
                            o[0] = (float) (rv & 0xFFu) * us + bias;
                            o[1] = (float) ((rv >> 8) & 0xFFu) * us + bias;
                            o[2] = (float) ((rv >> 16) & 0xFFu) * us + bias;
                            o[3] = (float) (rv >> 24) * us + bias;
                        }
                    }
                }
                if (i + 128 == s.dim) {
                    const uint32_t * wf = w + 8;
                    for (int g = 0; g < 8; ++g) {
                        const uint32_t wp    = w[(g - 1) & 7];
                        const uint32_t wc    = w[g];
                        const uint32_t fw    = wf[g];
                        const uint32_t xs[4] = {
                            (wp << 8) | (wc >> 24),
                            (wp << 16) | (wc >> 16),
                            (wp << 24) | (wc >> 8),
                            wc,
                        };
                        for (int st = 0; st < 4; ++st) {
                            const uint32_t x  = xs[st];
                            const uint32_t A  = x * k_k0[st];
                            const uint32_t cv =
                                (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((x * k_k1[st]) & 0x0F0F0F0Fu);
                            const uint32_t f  = (fw >> (2 * st)) & 0x03030303u;
                            const uint32_t rv = cv + (f << 2);
                            float *        o  = out + i + (g << 4) + (st << 2);
                            o[0] = (float) (rv & 0xFFu) * us + bias;
                            o[1] = (float) ((rv >> 8) & 0xFFu) * us + bias;
                            o[2] = (float) ((rv >> 16) & 0xFFu) * us + bias;
                            o[3] = (float) (rv >> 24) * us + bias;
                        }
                    }
                }
                return;
            }
            uint8_t           q[256];
            int64_t           i = 0;
            for (; i + 256 <= s.dim; i += 256) {
                fitq_decode_ring(c, w, 256, q);
                for (int p = 0; p < 256; ++p) {
                    out[i + p] = (((float) q[p] - centre) * sh.unit) * sc;
                }
                w += c.W;
            }
            if (i < s.dim) {
                const int rn = (int) (s.dim - i);
                fitq_decode_ring(c, w, rn, q);
                for (int p = 0; p < rn; ++p) {
                    out[i + p] = (((float) q[p] - centre) * sh.unit) * sc;
                }
            }
            return;
        }
        r -= (uint64_t) sh.rows;
    }
    throw error("tensor " + t.name + ": row " + std::to_string(row) + " is past the table");
}

}  // namespace q4
