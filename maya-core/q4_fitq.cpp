// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// FITQ 1.0 format foundation: code tables, ring/tile decoders, Hadamard transforms, SHA-256,
// strict JSON parser, container reader, and exact FP32 canonical matmul.

#include "q4_fitq.h"

#include "q4_canon.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include <string_view>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace q4 {

// ===============================================================================================================
// Code type tables and ring/tile decoding (FITQ 1.0 §6)

namespace {

// Monolithic SyAv phase constants (t2, t2p5, t3)
constexpr uint32_t k_syav_k[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t k_syav_m    = 0x87878787u;

// Split-trellis coarse phase constants (t3p5, t4, t5, t6)
constexpr uint32_t k_split_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t k_split_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

constexpr fitq_code_info k_codes[FITQ_N_CODES] = {
    /* FITQ_T2   */ {"t2",    4, 4, 32,  8, 16, 32347, 32347 - 32768, 32347.0f / 256.0f, 0, 0, false, 0u, 0u},
    /* FITQ_T2P5 */ {"t2p5",  5, 4, 32, 10, 20, 32347, 32347 - 32768, 32347.0f / 256.0f, 0, 0, false, 0u, 0u},
    /* FITQ_T3   */ {"t3",    6, 4, 32, 12, 24, 32347, 32347 - 32768, 32347.0f / 256.0f, 0, 0, false, 0u, 0u},
    /* FITQ_T3P5 */ {"t3p5",  7, 4, 24, 14, 28,  5376,  5376 - 32768,  5376.0f / 256.0f, 6, 2, true,  1u, 4u},
    /* FITQ_T4   */ {"t4",    8, 4, 32, 16, 32,  7296,  7296 - 32768,  7296.0f / 256.0f, 8, 2, false, 1u, 4u},
    /* FITQ_T5   */ {"t5",   10, 4, 32, 20, 40, 29312, 29312 - 32768, 29312.0f / 256.0f, 8, 3, false, 4u, 7u},
    /* FITQ_T6   */ {"t6",   12, 4, 32, 24, 48, 28800, 28800 - 32768, 28800.0f / 256.0f, 8, 4, false, 4u, 3u},
};

inline bool is_pow2(int64_t v) { return v > 0 && (v & (v - 1)) == 0; }

template <typename T>
inline T read_pod(const uint8_t * p) {
    T out{};
    std::memcpy(&out, p, sizeof(T));
    return out;
}

// Extracts `count` contiguous MSB-first bits starting at stream bit `start` (1 <= count <= 32).
inline uint32_t extract_msb(const uint32_t * w, int32_t start, int32_t count) {
    const int32_t  wi   = start >> 5;
    const int32_t  bo   = start & 31;
    const uint64_t hi   = w[wi];
    const uint64_t lo   = (bo + count > 32) ? (uint64_t) w[wi + 1] : 0ull;
    const uint64_t pair = (hi << 32) | lo;
    const uint32_t mask = count == 32 ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return (uint32_t) ((pair >> (64 - bo - count)) & (uint64_t) mask);
}

// Circular L-bit window ending just before bit `end_bit` in a ring of `total_bits` bits (L <= total_bits).
inline uint32_t circular_window(const uint32_t * w, int32_t total_bits, int32_t end_bit, int32_t L) {
    if (end_bit >= L) {
        return extract_msb(w, end_bit - L, L);
    }
    const int32_t  wrap = L - end_bit;
    const uint32_t hi   = extract_msb(w, total_bits - wrap, wrap);
    const uint32_t lo   = extract_msb(w, 0, end_bit);
    return (hi << end_bit) | lo;
}

inline uint32_t syav_step(uint32_t x, int32_t t) {
    const uint32_t p = x * k_syav_k[t & 3];
    return (p & k_syav_m) * 0x11u + p;
}

inline uint32_t split_coarse_q2(uint32_t x, int32_t t) {
    const uint32_t a = x * k_split_k0[t & 3];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
}

inline uint32_t split_coarse_q3(uint32_t x, int32_t t) {
    const uint32_t a = x * k_split_k0[t & 3];
    const uint32_t b = x * k_split_k1[t & 3];
    return (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
}

inline uint32_t split_fine(const uint32_t * wf, int32_t t, int fine_bits) {
    if (fine_bits == 2) {
        return (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
    }
    if (fine_bits == 4) {
        return (wf[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;
    }
    // fine_bits == 3: 8 steps packed into 3 u32 words
    const int32_t  g  = t >> 3;
    const int32_t  s  = t & 7;
    const uint32_t u0 = wf[3 * g + 0];
    const uint32_t u1 = wf[3 * g + 1];
    const uint32_t u2 = wf[3 * g + 2];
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

inline float fitq_inv_sqrt_pow2(int32_t block) {
    int32_t p = 0;
    int32_t b = block;
    while (b > 1) {
        b >>= 1;
        ++p;
    }
    const uint32_t base = (p & 1) ? 0x3f3504f3u : 0x3f800000u;
    const uint32_t bits = base - ((uint32_t) (p >> 1) << 23);
    float          out  = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float dot_fitq_canon16(const float * a, const float * b, int64_t K) {
    const int64_t tiles_k = K / 16;
    float         lanes[16];
    for (int s = 0; s < 16; ++s) {
        float acc = 0.0f;
        for (int64_t tc = s; tc < tiles_k; tc += 16) {
            const int64_t c0 = tc * 16;
            for (int cc = 0; cc < 16; ++cc) {
                acc = q4x_fma(a[c0 + cc], b[c0 + cc], acc);
            }
        }
        lanes[s] = acc;
    }
    return q4c_sum16(lanes);
}

inline bool fp16_finite_nonzero(uint16_t h) {
    const uint16_t em = h & 0x7FFFu;
    return em != 0u && (em & 0x7C00u) != 0x7C00u;
}

bool is_hex64(const std::string & s) {
    if (s.size() != 64) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) {
            return false;
        }
    }
    return true;
}

bool is_valid_source_filename(const std::string & name) {
    if (name.empty() || name == "." || name == "..") {
        return false;
    }
    if (name.size() >= 5 && name.compare(name.size() - 5, 5, ".fitq") == 0) {
        return false;
    }
    for (char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
                        c == '.' || c == '-';
        if (!ok) {
            return false;
        }
    }
    return true;
}

inline uint64_t align64(uint64_t v) { return (v + 63ull) & ~63ull; }

#ifdef _WIN32
std::wstring widen_utf8(const std::string & path) {
    const int wn = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wn <= 0) {
        return {};
    }
    std::wstring w((size_t) wn, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &w[0], wn);
    w.resize((size_t) wn - 1);
    return w;
}
#endif

bool is_directory_path(const std::string & path) {
#ifdef _WIN32
    const std::wstring w = widen_utf8(path);
    if (w.empty()) {
        return false;
    }
    const DWORD a = GetFileAttributesW(w.c_str());
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY) != 0;
#else
    struct stat st;
    return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
#endif
}

std::string parent_dir(const std::string & path) {
#ifdef _WIN32
    const size_t p = path.find_last_of("/\\");
#else
    const size_t p = path.find_last_of('/');
#endif
    return p == std::string::npos ? std::string(".") : path.substr(0, p == 0 ? 1 : p);
}

std::string join_dir(const std::string & dir, const std::string & name) {
    if (dir.empty() || dir == ".") {
        return name;
    }
    const char back = dir.back();
    if (back == '/' || back == '\\') {
        return dir + name;
    }
    return dir + "/" + name;
}

}  // namespace

const fitq_code_info * fitq_code_spec(int8_t code) {
    if (code < 0 || code >= FITQ_N_CODES) {
        return nullptr;
    }
    return &k_codes[code];
}

bool fitq_find_code(const std::string & name, int8_t & out_code) {
    for (int8_t i = 0; i < FITQ_N_CODES; ++i) {
        if (name == k_codes[i].name) {
            out_code = i;
            return true;
        }
    }
    return false;
}

uint32_t fitq_ring_words(int8_t code, int32_t n_vals) {
    const fitq_code_info * ci = fitq_code_spec(code);
    if (!ci || n_vals <= 0 || (n_vals & 31) != 0) {
        throw error("fitq_ring_words: invalid code or ring length");
    }
    const int64_t n_steps = n_vals / ci->V;
    return (uint32_t) ((n_steps * ci->kS + 31) / 32);
}

uint32_t fitq_packedrow_stride_words(int8_t code, int32_t d) {
    const fitq_code_info * ci = fitq_code_spec(code);
    if (!ci || d <= 0 || (d & 31) != 0) {
        throw error("fitq_packedrow_stride_words: invalid code or row width");
    }
    const uint32_t full = (uint32_t) (d / 256) * (uint32_t) ci->W;
    const int32_t  rem  = d % 256;
    return full + (rem > 0 ? fitq_ring_words(code, rem) : 0u);
}

bool fitq_check_pad_bits(int8_t code, const uint32_t * words, int32_t n_vals) {
    const fitq_code_info * ci = fitq_code_spec(code);
    if (!ci || words == nullptr || n_vals <= 0 || (n_vals & 31) != 0) {
        return false;
    }
    const int64_t n_steps = n_vals / ci->V;
    if (ci->fine_bits > 0) {
        const int64_t bc   = n_steps * ci->kS_c;
        const int64_t wc   = (bc + 31) / 32;
        const int32_t cpad = (int32_t) (32 * wc - bc);
        if (cpad > 0 && (words[wc - 1] & ((1u << cpad) - 1u)) != 0u) {
            return false;
        }
        return true;
    }
    const int64_t b   = n_steps * ci->kS;
    const int64_t nw  = (b + 31) / 32;
    const int32_t pad = (int32_t) (32 * nw - b);
    if (pad > 0 && (words[nw - 1] & ((1u << pad) - 1u)) != 0u) {
        return false;
    }
    return true;
}

void fitq_decode_ring_u8(int8_t code, const uint32_t * words, int32_t n_vals, uint8_t * out_q) {
    const fitq_code_info * ci = fitq_code_spec(code);
    if (!ci || words == nullptr || out_q == nullptr || n_vals <= 0 || (n_vals & 31) != 0) {
        throw error("fitq_decode_ring_u8: invalid arguments");
    }
    const int32_t n_steps = n_vals / 4;
    if (code == 4 && (n_vals == 256 || n_vals == 128)) {
        const int32_t    ng   = n_vals >> 4;
        const int32_t    gmsk = ng - 1;
        const uint32_t * wf   = words + ng;
        for (int32_t g = 0; g < ng; ++g) {
            const uint32_t wp    = words[(g - 1) & gmsk];
            const uint32_t wc    = words[g];
            const uint32_t fw    = wf[g];
            const uint32_t xs[4] = {
                (wp << 8) | (wc >> 24),
                (wp << 16) | (wc >> 16),
                (wp << 24) | (wc >> 8),
                wc,
            };
            for (int32_t s = 0; s < 4; ++s) {
                const uint32_t x  = xs[s];
                const uint32_t a  = x * k_split_k0[s];
                const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + ((x * k_split_k1[s]) & 0x0F0F0F0Fu);
                const uint32_t f  = (fw >> (2 * s)) & 0x03030303u;
                const uint32_t r  = cv + (f << 2);
                const int32_t  o  = (g << 4) + (s << 2);
                out_q[o + 0]      = (uint8_t) (r & 0xFFu);
                out_q[o + 1]      = (uint8_t) ((r >> 8) & 0xFFu);
                out_q[o + 2]      = (uint8_t) ((r >> 16) & 0xFFu);
                out_q[o + 3]      = (uint8_t) ((r >> 24) & 0xFFu);
            }
        }
        return;
    }
    if (ci->fine_bits > 0) {
        const int32_t    bc = n_steps * ci->kS_c;
        const int32_t    wc = (bc + 31) / 32;
        const uint32_t * wf = words + wc;
        for (int32_t t = 0; t < n_steps; ++t) {
            const uint32_t x  = circular_window(words, bc, (t + 1) * ci->kS_c, ci->L);
            const uint32_t cv = ci->is_q2 ? split_coarse_q2(x, t) : split_coarse_q3(x, t);
            const uint32_t fv = split_fine(wf, t, ci->fine_bits);
            const uint32_t r  = ci->sc * cv + ci->delta * fv;
            out_q[4 * t + 0]  = (uint8_t) (r & 0xFFu);
            out_q[4 * t + 1]  = (uint8_t) ((r >> 8) & 0xFFu);
            out_q[4 * t + 2]  = (uint8_t) ((r >> 16) & 0xFFu);
            out_q[4 * t + 3]  = (uint8_t) ((r >> 24) & 0xFFu);
        }
        return;
    }
    const int32_t b = n_steps * ci->kS;
    for (int32_t t = 0; t < n_steps; ++t) {
        const uint32_t x = circular_window(words, b, (t + 1) * ci->kS, ci->L);
        const uint32_t r = syav_step(x, t);
        out_q[4 * t + 0] = (uint8_t) (r & 0xFFu);
        out_q[4 * t + 1] = (uint8_t) ((r >> 8) & 0xFFu);
        out_q[4 * t + 2] = (uint8_t) ((r >> 16) & 0xFFu);
        out_q[4 * t + 3] = (uint8_t) ((r >> 24) & 0xFFu);
    }
}

void fitq_decode_tile_u8(int8_t code, const uint32_t * words, uint8_t out_q[256]) {
    fitq_decode_ring_u8(code, words, 256, out_q);
}

void fitq_decode_packedrow_f32(int8_t code, const uint32_t * row_words, uint16_t scale_f16, float unit, int32_t d,
                               float * dst) {
    const fitq_code_info * ci = fitq_code_spec(code);
    if (!ci || d <= 0 || (d & 31) != 0) {
        throw error("fitq_decode_packedrow_f32: invalid arguments");
    }
    const float   s_row  = fp16_to_fp32(scale_f16);
    const float   centre = ci->centre;
    const int32_t n_full = d / 256;
    const int32_t rem    = d % 256;
    uint8_t       qbuf[256];
    const uint32_t * p = row_words;
    int32_t          o = 0;
    for (int32_t fp = 0; fp < n_full; ++fp) {
        fitq_decode_ring_u8(code, p, 256, qbuf);
        for (int32_t i = 0; i < 256; ++i) {
            const float v = ((float) qbuf[i] - centre) * unit;
            dst[o + i]    = v * s_row;
        }
        p += ci->W;
        o += 256;
    }
    if (rem > 0) {
        fitq_decode_ring_u8(code, p, rem, qbuf);
        for (int32_t i = 0; i < rem; ++i) {
            const float v = ((float) qbuf[i] - centre) * unit;
            dst[o + i]    = v * s_row;
        }
    }
}

void fitq_decode_int8row_f32(const uint8_t * row_u8, uint16_t scale_f16, int32_t d, float * dst) {
    const float sc = fp16_to_fp32(scale_f16);
    for (int32_t i = 0; i < d; ++i) {
        dst[i] = sc * (float) ((int32_t) row_u8[i] - 128);
    }
}

// ===============================================================================================================
// Hadamard rotation & signs (FITQ 1.0 §7)

void fitq_fwht_f32(float * x, int64_t n, int32_t block) {
    if (block <= 1) {
        return;
    }
    if (!is_pow2(block) || n < 0 || n % block != 0) {
        throw error("fitq_fwht_f32: invalid block size");
    }
    const float inv_sqrt = fitq_inv_sqrt_pow2(block);
    for (int64_t base = 0; base < n; base += block) {
        float * b = x + base;
        for (int32_t h = 1; h < block; h <<= 1) {
            for (int32_t i = 0; i < block; i += (h << 1)) {
                for (int32_t j = 0; j < h; ++j) {
                    const float u = b[i + j];
                    const float v = b[i + j + h];
                    b[i + j]      = u + v;
                    b[i + j + h]  = u - v;
                }
            }
        }
        for (int32_t i = 0; i < block; ++i) {
            b[i] = b[i] * inv_sqrt;
        }
    }
}

void fitq_fwht_f64(double * x, int64_t n, int32_t block) {
    if (block <= 1) {
        return;
    }
    if (!is_pow2(block) || n < 0 || n % block != 0) {
        throw error("fitq_fwht_f64: invalid block size");
    }
    const double inv_sqrt = 1.0 / std::sqrt((double) block);
    for (int64_t base = 0; base < n; base += block) {
        double * b = x + base;
        for (int32_t h = 1; h < block; h <<= 1) {
            for (int32_t i = 0; i < block; i += (h << 1)) {
                for (int32_t j = 0; j < h; ++j) {
                    const double u = b[i + j];
                    const double v = b[i + j + h];
                    b[i + j]       = u + v;
                    b[i + j + h]   = u - v;
                }
            }
        }
        for (int32_t i = 0; i < block; ++i) {
            b[i] = b[i] * inv_sqrt;
        }
    }
}

void fitq_apply_signs_f32(float * x, int64_t n, const uint32_t * signs) {
    if (signs == nullptr) {
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        if ((signs[i >> 5] >> (i & 31)) & 1u) {
            x[i] = -x[i];
        }
    }
}

void fitq_apply_signs_f64(double * x, int64_t n, const uint32_t * signs) {
    if (signs == nullptr) {
        return;
    }
    for (int64_t i = 0; i < n; ++i) {
        if ((signs[i >> 5] >> (i & 31)) & 1u) {
            x[i] = -x[i];
        }
    }
}

void fitq_rotate_in_f32(const float * src, float * dst, int64_t K, int32_t rot_in, const uint32_t * in_signs,
                        const int32_t * in_perm) {
    if (in_perm != nullptr) {
        for (int64_t i = 0; i < K; ++i) {
            dst[i] = src[in_perm[i]];
        }
    } else if (src != dst) {
        std::memcpy(dst, src, (size_t) K * sizeof(float));
    }
    if (rot_in > 1) {
        fitq_apply_signs_f32(dst, K, in_signs);
        fitq_fwht_f32(dst, K, rot_in);
    }
}

void fitq_rotate_out_inv_f32(float * y, int64_t N, int32_t rot_out, const uint32_t * out_signs,
                             int64_t sign_bit_offset) {
    if (rot_out <= 1) {
        return;
    }
    fitq_fwht_f32(y, N, rot_out);
    if (out_signs != nullptr) {
        for (int64_t i = 0; i < N; ++i) {
            const int64_t b = sign_bit_offset + i;
            if ((out_signs[b >> 5] >> (b & 31)) & 1u) {
                y[i] = -y[i];
            }
        }
    }
}

// ===============================================================================================================
// Exact FP32 canonical matmul and FP64 original-basis weight reconstruction

void fitq_matmul_f32(thread_pool * pool, const fitq_matrix_desc & m, const float * x, int64_t xs, int64_t T,
                     float * y, int64_t ys) {
    if (T <= 0 || m.n_out <= 0) {
        return;
    }
    const int64_t K = m.n_in;
    const int64_t N = m.n_out;
    if ((K & 15) != 0 || (N & 15) != 0) {
        throw error("fitq_matmul_f32: matrix dimensions must be multiples of 16");
    }

    // 1. Rotate every token's input vector once.
    std::vector<float> xrot((size_t) (T * K));
    for (int64_t t = 0; t < T; ++t) {
        fitq_rotate_in_f32(x + t * xs, xrot.data() + t * K, K, m.rot_in, m.in_signs, m.in_perm);
    }

    // 2. Work in output blocks that are a multiple of both 16 and rot_out (and row_block when mapped).
    const int32_t blk_rows = m.rows_map != nullptr ? m.row_block : std::max<int32_t>(m.rot_out, 16);
    const int64_t n_blocks = N / blk_rows;
    const int64_t tiles_k  = K / 16;
    const bool    is_plain = (m.code == FITQ_PLAIN8);
    const fitq_code_info * ci = is_plain ? nullptr : fitq_code_spec(m.code);
    if (!is_plain && !ci) {
        throw error("fitq_matmul_f32: invalid FITQ code");
    }
    const float centre = is_plain ? 128.0f : ci->centre;
    const float unit   = is_plain ? 1.0f : m.unit;

    auto run_blocks = [&](int64_t b0, int64_t b1) {
        std::vector<float> wstrip((size_t) (16 * K));
        std::vector<float> yblk((size_t) (T * blk_rows));
        uint8_t            qtile[256];
        for (int64_t lb = b0; lb < b1; ++lb) {
            const int64_t sb       = m.rows_map != nullptr ? (int64_t) m.rows_map[lb] : lb;
            const int64_t raw_r0   = sb * blk_rows;
            const int64_t log_r0   = lb * blk_rows;

            for (int64_t r_off = 0; r_off < blk_rows; r_off += 16) {
                const int64_t raw_row = raw_r0 + r_off;
                if (is_plain) {
                    for (int64_t rr = 0; rr < 16; ++rr) {
                        const float     sr = fp16_to_fp32(m.s_row[raw_row + rr]);
                        const uint8_t * u  = m.streams + (uint64_t) (raw_row + rr) * (uint64_t) K;
                        float *         wr = wstrip.data() + rr * K;
                        for (int64_t c = 0; c < K; ++c) {
                            wr[c] = sr * (float) ((int32_t) u[c] - 128);
                        }
                    }
                } else {
                    const int64_t tile_r = raw_row / 16;
                    const uint64_t tile_stride = (uint64_t) ci->W * 4ull;
                    float srs[16];
                    for (int64_t rr = 0; rr < 16; ++rr) {
                        srs[rr] = fp16_to_fp32(m.s_row[raw_row + rr]);
                    }
                    for (int64_t tc = 0; tc < tiles_k; ++tc) {
                        const uint8_t * tptr = m.streams + ((uint64_t) tile_r * (uint64_t) tiles_k + (uint64_t) tc) * tile_stride;
                        uint32_t        wbuf[48];
                        std::memcpy(wbuf, tptr, (size_t) ci->W * 4);
                        fitq_decode_tile_u8(m.code, wbuf, qtile);
                        for (int64_t rr = 0; rr < 16; ++rr) {
                            float * dst = wstrip.data() + rr * K + tc * 16;
                            const float sr = srs[rr];
                            for (int64_t cc = 0; cc < 16; ++cc) {
                                const float v = ((float) qtile[rr * 16 + cc] - centre) * unit;
                                dst[cc]       = v * sr;
                            }
                        }
                    }
                }
                for (int64_t t = 0; t < T; ++t) {
                    const float * xt = xrot.data() + t * K;
                    float *       yt = yblk.data() + t * blk_rows + r_off;
                    for (int64_t rr = 0; rr < 16; ++rr) {
                        yt[rr] = dot_fitq_canon16(wstrip.data() + rr * K, xt, K);
                    }
                }
            }

            // Apply inverse output rotation inside this block and store to y.
            for (int64_t t = 0; t < T; ++t) {
                float * yt = yblk.data() + t * blk_rows;
                fitq_rotate_out_inv_f32(yt, blk_rows, m.rot_out, m.out_signs, raw_r0);
                std::memcpy(y + t * ys + log_r0, yt, (size_t) blk_rows * sizeof(float));
            }
        }
    };

    if (pool != nullptr && pool->size() > 1 && n_blocks > 1) {
        pool->parallel_for(n_blocks, run_blocks, 1);
    } else {
        run_blocks(0, n_blocks);
    }
}

void fitq_dequant_orig_f32(const fitq_matrix_desc & m, float * dst_f32) {
    const int64_t K        = m.n_in;
    const int64_t N        = m.n_out;
    const int64_t tiles_k  = K / 16;
    const bool    is_plain = (m.code == FITQ_PLAIN8);
    const fitq_code_info * ci = is_plain ? nullptr : fitq_code_spec(m.code);
    if (!is_plain && !ci) {
        throw error("fitq_dequant_orig_f32: invalid FITQ code");
    }
    const float centre = is_plain ? 128.0f : ci->centre;
    const float unit   = is_plain ? 1.0f : m.unit;

    const int32_t blk_rows = m.rows_map != nullptr ? m.row_block : std::max<int32_t>(m.rot_out, 16);
    const int64_t n_blocks = N / blk_rows;

    // Decode W~ in FP32 and promote to FP64, then compute W = diag(s_out) * had_out * W~ * had_in * diag(s_in).
    std::vector<double> wbuf((size_t) (blk_rows * K));
    std::vector<double> col((size_t) blk_rows);
    std::vector<double> row_out((size_t) K);
    uint8_t             qtile[256];

    for (int64_t lb = 0; lb < n_blocks; ++lb) {
        const int64_t sb     = m.rows_map != nullptr ? (int64_t) m.rows_map[lb] : lb;
        const int64_t raw_r0 = sb * blk_rows;
        const int64_t log_r0 = lb * blk_rows;

        for (int64_t r_off = 0; r_off < blk_rows; r_off += 16) {
            const int64_t raw_row = raw_r0 + r_off;
            if (is_plain) {
                for (int64_t rr = 0; rr < 16; ++rr) {
                    const float     sr = fp16_to_fp32(m.s_row[raw_row + rr]);
                    const uint8_t * u  = m.streams + (uint64_t) (raw_row + rr) * (uint64_t) K;
                    double *        wr = wbuf.data() + (r_off + rr) * K;
                    for (int64_t c = 0; c < K; ++c) {
                        wr[c] = (double) (sr * (float) ((int32_t) u[c] - 128));
                    }
                }
            } else {
                const int64_t  tile_r      = raw_row / 16;
                const uint64_t tile_stride = (uint64_t) ci->W * 4ull;
                for (int64_t tc = 0; tc < tiles_k; ++tc) {
                    const uint8_t * tptr = m.streams + ((uint64_t) tile_r * (uint64_t) tiles_k + (uint64_t) tc) * tile_stride;
                    uint32_t        wb[48];
                    std::memcpy(wb, tptr, (size_t) ci->W * 4);
                    fitq_decode_tile_u8(m.code, wb, qtile);
                    for (int64_t rr = 0; rr < 16; ++rr) {
                        const float sr = fp16_to_fp32(m.s_row[raw_row + rr]);
                        double *    wr = wbuf.data() + (r_off + rr) * K + tc * 16;
                        for (int64_t cc = 0; cc < 16; ++cc) {
                            const float v = ((float) qtile[rr * 16 + cc] - centre) * unit;
                            wr[cc]        = (double) (v * sr);
                        }
                    }
                }
            }
        }

        // Apply had_in and diag(in_signs) to each row in FP64.
        if (m.rot_in > 1) {
            for (int64_t r = 0; r < blk_rows; ++r) {
                double * wr = wbuf.data() + r * K;
                fitq_fwht_f64(wr, K, m.rot_in);
                fitq_apply_signs_f64(wr, K, m.in_signs);
            }
        }

        // Apply had_out and diag(out_signs) to each column in FP64.
        if (m.rot_out > 1) {
            for (int64_t c = 0; c < K; ++c) {
                for (int64_t r = 0; r < blk_rows; ++r) {
                    col[(size_t) r] = wbuf[(size_t) (r * K + c)];
                }
                fitq_fwht_f64(col.data(), blk_rows, m.rot_out);
                if (m.out_signs != nullptr) {
                    for (int64_t r = 0; r < blk_rows; ++r) {
                        const int64_t b = raw_r0 + r;
                        if ((m.out_signs[b >> 5] >> (b & 31)) & 1u) {
                            col[(size_t) r] = -col[(size_t) r];
                        }
                    }
                }
                for (int64_t r = 0; r < blk_rows; ++r) {
                    wbuf[(size_t) (r * K + c)] = col[(size_t) r];
                }
            }
        }

        // Round once to FP32 (inverting in_perm if present so W * x_logical matches).
        for (int64_t r = 0; r < blk_rows; ++r) {
            const double * wr  = wbuf.data() + r * K;
            float *        out = dst_f32 + (log_r0 + r) * K;
            if (m.in_perm != nullptr) {
                std::fill(row_out.begin(), row_out.end(), 0.0);
                for (int64_t c = 0; c < K; ++c) {
                    row_out[(size_t) m.in_perm[c]] = wr[c];
                }
                for (int64_t c = 0; c < K; ++c) {
                    out[c] = (float) row_out[(size_t) c];
                }
            } else {
                for (int64_t c = 0; c < K; ++c) {
                    out[c] = (float) wr[c];
                }
            }
        }
    }
}

// ===============================================================================================================
// fitq_table_desc

void fitq_table_desc::locate(uint64_t r, uint32_t & shard_idx, uint64_t & local_row) const {
    if (r >= total_rows || shards.empty()) {
        throw error("fitq_table: row index out of range");
    }
    if (uniform_stride > 0) {
        const uint64_t si = r / uniform_stride;
        if (si < shards.size()) {
            const fitq_table_shard & sh = shards[(size_t) si];
            if (r >= sh.row_start && r < sh.row_start + sh.n_rows) {
                shard_idx = (uint32_t) si;
                local_row = r - sh.row_start;
                return;
            }
        }
    }
    size_t lo = 0, hi = shards.size();
    while (lo + 1 < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (shards[mid].row_start <= r) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const fitq_table_shard & sh = shards[lo];
    if (r < sh.row_start || r >= sh.row_start + sh.n_rows) {
        throw error("fitq_table: row index not covered by any shard");
    }
    shard_idx = (uint32_t) lo;
    local_row = r - sh.row_start;
}

void fitq_table_desc::decode_shard_row(uint32_t shard_idx, uint16_t scale_f16, const uint8_t * row_data,
                                       float * dst) const {
    const fitq_table_shard & sh = shards.at(shard_idx);
    if (sh.code == -2) {
        dequantize_row(sh.exact_type, row_data, dst, sh.head_dim);
    } else if (sh.code == FITQ_PLAIN8) {
        fitq_decode_int8row_f32(row_data, scale_f16, sh.head_dim, dst);
    } else {
        constexpr uint32_t k_stack_words = 256;
        if (sh.row_words <= k_stack_words) {
            uint32_t tmp[k_stack_words];
            std::memcpy(tmp, row_data, (size_t) sh.row_words * 4);
            fitq_decode_packedrow_f32(sh.code, tmp, scale_f16, sh.unit, sh.head_dim, dst);
        } else {
            std::vector<uint32_t> tmp(sh.row_words);
            std::memcpy(tmp.data(), row_data, (size_t) sh.row_words * 4);
            fitq_decode_packedrow_f32(sh.code, tmp.data(), scale_f16, sh.unit, sh.head_dim, dst);
        }
    }
}

void fitq_table_desc::decode_row(uint64_t r, float * dst) const {
    uint32_t si = 0;
    uint64_t lr = 0;
    locate(r, si, lr);
    const fitq_table_shard & sh = shards[si];
    const uint16_t           sc = sh.scale != nullptr ? sh.scale[lr] : 0u;
    decode_shard_row(si, sc, sh.data + lr * sh.row_bytes, dst);
}

// ===============================================================================================================
// SHA-256 (FIPS 180-4)

namespace {

constexpr uint32_t k_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

void sha256_compress(uint32_t h[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t) block[4 * i + 0] << 24) | ((uint32_t) block[4 * i + 1] << 16) |
               ((uint32_t) block[4 * i + 2] << 8) | ((uint32_t) block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i]              = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = hh + S1 + ch + k_sha256_k[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + mj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

}  // namespace

sha256_state::sha256_state() {
    h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
    h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
}

void sha256_state::update(const void * data, size_t n) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    total += (uint64_t) n;
    if (len > 0) {
        const size_t take = std::min(n, 64 - len);
        std::memcpy(buf + len, p, take);
        len += take;
        p += take;
        n -= take;
        if (len == 64) {
            sha256_compress(h, buf);
            len = 0;
        }
    }
    while (n >= 64) {
        sha256_compress(h, p);
        p += 64;
        n -= 64;
    }
    if (n > 0) {
        std::memcpy(buf, p, n);
        len = n;
    }
}

void sha256_state::finish(uint8_t digest[32]) {
    const uint64_t bits = total * 8ull;
    uint8_t        pad  = 0x80u;
    update(&pad, 1);
    uint8_t zeros[64] = {};
    if (len > 56) {
        update(zeros, 64 - len);
    }
    update(zeros, 56 - len);
    uint8_t be[8];
    for (int i = 0; i < 8; ++i) {
        be[i] = (uint8_t) ((bits >> (56 - 8 * i)) & 0xFFu);
    }
    update(be, 8);
    for (int i = 0; i < 8; ++i) {
        digest[4 * i + 0] = (uint8_t) ((h[i] >> 24) & 0xFFu);
        digest[4 * i + 1] = (uint8_t) ((h[i] >> 16) & 0xFFu);
        digest[4 * i + 2] = (uint8_t) ((h[i] >> 8) & 0xFFu);
        digest[4 * i + 3] = (uint8_t) (h[i] & 0xFFu);
    }
}

std::string sha256_state::finish_hex() {
    uint8_t d[32];
    finish(d);
    static const char hx[] = "0123456789abcdef";
    std::string       out(64, '0');
    for (int i = 0; i < 32; ++i) {
        out[(size_t) (2 * i + 0)] = hx[(d[i] >> 4) & 0xFu];
        out[(size_t) (2 * i + 1)] = hx[d[i] & 0xFu];
    }
    return out;
}

std::string fitq_sha256_hex(const void * data, size_t n) {
    sha256_state st;
    st.update(data, n);
    return st.finish_hex();
}

// ===============================================================================================================
// Strict JSON parser

const fitq_json * fitq_json::get(const std::string & key) const {
    if (type != kind::obj_v) {
        return nullptr;
    }
    auto it = obj_idx.find(key);
    return it == obj_idx.end() ? nullptr : &obj[it->second].second;
}

namespace {

class json_parser {
  public:
    json_parser(const char * data, size_t len, const std::string & ctx) : s_(data), n_(len), ctx_(ctx) {}

    fitq_json parse_root() {
        skip_ws();
        fitq_json v = parse_val(0);
        skip_ws();
        if (pos_ != n_) {
            fail("trailing characters after JSON root");
        }
        return v;
    }

  private:
    static constexpr int k_max_depth = 128;

    [[noreturn]] void fail(const std::string & msg) const {
        throw error(ctx_ + ": JSON error at byte " + std::to_string(pos_) + ": " + msg);
    }

    void skip_ws() {
        while (pos_ < n_) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    char peek() const {
        if (pos_ >= n_) {
            fail("unexpected end of JSON");
        }
        return s_[pos_];
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char) (0xC0u | (cp >> 6)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char) (0xE0u | (cp >> 12)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back((char) (0xF0u | (cp >> 18)));
            out.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char) (0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t parse_hex4() {
        if (pos_ + 4 > n_) {
            fail("truncated \\u escape");
        }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = s_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') {
                v |= (uint32_t) (c - '0');
            } else if (c >= 'a' && c <= 'f') {
                v |= (uint32_t) (c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                v |= (uint32_t) (c - 'A' + 10);
            } else {
                fail("invalid hex digit in \\u escape");
            }
        }
        return v;
    }

    std::string parse_string() {
        if (peek() != '"') {
            fail("expected '\"'");
        }
        ++pos_;
        std::string out;
        while (pos_ < n_) {
            const unsigned char c = (unsigned char) s_[pos_++];
            if (c == '"') {
                return out;
            }
            if (c < 0x20u) {
                fail("unescaped control character in string");
            }
            if (c != '\\') {
                out.push_back((char) c);
                continue;
            }
            if (pos_ >= n_) {
                fail("truncated escape sequence");
            }
            const char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = parse_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (pos_ + 2 > n_ || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                            fail("unpaired high surrogate");
                        }
                        pos_ += 2;
                        const uint32_t lo = parse_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu) {
                            fail("invalid low surrogate");
                        }
                        cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        fail("unexpected low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    fail("invalid escape sequence");
            }
        }
        fail("unterminated string");
    }

    fitq_json parse_number() {
        fitq_json v;
        v.raw_begin = pos_;
        if (s_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= n_ || s_[pos_] < '0' || s_[pos_] > '9') {
            fail("invalid number");
        }
        if (s_[pos_] == '0') {
            ++pos_;
            if (pos_ < n_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
                fail("leading zero in number");
            }
        } else {
            while (pos_ < n_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        }
        bool is_real = false;
        if (pos_ < n_ && s_[pos_] == '.') {
            is_real = true;
            ++pos_;
            if (pos_ >= n_ || s_[pos_] < '0' || s_[pos_] > '9') {
                fail("missing fraction digits");
            }
            while (pos_ < n_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        }
        if (pos_ < n_ && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_real = true;
            ++pos_;
            if (pos_ < n_ && (s_[pos_] == '+' || s_[pos_] == '-')) {
                ++pos_;
            }
            if (pos_ >= n_ || s_[pos_] < '0' || s_[pos_] > '9') {
                fail("missing exponent digits");
            }
            while (pos_ < n_ && s_[pos_] >= '0' && s_[pos_] <= '9') {
                ++pos_;
            }
        }
        v.raw_end = pos_;
        const std::string tok(s_ + v.raw_begin, v.raw_end - v.raw_begin);
        if (!is_real) {
            errno       = 0;
            char * endp = nullptr;
            const long long iv = std::strtoll(tok.c_str(), &endp, 10);
            if (errno == 0 && endp == tok.c_str() + tok.size()) {
                v.type = fitq_json::kind::int_v;
                v.i    = (int64_t) iv;
                return v;
            }
            // Oversized integer (e.g. arbitrary-precision constant in metadata): fall through to double
        }
        errno       = 0;
        char * endp = nullptr;
        const double dv = std::strtod(tok.c_str(), &endp);
        if (endp != tok.c_str() + tok.size() || !std::isfinite(dv)) {
            fail("invalid or non-finite real number");
        }
        v.type = fitq_json::kind::real_v;
        v.f    = dv;
        return v;
    }

    fitq_json parse_val(int depth) {
        if (depth > k_max_depth) {
            fail("JSON nesting depth exceeded");
        }
        skip_ws();
        const size_t start = pos_;
        const char   c     = peek();
        if (c == '{') {
            fitq_json v;
            v.type      = fitq_json::kind::obj_v;
            v.raw_begin = start;
            ++pos_;
            skip_ws();
            if (peek() == '}') {
                ++pos_;
                v.raw_end = pos_;
                return v;
            }
            for (;;) {
                skip_ws();
                std::string k = parse_string();
                if (v.obj_idx.count(k) != 0) {
                    fail("duplicate key \"" + k + "\"");
                }
                skip_ws();
                if (peek() != ':') {
                    fail("expected ':'");
                }
                ++pos_;
                fitq_json val = parse_val(depth + 1);
                v.obj_idx[k]  = v.obj.size();
                v.obj.emplace_back(std::move(k), std::move(val));
                skip_ws();
                const char sep = peek();
                if (sep == ',') {
                    ++pos_;
                    continue;
                }
                if (sep == '}') {
                    ++pos_;
                    v.raw_end = pos_;
                    return v;
                }
                fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            fitq_json v;
            v.type      = fitq_json::kind::arr_v;
            v.raw_begin = start;
            ++pos_;
            skip_ws();
            if (peek() == ']') {
                ++pos_;
                v.raw_end = pos_;
                return v;
            }
            for (;;) {
                v.arr.push_back(parse_val(depth + 1));
                skip_ws();
                const char sep = peek();
                if (sep == ',') {
                    ++pos_;
                    continue;
                }
                if (sep == ']') {
                    ++pos_;
                    v.raw_end = pos_;
                    return v;
                }
                fail("expected ',' or ']'");
            }
        }
        if (c == '"') {
            fitq_json v;
            v.type      = fitq_json::kind::str_v;
            v.raw_begin = start;
            v.s         = parse_string();
            v.raw_end   = pos_;
            return v;
        }
        if (c == 't') {
            if (pos_ + 4 > n_ || std::memcmp(s_ + pos_, "true", 4) != 0) {
                fail("expected 'true'");
            }
            fitq_json v;
            v.type      = fitq_json::kind::bool_v;
            v.b         = true;
            v.raw_begin = start;
            pos_ += 4;
            v.raw_end   = pos_;
            return v;
        }
        if (c == 'f') {
            if (pos_ + 5 > n_ || std::memcmp(s_ + pos_, "false", 5) != 0) {
                fail("expected 'false'");
            }
            fitq_json v;
            v.type      = fitq_json::kind::bool_v;
            v.b         = false;
            v.raw_begin = start;
            pos_ += 5;
            v.raw_end   = pos_;
            return v;
        }
        if (c == 'n') {
            if (pos_ + 4 > n_ || std::memcmp(s_ + pos_, "null", 4) != 0) {
                fail("expected 'null'");
            }
            fitq_json v;
            v.type      = fitq_json::kind::null_v;
            v.raw_begin = start;
            pos_ += 4;
            v.raw_end   = pos_;
            return v;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number();
        }
        fail("unexpected character");
    }

    const char * s_;
    size_t       n_;
    size_t       pos_ = 0;
    std::string  ctx_;
};

}  // namespace

fitq_json fitq_parse_json(const char * data, size_t len, const std::string & ctx) {
    json_parser p(data, len, ctx);
    return p.parse_root();
}

// ===============================================================================================================
// Memory-mapped file helper for FITQ containers

class fitq_mmap {
  public:
    static std::unique_ptr<fitq_mmap> from_verified_handle(const std::string & display_path,
                                                           intptr_t dup_handle,
                                                           uint64_t expected_dev_or_vol,
                                                           uint64_t expected_ino_or_idx,
                                                           uint64_t expected_size) {
        std::unique_ptr<fitq_mmap> mm(new fitq_mmap());
#ifdef _WIN32
        HANDLE h = reinterpret_cast<HANDLE>(dup_handle);
        if (h == nullptr || h == INVALID_HANDLE_VALUE) {
            throw error("fitq: invalid verified handle for " + display_path);
        }
        mm->file_ = h;
        BY_HANDLE_FILE_INFORMATION bfi{};
        if (!GetFileInformationByHandle(mm->file_, &bfi)) {
            mm->close();
            throw error("fitq: cannot query verified handle " + display_path);
        }
        const uint64_t vol = static_cast<uint64_t>(bfi.dwVolumeSerialNumber);
        const uint64_t idx = (static_cast<uint64_t>(bfi.nFileIndexHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileIndexLow);
        const uint64_t sz  = (static_cast<uint64_t>(bfi.nFileSizeHigh) << 32) |
                             static_cast<uint64_t>(bfi.nFileSizeLow);
        if (vol != expected_dev_or_vol || idx != expected_ino_or_idx || sz != expected_size || sz == 0) {
            mm->close();
            throw error("fitq: verified handle identity mismatch for " + display_path);
        }
        mm->size_    = sz;
        mm->mapping_ = CreateFileMappingW(mm->file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mm->mapping_) {
            mm->close();
            throw error("fitq: cannot map verified handle " + display_path);
        }
        mm->addr_ = static_cast<uint8_t *>(MapViewOfFile(mm->mapping_, FILE_MAP_READ, 0, 0, 0));
        if (!mm->addr_) {
            mm->close();
            throw error("fitq: cannot map view of verified handle " + display_path);
        }
#else
        if (dup_handle < 0) {
            throw error("fitq: invalid verified descriptor for " + display_path);
        }
        mm->fd_ = static_cast<int>(dup_handle);
        struct stat st{};
        if (::fstat(mm->fd_, &st) != 0 || !S_ISREG(st.st_mode)) {
            mm->close();
            throw error("fitq: verified descriptor is not a regular file: " + display_path);
        }
        if (static_cast<uint64_t>(st.st_dev) != expected_dev_or_vol ||
            static_cast<uint64_t>(st.st_ino) != expected_ino_or_idx ||
            static_cast<uint64_t>(st.st_size) != expected_size || st.st_size <= 0) {
            mm->close();
            throw error("fitq: verified descriptor identity mismatch for " + display_path);
        }
        mm->size_ = static_cast<uint64_t>(st.st_size);
        void * a  = ::mmap(nullptr, static_cast<size_t>(mm->size_), PROT_READ, MAP_PRIVATE, mm->fd_, 0);
        if (a == MAP_FAILED) {
            const std::string e = std::strerror(errno);
            mm->close();
            throw error("fitq: cannot map verified descriptor " + display_path + ": " + e);
        }
        mm->addr_ = static_cast<uint8_t *>(a);
#endif
        return mm;
    }

    explicit fitq_mmap(const std::string & path) {
#ifdef _WIN32
        const std::wstring wpath = widen_utf8(path);
        if (wpath.empty()) {
            throw error("fitq: cannot convert path to UTF-16: " + path);
        }
        file_ = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            file_ = nullptr;
            throw error("fitq: cannot open " + path);
        }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(file_, &sz)) {
            close();
            throw error("fitq: cannot read size of " + path);
        }
        size_ = (uint64_t) sz.QuadPart;
        if (size_ == 0) {
            close();
            throw error("fitq: file is empty: " + path);
        }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping_) {
            close();
            throw error("fitq: cannot map " + path);
        }
        addr_ = (uint8_t *) MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!addr_) {
            close();
            throw error("fitq: cannot map view of " + path);
        }
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            throw error("fitq: cannot open " + path + ": " + std::strerror(errno));
        }
        struct stat st;
        if (fstat(fd_, &st) != 0) {
            const std::string e = std::strerror(errno);
            close();
            throw error("fitq: cannot stat " + path + ": " + e);
        }
        if (S_ISDIR(st.st_mode)) {
            close();
            throw error("fitq: path is a directory, expected a .fitq file: " + path);
        }
        size_ = (uint64_t) st.st_size;
        if (size_ == 0) {
            close();
            throw error("fitq: file is empty: " + path);
        }
        void * a = mmap(nullptr, (size_t) size_, PROT_READ, MAP_SHARED, fd_, 0);
        if (a == MAP_FAILED) {
            const std::string e = std::strerror(errno);
            close();
            throw error("fitq: cannot map " + path + ": " + e);
        }
        addr_ = (uint8_t *) a;
#endif
    }

    ~fitq_mmap() { close(); }

    fitq_mmap(const fitq_mmap &)             = delete;
    fitq_mmap & operator=(const fitq_mmap &) = delete;

    const uint8_t * data() const { return addr_; }
    uint64_t        size() const { return size_; }

  private:
    fitq_mmap() = default;
    void close() {
#ifdef _WIN32
        if (addr_) { UnmapViewOfFile(addr_); addr_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        if (file_) { CloseHandle(file_); file_ = nullptr; }
#else
        if (addr_) { munmap(addr_, (size_t) size_); addr_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    }

#ifdef _WIN32
    HANDLE    file_    = nullptr;
    HANDLE    mapping_ = nullptr;
#else
    int       fd_      = -1;
#endif
    uint8_t * addr_    = nullptr;
    uint64_t  size_    = 0;
};

// ===============================================================================================================
// FITQ 1.0 dtypes, records, and container reader (§3, §4, §5, §11)

size_t fitq_dtype_size(fitq_dtype dt) {
    switch (dt) {
        case fitq_dtype::BOOL:
        case fitq_dtype::U8:
        case fitq_dtype::I8:
        case fitq_dtype::F8_E4M3:
        case fitq_dtype::F8_E5M2: return 1;
        case fitq_dtype::U16:
        case fitq_dtype::I16:
        case fitq_dtype::F16:
        case fitq_dtype::BF16: return 2;
        case fitq_dtype::U32:
        case fitq_dtype::I32:
        case fitq_dtype::F32: return 4;
        case fitq_dtype::U64:
        case fitq_dtype::I64:
        case fitq_dtype::F64: return 8;
        default: return 0;
    }
}

bool fitq_parse_dtype(const std::string & name, fitq_dtype & out) {
    if (name == "BOOL") { out = fitq_dtype::BOOL; return true; }
    if (name == "U8") { out = fitq_dtype::U8; return true; }
    if (name == "I8") { out = fitq_dtype::I8; return true; }
    if (name == "U16") { out = fitq_dtype::U16; return true; }
    if (name == "I16") { out = fitq_dtype::I16; return true; }
    if (name == "U32") { out = fitq_dtype::U32; return true; }
    if (name == "I32") { out = fitq_dtype::I32; return true; }
    if (name == "U64") { out = fitq_dtype::U64; return true; }
    if (name == "I64") { out = fitq_dtype::I64; return true; }
    if (name == "F16") { out = fitq_dtype::F16; return true; }
    if (name == "BF16") { out = fitq_dtype::BF16; return true; }
    if (name == "F32") { out = fitq_dtype::F32; return true; }
    if (name == "F64") { out = fitq_dtype::F64; return true; }
    if (name == "F8_E4M3") { out = fitq_dtype::F8_E4M3; return true; }
    if (name == "F8_E5M2") { out = fitq_dtype::F8_E5M2; return true; }
    return false;
}

const fitq_part * fitq_record::part(const std::string & pname) const {
    for (const auto & kv : parts) {
        if (kv.first == pname) {
            return &kv.second;
        }
    }
    return nullptr;
}

void fitq_record::span(const uint8_t *& base, uint64_t & nbytes) const {
    if (parts.empty()) {
        base   = nullptr;
        nbytes = 0;
        return;
    }
    uint64_t lo = UINT64_MAX;
    uint64_t hi = 0;
    const uint8_t * lo_ptr = nullptr;
    for (const auto & kv : parts) {
        const fitq_part & pt = kv.second;
        if (pt.offset < lo) {
            lo     = pt.offset;
            lo_ptr = pt.ptr;
        }
        const uint64_t end = pt.offset + pt.nbytes;
        if (end > hi) {
            hi = end;
        }
    }
    base   = lo_ptr;
    nbytes = hi - lo;
}

bool fitq_resolve_path(const std::string & path, std::string & out_file, std::string & out_dir) {
    auto ends_fitq = [](const std::string & s) {
        return s.size() >= 5 && s.compare(s.size() - 5, 5, ".fitq") == 0;
    };
    if (is_directory_path(path)) {
        std::vector<std::string> found;
        for (const std::string & nm : list_files(path)) {
            if (ends_fitq(nm)) {
                found.push_back(nm);
            }
        }
        if (found.empty()) {
            return false;
        }
        if (found.size() > 1) {
            throw error(path + ": ambiguous FITQ folder: found " + std::to_string(found.size()) +
                        " *.fitq files (expected exactly one)");
        }
        out_dir  = path;
        out_file = join_dir(path, found[0]);
        return true;
    }
    if (file_exists(path)) {
        if (ends_fitq(path)) {
            out_file = path;
            out_dir  = parent_dir(path);
            return true;
        }
        // Check 4-byte magic for files without .fitq extension
        std::FILE * fp = nullptr;
#ifdef _WIN32
        {
            const std::wstring wp = widen_utf8(path);
            fp                    = wp.empty() ? nullptr : _wfopen(wp.c_str(), L"rb");
        }
#else
        fp = std::fopen(path.c_str(), "rb");
#endif
        if (fp != nullptr) {
            char mg[4] = {};
            const size_t nr = std::fread(mg, 1, 4, fp);
            std::fclose(fp);
            if (nr == 4 && std::memcmp(mg, "FITQ", 4) == 0) {
                out_file = path;
                out_dir  = parent_dir(path);
                return true;
            }
        }
    }
    return false;
}

fitq_file::~fitq_file() = default;

const fitq_record * fitq_file::record(const std::string & name) const {
    auto it = rec_index_.find(name);
    return it == rec_index_.end() ? nullptr : &records_[it->second];
}

namespace {

bool check_exact_keys(const fitq_json & obj, const std::set<std::string> & allowed,
                      const std::set<std::string> & required, std::string & why) {
    for (const std::string & req : required) {
        if (obj.get(req) == nullptr) {
            why = "missing key \"" + req + "\"";
            return false;
        }
    }
    for (const auto & kv : obj.obj) {
        if (allowed.count(kv.first) == 0) {
            why = "unknown key \"" + kv.first + "\"";
            return false;
        }
    }
    return true;
}

bool check_exact_parts(const fitq_record & rec, const std::set<std::string> & want, std::string & why) {
    if (rec.parts.size() != want.size()) {
        for (const std::string & p : want) {
            if (!rec.part(p)) {
                why = "missing part \"" + p + "\"";
                return false;
            }
        }
    }
    for (const auto & kv : rec.parts) {
        if (want.count(kv.first) == 0) {
            why = "unknown part \"" + kv.first + "\"";
            return false;
        }
    }
    return true;
}

bool mul_overflow_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > UINT64_MAX / a) {
        return true;
    }
    out = a * b;
    return false;
}

}  // namespace

std::unique_ptr<fitq_file> fitq_file::open(const std::string & path, const fitq_open_options & opt) {
    std::string fpath, dpath;
    if (is_directory_path(path)) {
        if (!fitq_resolve_path(path, fpath, dpath)) {
            throw error(path + ": directory contains no *.fitq file");
        }
    } else {
        fpath = path;
        dpath = parent_dir(path);
    }
    return open_from_mmap(std::make_unique<fitq_mmap>(fpath), fpath, dpath, opt);
}

std::unique_ptr<fitq_file> fitq_file::open_verified_handle(const std::string & display_path,
                                                           const std::string & dir_path,
                                                           intptr_t dup_handle,
                                                           uint64_t expected_dev_or_vol,
                                                           uint64_t expected_ino_or_idx,
                                                           uint64_t expected_size,
                                                           const fitq_open_options & opt) {
    auto mm = fitq_mmap::from_verified_handle(display_path, dup_handle, expected_dev_or_vol,
                                              expected_ino_or_idx, expected_size);
    return open_from_mmap(std::move(mm), display_path, dir_path, opt);
}

std::unique_ptr<fitq_file> fitq_file::open_from_mmap(std::unique_ptr<fitq_mmap> mm,
                                                     const std::string & fpath,
                                                     const std::string & dpath,
                                                     const fitq_open_options & opt) {
    std::unique_ptr<fitq_file> f(new fitq_file());
    f->file_path_ = fpath;
    f->dir_path_  = dpath;
    f->mmap_      = std::move(mm);
    const uint8_t * base = f->mmap_->data();
    const uint64_t  fsize = f->mmap_->size();
    f->file_bytes_ = fsize;

    // §3.1: 16-byte preamble: magic "FITQ", u32 version=1, u64 H
    if (fsize < 16) {
        throw error(fpath + ": truncated FITQ container (< 16 bytes)");
    }
    if (std::memcmp(base, "FITQ", 4) != 0) {
        throw error(fpath + ": bad FITQ magic");
    }
    const uint32_t cver = read_pod<uint32_t>(base + 4);
    if (cver != 1u) {
        throw error(fpath + ": unsupported FITQ container version " + std::to_string(cver) + " (expected 1)");
    }
    uint64_t H = 0;
    std::memcpy(&H, base + 8, 8);
    if (H < 2 || H > fsize - 16) {
        throw error(fpath + ": invalid FITQ header length H=" + std::to_string(H));
    }
    if (((16ull + H) & 63ull) != 0ull) {
        throw error(fpath + ": FITQ header end (16 + H) is not 64-byte aligned");
    }

    // Minimal trailing ASCII space padding (< 64 bytes)
    const char * hptr = reinterpret_cast<const char *>(base + 16);
    uint64_t     pad  = 0;
    while (pad < H && hptr[H - 1 - pad] == ' ') {
        ++pad;
    }
    if (pad >= 64) {
        throw error(fpath + ": FITQ header has non-minimal space padding (" + std::to_string(pad) + " bytes)");
    }
    const uint64_t jlen = H - pad;
    if (jlen < 2 || hptr[0] != '{' || hptr[jlen - 1] != '}') {
        throw error(fpath + ": FITQ header JSON does not start with '{' and end with '}'");
    }

    f->payload_off_   = 16ull + H;
    f->payload_bytes_ = fsize - f->payload_off_;

    // Parse header JSON strictly (duplicate keys refused)
    fitq_json root = fitq_parse_json(hptr, (size_t) jlen, fpath);
    if (!root.is_obj()) {
        throw error(fpath + ": FITQ header root must be a JSON object");
    }

    // §4.1: exact top-level keys: format, meta, tensors, version
    {
        std::string why;
        const std::set<std::string> top_keys = {"format", "meta", "tensors", "version"};
        if (!check_exact_keys(root, top_keys, top_keys, why)) {
            throw error(fpath + ": FITQ header top level: " + why);
        }
    }
    const fitq_json * j_fmt  = root.get("format");
    const fitq_json * j_ver  = root.get("version");
    const fitq_json * j_meta = root.get("meta");
    const fitq_json * j_tens = root.get("tensors");
    if (!j_fmt->is_str() || j_fmt->s != "FITQ") {
        throw error(fpath + ": header format must be \"FITQ\"");
    }
    if (!j_ver->is_int() || j_ver->i != 1) {
        throw error(fpath + ": header version must be integer 1");
    }
    if (!j_meta->is_obj()) {
        throw error(fpath + ": header meta must be an object");
    }
    if (!j_tens->is_obj() || j_tens->obj.empty()) {
        throw error(fpath + ": header tensors must be a non-empty object");
    }

    // §4.2.1: snapshot, forbidden 1.0 keys (sizes, stats), integrity keys
    if (const fitq_json * j_snap = j_meta->get("snapshot")) {
        if (j_snap->is_str()) {
            f->snapshot_ = j_snap->s;
        }
    }
    if (j_meta->get("sizes") != nullptr) {
        throw error(fpath + ": 1.0 header must not carry meta.sizes");
    }
    if (j_meta->get("stats") != nullptr) {
        throw error(fpath + ": 1.0 header must not carry meta.stats");
    }

    // meta.partial check (§4.2.2)
    if (const fitq_json * j_part = j_meta->get("partial")) {
        if (!j_part->is_null() && !opt.allow_partial) {
            throw error(fpath + ": refusing partial FITQ file (meta.partial is set)");
        }
    }

    // meta.signature verification (§3.2, §4.2.1)
    const fitq_json * j_sig = j_meta->get("signature");
    if (!j_sig || !j_sig->is_str() || !is_hex64(j_sig->s)) {
        throw error(fpath + ": missing or malformed meta.signature");
    }
    f->signature_ = j_sig->s;
    {
        static const char needle[] = "\"signature\":\"";
        const size_t      nlen     = sizeof(needle) - 1;
        const std::string_view hv(hptr, (size_t) jlen);
        const size_t first = hv.find(needle);
        if (first == std::string_view::npos) {
            throw error(fpath + ": header text does not contain \"signature\":\"");
        }
        if (hv.find(needle, first + 1) != std::string_view::npos) {
            throw error(fpath + ": \"signature\":\" appears more than once in header text");
        }
        const size_t val_pos = first + nlen;
        if (val_pos + 65 > (size_t) jlen || hv[val_pos + 64] != '"' ||
            hv.substr(val_pos, 64) != f->signature_) {
            throw error(fpath + ": meta.signature does not match header bytes");
        }
        sha256_state st;
        st.update(hptr, val_pos);
        static const char z64[64] = {
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
            '0','0','0','0','0','0','0','0','0','0','0','0','0','0','0','0',
        };
        st.update(z64, 64);
        st.update(hptr + val_pos + 64, (size_t) jlen - (val_pos + 64));
        const std::string got = st.finish_hex();
        if (got != f->signature_) {
            throw error(fpath + ": meta.signature mismatch (computed " + got + ", stored " + f->signature_ + ")");
        }
    }

    // meta.tensor_sha256 & meta.weights_sha256 verification (§4.2.1)
    const fitq_json * j_tsha = j_meta->get("tensor_sha256");
    const fitq_json * j_wsha = j_meta->get("weights_sha256");
    if (!j_tsha || !j_tsha->is_obj()) {
        throw error(fpath + ": missing or malformed meta.tensor_sha256");
    }
    if (!j_wsha || !j_wsha->is_str() || !is_hex64(j_wsha->s)) {
        throw error(fpath + ": missing or malformed meta.weights_sha256");
    }
    f->weights_sha256_ = j_wsha->s;
    {
        sha256_state st;
        static const char p1[] = "{\"tensor_sha256\":";
        static const char p2[] = ",\"tensors\":";
        static const char p3[] = "}";
        st.update(p1, sizeof(p1) - 1);
        st.update(hptr + j_tsha->raw_begin, j_tsha->raw_end - j_tsha->raw_begin);
        st.update(p2, sizeof(p2) - 1);
        st.update(hptr + j_tens->raw_begin, j_tens->raw_end - j_tens->raw_begin);
        st.update(p3, sizeof(p3) - 1);
        const std::string got = st.finish_hex();
        if (got != f->weights_sha256_) {
            throw error(fpath + ": meta.weights_sha256 mismatch");
        }
    }
    if (j_tsha->obj.size() != j_tens->obj.size()) {
        throw error(fpath + ": meta.tensor_sha256 keys do not match tensors");
    }
    for (const auto & kv : j_tsha->obj) {
        if (!kv.second.is_str() || !is_hex64(kv.second.s) || j_tens->get(kv.first) == nullptr) {
            throw error(fpath + ": invalid meta.tensor_sha256 entry for \"" + kv.first + "\"");
        }
    }

    // meta.names (§4.2.3): required object with strictly the 4 non-empty string keys
    const fitq_json * j_names = j_meta->get("names");
    if (!j_names || !j_names->is_obj()) {
        throw error(fpath + ": missing or malformed meta.names");
    }
    {
        std::string why;
        const std::set<std::string> nk = {"embedding", "experts", "head", "layers"};
        if (!check_exact_keys(*j_names, nk, nk, why)) {
            throw error(fpath + ": meta.names: " + why);
        }
        auto get_nonempty = [&](const char * k) -> std::string {
            const fitq_json * v = j_names->get(k);
            if (!v || !v->is_str() || v->s.empty()) {
                throw error(fpath + ": meta.names." + k + " must be a non-empty string");
            }
            return v->s;
        };
        f->names_.embedding = get_nonempty("embedding");
        f->names_.experts   = get_nonempty("experts");
        f->names_.head      = get_nonempty("head");
        f->names_.layers    = get_nonempty("layers");
    }

    // meta.source_files (§4.2.1, §11.1): validate schema if present
    if (const fitq_json * j_sf = j_meta->get("source_files")) {
        if (!j_sf->is_obj()) {
            throw error(fpath + ": meta.source_files must be an object");
        }
        const std::set<std::string> sfk = {"bytes", "sha256"};
        for (const auto & kv : j_sf->obj) {
            if (!is_valid_source_filename(kv.first)) {
                throw error(fpath + ": meta.source_files has invalid file name \"" + kv.first + "\"");
            }
            if (!kv.second.is_obj()) {
                throw error(fpath + ": meta.source_files[\"" + kv.first + "\"] must be an object");
            }
            std::string why;
            if (!check_exact_keys(kv.second, sfk, sfk, why)) {
                throw error(fpath + ": meta.source_files[\"" + kv.first + "\"]: " + why);
            }
            const fitq_json * jb = kv.second.get("bytes");
            const fitq_json * js = kv.second.get("sha256");
            if (!jb->is_int() || jb->i < 0 || !js->is_str() || !is_hex64(js->s)) {
                throw error(fpath + ": meta.source_files[\"" + kv.first + "\"] has invalid bytes or sha256");
            }
            fitq_source_file sf;
            sf.name   = kv.first;
            sf.bytes  = (uint64_t) jb->i;
            sf.sha256 = js->s;
            f->source_files_[sf.name] = std::move(sf);
        }
    }

    // Parse all tensor records in code-point order of tensor name (§3.3)
    std::vector<size_t> torder(j_tens->obj.size());
    for (size_t i = 0; i < torder.size(); ++i) {
        torder[i] = i;
    }
    std::sort(torder.begin(), torder.end(),
              [&](size_t a, size_t b) { return j_tens->obj[a].first < j_tens->obj[b].first; });

    const uint8_t * payload_base = base + f->payload_off_;
    uint64_t        cur_off      = 0;
    bool            any_part     = false;

    f->records_.reserve(torder.size());
    for (size_t idx : torder) {
        const std::string & tname = j_tens->obj[idx].first;
        const fitq_json &   jrec  = j_tens->obj[idx].second;
        if (!jrec.is_obj()) {
            throw error(fpath + ": tensor \"" + tname + "\" is not an object");
        }
        const fitq_json * j_kind  = jrec.get("kind");
        const fitq_json * j_layer = jrec.get("layer");
        const fitq_json * j_role  = jrec.get("role");
        const fitq_json * j_shape = jrec.get("shape");
        const fitq_json * j_parts = jrec.get("parts");
        if (!j_kind || !j_kind->is_str() || !j_layer || !j_layer->is_int() || !j_role || !j_role->is_str() ||
            !j_shape || !j_shape->is_arr() || !j_parts || !j_parts->is_obj() || j_parts->obj.empty()) {
            throw error(fpath + ": tensor \"" + tname + "\" missing or malformed common keys");
        }

        fitq_record rec;
        rec.name  = tname;
        rec.layer = j_layer->i;
        rec.role  = j_role->s;
        rec.shape.reserve(j_shape->arr.size());
        for (const fitq_json & d : j_shape->arr) {
            if (!d.is_int() || d.i < 0) {
                throw error(fpath + ": tensor \"" + tname + "\" has invalid shape element");
            }
            rec.shape.push_back(d.i);
        }

        // Parse and layout-check parts in code-point order of part name
        std::vector<size_t> porder(j_parts->obj.size());
        for (size_t i = 0; i < porder.size(); ++i) {
            porder[i] = i;
        }
        std::sort(porder.begin(), porder.end(),
                  [&](size_t a, size_t b) { return j_parts->obj[a].first < j_parts->obj[b].first; });

        sha256_state part_sha;
        rec.parts.reserve(porder.size());
        for (size_t pidx : porder) {
            const std::string & pname = j_parts->obj[pidx].first;
            const fitq_json &   pval  = j_parts->obj[pidx].second;
            if (!pval.is_arr() || pval.arr.size() != 2 || !pval.arr[0].is_int() || !pval.arr[1].is_int() ||
                pval.arr[0].i < 0 || pval.arr[1].i <= 0) {
                throw error(fpath + ": tensor \"" + tname + "\" part \"" + pname + "\" has invalid [offset, nbytes]");
            }
            const uint64_t poff = (uint64_t) pval.arr[0].i;
            const uint64_t pnb  = (uint64_t) pval.arr[1].i;
            const uint64_t want = any_part ? align64(cur_off) : 0ull;
            if (poff != want) {
                throw error(fpath + ": tensor \"" + tname + "\" part \"" + pname + "\" at offset " +
                            std::to_string(poff) + ", expected " + std::to_string(want));
            }
            if (poff > f->payload_bytes_ || pnb > f->payload_bytes_ - poff) {
                throw error(fpath + ": tensor \"" + tname + "\" part \"" + pname + "\" extends past end of file");
            }
            if (opt.verify_payload_sha) {
                for (uint64_t g = cur_off; g < poff; ++g) {
                    if (payload_base[g] != 0u) {
                        throw error(fpath + ": non-zero gap byte before \"" + tname + "\" part \"" + pname + "\"");
                    }
                }
                part_sha.update(payload_base + poff, (size_t) pnb);
            }
            cur_off  = poff + pnb;
            any_part = true;
            rec.parts.push_back({pname, fitq_part{poff, pnb, payload_base + poff}});
        }

        if (opt.verify_payload_sha) {
            const std::string got  = part_sha.finish_hex();
            const std::string want = j_tsha->get(tname)->s;
            if (got != want) {
                throw error(fpath + ": tensor_sha256 mismatch for \"" + tname + "\"");
            }
        }

        // Parse kind-specific fields (unknown kind/code/dtype/extra-key/extra-part -> mark unknown per §11.1)
        const std::string & ks = j_kind->s;
        auto mark_unknown = [&](const std::string & reason) {
            rec.kind           = fitq_kind::unknown;
            rec.unknown_reason = reason;
            f->skipped_unknown_.push_back(tname + ": " + reason);
        };

        auto check_keys_for_kind = [&](const std::set<std::string> & extra_req,
                                       const std::set<std::string> & extra_opt) -> bool {
            std::set<std::string> allowed = {"kind", "layer", "role", "shape", "parts"};
            std::set<std::string> req     = {"kind", "layer", "role", "shape", "parts"};
            allowed.insert(extra_req.begin(), extra_req.end());
            allowed.insert(extra_opt.begin(), extra_opt.end());
            req.insert(extra_req.begin(), extra_req.end());
            for (const auto & kv : jrec.obj) {
                if (allowed.count(kv.first) == 0) {
                    mark_unknown("unknown record key \"" + kv.first + "\"");
                    return false;
                }
            }
            for (const std::string & rk : req) {
                if (jrec.get(rk) == nullptr) {
                    throw error(fpath + ": tensor \"" + tname + "\" missing required key \"" + rk + "\"");
                }
            }
            return true;
        };

        auto parse_rot_fields = [&]() {
            const fitq_json * jri = jrec.get("rot_in");
            const fitq_json * jro = jrec.get("rot_out");
            const fitq_json * jsi = jrec.get("sign_in");
            if (!jri->is_int() || jri->i < 1 || jri->i > INT32_MAX || !jro->is_int() || jro->i < 1 ||
                jro->i > INT32_MAX) {
                throw error(fpath + ": tensor \"" + tname + "\" has invalid rot_in/rot_out");
            }
            if (!jsi->is_null() && !jsi->is_str()) {
                throw error(fpath + ": tensor \"" + tname + "\" sign_in must be string or null");
            }
            rec.rot_in  = (int32_t) jri->i;
            rec.rot_out = (int32_t) jro->i;
            rec.sign_in = jsi->is_str() ? jsi->s : std::string();
        };

        auto parse_trellis_fields = [&]() -> bool {
            const fitq_json * jcode = jrec.get("code");
            const fitq_json * jeff  = jrec.get("effort");
            const fitq_json * junit = jrec.get("unit");
            const fitq_json * jcen  = jrec.get("centre");
            const fitq_json * jL    = jrec.get("L");
            const fitq_json * jkS   = jrec.get("kS");
            const fitq_json * jV    = jrec.get("V");
            if (!jcode->is_str() || !jeff->is_str()) {
                throw error(fpath + ": tensor \"" + tname + "\" code/effort must be strings");
            }
            int8_t c = FITQ_PLAIN8;
            if (!fitq_find_code(jcode->s, c)) {
                mark_unknown("unknown code type \"" + jcode->s + "\"");
                return false;
            }
            if (!junit->is_real() || !jcen->is_real()) {
                throw error(fpath + ": tensor \"" + tname + "\" unit/centre must be JSON reals");
            }
            if (!jL->is_int() || !jkS->is_int() || !jV->is_int()) {
                throw error(fpath + ": tensor \"" + tname + "\" L/kS/V must be integers");
            }
            const fitq_code_info * ci = fitq_code_spec(c);
            const double           u  = junit->f;
            if (!std::isfinite(u) || u <= 0.0 || (double) (float) u != u) {
                throw error(fpath + ": tensor \"" + tname + "\" unit is not finite, positive, and exact in FP32");
            }
            if (jcen->f != (double) ci->centre256 / 256.0 || jL->i != ci->L || jkS->i != ci->kS || jV->i != ci->V) {
                throw error(fpath + ": tensor \"" + tname + "\" redundant code fields (centre/L/kS/V) do not match " +
                            ci->name);
            }
            rec.code   = c;
            rec.unit   = (float) u;
            rec.centre = jcen->f;
            return true;
        };

        if (ks == "packed") {
            if (check_keys_for_kind({"code", "effort", "unit", "centre", "L", "kS", "V", "rot_in", "rot_out", "sign_in"},
                                    {})) {
                if (parse_trellis_fields()) {
                    parse_rot_fields();
                    rec.kind = fitq_kind::packed;
                    const std::set<std::string> wp = rec.rot_out > 1
                        ? std::set<std::string>{"out_signs", "s_row", "streams"}
                        : std::set<std::string>{"s_row", "streams"};
                    for (const auto & kv : rec.parts) {
                        if (wp.count(kv.first) == 0) {
                            mark_unknown("unknown part \"" + kv.first + "\"");
                            break;
                        }
                    }
                }
            }
        } else if (ks == "plain8") {
            if (check_keys_for_kind({"rot_in", "rot_out", "sign_in"}, {})) {
                parse_rot_fields();
                rec.kind   = fitq_kind::plain8;
                rec.code   = FITQ_PLAIN8;
                rec.unit   = 1.0f;
                rec.centre = 128.0;
                const std::set<std::string> wp = rec.rot_out > 1
                    ? std::set<std::string>{"out_signs", "s_row", "u8"}
                    : std::set<std::string>{"s_row", "u8"};
                for (const auto & kv : rec.parts) {
                    if (wp.count(kv.first) == 0) {
                        mark_unknown("unknown part \"" + kv.first + "\"");
                        break;
                    }
                }
            }
        } else if (ks == "int8row") {
            if (check_keys_for_kind({}, {})) {
                rec.kind   = fitq_kind::int8row;
                rec.code   = FITQ_PLAIN8;
                rec.centre = 128.0;
                const std::set<std::string> wp = {"scale", "u8"};
                for (const auto & kv : rec.parts) {
                    if (wp.count(kv.first) == 0) {
                        mark_unknown("unknown part \"" + kv.first + "\"");
                        break;
                    }
                }
            }
        } else if (ks == "packedrow") {
            if (check_keys_for_kind({"code", "effort", "unit", "centre", "L", "kS", "V"}, {})) {
                if (parse_trellis_fields()) {
                    rec.kind = fitq_kind::packedrow;
                    const std::set<std::string> wp = {"scale", "streams"};
                    for (const auto & kv : rec.parts) {
                        if (wp.count(kv.first) == 0) {
                            mark_unknown("unknown part \"" + kv.first + "\"");
                            break;
                        }
                    }
                }
            }
        } else if (ks == "exact") {
            if (check_keys_for_kind({"dtype"}, {})) {
                const fitq_json * jdt = jrec.get("dtype");
                if (!jdt->is_str()) {
                    throw error(fpath + ": tensor \"" + tname + "\" dtype must be a string");
                }
                fitq_dtype dt = fitq_dtype::none;
                if (!fitq_parse_dtype(jdt->s, dt)) {
                    mark_unknown("unknown dtype \"" + jdt->s + "\"");
                } else {
                    rec.kind  = fitq_kind::exact;
                    rec.dtype = dt;
                    const std::set<std::string> wp = {"data"};
                    for (const auto & kv : rec.parts) {
                        if (wp.count(kv.first) == 0) {
                            mark_unknown("unknown part \"" + kv.first + "\"");
                            break;
                        }
                    }
                }
            }
        } else if (ks == "signs") {
            if (check_keys_for_kind({"n", "block"}, {})) {
                const fitq_json * jn   = jrec.get("n");
                const fitq_json * jblk = jrec.get("block");
                if (!jn->is_int() || jn->i < 1 || !jblk->is_int() || jblk->i < 1 || jblk->i > INT32_MAX) {
                    throw error(fpath + ": signs tensor \"" + tname + "\" has invalid n/block");
                }
                rec.kind     = fitq_kind::signs;
                rec.sign_n   = jn->i;
                rec.sign_blk = (int32_t) jblk->i;
                const std::set<std::string> wp = {"bits"};
                for (const auto & kv : rec.parts) {
                    if (wp.count(kv.first) == 0) {
                        mark_unknown("unknown part \"" + kv.first + "\"");
                        break;
                    }
                }
            }
        } else {
            mark_unknown("unknown kind \"" + ks + "\"");
        }

        f->rec_index_[rec.name] = f->records_.size();
        f->records_.push_back(std::move(rec));
    }

    if (cur_off != f->payload_bytes_) {
        throw error(fpath + ": payload size mismatch (last part ends at " + std::to_string(cur_off) +
                    ", payload is " + std::to_string(f->payload_bytes_) + " bytes)");
    }

    f->meta_ = std::move(*const_cast<fitq_json *>(j_meta));

    // When full verification is requested, validate every known record's shape, rotation, and payload values now.
    if (opt.verify_payload_sha) {
        for (const fitq_record & rec : f->records_) {
            if (rec.kind != fitq_kind::unknown) {
                f->validate_record(rec, true);
            }
        }
    }

    return f;
}

void fitq_file::validate_record(const fitq_record & rec, bool check_payload_values) const {
    const std::string prefix = file_path_ + ": tensor \"" + rec.name + "\": ";
    if (rec.kind == fitq_kind::unknown) {
        throw error(prefix + "unsupported record (" + rec.unknown_reason + ")");
    }

    auto check_unused_sign_bits = [&](const fitq_part * pt, int64_t n_bits, const char * what) {
        const uint64_t want_bytes = 4ull * (uint64_t) ((n_bits + 31) / 32);
        if (!pt || pt->nbytes != want_bytes) {
            throw error(prefix + what + " part missing or wrong byte size");
        }
        if (check_payload_values) {
            const int32_t rem = (int32_t) (n_bits & 31);
            if (rem != 0) {
                const uint32_t last = read_pod<uint32_t>(pt->ptr + want_bytes - 4);
                if ((last >> rem) != 0u) {
                    throw error(prefix + what + " has non-zero unused high bits");
                }
            }
        }
    };

    auto check_scales = [&](const fitq_part * pt, int64_t n_rows, const char * what) {
        const uint64_t want_bytes = (uint64_t) n_rows * 2ull;
        if (!pt || pt->nbytes != want_bytes) {
            throw error(prefix + what + " part missing or wrong byte size");
        }
        if (check_payload_values) {
            for (int64_t r = 0; r < n_rows; ++r) {
                if (!fp16_finite_nonzero(read_pod<uint16_t>(pt->ptr + (uint64_t) r * 2ull))) {
                    throw error(prefix + what + " contains zero or non-finite fp16 scale at row " + std::to_string(r));
                }
            }
        }
    };

    auto check_rot = [&](int64_t N, int64_t K) {
        if (!is_pow2(rec.rot_in) || K % rec.rot_in != 0) {
            throw error(prefix + "rot_in=" + std::to_string(rec.rot_in) + " is not a power of 2 dividing K=" +
                        std::to_string(K));
        }
        if (!is_pow2(rec.rot_out) || N % rec.rot_out != 0) {
            throw error(prefix + "rot_out=" + std::to_string(rec.rot_out) + " is not a power of 2 dividing N=" +
                        std::to_string(N));
        }
        if (rec.rot_out > 128) {
            throw error(prefix + "rot_out=" + std::to_string(rec.rot_out) + " exceeds maximum supported block size 128");
        }
        if (rec.rot_in == 1) {
            if (!rec.sign_in.empty()) {
                throw error(prefix + "sign_in must be null when rot_in=1");
            }
        } else {
            if (rec.sign_in.empty()) {
                throw error(prefix + "sign_in must be non-null when rot_in>1");
            }
            const fitq_record * sr = record(rec.sign_in);
            if (!sr || sr->kind != fitq_kind::signs) {
                throw error(prefix + "sign_in \"" + rec.sign_in + "\" does not name a signs record");
            }
            validate_record(*sr, check_payload_values);
            if (sr->sign_n != K || sr->sign_blk != rec.rot_in) {
                throw error(prefix + "sign_in \"" + rec.sign_in + "\" (n=" + std::to_string(sr->sign_n) +
                            ", block=" + std::to_string(sr->sign_blk) + ") does not match K=" + std::to_string(K) +
                            ", rot_in=" + std::to_string(rec.rot_in));
            }
        }
        if (rec.rot_out > 1) {
            check_unused_sign_bits(rec.part("out_signs"), N, "out_signs");
        } else if (rec.part("out_signs") != nullptr) {
            throw error(prefix + "out_signs must be absent when rot_out=1");
        }
    };

    switch (rec.kind) {
        case fitq_kind::packed: {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 || (rec.shape[0] & 15) != 0 ||
                (rec.shape[1] & 15) != 0) {
                throw error(prefix + "packed matrix shape must be [N, K] with positive multiples of 16");
            }
            const int64_t          N  = rec.shape[0];
            const int64_t          K  = rec.shape[1];
            const fitq_code_info * ci = fitq_code_spec(rec.code);
            if (!ci) {
                throw error(prefix + "invalid code");
            }
            std::string why;
            const std::set<std::string> wp = rec.rot_out > 1
                ? std::set<std::string>{"out_signs", "s_row", "streams"}
                : std::set<std::string>{"s_row", "streams"};
            if (!check_exact_parts(rec, wp, why)) {
                throw error(prefix + why);
            }
            check_rot(N, K);
            check_scales(rec.part("s_row"), N, "s_row");
            uint64_t ntiles = 0, want_bytes = 0;
            if (mul_overflow_u64((uint64_t) (N / 16), (uint64_t) (K / 16), ntiles) ||
                mul_overflow_u64(ntiles, (uint64_t) ci->W * 4ull, want_bytes) ||
                rec.part("streams")->nbytes != want_bytes) {
                throw error(prefix + "streams part size does not match shape and code");
            }
            break;
        }
        case fitq_kind::plain8: {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 || (rec.shape[0] & 15) != 0 ||
                (rec.shape[1] & 15) != 0) {
                throw error(prefix + "plain8 matrix shape must be [N, K] with positive multiples of 16");
            }
            const int64_t N = rec.shape[0];
            const int64_t K = rec.shape[1];
            std::string   why;
            const std::set<std::string> wp = rec.rot_out > 1
                ? std::set<std::string>{"out_signs", "s_row", "u8"}
                : std::set<std::string>{"s_row", "u8"};
            if (!check_exact_parts(rec, wp, why)) {
                throw error(prefix + why);
            }
            check_rot(N, K);
            check_scales(rec.part("s_row"), N, "s_row");
            uint64_t want_bytes = 0;
            if (mul_overflow_u64((uint64_t) N, (uint64_t) K, want_bytes) || rec.part("u8")->nbytes != want_bytes) {
                throw error(prefix + "u8 part size does not match shape");
            }
            break;
        }
        case fitq_kind::int8row: {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0) {
                throw error(prefix + "int8row shape must be [R, d] with positive dims");
            }
            std::string why;
            if (!check_exact_parts(rec, {"scale", "u8"}, why)) {
                throw error(prefix + why);
            }
            const int64_t R = rec.shape[0];
            const int64_t d = rec.shape[1];
            check_scales(rec.part("scale"), R, "scale");
            uint64_t want_bytes = 0;
            if (mul_overflow_u64((uint64_t) R, (uint64_t) d, want_bytes) || rec.part("u8")->nbytes != want_bytes) {
                throw error(prefix + "u8 part size does not match shape");
            }
            break;
        }
        case fitq_kind::packedrow: {
            if (rec.shape.size() != 2 || rec.shape[0] <= 0 || rec.shape[1] <= 0 || (rec.shape[1] & 31) != 0) {
                throw error(prefix + "packedrow shape must be [R, d] with d positive multiple of 32");
            }
            std::string why;
            if (!check_exact_parts(rec, {"scale", "streams"}, why)) {
                throw error(prefix + why);
            }
            const int64_t          R      = rec.shape[0];
            const int32_t          d      = (int32_t) rec.shape[1];
            const fitq_code_info * ci     = fitq_code_spec(rec.code);
            const uint32_t         stride = fitq_packedrow_stride_words(rec.code, d);
            check_scales(rec.part("scale"), R, "scale");
            uint64_t want_bytes = 0;
            if (mul_overflow_u64((uint64_t) R, (uint64_t) stride * 4ull, want_bytes) ||
                rec.part("streams")->nbytes != want_bytes) {
                throw error(prefix + "streams part size does not match shape and code");
            }
            if (check_payload_values) {
                const int32_t rem = d % 256;
                if (rem > 0) {
                    const uint32_t  tail_off_words = (uint32_t) (d / 256) * (uint32_t) ci->W;
                    const uint32_t  tail_words     = fitq_ring_words(rec.code, rem);
                    const uint8_t * sptr           = rec.part("streams")->ptr;
                    std::vector<uint32_t> tbuf(tail_words);
                    for (int64_t r = 0; r < R; ++r) {
                        const uint8_t * p = sptr + ((uint64_t) r * stride + tail_off_words) * 4ull;
                        std::memcpy(tbuf.data(), p, (size_t) tail_words * 4);
                        if (!fitq_check_pad_bits(rec.code, tbuf.data(), rem)) {
                            throw error(prefix + "non-zero pad bit in packedrow tail piece at row " +
                                        std::to_string(r));
                        }
                    }
                }
            }
            break;
        }
        case fitq_kind::exact: {
            std::string why;
            if (!check_exact_parts(rec, {"data"}, why)) {
                throw error(prefix + why);
            }
            uint64_t nel = 1;
            for (int64_t d : rec.shape) {
                if (d < 0 || mul_overflow_u64(nel, (uint64_t) d, nel)) {
                    throw error(prefix + "exact shape element count overflow");
                }
            }
            uint64_t want_bytes = 0;
            if (mul_overflow_u64(nel, (uint64_t) fitq_dtype_size(rec.dtype), want_bytes) ||
                rec.part("data")->nbytes != want_bytes) {
                throw error(prefix + "data part size does not match shape and dtype");
            }
            if (check_payload_values && rec.dtype == fitq_dtype::BOOL) {
                const uint8_t * p = rec.part("data")->ptr;
                for (uint64_t i = 0; i < nel; ++i) {
                    if (p[i] > 1u) {
                        throw error(prefix + "BOOL tensor contains invalid byte " + std::to_string((int) p[i]));
                    }
                }
            }
            break;
        }
        case fitq_kind::signs: {
            if (rec.shape.size() != 1 || rec.shape[0] != rec.sign_n || rec.sign_n < 1) {
                throw error(prefix + "signs shape must be [n] matching n>=1");
            }
            if (!is_pow2(rec.sign_blk) || rec.sign_n % rec.sign_blk != 0) {
                throw error(prefix + "signs block=" + std::to_string(rec.sign_blk) +
                            " is not a power of 2 dividing n=" + std::to_string(rec.sign_n));
            }
            std::string why;
            if (!check_exact_parts(rec, {"bits"}, why)) {
                throw error(prefix + why);
            }
            check_unused_sign_bits(rec.part("bits"), rec.sign_n, "bits");
            break;
        }
        case fitq_kind::unknown:
            break;
    }
}

bool fitq_file::verify_sibling_bytes(const std::string & filename, const std::string & bytes) const {
    auto it = source_files_.find(filename);
    if (it == source_files_.end()) {
        return false;
    }
    if (bytes.size() != it->second.bytes) {
        throw error(file_path_ + ": source file \"" + filename + "\" size mismatch (" +
                    std::to_string(bytes.size()) + " vs " + std::to_string(it->second.bytes) + ")");
    }
    sha256_state st;
    if (!bytes.empty()) {
        st.update(reinterpret_cast<const uint8_t *>(bytes.data()), bytes.size());
    }
    const std::string got = st.finish_hex();
    if (got != it->second.sha256) {
        throw error(file_path_ + ": source file \"" + filename + "\" sha256 mismatch");
    }
    return true;
}

bool fitq_file::verify_sibling_file(const std::string & filename, const std::string & full_path) const {
    auto it = source_files_.find(filename);
    if (it == source_files_.end()) {
        return false;
    }
    std::FILE * fp = nullptr;
#ifdef _WIN32
    {
        const std::wstring wp = widen_utf8(full_path);
        fp                    = wp.empty() ? nullptr : _wfopen(wp.c_str(), L"rb");
    }
#else
    fp = std::fopen(full_path.c_str(), "rb");
#endif
    if (!fp) {
        throw error(file_path_ + ": listed source file \"" + filename + "\" is missing at " + full_path);
    }
    sha256_state st;
    uint8_t      buf[65536];
    uint64_t     total = 0;
    for (;;) {
        const size_t nr = std::fread(buf, 1, sizeof(buf), fp);
        if (nr > 0) {
            st.update(buf, nr);
            total += nr;
        }
        if (nr < sizeof(buf)) {
            break;
        }
    }
    std::fclose(fp);
    if (total != it->second.bytes) {
        throw error(file_path_ + ": source file \"" + filename + "\" size mismatch (" + std::to_string(total) +
                    " vs " + std::to_string(it->second.bytes) + ")");
    }
    const std::string got = st.finish_hex();
    if (got != it->second.sha256) {
        throw error(file_path_ + ": source file \"" + filename + "\" sha256 mismatch");
    }
    return true;
}

void fitq_file::check_drafter_for(const fitq_file & target) const {
    const fitq_json * jd = meta_.get("drafter");
    if (!jd || !jd->is_obj()) {
        throw error(file_path_ + ": not a FITQ drafter file (missing meta.drafter)");
    }
    const fitq_json * jt = jd->get("target");
    if (!jt || !jt->is_obj()) {
        throw error(file_path_ + ": malformed meta.drafter.target");
    }
    const fitq_json * d_mt   = jt->get("model_type");
    const fitq_json * d_csha = jt->get("config_sha256");
    if (!d_mt || !d_mt->is_str() || d_mt->s.empty() || !d_csha || !d_csha->is_str() || !is_hex64(d_csha->s)) {
        throw error(file_path_ + ": drafter target missing valid model_type or config_sha256");
    }
    const fitq_json * tm     = target.meta().get("model");
    const fitq_json * t_mt   = tm ? tm->get("model_type") : nullptr;
    const fitq_json * t_csha = tm ? tm->get("config_sha256") : nullptr;
    if (!t_mt || !t_mt->is_str() || t_mt->s != d_mt->s) {
        throw error(file_path_ + ": drafter target model_type \"" + d_mt->s + "\" does not match target");
    }
    if (!t_csha || !t_csha->is_str() || t_csha->s != d_csha->s) {
        throw error(file_path_ + ": drafter target config_sha256 does not match target");
    }
    if (const fitq_json * d_wsha = jt->get("weights_sha256")) {
        if (!d_wsha->is_null()) {
            if (!d_wsha->is_str() || !is_hex64(d_wsha->s)) {
                throw error(file_path_ + ": malformed meta.drafter.target.weights_sha256");
            }
            if (d_wsha->s != target.weights_sha256()) {
                throw error(file_path_ + ": pinned drafter weights_sha256 does not match target");
            }
        }
    }
}

fitq_matrix_desc fitq_file::make_matrix_desc(const fitq_record & rec) const {
    if (rec.kind != fitq_kind::packed && rec.kind != fitq_kind::plain8) {
        throw error(file_path_ + ": tensor \"" + rec.name + "\" is not a packed or plain8 matrix");
    }
    validate_record(rec, false);
    fitq_matrix_desc d;
    d.code      = rec.code;
    d.rot_in    = rec.rot_in;
    d.rot_out   = rec.rot_out;
    d.n_out     = rec.shape[0];
    d.raw_n_out = rec.shape[0];
    d.n_in      = rec.shape[1];
    d.unit      = rec.unit;
    d.centre256 = rec.kind == fitq_kind::plain8 ? 32768 : fitq_code_spec(rec.code)->centre256;

    const fitq_part * p_str = rec.kind == fitq_kind::plain8 ? rec.part("u8") : rec.part("streams");
    const fitq_part * p_sr  = rec.part("s_row");
    const fitq_part * p_os  = rec.part("out_signs");

    d.streams       = p_str->ptr;
    d.streams_bytes = p_str->nbytes;
    d.s_row         = reinterpret_cast<const uint16_t *>(p_sr->ptr);
    d.out_signs     = p_os != nullptr ? reinterpret_cast<const uint32_t *>(p_os->ptr) : nullptr;
    if (!rec.sign_in.empty()) {
        const fitq_record * srec = record(rec.sign_in);
        d.in_signs               = reinterpret_cast<const uint32_t *>(srec->part("bits")->ptr);
    }

    rec.span(d.span_base, d.span_bytes);
    uint64_t lo = UINT64_MAX;
    for (const auto & kv : rec.parts) {
        if (kv.second.offset < lo) {
            lo = kv.second.offset;
        }
    }
    if (lo != UINT64_MAX) {
        d.span_off  = payload_off_ + lo;
        d.file_path = &file_path_;
    }
    d.off_streams   = (uint64_t) (p_str->ptr - d.span_base);
    d.off_s_row     = (uint64_t) (p_sr->ptr - d.span_base);
    d.off_out_signs = p_os != nullptr ? (uint64_t) (p_os->ptr - d.span_base) : UINT64_MAX;
    return d;
}

}  // namespace q4
