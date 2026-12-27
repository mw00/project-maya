// src/ds4/ds4_fitq_format.hpp - FITQ 1.0 format primitives for maya-ds4 (DeepSeek-V4.1-Flash).
//
// Self-contained portable C++20 header covering:
//   - FITQ 1.0 code tables (plain8, t2, t2p5, t3, t3p5, t4, t5, t6)
//   - Exact ring/tile u8 decoder, int8row & packedrow table decoders
//   - Orthonormal Sylvester FWHT and sign-flip helpers (matching FITQ 1.0 §6-7)
//   - GPU/host descriptors for packed/plain8 matrices and routed experts
//   - On-the-fly F32 -> MXFP4 quantizer (used to compact exact-F32 MTP experts onto GPU 0)
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace maya::ds4::fitq {

// x3::Mat::fmt / x3::ExpertLayout::fmt tag for FITQ 1.0 weights in maya-ds4
// (0 = EXL3, 1 = BF16, 2 = MXFP4/GGUF experts, 3 = Q8_0, 4 = GG low-bit dense, 5 = FITQ 1.0)
constexpr int kFmtFITQ = 5;

// FITQ 1.0 stream code ids. Any other id is refused when a pack is loaded (FitqPackIndex::load), and the kernels'
// dispatch traps on it instead of decoding it as another code.
enum Code : int8_t { kPlain8 = -1, kT2 = 0, kT2p5 = 1, kT3 = 2, kT3p5 = 3, kT4 = 4, kT5 = 5, kT6 = 6, kNCodes = 7 };

// Per-code geometry and reconstruction parameters (FITQ 1.0 specification)
struct CodeInfo {
    const char* name;
    int         W;              // u32 words per 16x16 tile (256 values)
    int         kS;             // total bits per step
    int         L;              // state window bits (32 or 24)
    int         V;              // values per step (4)
    int         bits_x2;        // 2 * nominal bpw (4..12)
    int         kS_c;           // coarse bits per step (0 for monolithic SyAv)
    int         fine_bits;      // uncoded fine bits per weight (0 for monolithic)
    uint32_t    sc;             // coarse scale multiplier
    uint32_t    delta;          // fine scale multiplier
    bool        is_q2;          // true for Q2 coarse (t3p5), false for Q3 (t4..t6)
    int32_t     centre256;      // exact centre * 256
    int32_t     centre_s8_256;  // (centre - 128) * 256
    float       centre;         // centre256 / 256.0f
};

constexpr uint32_t kSyAvM = 0x87878787u;
constexpr uint32_t kSyAvK[4]  = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
constexpr uint32_t kSplitK0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constexpr uint32_t kSplitK1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

constexpr CodeInfo make_code_info(const char* name, int bits_x2, int L, int kS, int W, int32_t c256,
                                  int kS_c = 0, int fb = 0, bool q2 = false, uint32_t sc = 0u, uint32_t delta = 0u) {
    return CodeInfo{name, W, kS, L, 4, bits_x2, kS_c, fb, sc, delta, q2, c256, c256 - 32768, float(c256) * (1.0f / 256.0f)};
}

constexpr CodeInfo kCodes[kNCodes] = {
    make_code_info("t2",    4, 32,  8, 16, 32347),
    make_code_info("t2p5",  5, 32, 10, 20, 32347),
    make_code_info("t3",    6, 32, 12, 24, 32347),
    make_code_info("t3p5",  7, 24, 14, 28,  5376, 6, 2, true,  1u, 4u),
    make_code_info("t4",    8, 32, 16, 32,  7296, 8, 2, false, 1u, 4u),
    make_code_info("t5",   10, 32, 20, 40, 29312, 8, 3, false, 4u, 7u),
    make_code_info("t6",   12, 32, 24, 48, 28800, 8, 4, false, 4u, 3u),
};

inline const CodeInfo* code_spec(int8_t code) {
    return (code >= 0 && code < kNCodes) ? &kCodes[code] : nullptr;
}

// A code id this build reads: plain8 or one of kCodes.
inline bool code_known(int8_t code) { return code == kPlain8 || code_spec(code) != nullptr; }

inline bool find_code(const std::string& name, int8_t& out) {
    if (name == "plain8" || name == "FITQ_PLAIN8") {
        out = kPlain8;
        return true;
    }
    for (int8_t i = 0; i < kNCodes; ++i) {
        if (name == kCodes[i].name) {
            out = i;
            return true;
        }
    }
    if (name == "FITQ_T2")   { out = kT2;   return true; }
    if (name == "FITQ_T2P5") { out = kT2p5; return true; }
    if (name == "FITQ_T3")   { out = kT3;   return true; }
    if (name == "FITQ_T3P5") { out = kT3p5; return true; }
    if (name == "FITQ_T4")   { out = kT4;   return true; }
    if (name == "FITQ_T5")   { out = kT5;   return true; }
    if (name == "FITQ_T6")   { out = kT6;   return true; }
    return false;
}

inline const char* code_name(int8_t code) {
    if (code == kPlain8) return "plain8";
    const CodeInfo* ci = code_spec(code);
    return ci ? ci->name : "?";
}

inline size_t tile_bytes(int8_t code) {
    const CodeInfo* ci = code_spec(code);
    return ci ? (size_t) ci->W * 4u : 0u;
}

// Bytes of one 16-row strip of width K (multiple of 16)
inline size_t strip_bytes(int8_t code, int64_t K) {
    if (code == kPlain8) return (size_t) K * 16u;
    return (size_t) (K / 16) * tile_bytes(code);
}

// Total stream bytes for [N, K] (N, K multiples of 16)
inline size_t streams_bytes(int8_t code, int64_t N, int64_t K) {
    if (code == kPlain8) return (size_t) N * (size_t) K;
    return (size_t) (N / 16) * strip_bytes(code, K);
}

inline uint32_t ring_words(int8_t code, int32_t n_vals) {
    const CodeInfo* ci = code_spec(code);
    if (!ci || n_vals <= 0 || (n_vals & 31) != 0) return 0;
    const int64_t n_steps = n_vals / ci->V;
    return (uint32_t) ((n_steps * ci->kS + 31) / 32);
}

inline uint32_t packedrow_stride_words(int8_t code, int32_t d) {
    const CodeInfo* ci = code_spec(code);
    if (!ci || d <= 0 || (d & 31) != 0) return 0;
    const uint32_t full = (uint32_t) (d / 256) * (uint32_t) ci->W;
    const int32_t  rem  = d % 256;
    return full + (rem > 0 ? ring_words(code, rem) : 0u);
}

inline size_t align64(size_t v) { return (v + 63u) & ~size_t{63}; }

// Exact IEEE-754 FP16 -> FP32 conversion (host-portable)
inline float fp16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    uint32_t       e = (h >> 10) & 0x1Fu;
    uint32_t       m = h & 0x03FFu;
    uint32_t       u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            int shift = 1;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                ++shift;
            }
            m &= 0x03FFu;
            u = s | ((uint32_t) (127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + (127 - 15)) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

// Exact 1/sqrt(block) for power-of-2 block (bit-exact with FITQ 1.0)
inline float inv_sqrt_pow2(int32_t block) {
    int32_t exp2 = 0;
    while ((1 << exp2) < block) ++exp2;
    const uint32_t mant = (exp2 & 1) ? 0x3f3504f3u : 0x3f800000u;
    const uint32_t raw  = mant - (static_cast<uint32_t>(exp2 >> 1) << 23);
    float val = 0.0f;
    std::memcpy(&val, &raw, sizeof(val));
    return val;
}

inline uint32_t read_msb_bits(const uint32_t* words, int32_t bit_pos, int32_t nbits) {
    const uint64_t w0 = words[bit_pos >> 5];
    const int32_t  sh = bit_pos & 31;
    const uint64_t w1 = (sh + nbits > 32) ? static_cast<uint64_t>(words[(bit_pos >> 5) + 1]) : 0ull;
    const uint64_t v  = ((w0 << 32) | w1) >> (64 - sh - nbits);
    return (nbits == 32) ? static_cast<uint32_t>(v) : static_cast<uint32_t>(v & ((1ull << nbits) - 1ull));
}

inline uint32_t circular_window(const uint32_t* words, int32_t ring_bits, int32_t end_bit, int32_t win_bits) {
    if (end_bit >= win_bits) return read_msb_bits(words, end_bit - win_bits, win_bits);
    const int32_t tail = win_bits - end_bit;
    return (read_msb_bits(words, ring_bits - tail, tail) << end_bit) | read_msb_bits(words, 0, end_bit);
}

inline uint32_t syav_step(uint32_t state, int32_t step) {
    const uint32_t prod = state * kSyAvK[step & 3];
    return prod + ((prod & kSyAvM) * 0x11u);
}

inline uint32_t split_coarse(uint32_t state, int32_t step, bool q2) {
    const uint32_t p0 = state * kSplitK0[step & 3];
    const uint32_t base = (p0 & 0x0F0F0F0Fu) + ((p0 >> 4) & 0x0F0F0F0Fu);
    return q2 ? base : (base + ((state * kSplitK1[step & 3]) & 0x0F0F0F0Fu));
}

inline uint32_t split_fine(const uint32_t* wf, int32_t step, int fine_bits) {
    if (fine_bits == 2) return (wf[step >> 2] >> ((step & 3) << 1)) & 0x03030303u;
    if (fine_bits == 4) return (wf[step >> 1] >> ((step & 1) << 2)) & 0x0F0F0F0Fu;
    const uint32_t* grp = wf + 3 * (step >> 3);
    const int32_t   sub = step & 7;
    if (sub < 6) return (grp[sub >> 1] >> ((sub & 1) ? 3 : 0)) & 0x07070707u;
    if (sub == 6) return ((grp[0] >> 6) & 0x03030303u) | ((grp[1] >> 4) & 0x04040404u);
    return ((grp[1] >> 7) & 0x01010101u) | ((grp[2] >> 5) & 0x06060606u);
}

// Exact FITQ 1.0 ring decoder: words -> out_q[0..n_vals-1] (uint8)
inline void decode_ring_u8(int8_t code, const uint32_t* words, int32_t n_vals, uint8_t* out_q) {
    const CodeInfo* ci = code_spec(code);
    if (!ci || !words || !out_q || n_vals <= 0 || (n_vals & 31) != 0) return;
    const int32_t n_steps = n_vals / 4;
    const int32_t ring_bits = n_steps * (ci->fine_bits > 0 ? ci->kS_c : ci->kS);
    const uint32_t* wf = (ci->fine_bits > 0) ? (words + (ring_bits + 31) / 32) : nullptr;
    for (int32_t t = 0; t < n_steps; ++t) {
        const int32_t  end_bit = (t + 1) * (ci->fine_bits > 0 ? ci->kS_c : ci->kS);
        const uint32_t x       = circular_window(words, ring_bits, end_bit, ci->L);
        const uint32_t packed  = (ci->fine_bits > 0)
                                     ? (split_coarse(x, t, ci->is_q2) * ci->sc + split_fine(wf, t, ci->fine_bits) * ci->delta)
                                     : syav_step(x, t);
        std::memcpy(out_q + 4 * t, &packed, 4);
    }
}

inline void decode_tile_u8(int8_t code, const uint32_t* words, uint8_t out_q[256]) {
    decode_ring_u8(code, words, 256, out_q);
}

inline void decode_int8row_f32(const uint8_t* row_u8, uint16_t scale_f16, int32_t d, float* dst) {
    const float sc = fp16_to_f32(scale_f16);
    for (int32_t i = 0; i < d; ++i) dst[i] = sc * (float) ((int32_t) row_u8[i] - 128);
}

inline void decode_packedrow_f32(int8_t code, const uint32_t* row_words, uint16_t scale_f16, float unit,
                                 int32_t d, float* dst) {
    const CodeInfo* ci = code_spec(code);
    if (!ci) return;
    const float     s_row  = fp16_to_f32(scale_f16);
    const float     centre = ci->centre;
    const uint32_t* p      = row_words;
    uint8_t         qbuf[256];
    int32_t         o = 0;
    for (int32_t full = d / 256; full > 0; --full) {
        decode_ring_u8(code, p, 256, qbuf);
        for (int32_t i = 0; i < 256; ++i) dst[o + i] = ((float) qbuf[i] - centre) * unit * s_row;
        p += ci->W;
        o += 256;
    }
    const int32_t rem = d % 256;
    if (rem > 0) {
        decode_ring_u8(code, p, rem, qbuf);
        for (int32_t i = 0; i < rem; ++i) dst[o + i] = ((float) qbuf[i] - centre) * unit * s_row;
    }
}

inline void fwht_f32(float* x, int64_t n, int32_t block) {
    if (block <= 1) return;
    const float scale = inv_sqrt_pow2(block);
    for (float* seg = x; seg < x + n; seg += block) {
        for (int32_t span = 2; span <= block; span <<= 1) {
            const int32_t half = span >> 1;
            for (int32_t off = 0; off < block; off += span) {
                float* lo = seg + off;
                float* hi = lo + half;
                for (int32_t k = 0; k < half; ++k) {
                    const float a = lo[k], b = hi[k];
                    lo[k] = a + b;
                    hi[k] = a - b;
                }
            }
        }
        for (int32_t k = 0; k < block; ++k) seg[k] *= scale;
    }
}

inline void apply_signs_f32(float* x, int64_t n, const uint32_t* signs, int64_t bit_off = 0) {
    if (!signs) return;
    for (int64_t i = 0; i < n; ++i) {
        const int64_t b = bit_off + i;
        if ((signs[b >> 5] >> (b & 31)) & 1u) x[i] = -x[i];
    }
}

// Device/host descriptor for one FITQ matrix (pointed to by x3::Mat::raw when m.fmt == kFmtFITQ).
// All pointers are device pointers on GPU (or host pointers on CPU).
struct FitqMatDesc {
    const uint8_t*  streams   = nullptr;   // packed tiles [N/16][K/16][W*4 B] or plain8 [N][K] u8
    const uint16_t* s_row     = nullptr;   // FP16[N]
    const uint32_t* in_signs  = nullptr;   // uint32[K/32] or nullptr when rot_in <= 1
    const uint32_t* out_signs = nullptr;   // uint32[N/32] or nullptr when rot_out <= 1
    int32_t         n         = 0;         // output rows (multiple of 16)
    int32_t         k         = 0;         // input cols (multiple of 16)
    int32_t         rot_in    = 1;         // power of 2 dividing k (1..4096)
    int32_t         rot_out   = 1;         // power of 2 dividing n (1..128)
    int8_t          code      = kPlain8;   // kPlain8 (-1) or kT2..kT6 (0..6)
    float           unit      = 1.0f;      // 1.0f for plain8
    int32_t         centre256 = 32768;     // centre * 256 (32768 for plain8)
    int32_t         in_bit_off  = 0;       // bit offset into in_signs (multiple of 32)
    int32_t         out_bit_off = 0;       // bit offset into out_signs (multiple of 32)
    const uint8_t*  streams_hi  = nullptr; // optional second-half streams (NUMA-split down: strips >= split_strip)
    int32_t         split_strip = 0;
};

// Contiguous blob layout for one routed FITQ expert (in VRAM or host RAM):
//   Role 0 = gate [FF, D], Role 1 = up [FF, D], Role 2 = down [D, FF].
//   Each role has: streams, s_row, out_signs (if rot_out > 1), in_signs (optional per-expert, e.g. down).
//   gate & up typically share one per-layer in_signs pointer (shared_gu_in_signs).
struct FitqExpertLayout {
    int8_t          code[3]       = {kT3, kT3, kT3};
    int32_t         rot_in[3]     = {1024, 1024, 128};
    int32_t         rot_out[3]    = {128, 128, 128};
    float           unit[3]       = {1.0f, 1.0f, 1.0f};
    int32_t         centre256[3]  = {32347, 32347, 32347};
    size_t          off_streams[3]   = {0, 0, 0};
    size_t          off_s_row[3]     = {0, 0, 0};
    size_t          off_out_signs[3] = {0, 0, 0};  // ~0ULL if no out_signs
    size_t          off_in_signs[3]  = {0, 0, 0};  // ~0ULL if shared or rot_in <= 1
    const uint32_t* shared_in_signs[3] = {nullptr, nullptr, nullptr};  // device ptr (or host ptr on CPU)
    size_t          blob_bytes    = 0;
};

// Compute contiguous 64-byte-aligned blob layout for a FITQ routed expert of dimensions (D, FF).
inline FitqExpertLayout make_expert_layout(int D, int FF, const int8_t code[3], const int32_t rot_in[3],
                                           const int32_t rot_out[3], const float unit[3], const int32_t centre256[3],
                                           const bool has_per_expert_in_signs[3]) {
    FitqExpertLayout l{};
    size_t off = 0;
    const int nr[3] = {FF, FF, D};
    const int kr[3] = {D, D, FF};
    for (int r = 0; r < 3; ++r) {
        l.code[r]      = code[r];
        l.rot_in[r]    = rot_in[r];
        l.rot_out[r]   = rot_out[r];
        l.unit[r]      = unit[r];
        l.centre256[r] = centre256[r];
        off = align64(off);
        l.off_streams[r] = off;
        off += streams_bytes(code[r], nr[r], kr[r]);
        off = align64(off);
        l.off_s_row[r] = off;
        off += (size_t) nr[r] * sizeof(uint16_t);
        if (rot_out[r] > 1) {
            off = align64(off);
            l.off_out_signs[r] = off;
            off += (size_t) ((nr[r] + 31) / 32) * sizeof(uint32_t);
        } else {
            l.off_out_signs[r] = ~size_t{0};
        }
        if (rot_in[r] > 1 && has_per_expert_in_signs[r]) {
            off = align64(off);
            l.off_in_signs[r] = off;
            off += (size_t) ((kr[r] + 31) / 32) * sizeof(uint32_t);
        } else {
            l.off_in_signs[r] = ~size_t{0};
        }
    }
    l.blob_bytes = align64(off);
    return l;
}

// Quantize one F32 row of K values (K % 32 == 0) into ggml MXFP4 blocks (17 bytes per 32 values: 1 E8M0 + 16 nibbles).
// Used to compact exact-F32 MTP routed experts (~53 GiB) into native MXFP4 (~7 GiB) on load.
inline void quant_f32_to_mxfp4_row(const float* src, int64_t K, uint8_t* dst) {
    static constexpr float kE2M1Pos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const int64_t nb = K / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        // ggml MXFP4 decodes as kvalues_mxfp4[code] * 2^(e - 128), where kvalues = 2 * E2M1 -> max = 12 * 2^(e - 128)
        // Equivalently E2M1 * 2^(e - 127) -> max = 6 * 2^(e - 127).
        uint8_t e8m0 = 0;
        float inv_scale = 0.0f;
        if (amax > 0.0f) {
            // Choose smallest power of 2 >= amax / 6.0f (or nearest exponent)
            int exp = 0;
            std::frexp(amax / 6.0f, &exp);  // amax/6 = m * 2^exp, m in [0.5, 1) -> 2^exp >= amax/6
            int biased = exp + 127;
            if (biased < 1) biased = 1;
            if (biased > 254) biased = 254;
            e8m0 = (uint8_t) biased;
            const float scale = std::ldexp(1.0f, biased - 127);
            inv_scale = 1.0f / scale;
        }
        uint8_t* out = dst + b * 17;
        out[0] = e8m0;
        uint8_t nib[32];
        for (int i = 0; i < 32; ++i) {
            const float v = x[i] * inv_scale;
            const uint8_t sgn = v < 0.0f ? 8u : 0u;
            const float av = std::fabs(v);
            uint8_t best = 0;
            float best_d = av;
            for (uint8_t c = 1; c < 8; ++c) {
                const float d = std::fabs(av - kE2M1Pos[c]);
                if (d < best_d) {
                    best_d = d;
                    best = c;
                }
            }
            nib[i] = (uint8_t) (sgn | best);
        }
        for (int j = 0; j < 16; ++j) out[1 + j] = (uint8_t) (nib[j] | (nib[j + 16] << 4));
    }
}

}  // namespace maya::ds4::fitq
