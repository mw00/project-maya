// Project Maya - qwen4moe
//
// The AVX2 kernels of the CPU lane, shared by q4_cpu_avx2.cpp (the avx2 lane) and q4_cpu_avx512.cpp (which uses the
// matvec kernels of some types on AVX-512 cores where they beat the 512-bit ones). Not a header: each of the two files
// includes it once, inside its own anonymous namespace, after <immintrin.h>, ggml-common.h and K_INL, so that every
// function stays private to the file and is compiled with that file's flags. The arithmetic: q4_cpu_kernels.h.

// ---------------------------------------------------------------------------------------------------------------
// helpers

K_INL __m256i ld256(const void * p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
K_INL __m128i ld128(const void * p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }

K_INL int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

// eight vectors of 8 int32 into one: lane k = the sum of the lanes of v[k]
K_INL __m256i hsum8x8(const __m256i * v) {
    const __m256i a  = _mm256_hadd_epi32(v[0], v[1]);
    const __m256i b  = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i c  = _mm256_hadd_epi32(v[4], v[5]);
    const __m256i d  = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i ab = _mm256_hadd_epi32(a, b);  // per 128-bit half: the halves of v0, v1, v2, v3
    const __m256i cd = _mm256_hadd_epi32(c, d);
    return _mm256_add_epi32(_mm256_permute2x128_si256(ab, cd, 0x20), _mm256_permute2x128_si256(ab, cd, 0x31));
}

// 32 bits into 32 bytes: byte k = 0xFF where bit k is set, else 0
K_INL __m256i bits_to_mask(uint32_t bits) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                                          3, 3, 3, 3, 3, 3);
    const __m256i bit  = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i v    = _mm256_shuffle_epi8(_mm256_set1_epi32((int) bits), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}

// 16 bytes of nibbles into 32 values: the low nibbles (values 0..15), then the high ones (values 16..31)
K_INL __m256i nibbles32(const uint8_t * p) {
    const __m128i x  = ld128(p);
    const __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F));
    return _mm256_set_m128i(hi, lo);
}

K_INL __m256i iq4nl_table() { return _mm256_broadcastsi128_si256(ld128(kvalues_iq4nl)); }

// the multipliers of one 32-value chunk for vpmaddwd: values 0..15 take lo, values 16..31 take hi
K_INL __m256i mul2(int lo, int hi) { return _mm256_set_m128i(_mm_set1_epi16((short) hi), _mm_set1_epi16((short) lo)); }

// 8 FP16 fields into FP32 (vcvtph2ps gives the bits of k_fp16)
K_INL __m256 fp16x8(const uint16_t * h) { return _mm256_cvtph_ps(ld128(h)); }

// ---------------------------------------------------------------------------------------------------------------
// F32, F16, BF16

template <int KIND> K_INL __m256 fload8(const uint8_t * p) {
    if constexpr (KIND == 0) {
        return _mm256_loadu_ps(reinterpret_cast<const float *>(p));
    } else if constexpr (KIND == 1) {
        return _mm256_cvtph_ps(ld128(p));
    } else {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(ld128(p)), 16));
    }
}

template <int KIND> K_INL float felem(const uint8_t * p) {
    if constexpr (KIND == 0) {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    } else if constexpr (KIND == 1) {
        return k_fp16(k_le16(p));
    } else {
        return k_bf16(k_le16(p));
    }
}

template <int KIND> constexpr int64_t fbytes() { return KIND == 0 ? 4 : 2; }

template <int KIND> float fdot(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p   = static_cast<const uint8_t *>(w);
    const float *   x   = a.x;
    __m256          acc = _mm256_setzero_ps();
    int64_t         i   = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_add_ps(acc, _mm256_mul_ps(fload8<KIND>(p + i * fbytes<KIND>()), _mm256_loadu_ps(x + i)));
    }
    float s8[8];
    _mm256_storeu_ps(s8, acc);
    float s = k_reduce8(s8);
    for (; i < n; ++i) {
        s += felem<KIND>(p + i * fbytes<KIND>()) * x[i];
    }
    return s;
}

// four tokens at a time: four independent accumulators, each with the operations of fdot
template <int KIND>
void fgemm(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    for (int64_t r = 0; r < nr; ++r) {
        const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
        int64_t         t = 0;
        for (; t + 4 <= nt; t += 4) {
            const float * x0 = a[t].x;
            const float * x1 = a[t + 1].x;
            const float * x2 = a[t + 2].x;
            const float * x3 = a[t + 3].x;
            __m256        c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
            int64_t       i  = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 v = fload8<KIND>(p + i * fbytes<KIND>());
                c0             = _mm256_add_ps(c0, _mm256_mul_ps(v, _mm256_loadu_ps(x0 + i)));
                c1             = _mm256_add_ps(c1, _mm256_mul_ps(v, _mm256_loadu_ps(x1 + i)));
                c2             = _mm256_add_ps(c2, _mm256_mul_ps(v, _mm256_loadu_ps(x2 + i)));
                c3             = _mm256_add_ps(c3, _mm256_mul_ps(v, _mm256_loadu_ps(x3 + i)));
            }
            float s8[4][8];
            _mm256_storeu_ps(s8[0], c0);
            _mm256_storeu_ps(s8[1], c1);
            _mm256_storeu_ps(s8[2], c2);
            _mm256_storeu_ps(s8[3], c3);
            float s[4] = {k_reduce8(s8[0]), k_reduce8(s8[1]), k_reduce8(s8[2]), k_reduce8(s8[3])};
            for (int64_t j = i; j < n; ++j) {
                const float e = felem<KIND>(p + j * fbytes<KIND>());
                s[0] += e * x0[j];
                s[1] += e * x1[j];
                s[2] += e * x2[j];
                s[3] += e * x3[j];
            }
            for (int k = 0; k < 4; ++k) {
                y[(t + k) * ys + r] = s[k];
            }
        }
        for (; t < nt; ++t) {
            y[t * ys + r] = fdot<KIND>(p, a[t], n);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 32-value blocks against q8_32. A type: bytes, SGN (signed weights: u = |w|, the activations take the sign of w),
// MINS (Q5_1's added min), dec(block, u, w) and the FP16 fields d (offset 0) and m (offset 2).

struct t_q8_0 {
    static constexpr int64_t bytes = 34;
    static constexpr bool    SGN = true, MINS = false;
    static K_INL void        dec(const uint8_t * b, __m256i & u, __m256i & w) {
        w = ld256(b + 2);
        u = _mm256_abs_epi8(w);
    }
};

struct t_q5_1 {
    static constexpr int64_t bytes = 24;
    static constexpr bool    SGN = false, MINS = true;
    static K_INL void        dec(const uint8_t * b, __m256i & u, __m256i & w) {
        const __m256i hb = _mm256_and_si256(bits_to_mask(k_le32(b + 4)), _mm256_set1_epi8(0x10));
        u                = _mm256_or_si256(nibbles32(b + 8), hb);
        w                = u;
    }
};

struct t_iq4_nl {
    static constexpr int64_t bytes = 18;
    static constexpr bool    SGN = true, MINS = false;
    static K_INL void        dec(const uint8_t * b, __m256i & u, __m256i & w) {
        w = _mm256_shuffle_epi8(iq4nl_table(), nibbles32(b + 2));
        u = _mm256_abs_epi8(w);
    }
};

// 8 consecutive blocks, decoded
struct d32x8 {
    __m256i u[8], w[8];
    __m256  fd, fm;
};

template <class T> K_INL void dec32x8(const uint8_t * p, d32x8 & o) {
    uint16_t dh[8], mh[8];
    for (int k = 0; k < 8; ++k) {
        const uint8_t * b = p + k * T::bytes;
        T::dec(b, o.u[k], o.w[k]);
        dh[k] = k_le16(b);
        mh[k] = T::MINS ? k_le16(b + 2) : (uint16_t) 0;
    }
    o.fd = fp16x8(dh);
    o.fm = fp16x8(mh);
}

// the r_b of 8 blocks (lane k: block k) against the activation blocks at q, dx, s
template <class T> K_INL __m256 r32x8(const d32x8 & o, const int8_t * q, const float * dx, const int16_t * s) {
    const __m256i ones = _mm256_set1_epi16(1);
    __m256i       v[8];
    for (int k = 0; k < 8; ++k) {
        __m256i qv = ld256(q + 32 * k);
        if constexpr (T::SGN) {
            qv = _mm256_sign_epi8(qv, o.w[k]);
        }
        v[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(o.u[k], qv), ones);
    }
    const __m256 is = _mm256_cvtepi32_ps(hsum8x8(v));
    const __m256 d  = _mm256_loadu_ps(dx);
    __m256       r  = _mm256_mul_ps(_mm256_mul_ps(o.fd, d), is);
    if constexpr (T::MINS) {
        const __m256 sv = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(ld128(s)));
        r               = _mm256_add_ps(r, _mm256_mul_ps(_mm256_mul_ps(o.fm, d), sv));
    }
    return r;
}

// one block alone (the tail of a row whose block count is not a multiple of 8)
template <class T> K_INL float r32(const uint8_t * b, const int8_t * q, float dx, int16_t s) {
    __m256i u, w;
    T::dec(b, u, w);
    __m256i qv = ld256(q);
    if constexpr (T::SGN) {
        qv = _mm256_sign_epi8(qv, w);
    }
    const int32_t isum = hsum_i32(_mm256_madd_epi16(_mm256_maddubs_epi16(u, qv), _mm256_set1_epi16(1)));
    float         r    = (k_fp16(k_le16(b)) * dx) * (float) isum;
    if constexpr (T::MINS) {
        r = r + (k_fp16(k_le16(b + 2)) * dx) * (float) s;
    }
    return r;
}

template <class T> K_INL float tail32(const uint8_t * p, const act_row & a, int64_t i0, int64_t nb, __m256 acc) {
    float s8[8];
    _mm256_storeu_ps(s8, acc);
    for (int64_t i = i0; i < nb; ++i) {
        s8[i & 7] = s8[i & 7] + r32<T>(p + i * T::bytes, a.q + 32 * i, a.d[i], a.s[i]);
    }
    return k_reduce8(s8);
}

template <class T> float dot32(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p   = static_cast<const uint8_t *>(w);
    const int64_t   nb  = n / 32;
    __m256          acc = _mm256_setzero_ps();
    int64_t         i   = 0;
    d32x8           o;
    for (; i + 8 <= nb; i += 8) {
        dec32x8<T>(p + i * T::bytes, o);
        acc = _mm256_add_ps(acc, r32x8<T>(o, a.q + 32 * i, a.d + i, a.s + i));
    }
    return tail32<T>(p, a, i, nb, acc);
}

constexpr int64_t k_tile_tokens = 32;

template <class T>
void gemm32(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    if (nt == 1) {  // one token (a matvec): no tile
        for (int64_t r = 0; r < nr; ++r) {
            y[r] = dot32<T>(static_cast<const uint8_t *>(w) + (size_t) r * rb, a[0], n);
        }
        return;
    }
    const int64_t nb  = n / 32;
    const int64_t nb8 = nb / 8 * 8;
    d32x8         o;
    __m256        acc[k_tile_tokens];
    for (int64_t r = 0; r < nr; ++r) {
        const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
        for (int64_t t0 = 0; t0 < nt; t0 += k_tile_tokens) {
            const int64_t tn = nt - t0 < k_tile_tokens ? nt - t0 : k_tile_tokens;
            for (int64_t t = 0; t < tn; ++t) {
                acc[t] = _mm256_setzero_ps();
            }
            for (int64_t i = 0; i < nb8; i += 8) {
                dec32x8<T>(p + i * T::bytes, o);
                for (int64_t t = 0; t < tn; ++t) {
                    const act_row & at = a[t0 + t];
                    acc[t]             = _mm256_add_ps(acc[t], r32x8<T>(o, at.q + 32 * i, at.d + i, at.s + i));
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                y[(t0 + t) * ys + r] = tail32<T>(p, a[t0 + t], nb8, nb, acc[t]);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// 256-value blocks against q8_256. A type: bytes, SGN, MINS, a header struct h, head(b, h, fd, fm, mn) (mn: the 8
// mins, each twice, as 16 int16 for vpmaddwd with the activation sums) and sub(b, h, j, u, w, m): the 32 values of
// chunk j as |w| (or w when unsigned), the sign operand of w and the vpmaddwd multipliers of its two 16-value groups.

K_INL void scale_min_k4(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

struct h_k4 {
    int sc[8];
};

K_INL void head_k4(const uint8_t * b, h_k4 & h, float & fd, float & fm, __m256i & mn) {
    fd = k_fp16_at(b);
    fm = k_fp16_at(b + 2);
    int m[8];
    for (int j = 0; j < 8; ++j) {
        scale_min_k4(b + 4, j, h.sc[j], m[j]);
    }
    mn = _mm256_setr_epi16((short) m[0], (short) m[0], (short) m[1], (short) m[1], (short) m[2], (short) m[2],
                           (short) m[3], (short) m[3], (short) m[4], (short) m[4], (short) m[5], (short) m[5],
                           (short) m[6], (short) m[6], (short) m[7], (short) m[7]);
}

// the nibbles of chunk j of a 128-byte K-quant nibble area (chunk 2c: low nibbles of bytes 32c.., 2c + 1: high)
K_INL __m256i knib(const uint8_t * qs, int j) {
    const __m256i q = ld256(qs + 32 * (j >> 1));
    return _mm256_and_si256((j & 1) ? _mm256_srli_epi16(q, 4) : q, _mm256_set1_epi8(0x0F));
}

struct t_q4_K {
    static constexpr int64_t bytes = 144;
    static constexpr bool    SGN = false, MINS = true;
    using hdr                    = h_k4;
    static K_INL void head(const uint8_t * b, hdr & h, float & fd, float & fm, __m256i & mn) {
        head_k4(b, h, fd, fm, mn);
    }
    static K_INL void sub(const uint8_t * b, const hdr & h, int j, __m256i & u, __m256i & w, __m256i & m) {
        u = knib(b + 16, j);
        w = u;
        m = _mm256_set1_epi16((short) h.sc[j]);
    }
};

struct t_q5_K {
    static constexpr int64_t bytes = 176;
    static constexpr bool    SGN = false, MINS = true;
    using hdr                    = h_k4;
    static K_INL void head(const uint8_t * b, hdr & h, float & fd, float & fm, __m256i & mn) {
        head_k4(b, h, fd, fm, mn);
    }
    static K_INL void sub(const uint8_t * b, const hdr & h, int j, __m256i & u, __m256i & w, __m256i & m) {
        const __m256i bit = _mm256_set1_epi8((char) (1 << j));
        const __m256i hb  = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(ld256(b + 16), bit), bit),
                                             _mm256_set1_epi8(0x10));
        u                 = _mm256_or_si256(knib(b + 48, j), hb);
        w                 = u;
        m                 = _mm256_set1_epi16((short) h.sc[j]);
    }
};

struct h_none {
    int unused;
};

struct t_q6_K {
    static constexpr int64_t bytes = 210;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b + 208);
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    // chunk j = 4 h + k: low (k < 2) or high nibbles of ql[64 h + 32 (k & 1) ..], 2-bit highs k of qh[128 + 32 h ..]
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const int     h   = j >> 2;
        const int     k   = j & 3;
        const __m256i ql  = ld256(b + 64 * h + 32 * (k & 1));
        const __m256i lo  = _mm256_and_si256(k < 2 ? ql : _mm256_srli_epi16(ql, 4), _mm256_set1_epi8(0x0F));
        const __m256i qh  = ld256(b + 128 + 32 * h);
        const __m256i hi2 = _mm256_and_si256(_mm256_srli_epi16(qh, 2 * k), _mm256_set1_epi8(3));
        w = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hi2, 4)), _mm256_set1_epi8(32));
        u = _mm256_abs_epi8(w);
        m = mul2((int8_t) b[192 + 2 * j], (int8_t) b[192 + 2 * j + 1]);
    }
};

struct t_iq4_xs {
    static constexpr int64_t bytes = 136;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b);
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0xF) | (((k_le16(b + 2) >> (2 * j)) & 3) << 4);
        w            = _mm256_shuffle_epi8(iq4nl_table(), nibbles32(b + 8 + 16 * j));
        u            = _mm256_abs_epi8(w);
        m            = _mm256_set1_epi16((short) (ls - 32));
    }
};

// the sign operand of a grid chunk: -1 where the mask byte is set, +1 elsewhere
K_INL __m256i sign_op(__m256i neg) { return _mm256_or_si256(neg, _mm256_set1_epi8(1)); }

struct t_iq3_xxs {
    static constexpr int64_t bytes = 98;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b) * 0.25f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const uint8_t * q   = b + 2 + 8 * j;
        const uint32_t  aux = k_le32(b + 66 + 4 * j);
        u = _mm256_setr_epi32((int) iq3xxs_grid[q[0]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[2]],
                              (int) iq3xxs_grid[q[3]], (int) iq3xxs_grid[q[4]], (int) iq3xxs_grid[q[5]],
                              (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[7]]);
        w = sign_op(_mm256_setr_epi64x((long long) ksigns64[aux & 127], (long long) ksigns64[(aux >> 7) & 127],
                                       (long long) ksigns64[(aux >> 14) & 127],
                                       (long long) ksigns64[(aux >> 21) & 127]));
        m = _mm256_set1_epi16((short) (2 * (int) (aux >> 28) + 1));
    }
};

struct t_iq3_s {
    static constexpr int64_t bytes = 110;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b);
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    // chunk j: 8 index bytes at 2 + 8 j, high index bits qh[j] (bit d for index d), 32 sign bits at 74 + 4 j
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const uint8_t * q  = b + 2 + 8 * j;
        const int       hb = b[66 + j];
        const int       s4 = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF;
        u                  = _mm256_setr_epi32(
            (int) iq3s_grid[q[0] | ((hb << 8) & 256)], (int) iq3s_grid[q[1] | ((hb << 7) & 256)],
            (int) iq3s_grid[q[2] | ((hb << 6) & 256)], (int) iq3s_grid[q[3] | ((hb << 5) & 256)],
            (int) iq3s_grid[q[4] | ((hb << 4) & 256)], (int) iq3s_grid[q[5] | ((hb << 3) & 256)],
            (int) iq3s_grid[q[6] | ((hb << 2) & 256)], (int) iq3s_grid[q[7] | ((hb << 1) & 256)]);
        w = sign_op(bits_to_mask(k_le32(b + 74 + 4 * j)));
        m = _mm256_set1_epi16((short) (1 + 2 * s4));
    }
};

struct t_iq2_xxs {
    static constexpr int64_t bytes = 66;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const uint8_t * g   = b + 2 + 8 * j;
        const uint32_t  aux = k_le32(g + 4);
        u = _mm256_setr_epi64x((long long) iq2xxs_grid[g[0]], (long long) iq2xxs_grid[g[1]],
                               (long long) iq2xxs_grid[g[2]], (long long) iq2xxs_grid[g[3]]);
        w = sign_op(_mm256_setr_epi64x((long long) ksigns64[aux & 127], (long long) ksigns64[(aux >> 7) & 127],
                                       (long long) ksigns64[(aux >> 14) & 127],
                                       (long long) ksigns64[(aux >> 21) & 127]));
        m = _mm256_set1_epi16((short) (2 * (int) (aux >> 28) + 1));
    }
};

struct t_iq2_xs {
    static constexpr int64_t bytes = 74;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const uint8_t * v  = b + 2 + 8 * j;
        const int       v0 = k_le16(v), v1 = k_le16(v + 2), v2 = k_le16(v + 4), v3 = k_le16(v + 6);
        u = _mm256_setr_epi64x((long long) iq2xs_grid[v0 & 511], (long long) iq2xs_grid[v1 & 511],
                               (long long) iq2xs_grid[v2 & 511], (long long) iq2xs_grid[v3 & 511]);
        w = sign_op(_mm256_setr_epi64x((long long) ksigns64[v0 >> 9], (long long) ksigns64[v1 >> 9],
                                       (long long) ksigns64[v2 >> 9], (long long) ksigns64[v3 >> 9]));
        const int s = b[66 + j];
        m           = mul2(2 * (s & 0xF) + 1, 2 * (s >> 4) + 1);
    }
};

struct t_iq2_s {
    static constexpr int64_t bytes = 82;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const uint8_t * qs = b + 2 + 4 * j;
        const int       qh = b[66 + j];
        u = _mm256_setr_epi64x((long long) iq2s_grid[qs[0] | ((qh << 8) & 0x300)],
                               (long long) iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                               (long long) iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                               (long long) iq2s_grid[qs[3] | ((qh << 2) & 0x300)]);
        w           = sign_op(bits_to_mask(k_le32(b + 34 + 4 * j)));
        const int s = b[74 + j];
        m           = mul2(2 * (s & 0xF) + 1, 2 * (s >> 4) + 1);
    }
};

// IQ1 weights 8 g + delta from grid bytes g in {-1, 0, 1} (8 g fits a byte: the bits shifted out are masked off)
K_INL __m256i iq1_w(__m256i g, __m256i delta) {
    return _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(g, 3), _mm256_set1_epi8((char) 0xF8)), delta);
}

struct t_iq1_s {
    static constexpr int64_t bytes = 50;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr &, int j, __m256i & u, __m256i & w, __m256i & m) {
        const int       h = k_le16(b + 34 + 2 * j);
        const uint8_t * q = b + 2 + 4 * j;
        const __m256i   g = _mm256_setr_epi64x((long long) iq1s_grid[q[0] | ((h << 8) & 0x700)],
                                               (long long) iq1s_grid[q[1] | ((h << 5) & 0x700)],
                                               (long long) iq1s_grid[q[2] | ((h << 2) & 0x700)],
                                               (long long) iq1s_grid[q[3] | ((h >> 1) & 0x700)]);
        w                 = iq1_w(g, _mm256_set1_epi8((h & 0x8000) ? (char) -1 : (char) 1));
        u                 = _mm256_abs_epi8(w);
        m                 = _mm256_set1_epi16((short) (2 * ((h >> 12) & 7) + 1));
    }
};

struct h_iq1_m {
    int sc[4];
};

struct t_iq1_m {
    static constexpr int64_t bytes = 56;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_iq1_m;
    static K_INL void head(const uint8_t * b, hdr & h, float & fd, float & fm, __m256i & mn) {
        for (int i = 0; i < 4; ++i) {
            h.sc[i] = k_le16(b + 48 + 2 * i);
        }
        const uint16_t dbits = (uint16_t) ((h.sc[0] >> 12) | ((h.sc[1] >> 8) & 0x00F0) | ((h.sc[2] >> 4) & 0x0F00) |
                                           (h.sc[3] & 0xF000));
        fd                   = k_fp16(dbits) * 0.125f;
        fm                   = 0.0f;
        mn                   = _mm256_setzero_si256();
    }
    static K_INL void sub(const uint8_t * b, const hdr & h, int j, __m256i & u, __m256i & w, __m256i & m) {
        const int       h0 = b[32 + 2 * j], h1 = b[33 + 2 * j];
        const uint8_t * q  = b + 4 * j;
        const __m256i   g  = _mm256_setr_epi64x((long long) iq1s_grid[q[0] | ((h0 << 8) & 0x700)],
                                                (long long) iq1s_grid[q[1] | ((h0 << 4) & 0x700)],
                                                (long long) iq1s_grid[q[2] | ((h1 << 8) & 0x700)],
                                                (long long) iq1s_grid[q[3] | ((h1 << 4) & 0x700)]);
        const long long neg = -1LL, pos = 0x0101010101010101LL;
        const __m256i   dl  = _mm256_setr_epi64x((h0 & 0x08) ? neg : pos, (h0 & 0x80) ? neg : pos,
                                                 (h1 & 0x08) ? neg : pos, (h1 & 0x80) ? neg : pos);
        w                   = iq1_w(g, dl);
        u                   = _mm256_abs_epi8(w);
        const int sh        = 6 * (j & 1);
        const int s         = h.sc[j >> 1];
        m                   = mul2(2 * ((s >> sh) & 7) + 1, 2 * ((s >> (sh + 3)) & 7) + 1);
    }
};

// one decoded super-block (the gemm's form)
struct d256 {
    __m256i u[8], w[8], m[8];
    __m256i mn;
    float   fd, fm;
};

template <class T> K_INL void dec256(const uint8_t * b, d256 & o) {
    typename T::hdr h;
    T::head(b, h, o.fd, o.fm, o.mn);
    for (int j = 0; j < 8; ++j) {
        T::sub(b, h, j, o.u[j], o.w[j], o.m[j]);
    }
}

template <class T> K_INL __m256i chunk(__m256i u, __m256i w, __m256i m, const int8_t * q) {
    __m256i qv = ld256(q);
    if constexpr (T::SGN) {
        qv = _mm256_sign_epi8(qv, w);
    }
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, qv), m);
}

template <class T> K_INL float fin256(int32_t isum, __m256i mn, float fd, float fm, const int16_t * s16, float dx) {
    float r = (fd * dx) * (float) isum;
    if constexpr (T::MINS) {
        const int32_t msum = hsum_i32(_mm256_madd_epi16(ld256(s16), mn));
        r                  = r - (fm * dx) * (float) msum;
    }
    return r;
}

template <class T> float dot256(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const int64_t   nb     = n / 256;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * b = p + i * T::bytes;
        const int8_t *  q = a.q + 256 * i;
        typename T::hdr h;
        float           fd, fm;
        __m256i         mn;
        T::head(b, h, fd, fm, mn);
        __m256i s = _mm256_setzero_si256();
        for (int j = 0; j < 8; ++j) {
            __m256i u, ws, m;
            T::sub(b, h, j, u, ws, m);
            s = _mm256_add_epi32(s, chunk<T>(u, ws, m, q + 32 * j));
        }
        acc[i & 7] = acc[i & 7] + fin256<T>(hsum_i32(s), mn, fd, fm, a.s + 16 * i, a.d[i]);
    }
    return k_reduce8(acc);
}

template <class T>
void gemm256(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    if (nt == 1) {  // one token (a matvec): the fused decode of dot256, nothing stored
        for (int64_t r = 0; r < nr; ++r) {
            y[r] = dot256<T>(static_cast<const uint8_t *>(w) + (size_t) r * rb, a[0], n);
        }
        return;
    }
    const int64_t nb = n / 256;
    d256          o;
    float         acc[k_tile_tokens][8];
    for (int64_t r = 0; r < nr; ++r) {
        const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
        for (int64_t t0 = 0; t0 < nt; t0 += k_tile_tokens) {
            const int64_t tn = nt - t0 < k_tile_tokens ? nt - t0 : k_tile_tokens;
            std::memset(acc, 0, sizeof acc);
            for (int64_t i = 0; i < nb; ++i) {
                dec256<T>(p + i * T::bytes, o);
                for (int64_t t = 0; t < tn; ++t) {
                    const act_row & at = a[t0 + t];
                    const int8_t *  q  = at.q + 256 * i;
                    __m256i         s  = _mm256_setzero_si256();
                    for (int j = 0; j < 8; ++j) {
                        s = _mm256_add_epi32(s, chunk<T>(o.u[j], o.w[j], o.m[j], q + 32 * j));
                    }
                    acc[t][i & 7] = acc[t][i & 7] + fin256<T>(hsum_i32(s), o.mn, o.fd, o.fm, at.s + 16 * i, at.d[i]);
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
            }
        }
    }
}

