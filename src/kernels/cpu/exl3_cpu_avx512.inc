// src/kernels/cpu/exl3_cpu_avx512.inc - the AVX-512 tier's trellis decode, included by exl3_cpu.cpp twice: as the
// AVX-512 F/BW tier (tier 2) and as AVX-512 VNNI (tier 3), whose byte sum is one vpdpbusd where F/BW takes a
// vpmaddubsw and a vpmaddwd. The four bytes of a state's mul1 product are 0..255 times 1, so neither saturates and the
// two give the same integer: the same bits, ~7-12% faster from DRAM on a Xeon Gold 6312U (EXL3-4.05bpw, 22 threads).
// The includer defines EXL3_T (the functions' target), EXL3_BSUM(v) (v's four byte sums a 32-bit lane, as int32) and
// EXL3_BSUM_CONSTS (the constants EXL3_BSUM uses), and opens the namespace.

alignas(64) static constexpr int32_t kIx6_0[16]  = {0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21};
alignas(64) static constexpr int32_t kIx6_1[16]  = {1, 4, 7, 10, 13, 16, 19, 22, 1, 4, 7, 10, 13, 16, 19, 22};
alignas(64) static constexpr int32_t kIx6_2[16]  = {2, 5, 8, 11, 14, 17, 20, 23, 2, 5, 8, 11, 14, 17, 20, 23};
alignas(64) static constexpr int32_t kIx6_2r[16] = {23, 2, 5, 8, 11, 14, 17, 20, 23, 2, 5, 8, 11, 14, 17, 20};

// Clean-room low-permute index tables for K2=5 (2.5 bpw, W=20: 5 permutes/tile vs 32) and
// K2=7 (3.5 bpw, W=28: 7 permutes/tile vs 32) on AVX-512 F/BW and VNNI.
alignas(64) static constexpr int32_t kIx5_01[16] = {19, 2, 4, 7, 9, 12, 14, 17,  0, 2, 5, 7, 10, 12, 15, 17};
alignas(64) static constexpr int32_t kIx5_12[16] = { 0, 2, 5, 7, 10, 12, 15, 17, 0, 3, 5, 8, 10, 13, 15, 18};
alignas(64) static constexpr int32_t kIx5_23[16] = { 0, 3, 5, 8, 10, 13, 15, 18, 1, 3, 6, 8, 11, 13, 16, 18};
alignas(64) static constexpr int32_t kIx5_34[16] = { 1, 3, 6, 8, 11, 13, 16, 18, 1, 4, 6, 9, 11, 14, 16, 19};
alignas(64) static constexpr int32_t kIx5_45[16] = { 1, 4, 6, 9, 11, 14, 16, 19, 2, 4, 7, 9, 12, 14, 17, 19};

alignas(64) static constexpr int32_t kIx7_01[16] = {27, 3, 6, 10, 13, 17, 20, 24, 0, 3, 7, 10, 14, 17, 21, 24};
alignas(64) static constexpr int32_t kIx7_12[16] = { 0, 3, 7, 10, 14, 17, 21, 24, 0, 4, 7, 11, 14, 18, 21, 25};
alignas(64) static constexpr int32_t kIx7_23[16] = { 0, 4, 7, 11, 14, 18, 21, 25, 1, 4, 8, 11, 15, 18, 22, 25};
alignas(64) static constexpr int32_t kIx7_34[16] = { 1, 4, 8, 11, 15, 18, 22, 25, 1, 5, 8, 12, 15, 19, 22, 26};
alignas(64) static constexpr int32_t kIx7_45[16] = { 1, 5, 8, 12, 15, 19, 22, 26, 2, 5, 9, 12, 16, 19, 23, 26};
alignas(64) static constexpr int32_t kIx7_56[16] = { 2, 5, 9, 12, 16, 19, 23, 26, 2, 6, 9, 13, 16, 20, 23, 27};
alignas(64) static constexpr int32_t kIx7_67[16] = { 2, 6, 9, 13, 16, 20, 23, 27, 3, 6, 10, 13, 17, 20, 24, 27};

alignas(64) static constexpr int32_t kIx8_0[16]  = {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28};
alignas(64) static constexpr int32_t kIx8_1[16]  = {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29};
alignas(64) static constexpr int32_t kIx8_2[16]  = {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30};
alignas(64) static constexpr int32_t kIx8_3[16]  = {3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27, 31};
alignas(64) static constexpr int32_t kIx8_3r[16] = {31, 3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27};

// Byte-shuffle masks for K2=8 (4.0 bpw) Port-5 shift offload: >>16 on lanes 0..7 (identity on 8..15), >>8 lo16, <<8 lo16 (lanes 0..7).
alignas(64) static constexpr int8_t kSh8U[64] = {
    2,3,-1,-1, 6,7,-1,-1, 10,11,-1,-1, 14,15,-1,-1,
    2,3,-1,-1, 6,7,-1,-1, 10,11,-1,-1, 14,15,-1,-1,
    0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15,
    0,1,2,3, 4,5,6,7, 8,9,10,11, 12,13,14,15
};
alignas(64) static constexpr int8_t kSh8R8[64] = {
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1,
    1,2,-1,-1, 5,6,-1,-1, 9,10,-1,-1, 13,14,-1,-1
};
alignas(64) static constexpr int8_t kSh8L8[64] = {
    -1,0,-1,-1, -1,4,-1,-1, -1,8,-1,-1, -1,12,-1,-1,
    -1,0,-1,-1, -1,4,-1,-1, -1,8,-1,-1, -1,12,-1,-1,
    -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1,
    -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1, -1,-1,-1,-1
};

// Fast zero-table-load, immediate-shift, low-permute unpack for K2=6 (W=24, 4 permutes/tile vs 32) and
// K2=8 (W=32, 5 permutes/tile vs 32) on plain AVX-512 F/BW (and VNNI without VBMI2).
// Executes FMAs in exact r=0..15 order -> bit-for-bit identical to scalar and generic rows_avx512_n.
#define EXL3_TERN_LO16(a, b) _mm512_ternarylogic_epi32((a), (b), low16, 0xA8)
#if EXL3_USE_W16_PAIR
// Clean-room 32-wide 16-bit lane codebook product + byte sum for non-VNNI AVX-512 F/BW (Skylake-SP):
// Replaces two 2-cycle Port-0 vpmulld with 32-wide vpmullw/vpmulhuw/vpmaddubsw (exact bit-for-bit identical).
#define EXL3_PAIR_CONSTS \
    const __m512i _mlo16 = _mm512_set1_epi16((short) (uint16_t) (kMul1 & 0xffffu)); \
    const __m512i _mhi16 = _mm512_set1_epi16((short) (uint16_t) (kMul1 >> 16));
#define EXL3_BSUM_PAIR(sA, sB, fA, fB) do { \
        const __m512i _pk = _mm512_or_si512((sA), _mm512_slli_epi32((sB), 16)); \
        const __m512i _plo = _mm512_mullo_epi16(_pk, _mlo16); \
        const __m512i _phi = _mm512_add_epi16(_mm512_mulhi_epu16(_pk, _mlo16), _mm512_mullo_epi16(_pk, _mhi16)); \
        const __m512i _bs = _mm512_add_epi16(_mm512_maddubs_epi16(_plo, ones8), _mm512_maddubs_epi16(_phi, ones8)); \
        (fA) = _mm512_cvtepi32_ps(_mm512_and_si512(_bs, low16)); \
        (fB) = _mm512_cvtepi32_ps(_mm512_srli_epi32(_bs, 16)); \
    } while (0)
#else
#define EXL3_PAIR_CONSTS const __m512i mult = _mm512_set1_epi32((int) kMul1);
#define EXL3_BSUM_PAIR(sA, sB, fA, fB) do { \
        (fA) = _mm512_cvtepi32_ps(EXL3_BSUM(_mm512_mullo_epi32((sA), mult))); \
        (fB) = _mm512_cvtepi32_ps(EXL3_BSUM(_mm512_mullo_epi32((sB), mult))); \
    } while (0)
#endif
#if defined(__GNUC__) || defined(__clang__)
#define EXL3_AINLINE __attribute__((always_inline)) inline
#else
#define EXL3_AINLINE inline
#endif

// Clean-room low-permute AVX-512 tile unpackers for K2=5 (2.5 bpw: 5 permutes/tile) and K2=7 (3.5 bpw: 7 permutes/tile).
// Exact r=0..15 FMA order -> bit-for-bit identical to scalar and generic rows_avx512_n.
template <int N>
EXL3_T EXL3_AINLINE void tile_k5_1(const uint32_t* w, const float* xkp, __m512 (&a)[N]) {
    static constexpr RowTab<5> T = make_rowtab<5>();
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i p0 = _mm512_loadu_si512(w);
    const __m512i p1 = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i*) (w + 16)));
    const __m512i q01 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx5_01), p1);
    const __m512i q12 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx5_12), p1);
    const __m512i q23 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx5_23), p1);
    const __m512i q34 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx5_34), p1);
    const __m512i q45 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx5_45), p1);
    const __m512i q00 = _mm512_shuffle_i64x2(q01, q01, 0x44);
    const __m512i q11 = _mm512_shuffle_i64x2(q01, q01, 0xEE);
    const __m512i q22 = _mm512_shuffle_i64x2(q12, q12, 0xEE);
    const __m512i q33 = _mm512_shuffle_i64x2(q23, q23, 0xEE);
    const __m512i q44 = _mm512_shuffle_i64x2(q34, q34, 0xEE);
    const __m512i q55 = _mm512_shuffle_i64x2(q45, q45, 0xEE);
#define EXL3_K5_P(wa0, wb0, r0, wa1, wb1, r1) do { \
        const __m512i _st0 = EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb0), _mm512_loadu_si512((const void*) T.sr[r0])), \
            _mm512_sllv_epi32((wa0), _mm512_loadu_si512((const void*) T.sl[r0]))); \
        const __m512i _st1 = EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb1), _mm512_loadu_si512((const void*) T.sr[r1])), \
            _mm512_sllv_epi32((wa1), _mm512_loadu_si512((const void*) T.sl[r1]))); \
        __m512 _f0, _f1; \
        EXL3_BSUM_PAIR(_st0, _st1, _f0, _f1); \
        const float* _xr0 = xkp + (r0) * N; \
        const float* _xr1 = xkp + (r1) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    EXL3_K5_P(q00, q11, 0,  q00, q11, 1);
    EXL3_K5_P(q12, q22, 2,  q12, q23, 3);
    EXL3_K5_P(q23, q34, 4,  q23, q34, 5);
    EXL3_K5_P(q34, q45, 6,  q44, q55, 7);
    EXL3_K5_P(q01, q12, 8,  q01, q12, 9);
    EXL3_K5_P(q12, q23, 10, q12, q23, 11);
    EXL3_K5_P(q23, q34, 12, q33, q44, 13);
    EXL3_K5_P(q44, q55, 14, q45, q55, 15);
#undef EXL3_K5_P
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k5_2(const uint32_t* wA, const uint32_t* wB, const float* xkp,
                                   __m512 (&aA)[N], __m512 (&aB)[N]) {
    tile_k5_1<N>(wA, xkp, aA);
    tile_k5_1<N>(wB, xkp, aB);
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k7_1(const uint32_t* w, const float* xkp, __m512 (&a)[N]) {
    static constexpr RowTab<7> T = make_rowtab<7>();
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i p0 = _mm512_loadu_si512(w);
    const __m512i p1 = _mm512_maskz_loadu_epi32((__mmask16) 0x0fffu, w + 16);
    const __m512i q01 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_01), p1);
    const __m512i q12 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_12), p1);
    const __m512i q23 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_23), p1);
    const __m512i q34 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_34), p1);
    const __m512i q45 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_45), p1);
    const __m512i q56 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_56), p1);
    const __m512i q67 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx7_67), p1);
    const __m512i q55 = _mm512_shuffle_i64x2(q45, q45, 0xEE);
    const __m512i q77 = _mm512_shuffle_i64x2(q67, q67, 0xEE);
#define EXL3_K7_P(wa0, wb0, r0, wa1, wb1, r1) do { \
        const __m512i _st0 = EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb0), _mm512_loadu_si512((const void*) T.sr[r0])), \
            _mm512_sllv_epi32((wa0), _mm512_loadu_si512((const void*) T.sl[r0]))); \
        const __m512i _st1 = EXL3_TERN_LO16( \
            _mm512_srlv_epi32((wb1), _mm512_loadu_si512((const void*) T.sr[r1])), \
            _mm512_sllv_epi32((wa1), _mm512_loadu_si512((const void*) T.sl[r1]))); \
        __m512 _f0, _f1; \
        EXL3_BSUM_PAIR(_st0, _st1, _f0, _f1); \
        const float* _xr0 = xkp + (r0) * N; \
        const float* _xr1 = xkp + (r1) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    EXL3_K7_P(q01, q12, 0,  q01, q12, 1);
    EXL3_K7_P(q12, q23, 2,  q23, q34, 3);
    EXL3_K7_P(q34, q45, 4,  q34, q45, 5);
    EXL3_K7_P(q56, q67, 6,  q56, q67, 7);
    EXL3_K7_P(q01, q12, 8,  q01, q12, 9);
    EXL3_K7_P(q23, q34, 10, q23, q34, 11);
    EXL3_K7_P(q45, q55, 12, q45, q56, 13);
    EXL3_K7_P(q56, q67, 14, q67, q77, 15);
#undef EXL3_K7_P
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k7_2(const uint32_t* wA, const uint32_t* wB, const float* xkp,
                                   __m512 (&aA)[N], __m512 (&aB)[N]) {
    tile_k7_1<N>(wA, xkp, aA);
    tile_k7_1<N>(wB, xkp, aB);
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k6_1(const uint32_t* w, const float* xkp, __m512 (&a)[N]) {
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i p0 = _mm512_loadu_si512(w);
    const __m512i p1 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (w + 16)));
    const __m512i w0  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx6_0),  p1);
    const __m512i w1  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx6_1),  p1);
    const __m512i w2  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx6_2),  p1);
    const __m512i w2r = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx6_2r), p1);
    const __m512i u0  = _mm512_mask_srli_epi32(w0, 0x00FFu, w0, 12);
#define EXL3_S1P(st0, r0, st1, r1) do { \
        __m512 _f0, _f1; \
        EXL3_BSUM_PAIR((st0), (st1), _f0, _f1); \
        const float* _xr0 = xkp + (r0) * N; \
        const float* _xr1 = xkp + (r1) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(w2r, 3), 0xFF00u, w2r, 15)), 0,
             EXL3_TERN_LO16(_mm512_srli_epi32(u0, 14), _mm512_maskz_slli_epi32(0x00FFu, w2r, 6)), 1);
    {
        const __m512i m01 = _mm512_mask_srli_epi32(w0, 0xFF00u, w1, 20);
        EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(m01, 5), _mm512_maskz_slli_epi32(0xFF00u, w0, 7)), 2,
                 EXL3_TERN_LO16(_mm512_srli_epi32(m01, 2), _mm512_maskz_slli_epi32(0xFF00u, w0, 10)), 3);
    }
    const __m512i u1  = _mm512_mask_srli_epi32(w1, 0x00FFu, w1, 12);
    const __m512i m12 = _mm512_mask_srli_epi32(w1, 0xFF00u, w2, 20);
    EXL3_S1P(_mm512_and_si512(_mm512_srli_epi32(u1, 1), low16), 4,
             EXL3_TERN_LO16(_mm512_srli_epi32(m12, 10), _mm512_maskz_slli_epi32(0xFF00u, w1, 2)), 5);
    const __m512i u2  = _mm512_mask_srli_epi32(w2, 0x00FFu, w2, 12);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u2, 9),  _mm512_maskz_slli_epi32(0x00FFu, w1, 11)), 6,
             EXL3_TERN_LO16(_mm512_srli_epi32(u2, 6),  _mm512_maskz_slli_epi32(0x00FFu, w1, 14)), 7);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u0, 11), _mm512_maskz_slli_epi32(0x00FFu, w2r, 9)), 8,
             EXL3_TERN_LO16(_mm512_srli_epi32(u0, 8),  _mm512_maskz_slli_epi32(0x00FFu, w2r, 12)), 9);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(w0, 1), 0xFF00u, w0, 13)), 10,
             EXL3_TERN_LO16(_mm512_srli_epi32(u1, 16), _mm512_maskz_slli_epi32(0x00FFu, w0, 4)), 11);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(m12, 7), _mm512_maskz_slli_epi32(0xFF00u, w1, 5)), 12,
             EXL3_TERN_LO16(_mm512_srli_epi32(m12, 4), _mm512_maskz_slli_epi32(0xFF00u, w1, 8)), 13);
    EXL3_S1P(_mm512_and_si512(_mm512_srli_epi32(u2, 3), low16), 14,
             _mm512_and_si512(u2, low16), 15);
#undef EXL3_S1P
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k6_2(const uint32_t* wA, const uint32_t* wB, const float* xkp, __m512 (&aA)[N],
                             __m512 (&aB)[N]) {
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i pA0 = _mm512_loadu_si512(wA);
    const __m512i pA1 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (wA + 16)));
    const __m512i pB0 = _mm512_loadu_si512(wB);
    const __m512i pB1 = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (wB + 16)));
    const __m512i ix0  = _mm512_load_si512(kIx6_0);
    const __m512i ix1  = _mm512_load_si512(kIx6_1);
    const __m512i ix2  = _mm512_load_si512(kIx6_2);
    const __m512i ix2r = _mm512_load_si512(kIx6_2r);
    const __m512i A0  = _mm512_permutex2var_epi32(pA0, ix0,  pA1);
    const __m512i B0  = _mm512_permutex2var_epi32(pB0, ix0,  pB1);
    const __m512i A1  = _mm512_permutex2var_epi32(pA0, ix1,  pA1);
    const __m512i B1  = _mm512_permutex2var_epi32(pB0, ix1,  pB1);
    const __m512i A2  = _mm512_permutex2var_epi32(pA0, ix2,  pA1);
    const __m512i B2  = _mm512_permutex2var_epi32(pB0, ix2,  pB1);
    const __m512i A2r = _mm512_permutex2var_epi32(pA0, ix2r, pA1);
    const __m512i B2r = _mm512_permutex2var_epi32(pB0, ix2r, pB1);
    const __m512i uA0 = _mm512_mask_srli_epi32(A0, 0x00FFu, A0, 12);
    const __m512i uB0 = _mm512_mask_srli_epi32(B0, 0x00FFu, B0, 12);
#define EXL3_S2(sA, sB, r) do { \
        __m512 _fA, _fB; \
        EXL3_BSUM_PAIR((sA), (sB), _fA, _fB); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(A2r, 3), 0xFF00u, A2r, 15)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 17), _mm512_mask_slli_epi32(_mm512_slli_epi32(B2r, 3), 0xFF00u, B2r, 15)), 0);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 14), _mm512_maskz_slli_epi32(0x00FFu, A2r, 6)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 14), _mm512_maskz_slli_epi32(0x00FFu, B2r, 6)), 1);
    {
        const __m512i mA01 = _mm512_mask_srli_epi32(A0, 0xFF00u, A1, 20);
        const __m512i mB01 = _mm512_mask_srli_epi32(B0, 0xFF00u, B1, 20);
        EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(mA01, 5), _mm512_maskz_slli_epi32(0xFF00u, A0, 7)),
                EXL3_TERN_LO16(_mm512_srli_epi32(mB01, 5), _mm512_maskz_slli_epi32(0xFF00u, B0, 7)), 2);
        EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(mA01, 2), _mm512_maskz_slli_epi32(0xFF00u, A0, 10)),
                EXL3_TERN_LO16(_mm512_srli_epi32(mB01, 2), _mm512_maskz_slli_epi32(0xFF00u, B0, 10)), 3);
    }
    const __m512i uA1 = _mm512_mask_srli_epi32(A1, 0x00FFu, A1, 12);
    const __m512i uB1 = _mm512_mask_srli_epi32(B1, 0x00FFu, B1, 12);
    EXL3_S2(_mm512_and_si512(_mm512_srli_epi32(uA1, 1), low16),
            _mm512_and_si512(_mm512_srli_epi32(uB1, 1), low16), 4);
    const __m512i mA12 = _mm512_mask_srli_epi32(A1, 0xFF00u, A2, 20);
    const __m512i mB12 = _mm512_mask_srli_epi32(B1, 0xFF00u, B2, 20);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 10), _mm512_maskz_slli_epi32(0xFF00u, A1, 2)),
            EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 10), _mm512_maskz_slli_epi32(0xFF00u, B1, 2)), 5);
    const __m512i uA2 = _mm512_mask_srli_epi32(A2, 0x00FFu, A2, 12);
    const __m512i uB2 = _mm512_mask_srli_epi32(B2, 0x00FFu, B2, 12);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 9), _mm512_maskz_slli_epi32(0x00FFu, A1, 11)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 9), _mm512_maskz_slli_epi32(0x00FFu, B1, 11)), 6);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 6), _mm512_maskz_slli_epi32(0x00FFu, A1, 14)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 6), _mm512_maskz_slli_epi32(0x00FFu, B1, 14)), 7);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 11), _mm512_maskz_slli_epi32(0x00FFu, A2r, 9)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 11), _mm512_maskz_slli_epi32(0x00FFu, B2r, 9)), 8);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 8), _mm512_maskz_slli_epi32(0x00FFu, A2r, 12)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 8), _mm512_maskz_slli_epi32(0x00FFu, B2r, 12)), 9);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(A0, 1), 0xFF00u, A0, 13)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 19), _mm512_mask_slli_epi32(_mm512_slli_epi32(B0, 1), 0xFF00u, B0, 13)), 10);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 16), _mm512_maskz_slli_epi32(0x00FFu, A0, 4)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 16), _mm512_maskz_slli_epi32(0x00FFu, B0, 4)), 11);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 7), _mm512_maskz_slli_epi32(0xFF00u, A1, 5)),
            EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 7), _mm512_maskz_slli_epi32(0xFF00u, B1, 5)), 12);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(mA12, 4), _mm512_maskz_slli_epi32(0xFF00u, A1, 8)),
            EXL3_TERN_LO16(_mm512_srli_epi32(mB12, 4), _mm512_maskz_slli_epi32(0xFF00u, B1, 8)), 13);
    EXL3_S2(_mm512_and_si512(_mm512_srli_epi32(uA2, 3), low16),
            _mm512_and_si512(_mm512_srli_epi32(uB2, 3), low16), 14);
    EXL3_S2(_mm512_and_si512(uA2, low16),
            _mm512_and_si512(uB2, low16), 15);
#undef EXL3_S2
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k8_1(const uint32_t* w, const float* xkp, __m512 (&a)[N]) {
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i p0 = _mm512_loadu_si512(w), p1 = _mm512_loadu_si512(w + 16);
    const __m512i w0  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx8_0),  p1);
    const __m512i w1  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx8_1),  p1);
    const __m512i w2  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx8_2),  p1);
    const __m512i w3  = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx8_3),  p1);
    const __m512i w3r = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx8_3r), p1);
    const __m512i shU  = _mm512_load_si512(kSh8U);
    const __m512i shR8 = _mm512_load_si512(kSh8R8);
    const __m512i shL8 = _mm512_load_si512(kSh8L8);
    const __m512i u0 = _mm512_shuffle_epi8(w0, shU);
    const __m512i u1 = _mm512_shuffle_epi8(w1, shU);
    const __m512i u2 = _mm512_shuffle_epi8(w2, shU);
    const __m512i u3 = _mm512_shuffle_epi8(w3, shU);
#define EXL3_S1P(st0, r0, st1, r1) do { \
        __m512 _f0, _f1; \
        EXL3_BSUM_PAIR((st0), (st1), _f0, _f1); \
        const float* _xr0 = xkp + (r0) * N; \
        const float* _xr1 = xkp + (r1) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f0, _mm512_set1_ps(_xr0[_i]), a[_i]); \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f1, _mm512_set1_ps(_xr1[_i]), a[_i]); \
    } while (0)
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u0, 12), _mm512_maskz_slli_epi32(0x00FFu, w3r, 4)), 0,
             _mm512_or_si512(_mm512_shuffle_epi8(u0, shR8), _mm512_shuffle_epi8(w3r, shL8)), 1);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u1, 12), _mm512_maskz_slli_epi32(0x00FFu, w0,  4)), 2,
             _mm512_or_si512(_mm512_shuffle_epi8(u1, shR8), _mm512_shuffle_epi8(w0,  shL8)), 3);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u2, 12), _mm512_maskz_slli_epi32(0x00FFu, w1,  4)), 4,
             _mm512_or_si512(_mm512_shuffle_epi8(u2, shR8), _mm512_shuffle_epi8(w1,  shL8)), 5);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u3, 12), _mm512_maskz_slli_epi32(0x00FFu, w2,  4)), 6,
             _mm512_or_si512(_mm512_shuffle_epi8(u3, shR8), _mm512_shuffle_epi8(w2,  shL8)), 7);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u0, 4),  _mm512_maskz_slli_epi32(0x00FFu, w3r, 12)), 8,
             _mm512_and_si512(u0, low16), 9);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u1, 4),  _mm512_maskz_slli_epi32(0x00FFu, w0,  12)), 10,
             _mm512_and_si512(u1, low16), 11);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u2, 4),  _mm512_maskz_slli_epi32(0x00FFu, w1,  12)), 12,
             _mm512_and_si512(u2, low16), 13);
    EXL3_S1P(EXL3_TERN_LO16(_mm512_srli_epi32(u3, 4),  _mm512_maskz_slli_epi32(0x00FFu, w2,  12)), 14,
             _mm512_and_si512(u3, low16), 15);
#undef EXL3_S1P
}

template <int N>
EXL3_T EXL3_AINLINE void tile_k8_2(const uint32_t* wA, const uint32_t* wB, const float* xkp, __m512 (&aA)[N],
                             __m512 (&aB)[N]) {
    EXL3_PAIR_CONSTS
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i pA0 = _mm512_loadu_si512(wA), pA1 = _mm512_loadu_si512(wA + 16);
    const __m512i pB0 = _mm512_loadu_si512(wB), pB1 = _mm512_loadu_si512(wB + 16);
    const __m512i ix0  = _mm512_load_si512(kIx8_0);
    const __m512i ix1  = _mm512_load_si512(kIx8_1);
    const __m512i ix2  = _mm512_load_si512(kIx8_2);
    const __m512i ix3  = _mm512_load_si512(kIx8_3);
    const __m512i ix3r = _mm512_load_si512(kIx8_3r);
    const __m512i A0  = _mm512_permutex2var_epi32(pA0, ix0,  pA1);
    const __m512i B0  = _mm512_permutex2var_epi32(pB0, ix0,  pB1);
    const __m512i A1  = _mm512_permutex2var_epi32(pA0, ix1,  pA1);
    const __m512i B1  = _mm512_permutex2var_epi32(pB0, ix1,  pB1);
    const __m512i A2  = _mm512_permutex2var_epi32(pA0, ix2,  pA1);
    const __m512i B2  = _mm512_permutex2var_epi32(pB0, ix2,  pB1);
    const __m512i A3  = _mm512_permutex2var_epi32(pA0, ix3,  pA1);
    const __m512i B3  = _mm512_permutex2var_epi32(pB0, ix3,  pB1);
    const __m512i A3r = _mm512_permutex2var_epi32(pA0, ix3r, pA1);
    const __m512i B3r = _mm512_permutex2var_epi32(pB0, ix3r, pB1);
    const __m512i shU  = _mm512_load_si512(kSh8U);
    const __m512i shR8 = _mm512_load_si512(kSh8R8);
    const __m512i shL8 = _mm512_load_si512(kSh8L8);
    const __m512i uA0 = _mm512_shuffle_epi8(A0, shU);
    const __m512i uB0 = _mm512_shuffle_epi8(B0, shU);
    const __m512i uA1 = _mm512_shuffle_epi8(A1, shU);
    const __m512i uB1 = _mm512_shuffle_epi8(B1, shU);
    const __m512i uA2 = _mm512_shuffle_epi8(A2, shU);
    const __m512i uB2 = _mm512_shuffle_epi8(B2, shU);
    const __m512i uA3 = _mm512_shuffle_epi8(A3, shU);
    const __m512i uB3 = _mm512_shuffle_epi8(B3, shU);
#define EXL3_S2(sA, sB, r) do { \
        __m512 _fA, _fB; \
        EXL3_BSUM_PAIR((sA), (sB), _fA, _fB); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 12), _mm512_maskz_slli_epi32(0x00FFu, A3r, 4)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 12), _mm512_maskz_slli_epi32(0x00FFu, B3r, 4)), 0);
    EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA0, shR8), _mm512_shuffle_epi8(A3r, shL8)),
            _mm512_or_si512(_mm512_shuffle_epi8(uB0, shR8), _mm512_shuffle_epi8(B3r, shL8)), 1);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 12), _mm512_maskz_slli_epi32(0x00FFu, A0,  4)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 12), _mm512_maskz_slli_epi32(0x00FFu, B0,  4)), 2);
    EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA1, shR8), _mm512_shuffle_epi8(A0,  shL8)),
            _mm512_or_si512(_mm512_shuffle_epi8(uB1, shR8), _mm512_shuffle_epi8(B0,  shL8)), 3);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 12), _mm512_maskz_slli_epi32(0x00FFu, A1,  4)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 12), _mm512_maskz_slli_epi32(0x00FFu, B1,  4)), 4);
    EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA2, shR8), _mm512_shuffle_epi8(A1,  shL8)),
            _mm512_or_si512(_mm512_shuffle_epi8(uB2, shR8), _mm512_shuffle_epi8(B1,  shL8)), 5);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA3, 12), _mm512_maskz_slli_epi32(0x00FFu, A2,  4)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB3, 12), _mm512_maskz_slli_epi32(0x00FFu, B2,  4)), 6);
    EXL3_S2(_mm512_or_si512(_mm512_shuffle_epi8(uA3, shR8), _mm512_shuffle_epi8(A2,  shL8)),
            _mm512_or_si512(_mm512_shuffle_epi8(uB3, shR8), _mm512_shuffle_epi8(B2,  shL8)), 7);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA0, 4),  _mm512_maskz_slli_epi32(0x00FFu, A3r, 12)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB0, 4),  _mm512_maskz_slli_epi32(0x00FFu, B3r, 12)), 8);
    EXL3_S2(_mm512_and_si512(uA0, low16), _mm512_and_si512(uB0, low16), 9);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA1, 4),  _mm512_maskz_slli_epi32(0x00FFu, A0,  12)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB1, 4),  _mm512_maskz_slli_epi32(0x00FFu, B0,  12)), 10);
    EXL3_S2(_mm512_and_si512(uA1, low16), _mm512_and_si512(uB1, low16), 11);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA2, 4),  _mm512_maskz_slli_epi32(0x00FFu, A1,  12)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB2, 4),  _mm512_maskz_slli_epi32(0x00FFu, B1,  12)), 12);
    EXL3_S2(_mm512_and_si512(uA2, low16), _mm512_and_si512(uB2, low16), 13);
    EXL3_S2(EXL3_TERN_LO16(_mm512_srli_epi32(uA3, 4),  _mm512_maskz_slli_epi32(0x00FFu, A2,  12)),
            EXL3_TERN_LO16(_mm512_srli_epi32(uB3, 4),  _mm512_maskz_slli_epi32(0x00FFu, B2,  12)), 14);
    EXL3_S2(_mm512_and_si512(uA3, low16), _mm512_and_si512(uB3, low16), 15);
#undef EXL3_S2
}

template <int K2>
EXL3_T inline __m512i gather_words(const RowTab<K2>& T, const int32_t (&idx)[16][16], const uint16_t* hi, int r,
                                   __m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i ix = _mm512_loadu_si512((const void*) idx[r]);
    __m512i v = _mm512_permutex2var_epi32(p0, ix, p1);
    if constexpr (4 * K2 > 32) {
        if (hi[r] != 0) v = _mm512_mask_blend_epi32((__mmask16) hi[r], v, _mm512_permutex2var_epi32(p2, ix, p3));
    }
    (void) T;
    return v;
}

template <int K2>
EXL3_T void band_avx512(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* out /* 128 */) {
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    __m512 acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = _mm512_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    if constexpr (K2 == 6 || K2 == 8) {
        for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
            const char* pf = (const char*) (row + 4 * row_words);
            for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
            const float* xkp = xh + ks * 16;
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(xkp) : : "memory");
#endif
            for (int t = 0; t < 8; t += 2) {
                __m512 aA[1] = {acc[t]}, aB[1] = {acc[t + 1]};
                if constexpr (K2 == 6) tile_k6_2<1>(row + t * W, row + (t + 1) * W, xkp, aA, aB);
                else tile_k8_2<1>(row + t * W, row + (t + 1) * W, xkp, aA, aB);
                acc[t] = aA[0];
                acc[t + 1] = aB[0];
            }
        }
        for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out + t * 16, acc[t]);
        return;
    }
    static constexpr RowTab<K2> T = make_rowtab<K2>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        // the band's 8 tiles of this slice are contiguous; the next slices' are one row of tiles on
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk = xh + ks * 16;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a = acc[t];
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<K2>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<K2>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512i bs = EXL3_BSUM(_mm512_mullo_epi32(st, mult));
                a = _mm512_fmadd_ps(_mm512_cvtepi32_ps(bs), _mm512_set1_ps(xk[r]), a);
            }
            acc[t] = a;
        }
    }
    for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out + t * 16, acc[t]);
}

// band_avx512 for N activations at once (xh[i] -> out[i]), as exllamav3's CPU kernel takes up to 4 token rows: each
// tile row's 16 states are pulled out and byte-summed once, then one FMA per activation - activation i's FMAs are
// band_avx512's for it alone, in its order, so out[i] is the same bit for bit.  An extra activation costs one FMA of
// the row's ~12 instructions.  (The tiles' accumulators live in memory, loaded once a tile and slice as there: only
// the N of the tile in hand take registers.)
template <int K2, int N>
EXL3_T void band_avx512_n(const Exl3Part& m, const float* const* xh, int tc0, int ks0, int ks1,
                          float* const* out /* N x 128 */) {
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    __m512 acc[8][N];
    for (int t = 0; t < 8; ++t)
        for (int i = 0; i < N; ++i) acc[t][i] = _mm512_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    if constexpr (K2 == 6 || K2 == 8) {
        alignas(64) float xk[16][N];
        for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
            const char* pf = (const char*) (row + 4 * row_words);
            for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
            const float* xkp = nullptr;
            if constexpr (N == 1) {
                xkp = xh[0] + ks * 16;
            } else {
                for (int r = 0; r < 16; ++r)
                    for (int i = 0; i < N; ++i) xk[r][i] = xh[i][ks * 16 + r];
                xkp = &xk[0][0];
            }
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" : "+r"(xkp) : : "memory");
#endif
            if constexpr (N == 1) {
                for (int t = 0; t < 8; t += 2) {
                    __m512 aA[N], aB[N];
                    for (int i = 0; i < N; ++i) aA[i] = acc[t][i], aB[i] = acc[t + 1][i];
                    if constexpr (K2 == 6) tile_k6_2<N>(row + t * W, row + (t + 1) * W, xkp, aA, aB);
                    else tile_k8_2<N>(row + t * W, row + (t + 1) * W, xkp, aA, aB);
                    for (int i = 0; i < N; ++i) acc[t][i] = aA[i], acc[t + 1][i] = aB[i];
                }
            } else {
                for (int t = 0; t < 8; ++t) {
                    __m512 a[N];
                    for (int i = 0; i < N; ++i) a[i] = acc[t][i];
                    if constexpr (K2 == 6) tile_k6_1<N>(row + t * W, xkp, a);
                    else tile_k8_1<N>(row + t * W, xkp, a);
                    for (int i = 0; i < N; ++i) acc[t][i] = a[i];
                }
            }
        }
        for (int i = 0; i < N; ++i)
            for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out[i] + t * 16, acc[t][i]);
        return;
    }
    static constexpr RowTab<K2> T = make_rowtab<K2>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a[N];
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) a[i] = acc[t][i];
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<K2>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<K2>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512 f = _mm512_cvtepi32_ps(EXL3_BSUM(_mm512_mullo_epi32(st, mult)));
#pragma GCC unroll 8
                for (int i = 0; i < N; ++i) a[i] = _mm512_fmadd_ps(f, _mm512_set1_ps(xk[i][r]), a[i]);
            }
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) acc[t][i] = a[i];
        }
    }
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 8; ++t) _mm512_storeu_ps(out[i] + t * 16, acc[t][i]);
}

// rows_avx512_n: slices [ks0, ks1) of the tile columns [t0, t1) - a split-K piece, or a run of its columns - for N
// activations (xh[i] -> acc[i], indexed by column; columns 16 t0 .. 16 t1 overwritten).  The tile rows are read in
// memory order, where a band's tiles are 1 KB runs a whole tile row apart: 40 threads of a 2-socket Xeon 6152 read a K4
// expert from DRAM in 0.14 ms in pieces, 0.21 in bands (~90 vs ~60 GB/s), the kernel the same.  A tile's 16 sums per
// activation live in acc between slices; each row's decode and FMAs are band_avx512's, so acc[i] is the N = 1 call's
// for xh[i] alone, bit for bit, whatever the columns' run.  The prefetch runs 16 tiles ahead in the job's own order
// (into the next slice past the run's end, not the next job's columns)
template <int K2, int N>
EXL3_T void rows_avx512_n(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                          float* const* acc) {
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    if constexpr (K2 == 5 || K2 == 6 || K2 == 7 || K2 == 8) {
        if constexpr (N == 1) {
            for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[0] + c, _mm512_setzero_ps());
            for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
                const float* xkp = xh[0] + ks * 16;
#if defined(__GNUC__) || defined(__clang__)
                asm volatile("" : "+r"(xkp) : : "memory");
#endif
                int t = t0;
                for (; t + 1 < t1; t += 2) {
                    const uint32_t* wA = row + (size_t) t * W;
                    const uint32_t* wB = wA + W;
                    const uint32_t* pf = t + 16 < t1 || span == ld ? wA + 16 * W
                                                                   : row + row_words + (size_t) (t + 16 - span) * W;
                    for (int l = 0; l < 2 * W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
                    __m512 aA[1] = {_mm512_loadu_ps(acc[0] + t * 16)};
                    __m512 aB[1] = {_mm512_loadu_ps(acc[0] + (t + 1) * 16)};
                    if constexpr (K2 == 5) tile_k5_2<1>(wA, wB, xkp, aA, aB);
                    else if constexpr (K2 == 6) tile_k6_2<1>(wA, wB, xkp, aA, aB);
                    else if constexpr (K2 == 7) tile_k7_2<1>(wA, wB, xkp, aA, aB);
                    else tile_k8_2<1>(wA, wB, xkp, aA, aB);
                    _mm512_storeu_ps(acc[0] + t * 16, aA[0]);
                    _mm512_storeu_ps(acc[0] + (t + 1) * 16, aB[0]);
                }
                for (; t < t1; ++t) {
                    const uint32_t* w = row + (size_t) t * W;
                    const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W
                                                                   : row + row_words + (size_t) (t + 16 - span) * W;
                    for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
                    __m512 a[1] = {_mm512_loadu_ps(acc[0] + t * 16)};
                    if constexpr (K2 == 5) tile_k5_1<1>(w, xkp, a);
                    else if constexpr (K2 == 6) tile_k6_1<1>(w, xkp, a);
                    else if constexpr (K2 == 7) tile_k7_1<1>(w, xkp, a);
                    else tile_k8_1<1>(w, xkp, a);
                    _mm512_storeu_ps(acc[0] + t * 16, a[0]);
                }
            }
            return;
        } else {
            // L1-resident column tiling for N >= 2: keeps local accumulators (TB * N * 64B <= 8 KB) hot in L1d
            // across all ks slices and stores to acc[i] only once at the end, avoiding L1 thrashing and write-allocate
            // traffic while preserving exact ks=ks0..ks1-1 summation order (bit-for-bit identical).
            constexpr int TB = (N <= 2) ? 32 : 16;
            alignas(64) float xk_all[16][16][N];
            alignas(64) float lacc[TB][N][16];
            for (int tb = t0; tb < t1; tb += TB) {
                const int tb1 = (tb + TB < t1) ? (tb + TB) : t1;
                const int tn = tb1 - tb;
                for (int lt = 0; lt < tn; ++lt)
                    for (int i = 0; i < N; ++i) _mm512_store_ps(lacc[lt][i], _mm512_setzero_ps());
                for (int ks_b = ks0; ks_b < ks1; ks_b += 16) {
                    const int ks_e = (ks_b + 16 < ks1) ? (ks_b + 16) : ks1;
                    const int nks = ks_e - ks_b;
                    for (int k = 0; k < nks; ++k) {
                        const int ks = ks_b + k;
                        for (int r = 0; r < 16; ++r)
                            for (int i = 0; i < N; ++i) xk_all[k][r][i] = xh[i][ks * 16 + r];
                    }
                    const uint32_t* rptr = m.trellis + (size_t) ks_b * row_words;
                    for (int k = 0; k < nks; ++k, rptr += row_words) {
                        const float* xkp = &xk_all[k][0][0];
#if defined(__GNUC__) || defined(__clang__)
                        asm volatile("" : "+r"(xkp) : : "memory");
#endif
                        for (int lt = 0; lt < tn; ++lt) {
                            const int t = tb + lt;
                            const uint32_t* w = rptr + (size_t) t * W;
                            const uint32_t* pf = (lt + 8 < tn) ? (w + 8 * W)
                                                               : (rptr + row_words + (size_t) (tb + lt + 8 - tn) * W);
                            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
                            __m512 a[N];
                            for (int i = 0; i < N; ++i) a[i] = _mm512_load_ps(lacc[lt][i]);
                            if constexpr (K2 == 5) tile_k5_1<N>(w, xkp, a);
                            else if constexpr (K2 == 6) tile_k6_1<N>(w, xkp, a);
                            else if constexpr (K2 == 7) tile_k7_1<N>(w, xkp, a);
                            else tile_k8_1<N>(w, xkp, a);
                            for (int i = 0; i < N; ++i) _mm512_store_ps(lacc[lt][i], a[i]);
                        }
                    }
                }
                for (int lt = 0; lt < tn; ++lt) {
                    const int t = tb + lt;
                    for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, _mm512_load_ps(lacc[lt][i]));
                }
            }
            return;
        }
    }
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
    static constexpr RowTab<K2> T = make_rowtab<K2>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        float xk[N][16];
        for (int i = 0; i < N; ++i)
            for (int r = 0; r < 16; ++r) xk[i][r] = xh[i][ks * 16 + r];
        for (int t = t0; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * W;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W : row + row_words + (size_t) (t + 16 - span) * W;
            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
            __m512 a[N];
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<K2>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<K2>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512 f = _mm512_cvtepi32_ps(EXL3_BSUM(_mm512_mullo_epi32(st, mult)));
#pragma GCC unroll 8
                for (int i = 0; i < N; ++i) a[i] = _mm512_fmadd_ps(f, _mm512_set1_ps(xk[i][r]), a[i]);
            }
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
}
#undef EXL3_TERN_LO16
#undef EXL3_PAIR_CONSTS
#undef EXL3_BSUM_PAIR

// band_gemm: a band's byte-sum products for many activations - each chunk of kGemmK inputs decoded ONCE into F32
// (wc, in L2), then multiplied as a GEMM: tiles of TB activations x 64 columns, the sums in registers, two FMAs a
// load.  The prompt path's CPU rows, where an expert serves tens to hundreds of tokens: one decode (~6 instructions a
// 16-weight row) for all of them instead of one per kExl3CpuMaxN.
template <int K2>
EXL3_T void decode_chunk(const Exl3Part& m, int tc0, int ks0, int ks1, float* wc /* (ks1 - ks0) 16 x 128 */) {
    constexpr int W = 4 * K2;
    static constexpr RowTab<K2> T = make_rowtab<K2>();
    constexpr auto ld_mask = [](int n) -> __mmask16 {
        return n >= 16 ? (__mmask16) 0xffffu : n <= 0 ? (__mmask16) 0 : (__mmask16) ((1u << n) - 1u);
    };
    constexpr __mmask16 m0 = ld_mask(W), m1 = ld_mask(W - 16), m2 = ld_mask(W - 32), m3 = ld_mask(W - 48);
    const size_t row_words = (size_t) (m.n / 16) * W;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    EXL3_BSUM_CONSTS
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        float* wr = wc + (size_t) (ks - ks0) * 16 * 128;
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = row + t * W;
            const __m512i p0 = _mm512_maskz_loadu_epi32(m0, w);
            const __m512i p1 = m1 ? _mm512_maskz_loadu_epi32(m1, w + 16) : _mm512_setzero_si512();
            const __m512i p2 = m2 ? _mm512_maskz_loadu_epi32(m2, w + 32) : _mm512_setzero_si512();
            const __m512i p3 = m3 ? _mm512_maskz_loadu_epi32(m3, w + 48) : _mm512_setzero_si512();
#pragma GCC unroll 16
            for (int r = 0; r < 16; ++r) {
                const __m512i wa = gather_words<K2>(T, T.i0, T.hi0, r, p0, p1, p2, p3);
                const __m512i wb = gather_words<K2>(T, T.i1, T.hi1, r, p0, p1, p2, p3);
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(wb, _mm512_loadu_si512((const void*) T.sr[r])),
                                    _mm512_sllv_epi32(wa, _mm512_loadu_si512((const void*) T.sl[r]))),
                    low16);
                const __m512i bs = EXL3_BSUM(_mm512_mullo_epi32(st, mult));
                _mm512_store_ps(wr + r * 128 + t * 16, _mm512_cvtepi32_ps(bs));
            }
        }
    }
}

// acc[t][0..128) += sum_{k < kr} x[t][k] wc[k][..] for TB activations
template <int TB>
EXL3_T void gemm_tile(const float* wc, int kr, const float* const* x, float* const* acc) {
    for (int cb = 0; cb < 128; cb += 64) {
        __m512 a[TB][4];
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) a[t][j] = _mm512_loadu_ps(acc[t] + cb + j * 16);
        const float* w = wc + cb;
        for (int k = 0; k < kr; ++k, w += 128) {
            const __m512 w0 = _mm512_load_ps(w), w1 = _mm512_load_ps(w + 16), w2 = _mm512_load_ps(w + 32),
                         w3 = _mm512_load_ps(w + 48);
#pragma GCC unroll 8
            for (int t = 0; t < TB; ++t) {
                const __m512 xv = _mm512_set1_ps(x[t][k]);
                a[t][0] = _mm512_fmadd_ps(xv, w0, a[t][0]);
                a[t][1] = _mm512_fmadd_ps(xv, w1, a[t][1]);
                a[t][2] = _mm512_fmadd_ps(xv, w2, a[t][2]);
                a[t][3] = _mm512_fmadd_ps(xv, w3, a[t][3]);
            }
        }
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) _mm512_storeu_ps(acc[t] + cb + j * 16, a[t][j]);
    }
}

// nb bands from tile column tc0 (acc[t]: the activation's 128 nb outputs from there): each chunk of the inputs is
// taken for every band in turn, so the activations' chunk (n x kGemmK floats) comes from L2 for the nb bands - an
// expert's rows are its own tokens, and with a job a band they came from DRAM again for every band (~16x the
// expert's weights in bytes)
template <int K2>
EXL3_T void band_gemm_avx512(const Exl3Part& m, const float* const* xh, int n, int tc0, int nb,
                             float* const* acc, float* wc) {
    constexpr int KS = kGemmK / 16;
    constexpr int TB = 6;   // 24 sums + 4 weights + the activation: 29 of the 32 registers
    for (int t = 0; t < n; ++t) std::memset(acc[t], 0, (size_t) nb * 128 * sizeof(float));
    std::vector<float*> ab((size_t) n);
    for (int ks0 = 0; ks0 < m.k / 16; ks0 += KS) {
        const int ks1 = std::min(m.k / 16, ks0 + KS), kr = (ks1 - ks0) * 16;
        for (int bb = 0; bb < nb; ++bb) {
            decode_chunk<K2>(m, tc0 + 8 * bb, ks0, ks1, wc);
            for (int t = 0; t < n; ++t) ab[(size_t) t] = acc[t] + bb * 128;
            float* const* ap = ab.data();
            int t = 0;
            for (; t + TB <= n; t += TB) {
                const float* xp[TB];
                for (int i = 0; i < TB; ++i) xp[i] = xh[t + i] + ks0 * 16;
                gemm_tile<TB>(wc, kr, xp, ap + t);
            }
            if (t < n) {   // the last 1..TB-1 activations in one pass too
                const float* xp[TB];
                for (int i = 0; i < n - t; ++i) xp[i] = xh[t + i] + ks0 * 16;
                switch (n - t) {
                    case 1: gemm_tile<1>(wc, kr, xp, ap + t); break;
                    case 2: gemm_tile<2>(wc, kr, xp, ap + t); break;
                    case 3: gemm_tile<3>(wc, kr, xp, ap + t); break;
                    case 4: gemm_tile<4>(wc, kr, xp, ap + t); break;
                    default: gemm_tile<5>(wc, kr, xp, ap + t); break;
                }
            }
        }
    }
}
