// Project Maya - nemochonk
//
// Standalone exactness test for all IQ / K-quant kernels:
//   - CPU RAM-offload MoE lane (nc_cpu_iq_moe.cpp): single-socket & multi-socket NUMA split,
//     homogeneous and mixed (up_type != dn_type) across all 10 IQ/K types + MXFP4.
//   - GPU backend (nc_iq_gpu.cu, CUDA / HIP / SYCL): decode/verify dp4a, grouped prefill dp4a
//     (global + wave_local), HIP RDNA BF16 WMMA grouped prefill, dequant_to_f16, dense dp4a,
//     and Q6_K embeddings — every kernel verified against CPU nc::dequantize_row + FP32 dot.
#include "nc_cpu_iq_moe.h"
#include "nc_gguf.h"
#include "nc_quant.h"
#include "nc_threads.h"

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
#include "gpu/nc_iq_gpu.h"
#define NC_TEST_HAS_GPU 1
#else
#define NC_TEST_HAS_GPU 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s = x;
        return x;
    }
    uint8_t next_u8() { return (uint8_t) (next_u64() & 0xffu); }
    float   next_f32(float lo, float hi) {
        const double u = (double) (next_u64() >> 11) * (1.0 / (double) (1ull << 53));
        return (float) (lo + (hi - lo) * u);
    }
};

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int            exp  = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t       mant = u & 0x7fffffu;
    if (exp <= 0) { return (uint16_t) sign; }
    if (exp >= 31) { return (uint16_t) (sign | 0x7bffu); }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t) h << 16;
    float    f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

float clamped_relu2(float v) {
    if (v <= 0.0f) { return 0.0f; }
    if (v >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(v * 0.0625f);
    return t * t;
}

void put_u16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

// Fill [n_rows, n_in] quantized weight tensor with deterministic valid random blocks.
std::vector<uint8_t> make_random_weights(uint32_t type, int n_rows, int n_in, uint64_t seed) {
    Rng            rng(seed);
    const size_t   rb = nc::row_bytes(type, (uint64_t) n_in);
    std::vector<uint8_t> buf((size_t) n_rows * rb);
    for (size_t i = 0; i < buf.size(); ++i) { buf[i] = rng.next_u8(); }

    const nc::type_info * ti = nc::get_type_info(type);
    const int    bs = (int) ti->block;
    const size_t bb = (size_t) ti->bytes;
    const int    nb = n_in / bs;
    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = buf.data() + (size_t) r * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = row + (size_t) b * bb;
            const float d_pos = rng.next_f32(0.015f, 0.08f);
            const float d_sgn = (rng.next_u8() & 1u) ? d_pos : -d_pos;
            switch (type) {
                case nc::T_IQ2_XXS:
                case nc::T_IQ2_XS:
                case nc::T_IQ2_S:
                case nc::T_IQ3_XXS:
                case nc::T_IQ3_S:
                case nc::T_IQ4_XS:
                    put_u16(blk + 0, f32_to_f16(d_sgn));
                    break;
                case nc::T_Q2_K:
                    put_u16(blk + 80, f32_to_f16(d_pos));
                    put_u16(blk + 82, f32_to_f16(rng.next_f32(0.005f, 0.04f)));
                    break;
                case nc::T_Q3_K:
                    put_u16(blk + 108, f32_to_f16(d_sgn));
                    break;
                case nc::T_Q4_K:
                    put_u16(blk + 0, f32_to_f16(d_pos));
                    put_u16(blk + 2, f32_to_f16(rng.next_f32(0.005f, 0.04f)));
                    break;
                case nc::T_Q6_K:
                    put_u16(blk + 208, f32_to_f16(d_sgn));
                    break;
                case nc::T_MXFP4:
                    blk[0] = (uint8_t) (124u + (rng.next_u8() & 3u));  // E8M0 in [0.125, 1.0]
                    break;
                default:
                    std::fprintf(stderr, "unsupported type %u in make_random_weights\n", type);
                    std::exit(2);
            }
        }
    }
    return buf;
}

// Reconstruct the exact FP32 activation represented by block-32 Q8_0 (matching both GPU dp4a & CPU IQ).
void quantize_q8_32_host(const float * x, int n_in, int rows,
                         std::vector<int8_t> & xq, std::vector<float> & xd, std::vector<float> & x_rec) {
    xq.resize((size_t) rows * (size_t) n_in);
    xd.resize((size_t) rows * (size_t) (n_in >> 5));
    x_rec.resize((size_t) rows * (size_t) n_in);
    for (int r = 0; r < rows; ++r) {
        const float * xr = x + (size_t) r * (size_t) n_in;
        for (int b = 0; b < (n_in >> 5); ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(xr[b * 32 + i]);
                if (a > amax) { amax = a; }
            }
            const float d    = amax * (1.0f / 127.0f);
            const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            xd[(size_t) r * (size_t) (n_in >> 5) + (size_t) b] = d;
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::lrintf(xr[b * 32 + i] * invd);
                const int8_t qc = (int8_t) std::max(-127, std::min(127, q));
                xq[(size_t) r * (size_t) n_in + (size_t) (b * 32 + i)] = qc;
                x_rec[(size_t) r * (size_t) n_in + (size_t) (b * 32 + i)] = (float) qc * d;
            }
        }
    }
}

struct ErrStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    float rms_rel = 0.0f;
};

ErrStats compare_vecs(const float * got, const float * ref, size_t n) {
    ErrStats st;
    double   sum_e2 = 0.0;
    double   sum_r2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            st.max_abs = 1e30f;
            st.max_rel = 1e30f;
            st.rms_rel = 1e30f;
            return st;
        }
        const float e = std::fabs(got[i] - ref[i]);
        if (e > st.max_abs) { st.max_abs = e; }
        const float denom = std::max(std::fabs(ref[i]), 1e-2f);
        const float rel   = e / denom;
        if (rel > st.max_rel) { st.max_rel = rel; }
        sum_e2 += (double) e * (double) e;
        sum_r2 += (double) ref[i] * (double) ref[i];
    }
    st.rms_rel = (sum_r2 > 0.0) ? (float) std::sqrt(sum_e2 / sum_r2) : (float) std::sqrt(sum_e2);
    return st;
}

static const uint32_t kAllIqTypes[] = {
    nc::T_IQ2_XXS, nc::T_IQ2_XS, nc::T_IQ2_S, nc::T_IQ3_XXS, nc::T_IQ3_S,
    nc::T_IQ4_XS,  nc::T_Q2_K,   nc::T_Q3_K,  nc::T_Q4_K,    nc::T_Q6_K,
};

// ================================================================================================
// CPU IQ MoE tests (single-socket + multi-socket NUMA row-split + mixed types)
// ================================================================================================

bool test_cpu_iq_pair(nc::thread_pool & p0, nc::thread_pool & p1,
                      uint32_t up_type, uint32_t dn_type, int T, int n_pools) {
    const int n_exp = 6;
    const int k     = 3;
    const int L     = 256;
    const int Fx    = 512;

    Rng rng(0x12345678ull ^ ((uint64_t) up_type << 24) ^ ((uint64_t) dn_type << 16) ^ (uint64_t) (T * 31 + n_pools));

    const size_t up_rb = nc::row_bytes(up_type, (uint64_t) L);
    const size_t dn_rb = nc::row_bytes(dn_type, (uint64_t) Fx);
    const size_t up_es = (size_t) Fx * up_rb;
    const size_t dn_es = (size_t) L * dn_rb;

    std::vector<uint8_t> W_up = make_random_weights(up_type, n_exp * Fx, L, rng.next_u64());
    std::vector<uint8_t> W_dn = make_random_weights(dn_type, n_exp * L, Fx, rng.next_u64());

    std::vector<float> latent((size_t) T * (size_t) L);
    for (float & v : latent) { v = rng.next_f32(-1.2f, 1.2f); }

    // Build router assignments (T * k) and CSR grouping
    std::vector<std::vector<std::pair<int, float>>> by_exp(n_exp);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < k; ++s) {
            const int   e = (int) (rng.next_u64() % (uint64_t) n_exp);
            const float w = rng.next_f32(0.1f, 0.9f);
            by_exp[e].push_back({t, w});
        }
    }
    std::vector<int32_t> uniq_eids, exp_off, pair_toks;
    std::vector<float>   pair_wts;
    exp_off.push_back(0);
    for (int e = 0; e < n_exp; ++e) {
        if (by_exp[e].empty()) { continue; }
        uniq_eids.push_back(e);
        for (const auto & pr : by_exp[e]) {
            pair_toks.push_back(pr.first);
            pair_wts.push_back(pr.second);
        }
        exp_off.push_back((int32_t) pair_toks.size());
    }
    const int n_uniq = (int) uniq_eids.size();

    // Exact FP32 reference using nc::dequantize_row
    std::vector<float> ref_out((size_t) T * (size_t) L, 0.0f);
    std::vector<float> wrow_up(L), wrow_dn(Fx), h_tmp(Fx);
    for (int u = 0; u < n_uniq; ++u) {
        const int       e    = uniq_eids[u];
        const uint8_t * w_up = W_up.data() + (size_t) e * up_es;
        const uint8_t * w_dn = W_dn.data() + (size_t) e * dn_es;
        for (int p = exp_off[u]; p < exp_off[u + 1]; ++p) {
            const int     t  = pair_toks[p];
            const float   wt = pair_wts[p];
            const float * x  = latent.data() + (size_t) t * (size_t) L;
            for (int r = 0; r < Fx; ++r) {
                nc::dequantize_row(up_type, w_up + (size_t) r * up_rb, wrow_up.data(), L);
                double acc = 0.0;
                for (int i = 0; i < L; ++i) { acc += (double) wrow_up[i] * (double) x[i]; }
                h_tmp[r] = clamped_relu2((float) acc);
            }
            float * dst = ref_out.data() + (size_t) t * (size_t) L;
            for (int r = 0; r < L; ++r) {
                nc::dequantize_row(dn_type, w_dn + (size_t) r * dn_rb, wrow_dn.data(), Fx);
                double acc = 0.0;
                for (int i = 0; i < Fx; ++i) { acc += (double) wrow_dn[i] * (double) h_tmp[i]; }
                dst[r] += wt * (float) acc;
            }
        }
    }

    // Build NUMA / single-socket pointer tables
    std::vector<std::vector<const uint8_t *>> up_ptrs_v(n_pools, std::vector<const uint8_t *>(n_uniq));
    std::vector<std::vector<const uint8_t *>> dn_ptrs_v(n_pools, std::vector<const uint8_t *>(n_uniq));
    std::vector<const uint8_t * const *> up_ptrs(n_pools), dn_ptrs(n_pools);
    const int fx_half = Fx / n_pools;
    const int l_half  = L / n_pools;
    for (int node = 0; node < n_pools; ++node) {
        for (int u = 0; u < n_uniq; ++u) {
            const int e = uniq_eids[u];
            up_ptrs_v[node][u] = W_up.data() + (size_t) e * up_es + (size_t) (node * fx_half) * up_rb;
            dn_ptrs_v[node][u] = W_dn.data() + (size_t) e * dn_es + (size_t) (node * l_half) * dn_rb;
        }
        up_ptrs[node] = up_ptrs_v[node].data();
        dn_ptrs[node] = dn_ptrs_v[node].data();
    }

    nc::thread_pool * pools[2] = {&p0, &p1};
    nc::CpuIqMoeScratch scratch;
    std::vector<float> got_out((size_t) T * (size_t) L, 0.0f);
    nc::iq_moe_cpu_batch(pools, n_pools, scratch, up_type, dn_type, n_uniq,
                         up_ptrs.data(), dn_ptrs.data(),
                         exp_off.data(), pair_toks.data(), pair_wts.data(),
                         latent.data(), got_out.data(), T, L, Fx);

    const ErrStats st = compare_vecs(got_out.data(), ref_out.data(), got_out.size());
    // End-to-end uses Q8_0 activations on both up and down (each ~0.4% RMS quantization noise).
    const bool ok = (st.rms_rel < 0.025f);
    if (!ok) {
        std::fprintf(stderr,
                     "FAIL CPU iq_moe_cpu_batch(%s/%s, T=%d, pools=%d): rms_rel=%.5f max_abs=%.5f\n",
                     nc::type_name(up_type), nc::type_name(dn_type), T, n_pools, st.rms_rel, st.max_abs);
    }
    return ok;
}

bool run_cpu_tests() {
    std::printf("CPU IQ MoE tier: %s\n", nc::iq_cpu_tier_name());
    nc::thread_pool p0(4);
    nc::thread_pool p1(2);
    bool all_ok = true;

    for (uint32_t t : kAllIqTypes) {
        if (!nc::iq_cpu_expert_supported(t)) {
            std::fprintf(stderr, "FAIL: iq_cpu_expert_supported(%s) == false\n", nc::type_name(t));
            return false;
        }
        for (int T : {1, 2, 5, 13}) {
            all_ok &= test_cpu_iq_pair(p0, p1, t, t, T, 1);
            all_ok &= test_cpu_iq_pair(p0, p1, t, t, T, 2);
        }
        if (t == nc::T_IQ2_XXS || t == nc::T_IQ2_S) {
            all_ok &= test_cpu_iq_pair(p0, p1, t, t, 64, 1);
            all_ok &= test_cpu_iq_pair(p0, p1, t, t, 64, 2);
        }
    }
    // Homogeneous MXFP4 + mixed-type pairs (including Maya-S IQ2_S / IQ3_XXS)
    const std::pair<uint32_t, uint32_t> mixed[] = {
        {nc::T_MXFP4, nc::T_MXFP4},
        {nc::T_IQ2_S, nc::T_IQ3_XXS},
        {nc::T_IQ3_XXS, nc::T_IQ2_S},
        {nc::T_IQ3_S, nc::T_MXFP4},
        {nc::T_MXFP4, nc::T_IQ3_S},
    };
    for (const auto & pr : mixed) {
        for (int T : {1, 7}) {
            all_ok &= test_cpu_iq_pair(p0, p1, pr.first, pr.second, T, 1);
            all_ok &= test_cpu_iq_pair(p0, p1, pr.first, pr.second, T, 2);
        }
    }

    // Targeted check of the 64-row q8_K CPU split path (split_q8k == true):
    // exercises n_uniq in {1, 3, 4}, Fx in {256, 768, 4096} (up to n_sb_fx=16 / sb_rem[64] boundary),
    // and uneven pair counts per expert (1, 3, 7, 9, 13, 17 -> non-multiples of c_step).
    {
        nc::thread_pool p_wide(8);
        nc::thread_pool * pools[1] = { &p_wide };
        nc::CpuIqMoeScratch scratch;
        struct SplitCase { uint32_t up_t; uint32_t dn_t; int n_uniq; int Fx; std::vector<int> pairs_per_exp; };
        const SplitCase cases[] = {
            { nc::T_IQ2_S,   nc::T_IQ2_S,   1,  256, { 1 } },
            { nc::T_IQ3_XXS, nc::T_IQ3_XXS, 3,  768, { 3, 7, 13 } },
            { nc::T_IQ3_S,   nc::T_IQ2_S,   4,  768, { 1, 9, 5, 17 } },
            { nc::T_IQ2_XS,  nc::T_IQ3_XXS, 1, 4096, { 11 } },
        };
        for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
            const auto & sc = cases[ci];
            const int L = 256, Fx = sc.Fx, n_uniq = sc.n_uniq;
            int T = 0;
            for (int c : sc.pairs_per_exp) { T = std::max(T, c); }
            Rng rng(0x5A170000ull ^ (uint64_t) ci * 997ull);
            const size_t up_rb = nc::row_bytes(sc.up_t, (uint64_t) L);
            const size_t dn_rb = nc::row_bytes(sc.dn_t, (uint64_t) Fx);
            const size_t up_es = (size_t) Fx * up_rb;
            const size_t dn_es = (size_t) L * dn_rb;
            std::vector<uint8_t> W_up = make_random_weights(sc.up_t, n_uniq * Fx, L, rng.next_u64());
            std::vector<uint8_t> W_dn = make_random_weights(sc.dn_t, n_uniq * L, Fx, rng.next_u64());
            std::vector<const uint8_t *> up_p(n_uniq), dn_p(n_uniq);
            for (int u = 0; u < n_uniq; ++u) {
                up_p[u] = W_up.data() + (size_t) u * up_es;
                dn_p[u] = W_dn.data() + (size_t) u * dn_es;
            }
            const uint8_t * const * up_arr[1] = { up_p.data() };
            const uint8_t * const * dn_arr[1] = { dn_p.data() };

            std::vector<float> latent((size_t) T * (size_t) L);
            for (float & v : latent) { v = rng.next_f32(-1.1f, 1.1f); }
            std::vector<int32_t> exp_off(n_uniq + 1, 0), pair_toks;
            std::vector<float>   pair_wts;
            for (int u = 0; u < n_uniq; ++u) {
                for (int p = 0; p < sc.pairs_per_exp[(size_t) u]; ++p) {
                    pair_toks.push_back(p % T);
                    pair_wts.push_back(rng.next_f32(0.15f, 0.85f));
                }
                exp_off[u + 1] = (int32_t) pair_toks.size();
            }

            // FP32 reference
            std::vector<float> ref_out((size_t) T * (size_t) L, 0.0f);
            std::vector<float> wrow_up(L), wrow_dn(Fx), h_tmp(Fx);
            for (int u = 0; u < n_uniq; ++u) {
                for (int p = exp_off[u]; p < exp_off[u + 1]; ++p) {
                    const int t = pair_toks[p];
                    const float wt = pair_wts[p];
                    const float * x = latent.data() + (size_t) t * (size_t) L;
                    for (int r = 0; r < Fx; ++r) {
                        nc::dequantize_row(sc.up_t, up_p[u] + (size_t) r * up_rb, wrow_up.data(), L);
                        double acc = 0.0;
                        for (int i = 0; i < L; ++i) { acc += (double) wrow_up[i] * (double) x[i]; }
                        h_tmp[r] = clamped_relu2((float) acc);
                    }
                    float * dst = ref_out.data() + (size_t) t * (size_t) L;
                    for (int r = 0; r < L; ++r) {
                        nc::dequantize_row(sc.dn_t, dn_p[u] + (size_t) r * dn_rb, wrow_dn.data(), Fx);
                        double acc = 0.0;
                        for (int i = 0; i < Fx; ++i) { acc += (double) wrow_dn[i] * (double) h_tmp[i]; }
                        dst[r] += wt * (float) acc;
                    }
                }
            }

            std::vector<float> got_out((size_t) T * (size_t) L, 0.0f);
            nc::iq_moe_cpu_batch(pools, 1, scratch, sc.up_t, sc.dn_t, n_uniq,
                                 up_arr, dn_arr, exp_off.data(), pair_toks.data(), pair_wts.data(),
                                 latent.data(), got_out.data(), T, L, Fx);
            const ErrStats st = compare_vecs(got_out.data(), ref_out.data(), got_out.size());
            if (!(st.rms_rel < 0.025f)) {
                std::fprintf(stderr,
                             "FAIL CPU split_q8k case %zu (%s/%s, n_uniq=%d, Fx=%d): rms_rel=%.5f max_abs=%.5f\n",
                             ci, nc::type_name(sc.up_t), nc::type_name(sc.dn_t), n_uniq, Fx, st.rms_rel, st.max_abs);
                all_ok = false;
            }
        }
    }
    std::printf("CPU IQ MoE tests: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}

void bench_cpu_iq(int n_threads) {
    const int L = 768, Fx = 4096, n_exp = 8;
    const uint32_t types[] = {nc::T_IQ3_S, nc::T_IQ3_XXS, nc::T_IQ2_S, nc::T_IQ2_XS, nc::T_IQ2_XXS};
    nc::thread_pool pool(n_threads > 0 ? n_threads : 6);
    nc::thread_pool * pools[1] = {&pool};
    nc::CpuIqMoeScratch scratch;
    std::printf("CPU IQ MoE bench (tier=%s, threads=%d, L=%d, Fx=%d, n_exp=%d):\n",
                nc::iq_cpu_tier_name(), pool.size(), L, Fx, n_exp);
    for (uint32_t t : types) {
        const size_t up_rb = nc::row_bytes(t, (uint64_t) L);
        const size_t dn_rb = nc::row_bytes(t, (uint64_t) Fx);
        const size_t up_es = (size_t) Fx * up_rb;
        const size_t dn_es = (size_t) L * dn_rb;
        std::vector<uint8_t> W_up = make_random_weights(t, n_exp * Fx, L, 0x101ull ^ t);
        std::vector<uint8_t> W_dn = make_random_weights(t, n_exp * L, Fx, 0x202ull ^ t);
        std::vector<const uint8_t *> up_p(n_exp), dn_p(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            up_p[e] = W_up.data() + (size_t) e * up_es;
            dn_p[e] = W_dn.data() + (size_t) e * dn_es;
        }
        const uint8_t * const * up_arr[1] = {up_p.data()};
        const uint8_t * const * dn_arr[1] = {dn_p.data()};
        const double bytes = (double) n_exp * (double) (up_es + dn_es);
        for (int T : {1, 4}) {
            std::vector<int32_t> exp_off(n_exp + 1), pair_toks;
            std::vector<float>   pair_wts;
            exp_off[0] = 0;
            for (int e = 0; e < n_exp; ++e) {
                for (int tok = 0; tok < T; ++tok) {
                    pair_toks.push_back(tok);
                    pair_wts.push_back(0.25f);
                }
                exp_off[e + 1] = (int32_t) pair_toks.size();
            }
            std::vector<float> lat((size_t) T * (size_t) L, 0.2f);
            std::vector<float> out((size_t) T * (size_t) L, 0.0f);
            // Warmup + timed reps
            nc::iq_moe_cpu_batch(pools, 1, scratch, t, t, n_exp, up_arr, dn_arr,
                                 exp_off.data(), pair_toks.data(), pair_wts.data(),
                                 lat.data(), out.data(), T, L, Fx);
            double best_ms = 1e30;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                nc::iq_moe_cpu_batch(pools, 1, scratch, t, t, n_exp, up_arr, dn_arr,
                                     exp_off.data(), pair_toks.data(), pair_wts.data(),
                                     lat.data(), out.data(), T, L, Fx);
                const double ms = (double) std::chrono::duration_cast<std::chrono::microseconds>(
                                      std::chrono::steady_clock::now() - t0).count() * 1e-3;
                if (ms < best_ms) { best_ms = ms; }
            }
            std::printf("  %-8s T=%d: %6.2f ms (%.1f GB/s eff, %.2f MB)\n",
                        nc::type_name(t), T, best_ms, (bytes / 1e6) / best_ms, bytes / 1e6);
        }
    }
}

// ================================================================================================
// GPU IQ / K-quant kernel tests (CUDA / HIP / SYCL)
// ================================================================================================
#if NC_TEST_HAS_GPU

struct DevBuf {
    void * ptr = nullptr;
    explicit DevBuf(size_t bytes) : ptr(nc::iq_gpu_alloc(bytes)) {}
    ~DevBuf() { nc::iq_gpu_free(ptr); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
};

bool test_gpu_type(uint32_t type, bool has_hip_wmma, bool has_cuda_wmma) {
    const int n_exp = 6;
    const int k     = 3;
    const int L     = 256;
    const int Fx    = 512;

    Rng rng(0x55aa1234ull ^ ((uint64_t) type << 17));
    const size_t up_rb = nc::row_bytes(type, (uint64_t) L);
    const size_t dn_rb = nc::row_bytes(type, (uint64_t) Fx);
    const size_t up_es = (size_t) Fx * up_rb;
    const size_t dn_es = (size_t) L * dn_rb;

    std::vector<uint8_t> h_W_up = make_random_weights(type, n_exp * Fx, L, rng.next_u64());
    std::vector<uint8_t> h_W_dn = make_random_weights(type, n_exp * L, Fx, rng.next_u64());

    DevBuf d_W_up(h_W_up.size());
    DevBuf d_W_dn(h_W_dn.size());
    nc::iq_gpu_h2d(d_W_up.ptr, h_W_up.data(), h_W_up.size());
    nc::iq_gpu_h2d(d_W_dn.ptr, h_W_dn.data(), h_W_dn.size());

    // Pre-dequantize all rows on CPU once for exact reference checking.
    std::vector<float> ref_W_up((size_t) n_exp * Fx * L);
    std::vector<float> ref_W_dn((size_t) n_exp * L * Fx);
    for (int r = 0; r < n_exp * Fx; ++r) {
        nc::dequantize_row(type, h_W_up.data() + (size_t) r * up_rb,
                           ref_W_up.data() + (size_t) r * (size_t) L, L);
    }
    for (int r = 0; r < n_exp * L; ++r) {
        nc::dequantize_row(type, h_W_dn.data() + (size_t) r * dn_rb,
                           ref_W_dn.data() + (size_t) r * (size_t) Fx, Fx);
    }

    bool ok = true;

    // 1. Decode / MTP verify dp4a: T = 1, 4, 8
    for (int T : {1, 4, 8}) {
        const int n_pairs = T * k;
        std::vector<float>   h_x((size_t) T * L);
        std::vector<int32_t> h_ids(n_pairs);
        std::vector<float>   h_wts(n_pairs);
        for (float & v : h_x) { v = rng.next_f32(-1.5f, 1.5f); }
        for (int p = 0; p < n_pairs; ++p) {
            h_ids[p] = (int32_t) (rng.next_u64() % (uint64_t) n_exp);
            h_wts[p] = rng.next_f32(0.15f, 0.85f);
        }

        std::vector<int8_t> h_xq;
        std::vector<float>  h_xd, h_xrec;
        quantize_q8_32_host(h_x.data(), L, T, h_xq, h_xd, h_xrec);

        DevBuf d_xq(h_xq.size());
        DevBuf d_xd(h_xd.size() * sizeof(float));
        DevBuf d_ids(h_ids.size() * sizeof(int32_t));
        DevBuf d_wts(h_wts.size() * sizeof(float));
        DevBuf d_y((size_t) n_pairs * Fx * sizeof(float));
        DevBuf d_slot((size_t) n_pairs * L * sizeof(float));
        nc::iq_gpu_h2d(d_xq.ptr, h_xq.data(), h_xq.size());
        nc::iq_gpu_h2d(d_xd.ptr, h_xd.data(), h_xd.size() * sizeof(float));
        nc::iq_gpu_h2d(d_ids.ptr, h_ids.data(), h_ids.size() * sizeof(int32_t));
        nc::iq_gpu_h2d(d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float));

        nc::iq_gpu_launch_moe_up_dp4a(type, (const uint8_t *) d_W_up.ptr, nullptr, up_es, L, Fx,
                                      (const int32_t *) d_ids.ptr, k, T,
                                      (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                      (float *) d_y.ptr, nullptr);
        nc::iq_gpu_sync();

        std::vector<float> h_y((size_t) n_pairs * Fx);
        nc::iq_gpu_d2h(h_y.data(), d_y.ptr, h_y.size() * sizeof(float));

        std::vector<float> ref_y((size_t) n_pairs * Fx);
        for (int p = 0; p < n_pairs; ++p) {
            const int     t = p / k;
            const int     e = h_ids[p];
            const float * x = h_xrec.data() + (size_t) t * L;
            for (int r = 0; r < Fx; ++r) {
                const float * wr = ref_W_up.data() + (size_t) (e * Fx + r) * L;
                double acc = 0.0;
                for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) x[i]; }
                ref_y[(size_t) p * Fx + r] = clamped_relu2((float) acc);
            }
        }
        ErrStats st = compare_vecs(h_y.data(), ref_y.data(), h_y.size());
        if (st.rms_rel > 2e-4f || st.max_abs > 5e-3f) {
            std::fprintf(stderr, "FAIL GPU moe_up_dp4a(%s, T=%d): rms_rel=%.6f max_abs=%.6f\n",
                         nc::type_name(type), T, st.rms_rel, st.max_abs);
            ok = false;
        }

        // Now test moe_down_dp4a using h_y quantized to Q8_0
        std::vector<int8_t> h_yq;
        std::vector<float>  h_yd, h_yrec;
        quantize_q8_32_host(h_y.data(), Fx, n_pairs, h_yq, h_yd, h_yrec);
        DevBuf d_yq(h_yq.size());
        DevBuf d_yd(h_yd.size() * sizeof(float));
        nc::iq_gpu_h2d(d_yq.ptr, h_yq.data(), h_yq.size());
        nc::iq_gpu_h2d(d_yd.ptr, h_yd.data(), h_yd.size() * sizeof(float));

        nc::iq_gpu_launch_moe_down_dp4a(type, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es, Fx, L,
                                        (const int32_t *) d_ids.ptr, (const float *) d_wts.ptr, k, T,
                                        (const int8_t *) d_yq.ptr, (const float *) d_yd.ptr,
                                        (float *) d_slot.ptr, nullptr);
        nc::iq_gpu_sync();

        std::vector<float> h_slot((size_t) n_pairs * L);
        nc::iq_gpu_d2h(h_slot.data(), d_slot.ptr, h_slot.size() * sizeof(float));

        std::vector<float> ref_slot((size_t) n_pairs * L);
        for (int p = 0; p < n_pairs; ++p) {
            const int     e  = h_ids[p];
            const float   wt = h_wts[p];
            const float * x  = h_yrec.data() + (size_t) p * Fx;
            for (int r = 0; r < L; ++r) {
                const float * wr = ref_W_dn.data() + (size_t) (e * L + r) * Fx;
                double acc = 0.0;
                for (int i = 0; i < Fx; ++i) { acc += (double) wr[i] * (double) x[i]; }
                ref_slot[(size_t) p * L + r] = wt * (float) acc;
            }
        }
        st = compare_vecs(h_slot.data(), ref_slot.data(), h_slot.size());
        if (st.rms_rel > 2e-4f) {
            std::fprintf(stderr, "FAIL GPU moe_down_dp4a(%s, T=%d): rms_rel=%.6f max_abs=%.6f\n",
                         nc::type_name(type), T, st.rms_rel, st.max_abs);
            ok = false;
        }
    }

    // 2. Grouped prefill dp4a: T = 2, 19, 40 (hits CM=1,2,4,8,16 chunks), both wave_local=false & true
    for (int T : {2, 19, 40}) {
        const int n_pairs = T * k;
        std::vector<float>   h_x((size_t) T * L);
        std::vector<int32_t> h_ids(n_pairs);
        std::vector<float>   h_wts(n_pairs);
        for (float & v : h_x) { v = rng.next_f32(-1.2f, 1.2f); }
        for (int p = 0; p < n_pairs; ++p) {
            h_ids[p] = (int32_t) (rng.next_u64() % (uint64_t) n_exp);
            h_wts[p] = rng.next_f32(0.15f, 0.85f);
        }

        std::vector<int8_t> h_xq;
        std::vector<float>  h_xd, h_xrec;
        quantize_q8_32_host(h_x.data(), L, T, h_xq, h_xd, h_xrec);

        DevBuf d_xq(h_xq.size());
        DevBuf d_xd(h_xd.size() * sizeof(float));
        DevBuf d_ids(h_ids.size() * sizeof(int32_t));
        DevBuf d_wts(h_wts.size() * sizeof(float));
        DevBuf d_uniq((size_t) n_exp * sizeof(int32_t));
        DevBuf d_off((size_t) (n_exp + 1) * sizeof(int32_t));
        DevBuf d_sp((size_t) n_pairs * sizeof(int32_t));
        DevBuf d_nu(sizeof(int32_t));
        DevBuf d_y((size_t) n_pairs * Fx * sizeof(float));
        DevBuf d_slot((size_t) n_pairs * L * sizeof(float));

        nc::iq_gpu_h2d(d_xq.ptr, h_xq.data(), h_xq.size());
        nc::iq_gpu_h2d(d_xd.ptr, h_xd.data(), h_xd.size() * sizeof(float));
        nc::iq_gpu_h2d(d_ids.ptr, h_ids.data(), h_ids.size() * sizeof(int32_t));
        nc::iq_gpu_h2d(d_wts.ptr, h_wts.data(), h_wts.size() * sizeof(float));
        nc::iq_gpu_group_pairs((const int32_t *) d_ids.ptr, n_pairs, n_exp,
                               (int32_t *) d_uniq.ptr, (int32_t *) d_off.ptr,
                               (int32_t *) d_sp.ptr, (int32_t *) d_nu.ptr, nullptr);

        // Build exact reference
        std::vector<float> ref_y((size_t) n_pairs * Fx);
        for (int p = 0; p < n_pairs; ++p) {
            const int     t = p / k;
            const int     e = h_ids[p];
            const float * x = h_xrec.data() + (size_t) t * L;
            for (int r = 0; r < Fx; ++r) {
                const float * wr = ref_W_up.data() + (size_t) (e * Fx + r) * L;
                double acc = 0.0;
                for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) x[i]; }
                ref_y[(size_t) p * Fx + r] = clamped_relu2((float) acc);
            }
        }

        // Test global (wave_local=false)
        nc::iq_gpu_launch_moe_up_grouped_dp4a(type, (const uint8_t *) d_W_up.ptr, nullptr, up_es,
                                              L, Fx, k, n_exp,
                                              (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                              (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                              (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                              (float *) d_y.ptr, false, nullptr);
        nc::iq_gpu_sync();
        std::vector<float> h_y((size_t) n_pairs * Fx);
        nc::iq_gpu_d2h(h_y.data(), d_y.ptr, h_y.size() * sizeof(float));
        ErrStats st = compare_vecs(h_y.data(), ref_y.data(), h_y.size());
        if (st.rms_rel > 2e-4f || st.max_abs > 5e-3f) {
            std::fprintf(stderr, "FAIL GPU moe_up_grouped_dp4a(%s, T=%d): rms_rel=%.6f max_abs=%.6f\n",
                         nc::type_name(type), T, st.rms_rel, st.max_abs);
            ok = false;
        }

        // Test grouped down (wave_local=false)
        std::vector<int8_t> h_yq;
        std::vector<float>  h_yd, h_yrec;
        quantize_q8_32_host(h_y.data(), Fx, n_pairs, h_yq, h_yd, h_yrec);
        DevBuf d_yq(h_yq.size());
        DevBuf d_yd(h_yd.size() * sizeof(float));
        nc::iq_gpu_h2d(d_yq.ptr, h_yq.data(), h_yq.size());
        nc::iq_gpu_h2d(d_yd.ptr, h_yd.data(), h_yd.size() * sizeof(float));

        nc::iq_gpu_launch_moe_down_grouped_dp4a(type, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es,
                                                Fx, L, n_exp,
                                                (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                (const float *) d_wts.ptr,
                                                (const int8_t *) d_yq.ptr, (const float *) d_yd.ptr,
                                                (float *) d_slot.ptr, false, nullptr);
        nc::iq_gpu_sync();
        std::vector<float> h_slot((size_t) n_pairs * L);
        nc::iq_gpu_d2h(h_slot.data(), d_slot.ptr, h_slot.size() * sizeof(float));

        std::vector<float> ref_slot((size_t) n_pairs * L);
        for (int p = 0; p < n_pairs; ++p) {
            const int     e  = h_ids[p];
            const float   wt = h_wts[p];
            const float * x  = h_yrec.data() + (size_t) p * Fx;
            for (int r = 0; r < L; ++r) {
                const float * wr = ref_W_dn.data() + (size_t) (e * L + r) * Fx;
                double acc = 0.0;
                for (int i = 0; i < Fx; ++i) { acc += (double) wr[i] * (double) x[i]; }
                ref_slot[(size_t) p * L + r] = wt * (float) acc;
            }
        }
        st = compare_vecs(h_slot.data(), ref_slot.data(), h_slot.size());
        if (st.rms_rel > 2e-4f) {
            std::fprintf(stderr, "FAIL GPU moe_down_grouped_dp4a(%s, T=%d): rms_rel=%.6f max_abs=%.6f\n",
                         nc::type_name(type), T, st.rms_rel, st.max_abs);
            ok = false;
        }

        // Test wave_local=true (compact wave-local y/xq indexed by sorted_pairs position, global slot_out)
        if (T == 19) {
            int32_t h_nu = 0;
            nc::iq_gpu_d2h(&h_nu, d_nu.ptr, sizeof(int32_t));
            std::vector<int32_t> h_sp(n_pairs);
            nc::iq_gpu_d2h(h_sp.data(), d_sp.ptr, h_sp.size() * sizeof(int32_t));

            nc::iq_gpu_launch_moe_up_grouped_dp4a(type, (const uint8_t *) d_W_up.ptr, nullptr, up_es,
                                                  L, Fx, k, h_nu,
                                                  (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                  (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                  (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                                  (float *) d_y.ptr, true, nullptr);
            nc::iq_gpu_sync();
            std::vector<float> h_yw((size_t) n_pairs * Fx);
            nc::iq_gpu_d2h(h_yw.data(), d_y.ptr, h_yw.size() * sizeof(float));

            std::vector<float> ref_yw((size_t) n_pairs * Fx);
            for (int i = 0; i < n_pairs; ++i) {
                std::memcpy(ref_yw.data() + (size_t) i * Fx,
                            ref_y.data() + (size_t) h_sp[i] * Fx, (size_t) Fx * sizeof(float));
            }
            std::vector<int8_t> h_ywq;
            std::vector<float>  h_ywd, h_ywrec;
            quantize_q8_32_host(h_yw.data(), Fx, n_pairs, h_ywq, h_ywd, h_ywrec);
            DevBuf d_ywq(h_ywq.size());
            DevBuf d_ywd(h_ywd.size() * sizeof(float));
            nc::iq_gpu_h2d(d_ywq.ptr, h_ywq.data(), h_ywq.size());
            nc::iq_gpu_h2d(d_ywd.ptr, h_ywd.data(), h_ywd.size() * sizeof(float));

            nc::iq_gpu_launch_moe_down_grouped_dp4a(type, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es,
                                                    Fx, L, h_nu,
                                                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                    (const float *) d_wts.ptr,
                                                    (const int8_t *) d_ywq.ptr, (const float *) d_ywd.ptr,
                                                    (float *) d_slot.ptr, true, nullptr);
            nc::iq_gpu_sync();
            std::vector<float> h_sw((size_t) n_pairs * L);
            nc::iq_gpu_d2h(h_sw.data(), d_slot.ptr, h_sw.size() * sizeof(float));
            ErrStats st_u = compare_vecs(h_yw.data(), ref_yw.data(), h_yw.size());
            ErrStats st_d = compare_vecs(h_sw.data(), ref_slot.data(), h_sw.size());
            if (st_u.rms_rel > 2e-4f || st_d.rms_rel > 2e-4f) {
                std::fprintf(stderr, "FAIL GPU wave_local(%s): up=%.6f dn=%.6f\n",
                             nc::type_name(type), st_u.rms_rel, st_d.rms_rel);
                ok = false;
            }
        }

        // 2b. CUDA tiled grouped dp4a (non-WMMA / Pascal path: IQ2_XXS, IQ2_S, IQ3_S)
        if (nc::iq_gpu_tiled_supported(type) && T == 40) {
            DevBuf d_yt((size_t) n_pairs * Fx * sizeof(float));
            DevBuf d_st((size_t) n_pairs * L * sizeof(float));
            nc::iq_gpu_launch_moe_grouped_tiled_dp4a(type, false, (const uint8_t *) d_W_up.ptr, nullptr, up_es,
                                                     L, Fx, k, n_exp,
                                                     (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                     (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                     nullptr, (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                                     (float *) d_yt.ptr, false, nullptr);
            nc::iq_gpu_launch_moe_grouped_tiled_dp4a(type, true, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es,
                                                     Fx, L, 0, n_exp,
                                                     (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                     (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                     (const float *) d_wts.ptr, (const int8_t *) d_yq.ptr, (const float *) d_yd.ptr,
                                                     (float *) d_st.ptr, false, nullptr);
            nc::iq_gpu_sync();
            std::vector<float> h_yt((size_t) n_pairs * Fx), h_st((size_t) n_pairs * L);
            nc::iq_gpu_d2h(h_yt.data(), d_yt.ptr, h_yt.size() * sizeof(float));
            nc::iq_gpu_d2h(h_st.data(), d_st.ptr, h_st.size() * sizeof(float));
            ErrStats st_u = compare_vecs(h_yt.data(), ref_y.data(), h_yt.size());
            ErrStats st_d = compare_vecs(h_st.data(), ref_slot.data(), h_st.size());
            if (st_u.rms_rel > 2e-4f || st_d.rms_rel > 2e-4f) {
                std::fprintf(stderr, "FAIL GPU tiled_moe_dp4a(%s, T=%d): up_rms=%.6f dn_rms=%.6f\n",
                             nc::type_name(type), T, st_u.rms_rel, st_d.rms_rel);
                ok = false;
            }
        }

        // 3. HIP RDNA BF16 WMMA grouped prefill (when running on gfx11xx/gfx12xx)
        if (has_hip_wmma && nc::iq_gpu_wmma_supported(type) && T == 40) {
            std::vector<uint16_t> h_x_bf16((size_t) T * L);
            for (size_t i = 0; i < h_x.size(); ++i) { h_x_bf16[i] = f32_to_bf16(h_x[i]); }
            DevBuf d_x_bf16(h_x_bf16.size() * sizeof(uint16_t));
            DevBuf d_y_bf16((size_t) n_pairs * Fx * sizeof(uint16_t));
            nc::iq_gpu_h2d(d_x_bf16.ptr, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t));

            nc::iq_gpu_launch_moe_up_grouped_wmma(type, (const uint8_t *) d_W_up.ptr, nullptr, up_es,
                                                  L, Fx, k, n_exp,
                                                  (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                  (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                  nullptr, (const short *) d_x_bf16.ptr,
                                                  (short *) d_y_bf16.ptr, nullptr);
            nc::iq_gpu_launch_moe_down_grouped_wmma(type, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es,
                                                    Fx, L, n_exp,
                                                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                    (const float *) d_wts.ptr, (const short *) d_y_bf16.ptr,
                                                    (float *) d_slot.ptr, nullptr);
            nc::iq_gpu_sync();

            std::vector<uint16_t> h_y_bf16((size_t) n_pairs * Fx);
            std::vector<float>    h_y_f32((size_t) n_pairs * Fx);
            std::vector<float>    h_slot_w((size_t) n_pairs * L);
            nc::iq_gpu_d2h(h_y_bf16.data(), d_y_bf16.ptr, h_y_bf16.size() * sizeof(uint16_t));
            nc::iq_gpu_d2h(h_slot_w.data(), d_slot.ptr, h_slot_w.size() * sizeof(float));
            for (size_t i = 0; i < h_y_bf16.size(); ++i) { h_y_f32[i] = bf16_to_f32(h_y_bf16[i]); }

            // Reference against BF16-rounded inputs/weights (expected BF16 precision ~0.5% RMS)
            std::vector<float> ref_yw((size_t) n_pairs * Fx), ref_sw((size_t) n_pairs * L);
            for (int p = 0; p < n_pairs; ++p) {
                const int   t  = p / k;
                const int   e  = h_ids[p];
                const float wt = h_wts[p];
                for (int r = 0; r < Fx; ++r) {
                    const float * wr = ref_W_up.data() + (size_t) (e * Fx + r) * L;
                    double acc = 0.0;
                    for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) h_x[(size_t) t * L + i]; }
                    ref_yw[(size_t) p * Fx + r] = clamped_relu2((float) acc);
                }
                for (int r = 0; r < L; ++r) {
                    const float * wr = ref_W_dn.data() + (size_t) (e * L + r) * Fx;
                    double acc = 0.0;
                    for (int i = 0; i < Fx; ++i) { acc += (double) wr[i] * (double) h_y_f32[(size_t) p * Fx + i]; }
                    ref_sw[(size_t) p * L + r] = wt * (float) acc;
                }
            }
            ErrStats st_u = compare_vecs(h_y_f32.data(), ref_yw.data(), h_y_f32.size());
            ErrStats st_d = compare_vecs(h_slot_w.data(), ref_sw.data(), h_slot_w.size());
            if (st_u.rms_rel > 1.5e-2f || st_d.rms_rel > 1.5e-2f) {
                std::fprintf(stderr, "FAIL GPU HIP WMMA(%s): up_rms=%.5f dn_rms=%.5f\n",
                             nc::type_name(type), st_u.rms_rel, st_d.rms_rel);
                ok = false;
            }
        }

        // 3b. CUDA sm_70+ FP16 WMMA grouped prefill
        if (has_cuda_wmma && T == 40) {
            std::vector<uint16_t> h_x16((size_t) T * L);
            std::vector<float>    h_xsc(T, 1.0f);
            for (int t = 0; t < T; ++t) {
                float amax = 0.0f;
                for (int i = 0; i < L; ++i) { amax = std::max(amax, std::fabs(h_x[(size_t) t * L + i])); }
                const float sc = (amax > 1e-4f) ? (amax / 16.0f) : 1.0f;
                h_xsc[t] = sc;
                for (int i = 0; i < L; ++i) {
                    h_x16[(size_t) t * L + i] = f32_to_f16(h_x[(size_t) t * L + i] / sc);
                }
            }
            DevBuf d_x16(h_x16.size() * sizeof(uint16_t));
            DevBuf d_xsc(h_xsc.size() * sizeof(float));
            DevBuf d_yh((size_t) n_pairs * Fx * sizeof(uint16_t));
            nc::iq_gpu_h2d(d_x16.ptr, h_x16.data(), h_x16.size() * sizeof(uint16_t));
            nc::iq_gpu_h2d(d_xsc.ptr, h_xsc.data(), h_xsc.size() * sizeof(float));

            nc::iq_gpu_launch_moe_up_grouped_cuda_wmma(type, (const uint8_t *) d_W_up.ptr, nullptr, up_es,
                                                       L, Fx, k, n_exp,
                                                       (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                       (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                       d_x16.ptr, (const float *) d_xsc.ptr,
                                                       d_yh.ptr, nullptr);
            nc::iq_gpu_launch_moe_down_grouped_cuda_wmma(type, (const uint8_t *) d_W_dn.ptr, nullptr, dn_es,
                                                         Fx, L, n_exp,
                                                         (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                         (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                         (const float *) d_wts.ptr, d_yh.ptr,
                                                         (float *) d_slot.ptr, nullptr);
            nc::iq_gpu_sync();

            std::vector<uint16_t> h_yh((size_t) n_pairs * Fx);
            std::vector<float>    h_yf((size_t) n_pairs * Fx);
            std::vector<float>    h_slot_w((size_t) n_pairs * L);
            nc::iq_gpu_d2h(h_yh.data(), d_yh.ptr, h_yh.size() * sizeof(uint16_t));
            nc::iq_gpu_d2h(h_slot_w.data(), d_slot.ptr, h_slot_w.size() * sizeof(float));
            for (size_t i = 0; i < h_yh.size(); ++i) { h_yf[i] = nc::fp16_to_fp32(h_yh[i]); }

            std::vector<float> ref_yw((size_t) n_pairs * Fx), ref_sw((size_t) n_pairs * L);
            for (int p = 0; p < n_pairs; ++p) {
                const int   t  = p / k;
                const int   e  = h_ids[p];
                const float wt = h_wts[p];
                for (int r = 0; r < Fx; ++r) {
                    const float * wr = ref_W_up.data() + (size_t) (e * Fx + r) * L;
                    double acc = 0.0;
                    for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) h_x[(size_t) t * L + i]; }
                    ref_yw[(size_t) p * Fx + r] = clamped_relu2((float) acc);
                }
                for (int r = 0; r < L; ++r) {
                    const float * wr = ref_W_dn.data() + (size_t) (e * L + r) * Fx;
                    double acc = 0.0;
                    for (int i = 0; i < Fx; ++i) { acc += (double) wr[i] * (double) h_yf[(size_t) p * Fx + i]; }
                    ref_sw[(size_t) p * L + r] = wt * (float) acc;
                }
            }
            ErrStats st_u = compare_vecs(h_yf.data(), ref_yw.data(), h_yf.size());
            ErrStats st_d = compare_vecs(h_slot_w.data(), ref_sw.data(), h_slot_w.size());
            if (st_u.rms_rel > 5e-3f || st_d.rms_rel > 5e-3f) {
                std::fprintf(stderr, "FAIL GPU CUDA WMMA(%s): up_rms=%.5f dn_rms=%.5f\n",
                             nc::type_name(type), st_u.rms_rel, st_d.rms_rel);
                ok = false;
            }
        }
    }

    // 4. dequant_to_f16 (tests SYCL oneMKL / dense prefill dequant path, with non-zero row0 & w_scale)
    {
        const int   row0   = 7;
        const int   n_rows = 64;
        const float w_sc   = 0.5f;
        DevBuf d_f16((size_t) n_rows * L * sizeof(uint16_t));
        nc::iq_gpu_dequant_to_f16(type, (const uint8_t *) d_W_up.ptr, d_f16.ptr, row0, n_rows, L, w_sc, nullptr);
        nc::iq_gpu_sync();

        std::vector<uint16_t> h_f16((size_t) n_rows * L);
        nc::iq_gpu_d2h(h_f16.data(), d_f16.ptr, h_f16.size() * sizeof(uint16_t));
        std::vector<float> got_f32((size_t) n_rows * L), ref_f32((size_t) n_rows * L);
        for (int r = 0; r < n_rows; ++r) {
            for (int c = 0; c < L; ++c) {
                const size_t idx = (size_t) r * L + c;
                got_f32[idx] = nc::fp16_to_fp32(h_f16[idx]);
                ref_f32[idx] = ref_W_up[(size_t) (row0 + r) * L + c] * w_sc;
            }
        }
        ErrStats st = compare_vecs(got_f32.data(), ref_f32.data(), got_f32.size());
        if (st.rms_rel > 1.5e-3f) {
            std::fprintf(stderr, "FAIL GPU dequant_to_f16(%s): rms_rel=%.6f max_abs=%.6f\n",
                         nc::type_name(type), st.rms_rel, st.max_abs);
            ok = false;
        }
    }

    // 5. Dense dp4a GEMM (T = 1, 3, 8, relu2=false and true)
    for (int T : {1, 3, 8}) {
        std::vector<float> h_x((size_t) T * L);
        for (float & v : h_x) { v = rng.next_f32(-1.0f, 1.0f); }
        std::vector<int8_t> h_xq;
        std::vector<float>  h_xd, h_xrec;
        quantize_q8_32_host(h_x.data(), L, T, h_xq, h_xd, h_xrec);

        DevBuf d_xq(h_xq.size());
        DevBuf d_xd(h_xd.size() * sizeof(float));
        DevBuf d_y((size_t) T * Fx * sizeof(float));
        nc::iq_gpu_h2d(d_xq.ptr, h_xq.data(), h_xq.size());
        nc::iq_gpu_h2d(d_xd.ptr, h_xd.data(), h_xd.size() * sizeof(float));

        for (bool relu2 : {false, true}) {
            nc::iq_gpu_launch_dense_dp4a(type, (const uint8_t *) d_W_up.ptr,
                                         (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                         (float *) d_y.ptr, Fx, Fx, L, T, relu2, nullptr);
            nc::iq_gpu_sync();
            std::vector<float> h_y((size_t) T * Fx);
            nc::iq_gpu_d2h(h_y.data(), d_y.ptr, h_y.size() * sizeof(float));

            std::vector<float> ref_y((size_t) T * Fx);
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < Fx; ++r) {
                    const float * wr = ref_W_up.data() + (size_t) r * L;
                    double acc = 0.0;
                    for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) h_xrec[(size_t) t * L + i]; }
                    ref_y[(size_t) t * Fx + r] = relu2 ? clamped_relu2((float) acc) : (float) acc;
                }
            }
            ErrStats st = compare_vecs(h_y.data(), ref_y.data(), h_y.size());
            if (st.rms_rel > 2e-4f || st.max_abs > 5e-3f) {
                std::fprintf(stderr, "FAIL GPU dense_dp4a(%s, T=%d, relu2=%d): rms_rel=%.6f max_abs=%.6f\n",
                             nc::type_name(type), T, (int) relu2, st.rms_rel, st.max_abs);
                ok = false;
            }
        }
    }

    // 5b. Tiled dense dp4a GEMM (T = 19 -> PN=2 narrow, T = 73 -> PN=4 wide, both relu2=false and true)
    if (nc::iq_gpu_dense_tiled_supported(type)) {
        for (int T : {19, 73}) {
            std::vector<float> h_x((size_t) T * L);
            for (float & v : h_x) { v = rng.next_f32(-1.0f, 1.0f); }
            std::vector<int8_t> h_xq;
            std::vector<float>  h_xd, h_xrec;
            quantize_q8_32_host(h_x.data(), L, T, h_xq, h_xd, h_xrec);

            DevBuf d_xq(h_xq.size());
            DevBuf d_xd(h_xd.size() * sizeof(float));
            DevBuf d_y((size_t) T * Fx * sizeof(float));
            nc::iq_gpu_h2d(d_xq.ptr, h_xq.data(), h_xq.size());
            nc::iq_gpu_h2d(d_xd.ptr, h_xd.data(), h_xd.size() * sizeof(float));

            for (bool relu2 : {false, true}) {
                nc::iq_gpu_launch_dense_tiled_dp4a(type, (const uint8_t *) d_W_up.ptr,
                                                   (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                                   (float *) d_y.ptr, Fx, Fx, L, T, relu2, nullptr);
                nc::iq_gpu_sync();
                std::vector<float> h_y((size_t) T * Fx);
                nc::iq_gpu_d2h(h_y.data(), d_y.ptr, h_y.size() * sizeof(float));

                std::vector<float> ref_y((size_t) T * Fx);
                for (int t = 0; t < T; ++t) {
                    for (int r = 0; r < Fx; ++r) {
                        const float * wr = ref_W_up.data() + (size_t) r * L;
                        double acc = 0.0;
                        for (int i = 0; i < L; ++i) { acc += (double) wr[i] * (double) h_xrec[(size_t) t * L + i]; }
                        ref_y[(size_t) t * Fx + r] = relu2 ? clamped_relu2((float) acc) : (float) acc;
                    }
                }
                ErrStats st = compare_vecs(h_y.data(), ref_y.data(), h_y.size());
                if (st.rms_rel > 2e-4f || st.max_abs > 5e-3f) {
                    std::fprintf(stderr, "FAIL GPU dense_tiled_dp4a(%s, T=%d, relu2=%d): rms_rel=%.6f max_abs=%.6f\n",
                                 nc::type_name(type), T, (int) relu2, st.rms_rel, st.max_abs);
                    ok = false;
                }
            }
        }
    }

    return ok;
}

bool test_gpu_embed_q6_k() {
    const int V = 16;
    const int E = 512;
    const int S = 4;
    const int T = 5;
    const size_t rb = nc::row_bytes(nc::T_Q6_K, (uint64_t) E);
    std::vector<uint8_t> h_tab = make_random_weights(nc::T_Q6_K, V, E, 0x99887766ull);
    DevBuf d_tab(h_tab.size());
    nc::iq_gpu_h2d(d_tab.ptr, h_tab.data(), h_tab.size());

    // Single-token embed
    DevBuf d_dst1((size_t) S * E * sizeof(float));
    nc::iq_gpu_launch_embed_q6_k((const uint8_t *) d_tab.ptr + 3u * rb, (float *) d_dst1.ptr, E, S, nullptr);
    nc::iq_gpu_sync();
    std::vector<float> h_dst1((size_t) S * E), ref_row(E);
    nc::iq_gpu_d2h(h_dst1.data(), d_dst1.ptr, h_dst1.size() * sizeof(float));
    nc::dequantize_row(nc::T_Q6_K, h_tab.data() + 3u * rb, ref_row.data(), E);
    for (int s = 0; s < S; ++s) {
        ErrStats st = compare_vecs(h_dst1.data() + (size_t) s * E, ref_row.data(), E);
        if (st.max_abs > 1e-6f) {
            std::fprintf(stderr, "FAIL GPU embed_q6_k(s=%d): max_abs=%.7f\n", s, st.max_abs);
            return false;
        }
    }

    // Batched embed
    std::vector<int32_t> h_toks = {0, 15, 7, 3, 11};
    DevBuf d_toks(h_toks.size() * sizeof(int32_t));
    DevBuf d_dstT((size_t) T * S * E * sizeof(float));
    nc::iq_gpu_h2d(d_toks.ptr, h_toks.data(), h_toks.size() * sizeof(int32_t));
    nc::iq_gpu_launch_embed_tokens_q6_k((const uint8_t *) d_tab.ptr, (uint64_t) rb,
                                        (const int32_t *) d_toks.ptr, (float *) d_dstT.ptr, E, S, T, nullptr);
    nc::iq_gpu_sync();
    std::vector<float> h_dstT((size_t) T * S * E);
    nc::iq_gpu_d2h(h_dstT.data(), d_dstT.ptr, h_dstT.size() * sizeof(float));
    for (int t = 0; t < T; ++t) {
        nc::dequantize_row(nc::T_Q6_K, h_tab.data() + (size_t) h_toks[t] * rb, ref_row.data(), E);
        for (int s = 0; s < S; ++s) {
            ErrStats st = compare_vecs(h_dstT.data() + (size_t) (t * S + s) * E, ref_row.data(), E);
            if (st.max_abs > 1e-6f) {
                std::fprintf(stderr, "FAIL GPU embed_tokens_q6_k(t=%d, s=%d): max_abs=%.7f\n", t, s, st.max_abs);
                return false;
            }
        }
    }
    return true;
}

bool run_gpu_tests(int dev) {
    const int n_dev = nc::iq_gpu_device_count();
    if (n_dev <= 0) {
        std::printf("GPU IQ tests: SKIP (no GPU devices visible)\n");
        return true;
    }
    if (dev < 0 || dev >= n_dev) {
        std::fprintf(stderr, "FAIL: requested --device %d out of range [0, %d)\n", dev, n_dev);
        return false;
    }
    nc::iq_gpu_set_device(dev);
    const bool has_hip_wmma  = nc::iq_gpu_device_has_hip_wmma(dev);
    const bool has_cuda_wmma = nc::iq_gpu_device_has_cuda_wmma(dev);
    std::printf("GPU IQ tests on device %d/%d (HIP WMMA=%s, CUDA WMMA=%s)\n",
                dev, n_dev, has_hip_wmma ? "yes" : "no", has_cuda_wmma ? "yes" : "no");

    bool all_ok = true;
    for (uint32_t t : kAllIqTypes) {
        const bool ok = test_gpu_type(t, has_hip_wmma, has_cuda_wmma);
        std::printf("  %-8s : %s\n", nc::type_name(t), ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }
    const bool emb_ok = test_gpu_embed_q6_k();
    std::printf("  %-8s : %s\n", "Q6_K_EMB", emb_ok ? "PASS" : "FAIL");
    all_ok &= emb_ok;

    std::printf("GPU IQ tests: %s\n", all_ok ? "PASS" : "FAIL");
    return all_ok;
}
#endif

}  // namespace

int main(int argc, char ** argv) {
    int  dev       = 0;
    int  threads   = 0;
    bool cpu_only  = false;
    bool bench_cpu = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--device" && i + 1 < argc) {
            dev = std::atoi(argv[++i]);
        } else if (a == "--threads" && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--cpu-only") {
            cpu_only = true;
        } else if (a == "--bench-cpu") {
            bench_cpu = true;
        }
    }

    if (bench_cpu) {
        bench_cpu_iq(threads);
        return 0;
    }

    bool ok = run_cpu_tests();
#if NC_TEST_HAS_GPU
    if (!cpu_only) { ok &= run_gpu_tests(dev); }
#else
    (void) dev;
    (void) cpu_only;
    std::printf("GPU IQ tests: SKIP (built without GPU backend)\n");
#endif
    return ok ? 0 : 1;
}
