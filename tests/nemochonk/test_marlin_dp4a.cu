// Standalone parity + bandwidth test for MARLIN-GEMV-DP4A (nc_iq_gpu.cu, CUDA sm_70+).
// Verifies exact-math parity (float-reassociation tolerance) of the persistent repacked grouped
// MoE kernel against the legacy grouped dp4a kernels for Q3_K and Q4_K, up (768->4096) and
// down (4096->768), at B=16 (T=16), k=10, n_exp=512, n_uniq=110; then times sustained GB/s
// (median of 50 reps after warmup, CUDA events) for legacy vs MARLIN.
#include "gpu/nc_iq_gpu.h"
#include "nc_gguf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

#define CK(call)                                                                            \
    do {                                                                                    \
        cudaError_t _e = (call);                                                            \
        if (_e != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(_e));                                           \
            std::exit(2);                                                                   \
        }                                                                                   \
    } while (0)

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
    float next_f32(float lo, float hi) {
        const double u = (double) (next_u64() >> 11) * (1.0 / (double) (1ull << 53));
        return (float) (lo + (hi - lo) * u);
    }
};

uint16_t f32_to_f16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) { return (uint16_t) sign; }
    if (exp >= 31) { return (uint16_t) (sign | 0x7bffu); }
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (mant >> 13));
}

void put_u16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xffu);
    p[1] = (uint8_t) (v >> 8);
}

// Deterministic valid random quantized weights [n_rows, n_in] for Q3_K / Q4_K matrices.
std::vector<uint8_t> make_weights(uint32_t type, int n_rows, int n_in, uint64_t seed) {
    Rng rng(seed);
    const size_t rb = nc::row_bytes(type, (uint64_t) n_in);
    std::vector<uint8_t> buf((size_t) n_rows * rb);
    for (size_t i = 0; i < buf.size(); ++i) { buf[i] = rng.next_u8(); }
    const nc::type_info * ti = nc::get_type_info(type);
    const int bs = (int) ti->block;
    const size_t bb = (size_t) ti->bytes;
    const int nb = n_in / bs;
    for (int r = 0; r < n_rows; ++r) {
        uint8_t * row = buf.data() + (size_t) r * rb;
        for (int b = 0; b < nb; ++b) {
            uint8_t * blk = row + (size_t) b * bb;
            const float d_pos = rng.next_f32(0.015f, 0.08f);
            if (type == nc::T_Q3_K) {
                put_u16(blk + 108, f32_to_f16((rng.next_u8() & 1u) ? d_pos : -d_pos));
            } else {
                put_u16(blk + 0, f32_to_f16(d_pos));
                put_u16(blk + 2, f32_to_f16(rng.next_f32(0.005f, 0.04f)));
            }
        }
    }
    return buf;
}

void quantize_q8_32_host(const float * x, int n_in, int rows,
                         std::vector<int8_t> & xq, std::vector<float> & xd) {
    xq.resize((size_t) rows * (size_t) n_in);
    xd.resize((size_t) rows * (size_t) (n_in >> 5));
    for (int r = 0; r < rows; ++r) {
        const float * xr = x + (size_t) r * (size_t) n_in;
        for (int b = 0; b < (n_in >> 5); ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float a = std::fabs(xr[b * 32 + i]);
                if (a > amax) { amax = a; }
            }
            const float d = amax * (1.0f / 127.0f);
            const float invd = (d > 0.0f) ? (127.0f / amax) : 0.0f;
            xd[(size_t) r * (size_t) (n_in >> 5) + (size_t) b] = d;
            for (int i = 0; i < 32; ++i) {
                const int q = (int) std::lrintf(xr[b * 32 + i] * invd);
                xq[(size_t) r * (size_t) n_in + (size_t) (b * 32 + i)] =
                    (int8_t) std::max(-127, std::min(127, q));
            }
        }
    }
}

struct DevBuf {
    void * ptr = nullptr;
    DevBuf() = default;
    explicit DevBuf(size_t bytes) : ptr(nc::iq_gpu_alloc(bytes)) {}
    ~DevBuf() { nc::iq_gpu_free(ptr); }
    DevBuf(const DevBuf &) = delete;
    DevBuf & operator=(const DevBuf &) = delete;
    DevBuf(DevBuf && o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    DevBuf & operator=(DevBuf && o) noexcept {
        if (this != &o) {
            nc::iq_gpu_free(ptr);
            ptr = o.ptr;
            o.ptr = nullptr;
        }
        return *this;
    }
};

struct Stats {
    float rms_rel = 0.0f;
    float max_abs = 0.0f;
    float rms_ref = 0.0f;
};

Stats compare(const std::vector<float> & got, const std::vector<float> & ref) {
    Stats st;
    double se = 0.0, sr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - (double) ref[i];
        se += d * d;
        sr += (double) ref[i] * (double) ref[i];
        st.max_abs = std::max(st.max_abs, (float) std::fabs(d));
    }
    st.rms_ref = (float) std::sqrt(sr / (double) ref.size());
    st.rms_rel = (float) (std::sqrt(se / (double) ref.size()) / std::max(1e-30, (double) st.rms_ref));
    return st;
}

template <typename F>
double bench_median_ms(F && call) {
    cudaEvent_t a = nullptr, b = nullptr;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 3; ++i) { call(); }
    CK(cudaDeviceSynchronize());
    std::vector<float> ms;
    for (int rep = 0; rep < 50; ++rep) {
        CK(cudaEventRecord(a, 0));
        call();
        CK(cudaEventRecord(b, 0));
        CK(cudaEventSynchronize(b));
        float v = 0.0f;
        CK(cudaEventElapsedTime(&v, a, b));
        ms.push_back(v);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

struct Case {
    uint32_t type = 0;
    bool up = true;
    int n_in = 0;
    int n_out = 0;
    uint64_t expert_stride = 0;
    DevBuf Wd;
    // Kept alive for the whole process: the marlin repack cache keys on the W pointer.
    std::vector<uint8_t> h_W_freeze;
};

}  // namespace

int main() {
    const int T = 16;
    const int k = 10;
    const int n_pairs = T * k;          // 160
    const int n_exp = 512;
    const int n_uniq_target = 110;
    if (nc::iq_gpu_device_count() <= 0) {
        std::printf("nc_test_marlin_dp4a: SKIP (no CUDA device visible)\n");
        return 0;
    }
    nc::iq_gpu_set_device(0);
    CK(cudaDeviceSynchronize());

    // Routing: exactly 110 unique experts among 160 pairs.
    std::vector<int32_t> ids((size_t) n_pairs);
    for (int p = 0; p < n_pairs; ++p) {
        ids[(size_t) p] = (p < n_uniq_target) ? p : (int) (((uint64_t) p * 37ull) % (uint64_t) n_uniq_target);
    }
    std::vector<int32_t> uniq, exp_off, sorted_pairs;
    exp_off.push_back(0);
    for (int e = 0; e < n_exp; ++e) {
        int cnt = 0;
        for (int p = 0; p < n_pairs; ++p) {
            if (ids[(size_t) p] == e) { sorted_pairs.push_back(p); ++cnt; }
        }
        if (cnt > 0) {
            uniq.push_back(e);
            exp_off.push_back((int32_t) sorted_pairs.size());
        }
    }
    const int n_uniq = (int) uniq.size();
    std::printf("marlin test: T=%d k=%d pairs=%d n_exp=%d n_uniq=%d\n", T, k, n_pairs, n_exp, n_uniq);

    DevBuf d_uniq(uniq.size() * sizeof(int32_t));
    DevBuf d_off(exp_off.size() * sizeof(int32_t));
    DevBuf d_sp(sorted_pairs.size() * sizeof(int32_t));
    DevBuf d_nu(sizeof(int32_t));
    DevBuf d_wts((size_t) n_pairs * sizeof(float));
    nc::iq_gpu_h2d(d_uniq.ptr, uniq.data(), uniq.size() * sizeof(int32_t));
    nc::iq_gpu_h2d(d_off.ptr, exp_off.data(), exp_off.size() * sizeof(int32_t));
    nc::iq_gpu_h2d(d_sp.ptr, sorted_pairs.data(), sorted_pairs.size() * sizeof(int32_t));
    const int32_t h_nu = n_uniq;
    nc::iq_gpu_h2d(d_nu.ptr, &h_nu, sizeof(int32_t));

    Rng rng(0x4d41524cull);
    std::vector<float> wts((size_t) n_pairs);
    for (float & v : wts) { v = rng.next_f32(0.1f, 0.9f); }
    nc::iq_gpu_h2d(d_wts.ptr, wts.data(), wts.size() * sizeof(float));

    // Streamed bytes per projection: one expert-matrix pass per token pair-chunk (ceil(m/2)).
    double pair_chunks = 0.0;
    for (int u = 0; u < n_uniq; ++u) {
        const int m = exp_off[(size_t) u + 1] - exp_off[(size_t) u];
        pair_chunks += (double) ((m + 1) / 2);
    }

    std::vector<Case> cases;
    cases.reserve(4);
    bool ok = true;
    for (uint32_t type : {nc::T_Q3_K, nc::T_Q4_K}) {
        for (bool up : {true, false}) {
            Case c;
            c.type = type;
            c.up = up;
            c.n_in = up ? 768 : 4096;
            c.n_out = up ? 4096 : 768;
            const size_t rowb = nc::row_bytes(type, (uint64_t) c.n_in);
            c.expert_stride = (uint64_t) c.n_out * (uint64_t) rowb;
            c.h_W_freeze = make_weights(type, n_exp * c.n_out, c.n_in,
                                         0x51abull ^ ((uint64_t) type << 8) ^ (up ? 1ull : 2ull));
            c.Wd = DevBuf(c.h_W_freeze.size());
            nc::iq_gpu_h2d(c.Wd.ptr, c.h_W_freeze.data(), c.h_W_freeze.size());
            cases.push_back(std::move(c));
        }
    }

    for (Case & c : cases) {
        const int act_rows = c.up ? T : n_pairs;
        std::vector<float> hx((size_t) act_rows * (size_t) c.n_in);
        for (float & v : hx) { v = rng.next_f32(-1.2f, 1.2f); }
        std::vector<int8_t> hxq;
        std::vector<float> hxd;
        quantize_q8_32_host(hx.data(), c.n_in, act_rows, hxq, hxd);
        DevBuf d_xq(hxq.size());
        DevBuf d_xd(hxd.size() * sizeof(float));
        DevBuf d_y_leg((size_t) n_pairs * (size_t) c.n_out * sizeof(float));
        DevBuf d_y_mar((size_t) n_pairs * (size_t) c.n_out * sizeof(float));
        nc::iq_gpu_h2d(d_xq.ptr, hxq.data(), hxq.size());
        nc::iq_gpu_h2d(d_xd.ptr, hxd.data(), hxd.size() * sizeof(float));

        const uint8_t * W = (const uint8_t *) c.Wd.ptr;
        auto call_legacy = [&]() {
            if (c.up) {
                nc::iq_gpu_launch_moe_up_grouped_dp4a(c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, k, n_uniq,
                                                      (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                      (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                      (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                                      (float *) d_y_leg.ptr, false, nullptr, T);
            } else {
                nc::iq_gpu_launch_moe_down_grouped_dp4a(c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, n_uniq,
                                                        (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                                                        (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                                                        (const float *) d_wts.ptr,
                                                        (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                                                        (float *) d_y_leg.ptr, false, nullptr, T);
            }
        };
        bool marlin_ok = false;
        auto call_marlin = [&]() {
            if (c.up) {
                marlin_ok = nc::iq_gpu_launch_moe_up_grouped_marlin_dp4a(
                    c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, k, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                    (float *) d_y_mar.ptr, false, nullptr);
            } else {
                marlin_ok = nc::iq_gpu_launch_moe_down_grouped_marlin_dp4a(
                    c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const float *) d_wts.ptr,
                    (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr,
                    (float *) d_y_mar.ptr, false, nullptr);
            }
        };

        call_legacy();
        nc::iq_gpu_sync();
        call_marlin();
        nc::iq_gpu_sync();
        if (!marlin_ok) {
            std::fprintf(stderr, "FAIL marlin launch returned false (%s, %s)\n",
                         nc::type_name(c.type), c.up ? "up" : "down");
            ok = false;
            continue;
        }
        const size_t n_out_elems = (size_t) n_pairs * (size_t) c.n_out;
        std::vector<float> h_leg(n_out_elems), h_mar(n_out_elems);
        nc::iq_gpu_d2h(h_leg.data(), d_y_leg.ptr, n_out_elems * sizeof(float));
        nc::iq_gpu_d2h(h_mar.data(), d_y_mar.ptr, n_out_elems * sizeof(float));
        const Stats st = compare(h_mar, h_leg);
        const bool parity_ok = (st.rms_rel <= 1e-4f) && (st.max_abs <= 1e-2f * st.rms_ref + 1e-3f);
        std::printf("  %-5s %s: parity rms_rel=%.3e max_abs=%.3e rms_ref=%.3f %s\n",
                    nc::type_name(c.type), c.up ? "up  " : "down", st.rms_rel, st.max_abs, st.rms_ref,
                    parity_ok ? "PASS" : "FAIL");
        ok &= parity_ok;

        const double streamed_mb = pair_chunks * (double) c.expert_stride / 1e6;
        const double leg_ms = bench_median_ms(call_legacy);
        const double mar_ms = bench_median_ms(call_marlin);
        std::printf("  %-5s %s: legacy %.3f ms (%.1f GB/s) | marlin %.3f ms (%.1f GB/s) | %.2f MB streamed\n",
                    nc::type_name(c.type), c.up ? "up  " : "down",
                    leg_ms, streamed_mb / leg_ms, mar_ms, streamed_mb / mar_ms, streamed_mb);

        // Load-time repack path: transpose the whole tensor ONCE (iq_gpu_marlin_repack_pool),
        // then dispatch the direct fast launch over it (contiguous AND shuffled-table shapes).
        // Parity is against the same legacy outputs computed above.
        const uint64_t rep_stride = nc::iq_gpu_marlin_rep_stride(c.type, c.n_in, c.n_out);
        bool load_ok = rep_stride != 0;
        if (c.type == nc::T_Q4_K) {
            load_ok &= (rep_stride == c.expert_stride);
        } else {
            load_ok &= (rep_stride == (uint64_t) (c.n_in >> 8) * (uint64_t) (c.n_out >> 7) * 128ull * 112ull);
        }
        DevBuf d_rep((size_t) n_exp * (size_t) rep_stride);
        load_ok &= nc::iq_gpu_marlin_repack_pool(c.type, W, (uint8_t *) d_rep.ptr, (uint32_t) n_exp,
                                                 c.expert_stride, c.n_in, c.n_out, nullptr);
        nc::iq_gpu_sync();
        load_ok &= nc::iq_gpu_marlin_load_supported(c.type, c.n_in, c.n_out);
        if (!load_ok) {
            std::fprintf(stderr, "FAIL marlin-load repack (%s, %s) rep_stride=%llu expert_stride=%llu\n",
                         nc::type_name(c.type), c.up ? "up" : "down",
                         (unsigned long long) rep_stride, (unsigned long long) c.expert_stride);
            ok = false;
            continue;
        }
        DevBuf d_y_load((size_t) n_pairs * (size_t) c.n_out * sizeof(float));
        bool lok = false;
        if (c.up) {
            lok = nc::iq_gpu_launch_moe_up_grouped_marlin_load_dp4a(
                c.type, (const uint8_t *) d_rep.ptr, nullptr, rep_stride, c.n_in, c.n_out, k, n_uniq,
                (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr, (float *) d_y_load.ptr, false, nullptr, n_exp);
        } else {
            lok = nc::iq_gpu_launch_moe_down_grouped_marlin_load_dp4a(
                c.type, (const uint8_t *) d_rep.ptr, nullptr, rep_stride, c.n_in, c.n_out, n_uniq,
                (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                (const float *) d_wts.ptr,
                (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr, (float *) d_y_load.ptr, false, nullptr, n_exp);
        }
        nc::iq_gpu_sync();
        if (!lok) {
            std::fprintf(stderr, "FAIL marlin-load contiguous launch (%s, %s)\n",
                         nc::type_name(c.type), c.up ? "up" : "down");
            ok = false;
            continue;
        }
        std::vector<float> h_load(n_out_elems);
        nc::iq_gpu_d2h(h_load.data(), d_y_load.ptr, n_out_elems * sizeof(float));
        {
            const Stats stl = compare(h_load, h_leg);
            const bool pok = (stl.rms_rel <= 1e-4f) && (stl.max_abs <= 1e-2f * stl.rms_ref + 1e-3f);
            std::printf("  %-5s %s marlin-load(contig): rms_rel=%.3e max_abs=%.3e %s\n",
                        nc::type_name(c.type), c.up ? "up  " : "down", stl.rms_rel, stl.max_abs,
                        pok ? "PASS" : "FAIL");
            ok &= pok;
        }

        // Table-backed shape (PP): repacked pool slots in REVERSED expert order behind a device
        // table (slot = n_exp-1-eid), mimicking a VRAM pool whose slot order differs from eid.
        {
            std::vector<uint8_t> h_rev(c.h_W_freeze.size());
            const size_t estr = (size_t) c.expert_stride;
            for (int e = 0; e < n_exp; ++e) {
                std::memcpy(h_rev.data() + (size_t) (n_exp - 1 - e) * estr,
                            c.h_W_freeze.data() + (size_t) e * estr, estr);
            }
            DevBuf d_rev(h_rev.size());
            nc::iq_gpu_h2d(d_rev.ptr, h_rev.data(), h_rev.size());
            DevBuf d_rep_tab((size_t) n_exp * (size_t) rep_stride);
            DevBuf d_tab((size_t) n_exp * sizeof(void *));
            std::vector<const uint8_t *> h_tab((size_t) n_exp);
            for (int e = 0; e < n_exp; ++e) {
                h_tab[(size_t) e] = (const uint8_t *) d_rep_tab.ptr + (size_t) (n_exp - 1 - e) * (size_t) rep_stride;
            }
            nc::iq_gpu_h2d(d_tab.ptr, h_tab.data(), h_tab.size() * sizeof(void *));
            lok = nc::iq_gpu_marlin_repack_pool(c.type, (const uint8_t *) d_rev.ptr, (uint8_t *) d_rep_tab.ptr,
                                                (uint32_t) n_exp, c.expert_stride, c.n_in, c.n_out, nullptr);
            nc::iq_gpu_sync();
            if (!lok) {
                std::fprintf(stderr, "FAIL marlin-load table repack (%s, %s)\n",
                             nc::type_name(c.type), c.up ? "up" : "down");
                ok = false;
                continue;
            }
            DevBuf d_y_tab((size_t) n_pairs * (size_t) c.n_out * sizeof(float));
            if (c.up) {
                lok = nc::iq_gpu_launch_moe_up_grouped_marlin_load_dp4a(
                    c.type, nullptr, (const uint8_t * const *) d_tab.ptr, rep_stride, c.n_in, c.n_out, k, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr, (float *) d_y_tab.ptr, false, nullptr, n_exp);
            } else {
                lok = nc::iq_gpu_launch_moe_down_grouped_marlin_load_dp4a(
                    c.type, nullptr, (const uint8_t * const *) d_tab.ptr, rep_stride, c.n_in, c.n_out, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const float *) d_wts.ptr,
                    (const int8_t *) d_xq.ptr, (const float *) d_xd.ptr, (float *) d_y_tab.ptr, false, nullptr, n_exp);
            }
            nc::iq_gpu_sync();
            if (!lok) {
                std::fprintf(stderr, "FAIL marlin-load table launch (%s, %s)\n",
                             nc::type_name(c.type), c.up ? "up" : "down");
                ok = false;
                continue;
            }
            nc::iq_gpu_d2h(h_load.data(), d_y_tab.ptr, n_out_elems * sizeof(float));
            const Stats stt = compare(h_load, h_leg);
            const bool pok = (stt.rms_rel <= 1e-4f) && (stt.max_abs <= 1e-2f * stt.rms_ref + 1e-3f);
            std::printf("  %-5s %s marlin-load(table): rms_rel=%.3e max_abs=%.3e %s\n",
                        nc::type_name(c.type), c.up ? "up  " : "down", stt.rms_rel, stt.max_abs,
                        pok ? "PASS" : "FAIL");
            ok &= pok;
        }

        // MARLIN-layout WMMA (prefill): legacy cuda_wmma over c.Wd vs marlin-load WMMA over the
        // repacked tensor d_rep (same FP16 inputs). Addressing-only change -> up halves must be
        // bit-identical; down floats use the dp4a parity tolerance.
        if (nc::iq_gpu_device_has_cuda_wmma(0)) {
            std::vector<uint16_t> h_x16(hx.size());
            std::vector<float>    h_xsc((size_t) act_rows);
            for (int r = 0; r < act_rows; ++r) {
                float amax = 0.0f;
                for (int i = 0; i < c.n_in; ++i) { amax = std::max(amax, std::fabs(hx[(size_t) r * (size_t) c.n_in + (size_t) i])); }
                const float sc = (amax > 1e-4f) ? (amax / 16.0f) : 1.0f;
                h_xsc[(size_t) r] = sc;
                for (int i = 0; i < c.n_in; ++i) {
                    h_x16[(size_t) r * (size_t) c.n_in + (size_t) i] =
                        f32_to_f16(hx[(size_t) r * (size_t) c.n_in + (size_t) i] / sc);
                }
            }
            DevBuf d_x16(h_x16.size() * sizeof(uint16_t));
            DevBuf d_xsc(h_xsc.size() * sizeof(float));
            nc::iq_gpu_h2d(d_x16.ptr, h_x16.data(), h_x16.size() * sizeof(uint16_t));
            nc::iq_gpu_h2d(d_xsc.ptr, h_xsc.data(), h_xsc.size() * sizeof(float));
            const size_t wmma_elems = (size_t) n_pairs * (size_t) c.n_out;
            bool wok = true;
            if (c.up) {
                DevBuf d_yh_leg(wmma_elems * sizeof(uint16_t));
                DevBuf d_yh_mar(wmma_elems * sizeof(uint16_t));
                nc::iq_gpu_launch_moe_up_grouped_cuda_wmma(
                    c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, k, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    d_x16.ptr, (const float *) d_xsc.ptr, d_yh_leg.ptr, nullptr);
                wok = nc::iq_gpu_launch_moe_up_grouped_cuda_wmma_marlin_load(
                    c.type, (const uint8_t *) d_rep.ptr, nullptr, rep_stride, c.n_in, c.n_out, k, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    d_x16.ptr, (const float *) d_xsc.ptr, d_yh_mar.ptr, nullptr, n_exp);
                nc::iq_gpu_sync();
                std::vector<uint16_t> h_leg16(wmma_elems), h_mar16(wmma_elems);
                nc::iq_gpu_d2h(h_leg16.data(), d_yh_leg.ptr, wmma_elems * sizeof(uint16_t));
                nc::iq_gpu_d2h(h_mar16.data(), d_yh_mar.ptr, wmma_elems * sizeof(uint16_t));
                size_t ndiff = 0;
                for (size_t i = 0; i < wmma_elems; ++i) { ndiff += (h_leg16[i] != h_mar16[i]) ? 1u : 0u; }
                std::printf("  %-5s %s marlin-load(wmma up): launch_ok=%d half_diff=%zu/%zu %s\n",
                            nc::type_name(c.type), "up  ", wok ? 1 : 0, ndiff, wmma_elems,
                            (wok && ndiff == 0) ? "PASS" : "FAIL");
                ok &= (wok && ndiff == 0);
            } else {
                DevBuf d_s_leg(wmma_elems * sizeof(float));
                DevBuf d_s_mar(wmma_elems * sizeof(float));
                nc::iq_gpu_launch_moe_down_grouped_cuda_wmma(
                    c.type, W, nullptr, c.expert_stride, c.n_in, c.n_out, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const float *) d_wts.ptr, d_x16.ptr, (float *) d_s_leg.ptr, nullptr);
                wok = nc::iq_gpu_launch_moe_down_grouped_cuda_wmma_marlin_load(
                    c.type, (const uint8_t *) d_rep.ptr, nullptr, rep_stride, c.n_in, c.n_out, n_uniq,
                    (const int32_t *) d_uniq.ptr, (const int32_t *) d_off.ptr,
                    (const int32_t *) d_sp.ptr, (const int32_t *) d_nu.ptr,
                    (const float *) d_wts.ptr, d_x16.ptr, (float *) d_s_mar.ptr, nullptr, n_exp);
                nc::iq_gpu_sync();
                std::vector<float> h_legf(wmma_elems), h_marf(wmma_elems);
                nc::iq_gpu_d2h(h_legf.data(), d_s_leg.ptr, wmma_elems * sizeof(float));
                nc::iq_gpu_d2h(h_marf.data(), d_s_mar.ptr, wmma_elems * sizeof(float));
                const Stats stw = compare(h_marf, h_legf);
                const bool pok = wok && (stw.rms_rel <= 1e-4f) &&
                                 (stw.max_abs <= 1e-2f * stw.rms_ref + 1e-3f);
                std::printf("  %-5s %s marlin-load(wmma dn): launch_ok=%d rms_rel=%.3e max_abs=%.3e %s\n",
                            nc::type_name(c.type), "down", wok ? 1 : 0, stw.rms_rel, stw.max_abs,
                            pok ? "PASS" : "FAIL");
                ok &= pok;
            }
        }
    }

    // ---- MARLIN-DENSE-DP4A: single dense matrices at T=16 (attn_k / ffn_up shapes) ----
    // Legacy gemm_iq_dp4a_tile_kernel over the legacy layout vs the repacked MARLIN-DENSE-DP4A
    // kernel over iq_gpu_dense_marlin_repack output, plus MARLIN-layout dequant parity (the
    // prefill TC path must never read garbled weights). Tolerance 1e-5 (not bit-exact): split-K
    // partials reassociate at super-block boundaries; per-(b,ib,l) accumulation order otherwise
    // matches legacy.
    {
        struct DenseCase {
            uint32_t type;
            int n_out;
            int n_in;
        };
        const DenseCase dense_cases[] = {
            {nc::T_Q3_K, 3072, 9216},
            {nc::T_Q4_K, 4096, 3072},
        };
        for (const DenseCase & dc : dense_cases) {
            const int Td = 16;
            const size_t rowb = nc::row_bytes(dc.type, (uint64_t) dc.n_in);
            const uint64_t legacy_bytes = (uint64_t) dc.n_out * (uint64_t) rowb;
            const uint64_t rep_stride = nc::iq_gpu_dense_marlin_rep_stride(dc.type, dc.n_in, dc.n_out);
            bool dok = rep_stride != 0 && nc::iq_gpu_dense_marlin_supported(dc.type, dc.n_in, dc.n_out);
            if (!dok) {
                std::fprintf(stderr, "FAIL dense-marlin unsupported (%s, %d,%d) rep_stride=%llu\n",
                             nc::type_name(dc.type), dc.n_out, dc.n_in, (unsigned long long) rep_stride);
                ok = false;
                continue;
            }
            std::vector<uint8_t> h_W = make_weights(dc.type, dc.n_out, dc.n_in,
                                                     0xd35eull ^ ((uint64_t) dc.type << 8));
            DevBuf d_W(h_W.size());
            DevBuf d_rep((size_t) rep_stride);
            nc::iq_gpu_h2d(d_W.ptr, h_W.data(), h_W.size());
            dok &= nc::iq_gpu_dense_marlin_repack(dc.type, (const uint8_t *) d_W.ptr, (uint8_t *) d_rep.ptr,
                                                  legacy_bytes, dc.n_in, dc.n_out, nullptr);
            nc::iq_gpu_sync();
            if (!dok) {
                std::fprintf(stderr, "FAIL dense-marlin repack (%s)\n", nc::type_name(dc.type));
                ok = false;
                continue;
            }

            // Activations: T=16 rows quantized exactly like the backend (Q8_0 per 32).
            std::vector<float> hx((size_t) Td * (size_t) dc.n_in);
            for (float & v : hx) { v = rng.next_f32(-1.2f, 1.2f); }
            std::vector<int8_t> hxq;
            std::vector<float> hxd;
            quantize_q8_32_host(hx.data(), dc.n_in, Td, hxq, hxd);
            DevBuf d_xq(hxq.size());
            DevBuf d_xd(hxd.size() * sizeof(float));
            nc::iq_gpu_h2d(d_xq.ptr, hxq.data(), hxq.size());
            nc::iq_gpu_h2d(d_xd.ptr, hxd.data(), hxd.size() * sizeof(float));
            const size_t out_elems = (size_t) Td * (size_t) dc.n_out;
            DevBuf d_y_leg(out_elems * sizeof(float));
            DevBuf d_y_mar(out_elems * sizeof(float));

            auto call_dense_legacy = [&]() {
                nc::iq_gpu_launch_dense_dp4a(dc.type, (const uint8_t *) d_W.ptr, d_xq.ptr,
                                             (const float *) d_xd.ptr, (float *) d_y_leg.ptr, dc.n_out,
                                             dc.n_out, dc.n_in, Td, false, nullptr);
            };
            bool dense_marlin_ok = false;
            auto call_dense_marlin = [&]() {
                dense_marlin_ok = nc::iq_gpu_launch_dense_marlin_dp4a(
                    dc.type, (const uint8_t *) d_rep.ptr, d_xq.ptr, (const float *) d_xd.ptr,
                    (float *) d_y_mar.ptr, dc.n_out, dc.n_out, dc.n_in, Td, false, nullptr);
            };
            call_dense_legacy();
            nc::iq_gpu_sync();
            call_dense_marlin();
            nc::iq_gpu_sync();
            if (!dense_marlin_ok) {
                std::fprintf(stderr, "FAIL dense-marlin launch returned false (%s)\n", nc::type_name(dc.type));
                ok = false;
                continue;
            }
            std::vector<float> h_leg(out_elems), h_mar(out_elems);
            nc::iq_gpu_d2h(h_leg.data(), d_y_leg.ptr, out_elems * sizeof(float));
            nc::iq_gpu_d2h(h_mar.data(), d_y_mar.ptr, out_elems * sizeof(float));
            const Stats dst = compare(h_mar, h_leg);
            const bool dpar_ok = (dst.rms_rel <= 1e-5f);
            std::printf("  dense %-5s [%d,%d] T=16: parity rms_rel=%.3e max_abs=%.3e rms_ref=%.3f %s\n",
                        nc::type_name(dc.type), dc.n_out, dc.n_in, dst.rms_rel, dst.max_abs, dst.rms_ref,
                        dpar_ok ? "PASS" : "FAIL");
            ok &= dpar_ok;

            const double leg_ms = bench_median_ms(call_dense_legacy);
            const double mar_ms = bench_median_ms(call_dense_marlin);
            std::printf("  dense %-5s [%d,%d] T=16: legacy %.3f ms (%.1f GB/s) | marlin-dense %.3f ms (%.1f GB/s)\n",
                        nc::type_name(dc.type), dc.n_out, dc.n_in,
                        leg_ms, (double) legacy_bytes / 1e6 / leg_ms,
                        mar_ms, (double) rep_stride / 1e6 / mar_ms);

            // MARLIN-DENSE-WMMA (T=16): fused FP16 WMMA over the same repacked MARLIN bytes and
            // Q8_0 activations. Parity vs the legacy dp4a float reference allows FP16 rounding of
            // weights/activations (rms_rel ~1e-3 class, vs 1e-5 for integer-exact dp4a); a layout
            // bug would show rms_rel >> 1e-2. Bench reports the same streamed MARLIN bytes.
            if (nc::iq_gpu_device_has_cuda_wmma(0)) {
                DevBuf d_y_wmma(out_elems * sizeof(float));
                bool wmma_ok = false;
                auto call_dense_wmma = [&]() {
                    wmma_ok = nc::iq_gpu_launch_dense_marlin_wmma(
                        dc.type, (const uint8_t *) d_rep.ptr, d_xq.ptr, (const float *) d_xd.ptr,
                        (float *) d_y_wmma.ptr, dc.n_out, dc.n_out, dc.n_in, Td, false, nullptr);
                };
                call_dense_wmma();
                nc::iq_gpu_sync();
                std::vector<float> h_wmma(out_elems);
                nc::iq_gpu_d2h(h_wmma.data(), d_y_wmma.ptr, out_elems * sizeof(float));
                const Stats wst = compare(h_wmma, h_leg);
                const bool wpar_ok = wmma_ok && (wst.rms_rel <= 3e-3f) &&
                                     (wst.max_abs <= 5e-2f * wst.rms_ref + 1e-3f);
                std::printf("  dense %-5s [%d,%d] T=16 marlin-dense-wmma: parity rms_rel=%.3e max_abs=%.3e rms_ref=%.3f %s\n",
                            nc::type_name(dc.type), dc.n_out, dc.n_in, wst.rms_rel, wst.max_abs, wst.rms_ref,
                            wpar_ok ? "PASS" : "FAIL");
                ok &= wpar_ok;
                const double wma_ms = bench_median_ms(call_dense_wmma);
                std::printf("  dense %-5s [%d,%d] T=16: marlin-dense-wmma %.3f ms (%.1f GB/s)\n",
                            nc::type_name(dc.type), dc.n_out, dc.n_in,
                            wma_ms, (double) rep_stride / 1e6 / wma_ms);

                // MARLIN-DENSE-WMMA at T=12 (PP C=12): rows 0..11 must match the first 12 rows of
                // the trusted T=16 legacy reference above (same first-12-row activations), the
                // output buffer is pre-filled with a sentinel over 16 rows so any store to a
                // padding row (t >= 12) is caught exactly, and xq/xd hold only 12 rows so an
                // out-of-bounds activation load for t >= 12 would read past the allocation.
                {
                    const int T12 = 12;
                    const size_t out12_elems = (size_t) T12 * (size_t) dc.n_out;
                    std::vector<int8_t> hxq12;
                    std::vector<float> hxd12;
                    quantize_q8_32_host(hx.data(), dc.n_in, T12, hxq12, hxd12);
                    DevBuf d_xq12(hxq12.size());
                    DevBuf d_xd12(hxd12.size() * sizeof(float));
                    nc::iq_gpu_h2d(d_xq12.ptr, hxq12.data(), hxq12.size());
                    nc::iq_gpu_h2d(d_xd12.ptr, hxd12.data(), hxd12.size() * sizeof(float));
                    DevBuf d_y_wmma12(out_elems * sizeof(float));
                    std::vector<float> h_wmma12(out_elems, 12345.0f);
                    nc::iq_gpu_h2d(d_y_wmma12.ptr, h_wmma12.data(), out_elems * sizeof(float));
                    bool wmma12_ok = false;
                    auto call_dense_wmma12 = [&]() {
                        wmma12_ok = nc::iq_gpu_launch_dense_marlin_wmma(
                            dc.type, (const uint8_t *) d_rep.ptr, d_xq12.ptr, (const float *) d_xd12.ptr,
                            (float *) d_y_wmma12.ptr, dc.n_out, dc.n_out, dc.n_in, T12, false, nullptr);
                    };
                    call_dense_wmma12();
                    nc::iq_gpu_sync();
                    nc::iq_gpu_d2h(h_wmma12.data(), d_y_wmma12.ptr, out_elems * sizeof(float));
                    size_t sentinel_bad = 0;
                    for (size_t i = out12_elems; i < out_elems; ++i) {
                        sentinel_bad += (h_wmma12[i] != 12345.0f) ? 1u : 0u;
                    }
                    const std::vector<float> h_got12(h_wmma12.data(), h_wmma12.data() + out12_elems);
                    const std::vector<float> h_leg12(h_leg.data(), h_leg.data() + out12_elems);
                    const Stats wst12 = compare(h_got12, h_leg12);
                    const bool wpar12_ok = wmma12_ok && (sentinel_bad == 0) && (wst12.rms_rel <= 3e-3f) &&
                                           (wst12.max_abs <= 5e-2f * wst12.rms_ref + 1e-3f);
                    std::printf("  dense %-5s [%d,%d] T=12 marlin-dense-wmma: parity rms_rel=%.3e max_abs=%.3e rms_ref=%.3f sentinel_bad=%zu %s\n",
                                nc::type_name(dc.type), dc.n_out, dc.n_in, wst12.rms_rel, wst12.max_abs, wst12.rms_ref,
                                sentinel_bad, wpar12_ok ? "PASS" : "FAIL");
                    ok &= wpar12_ok;
                    const double wma12_ms = bench_median_ms(call_dense_wmma12);
                    std::printf("  dense %-5s [%d,%d] T=12: marlin-dense-wmma %.3f ms (%.1f GB/s)\n",
                                nc::type_name(dc.type), dc.n_out, dc.n_in,
                                wma12_ms, (double) rep_stride / 1e6 / wma12_ms);
                }
            } else {
                std::printf("  dense %-5s [%d,%d] T=16 marlin-dense-wmma: SKIP (no CUDA WMMA)\n",
                            nc::type_name(dc.type), dc.n_out, dc.n_in);
            }

            // MARLIN-layout dequant parity (full + chunked row0): must be bit-identical halves,
            // same decode math and addressing-only difference.
            const size_t w_elems = (size_t) dc.n_out * (size_t) dc.n_in;
            DevBuf d_h_leg(w_elems * sizeof(uint16_t));
            DevBuf d_h_mar(w_elems * sizeof(uint16_t));
            nc::iq_gpu_dequant_to_f16(dc.type, (const uint8_t *) d_W.ptr, d_h_leg.ptr, 0, dc.n_out, dc.n_in,
                                      1.0f, nullptr);
            bool dq_ok = nc::iq_gpu_dequant_to_f16_marlin(dc.type, (const uint8_t *) d_rep.ptr, d_h_mar.ptr, 0,
                                                          dc.n_out, dc.n_in, dc.n_out, 1.0f, nullptr);
            nc::iq_gpu_sync();
            std::vector<uint16_t> h_hleg(w_elems), h_hmar(w_elems);
            nc::iq_gpu_d2h(h_hleg.data(), d_h_leg.ptr, w_elems * sizeof(uint16_t));
            nc::iq_gpu_d2h(h_hmar.data(), d_h_mar.ptr, w_elems * sizeof(uint16_t));
            size_t ndiff = 0;
            for (size_t i = 0; i < w_elems; ++i) { ndiff += (h_hleg[i] != h_hmar[i]) ? 1u : 0u; }
            std::printf("  dense %-5s [%d,%d] dequant(full): launch_ok=%d half_diff=%zu/%zu %s\n",
                        nc::type_name(dc.type), dc.n_out, dc.n_in, dq_ok ? 1 : 0, ndiff, w_elems,
                        (dq_ok && ndiff == 0) ? "PASS" : "FAIL");
            ok &= (dq_ok && ndiff == 0);

            const int crow0 = 384, cnrows = 256;
            const size_t cw_elems = (size_t) cnrows * (size_t) dc.n_in;
            DevBuf d_h_cleg(cw_elems * sizeof(uint16_t));
            DevBuf d_h_cmar(cw_elems * sizeof(uint16_t));
            nc::iq_gpu_dequant_to_f16(dc.type, (const uint8_t *) d_W.ptr, d_h_cleg.ptr, crow0, cnrows, dc.n_in,
                                      1.0f, nullptr);
            dq_ok = nc::iq_gpu_dequant_to_f16_marlin(dc.type, (const uint8_t *) d_rep.ptr, d_h_cmar.ptr, crow0,
                                                     cnrows, dc.n_in, dc.n_out, 1.0f, nullptr);
            nc::iq_gpu_sync();
            std::vector<uint16_t> h_cleg(cw_elems), h_cmar(cw_elems);
            nc::iq_gpu_d2h(h_cleg.data(), d_h_cleg.ptr, cw_elems * sizeof(uint16_t));
            nc::iq_gpu_d2h(h_cmar.data(), d_h_cmar.ptr, cw_elems * sizeof(uint16_t));
            size_t cdiff = 0;
            for (size_t i = 0; i < cw_elems; ++i) { cdiff += (h_cleg[i] != h_cmar[i]) ? 1u : 0u; }
            std::printf("  dense %-5s [%d,%d] dequant(chunk@%d): launch_ok=%d half_diff=%zu/%zu %s\n",
                        nc::type_name(dc.type), dc.n_out, dc.n_in, crow0, dq_ok ? 1 : 0, cdiff, cw_elems,
                        (dq_ok && cdiff == 0) ? "PASS" : "FAIL");
            ok &= (dq_ok && cdiff == 0);
        }
    }

    std::printf("nc_test_marlin_dp4a: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
