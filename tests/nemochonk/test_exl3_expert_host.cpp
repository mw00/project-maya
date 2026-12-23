// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// EXL3 routed experts at every bitrate the engine reads, the half-integer K 1.5 / 2.5 / 3.5 (k2 3, 5, 7: exllamav3
// 1.6's, e.g. the w2 of jayleaton/NemoChonk-Flash-...-EXL3-TensorFold's MTP drafter) beside integer ones:
//   - nc_exl3_state_k2 (nc_exl3.h) against a plain bit-by-bit reading of the tile's ring: step p's window is the 16
//     bits ending at bit floor((p + 1) k2 / 2), MSB first, wrapping around the 128 k2 bits; an integer K agrees with
//     nc_exl3_state;
//   - the types: nc_exl3_k2_ok / nc_exl3_dims_ok, the loader's row_bytes (nc_gguf.cpp) and the device kernels'
//     exl3_gpu_expert_supported take k2 3, 5, 7 and refuse 1, 9, 11;
//   - the device expert kernels of src/nemochonk/gpu/nc_exl3_gpu.cu, run on the host (tests/nemochonk/cuda_host, as
//     test_exl3_dense_host) - token up (clamped_relu2), token down (router weight), split down, grouped up / down -
//     against the scalar reference of nc_exl3.cpp (what the CPU backend runs), at k2 3, 4, 5, 7.
// The device rotates the input in FP16 where the reference keeps F32: a tolerance, which a step read from the wrong
// bits does not pass (its values are unrelated).
#include "nc_exl3.h"
#include "nc_exl3_gpu.h"
#include "nc_gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char * what) {
    std::printf("%-70s %s\n", what, ok ? "ok" : "FAILED");
    if (!ok) { ++g_fail; }
}

uint16_t f16_bits(float f) {
    const _Float16 h = (_Float16) f;
    uint16_t       u;
    std::memcpy(&u, &h, 2);
    return u;
}

// ---- the state of a step, read bit by bit
void check_states(std::mt19937 & rng) {
    for (int k2 : {2, 3, 4, 5, 6, 7, 8, 16}) {
        const int nbits = 128 * k2, W = 4 * k2;
        bool      ok = true, same_int = true;
        for (int rep = 0; rep < 20; ++rep) {
            std::vector<uint8_t> bit((size_t) nbits);
            for (auto & b : bit) { b = (uint8_t) (rng() & 1u); }
            std::vector<uint32_t> w((size_t) W, 0u);
            for (int pos = 0; pos < nbits; ++pos) { w[(size_t) (pos >> 5)] |= (uint32_t) bit[(size_t) pos] << (31 - (pos & 31)); }
            for (int p = 0; p < 256; ++p) {
                const int S = ((p + 1) * k2) / 2;   // the window's end
                uint32_t  want = 0;
                for (int b = S - 16; b < S; ++b) { want = (want << 1) | bit[(size_t) ((b + nbits) % nbits)]; }
                const uint32_t got = nc_exl3_state_k2(w.data(), k2, p);
                ok = ok && got == want;
                if ((k2 & 1) == 0) { same_int = same_int && nc_exl3_state(w.data(), k2 / 2, p) == got; }
            }
        }
        char what[128];
        std::snprintf(what, sizeof(what), "k2 %d: nc_exl3_state_k2 = the 16 bits ending at floor((p + 1) k2 / 2)", k2);
        check(ok, what);
        if ((k2 & 1) == 0) {
            std::snprintf(what, sizeof(what), "k2 %d: nc_exl3_state (integer K %d) the same", k2, k2 / 2);
            check(same_int, what);
        }
    }
}

void check_types() {
    bool ok = true;
    for (int k2 = 1; k2 <= 17; ++k2) {
        const bool want = (k2 >= 2 && k2 <= 16 && k2 % 2 == 0) || k2 == 3 || k2 == 5 || k2 == 7;
        const uint32_t ty = nc_exl3_type(k2, 7168, 1536);
        ok = ok && nc_exl3_k2_ok(k2) == want && nc_exl3_dims_ok(ty, 7168, 1536) == want &&
             nc::exl3_gpu_expert_supported(ty, 7168, 1536) == want;
        bool threw = false;
        uint64_t rb = 0;
        try {
            rb = nc::row_bytes(ty, 7168);
        } catch (...) {
            threw = true;
        }
        ok = ok && threw == !want && (!want || rb == (uint64_t) (7168 * k2 / 16 + nc_exl3_hdr_for(7168, 1536)));
    }
    check(ok, "types: k2 2..16 even and 3 / 5 / 7 taken (loader, reference, kernels)");
    // the TensorFold drafter's down matrix: 7168 -> 1536 at K 1.5 - a 4-byte aligned blob of 1356 bytes a row
    const uint32_t ty = nc_exl3_type(3, 7168, 1536);
    check(nc::row_bytes(ty, 7168) == 1356 && (nc::row_bytes(ty, 7168) * 1536) % 4 == 0,
          "K 1.5, 7168 -> 1536: 1356 bytes a row, the blob 4-byte aligned");
}

// ---- the expert kernels
struct experts {
    uint32_t             type = 0;
    int                  n_in = 0, n_out = 0, n_exp = 0;
    uint64_t             stride = 0;
    std::vector<uint8_t> data;
    const uint8_t *      blob(int e) const { return data.data() + (size_t) e * stride; }
};

experts make_experts(std::mt19937 & rng, int k2, int n_in, int n_out, int n_exp) {
    experts x;
    x.type = nc_exl3_type(k2, n_in, n_out);
    x.n_in = n_in;
    x.n_out = n_out;
    x.n_exp = n_exp;
    x.stride = nc_exl3_row_bytes(x.type, n_in) * (uint64_t) n_out;
    x.data.assign((size_t) (x.stride * (uint64_t) n_exp), 0);
    std::uniform_real_distribution<float> sc(0.5f, 1.5f);
    for (int e = 0; e < n_exp; ++e) {
        uint8_t *    b = x.data.data() + (size_t) e * x.stride;
        const size_t tb = (size_t) nc_exl3_trellis_bytes(x.type, n_in, n_out);
        for (size_t i = 0; i < tb; ++i) { b[i] = (uint8_t) (rng() & 0xffu); }
        auto scales = [&](size_t off, int n) {
            for (int i = 0; i < n; ++i) {
                const uint16_t u = f16_bits((rng() & 1u) ? sc(rng) : -sc(rng));
                std::memcpy(b + off + 2 * (size_t) i, &u, 2);
            }
        };
        scales((size_t) nc_exl3_svh_off(x.type, n_in, n_out), n_out);
        scales((size_t) nc_exl3_suh_off(x.type, n_in, n_out), n_in);
    }
    return x;
}

float relu2(float v) {
    const float t = 16.0f * std::tanh(v / 16.0f);
    const float r = std::max(t, 0.0f);
    return r * r;
}

void compare(const char * what, const std::vector<float> & got, const std::vector<float> & ref, float tol) {
    float d = 0.0f, m = 0.0f;
    bool  finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        finite = finite && std::isfinite(got[i]);
        d = std::max(d, std::fabs(got[i] - ref[i]));
        m = std::max(m, std::fabs(ref[i]));
    }
    const float scale = std::max(1e-6f, m);
    const bool  ok = finite && d <= tol * scale;
    std::printf("%-70s maxdiff %.3e (scale %.3e)%s\n", what, d, scale, ok ? "" : "   FAILED");
    if (!ok) { ++g_fail; }
}

// one expert matrix on the rows x [rows][n_in] through the reference
std::vector<float> ref_rows(const experts & ex, int e, const float * x, int rows) {
    std::vector<float> y((size_t) rows * (size_t) ex.n_out);
    nc::exl3_matmul_ref(ex.blob(e), ex.type, ex.n_in, ex.n_out, x, ex.n_in, rows, y.data(), ex.n_out);
    return y;
}

void run_experts(std::mt19937 & rng, int k2_up, int k2_dn, int L, int F, int NE, int k, int T) {
    const experts up = make_experts(rng, k2_up, L, F, NE);
    const experts dn = make_experts(rng, k2_dn, F, L, NE);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * L);
    for (auto & f : x) { f = 0.1f * nd(rng); }   // (the up's outputs a few units: clamped_relu2 not saturated)
    std::vector<int32_t> ids((size_t) T * k);
    std::vector<float>   wts((size_t) T * k);
    for (int t = 0; t < T; ++t) {
        std::vector<int> pick((size_t) NE);
        for (int e = 0; e < NE; ++e) { pick[(size_t) e] = e; }
        std::shuffle(pick.begin(), pick.end(), rng);
        for (int s = 0; s < k; ++s) {
            ids[(size_t) (t * k + s)] = pick[(size_t) s];
            wts[(size_t) (t * k + s)] = 0.25f + 0.5f * (float) (rng() % 1000) / 1000.0f;
        }
    }
    const int P = T * k;
    // the reference: h = relu2(up x) a pair, then wts * (dn h)
    std::vector<float> h_ref((size_t) P * F), o_ref((size_t) P * L);
    for (int p = 0; p < P; ++p) {
        const std::vector<float> y = ref_rows(up, ids[(size_t) p], x.data() + (size_t) (p / k) * L, 1);
        for (int o = 0; o < F; ++o) { h_ref[(size_t) p * F + o] = relu2(y[(size_t) o]); }
    }
    for (int p = 0; p < P; ++p) {
        const std::vector<float> y = ref_rows(dn, ids[(size_t) p], h_ref.data() + (size_t) p * F, 1);
        for (int o = 0; o < L; ++o) { o_ref[(size_t) p * L + o] = wts[(size_t) p] * y[(size_t) o]; }
    }
    char what[160];
    // token kernels
    std::vector<float> h((size_t) P * F, -777.0f), o((size_t) P * L, -777.0f);
    nc::exl3_gpu_launch_moe_up(up.type, up.data.data(), nullptr, up.stride, L, F, ids.data(), k, T, x.data(), h.data(),
                               nullptr);
    std::snprintf(what, sizeof(what), "token up   K %g, %d -> %d, T %d k %d (clamped_relu2)", k2_up / 2.0, L, F, T, k);
    compare(what, h, h_ref, 1e-2f);
    nc::exl3_gpu_launch_moe_down(dn.type, dn.data.data(), nullptr, dn.stride, F, L, ids.data(), wts.data(), k, T,
                                 h_ref.data(), o.data(), nullptr);
    std::snprintf(what, sizeof(what), "token down K %g, %d -> %d, T %d k %d (router weight)", k2_dn / 2.0, F, L, T, k);
    compare(what, o, o_ref, 1e-2f);
    // the same through an expert table (the engine's placed experts)
    {
        std::vector<const uint8_t *> table((size_t) NE);
        for (int e = 0; e < NE; ++e) { table[(size_t) e] = dn.blob(e); }
        std::vector<float> o2((size_t) P * L, -777.0f);
        nc::exl3_gpu_launch_moe_down(dn.type, nullptr, table.data(), dn.stride, F, L, ids.data(), wts.data(), k, T,
                                     h_ref.data(), o2.data(), nullptr);
        check(std::memcmp(o2.data(), o.data(), o.size() * sizeof(float)) == 0,
              "  token down through an expert table: the same bits");
    }
    // split down
    {
        std::vector<float> part((size_t) 1 << 18, 0.0f), o2((size_t) P * L, -777.0f);
        const int ns = nc::exl3_gpu_down_split(F, L, k, T, 3, part.size());
        if (ns >= 2) {
            nc::exl3_gpu_launch_moe_down_split(dn.type, dn.data.data(), nullptr, dn.stride, F, L, ids.data(),
                                               wts.data(), k, T, h_ref.data(), o2.data(), part.data(), ns, nullptr);
            std::snprintf(what, sizeof(what), "split down K %g, %d slices", k2_dn / 2.0, ns);
            compare(what, o2, o_ref, 1e-2f);
        }
    }
    // grouped (the CSR of moe_group_kernel: each expert once, its pairs in order)
    {
        std::map<int, std::vector<int>> by;
        for (int p = 0; p < P; ++p) { by[ids[(size_t) p]].push_back(p); }
        std::vector<int32_t> uniq, off{0}, pairs;
        for (auto & kv : by) {
            uniq.push_back(kv.first);
            for (int p : kv.second) { pairs.push_back(p); }
            off.push_back((int32_t) pairs.size());
        }
        const int32_t      n_uniq = (int32_t) uniq.size();
        std::vector<float> h2((size_t) P * F, -777.0f), o2((size_t) P * L, -777.0f);
        nc::exl3_gpu_launch_moe_up_grouped(up.type, up.data.data(), nullptr, up.stride, L, F, k, T, n_uniq, uniq.data(),
                                           off.data(), pairs.data(), &n_uniq, x.data(), h2.data(), nullptr);
        std::snprintf(what, sizeof(what), "grouped up   K %g, %d experts for %d pairs", k2_up / 2.0, n_uniq, P);
        compare(what, h2, h_ref, 1e-2f);
        nc::exl3_gpu_launch_moe_down_grouped(dn.type, dn.data.data(), nullptr, dn.stride, F, L, k, T, n_uniq,
                                             uniq.data(), off.data(), pairs.data(), &n_uniq, wts.data(), h_ref.data(),
                                             o2.data(), nullptr);
        std::snprintf(what, sizeof(what), "grouped down K %g", k2_dn / 2.0);
        compare(what, o2, o_ref, 1e-2f);
    }
}

}  // namespace

int main() {
    std::mt19937 rng(20261220u);
    check_states(rng);
    check_types();
    // the TensorFold drafter's pairing (w1 K 2, w2 K 1.5), then the other half-integer K, each with an integer one
    run_experts(rng, 4, 3, 256, 384, 5, 2, 3);
    run_experts(rng, 3, 4, 128, 256, 4, 2, 1);
    run_experts(rng, 5, 7, 256, 256, 4, 3, 2);
    run_experts(rng, 7, 5, 128, 384, 3, 2, 9);
    std::printf(g_fail ? "FAIL (%d)\n" : "PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
