// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/test-runner.md
//
// tests/maya-core/cuda_h39b_moe_prefill_test.cpp - Live GPU parity & p512 speedup test for H39b
// grouped/bucketed T > 8 MoE prefill GEMMs across all 5 plug-in model families (nc, hy4, glm53, ds4, ik2),
// plus sm_120a native W4A8 MXFP4 / mxf4nvf4 boundary, negative, and dispatch-proof coverage.

#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_dev_mm_multi.h"
#include "q4_gguf.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_fb.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_norm.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

extern "C" void q4g_sm120a_get_dispatch_stats(uint64_t out[13]);
extern "C" void q4g_sm120a_reset_dispatch_stats();
extern "C" bool q4g_sm120a_runtime_ready(int dev_major, int dev_minor);
extern "C" bool q4g_sm120a_quant_mxfp8_probe(const float * d_x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                                             uint8_t * d_fp8, uint8_t * d_sf);

namespace {

enum {
    ST_MXFP4_DENSE_64X16    = 0,
    ST_MXFP4_DENSE_128X64   = 1,
    ST_MXFP4_GROUP_64X16    = 2,
    ST_MXFP4_GROUP_128X64   = 3,
    ST_MXFP4_SWIGLU_UNFUSED = 4,
    ST_MXFP4_SWIGLU_MERGED  = 5,
    ST_NVFP4_DENSE_64X16    = 6,
    ST_NVFP4_DENSE_128X64   = 7,
    ST_NVFP4_GROUP_64X16    = 8,
    ST_NVFP4_GROUP_128X64   = 9,
    ST_HY4_NVFP4_DENSE      = 10,
    ST_QUANT_MXFP8          = 11,
    ST_QUANT_NVFP4          = 12,
};

uint64_t sum_sm120a_gemm_stats(const uint64_t st[13]) {
    uint64_t s = 0;
    for (int i = 0; i <= ST_HY4_NVFP4_DENSE; ++i) s += st[i];
    return s;
}

void set_env_var(const char * name, const char * val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

struct env_guard {
    std::string name;
    bool        had = false;
    std::string prev;
    explicit env_guard(const char * n, const char * val) : name(n) {
        const char * e = std::getenv(n);
        if (e != nullptr) {
            had  = true;
            prev = e;
        }
        set_env_var(n, val);
    }
    ~env_guard() {
        set_env_var(name.c_str(), had ? prev.c_str() : nullptr);
    }
};

uint32_t rng_state = 0x51a7beefu;
uint32_t next_u32() {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
float next_f32(float lo = -1.0f, float hi = 1.0f) {
    return lo + (hi - lo) * ((float) (next_u32() & 0xffffffu) / 16777216.0f);
}

float make_poison_nan() {
    const uint32_t bits = 0x7fc01234u;
    float          f    = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

void block_info(uint32_t type, int & qk, int & bytes) {
    switch (type) {
        case q4::T_Q4_0:    qk = 32;  bytes = 18;  return;
        case q4::T_Q8_0:    qk = 32;  bytes = 34;  return;
        case q4::T_MXFP4:   qk = 32;  bytes = 17;  return;
        case q4::T_NVFP4:   qk = 64;  bytes = 36;  return;
        case q4::T_Q4_K:    qk = 256; bytes = 144; return;
        case q4::T_IQ2_XXS: qk = 256; bytes = 66;  return;
        case q4::T_IQ1_S:   qk = 256; bytes = 50;  return;
        case q4::T_IQ3_XXS: qk = 256; bytes = 98;  return;
        case q4::T_IQ3_S:   qk = 256; bytes = 110; return;
        default:            qk = 32;  bytes = 34;  return;
    }
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03ffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        const uint32_t m = ((u & 0x007fffffu) | 0x00800000u) >> (14 - exp);
        return (uint16_t) (sign | m);
    }
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
}

std::vector<uint8_t> make_weights(uint32_t type, int ne, int n_out, int n_in, uint64_t & row_bytes, uint64_t & exp_stride) {
    int qk = 0, bs = 0;
    block_info(type, qk, bs);
    const int nb = n_in / qk;
    row_bytes    = (uint64_t) nb * (uint64_t) bs;
    exp_stride   = (uint64_t) n_out * row_bytes;
    std::vector<uint8_t> buf((size_t) ne * (size_t) exp_stride, 0u);
    const uint16_t d16 = f32_to_f16(0.05f);
    for (int e = 0; e < ne; ++e) {
        for (int r = 0; r < n_out; ++r) {
            uint8_t * row = buf.data() + (size_t) e * (size_t) exp_stride + (size_t) r * (size_t) row_bytes;
            for (int b = 0; b < nb; ++b) {
                uint8_t * blk = row + (size_t) b * (size_t) bs;
                for (int k = 0; k < bs; ++k) {
                    blk[k] = (uint8_t) (next_u32() & 0xffu);
                }
                if (type == q4::T_MXFP4) {
                    // Vary E8M0 scale independently across experts, rows, and K-blocks (avoid identical K-halves).
                    blk[0] = (uint8_t) (122u + ((e * 11 + r * 5 + b * 7) % 4));
                } else if (type == q4::T_NVFP4) {
                    // Vary all 4 UE4M3 sub-block scales independently across rows and K-blocks.
                    for (int sb = 0; sb < 4; ++sb) {
                        blk[sb] = (uint8_t) (0x2cu + ((e * 13 + r * 7 + b * 5 + sb * 3) % 8));
                    }
                } else {
                    const uint16_t d16_b = f32_to_f16(0.03f + 0.008f * (float) ((e + r * 3 + b * 5) & 7));
                    blk[0] = (uint8_t) (d16_b & 0xffu);
                    blk[1] = (uint8_t) ((d16_b >> 8) & 0xffu);
                    if (type == q4::T_Q4_K) {
                        blk[2] = (uint8_t) (d16 & 0xffu);
                        blk[3] = (uint8_t) ((d16 >> 8) & 0xffu);
                    }
                }
            }
        }
    }
    return buf;
}

struct cmp_metrics {
    double cos     = -1.0;
    double rel_l2  = 1e30;
    float  max_abs = 1e30f;
    float  max_ref = 0.0f;
    bool   all_fin = false;
};

cmp_metrics compare_vecs(const std::vector<float> & ref, const std::vector<float> & got) {
    cmp_metrics m{};
    if (ref.size() != got.size()) return m;
    double max_mag = 0.0;
    m.max_abs = 0.0f;
    m.max_ref = 0.0f;
    m.all_fin = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            m.all_fin = false;
            m.max_abs = 1e30f;
            m.rel_l2  = 1e30;
            m.cos     = -1.0;
            return m;
        }
        const double a  = (double) ref[i];
        const double b  = (double) got[i];
        const double ad = std::fabs(a - b);
        const double ar = std::fabs(a);
        const double ab = std::fabs(b);
        if (ad > (double) m.max_abs) m.max_abs = (float) ad;
        if (ar > (double) m.max_ref) m.max_ref = (float) ar;
        if (ar > max_mag) max_mag = ar;
        if (ab > max_mag) max_mag = ab;
    }
    if (max_mag == 0.0) {
        m.cos    = 1.0;
        m.rel_l2 = 0.0;
        return m;
    }
    const double inv_scale = 1.0 / max_mag;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = (double) ref[i] * inv_scale;
        const double b = (double) got[i] * inv_scale;
        const double d = a - b;
        dot   += a * b;
        na    += a * a;
        nb    += b * b;
        diff2 += d * d;
    }
    const double denom_cos = std::sqrt(na) * std::sqrt(nb);
    const double denom_l2  = std::sqrt(na);
    m.cos    = (denom_cos > 0.0) ? (dot / denom_cos) : 0.0;
    m.rel_l2 = (denom_l2 > 0.0) ? (std::sqrt(diff2) / denom_l2) : 1e30;
    return m;
}

struct dev_arr {
    q4_dev_ops * ops = nullptr;
    int          dev = 0;
    void *       ptr = nullptr;
    size_t       sz  = 0;
    dev_arr(q4_dev_ops * o, int d, size_t nbytes) : ops(o), dev(d), sz(nbytes) {
        ptr = ops->alloc(dev, nbytes, q4_mem::device);
    }
    ~dev_arr() {
        if (ptr) ops->release(dev, ptr, q4_mem::device);
    }
    void put(const q4_launch & l, const void * src) { ops->copy(l, ptr, src, sz); }
    void get(const q4_launch & l, void * dst) { ops->copy(l, dst, ptr, sz); ops->sync(l); }
    void poison_f32(const q4_launch & l) {
        std::vector<float> nanv(sz / sizeof(float), make_poison_nan());
        ops->copy(l, ptr, nanv.data(), nanv.size() * sizeof(float));
    }
    void fill_f32(const q4_launch & l, float val) {
        std::vector<float> fv(sz / sizeof(float), val);
        ops->copy(l, ptr, fv.data(), fv.size() * sizeof(float));
    }
};

q4_launch mk_launch(int dev, bool fast, uint32_t fast_cls = q4fast_experts, bool kernels2 = true,
                    bool verify_window = false) {
    q4_launch l{};
    l.dev                = dev;
    l.queue              = q4_queue_compute;
    l.mode.fast          = fast ? 1 : 0;
    l.mode.any_fast      = fast ? 1 : 0;
    l.mode.prompt_fast   = fast ? 1 : 0;
    l.mode.kernels2      = (fast && kernels2) ? 1 : 0;
    l.mode.verify_window = verify_window ? 1 : 0;
    l.mode.fast_cls      = fast_cls;
    return l;
}

bool env_sm120a_disabled() {
    const char * no = std::getenv("MAYA_Q4_NO_SM120A");
    return no != nullptr && (std::atoi(no) != 0 || std::strcmp(no, "on") == 0 || std::strcmp(no, "true") == 0);
}

struct native_env_policy {
    bool        hw_ready    = false;
    bool        no_sm120a   = false;
    bool        gemmtc_off  = false;
    bool        gemm_forced = false;
    int         tc_min_t    = 16;
    int         pftc_min_t  = 16;
    bool        full_native = false;
    std::string reason;

    static native_env_policy detect(bool hw_sm120a) {
        native_env_policy p{};
        p.hw_ready  = hw_sm120a;
        p.no_sm120a = env_sm120a_disabled();
        if (const char * e = std::getenv("MAYA_Q4_GPU_GEMMTC");
            e != nullptr && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0)) {
            p.gemmtc_off = true;
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_GEMM");
            e != nullptr && e[0] != '\0' && std::strcmp(e, "auto") != 0 && std::strcmp(e, "0") != 0) {
            p.gemm_forced = true;
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_TC_MIN_T"); e != nullptr) {
            const int v = std::atoi(e);
            if (v > p.tc_min_t) p.tc_min_t = v;
        }
        if (const char * e = std::getenv("MAYA_Q4_GPU_PFTC_MIN_T"); e != nullptr) {
            const int v = std::atoi(e);
            if (v > p.pftc_min_t) p.pftc_min_t = v;
        }
        if (!p.hw_ready)          p.reason = "device does not report sm_120a runtime readiness";
        else if (p.no_sm120a)     p.reason = "MAYA_Q4_NO_SM120A disables native sm_120a";
        else if (p.gemmtc_off)    p.reason = "MAYA_Q4_GPU_GEMMTC=0 disables native sm_120a";
        else if (p.gemm_forced)   p.reason = "MAYA_Q4_GPU_GEMM override disables native sm_120a";
        else if (p.tc_min_t > 16) p.reason = "MAYA_Q4_GPU_TC_MIN_T > 16 blocks T=16 native sm_120a";
        else if (p.pftc_min_t > 16) p.reason = "MAYA_Q4_GPU_PFTC_MIN_T > 16 blocks T=16 grouped native sm_120a";
        else                      p.full_native = true;
        return p;
    }

    bool base_ok() const { return hw_ready && !no_sm120a && !gemmtc_off && !gemm_forced; }
    bool dense_ok(int t) const { return base_ok() && t >= tc_min_t; }
    bool group_ok(int t) const { return base_ok() && t >= pftc_min_t; }
};

template <typename Fn>
double bench_ms(q4_dev_ops * ops, const q4_launch & l, Fn && fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    ops->sync(l);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    ops->sync(l);
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / (double) iters;
}

int g_fail = 0;

void check_cond(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "  FAIL: %s\n", msg);
        ++g_fail;
    } else {
        std::printf("  [OK] %s\n", msg);
    }
}

void check_native_or_fallback(bool native_active, bool native_cond, uint64_t got_native_count, const char * msg) {
    if (native_active) {
        std::string m = std::string("[NATIVE] ") + msg;
        check_cond(native_cond, m.c_str());
    } else {
        std::string m = std::string("[FALLBACK] ") + msg + " (0 native dispatches)";
        check_cond(got_native_count == 0, m.c_str());
    }
}

void check_case(const char * name, const std::vector<float> & ref, const std::vector<float> & got,
                double ms_ref, double ms_fast, double min_cos = 0.995, double max_rel_l2 = 0.10,
                double max_abs_rel = 0.25, float min_abs_floor = 1e-3f) {
    const cmp_metrics m       = compare_vecs(ref, got);
    const double      spd     = (ms_fast > 0.0) ? (ms_ref / ms_fast) : 0.0;
    const float       abs_lim = std::max(min_abs_floor, (float) (max_abs_rel * (double) m.max_ref));
    const bool        ok      = m.all_fin && (m.cos >= min_cos) && (m.rel_l2 <= max_rel_l2) && (m.max_abs <= abs_lim);
    std::printf("  [%-32s] ref=%6.2f ms fast=%5.2f ms spd=%5.2fx cos=%.6f relL2=%.3e maxAbs=%.3e (lim=%.3e) %s\n",
                name, ms_ref, ms_fast, spd, m.cos, m.rel_l2, m.max_abs, abs_lim, ok ? "OK" : "FAIL");
    if (!ok) ++g_fail;
}

void run_sm120a_boundary_suite(q4_dev_ops * ops, int dev, bool has_sm120a, bool require_native = false) {
    const native_env_policy np            = native_env_policy::detect(has_sm120a);
    const bool              native_active = np.full_native;
    std::printf("\n--- Track N1 sm_120a Boundary, Negative & Dispatch-Proof Suite (mode=%s, hw_sm120a=%d, req_native=%d) ---\n",
                native_active ? "NATIVE" : "FALLBACK", has_sm120a ? 1 : 0, require_native ? 1 : 0);
    if (require_native && !np.full_native) {
        std::fprintf(stderr, "  FAIL: --require-native requested but native sm_120a unavailable (%s)\n",
                     np.reason.c_str());
        ++g_fail;
        return;
    }
    const q4_launch l_ref   = mk_launch(dev, false, q4fast_experts, false);
    const q4_launch l_fast  = mk_launch(dev, true, q4fast_experts, true);
    const q4_launch l_dense = mk_launch(dev, true, q4fast_attn, true);

    // A1. P0-1: Sparse routing starting from REAL fb(moe_x) producer (T=16, k0=8, k_il=4, slots up to 123)
    //     and T=16, k0=8, k_il=1 (a.T==16 hitting 64x16 grouped tile with physical slot 120!).
    for (int k_il : {4, 1}) {
        for (uint32_t ty : {q4::T_MXFP4, q4::T_NVFP4}) {
            const char * tname = (ty == q4::T_MXFP4) ? "MXFP4" : "NVFP4";
            const int T_sp = 16, k0 = 8, NE = 8, E = 256, N_OUT = 128;
            const int phys_slots = T_sp * k0;
            const int act_slots  = T_sp * k_il;
            const int want_max   = (T_sp - 1) * k0 + (k_il - 1);
            uint64_t rb = 0, es = 0;
            auto hw = make_weights(ty, NE, N_OUT, E, rb, es);
            std::vector<float> hx_tok((size_t) T_sp * E);
            for (float & v : hx_tok) v = next_f32(-0.5f, 0.5f);

            std::vector<std::vector<int32_t>> by_exp(NE);
            for (int t = 0; t < T_sp; ++t) {
                for (int j = 0; j < k_il; ++j) {
                    const int slot = t * k0 + j;
                    const int e    = (t * 3 + j * 5) % NE;
                    by_exp[e].push_back(slot);
                }
            }
            std::vector<int32_t> h_cols, h_tiles;
            int32_t max_slot = -1;
            for (int e = 0; e < NE; ++e) {
                const int32_t c0 = (int32_t) h_cols.size();
                const int32_t m  = (int32_t) by_exp[e].size();
                if (m > 0) {
                    h_tiles.push_back(e);
                    h_tiles.push_back(c0);
                    h_tiles.push_back(m);
                    for (int32_t sl : by_exp[e]) {
                        h_cols.push_back(sl);
                        if (sl > max_slot) max_slot = sl;
                    }
                }
            }
            char setup_lbl[96];
            std::snprintf(setup_lbl, sizeof(setup_lbl), "P0-1 sparse setup kil=%d: act=%d max_slot=%d %s",
                          k_il, act_slots, want_max, tname);
            check_cond((int) h_cols.size() == act_slots && max_slot == want_max, setup_lbl);

            dev_arr dw(ops, dev, hw.size()), dx_tok(ops, dev, hx_tok.size() * sizeof(float));
            dev_arr dx_slot_ref(ops, dev, (size_t) phys_slots * E * sizeof(float));
            dev_arr dx_slot_fast(ops, dev, (size_t) phys_slots * E * sizeof(float));
            dev_arr dcols(ops, dev, h_cols.size() * sizeof(int32_t));
            dev_arr dtiles(ops, dev, h_tiles.size() * sizeof(int32_t));
            dev_arr dy_ref(ops, dev, (size_t) phys_slots * N_OUT * sizeof(float));
            dev_arr dy_fast(ops, dev, (size_t) phys_slots * N_OUT * sizeof(float));
            dw.put(l_ref, hw.data());
            dx_tok.put(l_ref, hx_tok.data());
            dcols.put(l_ref, h_cols.data());
            dtiles.put(l_ref, h_tiles.data());
            dx_slot_ref.poison_f32(l_ref);
            dx_slot_fast.poison_f32(l_fast);
            dy_ref.poison_f32(l_ref);
            dy_fast.poison_f32(l_fast);

            q4_step hstep{};
            hstep.T = T_sp;
            dev_arr dstep(ops, dev, sizeof(q4_step));
            dstep.put(l_ref, &hstep);

            q4a_fb fb{};
            fb.op        = q4fb_moe_x;
            fb.seq.step  = (const q4_step *) dstep.ptr;
            fb.seq.rec   = (const uint8_t *) dstep.ptr;
            fb.seq.T_cap = T_sp;
            fb.a         = (const float *) dx_tok.ptr;
            fb.n         = E;
            fb.k0        = k0;
            fb.k_il      = k_il;

            q4a_mm a{};
            a.w.data          = (const uint8_t *) dw.ptr;
            a.w.expert_stride = es;
            a.w.row_bytes     = rb;
            a.w.n_in          = E;
            a.w.n_out         = N_OUT;
            a.w.type          = ty;
            a.w.scale         = 1.0f;
            a.ldx             = E;
            a.ldy             = N_OUT;
            a.T               = act_slots;
            a.cols            = (const int32_t *) dcols.ptr;
            a.tiles           = (const int32_t *) dtiles.ptr;
            a.n_tiles         = (int32_t) (h_tiles.size() / 3);
            a.max_experts     = NE;
            a.max_slots       = phys_slots;

            // Real fb(moe_x) -> canonical ref (non-deferred!)
            fb.y = (float *) dx_slot_ref.ptr;
            ops->fb(l_ref, fb);
            a.x = (const float *) dx_slot_ref.ptr;
            a.y = (float *) dy_ref.ptr;
            ops->mm(l_ref, a);
            std::vector<float> h_ref((size_t) phys_slots * N_OUT);
            dy_ref.get(l_ref, h_ref.data());

            // Real fb(moe_x) -> fast path (deferred on sm120a, non-deferred on sm86!)
            q4g_sm120a_reset_dispatch_stats();
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            a.x = (const float *) dx_slot_fast.ptr;
            a.y = (float *) dy_fast.ptr;
            ops->mm(l_fast, a);
            std::vector<float> h_fast((size_t) phys_slots * N_OUT);
            dy_fast.get(l_fast, h_fast.data());
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            const int want_idx = (k_il == 1)
                ? ((ty == q4::T_MXFP4) ? ST_MXFP4_GROUP_64X16 : ST_NVFP4_GROUP_64X16)
                : ((ty == q4::T_MXFP4) ? ST_MXFP4_GROUP_128X64 : ST_NVFP4_GROUP_128X64);
            char st_lbl[96];
            std::snprintf(st_lbl, sizeof(st_lbl), "P0-1 sparse fb(moe_x) kil=%d %s tile", k_il, tname);
            check_native_or_fallback(np.group_ok(act_slots), st[want_idx] > 0, sum_sm120a_gemm_stats(st), st_lbl);

            // Also test direct non-deferred sparse gather (from materialized dx_slot_ref -> fast mm)
            dy_fast.poison_f32(l_fast);
            q4g_sm120a_reset_dispatch_stats();
            a.x = (const float *) dx_slot_ref.ptr;
            a.y = (float *) dy_fast.ptr;
            ops->mm(l_fast, a);
            std::vector<float> h_fast_dir((size_t) phys_slots * N_OUT);
            dy_fast.get(l_fast, h_fast_dir.data());
            q4g_sm120a_get_dispatch_stats(st);
            std::snprintf(st_lbl, sizeof(st_lbl), "P0-1 sparse direct gather kil=%d %s tile", k_il, tname);
            check_native_or_fallback(np.group_ok(act_slots), st[want_idx] > 0, sum_sm120a_gemm_stats(st), st_lbl);

            std::vector<float> act_ref, act_fast, act_dir;
            act_ref.reserve((size_t) act_slots * N_OUT);
            act_fast.reserve((size_t) act_slots * N_OUT);
            act_dir.reserve((size_t) act_slots * N_OUT);
            bool inactive_untouched = true;
            const uint32_t pbits    = f32_bits(make_poison_nan());
            for (int t = 0; t < T_sp; ++t) {
                for (int j = 0; j < k0; ++j) {
                    const int slot = t * k0 + j;
                    for (int r = 0; r < N_OUT; ++r) {
                        const size_t idx = (size_t) slot * N_OUT + r;
                        if (j < k_il) {
                            act_ref.push_back(h_ref[idx]);
                            act_fast.push_back(h_fast[idx]);
                            act_dir.push_back(h_fast_dir[idx]);
                        } else if (f32_bits(h_fast[idx]) != pbits || f32_bits(h_fast_dir[idx]) != pbits) {
                            inactive_untouched = false;
                        }
                    }
                }
            }
            char lbl[80];
            std::snprintf(lbl, sizeof(lbl), "P0-1 fb(moe_x) kil=%d %s", k_il, tname);
            check_case(lbl, act_ref, act_fast, 0.0, 0.0, 0.998, 0.05, 0.15);
            std::snprintf(lbl, sizeof(lbl), "P0-1 direct kil=%d %s", k_il, tname);
            check_case(lbl, act_ref, act_dir, 0.0, 0.0, 0.998, 0.05, 0.15);
            std::snprintf(lbl, sizeof(lbl), "P0-1 inactive untouched kil=%d %s", k_il, tname);
            check_cond(inactive_untouched, lbl);
        }
    }

    // A2. P0-1(b): Generic Q8_0 at 512 slots (T=128, k0=8, k_il=4, physical slots up to 1019!):
    //     tests BOTH moe_fill -> mm (q4g_pf_tc with phys_rows=1024) AND direct standalone mm (safe canonical fallback)
    //     AND real fb(moe_x) -> Q8_0 mm (deferred k_il < k0)!
    {
        const int T_q = 128, k0 = 8, k_il = 4, NE = 8, E = 128, N_OUT = 128;
        const int phys_slots = T_q * k0;    // 1024
        const int act_slots  = T_q * k_il;  // 512 (hits 36-SM sm_120 lowered pftc_min_t == 512!)
        const int ntile      = q4a_moe_tile_cap(T_q, k_il, NE);
        uint64_t rb = 0, es = 0;
        auto hw = make_weights(q4::T_Q8_0, NE, N_OUT, E, rb, es);
        std::vector<float> hx_tok((size_t) T_q * E);
        for (float & v : hx_tok) v = next_f32(-0.5f, 0.5f);
        std::vector<float> hx_slot((size_t) phys_slots * E, make_poison_nan());
        std::vector<int32_t> h_sel((size_t) T_q * k0, -1);
        for (int t = 0; t < T_q; ++t) {
            for (int j = 0; j < k_il; ++j) {
                h_sel[(size_t) t * k0 + j] = (t * 5 + j * 3) % NE;
                const int slot = t * k0 + j;
                for (int c = 0; c < E; ++c) {
                    hx_slot[(size_t) slot * E + c] = next_f32(-0.5f, 0.5f);
                }
            }
        }
        dev_arr dw(ops, dev, hw.size()), dx_tok(ops, dev, hx_tok.size() * 4);
        dev_arr dx_slot(ops, dev, hx_slot.size() * 4), dx_fb_ref(ops, dev, (size_t) phys_slots * E * 4);
        dev_arr dx_fb_fast(ops, dev, (size_t) phys_slots * E * 4);
        dev_arr dsel(ops, dev, h_sel.size() * 4), dwts(ops, dev, (size_t) T_q * k0 * 4);
        dev_arr dcounts(ops, dev, (size_t) NE * 4), dtiles(ops, dev, (size_t) 3 * ntile * 4);
        dev_arr dbucket(ops, dev, (size_t) act_slots * 4);
        dev_arr dy_ref(ops, dev, (size_t) phys_slots * N_OUT * 4);
        dev_arr dy_fast(ops, dev, (size_t) phys_slots * N_OUT * 4);
        dw.put(l_ref, hw.data()); dx_tok.put(l_ref, hx_tok.data()); dx_slot.put(l_ref, hx_slot.data());
        dsel.put(l_ref, h_sel.data());
        dwts.fill_f32(l_ref, 1.0f);

        q4a_mm a{};
        a.w.data = (const uint8_t *) dw.ptr; a.w.expert_stride = es; a.w.row_bytes = rb;
        a.w.n_in = E; a.w.n_out = N_OUT; a.w.type = q4::T_Q8_0; a.w.scale = 1.0f;
        a.x = (const float *) dx_slot.ptr; a.ldx = E; a.ldy = N_OUT; a.T = act_slots;
        a.cols = (const int32_t *) dbucket.ptr; a.tiles = (const int32_t *) dtiles.ptr; a.n_tiles = ntile;
        a.max_experts = NE;
        a.max_slots   = phys_slots;

        q4a_moe e{};
        e.T = T_q; e.k0 = k0; e.k_il = k_il; e.n_expert = NE; e.lsel = k0; e.lwt = k0;
        e.n_embd = E; e.n_ff = N_OUT;
        e.gate = a.w; e.up = a.w; e.down = a.w;
        e.cur = (const float *) dx_tok.ptr; e.ldx = E;
        e.act = (float *) dx_slot.ptr; e.lda = E;
        e.lane = (float *) dy_fast.ptr; e.ldlane = N_OUT;
        e.sh = (const float *) dx_tok.ptr; e.ldh = E;
        e.out = (float *) dy_fast.ptr; e.ldo = N_OUT;
        e.wts = (const float *) dwts.ptr;
        e.sel = (const int32_t *) dsel.ptr; e.counts = (int32_t *) dcounts.ptr;
        e.tiles = (int32_t *) dtiles.ptr; e.bucket = (int32_t *) dbucket.ptr;
        e.n_tiles = ntile; e.zero_counts = 1;
        ops->moe_count(l_fast, e);
        ops->moe_scan(l_fast, e);
        ops->moe_fill(l_fast, e);

        // (i) With moe_fill bucket hint -> q4g_pf_tc with phys_rows=1024 on sm_120!
        dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);
        a.y = (float *) dy_ref.ptr;  ops->mm(l_ref, a);
        a.y = (float *) dy_fast.ptr; ops->mm(l_fast, a);
        std::vector<float> vr((size_t) phys_slots * N_OUT), vf((size_t) phys_slots * N_OUT);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
        std::vector<float> act_r, act_f;
        bool inact_ok = true;
        const uint32_t pbits = f32_bits(make_poison_nan());
        for (int t = 0; t < T_q; ++t) {
            for (int j = 0; j < k0; ++j) {
                const int slot = t * k0 + j;
                for (int r = 0; r < N_OUT; ++r) {
                    const size_t idx = (size_t) slot * N_OUT + r;
                    if (j < k_il) { act_r.push_back(vr[idx]); act_f.push_back(vf[idx]); }
                    else if (f32_bits(vf[idx]) != pbits) inact_ok = false;
                }
            }
        }
        check_case("P0-1(b) Q8_0 512-slot moe_fill->pf_tc", act_r, act_f, 0.0, 0.0, 0.9995, 0.01, 0.05);
        check_cond(inact_ok, "P0-1(b) Q8_0 512-slot inactive slots untouched");

        // (ii) Direct standalone mm WITHOUT moe_fill hint (copy bucket to fresh ptr -> safe canonical fallback!)
        std::vector<int32_t> h_bkt(act_slots), h_tls(3 * ntile);
        dbucket.get(l_fast, h_bkt.data());
        dtiles.get(l_fast, h_tls.data());
        dev_arr dcols2(ops, dev, h_bkt.size() * 4), dtiles2(ops, dev, h_tls.size() * 4);
        dcols2.put(l_fast, h_bkt.data()); dtiles2.put(l_fast, h_tls.data());
        dy_fast.poison_f32(l_fast);
        q4a_mm a2 = a;
        a2.cols = (const int32_t *) dcols2.ptr; a2.tiles = (const int32_t *) dtiles2.ptr;
        a2.y = (float *) dy_fast.ptr;
        ops->mm(l_fast, a2);
        dy_fast.get(l_fast, vf.data());
        act_f.clear();
        for (int t = 0; t < T_q; ++t)
            for (int j = 0; j < k_il; ++j)
                for (int r = 0; r < N_OUT; ++r)
                    act_f.push_back(vf[(size_t) (t * k0 + j) * N_OUT + r]);
        check_case("P0-1(b) Q8_0 512-slot direct safe", act_r, act_f, 0.0, 0.0, 0.99999, 0.001, 0.005);

        // (iii) Deferred fb(moe_x) with k_il < k0 -> Q8_0 512-slot mm
        q4_step hstep{}; hstep.T = T_q;
        dev_arr dstep(ops, dev, sizeof(q4_step));
        dstep.put(l_ref, &hstep);
        q4a_fb fb{};
        fb.op = q4fb_moe_x; fb.seq.step = (const q4_step *) dstep.ptr; fb.seq.rec = (const uint8_t *) dstep.ptr;
        fb.seq.T_cap = T_q; fb.a = (const float *) dx_tok.ptr; fb.n = E; fb.k0 = k0; fb.k_il = k_il;
        dx_fb_ref.poison_f32(l_ref); dx_fb_fast.poison_f32(l_fast);
        dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);
        fb.y = (float *) dx_fb_ref.ptr; ops->fb(l_ref, fb);
        a.x = (const float *) dx_fb_ref.ptr; a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        fb.y = (float *) dx_fb_fast.ptr; ops->fb(l_fast, fb);
        a.x = (const float *) dx_fb_fast.ptr; a.y = (float *) dy_fast.ptr; ops->mm(l_fast, a);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
        act_r.clear(); act_f.clear();
        for (int t = 0; t < T_q; ++t)
            for (int j = 0; j < k_il; ++j)
                for (int r = 0; r < N_OUT; ++r) {
                    const size_t idx = (size_t) (t * k0 + j) * N_OUT + r;
                    act_r.push_back(vr[idx]); act_f.push_back(vf[idx]);
                }
        check_case("P0-1(b) Q8_0 512-slot fb(moe_x) kil<k0", act_r, act_f, 0.0, 0.0, 0.9995, 0.01, 0.05);
    }

    // A3. P0-1(c): Guarded undefined/skipped trailing bucket entries (< a.T) MUST NOT be read!
    for (uint32_t ty : {q4::T_MXFP4, q4::T_NVFP4}) {
        const char * tname = (ty == q4::T_MXFP4) ? "MXFP4" : "NVFP4";
        const int E = 256, N_OUT = 64, NE = 4, act_slots = 32, valid_slots = 20;
        uint64_t rb = 0, es = 0;
        auto hw = make_weights(ty, NE, N_OUT, E, rb, es);
        std::vector<float> hx((size_t) valid_slots * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        // Active tiles cover ONLY indices 0..19; trailing bucket[20..31] hold illegal OOB indices!
        std::vector<int32_t> h_cols(act_slots, 99999999);
        for (int i = 0; i < valid_slots; ++i) h_cols[i] = i;
        h_cols[20] = -1;
        h_cols[21] = 100000000;
        std::vector<int32_t> h_tiles = {0, 0, 10, 1, 10, 10, -1, 0, 0};
        dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
        dev_arr dcols(ops, dev, h_cols.size() * 4), dtiles(ops, dev, h_tiles.size() * 4);
        dev_arr dy_ref(ops, dev, (size_t) valid_slots * N_OUT * 4), dy_fast(ops, dev, (size_t) valid_slots * N_OUT * 4);
        dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
        dcols.put(l_ref, h_cols.data()); dtiles.put(l_ref, h_tiles.data());
        dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);

        q4a_mm a{};
        a.w.data = (const uint8_t *) dw.ptr; a.w.expert_stride = es; a.w.row_bytes = rb;
        a.w.n_in = E; a.w.n_out = N_OUT; a.w.type = ty; a.w.scale = 1.0f;
        a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = act_slots;
        a.cols = (const int32_t *) dcols.ptr; a.tiles = (const int32_t *) dtiles.ptr; a.n_tiles = 3;
        a.max_experts = NE;

        a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        a.y = (float *) dy_fast.ptr; ops->mm(l_fast, a);
        std::vector<float> vr((size_t) valid_slots * N_OUT), vf((size_t) valid_slots * N_OUT);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
        char lbl[80];
        std::snprintf(lbl, sizeof(lbl), "P0-1(c) guarded skipped bucket %s", tname);
        check_case(lbl, vr, vf, 0.0, 0.0, 0.998, 0.05, 0.15);
    }

    // B. P0-2: Deferred q4fb_moe_x across ALL format pairs (MXFP4/NVFP4/Q8_0), same-size intervening overwrite
    //    (glm53_moe_proj), unrelated dense batch (preserving valid!), canonical fallback, and shorter-width/padded views.
    {
        const int T_mx = 64, K_mx = 8, NE = 8, E = 256, N_OUT = 128;
        const int slots = T_mx * K_mx;  // 512 >= pftc_min_t(sm120)
        uint64_t rbm = 0, esm = 0, rbn = 0, esn = 0, rbq = 0, esq = 0;
        auto hwm = make_weights(q4::T_MXFP4, NE, N_OUT, E, rbm, esm);
        auto hwn = make_weights(q4::T_NVFP4, NE, N_OUT, E, rbn, esn);
        auto hwq = make_weights(q4::T_Q8_0,  NE, N_OUT, E, rbq, esq);
        std::vector<float> hx((size_t) T_mx * E), hx_alt((size_t) T_mx * E);
        for (float & v : hx)     v = next_f32(-0.5f, 0.5f);
        for (float & v : hx_alt) v = next_f32(1.0f, 2.0f);  // clearly distinct matrix for overwrite test

        std::vector<int32_t> h_sel((size_t) T_mx * K_mx);
        std::vector<std::vector<int32_t>> by_exp(NE);
        for (int t = 0; t < T_mx; ++t) {
            for (int j = 0; j < K_mx; ++j) {
                const int e = (t * 5 + j * 3) % NE;
                h_sel[(size_t) t * K_mx + j] = e;
                by_exp[e].push_back(t * K_mx + j);
            }
        }
        std::vector<int32_t> h_cols, h_tiles;
        for (int e = 0; e < NE; ++e) {
            const int32_t n = (int32_t) by_exp[e].size();
            for (int32_t off = 0; off < n; off += 64) {
                const int32_t m = std::min(64, n - off);
                h_tiles.push_back(e);
                h_tiles.push_back((int32_t) h_cols.size());
                h_tiles.push_back(m);
                for (int32_t i = 0; i < m; ++i) h_cols.push_back(by_exp[e][off + i]);
            }
        }

        dev_arr dwm(ops, dev, hwm.size()), dwn(ops, dev, hwn.size()), dwq(ops, dev, hwq.size());
        dev_arr dx_tok(ops, dev, hx.size() * 4), dx_alt(ops, dev, hx_alt.size() * 4);
        dev_arr dx_slot_ref(ops, dev, (size_t) slots * E * 4), dx_slot_fast(ops, dev, (size_t) slots * E * 4);
        dev_arr dsel(ops, dev, h_sel.size() * 4);
        dev_arr dcols(ops, dev, h_cols.size() * 4), dtiles(ops, dev, h_tiles.size() * 4);
        dev_arr dg_ref(ops, dev, (size_t) slots * N_OUT * 4), du_ref(ops, dev, (size_t) slots * N_OUT * 4);
        dev_arr dq_ref(ops, dev, (size_t) slots * N_OUT * 4);
        dev_arr dg_fast(ops, dev, (size_t) slots * N_OUT * 4), du_fast(ops, dev, (size_t) slots * N_OUT * 4);
        dev_arr dproj_tmp(ops, dev, (size_t) slots * N_OUT * 4);
        dev_arr d_dense_y(ops, dev, (size_t) T_mx * N_OUT * 4);
        dwm.put(l_ref, hwm.data()); dwn.put(l_ref, hwn.data()); dwq.put(l_ref, hwq.data());
        dx_tok.put(l_ref, hx.data()); dx_alt.put(l_ref, hx_alt.data());
        dsel.put(l_ref, h_sel.data()); dcols.put(l_ref, h_cols.data()); dtiles.put(l_ref, h_tiles.data());

        q4_step hstep{}; hstep.T = T_mx;
        dev_arr dstep(ops, dev, sizeof(q4_step));
        dstep.put(l_ref, &hstep);

        q4a_fb fb{};
        fb.op = q4fb_moe_x; fb.seq.step = (const q4_step *) dstep.ptr; fb.seq.rec = (const uint8_t *) dstep.ptr;
        fb.seq.T_cap = T_mx; fb.a = (const float *) dx_tok.ptr; fb.n = E; fb.k0 = K_mx; fb.k_il = K_mx;

        q4a_mm am{};
        am.w.data = (const uint8_t *) dwm.ptr; am.w.expert_stride = esm; am.w.row_bytes = rbm;
        am.w.n_in = E; am.w.n_out = N_OUT; am.w.type = q4::T_MXFP4; am.w.scale = 1.0f;
        am.ldx = E; am.ldy = N_OUT; am.T = slots;
        am.cols = (const int32_t *) dcols.ptr; am.tiles = (const int32_t *) dtiles.ptr;
        am.n_tiles = (int32_t) (h_tiles.size() / 3);
        am.max_experts = NE;

        q4a_mm an = am;
        an.w.data = (const uint8_t *) dwn.ptr; an.w.expert_stride = esn; an.w.row_bytes = rbn; an.w.type = q4::T_NVFP4;
        q4a_mm aq = am;
        aq.w.data = (const uint8_t *) dwq.ptr; aq.w.expert_stride = esq; aq.w.row_bytes = rbq; aq.w.type = q4::T_Q8_0;

        // Reference outputs for all 3 formats
        fb.y = (float *) dx_slot_ref.ptr;
        ops->fb(l_ref, fb);
        am.x = an.x = aq.x = (const float *) dx_slot_ref.ptr;
        am.y = (float *) dg_ref.ptr; ops->mm(l_ref, am);
        an.y = (float *) du_ref.ptr; ops->mm(l_ref, an);
        aq.y = (float *) dq_ref.ptr; ops->mm(l_ref, aq);
        std::vector<float> rm((size_t) slots * N_OUT), rn((size_t) slots * N_OUT), rq((size_t) slots * N_OUT);
        std::vector<float> fg((size_t) slots * N_OUT), fu((size_t) slots * N_OUT);
        dg_ref.get(l_ref, rm.data()); du_ref.get(l_ref, rn.data()); dq_ref.get(l_ref, rq.data());

        // B1. Both orders across MXFP4, NVFP4, Q8_0
        const q4a_mm fmts[3] = {am, an, aq};
        const std::vector<float> * refs[3] = {&rm, &rn, &rq};
        const char * fnames[3] = {"MXFP4", "NVFP4", "Q8_0"};
        const int pairs[6][2] = {{0, 1}, {1, 0}, {0, 2}, {2, 0}, {1, 2}, {2, 1}};
        for (int p = 0; p < 6; ++p) {
            const int i0 = pairs[p][0], i1 = pairs[p][1];
            dx_slot_fast.poison_f32(l_fast); dg_fast.poison_f32(l_fast); du_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            q4a_mm g0 = fmts[i0], g1 = fmts[i1];
            g0.x = g1.x = (const float *) dx_slot_fast.ptr;
            g0.y = (float *) dg_fast.ptr; ops->mm(l_fast, g0);
            g1.y = (float *) du_fast.ptr; ops->mm(l_fast, g1);
            dg_fast.get(l_fast, fg.data()); du_fast.get(l_fast, fu.data());
            char lbl[80];
            std::snprintf(lbl, sizeof(lbl), "P0-2 cross-fmt %s->%s (2nd)", fnames[i0], fnames[i1]);
            check_case(lbl, *refs[i1], fu, 0.0, 0.0, 0.998, 0.05, 0.15);
        }

        // Same-format MXFP4 -> MXFP4: MUST reuse quantized MXFP8 (quant_mxfp8 == 1)
        q4g_sm120a_reset_dispatch_stats();
        dx_slot_fast.poison_f32(l_fast); dg_fast.poison_f32(l_fast); du_fast.poison_f32(l_fast);
        fb.y = (float *) dx_slot_fast.ptr;
        ops->fb(l_fast, fb);
        am.x = (const float *) dx_slot_fast.ptr;
        am.y = (float *) dg_fast.ptr; ops->mm(l_fast, am);
        am.y = (float *) du_fast.ptr; ops->mm(l_fast, am);
        uint64_t st[13]{};
        q4g_sm120a_get_dispatch_stats(st);
        check_native_or_fallback(np.group_ok(slots), st[ST_QUANT_MXFP8] == 1 && st[ST_MXFP4_GROUP_128X64] == 2,
                                 sum_sm120a_gemm_stats(st), "P0-2 same-fmt deferred moe_x reuses MXFP8");
        du_fast.get(l_fast, fu.data());
        check_case("P0-2 same-fmt Up MXFP4", rm, fu, 0.0, 0.0, 0.998, 0.05, 0.15);

        // B2. Same-size intervening writer (glm53_moe_proj with Q8_0 / MXFP4 on DIFFERENT hx_alt) between Gate and Up!
        for (int wmode = 0; wmode < 2; ++wmode) {
            dx_slot_fast.poison_f32(l_fast); dg_fast.poison_f32(l_fast); du_fast.poison_f32(l_fast);
            q4g_sm120a_reset_dispatch_stats();
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            q4a_mm g_call = (wmode == 0) ? am : aq;
            g_call.x = (const float *) dx_slot_fast.ptr;
            g_call.y = (float *) dg_fast.ptr;
            ops->mm(l_fast, g_call);

            // Same-size intervening writer overwriting shared x16/inv_cs with hx_alt (no buffer growth!)
            q4a_glm53 gp{};
            gp.op = q4_glm53_moe_proj; gp.T = T_mx; gp.n_expert = NE; gp.top_k = K_mx; gp.mode = 1;
            gp.x = (const float *) dx_alt.ptr; gp.sel_idx = (int32_t *) dsel.ptr;
            gp.w_g = (wmode == 0) ? am.w : aq.w; gp.out = (float *) dproj_tmp.ptr;
            ops->glm53_ext(l_fast, gp);

            // Up MUST re-quantize from mx.fb.a (hx), NOT reuse hx_alt from x16/inv_cs!
            g_call.y = (float *) du_fast.ptr;
            ops->mm(l_fast, g_call);
            if (wmode == 0) {
                q4g_sm120a_get_dispatch_stats(st);
                check_native_or_fallback(np.group_ok(slots), st[ST_QUANT_MXFP8] == 3,
                                         sum_sm120a_gemm_stats(st), "P0-2 same-size glm53_moe_proj invalidates ready");
            }
            du_fast.get(l_fast, fu.data());
            check_case(wmode == 0 ? "P0-2 same-size overwrite MXFP4" : "P0-2 same-size overwrite Q8_0",
                       wmode == 0 ? rm : rq, fu, 0.0, 0.0, 0.998, 0.05, 0.15);
        }

        // B3. Unrelated dense batch between Gate and Up MUST preserve valid -> BOTH fast reuse AND canonical fallback!
        for (int canon_up = 0; canon_up < 2; ++canon_up) {
            dx_slot_fast.poison_f32(l_fast); dg_fast.poison_f32(l_fast); du_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            am.x = (const float *) dx_slot_fast.ptr;
            am.y = (float *) dg_fast.ptr;
            ops->mm(l_fast, am);

            // Unrelated dense mm + mm_multi overwriting x16/inv_cs
            q4a_mm dn{};
            dn.w = an.w; dn.w.expert_stride = 0; dn.x = (const float *) dx_alt.ptr;
            dn.ldx = E; dn.y = (float *) d_dense_y.ptr; dn.ldy = N_OUT; dn.T = T_mx;
            ops->mm(l_dense, dn);
            q4a_mm dn_pair[2] = {dn, dn};
            q4_dev_mm_multi(*ops, l_dense, dn_pair, 2);

            // Up runs either fast (re-quantizes from valid deferred fb.a) or canonical fallback (materializes fb.y!)
            am.y = (float *) du_fast.ptr;
            ops->mm(canon_up ? l_ref : l_fast, am);
            du_fast.get(l_fast, fu.data());
            check_case(canon_up ? "P0-2 unrelated dense -> canon Up" : "P0-2 unrelated dense -> fast Up",
                       rm, fu, 0.0, 0.0, 0.998, 0.05, 0.15);
        }

        // B4. Shorter-width grouped view (n_in = 128 < mx.fb.n = 256, ldx = 256) on deferred fb(moe_x)
        {
            const int E_short = 128;
            uint64_t rbs = 0, ess = 0;
            auto hws = make_weights(q4::T_MXFP4, NE, N_OUT, E_short, rbs, ess);
            dev_arr dws(ops, dev, hws.size());
            dws.put(l_ref, hws.data());
            q4a_mm ash = am;
            ash.w.data = (const uint8_t *) dws.ptr; ash.w.row_bytes = rbs; ash.w.expert_stride = ess;
            ash.w.n_in = E_short;
            ash.ldx = E;  // row stride == mx.fb.n, active width == 128 < 256

            dx_slot_fast.poison_f32(l_fast); dg_ref.poison_f32(l_ref); du_fast.poison_f32(l_fast);
            ash.x = (const float *) dx_slot_ref.ptr; ash.y = (float *) dg_ref.ptr; ops->mm(l_ref, ash);
            fb.y = (float *) dx_slot_fast.ptr; ops->fb(l_fast, fb);
            ash.x = (const float *) dx_slot_fast.ptr; ash.y = (float *) du_fast.ptr; ops->mm(l_fast, ash);
            dg_ref.get(l_ref, fg.data()); du_fast.get(l_fast, fu.data());
            check_case("P0-2 shorter-width deferred view", fg, fu, 0.0, 0.0, 0.998, 0.05, 0.15);
        }

        // B5. P0-2(1): Second fb(q4fb_moe_x) while one is already pending MUST flush the first!
        {
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr dx_slot_2(ops, dev, (size_t) slots * E * 4);
            dev_arr dx_src_tmp(ops, dev, (size_t) slots * E * 4);

            // (a) Disjoint y1 and y2: fb1(y1) -> fb2(y2) -> read y1 MUST see fb1's expanded hx!
            dx_slot_fast.poison_f32(l_fast);
            dx_slot_2.poison_f32(l_fast);
            q4a_fb fb1 = fb; fb1.a = (const float *) dx_tok.ptr; fb1.y = (float *) dx_slot_fast.ptr;
            q4a_fb fb2 = fb; fb2.a = (const float *) dx_alt.ptr; fb2.y = (float *) dx_slot_2.ptr;
            ops->fb(l_fast, fb1);
            ops->fb(l_fast, fb2);
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(1) 2nd fb(moe_x) disjoint y1", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
            dx_slot_2.get(l_fast, h_got_x.data());
            std::vector<float> h_alt_exp((size_t) slots * E);
            for (int t = 0; t < T_mx; ++t)
                for (int k = 0; k < K_mx; ++k)
                    std::memcpy(h_alt_exp.data() + (size_t) (t * K_mx + k) * E,
                                hx_alt.data() + (size_t) t * E, (size_t) E * sizeof(float));
            check_case("P0-2(1) 2nd fb(moe_x) disjoint y2", h_alt_exp, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (b) Partial overlap: fb2 writes second half of y1 -> first half MUST keep fb1!
            q4_step hstep_half{}; hstep_half.T = T_mx / 2;
            dev_arr dstep_half(ops, dev, sizeof(q4_step));
            dstep_half.put(l_ref, &hstep_half);
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_part = fb;
            fb_part.seq.step = (const q4_step *) dstep_half.ptr;
            fb_part.seq.rec  = (const uint8_t *) dstep_half.ptr;
            fb_part.seq.T_cap = T_mx / 2;
            fb_part.a = (const float *) dx_alt.ptr;
            fb_part.y = (float *) dx_slot_fast.ptr + (size_t) (slots / 2) * E;
            ops->fb(l_fast, fb1);
            ops->fb(l_fast, fb_part);
            dx_slot_fast.get(l_fast, h_got_x.data());
            std::vector<float> h_part_exp = h_ref_x;
            std::memcpy(h_part_exp.data() + (size_t) (slots / 2) * E,
                        h_alt_exp.data(), (size_t) (slots / 2) * E * sizeof(float));
            check_case("P0-2(1) 2nd fb(moe_x) partial overlap", h_part_exp, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) Chained fb2.a == fb1.y: fb2 reads fb1's destination!
            dx_slot_fast.poison_f32(l_fast);
            dx_slot_2.poison_f32(l_fast);
            q4a_fb fb_chain = fb;
            fb_chain.seq.step  = (const q4_step *) dstep_half.ptr;
            fb_chain.seq.rec   = (const uint8_t *) dstep_half.ptr;
            fb_chain.seq.T_cap = T_mx / 2;
            fb_chain.a         = (const float *) dx_slot_fast.ptr;
            fb_chain.y         = (float *) dx_slot_2.ptr;
            ops->fb(l_fast, fb1);
            ops->fb(l_fast, fb_chain);
            std::vector<float> h_chain_got((size_t) (slots / 2) * E), h_chain_ref((size_t) (slots / 2) * E);
            ops->copy(l_fast, h_chain_got.data(), dx_slot_2.ptr, h_chain_got.size() * sizeof(float));
            ops->sync(l_fast);
            for (int t = 0; t < T_mx / 2; ++t)
                for (int k = 0; k < K_mx; ++k)
                    std::memcpy(h_chain_ref.data() + (size_t) (t * K_mx + k) * E,
                                h_ref_x.data() + (size_t) t * E, (size_t) E * sizeof(float));
            check_case("P0-2(1) 2nd fb(moe_x) chained a==y1", h_chain_ref, h_chain_got, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (d) fb2.y overwrites fb1.a: fb1 MUST materialize into y1 BEFORE fb2 overwrites fb1.a!
            ops->copy(l_fast, dx_src_tmp.ptr, dx_tok.ptr, (size_t) T_mx * E * sizeof(float));
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_ow1 = fb; fb_ow1.a = (const float *) dx_src_tmp.ptr; fb_ow1.y = (float *) dx_slot_fast.ptr;
            q4a_fb fb_ow2 = fb; fb_ow2.a = (const float *) dx_alt.ptr;     fb_ow2.y = (float *) dx_src_tmp.ptr;
            ops->fb(l_fast, fb_ow1);
            ops->fb(l_fast, fb_ow2);
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(1) 2nd fb(moe_x) y2 overwrites a1", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
        }

        // B6. P0-2(2): gdn_scan use_x16 clobber between Gate and Up MUST reset moe_x.ready!
        {
            const int Hk = 8, Hv = 32, S = 128, dc = 4;
            const int T_gdn_cap = 3200, T_gdn_live = 64;
            const int kd = Hk * S, vd = Hv * S, cd = 2 * kd + vd;
            q4_tc_budget tcb{};
            tcb.x16 = 36ULL << 20;  // 72 MiB > w16 64 MiB cap -> forces gdn_scan use_x16 == true!
            ops->reserve_tc(dev, tcb);

            q4_step h_gstep{}; h_gstep.T = T_gdn_live; h_gstep.slot = 0;
            dev_arr d_gstep(ops, dev, sizeof(q4_step));
            d_gstep.put(l_ref, &h_gstep);
            dev_arr d_gx(ops, dev, (size_t) T_gdn_live * cd * sizeof(float));
            dev_arr d_gbeta(ops, dev, (size_t) T_gdn_live * Hv * sizeof(float));
            dev_arr d_gg(ops, dev, (size_t) T_gdn_live * Hv * sizeof(float));
            dev_arr d_go(ops, dev, (size_t) T_gdn_live * vd * sizeof(float));
            dev_arr d_gst(ops, dev, (size_t) Hv * S * S * sizeof(float));
            d_gx.fill_f32(l_fast, 0.1f);
            d_gbeta.fill_f32(l_fast, 0.25f);
            d_gg.fill_f32(l_fast, -0.05f);
            ops->fill(l_fast, d_gst.ptr, 0, d_gst.sz);
            d_go.poison_f32(l_fast);

            q4a_gdn gd{};
            gd.seq.step  = (const q4_step *) d_gstep.ptr;
            gd.seq.rec   = (const uint8_t *) d_gstep.ptr;
            gd.seq.T_cap = T_gdn_cap;
            gd.st.base   = (uint8_t *) d_gst.ptr;
            gd.st.slot_bytes = (uint64_t) Hv * S * S * sizeof(float);
            gd.ssm_off   = 0;
            gd.Hk = Hk; gd.Hv = Hv; gd.S = S; gd.dc = dc; gd.eps = 1e-6f;
            gd.x    = (float *) d_gx.ptr;
            gd.beta = (float *) d_gbeta.ptr;
            gd.g    = (float *) d_gg.ptr;
            gd.o    = (float *) d_go.ptr;

            dx_slot_fast.poison_f32(l_fast); dg_fast.poison_f32(l_fast); du_fast.poison_f32(l_fast);
            q4g_sm120a_reset_dispatch_stats();
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            am.x = (const float *) dx_slot_fast.ptr;
            am.y = (float *) dg_fast.ptr;
            ops->mm(l_fast, am);
            ops->gdn_scan(l_fast, gd);
            am.y = (float *) du_fast.ptr;
            ops->mm(l_fast, am);
            q4g_sm120a_get_dispatch_stats(st);
            check_native_or_fallback(np.group_ok(slots), st[ST_QUANT_MXFP8] == 2 && st[ST_MXFP4_GROUP_128X64] == 2,
                                     sum_sm120a_gemm_stats(st), "P0-2(2) gdn_scan use_x16 resets moe_x.ready");
            du_fast.get(l_fast, fu.data());
            check_case("P0-2(2) gdn_scan use_x16 -> Up MXFP4", rm, fu, 0.0, 0.0, 0.998, 0.05, 0.15);
            ops->reserve_tc(dev, q4_tc_budget{});
        }

        // B7. P0-2(3): Cross-stream ordering (copy queue, sync, event_record, src overwrite on copy queue)
        const bool has_deferred_moe_x = (ops->info(dev).backend == "cuda");
        {
            const q4_launch l_copy = {dev, q4_queue_copy, l_fast.mode};
            auto sync_non_cuda_to_copy = [&]() {
                if (!has_deferred_moe_x) {
                    const int ev = ops->event_record(l_fast);
                    ops->event_wait(l_copy, ev);
                    ops->event_free(ev);
                }
            };
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr dx_tmp_a(ops, dev, (size_t) T_mx * E * 4);

            // (a) Defer on compute queue -> read on copy queue via copy(l_copy, host, y)
            dx_slot_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            sync_non_cuda_to_copy();
            ops->copy(l_copy, h_got_x.data(), dx_slot_fast.ptr, h_got_x.size() * sizeof(float));
            ops->sync(l_copy);
            check_case("P0-2(3) cross-stream copy(l_copy) read y", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (b) Defer on compute queue -> sync(l_copy) MUST flush & order before host reads y!
            dx_slot_fast.poison_f32(l_fast);
            ops->fb(l_fast, fb);
            sync_non_cuda_to_copy();
            ops->sync(l_copy);
            ops->copy(l_copy, h_got_x.data(), dx_slot_fast.ptr, h_got_x.size() * sizeof(float));
            ops->sync(l_copy);
            check_case("P0-2(3) cross-stream sync(l_copy)", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) Defer on compute queue -> event_record(l_fast) + event_wait(l_copy) -> copy on l_copy
            dx_slot_fast.poison_f32(l_fast);
            ops->fb(l_fast, fb);
            const int ev = ops->event_record(l_fast);
            ops->event_wait(l_copy, ev);
            ops->event_free(ev);
            ops->copy(l_copy, h_got_x.data(), dx_slot_fast.ptr, h_got_x.size() * sizeof(float));
            ops->sync(l_copy);
            check_case("P0-2(3) event_record flushes deferred moe_x", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (d) Cross-stream copy(l_copy) overwriting source a MUST flush & wait before overwrite!
            ops->copy(l_fast, dx_tmp_a.ptr, dx_tok.ptr, dx_tmp_a.sz);
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_s = fb; fb_s.a = (const float *) dx_tmp_a.ptr; fb_s.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb_s);
            sync_non_cuda_to_copy();
            ops->copy(l_copy, dx_tmp_a.ptr, dx_alt.ptr, dx_tmp_a.sz);
            ops->sync(l_copy);
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(3) cross-stream copy overwrites src a", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
        }

        // B8. P0-2(3): fill() override (partial overwrite on compute & copy, src overwrite, full overwrite)
        {
            const q4_launch l_copy = {dev, q4_queue_copy, l_fast.mode};
            auto sync_non_cuda_to_copy = [&]() {
                if (!has_deferred_moe_x) {
                    const int ev = ops->event_record(l_fast);
                    ops->event_wait(l_copy, ev);
                    ops->event_free(ev);
                }
            };
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr dx_tmp_a(ops, dev, (size_t) T_mx * E * 4);
            const size_t half_b = (size_t) (slots / 2) * E * sizeof(float);

            // (a) Partial fill of second half of y on compute and copy queues -> first half keeps hx!
            for (int qm = 0; qm < 2; ++qm) {
                const q4_launch & lq = (qm == 0) ? l_fast : l_copy;
                dx_slot_fast.poison_f32(l_fast);
                fb.y = (float *) dx_slot_fast.ptr;
                ops->fb(l_fast, fb);
                if (qm == 1) sync_non_cuda_to_copy();
                ops->fill(lq, (uint8_t *) dx_slot_fast.ptr + half_b, 0, half_b);
                ops->sync(lq);
                dx_slot_fast.get(l_fast, h_got_x.data());
                std::vector<float> h_exp = h_ref_x;
                std::fill(h_exp.begin() + (size_t) (slots / 2) * E, h_exp.end(), 0.0f);
                check_case(qm == 0 ? "P0-2(3) partial fill(y) compute" : "P0-2(3) partial fill(y) copy",
                           h_exp, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
            }

            // (b) fill overwriting source a MUST flush y first!
            ops->copy(l_fast, dx_tmp_a.ptr, dx_tok.ptr, dx_tmp_a.sz);
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_s = fb; fb_s.a = (const float *) dx_tmp_a.ptr; fb_s.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb_s);
            sync_non_cuda_to_copy();
            ops->fill(l_copy, dx_tmp_a.ptr, 0, dx_tmp_a.sz);
            ops->sync(l_copy);
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(3) fill(a) flushes before zeroing src", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) Full fill covering all of y discards deferred moe_x cleanly!
            dx_slot_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            ops->fill(l_fast, dx_slot_fast.ptr, 0, dx_slot_fast.sz);
            dx_slot_fast.get(l_fast, h_got_x.data());
            float max_nz = 0.0f;
            for (float v : h_got_x) max_nz = std::max(max_nz, std::fabs(v));
            check_cond(max_nz == 0.0f, "P0-2(3) full fill(y) discards deferred moe_x cleanly");
        }

        // B9. P0-2(3): copy_peer() override (same-device read y, write a, partial overwrite y)
        {
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr dx_peer_dst(ops, dev, (size_t) slots * E * 4);
            dev_arr dx_tmp_a(ops, dev, (size_t) T_mx * E * 4);

            // (a) copy_peer reading y
            dx_slot_fast.poison_f32(l_fast);
            dx_peer_dst.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            ops->copy_peer(dev, dx_peer_dst.ptr, dev, dx_slot_fast.ptr, dx_slot_fast.sz);
            dx_peer_dst.get(l_fast, h_got_x.data());
            check_case("P0-2(3) copy_peer reads deferred y", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (b) copy_peer overwriting source a
            ops->copy(l_fast, dx_tmp_a.ptr, dx_tok.ptr, dx_tmp_a.sz);
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_s = fb; fb_s.a = (const float *) dx_tmp_a.ptr; fb_s.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb_s);
            ops->copy_peer(dev, dx_tmp_a.ptr, dev, dx_alt.ptr, dx_tmp_a.sz);
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(3) copy_peer overwrites src a", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) copy_peer partial overwrite of y
            dx_slot_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            const size_t part_b = (size_t) T_mx * E * sizeof(float);
            ops->copy_peer(dev, (uint8_t *) dx_slot_fast.ptr + part_b, dev, dx_alt.ptr, part_b);
            dx_slot_fast.get(l_fast, h_got_x.data());
            std::vector<float> h_exp = h_ref_x;
            std::memcpy(h_exp.data() + (size_t) T_mx * E, hx_alt.data(), part_b);
            check_case("P0-2(3) copy_peer partial overwrite y", h_exp, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
        }

        // B10. P0-2(3): norm(), non-TC mm_multi(T=4), and moe_pf_run_proj reading/partially-overwriting y
        {
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr d_nw(ops, dev, (size_t) E * sizeof(float));
            d_nw.fill_f32(l_ref, 1.0f);
            dev_arr d_ny_ref(ops, dev, (size_t) 4 * E * sizeof(float));
            dev_arr d_ny_fast(ops, dev, (size_t) 4 * E * sizeof(float));

            // (a) norm reading interior of deferred y (2 rows past base!)
            q4a_norm na{};
            na.x = (const float *) dx_slot_ref.ptr + 2 * E; na.ldx = E;
            na.y = (float *) d_ny_ref.ptr; na.ldy = E;
            na.rows = 4; na.n = E; na.eps = 1e-6f; na.w = (const float *) d_nw.ptr; na.w_groups = 1;
            ops->norm(l_ref, na);
            dx_slot_fast.poison_f32(l_fast);
            d_ny_fast.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            na.x = (const float *) dx_slot_fast.ptr + 2 * E;
            na.y = (float *) d_ny_fast.ptr;
            ops->norm(l_fast, na);
            std::vector<float> nr(4 * E), nf(4 * E);
            d_ny_ref.get(l_ref, nr.data()); d_ny_fast.get(l_fast, nf.data());
            check_case("P0-2(3) norm reads interior deferred y", nr, nf, 0.0, 0.0, 0.99999, 1e-4, 1e-3);

            // (b) norm partial overwrite of y -> untouched rows MUST keep hx!
            dx_slot_fast.poison_f32(l_fast);
            ops->fb(l_fast, fb);
            q4a_norm np_ov{};
            np_ov.x = (const float *) dx_alt.ptr; np_ov.ldx = E;
            np_ov.y = (float *) dx_slot_fast.ptr; np_ov.ldy = E;
            np_ov.rows = 4; np_ov.n = E; np_ov.eps = 1e-6f; np_ov.w = (const float *) d_nw.ptr; np_ov.w_groups = 1;
            ops->norm(l_fast, np_ov);
            dx_slot_fast.get(l_fast, h_got_x.data());
            std::vector<float> tail_r(h_ref_x.begin() + 4 * E, h_ref_x.end());
            std::vector<float> tail_f(h_got_x.begin() + 4 * E, h_got_x.end());
            check_case("P0-2(3) norm partial overwrite preserves tail", tail_r, tail_f, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) Non-TC mm_multi(T=4) reading interior of deferred y (2 rows past base!)
            dev_arr d_mm0_r(ops, dev, (size_t) 4 * N_OUT * 4), d_mm1_r(ops, dev, (size_t) 4 * N_OUT * 4);
            dev_arr d_mm0_f(ops, dev, (size_t) 4 * N_OUT * 4), d_mm1_f(ops, dev, (size_t) 4 * N_OUT * 4);
            q4a_mm m4{};
            m4.w = aq.w; m4.w.expert_stride = 0; m4.ldx = E; m4.ldy = N_OUT; m4.T = 4;
            q4a_mm p_ref[2] = {m4, m4};
            p_ref[0].x = p_ref[1].x = (const float *) dx_slot_ref.ptr + 2 * E;
            p_ref[0].y = (float *) d_mm0_r.ptr; p_ref[1].y = (float *) d_mm1_r.ptr;
            q4_dev_mm_multi(*ops, l_ref, p_ref, 2);

            dx_slot_fast.poison_f32(l_fast);
            d_mm0_f.poison_f32(l_dense); d_mm1_f.poison_f32(l_dense);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            q4a_mm p_fast[2] = {m4, m4};
            p_fast[0].x = p_fast[1].x = (const float *) dx_slot_fast.ptr + 2 * E;
            p_fast[0].y = (float *) d_mm0_f.ptr; p_fast[1].y = (float *) d_mm1_f.ptr;
            q4_dev_mm_multi(*ops, l_dense, p_fast, 2);
            std::vector<float> m4r((size_t) 4 * N_OUT), m4f((size_t) 4 * N_OUT);
            d_mm0_r.get(l_ref, m4r.data()); d_mm0_f.get(l_dense, m4f.data());
            check_case("P0-2(3) non-TC mm_multi(T=4) reads y", m4r, m4f, 0.0, 0.0, 0.999, 0.02, 0.05);

            // (d) moe_pf_run_proj (glm53_ext) reading deferred y!
            dev_arr d_pr_r(ops, dev, (size_t) slots * N_OUT * 4), d_pr_f(ops, dev, (size_t) slots * N_OUT * 4);
            q4a_glm53 gpr{};
            gpr.op = q4_glm53_moe_proj; gpr.T = T_mx; gpr.n_expert = NE; gpr.top_k = K_mx;
            gpr.sel_idx = (int32_t *) dsel.ptr; gpr.w_g = am.w;
            gpr.mode = 0; gpr.x = (const float *) dx_slot_ref.ptr; gpr.out = (float *) d_pr_r.ptr;
            ops->glm53_ext(l_ref, gpr);
            dx_slot_fast.poison_f32(l_fast); d_pr_f.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            gpr.mode = 1; gpr.x = (const float *) dx_slot_fast.ptr; gpr.out = (float *) d_pr_f.ptr;
            ops->glm53_ext(l_fast, gpr);
            d_pr_r.get(l_ref, fg.data()); d_pr_f.get(l_fast, fu.data());
            check_case("P0-2(3) moe_pf_run_proj reads deferred y", fg, fu, 0.0, 0.0, 0.998, 0.05, 0.15);
        }

        // B11. P0-2(3): True byte extents in elem() / fb(q4fb_tap) + sparse mm_out_bytes past a.T!
        {
            std::vector<float> h_ref_x((size_t) slots * E), h_got_x((size_t) slots * E);
            dx_slot_ref.get(l_ref, h_ref_x.data());
            dev_arr d_el_r(ops, dev, (size_t) 4 * E * 4), d_el_f(ops, dev, (size_t) 4 * E * 4);

            // (a) elem(copy) reading interior of deferred y (2 rows past pointer base -> sizeof(float) would miss!)
            q4a_elem el{};
            el.op = q4_elem_copy; el.lda = E; el.ldy = E; el.rows = 4; el.n = E;
            el.a = (const float *) dx_slot_ref.ptr + 2 * E; el.y = (float *) d_el_r.ptr;
            ops->elem(l_ref, el);
            dx_slot_fast.poison_f32(l_fast); d_el_f.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            el.a = (const float *) dx_slot_fast.ptr + 2 * E; el.y = (float *) d_el_f.ptr;
            ops->elem(l_fast, el);
            std::vector<float> er(4 * E), ef(4 * E);
            d_el_r.get(l_ref, er.data()); d_el_f.get(l_fast, ef.data());
            check_case("P0-2(3) elem interior read extent", er, ef, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (b) fb(q4fb_tap) reading interior of deferred y (2 rows past base!)
            q4_step h_s4{}; h_s4.T = 4;
            dev_arr d_s4(ops, dev, sizeof(q4_step)); d_s4.put(l_ref, &h_s4);
            q4a_fb ftap{};
            ftap.op = q4fb_tap; ftap.seq.step = (const q4_step *) d_s4.ptr; ftap.seq.rec = (const uint8_t *) d_s4.ptr;
            ftap.seq.T_cap = 4; ftap.n = E; ftap.hc = 1; ftap.alpha = 0.5f;
            ftap.a = (const float *) dx_slot_ref.ptr + 2 * E; ftap.y = (float *) d_el_r.ptr;
            ops->fb(l_ref, ftap);
            dx_slot_fast.poison_f32(l_fast); d_el_f.poison_f32(l_fast);
            fb.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb);
            ftap.a = (const float *) dx_slot_fast.ptr + 2 * E; ftap.y = (float *) d_el_f.ptr;
            ops->fb(l_fast, ftap);
            d_el_r.get(l_ref, er.data()); d_el_f.get(l_fast, ef.data());
            check_case("P0-2(3) fb(tap) interior read extent", er, ef, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);

            // (c) Sparse mm_out_bytes past a.T: T_sp=128, k0=8, k_il=4 -> act=512, phys=1024.
            //     Place deferred mx.fb.a at slot 600 inside sparse mm's output buffer!
            const int T_sp = 128, k0_sp = 8, kil_sp = 4, phys_sp = T_sp * k0_sp, act_sp = T_sp * kil_sp;
            std::vector<int32_t> hsp_cols, hsp_tiles;
            std::vector<std::vector<int32_t>> sp_exp(NE);
            for (int t = 0; t < T_sp; ++t)
                for (int j = 0; j < kil_sp; ++j)
                    sp_exp[(t * 3 + j) % NE].push_back(t * k0_sp + j);
            for (int e = 0; e < NE; ++e) {
                const int32_t n_e = (int32_t) sp_exp[e].size();
                for (int32_t off = 0; off < n_e; off += 64) {
                    const int32_t m = std::min(64, n_e - off);
                    hsp_tiles.push_back(e); hsp_tiles.push_back((int32_t) hsp_cols.size()); hsp_tiles.push_back(m);
                    for (int32_t i = 0; i < m; ++i) hsp_cols.push_back(sp_exp[e][off + i]);
                }
            }
            dev_arr d_sp_x(ops, dev, (size_t) phys_sp * E * 4);
            dev_arr d_sp_y(ops, dev, (size_t) phys_sp * N_OUT * 4);
            dev_arr d_sp_cols(ops, dev, hsp_cols.size() * 4), d_sp_tiles(ops, dev, hsp_tiles.size() * 4);
            d_sp_x.fill_f32(l_fast, 0.25f);
            d_sp_cols.put(l_fast, hsp_cols.data()); d_sp_tiles.put(l_fast, hsp_tiles.data());

            // Put mx.fb.a inside d_sp_y starting at slot 600 (> act_sp=512, < phys_sp=1024)!
            // 64 tokens * E(256) floats == 128 rows of N_OUT(128) floats -> fits in slots [600..728)!
            float * alias_a = (float *) d_sp_y.ptr + (size_t) 600 * N_OUT;
            ops->copy(l_fast, alias_a, dx_tok.ptr, (size_t) T_mx * E * sizeof(float));
            dx_slot_fast.poison_f32(l_fast);
            q4a_fb fb_sp = fb; fb_sp.a = alias_a; fb_sp.y = (float *) dx_slot_fast.ptr;
            ops->fb(l_fast, fb_sp);

            q4a_mm asp = am;
            asp.x = (const float *) d_sp_x.ptr; asp.y = (float *) d_sp_y.ptr;
            asp.T = act_sp; asp.cols = (const int32_t *) d_sp_cols.ptr;
            asp.tiles = (const int32_t *) d_sp_tiles.ptr; asp.n_tiles = (int32_t) (hsp_tiles.size() / 3);
            ops->mm(l_fast, asp);  // Scatters into slots 600..727 -> MUST flush fb_sp BEFORE overwriting alias_a!
            dx_slot_fast.get(l_fast, h_got_x.data());
            check_case("P0-2(3) sparse mm_out_bytes past a.T flushes mx", h_ref_x, h_got_x, 0.0, 0.0, 0.99999, 1e-6, 1e-5, 1e-5f);
        }
    }

    // C. P0-3: Scale byte 0xff (finite 480.0 in NVFP4; finite 2^127*twiceE2M1 in MXFP4) and 0x7f (0.0 in NVFP4)
    {
        const int E = 256, N_OUT = 128;
        // C1. T_NVFP4 with 0xff (480.0), 0x7f (0.0), 0xfe (448.0), 0x30 (normal) across T=16 (64x16) and T=32 (128x64)
        for (int tc : {16, 32}) {
            uint64_t rb = 0, es = 0;
            auto hw = make_weights(q4::T_NVFP4, 1, N_OUT, E, rb, es);
            const int nb = E / 64;
            for (int r = 0; r < N_OUT; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t * blk = hw.data() + (size_t) r * rb + (size_t) b * 36u;
                    if (r < 32) {
                        // Rotate special scale bytes across K-blocks so K-halves differ independently!
                        const uint8_t pat[4] = {0xffu, 0x7fu, (uint8_t) (0x2cu + (b & 7)), 0xffu};
                        for (int sb = 0; sb < 4; ++sb) blk[sb] = pat[(sb + b) & 3];
                    } else if (r < 64) {
                        blk[0] = 0x7fu; blk[1] = 0x7fu; blk[2] = 0x7fu; blk[3] = 0x7fu;  // all 0x7f -> exact 0
                    } else {
                        const uint8_t pat[4] = {0xffu, 0xfeu, 0x80u, (uint8_t) (0x34u + ((r + b) & 7))};
                        for (int sb = 0; sb < 4; ++sb) blk[sb] = pat[(sb + r + b) & 3];
                    }
                }
            }
            std::vector<float> hx((size_t) tc * E);
            for (float & v : hx) v = next_f32(-0.25f, 0.25f);
            dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
            dev_arr dy_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_fast(ops, dev, (size_t) tc * N_OUT * 4);
            dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
            dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_dense);

            q4a_mm a{};
            a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = E; a.w.n_out = N_OUT;
            a.w.type = q4::T_NVFP4; a.w.scale = 1.0f;
            a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = tc;

            a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
            q4g_sm120a_reset_dispatch_stats();
            a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            const int idx = (tc <= 16) ? ST_NVFP4_DENSE_64X16 : ST_NVFP4_DENSE_128X64;
            check_native_or_fallback(np.dense_ok(tc), st[idx] == 1, sum_sm120a_gemm_stats(st),
                                     tc <= 16 ? "P0-3 NVFP4 0xff used 64x16" : "P0-3 NVFP4 0xff used 128x64");
            std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
            dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "P0-3 NVFP4 0xff/0x7f T=%d", tc);
            check_case(lbl, vr, vf, 0.0, 0.0, 0.999, 0.03, 0.08);
            // Rows 32..63 (all 0x7f) must be exact 0.0f
            float max_7f = 0.0f;
            for (int t = 0; t < tc; ++t)
                for (int r = 32; r < 64; ++r)
                    max_7f = std::max(max_7f, std::fabs(vf[(size_t) t * N_OUT + r]));
            check_cond(max_7f == 0.0f, "P0-3 NVFP4 0x7f scale produces exact 0.0");
        }

        // C2. T_MXFP4 with 0xff scale byte and +-0.5 E2M1 codes (twiceE2M1=+-1 -> finite +-2^127) with x ~ 2^-100
        {
            const int tc = 16;
            uint64_t rb = 0, es = 0;
            auto hw = make_weights(q4::T_MXFP4, 1, N_OUT, E, rb, es);
            const int nb = E / 32;
            for (int r = 0; r < N_OUT; ++r) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t * blk = hw.data() + (size_t) r * rb + (size_t) b * 17u;
                    // Vary scales across K-blocks so K-halves differ independently!
                    blk[0] = (r < 64) ? (((b + r) & 1) ? 0xffu : 0xfdu) : (((b + r) & 1) ? 0xfeu : 0xfcu);
                    for (int k = 1; k < 17; ++k) {
                        // nibbles 1 (+0.5) and 9 (-0.5) so weight value is finite +-2^127 for 0xff!
                        blk[k] = ((r + b + k) & 1) ? 0x19u : 0x91u;
                    }
                }
            }
            const float x_scale = std::ldexp(1.0f, -100);
            std::vector<float> hx((size_t) tc * E);
            for (float & v : hx) v = next_f32(-1.0f, 1.0f) * x_scale;
            dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
            dev_arr dy_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_fast(ops, dev, (size_t) tc * N_OUT * 4);
            dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
            dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_dense);

            q4a_mm a{};
            a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = E; a.w.n_out = N_OUT;
            a.w.type = q4::T_MXFP4; a.w.scale = 1.0f;
            a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = tc;

            a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
            q4g_sm120a_reset_dispatch_stats();
            a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_native_or_fallback(np.dense_ok(tc), st[ST_MXFP4_DENSE_64X16] == 1, sum_sm120a_gemm_stats(st),
                                     "P0-3 MXFP4 0xff used 64x16");
            std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
            dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
            check_case("P0-3 MXFP4 0xff finite T=16", vr, vf, 0.0, 0.0, 0.998, 0.05, 0.15);
        }
    }

    // D. P0-4 & P0-5 + P1-6/7: hy4 q4_hy4_nvfp4_mm 1-, 2-, and 3-projection packed (T=16, 17, 65),
    //    K-varying scales (neg, tiny 2^-15, large >28, neg_huge -512) + R1 cancellation vector!
    {
        const int E = 256, N_OUT = 128, nb32 = E / 32;
        const size_t nib_b = (size_t) N_OUT * (E / 2);
        const size_t sc_b  = (size_t) N_OUT * nb32 * sizeof(uint16_t);
        std::vector<uint8_t> hw_p0(nib_b + sc_b, 0u), hw_p1(nib_b + sc_b, 0u), hw_p2(nib_b + sc_b, 0u);
        auto fill_hy4_w = [&](std::vector<uint8_t> & buf, float scale_override, int mode) {
            uint16_t * ds = reinterpret_cast<uint16_t *>(buf.data() + nib_b);
            for (int r = 0; r < N_OUT; ++r) {
                for (int b = 0; b < nb32; ++b) {
                    uint8_t * bn = buf.data() + (size_t) r * (E / 2) + (size_t) b * 16u;
                    for (int k = 0; k < 16; ++k) {
                        // Force odd/extreme signed-INT4 codes {-8, -7, -5, +5, +7} so Wl != 0 heavily!
                        const int8_t qs[8] = {-8, -7, -5, 5, 7, -8, 7, -5};
                        const uint8_t lo = (uint8_t) (qs[(r + b + k) & 7] & 0x0f);
                        const uint8_t hi = (uint8_t) (qs[(r + b + k + 3) & 7] & 0x0f);
                        bn[k] = lo | (uint8_t) (hi << 4);
                    }
                    const float k_var = 0.625f + 0.25f * (float) ((r + b * 3) & 3);
                    float sc = scale_override * k_var;
                    if (mode == 1) {
                        const int cat = (r / 32);
                        if (cat == 0)      sc = -0.35f * k_var;                  // negative scale
                        else if (cat == 1) sc = std::ldexp(1.0f, -15) * k_var;   // tiny 2^-15
                        else if (cat == 2) sc = 48.5f * k_var;                   // >28
                        else               sc = -512.0f * k_var;                 // negative AND >>28
                    } else if (mode == 2) {
                        // R1 cancellation vector: alternating opposite-sign large scales along K!
                        sc = ((b & 1) == 0) ? (32.0f * (1.0f + 0.0625f * (float) (b >> 1)))
                                            : (-32.0f * (1.0f + 0.0625f * (float) (b >> 1)));
                    }
                    ds[(size_t) r * nb32 + b] = f32_to_f16(sc);
                }
            }
        };
        fill_hy4_w(hw_p0, 0.0f, 1);
        fill_hy4_w(hw_p1, std::ldexp(-1.0f, -15), 0);
        fill_hy4_w(hw_p2, 0.0f, 2);

        for (int tc : {16, 17, 65}) {
            std::vector<float> hx((size_t) tc * E);
            for (int t = 0; t < tc; ++t) {
                for (int c = 0; c < E; ++c) {
                    // For row 0, use strong ~25x alternating-block cancellation above the HILO quant noise floor
                    // so standalone per-row scoring is tightly discriminating (cos >= 0.999, relL2 <= 0.02).
                    hx[(size_t) t * E + c] = (t == 0)
                        ? (0.75f + 0.05f * (float) ((c & 31) - 16) + 0.25f * (float) ((c >> 5) & 1))
                        : next_f32(-1.5f, 1.5f);
                }
            }
            const size_t xq_b = 2u * (size_t) tc * (E + nb32 * sizeof(float));
            dev_arr dw0(ops, dev, hw_p0.size()), dw1(ops, dev, hw_p1.size()), dw2(ops, dev, hw_p2.size());
            dev_arr dx(ops, dev, hx.size() * 4), dxq(ops, dev, xq_b);
            dev_arr dy0_ref(ops, dev, (size_t) tc * N_OUT * 4), dy0_fast(ops, dev, (size_t) tc * N_OUT * 4);
            dev_arr dy1_ref(ops, dev, (size_t) tc * N_OUT * 4), dy1_fast(ops, dev, (size_t) tc * N_OUT * 4);
            dev_arr dy2_ref(ops, dev, (size_t) tc * N_OUT * 4), dy2_fast(ops, dev, (size_t) tc * N_OUT * 4);
            dw0.put(l_ref, hw_p0.data()); dw1.put(l_ref, hw_p1.data()); dw2.put(l_ref, hw_p2.data());
            dx.put(l_ref, hx.data());

            q4a_hy4 qa{};
            qa.op = q4_hy4_quant_x_q8; qa.T = tc; qa.E = E;
            qa.x = (const float *) dx.ptr; qa.out = (float *) dxq.ptr;
            ops->hy4_ext(l_ref, qa);

            // Test 1-projection packed (slot=1) at T=17 and 3-projection packed (slot=3) at T=16, 17, 65!
            for (int n_proj : (tc == 17 ? std::vector<int>{1, 3} : std::vector<int>{3})) {
                dy0_ref.poison_f32(l_ref); dy0_fast.poison_f32(l_dense);
                dy1_ref.poison_f32(l_ref); dy1_fast.poison_f32(l_dense);
                dy2_ref.poison_f32(l_ref); dy2_fast.poison_f32(l_dense);

                q4a_hy4 m{};
                m.op = q4_hy4_nvfp4_mm; m.T = tc; m.E = E; m.slot = n_proj;
                m.x = (const float *) dxq.ptr;
                m.w_g.data = (const uint8_t *) dw0.ptr; m.w_g.n_in = E; m.w_g.n_out = N_OUT; m.w_g.type = q4::T_NVFP4;
                if (n_proj >= 2) {
                    m.w_u.data = (const uint8_t *) dw1.ptr; m.w_u.n_in = E; m.w_u.n_out = N_OUT; m.w_u.type = q4::T_NVFP4;
                }
                if (n_proj >= 3) {
                    m.x2 = (const float *) dw2.ptr; m.H = N_OUT;
                }

                m.mode = 0; m.out = (float *) dy0_ref.ptr;
                if (n_proj >= 2) m.out2  = (float *) dy1_ref.ptr;
                if (n_proj >= 3) m.state = (float *) dy2_ref.ptr;
                ops->hy4_ext(l_ref, m);

                q4g_sm120a_reset_dispatch_stats();
                m.mode = 1; m.out = (float *) dy0_fast.ptr;
                if (n_proj >= 2) m.out2  = (float *) dy1_fast.ptr;
                if (n_proj >= 3) m.state = (float *) dy2_fast.ptr;
                ops->hy4_ext(l_dense, m);
                uint64_t st[13]{};
                q4g_sm120a_get_dispatch_stats(st);
                char dlbl[80];
                std::snprintf(dlbl, sizeof(dlbl), "P0-4/5 hy4_nvfp4_mm slot=%d T=%d", n_proj, tc);
                check_native_or_fallback(np.dense_ok(tc), st[ST_HY4_NVFP4_DENSE] == 1, sum_sm120a_gemm_stats(st), dlbl);

                std::vector<float> r0((size_t) tc * N_OUT), f0((size_t) tc * N_OUT);
                dy0_ref.get(l_ref, r0.data()); dy0_fast.get(l_dense, f0.data());
                const char * cats[4] = {"neg(-0.35)", "tiny(2^-15)", "large(48.5)", "neg_huge(-512)"};
                for (int c = 0; c < 4; ++c) {
                    std::vector<float> sub_r, sub_f;
                    for (int t = 0; t < tc; ++t)
                        for (int r = c * 32; r < (c + 1) * 32; ++r) {
                            sub_r.push_back(r0[(size_t) t * N_OUT + r]);
                            sub_f.push_back(f0[(size_t) t * N_OUT + r]);
                        }
                    char lbl[80];
                    std::snprintf(lbl, sizeof(lbl), "P0-4/5 hy4 s=%d T=%d %s", n_proj, tc, cats[c]);
                    check_case(lbl, sub_r, sub_f, 0.0, 0.0, 0.999, 0.025, 0.08, 1e-6f);
                }
                if (n_proj >= 2) {
                    std::vector<float> r1((size_t) tc * N_OUT), f1((size_t) tc * N_OUT);
                    dy1_ref.get(l_ref, r1.data()); dy1_fast.get(l_dense, f1.data());
                    char lbl2[80];
                    std::snprintf(lbl2, sizeof(lbl2), "P0-4/5 hy4 p1 -2^-15 T=%d", tc);
                    check_case(lbl2, r1, f1, 0.0, 0.0, 0.999, 0.025, 0.08, 1e-6f);
                }
                if (n_proj >= 3) {
                    std::vector<float> r2((size_t) tc * N_OUT), f2((size_t) tc * N_OUT);
                    dy2_ref.get(l_ref, r2.data()); dy2_fast.get(l_dense, f2.data());
                    char lbl3[80];
                    std::snprintf(lbl3, sizeof(lbl3), "P0-4/5 hy4 p2 R1-cancel T=%d", tc);
                    check_case(lbl3, r2, f2, 0.0, 0.0, 0.998, 0.04, 0.12, 1e-5f);
                    // P1-7: Score row 0 (~25x cancellation row) SEPARATELY so other rows cannot mask it!
                    std::vector<float> r2_row0(r2.begin(), r2.begin() + N_OUT);
                    std::vector<float> f2_row0(f2.begin(), f2.begin() + N_OUT);
                    std::snprintf(lbl3, sizeof(lbl3), "P1-7 hy4 p2 R1-cancel row0 T=%d", tc);
                    check_case(lbl3, r2_row0, f2_row0, 0.0, 0.0, 0.999, 0.025, 0.06, 1e-5f);
                }
            }
        }

        // D2. P1-7: Isolated 4th MMA term (Wl * Xl) check where Wh*Xh == Wl*Xh == Wh*Xl == 0 IDENTICALLY!
        //     8-elem repeating pattern:
        //       W  = {+7, +6, -6, -7, 0, 0, 0, 0} -> Wh = {+6, +6, -6, -6, 0..}, Wl = {+1, 0, 0, -1, 0..}
        //       X  = {+4.45, +3.55, +4.45, +3.55, +6, -6, +6, -6} -> Xh = {+4, +4, +4, +4, ...},
        //            Xl[0]==Xl[2] > 0, Xl[1]==Xl[3] < 0 -> first 3 MMA terms vanish identically,
        //            100% of the ~+28.7 output comes solely from Wl * Xl!
        {
            std::vector<uint8_t> hw_iso(nib_b + sc_b, 0u);
            uint16_t * ds_iso = reinterpret_cast<uint16_t *>(hw_iso.data() + nib_b);
            const int8_t wpat[8] = {7, 6, -6, -7, 0, 0, 0, 0};
            for (int r = 0; r < N_OUT; ++r) {
                for (int b = 0; b < nb32; ++b) {
                    uint8_t * bn = hw_iso.data() + (size_t) r * (E / 2) + (size_t) b * 16u;
                    for (int k = 0; k < 16; ++k) {
                        const uint8_t q = (uint8_t) (wpat[k & 7] & 0x0f);
                        bn[k] = q | (uint8_t) (q << 4);
                    }
                    ds_iso[(size_t) r * nb32 + b] = f32_to_f16((r & 1) ? -1.0f : 1.0f);
                }
            }
            const float xpat[8] = {4.45f, 3.55f, 4.45f, 3.55f, 6.0f, -6.0f, 6.0f, -6.0f};
            for (int tc : {16, 32}) {
                std::vector<float> hx_iso((size_t) tc * E);
                for (int t = 0; t < tc; ++t)
                    for (int c = 0; c < E; ++c)
                        hx_iso[(size_t) t * E + c] = ((t & 1) ? -1.0f : 1.0f) * xpat[c & 7];
                const size_t xq_b = 2u * (size_t) tc * (E + nb32 * sizeof(float));
                dev_arr dw_i(ops, dev, hw_iso.size()), dx_i(ops, dev, hx_iso.size() * 4), dxq_i(ops, dev, xq_b);
                dev_arr dyr(ops, dev, (size_t) tc * N_OUT * 4), dyf(ops, dev, (size_t) tc * N_OUT * 4);
                dw_i.put(l_ref, hw_iso.data()); dx_i.put(l_ref, hx_iso.data());
                q4a_hy4 qa{}; qa.op = q4_hy4_quant_x_q8; qa.T = tc; qa.E = E;
                qa.x = (const float *) dx_i.ptr; qa.out = (float *) dxq_i.ptr;
                ops->hy4_ext(l_ref, qa);

                dyr.poison_f32(l_ref); dyf.poison_f32(l_dense);
                q4a_hy4 m{}; m.op = q4_hy4_nvfp4_mm; m.T = tc; m.E = E; m.slot = 1;
                m.x = (const float *) dxq_i.ptr;
                m.w_g.data = (const uint8_t *) dw_i.ptr; m.w_g.n_in = E; m.w_g.n_out = N_OUT; m.w_g.type = q4::T_NVFP4;
                m.mode = 0; m.out = (float *) dyr.ptr; ops->hy4_ext(l_ref, m);
                q4g_sm120a_reset_dispatch_stats();
                m.mode = 1; m.out = (float *) dyf.ptr; ops->hy4_ext(l_dense, m);
                uint64_t st[13]{};
                q4g_sm120a_get_dispatch_stats(st);
                char dlbl[80];
                std::snprintf(dlbl, sizeof(dlbl), "P1-7 isolated Wl*Xl hy4 dispatch T=%d", tc);
                check_native_or_fallback(np.dense_ok(tc), st[ST_HY4_NVFP4_DENSE] == 1, sum_sm120a_gemm_stats(st), dlbl);
                std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
                dyr.get(l_ref, vr.data()); dyf.get(l_dense, vf.data());
                const cmp_metrics cm = compare_vecs(vr, vf);
                std::snprintf(dlbl, sizeof(dlbl), "P1-7 isolated Wl*Xl signal > 20 T=%d", tc);
                check_cond(cm.all_fin && cm.max_ref > 20.0f, dlbl);
                std::snprintf(dlbl, sizeof(dlbl), "P1-7 isolated Wl*Xl parity T=%d", tc);
                check_case(dlbl, vr, vf, 0.0, 0.0, 0.999, 0.06, 0.12, 1e-4f);
            }
        }
    }

    // E. P1-4: Row norm 2^-122 (no reciprocal overflow!) + NaN input propagation
    for (uint32_t ty : {q4::T_NVFP4, q4::T_MXFP4}) {
        const char * tname = (ty == q4::T_NVFP4) ? "NVFP4" : "MXFP4";
        const int tc = 16, E = 256, N_OUT = 128;
        uint64_t rb = 0, es = 0;
        auto hw = make_weights(ty, 1, N_OUT, E, rb, es);
        // Set moderate scales so product 2^-122 * w stays normal FP32 (~2^-120)
        const int qk = (ty == q4::T_NVFP4) ? 64 : 32;
        const int bs = (ty == q4::T_NVFP4) ? 36 : 17;
        for (int r = 0; r < N_OUT; ++r) {
            for (int b = 0; b < E / qk; ++b) {
                uint8_t * blk = hw.data() + (size_t) r * rb + (size_t) b * bs;
                if (ty == q4::T_NVFP4) { blk[0] = blk[1] = blk[2] = blk[3] = 0x48u; }  // scale = 4.0
                else                   { blk[0] = 129u; }                              // scale = 4.0
            }
        }
        const float tiny = std::ldexp(1.0f, -122);
        std::vector<float> hx((size_t) tc * E);
        for (float & v : hx) v = next_f32(-1.0f, 1.0f) * tiny;

        dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
        dev_arr dy_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_fast(ops, dev, (size_t) tc * N_OUT * 4);
        dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
        dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_dense);

        q4a_mm a{};
        a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = E; a.w.n_out = N_OUT;
        a.w.type = ty; a.w.scale = 1.0f;
        a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = tc;

        a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
        std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "P1-4 tiny 2^-122 row norm %s", tname);
        check_case(lbl, vr, vf, 0.0, 0.0, 0.998, 0.05, 0.15, 0.0f);

        // NaN injected into row 1 ONLY: pre-fill output with FINITE sentinel (1234.5f) so unwritten memory CANNOT pass!
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        hx[(size_t) 1 * E + 17] = make_poison_nan();
        dx.put(l_ref, hx.data());
        dy_ref.fill_f32(l_ref, 1234.5f); dy_fast.fill_f32(l_dense, 1234.5f);
        a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
        bool row1_all_nan = true;
        std::vector<float> r0_ref(N_OUT), r0_fast(N_OUT);
        for (int r = 0; r < N_OUT; ++r) {
            r0_ref[r]  = vr[r];
            r0_fast[r] = vf[r];
            if (!std::isnan(vf[(size_t) 1 * N_OUT + r])) row1_all_nan = false;
        }
        check_cond(row1_all_nan, (std::string("P1-4 NaN input row 1 propagates NaN (finite sentinel) ") + tname).c_str());
        std::snprintf(lbl, sizeof(lbl), "P1-4 NaN isolated row 0 %s", tname);
        check_case(lbl, r0_ref, r0_fast, 0.0, 0.0, 0.998, 0.05, 0.15);
    }

    // E2. P1-8: Wide K=4096 MXFP4 row with a SINGLE NaN block (block 0 = lanes 0..3 diverging from lanes 4..31),
    //     finite sentinel pre-fill, checking neighboring finite rows and warp-safe 4-lane shuffle reduction!
    {
        const int tc = 16, E = 4096, N_OUT = 64;
        uint64_t rb = 0, es = 0;
        auto hw = make_weights(q4::T_MXFP4, 1, N_OUT, E, rb, es);
        std::vector<float> hx((size_t) tc * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        hx[(size_t) 1 * E + 3]    = make_poison_nan();  // block 0 in row 1 (quad 0, lanes 0..3)
        hx[(size_t) 2 * E + 100]  = make_poison_nan();  // block 3 in row 2 (quad 3, lanes 12..15)
        dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
        dev_arr dy_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_fast(ops, dev, (size_t) tc * N_OUT * 4);
        dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
        dy_ref.fill_f32(l_ref, 1234.5f); dy_fast.fill_f32(l_dense, 1234.5f);

        q4a_mm a{};
        a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = E; a.w.n_out = N_OUT;
        a.w.type = q4::T_MXFP4; a.w.scale = 1.0f;
        a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = tc;

        a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        q4g_sm120a_reset_dispatch_stats();
        a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
        uint64_t st[13]{};
        q4g_sm120a_get_dispatch_stats(st);
        check_native_or_fallback(np.dense_ok(tc), st[ST_MXFP4_DENSE_64X16] == 1, sum_sm120a_gemm_stats(st),
                                 "P1-8 wide K=4096 single-NaN-block dispatched sm120a");
        std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
        dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
        bool nan_rows_ok = true;
        std::vector<float> fin_r, fin_f;
        for (int t = 0; t < tc; ++t) {
            for (int r = 0; r < N_OUT; ++r) {
                const size_t idx = (size_t) t * N_OUT + r;
                if (t == 1 || t == 2) {
                    if (!std::isnan(vf[idx])) nan_rows_ok = false;
                } else {
                    fin_r.push_back(vr[idx]);
                    fin_f.push_back(vf[idx]);
                }
            }
        }
        check_cond(nan_rows_ok, "P1-8 wide K=4096 single-NaN-block rows 1,2 propagate NaN (finite sentinel)");
        check_case("P1-8 wide K=4096 finite rows", fin_r, fin_f, 0.0, 0.0, 0.998, 0.05, 0.15);

        // P1-7: Direct quantised-byte inspection of all 127 finite blocks inside NaN-bearing rows 1 & 2!
        {
            std::vector<float> hx_clean = hx;
            hx_clean[(size_t) 1 * E + 3]   = 0.0f;
            hx_clean[(size_t) 2 * E + 100] = 0.0f;
            dev_arr dx_cln(ops, dev, hx_clean.size() * 4);
            dx_cln.put(l_dense, hx_clean.data());
            const int nb = E / 32;
            const size_t fp8_sz = (size_t) tc * E;
            const size_t sf_sz  = (size_t) tc * nb;
            dev_arr dfp8_nan(ops, dev, fp8_sz), dsf_nan(ops, dev, sf_sz);
            dev_arr dfp8_cln(ops, dev, fp8_sz), dsf_cln(ops, dev, sf_sz);
            ops->fill(l_dense, dfp8_nan.ptr, 0xaa, fp8_sz); ops->fill(l_dense, dsf_nan.ptr, 0xaa, sf_sz);
            ops->fill(l_dense, dfp8_cln.ptr, 0x55, fp8_sz); ops->fill(l_dense, dsf_cln.ptr, 0x55, sf_sz);
            ops->sync(l_dense);
            const bool p_ok1 = q4g_sm120a_quant_mxfp8_probe((const float *) dx.ptr, E, tc, E,
                                                            (uint8_t *) dfp8_nan.ptr, (uint8_t *) dsf_nan.ptr);
            const bool p_ok2 = q4g_sm120a_quant_mxfp8_probe((const float *) dx_cln.ptr, E, tc, E,
                                                            (uint8_t *) dfp8_cln.ptr, (uint8_t *) dsf_cln.ptr);
            if (has_sm120a && !np.no_sm120a) {
                check_cond(p_ok1 && p_ok2, "[NATIVE] P1-7 E2 MXFP8 quant probe ran on sm_120a");
                std::vector<uint8_t> hfp8_n(fp8_sz), hsf_n(sf_sz), hfp8_c(fp8_sz), hsf_c(sf_sz);
                dfp8_nan.get(l_dense, hfp8_n.data()); dsf_nan.get(l_dense, hsf_n.data());
                dfp8_cln.get(l_dense, hfp8_c.data()); dsf_cln.get(l_dense, hsf_c.data());
                bool fin_blocks_exact = true;
                bool nan_blocks_ok    = true;
                for (int r : {1, 2}) {
                    const int bad_b = (r == 1) ? 0 : 3;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t sf_v = hsf_n[(size_t) r * nb + b];
                        if (b == bad_b) {
                            if (sf_v != 0xffu) nan_blocks_ok = false;
                            for (int i = 0; i < 32; ++i)
                                if (hfp8_n[(size_t) r * E + b * 32 + i] != 0u) nan_blocks_ok = false;
                        } else {
                            if (sf_v != hsf_c[(size_t) r * nb + b]) fin_blocks_exact = false;
                            for (int i = 0; i < 32; ++i)
                                if (hfp8_n[(size_t) r * E + b * 32 + i] != hfp8_c[(size_t) r * E + b * 32 + i])
                                    fin_blocks_exact = false;
                        }
                    }
                }
                check_cond(nan_blocks_ok, "[NATIVE] P1-7 E2 NaN blocks (r1b0, r2b3) emit sf=0xff & zero fp8");
                check_cond(fin_blocks_exact, "[NATIVE] P1-7 E2 all 127 finite blocks in NaN rows match clean bytes bit-for-bit");
            } else {
                check_cond(!p_ok1 && !p_ok2, "[FALLBACK] P1-7 E2 MXFP8 quant probe cleanly disabled");
            }
        }
    }

    // F. P1-5 & P1-6: Merged MXFP4 (glm53_ext) + Fused SwiGLU NaN propagation + Dedicated 64x16 grouped
    {
        const int E = 256, NFF = 128, NE = 8, K = 8;
        uint64_t rb = 0, es = 0;
        auto hw_merged = make_weights(q4::T_MXFP4, NE, 2 * NFF, E, rb, es);
        for (int tc : {2, 16}) {
            std::vector<float> hx((size_t) tc * E);
            for (float & v : hx) v = next_f32(-0.5f, 0.5f);
            std::vector<int32_t> hsel((size_t) tc * K);
            for (int t = 0; t < tc; ++t)
                for (int k = 0; k < K; ++k) hsel[(size_t) t * K + k] = (t * 3 + k) % NE;

            dev_arr dw(ops, dev, hw_merged.size()), dx(ops, dev, hx.size() * 4), dsel(ops, dev, hsel.size() * 4);
            dev_arr dy_ref(ops, dev, (size_t) tc * K * NFF * 4), dy_fast(ops, dev, (size_t) tc * K * NFF * 4);
            dw.put(l_ref, hw_merged.data()); dx.put(l_ref, hx.data()); dsel.put(l_ref, hsel.data());
            dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);

            q4_wdesc wg{};
            wg.data = (const uint8_t *) dw.ptr; wg.expert_stride = es; wg.row_bytes = rb;
            wg.n_in = E; wg.n_out = 2 * NFF; wg.type = q4::T_MXFP4; wg.scale = 1.0f;

            q4a_glm53 ag{};
            ag.op = q4_glm53_moe_gu_clamp; ag.T = tc; ag.n_expert = NE; ag.top_k = K; ag.clamp_limit = 7.0f;
            ag.x = (const float *) dx.ptr; ag.sel_idx = (int32_t *) dsel.ptr; ag.w_g = wg;

            ag.mode = 0; ag.out = (float *) dy_ref.ptr; ops->glm53_ext(l_ref, ag);
            q4g_sm120a_reset_dispatch_stats();
            ag.mode = 1; ag.out = (float *) dy_fast.ptr; ops->glm53_ext(l_fast, ag);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            if (tc > 8) {
                check_native_or_fallback(np.group_ok(tc * K), st[ST_MXFP4_SWIGLU_MERGED] > 0, sum_sm120a_gemm_stats(st),
                                         "P1-6 merged MXFP4 glm53_ext used sm120a swiglu_merged");
            }
            std::vector<float> vr((size_t) tc * K * NFF), vf((size_t) tc * K * NFF);
            dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "P1-6 merged MXFP4 T=%d", tc);
            check_case(lbl, vr, vf, 0.0, 0.0, 0.997, 0.06, 0.18);

            // P1-5: Inject NaN in token 1 of tc=16 -> pre-fill FINITE sentinel (1234.5f), fused SwiGLU MUST output NaN!
            if (tc == 16) {
                hx[(size_t) 1 * E + 5] = make_poison_nan();
                dx.put(l_ref, hx.data());
                dy_fast.fill_f32(l_fast, 1234.5f);
                ag.mode = 1; ag.out = (float *) dy_fast.ptr; ops->glm53_ext(l_fast, ag);
                dy_fast.get(l_fast, vf.data());
                bool tok1_nan = true;
                for (int k = 0; k < K; ++k)
                    for (int r = 0; r < NFF; ++r)
                        if (!std::isnan(vf[((size_t) 1 * K + k) * NFF + r])) tok1_nan = false;
                check_cond(tok1_nan, "P1-5 fused SwiGLU propagates NaN (finite sentinel, no clamp swallow)");
            }
        }

        // Also cover unfused MXFP4 SwiGLU (hy4_ext, T=16) inside N1 suite for sanitizer coverage
        {
            const int tc = 16;
            uint64_t rbg = 0, esg = 0;
            auto hwg = make_weights(q4::T_MXFP4, NE, NFF, E, rbg, esg);
            auto hwu = make_weights(q4::T_MXFP4, NE, NFF, E, rbg, esg);
            std::vector<float> hx((size_t) tc * E);
            for (float & v : hx) v = next_f32(-0.5f, 0.5f);
            std::vector<int32_t> hsel((size_t) tc * K);
            for (int t = 0; t < tc; ++t)
                for (int k = 0; k < K; ++k) hsel[(size_t) t * K + k] = (t * 5 + k) % NE;
            dev_arr dwg(ops, dev, hwg.size()), dwu(ops, dev, hwu.size()), dx(ops, dev, hx.size() * 4), dsel(ops, dev, hsel.size() * 4);
            dev_arr dy_ref(ops, dev, (size_t) tc * K * NFF * 4), dy_fast(ops, dev, (size_t) tc * K * NFF * 4);
            dwg.put(l_ref, hwg.data()); dwu.put(l_ref, hwu.data()); dx.put(l_ref, hx.data()); dsel.put(l_ref, hsel.data());
            dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);
            q4_wdesc wg{}; wg.data = (const uint8_t *) dwg.ptr; wg.expert_stride = esg; wg.row_bytes = rbg; wg.n_in = E; wg.n_out = NFF; wg.type = q4::T_MXFP4; wg.scale = 1.0f;
            q4_wdesc wu = wg; wu.data = (const uint8_t *) dwu.ptr;
            q4a_hy4 ah{};
            ah.op = q4_hy4_moe_gu_clamp; ah.T = tc; ah.n_expert = NE; ah.top_k = K; ah.clamp_limit = 7.0f;
            ah.x = (const float *) dx.ptr; ah.sel_idx = (int32_t *) dsel.ptr; ah.w_g = wg; ah.w_u = wu;
            ah.mode = 0; ah.out = (float *) dy_ref.ptr; ops->hy4_ext(l_ref, ah);
            q4g_sm120a_reset_dispatch_stats();
            ah.mode = 1; ah.out = (float *) dy_fast.ptr; ops->hy4_ext(l_fast, ah);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_native_or_fallback(np.group_ok(tc * K), st[ST_MXFP4_SWIGLU_UNFUSED] > 0, sum_sm120a_gemm_stats(st),
                                     "P1-6 unfused MXFP4 hy4_ext used sm120a swiglu_unfused");
            std::vector<float> vr((size_t) tc * K * NFF), vf((size_t) tc * K * NFF);
            dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
            check_case("P1-6 unfused MXFP4 T=16", vr, vf, 0.0, 0.0, 0.997, 0.06, 0.18);
        }
    }

    // G. P1-6 & P1-7: Boundary shapes (T in {15,16,17,63,65}, N_OUT in {63,65,127,129}, K in {64,320},
    //    grouped tile m in {8,9,15,16,17}) for MXFP4 & NVFP4!
    {
        struct bshape { int T; int N; int K; };
        const bshape dense_shapes[] = {
            {15, 63, 64},
            {16, 65, 64},
            {17, 127, 320},
            {63, 129, 64},
            {65, 129, 320},
        };
        for (uint32_t ty : {q4::T_MXFP4, q4::T_NVFP4}) {
            const char * tname = (ty == q4::T_MXFP4) ? "MXFP4" : "NVFP4";
            for (const auto & bs : dense_shapes) {
                uint64_t rb = 0, es = 0;
                auto hw = make_weights(ty, 1, bs.N, bs.K, rb, es);
                std::vector<float> hx((size_t) bs.T * bs.K);
                for (float & v : hx) v = next_f32(-0.5f, 0.5f);
                dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
                dev_arr dy_ref(ops, dev, (size_t) bs.T * bs.N * 4), dy_fast(ops, dev, (size_t) bs.T * bs.N * 4);
                dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
                dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_dense);

                q4a_mm a{};
                a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = bs.K; a.w.n_out = bs.N;
                a.w.type = ty; a.w.scale = 1.0f;
                a.x = (const float *) dx.ptr; a.ldx = bs.K; a.ldy = bs.N; a.T = bs.T;

                a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
                q4g_sm120a_reset_dispatch_stats();
                a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
                uint64_t st[13]{};
                q4g_sm120a_get_dispatch_stats(st);
                char dlbl[80];
                std::snprintf(dlbl, sizeof(dlbl), "P1-6/7 dense %s %dx%dx%d", tname, bs.T, bs.N, bs.K);
                if (bs.T < 16) {
                    check_cond(sum_sm120a_gemm_stats(st) == 0, dlbl);
                } else {
                    const int idx = (bs.T <= 16)
                        ? ((ty == q4::T_MXFP4) ? ST_MXFP4_DENSE_64X16 : ST_NVFP4_DENSE_64X16)
                        : ((ty == q4::T_MXFP4) ? ST_MXFP4_DENSE_128X64 : ST_NVFP4_DENSE_128X64);
                    check_native_or_fallback(np.dense_ok(bs.T), st[idx] == 1, sum_sm120a_gemm_stats(st), dlbl);
                }
                std::vector<float> vr((size_t) bs.T * bs.N), vf((size_t) bs.T * bs.N);
                dy_ref.get(l_ref, vr.data()); dy_fast.get(l_dense, vf.data());
                check_case(dlbl, vr, vf, 0.0, 0.0, 0.997, 0.06, 0.18);
            }

            // Grouped boundary shapes: (m=8,8 T=16 64x16 K=64 N=65) and (m=8,9 T=17 128x64 K=320 N=129)
            struct gshape { int m0; int m1; int N; int K; };
            const gshape grp_shapes[] = {{8, 8, 65, 64}, {8, 9, 129, 320}};
            for (const auto & gs : grp_shapes) {
                const int tc = gs.m0 + gs.m1, NE = 4;
                uint64_t rb = 0, es = 0;
                auto hw = make_weights(ty, NE, gs.N, gs.K, rb, es);
                std::vector<float> hx((size_t) tc * gs.K);
                for (float & v : hx) v = next_f32(-0.5f, 0.5f);
                std::vector<int32_t> hcols(tc);
                for (int i = 0; i < tc; ++i) hcols[i] = i;
                std::vector<int32_t> htiles = {0, 0, gs.m0, 1, gs.m0, gs.m1};

                dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
                dev_arr dcols(ops, dev, hcols.size() * 4), dtiles(ops, dev, htiles.size() * 4);
                dev_arr dy_ref(ops, dev, (size_t) tc * gs.N * 4), dy_fast(ops, dev, (size_t) tc * gs.N * 4);
                dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
                dcols.put(l_ref, hcols.data()); dtiles.put(l_ref, htiles.data());
                dy_ref.poison_f32(l_ref); dy_fast.poison_f32(l_fast);

                q4a_mm a{};
                a.w.data = (const uint8_t *) dw.ptr; a.w.expert_stride = es; a.w.row_bytes = rb;
                a.w.n_in = gs.K; a.w.n_out = gs.N; a.w.type = ty; a.w.scale = 1.0f;
                a.x = (const float *) dx.ptr; a.ldx = gs.K; a.ldy = gs.N; a.T = tc;
                a.cols = (const int32_t *) dcols.ptr; a.tiles = (const int32_t *) dtiles.ptr; a.n_tiles = 2;
                a.max_experts = NE;

                a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
                q4g_sm120a_reset_dispatch_stats();
                a.y = (float *) dy_fast.ptr; ops->mm(l_fast, a);
                uint64_t st[13]{};
                q4g_sm120a_get_dispatch_stats(st);
                const int idx = (tc <= 16)
                    ? ((ty == q4::T_MXFP4) ? ST_MXFP4_GROUP_64X16 : ST_NVFP4_GROUP_64X16)
                    : ((ty == q4::T_MXFP4) ? ST_MXFP4_GROUP_128X64 : ST_NVFP4_GROUP_128X64);
                char glbl[80];
                std::snprintf(glbl, sizeof(glbl), "P1-6/7 grp %s m=%d,%d N=%d K=%d", tname, gs.m0, gs.m1, gs.N, gs.K);
                check_native_or_fallback(np.group_ok(tc), st[idx] == 1, sum_sm120a_gemm_stats(st), glbl);
                std::vector<float> vr((size_t) tc * gs.N), vf((size_t) tc * gs.N);
                dy_ref.get(l_ref, vr.data()); dy_fast.get(l_fast, vf.data());
                check_case(glbl, vr, vf, 0.0, 0.0, 0.997, 0.06, 0.18);
            }
        }
    }

    // H. P1-1, P1-2, P1-3: Per-path dispatch control (NO_SM120A=1 across ALL paths incl. H7 MXFP4,
    //    q4fast_gdn/class-0/verify_window exclusions, TC_MIN_T & PFTC_MIN_T, GEMMTC=0 on mm/grouped/hy4,
    //    and P1-3 mixed dense batch preflight validation).
    {
        const int tc = 32, E = 256, N_OUT = 128, NE = 4, K_g = 4, T_g = 16;  // T_g * K_g == 64 grouped slots
        uint64_t rb = 0, es = 0, rbm = 0, esm = 0, rbq = 0, esq = 0;
        auto hw  = make_weights(q4::T_NVFP4, 1, N_OUT, E, rb, es);
        auto hwm = make_weights(q4::T_MXFP4, NE, N_OUT, E, rbm, esm);
        auto hwq = make_weights(q4::T_Q8_0,  1, N_OUT, E, rbq, esq);
        // hy4 dense_nvfp4 weight layout (nibbles + fp16 scales)
        const int nb32 = E / 32;
        const size_t hy4_nib = (size_t) N_OUT * (E / 2);
        const size_t hy4_sc  = (size_t) N_OUT * nb32 * sizeof(uint16_t);
        std::vector<uint8_t> hwhy4(hy4_nib + hy4_sc, 0u);
        for (size_t i = 0; i < hy4_nib; ++i) hwhy4[i] = (uint8_t) (next_u32() & 0xffu);
        uint16_t * hds = reinterpret_cast<uint16_t *>(hwhy4.data() + hy4_nib);
        for (int i = 0; i < N_OUT * nb32; ++i) hds[i] = f32_to_f16(0.15f + 0.02f * (float) (i & 7));

        std::vector<float> hx((size_t) tc * E), hx_g((size_t) T_g * K_g * E);
        for (float & v : hx)   v = next_f32(-0.5f, 0.5f);
        for (float & v : hx_g) v = next_f32(-0.5f, 0.5f);
        std::vector<int32_t> hcols(T_g * K_g), htiles;
        for (int i = 0; i < T_g * K_g; ++i) hcols[i] = i;
        for (int e = 0; e < NE; ++e) { htiles.push_back(e); htiles.push_back(e * 16); htiles.push_back(16); }
        std::vector<int32_t> hsel((size_t) T_g * K_g);
        for (int i = 0; i < T_g * K_g; ++i) hsel[i] = i % NE;

        dev_arr dw(ops, dev, hw.size()), dwm(ops, dev, hwm.size()), dwq(ops, dev, hwq.size());
        dev_arr dwhy4(ops, dev, hwhy4.size());
        dev_arr dx(ops, dev, hx.size() * 4), dx_g(ops, dev, hx_g.size() * 4);
        dev_arr dxq(ops, dev, 2u * (size_t) tc * (E + nb32 * sizeof(float)));
        dev_arr dcols(ops, dev, hcols.size() * 4), dtiles(ops, dev, htiles.size() * 4), dsel(ops, dev, hsel.size() * 4);
        dev_arr dy_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_fast(ops, dev, (size_t) tc * N_OUT * 4);
        dev_arr dy_m1(ops, dev, (size_t) tc * N_OUT * 4);
        dev_arr dy_g_ref(ops, dev, (size_t) T_g * K_g * N_OUT * 4), dy_g_fast(ops, dev, (size_t) T_g * K_g * N_OUT * 4);
        dev_arr dy_hy4_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_hy4_fast(ops, dev, (size_t) tc * N_OUT * 4);
        dev_arr dy_h7_ref(ops, dev, (size_t) tc * N_OUT * 4), dy_h7_fast(ops, dev, (size_t) tc * N_OUT * 4);
        dw.put(l_ref, hw.data()); dwm.put(l_ref, hwm.data()); dwq.put(l_ref, hwq.data());
        dwhy4.put(l_ref, hwhy4.data());
        dx.put(l_ref, hx.data()); dx_g.put(l_ref, hx_g.data());
        dcols.put(l_ref, hcols.data()); dtiles.put(l_ref, htiles.data()); dsel.put(l_ref, hsel.data());

        q4a_hy4 qa{}; qa.op = q4_hy4_quant_x_q8; qa.T = tc; qa.E = E;
        qa.x = (const float *) dx.ptr; qa.out = (float *) dxq.ptr;
        ops->hy4_ext(l_ref, qa);

        q4a_mm a{};
        a.w.data = (const uint8_t *) dw.ptr; a.w.row_bytes = rb; a.w.n_in = E; a.w.n_out = N_OUT;
        a.w.type = q4::T_NVFP4; a.w.scale = 1.0f;
        a.x = (const float *) dx.ptr; a.ldx = E; a.ldy = N_OUT; a.T = tc;

        q4a_mm ag{};
        ag.w.data = (const uint8_t *) dwm.ptr; ag.w.expert_stride = esm; ag.w.row_bytes = rbm;
        ag.w.n_in = E; ag.w.n_out = N_OUT; ag.w.type = q4::T_MXFP4; ag.w.scale = 1.0f;
        ag.x = (const float *) dx_g.ptr; ag.ldx = E; ag.ldy = N_OUT; ag.T = T_g * K_g;
        ag.cols = (const int32_t *) dcols.ptr; ag.tiles = (const int32_t *) dtiles.ptr; ag.n_tiles = NE;
        ag.max_experts = NE;

        q4a_hy4 ah_nv{};
        ah_nv.op = q4_hy4_nvfp4_mm; ah_nv.T = tc; ah_nv.E = E; ah_nv.slot = 1; ah_nv.mode = 1;
        ah_nv.x = (const float *) dxq.ptr;
        ah_nv.w_g.data = (const uint8_t *) dwhy4.ptr; ah_nv.w_g.n_in = E; ah_nv.w_g.n_out = N_OUT;
        ah_nv.w_g.type = q4::T_NVFP4;

        q4a_hy4 ah_h7{};
        ah_h7.op = q4_hy4_mxfp4_prefill; ah_h7.T = tc; ah_h7.E = N_OUT; ah_h7.KL = E; ah_h7.mode = 1;
        ah_h7.raw_u8 = (const uint8_t *) dwm.ptr; ah_h7.x = (const float *) dx.ptr; ah_h7.out = (float *) dy_h7_fast.ptr;

        a.y = (float *) dy_ref.ptr; ops->mm(l_ref, a);
        ag.y = (float *) dy_g_ref.ptr; ops->mm(l_ref, ag);
        ah_nv.mode = 0; ah_nv.out = (float *) dy_hy4_ref.ptr; ops->hy4_ext(l_ref, ah_nv);
        ah_nv.mode = 1;
        ah_h7.mode = 0; ah_h7.out = (float *) dy_h7_ref.ptr; ops->hy4_ext(l_ref, ah_h7);
        ah_h7.mode = 1; ah_h7.out = (float *) dy_h7_fast.ptr;
        std::vector<float> vr((size_t) tc * N_OUT), vf((size_t) tc * N_OUT);
        std::vector<float> vgr((size_t) T_g * K_g * N_OUT), vgf((size_t) T_g * K_g * N_OUT);
        std::vector<float> vhr((size_t) tc * N_OUT), vhf((size_t) tc * N_OUT);
        std::vector<float> vh7r((size_t) tc * N_OUT), vh7f((size_t) tc * N_OUT);
        dy_ref.get(l_ref, vr.data()); dy_g_ref.get(l_ref, vgr.data());
        dy_hy4_ref.get(l_ref, vhr.data()); dy_h7_ref.get(l_ref, vh7r.data());

        // Baseline proof when native_active: confirm sm120a actually fires BEFORE overrides!
        if (native_active) {
            q4g_sm120a_reset_dispatch_stats();
            dy_h7_fast.poison_f32(l_dense);
            a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
            ag.y = (float *) dy_g_fast.ptr; ops->mm(l_fast, ag);
            ah_nv.out = (float *) dy_hy4_fast.ptr; ops->hy4_ext(l_dense, ah_nv);
            ops->hy4_ext(l_dense, ah_h7);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_cond(st[ST_NVFP4_DENSE_128X64] == 1 && st[ST_MXFP4_GROUP_128X64] == 1 &&
                       st[ST_HY4_NVFP4_DENSE] == 1 && st[ST_MXFP4_DENSE_128X64] == 1,
                       "[NATIVE] H0 baseline confirms all 4 native sm120a routes active before overrides");
            dy_h7_fast.get(l_dense, vh7f.data());
            check_case("H0 native H7 mxfp4_prefill output", vh7r, vh7f, 0.0, 0.0, 0.997, 0.06, 0.18);
        }

        // H1. P1-1: MAYA_Q4_NO_SM120A=1 disables sm120a across mm, mm_multi, grouped mm, hy4_nvfp4_mm, AND H7 MXFP4!
        {
            env_guard g("MAYA_Q4_NO_SM120A", "1");
            q4g_sm120a_reset_dispatch_stats();
            dy_fast.poison_f32(l_dense); dy_g_fast.poison_f32(l_fast);
            dy_hy4_fast.poison_f32(l_dense); dy_h7_fast.poison_f32(l_dense);
            a.y = (float *) dy_fast.ptr; ops->mm(l_dense, a);
            q4a_mm pair[2] = {a, a};
            pair[0].y = (float *) dy_fast.ptr; pair[1].y = (float *) dy_m1.ptr;
            q4_dev_mm_multi(*ops, l_dense, pair, 2);
            ag.y = (float *) dy_g_fast.ptr; ops->mm(l_fast, ag);
            ah_nv.out = (float *) dy_hy4_fast.ptr; ops->hy4_ext(l_dense, ah_nv);
            ops->hy4_ext(l_dense, ah_h7);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_cond(sum_sm120a_gemm_stats(st) == 0 && st[ST_QUANT_MXFP8] == 0 && st[ST_QUANT_NVFP4] == 0,
                       "P1-1 MAYA_Q4_NO_SM120A=1 blocks sm120a across mm/mm_multi/grouped/hy4_nvfp4/h7_mxfp4");
            dy_m1.get(l_dense, vf.data());
            check_case("P1-1 NO_SM120A=1 fallback NVFP4", vr, vf, 0.0, 0.0, 0.9999, 0.01, 0.05);
            dy_g_fast.get(l_fast, vgf.data());
            check_case("P1-1 NO_SM120A=1 fallback grp MXFP4", vgr, vgf, 0.0, 0.0, 0.9999, 0.01, 0.05);
            dy_hy4_fast.get(l_dense, vhf.data());
            check_case("P1-1 NO_SM120A=1 fallback hy4_nvfp4", vhr, vhf, 0.0, 0.0, 0.999, 0.025, 0.08);
            dy_h7_fast.get(l_dense, vh7f.data());
            check_case("P1-6 NO_SM120A=1 fallback H7 mxfp4", vh7r, vh7f, 0.0, 0.0, 0.99999, 1e-4, 1e-3);
        }

        // H2. P1-2: FP22 class exclusions (q4fast_gdn !k2, class-0, router) across dense, grouped, H7, glm53
        //     AND verify_window=1 across ALL paths including extension entries!
        {
            const uint32_t fp22_cls[3] = {q4fast_gdn, 0u, q4fast_router};
            const bool     fp22_k2[3]  = {false, true, true};
            const char *   fp22_nm[3]  = {"q4fast_gdn (!k2)", "fast_cls==0", "q4fast_router"};
            for (int ccase = 0; ccase < 3; ++ccase) {
                const q4_launch l_fp22 = mk_launch(dev, true, fp22_cls[ccase], fp22_k2[ccase]);
                q4g_sm120a_reset_dispatch_stats();
                dy_fast.poison_f32(l_fp22); dy_g_fast.poison_f32(l_fp22);
                dy_hy4_fast.poison_f32(l_fp22); dy_h7_fast.poison_f32(l_fp22);
                a.y = (float *) dy_fast.ptr; ops->mm(l_fp22, a);
                q4a_mm pair[2] = {a, a};
                pair[0].y = (float *) dy_fast.ptr; pair[1].y = (float *) dy_m1.ptr;
                q4_dev_mm_multi(*ops, l_fp22, pair, 2);
                ag.y = (float *) dy_g_fast.ptr; ops->mm(l_fp22, ag);
                ah_nv.out = (float *) dy_hy4_fast.ptr; ops->hy4_ext(l_fp22, ah_nv);
                ops->hy4_ext(l_fp22, ah_h7);
                q4a_glm53 g53{};
                g53.op = q4_glm53_moe_proj; g53.T = T_g; g53.n_expert = NE; g53.top_k = K_g; g53.mode = 1;
                g53.x = (const float *) dx.ptr; g53.sel_idx = (int32_t *) dsel.ptr;
                g53.w_g = ag.w; g53.out = (float *) dy_g_fast.ptr;
                ops->glm53_ext(l_fp22, g53);
                uint64_t st[13]{};
                q4g_sm120a_get_dispatch_stats(st);
                char clbl[128];
                std::snprintf(clbl, sizeof(clbl), "P1-2 %s blocks sm120a on dense/multi/grouped/hy4/h7/glm53", fp22_nm[ccase]);
                check_cond(sum_sm120a_gemm_stats(st) == 0 && st[ST_QUANT_MXFP8] == 0 && st[ST_QUANT_NVFP4] == 0, clbl);
                dy_fast.get(l_fp22, vf.data());
                std::snprintf(clbl, sizeof(clbl), "P1-2 %s FP22 NVFP4", fp22_nm[ccase]);
                check_case(clbl, vr, vf, 0.0, 0.0, 0.99999, 0.002, 0.01);
                dy_h7_fast.get(l_fp22, vh7f.data());
                std::snprintf(clbl, sizeof(clbl), "P1-2 %s H7 mxfp4 fallback", fp22_nm[ccase]);
                check_case(clbl, vh7r, vh7f, 0.0, 0.0, 0.99999, 1e-4, 1e-3);
            }

            // verify_window=1 must exclude sm120a AND moe_pf_* across dense/multi/grouped/hy4/h7/glm53/ds4/nc/ik2!
            const q4_launch l_vw_d = mk_launch(dev, true, q4fast_attn, true, true);
            const q4_launch l_vw_e = mk_launch(dev, true, q4fast_experts, true, true);
            q4g_sm120a_reset_dispatch_stats();
            dy_fast.poison_f32(l_vw_d); dy_g_fast.poison_f32(l_vw_e);
            dy_hy4_fast.poison_f32(l_vw_d); dy_h7_fast.poison_f32(l_vw_d);
            a.y = (float *) dy_fast.ptr; ops->mm(l_vw_d, a);
            q4a_mm pair[2] = {a, a};
            pair[0].y = (float *) dy_fast.ptr; pair[1].y = (float *) dy_m1.ptr;
            q4_dev_mm_multi(*ops, l_vw_d, pair, 2);
            ag.y = (float *) dy_g_fast.ptr; ops->mm(l_vw_e, ag);
            ah_nv.out = (float *) dy_hy4_fast.ptr; ops->hy4_ext(l_vw_d, ah_nv);
            ops->hy4_ext(l_vw_d, ah_h7);
            q4a_glm53 g53{};
            g53.op = q4_glm53_moe_proj; g53.T = T_g; g53.n_expert = NE; g53.top_k = K_g; g53.mode = 1;
            g53.x = (const float *) dx.ptr; g53.sel_idx = (int32_t *) dsel.ptr;
            g53.w_g = ag.w; g53.out = (float *) dy_g_fast.ptr;
            ops->glm53_ext(l_vw_e, g53);
            q4a_nc nc_vw{};
            nc_vw.op = q4_nc_moe_w1_sqrelu; nc_vw.T = T_g; nc_vw.n_expert = NE; nc_vw.top_k = K_g;
            nc_vw.clamp_scale = 7.0f; nc_vw.mode = 1;
            nc_vw.x = (const float *) dx.ptr; nc_vw.sel_idx = (int32_t *) dsel.ptr;
            nc_vw.w_d = ag.w; nc_vw.out = (float *) dy_g_fast.ptr;
            ops->nc_ext(l_vw_e, nc_vw);
            q4a_ds4 ds4_vw{};
            ds4_vw.op = q4_ds4_moe_gu_clamp; ds4_vw.T = T_g; ds4_vw.n_expert = NE; ds4_vw.top_k = K_g;
            ds4_vw.swiglu_lim = 7.0f; ds4_vw.mode = 1;
            ds4_vw.x = (const float *) dx.ptr; ds4_vw.sel_in = (int32_t *) dsel.ptr;
            ds4_vw.w_g = ag.w; ds4_vw.w_u = ag.w; ds4_vw.out = (float *) dy_g_fast.ptr;
            ops->ds4_ext(l_vw_e, ds4_vw);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_cond(sum_sm120a_gemm_stats(st) == 0 && st[ST_QUANT_MXFP8] == 0 && st[ST_QUANT_NVFP4] == 0,
                       "P1-2 verify_window=1 blocks sm120a across dense/multi/grouped/hy4/h7/glm53/nc/ds4");
            dy_m1.get(l_vw_d, vf.data());
            check_case("P1-2 verify_window=1 dense NVFP4", vr, vf, 0.0, 0.0, 0.9999, 0.01, 0.05);
            dy_h7_fast.get(l_vw_d, vh7f.data());
            check_case("P1-2 verify_window=1 H7 mxfp4 fallback", vh7r, vh7f, 0.0, 0.0, 0.99999, 1e-4, 1e-3);
        }

        // H3. P1-2: MAYA_Q4_GPU_TC_MIN_T=64 blocks dense T=32 (incl. H7!) AND PFTC_MIN_T=128 blocks grouped T=64!
        {
            env_guard g1("MAYA_Q4_GPU_TC_MIN_T", "64");
            env_guard g2("MAYA_Q4_GPU_PFTC_MIN_T", "128");
            q4::gpu_backend_options opt2{};
            opt2.devices = {0};
            auto ops2 = q4::make_gpu_dev_ops(opt2);
            dev_arr dw2(ops2.get(), 0, hw.size()), dx2(ops2.get(), 0, hx.size() * 4), dy2(ops2.get(), 0, (size_t) tc * N_OUT * 4);
            dev_arr dwm2(ops2.get(), 0, hwm.size()), dxg2(ops2.get(), 0, hx_g.size() * 4);
            dev_arr dc2(ops2.get(), 0, hcols.size() * 4), dt2(ops2.get(), 0, htiles.size() * 4);
            dev_arr dyg2(ops2.get(), 0, (size_t) T_g * K_g * N_OUT * 4);
            dev_arr dyh7_2(ops2.get(), 0, (size_t) tc * N_OUT * 4);
            dw2.put(l_dense, hw.data()); dx2.put(l_dense, hx.data()); dy2.poison_f32(l_dense);
            dwm2.put(l_fast, hwm.data()); dxg2.put(l_fast, hx_g.data());
            dc2.put(l_fast, hcols.data()); dt2.put(l_fast, htiles.data()); dyg2.poison_f32(l_fast);
            dyh7_2.poison_f32(l_dense);
            q4a_mm a2 = a;
            a2.w.data = (const uint8_t *) dw2.ptr; a2.x = (const float *) dx2.ptr; a2.y = (float *) dy2.ptr;
            q4a_mm ag2 = ag;
            ag2.w.data = (const uint8_t *) dwm2.ptr; ag2.x = (const float *) dxg2.ptr;
            ag2.cols = (const int32_t *) dc2.ptr; ag2.tiles = (const int32_t *) dt2.ptr; ag2.y = (float *) dyg2.ptr;
            q4a_hy4 ah7_2 = ah_h7;
            ah7_2.raw_u8 = (const uint8_t *) dwm2.ptr; ah7_2.x = (const float *) dx2.ptr; ah7_2.out = (float *) dyh7_2.ptr;
            q4g_sm120a_reset_dispatch_stats();
            ops2->mm(l_dense, a2);
            ops2->mm(l_fast, ag2);
            ops2->hy4_ext(l_dense, ah7_2);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_cond(sum_sm120a_gemm_stats(st) == 0,
                       "P1-2 TC_MIN_T=64 & PFTC_MIN_T=128 block dense/H7 T=32 & grouped T=64");
            dy2.get(l_dense, vf.data());
            check_case("P1-2 TC_MIN_T=64 fallback T=32", vr, vf, 0.0, 0.0, 0.9999, 0.01, 0.05);
            dyg2.get(l_fast, vgf.data());
            check_case("P1-2 PFTC_MIN_T=128 fallback T=64", vgr, vgf, 0.0, 0.0, 0.9999, 0.01, 0.05);
            dyh7_2.get(l_dense, vh7f.data());
            check_case("P1-2 TC_MIN_T=64 H7 mxfp4 fallback", vh7r, vh7f, 0.0, 0.0, 0.99999, 1e-4, 1e-3);
        }

        // H4. P1-2: MAYA_Q4_GPU_GEMMTC=0 blocks sm120a on mm, grouped mm, hy4_nvfp4_mm, AND H7 mxfp4!
        {
            env_guard g("MAYA_Q4_GPU_GEMMTC", "0");
            q4::gpu_backend_options opt2{};
            opt2.devices = {0};
            auto ops2 = q4::make_gpu_dev_ops(opt2);
            dev_arr dw2(ops2.get(), 0, hw.size()), dx2(ops2.get(), 0, hx.size() * 4), dy2(ops2.get(), 0, (size_t) tc * N_OUT * 4);
            dev_arr dwm2(ops2.get(), 0, hwm.size()), dxg2(ops2.get(), 0, hx_g.size() * 4);
            dev_arr dc2(ops2.get(), 0, hcols.size() * 4), dt2(ops2.get(), 0, htiles.size() * 4);
            dev_arr dyg2(ops2.get(), 0, (size_t) T_g * K_g * N_OUT * 4);
            dev_arr dwh2(ops2.get(), 0, hwhy4.size()), dxq2(ops2.get(), 0, 2u * (size_t) tc * (E + nb32 * sizeof(float)));
            dev_arr dyh2(ops2.get(), 0, (size_t) tc * N_OUT * 4);
            dev_arr dyh7_2(ops2.get(), 0, (size_t) tc * N_OUT * 4);
            dw2.put(l_dense, hw.data()); dx2.put(l_dense, hx.data()); dy2.poison_f32(l_dense);
            dwm2.put(l_fast, hwm.data()); dxg2.put(l_fast, hx_g.data());
            dc2.put(l_fast, hcols.data()); dt2.put(l_fast, htiles.data()); dyg2.poison_f32(l_fast);
            dwh2.put(l_dense, hwhy4.data()); dyh2.poison_f32(l_dense); dyh7_2.poison_f32(l_dense);
            q4a_hy4 qa2 = qa; qa2.x = (const float *) dx2.ptr; qa2.out = (float *) dxq2.ptr;
            ops2->hy4_ext(l_dense, qa2);
            q4a_mm a2 = a; a2.w.data = (const uint8_t *) dw2.ptr; a2.x = (const float *) dx2.ptr; a2.y = (float *) dy2.ptr;
            q4a_mm ag2 = ag; ag2.w.data = (const uint8_t *) dwm2.ptr; ag2.x = (const float *) dxg2.ptr;
            ag2.cols = (const int32_t *) dc2.ptr; ag2.tiles = (const int32_t *) dt2.ptr; ag2.y = (float *) dyg2.ptr;
            q4a_hy4 ah2 = ah_nv; ah2.x = (const float *) dxq2.ptr; ah2.w_g.data = (const uint8_t *) dwh2.ptr;
            ah2.out = (float *) dyh2.ptr;
            q4a_hy4 ah7_2 = ah_h7;
            ah7_2.raw_u8 = (const uint8_t *) dwm2.ptr; ah7_2.x = (const float *) dx2.ptr; ah7_2.out = (float *) dyh7_2.ptr;
            q4g_sm120a_reset_dispatch_stats();
            ops2->mm(l_dense, a2);
            ops2->mm(l_fast, ag2);
            ops2->hy4_ext(l_dense, ah2);
            ops2->hy4_ext(l_dense, ah7_2);
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_cond(sum_sm120a_gemm_stats(st) == 0,
                       "P1-2 MAYA_Q4_GPU_GEMMTC=0 blocks sm120a on mm, grouped mm, hy4_nvfp4_mm, and H7 mxfp4");
            dyh2.get(l_dense, vhf.data());
            check_case("P1-2 GEMMTC=0 fallback hy4_nvfp4", vhr, vhf, 0.0, 0.0, 0.999, 0.025, 0.08);
            dyh7_2.get(l_dense, vh7f.data());
            check_case("P1-2 GEMMTC=0 H7 mxfp4 fallback", vh7r, vh7f, 0.0, 0.0, 0.99999, 1e-4, 1e-3);
        }

        // H5. P1-3: Contract validation independent of native vs generic dispatch + mixed dense batch preflight!
        {
            // Single mm bad row_bytes throws on BOTH native AND generic T=32 (NO_SM120A=1)!
            for (int gen = 0; gen < 2; ++gen) {
                std::unique_ptr<env_guard> eg;
                if (gen == 1) eg = std::make_unique<env_guard>("MAYA_Q4_NO_SM120A", "1");
                bool threw_rb = false;
                try {
                    q4a_mm bad = a;
                    bad.w.row_bytes = rb + 1;
                    bad.y           = (float *) dy_fast.ptr;
                    ops->mm(l_dense, bad);
                } catch (const q4::error &) {
                    threw_rb = true;
                }
                check_cond(threw_rb, gen == 0 ? "P1-3 bad row_bytes throws on default path"
                                              : "P1-3 bad row_bytes throws on generic T=32 (NO_SM120A=1)");
            }

            // Mixed dense mm_multi preflight: proj1 invalid (bad row_bytes OR negative n_out) MUST throw BEFORE proj0 runs!
            q4a_mm aq_d = a;
            aq_d.w.data = (const uint8_t *) dwq.ptr; aq_d.w.row_bytes = rbq; aq_d.w.type = q4::T_Q8_0;
            const float sentinel = 4321.25f;
            for (int mcase = 0; mcase < 4; ++mcase) {
                dy_fast.fill_f32(l_dense, sentinel);
                dy_m1.fill_f32(l_dense, sentinel);
                q4a_mm pair[2] = {aq_d, a};
                pair[0].y = (float *) dy_fast.ptr;
                pair[1].y = (float *) dy_m1.ptr;
                if (mcase == 0) {
                    pair[1].w.row_bytes = rb + 1;    // mixed Q8_0 valid + NVFP4 bad row_bytes
                } else if (mcase == 1) {
                    pair[0] = a; pair[1] = aq_d;
                    pair[0].y = (float *) dy_fast.ptr; pair[1].y = (float *) dy_m1.ptr;
                    pair[1].w.row_bytes = rbq + 1;   // mixed NVFP4 valid + Q8_0 bad row_bytes
                } else if (mcase == 2) {
                    pair[1].w.n_out = -16;           // negative width on proj1
                } else {
                    pair[0].w.n_out = 0;             // zero-width proj0 + negative-width proj1
                    pair[1].w.n_out = -16;
                }
                bool threw = false;
                try {
                    q4_dev_mm_multi(*ops, l_dense, pair, 2);
                } catch (const q4::error &) {
                    threw = true;
                }
                dy_fast.get(l_dense, vf.data());
                bool p0_untouched = true;
                for (float v : vf) {
                    if (f32_bits(v) != f32_bits(sentinel)) { p0_untouched = false; break; }
                }
                char mlbl[96];
                std::snprintf(mlbl, sizeof(mlbl), "P1-3 mixed mm_multi case %d throws before launching proj0", mcase);
                check_cond(threw && p0_untouched, mlbl);
            }

            // P1-3 non-TC mm_multi(T=4, below tc_min_t on ALL GPUs): bad proj1 MUST still throw before proj0 runs!
            for (int ntc = 0; ntc < 2; ++ntc) {
                dy_fast.fill_f32(l_dense, sentinel);
                dy_m1.fill_f32(l_dense, sentinel);
                q4a_mm pair4[2] = {aq_d, a};
                pair4[0].T = 4; pair4[1].T = 4;
                pair4[0].y = (float *) dy_fast.ptr;
                pair4[1].y = (float *) dy_m1.ptr;
                if (ntc == 0) pair4[1].w.row_bytes = rb + 1;
                else          pair4[1].w.n_out     = -16;
                bool threw = false;
                try {
                    q4_dev_mm_multi(*ops, l_dense, pair4, 2);
                } catch (const q4::error &) {
                    threw = true;
                }
                dy_fast.get(l_dense, vf.data());
                bool p0_untouched = true;
                for (int i = 0; i < 4 * N_OUT; ++i) {
                    if (f32_bits(vf[i]) != f32_bits(sentinel)) { p0_untouched = false; break; }
                }
                check_cond(threw && p0_untouched,
                           ntc == 0 ? "P1-3 non-TC mm_multi(T=4) bad row_bytes throws before proj0"
                                    : "P1-3 non-TC mm_multi(T=4) negative n_out throws before proj0");
            }

            // Zero-width proj1 (n_out == 0) is a clean no-op while proj0 runs normally!
            {
                dy_fast.poison_f32(l_dense);
                dy_m1.fill_f32(l_dense, sentinel);
                q4a_mm pair[2] = {a, a};
                pair[0].y = (float *) dy_fast.ptr;
                pair[1].y = (float *) dy_m1.ptr;
                pair[1].w.n_out = 0;
                q4_dev_mm_multi(*ops, l_dense, pair, 2);
                dy_fast.get(l_dense, vf.data());
                check_case("P1-3 mm_multi zero-width proj1 skips cleanly", vr, vf, 0.0, 0.0, 0.998, 0.05, 0.15);
                std::vector<float> vm1((size_t) tc * N_OUT);
                dy_m1.get(l_dense, vm1.data());
                bool p1_untouched = true;
                for (float v : vm1) if (f32_bits(v) != f32_bits(sentinel)) { p1_untouched = false; break; }
                check_cond(p1_untouched, "P1-3 mm_multi zero-width proj1 leaves out1 untouched");
            }

            // hy4_nvfp4_mm invalid proj1/proj2 args throw q4::error
            for (int hcase = 0; hcase < 2; ++hcase) {
                bool threw_hy4 = false;
                try {
                    q4a_hy4 bad_h = ah_nv;
                    bad_h.out = (float *) dy_fast.ptr;
                    if (hcase == 0) {
                        bad_h.slot = 2; bad_h.out2 = nullptr;
                    } else {
                        bad_h.slot = 3; bad_h.w_u = ah_nv.w_g; bad_h.out2 = (float *) dy_m1.ptr;
                        bad_h.x2 = (const float *) dwhy4.ptr; bad_h.H = N_OUT; bad_h.state = nullptr;
                    }
                    ops->hy4_ext(l_dense, bad_h);
                } catch (const q4::error &) {
                    threw_hy4 = true;
                }
                check_cond(threw_hy4, hcase == 0 ? "P1-3 hy4_nvfp4_mm slot=2 null out2 throws q4::error"
                                                 : "P1-3 hy4_nvfp4_mm slot=3 null state throws q4::error");
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    bool n1_only        = false;
    bool require_native = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n1-only") == 0) n1_only = true;
        else if (std::strcmp(argv[i], "--require-native") == 0) require_native = true;
    }
    q4::gpu_backend_options opt{};
    opt.devices = {0};
    std::unique_ptr<q4_dev_ops> ops_u;
    try {
        ops_u = q4::make_gpu_dev_ops(opt);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "H39b: skipped (%s)\n", e.what());
        return 77;
    }
    q4_dev_ops * ops = ops_u.get();
    if (!ops || ops->n_devices() < 1) {
        std::fprintf(stderr, "H39b: no cuda devices\n");
        return 77;
    }
    const int dev = 0;
    const q4_dev_info info = ops->info(dev);
    ops->reserve_fast(dev, 1u << 22);
    const bool has_sm120a = q4g_sm120a_runtime_ready(info.cc / 10, info.cc % 10);
    const native_env_policy np_main = native_env_policy::detect(has_sm120a);
    std::printf("H39b Grouped/Bucketed T=512 MoE Prefill Test on dev %d: %s (cc=%d, sm120a=%d, native_policy=%d)\n",
                dev, info.name.c_str(), info.cc, has_sm120a ? 1 : 0, np_main.full_native ? 1 : 0);
    if (require_native && !np_main.full_native) {
        std::fprintf(stderr, "FAIL: --require-native requested but native sm_120a unavailable (%s)\n",
                     np_main.reason.c_str());
        return 1;
    }

    if (n1_only) {
        run_sm120a_boundary_suite(ops, dev, has_sm120a, require_native);
        if (g_fail != 0) {
            std::fprintf(stderr, "FAIL: %d N1 test case(s) failed\n", g_fail);
            return 1;
        }
        std::printf("PASS: all N1 sm_120a tests passed\n");
        return 0;
    }

    const q4_launch l_ref  = mk_launch(dev, false);
    const q4_launch l_fast = mk_launch(dev, true);
    const int T = 512;
    const int NE = 64;
    const int K = 8;

    // Shared routing table & weights
    std::vector<int32_t> h_sel((size_t) T * K);
    std::vector<float>   h_wts((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int k = 0; k < K; ++k) {
            h_sel[(size_t) t * K + k] = (int32_t) ((t * 7 + k * 11) % NE);
            h_wts[(size_t) t * K + k] = 0.1f + 0.02f * (float) k;
            s += h_wts[(size_t) t * K + k];
        }
        for (int k = 0; k < K; ++k) h_wts[(size_t) t * K + k] /= s;
    }
    dev_arr d_sel(ops, dev, h_sel.size() * sizeof(int32_t));
    dev_arr d_wts(ops, dev, h_wts.size() * sizeof(float));
    d_sel.put(l_ref, h_sel.data());
    d_wts.put(l_ref, h_wts.data());

    // 1. nemochonk (nc) w1_sqrelu + w2_accum (MXFP4 + IQ3_S) using separate poisoned buffers
    for (uint32_t ty : {q4::T_MXFP4, q4::T_IQ3_S}) {
        const char * tname = (ty == q4::T_MXFP4) ? "MXFP4" : "IQ3_S";
        const int E = 768, NFF = 512;
        uint64_t rb1 = 0, es1 = 0, rb2 = 0, es2 = 0;
        auto hw1 = make_weights(ty, NE, NFF, E, rb1, es1);
        auto hw2 = make_weights(ty, NE, E, NFF, rb2, es2);
        std::vector<float> hx((size_t) T * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        dev_arr dw1(ops, dev, hw1.size()), dw2(ops, dev, hw2.size());
        dev_arr dx(ops, dev, hx.size() * 4);
        dev_arr dmid_ref(ops, dev, (size_t) T * K * NFF * 4), dmid_fast(ops, dev, (size_t) T * K * NFF * 4);
        dev_arr dout_ref(ops, dev, (size_t) T * E * 4), dout_fast(ops, dev, (size_t) T * E * 4);
        dw1.put(l_ref, hw1.data()); dw2.put(l_ref, hw2.data()); dx.put(l_ref, hx.data());
        dmid_ref.poison_f32(l_ref); dmid_fast.poison_f32(l_fast);
        dout_ref.poison_f32(l_ref); dout_fast.poison_f32(l_fast);

        q4_wdesc w1{}; w1.data = (uint8_t *) dw1.ptr; w1.expert_stride = es1; w1.row_bytes = rb1; w1.n_in = E; w1.n_out = NFF; w1.type = ty; w1.scale = 1.0f;
        q4_wdesc w2{}; w2.data = (uint8_t *) dw2.ptr; w2.expert_stride = es2; w2.row_bytes = rb2; w2.n_in = NFF; w2.n_out = E; w2.type = ty; w2.scale = 1.0f;

        q4a_nc a1{}; a1.op = q4_nc_moe_w1_sqrelu; a1.T = T; a1.top_k = K; a1.n_expert = NE; a1.clamp_scale = 7.0f;
        a1.x = (float *) dx.ptr; a1.sel_idx = (int32_t *) d_sel.ptr; a1.w_d = w1;
        q4a_nc a2{}; a2.op = q4_nc_moe_w2_accum; a2.T = T; a2.top_k = K; a2.n_expert = NE;
        a2.x = (float *) dmid_ref.ptr; a2.sel_idx = (int32_t *) d_sel.ptr; a2.scores = (float *) d_wts.ptr; a2.w_d = w2;

        std::vector<float> ref1((size_t) T * K * NFF), fast1((size_t) T * K * NFF);
        std::vector<float> ref2((size_t) T * E), fast2((size_t) T * E);
        a1.mode = 0; a1.out = (float *) dmid_ref.ptr;
        double ms_r1 = bench_ms(ops, l_ref, [&] { ops->nc_ext(l_ref, a1); }, 1, 2);
        dmid_ref.get(l_ref, ref1.data());
        a2.mode = 0; a2.out = (float *) dout_ref.ptr;
        double ms_r2 = bench_ms(ops, l_ref, [&] { ops->nc_ext(l_ref, a2); }, 1, 2);
        dout_ref.get(l_ref, ref2.data());

        a1.mode = 1; a1.out = (float *) dmid_fast.ptr;
        double ms_f1 = bench_ms(ops, l_fast, [&] { ops->nc_ext(l_fast, a1); }, 1, 3);
        dmid_fast.get(l_fast, fast1.data());
        a2.mode = 1; a2.out = (float *) dout_fast.ptr;
        double ms_f2 = bench_ms(ops, l_fast, [&] { ops->nc_ext(l_fast, a2); }, 1, 3);
        dout_fast.get(l_fast, fast2.data());

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "nc w1_sqrelu %s", tname);
        check_case(lbl, ref1, fast1, ms_r1, ms_f1);
        std::snprintf(lbl, sizeof(lbl), "nc w2_accum %s", tname);
        check_case(lbl, ref2, fast2, ms_r2, ms_f2);
    }

    // 2. hy4 moe_gu_clamp + shared moe_down (IQ2_XXS) using separate poisoned buffers
    {
        const uint32_t ty = q4::T_IQ2_XXS;
        const int E = 1024, NFF = 512;
        uint64_t rbg = 0, esg = 0, rbd = 0, esd = 0;
        auto hwg = make_weights(ty, NE, NFF, E, rbg, esg);
        auto hwu = make_weights(ty, NE, NFF, E, rbg, esg);
        auto hwd = make_weights(ty, NE, E, NFF, rbd, esd);
        std::vector<float> hx((size_t) T * E), hsh((size_t) T * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        for (float & v : hsh) v = next_f32(-0.2f, 0.2f);
        dev_arr dwg(ops, dev, hwg.size()), dwu(ops, dev, hwu.size()), dwd(ops, dev, hwd.size());
        dev_arr dx(ops, dev, hx.size() * 4), dsh(ops, dev, hsh.size() * 4);
        dev_arr dmid_ref(ops, dev, (size_t) T * K * NFF * 4), dmid_fast(ops, dev, (size_t) T * K * NFF * 4);
        dev_arr dlane(ops, dev, (size_t) T * K * E * 4);
        dev_arr dout_ref(ops, dev, (size_t) T * E * 4), dout_fast(ops, dev, (size_t) T * E * 4);
        dwg.put(l_ref, hwg.data()); dwu.put(l_ref, hwu.data()); dwd.put(l_ref, hwd.data());
        dx.put(l_ref, hx.data()); dsh.put(l_ref, hsh.data());
        dmid_ref.poison_f32(l_ref); dmid_fast.poison_f32(l_fast);
        dout_ref.poison_f32(l_ref); dout_fast.poison_f32(l_fast);

        q4_wdesc wg{}; wg.data = (uint8_t *) dwg.ptr; wg.expert_stride = esg; wg.row_bytes = rbg; wg.n_in = E; wg.n_out = NFF; wg.type = ty; wg.scale = 1.0f;
        q4_wdesc wu = wg; wu.data = (uint8_t *) dwu.ptr;
        q4_wdesc wd{}; wd.data = (uint8_t *) dwd.ptr; wd.expert_stride = esd; wd.row_bytes = rbd; wd.n_in = NFF; wd.n_out = E; wd.type = ty; wd.scale = 1.0f;

        q4a_hy4 ah{}; ah.op = q4_hy4_moe_gu_clamp; ah.T = T; ah.n_expert = NE; ah.top_k = K; ah.clamp_limit = 7.0f;
        ah.x = (float *) dx.ptr; ah.sel_idx = (int32_t *) d_sel.ptr; ah.w_g = wg; ah.w_u = wu;

        std::vector<float> ref_gu((size_t) T * K * NFF), fast_gu((size_t) T * K * NFF);
        ah.mode = 0; ah.out = (float *) dmid_ref.ptr;
        double ms_rg = bench_ms(ops, l_ref, [&] { ops->hy4_ext(l_ref, ah); }, 1, 2);
        dmid_ref.get(l_ref, ref_gu.data());
        ah.mode = 1; ah.out = (float *) dmid_fast.ptr;
        double ms_fg = bench_ms(ops, l_fast, [&] { ops->hy4_ext(l_fast, ah); }, 1, 3);
        dmid_fast.get(l_fast, fast_gu.data());
        check_case("hy4 moe_gu_clamp IQ2_XXS", ref_gu, fast_gu, ms_rg, ms_fg);

        q4a_moe ma{};
        ma.gate = wg; ma.up = wu; ma.down = wd; ma.cur = (float *) dx.ptr; ma.ldx = E;
        ma.T = T; ma.sel = (int32_t *) d_sel.ptr; ma.lsel = K; ma.k0 = K; ma.k_il = K;
        ma.wts = (float *) d_wts.ptr; ma.lwt = K; ma.act = (float *) dmid_ref.ptr; ma.lda = NFF;
        ma.lane = (float *) dlane.ptr; ma.ldlane = E; ma.sh = (float *) dsh.ptr; ma.ldh = E;
        ma.ldo = E; ma.n_ff = NFF; ma.n_embd = E; ma.n_expert = NE;
        std::vector<float> ref_dn((size_t) T * E), fast_dn((size_t) T * E);
        ma.out = (float *) dout_ref.ptr;
        double ms_rd = bench_ms(ops, l_ref, [&] { ops->moe_down(l_ref, ma); }, 1, 2);
        dout_ref.get(l_ref, ref_dn.data());
        ma.out = (float *) dout_fast.ptr;
        double ms_fd = bench_ms(ops, l_fast, [&] { ops->moe_down(l_fast, ma); }, 1, 3);
        dout_fast.get(l_fast, fast_dn.data());
        check_case("shared moe_down IQ2_XXS", ref_dn, fast_dn, ms_rd, ms_fd);
    }

    // 2b. hy4 moe_gu_clamp (MXFP4 fused Gate+Up+SwiGLU, T=16 small-M and T=512) using separate poisoned buffers
    {
        const uint32_t ty = q4::T_MXFP4;
        const int E = 1024, NFF = 512;
        uint64_t rbg = 0, esg = 0;
        auto hwg = make_weights(ty, NE, NFF, E, rbg, esg);
        auto hwu = make_weights(ty, NE, NFF, E, rbg, esg);
        std::vector<float> hx((size_t) T * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        dev_arr dwg(ops, dev, hwg.size()), dwu(ops, dev, hwu.size()), dx(ops, dev, hx.size() * 4);
        dwg.put(l_ref, hwg.data()); dwu.put(l_ref, hwu.data()); dx.put(l_ref, hx.data());

        q4_wdesc wg{}; wg.data = (uint8_t *) dwg.ptr; wg.expert_stride = esg; wg.row_bytes = rbg; wg.n_in = E; wg.n_out = NFF; wg.type = ty; wg.scale = 1.0f;
        q4_wdesc wu = wg; wu.data = (uint8_t *) dwu.ptr;

        for (int tc : {16, T}) {
            dev_arr dmid_ref(ops, dev, (size_t) tc * K * NFF * 4);
            dev_arr dmid_fast(ops, dev, (size_t) tc * K * NFF * 4);
            dmid_ref.poison_f32(l_ref); dmid_fast.poison_f32(l_fast);
            q4a_hy4 ah{}; ah.op = q4_hy4_moe_gu_clamp; ah.T = tc; ah.n_expert = NE; ah.top_k = K; ah.clamp_limit = 7.0f;
            ah.x = (float *) dx.ptr; ah.sel_idx = (int32_t *) d_sel.ptr; ah.w_g = wg; ah.w_u = wu;

            std::vector<float> ref_gu((size_t) tc * K * NFF), fast_gu((size_t) tc * K * NFF);
            ah.mode = 0; ah.out = (float *) dmid_ref.ptr;
            double ms_rg = bench_ms(ops, l_ref, [&] { ops->hy4_ext(l_ref, ah); }, 1, 2);
            dmid_ref.get(l_ref, ref_gu.data());
            q4g_sm120a_reset_dispatch_stats();
            ah.mode = 1; ah.out = (float *) dmid_fast.ptr;
            double ms_fg = bench_ms(ops, l_fast, [&] { ops->hy4_ext(l_fast, ah); }, 1, 3);
            dmid_fast.get(l_fast, fast_gu.data());
            uint64_t st[13]{};
            q4g_sm120a_get_dispatch_stats(st);
            check_native_or_fallback(np_main.group_ok(tc * K), st[ST_MXFP4_SWIGLU_UNFUSED] > 0,
                                     sum_sm120a_gemm_stats(st),
                                     tc == 16 ? "hy4 MXFP4 T=16 dispatched sm120a swiglu_unfused"
                                              : "hy4 MXFP4 T=512 dispatched sm120a swiglu_unfused");
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "hy4 moe_gu_clamp MXFP4 T=%d", tc);
            check_case(lbl, ref_gu, fast_gu, ms_rg, ms_fg, 0.997, 0.06, 0.18);
        }
    }

    // 3. glm53 moe_gu_clamp (fused IQ3_XXS) + moe_proj (IQ3_XXS) using separate poisoned buffers
    {
        const uint32_t ty = q4::T_IQ3_XXS;
        const int E = 1024, NFF = 512;
        uint64_t rb = 0, es = 0;
        auto hw = make_weights(ty, NE, 2 * NFF, E, rb, es);
        std::vector<float> hx((size_t) T * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        dev_arr dw(ops, dev, hw.size()), dx(ops, dev, hx.size() * 4);
        dev_arr dout_gu_ref(ops, dev, (size_t) T * K * NFF * 4), dout_gu_fast(ops, dev, (size_t) T * K * NFF * 4);
        dev_arr dout_pr_ref(ops, dev, (size_t) T * K * (2 * NFF) * 4), dout_pr_fast(ops, dev, (size_t) T * K * (2 * NFF) * 4);
        dw.put(l_ref, hw.data()); dx.put(l_ref, hx.data());
        dout_gu_ref.poison_f32(l_ref); dout_gu_fast.poison_f32(l_fast);
        dout_pr_ref.poison_f32(l_ref); dout_pr_fast.poison_f32(l_fast);
        q4_wdesc wg{}; wg.data = (uint8_t *) dw.ptr; wg.expert_stride = es; wg.row_bytes = rb; wg.n_in = E; wg.n_out = 2 * NFF; wg.type = ty; wg.scale = 1.0f;

        q4a_glm53 ag{}; ag.op = q4_glm53_moe_gu_clamp; ag.T = T; ag.n_expert = NE; ag.top_k = K; ag.clamp_limit = 7.0f;
        ag.x = (float *) dx.ptr; ag.sel_idx = (int32_t *) d_sel.ptr; ag.w_g = wg;
        std::vector<float> ref_g((size_t) T * K * NFF), fast_g((size_t) T * K * NFF);
        ag.mode = 0; ag.out = (float *) dout_gu_ref.ptr;
        double ms_r = bench_ms(ops, l_ref, [&] { ops->glm53_ext(l_ref, ag); }, 1, 2);
        dout_gu_ref.get(l_ref, ref_g.data());
        ag.mode = 1; ag.out = (float *) dout_gu_fast.ptr;
        double ms_f = bench_ms(ops, l_fast, [&] { ops->glm53_ext(l_fast, ag); }, 1, 3);
        dout_gu_fast.get(l_fast, fast_g.data());
        check_case("glm53 moe_gu_clamp IQ3_XXS", ref_g, fast_g, ms_r, ms_f);

        q4a_glm53 ap{}; ap.op = q4_glm53_moe_proj; ap.T = T; ap.n_expert = NE; ap.top_k = K;
        ap.x = (float *) dx.ptr; ap.sel_idx = (int32_t *) d_sel.ptr; ap.w_g = wg;
        std::vector<float> ref_p((size_t) T * K * 2 * NFF), fast_p((size_t) T * K * 2 * NFF);
        ap.mode = 0; ap.out = (float *) dout_pr_ref.ptr;
        ms_r = bench_ms(ops, l_ref, [&] { ops->glm53_ext(l_ref, ap); }, 1, 2);
        dout_pr_ref.get(l_ref, ref_p.data());
        ap.mode = 1; ap.out = (float *) dout_pr_fast.ptr;
        ms_f = bench_ms(ops, l_fast, [&] { ops->glm53_ext(l_fast, ap); }, 1, 3);
        dout_pr_fast.get(l_fast, fast_p.data());
        check_case("glm53 moe_proj IQ3_XXS", ref_p, fast_p, ms_r, ms_f);
    }

    // 4. ds4 moe_gu_clamp + moe_down (IQ1_S) using separate poisoned buffers
    {
        const uint32_t ty = q4::T_IQ1_S;
        const int E = 1024, NFF = 512;
        uint64_t rbg = 0, esg = 0, rbd = 0, esd = 0;
        auto hwg = make_weights(ty, NE, NFF, E, rbg, esg);
        auto hwu = make_weights(ty, NE, NFF, E, rbg, esg);
        auto hwd = make_weights(ty, NE, E, NFF, rbd, esd);
        std::vector<float> hx((size_t) T * E), hres((size_t) T * E);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        for (float & v : hres) v = next_f32(-0.2f, 0.2f);
        dev_arr dwg(ops, dev, hwg.size()), dwu(ops, dev, hwu.size()), dwd(ops, dev, hwd.size());
        dev_arr dx(ops, dev, hx.size() * 4), dres(ops, dev, hres.size() * 4);
        dev_arr dmid_ref(ops, dev, (size_t) T * K * NFF * 4), dmid_fast(ops, dev, (size_t) T * K * NFF * 4);
        dev_arr dout_ref(ops, dev, (size_t) T * E * 4), dout_fast(ops, dev, (size_t) T * E * 4);
        dwg.put(l_ref, hwg.data()); dwu.put(l_ref, hwu.data()); dwd.put(l_ref, hwd.data());
        dx.put(l_ref, hx.data()); dres.put(l_ref, hres.data());
        dmid_ref.poison_f32(l_ref); dmid_fast.poison_f32(l_fast);
        dout_ref.poison_f32(l_ref); dout_fast.poison_f32(l_fast);
        q4_wdesc wg{}; wg.data = (uint8_t *) dwg.ptr; wg.expert_stride = esg; wg.row_bytes = rbg; wg.n_in = E; wg.n_out = NFF; wg.type = ty; wg.scale = 1.0f;
        q4_wdesc wu = wg; wu.data = (uint8_t *) dwu.ptr;
        q4_wdesc wd{}; wd.data = (uint8_t *) dwd.ptr; wd.expert_stride = esd; wd.row_bytes = rbd; wd.n_in = NFF; wd.n_out = E; wd.type = ty; wd.scale = 1.0f;

        q4a_ds4 ad{}; ad.op = q4_ds4_moe_gu_clamp; ad.T = T; ad.n_expert = NE; ad.top_k = K; ad.swiglu_lim = 7.0f;
        ad.x = (float *) dx.ptr; ad.sel_in = (int32_t *) d_sel.ptr; ad.w_g = wg; ad.w_u = wu;
        std::vector<float> ref_g((size_t) T * K * NFF), fast_g((size_t) T * K * NFF);
        ad.mode = 0; ad.out = (float *) dmid_ref.ptr;
        double ms_r = bench_ms(ops, l_ref, [&] { ops->ds4_ext(l_ref, ad); }, 1, 2);
        dmid_ref.get(l_ref, ref_g.data());
        ad.mode = 1; ad.out = (float *) dmid_fast.ptr;
        double ms_f = bench_ms(ops, l_fast, [&] { ops->ds4_ext(l_fast, ad); }, 1, 3);
        dmid_fast.get(l_fast, fast_g.data());
        check_case("ds4 moe_gu_clamp IQ1_S", ref_g, fast_g, ms_r, ms_f);

        q4a_ds4 dn{}; dn.op = q4_ds4_moe_down; dn.T = T; dn.n_expert = NE; dn.top_k = K;
        dn.x = (float *) dmid_ref.ptr; dn.x2 = (float *) dres.ptr; dn.sel_in = (int32_t *) d_sel.ptr;
        dn.scores = (float *) d_wts.ptr; dn.w_g = wd;
        std::vector<float> ref_d((size_t) T * E), fast_d((size_t) T * E);
        dn.mode = 0; dn.out = (float *) dout_ref.ptr;
        ms_r = bench_ms(ops, l_ref, [&] { ops->ds4_ext(l_ref, dn); }, 1, 2);
        dout_ref.get(l_ref, ref_d.data());
        dn.mode = 1; dn.out = (float *) dout_fast.ptr;
        ms_f = bench_ms(ops, l_fast, [&] { ops->ds4_ext(l_fast, dn); }, 1, 3);
        dout_fast.get(l_fast, fast_d.data());
        check_case("ds4 moe_down IQ1_S", ref_d, fast_d, ms_r, ms_f);
    }

    // 5. ik2 moe_up + moe_down (NVFP4 & Q8_0), including TLS n_expert propagation from router, separate poisoned buffers
    for (uint32_t ty : {q4::T_NVFP4, q4::T_Q8_0}) {
        const char * tname = (ty == q4::T_NVFP4) ? "NVFP4" : "Q8_0";
        const int E = 1024, NFF = 512;
        uint64_t rbgu = 0, esgu = 0, rbd = 0, esd = 0;
        auto hwgu = make_weights(ty, NE, 2 * NFF, E, rbgu, esgu);
        auto hwd  = make_weights(ty, NE, E, NFF, rbd, esd);
        std::vector<float> hx((size_t) T * E), hsg(NE, 0.85f), hsd(NE, 1.15f), hlg((size_t) T * NE);
        for (float & v : hx) v = next_f32(-0.5f, 0.5f);
        for (float & v : hlg) v = next_f32(-2.0f, 2.0f);
        dev_arr dwgu(ops, dev, hwgu.size()), dwd(ops, dev, hwd.size());
        dev_arr dx(ops, dev, hx.size() * 4), dsg(ops, dev, hsg.size() * 4), dsd(ops, dev, hsd.size() * 4);
        dev_arr dlg(ops, dev, hlg.size() * 4), drsel(ops, dev, (size_t) T * K * 4), drwts(ops, dev, (size_t) T * K * 4);
        dev_arr dmid_ref(ops, dev, (size_t) T * K * NFF * 4), dmid_fast(ops, dev, (size_t) T * K * NFF * 4);
        dev_arr dout_ref(ops, dev, (size_t) T * E * 4), dout_fast(ops, dev, (size_t) T * E * 4);
        dwgu.put(l_ref, hwgu.data()); dwd.put(l_ref, hwd.data()); dx.put(l_ref, hx.data());
        dsg.put(l_ref, hsg.data()); dsd.put(l_ref, hsd.data()); dlg.put(l_ref, hlg.data());
        dmid_ref.poison_f32(l_ref); dmid_fast.poison_f32(l_fast);
        dout_ref.poison_f32(l_ref); dout_fast.poison_f32(l_fast);

        q4a_ik2 rt{}; rt.op = q4_ik2_sigmoid_router; rt.T = T; rt.n_expert = NE; rt.k_used = K; rt.route_scale = 1.0f;
        rt.x = (float *) dlg.ptr; rt.sel_out = (int32_t *) drsel.ptr; rt.wts_out = (float *) drwts.ptr;
        ops->ik2_ext(l_fast, rt);

        q4_wdesc wgu{}; wgu.data = (uint8_t *) dwgu.ptr; wgu.expert_stride = esgu; wgu.row_bytes = rbgu; wgu.n_in = E; wgu.n_out = 2 * NFF; wgu.type = ty; wgu.scale = 1.0f;
        q4_wdesc wd{};  wd.data = (uint8_t *) dwd.ptr; wd.expert_stride = esd; wd.row_bytes = rbd; wd.n_in = NFF; wd.n_out = E; wd.type = ty; wd.scale = 1.0f;

        // Pass explicit n_expert matching live gpu_model.cpp (P0.3 bounds enforcement).
        q4a_ik2 mu{}; mu.op = q4_ik2_moe_up; mu.T = T; mu.E = E; mu.n_ff = NFF; mu.n_expert = NE; mu.k_used = K;
        mu.gate_cap = 3.0f; mu.up_cap = 3.0f; mu.x = (float *) dx.ptr; mu.sel = (int32_t *) drsel.ptr;
        mu.w_gu = wgu; mu.scale_g = (float *) dsg.ptr; mu.scale_u = (float *) dsg.ptr;
        std::vector<float> ref_u((size_t) T * K * NFF), fast_u((size_t) T * K * NFF);
        mu.fast_moe = 0; mu.out = (float *) dmid_ref.ptr;
        double ms_ru = bench_ms(ops, l_ref, [&] { ops->ik2_ext(l_ref, mu); }, 1, 2);
        dmid_ref.get(l_ref, ref_u.data());
        mu.fast_moe = 1; mu.out = (float *) dmid_fast.ptr;
        double ms_fu = bench_ms(ops, l_fast, [&] { ops->ik2_ext(l_fast, mu); }, 1, 3);
        dmid_fast.get(l_fast, fast_u.data());
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ik2 moe_up %s", tname);
        check_case(lbl, ref_u, fast_u, ms_ru, ms_fu);

        q4a_ik2 md{}; md.op = q4_ik2_moe_down; md.T = T; md.E = E; md.n_ff = NFF; md.n_expert = NE; md.k_used = K;
        md.x = (float *) dmid_ref.ptr; md.sel = (int32_t *) drsel.ptr; md.wts = (float *) drwts.ptr;
        md.w_d = wd; md.scale_d = (float *) dsd.ptr;
        std::vector<float> ref_d((size_t) T * E), fast_d((size_t) T * E);
        md.fast_moe = 0; md.out = (float *) dout_ref.ptr;
        double ms_rd = bench_ms(ops, l_ref, [&] { ops->ik2_ext(l_ref, md); }, 1, 2);
        dout_ref.get(l_ref, ref_d.data());
        md.fast_moe = 1; md.out = (float *) dout_fast.ptr;
        double ms_fd = bench_ms(ops, l_fast, [&] { ops->ik2_ext(l_fast, md); }, 1, 3);
        dout_fast.get(l_fast, fast_d.data());
        std::snprintf(lbl, sizeof(lbl), "ik2 moe_down %s", tname);
        check_case(lbl, ref_d, fast_d, ms_rd, ms_fd);
    }

    run_sm120a_boundary_suite(ops, dev, has_sm120a, require_native);

    if (g_fail != 0) {
        std::fprintf(stderr, "FAIL: %d H39b/N1 test case(s) failed\n", g_fail);
        return 1;
    }
    std::printf("PASS: all H39b & N1 sm_120a tests passed\n");
    return 0;
}
