// Project Maya - qwen4moe
//
// test_gdn.cpp - the gated DeltaNet kernels of the GPU backend (docs/maya-core/GPU_DESIGN.md 4.9; row G9 of section 8):
//   - gdn_bits     conv, prep, scan and out bit for bit (class B) against their CPU twins (q4c_gdn.h) on random
//                  inputs: the tiny models' shapes, the real model's (Hk 16, Hv 32, S 128, dc 4), S 256, dc 2 and 3,
//                  T 1 to 65, merged and separate projections, a random starting state, a slot other than 0;
//   - gdn_steps    one step of T inputs = T steps of one = any cut into sub-steps (B), the other slots untouched;
//   - gdn_ref      each loadable tiny model (full, split, sparse, wide) through q4::ref_engine over 600 inputs in
//                  micro-batches of 256: the kernels on the dumped inputs (conv_output_raw B, conv_output_silu U(2),
//                  q/k_conv_predelta U(4), beta_sigmoid U(2), gate U(4), final_output from attn_output U(8), the
//                  scan from state_predelta N(1e-5)), and the whole chain with the device's own state from zero:
//                  attn_output, new_state, final_output N(1e-5) at every micro-batch, after 600 inputs;
//   - gdn_wy       the WY form against the scan (the CPU twin, whose bits the device scan has: gdn_bits; on a GPU also
//                  the device scan itself, B) with realistic decays g ~ U(-5, 0) over 4096 tokens at the real model's
//                  shape and the tiny ones, in one call and in 8 calls; slowly decaying heads g ~ U(-0.1, 0) too;
//   - gdn_a35      the chain at the real model's shape against a double-precision evaluation of the reference's
//                  formulas (the bars checked at real size, 4.0): attn_output, new_state, final_output N(1e-5);
//   - gdn_refuse   the launchers' refusals (head size, taps, scratch, grid);
//   - gdn_bench    (CUDA / HIP only, or Q4T_GDN_BENCH=1) times per call at the real model's shape.
//
// One source for every backend: the CPU emulation at widths 16, 32 and 64 (-DQ4_GPU_EMU -DQ4_EMU_WARP=W), CUDA / HIP
// (nvcc -x cu), and SYCL through tests/maya-core/sycl/test_gdn_sycl.cpp. The emulation runs the long cases shorter
// (Q4T_GDN_LEVEL: 2 = everything at full length, the default on a GPU and under SYCL; 1 = the default emulation;
// 0 = sanitizer builds, where every GPU thread is an OS thread). Run from the repository root (or set Q4_TINY_DIR);
// a missing tiny model fails unless Q4_TINY_OPTIONAL=1.

#include "gpu/q4k_gdn.h"  // q4_gpu.h first: q4_test_util.h's device helpers need it

#if defined(Q4_GPU_SYCL)
#    if !defined(Q4T_LINKED_LAUNCHERS)
#        include "../../../maya-core/sycl/q4s_gdn.cpp"
#    endif
#elif defined(Q4_TEST_METAL)  // tests/maya-core/metal/test_gdn_metal.cpp: the Metal launchers
#    include "metal/q4t_metal.h"
#else
#    include "../../../maya-core/gpu/q4g_gdn.cu"
#endif

#include "q4_dev_step.h"
#include "q4_dev_weights.h"
#include "q4_model.h"
#include "q4_test_util.h"
#include "q4c_gdn.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

using vecf = std::vector<float>;

// The WY form against the scan, FP32 (design 4.9: "set from a run with realistic decays, start N(2e-6)"): measured on
// a V100 (4 Dec 2026) over 4096 tokens at Hk 16, Hv 32, S 128: o 2.29e-7, state 6.38e-8 with g ~ U(-5, 0); o 2.85e-7,
// state 1.77e-7 with slowly decaying heads, g ~ U(-0.1, 0); the tiny shapes below that. Bars: about 4x the worst.
constexpr double k_wy_bar      = 1e-6;
constexpr double k_wy_bar_slow = 1.5e-6;

// ----------------------------------------------------------------------------------------------------------------
// the backend

enum class kn { conv, prep, scan, wy, out };

void launch_nosync(kn k, const q4a_gdn & a) {
#if defined(Q4_GPU_SYCL)
    sycl::queue & q = q4t::queue();
    switch (k) {
        case kn::conv: q4s_gdn_conv(q, a); break;
        case kn::prep: q4s_gdn_prep(q, a); break;
        case kn::scan: q4s_gdn_scan(q, a); break;
        case kn::wy: q4s_gdn_wy(q, a); break;
        case kn::out: q4s_gdn_out(q, a); break;
    }
#else
    const q4g_stream_t s = (q4g_stream_t) 0;
    switch (k) {
        case kn::conv: q4g_gdn_conv(s, a); break;
        case kn::prep: q4g_gdn_prep(s, a); break;
        case kn::scan: q4g_gdn_scan(s, a); break;
        case kn::wy: q4g_gdn_wy(s, a); break;
        case kn::out: q4g_gdn_out(s, a); break;
    }
#endif
}

void dev_sync() {
#if defined(Q4_GPU_SYCL)
    q4t::queue().wait_and_throw();
#else
    Q4G_CHECK(Q4G(DeviceSynchronize)());
#endif
}

void launch(kn k, const q4a_gdn & a) {
    launch_nosync(k, a);
    dev_sync();
}

// 2: every case at full length; 1: the emulation; 0: the emulation with OS threads (sanitizer builds)
int level() {
    static const int v = [] {
        const char * e = std::getenv("Q4T_GDN_LEVEL");
        if (e && *e) {
            return std::atoi(e);
        }
#if defined(Q4_GPU_EMU)
        return q4emu::use_threads() ? 0 : 1;
#else
        return 2;
#endif
    }();
    return v;
}

// ----------------------------------------------------------------------------------------------------------------
// measurements over many calls, recorded once per key at the end of a case (q4t::record)

struct tally {
    struct ent {
        std::string cls;
        double      worst = 0.0, bar = 0.0;
        std::string detail;
    };
    std::vector<std::string>   order;
    std::map<std::string, ent> m;

    ent & at(const std::string & k, const std::string & cls, double bar) {
        auto i = m.find(k);
        if (i == m.end()) {
            order.push_back(k);
            i = m.emplace(k, ent{ cls, 0.0, bar, "" }).first;
        }
        return i->second;
    }

    void B(const std::string & k, const float * got, const float * want, size_t n) {
        size_t bad = 0, first = n;
        for (size_t i = 0; i < n; ++i) {
            if (!q4t::same_bits(got[i], want[i])) {
                if (bad++ == 0) {
                    first = i;
                }
            }
        }
        ent & e = at(k, "B", 0.0);
        if ((double) bad > e.worst) {
            char d[160];
            std::snprintf(d, sizeof d, "%zu of %zu differ, first [%zu] %a vs %a", bad, n, first, (double) got[first],
                          (double) want[first]);
            e.worst  = (double) bad;
            e.detail = d;
        }
    }

    void B(const std::string & k, const vecf & got, const vecf & want) {
        if (got.size() != want.size()) {
            at(k, "B", 0.0).worst = INFINITY;
            return;
        }
        B(k, got.data(), want.data(), got.size());
    }

    void U(const std::string & k, const float * got, const float * ref, size_t n, double ulps) {
        double w = 0.0;
        for (size_t i = 0; i < n; ++i) {
            w = std::max(w, q4t::ulp_err(got[i], (double) ref[i]));
        }
        char cls[32];
        std::snprintf(cls, sizeof cls, "U(%g)", ulps);
        ent & e = at(k, cls, ulps);
        e.worst = std::max(e.worst, w);
    }

    // N(eps) of 4.0 (the formula of q4t::check_N)
    double N(const std::string & k, const float * got, const float * ref, size_t n, double eps) {
        double se = 0, sr = 0, me = 0, mr = 0;
        bool   nan_bad = false;
        for (size_t i = 0; i < n; ++i) {
            if (std::isnan(got[i]) || std::isnan(ref[i])) {
                nan_bad = nan_bad || std::isnan(got[i]) != std::isnan(ref[i]);
                continue;
            }
            const double d = (double) got[i] - (double) ref[i];
            se += d * d;
            sr += (double) ref[i] * (double) ref[i];
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, std::fabs((double) ref[i]));
        }
        const double r2 = sr > 0 ? std::sqrt(se / sr) : (se > 0 ? INFINITY : 0.0);
        const double rm = mr > 0 ? me / (10.0 * mr) : (me > 0 ? INFINITY : 0.0);
        const double w  = nan_bad ? INFINITY : std::max(r2, rm);
        char         cls[32];
        std::snprintf(cls, sizeof cls, "N(%.3g)", eps);
        ent & e = at(k, cls, eps);
        if (w >= e.worst) {
            char d[128];
            std::snprintf(d, sizeof d, "relative L2 %.3g, max %.3g of max |ref| %.3g", r2, me, mr);
            e.worst  = w;
            e.detail = d;
        }
        return w;
    }

    void flush() {
        for (const auto & k : order) {
            const ent & e = m[k];
            q4t::record(k, e.cls, e.worst, e.bar, e.worst <= e.bar, e.detail);
        }
        order.clear();
        m.clear();
    }
};

// ----------------------------------------------------------------------------------------------------------------
// one GDN layer on the device: the step record, the state slots, the projections' outputs, the weights, the
// activations; merged ([qkv | z] rows of one matmul, [beta | alpha]) or separate projections

uint64_t al256(uint64_t b) {
    return (b + 255) & ~(uint64_t) 255;
}

struct gdn_dev {
    q4c_gdn_dims d;
    int          T_cap = 0, n_slots = 1;
    bool         mq = true, mb = true;
    int          ld_qkv = 0, ld_z = 0, ld_b = 0, ld_y = 0;
    uint64_t     conv_off = 0, ssm_off = 0, slot_bytes = 0;

    std::vector<q4t::dev_buf<uint8_t>> bytes;
    std::vector<q4t::dev_buf<float>>   bufs;
    uint8_t *                          rec   = nullptr;
    uint8_t *                          state = nullptr;
    float * in_qkv = nullptr, *in_z = nullptr, *in_b = nullptr, *in_al = nullptr;
    q4a_gdn a{};

    float * alloc(size_t n) {
        bufs.emplace_back(std::max<size_t>(n, 1));
        return bufs.back().p;
    }

    gdn_dev(const q4c_gdn_dims & dd, int t_cap, int slots, bool merged_qkvz, bool merged_ba, bool with_wy) :
        d(dd),
        T_cap(t_cap),
        n_slots(slots),
        mq(merged_qkvz),
        mb(merged_ba) {
        const int    cd = d.cd(), vd = d.vd(), Hv = d.Hv;
        const size_t T  = (size_t) T_cap;
        ld_qkv          = mq ? cd + vd : cd;
        ld_z            = mq ? cd + vd : vd;
        ld_b            = mb ? 2 * Hv : Hv;
        ld_y            = vd + 3;
        conv_off        = 256;  // as if another layer's part came first
        ssm_off         = conv_off + al256((uint64_t) cd * (d.dc - 1) * 4);
        slot_bytes      = ssm_off + al256((uint64_t) Hv * d.S * d.S * 4);
        bytes.emplace_back(64);
        bytes.emplace_back(slot_bytes * n_slots);
        rec   = bytes[0].p;
        state = bytes[1].p;
        bytes[1].fill_bytes(0);
        in_qkv = alloc(T * ld_qkv);
        in_z   = mq ? in_qkv + cd : alloc(T * vd);
        in_b   = alloc(T * ld_b);
        in_al  = mb ? in_b + Hv : alloc(T * Hv);

        a.seq        = q4a_seq{ reinterpret_cast<const q4_step *>(rec), rec, T_cap };
        a.st         = q4a_state{ state, slot_bytes, conv_off };
        a.ssm_off    = ssm_off;
        a.Hk         = d.Hk;
        a.Hv         = d.Hv;
        a.S          = d.S;
        a.dc         = d.dc;
        a.eps        = d.eps;
        a.qkv        = in_qkv;
        a.ld_qkv     = ld_qkv;
        a.z          = in_z;
        a.ld_z       = ld_z;
        a.b          = in_b;
        a.ld_b       = ld_b;
        a.al         = in_al;
        a.ld_al      = ld_b;
        a.conv_w     = alloc((size_t) cd * d.dc);
        a.dt         = alloc(Hv);
        a.a          = alloc(Hv);
        a.norm_w     = alloc(d.S);
        a.x          = alloc(T * cd);
        a.x_raw      = alloc(T * cd);
        a.beta       = alloc(T * Hv);
        a.g          = alloc(T * Hv);
        a.o          = alloc(T * vd);
        a.y          = alloc(T * ld_y);
        a.ld_y       = ld_y;
        a.wy_floats  = with_wy ? q4a_gdn_wy_floats(Hv, d.S, T_cap) : 0;
        a.wy         = with_wy ? alloc(a.wy_floats) : nullptr;
    }

    static void put(const float * dst, const vecf & v) { q4t::dev_copy((void *) dst, v.data(), v.size() * 4); }

    static vecf get(const float * src, size_t n) {
        vecf v(n);
        q4t::dev_copy(v.data(), src, n * 4);
        return v;
    }

    void set_step(int T, int slot) {
        q4_step s{};
        s.T    = T;
        s.slot = slot;
        q4t::dev_copy(rec, &s, sizeof s);
    }

    void put_weights(const vecf & conv_w, const vecf & dt, const vecf & aa, const vecf & norm_w) {
        put(a.conv_w, conv_w);
        put(a.dt, dt);
        put(a.a, aa);
        put(a.norm_w, norm_w);
    }

    // qkv [T][cd], z [T][vd], b and al [T][Hv]
    void put_inputs(int T, const vecf & qkv, const vecf & z, const vecf & b, const vecf & al) {
        const int cd = d.cd(), vd = d.vd(), Hv = d.Hv;
        if (mq) {
            vecf h((size_t) T * ld_qkv);
            for (int t = 0; t < T; ++t) {
                std::copy(qkv.begin() + (size_t) t * cd, qkv.begin() + (size_t) (t + 1) * cd, h.begin() + (size_t) t * ld_qkv);
                std::copy(z.begin() + (size_t) t * vd, z.begin() + (size_t) (t + 1) * vd, h.begin() + (size_t) t * ld_qkv + cd);
            }
            put(in_qkv, h);
        } else {
            put(in_qkv, qkv);
            put(in_z, z);
        }
        if (mb) {
            vecf h((size_t) T * 2 * Hv);
            for (int t = 0; t < T; ++t) {
                std::copy(b.begin() + (size_t) t * Hv, b.begin() + (size_t) (t + 1) * Hv, h.begin() + (size_t) t * 2 * Hv);
                std::copy(al.begin() + (size_t) t * Hv, al.begin() + (size_t) (t + 1) * Hv, h.begin() + (size_t) t * 2 * Hv + Hv);
            }
            put(in_b, h);
        } else {
            put(in_b, b);
            put(in_al, al);
        }
    }

    float * conv_state(int slot) const { return reinterpret_cast<float *>(state + slot * slot_bytes + conv_off); }
    float * ssm(int slot) const { return reinterpret_cast<float *>(state + slot * slot_bytes + ssm_off); }
    size_t  conv_floats() const { return (size_t) d.cd() * (d.dc - 1); }
    size_t  ssm_floats() const { return (size_t) d.Hv * d.S * d.S; }

    vecf get_y(int T) const {
        const vecf h = get(a.y, (size_t) T * ld_y);
        vecf       r((size_t) T * d.vd());
        for (int t = 0; t < T; ++t) {
            std::copy(h.begin() + (size_t) t * ld_y, h.begin() + (size_t) t * ld_y + d.vd(), r.begin() + (size_t) t * d.vd());
        }
        return r;
    }

    // the arguments of a sub-step that starts at token t0 of the buffers
    q4a_gdn at_token(int t0) const {
        q4a_gdn b = a;
        b.qkv     = a.qkv + (size_t) t0 * ld_qkv;
        b.z       = a.z + (size_t) t0 * ld_z;
        b.b       = a.b + (size_t) t0 * ld_b;
        b.al      = a.al + (size_t) t0 * ld_b;
        b.x       = a.x + (size_t) t0 * d.cd();
        b.x_raw   = a.x_raw + (size_t) t0 * d.cd();
        b.beta    = a.beta + (size_t) t0 * d.Hv;
        b.g       = a.g + (size_t) t0 * d.Hv;
        b.o       = a.o + (size_t) t0 * d.vd();
        b.y       = a.y + (size_t) t0 * ld_y;
        return b;
    }
};

// random layer weights and projection outputs
struct gdn_host {
    vecf conv_w, dt, aa, norm_w;   // weights
    vecf qkv, z, b, al;            // [T][...]
};

gdn_host random_layer(q4t::rng & r, const q4c_gdn_dims & d, int T) {
    gdn_host h;
    h.conv_w = q4t::uniform_vec(r, (size_t) d.cd() * d.dc, -0.6f, 0.6f);
    h.dt     = q4t::uniform_vec(r, d.Hv, -1.0f, 1.0f);
    h.aa.resize(d.Hv);
    for (auto & v : h.aa) {
        v = -std::exp(r.uniform(-1.5f, 1.0f));
    }
    h.norm_w = q4t::uniform_vec(r, d.S, 0.5f, 1.5f);
    h.qkv    = q4t::normal_vec(r, (size_t) T * d.cd());
    h.z      = q4t::normal_vec(r, (size_t) T * d.vd());
    h.b      = q4t::normal_vec(r, (size_t) T * d.Hv);
    h.al     = q4t::normal_vec(r, (size_t) T * d.Hv);
    return h;
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_bits: every kernel against its CPU twin

void bits_case(tally & tl, const char * tag, const q4c_gdn_dims & d, int T, bool mq, bool mb, uint64_t seed) {
    q4t::rng       r(seed);
    const gdn_host h    = random_layer(r, d, T);
    const int      slot = 1;
    gdn_dev        dv(d, T + 2, 3, mq, mb, false);
    dv.put_weights(h.conv_w, h.dt, h.aa, h.norm_w);
    dv.put_inputs(T, h.qkv, h.z, h.b, h.al);
    vecf conv0 = q4t::normal_vec(r, dv.conv_floats());
    vecf ssm0  = q4t::normal_vec(r, dv.ssm_floats(), 0.3f);
    gdn_dev::put(dv.conv_state(slot), conv0);
    gdn_dev::put(dv.ssm(slot), ssm0);
    dv.set_step(T, slot);

    const int cd = d.cd(), vd = d.vd();
    vecf      x((size_t) T * cd), raw((size_t) T * cd), beta((size_t) T * d.Hv), g((size_t) T * d.Hv),
        o((size_t) T * vd), y((size_t) T * vd);
    q4c_gdn_conv(d, T, h.qkv.data(), cd, h.conv_w.data(), conv0.data(), x.data(), raw.data());
    const std::string k = std::string(tag);

    launch(kn::conv, dv.a);
    tl.B(k + " conv x_raw", gdn_dev::get(dv.a.x_raw, (size_t) T * cd), raw);
    tl.B(k + " conv x", gdn_dev::get(dv.a.x, (size_t) T * cd), x);
    tl.B(k + " conv window", gdn_dev::get(dv.conv_state(slot), dv.conv_floats()), conv0);

    q4c_gdn_prep(d, T, x.data(), h.b.data(), d.Hv, h.al.data(), d.Hv, h.dt.data(), h.aa.data(), beta.data(), g.data());
    launch(kn::prep, dv.a);
    tl.B(k + " prep q k", gdn_dev::get(dv.a.x, (size_t) T * cd), x);
    tl.B(k + " prep beta", gdn_dev::get(dv.a.beta, (size_t) T * d.Hv), beta);
    tl.B(k + " prep g", gdn_dev::get(dv.a.g, (size_t) T * d.Hv), g);

    if (q4k_gdn_scan_s_ok(d.S)) {
        q4c_gdn_scan(d, T, x.data(), beta.data(), g.data(), ssm0.data(), o.data());
        launch(kn::scan, dv.a);
        tl.B(k + " scan o", gdn_dev::get(dv.a.o, (size_t) T * vd), o);
        tl.B(k + " scan state", gdn_dev::get(dv.ssm(slot), dv.ssm_floats()), ssm0);
    } else {
        o = q4t::normal_vec(r, (size_t) T * vd);
        gdn_dev::put(dv.a.o, o);
    }

    q4c_gdn_out(d, T, o.data(), h.z.data(), vd, h.norm_w.data(), y.data(), vd);
    launch(kn::out, dv.a);
    tl.B(k + " out y", dv.get_y(T), y);
}

Q4T_CASE(gdn_bits) {
    tally tl;
    struct sh {
        const char * tag;
        int          Hk, Hv, S, dc;
        bool         mq, mb;
        int          lvl;  // the smallest level() that runs it
    };
    const sh shapes[] = {
        { "full 2/4/16/4", 2, 4, 16, 4, true, true, 0 },     { "split 2/6/16/3", 2, 6, 16, 3, false, false, 0 },
        { "sparse 2/4/32/4", 2, 4, 32, 4, true, false, 1 },  { "wide 2/4/64/4", 2, 4, 64, 4, false, true, 1 },
        { "odd 3/5/48/2", 3, 5, 48, 2, true, true, 1 },      { "S256 1/2/256/4", 1, 2, 256, 4, true, true, 1 },
        { "real 16/32/128/4", 16, 32, 128, 4, true, true, 1 },
    };
    const int Ts[] = { 1, 2, 9, 64, 65 };
    uint64_t  seed = 900;
    for (const sh & s : shapes) {
        if (level() < s.lvl) {
            continue;
        }
        const q4c_gdn_dims d{ s.Hk, s.Hv, s.S, s.dc, 1e-6f };
        const bool         big = s.Hv * s.S >= 512;
        for (int T : Ts) {
            if ((big && level() < 2 && T > 9) || (level() == 0 && T > 9)) {
                continue;
            }
            bits_case(tl, s.tag, d, T, s.mq, s.mb, ++seed);
        }
    }
    tl.flush();
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_steps: one step = token by token = any cut

struct chain_out {
    vecf o, y, ssm, conv, other;
};

chain_out run_cut(const q4c_gdn_dims & d, const gdn_host & h, int T, const std::vector<int> & cut, bool wy) {
    gdn_dev dv(d, T, 3, true, true, wy);
    dv.put_weights(h.conv_w, h.dt, h.aa, h.norm_w);
    dv.put_inputs(T, h.qkv, h.z, h.b, h.al);
    // slots 0 and 2 hold a pattern that must stay
    std::vector<uint8_t> pat(dv.slot_bytes * 3);
    for (size_t i = 0; i < pat.size(); ++i) {
        pat[i] = (uint8_t) (i * 37 + 11);
    }
    q4t::dev_copy(dv.state, pat.data(), pat.size());
    gdn_dev::put(dv.conv_state(1), vecf(dv.conv_floats(), 0.0f));
    gdn_dev::put(dv.ssm(1), vecf(dv.ssm_floats(), 0.0f));
    int t0 = 0;
    for (int n : cut) {
        dv.set_step(n, 1);
        const q4a_gdn a = dv.at_token(t0);
        launch(kn::conv, a);
        launch(kn::prep, a);
        launch(wy ? kn::wy : kn::scan, a);
        launch(kn::out, a);
        t0 += n;
    }
    chain_out c;
    c.o    = gdn_dev::get(dv.a.o, (size_t) T * d.vd());
    c.y    = dv.get_y(T);
    c.ssm  = gdn_dev::get(dv.ssm(1), dv.ssm_floats());
    c.conv = gdn_dev::get(dv.conv_state(1), dv.conv_floats());
    std::vector<uint8_t> st(pat.size());
    q4t::dev_copy(st.data(), dv.state, st.size());
    bool same = true;
    for (int s : { 0, 2 }) {
        same = same && std::memcmp(st.data() + s * dv.slot_bytes, pat.data() + s * dv.slot_bytes, dv.slot_bytes) == 0;
    }
    c.other.assign(1, same ? 1.0f : 0.0f);
    return c;
}

Q4T_CASE(gdn_steps) {
    tally tl;
    struct sh {
        const char * tag;
        int          Hk, Hv, S, dc;
    };
    const sh shapes[] = { { "2/4/32/4", 2, 4, 32, 4 }, { "2/6/16/3", 2, 6, 16, 3 } };
    const int T = level() == 0 ? 12 : 40;
    for (const sh & s : shapes) {
        const q4c_gdn_dims d{ s.Hk, s.Hv, s.S, s.dc, 1e-6f };
        q4t::rng           r(77);
        const gdn_host     h   = random_layer(r, d, T);
        const chain_out    one = run_cut(d, h, T, { T }, false);
        std::vector<std::vector<int>> cuts = { std::vector<int>((size_t) T, 1), { 3, T / 2 - 3, 1, T - T / 2 - 1 } };
        const std::string k = s.tag;
        for (const auto & cut : cuts) {
            const chain_out c = run_cut(d, h, T, cut, false);
            tl.B(k + " cut: o", c.o, one.o);
            tl.B(k + " cut: y", c.y, one.y);
            tl.B(k + " cut: state", c.ssm, one.ssm);
            tl.B(k + " cut: conv window", c.conv, one.conv);
            Q4T_CHECK(c.other[0] == 1.0f, "%s: a step changed another slot", s.tag);
        }
        Q4T_CHECK(one.other[0] == 1.0f, "%s: a step changed another slot", s.tag);
        // the WY form cut into sub-steps lands on the same state as the scan (by tolerance)
        if (q4k_gdn_wy_s_ok(d.S)) {
            const chain_out w = run_cut(d, h, T, cuts[1], true);
            tl.N(k + " wy cut vs scan: o", w.o.data(), one.o.data(), w.o.size(), k_wy_bar);
            tl.N(k + " wy cut vs scan: state", w.ssm.data(), one.ssm.data(), w.ssm.size(), k_wy_bar);
            Q4T_CHECK(w.other[0] == 1.0f, "%s: a WY step changed another slot", s.tag);
        }
    }
    tl.flush();
}

// #1657 regression: multi-chunk (>= 3 chunks, T >= 192 across C=64 WY chunks and TB=8 scan batches)
// verifies wave16 / wave32 / wave64 chunked prefill matches one-shot prefill.
Q4T_CASE(gdn_multichunk_w64_parity) {
    tally tl;
    const q4c_gdn_dims d{ 2, 4, 32, 4, 1e-6f };
    const int T = 200;  // spans >3 WY chunks (C=64) and 25 scan batches (TB=8)
    q4t::rng r(1657);
    const gdn_host h = random_layer(r, d, T);
    const chain_out one = run_cut(d, h, T, { T }, false);
    const std::vector<std::vector<int>> cuts = {
        { 64, 64, 64, 8 },
        { 32, 48, 56, 64 },
        { 50, 50, 50, 50 },
    };
    for (size_t ci = 0; ci < cuts.size(); ++ci) {
        const std::string tag = "mc3_" + std::to_string(ci);
        const chain_out c = run_cut(d, h, T, cuts[ci], false);
        tl.B(tag + " scan: o", c.o, one.o);
        tl.B(tag + " scan: y", c.y, one.y);
        tl.B(tag + " scan: state", c.ssm, one.ssm);
        tl.B(tag + " scan: conv", c.conv, one.conv);
        Q4T_CHECK(c.other[0] == 1.0f, "%s: scan changed another slot", tag.c_str());
        if (q4k_gdn_wy_s_ok(d.S)) {
            const chain_out w = run_cut(d, h, T, cuts[ci], true);
            tl.N(tag + " wy vs scan: o", w.o.data(), one.o.data(), w.o.size(), k_wy_bar);
            tl.N(tag + " wy vs scan: state", w.ssm.data(), one.ssm.data(), w.ssm.size(), k_wy_bar);
            Q4T_CHECK(w.other[0] == 1.0f, "%s: wy changed another slot", tag.c_str());
        }
    }
    tl.flush();
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_ref: the tiny models through the reference engine

#if defined(Q4T_HAVE_REF)

const q4t::dump_tensor * pick(const q4t::dump_capture & cap, const char * name, int il, int visit, int64_t ne0,
                              int64_t ne1, int64_t ne2) {
    for (int occ = 0;; ++occ) {
        const q4t::dump_tensor * t = cap.find(name, il, occ, visit);
        if (!t) {
            return nullptr;
        }
        if (t->ne[0] == ne0 && t->ne[1] == ne1 && t->ne[2] == ne2) {
            return t;
        }
    }
}

bool tiny_optional() {
    const char * e = std::getenv("Q4_TINY_OPTIONAL");
    return e && std::strcmp(e, "1") == 0;
}

void ref_model(tally & tl, const std::string & variant, int n_in, int n_ubatch) {
    auto m = q4t::load_tiny(variant);
    if (!m) {
        Q4T_CHECK(tiny_optional(), "no tiny model %s", variant.c_str());
        return;
    }
    const q4::hparams & hp   = m->hp();
    const q4w_plan      plan = q4w_make_plan(*m);
    q4::ref_options     opt;
    opt.n_ubatch = (uint32_t) n_ubatch;
    q4::ref_engine    eng(*m, opt);
    q4t::dump_capture cap;
    cap.attach(eng);
    const int32_t        seq = eng.seq_new();
    q4t::rng             r(4242);
    std::vector<int32_t> toks((size_t) n_in);
    for (auto & t : toks) {
        t = (int32_t) r.range(0, (int64_t) hp.n_vocab - 1);
    }
    eng.forward_tokens(seq, toks, q4::ref_logits::none);
    q4t::dump_capture::detach(eng);

    const q4c_gdn_dims d{ (int) hp.ssm_n_group, (int) hp.ssm_dt_rank, (int) hp.ssm_d_state, (int) hp.ssm_d_conv,
                          hp.f_norm_rms_eps };
    const int cd = d.cd(), kd = d.kd(), vd = d.vd(), S = d.S, Hv = d.Hv, Hk = d.Hk;
    const std::string tag = variant + " ";
    char              after[64];
    std::snprintf(after, sizeof after, " after %d inputs", n_in);
    int n_layers = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recr[il]) {
            continue;
        }
        const q4w_layer & L      = plan.host.layers[il];
        const int         visits = cap.visits((int) il);
        Q4T_CHECK(visits > 0, "%s layer %u: no captured visit", variant.c_str(), il);
        int T_cap = 0;
        for (int v = 0; v < visits; ++v) {
            const q4t::dump_tensor * q = cap.find("linear_attn_qkv_mixed", (int) il, 0, v);
            Q4T_CHECK(q != nullptr, "%s layer %u: no linear_attn_qkv_mixed", variant.c_str(), il);
            if (q) {
                T_cap = std::max(T_cap, (int) q->ne[1]);
            }
        }
        if (T_cap == 0) {
            continue;
        }
        gdn_dev dv(d, T_cap, 1, true, true, false);
        dv.put_weights(vecf(L.conv1d.data, L.conv1d.data + L.conv1d.n), vecf(L.dt.data, L.dt.data + L.dt.n),
                       vecf(L.a.data, L.a.data + L.a.n), vecf(L.ssm_norm.data, L.ssm_norm.data + L.ssm_norm.n));
        for (int v = 0; v < visits; ++v) {
            const int64_t T = cap.find("linear_attn_qkv_mixed", (int) il, 0, v)->ne[1];
            const auto    D = [&](const char * name, int64_t a0, int64_t a1, int64_t a2) -> const vecf & {
                const q4t::dump_tensor * t = pick(cap, name, (int) il, v, a0, a1, a2);
                if (!t) {
                    throw std::runtime_error(variant + ": no dump " + name + " in layer " + std::to_string(il));
                }
                return t->data;
            };
            const vecf & qkv  = D("linear_attn_qkv_mixed", cd, T, 1);
            const vecf & z    = D("z", vd, T, 1);
            const vecf & b    = D("beta", 1, Hv, T);
            const vecf & al   = D("alpha", Hv, T, 1);
            const bool   last = v == visits - 1;

            // the chain, with the device's own state since the first input
            dv.set_step((int) T, 0);
            dv.put_inputs((int) T, qkv, z, b, al);
            launch(kn::conv, dv.a);
            const vecf raw = gdn_dev::get(dv.a.x_raw, (size_t) T * cd);
            const vecf xs  = gdn_dev::get(dv.a.x, (size_t) T * cd);
            tl.B(tag + "conv_output_raw", raw, D("conv_output_raw", cd, T, 1));
            tl.U(tag + "conv_output_silu", xs.data(), D("conv_output_silu", cd, T, 1).data(), xs.size(), 2);
            launch(kn::prep, dv.a);
            launch(kn::scan, dv.a);
            launch(kn::out, dv.a);
            const vecf o   = gdn_dev::get(dv.a.o, (size_t) T * vd);
            const vecf st  = gdn_dev::get(dv.ssm(0), dv.ssm_floats());
            const vecf y   = dv.get_y((int) T);
            const vecf & ro = D("attn_output", S, Hv, T);
            const vecf & rs = D("new_state", S, S, Hv);
            const vecf & ry = D("final_output", vd, T, 1);
            tl.N(tag + "attn_output", o.data(), ro.data(), o.size(), 1e-5);
            tl.N(tag + "new_state", st.data(), rs.data(), st.size(), 1e-5);
            tl.N(tag + "final_output", y.data(), ry.data(), y.size(), 1e-5);
            if (last) {
                tl.N(tag + "attn_output" + after, o.data(), ro.data(), o.size(), 1e-5);
                tl.N(tag + "new_state" + after, st.data(), rs.data(), st.size(), 1e-5);
                tl.N(tag + "final_output" + after, y.data(), ry.data(), y.size(), 1e-5);
            }

            // each kernel on the reference's own inputs
            gdn_dev::put(dv.a.x, D("conv_output_silu", cd, T, 1));
            launch(kn::prep, dv.a);
            const vecf xp = gdn_dev::get(dv.a.x, (size_t) T * cd);
            const vecf & rq = D("q_conv_predelta", S, Hk, T);
            const vecf & rk = D("k_conv_predelta", S, Hk, T);
            const vecf & rv = D("v_conv_predelta", S, Hv, T);
            vecf         gq((size_t) T * kd), gk((size_t) T * kd);
            for (int64_t t = 0; t < T; ++t) {
                std::copy(xp.begin() + t * cd, xp.begin() + t * cd + kd, gq.begin() + t * kd);
                std::copy(xp.begin() + t * cd + kd, xp.begin() + t * cd + 2 * kd, gk.begin() + t * kd);
            }
            tl.U(tag + "q_conv_predelta", gq.data(), rq.data(), gq.size(), 4);
            tl.U(tag + "k_conv_predelta", gk.data(), rk.data(), gk.size(), 4);
            const vecf gb = gdn_dev::get(dv.a.beta, (size_t) T * Hv);
            const vecf gg = gdn_dev::get(dv.a.g, (size_t) T * Hv);
            tl.U(tag + "beta_sigmoid", gb.data(), D("beta_sigmoid", 1, Hv, T).data(), gb.size(), 2);
            tl.U(tag + "gate", gg.data(), D("gate", Hv, T, 1).data(), gg.size(), 4);

            gdn_dev::put(dv.a.o, ro);
            launch(kn::out, dv.a);
            const vecf yo = dv.get_y((int) T);
            tl.U(tag + "final_output (from attn_output)", yo.data(), ry.data(), yo.size(), 8);

            if (last) {  // the scan on the reference's inputs and state (the chain's state is not needed after)
                vecf xr((size_t) T * cd);
                for (int64_t t = 0; t < T; ++t) {
                    std::copy(rq.begin() + t * kd, rq.begin() + (t + 1) * kd, xr.begin() + t * cd);
                    std::copy(rk.begin() + t * kd, rk.begin() + (t + 1) * kd, xr.begin() + t * cd + kd);
                    std::copy(rv.begin() + t * vd, rv.begin() + (t + 1) * vd, xr.begin() + t * cd + 2 * kd);
                }
                gdn_dev::put(dv.a.x, xr);
                gdn_dev::put(dv.a.beta, D("beta_sigmoid", 1, Hv, T));
                gdn_dev::put(dv.a.g, D("gate", Hv, T, 1));
                gdn_dev::put(dv.ssm(0), D("state_predelta", S, S, Hv));
                launch(kn::scan, dv.a);
                const vecf o2 = gdn_dev::get(dv.a.o, (size_t) T * vd);
                const vecf s2 = gdn_dev::get(dv.ssm(0), dv.ssm_floats());
                tl.N(tag + "attn_output (from state_predelta)", o2.data(), ro.data(), o2.size(), 1e-5);
                tl.N(tag + "new_state (from state_predelta)", s2.data(), rs.data(), s2.size(), 1e-5);
            }
        }
        ++n_layers;  // counted only once its chain was compared
    }
    Q4T_CHECK(n_layers > 0, "%s: no GDN layer", variant.c_str());
    q4t::note("  %s: %d GDN layers, %d inputs in micro-batches of %d\n", variant.c_str(), n_layers, n_in, n_ubatch);
}

Q4T_CASE(gdn_ref) {
    // 600 inputs on every model on a GPU and under SYCL; the emulation runs q4tiny-full at 600 and the others shorter
    // (the kernels' bits are the CPU twins' on every backend: gdn_bits)
    tally tl;
    for (const char * v : { "full", "split", "sparse", "wide" }) {
        const bool first = std::strcmp(v, "full") == 0;
        if (level() == 0 && !first) {
            continue;
        }
        const int n_in = level() == 0 ? 40 : (level() == 1 && !first ? 200 : 600);
        const int ub   = level() == 0 ? 16 : (level() == 1 && !first ? 64 : 256);
        ref_model(tl, v, n_in, ub);
    }
    tl.flush();
}

#endif  // Q4T_HAVE_REF

// ----------------------------------------------------------------------------------------------------------------
// gdn_wy: the WY form against the scan

// L2-normalised random rows (the prep's output scale), v ~ N(0, 1), beta ~ U(0, 1), g ~ U(glo, ghi)
void wy_inputs(q4t::rng & r, const q4c_gdn_dims & d, int T, float glo, float ghi, vecf & x, vecf & beta, vecf & g) {
    const int S = d.S, cd = d.cd();
    x.assign((size_t) T * cd, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < cd; c += S) {
            float * row = x.data() + (size_t) t * cd + c;
            double  ss  = 0.0;
            for (int i = 0; i < S; ++i) {
                row[i] = r.normal();
                ss += (double) row[i] * row[i];
            }
            if (c < 2 * d.kd()) {
                const float inv = (float) (1.0 / std::sqrt(ss));
                for (int i = 0; i < S; ++i) {
                    row[i] = row[i] * inv;
                }
            }
        }
    }
    beta = q4t::uniform_vec(r, (size_t) T * d.Hv, 0.0f, 1.0f);
    g    = q4t::uniform_vec(r, (size_t) T * d.Hv, glo, ghi);
}

// the CPU twin of the scan over threads (value heads split)
void cpu_scan(const q4c_gdn_dims & d, int T, const vecf & x, const vecf & beta, const vecf & g, vecf & ssm, vecf & o) {
    const int                nth = std::max(1, std::min<int>(d.Hv, (int) std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (int i = 0; i < nth; ++i) {
        const int h0 = d.Hv * i / nth, h1 = d.Hv * (i + 1) / nth;
        th.emplace_back([&, h0, h1] {
            q4c_gdn_scan(d, T, x.data(), beta.data(), g.data(), ssm.data(), o.data(), h0, h1);
        });
    }
    for (auto & t : th) {
        t.join();
    }
}

void wy_case(tally & tl, const char * tag, const q4c_gdn_dims & d, int T, float glo, float ghi, double bar,
             bool dev_scan) {
    q4t::rng r(31337 + (uint64_t) d.S * 7 + (uint64_t) T);
    vecf     x, beta, g;
    wy_inputs(r, d, T, glo, ghi, x, beta, g);
    const vecf ssm0 = q4t::normal_vec(r, (size_t) d.Hv * d.S * d.S, 0.3f);
    vecf       ssm_ref = ssm0, o_ref((size_t) T * d.vd());
    cpu_scan(d, T, x, beta, g, ssm_ref, o_ref);

    gdn_dev dv(d, T, 1, true, true, true);
    const std::string k = std::string(tag);
    if (dev_scan) {
        gdn_dev::put(dv.a.x, x);
        gdn_dev::put(dv.a.beta, beta);
        gdn_dev::put(dv.a.g, g);
        gdn_dev::put(dv.ssm(0), ssm0);
        dv.set_step(T, 0);
        launch(kn::scan, dv.a);
        tl.B(k + " device scan = CPU scan: o", gdn_dev::get(dv.a.o, o_ref.size()), o_ref);
        tl.B(k + " device scan = CPU scan: state", gdn_dev::get(dv.ssm(0), ssm_ref.size()), ssm_ref);
    }
    for (int pieces : { 1, 8 }) {
        gdn_dev::put(dv.a.x, x);
        gdn_dev::put(dv.a.beta, beta);
        gdn_dev::put(dv.a.g, g);
        gdn_dev::put(dv.ssm(0), ssm0);
        const int n = T / pieces;
        for (int p = 0; p < pieces; ++p) {
            dv.set_step(p == pieces - 1 ? T - p * n : n, 0);
            launch(kn::wy, dv.at_token(p * n));
        }
        const vecf  o  = gdn_dev::get(dv.a.o, o_ref.size());
        const vecf  st = gdn_dev::get(dv.ssm(0), ssm_ref.size());
        const char * w = pieces == 1 ? " one call" : " 8 calls";
        tl.N(k + w + ": o", o.data(), o_ref.data(), o.size(), bar);
        tl.N(k + w + ": state", st.data(), ssm_ref.data(), st.size(), bar);
    }
}

Q4T_CASE(gdn_wy) {
    tally     tl;
    const int T    = level() == 0 ? 256 : 4096;
    const int Treal = level() == 2 ? 4096 : (level() == 1 ? 192 : 64);
    const bool dev_scan = level() == 2;
    struct sh {
        const char * tag;
        int          Hk, Hv, S;
    };
    const sh tiny[] = { { "2/4/16", 2, 4, 16 }, { "2/4/32", 2, 4, 32 }, { "2/4/64", 2, 4, 64 } };
    char     tg[96];
    for (const sh & s : tiny) {
        const q4c_gdn_dims d{ s.Hk, s.Hv, s.S, 4, 1e-6f };
        std::snprintf(tg, sizeof tg, "wy %s g~U(-5,0) T %d", s.tag, T);
        wy_case(tl, tg, d, T, -5.0f, 0.0f, k_wy_bar, dev_scan && s.S == 64);
        std::snprintf(tg, sizeof tg, "wy %s g~U(-0.1,0) T %d", s.tag, T);
        wy_case(tl, tg, d, T, -0.1f, 0.0f, k_wy_bar_slow, false);
    }
    const q4c_gdn_dims real{ 16, 32, 128, 4, 1e-6f };
    std::snprintf(tg, sizeof tg, "wy 16/32/128 g~U(-5,0) T %d", Treal);
    wy_case(tl, tg, real, Treal, -5.0f, 0.0f, k_wy_bar, dev_scan);
    if (level() == 2) {
        std::snprintf(tg, sizeof tg, "wy 16/32/128 g~U(-0.1,0) T %d", Treal);
        wy_case(tl, tg, real, Treal, -0.1f, 0.0f, k_wy_bar_slow, false);
    }
    tl.flush();
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_a35: the real model's shape against a double-precision evaluation of the reference's formulas

void dbl_chain(const q4c_gdn_dims & d, int T, const gdn_host & h, std::vector<double> & ssm, std::vector<double> & o,
               std::vector<double> & y) {
    const int S = d.S, cd = d.cd(), kd = d.kd(), vd = d.vd(), Hv = d.Hv, k1 = d.dc - 1;
    std::vector<double> conv((size_t) T * cd), win((size_t) (k1 + T));
    for (int c = 0; c < cd; ++c) {
        for (int j = 0; j < k1; ++j) {
            win[(size_t) j] = 0.0;
        }
        for (int t = 0; t < T; ++t) {
            win[(size_t) (k1 + t)] = h.qkv[(size_t) t * cd + c];
        }
        for (int t = 0; t < T; ++t) {
            double s = 0.0;
            for (int i = 0; i < d.dc; ++i) {
                s += win[(size_t) (t + i)] * (double) h.conv_w[(size_t) c * d.dc + i];
            }
            conv[(size_t) t * cd + c] = s / (1.0 + std::exp(-s));
        }
    }
    const double eps = (double) d.eps / S;
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < 2 * d.Hk; ++r) {
            double * row = conv.data() + (size_t) t * cd + (size_t) r * S;
            double   ss  = 0.0;
            for (int i = 0; i < S; ++i) {
                ss += row[i] * row[i];
            }
            const double sc = 1.0 / std::sqrt(ss / S + eps) / std::sqrt((double) S);
            for (int i = 0; i < S; ++i) {
                row[i] *= sc;
            }
        }
    }
    o.assign((size_t) T * vd, 0.0);
    const double scale = 1.0 / std::sqrt((double) S);
    for (int hh = 0; hh < Hv; ++hh) {
        const int kh = hh % d.Hk;
        for (int t = 0; t < T; ++t) {
            const double * xt  = conv.data() + (size_t) t * cd;
            const double * k   = xt + kd + kh * S;
            const double * q   = xt + kh * S;
            const double   bt  = 1.0 / (1.0 + std::exp(-(double) h.b[(size_t) t * Hv + hh]));
            const double   ap  = (double) h.al[(size_t) t * Hv + hh] + (double) h.dt[hh];
            const double   sp  = ap > 20.0 ? ap : std::log1p(std::exp(ap));
            const double   eg  = std::exp(sp * (double) h.aa[hh]);
            for (int j = 0; j < S; ++j) {
                double * m = ssm.data() + ((size_t) hh * S + j) * S;
                double   dd = 0.0;
                for (int i = 0; i < S; ++i) {
                    m[i] *= eg;
                    dd += m[i] * k[i];
                }
                const double delta = (xt[2 * kd + hh * S + j] - dd) * bt;
                double       oo    = 0.0;
                for (int i = 0; i < S; ++i) {
                    m[i] += k[i] * delta;
                    oo += m[i] * q[i];
                }
                o[(size_t) t * vd + hh * S + j] = oo * scale;
            }
        }
    }
    y.assign((size_t) T * vd, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int hh = 0; hh < Hv; ++hh) {
            const double * x  = o.data() + (size_t) t * vd + (size_t) hh * S;
            double         ss = 0.0;
            for (int i = 0; i < S; ++i) {
                ss += x[i] * x[i];
            }
            const double sc = 1.0 / std::sqrt(ss / S + (double) d.eps);
            for (int i = 0; i < S; ++i) {
                const double zz = h.z[(size_t) t * vd + hh * S + i];
                y[(size_t) t * vd + hh * S + i] = x[i] * sc * h.norm_w[i] / (1.0 + std::exp(-zz));
            }
        }
    }
}

Q4T_CASE(gdn_a35) {
    tally              tl;
    const int          T = level() == 2 ? 600 : (level() == 1 ? 24 : 4);
    const q4c_gdn_dims d{ 16, 32, 128, 4, 1e-6f };
    q4t::rng           r(3535);
    const gdn_host     h = random_layer(r, d, T);
    std::vector<double> ssm((size_t) d.Hv * d.S * d.S, 0.0), o, y;
    dbl_chain(d, T, h, ssm, o, y);
    const vecf fo(o.begin(), o.end()), fy(y.begin(), y.end()), fs(ssm.begin(), ssm.end());
    char       tg[64];
    for (bool wy : { false, true }) {
        gdn_dev dv(d, T, 1, true, true, wy);
        dv.put_weights(h.conv_w, h.dt, h.aa, h.norm_w);
        dv.put_inputs(T, h.qkv, h.z, h.b, h.al);
        dv.set_step(T, 0);
        launch(kn::conv, dv.a);
        launch(kn::prep, dv.a);
        launch(wy ? kn::wy : kn::scan, dv.a);
        launch(kn::out, dv.a);
        const vecf go = gdn_dev::get(dv.a.o, fo.size());
        const vecf gs = gdn_dev::get(dv.ssm(0), fs.size());
        const vecf gy = dv.get_y(T);
        std::snprintf(tg, sizeof tg, "A35 %s %d inputs: ", wy ? "wy" : "scan", T);
        tl.N(std::string(tg) + "attn_output", go.data(), fo.data(), go.size(), 1e-5);
        tl.N(std::string(tg) + "new_state", gs.data(), fs.data(), gs.size(), 1e-5);
        tl.N(std::string(tg) + "final_output", gy.data(), fy.data(), gy.size(), 1e-5);
    }
    tl.flush();
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_refuse

Q4T_CASE(gdn_refuse) {
    const q4c_gdn_dims d{ 2, 4, 16, 4, 1e-6f };
    gdn_dev            dv(d, 4, 1, true, true, true);
    dv.set_step(4, 0);
    const auto refused = [](const char * what, kn k, const q4a_gdn & a) {
        bool threw = false;
        try {
            launch(k, a);
        } catch (const q4::error &) {
            threw = true;
        }
        Q4T_CHECK(threw, "%s: not refused", what);
    };
    q4a_gdn a = dv.a;
    a.S       = 48;
    refused("scan S 48", kn::scan, a);
    a.S = 256;
    refused("wy S 256", kn::wy, a);
    a    = dv.a;
    a.dc = 9;
    refused("conv dc 9", kn::conv, a);
    a    = dv.a;
    a.wy = nullptr;
    refused("wy without scratch", kn::wy, a);
    a           = dv.a;
    a.wy_floats = a.wy_floats - 1;
    refused("wy with a short scratch", kn::wy, a);
    a           = dv.a;
    a.seq.T_cap = 70000;
    refused("prep T_cap 70000", kn::prep, a);
    a          = dv.a;
    a.seq.step = nullptr;
    refused("out without a step", kn::out, a);
    a        = dv.a;
    a.ld_qkv = d.cd() - 1;
    refused("conv ld_qkv < cd", kn::conv, a);
    // and the instances the launchers use run 256 threads here (rule R4)
#if defined(Q4_GPU_SYCL)
    q4s_gdn_check(q4t::queue());
#else
    q4g_gdn_check();
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// gdn_bench: times per call at the real model's shape

Q4T_CASE(gdn_bench) {
#if defined(Q4_GPU_EMU) || defined(Q4_GPU_SYCL)
    const char * e = std::getenv("Q4T_GDN_BENCH");
    if (!e || std::strcmp(e, "1") != 0) {
        q4t::note("  (skipped: Q4T_GDN_BENCH=1 to time the emulation or SYCL)\n");
        return;
    }
#endif
    const q4c_gdn_dims d{ 16, 32, 128, 4, 1e-6f };
    for (int T : { 1, 512 }) {
        q4t::rng       r(99);
        const gdn_host h = random_layer(r, d, T);
        gdn_dev        dv(d, T, 1, true, true, true);
        dv.put_weights(h.conv_w, h.dt, h.aa, h.norm_w);
        dv.put_inputs(T, h.qkv, h.z, h.b, h.al);
        dv.set_step(T, 0);
        launch(kn::conv, dv.a);
        launch(kn::prep, dv.a);
        const struct {
            const char * name;
            kn           k;
        } ks[] = { { "conv", kn::conv }, { "prep", kn::prep }, { "scan", kn::scan },
                   { "wy", kn::wy },     { "out", kn::out } };
        for (const auto & k : ks) {
            const int n = T == 1 ? 200 : 20;
            launch(k.k, dv.a);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                launch_nosync(k.k, dv.a);
            }
            dev_sync();
            const double us = q4t::seconds_since(t0) * 1e6 / n;
            if (k.k == kn::scan || k.k == kn::wy) {
                const double gb = 2.0 * (double) d.Hv * d.S * d.S * 4.0 / (us * 1e3);
                q4t::note("  bench T %d %-5s %9.1f us per call (state read + write %.0f GB/s)\n", T, k.name, us, gb);
            } else {
                q4t::note("  bench T %d %-5s %9.1f us per call\n", T, k.name, us);
            }
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    q4t::note("test_gdn: backend %s, device %s, sub-group %d, level %d\n", Q4_GPU_BACKEND, q4t::device_name().c_str(),
              q4t::device_warp(), level());
    return q4t::run(argc, argv, "test_gdn");
}
