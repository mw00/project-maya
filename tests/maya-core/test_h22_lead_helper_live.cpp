// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Task H22 CPU Runtime Test Suite (q4_h22_lead_helper_live):
//   1. Live Asymmetric Lead+Helper Layer Split planning across all 6 in-scope models
//      (qwen4moe, ik2, nemochonk, glm53, ds4, hy4) for Lead RTX 3090 24 GB +
//      1..8x Helper RTX 5060 Ti 16 GB (VRAM + BW/n_cu weighting, embed+head+KV on Lead,
//      atomic_with_prev preservation, accurate split_summary_).
//   2. ds4 MAYA_DS4_RHELPER_TP live routing matrix (0=off, 1=auto on >=2 homogeneous
//      helpers, 2..8=explicit, deterministic fail-closed fallback on insufficient helpers
//      or invalid env).
//   3. Live Half-Chunk Ping-Pong Prompt Overlap in gpu_model::run_multistage_step across
//      odd T = {1, 7, 31, 33, 65, 511}, verifying double-buffered transfer slots,
//      non-blocking event_record/event_wait handoffs (0 leaked events), lm_head_on_lead,
//      and bit-exact / max_abs <= 1e-5 parity vs sequential unsplit prefill & cpu_model.
//   4. Live Split-Chunk Remote YOCO KV Staging (24ff33f79 invariant) for hy4 across
//      Lead+Helper split (including half-chunk ping-pong T=65 & T=511), plus negative
//      control proving skipping remote KV staging causes divergence, plus GpuStore
//      stage_remote_slice_from across F32/F16/FP8.
//   5. Live ds4 MAYA_DS4_RHELPER_TP helper TP=2 MoE subgroup execution parity (Lead=0,
//      Helper TP={1,2}) with zero device allocation leaks.

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "include/maya/multi_gpu.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_kv_store.h"
#include "src/exec/gpu_model.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_h22_lead_helper_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string &tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x48323201ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string &name) const { return (dir / name).string(); }
};

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

double max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    require(a.size() == b.size() && !a.empty(), "vector size mismatch in max_abs_diff");
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e9;
        m = std::max(m, std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
    }
    return m;
}

uint32_t argmax_of(const std::vector<float> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

// -----------------------------------------------------------------------------
// Minimal GGUF v3 writer for tiny YOCO hy4 fixture
// -----------------------------------------------------------------------------

void push_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}
void push_f32(std::vector<uint8_t> &b, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    push_u32(b, u);
}
void push_str(std::vector<uint8_t> &b, const std::string &s) {
    push_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct KvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;
    void str(const std::string &k, const std::string &v) {
        push_str(buf, k); push_u32(buf, 8); push_str(buf, v); ++count;
    }
    void u32(const std::string &k, uint32_t v) {
        push_str(buf, k); push_u32(buf, 4); push_u32(buf, v); ++count;
    }
    void f32(const std::string &k, float v) {
        push_str(buf, k); push_u32(buf, 6); push_f32(buf, v); ++count;
    }
    void bool_val(const std::string &k, bool v) {
        push_str(buf, k); push_u32(buf, 7); buf.push_back(v ? 1u : 0u); ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 4); push_u64(buf, vals.size());
        for (uint32_t v : vals) push_u32(buf, v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 6); push_u64(buf, vals.size());
        for (float v : vals) push_f32(buf, v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        push_str(buf, k); push_u32(buf, 9); push_u32(buf, 7); push_u64(buf, vals.size());
        for (uint8_t v : vals) buf.push_back(v ? 1u : 0u);
        ++count;
    }
};

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_f32_tensor(const std::string &name, const std::vector<int64_t> &ne) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = q4::T_F32;
    const uint64_t seed = fnv1a(name);
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double u = unit_of(seed, static_cast<size_t>(i));
        if (ne.size() == 1) {
            if (name.find("norm") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(1.0 + 0.05 * u);
            else if (name.find("scale") != std::string::npos) vals[static_cast<size_t>(i)] = static_cast<float>(0.8 + 0.25 * std::fabs(u));
            else vals[static_cast<size_t>(i)] = static_cast<float>(0.12 * u);
        } else {
            vals[static_cast<size_t>(i)] = static_cast<float>(0.18 * u);
        }
    }
    t.bytes.resize(vals.size() * sizeof(float));
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    return t;
}

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &ts) {
    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(out, 3);
    push_u64(out, ts.size());
    push_u64(out, kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());
    uint64_t off = 0;
    for (const auto &t : ts) {
        push_str(out, t.name);
        push_u32(out, static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) push_u64(out, static_cast<uint64_t>(d));
        push_u32(out, t.type);
        push_u64(out, off);
        off = (off + t.bytes.size() + 31ull) & ~31ull;
    }
    while ((out.size() & 31u) != 0u) out.push_back(0);
    for (const auto &t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while ((out.size() & 31u) != 0u) out.push_back(0);
    }
    return out;
}

void write_bytes_file(const std::string &path, const std::vector<uint8_t> &b) {
    std::ofstream f(path, std::ios::binary);
    require(static_cast<bool>(f), "cannot open output file: " + path);
    f.write(reinterpret_cast<const char *>(b.data()), static_cast<std::streamsize>(b.size()));
    require(static_cast<bool>(f), "short write: " + path);
}

// -----------------------------------------------------------------------------
// Exact CPU-backed Multi-Device q4_dev_ops (runs live gpu_model + run_multistage_step
// + TpMoELayer on CPU with strict allocation, peer-copy, and event-handoff tracking).
// -----------------------------------------------------------------------------

class CpuMultiDeviceOps final : public q4_dev_ops {
public:
    explicit CpuMultiDeviceOps(std::vector<q4_dev_info> infos) : infos_(std::move(infos)) {}
    ~CpuMultiDeviceOps() override = default;

    int n_devices() const override { return static_cast<int>(infos_.size()); }
    q4_dev_info info(int dev) const override { return infos_.at(static_cast<size_t>(dev)); }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        std::lock_guard<std::mutex> lk(mu_);
        void *p = std::calloc(1, bytes == 0 ? 1 : bytes);
        if (!p) throw std::bad_alloc();
        allocs_[p] = {dev, kind};
        ++live_allocs;
        return p;
    }
    void release(int dev, void *p, q4_mem kind) override {
        if (!p) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "CpuMultiDeviceOps: unknown or double-freed ptr");
        require(it->second.first == dev && it->second.second == kind,
                "CpuMultiDeviceOps: release dev/kind mismatch");
        allocs_.erase(it);
        std::free(p);
        --live_allocs;
    }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override {
        if (n > 0) std::memcpy(dst, src, n);
    }
    void copy_peer(int dst_dev, void *dst, int src_dev, const void *src, size_t n) override {
        require(dst_dev >= 0 && dst_dev < n_devices() && src_dev >= 0 && src_dev < n_devices(),
                "CpuMultiDeviceOps: copy_peer dev out of range");
        if (n > 0) std::memcpy(dst, src, n);
        std::lock_guard<std::mutex> lk(mu_);
        ++peer_copies;
        peer_bytes += n;
    }
    void fill(const q4_launch &, void *dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int event_record(const q4_launch &l) override {
        std::lock_guard<std::mutex> lk(mu_);
        const int id = next_ev_++;
        live_events_[id] = l.dev;
        ++events_recorded;
        return id;
    }
    void event_wait(const q4_launch &, int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        require(live_events_.count(ev) > 0, "CpuMultiDeviceOps: event_wait on unknown/freed event");
        ++events_waited;
    }
    bool event_done(int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        return live_events_.count(ev) > 0;
    }
    void event_free(int ev) override {
        std::lock_guard<std::mutex> lk(mu_);
        live_events_.erase(ev);
    }
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override { throw q4::error("graphs disabled in CpuMultiDeviceOps"); }
    int graph_end(const q4_launch &) override { return -1; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &a) override {
        std::vector<float> row_f(static_cast<size_t>(a.w.n_in));
        for (int32_t t = 0; t < a.T; ++t) {
            const float *x = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
            float *y       = a.y + static_cast<size_t>(t) * static_cast<size_t>(a.ldy);
            for (int32_t o = 0; o < a.w.n_out; ++o) {
                const uint8_t *rp = a.w.data + static_cast<size_t>(o) * a.w.row_bytes;
                const float *wrow = nullptr;
                if (a.w.type == q4::T_F32) {
                    wrow = reinterpret_cast<const float *>(rp);
                } else {
                    q4::dequantize_row(a.w.type, rp, row_f.data(), static_cast<int64_t>(a.w.n_in));
                    wrow = row_f.data();
                }
                double acc = 0.0;
                for (int32_t i = 0; i < a.w.n_in; ++i) {
                    acc += static_cast<double>(wrow[i]) * static_cast<double>(x[i]);
                }
                float val = static_cast<float>(acc * static_cast<double>(a.w.scale));
                if (a.epi == q4_epi_scale) val *= a.alpha;
                y[o] = val;
            }
        }
    }

    void elem(const q4_launch &, const q4a_elem &a) override {
        for (int32_t r = 0; r < a.rows; ++r) {
            const float *pa = a.a ? (a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda)) : nullptr;
            const float *pb = a.b ? (a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb)) : nullptr;
            float *py       = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                switch (a.op) {
                case q4_elem_copy: py[i] = pa[i]; break;
                case q4_elem_add:  py[i] = pa[i] + pb[i]; break;
                case q4_elem_mul:  py[i] = pa[i] * pb[i]; break;
                case q4_elem_swiglu: {
                    const float g = pa[i];
                    const float sg = g / (1.0f + std::exp(-g));
                    py[i] = sg * pb[i];
                    break;
                }
                default:
                    throw q4::error("CpuMultiDeviceOps: unsupported elem op");
                }
            }
        }
    }

    void ds4_ext(const q4_launch &, const q4a_ds4 &a) override {
        if (a.op == q4_ds4_swiglu_clamp) {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *g = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                const float *u = a.x2 + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                float *o       = a.out + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                for (int32_t i = 0; i < a.E; ++i) {
                    float gv = g[i];
                    float uv = u[i];
                    if (a.swiglu_lim > 0.0f) {
                        gv = std::min(gv, a.swiglu_lim);
                        uv = std::max(-a.swiglu_lim, std::min(a.swiglu_lim, uv));
                    }
                    o[i] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            }
            return;
        }
        throw q4::error("CpuMultiDeviceOps: unsupported ds4_ext op");
    }

    void hy4_ext(const q4_launch &, const q4a_hy4 &a) override {
        auto sigf = [](float x) -> float { return 1.0f / (1.0f + std::exp(-x)); };
        auto rms_row = [](const float *src, const float *w, int32_t n, float eps, float *dst) {
            double ss = 0.0;
            for (int32_t i = 0; i < n; ++i) ss += static_cast<double>(src[i]) * static_cast<double>(src[i]);
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
            for (int32_t i = 0; i < n; ++i) dst[i] = src[i] * r * (w ? w[i] : 1.0f);
        };
        auto rope_pair = [](float &x0, float &x1, float pos, int32_t pair_idx, int32_t n_rot, float log_base) {
            const float freq = std::exp((-2.0f * static_cast<float>(pair_idx) / static_cast<float>(n_rot)) * log_base);
            const float th = pos * freq;
            const float cs = std::cos(th), sn = std::sin(th);
            const float a0 = x0, a1 = x1;
            x0 = a0 * cs - a1 * sn;
            x1 = a0 * sn + a1 * cs;
        };

        const int32_t pos0 = a.d_pos ? a.d_pos[0] : a.pos0;
        switch (a.op) {
        case q4_hy4_hc_init: {
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.E);
                for (int32_t s = 0; s < a.HC; ++s) {
                    std::memcpy(a.out + (static_cast<size_t>(t) * a.HC + s) * a.E, src,
                                static_cast<size_t>(a.E) * sizeof(float));
                }
            }
            return;
        }
        case q4_hy4_hc_pre: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            std::vector<float> pre(static_cast<size_t>(a.HC));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0, d1 = 0.0;
                    const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                    const float *fn1 = a.x2 + static_cast<size_t>(a.HC + s) * HE;
                    for (int32_t i = 0; i < HE; ++i) {
                        d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                        d1 += static_cast<double>(fn1[i]) * static_cast<double>(xt[i]);
                    }
                    const float m0 = static_cast<float>(d0) * r_he;
                    const float m1 = static_cast<float>(d1) * r_he;
                    pre[static_cast<size_t>(s)] = sigf(m0 * a.x4[0] + a.x3[s]) + a.hc_eps;
                    a.out2[static_cast<size_t>(t) * a.HC + s] =
                        sigf(m1 * a.x4[1] + a.x3[a.HC + s]) * a.hc_mag + a.hc_eps;
                }
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = pre[static_cast<size_t>(s)];
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += ps * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_hc_post_norm: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> yn(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps, yn.data());
                float *xt = a.out + static_cast<size_t>(t) * HE;
                for (int32_t s = 0; s < a.HC; ++s) {
                    const float ps = a.x2[static_cast<size_t>(t) * a.HC + s];
                    float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) xs[d] += ps * yn[static_cast<size_t>(d)];
                }
            }
            return;
        }
        case q4_hy4_hc_head: {
            const int32_t HE = a.HC * a.E;
            std::vector<float> tmp(static_cast<size_t>(a.E));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *xt = a.x + static_cast<size_t>(t) * HE;
                double ss = 0.0;
                for (int32_t i = 0; i < HE; ++i) ss += static_cast<double>(xt[i]) * static_cast<double>(xt[i]);
                const float r_he = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(HE)) + a.eps);
                std::fill(tmp.begin(), tmp.end(), 0.0f);
                for (int32_t s = 0; s < a.HC; ++s) {
                    double d0 = 0.0;
                    const float *fn0 = a.x2 + static_cast<size_t>(s) * HE;
                    for (int32_t i = 0; i < HE; ++i) d0 += static_cast<double>(fn0[i]) * static_cast<double>(xt[i]);
                    const float w_s = sigf(static_cast<float>(d0) * r_he * a.x4[0] + a.x3[s]) + a.hc_eps;
                    const float *xs = xt + static_cast<size_t>(s) * a.E;
                    for (int32_t d = 0; d < a.E; ++d) tmp[static_cast<size_t>(d)] += w_s * xs[d];
                }
                rms_row(tmp.data(), a.w, a.E, a.eps, a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_rms_norm: {
            for (int32_t t = 0; t < a.T; ++t) {
                rms_row(a.x + static_cast<size_t>(t) * a.E, a.w, a.E, a.eps,
                        a.out + static_cast<size_t>(t) * a.E);
            }
            return;
        }
        case q4_hy4_kv_store: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> row(static_cast<size_t>(KR));
            for (int32_t t = 0; t < a.T; ++t) {
                const float *src = a.x + static_cast<size_t>(t) * KR;
                rms_row(src, a.w, a.KL, a.eps, row.data());
                for (int32_t p = 0; p < a.ROT / 2; ++p) {
                    float v0 = src[a.KL + 2 * p], v1 = src[a.KL + 2 * p + 1];
                    rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                    row[static_cast<size_t>(a.KL + 2 * p)]     = v0;
                    row[static_cast<size_t>(a.KL + 2 * p + 1)] = v1;
                }
                const uint32_t pos = static_cast<uint32_t>(pos0 + t);
                if (a.kv_fmt == 0) {
                    std::memcpy(a.state + static_cast<size_t>(pos) * KR, row.data(),
                                static_cast<size_t>(KR) * sizeof(float));
                } else {
                    const maya_kv_format fmt = (a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8;
                    const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
                    uint8_t *dst = reinterpret_cast<uint8_t *>(a.state) + static_cast<size_t>(pos) * rb;
                    maya::kv::GpuStore::encode_row_host(fmt, static_cast<uint32_t>(KR), row.data(), dst);
                }
            }
            return;
        }
        case q4_hy4_head_mm: {
            std::vector<float> wrow(static_cast<size_t>(a.w_g.n_in));
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *xh = a.x + (static_cast<size_t>(t) * a.H + h) * a.ldx_h;
                    float *yh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.ldy_h;
                    const uint8_t *wh = a.w_g.data + static_cast<size_t>(h) * a.w_g.expert_stride;
                    for (int32_t o = 0; o < a.w_g.n_out; ++o) {
                        const uint8_t *rp = wh + static_cast<size_t>(o) * a.w_g.row_bytes;
                        const float *wf = nullptr;
                        if (a.w_g.type == q4::T_F32) wf = reinterpret_cast<const float *>(rp);
                        else {
                            q4::dequantize_row(a.w_g.type, rp, wrow.data(), static_cast<int64_t>(a.w_g.n_in));
                            wf = wrow.data();
                        }
                        double acc = 0.0;
                        for (int32_t i = 0; i < a.w_g.n_in; ++i) {
                            acc += static_cast<double>(wf[i]) * static_cast<double>(xh[i]);
                        }
                        yh[o] = static_cast<float>(acc);
                    }
                }
            }
            return;
        }
        case q4_hy4_rope_split_q: {
            const int32_t KR   = a.KL + a.ROT;
            const int32_t NOPE = a.KM - a.ROT;
            for (int32_t t = 0; t < a.T; ++t) {
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * a.KM;
                    float *qch      = a.out + (static_cast<size_t>(t) * a.H + h) * KR;
                    for (int32_t p = 0; p < a.ROT / 2; ++p) {
                        float v0 = qh[NOPE + 2 * p], v1 = qh[NOPE + 2 * p + 1];
                        rope_pair(v0, v1, static_cast<float>(pos0 + t), p, a.ROT, a.rope_log_base);
                        qch[a.KL + 2 * p]     = v0;
                        qch[a.KL + 2 * p + 1] = v1;
                    }
                }
            }
            return;
        }
        case q4_hy4_mla_attn: {
            const int32_t KR = a.KL + a.ROT;
            std::vector<float> kdec(static_cast<size_t>(KR));
            const maya_kv_format fmt = (a.kv_fmt == 0) ? MAYA_KV_F32 : ((a.kv_fmt == 1) ? MAYA_KV_F16 : MAYA_KV_FP8);
            const size_t rb = maya::kv::GpuStore::elem_bytes_for(fmt, static_cast<uint32_t>(KR));
            for (int32_t t = 0; t < a.T; ++t) {
                const int32_t pos    = pos0 + t;
                const int32_t swa_lo = (a.N_SWA > 0 && pos + 1 > a.N_SWA) ? (pos + 1 - a.N_SWA) : 0;
                for (int32_t h = 0; h < a.H; ++h) {
                    const float *qh = a.x + (static_cast<size_t>(t) * a.H + h) * KR;
                    float *oh       = a.out + (static_cast<size_t>(t) * a.H + h) * a.KL;
                    bool has_m      = (a.w != nullptr);
                    float m         = has_m ? a.w[h] : -std::numeric_limits<float>::infinity();
                    float denom     = has_m ? 1.0f : 0.0f;
                    std::fill(oh, oh + a.KL, 0.0f);
                    for (int32_t j = swa_lo; j <= pos; ++j) {
                        const float *kr = nullptr;
                        if (a.kv_fmt == 0) {
                            kr = a.state + static_cast<size_t>(j) * KR;
                        } else {
                            const uint8_t *src = reinterpret_cast<const uint8_t *>(a.state) + static_cast<size_t>(j) * rb;
                            maya::kv::GpuStore::decode_row_host(fmt, static_cast<uint32_t>(KR), src, kdec.data());
                            kr = kdec.data();
                        }
                        double dot = 0.0;
                        for (int32_t i = 0; i < KR; ++i) dot += static_cast<double>(qh[i]) * static_cast<double>(kr[i]);
                        const float score = static_cast<float>(dot) * a.attn_scale;
                        float alpha = 1.0f, wj = 0.0f;
                        if (!has_m) {
                            m = score; denom = 1.0f; alpha = 0.0f; wj = 1.0f; has_m = true;
                        } else if (score > m) {
                            alpha = std::exp(m - score);
                            denom = denom * alpha + 1.0f;
                            m = score;
                            wj = 1.0f;
                        } else {
                            wj = std::exp(score - m);
                            denom += wj;
                        }
                        for (int32_t i = 0; i < a.KL; ++i) oh[i] = oh[i] * alpha + wj * kr[i];
                    }
                    const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
                    for (int32_t i = 0; i < a.KL; ++i) oh[i] *= inv_d;
                }
            }
            return;
        }
        case q4_hy4_sigmoid_mul: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) a.out[i] *= sigf(a.x[i]);
            return;
        }
        case q4_hy4_swiglu_clamp: {
            const size_t n = static_cast<size_t>(a.T) * static_cast<size_t>(a.E);
            for (size_t i = 0; i < n; ++i) {
                float gv = a.x[i], uv = a.x2[i];
                if (a.clamp_limit > 0.0f) {
                    gv = std::min(gv, a.clamp_limit);
                    uv = std::max(-a.clamp_limit, std::min(a.clamp_limit, uv));
                }
                a.out[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            return;
        }
        default:
            throw q4::error("CpuMultiDeviceOps: unsupported hy4_ext op " + std::to_string(a.op));
        }
    }

    void ik2_ext(const q4_launch &, const q4a_ik2 &a) override {
        if (a.op == q4_ik2_embed_norm && a.d_tok != nullptr) {
            const int32_t tok = a.d_tok[0];
            const uint8_t *rp = a.w_d.data + static_cast<size_t>(tok) * a.w_d.row_bytes;
            if (a.w_d.type == q4::T_F32) {
                std::memcpy(a.out, rp, static_cast<size_t>(a.E) * sizeof(float));
            } else {
                q4::dequantize_row(a.w_d.type, rp, a.out, static_cast<int64_t>(a.E));
            }
            return;
        }
        throw q4::error("CpuMultiDeviceOps: unsupported ik2_ext op");
    }

    bool argmax_rows(const q4_launch &, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *, int32_t *out_dev) override {
        for (int32_t r = 0; r < n_rows; ++r) {
            const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
            int32_t best = 0;
            float mx = row[0];
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (!std::isfinite(row[v])) {
                    best = -1;
                    break;
                }
                if (row[v] > mx) {
                    mx = row[v];
                    best = v;
                }
            }
            out_dev[r] = best;
        }
        return true;
    }

    void quant_q8(const q4_launch &, const q4a_mm &) override {}
    void norm(const q4_launch &, const q4a_norm &) override {}
    void rope(const q4_launch &, const q4a_rope &) override {}
    void steer(const q4_launch &, const q4a_steer &) override {}
    void hc_up_mix(const q4_launch &, const q4a_hc &) override {}
    void hc_combine(const q4_launch &, const q4a_hc &) override {}
    void router(const q4_launch &, const q4a_router &) override {}
    void moe_count(const q4_launch &, const q4a_moe &) override {}
    void moe_scan(const q4_launch &, const q4a_moe &) override {}
    void moe_fill(const q4_launch &, const q4a_moe &) override {}
    void moe_up(const q4_launch &, const q4a_moe &) override {}
    void moe_down(const q4_launch &, const q4a_moe &) override {}
    void attn_prep(const q4_launch &, const q4a_attn_prep &) override {}
    void qsa_pool(const q4_launch &, const q4a_qsa &) override {}
    void qsa_score(const q4_launch &, const q4a_qsa &) override {}
    void qsa_topk(const q4_launch &, const q4a_qsa &) override {}
    void attn(const q4_launch &, const q4a_attn &) override {}
    void attn_merge(const q4_launch &, const q4a_attn &) override {}
    void gdn_conv(const q4_launch &, const q4a_gdn &) override {}
    void gdn_prep(const q4_launch &, const q4a_gdn &) override {}
    void gdn_scan(const q4_launch &, const q4a_gdn &) override {}
    void gdn_wy(const q4_launch &, const q4a_gdn &) override {}
    void gdn_out(const q4_launch &, const q4a_gdn &) override {}
    void ple_gate(const q4_launch &, const q4a_ple &) override {}
    void ple_conv(const q4_launch &, const q4a_ple &) override {}
    void embed(const q4_launch &, const q4a_head &) override {}
    void mtp_in(const q4_launch &, const q4a_head &) override {}
    void draft_pick(const q4_launch &, const q4a_head &) override {}
    void decode_rows(const q4_launch &, const q4a_mm &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}

    int64_t live_allocs     = 0;
    uint64_t peer_copies    = 0;
    uint64_t peer_bytes     = 0;
    uint64_t events_recorded = 0;
    uint64_t events_waited   = 0;
    size_t live_events() const {
        std::lock_guard<std::mutex> lk(mu_);
        return live_events_.size();
    }

private:
    std::vector<q4_dev_info> infos_;
    mutable std::mutex mu_;
    std::unordered_map<void *, std::pair<int, q4_mem>> allocs_;
    std::unordered_map<int, int> live_events_;
    int next_ev_ = 1;
};

// -----------------------------------------------------------------------------
// Build tiny 4-layer dense YOCO hy4 GGUF (layers 2 & 3 share KV from layer 1)
// -----------------------------------------------------------------------------
std::string build_tiny_hy4_yoco_gguf(const ScopedTempDir &dir) {
    const uint32_t NL = 4, E = 32, NFF = 48, HC = 2, V = 48;
    const uint32_t QR = 16, KL = 16, R = 8, NOPE = 8, KM = NOPE + R, VM = 16, H = 2;
    const uint32_t N_SWA = 64;

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.nextn_predict_layers", 0);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", NL);
    kv.u32("hy_v4_flash.expert_count", 4);
    kv.u32("hy_v4_flash.expert_used_count", 2);
    kv.u32("hy_v4_flash.expert_feed_forward_length", 32);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", E);
    kv.f32("hy_v4_flash.expert_weights_scale", 1.0f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_array("hy_v4_flash.attention.head_count", {H, H, H, H});
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", {1, 1, 1, 1});
    kv.bool_array("hy_v4_flash.attention.indexer.types", {0, 0, 0, 0});
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    // YOCO cross-layer KV sharing: layers [2, 4) consume KV produced by layer 1.
    kv.u32("hy_v4_flash.attention.yoco_split_layer", 2);

    std::vector<TensorDef> ts;
    ts.push_back(make_f32_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_f32_tensor("output.weight", {E, V}));
    ts.push_back(make_f32_tensor("output_norm.weight", {E}));
    ts.push_back(make_f32_tensor("output_hc_fn.weight", {static_cast<int64_t>(HC * E), HC}));
    ts.push_back(make_f32_tensor("output_hc_base.weight", {HC}));
    ts.push_back(make_f32_tensor("output_hc_scale.weight", {1}));

    const int64_t KR = static_cast<int64_t>(KL + R);
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_f32_tensor(p + "hc_attn_fn.weight", {static_cast<int64_t>(HC * E), static_cast<int64_t>(2 * HC)}));
        ts.push_back(make_f32_tensor(p + "hc_attn_base.weight", {static_cast<int64_t>(2 * HC)}));
        ts.push_back(make_f32_tensor(p + "hc_attn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_attention_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_fn.weight", {static_cast<int64_t>(HC * E), static_cast<int64_t>(2 * HC)}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_base.weight", {static_cast<int64_t>(2 * HC)}));
        ts.push_back(make_f32_tensor(p + "hc_ffn_scale.weight", {2}));
        ts.push_back(make_f32_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "post_ffw_norm.weight", {E}));
        ts.push_back(make_f32_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_f32_tensor(p + "attn_q_b.weight", {QR, static_cast<int64_t>(H * KM)}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_mqa.weight", {E, KR}));
        ts.push_back(make_f32_tensor(p + "attn_kv_a_norm.weight", {KL}));
        ts.push_back(make_f32_tensor(p + "attn_k_b.weight", {NOPE, KL, H}));
        ts.push_back(make_f32_tensor(p + "attn_v_b.weight", {KL, VM, H}));
        ts.push_back(make_f32_tensor(p + "attn_gate.weight", {E, static_cast<int64_t>(H * VM)}));
        ts.push_back(make_f32_tensor(p + "attn_sinks.weight", {H}));
        ts.push_back(make_f32_tensor(p + "attn_output.weight", {static_cast<int64_t>(H * VM), E}));
        ts.push_back(make_f32_tensor(p + "ffn_gate.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_up.weight", {E, NFF}));
        ts.push_back(make_f32_tensor(p + "ffn_down.weight", {NFF, E}));
    }

    const std::string path = dir.file("hy4_yoco_tiny.gguf");
    write_bytes_file(path, make_gguf(kv, ts));
    return path;
}

// -----------------------------------------------------------------------------
// Suite 1: Live Asymmetric Lead+Helper Planning across all 6 in-scope models
// -----------------------------------------------------------------------------
void test_lead_helper_planning_all_6_models() {
    using namespace maya::exec;
    const uint64_t GiB = 1ull << 30;
    const uint64_t MiB = 1ull << 20;

    auto make_3090 = [&](int idx) {
        DeviceBudget b{};
        b.device_index = idx;
        b.usable_vram  = 22 * GiB;
        b.bw_gbps      = 936.0;
        b.n_cu         = 82;
        b.speed_score  = 936.0 * std::pow(82.0 * 1.7e6, 0.25);
        b.integrated   = false;
        b.arch         = "sm_86";
        b.name         = "NVIDIA GeForce RTX 3090";
        return b;
    };
    auto make_5060ti = [&](int idx) {
        DeviceBudget b{};
        b.device_index = idx;
        b.usable_vram  = 14 * GiB;
        b.bw_gbps      = 448.0;
        b.n_cu         = 36;
        b.speed_score  = 448.0 * std::pow(36.0 * 2.5e6, 0.25);
        b.integrated   = false;
        b.arch         = "sm_120";
        b.name         = "NVIDIA GeForce RTX 5060 Ti";
        return b;
    };

    struct ModelSpec {
        const char *id;
        uint32_t n_layer;
        uint64_t layer_mib;
        bool paired_moe;
    };
    const ModelSpec models[6] = {
        {"qwen4moe",  48, 520, false},
        {"ik2",       48, 420, false},
        {"nemochonk", 72, 650, true},
        {"glm53",     40, 750, false},
        {"ds4",       40, 820, false},
        {"hy4",       42, 780, false},
    };

    for (const auto &ms : models) {
        for (int n_helpers : {1, 2, 4, 8}) {
            std::vector<DeviceBudget> devs;
            devs.push_back(make_3090(0));
            for (int h = 0; h < n_helpers; ++h) devs.push_back(make_5060ti(h + 1));

            LayerSplitInput in{};
            in.n_layer     = ms.n_layer;
            in.embed_bytes = 512 * MiB;
            in.head_bytes  = 512 * MiB;
            in.layer_bytes.assign(ms.n_layer, ms.layer_mib * MiB);
            in.atomic_with_prev.assign(ms.n_layer, 0u);
            if (ms.paired_moe) {
                for (uint32_t il = 1; il < ms.n_layer; il += 2u) in.atomic_with_prev[il] = 1u;
            }

            const LeadHelperPlan plan = plan_lead_helper_split(devs, in, ms.id, /*ds4_rhelper_tp_override=*/0);
            require(plan.active, std::string(ms.id) + " must activate LeadHelper on mixed 3090+5060Ti");
            require(plan.lead_rank == 0 && plan.stage_order[0] == 0, std::string(ms.id) + " Lead must be RTX 3090");
            require(plan.lm_head_on_lead, std::string(ms.id) + " must keep embed+LM head on Lead");
            require(plan.layer_plan.tp.check().empty(), std::string(ms.id) + " invalid tp_plan");
            require(plan.summary.find("lead=gpu0:") != std::string::npos &&
                        plan.summary.find("embed+head+kv") != std::string::npos,
                    std::string(ms.id) + " inaccurate split_summary_: " + plan.summary);

            // Lead (936 GB/s, 22 GiB) must hold strictly more layers than each individual 5060 Ti (448 GB/s, 14 GiB).
            const uint64_t lead_l = plan.layer_plan.tp.shards[0].count();
            const uint64_t h0_l   = plan.layer_plan.tp.shards[1].count();
            require(lead_l > h0_l, std::string(ms.id) + " Lead layers (" + std::to_string(lead_l) +
                                       ") should exceed single 5060 Ti (" + std::to_string(h0_l) + ")");

            // Paired MoE slots must never split across stage boundaries.
            if (ms.paired_moe) {
                for (const auto &sh : plan.layer_plan.tp.shards) {
                    if (sh.begin < ms.n_layer) {
                        require(in.atomic_with_prev[static_cast<size_t>(sh.begin)] == 0u,
                                "nemochonk atomic paired MoE slot split across stages");
                    }
                }
            }
        }
    }

    // Reversed input order {5060Ti, 3090} must still promote RTX 3090 to stage 0 (Lead).
    {
        std::vector<DeviceBudget> rev = {make_5060ti(0), make_3090(1)};
        LayerSplitInput in{};
        in.n_layer = 32;
        in.embed_bytes = 512 * MiB;
        in.head_bytes  = 512 * MiB;
        in.layer_bytes.assign(32, 512 * MiB);
        const LeadHelperPlan p = plan_lead_helper_split(rev, in, "hy4", 0);
        require(p.active && p.lead_rank == 1 && p.stage_order[0] == 1 && p.stage_order[1] == 0,
                "reversed rig must still place RTX 3090 as stage 0 Lead");
    }

    // Low-level maya::multigpu::plan_lead_helper_layer_split check.
    {
        const std::vector<maya::multigpu::device_profile> profs = {
            {0, 22 * GiB, 2.0}, {1, 14 * GiB, 1.0}, {2, 14 * GiB, 1.0},
        };
        const auto tp = maya::multigpu::plan_lead_helper_layer_split(profs, 42, 700 * MiB, 1 * GiB);
        require(tp.check().empty() && tp.shards[0].count() > tp.shards[1].count(),
                "plan_lead_helper_layer_split VRAM+BW weighting");
    }

    std::cout << "  PASS  lead_helper_planning   all 6 models (qwen4moe/ik2/nemochonk/glm53/ds4/hy4) x 1..8 helpers\n";
}

// -----------------------------------------------------------------------------
// Suite 2: ds4 MAYA_DS4_RHELPER_TP Routing Matrix (0, 1=auto, 2..8, fail-closed)
// -----------------------------------------------------------------------------
void test_ds4_rhelper_tp_routing() {
    using namespace maya::exec;
    const uint64_t GiB = 1ull << 30;
    const uint64_t MiB = 1ull << 20;

    auto make_dev = [&](int idx, uint64_t vram_gb, double bw, int cu, const char *arch) {
        DeviceBudget b{};
        b.device_index = idx;
        b.usable_vram  = vram_gb * GiB;
        b.bw_gbps      = bw;
        b.n_cu         = cu;
        b.speed_score  = bw * std::pow(static_cast<double>(cu) * 2.0e6, 0.25);
        b.arch         = arch;
        return b;
    };

    // Env parser checks
    bool inv = false;
    require(parse_ds4_rhelper_tp_env(nullptr, &inv) == 0 && !inv, "parse nullptr");
    require(parse_ds4_rhelper_tp_env("0", &inv) == 0 && !inv, "parse 0");
    require(parse_ds4_rhelper_tp_env("off", &inv) == 0 && !inv, "parse off");
    require(parse_ds4_rhelper_tp_env("1", &inv) == 1 && !inv, "parse 1");
    require(parse_ds4_rhelper_tp_env("auto", &inv) == 1 && !inv, "parse auto");
    for (int d = 2; d <= 8; ++d) {
        const std::string s = std::to_string(d);
        require(parse_ds4_rhelper_tp_env(s.c_str(), &inv) == d && !inv, "parse " + s);
    }
    require(parse_ds4_rhelper_tp_env("9", &inv) == 0 && inv, "parse 9 must fail closed");
    require(parse_ds4_rhelper_tp_env("bogus", &inv) == 0 && inv, "parse bogus must fail closed");

    // 1x RTX 3090 + 8x RTX 5060 Ti
    std::vector<DeviceBudget> rig9;
    rig9.push_back(make_dev(0, 22, 936.0, 82, "sm_86"));
    for (int i = 1; i <= 8; ++i) rig9.push_back(make_dev(i, 14, 448.0, 36, "sm_120"));

    LayerSplitInput ds4_in{};
    ds4_in.n_layer     = 40;
    ds4_in.embed_bytes = 512 * MiB;
    ds4_in.head_bytes  = 512 * MiB;
    ds4_in.layer_bytes.assign(40, 800 * MiB);

    // mode 0 = off
    {
        const auto p = plan_lead_helper_split(rig9, ds4_in, "ds4", 0);
        require(p.ds4_rhelper_tp.tp_degree == 0 && !p.ds4_rhelper_tp.fallback, "mode=0 off");
        require(p.stage_order.size() == 9u, "mode=0 keeps all 9 stages");
    }
    // mode 1 = auto -> selects all 8 homogeneous helpers as TP=8 while Lead stays stage 0
    {
        const auto p = plan_lead_helper_split(rig9, ds4_in, "ds4", 1);
        require(p.ds4_rhelper_tp.tp_degree == 8u && !p.ds4_rhelper_tp.fallback, "mode=1 auto TP=8");
        require(p.stage_order.size() == 2u && p.stage_order[0] == 0 && p.stage_order[1] == 1,
                "Lead remains stage 0, helper TP subgroup is stage 1");
        require(p.summary.find("ds4_rhelper_tp=8") != std::string::npos, "summary reports ds4_rhelper_tp=8");
    }
    // mode 2..8 explicit
    for (int deg : {2, 3, 4, 6, 8}) {
        const auto p = plan_lead_helper_split(rig9, ds4_in, "ds4", deg);
        require(p.ds4_rhelper_tp.tp_degree == static_cast<uint32_t>(deg) && !p.ds4_rhelper_tp.fallback,
                "explicit degree=" + std::to_string(deg));
        require(p.ds4_rhelper_tp.helper_tp_ranks.size() == static_cast<size_t>(deg), "rank count mismatch");
        require(p.stage_order[0] == 0, "Lead remains stage 0");
    }

    // Fail-closed fallback: 1x 3090 + 2x 5060 Ti requesting TP=4 -> deterministic fallback to tp_degree=0
    {
        std::vector<DeviceBudget> rig3 = {rig9[0], rig9[1], rig9[2]};
        const auto p = plan_lead_helper_split(rig3, ds4_in, "ds4", 4);
        require(p.ds4_rhelper_tp.tp_degree == 0u && p.ds4_rhelper_tp.fallback,
                "requesting TP=4 with only 2 homogeneous helpers must fail closed");
        require(p.stage_order.size() == 3u && p.stage_order[0] == 0, "fallback keeps standard Lead+Helper stages");
        require(p.summary.find("fallback") != std::string::npos, "summary records fail-closed fallback");
    }

    // Mixed helper arches (Lead sm_86 + 1x sm_89 + 2x sm_120): auto picks 2x sm_120; TP=3 fails closed.
    {
        std::vector<DeviceBudget> mixed = {
            make_dev(0, 22, 936.0, 82, "sm_86"),
            make_dev(1, 14, 504.0, 60, "sm_89"),
            make_dev(2, 14, 448.0, 36, "sm_120"),
            make_dev(3, 14, 448.0, 36, "sm_120"),
        };
        const auto p_auto = plan_lead_helper_split(mixed, ds4_in, "ds4", 1);
        require(p_auto.ds4_rhelper_tp.tp_degree == 2u && !p_auto.ds4_rhelper_tp.fallback, "mixed auto picks 2x sm_120");
        require(p_auto.ds4_rhelper_tp.helper_tp_ranks == std::vector<int>({2, 3}), "mixed auto ranks == {2,3}");

        const auto p_fb = plan_lead_helper_split(mixed, ds4_in, "ds4", 3);
        require(p_fb.ds4_rhelper_tp.tp_degree == 0u && p_fb.ds4_rhelper_tp.fallback, "mixed TP=3 fails closed");
    }

    std::cout << "  PASS  ds4_rhelper_tp_routing (0/auto/2..8 + mixed-arch subgroup + fail-closed fallback)\n";
}

// -----------------------------------------------------------------------------
// Suite 3: GpuStore::stage_remote_slice_from across F32/F16/FP8 (24ff33f79)
// -----------------------------------------------------------------------------
void test_gpu_store_remote_yoco_slice_staging() {
    using namespace maya::kv;
    std::vector<q4_dev_info> infos(2);
    infos[0].index = 0; infos[0].backend = "cpu_emu"; infos[0].name = "Lead"; infos[0].mem_total = 24ull << 30; infos[0].mem_free = 22ull << 30;
    infos[1].index = 1; infos[1].backend = "cpu_emu"; infos[1].name = "Helper"; infos[1].mem_total = 16ull << 30; infos[1].mem_free = 14ull << 30;
    CpuMultiDeviceOps ops(infos);

    const uint32_t elems = 32;
    for (maya_kv_format fmt : {MAYA_KV_F32, MAYA_KV_F16, MAYA_KV_FP8}) {
        GpuStore prod, cons;
        prod.configure(fmt, elems, 64u);
        cons.configure(fmt, elems, 64u);
        const q4_launch l0{0, q4_queue_compute, {}};
        const q4_launch l1{1, q4_queue_compute, {}};
        prod.ensure_capacity(ops, 0, l0, 512u, 0u);
        cons.ensure_capacity(ops, 1, l1, 512u, 0u);
        cons.clear(ops, l1);

        const size_t rb = prod.row_bytes();
        std::vector<uint8_t> src_bytes(512u * rb);
        for (uint32_t r = 0; r < 512u; ++r) {
            std::vector<float> f(elems);
            for (uint32_t j = 0; j < elems; ++j) f[j] = static_cast<float>(unit_of(0x24ff33f79ull + r, j));
            GpuStore::encode_row_host(fmt, elems, f.data(), src_bytes.data() + static_cast<size_t>(r) * rb);
        }
        prod.upload_row_range(ops, l0, 0u, 512u, src_bytes.data());

        // Stage two odd halves covering [0..255) and [255..511) using stage_remote_slice_from + event sync.
        int ev_a = -1, ev_b = -1;
        cons.stage_remote_slice_from(ops, 1, prod, 0, 0u, 255u, &ev_a);
        require(ev_a >= 0, "expected valid sync event for half A");
        ops.event_wait(l1, ev_a);
        ops.event_free(ev_a);

        cons.stage_remote_slice_from(ops, 1, prod, 0, 255u, 256u, &ev_b);
        require(ev_b >= 0, "expected valid sync event for half B");
        ops.event_wait(l1, ev_b);
        ops.event_free(ev_b);

        std::vector<uint8_t> got(511u * rb);
        cons.download_row_range(ops, l1, 0u, 511u, got.data());
        require(std::memcmp(got.data(), src_bytes.data(), 511u * rb) == 0,
                std::string("GpuStore::stage_remote_slice_from mismatch for ") + GpuStore::format_name(fmt));

        prod.release(ops, 0);
        cons.release(ops, 1);
    }
    require(ops.live_allocs == 0 && ops.live_events() == 0, "GpuStore remote YOCO slice staging leaked");
    std::cout << "  PASS  gpu_store_remote_yoco  F32/F16/FP8 split-chunk (255+256=511) bit-exact + leaks=0\n";
}

// -----------------------------------------------------------------------------
// Suite 4: Live Half-Chunk Ping-Pong Odd-T Parity + YOCO Remote KV Staging (hy4)
// -----------------------------------------------------------------------------
void test_live_ping_pong_and_yoco_kv_staging_parity() {
    // 4a. Half-chunk split math for odd T = {1, 7, 31, 33, 65, 511}.
    for (uint32_t T : {1u, 7u, 31u, 33u, 64u, 65u, 511u}) {
        const auto sp64 = maya::multigpu::plan_half_chunk_split(T, 2u, 64u);
        require(sp64.first + sp64.second == T, "half_chunk_split sum mismatch");
        require(sp64.overlapped == (T >= 64u), "half_chunk_split threshold mismatch for T=" + std::to_string(T));
        const auto sp2 = maya::multigpu::plan_half_chunk_split(T, 2u, 2u);
        require(sp2.first + sp2.second == T, "forced half_chunk_split sum mismatch");
        require(sp2.overlapped == (T >= 2u), "T=1 must never split");
    }

    // 4b. Live gpu_model Lead+Helper (Lead=[0,2) with embed+head, Helper=[2,4) consuming YOCO KV from layer 1)
    //     vs single-GPU unsplit gpu_model AND vs cpu_model across T = {1, 7, 31, 33, 65, 511}!
    ScopedTempDir dir("maya_h22_yoco");
    const std::string gguf_path = build_tiny_hy4_yoco_gguf(dir);
    auto source = maya::loader::gguf_source::open(gguf_path);
    auto registry = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = source->architecture().c_str();
    auto module = registry.select(view);
    auto files  = maya::loader::make_model_files(*source);
    auto inst   = maya::loader::create(module, nullptr, &files->files);
    auto geom   = maya::loader::read_geometry(*source);
    maya::loader::role_binder binder(*source, files->files.n_layer);
    require(binder.bind(module, inst.get(), geom) == 0, "bind hy4 yoco failed: " + binder.error());

    std::vector<q4_dev_info> infos(2);
    infos[0].index = 0; infos[0].backend = "cpu_emu"; infos[0].name = "RTX 3090"; infos[0].arch = "sm_86";
    infos[0].n_cu = 82; infos[0].measured_bw_gbps = 936.0; infos[0].mem_total = 24ull << 30; infos[0].mem_free = 22ull << 30;
    infos[1].index = 1; infos[1].backend = "cpu_emu"; infos[1].name = "RTX 5060 Ti"; infos[1].arch = "sm_120";
    infos[1].n_cu = 36; infos[1].measured_bw_gbps = 448.0; infos[1].mem_total = 16ull << 30; infos[1].mem_free = 14ull << 30;

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    CpuMultiDeviceOps ops(infos);

    double worst_abs_vs_gpu = 0.0;
    double worst_abs_vs_cpu = 0.0;
    uint64_t ping_pong_hits = 0;
    uint64_t yoco_stages    = 0;

    {
        maya::e2e::cpu_model ref_cpu(module, inst.get(), *source, binder, files->files.n_layer, geom);
        maya::e2e::gpu_model ref_gpu(module, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, true);

        maya::e2e::gpu_model lead(module, inst.get(), *source, binder, files->files.n_layer, geom, ops, 0, true);
        maya::e2e::gpu_model helper(module, inst.get(), *source, binder, files->files.n_layer, geom, ops, 1, true);
        // Lead holds layers [0, 2) + embeddings + LM head; Helper holds YOCO cross-decoder layers [2, 4).
        lead.set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/false, /*holds_lm_head=*/true);
        helper.set_stage_roles(2u, 4u, /*is_first=*/false, /*is_last=*/true, /*holds_lm_head=*/false);

        const std::vector<maya::e2e::gpu_model *> stages = {&lead, &helper};
        const std::vector<int> stage_devs                = {0, 1};

        for (uint32_t T : {1u, 7u, 31u, 33u, 65u, 511u}) {
            ref_cpu.reset();
            ref_gpu.reset();
            lead.reset();
            helper.reset();

            std::vector<uint32_t> toks(T);
            for (uint32_t i = 0; i < T; ++i) toks[i] = (i * 17u + 5u) % 48u;

            const std::vector<float> lc = ref_cpu.forward(toks.data(), T);
            const std::vector<float> lg = ref_gpu.forward(toks.data(), T);

            maya::e2e::multi_stage_exec_options mopt{};
            mopt.ping_pong_min_tokens = 64u;
            mopt.lm_head_on_lead      = true;
            mopt.sync_yoco_kv         = true;
            maya::e2e::multi_stage_exec_stats mstat{};
            std::vector<float> llh;
            maya::e2e::run_multistage_step(ops, stages, stage_devs, toks.data(), T,
                                           /*want_argmax=*/false, /*want_logits=*/true, nullptr, &llh, mopt, &mstat);

            const double d_gpu = max_abs_diff(llh, lg);
            const double d_cpu = max_abs_diff(llh, lc);
            worst_abs_vs_gpu   = std::max(worst_abs_vs_gpu, d_gpu);
            worst_abs_vs_cpu   = std::max(worst_abs_vs_cpu, d_cpu);
            require(d_gpu <= 1e-5, "T=" + std::to_string(T) + " Lead+Helper vs single-GPU max_abs=" + std::to_string(d_gpu));
            require(d_cpu <= 1e-5, "T=" + std::to_string(T) + " Lead+Helper vs CPU max_abs=" + std::to_string(d_cpu));
            require(argmax_of(llh) == argmax_of(lg) && argmax_of(llh) == argmax_of(lc),
                    "T=" + std::to_string(T) + " argmax mismatch");
            require(mstat.yoco_kv_slices_staged >= (T >= 64u ? 2u : 1u) && mstat.yoco_kv_bytes_staged > 0u,
                    "T=" + std::to_string(T) + " expected remote YOCO KV staging");
            if (T >= 64u) {
                require(mstat.used_ping_pong && mstat.half_a_tokens == T / 2u && mstat.half_b_tokens == T - T / 2u,
                        "T=" + std::to_string(T) + " expected half-chunk ping-pong");
                require(mstat.events_recorded >= 2u, "expected non-blocking event handoffs");
                ++ping_pong_hits;
            } else {
                require(!mstat.used_ping_pong, "T=" + std::to_string(T) + " < 64 should use sequential unsplit path");
            }
            yoco_stages += mstat.yoco_kv_slices_staged;

            // Follow with a T=1 decode step to verify KV state continuity after prefill/ping-pong!
            const uint32_t next_tok = argmax_of(llh);
            const std::vector<float> lg1 = ref_gpu.forward(&next_tok, 1u);
            std::vector<float> llh1;
            uint32_t am1 = 0;
            maya::e2e::run_multistage_step(ops, stages, stage_devs, &next_tok, 1u,
                                           /*want_argmax=*/true, /*want_logits=*/true, &am1, &llh1, mopt, &mstat);
            const double d_dec = max_abs_diff(llh1, lg1);
            require(d_dec <= 1e-5 && am1 == argmax_of(lg1),
                    "post-prefill T=1 decode parity failed after T=" + std::to_string(T) + " d=" + std::to_string(d_dec));
        }

        // Also test forced half-chunk ping-pong on small odd T=7 (3+4) and T=33 (16+17).
        for (uint32_t T : {7u, 33u}) {
            ref_gpu.reset();
            lead.reset();
            helper.reset();
            std::vector<uint32_t> toks(T);
            for (uint32_t i = 0; i < T; ++i) toks[i] = (i * 11u + 3u) % 48u;
            const std::vector<float> lg = ref_gpu.forward(toks.data(), T);
            maya::e2e::multi_stage_exec_options mopt{};
            mopt.ping_pong_min_tokens = 2u;
            mopt.lm_head_on_lead      = true;
            mopt.sync_yoco_kv         = true;
            maya::e2e::multi_stage_exec_stats mstat{};
            std::vector<float> llh;
            maya::e2e::run_multistage_step(ops, stages, stage_devs, toks.data(), T, false, true, nullptr, &llh, mopt, &mstat);
            require(mstat.used_ping_pong && mstat.half_a_tokens == T / 2u && mstat.half_b_tokens == T - T / 2u,
                    "forced odd-T ping-pong split");
            require(max_abs_diff(llh, lg) <= 1e-5, "forced odd-T ping-pong parity failed");
        }

        // NEGATIVE CONTROL (24ff33f79 invariant): skipping remote YOCO KV staging must diverge!
        {
            ref_gpu.reset();
            lead.reset();
            helper.reset();
            std::vector<uint32_t> toks(65u);
            for (uint32_t i = 0; i < 65u; ++i) toks[i] = (i * 13u + 1u) % 48u;
            const std::vector<float> lg = ref_gpu.forward(toks.data(), 65u);
            maya::e2e::multi_stage_exec_options bad_opt{};
            bad_opt.ping_pong_min_tokens = 64u;
            bad_opt.lm_head_on_lead      = true;
            bad_opt.sync_yoco_kv         = false;  // intentionally omit remote YOCO KV staging
            std::vector<float> lbad;
            maya::e2e::run_multistage_step(ops, stages, stage_devs, toks.data(), 65u, false, true, nullptr, &lbad, bad_opt);
            const double d_bad = max_abs_diff(lbad, lg);
            require(d_bad > 1e-3, "negative control failed: omitting YOCO KV staging should read stale/zero KV (d=" +
                                      std::to_string(d_bad) + ")");
        }

        require(lead.stats().ping_pong_chunks >= 4u && helper.stats().yoco_kv_stages >= 8u,
                "gpu_model telemetry must record ping-pong chunks and YOCO KV stages");
    }

    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "gpu_model leaked device allocations");
    require(ops.live_allocs == 0 && ops.live_events() == 0, "CpuMultiDeviceOps leaked allocs or events");

    std::cout << "  PASS  ping_pong_yoco_parity  T={1,7,31,33,65,511} max_abs_gpu=" << std::scientific
              << std::setprecision(2) << worst_abs_vs_gpu << " max_abs_cpu=" << worst_abs_vs_cpu
              << " ping_pong_chunks=" << ping_pong_hits << " yoco_stages=" << yoco_stages
              << " events=" << ops.events_recorded << " leaks=0\n";
}

// -----------------------------------------------------------------------------
// Suite 5: Live ds4 MAYA_DS4_RHELPER_TP Helper Subgroup MoE Execution Parity
// -----------------------------------------------------------------------------
void test_ds4_helper_tp_moe_parity() {
    using namespace maya::exec;
    std::vector<q4_dev_info> infos(3);
    infos[0].index = 0; infos[0].backend = "cpu_emu"; infos[0].name = "RTX 3090";    infos[0].arch = "sm_86";
    infos[1].index = 1; infos[1].backend = "cpu_emu"; infos[1].name = "RTX 5060 Ti"; infos[1].arch = "sm_120";
    infos[2].index = 2; infos[2].backend = "cpu_emu"; infos[2].name = "RTX 5060 Ti"; infos[2].arch = "sm_120";
    CpuMultiDeviceOps ops(infos);

    const int E = 64, NFF = 32, NE = 8, K = 2, T = 5;
    const uint64_t up_rb = static_cast<uint64_t>(E) * sizeof(float);
    const uint64_t dn_rb = static_cast<uint64_t>(NFF) * sizeof(float);
    std::vector<float> hgate(static_cast<size_t>(NE) * NFF * E);
    std::vector<float> hup(static_cast<size_t>(NE) * NFF * E);
    std::vector<float> hdn(static_cast<size_t>(NE) * E * NFF);
    for (size_t i = 0; i < hgate.size(); ++i) {
        hgate[i] = static_cast<float>(0.25 * unit_of(0x44533401ull, i));
        hup[i]   = static_cast<float>(0.25 * unit_of(0x44533402ull, i));
    }
    for (size_t i = 0; i < hdn.size(); ++i) hdn[i] = static_cast<float>(0.25 * unit_of(0x44533403ull, i));
    std::vector<float> hx(static_cast<size_t>(T) * E);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = static_cast<float>(0.5 * unit_of(0x44533404ull, i));
    const int32_t sel[T * K] = {0, 5, 1, 6, 2, 7, 3, 4, 0, 7};
    const float   wts[T * K] = {0.6f, 0.4f, 0.55f, 0.45f, 0.7f, 0.3f, 0.5f, 0.5f, 0.65f, 0.35f};

    std::vector<uint64_t> eb(NE, 1ull);
    const auto ep1 = maya::multigpu::plan_expert_parallel(1u, eb.data(), NE, nullptr);
    const auto ep2 = maya::multigpu::plan_expert_parallel(2u, eb.data(), NE, nullptr);

    {
        TpMoELayer moe_ref(ops, {0}, ep1, 0, q4::T_F32, E, NFF, /*repeatable=*/true, /*swiglu_limit=*/10.0f);
        moe_ref.upload_experts(reinterpret_cast<const uint8_t *>(hgate.data()),
                               reinterpret_cast<const uint8_t *>(hup.data()),
                               reinterpret_cast<const uint8_t *>(hdn.data()), up_rb, dn_rb);

        // Helper TP=2 subgroup on devices {1, 2} (Lead=0 stays stage 0).
        TpMoELayer moe_helper_tp(ops, {1, 2}, ep2, 0, q4::T_F32, E, NFF, /*repeatable=*/true, /*swiglu_limit=*/10.0f);
        moe_helper_tp.upload_experts(reinterpret_cast<const uint8_t *>(hgate.data()),
                                     reinterpret_cast<const uint8_t *>(hup.data()),
                                     reinterpret_cast<const uint8_t *>(hdn.data()), up_rb, dn_rb);

        // Verify 1/2 VRAM sharding per helper GPU.
        require(moe_helper_tp.rank_vram_bytes(0) == moe_ref.rank_vram_bytes(0) / 2u &&
                    moe_helper_tp.rank_vram_bytes(1) == moe_ref.rank_vram_bytes(0) / 2u,
                "ds4 helper TP=2 must shard MoE expert VRAM 1/2 per helper");

        void *dx0 = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dy0 = ops.alloc(0, hx.size() * sizeof(float), q4_mem::device);
        void *dx1 = ops.alloc(1, hx.size() * sizeof(float), q4_mem::device);
        void *dy1 = ops.alloc(1, hx.size() * sizeof(float), q4_mem::device);
        ops.copy(q4_launch{0, q4_queue_compute, {}}, dx0, hx.data(), hx.size() * sizeof(float));
        ops.copy(q4_launch{1, q4_queue_compute, {}}, dx1, hx.data(), hx.size() * sizeof(float));

        moe_ref.forward(static_cast<const float *>(dx0), T, K, sel, wts, static_cast<float *>(dy0));
        moe_helper_tp.forward(static_cast<const float *>(dx1), T, K, sel, wts, static_cast<float *>(dy1));

        std::vector<float> out_ref(hx.size()), out_tp(hx.size());
        ops.copy(q4_launch{0, q4_queue_compute, {}}, out_ref.data(), dy0, hx.size() * sizeof(float));
        ops.copy(q4_launch{1, q4_queue_compute, {}}, out_tp.data(), dy1, hx.size() * sizeof(float));

        const double d = max_abs_diff(out_tp, out_ref);
        require(d <= 1e-5, "ds4 helper TP=2 MoE parity mismatch: d=" + std::to_string(d));

        ops.release(0, dx0, q4_mem::device);
        ops.release(0, dy0, q4_mem::device);
        ops.release(1, dx1, q4_mem::device);
        ops.release(1, dy1, q4_mem::device);
    }

    require(ops.live_allocs == 0 && ops.live_events() == 0, "ds4 helper TP=2 MoE leaked");
    std::cout << "  PASS  ds4_helper_tp_moe      Helper TP={1,2} clamped-SwiGLU MoE 1/2 VRAM + max_abs<=1e-5 + leaks=0\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_h22_lead_helper_live:\n";
        test_lead_helper_planning_all_6_models();
        test_ds4_rhelper_tp_routing();
        test_gpu_store_remote_yoco_slice_staging();
        test_live_ping_pong_and_yoco_kv_staging_parity();
        test_ds4_helper_tp_moe_parity();
        std::cout << "q4_h22_lead_helper_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
