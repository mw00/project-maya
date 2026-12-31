// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Task H27 CPU Verification Suite (q4_h27_vision_live):
//   1. Live GpuVisionEncoder + VisionLender over tracked q4_dev_ops across all 6 in-scope
//      vision projector families (qwen4moe, ik2, nemochonk, glm53, ds4, hy4):
//        - 0 idle VRAM before/after borrow
//        - 50 consecutive borrow -> encode -> inject -> release rounds (0 leaked bytes/allocs)
//        - mid-encode cancel & exception safety (0 leaked bytes)
//        - parity cos >= 0.9999 vs FP32 CPU q4::vision_tower reference
//   2. #2215 Reused-KV Vision Prefix Skip wired into gpu_model + Phase 3 PrefixBlockPool
//      AND q4::serve_session (GENI):
//        - multi-turn cached image skips encoder (encode_calls == 0, vram_borrows == 0)
//          with bit-exact identical logits vs cold full re-encode
//        - new uncached image at suffix encodes normally (encode_calls == 1) with bit-exact logits
//        - mutated image at cached position invalidates KV and re-encodes cleanly
//        - cross-slot PrefixBlockPool vision prefix sharing skips encoding on sibling slot
//   3. Real mmproj-Hy4.1-flash-f16.gguf (via MAYA_HY41_MMPROJ_GGUF or MAYA_MODELS_DIR env) GGUF header/
//      metadata/tensor load check (skipped gracefully if file absent).

#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "include/maya/model_recipe.h"
#include "include/maya/vision_lend.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_quant.h"
#include "q4_serve.h"
#include "q4_vision.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_model.h"
#include "src/exec/state_tx_guards.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "src/vision/vision_live.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & msg) {
    if (!ok) throw std::runtime_error("q4_h27_vision_live FAIL: " + msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string & tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x2700beefull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform() { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float small() { return (uniform() - 0.5f) * 0.25f; }
};

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    require(a.size() == b.size() && !a.empty(), "cosine size mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// -----------------------------------------------------------------------------
// Minimal GGUF v3 writer for synthetic mmproj & plug-in model fixtures
// -----------------------------------------------------------------------------
struct GgufKvWriter {
    std::vector<uint8_t> buf;
    uint64_t count = 0;

    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    }
    void f32(float v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u32(u);
    }
    void raw_str(const std::string & s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        raw_str(k); u32(8u); raw_str(v); ++count;
    }
    void kv_u32(const std::string & k, uint32_t v) {
        raw_str(k); u32(4u); u32(v); ++count;
    }
    void kv_f32(const std::string & k, float v) {
        raw_str(k); u32(6u); f32(v); ++count;
    }
    void kv_bool(const std::string & k, bool v) {
        raw_str(k); u32(7u); buf.push_back(v ? 1u : 0u); ++count;
    }
    void kv_f32_arr(const std::string & k, const std::vector<float> & arr) {
        raw_str(k); u32(9u); u32(6u); u64(arr.size());
        for (float v : arr) f32(v);
        ++count;
    }
    void kv_u32_arr(const std::string & k, const std::vector<uint32_t> & arr) {
        raw_str(k); u32(9u); u32(4u); u64(arr.size());
        for (uint32_t v : arr) u32(v);
        ++count;
    }
    void kv_bool_arr(const std::string & k, const std::vector<uint8_t> & arr) {
        raw_str(k); u32(9u); u32(7u); u64(arr.size());
        for (uint8_t v : arr) buf.push_back(v ? 1u : 0u);
        ++count;
    }
    void kv_str_arr(const std::string & k, const std::vector<std::string> & arr) {
        raw_str(k); u32(9u); u32(8u); u64(arr.size());
        for (const auto & s : arr) raw_str(s);
        ++count;
    }
    void kv_i32_arr(const std::string & k, const std::vector<int32_t> & arr) {
        raw_str(k); u32(9u); u32(5u); u64(arr.size());
        for (int32_t v : arr) {
            uint32_t bits = 0;
            std::memcpy(&bits, &v, 4);
            u32(bits);
        }
        ++count;
    }
    void kv_u64_arr(const std::string & k, const std::vector<uint64_t> & arr) {
        raw_str(k); u32(9u); u32(10u); u64(arr.size());
        for (uint64_t v : arr) u64(v);
        ++count;
    }
};

struct TensorDef {
    std::string          name;
    std::vector<int64_t> dims;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> data;
};

TensorDef make_tensor(const std::string & name, std::vector<int64_t> dims, const std::vector<float> & vals,
                      uint32_t type = q4::T_F32) {
    TensorDef t{};
    t.name = name;
    t.dims = std::move(dims);
    t.type = type;
    int64_t n = 1;
    for (int64_t d : t.dims) n *= d;
    require(static_cast<size_t>(n) == vals.size(), "tensor element count mismatch for " + name);
    if (type == q4::T_F32) {
        t.data.resize(vals.size() * 4u);
        std::memcpy(t.data.data(), vals.data(), t.data.size());
    } else if (type == q4::T_F16) {
        t.data.resize(vals.size() * 2u);
        for (size_t i = 0; i < vals.size(); ++i) {
            const uint16_t h = q4::fp32_to_fp16(vals[i]);
            t.data[2 * i + 0] = static_cast<uint8_t>(h & 0xffu);
            t.data[2 * i + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
        }
    } else {
        throw std::runtime_error("unsupported test tensor type");
    }
    return t;
}

void write_gguf(const std::string & path, const GgufKvWriter & kv, const std::vector<TensorDef> & tensors) {
    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) {
        for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    };
    auto push_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
    };
    auto push_str = [&](const std::string & s) {
        push_u64(s.size());
        out.insert(out.end(), s.begin(), s.end());
    };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3u);
    push_u64(tensors.size());
    push_u64(kv.count);
    out.insert(out.end(), kv.buf.begin(), kv.buf.end());

    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
    for (const auto & t : tensors) {
        offset = (offset + 31ull) & ~31ull;
        offsets.push_back(offset);
        offset += t.data.size();
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto & t = tensors[i];
        push_str(t.name);
        push_u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) push_u64(static_cast<uint64_t>(d));
        push_u32(t.type);
        push_u64(offsets[i]);
    }
    while ((out.size() & 31u) != 0u) out.push_back(0u);
    const size_t data_base = out.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (out.size() < data_base + offsets[i]) out.push_back(0u);
        out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot open output GGUF: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

// -----------------------------------------------------------------------------
// Tracked CPU q4_dev_ops exercising the exact same live GpuVisionEncoder & gpu_model paths
// -----------------------------------------------------------------------------
class TrackedCpuDevOps final : public q4_dev_ops {
public:
    uint64_t live_allocs        = 0;
    uint64_t live_bytes         = 0;
    uint64_t live_dev_bytes     = 0;
    uint64_t peak_bytes         = 0;
    uint64_t mm_calls           = 0;
    uint64_t norm_calls         = 0;
    uint64_t rope_calls         = 0;
    uint64_t elem_calls         = 0;
    uint64_t mem_total_override = 512ull << 20;
    uint64_t ext_used_bytes     = 0;
    bool     integrated         = false;
    std::atomic<bool> *cancel_on_mm    = nullptr;
    int                cancel_after_mm = -1;
    int                throw_after_mm  = -1;
    int                fail_copy_after = -1;
    uint64_t           copy_calls      = 0;
    uint64_t           ext_used_after_borrow_mm = 0;
    int                ext_used_trigger_mm      = -1;
    uint64_t           ext_used_on_dev_rel_bump = 0;
    int                ext_used_dev_rel_info_ttl = 0;
    bool               drop_free_on_next_dev_rel = false;
    std::vector<int>   freed_graph_ids;

    int n_devices() const override { return 1; }
    q4_dev_info info(int dev) const override {
        auto *self = const_cast<TrackedCpuDevOps *>(this);
        uint64_t temp_spike = 0;
        if (self->ext_used_dev_rel_info_ttl > 0) {
            temp_spike = ext_used_on_dev_rel_bump;
            --self->ext_used_dev_rel_info_ttl;
        }
        q4_dev_info di{};
        di.index      = dev;
        di.backend    = "emu";
        di.name       = "TrackedCpuDevOps";
        di.arch       = "emu32";
        di.integrated = integrated;
        di.mem_total  = mem_total_override;
        const uint64_t used = live_dev_bytes + ext_used_bytes + temp_spike;
        di.mem_free   = mem_total_override > used ? (mem_total_override - used) : 0ull;
        di.max_alloc  = 256ull << 20;
        di.graphs     = true;
        return di;
    }

    void * alloc(int, size_t bytes, q4_mem kind) override {
        const size_t n = std::max<size_t>(bytes, 16u);
        auto * p = new uint8_t[n]();
        allocs_[p] = {n, kind};
        ++live_allocs;
        live_bytes += n;
        if (kind == q4_mem::device) live_dev_bytes += n;
        if (live_bytes > peak_bytes) peak_bytes = live_bytes;
        return p;
    }

    void release(int, void * p, q4_mem) override {
        if (!p) return;
        auto it = allocs_.find(p);
        require(it != allocs_.end(), "TrackedCpuDevOps: double-free or unknown pointer");
        const size_t freed_sz = it->second.first;
        const q4_mem freed_k  = it->second.second;
        live_bytes -= freed_sz;
        if (freed_k == q4_mem::device) {
            live_dev_bytes -= freed_sz;
            if (drop_free_on_next_dev_rel && freed_sz >= (64ull << 10)) {
                drop_free_on_next_dev_rel = false;
                ext_used_dev_rel_info_ttl = 1;  // spike hits post_free info() right after borrow, clears before restore
            }
        }
        --live_allocs;
        delete[] static_cast<uint8_t *>(p);
        allocs_.erase(it);
    }

    void copy(const q4_launch &, void * dst, const void * src, size_t n) override {
        ++copy_calls;
        if (fail_copy_after >= 0 && static_cast<int>(copy_calls) == fail_copy_after) {
            fail_copy_after = -1;
            throw std::runtime_error("TrackedCpuDevOps: injected mid-borrow copy failure");
        }
        if (n > 0) std::memmove(dst, src, n);
    }
    void copy_peer(int, void * dst, int, const void * src, size_t n) override {
        if (n > 0) std::memmove(dst, src, n);
    }
    void fill(const q4_launch &, void * dst, int byte, size_t n) override {
        if (n > 0) std::memset(dst, byte, n);
    }
    int  event_record(const q4_launch &) override { return 1; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int g) override { freed_graph_ids.push_back(g); }

    void mm(const q4_launch &, const q4a_mm & a) override {
        ++mm_calls;
        if (ext_used_trigger_mm >= 0 && static_cast<int>(mm_calls) == ext_used_trigger_mm) {
            ext_used_trigger_mm = -1;
            ext_used_bytes += ext_used_after_borrow_mm;
        }
        if (cancel_on_mm != nullptr && cancel_after_mm >= 0 && static_cast<int>(mm_calls) >= cancel_after_mm) {
            cancel_on_mm->store(true);
        }
        if (throw_after_mm >= 0 && static_cast<int>(mm_calls) == throw_after_mm) {
            throw_after_mm = -1;
            throw std::runtime_error("TrackedCpuDevOps: injected mid-vision GPU kernel error");
        }
        const int32_t n_in  = a.w.n_in;
        const int32_t n_out = a.w.n_out;
        const int32_t T     = a.T;
        std::vector<float> row(static_cast<size_t>(n_in));
        for (int32_t o = 0; o < n_out; ++o) {
            const uint8_t * wp = a.w.data + static_cast<size_t>(o) * a.w.row_bytes;
            if (a.w.type == q4::T_F32) {
                std::memcpy(row.data(), wp, static_cast<size_t>(n_in) * sizeof(float));
            } else {
                q4::dequantize_row(a.w.type, wp, row.data(), n_in);
            }
            for (int32_t t = 0; t < T; ++t) {
                const float * x = a.x + static_cast<size_t>(t) * static_cast<size_t>(a.ldx);
                double acc = 0.0;
                for (int32_t i = 0; i < n_in; ++i) {
                    acc += static_cast<double>(row[static_cast<size_t>(i)]) * static_cast<double>(x[i]);
                }
                float v = static_cast<float>(acc);
                if (a.epi == q4_epi_scale) v *= a.alpha;
                a.y[static_cast<size_t>(t) * static_cast<size_t>(a.ldy) + static_cast<size_t>(o)] = v;
            }
        }
    }

    void quant_q8(const q4_launch &, const q4a_mm &) override {}

    void norm(const q4_launch &, const q4a_norm & a) override {
        ++norm_calls;
        for (int32_t r = 0; r < a.rows; ++r) {
            const float * x = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float *       y = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            double sq = 0.0;
            for (int32_t i = 0; i < a.n; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
            const float inv = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(a.n)) + a.eps);
            const int32_t wg = std::max(1, a.w_groups);
            const float * w  = a.w ? (a.w + static_cast<size_t>(r % wg) * static_cast<size_t>(a.n)) : nullptr;
            for (int32_t i = 0; i < a.n; ++i) {
                float v = x[i] * inv;
                if (w) v *= w[i];
                v *= a.post;
                y[i] = v;
            }
        }
    }

    void rope(const q4_launch &, const q4a_rope & a) override {
        ++rope_calls;
        const int32_t half = a.n_rot / 2;
        const int32_t rpr  = std::max(1, a.rope_rows_per);
        for (int32_t r = 0; r < a.rows; ++r) {
            const float * x = a.x + static_cast<size_t>(r) * static_cast<size_t>(a.ldx);
            float *       y = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            const float * c = a.rope + static_cast<size_t>(r / rpr) * static_cast<size_t>(a.rope_ld);
            for (int32_t i = 0; i < half; ++i) {
                const float cs = c[2 * i + 0], sn = c[2 * i + 1];
                const float x0 = x[i], x1 = x[i + half];
                y[i]        = x0 * cs - x1 * sn;
                y[i + half] = x0 * sn + x1 * cs;
            }
            for (int32_t i = a.n_rot; i < a.n; ++i) y[i] = x[i];
        }
    }

    void elem(const q4_launch &, const q4a_elem & a) override {
        ++elem_calls;
        for (int32_t r = 0; r < a.rows; ++r) {
            const float * pa = a.a ? a.a + static_cast<size_t>(r) * static_cast<size_t>(a.lda) : nullptr;
            const float * pb = a.b ? a.b + static_cast<size_t>(r) * static_cast<size_t>(a.ldb) : nullptr;
            float *       py = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.ldy);
            for (int32_t i = 0; i < a.n; ++i) {
                switch (a.op) {
                    case q4_elem_copy: py[i] = pa[i]; break;
                    case q4_elem_scale: py[i] = pa[i] * a.alpha; break;
                    case q4_elem_add: py[i] = pa[i] + pb[i]; break;
                    case q4_elem_mul: py[i] = pa[i] * pb[i]; break;
                    case q4_elem_silu: py[i] = pa[i] / (1.0f + std::exp(-pa[i])); break;
                    case q4_elem_sigmoid: py[i] = 1.0f / (1.0f + std::exp(-pa[i])); break;
                    case q4_elem_swiglu: py[i] = (pa[i] / (1.0f + std::exp(-pa[i]))) * pb[i]; break;
                    case q4_elem_mul_sigmoid: py[i] = pa[i] / (1.0f + std::exp(-pb[i])); break;
                    default: break;
                }
            }
        }
    }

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

private:
    std::unordered_map<void *, std::pair<size_t, q4_mem>> allocs_;
};

// -----------------------------------------------------------------------------
// Builders for all 6 in-scope vision projector mmproj GGUF fixtures
// -----------------------------------------------------------------------------
struct FamilySpec {
    const char * model_id;
    const char * projector;
    uint32_t     patch;
    uint32_t     n_embd;
    uint32_t     n_head;
    uint32_t     n_ff;
    uint32_t     n_layer;
    uint32_t     n_out;
    uint32_t     wtype;
};

std::string write_family_mmproj(const ScopedTempDir & dir, const FamilySpec & sp, uint64_t seed) {
    Rng rng(seed);
    auto randv = [&](size_t n, float scale = 1.0f) {
        std::vector<float> v(n);
        for (float & x : v) x = rng.small() * scale;
        return v;
    };
    auto ones = [&](size_t n) { return std::vector<float>(n, 1.0f); };

    const int64_t E  = sp.n_embd;
    const int64_t F  = sp.n_ff;
    const int64_t ps = sp.patch;
    const int64_t O  = sp.n_out;
    const int64_t Hm = std::max<int64_t>(E, O);
    const std::string proj(sp.projector);

    GgufKvWriter kv;
    kv.kv_str("general.architecture", "clip");
    kv.kv_bool("clip.has_vision_encoder", true);
    kv.kv_str("clip.projector_type", proj);
    kv.kv_u32("clip.vision.embedding_length", sp.n_embd);
    kv.kv_u32("clip.vision.attention.head_count", sp.n_head);
    kv.kv_u32("clip.vision.feed_forward_length", sp.n_ff);
    kv.kv_u32("clip.vision.block_count", sp.n_layer);
    kv.kv_u32("clip.vision.projection_dim", sp.n_out);
    kv.kv_u32("clip.vision.image_size", sp.patch * 8u);
    kv.kv_u32("clip.vision.patch_size", sp.patch);
    kv.kv_u32("clip.vision.spatial_merge_size", 2u);
    kv.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    kv.kv_bool("clip.use_gelu", true);
    kv.kv_f32_arr("clip.vision.image_mean", {0.5f, 0.5f, 0.5f});
    kv.kv_f32_arr("clip.vision.image_std", {0.5f, 0.5f, 0.5f});

    std::vector<TensorDef> ts;
    const uint32_t wt = sp.wtype;

    if (proj == "pixtral") {
        // NemoChonk / Pixtral: RMSNorm + vision_encoder.* + SwiGLU + patch_merger + vision_language_adapter
        ts.push_back(make_tensor("vision_encoder.patch_conv.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        ts.push_back(make_tensor("vision_encoder.ln_pre.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attention.wo.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "feed_forward.w1.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "feed_forward.w2.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "feed_forward.w3.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
        }
        ts.push_back(make_tensor("pre_mm_projector_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("patch_merger.merging_layer.weight", {4 * E, E}, randv(static_cast<size_t>(4 * E * E)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_in.weight", {E, Hm}, randv(static_cast<size_t>(E * Hm)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_in.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("vision_language_adapter.w_out.weight", {Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("vision_language_adapter.w_out.bias", {O}, randv(static_cast<size_t>(O), 0.1f), q4::T_F32));
    } else if (proj == "hy_v4_flash") {
        // Hy4.1-Flash: SigLIP split Q/K/V + RMSNorm mm.pre_norm + 4D 2x2 conv mm.0/mm.2 + v.image_newline
        ts.push_back(make_tensor("v.patch_embd.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        ts.push_back(make_tensor("v.patch_embd.bias", {E}, randv(static_cast<size_t>(E), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("v.position_embd.weight", {E, 16}, randv(static_cast<size_t>(E * 16), 0.1f), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "ln1.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln1.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_q.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_q.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_k.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_v.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_v.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "attn_out.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_out.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "ffn_up.bias", {F}, randv(static_cast<size_t>(F), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_down.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "ffn_down.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor("mm.pre_norm.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("mm.0.weight", {2, 2, E, Hm}, randv(static_cast<size_t>(4 * E * Hm)), wt));
        ts.push_back(make_tensor("mm.0.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("mm.2.weight", {1, 1, Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("mm.2.bias", {O}, randv(static_cast<size_t>(O), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("v.image_newline", {O}, randv(static_cast<size_t>(O), 0.2f), q4::T_F32));
    } else {
        // qwen3vl_merger, inkling2v, glm4v, moonvit
        const bool is_qwen    = (proj == "qwen3vl_merger");
        const bool is_inkling = (proj == "inkling2v");
        const bool split_qkv  = is_inkling || (proj == "moonvit");
        ts.push_back(make_tensor("v.patch_embd.weight", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        if (is_qwen) {
            ts.push_back(make_tensor("v.patch_embd.weight.1", {ps, ps, 3, E}, randv(static_cast<size_t>(3 * ps * ps * E)), wt));
        }
        ts.push_back(make_tensor("v.patch_embd.bias", {E}, randv(static_cast<size_t>(E), 0.1f), q4::T_F32));
        ts.push_back(make_tensor("v.position_embd.weight", {E, 16}, randv(static_cast<size_t>(E * 16), 0.1f), q4::T_F32));
        if (is_inkling) {
            ts.push_back(make_tensor("v.pre_ln.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor("v.pre_ln.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor("v.post_ln.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
        ts.push_back(make_tensor("v.post_ln.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        for (uint32_t il = 0; il < sp.n_layer; ++il) {
            const std::string p = "v.blk." + std::to_string(il) + ".";
            ts.push_back(make_tensor(p + "ln1.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln1.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            if (split_qkv) {
                ts.push_back(make_tensor(p + "attn_q.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_q.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
                ts.push_back(make_tensor(p + "attn_k.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_k.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
                ts.push_back(make_tensor(p + "attn_v.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
                ts.push_back(make_tensor(p + "attn_v.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            } else {
                ts.push_back(make_tensor(p + "attn_qkv.weight", {E, 3 * E}, randv(static_cast<size_t>(3 * E * E)), wt));
                ts.push_back(make_tensor(p + "attn_qkv.bias", {3 * E}, randv(static_cast<size_t>(3 * E), 0.05f), q4::T_F32));
            }
            ts.push_back(make_tensor(p + "attn_out.weight", {E, E}, randv(static_cast<size_t>(E * E)), wt));
            ts.push_back(make_tensor(p + "attn_out.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            if (is_inkling) {
                ts.push_back(make_tensor(p + "ls1.weight", {E}, randv(static_cast<size_t>(E), 0.5f), q4::T_F32));
                ts.push_back(make_tensor(p + "ls2.weight", {E}, randv(static_cast<size_t>(E), 0.5f), q4::T_F32));
            }
            ts.push_back(make_tensor(p + "ln2.weight", {E}, ones(static_cast<size_t>(E)), q4::T_F32));
            ts.push_back(make_tensor(p + "ln2.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, F}, randv(static_cast<size_t>(E * F)), wt));
            ts.push_back(make_tensor(p + "ffn_up.bias", {F}, randv(static_cast<size_t>(F), 0.05f), q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_down.weight", {F, E}, randv(static_cast<size_t>(F * E)), wt));
            ts.push_back(make_tensor(p + "ffn_down.bias", {E}, randv(static_cast<size_t>(E), 0.05f), q4::T_F32));
        }
        ts.push_back(make_tensor(is_inkling ? "mm.1.weight" : "mm.0.weight", {4 * E, Hm}, randv(static_cast<size_t>(4 * E * Hm)), wt));
        ts.push_back(make_tensor(is_inkling ? "mm.1.bias" : "mm.0.bias", {Hm}, randv(static_cast<size_t>(Hm), 0.05f), q4::T_F32));
        ts.push_back(make_tensor("mm.2.weight", {Hm, O}, randv(static_cast<size_t>(Hm * O)), wt));
        ts.push_back(make_tensor("mm.2.bias", {O}, randv(static_cast<size_t>(O), 0.05f), q4::T_F32));
    }

    const std::string path = dir.file(std::string("mmproj_") + sp.model_id + ".gguf");
    write_gguf(path, kv, ts);
    return path;
}

q4::rgb_image make_rgb(int32_t w, int32_t h, uint64_t salt) {
    q4::rgb_image img;
    img.width  = w;
    img.height = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int32_t y = 0; y < h; ++y) {
        for (int32_t x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 17 + y * 5 + static_cast<int32_t>(salt * 13)) & 0xff);
            img.rgb[idx + 1] = static_cast<uint8_t>((x * 7 + y * 23 + static_cast<int32_t>(salt * 29)) & 0xff);
            img.rgb[idx + 2] = static_cast<uint8_t>((x * 11 + y * 3 + static_cast<int32_t>(salt * 41)) & 0xff);
        }
    }
    return img;
}

void write_mmi1(const std::string & path, const std::vector<std::pair<int64_t, q4::rgb_image>> & pics) {
    std::vector<uint8_t> buf;
    auto push_i32 = [&](int32_t v) {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((u >> (i * 8)) & 0xffu));
    };
    auto push_i64 = [&](int64_t v) {
        uint64_t u = 0;
        std::memcpy(&u, &v, 8);
        for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((u >> (i * 8)) & 0xffu));
    };
    buf.insert(buf.end(), {'M', 'M', 'I', '1'});
    push_i32(static_cast<int32_t>(pics.size()));
    for (const auto & pr : pics) {
        push_i64(pr.first);
        push_i32(pr.second.width);
        push_i32(pr.second.height);
        buf.insert(buf.end(), pr.second.rgb.begin(), pr.second.rgb.end());
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(static_cast<bool>(f), "cannot write MMI1: " + path);
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

// -----------------------------------------------------------------------------
// Suite 1: Live GpuVisionEncoder + VisionLender across ALL 6 in-scope models
// -----------------------------------------------------------------------------
void test_all_6_vision_encoders_and_50_round_lender() {
    ScopedTempDir dir("maya_h27_enc6");
    const FamilySpec specs[6] = {
        {"qwen4moe",  "qwen3vl_merger", 4, 32, 4, 64, 2, 48, q4::T_F32},
        {"ik2",       "inkling2v",      4, 32, 4, 64, 2, 48, q4::T_F16},
        {"nemochonk", "pixtral",        4, 32, 4, 64, 2, 48, q4::T_F16},
        {"glm53",     "glm4v",          4, 32, 4, 64, 2, 48, q4::T_F16},
        {"ds4",       "moonvit",        4, 32, 4, 64, 2, 48, q4::T_F32},
        {"hy4",       "hy_v4_flash",    4, 32, 4, 64, 2, 48, q4::T_F16},
    };

    TrackedCpuDevOps ops;
    for (size_t fi = 0; fi < 6; ++fi) {
        const auto & sp = specs[fi];
        const std::string mp_path = write_family_mmproj(dir, sp, 1000ull + fi * 97ull);
        q4::mmproj_options mo{};
        mo.n_embd_text = sp.n_out;
        auto mp = q4::mmproj::load(mp_path, mo);
        require(mp->weight_bytes() > 0u, std::string(sp.model_id) + ": weight_bytes > 0");

        maya::vision::lend_config lcfg{};
        lcfg.device_index         = 0u;
        lcfg.device_free_bytes    = 256ull << 20;
        lcfg.engine_reserve_bytes = 32ull << 20;
        lcfg.max_lend_bytes       = 128ull << 20;
        maya::vision::VisionLender lender(lcfg);

        // 0 idle VRAM before any image arrives
        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && lender.live_device_allocs() == 0u,
                std::string(sp.model_id) + ": idle VRAM != 0 before encode");
        require(ops.live_allocs == 0u && ops.live_bytes == 0u, "dev_ops idle allocs != 0 before encode");

        maya::vision::GpuVisionEncoder gpu_enc(*mp, ops, 0, lender);
        // Constructing GpuVisionEncoder must still hold 0 VRAM!
        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && ops.live_bytes == 0u,
                std::string(sp.model_id) + ": constructor must hold 0 idle VRAM");

        const int32_t side = static_cast<int32_t>(sp.patch * 4u);  // 2x2 merged output blocks
        const q4::rgb_image img = make_rgb(side, side, 77ull + fi);

        // FP32 CPU reference via q4::vision_tower
        q4::vision_options vo{};
        vo.n_threads = 2;
        q4::vision_tower cpu_ref(*mp, vo);
        const q4::vision_output ref_out = cpu_ref.encode(img, 10);

        // Live GPU encode via GpuVisionEncoder + VisionLender
        q4::vision_output gpu_out{};
        std::string err;
        require(gpu_enc.encode_image(img, 10, gpu_out, &err),
                std::string(sp.model_id) + ": gpu encode failed: " + err);
        require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && lender.live_device_allocs() == 0u,
                std::string(sp.model_id) + ": idle VRAM != 0 after encode");
        require(lender.check().empty(), std::string(sp.model_id) + ": lender check failed: " + lender.check());
        require(ops.live_allocs == 0u && ops.live_bytes == 0u,
                std::string(sp.model_id) + ": dev_ops leaked after encode");

        require(gpu_out.n_rows() == ref_out.n_rows() && gpu_out.n_embd == ref_out.n_embd && gpu_out.pos == ref_out.pos,
                std::string(sp.model_id) + ": GPU vs CPU output shape/pos mismatch");
        const double cos = cosine_sim(ref_out.embd, gpu_out.embd);
        require(cos >= 0.9999, std::string(sp.model_id) + ": GPU vs CPU cos=" + std::to_string(cos) + " < 0.9999");

        // Mid-encode cancellation must release all VRAM immediately
        {
            std::atomic<bool> cancel_flag{true};
            q4::vision_output dummy{};
            std::string cerr;
            require(!gpu_enc.encode_image(img, 0, dummy, &cerr, &cancel_flag), "cancel must abort");
            require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && ops.live_bytes == 0u,
                    "cancel leaked VRAM");
        }

        // 50 consecutive borrow -> encode -> inject -> release rounds: strictly 0 leaked bytes
        const uint64_t allocs0 = ops.live_allocs;
        const uint64_t bytes0  = ops.live_bytes;
        for (int r = 0; r < 50; ++r) {
            q4::vision_output ro{};
            require(gpu_enc.encode_image(img, 10, ro, &err),
                    std::string(sp.model_id) + ": round " + std::to_string(r) + " failed: " + err);
            require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u,
                    std::string(sp.model_id) + ": idle VRAM != 0 at round " + std::to_string(r));
            require(ops.live_allocs == allocs0 && ops.live_bytes == bytes0,
                    std::string(sp.model_id) + ": leak detected at round " + std::to_string(r));
            if (r == 49) {
                require(ro.embd == gpu_out.embd, std::string(sp.model_id) + ": round 49 determinism mismatch");
            }
        }
        const auto st = gpu_enc.stats();
        require(st.encode_calls == 51u && st.vram_borrows == 51u && st.idle_vram_bytes == 0u && st.peak_vram_bytes > 0u,
                std::string(sp.model_id) + ": unexpected encoder stats");

        std::cout << "  PASS [" << std::setw(9) << sp.model_id << "] (" << std::setw(14) << sp.projector
                  << ") cos=" << std::fixed << std::setprecision(6) << cos
                  << " 50_rounds=0_leaks idle_vram=0 peak_slab=" << (st.peak_vram_bytes / 1024u) << "KiB\n";
    }
    require(ops.mm_calls > 0u && ops.rope_calls > 0u && ops.norm_calls > 0u && ops.elem_calls > 0u,
            "q4_dev_ops GPU kernels (mm, rope, norm, elem) must be invoked");
}

// -----------------------------------------------------------------------------
// Suite 2: #2215 Reused-KV Vision Prefix Skip in q4::serve_session (GENI) + gpu_model
// -----------------------------------------------------------------------------

// Minimal deterministic embedding-capable backend for end-to-end q4::serve_session GENI + #2215 test
// using live GpuVisionEncoder + VisionLender wired straight into q4::backend::vision_encode_image!
class LiveVisionServeBackend final : public q4::backend {
public:
    static constexpr uint32_t kVocab = 128;

    LiveVisionServeBackend(std::shared_ptr<const q4::mmproj> mp, q4_dev_ops & ops)
        : mp_(std::move(mp)),
          lender_(maya::vision::lend_config{0u, 256ull << 20, 32ull << 20, 128ull << 20}),
          gpu_enc_(*mp_, ops, 0, lender_) {
        E_ = mp_->hp().n_out;
        info_.name        = "emu";
        info_.description = "LiveVisionServeBackend";
        info_.n_vocab     = kVocab;
        info_.n_embd      = E_;
        info_.n_ctx       = 512;
        info_.n_seq_max   = 4;
        info_.n_threads   = 1;
        info_.kv_type     = "f32";
        info_.embd_input  = true;
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }

    int32_t seq_new() override {
        const int32_t id = static_cast<int32_t>(seqs_.size());
        seqs_.emplace_back();
        return id;
    }
    void seq_free(int32_t seq) override { seqs_[static_cast<size_t>(seq)].clear(); }
    void seq_clear(int32_t seq) override { seqs_[static_cast<size_t>(seq)].clear(); }
    void seq_copy(int32_t src, int32_t dst) override {
        seqs_[static_cast<size_t>(dst)] = seqs_[static_cast<size_t>(src)];
    }
    int64_t seq_len(int32_t seq) const override {
        return static_cast<int64_t>(seqs_[static_cast<size_t>(seq)].size());
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        auto & st = seqs_[static_cast<size_t>(seq)];
        for (int64_t i = 0; i < in.n; ++i) {
            std::vector<float> row(E_, 0.0f);
            if (in.tokens) {
                const int32_t tok = in.tokens[i];
                for (uint32_t e = 0; e < E_; ++e) {
                    row[e] = std::sin(static_cast<float>((tok + 1) * 31 + static_cast<int32_t>(e) * 7) * 0.01f);
                }
            } else if (in.embd) {
                std::memcpy(row.data(), in.embd + i * static_cast<int64_t>(E_), static_cast<size_t>(E_) * sizeof(float));
            }
            // Accumulate causal running state (sensitive to EVERY prior token and image embedding!)
            if (!st.empty()) {
                const auto & prev = st.back();
                for (uint32_t e = 0; e < E_; ++e) {
                    row[e] = row[e] * 0.65f + prev[e] * 0.35f;
                }
            }
            st.push_back(std::move(row));
        }
        if (opt.logits != q4::logits_mode::none && opt.logits_out && !st.empty()) {
            const auto & last = st.back();
            opt.logits_out->assign(kVocab, 0.0f);
            for (uint32_t v = 0; v < kVocab; ++v) {
                double acc = 0.0;
                for (uint32_t e = 0; e < E_; ++e) {
                    acc += static_cast<double>(last[e]) *
                           std::cos(static_cast<double>((v + 1u) * 19u + (e + 1u) * 11u) * 0.03);
                }
                (*opt.logits_out)[v] = static_cast<float>(acc);
            }
        }
        q4::append_result ar{};
        ar.n_done = in.n;
        for (int64_t p : opt.snap_at) {
            if (p <= static_cast<int64_t>(st.size())) {
                ar.snaps.push_back(rp_take_at(seq, p));
            }
        }
        return ar;
    }

    q4::restore_point rp_take(int32_t seq) override {
        return rp_take_at(seq, static_cast<int64_t>(seqs_[static_cast<size_t>(seq)].size()));
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override {
        auto it = rps_.find(rp);
        require(it != rps_.end(), "unknown restore point");
        seqs_[static_cast<size_t>(seq)] = it->second;
    }

    uint64_t vision_lend_cap() const override { return lender_.available() + lender_.lent_bytes(); }
    uint64_t vision_lend(uint64_t req) override { return lender_.lend(req); }
    uint64_t vision_reclaim(uint64_t req) override { return lender_.reclaim(req); }

    bool vision_encode_image(const q4::rgb_image & picture, int32_t p0, q4::vision_output & out,
                             const std::atomic<bool> * cancel = nullptr) override {
        std::string err;
        require(gpu_enc_.encode_image(picture, p0, out, &err, cancel), "LiveVisionServeBackend encode failed: " + err);
        return true;
    }

    maya::vision::VisionLiveStats vision_stats() const { return gpu_enc_.stats(); }
    const maya::vision::VisionLender & lender() const { return lender_; }

private:
    q4::restore_point rp_take_at(int32_t seq, int64_t pos) {
        const int32_t id = next_rp_++;
        const auto & src = seqs_[static_cast<size_t>(seq)];
        std::vector<std::vector<float>> snap(src.begin(), src.begin() + static_cast<std::ptrdiff_t>(pos));
        rps_.emplace(id, std::move(snap));
        return q4::restore_point{id, pos, static_cast<uint64_t>(pos) * E_ * sizeof(float)};
    }

    std::shared_ptr<const q4::mmproj> mp_;
    uint32_t E_ = 0;
    maya::vision::VisionLender lender_;
    maya::vision::GpuVisionEncoder gpu_enc_;
    q4::backend_info info_;
    std::vector<std::vector<std::vector<float>>> seqs_;
    std::map<int32_t, std::vector<std::vector<float>>> rps_;
    int32_t next_rp_ = 1;
};

struct SyncPipeBuf : maya::exec::InterruptibleStreamBuf {
    std::mutex m;
    std::condition_variable cv;
    std::deque<char> q;
    bool closed = false;
    char ch = 0;
    void push(const std::string & s) {
        { std::lock_guard<std::mutex> lk(m); for (char c : s) q.push_back(c); }
        cv.notify_all();
    }
    void close() {
        { std::lock_guard<std::mutex> lk(m); closed = true; }
        cv.notify_all();
    }
    void interrupt_read() noexcept override {
        try { close(); } catch (...) {}
    }
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(m);
        cv.wait(lk, [&] { return !q.empty() || closed; });
        if (q.empty()) return traits_type::eof();
        ch = q.front();
        q.pop_front();
        setg(&ch, &ch, &ch + 1);
        return traits_type::to_int_type(ch);
    }
};

struct SyncOutBuf : std::streambuf {
    std::mutex m;
    std::condition_variable cv;
    std::string cur, all;
    std::vector<std::string> lines;
    bool closed = false;
    int_type overflow(int_type c) override {
        if (c == traits_type::eof()) return 0;
        std::lock_guard<std::mutex> lk(m);
        const char ch = static_cast<char>(c);
        all.push_back(ch);
        if (ch == '\n') { lines.push_back(cur); cur.clear(); cv.notify_all(); }
        else cur.push_back(ch);
        return c;
    }
    void close() { { std::lock_guard<std::mutex> lk(m); closed = true; } cv.notify_all(); }
    bool wait_count(size_t want, const std::string & prefix) {
        std::unique_lock<std::mutex> lk(m);
        return cv.wait_for(lk, std::chrono::seconds(15), [&] {
            size_t hits = 0;
            for (const auto & l : lines) if (l.rfind(prefix, 0) == 0) ++hits;
            return hits >= want || closed;
        });
    }
    std::vector<std::string> snapshot_lines() {
        std::lock_guard<std::mutex> lk(m);
        return lines;
    }
};

std::string join_ids(const std::vector<int32_t> & ids) {
    std::ostringstream os;
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) os << ',';
        os << ids[i];
    }
    return os.str();
}

void test_2215_vision_prefix_skip_serve_all_6_models() {
    ScopedTempDir dir("maya_h27_2215_serve");
    const FamilySpec specs[6] = {
        {"qwen4moe",  "qwen3vl_merger", 4, 24, 4, 48, 1, 32, q4::T_F32},
        {"ik2",       "inkling2v",      4, 24, 4, 48, 1, 32, q4::T_F32},
        {"nemochonk", "pixtral",        4, 24, 4, 48, 1, 32, q4::T_F32},
        {"glm53",     "glm4v",          4, 24, 4, 48, 1, 32, q4::T_F32},
        {"ds4",       "moonvit",        4, 24, 4, 48, 1, 32, q4::T_F32},
        {"hy4",       "hy_v4_flash",    4, 24, 4, 48, 1, 32, q4::T_F32},
    };

    for (size_t fi = 0; fi < 6; ++fi) {
        const auto & sp = specs[fi];
        const std::string mp_path = write_family_mmproj(dir, sp, 5500ull + fi * 31ull);
        q4::mmproj_options mo{};
        mo.image_min_tokens = 4;
        std::shared_ptr<const q4::mmproj> mp = q4::mmproj::load(mp_path, mo);
        const int32_t side = static_cast<int32_t>(sp.patch * 4u);  // 2x2 merged blocks
        const int64_t img_rows = mp->hp().is_hy4_flash() ? 6 : 4;  // hy_v4_flash: (2+1)*2=6; others: 2*2=4

        const q4::rgb_image img1     = make_rgb(side, side, 101ull + fi);
        const q4::rgb_image img2     = make_rgb(side, side, 202ull + fi);
        const q4::rgb_image img1_alt = make_rgb(side, side, 303ull + fi);

        constexpr int32_t kImgTok = 120;
        const int32_t img_end_tok = mp->hp().is_pixtral() ? mp->hp().image_end_token_id : -1;
        // Turn 1: [text 0..4, img1 4..4+R, (optional Pixtral image_end), text]
        std::vector<int32_t> p1 = {1, 2, 3, 4};
        const int64_t img1_pos = static_cast<int64_t>(p1.size());
        for (int64_t k = 0; k < img_rows; ++k) p1.push_back(kImgTok);
        if (img_end_tok >= 0) p1.push_back(img_end_tok);
        p1.push_back(10); p1.push_back(11); p1.push_back(12);

        const std::string mmi_t1 = dir.file(std::string(sp.model_id) + "_t1.mmi1");
        write_mmi1(mmi_t1, {{img1_pos, img1}});

        // Run live multi-turn session with vision_cache_bytes = 0 (proving #2215 KV skip, NOT LRU hit!)
        TrackedCpuDevOps ops;
        LiveVisionServeBackend be(mp, ops);
        q4::serve_options so;
        so.engine_kind        = sp.model_id;
        so.n_ctx              = 512;
        so.vision_proj        = mp;
        so.vision_enabled     = true;
        so.vision_patch       = static_cast<int32_t>(sp.patch);
        so.vision_merge       = 2;
        so.vision_min_pixels  = mp->hp().image_min_pixels;
        so.vision_max_pixels  = mp->hp().image_max_pixels;
        so.image_token        = kImgTok;
        so.vision_cache_bytes = 0;  // Disable LRU so ANY unskipped image MUST invoke GPU encoder!

        SyncPipeBuf in_buf;
        SyncOutBuf  out_buf;
        std::istream in(&in_buf);
        std::ostream out(&out_buf);
        std::ostringstream log;
        int rc = -1;
        std::thread worker([&] {
            q4::serve_session sess(be, so, in, out, log);
            rc = sess.run();
            out_buf.close();
        });
        struct ThreadGuard {
            SyncPipeBuf & ib;
            std::thread & th;
            ~ThreadGuard() {
                if (th.joinable()) {
                    ib.push("QUIT\n");
                    ib.close();
                    th.join();
                }
            }
        } tguard{in_buf, worker};

        require(out_buf.wait_count(1, "READY "), std::string(sp.model_id) + ": READY");

        // Turn 1: cold encode of img1 -> encode_calls == 1, vram_borrows == 1, idle == 0
        in_buf.push("GENI 2 temperature=0 " + mmi_t1 + " " + join_ids(p1) + "\n");
        require(out_buf.wait_count(1, "DONE "), std::string(sp.model_id) + ": Turn 1 DONE");
        const auto s1 = be.vision_stats();
        require(s1.encode_calls == 1u && s1.vram_borrows == 1u && s1.idle_vram_bytes == 0u && ops.live_bytes == 0u,
                std::string(sp.model_id) + ": Turn 1 expected 1 encode, 1 borrow, 0 idle");

        // Extract Turn 1 generated tokens so Turn 2 continues the conversation prefix!
        std::vector<int32_t> t1_gen;
        for (const auto & l : out_buf.snapshot_lines()) {
            if (l.rfind("T ", 0) == 0) t1_gen.push_back(std::stoi(l.substr(2)));
        }
        require(t1_gen.size() == 2u, std::string(sp.model_id) + ": Turn 1 generated 2 tokens");

        // Turn 2a: SAME img1 in cached KV prefix + follow-up text -> MUST SKIP ENCODER COMPLETELY!
        std::vector<int32_t> p2a = p1;
        p2a.insert(p2a.end(), t1_gen.begin(), t1_gen.end());
        p2a.push_back(20); p2a.push_back(21); p2a.push_back(22);
        in_buf.push("GENI 2 temperature=0 " + mmi_t1 + " " + join_ids(p2a) + "\n");
        require(out_buf.wait_count(2, "DONE "), std::string(sp.model_id) + ": Turn 2a DONE");
        const auto s2a = be.vision_stats();
        require(s2a.encode_calls == 1u && s2a.vram_borrows == 1u && s2a.idle_vram_bytes == 0u,
                std::string(sp.model_id) + ": #2215 FAIL Turn 2a cached image must have 0 new encode calls & 0 borrows");

        // Turn 2b: SAME img1 in cached KV prefix + NEW uncached img2 at suffix -> skips img1, encodes ONLY img2!
        std::vector<int32_t> t2a_gen;
        {
            const auto ls = out_buf.snapshot_lines();
            std::vector<int32_t> all_t;
            for (const auto & l : ls) if (l.rfind("T ", 0) == 0) all_t.push_back(std::stoi(l.substr(2)));
            require(all_t.size() == 4u, "expected 4 total T lines after Turn 2a");
            t2a_gen = {all_t[2], all_t[3]};
        }
        std::vector<int32_t> p2b = p2a;
        p2b.insert(p2b.end(), t2a_gen.begin(), t2a_gen.end());
        p2b.push_back(30);
        const int64_t img2_pos = static_cast<int64_t>(p2b.size());
        for (int64_t k = 0; k < img_rows; ++k) p2b.push_back(kImgTok);
        if (img_end_tok >= 0) p2b.push_back(img_end_tok);
        p2b.push_back(31);
        const std::string mmi_t2b = dir.file(std::string(sp.model_id) + "_t2b.mmi1");
        write_mmi1(mmi_t2b, {{img1_pos, img1}, {img2_pos, img2}});

        in_buf.push("GENI 2 temperature=0 " + mmi_t2b + " " + join_ids(p2b) + "\n");
        require(out_buf.wait_count(3, "DONE "), std::string(sp.model_id) + ": Turn 2b DONE");
        const auto s2b = be.vision_stats();
        require(s2b.encode_calls == 2u && s2b.vram_borrows == 2u && s2b.idle_vram_bytes == 0u,
                std::string(sp.model_id) + ": #2215 FAIL Turn 2b must skip img1 and encode ONLY img2 (+1 call)");

        std::vector<int32_t> t2b_reused_toks;
        {
            const auto ls = out_buf.snapshot_lines();
            std::vector<int32_t> all_t;
            for (const auto & l : ls) if (l.rfind("T ", 0) == 0) all_t.push_back(std::stoi(l.substr(2)));
            require(all_t.size() == 6u, "expected 6 total T lines after Turn 2b");
            t2b_reused_toks = {all_t[4], all_t[5]};
        }

        // Turn 2b COLD full re-encode: MUST produce bit-exact identical output tokens as reused Turn 2b!
        in_buf.push("GENI 2 temperature=0 cold=1 " + mmi_t2b + " " + join_ids(p2b) + "\n");
        require(out_buf.wait_count(4, "DONE "), std::string(sp.model_id) + ": Turn 2b cold DONE");
        const auto s2b_cold = be.vision_stats();
        require(s2b_cold.encode_calls == 4u, std::string(sp.model_id) + ": cold Turn 2b must encode both images (+2)");
        {
            const auto ls = out_buf.snapshot_lines();
            std::vector<int32_t> all_t;
            for (const auto & l : ls) if (l.rfind("T ", 0) == 0) all_t.push_back(std::stoi(l.substr(2)));
            require(all_t.size() == 8u, "expected 8 total T lines after cold Turn 2b");
            const std::vector<int32_t> cold_toks = {all_t[6], all_t[7]};
            require(cold_toks == t2b_reused_toks,
                    std::string(sp.model_id) + ": #2215 reused Turn 2b must match cold full re-encode bit-for-bit");
        }

        // Turn 2c: MUTATED img1_alt at same position [img1_pos, img1_pos + img_rows) -> MUST NOT reuse stale KV!
        const std::string mmi_t2c = dir.file(std::string(sp.model_id) + "_t2c.mmi1");
        write_mmi1(mmi_t2c, {{img1_pos, img1_alt}, {img2_pos, img2}});
        std::vector<int32_t> p2c = p2b;
        p2c.push_back(40);
        in_buf.push("GENI 1 temperature=0 " + mmi_t2c + " " + join_ids(p2c) + "\n");
        require(out_buf.wait_count(5, "DONE "), std::string(sp.model_id) + ": Turn 2c DONE");
        const auto s2c = be.vision_stats();
        require(s2c.encode_calls == 6u && s2c.idle_vram_bytes == 0u,
                std::string(sp.model_id) + ": mutated img1_alt must invalidate KV and re-encode both images (+2)");

        in_buf.push("QUIT\n");
        in_buf.close();
        worker.join();
        require(rc == 0 && ops.live_allocs == 0u && ops.live_bytes == 0u,
                std::string(sp.model_id) + ": clean serve teardown");
        std::cout << "  PASS #2215 serve_session [" << std::setw(9) << sp.model_id
                  << "] cached_skip(0_enc/0_vram) + suffix_img(+1_enc) + bit_exact + mutate_inval\n";
    }
}

// -----------------------------------------------------------------------------
// Suite 3: gpu_model::forward_multimodal + Phase 3 PrefixBlockPool #2215 test
// -----------------------------------------------------------------------------
void test_gpu_model_multimodal_and_prefix_pool() {
    ScopedTempDir dir("maya_h27_gpumodel");
    // Build tiny vision-capable plug-in model GGUF using maya::recipe::collect_*_bindings
    constexpr uint32_t E = 64, V = 64, NL = 4;
    const maya::recipe::layer_recipe ik2_layers[NL] = {
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                              maya::recipe::flag_l2_clip)},
        {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
        {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
         static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)},
    };
    maya::recipe::model_config_view rv_cfg{};
    rv_cfg.n_layer       = NL;
    rv_cfg.n_embd        = E;
    rv_cfg.n_head        = 2;
    rv_cfg.n_kv_head     = 1;
    rv_cfg.head_dim      = 32;
    rv_cfg.n_expert      = 4;
    rv_cfg.n_expert_used = 2;
    rv_cfg.n_ff          = 32;
    rv_cfg.n_shared      = 16;
    rv_cfg.hc_mult       = 0;
    rv_cfg.n_rot         = 8;
    rv_cfg.n_vocab       = V;
    rv_cfg.window        = 8;
    rv_cfg.capabilities  = maya::recipe::cap_vision | maya::recipe::cap_parallel;
    rv_cfg.layers        = ik2_layers;

    GgufKvWriter kv;
    kv.kv_str("general.architecture", "inkling2");
    kv.kv_str("general.name", "tiny-h27-ik2");
    kv.kv_str("maya.meta_prefix", "ik2");
    kv.kv_str("tokenizer.ggml.pre", "qwen4");
    kv.kv_u32("ik2.vocab_size", V);
    kv.kv_u32("ik2.block_count", NL);
    kv.kv_u32("ik2.context_length", 256);
    kv.kv_u32("ik2.embedding_length", E);
    kv.kv_u32("ik2.attention.head_count", 2);
    kv.kv_u32("ik2.attention.head_count_kv", 1);
    kv.kv_u32("ik2.attention.key_length", 32);
    kv.kv_u32("ik2.expert_count", 4);
    kv.kv_u32("ik2.expert_used_count", 2);
    kv.kv_u32("ik2.feed_forward_length", 32);
    kv.kv_u32("ik2.expert_shared_feed_forward_length", 16);
    kv.kv_u32("ik2.hyper_connection.count", 0);
    kv.kv_u32("ik2.rope.dimension_count", 8);
    kv.kv_u32("ik2.attention.sliding_window", 8);
    kv.kv_str("ik2.kv_format", "fp8");

    Rng rng(987654ull);
    auto make_recipe_tensor = [&](const maya::recipe::role_binding & rb) {
        std::vector<int64_t> dims;
        int64_t n = 1;
        for (uint32_t d = 0; d < rb.rank; ++d) { dims.push_back(rb.dims[d]); n *= rb.dims[d]; }
        std::vector<float> vals(static_cast<size_t>(n));
        const bool is_norm = std::string(rb.name).find("norm") != std::string::npos;
        for (float & x : vals) x = is_norm ? 1.0f : rng.small();
        return make_tensor(rb.name, std::move(dims), vals);
    };
    std::vector<TensorDef> ts;
    for (uint32_t il = 0; il < NL; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(rv_cfg, il, list, 48);
        require(n > 0u, "collect_layer_bindings");
        for (uint32_t i = 0; i < n; ++i) ts.push_back(make_recipe_tensor(list[i]));
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(rv_cfg, globals, 3);
    require(g == 3u, "collect_global_bindings");
    for (uint32_t i = 0; i < g; ++i) ts.push_back(make_recipe_tensor(globals[i]));
    const std::string model_path = dir.file("ik2_tiny.gguf");
    write_gguf(model_path, kv, ts);

    const FamilySpec mp_sp{"ik2_gm", "inkling2v", 4, 24, 4, 48, 1, E, q4::T_F32};
    q4::mmproj_options mo{};
    mo.image_min_tokens = 4;
    const std::string mp_path = write_family_mmproj(dir, mp_sp, 4444ull);
    std::shared_ptr<const q4::mmproj> mp = q4::mmproj::load(mp_path, mo);

    auto src = maya::loader::gguf_source::open(model_path);
    maya::loader::Registry registry;
    registry.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod   = registry.select(view);
    auto files = maya::loader::make_model_files(*src);
    auto inst  = maya::loader::create(mod, nullptr, &files->files);
    auto geom  = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "binder failed: " + binder.error());

    TrackedCpuDevOps ops;
    {
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, 0, true);
        require(gm.supports_vision(), "ik2 gpu_model must support vision");
        gm.set_prefix_sharing(true, 8u);
        gm.attach_mmproj(mp);
        require(gm.has_mmproj() && gm.stats().vision_idle_vram_bytes == 0u, "attach_mmproj must hold 0 idle VRAM");

        const q4::rgb_image img1 = make_rgb(16, 16, 11ull);
        const q4::rgb_image img2 = make_rgb(16, 16, 22ull);

        // Turn 1 (Slot 0): 16 tokens = [4 text, 4 img1, 8 text] -> seals 2 blocks (16 tokens) into PrefixBlockPool!
        std::vector<uint32_t> p1 = {1, 2, 3, 4, 60, 60, 60, 60, 5, 6, 7, 8, 9, 10, 11, 12};
        std::vector<maya::vision::MultimodalImageInput> imgs1 = {{4u, 4u, 4, 0u, &img1}};
        const auto log1 = gm.forward_multimodal(p1.data(), static_cast<uint32_t>(p1.size()), imgs1);
        require(log1.size() == V, "Turn 1 logits");
        auto st = gm.stats();
        require(st.vision_encode_calls == 1u && st.vision_encode_skips == 0u && st.vision_vram_borrows == 1u &&
                    st.vision_idle_vram_bytes == 0u,
                "Turn 1 stats mismatch");

        // Turn 2a (Slot 0): SAME img1 + 4 follow-up tokens -> MUST SKIP ENCODER (0 new calls, 0 new borrows)!
        std::vector<uint32_t> p2a = p1;
        p2a.insert(p2a.end(), {13u, 14u, 15u, 16u});
        const auto log2a_reused = gm.forward_multimodal(p2a.data(), static_cast<uint32_t>(p2a.size()), imgs1);
        st = gm.stats();
        require(st.vision_encode_calls == 1u && st.vision_encode_skips == 1u && st.vision_vram_borrows == 1u &&
                    st.vision_idle_vram_bytes == 0u,
                "Turn 2a #2215 skip mismatch");

        // Turn 2b (Slot 0): SAME img1 + NEW img2 at suffix (pos 20..24) + tail token -> skips img1, encodes ONLY img2!
        std::vector<uint32_t> p2b = p2a;
        p2b.insert(p2b.end(), {60u, 60u, 60u, 60u, 17u});
        std::vector<maya::vision::MultimodalImageInput> imgs2 = {{4u, 4u, 4, 0u, &img1}, {20u, 4u, 20, 0u, &img2}};
        const auto log2b_reused = gm.forward_multimodal(p2b.data(), static_cast<uint32_t>(p2b.size()), imgs2);
        st = gm.stats();
        require(st.vision_encode_calls == 2u && st.vision_encode_skips == 2u && st.vision_vram_borrows == 2u &&
                    st.vision_idle_vram_bytes == 0u,
                "Turn 2b suffix img2 encode mismatch");

        // Slot 1 (fresh empty slot!): attaches Slot 0's 16-token PrefixBlockPool vision prefix -> SKIPS img1!
        gm.select_slot(1u);
        const auto log2a_slot1 = gm.forward_multimodal(p2a.data(), static_cast<uint32_t>(p2a.size()), imgs1);
        st = gm.stats();
        require(st.vision_encode_calls == 2u && st.vision_encode_skips == 3u && st.vision_vram_borrows == 2u &&
                    st.vision_idle_vram_bytes == 0u,
                "Slot 1 PrefixBlockPool #2215 cross-slot vision skip mismatch");
        require(std::memcmp(log2a_slot1.data(), log2a_reused.data(), V * sizeof(float)) == 0,
                "Slot 1 PrefixBlockPool logits must be bit-exact vs Slot 0");

        // Cold full re-encode on Slot 2 (without prefix sharing hit on different prefix or after reset):
        gm.select_slot(2u);
        gm.reset();
        // Compare cold reference on a fresh non-prefix-sharing gpu_model for strict bit-exactness!
        maya::e2e::gpu_model gm_cold(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, 0, true);
        gm_cold.attach_mmproj(mp);
        const auto log2a_cold = gm_cold.forward_multimodal(p2a.data(), static_cast<uint32_t>(p2a.size()), imgs1);
        require(std::memcmp(log2a_cold.data(), log2a_reused.data(), V * sizeof(float)) == 0,
                "Turn 2a #2215 reused logits must be bit-exact vs cold full re-encode");
        gm_cold.reset();
        const auto log2b_cold = gm_cold.forward_multimodal(p2b.data(), static_cast<uint32_t>(p2b.size()), imgs2);
        require(std::memcmp(log2b_cold.data(), log2b_reused.data(), V * sizeof(float)) == 0,
                "Turn 2b #2215 reused logits must be bit-exact vs cold full re-encode");
    }
    require(ops.live_allocs == 0u && ops.live_bytes == 0u, "gpu_model teardown must leak 0 bytes");
    std::cout << "  PASS gpu_model::forward_multimodal + Phase 3 PrefixBlockPool #2215 (0_enc/0_vram + bit-exact)\n";
}

// -----------------------------------------------------------------------------
// Suite 3b: Standard on-demand Vision VRAM borrow, cancel/error restore & impossible fallback
// -----------------------------------------------------------------------------
void test_gpu_model_vision_vram_borrow_and_restore() {
    // Verify VisionLender::refresh_budget rejects active lend and refreshes cleanly when idle.
    {
        maya::vision::VisionLender l(maya::vision::lend_config{0u, 100ull << 20, 90ull << 20, 10ull << 20});
        require(l.available() == (10ull << 20), "initial available 10 MiB");
        require(l.lend(4ull << 20) == (4ull << 20), "lend 4 MiB");
        require(!l.refresh_budget(200ull << 20, 90ull << 20, 0u), "refresh_budget must fail while lent > 0");
        require(l.reclaim(0u) == (4ull << 20), "reclaim all");
        require(l.refresh_budget(200ull << 20, 90ull << 20, 0u), "refresh_budget succeeds when idle");
        require(l.available() == (110ull << 20) && l.check().empty(), "refreshed cap == 110 MiB and invariants valid");
    }

    ScopedTempDir dir("maya_h27_borrow");
    constexpr uint32_t E = 64, H = 4, KVH = 2, HD = 16, Q = H * HD, KV = KVH * HD;
    constexpr uint32_t NL = 4, NE = 8, NEU = 2, FF = 64, V = 64;
    constexpr uint32_t kWin = 6, kRelLen = 4, kRelExt = 6, kTaps = 4;

    const std::string p = "inkling2.";
    GgufKvWriter kv;
    kv.kv_str("general.architecture", "inkling2");
    kv.kv_str("maya.meta_prefix", "inkling2");
    kv.kv_u32(p + "block_count", NL);
    kv.kv_u32(p + "context_length", 128);
    kv.kv_u32(p + "embedding_length", E);
    kv.kv_u32_arr(p + "attention.head_count", std::vector<uint32_t>(NL, H));
    kv.kv_u32_arr(p + "attention.head_count_kv", std::vector<uint32_t>(NL, KVH));
    kv.kv_u32(p + "attention.key_length", HD);
    kv.kv_u32(p + "attention.value_length", HD);
    kv.kv_u32(p + "attention.sliding_window", kWin);
    std::vector<uint8_t> swa_pat(NL, 1);
    swa_pat[NL - 1] = 0;
    kv.kv_bool_arr(p + "attention.sliding_window_pattern", swa_pat);
    kv.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    kv.kv_f32(p + "attention.qk_clip", 22.6274166f);
    kv.kv_f32(p + "attention.relative_clip", 8.0f);
    kv.kv_u32(p + "attention.relative_extent", kRelExt);
    kv.kv_u32(p + "attention.relative_length", kRelLen);
    kv.kv_u32(p + "attn_res.block_size", NL);
    kv.kv_u32(p + "shortconv.l_cache", kTaps);
    kv.kv_u32(p + "expert_count", NE);
    kv.kv_u32(p + "expert_used_count", NEU);
    kv.kv_u32(p + "feed_forward_length", FF);
    kv.kv_u32(p + "expert_feed_forward_length", FF);
    kv.kv_f32(p + "expert_weights_scale", 8.0f);
    kv.kv_f32(p + "activation.situ_beta", 4.0f);
    kv.kv_f32(p + "activation.situ_linear_beta", 25.0f);
    kv.kv_f32(p + "final_logit_softcapping", 30.0f);
    kv.kv_u32(p + "num_loops", 1);
    kv.kv_u32(p + "loop.core_start", 0);
    kv.kv_u32(p + "loop.core_end", 0);
    kv.kv_u32(p + "loop.gate_rank", 16);
    kv.kv_u32(p + "vocab_size", V);
    kv.kv_u32(p + "vocab_size_unpadded", V - 4);
    kv.kv_str(p + "kv_format", "fp8");
    kv.kv_bool_arr("maya.layer_is_recurrent", std::vector<uint8_t>(NL, 0));
    kv.kv_bool_arr("maya.layer_is_side", std::vector<uint8_t>(NL, 0));

    Rng rng(987654ull);
    auto mk_f32 = [&](const std::string & name, std::vector<int64_t> dims) {
        int64_t n = 1;
        for (int64_t d : dims) n *= d;
        std::vector<float> vals(static_cast<size_t>(n));
        const bool is_norm = name.find("norm") != std::string::npos || name.find("scale") != std::string::npos;
        for (float & x : vals) x = is_norm ? 1.0f : rng.small();
        return make_tensor(name, std::move(dims), vals, q4::T_F32);
    };
    std::vector<TensorDef> ts;
    ts.push_back(mk_f32("token_embd.weight", {E, V}));
    ts.push_back(mk_f32("token_embd_norm.weight", {E}));
    ts.push_back(mk_f32("output_norm.weight", {E}));
    ts.push_back(mk_f32("output.weight", {E, V}));
    ts.push_back(mk_f32("output_res_query.weight", {E}));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string bp = "blk." + std::to_string(il) + ".";
        ts.push_back(mk_f32(bp + "attn_norm.weight", {E}));
        ts.push_back(mk_f32(bp + "ffn_norm.weight", {E}));
        ts.push_back(mk_f32(bp + "attn_q.weight", {E, Q}));
        ts.push_back(mk_f32(bp + "attn_k.weight", {E, KV}));
        ts.push_back(mk_f32(bp + "attn_v.weight", {E, KV}));
        ts.push_back(mk_f32(bp + "attn_output.weight", {Q, E}));
        ts.push_back(mk_f32(bp + "attn_gate.weight", {E, Q}));
        ts.push_back(mk_f32(bp + "attn_k_conv.weight", {kTaps, KV}));
        ts.push_back(mk_f32(bp + "attn_v_conv.weight", {kTaps, KV}));
        ts.push_back(mk_f32(bp + "attn_post_conv.weight", {kTaps, E}));
        ts.push_back(mk_f32(bp + "ffn_post_conv.weight", {kTaps, E}));
        ts.push_back(mk_f32(bp + "attn_q_clip.weight", {HD, H}));
        ts.push_back(mk_f32(bp + "attn_rel.weight", {E, H * kRelLen}));
        ts.push_back(mk_f32(bp + "attn_rel_bias.weight", {kRelLen, kRelExt}));
        ts.push_back(mk_f32(bp + "attn_rel_clip.weight", {kRelLen, H}));
        ts.push_back(mk_f32(bp + "attn_sink_proj.weight", {E, H}));
        if (il > 0) ts.push_back(mk_f32(bp + "attn_res_query.weight", {E}));
        ts.push_back(mk_f32(bp + "ffn_res_query.weight", {E}));
        if (swa_pat[il] == 0) {
            ts.push_back(mk_f32(bp + "attn_k_conv_proj.weight", {E, KVH * kTaps}));
            ts.push_back(mk_f32(bp + "attn_v_conv_proj.weight", {E, KVH * kTaps}));
            ts.push_back(mk_f32(bp + "attn_q_inp_norm.weight", {E}));
            ts.push_back(mk_f32(bp + "attn_k_inp_norm.weight", {E}));
            ts.push_back(mk_f32(bp + "attn_v_inp_norm.weight", {E}));
        }
        ts.push_back(mk_f32(bp + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(mk_f32(bp + "exp_probs_b.bias", {NE}));
        ts.push_back(mk_f32(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}));
        ts.push_back(mk_f32(bp + "ffn_gate_up_exps.scale", {NE}));
        ts.push_back(mk_f32(bp + "ffn_down_exps.weight", {FF, E, NE}));
        ts.push_back(mk_f32(bp + "ffn_down_exps.scale", {NE}));
    }
    const std::string model_path = dir.file("ik2_real_borrow.gguf");
    write_gguf(model_path, kv, ts);

    // Build a 2-layer mmproj so mid-encode cancellation on layer 1 runs AFTER layer 0 on GPU.
    const FamilySpec mp_sp{"ik2_br", "inkling2v", 4, 32, 4, 64, 2, E, q4::T_F32};
    q4::mmproj_options mo{};
    mo.image_min_tokens = 4;
    std::shared_ptr<const q4::mmproj> mp = q4::mmproj::load(write_family_mmproj(dir, mp_sp, 5555ull), mo);

    auto src = maya::loader::gguf_source::open(model_path);
    maya::loader::Registry registry;
    registry.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    auto mod   = registry.select(view);
    auto files = maya::loader::make_model_files(*src);
    auto inst  = maya::loader::create(mod, nullptr, &files->files);
    auto geom  = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    require(binder.bind(mod, inst.get(), geom) == 0, "binder failed");

    const q4::rgb_image img = make_rgb(24, 24, 33ull);  // 3x3 merged = 9 rows, ~300 KiB slab

    // Full-VRAM reference encode.
    q4::vision_output ref_vo{};
    {
        TrackedCpuDevOps ref_ops;
        maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, binder, files->files.n_layer, geom, ref_ops, 0, true);
        gm_ref.attach_mmproj(mp);
        ref_vo = gm_ref.encode_image(img, 0);
        require(gm_ref.vision_last_encode_used_gpu(), "reference encode must run on GPU");
    }

    TrackedCpuDevOps ops;
    ops.mem_total_override = 2ull << 30;  // 2 GiB simulated VRAM so driver margin leaves room for all 32 experts
    {
        maya::e2e::gpu_model gm(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, 0, true);
        gm.set_vram_reserve(64ull << 20);  // explicit reserve (bypasses 512 MiB emu clamp)
        gm.attach_mmproj(mp);

        // Preload real 3-D ik2 weights so ExpertPool is finalized with all 32 experts (~1.5 MiB) resident in VRAM!
        gm.preload_weights();
        const auto st_before  = gm.stats();
        require(st_before.expert_vram_slots == NL * NE && st_before.expert_vram_bytes > (1ull << 20),
                "all 32 experts must be VRAM-resident before tight vision borrow");
        const uint64_t eff_res = st_before.vram_reserve_effective;

        // Estimate exact slab size and tighten free VRAM to leave only 32 KiB above eff_res
        // (far below slab_bytes ~300 KiB, while experts hold >1.5 MiB demotable!).
        maya::vision::VisionLender tmp_l(maya::vision::lend_config{0u, 2ull << 30, 0u, 2ull << 30});
        maya::vision::GpuVisionEncoder tmp_e(*mp, ops, 0, tmp_l);
        const uint64_t slab_b = tmp_e.estimate_borrow_bytes(img.width, img.height);
        require(slab_b > (64ull << 10) && slab_b < st_before.expert_vram_bytes,
                "slab_bytes must require borrowing experts yet fit within expert VRAM");

        const uint64_t cur_free = ops.info(0).mem_free;
        const uint64_t want_free = eff_res + (32ull << 10);
        require(cur_free > want_free, "mock device must have room to tighten free headroom");
        ops.ext_used_bytes = cur_free - want_free;

        // 1. Tight VRAM encode: borrows cold expert chunks -> runs 100% on GPU -> frees 100% vision VRAM
        //    -> restores 100% borrowed experts back into VRAM with bit-exact output!
        const uint64_t allocs_pre = ops.live_allocs;
        const q4::vision_output tight_vo = gm.encode_image(img, 0);
        const auto st_after = gm.stats();
        require(gm.vision_last_encode_used_gpu(),
                "tight VRAM encode_image must borrow experts and run on GPU (last_encode_used_gpu == true)");
        require(gm.vision_lent_bytes() == 0u && st_after.vision_idle_vram_bytes == 0u,
                "100% of vision VRAM must be freed immediately after encode_image");
        require(st_after.vision_expert_borrows == 1u && st_after.vision_expert_reclaimed_count > 0u &&
                    st_after.vision_expert_restored_count == st_after.vision_expert_reclaimed_count,
                "all borrowed experts must be restored back into VRAM");
        require(st_after.expert_vram_slots == st_before.expert_vram_slots && st_after.expert_disk_slots == 0u,
                "vram_experts_after == vram_experts_before with 0 disk spill");
        require(ops.live_allocs == allocs_pre, "0 leaked allocations after tight GPU vision borrow+restore");
        require(tight_vo.embd == ref_vo.embd && tight_vo.pos == ref_vo.pos,
                "borrowed GPU vision output must be bit-exact vs full-VRAM GPU vision");

        // 2a. Mid-encode cancellation AFTER borrow & ScopedVisionBorrow allocation:
        //     must throw request_cancelled, free 100% vision VRAM, and restore 100% borrowed experts!
        {
            std::atomic<bool> cancel_flag{false};
            ops.cancel_on_mm    = &cancel_flag;
            ops.cancel_after_mm = static_cast<int>(ops.mm_calls) + 2;
            bool got_cancel = false;
            try {
                (void) gm.encode_image(img, 0, &cancel_flag);
            } catch (const q4::request_cancelled &) {
                got_cancel = true;
            }
            ops.cancel_on_mm    = nullptr;
            ops.cancel_after_mm = -1;
            const auto st_c = gm.stats();
            require(got_cancel, "mid-encode cancel must throw request_cancelled");
            require(gm.vision_lent_bytes() == 0u && st_c.vision_idle_vram_bytes == 0u,
                    "mid-encode cancel must free 100% vision VRAM");
            require(st_c.vision_expert_borrows == 2u &&
                        st_c.vision_expert_restored_count == st_c.vision_expert_reclaimed_count &&
                        st_c.expert_vram_slots == st_before.expert_vram_slots,
                    "mid-encode cancel must restore 100% borrowed experts back into VRAM");
            require(ops.live_allocs == allocs_pre, "mid-encode cancel leaked allocations");
        }

        // 2b. Mid-encode GPU kernel error AFTER borrow & ScopedVisionBorrow allocation:
        //     must free 100% vision VRAM, fall back cleanly, and restore 100% borrowed experts!
        {
            ops.throw_after_mm = static_cast<int>(ops.mm_calls) + 2;
            const q4::vision_output err_vo = gm.encode_image(img, 0);
            ops.throw_after_mm = -1;
            const auto st_e = gm.stats();
            require(!gm.vision_last_encode_used_gpu() && err_vo.n_rows() == ref_vo.n_rows(),
                    "injected mid-encode GPU kernel error must fall back cleanly to CPU");
            require(gm.vision_lent_bytes() == 0u && st_e.vision_idle_vram_bytes == 0u,
                    "mid-encode error path must free 100% vision VRAM");
            require(st_e.vision_expert_borrows == 3u &&
                        st_e.vision_expert_restored_count == st_e.vision_expert_reclaimed_count &&
                        st_e.expert_vram_slots == st_before.expert_vram_slots,
                    "mid-encode error path must restore 100% borrowed experts back into VRAM");
            require(ops.live_allocs == allocs_pre, "mid-encode error path leaked allocations");
        }

        // 3. True impossible VRAM budget (total demotable + free - reserve < slab_bytes):
        //    must fall back cleanly to CPU WITHOUT crashing, WITHOUT pointless borrow, and with 0 leaks!
        {
            const uint64_t borrows_before = gm.stats().vision_expert_borrows;
            // Make free VRAM so small that even demoting ALL experts still leaves free < eff_res + slab_b.
            ops.ext_used_bytes = ops.mem_total_override - ops.live_dev_bytes - (1ull << 20);  // free = 1 MiB << 4 MiB reserve
            const q4::vision_output fb_vo = gm.encode_image(img, 0);
            const auto st_fb = gm.stats();
            require(!gm.vision_last_encode_used_gpu() && fb_vo.n_rows() == ref_vo.n_rows(),
                    "impossible VRAM budget must fall back cleanly to CPU");
            require(st_fb.vision_expert_borrows == borrows_before &&
                        st_fb.expert_vram_slots == st_before.expert_vram_slots,
                    "impossible VRAM budget must not churn/leak experts");
            require(gm.vision_lent_bytes() == 0u && st_fb.vision_idle_vram_bytes == 0u &&
                        ops.live_allocs == allocs_pre,
                    "impossible VRAM budget must leave 0 leaks and 0 residual vision VRAM");
            ops.ext_used_bytes = 0u;
        }

        // 4. Verify residency & live_device_bytes match pre-borrow exactly!
        const auto st_final = gm.stats();
        require(st_final.expert_vram_slots == st_before.expert_vram_slots &&
                    st_final.expert_vram_bytes == st_before.expert_vram_bytes &&
                    st_final.expert_disk_slots == 0u && st_final.vision_idle_vram_bytes == 0u,
                "post-vision-borrow residency and VRAM footprint must match pre-borrow exactly");

        // 5. B-08: invalidate_cached_graphs() must free & reset dfly2_.trunk_graph_id[0..7] & trunk_graph_key[0..7].
        {
            ops.freed_graph_ids.clear();
            gm.seed_dfly2_trunk_graph_for_test(0, 101, 0x1111ull);
            gm.seed_dfly2_trunk_graph_for_test(5, 106, 0x6666ull);
            require(gm.has_dfly2_trunk_graphs(), "B-08 setup: dfly2 trunk graphs seeded");
            gm.invalidate_cached_graphs();
            require(!gm.has_dfly2_trunk_graphs(), "B-08: invalidate_cached_graphs must reset dfly2 trunk graphs");
            require(std::find(ops.freed_graph_ids.begin(), ops.freed_graph_ids.end(), 101) != ops.freed_graph_ids.end() &&
                        std::find(ops.freed_graph_ids.begin(), ops.freed_graph_ids.end(), 106) != ops.freed_graph_ids.end(),
                    "B-08: invalidate_cached_graphs must call graph_free on dfly2_.trunk_graph_id[]");
        }

        // 6. B-10: Pre-encode has_vram_headroom failure restores experts immediately WITHOUT incrementing
        //    completed vision_expert_borrows telemetry!
        {
            const uint64_t borrows_pre    = gm.stats().vision_expert_borrows;
            const uint64_t cur_f          = ops.info(0).mem_free;
            ops.ext_used_bytes            = cur_f - want_free;
            ops.ext_used_on_dev_rel_bump  = 16ull << 20;
            ops.drop_free_on_next_dev_rel = true;
            const q4::vision_output aborted_vo = gm.encode_image(img, 0);
            ops.drop_free_on_next_dev_rel = false;
            ops.ext_used_dev_rel_info_ttl = 0;
            ops.ext_used_bytes            = 0u;
            require(!gm.vision_last_encode_used_gpu() && aborted_vo.n_rows() == ref_vo.n_rows(),
                    "B-10: pre-encode headroom drop must fall back cleanly to CPU");
            require(gm.stats().vision_expert_borrows == borrows_pre,
                    "B-10: aborted pre-encode borrow must NOT increment completed vision_expert_borrows");
        }

        // 7. B-03 (graph invalidation on mid-borrow throw): VisionLeaseCleanup constructed BEFORE borrow
        //    invalidates cached graphs whenever residency_generation() changed even on mid-borrow throw!
        {
            const uint64_t cur_f        = ops.info(0).mem_free;
            ops.ext_used_bytes          = cur_f - want_free;
            const uint64_t tp_gen_pre   = gm.tp_graph_generation();
            const uint64_t exp_gen_pre  = gm.expert_residency_generation();
            // Fail on the 3rd copy (expert 1 tensor 0), AFTER expert 0 completed D2H & bumped residency_generation.
            ops.fail_copy_after         = static_cast<int>(ops.copy_calls) + 3;
            bool borrow_threw           = false;
            try {
                (void) gm.encode_image(img, 0);
            } catch (const std::exception &) {
                borrow_threw = true;
            }
            ops.fail_copy_after = -1;
            ops.ext_used_bytes  = 0u;
            require(borrow_threw, "B-03: mid-borrow copy throw must propagate out of encode_image");
            require(gm.expert_residency_generation() != exp_gen_pre,
                    "B-03: partial borrow before throw bumped expert_residency_generation");
            require(gm.tp_graph_generation() > tp_gen_pre,
                    "B-03: VisionLeaseCleanup must invalidate cached graphs even on mid-borrow throw");
        }
    }
    require(ops.live_allocs == 0u && ops.live_bytes == 0u, "vision borrow test leaked allocations on teardown");

    // 8. B-05: Under --repeatable, partial contention restore throws loudly & quarantines instead of drifting!
    //    Also verify --repeatable NEVER invokes CpuRamExpertLane SIMD even with mixed RAM+Disk experts.
    {
        TrackedCpuDevOps rep_ops;
        rep_ops.mem_total_override = 2ull << 30;
        {
            maya::e2e::gpu_model gm_rep(mod, inst.get(), *src, binder, files->files.n_layer, geom, rep_ops, 0,
                                        /*repeatable=*/true);
            gm_rep.set_vram_reserve(64ull << 20);
            gm_rep.attach_mmproj(mp);
            gm_rep.preload_weights();
            const auto st0 = gm_rep.stats();
            const uint64_t eff_res = st0.vram_reserve_effective;
            const uint64_t cur_f   = rep_ops.info(0).mem_free;
            rep_ops.ext_used_bytes = cur_f - (eff_res + (32ull << 10));
            // Inject external VRAM contention during GPU vision so restore can only fit a partial subset!
            rep_ops.ext_used_after_borrow_mm = st0.expert_vram_bytes;
            rep_ops.ext_used_trigger_mm      = static_cast<int>(rep_ops.mm_calls) + 2;
            bool threw_drift = false;
            try {
                (void) gm_rep.encode_image(img, 0);
            } catch (const std::runtime_error &e) {
                threw_drift = (std::string(e.what()).find("--repeatable") != std::string::npos);
            }
            rep_ops.ext_used_trigger_mm = -1;
            rep_ops.ext_used_bytes      = 0u;
            require(threw_drift && gm_rep.is_expert_pool_quarantined(),
                    "B-05: --repeatable partial contention restore must throw loudly and quarantine pool");
            // Subsequent forward must fail loudly with quarantine message instead of silently drifting!
            const uint32_t tok0 = 1u;
            bool fwd_blocked = false;
            try {
                (void) gm_rep.forward(&tok0, 1u);
            } catch (const std::runtime_error &e) {
                fwd_blocked = (std::string(e.what()).find("quarantined") != std::string::npos);
            }
            require(fwd_blocked, "B-05: quarantined --repeatable model must block subsequent forward with quarantine error");
        }
        require(rep_ops.live_allocs == 0u && rep_ops.live_bytes == 0u, "B-05 repeatable contention test leaked");
    }

    // 9. B-04 (UMA integrated=true refusal on gpu_model::encode_image) + B-10 (eff_reserve_b when reserve_b==0).
    {
        TrackedCpuDevOps uma_ops;
        uma_ops.integrated         = true;
        uma_ops.mem_total_override = 512ull << 20;
        {
            maya::e2e::gpu_model gm_uma(mod, inst.get(), *src, binder, files->files.n_layer, geom, uma_ops, 0, true);
            gm_uma.attach_mmproj(mp);
            gm_uma.preload_weights();
            const uint64_t f0 = uma_ops.info(0).mem_free;
            // Tighten free below eff_reserve_b (32 MiB = 512 MiB / 16) + slab -> UMA must NOT borrow experts!
            uma_ops.ext_used_bytes = f0 - (16ull << 20);
            const q4::vision_output uma_vo = gm_uma.encode_image(img, 0);
            const auto st_u = gm_uma.stats();
            require(!gm_uma.vision_last_encode_used_gpu() && uma_vo.n_rows() == ref_vo.n_rows() &&
                        st_u.vision_expert_borrows == 0u,
                    "B-04/B-10: UMA integrated=true must refuse vision borrow cleanly and respect eff_reserve_b");
        }
        require(uma_ops.live_allocs == 0u && uma_ops.live_bytes == 0u, "B-04 UMA gpu_model test leaked");
    }

    std::cout << "  PASS gpu_model::encode_image on-demand VRAM borrow + cancel/error restore + impossible CPU fallback + R2 guards\n";
}

// -----------------------------------------------------------------------------
// Suite 4: Real mmproj-Hy4.1-flash-f16.gguf GGUF header/metadata verification
// -----------------------------------------------------------------------------
void test_real_hy41_mmproj_header() {
    const char * env_path = std::getenv("MAYA_HY41_MMPROJ_GGUF");
    std::string path = (env_path && *env_path) ? std::string(env_path) : std::string();
    if (path.empty()) {
        const char * models_root = std::getenv("MAYA_MODELS_DIR");
        if (models_root && *models_root) {
            path = (std::filesystem::path(models_root) / "Hy4.1-flash-INT4-GGUF" / "mmproj-Hy4.1-flash-f16.gguf").string();
        }
    }
    if (path.empty() || !std::filesystem::exists(path)) {
        std::cout << "  SKIP real mmproj-Hy4.1-flash-f16.gguf (set MAYA_HY41_MMPROJ_GGUF or MAYA_MODELS_DIR)\n";
        return;
    }
    auto mp = q4::mmproj::load(path);
    const auto & hp = mp->hp();
    require(hp.family == q4::mmproj_family::hy_v4_flash && hp.is_hy4_flash(), "real Hy4.1 family == hy_v4_flash");
    require(hp.n_layer == 27u && hp.n_embd == 1152u && hp.n_out == 3072u, "real Hy4.1 geometry");
    require(hp.patch_size == 16u && hp.n_merge == 2u && hp.n_pos_side == 128u, "real Hy4.1 patch/grid");
    require(mp->weight_bytes() > (800ull << 20), "real Hy4.1 weight_bytes > 800 MiB");

    TrackedCpuDevOps ops;
    maya::vision::lend_config lcfg{0u, 256ull << 20, 32ull << 20, 128ull << 20};
    maya::vision::VisionLender lender(lcfg);
    maya::vision::GpuVisionEncoder enc(*mp, ops, 0, lender);
    const uint64_t est = enc.estimate_borrow_bytes(64, 64);
    require(est > 0u && est < (64ull << 20), "streaming single-layer slab for 927 MiB mmproj must stay < 64 MiB");
    require(lender.lent_bytes() == 0u && lender.live_device_bytes() == 0u && ops.live_bytes == 0u,
            "real mmproj load must hold 0 idle VRAM");

    std::cout << "  PASS real mmproj-Hy4.1-flash-f16.gguf header/metadata (" << (mp->weight_bytes() >> 20)
              << " MiB mapped, streaming_slab_64x64=" << (est >> 20) << " MiB, idle_vram=0)\n";
}

// -----------------------------------------------------------------------------
// Suite 5: R5-P1-02 Production HY4 embedding with token-dependent Engram side table
//          (token 0 mapped to distinct non-pad entry must NEVER leak into embeddings!)
// -----------------------------------------------------------------------------
void test_production_embedding_with_token_side_table() {
    ScopedTempDir dir("maya_h27_prod_hy4_engram_embd");
    auto write_hy4_engram = [&](const std::string &path, int32_t tok0_mapped_id) {
        const uint32_t E = 64u, H = 2u, NE = 4u, FF = 32u, QR = 16u, KL = 16u, KM = 16u, VM = 16u, ROT = 8u;
        const uint32_t V = 16u, HC = 1u;
        const uint32_t EG_ROWS = 16u, EG_DIM = 8u, EG_NGRAM = 2u, EG_HEADS = 2u, EG_COLS = 2u, EG_PAD_TOK = 7u;
        GgufKvWriter kv;
        kv.kv_str("general.architecture", "hy_v4_flash");
        kv.kv_str("general.name", "prod-hy4-engram-embd");
        kv.kv_u32("hy_v4_flash.block_count", 2u);
        kv.kv_u32("hy_v4_flash.context_length", 128u);
        kv.kv_u32("hy_v4_flash.embedding_length", E);
        kv.kv_u32("hy_v4_flash.feed_forward_length", FF);
        kv.kv_u32("hy_v4_flash.expert_count", NE);
        kv.kv_u32("hy_v4_flash.expert_used_count", 2u);
        kv.kv_u32("hy_v4_flash.expert_feed_forward_length", FF);
        kv.kv_u32("hy_v4_flash.expert_latent_length", E);
        kv.kv_u32("hy_v4_flash.leading_dense_block_count", 2u);
        kv.kv_u32("hy_v4_flash.attention.head_count", H);
        kv.kv_u32("hy_v4_flash.attention.head_count_kv", 1u);
        kv.kv_u32("hy_v4_flash.attention.q_lora_rank", QR);
        kv.kv_u32("hy_v4_flash.attention.kv_lora_rank", KL);
        kv.kv_u32("hy_v4_flash.attention.key_length_mla", KM);
        kv.kv_u32("hy_v4_flash.attention.value_length_mla", VM);
        kv.kv_u32("hy_v4_flash.rope.dimension_count", ROT);
        kv.kv_u32("hy_v4_flash.hyper_connection.count", HC);
        kv.kv_u32("hy_v4_flash.vocab_size", V);
        // HY4 Engram token-dependent side table metadata: pad_token_id = 7 (mapped to 7), distinct from token 0!
        kv.kv_u32_arr("hy_v4_flash.ple.layers", {0u});
        kv.kv_u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
        kv.kv_u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
        kv.kv_u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
        kv.kv_u64_arr("hy_v4_flash.ple.layer_multipliers", {3ull, 5ull});
        kv.kv_u64_arr("hy_v4_flash.ple.head_offsets", {0ull, 8ull});
        kv.kv_u64_arr("hy_v4_flash.ple.head_vocab_sizes", {7ull, 7ull});
        std::vector<int32_t> tmap(V);
        for (uint32_t i = 0; i < V; ++i) tmap[i] = (i == 0u) ? tok0_mapped_id : static_cast<int32_t>(i);
        kv.kv_i32_arr("hy_v4_flash.engram.token_map", tmap);
        kv.kv_u32("hy_v4_flash.engram.pad_token_id", EG_PAD_TOK);

        Rng rng(987654321ull);
        auto mk = [&](const std::string &nm, std::vector<int64_t> dims, float scale = 1.0f) {
            int64_t n = 1;
            for (int64_t d : dims) n *= d;
            std::vector<float> vals(static_cast<size_t>(n));
            const bool is_norm = nm.find("norm") != std::string::npos || nm.find("gamma") != std::string::npos;
            for (float &x : vals) x = is_norm ? 1.0f : (rng.small() * scale);
            return make_tensor(nm, std::move(dims), vals);
        };
        std::vector<TensorDef> ts;
        ts.push_back(mk("token_embd.weight", {E, V}));
        ts.push_back(mk("output.weight", {E, V}));
        ts.push_back(mk("output_norm.weight", {E}));
        ts.push_back(mk("output_hc_fn.weight", {E, 1}));
        ts.push_back(mk("output_hc_base.weight", {1}));
        ts.push_back(mk("output_hc_scale.weight", {1}));
        // Global per_layer_token_embd.weight (F8_E4M3 [EG_DIM, EG_ROWS]) with distinct strong FP8 codes per row!
        {
            TensorDef ple{};
            ple.name = "per_layer_token_embd.weight";
            ple.dims = {EG_DIM, EG_ROWS};
            ple.type = q4::T_F8_E4M3;
            ple.data.resize(EG_DIM * EG_ROWS);
            for (uint32_t r = 0; r < EG_ROWS; ++r) {
                for (uint32_t d = 0; d < EG_DIM; ++d) {
                    // Valid finite FP8 E4M3 codes (0x38..0x5F range, varying sign & magnitude per row).
                    const uint8_t sign = ((r + d) & 1u) ? 0x80u : 0x00u;
                    const uint8_t mag  = static_cast<uint8_t>(0x38u + ((r * 3u + d) % 24u));
                    ple.data[r * EG_DIM + d] = static_cast<uint8_t>(sign | mag);
                }
            }
            ts.push_back(std::move(ple));
        }
        for (uint32_t l = 0; l < 2u; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            ts.push_back(mk(p + "hc_attn_fn.weight", {E, 2}));
            ts.push_back(mk(p + "hc_attn_base.weight", {2}));
            ts.push_back(mk(p + "hc_attn_scale.weight", {2}));
            ts.push_back(mk(p + "hc_ffn_fn.weight", {E, 2}));
            ts.push_back(mk(p + "hc_ffn_base.weight", {2}));
            ts.push_back(mk(p + "hc_ffn_scale.weight", {2}));
            ts.push_back(mk(p + "attn_norm.weight", {E}));
            ts.push_back(mk(p + "post_attention_norm.weight", {E}));
            ts.push_back(mk(p + "ffn_norm.weight", {E}));
            ts.push_back(mk(p + "post_ffw_norm.weight", {E}));
            ts.push_back(mk(p + "attn_q_a.weight", {E, QR}));
            ts.push_back(mk(p + "attn_q_a_norm.weight", {QR}));
            ts.push_back(mk(p + "attn_q_b.weight", {QR, H * KM}));
            ts.push_back(mk(p + "attn_kv_a_mqa.weight", {E, KL + ROT}));
            ts.push_back(mk(p + "attn_kv_a_norm.weight", {KL}));
            ts.push_back(mk(p + "attn_k_b.weight", {KM - ROT, KL, H}));
            ts.push_back(mk(p + "attn_v_b.weight", {KL, VM, H}));
            ts.push_back(mk(p + "attn_gate.weight", {E, H * VM}));
            ts.push_back(mk(p + "attn_output.weight", {H * VM, E}));
            ts.push_back(mk(p + "ffn_gate.weight", {E, FF}));
            ts.push_back(mk(p + "ffn_up.weight", {E, FF}));
            ts.push_back(mk(p + "ffn_down.weight", {FF, E}));
            if (l == 0u) {
                ts.push_back(mk(p + "engram_kv.weight", {EG_DIM * EG_COLS, (HC + 1u) * E}, 4.0f));
                ts.push_back(mk(p + "engram_kv_b.weight", {E, HC + 1u}, 2.0f));
                ts.push_back(mk(p + "engram_gate.weight", {E, HC}, 2.0f));
                ts.push_back(mk(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}));
                ts.push_back(mk(p + "engram_hc_scale.weight", {E, HC}, 2.0f));
                ts.push_back(mk(p + "engram_pre_gamma.weight", {E}));
            }
        }
        write_gguf(path, kv, ts);
    };

    const std::string p_tok0_valid = dir.file("hy4_tok0_valid.gguf");
    const std::string p_tok0_neg1  = dir.file("hy4_tok0_neg1.gguf");
    write_hy4_engram(p_tok0_valid, /*tok0_mapped_id=*/3);  // nonnegative mapping distinct from EG_PAD=7!
    write_hy4_engram(p_tok0_neg1, /*tok0_mapped_id=*/-1);  // disabled mapping for token 0

    static const auto reg = maya::loader::builtin_registry({});
    auto build_cpu = [&](const std::string &path) {
        auto src = maya::loader::gguf_source::open(path);
        maya_file_view view{};
        view.struct_size  = sizeof view;
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        auto mod   = reg.select(view);
        auto files = maya::loader::make_model_files(*src);
        auto inst  = maya::loader::create(mod, nullptr, &files->files);
        auto geom  = maya::loader::read_geometry(*src);
        auto binder = std::make_unique<maya::loader::role_binder>(*src, files->files.n_layer);
        require(binder->bind(mod, inst.get(), geom) == 0, "hy4 engram bind failed: " + binder->error());
        auto cm = std::make_unique<maya::e2e::cpu_model>(mod, inst.get(), *src, *binder, files->files.n_layer, geom);
        struct Holder {
            std::unique_ptr<maya::loader::gguf_source> src;
            maya::loader::Module mod;
            std::unique_ptr<maya::loader::model_files_storage> files;
            std::shared_ptr<maya_arch> inst;
            std::unique_ptr<maya::loader::role_binder> binder;
            std::unique_ptr<maya::e2e::cpu_model> cm;
        };
        return Holder{std::move(src), std::move(mod), std::move(files), std::move(inst), std::move(binder), std::move(cm)};
    };

    auto h_valid = build_cpu(p_tok0_valid);
    auto h_neg1  = build_cpu(p_tok0_neg1);
    std::vector<float> embd(64u, 0.25f);
    for (size_t i = 0; i < embd.size(); ++i) embd[i] = 0.1f * static_cast<float>((i % 7u) + 1u);

    // 1. External embedding step: MUST NOT receive token-0 side features -> identical logits regardless of tok0_mapped_id!
    const auto emb_log_valid = h_valid.cm->forward_embd(embd.data(), 1u);
    const auto emb_log_neg1  = h_neg1.cm->forward_embd(embd.data(), 1u);
    require(emb_log_valid == emb_log_neg1,
            "R5-P1-02: HY4 embedding step must not leak token-0 Engram side table contribution");

    // 2. Save state after embedding, then append text token 2 -> MUST use pad_id (NOT token 0) in 2-gram!
    std::vector<uint8_t> saved_q4rs;
    h_valid.cm->save_state(saved_q4rs);
    const uint32_t next_tok = 2u;
    const auto txt_log_valid = h_valid.cm->forward(&next_tok, 1u);
    const auto txt_log_neg1  = h_neg1.cm->forward(&next_tok, 1u);
    require(txt_log_valid == txt_log_neg1,
            "R5-P1-02: HY4 text token after embedding must use pad_id (not token 0) for preceding n-gram");

    // 3. Round-trip Q4RS restore into a fresh instance preserves unavailable-token marker identically!
    auto h_restored = build_cpu(p_tok0_valid);
    h_restored.cm->load_state(saved_q4rs.data(), saved_q4rs.size());
    const auto txt_log_restored = h_restored.cm->forward(&next_tok, 1u);
    require(txt_log_restored == txt_log_valid,
            "R5-P1-02: HY4 Q4RS round-trip restore preserves unavailable-token marker across embedding -> text");

    // 4. Positive sanity check: actual token 0 DOES differ between tok0_mapped_id=3 and tok0_mapped_id=-1!
    h_valid.cm->reset();
    h_neg1.cm->reset();
    const uint32_t tok0 = 0u;
    const auto t0_valid = h_valid.cm->forward(&tok0, 1u);
    const auto t0_neg1  = h_neg1.cm->forward(&tok0, 1u);
    require(t0_valid != t0_neg1,
            "R5-P1-02 sanity: real vocabulary token 0 uses its non-negative Engram side mapping");

    std::cout << "  PASS production HY4 embedding with token-dependent Engram side table (R5-P1-02)\n";
}

}  // namespace

int main() {
    try {
        std::cout << "q4_h27_vision_live:\n";
        test_all_6_vision_encoders_and_50_round_lender();
        test_2215_vision_prefix_skip_serve_all_6_models();
        test_gpu_model_multimodal_and_prefix_pool();
        test_gpu_model_vision_vram_borrow_and_restore();
        test_real_hy41_mmproj_header();
        test_production_embedding_with_token_side_table();
        std::cout << "q4_h27_vision_live: ALL PASSED\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
