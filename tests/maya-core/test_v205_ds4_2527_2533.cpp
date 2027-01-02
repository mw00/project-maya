// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// Regression test suite covering the 8 targeted DS4 10-GPU, vision pack, and
// runtime ISA fixes (#2476 and #2527 through #2533):
//   A (#2476): cpu_ram_lane.cpp unconditional runtime Sprint ISA check for IQ2_*.
//   B (#2527): inspect.cpp normalize_kv_token mla_fp4/mlafp4 -> nvfp4 reconciliation.
//   C (#2528): module_backend.cpp staged DS4 DSpark attachment on head stage only + telemetry propagation.
//   D (#2529): gpu_model.cpp finalize_expert_pool single-deduction budget on 10x RTX 3090 geometry.
//   E (#2530): runtime_policy.h + gpu_model.cpp exact power-of-two 524288 DS4 KV headroom and cap.
//   F (#2531): verify_window=0 staged pipeline --drafting auto guard vs explicit/require-mtp.
//   G (#2532): --mmproj vision.json / vision.bin / vision/ dir across q4_mmproj, q4_check, module_backend.
//   H (#2533): multi_gpu_plan.cpp 10..16 GPU homogeneous DS4 TP groups + head_extra_bytes weighting.

#include "cpu/q4_cpu_hybrid_sprint.h"
#include "q4_backend.h"
#include "q4_check.h"
#include "q4_dev.h"
#include "q4_draft_cal.h"
#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_common.h"
#include "gpu/q4a_dflash2.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_fb.h"
#include "gpu/q4a_gdn.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_norm.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/backend/provider.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/runtime_policy.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"
#include "test_prod_gguf_helper.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char *expr, const std::string &msg, int line) {
    if (cond) {
        ++g_pass;
    } else {
        std::fprintf(stderr, "FAIL [line %d]: %s (%s)\n", line, expr, msg.c_str());
        ++g_fail;
    }
}

#define CHECK(cond, msg) check_impl((cond), #cond, (msg), __LINE__)

void set_env_var(const char *k, const char *v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

struct ScopedEnv {
    std::string key;
    bool        had_old = false;
    std::string old_val;

    ScopedEnv(const char *k, const char *v) : key(k ? k : "") {
        if (const char *cur = std::getenv(key.c_str())) {
            had_old = true;
            old_val = cur;
        }
        set_env_var(key.c_str(), v);
    }
    ~ScopedEnv() {
        set_env_var(key.c_str(), had_old ? old_val.c_str() : nullptr);
    }
    ScopedEnv(const ScopedEnv &)            = delete;
    ScopedEnv &operator=(const ScopedEnv &) = delete;
};

struct TempDir {
    std::filesystem::path root;

    explicit TempDir(const char *tag) {
        const auto base    = std::filesystem::temp_directory_path();
        const uint64_t ptr = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this));
        for (uint64_t k = 0; k < 256u; ++k) {
            auto p = base / (std::string("maya_v205_2527_2533_") + tag + "_" +
                             std::to_string(ptr ^ (k * 0x9e3779b9ull)));
            std::error_code ec;
            if (std::filesystem::create_directories(p, ec) && !ec) {
                root = p;
                return;
            }
        }
        throw std::runtime_error("cannot create temp dir");
    }
    ~TempDir() {
        std::error_code ec;
        if (!root.empty()) std::filesystem::remove_all(root, ec);
    }
    std::string file(const std::string &name) const { return (root / name).string(); }
};

struct LoadedModelBundle {
    std::unique_ptr<maya::loader::gguf_source>         source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module                               module;
    std::shared_ptr<maya_arch>                         instance;
    maya::loader::geometry_values                      geom;
    std::unique_ptr<maya::loader::role_binder>         binder;
};

LoadedModelBundle open_bundle(const std::string &path) {
    auto reg = maya::loader::builtin_registry(maya::loader::Paths{});
    LoadedModelBundle out;
    out.source = maya::loader::gguf_source::open(path);
    out.files  = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size  = sizeof view;
    view.format       = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module        = reg.select(view);
    out.instance      = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom          = maya::loader::read_geometry(*out.source);
    out.binder        = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0) {
        throw std::runtime_error("bind failed: " + out.binder->error());
    }
    return out;
}

void write_compact_dspark_xs2_fixture(const std::string &bin_path, const std::string &json_path, uint32_t n_embd,
                                      bool matrix_fc = false) {
    const size_t fc_elems =
        matrix_fc ? (static_cast<size_t>(n_embd) * static_cast<size_t>(n_embd)) : static_cast<size_t>(n_embd);
    std::vector<float> fc(fc_elems, 0.25f);
    std::vector<float> cw(n_embd, 0.5f);
    std::vector<uint8_t> blob;
    auto push_f32 = [&](const std::vector<float> &v) -> uint64_t {
        while (blob.size() % 64u != 0u) blob.push_back(0u);
        const uint64_t off = blob.size();
        const uint8_t *p   = reinterpret_cast<const uint8_t *>(v.data());
        blob.insert(blob.end(), p, p + v.size() * sizeof(float));
        return off;
    };
    const uint64_t off_fc = push_f32(fc);
    const uint64_t off_cw = push_f32(cw);
    {
        std::ofstream bf(bin_path, std::ios::binary | std::ios::trunc);
        bf.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    {
        std::ofstream jf(json_path, std::ios::binary | std::ios::trunc);
        jf << "{\"config\":{\"dspark_block_size\":4,\"dspark_noise_token_id\":0,"
           << "\"dspark_markov_rank\":32,\"dspark_num_layers\":2,\"dspark_num_experts\":4},"
           << "\"tensors\":["
           << "[\"dspark.fc.weight\",\"F32\"," << off_fc << "," << (fc.size() * 4u) << ",";
        if (matrix_fc) {
            jf << "[" << n_embd << "," << n_embd << "]],";
        } else {
            jf << "[" << n_embd << "]],";
        }
        jf << "[\"confidence_head.weight\",\"F32\"," << off_cw << "," << (cw.size() * 4u) << ",[" << n_embd << "]]"
           << "]}\n";
    }
}

void write_moonvit_vision_pack(const std::filesystem::path &vdir, int64_t n_out, int64_t patch_sz = 2,
                               int64_t merge_sz = 3) {
    std::error_code ec;
    std::filesystem::create_directories(vdir, ec);
    const int64_t D = 16, H = 2, I = 32, P = patch_sz, M = merge_sz, O = n_out, nL = 2;
    std::vector<uint8_t> bin;
    struct Rec {
        std::string          name;
        std::string          dtype;
        uint64_t             off;
        uint64_t             nb;
        std::vector<int64_t> shape;
    };
    std::vector<Rec> recs;
    auto put_t = [&](const std::string &name, const std::string &dtype, std::vector<int64_t> shape, uint8_t fill) {
        const uint64_t elem_b = (dtype == "F32") ? 4u : 2u;
        uint64_t n            = 1u;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        const uint64_t nb  = n * elem_b;
        const uint64_t off = bin.size();
        bin.resize(static_cast<size_t>(off + nb), fill);
        const size_t pad = (256u - (bin.size() % 256u)) % 256u;
        bin.resize(bin.size() + pad, 0u);
        recs.push_back({name, dtype, off, nb, std::move(shape)});
    };

    put_t("aligner.w1.bias", "BF16", {O}, 0x11);
    put_t("aligner.w1.weight", "BF16", {O, D * M * M}, 0x12);
    put_t("aligner.w2.bias", "BF16", {O}, 0x13);
    put_t("aligner.w2.weight", "F32", {O, O}, 0x14);
    for (int64_t il = 0; il < nL; ++il) {
        const std::string b = "vision.blocks." + std::to_string(il) + ".";
        put_t(b + "norm1.weight", "BF16", {D}, 0x21);
        put_t(b + "norm2.weight", "BF16", {D}, 0x22);
        put_t(b + "attn.wqkv.weight", "BF16", {3 * D, D}, 0x23);
        put_t(b + "attn.wqkv.bias", "BF16", {3 * D}, 0x24);
        put_t(b + "attn.wo.weight", "BF16", {D, D}, 0x25);
        put_t(b + "attn.wo.bias", "BF16", {D}, 0x26);
        put_t(b + "mlp.w1.weight", "BF16", {2 * I, D}, 0x27);
        put_t(b + "mlp.w2.weight", "BF16", {D, I}, 0x28);
    }
    put_t("vision.norm.weight", "BF16", {D}, 0x31);
    put_t("vision.patch_embed.proj.bias", "BF16", {D}, 0x32);
    put_t("vision.patch_embed.proj.weight", "BF16", {D, 3 * P * P}, 0x33);
    put_t("image_start", "BF16", {O}, 0x41);
    put_t("image_newline", "BF16", {O}, 0x42);
    put_t("image_end", "BF16", {O}, 0x43);

    {
        std::ofstream bf(vdir / "vision.bin", std::ios::binary | std::ios::trunc);
        bf.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
    }
    std::ostringstream os;
    os << "{\"from\":\"test-ds4\",\"config\":{"
       << "\"vision.num_hidden_layers\":" << nL
       << ",\"vision.hidden_size\":" << D
       << ",\"vision.num_attention_heads\":" << H
       << ",\"vision.intermediate_size\":" << I
       << ",\"vision.patch_size\":" << P
       << ",\"vision.rope_theta\":10000"
       << ",\"vision.downsample_ratio\":" << M
       << ",\"vision.max_image_tokens\":512"
       << ",\"vision.min_pixels\":576"
       << ",\"image_token_id\":129264"
       << "},\"tensors\":[";
    for (size_t i = 0; i < recs.size(); ++i) {
        if (i) os << ",";
        os << "[\"" << recs[i].name << "\",\"" << recs[i].dtype << "\","
           << recs[i].off << "," << recs[i].nb << ",[";
        for (size_t d = 0; d < recs[i].shape.size(); ++d) {
            if (d) os << ",";
            os << recs[i].shape[d];
        }
        os << "]]";
    }
    os << "]}";
    std::ofstream jf(vdir / "vision.json", std::ios::binary | std::ios::trunc);
    jf << os.str();
}

// =============================================================================
// Lightweight Multi-GPU Mock Device Provider (tracks per-GPU VRAM accounting)
// =============================================================================

struct MockMultiGpuState {
    std::mutex           mtx;
    uint64_t             total_vram_per_dev = 24ull << 30;
    std::vector<uint64_t> pre_used_per_dev;
    std::vector<uint64_t> live_dev_bytes;
    std::vector<uint64_t> peak_dev_bytes;
};

MockMultiGpuState &mock_gpu_state() {
    static MockMultiGpuState st;
    return st;
}

class MockMultiGpuOps final : public q4_dev_ops {
public:
    explicit MockMultiGpuOps(const std::vector<int> &devs, bool /*repeatable*/)
        : devs_(devs.empty() ? std::vector<int>{0} : devs) {
        auto &st = mock_gpu_state();
        std::lock_guard<std::mutex> lk(st.mtx);
        const size_t need = std::max<size_t>(devs_.size(), 10u);
        if (st.live_dev_bytes.size() < need) st.live_dev_bytes.assign(need, 0ull);
        if (st.peak_dev_bytes.size() < need) st.peak_dev_bytes.assign(need, 0ull);
        if (st.pre_used_per_dev.size() < need) st.pre_used_per_dev.assign(need, 0ull);
    }

    ~MockMultiGpuOps() override {
        std::lock_guard<std::mutex> lk(alloc_mtx_);
        for (const auto &kv : allocs_) {
            ::operator delete(kv.first, std::align_val_t{256});
        }
        allocs_.clear();
    }

    int n_devices() const override { return static_cast<int>(devs_.size()); }

    q4_dev_info info(int dev) const override {
        const int phys = (dev >= 0 && static_cast<size_t>(dev) < devs_.size()) ? devs_[static_cast<size_t>(dev)] : dev;
        auto &st       = mock_gpu_state();
        uint64_t tot   = 24ull << 30;
        uint64_t used  = 0ull;
        {
            std::lock_guard<std::mutex> lk(st.mtx);
            tot = st.total_vram_per_dev;
            if (phys >= 0 && static_cast<size_t>(phys) < st.live_dev_bytes.size()) {
                used = st.live_dev_bytes[static_cast<size_t>(phys)] + st.pre_used_per_dev[static_cast<size_t>(phys)];
            }
        }
        q4_dev_info di{};
        di.index            = phys;
        di.backend          = "cuda";
        di.name             = "Mock RTX 3090";
        di.arch             = "sm_86";
        di.pci              = "0000:0" + std::to_string(std::max(0, phys)) + ":00.0";
        di.warp             = 32;
        di.n_cu             = 82;
        di.cc               = 86;
        di.mem_total        = tot;
        di.mem_free         = (tot > used) ? (tot - used) : 0ull;
        di.max_alloc        = tot;
        di.measured_bw_gbps = 936.0;
        di.integrated       = false;
        di.graphs           = false;
        return di;
    }

    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        const size_t actual = (bytes == 0u) ? 1u : bytes;
        const int phys = (dev >= 0 && static_cast<size_t>(dev) < devs_.size()) ? devs_[static_cast<size_t>(dev)] : dev;
        if (kind == q4_mem::device) {
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            if (phys >= 0 && static_cast<size_t>(phys) < st.live_dev_bytes.size()) {
                const uint64_t next = st.live_dev_bytes[static_cast<size_t>(phys)] +
                                      st.pre_used_per_dev[static_cast<size_t>(phys)] + static_cast<uint64_t>(bytes);
                if (next > st.total_vram_per_dev) {
                    throw std::bad_alloc();
                }
                st.live_dev_bytes[static_cast<size_t>(phys)] += static_cast<uint64_t>(bytes);
                st.peak_dev_bytes[static_cast<size_t>(phys)] =
                    std::max(st.peak_dev_bytes[static_cast<size_t>(phys)], st.live_dev_bytes[static_cast<size_t>(phys)]);
            }
        }
        void *p = ::operator new(actual, std::align_val_t{256});
        std::memset(p, 0, actual);
        std::lock_guard<std::mutex> lk(alloc_mtx_);
        allocs_[p] = {phys, bytes, kind};
        return p;
    }

    void release(int, void *p, q4_mem) override {
        if (!p) return;
        AllocRec rec{};
        {
            std::lock_guard<std::mutex> lk(alloc_mtx_);
            auto it = allocs_.find(p);
            if (it == allocs_.end()) return;
            rec = it->second;
            allocs_.erase(it);
        }
        if (rec.kind == q4_mem::device) {
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            if (rec.phys >= 0 && static_cast<size_t>(rec.phys) < st.live_dev_bytes.size()) {
                auto &cur = st.live_dev_bytes[static_cast<size_t>(rec.phys)];
                cur       = (cur >= rec.bytes) ? (cur - rec.bytes) : 0ull;
            }
        }
        ::operator delete(p, std::align_val_t{256});
    }

    void *device_ptr(void *host_mapped) const override { return host_mapped; }
    void copy(const q4_launch &, void *dst, const void *src, size_t bytes) override {
        if (bytes > 0u) std::memcpy(dst, src, bytes);
    }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override {
        if (n > 0u) std::memcpy(dst, src, n);
    }
    void fill(const q4_launch &, void *dst, int byte, size_t bytes) override {
        if (bytes > 0u) std::memset(dst, byte, bytes);
    }
    void sync(const q4_launch &) override {}
    int  event_record(const q4_launch &) override { return next_ev_.fetch_add(1); }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}

    void mm(const q4_launch &, const q4a_mm &) override {}
    void elem(const q4_launch &, const q4a_elem &) override {}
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
    void norm_rope_ext(const q4_launch &, const maya_norm_rope_desc &) override {}
    void epilogue_ext(const q4_launch &, const maya_epilogue_desc &) override {}
    void kda_ext(const q4_launch &, const maya_kda_desc &) override {}
    void mla_ext(const q4_launch &, const maya_mla_desc &) override {}
    void msa_ext(const q4_launch &, const maya_msa_desc &) override {}
    void swa_ext(const q4_launch &, const maya_swa_desc &) override {}
    void hc_stream_ext(const q4_launch &, const maya_hc_stream_desc &) override {}
    void kv_step_ext(const q4_launch &, const maya_kv_step_desc &) override {}
    void ik2_ext(const q4_launch &, const q4a_ik2 &) override {}
    void nc_ext(const q4_launch &, const q4a_nc &) override {}
    void glm53_ext(const q4_launch &, const q4a_glm53 &) override {}
    void ds4_ext(const q4_launch &, const q4a_ds4 &) override {}
    void hy4_ext(const q4_launch &, const q4a_hy4 &) override {}
    void selftest(const q4_launch &, const q4a_selftest &) override {}
    void fb(const q4_launch &, const q4a_fb &) override {}
    uint32_t load_kernel_blob(int, const void *, size_t) override { return 0u; }
    uint32_t get_kernel_fn(uint32_t, const char *, size_t) override { return 0u; }
    void launch_custom(const q4_launch &, uint32_t, uint32_t, uint32_t, const void *, size_t, uint32_t) override {}

private:
    struct AllocRec {
        int    phys  = 0;
        size_t bytes = 0;
        q4_mem kind  = q4_mem::device;
    };
    std::vector<int>                    devs_;
    std::mutex                          alloc_mtx_;
    std::unordered_map<void *, AllocRec> allocs_;
    std::atomic<int>                    next_ev_{1};
};

std::vector<q4_dev_info> probe_mock_10x3090() {
    MockMultiGpuOps tmp({0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, false);
    std::vector<q4_dev_info> out;
    for (int i = 0; i < tmp.n_devices(); ++i) out.push_back(tmp.info(i));
    return out;
}

MockMultiGpuOps *create_mock_10x3090(const std::vector<int> &devs, bool repeatable) {
    return new MockMultiGpuOps(devs, repeatable);
}

const maya_backend_ops_v1 *mock_10x3090_ops_table() {
    static const maya_backend_ops_v1 tbl =
        maya::backend::describe<MockMultiGpuOps, probe_mock_10x3090, create_mock_10x3090>();
    return &tbl;
}

void reset_mock_gpu_state(uint64_t total_vram = (24ull << 30)) {
    auto &st = mock_gpu_state();
    std::lock_guard<std::mutex> lk(st.mtx);
    st.total_vram_per_dev = total_vram;
    st.pre_used_per_dev.assign(10u, 0ull);
    st.live_dev_bytes.assign(10u, 0ull);
    st.peak_dev_bytes.assign(10u, 0ull);
}

// =============================================================================
// Fix A (#2476): Runtime Sprint ISA dispatch for IQ2_XXS / IQ2_XS / IQ2_S
// =============================================================================

void test_fix_a_2476_runtime_isa() {
    CHECK(q4::cpu::resolve_sprint_isa(q4::cpu::SprintIsa::Scalar) == q4::cpu::SprintIsa::Scalar,
          "#2476: resolve_sprint_isa(Scalar) resolves to Scalar");
    CHECK(q4::cpu::resolve_sprint_isa(q4::cpu::SprintIsa::Avx2) != q4::cpu::SprintIsa::Avx512,
          "#2476: resolve_sprint_isa(Avx2) never resolves to Avx512");
    const auto &feat = q4::cpu::features();
    const bool  host_has_avx512 = feat.avx512f && feat.avx512bw && feat.avx512vl && feat.avx512dq;
    const auto  auto_isa = q4::cpu::resolve_sprint_isa(q4::cpu::SprintIsa::Auto);
    CHECK((auto_isa == q4::cpu::SprintIsa::Avx512) == host_has_avx512 || !host_has_avx512,
          "#2476: runtime resolve_sprint_isa(Auto) matches host AVX-512 capability (never compile-time only)");

    // Exercise CpuRamExpertLane::eval_cpu_experts_host over IQ2_XXS, IQ2_XS, and IQ2_S
    // to confirm runtime ISA dispatch works cleanly and produces finite, consistent results.
    const uint32_t iq2_types[3] = {q4::T_IQ2_XXS, q4::T_IQ2_XS, q4::T_IQ2_S};
    const int32_t  E            = 256;
    const int32_t  NFF          = 256;
    const uint32_t NE           = 2u;

    std::vector<float> h_x(static_cast<size_t>(E));
    for (int32_t i = 0; i < E; ++i) {
        h_x[static_cast<size_t>(i)] = static_cast<float>(((i % 13) - 6)) * 0.05f;
    }

    for (uint32_t tcode : iq2_types) {
        const size_t rb = q4::row_bytes(tcode, E);
        CHECK(rb > 0u, "#2476: IQ2 row_bytes > 0");
        std::vector<uint8_t> g_raw(static_cast<size_t>(NE) * static_cast<size_t>(NFF) * rb);
        std::vector<uint8_t> u_raw(static_cast<size_t>(NE) * static_cast<size_t>(NFF) * rb);
        std::vector<uint8_t> d_raw(static_cast<size_t>(NE) * static_cast<size_t>(E) * rb);
        std::fill(g_raw.begin(), g_raw.end(), static_cast<uint8_t>(0u));
        std::fill(u_raw.begin(), u_raw.end(), static_cast<uint8_t>(0u));
        std::fill(d_raw.begin(), d_raw.end(), static_cast<uint8_t>(0u));
        const size_t blk_b = q4::row_bytes(tcode, 256);
        auto seed_blocks = [&](std::vector<uint8_t> &buf, uint8_t pat) {
            for (size_t off = 0; off + blk_b <= buf.size(); off += blk_b) {
                buf[off]     = 0x00u;
                buf[off + 1] = 0x34u;  // fp16 0.25
                for (size_t b = 2; b < blk_b; ++b) {
                    buf[off + b] = static_cast<uint8_t>((pat + b * 7u) & 0x7fu);
                }
            }
        };
        seed_blocks(g_raw, 11u);
        seed_blocks(u_raw, 23u);
        seed_blocks(d_raw, 37u);

        q4::gguf_tensor tg{}, tu{}, td{};
        tg.name = "blk.0.ffn_gate_exps.weight"; tg.type = tcode; tg.n_dims = 3;
        tg.ne[0] = E; tg.ne[1] = NFF; tg.ne[2] = NE; tg.nbytes = g_raw.size(); tg.data = g_raw.data();
        tu.name = "blk.0.ffn_up_exps.weight"; tu.type = tcode; tu.n_dims = 3;
        tu.ne[0] = E; tu.ne[1] = NFF; tu.ne[2] = NE; tu.nbytes = u_raw.size(); tu.data = u_raw.data();
        td.name = "blk.0.ffn_down_exps.weight"; td.type = tcode; td.n_dims = 3;
        td.ne[0] = NFF; td.ne[1] = E; td.ne[2] = NE; td.nbytes = d_raw.size(); td.data = d_raw.data();

        reset_mock_gpu_state(64ull << 20);
        MockMultiGpuOps ops({0}, true);
        q4_launch launch{};
        launch.dev   = 0;
        launch.queue = q4_queue_compute;

        maya::exec::ExpertPool pool;
        const uint32_t gid = pool.register_group(0u, NE, {&tg, &tu, &td});
        pool.finalize(ops, 0, launch, 0ull, "", /*vram_budget_override=*/1ull, 64ull << 20);

        const int32_t sel[1] = {0};
        const float   wts[1] = {1.0f};
        maya::exec::HybridMoEArgs args{};
        args.group  = gid;
        args.T      = 1;
        args.E      = E;
        args.NFF    = NFF;
        args.k_used = 1;
        args.h_sel  = sel;
        args.h_wts  = wts;

        maya::exec::CpuRamExpertLane lane(2);
        std::vector<float> out_run(static_cast<size_t>(E), 0.0f);
        const uint64_t n = lane.eval_cpu_experts_host(pool, args, h_x.data(), out_run.data());
        CHECK(n == 1u, "#2476: eval_cpu_experts_host ran 1 IQ2 expert cleanly");

        // Compare against explicit Scalar hybrid_gemm reference.
        std::vector<float> g_ref(static_cast<size_t>(NFF), 0.0f);
        std::vector<float> u_ref(static_cast<size_t>(NFF), 0.0f);
        std::vector<float> h_ref(static_cast<size_t>(NFF), 0.0f);
        std::vector<float> d_ref(static_cast<size_t>(E), 0.0f);
        q4::cpu::wmat_view wg{g_raw.data(), tcode, E, NFF, rb, nullptr};
        q4::cpu::wmat_view wu{u_raw.data(), tcode, E, NFF, rb, nullptr};
        q4::cpu::wmat_view wd{d_raw.data(), tcode, NFF, E, rb, nullptr};
        q4::cpu::hybrid_gemm(wg, h_x.data(), E, 1, g_ref.data(), NFF, nullptr, q4::cpu::SprintIsa::Scalar);
        q4::cpu::hybrid_gemm(wu, h_x.data(), E, 1, u_ref.data(), NFF, nullptr, q4::cpu::SprintIsa::Scalar);
        for (int32_t i = 0; i < NFF; ++i) {
            const float gv = g_ref[static_cast<size_t>(i)];
            h_ref[static_cast<size_t>(i)] = (gv / (1.0f + std::exp(-gv))) * u_ref[static_cast<size_t>(i)];
        }
        q4::cpu::hybrid_gemm(wd, h_ref.data(), NFF, 1, d_ref.data(), E, nullptr, q4::cpu::SprintIsa::Scalar);

        float max_diff = 0.0f;
        bool  all_fin  = true;
        for (size_t i = 0; i < out_run.size(); ++i) {
            if (!std::isfinite(out_run[i]) || !std::isfinite(d_ref[i])) {
                all_fin = false;
                break;
            }
            max_diff = std::max(max_diff, std::fabs(out_run[i] - d_ref[i]));
        }
        CHECK(all_fin, "#2476: IQ2 outputs all finite");
        CHECK(max_diff < 1e-2f, "#2476: IQ2 runtime ISA dispatch matches Scalar reference");
    }
}

// =============================================================================
// Fix B (#2527): normalize_kv_token mla_fp4 / mlafp4 -> nvfp4 reconciliation
// =============================================================================

void test_fix_b_2527_kv_reconcile() {
    auto make_plan = [](const std::string &k, const std::string &v) {
        maya::exec::EffectiveExecutionPlan p{};
        p.backend       = "cuda";
        p.gpu_count     = 1;
        maya::exec::CalibrationDeviceIdentity dev{};
        dev.index       = 0;
        dev.backend     = "cuda";
        dev.physical_id = "0000:00:00.0";
        dev.name        = "Mock RTX 3090";
        dev.arch        = "sm_86";
        dev.mem_total   = 24ull << 30;
        p.devices.push_back(dev);
        p.n_ctx         = 524288;
        p.batch_seq_max = 1;
        p.kv_k_type     = k;
        p.kv_v_type     = v;
        p.kv_explicit   = true;
        p.kv_resident    = 0;
        p.prefill_ubatch = 512;
        p.loaded_runtime = "12.8";
        return p;
    };

    const auto planned = make_plan("nvfp4", "nvfp4");
    for (const char *obs_tok : {"mla_fp4", "mlafp4", "MLA_FP4", "nvfp4"}) {
        auto obs = make_plan(obs_tok, obs_tok);
        std::string why;
        const bool ok = maya::exec::reconcile_execution_plans(planned, obs, why);
        CHECK(ok && why.empty(),
              std::string("#2527: planned nvfp4 must reconcile cleanly with observed ") + obs_tok +
                  (why.empty() ? "" : (" (got: " + why + ")")));
    }

    // Also test via extract_observed_execution_plan(bi.kv_type = "mla_fp4")
    {
        q4::backend_info bi{};
        bi.name      = "cuda";
        bi.gpus      = 1;
        bi.n_ctx     = 524288;
        bi.n_seq_max = 1;
        bi.kv_type   = "mla_fp4";
        const auto obs = maya::exec::extract_observed_execution_plan(bi, "", 0, 512, false, "");
        CHECK(obs.kv_k_type == "nvfp4" && obs.kv_v_type == "nvfp4",
              "#2527: extract_observed_execution_plan normalizes bi.kv_type=mla_fp4 to nvfp4");
    }

    // Genuine mismatch must still fail closed.
    {
        auto mismatch_obs = make_plan("f16", "f16");
        std::string why;
        const bool ok = maya::exec::reconcile_execution_plans(planned, mismatch_obs, why);
        CHECK(!ok && !why.empty(), "#2527: planned nvfp4 vs observed f16 must still fail closed");
    }
}

// =============================================================================
// Fix C (#2528): Staged DS4 DSpark attachment on head stage only + telemetry
// =============================================================================

void test_fix_c_2528_staged_ds4_dspark(const TempDir &dir) {
    const std::string ds4_path = dir.file("ds4_2528.gguf");
    const std::string xs2_bin  = dir.file("ds4_2528_dspark.bin");
    const std::string xs2_json = dir.file("ds4_2528_dspark.json");
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", 64u, "", 1.0f, "hy_v4_flash", 4u);
    auto b = open_bundle(ds4_path);
    const uint64_t fc_mat_bytes =
        static_cast<uint64_t>(b.geom.n_embd) * static_cast<uint64_t>(b.geom.n_embd) * sizeof(float);
    write_compact_dspark_xs2_fixture(xs2_bin, xs2_json, static_cast<uint32_t>(b.geom.n_embd), /*matrix_fc=*/true);

    // 1. Staged DS4 TP groups (4 GPUs -> 1x TP4; head_stage is rank 0 of head group).
    //    Compare live VRAM per GPU with vs without DSpark: ONLY the head GPU grows by >= fc_mat_bytes.
    {
        uint64_t base_dev_b[4] = {};
        {
            reset_mock_gpu_state(24ull << 30);
            maya::exec::module_backend_options opt0{};
            opt0.model_path   = ds4_path;
            opt0.backend_name = "cuda";
            opt0.gpu_ops      = mock_10x3090_ops_table();
            opt0.devices      = {0, 1, 2, 3};
            opt0.repeatable   = true;
            opt0.mtp          = false;
            opt0.n_ctx        = 128;
            auto be0          = maya::exec::make_module_backend(opt0, nullptr);
            CHECK(be0 != nullptr, "#2528 (ds4-tp-groups baseline): backend created");
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            for (int d = 0; d < 4; ++d) base_dev_b[d] = st.live_dev_bytes[static_cast<size_t>(d)];
        }

        reset_mock_gpu_state(24ull << 30);
        maya::exec::module_backend_options opt{};
        opt.model_path   = ds4_path;
        opt.backend_name = "cuda";
        opt.gpu_ops      = mock_10x3090_ops_table();
        opt.devices      = {0, 1, 2, 3};
        opt.repeatable   = true;
        opt.mtp          = true;
        opt.mtp_path     = xs2_json;
        opt.n_ctx        = 128;

        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        CHECK(be != nullptr, "#2528 (ds4-tp-groups): backend created");
        CHECK(info.dspark_xs2_active, "#2528 (ds4-tp-groups): dspark_xs2_active propagated to bundle info");
        CHECK(!info.dspark_auto_yielded, "#2528 (ds4-tp-groups): dspark not auto-yielded with 24 GiB VRAM");
        CHECK(be->info().mtp, "#2528 (ds4-tp-groups): info().mtp is true when DSpark attached");
        CHECK(be->info().verify_window == 0, "#2528 (ds4-tp-groups): staged DS4 reports verify_window == 0");

        // Verify ONLY the head GPU grew by >= fc_mat_bytes relative to baseline (non-head TP peers grew by 0).
        uint64_t dev_b[4] = {};
        {
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            for (int d = 0; d < 4; ++d) dev_b[d] = st.live_dev_bytes[static_cast<size_t>(d)];
        }
        int gpus_with_dspark = 0;
        int peers_unchanged  = 0;
        for (int d = 0; d < 4; ++d) {
            if (dev_b[d] >= base_dev_b[d] + fc_mat_bytes) {
                ++gpus_with_dspark;
            } else if (dev_b[d] == base_dev_b[d]) {
                ++peers_unchanged;
            }
        }
        CHECK(gpus_with_dspark == 1 && peers_unchanged == 3,
              "#2528 (ds4-tp-groups): exactly 1 head GPU holds DSpark weights (3 non-head TP peers hold 0 extra)");
    }

    // 2. Staged DS4 pipeline (MAYA_DS4_TP_GROUPS=0, 2 GPUs -> S0(0..2) -> S1(2..4, head)).
    {
        ScopedEnv e_no_tp("MAYA_DS4_TP_GROUPS", "0");
        uint64_t base0 = 0, base1 = 0;
        {
            reset_mock_gpu_state(24ull << 30);
            maya::exec::module_backend_options opt0{};
            opt0.model_path   = ds4_path;
            opt0.backend_name = "cuda";
            opt0.gpu_ops      = mock_10x3090_ops_table();
            opt0.devices      = {0, 1};
            opt0.repeatable   = true;
            opt0.mtp          = false;
            opt0.n_ctx        = 128;
            auto be0          = maya::exec::make_module_backend(opt0, nullptr);
            CHECK(be0 != nullptr, "#2528 (ds4-pipeline baseline): backend created");
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            base0 = st.live_dev_bytes[0];
            base1 = st.live_dev_bytes[1];
        }

        reset_mock_gpu_state(24ull << 30);
        maya::exec::module_backend_options opt{};
        opt.model_path   = ds4_path;
        opt.backend_name = "cuda";
        opt.gpu_ops      = mock_10x3090_ops_table();
        opt.devices      = {0, 1};
        opt.repeatable   = true;
        opt.mtp          = true;
        opt.mtp_path     = xs2_json;
        opt.n_ctx        = 128;

        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        CHECK(be != nullptr, "#2528 (ds4-pipeline): backend created");
        CHECK(info.dspark_xs2_active, "#2528 (ds4-pipeline): dspark_xs2_active propagated to bundle info");
        CHECK(be->info().mtp, "#2528 (ds4-pipeline): info().mtp is true when DSpark attached");
        uint64_t b0 = 0, b1 = 0;
        {
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            b0 = st.live_dev_bytes[0];
            b1 = st.live_dev_bytes[1];
        }
        CHECK(b0 == base0 && b1 >= base1 + fc_mat_bytes,
              "#2528 (ds4-pipeline): DSpark weights attached only on head stage (GPU 1), not GPU 0");
    }

    // 3. Auto-yield propagation on staged DS4 when DS4_DSPARK_VRAM policy forces yield ("0").
    {
        ScopedEnv e_no_tp("MAYA_DS4_TP_GROUPS", "0");
        reset_mock_gpu_state(24ull << 30);
        maya::exec::module_backend_options opt{};
        opt.model_path         = ds4_path;
        opt.backend_name       = "cuda";
        opt.gpu_ops            = mock_10x3090_ops_table();
        opt.devices            = {0, 1};
        opt.repeatable         = true;
        opt.mtp                = true;
        opt.mtp_path           = xs2_json;
        opt.dspark_vram_policy = "0";
        opt.n_ctx              = 128;

        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        CHECK(be != nullptr, "#2528 (yield): backend created");
        CHECK(!info.dspark_xs2_active, "#2528 (yield): dspark_xs2_active is false when yielded");
        CHECK(info.dspark_auto_yielded && !info.dspark_yield_reason.empty(),
              "#2528 (yield): dspark_auto_yielded and dspark_yield_reason propagated from head stage");
    }
}

// =============================================================================
// Fix D (#2529): Single-deduction finalize_expert_pool with 10x 3090 geometry
// =============================================================================

void test_fix_d_2529_finalize_single_deduction(const TempDir &dir) {
    const std::string ds4_path = dir.file("ds4_2529.gguf");
    const std::string xs2_bin  = dir.file("ds4_2529_dspark.bin");
    const std::string xs2_json = dir.file("ds4_2529_dspark.json");
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", 64u, "", 1.0f, "hy_v4_flash", 2u);
    auto b = open_bundle(ds4_path);
    const uint64_t fc_mat_bytes =
        static_cast<uint64_t>(b.geom.n_embd) * static_cast<uint64_t>(b.geom.n_embd) * sizeof(float);
    write_compact_dspark_xs2_fixture(xs2_bin, xs2_json, static_cast<uint32_t>(b.geom.n_embd), /*matrix_fc=*/true);

    // 1. 10x RTX 3090 (24 GiB) head-stage scenario:
    //    Pre-allocated DSpark weights must NEVER be subtracted a second time in external_drafter_bytes,
    //    and driver_margin + plan_headroom must be subtracted at most ONCE across ledger override and
    //    compute_vram_budget().
    {
        reset_mock_gpu_state(24ull << 30);
        // Simulate ~4 GiB pre-existing dense/context footprint on a 24 GiB RTX 3090.
        {
            auto &st = mock_gpu_state();
            std::lock_guard<std::mutex> lk(st.mtx);
            st.pre_used_per_dev[0] = 4ull << 30;
        }
        MockMultiGpuOps ops({0}, true);
        maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom, ops, 0, /*repeatable=*/false);
        gm.set_vram_reserve(512ull << 20);
        gm.set_planned_max_context(524288u);
        gm.attach_dspark(xs2_json);
        const uint64_t dspark_gpu_b = gm.stats().dspark_weight_bytes_gpu;
        CHECK(dspark_gpu_b >= fc_mat_bytes, "#2529: DSpark-XS2 weights tracked in dspark_weight_bytes_gpu");
        // Even if external_drafter_bytes_ is set <= dspark_gpu_b, build_external_reserve must clamp to 0.
        gm.set_external_vram_consumers(0ull, dspark_gpu_b);
        gm.preload_weights();

        const auto vb = gm.vram_budget_breakdown();
        CHECK(vb.external_drafter_bytes == 0u,
              "#2529: pre-allocated DSpark weights must never be subtracted twice as external_drafter_bytes");
#if defined(__linux__)
        const uint64_t expected_drv_margin = 256ull << 20;
#else
        const uint64_t expected_drv_margin = 1ull << 30;
#endif
        CHECK(vb.driver_margin_bytes == expected_drv_margin,
              "#2529: discrete 24 GiB CUDA GPU preserves single default driver_margin");
        CHECK(vb.effective_reserve_bytes == expected_drv_margin + (512ull << 20),
              "#2529: effective_reserve_bytes equals driver_margin + user_reserve (no double subtraction)");
        CHECK(gm.stats().expert_vram_slots > 0u && gm.stats().expert_ram_slots == 0u,
              "#2529: 24 GiB RTX 3090 head stage keeps all compact DS4 experts in VRAM with single deduction");
    }

    // 2. Explicit R3 ledger cap (explicit_cap == true) must NOT be additionally reduced by plan_headroom
    //    inside ExpertPool::finalize's compute_vram_budget()!
    {
        reset_mock_gpu_state(24ull << 30);
        MockMultiGpuOps ops({0}, true);
        maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                                b.files->files.n_layer, b.geom, ops, 0, /*repeatable=*/false);
        // Reserve 16 GiB explicit budget on 24 GiB GPU with 512K planned context.
        gm.set_vram_reserve(0ull);
        gm.set_device_memory_budget(16ull << 30);
        gm.set_planned_max_context(524288u);
        gm.attach_dspark(xs2_json);
        gm.preload_weights();
        CHECK(gm.stats().expert_vram_slots > 0u && gm.stats().expert_ram_slots == 0u,
              "#2529: explicit_cap ledger budget must not double-deduct plan_headroom");
    }
}

// =============================================================================
// Fix E (#2530): Exact power-of-two 524288 DS4 KV headroom and src_kv cap
// =============================================================================

void test_fix_e_2530_exact_pow2_kv_headroom(const TempDir &dir) {
    maya::policy::Ds4Exl3HeadroomInputs in{};
    in.planned_max_context     = 524288u;
    in.prefill_chunk           = 512u;
    in.n_embd                  = 7168u;
    in.n_head_local            = 32u;
    in.head_dim                = 576u;
    in.hc_mult                 = 4u;
    in.q_lora_rank             = 1536u;
    in.out_groups_local        = 4u;
    in.out_lora_rank           = 1024u;
    in.ff_local                = 1024u;
    in.indexer_heads           = 32u;
    in.indexer_dim             = 128u;
    in.ckv_row_bytes           = 384u;  // MLA_FP4
    in.ik_row_bytes            = 132u;  // quantized indexer key
    in.will_auto_promote       = false;
    in.stage_holds_head        = true;
    in.need_step_graph_min     = true;
    in.active_src_ratios       = {1u, 2u};

    const auto hr_512k = maya::policy::compute_ds4_exl3_ledger_headroom(in, UINT64_MAX);
    // Exact power-of-two caps: ratio 1 -> cap_g = 524288; ratio 2 -> cap_g = 262144.
    const uint64_t row_sum    = 384ull + 132ull;
    const uint64_t src0_exact = 524288ull * row_sum;
    const uint64_t src1_exact = 262144ull * row_sum;
    const uint64_t expect_kv  = (src0_exact + src1_exact) + (src0_exact / 2ull);
    CHECK(hr_512k.kv_headroom_bytes == expect_kv,
          "#2530: 524288 ctx with ratios {1,2} must yield cap_g={524288,262144} without doubling to 1048576/524288");

    // 524289 MUST step up to the next power of two (1048576 / 524288).
    auto in_plus1               = in;
    in_plus1.planned_max_context = 524289u;
    const auto hr_512k_p1       = maya::policy::compute_ds4_exl3_ledger_headroom(in_plus1, UINT64_MAX);
    CHECK(hr_512k_p1.kv_headroom_bytes == expect_kv * 2ull,
          "#2530: 524289 ctx steps cleanly to cap_g={1048576,524288}");

    // Overflow guard: UINT32_MAX planned_max_context must not wrap or crash.
    auto in_huge               = in;
    in_huge.planned_max_context = UINT32_MAX;
    const auto hr_huge         = maya::policy::compute_ds4_exl3_ledger_headroom(in_huge, UINT64_MAX);
    CHECK(hr_huge.kv_headroom_bytes >= hr_512k_p1.kv_headroom_bytes,
          "#2530: UINT32_MAX context headroom avoids uint64 overflow");

    // Live gpu_model DS4 src_kv capacity: prefilling exact power-of-two 128 tokens with
    // planned_max_context = 128 must allocate <= 128 slots (never doubling to 256).
    const std::string ds4_path = dir.file("ds4_2530.gguf");
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", 64u, "", 1.0f, "hy_v4_flash", 2u);
    auto b = open_bundle(ds4_path);
    reset_mock_gpu_state(4ull << 30);
    MockMultiGpuOps ops({0}, true);
    maya::e2e::gpu_model gm(b.module, b.instance.get(), *b.source, *b.binder,
                            b.files->files.n_layer, b.geom, ops, 0, /*repeatable=*/true);
    gm.set_planned_max_context(128u);
    std::vector<uint32_t> toks(128u, 1u);
    (void) gm.forward(toks.data(), static_cast<uint32_t>(toks.size()));
    const uint64_t kv_128 = gm.stats().kv_vram_bytes;
    // Now add 1 more token (129 total -> must step up from 128 to 256).
    const uint32_t extra = 2u;
    (void) gm.forward(&extra, 1u);
    const uint64_t kv_129 = gm.stats().kv_vram_bytes;
    CHECK(kv_128 > 0u && kv_129 > kv_128,
          "#2530: DS4 src_kv stays at exact 128-slot power-of-two cap at pos=128 and grows only at pos=129");
}

// =============================================================================
// Fix F (#2531): Staged DS4 verify_window=0 auto guard vs explicit/require-mtp
// =============================================================================

struct MockStagedDraftBackend final : q4::backend {
    q4::backend_info                  binfo{};
    std::atomic<int>                 *mtp_constructs = nullptr;
    bool                              with_mtp       = false;
    std::vector<std::vector<int32_t>> seqs;
    std::vector<std::vector<int32_t>> rps;

    MockStagedDraftBackend(int32_t gpus, int32_t vw, bool mtp_flag, std::atomic<int> *ctr)
        : mtp_constructs(ctr), with_mtp(mtp_flag) {
        binfo.name          = "cuda";
        binfo.description   = "module ds4 on " + std::to_string(gpus) + " cuda GPUs";
        binfo.n_vocab       = 64;
        binfo.n_ctx         = 512;
        binfo.n_seq_max     = 1;
        binfo.gpus          = gpus;
        binfo.verify_window = vw;
        binfo.mtp           = mtp_flag;
        if (mtp_flag && ctr) ctr->fetch_add(1);
    }

    const q4::backend_info &info() const override { return binfo; }
    q4::backend_memory      memory() const override { return {}; }
    q4::backend_counters    counters() const override { return {}; }
    int32_t seq_new() override {
        seqs.emplace_back();
        return static_cast<int32_t>(seqs.size() - 1u);
    }
    void seq_free(int32_t) override {}
    void seq_clear(int32_t s) override {
        if (s >= 0 && static_cast<size_t>(s) < seqs.size()) seqs[static_cast<size_t>(s)].clear();
    }
    void seq_copy(int32_t src, int32_t dst) override {
        if (src == dst) return;
        seqs[static_cast<size_t>(dst)] = seqs[static_cast<size_t>(src)];
    }
    int64_t seq_len(int32_t s) const override {
        return static_cast<int64_t>(seqs[static_cast<size_t>(s)].size());
    }
    q4::append_result append(int32_t s, const q4::seq_input &in, const q4::append_options &opt) override {
        auto &seq = seqs[static_cast<size_t>(s)];
        for (int64_t i = 0; i < in.n; ++i) seq.push_back(in.tokens[i]);
        auto fill_row = [&](float *dst, int64_t pos_idx) {
            std::fill(dst, dst + binfo.n_vocab, -10.0f);
            dst[static_cast<size_t>((pos_idx + 1) % 16)] = 10.0f;
        };
        if (opt.logits == q4::logits_mode::last && opt.logits_out) {
            opt.logits_out->resize(binfo.n_vocab);
            fill_row(opt.logits_out->data(), static_cast<int64_t>(seq.size()));
        } else if (opt.logits == q4::logits_mode::all && opt.logits_out) {
            opt.logits_out->resize(static_cast<size_t>(in.n) * binfo.n_vocab);
            const int64_t start = static_cast<int64_t>(seq.size()) - in.n + 1;
            for (int64_t i = 0; i < in.n; ++i) {
                fill_row(opt.logits_out->data() + static_cast<size_t>(i) * binfo.n_vocab, start + i);
            }
        }
        if (opt.argmax_out) {
            if (opt.logits == q4::logits_mode::last) {
                opt.argmax_out->assign(1u, static_cast<int32_t>((seq.size() + 1u) % 16u));
            } else if (opt.logits == q4::logits_mode::all) {
                opt.argmax_out->resize(static_cast<size_t>(in.n));
                const int64_t start = static_cast<int64_t>(seq.size()) - in.n + 1;
                for (int64_t i = 0; i < in.n; ++i) {
                    (*opt.argmax_out)[static_cast<size_t>(i)] = static_cast<int32_t>((start + i + 1) % 16);
                }
            }
        }
        q4::append_result res{};
        res.n_done = in.n;
        return res;
    }
    int32_t draft(int32_t s, int32_t, int32_t n_max, float, std::vector<int32_t> &out) override {
        out.clear();
        if (!with_mtp) return 0;
        const size_t base = seqs[static_cast<size_t>(s)].size();
        for (int32_t i = 0; i < n_max; ++i) {
            out.push_back(static_cast<int32_t>((base + 1u + static_cast<size_t>(i)) % 16u));
        }
        return static_cast<int32_t>(out.size());
    }
    q4::restore_point rp_take(int32_t s) override {
        rps.push_back(seqs[static_cast<size_t>(s)]);
        q4::restore_point rp{};
        rp.id  = static_cast<int32_t>(rps.size() - 1u);
        rp.pos = static_cast<int64_t>(rps.back().size());
        return rp;
    }
    void rp_free(int32_t) override {}
    void seq_restore(int32_t s, int32_t rp) override {
        if (rp >= 0 && static_cast<size_t>(rp) < rps.size()) {
            seqs[static_cast<size_t>(s)] = rps[static_cast<size_t>(rp)];
        }
    }
};

void test_fix_f_2531_staged_verify_window_guard(const TempDir &dir) {
    // 1. Direct policy helper checks
    {
        const auto d_auto_staged = maya::policy::evaluate_staged_verify_window_draft_guard("auto", false, 0, 10);
        CHECK(!d_auto_staged.allow_mtp && d_auto_staged.reason == "verify_window=0 on staged pipeline",
              "#2531: --drafting auto on 10-GPU staged pipeline (verify_window=0) disables MTP with exact reason");

        const auto d_auto_solo = maya::policy::evaluate_staged_verify_window_draft_guard("auto", false, 8, 1);
        CHECK(d_auto_solo.allow_mtp, "#2531: single-GPU DS4 (verify_window=8) allows auto MTP");

        const auto d_auto_win_tp = maya::policy::evaluate_staged_verify_window_draft_guard("auto", false, 8, 4);
        CHECK(d_auto_win_tp.allow_mtp, "#2531: windowed multi-GPU TP (verify_window=8) allows auto MTP");

        for (const char *exp_mode : {"on", "mtp", "mtp+lookup"}) {
            const auto d_exp = maya::policy::evaluate_staged_verify_window_draft_guard(exp_mode, false, 0, 10);
            CHECK(d_exp.allow_mtp,
                  std::string("#2531: explicit --drafting ") + exp_mode + " still allows DSpark on staged DS4");
        }
        const auto d_req = maya::policy::evaluate_staged_verify_window_draft_guard("auto", true, 0, 10);
        CHECK(d_req.allow_mtp, "#2531: --require-mtp still allows DSpark on staged DS4");
    }

    // 2. End-to-end choose_drafting() under --drafting auto on 10-GPU verify_window=0 staged backend
    {
        std::atomic<int> mtp_opens{0};
        q4::drafting_request rq{};
        rq.mode         = "auto";
        rq.has_mtp      = true;
        rq.require_mtp  = false;
        rq.backend_name = "cuda";
        rq.engine       = "v2.0.3";
        rq.model_key    = "v2:ds4staged25310000000000000000000";
        rq.host_gpu     = "cuda:10x3090";
        rq.host_driver  = "570.0";
        rq.n_ctx        = 512;
        rq.max_new      = 8;
        rq.requests     = {{1, 2, 3, 4}};

        auto make_staged = [&](bool try_mtp) -> std::unique_ptr<q4::backend> {
            return std::make_unique<MockStagedDraftBackend>(10, 0, try_mtp, &mtp_opens);
        };
        std::ostringstream log;
        const auto dc = q4::choose_drafting(rq, make_staged, log);
        CHECK(!dc.mtp, "#2531: choose_drafting auto keeps mtp=false on staged verify_window=0 backend");
        CHECK(mtp_opens.load() == 0,
              "#2531: choose_drafting auto never instantiates MTP/DSpark backend on verify_window=0 staged pipeline");
        CHECK(dc.why.find("verify_window=0 on staged pipeline") != std::string::npos,
              "#2531: choose_drafting auto reports verify_window=0 on staged pipeline reason (got: " + dc.why + ")");
    }

    // 3. Cache hit with persisted mtp=true + reconcile_measured_backend must disable mtp on staged verify_window=0
    {
        const std::string cal_path = dir.file("fix_2531_staged.cal");
        q4::drafting_choice pos{};
        pos.mtp    = true;
        pos.lookup = false;
        pos.window = 4;
        std::string warn;
        const bool wrote = q4::cal_write(cal_path, "v2:ds4stagedcache2531000000000000", "cuda", "v2.0.3",
                                         pos, 40.0, 20.0, &warn, "cuda:10x3090", "570.0");
        CHECK(wrote, "#2531: seeded positive calibration record");

        q4::drafting_request rq{};
        rq.mode         = "auto";
        rq.has_mtp      = true;
        rq.require_mtp  = false;
        rq.cal_file     = cal_path;
        rq.model_key    = "v2:ds4stagedcache2531000000000000";
        rq.backend_name = "cuda";
        rq.engine       = "v2.0.3";
        rq.host_gpu     = "cuda:10x3090";
        rq.host_driver  = "570.0";
        rq.reconcile_measured_backend = [](const q4::backend &, std::string &) { return true; };
        std::unique_ptr<q4::backend> adopted;
        rq.adopted_backend_out = &adopted;

        auto make_staged = [&](bool try_mtp) -> std::unique_ptr<q4::backend> {
            return std::make_unique<MockStagedDraftBackend>(10, 0, try_mtp, nullptr);
        };
        std::ostringstream log;
        const auto dc = q4::choose_drafting(rq, make_staged, log);
        CHECK(!dc.mtp && adopted == nullptr,
              "#2531: cached positive mtp=true is overridden to mtp=false on staged verify_window=0 backend");
        CHECK(dc.why.find("verify_window=0 on staged pipeline") != std::string::npos,
              "#2531: cache-hit guard reports verify_window=0 on staged pipeline");
    }

    // 4. Explicit --drafting on / mtp / mtp+lookup still return mtp=true
    for (const char *exp_mode : {"on", "mtp", "mtp+lookup"}) {
        q4::drafting_request rq{};
        rq.mode         = exp_mode;
        rq.has_mtp      = true;
        rq.backend_name = "cuda";
        rq.engine       = "v2.0.3";
        std::ostringstream log;
        const auto dc = q4::choose_drafting(rq, nullptr, log);
        CHECK(dc.mtp && !dc.blocked,
              std::string("#2531: explicit --drafting ") + exp_mode + " keeps mtp=true");
    }
}

// =============================================================================
// Fix G (#2532): --mmproj vision.json / vision.bin / vision/ dir across 3 entry points
// =============================================================================

void test_fix_g_2532_mmproj_vision_pack(const TempDir &dir) {
    const std::filesystem::path model_dir = dir.root / "ds4_pkg";
    const std::filesystem::path in_vis    = model_dir / "vision";
    const std::filesystem::path in_dspark = model_dir / "dspark";
    const std::filesystem::path ext_vis   = dir.root / "ext_vision";
    std::filesystem::create_directories(model_dir);
    std::filesystem::create_directories(in_dspark);

    const std::string ds4_path = (model_dir / "ds4_2532.gguf").string();
    (void) maya_test_prod::write_compact_prod_model_gguf(ds4_path, "ds4", 64u, "", 1.0f, "hy_v4_flash", 2u);
    auto b = open_bundle(ds4_path);
    const uint32_t E = static_cast<uint32_t>(b.geom.n_embd);

    write_moonvit_vision_pack(in_vis, static_cast<int64_t>(E), 2, 3);
    write_moonvit_vision_pack(ext_vis, static_cast<int64_t>(E), 2, 3);
    write_compact_dspark_xs2_fixture((in_dspark / "dspark.bin").string(), (in_dspark / "dspark.json").string(), E);

    // 1. Entry point 1: q4::mmproj::load accepts vision.json, vision.bin, vision/ dir, and vision/ with trailing slash.
    q4::mmproj_options mo{};
    mo.n_embd_text = E;
    const std::vector<std::string> ok_paths = {
        (in_vis / "vision.json").string(),
        (in_vis / "vision.bin").string(),
        in_vis.string(),
        in_vis.string() + "/",
    };
    for (const std::string &p : ok_paths) {
        auto mp = q4::mmproj::load(p, mo);
        CHECK(mp != nullptr && mp->hp().family == q4::mmproj_family::moonvit && mp->hp().n_out == E,
              "#2532 (q4_mmproj): loaded MoonViT cleanly from " + p);
    }

    // Mismatched n_embd_text must fail loudly.
    {
        q4::mmproj_options bad_mo{};
        bad_mo.n_embd_text = E + 16u;
        bool threw = false;
        try {
            (void) q4::mmproj::load((in_vis / "vision.bin").string(), bad_mo);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "#2532 (q4_mmproj): vision.bin rejects mismatched n_embd_text");
    }

    // Path traversal must still be refused for vision.bin.
    {
        const std::filesystem::path sub = in_vis / "sub";
        std::filesystem::create_directories(sub);
        bool threw = false;
        try {
            (void) q4::mmproj::load((sub / ".." / "vision.bin").string(), mo);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "#2532 (q4_mmproj): rejects '..' traversal on vision.bin");
    }

#if !defined(_WIN32)
    // Symlinked vision.bin must be refused (no-follow security check).
    {
        const std::filesystem::path sym_dir = dir.root / "sym_vis";
        std::filesystem::create_directories(sym_dir);
        std::filesystem::copy_file(in_vis / "vision.json", sym_dir / "vision.json");
        std::filesystem::create_symlink(in_vis / "vision.bin", sym_dir / "vision.bin");
        bool threw = false;
        try {
            (void) q4::mmproj::load((sym_dir / "vision.bin").string(), mo);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "#2532 (q4_mmproj): refuses symlinked vision.bin");
    }
#endif

    // 2. Entry point 2: q4::check::verify_local_model_files across in-root and external vision.{json,bin}/dir
    //    inside a model directory that also contains vision/ and dspark/ companion subdirectories.
    const std::vector<std::string> check_paths = {
        (in_vis / "vision.json").string(),
        (in_vis / "vision.bin").string(),
        in_vis.string(),
        in_vis.string() + "/",
        (ext_vis / "vision.json").string(),
        (ext_vis / "vision.bin").string(),
        ext_vis.string(),
    };
    for (const std::string &mp : check_paths) {
        const auto vs = q4::check::verify_local_model_files(
            ds4_path, {}, "", "", mp, "ds4", "local", (in_dspark / "dspark.json").string(),
            /*auto_pair_companions=*/false, /*compute_hash=*/false);
        CHECK(vs.ok, "#2532 (q4_check): verify_local_model_files passed for mmproj=" + mp +
                         (vs.ok ? "" : (" (err=" + vs.error + ")")));
    }

    // Wrong .bin filename (not vision.bin) must still fail closed.
    {
        const std::filesystem::path bad_bin = ext_vis / "not_vision.bin";
        {
            std::ofstream f(bad_bin, std::ios::binary | std::ios::trunc);
            f << "not a gguf or vision.bin";
        }
        const auto vs = q4::check::verify_local_model_files(
            ds4_path, {}, "", "", bad_bin.string(), "ds4", "local", "", false, false);
        CHECK(!vs.ok, "#2532 (q4_check): non-vision .bin companion still fails closed");
    }

    // 3. Entry point 3: maya::exec::make_module_backend loads MoonViT from vision.json, vision.bin, and vision/ dir.
    for (const std::string &mp : {(in_vis / "vision.json").string(), (in_vis / "vision.bin").string(), in_vis.string()}) {
        maya::exec::module_backend_options opt{};
        opt.model_path   = ds4_path;
        opt.backend_name = "cpu";
        opt.mmproj_path  = mp;
        opt.repeatable   = true;
        opt.n_ctx        = 64;

        maya::exec::loaded_module_info info{};
        auto be = maya::exec::make_module_backend(opt, &info);
        CHECK(be != nullptr, "#2532 (module_backend): opened DS4 with --mmproj " + mp);
        CHECK(info.mmproj_loaded && info.mmproj != nullptr && info.mmproj_error.empty(),
              "#2532 (module_backend): mmproj_loaded=true and mmproj populated for " + mp);
        CHECK(info.mmproj_projector == "moonvit", "#2532 (module_backend): projector is moonvit");
        CHECK(info.vision_patch == 2 && info.vision_merge == 3 &&
                  info.vision_min_pixels > 0 && info.vision_max_pixels > 0,
              "#2532 (module_backend): vision geometry populated from MoonViT hparams");
    }

    // Mismatched vision n_out vs DS4 n_embd must throw cleanly in module_backend.
    {
        const std::filesystem::path bad_vis = dir.root / "bad_dim_vision";
        write_moonvit_vision_pack(bad_vis, static_cast<int64_t>(E + 8u), 2, 3);
        maya::exec::module_backend_options opt{};
        opt.model_path   = ds4_path;
        opt.backend_name = "cpu";
        opt.mmproj_path  = bad_vis.string();
        opt.repeatable   = true;
        opt.n_ctx        = 64;
        bool threw       = false;
        try {
            (void) maya::exec::make_module_backend(opt, nullptr);
        } catch (const std::exception &) {
            threw = true;
        }
        CHECK(threw, "#2532 (module_backend): mismatched MoonViT n_out throws loudly");
    }
}

// =============================================================================
// Fix H (#2533): Homogeneous 10..16 GPU DS4 TP stage groups + head_extra_bytes
// =============================================================================

void test_fix_h_2533_ds4_10plus_gpu_tp_groups() {
    auto make_devs = [](uint32_t n, uint64_t vram_bytes = (22ull << 30)) {
        std::vector<maya::exec::DeviceBudget> out;
        out.reserve(n);
        for (uint32_t d = 0; d < n; ++d) {
            maya::exec::DeviceBudget db{};
            db.device_index = static_cast<int>(d);
            db.usable_vram  = vram_bytes;
            db.vram_known   = true;
            db.speed_score  = 1.0;
            db.bw_gbps      = 936.0;
            db.integrated   = false;
            db.n_cu         = 82;
            db.arch         = "sm_86";
            db.name         = "RTX 3090";
            out.push_back(db);
        }
        return out;
    };

    auto make_ds4_in = [](uint32_t n_layer, uint64_t per_layer_b, uint64_t head_extra = 0ull) {
        maya::exec::TopologyInput in{};
        in.module_id            = "ds4";
        in.architecture         = "deepseek41";
        in.n_head               = 64u;
        in.n_kv_head            = 64u;
        in.n_expert             = 384u;
        in.n_vocab              = 129280u;
        in.layer_in.n_layer     = n_layer;
        in.layer_in.layer_bytes.assign(n_layer, per_layer_b);
        in.layer_in.embed_bytes = 1ull << 30;
        in.layer_in.head_bytes  = 1ull << 30;
        in.head_extra_bytes     = head_extra;
        in.tp_can_shard         = [](uint32_t w) { return w == 2u || w == 4u || w == 8u; };
        return in;
    };

    // 1. 10x RTX 3090 -> 5x TP2 S0..S4(head)
    {
        const auto devs10 = make_devs(10u, 18ull << 30);
        auto in0          = make_ds4_in(40u, 5ull << 30, 0ull);
        in0.layer_in.embed_bytes = (3ull << 29);  // 1.5 GiB
        in0.layer_in.head_bytes  = (3ull << 29);  // 1.5 GiB
        const auto grps0  = maya::exec::plan_ds4_tp_stage_groups(devs10, in0);
        CHECK(grps0.size() == 5u, "#2533: 10x RTX 3090 plans 5 TP2 stage groups (S0..S4)");
        uint32_t cur = 0u;
        for (size_t s = 0; s < grps0.size(); ++s) {
            CHECK(grps0[s].ranks.size() == 2u, "#2533: each 10-GPU group has TP=2");
            CHECK(grps0[s].ranks[0] == static_cast<int>(s * 2u) &&
                      grps0[s].ranks[1] == static_cast<int>(s * 2u + 1u),
                  "#2533: contiguous TP2 rank pairs");
            CHECK(grps0[s].holds_head == (s == 4u), "#2533: only S4 holds head on homogeneous 10-GPU rig");
            CHECK(grps0[s].layer_begin == cur && grps0[s].layer_end > cur, "#2533: contiguous layers");
            cur = grps0[s].layer_end;
        }
        CHECK(cur == 40u, "#2533: 10-GPU groups cover all 40 DS4 layers");

        // With head_extra_bytes = 4 GiB (DSpark-XS2), S4 receives strictly fewer layers than without it
        // and fewer layers than middle stages S1..S3, and stage_bytes includes head_extra_bytes.
        auto in_ds              = in0;
        in_ds.head_extra_bytes  = 4ull << 30;
        const auto grps_ds = maya::exec::plan_ds4_tp_stage_groups(devs10, in_ds);
        CHECK(grps_ds.size() == 5u, "#2533 (head_extra): still 5 TP2 stage groups");
        const uint32_t s4_layers_no_extra = grps0[4].layer_end - grps0[4].layer_begin;
        const uint32_t s4_layers_extra    = grps_ds[4].layer_end - grps_ds[4].layer_begin;
        const uint32_t s1_layers_extra    = grps_ds[1].layer_end - grps_ds[1].layer_begin;
        CHECK(s4_layers_extra < s4_layers_no_extra && s4_layers_extra < s1_layers_extra,
              "#2533: head_extra_bytes (4 GiB DSpark) shifts layer weight off S4(head)");
        CHECK(grps_ds[4].stage_bytes ==
                  in_ds.layer_in.head_bytes + (4ull << 30) + static_cast<uint64_t>(s4_layers_extra) * (5ull << 30),
              "#2533: S4 stage_bytes accounts for head_bytes + head_extra_bytes + owned layers");

        const auto full_plan = maya::exec::plan_multi_gpu_topology(devs10, in_ds);
        CHECK(full_plan.tp_stage_groups.size() == 5u &&
                  full_plan.summary.find("ds4-tp-groups(") == 0 &&
                  full_plan.summary.find("(head)") != std::string::npos,
              "#2533: plan_multi_gpu_topology returns 5-group ds4-tp-groups summary on 10x RTX 3090");
    }

    // 2. 12x GPUs: large model (> 4*min_vram) -> 3x TP4; small model -> 6x TP2
    {
        const auto devs12 = make_devs(12u, 22ull << 30);
        const auto g_big  = maya::exec::plan_ds4_tp_stage_groups(devs12, make_ds4_in(40u, 5ull << 30));
        CHECK(g_big.size() == 3u && g_big[0].ranks.size() == 4u,
              "#2533: 12 GPUs with model > 4*min_vram uses 3x TP4");
        const auto g_small = maya::exec::plan_ds4_tp_stage_groups(devs12, make_ds4_in(40u, 1ull << 30));
        CHECK(g_small.size() == 6u && g_small[0].ranks.size() == 2u,
              "#2533: 12 GPUs with model <= 4*min_vram falls through to 6x TP2");
    }

    // 3. 14x GPUs -> 7x TP2
    {
        const auto devs14 = make_devs(14u, 22ull << 30);
        const auto g14    = maya::exec::plan_ds4_tp_stage_groups(devs14, make_ds4_in(40u, 5ull << 30));
        CHECK(g14.size() == 7u && g14[0].ranks.size() == 2u && g14[6].holds_head,
              "#2533: 14 GPUs uses 7x TP2");
    }

    // 4. 16x GPUs: large model -> 4x TP4; small model -> 8x TP2
    {
        const auto devs16 = make_devs(16u, 22ull << 30);
        const auto g_big  = maya::exec::plan_ds4_tp_stage_groups(devs16, make_ds4_in(40u, 5ull << 30));
        CHECK(g_big.size() == 4u && g_big[0].ranks.size() == 4u,
              "#2533: 16 GPUs with model > 4*min_vram uses 4x TP4");
        const auto g_small = maya::exec::plan_ds4_tp_stage_groups(devs16, make_ds4_in(40u, 1ull << 30));
        CHECK(g_small.size() == 8u && g_small[0].ranks.size() == 2u,
              "#2533: 16 GPUs with model <= 4*min_vram falls through to 8x TP2");
    }

    // 5. Preserve existing 2, 4, 6, 8 GPU behavior 100%
    {
        const auto g2 = maya::exec::plan_ds4_tp_stage_groups(make_devs(2u), make_ds4_in(40u, 5ull << 30));
        CHECK(g2.size() == 1u && g2[0].ranks.size() == 2u, "#2533: 2 GPUs preserved as 1x TP2");

        const auto g4 = maya::exec::plan_ds4_tp_stage_groups(make_devs(4u), make_ds4_in(40u, 5ull << 30));
        CHECK(g4.size() == 1u && g4[0].ranks.size() == 4u, "#2533: 4 GPUs preserved as 1x TP4");

        const auto g6 = maya::exec::plan_ds4_tp_stage_groups(make_devs(6u), make_ds4_in(40u, 5ull << 30));
        CHECK(g6.size() == 3u && g6[0].ranks.size() == 2u, "#2533: 6 GPUs preserved as 3x TP2");

        const auto g8_big = maya::exec::plan_ds4_tp_stage_groups(make_devs(8u), make_ds4_in(40u, 5ull << 30));
        CHECK(g8_big.size() == 2u && g8_big[0].ranks.size() == 4u, "#2533: 8 GPUs large model preserved as 2x TP4");

        const auto g8_small = maya::exec::plan_ds4_tp_stage_groups(make_devs(8u), make_ds4_in(40u, 1ull << 30));
        CHECK(g8_small.size() == 1u && g8_small[0].ranks.size() == 8u, "#2533: 8 GPUs small model preserved as 1x TP8");
    }
}

}  // namespace

int main() {
    try {
        TempDir dir("all");
        test_fix_a_2476_runtime_isa();
        test_fix_b_2527_kv_reconcile();
        test_fix_c_2528_staged_ds4_dspark(dir);
        test_fix_d_2529_finalize_single_deduction(dir);
        test_fix_e_2530_exact_pow2_kv_headroom(dir);
        test_fix_f_2531_staged_verify_window_guard(dir);
        test_fix_g_2532_mmproj_vision_pack(dir);
        test_fix_h_2533_ds4_10plus_gpu_tp_groups();

        std::printf("test_v205_ds4_2527_2533: %s (passed=%d, failed=%d)\n",
                    g_fail == 0 ? "ALL PASSED" : "FAILED", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
