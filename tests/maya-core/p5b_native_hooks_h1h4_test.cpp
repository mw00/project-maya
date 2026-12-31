// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md, docs/maya-core/spec/packs.md, docs/maya-core/spec/modules.md
// Project Maya - Phase 5B Native Hooks H1..H4 and C1 comprehensive unit & adversarial tests.

#include "q4_cal.h"
#include "q4_check.h"
#include "q4_draft_cal.h"
#include "q4_exl3_load.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_modes.h"
#include "q4_serve.h"
#include "q4t_tiny_fitq.h"
#include "src/backend/packs.h"
#include "src/draft/external_drafter.h"
#include "src/exec/cpu_model.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/exact_suite.h"
#include "src/exec/inspect.h"
#include "src/exec/module_backend.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/state_tx_guards.h"
#include "src/loader/gguf_model.h"
#include "src/loader/library.h"
#include "src/loader/modules.h"
#include "test_prod_gguf_helper.h"

#include "../../models/glm53/src/tensor_map.h"
#include "../../models/ik2/src/tensor_map.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace fs = std::filesystem;

namespace {

int g_pass = 0;
int g_fail = 0;
std::string g_self_exe_path;
std::set<std::string> g_controls_ran;

void mark_control_ran(const std::string & tag) {
    g_controls_ran.insert(tag);
}

// P2-02(a): Exact full-token integer parser for key=<int> lines in trace logs
// (never allows substring "discover_packs_total=1" to match "discover_packs_total=10"!).
bool parse_trace_int(const std::string & text, const std::string & key, int64_t & val_out) {
    val_out = -1;
    std::istringstream is(text);
    std::string line;
    const std::string prefix = key + "=";
    bool found = false;
    while (std::getline(is, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        if (line.rfind(prefix, 0) == 0) {
            const std::string num = line.substr(prefix.size());
            if (num.empty()) return false;
            size_t i = (num[0] == '-') ? 1u : 0u;
            if (i >= num.size()) return false;
            for (; i < num.size(); ++i) {
                if (num[i] < '0' || num[i] > '9') return false;
            }
            try {
                val_out = std::stoll(num);
                found = true;
            } catch (...) {
                return false;
            }
        }
    }
    return found;
}

bool check_trace_dp_exact(const std::string & log_txt, int64_t expected_total) {
    int64_t armed = -1, total = -1;
    return parse_trace_int(log_txt, "observer_armed", armed) && armed == 1 &&
           parse_trace_int(log_txt, "discover_packs_total", total) && total == expected_total;
}

std::string path_u8(const fs::path & p) {
    const auto u8 = p.u8string();
    return std::string(u8.begin(), u8.end());
}

fs::path path_from_utf8(const std::string & s) {
#if defined(__cpp_char8_t)
    std::u8string u8;
    u8.reserve(s.size());
    for (unsigned char c : s) u8.push_back(static_cast<char8_t>(c));
    return fs::path(u8);
#else
    return fs::u8path(s);
#endif
}

bool paths_equal_norm(const std::string & a, const std::string & b) {
    return path_from_utf8(a).lexically_normal() == path_from_utf8(b).lexically_normal();
}

void require(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

uint64_t current_pid_u64() {
#if defined(_WIN32)
    return static_cast<uint64_t>(_getpid());
#else
    return static_cast<uint64_t>(::getpid());
#endif
}

bool is_reparse_or_symlink(const fs::path & p) {
    std::error_code ec;
    const auto st = fs::symlink_status(p, ec);
    if (!ec && st.type() == fs::file_type::symlink) return true;
#if defined(_WIN32)
    const DWORD attrs = GetFileAttributesW(p.c_str());
    if (attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0) return true;
#endif
    return false;
}

// Exclusive per-run temporary directory (P1-08): never deletes a predictable pre-existing
// name, checks Windows reparse attributes before any chmod/descent, and never changes
// permissions through symlinks or junctions on cleanup.
struct TempDir {
    fs::path path;
    bool owned = false;

    explicit TempDir(const std::string & tag) {
        static std::atomic<uint64_t> seq{1};
        const uint64_t pid = current_pid_u64();
        const uint64_t ts = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const fs::path base = fs::temp_directory_path();
        for (int attempt = 0; attempt < 64; ++attempt) {
            const fs::path cand = base / ("maya_p5b_" + tag + "_" + std::to_string(pid) + "_" +
                                          std::to_string(ts) + "_" + std::to_string(seq.fetch_add(1)));
            std::error_code ec;
            if (fs::create_directory(cand, ec) && !ec) {
                path = cand;
                owned = true;
                return;
            }
        }
        throw std::runtime_error("TempDir: failed to acquire exclusive directory for " + tag);
    }

    ~TempDir() {
        if (!owned || path.empty()) return;
        if (is_reparse_or_symlink(path)) return;
        std::error_code ec;
        const auto root_st = fs::symlink_status(path, ec);
        if (ec || root_st.type() != fs::file_type::directory) return;
        fs::permissions(path, fs::perms::owner_all, fs::perm_options::add, ec);
        // Walk WITHOUT following symlinks or Windows junctions/reparse points!
        std::vector<fs::path> stack = {path};
        while (!stack.empty()) {
            const fs::path cur = stack.back();
            stack.pop_back();
            std::error_code it_ec;
            for (fs::directory_iterator it(cur, it_ec), end; !it_ec && it != end; it.increment(it_ec)) {
                const fs::path child = it->path();
                std::error_code cec;
                if (is_reparse_or_symlink(child)) {
                    fs::remove(child, cec);
                    continue;
                }
                const auto cst = fs::symlink_status(child, cec);
                if (cec) continue;
                if (cst.type() == fs::file_type::directory) {
                    fs::permissions(child, fs::perms::owner_all, fs::perm_options::add, cec);
                    stack.push_back(child);
                } else if (cst.type() == fs::file_type::regular) {
                    fs::permissions(child, fs::perms::owner_all, fs::perm_options::add, cec);
                }
            }
        }
        fs::remove_all(path, ec);
    }
};

void write_bytes(const fs::path & p, const std::string & data) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(data.data(), static_cast<std::streamsize>(data.size()));
    ofs.close();
}

std::string read_all_bytes(const fs::path & p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) return {};
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
}

// Minimal GGUF v3 writer supporting u16, u32, i32, f32, str, u32-array, str-array, and F32 tensors.
struct MiniGguf {
    struct Kv {
        std::string key;
        uint32_t type = 0;   // 2=u16, 4=u32, 5=i32, 6=f32, 8=str, 9=arr
        uint32_t atype = 0;
        std::string s;
        uint64_t u = 0;
        int64_t iv = 0;
        float fv = 0.0f;
        std::vector<uint64_t> arr_u;
        std::vector<uint8_t> arr_b;
        std::vector<std::string> arr_s;
    };
    struct Tensor {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type = 0;  // 0=F32, 1=F16, 2=Q4_0
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    void add_str(const std::string & k, const std::string & v) {
        Kv e;
        e.key = k;
        e.type = 8;
        e.s = v;
        kvs.push_back(std::move(e));
    }
    void add_u16(const std::string & k, uint16_t v) {
        Kv e;
        e.key = k;
        e.type = 2;
        e.u = v;
        kvs.push_back(std::move(e));
    }
    void add_u32(const std::string & k, uint32_t v) {
        Kv e;
        e.key = k;
        e.type = 4;
        e.u = v;
        kvs.push_back(std::move(e));
    }
    void add_i32(const std::string & k, int32_t v) {
        Kv e;
        e.key = k;
        e.type = 5;
        e.iv = v;
        kvs.push_back(std::move(e));
    }
    void add_f32_kv(const std::string & k, float v) {
        Kv e;
        e.key = k;
        e.type = 6;
        e.fv = v;
        kvs.push_back(std::move(e));
    }
    void add_u32_arr(const std::string & k, const std::vector<uint64_t> & v) {
        Kv e;
        e.key = k;
        e.type = 9;
        e.atype = 4;
        e.arr_u = v;
        kvs.push_back(std::move(e));
    }
    void add_str_arr(const std::string & k, const std::vector<std::string> & v) {
        Kv e;
        e.key = k;
        e.type = 9;
        e.atype = 8;
        e.arr_s = v;
        kvs.push_back(std::move(e));
    }
    void add_bool_arr(const std::string & k, const std::vector<uint8_t> & v) {
        Kv e;
        e.key = k;
        e.type = 9;
        e.atype = 7;
        e.arr_b = v;
        kvs.push_back(std::move(e));
    }
    void add_bool(const std::string & k, bool v) {
        Kv e;
        e.key = k;
        e.type = 7;
        e.u = v ? 1u : 0u;
        kvs.push_back(std::move(e));
    }
    void add_f32(const std::string & name, const std::vector<int64_t> & ne) {
        tensors.push_back({name, ne, 0u});
    }
    void add_f16(const std::string & name, const std::vector<int64_t> & ne) {
        tensors.push_back({name, ne, 1u});
    }
    void add_q4_0(const std::string & name, const std::vector<int64_t> & ne) {
        tensors.push_back({name, ne, 2u});
    }

    static uint64_t tensor_nbytes(const Tensor & t) {
        uint64_t rows = 1;
        for (size_t i = 1; i < t.ne.size(); ++i) rows *= static_cast<uint64_t>(t.ne[i]);
        const uint64_t ne0 = t.ne.empty() ? 0ull : static_cast<uint64_t>(t.ne[0]);
        if (t.type == 2u) {
            return ((ne0 + 31ull) / 32ull) * 18ull * rows;  // Q4_0: 18 bytes per 32 elements
        }
        if (t.type == 1u) {
            return ne0 * 2ull * rows;  // F16
        }
        return ne0 * 4ull * rows;  // F32
    }

    void write(const fs::path & dst, bool alias_data = false) const {
        std::error_code ec;
        fs::create_directories(dst.parent_path(), ec);
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        auto w_raw = [&](const void * p, size_t n) { f.write(static_cast<const char *>(p), static_cast<std::streamsize>(n)); };
        auto w_u8  = [&](uint8_t v) { w_raw(&v, 1); };
        auto w_u16 = [&](uint16_t v) { w_raw(&v, 2); };
        auto w_u32 = [&](uint32_t v) { w_raw(&v, 4); };
        auto w_i32 = [&](int32_t v) { w_raw(&v, 4); };
        auto w_f32 = [&](float v) { w_raw(&v, 4); };
        auto w_u64 = [&](uint64_t v) { w_raw(&v, 8); };
        auto w_i64 = [&](int64_t v) { w_raw(&v, 8); };
        auto w_str = [&](const std::string & s) {
            w_u64(s.size());
            if (!s.empty()) w_raw(s.data(), s.size());
        };

        w_raw("GGUF", 4);
        w_u32(3u);
        w_u64(tensors.size());
        w_u64(kvs.size());

        for (const auto & kv : kvs) {
            w_str(kv.key);
            w_u32(kv.type);
            if (kv.type == 8) {
                w_str(kv.s);
            } else if (kv.type == 7) {
                w_u8(kv.u ? 1u : 0u);
            } else if (kv.type == 2) {
                w_u16(static_cast<uint16_t>(kv.u));
            } else if (kv.type == 4) {
                w_u32(static_cast<uint32_t>(kv.u));
            } else if (kv.type == 5) {
                w_i32(static_cast<int32_t>(kv.iv));
            } else if (kv.type == 6) {
                w_f32(kv.fv);
            } else if (kv.type == 9) {
                w_u32(kv.atype);
                if (kv.atype == 4) {
                    w_u64(kv.arr_u.size());
                    for (uint64_t x : kv.arr_u) w_u32(static_cast<uint32_t>(x));
                } else if (kv.atype == 7) {
                    w_u64(kv.arr_b.size());
                    for (uint8_t x : kv.arr_b) w_u8(x ? 1u : 0u);
                } else if (kv.atype == 8) {
                    w_u64(kv.arr_s.size());
                    for (const auto & s : kv.arr_s) w_str(s);
                }
            }
        }

        uint64_t off = 0;
        uint64_t data_needed = 0;
        for (const auto & t : tensors) {
            w_str(t.name);
            w_u32(static_cast<uint32_t>(t.ne.size()));
            for (int64_t d : t.ne) w_i64(d);
            w_u32(t.type);
            const uint64_t bytes = tensor_nbytes(t);
            const uint64_t aligned_bytes = (bytes + 31ull) & ~31ull;
            if (alias_data) {
                w_u64(0ull);
                if (aligned_bytes > data_needed) data_needed = aligned_bytes;
            } else {
                w_u64(off);
                off += aligned_bytes;
                data_needed = off;
            }
        }
        const auto pos = static_cast<uint64_t>(f.tellp());
        const uint64_t aligned = (pos + 31ull) & ~31ull;
        for (uint64_t i = pos; i < aligned; ++i) {
            const char z = 0;
            w_raw(&z, 1);
        }
        if (data_needed > 0) {
            std::vector<char> chunk(std::min<uint64_t>(data_needed, 1u << 20), 0);
            uint64_t rem = data_needed;
            while (rem > 0) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(rem, chunk.size()));
                w_raw(chunk.data(), n);
                rem -= n;
            }
        }
        f.close();
    }
};

// Writes a compact, fully loadable and CPU-runnable Qwen4MoE GGUF (with optional real MTP block)
// for P1-01 (canonical ID verification through load_verified + load_from_opened) and R6-P1-01
// (live one-shot --require-mtp CLI verification). Also supports writing an MTP-only companion file
// (`mtp_only=true`) or adding `split.count=1, split.no=0` metadata (`split_singleton=true`).
void write_working_qwen4_gguf(const fs::path & path, bool with_mtp, uint32_t n_ctx_train = 256u,
                              bool mtp_only = false, bool split_singleton = false) {
    constexpr uint32_t n_layer       = 4u;
    const uint32_t     n_mtp         = (with_mtp || mtp_only) ? 1u : 0u;
    const uint32_t     n_all         = n_layer + n_mtp;
    constexpr uint32_t n_vocab       = 64u;
    const uint32_t     n_ctx         = n_ctx_train;
    constexpr uint32_t D             = 64u;
    constexpr uint32_t nh            = 4u;
    constexpr uint32_t nkv           = 2u;
    constexpr uint32_t hd            = 32u;
    constexpr uint32_t n_rot         = 16u;
    constexpr uint32_t hc            = 4u;
    constexpr uint32_t hc_lr         = 8u;
    constexpr uint32_t hc_dim        = hc * D;
    constexpr uint32_t n_expert      = 4u;
    constexpr uint32_t n_expert_used = 2u;
    constexpr uint32_t ff_exp        = 32u;
    constexpr uint32_t ff_shexp      = 32u;
    constexpr uint32_t conv          = 4u;
    constexpr uint32_t state         = 16u;
    constexpr uint32_t groups        = 2u;
    constexpr uint32_t dt_rank       = 4u;
    constexpr uint32_t key_dim       = state * groups;
    constexpr uint32_t value_dim     = state * dt_rank;
    constexpr uint32_t conv_dim      = 2u * key_dim + value_dim;
    constexpr uint32_t idx_heads     = 2u;
    constexpr uint32_t idx_dim       = 32u;
    constexpr uint32_t top_k         = 131072u;
    constexpr uint32_t ratio         = 4u;

    std::vector<uint32_t> rec(n_all, 0u);
    std::vector<int32_t>  cratios(n_all, 0);
    for (uint32_t il = 0; il < n_all; ++il) {
        const bool is_rec = (il < n_layer) && (il != 3u);
        rec[il]           = is_rec ? 1u : 0u;
        cratios[il]       = is_rec ? 0 : static_cast<int32_t>(ratio);
    }

    maya_test_prod::MiniKv kv;
    const std::string a = "qwen4exp.";
    kv.str("general.architecture", "qwen4exp");
    kv.str("general.type", "model");
    kv.str("general.name", mtp_only ? "p5b-qwen4-mtp-only"
                                    : (with_mtp ? "p5b-qwen4-with-mtp" : "p5b-qwen4-no-mtp"));
    kv.u32("general.file_type", 0u);
    kv.u32("general.quantization_version", 2u);
    if (split_singleton) {
        auto put_u16_kv = [&](const std::string & key, uint16_t val) {
            kv.put_str(key);
            kv.put_u32(2u);  // GGUF u16
            const size_t n = kv.buf.size();
            kv.buf.resize(n + 2u);
            std::memcpy(kv.buf.data() + n, &val, 2u);
            ++kv.count;
        };
        put_u16_kv("split.no", 0u);
        put_u16_kv("split.count", 1u);
    }
    kv.u32(a + "block_count", n_all);
    kv.u32(a + "context_length", n_ctx);
    kv.u32(a + "embedding_length", D);
    kv.u32(a + "attention.head_count", nh);
    kv.u32(a + "attention.head_count_kv", nkv);
    kv.i32_arr(a + "rope.dimension_sections", {3, 3, 2, 0});
    kv.f32(a + "rope.freq_base", 10000000.0f);
    kv.f32(a + "attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32(a + "expert_count", n_expert);
    kv.u32(a + "expert_used_count", n_expert_used);
    kv.u32(a + "attention.key_length", hd);
    kv.u32(a + "attention.value_length", hd);
    kv.u32(a + "expert_feed_forward_length", ff_exp);
    kv.u32(a + "expert_shared_feed_forward_length", ff_shexp);
    if (with_mtp || mtp_only) {
        kv.u32(a + "nextn_predict_layers", 1u);
    }
    kv.u32(a + "ssm.conv_kernel", conv);
    kv.u32(a + "ssm.state_size", state);
    kv.u32(a + "ssm.group_count", groups);
    kv.u32(a + "ssm.time_step_rank", dt_rank);
    kv.u32(a + "ssm.inner_size", value_dim);
    kv.u32_arr(a + "attention.recurrent_layers", rec);
    kv.u32(a + "full_attention_interval", 4u);
    kv.u32(a + "rope.dimension_count", n_rot);
    kv.u32(a + "hyper_connection.count", hc);
    kv.u32(a + "hyper_connection.low_rank", hc_lr);
    kv.u32(a + "attention.indexer.head_count", idx_heads);
    kv.u32(a + "attention.indexer.key_length", idx_dim);
    kv.u32(a + "attention.indexer.top_k", top_k);
    kv.i32_arr(a + "attention.compress_ratios", cratios);
    maya_test_prod::add_dummy_tokenizer(kv, n_vocab);

    std::vector<maya_test_prod::MiniTensor> ts;
    auto add_t = [&](const std::string & nm, std::vector<int64_t> dims) {
        ts.push_back(maya_test_prod::make_f32_tensor(nm, std::move(dims)));
    };
    auto add_hc = [&](const std::string & p, const std::string & mod) {
        add_t(p + "hc_" + mod + "_norm.weight", {D, hc});
        add_t(p + "hc_" + mod + "_down_inject.weight", {hc_dim, hc_lr + hc});
        add_t(p + "hc_" + mod + "_up.weight", {hc_lr, hc_dim});
    };

    add_t("token_embd.weight", {D, n_vocab});
    const uint32_t il_start = mtp_only ? n_layer : 0u;
    for (uint32_t il = il_start; il < n_all; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_hc(p, "attn");
        if (rec[il] != 0u) {
            add_t(p + "attn_qkv_gate.weight", {D, conv_dim + value_dim});
            add_t(p + "ssm_conv1d.weight", {conv, conv_dim});
            add_t(p + "ssm_dt.bias", {dt_rank});
            add_t(p + "ssm_a", {dt_rank});
            add_t(p + "ssm_beta_alpha.weight", {D, 2 * dt_rank});
            add_t(p + "ssm_norm.weight", {state});
            add_t(p + "ssm_out.weight", {value_dim, D});
        } else {
            add_t(p + "attn_q.weight", {D, 2 * hd * nh});
            add_t(p + "attn_k.weight", {D, hd * nkv});
            add_t(p + "attn_v.weight", {D, hd * nkv});
            add_t(p + "attn_output.weight", {hd * nh, D});
            add_t(p + "attn_q_norm.weight", {hd});
            add_t(p + "attn_k_norm.weight", {hd});
            add_t(p + "indexer.q_proj.weight", {D, idx_heads * idx_dim});
            add_t(p + "indexer.k_proj.weight", {D, idx_dim});
            add_t(p + "indexer.q_norm.weight", {idx_dim});
            add_t(p + "indexer.k_norm.weight", {idx_dim});
        }
        add_hc(p, "ffn");
        add_t(p + "ffn_gate_inp.weight", {D, n_expert});
        add_t(p + "ffn_gate_up_exps.weight", {D, 2 * ff_exp, n_expert});
        add_t(p + "ffn_down_exps.weight", {ff_exp, D, n_expert});
        add_t(p + "ffn_gate_inp_shexp.weight", {D});
        add_t(p + "ffn_gate_shexp.weight", {D, ff_shexp});
        add_t(p + "ffn_up_shexp.weight", {D, ff_shexp});
        add_t(p + "ffn_down_shexp.weight", {ff_shexp, D});
        if (il >= n_layer) {
            add_t(p + "nextn.eh_proj.weight", {2 * D, D});
            add_t(p + "nextn.enorm.weight", {D});
            add_t(p + "nextn.hnorm.weight", {D, hc});
            add_t(p + "nextn.hc_head_norm.weight", {D, hc});
            add_t(p + "nextn.hc_head_down.weight", {hc_dim, hc_lr});
            add_t(p + "nextn.hc_head_up.weight", {hc_lr, hc_dim});
        }
    }
    if (!mtp_only) {
        add_t("output_hc_norm.weight", {D, hc});
        add_t("output_hc_down.weight", {hc_dim, hc_lr});
        add_t("output_hc_up.weight", {hc_lr, hc_dim});
        add_t("output.weight", {D, n_vocab});
    }

    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    maya_test_prod::write_gguf_file(path_u8(path), kv, ts);
}

// Writes a compact HY4 GGUF with a token-dependent Engram side-table so cancelled token A
// would silently perturb token B if hy4_token_hist_ survived reconfiguration (R6-P0-01).
void write_hy4_engram_gguf(const fs::path & path) {
    constexpr uint32_t E = 64u, H = 2u, NE = 4u, FF = 32u, QR = 16u, KL = 16u, KM = 16u, VM = 16u, ROT = 8u;
    constexpr uint32_t HC = 1u, V = 32u;
    constexpr uint32_t EG_DIM = 16u, EG_NGRAM = 2u, EG_HEADS = 2u, EG_COLS = 2u, EG_ROWS = 16u, EG_PAD_TOK = 7u;
    maya_test_prod::MiniKv kv;
    maya_test_prod::add_dummy_tokenizer(kv, V);
    const std::string hp = "hy_v4_flash.";
    kv.str("general.architecture", "hy_v4_flash");
    kv.str("general.name", "p5b-hy4-engram");
    kv.u32(hp + "block_count", 2u);
    kv.u32(hp + "context_length", 128u);
    kv.u32(hp + "embedding_length", E);
    kv.u32(hp + "feed_forward_length", FF);
    kv.u32(hp + "expert_count", NE);
    kv.u32(hp + "expert_used_count", 2u);
    kv.u32(hp + "expert_feed_forward_length", FF);
    kv.u32(hp + "expert_latent_length", E);
    kv.u32(hp + "leading_dense_block_count", 2u);
    kv.u32(hp + "attention.head_count", H);
    kv.u32(hp + "attention.head_count_kv", 1u);
    kv.u32(hp + "attention.q_lora_rank", QR);
    kv.u32(hp + "attention.kv_lora_rank", KL);
    kv.u32(hp + "attention.key_length_mla", KM);
    kv.u32(hp + "attention.value_length_mla", VM);
    kv.u32(hp + "rope.dimension_count", ROT);
    kv.u32(hp + "hyper_connection.count", HC);
    kv.u32(hp + "vocab_size", V);
    kv.u32_arr(hp + "ple.layers", {0u});
    kv.u32(hp + "ple.ngram_size", EG_NGRAM);
    kv.u32(hp + "ple.heads_per_ngram", EG_HEADS);
    kv.u32(hp + "embedding_length_per_layer_input", EG_DIM);
    kv.u32_arr(hp + "ple.layer_multipliers", {3u, 5u});
    kv.u32_arr(hp + "ple.head_offsets", {0u, 8u});
    kv.u32_arr(hp + "ple.head_vocab_sizes", {7u, 7u});
    std::vector<int32_t> tmap(V);
    for (uint32_t i = 0; i < V; ++i) tmap[i] = static_cast<int32_t>(i);
    kv.i32_arr(hp + "engram.token_map", tmap);
    kv.u32(hp + "engram.pad_token_id", EG_PAD_TOK);

    std::vector<maya_test_prod::MiniTensor> ts;
    auto mk = [&](const std::string & nm, std::vector<int64_t> dims, float scale = 1.0f) {
        auto t = maya_test_prod::make_f32_tensor(nm, std::move(dims));
        if (scale != 1.0f) {
            for (size_t off = 0; off + 4u <= t.data.size(); off += 4u) {
                float v = 0.0f;
                std::memcpy(&v, t.data.data() + off, 4u);
                v *= scale;
                std::memcpy(t.data.data() + off, &v, 4u);
            }
        }
        return t;
    };
    ts.push_back(mk("token_embd.weight", {E, V}));
    ts.push_back(mk("output.weight", {E, V}));
    ts.push_back(mk("output_norm.weight", {E}));
    ts.push_back(mk("output_hc_fn.weight", {E, 1}));
    ts.push_back(mk("output_hc_base.weight", {1}));
    ts.push_back(mk("output_hc_scale.weight", {1}));
    {
        maya_test_prod::MiniTensor ple{};
        ple.name = "per_layer_token_embd.weight";
        ple.ggml_type = q4::T_F8_E4M3;
        ple.ne = {EG_DIM, EG_ROWS};
        ple.data.resize(EG_DIM * EG_ROWS);
        for (uint32_t r = 0; r < EG_ROWS; ++r) {
            for (uint32_t d = 0; d < EG_DIM; ++d) {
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
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    maya_test_prod::write_gguf_file(path_u8(path), kv, ts);
}

// Writes a compact DS4 GGUF with configurable sliding_window, optional token-dependent Engram side-table,
// and optional NaN embedding row (`nan_embed_tok`) for deterministic mid-loop forward_all failure testing.
void write_ds4_custom_gguf(const fs::path & path, uint32_t sliding_window, bool with_engram,
                           int nan_embed_tok = -1) {
    constexpr uint32_t E = 64u, H = 4u, NE = 4u, FF = 32u, QR = 32u, KVR = 32u, ROT = 8u, HC = 2u, V = 32u;
    constexpr uint32_t EG_DIM = 16u, EG_NGRAM = 2u, EG_HEADS = 1u, EG_ROWS = 16u;
    maya_test_prod::MiniKv kv;
    maya_test_prod::add_dummy_tokenizer(kv, V);
    kv.str("general.architecture", "deepseek41");
    kv.str("general.name", with_engram ? "p5b-ds4-engram" : "p5b-ds4-swa");
    kv.u32("deepseek41.block_count", 2u);
    kv.u32("deepseek41.context_length", 512u);
    kv.u32("deepseek41.embedding_length", E);
    kv.u32("deepseek41.attention.head_count", H);
    kv.u32("deepseek41.attention.head_count_kv", 1u);
    kv.u32("deepseek41.attention.key_length", KVR);
    kv.u32("deepseek41.attention.q_lora_rank", QR);
    kv.u32("deepseek41.attention.qk_head_dim", KVR);
    kv.u32("deepseek41.rope.dimension_count", ROT);
    kv.u32("deepseek41.expert_count", NE);
    kv.u32("deepseek41.expert_used_count", 2u);
    kv.u32("deepseek41.expert_feed_forward_length", FF);
    kv.u32("deepseek41.hyper_connection.count", HC);
    kv.u32("deepseek41.vocab_size", V);
    if (sliding_window > 0u) {
        kv.u32("deepseek41.attention.sliding_window", sliding_window);
    }
    kv.u32_arr("deepseek41.attention.kv_source_layers", {0u});
    kv.u32_arr("deepseek41.attention.compress_ratios", {1u, 1u});
    if (with_engram) {
        kv.u32_arr("deepseek41.engram.layers", {0u});
        kv.u32("deepseek41.engram.max_ngram_size", EG_NGRAM);
        kv.u32("deepseek41.engram.head_count", EG_HEADS);
        kv.u32("deepseek41.engram.head_dim", EG_DIM);
        kv.u32("deepseek41.engram.pad_token_id", 7u);
        std::vector<int32_t> tmap(V);
        for (uint32_t i = 0; i < V; ++i) tmap[i] = static_cast<int32_t>(i);
        kv.i32_arr("deepseek41.engram.token_map", tmap);
        kv.u32_arr("deepseek41.engram.multipliers", {3u, 5u});
        kv.u32_arr("deepseek41.engram.primes", {7u});
        kv.u32_arr("deepseek41.engram.offsets", {0u});
    }
    std::vector<maya_test_prod::MiniTensor> ts;
    auto mk = [&](const std::string & nm, std::vector<int64_t> dims, float scale = 1.0f) {
        auto t = maya_test_prod::make_f32_tensor(nm, std::move(dims));
        if (scale != 1.0f) {
            for (size_t off = 0; off + 4u <= t.data.size(); off += 4u) {
                float v = 0.0f;
                std::memcpy(&v, t.data.data() + off, 4u);
                v *= scale;
                std::memcpy(t.data.data() + off, &v, 4u);
            }
        }
        return t;
    };
    auto tok_embd = mk("token_embd.weight", {E, V});
    if (nan_embed_tok >= 0 && static_cast<uint32_t>(nan_embed_tok) < V) {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const size_t row_off = static_cast<size_t>(nan_embed_tok) * E * 4u;
        for (uint32_t c = 0; c < E; ++c) {
            std::memcpy(tok_embd.data.data() + row_off + static_cast<size_t>(c) * 4u, &qnan, 4u);
        }
    }
    ts.push_back(std::move(tok_embd));
    ts.push_back(mk("output_norm.weight", {E}));
    ts.push_back(mk("output.weight", {E, V}));
    for (uint32_t l = 0; l < 2u; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (l == 0u) {
            ts.push_back(mk(p + "attn_compressor_kv.weight", {E, KVR}));
            ts.push_back(mk(p + "attn_compressor_norm.weight", {KVR}));
            if (with_engram) {
                ts.push_back(mk(p + "engram_embd.weight", {EG_DIM, EG_ROWS}, 8.0f));
                ts.push_back(mk(p + "engram_kv.weight", {EG_DIM, (HC + 1u) * E}, 4.0f));
                ts.push_back(mk(p + "engram_gate.weight", {E, HC}, 2.0f));
            }
        }
        ts.push_back(mk(p + "attn_norm.weight", {E}));
        ts.push_back(mk(p + "ffn_norm.weight", {E}));
        ts.push_back(mk(p + "hc_attn_fn.weight", {2 * E, 8}));
        ts.push_back(mk(p + "hc_attn_base.weight", {8}));
        ts.push_back(mk(p + "hc_attn_scale.weight", {3}));
        ts.push_back(mk(p + "hc_ffn_fn.weight", {2 * E, 8}));
        ts.push_back(mk(p + "hc_ffn_base.weight", {8}));
        ts.push_back(mk(p + "hc_ffn_scale.weight", {3}));
        ts.push_back(mk(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(mk(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(mk(p + "attn_q_b.weight", {QR, H * KVR}));
        ts.push_back(mk(p + "attn_kv_a_mqa.weight", {E, KVR}));
        ts.push_back(mk(p + "attn_kv_a_norm.weight", {KVR}));
        ts.push_back(mk(p + "attn_output.weight", {H * KVR, E}));
        ts.push_back(mk(p + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(mk(p + "exp_probs_b.bias", {NE}));
        ts.push_back(mk(p + "ffn_gate_exps.weight", {E, FF, NE}));
        ts.push_back(mk(p + "ffn_up_exps.weight", {E, FF, NE}));
        ts.push_back(mk(p + "ffn_down_exps.weight", {FF, E, NE}));
        ts.push_back(mk(p + "ffn_gate_shexp.weight", {E, FF}));
        ts.push_back(mk(p + "ffn_up_shexp.weight", {E, FF}));
        ts.push_back(mk(p + "ffn_down_shexp.weight", {FF, E}));
    }
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    maya_test_prod::write_gguf_file(path_u8(path), kv, ts);
}

// Stages a mock backend pack into installed layout: <td.path>/<subdir>/packs/<pack_id>/maya-backend-<pack_id><suffix>.
fs::path stage_installed_pack(const TempDir & td, const std::string & subdir,
                              const std::string & pack_id, const std::string & src_pack_path) {
    std::error_code ec;
    const fs::path dst_dir = td.path / subdir / "packs" / pack_id;
    fs::create_directories(dst_dir, ec);
    const fs::path dst = dst_dir / ("maya-backend-" + pack_id + std::string(maya::loader::suffix));
    fs::copy_file(path_from_utf8(src_pack_path), dst, fs::copy_options::overwrite_existing, ec);
    require(!ec && fs::is_regular_file(dst),
            "H2 test setup: staged installed pack " + pack_id + " at " + path_u8(dst));
    return dst;
}

#if !defined(_WIN32)
struct CliRunResult {
    int exit_code = -1;
    std::string stdout_text;
    std::string stderr_text;
};

CliRunResult run_cli_bin_capture_env(const TempDir & td, const fs::path & bin_path, const std::string & tag,
                                     const std::string & env_prefix, const std::string & args_quoted) {
    CliRunResult out;
    const fs::path out_f = td.path / ("cli_out_" + tag + ".txt");
    const fs::path err_f = td.path / ("cli_err_" + tag + ".txt");
    const std::string cmd = (env_prefix.empty() ? "" : (env_prefix + " ")) +
                            "\"" + path_u8(bin_path) + "\" " + args_quoted +
                            " >\"" + path_u8(out_f) + "\" 2>\"" + path_u8(err_f) + "\"";
    const int st = std::system(cmd.c_str());
    out.exit_code   = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    out.stdout_text = read_all_bytes(out_f);
    out.stderr_text = read_all_bytes(err_f);
    return out;
}

CliRunResult run_cli_bin_capture(const TempDir & td, const fs::path & bin_path, const std::string & tag,
                                 const std::string & args_quoted) {
    return run_cli_bin_capture_env(td, bin_path, tag, "", args_quoted);
}

#if defined(Q4_CORE_CLI_BIN)
CliRunResult run_cli_capture(const TempDir & td, const std::string & tag, const std::string & args_quoted) {
    return run_cli_bin_capture(td, path_from_utf8(Q4_CORE_CLI_BIN), tag, args_quoted);
}
#endif
#if defined(Q4_P5B_TRACED_CLI_BIN)
CliRunResult run_traced_cli_capture_env(const TempDir & td, const std::string & tag,
                                        const std::string & env_prefix, const std::string & args_quoted) {
    return run_cli_bin_capture_env(td, path_from_utf8(Q4_P5B_TRACED_CLI_BIN), tag, env_prefix, args_quoted);
}
#endif
#endif

// Compact valid DeepSeek-V4.1 EXL3 safetensors directory builder for P2-02 positive bind & P1-01 handle tests.
struct Exl3MiniShardBuilder {
    struct Rec {
        std::string name;
        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t off0 = 0;
        uint64_t off1 = 0;
    };
    std::vector<Rec> recs;
    std::vector<uint8_t> payload;

    void add(const std::string & name, const std::string & dtype, const std::vector<int64_t> & shape,
             const void * src, size_t nbytes) {
        const size_t pad = (8u - (payload.size() & 7u)) & 7u;
        payload.resize(payload.size() + pad, 0u);
        Rec r{};
        r.name = name;
        r.dtype = dtype;
        r.shape = shape;
        r.off0 = payload.size();
        if (nbytes > 0u) {
            const size_t pos = payload.size();
            payload.resize(pos + nbytes);
            std::memcpy(payload.data() + pos, src, nbytes);
        }
        r.off1 = payload.size();
        recs.push_back(std::move(r));
    }

    void write(const fs::path & path) const {
        std::ostringstream hdr;
        hdr << "{";
        for (size_t i = 0; i < recs.size(); ++i) {
            if (i > 0u) hdr << ",";
            const auto & r = recs[i];
            hdr << "\"" << r.name << "\":{\"dtype\":\"" << r.dtype << "\",\"shape\":[";
            for (size_t d = 0; d < r.shape.size(); ++d) {
                if (d > 0u) hdr << ",";
                hdr << r.shape[d];
            }
            hdr << "],\"data_offsets\":[" << r.off0 << "," << r.off1 << "]}";
        }
        hdr << "}";
        std::string hs = hdr.str();
        while ((hs.size() & 7u) != 0u) hs.push_back(' ');
        const uint64_t hlen = hs.size();
        std::error_code ec;
        fs::create_directories(path.parent_path(), ec);
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char *>(&hlen), 8);
        os.write(hs.data(), static_cast<std::streamsize>(hs.size()));
        if (!payload.empty()) {
            os.write(reinterpret_cast<const char *>(payload.data()), static_cast<std::streamsize>(payload.size()));
        }
    }
};

void write_mini_ds4_exl3_dir(const fs::path & dir, uint32_t tag_seed = 1u, bool two_shards = false) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    const uint32_t NL = 2u, E = 64u, V = 64u, H = 2u, HD = 64u, QR = 64u;
    const uint32_t OG = 1u, OL = 64u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
    const uint32_t IH = 1u, ID = 64u, NE = 2u, FF = 64u, HC = 1u;
    {
        std::ofstream cf(dir / "config.json", std::ios::trunc);
        cf << "{\n"
              "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
              "  \"model_type\": \"deepseek_v41\",\n"
              "  \"quantization_config\": {\"quant_method\": \"exl3\", \"codebook\": \"mul1\", \"head_bits\": 4, \"avg_bits\": 4.0},\n"
              "  \"text_config\": {\n"
              "    \"model_type\": \"deepseek_v41_text\",\n"
              "    \"vocab_size\": " << V << ", \"hidden_size\": " << E << ", \"moe_intermediate_size\": " << FF << ",\n"
              "    \"num_hidden_layers\": " << NL << ", \"num_attention_heads\": " << H << ", \"num_key_value_heads\": 1,\n"
              "    \"head_dim\": " << HD << ", \"qk_rope_head_dim\": 32, \"q_lora_rank\": " << QR << ",\n"
              "    \"o_lora_rank\": " << OL << ", \"o_groups\": " << OG << ", \"swiglu_limit\": 10.0,\n"
              "    \"rms_norm_eps\": 1e-6, \"rope_theta\": 10000, \"compress_rope_theta\": 160000,\n"
              "    \"n_routed_experts\": " << NE << ", \"num_experts_per_tok\": 2, \"routed_scaling_factor\": 1.5,\n"
              "    \"sliding_window\": 16, \"compress_ratios\": [0, 2],\n"
              "    \"kv_source_layer_ids\": [1], \"index_source_layer_ids\": [1],\n"
              "    \"index_n_heads\": " << IH << ", \"index_head_dim\": " << ID << ", \"index_topk\": 8,\n"
              "    \"candidate_block_size\": 4, \"candidate_top_k_blocks\": 4,\n"
              "    \"mhc_n_streams\": " << HC << ", \"mhc_sinkhorn_iters\": 10, \"mhc_eps\": 1e-6,\n"
              "    \"max_position_embeddings\": 512\n"
              "  }\n}\n";
    }
    Exl3MiniShardBuilder sb0, sb1;
    Exl3MiniShardBuilder * cur_sb = &sb0;
    auto add_zeros_f16 = [&](const std::string & name, const std::vector<int64_t> & shape, uint16_t fill) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n, fill);
        cur_sb->add(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
    };
    auto add_zeros_f32 = [&](const std::string & name, const std::vector<int64_t> & shape, float fill) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n, fill);
        cur_sb->add(name, "F32", shape, v.data(), v.size() * sizeof(float));
    };
    auto add_exl3 = [&](const std::string & base, uint32_t k, uint32_t n, uint32_t k2) {
        const size_t n_i16 = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
        std::vector<uint16_t> tr(n_i16, static_cast<uint16_t>(tag_seed & 0xffffu));
        std::vector<uint16_t> suh(k, 0x3c00u), svh(n, 0x3c00u);
        const int32_t tag = 1;
        cur_sb->add(base + ".trellis", "I16",
                    {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u), static_cast<int64_t>(8u * k2)},
                    tr.data(), tr.size() * sizeof(uint16_t));
        cur_sb->add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * sizeof(uint16_t));
        cur_sb->add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * sizeof(uint16_t));
        cur_sb->add(base + ".mul1", "I32", {}, &tag, sizeof(tag));
    };

    add_zeros_f16("embed.weight", {static_cast<int64_t>(V), static_cast<int64_t>(E)}, 0x3800u);
    add_zeros_f16("norm.weight", {static_cast<int64_t>(E)}, 0x3c00u);
    add_exl3("head", E, V, 8u);
    for (uint32_t il = 0; il < NL; ++il) {
        cur_sb = (two_shards && il >= 1u) ? &sb1 : &sb0;
        const std::string lp = "layers." + std::to_string(il) + ".";
        add_zeros_f16(lp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0x3c00u);
        add_zeros_f16(lp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0x3c00u);
        add_exl3(lp + "attn.wq_a", E, QR, 8u);
        add_zeros_f16(lp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0x3c00u);
        add_exl3(lp + "attn.wq_b", QR, H * HD, 8u);
        add_exl3(lp + "attn.wkv", E, HD, 8u);
        add_zeros_f16(lp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0x3c00u);
        add_zeros_f32(lp + "attn.attn_sink", {static_cast<int64_t>(H)}, 0.0f);
        add_exl3(lp + "attn.wo_a.slice.0", OA_PER, OL, 8u);
        add_exl3(lp + "attn.wo_b", OA_TOT, E, 8u);
        if (il == 1u) {
            add_zeros_f16(lp + "attn.compressor.norm.weight", {static_cast<int64_t>(HD)}, 0x3c00u);
            add_exl3(lp + "attn.compressor.wgate", E, HD, 8u);
            add_exl3(lp + "attn.compressor.wkv", E, HD, 8u);
            add_zeros_f16(lp + "attn.indexer.k_norm.weight", {static_cast<int64_t>(ID)}, 0x3c00u);
            add_zeros_f16(lp + "attn.indexer.wk.weight", {static_cast<int64_t>(ID), static_cast<int64_t>(HD)}, 0x3800u);
            add_zeros_f16(lp + "attn.indexer.weights_proj.weight", {static_cast<int64_t>(IH), static_cast<int64_t>(E)}, 0x3800u);
            add_exl3(lp + "attn.indexer.wq_b", QR, IH * ID, 8u);
        }
        add_zeros_f16(lp + "ffn.gate.weight", {static_cast<int64_t>(NE), static_cast<int64_t>(E)}, 0x3800u);
        add_zeros_f16(lp + "ffn.gate.bias", {static_cast<int64_t>(NE)}, 0x0000u);
        add_exl3(lp + "ffn.shared_experts.w1", E, FF, 8u);
        add_exl3(lp + "ffn.shared_experts.w3", E, FF, 8u);
        add_exl3(lp + "ffn.shared_experts.w2", FF, E, 8u);
        for (uint32_t e = 0; e < NE; ++e) {
            const std::string eb = lp + "ffn.experts." + std::to_string(e) + ".";
            add_exl3(eb + "w1", E, FF, 8u);
            add_exl3(eb + "w3", E, FF, 8u);
            add_exl3(eb + "w2", FF, E, 8u);
        }
    }
    if (two_shards) {
        sb0.write(dir / "model-00001-of-00002.safetensors");
        sb1.write(dir / "model-00002-of-00002.safetensors");
        std::ofstream idx(dir / "model.safetensors.index.json", std::ios::trunc);
        idx << "{\"metadata\":{},\"weight_map\":{";
        bool first = true;
        for (const auto & r : sb0.recs) {
            if (!first) idx << ",";
            first = false;
            idx << "\"" << r.name << "\":\"model-00001-of-00002.safetensors\"";
        }
        for (const auto & r : sb1.recs) {
            if (!first) idx << ",";
            first = false;
            idx << "\"" << r.name << "\":\"model-00002-of-00002.safetensors\"";
        }
        idx << "}}\n";
    } else {
        sb0.write(dir / "model.safetensors");
    }
}

// =============================================================================
// H1 Tests: Single 6-model production catalogue, variant identity, production
//           constructors, modular binding, and FITQ scope
// =============================================================================

void test_h1_catalogue_and_identity() {
    TempDir td("h1");

    // 1. Single reviewed 6-model production catalogue & registry enforcement.
    const auto & ids = maya::exec::in_scope_module_ids();
    require(ids.size() == 6u, "H1: in_scope_module_ids has exactly 6 models");
    for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
        require(maya::exec::is_in_scope_module(id), std::string("H1: in-scope includes ") + id);
        const auto * cat = maya::loader::find_production_catalogue_entry(id);
        require(cat != nullptr && cat->module_version == "1.0",
                std::string("H1: production catalogue entry present with version 1.0 for ") + id);
    }
    for (const char * retired : {"mm3", "ling", "ling3_2", "qwen38"}) {
        require(!maya::exec::is_in_scope_module(retired), std::string("H1: in-scope excludes ") + retired);
    }

    const auto reg = maya::loader::builtin_registry({});
    for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
        bool ok = false;
        try {
            auto mod = reg.open(id);
            const auto & mf = reg.manifest(id);
            ok = (mod && mod->id && std::string(mod->id) == id && mf.module_version == "1.0");
            // Verify non-Qwen manifests no longer claim FITQ.
            if (std::string(id) != "qwen4moe") {
                for (const auto & fmt : mf.formats) {
                    if (fmt == "fitq") ok = false;
                }
            }
        } catch (...) {
            ok = false;
        }
        require(ok, std::string("H1: built-in registry opens and validates catalogue manifest for ") + id);
    }
    for (const char * retired : {"mm3", "ling", "qwen38"}) {
        bool absent = false;
        try {
            (void)reg.manifest(retired);
        } catch (...) {
            absent = true;
        }
        require(absent, std::string("H1: retired stub absent from production built-in registry: ") + retired);
    }

    const auto inv = maya::exec::run_builtin_module_inventory();
    require(inv.ok && inv.mode == "builtin_inventory" && inv.modules.size() == 6u,
            "H1: built-in inventory passes all 6 production modules");

    // 2. Positive REAL-SHAPE production identity + Manifest::matches + Registry::select +
    //    complete inspect_model tensor-map binding fixtures for ALL 6 models (both Modular & Monolith)!
    auto write_positive_qwen4 = [&](const fs::path & dst, bool add_extra_unused = false, int bool_kv_mode = 0) {
        MiniGguf g;
        constexpr uint32_t E = 64, HC = 2, HC_DIM = E * HC, HC_LR = 8;
        constexpr uint32_t H = 2, KVH = 1, HD = 32, NROT = 16, NE = 4, V = 32;
        constexpr uint32_t FF = 32, SHFF = 32, SC = 4, SS = 16, SDT = 2, SGRP = 1;
        constexpr uint32_t SINNER = SS * SDT, KDIM = SS * SGRP, CDIM = 2 * KDIM + SINNER;
        constexpr uint32_t IH = 2, ID = 16, ITOP = 8;
        g.add_str("general.architecture", "qwen4exp");
        g.add_str("tokenizer.ggml.pre", "qwen4");
        g.add_str("tokenizer.chat_template", "<|im_start|>tool\n<think></think>");
        g.add_u32("qwen4exp.vocab_size", V);
        g.add_u32("qwen4exp.block_count", 2);
        g.add_u32("qwen4exp.context_length", 256);
        g.add_u32("qwen4exp.embedding_length", E);
        g.add_f32_kv("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
        g.add_u32("qwen4exp.attention.head_count", H);
        if (bool_kv_mode == 1) {
            g.add_bool("qwen4exp.attention.head_count_kv", true);
        } else if (bool_kv_mode == 2) {
            g.add_bool_arr("qwen4exp.attention.head_count_kv", {1u, 1u});
        } else {
            g.add_u32("qwen4exp.attention.head_count_kv", KVH);
        }
        g.add_u32("qwen4exp.attention.key_length", HD);
        g.add_u32("qwen4exp.attention.value_length", HD);
        g.add_u32("qwen4exp.expert_count", NE);
        g.add_u32("qwen4exp.expert_used_count", 2);
        g.add_u32("qwen4exp.expert_feed_forward_length", FF);
        g.add_u32("qwen4exp.expert_shared_feed_forward_length", SHFF);
        g.add_u32("qwen4exp.rope.dimension_count", NROT);
        g.add_u32_arr("qwen4exp.rope.dimension_sections", {4, 2, 2, 0});
        g.add_f32_kv("qwen4exp.rope.freq_base", 1000000.0f);
        g.add_u32("qwen4exp.hyper_connection.count", HC);
        g.add_u32("qwen4exp.hyper_connection.low_rank", HC_LR);
        g.add_u32("qwen4exp.ssm.conv_kernel", SC);
        g.add_u32("qwen4exp.ssm.inner_size", SINNER);
        g.add_u32("qwen4exp.ssm.state_size", SS);
        g.add_u32("qwen4exp.ssm.time_step_rank", SDT);
        g.add_u32("qwen4exp.ssm.group_count", SGRP);
        g.add_u32("qwen4exp.attention.indexer.head_count", IH);
        g.add_u32("qwen4exp.attention.indexer.key_length", ID);
        g.add_u32("qwen4exp.attention.indexer.top_k", ITOP);
        g.add_u32_arr("qwen4exp.attention.compress_ratios", {0, 4});
        g.add_u32_arr("qwen4exp.attention.recurrent_layers", {1, 0});
        std::vector<std::string> toks(V, "t");
        g.add_str_arr("tokenizer.ggml.tokens", toks);

        g.add_f32("token_embd.weight", {E, V});
        g.add_f32("output.weight", {E, V});
        g.add_f32("output_hc_norm.weight", {E, HC});
        g.add_f32("output_hc_down.weight", {HC_DIM, HC_LR});
        g.add_f32("output_hc_up.weight", {HC_LR, HC_DIM});
        const int64_t nq = static_cast<int64_t>(H) * HD;
        const int64_t nkv = static_cast<int64_t>(KVH) * HD;
        for (uint32_t l = 0; l < 2; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            g.add_f32(p + "hc_attn_norm.weight", {E, HC});
            g.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM});
            g.add_f32(p + "hc_attn_down_inject.weight", {HC_DIM, HC_LR + HC});
            g.add_f32(p + "hc_ffn_norm.weight", {E, HC});
            g.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM});
            g.add_f32(p + "hc_ffn_down_inject.weight", {HC_DIM, HC_LR + HC});
            if (l == 0) {
                g.add_f32(p + "attn_qkv_gate.weight", {E, CDIM + SINNER});
                g.add_f32(p + "ssm_conv1d.weight", {SC, CDIM});
                g.add_f32(p + "ssm_dt.bias", {SDT});
                g.add_f32(p + "ssm_a", {SDT});
                g.add_f32(p + "ssm_beta_alpha.weight", {E, 2 * SDT});
                g.add_f32(p + "ssm_norm.weight", {SS});
                g.add_f32(p + "ssm_out.weight", {SINNER, E});
            } else {
                g.add_f32(p + "attn_q.weight", {E, 2 * nq});
                g.add_f32(p + "attn_k.weight", {E, nkv});
                g.add_f32(p + "attn_v.weight", {E, nkv});
                g.add_f32(p + "attn_output.weight", {nq, E});
                g.add_f32(p + "attn_q_norm.weight", {HD});
                g.add_f32(p + "attn_k_norm.weight", {HD});
                g.add_f32(p + "indexer.q_proj.weight", {E, IH * ID});
                g.add_f32(p + "indexer.k_proj.weight", {E, ID});
                g.add_f32(p + "indexer.q_norm.weight", {ID});
                g.add_f32(p + "indexer.k_norm.weight", {ID});
            }
            g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
            g.add_f32(p + "ffn_down_exps.weight", {FF, E, NE});
            g.add_f32(p + "ffn_gate_up_exps.weight", {E, 2 * FF, NE});
            g.add_f32(p + "ffn_gate_inp_shexp.weight", {E});
            g.add_f32(p + "ffn_gate_shexp.weight", {E, SHFF});
            g.add_f32(p + "ffn_up_shexp.weight", {E, SHFF});
            g.add_f32(p + "ffn_down_shexp.weight", {SHFF, E});
        }
        if (add_extra_unused) {
            g.add_f32("extra_unused_probe.weight", {4});
        }
        g.write(dst, /*alias_data=*/true);
    };

    auto write_positive_ik2 = [&](const fs::path & dst, const std::string & pfx, bool folded_48, bool drop_req = false) {
        MiniGguf g;
        constexpr uint32_t E = 2304, H = 24, KVH = 4, HD = 96, NE = 128, FF = 32, V = 32, REL = 16, EXT = 16;
        g.add_str("general.architecture", pfx);
        g.add_u32(pfx + ".block_count", folded_48 ? 48u : 24u);
        g.add_u32(pfx + ".embedding_length", E);
        g.add_u32(pfx + ".attention.head_count", H);
        g.add_u32(pfx + ".attention.head_count_kv", KVH);
        g.add_u32(pfx + ".attention.key_length", HD);
        g.add_u32(pfx + ".expert_count", NE);
        g.add_u32(pfx + ".expert_used_count", 8);
        g.add_u32(pfx + ".feed_forward_length", FF);
        g.add_u32(pfx + ".vocab_size", V);
        g.add_u32(pfx + ".attention.relative_length", REL);
        g.add_u32(pfx + ".attention.relative_extent", EXT);
        g.add_u32(pfx + (folded_48 ? ".n_loops" : ".loop_count"), 3);
        g.add_u32(pfx + ".loop.core_start", 6);
        g.add_u32(pfx + ".loop.core_end", 18);
        g.add_f32("token_embd.weight", {E, V});
        g.add_f32("output_norm.weight", {E});
        for (uint32_t i = 0; i < 24; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            g.add_f32(p + "attn_norm.weight", {E});
            g.add_f32(p + "ffn_norm.weight", {E});
            g.add_q4_0(p + "attn_q.weight", {E, H * HD});
            g.add_q4_0(p + "attn_k.weight", {E, KVH * HD});
            g.add_q4_0(p + "attn_v.weight", {E, KVH * HD});
            g.add_q4_0(p + "attn_output.weight", {H * HD, E});
            g.add_q4_0(p + "attn_gate.weight", {E, H * HD});
            g.add_q4_0(p + "attn_rel.weight", {E, H * REL});
            g.add_f32(p + "attn_rel_bias.weight", {REL, EXT});
            g.add_f32(p + "attn_sink_proj.weight", {E, H});
            g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
            g.add_f32(p + "exp_probs_b.bias", {NE});
            g.add_q4_0(p + "ffn_gate_exps.weight", {E, FF, NE});
            g.add_q4_0(p + "ffn_up_exps.weight", {E, FF, NE});
            if (!(drop_req && i == 0)) {
                g.add_q4_0(p + "ffn_down_exps.weight", {FF, E, NE});
            }
        }
        g.write(dst, /*alias_data=*/true);
    };

    auto write_positive_glm53 = [&](const fs::path & dst, const std::string & pfx, bool with_nextn,
                                    bool bad_nextn_shape = false) {
        MiniGguf g;
        constexpr uint32_t E = 4096, H = 32, NE = 288, FF = 32, FFD = 32, SFF = 32, V = 32;
        constexpr uint32_t KDA_D = 16, DI = H * KDA_D, CK = 4, QR = 32, KVR = 32, MK = 16, MV = 16, ROT = 8;
        constexpr uint32_t IH = 4, ID = 16;
        const uint32_t total_blks = with_nextn ? 46u : 45u;
        g.add_str("general.architecture", pfx);
        g.add_u32(pfx + ".block_count", total_blks);
        if (with_nextn) g.add_u32(pfx + ".nextn_predict_layers", 1);
        g.add_u32(pfx + ".embedding_length", E);
        g.add_u32(pfx + ".attention.head_count", H);
        g.add_u32(pfx + ".expert_count", NE);
        g.add_u32(pfx + ".expert_used_count", 8);
        g.add_u32(pfx + ".feed_forward_length", FFD);
        g.add_u32(pfx + ".expert_feed_forward_length", FF);
        g.add_u32(pfx + ".expert_shared_feed_forward_length", SFF);
        g.add_u32(pfx + ".leading_dense_block_count", 1);
        g.add_u32(pfx + ".vocab_size", V);
        g.add_u32(pfx + ".kda.head_dim", KDA_D);
        g.add_u32(pfx + ".ssm.conv_kernel", CK);
        g.add_u32(pfx + ".attention.q_lora_rank", QR);
        g.add_u32(pfx + ".attention.kv_lora_rank", KVR);
        g.add_u32(pfx + ".attention.key_length_mla", MK);
        g.add_u32(pfx + ".attention.value_length_mla", MV);
        g.add_u32(pfx + ".rope.dimension_count", ROT);
        g.add_u32(pfx + ".attention.indexer.head_count", IH);
        g.add_u32(pfx + ".attention.indexer.key_length", ID);
        g.add_u32(pfx + ".hyper_connection.count", 1);
        std::vector<uint64_t> kv_h(total_blks, 0);
        for (size_t i = 3; i < kv_h.size(); i += 4) kv_h[i] = 1;
        g.add_u32_arr(pfx + ".attention.head_count_kv", kv_h);

        g.add_f32("token_embd.weight", {E, V});
        g.add_f32("output_norm.weight", {E});
        for (uint32_t i = 0; i < 45; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            g.add_f32(p + "attn_norm.weight", {E});
            g.add_f32(p + "ffn_norm.weight", {E});
            if (kv_h[i] == 0) {
                g.add_q4_0(p + "attn_q.weight", {E, DI});
                g.add_q4_0(p + "attn_k.weight", {E, DI});
                g.add_q4_0(p + "attn_v.weight", {E, DI});
                g.add_q4_0(p + "attn_output.weight", {DI, E});
                g.add_f32(p + "ssm_conv1d_q.weight", {CK, DI});
                g.add_f32(p + "ssm_conv1d_k.weight", {CK, DI});
                g.add_f32(p + "ssm_conv1d_v.weight", {CK, DI});
                g.add_f32(p + "ssm_f_a.weight", {E, KDA_D});
                g.add_f32(p + "ssm_f_b.weight", {KDA_D, DI});
                g.add_f32(p + "ssm_beta.weight", {E, H});
                g.add_f32(p + "ssm_a", {H});
                g.add_f32(p + "ssm_dt.bias", {DI});
                g.add_f32(p + "ssm_g_a.weight", {E, KDA_D});
                g.add_f32(p + "ssm_g_b.weight", {KDA_D, DI});
                g.add_f32(p + "ssm_norm.weight", {KDA_D});
            } else {
                g.add_f32(p + "attn_q_a.weight", {E, QR});
                g.add_f32(p + "attn_q_a_norm.weight", {QR});
                g.add_f32(p + "attn_q_b.weight", {QR, H * (MK + ROT)});
                g.add_f32(p + "attn_kv_a_mqa.weight", {E, KVR + ROT});
                g.add_f32(p + "attn_kv_a_norm.weight", {KVR});
                g.add_f32(p + "attn_k_b.weight", {MK, KVR, H});
                g.add_f32(p + "attn_v_b.weight", {KVR, MV, H});
                g.add_q4_0(p + "attn_output.weight", {H * MV, E});
                g.add_f32(p + "indexer.k_norm.weight", {ID});
                g.add_f32(p + "indexer.proj.weight", {E, IH});
                g.add_f32(p + "indexer.attn_k.weight", {E, ID});
                g.add_f32(p + "indexer.attn_q_b.weight", {QR, IH * ID});
            }
            if (i == 0) {
                g.add_q4_0(p + "ffn_gate.weight", {E, FFD});
                g.add_q4_0(p + "ffn_up.weight", {E, FFD});
                g.add_q4_0(p + "ffn_down.weight", {FFD, E});
            } else {
                g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                g.add_q4_0(p + "ffn_gate_exps.weight", {E, FF, NE});
                g.add_q4_0(p + "ffn_up_exps.weight", {E, FF, NE});
                g.add_q4_0(p + "ffn_down_exps.weight", {FF, E, NE});
                g.add_q4_0(p + "ffn_gate_shexp.weight", {E, SFF});
                g.add_q4_0(p + "ffn_up_shexp.weight", {E, SFF});
                g.add_q4_0(p + "ffn_down_shexp.weight", {SFF, E});
            }
        }
        if (with_nextn) {
            if (bad_nextn_shape) {
                g.add_f32("blk.45.nextn.eh_proj.weight", {4096, 4});
            } else {
                g.add_q4_0("blk.45.nextn.eh_proj.weight", {2 * E, E});
            }
            g.add_f32("blk.45.nextn.enorm.weight", {E});
            g.add_f32("blk.45.nextn.hnorm.weight", {E});
            g.add_f32("blk.45.nextn.shared_head_norm.weight", {E});
        }
        g.write(dst, /*alias_data=*/true);
    };

    auto write_positive_nemochonk = [&](const fs::path & dst) {
        MiniGguf g;
        constexpr uint32_t E = 64, H = 4, KVH = 1, HD = 16, NE = 4, EFF = 32, EL = 32, V = 32;
        g.add_str("general.architecture", "nemochonk");
        g.add_u32("nemochonk.block_count", 2);
        g.add_u32("nemochonk.embedding_length", E);
        g.add_u32("nemochonk.attention.head_count", H);
        g.add_u32("nemochonk.attention.head_count_kv", KVH);
        g.add_u32("nemochonk.attention.key_length", HD);
        g.add_u32("nemochonk.expert_count", NE);
        g.add_u32("nemochonk.expert_used_count", 2);
        g.add_u32("nemochonk.expert_feed_forward_length", EFF);
        g.add_u32("nemochonk.moe.expert_latent_dim", EL);
        g.add_u32("nemochonk.expert_shared_count", 1);
        g.add_u32("nemochonk.wide_residual.num_residuals", 1);
        g.add_u32("nemochonk.vocab_size", V);
        g.add_str("nemochonk.hybrid_layer_pattern", "*E");
        g.add_f32("tok_embeddings.weight", {E, V});
        g.add_f32("norm.weight", {E});
        g.add_f32("output.weight", {E, V});
        {
            const std::string p0 = "layers.0.";
            g.add_f32(p0 + "attention_norm.weight", {E});
            g.add_f32(p0 + "attention.wq.weight", {E, H * HD});
            g.add_f32(p0 + "attention.wk.weight", {E, KVH * HD});
            g.add_f32(p0 + "attention.wv.weight", {E, KVH * HD});
            g.add_f32(p0 + "attention.wo.weight", {H * HD, E});
            g.add_f32(p0 + "ffn_norm.weight", {E});
            g.add_f32(p0 + "gate.weight", {E, NE});
            g.add_f32(p0 + "routed_expert_down_proj.weight", {E, EL});
            g.add_f32(p0 + "routed_expert_norm.weight", {EL});
            g.add_f32(p0 + "routed_expert_up_proj.weight", {EL, E});
            g.add_f32(p0 + "experts.w1.weight", {EL, EFF, NE});
            g.add_f32(p0 + "experts.w2.weight", {EFF, EL, NE});
            g.add_f32(p0 + "shared_experts.w1.weight", {E, EFF});
            g.add_f32(p0 + "shared_experts.w2.weight", {EFF, E});
        }
        g.write(dst, /*alias_data=*/true);
    };

    auto write_positive_ds4 = [&](const fs::path & dst) {
        MiniGguf g;
        constexpr uint32_t E = 64, H = 4, NE = 4, FF = 32, QR = 32, KVR = 32, ROT = 8, V = 32;
        g.add_str("general.architecture", "deepseek41");
        g.add_u32("deepseek41.block_count", 2);
        g.add_u32("deepseek41.embedding_length", E);
        g.add_u32("deepseek41.attention.head_count", H);
        g.add_u32("deepseek41.attention.head_count_kv", 1);
        g.add_u32("deepseek41.attention.key_length", KVR);
        g.add_u32("deepseek41.attention.q_lora_rank", QR);
        g.add_u32("deepseek41.attention.qk_head_dim", KVR);
        g.add_u32("deepseek41.rope.dimension_count", ROT);
        g.add_u32("deepseek41.expert_count", NE);
        g.add_u32("deepseek41.expert_used_count", 2);
        g.add_u32("deepseek41.expert_feed_forward_length", FF);
        g.add_u32("deepseek41.hyper_connection.count", 0);
        g.add_u32("deepseek41.vocab_size", V);
        g.add_f32("token_embd.weight", {E, V});
        g.add_f32("output_norm.weight", {E});
        g.add_f32("output.weight", {E, V});
        for (uint32_t i = 0; i < 2; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            g.add_f32(p + "attn_norm.weight", {E});
            g.add_f32(p + "ffn_norm.weight", {E});
            g.add_f32(p + "attn_q_a.weight", {E, QR});
            g.add_f32(p + "attn_q_a_norm.weight", {QR});
            g.add_f32(p + "attn_q_b.weight", {QR, H * KVR});
            g.add_f32(p + "attn_kv_a_mqa.weight", {E, KVR});
            g.add_f32(p + "attn_kv_a_norm.weight", {KVR});
            g.add_f32(p + "attn_output.weight", {H * KVR, E});
            g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
            g.add_f32(p + "exp_probs_b.bias", {NE});
            g.add_f32(p + "ffn_gate_exps.weight", {E, FF, NE});
            g.add_f32(p + "ffn_up_exps.weight", {E, FF, NE});
            g.add_f32(p + "ffn_down_exps.weight", {FF, E, NE});
            g.add_f32(p + "ffn_gate_shexp.weight", {E, FF});
            g.add_f32(p + "ffn_up_shexp.weight", {E, FF});
            g.add_f32(p + "ffn_down_shexp.weight", {FF, E});
        }
        g.write(dst, /*alias_data=*/true);
    };

    auto write_positive_hy4 = [&](const fs::path & dst) {
        MiniGguf g;
        constexpr uint32_t E = 64, H = 2, NE = 4, FF = 32, QR = 16, KL = 16, KM = 16, VM = 16, ROT = 8, V = 32;
        g.add_str("general.architecture", "hy_v4_flash");
        g.add_u32("hy_v4_flash.block_count", 2);
        g.add_u32("hy_v4_flash.embedding_length", E);
        g.add_u32("hy_v4_flash.feed_forward_length", FF);
        g.add_u32("hy_v4_flash.expert_count", NE);
        g.add_u32("hy_v4_flash.expert_used_count", 2);
        g.add_u32("hy_v4_flash.expert_feed_forward_length", FF);
        g.add_u32("hy_v4_flash.expert_latent_length", E);
        g.add_u32("hy_v4_flash.leading_dense_block_count", 2);
        g.add_u32("hy_v4_flash.attention.head_count", H);
        g.add_u32("hy_v4_flash.attention.head_count_kv", 1);
        g.add_u32("hy_v4_flash.attention.q_lora_rank", QR);
        g.add_u32("hy_v4_flash.attention.kv_lora_rank", KL);
        g.add_u32("hy_v4_flash.attention.key_length_mla", KM);
        g.add_u32("hy_v4_flash.attention.value_length_mla", VM);
        g.add_u32("hy_v4_flash.rope.dimension_count", ROT);
        g.add_u32("hy_v4_flash.hyper_connection.count", 1);
        g.add_u32("hy_v4_flash.vocab_size", V);
        g.add_f32("token_embd.weight", {E, V});
        g.add_f32("output.weight", {E, V});
        g.add_f32("output_norm.weight", {E});
        g.add_f32("output_hc_fn.weight", {E, 1});
        g.add_f32("output_hc_base.weight", {1});
        g.add_f32("output_hc_scale.weight", {1});
        for (uint32_t i = 0; i < 2; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            g.add_f32(p + "hc_attn_fn.weight", {E, 2});
            g.add_f32(p + "hc_attn_base.weight", {2});
            g.add_f32(p + "hc_attn_scale.weight", {2});
            g.add_f32(p + "hc_ffn_fn.weight", {E, 2});
            g.add_f32(p + "hc_ffn_base.weight", {2});
            g.add_f32(p + "hc_ffn_scale.weight", {2});
            g.add_f32(p + "attn_norm.weight", {E});
            g.add_f32(p + "post_attention_norm.weight", {E});
            g.add_f32(p + "ffn_norm.weight", {E});
            g.add_f32(p + "post_ffw_norm.weight", {E});
            g.add_f32(p + "attn_q_a.weight", {E, QR});
            g.add_f32(p + "attn_q_a_norm.weight", {QR});
            g.add_f32(p + "attn_q_b.weight", {QR, H * KM});
            g.add_f32(p + "attn_kv_a_mqa.weight", {E, KL + ROT});
            g.add_f32(p + "attn_kv_a_norm.weight", {KL});
            g.add_f32(p + "attn_k_b.weight", {KM - ROT, KL, H});
            g.add_f32(p + "attn_v_b.weight", {KL, VM, H});
            g.add_f32(p + "attn_gate.weight", {E, H * VM});
            g.add_f32(p + "attn_output.weight", {H * VM, E});
            g.add_f32(p + "ffn_gate.weight", {E, FF});
            g.add_f32(p + "ffn_up.weight", {E, FF});
            g.add_f32(p + "ffn_down.weight", {FF, E});
        }
        g.write(dst, /*alias_data=*/true);
    };

    // 2a. Qwen4MoE full positive inspect_model + measured bound tensor counts (P0-02)!
    {
        const fs::path p = td.path / "qwen4moe_full.gguf";
        write_positive_qwen4(p, /*add_extra_unused=*/false);
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(ir.module.matched && ir.module.id == "qwen4moe" && ir.module.in_scope && ir.tensor_map.ok &&
                ir.tensor_map.bound_unique_tensors > 0 && ir.tensor_map.bound_unique_tensors == ir.tensor_map.total_tensors &&
                ir.tensor_map.bound_slots >= ir.tensor_map.bound_unique_tensors &&
                ir.tensor_map.unmapped_tensors == 0u && ir.verification_mode == "local-unapproved",
                "H1/P0-02/P1-01: positive qwen4moe inspect measures real bound tensor names and preserves local-unapproved: " +
                    ir.module.error + " | " + ir.tensor_map.error);
        const fs::path p_extra = td.path / "qwen4moe_extra_unused.gguf";
        write_positive_qwen4(p_extra, /*add_extra_unused=*/true);
        const auto ir_ex = maya::exec::inspect_model(path_u8(p_extra));
        require(!ir_ex.module.matched && !ir_ex.tensor_map.ok,
                "H1/P0-02: qwen4moe inspect rejects unmapped extra tensor cleanly (module:null)");
        // Exercise Manifest::matches directly (P0-01)!
        const auto & mf = reg.manifest("qwen4moe");
        maya_file_view fv_ok{sizeof(fv_ok), "gguf", "qwen4exp", nullptr, nullptr};
        maya_file_view fv_fitq{sizeof(fv_fitq), "fitq", "qwen4_moe", nullptr, nullptr};
        maya_file_view fv_bad{sizeof(fv_bad), "gguf", "qwen4_moe", nullptr, nullptr};
        require(mf.matches(fv_ok) && mf.matches(fv_fitq) && !mf.matches(fv_bad),
                "H1/P0-01: Manifest::matches enforces format-specific GGUF vs FITQ names");
    }

    // 2b. Inkling 2 Mini across BOTH catalogue GGUF architectures (inkling2_loop, inkling2) +
    //     full inspect_model + Registry::select + rejection of non-catalogue arch "ik2" (P0-01/P0-03)!
    for (int mode = 0; mode < 2; ++mode) {
        const std::string pfx = (mode == 0) ? "inkling2_loop" : "inkling2";
        const fs::path p = td.path / ("ik2_mini_full_m" + std::to_string(mode) + ".gguf");
        write_positive_ik2(p, pfx, mode == 1);
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(ir.module.matched && ir.module.id == "ik2" && ir.module.variant == "mini" &&
                ir.module.in_scope && ir.tensor_map.ok && ir.tensor_map.bound_unique_tensors > 0 &&
                ir.tensor_map.unmapped_tensors == 0u,
                "H1/P0-01/P0-03: full real-shape ik2 Mini inspect + bind passes for " + pfx + ": " +
                    ir.module.error + " | " + ir.tensor_map.error);
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
        require(ir.module.loaded_path.find("maya-model-ik2") != std::string::npos &&
                ir.module.loaded_path.rfind("builtin:", 0) != 0,
                "H1/P0-01: modular inspect loads real staged ik2 module library");
#else
        require(ir.module.loaded_path == "builtin:ik2",
                "H1/P0-01: monolith inspect loads compiled-in ik2 module without consulting stage");
#endif
    }
    // Non-catalogue GGUF arch "ik2" MUST BE REJECTED (P0-01)!
    {
        const fs::path p = td.path / "ik2_bad_arch_name.gguf";
        write_positive_ik2(p, "ik2", false);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        require(!maya::exec::verify_production_model_identity(*gf).ok,
                "H1/P0-01: non-catalogue GGUF architecture 'ik2' is rejected");
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(!ir.module.matched && !ir.tensor_map.ok,
                "H1/P0-01: inspect_model rejects non-catalogue architecture 'ik2'");
    }
    // Identity-positive BIND FAILURE -> module:null and tensor_map.ok=false (P0-02)!
    {
        const fs::path p = td.path / "ik2_identity_ok_bind_fail.gguf";
        write_positive_ik2(p, "inkling2_loop", false, /*drop_req=*/true);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        require(maya::exec::verify_production_model_identity(*gf, "ik2").ok,
                "H1/P0-02: fixture passes identity check before bind failure");
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(!ir.module.matched && !ir.module.in_scope && !ir.tensor_map.ok &&
                maya::exec::inspect_to_json(ir).find("\"module\": null") != std::string::npos,
                "H1/P0-02: identity-positive bind failure emits module:null and tensor_map.ok=false");
    }

    // 2c. NemoChonk full positive inspect_model!
    {
        const fs::path p = td.path / "nemochonk_full.gguf";
        write_positive_nemochonk(p);
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(ir.module.matched && ir.module.id == "nemochonk" && ir.module.variant == "nano" &&
                ir.module.in_scope && ir.tensor_map.ok && ir.tensor_map.bound_unique_tensors > 0,
                "H1/P0-01/P0-02: full real-shape nemochonk inspect + bind passes: " +
                    ir.module.error + " | " + ir.tensor_map.error);
    }

    // 2d. GLM-5.3-Flash full positive inspect_model (45L glm5-next AND 46L+NextN [8192,4096] glm5next)!
    for (int mode = 0; mode < 2; ++mode) {
        const std::string pfx = (mode == 0) ? "glm5-next" : "glm5next";
        const fs::path p = td.path / (mode == 0 ? "glm53_flash_full.gguf" : "glm53_flash_nextn_full.gguf");
        write_positive_glm53(p, pfx, mode == 1);
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(ir.module.matched && ir.module.id == "glm53" && ir.module.variant == "flash" &&
                ir.module.in_scope && ir.tensor_map.ok && ir.tensor_map.bound_unique_tensors > 0,
                std::string(mode == 0 ? "H1/P0-01/P0-03: full real-shape glm5-next Flash (45L) inspect + bind passes: "
                                      : "H1/P0-01/P0-03: full real-shape glm5next Flash+NextN (46L, [8192,4096]) inspect + bind passes: ") +
                    ir.module.error + " | " + ir.tensor_map.error);
    }

    // 2e. DS4 & 2f. Hy4 full positive inspect_model!
    {
        const fs::path p_ds4 = td.path / "ds4_full.gguf";
        write_positive_ds4(p_ds4);
        const auto ir = maya::exec::inspect_model(path_u8(p_ds4));
        require(ir.module.matched && ir.module.id == "ds4" && ir.module.variant == "v4.1-flash" &&
                ir.module.in_scope && ir.tensor_map.ok && ir.tensor_map.bound_unique_tensors > 0,
                "H1/P0-01/P0-02: full real-shape ds4 inspect + bind passes: " +
                    ir.module.error + " | " + ir.tensor_map.error);
    }
    {
        const fs::path p_hy4 = td.path / "hy4_full.gguf";
        write_positive_hy4(p_hy4);
        const auto ir = maya::exec::inspect_model(path_u8(p_hy4));
        require(ir.module.matched && ir.module.id == "hy4" && ir.module.variant == "v4-flash" &&
                ir.module.in_scope && ir.tensor_map.ok && ir.tensor_map.bound_unique_tensors > 0,
                "H1/P0-01/P0-02: full real-shape hy4 inspect + bind passes: " +
                    ir.module.error + " | " + ir.tensor_map.error);
    }
    // 2f-bis. EXL3 format reporting (P0-01): never hardcode "gguf" for EXL3 checkpoints!
    {
        const fs::path exl3_dir = td.path / "ds4_exl3_dir";
        fs::create_directories(exl3_dir);
        {
            std::ofstream cf(exl3_dir / "config.json", std::ios::binary | std::ios::trunc);
            cf << R"({"model_type":"deepseek_v41","num_hidden_layers":0,"hidden_size":16,"vocab_size":8,"quantization_config":{"quant_method":"exl3"}})";
        }
        // Build minimal valid safetensors with embed.weight [8,16], norm.weight [16], head.weight [8,16] (F32).
        const std::string hdr =
            R"({"embed.weight":{"dtype":"F32","shape":[8,16],"data_offsets":[0,512]},"norm.weight":{"dtype":"F32","shape":[16],"data_offsets":[512,576]},"head.weight":{"dtype":"F32","shape":[8,16],"data_offsets":[576,1088]}})";
        std::ofstream sf(exl3_dir / "model.safetensors", std::ios::binary | std::ios::trunc);
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        sf.write(reinterpret_cast<const char *>(&hlen), 8);
        sf.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        std::vector<char> payload(1088, 0);
        sf.write(payload.data(), static_cast<std::streamsize>(payload.size()));
        sf.close();

        auto gf = q4::gguf_model_file::open({path_u8(exl3_dir)});
        require(gf->is_exl3(), "H1/P0-01: minimal EXL3 directory opens as is_exl3()");
        auto src = maya::loader::gguf_source::from_opened(std::move(gf));
        require(src && src->view().format && std::string(src->view().format) == "exl3",
                "H1/P0-01: gguf_source::from_opened reports format='exl3' (not hardcoded 'gguf')");
        const auto ir = maya::exec::inspect_model(path_u8(exl3_dir));
        require(ir.format == "exl3" && ir.verification_mode == "local-unapproved",
                "H1/P0-01/P1-01: inspect_model reports format='exl3' and preserves local-unapproved for EXL3 checkpoint directory");
    }

    // 2g. P0-03 adversarial: boolean-as-uint, Mini 1-marker-only & 1D gate, Flash [4096,4] NextN,
    //     missing Flash KV pattern, over-length Flash KV array, arbitrary glm-dsa.* key in variant_validate.h!
    {
        // Boolean-as-uint rejected by BOTH inspect.cpp AND variant_validate.h!
        MiniGguf gb;
        gb.add_str("general.architecture", "qwen4exp");
        gb.add_bool("qwen4exp.block_count", true);
        gb.add_u32("qwen4exp.embedding_length", 64);
        gb.add_u32("qwen4exp.attention.head_count", 2);
        gb.add_u32("qwen4exp.expert_count", 4);
        gb.add_str("tokenizer.ggml.pre", "qwen4");
        gb.add_f32("token_embd.weight", {64, 4});
        const fs::path pb = td.path / "bool_as_uint.gguf";
        gb.write(pb);
        auto gfb = q4::gguf_model_file::open({path_u8(pb)});
        require(!maya::exec::verify_production_model_identity(*gfb).ok,
                "H1/P0-03: boolean metadata key rejected as unsigned integer in inspect.cpp");
        auto srcb = maya::loader::gguf_source::open(path_u8(pb));
        uint64_t out_u = 0;
        require(srcb->view().meta_u64(srcb->view().context, "qwen4exp.block_count", &out_u) < 0,
                "H1/P0-03: gguf_source meta_u64 refuses GGUF boolean");
    }
    {
        // Mini with only 1 marker per layer (missing ffn_norm/attn_q/ffn_gate_inp) -> REJECTED!
        MiniGguf g1;
        g1.add_str("general.architecture", "inkling2_loop");
        g1.add_u32("inkling2_loop.block_count", 24);
        g1.add_u32("inkling2_loop.embedding_length", 2304);
        g1.add_u32("inkling2_loop.attention.head_count", 24);
        g1.add_u32("inkling2_loop.expert_count", 128);
        g1.add_u32("inkling2_loop.loop_count", 3);
        g1.add_u32("inkling2_loop.loop.core_start", 6);
        g1.add_u32("inkling2_loop.loop.core_end", 18);
        g1.add_f32("token_embd.weight", {2304, 32});
        g1.add_f32("output_norm.weight", {2304});
        for (uint32_t i = 0; i < 24; ++i) g1.add_f32("blk." + std::to_string(i) + ".attn_norm.weight", {2304});
        g1.add_f32("blk.0.ffn_gate_inp.weight", {2304});  // 1D instead of 2D [2304, 128]!
        const fs::path p1 = td.path / "ik2_1marker_1dgate.gguf";
        g1.write(p1, true);
        auto gf1 = q4::gguf_model_file::open({path_u8(p1)});
        require(!maya::exec::verify_production_model_identity(*gf1, "ik2").ok,
                "H1/P0-03: Mini rejects 1-marker-only layers and 1D ffn_gate_inp");
    }
    {
        // Flash with [4096, 4] eh_proj instead of [8192, 4096] -> REJECTED at both identity & constructor!
        const fs::path pbad = td.path / "glm53_bad_nextn_shape.gguf";
        write_positive_glm53(pbad, "glm5next", true, /*bad_nextn_shape=*/true);
        auto gf = q4::gguf_model_file::open({path_u8(pbad)});
        require(!maya::exec::verify_production_model_identity(*gf, "glm53").ok,
                "H1/P0-03: Flash rejects [4096,4] blk.45.nextn.eh_proj.weight (requires [8192,4096])");
        auto src = maya::loader::gguf_source::open(path_u8(pbad));
        auto files = maya::loader::make_model_files(*src);
        bool refused = false;
        try { (void)maya::loader::create(reg.open("glm53"), nullptr, &files->files); } catch (...) { refused = true; }
        require(refused, "H1/P0-03: production glm53 constructor rejects [4096,4] nextn.eh_proj.weight");
    }
    {
        // Flash with MISSING head_count_kv (no synthetic fallback!) and OVER-LENGTH head_count_kv -> REJECTED!
        for (int bad_kv = 0; bad_kv < 2; ++bad_kv) {
            MiniGguf g;
            g.add_str("general.architecture", "glm5-next");
            g.add_u32("glm5-next.block_count", 45);
            g.add_u32("glm5-next.embedding_length", 4096);
            g.add_u32("glm5-next.attention.head_count", 32);
            g.add_u32("glm5-next.expert_count", 288);
            if (bad_kv == 1) {
                std::vector<uint64_t> too_long(50, 0);
                g.add_u32_arr("glm5-next.attention.head_count_kv", too_long);
            }
            g.add_f32("token_embd.weight", {4096, 32});
            g.add_f32("output_norm.weight", {4096});
            const fs::path p = td.path / ("glm53_bad_kv_" + std::to_string(bad_kv) + ".gguf");
            g.write(p, true);
            auto gf = q4::gguf_model_file::open({path_u8(p)});
            require(!maya::exec::verify_production_model_identity(*gf, "glm53").ok,
                    bad_kv == 0 ? "H1/P0-03: Flash rejects missing attention.head_count_kv (no synthetic pattern)"
                                : "H1/P0-03: Flash rejects over-length attention.head_count_kv");
            auto src = maya::loader::gguf_source::open(path_u8(p));
            auto files = maya::loader::make_model_files(*src);
            bool refused = false;
            try { (void)maya::loader::create(reg.open("glm53"), nullptr, &files->files); } catch (...) { refused = true; }
            require(refused, "H1/P0-03: production glm53 constructor rejects missing/over-length KV pattern");
        }
    }
    {
        // Arbitrary glm-dsa.custom_weird_key caught directly by unified validate_glm53_flash_view (via has_key_prefix)!
        const fs::path p = td.path / "glm53_arbitrary_dsa_key.gguf";
        write_positive_glm53(p, "glm5-next", false);
        // Write a tiny file with arbitrary glm-dsa.unlisted_field key:
        MiniGguf gd;
        gd.add_str("general.architecture", "glm5-next");
        gd.add_u32("glm5-next.block_count", 45);
        gd.add_u32("glm5-next.embedding_length", 4096);
        gd.add_u32("glm5-next.attention.head_count", 32);
        gd.add_u32("glm5-next.expert_count", 288);
        gd.add_str("glm-dsa.unlisted_custom_field", "poison");
        std::vector<uint64_t> kv_h(45, 0);
        for (size_t i = 3; i < kv_h.size(); i += 4) kv_h[i] = 1;
        gd.add_u32_arr("glm5-next.attention.head_count_kv", kv_h);
        gd.add_f32("token_embd.weight", {4096, 32});
        gd.add_f32("output_norm.weight", {4096});
        const fs::path pd = td.path / "glm53_unlisted_dsa.gguf";
        gd.write(pd, true);
        auto srcd = maya::loader::gguf_source::open(path_u8(pd));
        const auto vr = maya::variant::validate_glm53_flash_view(srcd->view());
        require(!vr.ok && vr.retired,
                "H1/P0-03: unified validate_glm53_flash_view rejects arbitrary unlisted glm-dsa.* key via has_key_prefix");
    }

    // 2g-bis. P0-03 R4 hardening:
    //  (1) Boolean arrays rejected by meta_int_array & Mini validator (never conflated into integer arrays!)
    //  (2) Inkling 2 Mini folded head_count / head_count_kv length 25..47 rejected; attn_k/attn_q.trellis shape mismatches rejected!
    //  (3) GLM-5.3-Flash ssm_a-only KDA (without ssm_conv1d_*), wrong ssm_beta 2nd dim, wrong attn_kv_a_mqa 2nd dim rejected!
    //  (4) Qwen4 rogue maya.meta_prefix / mismatched maya.layer_is_recurrent cannot diverge inspect summary!
    {
        // (1) Boolean array rejected by meta_int_array!
        MiniGguf gba;
        gba.add_str("general.architecture", "inkling2_loop");
        gba.add_u32("inkling2_loop.block_count", 24);
        gba.add_u32("inkling2_loop.embedding_length", 2304);
        gba.add_bool_arr("inkling2_loop.attention.head_count", std::vector<uint8_t>(24, 1));
        gba.add_u32("inkling2_loop.expert_count", 128);
        gba.add_u32("inkling2_loop.loop_count", 3);
        gba.add_u32("inkling2_loop.loop.core_start", 6);
        gba.add_u32("inkling2_loop.loop.core_end", 18);
        gba.add_f32("token_embd.weight", {2304, 32});
        gba.add_f32("output_norm.weight", {2304});
        const fs::path pba = td.path / "bool_arr_int_reject.gguf";
        gba.write(pba, true);
        auto srcba = maya::loader::gguf_source::open(path_u8(pba));
        uint64_t tmp_u = 0;
        uint32_t cnt_u = 0;
        require(srcba->view().meta_int_array(srcba->view().context, "inkling2_loop.attention.head_count", &tmp_u, 1, &cnt_u) < 0,
                "H1/P0-03: meta_int_array refuses GGUF boolean array");
        uint8_t tmp_b = 0;
        uint32_t cnt_b = 0;
        require(srcba->view().meta_bool_array(srcba->view().context, "inkling2_loop.attention.head_count", &tmp_b, 1, &cnt_b) == 1 &&
                cnt_b == 24u && tmp_b == 1u,
                "H1/P0-03: meta_bool_array reads GGUF boolean array cleanly");
        require(!maya::variant::validate_ik2_mini_view(srcba->view()).ok,
                "H1/P0-03: Mini validator rejects boolean array supplied as attention.head_count");

        // (2) Inkling 2 Mini folded head_count length 25 (between 24 and 48) + head_count_kv length 25 + bad attn_k shape!
        auto write_ik2_mutated = [&](const fs::path & dst, int mut) {
            MiniGguf g;
            constexpr uint32_t E = 2304, H = 24, KVH = 4, HD = 96, NE = 128, FF = 32, V = 32, REL = 16, EXT = 16;
            g.add_str("general.architecture", "inkling2");
            g.add_u32("inkling2.block_count", 48);
            g.add_u32("inkling2.embedding_length", E);
            if (mut == 0) {
                g.add_u32_arr("inkling2.attention.head_count", std::vector<uint64_t>(25, H));  // 25 is neither 24 nor 48!
            } else {
                g.add_u32("inkling2.attention.head_count", H);
            }
            if (mut == 1) {
                g.add_u32_arr("inkling2.attention.head_count_kv", std::vector<uint64_t>(25, KVH));  // 25 is neither 24 nor 48!
            } else {
                g.add_u32("inkling2.attention.head_count_kv", KVH);
            }
            g.add_u32("inkling2.attention.key_length", HD);
            g.add_u32("inkling2.expert_count", NE);
            g.add_u32("inkling2.expert_used_count", 8);
            g.add_u32("inkling2.feed_forward_length", FF);
            g.add_u32("inkling2.vocab_size", V);
            g.add_u32("inkling2.attention.relative_length", REL);
            g.add_u32("inkling2.attention.relative_extent", EXT);
            g.add_u32("inkling2.n_loops", 3);
            g.add_u32("inkling2.loop.core_start", 6);
            g.add_u32("inkling2.loop.core_end", 18);
            g.add_f32("token_embd.weight", {E, V});
            g.add_f32("output_norm.weight", {E});
            for (uint32_t i = 0; i < 24; ++i) {
                const std::string p = "blk." + std::to_string(i) + ".";
                g.add_f32(p + "attn_norm.weight", {E});
                g.add_f32(p + "ffn_norm.weight", {E});
                if (mut == 3 && i == 0) {
                    // Bad compressed trellis shape for attn_q (wrong tile dimensions!)
                    g.add_f32(p + "attn_q.trellis", {16, 16, 8});
                } else {
                    g.add_q4_0(p + "attn_q.weight", {E, H * HD});
                }
                g.add_q4_0(p + "attn_k.weight", {E, (mut == 2 && i == 0) ? 16u : (KVH * HD)});
                g.add_q4_0(p + "attn_v.weight", {E, KVH * HD});
                g.add_q4_0(p + "attn_output.weight", {H * HD, E});
                g.add_q4_0(p + "attn_gate.weight", {E, H * HD});
                g.add_q4_0(p + "attn_rel.weight", {E, H * REL});
                g.add_f32(p + "attn_rel_bias.weight", {REL, EXT});
                g.add_f32(p + "attn_sink_proj.weight", {E, H});
                g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                g.add_f32(p + "exp_probs_b.bias", {NE});
                g.add_q4_0(p + "ffn_gate_exps.weight", {E, FF, NE});
                g.add_q4_0(p + "ffn_up_exps.weight", {E, FF, NE});
                g.add_q4_0(p + "ffn_down_exps.weight", {FF, E, NE});
            }
            g.write(dst, /*alias_data=*/true);
        };
        for (int mut = 0; mut < 4; ++mut) {
            const fs::path pm = td.path / ("ik2_mut_p03_" + std::to_string(mut) + ".gguf");
            write_ik2_mutated(pm, mut);
            auto gf = q4::gguf_model_file::open({path_u8(pm)});
            require(!maya::exec::verify_production_model_identity(*gf, "ik2").ok,
                    "H1/P0-03: Mini identity rejects mutation #" + std::to_string(mut));
            auto src = maya::loader::gguf_source::open(path_u8(pm));
            auto files = maya::loader::make_model_files(*src);
            bool refused = false;
            try { (void)maya::loader::create(reg.open("ik2"), nullptr, &files->files); } catch (...) { refused = true; }
            require(refused, "H1/P0-03: Mini constructor rejects mutation #" + std::to_string(mut));
        }

        // (3) GLM-5.3-Flash: ssm_a-only KDA (no ssm_conv1d), wrong ssm_beta 2nd dim, wrong attn_kv_a_mqa 2nd dim!
        auto write_glm53_mutated = [&](const fs::path & dst, int mut) {
            MiniGguf g;
            constexpr uint32_t E = 4096, H = 32, NE = 288, FF = 32, FFD = 32, SFF = 32, V = 32;
            constexpr uint32_t KDA_D = 16, DI = H * KDA_D, CK = 4, QR = 32, KVR = 32, MK = 16, MV = 16, ROT = 8;
            constexpr uint32_t IH = 4, ID = 16;
            g.add_str("general.architecture", "glm5-next");
            g.add_u32("glm5-next.block_count", 45);
            g.add_u32("glm5-next.embedding_length", E);
            g.add_u32("glm5-next.attention.head_count", H);
            g.add_u32("glm5-next.expert_count", NE);
            g.add_u32("glm5-next.expert_used_count", 8);
            g.add_u32("glm5-next.feed_forward_length", FFD);
            g.add_u32("glm5-next.expert_feed_forward_length", FF);
            g.add_u32("glm5-next.expert_shared_feed_forward_length", SFF);
            g.add_u32("glm5-next.leading_dense_block_count", 1);
            g.add_u32("glm5-next.vocab_size", V);
            g.add_u32("glm5-next.kda.head_dim", KDA_D);
            g.add_u32("glm5-next.ssm.conv_kernel", CK);
            g.add_u32("glm5-next.attention.q_lora_rank", QR);
            g.add_u32("glm5-next.attention.kv_lora_rank", KVR);
            g.add_u32("glm5-next.attention.key_length_mla", MK);
            g.add_u32("glm5-next.attention.value_length_mla", MV);
            g.add_u32("glm5-next.rope.dimension_count", ROT);
            g.add_u32("glm5-next.attention.indexer.head_count", IH);
            g.add_u32("glm5-next.attention.indexer.key_length", ID);
            g.add_u32("glm5-next.hyper_connection.count", 1);
            std::vector<uint64_t> kv_h(45, 0);
            for (size_t i = 3; i < kv_h.size(); i += 4) kv_h[i] = 1;
            g.add_u32_arr("glm5-next.attention.head_count_kv", kv_h);
            g.add_f32("token_embd.weight", {E, V});
            g.add_f32("output_norm.weight", {E});
            for (uint32_t i = 0; i < 45; ++i) {
                const std::string p = "blk." + std::to_string(i) + ".";
                g.add_f32(p + "attn_norm.weight", {E});
                g.add_f32(p + "ffn_norm.weight", {E});
                if (kv_h[i] == 0) {
                    g.add_q4_0(p + "attn_q.weight", {E, DI});
                    g.add_q4_0(p + "attn_k.weight", {E, DI});
                    g.add_q4_0(p + "attn_v.weight", {E, DI});
                    g.add_q4_0(p + "attn_output.weight", {DI, E});
                    if (!(mut == 0 && i == 0)) {
                        g.add_f32(p + "ssm_conv1d_q.weight", {CK, DI});
                        g.add_f32(p + "ssm_conv1d_k.weight", {CK, DI});
                        g.add_f32(p + "ssm_conv1d_v.weight", {CK, DI});
                    }
                    g.add_f32(p + "ssm_f_a.weight", {E, KDA_D});
                    g.add_f32(p + "ssm_f_b.weight", {KDA_D, DI});
                    g.add_f32(p + "ssm_beta.weight", {E, (mut == 1 && i == 0) ? 16u : H});
                    g.add_f32(p + "ssm_a", {H});
                    g.add_f32(p + "ssm_dt.bias", {DI});
                    g.add_f32(p + "ssm_g_a.weight", {E, KDA_D});
                    g.add_f32(p + "ssm_g_b.weight", {KDA_D, DI});
                    g.add_f32(p + "ssm_norm.weight", {KDA_D});
                } else {
                    g.add_f32(p + "attn_q_a.weight", {E, QR});
                    g.add_f32(p + "attn_q_a_norm.weight", {QR});
                    g.add_f32(p + "attn_q_b.weight", {QR, H * (MK + ROT)});
                    g.add_f32(p + "attn_kv_a_mqa.weight", {E, (mut == 2 && i == 3) ? 16u : (KVR + ROT)});
                    g.add_f32(p + "attn_kv_a_norm.weight", {KVR});
                    g.add_f32(p + "attn_k_b.weight", {MK, KVR, H});
                    g.add_f32(p + "attn_v_b.weight", {KVR, MV, H});
                    g.add_q4_0(p + "attn_output.weight", {H * MV, E});
                    g.add_f32(p + "indexer.k_norm.weight", {ID});
                    g.add_f32(p + "indexer.proj.weight", {E, IH});
                    g.add_f32(p + "indexer.attn_k.weight", {E, ID});
                    g.add_f32(p + "indexer.attn_q_b.weight", {QR, IH * ID});
                }
                if (i == 0) {
                    g.add_q4_0(p + "ffn_gate.weight", {E, FFD});
                    g.add_q4_0(p + "ffn_up.weight", {E, FFD});
                    g.add_q4_0(p + "ffn_down.weight", {FFD, E});
                } else {
                    g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                    g.add_q4_0(p + "ffn_gate_exps.weight", {E, FF, NE});
                    g.add_q4_0(p + "ffn_up_exps.weight", {E, FF, NE});
                    g.add_q4_0(p + "ffn_down_exps.weight", {FF, E, NE});
                    g.add_q4_0(p + "ffn_gate_shexp.weight", {E, SFF});
                    g.add_q4_0(p + "ffn_up_shexp.weight", {E, SFF});
                    g.add_q4_0(p + "ffn_down_shexp.weight", {SFF, E});
                }
            }
            g.write(dst, /*alias_data=*/true);
        };
        for (int mut = 0; mut < 3; ++mut) {
            const fs::path pm = td.path / ("glm53_mut_p03_" + std::to_string(mut) + ".gguf");
            write_glm53_mutated(pm, mut);
            auto gf = q4::gguf_model_file::open({path_u8(pm)});
            require(!maya::exec::verify_production_model_identity(*gf, "glm53").ok,
                    "H1/P0-03: Flash identity rejects mutation #" + std::to_string(mut));
            auto src = maya::loader::gguf_source::open(path_u8(pm));
            auto files = maya::loader::make_model_files(*src);
            bool refused = false;
            try { (void)maya::loader::create(reg.open("glm53"), nullptr, &files->files); } catch (...) { refused = true; }
            require(refused, "H1/P0-03: Flash constructor rejects mutation #" + std::to_string(mut));
        }

        // (4) Rogue maya.meta_prefix + mismatched maya.layer_is_recurrent cannot diverge inspect summary or loader!
        {
            MiniGguf gq;
            constexpr uint32_t E = 64, HC = 2, HC_DIM = E * HC, HC_LR = 8;
            constexpr uint32_t H = 2, KVH = 1, HD = 32, NROT = 16, NE = 4, V = 32;
            constexpr uint32_t FF = 32, SHFF = 32, SC = 4, SS = 16, SDT = 2, SGRP = 1;
            constexpr uint32_t SINNER = SS * SDT, KDIM = SS * SGRP, CDIM = 2 * KDIM + SINNER;
            constexpr uint32_t IH = 2, ID = 16, ITOP = 8;
            gq.add_str("general.architecture", "qwen4exp");
            gq.add_str("maya.meta_prefix", "rogue_prefix");
            gq.add_u32("rogue_prefix.block_count", 99);
            gq.add_str("tokenizer.ggml.pre", "qwen4");
            gq.add_u32("qwen4exp.vocab_size", V);
            gq.add_u32("qwen4exp.block_count", 2);
            gq.add_u32("qwen4exp.context_length", 256);
            gq.add_u32("qwen4exp.embedding_length", E);
            gq.add_f32_kv("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            gq.add_u32("qwen4exp.attention.head_count", H);
            gq.add_u32("qwen4exp.attention.head_count_kv", KVH);
            gq.add_u32("qwen4exp.attention.key_length", HD);
            gq.add_u32("qwen4exp.attention.value_length", HD);
            gq.add_u32("qwen4exp.expert_count", NE);
            gq.add_u32("qwen4exp.expert_used_count", 2);
            gq.add_u32("qwen4exp.expert_feed_forward_length", FF);
            gq.add_u32("qwen4exp.expert_shared_feed_forward_length", SHFF);
            gq.add_u32("qwen4exp.rope.dimension_count", NROT);
            gq.add_u32_arr("qwen4exp.rope.dimension_sections", {4, 2, 2, 0});
            gq.add_f32_kv("qwen4exp.rope.freq_base", 1000000.0f);
            gq.add_u32("qwen4exp.hyper_connection.count", HC);
            gq.add_u32("qwen4exp.hyper_connection.low_rank", HC_LR);
            gq.add_u32("qwen4exp.ssm.conv_kernel", SC);
            gq.add_u32("qwen4exp.ssm.inner_size", SINNER);
            gq.add_u32("qwen4exp.ssm.state_size", SS);
            gq.add_u32("qwen4exp.ssm.time_step_rank", SDT);
            gq.add_u32("qwen4exp.ssm.group_count", SGRP);
            gq.add_u32("qwen4exp.attention.indexer.head_count", IH);
            gq.add_u32("qwen4exp.attention.indexer.key_length", ID);
            gq.add_u32("qwen4exp.attention.indexer.top_k", ITOP);
            gq.add_u32_arr("qwen4exp.attention.compress_ratios", {0, 4});
            gq.add_u32_arr("qwen4exp.attention.recurrent_layers", {1, 0});
            gq.add_str_arr("tokenizer.ggml.tokens", std::vector<std::string>(V, "t"));
            gq.add_f32("token_embd.weight", {E, V});
            gq.add_f32("output.weight", {E, V});
            gq.add_f32("output_hc_norm.weight", {E, HC});
            gq.add_f32("output_hc_down.weight", {HC_DIM, HC_LR});
            gq.add_f32("output_hc_up.weight", {HC_LR, HC_DIM});
            const int64_t nq = static_cast<int64_t>(H) * HD;
            const int64_t nkv = static_cast<int64_t>(KVH) * HD;
            for (uint32_t l = 0; l < 2; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                gq.add_f32(p + "hc_attn_norm.weight", {E, HC});
                gq.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM});
                gq.add_f32(p + "hc_attn_down_inject.weight", {HC_DIM, HC_LR + HC});
                gq.add_f32(p + "hc_ffn_norm.weight", {E, HC});
                gq.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM});
                gq.add_f32(p + "hc_ffn_down_inject.weight", {HC_DIM, HC_LR + HC});
                if (l == 0) {
                    gq.add_f32(p + "attn_qkv_gate.weight", {E, CDIM + SINNER});
                    gq.add_f32(p + "ssm_conv1d.weight", {SC, CDIM});
                    gq.add_f32(p + "ssm_dt.bias", {SDT});
                    gq.add_f32(p + "ssm_a", {SDT});
                    gq.add_f32(p + "ssm_beta_alpha.weight", {E, 2 * SDT});
                    gq.add_f32(p + "ssm_norm.weight", {SS});
                    gq.add_f32(p + "ssm_out.weight", {SINNER, E});
                } else {
                    gq.add_f32(p + "attn_q.weight", {E, 2 * nq});
                    gq.add_f32(p + "attn_k.weight", {E, nkv});
                    gq.add_f32(p + "attn_v.weight", {E, nkv});
                    gq.add_f32(p + "attn_output.weight", {nq, E});
                    gq.add_f32(p + "attn_q_norm.weight", {HD});
                    gq.add_f32(p + "attn_k_norm.weight", {HD});
                    gq.add_f32(p + "indexer.q_proj.weight", {E, IH * ID});
                    gq.add_f32(p + "indexer.k_proj.weight", {E, ID});
                    gq.add_f32(p + "indexer.q_norm.weight", {ID});
                    gq.add_f32(p + "indexer.k_norm.weight", {ID});
                }
                gq.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                gq.add_f32(p + "ffn_down_exps.weight", {FF, E, NE});
                gq.add_f32(p + "ffn_gate_up_exps.weight", {E, 2 * FF, NE});
                gq.add_f32(p + "ffn_gate_inp_shexp.weight", {E});
                gq.add_f32(p + "ffn_gate_shexp.weight", {E, SHFF});
                gq.add_f32(p + "ffn_up_shexp.weight", {E, SHFF});
                gq.add_f32(p + "ffn_down_shexp.weight", {SHFF, E});
            }
            const fs::path pq_rogue = td.path / "qwen4_rogue_prefix.gguf";
            gq.write(pq_rogue, true);
            const auto ir_r = maya::exec::inspect_model(path_u8(pq_rogue));
            require(ir_r.module.matched && ir_r.has_n_layer && ir_r.n_layer == 2u,
                    "H1/P0-03: inspect summary derives n_layer=2 from validated prefix (ignores rogue maya.meta_prefix=99)");

            // Mismatched maya.layer_is_recurrent length vs block_count -> rejected by make_model_files!
            gq.add_u32_arr("maya.layer_is_recurrent", {1, 0, 0});
            const fs::path pq_rec = td.path / "qwen4_bad_recurrent_len.gguf";
            gq.write(pq_rec, true);
            auto src_rec = maya::loader::gguf_source::open(path_u8(pq_rec));
            bool rec_threw = false;
            try { (void)maya::loader::make_model_files(*src_rec); } catch (...) { rec_threw = true; }
            require(rec_threw, "H1/P0-03: make_model_files rejects maya.layer_is_recurrent length disagreeing with block_count");
        }
    }

    // 2g-ter. R3-P1-02 + P2-02(a): True legacy ABI declaration + dedicated legacy C callbacks
    //         at the maya_gguf_view boundary across ALL 5 plug-ins!
    //         NO casting of shortened copied current view or reusing current callbacks!
    {
        struct LegacyMayaGgufViewV1 {
            uint32_t struct_size;
            const char * format;
            const char * architecture;
            const void * context;
            int (*meta_u64)(const void * context, const char * key, uint64_t * out);
            int (*meta_f32)(const void * context, const char * key, float * out);
            int (*meta_str)(const void * context, const char * key, const char ** out, uint32_t * len);
            int (*meta_array)(const void * context, const char * key, uint64_t * out, uint32_t cap, uint32_t * count);
            int (*tensor)(const void * context, const char * name, maya_gguf_tensor * out);
        };
        static_assert(sizeof(LegacyMayaGgufViewV1) == MAYA_GGUF_VIEW_V1_REQUIRED_SIZE,
                      "LegacyMayaGgufViewV1 must exactly match MAYA_GGUF_VIEW_V1_REQUIRED_SIZE");

        struct LegacyMayaGgufViewV1PlusPrefix {
            LegacyMayaGgufViewV1 base;
            int (*has_key_prefix)(const void * context, const char * prefix);
        };
        static_assert(sizeof(LegacyMayaGgufViewV1PlusPrefix) == offsetof(maya_gguf_view, meta_bool),
                      "LegacyMayaGgufViewV1PlusPrefix must exactly match offsetof(maya_gguf_view, meta_bool)");

        struct LegacyHostCtx {
            const q4::gguf_model_file * gf = nullptr;
            mutable std::vector<std::string> str_pool;
        };

        auto legacy_meta_u64 = [](const void * ctx, const char * key, uint64_t * out) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !key || !out) return -1;
            const q4::gguf_kv * kv = c->gf->kv(key);
            if (!kv) return 0;
            switch (kv->type) {
            case q4::gv::u8: case q4::gv::u16: case q4::gv::u32: case q4::gv::u64:
            case q4::gv::boolean:  // Legacy v1 host without meta_bool read booleans via meta_u64 (kv->u).
                *out = kv->u;
                return 1;
            case q4::gv::i8: case q4::gv::i16: case q4::gv::i32: case q4::gv::i64:
                if (kv->i < 0) return -1;
                *out = static_cast<uint64_t>(kv->i);
                return 1;
            default:
                return -1;
            }
        };
        auto legacy_meta_f32 = [](const void * ctx, const char * key, float * out) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !key || !out) return -1;
            const q4::gguf_kv * kv = c->gf->kv(key);
            if (!kv) return 0;
            if (kv->type != q4::gv::f32 && kv->type != q4::gv::f64) return -1;
            *out = static_cast<float>(kv->f);
            return 1;
        };
        auto legacy_meta_str = [](const void * ctx, const char * key, const char ** out, uint32_t * len) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !key || !out || !len) return -1;
            const q4::gguf_kv * kv = c->gf->kv(key);
            if (!kv) return 0;
            if (kv->type != q4::gv::str) return -1;
            c->str_pool.push_back(kv->s);
            *out = c->str_pool.back().c_str();
            *len = static_cast<uint32_t>(c->str_pool.back().size());
            return 1;
        };
        auto legacy_meta_array = [](const void * ctx, const char * key, uint64_t * out,
                                    uint32_t cap, uint32_t * count) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !key || !count) return -1;
            const q4::gguf_kv * kv = c->gf->kv(key);
            if (!kv) return 0;
            if (kv->type != q4::gv::arr) return -1;
            if (kv->arr_type == q4::gv::str) {
                *count = static_cast<uint32_t>(kv->strs.size());
                return 1;
            }
            try {
                std::vector<uint64_t> vals;
                if (!c->gf->get_arr(key, vals)) return -1;
                *count = static_cast<uint32_t>(vals.size());
                const size_t take = std::min<size_t>(vals.size(), cap);
                for (size_t i = 0; i < take && out; ++i) out[i] = vals[i];
                return 1;
            } catch (...) {
                return -1;
            }
        };
        auto legacy_tensor = [](const void * ctx, const char * name, maya_gguf_tensor * out) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !name || !out) return -1;
            const q4::gguf_tensor * t = c->gf->tensor(name);
            if (!t) return 0;
            out->struct_size = sizeof(maya_gguf_tensor);
            out->n_dims = t->n_dims;
            for (int i = 0; i < 4; ++i) out->ne[i] = t->ne[i];
            out->type = t->type;
            out->nbytes = t->nbytes;
            out->data = t->data;
            return 1;
        };
        auto legacy_has_prefix = [](const void * ctx, const char * prefix) -> int {
            const auto * c = static_cast<const LegacyHostCtx *>(ctx);
            if (!c || !c->gf || !prefix) return -1;
            std::string lp(prefix);
            for (char & ch : lp) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            for (const auto & kv : c->gf->kvs()) {
                std::string lk = kv.key;
                for (char & ch : lk) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                if (lk.rfind(lp, 0) == 0) return 1;
            }
            return 0;
        };

        const std::vector<std::pair<std::string, fs::path>> plugin_fixtures = {
            {"ik2", td.path / "ik2_mini_full_m0.gguf"},
            {"nemochonk", td.path / "nemochonk_full.gguf"},
            {"glm53", td.path / "glm53_flash_full.gguf"},
            {"ds4", td.path / "ds4_full.gguf"},
            {"hy4", td.path / "hy4_full.gguf"},
        };
        for (const auto & [pid, ppath] : plugin_fixtures) {
            auto src = maya::loader::gguf_source::open(path_u8(ppath));
            auto files = maya::loader::make_model_files(*src);
            auto mod = reg.open(pid);
            LegacyHostCtx lctx{&src->file(), {}};
            const std::string arch_str = src->architecture();

            // (a) True legacy v1 ABI struct + dedicated legacy C callbacks
            LegacyMayaGgufViewV1 v1{};
            v1.struct_size  = static_cast<uint32_t>(sizeof(LegacyMayaGgufViewV1));
            v1.format       = "gguf";
            v1.architecture = arch_str.c_str();
            v1.context      = &lctx;
            v1.meta_u64     = legacy_meta_u64;
            v1.meta_f32     = legacy_meta_f32;
            v1.meta_str     = legacy_meta_str;
            v1.meta_array   = legacy_meta_array;
            v1.tensor       = legacy_tensor;
            maya_model_files f_v1 = files->files;
            f_v1.gguf = reinterpret_cast<const maya_gguf_view *>(&v1);
            bool ok_v1 = false;
            try {
                auto inst = maya::loader::create(mod, nullptr, &f_v1);
                ok_v1 = static_cast<bool>(inst);
            } catch (...) { ok_v1 = false; }
            require(ok_v1, "H1/R3-P1-02/P2-02: " + pid + " accepts true legacy v1 ABI struct + callbacks");

            // (b) True legacy v1+has_key_prefix ABI struct + dedicated legacy callbacks
            LegacyMayaGgufViewV1PlusPrefix v1p{};
            v1p.base = v1;
            v1p.base.struct_size = static_cast<uint32_t>(sizeof(LegacyMayaGgufViewV1PlusPrefix));
            v1p.has_key_prefix = legacy_has_prefix;
            maya_model_files f_part = files->files;
            f_part.gguf = reinterpret_cast<const maya_gguf_view *>(&v1p);
            bool ok_part = false;
            try {
                auto inst = maya::loader::create(mod, nullptr, &f_part);
                ok_part = static_cast<bool>(inst);
            } catch (...) { ok_part = false; }
            require(ok_part, "H1/R3-P1-02/P2-02: " + pid + " accepts true legacy v1+prefix ABI struct + callbacks");

            // (c) Full current view
            bool ok_full = false;
            try {
                auto inst = maya::loader::create(mod, nullptr, &files->files);
                ok_full = static_cast<bool>(inst);
            } catch (...) { ok_full = false; }
            require(ok_full, "H1/R3-P1-02: " + pid + " accepts full current maya_gguf_view");

            // (d) Truncated (< MAYA_GGUF_VIEW_V1_REQUIRED_SIZE) MUST be rejected!
            LegacyMayaGgufViewV1 trunc_v = v1;
            trunc_v.struct_size = static_cast<uint32_t>(MAYA_GGUF_VIEW_V1_REQUIRED_SIZE - 1u);
            maya_model_files f_trunc = files->files;
            f_trunc.gguf = reinterpret_cast<const maya_gguf_view *>(&trunc_v);
            bool rej_trunc = false;
            try { (void)maya::loader::create(mod, nullptr, &f_trunc); } catch (...) { rej_trunc = true; }
            require(rej_trunc, "H1/R3-P1-02: " + pid + " rejects truncated maya_gguf_view (< v1 required size)");
        }
        mark_control_ran("P2-02a-legacy-abi");
    }

    // 2h. N-P1-03: Concurrent exact_suite runs + genuine production cpu_model AND non-zero production
    //     KV spill proof reported separately from recipe-fixture coverage for ALL 5 plug-ins!
    {
        std::atomic<bool> ok1{false}, ok2{false};
        maya::exec::ExactSuiteOptions eo;
        eo.include_contract_gates = true;
        eo.n_threads = 1;
        maya::exec::ExactSuiteReport rep_ik2, rep_glm53;
        std::thread t1([&] {
            try { rep_ik2 = maya::exec::run_exact_suite("ik2", eo); ok1 = rep_ik2.all_passed; } catch (...) { ok1 = false; }
        });
        std::thread t2([&] {
            try { rep_glm53 = maya::exec::run_exact_suite("glm53", eo); ok2 = rep_glm53.all_passed; } catch (...) { ok2 = false; }
        });
        t1.join();
        t2.join();
        require(ok1.load() && ok2.load(),
                "H1/N-P1-03: concurrent exact_suite(ik2) + exact_suite(glm53) pass with production validation and no global state");

        const auto check_exact_prod_kv = [&](const std::string & pid, const maya::exec::ExactSuiteReport & rep) {
            bool found_kv = false;
            bool has_prod_cpu_nonzero = false;
            bool has_op_store_sep = false;
            bool has_recipe_sep = false;
            std::string kv_detail;
            for (const auto & ch : rep.invariants) {
                if (ch.id == "kv_stream_off_eq_on") {
                    found_kv = ch.passed;
                    kv_detail = ch.detail;
                    has_prod_cpu_nonzero =
                        (kv_detail.find("production_cpu_kv=pass(spill_writes=") != std::string::npos &&
                         kv_detail.find("production_cpu_kv=pass(spill_writes=0") == std::string::npos &&
                         kv_detail.find(",reloads=0") == std::string::npos &&
                         kv_detail.find(",resident=0)") == std::string::npos);
                    has_op_store_sep =
                        (kv_detail.find("module_op_store_kv=pass(spill_writes=") != std::string::npos &&
                         kv_detail.find("module_op_store_kv=pass(spill_writes=0)") == std::string::npos);
                    has_recipe_sep =
                        (kv_detail.find("recipe_fixture_kv=pass(spill_writes=") != std::string::npos &&
                         kv_detail.find("recipe_fixture_kv=pass(spill_writes=0)") == std::string::npos);
                }
            }
            require(rep.all_passed && found_kv && has_prod_cpu_nonzero && has_op_store_sep && has_recipe_sep,
                    "H1/N-P1-03: exact_suite(" + pid +
                        ") verifies real production cpu_model KV spill/reload/resident, op-store, and recipe KV separately: " +
                        kv_detail);
        };
        check_exact_prod_kv("ik2", rep_ik2);
        check_exact_prod_kv("glm53", rep_glm53);
        for (const char * pid : {"nemochonk", "ds4", "hy4"}) {
            check_exact_prod_kv(pid, maya::exec::run_exact_suite(pid, eo));
        }
    }

    // 3. Adversarial negative H1 / P0-02 / P0-03 tests!
    // 3a. Recipe-exception bypass attack (P0-02): small dimensions + maya.layer_is_recurrent MUST FAIL in production!
    {
        MiniGguf g;
        g.add_str("general.architecture", "inkling2");
        g.add_str("maya.meta_prefix", "ik2");
        g.add_u32("ik2.block_count", 4);
        g.add_u32("ik2.embedding_length", 64);
        g.add_u32("ik2.expert_count", 4);
        g.add_u32_arr("maya.layer_is_recurrent", {0, 0, 0, 0});
        g.add_u32_arr("maya.layer_is_side", {0, 0, 0, 0});
        g.add_f32("token_embd.weight", {64, 64});
        const fs::path p = td.path / "ik2_recipe_bypass_attack.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf, "ik2");
        require(!id.ok, "H1/P0-02: production identity rejects recipe-fixture bypass attack");
        // Production ik2 constructor MUST ALSO reject it before allocation!
        auto src = maya::loader::gguf_source::open(path_u8(p));
        auto files = maya::loader::make_model_files(*src);
        auto mod = reg.open("ik2");
        bool refused = false;
        try {
            (void)maya::loader::create(mod, nullptr, &files->files);
        } catch (...) {
            refused = true;
        }
        require(refused, "H1/P0-03: production ik2 constructor rejects recipe/non-Mini fixture");
    }

    // 3b. Inkling 2 Small renamed + shifted core interval [2,14) + wrong expert count 64 + inconsistent array alias!
    {
        MiniGguf g;
        g.add_str("general.architecture", "inkling2");
        g.add_u32("inkling2.block_count", 48);
        g.add_u32("inkling2.embedding_length", 4608);
        g.add_u32("inkling2.attention.head_count", 36);
        g.add_u32("inkling2.expert_count", 128);
        g.add_u32("inkling2.num_loops", 1);
        for (uint32_t i = 0; i < 48; ++i) g.add_f32("blk." + std::to_string(i) + ".attn_norm.weight", {4608});
        const fs::path p = td.path / "Inkling2-Mini-24L.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf);
        require(!id.ok && id.retired && id.error.find("v1.2.45") != std::string::npos,
                "H1: rejects renamed Inkling 2 Small with v1.2.45 guidance");
        const auto ir = maya::exec::inspect_model(path_u8(p));
        require(!ir.module.matched && !ir.module.in_scope && !ir.tensor_map.ok,
                "H1/P0-02: inspect_model refuses Small and sets module.matched=false");
        const std::string j = maya::exec::inspect_to_json(ir);
        require(j.find("\"module\": null") != std::string::npos,
                "H1/P0-02: inspect_to_json emits module:null on rejected identity");
        // Production constructor refuses Small too!
        auto src = maya::loader::gguf_source::open(path_u8(p));
        auto files = maya::loader::make_model_files(*src);
        bool refused = false;
        try { (void)maya::loader::create(reg.open("ik2"), nullptr, &files->files); } catch (...) { refused = true; }
        require(refused, "H1/P0-03: production ik2 constructor refuses Inkling 2 Small");
    }
    // Shifted loop interval [2,14) and wrong expert count 64 -> MUST FAIL!
    for (int bad_kind = 0; bad_kind < 3; ++bad_kind) {
        MiniGguf g;
        g.add_str("general.architecture", "inkling2_loop");
        g.add_u32("inkling2_loop.block_count", 24);
        g.add_u32("inkling2_loop.embedding_length", 2304);
        g.add_u32("inkling2_loop.attention.head_count", 24);
        g.add_u32("inkling2_loop.expert_count", bad_kind == 1 ? 64 : 128);
        g.add_u32("inkling2_loop.num_loops", 3);
        g.add_u32("inkling2_loop.loop.core_start", bad_kind == 0 ? 2 : 6);
        g.add_u32("inkling2_loop.loop.core_end", bad_kind == 0 ? 14 : 18);
        if (bad_kind == 2) {
            g.add_str("ik2.num_loops", "bad-string-alias");  // Unreadable alias MUST fail, not be ignored!
        }
        for (uint32_t i = 0; i < 24; ++i) g.add_f32("blk." + std::to_string(i) + ".attn_norm.weight", {2304});
        const fs::path p = td.path / ("ik2_bad_p03_" + std::to_string(bad_kind) + ".gguf");
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf, "ik2");
        require(!id.ok, "H1/P0-03: ik2 rejects shifted interval / wrong experts / unreadable alias #" + std::to_string(bad_kind));
    }

    // 3c. GLM-5.3 adversarial: 45-block + nextn=1 + blk.44.nextn (44-trunk drop!), mixed glm-dsa.* metadata, 744B!
    {
        MiniGguf g;
        g.add_str("general.architecture", "glm5-next");
        g.add_u32("glm5-next.block_count", 45);
        g.add_u32("glm5-next.nextn_predict_layers", 1);  // Contradicts 45 trunk blocks!
        g.add_u32("glm5-next.embedding_length", 4096);
        g.add_u32("glm5-next.attention.head_count", 32);
        g.add_u32("glm5-next.expert_count", 288);
        std::vector<uint64_t> kv_h(45, 0);
        for (size_t i = 3; i < kv_h.size(); i += 4) kv_h[i] = 1;
        g.add_u32_arr("glm5-next.attention.head_count_kv", kv_h);
        g.add_f32("blk.0.ssm_conv1d_q.weight", {4});
        g.add_f32("blk.3.attn_q_a.weight", {4096, 4});
        g.add_f32("blk.44.nextn.eh_proj.weight", {4096, 4});
        const fs::path p = td.path / "glm53_44trunk_drop.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        require(!maya::exec::verify_production_model_identity(*gf, "glm53").ok,
                "H1/P0-03: rejects glm53 45L+nextn=1 drop to 44 trunk blocks");
        auto src = maya::loader::gguf_source::open(path_u8(p));
        auto files = maya::loader::make_model_files(*src);
        bool refused = false;
        try { (void)maya::loader::create(reg.open("glm53"), nullptr, &files->files); } catch (...) { refused = true; }
        require(refused, "H1/P0-03: production glm53 constructor refuses 44-trunk NextN drop");
    }
    {
        // Mixed glm-dsa.* metadata key inside a file labelled glm5-next -> MUST FAIL!
        MiniGguf g;
        g.add_str("general.architecture", "glm5-next");
        g.add_u32("glm5-next.block_count", 45);
        g.add_u32("glm5-next.embedding_length", 4096);
        g.add_u32("glm5-next.attention.head_count", 32);
        g.add_u32("glm5-next.expert_count", 288);
        g.add_u32("glm-dsa.expert_count", 256);  // Mixed glm-dsa key!
        std::vector<uint64_t> kv_h(45, 0);
        for (size_t i = 3; i < kv_h.size(); i += 4) kv_h[i] = 1;
        g.add_u32_arr("glm5-next.attention.head_count_kv", kv_h);
        g.add_f32("blk.0.ssm_conv1d_q.weight", {4});
        g.add_f32("blk.3.attn_q_a.weight", {4096, 4});
        g.add_f32("blk.44.attn_norm.weight", {4096});
        const fs::path p = td.path / "glm53_mixed_dsa.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf, "glm53");
        require(!id.ok && id.retired, "H1/P0-03: rejects mixed glm-dsa.* metadata under glm5-next");
    }

    // 3d. Retired architectures including ling3_2 + Qwen3.8 with trunk != 48!
    for (const char * arch : {"minimax-m3", "mm3", "bailingmoe", "ling", "ling3_2", "qwen38", "qwen35moe"}) {
        MiniGguf g;
        g.add_str("general.architecture", arch);
        g.add_f32("token_embd.weight", {4, 4});
        const fs::path p = td.path / (std::string("ret_") + arch + ".gguf");
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf);
        require(!id.ok && id.retired && id.error.find("v1.2.45") != std::string::npos &&
                id.error.find("Your files remain intact.") != std::string::npos,
                std::string("H1: rejects retired architecture with v1.2.45 guidance: ") + arch);
    }
    {
        // Qwen3.8 with trunk=40 (!= 48) MUST STILL BE REJECTED (P0-03)!
        MiniGguf g;
        g.add_str("general.architecture", "qwen4exp");
        g.add_u32("qwen4exp.block_count", 40);  // != 48!
        g.add_u32("qwen4exp.embedding_length", 2048);
        g.add_u32("qwen4exp.attention.head_count", 16);
        g.add_u32("qwen4exp.expert_count", 128);
        g.add_str("tokenizer.ggml.pre", "qwen35");  // Contrary Qwen3.8 signal!
        g.add_f32("token_embd.weight", {2048, 4});
        g.add_f32("blk.0.hc_attn_norm.weight", {2048});
        g.add_f32("blk.39.hc_attn_norm.weight", {2048});
        const fs::path p = td.path / "qwen38_trunk40.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        const auto id = maya::exec::verify_production_model_identity(*gf, "qwen4moe");
        require(!id.ok && id.retired, "H1/P0-03: rejects Qwen3.8 (qwen35) even when trunk != 48");
    }
    {
        // Bare qwen4exp with trunk != 48 and NO positive Qwen4 tokenizer/template signal -> MUST FAIL!
        MiniGguf g;
        g.add_str("general.architecture", "qwen4exp");
        g.add_u32("qwen4exp.block_count", 40);
        g.add_u32("qwen4exp.embedding_length", 2048);
        g.add_u32("qwen4exp.attention.head_count", 16);
        g.add_u32("qwen4exp.expert_count", 128);
        g.add_f32("token_embd.weight", {2048, 4});
        g.add_f32("blk.0.hc_attn_norm.weight", {2048});
        g.add_f32("blk.39.hc_attn_norm.weight", {2048});
        const fs::path p = td.path / "qwen4_no_signal.gguf";
        g.write(p);
        auto gf = q4::gguf_model_file::open({path_u8(p)});
        require(!maya::exec::verify_production_model_identity(*gf, "qwen4moe").ok,
                "H1/P0-03: bare trunk != 48 without positive Qwen4 signal is rejected");
    }

    // 3e. P0-03: Boolean scalar `true` AND boolean array `[true, true]` on qwen4exp.attention.head_count_kv
    //     MUST be rejected across identity, inspect_model, production qwen4moe constructor, q4::model::load,
    //     AND pre-discovery CLI!
    for (int bmode = 1; bmode <= 2; ++bmode) {
        const std::string tag = (bmode == 1) ? "bool_scalar" : "bool_array";
        const fs::path p_b = td.path / ("qwen4_kv_" + tag + ".gguf");
        write_positive_qwen4(p_b, /*add_extra_unused=*/false, bmode);
        auto gf = q4::gguf_model_file::open({path_u8(p_b)});
        const auto id = maya::exec::verify_production_model_identity(*gf, "qwen4moe");
        require(!id.ok, "H1/P0-03: verify_production_model_identity rejects Qwen4 head_count_kv " + tag);
        const auto ir = maya::exec::inspect_model(path_u8(p_b));
        require(!ir.module.matched && !ir.tensor_map.ok,
                "H1/P0-03: inspect_model rejects Qwen4 head_count_kv " + tag);
        // Production qwen4moe module constructor MUST reject boolean head_count_kv!
        auto src = maya::loader::gguf_source::open(path_u8(p_b));
        auto files = maya::loader::make_model_files(*src);
        bool mod_refused = false;
        try {
            (void)maya::loader::create(reg.open("qwen4moe"), nullptr, &files->files);
        } catch (...) {
            mod_refused = true;
        }
        require(mod_refused, "H1/P0-03: production qwen4moe constructor rejects head_count_kv " + tag);
        // Native q4::model::load MUST ALSO reject boolean head_count_kv!
        bool native_refused = false;
        try {
            (void)q4::model::load(path_u8(p_b));
        } catch (...) {
            native_refused = true;
        }
        require(native_refused, "H1/P0-03: native q4::model::load rejects head_count_kv " + tag);
#if !defined(_WIN32) && defined(Q4_P5B_TRACED_CLI_BIN)
        {
            const fs::path dp_log = td.path / ("dp_p03_" + tag + ".log");
            std::error_code ec;
            fs::remove(dp_log, ec);
            const auto r_cli = run_traced_cli_capture_env(
                td, "p03_" + tag,
                "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(dp_log) + "\"",
                "--model \"" + path_u8(p_b) + "\" --info");
            const std::string log_txt = read_all_bytes(dp_log);
            require(r_cli.exit_code != 0 && check_trace_dp_exact(log_txt, 0),
                    "H1/P0-03/R4-P2-01/P2-02: pre-discovery CLI rejects Qwen4 head_count_kv " + tag +
                        " with exact observer_armed=1 and discover_packs_total=0");
        }
#endif
    }

    // 3f. P2-02 weak control (b): Real EXL3 positive bind test (not just 0-layer proof labelling)!
    {
        const fs::path exl3_dir = td.path / "mini_ds4_exl3_pos";
        write_mini_ds4_exl3_dir(exl3_dir, 1u);
        const auto ir_exl3 = maya::exec::inspect_model(path_u8(exl3_dir));
        require(ir_exl3.format == "exl3" && ir_exl3.architecture == "deepseek41" &&
                ir_exl3.module.matched && ir_exl3.module.id == "ds4" &&
                ir_exl3.tensor_map.ok && ir_exl3.tensor_map.unmapped_tensors == 0u &&
                ir_exl3.n_layer == 2u,
                "H1/P2-02: real multi-layer DS4 EXL3 checkpoint positively binds with 0 unmapped tensors: " +
                    ir_exl3.tensor_map.error);
    }
}

// =============================================================================
// H2 Tests: --module-check <dir>, modular execution binding, functional probe
// =============================================================================

void test_h2_module_check_and_backend_probe() {
    TempDir td("h2");

    // 1. Modular production stage MUST exist when Q4_PROD_STAGE_MODELS is configured (P1-08: never skip!).
#ifdef Q4_PROD_STAGE_MODELS
    {
        const fs::path stage(Q4_PROD_STAGE_MODELS);
        std::error_code ec;
        require(fs::is_directory(stage, ec) && !ec,
                "H2/P1-08: configured Q4_PROD_STAGE_MODELS must exist (never silently skip)");
        if (fs::is_directory(stage, ec) && !ec) {
            // 1a. Full staged root passes all 6 modular libraries.
            maya::exec::ModuleCheckOptions opt;
            opt.dir = path_u8(stage);
            const auto res = maya::exec::run_installed_module_check(opt);
            require(res.ok && res.mode == "installed_dir" && res.modules.size() == 6u,
                    "H2: staged production root passes all 6 modular libraries");
            const std::string jtxt = maya::exec::module_check_to_json(res);
            const auto parsed = q4::fitq_parse_json(jtxt.data(), jtxt.size(), "module_check");
            require(parsed.is_obj() && parsed.get("ok") && parsed.get("ok")->b,
                    "H2: module_check_to_json produces valid JSON with ok=true");

            // 1b. Single-module directory check + OS-observed loaded_path proof for each of the 6 modules.
            for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                maya::exec::ModuleCheckOptions sopt;
                sopt.dir = path_u8(stage / id);
                sopt.expected_id = id;
                const auto sres = maya::exec::run_installed_module_check(sopt);
                require(sres.ok && sres.modules.size() == 1u && sres.modules[0].id == id &&
                        sres.modules[0].positive_probe_ok && sres.modules[0].negative_probe_ok &&
                        paths_equal_norm(sres.modules[0].loaded_path, sres.modules[0].expected_path),
                        std::string("H2: single-module installed check passes with observed path for ") + id);
            }

            // 1c. Modular execution binding proof (P0-01): open_production_registry binds real staged .so,
            //     AND enforces complete validated stage + manifest.build_id == runtime build_info!
            {
                maya::loader::Paths mpaths;
                mpaths.staged_models = stage;
                const auto prod_reg = maya::loader::open_production_registry(mpaths);
                std::string obs_loaded;
                auto mod = prod_reg.open("ik2", &obs_loaded);
                require(mod && !obs_loaded.empty() && obs_loaded.find("maya-model-ik2") != std::string::npos &&
                        obs_loaded.rfind("builtin:", 0) != 0,
                        "H1/P0-01: modular open_production_registry binds real staged ik2 library (" + obs_loaded + ")");

                auto copy_full_stage = [&](const fs::path & dst) {
                    fs::create_directories(dst, ec);
                    fs::copy_file(stage / "production-catalogue.json", dst / "production-catalogue.json",
                                  fs::copy_options::overwrite_existing, ec);
                    for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                        fs::create_directories(dst / id, ec);
                        fs::copy_file(stage / id / "manifest.json", dst / id / "manifest.json",
                                      fs::copy_options::overwrite_existing, ec);
                        const std::string libn = std::string("maya-model-") + id + maya::loader::suffix;
                        fs::copy_file(stage / id / libn, dst / id / libn,
                                      fs::copy_options::overwrite_existing, ec);
                    }
                };
                auto open_reg_fails = [&](const fs::path & dir) -> bool {
                    maya::loader::Paths mp;
                    mp.staged_models = dir;
                    try {
                        auto r = maya::loader::open_production_registry(mp);
                        (void)r.open("ik2");
                        return false;
                    } catch (...) {
                        return true;
                    }
                };

                // P0-01(a): missing production-catalogue.json fails open_production_registry!
                {
                    const fs::path d = td.path / "reg_no_cat";
                    copy_full_stage(d);
                    fs::remove(d / "production-catalogue.json", ec);
                    require(open_reg_fails(d), "H1/P0-01: open_production_registry rejects stage missing production-catalogue.json");
                }
                // P0-01(b): missing manifest.json in one module dir fails open_production_registry (never silently skipped)!
                {
                    const fs::path d = td.path / "reg_no_manifest";
                    copy_full_stage(d);
                    fs::remove(d / "ds4" / "manifest.json", ec);
                    require(open_reg_fails(d), "H1/P0-01: open_production_registry rejects stage with absent manifest.json");
                }
                // P0-01(c): extra unapproved binary inside module dir fails open_production_registry!
                {
                    const fs::path d = td.path / "reg_extra_file";
                    copy_full_stage(d);
                    write_bytes(d / "ik2" / "stray_extra.so", "extra-binary");
                    require(open_reg_fails(d), "H1/P0-01: open_production_registry rejects extra unapproved file in module dir");
                }
                // P0-01(d): stale manifest build_id disagreeing with loaded runtime build_info fails ordinary open()!
                {
                    const fs::path d = td.path / "reg_stale_build_id";
                    copy_full_stage(d);
                    std::string mj = read_all_bytes(d / "ik2" / "manifest.json");
                    const auto pos = mj.find("\"build_id\"");
                    if (pos != std::string::npos) {
                        const auto q1 = mj.find('"', pos + 10);
                        const auto q2 = (q1 != std::string::npos) ? mj.find('"', q1 + 1) : std::string::npos;
                        if (q2 != std::string::npos) {
                            mj.replace(q1 + 1, q2 - q1 - 1, "stale-old-build-id-000");
                        }
                    }
                    write_bytes(d / "ik2" / "manifest.json", mj);
                    require(open_reg_fails(d),
                            "H1/P0-01: open_production_registry compares manifest build_id to runtime build_info on ordinary open");
                }
                // P0-01(e): Removing ONLY ds4's build_id fails qwen4moe selection BEFORE any dlopen()!
                {
                    auto strip_build_id = [](std::string text) -> std::string {
                        const auto bp = text.find("\"build_id\"");
                        if (bp == std::string::npos) return text;
                        size_t start = bp;
                        while (start > 0 && (text[start - 1] == ' ' || text[start - 1] == '\t' ||
                                             text[start - 1] == '\n' || text[start - 1] == '\r')) {
                            --start;
                        }
                        const bool leading_comma = (start > 0 && text[start - 1] == ',');
                        if (leading_comma) --start;
                        const auto colon = text.find(':', bp + 10);
                        const auto q1 = (colon != std::string::npos) ? text.find('"', colon + 1) : std::string::npos;
                        const auto q2 = (q1 != std::string::npos) ? text.find('"', q1 + 1) : std::string::npos;
                        if (q2 == std::string::npos) return text;
                        size_t end = q2 + 1;
                        if (!leading_comma) {
                            while (end < text.size() && (text[end] == ' ' || text[end] == '\t' ||
                                                         text[end] == '\n' || text[end] == '\r')) {
                                ++end;
                            }
                            if (end < text.size() && text[end] == ',') ++end;
                        }
                        text.erase(start, end - start);
                        return text;
                    };
                    const fs::path d = td.path / "reg_ds4_no_bid";
                    copy_full_stage(d);
                    write_bytes(d / "ds4" / "manifest.json", strip_build_id(read_all_bytes(stage / "ds4" / "manifest.json")));
                    // Also poison qwen4moe's binary to prove preflight fails BEFORE dlopen()ing qwen4moe!
                    write_bytes(d / "qwen4moe" / (std::string("maya-model-qwen4moe") + maya::loader::suffix),
                                "not-an-elf-must-not-dlopen");
                    bool failed_pre_dlopen = false;
                    try {
                        maya::loader::Paths mp;
                        mp.staged_models = d;
                        auto r = maya::loader::open_production_registry(mp);
                        (void)r.open("qwen4moe");
                    } catch (const std::exception & ex) {
                        const std::string w = ex.what();
                        failed_pre_dlopen = (w.find("build_id") != std::string::npos);
                    }
                    require(failed_pre_dlopen,
                            "H1/P0-01: removing only ds4 build_id fails qwen4moe selection BEFORE any dlopen()");
                    // Full-stage --module-check shares the exact same preflight and loads ZERO modules!
                    maya::exec::ModuleCheckOptions mopt;
                    mopt.dir = path_u8(d);
                    const auto mres = maya::exec::run_installed_module_check(mopt);
                    bool any_loaded = false;
                    for (const auto & me : mres.modules) {
                        if (!me.loaded_path.empty()) any_loaded = true;
                    }
                    require(!mres.ok && !any_loaded && mres.error.find("build_id") != std::string::npos,
                            "H1/P0-01: full-stage --module-check rejects missing ds4 build_id BEFORE any dlopen()");

                    // P0-01(f): Missing staged member (hy4) MUST NOT be silently filled by auxiliary paths.data!
                    {
                        const fs::path dh = td.path / "reg_stage_hole";
                        const fs::path aux = td.path / "reg_aux_data";
                        copy_full_stage(dh);
                        fs::remove_all(dh / "hy4", ec);
                        fs::create_directories(aux / "models" / "hy4", ec);
                        fs::copy_file(stage / "hy4" / "manifest.json", aux / "models" / "hy4" / "manifest.json", ec);
                        const std::string hy_lib = std::string("maya-model-hy4") + maya::loader::suffix;
                        fs::copy_file(stage / "hy4" / hy_lib, aux / "models" / "hy4" / hy_lib, ec);
                        bool rejected_hole = false;
                        try {
                            maya::loader::Paths mp;
                            mp.staged_models = dh;
                            mp.data = aux;
                            auto r = maya::loader::open_production_registry(mp);
                            (void)r.open("ik2");
                        } catch (...) {
                            rejected_hole = true;
                        }
                        require(rejected_hole,
                                "H1/P0-01: auxiliary paths.data NEVER fills a missing staged production module hole");
                    }
                    // P0-01(g) + R4-P0-01 (A23): Single-module dir with optional catalog.json passes,
                    // while unstamped source-only manifest (missing build_id) fails BEFORE library load!
                    {
                        const fs::path sm_ok = td.path / "a23_single_with_cat";
                        fs::create_directories(sm_ok, ec);
                        fs::copy_file(stage / "ik2" / "manifest.json", sm_ok / "manifest.json", ec);
                        const std::string ik_lib = std::string("maya-model-ik2") + maya::loader::suffix;
                        fs::copy_file(stage / "ik2" / ik_lib, sm_ok / ik_lib, ec);
                        write_bytes(sm_ok / "catalog.json", R"({"schema":1,"id":"ik2"})");
                        maya::exec::ModuleCheckOptions ok_opt;
                        ok_opt.dir = path_u8(sm_ok);
                        ok_opt.expected_id = "ik2";
                        const auto ok_res = maya::exec::run_installed_module_check(ok_opt);
                        require(ok_res.ok && ok_res.modules.size() == 1u && ok_res.modules[0].id == "ik2",
                                "H2/R4-P0-01: direct single-module dir with optional catalog.json passes");

                        const fs::path sm_nobid = td.path / "a23_single_unstamped";
                        fs::create_directories(sm_nobid, ec);
                        write_bytes(sm_nobid / "manifest.json",
                                    strip_build_id(read_all_bytes(stage / "ik2" / "manifest.json")));
                        write_bytes(sm_nobid / ik_lib, "not-an-elf-must-fail-before-load");
                        maya::exec::ModuleCheckOptions nb_opt;
                        nb_opt.dir = path_u8(sm_nobid);
                        nb_opt.expected_id = "ik2";
                        const auto nb_res = maya::exec::run_installed_module_check(nb_opt);
                        require(!nb_res.ok && nb_res.error.find("build_id") != std::string::npos,
                                "H2/P0-01/R4-P0-01: unstamped source-only manifest (missing build_id) fails BEFORE library load");
                    }
                }
            }

            // 1d. Incomplete root (only 5 of 6 modules), missing/tampered catalogue, extra module child,
            //     stage-root --expected-module filter, and pre-dlopen inventory ordering (P0-05)!
            {
                const fs::path partial_root = td.path / "partial_stage";
                fs::create_directories(partial_root, ec);
                fs::copy_file(stage / "production-catalogue.json", partial_root / "production-catalogue.json", ec);
                for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4"}) {
                    fs::create_directories(partial_root / id, ec);
                    fs::copy_file(stage / id / "manifest.json", partial_root / id / "manifest.json", ec);
                    const std::string libn = std::string("maya-model-") + id + maya::loader::suffix;
                    fs::copy_file(stage / id / libn, partial_root / id / libn, ec);
                }
                maya::exec::ModuleCheckOptions popt;
                popt.dir = path_u8(partial_root);
                const auto pres = maya::exec::run_installed_module_check(popt);
                require(!pres.ok && pres.error.find("missing required production module") != std::string::npos,
                        "H2/P0-05: incomplete staged root (5/6 modules) fails full-root check");
                // Pre-dlopen check: NO module library may be dlopen()'d when full-stage inventory is incomplete!
                bool any_loaded = false;
                for (const auto & me : pres.modules) {
                    if (!me.loaded_path.empty()) any_loaded = true;
                }
                require(!any_loaded,
                        "H2/P0-05: full-stage --module-check fails BEFORE dlopen()ing any module on inventory failure");

                // Add stray unexpected file inside stage -> MUST FAIL (never skip non-ordinary/unexpected children)!
                write_bytes(partial_root / "unexpected_junk.txt", "stray");
                const auto sres = maya::exec::run_installed_module_check(popt);
                require(!sres.ok && sres.error.find("unexpected entry") != std::string::npos,
                        "H2/P0-05: stray non-directory child inside staged root fails closed");

                // Full stage missing production-catalogue.json MUST FAIL (P0-05)!
                const fs::path nocat_root = td.path / "nocat_stage";
                for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                    fs::create_directories(nocat_root / id, ec);
                    fs::copy_file(stage / id / "manifest.json", nocat_root / id / "manifest.json", ec);
                    const std::string libn = std::string("maya-model-") + id + maya::loader::suffix;
                    fs::copy_file(stage / id / libn, nocat_root / id / libn, ec);
                }
                maya::exec::ModuleCheckOptions ncopt;
                ncopt.dir = path_u8(nocat_root);
                const auto ncres = maya::exec::run_installed_module_check(ncopt);
                require(!ncres.ok && ncres.error.find("production-catalogue.json") != std::string::npos,
                        "H2/P0-05: full-stage --module-check requires staged production-catalogue.json");

                // Extra unapproved file inside a module subdir MUST FAIL pre-dlopen (P0-05)!
                fs::copy_file(stage / "production-catalogue.json", nocat_root / "production-catalogue.json", ec);
                write_bytes(nocat_root / "hy4" / "unapproved_extra.so", "extra");
                const auto exres = maya::exec::run_installed_module_check(ncopt);
                bool ex_any_loaded = false;
                for (const auto & me : exres.modules) {
                    if (!me.loaded_path.empty()) ex_any_loaded = true;
                }
                require(!exres.ok && !ex_any_loaded,
                        "H2/P0-05: extra unapproved file inside module dir fails BEFORE dlopen()ing any earlier module");

                // Stage root with --expected-module ik2 succeeds checking ONLY ik2 (single-module distinct from full stage)!
                maya::exec::ModuleCheckOptions fopt;
                fopt.dir = path_u8(stage);
                fopt.expected_id = "ik2";
                const auto fres = maya::exec::run_installed_module_check(fopt);
                require(fres.ok && fres.modules.size() == 1u && fres.modules[0].id == "ik2",
                        "H2/P0-05: stage root + --expected-module ik2 checks single module cleanly");
            }

            // 1e. Missing library, placeholder, ID mismatch, manifest ABI drift, retired dir, symlinked lib -> MUST FAIL!
            {
                const fs::path broken_dir = td.path / "missing_lib" / "ik2";
                fs::create_directories(broken_dir, ec);
                fs::copy_file(stage / "ik2" / "manifest.json", broken_dir / "manifest.json", ec);
                maya::exec::ModuleCheckOptions bopt;
                bopt.dir = path_u8(broken_dir);
                require(!maya::exec::run_installed_module_check(bopt).ok,
                        "H2: missing library fails closed without falling back to built-in");
            }
            {
                const fs::path ph_dir = td.path / "placeholder" / "ik2";
                fs::create_directories(ph_dir, ec);
                fs::copy_file(stage / "ik2" / "manifest.json", ph_dir / "manifest.json", ec);
                write_bytes(ph_dir / (std::string("maya-model-ik2") + maya::loader::suffix), "not-a-library");
                maya::exec::ModuleCheckOptions popt;
                popt.dir = path_u8(ph_dir);
                require(!maya::exec::run_installed_module_check(popt).ok, "H2: placeholder library rejected");
            }
            {
                // Wrong ELF e_machine / PE machine header rejected BEFORE dlopen (P0-05)!
                const fs::path bad_arch_dir = td.path / "bad_arch" / "ik2";
                fs::create_directories(bad_arch_dir, ec);
                fs::copy_file(stage / "ik2" / "manifest.json", bad_arch_dir / "manifest.json", ec);
                std::string fake_elf(512, '\0');
                fake_elf[0] = 0x7f; fake_elf[1] = 'E'; fake_elf[2] = 'L'; fake_elf[3] = 'F';
                fake_elf[4] = 2; fake_elf[5] = 1; fake_elf[16] = 3; // ET_DYN
                fake_elf[18] = 40; // EM_ARM (wrong machine!)
                write_bytes(bad_arch_dir / (std::string("maya-model-ik2") + maya::loader::suffix), fake_elf);
                maya::exec::ModuleCheckOptions aopt;
                aopt.dir = path_u8(bad_arch_dir);
                const auto ares = maya::exec::run_installed_module_check(aopt);
                require(!ares.ok, "H2/P0-05: wrong machine architecture binary header rejected before load");
            }
            {
                const fs::path abi_dir = td.path / "abi_drift" / "ik2";
                fs::create_directories(abi_dir, ec);
                write_bytes(abi_dir / "manifest.json",
                            R"({"schema":1,"id":"ik2","display_name":"Inkling 2","module_version":"1.0","build_id":"test-build","module_abi":{"major":2,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2"],"hf_model_types":["inkling2"]})");
                fs::copy_file(stage / "ik2" / (std::string("maya-model-ik2") + maya::loader::suffix),
                              abi_dir / (std::string("maya-model-ik2") + maya::loader::suffix), ec);
                maya::exec::ModuleCheckOptions aopt;
                aopt.dir = path_u8(abi_dir);
                aopt.expected_id = "ik2";
                const auto ares = maya::exec::run_installed_module_check(aopt);
                require(!ares.ok && ares.error.find("ABI") != std::string::npos, "H2: manifest ABI drift rejected before load");
            }
            {
                const fs::path ver_dir = td.path / "ver_drift" / "ik2";
                fs::create_directories(ver_dir, ec);
                write_bytes(ver_dir / "manifest.json",
                            R"({"schema":1,"id":"ik2","display_name":"Inkling 2","module_version":"9.9","build_id":"test-build","module_abi":{"major":1,"minor":0},"formats":["gguf"],"gguf_architecture":["inkling2"],"hf_model_types":["inkling2"]})");
                fs::copy_file(stage / "ik2" / (std::string("maya-model-ik2") + maya::loader::suffix),
                              ver_dir / (std::string("maya-model-ik2") + maya::loader::suffix), ec);
                maya::exec::ModuleCheckOptions vopt;
                vopt.dir = path_u8(ver_dir);
                vopt.expected_id = "ik2";
                const auto vres = maya::exec::run_installed_module_check(vopt);
                require(!vres.ok && vres.error.find("module_version") != std::string::npos,
                        "H2/P0-05: manifest module_version drift rejected before load");
            }
#if !defined(_WIN32)
            {
                const fs::path sym_dir = td.path / "symlink_lib" / "ik2";
                fs::create_directories(sym_dir, ec);
                fs::copy_file(stage / "ik2" / "manifest.json", sym_dir / "manifest.json", ec);
                fs::create_symlink(stage / "ik2" / (std::string("maya-model-ik2") + maya::loader::suffix),
                                   sym_dir / (std::string("maya-model-ik2") + maya::loader::suffix), ec);
                maya::exec::ModuleCheckOptions syopt;
                syopt.dir = path_u8(sym_dir);
                require(!maya::exec::run_installed_module_check(syopt).ok, "H2: symlinked module library rejected");
            }
#endif
            // 1f. P0-05: Tampered production-catalogue.json + pre-load expected_module_build_id!
            {
                const fs::path cat_root = td.path / "tampered_cat_stage";
                for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                    fs::create_directories(cat_root / id, ec);
                    fs::copy_file(stage / id / "manifest.json", cat_root / id / "manifest.json", ec);
                    const std::string libn = std::string("maya-model-") + id + maya::loader::suffix;
                    fs::copy_file(stage / id / libn, cat_root / id / libn, ec);
                }
                write_bytes(cat_root / "production-catalogue.json", R"({"schema":1,"module_abi":{"major":1,"minor":0},"models":[]})");
                maya::exec::ModuleCheckOptions copt;
                copt.dir = path_u8(cat_root);
                const auto cres = maya::exec::run_installed_module_check(copt);
                require(!cres.ok && cres.error.find("production-catalogue.json") != std::string::npos,
                        "H2/P0-05: tampered staged production-catalogue.json is rejected (never skipped)");

                // Tampered catalogue_version or variants in staged production-catalogue.json MUST FAIL (P0-05)!
                std::string orig_cat = read_all_bytes(stage / "production-catalogue.json");
                {
                    std::string bad_ver = orig_cat;
                    const auto vp = bad_ver.find("\"catalogue_version\"");
                    if (vp != std::string::npos) {
                        const auto q1 = bad_ver.find('"', vp + 19);
                        const auto q2 = (q1 != std::string::npos) ? bad_ver.find('"', q1 + 1) : std::string::npos;
                        if (q2 != std::string::npos) bad_ver.replace(q1 + 1, q2 - q1 - 1, "9.9.9-tampered");
                    }
                    write_bytes(cat_root / "production-catalogue.json", bad_ver);
                    require(!maya::exec::run_installed_module_check(copt).ok,
                            "H2/P0-05: tampered catalogue_version in production-catalogue.json is rejected");
                }
                {
                    std::string bad_var = orig_cat;
                    const auto vp = bad_var.find("\"inkling2-mini\"");
                    require(vp != std::string::npos, "H2/P0-05 setup: located inkling2-mini variant in staged catalogue");
                    if (vp != std::string::npos) bad_var.replace(vp, 15, "\"inkling2-small\"");
                    write_bytes(cat_root / "production-catalogue.json", bad_var);
                    require(!maya::exec::run_installed_module_check(copt).ok,
                            "H2/P0-05: tampered variants list in production-catalogue.json is rejected");
                }
            }
#ifdef Q4_P5B_MOD_BUILD_ID
            {
                maya::exec::ModuleCheckOptions bopt;
                bopt.dir = path_u8(stage);
                bopt.expected_module_build_id = Q4_P5B_MOD_BUILD_ID;
                require(maya::exec::run_installed_module_check(bopt).ok,
                        "H2/P0-05: exact expected_module_build_id matches staged production modules");

                // Wrong build ID must fail BEFORE dlopen/binary header check (pre-load manifest check)!
                const fs::path pre_dir = td.path / "preload_build_id" / "ik2";
                fs::create_directories(pre_dir, ec);
                fs::copy_file(stage / "ik2" / "manifest.json", pre_dir / "manifest.json", ec);
                write_bytes(pre_dir / (std::string("maya-model-ik2") + maya::loader::suffix), "not-even-an-elf");
                maya::exec::ModuleCheckOptions wopt;
                wopt.dir = path_u8(pre_dir);
                wopt.expected_id = "ik2";
                wopt.expected_module_build_id = "wrong-build-id";
                const auto wres = maya::exec::run_installed_module_check(wopt);
                require(!wres.ok && wres.error.find("pre-load manifest build_id") != std::string::npos,
                        "H2/P0-05: mismatched expected_module_build_id fails BEFORE binary load");
            }
#endif
        }
    }
#endif

    // 1g. P0-05: Cross-platform binary header checks (ELF, PE/DLL, Mach-O thin 64, wrong-endian,
    //     32-bit, invalid LE fat, valid & bad Mach-O Fat 32 and Fat 64 slices)!
    {
        auto wr_le16 = [](std::vector<unsigned char> & b, size_t off, uint16_t v) {
            b[off] = static_cast<unsigned char>(v & 0xffu);
            b[off + 1] = static_cast<unsigned char>((v >> 8) & 0xffu);
        };
        auto wr_le32 = [](std::vector<unsigned char> & b, size_t off, uint32_t v) {
            for (int i = 0; i < 4; ++i) b[off + static_cast<size_t>(i)] = static_cast<unsigned char>((v >> (8 * i)) & 0xffu);
        };
        auto wr_be32 = [](std::vector<unsigned char> & b, size_t off, uint32_t v) {
            for (int i = 0; i < 4; ++i) b[off + static_cast<size_t>(i)] = static_cast<unsigned char>((v >> (24 - 8 * i)) & 0xffu);
        };
        auto wr_be64 = [&](std::vector<unsigned char> & b, size_t off, uint64_t v) {
            wr_be32(b, off, static_cast<uint32_t>(v >> 32));
            wr_be32(b, off + 4, static_cast<uint32_t>(v & 0xffffffffu));
        };
        std::string herr;

        // Windows PE/DLL (x86_64 valid vs wrong machine arm64 vs missing IMAGE_FILE_DLL)
        std::vector<unsigned char> pe(512, 0);
        pe[0] = 'M'; pe[1] = 'Z';
        wr_le32(pe, 60, 0x80u);
        pe[0x80] = 'P'; pe[0x81] = 'E'; pe[0x82] = 0; pe[0x83] = 0;
        wr_le16(pe, 0x84, 0x8664u);
        wr_le16(pe, 0x80 + 22, 0x2000u);  // IMAGE_FILE_DLL
        require(maya::exec::validate_binary_header_bytes(pe.data(), pe.size(), 512, "windows", "x86_64", herr),
                "H2/P0-05: valid Windows PE/DLL x86_64 header accepted");
        require(!maya::exec::validate_binary_header_bytes(pe.data(), pe.size(), 512, "windows", "arm64", herr),
                "H2/P0-05: Windows PE x86_64 rejected for arm64 target");
        wr_le16(pe, 0x80 + 22, 0x0002u);  // EXE, not DLL
        require(!maya::exec::validate_binary_header_bytes(pe.data(), pe.size(), 512, "windows", "x86_64", herr),
                "H2/P0-05: Windows PE without IMAGE_FILE_DLL rejected");

        // Mach-O thin 64-bit, wrong-endian MH_CIGAM_64, 32-bit, invalid LE 0xcafebabe, Fat 32, Fat 64!
        std::vector<unsigned char> mo(512, 0);
        wr_le32(mo, 0, 0xfeedfacfu);
        wr_le32(mo, 4, 0x0100000cu);  // ARM64
        wr_le32(mo, 12, 6u);          // MH_DYLIB
        require(maya::exec::validate_binary_header_bytes(mo.data(), mo.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: valid Mach-O thin 64-bit arm64 dylib accepted");
        require(!maya::exec::validate_binary_header_bytes(mo.data(), mo.size(), 512, "macos", "x86_64", herr),
                "H2/P0-05: Mach-O arm64 rejected on x86_64");
        wr_le32(mo, 0, 0xcffaedfeu);  // MH_CIGAM_64 (wrong endian!)
        require(!maya::exec::validate_binary_header_bytes(mo.data(), mo.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: Mach-O MH_CIGAM_64 wrong-endian rejected");
        wr_le32(mo, 0, 0xcafebabeu);  // LE bytes be ba fe ca (NOT BE fat magic!)
        require(!maya::exec::validate_binary_header_bytes(mo.data(), mo.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: invalid little-endian 0xcafebabe Mach-O rejected");

        // Valid Mach-O Fat 32 (BE 0xcafebabe) with arm64 slice at offset 64!
        std::vector<unsigned char> fat32(512, 0);
        wr_be32(fat32, 0, 0xcafebabeu);
        wr_be32(fat32, 4, 1u);
        wr_be32(fat32, 8, 0x0100000cu);   // cputype ARM64
        wr_be32(fat32, 16, 64u);          // offset
        wr_be32(fat32, 20, 256u);         // size
        wr_le32(fat32, 64, 0xfeedfacfu);  // slice MH_MAGIC_64
        wr_le32(fat32, 68, 0x0100000cu);
        wr_le32(fat32, 76, 6u);           // MH_DYLIB
        require(maya::exec::validate_binary_header_bytes(fat32.data(), fat32.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: valid Mach-O universal Fat 32 binary accepted after slice validation");
        wr_le32(fat32, 76, 2u);           // MH_EXECUTE (not dylib!)
        require(!maya::exec::validate_binary_header_bytes(fat32.data(), fat32.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: Mach-O Fat 32 with non-dylib slice rejected");

        // Valid Mach-O Fat 64 (BE 0xcafebabf) with x86_64 slice at offset 64!
        std::vector<unsigned char> fat64(512, 0);
        wr_be32(fat64, 0, 0xcafebabfu);
        wr_be32(fat64, 4, 1u);
        wr_be32(fat64, 8, 0x01000007u);   // cputype X86_64
        wr_be64(fat64, 16, 64ull);        // 64-bit offset
        wr_be64(fat64, 24, 256ull);       // 64-bit size
        wr_le32(fat64, 64, 0xfeedfacfu);
        wr_le32(fat64, 68, 0x01000007u);
        wr_le32(fat64, 76, 8u);           // MH_BUNDLE
        require(maya::exec::validate_binary_header_bytes(fat64.data(), fat64.size(), 512, "macos", "x86_64", herr),
                "H2/P0-05: valid Mach-O universal Fat 64 binary accepted after slice validation");

        // P0-05 R4 Mach-O hardening:
        // (1) Truncated 28-byte 64-bit Mach-O slice inside Fat 32 & Fat 64 MUST FAIL (32 bytes required!).
        wr_be32(fat32, 20, 28u);   // size = 28 (truncated 64-bit mach_header_64!)
        wr_le32(fat32, 76, 6u);    // restore MH_DYLIB
        require(!maya::exec::validate_binary_header_bytes(fat32.data(), fat32.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: Mach-O Fat 32 rejects truncated 28-byte 64-bit slice");
        wr_be64(fat64, 24, 28ull);
        require(!maya::exec::validate_binary_header_bytes(fat64.data(), fat64.size(), 512, "macos", "x86_64", herr),
                "H2/P0-05: Mach-O Fat 64 rejects truncated 28-byte 64-bit slice");

        // (2) Bad secondary non-host fat entry exceeding file_size MUST FAIL even when host slice is valid!
        std::vector<unsigned char> fat_bad_sec(512, 0);
        wr_be32(fat_bad_sec, 0, 0xcafebabeu);
        wr_be32(fat_bad_sec, 4, 2u);            // 2 slices
        wr_be32(fat_bad_sec, 8, 0x0100000cu);   // slice 0: valid arm64 host
        wr_be32(fat_bad_sec, 16, 64u);
        wr_be32(fat_bad_sec, 20, 128u);
        wr_be32(fat_bad_sec, 28, 0x01000007u);  // slice 1: non-host x86_64 with out-of-bounds extent!
        wr_be32(fat_bad_sec, 36, 400u);
        wr_be32(fat_bad_sec, 40, 256u);         // 400 + 256 = 656 > 512!
        wr_le32(fat_bad_sec, 64, 0xfeedfacfu);
        wr_le32(fat_bad_sec, 68, 0x0100000cu);
        wr_le32(fat_bad_sec, 76, 6u);
        require(!maya::exec::validate_binary_header_bytes(fat_bad_sec.data(), fat_bad_sec.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: Mach-O Fat rejects out-of-bounds secondary non-host slice entry");
        // Overlapping secondary slice MUST FAIL!
        wr_be32(fat_bad_sec, 36, 128u);
        wr_be32(fat_bad_sec, 40, 128u);         // overlaps [64, 192)!
        require(!maya::exec::validate_binary_header_bytes(fat_bad_sec.data(), fat_bad_sec.size(), 512, "macos", "arm64", herr),
                "H2/P0-05: Mach-O Fat rejects overlapping slice entries");

        // P0-05 R5: Fat64 secondary slice out-of-bounds extent, Fat64 overlapping slices, AND
        //           Mach-O host slice header located BEYOND the initial 4096-byte read buffer!
        {
            std::vector<unsigned char> f64_sec(512, 0);
            wr_be32(f64_sec, 0, 0xcafebabfu);
            wr_be32(f64_sec, 4, 2u);
            // Slice 0: valid x86_64 host [128, 256)
            wr_be32(f64_sec, 8, 0x01000007u);
            wr_be64(f64_sec, 16, 128ull);
            wr_be64(f64_sec, 24, 128ull);
            // Slice 1: non-host arm64 exceeding file_size (400 + 256 > 512)
            wr_be32(f64_sec, 40, 0x0100000cu);
            wr_be64(f64_sec, 48, 400ull);
            wr_be64(f64_sec, 56, 256ull);
            wr_le32(f64_sec, 128, 0xfeedfacfu);
            wr_le32(f64_sec, 132, 0x01000007u);
            wr_le32(f64_sec, 140, 6u);
            require(!maya::exec::validate_binary_header_bytes(f64_sec.data(), f64_sec.size(), 512, "macos", "x86_64", herr),
                    "H2/P0-05: Mach-O Fat 64 rejects out-of-bounds secondary non-host slice");
            // Overlap with [128, 256):
            wr_be64(f64_sec, 48, 192ull);
            wr_be64(f64_sec, 56, 128ull);
            require(!maya::exec::validate_binary_header_bytes(f64_sec.data(), f64_sec.size(), 512, "macos", "x86_64", herr),
                    "H2/P0-05: Mach-O Fat 64 rejects overlapping secondary slice");

            // Host slice header located BEYOND the initial 4096-byte buffer (at offset 8192)!
            std::vector<unsigned char> fat_far(12288, 0);
            wr_be32(fat_far, 0, 0xcafebabfu);
            wr_be32(fat_far, 4, 1u);
            wr_be32(fat_far, 8, 0x0100000cu);
            wr_be64(fat_far, 16, 8192ull);
            wr_be64(fat_far, 24, 2048ull);
            wr_le32(fat_far, 8192, 0xfeedfacfu);
            wr_le32(fat_far, 8196, 0x0100000cu);
            wr_le32(fat_far, 8204, 6u);  // MH_DYLIB
            const fs::path far_good = td.path / "macho_fat64_far_good.dylib";
            write_bytes(far_good, std::string(reinterpret_cast<const char *>(fat_far.data()), fat_far.size()));
            require(maya::exec::validate_binary_header_file(path_u8(far_good), "macos", "arm64", herr),
                    "H2/P0-05: validate_binary_header_file reads valid Mach-O Fat64 host slice beyond 4096 bytes");
            wr_le32(fat_far, 8204, 2u);  // MH_EXECUTE (not dylib!)
            const fs::path far_bad = td.path / "macho_fat64_far_bad.dylib";
            write_bytes(far_bad, std::string(reinterpret_cast<const char *>(fat_far.data()), fat_far.size()));
            require(!maya::exec::validate_binary_header_file(path_u8(far_bad), "macos", "arm64", herr),
                    "H2/P0-05: validate_binary_header_file rejects MH_EXECUTE Mach-O Fat64 host slice beyond 4096 bytes");
        }
    }

    // 2. Explicit CPU functional backend probe (exact 0.0 error + P0-04 unified certification eligibility
    //    across Modular/Monolith AND with/without installed_packs_root_override + P0-06 incompatible index/ID!).
    {
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = "cpu";
        const auto bp = maya::exec::run_functional_backend_probe(opt);
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
        const bool want_cpu_cert = true;
        const std::string want_cpu_mode = "installed";
#else
        const bool want_cpu_cert = false;
        const std::string want_cpu_mode = "staged";
#endif
        require(bp.ok && bp.mode == "cpu" &&
                bp.installed_certified == want_cpu_cert && bp.certification_mode == want_cpu_mode &&
                bp.physical_id_verified && bp.init_ok && bp.alloc_ok && bp.transfer_ok &&
                bp.compute_ok && bp.sync_ok && bp.compare_ok && bp.teardown_ok &&
                bp.max_abs_err == 0.0 && bp.context_device_count == 1 && bp.result == "pass",
                "H2/P0-04/P2-01: explicit CPU functional backend probe passes with exact 0.0 error and build-consistent certification");

        // P0-04: Non-empty installed_packs_root_override MUST withhold installed_certified on CPU probe on BOTH builds!
        maya::exec::ModuleCheckOptions cpu_ov = opt;
        cpu_ov.installed_packs_root_override = path_u8(td.path / "p004_cpu_override_root");
        const auto bp_ov = maya::exec::run_functional_backend_probe(cpu_ov);
        require(bp_ov.ok && bp_ov.mode == "cpu" && !bp_ov.installed_certified &&
                bp_ov.certification_mode == "staged" && bp_ov.physical_id_verified &&
                bp_ov.max_abs_err == 0.0 && bp_ov.result == "pass",
                "H2/P0-04: CPU backend probe with installed_packs_root_override passes compute but withholds installed_certified on both builds");

        // P0-04: --backend-probe cpu --diagnostic-pack-probe MUST be rejected with certification_mode="diagnostic", installed_certified=false!
        maya::exec::ModuleCheckOptions cpu_diag = opt;
        cpu_diag.allow_diagnostic_override = true;
        const auto bp_cd = maya::exec::run_functional_backend_probe(cpu_diag);
        require(!bp_cd.ok && bp_cd.certification_mode == "diagnostic" && !bp_cd.installed_certified,
                "H2/P0-04: CPU backend probe rejects diagnostic override with certification_mode=diagnostic and installed_certified=false");

        // P0-06: Incompatible CPU index (--gpus 1) or non-cpu:0 device ID MUST fail closed with physical_id_verified=false!
        maya::exec::ModuleCheckOptions bad_idx = opt;
        bad_idx.expected_device_index = 1;
        const auto bp_bi = maya::exec::run_functional_backend_probe(bad_idx);
        require(!bp_bi.ok && !bp_bi.physical_id_verified,
                "H2/P0-06: CPU probe rejects incompatible device index 1 with physical_id_verified=false");

        maya::exec::ModuleCheckOptions bad_id = opt;
        bad_id.expected_device_id = "cpu:1";
        const auto bp_bid = maya::exec::run_functional_backend_probe(bad_id);
        require(!bp_bid.ok && !bp_bid.physical_id_verified,
                "H2/P0-06: CPU probe rejects non-cpu:0 expected_device_id with physical_id_verified=false");
    }

    // 3. All 21 staged backend pack functional probe variants
    //    (N-P0-01, P0-04 installed Q4_PACK_BUILD + layout pin vs diagnostic override, P0-05, P0-06, R3-P1-01, P1-08, P2-01!).
#if defined(_WIN32)
    const std::string kHostHipPackId = "hip-win";
    const std::string kWrongOsHipPackId = "hip-rocm7";
#else
    const std::string kHostHipPackId = "hip-rocm7";
    const std::string kWrongOsHipPackId = "hip-win";
#endif
#ifdef Q4_P5B_PACK_GOOD
    const fs::path staged_good = stage_installed_pack(td, "st_good", "cuda12", Q4_P5B_PACK_GOOD);
    {
        // P0-04: An injected installed_packs_root_override is NEVER certifying (installed_certified=false,
        // certification_mode="staged") even when the supplied pack matches the override root; true
        // installed certification requires the real executable's discovery root on a modular build!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(staged_good);
        opt.installed_packs_root_override = path_u8(staged_good.parent_path().parent_path());
        opt.expected_pack_id = "cuda12";
        opt.expected_vendor = "cuda";
        opt.expected_build_id = Q4_P5B_MOD_BUILD_ID;
        opt.expected_device_index = 0;
        opt.expected_device_id = "0000:01:00.0";
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && bp.mode == "pack" && bp.certification_mode == "staged" && !bp.installed_certified &&
                bp.pack_id == "cuda12" && bp.vendor_id == "cuda" &&
                bp.build_id == Q4_P5B_MOD_BUILD_ID && bp.device_physical_id == "0000:01:00.0" &&
                bp.physical_id_verified && bp.context_device_count == 1 && bp.pack_abi_minor == 1u &&
                bp.init_ok && bp.alloc_ok && bp.transfer_ok && bp.compute_ok &&
                bp.sync_ok && bp.compare_ok && bp.teardown_ok && bp.max_abs_err == 0.0 &&
                !bp.loaded_path.empty(),
                "H2/P0-04/P0-06: injected installed_packs_root_override probes cleanly but stays staged (installed_certified=false)");

        // P0-04: Unconditional root inspection error controls:
        // (1) Relative override path exercises `root_exists==false && !root_ok` error branch at pack_loader_h11.cpp:678-681!
        {
            maya::exec::ModuleCheckOptions rel_opt = opt;
            rel_opt.installed_packs_root_override = "relative_packs_override/packs";
            const auto bp_rel = maya::exec::run_functional_backend_probe(rel_opt);
            require(!bp_rel.ok && !bp_rel.installed_certified && bp_rel.loaded_path.empty() &&
                    bp_rel.error.find("must be absolute") != std::string::npos,
                    "H2/P0-04: relative packs root override exercises root_exists=false error branch pre-dlopen: " + bp_rel.error);
        }
        // (2) Non-directory regular file passed as packs root override fails closed pre-dlopen!
        {
            const fs::path not_a_dir = td.path / "p004_root_is_regular_file";
            write_bytes(not_a_dir, "NOT_A_DIR");
            maya::exec::ModuleCheckOptions err_opt = opt;
            err_opt.installed_packs_root_override = path_u8(not_a_dir);
            const auto bp_err = maya::exec::run_functional_backend_probe(err_opt);
            require(!bp_err.ok && !bp_err.installed_certified && bp_err.loaded_path.empty() && !bp_err.error.empty(),
                    "H2/P0-04: non-directory packs root fails closed unconditionally pre-dlopen: " + bp_err.error);
        }

        // P0-04: Two correctly named packs/ roots -> separately supplied stage earns staged-only (installed_certified=false)!
        {
            const fs::path other_exe_pack = stage_installed_pack(td, "st_other_exe", "cuda12", Q4_P5B_PACK_GOOD);
            maya::exec::ModuleCheckOptions sep_opt = opt;
            sep_opt.installed_packs_root_override = path_u8(other_exe_pack.parent_path().parent_path());
            const auto bp_sep = maya::exec::run_functional_backend_probe(sep_opt);
            require(bp_sep.ok && bp_sep.certification_mode == "staged" && !bp_sep.installed_certified &&
                    bp_sep.physical_id_verified && bp_sep.max_abs_err == 0.0,
                    "H2/P0-04: separately supplied clean packs/ stage returns certification_mode=staged and installed_certified=false");
        }
        // P0-04: Conflict ONLY in executable's packs/ root (cuda12 + cuda13) rejects probing clean separate stage pre-dlopen!
        {
            std::error_code ec;
            const fs::path exe_conf_root = td.path / "p004_exe_conflict_only" / "packs";
            fs::create_directories(exe_conf_root / "cuda12", ec);
            fs::create_directories(exe_conf_root / "cuda13", ec);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                          exe_conf_root / "cuda12" / (std::string("maya-backend-cuda12") + maya::loader::suffix),
                          fs::copy_options::overwrite_existing, ec);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                          exe_conf_root / "cuda13" / (std::string("maya-backend-cuda13") + maya::loader::suffix),
                          fs::copy_options::overwrite_existing, ec);
            maya::exec::ModuleCheckOptions c_opt = opt;
            c_opt.installed_packs_root_override = path_u8(exe_conf_root);
            const auto bp_exe_cf = maya::exec::run_functional_backend_probe(c_opt);
            require(!bp_exe_cf.ok && !bp_exe_cf.installed_certified && bp_exe_cf.loaded_path.empty() &&
                    bp_exe_cf.error.find("multiple cuda packs") != std::string::npos,
                    "H2/P0-04: conflict only in executable packs root fails closed pre-dlopen with installed_certified=false");
        }
        mark_control_ran("P0-04-two-roots-and-exe-conflict");

        // P0-04: Raw un-staged build path (wrong folder/filename) FAILS default installed mode,
        //        PASSES ONLY with explicit allow_diagnostic_override=true (certification_mode="diagnostic", installed_certified=false)!
        {
            maya::exec::ModuleCheckOptions raw_opt;
            raw_opt.backend_probe = Q4_P5B_PACK_GOOD;
            const auto raw_inst = maya::exec::run_functional_backend_probe(raw_opt);
            require(!raw_inst.ok && !raw_inst.installed_certified,
                    "H2/P0-04: mislocated pack fails default installed backend probe");
            raw_opt.allow_diagnostic_override = true;
            const auto raw_diag = maya::exec::run_functional_backend_probe(raw_opt);
            require(raw_diag.ok && raw_diag.certification_mode == "diagnostic" && !raw_diag.installed_certified,
                    "H2/P0-04: mislocated pack passes ONLY in diagnostic mode with installed_certified=false");
        }

        // P0-06: Mismatched expected_device_id MUST fail AND set physical_id_verified=false!
        opt.expected_device_id = "0000:ff:00.0";
        const auto bp_mis_dev = maya::exec::run_functional_backend_probe(opt);
        require(!bp_mis_dev.ok && !bp_mis_dev.physical_id_verified,
                "H2/P0-06: mismatched expected_device_id fails probe with physical_id_verified=false");
        opt.expected_device_id = "0000:01:00.0";
        opt.expected_build_id = "wrong-build";
        require(!maya::exec::run_functional_backend_probe(opt).ok,
                "H2/P0-04: mismatched expected_build_id fails probe");

        // P0-04: Non-packs enclosing root (other/cuda12/maya-backend-cuda12.so) AND conflicting
        //        cuda12 + cuda13 siblings under the same packs/ tree MUST BOTH FAIL installed certification!
        {
            const fs::path wrong_root_dir = td.path / "other" / "cuda12";
            std::error_code ec;
            fs::create_directories(wrong_root_dir, ec);
            const fs::path wrong_root_file =
                wrong_root_dir / (std::string("maya-backend-cuda12") + maya::loader::suffix);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD), wrong_root_file,
                          fs::copy_options::overwrite_existing, ec);
            maya::exec::ModuleCheckOptions wr_opt;
            wr_opt.backend_probe = path_u8(wrong_root_file);
            const auto bp_wr = maya::exec::run_functional_backend_probe(wr_opt);
            require(!bp_wr.ok && !bp_wr.installed_certified &&
                    bp_wr.error.find("enclosing 'packs'") != std::string::npos,
                    "H2/P0-04: lone other/cuda12/maya-backend-cuda12.so rejected under installed certification");

            const fs::path conflict_root = td.path / "conflict_packs_tree" / "packs";
            fs::create_directories(conflict_root / "cuda12", ec);
            fs::create_directories(conflict_root / "cuda13", ec);
            const fs::path c12 = conflict_root / "cuda12" / (std::string("maya-backend-cuda12") + maya::loader::suffix);
            const fs::path c13 = conflict_root / "cuda13" / (std::string("maya-backend-cuda13") + maya::loader::suffix);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD), c12, fs::copy_options::overwrite_existing, ec);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD), c13, fs::copy_options::overwrite_existing, ec);
            maya::exec::ModuleCheckOptions cf_opt;
            cf_opt.backend_probe = path_u8(c12);
            const auto bp_cf = maya::exec::run_functional_backend_probe(cf_opt);
            require(!bp_cf.ok && !bp_cf.installed_certified &&
                    bp_cf.error.find("multiple cuda packs") != std::string::npos,
                    "H2/P0-04: conflicting packs/cuda12 + packs/cuda13 siblings rejected under installed certification");
        }

        // P0-05: Non-regular child (subdirectory) inside backend pack directory MUST FAIL (never silently skip)!
        const fs::path pack_dir_bad = td.path / "pack_dir_with_subdir" / "cuda12";
        std::error_code ec;
        fs::create_directories(pack_dir_bad / "stray_subdir", ec);
        fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                      pack_dir_bad / (std::string("maya-backend-cuda12") + maya::loader::suffix), ec);
        maya::exec::ModuleCheckOptions dopt;
        dopt.backend_probe = path_u8(pack_dir_bad);
        const auto dbp = maya::exec::run_functional_backend_probe(dopt);
        require(!dbp.ok && dbp.error.find("non-regular") != std::string::npos,
                "H2/P0-05: non-regular child inside backend pack directory fails closed");
    }
#endif
#ifdef Q4_P5B_PACK_STALE_BUILD
    {
        // P0-04: Stale build_id pack staged in installed layout FAILS default installed probe,
        //        PASSES ONLY with explicit diagnostic override (installed_certified=false)!
        const fs::path st_stale = stage_installed_pack(td, "st_stale", "cuda12", Q4_P5B_PACK_STALE_BUILD);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st_stale);
        const auto bp_inst = maya::exec::run_functional_backend_probe(opt);
        require(!bp_inst.ok && !bp_inst.installed_certified &&
                bp_inst.error.find("build_id_mismatch") != std::string::npos,
                "H2/P0-04: stale build_id fails default installed functional probe (pins Q4_PACK_BUILD)");
        // P0-04: allow_pack_v1=true MUST NOT weaken v2 build_id pin!
        {
            maya::exec::ModuleCheckOptions v1_opt = opt;
            v1_opt.allow_pack_v1 = true;
            const auto bp_v1_stale = maya::exec::run_functional_backend_probe(v1_opt);
            require(!bp_v1_stale.ok && !bp_v1_stale.installed_certified &&
                    bp_v1_stale.error.find("build_id_mismatch") != std::string::npos,
                    "H2/P0-04: allow_pack_v1 NEVER drops Q4_PACK_BUILD pin on stale v2 pack");
        }
        opt.allow_diagnostic_override = true;
        const auto bp_diag = maya::exec::run_functional_backend_probe(opt);
        require(bp_diag.ok && bp_diag.certification_mode == "diagnostic" && !bp_diag.installed_certified &&
                bp_diag.build_id == "p5b-stale-build-old",
                "H2/P0-04: stale build_id passes ONLY with explicit diagnostic override (installed_certified=false)");
    }
#endif
#ifdef Q4_P5B_PACK_BAD_MATH
    {
        const fs::path st = stage_installed_pack(td, "st_badmath", "cuda12", Q4_P5B_PACK_BAD_MATH);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.compare_ok && bp.error.find("arithmetic mismatch") != std::string::npos,
                "H2: planted arithmetic error fails functional backend probe");
    }
#endif
#ifdef Q4_P5B_PACK_CPU_FALLBACK
    {
        const fs::path st = stage_installed_pack(td, "st_cpufb", "cuda12", Q4_P5B_PACK_CPU_FALLBACK);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.physical_id_verified && bp.error.find("fell back to CPU") != std::string::npos,
                "H2/P0-06: GPU pack falling back to CPU is rejected with physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_WRONG_VENDOR
    {
        // P1-08: Uses platform-valid HIP pack ID ("hip-win" on Windows, "hip-rocm7" on Linux)
        // so Windows reaches the device-backend mismatch assertion cleanly!
        const fs::path st = stage_installed_pack(td, "st_wrongvend", kHostHipPackId, Q4_P5B_PACK_WRONG_VENDOR);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.physical_id_verified && bp.error.find("wrong device backend") != std::string::npos,
                "H2/P0-06/P1-08: wrong device backend mismatch rejected cleanly on host platform with physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_WRONG_OS_HIP
    {
        // P1-08: Separate invalid-OS installed pack ID check ("hip-win" on Linux / "hip-rocm7" on Windows)!
        const fs::path st = stage_installed_pack(td, "st_wrongoship", kWrongOsHipPackId, Q4_P5B_PACK_WRONG_OS_HIP);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && bp.error.find("pack_id_mismatch") != std::string::npos,
                "H2/P1-08: wrong-OS HIP installed pack ID rejected separately as invalid installed pack ID");
    }
#endif
#ifdef Q4_P5B_PACK_V1_ONLY
    {
        const fs::path st = stage_installed_pack(td, "st_v1only", "cuda12", Q4_P5B_PACK_V1_ONLY);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.allow_pack_v1 = false;
        require(!maya::exec::run_functional_backend_probe(opt).ok,
                "H2: v1-only pack rejected when allow_pack_v1=false");
        opt.allow_pack_v1 = true;
        const auto bp_v1 = maya::exec::run_functional_backend_probe(opt);
        require(bp_v1.ok && bp_v1.certification_mode == "diagnostic" && !bp_v1.installed_certified,
                "H2/P0-04: v1-only pack permitted only in diagnostic mode when explicitly allowed");
    }
#endif
#ifdef Q4_P5B_PACK_BAD_ABI
    {
        const fs::path st = stage_installed_pack(td, "st_badabi", "cuda12", Q4_P5B_PACK_BAD_ABI);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        require(!maya::exec::run_functional_backend_probe(opt).ok, "H2: bad pack ABI major rejected");
    }
#endif
#ifdef Q4_P5B_PACK_ZERO_DEVICES
    {
        const fs::path st = stage_installed_pack(td, "st_zerodev", "cuda12", Q4_P5B_PACK_ZERO_DEVICES);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && bp.error.find("zero devices") != std::string::npos,
                "H2/P0-06: zero-device pack fails closed");
    }
#endif
#ifdef Q4_P5B_PACK_POST_CREATE_SWAP
    {
        const fs::path st = stage_installed_pack(td, "st_postswap", "cuda12", Q4_P5B_PACK_POST_CREATE_SWAP);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.physical_id_verified && bp.error.find("post-create") != std::string::npos,
                "H2/P0-06: post-create ops->info device substitution caught and reports physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_BAD_ABI_MINOR
    {
        const fs::path st = stage_installed_pack(td, "st_badminor", "cuda12", Q4_P5B_PACK_BAD_ABI_MINOR);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.allow_pack_v1 = false;
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && bp.error.find("abi_minor_too_old") != std::string::npos,
                "H2/P0-04: v2 pack with ABI minor 0 rejected under default min_abi_minor=1");
        // P0-04: --allow-pack-v1 MUST NOT lower v2 min_abi_minor!
        opt.allow_pack_v1 = true;
        const auto bp2 = maya::exec::run_functional_backend_probe(opt);
        require(!bp2.ok && bp2.error.find("abi_minor_too_old") != std::string::npos,
                "H2/P0-04: v2 pack with ABI minor 0 STILL rejected when allow_pack_v1=true");
    }
#endif
#ifdef Q4_P5B_PACK_REAL_ENUM
    {
        const fs::path st = stage_installed_pack(td, "st_realenum", "cuda12", Q4_P5B_PACK_REAL_ENUM);
        // N-P0-01: Real CUDA/HIP contract (empty pci/arch in probe, populated in ops->info) MUST PASS!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.installed_packs_root_override = path_u8(st.parent_path().parent_path());
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && !bp.installed_certified && bp.certification_mode == "staged" &&
                bp.physical_id_verified && bp.device_physical_id == "0000:01:00.0" &&
                bp.device_arch == "sm_120",
                "H2/N-P0-01: real CUDA/HIP empty-enum + populated ops->info contract passes with physical_id_verified=true");
        opt.expected_device_id = "0000:01:00.0";
        require(maya::exec::run_functional_backend_probe(opt).ok,
                "H2/N-P0-01: --expected-device-id matches live ops->info when enum left pci empty");
        opt.expected_device_id = "0000:ff:00.0";
        const auto bp_mis = maya::exec::run_functional_backend_probe(opt);
        require(!bp_mis.ok && !bp_mis.physical_id_verified,
                "H2/N-P0-01/P0-06: mismatched --expected-device-id fails against live ops->info with physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_NO_PCI_SYCL
    {
        const fs::path st = stage_installed_pack(td, "st_sycl", "sycl", Q4_P5B_PACK_NO_PCI_SYCL);
        // P0-06: SYCL/emulated device with no PCI reports physical_id_verified=false, and FAILS if expected_device_id requested!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && !bp.physical_id_verified && bp.device_physical_id.empty() &&
                maya::exec::backend_probe_to_json(bp).find("\"physical_id_verified\": false") != std::string::npos,
                "H2/P0-06: SYCL no-PCI pack passes unpinned and explicitly reports physical_id_verified=false");
        opt.expected_device_id = "0000:01:00.0";
        require(!maya::exec::run_functional_backend_probe(opt).ok,
                "H2/P0-06: SYCL no-PCI pack fails closed when expected_device_id is requested");
    }
#endif
#ifdef Q4_P5B_PACK_FIXTURE_ID
    {
        // P0-04: Non-installed fixture pack ID ("cuda-cu12") rejected by default installed policy, allowed only in diagnostic fixture mode!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = Q4_P5B_PACK_FIXTURE_ID;
        opt.allow_fixture_pack_id = false;
        require(!maya::exec::run_functional_backend_probe(opt).ok,
                "H2/P0-04: fixture pack ID 'cuda-cu12' rejected under default installed policy");
        {
            maya::exec::ModuleCheckOptions v1_fx = opt;
            v1_fx.allow_pack_v1 = true;
            require(!maya::exec::run_functional_backend_probe(v1_fx).ok,
                    "H2/P0-04: allow_pack_v1 NEVER drops installed-ID or layout pins on non-installed v2 pack");
        }
        opt.allow_fixture_pack_id = true;
        const auto bp_fx = maya::exec::run_functional_backend_probe(opt);
        require(bp_fx.ok && bp_fx.certification_mode == "diagnostic" && !bp_fx.installed_certified,
                "H2/P0-04: fixture pack ID 'cuda-cu12' accepted only with explicit allow_fixture_pack_id=true (diagnostic mode)");
    }
#endif
#ifdef Q4_P5B_PACK_EMPTY_VENDOR
    {
        const fs::path st = stage_installed_pack(td, "st_emptyvend", "cuda12", Q4_P5B_PACK_EMPTY_VENDOR);
        // P0-04: Empty vendor on v2 pack MUST FAIL (never silently inferred from pack_id)!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        require(!maya::exec::run_functional_backend_probe(opt).ok,
                "H2/P0-04: empty vendor on v2 pack fails closed without silent inference");
    }
#endif
#ifdef Q4_P5B_PACK_MULTI_EMPTY_ENUM
    {
        const fs::path st = stage_installed_pack(td, "st_multiemp", "cuda12", Q4_P5B_PACK_MULTI_EMPTY_ENUM);
        // N-P0-01 + P0-06: Multi-device empty-enum-PCI pack selects device 1 via live ops->info for expected_device_id!
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.expected_device_id = "0000:81:00.0";
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && bp.physical_id_verified && bp.device_physical_id == "0000:81:00.0" &&
                bp.device_name == "Mock RTX 5090 B",
                "H2/N-P0-01/P0-06: multi-device empty-enum pack locates exact expected_device_id via live ops->info");
    }
#endif
#ifdef Q4_P5B_PACK_MIXED_PCI_MULTI
    {
        // R3-P1-01: Mixed populated-PCI (dev 0) + empty-PCI (dev 1, dev 2) multi-device pack!
        const fs::path st = stage_installed_pack(td, "st_mixedpci", "cuda12", Q4_P5B_PACK_MIXED_PCI_MULTI);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        // (a) Target empty-PCI dev 1 despite populated dev 0!
        opt.expected_device_id = "0000:81:00.0";
        const auto bp1 = maya::exec::run_functional_backend_probe(opt);
        require(bp1.ok && bp1.physical_id_verified && bp1.device_physical_id == "0000:81:00.0",
                "H2/R3-P1-01: mixed-PCI list retains empty-PCI dev 1 despite populated dev 0");
        // (b) Target empty-PCI dev 2 (continues past nonmatching live PCI on dev 1)!
        opt.expected_device_id = "0000:82:00.0";
        const auto bp2 = maya::exec::run_functional_backend_probe(opt);
        require(bp2.ok && bp2.physical_id_verified && bp2.device_physical_id == "0000:82:00.0",
                "H2/R3-P1-01: mixed-PCI list continues past nonmatching live dev 1 to match dev 2");
        // (c) Unpinned continues past failing create() on dev 0 to succeed on dev 1!
        opt.expected_device_id.clear();
        opt.expected_device_index = -1;
        const auto bp3 = maya::exec::run_functional_backend_probe(opt);
        require(bp3.ok && bp3.physical_id_verified && bp3.device_physical_id == "0000:81:00.0",
                "H2/R3-P1-01: unpinned probe continues past failing candidate 0 to succeed on dev 1");
        // (d) Preserves index constraint: matching index 1 passes, conflicting index 2 fails!
        opt.expected_device_id = "0000:81:00.0";
        opt.expected_device_index = 1;
        require(maya::exec::run_functional_backend_probe(opt).ok,
                "H2/R3-P1-01: matching index + expected_device_id succeeds on mixed-PCI pack");
        opt.expected_device_index = 2;
        const auto bp_bad = maya::exec::run_functional_backend_probe(opt);
        require(!bp_bad.ok && !bp_bad.physical_id_verified,
                "H2/R3-P1-01: conflicting index constraint rejected cleanly with physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_EMPTY_ENUM_LOCAL0
    {
        // P0-06: Empty enum PCI + index pin ONLY (--gpus 1) + live context local index 0 MUST report physical_id_verified=false!
        const fs::path st = stage_installed_pack(td, "st_local0", "cuda12", Q4_P5B_PACK_EMPTY_ENUM_LOCAL0);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.expected_device_index = 1;
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && !bp.physical_id_verified && bp.device_physical_id == "0000:81:00.0",
                "H2/P0-06: empty enum PCI + index-only pin with local live index 0 reports physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_EMPTY_ENUM_NONZERO
    {
        // P0-06: Empty enum PCI + index pin ONLY (--gpus 1) + matching nonzero live index 1 STILL reports physical_id_verified=false!
        const fs::path st = stage_installed_pack(td, "st_nonzero", "cuda12", Q4_P5B_PACK_EMPTY_ENUM_NONZERO);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.expected_device_index = 1;
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && !bp.physical_id_verified && bp.device_physical_id == "0000:81:00.0",
                "H2/P0-06: empty enum PCI + index-only pin with matching nonzero live index 1 keeps ok=true and physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_EMPTY_ENUM_CONFLICT
    {
        // P0-06: Contradicting nonzero live index 2 when --gpus 1 requested MUST FAIL!
        const fs::path st = stage_installed_pack(td, "st_conflict", "cuda12", Q4_P5B_PACK_EMPTY_ENUM_CONFLICT);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.expected_device_index = 1;
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.physical_id_verified,
                "H2/P0-06: contradicting nonzero live index 2 vs requested --gpus 1 fails closed");
    }
#endif
#ifdef Q4_P5B_PACK_EMPTY_ENUM_UNKNOWN
    {
        // P0-06: Unknown negative live index -1 with empty enum PCI keeps ok=true and physical_id_verified=false!
        const fs::path st = stage_installed_pack(td, "st_unknown", "cuda12", Q4_P5B_PACK_EMPTY_ENUM_UNKNOWN);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        opt.expected_device_index = 1;
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(bp.ok && !bp.physical_id_verified && bp.device_physical_id == "0000:81:00.0",
                "H2/P0-06: empty enum PCI + index-only pin with unknown live index -1 keeps ok=true and physical_id_verified=false");
    }
#endif
#ifdef Q4_P5B_PACK_SKIP_ZERO_LANE
    {
        const fs::path st = stage_installed_pack(td, "st_skipzero", "cuda12", Q4_P5B_PACK_SKIP_ZERO_LANE);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.compare_ok && bp.error.find("non-finite") != std::string::npos,
                "H2/P2-01: unwritten zero-result lane (index 31) caught by NaN output sentinel");
    }
#endif
#ifdef Q4_P5B_PACK_TEARDOWN_FAIL
    {
        const fs::path st = stage_installed_pack(td, "st_teardown", "cuda12", Q4_P5B_PACK_TEARDOWN_FAIL);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && !bp.teardown_ok && bp.error.find("release failed") != std::string::npos,
                "H2/P0-06: teardown release error fails probe");
    }
#endif
#ifdef Q4_P5B_PACK_WRONG_TOPOLOGY
    {
        const fs::path st = stage_installed_pack(td, "st_wrongtopo", "cuda12", Q4_P5B_PACK_WRONG_TOPOLOGY);
        maya::exec::ModuleCheckOptions opt;
        opt.backend_probe = path_u8(st);
        const auto bp = maya::exec::run_functional_backend_probe(opt);
        require(!bp.ok && bp.error.find("topology mismatch") != std::string::npos,
                "H2/P0-06: context reporting 2 devices for 1-device request fails topology check");
    }
#endif

    // 4. Live CLI tests with ACTUAL parsed JSON output (P0-02, P0-05, P1-08)!
#if !defined(_WIN32) && defined(Q4_CORE_CLI_BIN)
    {
        // 4a. --module-check "" (explicit empty arg) MUST FAIL with exit 2 (P0-05)!
        const auto r_empty = run_cli_capture(td, "empty_mc", "--module-check \"\"");
        require(r_empty.exit_code == 2, "H2 CLI/P0-05: --module-check \"\" exits 2 (never treats as omitted)");

        // 4b. --expected-module without <dir> MUST FAIL with exit 2 (P0-05)!
        const auto r_exp_nodir = run_cli_capture(td, "exp_nodir", "--module-check --expected-module ik2");
        require(r_exp_nodir.exit_code == 2, "H2 CLI/P0-05: --expected-module without <dir> exits 2");

        // 4c. Conflicting modes (--module-check --backends) and parse errors BEFORE --help/--version/--licence/--check-file (P0-05)!
        const auto r_conflict = run_cli_capture(td, "conflict_mc", "--module-check --backends");
        require(r_conflict.exit_code == 2, "H2 CLI/P0-05: conflicting --module-check --backends exits 2");
        const auto r_bad_help = run_cli_capture(td, "bad_help", "--unknown-flag-xyz --help");
        require(r_bad_help.exit_code == 2, "H2 CLI/P0-05: parse error beats --help shortcut (exits 2)");
        const auto r_bad_ver = run_cli_capture(td, "bad_ver", "--module-check \"\" --version");
        require(r_bad_ver.exit_code == 2, "H2 CLI/P0-05: empty --module-check beats --version shortcut (exits 2)");
        const auto r_cf_conf = run_cli_capture(td, "cf_conf", "--check-file --module-check");
        require(r_cf_conf.exit_code == 2, "H2 CLI/P0-05: --check-file conflict checked before dispatch (exits 2)");

        // 4c-bis. P0-05 R4/R5 CLI parsing (pre-help, short-option value guards, pre-discovery conflict checks!):
        require(run_cli_capture(td, "cf_help_bad", "--check-file --help --bad").exit_code == 2,
                "H2 CLI/P0-05: --check-file --help --bad parses all args before --help (exits 2)");
        require(run_cli_capture(td, "val_opt", "--model --serve").exit_code == 2,
                "H2 CLI/P0-05: value reader refuses consuming --serve option as --model value (exits 2)");
        require(run_cli_capture(td, "short_val_help", "--model -m --help").exit_code == 2,
                "H2 CLI/P0-05: --model -m --help rejects short option as value BEFORE --help (exits 2)");
        require(run_cli_capture(td, "cf_short_h", "--check-file --manifest -h --help").exit_code == 2,
                "H2 CLI/P0-05: --check-file --manifest -h --help rejects short -h BEFORE --help (exits 2)");
        require(run_cli_capture(td, "serve_info_conf", "--serve --info").exit_code == 2,
                "H2 CLI/P0-05: conflicting --serve --info exits 2 upfront");
        require(run_cli_capture(td, "inspect_miss_help", "--inspect --help").exit_code == 2,
                "H2 CLI/P0-05: missing --inspect target rejected BEFORE --help (exits 2)");
        require(run_cli_capture(td, "cpu_diag_cli", "--backend-probe cpu --diagnostic-pack-probe --json").exit_code != 0,
                "H2 CLI/P0-04: --backend-probe cpu --diagnostic-pack-probe exits non-zero");
        require(run_cli_capture(td, "stray_ep", "--expected-pack cuda12 --info").exit_code == 2,
                "H2 CLI/P0-05: stray --expected-pack without --backend-probe exits 2");
        require(run_cli_capture(td, "stray_ev", "--expected-vendor cuda --info").exit_code == 2,
                "H2 CLI/P0-05: stray --expected-vendor without --backend-probe exits 2");
        require(run_cli_capture(td, "stray_eb", "--expected-build-id b1 --info").exit_code == 2,
                "H2 CLI/P0-05: stray --expected-build-id without --backend-probe exits 2");
        require(run_cli_capture(td, "stray_diag", "--diagnostic-pack-probe --info").exit_code == 2,
                "H2 CLI/P0-05: stray --diagnostic-pack-probe without --backend-probe exits 2");
        require(run_cli_capture(td, "incompat_be_ins", "--backends --inspect /tmp/nope.gguf").exit_code == 2,
                "H2 CLI/P0-02: incompatible --backends --inspect exits 2 upfront");
        require(run_cli_capture(td, "incompat_pr_pl", "--probe --plan glm53").exit_code == 2,
                "H2 CLI/P0-02: incompatible --probe --plan exits 2 upfront");
        require(run_cli_capture(td, "incompat_ls_ins", "--list --inspect /tmp/nope.gguf").exit_code == 2,
                "H2 CLI/P0-02: incompatible --list --inspect exits 2 upfront");
        require(run_cli_capture(td, "par_auto_req_mtp", "--parallel 2 --drafting auto --require-mtp").exit_code == 2,
                "H2 CLI/P1-05: contradictory --parallel 2 --drafting auto --require-mtp exits 2 upfront");

        // P0-06 CLI CPU incompatible pin checks:
        {
            const auto r_cpu_g1 = run_cli_capture(td, "cpu_g1", "--backend-probe cpu --gpus 1 --json");
            require(r_cpu_g1.exit_code == 1 &&
                    r_cpu_g1.stdout_text.find("\"physical_id_verified\": false") != std::string::npos,
                    "H2 CLI/P0-06: --backend-probe cpu --gpus 1 exits 1 with physical_id_verified=false");
            const auto r_cpu_id = run_cli_capture(td, "cpu_id1", "--backend-probe cpu --expected-device-id cpu:1 --json");
            require(r_cpu_id.exit_code == 1 &&
                    r_cpu_id.stdout_text.find("\"physical_id_verified\": false") != std::string::npos,
                    "H2 CLI/P0-06: --backend-probe cpu --expected-device-id cpu:1 exits 1 with physical_id_verified=false");
        }

        // 4d. --module-check --backend-probe cpu --json exits 0 and parses valid JSON with ok=true!
        const auto r_cpu = run_cli_capture(td, "mc_cpu", "--module-check --backend-probe cpu --json");
        require(r_cpu.exit_code == 0, "H2 CLI: --module-check --backend-probe cpu exits 0");
        const auto j_cpu = q4::fitq_parse_json(r_cpu.stdout_text.data(), r_cpu.stdout_text.size(), "cli_mc_cpu");
        require(j_cpu.is_obj() && j_cpu.get("ok") && j_cpu.get("ok")->b &&
                j_cpu.get("backend_probe") && j_cpu.get("backend_probe")->get("ok") &&
                j_cpu.get("backend_probe")->get("ok")->b &&
                j_cpu.get("backend_probe")->get("physical_id_verified") &&
                j_cpu.get("backend_probe")->get("physical_id_verified")->b,
                "H2 CLI: parsed JSON confirms ok=true & physical_id_verified=true for built-in inventory + CPU probe");

#if defined(Q4_PROD_STAGE_MODELS) && defined(Q4_P5B_MOD_BUILD_ID)
        {
            // R4-P0-01 (A23): CLI pin of BOTH unpinned full-stage (6 rows) AND single-module dir (1 row)!
            const auto r_full = run_cli_capture(
                td, "mc_a23_full", "--module-check \"" + std::string(Q4_PROD_STAGE_MODELS) + "\" --json");
            require(r_full.exit_code == 0, "H2 CLI/R4-P0-01: unpinned full-stage --module-check exits 0");
            const auto j_full = q4::fitq_parse_json(r_full.stdout_text.data(), r_full.stdout_text.size(), "a23_full");
            require(j_full.is_obj() && j_full.get("ok") && j_full.get("ok")->b &&
                    j_full.get("modules") && j_full.get("modules")->is_arr() && j_full.get("modules")->arr.size() == 6u,
                    "H2 CLI/R4-P0-01: full-stage --module-check JSON emits ok=true with all 6 modules");

            const fs::path ik2_dir = fs::path(Q4_PROD_STAGE_MODELS) / "ik2";
            const auto r_one = run_cli_capture(
                td, "mc_a23_one",
                "--module-check \"" + path_u8(ik2_dir) + "\" --expected-module ik2 --json");
            require(r_one.exit_code == 0, "H2 CLI/R4-P0-01: direct single-module --module-check --expected-module ik2 exits 0");
            const auto j_one = q4::fitq_parse_json(r_one.stdout_text.data(), r_one.stdout_text.size(), "a23_one");
            require(j_one.is_obj() && j_one.get("ok") && j_one.get("ok")->b &&
                    j_one.get("modules") && j_one.get("modules")->is_arr() && j_one.get("modules")->arr.size() == 1u,
                    "H2 CLI/R4-P0-01: direct single-module --module-check JSON emits ok=true with 1 row");

            const auto r_bid_ok = run_cli_capture(
                td, "mc_bid_ok",
                "--module-check \"" + std::string(Q4_PROD_STAGE_MODELS) +
                    "\" --expected-module-build-id \"" + std::string(Q4_P5B_MOD_BUILD_ID) + "\" --json");
            require(r_bid_ok.exit_code == 0, "H2 CLI/P0-05: --expected-module-build-id passes on matching stage");
            const auto r_bid_bad = run_cli_capture(
                td, "mc_bid_bad",
                "--module-check \"" + std::string(Q4_PROD_STAGE_MODELS) +
                    "\" --expected-module-build-id wrong-build-999 --json");
            require(r_bid_bad.exit_code == 1, "H2 CLI/P0-05: mismatched --expected-module-build-id exits 1");
        }
#endif

        // 4e. --inspect on retired ling3_2 exits NON-ZERO (exit 1) and JSON emits module:null (P0-02)!
        MiniGguf g_ret;
        g_ret.add_str("general.architecture", "ling3_2");
        g_ret.add_f32("token_embd.weight", {4, 4});
        const fs::path p_ret = td.path / "cli_ling32.gguf";
        g_ret.write(p_ret);
        const auto r_ins_ret = run_cli_capture(td, "ins_ling", "--inspect \"" + path_u8(p_ret) + "\"");
        require(r_ins_ret.exit_code == 1, "H1 CLI/P0-02: --inspect on retired ling3_2 exits non-zero (1)");
        const auto j_ins = q4::fitq_parse_json(r_ins_ret.stdout_text.data(), r_ins_ret.stdout_text.size(), "cli_ins");
        require(j_ins.is_obj() && j_ins.get("module") && j_ins.get("module")->is_null(),
                "H1 CLI/P0-02: --inspect JSON emits module:null on rejected identity");

        // 4f. --plan glm53 --model <retired ling3_2> rejects BEFORE backend discovery with exit 2 (P0-02)!
        const auto r_plan_bad = run_cli_capture(td, "plan_bad", "--plan glm53 --model \"" + path_u8(p_ret) + "\"");
        require(r_plan_bad.exit_code == 2, "H1 CLI/P0-02: --plan with explicit ID still validates supplied --model");

        // 4g. P0-01 + P0-02 + R4-P2-01 + P2-02:
        //     (1) Shipping maya-core NEVER opens MAYA_TEST_DISCOVER_PACKS_LOG (R4-P2-01)!
        //     (2) Dedicated test-only traced CLI (Q4_P5B_TRACED_CLI_BIN) positively emits observer_armed=1
        //         and exact discover_packs_total=N even when N=0!
        //     (3) Modular identity-positive bind-failure test runs WITH a real working modules/ stage
        //         and asserts the SPECIFIC missing-tensor binder error AND discover_packs_total=0 (P2-02)!
        {
            const fs::path iso_dir = td.path / "isolated_cli";
            std::error_code ec;
            fs::create_directories(iso_dir / "packs" / "cuda12", ec);
            const fs::path iso_bin = iso_dir / "maya-core";
            fs::copy_file(path_from_utf8(Q4_CORE_CLI_BIN), iso_bin, ec);
#ifdef Q4_P5B_TRACED_CLI_BIN
            const fs::path iso_traced_bin = iso_dir / "q4_p5b_traced_cli";
            fs::copy_file(path_from_utf8(Q4_P5B_TRACED_CLI_BIN), iso_traced_bin, ec);
#else
            const fs::path iso_traced_bin = iso_bin;
#endif
#ifdef Q4_P5B_PACK_GOOD
            // Positive control: REAL valid installed cuda12 pack matching Q4_PACK_BUILD!
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                          iso_dir / "packs" / "cuda12" / (std::string("maya-backend-cuda12") + maya::loader::suffix), ec);
#endif
            // R4-P2-01: Shipping maya-core MUST ignore MAYA_TEST_DISCOVER_PACKS_LOG completely!
            {
                const fs::path ship_log = td.path / "dp_trace_shipping_must_not_exist.log";
                fs::remove(ship_log, ec);
                const auto r_ship = run_cli_bin_capture_env(
                    td, iso_bin, "iso_packs_shipping",
                    "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(ship_log) + "\"",
                    "--packs");
                require(r_ship.exit_code == 0 && !fs::exists(ship_log),
                        "H2 CLI/R4-P2-01: shipping maya-core NEVER opens MAYA_TEST_DISCOVER_PACKS_LOG");
            }
            // Positive control on traced CLI: --packs invokes discover_packs() exactly once and loads cuda12!
            {
                const fs::path dp_log = td.path / "dp_trace_positive.log";
                fs::remove(dp_log, ec);
                const auto r_packs = run_cli_bin_capture_env(
                    td, iso_traced_bin, "iso_packs_pos",
                    "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(dp_log) + "\"",
                    "--packs");
                const std::string log_txt = read_all_bytes(dp_log);
                require(r_packs.exit_code == 0 && check_trace_dp_exact(log_txt, 1),
                        "H2 CLI/R4-P2-01/P2-02: traced CLI positive control confirms exact observer_armed=1 & discover_packs_total=1");
                mark_control_ran("P2-02a-exact-dp-parse");
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0 && defined(Q4_P5B_PACK_GOOD)
                require((r_packs.stdout_text + r_packs.stderr_text).find("cuda12") != std::string::npos,
                        "H2 CLI/P2-02: positive control confirms isolated modular --packs loads real staged cuda12 pack");
#endif
            }

            // Build an identity-positive ik2 bind-failure fixture AND a valid Qwen4 fixture for CLI checks!
            const fs::path p_ik2_bind_fail = td.path / "iso_ik2_bind_fail.gguf";
            {
                MiniGguf g;
                constexpr uint32_t E = 2304, H = 24, KVH = 4, HD = 96, NE = 128, FF = 32, V = 32, REL = 16, EXT = 16;
                g.add_str("general.architecture", "inkling2_loop");
                g.add_u32("inkling2_loop.block_count", 24);
                g.add_u32("inkling2_loop.embedding_length", E);
                g.add_u32("inkling2_loop.attention.head_count", H);
                g.add_u32("inkling2_loop.attention.head_count_kv", KVH);
                g.add_u32("inkling2_loop.attention.key_length", HD);
                g.add_u32("inkling2_loop.expert_count", NE);
                g.add_u32("inkling2_loop.expert_used_count", 8);
                g.add_u32("inkling2_loop.feed_forward_length", FF);
                g.add_u32("inkling2_loop.vocab_size", V);
                g.add_u32("inkling2_loop.attention.relative_length", REL);
                g.add_u32("inkling2_loop.attention.relative_extent", EXT);
                g.add_u32("inkling2_loop.loop_count", 3);
                g.add_u32("inkling2_loop.loop.core_start", 6);
                g.add_u32("inkling2_loop.loop.core_end", 18);
                g.add_f32("token_embd.weight", {E, V});
                g.add_f32("output_norm.weight", {E});
                for (uint32_t i = 0; i < 24; ++i) {
                    const std::string p = "blk." + std::to_string(i) + ".";
                    g.add_f32(p + "attn_norm.weight", {E});
                    g.add_f32(p + "ffn_norm.weight", {E});
                    g.add_q4_0(p + "attn_q.weight", {E, H * HD});
                    g.add_q4_0(p + "attn_k.weight", {E, KVH * HD});
                    g.add_q4_0(p + "attn_v.weight", {E, KVH * HD});
                    g.add_q4_0(p + "attn_output.weight", {H * HD, E});
                    g.add_q4_0(p + "attn_gate.weight", {E, H * HD});
                    g.add_q4_0(p + "attn_rel.weight", {E, H * REL});
                    g.add_f32(p + "attn_rel_bias.weight", {REL, EXT});
                    g.add_f32(p + "attn_sink_proj.weight", {E, H});
                    g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                    g.add_f32(p + "exp_probs_b.bias", {NE});
                    g.add_q4_0(p + "ffn_gate_exps.weight", {E, FF, NE});
                    g.add_q4_0(p + "ffn_up_exps.weight", {E, FF, NE});
                    if (i > 0) g.add_q4_0(p + "ffn_down_exps.weight", {FF, E, NE});
                }
                g.write(p_ik2_bind_fail, true);
            }
            const fs::path p_qwen4_ok = td.path / "iso_qwen4_ok.gguf";
            {
                MiniGguf g;
                constexpr uint32_t E = 64, HC = 2, HC_DIM = E * HC, HC_LR = 8;
                constexpr uint32_t H = 2, KVH = 1, HD = 32, NROT = 16, NE = 4, V = 32;
                constexpr uint32_t FF = 32, SHFF = 32, SC = 4, SS = 16, SDT = 2, SGRP = 1;
                constexpr uint32_t SINNER = SS * SDT, KDIM = SS * SGRP, CDIM = 2 * KDIM + SINNER;
                constexpr uint32_t IH = 2, ID = 16, ITOP = 8;
                g.add_str("general.architecture", "qwen4exp");
                g.add_str("tokenizer.ggml.pre", "qwen4");
                g.add_u32("qwen4exp.vocab_size", V);
                g.add_u32("qwen4exp.block_count", 2);
                g.add_u32("qwen4exp.context_length", 256);
                g.add_u32("qwen4exp.embedding_length", E);
                g.add_f32_kv("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
                g.add_u32("qwen4exp.attention.head_count", H);
                g.add_u32("qwen4exp.attention.head_count_kv", KVH);
                g.add_u32("qwen4exp.attention.key_length", HD);
                g.add_u32("qwen4exp.attention.value_length", HD);
                g.add_u32("qwen4exp.expert_count", NE);
                g.add_u32("qwen4exp.expert_used_count", 2);
                g.add_u32("qwen4exp.expert_feed_forward_length", FF);
                g.add_u32("qwen4exp.expert_shared_feed_forward_length", SHFF);
                g.add_u32("qwen4exp.rope.dimension_count", NROT);
                g.add_u32_arr("qwen4exp.rope.dimension_sections", {4, 2, 2, 0});
                g.add_f32_kv("qwen4exp.rope.freq_base", 1000000.0f);
                g.add_u32("qwen4exp.hyper_connection.count", HC);
                g.add_u32("qwen4exp.hyper_connection.low_rank", HC_LR);
                g.add_u32("qwen4exp.ssm.conv_kernel", SC);
                g.add_u32("qwen4exp.ssm.inner_size", SINNER);
                g.add_u32("qwen4exp.ssm.state_size", SS);
                g.add_u32("qwen4exp.ssm.time_step_rank", SDT);
                g.add_u32("qwen4exp.ssm.group_count", SGRP);
                g.add_u32("qwen4exp.attention.indexer.head_count", IH);
                g.add_u32("qwen4exp.attention.indexer.key_length", ID);
                g.add_u32("qwen4exp.attention.indexer.top_k", ITOP);
                g.add_u32_arr("qwen4exp.attention.compress_ratios", {0, 4});
                g.add_u32_arr("qwen4exp.attention.recurrent_layers", {1, 0});
                g.add_str_arr("tokenizer.ggml.tokens", std::vector<std::string>(V, "t"));
                g.add_f32("token_embd.weight", {E, V});
                g.add_f32("output.weight", {E, V});
                g.add_f32("output_hc_norm.weight", {E, HC});
                g.add_f32("output_hc_down.weight", {HC_DIM, HC_LR});
                g.add_f32("output_hc_up.weight", {HC_LR, HC_DIM});
                const int64_t nq = static_cast<int64_t>(H) * HD;
                const int64_t nkv = static_cast<int64_t>(KVH) * HD;
                for (uint32_t l = 0; l < 2; ++l) {
                    const std::string p = "blk." + std::to_string(l) + ".";
                    g.add_f32(p + "hc_attn_norm.weight", {E, HC});
                    g.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM});
                    g.add_f32(p + "hc_attn_down_inject.weight", {HC_DIM, HC_LR + HC});
                    g.add_f32(p + "hc_ffn_norm.weight", {E, HC});
                    g.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM});
                    g.add_f32(p + "hc_ffn_down_inject.weight", {HC_DIM, HC_LR + HC});
                    if (l == 0) {
                        g.add_f32(p + "attn_qkv_gate.weight", {E, CDIM + SINNER});
                        g.add_f32(p + "ssm_conv1d.weight", {SC, CDIM});
                        g.add_f32(p + "ssm_dt.bias", {SDT});
                        g.add_f32(p + "ssm_a", {SDT});
                        g.add_f32(p + "ssm_beta_alpha.weight", {E, 2 * SDT});
                        g.add_f32(p + "ssm_norm.weight", {SS});
                        g.add_f32(p + "ssm_out.weight", {SINNER, E});
                    } else {
                        g.add_f32(p + "attn_q.weight", {E, 2 * nq});
                        g.add_f32(p + "attn_k.weight", {E, nkv});
                        g.add_f32(p + "attn_v.weight", {E, nkv});
                        g.add_f32(p + "attn_output.weight", {nq, E});
                        g.add_f32(p + "attn_q_norm.weight", {HD});
                        g.add_f32(p + "attn_k_norm.weight", {HD});
                        g.add_f32(p + "indexer.q_proj.weight", {E, IH * ID});
                        g.add_f32(p + "indexer.k_proj.weight", {E, ID});
                        g.add_f32(p + "indexer.q_norm.weight", {ID});
                        g.add_f32(p + "indexer.k_norm.weight", {ID});
                    }
                    g.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                    g.add_f32(p + "ffn_down_exps.weight", {FF, E, NE});
                    g.add_f32(p + "ffn_gate_up_exps.weight", {E, 2 * FF, NE});
                    g.add_f32(p + "ffn_gate_inp_shexp.weight", {E});
                    g.add_f32(p + "ffn_gate_shexp.weight", {E, SHFF});
                    g.add_f32(p + "ffn_up_shexp.weight", {E, SHFF});
                    g.add_f32(p + "ffn_down_shexp.weight", {SHFF, E});
                }
                g.write(p_qwen4_ok, true);
            }

            // Rejected models across --inspect, --plan, --info, --serve, --packs --verify-planted-faults,
            // AND P0-05 invalid mode/option/operand combinations in BOTH argument orders MUST exit non-zero
            // with exact observer_armed=1 & discover_packs_total=0!
            struct ZeroDpCase {
                std::string tag;
                std::string cli_args;
                int want_exit; // 0 means any non-zero, 2 means exact usage error exit 2
            };
            std::vector<ZeroDpCase> zero_dp_cases = {
                {"iso_ins_ret", "--inspect \"" + path_u8(p_ret) + "\"", 0},
                {"iso_plan_ret", "--plan glm53 --model \"" + path_u8(p_ret) + "\"", 0},
                {"iso_run_ret", "--model \"" + path_u8(p_ret) + "\" --info", 0},
                {"iso_serve_ret", "--model \"" + path_u8(p_ret) + "\" --serve", 0},
                {"iso_incompat", "--backends --inspect \"" + path_u8(p_ret) + "\"", 2},
                {"iso_packs_vpf", "--packs --verify-planted-faults", 2},
                {"iso_short_opt", "--model -m --help", 2},
                {"iso_serve_info", "--serve --info", 2},
                // P0-05: Every reported invalid combo in BOTH argument orders -> exact usage error (exit 2) + 0 discovery!
                {"p05_packs_parts_1", "--packs --parts-check", 2},
                {"p05_packs_parts_2", "--parts-check --packs", 2},
                {"p05_packs_greedy_1", "--packs --greedy", 2},
                {"p05_packs_greedy_2", "--greedy --packs", 2},
                {"p05_dflash_help_1", "--draft dflash2 --help", 2},
                {"p05_dflash_help_2", "--help --draft dflash2", 2},
                {"p05_chk_man_n_1", "--check-file --manifest -n --help", 2},
                {"p05_chk_man_n_2", "--check-file --help --manifest -n", 2},
                {"p05_chk_packs_1", "--check-file --packs", 2},
                {"p05_chk_packs_2", "--packs --check-file", 2},
                {"p05_multi_draft_1", "--mtp a.gguf --dfly2 b.gguf --help", 2},
                {"p05_multi_draft_2", "--help --dfly2 b.gguf --mtp a.gguf", 2},
                // P0-05 R7: Explicit presence bits & mode ownership in BOTH argument orders (incl. explicit defaults)!
                {"p05_packs_kvres_4_1", "--packs --kv-resident 4", 2},
                {"p05_packs_kvres_4_2", "--kv-resident 4 --packs", 2},
                {"p05_packs_kvres_0_1", "--packs --kv-resident 0", 2},
                {"p05_packs_kvres_0_2", "--kv-resident 0 --packs", 2},
                {"p05_packs_kvstr_1", "--packs --kv-streaming on", 2},
                {"p05_packs_kvstr_2", "--kv-streaming on --packs", 2},
                {"p05_packs_pfx_1", "--packs --prefix-block-tokens 32", 2},
                {"p05_packs_pfx_2", "--prefix-block-tokens 32 --packs", 2},
                {"p05_packs_topk0_1", "--packs --top-k 0", 2},
                {"p05_packs_topk0_2", "--top-k 0 --packs", 2},
                {"p05_modchk_par_1", "--module-check --parallel 2", 2},
                {"p05_modchk_par_2", "--parallel 2 --module-check", 2},
                {"p05_srv_par_reqmtp_1", "--serve --parallel 2 --require-mtp --help", 2},
                {"p05_srv_par_reqmtp_2", "--help --require-mtp --parallel 2 --serve", 2},
                {"p05_spec_nosrc_1", "--spec 3 --help", 2},
                {"p05_spec_nosrc_2", "--help --spec 3", 2},
                // P1-07 R7: --recalibrate combined with explicit unmeasured --drafting lookup/mtp rejected early!
                {"p107_recal_lkp_1", "--recalibrate --drafting lookup --help", 2},
                {"p107_recal_lkp_2", "--help --drafting lookup --recalibrate", 2},
                {"p107_recal_mtp_1", "--recalibrate --drafting mtp --help", 2},
                {"p107_recal_mtp_2", "--help --drafting mtp --recalibrate", 2},
                // P1-07: Forced remeasurement with supplied asset + parallelism rejected pre-chooser!
                {"p107_recal_par_1", "--recalibrate --parallel 2 --mtp a.gguf --serve --model \"" + path_u8(p_qwen4_ok) + "\"", 2},
                {"p107_recal_par_2", "--parallel 2 --mtp a.gguf --recalibrate --serve --model \"" + path_u8(p_qwen4_ok) + "\"", 2},
                // P0-05 R8: Mode-specific --plan ranges/KV, final KV pair compatibility, non-empty required
                // operands / consumed-digit floats, and --draft/--draft-model mode restrictions in BOTH
                // option orders WITH and WITHOUT --help -> exact exit 2 + 0 discover_packs()!
                {"p05_r8_plan_ctx0_1", "--plan hy4 --context 0", 2},
                {"p05_r8_plan_ctx0_2", "--context 0 --plan hy4", 2},
                {"p05_r8_plan_ctx0_h1", "--plan hy4 --context 0 --help", 2},
                {"p05_r8_plan_ctx0_h2", "--help --context 0 --plan hy4", 2},
                {"p05_r8_plan_par0_1", "--plan hy4 --parallel 0", 2},
                {"p05_r8_plan_par0_2", "--parallel 0 --plan hy4", 2},
                {"p05_r8_plan_par0_h1", "--plan hy4 --parallel 0 --help", 2},
                {"p05_r9_plan_par0_h2", "--help --parallel 0 --plan hy4", 2},
                {"p05_r8_plan_par9_1", "--plan hy4 --parallel 9", 2},
                {"p05_r8_plan_par9_h1", "--help --parallel 9 --plan hy4", 2},
                {"p05_r8_plan_mb_1", "--plan hy4 --model-bytes -1", 2},
                {"p05_r8_plan_mb_2", "--model-bytes -1 --plan hy4", 2},
                {"p05_r8_plan_mb_h1", "--plan hy4 --model-bytes -1 --help", 2},
                {"p05_r8_plan_mb_h2", "--help --model-bytes -1 --plan hy4", 2},
                {"p05_r8_plan_kv_1", "--plan hy4 --kv bogus", 2},
                {"p05_r8_plan_kv_2", "--kv bogus --plan hy4", 2},
                {"p05_r8_plan_kv_h1", "--plan hy4 --kv bogus --help", 2},
                {"p05_r8_plan_kv_h2", "--help --kv bogus --plan hy4", 2},
                {"p05_r8_kvpair_1", "--serve --k f16 --v q8", 2},
                {"p05_r8_kvpair_2", "--v q8 --k f16 --serve", 2},
                {"p05_r8_kvpair_h1", "--serve --k f16 --v q8 --help", 2},
                {"p05_r8_kvpair_h2", "--help --v q8 --k f16 --serve", 2},
                {"p05_r8_minp_emp_1", "--serve --spec-min-p \"\"", 2},
                {"p05_r9_minp_emp_2", "--spec-min-p \"\" --serve", 2},
                {"p05_r8_minp_emp_h1", "--serve --spec-min-p \"\" --help", 2},
                {"p05_r8_minp_emp_h2", "--help --spec-min-p \"\" --serve", 2},
                {"p05_r8_minp_dot_h1", "--serve --spec-min-p \".\" --help", 2},
                {"p05_r8_dflr_emp_1", "--serve --draft-floor \"\"", 2},
                {"p05_r9_dflr_emp_2", "--draft-floor \"\" --serve", 2},
                {"p05_r8_dflr_emp_h1", "--serve --draft-floor \"\" --help", 2},
                {"p05_r8_dflr_emp_h2", "--help --draft-floor \"\" --serve", 2},
                {"p05_r8_dflr_nan_h1", "--serve --draft-floor nan --help", 2},
                {"p05_r8_chk_man_emp_1", "--check-file --manifest \"\" --help", 2},
                {"p05_r8_chk_man_emp_2", "--check-file --help --manifest \"\"", 2},
                {"p05_r9_chk_man_emp_nh1", "--check-file --manifest \"\"", 2},
                {"p05_r9_chk_man_emp_nh2", "--manifest \"\" --check-file", 2},
                {"p05_r8_info_draft_1", "--info --draft dflash2 --draft-model a.gguf", 2},
                {"p05_r8_info_draft_2", "--draft dflash2 --draft-model a.gguf --info", 2},
                {"p05_r8_info_draft_h1", "--info --help --draft dflash2 --draft-model a.gguf", 2},
                {"p05_r8_info_draft_h2", "--draft dflash2 --draft-model a.gguf --help --info", 2},
                // P0-05 R9: Reject --plan when BOTH model path and plan ID are empty, AND reject
                // explicitly empty positional file operands on --check-file (both orders, with & without --help)!
                {"p05_r9_plan_bare", "--plan", 2},
                {"p05_r9_plan_h1", "--plan --help", 2},
                {"p05_r9_plan_h2", "--help --plan", 2},
                {"p05_r9_chk_pos_emp_1", "--check-file \"\"", 2},
                {"p05_r9_chk_pos_emp_2", "\"\" --check-file", 2},
                {"p05_r9_chk_pos_emp_h1", "--check-file \"\" --help", 2},
                {"p05_r9_chk_pos_emp_h2", "--help --check-file \"\"", 2},
            };
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
            // P0-02: Native modular Qwen4 run AND serve MUST run staged module selection BEFORE discover_packs()!
            zero_dp_cases.push_back({"iso_qwen4_nostage_info", "--model \"" + path_u8(p_qwen4_ok) + "\" --info", 0});
            zero_dp_cases.push_back({"iso_qwen4_nostage_serve", "--model \"" + path_u8(p_qwen4_ok) + "\" --serve", 0});
#endif
            for (const auto & tc : zero_dp_cases) {
                const fs::path dp_log = td.path / ("dp_trace_" + tc.tag + ".log");
                fs::remove(dp_log, ec);
                const auto r = run_cli_bin_capture_env(
                    td, iso_traced_bin, tc.tag,
                    "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(dp_log) + "\"",
                    tc.cli_args);
                const std::string log_txt = read_all_bytes(dp_log);
                const bool code_ok = (tc.want_exit == 0) ? (r.exit_code != 0) : (r.exit_code == tc.want_exit);
                require(code_ok && check_trace_dp_exact(log_txt, 0),
                        "H1 CLI/P0-02/P0-05/P1-07/R4-P2-01: rejected path exits " + std::to_string(r.exit_code) +
                            " with exact observer_armed=1 & discover_packs_total=0 (" + tc.tag + ")");
            }
            // P0-05 R9: --plan --json without ID or --model (both orders, with and without --help) MUST exit 2,
            // emit structured plan JSON error on stdout, and perform 0 pack discoveries!
            {
                const std::vector<std::pair<std::string, std::string>> plan_json_cases = {
                    {"p05_r9_plan_json_1", "--plan --json"},
                    {"p05_r9_plan_json_2", "--json --plan"},
                    {"p05_r9_plan_json_h1", "--plan --json --help"},
                    {"p05_r9_plan_json_h2", "--help --json --plan"},
                };
                for (const auto & pjc : plan_json_cases) {
                    const fs::path dp_log = td.path / ("dp_trace_" + pjc.first + ".log");
                    fs::remove(dp_log, ec);
                    const auto r = run_cli_bin_capture_env(
                        td, iso_traced_bin, pjc.first,
                        "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(dp_log) + "\"",
                        pjc.second);
                    const std::string log_txt = read_all_bytes(dp_log);
                    require(r.exit_code == 2 &&
                            check_trace_dp_exact(log_txt, 0) &&
                            r.stdout_text.find("\"fits\": false") != std::string::npos &&
                            r.stdout_text.find("\"error\":") != std::string::npos &&
                            r.stdout_text.find("--plan needs a model id or --model") != std::string::npos,
                            "H2 CLI/P0-05: targetless --plan --json exits 2 with 0 discoveries and plan JSON error (" +
                                pjc.first + "): stdout=" + r.stdout_text);
                }
            }
            // P0-05 R7: Reconcile --dfly2 A --spec 3 --help (unified validator accepts dfly2 as drafting source!).
            {
                const auto r_df_help = run_cli_bin_capture(td, iso_traced_bin, "p05_dfly2_spec_help",
                                                           "--dfly2 a.gguf --spec 3 --help");
                require(r_df_help.exit_code == 0,
                        "H2 CLI/P0-05: --dfly2 a.gguf --spec 3 --help succeeds under unified drafting predicate");
            }
            // P0-05: Keep supported --module-check + --backend-probe cpu combination working!
            {
                const auto r_combo = run_cli_bin_capture(td, iso_traced_bin, "p05_mod_bp_cpu",
                                                         "--module-check --backend-probe cpu --json");
                require(r_combo.exit_code == 0 &&
                        r_combo.stdout_text.find("\"backend_probe\"") != std::string::npos,
                        "H2 CLI/P0-05: supported --module-check + --backend-probe cpu --json succeeds");
            }
            mark_control_ran("P0-05-cli-matrix");

            // P2-02 weak control (a): Identity-positive ik2 bind-failure runs WITH a WORKING staged modules/
            // tree beside the traced CLI so Modular mode reaches the REAL binder (NOT missing stage!)
            // and asserts BOTH discover_packs_total=0 AND the specific missing-tensor binder error!
            {
                const fs::path staged_cli_dir = td.path / "staged_bind_fail_cli";
                fs::create_directories(staged_cli_dir / "packs" / "cuda12", ec);
                const fs::path staged_traced_bin = staged_cli_dir / "q4_p5b_traced_cli";
                fs::copy_file(iso_traced_bin, staged_traced_bin, fs::copy_options::overwrite_existing, ec);
#ifdef Q4_P5B_PACK_GOOD
                fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                              staged_cli_dir / "packs" / "cuda12" /
                                  (std::string("maya-backend-cuda12") + maya::loader::suffix),
                              fs::copy_options::overwrite_existing, ec);
#endif
#ifdef Q4_PROD_STAGE_MODELS
                fs::copy(fs::path(Q4_PROD_STAGE_MODELS), staged_cli_dir / "modules",
                         fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
#endif
                // P0-05 R9 positive control: valid file-only --plan --model <path> (both option orders
                // and with --help) stays valid on staged modular & monolith binaries!
                {
                    const auto r_pm1 = run_cli_bin_capture(
                        td, staged_traced_bin, "p05_r9_plan_model_only_1",
                        "--plan --model \"" + path_u8(p_qwen4_ok) + "\" --json");
                    const auto r_pm2 = run_cli_bin_capture(
                        td, staged_traced_bin, "p05_r9_plan_model_only_2",
                        "--model \"" + path_u8(p_qwen4_ok) + "\" --plan --json");
                    const auto r_pmh = run_cli_bin_capture(
                        td, staged_traced_bin, "p05_r9_plan_model_only_help",
                        "--plan --model \"" + path_u8(p_qwen4_ok) + "\" --help");
                    require(r_pm1.exit_code == 0 && r_pm1.stdout_text.find("\"model_id\": \"qwen4moe\"") != std::string::npos &&
                            r_pm2.exit_code == 0 && r_pm2.stdout_text.find("\"model_id\": \"qwen4moe\"") != std::string::npos &&
                            r_pmh.exit_code == 0,
                            "H2 CLI/P0-05: valid file-only --plan --model <path> control succeeds in both orders and with --help: " +
                                r_pm1.stderr_text + " / " + r_pm2.stderr_text);
                }
                const fs::path dp_log = td.path / "dp_trace_iso_bind_fail_staged.log";
                fs::remove(dp_log, ec);
                const auto r_bf = run_cli_bin_capture_env(
                    td, staged_traced_bin, "iso_bind_fail_staged",
                    "MAYA_TEST_DISCOVER_PACKS_LOG=\"" + path_u8(dp_log) + "\"",
                    "--model \"" + path_u8(p_ik2_bind_fail) + "\" --info");
                const std::string log_txt = read_all_bytes(dp_log);
                const std::string combined = r_bf.stdout_text + "\n" + r_bf.stderr_text;
                const bool specific_binder_err =
                    (combined.find("ffn_down_exps") != std::string::npos ||
                     combined.find("missing") != std::string::npos ||
                     combined.find("bind") != std::string::npos) &&
                    combined.find("staged modules directory") == std::string::npos;
                require(r_bf.exit_code != 0 &&
                        check_trace_dp_exact(log_txt, 0) &&
                        specific_binder_err,
                        "H1 CLI/P2-02: staged modular identity-positive bind-fail reaches real binder with exact discover_packs_total=0: " + combined);

                // R6-P1-01 + P1-05: Live one-shot CLI --require-mtp on a working Qwen4 model WITH MTP
                // succeeds for BOTH `--require-mtp --drafting mtp` AND `--require-mtp`; FAILS on a
                // Qwen4 model WITHOUT MTP; and `--drafting off` succeeds without MTP!
                const fs::path q4_with_mtp = td.path / "r6p101_qwen4_with_mtp.gguf";
                const fs::path q4_no_mtp   = td.path / "r6p101_qwen4_no_mtp.gguf";
                write_working_qwen4_gguf(q4_with_mtp, /*with_mtp=*/true);
                write_working_qwen4_gguf(q4_no_mtp, /*with_mtp=*/false);
                const auto r_mtp_exp = run_cli_bin_capture(
                    td, staged_traced_bin, "r6p101_oneshot_mtp_explicit",
                    "--model \"" + path_u8(q4_with_mtp) + "\" --backend cpu --ids 1,2 -n 1 --require-mtp --drafting mtp");
                require(r_mtp_exp.exit_code == 0,
                        "H1 CLI/R6-P1-01: one-shot --ids 1,2 --require-mtp --drafting mtp succeeds on Qwen4 with MTP: " +
                            r_mtp_exp.stderr_text);
                const auto r_mtp_auto = run_cli_bin_capture(
                    td, staged_traced_bin, "r6p101_oneshot_mtp_auto",
                    "--model \"" + path_u8(q4_with_mtp) + "\" --backend cpu --ids 1,2 -n 1 --require-mtp");
                require(r_mtp_auto.exit_code == 0,
                        "H1 CLI/R6-P1-01: one-shot --ids 1,2 --require-mtp succeeds on Qwen4 with MTP: " +
                            r_mtp_auto.stderr_text);
                const auto r_mtp_off = run_cli_bin_capture(
                    td, staged_traced_bin, "r6p101_oneshot_draft_off",
                    "--model \"" + path_u8(q4_with_mtp) + "\" --backend cpu --ids 1,2 -n 1 --drafting off");
                require(r_mtp_off.exit_code == 0,
                        "H1 CLI/P1-05: one-shot --ids 1,2 --drafting off succeeds cleanly on Qwen4: " +
                            r_mtp_off.stderr_text);
                const auto r_mtp_miss = run_cli_bin_capture(
                    td, staged_traced_bin, "r6p101_oneshot_mtp_missing",
                    "--model \"" + path_u8(q4_no_mtp) + "\" --backend cpu --ids 1,2 -n 1 --require-mtp --drafting mtp");
                require(r_mtp_miss.exit_code != 0,
                        "H1 CLI/R6-P1-01: one-shot --ids 1,2 --require-mtp --drafting mtp fails when MTP block is absent");

                // R7-P1-02: Separate --mtp <file> one-shot resolution for lookup, mtp, mtp+lookup, and off!
                // Explicit --drafting lookup MUST NOT enable MTP from supplied --mtp <file>, and native
                // statistics MUST name the actual active drafting source (never hardcoded DFlash2)!
                {
                    const fs::path sep_mtp = td.path / "r7p102_sep_mtp.gguf";
                    write_working_qwen4_gguf(sep_mtp, /*with_mtp=*/true, /*n_ctx_train=*/256u, /*mtp_only=*/true);

                    // Unit check of production one-shot resolver + stats formatter with same MTP source:
                    const auto dc_lkp = q4::resolve_non_serve_drafting_choice("lookup", true, true, false, false, 0, 0.5f);
                    const auto dc_mtp = q4::resolve_non_serve_drafting_choice("mtp", true, true, false, false, 0, 0.5f);
                    const auto dc_bth = q4::resolve_non_serve_drafting_choice("mtp+lookup", true, true, false, false, 0, 0.5f);
                    const auto dc_off = q4::resolve_non_serve_drafting_choice("off", true, true, false, false, 0, 0.5f);
                    require(!dc_lkp.mtp && dc_lkp.lookup && !dc_lkp.trained &&
                            dc_mtp.mtp && !dc_mtp.lookup && !dc_mtp.trained &&
                            dc_bth.mtp && dc_bth.lookup && !dc_bth.trained &&
                            !dc_off.mtp && !dc_off.lookup && !dc_off.trained,
                            "H1/R7-P1-02: one-shot resolver separates lookup, mtp, mtp+lookup, and off with same supplied MTP source");

                    const std::string base_cmd =
                        "--model \"" + path_u8(q4_no_mtp) + "\" --mtp \"" + path_u8(sep_mtp) +
                        "\" --backend cpu --ids 1,2,3,1,2,3 -n 4 ";
                    const auto r_lkp = run_cli_bin_capture(td, staged_traced_bin, "r7p102_oneshot_lkp", base_cmd + "--drafting lookup");
                    const auto r_mtp = run_cli_bin_capture(td, staged_traced_bin, "r7p102_oneshot_mtp", base_cmd + "--drafting mtp");
                    const auto r_bth = run_cli_bin_capture(td, staged_traced_bin, "r7p102_oneshot_both", base_cmd + "--drafting mtp+lookup");
                    const auto r_off = run_cli_bin_capture(td, staged_traced_bin, "r7p102_oneshot_off", base_cmd + "--drafting off");

                    require(r_lkp.exit_code == 0 &&
                            r_lkp.stderr_text.find("drafting (lookup):") != std::string::npos &&
                            r_lkp.stderr_text.find("DFlash2:") == std::string::npos &&
                            r_lkp.stderr_text.find("MTP block on") == std::string::npos,
                            "H1 CLI/R7-P1-02: one-shot --mtp <file> --drafting lookup enables ONLY lookup (no MTP, accurate stats): " +
                                r_lkp.stderr_text);
                    require(r_mtp.exit_code == 0 &&
                            r_mtp.stderr_text.find("drafting (mtp):") != std::string::npos &&
                            r_mtp.stderr_text.find("DFlash2:") == std::string::npos &&
                            r_mtp.stderr_text.find("MTP block on") != std::string::npos,
                            "H1 CLI/R7-P1-02: one-shot --mtp <file> --drafting mtp enables MTP and reports drafting (mtp): " +
                                r_mtp.stderr_text);
                    require(r_bth.exit_code == 0 &&
                            r_bth.stderr_text.find("drafting (mtp+lookup):") != std::string::npos &&
                            r_bth.stderr_text.find("DFlash2:") == std::string::npos &&
                            r_bth.stderr_text.find("MTP block on") != std::string::npos,
                            "H1 CLI/R7-P1-02: one-shot --mtp <file> --drafting mtp+lookup enables both and reports drafting (mtp+lookup): " +
                                r_bth.stderr_text);
                    require(r_off.exit_code == 0 &&
                            r_off.stderr_text.find("drafting (") == std::string::npos &&
                            r_off.stderr_text.find("DFlash2:") == std::string::npos &&
                            r_off.stderr_text.find("MTP block on") == std::string::npos,
                            "H1 CLI/R7-P1-02: one-shot --mtp <file> --drafting off disables drafting cleanly: " +
                                r_off.stderr_text);
                }

                // R7-P1-01: Valid numbered singleton (model-00001-of-00001.gguf with split.count=1)
                // passes direct load, verified route, AND live CLI --info; extra model part is rejected!
                {
                    const fs::path s1_dir = td.path / "r7p101_numbered_singleton";
                    const fs::path s1_path = s1_dir / "q4mini-00001-of-00001.gguf";
                    const fs::path s1_extra = s1_dir / "q4mini-extra.gguf";
                    write_working_qwen4_gguf(s1_path, /*with_mtp=*/false, /*n_ctx_train=*/256u,
                                             /*mtp_only=*/false, /*split_singleton=*/true);
                    write_working_qwen4_gguf(s1_extra, /*with_mtp=*/false, /*n_ctx_train=*/256u);

                    auto m_direct = q4::model::load(path_u8(s1_path));
                    const auto v_s1 = std::make_shared<q4::check::verified_shard_set>(
                        q4::check::verify_local_model_files(path_u8(s1_path), {}, "", "", ""));
                    auto m_verified = v_s1->ok ? q4::model::load_verified(v_s1) : nullptr;
                    const auto r_s1_info = run_cli_bin_capture(
                        td, staged_traced_bin, "r7p101_singleton_info",
                        "--model \"" + path_u8(s1_path) + "\" --info");
                    require(m_direct && m_direct->file().n_parts() == 1 && v_s1->ok && m_verified &&
                            r_s1_info.exit_code == 0,
                            "H1 CLI/R7-P1-01: isolated numbered singleton 00001-of-00001 passes direct load, verified route, and --info: " +
                                v_s1->error + " / " + r_s1_info.stderr_text);

                    const auto v_s1_bad = q4::check::verify_local_model_files(
                        path_u8(s1_path), {path_u8(s1_extra)}, "", "", "");
                    require(!v_s1_bad.ok,
                            "H1/R7-P1-01: numbered singleton 00001-of-00001 rejects additional model parts");
                }

                // P1-07 R7+R8: Live CLI serve with persistence suppressed (--max-context 131072 AND
                // --kv-streaming on --kv-resident 4096) on BOTH native (Qwen4) AND module (Hy4) adapters:
                //   (1) Explicit invalid path (~unknown) AND existing directory (--cal-file <dir>) -> blocked (spec=off)!
                //   (2) Genuinely absent new file (--cal-file <new.cal>) -> allowed (spec=lookup)!
                {
                    const fs::path q4_128k = td.path / "p107_qwen4_128k.gguf";
                    write_working_qwen4_gguf(q4_128k, /*with_mtp=*/false, /*n_ctx_train=*/131072u);
                    const fs::path hy4_128k = td.path / "p107_hy4_mod.gguf";
                    (void)maya_test_prod::write_compact_prod_model_gguf(path_u8(hy4_128k), "hy4", 64u);
                    const fs::path quit_in = td.path / "p107_serve_quit.in";
                    write_bytes(quit_in, "QUIT\n");
                    const fs::path cal_existing_dir = td.path / "p107_cal_is_existing_dir";
                    fs::create_directories(cal_existing_dir, ec);
                    const fs::path cal_absent_new = td.path / "p107_cal_brand_new_absent.cal";
                    fs::remove(cal_absent_new, ec);

                    const auto r_srv_badcal = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_serve_128k_bad_cal",
                        "--model \"" + path_u8(q4_128k) +
                            "\" --backend cpu --serve --max-context 131072 --drafting lookup "
                            "--cal-file ~maya_no_such_user_99999/bad.cal <\"" + path_u8(quit_in) + "\"");
                    const bool saw_spec_off = (r_srv_badcal.stdout_text.find("spec=off") != std::string::npos);
                    const bool saw_cal_warn = (r_srv_badcal.stderr_text.find("no_such_user") != std::string::npos ||
                                               r_srv_badcal.stderr_text.find("unusable calibration store") != std::string::npos);
                    require(r_srv_badcal.exit_code == 0 && saw_spec_off && saw_cal_warn,
                            "H1 CLI/P1-07: explicit invalid --cal-file still blocks --drafting lookup (spec=off) even at --max-context 131072: out=" +
                                r_srv_badcal.stdout_text + " err=" + r_srv_badcal.stderr_text);

                    // Native adapter (Qwen4): existing directory blocked vs genuinely absent file allowed under 128K suppression!
                    const auto r_nat_dir_128k = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_nat_dir_128k",
                        "--model \"" + path_u8(q4_128k) +
                            "\" --backend cpu --serve --max-context 131072 --drafting lookup --cal-file \"" +
                            path_u8(cal_existing_dir) + "\" <\"" + path_u8(quit_in) + "\"");
                    const auto r_nat_new_128k = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_nat_new_128k",
                        "--model \"" + path_u8(q4_128k) +
                            "\" --backend cpu --serve --max-context 131072 --drafting lookup --cal-file \"" +
                            path_u8(cal_absent_new) + "\" <\"" + path_u8(quit_in) + "\"");
                    require(r_nat_dir_128k.exit_code == 0 &&
                            r_nat_dir_128k.stdout_text.find("spec=off") != std::string::npos &&
                            r_nat_new_128k.exit_code == 0 &&
                            r_nat_new_128k.stdout_text.find("spec=lookup") != std::string::npos,
                            "H1 CLI/P1-07: native serve blocks existing-directory --cal-file (128K suppression) while allowing genuinely absent new file: out_dir=" +
                                r_nat_dir_128k.stdout_text + " out_new=" + r_nat_new_128k.stdout_text);

                    // Module/plug-in adapter (Hy4): existing directory blocked vs genuinely absent file allowed
                    // under BOTH 128K context suppression AND KV streaming suppression!
                    const auto r_mod_dir_128k = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_mod_dir_128k",
                        "--model \"" + path_u8(hy4_128k) +
                            "\" --backend cpu --serve --max-context 131072 --drafting lookup --cal-file \"" +
                            path_u8(cal_existing_dir) + "\" <\"" + path_u8(quit_in) + "\"");
                    const auto r_mod_new_128k = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_mod_new_128k",
                        "--model \"" + path_u8(hy4_128k) +
                            "\" --backend cpu --serve --max-context 131072 --drafting lookup --cal-file \"" +
                            path_u8(cal_absent_new) + "\" <\"" + path_u8(quit_in) + "\"");
                    const auto r_mod_dir_str = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_mod_dir_stream",
                        "--model \"" + path_u8(hy4_128k) +
                            "\" --backend cpu --serve --max-context 256 --kv-streaming on --kv-resident 4096 "
                            "--drafting lookup --cal-file \"" + path_u8(cal_existing_dir) + "\" <\"" + path_u8(quit_in) + "\"");
                    const auto r_mod_new_str = run_cli_bin_capture(
                        td, staged_traced_bin, "p107_mod_new_stream",
                        "--model \"" + path_u8(hy4_128k) +
                            "\" --backend cpu --serve --max-context 256 --kv-streaming on --kv-resident 4096 "
                            "--drafting lookup --cal-file \"" + path_u8(cal_absent_new) + "\" <\"" + path_u8(quit_in) + "\"");
                    require(r_mod_dir_128k.exit_code == 0 &&
                            r_mod_dir_128k.stdout_text.find("spec=off") != std::string::npos &&
                            r_mod_dir_str.exit_code == 0 &&
                            r_mod_dir_str.stdout_text.find("spec=off") != std::string::npos &&
                            r_mod_new_128k.exit_code == 0 &&
                            r_mod_new_128k.stdout_text.find("spec=lookup") != std::string::npos &&
                            r_mod_new_str.exit_code == 0 &&
                            r_mod_new_str.stdout_text.find("spec=lookup") != std::string::npos,
                            "H1 CLI/P1-07: module serve blocks existing-directory --cal-file (128K + streaming) while allowing genuinely absent new file: out_dir=" +
                                r_mod_dir_128k.stdout_text + " out_new=" + r_mod_new_128k.stdout_text);
                }
                mark_control_ran("R6-P1-01-oneshot-require-mtp");
            }

            // Build a valid minimal Hy4 real GGUF to test default stage behavior!
            MiniGguf ghy;
            constexpr uint32_t E = 32, H = 2, NE = 4, FF = 16, QR = 16, KL = 16, KM = 16, VM = 16, ROT = 8, V = 16;
            ghy.add_str("general.architecture", "hy_v4_flash");
            ghy.add_u32("hy_v4_flash.block_count", 1);
            ghy.add_u32("hy_v4_flash.embedding_length", E);
            ghy.add_u32("hy_v4_flash.feed_forward_length", FF);
            ghy.add_u32("hy_v4_flash.expert_count", NE);
            ghy.add_u32("hy_v4_flash.expert_used_count", 2);
            ghy.add_u32("hy_v4_flash.expert_feed_forward_length", FF);
            ghy.add_u32("hy_v4_flash.expert_latent_length", E);
            ghy.add_u32("hy_v4_flash.leading_dense_block_count", 1);
            ghy.add_u32("hy_v4_flash.attention.head_count", H);
            ghy.add_u32("hy_v4_flash.attention.head_count_kv", 1);
            ghy.add_u32("hy_v4_flash.attention.q_lora_rank", QR);
            ghy.add_u32("hy_v4_flash.attention.kv_lora_rank", KL);
            ghy.add_u32("hy_v4_flash.attention.key_length_mla", KM);
            ghy.add_u32("hy_v4_flash.attention.value_length_mla", VM);
            ghy.add_u32("hy_v4_flash.rope.dimension_count", ROT);
            ghy.add_u32("hy_v4_flash.hyper_connection.count", 1);
            ghy.add_u32("hy_v4_flash.vocab_size", V);
            ghy.add_f32("token_embd.weight", {E, V});
            ghy.add_f32("output.weight", {E, V});
            ghy.add_f32("output_norm.weight", {E});
            ghy.add_f32("output_hc_fn.weight", {E, 1});
            ghy.add_f32("output_hc_base.weight", {1});
            ghy.add_f32("output_hc_scale.weight", {1});
            ghy.add_f32("blk.0.hc_attn_fn.weight", {E, 2});
            ghy.add_f32("blk.0.hc_attn_base.weight", {2});
            ghy.add_f32("blk.0.hc_attn_scale.weight", {2});
            ghy.add_f32("blk.0.hc_ffn_fn.weight", {E, 2});
            ghy.add_f32("blk.0.hc_ffn_base.weight", {2});
            ghy.add_f32("blk.0.hc_ffn_scale.weight", {2});
            ghy.add_f32("blk.0.attn_norm.weight", {E});
            ghy.add_f32("blk.0.post_attention_norm.weight", {E});
            ghy.add_f32("blk.0.ffn_norm.weight", {E});
            ghy.add_f32("blk.0.post_ffw_norm.weight", {E});
            ghy.add_f32("blk.0.attn_q_a.weight", {E, QR});
            ghy.add_f32("blk.0.attn_q_a_norm.weight", {QR});
            ghy.add_f32("blk.0.attn_q_b.weight", {QR, H * KM});
            ghy.add_f32("blk.0.attn_kv_a_mqa.weight", {E, KL + ROT});
            ghy.add_f32("blk.0.attn_kv_a_norm.weight", {KL});
            ghy.add_f32("blk.0.attn_k_b.weight", {KM - ROT, KL, H});
            ghy.add_f32("blk.0.attn_v_b.weight", {KL, VM, H});
            ghy.add_f32("blk.0.attn_gate.weight", {E, H * VM});
            ghy.add_f32("blk.0.attn_output.weight", {H * VM, E});
            ghy.add_f32("blk.0.ffn_gate.weight", {E, FF});
            ghy.add_f32("blk.0.ffn_up.weight", {E, FF});
            ghy.add_f32("blk.0.ffn_down.weight", {FF, E});
            const fs::path p_hy_ok = td.path / "iso_hy4_ok.gguf";
            ghy.write(p_hy_ok, true);

#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
            // Modular build WITHOUT <exe_dir>/modules MUST FAIL CLOSED (never fall back to built-in)!
            const auto r_nostage = run_cli_bin_capture(td, iso_bin, "iso_nostage", "--inspect \"" + path_u8(p_hy_ok) + "\"");
            require(r_nostage.exit_code == 1 &&
                    r_nostage.stdout_text.find("\"module\": null") != std::string::npos &&
                    r_nostage.stdout_text.find("staged modules directory") != std::string::npos,
                    "H1 CLI/P0-01: modular build fails closed when default <exe_dir>/modules stage is missing");
#else
            // Monolith build WITH poisoned <exe_dir>/modules MUST IGNORE leftover stage and SUCCEED!
            write_bytes(iso_dir / "modules" / "hy4" / "manifest.json", "CORRUPT_LEFTOVER_STAGE_JSON");
            const auto r_mono = run_cli_bin_capture(td, iso_bin, "iso_mono_stage", "--inspect \"" + path_u8(p_hy_ok) + "\"");
            require(r_mono.exit_code == 0 && r_mono.stdout_text.find("\"builtin:hy4\"") != std::string::npos,
                    "H1 CLI/P0-01: monolith build ignores leftover poisoned sibling modules/ stage");
#endif
        }

#ifdef Q4_P5B_PACK_GOOD
        // P0-04 CLI proof:
        // (1) Probing a separately supplied stage returns certification_mode="staged", installed_certified=false!
        {
            const auto r_sep = run_cli_capture(
                td, "bp_good_staged",
                "--backend-probe \"" + path_u8(staged_good) +
                    "\" --expected-pack cuda12 --expected-vendor cuda --expected-build-id \"" +
                    std::string(Q4_P5B_MOD_BUILD_ID) + "\" --expected-device-id 0000:01:00.0 --gpus 0 --json");
            require(r_sep.exit_code == 0, "H2 CLI/P0-04: separate stage --backend-probe exits 0");
            const auto j_sep = q4::fitq_parse_json(r_sep.stdout_text.data(), r_sep.stdout_text.size(), "cli_bp_sep");
            require(j_sep.is_obj() && j_sep.get("ok") && j_sep.get("ok")->b &&
                    j_sep.get("installed_certified") && !j_sep.get("installed_certified")->b &&
                    j_sep.get("certification_mode") && j_sep.get("certification_mode")->s == "staged" &&
                    j_sep.get("device_physical_id") && j_sep.get("device_physical_id")->s == "0000:01:00.0" &&
                    j_sep.get("physical_id_verified") && j_sep.get("physical_id_verified")->b &&
                    j_sep.get("context_device_count") && j_sep.get("context_device_count")->i == 1,
                    "H2 CLI/P0-04: separately supplied stage reports certification_mode=staged and installed_certified=false");
        }
        // (2) Real copied CLI binary probing ITS OWN <exe_dir>/packs/cuda12 (P0-04 + R7-P2-01):
        //     Compare `--backends` BEFORE vs AFTER staging the adjacent test pack (never assume `cuda`
        //     is absent in Monolith, because CUDA-linked Monolith builds legitimately report built-in `cuda`!).
        //     Also verify CLI `--backend-probe cpu --json` follows the EXACT same build certification rule!
        {
            std::error_code ec;
            const fs::path p04_cli_dir = td.path / "p04_installed_cli";
            fs::create_directories(p04_cli_dir, ec);
            const fs::path p04_bin = p04_cli_dir / "maya-core";
            fs::copy_file(path_from_utf8(Q4_CORE_CLI_BIN), p04_bin, fs::copy_options::overwrite_existing, ec);

            const auto r_be_before = run_cli_bin_capture(td, p04_bin, "bp_own_root_backends_before", "--backends");
            require(r_be_before.exit_code == 0 && r_be_before.stdout_text.find("cpu") != std::string::npos,
                    "H2 CLI/P0-04/R7-P2-01: copied binary baseline --backends lists cpu");

            const auto r_cpu_cli = run_cli_bin_capture(td, p04_bin, "bp_cpu_cli_json", "--backend-probe cpu --json");
            require(r_cpu_cli.exit_code == 0, "H2 CLI/P0-04: --backend-probe cpu --json exits 0");
            const auto j_cpu = q4::fitq_parse_json(r_cpu_cli.stdout_text.data(), r_cpu_cli.stdout_text.size(), "cli_bp_cpu");

            fs::create_directories(p04_cli_dir / "packs" / "cuda12", ec);
            const fs::path p04_pack =
                p04_cli_dir / "packs" / "cuda12" / (std::string("maya-backend-cuda12") + maya::loader::suffix);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD), p04_pack, fs::copy_options::overwrite_existing, ec);
            const auto r_inst = run_cli_bin_capture(
                td, p04_bin, "bp_good_installed_own_root",
                "--backend-probe \"" + path_u8(p04_pack) +
                    "\" --expected-pack cuda12 --expected-vendor cuda --expected-build-id \"" +
                    std::string(Q4_P5B_MOD_BUILD_ID) + "\" --expected-device-id 0000:01:00.0 --gpus 0 --json");
            require(r_inst.exit_code == 0, "H2 CLI/P0-04: own-root --backend-probe exits 0");
            const auto j_inst = q4::fitq_parse_json(r_inst.stdout_text.data(), r_inst.stdout_text.size(), "cli_bp_inst");
            const auto r_be_after = run_cli_bin_capture(td, p04_bin, "bp_own_root_backends_after", "--backends");
            require(r_be_after.exit_code == 0, "H2 CLI/P0-04: own-root --backends after staging exits 0");
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
            require(j_cpu.is_obj() && j_cpu.get("ok") && j_cpu.get("ok")->b &&
                    j_cpu.get("installed_certified") && j_cpu.get("installed_certified")->b &&
                    j_cpu.get("certification_mode") && j_cpu.get("certification_mode")->s == "installed" &&
                    j_inst.is_obj() && j_inst.get("ok") && j_inst.get("ok")->b &&
                    j_inst.get("installed_certified") && j_inst.get("installed_certified")->b &&
                    j_inst.get("certification_mode") && j_inst.get("certification_mode")->s == "installed" &&
                    r_be_after.stdout_text.find("cuda") != std::string::npos,
                    "H2 CLI/P0-04/R7-P2-01: modular own-root CLI CPU and disk probes certify and --backends discovers cuda");
#else
            require(j_cpu.is_obj() && j_cpu.get("ok") && j_cpu.get("ok")->b &&
                    j_cpu.get("installed_certified") && !j_cpu.get("installed_certified")->b &&
                    j_cpu.get("certification_mode") && j_cpu.get("certification_mode")->s == "staged" &&
                    j_inst.is_obj() && j_inst.get("ok") && j_inst.get("ok")->b &&
                    j_inst.get("installed_certified") && !j_inst.get("installed_certified")->b &&
                    j_inst.get("certification_mode") && j_inst.get("certification_mode")->s == "staged" &&
                    r_be_after.stdout_text == r_be_before.stdout_text,
                    "H2 CLI/P0-04/R7-P2-01: monolith CPU and disk probes stay staged/uncertified and built-in --backends is unchanged by adjacent pack");
#endif

            // (3) Add conflicting cuda13 ONLY in p04_bin's own packs/ dir -> probing clean separate staged_good FAILS!
            fs::create_directories(p04_cli_dir / "packs" / "cuda13", ec);
            fs::copy_file(path_from_utf8(Q4_P5B_PACK_GOOD),
                          p04_cli_dir / "packs" / "cuda13" /
                              (std::string("maya-backend-cuda13") + maya::loader::suffix),
                          fs::copy_options::overwrite_existing, ec);
            const auto r_cf = run_cli_bin_capture(
                td, p04_bin, "bp_exe_root_conflict",
                "--backend-probe \"" + path_u8(staged_good) + "\" --json");
            require(r_cf.exit_code == 1 &&
                    r_cf.stdout_text.find("\"installed_certified\": false") != std::string::npos,
                    "H2 CLI/P0-04: conflict only in executable packs/ root fails closed when probing clean separate stage");
        }
#endif
#ifdef Q4_P5B_PACK_STALE_BUILD
        {
            const fs::path st_cli_stale = stage_installed_pack(td, "st_cli_stale", "cuda12", Q4_P5B_PACK_STALE_BUILD);
            const auto r_st_fail = run_cli_capture(
                td, "bp_stale_fail", "--backend-probe \"" + path_u8(st_cli_stale) + "\" --json");
            require(r_st_fail.exit_code == 1,
                    "H2 CLI/P0-04: stale build pack exits 1 under default installed --backend-probe");
            const auto r_st_diag = run_cli_capture(
                td, "bp_stale_diag", "--backend-probe \"" + path_u8(st_cli_stale) + "\" --diagnostic-pack-probe --json");
            require(r_st_diag.exit_code == 0 &&
                    r_st_diag.stdout_text.find("\"certification_mode\": \"diagnostic\"") != std::string::npos &&
                    r_st_diag.stdout_text.find("\"installed_certified\": false") != std::string::npos,
                    "H2 CLI/P0-04: stale build pack passes ONLY with --diagnostic-pack-probe and emits installed_certified=false");
        }
#endif
#ifdef Q4_P5B_PACK_REAL_ENUM
        {
            const fs::path st_cli_real = stage_installed_pack(td, "st_cli_real", "cuda12", Q4_P5B_PACK_REAL_ENUM);
            const auto r_real = run_cli_capture(
                td, "bp_real_enum",
                "--backend-probe \"" + path_u8(st_cli_real) +
                    "\" --expected-device-id 0000:01:00.0 --json");
            require(r_real.exit_code == 0 && r_real.stdout_text.find("\"physical_id_verified\": true") != std::string::npos,
                    "H2 CLI/N-P0-01: real empty-enum + populated-info pack passes CLI --expected-device-id");
        }
#endif
#ifdef Q4_P5B_PACK_NO_PCI_SYCL
        {
            const fs::path st_cli_sycl = stage_installed_pack(td, "st_cli_sycl", "sycl", Q4_P5B_PACK_NO_PCI_SYCL);
            const auto r_sycl = run_cli_capture(
                td, "bp_sycl_nopci",
                "--backend-probe \"" + path_u8(st_cli_sycl) + "\" --json");
            require(r_sycl.exit_code == 0 && r_sycl.stdout_text.find("\"physical_id_verified\": false") != std::string::npos,
                    "H2 CLI/P0-06: SYCL no-PCI pack reports physical_id_verified=false in JSON");
            const auto r_sycl_pin = run_cli_capture(
                td, "bp_sycl_pin",
                "--backend-probe \"" + path_u8(st_cli_sycl) + "\" --expected-device-id 0000:01:00.0 --json");
            require(r_sycl_pin.exit_code == 1 &&
                    r_sycl_pin.stdout_text.find("\"physical_id_verified\": false") != std::string::npos,
                    "H2 CLI/P0-06: SYCL no-PCI pack exits 1 when --expected-device-id is requested");
        }
#endif
#ifdef Q4_P5B_PACK_SKIP_ZERO_LANE
        {
            const fs::path st_cli_skip = stage_installed_pack(td, "st_cli_skip", "cuda12", Q4_P5B_PACK_SKIP_ZERO_LANE);
            const auto r_skip = run_cli_capture(td, "bp_skip", "--backend-probe \"" + path_u8(st_cli_skip) + "\"");
            require(r_skip.exit_code == 1, "H2 CLI/P2-01: --backend-probe skip_zero_lane exits 1");
        }
#endif
    }
#endif
}

// =============================================================================
// H3 Tests: Complete release choices, handle-backed open_verified/load_verified,
//           mixed-name Engram, malformed splits, hard-link dedup, reuse & move
// =============================================================================

void test_h3_path_bound_shard_proof() {
    TempDir td("h3");

    // 1. Relative path normalization & malformed split filename rejection (P1-02).
    std::string norm, err;
    require(q4::check::normalize_relative_path("Q4_K_M/model-00001-of-00002.gguf", norm, &err) &&
            norm == "Q4_K_M/model-00001-of-00002.gguf", "H3: accepts valid POSIX relative path");
    require(q4::check::normalize_relative_path("Q4_K_M\\model-00001-of-00002.gguf", norm, &err) &&
            norm == "Q4_K_M/model-00001-of-00002.gguf", "H3: normalizes valid Windows relative path");
    for (const char * bad : {"", "/etc/passwd", "\\windows\\sys", "\\\\srv\\share\\a.gguf",
                             "C:\\model\\a.gguf", "C:a.gguf", "a:stream.gguf", "../a.gguf",
                             "Q4/../a.gguf", "Q4/./a.gguf", "Q4//a.gguf", "Q4/a.gguf/",
                             "Q4/a.gguf ", "Q4/a.gguf.", "Q4/CON.gguf", "NUL", "COM1.gguf"}) {
        require(!q4::check::normalize_relative_path(bad, norm, &err),
                std::string("H3: rejects invalid relative path: ") + bad);
    }
    for (const char * msplit : {"m-0001-of-00002.gguf", "m-00000-of-00002.gguf",
                                "m-00003-of-00002.gguf", "m-00001-of-00000.gguf",
                                "m-abc01-of-00002.gguf", "m-0001-of-00002.GGUF",
                                "m-00001-OF-00002.GGUF_FILE"}) {
        require(q4::check::is_malformed_split_filename(msplit),
                std::string("H3/P1-02: detects malformed split filename (case-insensitive): ") + msplit);
    }
    require(!q4::check::is_malformed_split_filename("m-00001-of-00002.gguf"),
            "H3/P1-02: valid split filename not flagged malformed");

    // 3b. Direct build_release_choice_from_manifest() against SHIPPED spec_manifest.json (P1-02)!
    {
        const auto mj = q4::check::parse_json(q4::check::builtin_manifest());
        const std::string rev = mj.at("known_files").at("revision").s;
        q4::check::shard_set_spec spec;
        std::string berr;

        // Empty choice MUST FAIL (no whole-revision unlabelled fallback!).
        require(!q4::check::build_release_choice_from_manifest(path_u8(td.path), rev, "", spec, berr, "", "qwen4moe"),
                "H3/P1-02: build_release_choice_from_manifest rejects empty choice (no whole-revision fallback)");

        // Wrong model_id MUST FAIL (model membership enforced!).
        require(!q4::check::build_release_choice_from_manifest(path_u8(td.path), rev, "Q8_0", spec, berr, "", "glm53"),
                "H3/P1-02: build_release_choice_from_manifest rejects mismatched model_id 'glm53' against qwen4 manifest");

        // Valid Q8_0 + sibling MTP/ + engram/ + mmproj companions from shipped spec_manifest.json!
        const std::vector<std::string> comps = {
            "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
            "mmproj-BF16.gguf",
        };
        require(q4::check::build_release_choice_from_manifest(path_u8(td.path), rev, "Q8_0", spec, berr, "", "qwen4moe", comps),
                "H3/P1-02: build_release_choice_from_manifest builds Q8_0 + MTP + engram + mmproj from shipped spec_manifest.json: " + berr);
        require(spec.members.size() == 5u && spec.model_id == "qwen4moe" && spec.release_choice_id == "Q8_0",
                "H3/P1-02: shipped Q8_0 release choice has exact 5 members (2 shards + MTP + engram + mmproj)");
        std::map<std::string, std::string> role_by_path;
        for (const auto & m : spec.members) role_by_path[m.rel_path] = m.role;
        require(role_by_path["Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"] == "model" &&
                role_by_path["Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf"] == "model" &&
                role_by_path["MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"] == "mtp" &&
                role_by_path["engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file"] == "ple" &&
                role_by_path["mmproj-BF16.gguf"] == "mmproj",
                "H3/P1-02: shipped manifest assigns exact roles across Q8_0/, MTP/, engram/, and mmproj");

        // Mixing another choice's primary shard (BF16/) as companion into Q8_0 MUST FAIL!
        require(!q4::check::build_release_choice_from_manifest(
                    path_u8(td.path), rev, "Q8_0", spec, berr, "", "qwen4moe",
                    {"BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"}),
                "H3/P1-02: cannot mix BF16 primary shard as companion into Q8_0 release choice");

        // Test no-ple- role inference == "model" (NOT "ple"!) AND cross-group multi-digest tuple mismatch!
        const std::string base_manifest = q4::check::builtin_manifest();
        const size_t kf_pos = base_manifest.find("\"known_files\"");
        require(kf_pos != std::string::npos, "H3: locate known_files in builtin manifest");
        const std::string b_a = "variant-A-bytes", b_b = "variant-B-bytes";
        const std::string h_a = q4::check::sha256_hex(b_a.data(), b_a.size());
        const std::string h_b = q4::check::sha256_hex(b_b.data(), b_b.size());
        const std::string custom_kf =
            "\"known_files\": {\"repo\":\"test/repo\",\"revision\":\"rev-custom\",\"model_id\":\"qwen4moe\",\"files\":["
            "{\"path\":\"Q8_0/no-ple-Qwen4-Q8_0.gguf\",\"sha256\":[\"" + h_a + "\",\"" + h_b + "\"],\"size\":" +
            std::to_string(b_a.size()) + ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"release_choice_id\":\"Q8_0\"},"
            "{\"path\":\"MTP/mtp-Qwen4-Q8_0.gguf\",\"sha256\":[\"" + h_a + "\",\"" + h_b + "\"],\"size\":" +
            std::to_string(b_a.size()) + ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"release_choice_id\":\"Q8_0\"}"
            "]}}";
        const std::string custom_manifest = base_manifest.substr(0, kf_pos) + custom_kf;
        q4::check::shard_set_spec cspec;
        std::string cerr;
        const bool built_custom = q4::check::build_release_choice_from_manifest(
            path_u8(td.path / "tuple_root"), "rev-custom", "Q8_0", cspec, cerr, custom_manifest, "qwen4moe");
        require(built_custom, "H3/P1-02: custom manifest parses no-ple- and multi-digest tuple: " + cerr);
        require(cspec.members.size() == 2u && cspec.members[0].role == "model" && cspec.members[1].role == "mtp",
                "H3/P1-02: no-ple- filename is classified as backbone 'model', NOT 'ple'!");

        // Write variant A for model + variant B for MTP -> cross-group multi-digest tuple mismatch MUST FAIL!
        write_bytes(td.path / "tuple_root" / "Q8_0" / "no-ple-Qwen4-Q8_0.gguf", b_a);
        write_bytes(td.path / "tuple_root" / "MTP" / "mtp-Qwen4-Q8_0.gguf", b_b);
        const auto bad_tuple = q4::check::verify_rooted_shard_set(cspec);
        require(!bad_tuple.ok && bad_tuple.error.find("multi-digest") != std::string::npos,
                "H3/P1-02: cross-group incompatible multi-digest tuple (index 0 vs index 1) is rejected");
        // Write variant A for BOTH -> passes with proof_kind::approved_release!
        write_bytes(td.path / "tuple_root" / "MTP" / "mtp-Qwen4-Q8_0.gguf", b_a);
        const auto good_tuple = q4::check::verify_rooted_shard_set(cspec);
        require(good_tuple.ok && good_tuple.is_approved_release(),
                "H3/P1-01/P1-02: aligned cross-group multi-digest tuple passes as approved_release");
    }

    // 2. Directory `.gguf_file` containment check (P1-01): escaping pointer MUST FAIL!
    {
        const fs::path esc_outside = td.path / "outside_escape.gguf";
        write_bytes(esc_outside, "outside");
        const fs::path ptr_dir = td.path / "ptr_escape_dir";
        write_bytes(ptr_dir / ".gguf_file", "../outside_escape.gguf\n");
        bool threw = false;
        try {
            (void)maya::exec::resolve_model_input_path(path_u8(ptr_dir));
        } catch (...) {
            threw = true;
        }
        require(threw, "H3/P1-01: .gguf_file pointer escaping model directory is rejected");
    }

    // 3. Built-in manifest exact relative-path SHA-256 verification.
    {
        const std::string q8_p1 = "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf";
        const auto mj = q4::check::parse_json(q4::check::builtin_manifest());
        const std::string rev = mj.at("known_files").at("revision").s;
        std::string full_sha;
        for (const auto & f : mj.at("known_files").at("files").a) {
            if (f.at("path").s == q8_p1) {
                const auto & sha_node = f.at("sha256");
                if (sha_node.kind == q4::check::json::str_v) {
                    full_sha = sha_node.s;
                } else if (sha_node.kind == q4::check::json::arr_v && !sha_node.a.empty()) {
                    full_sha = sha_node.a[0].s;
                }
                break;
            }
        }
        require(full_sha.size() == 64u, "H3: located Q8_0 shard 1 digest in builtin manifest");
        require(q4::check::verify_known_sha256(q8_p1, full_sha, "", rev),
                "H3: exact relative path + revision passes verify_known_sha256");
        require(!q4::check::verify_known_sha256("Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", full_sha, "", rev),
                "H3: bare basename without directory is REJECTED");
        require(!q4::check::verify_known_sha256("WRONG_DIR/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", full_sha, "", rev),
                "H3: correct digest under wrong directory is REJECTED");
        require(!q4::check::verify_known_sha256(q8_p1, full_sha, "", "0000000000000000000000000000000000000000"),
                "H3: cross-revision mismatch is REJECTED");
    }

    // 4. Rooted handle-backed verification, mixed-name Engram group_id, hard-link rejection,
    //    same-size swap, added file on reuse, moved root rebind, and live open_verified!
    const fs::path root = td.path / "model_root";
    // Build a real 2-shard split GGUF + verified companion inside root!
    MiniGguf sh1, sh2;
    sh1.add_str("general.architecture", "hy_v4_flash");
    sh1.add_u16("split.no", 0);
    sh1.add_u16("split.count", 2);
    sh1.add_u32("split.tensors.count", 2);
    sh1.add_u32("hy_v4_flash.block_count", 2);
    sh1.add_u32("hy_v4_flash.embedding_length", 16);
    sh1.add_u32("hy_v4_flash.attention.head_count", 2);
    sh1.add_u32("hy_v4_flash.expert_count", 4);
    sh1.add_f32("token_embd.weight", {16, 4});
    sh1.write(root / "Q4_K_M" / "hy4-00001-of-00002.gguf");

    sh2.add_u16("split.no", 1);
    sh2.add_u16("split.count", 2);
    sh2.add_u32("split.tensors.count", 2);
    sh2.add_f32("blk.0.attn_norm.weight", {16});
    sh2.write(root / "Q4_K_M" / "hy4-engram-00002-of-00002.gguf");  // Approved mixed-name Engram shard!

    const std::string b1 = read_all_bytes(root / "Q4_K_M" / "hy4-00001-of-00002.gguf");
    const std::string b2 = read_all_bytes(root / "Q4_K_M" / "hy4-engram-00002-of-00002.gguf");
    const std::string s1 = q4::check::sha256_hex(b1.data(), b1.size());
    const std::string s2 = q4::check::sha256_hex(b2.data(), b2.size());

    const std::string base_m = q4::check::builtin_manifest();
    const size_t kf_m = base_m.find("\"known_files\"");
    require(kf_m != std::string::npos, "H3: locate known_files for mixed-name Engram manifest");
    const std::string mix_manifest = base_m.substr(0, kf_m) +
        "\"known_files\":{\"repo\":\"test/hy4-mix\",\"revision\":\"rev-2026-1228\",\"model_id\":\"hy4\",\"files\":["
        "{\"path\":\"Q4_K_M/hy4-00001-of-00002.gguf\",\"sha256\":\"" + s1 + "\",\"size\":" + std::to_string(b1.size()) +
        ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"group_id\":\"hy4-main\",\"release_choice_id\":\"Q4_K_M\"},"
        "{\"path\":\"Q4_K_M/hy4-engram-00002-of-00002.gguf\",\"sha256\":\"" + s2 + "\",\"size\":" + std::to_string(b2.size()) +
        ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"group_id\":\"hy4-main\",\"release_choice_id\":\"Q4_K_M\"}"
        "]}}";
    q4::check::shard_set_spec good_spec;
    std::string good_err;
    require(q4::check::build_release_choice_from_manifest(
                path_u8(root), "rev-2026-1228", "Q4_K_M", good_spec, good_err, mix_manifest, "hy4"),
            "H3/P1-02: build mixed-name Engram release choice from manifest: " + good_err);
    const auto vset = std::make_shared<q4::check::verified_shard_set>(q4::check::verify_rooted_shard_set(good_spec));
    require(vset->ok && vset->members.size() == 2u && vset->root_handle && vset->root_handle->valid() &&
            vset->members[0].handle && vset->members[0].handle->valid() &&
            vset->members[1].handle && vset->members[1].handle->valid(),
            "H3/P1-02/P1-03: mixed-name Engram group_id verifies and keeps root + member OS handles open");

    // 4a. Live production gguf_model_file::open_verified consumes pinned open handles directly (P1-01)
    //     + POSIX live mapping snapshot immunity & reuse revalidation (P1-03)
    //     + inspect_verified_model preserves "approved-release" and enforces verified->model_id (P1-01)!
    {
        auto opened = q4::gguf_model_file::open_verified(vset);
        require(opened && opened->n_parts() == 2u && opened->tensor("token_embd.weight") != nullptr &&
                opened->tensor("blk.0.attn_norm.weight") != nullptr && opened->verified_proof() == vset,
                "H3/P1-01: live gguf_model_file::open_verified maps both mixed-name shards from pinned handles");

        // P1-01 + P2-02 weak control (c):
        // Start from an ACTUALLY matched production-valid hy4 model (matched=true, tensor_map.ok=true),
        // preserve "approved-release", then mutate ONLY verified->model_id="ds4" and verify exact mismatch reason!
        {
            const fs::path match_root = td.path / "matched_hy4_model_id_root";
            MiniGguf ghy;
            constexpr uint32_t E = 32, H = 2, NE = 4, FF = 16, QR = 16, KL = 16, KM = 16, VM = 16, ROT = 8, V = 16;
            ghy.add_str("general.architecture", "hy_v4_flash");
            ghy.add_u32("hy_v4_flash.block_count", 1);
            ghy.add_u32("hy_v4_flash.embedding_length", E);
            ghy.add_u32("hy_v4_flash.feed_forward_length", FF);
            ghy.add_u32("hy_v4_flash.expert_count", NE);
            ghy.add_u32("hy_v4_flash.expert_used_count", 2);
            ghy.add_u32("hy_v4_flash.expert_feed_forward_length", FF);
            ghy.add_u32("hy_v4_flash.expert_latent_length", E);
            ghy.add_u32("hy_v4_flash.leading_dense_block_count", 1);
            ghy.add_u32("hy_v4_flash.attention.head_count", H);
            ghy.add_u32("hy_v4_flash.attention.head_count_kv", 1);
            ghy.add_u32("hy_v4_flash.attention.q_lora_rank", QR);
            ghy.add_u32("hy_v4_flash.attention.kv_lora_rank", KL);
            ghy.add_u32("hy_v4_flash.attention.key_length_mla", KM);
            ghy.add_u32("hy_v4_flash.attention.value_length_mla", VM);
            ghy.add_u32("hy_v4_flash.rope.dimension_count", ROT);
            ghy.add_u32("hy_v4_flash.hyper_connection.count", 1);
            ghy.add_u32("hy_v4_flash.vocab_size", V);
            ghy.add_f32("token_embd.weight", {E, V});
            ghy.add_f32("output.weight", {E, V});
            ghy.add_f32("output_norm.weight", {E});
            ghy.add_f32("output_hc_fn.weight", {E, 1});
            ghy.add_f32("output_hc_base.weight", {1});
            ghy.add_f32("output_hc_scale.weight", {1});
            ghy.add_f32("blk.0.hc_attn_fn.weight", {E, 2});
            ghy.add_f32("blk.0.hc_attn_base.weight", {2});
            ghy.add_f32("blk.0.hc_attn_scale.weight", {2});
            ghy.add_f32("blk.0.hc_ffn_fn.weight", {E, 2});
            ghy.add_f32("blk.0.hc_ffn_base.weight", {2});
            ghy.add_f32("blk.0.hc_ffn_scale.weight", {2});
            ghy.add_f32("blk.0.attn_norm.weight", {E});
            ghy.add_f32("blk.0.post_attention_norm.weight", {E});
            ghy.add_f32("blk.0.ffn_norm.weight", {E});
            ghy.add_f32("blk.0.post_ffw_norm.weight", {E});
            ghy.add_f32("blk.0.attn_q_a.weight", {E, QR});
            ghy.add_f32("blk.0.attn_q_a_norm.weight", {QR});
            ghy.add_f32("blk.0.attn_q_b.weight", {QR, H * KM});
            ghy.add_f32("blk.0.attn_kv_a_mqa.weight", {E, KL + ROT});
            ghy.add_f32("blk.0.attn_kv_a_norm.weight", {KL});
            ghy.add_f32("blk.0.attn_k_b.weight", {KM - ROT, KL, H});
            ghy.add_f32("blk.0.attn_v_b.weight", {KL, VM, H});
            ghy.add_f32("blk.0.attn_gate.weight", {E, H * VM});
            ghy.add_f32("blk.0.attn_output.weight", {H * VM, E});
            ghy.add_f32("blk.0.ffn_gate.weight", {E, FF});
            ghy.add_f32("blk.0.ffn_up.weight", {E, FF});
            ghy.add_f32("blk.0.ffn_down.weight", {FF, E});
            const fs::path hy_p = match_root / "Q4_K_M" / "hy4_matched.gguf";
            ghy.write(hy_p, true);
            const std::string hy_bytes = read_all_bytes(hy_p);
            const std::string hy_sha = q4::check::sha256_hex(hy_bytes.data(), hy_bytes.size());
            q4::check::shard_set_spec mspec_manual;
            mspec_manual.model_root = path_u8(match_root);
            mspec_manual.model_id = "hy4";
            mspec_manual.approved_revision = "rev-match-1";
            mspec_manual.release_choice_id = "Q4_K_M";
            mspec_manual.require_exact_size = true;
            mspec_manual.require_primary_model = true;
            mspec_manual.members = {
                {"Q4_K_M/hy4_matched.gguf", hy_bytes.size(), true, {hy_sha}, 0, 0, "model", "", "Q4_K_M", "rev-match-1", true},
            };
            // P1-02: A hand-built primary specification WITHOUT trusted manifest provenance MUST default
            // to approved_file (NEVER caller-asserted approved_release)!
            const auto v_manual = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_rooted_shard_set(mspec_manual));
            require(v_manual->ok && !v_manual->is_approved_release() &&
                    v_manual->kind == q4::h3::proof_kind::approved_file,
                    "H3/P1-02: hand-built primary earns approved_file (NOT caller-asserted approved_release)");

            // Genuine manifest-derived release selection earns approved_release!
            const std::string base_manifest = q4::check::builtin_manifest();
            const size_t kf_pos = base_manifest.find("\"known_files\"");
            require(kf_pos != std::string::npos, "H3/P1-02: locate known_files in builtin manifest");
            const std::string hy_manifest = base_manifest.substr(0, kf_pos) +
                "\"known_files\":{\"repo\":\"test/hy4\",\"revision\":\"rev-match-1\",\"model_id\":\"hy4\",\"files\":["
                "{\"path\":\"Q4_K_M/hy4_matched.gguf\",\"sha256\":\"" + hy_sha + "\",\"size\":" +
                std::to_string(hy_bytes.size()) + ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"release_choice_id\":\"Q4_K_M\"}"
                "]}}";
            q4::check::shard_set_spec hy_choice;
            std::string hy_cerr;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(match_root), "rev-match-1", "Q4_K_M", hy_choice, hy_cerr, hy_manifest, "hy4"),
                    "H3/P1-02: build hy4 release choice from manifest: " + hy_cerr);
            const auto v_match = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_rooted_shard_set(hy_choice));
            require(v_match->ok && v_match->is_approved_release(),
                    "H3/P1-02/P2-02 setup: manifest-derived hy4 checkpoint verifies as approved_release");
            const auto ir_v = maya::exec::inspect_verified_model(v_match);
            require(ir_v.verification_mode == "approved-release" &&
                    ir_v.module.matched && ir_v.module.id == "hy4" && ir_v.tensor_map.ok,
                    "H3/P1-01/P2-02: baseline matched hy4 inspect_verified_model succeeds with approved-release");
            auto wrong_id_vset = std::make_shared<q4::check::verified_shard_set>(*v_match);
            wrong_id_vset->model_id = "ds4";
            const auto ir_wrong = maya::exec::inspect_verified_model(wrong_id_vset);
            const std::string wrong_msg = ir_wrong.module.error + " " + ir_wrong.tensor_map.error;
            require(!ir_wrong.module.matched &&
                    (wrong_msg.find("ds4") != std::string::npos || wrong_msg.find("model_id") != std::string::npos),
                    "H3/P1-01/P2-02: mutating ONLY verified->model_id on matched hy4 fails with explicit mismatch reason: " + wrong_msg);
        }

        // P1-03: Single-member open_verified_member ALSO revalidates approved-set inventory!
        write_bytes(root / "Q4_K_M" / "stray_before_member_open.gguf", "stray");
        bool mem_reval_caught = false;
        try {
            (void)q4::gguf_model_file::open_verified_member(vset, 0);
        } catch (...) {
            mem_reval_caught = true;
        }
        require(mem_reval_caught, "H3/P1-03: open_verified_member revalidates approved set and catches added stray file");
        std::error_code ec;
        fs::remove(root / "Q4_K_M" / "stray_before_member_open.gguf", ec);
    }

    // 4a-bis. P1-02: Strict approved_release vs approved_file distinction AND unique compatible companion tuple!
    {
        // Subset / missing model_id or release_choice_id yields approved_file (NOT approved_release)!
        auto no_id = good_spec;
        no_id.model_id.clear();
        const auto v_no_id = q4::check::verify_rooted_shard_set(no_id);
        require(v_no_id.ok && v_no_id.kind == q4::h3::proof_kind::approved_file && !v_no_id.is_approved_release(),
                "H3/P1-02: selection without model_id yields approved_file (NOT approved_release)");

        auto no_primary = good_spec;
        no_primary.require_primary_model = false;
        const auto v_no_prim = q4::check::verify_rooted_shard_set(no_primary);
        require(v_no_prim.ok && v_no_prim.kind == q4::h3::proof_kind::approved_file && !v_no_prim.is_approved_release(),
                "H3/P1-02: non-primary subset check yields approved_file (NOT approved_release)");

        // Competing duplicate companion roles (two mmproj OR ple + engram) MUST FAIL in verify_rooted_shard_set!
        const fs::path comp_root = td.path / "competing_companions_root";
        write_bytes(comp_root / "m.gguf", b1);
        write_bytes(comp_root / "mm1.gguf", "mmproj-one");
        write_bytes(comp_root / "mm2.gguf", "mmproj-two");
        const std::string sm1 = q4::check::sha256_hex("mmproj-one", 10);
        const std::string sm2 = q4::check::sha256_hex("mmproj-two", 10);
        q4::check::shard_set_spec dup_mm;
        dup_mm.model_root = path_u8(comp_root);
        dup_mm.model_id = "qwen4moe";
        dup_mm.approved_revision = "rev-dup";
        dup_mm.release_choice_id = "Q4_K_M";
        dup_mm.members = {
            {"m.gguf", b1.size(), true, {s1}, 0, 0, "model", "", "Q4_K_M", "rev-dup", true},
            {"mm1.gguf", 10, true, {sm1}, 0, 0, "mmproj", "", "", "rev-dup", true},
            {"mm2.gguf", 10, true, {sm2}, 0, 0, "mmproj", "", "", "rev-dup", true},
        };
        require(!q4::check::verify_rooted_shard_set(dup_mm).ok,
                "H3/P1-02: competing duplicate mmproj companions rejected in verify_rooted_shard_set");

        // ple + engram share the table role and MUST NOT both combine in one release selection!
        dup_mm.members[1].role = "ple";
        dup_mm.members[2].role = "engram";
        require(!q4::check::verify_rooted_shard_set(dup_mm).ok,
                "H3/P1-02: competing ple + engram companions rejected in verify_rooted_shard_set");

        // build_release_choice_from_manifest rejects competing unlabelled mmproj companions AND unlabelled primaries!
        const std::string base_m = q4::check::builtin_manifest();
        const size_t base_kf = base_m.find("\"known_files\"");
        require(base_kf != std::string::npos, "H3/P1-02: locate known_files in builtin manifest");
        auto make_manifest_with_files = [&](const std::string & rev, const std::string & files_json) -> std::string {
            return base_m.substr(0, base_kf) +
                   "\"known_files\":{\"repo\":\"test/repo\",\"revision\":\"" + rev +
                   "\",\"model_id\":\"qwen4moe\",\"files\":[" + files_json + "]}}";
        };
        const std::string dup_manifest_json = make_manifest_with_files(
            "rev-x",
            "{\"path\":\"Q4_K_M/m.gguf\",\"size\":10,\"sha256\":\"" + sm1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\"},"
            "{\"path\":\"mmproj-a.gguf\",\"size\":10,\"sha256\":\"" + sm1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mmproj\"},"
            "{\"path\":\"mmproj-b.gguf\",\"size\":10,\"sha256\":\"" + sm2 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mmproj\"}");
        q4::check::shard_set_spec built;
        std::string berr;
        require(!q4::check::build_release_choice_from_manifest(
                    path_u8(comp_root), "rev-x", "Q4_K_M", built, berr, dup_manifest_json, "qwen4moe",
                    {"mmproj-a.gguf", "mmproj-b.gguf"}) &&
                    berr.find("mmproj") != std::string::npos,
                "H3/P1-02: build_release_choice_from_manifest rejects two competing mmproj companions: " + berr);

        const std::string unlab_prim_json = make_manifest_with_files(
            "rev-x",
            "{\"path\":\"Q4_K_M/m.gguf\",\"size\":10,\"sha256\":\"" + sm1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"Q4_K_M\"},"
            "{\"path\":\"Q4_K_M/extra_unlabelled.gguf\",\"size\":10,\"sha256\":\"" + sm2 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\"}");
        require(!q4::check::build_release_choice_from_manifest(
                    path_u8(comp_root), "rev-x", "Q4_K_M", built, berr, unlab_prim_json, "qwen4moe") &&
                    berr.find("unlabelled") != std::string::npos,
                "H3/P1-02: build_release_choice_from_manifest rejects unlabelled extra primary in explicit-label path: " + berr);

        // P1-02 R5:
        // (1) Unlabelled non-primary companion in labelled manifest rejected WITHOUT shared/shared_choices,
        //     and accepted ONLY when shared_choices explicitly permits the choice!
        // (2) Omitting a same-choice companion yields approved_file (NOT approved_release)!
        // (3) Multi-part non-model companion rejected across q4_check, inspect, and q4_model!
        const fs::path p12_root = td.path / "p12_choice_roster";
        write_bytes(p12_root / "Q4_K_M" / "m.gguf", b1);
        write_bytes(p12_root / "mmproj-shared.gguf", "mmproj-one");
        write_bytes(p12_root / "Q4_K_M" / "mtp-q4.gguf", "mmproj-two");
        const std::string p12_unlab_comp = make_manifest_with_files(
            "rev-p12",
            "{\"path\":\"Q4_K_M/m.gguf\",\"size\":" + std::to_string(b1.size()) + ",\"sha256\":\"" + s1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"Q4_K_M\"},"
            "{\"path\":\"mmproj-shared.gguf\",\"size\":10,\"sha256\":\"" + sm1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mmproj\"}");
        require(!q4::check::build_release_choice_from_manifest(
                    path_u8(p12_root), "rev-p12", "Q4_K_M", built, berr, p12_unlab_comp, "qwen4moe") &&
                    berr.find("shared") != std::string::npos,
                "H3/P1-02: unlabelled non-primary companion in labelled manifest rejected without shared/shared_choices: " + berr);

        const std::string p12_shared_comp = make_manifest_with_files(
            "rev-p12",
            "{\"path\":\"Q4_K_M/m.gguf\",\"size\":" + std::to_string(b1.size()) + ",\"sha256\":\"" + s1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"Q4_K_M\"},"
            "{\"path\":\"Q4_K_M/mtp-q4.gguf\",\"size\":10,\"sha256\":\"" + sm2 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mtp\",\"release_choice_id\":\"Q4_K_M\"},"
            "{\"path\":\"mmproj-shared.gguf\",\"size\":10,\"sha256\":\"" + sm1 + "\",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mmproj\",\"shared_choices\":[\"Q4_K_M\"]}");
        require(q4::check::build_release_choice_from_manifest(
                    path_u8(p12_root), "rev-p12", "Q4_K_M", built, berr, p12_shared_comp, "qwen4moe") &&
                    built.members.size() == 3u && built.complete_release_roster,
                "H3/P1-02: shared_choices companion accepted in complete release choice roster: " + berr);

        // Omitting same-choice companion mtp-q4.gguf via build_shard_set_from_manifest yields approved_file (NOT approved_release)!
        q4::check::shard_set_spec subset_spec;
        std::string sub_err;
        require(q4::check::build_shard_set_from_manifest(
                    path_u8(p12_root), "rev-p12", {"Q4_K_M/m.gguf", "mmproj-shared.gguf"},
                    subset_spec, sub_err, p12_shared_comp, "qwen4moe") &&
                    !subset_spec.complete_release_roster,
                "H3/P1-02: omitting same-choice companion marks complete_release_roster=false: " + sub_err);
        subset_spec.reject_unexpected_files = false;
        const auto v_sub = q4::check::verify_rooted_shard_set(subset_spec);
        require(v_sub.ok && v_sub.kind == q4::h3::proof_kind::approved_file && !v_sub.is_approved_release(),
                "H3/P1-02: subset missing same-choice companion emits approved_file (NOT approved_release)");

        // Multi-part non-model companion rejected consistently!
        q4::check::shard_set_spec mp_comp = good_spec;
        mp_comp.members.push_back(
            {"Q4_K_M/mmproj-00001-of-00002.gguf", 10, true, {sm1}, 1, 2, "mmproj", "", "Q4_K_M", "rev-2026-1228", true});
        require(!q4::check::verify_rooted_shard_set(mp_comp).ok,
                "H3/P1-02: multi-part non-model companion rejected in verify_rooted_shard_set");
    }

    // 4b. Mandatory companion role missing -> MUST FAIL (P1-02)!
    {
        auto need_comp = good_spec;
        need_comp.required_companion_roles = {"ple"};
        const auto bad = q4::check::verify_rooted_shard_set(need_comp);
        require(!bad.ok && bad.error.find("mandatory companion role") != std::string::npos,
                "H3/P1-02: missing mandatory companion role fails verification");
    }

    // 4c. Cross-choice mixing -> MUST FAIL (P1-02)!
    {
        auto cross_choice = good_spec;
        cross_choice.members[1].release_choice_id = "Q8_0";
        const auto bad = q4::check::verify_rooted_shard_set(cross_choice);
        require(!bad.ok && bad.error.find("cross-choice") != std::string::npos,
                "H3/P1-02: mixing incompatible release choices fails");
    }

    // 4d. Added stray file AFTER verification -> revalidate_verified_shard_set catches it on reuse (P1-03)!
    {
        write_bytes(root / "Q4_K_M" / "added_after_verify.gguf", "injected-after-verify");
        std::string rerr;
        require(!q4::check::revalidate_verified_shard_set(*vset, rerr, false) &&
                rerr.find("unexpected file") != std::string::npos,
                "H3/P1-03: added file after verification is caught on reuse revalidation");
        std::error_code ec;
        fs::remove(root / "Q4_K_M" / "added_after_verify.gguf", ec);
    }

    // 4e. Hard-link duplicate physical file object across two distinct relative paths -> MUST FAIL (P1-02)!
#if !defined(_WIN32)
    {
        const fs::path hl_root = td.path / "hardlink_root";
        write_bytes(hl_root / "a.gguf", "identical-bytes-for-hardlink-test");
        std::error_code ec;
        fs::create_hard_link(hl_root / "a.gguf", hl_root / "b.gguf", ec);
        if (!ec) {
            const std::string hb = "identical-bytes-for-hardlink-test";
            const std::string hs = q4::check::sha256_hex(hb.data(), hb.size());
            q4::check::shard_set_spec hl_spec;
            hl_spec.model_root = path_u8(hl_root);
            hl_spec.approved_revision = "rev-hl";
            hl_spec.members = {
                {"a.gguf", hb.size(), true, {hs}, 0, 0, "model", "", "", "rev-hl", true},
                {"b.gguf", hb.size(), true, {hs}, 0, 0, "mtp", "", "", "rev-hl", true},
            };
            const auto bad = q4::check::verify_rooted_shard_set(hl_spec);
            require(!bad.ok && bad.error.find("duplicate physical file object") != std::string::npos,
                    "H3/P1-02: hard-link duplicate physical file object rejected");
        }
    }
#endif

    // 4f. Moved root (Windows sharing-safe per P1-08!):
    //     On Windows, pinned handles refuse rename/overwrite until ownership is explicitly released;
    //     rebind_moved_shard_set re-anchors and preserves approved_release + unexpected-file checking!
    {
        const fs::path moved_root = td.path / "moved_model_root";
        std::error_code ec;
#if defined(_WIN32)
        // P1-03 + P1-08: While pinned, Windows FILE_SHARE_READ-only handles refuse write with ERROR_SHARING_VIOLATION and rename!
        {
            const std::wstring wtarget = (root / "Q4_K_M" / "hy4-engram-00002-of-00002.gguf").wstring();
            HANDLE wh = CreateFileW(wtarget.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            const DWORD werr = GetLastError();
            if (wh != INVALID_HANDLE_VALUE) CloseHandle(wh);
            require(wh == INVALID_HANDLE_VALUE && werr == ERROR_SHARING_VIOLATION,
                    "H3/P1-03/P1-08: Windows refuses write to pinned verified shard with ERROR_SHARING_VIOLATION");
        }
        fs::rename(root, moved_root, ec);
        require(static_cast<bool>(ec) &&
                    (ec.value() == ERROR_SHARING_VIOLATION || ec.value() == ERROR_ACCESS_DENIED),
                "H3/P1-08: Windows refuses moving root while verified handles remain pinned with exact sharing/access error");
        ec.clear();
        vset->release_handles();
#endif
        fs::rename(root, moved_root, ec);
        require(!ec, "H3: moved model root on disk");
        std::string merr;
        require(!q4::check::revalidate_verified_shard_set(*vset, merr, false),
                "H3: revalidating old root path after move fails closed");
        const auto rebound = std::make_shared<q4::check::verified_shard_set>(
            q4::check::rebind_moved_shard_set(*vset, path_u8(moved_root)));
        require(rebound->ok && rebound->is_approved_release() && rebound->members.size() == 2u,
                "H3/P1-03: explicit rebind_moved_shard_set succeeds at new location and preserves approved_release");
        auto opened = q4::gguf_model_file::open_verified(rebound);
        require(opened && opened->n_parts() == 2u,
                "H3: open_verified succeeds after explicit move rebind");
        opened.reset();

        // Stray file added to moved root MUST be caught by revalidate_verified_shard_set (P1-03)!
        write_bytes(moved_root / "Q4_K_M" / "stray_after_rebind.gguf", "stray");
        std::string sterr;
        require(!q4::check::revalidate_verified_shard_set(*rebound, sterr, false) &&
                sterr.find("unexpected file") != std::string::npos,
                "H3/P1-03: unexpected file inside moved root is caught on reuse revalidation");
        fs::remove(moved_root / "Q4_K_M" / "stray_after_rebind.gguf", ec);

        // 4g. In-place byte modification AND unlink+recreate object replacement both caught (P1-03),
        //     AND on POSIX an already-opened mapping stays immune to concurrent O_WRONLY overwrite!
        const fs::path target_p = moved_root / "Q4_K_M" / "hy4-engram-00002-of-00002.gguf";
        std::string mutated = b2;
        mutated[mutated.size() - 1] ^= 0x55;
#if defined(_WIN32)
        rebound->release_handles();
#else
        // POSIX P1-03: Open live mapping BEFORE concurrent O_WRONLY in-place overwrite!
        auto live_opened = q4::gguf_model_file::open_verified(rebound);
        const auto * live_t = live_opened->tensor("blk.0.attn_norm.weight");
        require(live_t != nullptr, "H3/P1-03: live opened mapping resolves tensor before in-place write");
        const std::vector<unsigned char> before_bytes(
            static_cast<const unsigned char *>(live_t->data),
            static_cast<const unsigned char *>(live_t->data) + 16);
        {
            const int wfd = ::open(path_u8(target_p).c_str(), O_WRONLY);
            require(wfd >= 0, "H3/P1-03: open POSIX shard O_WRONLY for concurrent overwrite test");
            if (wfd >= 0) {
                const uint64_t fsz = b2.size();
                if (fsz >= 16) {
                    std::vector<unsigned char> poison(16, 0xA5);
                    const ssize_t wr = ::pwrite(wfd, poison.data(), poison.size(), static_cast<off_t>(fsz - 16));
                    require(wr == static_cast<ssize_t>(poison.size()), "H3/P1-03: pwrite poison bytes succeeded");
                }
                ::close(wfd);
            }
        }
        // Already-opened mapping stays 100% immutable (verified anonymous snapshot), while NEXT open fails closed!
        const std::vector<unsigned char> after_bytes(
            static_cast<const unsigned char *>(live_t->data),
            static_cast<const unsigned char *>(live_t->data) + 16);
        require(before_bytes == after_bytes,
                "H3/P1-03: POSIX live verified mapping stays immutable across concurrent O_WRONLY overwrite");
        bool next_open_rejected = false;
        try {
            (void)q4::gguf_model_file::open_verified(rebound);
        } catch (...) {
            next_open_rejected = true;
        }
        require(next_open_rejected,
                "H3/P1-03: next open_verified on rebound proof rejects in-place modified shard bytes");
        live_opened.reset();
        // Restore b2 before final mutation/recreate checks below:
        {
            const int wfd = ::open(path_u8(target_p).c_str(), O_WRONLY);
            if (wfd >= 0) {
                const ssize_t rw = ::pwrite(wfd, b2.data(), b2.size(), 0);
                require(rw == static_cast<ssize_t>(b2.size()), "H3/P1-03: restored original shard bytes");
                ::close(wfd);
            }
        }
#endif
        // In-place byte modification (same inode, same size, changed byte):
        {
            std::fstream io(target_p, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(static_cast<std::streamoff>(mutated.size() - 1));
            io.put(mutated.back());
            io.flush();
        }
        std::string serr;
        require(!q4::check::revalidate_verified_shard_set(*rebound, serr, true),
                "H3/P1-03: in-place same-size byte modification fails revalidation");
        // Unlink and recreate with original bytes (different inode / object replacement):
        fs::remove(target_p, ec);
        write_bytes(target_p, b2);
        std::string rep_err;
        require(!q4::check::revalidate_verified_shard_set(*rebound, rep_err, false),
                "H3/P1-03: unlink + recreate object replacement caught even without rehash");
    }

    // 5. N-P1-01 + N-P0-02 + N-P1-02:
    //    - Sibling Q8_0/ + MTP/ + engram/ + root mmproj + mixed-name split via verify_local_model_files
    //    - Equal-shape different-head-offsets PLE companion REJECTED BEFORE merge (N-P0-02)!
    //    - Non-table-only PLE companion REJECTED (N-P0-02)!
    //    - Split GGUF structural checks: missing split.count on part 2, missing split.tensors.count,
    //      overstated backbone tensor count, and companion masking missing backbone tensor (N-P1-02)!
    {
        // 5a. Sibling package layout (Q8_0/ + MTP/ + engram/ + root mmproj) with mixed-name split!
        const fs::path pkg = td.path / "shipped_layout_pkg";
        MiniGguf p1, p2, mtp_g, ple_g, mm_g;
        p1.add_str("general.architecture", "qwen4exp");
        p1.add_str("tokenizer.ggml.pre", "qwen4");
        p1.add_u16("split.no", 0);
        p1.add_u16("split.count", 2);
        p1.add_u32("split.tensors.count", 2);
        p1.add_u32("qwen4exp.block_count", 2);
        p1.add_u32("qwen4exp.embedding_length", 64);
        p1.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
        p1.add_u32("qwen4exp.nextn_predict_layers", 1);
        p1.add_u32_arr("qwen4exp.ple.layers", {0});
        p1.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 0});
        p1.add_u32_arr("qwen4exp.ple.head_offsets", {0, 16});
        p1.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16, 16});
        p1.add_f32("token_embd.weight", {64, 32});
        p1.write(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf");

        p2.add_u16("split.no", 1);
        p2.add_u16("split.count", 2);
        p2.add_u32("split.tensors.count", 2);
        p2.add_f32("output_norm.weight", {64});
        p2.write(pkg / "Q8_0" / "Qwen4-engram-Q8_0-00002-of-00002.gguf");  // shipped mixed-name Engram split part 2!

        mtp_g.add_str("general.architecture", "qwen4exp");
        mtp_g.add_u32("qwen4exp.block_count", 2);
        mtp_g.add_u32("qwen4exp.embedding_length", 64);
        mtp_g.add_u32("qwen4exp.nextn_predict_layers", 1);
        mtp_g.add_f32("blk.1.nextn.eh_proj.weight", {128, 64});
        mtp_g.add_f32("blk.1.nextn.enorm.weight", {64});
        mtp_g.write(pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf");

        ple_g.add_str("general.architecture", "qwen4exp");
        ple_g.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
        ple_g.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 0});
        ple_g.add_u32_arr("qwen4exp.ple.head_offsets", {0, 16});
        ple_g.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16, 16});
        ple_g.add_f32("per_layer_token_embd.weight", {16, 32});
        ple_g.write(pkg / "engram" / "Qwen4-engram-Q8_0.gguf_file");

        mm_g.add_str("general.architecture", "clip");
        mm_g.add_f32("v.patch_embd.weight", {4, 4});
        mm_g.write(pkg / "mmproj-BF16.gguf");

        const auto lv = std::make_shared<q4::check::verified_shard_set>(q4::check::verify_local_model_files(
            path_u8(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {},
            path_u8(pkg / "engram" / "Qwen4-engram-Q8_0.gguf_file"),
            path_u8(pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf"),
            path_u8(pkg / "mmproj-BF16.gguf")));
        require(lv->ok && lv->kind == q4::h3::proof_kind::local_unapproved && !lv->is_approved_release() &&
                lv->members.size() == 5u,
                "H3/N-P1-01/P1-01: sibling Q8_0/ + MTP/ + engram/ + mmproj + mixed-name split verifies as local_unapproved: " + lv->error);
        {
            auto opened = q4::gguf_model_file::open_verified(lv, /*merge_ple=*/true);
            require(opened && opened->n_parts() == 3u && opened->tensor("per_layer_token_embd.weight") != nullptr,
                    "H3/N-P1-01/N-P0-02: valid matching sibling PLE merges cleanly through open_verified");
        }

        // 5b. N-P0-02: Adversarial equal-shape ([16, 32]) PLE table with DIFFERENT head_offsets -> REJECTED BEFORE MERGE!
        MiniGguf bad_ple;
        bad_ple.add_str("general.architecture", "qwen4exp");
        bad_ple.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
        bad_ple.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 0});
        bad_ple.add_u32_arr("qwen4exp.ple.head_offsets", {0, 8});  // WRONG head_offsets, SAME shape [16,32]!
        bad_ple.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16, 16});
        bad_ple.add_f32("per_layer_token_embd.weight", {16, 32});
        bad_ple.write(pkg / "engram" / "bad-offsets-engram.gguf_file");

        const auto lv_bad_ple = std::make_shared<q4::check::verified_shard_set>(q4::check::verify_local_model_files(
            path_u8(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {},
            path_u8(pkg / "engram" / "bad-offsets-engram.gguf_file"), "", ""));
        require(lv_bad_ple->ok, "H3/N-P0-02: adversarial equal-shape PLE files verified for open test");
        bool ple_rejected = false;
        try {
            (void)q4::gguf_model_file::open_verified(lv_bad_ple, /*merge_ple=*/true);
        } catch (const std::exception & e) {
            ple_rejected = std::string(e.what()).find("head_offsets") != std::string::npos;
        }
        require(ple_rejected, "H3/N-P0-02: equal-shape PLE table with mismatched head_offsets rejected BEFORE merge");

        // 5c. N-P0-02: Non-table-only GGUF passed as --ple (contains extra non-PLE tensor) -> REJECTED!
        MiniGguf non_table_ple;
        non_table_ple.add_str("general.architecture", "qwen4exp");
        non_table_ple.add_f32("per_layer_token_embd.weight", {16, 32});
        non_table_ple.add_f32("sneaky_extra_tensor.weight", {4});
        non_table_ple.write(pkg / "engram" / "non-table-ple.gguf_file");
        const auto lv_non_tbl = std::make_shared<q4::check::verified_shard_set>(q4::check::verify_local_model_files(
            path_u8(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {},
            path_u8(pkg / "engram" / "non-table-ple.gguf_file"), "", ""));
        bool non_tbl_rejected = false;
        try {
            (void)q4::gguf_model_file::open_verified(lv_non_tbl, /*merge_ple=*/true);
        } catch (const std::exception & e) {
            const std::string msg = e.what();
            non_tbl_rejected = msg.find("not a table-only file") != std::string::npos ||
                               msg.find("not a PLE table") != std::string::npos;
        }
        require(non_tbl_rejected, "H3/N-P0-02: non-table-only GGUF passed as PLE companion is rejected");

        // 5d. N-P1-02: Split GGUF structural invariants!
        const auto check_split_fails = [&](const std::string & tag, const MiniGguf & s1_g, const MiniGguf & s2_g,
                                           const fs::path & extra_ple) {
            const fs::path sd = td.path / ("split_bad_" + tag);
            s1_g.write(sd / "m-00001-of-00002.gguf");
            s2_g.write(sd / "m-00002-of-00002.gguf");
            const auto sv = std::make_shared<q4::check::verified_shard_set>(q4::check::verify_local_model_files(
                path_u8(sd / "m-00001-of-00002.gguf"), {}, extra_ple.empty() ? "" : path_u8(extra_ple), "", ""));
            require(sv->ok, "H3/N-P1-02: setup files verified for " + tag);
            bool threw = false;
            try {
                (void)q4::gguf_model_file::open_verified(sv, /*merge_ple=*/true);
            } catch (const std::exception &) {
                threw = true;
            }
            require(threw, "H3/N-P1-02: rejected bad split structure: " + tag);
        };
        // Missing split.count on part 2:
        {
            MiniGguf s1 = p1, s2;
            s2.add_u16("split.no", 1);  // split.count omitted!
            s2.add_f32("output_norm.weight", {64});
            check_split_fails("missing_count_p2", s1, s2, {});
        }
        // Missing split.tensors.count:
        {
            MiniGguf s1;
            s1.add_str("general.architecture", "qwen4exp");
            s1.add_u16("split.no", 0);
            s1.add_u16("split.count", 2);
            s1.add_f32("token_embd.weight", {64, 32});
            check_split_fails("missing_tensors_count", s1, p2, {});
        }
        // Overstated backbone tensor count (3 tensors > split.tensors.count=2):
        {
            MiniGguf s1 = p1, s2 = p2;
            s2.add_f32("extra_backbone_tensor.weight", {64});
            check_split_fails("overstated_backbone_tensors", s1, s2, {});
        }
        // Extra PLE companion masking a missing backbone tensor (backbone has 2, split.tensors.count=3, +1 PLE):
        {
            MiniGguf s1;
            s1.add_str("general.architecture", "qwen4exp");
            s1.add_u16("split.no", 0);
            s1.add_u16("split.count", 2);
            s1.add_u32("split.tensors.count", 3);  // expects 3 backbone tensors, only 2 exist!
            s1.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
            s1.add_u32_arr("qwen4exp.ple.layers", {0});
            s1.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 0});
            s1.add_u32_arr("qwen4exp.ple.head_offsets", {0, 16});
            s1.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {16, 16});
            s1.add_f32("token_embd.weight", {64, 32});
            const fs::path sd = td.path / "split_bad_masked_by_ple";
            ple_g.write(sd / "ple-table.gguf");
            check_split_fails("masked_by_ple", s1, p2, sd / "ple-table.gguf");
        }
        // N-P1-02 R4: Conflicting part-2 split.tensors.count, missing part-2 split.tensors.count, AND boolean split.tensors.count!
        {
            MiniGguf s2_conflict;
            s2_conflict.add_u16("split.no", 1);
            s2_conflict.add_u16("split.count", 2);
            s2_conflict.add_u32("split.tensors.count", 3);  // conflicts with p1's 2!
            s2_conflict.add_f32("output_norm.weight", {64});
            check_split_fails("conflicting_p2_tensors_count", p1, s2_conflict, {});

            MiniGguf s2_missing;
            s2_missing.add_u16("split.no", 1);
            s2_missing.add_u16("split.count", 2);
            s2_missing.add_f32("output_norm.weight", {64});  // split.tensors.count omitted on part 2!
            check_split_fails("missing_p2_tensors_count", p1, s2_missing, {});

            MiniGguf s1_bool = p1;
            MiniGguf s2_bool;
            s2_bool.add_u16("split.no", 1);
            s2_bool.add_u16("split.count", 2);
            s2_bool.add_bool("split.tensors.count", true);  // boolean instead of integer!
            s2_bool.add_f32("output_norm.weight", {64});
            check_split_fails("boolean_p2_tensors_count", s1_bool, s2_bool, {});
        }

        // 5e. N-P1-01 R4: Per-companion path containment, duplicate conflicting role, unrelated mixed split,
        //     AND automatic anchored-package companion pairing when omitted!
        {
            // Accepting MTP/draft.gguf MUST NOT widen root to admit unrelated other/sub/table.gguf!
            ple_g.write(pkg / "other" / "sub" / "table.gguf");
            const auto bad_sub = q4::check::verify_local_model_files(
                path_u8(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {},
                path_u8(pkg / "other" / "sub" / "table.gguf"),
                path_u8(pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf"), "");
            require(!bad_sub.ok,
                    "H3/N-P1-01: accepting MTP/ companion does NOT widen root to admit unrelated other/sub/table.gguf");

            // Duplicate normalized path with conflicting role (--ple X and --mtp X) MUST FAIL!
            const auto bad_dup = q4::check::verify_local_model_files(
                path_u8(pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {},
                path_u8(pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf"),
                path_u8(pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf"), "");
            require(!bad_dup.ok,
                    "H3/N-P1-01: duplicate normalized path with conflicting companion roles is rejected");

            // Unrelated mixed-name split file in same folder MUST NOT pair as shard 2!
            const fs::path bad_mix = td.path / "bad_mixed_split";
            p1.write(bad_mix / "Qwen4-Q8_0-00001-of-00002.gguf");
            p2.write(bad_mix / "UnrelatedModel-00002-of-00002.gguf");
            const auto v_unrel = q4::check::verify_local_model_files(
                path_u8(bad_mix / "Qwen4-Q8_0-00001-of-00002.gguf"), {}, "", "", "");
            require(!v_unrel.ok,
                    "H3/N-P1-01: unrelated mixed-name split file in same directory is NOT paired");

            // Automatic anchored-package pairing restores omitted neighboring PLE/MTP companions!
            const fs::path auto_pkg = td.path / "auto_pair_pkg";
            p1.write(auto_pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf");
            p2.write(auto_pkg / "Q8_0" / "Qwen4-Q8_0-00002-of-00002.gguf");
            mtp_g.write(auto_pkg / "MTP" / "mtp-Qwen4-Q8_0.gguf");
            ple_g.write(auto_pkg / "engram" / "Qwen4-engram-Q8_0.gguf");
            const auto v_auto = q4::check::verify_local_model_files(
                path_u8(auto_pkg / "Q8_0" / "Qwen4-Q8_0-00001-of-00002.gguf"), {}, "", "", "");
            bool found_auto_ple = false, found_auto_mtp = false;
            for (const auto & m : v_auto.members) {
                if (m.role == "ple" || m.role == "engram") found_auto_ple = true;
                if (m.role == "mtp") found_auto_mtp = true;
            }
            require(v_auto.ok && found_auto_ple && found_auto_mtp,
                    "H3/N-P1-01: automatic anchored-package pairing finds omitted sibling PLE and MTP companions: " + v_auto.error);
        }

        // 5f. N-P0-02 + P1-01 + R3-P2-01:
        //     - Direct merge_ple=false (model::load_verified) bad-offset & extra-tensor rejections + "engram" role!
        //     - inspect_verified_model tensor_types histogram computed from FINAL merged tensors (addition + F32->F16 replacement)!
        {
            const fs::path hist_pkg = td.path / "ple_hist_pkg";
            MiniGguf qbase;
            constexpr uint32_t E = 64, HC = 2, HC_DIM = E * HC, HC_LR = 8;
            constexpr uint32_t H = 2, KVH = 1, HD = 32, NROT = 16, NE = 4, V = 32;
            constexpr uint32_t FF = 32, SHFF = 32, SC = 4, SS = 16, SDT = 2, SGRP = 1;
            constexpr uint32_t SINNER = SS * SDT, KDIM = SS * SGRP, CDIM = 2 * KDIM + SINNER;
            constexpr uint32_t IH = 2, ID = 16, ITOP = 8;
            qbase.add_str("general.architecture", "qwen4exp");
            qbase.add_str("tokenizer.ggml.pre", "qwen4");
            qbase.add_u32("qwen4exp.vocab_size", V);
            qbase.add_u32("qwen4exp.block_count", 2);
            qbase.add_u32("qwen4exp.context_length", 256);
            qbase.add_u32("qwen4exp.embedding_length", E);
            qbase.add_f32_kv("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
            qbase.add_u32("qwen4exp.attention.head_count", H);
            qbase.add_u32("qwen4exp.attention.head_count_kv", KVH);
            qbase.add_u32("qwen4exp.attention.key_length", HD);
            qbase.add_u32("qwen4exp.attention.value_length", HD);
            qbase.add_u32("qwen4exp.expert_count", NE);
            qbase.add_u32("qwen4exp.expert_used_count", 2);
            qbase.add_u32("qwen4exp.expert_feed_forward_length", FF);
            qbase.add_u32("qwen4exp.expert_shared_feed_forward_length", SHFF);
            qbase.add_u32("qwen4exp.rope.dimension_count", NROT);
            qbase.add_u32_arr("qwen4exp.rope.dimension_sections", {4, 2, 2, 0});
            qbase.add_f32_kv("qwen4exp.rope.freq_base", 1000000.0f);
            qbase.add_u32("qwen4exp.hyper_connection.count", HC);
            qbase.add_u32("qwen4exp.hyper_connection.low_rank", HC_LR);
            qbase.add_u32("qwen4exp.ssm.conv_kernel", SC);
            qbase.add_u32("qwen4exp.ssm.inner_size", SINNER);
            qbase.add_u32("qwen4exp.ssm.state_size", SS);
            qbase.add_u32("qwen4exp.ssm.time_step_rank", SDT);
            qbase.add_u32("qwen4exp.ssm.group_count", SGRP);
            qbase.add_u32("qwen4exp.attention.indexer.head_count", IH);
            qbase.add_u32("qwen4exp.attention.indexer.key_length", ID);
            qbase.add_u32("qwen4exp.attention.indexer.top_k", ITOP);
            qbase.add_u32_arr("qwen4exp.attention.compress_ratios", {0, 4});
            qbase.add_u32_arr("qwen4exp.attention.recurrent_layers", {1, 0});
            qbase.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
            qbase.add_u32_arr("qwen4exp.ple.layers", {0});
            qbase.add_u32("qwen4exp.ple.ngram_size", 3);
            qbase.add_u32("qwen4exp.ple.heads_per_ngram", 2);
            qbase.add_u32("qwen4exp.ple.conv_kernel", 4);
            qbase.add_u32("qwen4exp.ple.eos_token_id", 0);
            qbase.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 2, 3});
            qbase.add_u32_arr("qwen4exp.ple.head_offsets", {0, 8, 16, 24});
            qbase.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {8, 8, 8, 8});
            qbase.add_str_arr("tokenizer.ggml.tokens", std::vector<std::string>(V, "t"));
            qbase.add_f32("token_embd.weight", {E, V});
            qbase.add_f32("output.weight", {E, V});
            qbase.add_f32("output_hc_norm.weight", {E, HC});
            qbase.add_f32("output_hc_down.weight", {HC_DIM, HC_LR});
            qbase.add_f32("output_hc_up.weight", {HC_LR, HC_DIM});
            const int64_t nq = static_cast<int64_t>(H) * HD;
            const int64_t nkv = static_cast<int64_t>(KVH) * HD;
            for (uint32_t l = 0; l < 2; ++l) {
                const std::string p = "blk." + std::to_string(l) + ".";
                qbase.add_f32(p + "hc_attn_norm.weight", {E, HC});
                qbase.add_f32(p + "hc_attn_up.weight", {HC_LR, HC_DIM});
                qbase.add_f32(p + "hc_attn_down_inject.weight", {HC_DIM, HC_LR + HC});
                qbase.add_f32(p + "hc_ffn_norm.weight", {E, HC});
                qbase.add_f32(p + "hc_ffn_up.weight", {HC_LR, HC_DIM});
                qbase.add_f32(p + "hc_ffn_down_inject.weight", {HC_DIM, HC_LR + HC});
                if (l == 0) {
                    qbase.add_f32(p + "attn_qkv_gate.weight", {E, CDIM + SINNER});
                    qbase.add_f32(p + "ssm_conv1d.weight", {SC, CDIM});
                    qbase.add_f32(p + "ssm_dt.bias", {SDT});
                    qbase.add_f32(p + "ssm_a", {SDT});
                    qbase.add_f32(p + "ssm_beta_alpha.weight", {E, 2 * SDT});
                    qbase.add_f32(p + "ssm_norm.weight", {SS});
                    qbase.add_f32(p + "ssm_out.weight", {SINNER, E});
                    qbase.add_f32(p + "ple_key.weight", {E, HC_DIM});
                    qbase.add_f32(p + "ple_value.weight", {E, E});
                    qbase.add_f32(p + "ple_norm_key.weight", {E, HC});
                    qbase.add_f32(p + "ple_norm_query.weight", {E, HC});
                    qbase.add_f32(p + "ple_norm_conv.weight", {E, HC});
                    qbase.add_f32(p + "ple_conv1d.weight", {4, 1, HC_DIM});
                } else {
                    qbase.add_f32(p + "attn_q.weight", {E, 2 * nq});
                    qbase.add_f32(p + "attn_k.weight", {E, nkv});
                    qbase.add_f32(p + "attn_v.weight", {E, nkv});
                    qbase.add_f32(p + "attn_output.weight", {nq, E});
                    qbase.add_f32(p + "attn_q_norm.weight", {HD});
                    qbase.add_f32(p + "attn_k_norm.weight", {HD});
                    qbase.add_f32(p + "indexer.q_proj.weight", {E, IH * ID});
                    qbase.add_f32(p + "indexer.k_proj.weight", {E, ID});
                    qbase.add_f32(p + "indexer.q_norm.weight", {ID});
                    qbase.add_f32(p + "indexer.k_norm.weight", {ID});
                }
                qbase.add_f32(p + "ffn_gate_inp.weight", {E, NE});
                qbase.add_f32(p + "ffn_down_exps.weight", {FF, E, NE});
                qbase.add_f32(p + "ffn_gate_up_exps.weight", {E, 2 * FF, NE});
                qbase.add_f32(p + "ffn_gate_inp_shexp.weight", {E});
                qbase.add_f32(p + "ffn_gate_shexp.weight", {E, SHFF});
                qbase.add_f32(p + "ffn_up_shexp.weight", {E, SHFF});
                qbase.add_f32(p + "ffn_down_shexp.weight", {SHFF, E});
            }
            const fs::path base_no_tbl = hist_pkg / "q4_base.gguf";
            qbase.write(base_no_tbl, true);

            // Base WITH existing F32 per_layer_token_embd.weight to test type-changing replacement (F32 -> F16)!
            MiniGguf qbase_with_f32_tbl = qbase;
            qbase_with_f32_tbl.add_f32("per_layer_token_embd.weight", {16, 32});
            const fs::path base_with_tbl = hist_pkg / "q4_base_with_f32_tbl.gguf";
            qbase_with_f32_tbl.write(base_with_tbl, true);

            // F16 PLE table!
            MiniGguf ple_f16;
            ple_f16.add_str("general.architecture", "qwen4exp");
            ple_f16.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
            ple_f16.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 2, 3});
            ple_f16.add_u32_arr("qwen4exp.ple.head_offsets", {0, 8, 16, 24});
            ple_f16.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {8, 8, 8, 8});
            ple_f16.add_f16("per_layer_token_embd.weight", {16, 32});
            const fs::path ple_f16_p = hist_pkg / "ple_f16.gguf";
            ple_f16.write(ple_f16_p, true);

            // Equal-shape PLE with bad head_offsets matching qbase's 4 heads!
            MiniGguf bad_ple_5f;
            bad_ple_5f.add_str("general.architecture", "qwen4exp");
            bad_ple_5f.add_u32("qwen4exp.embedding_length_per_layer_input", 16);
            bad_ple_5f.add_u32_arr("qwen4exp.ple.layer_multipliers", {1, 2, 3});
            bad_ple_5f.add_u32_arr("qwen4exp.ple.head_offsets", {0, 4, 16, 24});
            bad_ple_5f.add_u32_arr("qwen4exp.ple.head_vocab_sizes", {8, 8, 8, 8});
            bad_ple_5f.add_f16("per_layer_token_embd.weight", {16, 32});

            auto sum_hist = [](const std::map<std::string, uint64_t> & h) -> uint64_t {
                uint64_t s = 0;
                for (const auto & kv : h) s += kv.second;
                return s;
            };
            // (1) PLE addition: f16 appears in tensor_types AND sum == total_tensors!
            const auto v_add = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(base_no_tbl), {}, path_u8(ple_f16_p), "", ""));
            const auto ir_add = maya::exec::inspect_verified_model(v_add);
            require(ir_add.tensor_map.total_tensors > 0 &&
                    ir_add.tensor_types.count("f16") == 1u && ir_add.tensor_types.at("f16") == 1u &&
                    sum_hist(ir_add.tensor_types) == ir_add.tensor_map.total_tensors,
                    "H3/R3-P2-01: inspect tensor_types histogram reflects added PLE tensor and sums to total_tensors");

            // (2) PLE replacement (f32 -> f16): f16 count == 1, f32 count matches base without table, and sum == total_tensors!
            const auto v_rep = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(base_with_tbl), {}, path_u8(ple_f16_p), "", ""));
            const auto ir_rep = maya::exec::inspect_verified_model(v_rep);
            require(ir_rep.tensor_map.total_tensors > 0 &&
                    ir_rep.tensor_types.count("f16") == 1u && ir_rep.tensor_types.at("f16") == 1u &&
                    ir_rep.tensor_types.at("f32") == ir_add.tensor_types.at("f32") &&
                    sum_hist(ir_rep.tensor_types) == ir_rep.tensor_map.total_tensors,
                    "H3/R3-P2-01: inspect tensor_types histogram updates on PLE type replacement (f32->f16) with exact sum");

            // (3) Direct merge_ple=false (model::load_verified) tests (N-P0-02 + P1-01 + P2-02)!
            //     (a) Valid "engram" role recognized by model::load_verified!
            auto v_engram = std::make_shared<q4::check::verified_shard_set>(*v_add);
            for (auto & m : v_engram->members) {
                if (m.role == "ple") m.role = "engram";
            }
            {
                q4::load_options lo;
                auto loaded_m = q4::model::load_verified(v_engram, lo);
                require(loaded_m && loaded_m->file().tensor("per_layer_token_embd.weight") != nullptr,
                        "H3/P1-01: model::load_verified recognizes 'engram' role companion directly (merge_ple=false path)");
            }
            //     (b) Bad head_offsets PLE rejected directly in model::load_verified (merge_ple=false path)!
            bad_ple_5f.write(hist_pkg / "bad_off_ple.gguf");
            const auto v_bad_off = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(base_no_tbl), {}, path_u8(hist_pkg / "bad_off_ple.gguf"), "", ""));
            bool lv_off_rej = false;
            try {
                q4::load_options lo;
                (void)q4::model::load_verified(v_bad_off, lo);
            } catch (const std::exception & e) {
                lv_off_rej = std::string(e.what()).find("head_offsets") != std::string::npos;
            }
            require(lv_off_rej, "H3/N-P0-02/P2-02: model::load_verified (merge_ple=false) rejects mismatched PLE head_offsets");

            //     (c) Extra non-PLE tensor rejected directly in model::load_verified (merge_ple=false path)!
            non_table_ple.write(hist_pkg / "extra_tensor_ple.gguf");
            const auto v_ext_tbl = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(base_no_tbl), {}, path_u8(hist_pkg / "extra_tensor_ple.gguf"), "", ""));
            bool lv_ext_rej = false;
            try {
                q4::load_options lo;
                (void)q4::model::load_verified(v_ext_tbl, lo);
            } catch (...) {
                lv_ext_rej = true;
            }
            require(lv_ext_rej, "H3/N-P0-02/P2-02: model::load_verified (merge_ple=false) rejects extra non-PLE tensor");
        }

        // 5g. R3-P1-03 + P1-01: FITQ/EXL3 directory with explicit --mmproj/--ple inside the dir preserves
        //     explicit role, excludes it from "model", rejects conflicting duplicate roles, and single-file
        //     FITQ pins sibling config.json/tokenizer.json as role "metadata"!
        {
            const fs::path fitq_dir = td.path / "fitq_explicit_roles_dir";
            write_bytes(fitq_dir / "model-00001.fitq", "FITQ-MODEL-BYTES");
            write_bytes(fitq_dir / "mmproj-inside.gguf", "MMPROJ-BYTES");
            write_bytes(fitq_dir / "ple-inside.gguf", "PLE-BYTES");
            write_bytes(fitq_dir / "config.json", R"({"model_type":"qwen4_moe"})");
            const auto vc = q4::check::verify_local_container_files(
                path_u8(fitq_dir),
                path_u8(fitq_dir / "ple-inside.gguf"),
                "",
                path_u8(fitq_dir / "mmproj-inside.gguf"));
            int n_model = 0, n_ple = 0, n_mm = 0;
            for (const auto & m : vc.members) {
                if (m.role == "model") ++n_model;
                if (m.role == "ple") ++n_ple;
                if (m.role == "mmproj") ++n_mm;
            }
            require(vc.ok && n_model == 1 && n_ple == 1 && n_mm == 1,
                    "H3/R3-P1-03: FITQ dir preserves explicit ple/mmproj roles and excludes them from backbone model list: " + vc.error);

            // Duplicate conflicting role assignment (--ple X and --mmproj X) MUST FAIL!
            const auto vc_dup = q4::check::verify_local_container_files(
                path_u8(fitq_dir),
                path_u8(fitq_dir / "mmproj-inside.gguf"),
                "",
                path_u8(fitq_dir / "mmproj-inside.gguf"));
            require(!vc_dup.ok,
                    "H3/R3-P1-03: FITQ dir rejects conflicting duplicate role assignment for same file");

            // Single-file FITQ pins sibling config.json & tokenizer.json as role "metadata" (P1-01)!
            const fs::path sf_dir = td.path / "single_fitq_meta";
            write_bytes(sf_dir / "model.fitq", "FITQ-SINGLE");
            write_bytes(sf_dir / "config.json", R"({"model_type":"qwen4_moe"})");
            write_bytes(sf_dir / "tokenizer.json", R"({"version":"1.0"})");
            const auto vsf = q4::check::verify_local_container_files(path_u8(sf_dir / "model.fitq"));
            int n_meta = 0;
            for (const auto & m : vsf.members) {
                if (m.role == "metadata") ++n_meta;
            }
            require(vsf.ok && n_meta == 2,
                    "H3/P1-01: single-file FITQ pins sibling config.json & tokenizer.json as role 'metadata'");
        }

        // 5h. N-P1-01: Unrelated mixed-name splits (no-ple-A vs no-ple-B) MUST NOT pair, AND a standalone
        //     model beside a sole engram/ple-other.gguf MUST NOT auto-attach the unrelated engram!
        {
            const fs::path bad_split = td.path / "np101_bad_split";
            MiniGguf sa, sb;
            sa.add_str("general.architecture", "qwen4exp");
            sa.add_u16("split.no", 0);
            sa.add_u16("split.count", 2);
            sa.add_u32("split.tensors.count", 2);
            sa.add_f32("token_embd.weight", {16, 4});
            sa.write(bad_split / "no-ple-A-00001-of-00002.gguf");
            sb.add_u16("split.no", 1);
            sb.add_u16("split.count", 2);
            sb.add_u32("split.tensors.count", 2);
            sb.add_f32("output_norm.weight", {16});
            sb.write(bad_split / "no-ple-B-00002-of-00002.gguf");
            const auto v_bad_sp = q4::check::verify_local_model_files(
                path_u8(bad_split / "no-ple-A-00001-of-00002.gguf"), {}, "", "", "");
            require(!v_bad_sp.ok,
                    "H3/N-P1-01: unrelated mixed-name split no-ple-A + no-ple-B rejected");

            const fs::path sa_pkg = td.path / "np101_standalone_engram";
            MiniGguf solo, other_eg;
            solo.add_str("general.architecture", "hy_v4_flash");
            solo.add_u32("hy_v4_flash.block_count", 1);
            solo.add_f32("token_embd.weight", {16, 4});
            solo.write(sa_pkg / "Q4_K_M" / "hy4-standalone.gguf");
            other_eg.add_str("general.architecture", "qwen4exp");
            other_eg.add_f32("per_layer_token_embd.weight", {16, 4});
            other_eg.write(sa_pkg / "engram" / "ple-other.gguf");
            const auto v_solo = q4::check::verify_local_model_files(
                path_u8(sa_pkg / "Q4_K_M" / "hy4-standalone.gguf"), {}, "", "", "");
            bool attached_eg = false;
            for (const auto & m : v_solo.members) {
                if (m.role == "ple" || m.role == "engram") attached_eg = true;
            }
            require(v_solo.ok && !attached_eg && v_solo.members.size() == 1u,
                    "H3/N-P1-01: standalone model does NOT auto-attach unrelated sibling engram/ple-other.gguf");
        }

        // 5i. P1-01:
        //     - q4::model::load_verified rejects Qwen4 checkpoint when verified->model_id != "qwen4moe"
        //     - Non-.gguf suffix drafter detected by GGUF magic in open_verified_bundle
        //     - Real FITQ & EXL3 handle-backed open (open_fitq_verified / open_exl3_safetensors_verified)
        //       + directory-replacement regression (swap dir after verify -> fail closed on reopen)!
        {
            // (a) model::load_verified enforces verified->model_id == "qwen4moe"
            const fs::path q4_dir = td.path / "p101_qwen4_model_id";
            const std::string q4_fitq_path = q4t::make_tiny_fitq(q4_dir);
            const auto vf_fitq = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(q4_fitq_path, "", "", "", "", "qwen4moe"));
            require(vf_fitq->ok, "H3/P1-01: tiny FITQ verifies cleanly via verify_local_container_files: " + vf_fitq->error);
            auto opened_fitq = q4::gguf_model_file::open_fitq_verified(vf_fitq, /*already_just_verified=*/true);
            require(opened_fitq && opened_fitq->is_fitq() && opened_fitq->verified_proof() == vf_fitq,
                    "H3/P1-01: open_fitq_verified opens FITQ directly from pinned OS handles");

            auto wrong_q4_id = std::make_shared<q4::check::verified_shard_set>(*vf_fitq);
            wrong_q4_id->model_id = "ds4";
            bool q4_id_refused = false;
            try {
                (void)q4::model::load_verified(wrong_q4_id, q4::load_options{});
            } catch (const std::exception & ex) {
                const std::string w = ex.what();
                q4_id_refused = (w.find("model_id") != std::string::npos || w.find("ds4") != std::string::npos);
            }
            require(q4_id_refused, "H3/P1-01: q4::model::load_verified rejects mismatched verified->model_id");

            // FITQ directory-replacement regression: move dir away and swap in tampered directory!
            const fs::path fitq_bak = td.path / "p101_qwen4_fitq_bak";
            std::error_code ec;
            fs::rename(q4_dir, fitq_bak, ec);
            write_bytes(q4_dir / "config.json", R"({"tampered":true})");
            bool fitq_swap_caught = false;
            try {
                (void)q4::gguf_model_file::open_fitq_verified(vf_fitq, /*already_just_verified=*/false);
            } catch (...) {
                fitq_swap_caught = true;
            }
            require(fitq_swap_caught,
                    "H3/P1-01: FITQ directory replacement after verify fails closed (no silent pathname reopen)");

            // (b) EXL3 handle-backed open + directory-replacement regression!
            const fs::path exl3_dir = td.path / "p101_ds4_exl3_verified";
            write_mini_ds4_exl3_dir(exl3_dir, 2u);
            const auto vf_exl3 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(exl3_dir), "", "", "", "", "ds4"));
            require(vf_exl3->ok, "H3/P1-01: EXL3 dir verifies via verify_local_container_files: " + vf_exl3->error);
            auto opened_exl3 = q4::gguf_model_file::open_exl3_safetensors_verified(vf_exl3, /*already_just_verified=*/true);
            require(opened_exl3 && opened_exl3->verified_proof() == vf_exl3 &&
                    opened_exl3->tensor("token_embd.weight") != nullptr,
                    "H3/P1-01: open_exl3_safetensors_verified opens EXL3 directly from pinned OS handles");
            const fs::path exl3_bak = td.path / "p101_ds4_exl3_bak";
            fs::rename(exl3_dir, exl3_bak, ec);
            write_bytes(exl3_dir / "config.json", R"({"tampered":true})");
            bool exl3_swap_caught = false;
            try {
                (void)q4::gguf_model_file::open_exl3_safetensors_verified(vf_exl3, /*already_just_verified=*/false);
            } catch (...) {
                exl3_swap_caught = true;
            }
            require(exl3_swap_caught,
                    "H3/P1-01: EXL3 directory replacement after verify fails closed (no silent pathname reopen)");

            // (c) Non-.gguf suffix drafter opened by GGUF magic via open_verified_bundle!
            const fs::path dr_dir = td.path / "p101_drafter_magic";
            MiniGguf dm, dr;
            dm.add_str("general.architecture", "hy_v4_flash");
            dm.add_f32("token_embd.weight", {16, 4});
            dm.write(dr_dir / "main.gguf");
            dr.add_str("general.architecture", "qwen4exp");
            dr.add_f32("token_embd.weight", {16, 4});
            dr.write(dr_dir / "dflash2_weights.bin");  // non-.gguf extension, valid GGUF magic!
            const auto vdr = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(dr_dir / "main.gguf"), {}, "", "", "",
                                                    "", "local-verified",
                                                    path_u8(dr_dir / "dflash2_weights.bin")));
            require(vdr->ok, "H3/P1-01: non-.gguf suffix drafter verified");
            auto bun = q4::gguf_model_file::open_verified_bundle(
                vdr, /*merge_ple=*/false, /*open_drafter_as_gguf=*/true, /*already_just_verified=*/true);
            require(bun.model && bun.drafter && bun.drafter->tensor("token_embd.weight") != nullptr,
                    "H3/P1-01: open_verified_bundle opens non-.gguf suffix drafter via GGUF magic");
        }

        // 5j. R4-P1-03: Single-pass verified bundle open - bytes hashed MUST NOT scale with companion count!
        {
            const fs::path b1_dir = td.path / "r4p103_1comp";
            const fs::path b4_dir = td.path / "r4p103_4comp";
            MiniGguf bm, cm;
            bm.add_str("general.architecture", "hy_v4_flash");
            bm.add_f32("token_embd.weight", {64, 64});
            cm.add_str("general.architecture", "clip");
            cm.add_f32("v.patch_embd.weight", {64, 64});
            bm.write(b1_dir / "m.gguf");
            cm.write(b1_dir / "mm.gguf");
            const uint64_t sz_1 = fs::file_size(b1_dir / "m.gguf") + fs::file_size(b1_dir / "mm.gguf");
            const auto v1 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(b1_dir / "m.gguf"), {}, "", "", path_u8(b1_dir / "mm.gguf"),
                                                    "", "local-verified", "", true, /*compute_hash=*/true));
            q4::check::reset_verified_hash_bytes_total();
            auto bun1 = q4::gguf_model_file::open_verified_bundle(
                v1, /*merge_ple=*/false, /*open_drafter_as_gguf=*/false, /*already_just_verified=*/false);
            const uint64_t bytes_1 = q4::check::verified_hash_bytes_total();
            require(bun1.model && bun1.mmproj && bytes_1 == sz_1,
                    "H3/R4-P1-03: 1-companion bundle revalidation hashes exact 1x bytes (" +
                        std::to_string(bytes_1) + " vs " + std::to_string(sz_1) + ")");

            bm.write(b4_dir / "m.gguf");
            cm.write(b4_dir / "ple.gguf");
            cm.write(b4_dir / "mtp.gguf");
            cm.write(b4_dir / "mm.gguf");
            cm.write(b4_dir / "draft.gguf");
            const uint64_t sz_4 = fs::file_size(b4_dir / "m.gguf") + fs::file_size(b4_dir / "ple.gguf") +
                                  fs::file_size(b4_dir / "mtp.gguf") + fs::file_size(b4_dir / "mm.gguf") +
                                  fs::file_size(b4_dir / "draft.gguf");
            const auto v4 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(b4_dir / "m.gguf"), {},
                                                    path_u8(b4_dir / "ple.gguf"), path_u8(b4_dir / "mtp.gguf"),
                                                    path_u8(b4_dir / "mm.gguf"), "", "local-verified",
                                                    path_u8(b4_dir / "draft.gguf"), true, /*compute_hash=*/true));
            q4::check::reset_verified_hash_bytes_total();
            auto bun4 = q4::gguf_model_file::open_verified_bundle(
                v4, /*merge_ple=*/false, /*open_drafter_as_gguf=*/true, /*already_just_verified=*/false);
            const uint64_t bytes_4 = q4::check::verified_hash_bytes_total();
            require(bun4.model && bun4.ple && bun4.mtp && bun4.mmproj && bun4.drafter && bytes_4 == sz_4,
                    "H3/R4-P1-03: 4-companion bundle revalidation hashes exact 1x bytes (" +
                        std::to_string(bytes_4) + " vs " + std::to_string(sz_4) + ")");
        }

        // 5k. R4-P1-04: Standalone local model beside unrelated broken symlink & FIFO succeeds (ignored),
        //     while symlink on selected companion and unexpected symlink in approved package are REJECTED!
#if !defined(_WIN32)
        {
            const fs::path loc_dir = td.path / "r4p104_local_with_junk";
            MiniGguf lm, cm;
            lm.add_str("general.architecture", "hy_v4_flash");
            lm.add_f32("token_embd.weight", {16, 4});
            lm.write(loc_dir / "standalone.gguf");
            cm.add_str("general.architecture", "clip");
            cm.add_f32("v.patch_embd.weight", {4, 4});
            cm.write(td.path / "r4p104_real_mmproj.gguf");
            std::error_code ec;
            fs::create_symlink("/nonexistent/broken/target/path", loc_dir / "unrelated_broken_link.gguf", ec);
            ::mkfifo(path_u8(loc_dir / "unrelated_fifo").c_str(), 0600);
            const auto v_loc = q4::check::verify_local_model_files(path_u8(loc_dir / "standalone.gguf"), {}, "", "", "");
            require(v_loc.ok && v_loc.members.size() == 1u,
                    "H3/R4-P1-04: standalone local model ignores unrelated symlink and FIFO without following: " + v_loc.error);

            // Symlink on a selected companion MUST still be rejected!
            fs::create_symlink(td.path / "r4p104_real_mmproj.gguf", loc_dir / "linked_mmproj.gguf", ec);
            const auto v_sym_comp = q4::check::verify_local_model_files(
                path_u8(loc_dir / "standalone.gguf"), {}, "", "", path_u8(loc_dir / "linked_mmproj.gguf"));
            require(!v_sym_comp.ok,
                    "H3/R4-P1-04: symlink on explicitly selected companion is REJECTED");

            // Unexpected symlink inside an APPROVED package MUST still be rejected!
            const fs::path app_dir = td.path / "r4p104_approved_pkg";
            lm.write(app_dir / "m.gguf");
            const std::string ab = read_all_bytes(app_dir / "m.gguf");
            const std::string as = q4::check::sha256_hex(ab.data(), ab.size());
            fs::create_symlink("/nonexistent/broken/target/path", app_dir / "unexpected_symlink.gguf", ec);
            q4::check::shard_set_spec aspec;
            aspec.model_root = path_u8(app_dir);
            aspec.model_id = "hy4";
            aspec.approved_revision = "rev-r4p104";
            aspec.release_choice_id = "Q4_K_M";
            aspec.require_exact_size = true;
            aspec.members = {
                {"m.gguf", ab.size(), true, {as}, 0, 0, "model", "", "Q4_K_M", "rev-r4p104", true},
            };
            require(!q4::check::verify_rooted_shard_set(aspec).ok,
                    "H3/R4-P1-04: unexpected symlink inside approved package is REJECTED");
        }
#endif

        // 5l. P1-03: 64 MiB boundary (64 MiB - 1, 64 MiB, 64 MiB + 1):
        //     - <= 64 MiB: snapshot_immutable (has_lifetime_immutability=true, immune to late write to unread tail page)
        //     - > 64 MiB on writable tmpfs: writable_external_backing (has_lifetime_immutability=false,
        //       require_lifetime_immutability=true refuses, late write caught on reopened verification)!
#if !defined(_WIN32)
        {
            constexpr uint64_t k64M = 64ull * 1024ull * 1024ull;
            auto make_exact_size_gguf = [&](const fs::path & dst, uint64_t target_bytes) {
                MiniGguf g;
                g.add_str("general.architecture", "hy_v4_flash");
                g.add_f32("token_embd.weight", {16, 4});
                g.write(dst);
                const uint64_t cur = fs::file_size(dst);
                require(cur < target_bytes, "H3/P1-03 setup: base gguf smaller than target");
                // Extend file with zero padding (fast on tmpfs) and stamp marker at tail byte.
                const int fd = ::open(path_u8(dst).c_str(), O_RDWR);
                require(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(target_bytes)) == 0,
                        "H3/P1-03 setup: ftruncate exact boundary size");
                const unsigned char mark = 0x42;
                const ssize_t wr = ::pwrite(fd, &mark, 1, static_cast<off_t>(target_bytes - 1u));
                require(wr == 1, "H3/P1-03 setup: write tail marker byte");
                ::close(fd);
            };
            for (const uint64_t sz : {k64M - static_cast<uint64_t>(1u), k64M}) {
                const fs::path p = td.path / ("p103_boundary_" + std::to_string(sz) + ".gguf");
                make_exact_size_gguf(p, sz);
                const auto v = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(p), {}, "", "", "", "", "local-verified", "", true,
                                                        /*compute_hash=*/true));
                require(v->ok, "H3/P1-03: verify boundary size " + std::to_string(sz));
                auto gf = q4::gguf_model_file::open_verified(v, /*merge_ple=*/false, /*require_lifetime_immutability=*/true);
                require(gf && gf->immutability() == q4::backing_immutability::snapshot_immutable &&
                        gf->has_lifetime_immutability(),
                        "H3/P1-03: size " + std::to_string(sz) + " is snapshot_immutable");
                // Late write to the unread tail page MUST NOT affect already-mapped snapshot!
                const int wfd = ::open(path_u8(p).c_str(), O_WRONLY);
                const unsigned char poison = 0x99;
                if (wfd >= 0) {
                    const ssize_t wr = ::pwrite(wfd, &poison, 1, static_cast<off_t>(sz - 1u));
                    require(wr == 1, "H3/P1-03: pwrite tail page");
                    ::close(wfd);
                }
                std::string rerr;
                require(!q4::check::revalidate_verified_shard_set(*v, rerr, /*rehash=*/true),
                        "H3/P1-03: late write to boundary " + std::to_string(sz) + " caught on revalidation");
                gf.reset();
                std::error_code ec;
                fs::remove(p, ec);
            }
            {
                const uint64_t sz = k64M + 1ull;
                const fs::path p = td.path / "p103_boundary_64m_plus_1.gguf";
                make_exact_size_gguf(p, sz);
                const auto v = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(p), {}, "", "", ""));
                require(v->ok, "H3/P1-03: verify 64 MiB + 1 file");
                // Default open succeeds without second full RAM copy, and honestly reports writable_external_backing!
                auto gf = q4::gguf_model_file::open_verified(v, /*merge_ple=*/false, /*require_lifetime_immutability=*/false);
                require(gf && gf->immutability() == q4::backing_immutability::writable_external_backing &&
                        !gf->has_lifetime_immutability(),
                        "H3/P1-03: 64 MiB + 1 on writable POSIX backing reports writable_external_backing (no false immutability claim)");
                // Strict lifetime-immutability request refuses writable_external_backing!
                bool strict_refused = false;
                try {
                    (void)q4::gguf_model_file::open_verified(v, /*merge_ple=*/false, /*require_lifetime_immutability=*/true);
                } catch (...) {
                    strict_refused = true;
                }
                require(strict_refused,
                        "H3/P1-03: 64 MiB + 1 with require_lifetime_immutability=true fails closed on writable backing");
                // Late write to unread tail page is caught on reopened verification!
                const int wfd = ::open(path_u8(p).c_str(), O_WRONLY);
                const unsigned char poison = 0xAA;
                if (wfd >= 0) {
                    const ssize_t wr = ::pwrite(wfd, &poison, 1, static_cast<off_t>(sz - 1u));
                    require(wr == 1, "H3/P1-03: pwrite 64 MiB + 1 tail page");
                    ::close(wfd);
                }
                bool reopen_caught = false;
                try {
                    (void)q4::gguf_model_file::open_verified(v, /*merge_ple=*/false, /*require_lifetime_immutability=*/false);
                } catch (...) {
                    reopen_caught = true;
                }
                require(reopen_caught, "H3/P1-03: late write to 64 MiB + 1 caught on reopened verification");
                gf.reset();
                std::error_code ec;
                fs::remove(p, ec);
            }
        }
#endif
        }
}

// =============================================================================
// H4 + C1 Tests: Per-user paths, full-file SHA-256 keys, fail-closed state machine,
//                cross-process locking, immediate mismatch latch, and C1
// =============================================================================

struct MockDraftBackend final : q4::backend {
    bool mismatch_on_draft = false;
    bool throw_on_mtp = false;
    bool enable_native_spec = false;   // R7-P1-02: simulates IK2 native GGUF DSpark where bi.mtp == false
    bool repeat_prompt_cycle = false;  // predicts repeating 4-token cycle 10..13 so prompt lookup wins deterministically
    int throw_on_seq_idx = -1;  // 0-based seq_new() call count on which append() throws (for same-candidate late throw!)
    int sleep_ms_per_append = 0;
    int sleep_ms_single_token = 0;  // makes multi-token verify genuinely >1.05x faster than single-token baseline
    int preferred_draft_window = 0; // when >0, non-preferred windows sleep in draft() so preferred window wins cleanly
    int sleep_ms_wrong_window = 0;
    int seq_created = 0;
    int * seq_entries_out = nullptr;
    uint32_t vocab = 256;
    q4::backend_info binfo{};
    struct Seq {
        std::vector<int32_t> toks;
    };
    std::vector<Seq> seqs;
    std::vector<bool> active;
    std::vector<Seq> rps;

    MockDraftBackend() {
        binfo.name = "mock-gpu";
        binfo.description = "mock";
        binfo.n_vocab = vocab;
        binfo.n_ctx = 512;
        binfo.n_seq_max = 4;
        binfo.mtp = true;
    }

    const q4::backend_info & info() const override { return binfo; }
    q4::backend_memory memory() const override { return {}; }
    q4::backend_counters counters() const override { return {}; }
    int32_t seq_new() override {
        ++seq_created;
        if (seq_entries_out) ++(*seq_entries_out);
        seqs.emplace_back();
        active.push_back(true);
        return static_cast<int32_t>(seqs.size() - 1);
    }
    void seq_free(int32_t id) override {
        if (id >= 0 && static_cast<size_t>(id) < active.size()) active[static_cast<size_t>(id)] = false;
    }
    void seq_clear(int32_t id) override { seqs[static_cast<size_t>(id)].toks.clear(); }
    void seq_copy(int32_t src, int32_t dst) override {
        if (src != dst) seqs[static_cast<size_t>(dst)] = seqs[static_cast<size_t>(src)];
    }
    int64_t seq_len(int32_t id) const override { return static_cast<int64_t>(seqs[static_cast<size_t>(id)].toks.size()); }
    q4::restore_point rp_take(int32_t seq) override {
        const int32_t id = static_cast<int32_t>(rps.size());
        rps.push_back(seqs[static_cast<size_t>(seq)]);
        q4::restore_point rp{};
        rp.id = id;
        rp.pos = static_cast<int64_t>(rps.back().toks.size());
        rp.bytes = rps.back().toks.size() * sizeof(int32_t);
        return rp;
    }
    void rp_free(int32_t rp) override {
        if (rp >= 0 && static_cast<size_t>(rp) < rps.size()) rps[static_cast<size_t>(rp)].toks.clear();
    }
    void seq_restore(int32_t dst, int32_t rp) override {
        if (rp >= 0 && static_cast<size_t>(rp) < rps.size()) seqs[static_cast<size_t>(dst)] = rps[static_cast<size_t>(rp)];
    }
    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        if (throw_on_seq_idx >= 0 && seq_created - 1 >= throw_on_seq_idx) {
            throw std::runtime_error("mock late request failure inside same candidate");
        }
        if (sleep_ms_per_append > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_per_append));
        }
        if (sleep_ms_single_token > 0 && in.n == 1 && opt.logits == q4::logits_mode::last) {
            std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_single_token));
        }
        auto & s = seqs[static_cast<size_t>(seq)].toks;
        for (int64_t i = 0; i < in.n; ++i) s.push_back(in.tokens[i]);
        const bool is_verify = (in.n > 1 && opt.logits == q4::logits_mode::all);
        auto fill_row = [&](float * row, size_t step_pos) {
            std::fill(row, row + vocab, -10.0f);
            int32_t win = repeat_prompt_cycle
                              ? static_cast<int32_t>(10u + (step_pos % 4u))
                              : (static_cast<int32_t>((step_pos * 7u + 13u) % (vocab - 4u)) + 1);
            if (mismatch_on_draft && is_verify) {
                win = (win + 17) % static_cast<int32_t>(vocab - 4u) + 1;
            }
            row[win] = 10.0f;
        };
        if (opt.logits == q4::logits_mode::last && opt.logits_out) {
            opt.logits_out->resize(vocab);
            fill_row(opt.logits_out->data(), s.size());
        } else if (opt.logits == q4::logits_mode::all && opt.logits_out) {
            opt.logits_out->resize(static_cast<size_t>(in.n) * vocab);
            const size_t base = s.size() - static_cast<size_t>(in.n);
            for (int64_t r = 0; r < in.n; ++r) {
                fill_row(opt.logits_out->data() + static_cast<size_t>(r) * vocab, base + static_cast<size_t>(r) + 1u);
            }
        }
        q4::append_result ar{};
        ar.n_done = in.n;
        return ar;
    }
    int32_t draft(int32_t seq, int32_t, int32_t n_draft, float, std::vector<int32_t> & out) override {
        out.clear();
        if (preferred_draft_window > 0 && sleep_ms_wrong_window > 0) {
            // spec_decoder passes n_draft <= dp.window - 1 (1 for w=2, <=3 for w=4, up to 7 for w=8).
            const bool wrong = (preferred_draft_window == 2 && n_draft > 1) ||
                               (preferred_draft_window == 8 && n_draft < 4) ||
                               (preferred_draft_window != 2 && preferred_draft_window != 8 &&
                                n_draft != preferred_draft_window - 1);
            if (wrong) {
                std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms_wrong_window));
            }
        }
        const size_t base = seqs[static_cast<size_t>(seq)].toks.size();
        for (int32_t k = 0; k < n_draft; ++k) {
            const int32_t tok = static_cast<int32_t>(((base + static_cast<size_t>(k) + 1u) * 7u + 13u) % (vocab - 4u)) + 1;
            out.push_back(tok);
        }
        return static_cast<int32_t>(out.size());
    }
    bool has_native_spec() const override { return enable_native_spec; }
    bool run_native_spec_greedy(int32_t seq, int32_t first_tok, int64_t max_new,
                                const uint8_t * end_mask, std::vector<int32_t> & out,
                                std::string & stats_line) override {
        if (!enable_native_spec || max_new <= 0) return false;
        out.clear();
        int32_t cur = first_tok;
        out.push_back(cur);
        while (static_cast<int64_t>(out.size()) < max_new) {
            if (end_mask && cur >= 0 && static_cast<uint32_t>(cur) < vocab && end_mask[cur]) break;
            cur = static_cast<int32_t>(((seqs[static_cast<size_t>(seq)].toks.size() + out.size()) * 7u + 13u) % (vocab - 4u)) + 1;
            out.push_back(cur);
        }
        stats_line = "DP kept=3 offered=4 ds_kept=3 ds_offered=4 lk_kept=0 lk_offered=0 rounds=1";
        return true;
    }
};

void test_h4_and_c1_calibration() {
    TempDir td("h4");

    // 1. P1-07 / P1-08: Separate lexical cross-platform fixtures from actual host path resolution!
    //    Derive expected absolute paths on the host via host_expected_abs() so Windows drive letters
    //    or symlinked temp dirs never produce brittle hardcoded path assumptions!
    auto host_expected_abs = [](const fs::path & p) -> std::string {
        std::error_code ec;
        const fs::path ab = fs::absolute(p, ec);
        if (ec) return path_u8(p.lexically_normal());
        ec.clear();
        const fs::path wc = fs::weakly_canonical(ab, ec);
        return (!ec && !wc.empty()) ? path_u8(wc) : path_u8(ab.lexically_normal());
    };
    // (1a) Lexical Windows platform fixtures (platform="windows")
    const std::string win_prof = std::string("C:/Users") + "/WinProf";
    require(maya::exec::resolve_maya_data_dir("~/my-data", "", win_prof, "", "C:/msys/home", "windows")
                .find("WinProf") != std::string::npos,
            "H4/P1-07/P1-08: lexical Windows tilde expansion prioritizes USERPROFILE over HOME");
    require(paths_equal_norm(
                maya::exec::resolve_maya_data_dir("", "", win_prof, "", "", "windows"),
                win_prof + "/AppData/Local/MayaEngine"),
            "H4/P1-07/P1-08: lexical Windows empty LOCALAPPDATA falls back to USERPROFILE/AppData/Local/MayaEngine");
    // (1b) Actual host-resolved paths (derived via host_expected_abs on the running OS)
    {
        const fs::path host_home = td.path / "host_home";
        const fs::path host_custom = td.path / "custom" / "my data dir";
        const fs::path host_xdg = td.path / "xdg home";
        const fs::path host_spaced = td.path / "spaced dir ";
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir(path_u8(host_custom), "C:\\Local", "C:\\Users\\a",
                                                      path_u8(host_xdg), path_u8(host_home), "linux"),
                    host_expected_abs(host_custom)),
                "H4/P1-08: MAYA_DATA_DIR wins over platform defaults (host-derived absolute path)");
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir("~/maya-custom", "", "", "", path_u8(host_home), "linux"),
                    host_expected_abs(host_home / "maya-custom")),
                "H4/P1-07/P1-08: MAYA_DATA_DIR expands leading '~' against host home");
        require(maya::exec::resolve_maya_data_dir(std::string("bad\0dir", 7), "", "", "", path_u8(host_home), "linux").empty(),
                "H4/P1-07: NUL byte in override rejected");
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir("", "", "", path_u8(host_xdg), path_u8(host_home), "linux"),
                    host_expected_abs(host_xdg / "maya-engine")),
                "H4/P1-08: Linux XDG_DATA_HOME path with spaces (host-derived)");
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir("", "", "", "", path_u8(host_home), "linux"),
                    host_expected_abs(host_home / ".local" / "share" / "maya-engine")),
                "H4/P1-08: Linux default ~/.local/share/maya-engine (host-derived)");
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir("", "", "", "", path_u8(host_home), "macos"),
                    host_expected_abs(host_home / "Library" / "Application Support" / "MayaEngine")),
                "H4/P1-08: macOS Application Support path (host-derived)");
        require(maya::exec::resolve_maya_data_dir(path_u8(host_spaced), "", "", "", path_u8(host_home), "linux")
                    .find("spaced dir ") != std::string::npos,
                "H4/P1-07/P1-08: significant trailing space in MAYA_DATA_DIR is preserved");
        require(paths_equal_norm(
                    maya::exec::resolve_maya_data_dir("~//dir", "", "", "", path_u8(host_home), "linux"),
                    host_expected_abs(host_home / "dir")),
                "H4/P1-07/P1-08: repeated separators ~//dir preserve home directory");
        // Distinct disabled / resolved / resolution_error states (P1-07)!
        const auto st_err = maya::exec::resolve_maya_data_dir_status(
            "~maya_no_such_user_99999/sub", "", "", "", "/ignored", "linux");
        require(st_err.status == maya::exec::cal_path_status::resolution_error &&
                    st_err.path.empty() && !st_err.error.empty(),
                "H4/P1-07: unresolved ~user returns explicit resolution_error with diagnostic (matching paths.py)");
        const auto st_dis = maya::exec::resolve_calibration_file_status("", "", /*disabled=*/true);
        require(st_dis.status == maya::exec::cal_path_status::disabled && st_dis.path.empty(),
                "H4/P1-07: disabled calibration path returns distinct disabled state");
        const auto st_ok = maya::exec::resolve_calibration_file_status("", path_u8(host_custom), /*disabled=*/false);
        require(st_ok.status == maya::exec::cal_path_status::resolved && !st_ok.path.empty(),
                "H4/P1-07: valid calibration path returns distinct resolved state");
#if !defined(_WIN32)
        const auto st_bad_cal = maya::exec::resolve_calibration_file_status("~maya_no_such_user_99999/c.cal", "", false);
        require(st_bad_cal.status == maya::exec::cal_path_status::resolution_error && !st_bad_cal.error.empty(),
                "H4/P1-07/P1-08: POSIX explicit ~unknown_user --cal-file returns resolution_error");
#else
        // P1-08: On Windows, ~user resolves via sibling USERPROFILE directory (no passwd DB lookup), while
        // NUL bytes return explicit resolution_error!
        const auto st_win_tilde = maya::exec::resolve_maya_data_dir_status(
            "~other_user/sub", "", "C:/Users/WinProf", "", "", "windows");
        require(st_win_tilde.status == maya::exec::cal_path_status::resolved &&
                    st_win_tilde.path.find("other_user") != std::string::npos,
                "H4/P1-08: Windows ~user expands via sibling profile directory");
        const auto st_win_nul = maya::exec::resolve_calibration_file_status(std::string("bad\0.cal", 8), "", false);
        require(st_win_nul.status == maya::exec::cal_path_status::resolution_error && !st_win_nul.error.empty(),
                "H4/P1-07/P1-08: Windows NUL-byte --cal-file returns resolution_error");
#endif
        mark_control_ran("P1-08-host-paths");
    }
#if !defined(_WIN32)
    // (d) Host-POSIX specific paths.py parity:
    {
        const fs::path host_home = td.path / "posix_home";
        require(maya::exec::resolve_maya_data_dir("~/a\\b", "", "", "", path_u8(host_home), "linux") ==
                    host_expected_abs(host_home / "a\\b"),
                "H4/P1-07/P1-08: POSIX tilde expansion keeps backslash literal (matching paths.py)");
        const std::string rel_xdg = maya::exec::resolve_maya_data_dir("", "", "", "~/xdg", path_u8(host_home), "linux");
        const std::string want_rel = host_expected_abs(fs::current_path() / "~/xdg" / "maya-engine");
        require(paths_equal_norm(rel_xdg, want_rel),
                "H4/P1-07/P1-08: relative XDG_DATA_HOME is not tilde-expanded and resolves via cwd (matching paths.py)");
    }
    if (const struct passwd * pw = ::getpwuid(::geteuid()); pw && pw->pw_name && pw->pw_dir) {
        const std::string tilde_self = std::string("~") + pw->pw_name + "/sub";
        const std::string resolved_self = maya::exec::resolve_maya_data_dir(tilde_self, "", "", "", "/ignored", "linux");
        require(paths_equal_norm(resolved_self, std::string(pw->pw_dir) + "/sub"),
                "H4/P1-07/P1-08: POSIX ~user expands real username home directory");
    }
    {
        std::error_code ec;
        const fs::path real_parent = td.path / "sym_real_parent";
        const fs::path real_child = real_parent / "child";
        const fs::path link_dir = td.path / "sym_link_root";
        fs::create_directories(real_child, ec);
        fs::create_directories(link_dir, ec);
        fs::create_symlink(real_child, link_dir / "link_to_child", ec);
        const std::string sym_input = path_u8(link_dir / "link_to_child" / ".." / "sibling_after_sym");
        const std::string sym_resolved = maya::exec::resolve_maya_data_dir(sym_input, "", "", "", "/home/u", "linux");
        const std::string want_sym = path_u8(fs::weakly_canonical(real_parent, ec) / "sibling_after_sym");
        require(paths_equal_norm(sym_resolved, want_sym),
                "H4/P1-07: symlink resolution precedes '..' normalization (matching paths.py Path.resolve())");

        // P1-07 R7: Genuine weakly_canonical error (symlink loop + '..') MUST fail with resolution_error
        // (NEVER fall back to lexically_normal()!).
        const fs::path loop_dir = td.path / "sym_loop_dir";
        fs::create_directories(loop_dir, ec);
        fs::create_symlink(loop_dir / "loop_b", loop_dir / "loop_a", ec);
        fs::create_symlink(loop_dir / "loop_a", loop_dir / "loop_b", ec);
        const std::string loop_input = path_u8(loop_dir / "loop_a" / ".." / "cal.txt");
        const auto st_loop = maya::exec::resolve_calibration_file_status(loop_input, "", false);
        require(st_loop.status == maya::exec::cal_path_status::resolution_error &&
                    st_loop.path.empty() && !st_loop.error.empty(),
                "H4/P1-07: symlink loop + '..' fails closed with resolution_error instead of lexical fallback");
    }
#endif
    // P1-07: cal_model_key_with_digest binds generic run hints to verified content digest (same leaf + same byte size)!
    {
        const fs::path k1 = td.path / "run_hint_a" / "model.gguf";
        const fs::path k2 = td.path / "run_hint_b" / "model.gguf";
        write_bytes(k1, "AAAA1111");
        write_bytes(k2, "BBBB2222");
        const std::string d1 = maya::exec::compute_file_content_digest(path_u8(k1));
        const std::string d2 = maya::exec::compute_file_content_digest(path_u8(k2));
        require(q4::cal_model_key(path_u8(k1)) == q4::cal_model_key(path_u8(k2)) &&
                q4::cal_model_key_with_digest(path_u8(k1), d1) != q4::cal_model_key_with_digest(path_u8(k2), d2),
                "H4/P1-07: cal_model_key_with_digest distinguishes same-name same-size models by content digest");
    }

    const std::string fresh_root = path_u8(td.path / "fresh user data with spaces");
    const std::string def_cal = maya::exec::default_calibration_file("", fresh_root);
    const std::string run_cal = maya::exec::default_run_calibration_file("", fresh_root);
    require(def_cal.find("drafting-v2.cal") != std::string::npos && run_cal.find("run-v1.cal") != std::string::npos &&
            def_cal != run_cal,
            "H4/P1-07: default drafting-v2.cal and generic run-v1.cal are isolated");
    require(maya::exec::inspect_calibration_store_path(def_cal) == maya::exec::cal_store_state::absent,
            "H4/P1-07: absent calibration store distinguished from unreadable");

    // 2. Measured memory class (P1-04): NEVER force 192 GB Gorgon Halo from arch alone!
    maya::exec::CalibrationDeviceIdentity gorgon192{0, "hip", "0000:c3:00.0", "AMD Radeon 8060S", "gfx1151",
                                                    192ull << 30, true, ""};
    maya::exec::CalibrationDeviceIdentity apu64{0, "hip", "0000:c3:00.0", "AMD Radeon 8060S", "gfx1151",
                                                64ull << 30, true, ""};
    maya::exec::CalibrationDeviceIdentity radeon{0, "hip", "0000:03:00.0", "AMD Radeon RX 9070 XT", "gfx1201",
                                                 16ull << 30, false, ""};
    maya::exec::CalibrationDeviceIdentity nv0{0, "cuda", "0000:01:00.0", "NVIDIA RTX 5090", "sm_120",
                                              32ull << 30, false, ""};
    maya::exec::CalibrationDeviceIdentity nv1{1, "cuda", "0000:81:00.0", "NVIDIA RTX 3090", "sm_86",
                                              24ull << 30, false, ""};
    require(maya::exec::classify_device_memory_class(gorgon192) == "amd-unified-gorgon-192g",
            "H4: Gorgon Halo 192 GB unified memory class");
    require(maya::exec::classify_device_memory_class(apu64) == "amd-unified-64g",
            "H4/P1-04: 64 GB gfx1151 is NOT forced to 192 GB class");
    require(maya::exec::classify_device_memory_class(radeon) == "amd-discrete-radeon",
            "H4: discrete Radeon memory class");

    // 3. Full-file SHA-256 mutation in middle of large (>256 KiB) file + per-call unique nonces (P1-04)!
    {
        const fs::path big_model = td.path / "big_model.gguf";
        std::string payload(320u * 1024u, 'A');
        write_bytes(big_model, payload);
        const std::string d1 = maya::exec::compute_file_content_digest(path_u8(big_model));
        // Mutate a byte strictly between head (64 KiB) and mid region (offset 90 KiB)!
        payload[90u * 1024u] = 'B';
        write_bytes(big_model, payload);
        const std::string d2 = maya::exec::compute_file_content_digest(path_u8(big_model));
        require(d1.size() == 64u && d2.size() == 64u && d1 != d2,
                "H4/P1-04: full-file SHA-256 catches mid-file mutation missed by 3x64 KiB sampling");
    }

    // 3b. P1-04: Multi-shard split model shard-2 mutation MUST change compute_file_content_digest!
    {
        const fs::path split_dir = td.path / "cal_split";
        write_bytes(split_dir / "m-00001-of-00002.gguf", "shard-1-content-stable");
        write_bytes(split_dir / "m-00002-of-00002.gguf", "shard-2-content-v1");
        const std::string sd1 = maya::exec::compute_file_content_digest(path_u8(split_dir / "m-00001-of-00002.gguf"));
        write_bytes(split_dir / "m-00002-of-00002.gguf", "shard-2-content-v2");
        const std::string sd2 = maya::exec::compute_file_content_digest(path_u8(split_dir / "m-00001-of-00002.gguf"));
        require(sd1.size() == 64u && sd2.size() == 64u && sd1 != sd2,
                "H4/P1-04: multi-shard digest hashes ALL split members (shard-2 mutation invalidates key)");
    }
    const fs::path dummy_model = td.path / "model.gguf";
    const fs::path dummy_mtp = td.path / "mtp.gguf";
    write_bytes(dummy_model, "model-bytes-v1");
    write_bytes(dummy_mtp, "mtp-bytes-v1");

    maya::exec::CalibrationKeyInputs base_in;
    base_in.engine_version = "v2.0.0";
    base_in.build_id = "build-a";
    base_in.pack_build_id = "pack-build-a";
    base_in.model_revision = "rev-1";
    base_in.model_path = path_u8(dummy_model);
    base_in.sidecar_paths = {path_u8(dummy_mtp)};
    base_in.tokenizer_digest = "tok-abc";
    base_in.workload_digest = "work-123";
    base_in.backend = "cuda";
    base_in.driver_version = "595.58";
    base_in.runtime_version = "cuda-rt-13.1";
    base_in.devices = {nv0, nv1};
    base_in.split_spec = "devs=0,1;layers=auto(48)";
    base_in.transport = "multi-gpu-peer";
    base_in.kv_format = "f16";
    base_in.context_length = 32768;
    base_in.threads = 8;
    base_in.parallel = 1;
    base_in.policy = "rep=1;min_p=0.5";

    bool unc0 = false;
    const std::string k_base = maya::exec::build_versioned_calibration_key(base_in, &unc0);
    require(!unc0 && k_base.compare(0, 3, "v2:") == 0, "H4: deterministic length-delimited v2 calibration key");

    auto swapped = base_in;
    swapped.devices = {nv1, nv0};
    require(maya::exec::build_versioned_calibration_key(swapped) != k_base,
            "H4: reversed physical GPU order changes calibration key");

    auto new_pack = base_in;
    new_pack.pack_build_id = "pack-build-b";
    require(maya::exec::build_versioned_calibration_key(new_pack) != k_base,
            "H4/P1-04: pack_build_id change invalidates key");

    auto new_rt = base_in;
    new_rt.runtime_version = "cuda-rt-13.2";
    require(maya::exec::build_versioned_calibration_key(new_rt) != k_base,
            "H4/P1-04: runtime_version change invalidates key");

    auto new_ctx = base_in;
    new_ctx.context_length = 65536;
    require(maya::exec::build_versioned_calibration_key(new_ctx) != k_base,
            "H4/P1-04: context_length change invalidates key");

    // P1-04: Distinct K & V KV formats produce distinct calibration keys!
    {
        auto kv_k_f16_v_f16 = base_in;
        kv_k_f16_v_f16.kv_format = "k=f16;v=f16";
        auto kv_k_f16_v_q8 = base_in;
        kv_k_f16_v_q8.kv_format = "k=f16;v=q8_0";
        require(maya::exec::build_versioned_calibration_key(kv_k_f16_v_f16) !=
                    maya::exec::build_versioned_calibration_key(kv_k_f16_v_q8),
                "H4/P1-04: distinct K & V KV formats produce distinct calibration keys");
    }
    // P1-05: filter_eligible_draft_requests drops oversized/empty requests accurately!
    {
        size_t dropped = 0;
        const std::vector<std::vector<int32_t>> raw_reqs = {{1, 2, 3}, {}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}};
        const auto elig = q4::filter_eligible_draft_requests(raw_reqs, /*n_ctx=*/16, /*max_new=*/4, &dropped);
        require(elig.size() == 1u && dropped == 2u,
                "H4/P1-05: filter_eligible_draft_requests keeps only requests fitting n_ctx - max_new - 8");
    }

    // Two unknown devices MUST receive distinct per-call nonces (NEVER alias via shared process nonce!).
    {
        auto unk1 = base_in;
        unk1.devices = {maya::exec::CalibrationDeviceIdentity{0, "cuda", "", "Unknown GPU", "sm_120", 32ull << 30, false, ""}};
        bool u1 = false, u2 = false;
        const std::string ku1 = maya::exec::build_versioned_calibration_key(unk1, &u1);
        const std::string ku2 = maya::exec::build_versioned_calibration_key(unk1, &u2);
        require(u1 && u2 && ku1 != ku2,
                "H4/P1-04: empty PCI GPU marked uncertain with unique per-call nonces (zero aliasing)");
    }
    // P1-04: force_uncertain=true MUST NOT be overwritten when host identity is clean!
    {
        auto forced = base_in;
        forced.force_uncertain = true;
        bool fu1 = false, fu2 = false;
        const std::string kf1 = maya::exec::build_versioned_calibration_key(forced, &fu1);
        const std::string kf2 = maya::exec::build_versioned_calibration_key(forced, &fu2);
        require(fu1 && fu2 && kf1 != kf2,
                "H4/P1-04: force_uncertain=true preserved (not overwritten by clean host identity)");
    }
    // P1-04: Empty tokenizer_digest or empty workload_digest MUST mark uncertain!
    {
        auto no_tok = base_in;
        no_tok.tokenizer_digest.clear();
        bool tu = false;
        (void)maya::exec::build_versioned_calibration_key(no_tok, &tu);
        require(tu, "H4/P1-04: empty tokenizer_digest marks calibration key uncertain");

        auto no_work = base_in;
        no_work.workload_digest.clear();
        bool wu = false;
        (void)maya::exec::build_versioned_calibration_key(no_work, &wu);
        require(wu, "H4/P1-04: empty workload_digest marks calibration key uncertain");
    }

    std::string hgpu, hdrv;
    bool hunc = false;
    maya::exec::build_calibration_host_identity(base_in.devices, base_in.backend, base_in.driver_version,
                                                base_in.runtime_version, hgpu, hdrv, &hunc);
    require(!hunc && !hgpu.empty() && !hdrv.empty(), "H4: host GPU and driver+runtime populated");

    // P1-04: Versionless loaded DLL/SO runtime basenames MUST be marked uncertain (never reusable across versions)!
    for (const char * vless : {"cudart64_12.dll", "libamdhip64.so", "libsycl.dylib"}) {
        std::string vg, vd;
        bool vunc = false;
        maya::exec::build_calibration_host_identity(base_in.devices, base_in.backend, base_in.driver_version,
                                                    vless, vg, vd, &vunc);
        require(vunc, std::string("H4/P1-04: versionless runtime basename marked uncertain: ") + vless);
    }
    // P1-04: Distinct n_ubatch (512 vs 4096) in policy produces distinct calibration keys,
    //        AND failing reconcile_measured_backend callback refuses reusable positive persistence!
    {
        auto p512 = base_in;
        p512.policy = "rep=1;min_p=0.5;ubatch=512";
        auto p4096 = base_in;
        p4096.policy = "rep=1;min_p=0.5;ubatch=4096";
        require(maya::exec::build_versioned_calibration_key(p512) !=
                    maya::exec::build_versioned_calibration_key(p4096),
                "H4/P1-04: distinct ubatch plans (512 vs 4096) produce distinct calibration keys");

        const fs::path rec_cal = td.path / "p104_reconcile_fail.cal";
        q4::drafting_request rrq;
        rrq.mode = "auto";
        rrq.has_mtp = true;
        rrq.cal_file = path_u8(rec_cal);
        rrq.model_key = "v2:reconcilefail00000000000000000000";
        rrq.backend_name = "cuda";
        rrq.engine = "v2.0.0";
        rrq.host_gpu = hgpu;
        rrq.host_driver = hdrv;
        rrq.max_new = 4;
        rrq.requests = {{10, 20, 30, 40}};
        rrq.reconcile_measured_backend = [](const q4::backend &, std::string & why) -> bool {
            why = "measured backend KV/device diverged from resolved plan";
            return false;
        };
        auto make_rec = [](bool) -> std::unique_ptr<q4::backend> {
            auto b = std::make_unique<MockDraftBackend>();
            b->sleep_ms_single_token = 3;
            return b;
        };
        std::ostringstream rlog;
        const auto rd = q4::choose_drafting(rrq, make_rec, rlog);
        q4::drafting_choice disk_rec;
        require(!rd.mtp && !rd.lookup &&
                q4::cal_read_status(path_u8(rec_cal), rrq.model_key, "cuda", "v2.0.0",
                                    disk_rec, nullptr, hgpu, hdrv) != q4::cal_lookup_status::verified_positive,
                "H4/P1-04: reconcile_measured_backend failure refuses publishing reusable positive result");
    }

    // 4. Fail-closed state machine (P1-05): corrupt primary, corrupt .neg, missing schema+crc on v2:,
    //    duplicate field, contradictory negative choice=mtp, forced remeasure without requests -> ALL STAY OFF!
    {
        const std::string hkey = q4::cal_host_key(hgpu, hdrv);
        const auto check_corrupt_stays_off = [&](const std::string & tag, const std::string & primary_txt,
                                                 const std::string & neg_txt) {
            const fs::path p = td.path / ("corrupt_" + tag + ".cal");
            if (!primary_txt.empty()) write_bytes(p, primary_txt);
            if (!neg_txt.empty()) write_bytes(path_from_utf8(path_u8(p) + ".neg"), neg_txt);
            q4::drafting_request crq;
            crq.mode = "auto";
            crq.has_mtp = true;
            crq.cal_file = path_u8(p);
            crq.model_key = "v2:0123456789abcdef0123456789abcdef";
            crq.backend_name = "cuda";
            crq.engine = "v2.0.0";
            crq.host_gpu = hgpu;
            crq.host_driver = hdrv;
            // Deliberately no requests / no factory: MUST NOT fall back to GPU default-on MTP!
            std::ostringstream clog;
            const auto d = q4::choose_drafting(crq, nullptr, clog);
            require(!d.mtp && !d.lookup, "H4/P1-05: choose_drafting stays OFF on " + tag);
        };

        // 4a. v2: key with BOTH schema and crc omitted!
        check_corrupt_stays_off(
            "v2_no_schema_crc",
            "drafting model=v2:0123456789abcdef0123456789abcdef backend=cuda engine=v2.0.0 host=" + hkey +
                " choice=mtp spec_window=4 spec_min_p=0.5 tok_s=50.00 off_tok_s=20.00\n",
            "");
        // 4b. Duplicate field key!
        check_corrupt_stays_off(
            "dup_field",
            "drafting model=v2:0123456789abcdef0123456789abcdef backend=cuda engine=v2.0.0 host=" + hkey +
                " schema=v2 choice=off choice=mtp spec_window=4 spec_min_p=0.5 tok_s=50.00 off_tok_s=20.00 crc=0000000000000000\n",
            "");
        // 4c. Contradictory negative with choice=mtp!
        check_corrupt_stays_off(
            "contradictory_neg",
            "drafting model=v2:0123456789abcdef0123456789abcdef backend=cuda engine=v2.0.0 host=" + hkey +
                " schema=v2 choice=mtp spec_window=4 spec_min_p=0.5 tok_s=50.00 off_tok_s=20.00 negative=1 reason=mismatch crc=0000000000000000\n",
            "");
        // 4d. Valid primary positive + DAMAGED .neg sidecar -> damaged .neg MUST NOT expose stale positive!
        {
            const fs::path p = td.path / "corrupt_neg_vs_pos.cal";
            q4::drafting_choice pos;
            pos.mtp = true;
            require(q4::cal_write(path_u8(p), "v2:0123456789abcdef0123456789abcdef", "cuda", "v2.0.0",
                                  pos, 50.0, 20.0, nullptr, hgpu, hdrv),
                    "H4: seed valid positive before corrupting .neg");
            write_bytes(path_from_utf8(path_u8(p) + ".neg"), "drafting truncated_without_newline_garbage");
            q4::drafting_choice out;
            std::string w;
            const auto st = q4::cal_read_status(path_u8(p), "v2:0123456789abcdef0123456789abcdef",
                                                "cuda", "v2.0.0", out, &w, hgpu, hdrv);
            require(st == q4::cal_lookup_status::uncertain_corrupt,
                    "H4/P1-05: damaged .neg sidecar returns uncertain_corrupt (never exposes stale positive)");
            q4::drafting_request crq;
            crq.mode = "auto"; crq.has_mtp = true; crq.cal_file = path_u8(p);
            crq.model_key = "v2:0123456789abcdef0123456789abcdef";
            crq.backend_name = "cuda"; crq.engine = "v2.0.0";
            crq.host_gpu = hgpu; crq.host_driver = hdrv;
            std::ostringstream clog;
            const auto d = q4::choose_drafting(crq, nullptr, clog);
            require(!d.mtp && !d.lookup && d.blocked, "H4/P1-05: damaged .neg keeps choose_drafting OFF and blocked=true");

            // 4d-2. P1-05: Unexpected ZERO-BYTE .neg sidecar -> uncertain_corrupt (never exposes stale positive)!
            write_bytes(path_from_utf8(path_u8(p) + ".neg"), "");
            const auto st_empty = q4::cal_read_status(path_u8(p), "v2:0123456789abcdef0123456789abcdef",
                                                      "cuda", "v2.0.0", out, &w, hgpu, hdrv);
            require(st_empty == q4::cal_lookup_status::uncertain_corrupt,
                    "H4/P1-05: unexpected zero-byte .neg sidecar returns uncertain_corrupt (never exposes old positive)");
        }
        // 4d-3. P1-05: Unclassifiable primary drafting record (missing host/key) -> uncertain_corrupt!
        {
            const fs::path p = td.path / "unclassifiable_primary.cal";
            write_bytes(p, "drafting choice=mtp spec_window=4\n");
            q4::drafting_choice out;
            std::string w;
            const auto st = q4::cal_read_status(path_u8(p), "v2:0123456789abcdef0123456789abcdef",
                                                "cuda", "v2.0.0", out, &w, hgpu, hdrv);
            require(st == q4::cal_lookup_status::uncertain_corrupt,
                    "H4/P1-05: unclassifiable primary drafting record returns uncertain_corrupt");
        }
        // 4e. Forced recalibration (remeasure=true) without requests/factory MUST stay OFF!
        {
            q4::drafting_request rrq;
            rrq.mode = "auto"; rrq.has_mtp = true; rrq.remeasure = true;
            rrq.backend_name = "cuda"; rrq.engine = "v2.0.0";
            rrq.model_key = k_base; rrq.host_gpu = hgpu; rrq.host_driver = hdrv;
            std::ostringstream rlog;
            const auto d = q4::choose_drafting(rrq, nullptr, rlog);
            require(!d.mtp && !d.lookup, "H4/P1-05: unmeasured forced recalibration stays OFF");
        }
    }

    // 5. Immediate mismatch latch BEFORE late exception (P1-05)!
    {
        const fs::path late_cal = td.path / "late_exc.cal";
        q4::drafting_request lrq;
        lrq.mode = "auto"; lrq.has_mtp = true;
        lrq.cal_file = path_u8(late_cal);
        lrq.model_key = "v2:lateexception0000000000000000000";
        lrq.backend_name = "cuda"; lrq.engine = "v2.0.0";
        lrq.host_gpu = hgpu; lrq.host_driver = hdrv;
        lrq.max_new = 8;
        // Repeated 3-gram matching MockDraftBackend's first generated tokens (vocab=256:
        // (12*7+13)%252+1=98, (13*7+13)%252+1=105, (14*7+13)%252+1=112)
        // so Candidate 1 (lookup) immediately submits a multi-token draft batch and mismatches
        // BEFORE Candidate 2 (MTP) is ever constructed!
        lrq.requests = {{98, 105, 112, 98, 105, 112, 98, 105, 112, 98, 105, 112}};
        int mtp_builds = 0;
        auto make_late_throw = [&](bool mtp) -> std::unique_ptr<q4::backend> {
            if (mtp) {
                ++mtp_builds;
                throw std::runtime_error("late candidate OOM after earlier mismatch");
            }
            auto b = std::make_unique<MockDraftBackend>();
            b->mismatch_on_draft = true; // Candidate 1 (lookup) mismatches BEFORE mtp candidate runs!
            return b;
        };
        std::ostringstream llog;
        const auto d = q4::choose_drafting(lrq, make_late_throw, llog);
        require(!d.mtp && !d.lookup && mtp_builds == 0,
                "H4/P1-05: first mismatch latched & committed immediately before later fallible MTP candidate");
        q4::drafting_choice disk_c;
        require(q4::cal_read_status(path_u8(late_cal), lrq.model_key, "cuda", "v2.0.0",
                                    disk_c, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                "H4/P1-05: latched mismatch persisted to disk before later candidate could throw");
    }

    // 5b. P1-05: Per-request mismatch in req 0 BEFORE req 1 throws INSIDE THE SAME CANDIDATE!
    {
        const fs::path same_cand_cal = td.path / "same_cand_req1_throw.cal";
        q4::drafting_request srq;
        srq.mode = "auto"; srq.has_mtp = true;
        srq.cal_file = path_u8(same_cand_cal);
        srq.model_key = "v2:samecand00000000000000000000000000";
        srq.backend_name = "cuda"; srq.engine = "v2.0.0";
        srq.host_gpu = hgpu; srq.host_driver = hdrv;
        srq.max_new = 6;
        srq.requests = {
            {98, 105, 112, 98, 105, 112, 98, 105, 112, 98, 105, 112},  // req 0 triggers lookup draft mismatch
            {10, 20, 30, 40, 50},                                      // req 1 throws inside SAME candidate!
        };
        int factory_call = 0;
        int mtp_candidate_calls = 0;
        int mtp_seq_entries = 0;
        auto make_same_cand = [&](bool mtp) -> std::unique_ptr<q4::backend> {
            ++factory_call;
            auto b = std::make_unique<MockDraftBackend>();
            // Candidate order: factory_call 1 (mtp=false) runs baseline + lookup (reusing the same non-MTP backend);
            // factory_call 2 (mtp=true) is the FIRST MTP candidate!
            if (mtp) {
                ++mtp_candidate_calls;
                b->mismatch_on_draft = true;
                b->throw_on_seq_idx = 1;  // 2nd seq_new() inside the SAME MTP candidate throws if ever reached!
                b->seq_entries_out = &mtp_seq_entries;
            }
            return b;
        };
        std::ostringstream slog;
        const auto d = q4::choose_drafting(srq, make_same_cand, slog);
        require(!d.mtp && !d.lookup && d.blocked && mtp_candidate_calls == 1 && mtp_seq_entries == 1,
                "H4/P1-05/P2-02: mismatch in req 0 latched immediately BEFORE req 1 entered (seq_entries==1)");
        q4::drafting_choice sc_disk;
        require(q4::cal_read_status(path_u8(same_cand_cal), srq.model_key, "cuda", "v2.0.0",
                                    sc_disk, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                "H4/P1-05: per-request mismatch inside same candidate persisted to disk");

        // 5b-2. P1-05: Explicit non-'off' mode (mode="mtp") MUST STILL BE BLOCKED by verified_negative!
        {
            q4::drafting_request exp_rq = srq;
            exp_rq.mode = "mtp";
            exp_rq.remeasure = false;
            std::ostringstream elog;
            const auto ed = q4::choose_drafting(exp_rq, nullptr, elog);
            require(!ed.mtp && !ed.lookup && ed.blocked,
                    "H4/P1-05: explicit --drafting mtp is blocked by verified_negative cache entry");
        }

        // 5b-3. P1-06: Unguarded direct cal_write() MUST refuse overwriting an existing verified_negative!
        {
            q4::drafting_choice clobber;
            clobber.mtp = true;
            clobber.window = 4;
            std::string cw;
            const bool wrote = q4::cal_write(path_u8(same_cand_cal), srq.model_key, "cuda", "v2.0.0",
                                             clobber, 80.0, 20.0, &cw, hgpu, hdrv);
            require(!wrote, "H4/P1-06: unguarded direct cal_write refuses to clobber existing verified_negative");
            q4::drafting_choice still_neg;
            require(q4::cal_read_status(path_u8(same_cand_cal), srq.model_key, "cuda", "v2.0.0",
                                        still_neg, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                    "H4/P1-06: verified_negative survives rejected unguarded cal_write");
        }

        // 5b-4. P1-05: Shortened/filtered workload (n_ctx drops requests) MUST NOT replace a prior verified_negative!
        {
            q4::drafting_request short_rq = srq;
            short_rq.remeasure = true;
            short_rq.n_ctx = 16;   // req 0 (len 12) + max_new (6) + 8 = 26 > 16 -> dropped, leaving only req 1!
            auto make_good = [](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                b->mismatch_on_draft = false;
                return b;
            };
            std::ostringstream shlog;
            const auto shd = q4::choose_drafting(short_rq, make_good, shlog);
            require(!shd.mtp && !shd.lookup && shd.blocked,
                    "H4/P1-05: shortened/filtered workload refused from replacing prior verified_negative");
            q4::drafting_choice still_neg;
            require(q4::cal_read_status(path_u8(same_cand_cal), srq.model_key, "cuda", "v2.0.0",
                                        still_neg, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                    "H4/P1-05: prior verified_negative survives shortened workload remeasure attempt");
        }

        // 5b-5. P1-06: UINT64_MAX generation watermark NEVER wraps back to 1!
        {
            const fs::path maxgen_cal = td.path / "maxgen_nowrap.cal";
            const std::string mg_key = "v2:maxgennowrap000000000000000000000";
            const std::string hkey = q4::cal_host_key(hgpu, hdrv);
            // Seed a record at gen=18446744073709551615 (UINT64_MAX) in .neg sidecar (corrupt/unorderable ceiling)!
            write_bytes(path_from_utf8(path_u8(maxgen_cal) + ".neg"),
                        "drafting model=" + mg_key + " backend=cuda engine=v2.0.0 host=" + hkey +
                            " schema=v2 gen=18446744073709551615 choice=off spec_window=0 spec_min_p=0.5"
                            " tok_s=10.00 off_tok_s=10.00 negative=1 reason=mismatch crc=0000000000000000\n");
            q4::drafting_request mgrq = srq;
            mgrq.cal_file = path_u8(maxgen_cal);
            mgrq.model_key = mg_key;
            mgrq.remeasure = true;
            auto make_bad_mg = [](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                b->mismatch_on_draft = true;
                return b;
            };
            std::ostringstream mglog;
            const auto mgd = q4::choose_drafting(mgrq, make_bad_mg, mglog);
            require(!mgd.mtp && !mgd.lookup && mgd.blocked,
                    "H4/P1-06: UINT64_MAX generation stays blocked without wrapping to gen=1");
            const std::string raw_neg = read_all_bytes(path_from_utf8(path_u8(maxgen_cal) + ".neg"));
            require(raw_neg.find("gen=1 ") == std::string::npos,
                    "H4/P1-06: sidecar generation did NOT wrap around to gen=1 at UINT64_MAX");
        }

        // 5b-6. P1-06: Valid UINT64_MAX POSITIVE + mismatching remeasure writes generation_exhausted quarantine
        //       sidecar verified by a newly executed child reader process, AND path containing "overflow" succeeds!
        {
            // (a) Path containing literal substring "overflow" MUST NOT falsely trigger generation exhaustion!
            const fs::path ov_cal = td.path / "dir_with_overflow_in_path" / "overflow.cal";
            q4::drafting_choice ov_c;
            ov_c.mtp = true;
            ov_c.window = 4;
            std::string ov_w;
            require(q4::cal_write(path_u8(ov_cal), "v2:overflowpath0000000000000000000", "cuda", "v2.0.0",
                                  ov_c, 60.0, 20.0, &ov_w, hgpu, hdrv),
                    "H4/P1-06: store path containing 'overflow' writes normally (no substring heuristic): " + ov_w);
            q4::drafting_choice ov_rd;
            require(q4::cal_read_status(path_u8(ov_cal), "v2:overflowpath0000000000000000000", "cuda", "v2.0.0",
                                        ov_rd, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_positive &&
                        ov_rd.mtp,
                    "H4/P1-06: store path containing 'overflow' reads back verified_positive cleanly");

            // (b) P2-02(b): Valid MATCHING positive record AT UINT64_MAX with proper SHA-256 CRC
            //     -> exact verified_negative after mismatching remeasure AND fresh child restart!
            {
                const fs::path exact_max_cal = td.path / "p106_matching_maxgen_positive.cal";
                const std::string em_key = "v2:exactmaxgenpos000000000000000000";
                const std::string hkey_em = q4::cal_host_key(hgpu, hdrv);
                q4::cal_record rec;
                rec.kind = "drafting";
                rec.fields = {
                    {"model", em_key},
                    {"backend", "cuda"},
                    {"engine", "v2.0.0"},
                    {"host", hkey_em},
                    {"schema", "v2"},
                    {"gen", "18446744073709551615"},
                    {"choice", "mtp"},
                    {"spec_window", "4"},
                    {"spec_min_p", "0.5"},
                    {"tok_s", "60.00"},
                    {"off_tok_s", "20.00"},
                };
                std::string payload = rec.kind;
                for (const auto & kv : rec.fields) payload += " " + kv.first + "=" + kv.second;
                rec.fields.emplace_back("crc", q4::check::sha256_hex(payload.data(), payload.size()).substr(0, 16));
                write_bytes(exact_max_cal, rec.line() + "\n");

                q4::drafting_choice pre_em;
                require(q4::cal_read_status(path_u8(exact_max_cal), em_key, "cuda", "v2.0.0",
                                            pre_em, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_positive &&
                            pre_em.mtp && pre_em.window == 4,
                        "H4/P1-06/P2-02: valid matching UINT64_MAX positive with real checksum reads verified_positive");
                q4::drafting_request emrq = srq;
                emrq.cal_file = path_u8(exact_max_cal);
                emrq.model_key = em_key;
                emrq.remeasure = true;
                auto make_em_bad = [](bool) -> std::unique_ptr<q4::backend> {
                    auto b = std::make_unique<MockDraftBackend>();
                    b->mismatch_on_draft = true;
                    return b;
                };
                std::ostringstream emlog;
                const auto emd = q4::choose_drafting(emrq, make_em_bad, emlog);
                require(!emd.mtp && !emd.lookup && emd.blocked,
                        "H4/P1-06/P2-02: matching UINT64_MAX mismatching remeasure stays OFF and blocked");
                q4::drafting_choice post_em;
                require(q4::cal_read_status(path_u8(exact_max_cal), em_key, "cuda", "v2.0.0",
                                            post_em, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                        "H4/P1-06/P2-02: matching UINT64_MAX positive becomes EXACT verified_negative after remeasure");
#if !defined(_WIN32)
                if (!g_self_exe_path.empty()) {
                    const auto r_em = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p106_exact_max_reader",
                        "--p5b-cal-reader-helper \"" + path_u8(exact_max_cal) + "\" \"" + em_key +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative generation_exhausted");
                    require(r_em.exit_code == 0,
                            "H4/P1-06/P2-02: newly executed child reader confirms EXACT verified_negative for matching UINT64_MAX positive (" +
                                r_em.stderr_text + ")");
                }
#endif
                mark_control_ran("P2-02b-matching-maxgen");
            }

            // (c) Unrelated UINT64_MAX ceiling alongside lower-generation valid positive (preserved control!)
            const fs::path exh_cal = td.path / "p106_maxgen_pos_exhaust.cal";
            const std::string exh_key = "v2:maxgenpos00000000000000000000000";
            q4::drafting_choice seed_pos;
            seed_pos.mtp = true;
            seed_pos.window = 4;
            require(q4::cal_write(path_u8(exh_cal), exh_key, "cuda", "v2.0.0",
                                  seed_pos, 60.0, 20.0, nullptr, hgpu, hdrv),
                    "H4/P1-06: seed valid positive before bumping generation to UINT64_MAX");
            {
                q4::cal_record max_other;
                max_other.kind = "run";
                max_other.set("model", "ceiling_marker.gguf:1");
                max_other.set("backend", "cuda");
                max_other.set("engine", "v2.0.0");
                max_other.set("gen", "18446744073709551615");
                require(q4::cal_put(path_u8(exh_cal), max_other, nullptr),
                        "H4/P1-06: inject UINT64_MAX generation watermark alongside valid positive drafting record");
            }
            q4::drafting_choice pre_exh;
            require(q4::cal_read_status(path_u8(exh_cal), exh_key, "cuda", "v2.0.0",
                                        pre_exh, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_positive &&
                        pre_exh.mtp,
                    "H4/P1-06: valid positive record readable while store watermark is at UINT64_MAX");
            q4::drafting_request exhrq = srq;
            exhrq.cal_file = path_u8(exh_cal);
            exhrq.model_key = exh_key;
            exhrq.remeasure = true;
            auto make_exh_bad = [](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                b->mismatch_on_draft = true;
                return b;
            };
            std::ostringstream exhlog;
            const auto exhd = q4::choose_drafting(exhrq, make_exh_bad, exhlog);
            require(!exhd.mtp && !exhd.lookup && exhd.blocked,
                    "H4/P1-06: mismatching remeasure at UINT64_MAX stays OFF and blocked");
            const std::string exh_neg_txt = read_all_bytes(path_from_utf8(path_u8(exh_cal) + ".neg"));
            require(exh_neg_txt.find("generation_exhausted") != std::string::npos &&
                    exh_neg_txt.find("negative=1") != std::string::npos,
                    "H4/P1-06: exhausted store writes generation_exhausted quarantine .neg sidecar");
#if !defined(_WIN32)
            if (!g_self_exe_path.empty()) {
                const auto r_exh = run_cli_bin_capture(
                    td, path_from_utf8(g_self_exe_path), "p106_exh_reader",
                    "--p5b-cal-reader-helper \"" + path_u8(exh_cal) + "\" \"" + exh_key +
                        "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative generation_exhausted");
                require(r_exh.exit_code == 0,
                        "H4/P1-06: newly executed child reader confirms exact verified_negative quarantine (" +
                            r_exh.stderr_text + ")");
            }
#endif
        }

        // 5b-7. P1-05 + P2-02: Single durable publication point (`<path>.tx` commit append) for BOTH
        //       normal (`cal_write_if_not_superseded`) AND direct (`cal_write`) calibration writes!
        //       Every fault point (pre-rename, post-rename sync, post-unlink sync, multi-key sidecar
        //       pre-rename & post-rename sync, pre-commit tx fault, and direct cal_write faults) is
        //       verified by a NEWLY EXECUTED independent child reader checking BOTH K1 status
        //       (NEVER `verified_positive` after a failed write!) AND exact K2 fields (choice, mtp,
        //       lookup, trained, window, min_p - NEVER status alone!) with ZERO repair writes required!
#if !defined(_WIN32)
        if (!g_self_exe_path.empty()) {
            struct FaultResetGuard {
                ~FaultResetGuard() { q4::set_cal_durability_fault_hook(nullptr); }
            };
            const std::string k2_key = "v2:unrelatedsecondkey0000000000000";
            const std::string k2_expect_fields = "fields:choice=lookup,mtp=0,lookup=1,trained=0,window=3,min_p=0.5";
            auto seed_unrelated_k2 = [&](const fs::path & cal_p) -> bool {
                q4::drafting_choice k2c;
                k2c.lookup = true;
                k2c.window = 3;
                k2c.min_p  = 0.5f;
                return q4::cal_write(path_u8(cal_p), k2_key, "cuda", "v2.0.0", k2c, 45.0, 20.0, nullptr, hgpu, hdrv);
            };
            auto verify_k2_exact = [&](const fs::path & cal_p, const std::string & tag) {
                const auto r_k2 = run_cli_bin_capture(
                    td, path_from_utf8(g_self_exe_path), "p105_k2_" + tag,
                    "--p5b-cal-reader-helper \"" + path_u8(cal_p) + "\" \"" + k2_key +
                        "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_positive \"" +
                        k2_expect_fields + "\"");
                require(r_k2.exit_code == 0,
                        "H4/P1-05: unrelated second key K2 survives " + tag + " with exact payload: " + r_k2.stderr_text);
            };
            auto seed_verified_neg = [&](const fs::path & cal_p, const std::string & mkey) -> bool {
                q4::drafting_request nrq = srq;
                nrq.cal_file = path_u8(cal_p);
                nrq.model_key = mkey;
                nrq.remeasure = false;
                auto make_nbad = [](bool) -> std::unique_ptr<q4::backend> {
                    auto b = std::make_unique<MockDraftBackend>();
                    b->mismatch_on_draft = true;
                    return b;
                };
                std::ostringstream nlog;
                const auto nd = q4::choose_drafting(nrq, make_nbad, nlog);
                q4::drafting_choice chk;
                return !nd.mtp && !nd.lookup && nd.blocked &&
                       q4::cal_read_status(path_u8(cal_p), mkey, "cuda", "v2.0.0", chk, nullptr, hgpu, hdrv) ==
                           q4::cal_lookup_status::verified_negative;
            };
            // Helper to seed one or more keys directly into `<cal_p>.neg` (by temporarily blocking primary as a dir),
            // then remove the temporary dir and seed K2 into primary `<cal_p>`.
            auto seed_sidecar_negs_and_k2 = [&](const fs::path & cal_p,
                                                const std::vector<std::string> & neg_keys) -> bool {
                std::error_code sec;
                fs::remove_all(cal_p, sec);
                fs::remove(path_from_utf8(path_u8(cal_p) + ".neg"), sec);
                fs::remove(path_from_utf8(path_u8(cal_p) + ".tx"), sec);
                fs::create_directories(cal_p, sec);
                if (sec) return false;
                auto make_nbad = [](bool) -> std::unique_ptr<q4::backend> {
                    auto b = std::make_unique<MockDraftBackend>();
                    b->mismatch_on_draft = true;
                    return b;
                };
                for (const auto & nk : neg_keys) {
                    q4::drafting_request nrq = srq;
                    nrq.cal_file  = path_u8(cal_p);
                    nrq.model_key = nk;
                    nrq.remeasure = true;
                    std::ostringstream nlog;
                    const auto nd = q4::choose_drafting(nrq, make_nbad, nlog);
                    if (nd.mtp || nd.lookup || !nd.blocked) return false;
                }
                fs::remove_all(cal_p, sec);
                if (sec || !fs::is_regular_file(path_from_utf8(path_u8(cal_p) + ".neg"))) return false;
                return seed_unrelated_k2(cal_p);
            };

            // (a) Step 1 primary pre_rename_write & post_rename_parent_fsync faults:
            //     Staged positive carries uncommitted `tx=` -> fresh reader sees K1=verified_negative AND exact K2!
            {
                const fs::path pr_cal = td.path / "p105_primary_pre_rename_fail.cal";
                const std::string pr_key = "v2:primaryprerename000000000000000";
                require(seed_unrelated_k2(pr_cal) && seed_verified_neg(pr_cal, pr_key),
                        "H4/P1-05: seed K2 + verified_negative before primary pre_rename_write fault");
                uint64_t g0 = 0, ng0 = 0;
                bool hn0 = false;
                require(q4::cal_read_generation(path_u8(pr_cal), pr_key, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: read generation before primary pre_rename_write fault");
                {
                    FaultResetGuard guard;
                    static std::atomic<int> hits{0};
                    hits.store(0);
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (st == q4::cal_durability_stage::pre_rename_write &&
                            p.find("p105_primary_pre_rename_fail.cal") != std::string::npos &&
                            p.find(".neg") == std::string::npos && p.find(".tx") == std::string::npos) {
                            hits.fetch_add(1);
                            return true;
                        }
                        return false;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string warn;
                    const bool ok = q4::cal_write_if_not_superseded(
                        path_u8(pr_cal), pr_key, "cuda", "v2.0.0", pos, 60.0, 20.0,
                        g0, hn0, ng0, nullptr, &warn, hgpu, hdrv);
                    require(!ok && hits.load() >= 1,
                            "H4/P1-05: Step 1 primary pre_rename_write fault returns false cleanly: " + warn);
                }
                const auto r_pr = run_cli_bin_capture(
                    td, path_from_utf8(g_self_exe_path), "p105_primary_pre_reader",
                    "--p5b-cal-reader-helper \"" + path_u8(pr_cal) + "\" \"" + pr_key +
                        "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative");
                require(r_pr.exit_code == 0,
                        "H4/P1-05: fresh reader sees verified_negative after primary pre_rename_write fault: " + r_pr.stderr_text);
                verify_k2_exact(pr_cal, "primary_pre_rename");
                mark_control_ran("P1-05-pre-rename-guard-fault");
            }
            {
                const fs::path df_cal = td.path / "p105_post_rename_fsync_fail.cal";
                const std::string df_key = "v2:postrenamefsync00000000000000000";
                require(seed_unrelated_k2(df_cal) && seed_verified_neg(df_cal, df_key),
                        "H4/P1-05: seed K2 + verified_negative before primary post_rename_parent_fsync fault");
                uint64_t g0 = 0, ng0 = 0;
                bool hn0 = false;
                require(q4::cal_read_generation(path_u8(df_cal), df_key, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: read generation before primary post_rename_parent_fsync fault");
                {
                    FaultResetGuard guard;
                    static std::atomic<int> hits{0};
                    hits.store(0);
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (st == q4::cal_durability_stage::post_rename_parent_fsync &&
                            p.find("p105_post_rename_fsync_fail.cal") != std::string::npos &&
                            p.find(".neg") == std::string::npos && p.find(".tx") == std::string::npos) {
                            hits.fetch_add(1);
                            return true;
                        }
                        return false;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string warn;
                    const bool ok = q4::cal_write_if_not_superseded(
                        path_u8(df_cal), df_key, "cuda", "v2.0.0", pos, 60.0, 20.0,
                        g0, hn0, ng0, nullptr, &warn, hgpu, hdrv);
                    require(!ok && hits.load() >= 1,
                            "H4/P1-05/P2-02: Step 1 primary post_rename_parent_fsync fault returns false with uncommitted tx: " + warn);
                }
                const auto r_ren = run_cli_bin_capture(
                    td, path_from_utf8(g_self_exe_path), "p105_post_ren_reader",
                    "--p5b-cal-reader-helper \"" + path_u8(df_cal) + "\" \"" + df_key +
                        "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative");
                require(r_ren.exit_code == 0,
                        "H4/P1-05/P2-02: fresh reader sees verified_negative (NEVER visible positive) after post-rename fsync failure: " +
                            r_ren.stderr_text);
                verify_k2_exact(df_cal, "post_rename_fsync");
            }

            // (b) Step 2 single-key `.neg` `post_unlink_parent_fsync` failure (with NO repair write!):
            //     Even though `.neg` is already unlinked and primary was already replaced, `tx` is NOT
            //     in `<path>.tx` and primary preserves K1's prior negative -> fresh reader sees K1=verified_negative
            //     AND exact K2! (Also covers the former double-fault exposure completely!)
            {
                const fs::path ul_cal = td.path / "p105_post_unlink_fsync_fail.cal";
                const std::string ul_key = "v2:postunlinkfsync00000000000000000";
                require(seed_sidecar_negs_and_k2(ul_cal, {ul_key}),
                        "H4/P1-05: seed single-key .neg (K1) + K2 before post_unlink_parent_fsync fault");
                uint64_t g0 = 0, ng0 = 0;
                bool hn0 = false;
                require(q4::cal_read_generation(path_u8(ul_cal), ul_key, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: read starting negative generation before post_unlink fault");
                {
                    FaultResetGuard guard;
                    static std::atomic<int> uhits{0};
                    uhits.store(0);
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (st == q4::cal_durability_stage::post_unlink_parent_fsync &&
                            p.find("p105_post_unlink_fsync_fail.cal.neg") != std::string::npos) {
                            uhits.fetch_add(1);
                            return true;
                        }
                        // Also fault any second primary rename if a repair write were ever attempted!
                        if (st == q4::cal_durability_stage::pre_rename_write &&
                            p.find("p105_post_unlink_fsync_fail.cal") != std::string::npos &&
                            p.find(".neg") == std::string::npos && p.find(".tx") == std::string::npos &&
                            uhits.load() >= 1) {
                            return true;
                        }
                        return false;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string ul_warn;
                    const bool ok = q4::cal_write_if_not_superseded(
                        path_u8(ul_cal), ul_key, "cuda", "v2.0.0", pos, 60.0, 20.0,
                        g0, hn0, ng0, nullptr, &ul_warn, hgpu, hdrv);
                    require(!ok && uhits.load() >= 1 && !fs::exists(path_from_utf8(path_u8(ul_cal) + ".neg")),
                            "H4/P1-05/P2-02: post_unlink_parent_fsync fault fails cleanly even after sole .neg disappears: " + ul_warn);
                }
                // Independent fresh child reader MUST check BOTH K1 (verified_negative, NEVER positive!) AND exact K2!
                const auto r_unl = run_cli_bin_capture(
                    td, path_from_utf8(g_self_exe_path), "p105_post_unl_k1_reader",
                    "--p5b-cal-reader-helper \"" + path_u8(ul_cal) + "\" \"" + ul_key +
                        "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative");
                require(r_unl.exit_code == 0,
                        "H4/P1-05/P2-02: fresh child reader sees K1=verified_negative even after sole .neg unlinked + failed sync (no repair write needed!): " +
                            r_unl.stderr_text);
                verify_k2_exact(ul_cal, "post_unlink_fsync");
                mark_control_ran("P1-05-double-fault-reader");
            }

            // (c) Multi-key `.neg` sidecar (K1 + K3 in `.neg`, K2 in primary):
            //     Test pre_rename_write on `.neg`, post_rename_parent_fsync on `.neg`, pre_commit_tx on `.tx`,
            //     AND subsequent clean commit of K1 leaving K3=verified_negative and K2 exact!
            {
                const fs::path mk_cal = td.path / "p105_multikey_sidecar.cal";
                const std::string mk_k1 = "v2:multikeyk1000000000000000000000";
                const std::string mk_k3 = "v2:multikeyk3000000000000000000000";
                require(seed_sidecar_negs_and_k2(mk_cal, {mk_k1, mk_k3}),
                        "H4/P1-05: seed multi-key .neg (K1 + K3) and primary K2");
                auto check_mk_state = [&](const std::string & tag, const std::string & k1_want,
                                          const std::string & k1_fields) {
                    std::string k1_args = "--p5b-cal-reader-helper \"" + path_u8(mk_cal) + "\" \"" + mk_k1 +
                                          "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" " + k1_want;
                    if (!k1_fields.empty()) k1_args += " \"" + k1_fields + "\"";
                    const auto r1 = run_cli_bin_capture(td, path_from_utf8(g_self_exe_path), "p105_mk_k1_" + tag, k1_args);
                    const auto r3 = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p105_mk_k3_" + tag,
                        "--p5b-cal-reader-helper \"" + path_u8(mk_cal) + "\" \"" + mk_k3 +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative");
                    require(r1.exit_code == 0 && r3.exit_code == 0,
                            "H4/P1-05: multi-key .neg " + tag + " K1(" + k1_want + ")=" + r1.stderr_text +
                                " K3(neg)=" + r3.stderr_text);
                    verify_k2_exact(mk_cal, "mk_" + tag);
                };

                uint64_t g0 = 0, ng0 = 0; bool hn0 = false;
                require(q4::cal_read_generation(path_u8(mk_cal), mk_k1, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: read generation on multi-key .neg");
                // (c1) pre_rename_write fault on multi-key .neg
                {
                    FaultResetGuard guard;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        return st == q4::cal_durability_stage::pre_rename_write &&
                               p.find("p105_multikey_sidecar.cal.neg") != std::string::npos;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string w;
                    require(!q4::cal_write_if_not_superseded(
                                path_u8(mk_cal), mk_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                            "H4/P1-05: multi-key .neg pre_rename_write fault fails");
                }
                check_mk_state("neg_pre_rename", "verified_negative", "");

                // (c2) post_rename_parent_fsync fault on multi-key .neg (K1 removed from .neg, K3 remains in .neg!)
                require(q4::cal_read_generation(path_u8(mk_cal), mk_k1, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: re-read generation before multi-key .neg post_rename_parent_fsync fault");
                {
                    FaultResetGuard guard;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        return st == q4::cal_durability_stage::post_rename_parent_fsync &&
                               p.find("p105_multikey_sidecar.cal.neg") != std::string::npos;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string w;
                    require(!q4::cal_write_if_not_superseded(
                                path_u8(mk_cal), mk_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                            "H4/P1-05: multi-key .neg post_rename_parent_fsync fault fails");
                }
                check_mk_state("neg_post_rename", "verified_negative", "");

                // (c3) Step 3 pre_commit_tx fault on `<path>.tx` (after K1 already cleared from `.neg`)!
                require(q4::cal_read_generation(path_u8(mk_cal), mk_k1, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: re-read generation before Step 3 pre_commit_tx fault");
                {
                    FaultResetGuard guard;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        return st == q4::cal_durability_stage::pre_commit_tx &&
                               p.find("p105_multikey_sidecar.cal.tx") != std::string::npos;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string w;
                    require(!q4::cal_write_if_not_superseded(
                                path_u8(mk_cal), mk_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                            "H4/P1-05: Step 3 pre_commit_tx fault fails before publication");
                }
                check_mk_state("pre_commit_tx", "verified_negative", "");

                // (c4) Clean commit of K1 succeeds: K1 becomes verified_positive (exact fields!), K3 stays verified_negative, K2 stays exact!
                require(q4::cal_read_generation(path_u8(mk_cal), mk_k1, "cuda", "v2.0.0",
                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                        "H4/P1-05: re-read generation before clean multi-key commit");
                {
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4; pos.min_p = 0.5f;
                    std::string w;
                    require(q4::cal_write_if_not_superseded(
                                path_u8(mk_cal), mk_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                            "H4/P1-05: clean retry after faults publishes K1 durably: " + w);
                }
                check_mk_state("clean_commit", "verified_positive",
                               "fields:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5");
            }

            // (d) Direct `cal_write` uses the EXACT SAME single durable publication point!
            //     Inject pre_rename_write, post_rename_parent_fsync, and pre_commit_tx on BOTH
            //     a fresh key K1 (must stay `miss`, NEVER `verified_positive`) AND an update to an
            //     already-committed positive key K1 (must keep old fields `lookup/w2`, NEVER failed `mtp/w4`),
            //     while K2 keeps exact fields across every fault!
            {
                const fs::path dw_cal = td.path / "p105_direct_cal_write_faults.cal";
                const std::string dw_k1 = "v2:directcalwrite00000000000000000";
                require(seed_unrelated_k2(dw_cal), "H4/P1-05: seed K2 before direct cal_write fault tests");
                const q4::cal_durability_stage dw_stages[3] = {
                    q4::cal_durability_stage::pre_rename_write,
                    q4::cal_durability_stage::post_rename_parent_fsync,
                    q4::cal_durability_stage::pre_commit_tx,
                };
                for (int si = 0; si < 3; ++si) {
                    const auto target_stage = dw_stages[si];
                    FaultResetGuard guard;
                    static q4::cal_durability_stage s_want_stage = q4::cal_durability_stage::pre_rename_write;
                    s_want_stage = target_stage;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (p.find("p105_direct_cal_write_faults.cal") == std::string::npos) return false;
                        if (s_want_stage == q4::cal_durability_stage::pre_commit_tx) {
                            return st == q4::cal_durability_stage::pre_commit_tx &&
                                   p.find(".tx") != std::string::npos;
                        }
                        return st == s_want_stage && p.find(".tx") == std::string::npos;
                    });
                    q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
                    std::string dw_w;
                    require(!q4::cal_write(path_u8(dw_cal), dw_k1, "cuda", "v2.0.0", pos, 60.0, 20.0, &dw_w, hgpu, hdrv),
                            "H4/P1-05: direct cal_write fault stage " + std::to_string(si) + " returns false");
                    const auto r_dw = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p105_dw_k1_s" + std::to_string(si),
                        "--p5b-cal-reader-helper \"" + path_u8(dw_cal) + "\" \"" + dw_k1 +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" miss");
                    require(r_dw.exit_code == 0,
                            "H4/P1-05: fresh reader sees K1=miss (NEVER published positive) after direct cal_write fault stage " +
                                std::to_string(si) + ": " + r_dw.stderr_text);
                    verify_k2_exact(dw_cal, "dw_miss_s" + std::to_string(si));
                }
                // Commit K1 as lookup/w2, then run the COMPLETE already-committed update fault matrix
                // (pre_rename, post_rename_sync, pre_commit, post_commit_write, commit_flush,
                // commit_flush + failed rollback, and commit_close after durable flush)!
                // Fresh readers check BOTH cal_read_status AND cal_get for strict agreement, plus K2!
                q4::drafting_choice old_k1; old_k1.lookup = true; old_k1.window = 2; old_k1.min_p = 0.25f;
                require(q4::cal_write(path_u8(dw_cal), dw_k1, "cuda", "v2.0.0", old_k1, 40.0, 20.0, nullptr, hgpu, hdrv),
                        "H4/P1-05: commit initial K1 lookup/w2 via direct cal_write");
                const q4::cal_durability_stage upd_uncommit_stages[5] = {
                    q4::cal_durability_stage::pre_rename_write,
                    q4::cal_durability_stage::post_rename_parent_fsync,
                    q4::cal_durability_stage::pre_commit_tx,
                    q4::cal_durability_stage::post_commit_write_tx,
                    q4::cal_durability_stage::commit_flush_tx,
                };
                for (int ui = 0; ui < 5; ++ui) {
                    FaultResetGuard guard;
                    static q4::cal_durability_stage s_upd_stage = q4::cal_durability_stage::pre_rename_write;
                    s_upd_stage = upd_uncommit_stages[ui];
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (p.find("p105_direct_cal_write_faults.cal") == std::string::npos) return false;
                        const bool is_tx = (p.find(".tx") != std::string::npos);
                        if (s_upd_stage == q4::cal_durability_stage::pre_commit_tx ||
                            s_upd_stage == q4::cal_durability_stage::post_commit_write_tx ||
                            s_upd_stage == q4::cal_durability_stage::commit_flush_tx) {
                            return st == s_upd_stage && is_tx;
                        }
                        return st == s_upd_stage && !is_tx;
                    });
                    q4::drafting_choice new_k1; new_k1.mtp = true; new_k1.window = 8; new_k1.min_p = 0.75f;
                    q4::cal_append_outcome out_st = q4::cal_append_outcome::committed;
                    std::string dw_w;
                    require(!q4::cal_write_with_outcome(path_u8(dw_cal), dw_k1, "cuda", "v2.0.0", new_k1, 90.0, 20.0,
                                                        &out_st, &dw_w, hgpu, hdrv) &&
                            out_st == q4::cal_append_outcome::uncommitted,
                            "H4/P1-05/P2-02: already-committed update rollback stage " + std::to_string(ui) +
                                " returns uncommitted: " + dw_w);
                    const auto r_old = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p105_dw_upd_s" + std::to_string(ui),
                        "--p5b-cal-reader-helper \"" + path_u8(dw_cal) + "\" \"" + dw_k1 +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv +
                            "\" verified_positive \"fields:choice=lookup,mtp=0,lookup=1,trained=0,window=2,min_p=0.25\"");
                    require(r_old.exit_code == 0,
                            "H4/P1-05/P2-02: fresh readers (cal_read_status + cal_get) preserve exact prior K1 after stage " +
                                std::to_string(ui) + ": " + r_old.stderr_text);
                    verify_k2_exact(dw_cal, "dw_upd_s" + std::to_string(ui));
                }
                // (d2) Post-write / flush failure + unsuccessful rollback -> outcome == uncertain;
                //      fresh readers (cal_read_status + cal_get) agree on prior or committed K1, and K2 stays exact!
                {
                    FaultResetGuard guard;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        if (p.find("p105_direct_cal_write_faults.cal.tx") == std::string::npos) return false;
                        return st == q4::cal_durability_stage::commit_flush_tx ||
                               st == q4::cal_durability_stage::commit_rollback_tx;
                    });
                    q4::drafting_choice new_k1; new_k1.mtp = true; new_k1.window = 8; new_k1.min_p = 0.75f;
                    q4::cal_append_outcome out_st = q4::cal_append_outcome::committed;
                    std::string dw_w;
                    require(!q4::cal_write_with_outcome(path_u8(dw_cal), dw_k1, "cuda", "v2.0.0", new_k1, 90.0, 20.0,
                                                        &out_st, &dw_w, hgpu, hdrv) &&
                            out_st == q4::cal_append_outcome::uncertain &&
                            dw_w.find("uncertain") != std::string::npos,
                            "H4/P1-05: flush+rollback fault reports explicit uncertain outcome: " + dw_w);
                }
                {
                    const auto r_unc = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p105_dw_upd_uncertain",
                        "--p5b-cal-reader-helper \"" + path_u8(dw_cal) + "\" \"" + dw_k1 +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv +
                            "\" agree_prior_or_committed \"prior_pos:choice=lookup,mtp=0,lookup=1,trained=0,window=2,min_p=0.25;committed_pos:choice=mtp,mtp=1,lookup=0,trained=0,window=8,min_p=0.75\"");
                    require(r_unc.exit_code == 0,
                            "H4/P1-05: fresh cal_read_status + cal_get agree on prior or committed K1 after failed rollback: " +
                                r_unc.stderr_text);
                    verify_k2_exact(dw_cal, "dw_upd_uncertain");
                }
                // (d3) Close error AFTER durable flush -> returns true with committed_close_warning;
                //      fresh readers (cal_read_status + cal_get) BOTH see committed K1, and K2 stays exact!
                {
                    FaultResetGuard guard;
                    q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                        return st == q4::cal_durability_stage::commit_close_tx &&
                               p.find("p105_direct_cal_write_faults.cal.tx") != std::string::npos;
                    });
                    q4::drafting_choice fin_k1; fin_k1.mtp = true; fin_k1.lookup = true; fin_k1.window = 4; fin_k1.min_p = 0.6f;
                    q4::cal_append_outcome out_st = q4::cal_append_outcome::uncommitted;
                    std::string dw_w;
                    require(q4::cal_write_with_outcome(path_u8(dw_cal), dw_k1, "cuda", "v2.0.0", fin_k1, 95.0, 20.0,
                                                       &out_st, &dw_w, hgpu, hdrv) &&
                            out_st == q4::cal_append_outcome::committed_close_warning && !dw_w.empty(),
                            "H4/P1-05: close fault after durable flush returns committed_close_warning: " + dw_w);
                }
                {
                    const auto r_cls = run_cli_bin_capture(
                        td, path_from_utf8(g_self_exe_path), "p105_dw_upd_close_warn",
                        "--p5b-cal-reader-helper \"" + path_u8(dw_cal) + "\" \"" + dw_k1 +
                            "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv +
                            "\" verified_positive \"fields:choice=mtp+lookup,mtp=1,lookup=1,trained=0,window=4,min_p=0.6\"");
                    require(r_cls.exit_code == 0,
                            "H4/P1-05: fresh cal_read_status + cal_get both see committed K1 after close warning: " +
                                r_cls.stderr_text);
                    verify_k2_exact(dw_cal, "dw_upd_close_warn");
                }

                // (e) P1-05 R9: Guarded writer (`cal_write_if_not_superseded_with_outcome`) over prior negative K1
                //     tested at post_commit_write_tx, commit_flush_tx, commit_flush_tx + commit_rollback_tx, and commit_close_tx!
                {
                    const fs::path gw_cal = td.path / "p105_guarded_tx_faults.cal";
                    const std::string gw_k1 = "v2:guardedtxfaults0000000000000000";
                    require(seed_sidecar_negs_and_k2(gw_cal, {gw_k1}),
                            "H4/P1-05: seed sidecar negative K1 + primary K2 for guarded tx fault tests");
                    uint64_t g0 = 0, ng0 = 0; bool hn0 = false;
                    for (int gi = 0; gi < 2; ++gi) {
                        require(q4::cal_read_generation(path_u8(gw_cal), gw_k1, "cuda", "v2.0.0",
                                                        g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                                "H4/P1-05: read generation before guarded post-write/flush fault");
                        FaultResetGuard guard;
                        static q4::cal_durability_stage s_gw_stage = q4::cal_durability_stage::post_commit_write_tx;
                        s_gw_stage = (gi == 0) ? q4::cal_durability_stage::post_commit_write_tx
                                               : q4::cal_durability_stage::commit_flush_tx;
                        q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                            return st == s_gw_stage && p.find("p105_guarded_tx_faults.cal.tx") != std::string::npos;
                        });
                        q4::drafting_choice pos; pos.mtp = true; pos.window = 4; pos.min_p = 0.5f;
                        q4::cal_append_outcome out_st = q4::cal_append_outcome::committed;
                        std::string gw_w;
                        require(!q4::cal_write_if_not_superseded_with_outcome(
                                    path_u8(gw_cal), gw_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                    g0, hn0, ng0, nullptr, &out_st, &gw_w, hgpu, hdrv) &&
                                out_st == q4::cal_append_outcome::uncommitted,
                                "H4/P1-05: guarded post-write/flush fault rolls back to uncommitted: " + gw_w);
                        const auto r_gn = run_cli_bin_capture(
                            td, path_from_utf8(g_self_exe_path), "p105_gw_rb_" + std::to_string(gi),
                            "--p5b-cal-reader-helper \"" + path_u8(gw_cal) + "\" \"" + gw_k1 +
                                "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv + "\" verified_negative");
                        require(r_gn.exit_code == 0,
                                "H4/P1-05: fresh readers agree on prior negative K1 after guarded post-write/flush rollback: " +
                                    r_gn.stderr_text);
                        verify_k2_exact(gw_cal, "gw_rb_" + std::to_string(gi));
                    }
                    // Guarded flush + failed rollback -> uncertain outcome, fresh readers agree on prior neg or committed pos!
                    require(q4::cal_read_generation(path_u8(gw_cal), gw_k1, "cuda", "v2.0.0",
                                                    g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                            "H4/P1-05: read generation before guarded failed-rollback fault");
                    {
                        FaultResetGuard guard;
                        q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                            if (p.find("p105_guarded_tx_faults.cal.tx") == std::string::npos) return false;
                            return st == q4::cal_durability_stage::commit_flush_tx ||
                                   st == q4::cal_durability_stage::commit_rollback_tx;
                        });
                        q4::drafting_choice pos; pos.mtp = true; pos.window = 4; pos.min_p = 0.5f;
                        q4::cal_append_outcome out_st = q4::cal_append_outcome::committed;
                        std::string gw_w;
                        require(!q4::cal_write_if_not_superseded_with_outcome(
                                    path_u8(gw_cal), gw_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                    g0, hn0, ng0, nullptr, &out_st, &gw_w, hgpu, hdrv) &&
                                out_st == q4::cal_append_outcome::uncertain,
                                "H4/P1-05: guarded flush+rollback fault reports uncertain outcome: " + gw_w);
                    }
                    {
                        const auto r_gu = run_cli_bin_capture(
                            td, path_from_utf8(g_self_exe_path), "p105_gw_unc",
                            "--p5b-cal-reader-helper \"" + path_u8(gw_cal) + "\" \"" + gw_k1 +
                                "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv +
                                "\" agree_prior_or_committed \"prior_neg;committed_pos:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5\"");
                        require(r_gu.exit_code == 0,
                                "H4/P1-05: fresh readers agree on prior negative or committed K1 after guarded failed rollback: " +
                                    r_gu.stderr_text);
                        verify_k2_exact(gw_cal, "gw_unc");
                    }
                    // Guarded close error on a fresh negative store -> committed_close_warning!
                    const fs::path gw_cls = td.path / "p105_guarded_close_warn.cal";
                    require(seed_sidecar_negs_and_k2(gw_cls, {gw_k1}) &&
                            q4::cal_read_generation(path_u8(gw_cls), gw_k1, "cuda", "v2.0.0",
                                                    g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                            "H4/P1-05: seed guarded close-warning store");
                    {
                        FaultResetGuard guard;
                        q4::set_cal_durability_fault_hook([](q4::cal_durability_stage st, const std::string & p) -> bool {
                            return st == q4::cal_durability_stage::commit_close_tx &&
                                   p.find("p105_guarded_close_warn.cal.tx") != std::string::npos;
                        });
                        q4::drafting_choice pos; pos.mtp = true; pos.window = 4; pos.min_p = 0.5f;
                        q4::cal_append_outcome out_st = q4::cal_append_outcome::uncommitted;
                        std::string gw_w;
                        require(q4::cal_write_if_not_superseded_with_outcome(
                                    path_u8(gw_cls), gw_k1, "cuda", "v2.0.0", pos, 60.0, 20.0,
                                    g0, hn0, ng0, nullptr, &out_st, &gw_w, hgpu, hdrv) &&
                                out_st == q4::cal_append_outcome::committed_close_warning && !gw_w.empty(),
                                "H4/P1-05: guarded close fault after flush returns committed_close_warning: " + gw_w);
                    }
                    {
                        const auto r_gc = run_cli_bin_capture(
                            td, path_from_utf8(g_self_exe_path), "p105_gw_cls",
                            "--p5b-cal-reader-helper \"" + path_u8(gw_cls) + "\" \"" + gw_k1 +
                                "\" cuda v2.0.0 \"" + hgpu + "\" \"" + hdrv +
                                "\" verified_positive \"fields:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5\"");
                        require(r_gc.exit_code == 0,
                                "H4/P1-05: fresh readers agree on committed K1 after guarded close warning: " +
                                    r_gc.stderr_text);
                        verify_k2_exact(gw_cls, "gw_cls");
                    }
                }

                // (f) R8-P1-01: Incomplete `.tx` line recovery (BOTH incomplete first line `com` AND
                //     incomplete later line `<existing>\ncom` without trailing newline) on BOTH guarded
                //     (`cal_write_if_not_superseded`) AND direct (`cal_write`) writers with unrelated key
                //     K2 and a prior decision on K1!
                {
                    for (int mode = 0; mode < 2; ++mode) {
                        const bool incomplete_first_line = (mode == 0);
                        const std::string mtag = incomplete_first_line ? "first_line" : "later_line";

                        // (f1) Direct writer (`cal_write`) over prior committed K1 (`lookup/w2`) + unrelated K2:
                        {
                            const fs::path dcal = td.path / ("r8p101_dir_" + mtag + ".cal");
                            const fs::path dtx  = path_from_utf8(path_u8(dcal) + ".tx");
                            const std::string dk1 = "v2:r8p101dk1" + std::to_string(mode) + "0000000000000000000";
                            if (incomplete_first_line) {
                                // Prior K2 (legacy/pre-tx committed line) + prior K1 (legacy committed lookup/w2) + `.tx` = "com"
                                const std::string hkey = q4::cal_host_key(hgpu, hdrv);
                                const std::string k2_legacy = "drafting model=legacy_k2.gguf:100 backend=cuda engine=v2.0.0 host=" + hkey +
                                                              " choice=lookup spec_window=3 spec_min_p=0.5 tok_s=45.00 off_tok_s=20.00\n";
                                const std::string k1_legacy = "drafting model=legacy_k1.gguf:100 backend=cuda engine=v2.0.0 host=" + hkey +
                                                              " choice=lookup spec_window=2 spec_min_p=0.25 tok_s=40.00 off_tok_s=20.00\n";
                                write_bytes(dcal, k2_legacy + k1_legacy);
                                write_bytes(dtx, "com");  // incomplete FIRST line (no newline!)
                                q4::drafting_choice upd; upd.mtp = true; upd.window = 4; upd.min_p = 0.5f;
                                std::string w;
                                require(q4::cal_write(path_u8(dcal), "legacy_k1.gguf:100", "cuda", "v2.0.0",
                                                      upd, 80.0, 20.0, &w, hgpu, hdrv),
                                        "H4/R8-P1-01: direct cal_write recovers from incomplete first line 'com' in .tx: " + w);
                                const std::string tx_after = read_all_bytes(dtx);
                                require(tx_after.find("comcommit") == std::string::npos &&
                                        tx_after.rfind("commit ", 0) == 0,
                                        "H4/R8-P1-01: incomplete first line 'com' truncated cleanly before appending commit");
                                const auto r1 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_dir_first_k1",
                                    "--p5b-cal-reader-helper \"" + path_u8(dcal) + "\" \"legacy_k1.gguf:100\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5\"");
                                const auto r2 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_dir_first_k2",
                                    "--p5b-cal-reader-helper \"" + path_u8(dcal) + "\" \"legacy_k2.gguf:100\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=lookup,mtp=0,lookup=1,trained=0,window=3,min_p=0.5\"");
                                require(r1.exit_code == 0 && r2.exit_code == 0,
                                        "H4/R8-P1-01: fresh readers see new K1 and intact K2 after direct incomplete-first-line recovery: " +
                                            r1.stderr_text + " / " + r2.stderr_text);
                            } else {
                                require(seed_unrelated_k2(dcal), "H4/R8-P1-01: seed K2 for direct later-line test");
                                q4::drafting_choice p1; p1.lookup = true; p1.window = 2; p1.min_p = 0.25f;
                                require(q4::cal_write(path_u8(dcal), dk1, "cuda", "v2.0.0", p1, 40.0, 20.0, nullptr, hgpu, hdrv),
                                        "H4/R8-P1-01: seed prior K1 for direct later-line test");
                                // Append incomplete tail `com` (NO newline) after existing committed `.tx` lines!
                                write_bytes(dtx, read_all_bytes(dtx) + "com");
                                q4::drafting_choice upd; upd.mtp = true; upd.window = 8; upd.min_p = 0.75f;
                                std::string w;
                                require(q4::cal_write(path_u8(dcal), dk1, "cuda", "v2.0.0",
                                                      upd, 85.0, 20.0, &w, hgpu, hdrv),
                                        "H4/R8-P1-01: direct cal_write recovers from incomplete later line 'com' in .tx: " + w);
                                const std::string tx_after = read_all_bytes(dtx);
                                require(tx_after.find("comcommit") == std::string::npos &&
                                        tx_after.find("\ncom\n") == std::string::npos,
                                        "H4/R8-P1-01: incomplete later line 'com' truncated (not newline-terminated) before append");
                                const auto r1 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_dir_later_k1",
                                    "--p5b-cal-reader-helper \"" + path_u8(dcal) + "\" \"" + dk1 + "\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=mtp,mtp=1,lookup=0,trained=0,window=8,min_p=0.75\"");
                                require(r1.exit_code == 0,
                                        "H4/R8-P1-01: fresh readers see updated K1 after direct incomplete-later-line recovery: " +
                                            r1.stderr_text);
                                verify_k2_exact(dcal, "r8p101_dir_later");
                            }
                        }

                        // (f2) Guarded writer (`cal_write_if_not_superseded`) replacing prior negative K1 + unrelated K2:
                        {
                            const fs::path gcal = td.path / ("r8p101_guard_" + mtag + ".cal");
                            const fs::path gtx  = path_from_utf8(path_u8(gcal) + ".tx");
                            const std::string gk1 = "v2:r8p101gk1" + std::to_string(mode) + "0000000000000000000";
                            if (incomplete_first_line) {
                                const std::string hkey = q4::cal_host_key(hgpu, hdrv);
                                const std::string k2_legacy = "drafting model=legacy_gk2.gguf:100 backend=cuda engine=v2.0.0 host=" + hkey +
                                                              " choice=lookup spec_window=3 spec_min_p=0.5 tok_s=45.00 off_tok_s=20.00\n";
                                write_bytes(gcal, k2_legacy);
                                require(seed_verified_neg(gcal, gk1), "H4/R8-P1-01: seed verified_negative for guarded first-line test");
                                write_bytes(gtx, "com");  // incomplete FIRST line (no newline!)
                                uint64_t g0 = 0, ng0 = 0; bool hn0 = false;
                                require(q4::cal_read_generation(path_u8(gcal), gk1, "cuda", "v2.0.0",
                                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                                        "H4/R8-P1-01: read generation with incomplete first line in .tx");
                                q4::drafting_choice upd; upd.mtp = true; upd.window = 4; upd.min_p = 0.5f;
                                std::string w;
                                require(q4::cal_write_if_not_superseded(
                                            path_u8(gcal), gk1, "cuda", "v2.0.0", upd, 75.0, 20.0,
                                            g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                                        "H4/R8-P1-01: guarded writer recovers from incomplete first line 'com' in .tx: " + w);
                                const std::string tx_after = read_all_bytes(gtx);
                                require(tx_after.find("comcommit") == std::string::npos &&
                                        tx_after.rfind("commit ", 0) == 0,
                                        "H4/R8-P1-01: guarded incomplete first line truncated cleanly before append");
                                const auto r1 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_grd_first_k1",
                                    "--p5b-cal-reader-helper \"" + path_u8(gcal) + "\" \"" + gk1 + "\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5\"");
                                const auto r2 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_grd_first_k2",
                                    "--p5b-cal-reader-helper \"" + path_u8(gcal) + "\" \"legacy_gk2.gguf:100\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=lookup,mtp=0,lookup=1,trained=0,window=3,min_p=0.5\"");
                                require(r1.exit_code == 0 && r2.exit_code == 0,
                                        "H4/R8-P1-01: fresh readers see replaced K1 and intact K2 after guarded incomplete-first-line recovery: " +
                                            r1.stderr_text + " / " + r2.stderr_text);
                            } else {
                                require(seed_unrelated_k2(gcal) && seed_verified_neg(gcal, gk1),
                                        "H4/R8-P1-01: seed K2 + prior negative K1 for guarded later-line test");
                                write_bytes(gtx, read_all_bytes(gtx) + "com");  // incomplete LATER line (no newline!)
                                uint64_t g0 = 0, ng0 = 0; bool hn0 = false;
                                require(q4::cal_read_generation(path_u8(gcal), gk1, "cuda", "v2.0.0",
                                                                g0, hn0, ng0, nullptr, hgpu, hdrv) && hn0,
                                        "H4/R8-P1-01: read generation with incomplete later line in .tx");
                                q4::drafting_choice upd; upd.mtp = true; upd.window = 4; upd.min_p = 0.5f;
                                std::string w;
                                require(q4::cal_write_if_not_superseded(
                                            path_u8(gcal), gk1, "cuda", "v2.0.0", upd, 75.0, 20.0,
                                            g0, hn0, ng0, nullptr, &w, hgpu, hdrv),
                                        "H4/R8-P1-01: guarded writer recovers from incomplete later line 'com' in .tx: " + w);
                                const std::string tx_after = read_all_bytes(gtx);
                                require(tx_after.find("comcommit") == std::string::npos &&
                                        tx_after.find("\ncom\n") == std::string::npos,
                                        "H4/R8-P1-01: guarded incomplete later line truncated cleanly before append");
                                const auto r1 = run_cli_bin_capture(
                                    td, path_from_utf8(g_self_exe_path), "r8p101_grd_later_k1",
                                    "--p5b-cal-reader-helper \"" + path_u8(gcal) + "\" \"" + gk1 + "\" cuda v2.0.0 \"" +
                                        hgpu + "\" \"" + hdrv +
                                        "\" verified_positive \"fields:choice=mtp,mtp=1,lookup=0,trained=0,window=4,min_p=0.5\"");
                                require(r1.exit_code == 0,
                                        "H4/R8-P1-01: fresh readers see replaced K1 after guarded incomplete-later-line recovery: " +
                                            r1.stderr_text);
                                verify_k2_exact(gcal, "r8p101_grd_later");
                            }
                        }
                    }
                    mark_control_ran("R8-P1-01-incomplete-tx-recovery");
                }
                mark_control_ran("P1-05-single-commit-point");
            }
        }
#endif

        // 5b-8. R4-P1-01 & R4-P1-02:
        //       - Explicit lookup/mtp with valid IDs + clean store succeeds; matching negative blocks;
        //         missing IDs with missing_evidence_hint fails closed naming missing evidence!
        //       - Winning window=2 and window=8 propagate exact winning window & min_p (not just booleans)!
        //       - Forced remeasure=true still runs when draft asset is supplied with auto (P1-07)!
        {
            // R4-P1-01: explicit lookup/mtp missing evidence diagnostic
            const fs::path r4p101_cal = td.path / "r4p101_explicit.cal";
            q4::drafting_request miss_rq;
            miss_rq.mode = "lookup";
            miss_rq.cal_file = path_u8(r4p101_cal);
            miss_rq.model_key = "v2:r4p101explicit0000000000000000000";
            miss_rq.backend_name = "cuda";
            miss_rq.engine = "v2.0.0";
            miss_rq.host_gpu = hgpu;
            miss_rq.host_driver = hdrv;
            miss_rq.missing_evidence_hint = "missing --draft-ids workload file";
            std::ostringstream mlog;
            const auto md = q4::choose_drafting(miss_rq, nullptr, mlog);
            require(!md.lookup && !md.mtp && md.blocked &&
                    (md.why.find("--draft-ids") != std::string::npos || mlog.str().find("--draft-ids") != std::string::npos),
                    "H4/R4-P1-01: explicit lookup without --draft-ids fails closed naming missing evidence");

            // Explicit mtp with valid IDs + clean store measures and enables cleanly!
            q4::drafting_request good_exp = miss_rq;
            good_exp.mode = "mtp";
            good_exp.has_mtp = true;
            good_exp.missing_evidence_hint.clear();
            good_exp.max_new = 4;
            good_exp.requests = {{10, 20, 30, 40}};
            auto make_fast_mtp = [](bool mtp) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                if (!mtp) b->sleep_ms_single_token = 4;
                else b->sleep_ms_single_token = 4;
                return b;
            };
            std::ostringstream glog;
            const auto gd = q4::choose_drafting(good_exp, make_fast_mtp, glog);
            require(gd.mtp && !gd.blocked,
                    "H4/R4-P1-01: explicit --drafting mtp with valid IDs + clean store passes & enables");

            // R4-P1-02: Winners at window=2 and window=8 propagate exact winning window & min_p!
            for (const int want_win : {2, 8}) {
                const fs::path w_cal = td.path / ("r4p102_win_" + std::to_string(want_win) + ".cal");
                q4::drafting_request wrq;
                wrq.mode = "auto";
                wrq.has_mtp = true;
                wrq.cal_file = path_u8(w_cal);
                wrq.model_key = "v2:r4p102win" + std::to_string(want_win) + "000000000000000000000";
                wrq.backend_name = "cuda";
                wrq.engine = "v2.0.0";
                wrq.host_gpu = hgpu;
                wrq.host_driver = hdrv;
                wrq.max_new = (want_win == 8) ? 30 : 10;
                wrq.requests = {{10, 20, 30, 40, 50}};
                auto make_win = [want_win](bool) -> std::unique_ptr<q4::backend> {
                    auto b = std::make_unique<MockDraftBackend>();
                    b->sleep_ms_single_token = 5;
                    b->preferred_draft_window = want_win;
                    b->sleep_ms_wrong_window = 15;
                    return b;
                };
                std::ostringstream wlog;
                const auto wd = q4::choose_drafting(wrq, make_win, wlog);
                q4::drafting_choice cached_w;
                const auto wst = q4::cal_read_status(path_u8(w_cal), wrq.model_key, "cuda", "v2.0.0",
                                                     cached_w, nullptr, hgpu, hdrv);
                require(wd.mtp && wd.window == want_win && wst == q4::cal_lookup_status::verified_positive &&
                        cached_w.window == want_win && cached_w.min_p > 0.0f,
                        "H4/R4-P1-02: winning window=" + std::to_string(want_win) +
                            " propagates exact window & min_p through measurement and cache (got " +
                            std::to_string(wd.window) + ")");
            }
        }
    }

    // 5c. P1-05: Budget-shortened baseline (budget cuts off req 1 of 2) MUST NOT certify full workload!
    {
        const fs::path bud_cal = td.path / "budget_shortened.cal";
        q4::drafting_request brq;
        brq.mode = "auto"; brq.has_mtp = true;
        brq.cal_file = path_u8(bud_cal);
        brq.model_key = "v2:budgetshort00000000000000000000000";
        brq.backend_name = "cuda"; brq.engine = "v2.0.0";
        brq.host_gpu = hgpu; brq.host_driver = hdrv;
        brq.max_new = 4;
        brq.budget_s = 0.005;  // 5 ms budget, while req 0 sleeps 20 ms -> req 1 skipped!
        brq.requests = {{10, 20, 30}, {40, 50, 60}};
        auto make_slow = [&](bool) -> std::unique_ptr<q4::backend> {
            auto b = std::make_unique<MockDraftBackend>();
            b->sleep_ms_per_append = 10;
            return b;
        };
        std::ostringstream blog;
        const auto bd = q4::choose_drafting(brq, make_slow, blog);
        require(!bd.mtp && !bd.lookup && bd.blocked,
                "H4/P1-05: budget-shortened baseline does not enable drafting");
        q4::drafting_choice bud_c;
        require(q4::cal_read_status(path_u8(bud_cal), brq.model_key, "cuda", "v2.0.0",
                                    bud_c, nullptr, hgpu, hdrv) != q4::cal_lookup_status::verified_positive,
                "H4/P1-05: budget-shortened workload never certifies verified_positive on disk");
    }

    // 6. Negative persistence + C1 + warm restart + remeasurement clearing negative & removing sidecar.
    {
        q4::drafting_request rq;
        rq.mode = "auto"; rq.has_mtp = true;
        rq.cal_file = def_cal;
        rq.model_key = k_base;
        rq.backend_name = "cuda"; rq.engine = "v2.0.0";
        rq.host_gpu = hgpu; rq.host_driver = hdrv;
        rq.max_new = 10;
        rq.requests = {{10, 20, 30, 40, 50}};

        int make_calls = 0;
        auto make_mismatch = [&](bool) -> std::unique_ptr<q4::backend> {
            ++make_calls;
            auto b = std::make_unique<MockDraftBackend>();
            b->mismatch_on_draft = true;
            return b;
        };
        std::ostringstream l1, l2;
        const auto d1 = q4::choose_drafting(rq, make_mismatch, l1);
        require(!d1.mtp && !d1.lookup && make_calls > 0, "H4/C1: mismatch returns off");
        const int c1 = make_calls;
        const auto d2 = q4::choose_drafting(rq, make_mismatch, l2);
        require(!d2.mtp && !d2.lookup && make_calls == c1, "H4: second call returns off without calling make");

        // Verify persisted negative marker, parsed speeds (tok_s == off_tok_s per C1!), and sidecar cleanup!
        const std::string raw_disk = read_all_bytes(path_from_utf8(def_cal));
        require(raw_disk.find("negative=1") != std::string::npos &&
                raw_disk.find("tok_s=") != std::string::npos &&
                raw_disk.find("off_tok_s=") != std::string::npos &&
                raw_disk.find("schema=v2") != std::string::npos &&
                raw_disk.find("gen=") != std::string::npos,
                "H4/C1: disk record contains negative=1, schema=v2, gen=, tok_s=, and off_tok_s=");
        q4::cal_record parsed_neg;
        require(q4::cal_get(def_cal, "drafting", k_base, "cuda", "v2.0.0", parsed_neg, nullptr, hgpu, hdrv),
                "H4/C1: parse persisted negative record");
        double p_tok_s = -1.0, p_off_s = -2.0;
        require(parsed_neg.number("tok_s", p_tok_s) && parsed_neg.number("off_tok_s", p_off_s) &&
                p_tok_s > 0.0 && p_tok_s == p_off_s,
                "H4/C1: parsed negative tok_s equals off_tok_s (> 0.0)");

        // Explicit remeasurement with fixed backend clears negative, persists positive, and removes any sidecar!
        auto make_fixed = [&](bool) -> std::unique_ptr<q4::backend> {
            ++make_calls;
            auto b = std::make_unique<MockDraftBackend>();
            b->mismatch_on_draft = false;
            return b;
        };
        rq.remeasure = true;
        std::ostringstream l3;
        const auto d3 = q4::choose_drafting(rq, make_fixed, l3);
        q4::drafting_choice post_c;
        require(q4::cal_read_status(def_cal, k_base, "cuda", "v2.0.0", post_c, nullptr, hgpu, hdrv) ==
                    q4::cal_lookup_status::verified_positive &&
                post_c.mtp == d3.mtp && !fs::exists(path_from_utf8(def_cal + ".neg")),
                "H4/C1: complete verified remeasurement replaces negative with verified_positive and removes .neg sidecar");

        // 6b. P1-05/C1: Primary write FAILS while sibling .neg IS writable -> .neg written with tok_s == off_tok_s,
        //     warm restart sees verified_negative, and later fixed remeasurement (once primary writable) cleans .neg!
#if !defined(_WIN32)
        {
            const fs::path pf_dir = td.path / "primary_fail_writable_neg";
            std::error_code ec;
            fs::create_directories(pf_dir, ec);
            const fs::path primary_as_dir = pf_dir / "blocked.cal";
            // Making primary path a directory causes primary rename/write to fail while blocked.cal.neg IS writable!
            // Pass remeasure=true so measurement runs even with blocked primary and exercises C1 sidecar fallback.
            fs::create_directories(primary_as_dir, ec);
            q4::drafting_request pfrq = rq;
            pfrq.cal_file = path_u8(primary_as_dir);
            pfrq.model_key = "v2:primaryfail0000000000000000000000";
            pfrq.remeasure = true;
            std::ostringstream pflog;
            const auto pfd = q4::choose_drafting(pfrq, make_mismatch, pflog);
            require(!pfd.mtp && !pfd.lookup && pfd.blocked,
                    "H4/C1: primary-fail + writable-sidecar mismatch returns off & blocked");
            const fs::path neg_file = path_from_utf8(path_u8(primary_as_dir) + ".neg");
            require(fs::is_regular_file(neg_file),
                    "H4/C1: .neg sidecar created independently when primary store fails");
            const std::string neg_txt = read_all_bytes(neg_file);
            // P2-02(c): Verify attempted primary operation failure in log AND parse fallback speeds numerically!
            require(pflog.str().find("blocked.cal") != std::string::npos &&
                    pflog.str().find("saved negative decision to") != std::string::npos,
                    "H4/C1/P2-02: log confirms attempted primary write failed and fell back to .neg sidecar");
            q4::cal_record parsed_fb_neg;
            require(q4::cal_get(path_u8(neg_file), "drafting", pfrq.model_key, "cuda", "v2.0.0",
                                parsed_fb_neg, nullptr, hgpu, hdrv),
                    "H4/C1/P2-02: parse fallback .neg sidecar record");
            double fb_tok_s = -1.0, fb_off_s = -2.0;
            require(neg_txt.find("negative=1") != std::string::npos &&
                    parsed_fb_neg.number("tok_s", fb_tok_s) &&
                    parsed_fb_neg.number("off_tok_s", fb_off_s) &&
                    fb_tok_s > 0.0 && fb_tok_s == fb_off_s,
                    "H4/C1/P2-02: fallback .neg sidecar records negative=1 and exact numeric tok_s == off_tok_s > 0");
            mark_control_ran("P2-02c-fallback-speeds");
            // Warm restart in a FRESH subprocess reads verified_negative from .neg even with broken primary (P2-02)!
            {
                const pid_t fkid = ::fork();
                if (fkid == 0) {
                    q4::drafting_choice neg_c;
                    const auto st = q4::cal_read_status(path_u8(primary_as_dir), pfrq.model_key, "cuda", "v2.0.0",
                                                        neg_c, nullptr, hgpu, hdrv);
                    std::_Exit(st == q4::cal_lookup_status::verified_negative ? 0 : 1);
                }
                int fst = 0;
                require(fkid > 0 && ::waitpid(fkid, &fst, 0) == fkid && WIFEXITED(fst) && WEXITSTATUS(fst) == 0,
                        "H4/C1/P2-02: fresh subprocess warm restart reads verified_negative from .neg after primary write failure under acquired lock");
            }
            // Restore primary path as normal file and remeasure -> clears .neg sidecar!
            fs::remove_all(primary_as_dir, ec);
            pfrq.remeasure = true;
            (void)q4::choose_drafting(pfrq, make_fixed, pflog);
            q4::drafting_choice neg_c;
            require(!fs::exists(neg_file) &&
                    q4::cal_read_status(path_u8(primary_as_dir), pfrq.model_key, "cuda", "v2.0.0",
                                        neg_c, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_positive,
                    "H4/C1: successful remeasurement after primary recovery cleans up obsolete .neg sidecar");

            // 6c. P1-05/P1-06: Existing store with MISSING .lock in read-only dir (EACCES, not EROFS) MUST fail closed!
            //     AND both primary + .neg write failures fail closed!
            if (::geteuid() != 0) {
                const fs::path ro_nolock = td.path / "readonly_existing_nolock";
                fs::create_directories(ro_nolock, ec);
                write_bytes(ro_nolock / "existing.cal", "# existing store without .lock\n");
                ::chmod(path_u8(ro_nolock).c_str(), 0555);
                {
                    q4::cal_file_lock rlk_miss(path_u8(ro_nolock / "existing.cal"), /*for_write=*/false);
                    require(!rlk_miss.ok(),
                            "H4/P1-06: existing store with missing .lock in non-EROFS read-only dir fails closed (!ok)");
                }
                ::chmod(path_u8(ro_nolock).c_str(), 0755);

                const fs::path ro_dir = td.path / "readonly_cal_dir";
                fs::create_directories(ro_dir, ec);
                write_bytes(ro_dir / "x.cal.lock", "lock");
                ::chmod(path_u8(ro_dir / "x.cal.lock").c_str(), 0000);
                ::chmod(path_u8(ro_dir).c_str(), 0555);
                {
                    q4::cal_file_lock rlk(path_u8(ro_dir / "x.cal"), /*for_write=*/false);
                    require(!rlk.ok(), "H4/P1-06: cal_file_lock reader never returns ok=true on EACCES lock file");
                }
                {
                    q4::cal_file_lock wlk(path_u8(ro_dir / "new.cal"), /*for_write=*/true);
                    require(!wlk.ok(), "H4/P1-06: cal_file_lock writer fails closed on read-only directory");
                }
                q4::drafting_request rorq = rq;
                rorq.cal_file = path_u8(ro_dir / "both_fail.cal");
                rorq.model_key = "v2:bothfail0000000000000000000000000";
                rorq.remeasure = true;
                std::ostringstream rolog;
                const auto rod = q4::choose_drafting(rorq, make_mismatch, rolog);
                require(!rod.mtp && !rod.lookup && rod.blocked,
                        "H4/P1-05: both primary and .neg write failures fail closed (off & blocked)");
                ::chmod(path_u8(ro_dir).c_str(), 0755);
                ::chmod(path_u8(ro_dir / "x.cal.lock").c_str(), 0644);
            }
        }
#endif
    }

    // 7. Cross-process warm restart + cross-process concurrent race with cal_put ("run") writer
    //    + same-key opposite-decision race (slow positive MUST NOT overwrite newer mismatch, P1-06)!
#if !defined(_WIN32)
    {
        // 7a. P1-06: Same-key opposite-decision cross-process race!
        const fs::path opp_cal = td.path / "opposite_decision_race.cal";
        const std::string opp_key = "v2:oppositerace000000000000000000000";
        uint64_t gen_before = 0, neg_gen_before = 0;
        bool had_neg_before = false;
        require(q4::cal_read_generation(path_u8(opp_cal), opp_key, "cuda", "v2.0.0",
                                        gen_before, had_neg_before, neg_gen_before, nullptr, hgpu, hdrv),
                "H4/P1-06: capture starting generation before slow positive measurement");

        // Concurrent child process commits a verified mismatch (negative) for the SAME key!
        const pid_t neg_kid = ::fork();
        if (neg_kid == 0) {
            q4::drafting_request crq;
            crq.cal_file     = path_u8(opp_cal);
            crq.model_key    = opp_key;
            crq.backend_name = "cuda";
            crq.engine       = "v2.0.0";
            crq.host_gpu     = hgpu;
            crq.host_driver  = hdrv;
            crq.has_mtp      = true;
            crq.requests     = {{1, 2, 3}, {4, 5, 6}};
            crq.max_new      = 4;
            crq.budget_s     = 5.0;
            auto make_bad = [](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                b->mismatch_on_draft = true;
                return b;
            };
            std::ostringstream clog;
            const auto cd = q4::choose_drafting(crq, make_bad, clog);
            std::_Exit((!cd.mtp && !cd.lookup && cd.blocked) ? 0 : 1);
        }
        int nst = 0;
        require(neg_kid > 0 && ::waitpid(neg_kid, &nst, 0) == neg_kid && WIFEXITED(nst) && WEXITSTATUS(nst) == 0,
                "H4/P1-06: concurrent child process commits verified mismatch for same key");

        // Now the slow positive measurement finishes and attempts to write with stale gen_before!
        q4::drafting_choice slow_pos;
        slow_pos.mtp = true;
        slow_pos.window = 4;
        bool stale_conflict = false;
        std::string sup_warn;
        const bool wrote_stale = q4::cal_write_if_not_superseded(
            path_u8(opp_cal), opp_key, "cuda", "v2.0.0", slow_pos, 60.0, 20.0,
            gen_before, had_neg_before, neg_gen_before, &stale_conflict, &sup_warn, hgpu, hdrv);
        require(!wrote_stale && stale_conflict,
                "H4/P1-06: slow positive rejected under lock because newer mismatch committed concurrently");
        q4::drafting_choice final_c;
        require(q4::cal_read_status(path_u8(opp_cal), opp_key, "cuda", "v2.0.0",
                                    final_c, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                "H4/P1-06: newer verified_negative survives intact after stale positive rejection");

        // 7a-bis. P1-06 + P2-02(b)+(c):
        //   (1) First-use absent store in writable dir acquires an ACTUAL exclusive/shared OS lock
        //       (!store_definitely_absent()) verified by coordinating a competing first writer child!
        //   (2) Deterministic 3-step handshake concurrent choose_drafting() race:
        //       Child A waits (NO silent timeout continuation!) until Child B commits and signals,
        //       writes barrier_a_ack_b proving acknowledgement BEFORE resuming, records its actual
        //       winning positive candidate & numeric speed, and asserts the EXACT stale-write reason!
        {
            const fs::path conc_cal = td.path / "true_concurrent_chooser_race.cal";
            const fs::path barrier_started = td.path / "conc_child_a_measuring.flag";
            const fs::path barrier_b_done  = td.path / "conc_child_b_committed.flag";
            const fs::path barrier_a_ack_b = td.path / "conc_child_a_ack_b.flag";
            const fs::path child_a_log_p   = td.path / "conc_child_a.log";
            const std::string conc_key = "v2:trueconcrace000000000000000000000";

            // P2-02(b): Assert actual acquired lock on first-use absent store AND coordinate a competing first writer!
            {
                const fs::path fresh_absent2 = td.path / "p106_absent_dir_coord" / "absent2.cal";
                const fs::path wr_started2   = td.path / "p106_wr2_started.flag";
                const fs::path wr_acquired2  = td.path / "p106_wr2_acquired.flag";
                std::error_code ec;
                fs::create_directories(fresh_absent2.parent_path(), ec);
                auto lk = std::make_unique<q4::cal_file_lock>(path_u8(fresh_absent2), /*for_write=*/false);
                require(lk->ok() && !lk->store_definitely_absent() &&
                        fs::exists(path_from_utf8(path_u8(fresh_absent2) + ".lock")),
                        "H4/P1-06/P2-02: coordinated first-use reader acquires real OS lock");
                // Spawn a FRESHLY EXEC'D child process (zero inherited in-process mutexes or flock fds!)
                // so OS file-lock mutual exclusion is genuinely tested across independent processes.
                const pid_t wr_kid = ::fork();
                if (wr_kid == 0) {
                    const std::string arg_cal = path_u8(fresh_absent2);
                    const std::string arg_st  = path_u8(wr_started2);
                    const std::string arg_acq = path_u8(wr_acquired2);
                    ::execl(g_self_exe_path.c_str(), g_self_exe_path.c_str(),
                            "--p5b-cal-writer-lock-helper", arg_cal.c_str(),
                            arg_st.c_str(), arg_acq.c_str(), static_cast<char *>(nullptr));
                    std::_Exit(127);
                }
                for (int w = 0; w < 200 && !fs::exists(wr_started2); ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(60));
                const bool held_blocked = fs::exists(wr_started2) && !fs::exists(wr_acquired2);
                lk.reset();  // Release reader lock -> writer MUST now acquire and exit 0!
                int wst = 0;
                const bool wr_ok = (wr_kid > 0 && ::waitpid(wr_kid, &wst, 0) == wr_kid &&
                                    WIFEXITED(wst) && WEXITSTATUS(wst) == 0);
                require(held_blocked && wr_ok && fs::exists(wr_acquired2),
                        "H4/P1-06/P2-02: first writer blocks while reader lock held and acquires immediately on release");
                mark_control_ran("P2-02b-first-writer-lock");
            }

            const pid_t kid_a = ::fork();
            if (kid_a == 0) {
                q4::drafting_request arq;
                arq.cal_file = path_u8(conc_cal);
                arq.model_key = conc_key;
                arq.backend_name = "cuda";
                arq.engine = "v2.0.0";
                arq.host_gpu = hgpu;
                arq.host_driver = hdrv;
                arq.has_mtp = true;
                arq.requests = {{1, 2, 3, 4}, {5, 6, 7, 8}};
                arq.max_new = 6;
                arq.budget_s = 10.0;
                bool signaled = false;
                auto make_slow_pos = [&](bool) -> std::unique_ptr<q4::backend> {
                    if (!signaled) {
                        signaled = true;
                        write_bytes(barrier_started, "started");
                        // Deterministic handshake: MUST observe Child B commit (NO silent timeout continuation!).
                        int w = 0;
                        for (; w < 1000 && !fs::exists(barrier_b_done); ++w) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        }
                        if (!fs::exists(barrier_b_done)) {
                            std::_Exit(99);  // Fail loudly if handshake never completed!
                        }
                        write_bytes(barrier_a_ack_b, "ack_b_before_resume");
                    }
                    auto b = std::make_unique<MockDraftBackend>();
                    b->mismatch_on_draft = false;
                    b->sleep_ms_single_token = 4;
                    return b;
                };
                std::ostringstream alog;
                const auto ad = q4::choose_drafting(arq, make_slow_pos, alog);
                write_bytes(child_a_log_p, alog.str() + "\nWHY=" + ad.why + "\n");
                std::_Exit((!ad.mtp && !ad.lookup && ad.blocked) ? 0 : 1);
            }
            for (int w = 0; w < 500 && !fs::exists(barrier_started); ++w) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            const bool saw_barrier_a = fs::exists(barrier_started);
            const pid_t kid_b = ::fork();
            if (kid_b == 0) {
                q4::drafting_request brq;
                brq.cal_file = path_u8(conc_cal);
                brq.model_key = conc_key;
                brq.backend_name = "cuda";
                brq.engine = "v2.0.0";
                brq.host_gpu = hgpu;
                brq.host_driver = hdrv;
                brq.has_mtp = true;
                brq.requests = {{1, 2, 3, 4}, {5, 6, 7, 8}};
                brq.max_new = 6;
                brq.budget_s = 10.0;
                auto make_fast_neg = [](bool) -> std::unique_ptr<q4::backend> {
                    auto b = std::make_unique<MockDraftBackend>();
                    b->mismatch_on_draft = true;
                    return b;
                };
                std::ostringstream blog;
                const auto bd = q4::choose_drafting(brq, make_fast_neg, blog);
                q4::drafting_choice bchk;
                const bool b_on_disk =
                    q4::cal_read_status(path_u8(conc_cal), conc_key, "cuda", "v2.0.0",
                                        bchk, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative;
                if (!bd.mtp && !bd.lookup && bd.blocked && b_on_disk) {
                    write_bytes(barrier_b_done, "done");
                    std::_Exit(0);
                }
                std::_Exit(2);
            }
            int ast = 0, bst = 0;
            const bool b_ok = (kid_b > 0 && ::waitpid(kid_b, &bst, 0) == kid_b && WIFEXITED(bst) && WEXITSTATUS(bst) == 0);
            const bool a_ok = (kid_a > 0 && ::waitpid(kid_a, &ast, 0) == kid_a && WIFEXITED(ast) && WEXITSTATUS(ast) == 0);
            const bool saw_barrier_b = fs::exists(barrier_b_done);
            const bool saw_a_ack_b   = fs::exists(barrier_a_ack_b);
            const std::string a_log_txt = read_all_bytes(child_a_log_p);
            // P2-02(c): Assert Child A actually measured a winning non-off candidate AND rejected with exact stale-write result!
            const bool measured_winner =
                (a_log_txt.find("drafting - mtp") != std::string::npos ||
                 a_log_txt.find("drafting - lookup") != std::string::npos);
            const bool exact_stale_result =
                a_log_txt.find("stale positive measurement rejected under lock: a newer negative mismatch") != std::string::npos &&
                a_log_txt.find("WHY=--drafting auto: stale positive measurement discarded after concurrent mismatch - off") != std::string::npos;
            require(saw_barrier_a && saw_barrier_b && saw_a_ack_b && a_ok && b_ok && measured_winner && exact_stale_result,
                    "H4/P1-06/P2-02: deterministic handshake race observed A->B->A-ack, real winning candidate, and EXACT stale-write rejection: " + a_log_txt);
            q4::drafting_choice conc_final;
            require(q4::cal_read_status(path_u8(conc_cal), conc_key, "cuda", "v2.0.0",
                                        conc_final, nullptr, hgpu, hdrv) == q4::cal_lookup_status::verified_negative,
                    "H4/P1-06/P2-02: true concurrent choose_drafting() race leaves verified_negative intact on disk");
            mark_control_ran("P2-02c-deterministic-race");
        }

        const fs::path race_cal = td.path / "cross_proc_race.cal";
        const std::string shared_k = "v2:crossproc000000000000000000000000";
        // Seed an unrelated entry to prove preservation under concurrent cross-process updates!
        q4::cal_record seed_rec;
        seed_rec.kind = "run";
        seed_rec.set("model", "unrelated.gguf:42");
        seed_rec.set("backend", "cpu");
        seed_rec.set("engine", "v2.0.0");
        seed_rec.set("cpu_threads", "6");
        require(q4::cal_put(path_u8(race_cal), seed_rec, nullptr), "H4/P1-06: seed unrelated run record");

        std::vector<pid_t> kids;
        for (int p = 0; p < 4; ++p) {
            const pid_t pid = ::fork();
            if (pid == 0) {
                bool ok = true;
                for (int it = 0; it < 5; ++it) {
                    if (p % 2 == 0) {
                        q4::drafting_choice c;
                        c.mtp = true;
                        c.window = 4;
                        ok = ok && q4::cal_write(path_u8(race_cal), shared_k + "_" + std::to_string(p),
                                                 "cpu", "v2.0.0", c, 12.0 + it, 8.0, nullptr,
                                                 "cpu:host-ram:avx2", "kernel-6.18");
                    } else {
                        q4::cal_record rr;
                        rr.kind = "run";
                        rr.set("model", "proc_" + std::to_string(p) + ".gguf:" + std::to_string(it + 1));
                        rr.set("backend", "cpu");
                        rr.set("engine", "v2.0.0");
                        rr.set("cpu_threads", std::to_string(4 + it));
                        ok = ok && q4::cal_put(path_u8(race_cal), rr, nullptr);
                    }
                }
                std::_Exit(ok ? 0 : 1);
            }
            if (pid > 0) kids.push_back(pid);
        }
        bool all_kids_ok = (kids.size() == 4u);
        for (pid_t pid : kids) {
            int st = 0;
            if (::waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st) != 0) {
                all_kids_ok = false;
            }
        }
        require(all_kids_ok, "H4/P1-06: 4 competing processes (cal_write + cal_put) serialize cleanly with flock");

        // Verify unrelated seed record survived AND both drafting records survived in a separate fresh child process!
        q4::cal_record got_seed;
        require(q4::cal_get(path_u8(race_cal), "run", "unrelated.gguf:42", "cpu", "v2.0.0", got_seed),
                "H4/P1-06: unrelated run record preserved across concurrent cross-process updates");
        const pid_t reader = ::fork();
        if (reader == 0) {
            q4::drafting_choice c0, c2;
            const auto s0 = q4::cal_read_status(path_u8(race_cal), shared_k + "_0", "cpu", "v2.0.0",
                                                c0, nullptr, "cpu:host-ram:avx2", "kernel-6.18");
            const auto s2 = q4::cal_read_status(path_u8(race_cal), shared_k + "_2", "cpu", "v2.0.0",
                                                c2, nullptr, "cpu:host-ram:avx2", "kernel-6.18");
            std::_Exit((s0 == q4::cal_lookup_status::verified_positive &&
                        s2 == q4::cal_lookup_status::verified_positive && c0.mtp && c2.mtp)
                           ? 0
                           : 1);
        }
        int rst = 0;
        require(reader > 0 && ::waitpid(reader, &rst, 0) == reader && WIFEXITED(rst) && WEXITSTATUS(rst) == 0,
                "H4/P1-06: independent warm-restart subprocess verifies persisted records on disk");
    }
#endif
}

// =============================================================================
// Round 6 Comprehensive Controls Covering ALL 20 Native Findings (5 P0 / 14 P1 / 1 P2)
// =============================================================================

void test_r6_all_20_finding_controls() {
    TempDir td("r6_controls");
    std::error_code ec;

    // -------------------------------------------------------------------------
    // 1. R4-P0-01 (native half): Exact-root stage check vs wrapper, double nesting,
    //    unexpected outer sibling, unpinned direct manifest, missing stamp, missing
    //    catalogue against BOTH CLI (--module-check) AND startup (open_production_registry)!
    // -------------------------------------------------------------------------
#ifdef Q4_PROD_STAGE_MODELS
    {
        const fs::path stage(Q4_PROD_STAGE_MODELS);
        auto copy_stage = [&](const fs::path & dst) {
            fs::create_directories(dst, ec);
            fs::copy_file(stage / "production-catalogue.json", dst / "production-catalogue.json",
                          fs::copy_options::overwrite_existing, ec);
            for (const char * id : {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}) {
                fs::create_directories(dst / id, ec);
                fs::copy_file(stage / id / "manifest.json", dst / id / "manifest.json",
                              fs::copy_options::overwrite_existing, ec);
                const std::string libn = std::string("maya-model-") + id + maya::loader::suffix;
                fs::copy_file(stage / id / libn, dst / id / libn,
                              fs::copy_options::overwrite_existing, ec);
            }
        };
        auto startup_ok = [&](const fs::path & root_dir) -> bool {
            maya::loader::Paths mp;
            mp.staged_models = root_dir;
            try {
                auto r = maya::loader::open_production_registry(mp);
                return static_cast<bool>(r.open("hy4"));
            } catch (...) {
                return false;
            }
        };

        // (a) Valid direct child (pinned): passes with expected_id, FAILS unpinned!
        {
            maya::exec::ModuleCheckOptions pin_opt;
            pin_opt.dir = path_u8(stage / "ik2");
            pin_opt.expected_id = "ik2";
            const auto r_pin = maya::exec::run_installed_module_check(pin_opt);
            require(r_pin.ok && r_pin.modules.size() == 1u && r_pin.modules[0].id == "ik2" &&
                    paths_equal_norm(r_pin.verified_dir, path_u8(stage / "ik2")),
                    "R6/R4-P0-01: pinned direct child passes and reports exact verified_dir");

            maya::exec::ModuleCheckOptions unpin_opt;
            unpin_opt.dir = path_u8(stage / "ik2");
            const auto r_unpin = maya::exec::run_installed_module_check(unpin_opt);
            require(!r_unpin.ok && r_unpin.modules.empty(),
                    "R6/R4-P0-01: unpinned check on direct manifest directory MUST fail closed");
            require(!startup_ok(stage / "ik2"),
                    "R6/R4-P0-01: startup open_production_registry rejects direct single-module manifest dir");
        }

        // (b) Valid full stage passes both check & startup and returns exact root
        {
            const fs::path full_s = td.path / "r4p001_full_stage";
            copy_stage(full_s);
            maya::exec::ModuleCheckOptions opt;
            opt.dir = path_u8(full_s);
            const auto r = maya::exec::run_installed_module_check(opt);
            require(r.ok && r.modules.size() == 6u && paths_equal_norm(r.verified_dir, path_u8(full_s)),
                    "R6/R4-P0-01: valid full stage passes with 6 immediate children and exact verified_dir");
            require(startup_ok(full_s), "R6/R4-P0-01: valid full stage passes startup open_production_registry");

            // R6-P2-01: Trailing separator on full stage root AND pinned direct child matches non-trailing results!
            maya::exec::ModuleCheckOptions opt_slash;
            opt_slash.dir = path_u8(full_s) + "/";
            const auto r_slash = maya::exec::run_installed_module_check(opt_slash);
            require(r_slash.ok && r_slash.modules.size() == 6u &&
                        paths_equal_norm(r_slash.verified_dir, r.verified_dir),
                    "R7/R6-P2-01: full stage root with trailing '/' succeeds identically to untrimmed root: " + r_slash.error);

            maya::exec::ModuleCheckOptions pin_slash;
            pin_slash.dir = path_u8(stage / "ik2") + "/";
            pin_slash.expected_id = "ik2";
            const auto r_pin_slash = maya::exec::run_installed_module_check(pin_slash);
            require(r_pin_slash.ok && r_pin_slash.modules.size() == 1u &&
                        r_pin_slash.modules[0].id == "ik2" &&
                        paths_equal_norm(r_pin_slash.verified_dir, path_u8(stage / "ik2")),
                    "R7/R6-P2-01: pinned direct child with trailing '/' succeeds identically: " + r_pin_slash.error);
        }

        // (c) Wrapper (<root>/modules/...) AND double nesting (<root>/modules/modules/...)
        //     AND unexpected outer sibling beside nested modules/ MUST ALL FAIL in BOTH exact-root check AND startup!
        {
            const fs::path wrap_outer = td.path / "r4p001_wrapper";
            copy_stage(wrap_outer / "modules");
            maya::exec::ModuleCheckOptions wopt;
            wopt.dir = path_u8(wrap_outer);
            const auto rw = maya::exec::run_installed_module_check(wopt);
            require(!rw.ok && rw.modules.empty(),
                    "R6/R4-P0-01: default exact-root check rejects nested <root>/modules wrapper");
            require(!startup_ok(wrap_outer),
                    "R6/R4-P0-01: startup open_production_registry rejects nested <root>/modules wrapper");

            // Unexpected outer sibling beside nested modules/
            write_bytes(wrap_outer / "unexpected_outer.txt", "junk");
            const auto rw_sib = maya::exec::run_installed_module_check(wopt);
            require(!rw_sib.ok && rw_sib.modules.empty(),
                    "R6/R4-P0-01: unexpected outer sibling beside nested modules/ fails closed");

            // Double nesting (<root>/modules/modules)
            const fs::path dbl_outer = td.path / "r4p001_double_nest";
            copy_stage(dbl_outer / "modules" / "modules");
            maya::exec::ModuleCheckOptions dopt;
            dopt.dir = path_u8(dbl_outer / "modules");
            const auto rd = maya::exec::run_installed_module_check(dopt);
            require(!rd.ok && rd.modules.empty(),
                    "R6/R4-P0-01: double-nested modules/modules/ rejected by exact-root check");
            require(!startup_ok(dbl_outer / "modules"),
                    "R6/R4-P0-01: double-nested modules/modules/ rejected by startup open_production_registry");

            // Missing catalogue AND missing stamp fail BOTH check & startup
            const fs::path nocat = td.path / "r4p001_nocat";
            copy_stage(nocat);
            fs::remove(nocat / "production-catalogue.json", ec);
            maya::exec::ModuleCheckOptions ncopt;
            ncopt.dir = path_u8(nocat);
            require(!maya::exec::run_installed_module_check(ncopt).ok && !startup_ok(nocat),
                    "R6/R4-P0-01: missing catalogue fails both check and startup");

            const fs::path nostamp = td.path / "r4p001_nostamp";
            copy_stage(nostamp);
            write_bytes(nostamp / "hy4" / "manifest.json", R"({"schema":1,"id":"hy4","module_abi":{"major":1,"minor":0}})");
            maya::exec::ModuleCheckOptions nsopt;
            nsopt.dir = path_u8(nostamp);
            require(!maya::exec::run_installed_module_check(nsopt).ok && !startup_ok(nostamp),
                    "R6/R4-P0-01: missing build stamp fails both check and startup");

#if !defined(_WIN32) && defined(Q4_CORE_CLI_BIN)
            // CLI verification on ALL stage failures (wrapper, unexpected outer sibling, double nesting,
            // missing catalogue, missing build stamp, unpinned direct child) PLUS trailing-separator positives!
            const auto r_cli_wrap   = run_cli_capture(td, "r4p001_cli_wrap",
                                                      "--module-check \"" + path_u8(wrap_outer) + "\" --json");
            const auto r_cli_dbl    = run_cli_capture(td, "r4p001_cli_dbl",
                                                      "--module-check \"" + path_u8(dbl_outer / "modules") + "\" --json");
            const auto r_cli_nocat  = run_cli_capture(td, "r4p001_cli_nocat",
                                                      "--module-check \"" + path_u8(nocat) + "\" --json");
            const auto r_cli_nostmp = run_cli_capture(td, "r4p001_cli_nostamp",
                                                      "--module-check \"" + path_u8(nostamp) + "\" --json");
            const auto r_cli_unp    = run_cli_capture(td, "r4p001_cli_unpin",
                                                      "--module-check \"" + path_u8(stage / "ik2") + "\" --json");
            const auto r_cli_pin    = run_cli_capture(td, "r4p001_cli_pin",
                                                      "--module-check \"" + path_u8(stage / "ik2") +
                                                          "\" --expected-module ik2 --json");
            const auto r_cli_pin_sl = run_cli_capture(td, "r4p001_cli_pin_slash",
                                                      "--module-check \"" + path_u8(stage / "ik2") +
                                                          "/\" --expected-module ik2 --json");
            const auto r_cli_full   = run_cli_capture(td, "r4p001_cli_full",
                                                      "--module-check \"" + path_u8(stage) + "\" --json");
            const auto r_cli_full_sl = run_cli_capture(td, "r4p001_cli_full_slash",
                                                       "--module-check \"" + path_u8(stage) + "/\" --json");
            require(r_cli_wrap.exit_code == 1 && r_cli_dbl.exit_code == 1 && r_cli_nocat.exit_code == 1 &&
                    r_cli_nostmp.exit_code == 1 && r_cli_unp.exit_code == 1 &&
                    r_cli_pin.exit_code == 0 && r_cli_pin_sl.exit_code == 0 &&
                    r_cli_full.exit_code == 0 && r_cli_full_sl.exit_code == 0,
                    "R7/R4-P0-01/R6-P2-01/P2-02 CLI: rejects wrapper+sibling/double-nest/missing-catalogue/missing-stamp/unpinned-direct, accepts pinned-direct & exact full stage with/without trailing '/'");
#endif
        }
        mark_control_ran("R4-P0-01-exact-root");
    }
#endif

    // -------------------------------------------------------------------------
    // 2. R5-P0-01 + R5-P0-02 + R5-P1-01 + R5-P1-02: CPU model KV ring state safety,
    //    checked row-width overflow/Hadamard>4096, causal multi-token parity across wrap
    //    & spill budgets, and HY4 unavailable-token marker on external embeddings!
    // -------------------------------------------------------------------------
    {
        // R5-P0-02: Checked wide arithmetic for KV row width (exact 4096, >4096, mult-16/32 overflow, large product)
        require(maya::e2e::kv_ring_aligned_row_width(32u, 128u, MAYA_KV_FP4_HADAMARD) == 4096u,
                "R6/R5-P0-02: exact Hadamard limit 32*128=4096 succeeds");
        auto throws_width = [](uint32_t kh, uint32_t hd, maya_kv_format fmt) -> bool {
            try {
                (void)maya::e2e::kv_ring_aligned_row_width(kh, hd, fmt);
                return false;
            } catch (...) {
                return true;
            }
        };
        require(throws_width(64u, 128u, MAYA_KV_FP4_HADAMARD),
                "R6/R5-P0-02: Hadamard >4096 (64*128=8192) rejected");
        require(throws_width(65536u, 65536u, MAYA_KV_F16),
                "R6/R5-P0-02: 32-bit product overflow (65536*65536) rejected");
        require(throws_width(1u, 0xFFFFFFF8u, MAYA_KV_FP4),
                "R6/R5-P0-02: mult-16 rounding overflow near UINT32_MAX rejected");
        require(throws_width(1u, 0xFFFFFFF0u, MAYA_KV_Q8),
                "R6/R5-P0-02: mult-32 rounding overflow near UINT32_MAX rejected");
        require(throws_width(0u, 128u, MAYA_KV_F16),
                "R6/R5-P0-02: zero KV row width rejected");
        mark_control_ran("R5-P0-02-checked-kv-width");

        // Helper to instantiate a real production cpu_model (hy4 / ds4 / ik2)
        static const auto reg = maya::loader::builtin_registry({});
        struct ProdCpuModel {
            std::unique_ptr<maya::loader::gguf_source> src;
            maya::loader::Module mod;
            std::unique_ptr<maya::loader::model_files_storage> files;
            std::shared_ptr<maya_arch> inst;
            std::unique_ptr<maya::loader::role_binder> binder;
            std::unique_ptr<maya::e2e::cpu_model> cm;
        };
        auto open_prod_cpu = [&](const std::string & mpath) -> ProdCpuModel {
            auto src = maya::loader::gguf_source::open(mpath);
            maya_file_view view{};
            view.struct_size = sizeof view;
            view.format = "gguf";
            view.architecture = src->architecture().c_str();
            auto mod = reg.select(view);
            auto files = maya::loader::make_model_files(*src);
            auto inst = maya::loader::create(mod, nullptr, &files->files);
            auto geom = maya::loader::read_geometry(*src);
            auto binder = std::make_unique<maya::loader::role_binder>(*src, files->files.n_layer);
            require(binder->bind(mod, inst.get(), geom) == 0, "R6 cpu_model bind failed: " + binder->error());
            auto cm = std::make_unique<maya::e2e::cpu_model>(mod, inst.get(), *src, *binder, files->files.n_layer, geom);
            return ProdCpuModel{std::move(src), std::move(mod), std::move(files), std::move(inst),
                                std::move(binder), std::move(cm)};
        };

        const fs::path p_hy4 = td.path / "r6_prod_hy4.gguf";
        maya_test_prod::write_compact_prod_model_gguf(path_u8(p_hy4), "hy4", 32u);
        const fs::path p_ds4 = td.path / "r6_prod_ds4.gguf";
        maya_test_prod::write_compact_prod_model_gguf(path_u8(p_ds4), "ds4", 32u);

        // R5-P0-01: Every incompatible ring + restore/save/load/partial-keep/prefix/lane/batch op fails closed
        // BEFORE mutation (position & subsequent logits identical to untouched run!), AND kv_resident_bytes() > 0!
        {
            auto pm_ref = open_prod_cpu(path_u8(p_hy4));
            auto pm_tst = open_prod_cpu(path_u8(p_hy4));
            pm_ref.cm->enable_kv_ring(/*ring_cells=*/8u, /*spill_enabled=*/true, /*spill_limit_bytes=*/0u, MAYA_KV_F32);
            pm_tst.cm->enable_kv_ring(/*ring_cells=*/8u, /*spill_enabled=*/true, /*spill_limit_bytes=*/0u, MAYA_KV_F32);
            const uint32_t t0[3] = {1u, 2u, 3u};
            const auto l_ref0 = pm_ref.cm->forward(t0, 3u);
            const auto l_tst0 = pm_tst.cm->forward(t0, 3u);
            require(l_ref0 == l_tst0 && pm_tst.cm->kv_resident_bytes() > 0u,
                    "R6/R5-P0-01: kv_resident_bytes() accounts for opt-in KV ring resident bytes");

            auto expect_throw = [](const std::function<void()> & fn) -> bool {
                try { fn(); return false; } catch (...) { return true; }
            };
            std::vector<uint8_t> buf;
            const std::vector<uint32_t> pfx_toks = {1u, 2u};
            const std::vector<maya::exec::BatchDecodeItem> batch_in = {
                maya::exec::BatchDecodeItem{0u, 4u, true, false, true},
            };
            const std::vector<maya::exec::BatchMtpVerifyItem> mtp_in = {
                maya::exec::BatchMtpVerifyItem{0u, {4u, 5u}, true, false, true, true},
            };
            require(expect_throw([&] { pm_tst.cm->save_state(buf); }), "R6/R5-P0-01: ring rejects save_state");
            require(expect_throw([&] { pm_tst.cm->load_state(buf.data(), buf.size()); }), "R6/R5-P0-01: ring rejects load_state");
            require(expect_throw([&] { pm_tst.cm->save_fixed_state(buf); }), "R6/R5-P0-01: ring rejects save_fixed_state");
            require(expect_throw([&] { pm_tst.cm->restore_fixed_state(buf.data(), buf.size()); }), "R6/R5-P0-01: ring rejects restore_fixed_state");
            require(expect_throw([&] { pm_tst.cm->forward_all(t0, 2u, true, nullptr, nullptr); }), "R6/R5-P0-01: ring rejects forward_all(verify_window=true)");
            require(expect_throw([&] { pm_tst.cm->window_keep(1u); }), "R6/R5-P0-01: ring rejects window_keep");
            require(expect_throw([&] { pm_tst.cm->set_prefix_sharing(true, 16u); }), "R6/R5-P0-01: ring rejects set_prefix_sharing(true)");
            require(expect_throw([&] { (void)pm_tst.cm->attach_shared_prefix(pfx_toks.data(), 2u); }), "R6/R5-P0-01: ring rejects attach_shared_prefix");
            require(expect_throw([&] { pm_tst.cm->select_slot(1u); }), "R6/R5-P0-01: ring rejects select_slot(1)");
            require(expect_throw([&] { pm_tst.cm->free_slot(1u); }), "R6/R5-P0-01: ring rejects multi-slot free_slot(1)");
            require(expect_throw([&] { pm_tst.cm->copy_slot(0u, 1u); }), "R6/R5-P0-01: ring rejects copy_slot");
            require(expect_throw([&] { (void)pm_tst.cm->decode_batch(batch_in); }), "R6/R5-P0-01: ring rejects decode_batch");
            require(expect_throw([&] { (void)pm_tst.cm->verify_batch_mtp(mtp_in, true); }), "R6/R5-P0-01: ring rejects verify_batch_mtp");
            require(expect_throw([&] { pm_tst.cm->enable_kv_ring(4u, true, 0u, MAYA_KV_F32); }), "R6/R5-P0-01: ring rejects re-enable after forward");

            // State MUST remain completely unchanged after all 14 rejected operations!
            const uint32_t t_next = 4u;
            const auto l_ref1 = pm_ref.cm->forward(&t_next, 1u);
            const auto l_tst1 = pm_tst.cm->forward(&t_next, 1u);
            require(pm_tst.cm->position() == pm_ref.cm->position() && l_tst1 == l_ref1,
                    "R6/R5-P0-01: every rejected ring combination leaves position and subsequent logits bit-exact unchanged");
            mark_control_ran("R5-P0-01-ring-fail-closed");
        }

        // R5-P1-01: Single-token vs multi-token causal parity across wrap:
        //   (a) No spill (exact capacity), (b) 1-row spill budget, (c) unlimited spill,
        //   (d) Rejected over-capacity plan leaves state completely unchanged!
        {
            const uint32_t seq6[6] = {1u, 3u, 5u, 7u, 9u, 11u};
            auto probe_ds4 = open_prod_cpu(path_u8(p_ds4));
            uint32_t ds4_kv_lora = 0u;
            require((probe_ds4.src->get_u32(probe_ds4.src->prefix() + ".attention.kv_lora_rank", ds4_kv_lora) ||
                     probe_ds4.src->get_u32(probe_ds4.src->prefix() + ".attention.key_length", ds4_kv_lora)) &&
                        ds4_kv_lora > 0u,
                    "R6/R5-P1-01 setup: read ds4 kv_lora_rank");
            const uint32_t ds4_aligned = maya::e2e::kv_ring_aligned_row_width(1u, ds4_kv_lora, MAYA_KV_F32);
            const uint64_t one_row_spill_bytes = static_cast<uint64_t>(ds4_aligned) * sizeof(float) * 2u;

            auto run_1tok = [&](uint64_t n_cells, bool spill_on, uint64_t spill_limit_bytes) {
                auto pm = open_prod_cpu(path_u8(p_ds4));
                pm.cm->enable_kv_ring(n_cells, spill_on, spill_limit_bytes, MAYA_KV_F32);
                std::vector<float> last;
                for (uint32_t i = 0; i < 6u; ++i) last = pm.cm->forward(&seq6[i], 1u);
                return last;
            };
            auto run_chunk = [&](uint64_t n_cells, bool spill_on, uint64_t spill_limit_bytes) {
                auto pm = open_prod_cpu(path_u8(p_ds4));
                pm.cm->enable_kv_ring(n_cells, spill_on, spill_limit_bytes, MAYA_KV_F32);
                return pm.cm->forward(seq6, 6u);
            };
            // (a) No spill: 6 cells, spill_on=false -> 6-token chunk == 1-token x 6 bit-exact!
            require(run_1tok(6u, false, 0u) == run_chunk(6u, false, 0u),
                    "R6/R5-P1-01: single-token vs multi-token parity with no spill (exact capacity)");
            // (b) 1-row spill budget: 5 cells + 1 spill row = 6 retained -> wraps 1 row to spill, bit-exact!
            require(run_1tok(5u, true, one_row_spill_bytes) == run_chunk(5u, true, one_row_spill_bytes),
                    "R6/R5-P1-01: single-token vs multi-token parity across wrap with 1-row spill budget");
            // (c) Unlimited spill: 2 cells + spill_on=true + limit=0 (unlimited) -> wraps repeatedly, bit-exact!
            require(run_1tok(2u, true, 0u) == run_chunk(2u, true, 0u),
                    "R6/R5-P1-01: single-token vs multi-token parity across wrap with unlimited spill");
            // (d) Over-capacity rejection (2 cells, 1-row spill = 3 max retained; 4th+5th tokens rejected upfront!)
            {
                auto pm = open_prod_cpu(path_u8(p_ds4));
                pm.cm->enable_kv_ring(2u, true, one_row_spill_bytes, MAYA_KV_F32);
                const auto ok2 = pm.cm->forward(seq6, 2u);
                const uint32_t pos_before = pm.cm->position();
                bool rejected = false;
                try { (void)pm.cm->forward(seq6 + 2, 3u); } catch (...) { rejected = true; }
                require(rejected && pm.cm->position() == pos_before,
                        "R6/R5-P1-01: over-capacity multi-token request rejected up front with unchanged position");
                // Remaining capacity (1 more token -> total 3 == 2+1) STILL succeeds cleanly!
                const auto ok3 = pm.cm->forward(seq6 + 2, 1u);
                auto pm_clean = open_prod_cpu(path_u8(p_ds4));
                pm_clean.cm->enable_kv_ring(2u, true, one_row_spill_bytes, MAYA_KV_F32);
                (void)pm_clean.cm->forward(seq6, 2u);
                const auto ref3 = pm_clean.cm->forward(seq6 + 2, 1u);
                require(!ok2.empty() && ok3 == ref3,
                        "R6/R5-P1-01: state remains intact and usable after rejected over-capacity request");
            }
            // (e) R5-P1-01 + P2-02: Public forward_all(tokens, count, false, &lo, &ao) preflights full capacity AND
            //     token validity BEFORE clearing caller outputs or advancing state, compares FULL output sentinels,
            //     repeats continuation check on invalid-token instance, AND forces a mid-loop failure AFTER the first
            //     successful iteration of forward_all to prove dirty-ring latching + untouched sentinels + reset recovery!
            {
                auto pm = open_prod_cpu(path_u8(p_ds4));
                pm.cm->enable_kv_ring(2u, true, one_row_spill_bytes, MAYA_KV_F32);
                (void)pm.cm->forward(seq6, 2u);  // pos == 2, max retained == 3
                const std::vector<float> exp_lo = {-99.0f, 42.0f};
                const std::vector<int32_t> exp_ao = {777, -13};
                std::vector<float> sentinel_lo = exp_lo;
                std::vector<int32_t> sentinel_ao = exp_ao;
                bool cap_threw = false;
                try { pm.cm->forward_all(seq6 + 2, 2u, false, &sentinel_lo, &sentinel_ao); }
                catch (...) { cap_threw = true; }
                require(cap_threw && pm.cm->position() == 2u &&
                        sentinel_lo == exp_lo && sentinel_ao == exp_ao,
                        "R8/R5-P1-01/P2-02: forward_all(..., false, ...) rejects over-capacity up front leaving full output sentinels untouched");

                // Invalid second token rejected up front without committing token 1 or mutating full output sentinels!
                const uint32_t bad_pair[2] = {seq6[2], 999999u};
                auto pm_bad = open_prod_cpu(path_u8(p_ds4));
                pm_bad.cm->enable_kv_ring(6u, false, 0u, MAYA_KV_F32);
                (void)pm_bad.cm->forward(seq6, 1u);
                const std::vector<float> exp_lo2 = {13.5f, -7.25f};
                const std::vector<int32_t> exp_ao2 = {555, 888};
                std::vector<float> lo2 = exp_lo2;
                std::vector<int32_t> ao2 = exp_ao2;
                bool tok_threw = false;
                try { pm_bad.cm->forward_all(bad_pair, 2u, false, &lo2, &ao2); }
                catch (...) { tok_threw = true; }
                require(tok_threw && pm_bad.cm->position() == 1u &&
                        lo2 == exp_lo2 && ao2 == exp_ao2,
                        "R8/R5-P1-01/P2-02: forward_all(..., false, ...) rejects invalid second token up front leaving full output sentinels untouched");

                // Valid continuation on BOTH the capacity instance AND the invalid-token instance matches fresh references!
                const auto cont_ok = pm.cm->forward(seq6 + 2, 1u);
                auto pm_ref = open_prod_cpu(path_u8(p_ds4));
                pm_ref.cm->enable_kv_ring(2u, true, one_row_spill_bytes, MAYA_KV_F32);
                (void)pm_ref.cm->forward(seq6, 2u);
                require(cont_ok == pm_ref.cm->forward(seq6 + 2, 1u),
                        "R7/R5-P1-01: valid continuation after rejected capacity forward_all matches fresh reference bit-for-bit");

                const auto cont_bad_ok = pm_bad.cm->forward(seq6 + 1, 1u);
                auto pm_bad_ref = open_prod_cpu(path_u8(p_ds4));
                pm_bad_ref.cm->enable_kv_ring(6u, false, 0u, MAYA_KV_F32);
                (void)pm_bad_ref.cm->forward(seq6, 1u);
                require(cont_bad_ok == pm_bad_ref.cm->forward(seq6 + 1, 1u),
                        "R8/P2-02: valid continuation on invalid-token instance after rejected forward_all matches fresh reference bit-for-bit");

                // P2-02: Deterministic mid-loop failure AFTER the first successful iteration of forward_all!
                // Token 1 succeeds on iteration 0; token 7 has NaN embedding row -> throws non-finite logits on iteration 1!
                const fs::path p_ds4_nan = td.path / "r8_prod_ds4_nan_tok7.gguf";
                write_ds4_custom_gguf(p_ds4_nan, /*sliding_window=*/16u, /*with_engram=*/false, /*nan_embed_tok=*/7u);
                auto pm_mid = open_prod_cpu(path_u8(p_ds4_nan));
                pm_mid.cm->enable_kv_ring(8u, false, 0u, MAYA_KV_F32);
                const uint32_t mid_pair[2] = {1u, 7u};
                const std::vector<float> exp_lo3 = {3.25f, -6.5f};
                const std::vector<int32_t> exp_ao3 = {111, 222};
                std::vector<float> lo3 = exp_lo3;
                std::vector<int32_t> ao3 = exp_ao3;
                std::string mid_err;
                bool mid_threw = false;
                try {
                    pm_mid.cm->forward_all(mid_pair, 2u, false, &lo3, &ao3);
                } catch (const std::exception & ex) {
                    mid_threw = true;
                    mid_err = ex.what();
                }
                // Confirm iteration 0 really ran (position advanced past 0 before iteration 1 threw) OR ring latched dirty,
                // full caller outputs remain untouched, both enable_kv_ring and retry forward throw while dirty, and
                // reset() restores exact clean parity with a fresh model!
                bool mid_reconf_threw = false, mid_retry_threw = false;
                try { pm_mid.cm->enable_kv_ring(8u, false, 0u, MAYA_KV_F32); } catch (...) { mid_reconf_threw = true; }
                try { (void)pm_mid.cm->forward(&mid_pair[0], 1u); } catch (...) { mid_retry_threw = true; }
                require(mid_threw && mid_err.find("non-finite") != std::string::npos &&
                        pm_mid.cm->position() == 1u &&
                        lo3 == exp_lo3 && ao3 == exp_ao3 &&
                        mid_reconf_threw && mid_retry_threw,
                        "R8/P2-02: mid-loop forward_all failure after iteration 0 throws non-finite, preserves full sentinels, and latches dirty ring: " + mid_err);
                pm_mid.cm->reset();
                const auto mid_after_reset = pm_mid.cm->forward(&mid_pair[0], 1u);
                auto pm_mid_fresh = open_prod_cpu(path_u8(p_ds4_nan));
                pm_mid_fresh.cm->enable_kv_ring(8u, false, 0u, MAYA_KV_F32);
                require(mid_after_reset == pm_mid_fresh.cm->forward(&mid_pair[0], 1u),
                        "R8/P2-02: reset() after mid-loop forward_all failure restores bit-exact parity with fresh model");
                mark_control_ran("P2-02-midloop-forward-all");
            }
            // (f) R5-P1-01 R7 + P2-02: Real WRAPPING no-spill control across a smaller valid sliding window (W=4, 4 cells, 6 tokens)!
            {
                const fs::path p_ds4_swa4 = td.path / "r7_prod_ds4_swa4.gguf";
                write_ds4_custom_gguf(p_ds4_swa4, /*sliding_window=*/4u, /*with_engram=*/false);
                auto pm_1 = open_prod_cpu(path_u8(p_ds4_swa4));
                auto pm_c = open_prod_cpu(path_u8(p_ds4_swa4));
                pm_1.cm->enable_kv_ring(4u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                pm_c.cm->enable_kv_ring(4u, /*spill_enabled=*/false, 0u, MAYA_KV_F32);
                std::vector<float> lg1;
                for (uint32_t i = 0; i < 6u; ++i) lg1 = pm_1.cm->forward(&seq6[i], 1u);
                const auto lgc = pm_c.cm->forward(seq6, 6u);
                const auto st1 = pm_1.cm->kv_stats();
                const auto stc = pm_c.cm->kv_stats();
                require(lg1 == lgc && st1.evictions > 0u && stc.evictions > 0u &&
                        st1.spill_writes == 0u && stc.spill_writes == 0u,
                        "R7/R5-P1-01: real wrapping no-spill control (W=4, 4 cells, 6 tokens) evicts without spilling and matches 1-tok vs chunk bit-for-bit");
            }
            mark_control_ran("R5-P1-01-ring-causal-wrap");
        }

        // R6-P0-01: Reconfiguring a dirty KV ring MUST be rejected even at zero position (`reset()` is the sole
        //           operation clearing kv_ring_dirty_). Test cancelled first token A AND cancelled first embedding
        //           on separate HY4-Engram and DS4-Engram instances!
        {
            const fs::path p_hy4_eg = td.path / "r7_hy4_engram.gguf";
            const fs::path p_ds4_eg = td.path / "r7_ds4_engram.gguf";
            write_hy4_engram_gguf(p_hy4_eg);
            write_ds4_custom_gguf(p_ds4_eg, /*sliding_window=*/16u, /*with_engram=*/true);

            const uint32_t tokA = 3u, tokB = 5u;
            std::vector<float> embA(64u, 0.15f);
            for (size_t i = 0; i < embA.size(); ++i) embA[i] = 0.08f * static_cast<float>((i % 5u) + 1u);

            auto check_r6_p0_01_family = [&](const std::string & fam, const fs::path & mpath) {
                // Fresh baseline for token B (with ring enabled)
                auto pm_fresh = open_prod_cpu(path_u8(mpath));
                pm_fresh.cm->enable_kv_ring(8u, true, 0u, MAYA_KV_F32);
                const auto fresh_B = pm_fresh.cm->forward(&tokB, 1u);

                // (1) Cancelled first token A on instance 1
                {
                    auto pm = open_prod_cpu(path_u8(mpath));
                    pm.cm->enable_kv_ring(8u, true, 0u, MAYA_KV_F32);
                    std::atomic<bool> cancel{true};
                    pm.cm->set_cancel_flag(&cancel);
                    bool first_cancelled = false;
                    try { (void)pm.cm->forward(&tokA, 1u); } catch (...) { first_cancelled = true; }
                    require(first_cancelled && pm.cm->position() == 0u,
                            "R7/R6-P0-01 (" + fam + "): first token A cancelled at position 0");
                    cancel.store(false);

                    bool reconf_threw = false;
                    try { pm.cm->enable_kv_ring(8u, true, 0u, MAYA_KV_F32); } catch (...) { reconf_threw = true; }
                    require(reconf_threw,
                            "R7/R6-P0-01 (" + fam + "): enable_kv_ring rejected while dirty even at position 0 (cancelled token)");
                    bool retry_threw = false;
                    try { (void)pm.cm->forward(&tokB, 1u); } catch (...) { retry_threw = true; }
                    require(retry_threw,
                            "R7/R6-P0-01 (" + fam + "): retry forward(B) rejected while dirty before reset()");

                    pm.cm->reset();
                    const auto after_reset_B = pm.cm->forward(&tokB, 1u);
                    require(after_reset_B == fresh_B,
                            "R7/R6-P0-01 (" + fam + "): after reset(), forward(B) matches fresh untouched model bit-for-bit (cancelled token)");
                }
                // (2) Cancelled first embedding on separate instance 2
                {
                    auto pm = open_prod_cpu(path_u8(mpath));
                    pm.cm->enable_kv_ring(8u, true, 0u, MAYA_KV_F32);
                    std::atomic<bool> cancel{true};
                    pm.cm->set_cancel_flag(&cancel);
                    bool first_cancelled = false;
                    try { (void)pm.cm->forward_embd(embA.data(), 1u); } catch (...) { first_cancelled = true; }
                    require(first_cancelled && pm.cm->position() == 0u,
                            "R7/R6-P0-01 (" + fam + "): first embedding cancelled at position 0");
                    cancel.store(false);

                    bool reconf_threw = false;
                    try { pm.cm->enable_kv_ring(8u, true, 0u, MAYA_KV_F32); } catch (...) { reconf_threw = true; }
                    require(reconf_threw,
                            "R7/R6-P0-01 (" + fam + "): enable_kv_ring rejected while dirty even at position 0 (cancelled embedding)");
                    bool retry_threw = false;
                    try { (void)pm.cm->forward(&tokB, 1u); } catch (...) { retry_threw = true; }
                    require(retry_threw,
                            "R7/R6-P0-01 (" + fam + "): retry forward(B) rejected while dirty before reset() (cancelled embedding)");

                    pm.cm->reset();
                    const auto after_reset_B = pm.cm->forward(&tokB, 1u);
                    require(after_reset_B == fresh_B,
                            "R7/R6-P0-01 (" + fam + "): after reset(), forward(B) matches fresh untouched model bit-for-bit (cancelled embedding)");
                }
            };
            check_r6_p0_01_family("hy4", p_hy4_eg);
            check_r6_p0_01_family("ds4", p_ds4_eg);
            mark_control_ran("R6-P0-01-dirty-ring-reconfig");
        }
    }

    // -------------------------------------------------------------------------
    // 3. N-P1-01: Later-part PLE table, >8 MiB metadata before tensor dir,
    //    foreign explicit ordinal, weak sole generic PLE, exact-name non-MTP sibling!
    // -------------------------------------------------------------------------
    {
        // (a) Later-part PLE table: part 2 already contains per_layer_token_embd.weight
        //     -> backbone_needs_ple=false -> MUST NOT auto-pair extraneous sibling ple-<stem>.gguf!
        {
            const fs::path d = td.path / "np101_later_part_ple";
            MiniGguf p1, p2, ext_ple;
            p1.add_str("general.architecture", "qwen4moe");
            p1.add_u16("split.no", 0);
            p1.add_u16("split.count", 2);
            p1.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            p1.add_f32("token_embd.weight", {16, 4});
            p2.add_str("general.architecture", "qwen4moe");
            p2.add_u16("split.no", 1);
            p2.add_u16("split.count", 2);
            p2.add_f32("per_layer_token_embd.weight", {16, 8});
            ext_ple.add_str("general.architecture", "qwen4moe");
            ext_ple.add_f32("per_layer_token_embd.weight", {16, 8});
            p1.write(d / "model-q4-00001-of-00002.gguf");
            p2.write(d / "model-q4-00002-of-00002.gguf");
            ext_ple.write(d / "ple-model-q4.gguf");
            const auto v = q4::check::verify_local_model_files(path_u8(d / "model-q4-00001-of-00002.gguf"), {}, "", "", "");
            bool paired_ple = false;
            for (const auto & m : v.members) if (m.role == "ple") paired_ple = true;
            require(v.ok && v.members.size() == 2u && !paired_ple,
                    "R6/N-P1-01: later-part PLE table suppresses extraneous sibling PLE auto-pairing");
        }
        // (b) Long metadata (> 8 MiB string in part 1 before tensor directory): full streaming scan
        //     succeeds without 8 MiB truncation and sees embedded per_layer_token_embd.weight!
        {
            const fs::path d = td.path / "np101_long_meta_9m";
            MiniGguf lm, sib_ple;
            lm.add_str("general.architecture", "qwen4moe");
            lm.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            lm.add_str("tokenizer.big_padding", std::string(9u * 1024u * 1024u, 'A'));
            lm.add_f32("token_embd.weight", {16, 4});
            lm.add_f32("per_layer_token_embd.weight", {16, 8});
            sib_ple.add_str("general.architecture", "qwen4moe");
            sib_ple.add_f32("per_layer_token_embd.weight", {16, 8});
            lm.write(d / "longmeta-q4.gguf");
            sib_ple.write(d / "ple-longmeta-q4.gguf");
            const auto v = q4::check::verify_local_model_files(path_u8(d / "longmeta-q4.gguf"), {}, "", "", "");
            bool paired_ple = false;
            for (const auto & m : v.members) if (m.role == "ple") paired_ple = true;
            require(v.ok && !paired_ple,
                    "R6/N-P1-01: >8 MiB metadata scanned completely without truncation; embedded PLE detected");
            fs::remove_all(d, ec);
        }
        // (c) Foreign explicit ordinal (modelA-00001-of-00002 + explicit foreignB-00002-of-00002) REJECTED!
        {
            const fs::path d = td.path / "np101_foreign_explicit";
            MiniGguf a1, b2;
            a1.add_str("general.architecture", "qwen4moe");
            a1.add_u16("split.no", 0);
            a1.add_u16("split.count", 2);
            a1.add_f32("token_embd.weight", {16, 4});
            b2.add_str("general.architecture", "qwen4moe");
            b2.add_u16("split.no", 1);
            b2.add_u16("split.count", 2);
            b2.add_f32("output_norm.weight", {16});
            a1.write(d / "modelA-Q4_K-00001-of-00002.gguf");
            b2.write(d / "foreignB-Q4_K-00002-of-00002.gguf");
            const auto v = q4::check::verify_local_model_files(
                path_u8(d / "modelA-Q4_K-00001-of-00002.gguf"),
                {path_u8(d / "foreignB-Q4_K-00002-of-00002.gguf")}, "", "", "");
            require(!v.ok && v.error.find("package identity") != std::string::npos,
                    "R6/N-P1-01: foreign explicit ordinal rejected by package identity check: " + v.error);
        }
        // (d) Exact-name non-MTP sibling mtp-<stem>.gguf MUST NOT auto-pair when backbone does not need MTP
        //     OR when sibling lacks actual MTP tensors!
        {
            const fs::path d = td.path / "np101_exact_non_mtp";
            MiniGguf main_g, fake_mtp;
            main_g.add_str("general.architecture", "qwen4moe");
            main_g.add_f32("token_embd.weight", {16, 4});
            fake_mtp.add_str("general.architecture", "qwen4moe");
            fake_mtp.add_f32("unrelated.weight", {16, 4});
            main_g.write(d / "standalone-q4.gguf");
            fake_mtp.write(d / "mtp-standalone-q4.gguf");
            const auto v = q4::check::verify_local_model_files(path_u8(d / "standalone-q4.gguf"), {}, "", "", "");
            bool paired_mtp = false;
            for (const auto & m : v.members) if (m.role == "mtp") paired_mtp = true;
            require(v.ok && !paired_mtp,
                    "R6/N-P1-01: exact-name non-MTP sibling mtp-<stem>.gguf is NOT auto-paired");
        }
        // (e) N-P1-01 R7: Reversed split input (B-00002-of-00002 primary + A-00001-of-00002 extra) REJECTED!
        {
            const fs::path d = td.path / "np101_reversed_split";
            MiniGguf a1, b2;
            a1.add_str("general.architecture", "qwen4moe");
            a1.add_u16("split.no", 0);
            a1.add_u16("split.count", 2);
            a1.add_f32("token_embd.weight", {16, 4});
            b2.add_str("general.architecture", "qwen4moe");
            b2.add_u16("split.no", 1);
            b2.add_u16("split.count", 2);
            b2.add_f32("output_norm.weight", {16});
            a1.write(d / "A-00001-of-00002.gguf");
            b2.write(d / "B-00002-of-00002.gguf");
            const auto v = q4::check::verify_local_model_files(
                path_u8(d / "B-00002-of-00002.gguf"),
                {path_u8(d / "A-00001-of-00002.gguf")}, "", "", "");
            require(!v.ok,
                    "R7/N-P1-01: reversed split primary B-00002-of-00002 + extra A-00001-of-00002 rejected: " + v.error);
        }
        // (f) N-P1-01 R7: Unnumbered extra model part beside numbered split primary REJECTED!
        {
            const fs::path d = td.path / "np101_unnumbered_extra";
            MiniGguf a1, extra;
            a1.add_str("general.architecture", "qwen4moe");
            a1.add_u16("split.no", 0);
            a1.add_u16("split.count", 2);
            a1.add_f32("token_embd.weight", {16, 4});
            extra.add_str("general.architecture", "qwen4moe");
            extra.add_f32("output_norm.weight", {16});
            a1.write(d / "Alpha-00001-of-00002.gguf");
            extra.write(d / "Alpha-extra.gguf");
            const auto v = q4::check::verify_local_model_files(
                path_u8(d / "Alpha-00001-of-00002.gguf"),
                {path_u8(d / "Alpha-extra.gguf")}, "", "", "");
            require(!v.ok,
                    "R7/N-P1-01: unnumbered extra model file beside numbered split primary rejected: " + v.error);
        }
        // (g) N-P1-01 R7: Weak 3-character prefix generic PLE (no-ple-Alpha-Q4.gguf + sole ple-Alp.gguf
        //     with matching shape but NO hash metadata) MUST NOT auto-pair!
        {
            const fs::path d = td.path / "np101_prefix_ple";
            MiniGguf bb, ple;
            bb.add_str("general.architecture", "qwen4moe");
            bb.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            bb.add_f32("token_embd.weight", {16, 4});
            ple.add_str("general.architecture", "qwen4moe");
            ple.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            ple.add_f32("per_layer_token_embd.weight", {16, 8});
            bb.write(d / "no-ple-Alpha-Q4.gguf");
            ple.write(d / "ple-Alp.gguf");
            const auto v = q4::check::verify_local_model_files(path_u8(d / "no-ple-Alpha-Q4.gguf"), {}, "", "", "");
            bool paired_ple = false;
            for (const auto & m : v.members) if (m.role == "ple") paired_ple = true;
            require(v.ok && !paired_ple,
                    "R7/N-P1-01: weak 3-char prefix ple-Alp.gguf MUST NOT auto-pair with no-ple-Alpha-Q4.gguf");
        }
        // (h) N-P1-01 R7: Declared MTP need + same-arch malformed `mtp.dummy` tensor (or unrelated sibling
        //     in MTP/) MUST NOT auto-pair!
        {
            const fs::path d = td.path / "np101_declared_malformed_mtp";
            MiniGguf bb, fake1, fake2;
            bb.add_str("general.architecture", "qwen4exp");
            bb.add_u32("qwen4exp.block_count", 2);
            bb.add_u32("qwen4exp.embedding_length", 64);
            bb.add_u32("qwen4exp.nextn_predict_layers", 1);
            bb.add_f32("token_embd.weight", {64, 16});
            fake1.add_str("general.architecture", "qwen4exp");
            fake1.add_u32("qwen4exp.block_count", 2);
            fake1.add_u32("qwen4exp.embedding_length", 64);
            fake1.add_u32("qwen4exp.nextn_predict_layers", 1);
            fake1.add_f32("mtp.dummy", {64, 64});  // arbitrary mtp.* prefix, NOT a valid MTP layout!
            fake2.add_str("general.architecture", "qwen4exp");
            fake2.add_u32("qwen4exp.block_count", 2);
            fake2.add_u32("qwen4exp.embedding_length", 64);
            fake2.add_u32("qwen4exp.nextn_predict_layers", 1);
            fake2.add_f32("blk.1.nextn.eh_proj.weight", {128, 64});
            bb.write(d / "Q4" / "TargetModel-Q4.gguf");
            fake1.write(d / "Q4" / "mtp-TargetModel-Q4.gguf");
            fake2.write(d / "MTP" / "OtherUnrelated-Q8.gguf");
            const auto v = q4::check::verify_local_model_files(path_u8(d / "Q4" / "TargetModel-Q4.gguf"), {}, "", "", "");
            bool paired_mtp = false;
            for (const auto & m : v.members) if (m.role == "mtp") paired_mtp = true;
            require(v.ok && !paired_mtp,
                    "R7/N-P1-01: declared MTP need rejects arbitrary mtp.dummy tensor and unrelated MTP/ sibling");
        }
        // (i) N-P1-01 R8: Split-role projection mismatch (`blk.2.nextn.eh_proj.weight` + `blk.1.nextn.enorm.weight`
        //     on block_count=2, nextn_predict_layers=1 -> trunk=1), wrong projection dimensions ({64,64} vs {128,64}),
        //     norm-only backbone NOT suppressing valid sibling MTP discovery, and two distinct unnumbered local parts!
        {
            const fs::path d1 = td.path / "np101_split_role_proj";
            MiniGguf bb, split_cand, bad_dim_cand;
            bb.add_str("general.architecture", "qwen4exp");
            bb.add_u32("qwen4exp.block_count", 2);
            bb.add_u32("qwen4exp.embedding_length", 64);
            bb.add_u32("qwen4exp.nextn_predict_layers", 1);
            bb.add_f32("token_embd.weight", {64, 16});

            // Split-role candidate: projection at blk.2 (wrong block!) + norm at blk.1 (trunk block!).
            split_cand.add_str("general.architecture", "qwen4exp");
            split_cand.add_u32("qwen4exp.block_count", 2);
            split_cand.add_u32("qwen4exp.embedding_length", 64);
            split_cand.add_u32("qwen4exp.nextn_predict_layers", 1);
            split_cand.add_f32("blk.2.nextn.eh_proj.weight", {128, 64});
            split_cand.add_f32("blk.1.nextn.enorm.weight", {64});
            bb.write(d1 / "SplitTest-Q4.gguf");
            split_cand.write(d1 / "mtp-SplitTest-Q4.gguf");
            const auto v_split = q4::check::verify_local_model_files(path_u8(d1 / "SplitTest-Q4.gguf"), {}, "", "", "");
            bool paired_split = false;
            for (const auto & m : v_split.members) if (m.role == "mtp") paired_split = true;
            require(v_split.ok && !paired_split,
                    "R8/N-P1-01: split-role candidate (eh_proj at blk.2 + enorm at blk.1) REJECTED for trunk=1");

            // Wrong projection dimensions at trunk block blk.1 ({64, 64} instead of {128, 64}).
            const fs::path d2 = td.path / "np101_wrong_proj_dims";
            bad_dim_cand.add_str("general.architecture", "qwen4exp");
            bad_dim_cand.add_u32("qwen4exp.block_count", 2);
            bad_dim_cand.add_u32("qwen4exp.embedding_length", 64);
            bad_dim_cand.add_u32("qwen4exp.nextn_predict_layers", 1);
            bad_dim_cand.add_f32("blk.1.nextn.eh_proj.weight", {64, 64});
            bb.write(d2 / "DimTest-Q4.gguf");
            bad_dim_cand.write(d2 / "mtp-DimTest-Q4.gguf");
            const auto v_dim = q4::check::verify_local_model_files(path_u8(d2 / "DimTest-Q4.gguf"), {}, "", "", "");
            bool paired_dim = false;
            for (const auto & m : v_dim.members) if (m.role == "mtp") paired_dim = true;
            require(v_dim.ok && !paired_dim,
                    "R8/N-P1-01: candidate with wrong eh_proj dims {64,64} at trunk=1 REJECTED");

            // Embedded norm alone (`blk.1.nextn.enorm.weight` without `eh_proj`) MUST NOT suppress valid sibling MTP!
            const fs::path d3 = td.path / "np101_norm_only_no_suppress";
            MiniGguf bb_norm, good_mtp;
            bb_norm.add_str("general.architecture", "qwen4exp");
            bb_norm.add_u32("qwen4exp.block_count", 2);
            bb_norm.add_u32("qwen4exp.embedding_length", 64);
            bb_norm.add_u32("qwen4exp.nextn_predict_layers", 1);
            bb_norm.add_f32("token_embd.weight", {64, 16});
            bb_norm.add_f32("blk.1.nextn.enorm.weight", {64});
            good_mtp.add_str("general.architecture", "qwen4exp");
            good_mtp.add_u32("qwen4exp.block_count", 2);
            good_mtp.add_u32("qwen4exp.embedding_length", 64);
            good_mtp.add_u32("qwen4exp.nextn_predict_layers", 1);
            good_mtp.add_f32("blk.1.nextn.eh_proj.weight", {128, 64});
            bb_norm.write(d3 / "NormOnly-Q4.gguf");
            good_mtp.write(d3 / "mtp-NormOnly-Q4.gguf");
            const auto v_norm = q4::check::verify_local_model_files(path_u8(d3 / "NormOnly-Q4.gguf"), {}, "", "", "");
            bool paired_good = false;
            for (const auto & m : v_norm.members) if (m.role == "mtp") paired_good = true;
            require(v_norm.ok && paired_good,
                    "R8/N-P1-01: embedded norm alone does NOT suppress valid sibling mtp-<stem>.gguf auto-pairing");

            // Two distinct unnumbered local model files MUST be rejected even with matching split metadata,
            // while a genuine single unnumbered file remains valid!
            const fs::path d4 = td.path / "np101_two_unnumbered_parts";
            MiniGguf u1, u2;
            u1.add_str("general.architecture", "qwen4moe");
            u1.add_str("general.name", "PkgA");
            u1.add_u16("split.no", 0);
            u1.add_u16("split.count", 2);
            u1.add_u32("split.tensors.count", 2);
            u1.add_f32("token_embd.weight", {16, 4});
            u2.add_str("general.architecture", "qwen4moe");
            u2.add_str("general.name", "PkgA");
            u2.add_u16("split.no", 1);
            u2.add_u16("split.count", 2);
            u2.add_u32("split.tensors.count", 2);
            u2.add_f32("output_norm.weight", {16});
            u1.write(d4 / "alpha.gguf");
            u2.write(d4 / "beta.gguf");
            const auto v_two_unnum = q4::check::verify_local_model_files(
                path_u8(d4 / "alpha.gguf"), {path_u8(d4 / "beta.gguf")}, "", "", "");
            require(!v_two_unnum.ok,
                    "R8/N-P1-01: two distinct unnumbered local parts (alpha.gguf + beta.gguf) rejected: " + v_two_unnum.error);

            const fs::path d5 = td.path / "np101_single_unnumbered_ok";
            MiniGguf solo;
            solo.add_str("general.architecture", "qwen4moe");
            solo.add_f32("token_embd.weight", {16, 4});
            solo.write(d5 / "solo.gguf");
            const auto v_solo = q4::check::verify_local_model_files(path_u8(d5 / "solo.gguf"), {}, "", "", "");
            require(v_solo.ok && v_solo.members.size() == 1u,
                    "R8/N-P1-01: genuine single unnumbered model file remains valid: " + v_solo.error);

            // N-P1-01 R9: Reject zero-padded tensor index spelling (`blk.01.nextn.eh_proj.weight`) on BOTH
            // sibling candidates AND backbones (must not suppress valid canonical sibling `blk.1.nextn.eh_proj.weight`),
            // and require known embedding width for positive 2D dimension validation!
            {
                // (1) Padded-index sibling rejected; canonical sibling in MTP/ still picked!
                const fs::path d6 = td.path / "np101_padded_idx_sibling";
                MiniGguf padded_cand;
                padded_cand.add_str("general.architecture", "qwen4exp");
                padded_cand.add_u32("qwen4exp.block_count", 2);
                padded_cand.add_u32("qwen4exp.embedding_length", 64);
                padded_cand.add_u32("qwen4exp.nextn_predict_layers", 1);
                padded_cand.add_f32("blk.01.nextn.eh_proj.weight", {128, 64});
                bb.write(d6 / "Q4" / "PadSib-Q4.gguf");
                padded_cand.write(d6 / "Q4" / "mtp-PadSib-Q4.gguf");
                good_mtp.write(d6 / "MTP" / "mtp-PadSib-Q4.gguf");
                const auto v_padsib = q4::check::verify_local_model_files(path_u8(d6 / "Q4" / "PadSib-Q4.gguf"), {}, "", "", "");
                std::string paired_rel;
                for (const auto & m : v_padsib.members) if (m.role == "mtp") paired_rel = m.rel_path;
                require(v_padsib.ok && paired_rel == "MTP/mtp-PadSib-Q4.gguf",
                        "R9/N-P1-01: zero-padded blk.01.nextn.eh_proj.weight sibling rejected while valid canonical sibling paired: " + paired_rel);

                // (2) Padded-index tensor on backbone does NOT suppress valid canonical sibling!
                const fs::path d7 = td.path / "np101_padded_idx_backbone";
                MiniGguf bb_pad;
                bb_pad.add_str("general.architecture", "qwen4exp");
                bb_pad.add_u32("qwen4exp.block_count", 2);
                bb_pad.add_u32("qwen4exp.embedding_length", 64);
                bb_pad.add_u32("qwen4exp.nextn_predict_layers", 1);
                bb_pad.add_f32("token_embd.weight", {64, 16});
                bb_pad.add_f32("blk.01.nextn.eh_proj.weight", {128, 64});
                bb_pad.write(d7 / "PadBb-Q4.gguf");
                good_mtp.write(d7 / "mtp-PadBb-Q4.gguf");
                const auto v_padbb = q4::check::verify_local_model_files(path_u8(d7 / "PadBb-Q4.gguf"), {}, "", "", "");
                bool paired_padbb = false;
                for (const auto & m : v_padbb.members) if (m.role == "mtp") paired_padbb = true;
                require(v_padbb.ok && paired_padbb,
                        "R9/N-P1-01: zero-padded blk.01.nextn.eh_proj.weight on backbone does NOT suppress valid canonical sibling");

                // (3) Absent embedding width on BOTH backbone and candidate rejected (no arbitrary 2D dims accepted!),
                //     while valid sibling WITH explicit embedding width still pairs cleanly!
                const fs::path d8 = td.path / "np101_absent_width";
                MiniGguf bb_nowidth, cand_nowidth;
                bb_nowidth.add_str("general.architecture", "qwen4exp");
                bb_nowidth.add_u32("qwen4exp.block_count", 2);
                bb_nowidth.add_u32("qwen4exp.nextn_predict_layers", 1);
                bb_nowidth.add_f32("token_embd.weight", {64, 16});
                cand_nowidth.add_str("general.architecture", "qwen4exp");
                cand_nowidth.add_u32("qwen4exp.block_count", 2);
                cand_nowidth.add_u32("qwen4exp.nextn_predict_layers", 1);
                cand_nowidth.add_f32("blk.1.nextn.eh_proj.weight", {7, 5});  // arbitrary 2D dims with unknown width!
                bb_nowidth.write(d8 / "Q4" / "NoWidth-Q4.gguf");
                cand_nowidth.write(d8 / "Q4" / "mtp-NoWidth-Q4.gguf");
                good_mtp.write(d8 / "MTP" / "mtp-NoWidth-Q4.gguf");
                const auto v_nowidth = q4::check::verify_local_model_files(path_u8(d8 / "Q4" / "NoWidth-Q4.gguf"), {}, "", "", "");
                std::string paired_nw;
                for (const auto & m : v_nowidth.members) if (m.role == "mtp") paired_nw = m.rel_path;
                require(v_nowidth.ok && paired_nw == "MTP/mtp-NoWidth-Q4.gguf",
                        "R9/N-P1-01: absent embedding width rejects arbitrary 2D projection while valid-width sibling pairs: " + paired_nw);
            }
        }
        mark_control_ran("N-P1-01-shards-companions");
    }

    // -------------------------------------------------------------------------
    // 4. P1-01 + P1-08 + P2-02:
    //    - Full WORKING canonical Qwen4 model loads positively via BOTH load_verified AND
    //      load_from_opened with canonical id "qwen4moe", then changing ONLY bound model_id to
    //      "QWEN4MOE" / "qwen4" fails BOTH loaders AND inspect with the SPECIFIC ID error!
    //    - DSpark XS2 ACTUALLY replaces/edits pathname on disk between load_verified and read_f32!
    //    - Same-ID swap checks actual rename result (Windows sharing-denial safe, P1-08)!
    //    - Saved-state & projector identity keys derive from ordered verified members/roles/digests
    //      (immune to post-open pathname replacement, sensitive to shard/MTP additions)!
    // -------------------------------------------------------------------------
    {
        // (a) Full working canonical Qwen4 model positive control + alternate-ID specific error rejection!
        {
            const fs::path qdir = td.path / "p101_alt_id_full";
            const fs::path qpath = qdir / "qwen4_working.gguf";
            write_working_qwen4_gguf(qpath, /*with_mtp=*/false);

            // Positive control: canonical bound model_id == "qwen4moe" succeeds on BOTH load_verified and load_from_opened!
            {
                const auto v_ok = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(qpath), {}, "", "", "", "qwen4moe", "rev1"));
                require(v_ok->ok, "R7/P1-01 setup: verify working canonical qwen4moe model");
                const auto ir_ok = maya::exec::inspect_verified_model(v_ok);
                q4::load_options lopt;
                lopt.require_production_qwen4 = true;
                auto m_ver = q4::model::load_verified(v_ok, lopt);
                auto gf = q4::gguf_model_file::open_verified(v_ok);
                auto m_open = q4::model::load_from_opened(std::move(gf), nullptr, "", lopt);
                require(ir_ok.module.matched && ir_ok.module.id == "qwen4moe" && m_ver && m_open,
                        "R7/P1-01/P2-02: working canonical Qwen4 model loads via inspect, load_verified, AND load_from_opened");
            }
            // Negative controls: change ONLY bound model_id to "QWEN4MOE" / "qwen4" -> require SPECIFIC bound-ID error!
            for (const char * bad_id : {"QWEN4MOE", "qwen4"}) {
                const auto v = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(qpath), {}, "", "", "", bad_id, "rev1"));
                require(v->ok, "R7/P1-01 setup: verify working Qwen4 file with alternate bound id");
                const auto ir = maya::exec::inspect_verified_model(v);
                q4::load_options lopt;
                lopt.require_production_qwen4 = true;
                std::string ver_err, open_err;
                try {
                    (void)q4::model::load_verified(v, lopt);
                } catch (const std::exception & ex) {
                    ver_err = ex.what();
                }
                try {
                    auto gf = q4::gguf_model_file::open_verified(v);
                    (void)q4::model::load_from_opened(std::move(gf), nullptr, "", lopt);
                } catch (const std::exception & ex) {
                    open_err = ex.what();
                }
                require(!ir.module.matched &&
                        ir.module.error.find("does not match canonical model id") != std::string::npos &&
                        ver_err.find("does not match canonical model id") != std::string::npos &&
                        open_err.find("does not match canonical model id") != std::string::npos,
                        std::string("R8/P1-01/P2-02: alternate-ID '") + bad_id +
                            "' rejected with specific canonical-ID error by inspect (" + ir.module.error +
                            "), load_verified (" + ver_err + "), AND load_from_opened (" + open_err + ")");
            }
        }
        // (b) Non-GGUF DSpark XS2 (.json + .bin) pinned via H3 handles: ACTUALLY replace dspark-xs2.bin on disk
        //     between load_verified() and read_f32() (or verify sharing denial on Windows) and verify original bytes!
        {
            const fs::path dd = td.path / "p101_dspark_xs2";
            MiniGguf bg;
            bg.add_str("general.architecture", "deepseek41");
            bg.add_f32("token_embd.weight", {16, 4});
            bg.write(dd / "ds4.gguf");
            std::string bin_data(16u, '\0');
            const float fvals[4] = {1.25f, -2.5f, 3.75f, 4.0f};
            std::memcpy(bin_data.data(), fvals, 16u);
            write_bytes(dd / "dspark-xs2.bin", bin_data);
            write_bytes(dd / "dspark-xs2.json",
                        R"({"config":{"dspark_block_size":6,"dspark_num_layers":2},"tensors":[["dspark.fc.weight","F32",0,16,[4]]]})");
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(dd / "ds4.gguf"), {}, "", "", "", "", "local",
                                                    path_u8(dd / "dspark-xs2.json")));
            require(v->ok && v->members.size() == 3u,
                    "R6/P1-01: DSpark XS2 pins BOTH .json (drafter) and .bin (drafter_aux): " + v->error);
            auto ldr = maya::draft::DSparkXs2Loader::load_verified(v);
            const auto sum = maya::draft::probe_external_drafter_verified(v, nullptr);
            require(ldr && sum.kind == maya::draft::ExternalDrafterKind::DSparkXs2 &&
                    sum.n_layers == 2u && sum.max_draft_tokens == 5u && sum.n_tensors == 1u,
                    "R6/P1-01: DSparkXs2Loader::load_verified + probe_external_drafter_verified work through pinned handles");

            // ACTUALLY replace dspark-xs2.bin on disk BEFORE read_f32()!
            std::string poison_bin(16u, '\0');
            const float pvals[4] = {-999.0f, -888.0f, -777.0f, -666.0f};
            std::memcpy(poison_bin.data(), pvals, 16u);
            write_bytes(dd / "dspark-xs2.bin.new", poison_bin);
            std::error_code swap_ec;
            fs::rename(dd / "dspark-xs2.bin.new", dd / "dspark-xs2.bin", swap_ec);
#if !defined(_WIN32)
            require(!swap_ec, "R7/P1-01/P2-02: POSIX atomic replacement of dspark-xs2.bin pathname succeeds");
#else
            require(!swap_ec || swap_ec == std::errc::permission_denied ||
                        swap_ec.value() == ERROR_SHARING_VIOLATION || swap_ec.value() == ERROR_ACCESS_DENIED,
                    "R8/P2-02: Windows dspark-xs2.bin replacement either succeeds or fails with exact sharing/access denial: " +
                        swap_ec.message());
#endif
            std::vector<float> got_w;
            const auto * ent = ldr->find("dspark.fc.weight");
            require(ent != nullptr, "R6/P1-01: find dspark.fc.weight tensor entry");
            ldr->read_f32(*ent, got_w);
            require(got_w.size() == 4u && got_w[0] == 1.25f && got_w[1] == -2.5f &&
                    got_w[2] == 3.75f && got_w[3] == 4.0f,
                    "R7/P1-01/P2-02: DSparkXs2Loader::read_f32 reads exact original verified bytes from pinned handle even after disk pathname replacement");
        }
        // (c) Same-ID replacement between binding and factory creation + saved-state identity key!
        {
            const fs::path rd = td.path / "p101_same_id_swap";
            fs::create_directories(rd, ec);
            const fs::path m1 = rd / "hy4_model.gguf";
            const fs::path m2 = rd / "hy4_replacement.gguf";
            maya_test_prod::write_compact_prod_model_gguf(path_u8(m1), "hy4", 32u);
            maya_test_prod::write_compact_prod_model_gguf(path_u8(m2), "hy4", 48u); // SAME module id "hy4", different bytes!
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(m1), {}, "", "", ""));
            require(v->ok, "R6/P1-01 setup: verify initial hy4 model");
            uint64_t bytes_before = 0u;
            const std::string key_before = maya::exec::compute_verified_saved_state_identity(*v, false, &bytes_before);

            std::error_code ren_ec;
            fs::rename(m2, m1, ren_ec); // atomic same-ID replacement between bind & factory!
            std::string verr;
            const bool reval_ok = q4::check::revalidate_verified_shard_set(*v, verr, true);
#if !defined(_WIN32)
            require(!ren_ec && !reval_ok,
                    "R7/P1-01/P1-08: POSIX same-ID atomic replacement succeeds and is caught by revalidation");
#else
            // P1-08: Windows read-only sharing denies renaming an open pinned handle -> original proof stays valid!
            if (ren_ec) {
                require(reval_ok, "R7/P1-01/P1-08: Windows denied replacement preserves original valid proof");
            } else {
                require(!reval_ok, "R7/P1-01/P1-08: replacement when allowed is caught by revalidation");
            }
#endif
            // P1-01 R7: Saved-state identity derived from verified proof stays IDENTICAL to opened bytes even after
            // pathname replacement on disk, AND changes when a companion (e.g. MTP) or shard is added!
            uint64_t bytes_after = 0u;
            const std::string key_after = maya::exec::compute_verified_saved_state_identity(*v, false, &bytes_after);
            require(!key_before.empty() && key_before == key_after && bytes_before == bytes_after && bytes_before > 0u,
                    "R7/P1-01: saved-state identity depends strictly on verified proof members/digests, never disk pathname resampling");

            // Adding an MTP companion or second shard changes saved-state identity; projector identity tracks mmproj!
            const fs::path kp_dir = td.path / "p101_saved_state_companions";
            MiniGguf k_main, k_mtp, k_mm;
            k_main.add_str("general.architecture", "qwen4exp");
            k_main.add_f32("token_embd.weight", {16, 4});
            k_mtp.add_str("general.architecture", "qwen4exp");
            k_mtp.add_f32("blk.1.nextn.eh_proj.weight", {32, 16});
            k_mm.add_str("general.architecture", "clip");
            k_mm.add_f32("v.patch_embd.weight", {8, 8});
            k_main.write(kp_dir / "m.gguf");
            k_mtp.write(kp_dir / "mtp.gguf");
            k_mm.write(kp_dir / "mm.gguf");
            const auto v_base = q4::check::verify_local_model_files(path_u8(kp_dir / "m.gguf"), {}, "", "", "");
            const auto v_with_mtp = q4::check::verify_local_model_files(
                path_u8(kp_dir / "m.gguf"), {}, "", path_u8(kp_dir / "mtp.gguf"), path_u8(kp_dir / "mm.gguf"));
            require(v_base.ok && v_with_mtp.ok, "R7/P1-01 setup: verify base and companion sets");
            const std::string id_no_mtp = maya::exec::compute_verified_saved_state_identity(v_base, false);
            const std::string id_with_mtp = maya::exec::compute_verified_saved_state_identity(v_with_mtp, true);
            const std::string id_mtp_off = maya::exec::compute_verified_saved_state_identity(v_with_mtp, false);
            const std::string proj_none = maya::exec::compute_verified_projector_identity(v_base);
            const std::string proj_some = maya::exec::compute_verified_projector_identity(v_with_mtp);
            require(id_no_mtp == id_mtp_off && id_no_mtp != id_with_mtp &&
                    proj_none == "none" && !proj_some.empty() && proj_some != "none",
                    "R7/P1-01: saved-state identity includes MTP when active and projector identity binds verified mmproj digest");

            // P1-01 R8: Two otherwise identical EXL3 bundles differing ONLY in a consumed config.json field
            // (`rope_theta`: 10000 vs 500000) MUST produce DISTINCT saved-state identity keys & model digests!
            {
                const fs::path cfg_a = td.path / "p101_exl3_cfg_a";
                const fs::path cfg_b = td.path / "p101_exl3_cfg_b";
                write_mini_ds4_exl3_dir(cfg_a, 7u, false);
                write_mini_ds4_exl3_dir(cfg_b, 7u, false);
                std::string cfg_txt = read_all_bytes(cfg_b / "config.json");
                const size_t rt_pos = cfg_txt.find("\"rope_theta\": 10000");
                require(rt_pos != std::string::npos, "R8/P1-01 setup: locate rope_theta in EXL3 config.json");
                cfg_txt.replace(rt_pos, std::string("\"rope_theta\": 10000").size(), "\"rope_theta\": 500000");
                write_bytes(cfg_b / "config.json", cfg_txt);

                const auto va = q4::check::verify_local_container_files(path_u8(cfg_a), "", "", "", "");
                const auto vb = q4::check::verify_local_container_files(path_u8(cfg_b), "", "", "", "");
                require(va.ok && vb.ok, "R8/P1-01 setup: verify both EXL3 config variants");
                uint64_t ba = 0u, bb = 0u;
                const std::string key_a = maya::exec::compute_verified_saved_state_identity(va, false, &ba);
                const std::string key_b = maya::exec::compute_verified_saved_state_identity(vb, false, &bb);
                const std::string dig_a = maya::exec::compute_verified_set_model_digest(va);
                const std::string dig_b = maya::exec::compute_verified_set_model_digest(vb);
                require(key_a.size() == 64u && key_b.size() == 64u && key_a != key_b &&
                        dig_a.size() == 64u && dig_b.size() == 64u && dig_a != dig_b &&
                        ba > 0u && bb > 0u,
                        "R8/P1-01: changing ONLY rope_theta in config.json produces distinct saved-state identity and model digest");
            }
            // P2-02 R8+R9: Loadable 2-part split GGUF INCLUDING `split.tensors.count` (opened via
            // `gguf_model_file::open_verified` to prove genuine loadability!) changes saved-state identity
            // and model digest when ONLY shard 2 changes!
            {
                const fs::path sp_a = td.path / "p202_split_state_a";
                const fs::path sp_b = td.path / "p202_split_state_b";
                MiniGguf s1, s2a, s2b;
                s1.add_str("general.architecture", "qwen4moe");
                s1.add_u16("split.no", 0); s1.add_u16("split.count", 2); s1.add_u32("split.tensors.count", 2);
                s1.add_f32("token_embd.weight", {16, 4});
                s2a.add_str("general.architecture", "qwen4moe");
                s2a.add_u16("split.no", 1); s2a.add_u16("split.count", 2); s2a.add_u32("split.tensors.count", 2);
                s2a.add_f32("output_norm.weight", {16});
                s2b.add_str("general.architecture", "qwen4moe");
                s2b.add_str("general.version", "shard2-modified");
                s2b.add_u16("split.no", 1); s2b.add_u16("split.count", 2); s2b.add_u32("split.tensors.count", 2);
                s2b.add_f32("output_norm.weight", {16});
                s1.write(sp_a / "m-00001-of-00002.gguf"); s2a.write(sp_a / "m-00002-of-00002.gguf");
                s1.write(sp_b / "m-00001-of-00002.gguf"); s2b.write(sp_b / "m-00002-of-00002.gguf");
                const auto vsa = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(sp_a / "m-00001-of-00002.gguf"), {}, "", "", ""));
                const auto vsb = std::make_shared<q4::check::verified_shard_set>(
                    q4::check::verify_local_model_files(path_u8(sp_b / "m-00001-of-00002.gguf"), {}, "", "", ""));
                auto gfa = vsa->ok ? q4::gguf_model_file::open_verified(vsa) : nullptr;
                auto gfb = vsb->ok ? q4::gguf_model_file::open_verified(vsb) : nullptr;
                require(vsa->ok && vsb->ok && gfa && gfb &&
                        gfa->n_parts() == 2 && gfb->n_parts() == 2 &&
                        gfa->tensor("token_embd.weight") != nullptr && gfa->tensor("output_norm.weight") != nullptr &&
                        gfb->tensor("token_embd.weight") != nullptr && gfb->tensor("output_norm.weight") != nullptr &&
                        maya::exec::compute_verified_saved_state_identity(*vsa, false) !=
                            maya::exec::compute_verified_saved_state_identity(*vsb, false) &&
                        maya::exec::compute_verified_set_model_digest(*vsa) !=
                            maya::exec::compute_verified_set_model_digest(*vsb),
                        "R9/P2-02: loadable 2-part split GGUF (with split.tensors.count) loads via open_verified and changes saved-state identity when ONLY shard 2 changes");
            }
            // P2-02 R9: Exercise the actual caller revalidation guard (`open_revalidated_module_backend`,
            // used by `q4_main.cpp:2980-2991`) with real same-ID file swaps BEFORE and DURING open!
            {
                const fs::path lf_dir = td.path / "p202_live_factory_hy4";
                fs::create_directories(lf_dir, ec);
                const fs::path lf_m1 = lf_dir / "hy4_live.gguf";
                const fs::path lf_m2 = lf_dir / "hy4_swap_same_id.gguf";
                maya_test_prod::write_compact_prod_model_gguf(path_u8(lf_m1), "hy4", 32u);
                maya_test_prod::write_compact_prod_model_gguf(path_u8(lf_m2), "hy4", 48u);
                const auto v_live = q4::check::verify_local_model_files(path_u8(lf_m1), {}, "", "", "");
                require(v_live.ok, "R9/P2-02 setup: verify initial hy4_live.gguf");
                maya::exec::module_backend_options mopt;
                mopt.model_path = path_u8(lf_m1);
                mopt.backend_name = "cpu";
                mopt.n_ctx = 64;
                mopt.n_seq_max = 1;
                auto live_be = maya::exec::open_revalidated_module_backend(v_live, mopt);
                require(live_be && live_be->info().n_vocab == 32u && live_be->info().name == "cpu",
                        "R9/P2-02: open_revalidated_module_backend succeeds on unmodified bound hy4");
                live_be.reset();

                // (1) Same-ID swap DURING backend open (between make_module_backend and post-open check):
                std::error_code swap_dur_ec;
                std::string dur_err;
                bool dur_threw = false;
                try {
                    (void)maya::exec::open_revalidated_module_backend(v_live, mopt, nullptr, [&]() {
                        fs::rename(lf_m2, lf_m1, swap_dur_ec);
                    });
                } catch (const std::exception & ex) {
                    dur_threw = true;
                    dur_err = ex.what();
                }
#if !defined(_WIN32)
                require(!swap_dur_ec && dur_threw &&
                        dur_err.find("verified model/companion changed on disk during backend open") != std::string::npos,
                        "R9/P2-02: same-ID swap DURING backend open refused with exact caller error: " + dur_err);
                // (2) Same-ID swap already present BEFORE backend open:
                std::string pre_err;
                bool pre_threw = false;
                try {
                    (void)maya::exec::open_revalidated_module_backend(v_live, mopt);
                } catch (const std::exception & ex) {
                    pre_threw = true;
                    pre_err = ex.what();
                }
                require(pre_threw &&
                        pre_err.find("verified model/companion changed on disk before backend open") != std::string::npos,
                        "R9/P2-02: same-ID swap BEFORE backend open refused with exact caller error: " + pre_err);
#else
                if (swap_dur_ec) {
                    require(!dur_threw, "R9/P2-02: Windows sharing denial during open keeps bound proof valid");
                } else {
                    require(dur_threw &&
                            dur_err.find("verified model/companion changed on disk during backend open") != std::string::npos,
                            "R9/P2-02: same-ID swap during open caught with exact caller refusal: " + dur_err);
                }
#endif
            }
        }
        // (d) Failed magic read (invalid/closed handle on verified member) treated as explicit error!
        {
            const fs::path md = td.path / "p101_bad_magic";
            MiniGguf bg;
            bg.add_str("general.architecture", "hy_v4_flash");
            bg.add_f32("token_embd.weight", {16, 4});
            bg.write(md / "m.gguf");
            write_bytes(md / "draft_handle.bin", "NOTGGUF_DATA_12345");
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(md / "m.gguf"), {}, "", "", "", "", "local",
                                                    path_u8(md / "draft_handle.bin")));
            require(v->ok, "R6/P1-01 setup: verify drafter handle");
            auto v_broken = std::make_shared<q4::check::verified_shard_set>(*v);
            for (auto & m : v_broken->members) {
                if (m.role == "drafter") m.handle.reset();
            }
            bool magic_threw = false;
            try {
                (void)q4::gguf_model_file::open_verified_bundle(v_broken, false, false, true);
            } catch (const std::exception & ex) {
                magic_threw = std::string(ex.what()).find("failed reading drafter magic") != std::string::npos;
            }
            require(magic_threw, "R6/P1-01: failed magic read throws explicit error in open_verified_bundle");
        }
        mark_control_ran("P1-01-canonical-dspark-swap");
    }

    // -------------------------------------------------------------------------
    // 5. P1-02: Deletion after selection, omitted required shared files, and
    //    explicitly optional alternative rederived at verify AND rebind!
    // -------------------------------------------------------------------------
    {
        const fs::path rdir = td.path / "p102_manifest_release";
        const std::string p_bytes = "PRIMARY_MODEL_BYTES_P102";
        const std::string s_bytes = "REQUIRED_SHARED_TOK_P102";
        const std::string o_bytes = "OPTIONAL_ALT_MTP_P102";
        write_bytes(rdir / "Q4" / "model.gguf", p_bytes);
        write_bytes(rdir / "shared" / "tokenizer.json", s_bytes);
        write_bytes(rdir / "Q4" / "mtp.gguf", o_bytes);
        const std::string p_sha = q4::check::sha256_hex(p_bytes.data(), p_bytes.size());
        const std::string s_sha = q4::check::sha256_hex(s_bytes.data(), s_bytes.size());
        const std::string o_sha = q4::check::sha256_hex(o_bytes.data(), o_bytes.size());

        const std::string base_manifest = q4::check::builtin_manifest();
        const size_t kf_pos = base_manifest.find("\"known_files\"");
        require(kf_pos != std::string::npos, "R6/P1-02: locate known_files in builtin manifest");
        const std::string p102_manifest = base_manifest.substr(0, kf_pos) +
            "\"known_files\":{\"repo\":\"test/p102\",\"revision\":\"rev-1\",\"model_id\":\"hy4\",\"files\":["
            "{\"path\":\"Q4/model.gguf\",\"sha256\":\"" + p_sha + "\",\"size\":" + std::to_string(p_bytes.size()) +
            ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"Q4\"},"
            "{\"path\":\"shared/tokenizer.json\",\"sha256\":\"" + s_sha + "\",\"size\":" + std::to_string(s_bytes.size()) +
            ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"shared\":true},"
            "{\"path\":\"Q4/mtp.gguf\",\"sha256\":\"" + o_sha + "\",\"size\":" + std::to_string(o_bytes.size()) +
            ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"mtp\",\"release_choice_id\":\"Q4\",\"optional\":true}"
            "]}}";
        q4::check::shard_set_spec spec_full;
        std::string cerr;
        require(q4::check::build_release_choice_from_manifest(
                    path_u8(rdir), "rev-1", "Q4", spec_full, cerr, p102_manifest, "hy4", {"Q4/mtp.gguf"}),
                "R6/P1-02: build full release choice from manifest: " + cerr);
        const auto v_full = q4::check::verify_rooted_shard_set(spec_full);
        require(v_full.ok && v_full.is_approved_release(),
                "R6/P1-02: complete manifest-derived selection earns approved_release: " + v_full.error);

        // (a) P1-02 + P2-02: Omitting a REQUIRED shared file WITH reject_unexpected_files=true preserved
        //     AND the omitted file absent from disk MUST STILL lose approved_release!
        {
            const fs::path clean_miss = td.path / "p102_clean_missing_shared";
            write_bytes(clean_miss / "Q4" / "model.gguf", p_bytes);
            write_bytes(clean_miss / "Q4" / "mtp.gguf", o_bytes);
            auto spec_omit_shared = spec_full;
            spec_omit_shared.model_root = path_u8(clean_miss);
            spec_omit_shared.members.erase(
                std::remove_if(spec_omit_shared.members.begin(), spec_omit_shared.members.end(),
                               [](const auto & m) { return m.rel_path == "shared/tokenizer.json"; }),
                spec_omit_shared.members.end());
            require(spec_omit_shared.reject_unexpected_files, "R7/P1-02/P2-02: strict inventory stays enabled");
            const auto v_omit = q4::check::verify_rooted_shard_set(spec_omit_shared);
            require(!v_omit.is_approved_release(),
                    "R7/P1-02/P2-02: omitting required shared file (strict inventory kept, absent on disk) loses approved_release");
        }
        // (b) Explicitly optional alternative omitted (and absent from disk) STILL earns approved_release!
        {
            const fs::path rdir_opt = td.path / "p102_optional_absent";
            write_bytes(rdir_opt / "Q4" / "model.gguf", p_bytes);
            write_bytes(rdir_opt / "shared" / "tokenizer.json", s_bytes);
            q4::check::shard_set_spec spec_no_opt;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(rdir_opt), "rev-1", "Q4", spec_no_opt, cerr, p102_manifest, "hy4"),
                    "R6/P1-02: build choice without optional mtp: " + cerr);
            const auto v_opt = q4::check::verify_rooted_shard_set(spec_no_opt);
            require(v_opt.ok && v_opt.is_approved_release(),
                    "R6/P1-02: explicitly optional alternative omitted cleanly still earns approved_release: " + v_opt.error);
        }
        // (c) Deletion of required file after selection fails BOTH verify and moved-root rebind!
        {
            const fs::path moved = td.path / "p102_moved_missing";
            write_bytes(moved / "Q4" / "model.gguf", p_bytes);
            write_bytes(moved / "Q4" / "mtp.gguf", o_bytes);
            // shared/tokenizer.json deleted in moved root!
            const auto v_reb = q4::check::rebind_moved_shard_set(v_full, path_u8(moved));
            require(!v_reb.ok && !v_reb.is_approved_release(),
                    "R6/P1-02: deleted required file after selection fails moved-root rebind");
        }
        // (d) P1-02 R7: Directory-grouped manifest (NO per-file release_choice_id labels!) with
        //     `shared_choices`: applies IDENTICAL sharing & exact-path predicate across selection, verify, and rebind!
        {
            const std::string q8_bytes = "FOREIGN_Q8_COMPANION_P102";
            const std::string q8_sha   = q4::check::sha256_hex(q8_bytes.data(), q8_bytes.size());
            const std::string dir_manifest = base_manifest.substr(0, kf_pos) +
                "\"known_files\":{\"repo\":\"test/p102_dir\",\"revision\":\"rev-dir\",\"model_id\":\"hy4\",\"files\":["
                "{\"path\":\"Q4/model.gguf\",\"sha256\":\"" + p_sha + "\",\"size\":" + std::to_string(p_bytes.size()) +
                ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\"},"
                "{\"path\":\"shared/tokenizer.json\",\"sha256\":\"" + s_sha + "\",\"size\":" + std::to_string(s_bytes.size()) +
                ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"shared_choices\":[\"Q4\"]},"
                "{\"path\":\"shared/q8_only.json\",\"sha256\":\"" + q8_sha + "\",\"size\":" + std::to_string(q8_bytes.size()) +
                ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"shared_choices\":[\"Q8\"]}"
                "]}}";

            // (d1) Complete directory-grouped Q4 choice selects Q4/model.gguf + shared/tokenizer.json (NOT q8_only.json)!
            const fs::path d_ok = td.path / "p102_dirgrp_ok";
            write_bytes(d_ok / "Q4" / "model.gguf", p_bytes);
            write_bytes(d_ok / "shared" / "tokenizer.json", s_bytes);
            q4::check::shard_set_spec dg_spec;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(d_ok), "rev-dir", "Q4", dg_spec, cerr, dir_manifest, "hy4"),
                    "R7/P1-02: directory-grouped manifest builds Q4 with shared_choices=['Q4']: " + cerr);
            const auto dg_v = q4::check::verify_rooted_shard_set(dg_spec);
            require(dg_v.ok && dg_v.is_approved_release() && dg_v.members.size() == 2u,
                    "R7/P1-02: directory-grouped Q4 + applicable shared_choices earns approved_release: " + dg_v.error);

            // (d2) Missing applicable shared_choices file under strict inventory (clean dir with ONLY Q4/model.gguf)
            //      MUST NOT earn approved_release!
            const fs::path d_miss = td.path / "p102_dirgrp_missing_sc";
            write_bytes(d_miss / "Q4" / "model.gguf", p_bytes);
            auto dg_miss_spec = dg_spec;
            dg_miss_spec.model_root = path_u8(d_miss);
            dg_miss_spec.members.erase(
                std::remove_if(dg_miss_spec.members.begin(), dg_miss_spec.members.end(),
                               [](const auto & m) { return m.rel_path == "shared/tokenizer.json"; }),
                dg_miss_spec.members.end());
            const auto dg_v_miss = q4::check::verify_rooted_shard_set(dg_miss_spec);
            require(!dg_v_miss.is_approved_release(),
                    "R7/P1-02: directory-grouped manifest rejects missing applicable shared_choices file under strict inventory");

            // (d3) Foreign restricted companion (shared_choices=['Q8']) injected into Q4 choice MUST FAIL selection,
            //      verify, AND rebind!
            const fs::path d_for = td.path / "p102_dirgrp_foreign_sc";
            write_bytes(d_for / "Q4" / "model.gguf", p_bytes);
            write_bytes(d_for / "shared" / "tokenizer.json", s_bytes);
            write_bytes(d_for / "shared" / "q8_only.json", q8_bytes);
            q4::check::shard_set_spec dg_for_sel;
            std::string for_err;
            require(!q4::check::build_release_choice_from_manifest(
                        path_u8(d_for), "rev-dir", "Q4", dg_for_sel, for_err, dir_manifest, "hy4",
                        {"shared/q8_only.json"}),
                    "R7/P1-02: selection rejects foreign shared_choices=['Q8'] companion on Q4");
            auto dg_for_ver = dg_spec;
            dg_for_ver.model_root = path_u8(d_for);
            q4::check::shard_member_spec fm;
            fm.rel_path = "shared/q8_only.json";
            fm.role = "metadata";
            fm.expected_size = q8_bytes.size();
            fm.has_size = true;
            fm.approved_sha256 = {q8_sha};
            dg_for_ver.members.push_back(fm);
            const auto dg_v_for = q4::check::verify_rooted_shard_set(dg_for_ver);
            require(!dg_v_for.is_approved_release(),
                    "R7/P1-02: verification rejects foreign shared_choices=['Q8'] companion on Q4");
            const auto dg_reb_for = q4::check::rebind_moved_shard_set(dg_v, path_u8(d_for));
            require(!dg_reb_for.is_approved_release(),
                    "R7/P1-02: moved-root rebind rejects foreign shared_choices=['Q8'] extra file on disk");

            // (d4) Case-only path drift (`Q4/Model.gguf` vs manifest `Q4/model.gguf`) MUST NOT earn approved_release!
            const fs::path d_case = td.path / "p102_dirgrp_case_drift";
            write_bytes(d_case / "Q4" / "Model.gguf", p_bytes);
            write_bytes(d_case / "shared" / "tokenizer.json", s_bytes);
            auto dg_case_spec = dg_spec;
            dg_case_spec.model_root = path_u8(d_case);
            for (auto & m : dg_case_spec.members) {
                if (m.rel_path == "Q4/model.gguf") m.rel_path = "Q4/Model.gguf";
            }
            const auto dg_v_case = q4::check::verify_rooted_shard_set(dg_case_spec);
            require(!dg_v_case.is_approved_release(),
                    "R7/P1-02: case-only path drift (Q4/Model.gguf vs Q4/model.gguf) loses approved_release");
        }
        // (e) P1-02 R8: Uniform `shared_choices` precedence BEFORE `shared=true` AND BEFORE directory-prefix
        //     grouping across labelled builder, directory-grouped builder, verification, AND moved-root rebind!
        {
            const std::string a_bytes = "CHOICE_A_MODEL_P102_R8";
            const std::string b_bytes = "CHOICE_B_MODEL_P102_R8";
            const std::string x_bytes = "RESTRICTED_B_ONLY_EXTRA_P102_R8";
            const std::string a_sha = q4::check::sha256_hex(a_bytes.data(), a_bytes.size());
            const std::string b_sha = q4::check::sha256_hex(b_bytes.data(), b_bytes.size());
            const std::string x_sha = q4::check::sha256_hex(x_bytes.data(), x_bytes.size());

            // (e1) Contradictory flags: `shared=true` + `shared_choices=["B"]` in a labelled manifest!
            const std::string contra_manifest = base_manifest.substr(0, kf_pos) +
                "\"known_files\":{\"repo\":\"test/p102_contra\",\"revision\":\"rev-c\",\"model_id\":\"hy4\",\"files\":["
                "{\"path\":\"A/model.gguf\",\"sha256\":\"" + a_sha + "\",\"size\":" + std::to_string(a_bytes.size()) +
                ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"A\"},"
                "{\"path\":\"B/model.gguf\",\"sha256\":\"" + b_sha + "\",\"size\":" + std::to_string(b_bytes.size()) +
                ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"B\"},"
                "{\"path\":\"shared/only_b.json\",\"sha256\":\"" + x_sha + "\",\"size\":" + std::to_string(x_bytes.size()) +
                ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"shared\":true,\"shared_choices\":[\"B\"]}"
                "]}}";

            // Choice A clean root (NO shared/only_b.json): build, verify, AND rebind ALL approve!
            const fs::path ca_ok = td.path / "p102_contra_a_ok";
            const fs::path ca_mv = td.path / "p102_contra_a_mv";
            write_bytes(ca_ok / "A" / "model.gguf", a_bytes);
            write_bytes(ca_mv / "A" / "model.gguf", a_bytes);
            q4::check::shard_set_spec spec_ca;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(ca_ok), "rev-c", "A", spec_ca, cerr, contra_manifest, "hy4") &&
                    spec_ca.members.size() == 1u,
                    "R8/P1-02: labelled builder excludes shared=true+shared_choices=['B'] companion from choice A: " + cerr);
            const auto v_ca = q4::check::verify_rooted_shard_set(spec_ca);
            const auto r_ca = q4::check::rebind_moved_shard_set(v_ca, path_u8(ca_mv));
            require(v_ca.ok && v_ca.is_approved_release() && r_ca.ok && r_ca.is_approved_release(),
                    "R8/P1-02: choice A approves cleanly through build, verify, and rebind without B-only companion");

            // Choice A with shared/only_b.json injected: build, verify, AND rebind ALL reject!
            const fs::path ca_bad = td.path / "p102_contra_a_bad";
            write_bytes(ca_bad / "A" / "model.gguf", a_bytes);
            write_bytes(ca_bad / "shared" / "only_b.json", x_bytes);
            q4::check::shard_set_spec spec_ca_bad;
            std::string ca_err;
            require(!q4::check::build_release_choice_from_manifest(
                        path_u8(ca_bad), "rev-c", "A", spec_ca_bad, ca_err, contra_manifest, "hy4", {"shared/only_b.json"}),
                    "R8/P1-02: labelled builder rejects explicit B-only companion on choice A");
            auto spec_ca_inj = spec_ca;
            spec_ca_inj.model_root = path_u8(ca_bad);
            q4::check::shard_member_spec inj_m;
            inj_m.rel_path = "shared/only_b.json"; inj_m.role = "metadata";
            inj_m.expected_size = x_bytes.size(); inj_m.has_size = true; inj_m.approved_sha256 = {x_sha};
            spec_ca_inj.members.push_back(inj_m);
            require(!q4::check::verify_rooted_shard_set(spec_ca_inj).is_approved_release() &&
                    !q4::check::rebind_moved_shard_set(v_ca, path_u8(ca_bad)).is_approved_release(),
                    "R8/P1-02: verify and rebind both reject shared=true+shared_choices=['B'] companion on choice A");

            // Choice B REQUIRES shared/only_b.json across build, verify, and rebind!
            const fs::path cb_ok = td.path / "p102_contra_b_ok";
            const fs::path cb_miss = td.path / "p102_contra_b_miss";
            write_bytes(cb_ok / "B" / "model.gguf", b_bytes);
            write_bytes(cb_ok / "shared" / "only_b.json", x_bytes);
            write_bytes(cb_miss / "B" / "model.gguf", b_bytes);
            q4::check::shard_set_spec spec_cb;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(cb_ok), "rev-c", "B", spec_cb, cerr, contra_manifest, "hy4") &&
                    spec_cb.members.size() == 2u,
                    "R8/P1-02: labelled builder includes shared=true+shared_choices=['B'] companion for choice B");
            const auto v_cb = q4::check::verify_rooted_shard_set(spec_cb);
            require(v_cb.ok && v_cb.is_approved_release() &&
                    !q4::check::rebind_moved_shard_set(v_cb, path_u8(cb_miss)).is_approved_release(),
                    "R8/P1-02: choice B approves with companion and fails rebind when omitted");

            // (e2) Restricted file INSIDE selected directory: `A/extra.json` restricted to `shared_choices=["B"]`
            //      in a directory-grouped manifest!
            const std::string dir_restrict_manifest = base_manifest.substr(0, kf_pos) +
                "\"known_files\":{\"repo\":\"test/p102_dir_restrict\",\"revision\":\"rev-dr\",\"model_id\":\"hy4\",\"files\":["
                "{\"path\":\"A/model.gguf\",\"sha256\":\"" + a_sha + "\",\"size\":" + std::to_string(a_bytes.size()) +
                ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\"},"
                "{\"path\":\"B/model.gguf\",\"sha256\":\"" + b_sha + "\",\"size\":" + std::to_string(b_bytes.size()) +
                ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\"},"
                "{\"path\":\"A/extra.json\",\"sha256\":\"" + x_sha + "\",\"size\":" + std::to_string(x_bytes.size()) +
                ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"shared_choices\":[\"B\"]}"
                "]}}";

            const fs::path da_ok = td.path / "p102_dir_rest_a_ok";
            const fs::path da_mv = td.path / "p102_dir_rest_a_mv";
            const fs::path da_bad = td.path / "p102_dir_rest_a_bad";
            write_bytes(da_ok / "A" / "model.gguf", a_bytes);
            write_bytes(da_mv / "A" / "model.gguf", a_bytes);
            write_bytes(da_bad / "A" / "model.gguf", a_bytes);
            write_bytes(da_bad / "A" / "extra.json", x_bytes);
            q4::check::shard_set_spec spec_da;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(da_ok), "rev-dr", "A", spec_da, cerr, dir_restrict_manifest, "hy4") &&
                    spec_da.members.size() == 1u,
                    "R8/P1-02: directory-grouped builder honors shared_choices=['B'] precedence even for A/extra.json: " + cerr);
            const auto v_da = q4::check::verify_rooted_shard_set(spec_da);
            const auto r_da = q4::check::rebind_moved_shard_set(v_da, path_u8(da_mv));
            require(v_da.ok && v_da.is_approved_release() && r_da.ok && r_da.is_approved_release(),
                    "R8/P1-02: choice A approves cleanly without A/extra.json across build, verify, and rebind");

            q4::check::shard_set_spec spec_da_bad;
            std::string da_err;
            require(!q4::check::build_release_choice_from_manifest(
                        path_u8(da_bad), "rev-dr", "A", spec_da_bad, da_err, dir_restrict_manifest, "hy4", {"A/extra.json"}),
                    "R8/P1-02: directory-grouped builder rejects A/extra.json (restricted to B) on choice A");
            auto spec_da_inj = spec_da;
            spec_da_inj.model_root = path_u8(da_bad);
            q4::check::shard_member_spec inj_da;
            inj_da.rel_path = "A/extra.json"; inj_da.role = "metadata";
            inj_da.expected_size = x_bytes.size(); inj_da.has_size = true; inj_da.approved_sha256 = {x_sha};
            spec_da_inj.members.push_back(inj_da);
            require(!q4::check::verify_rooted_shard_set(spec_da_inj).is_approved_release() &&
                    !q4::check::rebind_moved_shard_set(v_da, path_u8(da_bad)).is_approved_release(),
                    "R8/P1-02: verify and rebind reject A/extra.json (shared_choices=['B']) on choice A");

            const fs::path db_ok = td.path / "p102_dir_rest_b_ok";
            const fs::path db_miss = td.path / "p102_dir_rest_b_miss";
            write_bytes(db_ok / "B" / "model.gguf", b_bytes);
            write_bytes(db_ok / "A" / "extra.json", x_bytes);
            write_bytes(db_miss / "B" / "model.gguf", b_bytes);
            q4::check::shard_set_spec spec_db;
            require(q4::check::build_release_choice_from_manifest(
                        path_u8(db_ok), "rev-dr", "B", spec_db, cerr, dir_restrict_manifest, "hy4") &&
                    spec_db.members.size() == 2u,
                    "R8/P1-02: choice B selects A/extra.json via shared_choices=['B']");
            const auto v_db = q4::check::verify_rooted_shard_set(spec_db);
            require(v_db.ok && v_db.is_approved_release() &&
                    !q4::check::rebind_moved_shard_set(v_db, path_u8(db_miss)).is_approved_release(),
                    "R8/P1-02: choice B approves with A/extra.json and rejects omission on rebind");

            // (e3) P1-02 R9: Labelled companion carrying BOTH `release_choice_id="A"` AND `shared_choices=["B"]`!
            //      Ownership comes from the selected primary/requested choice and `shared_choices` governs
            //      companions BEFORE comparing raw `release_choice_id` in BOTH construction and verification,
            //      while retaining the original label `"A"` for manifest comparison!
            {
                const std::string lbl_share_manifest = base_manifest.substr(0, kf_pos) +
                    "\"known_files\":{\"repo\":\"test/p102_lbl_share\",\"revision\":\"rev-ls\",\"model_id\":\"hy4\",\"files\":["
                    "{\"path\":\"A/model.gguf\",\"sha256\":\"" + a_sha + "\",\"size\":" + std::to_string(a_bytes.size()) +
                    ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"A\"},"
                    "{\"path\":\"B/model.gguf\",\"sha256\":\"" + b_sha + "\",\"size\":" + std::to_string(b_bytes.size()) +
                    ",\"tensors\":1,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"model\",\"release_choice_id\":\"B\"},"
                    "{\"path\":\"A/shared_meta.json\",\"sha256\":\"" + x_sha + "\",\"size\":" + std::to_string(x_bytes.size()) +
                    ",\"tensors\":0,\"types_fnv1a64\":\"0000000000000000\",\"role\":\"metadata\",\"release_choice_id\":\"A\",\"shared_choices\":[\"B\"]}"
                    "]}}";

                // Choice B requires A/shared_meta.json across selection, companion-first build, verification, and moved-root rebind!
                const fs::path lsb_ok   = td.path / "p102_ls_b_ok";
                const fs::path lsb_mv   = td.path / "p102_ls_b_mv";
                const fs::path lsb_miss = td.path / "p102_ls_b_miss";
                write_bytes(lsb_ok / "B" / "model.gguf", b_bytes);
                write_bytes(lsb_ok / "A" / "shared_meta.json", x_bytes);
                write_bytes(lsb_mv / "B" / "model.gguf", b_bytes);
                write_bytes(lsb_mv / "A" / "shared_meta.json", x_bytes);
                write_bytes(lsb_miss / "B" / "model.gguf", b_bytes);

                q4::check::shard_set_spec spec_lsb;
                std::string lserr;
                require(q4::check::build_release_choice_from_manifest(
                            path_u8(lsb_ok), "rev-ls", "B", spec_lsb, lserr, lbl_share_manifest, "hy4") &&
                        spec_lsb.members.size() == 2u,
                        "R9/P1-02: choice B selects metadata with release_choice_id='A' and shared_choices=['B']: " + lserr);
                bool retained_raw_label = false;
                for (const auto & ms : spec_lsb.members) {
                    if (ms.rel_path == "A/shared_meta.json") {
                        retained_raw_label = (ms.release_choice_id == "A" &&
                                              ms.shared_choices.size() == 1u && ms.shared_choices[0] == "B");
                    }
                }
                require(retained_raw_label,
                        "R9/P1-02: selected companion retains original release_choice_id='A' alongside shared_choices=['B']");
                // Companion-first direct build with empty requested choice still infers ownership 'B' from primary model!
                q4::check::shard_set_spec spec_lsb_inferred;
                require(q4::check::build_shard_set_from_manifest(
                            path_u8(lsb_ok), "rev-ls", {"A/shared_meta.json", "B/model.gguf"},
                            spec_lsb_inferred, lserr, lbl_share_manifest, "hy4", "") &&
                        spec_lsb_inferred.release_choice_id == "B" && spec_lsb_inferred.complete_release_roster,
                        "R9/P1-02: companion-first build_shard_set_from_manifest infers ownership 'B' from primary model: " + lserr);
                const auto v_lsb = q4::check::verify_rooted_shard_set(spec_lsb);
                const auto r_lsb = q4::check::rebind_moved_shard_set(v_lsb, path_u8(lsb_mv));
                const auto r_lsb_miss = q4::check::rebind_moved_shard_set(v_lsb, path_u8(lsb_miss));
                require(v_lsb.ok && v_lsb.is_approved_release() &&
                        r_lsb.ok && r_lsb.is_approved_release() &&
                        !r_lsb_miss.is_approved_release(),
                        "R9/P1-02: choice B passes verify and moved-root rebind (and rejects omission): " + v_lsb.error + " / " + r_lsb.error);

                // Choice A excludes A/shared_meta.json across selection, verification, and moved-root rebind!
                const fs::path lsa_ok  = td.path / "p102_ls_a_ok";
                const fs::path lsa_mv  = td.path / "p102_ls_a_mv";
                const fs::path lsa_bad = td.path / "p102_ls_a_bad";
                write_bytes(lsa_ok / "A" / "model.gguf", a_bytes);
                write_bytes(lsa_mv / "A" / "model.gguf", a_bytes);
                write_bytes(lsa_bad / "A" / "model.gguf", a_bytes);
                write_bytes(lsa_bad / "A" / "shared_meta.json", x_bytes);

                q4::check::shard_set_spec spec_lsa;
                require(q4::check::build_release_choice_from_manifest(
                            path_u8(lsa_ok), "rev-ls", "A", spec_lsa, lserr, lbl_share_manifest, "hy4") &&
                        spec_lsa.members.size() == 1u,
                        "R9/P1-02: choice A excludes release_choice_id='A'+shared_choices=['B'] metadata: " + lserr);
                const auto v_lsa = q4::check::verify_rooted_shard_set(spec_lsa);
                const auto r_lsa = q4::check::rebind_moved_shard_set(v_lsa, path_u8(lsa_mv));
                require(v_lsa.ok && v_lsa.is_approved_release() && r_lsa.ok && r_lsa.is_approved_release(),
                        "R9/P1-02: choice A approves cleanly through selection, verify, and moved-root rebind");

                q4::check::shard_set_spec spec_lsa_bad;
                require(!q4::check::build_release_choice_from_manifest(
                            path_u8(lsa_bad), "rev-ls", "A", spec_lsa_bad, lserr, lbl_share_manifest, "hy4", {"A/shared_meta.json"}),
                        "R9/P1-02: choice A rejects explicit inclusion of release_choice_id='A'+shared_choices=['B'] metadata");
                auto spec_lsa_inj = spec_lsa;
                spec_lsa_inj.model_root = path_u8(lsa_bad);
                q4::check::shard_member_spec inj_ls;
                inj_ls.rel_path = "A/shared_meta.json"; inj_ls.role = "metadata";
                inj_ls.release_choice_id = "A"; inj_ls.shared_choices = {"B"};
                inj_ls.expected_size = x_bytes.size(); inj_ls.has_size = true; inj_ls.approved_sha256 = {x_sha};
                spec_lsa_inj.members.push_back(inj_ls);
                require(!q4::check::verify_rooted_shard_set(spec_lsa_inj).ok &&
                        !q4::check::rebind_moved_shard_set(v_lsa, path_u8(lsa_bad)).is_approved_release(),
                        "R9/P1-02: verify and rebind both reject release_choice_id='A'+shared_choices=['B'] metadata on choice A");
            }
        }
        mark_control_ran("P1-02-release-rederivation");
    }

    // -------------------------------------------------------------------------
    // 6. P1-03: Weakest backing across ALL effective owners after final PLE merge
    //    (both small+large AND large+small orderings, plus container + table, plus strict refusal)!
    // -------------------------------------------------------------------------
#if !defined(_WIN32)
    {
        constexpr uint64_t kLarge = 64ull * 1024ull * 1024ull + 4096ull;
        auto pad_file_to = [&](const fs::path & p, uint64_t sz) {
            const int fd = ::open(path_u8(p).c_str(), O_RDWR);
            require(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(sz)) == 0, "R6/P1-03 setup: ftruncate");
            ::close(fd);
        };
        const fs::path p103_dir = td.path / "p103_merge_orderings";
        // Build small backbone + large (>64 MiB) writable PLE table
        {
            MiniGguf bb, ple;
            bb.add_str("general.architecture", "qwen4moe");
            bb.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            bb.add_u32_arr("qwen4moe.ple.layers", {0});
            bb.add_u32_arr("qwen4moe.ple.layer_multipliers", {1, 0});
            bb.add_u32_arr("qwen4moe.ple.head_offsets", {0, 4});
            bb.add_u32_arr("qwen4moe.ple.head_vocab_sizes", {4, 4});
            bb.add_f32("token_embd.weight", {16, 4});
            ple.add_str("general.architecture", "qwen4moe");
            ple.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            ple.add_u32_arr("qwen4moe.ple.layer_multipliers", {1, 0});
            ple.add_u32_arr("qwen4moe.ple.head_offsets", {0, 4});
            ple.add_u32_arr("qwen4moe.ple.head_vocab_sizes", {4, 4});
            ple.add_f32("per_layer_token_embd.weight", {16, 8});
            const fs::path bb_p  = p103_dir / "small_bb.gguf";
            const fs::path ple_p = p103_dir / "large_ple.gguf";
            bb.write(bb_p);
            ple.write(ple_p);
            pad_file_to(ple_p, kLarge);
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(bb_p), {}, path_u8(ple_p), "", ""));
            require(v->ok, "R6/P1-03 setup: verify small bb + large ple");
            auto gf = q4::gguf_model_file::open_verified(v, /*merge_ple=*/true, /*require_lifetime_immutability=*/false);
            require(gf && !gf->has_lifetime_immutability() &&
                    gf->immutability() == q4::backing_immutability::writable_external_backing,
                    "R6/P1-03: small backbone + large writable PLE reports weakest backing (external-writable, NOT lifetime_immutable)");
            bool strict_refused = false;
            try { (void)q4::gguf_model_file::open_verified(v, /*merge_ple=*/true, /*require_lifetime_immutability=*/true); }
            catch (...) { strict_refused = true; }
            require(strict_refused, "R6/P1-03: strict immutability refuses small backbone + large writable PLE");
            gf.reset();
            fs::remove(ple_p, ec);
        }
        // Reverse ordering: large (>64 MiB) writable backbone + small PLE table
        {
            MiniGguf bb, ple;
            bb.add_str("general.architecture", "qwen4moe");
            bb.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            bb.add_u32_arr("qwen4moe.ple.layers", {0});
            bb.add_u32_arr("qwen4moe.ple.layer_multipliers", {1, 0});
            bb.add_u32_arr("qwen4moe.ple.head_offsets", {0, 4});
            bb.add_u32_arr("qwen4moe.ple.head_vocab_sizes", {4, 4});
            bb.add_f32("token_embd.weight", {16, 4});
            ple.add_str("general.architecture", "qwen4moe");
            ple.add_u32("qwen4moe.embedding_length_per_layer_input", 16);
            ple.add_u32_arr("qwen4moe.ple.layer_multipliers", {1, 0});
            ple.add_u32_arr("qwen4moe.ple.head_offsets", {0, 4});
            ple.add_u32_arr("qwen4moe.ple.head_vocab_sizes", {4, 4});
            ple.add_f32("per_layer_token_embd.weight", {16, 8});
            const fs::path bb_p  = p103_dir / "large_bb.gguf";
            const fs::path ple_p = p103_dir / "small_ple.gguf";
            bb.write(bb_p);
            ple.write(ple_p);
            pad_file_to(bb_p, kLarge);
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(bb_p), {}, path_u8(ple_p), "", ""));
            require(v->ok, "R6/P1-03 setup: verify large bb + small ple");
            auto gf = q4::gguf_model_file::open_verified(v, /*merge_ple=*/true, /*require_lifetime_immutability=*/false);
            require(gf && !gf->has_lifetime_immutability() &&
                    gf->immutability() == q4::backing_immutability::writable_external_backing,
                    "R6/P1-03: large writable backbone + small PLE reports weakest backing (external-writable)");
            gf.reset();
            fs::remove(bb_p, ec);
        }
        // External FITQ container + small PLE table -> container owner remains represented after merge!
        {
            const fs::path fdir = p103_dir / "fitq_plus_ple";
            fs::create_directories(fdir, ec);
            const std::string fp_str = q4t::make_tiny_fitq(fdir);
            MiniGguf ple;
            ple.add_str("general.architecture", "qwen4moe");
            ple.add_f32("per_layer_token_embd.weight", {16, 8});
            const fs::path ple_p = fdir / "ple.gguf";
            ple.write(ple_p);
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(fp_str, path_u8(ple_p), "", "", ""));
            require(v->ok, "R6/P1-03 setup: verify FITQ container + small PLE: " + v->error);
            auto bun = q4::gguf_model_file::open_verified_bundle(v, /*merge_ple=*/false, false, true);
            require(bun.model && bun.ple, "R6/P1-03: open FITQ container + PLE bundle");
            bun.model->merge_verified_companion(std::move(bun.ple), /*allow_override=*/true);
            const auto * ple_t = bun.model->tensor("per_layer_token_embd.weight");
            require(ple_t != nullptr && ple_t->part == 1u &&
                    bun.model->part_path(ple_t->part).find("ple.gguf") != std::string::npos &&
                    !bun.model->has_lifetime_immutability() &&
                    bun.model->immutability() == q4::backing_immutability::writable_external_backing,
                    "R7/P1-03/R6-P2-02: FITQ+PLE merge attributes PLE tensor part_path to ple.gguf and keeps external-writable backing");
            const auto ir_fp = maya::exec::inspect_verified_model(v);
            require(ir_fp.format == "fitq" && !ir_fp.lifetime_immutable &&
                    ir_fp.backing_immutability == "writable-external-backing",
                    "R7/P1-03/P2-02: inspect_verified_model reports writable-external-backing for FITQ+PLE container");
        }
        // R6-P2-02: Multi-shard (2-shard) EXL3 container + PLE merge attributes PLE tensor part_path to
        //           the actual PLE table file (part index 2, NOT shard 0 or shard 1)!
        {
            const fs::path ex2_dir = p103_dir / "exl3_2shard_plus_ple";
            write_mini_ds4_exl3_dir(ex2_dir, 1u, /*two_shards=*/true);
            MiniGguf ple;
            ple.add_str("general.architecture", "deepseek41");
            ple.add_f32("per_layer_token_embd.weight", {16, 8});
            const fs::path ple_p = ex2_dir / "exl3_ple_table.gguf";
            ple.write(ple_p);
            const auto v = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(ex2_dir), path_u8(ple_p), "", "", ""));
            require(v->ok && v->primary_container_kind == q4::h3::container_kind::exl3,
                    "R7/R6-P2-02 setup: verify 2-shard EXL3 + PLE: " + v->error);
            auto bun = q4::gguf_model_file::open_verified_bundle(v, /*merge_ple=*/false, false, true);
            require(bun.model && bun.ple && bun.model->n_parts() == 2u,
                    "R7/R6-P2-02: 2-shard EXL3 opens with 2 backbone parts");
            bun.model->merge_verified_companion(std::move(bun.ple), /*allow_override=*/true);
            const auto * ple_t = bun.model->tensor("per_layer_token_embd.weight");
            require(ple_t != nullptr && ple_t->part == 2u &&
                    bun.model->part_path(ple_t->part).find("exl3_ple_table.gguf") != std::string::npos &&
                    !bun.model->has_lifetime_immutability(),
                    "R7/R6-P2-02: 2-shard EXL3 + PLE merge reports part=2 and part_path ending in exl3_ple_table.gguf");
        }
        mark_control_ran("P1-03-weakest-backing-merge");
    }
#endif

    // -------------------------------------------------------------------------
    // 7. R4-P1-03 + R4-P1-04 + R5-P1-03:
    //    - Container (FITQ + EXL3) bundle open counts hash & snapshot copy bytes separately
    //      and proves adding companions does NOT multiply backbone reads!
    //    - Standalone FITQ beside unrelated broken symlink & FIFO passes, while symlinked
    //      selected tokenizer.json fails closed!
    //    - Identical FITQ bytes work under BOTH model.fitq AND weights.bin, while wrong 4-byte
    //      signature fails!
    // -------------------------------------------------------------------------
    {
        // R5-P1-03: Identical FITQ bytes under model.fitq AND weights.bin + wrong signature rejection!
        const fs::path d_fitq = td.path / "r5p103_fitq_ext";
        const fs::path d_bin  = td.path / "r5p103_bin_ext";
        fs::create_directories(d_fitq, ec);
        fs::create_directories(d_bin, ec);
        (void)q4t::make_tiny_fitq(d_fitq);
        fs::copy_file(d_fitq / "model.fitq", d_bin / "weights.bin", fs::copy_options::overwrite_existing, ec);
        for (const char * meta_name : {"config.json", "tokenizer.json", "chat_template.jinja"}) {
            if (fs::exists(d_fitq / meta_name, ec)) {
                fs::copy_file(d_fitq / meta_name, d_bin / meta_name, fs::copy_options::overwrite_existing, ec);
            }
        }
        const auto v_fitq = std::make_shared<q4::check::verified_shard_set>(
            q4::check::verify_local_container_files(path_u8(d_fitq / "model.fitq"), "", "", "", ""));
        const auto v_bin = std::make_shared<q4::check::verified_shard_set>(
            q4::check::verify_local_container_files(path_u8(d_bin / "weights.bin"), "", "", "", ""));
        require(v_fitq->ok && v_bin->ok &&
                v_fitq->primary_container_kind == q4::h3::container_kind::fitq &&
                v_bin->primary_container_kind == q4::h3::container_kind::fitq,
                "R6/R5-P1-03: identical FITQ bytes verify as container_kind::fitq under both .fitq and .bin");
        auto bun_f = q4::gguf_model_file::open_verified_bundle(v_fitq, false, false, true);
        auto bun_b = q4::gguf_model_file::open_verified_bundle(v_bin, false, false, true);
        require(bun_f.model && bun_b.model && bun_f.model->is_fitq() && bun_b.model->is_fitq() &&
                bun_f.model->tensors().size() == bun_b.model->tensors().size(),
                "R6/R5-P1-03: open_verified_bundle opens identical FITQ bytes identically under .fitq and .bin");
        const auto ir_f = maya::exec::inspect_verified_model(v_fitq);
        const auto ir_b = maya::exec::inspect_verified_model(v_bin);
        require(ir_f.format == "fitq" && ir_b.format == "fitq" && ir_f.architecture == ir_b.architecture,
                "R6/R5-P1-03: inspect_verified_model routes both .fitq and .bin to FITQ via pinned signature");
        // Wrong 4-byte signature in .fitq file MUST fail!
        write_bytes(d_bin / "fake.fitq", "NOPE000012345678");
        const auto v_bad_sig = q4::check::verify_local_container_files(path_u8(d_bin / "fake.fitq"), "", "", "", "");
        require(!v_bad_sig.ok && v_bad_sig.error.find("FITQ signature") != std::string::npos,
                "R6/R5-P1-03: wrong 4-byte signature in .fitq rejected explicitly");
#if !defined(_WIN32) && defined(Q4_CORE_CLI_BIN)
        // P2-02: Live CLI `--info` on non-suffix FITQ file `weights.bin`!
        {
            const auto r_info_f = run_cli_capture(td, "r5p103_cli_fitq",
                                                  "--model \"" + path_u8(d_fitq / "model.fitq") + "\" --info");
            const auto r_info_b = run_cli_capture(td, "r5p103_cli_bin",
                                                  "--model \"" + path_u8(d_bin / "weights.bin") + "\" --info");
            require(r_info_f.exit_code == 0 && r_info_b.exit_code == 0 &&
                    r_info_b.stdout_text.find("qwen4") != std::string::npos,
                    "R7/R5-P1-03/P2-02: CLI --model weights.bin --info succeeds identically to model.fitq");
        }
#endif
        mark_control_ran("R5-P1-03-fitq-signature");

        // R4-P1-03: FITQ & EXL3 container bundles with 0 vs 2 companions -> backbone reads NOT multiplied,
        //           AND snapshot copy + snapshot hash counters tracked separately from revalidation hash bytes!
        {
            MiniGguf c1, c2;
            c1.add_str("general.architecture", "clip");
            c1.add_f32("v.patch_embd.weight", {32, 32});
            c2.add_str("general.architecture", "qwen4moe");
            c2.add_f32("mtp.fc.weight", {32, 32});
            c1.write(d_fitq / "mm.gguf");
            c2.write(d_fitq / "mtp.gguf");
            const uint64_t c1_sz = fs::file_size(d_fitq / "mm.gguf");
            const uint64_t c2_sz = fs::file_size(d_fitq / "mtp.gguf");
            const auto vf0 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(d_fitq / "model.fitq"), "", "", "", "", "",
                                                        "local-verified", /*compute_hash=*/true));
            const auto vf2 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(d_fitq / "model.fitq"), "",
                                                        path_u8(d_fitq / "mtp.gguf"), path_u8(d_fitq / "mm.gguf"), "",
                                                        "", "local-verified", /*compute_hash=*/true));
            uint64_t base_sz = 0u;
            for (const auto & m : vf0->members) base_sz += m.size;
            q4::check::reset_verified_io_counters();
            auto bf0 = q4::gguf_model_file::open_verified_bundle(vf0, false, false, false);
            const uint64_t h0 = q4::check::verified_hash_bytes_total();
            q4::check::reset_verified_io_counters();
            auto bf2 = q4::gguf_model_file::open_verified_bundle(vf2, false, false, false);
            const uint64_t h2 = q4::check::verified_hash_bytes_total();
            const uint64_t sc2 = q4::check::verified_snapshot_copy_bytes_total();
            const uint64_t sh2 = q4::check::verified_snapshot_hash_bytes_total();
            require(bf0.model && bf2.model && bf2.mmproj && bf2.mtp &&
                    h0 == base_sz && h2 == base_sz + c1_sz + c2_sz,
                    "R6/R4-P1-03: FITQ container bundle revalidation hashes exact 1x bytes regardless of companions");
#if !defined(_WIN32)
            require(sc2 == c1_sz + c2_sz && sh2 == c1_sz + c2_sz,
                    "R6/R4-P1-03/P2-02: separate snapshot copy & snapshot hash counters track companion copies accurately");
#else
            (void)sc2; (void)sh2;
#endif
            // Also verify EXL3 container bundle with 0 vs 2 companions (P2-02)!
            // Verify 0-companion directory BEFORE adding mm.gguf & mtp.gguf so directory enumeration sees exact 0 vs 2!
            const fs::path ex_d = td.path / "r4p103_exl3_bundle";
            write_mini_ds4_exl3_dir(ex_d, 1u);
            const auto ve0 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(ex_d), "", "", "", "", "", "local-verified",
                                                        /*compute_hash=*/true));
            require(ve0->ok && ve0->primary_container_kind == q4::h3::container_kind::exl3,
                    "R7/R4-P1-03/P2-02: EXL3 container with 0 companions verifies");
            uint64_t ex0_sz = 0;
            for (const auto & m : ve0->members) ex0_sz += m.size;
            q4::check::reset_verified_io_counters();
            auto bex0 = q4::gguf_model_file::open_verified_bundle(ve0, false, false, false);
            const uint64_t hex0 = q4::check::verified_hash_bytes_total();

            c1.write(ex_d / "mm.gguf");
            c2.write(ex_d / "mtp.gguf");
            const auto ve2 = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(ex_d), "", path_u8(ex_d / "mtp.gguf"),
                                                        path_u8(ex_d / "mm.gguf"), "", "", "local-verified",
                                                        /*compute_hash=*/true));
            require(ve2->ok && ve2->primary_container_kind == q4::h3::container_kind::exl3,
                    "R7/R4-P1-03/P2-02: EXL3 container with 2 companions verifies");
            uint64_t ex2_sz = 0;
            for (const auto & m : ve2->members) ex2_sz += m.size;
            q4::check::reset_verified_io_counters();
            auto bex2 = q4::gguf_model_file::open_verified_bundle(ve2, false, false, false);
            const uint64_t hex2 = q4::check::verified_hash_bytes_total();
            require(bex0.model && bex2.model && bex2.mmproj && bex2.mtp &&
                    hex0 == ex0_sz && hex2 == ex2_sz && hex2 == hex0 + c1_sz + c2_sz,
                    "R7/R4-P1-03/P2-02: EXL3 container bundle hashes exact 1x bytes for both 0 and 2 companions");
            mark_control_ran("R4-P1-03-container-bundle-bytes");
        }

        // R4-P1-04: Standalone FITQ beside unrelated broken symlink & FIFO passes,
        //           while symlinked selected tokenizer.json fails closed!
#if !defined(_WIN32)
        {
            const fs::path sdir = td.path / "r4p104_fitq_siblings";
            fs::create_directories(sdir, ec);
            fs::copy_file(d_fitq / "model.fitq", sdir / "standalone.fitq", fs::copy_options::overwrite_existing, ec);
            fs::create_symlink("/nonexistent/unrelated/target", sdir / "unrelated_link.txt", ec);
            ::mkfifo(path_u8(sdir / "unrelated_fifo").c_str(), 0600);
            const auto v_ok = q4::check::verify_local_container_files(path_u8(sdir / "standalone.fitq"), "", "", "", "");
            require(v_ok.ok && v_ok.members.size() == 1u,
                    "R6/R4-P1-04: standalone FITQ beside unrelated symlink & FIFO succeeds: " + v_ok.error);

            // Symlinked selected optional metadata sibling tokenizer.json MUST fail closed!
            write_bytes(td.path / "r4p104_real_tok.json", "{}");
            fs::create_symlink(td.path / "r4p104_real_tok.json", sdir / "tokenizer.json", ec);
            const auto v_bad = q4::check::verify_local_container_files(path_u8(sdir / "standalone.fitq"), "", "", "", "");
            require(!v_bad.ok,
                    "R6/R4-P1-04: standalone FITQ beside symlinked selected tokenizer.json fails closed");
            mark_control_ran("R4-P1-04-fitq-siblings");
        }
#endif
    }

    // -------------------------------------------------------------------------
    // 8. P1-04 + P1-05 + P1-07 + R4-P1-02:
    //    - EffectiveExecutionPlan reconciliation (threshold device count, same-count
    //      different-device substitution, equal-KV mismatch, unequal-KV mismatch,
    //      missing GPU count, split/residency/batch/runtime mismatch, cache-hit rejection)
    //    - Parallel auto with external source + matching negative -> blocked
    //    - Unusable cal_store_unavailable -> blocks BOTH auto and explicit mtp
    //    - Explicit --spec 3 override constrains candidate generation, caches width 3,
    //      and passes through resolve_serve_drafting_plan WITHOUT substitution;
    //      exact 1.05x threshold & --require-mtp never force MTP after off/lookup winner!
    // -------------------------------------------------------------------------
    {
        // (a) R6-P0-02 + P1-04 + P2-02: Structured EffectiveExecutionPlan bounds & reconciliation controls!
        maya::exec::EffectiveExecutionPlan planned;
        planned.backend        = "cuda";
        planned.gpu_count      = 1;
        planned.n_ctx          = 4096;
        planned.kv_resident    = 0;
        planned.kv_tail_tokens = 0;
        planned.kv_k_type      = "q8";
        planned.kv_v_type      = "q8";
        planned.kv_explicit    = true;
        planned.batch_seq_max  = 2;
        planned.prefill_ubatch = 512;
        planned.layer_counts   = {48};
        planned.loaded_runtime = "cuda-loaded-abc123";
        maya::exec::CalibrationDeviceIdentity d0;
        d0.index = 0; d0.backend = "cuda"; d0.physical_id = "0000:01:00.0";
        d0.name = "Mock GPU 0"; d0.arch = "sm_120"; d0.mem_total = 16ull << 30;
        planned.devices = {d0};

        q4::backend_info ok_bi{};
        ok_bi.name = "cuda"; ok_bi.gpus = 1; ok_bi.n_ctx = 4096; ok_bi.n_seq_max = 2; ok_bi.kv_type = "q8";
        q4::backend_vram v0{}; v0.dev = 0; v0.pci = "0000:01:00.0"; v0.total = 16ull << 30; v0.layer_a = 0; v0.layer_b = 48;
        ok_bi.vram = {v0};

        std::string rwhy;
        require(maya::exec::reconcile_execution_plans(
                    planned,
                    maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", /*kv_resident=*/0,
                                                                /*prefill_ubatch=*/512),
                    rwhy),
                "R7/P1-04: matching EffectiveExecutionPlan reconciles cleanly: " + rwhy);

        // R6-P0-02: Bounds checks BEFORE indexing planned.devices[i]!
        {
            // (1) planned.gpu_count=1 with EMPTY planned.devices
            auto p_empty = planned;
            p_empty.devices.clear();
            rwhy.clear();
            require(!maya::exec::reconcile_execution_plans(
                        p_empty,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 512), rwhy) &&
                        !rwhy.empty(),
                    "R7/R6-P0-02: planned.gpu_count=1 with empty planned.devices refused with diagnostic");
            // (2) planned.gpu_count=2 with only 1 planned.devices entry
            auto p_short = planned;
            p_short.gpu_count = 2;
            rwhy.clear();
            require(!maya::exec::reconcile_execution_plans(
                        p_short,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 512), rwhy) &&
                        !rwhy.empty(),
                    "R7/R6-P0-02: planned.gpu_count=2 with 1 planned.devices entry refused with diagnostic");
            // (3) observed.gpu_count=1 with missing observed.devices (non-module backend)
            q4::backend_info no_vram_bi = ok_bi;
            no_vram_bi.vram.clear();
            rwhy.clear();
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(no_vram_bi, "cuda-loaded-abc123", 0, 512,
                                                                    /*allow_unpopulated_module_vram=*/false),
                        rwhy) && !rwhy.empty(),
                    "R7/R6-P0-02: missing observed device list on non-module backend refused with diagnostic");
            // (4) Valid matched 2-GPU pair succeeds!
            maya::exec::CalibrationDeviceIdentity d1 = d0;
            d1.index = 1; d1.physical_id = "0000:02:00.0"; d1.name = "Mock GPU 1";
            auto p_pair = planned;
            p_pair.gpu_count = 2;
            p_pair.devices = {d0, d1};
            p_pair.layer_counts = {24, 24};
            q4::backend_info bi_pair = ok_bi;
            bi_pair.gpus = 2;
            q4::backend_vram pv0 = v0; pv0.layer_a = 0; pv0.layer_b = 24;
            q4::backend_vram pv1 = v0; pv1.dev = 1; pv1.pci = "0000:02:00.0"; pv1.layer_a = 24; pv1.layer_b = 48;
            bi_pair.vram = {pv0, pv1};
            require(maya::exec::reconcile_execution_plans(
                        p_pair,
                        maya::exec::extract_observed_execution_plan(bi_pair, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R7/R6-P0-02: valid matched 2-GPU pair reconciles cleanly: " + rwhy);
            mark_control_ran("R6-P0-02-plan-device-bounds");
        }

        // P1-04 + P2-02: Real module_backend.cpp-shaped backend_info (gpus>0, vram={}, description populated)!
        {
            q4::backend_info mod_bi{};
            mod_bi.name = "cuda"; mod_bi.gpus = 1; mod_bi.n_ctx = 4096; mod_bi.n_seq_max = 2; mod_bi.kv_type = "q8";
            mod_bi.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0 (Mock GPU 0)";
            auto p_mod = planned;
            p_mod.layer_counts.clear();  // module backend single-GPU does not report per-GPU layer splits
            require(maya::exec::reconcile_execution_plans(
                        p_mod,
                        maya::exec::extract_observed_execution_plan(mod_bi, "cuda-loaded-abc123", 0, 512,
                                                                    /*allow_unpopulated_module_vram=*/true),
                        rwhy),
                    "R7/P1-04/P2-02: real module_backend-shaped info (gpus=1, vram empty, matching ordinal+name) reconciles: " + rwhy);
            // Wrong device ordinal in module description -> REJECTED!
            q4::backend_info mod_bad_ord = mod_bi;
            mod_bad_ord.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:1 (Mock GPU 0)";
            require(!maya::exec::reconcile_execution_plans(
                        p_mod,
                        maya::exec::extract_observed_execution_plan(mod_bad_ord, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R7/P1-04/P2-02: module_backend-shaped info with wrong device ordinal rejected");
            // Wrong device name in module description -> REJECTED!
            q4::backend_info mod_bad_name = mod_bi;
            mod_bad_name.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0 (Other GPU X)";
            require(!maya::exec::reconcile_execution_plans(
                        p_mod,
                        maya::exec::extract_observed_execution_plan(mod_bad_name, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R7/P1-04/P2-02: module_backend-shaped info with wrong device name rejected");

            // P1-04 R8: Parenthesized device name ("Gorgon Halo (192 GB unified)") is NOT truncated at first ')'!
            auto p_paren = p_mod;
            p_paren.devices[0].name = "Gorgon Halo (192 GB unified)";
            q4::backend_info mod_paren_ok = mod_bi;
            mod_paren_ok.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0 (Gorgon Halo (192 GB unified))";
            require(maya::exec::reconcile_execution_plans(
                        p_paren,
                        maya::exec::extract_observed_execution_plan(mod_paren_ok, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: balanced-parenthesis device name 'Gorgon Halo (192 GB unified)' reconciles cleanly: " + rwhy);
            q4::backend_info mod_paren_diff = mod_bi;
            mod_paren_diff.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0 (Gorgon Halo (96 GB unified))";
            require(!maya::exec::reconcile_execution_plans(
                        p_paren,
                        maya::exec::extract_observed_execution_plan(mod_paren_diff, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: differing text inside parentheses ('96 GB unified' vs '192 GB unified') rejected");
            // Missing device name in module_backend description rejected when planned device name is non-empty!
            q4::backend_info mod_no_name = mod_bi;
            mod_no_name.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0";
            require(!maya::exec::reconcile_execution_plans(
                        p_paren,
                        maya::exec::extract_observed_execution_plan(mod_no_name, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: missing device name in single-GPU module_backend description fails closed");

            // P1-04 R8: Multi-device empty-VRAM module_backend compares parsed split/ordinals and declines
            // exact reuse when per-device physical IDs are required (never accepts arbitrary non-empty summary)!
            maya::exec::CalibrationDeviceIdentity d1 = d0;
            d1.index = 1; d1.physical_id = "0000:02:00.0"; d1.name = "Mock GPU 1";
            auto p_m2 = planned;
            p_m2.gpu_count = 2;
            p_m2.devices = {d0, d1};
            p_m2.layer_counts = {4, 4};

            q4::backend_info bi_m2_arb = mod_bi;
            bi_m2_arb.gpus = 2;
            bi_m2_arb.description = "module hy4 (hy_v4_flash, 8 layers) on cuda [2 GPUs]";
            require(!maya::exec::reconcile_execution_plans(
                        p_m2,
                        maya::exec::extract_observed_execution_plan(bi_m2_arb, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: multi-device empty-VRAM module_backend rejects arbitrary non-empty summary string");

            q4::backend_info bi_m2_bad_split = mod_bi;
            bi_m2_bad_split.gpus = 2;
            bi_m2_bad_split.description =
                "module hy4 (hy_v4_flash, 8 layers) on cuda [TP=2 devs=0,1 split=[gpu0:7L(1.0GiB/16.0GiB), gpu1:1L(0.2GiB/16.0GiB)]]";
            require(!maya::exec::reconcile_execution_plans(
                        p_m2,
                        maya::exec::extract_observed_execution_plan(bi_m2_bad_split, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: multi-device empty-VRAM module_backend rejects mismatched layer split (7,1 vs planned 4,4)");

            q4::backend_info bi_m2_match_split = mod_bi;
            bi_m2_match_split.gpus = 2;
            bi_m2_match_split.description =
                "module hy4 (hy_v4_flash, 8 layers) on cuda [TP=2 devs=0,1 split=[gpu0:4L(1.0GiB/16.0GiB), gpu1:4L(1.0GiB/16.0GiB)]]";
            require(!maya::exec::reconcile_execution_plans(
                        p_m2,
                        maya::exec::extract_observed_execution_plan(bi_m2_match_split, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: multi-device empty-VRAM module_backend declines exact reuse when per-device physical IDs are required");
            auto p_m2_nopci = p_m2;
            p_m2_nopci.devices[0].physical_id.clear();
            p_m2_nopci.devices[1].physical_id.clear();
            require(maya::exec::reconcile_execution_plans(
                        p_m2_nopci,
                        maya::exec::extract_observed_execution_plan(bi_m2_match_split, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R8/P1-04: multi-device empty-VRAM module_backend with matching ordinals+split (4,4) and no required physical IDs reconciles: " + rwhy);

            // P1-04 R9: Real production formatter-produced bracketed `devs=[0,1]` + `split=[gpu0:4L(...), gpu1:4L(...)]`!
            // - Matching bracketed `devs=[0,1]` and `split=[gpu0:4L(...), gpu1:4L(...)]` on no-ID plan -> RECONCILES!
            // - Reversing JUST the device list (`devs=[1,0] split=[gpu0:4L,gpu1:4L]`) -> REJECTED as mismatch!
            // - Varying ONLY the split on the no-ID plan (`devs=[0,1] split=[gpu0:7L,gpu1:1L]`) -> REJECTED as mismatch!
            // - Incomplete / malformed bracketed `devs=[0,]` -> REJECTED as mismatch!
            q4::backend_info bi_m2_prod_ok = mod_bi;
            bi_m2_prod_ok.gpus = 2;
            bi_m2_prod_ok.description =
                "module hy4 (hy_v4_flash, 8 layers) on 2 cuda GPUs "
                "[TP=2 devs=[0,1] allreduce=p2p shared_experts=replicated head_tp=on(tp=2,vocab=64) "
                "split=[gpu0:4L(1.0GiB/16.0GiB,900GB/s), gpu1:4L(1.0GiB/16.0GiB,900GB/s)] exec=gpu]";
            require(maya::exec::reconcile_execution_plans(
                        p_m2_nopci,
                        maya::exec::extract_observed_execution_plan(bi_m2_prod_ok, "cuda-loaded-abc123", 0, 512, true),
                        rwhy),
                    "R9/P1-04: formatter-produced bracketed devs=[0,1] + split=[gpu0:4L(...), gpu1:4L(...)] reconciles on no-ID plan: " + rwhy);

            q4::backend_info bi_m2_rev_devs = mod_bi;
            bi_m2_rev_devs.gpus = 2;
            bi_m2_rev_devs.description =
                "module hy4 (hy_v4_flash, 8 layers) on 2 cuda GPUs "
                "[TP=2 devs=[1,0] allreduce=p2p shared_experts=replicated head_tp=on(tp=2,vocab=64) "
                "split=[gpu0:4L,gpu1:4L] exec=gpu]";
            require(maya::exec::reconcile_execution_plans_ex(
                        p_m2_nopci,
                        maya::exec::extract_observed_execution_plan(bi_m2_rev_devs, "cuda-loaded-abc123", 0, 512, true),
                        rwhy) == maya::exec::PlanReconcileOutcome::mismatch,
                    "R9/P1-04: reversing JUST bracketed devs=[1,0] against split=[gpu0:4L,gpu1:4L] fails as mismatch");

            q4::backend_info bi_m2_nopci_bad_split = mod_bi;
            bi_m2_nopci_bad_split.gpus = 2;
            bi_m2_nopci_bad_split.description =
                "module hy4 (hy_v4_flash, 8 layers) on 2 cuda GPUs "
                "[TP=2 devs=[0,1] allreduce=p2p shared_experts=replicated head_tp=on(tp=2,vocab=64) "
                "split=[gpu0:7L(1.5GiB/16.0GiB,900GB/s), gpu1:1L(0.3GiB/16.0GiB,900GB/s)] exec=gpu]";
            require(maya::exec::reconcile_execution_plans_ex(
                        p_m2_nopci,
                        maya::exec::extract_observed_execution_plan(bi_m2_nopci_bad_split, "cuda-loaded-abc123", 0, 512, true),
                        rwhy) == maya::exec::PlanReconcileOutcome::mismatch,
                    "R9/P1-04: varying ONLY split (7,1 vs 4,4) on no-ID plan fails as mismatch");

            q4::backend_info bi_m2_malformed_devs = mod_bi;
            bi_m2_malformed_devs.gpus = 2;
            bi_m2_malformed_devs.description =
                "module hy4 (hy_v4_flash, 8 layers) on 2 cuda GPUs [TP=2 devs=[0,] split=[gpu0:4L,gpu1:4L] exec=gpu]";
            require(maya::exec::reconcile_execution_plans_ex(
                        p_m2_nopci,
                        maya::exec::extract_observed_execution_plan(bi_m2_malformed_devs, "cuda-loaded-abc123", 0, 512, true),
                        rwhy) == maya::exec::PlanReconcileOutcome::mismatch,
                    "R9/P1-04: incomplete bracketed devs=[0,] rejected as mismatch");
        }

        // P1-04 + P2-02: Independently vary EACH field (residency, tail, split, slot count, prefill ubatch,
        //                loaded_runtime, and mixed cuda+sycl backend kinds)!
        {
            // (1) kv_resident: missing (-1) is DISTINCT from measured 0!
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", -1, 512), rwhy),
                    "R7/P1-04: missing observed kv_resident (-1) fails closed against planned kv_resident=0");
            auto p_stream = planned;
            p_stream.kv_resident = 4096;
            q4::backend_info st_bi = ok_bi;
            st_bi.vram[0].kv_ram = 1024u;
            require(maya::exec::reconcile_execution_plans(
                        p_stream,
                        maya::exec::extract_observed_execution_plan(st_bi, "cuda-loaded-abc123", 4096, 512), rwhy),
                    "R7/P1-04: exact matching observed kv_resident=4096 reconciles: " + rwhy);
            require(!maya::exec::reconcile_execution_plans(
                        p_stream,
                        maya::exec::extract_observed_execution_plan(st_bi, "cuda-loaded-abc123", 8192, 512), rwhy),
                    "R7/P1-04: different observed kv_resident (8192 vs planned 4096) rejected even with non-zero kv_ram");
            // (2) kv_tail_tokens: zero planned tail vs non-zero observed tail!
            auto obs_tail = maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 512);
            obs_tail.kv_tail_tokens = 128;
            require(!maya::exec::reconcile_execution_plans(planned, obs_tail, rwhy),
                    "R7/P1-04: zero planned kv_tail_tokens rejects non-zero observed kv_tail_tokens=128");
            // (3) layer split count mismatch (48 vs 32)
            q4::backend_info split_bi = ok_bi;
            split_bi.vram[0].layer_b = 32;
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(split_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R7/P1-04/P2-02: layer split mismatch (32 vs 48) rejected independently");
            // (4) slot count mismatch (n_seq_max 1 vs 2)
            q4::backend_info seq_bi = ok_bi;
            seq_bi.n_seq_max = 1;
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(seq_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R7/P1-04/P2-02: batch slot count mismatch (1 vs 2) rejected independently");
            // (5) prefill microbatch (n_ubatch) mismatch (4096 vs 512, and missing 0 vs 512)
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 4096), rwhy),
                    "R7/P1-04/P2-02: prefill ubatch mismatch (4096 vs 512) rejected independently");
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 0), rwhy),
                    "R7/P1-04/P2-02: missing observed prefill ubatch (0 vs 512) fails closed");
            // (6) loaded_runtime mismatch
            require(!maya::exec::reconcile_execution_plans(
                        planned,
                        maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-DIFFERENT", 0, 512), rwhy),
                    "R7/P1-04/P2-02: loaded_runtime mismatch rejected independently");
            // (7) P1-04 R8: mixed cuda+sycl extracted LIVE from backend_info (NOT copied from planned!):
            //     Requires per-entry kinds in backend_info.description; rejects swapped kinds AND absent per-entry kinds!
            maya::exec::EffectiveExecutionPlan p_mix = planned;
            p_mix.backend = "cuda+sycl";
            p_mix.gpu_count = 2;
            p_mix.layer_counts = {24, 24};
            maya::exec::CalibrationDeviceIdentity d_sycl = d0;
            d_sycl.index = 1; d_sycl.backend = "sycl"; d_sycl.physical_id = "0000:03:00.0";
            p_mix.devices = {d0, d_sycl};

            q4::backend_info bi_mix{};
            bi_mix.name = "cuda+sycl"; bi_mix.gpus = 2; bi_mix.n_ctx = 4096; bi_mix.n_seq_max = 2; bi_mix.kv_type = "q8";
            q4::backend_vram mv0 = v0; mv0.dev = 0; mv0.pci = "0000:01:00.0"; mv0.layer_a = 0; mv0.layer_b = 24;
            q4::backend_vram mv1 = v0; mv1.dev = 1; mv1.pci = "0000:03:00.0"; mv1.layer_a = 24; mv1.layer_b = 48;
            bi_mix.vram = {mv0, mv1};
            bi_mix.description = "[0] NVIDIA RTX (sm_89, 128 SMs); [1] Intel Arc B580 (bmg_g21, 160 Xe EUs)";
            const bool mix_ok = maya::exec::reconcile_execution_plans(
                p_mix, maya::exec::extract_observed_execution_plan(bi_mix, "cuda-loaded-abc123", 0, 512), rwhy);
            require(mix_ok,
                    "R8/P1-04: mixed cuda+sycl with explicit per-entry kinds reconciles cleanly via extractor: " + rwhy);

            q4::backend_info bi_mix_swapped = bi_mix;
            bi_mix_swapped.description = "[0] Intel Arc B580 (bmg_g21, 160 Xe EUs); [1] NVIDIA RTX (sm_89, 128 SMs)";
            require(!maya::exec::reconcile_execution_plans(
                        p_mix,
                        maya::exec::extract_observed_execution_plan(bi_mix_swapped, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R8/P1-04: mixed cuda+sycl with swapped per-entry kinds (sycl then cuda) rejected via extractor");

            q4::backend_info bi_mix_no_kinds = bi_mix;
            bi_mix_no_kinds.description = "[0] Generic Device A; [1] Generic Device B";
            require(!maya::exec::reconcile_execution_plans(
                        p_mix,
                        maya::exec::extract_observed_execution_plan(bi_mix_no_kinds, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R8/P1-04: mixed cuda+sycl with ABSENT per-entry kinds fails closed (no positional cuda/sycl assumption)");

            q4::backend_info bi_mix_single = bi_mix;
            bi_mix_single.name = "cuda";
            require(!maya::exec::reconcile_execution_plans(
                        p_mix,
                        maya::exec::extract_observed_execution_plan(bi_mix_single, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R8/P1-04: mixed cuda+sycl rejects single-backend observed name 'cuda'");

            // (8) P1-04 R8: Exercise the PRODUCTION adapter (`maya::exec::reconcile_opened_backend_against_plan`)
            //     while leaving the request/plan FIXED and mutating ONLY the opened backend's info()!
            {
                maya::exec::EffectiveExecutionPlan cpu_plan;
                cpu_plan.backend        = "cpu";
                cpu_plan.gpu_count      = 0;
                cpu_plan.n_ctx          = 4096;
                cpu_plan.kv_resident    = -1;
                cpu_plan.kv_tail_tokens = 0;
                cpu_plan.kv_k_type      = "f32";
                cpu_plan.kv_v_type      = "f32";
                cpu_plan.kv_explicit    = false;
                cpu_plan.batch_seq_max  = 1;
                cpu_plan.prefill_ubatch = 512;
                cpu_plan.loaded_runtime = "cpu-builtin";

                MockDraftBackend live_cpu;
                live_cpu.binfo.name        = "cpu";
                live_cpu.binfo.gpus        = 0;
                live_cpu.binfo.n_ctx       = 4096;
                live_cpu.binfo.n_seq_max   = 1;
                live_cpu.binfo.kv_type     = "f32";
                live_cpu.binfo.description = "CPU reference (ubatch=512)";
                std::string pwhy;
                require(maya::exec::reconcile_opened_backend_against_plan(
                            live_cpu, cpu_plan, pwhy, false, "", "cpu-builtin"),
                        "R8/P1-04: production adapter reconciles matching CPU backend description ubatch=512: " + pwhy);

                // Mutate ONLY opened backend description ubatch (512 -> 2048) with fixed cpu_plan -> REJECTED!
                live_cpu.binfo.description = "CPU reference (ubatch=2048)";
                pwhy.clear();
                require(!maya::exec::reconcile_opened_backend_against_plan(
                            live_cpu, cpu_plan, pwhy, false, "", "cpu-builtin") && !pwhy.empty(),
                        "R8/P1-04: production adapter catches changed backend prefill ubatch (2048 vs fixed plan 512)");

                // Omit ubatch from backend description -> production adapter passes unknown 0 (NOT echoed request!) -> REJECTED!
                live_cpu.binfo.description = "CPU reference";
                pwhy.clear();
                require(!maya::exec::reconcile_opened_backend_against_plan(
                            live_cpu, cpu_plan, pwhy, false, "", "cpu-builtin") && !pwhy.empty(),
                        "R8/P1-04: production adapter preserves unknown ubatch when backend omits it (never echoes request)");

                // Production adapter on GPU backend: never echoes requested kv_resident or ubatch when backend omits them!
                MockDraftBackend live_gpu;
                live_gpu.binfo = ok_bi;
                live_gpu.binfo.description = "GPU cuda:0";  // no ubatch= or kv_resident= in description!
                pwhy.clear();
                require(!maya::exec::reconcile_opened_backend_against_plan(
                            live_gpu, planned, pwhy, false, "", "cuda-loaded-abc123") && !pwhy.empty(),
                        "R8/P1-04: production adapter rejects GPU backend omitting effective prefill ubatch (no CLI echo)");

                // When GPU plan checks fields backend DOES report (ubatch=0, kv_resident=-1 unknown), mutating backend
                // kv_type or device PCI is caught immediately with plan fixed!
                auto gpu_plan_rep = planned;
                gpu_plan_rep.prefill_ubatch = 0;
                gpu_plan_rep.kv_resident    = -1;
                require(maya::exec::reconcile_opened_backend_against_plan(
                            live_gpu, gpu_plan_rep, pwhy, false, "", "cuda-loaded-abc123"),
                        "R8/P1-04: production adapter reconciles GPU backend when reported fields match: " + pwhy);
                live_gpu.binfo.kv_type = "f16";
                require(!maya::exec::reconcile_opened_backend_against_plan(
                            live_gpu, gpu_plan_rep, pwhy, false, "", "cuda-loaded-abc123"),
                        "R8/P1-04: production adapter rejects mutated GPU backend kv_type (f16 vs fixed plan q8)");
                live_gpu.binfo.kv_type = "q8";
                live_gpu.binfo.vram[0].pci = "0000:09:00.0";
                require(!maya::exec::reconcile_opened_backend_against_plan(
                            live_gpu, gpu_plan_rep, pwhy, false, "", "cuda-loaded-abc123"),
                        "R8/P1-04: production adapter rejects mutated GPU backend PCI identity with fixed plan");

                // (9) R8-P1-02: Production-shaped single-GPU descriptions (NO `micro-batches of N` / `ubatch=N`)
                //     with an UNCHANGED CLI plan (`prefill_ubatch=512`, `kv_resident=0`):
                //     - Explicit uncached lookup (`--serve --ignore-cal --drafting lookup`) & mandatory MTP -> ALLOWED!
                //     - Observed mismatch (KV format, PCI, CPU fallback) on explicit uncached choice -> REJECTED!
                //     - Retained negative decision on explicit lookup -> STILL BLOCKED!
                //     - Exact cache hit AND measured candidate publication -> DECLINED (missing_evidence != exact_match)!
                //     - Production `prompt chunk 512 (...)` description -> exact_match SUCCEEDS; `prompt chunk 2048` -> mismatch!
                {
                    // Production native q4_dev_backend single-GPU description (no ubatch= token, VRAM KV populated)
                    MockDraftBackend prod_native_gpu;
                    prod_native_gpu.binfo = ok_bi;
                    prod_native_gpu.binfo.vram[0].kv = 256ull << 20;
                    prod_native_gpu.binfo.vram[0].kv_ram = 0u;
                    prod_native_gpu.binfo.description =
                        "Mock GPU 0 (sm_70, 80 SMs, FP16), q8 KV, weights 1200 MiB in VRAM, step 1 kernels";
                    maya::exec::PlanReconcileOutcome gout = maya::exec::PlanReconcileOutcome::exact_match;
                    pwhy.clear();
                    const bool ok_prod_native = maya::exec::reconcile_opened_backend_for_serve(
                        prod_native_gpu, planned, /*require_exact_reuse=*/false, pwhy, &gout,
                        false, "", "cuda-loaded-abc123");
                    require(ok_prod_native && gout == maya::exec::PlanReconcileOutcome::missing_evidence,
                            "R9/R8-P1-02: production single-GPU description with unchanged CLI plan allows explicit uncached lookup (missing_evidence): " + pwhy);

                    // Production module single-GPU description (no ubatch= and empty vram)
                    MockDraftBackend prod_mod_gpu;
                    prod_mod_gpu.binfo.name        = "cuda";
                    prod_mod_gpu.binfo.gpus        = 1;
                    prod_mod_gpu.binfo.n_ctx       = 4096;
                    prod_mod_gpu.binfo.n_seq_max   = 2;
                    prod_mod_gpu.binfo.kv_type     = "q8";
                    prod_mod_gpu.binfo.mtp         = true;
                    prod_mod_gpu.binfo.description = "module hy4 (hy_v4_flash, 48 layers) on cuda:0 (Mock GPU 0)";
                    auto planned_mod = planned;
                    planned_mod.layer_counts.clear();
                    gout = maya::exec::PlanReconcileOutcome::exact_match;
                    require(maya::exec::reconcile_opened_backend_for_serve(
                                prod_mod_gpu, planned_mod, /*require_exact_reuse=*/false, pwhy, &gout,
                                true, "", "cuda-loaded-abc123") &&
                            gout == maya::exec::PlanReconcileOutcome::missing_evidence,
                            "R9/R8-P1-02: production single-GPU module description with unchanged CLI plan allows explicit uncached choice (missing_evidence): " + pwhy);

                    // Explicit uncached `--serve --ignore-cal --drafting lookup` through choose_drafting + serve reconcile:
                    q4::drafting_request exp_rq;
                    exp_rq.mode = "lookup";
                    exp_rq.cal_file.clear();  // --ignore-cal
                    exp_rq.backend_name = "cuda";
                    exp_rq.engine = "v2.0.0";
                    std::ostringstream elog;
                    const auto dc_exp = q4::choose_drafting(exp_rq, nullptr, elog);
                    require(dc_exp.lookup && !dc_exp.blocked && !dc_exp.used_cache_or_measurement &&
                            maya::exec::reconcile_opened_backend_for_serve(
                                prod_native_gpu, planned, /*require_exact_reuse=*/dc_exp.used_cache_or_measurement,
                                pwhy, nullptr, false, "", "cuda-loaded-abc123"),
                            "R9/R8-P1-02: explicit --ignore-cal --drafting lookup survives final serve reconcile on production GPU description");

                    // Explicit mandatory MTP (`--ignore-cal --drafting mtp --require-mtp`) survives when backend has MTP
                    // and still enforces mandatory source when backend lacks MTP!
                    q4::drafting_request mtp_rq;
                    mtp_rq.mode = "mtp";
                    mtp_rq.has_mtp = true;
                    mtp_rq.require_mtp = true;
                    mtp_rq.cal_file.clear();
                    mtp_rq.backend_name = "cuda";
                    mtp_rq.engine = "v2.0.0";
                    std::ostringstream mtplog;
                    const auto dc_mtp = q4::choose_drafting(mtp_rq, nullptr, mtplog);
                    const auto sdp_mtp_ok = q4::resolve_serve_drafting_plan(
                        dc_mtp, /*backend_has_mtp=*/prod_mod_gpu.binfo.mtp, false, false, 0, 0, false, 0.5f, 1);
                    const auto sdp_mtp_no = q4::resolve_serve_drafting_plan(
                        dc_mtp, /*backend_has_mtp=*/false, false, false, 0, 0, false, 0.5f, 1);
                    require(dc_mtp.mtp && !dc_mtp.blocked && !dc_mtp.used_cache_or_measurement &&
                            maya::exec::reconcile_opened_backend_for_serve(
                                prod_mod_gpu, planned_mod, /*require_exact_reuse=*/dc_mtp.used_cache_or_measurement,
                                pwhy, nullptr, true, "", "cuda-loaded-abc123") &&
                            sdp_mtp_ok.mtp && sdp_mtp_ok.spec == "mtp" && !sdp_mtp_no.mtp,
                            "R9/R8-P1-02: explicit mandatory MTP survives uncached serve reconcile when present and respects missing MTP source");

                    // Retained negative decision still blocks explicit `--drafting lookup` even on production GPU description!
                    const fs::path r8_neg_cal = td.path / "r9_r8p102_prod_gpu_neg.cal";
                    const std::string r8_neg_k = "v2:r8p102prodgpuneg000000000000000";
                    const std::string r8_hgpu_n = "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx";
                    const std::string r8_hdrv_n = "nvidia-570/cuda-rt-12.8";
                    {
                        q4::drafting_request nrq;
                        nrq.mode = "auto"; nrq.has_mtp = true; nrq.cal_file = path_u8(r8_neg_cal);
                        nrq.model_key = r8_neg_k; nrq.backend_name = "cuda"; nrq.engine = "v2.0.0";
                        nrq.host_gpu = r8_hgpu_n; nrq.host_driver = r8_hdrv_n;
                        nrq.max_new = 4; nrq.requests = {{1, 2, 3, 4}};
                        auto make_bad_n = [](bool) -> std::unique_ptr<q4::backend> {
                            auto b = std::make_unique<MockDraftBackend>();
                            b->mismatch_on_draft = true;
                            return b;
                        };
                        std::ostringstream nlog;
                        (void)q4::choose_drafting(nrq, make_bad_n, nlog);
                    }
                    q4::drafting_request exp_neg_rq = exp_rq;
                    exp_neg_rq.cal_file = path_u8(r8_neg_cal);
                    exp_neg_rq.model_key = r8_neg_k;
                    exp_neg_rq.host_gpu = r8_hgpu_n;
                    exp_neg_rq.host_driver = r8_hdrv_n;
                    std::ostringstream enlog;
                    const auto dc_exp_neg = q4::choose_drafting(exp_neg_rq, nullptr, enlog);
                    require(!dc_exp_neg.lookup && dc_exp_neg.blocked,
                            "R9/R8-P1-02: retained negative decision still blocks explicit --drafting lookup");

                    // Observed mismatch on explicit uncached lookup MUST STILL fail closed!
                    MockDraftBackend mismatch_gpu = prod_native_gpu;
                    mismatch_gpu.binfo.kv_type = "f16";
                    gout = maya::exec::PlanReconcileOutcome::exact_match;
                    require(!maya::exec::reconcile_opened_backend_for_serve(
                                mismatch_gpu, planned, /*require_exact_reuse=*/false, pwhy, &gout,
                                false, "", "cuda-loaded-abc123") &&
                            gout == maya::exec::PlanReconcileOutcome::mismatch,
                            "R9/R8-P1-02: observed KV mismatch still rejected on explicit uncached serve choice");

                    // Cache hit AND measured candidate on production GPU description (no ubatch token) MUST still decline!
                    const fs::path r8_cal = td.path / "r9_r8p102_prod_gpu_cal.cal";
                    const std::string r8_k = "v2:r8p102prodgpu000000000000000000";
                    const std::string r8_hgpu = "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx";
                    const std::string r8_hdrv = "nvidia-570/cuda-rt-12.8";
                    q4::drafting_choice seed_pos; seed_pos.lookup = true; seed_pos.window = 8;
                    require(q4::cal_write(path_u8(r8_cal), r8_k, "cuda", "v2.0.0", seed_pos, 60.0, 20.0, nullptr, r8_hgpu, r8_hdrv),
                            "R9/R8-P1-02 setup: seed cached positive");
                    q4::drafting_request hit_rq;
                    hit_rq.mode = "auto"; hit_rq.has_mtp = false;
                    hit_rq.cal_file = path_u8(r8_cal);
                    hit_rq.model_key = r8_k; hit_rq.backend_name = "cuda"; hit_rq.engine = "v2.0.0";
                    hit_rq.host_gpu = r8_hgpu; hit_rq.host_driver = r8_hdrv;
                    hit_rq.reconcile_measured_backend = [&](const q4::backend & b, std::string & w) -> bool {
                        return maya::exec::reconcile_opened_backend_against_plan(b, planned, w, false, "", "cuda-loaded-abc123");
                    };
                    auto make_prod_gpu = [&](bool) -> std::unique_ptr<q4::backend> {
                        auto b = std::make_unique<MockDraftBackend>();
                        b->binfo = prod_native_gpu.binfo;
                        b->binfo.mtp = false;
                        b->repeat_prompt_cycle = true;
                        b->sleep_ms_single_token = 4;
                        return b;
                    };
                    std::ostringstream hlog;
                    const auto dc_hit_decl = q4::choose_drafting(hit_rq, make_prod_gpu, hlog);
                    require(!dc_hit_decl.lookup && dc_hit_decl.blocked,
                            "R9/R8-P1-02: cache hit declines exact reuse when production GPU omits effective ubatch");

                    const fs::path r8_mcal = td.path / "r9_r8p102_prod_gpu_meas.cal";
                    q4::drafting_request meas_rq = hit_rq;
                    meas_rq.cal_file = path_u8(r8_mcal);
                    meas_rq.model_key = "v2:r8p102prodgpumeas00000000000000";
                    meas_rq.max_new = 8;
                    meas_rq.requests = {{10, 11, 12, 13, 10, 11, 12, 13}};
                    std::ostringstream mlog;
                    const auto dc_meas_decl = q4::choose_drafting(meas_rq, make_prod_gpu, mlog);
                    q4::drafting_choice chk_m;
                    require(!dc_meas_decl.lookup && dc_meas_decl.blocked &&
                            q4::cal_read_status(path_u8(r8_mcal), meas_rq.model_key, "cuda", "v2.0.0",
                                                chk_m, nullptr, r8_hgpu, r8_hdrv) == q4::cal_lookup_status::miss,
                            "R9/R8-P1-02: measured candidate declines reusable publication when production GPU omits effective ubatch");

                    // Production `prompt chunk 512 (...)` note from q4_dev_backend achieves exact_match!
                    MockDraftBackend prod_chunk_ok = prod_native_gpu;
                    prod_chunk_ok.binfo.description += "; prompt chunk 512 (the largest with which the whole model fits in VRAM)";
                    gout = maya::exec::PlanReconcileOutcome::mismatch;
                    pwhy.clear();
                    const bool ok_chunk_match = maya::exec::reconcile_opened_backend_for_serve(
                        prod_chunk_ok, planned, /*require_exact_reuse=*/true, pwhy, &gout,
                        false, "", "cuda-loaded-abc123");
                    require(ok_chunk_match && gout == maya::exec::PlanReconcileOutcome::exact_match,
                            "R9/R8-P1-02: q4_dev_backend 'prompt chunk 512' description reconciles as exact_match: " + pwhy);
                    MockDraftBackend prod_chunk_bad = prod_native_gpu;
                    prod_chunk_bad.binfo.description += "; prompt chunk 2048 (the largest with which the whole model fits in VRAM)";
                    gout = maya::exec::PlanReconcileOutcome::exact_match;
                    pwhy.clear();
                    const bool ok_chunk_bad = maya::exec::reconcile_opened_backend_for_serve(
                        prod_chunk_bad, planned, /*require_exact_reuse=*/false, pwhy, &gout,
                        false, "", "cuda-loaded-abc123");
                    require(!ok_chunk_bad && gout == maya::exec::PlanReconcileOutcome::mismatch,
                            "R9/R8-P1-02: q4_dev_backend 'prompt chunk 2048' vs planned 512 fails closed as observed mismatch");
                    mark_control_ran("R8-P1-02-gpu-serve-uncached-vs-cache");
                }
                mark_control_ran("P1-04-prod-adapter");
            }
        }

        // Same-count DIFFERENT-device substitution (0000:01:00.0 vs 0000:02:00.0) -> REJECTED!
        {
            q4::backend_info sub_bi = ok_bi;
            sub_bi.vram[0].pci = "0000:02:00.0";
            require(!maya::exec::reconcile_execution_plans(
                        planned, maya::exec::extract_observed_execution_plan(sub_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R6/P1-04: same-count different-device PCI substitution rejected");
        }
        // Observed factory near device threshold (planned 1 GPU vs observed 2 GPUs) -> REJECTED!
        {
            q4::backend_info thr_bi = ok_bi;
            thr_bi.gpus = 2;
            q4::backend_vram v1 = v0; v1.dev = 1; v1.pci = "0000:02:00.0";
            thr_bi.vram.push_back(v1);
            require(!maya::exec::reconcile_execution_plans(
                        planned, maya::exec::extract_observed_execution_plan(thr_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R6/P1-04: observed factory crossing device threshold (1 vs 2 GPUs) rejected");
        }
        // Equal-KV mismatch (planned q8/q8 vs observed f16) -> REJECTED! (Fixes unequal-KV-only gap!)
        {
            q4::backend_info kv_bi = ok_bi;
            kv_bi.kv_type = "f16";
            require(!maya::exec::reconcile_execution_plans(
                        planned, maya::exec::extract_observed_execution_plan(kv_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R6/P1-04: equal requested KV type mismatch (planned q8/q8 vs observed f16) rejected");
        }
        // Unequal-KV mismatch (planned q8/q4_0 vs observed q8/q8) -> REJECTED!
        {
            auto p_uneq = planned;
            p_uneq.kv_v_type = "q4_0";
            require(!maya::exec::reconcile_execution_plans(
                        p_uneq, maya::exec::extract_observed_execution_plan(ok_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R6/P1-04: unequal requested KV type mismatch (planned q8/q4_0 vs observed q8) rejected");
        }
        // Missing GPU count (gpus=0 on GPU backend) -> REJECTED (never silently skipped!)
        {
            q4::backend_info miss_bi = ok_bi;
            miss_bi.gpus = 0;
            require(!maya::exec::reconcile_execution_plans(
                        planned, maya::exec::extract_observed_execution_plan(miss_bi, "cuda-loaded-abc123", 0, 512), rwhy),
                    "R6/P1-04: missing GPU count (gpus=0) fails closed instead of skipping");
        }
        // Cache-hit reconciliation in choose_drafting rejects cached positive when factory diverges!
        {
            const fs::path ch_cal = td.path / "r6_p104_cache_hit_diverge.cal";
            const std::string ch_key = "v2:cachehitdiverge00000000000000000";
            q4::drafting_choice pos; pos.mtp = true; pos.window = 4;
            require(q4::cal_write(path_u8(ch_cal), ch_key, "cuda", "v2.0.0", pos, 60.0, 20.0, nullptr,
                                  "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx", "nvidia-570/cuda-rt-12.8"),
                    "R6/P1-04 setup: write valid cached positive");
            q4::drafting_request crq;
            crq.mode = "auto"; crq.has_mtp = true;
            crq.cal_file = path_u8(ch_cal);
            crq.model_key = ch_key; crq.backend_name = "cuda"; crq.engine = "v2.0.0";
            crq.host_gpu = "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx";
            crq.host_driver = "nvidia-570/cuda-rt-12.8";
            crq.reconcile_measured_backend = [&](const q4::backend & be, std::string & why) -> bool {
                return maya::exec::reconcile_execution_plans(
                    planned, maya::exec::extract_observed_execution_plan(be.info(), "cuda-loaded-abc123", 0, 512), why);
            };
            auto make_swapped_dev = [&](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                b->binfo = ok_bi;
                b->binfo.vram[0].pci = "0000:02:00.0"; // substituted GPU!
                return b;
            };
            std::ostringstream clog;
            const auto cd = q4::choose_drafting(crq, make_swapped_dev, clog);
            require(!cd.mtp && !cd.lookup && cd.blocked,
                    "R6/P1-04: cache hit fails closed when opened backend substitutes a different GPU");
        }
        mark_control_ran("P1-04-plan-reconcile");

        // (b) P1-05 + P1-07: Parallel auto with external source + matching negative -> blocked;
        //     unusable cal_store_unavailable -> blocks BOTH auto and explicit mtp!
        {
            const fs::path pn_cal = td.path / "r6_p105_parallel_ext_neg.cal";
            const std::string pn_key = "v2:parallelextneg000000000000000000";
            const std::string hgpu = "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx";
            const std::string hdrv = "nvidia-570/cuda-rt-12.8";
            // Commit negative via mismatching choose_drafting
            q4::drafting_request nrq;
            nrq.mode = "auto"; nrq.has_mtp = true; nrq.cal_file = path_u8(pn_cal);
            nrq.model_key = pn_key; nrq.backend_name = "cuda"; nrq.engine = "v2.0.0";
            nrq.host_gpu = hgpu; nrq.host_driver = hdrv; nrq.max_new = 4; nrq.requests = {{1, 2, 3, 4}};
            auto make_bad = [](bool) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>(); b->mismatch_on_draft = true; return b;
            };
            std::ostringstream nlog;
            (void)q4::choose_drafting(nrq, make_bad, nlog);

            // Parallel auto with external source (negative_check_only=true) MUST detect matching negative & block!
            q4::drafting_request par_rq = nrq;
            par_rq.negative_check_only = true;
            std::ostringstream plog;
            const auto pd = q4::choose_drafting(par_rq, nullptr, plog);
            const auto p_sdp = q4::resolve_serve_drafting_plan(pd, true, false, /*has_dflash2=*/true, 7, 0, false, 0.5f, 1);
            require(pd.blocked && !p_sdp.attach_dflash && !p_sdp.attach_mtp_path && p_sdp.spec == "off",
                    "R6/P1-05: parallel auto with external source + matching negative blocks attachment and keeps serve spec=off");

            // P1-05 R7: Explicit trained DFlash2 choice!
            //   (1) A clean `off` or `lookup` decision (dc.trained == false, dc.blocked == false) MUST NOT
            //       attach an unmeasured DFlash2 asset!
            //   (2) Explicit trained winner (dc.trained == true, dc.blocked == false) DOES attach DFlash2!
            //   (3) Forced remeasure=true with has_trained=true and trained_measurable=false MUST fail closed
            //       (NEVER replace prior negative without measuring the trained drafter)!
            {
                q4::drafting_choice clean_off;
                clean_off.trained = false; clean_off.mtp = false; clean_off.lookup = false; clean_off.blocked = false;
                const auto sdp_off_df = q4::resolve_serve_drafting_plan(
                    clean_off, false, false, /*has_dflash2=*/true, 7, 0, false, 0.5f, 1);
                require(!sdp_off_df.attach_dflash && sdp_off_df.spec == "off",
                        "R7/P1-05: clean off decision MUST NOT attach unmeasured DFlash2 asset");

                q4::drafting_choice clean_lkp;
                clean_lkp.trained = false; clean_lkp.lookup = true; clean_lkp.window = 4; clean_lkp.blocked = false;
                const auto sdp_lkp_df = q4::resolve_serve_drafting_plan(
                    clean_lkp, false, false, /*has_dflash2=*/true, 7, 0, false, 0.5f, 1);
                require(!sdp_lkp_df.attach_dflash && sdp_lkp_df.lookup && sdp_lkp_df.spec == "lookup",
                        "R7/P1-05: clean lookup decision MUST NOT ride an unmeasured DFlash2 asset");

                q4::drafting_choice trained_win;
                trained_win.trained = true; trained_win.window = 7; trained_win.blocked = false;
                const auto sdp_tr = q4::resolve_serve_drafting_plan(
                    trained_win, false, false, /*has_dflash2=*/true, 7, 0, false, 0.5f, 1);
                require(sdp_tr.attach_dflash && sdp_tr.spec == "dflash2" && sdp_tr.window == 7,
                        "R7/P1-05: explicit trained DFlash2 choice attaches DFlash2 with matching serve spec");

                q4::drafting_request df_rq = nrq;
                df_rq.has_mtp = false;
                df_rq.has_trained = true;
                df_rq.trained_measurable = false;
                df_rq.remeasure = true;
                std::ostringstream dlog;
                const auto df_res = q4::choose_drafting(df_rq, make_bad, dlog);
                require(!df_res.trained && !df_res.mtp && !df_res.lookup && df_res.blocked,
                        "R7/P1-05: unmeasurable trained DFlash2 under --recalibrate fails closed without replacing negative");
            }

            // P1-07: cal_store_unavailable=true keeps drafting OFF for BOTH auto, explicit mtp, AND explicit lookup
            // (including when streaming or >=131072 ctx suppresses persistence!).
            for (const char * mode : {"auto", "mtp", "lookup"}) {
                q4::drafting_request urq;
                urq.mode = mode; urq.has_mtp = true;
                urq.cal_file.clear();
                urq.cal_store_unavailable = true;
                urq.cal_store_error = "cannot expand unknown user account '~no_such_user'";
                urq.backend_name = "cuda"; urq.engine = "v2.0.0";
                std::ostringstream ulog;
                const auto ud = q4::choose_drafting(urq, nullptr, ulog);
                require(!ud.trained && !ud.mtp && !ud.lookup && ud.blocked &&
                        ud.why.find("no_such_user") != std::string::npos,
                        std::string("R7/P1-07: cal_store_unavailable blocks --drafting ") + mode + " and reports invalid path");
            }
            mark_control_ran("P1-05-parallel-and-P1-07-unusable");
        }

        // (c) R4-P1-02 + P1-05: Explicit --spec 3 constrains candidate generation & cache,
        //     passes through resolve_serve_drafting_plan WITHOUT substitution;
        //     exact 1.05x threshold & --require-mtp with real baseline (try_mtp=false)!
        {
            const std::string hgpu = "ord0:cuda:0000_01_00.0:sm_120:nvidia-discrete:16g:rtx";
            const std::string hdrv = "nvidia-570/cuda-rt-12.8";
            const fs::path sp3_cal = td.path / "r6_r4p102_spec3.cal";
            q4::drafting_request rq3;
            rq3.mode = "auto"; rq3.has_mtp = true; rq3.require_mtp = true; rq3.explicit_window = 3;
            rq3.cal_file = path_u8(sp3_cal);
            rq3.model_key = "v2:r4p102spec3000000000000000000000";
            rq3.backend_name = "cuda"; rq3.engine = "v2.0.0";
            rq3.host_gpu = hgpu; rq3.host_driver = hdrv;
            rq3.max_new = 12; rq3.requests = {{10, 20, 30, 40, 50}};
            bool saw_plain_baseline = false;
            bool saw_mtp_cand = false;
            auto make_spec3 = [&](bool try_mtp) -> std::unique_ptr<q4::backend> {
                if (!try_mtp) saw_plain_baseline = true;
                else saw_mtp_cand = true;
                auto b = std::make_unique<MockDraftBackend>();
                b->sleep_ms_single_token = 5;
                b->preferred_draft_window = 3;
                b->sleep_ms_wrong_window = 20;
                return b;
            };
            std::ostringstream l3;
            const auto d3 = q4::choose_drafting(rq3, make_spec3, l3);
            const auto sdp3 = q4::resolve_serve_drafting_plan(d3, true, false, false, 0, 3, false, 0.5f, 1);
            // Verify plain baseline ran (try_mtp=false), lookup-only was excluded (exact 3 choices: off, mtp(w3), mtp+lookup(w3)),
            // width 3 won and was cached, and final serve options match!
            require(saw_plain_baseline && saw_mtp_cand && d3.mtp && d3.window == 3 &&
                    sdp3.mtp && sdp3.window == 3 && sdp3.attach_mtp_path &&
                    l3.str().find("drafting (3 choices,") != std::string::npos &&
                    l3.str().find(" lookup(w") == std::string::npos,
                    "R6/R4-P1-02/P1-05: explicit --spec 3 + --require-mtp measures plain baseline, excludes lookup-only, wins at w3, and passes w3 to serve");

            // Check that when --spec 3 is requested against a cached w4 winner, cache does NOT substitute w3!
            const fs::path nosub_cal = td.path / "r6_r4p102_nosub.cal";
            const std::string nosub_k = "v2:r4p102nosub000000000000000000000";
            q4::drafting_choice c4; c4.mtp = true; c4.window = 4;
            require(q4::cal_write(path_u8(nosub_cal), nosub_k, "cuda", "v2.0.0", c4, 60.0, 20.0, nullptr, hgpu, hdrv),
                    "R6/R4-P1-02 setup: seed cached w4 positive");
            q4::drafting_request rq_sub = rq3;
            rq_sub.cal_file = path_u8(nosub_cal);
            rq_sub.model_key = nosub_k;
            rq_sub.explicit_window = 3;
            int sub_make_calls = 0;
            auto make_sub = [&](bool) -> std::unique_ptr<q4::backend> {
                ++sub_make_calls;
                auto b = std::make_unique<MockDraftBackend>();
                b->sleep_ms_single_token = 5;
                b->preferred_draft_window = 3;
                return b;
            };
            std::ostringstream lsub;
            const auto dsub = q4::choose_drafting(rq_sub, make_sub, lsub);
            require(sub_make_calls > 0 && dsub.mtp && dsub.window == 3,
                    "R6/R4-P1-02: requesting --spec 3 remeasures instead of substituting onto cached w4 winner");

            // Final serve options for w2 and w8 winners pass exact measured window without substitution!
            q4::drafting_choice w2c; w2c.mtp = true; w2c.window = 2; w2c.min_p = 0.65f;
            q4::drafting_choice w8c; w8c.mtp = true; w8c.lookup = true; w8c.window = 8; w8c.min_p = 0.55f;
            const auto sdp2 = q4::resolve_serve_drafting_plan(w2c, true, false, false, 0, 0, false, 0.5f, 1);
            const auto sdp8 = q4::resolve_serve_drafting_plan(w8c, true, false, false, 0, 0, false, 0.5f, 1);
            require(sdp2.mtp && sdp2.window == 2 && sdp2.min_p == 0.65f && sdp2.spec == "mtp" &&
                    sdp8.mtp && sdp8.lookup && sdp8.window == 8 && sdp8.min_p == 0.55f && sdp8.spec == "mtp+lookup",
                    "R6/R4-P1-02/P2-02: final serve options faithfully reflect winning w2 and w8 + min_p");

            // When --require-mtp is set and MTP is slower than plain off -> choose_drafting returns off (NOT forced MTP)!
            const fs::path slow_cal = td.path / "r6_p105_slow_req_mtp.cal";
            q4::drafting_request rq_slow = rq3;
            rq_slow.cal_file = path_u8(slow_cal);
            rq_slow.model_key = "v2:p105slowreqmtp000000000000000000";
            rq_slow.explicit_window = 0;
            rq_slow.require_mtp = true;
            auto make_slow_mtp = [](bool try_mtp) -> std::unique_ptr<q4::backend> {
                auto b = std::make_unique<MockDraftBackend>();
                if (try_mtp) b->sleep_ms_per_append = 12; // MTP slower than plain off!
                return b;
            };
            std::ostringstream lslow;
            const auto dslow = q4::choose_drafting(rq_slow, make_slow_mtp, lslow);
            require(!dslow.mtp && !dslow.lookup,
                    "R6/P1-05: slow MTP under --require-mtp returns off (never silently forced to MTP after off wins)");

            // P2-02: Exact 1.05x gain selection boundary!
            require(!q4::draft_choice_meets_gain_threshold(104.9999, 100.0) &&
                    q4::draft_choice_meets_gain_threshold(105.0, 100.0) &&
                    q4::draft_choice_meets_gain_threshold(105.0001, 100.0) &&
                    !q4::draft_choice_meets_gain_threshold(0.0, 100.0) &&
                    !q4::draft_choice_meets_gain_threshold(std::numeric_limits<double>::quiet_NaN(), 100.0),
                    "R7/P2-02: exact 1.05x selection boundary verified (104.9999 < 105.0 <= 105.0)");

            // R7-P1-03: Native serve preserves an independently selected `lookup` winner (both on a
            // deterministic MEASURED win AND on a subsequent CACHE HIT) when a trained DFlash2 asset
            // is supplied (`has_trained=true, trained_measurable=false`) and skipped (`trained=false`)!
            // Verifies final `serve_options` (`so.draft.lookup`, `so.draft.window`, `so.spec`, `so.mtp`,
            // `so.extra_drafters`) AND live advertised `INFO` lines from `serve_info_lines` + `serve_session`!
            {
                const fs::path lkp_cal = td.path / "r8_r7p103_lookup_win_with_dflash.cal";
                const std::string lkp_key = "v2:r7p103lookupdflash00000000000000";
                q4::drafting_request lrq;
                lrq.mode               = "auto";
                lrq.has_mtp            = false;
                lrq.has_trained        = true;
                lrq.trained_measurable = false;
                lrq.cal_file           = path_u8(lkp_cal);
                lrq.model_key          = lkp_key;
                lrq.backend_name       = "cuda";
                lrq.engine             = "v2.0.0";
                lrq.host_gpu           = hgpu;
                lrq.host_driver        = hdrv;
                lrq.max_new            = 16;
                lrq.requests           = {{10, 11, 12, 13, 10, 11, 12, 13, 10, 11, 12, 13}};

                int lkp_make_calls = 0;
                auto make_lkp_be = [&](bool) -> std::unique_ptr<q4::backend> {
                    ++lkp_make_calls;
                    auto b = std::make_unique<MockDraftBackend>();
                    b->binfo.mtp            = false;
                    b->repeat_prompt_cycle  = true;
                    b->sleep_ms_single_token = 5;
                    return b;
                };

                // (1) Measured win: lookup wins cleanly over single-token off while trained=false!
                std::ostringstream llog1;
                const auto dc_meas = q4::choose_drafting(lrq, make_lkp_be, llog1);
                require(lkp_make_calls > 0 && dc_meas.lookup && !dc_meas.trained && !dc_meas.mtp && !dc_meas.blocked &&
                        dc_meas.window >= 2,
                        "R8/R7-P1-03: measured auto with unmeasured trained asset selects clean lookup winner (w=" +
                            std::to_string(dc_meas.window) + ")");

                auto verify_serve_advertises_lookup = [&](const q4::drafting_choice & dc, const std::string & tag) {
                    const auto sdp = q4::resolve_serve_drafting_plan(
                        dc, /*backend_has_mtp=*/false, /*backend_has_native_spec=*/false,
                        /*has_dflash2=*/true, /*dflash2_max_draft_tokens=*/7,
                        /*explicit_window=*/0, /*min_p_given=*/false, 0.5f, 1);
                    q4::serve_options so;
                    q4::apply_serve_drafting_plan(sdp, /*draft_floor_given=*/false, 0.0f,
                                                  so.spec, so.mtp, so.draft);
                    // Simulate native serve path: trained attachment skipped because !sdp.attach_dflash,
                    // leaving so.draft.lookup, so.draft.window, and so.spec intact!
                    require(!sdp.attach_dflash && so.draft.lookup && !so.draft.mtp && !so.mtp &&
                            so.draft.window == dc.window && so.spec == "lookup" && so.extra_drafters.empty(),
                            "R8/R7-P1-03 (" + tag + "): final serve_options preserves lookup winner, window=" +
                                std::to_string(so.draft.window) + ", and spec=lookup");
                    auto sbe = make_lkp_be(false);
                    const auto info_lines = q4::serve_info_lines(*sbe, so);
                    std::string all_info;
                    for (const auto & ln : info_lines) all_info += ln + "\n";
                    std::istringstream sin("QUIT\n");
                    std::ostringstream sout, slog;
                    q4::serve_session sess(*sbe, so, sin, sout, slog);
                    const int s_rc = sess.run();
                    const std::string live_out = sout.str();
                    require(s_rc == 0 &&
                            all_info.find("spec=lookup") != std::string::npos &&
                            all_info.find("lookup=1") != std::string::npos &&
                            all_info.find("mtp=0") != std::string::npos &&
                            live_out.find("spec=lookup") != std::string::npos &&
                            live_out.find("lookup=1") != std::string::npos &&
                            live_out.find("READY ") != std::string::npos,
                            "R8/R7-P1-03 (" + tag + "): live serve_session advertises INFO spec=lookup lookup=1 mtp=0");
                };

                verify_serve_advertises_lookup(dc_meas, "measured_win");

                // (2) Subsequent cache hit (ZERO make_lkp_be calls!): preserves exact lookup winner & advertised mode!
                const int calls_before_hit = lkp_make_calls;
                std::ostringstream llog2;
                const auto dc_hit = q4::choose_drafting(lrq, make_lkp_be, llog2);
                require(lkp_make_calls == calls_before_hit && dc_hit.lookup && !dc_hit.trained &&
                        !dc_hit.mtp && !dc_hit.blocked && dc_hit.window == dc_meas.window,
                        "R8/R7-P1-03: cache hit reuses lookup winner (w=" + std::to_string(dc_hit.window) + ") without remeasuring");
                verify_serve_advertises_lookup(dc_hit, "cache_hit");
                mark_control_ran("R7-P1-03-serve-lookup-winner");
            }

            // R7-P1-02 R9: One-shot `run_ids` returns actual drafting source used alongside statistics,
            // so IK2 native GGUF DSpark (where `bi.mtp == false` and ordinary draft flags are clear)
            // reports `drafting (dspark)` rather than `drafting (off)`!
            {
                MockDraftBackend dspark_be;
                dspark_be.binfo.name = "cuda";
                dspark_be.binfo.mtp  = false;
                dspark_be.enable_native_spec = true;
                q4::ids_run_options io;
                io.ids       = {1, 2, 3, 4};
                io.n_predict = 4;
                // Ordinary drafting flags clear (exact IK2 GGUF DSpark one-shot path where bi.mtp == false!)
                io.trained      = nullptr;
                io.draft.mtp    = false;
                io.draft.lookup = false;
                const q4::ids_run_result r = q4::run_ids(dspark_be, io);
                const std::string stats_line = q4::format_oneshot_draft_stats_line(
                    r.draft_source == q4::oneshot_draft_source::dflash2 ||
                        r.draft_source == q4::oneshot_draft_source::dflash2_lookup,
                    r.draft_source == q4::oneshot_draft_source::mtp ||
                        r.draft_source == q4::oneshot_draft_source::mtp_lookup,
                    r.draft_source == q4::oneshot_draft_source::lookup ||
                        r.draft_source == q4::oneshot_draft_source::mtp_lookup ||
                        r.draft_source == q4::oneshot_draft_source::dflash2_lookup,
                    r.draft_stats,
                    r.draft_source == q4::oneshot_draft_source::dspark);
                require(r.draft_source == q4::oneshot_draft_source::dspark &&
                        !r.draft_stats.empty() &&
                        stats_line.find("maya-core: drafting (dspark): DP kept=3") == 0 &&
                        stats_line.find("drafting (off)") == std::string::npos,
                        "R9/R7-P1-02: one-shot native GGUF DSpark (bi.mtp==false) reports drafting (dspark), never off: " +
                            stats_line);
                // Verify formatter across native-spec, lookup, mtp, mtp+lookup, dflash2, and dflash2+lookup:
                const std::string f_ds  = q4::format_oneshot_draft_stats_line(false, false, false, "DP k=1", true);
                const std::string f_dsl = q4::format_oneshot_draft_stats_line(false, false, true,  "DP k=1", true);
                const std::string f_df  = q4::format_oneshot_draft_stats_line(true,  false, false, "DP k=1", false);
                const std::string f_dfl = q4::format_oneshot_draft_stats_line(true,  false, true,  "DP k=1", false);
                const std::string f_lkp = q4::format_oneshot_draft_stats_line(false, false, true,  "DP k=1", false);
                const std::string f_mtp = q4::format_oneshot_draft_stats_line(false, true,  false, "DP k=1", false);
                require(f_ds == "maya-core: drafting (dspark): DP k=1" &&
                        f_dsl == "maya-core: drafting (dspark+lookup): DP k=1" &&
                        f_df == "dflash2: DP k=1" &&
                        f_dfl == "dflash2+lookup: DP k=1" &&
                        f_lkp == "maya-core: drafting (lookup): DP k=1" &&
                        f_mtp == "maya-core: drafting (mtp): DP k=1",
                        "R9/R7-P1-02: oneshot draft stats formatter accurately formats dspark, dspark+lookup, dflash2, lookup, and mtp");
                mark_control_ran("R7-P1-02-dspark-oneshot-source");
            }
            mark_control_ran("R4-P1-02-spec-override-and-serve-opts");
        }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 0 && argv && argv[0]) {
        g_self_exe_path = argv[0];
    }
    if (argc >= 5 && std::string(argv[1]) == "--p5b-cal-writer-lock-helper") {
        const std::string cal_f = argv[2];
        const std::string st_f  = argv[3];
        const std::string acq_f = argv[4];
        write_bytes(path_from_utf8(st_f), "trying");
        q4::cal_file_lock wlk(cal_f, /*for_write=*/true);
        if (wlk.ok()) write_bytes(path_from_utf8(acq_f), "acquired");
        return wlk.ok() ? 0 : 1;
    }
    // Helper mode for newly executed independent reader verification (P1-05, P1-06, P2-02):
    // --p5b-cal-reader-helper <cal_file> <model_key> <backend> <engine> <host_gpu> <host_driver> <want_status> [want_neg_substr]
    if (argc >= 8 && std::string(argv[1]) == "--p5b-cal-reader-helper") {
        const std::string cal_f   = argv[2];
        const std::string mkey    = argv[3];
        const std::string backend = argv[4];
        const std::string engine  = argv[5];
        const std::string hgpu    = argv[6];
        const std::string hdrv    = argv[7];
        const std::string want    = (argc >= 9) ? std::string(argv[8]) : std::string("verified_negative");
        const std::string sub     = (argc >= 10) ? std::string(argv[9]) : std::string();
        q4::drafting_choice out;
        std::string warn;
        const auto st = q4::cal_read_status(cal_f, mkey, backend, engine, out, &warn, hgpu, hdrv);
        // P1-05 R9: Also query `cal_get(..., "drafting", ...)` and verify strict committed-record agreement!
        q4::cal_record grec;
        std::string gwarn;
        const bool gfound = q4::cal_get(cal_f, "drafting", mkey, backend, engine, grec, &gwarn, hgpu, hdrv);
        auto check_fields_spec = [&](const std::string & spec) -> bool {
            size_t p = 0;
            while (p < spec.size()) {
                const size_t c = spec.find(',', p);
                const std::string kv = (c == std::string::npos) ? spec.substr(p) : spec.substr(p, c - p);
                const size_t eq = kv.find('=');
                if (eq == std::string::npos) return false;
                const std::string k = kv.substr(0, eq);
                const std::string v = kv.substr(eq + 1);
                bool ok_f = false;
                if (k == "choice") ok_f = (std::string(out.name()) == v);
                else if (k == "mtp") ok_f = ((out.mtp ? "1" : "0") == v);
                else if (k == "lookup") ok_f = ((out.lookup ? "1" : "0") == v);
                else if (k == "trained") ok_f = ((out.trained ? "1" : "0") == v);
                else if (k == "window") ok_f = (std::to_string(out.window) == v);
                else if (k == "min_p") ok_f = (std::fabs(out.min_p - std::stof(v)) < 1e-4f);
                if (!ok_f) return false;
                if (c == std::string::npos) break;
                p = c + 1;
            }
            return true;
        };
        bool agree_ok = false;
        if (st == q4::cal_lookup_status::verified_positive) {
            int64_t gw = 0;
            double gp = 0.0;
            const bool gw_ok = !grec.find("spec_window") || (grec.integer("spec_window", gw) && gw == out.window);
            const bool gp_ok = !grec.find("spec_min_p") || (grec.number("spec_min_p", gp) && std::fabs(gp - out.min_p) < 1e-4);
            agree_ok = gfound && grec.str("choice") == out.name() && gw_ok && gp_ok;
        } else if (st == q4::cal_lookup_status::verified_negative) {
            agree_ok = gfound && grec.str("choice") == "off" &&
                       (grec.str("negative") == "1" || grec.str("reason") == "mismatch");
        } else {
            agree_ok = !gfound;
        }
        if (!agree_ok) {
            std::fprintf(stderr, "reader-helper: cal_read_status(%d) disagreed with cal_get(found=%d, choice=%s, neg=%s)\n",
                         static_cast<int>(st), gfound ? 1 : 0, grec.str("choice").c_str(), grec.str("negative").c_str());
        }
        bool st_ok = false;
        bool sub_ok = true;
        if (want == "agree_prior_or_committed") {
            const size_t sep = sub.find(';');
            const std::string p1 = (sep == std::string::npos) ? sub : sub.substr(0, sep);
            const std::string p2 = (sep == std::string::npos) ? std::string() : sub.substr(sep + 1u);
            auto match_branch = [&](const std::string & br) -> bool {
                if (br == "prior_neg") return st == q4::cal_lookup_status::verified_negative;
                if (br.rfind("prior_pos:", 0) == 0) {
                    return st == q4::cal_lookup_status::verified_positive && check_fields_spec(br.substr(10));
                }
                if (br.rfind("committed_pos:", 0) == 0) {
                    return st == q4::cal_lookup_status::verified_positive && check_fields_spec(br.substr(14));
                }
                return false;
            };
            st_ok = match_branch(p1) || (!p2.empty() && match_branch(p2));
        } else {
            if (want == "verified_negative") {
                st_ok = (st == q4::cal_lookup_status::verified_negative);
            } else if (want == "uncertain_corrupt") {
                st_ok = (st == q4::cal_lookup_status::uncertain_corrupt);
            } else if (want == "blocked_not_positive") {
                st_ok = (st == q4::cal_lookup_status::verified_negative ||
                         st == q4::cal_lookup_status::uncertain_corrupt);
            } else if (want == "verified_positive") {
                st_ok = (st == q4::cal_lookup_status::verified_positive);
            } else if (want == "miss") {
                st_ok = (st == q4::cal_lookup_status::miss);
            }
            if (!sub.empty()) {
                if (sub.rfind("fields:", 0) == 0) {
                    sub_ok = check_fields_spec(sub.substr(7));
                    if (!sub_ok) {
                        std::fprintf(stderr, "reader-helper: field mismatch for %s (got choice=%s mtp=%d lookup=%d trained=%d window=%d min_p=%.4f)\n",
                                     sub.c_str(), out.name(), out.mtp ? 1 : 0, out.lookup ? 1 : 0,
                                     out.trained ? 1 : 0, out.window, out.min_p);
                    }
                } else {
                    const std::string neg_txt = read_all_bytes(path_from_utf8(cal_f + ".neg"));
                    sub_ok = (neg_txt.find(sub) != std::string::npos);
                    if (!sub_ok) {
                        std::fprintf(stderr, "reader-helper: missing '%s' in sidecar (%s)\n", sub.c_str(), neg_txt.c_str());
                    }
                }
            }
        }
        if (!st_ok) {
            std::fprintf(stderr, "reader-helper: status=%d want=%s warn=%s\n",
                         static_cast<int>(st), want.c_str(), warn.c_str());
        }
        return (st_ok && sub_ok && agree_ok) ? 0 : 1;
    }

    test_h1_catalogue_and_identity();
    test_h2_module_check_and_backend_probe();
    test_h3_path_bound_shard_proof();
    test_h4_and_c1_calibration();
    test_r6_all_20_finding_controls();

    // Phase 6 Hotfix 1 regression controls:
    //   1. Fast startup under proof_kind::local_unapproved (0 full-file SHA-256 passes on a 256 MiB
    //      local model + 256 MiB EXL3 dir with unrelated recursive subdir & top-level stray file;
    //      approved manifest hashes exact 1x on launch with 0 redundant re-hashes in open_revalidated_module_backend).
    //   2. Qwen4-MoE 1D flattened blk.0.hc_attn_norm.weight of width embd * hc accepted while wrong width fails.
    {
        TempDir h1_td("p6_hotfix1");
        std::error_code h1_ec;

        // (a) 256 MiB local GGUF opens in milliseconds with 0 full-file SHA-256 passes under local_unapproved.
#if !defined(_WIN32)
        {
            const fs::path big_dir = h1_td.path / "fast_256m_gguf";
            fs::create_directories(big_dir, h1_ec);
            const fs::path big_p = big_dir / "hy4_256m.gguf";
            maya_test_prod::write_compact_prod_model_gguf(path_u8(big_p), "hy4", 32u);
            constexpr uint64_t k256M = 256ull * 1024ull * 1024ull;
            {
                const int fd = ::open(path_u8(big_p).c_str(), O_RDWR);
                require(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(k256M)) == 0,
                        "P6-HF1 setup: extend local hy4 model to 256 MiB");
                ::close(fd);
            }
            q4::check::reset_verified_io_counters();
            const auto t0 = std::chrono::steady_clock::now();
            const auto v_fast = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_model_files(path_u8(big_p), {}, "", "", ""));
            require(v_fast->ok && v_fast->kind == q4::h3::proof_kind::local_unapproved,
                    "P6-HF1: 256 MiB local_unapproved model verifies via metadata: " + v_fast->error);
            auto bun = q4::gguf_model_file::open_verified_bundle(v_fast, false, false, /*already_just_verified=*/true);
            maya::exec::module_backend_options mopt;
            mopt.model_path = path_u8(big_p);
            mopt.backend_name = "cpu";
            mopt.n_ctx = 64;
            mopt.n_seq_max = 1;
            auto be = maya::exec::open_revalidated_module_backend(*v_fast, mopt);
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            const uint64_t hashed = q4::check::verified_hash_bytes_total();
            const uint64_t snap_hashed = q4::check::verified_snapshot_hash_bytes_total();
            const std::string dig = maya::exec::compute_verified_set_model_digest(*v_fast);
            const std::string ssk = maya::exec::compute_verified_saved_state_identity(*v_fast, false);
            require(bun.model && be && hashed == 0u && snap_hashed == 0u && ms < 2000.0 &&
                    dig.size() == 64u && ssk.size() == 64u,
                    "P6-HF1: 256 MiB local_unapproved open completes in ms with 0 SHA-256 bytes (ms=" +
                        std::to_string(ms) + ", hashed=" + std::to_string(hashed) + ")");
            be.reset();
            bun.model.reset();
            fs::remove(big_p, h1_ec);
        }

        // (b) EXL3 dir with 256 MiB safetensors shard + unrelated 256 MiB subdir + unrelated stray file:
        //     0 SHA-256 bytes, unrelated subdir/stray excluded, fast open!
        {
            const fs::path ex_big = h1_td.path / "fast_256m_exl3";
            write_mini_ds4_exl3_dir(ex_big, 1u);
            const fs::path st_p = ex_big / "model.safetensors";
            constexpr uint64_t k256M = 256ull * 1024ull * 1024ull;
            {
                const int fd = ::open(path_u8(st_p).c_str(), O_RDWR);
                require(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(k256M)) == 0,
                        "P6-HF1 setup: extend safetensors shard to 256 MiB");
                ::close(fd);
            }
            fs::create_directories(ex_big / "engram", h1_ec);
            const fs::path sub_junk = ex_big / "engram" / "huge_unrelated.bin";
            const fs::path top_junk = ex_big / "stray_unrelated.bin";
            write_bytes(sub_junk, "JUNK");
            write_bytes(top_junk, "JUNK");
            for (const fs::path & jp : {sub_junk, top_junk}) {
                const int fd = ::open(path_u8(jp).c_str(), O_RDWR);
                require(fd >= 0 && ::ftruncate(fd, static_cast<off_t>(k256M)) == 0,
                        "P6-HF1 setup: extend unrelated file to 256 MiB");
                ::close(fd);
            }
            q4::check::reset_verified_io_counters();
            const auto t0 = std::chrono::steady_clock::now();
            const auto v_ex = std::make_shared<q4::check::verified_shard_set>(
                q4::check::verify_local_container_files(path_u8(ex_big), "", "", "", ""));
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            const uint64_t hashed = q4::check::verified_hash_bytes_total();
            bool saw_junk = false;
            for (const auto & m : v_ex->members) {
                if (m.rel_path.find("huge_unrelated") != std::string::npos ||
                    m.rel_path.find("stray_unrelated") != std::string::npos) {
                    saw_junk = true;
                }
            }
            require(v_ex->ok && !saw_junk && hashed == 0u && ms < 1000.0,
                    "P6-HF1: 256 MiB EXL3 container skips unrelated subdir/stray files with 0 SHA-256 bytes (ms=" +
                        std::to_string(ms) + ", hashed=" + std::to_string(hashed) + ")");
            fs::remove_all(ex_big, h1_ec);
        }
#endif

        // (c) Approved manifest (verify_rooted_shard_set) + open_revalidated_module_backend hashes exact 1x bytes
        //     total on launch (0 redundant re-hashes), while explicit rehash_content=true catches 1-byte tamper!
        {
            const fs::path ap_dir = h1_td.path / "p6_approved_1x";
            fs::create_directories(ap_dir, h1_ec);
            const fs::path ap_m = ap_dir / "hy4_app.gguf";
            maya_test_prod::write_compact_prod_model_gguf(path_u8(ap_m), "hy4", 32u);
            const std::string ap_bytes = read_all_bytes(ap_m);
            const std::string ap_sha = q4::check::sha256_hex(ap_bytes.data(), ap_bytes.size());
            q4::check::shard_set_spec aspec;
            aspec.model_root = path_u8(ap_dir);
            aspec.model_id = "hy4";
            aspec.approved_revision = "rev-p6-1x";
            aspec.release_choice_id = "Q4";
            aspec.require_exact_size = true;
            aspec.members = {
                {"hy4_app.gguf", ap_bytes.size(), true, {ap_sha}, 0, 0, "model", "", "Q4", "rev-p6-1x", true},
            };
            q4::check::reset_verified_io_counters();
            const auto v_app = q4::check::verify_rooted_shard_set(aspec);
            const uint64_t h_after_verify = q4::check::verified_hash_bytes_total();
            maya::exec::module_backend_options mopt;
            mopt.model_path = path_u8(ap_m);
            mopt.backend_name = "cpu";
            mopt.n_ctx = 64;
            mopt.n_seq_max = 1;
            auto be_app = maya::exec::open_revalidated_module_backend(v_app, mopt);
            const uint64_t h_after_open = q4::check::verified_hash_bytes_total();
            require(v_app.ok && be_app && h_after_verify == ap_bytes.size() && h_after_open == ap_bytes.size(),
                    "P6-HF1: approved launch hashes exact 1x bytes total (no 2x redundant re-hashes in open_revalidated_module_backend)");
            be_app.reset();
#if !defined(_WIN32)
            // Explicit rehash_content=true still catches an in-place 1-byte mutation!
            {
                const int wfd = ::open(path_u8(ap_m).c_str(), O_RDWR);
                require(wfd >= 0, "P6-HF1: open approved file for tamper test");
                unsigned char b0 = 0;
                require(::pread(wfd, &b0, 1, static_cast<off_t>(ap_bytes.size() - 1u)) == 1, "P6-HF1: pread tail");
                b0 ^= 0xFFu;
                require(::pwrite(wfd, &b0, 1, static_cast<off_t>(ap_bytes.size() - 1u)) == 1, "P6-HF1: pwrite tail");
                ::close(wfd);
            }
            std::string terr;
            require(!q4::check::revalidate_verified_shard_set(v_app, terr, /*rehash_content=*/true),
                    "P6-HF1: explicit revalidate_verified_shard_set(rehash_content=true) catches 1-byte tamper");
#endif
        }

        // (d) Fix 2: Qwen4-MoE 1D flattened blk.0.hc_attn_norm.weight with width embd * hc accepted;
        //     mismatched width rejected.
        {
            auto make_flat_q4 = [&](const fs::path & dst, int64_t norm_w) {
                MiniGguf g;
                g.add_str("general.architecture", "qwen4exp");
                g.add_str("general.name", "Qwen4-35B-A3B");
                g.add_u32("qwen4exp.block_count", 2);
                g.add_u32("qwen4exp.embedding_length", 64);
                g.add_u32("qwen4exp.attention.head_count", 4);
                g.add_u32("qwen4exp.expert_count", 8);
                g.add_u32("qwen4exp.hyper_connection.count", 4);
                g.add_str("tokenizer.ggml.pre", "qwen4");
                g.add_f32("token_embd.weight", {64, 4});
                g.add_f32("blk.0.hc_attn_norm.weight", {norm_w});
                g.add_f32("blk.1.hc_attn_norm.weight", {norm_w});
                g.write(dst);
            };
            const fs::path ok_flat = h1_td.path / "q4_flat_norm_ok.gguf";
            const fs::path bad_flat = h1_td.path / "q4_flat_norm_bad.gguf";
            make_flat_q4(ok_flat, 64 * 4);
            make_flat_q4(bad_flat, 64 * 4 + 1);
            auto gf_ok = q4::gguf_model_file::open({path_u8(ok_flat)});
            auto gf_bad = q4::gguf_model_file::open({path_u8(bad_flat)});
            const auto id_ok = maya::exec::verify_production_model_identity(*gf_ok, "qwen4moe");
            const auto id_bad = maya::exec::verify_production_model_identity(*gf_bad, "qwen4moe");
            require(id_ok.ok && id_ok.module_id == "qwen4moe",
                    "P6-HF1 Fix 2: 1D flattened blk.0.hc_attn_norm.weight (embd * hc) accepted: " + id_ok.error);
            require(!id_bad.ok && id_bad.error.find("disagrees with embedding_length") != std::string::npos,
                    "P6-HF1 Fix 2: wrong 1D blk.0.hc_attn_norm.weight width rejected");
        }
        mark_control_ran("P6-HF1-fast-startup-and-flat-norm");
    }

    // Phase 6 Hotfix 2: Regression tests for F3(d) hy4-expert-helper split=[...] parsing
    // and F5 external companion drafter validation + traversal/symlink/corrupt/alias rejection.
    {
        TempDir h2_td("p6_hf2");
        std::error_code h2_ec;

        // (a) F3(d): Nested hy4-expert-helper split=[...] summary parsing + device agreement
        {
            maya::exec::EffectiveExecutionPlan planned;
            planned.backend        = "hip";
            planned.gpu_count      = 2;
            planned.n_ctx          = 4096;
            planned.kv_resident    = 0;
            planned.kv_tail_tokens = 0;
            planned.kv_k_type      = "f16";
            planned.kv_v_type      = "f16";
            planned.kv_explicit    = true;
            planned.batch_seq_max  = 1;
            planned.prefill_ubatch = 0;
            planned.loaded_runtime = "hip-rocm7";
            maya::exec::CalibrationDeviceIdentity d0;
            d0.index = 0; d0.backend = "hip"; d0.physical_id = "0000:c4:00.0";
            d0.name = "AMD Radeon Graphics"; d0.arch = "gfx1151"; d0.mem_total = 180ull << 30;
            maya::exec::CalibrationDeviceIdentity d1;
            d1.index = 1; d1.backend = "hip"; d1.physical_id = "0000:03:00.0";
            d1.name = "AMD Radeon RX 7900 XTX"; d1.arch = "gfx1100"; d1.mem_total = 24ull << 30;
            planned.devices = {d0, d1};

            q4::backend_info bi{};
            bi.name = "hip";
            bi.gpus = 2;
            bi.n_ctx = 4096;
            bi.n_seq_max = 1;
            bi.kv_type = "f16";
            bi.mtp = true;
            bi.description =
                "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
                "[devs=[0,1] split=[hy4-expert-helper(lead=gpu1[42L dense+kv+hot-exp,879GB/s],helper=gpu0[cold-exp,248GB/s])] exec=gpu]";
            q4::backend_vram v0{}; v0.dev = 0; v0.pci = "0000:c4:00.0"; v0.total = 180ull << 30; v0.layer_a = 0; v0.layer_b = 42;
            q4::backend_vram v1{}; v1.dev = 1; v1.pci = "0000:03:00.0"; v1.total = 24ull << 30;  v1.layer_a = 0; v1.layer_b = 42;
            bi.vram = {v0, v1};

            std::string why;
            // With empty VRAM + physical IDs present (live 2-GPU hy4 module_backend),
            // hy4-expert-helper MUST NOT fail with mismatch/unbalanced-parens; it classifies as
            // missing_evidence (safe: declines exact cache reuse while allowing explicit serve drafting).
            q4::backend_info bi_novram = bi;
            bi_novram.vram.clear();
            const auto obs_novram = maya::exec::extract_observed_execution_plan(bi_novram, "hip-rocm7", 0, 0, true);
            const auto out_novram = maya::exec::reconcile_execution_plans_ex(planned, obs_novram, why);
            require(out_novram == maya::exec::PlanReconcileOutcome::missing_evidence,
                    "P6-HF2 F3(d): empty-VRAM hy4-expert-helper with physical IDs returns missing_evidence (not mismatch): " + why);

            // Empty-VRAM module_backend summary path with no-ID plan reconciles as exact_match!
            auto p_nopci = planned;
            p_nopci.devices[0].physical_id.clear();
            p_nopci.devices[1].physical_id.clear();
            why.clear();
            const bool ok_novram_nopci = maya::exec::reconcile_execution_plans(p_nopci, obs_novram, why);
            require(ok_novram_nopci,
                    "P6-HF2 F3(d): empty-VRAM nested hy4-expert-helper split=[...] reconciles on no-ID plan: " + why);

            // Exact live 2-GPU hy4-expert-helper summary format where devs=[1] lists only the lead GPU
            // while split=[hy4-expert-helper(lead=gpu1[...],helper=gpu0[...])] lists both lead and helper.
            q4::backend_info bi_lead_only = bi_novram;
            bi_lead_only.description =
                "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
                "[hy4-expert-helper(lead=gpu1[42L dense+kv+hot-exp,880GB/s],helper=gpu0[cold-exp,238GB/s]) "
                "devs=[1] allreduce=none head_tp=off(heterogeneous) "
                "split=[hy4-expert-helper(lead=gpu1[42L dense+kv+hot-exp,880GB/s],helper=gpu0[cold-exp,238GB/s])] "
                "exec=hy4-expert-helper]";
            std::string why_lead_only;
            const auto obs_lead_only = maya::exec::extract_observed_execution_plan(bi_lead_only, "hip-rocm7", 0, 0, true);
            require(maya::exec::reconcile_execution_plans(p_nopci, obs_lead_only, why_lead_only),
                    "P6-HF2 F3(d): lead-only devs=[1] hy4-expert-helper summary reconciles cleanly: " + why_lead_only);

            // Populated VRAM path with matching layer_counts reconciles as exact_match!
            auto p_vram = planned;
            p_vram.layer_counts = {42, 42};
            why.clear();
            const auto obs_vram = maya::exec::extract_observed_execution_plan(bi, "hip-rocm7", 0, 0, true);
            const bool ok_vram = maya::exec::reconcile_execution_plans(p_vram, obs_vram, why);
            require(ok_vram,
                    "P6-HF2 F3(d): populated-VRAM hy4-expert-helper reconciles cleanly: " + why);

            // Mismatched device set in hy4-expert-helper MUST still fail closed as mismatch!
            q4::backend_info bi_bad_dev = bi_novram;
            bi_bad_dev.description =
                "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
                "[devs=[0,1] split=[hy4-expert-helper(lead=gpu2[42L dense+kv+hot-exp],helper=gpu0[cold-exp])] exec=gpu]";
            std::string why_bad_dev;
            const auto obs_bad_dev = maya::exec::extract_observed_execution_plan(bi_bad_dev, "hip-rocm7", 0, 0, true);
            const auto out_bad_dev = maya::exec::reconcile_execution_plans_ex(p_nopci, obs_bad_dev, why_bad_dev);
            require(out_bad_dev == maya::exec::PlanReconcileOutcome::mismatch,
                    "P6-HF2 F3(d): mismatched device set in hy4-expert-helper split=[...] rejected as mismatch");

            // Unbalanced bracket/paren inside split=[...] MUST still fail closed as mismatch!
            q4::backend_info bi_unbal = bi_novram;
            bi_unbal.description =
                "module hy4 (hy_v4_flash, 42 layers) on 2 hip GPUs "
                "[devs=[0,1] split=[hy4-expert-helper(lead=gpu1[42L,helper=gpu0[cold-exp])] exec=gpu]";
            std::string why_unbal;
            const auto obs_unbal = maya::exec::extract_observed_execution_plan(bi_unbal, "hip-rocm7", 0, 0, true);
            const auto out_unbal = maya::exec::reconcile_execution_plans_ex(p_nopci, obs_unbal, why_unbal);
            require(out_unbal == maya::exec::PlanReconcileOutcome::mismatch,
                    "P6-HF2 F3(d): unbalanced brackets in split=[...] still rejected as mismatch");
        }

        // (b) F5: Explicit external companion drafters (--dspark / --draft-model / --mtp) outside model root
        {
            const fs::path trunk_dir = h2_td.path / "trunk_model";
            const fs::path ext_dir   = h2_td.path / "external_drafters";
            fs::create_directories(trunk_dir, h2_ec);
            fs::create_directories(ext_dir, h2_ec);

            MiniGguf trunk;
            trunk.add_str("general.architecture", "inkling2");
            trunk.add_str("general.name", "Inkling-2-Mini");
            trunk.add_u32("inkling2.block_count", 2);
            trunk.add_u32("inkling2.embedding_length", 64);
            trunk.add_f32("token_embd.weight", {64, 4});
            const fs::path trunk_p = trunk_dir / "Inkling-2-Mini.gguf";
            trunk.write(trunk_p);

            MiniGguf ext_dspark;
            ext_dspark.add_str("general.architecture", "dflash");
            ext_dspark.add_str("general.name", "dspark-test");
            ext_dspark.add_u32("dflash.block_count", 2);
            ext_dspark.add_u32("dflash.embedding_length", 64);
            ext_dspark.add_f32("blk.0.attn_norm.weight", {64});
            const fs::path ext_dspark_p = ext_dir / "dspark-Inkling-2-Mini-Q8_0.gguf";
            ext_dspark.write(ext_dspark_p);

            MiniGguf ext_mtp;
            ext_mtp.add_str("general.architecture", "qwen4exp");
            ext_mtp.add_str("general.name", "mtp-test");
            ext_mtp.add_u32("qwen4exp.block_count", 3);
            ext_mtp.add_u32("qwen4exp.nextn_predict_layers", 1);
            ext_mtp.add_u32("qwen4exp.embedding_length", 64);
            ext_mtp.add_f32("blk.2.nextn.eh_proj.weight", {128, 64});
            const fs::path ext_mtp_p = ext_dir / "mtp-Qwen4-Q8_0.gguf";
            ext_mtp.write(ext_mtp_p);

            // Valid sibling/external GGUF drafter + external MTP accepted and revalidated!
            const auto v_ext_ok = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", path_u8(ext_mtp_p), "", "", "", path_u8(ext_dspark_p));
            require(v_ext_ok.ok, "P6-HF2 F5: valid external GGUF drafter + MTP accepted: " + v_ext_ok.error);
            std::string reval_err;
            require(q4::check::revalidate_verified_shard_set(v_ext_ok, reval_err, /*rehash_content=*/false),
                    "P6-HF2 F5: revalidate_verified_shard_set succeeds with external drafters: " + reval_err);
            bool saw_ext_drafter = false, saw_ext_mtp = false;
            for (const auto & m : v_ext_ok.members) {
                if (m.role == "drafter" && !m.external_root.empty()) saw_ext_drafter = true;
                if (m.role == "mtp" && !m.external_root.empty()) saw_ext_mtp = true;
            }
            require(saw_ext_drafter && saw_ext_mtp,
                    "P6-HF2 F5: external drafter and MTP members record their own external_root");

            // Valid external DSpark XS2 (.json + .bin pair in external directory) accepted!
            const fs::path xs2_json = ext_dir / "dspark-xs2.json";
            const fs::path xs2_bin  = ext_dir / "dspark-xs2.bin";
            write_bytes(xs2_json, "{\"config\":{\"dspark_block_size\":4},\"tensors\":[]}\n");
            write_bytes(xs2_bin, std::string(64, '\0'));
            const auto v_xs2_ok = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", "", "", "", path_u8(xs2_json));
            bool saw_xs2_aux = false;
            for (const auto & m : v_xs2_ok.members) {
                if (m.role == "drafter_aux" && !m.external_root.empty()) saw_xs2_aux = true;
            }
            require(v_xs2_ok.ok && saw_xs2_aux,
                    "P6-HF2 F5: valid external DSpark XS2 .json+.bin pair pinned via own parent root: " + v_xs2_ok.error);

            // Relative-path '..' traversal in external drafter path MUST be rejected!
            const std::string trav_path = path_u8(trunk_dir) + "/../external_drafters/dspark-Inkling-2-Mini-Q8_0.gguf";
            const auto v_trav = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", "", "", "", trav_path);
            require(!v_trav.ok, "P6-HF2 F5: '..' traversal segment in external drafter path rejected");

            // Non-GGUF corrupt external drafter MUST be rejected!
            const fs::path bad_gguf = ext_dir / "corrupt-drafter.gguf";
            write_bytes(bad_gguf, "NOT_A_GGUF_FILE_PAYLOAD");
            const auto v_corrupt = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", "", "", "", path_u8(bad_gguf));
            require(!v_corrupt.ok, "P6-HF2 F5: corrupt non-GGUF external drafter rejected");

            // Non-PLE GGUF passed as external --ple MUST be rejected by strict PLE format validation!
            const auto v_ext_ple = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, path_u8(ext_dspark_p), "", "", "", "", "");
            require(!v_ext_ple.ok, "P6-HF2 F5: non-PLE GGUF passed as external --ple rejected");

            // Valid external --mmproj (CLIP projector GGUF) and valid external --ple
            // (1-tensor per_layer_token_embd.weight GGUF) outside trunk directory MUST be accepted
            // against their own rooted parent directories and open cleanly via open_verified_bundle!
            MiniGguf ext_mmproj;
            ext_mmproj.add_str("general.architecture", "clip");
            ext_mmproj.add_str("general.name", "mmproj-test");
            ext_mmproj.add_f32("v.patch_embd.weight", {16, 16});
            const fs::path ext_mmproj_p = ext_dir / "mmproj-test.gguf";
            ext_mmproj.write(ext_mmproj_p);

            MiniGguf ext_ple_ok;
            ext_ple_ok.add_str("general.architecture", "qwen4exp");
            ext_ple_ok.add_str("general.name", "ple-test");
            ext_ple_ok.add_f32("per_layer_token_embd.weight", {64, 8});
            const fs::path ext_ple_p = ext_dir / "ple-test.gguf";
            ext_ple_ok.write(ext_ple_p);

            const auto v_ext_mp_ple = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, path_u8(ext_ple_p), "", path_u8(ext_mmproj_p), "", "", "");
            require(v_ext_mp_ple.ok,
                    "P6-HF2D-6: valid external --mmproj + --ple accepted: " + v_ext_mp_ple.error);
            std::string reval_mp_err;
            require(q4::check::revalidate_verified_shard_set(v_ext_mp_ple, reval_mp_err, /*rehash_content=*/false),
                    "P6-HF2D-6: revalidate_verified_shard_set succeeds with external --mmproj + --ple: " + reval_mp_err);
            bool saw_ext_mmproj = false, saw_ext_ple = false;
            for (const auto & m : v_ext_mp_ple.members) {
                if (m.role == "mmproj" && !m.external_root.empty()) saw_ext_mmproj = true;
                if (m.role == "ple" && !m.external_root.empty()) saw_ext_ple = true;
            }
            require(saw_ext_mmproj && saw_ext_ple,
                    "P6-HF2D-6: external --mmproj and --ple record their own external_root");
            {
                auto vptr = std::make_shared<const q4::check::verified_shard_set>(v_ext_mp_ple);
                auto bun  = q4::gguf_model_file::open_verified_bundle(
                    vptr, /*merge_ple=*/false, /*open_drafter_as_gguf=*/false, /*already_just_verified=*/true);
                require(bun.mmproj != nullptr && bun.ple != nullptr,
                        "P6-HF2D-6: open_verified_bundle opens pinned external --mmproj and --ple handles");
            }

            // Wrong-arch external --mmproj MUST be rejected!
            const auto v_bad_mmproj = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", path_u8(ext_dspark_p), "", "", "");
            require(!v_bad_mmproj.ok, "P6-HF2D-6: non-CLIP GGUF passed as external --mmproj rejected");

            // Traversal '..' in external --mmproj and --ple MUST be rejected!
            const std::string trav_mmproj = path_u8(trunk_dir) + "/../external_drafters/mmproj-test.gguf";
            const std::string trav_ple    = path_u8(trunk_dir) + "/../external_drafters/ple-test.gguf";
            const auto v_trav_mmproj = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", trav_mmproj, "", "", "");
            const auto v_trav_ple = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, trav_ple, "", "", "", "", "");
            require(!v_trav_mmproj.ok && !v_trav_ple.ok,
                    "P6-HF2D-6: '..' traversal in external --mmproj and --ple rejected");

            // Duplicate physical object aliasing trunk as external drafter MUST be rejected!
            const auto v_alias = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", "", "", "", path_u8(trunk_p));
            require(!v_alias.ok, "P6-HF2 F5: trunk model aliased as drafter rejected");

#if !defined(_WIN32)
            // Symlink external drafter, --mmproj, and --ple MUST be rejected (O_NOFOLLOW)!
            const fs::path sym_drafter = ext_dir / "sym-dspark.gguf";
            const fs::path sym_mmproj  = ext_dir / "sym-mmproj.gguf";
            const fs::path sym_ple     = ext_dir / "sym-ple.gguf";
            fs::create_symlink(ext_dspark_p, sym_drafter, h2_ec);
            fs::create_symlink(ext_mmproj_p, sym_mmproj, h2_ec);
            fs::create_symlink(ext_ple_p, sym_ple, h2_ec);
            const auto v_sym = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", "", "", "", path_u8(sym_drafter));
            const auto v_sym_mm = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, "", "", path_u8(sym_mmproj), "", "", "");
            const auto v_sym_pl = q4::check::verify_local_model_files(
                path_u8(trunk_p), {}, path_u8(sym_ple), "", "", "", "", "");
            require(!v_sym.ok && !v_sym_mm.ok && !v_sym_pl.ok,
                    "P6-HF2 F5 / HF2D-6: symlink external drafter, --mmproj, and --ple rejected");
#endif
        }
        mark_control_ran("P6-HF2-f3-split-and-f5-external-drafters");
    }

    // -------------------------------------------------------------------------
    // Regression tests for CUDA RAM lane policy, DS4 EXL3 headroom/profile/NUMA lane, and EOS stop-set.
    // -------------------------------------------------------------------------
    {
        TempDir hf2d_td("p6_hf2d_tests");
        std::error_code hf2d_ec;

        // Item 1: Discrete PCIe CUDA prefers CpuRamExpertLane by default when enabled;
        // explicit MAYA_Q4_CPU_RAM_LANE=0 opts into GPU-mapped RAM; SYCL stays true.
        {
            const bool cuda_default = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", /*integrated=*/false, /*repeatable=*/false, /*allow_rep_def=*/false,
                /*can_dma=*/false, /*all_gpu_acc=*/true, /*cpu_lane_en=*/true, /*force_env=*/-1);
            const bool cuda_env0 = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, false, true, true, /*force_env=*/0);
            const bool cuda_env1 = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, false, true, true, /*force_env=*/1);
            const bool cuda_rep = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, /*repeatable=*/true, false, false, true, false, -1);
            const bool sycl_default = maya::policy::prefer_gpu_mapped_ram_experts(
                "sycl", false, false, false, /*can_dma=*/true, true, true, -1);
            const bool sycl_env1 = maya::policy::prefer_gpu_mapped_ram_experts(
                "sycl", false, false, false, true, true, true, /*force_env=*/1);
            const bool hip_default = maya::policy::prefer_gpu_mapped_ram_experts(
                "hip", false, false, false, false, true, false, -1);
            const bool integrated_cuda = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", /*integrated=*/true, false, false, false, true, false, 0);
            require(!cuda_default && cuda_env0 && !cuda_env1 && !cuda_rep &&
                    sycl_default && !sycl_env1 && !hip_default && !integrated_cuda,
                    "P6-HF2D-1: discrete CUDA defaults to CpuRamExpertLane while honoring env overrides and keeping SYCL DMA");

            // (a) Discrete CUDA prefill T=512 with caller_uses_dma_stage=true returns true even on 75% RAM spill.
            const bool cuda_prefill_heavy = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, /*can_dma=*/true, /*all_gpu_acc=*/true,
                /*cpu_lane_en=*/true, /*force_env=*/-1, /*T_rows=*/512u,
                /*caller_uses_dma_stage=*/true, /*total=*/16384ull, /*ram=*/12288ull,
                /*n_ram_groups=*/64u, /*cold_bytes=*/2165ull << 20);
            const bool cuda_prefill_no_dma = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, /*can_dma=*/false, true, true, -1, 512u,
                true, 16384ull, 12288ull, 64u, 2165ull << 20);
            require(cuda_prefill_heavy && !cuda_prefill_no_dma,
                    "P6-HF2D-1a: discrete CUDA prefill T=512 uses GPU DMA-staged even on 75% spill");

            // (b) Discrete CUDA decode T=1 with light/moderate spill returns true (GPU DMA-staged LRU).
            const bool cuda_hy4_1x = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, -1, 1u, true,
                /*total=*/10000ull, /*ram=*/3400ull, /*n_ram_groups=*/40u, /*cold_bytes=*/365ull << 20);
            const bool cuda_nc_1x = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, -1, 1u, true,
                /*total=*/4000ull, /*ram=*/680ull, /*n_ram_groups=*/20u, /*cold_bytes=*/120ull << 20);
            const bool cuda_glm53_mtp = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, -1, 1u, true,
                /*total=*/288ull, /*ram=*/288ull, /*n_ram_groups=*/1u, /*cold_bytes=*/70ull << 20);
            require(cuda_hy4_1x && cuda_nc_1x && cuda_glm53_mtp,
                    "P6-HF2D-1b: discrete CUDA decode with light/moderate spill or 1 RAM group uses GPU DMA-staged");

            // (c) Discrete CUDA decode T=1 with heavy spill returns false (CpuRamExpertLane).
            const bool cuda_4x5060ti = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, -1, 1u, true,
                /*total=*/10000ull, /*ram=*/4130ull, /*n_ram_groups=*/48u, /*cold_bytes=*/1192ull << 20);
            const bool cuda_1x3090 = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, -1, 1u, true,
                /*total=*/10000ull, /*ram=*/7500ull, /*n_ram_groups=*/48u, /*cold_bytes=*/2165ull << 20);
            require(!cuda_4x5060ti && !cuda_1x3090,
                    "P6-HF2D-1c: discrete CUDA decode with heavy spill routes to CpuRamExpertLane");

            // (d) Explicit MAYA_Q4_CPU_RAM_LANE=1 overrides prefill and decode to false; =0 overrides to true.
            const bool cuda_env1_prefill = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, /*force_env=*/1, 512u, true,
                10000ull, 1700ull, 20u, 120ull << 20);
            const bool cuda_env1_decode = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, /*force_env=*/1, 1u, true,
                10000ull, 1700ull, 20u, 120ull << 20);
            const bool cuda_env0_heavy = maya::policy::prefer_gpu_mapped_ram_experts(
                "cuda", false, false, false, true, true, true, /*force_env=*/0, 1u, true,
                10000ull, 7500ull, 48u, 2165ull << 20);
            require(!cuda_env1_prefill && !cuda_env1_decode && cuda_env0_heavy,
                    "P6-HF2D-1d: MAYA_Q4_CPU_RAM_LANE=1/0 overrides prefill and decode");
        }

        // Item 3: DS4 EXL3 ledger headroom reserves BOTH --max-context KV and --prefill-chunk scratch + TP comm.
        {
            maya::policy::Ds4Exl3HeadroomInputs in_480k_f32{};
            in_480k_f32.planned_max_context = 480000u;
            in_480k_f32.prefill_chunk       = 1024u;
            in_480k_f32.tp_degree           = 2u;
            in_480k_f32.n_head_local        = 32u;
            in_480k_f32.out_groups_local    = 4u;
            in_480k_f32.ff_local            = 1152u;
            in_480k_f32.will_auto_promote   = false;
            in_480k_f32.stage_holds_head    = true;
            in_480k_f32.active_src_ratios   = {1u, 1u, 4u, 4u, 4u, 4u, 16u, 16u, 16u, 16u};

            const uint64_t avail_9g = 9ull << 30;
            const auto est_f32 = maya::policy::compute_ds4_exl3_ledger_headroom(in_480k_f32, avail_9g);
            require(est_f32.kv_headroom_bytes > (2ull << 30) &&
                    est_f32.chunk_scratch_bytes > (512ull << 20) &&
                    est_f32.tp_comm_headroom_bytes > (40ull << 20) &&
                    est_f32.total_headroom_bytes > (avail_9g / 4ull),
                    "P6-HF2D-3: 480K F32 + chunk=1024 reserves full KV, scratch, and TP comm headroom (never clamped to avail/4)");

            auto in_480k_auto = in_480k_f32;
            in_480k_auto.will_auto_promote = true;
            const auto est_auto = maya::policy::compute_ds4_exl3_ledger_headroom(in_480k_auto, avail_9g);
            require(est_auto.kv_headroom_bytes < est_f32.kv_headroom_bytes &&
                    est_auto.kv_headroom_bytes > (800ull << 20) &&
                    est_auto.total_headroom_bytes < avail_9g,
                    "P6-HF2D-3: 480K small-VRAM MLA_FP4 auto headroom fits within 16 GiB GPU with positive slot room");

            auto in_2048 = in_480k_auto;
            in_2048.planned_max_context = 8192u;
            in_2048.prefill_chunk       = 2048u;
            auto in_512 = in_2048;
            in_512.prefill_chunk        = 512u;
            const auto est_2048 = maya::policy::compute_ds4_exl3_ledger_headroom(in_2048, avail_9g);
            const auto est_512  = maya::policy::compute_ds4_exl3_ledger_headroom(in_512, avail_9g);
            require(est_2048.chunk_scratch_bytes > est_512.chunk_scratch_bytes * 3u &&
                    est_2048.tp_comm_headroom_bytes > est_512.tp_comm_headroom_bytes * 2u,
                    "P6-HF2D-3: chunk=2048 reserves strictly larger scratch and TP comm headroom than chunk=512");
        }

        // Item 4a: expert-profile.bin loading (raw binary + text + NCEPROF1) and deterministic hot ranking.
        {
            const uint32_t nl = 4u, ne = 16u;
            std::vector<uint32_t> raw_counts(nl * ne, 1u);
            // Make layer 2 highly skewed on experts 11, 5, 13; layer 0 skewed on expert 9.
            raw_counts[2u * ne + 11u] = 5000u;
            raw_counts[2u * ne + 5u]  = 3000u;
            raw_counts[2u * ne + 13u] = 2000u;
            raw_counts[0u * ne + 9u]  = 4000u;
            const fs::path bin_p = hf2d_td.path / "expert-profile.bin";
            {
                std::ofstream f(bin_p, std::ios::binary | std::ios::trunc);
                f.write(reinterpret_cast<const char *>(raw_counts.data()),
                        static_cast<std::streamsize>(raw_counts.size() * sizeof(uint32_t)));
            }
            maya::policy::Ds4ExpertProfile prof_bin{};
            require(maya::policy::load_ds4_expert_profile_file(path_u8(bin_p), nl, ne, prof_bin) &&
                    prof_bin.valid() && prof_bin.count_at(2u, 11u) == 5000ull && prof_bin.count_at(0u, 9u) == 4000ull,
                    "P6-HF2D-4a: raw uint32 expert-profile.bin loads exact layer/expert counts");

            const auto rank1 = maya::policy::rank_ds4_exl3_hot_experts(&prof_bin, 0u, nl, ne, /*total_slots=*/4u);
            const auto rank2 = maya::policy::rank_ds4_exl3_hot_experts(&prof_bin, 0u, nl, ne, /*total_slots=*/4u);
            bool same_rank = (rank1.size() == 4u && rank1.size() == rank2.size());
            bool picked_l2_e11 = false, picked_l0_e9 = false;
            for (size_t i = 0; i < rank1.size(); ++i) {
                if (rank1[i].layer != rank2[i].layer || rank1[i].expert != rank2[i].expert) same_rank = false;
                if (rank1[i].layer == 2u && rank1[i].expert == 11u) picked_l2_e11 = true;
                if (rank1[i].layer == 0u && rank1[i].expert == 9u) picked_l0_e9 = true;
            }
            require(same_rank && picked_l2_e11 && picked_l0_e9,
                    "P6-HF2D-4a: hot-expert ranking is deterministic (repeatable-invariant) and picks top profile experts");

            // Text q4-expert-profile format also loads cleanly.
            const fs::path txt_p = hf2d_td.path / "expert-profile.txt";
            write_bytes(txt_p, "q4-expert-profile 4 16\n2 11 5000\n0 9 4000\n");
            maya::policy::Ds4ExpertProfile prof_txt{};
            require(maya::policy::load_ds4_expert_profile_file(path_u8(txt_p), nl, ne, prof_txt) &&
                    prof_txt.count_at(2u, 11u) == 5000ull && prof_txt.count_at(0u, 9u) == 4000ull,
                    "P6-HF2D-4a: text q4-expert-profile format loads cleanly");

            // Shipped data/expert-profile-ds4.bin (if present beside repo) loads 40x384 with skewed top experts.
            const std::string shipped = maya::policy::find_ds4_expert_profile("", "", g_self_exe_path.c_str());
            if (!shipped.empty()) {
                maya::policy::Ds4ExpertProfile prof_ship{};
                require(maya::policy::load_ds4_expert_profile_file(shipped, 40u, 384u, prof_ship) && prof_ship.valid(),
                        "P6-HF2D-4a: shipped data/expert-profile-ds4.bin loads valid 40x384 profile");
            }
        }

        // Item 4b: Exl3NumaColdStore column-split RAM backing, slice extraction, and bit-exact CPU eval.
        {
            const uint32_t E = 128u, NFF = 256u, k2 = 4u;
            const uint8_t  cb = 2u;  // EXL3_CB_MUL1
            const size_t tile_b = static_cast<size_t>(4u * k2) * sizeof(uint32_t);
            std::vector<uint8_t>  tr1((E / 16u) * (NFF / 16u) * tile_b);
            std::vector<uint8_t>  tr3((E / 16u) * (NFF / 16u) * tile_b);
            std::vector<uint8_t>  tr2((NFF / 16u) * (E / 16u) * tile_b);
            for (size_t i = 0; i < tr1.size(); ++i) tr1[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
            for (size_t i = 0; i < tr3.size(); ++i) tr3[i] = static_cast<uint8_t>((i * 53u + 7u) & 0xFFu);
            for (size_t i = 0; i < tr2.size(); ++i) tr2[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
            std::vector<uint16_t> suh_e(E, 0x3C00u), svh_nff(NFF, 0x3C00u);
            std::vector<uint16_t> suh_nff(NFF, 0x3C00u), svh_e(E, 0x3C00u);
            for (uint32_t i = 0; i < E; i += 3u) suh_e[i] = 0xBC00u;     // -1.0 in f16
            for (uint32_t i = 0; i < NFF; i += 5u) svh_nff[i] = 0xBC00u;

            maya::exec::Exl3ColdExpertSpec sp{};
            sp.expert_id = 3u;
            sp.w1        = {tr1.data(), suh_e.data(), svh_nff.data(), E, NFF, k2, cb};
            sp.w3        = {tr3.data(), suh_e.data(), svh_nff.data(), E, NFF, k2, cb};
            sp.w2        = {tr2.data(), suh_nff.data(), svh_e.data(), NFF, E, k2, cb};

            maya::exec::Exl3NumaColdStore store(/*n_layers=*/2u, /*n_experts=*/8u, /*numa_nodes=*/2,
                                                /*budget_bytes=*/16ull << 20);
            const size_t added = store.ensure_layer_experts(1u, {sp}, nullptr, /*release_mmap_pages=*/false);
            maya::exec::Exl3TrellisPieceRef ref1{}, ref3{}, ref2{};
            const bool lk_ok = store.lookup_piece(1u, 3u, 0u, ref1) &&
                               store.lookup_piece(1u, 3u, 1u, ref3) &&
                               store.lookup_piece(1u, 3u, 2u, ref2);
            require(added == 1u && store.stored_experts() == 1u && store.used_bytes() > 0u && lk_ok &&
                    ref1.numa_parts == 2u && ref1.numa_tcn[0] + ref1.numa_tcn[1] == (NFF / 16u),
                    "P6-HF2D-4b: Exl3NumaColdStore builds 2-part column-split NUMA RAM backing");

            // Slice extraction for second TP=2 column half [128..256) of w1 matches direct source slice byte-for-byte.
            std::vector<uint8_t>  got_tr((E / 16u) * (128u / 16u) * tile_b, 0u);
            std::vector<uint16_t> got_suh(E, 0u), got_svh(128u, 0u);
            require(store.copy_piece_slice(1u, 3u, 0u, 0u, E, 128u, 128u, got_tr.data(), got_suh.data(), got_svh.data()),
                    "P6-HF2D-4b: copy_piece_slice succeeds for TP column slice");
            bool slice_exact = (got_suh == suh_e);
            for (uint32_t i = 0; i < 128u && slice_exact; ++i) {
                if (got_svh[i] != svh_nff[128u + i]) slice_exact = false;
            }
            const size_t full_rb = (NFF / 16u) * tile_b;
            const size_t half_rb = (128u / 16u) * tile_b;
            for (uint32_t ks = 0; ks < E / 16u && slice_exact; ++ks) {
                if (std::memcmp(got_tr.data() + ks * half_rb,
                                tr1.data() + ks * full_rb + half_rb, half_rb) != 0) {
                    slice_exact = false;
                }
            }
            require(slice_exact, "P6-HF2D-4b: NUMA cold-store slice extraction is byte-exact vs source trellis");

            // Eval via CpuRamExpertLane: direct pointers vs 2-part NUMA column-split store MUST be bit-exact!
            std::vector<float> h_x(2u * E, 0.0f);
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = 0.01f * static_cast<float>((static_cast<int>(i % 19u)) - 9);
            std::vector<float> out_direct(2u * E, 0.0f), out_numa(2u * E, 0.0f);
            maya::exec::Exl3CpuExpertTask t_direct{};
            t_direct.expert_id     = 3u;
            t_direct.w1            = sp.w1;
            t_direct.w3            = sp.w3;
            t_direct.w2            = sp.w2;
            t_direct.token_weights = {{0u, 0.6f}, {1u, 0.4f}};
            maya::exec::Exl3CpuExpertTask t_numa = t_direct;
            t_numa.w1 = ref1;
            t_numa.w3 = ref3;
            t_numa.w2 = ref2;
            maya::exec::CpuRamExpertLane cpu_lane(2, false);
            cpu_lane.eval_exl3_trellis_experts({t_direct}, h_x.data(), 2u, E, NFF, 10.0f, out_direct.data());
            cpu_lane.eval_exl3_trellis_experts({t_numa}, h_x.data(), 2u, E, NFF, 10.0f, out_numa.data());
            float max_diff = 0.0f;
            for (size_t i = 0; i < out_direct.size(); ++i) {
                max_diff = std::max(max_diff, std::fabs(out_direct[i] - out_numa[i]));
            }
            require(max_diff == 0.0f,
                    "P6-HF2D-4b: NUMA column-split eval_exl3_trellis_experts is bit-exact vs direct mmap eval");
        }

        // Item 5: DS4 EXL3 loader synthesizes eos_token_id=1 (<|end_of_sentence|>), default_end_ids
        // includes 1 both with and without tokenizer.json, and q4::serve stops cleanly on token 1!
        {
            const fs::path exl3_dir = hf2d_td.path / "ds4_exl3_eos_test";
            fs::create_directories(exl3_dir, hf2d_ec);
            const std::string cfg_json =
                "{\n"
                "  \"model_type\": \"deepseek_v41\",\n"
                "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
                "  \"quantization_config\": {\"quant_method\": \"exl3\", \"avg_bits\": 3.5},\n"
                "  \"num_hidden_layers\": 1, \"hidden_size\": 128, \"vocab_size\": 64,\n"
                "  \"num_attention_heads\": 4, \"num_key_value_heads\": 1, \"head_dim\": 32,\n"
                "  \"q_lora_rank\": 64, \"o_lora_rank\": 0, \"o_groups\": 0, \"qk_rope_head_dim\": 16,\n"
                "  \"n_routed_experts\": 2, \"num_experts_per_tok\": 1, \"moe_intermediate_size\": 128,\n"
                "  \"hc_mult\": 1, \"bos_token_id\": 0, \"eos_token_id\": 1\n"
                "}\n";
            write_bytes(exl3_dir / "config.json", cfg_json);

            // Build minimal valid model.safetensors with required DS4 EXL3 tensors.
            std::string st_hdr = "{";
            uint64_t    st_off = 0u;
            bool        first  = true;
            auto add_st = [&](const std::string &name, const char *dtype, const std::vector<int64_t> &shape,
                              size_t elem_b) {
                size_t elems = 1u;
                for (int64_t d : shape) elems *= static_cast<size_t>(d);
                const uint64_t nb = static_cast<uint64_t>(elems) * elem_b;
                if (!first) st_hdr += ",";
                first = false;
                st_hdr += "\"" + name + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
                for (size_t i = 0; i < shape.size(); ++i) {
                    if (i > 0) st_hdr += ",";
                    st_hdr += std::to_string(shape[i]);
                }
                st_hdr += "],\"data_offsets\":[" + std::to_string(st_off) + "," + std::to_string(st_off + nb) + "]}";
                st_off += nb;
            };
            add_st("embed.weight", "F16", {64, 128}, 2u);
            add_st("norm.weight", "F32", {128}, 4u);
            add_st("head.weight", "F16", {64, 128}, 2u);
            add_st("layers.0.attn_norm.weight", "F32", {128}, 4u);
            add_st("layers.0.ffn_norm.weight", "F32", {128}, 4u);
            add_st("layers.0.attn.wq_a.weight", "F16", {64, 128}, 2u);
            add_st("layers.0.attn.q_norm.weight", "F32", {64}, 4u);
            add_st("layers.0.attn.wq_b.weight", "F16", {128, 64}, 2u);
            add_st("layers.0.attn.wkv.weight", "F16", {32, 128}, 2u);
            add_st("layers.0.attn.kv_norm.weight", "F32", {32}, 4u);
            add_st("layers.0.attn.wo.weight", "F16", {128, 128}, 2u);
            add_st("layers.0.ffn.gate.weight", "F32", {2, 128}, 4u);
            add_st("layers.0.ffn.gate.bias", "F32", {2}, 4u);
            add_st("layers.0.ffn.shared_experts.w1.weight", "F16", {128, 128}, 2u);
            add_st("layers.0.ffn.shared_experts.w3.weight", "F16", {128, 128}, 2u);
            add_st("layers.0.ffn.shared_experts.w2.weight", "F16", {128, 128}, 2u);
            for (int e = 0; e < 2; ++e) {
                for (const char *w : {"w1", "w3", "w2"}) {
                    const std::string p = "layers.0.ffn.experts." + std::to_string(e) + "." + w;
                    add_st(p + ".trellis", "I16", {8, 8, 16}, 2u);  // k2=2
                    add_st(p + ".suh", "F16", {128}, 2u);
                    add_st(p + ".svh", "F16", {128}, 2u);
                }
            }
            st_hdr += "}";
            {
                std::ofstream sf(exl3_dir / "model.safetensors", std::ios::binary | std::ios::trunc);
                const uint64_t hlen = static_cast<uint64_t>(st_hdr.size());
                sf.write(reinterpret_cast<const char *>(&hlen), 8);
                sf.write(st_hdr.data(), static_cast<std::streamsize>(st_hdr.size()));
                std::vector<char> zeros(static_cast<size_t>(st_off), 0);
                sf.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
            }

            // (a) Without tokenizer.json: eos_token_id=1 must still be in default_end_ids!
            auto f_notok = q4::gguf_model_file::open_exl3_safetensors(path_u8(exl3_dir));
            std::vector<std::string> vf_notes;
            const auto vf_notok = q4::vocab_facts_of(*f_notok, &vf_notes);
            const auto ends_notok = q4::default_end_ids(vf_notok, &vf_notes);
            require(vf_notok.eos.present && vf_notok.eos.value == 1u &&
                    std::find(ends_notok.begin(), ends_notok.end(), int32_t(1)) != ends_notok.end(),
                    "P6-HF2D-5: DS4 EXL3 without tokenizer.json registers EOS token 1 in default_end_ids");

            // (b) With tokenizer.json containing token 1 = DeepSeek <|end_of_sentence|>:
            const std::string tok_json =
                "{\"model\":{\"vocab\":{\"<\\uff5cbegin\\u2581of\\u2581sentence\\uff5c>\":0,"
                "\"<\\uff5cend\\u2581of\\u2581sentence\\uff5c>\":1,\"hello\":42}},"
                "\"added_tokens\":[{\"id\":1,\"content\":\"<\\uff5cend\\u2581of\\u2581sentence\\uff5c>\",\"special\":true}]}\n";
            write_bytes(exl3_dir / "tokenizer.json", tok_json);
            auto f_tok = q4::gguf_model_file::open_exl3_safetensors(path_u8(exl3_dir));
            const auto vf_tok   = q4::vocab_facts_of(*f_tok, &vf_notes);
            const auto ends_tok = q4::default_end_ids(vf_tok, &vf_notes);
            require(vf_tok.tokens.size() == 64u &&
                    vf_tok.tokens[1] == "<\xef\xbd\x9c" "end\xe2\x96\x81" "of\xe2\x96\x81" "sentence\xef\xbd\x9c>" &&
                    std::find(ends_tok.begin(), ends_tok.end(), int32_t(1)) != ends_tok.end(),
                    "P6-HF2D-5: DS4 EXL3 with tokenizer.json loads token table and registers EOS token 1");

            // (c) End-to-end q4::serve_session generation stops cleanly on DS4 EOS token 1!
            struct Ds4EosStubBackend final : q4::backend {
                q4::backend_info bi{};
                int64_t          len  = 0;
                int              step = 0;
                Ds4EosStubBackend() {
                    bi.n_vocab     = 64;
                    bi.n_ctx       = 256;
                    bi.n_seq_max   = 1;
                    bi.description = "ds4-eos-stub";
                }
                const q4::backend_info & info() const override { return bi; }
                q4::backend_memory memory() const override { return {}; }
                q4::backend_counters counters() const override { return {}; }
                int32_t seq_new() override { len = 0; step = 0; return 0; }
                void    seq_free(int32_t) override {}
                void    seq_clear(int32_t) override { len = 0; step = 0; }
                void    seq_copy(int32_t, int32_t) override {}
                int64_t seq_len(int32_t) const override { return len; }
                q4::append_result append(int32_t, const q4::seq_input & in, const q4::append_options & opt) override {
                    len += in.n;
                    if (opt.logits_out && opt.logits != q4::logits_mode::none) {
                        const size_t rows = (opt.logits == q4::logits_mode::all) ? static_cast<size_t>(in.n) : 1u;
                        opt.logits_out->assign(rows * static_cast<size_t>(bi.n_vocab), -10.0f);
                        // Emit token 42 on step 0, DS4 EOS token 1 on step 1, and sentinel 55 if not stopped.
                        const int32_t next_tok = (step == 0) ? 42 : ((step == 1) ? 1 : 55);
                        (*opt.logits_out)[(rows - 1u) * static_cast<size_t>(bi.n_vocab) + static_cast<size_t>(next_tok)] = 20.0f;
                        ++step;
                    }
                    q4::append_result r;
                    r.n_done = in.n;
                    return r;
                }
                q4::restore_point rp_take(int32_t) override { return {0, len, 0}; }
                void              seq_restore(int32_t, int32_t) override {}
                void              rp_free(int32_t) override {}
            };
            Ds4EosStubBackend stub;
            struct SyncServeInBuf final : maya::exec::InterruptibleStreamBuf {
                std::mutex              mu;
                std::condition_variable cv;
                std::string             buf = "GEN 8 temperature=0 0,42\n";
                size_t                  pos = 0;
                bool                    allow_quit = false;
                bool                    sent_quit  = false;
                int_type underflow() override {
                    std::unique_lock<std::mutex> lk(mu);
                    for (;;) {
                        if (pos < buf.size()) {
                            return traits_type::to_int_type(buf[pos]);
                        }
                        if (!allow_quit) {
                            cv.wait(lk, [&]() { return allow_quit; });
                        }
                        if (!sent_quit) {
                            buf += "QUIT\n";
                            sent_quit = true;
                            continue;
                        }
                        return traits_type::eof();
                    }
                }
                int_type uflow() override {
                    const int_type c = underflow();
                    if (c != traits_type::eof()) ++pos;
                    return c;
                }
                void trigger_quit() noexcept {
                    try {
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            allow_quit = true;
                        }
                        cv.notify_all();
                    } catch (...) {}
                }
                void interrupt_read() noexcept override { trigger_quit(); }
            } in_buf;
            struct SyncServeOutBuf final : std::streambuf {
                SyncServeInBuf * in_ptr = nullptr;
                std::string      captured;
                int_type overflow(int_type ch) override {
                    if (ch != traits_type::eof()) {
                        captured.push_back(static_cast<char>(ch));
                        if (ch == '\n' && captured.find("DONE ") != std::string::npos && in_ptr) {
                            in_ptr->trigger_quit();
                        }
                    }
                    return ch;
                }
            } out_buf;
            out_buf.in_ptr = &in_buf;
            std::istream       sin(&in_buf);
            std::ostream       sout(&out_buf);
            std::ostringstream slog;
            q4::serve_options sopt{};
            sopt.end_ids = ends_tok;
            q4::serve_session sess(stub, sopt, sin, sout, slog);
            (void) sess.run();
            const std::string out_txt = out_buf.captured;
            require(out_txt.find("T 42\n") != std::string::npos &&
                    out_txt.find("DONE ") != std::string::npos &&
                    out_txt.find(" stop ") != std::string::npos &&
                    out_txt.find("T 55\n") == std::string::npos,
                    "P6-HF2D-5: q4::serve_session stops generation cleanly on DS4 EOS token 1: " + out_txt);
        }

        mark_control_ran("P6-HF2D-part23-fixes");
    }

    // P1-08 + P2-02: Compute required named controls AND tight assertion floors by BOTH platform
    // (POSIX vs Windows) AND build (Modular vs Monolith) so every target configuration is exact!
    std::vector<std::string> required_controls = {
        "P6-HF1-fast-startup-and-flat-norm",
        "P6-HF2-f3-split-and-f5-external-drafters",
        "P6-HF2D-part23-fixes",
        "P2-02a-legacy-abi",
        "P1-08-host-paths",
        "P2-02b-matching-maxgen",
        "R5-P0-02-checked-kv-width",
        "R5-P0-01-ring-fail-closed",
        "R5-P1-01-ring-causal-wrap",
        "P2-02-midloop-forward-all",
        "R6-P0-01-dirty-ring-reconfig",
        "N-P1-01-shards-companions",
        "P1-01-canonical-dspark-swap",
        "P1-02-release-rederivation",
        "R5-P1-03-fitq-signature",
        "R4-P1-03-container-bundle-bytes",
        "R6-P0-02-plan-device-bounds",
        "P1-04-plan-reconcile",
        "P1-04-prod-adapter",
        "R8-P1-02-gpu-serve-uncached-vs-cache",
        "P1-05-parallel-and-P1-07-unusable",
        "R7-P1-03-serve-lookup-winner",
        "R7-P1-02-dspark-oneshot-source",
        "R4-P1-02-spec-override-and-serve-opts",
    };
#ifdef Q4_P5B_PACK_GOOD
    required_controls.push_back("P0-04-two-roots-and-exe-conflict");
#endif
#ifdef Q4_PROD_STAGE_MODELS
    required_controls.push_back("R4-P0-01-exact-root");
#endif
#if !defined(_WIN32)
    required_controls.push_back("P1-03-weakest-backing-merge");
    required_controls.push_back("R4-P1-04-fitq-siblings");
    required_controls.push_back("P1-05-double-fault-reader");
    required_controls.push_back("P1-05-pre-rename-guard-fault");
    required_controls.push_back("P1-05-single-commit-point");
    required_controls.push_back("R8-P1-01-incomplete-tx-recovery");
    required_controls.push_back("P2-02c-fallback-speeds");
    required_controls.push_back("P2-02b-first-writer-lock");
    required_controls.push_back("P2-02c-deterministic-race");
#ifdef Q4_CORE_CLI_BIN
    required_controls.push_back("P2-02a-exact-dp-parse");
    required_controls.push_back("P0-05-cli-matrix");
    required_controls.push_back("R6-P1-01-oneshot-require-mtp");
#endif
#endif
    for (const auto & ctrl : required_controls) {
        require(g_controls_ran.count(ctrl) == 1u,
                "P1-08/P2-02: required control MUST execute (never silently skip): " + ctrl);
    }

    // Platform x Build x Feature exact assertion floors (P1-08 / P2-02, updated for R9):
    // Note: Monolith omits Q4_PROD_STAGE_MODELS, applying the -15 stage adjustment to the starting constant:
    //   POSIX Modular   : 1080 (effective 1080; observed 1107 before floor, 1108 total)
    //   POSIX Monolith  : 1035 - 15 = 1020 (effective 1020; observed 1045 before floor, 1046 total)
    //   Windows Modular : 610 (effective 610; static projection 743 before floor, 744 total)
    //   Windows Monolith: 565 - 15 = 550 (effective 550; static projection 692 before floor, 693 total)
    int min_required_pass = 0;
#if defined(_WIN32)
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
    min_required_pass = 610;
#else
    min_required_pass = 565;
#endif
#else
#if defined(Q4_P5B_IS_MONOLITH) && Q4_P5B_IS_MONOLITH == 0
    min_required_pass = 1080;
#else
    min_required_pass = 1035;
#endif
#endif
#ifndef Q4_P5B_PACK_GOOD
    min_required_pass -= 20;
#endif
#ifndef Q4_PROD_STAGE_MODELS
    min_required_pass -= 15;
#endif
#if !defined(_WIN32) && !defined(Q4_CORE_CLI_BIN)
    min_required_pass -= 80;
#endif
    require(g_pass >= min_required_pass,
            "P1-08/P2-02: executed passing assertions (" + std::to_string(g_pass) +
                ") must meet platform+build minimum (" + std::to_string(min_required_pass) + ")");

    std::printf("Phase 5B Native Hooks H1..H4 + C1 + R9 tests: %d passed, %d failed (%zu required controls verified, effective floor >= %d)\n",
                g_pass, g_fail, required_controls.size(), min_required_pass);
    return g_fail == 0 ? 0 : 1;
}
