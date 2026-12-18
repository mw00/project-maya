// src/metal/q4_metal_load.cpp - Q4Metal: the GGUF parts, geometry, backends, resident weights, the mapped n-gram
// table and the state.  The file and arena mechanics mirror glm_metal_load.cpp; the keys and tensor names are the
// qwen4exp GGUF layout as llama.cpp's loader reads it (ref/llama.cpp-qwen4/src/models/qwen4exp.cpp,
// load_arch_hparams and load_arch_tensors).
#include "q4_metal_impl.hpp"

#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <regex>
#include <thread>

namespace maya::metal {

namespace {

const char* const kTable = "per_layer_token_embd.weight";
const char* const kTableScale = "per_layer_token_embd.scale";

// split GGUFs: "<stem>-00001-of-00003.gguf" -> every part; anything else is one file
std::vector<std::string> shard_paths(const std::string& path) {
    static const std::regex re("^(.*)-(\\d{5})-of-(\\d{5})\\.gguf$");
    std::smatch m;
    if (!std::regex_match(path, m, re)) return {path};
    const int n = std::stoi(m[3].str());
    if (n < 1) return {path};
    std::vector<std::string> out;
    for (int i = 1; i <= n; ++i) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "-%05d-of-%05d.gguf", i, n);
        out.push_back(m[1].str() + buf);
    }
    return out;
}

bool file_exists(const std::string& p) {
    struct stat st {};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

struct Meta {
    const gguf_context* c;

    int64_t key(const std::string& k) const { return gguf_find_key(c, ("qwen4exp." + k).c_str()); }
    bool has(const std::string& k) const { return key(k) >= 0; }
    static size_t type_size(enum gguf_type t) {
        switch (t) {
            case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
            case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
            case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
            default: return 4;
        }
    }
    // entries of an array key (1 for a scalar, 0 when absent or not numeric)
    size_t count(const std::string& k) const {
        const int64_t id = key(k);
        if (id < 0) return 0;
        if (gguf_get_kv_type(c, id) != GGUF_TYPE_ARRAY) return 1;
        const enum gguf_type t = gguf_get_arr_type(c, id);
        return t == GGUF_TYPE_STRING || t == GGUF_TYPE_ARRAY ? 0 : gguf_get_arr_n(c, id);
    }
    const void* at(int64_t id, size_t i, enum gguf_type& t) const {
        t = gguf_get_kv_type(c, id);
        if (t != GGUF_TYPE_ARRAY) return gguf_get_val_data(c, id);
        t = gguf_get_arr_type(c, id);
        const size_t n = gguf_get_arr_n(c, id);
        if (n == 0 || t == GGUF_TYPE_STRING || t == GGUF_TYPE_ARRAY) return nullptr;
        if (i >= n) i = n - 1;
        return (const char*) gguf_get_arr_data(c, id) + i * type_size(t);
    }
    double num(const std::string& k, double def, size_t i = 0) const {
        const int64_t id = key(k);
        if (id < 0) return def;
        enum gguf_type t;
        const void* p = at(id, i, t);
        if (!p) return def;
        switch (t) {
            case GGUF_TYPE_UINT8: return *(const uint8_t*) p;
            case GGUF_TYPE_INT8: return *(const int8_t*) p;
            case GGUF_TYPE_UINT16: return *(const uint16_t*) p;
            case GGUF_TYPE_INT16: return *(const int16_t*) p;
            case GGUF_TYPE_UINT32: return *(const uint32_t*) p;
            case GGUF_TYPE_INT32: return *(const int32_t*) p;
            case GGUF_TYPE_UINT64: return (double) *(const uint64_t*) p;
            case GGUF_TYPE_INT64: return (double) *(const int64_t*) p;
            case GGUF_TYPE_FLOAT32: return *(const float*) p;
            case GGUF_TYPE_FLOAT64: return *(const double*) p;
            case GGUF_TYPE_BOOL: return *(const int8_t*) p ? 1.0 : 0.0;
            default: return def;
        }
    }
    // an unsigned 64-bit entry, exact (the PLE multipliers use all 64 bits: a double would round them)
    uint64_t u64(const std::string& k, size_t i) const {
        const int64_t id = key(k);
        if (id < 0) return 0;
        enum gguf_type t;
        const void* p = at(id, i, t);
        if (!p) return 0;
        switch (t) {
            case GGUF_TYPE_UINT64: return *(const uint64_t*) p;
            case GGUF_TYPE_INT64: return (uint64_t) *(const int64_t*) p;
            case GGUF_TYPE_UINT32: return *(const uint32_t*) p;
            case GGUF_TYPE_INT32: return (uint64_t) (int64_t) *(const int32_t*) p;
            default: return 0;
        }
    }
};

size_t page_floor(size_t n) {
    const size_t pg = (size_t) getpagesize();
    return n / pg * pg;
}

}  // namespace

Q4Metal::Impl::~Impl() {
    if (sched) ggml_backend_sched_free(sched);
    if (sbuf) ggml_backend_buffer_free(sbuf);
    if (sctx) ggml_free(sctx);
    if (gpu) ggml_backend_free(gpu);
    if (cpu) ggml_backend_free(cpu);
    if (ple_map) munmap(ple_map, ple_map_len);
    for (auto* c : ggufs) gguf_free(c);
    for (auto* m : metas) ggml_free(m);
    for (int fd : fds) close(fd);
    if (qsa_file) std::fclose(qsa_file);
}

bool Q4Metal::Impl::open_files(const std::string& path, std::string& err) {
    std::vector<std::string> paths = shard_paths(path);
    const size_t n_parts = paths.size();
    // the n-gram table as a file of its own replaces the table of the numbered parts (a part that held only the
    // table may then be absent)
    if (!o.ple_path.empty() && std::find(paths.begin(), paths.end(), o.ple_path) == paths.end())
        paths.push_back(o.ple_path);
    for (size_t pi = 0; pi < paths.size(); ++pi) {
        const std::string& p = paths[pi];
        const bool is_table_file = pi >= n_parts;
        if (!is_table_file && pi > 0 && !o.ple_path.empty() && !file_exists(p)) continue;
        ggml_context* meta = nullptr;
        gguf_init_params ip{true, &meta};
        gguf_context* c = gguf_init_from_file(p.c_str(), ip);
        if (!c) {
            err = "cannot read GGUF " + p;
            return false;
        }
        const int fd = open(p.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "cannot open " + p;
            return false;
        }
        ggufs.push_back(c);
        metas.push_back(meta);
        fds.push_back(fd);
        const size_t base = gguf_get_data_offset(c);
        for (int64_t i = 0; i < gguf_get_n_tensors(c); ++i) {
            const char* name = gguf_get_tensor_name(c, i);
            if (!is_table_file && !o.ple_path.empty() && std::strcmp(name, kTable) == 0) continue;
            loc[name] = {fd, base + gguf_get_tensor_offset(c, i), ggml_get_tensor(meta, name)};
        }
    }
    return true;
}

bool Q4Metal::Impl::read_geometry(std::string& err) {
    const gguf_context* c = ggufs[0];
    const int64_t a = gguf_find_key(c, "general.architecture");
    const std::string arch = a >= 0 && gguf_get_kv_type(c, a) == GGUF_TYPE_STRING ? gguf_get_val_str(c, a) : "";
    if (arch != "qwen4exp") {
        err = "not a Qwen4 GGUF (architecture '" + arch + "')";
        return false;
    }
    Meta m{c};
    auto tensor = [&](const std::string& name) -> const ggml_tensor* {
        const auto it = loc.find(name);
        return it == loc.end() ? nullptr : it->second.meta;
    };
    g.n_layer_all = (int) m.num("block_count", 0);
    const int n_mtp = (int) m.num("nextn_predict_layers", 0);
    g.n_layer = g.n_layer_all - n_mtp;
    g.n_embd = (int) m.num("embedding_length", 0);
    g.ctx_train = (int64_t) m.num("context_length", 0);
    const ggml_tensor* emb = tensor("token_embd.weight");
    if (!emb) {
        err = "token_embd.weight missing";
        return false;
    }
    g.n_vocab = (int) emb->ne[1];
    if (g.n_layer <= 0 || n_mtp < 0 || g.n_embd <= 0 || emb->ne[0] != g.n_embd || g.n_vocab <= 0) {
        err = "inconsistent geometry (token_embd width, block count or vocabulary)";
        return false;
    }
    if (!tensor("blk.0.hc_attn_norm.weight")) {
        err = "the file holds no trunk (an MTP-only or table-only file is not a model)";
        return false;
    }
    g.mtp = n_mtp == 1 && tensor("blk." + std::to_string(g.n_layer) + ".nextn.eh_proj.weight") != nullptr;

    // layer kinds: the per-layer list when the file has one, else every full_attention_interval-th layer attends
    g.recurrent.assign((size_t) g.n_layer, 0);
    if (m.has("attention.recurrent_layers")) {
        for (int il = 0; il < g.n_layer; ++il)
            g.recurrent[(size_t) il] = m.num("attention.recurrent_layers", 0, (size_t) il) != 0;
    } else {
        const int interval = (int) m.num("full_attention_interval", 4);
        if (interval <= 0) {
            err = "full_attention_interval must be greater than zero";
            return false;
        }
        for (int il = 0; il < g.n_layer; ++il) g.recurrent[(size_t) il] = (il + 1) % interval != 0;
    }
    int fa = -1, fr = -1;   // the first full-attention layer and the first Gated DeltaNet layer
    for (int il = 0; il < g.n_layer; ++il) {
        if (!g.recurrent[(size_t) il] && fa < 0) fa = il;
        if (g.recurrent[(size_t) il] && fr < 0) fr = il;
    }

    g.rms_eps = (float) m.num("attention.layer_norm_rms_epsilon", 1e-6);
    g.hc = (int) m.num("hyper_connection.count", 0);
    g.hc_rank = (int) m.num("hyper_connection.low_rank", 0);
    if (g.hc <= 1 || g.hc_rank <= 0) {
        err = "hyper_connection.count must be greater than one and hyper_connection.low_rank greater than zero";
        return false;
    }

    if (fa >= 0) {
        const size_t i = (size_t) fa;
        g.n_head = (int) m.num("attention.head_count", 0, i);
        g.n_head_kv = (int) m.num("attention.head_count_kv", g.n_head, i);
        g.head_dim = (int) m.num("attention.key_length", g.n_head > 0 ? g.n_embd / g.n_head : 0);
        if ((int) m.num("attention.value_length", g.head_dim) != g.head_dim) {
            err = "attention.key_length and attention.value_length differ";
            return false;
        }
        g.n_rot = (int) m.num("rope.dimension_count", g.head_dim);
        g.rope_theta = (float) m.num("rope.freq_base", 10000.0);
        if (m.count("rope.dimension_sections") < 4) {
            err = "rope.dimension_sections needs four entries";
            return false;
        }
        for (size_t s = 0; s < 4; ++s) g.rope_sections[s] = (int) m.num("rope.dimension_sections", 0, s);
        g.idx_heads = (int) m.num("attention.indexer.head_count", 0);
        g.idx_dim = (int) m.num("attention.indexer.key_length", 0);
        g.idx_top_k = (int) m.num("attention.indexer.top_k", 0);
        for (size_t il = 0, n = std::max<size_t>(1, m.count("attention.compress_ratios")); il < n; ++il) {
            const int r = (int) m.num("attention.compress_ratios", 0, il);
            if (r == 0) continue;
            if (g.idx_kpool != 0 && r != g.idx_kpool) {
                err = "QSA layers must share one compress ratio";
                return false;
            }
            g.idx_kpool = r;
        }
        if (g.n_head <= 0 || g.n_head_kv <= 0 || g.n_head % g.n_head_kv != 0 || g.head_dim <= 0 || g.n_rot <= 0 ||
            (g.n_rot & 1) || g.n_rot > g.head_dim) {
            err = "unsupported attention geometry (heads, head_dim or rotary width)";
            return false;
        }
        if (g.idx_kpool < 2 || g.idx_top_k < g.idx_kpool || g.idx_top_k % g.idx_kpool != 0 || g.idx_heads <= 0 ||
            g.idx_dim <= 0 || g.n_rot > g.idx_dim) {
            err = "unsupported QSA geometry (a compress ratio above 1 that divides the top-k budget, indexer heads and "
                  "key length are needed; attention without QSA is not built)";
            return false;
        }
        if (2 * (g.rope_sections[0] + g.rope_sections[1] + g.rope_sections[2] + g.rope_sections[3]) > g.idx_dim) {
            err = "the rope sections are wider than the indexer key";
            return false;
        }
    }
    if (fr >= 0) {
        g.d_conv = (int) m.num("ssm.conv_kernel", 0);
        g.d_state = (int) m.num("ssm.state_size", 0);
        g.n_k_heads = (int) m.num("ssm.group_count", 0);
        g.n_v_heads = (int) m.num("ssm.time_step_rank", 0);
        if (g.d_conv < 2 || g.d_state <= 0 || g.n_k_heads <= 0 || g.n_v_heads <= 0 || g.n_v_heads % g.n_k_heads != 0 ||
            (int) m.num("ssm.inner_size", 0) != g.d_state * g.n_v_heads) {
            err = "unsupported Gated DeltaNet geometry (conv kernel, state size or head counts)";
            return false;
        }
    }

    // the MoE widths from the tensors themselves (the keys may be per-layer arrays or absent)
    g.n_expert = (int) m.num("expert_count", 0);
    g.n_expert_used = (int) m.num("expert_used_count", 0);
    const ggml_tensor* down = tensor("blk.0.ffn_down_exps.weight");
    const ggml_tensor* shdown = tensor("blk.0.ffn_down_shexp.weight");
    if (g.n_expert <= 0 || !down || !shdown || !tensor("blk.0.ffn_gate_inp.weight")) {
        err = "a dense Qwen4 file (no experts) is not supported";
        return false;
    }
    g.n_ff_exp = (int) down->ne[0];
    g.n_ff_shexp = (int) shdown->ne[0];
    if (g.n_expert_used < 1 || g.n_expert_used > g.n_expert || down->ne[2] != g.n_expert || down->ne[1] != g.n_embd) {
        err = "inconsistent MoE geometry (expert counts or expert width)";
        return false;
    }
    if (m.num("expert_group_count", 0) > 1) {
        err = "expert group routing is not supported";
        return false;
    }

    // PLE: one Gated DeltaNet layer reads the n-gram table
    if (m.count("ple.layers") > 0) {
        if (m.count("ple.layers") != 1) {
            err = "only one PLE layer is supported";
            return false;
        }
        g.ple_layer = (int) m.num("ple.layers", -1);
        g.ple_ngram = (int) m.num("ple.ngram_size", 0);
        g.ple_heads_per_ngram = (int) m.num("ple.heads_per_ngram", 0);
        g.ple_conv_kernel = (int) m.num("ple.conv_kernel", 0);
        g.ple_eos = (int32_t) m.num("ple.eos_token_id", 0);
        g.ple_image = (int32_t) m.num("ple.image_token_id", 0);   // (optional: older files have no such key)
        g.ple_head_dim = (int) m.num("embedding_length_per_layer_input", 0);
        g.ple_n_heads = (g.ple_ngram - 1) * g.ple_heads_per_ngram;
        if (g.ple_layer < 0 || g.ple_layer >= g.n_layer || !g.recurrent[(size_t) g.ple_layer]) {
            err = "the PLE layer is out of range or not a Gated DeltaNet layer";
            return false;
        }
        if (g.ple_ngram < 2 || g.ple_ngram > 8 || g.ple_n_heads < 1 || g.ple_n_heads > 64 || g.ple_conv_kernel < 2 ||
            g.ple_head_dim <= 0 || g.ple_n_heads * g.ple_head_dim != g.n_embd) {
            err = "unsupported PLE geometry (n-gram size, heads, conv kernel or row width)";
            return false;
        }
        if (m.count("ple.layer_multipliers") < (size_t) g.ple_ngram ||
            m.count("ple.head_offsets") < (size_t) g.ple_n_heads ||
            m.count("ple.head_vocab_sizes") < (size_t) g.ple_n_heads) {
            err = "the PLE hash arrays are shorter than the n-gram size or the head count";
            return false;
        }
        for (int i = 0; i < g.ple_ngram; ++i) g.ple_mult.push_back(m.u64("ple.layer_multipliers", (size_t) i));
        for (int h = 0; h < g.ple_n_heads; ++h) {
            g.ple_off.push_back(m.u64("ple.head_offsets", (size_t) h));
            g.ple_vocab.push_back(m.u64("ple.head_vocab_sizes", (size_t) h));
            if (g.ple_vocab.back() == 0 || g.ple_off.back() + g.ple_vocab.back() > (uint64_t) INT32_MAX) {
                err = "a PLE head range does not fit the int32 row index";
                return false;
            }
        }
    }

    // the order the rotary sections read an embedding row's components in (llm_graph_input_pos::set_input)
    const int64_t so = gguf_find_key(c, "qwen4exp.rope.section_order");
    if (so >= 0 && gguf_get_kv_type(c, so) == GGUF_TYPE_STRING) {
        const std::string order = gguf_get_val_str(c, so);
        if (order != "tyxz" && order != "zyxt") {
            err = "unknown rope.section_order '" + order + "'";
            return false;
        }
        g.rope_zyxt = order == "zyxt";
    }

    // the stop tokens (a scalar or an array in the GGUF's tokenizer keys)
    const int64_t ek = gguf_find_key(c, "tokenizer.ggml.eos_token_id");
    if (ek >= 0) {
        if (gguf_get_kv_type(c, ek) == GGUF_TYPE_ARRAY && gguf_get_arr_type(c, ek) == GGUF_TYPE_UINT32) {
            const uint32_t* v = (const uint32_t*) gguf_get_arr_data(c, ek);
            for (size_t i = 0; i < gguf_get_arr_n(c, ek); ++i) g.eos.push_back((int32_t) v[i]);
        } else if (gguf_get_kv_type(c, ek) == GGUF_TYPE_UINT32) {
            g.eos.push_back((int32_t) gguf_get_val_u32(c, ek));
        }
    }
    // the end set and the turn token, by the keys and by the tokens' text
    g.eog = g.eos;
    const int64_t tk = gguf_find_key(c, "tokenizer.ggml.eot_token_id");
    if (tk >= 0 && gguf_get_kv_type(c, tk) == GGUF_TYPE_UINT32) g.eog.push_back((int32_t) gguf_get_val_u32(c, tk));
    const int64_t vk = gguf_find_key(c, "tokenizer.ggml.tokens");
    if (vk >= 0 && gguf_get_kv_type(c, vk) == GGUF_TYPE_ARRAY && gguf_get_arr_type(c, vk) == GGUF_TYPE_STRING) {
        static const char* const ends[] = {"<|endoftext|>", "<|im_end|>", "<|fim_pad|>", "<|repo_name|>",
                                           "<|file_sep|>"};
        const size_t n = gguf_get_arr_n(c, vk);
        for (size_t i = 0; i < n; ++i) {
            const char* s = gguf_get_arr_str(c, vk, i);
            if (!s || s[0] != '<' || s[1] != '|') continue;
            if (std::strcmp(s, "<|im_start|>") == 0) g.im_start = (int32_t) i;
            if (std::strcmp(s, "<|image_pad|>") == 0) g.image_pad = (int32_t) i;
            if (std::strcmp(s, "<|vision_start|>") == 0) g.vision_start = (int32_t) i;
            if (std::strcmp(s, "<|vision_end|>") == 0) g.vision_end = (int32_t) i;
            for (const char* e : ends)
                if (std::strcmp(s, e) == 0) g.eog.push_back((int32_t) i);
        }
    }
    std::sort(g.eog.begin(), g.eog.end());
    g.eog.erase(std::unique(g.eog.begin(), g.eog.end()), g.eog.end());
    g.eog.erase(std::remove_if(g.eog.begin(), g.eog.end(), [&](int32_t t) { return t < 0 || t >= g.n_vocab; }),
                g.eog.end());
    return true;
}

bool Q4Metal::Impl::init_backends(std::string& err) {
    if (o.use_gpu) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!gpu_dev) gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        if (!gpu_dev) {
            err = "no Metal GPU found";
            return false;
        }
        gpu = ggml_backend_dev_init(gpu_dev, nullptr);
        if (!gpu) {
            err = "cannot start the Metal backend";
            return false;
        }
    }
    cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) {
        err = "cannot start the CPU backend";
        return false;
    }
    int threads = o.cpu_threads;
    if (threads <= 0) {
        int perf = 0;
        size_t sz = sizeof perf;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &sz, nullptr, 0) != 0 || perf <= 0)
            perf = (int) std::max(1u, std::thread::hardware_concurrency());
        threads = perf;
    }
    ggml_backend_cpu_set_n_threads(cpu, threads);
    std::vector<ggml_backend_t> be;
    if (gpu) be.push_back(gpu);
    be.push_back(cpu);
    sched = ggml_backend_sched_new(be.data(), nullptr, (int) be.size(), graph_size(o.n_ubatch), false, false);
    return sched != nullptr;
}

ggml_tensor* Q4Metal::Impl::w(const std::string& name) const { return wts.get(name); }

ggml_tensor* Q4Metal::Impl::wl(int il, const char* suffix) const {
    return w("blk." + std::to_string(il) + "." + suffix);
}

bool Q4Metal::Impl::load_weights(std::string& err) {
    // every trunk tensor resident, the routed experts included.  Left out: the n-gram table (mapped, map_table) and
    // the MTP block (not run yet)
    std::vector<std::pair<std::string, TensorLoc>> all;
    for (const auto& [name, l] : loc) {
        if (name == kTable || name == kTableScale) continue;
        if (name.rfind("blk.", 0) == 0 && std::strtol(name.c_str() + 4, nullptr, 10) >= g.n_layer) continue;
        if (!l.meta) continue;
        all.push_back({name, l});
    }
    std::sort(all.begin(), all.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    for (int fd : fds) fcntl(fd, F_NOCACHE, 1);   // the arenas are the cache; the page cache would hold a second copy
    if (!wts.load(all, gpu_dev, o.io_threads, err)) return false;
    st.weight_bytes = wts.bytes;

    // every tensor the graph reads must be there: fail at load, not mid-forward
    auto either = [&](const std::string& b, const char* merged, const char* x, const char* y) {
        if (w(b + merged)) return true;
        if (w(b + x) && w(b + y)) return true;
        err = std::string("the GGUF has neither ") + b + merged + " nor " + b + x + " + " + b + y;
        return false;
    };
    std::vector<std::string> need = {"token_embd.weight", "output_hc_norm.weight", "output_hc_down.weight",
                                     "output_hc_up.weight"};
    for (int l = 0; l < g.n_layer; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const char* s : {"hc_attn_norm.weight", "hc_attn_up.weight", "hc_ffn_norm.weight", "hc_ffn_up.weight",
                              "ffn_gate_inp.weight", "ffn_down_exps.weight", "ffn_gate_inp_shexp.weight",
                              "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
            need.push_back(b + s);
        if (!either(b, "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight") ||
            !either(b, "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight") ||
            !either(b, "ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"))
            return false;
        if (g.recurrent[(size_t) l]) {
            for (const char* s : {"ssm_conv1d.weight", "ssm_dt.bias", "ssm_a", "ssm_norm.weight", "ssm_out.weight"})
                need.push_back(b + s);
            if (!either(b, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight") ||
                !either(b, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight"))
                return false;
        } else {
            for (const char* s : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
                                  "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"})
                need.push_back(b + s);
        }
        if (l == g.ple_layer)
            for (const char* s : {"ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight",
                                  "ple_norm_conv.weight", "ple_conv1d.weight"})
                need.push_back(b + s);
    }
    for (const std::string& n : need)
        if (!w(n)) {
            err = "the GGUF has no " + n;
            return false;
        }
    for (int l = 0; l < g.n_layer; ++l) {
        const ggml_tensor* t = wl(l, "ssm_conv1d.weight");
        if (t && t->type != GGML_TYPE_F32) {
            err = "blk." + std::to_string(l) + ".ssm_conv1d.weight must be F32";
            return false;
        }
    }

    // what one decode token reads: every dense tensor once, the used experts of each layer, the head (the embedding
    // row it gathers is one row of token_embd; a tied output reads all of it)
    size_t dense = 0, routed = 0;
    const bool tied = !w("output.weight");
    for (const auto& [name, l] : all) {
        const size_t nb = ggml_nbytes(l.meta);
        if (name.find("_exps.") != std::string::npos) routed += nb;
        else if (name == "token_embd.weight" && !tied) continue;
        else dense += nb;
    }
    st.token_weight_bytes = dense + (size_t) ((double) routed * g.n_expert_used / g.n_expert);
    return true;
}

bool Q4Metal::Impl::map_table(std::string& err) {
    if (g.ple_layer < 0) return true;
    const auto it = loc.find(kTable);
    if (it == loc.end() || !it->second.meta) {
        err = std::string("the model reads an n-gram table, and no part holds ") + kTable +
              " (pass the table file with --ple)";
        return false;
    }
    const TensorLoc& l = it->second;
    ple_type = l.meta->type;
    ple_rows = l.meta->ne[1];
    uint64_t rows_needed = 0;
    for (int h = 0; h < g.ple_n_heads; ++h)
        rows_needed = std::max(rows_needed, g.ple_off[(size_t) h] + g.ple_vocab[(size_t) h]);
    if (l.meta->ne[0] != g.ple_head_dim || (uint64_t) ple_rows < rows_needed) {
        err = std::string(kTable) + " has the wrong row width or too few rows for the PLE head ranges";
        return false;
    }
    if (g.ple_head_dim % ggml_blck_size(ple_type) != 0 ||
        (ple_type != GGML_TYPE_F32 && !ggml_get_type_traits(ple_type)->to_float)) {
        err = std::string("the n-gram table's type ") + ggml_type_name(ple_type) + " cannot be read row by row";
        return false;
    }
    ple_row_bytes = ggml_row_size(ple_type, g.ple_head_dim);
    const size_t bytes = ggml_nbytes(l.meta);
    const size_t off0 = page_floor((size_t) l.offset);
    ple_map_len = (size_t) l.offset - off0 + bytes;
    // (the weights' descriptors read past the page cache; the table is the opposite case: a few rows a token, which
    // the page cache keeps)
    fcntl(l.fd, F_NOCACHE, 0);
    ple_map = mmap(nullptr, ple_map_len, PROT_READ, MAP_PRIVATE, l.fd, (off_t) off0);
    if (ple_map == MAP_FAILED) {
        ple_map = nullptr;
        err = "cannot map the n-gram table";
        return false;
    }
    madvise(ple_map, ple_map_len, MADV_RANDOM);
    ple_data = (const uint8_t*) ple_map + ((size_t) l.offset - off0);
    st.table_bytes = bytes;
    const auto sc = loc.find(kTableScale);
    if (sc != loc.end() && sc->second.meta) {
        if (sc->second.meta->type != GGML_TYPE_F32 ||
            pread(sc->second.fd, &ple_scale, sizeof(float), (off_t) sc->second.offset) != (ssize_t) sizeof(float)) {
            err = std::string(kTableScale) + " must be one F32 value";
            return false;
        }
        ple_has_scale = true;
    }
    return true;
}

// llama.cpp's llm_graph_input_qwen4exp_ple::set_input for one text sequence: the n-gram window of each token (an EOS
// or the sequence start cuts it), hashed per n-gram size into the heads' row ranges, the rows concatenated
bool Q4Metal::Impl::ple_rows_of(const int32_t* tok, bool rows, int n, std::vector<float>& out,
                                std::string& err) const {
    const int N = g.ple_ngram, G = g.ple_heads_per_ngram, d = g.ple_head_dim, nh = g.ple_n_heads;
    out.resize((size_t) nh * d * n);
    const ggml_to_float_t to_float = ple_type == GGML_TYPE_F32 ? nullptr : ggml_get_type_traits(ple_type)->to_float;
    // an embedding row stands in as the image token id, or EOS when the file names none (qwen4exp's PLE input)
    const int32_t row_tok = g.ple_image != 0 ? g.ple_image : g.ple_eos;
    auto tok_at = [&](int64_t q) -> int32_t {   // the id cell q hashes as
        if (q >= pos) return rows ? row_tok : tok[q - pos];
        return is_row[(size_t) q] ? row_tok : toks[(size_t) q];
    };
    std::vector<uint64_t> c((size_t) N);
    for (int i = 0; i < n; ++i) {
        const int64_t p = pos + i;
        c[0] = (uint64_t) (int64_t) tok_at(p);
        bool cut = false;
        for (int s = 1; s < N; ++s) {
            int64_t t = -1;
            if (!cut && p - s >= 0) t = tok_at(p - s);
            cut = cut || t < 0 || t == g.ple_eos;
            c[(size_t) s] = (uint64_t) (int64_t) (cut ? g.ple_eos : t);
        }
        for (int ng = 2; ng <= N; ++ng) {
            uint64_t mixed = c[0] * g.ple_mult[0];
            for (int j = 1; j < ng; ++j) mixed ^= c[(size_t) j] * g.ple_mult[(size_t) j];
            for (int k = 0; k < G; ++k) {
                const int h = (ng - 2) * G + k;
                const uint64_t row = mixed % g.ple_vocab[(size_t) h] + g.ple_off[(size_t) h];
                if (row >= (uint64_t) ple_rows) {
                    err = "a PLE row index is outside the n-gram table";
                    return false;
                }
                const uint8_t* src = ple_data + row * ple_row_bytes;
                float* dst = out.data() + ((size_t) i * nh + (size_t) h) * d;
                if (to_float) to_float(src, dst, d);
                else std::memcpy(dst, src, (size_t) d * sizeof(float));
            }
        }
    }
    if (ple_has_scale)
        for (float& v : out) v *= ple_scale;
    return true;
}

bool Q4Metal::Impl::init_state(std::string& err) {
    ggml_init_params ip{ggml_tensor_overhead() * (size_t) (g.n_layer * 8 + 8), nullptr, true};
    sctx = ggml_init(ip);
    ls.assign((size_t) g.n_layer, Q4LayerState{});
    const int64_t conv_dim = (int64_t) g.d_state * (2 * g.n_k_heads + g.n_v_heads);
    const int64_t S = (int64_t) g.hc * g.n_embd;
    const int64_t n_pool = std::max<int64_t>(1, g.idx_kpool > 0 ? n_ctx / g.idx_kpool : 1);
    const ggml_type kv_type = o.kv_f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    int n_attn = 0;
    for (int l = 0; l < g.n_layer; ++l) {
        Q4LayerState& s = ls[(size_t) l];
        if (g.recurrent[(size_t) l]) {
            s.conv = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, g.d_conv - 1, conv_dim, 1);
            s.ssm = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, (int64_t) g.d_state * g.d_state * g.n_v_heads);
            if (l == g.ple_layer)
                s.ple = ggml_new_tensor_3d(sctx, GGML_TYPE_F32, (int64_t) (g.ple_conv_kernel - 1) * g.ple_ngram, S, 1);
        } else {
            const int64_t nc = (int64_t) g.head_dim * g.n_head_kv;
            s.kc = ggml_new_tensor_2d(sctx, kv_type, nc, n_ctx + 1);
            s.vc = ggml_new_tensor_2d(sctx, kv_type, nc, n_ctx + 1);
            s.ik = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.idx_dim, n_ctx);
            s.pooled = ggml_new_tensor_2d(sctx, GGML_TYPE_F32, g.idx_dim, n_pool);
            ++n_attn;
        }
    }
    if (n_attn > 0) pool_tab = ggml_new_tensor_2d(sctx, GGML_TYPE_I32, g.idx_kpool, n_pool);
    ggml_backend_buffer_type_t bt = gpu_dev ? ggml_backend_dev_buffer_type(gpu_dev) : ggml_backend_cpu_buffer_type();
    sbuf = ggml_backend_alloc_ctx_tensors_from_buft(sctx, bt);
    if (!sbuf) {
        err = "cannot allocate the KV cache and state for " + std::to_string(n_ctx) + " tokens";
        return false;
    }
    ggml_backend_buffer_clear(sbuf, 0);   // the recurrent states and the null cells start at zero
    if (pool_tab) {
        std::vector<int32_t> tab((size_t) (g.idx_kpool * n_pool));
        for (size_t i = 0; i < tab.size(); ++i) tab[i] = (int32_t) i;
        ggml_backend_tensor_set(pool_tab, tab.data(), 0, tab.size() * sizeof(int32_t));
    }
    st.state_bytes = ggml_backend_buffer_get_size(sbuf);
    st.token_state_bytes = (size_t) n_attn * ((size_t) 2 * g.head_dim * g.n_head_kv * ggml_type_size(kv_type) +
                                              (size_t) g.idx_dim * sizeof(float) +
                                              (size_t) g.idx_dim * sizeof(float) / (size_t) std::max(1, g.idx_kpool));
    return true;
}

void Q4Metal::Impl::zero_recurrent() {
    for (Q4LayerState& s : ls)
        for (ggml_tensor* t : {s.conv, s.ssm, s.ple})
            if (t) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
}

}  // namespace maya::metal
