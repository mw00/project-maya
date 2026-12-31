// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// Qwen4 MoE model loading and checking: see q4_model.h.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp (load_arch_hparams,
// load_arch_tensors), the generic keys of src/llama-model.cpp (load_hparams, load_tensors, create_tensor,
// nextn_flags), the tensor rules of src/llama-model-loader.cpp (create_tensor, done_getting_tensors), and the MTP
// draft model of common/speculative.cpp; docs/maya-core/SPEC.md.

#include "q4_model.h"
#include "include/maya/variant_validate.h"
#include "q4_check.h"
#include "src/exec/program.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <sstream>

namespace q4 {

namespace {

std::string fmt(const char * f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

constexpr uint32_t k_max_ple_ngram = 8;
constexpr uint32_t k_max_ple_heads = 64;

std::string blk(uint32_t il, const char * name) { return fmt("blk.%u.%s", il, name); }
std::string wname(const std::string & base) { return base + ".weight"; }

// ---------------------------------------------------------------------------------------------------------------
// file names

bool starts_with(const std::string & s, const std::string & p) { return s.compare(0, p.size(), p) == 0; }

bool ends_with(const std::string & s, const std::string & t) {
    return s.size() >= t.size() && s.compare(s.size() - t.size(), t.size(), t) == 0;
}

// the directory separators: Windows takes both, POSIX only '/' (a backslash is a character of a file name there)
#ifdef _WIN32
constexpr const char * k_path_seps = "/\\";
#else
constexpr const char * k_path_seps = "/";
#endif

std::string dir_of(const std::string & path) {
    const size_t p = path.find_last_of(k_path_seps);
    return p == std::string::npos ? std::string(".") : path.substr(0, p == 0 ? 1 : p);
}

std::string base_name(const std::string & path) {
    const size_t p = path.find_last_of(k_path_seps);
    return p == std::string::npos ? path : path.substr(p + 1);
}

// dir + name, with the separator the directory already uses (a Windows path may have either)
std::string join_path(const std::string & dir, const std::string & name) {
    if (dir.empty() || dir == ".") {
        return name;
    }
    const size_t p = dir.find_last_of(k_path_seps);
    if (p == dir.size() - 1) {
        return dir + name;
    }
    return dir + (p == std::string::npos ? '/' : dir[p]) + name;
}

// drops the "-00001-of-00003" of a split part's name (without ".gguf")
void strip_split_suffix(std::string & s) {
    if (s.size() > 15 && s[s.size() - 15] == '-' && s.compare(s.size() - 9, 4, "-of-") == 0) {
        bool digits = true;
        for (size_t i = s.size() - 14; i < s.size(); ++i) {
            if (i >= s.size() - 9 && i < s.size() - 5) {
                continue;
            }
            digits = digits && s[i] >= '0' && s[i] <= '9';
        }
        if (digits) {
            s.resize(s.size() - 15);
        }
    }
}

// The model's name as its sidecar files carry it: the file name without ".gguf", without the "-0000N-of-0000M" of
// a split part and without the "no-ple-" prefix of a model converted with --no-ple.
std::string model_stem(const std::string & file) {
    std::string s = file;
    if (ends_with(s, ".gguf")) {
        s.resize(s.size() - 5);
    }
    strip_split_suffix(s);
    if (starts_with(s, "no-ple-")) {
        s = s.substr(7);
    }
    return s;
}

// The bits of a file name's quantization tag, as common/download.cpp reads them (get_gguf_split_info,
// extract_quant_bits): the tag is the last run of letters, digits and '_' after a '-' or '.' that ends the name
// (without ".gguf" and a split part's "-0000N-of-0000M"), the bits the number at its first digit ("Q4_K_M" 4,
// "BF16" 16, "Q8_0" 8); 0 without one.
int quant_bits(const std::string & file) {
    std::string s = base_name(file);
    if (!ends_with(s, ".gguf")) {
        return 0;
    }
    s.resize(s.size() - 5);
    strip_split_suffix(s);
    auto word = [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
    size_t i = s.size();
    while (i > 0 && word(s[i - 1])) {
        --i;
    }
    if (i == 0 || i == s.size() || (s[i - 1] != '-' && s[i - 1] != '.')) {
        return 0;
    }
    size_t d = s.find_first_of("0123456789", i);
    int    v = 0;
    for (; d < s.size() && s[d] >= '0' && s[d] <= '9' && v < 1000000; ++d) {
        v = v * 10 + (s[d] - '0');
    }
    return v;
}

// Of several files beside the model that all fit it, the one llama.cpp's find_best_sibling (common/download.cpp)
// takes for a model from Hugging Face: the closest to the model file in quantization bits, the first by name when
// that ties (names in name order). how: for the note.
size_t closest_sibling(const std::vector<std::string> & names, const std::string & model_file, std::string & how) {
    const int mb   = quant_bits(model_file);
    size_t    best = 0;
    int       diff = 0;
    for (size_t i = 0; i < names.size(); ++i) {
        const int d = std::abs(quant_bits(names[i]) - mb);
        if (i == 0 || d < diff) {
            best = i;
            diff = d;
        }
    }
    size_t n_best = 0;
    for (const std::string & n : names) {
        n_best += std::abs(quant_bits(n) - mb) == diff ? 1 : 0;
    }
    how = n_best == 1 ? fmt("the closest in quantization of the %zu that fit it", names.size())
                      : fmt("the first by name of the %zu that fit it, %zu as close in quantization", names.size(),
                            n_best);
    return best;
}

// ---------------------------------------------------------------------------------------------------------------
// hyperparameters

// Reads the hyperparameters of a qwen4exp file (all but n_vocab, which the embedding sets). The per-layer arrays have
// block_count entries. When validated_prefix is supplied from H1 identity verification (P0-03), enforce agreement
// and derive all metadata keys from that same validated prefix.
void read_hparams(const gguf_model_file & f, const std::string & path, hparams & hp, std::vector<std::string> & notes,
                  const std::string & validated_prefix = std::string()) {
    if (!f.get("general.architecture", hp.arch)) {
        throw error(path + ": the file has no general.architecture key, so it is not a model GGUF");
    }
    if (hp.arch != "qwen4exp") {
        throw error(path + ": maya-core runs Qwen4 MoE models (GGUF architecture \"qwen4exp\"), this file is \"" +
                    hp.arch + "\"");
    }
    if (!validated_prefix.empty() && validated_prefix != hp.arch) {
        throw error(path + ": validated metadata prefix \"" + validated_prefix +
                    "\" disagrees with GGUF architecture \"" + hp.arch + "\"");
    }
    f.get("general.name", hp.name);
    f.get("tokenizer.ggml.pre", hp.tokenizer_pre);
    std::string chat_tmpl;
    f.get("tokenizer.chat_template", chat_tmpl);
    // Unified Qwen4 vs retired Qwen3.8/Qwen3.5 signal classifier shared with inspect.cpp (P0-03).
    bool qwen_retired = false;
    std::string qwen_reason;
    if (maya::variant::classify_qwen4_signal(hp.tokenizer_pre, chat_tmpl, hp.name, qwen_retired, qwen_reason)) {
        hp.fam = family::qwen4;
    } else if (qwen_reason.rfind("tokenizer.ggml.pre=", 0) == 0 || qwen_reason.rfind("general.name=", 0) == 0) {
        hp.fam = family::qwen38;
        throw error(path + ": Qwen3.8 / Qwen3.5 is retired in Maya-Core v2 (" + qwen_reason +
                    "); use Maya-Core v1.2.45 for Qwen3.8 models");
    } else {
        hp.fam = family::unknown;
    }

    const std::string a = (!validated_prefix.empty() ? validated_prefix : hp.arch) + ".";
    auto key = [&](const char * k) { return a + k; };
    auto reject_bool_int = [&](const std::string & k) {
        const gguf_kv * kv = f.kv(k);
        if (!kv) return;
        if (kv->type == gv::boolean || (kv->type == gv::arr && kv->arr_type == gv::boolean)) {
            throw error(path + ": boolean GGUF key " + k + " cannot be used as an integer");
        }
    };
    auto need = [&](const std::string & k, auto & v) {
        reject_bool_int(k);
        if (!f.get(k, v)) {
            throw error(path + ": missing key " + k);
        }
    };
    auto need_nonzero = [&](const std::string & k, uint32_t & v) {
        need(k, v);
        if (v == 0) {
            throw error(path + ": " + k + " must be greater than zero");
        }
    };
    // a per-layer key the specification reads into an array but uses at layer 0 only (LLAMA_LOAD_LOCALS, and the
    // graph's n_expert_used): every layer gets layer 0's value, and a file whose layers differ is noted
    auto layer0 = [&](const std::string & k, std::vector<uint32_t> & v) {
        bool same = true;
        for (uint32_t x : v) {
            same = same && x == v[0];
        }
        if (!same) {
            notes.push_back(fmt("%s varies by layer; the specification uses layer 0's value (%u) on every layer",
                                k.c_str(), v[0]));
            std::fill(v.begin(), v.end(), v[0]);
        }
    };

    // ---------------------------------------------------------------------------------------------------------
    // sizes

    need(key("context_length"), hp.n_ctx_train);
    need_nonzero(key("embedding_length"), hp.n_embd);
    need_nonzero(key("block_count"), hp.n_layer_all);
    reject_bool_int(key("nextn_predict_layers"));
    f.get(key("nextn_predict_layers"), hp.n_nextn);
    if (hp.n_nextn >= hp.n_layer_all) {
        throw error(path + fmt(": nextn_predict_layers (%u) leaves no trunk layer of %u", hp.n_nextn, hp.n_layer_all));
    }
    hp.n_layer = hp.n_layer_all - hp.n_nextn;
    const uint32_t L = hp.n_layer_all;

    need(key("attention.layer_norm_rms_epsilon"), hp.f_norm_rms_eps);

    // MoE only (decision 3 of the plan)
    reject_bool_int(key("expert_count"));
    f.get(key("expert_count"), hp.n_expert);
    if (hp.n_expert == 0) {
        throw error(path + ": this is the dense Qwen4 (expert_count 0, Qwen4ForCausalLM). maya-core runs the "
                           "Qwen4 MoE models only.");
    }
    reject_bool_int(key("expert_used_count"));
    if (!f.get_key_or_arr(key("expert_used_count"), hp.n_expert_used, L)) {
        throw error(path + ": missing key " + key("expert_used_count"));
    }
    {
        // the generic loader checks the largest count; the graph routes every layer by layer 0's
        const uint32_t mx = *std::max_element(hp.n_expert_used.begin(), hp.n_expert_used.end());
        if (mx == 0 || mx > hp.n_expert || hp.n_expert_used[0] == 0) {
            throw error(path + fmt(": expert_used_count must be between 1 and expert_count (%u) (layer 0: %u, "
                                   "largest: %u)", hp.n_expert, hp.n_expert_used[0], mx));
        }
        layer0(key("expert_used_count"), hp.n_expert_used);
    }
    std::vector<uint32_t> n_ff;
    f.get_key_or_arr(key("feed_forward_length"), n_ff, L);
    const uint32_t n_ff0 = n_ff.empty() ? 0 : n_ff[0];
    {
        // n_ff_exp() ? n_ff_exp() : n_ff / max(n_expert_used, 1), all at layer 0 (qwen4exp.cpp load_block)
        std::vector<uint32_t> ff_exp;
        f.get_key_or_arr(key("expert_feed_forward_length"), ff_exp, L);
        if (!ff_exp.empty()) {
            layer0(key("expert_feed_forward_length"), ff_exp);
        }
        uint32_t v = ff_exp.empty() ? 0 : ff_exp[0];
        if (v == 0) {
            v = n_ff0 / std::max<uint32_t>(hp.n_expert_used[0], 1);
        }
        if (v == 0) {
            throw error(path + ": the expert width is 0: " + key("expert_feed_forward_length") + " is absent or 0, and " +
                        key("feed_forward_length") + " / " + key("expert_used_count") + " gives 0");
        }
        hp.n_ff_exp.assign(L, v);
    }
    if (!f.get(key("expert_shared_feed_forward_length"), hp.n_ff_shexp) || hp.n_ff_shexp == 0) {
        hp.n_ff_shexp = n_ff0;  // n_ff_shexp ? n_ff_shexp : n_ff
    }
    // the generic loader reads the group keys for every architecture, so they apply here too
    f.get(key("expert_group_count"), hp.n_expert_groups);
    f.get(key("expert_group_used_count"), hp.n_group_used);
    if (hp.n_expert_groups >= hp.n_expert ||
        (hp.n_expert_groups > 1 && (hp.n_expert % hp.n_expert_groups != 0 || hp.n_group_used == 0 ||
                                    hp.n_group_used >= hp.n_expert_groups))) {
        throw error(path + fmt(": %u experts in %u groups (%u used) is not a valid grouping", hp.n_expert,
                               hp.n_expert_groups, hp.n_group_used));
    }

    // attention geometry
    if (!f.get_key_or_arr(key("attention.head_count"), hp.n_head, L)) {
        throw error(path + ": missing key " + key("attention.head_count"));
    }
    if (hp.n_head[0] == 0) {
        throw error(path + ": attention.head_count must be greater than zero");
    }
    layer0(key("attention.head_count"), hp.n_head);
    // head_count_kv defaults to head_count
    if (f.get_key_or_arr(key("attention.head_count_kv"), hp.n_head_kv, L)) {
        if (hp.n_head_kv[0] == 0) {
            throw error(path + ": attention.head_count_kv must be greater than zero");
        }
        layer0(key("attention.head_count_kv"), hp.n_head_kv);
    } else {
        hp.n_head_kv = hp.n_head;
    }
    // key_length and value_length default to n_embd / head_count each (not to each other)
    hp.head_dim = hp.n_embd / hp.n_head[0];
    f.get(key("attention.key_length"), hp.head_dim);
    uint32_t head_dim_v = hp.n_embd / hp.n_head[0];
    f.get(key("attention.value_length"), head_dim_v);
    if (head_dim_v != hp.head_dim) {
        throw error(path + fmt(": key_length %u and value_length %u differ; qwen4exp needs them equal", hp.head_dim,
                               head_dim_v));
    }
    f.get(key("attention.scale"), hp.attn_scale);

    // rope
    hp.n_rot = hp.head_dim;
    f.get(key("rope.dimension_count"), hp.n_rot);
    if (hp.n_rot > hp.head_dim || hp.n_rot % 2 != 0) {
        throw error(path + fmt(": rope.dimension_count %u does not fit head size %u", hp.n_rot, hp.head_dim));
    }
    {
        std::vector<uint32_t> sec;
        if (!f.get_key_or_arr(key("rope.dimension_sections"), sec, 4)) {
            throw error(path + ": missing key " + key("rope.dimension_sections"));
        }
        for (int i = 0; i < 4; ++i) {
            hp.rope_sections[i] = (int32_t) sec[i];
        }
    }
    f.get(key("rope.freq_base"), hp.rope_freq_base);
    {
        std::string st = "linear";
        f.get(key("rope.scaling.type"), st);
        if (st == "none") {
            hp.rope_scale_type = rope_scaling::none;
        } else if (st == "linear") {
            hp.rope_scale_type = rope_scaling::linear;
        } else if (st == "yarn") {
            hp.rope_scale_type = rope_scaling::yarn;
        } else {
            throw error(path + ": rope scaling \"" + st + "\" is not supported by maya-core");
        }
        float factor = 0.0f;
        if (!f.get(key("rope.scaling.factor"), factor)) {
            f.get(key("rope.scale_linear"), factor);
        }
        hp.rope_freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
        hp.n_ctx_orig_yarn = hp.n_ctx_train;
        f.get(key("rope.scaling.original_context_length"), hp.n_ctx_orig_yarn);
        f.get(key("rope.scaling.attn_factor"), hp.rope_attn_factor);
        f.get(key("rope.scaling.yarn_ext_factor"), hp.yarn_ext_factor);
        f.get(key("rope.scaling.yarn_attn_factor"), hp.yarn_attn_factor);
        f.get(key("rope.scaling.yarn_beta_fast"), hp.yarn_beta_fast);
        f.get(key("rope.scaling.yarn_beta_slow"), hp.yarn_beta_slow);
    }

    // gated DeltaNet
    need_nonzero(key("ssm.conv_kernel"), hp.ssm_d_conv);
    need_nonzero(key("ssm.inner_size"), hp.ssm_d_inner);
    need_nonzero(key("ssm.state_size"), hp.ssm_d_state);
    need_nonzero(key("ssm.time_step_rank"), hp.ssm_dt_rank);
    need_nonzero(key("ssm.group_count"), hp.ssm_n_group);
    if (hp.ssm_d_state * hp.ssm_dt_rank != hp.ssm_d_inner) {
        throw error(path + fmt(": ssm state %u x time_step_rank %u != inner size %u", hp.ssm_d_state, hp.ssm_dt_rank,
                               hp.ssm_d_inner));
    }
    if (hp.ssm_dt_rank % hp.ssm_n_group != 0) {
        throw error(path + fmt(": %u value heads do not divide into %u key heads", hp.ssm_dt_rank, hp.ssm_n_group));
    }

    // hyper-connections
    need(key("hyper_connection.count"), hp.hc_mult);
    if (hp.hc_mult <= 1) {
        throw error(path + fmt(": hyper_connection.count must be greater than one, got %u", hp.hc_mult));
    }
    need_nonzero(key("hyper_connection.low_rank"), hp.hc_low_rank);

    // QSA indexer
    need_nonzero(key("attention.indexer.head_count"), hp.indexer_n_head);
    need_nonzero(key("attention.indexer.key_length"), hp.indexer_head_size);
    need_nonzero(key("attention.indexer.top_k"), hp.indexer_top_k);
    if (!f.get_key_or_arr(key("attention.compress_ratios"), hp.compress_ratios, L)) {
        hp.compress_ratios.assign(L, 0);
    }
    hp.kpool = 0;
    for (uint32_t il = 0; il < L; ++il) {
        const uint32_t r = hp.compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hp.kpool != 0 && r != hp.kpool) {
            throw error(path + fmt(": QSA layers must share one compress ratio, got %u and %u", hp.kpool, r));
        }
        hp.kpool = r;
    }
    if (hp.kpool == 1 || (hp.kpool > 0 && hp.indexer_top_k % hp.kpool != 0)) {
        throw error(path + fmt(": QSA needs a compress ratio above 1 that divides the top-k budget, got %u and %u",
                               hp.kpool, hp.indexer_top_k));
    }
    if (hp.kpool > 0 && hp.indexer_head_size < hp.n_rot) {
        throw error(path + fmt(": the indexer key length %u is shorter than the rotary width %u", hp.indexer_head_size,
                               hp.n_rot));
    }

    // layer kinds: linear attention everywhere except every full_attention_interval-th trunk layer
    hp.is_recr.assign(L, 0);
    {
        if (f.has(key("attention.recurrent_layers"))) {
            f.get_bool_key_or_arr(key("attention.recurrent_layers"), hp.is_recr, L);
        } else {
            uint32_t interval = 4;
            f.get(key("full_attention_interval"), interval);
            if (interval == 0) {
                throw error(path + ": full_attention_interval must be greater than zero");
            }
            for (uint32_t il = 0; il < L; ++il) {
                hp.is_recr[il] = (il < hp.n_layer && (il + 1) % interval != 0) ? 1 : 0;
            }
        }
    }

    // PLE n-gram hash embeddings: the key group is absent when the model has none
    hp.is_ple.assign(L, 0);
    {
        uint64_t n_ple = 0;
        f.arr_len(key("ple.layers"), n_ple);
        if (n_ple > 0) {
            f.get_arr_strict(key("ple.layers"), hp.ple_layers);
            if (hp.ple_layers.size() != 1) {
                throw error(path + fmt(": ple.layers lists %zu layers, but only one PLE layer is supported",
                                       hp.ple_layers.size()));
            }
            for (uint32_t il : hp.ple_layers) {
                if (il >= L) {
                    throw error(path + fmt(": PLE layer %u is out of range", il));
                }
                hp.is_ple[il] = 1;
            }
            need(key("ple.ngram_size"), hp.ple_ngram_size);
            need(key("ple.heads_per_ngram"), hp.ple_heads_per_ngram);
            need_nonzero(key("ple.conv_kernel"), hp.ple_conv_kernel);
            need(key("ple.eos_token_id"), hp.ple_eos_token_id);
            f.get(key("ple.image_token_id"), hp.ple_image_token_id);
            need_nonzero(key("embedding_length_per_layer_input"), hp.ple_head_dim);
            if (hp.ple_ngram_size < 2 || hp.ple_ngram_size > k_max_ple_ngram) {
                throw error(path + fmt(": PLE n-gram size %u is out of range", hp.ple_ngram_size));
            }
            hp.ple_n_heads = (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
            if (hp.ple_n_heads == 0 || hp.ple_n_heads > k_max_ple_heads) {
                throw error(path + fmt(": PLE head count %u is out of range", hp.ple_n_heads));
            }
            if (hp.ple_head_dim * hp.ple_n_heads != hp.n_embd) {
                throw error(path + fmt(": %u PLE heads of %u do not make the hidden size %u", hp.ple_n_heads,
                                       hp.ple_head_dim, hp.n_embd));
            }
            f.get_arr_strict(key("ple.layer_multipliers"), hp.ple_multipliers);
            if (hp.ple_multipliers.size() < hp.ple_ngram_size) {
                throw error(path + fmt(": ple.layer_multipliers has %zu entries, at least %u are required",
                                       hp.ple_multipliers.size(), hp.ple_ngram_size));
            }
            std::vector<uint64_t> offs, sizes;
            f.get_arr_strict(key("ple.head_offsets"), offs);
            f.get_arr_strict(key("ple.head_vocab_sizes"), sizes);
            if (offs.size() < hp.ple_n_heads || sizes.size() < hp.ple_n_heads) {
                throw error(path + fmt(": the PLE head ranges list fewer than %u heads", hp.ple_n_heads));
            }
            hp.ple_head_offsets.resize(hp.ple_n_heads);
            hp.ple_head_vocab_sizes.resize(hp.ple_n_heads);
            for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
                const uint64_t lim = (uint64_t) std::numeric_limits<int32_t>::max();
                if (sizes[h] == 0 || offs[h] > lim || sizes[h] > lim || offs[h] + sizes[h] > lim) {
                    throw error(path + fmt(": PLE head %u range does not fit a 32-bit row index", h));
                }
                hp.ple_head_offsets[h]     = (uint32_t) offs[h];
                hp.ple_head_vocab_sizes[h] = (uint32_t) sizes[h];
            }
        }
    }
    for (uint32_t il = 0; il < L; ++il) {
        if (hp.is_ple[il] && !hp.is_recr[il]) {
            throw error(path + fmt(": PLE layer %u is not a linear attention layer", il));
        }
    }
}

// rows of the PLE table the head ranges index
int64_t ple_rows_needed(const hparams & hp) {
    int64_t rows = 0;
    for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
        rows = std::max<int64_t>(rows, (int64_t) hp.ple_head_offsets[h] + hp.ple_head_vocab_sizes[h]);
    }
    return rows;
}

// ---------------------------------------------------------------------------------------------------------------
// tensors

// Whether llama.cpp multiplies by this qwen4exp weight with a matmul (the op of its LLM_TENSOR_INFOS entry is
// GGML_OP_MUL_MAT or GGML_OP_MUL_MAT_ID): every ".weight" but the two embedding tables (GGML_OP_GET_ROWS), the norms
// (GGML_OP_MUL; each has "norm" in its last name part) and ssm_conv1d (GGML_OP_SSM_CONV).
bool is_matmul_weight(const std::string & name) {
    if (!ends_with(name, ".weight") || name == "token_embd.weight" || name == k_ple_table_tensor) {
        return false;
    }
    const std::string base = name.substr(0, name.size() - 7);
    const size_t      dot  = base.rfind('.');
    const std::string last = dot == std::string::npos ? base : base.substr(dot + 1);
    return last.find("norm") == std::string::npos && last != "ssm_conv1d";
}

// The weight a scale tensor belongs to: "<w>.scale" and "<w>.input_scale" scale "<w>.weight"; empty for other names.
std::string scaled_weight(const std::string & name) {
    for (const char * suffix : {".scale", ".input_scale"}) {
        const size_t n = std::strlen(suffix);
        if (name.size() > n && ends_with(name, suffix)) {
            return name.substr(0, name.size() - n) + ".weight";
        }
    }
    return {};
}

// the types whose values are only meaningful with a "<base>.scale" (ggml_needs_scale)
bool needs_scale(uint32_t type) { return type == T_NVFP4 || type == T_F8_E4M3; }

// a type's name as the plan and the model cards write it ("F8_E4M3", "NVFP4")
std::string type_upper(uint32_t type) {
    std::string s = type_name(type);
    for (char & c : s) {
        if (c >= 'a' && c <= 'z') {
            c = (char) (c - 'a' + 'A');
        }
    }
    return s;
}

// Binds the tensors of one file set by name and shape, and remembers which ones were asked for: as llama.cpp's
// loader, a file holding a tensor the architecture never asks for is refused (done_getting_tensors).
class binder {
public:
    binder(const gguf_model_file & f, const std::string & path) : f_(f), path_(path) {}

    bool has(const std::string & name) const { return f_.tensor(name) != nullptr; }

    // shape in ggml order; flat_ok: the tensor may be stored with its dimensions merged, as TENSOR_ALLOW_RESHAPE
    // allows (the element count must match)
    const gguf_tensor * get(const std::string & name, const std::vector<int64_t> & shape, bool required,
                            bool flat_ok = false) {
        const gguf_tensor * t = f_.tensor(name);
        if (!t) {
            if (required) {
                throw error(path_ + ": missing tensor " + name);
            }
            return nullptr;
        }
        int64_t want_n = 1;
        for (int64_t d : shape) {
            want_n *= d;
        }
        bool ok = true;
        for (size_t d = 0; d < 4; ++d) {
            const int64_t want = d < shape.size() ? shape[d] : 1;
            ok = ok && t->ne[d] == want;
        }
        if (!ok && !(flat_ok && t->nelements() == want_n)) {
            std::ostringstream o;
            o << "[";
            for (size_t d = 0; d < shape.size(); ++d) {
                o << (d ? ", " : "") << shape[d];
            }
            o << "]";
            throw error(path_ + ": tensor " + name + " has shape " + t->shape_str() + ", expected " + o.str());
        }
        used_.insert(name);
        ++slots_;
        return t;
    }
    void use(const gguf_tensor * t) {
        if (t) {
            used_.insert(t->name);
            ++slots_;
        }
    }
    const std::set<std::string> & used_names() const noexcept { return used_; }
    size_t                        bound_slots() const noexcept { return slots_; }

    // done_getting_tensors (src/llama-model-loader.cpp:1550-1580): a tensor of a type that needs a scale (NVFP4,
    // F8_E4M3) has its "<base>.scale", and every tensor of the files was asked for, in that order. llama.cpp also
    // takes the optional "<w>.scale" and "<w>.input_scale" of every matmul weight (create_tensor,
    // src/llama-model.cpp:2511-2562) and multiplies the matmul by them (ggml_mul_mat_ext in build_lora_mm,
    // src/llama-graph.cpp:1913); maya-core applies no such scale yet, so it refuses a file with one rather than
    // give other numbers, and names the weight's type when the type needs the scale (plan 4.1). The PLE table's scale
    // is a qwen4exp tensor of its own (per_layer_token_embd.scale) and is applied.
    void finish() const {
        for (const gguf_tensor & t : f_.tensors()) {
            if (!used_.count(t.name) || !needs_scale(t.type)) {
                continue;
            }
            std::string base = t.name;
            if (ends_with(base, ".weight")) {
                base.resize(base.size() - 7);
            }
            const gguf_tensor * s = f_.tensor(base + ".scale");
            if (!s) {
                throw error(path_ + fmt(": tensor %s of type %s requires a weight scale, but %s.scale is missing",
                                        t.name.c_str(), type_name(t.type), base.c_str()));
            }
            if (!used_.count(s->name)) {
                throw error(path_ + ": tensor " + t.name + " (in " + f_.part_path(t.part) + ") is " +
                            type_upper(t.type) + " with a weight scale (" + s->name +
                            "); maya-core does not apply weight scales yet");
            }
        }
        for (const gguf_tensor & t : f_.tensors()) {
            if (used_.count(t.name)) {
                continue;
            }
            const std::string where = path_ + ": tensor " + t.name + " (in " + f_.part_path(t.part) + ") ";
            const std::string w     = scaled_weight(t.name);
            if (!w.empty() && used_.count(w) && is_matmul_weight(w)) {
                throw error(where + "is a weight scale: llama.cpp multiplies the matmul of " + w +
                            " by it, and maya-core does not apply weight scales yet");
            }
            throw error(where + "is not used: it is not part of a qwen4exp model as llama.cpp loads one, and "
                                "llama.cpp refuses a file with a tensor it does not load");
        }
    }

private:
    const gguf_model_file & f_;
    std::string             path_;
    std::set<std::string>   used_;
    size_t                  slots_ = 0;
};

// The module maps each named tensor to a block slot. Keep the file and
// validation errors on the host, including during optional draft binding.
void load_block(binder &b, const hparams &hp, uint32_t il, bool required, layer_tensors &lt,
                const model_program &program) {
    using slot = const gguf_tensor *layer_tensors::*;
    static constexpr slot slots[] = {
        &layer_tensors::hc_attn_norm,
        &layer_tensors::hc_attn_up,
        &layer_tensors::hc_attn_down_inject,
        &layer_tensors::hc_attn_down,
        &layer_tensors::hc_attn_inject,
        &layer_tensors::hc_ffn_norm,
        &layer_tensors::hc_ffn_up,
        &layer_tensors::hc_ffn_down_inject,
        &layer_tensors::hc_ffn_down,
        &layer_tensors::hc_ffn_inject,
        &layer_tensors::wq,
        &layer_tensors::wk,
        &layer_tensors::wv,
        &layer_tensors::wqkv,
        &layer_tensors::bq,
        &layer_tensors::bk,
        &layer_tensors::bv,
        &layer_tensors::bqkv,
        &layer_tensors::wo,
        &layer_tensors::attn_q_norm,
        &layer_tensors::attn_k_norm,
        &layer_tensors::idx_q_proj,
        &layer_tensors::idx_k_proj,
        &layer_tensors::idx_q_norm,
        &layer_tensors::idx_k_norm,
        &layer_tensors::wqkv_gate,
        &layer_tensors::wqkv_lin,
        &layer_tensors::wgate_lin,
        &layer_tensors::ssm_conv1d,
        &layer_tensors::ssm_dt,
        &layer_tensors::ssm_a,
        &layer_tensors::ssm_beta_alpha,
        &layer_tensors::ssm_beta,
        &layer_tensors::ssm_alpha,
        &layer_tensors::ssm_norm,
        &layer_tensors::ssm_out,
        &layer_tensors::ple_key,
        &layer_tensors::ple_value,
        &layer_tensors::ple_norm_key,
        &layer_tensors::ple_norm_query,
        &layer_tensors::ple_norm_conv,
        &layer_tensors::ple_conv1d,
        &layer_tensors::ffn_gate_inp,
        &layer_tensors::ffn_gate_up_exps,
        &layer_tensors::ffn_gate_exps,
        &layer_tensors::ffn_up_exps,
        &layer_tensors::ffn_down_exps,
        &layer_tensors::ffn_gate_inp_shexp,
        &layer_tensors::ffn_gate_shexp,
        &layer_tensors::ffn_up_shexp,
        &layer_tensors::ffn_down_shexp,
        &layer_tensors::nextn_eh_proj,
        &layer_tensors::nextn_eh_proj_embd,
        &layer_tensors::nextn_eh_proj_hidden,
        &layer_tensors::nextn_enorm,
        &layer_tensors::nextn_hnorm,
        &layer_tensors::nextn_hc_head_norm,
        &layer_tensors::nextn_hc_head_down,
        &layer_tensors::nextn_hc_head_up,
    };
    static_assert(sizeof slots / sizeof *slots == MAYA_WEIGHT_COUNT);
    struct mapping {
        binder &source;
        layer_tensors &layer;
        std::exception_ptr error;
    } ctx{b, lt, {}};
    maya_binder desc{sizeof desc, il, required, il >= hp.n_layer, hp.is_recr[il], hp.is_ple[il],
        hp.n_embd, hp.hc_mult, hp.hc_low_rank, hp.n_ff_exp[0], hp.n_ff_shexp, hp.gdn_value_dim(),
        hp.gdn_conv_dim(), hp.ssm_dt_rank, hp.head_dim, hp.n_head[0], hp.n_head_kv[0], hp.indexer_head_size,
        hp.indexer_n_head, hp.ssm_d_conv, hp.ssm_d_state, hp.ple_conv_kernel, hp.n_expert, &ctx,
        [](void *user, uint32_t role, const char *name, const int64_t *dims, size_t rank, int needed, int flat) {
            auto &m = *static_cast<mapping *>(user);
            if (role >= MAYA_WEIGHT_COUNT) return -1;
            try {
                auto &dest = m.layer.*slots[role];
                dest = m.source.get(name, std::vector<int64_t>(dims, dims + rank), needed != 0, flat != 0);
                return dest ? 1 : 0;
            } catch (...) {
                m.error = std::current_exception();
                return -1;
            }
        }};
    int rc = program.bind(desc);
    if (ctx.error) std::rethrow_exception(ctx.error);
    if (rc) throw error("could not bind layer " + std::to_string(il));
}

// token_embd sets the vocabulary size; output is optional (tied to the embedding when absent)
void load_embd_output(binder & b, const gguf_model_file & f, const std::string & path, hparams & hp,
                      const gguf_tensor *& tok_embd, const gguf_tensor *& output, bool & tied) {
    const gguf_tensor * t = f.tensor("token_embd.weight");
    if (!t) {
        throw error(path + ": missing tensor token_embd.weight");
    }
    if (t->ne[0] != hp.n_embd || t->ne[1] < 1 || t->ne[2] != 1 || t->ne[3] != 1) {
        throw error(path + ": token_embd.weight has shape " + t->shape_str());
    }
    // llama.cpp sizes the embedding by the token list (n_vocab = vocab.n_tokens(), LLAMA_LOAD_LOCALS in
    // src/llama-model.h) and refuses an embedding of other rows (create_tensor: "wrong shape")
    const gguf_kv * tokens = f.kv("tokenizer.ggml.tokens");
    if (tokens && tokens->type == gv::arr && tokens->n != (uint64_t) t->ne[1]) {
        throw error(path + fmt(": token_embd.weight has %" PRId64 " rows, but the tokenizer has %" PRIu64
                               " tokens (tokenizer.ggml.tokens); llama.cpp needs one row per token",
                               t->ne[1], tokens->n));
    }
    hp.n_vocab = (uint32_t) t->ne[1];
    tok_embd   = t;
    b.use(t);
    output = b.get("output.weight", {hp.n_embd, (int64_t) hp.n_vocab}, false);
    tied   = output == nullptr;
    if (tied) {
        output = tok_embd;
    }
}

// The trunk of a model file set: embedding, output, the final mixer, the PLE table, the trunk layers. trunk ==
// false: an MTP-only file, whose trunk tensors are all optional (nextn_flags).
void load_trunk(binder & b, const gguf_model_file & f, const std::string & path, hparams & hp, model_tensors & w,
                bool trunk, const model_program &program) {
    const int64_t E      = hp.n_embd;
    const int64_t hc     = hp.hc_mult;
    const int64_t hc_dim = hp.hc_dim();
    const int64_t hc_lr  = hp.hc_low_rank;

    load_embd_output(b, f, path, hp, w.tok_embd, w.output, w.output_tied);
    // there is no output_norm: the final hyper-connection mixer carries it
    w.hc_head_norm = b.get("output_hc_norm.weight", {E, hc}, trunk, true);
    w.hc_head_down = b.get("output_hc_down.weight", {hc_dim, hc_lr}, trunk);
    w.hc_head_up   = b.get("output_hc_up.weight", {hc_lr, hc_dim}, trunk);

    if (hp.has_ple()) {
        const int64_t       rows = ple_rows_needed(hp);
        const gguf_tensor * t    = f.tensor(k_ple_table_tensor);
        if (t) {
            if (t->ne[0] != hp.ple_head_dim || t->ne[1] < rows || t->ne[2] != 1 || t->ne[3] != 1) {
                throw error(path + ": per_layer_token_embd.weight (in " + f.part_path(t->part) + ") has shape " +
                            t->shape_str() + fmt(", expected [%u, >= %" PRId64 "] for the PLE head ranges",
                                                 hp.ple_head_dim, rows));
            }
            b.use(t);
            w.ple_tok_embd = t;
        }
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        w.ple_tok_embd_scale = b.get("per_layer_token_embd.scale", {1}, false);
        if (w.ple_tok_embd_scale) {
            if (w.ple_tok_embd_scale->type != T_F32) {
                throw error(path + ": per_layer_token_embd.scale must be F32");
            }
            std::memcpy(&w.ple_scale, w.ple_tok_embd_scale->data, sizeof(float));
        }
    }

    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        load_block(b, hp, il, trunk, w.layers[il], program);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// the MTP file

// why a file of n MTP blocks does not draft
std::string blocks_why(const std::string & who, uint32_t n) {
    return who + fmt(" has %u MTP blocks; qwen4exp drafts with one (llama.cpp asserts n_layer_nextn == 1)", n);
}

// the tensors of blocks [from, to) in a file set ("blk.<il>.*")
size_t count_block_tensors(const gguf_model_file & f, uint32_t from, uint32_t to) {
    size_t n = 0;
    for (const gguf_tensor & t : f.tensors()) {
        for (uint32_t il = from; il < to; ++il) {
            n += starts_with(t.name, fmt("blk.%u.", il)) ? 1 : 0;
        }
    }
    return n;
}

std::string str_key(const gguf_model_file & f, const std::string & k, const char * dflt) {
    std::string v = dflt;
    f.get(k, v);
    return v;
}

// Opens a separate MTP file and checks it against the model (geometry and vocabulary). llama.cpp loads it as a
// separate draft model (common/speculative.cpp), which makes it MTP-only by its missing blk.0.hc_attn_norm
// (nextn_flags), and asserts only that the MTP input row width (hc x n_embd) equals the target's.
void validate_opened_mtp_file(const gguf_model_file & mf, const std::string & mpath, const gguf_model_file & f,
                              const hparams & hp, hparams & mhp) {
    std::vector<std::string> ignored;
    std::string              arch;
    mf.get("general.architecture", arch);
    if (arch != hp.arch) {
        throw error(mpath + ": not an MTP file of this model: its architecture is \"" + arch + "\", the model's \"" +
                    hp.arch + "\"");
    }
    read_hparams(mf, mpath, mhp, ignored);
    if (mhp.n_nextn == 0) {
        throw error(mpath + ": not an MTP-only file: it declares no MTP block (no nextn_predict_layers)");
    }
    if (mf.tensor(wname(blk(0, "hc_attn_norm")))) {
        throw error(mpath + ": not an MTP-only file: it has trunk layers (blk.0.hc_attn_norm.weight)");
    }
    if (!mf.tensor(wname(blk(mhp.n_layer, "nextn.eh_proj")))) {
        throw error(mpath + fmt(": not an MTP-only file: it has no MTP block (blk.%u.nextn.eh_proj.weight)", mhp.n_layer));
    }

    const std::string a = hp.arch + ".";
    auto differ = [&](const std::string & what, const std::string & mine, const std::string & theirs) {
        throw error(mpath + ": the MTP file does not match the model: its " + what + " is " + theirs +
                    ", the model's is " + mine);
    };
    auto same_u = [&](const char * k, uint64_t mine, uint64_t theirs) {
        if (mine != theirs) {
            differ(a + k, std::to_string(mine), std::to_string(theirs));
        }
    };
    auto same_f = [&](const char * k, float mine, float theirs) {
        if (std::memcmp(&mine, &theirs, sizeof(float)) != 0) {
            differ(a + k, fmt("%g", (double) mine), fmt("%g", (double) theirs));
        }
    };
    if (mhp.n_layer != hp.n_layer) {
        throw error(mpath + fmt(": the MTP file does not match the model: its MTP block follows %u trunk layers, the "
                                "model has %u",
                                mhp.n_layer, hp.n_layer));
    }
    same_u("embedding_length", hp.n_embd, mhp.n_embd);
    same_u("hyper_connection.count", hp.hc_mult, mhp.hc_mult);
    same_u("hyper_connection.low_rank", hp.hc_low_rank, mhp.hc_low_rank);
    same_u("attention.head_count", hp.n_head[0], mhp.n_head[0]);
    same_u("attention.head_count_kv", hp.n_head_kv[0], mhp.n_head_kv[0]);
    same_u("attention.key_length", hp.head_dim, mhp.head_dim);
    same_f("attention.scale", hp.attn_scale, mhp.attn_scale);
    same_f("attention.layer_norm_rms_epsilon", hp.f_norm_rms_eps, mhp.f_norm_rms_eps);
    same_u("rope.dimension_count", hp.n_rot, mhp.n_rot);
    for (int i = 0; i < 4; ++i) {
        same_u("rope.dimension_sections", (uint64_t) (int64_t) hp.rope_sections[i], (uint64_t) (int64_t) mhp.rope_sections[i]);
    }
    same_f("rope.freq_base", hp.rope_freq_base, mhp.rope_freq_base);
    if (f.is_fitq()) {
        const auto freq_scale = [](const hparams & h) {
            return h.rope_scale_type == rope_scaling::none ? 1.0f : h.rope_freq_scale;
        };
        same_f("rope.scaling.factor", freq_scale(hp), freq_scale(mhp));
        if ((hp.rope_scale_type == rope_scaling::yarn) != (mhp.rope_scale_type == rope_scaling::yarn)) {
            same_u("rope.scaling.type", (uint64_t) hp.rope_scale_type, (uint64_t) mhp.rope_scale_type);
        }
    } else {
        same_f("rope.scaling.factor", hp.rope_freq_scale, mhp.rope_freq_scale);
        same_u("rope.scaling.type", (uint64_t) hp.rope_scale_type, (uint64_t) mhp.rope_scale_type);
    }
    {
        const std::string mine   = str_key(f, a + "rope.section_order", "tyxz");
        const std::string theirs = str_key(mf, a + "rope.section_order", "tyxz");
        if (mine != theirs) {
            differ(a + "rope.section_order", mine, theirs);
        }
    }
    same_u("expert_count", hp.n_expert, mhp.n_expert);
    same_u("expert_used_count", hp.n_expert_used[0], mhp.n_expert_used[0]);
    same_u("expert_feed_forward_length", hp.n_ff_exp[0], mhp.n_ff_exp[0]);
    same_u("expert_shared_feed_forward_length", hp.n_ff_shexp, mhp.n_ff_shexp);
    same_u("expert_group_count", hp.n_expert_groups, mhp.n_expert_groups);
    same_u("expert_group_used_count", hp.n_group_used, mhp.n_group_used);
    same_u("ssm.conv_kernel", hp.ssm_d_conv, mhp.ssm_d_conv);
    same_u("ssm.state_size", hp.ssm_d_state, mhp.ssm_d_state);
    same_u("ssm.group_count", hp.ssm_n_group, mhp.ssm_n_group);
    same_u("ssm.time_step_rank", hp.ssm_dt_rank, mhp.ssm_dt_rank);
    same_u("attention.indexer.head_count", hp.indexer_n_head, mhp.indexer_n_head);
    same_u("attention.indexer.key_length", hp.indexer_head_size, mhp.indexer_head_size);
    same_u("attention.indexer.top_k", hp.indexer_top_k, mhp.indexer_top_k);
    if (hp.kpool != 0 && mhp.kpool != 0) {
        same_u("attention.compress_ratios", hp.kpool, mhp.kpool);
    }
    for (uint32_t il = 0; il < std::min(hp.n_layer_all, mhp.n_layer_all); ++il) {
        if (hp.is_recr[il] != mhp.is_recr[il] || hp.compress_ratios[il] != mhp.compress_ratios[il]) {
            throw error(mpath + fmt(": the MTP file does not match the model: layer %u is %s with compress ratio %u "
                                    "there, %s with compress ratio %u in the model",
                                    il, mhp.is_recr[il] ? "linear" : "full attention", mhp.compress_ratios[il],
                                    hp.is_recr[il] ? "linear" : "full attention", hp.compress_ratios[il]));
        }
    }
    const gguf_tensor * te = mf.tensor("token_embd.weight");
    if (te && (uint64_t) te->ne[1] != hp.n_vocab) {
        throw error(mpath + fmt(": the MTP file does not match the model: its vocabulary has %" PRId64
                                " tokens, the model's %u",
                                te->ne[1], hp.n_vocab));
    }
    const gguf_kv * tk_m = f.kv("tokenizer.ggml.tokens");
    const gguf_kv * tk_d = mf.kv("tokenizer.ggml.tokens");
    if (tk_m && tk_d && tk_m->strs != tk_d->strs) {
        size_t i = 0;
        while (i < tk_m->strs.size() && i < tk_d->strs.size() && tk_m->strs[i] == tk_d->strs[i]) {
            ++i;
        }
        throw error(mpath + fmt(": the MTP file does not match the model: its token list differs (%zu and %zu "
                                "tokens, first difference at id %zu)",
                                tk_d->strs.size(), tk_m->strs.size(), i));
    }
}

std::unique_ptr<gguf_model_file> open_mtp_file(const std::string & mpath, const gguf_model_file & f, const hparams & hp,
                                               hparams & mhp) {
    std::unique_ptr<gguf_model_file> mf = gguf_model_file::open(mpath);
    validate_opened_mtp_file(*mf, mpath, f, hp, mhp);
    return mf;
}

// ---------------------------------------------------------------------------------------------------------------
// the PLE table file

// A PLE table file as llama.cpp's loader tells one (is_ple_only, src/llama-model-loader.cpp:647-649): exactly one
// tensor, per_layer_token_embd.weight (docs/maya-core/SPEC.md 1.6).
bool is_ple_only(const gguf_model_file & pf) {
    return pf.tensors().size() == 1 && pf.tensors()[0].name == k_ple_table_tensor;
}

// A file given as the PLE table file must be one (llama.cpp would add any other file to the model as a shard).
void require_ple_only(const gguf_model_file & pf, const std::string & ple_path) {
    if (!is_ple_only(pf)) {
        const auto & ts = pf.tensors();
        throw error(ple_path + fmt(": not a PLE table file: it holds %zu tensor(s)%s%s, a PLE table file "
                                   "(convert_hf_to_gguf.py --ple-only) holds only %s",
                                   ts.size(), ts.empty() ? "" : ", the first ", ts.empty() ? "" : ts[0].name.c_str(),
                                   k_ple_table_tensor));
    }
}

// Checks a PLE table file against the model (the model file keeps the PLE metadata, and the converter writes the
// hyperparameters into the table file too, not the tokenizer). llama.cpp checks only the table's shape (rows for
// the head ranges); a table file of other PLE metadata is another model's and is refused here.
void check_ple_file(const gguf_model_file & pf, const std::string & ple_path, const gguf_model_file & f,
                    const hparams & hp) {
    require_ple_only(pf, ple_path);
    const std::string a = hp.arch + ".";
    if (!hp.has_ple()) {
        throw error(ple_path + ": the model has no PLE layer (no " + a + "ple.layers), so it takes no PLE table file");
    }
    std::string arch;
    if (pf.get("general.architecture", arch) && arch != hp.arch) {
        throw error(ple_path + ": the PLE table file is for architecture \"" + arch + "\", the model is \"" + hp.arch +
                    "\"");
    }
    uint32_t dim = 0;
    if (pf.get(a + "embedding_length_per_layer_input", dim) && dim != hp.ple_head_dim) {
        throw error(ple_path + fmt(": the PLE table file's embedding_length_per_layer_input is %u, the model's %u", dim,
                                   hp.ple_head_dim));
    }
    for (const char * k : {"ple.layer_multipliers", "ple.head_offsets", "ple.head_vocab_sizes"}) {
        std::vector<uint64_t> mine, theirs;
        if (pf.get_arr_strict(a + k, theirs) && f.get_arr_strict(a + k, mine) && mine != theirs) {
            throw error(ple_path + ": the PLE table file's " + a + k + " differs from the model's");
        }
    }
    const gguf_tensor & t = pf.tensors()[0];
    if (t.ne[0] != hp.ple_head_dim || t.ne[1] < ple_rows_needed(hp) || t.ne[2] != 1 || t.ne[3] != 1) {
        throw error(ple_path + ": per_layer_token_embd.weight has shape " + t.shape_str() +
                    fmt(", expected [%u, >= %" PRId64 "] for the PLE head ranges", hp.ple_head_dim,
                        ple_rows_needed(hp)));
    }
}

// What a file given in a plain list is, by its content: a PLE table file (is_ple_only), an MTP-only file (nextn_flags,
// src/llama-model.cpp:4248-4266: an MTP block, blk.{n_layer}.nextn.eh_proj, and no blk.0.hc_attn_norm), or a file of
// the model (the model file, a part, an extra shard).
enum class file_kind { model, mtp, ple };

struct file_class {
    file_kind kind     = file_kind::model;
    bool      numbered = false;  // it carries split.no or split.count: a part of a split model
    uint32_t  split_no = 0;      // its split.no (0 when absent)
};

file_class classify_file(const std::string & path) {
    const std::unique_ptr<gguf_model_file> pf = gguf_model_file::open_file(path);
    file_class c;
    c.numbered = pf->has("split.no") || pf->has("split.count");
    pf->get("split.no", c.split_no);
    if (is_ple_only(*pf)) {
        c.kind = file_kind::ple;
        return c;
    }
    std::string arch;
    uint32_t    n_all = 0, n_nextn = 0;
    if (pf->get("general.architecture", arch) && pf->get(arch + ".block_count", n_all) &&
        pf->get(arch + ".nextn_predict_layers", n_nextn) && n_nextn > 0 && n_nextn <= n_all &&
        !pf->tensor(wname(blk(0, "hc_attn_norm"))) && pf->tensor(wname(blk(n_all - n_nextn, "nextn.eh_proj")))) {
        c.kind = file_kind::mtp;
    }
    return c;
}

// Whether a file name is the name of a later part of the split model whose part 1 is named first_part
// ("<prefix>-00001-of-0000N.gguf" and "<prefix>-0000K-of-0000N.gguf", K in 2..N).
bool is_part_name(const std::string & name, const std::string & first_part) {
    const size_t k_tail = 20;  // "-00001-of-00002.gguf"
    auto numbered = [&](const std::string & s, uint32_t & k, uint32_t & n) {
        if (s.size() <= k_tail || !ends_with(s, ".gguf") || s.compare(s.size() - k_tail, 1, "-") != 0 ||
            s.compare(s.size() - 14, 4, "-of-") != 0) {
            return false;
        }
        k = n = 0;
        for (size_t i = s.size() - 19; i < s.size() - 14; ++i) {
            if (s[i] < '0' || s[i] > '9') {
                return false;
            }
            k = k * 10 + (uint32_t) (s[i] - '0');
        }
        for (size_t i = s.size() - 10; i < s.size() - 5; ++i) {
            if (s[i] < '0' || s[i] > '9') {
                return false;
            }
            n = n * 10 + (uint32_t) (s[i] - '0');
        }
        return true;
    };
    uint32_t k1 = 0, n1 = 0, k = 0, n = 0;
    return numbered(first_part, k1, n1) && k1 == 1 && n1 > 1 && numbered(name, k, n) && n == n1 && k >= 2 &&
           k <= n && name.compare(0, name.size() - k_tail, first_part, 0, first_part.size() - k_tail) == 0;
}

}  // namespace

const char * family_name(family f) {
    switch (f) {
        case family::qwen4: return "qwen4";
        case family::qwen38: return "qwen3.8";
        default: return "unknown";
    }
}

std::unique_ptr<model> model::load(const std::string & path, const load_options & opt) {
    model_files files;
    files.model.push_back(path);
    return load(files, opt);
}

std::unique_ptr<model> model::load(const std::vector<std::string> & paths, const load_options & opt) {
    // by content, as llama.cpp's loader tells a PLE table file (is_ple_only) and as nextn_flags tells an MTP-only
    // file; the names do not matter
    struct item {
        std::string path;
        file_class  c;
    };
    std::vector<item> items;
    for (const std::string & p : paths) {
        items.push_back({p, classify_file(p)});
        // a file of one tensor, the table, that carries split keys is a part of a split model that holds only the
        // table (llama-gguf-split writes the keys into every part; convert_hf_to_gguf.py --ple-only writes none)
        if (items.back().c.kind == file_kind::ple && items.back().c.numbered) {
            items.back().c.kind = file_kind::model;
        }
    }
    // the model file: the first file of the model that is not a later part of a split model; then the numbered parts
    // by their number and the other files in their order (the parts of a renamed split must come in order)
    const item * first = nullptr;
    for (const item & it : items) {
        if (it.c.kind == file_kind::model && (first == nullptr || (first->c.split_no != 0 && it.c.split_no == 0))) {
            first = &it;
        }
    }
    model_files files;
    if (first) {
        // a table file named as one of the model file's parts is that part, as llama.cpp takes a path given with a
        // part's file name (src/llama-model-loader.cpp:614-631)
        for (item & it : items) {
            if (it.c.kind == file_kind::ple && is_part_name(base_name(it.path), base_name(first->path))) {
                it.c.kind = file_kind::model;
            }
        }
        files.model.push_back(first->path);
        std::vector<const item *> parts, extras;
        for (const item & it : items) {
            if (&it != first && it.c.kind == file_kind::model) {
                (it.c.numbered ? parts : extras).push_back(&it);
            }
        }
        std::stable_sort(parts.begin(), parts.end(),
                         [](const item * x, const item * y) { return x->c.split_no < y->c.split_no; });
        for (const item * it : parts) {
            files.model.push_back(it->path);
        }
        for (const item * it : extras) {
            files.model.push_back(it->path);
        }
    }
    for (const item & it : items) {
        const std::string & p = it.path;
        if (it.c.kind == file_kind::mtp) {
            if (!files.mtp.empty() && files.mtp != p) {
                throw error("two MTP files were given: " + files.mtp + " and " + p);
            }
            files.mtp = p;
        } else if (it.c.kind == file_kind::ple) {
            if (!files.ple.empty() && files.ple != p) {
                throw error("two PLE table files were given: " + files.ple + " and " + p);
            }
            files.ple = p;
        }
    }
    if (files.model.empty()) {
        std::string what;
        if (!files.mtp.empty()) {
            what += files.mtp + " is an MTP-only file";
        }
        if (!files.ple.empty()) {
            what += (what.empty() ? "" : ", ") + files.ple + " a PLE table file";
        }
        throw error("no model file was given" + (what.empty() ? std::string() : ": " + what));
    }
    return load(files, opt);
}

std::unique_ptr<model> model::load(const model_files & files, const load_options & opt) {
    if (files.model.empty() || files.model[0].empty()) {
        throw error("no model file was given");
    }
    std::unique_ptr<model> m(new model());
    const std::string &    path  = files.model[0];
    const std::string      dir   = dir_of(path);
    const std::string      stem  = model_stem(base_name(path));
    const bool             nople = starts_with(base_name(path), "no-ple-");

    // ---------------------------------------------------------------------------------------------------------
    // the model's files: its parts and extra files, and a PLE table file (given, or found beside a no-ple model)

    std::string ple_path  = files.ple;
    std::string ple_how;  // how a PLE table file beside the model was found, for the note
    const std::string ple_beside = join_path(dir, "ple-" + stem + ".gguf");
    if (ple_path.empty() && files.discover && nople && file_exists(ple_beside)) {
        ple_path = ple_beside;
        ple_how  = " found beside the model";
    }
    std::unique_ptr<gguf_model_file> ple_file;
    if (!ple_path.empty()) {
        // as llama.cpp's --ple takes it: one tensor, the table (any other file would join the model as a shard)
        ple_file = gguf_model_file::open_file(ple_path);
        require_ple_only(*ple_file, ple_path);
    }
    // the file set, and the hyperparameters of the model file (the first part); again when a table file is found
    auto open_set = [&]() {
        std::vector<std::string> paths = files.model;
        if (!ple_path.empty()) {
            paths.push_back(ple_path);
        }
        m->file_ = gguf_model_file::open(paths);
        m->notes_.clear();
        const gguf_model_file & fs = *m->file_;
        if (fs.n_parts() > 1 || fs.n_skipped() > 0) {
            for (size_t i = 0; i < fs.n_parts(); ++i) {
                if (fs.part_path(i) != ple_path) {
                    m->notes_.push_back("model file " + fs.part_path(i));
                }
            }
        }
        for (const std::string & n : fs.notes()) {
            if (!(!ple_how.empty() && n == "PLE table file " + ple_path)) {
                m->notes_.push_back(n);
            }
        }
        if (!ple_how.empty()) {
            m->notes_.push_back("PLE table file " + ple_path + ple_how);
        }
        m->hp_ = hparams();
        read_hparams(fs, path, m->hp_, m->notes_);
    };
    open_set();

    // A model without its table, none given or named for it: the ple-*.gguf beside it that fits it (one tensor, the
    // table, of the model's architecture, name and PLE metadata); of several, the closest in quantization, as for
    // the MTP file. llama.cpp itself finds no table file: it takes one with --ple (or --shard).
    std::string ple_why;
    if (m->hp_.has_ple() && !m->file_->tensor(k_ple_table_tensor) && ple_path.empty() && files.discover) {
        std::vector<std::string> ok;
        size_t                   n_cands = 0;
        for (const std::string & n : list_files(dir)) {
            if (!starts_with(n, "ple-") || !ends_with(n, ".gguf")) {
                continue;
            }
            ++n_cands;
            try {
                const auto  pf = gguf_model_file::open_file(join_path(dir, n));
                std::string nm;
                check_ple_file(*pf, join_path(dir, n), *m->file_, m->hp_);
                if (!m->hp_.name.empty() && pf->get("general.name", nm) && nm != m->hp_.name) {
                    continue;
                }
                ok.push_back(n);
            } catch (const error &) {
                // another model's table, or not a table file
            }
        }
        if (!ok.empty()) {
            std::string  how;
            const size_t i = closest_sibling(ok, base_name(path), how);
            ple_path = join_path(dir, ok[i]);
            ple_how  = " found beside the model" + (ok.size() == 1 ? std::string() : " (" + how + ")");
            ple_file = gguf_model_file::open_file(ple_path);
            open_set();
        } else if (n_cands > 0) {
            ple_why = fmt("; none of the %zu ple-*.gguf beside it is its table", n_cands);
        }
    }
    const gguf_model_file & f  = *m->file_;
    hparams &               hp = m->hp_;
    const std::string       a  = hp.arch + ".";

    // ---------------------------------------------------------------------------------------------------------
    // tensors

    model_tensors & w = m->w_;
    w.layers.resize(hp.n_layer_all);
    binder b(f, path);

    // nextn_flags: a file without blk.0's first HC norm is MTP-only, one without the first nextn.eh_proj trunk-only
    const bool has_trunk = !(hp.n_nextn > 0 && !b.has(wname(blk(0, "hc_attn_norm"))));
    if (!has_trunk) {
        throw error(path + ": the file holds only the MTP block (an MTP-only file, convert_hf_to_gguf.py --mtp): load "
                           "the model file, with this one as its MTP file");
    }
    m->program_ = std::make_shared<model_program>(hp, f.is_fitq());
    load_trunk(b, f, path, hp, w, true, *m->program_);

    // the PLE table: in a part, or in a PLE table file; checked against the PLE metadata the model file keeps
    if (hp.has_ple() && !w.ple_tok_embd) {
        std::string hint;
        if (nople) {
            hint = " The model was converted with --no-ple: give its table file (ple-" + stem +
                   ".gguf, convert_hf_to_gguf.py --ple-only) as the PLE table file (llama.cpp: --ple)" +
                   (files.discover ? "; there is no " + ple_beside + " beside it" + ple_why + "." : ".");
        } else {
            hint = " Give the table file (ple-*.gguf, convert_hf_to_gguf.py --ple-only) as the PLE table file "
                   "(llama.cpp: --ple)" + (files.discover && !ple_why.empty() ? ple_why : "") + ".";
        }
        throw error(path + ": the model has a PLE layer (" + a + "ple.layers) but none of its files holds the table, " +
                    k_ple_table_tensor + "." + hint);
    }
    if (ple_file) {
        // the converter writes the hyperparameters into the table file too (not the tokenizer): they must agree
        check_ple_file(*ple_file, ple_path, f, hp);
    }

    // The model's own MTP block. Every block the file declares is bound, so that its tensors count as asked for; it
    // drafts only when there is exactly one (graph_mtp asserts n_layer_nextn == 1, src/models/qwen4exp.cpp:592).
    bool        own_mtp = false;  // the model carries its MTP block(s)
    std::string own_why;          // why the model's own MTP block does not draft; empty when it does
    if (hp.n_nextn > 0) {
        const std::string probe       = wname(blk(hp.n_layer, "nextn.eh_proj"));
        const std::string probe_split = wname(blk(hp.n_layer, "nextn.eh_proj_embd"));
        if (b.has(probe) || b.has(probe_split)) {
            // a block that is there must be whole: llama.cpp refuses a missing tensor of it
            for (uint32_t il = hp.n_layer; il < hp.n_layer_all; ++il) {
                load_block(b, hp, il, true, w.layers[il], *m->program_);
            }
            own_mtp = true;
            if (hp.n_nextn != 1) {
                own_why = blocks_why("the model", hp.n_nextn);
            }
        } else {
            // trunk-only (nextn_flags): the block's tensors are optional, so any that are there count as asked for
            for (uint32_t il = hp.n_layer; il < hp.n_layer_all; ++il) {
                layer_tensors unused;
                load_block(b, hp, il, false, unused, *m->program_);
            }
            const std::string decl   = hp.n_nextn == 1 ? "an MTP block" : fmt("%u MTP blocks", hp.n_nextn);
            const size_t      n_left = count_block_tensors(f, hp.n_layer, hp.n_layer_all);
            own_why = n_left == 0 ? "the model declares " + decl + " (nextn_predict_layers) but carries none of " +
                                        (hp.n_nextn == 1 ? "it" : "them")
                                  : "the model declares " + decl + " (nextn_predict_layers) but not its " + probe +
                                        fmt(" (%zu of its tensors are present)", n_left);
        }
    } else {
        own_why = "the model has no MTP block";
    }
    b.finish();
    m->bound_tensor_names_.assign(b.used_names().begin(), b.used_names().end());
    m->bound_slot_count_ = b.bound_slots();
    w.mtp_tok_embd    = w.tok_embd;
    w.mtp_output      = w.output;
    w.mtp_output_tied = w.output_tied;

    // ---------------------------------------------------------------------------------------------------------
    // a separate MTP file: given, or found beside the model when the model has no MTP block of its own

    std::string mtp_path = files.mtp;
    std::string mtp_how;  // how an MTP file beside the model was found, for the note
    std::string why_off;
    if (mtp_path.empty() && !own_mtp && files.discover && !f.is_fitq()) {
        std::vector<std::string> cands;
        for (const std::string & n : list_files(dir)) {
            if (starts_with(n, "mtp-") && ends_with(n, ".gguf")) {
                cands.push_back(n);
            }
        }
        const std::string exact = "mtp-" + stem + ".gguf";
        if (std::find(cands.begin(), cands.end(), exact) != cands.end()) {
            // named for this model: used, and refused when it does not match
            mtp_path = join_path(dir, exact);
            mtp_how  = "found beside the model";
        } else if (!cands.empty()) {
            // the converter names it mtp-<name>-<type>.gguf, without the model's size label: take one that matches
            // the model (its name, geometry and vocabulary); of several (one per quantization, as a repository
            // holds them), the closest to the model in quantization, as llama.cpp picks the MTP file of a model
            // from Hugging Face (find_best_sibling, common/download.cpp); llama-server's --models-dir takes the
            // first mtp-*.gguf in a model's directory (common/preset.cpp, load_from_models_dir)
            std::vector<std::string> ok;
            for (const std::string & n : cands) {
                try {
                    hparams     chp;
                    const auto  mf = open_mtp_file(join_path(dir, n), f, hp, chp);
                    std::string nm;
                    if (!hp.name.empty() && mf->get("general.name", nm) && nm != hp.name) {
                        continue;
                    }
                    ok.push_back(n);
                } catch (const error &) {
                    // another model's MTP file
                }
            }
            if (ok.size() == 1) {
                mtp_path = join_path(dir, ok[0]);
                mtp_how  = "found beside the model";
            } else if (!ok.empty()) {
                std::string how;
                mtp_path = join_path(dir, ok[closest_sibling(ok, base_name(path), how)]);
                mtp_how  = "found beside the model, " + how;
            } else {
                why_off = fmt("; none of the %zu mtp-*.gguf beside it is its MTP file", cands.size());
            }
        }
    }

    std::string why;  // why drafting is off; empty when it is on
    if (!mtp_path.empty()) {
        hparams mhp;
        std::unique_ptr<gguf_model_file> mf = open_mtp_file(mtp_path, f, hp, mhp);
        binder mb(*mf, mtp_path);
        model_tensors mw;
        mw.layers.resize(mhp.n_layer_all);
        // the draft model's trunk is all optional (nextn_flags); its MTP block is required
        load_trunk(mb, *mf, mtp_path, mhp, mw, false, *m->program_);
        if (mhp.has_ple() && !mw.ple_tok_embd) {
            // the converter writes no PLE keys into an MTP-only file; with them, llama.cpp asks for the table
            throw error(mtp_path + ": the MTP file has PLE keys (" + a + "ple.layers) but no " + k_ple_table_tensor);
        }
        for (uint32_t il = mhp.n_layer; il < mhp.n_layer_all; ++il) {
            load_block(mb, mhp, il, true, mw.layers[il], *m->program_);
        }
        mb.finish();
        const std::string where = mtp_path + (mtp_how.empty() ? "" : " (" + mtp_how + ")");
        if (mhp.n_nextn != 1) {
            // checked and whole, but not one block: drafting is off, and the file is not kept
            why = blocks_why("the MTP file " + where, mhp.n_nextn);
        } else {
            // the MTP block joins the model after its trunk, with the MTP file's per-layer values
            const uint32_t n0 = hp.n_layer, L2 = mhp.n_layer_all;
            hp.n_nextn     = mhp.n_nextn;
            hp.n_layer_all = L2;
            auto extend = [&](auto & v, const auto & mv) {
                v.resize(L2);
                for (uint32_t il = n0; il < L2; ++il) {
                    v[il] = mv[il];
                }
            };
            extend(hp.n_head, mhp.n_head);
            extend(hp.n_head_kv, mhp.n_head_kv);
            extend(hp.n_expert_used, mhp.n_expert_used);
            extend(hp.n_ff_exp, mhp.n_ff_exp);
            extend(hp.compress_ratios, mhp.compress_ratios);
            extend(hp.is_recr, mhp.is_recr);
            hp.is_ple.resize(L2);
            for (uint32_t il = n0; il < L2; ++il) {
                hp.is_ple[il] = 0;
            }
            if (hp.kpool == 0) {
                hp.kpool = mhp.kpool;
            }
            w.layers.resize(L2);
            for (uint32_t il = n0; il < L2; ++il) {
                w.layers[il] = mw.layers[il];
            }
            w.mtp_tok_embd    = mw.tok_embd;
            w.mtp_output      = mw.output;
            w.mtp_output_tied = mw.output_tied;
            m->mtp_file_      = std::move(mf);
            m->mtp_note_      = "MTP block from " + where + (own_mtp ? ", in place of the model's own" : "");
            m->notes_.push_back(m->mtp_note_);
        }
    } else {
        why = own_why.empty() ? std::string() : own_why + why_off;
    }
    // mtp_note() keeps the reason alone; the log line says "drafting off: <reason>"
    m->mtp_ok_ = why.empty();
    if (!m->mtp_ok_) {
        m->mtp_note_ = why;
        m->notes_.push_back("drafting off: " + why);
        if (opt.require_mtp) {
            throw error(path + ": MTP drafting was requested, but " + why);
        }
    }
    if (opt.log) {
        for (const std::string & n : m->notes_) {
            opt.log(n);
        }
    }
    return m;
}

std::unique_ptr<model> model::load_from_opened(std::unique_ptr<gguf_model_file> opened,
                                               std::unique_ptr<gguf_model_file> opened_mtp,
                                               const std::string & mtp_label,
                                               const load_options & opt,
                                               std::unique_ptr<gguf_model_file> opened_ple,
                                               const std::string & ple_label) {
    if (!opened) {
        throw error("model::load_from_opened: null gguf_model_file");
    }
    // P1-01: Validate any present bound proof model_id identically to load_verified() and inspect()!
    for (const gguf_model_file * pf : {opened.get(), opened_mtp.get(), opened_ple.get()}) {
        if (pf && pf->verified_proof()) {
            std::string id_err;
            if (!check::validate_canonical_bound_model_id(pf->verified_proof()->model_id, "qwen4moe", id_err)) {
                throw error("model::load_from_opened: " + id_err);
            }
        }
    }
    std::unique_ptr<model> m(new model());
    m->file_ = std::move(opened);
    const std::string path = m->file_->path();
    for (const std::string & n : m->file_->notes()) {
        m->notes_.push_back(n);
    }
    m->hp_ = hparams();
    read_hparams(*m->file_, path, m->hp_, m->notes_, opt.validated_prefix);
    if (opt.require_production_qwen4) {
        if (m->hp_.fam != family::qwen4) {
            throw error(path + ": production Qwen4 open requires positive Qwen4 identity (got family '" +
                        std::string(family_name(m->hp_.fam)) + "')");
        }
        if (opt.has_validated_identity && !opt.validated_variant.empty() && opt.validated_variant != "moe") {
            throw error(path + ": shared validated variant '" + opt.validated_variant +
                        "' is incompatible with production qwen4moe loader");
        }
    }

    // N-P0-02: Run FULL PLE compatibility validation (table-only, arch, head dim, multipliers,
    // head offsets, vocab sizes, row count) on separately parsed PLE companion BEFORE merging!
    if (opened_ple) {
        const std::string pl = ple_label.empty() ? opened_ple->path() : ple_label;
        check_ple_file(*opened_ple, pl, *m->file_, m->hp_);
        m->file_->merge_verified_companion(std::move(opened_ple), /*allow_override=*/true);
        for (size_t ni = m->notes_.size(); ni < m->file_->notes().size(); ++ni) {
            m->notes_.push_back(m->file_->notes()[ni]);
        }
    }

    const gguf_model_file & f  = *m->file_;
    hparams &               hp = m->hp_;
    const std::string       a  = hp.arch + ".";
    model_tensors &         w  = m->w_;
    w.layers.resize(hp.n_layer_all);
    binder b(f, path);

    const bool has_trunk = !(hp.n_nextn > 0 && !b.has(wname(blk(0, "hc_attn_norm"))));
    if (!has_trunk) {
        throw error(path + ": the file holds only the MTP block (an MTP-only file): load the model file with this one as its MTP file");
    }
    m->program_ = std::make_shared<model_program>(hp, f.is_fitq());
    load_trunk(b, f, path, hp, w, true, *m->program_);
    if (hp.has_ple() && !w.ple_tok_embd) {
        throw error(path + ": the model has a PLE layer (" + a + "ple.layers) but none of its verified files holds " +
                    k_ple_table_tensor);
    }

    bool        own_mtp = false;
    std::string own_why;
    if (hp.n_nextn > 0) {
        const std::string probe       = wname(blk(hp.n_layer, "nextn.eh_proj"));
        const std::string probe_split = wname(blk(hp.n_layer, "nextn.eh_proj_embd"));
        if (b.has(probe) || b.has(probe_split)) {
            for (uint32_t il = hp.n_layer; il < hp.n_layer_all; ++il) {
                load_block(b, hp, il, true, w.layers[il], *m->program_);
            }
            own_mtp = true;
            if (hp.n_nextn != 1) {
                own_why = blocks_why("the model", hp.n_nextn);
            }
        } else {
            for (uint32_t il = hp.n_layer; il < hp.n_layer_all; ++il) {
                layer_tensors unused;
                load_block(b, hp, il, false, unused, *m->program_);
            }
            const std::string decl   = hp.n_nextn == 1 ? "an MTP block" : fmt("%u MTP blocks", hp.n_nextn);
            const size_t      n_left = count_block_tensors(f, hp.n_layer, hp.n_layer_all);
            own_why = n_left == 0 ? "the model declares " + decl + " (nextn_predict_layers) but carries none of " +
                                        (hp.n_nextn == 1 ? "it" : "them")
                                  : "the model declares " + decl + " (nextn_predict_layers) but not its " + probe +
                                        fmt(" (%zu of its tensors are present)", n_left);
        }
    } else {
        own_why = "the model has no MTP block";
    }
    b.finish();
    m->bound_tensor_names_.assign(b.used_names().begin(), b.used_names().end());
    m->bound_slot_count_ = b.bound_slots();
    w.mtp_tok_embd    = w.tok_embd;
    w.mtp_output      = w.output;
    w.mtp_output_tied = w.output_tied;

    std::string why;
    if (opened_mtp) {
        const std::string mpath = mtp_label.empty() ? opened_mtp->path() : mtp_label;
        hparams mhp;
        validate_opened_mtp_file(*opened_mtp, mpath, f, hp, mhp);
        binder mb(*opened_mtp, mpath);
        model_tensors mw;
        mw.layers.resize(mhp.n_layer_all);
        load_trunk(mb, *opened_mtp, mpath, mhp, mw, false, *m->program_);
        if (mhp.has_ple() && !mw.ple_tok_embd) {
            throw error(mpath + ": the MTP file has PLE keys (" + a + "ple.layers) but no " + k_ple_table_tensor);
        }
        for (uint32_t il = mhp.n_layer; il < mhp.n_layer_all; ++il) {
            load_block(mb, mhp, il, true, mw.layers[il], *m->program_);
        }
        mb.finish();
        if (mhp.n_nextn != 1) {
            why = blocks_why("the MTP file " + mpath, mhp.n_nextn);
        } else {
            const uint32_t n0 = hp.n_layer, L2 = mhp.n_layer_all;
            hp.n_nextn     = mhp.n_nextn;
            hp.n_layer_all = L2;
            auto extend = [&](auto & v, const auto & mv) {
                v.resize(L2);
                for (uint32_t il = n0; il < L2; ++il) v[il] = mv[il];
            };
            extend(hp.n_head, mhp.n_head);
            extend(hp.n_head_kv, mhp.n_head_kv);
            extend(hp.n_expert_used, mhp.n_expert_used);
            extend(hp.n_ff_exp, mhp.n_ff_exp);
            extend(hp.compress_ratios, mhp.compress_ratios);
            extend(hp.is_recr, mhp.is_recr);
            hp.is_ple.resize(L2);
            for (uint32_t il = n0; il < L2; ++il) hp.is_ple[il] = 0;
            if (hp.kpool == 0) hp.kpool = mhp.kpool;
            w.layers.resize(L2);
            for (uint32_t il = n0; il < L2; ++il) w.layers[il] = mw.layers[il];
            w.mtp_tok_embd    = mw.tok_embd;
            w.mtp_output      = mw.output;
            w.mtp_output_tied = mw.output_tied;
            m->mtp_file_      = std::move(opened_mtp);
            m->mtp_note_      = "MTP block from verified " + mpath + (own_mtp ? ", in place of the model's own" : "");
            m->notes_.push_back(m->mtp_note_);
        }
    } else {
        why = own_why;
    }

    m->mtp_ok_ = why.empty();
    if (!m->mtp_ok_) {
        m->mtp_note_ = why;
        m->notes_.push_back("drafting off: " + why);
        if (opt.require_mtp) {
            throw error(path + ": MTP drafting was requested, but " + why);
        }
    }
    if (opt.log) {
        for (const std::string & n : m->notes_) {
            opt.log(n);
        }
    }
    return m;
}

std::unique_ptr<model> model::load_verified(
    const std::shared_ptr<const check::verified_shard_set> & verified,
    const load_options & opt) {
    if (!verified || !verified->ok || verified->members.empty()) {
        throw error("model::load_verified: unverified or empty shard set");
    }
    // P1-01: Share ONE canonical bound-model-id validation with inspect.cpp (exact canonical lowercase
    // equality only; rejects alternate spellings such as "QWEN4MOE" or "qwen4").
    {
        std::string id_err;
        if (!check::validate_canonical_bound_model_id(verified->model_id, "qwen4moe", id_err)) {
            throw error("model::load_verified: " + id_err);
        }
    }
    // N-P0-02 + R4-P1-03: Open backbone + verified companions in ONE bundle operation (merge_ple=false)
    // so full check_ple_file() runs against primary hparams BEFORE companion tensors enter the model
    // and verified revalidation runs ONCE across the entire set instead of per-member!
    auto bundle = gguf_model_file::open_verified_bundle(
        verified, /*merge_ple=*/false, /*open_drafter_as_gguf=*/false, /*already_just_verified=*/false);
    load_options strict_opt = opt;
    strict_opt.require_production_qwen4 = true;
    return load_from_opened(std::move(bundle.model), std::move(bundle.mtp), bundle.mtp_label, strict_opt,
                            std::move(bundle.ple), bundle.ple_label);
}

std::vector<std::string> model::files() const {
    std::vector<std::string> out;
    for (size_t i = 0; i < file_->n_parts(); ++i) {
        out.push_back(file_->part_path(i));
    }
    if (mtp_file_) {
        for (size_t i = 0; i < mtp_file_->n_parts(); ++i) {
            out.push_back(mtp_file_->part_path(i));
        }
    }
    return out;
}

uint64_t model::data_bytes() const {
    return file_->data_bytes() + (mtp_file_ ? mtp_file_->data_bytes() : 0);
}

std::vector<std::string> model::describe() const {
    const hparams & hp = hp_;
    std::vector<std::string> out;
    uint32_t n_lin = 0, n_full = 0, n_qsa = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.is_recr[il]) {
            ++n_lin;
        } else {
            ++n_full;
            n_qsa += hp.is_qsa(il) ? 1 : 0;
        }
    }
    out.push_back(fmt("family=%s arch=%s name=%s", family_name(hp.fam), hp.arch.c_str(),
                      hp.name.empty() ? "-" : hp.name.c_str()));
    out.push_back(fmt("layers=%u linear=%u full=%u qsa=%u mtp=%u%s", hp.n_layer, n_lin, n_full, n_qsa,
                      mtp_ok_ ? hp.n_nextn : 0, mtp_ok_ ? (mtp_file_ ? "(separate file)" : "") : "(drafting off)"));
    out.push_back(fmt("n_embd=%u heads=%u/%u head_dim=%u rope=%u/%g sections=%d,%d,%d,%d", hp.n_embd, hp.n_head[0],
                      hp.n_head_kv[0], hp.head_dim, hp.n_rot, (double) hp.rope_freq_base, hp.rope_sections[0],
                      hp.rope_sections[1], hp.rope_sections[2], hp.rope_sections[3]));
    out.push_back(fmt("experts=%u used=%u ff_exp=%u ff_shexp=%u", hp.n_expert, hp.n_expert_used[0], hp.n_ff_exp[0],
                      hp.n_ff_shexp));
    out.push_back(fmt("gdn state=%u kheads=%u vheads=%u conv=%u", hp.ssm_d_state, hp.ssm_n_group, hp.ssm_dt_rank,
                      hp.ssm_d_conv));
    out.push_back(fmt("hc=%u low_rank=%u indexer heads=%u dim=%u top_k=%u kpool=%u", hp.hc_mult, hp.hc_low_rank,
                      hp.indexer_n_head, hp.indexer_head_size, hp.indexer_top_k, hp.kpool));
    if (hp.has_ple()) {
        out.push_back(fmt("ple layer=%u ngram=%u heads=%u head_dim=%u conv=%u", hp.ple_layers[0], hp.ple_ngram_size,
                          hp.ple_n_heads, hp.ple_head_dim, hp.ple_conv_kernel));
    } else {
        out.push_back("ple=none");
    }
    out.push_back(fmt("vocab=%u ctx_train=%u tied_output=%d", hp.n_vocab, hp.n_ctx_train, w_.output_tied ? 1 : 0));
    const std::vector<std::string> fs = files();
    if (fs.size() > 1) {
        out.push_back(fmt("files=%zu", fs.size()));
    }
    if (!mtp_ok_) {
        out.push_back("drafting off: " + mtp_note_);
    } else if (!mtp_note_.empty()) {
        out.push_back(mtp_note_);
    }
    return out;
}

std::string model::type_summary() const {
    std::map<std::string, uint64_t> bytes;
    for (const auto & t : file_->tensors()) {
        bytes[type_name(t.type)] += t.nbytes;
    }
    if (mtp_file_) {
        for (const auto & t : mtp_file_->tensors()) {
            bytes[type_name(t.type)] += t.nbytes;
        }
    }
    std::string s;
    for (const auto & kv : bytes) {
        s += fmt("%s%s:%.2fG", s.empty() ? "" : " ", kv.first.c_str(), (double) kv.second / 1e9);
    }
    return s;
}

}  // namespace q4
