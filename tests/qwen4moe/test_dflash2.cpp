// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// Unit tests for the clean-room DFlash / DFlash2 drafter (q4_dflash2.h / q4_dflash2.cpp):
//   1. config.json + safetensors loader (BF16/F16/F32), malformed input rejection
//   2. grouped dynamic causal convolution across block boundaries
//   3. context KV projection, NeoX RoPE, causal vs non-causal mask, sliding-window eviction,
//      and non-mutation of draft context KV (save_kv_cache = false)
//   4. CandidateSelector lattice transition scoring, output_multiplier, softcapping, tie-break, p_min cutoff
//   5. full spec_decoder integration (mock backend implementing tap_layers/tap_read/token_embd_row/head_logits)
//      verifying exact greedy output parity and rollback/carry handling
//   6. DFlash1 mode (no conv, no selector, bidirectional block, draft-owned embed_tokens)
//   7. optional real checkpoint smoke test when MAYA_TEST_DFLASH2_DIR is set

#include "q4_backend.h"
#include "q4_dflash2.h"
#include "q4_draft.h"
#include "q4_gguf.h"
#include "q4_quant.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void expect(bool cond, const char * msg) {
    ++g_checks;
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fails;
    }
}

void expect_near(float got, float want, float tol, const char * msg) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        std::cerr << "FAIL: " << msg << " (got=" << got << ", want=" << want << ", tol=" << tol << ")\n";
        ++g_fails;
    }
}

struct raw_tensor {
    std::string          dtype;  // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    std::vector<float>   vals;
};

void write_u64_le(std::ostream & os, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        const char b = (char) ((v >> (8 * i)) & 0xffu);
        os.write(&b, 1);
    }
}

void write_safetensors(const std::filesystem::path & path, const std::map<std::string, raw_tensor> & tensors) {
    std::vector<uint8_t> blob;
    std::ostringstream   hdr;
    hdr << "{";
    bool first = true;
    for (const auto & kv : tensors) {
        if (!first) {
            hdr << ",";
        }
        first = false;
        const raw_tensor & t    = kv.second;
        const uint64_t     off0 = blob.size();
        for (float f : t.vals) {
            if (t.dtype == "F32") {
                uint8_t b[4];
                std::memcpy(b, &f, 4);
                blob.insert(blob.end(), b, b + 4);
            } else if (t.dtype == "BF16") {
                const uint16_t u = q4::fp32_to_bf16(f);
                uint8_t        b[2];
                std::memcpy(b, &u, 2);
                blob.insert(blob.end(), b, b + 2);
            } else {
                const uint16_t u = q4::fp32_to_fp16(f);
                uint8_t        b[2];
                std::memcpy(b, &u, 2);
                blob.insert(blob.end(), b, b + 2);
            }
        }
        const uint64_t off1 = blob.size();
        hdr << "\"" << kv.first << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
            if (i) {
                hdr << ",";
            }
            hdr << t.shape[i];
        }
        hdr << "],\"data_offsets\":[" << off0 << "," << off1 << "]}";
    }
    hdr << "}";
    const std::string hs = hdr.str();
    std::ofstream     os(path, std::ios::binary);
    write_u64_le(os, hs.size());
    os.write(hs.data(), (std::streamsize) hs.size());
    os.write(reinterpret_cast<const char *>(blob.data()), (std::streamsize) blob.size());
}

void write_text(const std::filesystem::path & path, const std::string & s) {
    std::ofstream os(path, std::ios::binary);
    os.write(s.data(), (std::streamsize) s.size());
}

// Deterministic pseudo-random float in [-scale, scale]
float det_f(uint64_t & st, float scale) {
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    const uint64_t v = st * 2685821657736338717ull;
    const float    u = (float) (v >> 40) / (float) (1u << 24);
    return (u * 2.0f - 1.0f) * scale;
}

std::vector<float> make_vals(uint64_t & st, size_t n, float scale) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        out[i] = det_f(st, scale);
    }
    return out;
}

struct tiny_spec {
    int32_t              H          = 8;
    int32_t              I          = 16;
    int32_t              V          = 24;
    int32_t              L          = 2;
    int32_t              NH         = 2;
    int32_t              NKV        = 1;
    int32_t              D          = 4;
    int32_t              block_size = 4;
    int32_t              mask_id    = 23;
    std::vector<int32_t> taps       = {1, 3};
    int32_t              conv_k     = 2;
    int32_t              conv_g     = 4;
    int32_t              sel_rank   = 4;
    int32_t              sel_topk   = 4;
    int32_t              window     = 6;
    bool                 causal     = true;
    bool                 gemma_norm = false;
    bool                 has_embed  = false;
    float                out_mul    = 1.0f;
    float                softcap    = 0.0f;
    std::string          dtype      = "BF16";
};

std::filesystem::path write_tiny_ckpt(const std::filesystem::path & dir, const tiny_spec & s, uint64_t seed) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ostringstream cfg;
    cfg << "{\n"
        << "  \"hidden_size\": " << s.H << ",\n"
        << "  \"intermediate_size\": " << s.I << ",\n"
        << "  \"vocab_size\": " << s.V << ",\n"
        << "  \"num_hidden_layers\": " << s.L << ",\n"
        << "  \"num_attention_heads\": " << s.NH << ",\n"
        << "  \"num_key_value_heads\": " << s.NKV << ",\n"
        << "  \"head_dim\": " << s.D << ",\n"
        << "  \"rms_norm_eps\": 1e-6,\n"
        << "  \"use_gemma_norm\": " << (s.gemma_norm ? "true" : "false") << ",\n"
        << "  \"is_causal\": " << (s.causal ? "true" : "false") << ",\n"
        << "  \"layer_types\": [";
    for (int32_t l = 0; l < s.L; ++l) {
        if (l) {
            cfg << ", ";
        }
        cfg << (s.window > 0 ? "\"sliding_attention\"" : "\"full_attention\"");
    }
    cfg << "],\n";
    if (s.window > 0) {
        cfg << "  \"sliding_window\": " << s.window << ",\n";
    }
    cfg << "  \"rope_theta\": 10000.0,\n"
        << "  \"partial_rotary_factor\": 1.0,\n"
        << "  \"rope_is_neox_style\": true,\n"
        << "  \"has_embed_tokens\": " << (s.has_embed ? "true" : "false") << ",\n"
        << "  \"dflash_config\": {\n"
        << "    \"block_size\": " << s.block_size << ",\n"
        << "    \"target_layer_ids\": [";
    for (size_t i = 0; i < s.taps.size(); ++i) {
        if (i) {
            cfg << ", ";
        }
        cfg << s.taps[i];
    }
    cfg << "],\n"
        << "    \"mask_token_id\": " << s.mask_id << ",\n"
        << "    \"conv_kernel_size\": " << s.conv_k << ",\n"
        << "    \"conv_group_size\": " << s.conv_g << ",\n"
        << "    \"selector_rank\": " << s.sel_rank << ",\n"
        << "    \"selector_top_k\": " << s.sel_topk << ",\n"
        << "    \"output_multiplier\": " << s.out_mul << ",\n";
    if (s.softcap > 0.0f) {
        cfg << "    \"final_logit_softcapping\": " << s.softcap << "\n";
    } else {
        cfg << "    \"final_logit_softcapping\": null\n";
    }
    cfg << "  }\n}\n";
    write_text(dir / "config.json", cfg.str());

    uint64_t                          st = seed;
    std::map<std::string, raw_tensor> ts;
    const int64_t                     C  = (int64_t) s.taps.size();
    const int64_t                     Q  = (int64_t) s.NH * s.D;
    const int64_t                     KV = (int64_t) s.NKV * s.D;
    auto add = [&](const std::string & name, std::vector<int64_t> shape, float scale, bool ones = false) {
        size_t n = 1;
        for (int64_t d : shape) {
            n *= (size_t) d;
        }
        std::vector<float> v = ones ? std::vector<float>(n, s.gemma_norm ? 0.0f : 1.0f) : make_vals(st, n, scale);
        ts[name]             = raw_tensor{s.dtype, std::move(shape), std::move(v)};
    };

    if (s.has_embed) {
        add("embed_tokens.weight", {s.V, s.H}, 0.25f);
    }
    add("fc.weight", {s.H, C * s.H}, 0.2f);
    add("hidden_norm.weight", {s.H}, 1.0f, true);
    add("norm.weight", {s.H}, 1.0f, true);
    for (int32_t l = 0; l < s.L; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", {s.H}, 1.0f, true);
        add(p + "post_attention_layernorm.weight", {s.H}, 1.0f, true);
        add(p + "self_attn.q_proj.weight", {Q, s.H}, 0.2f);
        add(p + "self_attn.k_proj.weight", {KV, s.H}, 0.2f);
        add(p + "self_attn.v_proj.weight", {KV, s.H}, 0.2f);
        add(p + "self_attn.o_proj.weight", {s.H, Q}, 0.2f);
        add(p + "self_attn.q_norm.weight", {s.D}, 1.0f, true);
        add(p + "self_attn.k_norm.weight", {s.D}, 1.0f, true);
        add(p + "mlp.gate_proj.weight", {s.I, s.H}, 0.15f);
        add(p + "mlp.up_proj.weight", {s.I, s.H}, 0.15f);
        add(p + "mlp.down_proj.weight", {s.H, s.I}, 0.15f);
        if (s.conv_k > 0) {
            const int64_t G = s.H / s.conv_g;
            auto          make_base = [&]() {
                std::vector<float> b((size_t) (2 * s.conv_k * s.H), 0.0f);
                for (int32_t side = 0; side < 2; ++side) {
                    for (int32_t c = 0; c < s.H; ++c) {
                        b[(size_t) ((side * s.conv_k) * s.H + c)] = 1.0f;
                    }
                }
                return b;
            };
            ts[p + "attention_conv.base_kernel"] = raw_tensor{s.dtype, {2, s.conv_k, s.H}, make_base()};
            add(p + "attention_conv.kernel_projection.weight", {2 * s.conv_k * G, s.H}, 0.1f);
            ts[p + "mlp_conv.base_kernel"] = raw_tensor{s.dtype, {2, s.conv_k, s.H}, make_base()};
            add(p + "mlp_conv.kernel_projection.weight", {2 * s.conv_k * G, s.H}, 0.1f);
        }
    }
    if (s.sel_rank > 0) {
        add("candidate_selector.hidden_projection.weight", {s.sel_rank, s.H}, 0.3f);
        add("candidate_selector.predecessor_codebook", {s.V, s.sel_rank}, 0.3f);
        add("candidate_selector.successor_codebook", {s.V, s.sel_rank}, 0.3f);
    }
    write_safetensors(dir / "model.safetensors", ts);
    return dir;
}

// Synthetic backend implementing taps, embeddings, LM head logits, restore points, and deterministic transitions.
class mock_backend final : public q4::backend {
  public:
    mock_backend(int32_t n_vocab, int32_t n_embd, int32_t n_layer) : n_layer_(n_layer) {
        info_.name      = "mock";
        info_.n_vocab   = (uint32_t) n_vocab;
        info_.n_embd    = (uint32_t) n_embd;
        info_.n_ctx     = 256;
        info_.n_seq_max = 4;
        uint64_t st     = 0x9e3779b97f4a7c15ull;
        embd_           = make_vals(st, (size_t) n_vocab * (size_t) n_embd, 0.3f);
        head_           = make_vals(st, (size_t) n_vocab * (size_t) n_embd, 0.4f);
    }

    const q4::backend_info & info() const override { return info_; }
    q4::backend_memory       memory() const override { return {}; }
    q4::backend_counters     counters() const override { return {}; }
    int32_t                  seq_new() override {
        seqs_.emplace_back();
        return (int32_t) seqs_.size() - 1;
    }
    void    seq_free(int32_t) override {}
    void    seq_clear(int32_t s) override { seqs_.at((size_t) s).clear(); }
    void    seq_copy(int32_t src, int32_t dst) override { seqs_.at((size_t) dst) = seqs_.at((size_t) src); }
    int64_t seq_len(int32_t s) const override { return (int64_t) seqs_.at((size_t) s).size(); }

    bool tap_layers(const std::vector<int32_t> & layers) override {
        for (int32_t l : layers) {
            if (l < 0 || l >= n_layer_) {
                return false;
            }
        }
        tap_ = layers;
        return true;
    }
    bool tap_read(int32_t seq, std::vector<float> & out) override {
        auto it = taps_.find(seq);
        if (tap_.empty() || it == taps_.end()) {
            out.clear();
            return false;
        }
        out = it->second;
        return true;
    }
    bool token_embd_row(int32_t id, std::vector<float> & out) const override {
        if (id < 0 || id >= (int32_t) info_.n_vocab) {
            out.clear();
            return false;
        }
        const size_t H = info_.n_embd;
        out.assign(embd_.begin() + (ptrdiff_t) ((size_t) id * H), embd_.begin() + (ptrdiff_t) ((size_t) (id + 1) * H));
        return true;
    }
    bool head_logits(const float * hidden, std::vector<float> & out) const override {
        const size_t V = info_.n_vocab;
        const size_t H = info_.n_embd;
        out.resize(V);
        for (size_t v = 0; v < V; ++v) {
            double acc = 0.0;
            for (size_t i = 0; i < H; ++i) {
                acc += (double) head_[v * H + i] * (double) hidden[i];
            }
            out[v] = (float) acc;
        }
        return true;
    }

    q4::append_result append(int32_t seq, const q4::seq_input & in, const q4::append_options & opt) override {
        auto & s = seqs_.at((size_t) seq);
        std::vector<float> rows;
        const size_t       V = info_.n_vocab;
        const size_t       H = info_.n_embd;
        const size_t       C = tap_.size();
        std::vector<float> cur_taps(C * (size_t) in.n * H, 0.0f);
        for (int64_t i = 0; i < in.n; ++i) {
            const int32_t tok = in.tokens[i];
            s.push_back(tok);
            for (size_t li = 0; li < C; ++li) {
                float * dst = cur_taps.data() + (li * (size_t) in.n + (size_t) i) * H;
                for (size_t h = 0; h < H; ++h) {
                    dst[h] = embd_[(size_t) tok * H + h] * (float) (tap_[li] + 1) * 0.25f;
                }
            }
            if (opt.logits == q4::logits_mode::all || (opt.logits == q4::logits_mode::last && i + 1 == in.n)) {
                const size_t old = rows.size();
                rows.resize(old + V);
                const int32_t nxt = (int32_t) (((int64_t) tok * 7 + (int64_t) s.size() * 3 + 5) % (int64_t) (V - 1));
                for (size_t v = 0; v < V; ++v) {
                    rows[old + v] = (v == (size_t) nxt) ? 10.0f : ((float) v * 0.001f);
                }
            }
        }
        if (!tap_.empty()) {
            taps_[seq] = std::move(cur_taps);
        }
        if (opt.logits_out && opt.logits != q4::logits_mode::none) {
            opt.logits_out->swap(rows);
        }
        q4::append_result r;
        r.n_done = in.n;
        return r;
    }

    q4::restore_point rp_take(int32_t seq) override {
        const int32_t id = next_rp_++;
        rps_[id]         = seqs_.at((size_t) seq);
        return q4::restore_point{id, (int64_t) rps_[id].size(), 0};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override { seqs_.at((size_t) seq) = rps_.at(rp); }

  private:
    q4::backend_info                      info_;
    int32_t                               n_layer_ = 0;
    std::vector<float>                    embd_, head_;
    std::vector<int32_t>                  tap_;
    std::vector<std::vector<int32_t>>     seqs_;
    std::map<int32_t, std::vector<float>> taps_;
    std::map<int32_t, std::vector<int32_t>> rps_;
    int32_t                               next_rp_ = 1;
};

void test_loader_and_errors(const std::filesystem::path & tmp) {
    tiny_spec s;
    const auto d = write_tiny_ckpt(tmp / "d2_ok", s, 42);
    auto m       = q4::dflash2_model::load(d.string());
    expect(m->cfg().hidden_size == s.H, "hidden_size loaded");
    expect(m->cfg().sliding_window == s.window, "sliding_window loaded");
    expect(m->cfg().is_causal, "is_causal loaded");
    expect(m->has_selector(), "selector enabled");
    expect(!m->has_embed_tokens(), "no draft embed_tokens");
    expect(m->tensor_count() == (size_t) (3 + s.L * 15 + 3), "expected tensor count");

    // Truncated safetensors must throw
    const auto bad = tmp / "d2_bad";
    std::filesystem::copy(d, bad, std::filesystem::copy_options::recursive);
    write_text(bad / "model.safetensors", "short");
    bool threw = false;
    try {
        (void) q4::dflash2_model::load(bad.string());
    } catch (const q4::error &) {
        threw = true;
    }
    expect(threw, "truncated safetensors rejected");

    // Missing tensor must throw
    const auto bad2 = tmp / "d2_missing";
    std::filesystem::create_directories(bad2);
    std::filesystem::copy_file(d / "config.json", bad2 / "config.json");
    write_safetensors(bad2 / "model.safetensors", {{"fc.weight", {"F32", {1}, {1.0f}}}});
    threw = false;
    try {
        (void) q4::dflash2_model::load(bad2.string());
    } catch (const q4::error &) {
        threw = true;
    }
    expect(threw, "missing tensors rejected");
}

void test_conv_and_forward_invariants(const std::filesystem::path & tmp) {
    tiny_spec s;
    s.dtype = "F32";
    const auto d = write_tiny_ckpt(tmp / "d2_f32", s, 99);
    auto m       = q4::dflash2_model::load(d.string());

    // Grouped conv boundary: token 0 in block must not read negative tap, token 1..block_size-1 must depend on prev.
    const int32_t      n = s.block_size;
    std::vector<float> x0((size_t) (n * s.H), 1.0f);
    std::vector<float> x1 = x0;
    for (int32_t h = 0; h < s.H; ++h) {
        x1[(size_t) h] = 9.0f;  // perturb slot 0 only
    }
    std::vector<float> y0, y1, c0, c1;
    m->conv_prepare(0, false, x0.data(), n, y0, c0);
    m->conv_prepare(0, false, x1.data(), n, y1, c1);
    float diff_slot1 = 0.0f;
    for (int32_t h = 0; h < s.H; ++h) {
        diff_slot1 = std::max(diff_slot1, std::fabs(y0[(size_t) (s.H + h)] - y1[(size_t) (s.H + h)]));
    }
    expect(diff_slot1 > 1e-4f, "grouped conv tap-1 mixes slot 0 into slot 1");

    // Non-mutation invariant (save_kv_cache = false) + causal vs sliding window eviction
    q4::dflash2_model::kv_cache ctx;
    m->init_cache(ctx);
    uint64_t           st   = 7;
    const int32_t      C    = (int32_t) s.taps.size();
    std::vector<float> taps = make_vals(st, (size_t) (10 * C * s.H), 0.3f);  // > window (6)
    m->append_context(ctx, taps.data(), 10, 0);
    expect(ctx.len == 10, "ctx len after append");
    expect(ctx.first_pos == 10 - s.window, "sliding window evicted oldest entries");

    std::vector<float> blk = make_vals(st, (size_t) (s.block_size * s.H), 0.3f);
    std::vector<float> h1, h2;
    m->forward_block(ctx, blk.data(), s.block_size, h1);
    expect(ctx.len == 10, "forward_block does not mutate context cache");
    m->forward_block(ctx, blk.data(), s.block_size, h2);
    expect(h1.size() == h2.size(), "repeated forward_block size matches");
    for (size_t i = 0; i < h1.size(); ++i) {
        expect_near(h1[i], h2[i], 0.0f, "repeated forward_block bit-identical");
    }

    // Rewind inside retained window works; rewinding behind first_pos fails cleanly.
    expect(!m->rewind_cache(ctx, 2), "cannot rewind behind evicted window");
    expect(m->rewind_cache(ctx, 8), "rewind inside retained window succeeds");
    expect(ctx.len == 8, "ctx len updated on rewind");
}

void test_selector_and_softcap(const std::filesystem::path & tmp) {
    tiny_spec s;
    s.dtype    = "F32";
    s.out_mul  = 0.5f;
    s.softcap  = 4.0f;
    s.sel_topk = 4;
    const auto d = write_tiny_ckpt(tmp / "d2_sel", s, 123);
    auto m       = q4::dflash2_model::load(d.string());

    std::vector<float> hidden((size_t) (4 * s.H), 0.2f);
    auto head = [&](const float *, std::vector<float> & logits) {
        logits.assign((size_t) s.V, -5.0f);
        logits[3]  = 8.0f;
        logits[7]  = 7.9f;
        logits[11] = 7.8f;
        logits[15] = 7.7f;
        return true;
    };
    std::vector<int32_t> toks, toks_cut;
    std::vector<float>   cum, cum_cut;
    m->select_tokens(hidden.data(), 3, /*anchor=*/1, 3, /*n_free=*/0, /*p_min=*/0.0f, head, toks, cum);
    expect(toks.size() == 3 && cum.size() == 3, "selector returned full requested chain");
    for (int32_t t : toks) {
        expect(t == 3 || t == 7 || t == 11 || t == 15, "selector picks from top-k candidates");
    }
    expect(cum[0] >= cum[1] && cum[1] >= cum[2], "cumulative confidence non-increasing");

    // High p_min with n_free=1 keeps exactly 1 forced token when step probability < p_min
    m->select_tokens(hidden.data(), 3, /*anchor=*/1, 3, /*n_free=*/1, /*p_min=*/0.99f, head, toks_cut, cum_cut);
    expect(toks_cut.size() == 1, "n_free=1 + high p_min stops after first token");
}

void test_dflash1_and_gemma(const std::filesystem::path & tmp) {
    tiny_spec s;
    s.dtype      = "F16";
    s.conv_k     = 0;
    s.conv_g     = 0;
    s.sel_rank   = 0;
    s.window     = 0;
    s.causal     = false;
    s.gemma_norm = true;
    s.has_embed  = true;
    const auto d = write_tiny_ckpt(tmp / "d1_f16", s, 555);
    auto m       = q4::dflash2_model::load(d.string());
    expect(!m->cfg().is_causal, "bidirectional block loaded");
    expect(!m->has_selector(), "no selector in DFlash1");
    expect(m->has_embed_tokens(), "draft embed_tokens loaded");

    q4::dflash2_model::kv_cache ctx;
    m->init_cache(ctx);
    uint64_t           st   = 321;
    std::vector<float> taps = make_vals(st, (size_t) (4 * s.taps.size() * s.H), 0.25f);
    m->append_context(ctx, taps.data(), 4, 0);
    std::vector<float> blk((size_t) (s.block_size * s.H), 0.0f);
    for (int32_t i = 0; i < s.block_size; ++i) {
        m->embed_row(i + 1, blk.data() + (size_t) i * (size_t) s.H);
    }
    std::vector<float> h;
    m->forward_block(ctx, blk.data(), s.block_size, h);
    bool all_finite = true;
    for (float v : h) {
        all_finite = all_finite && std::isfinite(v);
    }
    expect(all_finite, "DFlash1 F16 Gemma forward finite");
}

void test_spec_decoder_integration(const std::filesystem::path & tmp) {
    tiny_spec s;
    const auto d   = write_tiny_ckpt(tmp / "d2_int", s, 777);
    auto       mdl = std::shared_ptr<const q4::dflash2_model>(q4::dflash2_model::load(d.string()));
    q4::dflash2_drafter df2(mdl);

    auto run_once = [&](bool use_df2, std::vector<int32_t> & out_toks, q4::draft_stats & st_out) {
        mock_backend be(s.V, s.H, 6);
        if (use_df2) {
            expect(be.tap_layers(s.taps), "mock tap_layers accepted");
            df2.reset_context();
        }
        const int32_t        seq    = be.seq_new();
        std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
        std::vector<float>   logits;
        q4::seq_input        pin{static_cast<int64_t>(prompt.size()), prompt.data(), nullptr, nullptr};
        q4::append_options   ao;
        ao.logits     = q4::logits_mode::last;
        ao.logits_out = &logits;
        be.append(seq, pin, ao);
        if (use_df2) {
            df2.observe_append(&be, seq, 0, (int64_t) prompt.size(), (int64_t) prompt.size());
        }

        std::vector<int32_t> live = prompt;
        q4::sampler          smp(s.V);
        q4::sampling_params  sp;
        sp.temperature = 0.0f;
        smp.reset(sp, 42);
        std::vector<uint8_t> end_mask((size_t) s.V, 0);
        end_mask[(size_t) (s.V - 1)] = 1;

        q4::decode_setup ds;
        ds.be       = &be;
        ds.seq      = seq;
        ds.live     = &live;
        ds.smp      = &smp;
        ds.end_mask = end_mask.data();
        ds.prompt   = prompt.data();
        ds.n_prompt = prompt.size();
        ds.max_new  = 14;
        ds.emit     = [](const std::string &) {};
        ds.wrote    = [&](int32_t t) { out_toks.push_back(t); };
        if (use_df2) {
            ds.draft.window = s.block_size;
            ds.draft.min_p  = 0.0f;
            ds.more.push_back(&df2);
        } else {
            ds.draft.window = 1;
        }
        q4::spec_decoder dec(ds);
        dec.begin(logits.data());
        while (!dec.done()) {
            dec.round();
        }
        dec.settle();
        st_out = dec.stats();
        if (use_df2) {
            expect(df2.ctx_len() == (int64_t) live.size(), "drafter ctx_len tracks settled sequence length");
        }
    };

    std::vector<int32_t> plain_toks, df2_toks;
    q4::draft_stats      plain_st, df2_st;
    run_once(false, plain_toks, plain_st);
    run_once(true, df2_toks, df2_st);
    expect(plain_toks == df2_toks, "DFlash2 greedy tokens match plain decode exactly");
    expect(df2_st.offered[(int) q4::draft_source::trained] > 0, "DFlash2 offered drafts");
    expect(df2_st.rounds[(int) q4::draft_source::trained] > 0, "DFlash2 ran rounds");
}

void test_real_checkpoint_if_env() {
    const char * dir = std::getenv("MAYA_TEST_DFLASH2_DIR");
    if (!dir || !*dir) {
        std::cout << "test_dflash2: real checkpoint smoke skipped (MAYA_TEST_DFLASH2_DIR unset)\n";
        return;
    }
    auto m = q4::dflash2_model::load(dir);
    expect(m->cfg().hidden_size > 0 && m->tensor_count() >= 70, "real DFlash2 checkpoint loaded");
    std::cout << "test_dflash2: loaded real checkpoint " << dir << " (" << m->tensor_count() << " tensors, "
              << (m->tensor_bytes() >> 20) << " MiB)\n";
}

}  // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "maya_q4_test_dflash2";
    try {
        test_loader_and_errors(tmp);
        test_conv_and_forward_invariants(tmp);
        test_selector_and_softcap(tmp);
        test_dflash1_and_gemma(tmp);
        test_spec_decoder_integration(tmp);
        test_real_checkpoint_if_env();
    } catch (const std::exception & e) {
        std::cerr << "EXCEPTION: " << e.what() << "\n";
        ++g_fails;
    }
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::cout << "test_dflash2: " << (g_checks - g_fails) << "/" << g_checks << " checks passed\n";
    return g_fails == 0 ? 0 : 1;
}
