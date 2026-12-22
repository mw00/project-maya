#pragma once
// engine/src/glimmer/glimmer_engine.hpp - Inference engine interface for Muse-Glimmer 1.5 GGUF

#include "glimmer_model.hpp"
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer {

struct SampleOptions {
    float temperature = 0.0f;
    int top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint64_t seed = 0;
    bool cvec = true;   // apply the loaded control vector (no effect without one)
};

// A control vector on the residual stream, with llama.cpp's meaning: after layer l in [first, last] (default 1 .. the last)
// h -= s (h . v) v with v unit (project), or h += d (add).
struct CvecOptions {
    std::vector<std::pair<std::string, float>> files;   // GGUF path, scale
    int first = -1, last = -1;
    bool project = false;
};

// A picture's rows in a prompt: ids[pos - pos0 .. + rows) are the negative ids append_image() wrote.
struct ImageSpan {
    std::string path;
    int pos = 0, rows = 0;
};

struct RunStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int generated_tokens = 0;
    int rounds = 0;
    double setup_s = 0.0;
    double swap_s = 0.0;      // (of setup_s) copying conversations aside and back (glimmer_slots.hpp)
    double pp_s = 0.0;
    double decode_s = 0.0;
    double wall_s = 0.0;
    double tok_s = 0.0;
};

enum class KvMode { Fp16, Q8_0, Q5_0, Q4_0 };

class GlimmerEngine {
public:
    GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                  int gpus, int max_context, KvMode kv_mode = KvMode::Fp16,
                  bool elastic = false, int kv_init_tokens = 4096,
                  const std::string& mmproj_path = "", bool mmproj_keep_ram = true);
    ~GlimmerEngine();

    const GlimmerConfig& config() const;
    const DFlashConfig& draft_config() const;
    size_t device_bytes(int dev) const;
    // What a GPU holds once the engine has loaded (the server's GPU map): the target's weights, its K/V caches, the
    // working buffers (act), the DFlash drafter (weights, buffers and its K/V), and the layers on that GPU.
    struct VramParts { size_t weights = 0, kv = 0, act = 0, drafter = 0; int first_layer = 0, last_layer = -1; };
    VramParts vram_parts(int dev) const;
    // Loads and switches on a control vector; call it before the first request. Returns "project:1-51" or the like.
    std::string load_control_vectors(const CvecOptions& o);
    // Switches the loaded control vector for what follows; a change drops the cached prompt. generate() calls it with its
    // options; a caller that fills the K/V cache itself first (images) calls it before that.
    void set_cvec(bool on);
    bool vision_on_gpu() const;
    bool has_mmproj() const;
    int max_image_tokens() const;   // the most tokens one image takes (0 without --mmproj)
    const std::string& mmproj_path() const;

    // Prefill token IDs into the target KV cache starting at pos0 (no generation).
    void prefill_tokens(const int32_t* token_ids, int T, int pos0);

    // Inject projected [T, n_embd] float32 embeddings (e.g. from an external mtmd CPU vision reader)
    // directly into the target KV cache starting at pos0.
    void ingest_embeddings(const float* emb_f32, int T, int pos0);

    // Append a picture's rows to a prompt that starts at pos0. generate() encodes the picture when it has to read them:
    // rows the prompt cache holds cost nothing.
    bool append_image(const std::string& path, std::vector<int32_t>& ids, std::vector<ImageSpan>& spans, int pos0, std::string& err) const;

    // Encode a PNG/JPEG/BMP image file on CPU/RAM using --mmproj and inject it into the KV cache.
    bool encode_and_ingest_image(const std::string& image_path, int pos0, int& out_tokens, std::string& err);

    // Generate tokens from prompt_ids. If on_delta is provided, called with newly committed token IDs;
    // returning false from on_delta stops generation early. on_prompt(read, total, cached, ms) is called before the prompt
    // is read (read = cached, ms = 0) and after each chunk of it, once the GPU has finished that chunk.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids, int max_tokens,
                                  const SampleOptions& opts, bool reuse_prefix,
                                  RunStats& stats,
                                  const std::function<bool(const std::vector<int32_t>&)>& on_delta = nullptr,
                                  int pos0_override = -1, const std::vector<ImageSpan>& images = {},
                                  const std::function<void(int, int, int, double)>& on_prompt = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::glimmer
