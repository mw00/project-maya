#pragma once
// engine/src/glimmer/glimmer_vision.hpp - vision encoder for the Muse-Glimmer 1.5 mmproj GGUF, as transformers'
// modeling_muse_glimmer.py computes it. On the CPU from the file's own F32, F16, BF16, Q8_0 and Q4_1 tensors, or on the
// card (use_gpu; glimmer_vision_gpu.hpp) from fp16 copies.

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

struct VisionImageResult {
    int n_tokens = 0;   // number of projected image tokens after 2x2 spatial merge
    int nx = 0;         // grid width after merge
    int ny = 0;         // grid height after merge
    int proj_dim = 0;   // output width (6656 for Muse-Glimmer-1.5-30B)
    std::vector<float> emb; // [n_tokens, proj_dim] row-major
};

class GlimmerVision {
public:
    GlimmerVision();
    ~GlimmerVision();

    bool load(const std::string& mmproj_gguf, std::string& err);
    bool loaded() const { return loaded_; }
    int proj_dim() const { return proj_dim_; }
    int image_size() const { return image_size_; }

    /// Move the encoder to the current CUDA device if it fits in spare_bytes; else `why`, and it stays on the CPU.
    /// out_eps: the text model's RMS norm epsilon.
    bool use_gpu(size_t spare_bytes, float out_eps, std::string& why);
    bool on_gpu() const;
    /// The most positions one picture takes: the release's limit on the card, a quarter of it on the CPU, for time.
    int max_tokens() const;

    /// The positions a picture will take, from its header.
    bool image_tokens(const std::string& image_path, int& n, std::string& err) const;

    // Encode a PNG/JPEG/BMP/WebP image file into [n_tokens, proj_dim] float32 embeddings.
    bool encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const;

private:
    static constexpr int kGpuTokens = 4096, kCpuTokens = 1024;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int proj_dim_ = 0;
    int image_size_ = 896;
};

} // namespace strata::glimmer
