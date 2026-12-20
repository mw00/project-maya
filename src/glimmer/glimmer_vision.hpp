#pragma once
// engine/src/glimmer/glimmer_vision.hpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF
// Supports F32, BF16, Q8_0, and Q4_1 tensor layouts directly (0 bytes GPU VRAM overhead).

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

    // Encode a PNG/JPEG/BMP/WebP image file into [n_tokens, proj_dim] float32 embeddings.
    bool encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool loaded_ = false;
    int proj_dim_ = 0;
    int image_size_ = 896;
};

} // namespace strata::glimmer
