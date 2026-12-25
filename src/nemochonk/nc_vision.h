// Project Maya - nemochonk
//
// NemoChonk (Mistral 5 Nano / Pixtral) vision tower: MMI1 parser, OpenCV-compatible INTER_AREA resize,
// CPU reference encoder (FP32 over mmproj GGUF), and on-demand GPU encoder (CUDA / HIP / SYCL, zero persistent VRAM).
#pragma once

#include "nc_mmproj.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace nc {

struct rgb_image {
    int32_t              width  = 0;
    int32_t              height = 0;
    std::vector<uint8_t> rgb;  // height * width * 3 (R, G, B top-to-bottom)
};

struct image_size {
    int32_t width  = 0;
    int32_t height = 0;
};

struct mmi1_picture {
    int64_t   start = 0;  // index of the picture's first [IMG] token in the prompt's ids
    rgb_image image;
};

// Mistral ImageEncoder target size: cap longest side at max_image_size (round half-to-even),
// then ceil each side to a multiple of factor = patch_size * spatial_merge_size (28).
image_size vision_target_size(int32_t width, int32_t height, int32_t factor, int32_t max_image_size);

// OpenCV cv2.INTER_AREA-compatible resize (exact area box average on downsample, OpenCV INTER_AREA
// linear rule on upsample). Input and output are 8-bit RGB; float32 version outputs float32 RGB in [0, 255].
std::vector<float> vision_resize_area_f32(const rgb_image & src, int32_t dst_w, int32_t dst_h);
rgb_image          vision_resize_area(const rgb_image & src, int32_t dst_w, int32_t dst_h);

// Parses an MMI1 file: "MMI1", int32 count, then per picture int64 start, int32 width, int32 height,
// height * width * 3 RGB bytes (little-endian). Throws nc::error on bad/truncated data.
std::vector<mmi1_picture> vision_parse_mmi1(const uint8_t * data, size_t n_bytes);
std::vector<mmi1_picture> vision_read_mmi1(const std::string & path);

// Compatibility helpers kept for nc_serve.cpp (NemoChonk text model is NoPE: linear positions).
inline void vision_text_positions(int32_t, int32_t, int32_t p0, int32_t * pos4) {
    pos4[0] = p0;
    pos4[1] = p0;
    pos4[2] = p0;
    pos4[3] = 0;
}
inline int32_t vision_text_advance(int32_t nx, int32_t ny) { return ny * (nx + 1); }

struct vision_options {
    int n_threads  = 0;   // CPU threads (0 = physical cores)
    int gpu_device = -1;  // >= 0: run vision tower on demand on this GPU (zero persistent VRAM), fallback to CPU
};

// Optional cancellation and layer-progress callbacks for vision encoding (used by nc_serve).
struct vision_hooks {
    std::function<bool()>                                           cancel;
    std::function<void(int32_t layer_done, int32_t n_layers, const char * device)> progress;
};

struct vision_cancelled : std::runtime_error {
    vision_cancelled() : std::runtime_error("vision encoding cancelled") {}
};

struct vision_output {
    int32_t width  = 0;
    int32_t height = 0;
    int32_t nx     = 0;  // merged token columns = width / (patch_size * spatial_merge_size)
    int32_t ny     = 0;  // merged token rows    = height / (patch_size * spatial_merge_size)
    int32_t n_embd = 0;  // text embedding dim (3072)
    int32_t n_pos  = 0;  // total tokens in prompt span: ny * (nx + 1) when break/end used, else nx * ny

    std::vector<float>   embd;  // nx * ny rows of n_embd floats (row-major [IMG] embeddings)
    std::vector<int32_t> pos;   // nx * ny * 4 (linear positions, kept for nc_serve compatibility)

    int64_t n_rows() const { return (int64_t) nx * (int64_t) ny; }
    int64_t n_span_tokens() const { return (int64_t) ny * ((int64_t) nx + 1); }
};

class vision_tower {
  public:
    explicit vision_tower(const mmproj & mp, const vision_options & opt = {});
    ~vision_tower();

    vision_tower(const vision_tower &) = delete;
    vision_tower & operator=(const vision_tower &) = delete;

    const mmproj & proj() const;

    // Resizes picture to target_size (copy if already exact multiple of factor <= max_image_size).
    rgb_image prepare(const rgb_image & pic) const;

    // Encodes an RGB image (must be multiple of factor and <= max_image_size; call prepare() first if raw).
    vision_output encode(const rgb_image & pic, int32_t p0 = 0, const vision_hooks * hooks = nullptr);

    // Encodes pre-normalized float32 CHW pixels [3, height, width] directly (for exact reference parity).
    vision_output encode_chw(const float * chw, int32_t width, int32_t height, int32_t p0 = 0,
                             const vision_hooks * hooks = nullptr);

    // Force CPU reference path (for parity tests and fallback).
    vision_output encode_chw_cpu(const float * chw, int32_t width, int32_t height, int32_t p0 = 0,
                                 const vision_hooks * hooks = nullptr);

  private:
    struct impl;
    std::unique_ptr<impl> p_;
};

using vision_gpu_encode_fn = bool (*)(const mmproj & mp, const float * chw, int32_t width, int32_t height,
                                      int gpu_device, std::vector<float> & out_embd, std::string & err,
                                      const vision_hooks * hooks, bool * cancelled);

// Registers the active GPU vision encoder (called from nc_main when built with CUDA/HIP/SYCL).
// Kept decoupled from nc_core so CPU-only test binaries link without GPU runtime libraries.
void vision_set_gpu_encoder(vision_gpu_encode_fn fn);

// Registers an idle GPU scratch slab (e.g. the text backend's transient workspace) that the on-demand
// GPU vision encoder may borrow while encoding an image, avoiding extra VRAM allocations on tight cards.
// Callers must ensure no other GPU work touches the slab while vision_tower::encode() runs and must
// unregister via vision_clear_shared_scratch() before freeing the slab.
void vision_set_shared_scratch(int gpu_device, void * ptr, size_t bytes);
void vision_clear_shared_scratch(int gpu_device, const void * expected_ptr = nullptr);
bool vision_get_shared_scratch(int gpu_device, void *& ptr, size_t & bytes);

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
// On-demand GPU vision encoder (src/nemochonk/gpu/nc_vision_gpu.cu).
// Allocates transient GPU buffers, streams mmproj weights layer-by-layer, frees all GPU memory before returning.
// Returns true on success; on OOM or error writes `err` and returns false so caller can fall back to CPU.
// On cancellation sets `*cancelled = true` (if non-null) and returns false without CPU fallback.
bool nc_vision_encode_gpu(const mmproj & mp, const float * chw, int32_t width, int32_t height, int gpu_device,
                          std::vector<float> & out_embd, std::string & err,
                          const vision_hooks * hooks = nullptr, bool * cancelled = nullptr);
#endif

}  // namespace nc
