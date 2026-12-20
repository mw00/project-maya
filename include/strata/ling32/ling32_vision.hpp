// include/strata/ling32/ling32_vision.hpp - image input of Ling-3.2-Air: host side (no GPU code in this header).
//
//   * the Ling-3.2-Air-Vision.strata weights (qwen3_moe_vit, 27 blocks, hidden 1152, 16 heads x 72, ffn 4304, patch 16, spatial merge 2, then linear_proj 4608 -> 2560 -> 2560),
//   * picture preparation: decode (stb_image), smart_resize, Pillow's bicubic resize arithmetic, rescale / normalize, patchify into merge-block order
//     (written from the public Pillow resampling definition and the model's image processor code; Strata's own Hy4 / Inkling picture code is the donor, nothing from ggml / mtmd),
//   * the encoder on the CPU (float32, AVX2 + FMA with a scalar fallback; BF16 weights widened on the fly),
//   * the 3-axis M-RoPE positions of a prompt that carries pictures (bailing_3drope: "body diagonal" layout),
//   * placeholder expansion of a prompt (processor: <|vision_start|> + N x <|image_pad|> + <|vision_end|> + "\n").
// The GPU encoder is in ling32_vision_gpu.hpp (CUDA / HIP builds only).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::ling32 {

struct VisionCfg {
    int depth = 27, hidden = 1152, heads = 16, ffn = 4304, patch = 16, merge = 2, temporal = 2, pos_side = 48, out_dim = 2560;
    int image_token = 157157, start_token = 157158, end_token = 157159;
    int64_t min_pixels = 4096, max_pixels = 4194304;       // preprocessor_config.json of inclusionAI/Ling-3.2-air
    float eps = 1e-6f;
    float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    int head_dim() const { return hidden / heads; }
    int patch_vals() const { return 3 * temporal * patch * patch; }        // 1536
    int merged_dim() const { return hidden * merge * merge; }              // 4608
    // Qwen4-35B-A3B-Vision.strata (qwen4_vision_27L_patch16): the projector is fc1 [4608 -> 4608] -> GELU -> fc2 [4608 -> 2048] (Ling: [4608 -> out] -> GELU -> [out -> out]), the pixels are
    // (x / 255 - 0.5) / 0.5, M-RoPE positions are the model processor's (t = p, h = p + y, w = p + x; the text after continues at p + max(ny, nx)), no newline after <|vision_end|>
    bool qwen = false;
    int mid_dim = 0;                                                      // the projector's hidden width (0: out_dim)
    int mid() const { return mid_dim > 0 ? mid_dim : out_dim; }
};

struct VisionBlock {
    std::vector<float> n1w, n1b, n2w, n2b, qkv_b, proj_b, fc1_b, fc2_b;
    std::vector<uint16_t> qkv_w, proj_w, fc1_w, fc2_w;                    // BF16 [out, in]
};

struct VisionWeights {
    VisionCfg c;
    std::vector<uint16_t> patch_w;                                        // BF16 [hidden, 1536] (the conv3d kernel flattened [C, T, P, P])
    std::vector<float> patch_b, merger_w, merger_b, lp0_b, lp2_b;
    std::vector<uint16_t> pos, lp0_w, lp2_w;                              // pos [pos_side^2, hidden]; lp0 [out, 4608]; lp2 [out, out]
    std::vector<VisionBlock> blk;
    uint64_t bytes() const;
    bool load(const std::string& path, std::string& err, bool header_only = false);   // reads the whole file's tensors into host memory (~830 MiB); header_only: the config and the tensor table (names, shapes) are checked, no weight is read
};

struct PreparedImage {
    int h = 0, w = 0;                  // resized size in pixels (multiples of patch * merge)
    int gh = 0, gw = 0;                // patch grid (h / 16, w / 16); one temporal step
    std::vector<uint8_t> rgb;          // h * w * 3, the resized picture
    std::vector<float> pix;            // [gh * gw, 1536]: the encoder input, merge-block order
    int tokens() const { return gh * gw / 4; }   // embeddings = image-pad tokens of the picture
};

// geometry
// reader_rule: the arithmetic of strata-vision's own tower (what the GGUF build and the Mac use for the same model: float32, std::round = half away from zero), so a picture gets the same token grid; false: the processor's (Python round, half to even)
bool vision_smart_resize(int h, int w, int factor, int64_t min_px, int64_t max_px, int& oh, int& ow, bool reader_rule = false);
// decode a file (JPEG, PNG, BMP, GIF; alpha dropped) / take raw RGB, resize, normalise, patchify
bool vision_prepare_file(const VisionCfg& c, const std::string& path, PreparedImage& out, std::string& err);
bool vision_prepare_rgb(const VisionCfg& c, const uint8_t* rgb, int w, int h, PreparedImage& out, std::string& err);
// Pillow Image.resize(BICUBIC) on RGB8 (support scaled by the reduction, 22-bit fixed point taps, 8-bit intermediate after the horizontal pass)
void vision_pil_resize_rgb(const uint8_t* src, int sw, int sh, std::vector<uint8_t>& dst, int dw, int dh);

// The encoder on the CPU, float32. out = [tokens, out_dim]. `threads` 0 = all cores. `ck` (optional) receives checkpoints: "embed", "blk0", "blk13", "blk26", "merged" (post-norm [tokens, 4608]).
struct VisionCheckpoints {
    std::vector<float> embed, blk0, blk13, blk26, merged;
};
bool vision_encode_cpu(const VisionWeights& w, const PreparedImage& img, std::vector<float>& out, std::string& err, int threads = 0, VisionCheckpoints* ck = nullptr);

// ---- the prompt side -------------------------------------------------------------------------------------------------------------------------------------------------
// ids carry, per picture, <|vision_start|> <|image_pad|> x N <|vision_end|> [ "\n" ] (N = tokens() of that picture). expand_image_pads turns a prompt that has ONE pad per
// picture into that form (newline_id < 0: no "\n" token appended). Returns false with err when the pad count and the picture count differ.
bool vision_expand_pads(const VisionCfg& c, const std::vector<int>& ids, const std::vector<int>& tokens_per_image, int newline_id, std::vector<int>& out, std::string& err);

// 3-axis rope positions (T, H, W) of every token and the offset of the tokens after the prompt (position of cache index i >= n is i + delta).
struct MmPositions {
    std::vector<int32_t> p[3];
    int delta = 0;
    bool active = false;               // false: no picture, text positions (index) on all axes
};
// grids = (gh, gw) patch grids of the pictures in prompt order. Needs one run of image-pad tokens per picture of exactly gh*gw/4 tokens.
bool vision_mrope_positions(const VisionCfg& c, const std::vector<int>& ids, const std::vector<std::pair<int, int>>& grids, MmPositions& out, std::string& err);
// Qwen4 (VisionCfg::qwen): the model processor's layout, t = p, h = p + y, w = p + x, the text after continues at p + max(rows, cols); out.delta = next position - n
bool vision_mrope_positions_qwen(const VisionCfg& c, const std::vector<int>& ids, const std::vector<std::pair<int, int>>& grids, MmPositions& out, std::string& err);
// the rope axis of MLA pair j (0..31): 0 = T, 1 = H, 2 = W   (mrope_section [8, 12, 12], video layout: pairs 0..23 alternate H, W; 24..31 are T)
inline int vision_mrope_axis(int j) { return j < 24 ? (j % 2 == 0 ? 1 : 2) : 0; }

// the runner's options for pictures (strata-ling32 --vision FILE --image F ...)
struct VisionRunOpts {
    std::string file;                 // Ling-3.2-Air-Vision.strata
    std::string backend = "auto";     // auto | cpu | gpu
    double idle_s = 120.0;            // GPU encoder: unload the weights after this many idle seconds (0 = never)
    int threads = 0;                  // CPU encoder threads (0 = all)
    int device = 0;
    std::string ref_dir;              // test knob: take the picture embeddings from DIR/<picture stem>.out.f32 (the float64 reference's output as float32) instead of encoding
    int64_t max_pixels = 0;          // > 0: smaller picture budget than the model's 4194304 (a user choice; the default keeps the model's own processor)
    int newline_id = 198;             // token appended after <|vision_end|> when the prompt carries ONE placeholder per picture (the processor's "\n"); -1 = none
    std::vector<std::string> images;
};

// when to use which encoder (owner plan): GPU encoder at 24 GB of VRAM or more, CPU below. Returns "gpu" or "cpu".
inline const char* vision_default_backend(uint64_t device_total_bytes) { return device_total_bytes >= (24ull << 30) ? "gpu" : "cpu"; }

}  // namespace strata::ling32
