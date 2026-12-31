// Project Maya - qwen4moe
//
// The Qwen3-VL vision tower on the CPU, FP32 (plan 3.1b): a picture in, the rows the text model reads in place of
// its image tokens out, with the M-RoPE positions mtmd gives those rows. The mmproj file is read by q4_mmproj.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - tools/mtmd/models/qwen3vl.cpp (the graph),
// tools/mtmd/mtmd-graph.cpp (temporal merge, norms, FFN, attention, position-embedding resize),
// tools/mtmd/mtmd-subcontext.cpp (pixel layout, vision positions), tools/mtmd/mtmd-image.cpp (smart_resize, the
// Pillow-compatible bicubic resampler, normalisation), tools/mtmd/mtmd.cpp (image tokens, text positions, frame
// pairs) and the ggml CPU operators they use (conv_2d via im2col, norm, rope in vision mode, soft_max, gelu,
// interpolate). The code is written for this engine; the arithmetic follows the specification operation by
// operation:
//   - Pre-processing: smart_resize (float arithmetic, round half to even, factor = patch x merge, the mmproj's
//     min/max pixels or 8 to 4096 tokens), mtmd's Pillow-compatible bicubic resampler (bit-exact: 22-bit fixed
//     point, horizontal then vertical pass), then (v / 255 - mean) / std per channel.
//   - Patches: the Conv3D patch embedding with temporal size 2 as two Conv2D kernels; a still picture goes through
//     both (it is repeated in time), two video frames go one through each. Then the 2x2 spatial merge order, the
//     patch bias, the learned position embeddings resized bilinearly with align-corners, the optional pre-LN.
//   - Each block: LayerNorm, fused QKV, vision M-RoPE (rotation pairs (i, i + d_head/2), four d_head/4 sections at
//     base 10000; the patch row y drives the first quarter of the pairs and the column x the second, as ggml's
//     GGML_ROPE_TYPE_VISION does with mtmd's positions [y, x, y, x]), softmax attention over every patch, output
//     projection, residual, LayerNorm, GELU FFN, residual.
//   - The merger: LayerNorm over the ViT width, four consecutive patches (one 2x2 window) concatenated, mm.0, GELU,
//     mm.2.
//   - Rounding as llama.cpp's CPU backend rounds (vision_options::ggml_rounding, on by default): the conv reads the
//     pixels through an F16 im2col (unless the kernel is BF16), ggml_gelu goes through ggml's F16 table (as an
//     FMA build of ggml fills it: vision_gelu_ggml), and the activations of a matmul are converted to its weight's
//     dot-product type (BF16 weights: BF16; Q8_0-family weights: Q8_0; F32 and F16 weights: F32). With it off,
//     every activation stays FP32 and GELU is computed directly. The K and IQ formats' Q8_K activations are not
//     emulated: those weights differ by that rounding.
//   - Every activation is FP32; LayerNorm sums and softmax normalisers accumulate in double, as ggml does; dot
//     products use eight float lanes summed pairwise (the reduction q4_ref uses), an attention score sums
//     q[d] * k[d] in the order of d, and the softmax's exp is a branch-free float evaluation within 1.3 ulp of exp
//     (the same with every compiler and C library). The float order is not ggml's (which depends on the machine),
//     so the activations match libmtmd's to about 1e-7 relative until a GELU input lies that close to an F16
//     rounding boundary; the table then steps by one F16 ulp there, and the later activations carry that step
//     (about 1e-4 relative in the rows). With libmtmd's rounding decisions at those inputs (set_gelu_hook), the
//     rows match libmtmd's to about 2e-7 (tests/qwen4moe/test_vision.cpp, part oracle).
//
// Threads: matmuls split over output rows, attention over (head, eight queries) tiles, norms over rows. Every output
// element is computed by one thread in a fixed order, so the results do not depend on the thread count.
//
// The rows: a picture of W x H pixels (multiples of the factor) has (W/patch) x (H/patch) patches and
// nx x ny = (W/patch/2) x (H/patch/2) rows, in row-major order of the 2x2 windows. Placed at text position p0, row i
// gets the M-RoPE position (t, y, x, z) = (p0, p0 + i / nx, p0 + i % nx, 0), and the text after the picture continues
// at p0 + max(nx, ny) (mtmd's MTMD_POS_TYPE_MROPE). These rows and positions are what q4::ref_span takes.

#pragma once

#include "q4_mmproj.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace q4 {

// A picture as 8-bit RGB, rows top to bottom, 3 bytes per pixel (the MMI1 layout).
struct rgb_image {
    int32_t              width  = 0;
    int32_t              height = 0;
    std::vector<uint8_t> rgb;  // height x width x 3
};

struct image_size {
    int32_t width  = 0;
    int32_t height = 0;
};

inline bool operator==(const image_size & a, const image_size & b) {
    return a.width == b.width && a.height == b.height;
}

inline bool operator!=(const image_size & a, const image_size & b) {
    return !(a == b);
}

// --- picture geometry and pre-processing (mtmd-image.cpp) -----------------------------------------------------------

// The size a still picture is resized to (mtmd's dyn_size preprocessor: calc_size_preserved_ratio with
// round_half_even): each side rounded to a multiple of factor (half to even), at least factor; if that exceeds
// max_pixels the sides are scaled down (floor), if it is below min_pixels they are scaled up (ceil). Computed in float
// exactly as mtmd does. A non-positive width or height gives {0, 0}; a min/max of 0 disables that bound.
image_size vision_smart_resize(int32_t width, int32_t height, int32_t factor, int32_t min_pixels, int32_t max_pixels);

// Video frames (Qwen3VLVideoProcessor sizing, mtmd_image_preprocessor_qwen3vl::get_video_frame_size): the size of
// n_frames frames of width x height, with 4096 to 25165824 pixels over the clip and a temporal patch of 2 (double
// arithmetic, edges below the factor scaled up first).
image_size vision_video_frame_size(int32_t n_frames, int32_t width, int32_t height, int32_t factor);
// A decoded video frame snapped to the grid (preprocess_video_frame): each side to the nearest multiple of factor
// (half to even), at least factor.
image_size vision_snap_to_grid(int32_t width, int32_t height, int32_t factor);

// The bicubic filter of mtmd's resampler (Pillow's, a = -0.5), at distance x from the pixel centre.
double vision_bicubic_filter(double x);
// mtmd's Pillow-compatible bicubic resize (img_tool::resize_pillow), bit-exact: 22-bit fixed-point weights, the
// horizontal pass first (to 8 bits), then the vertical one; a pass whose size does not change is skipped, and a
// picture already at the size is copied. Throws q4::error for an empty picture or a target outside 1..65536.
rgb_image vision_resize_bicubic(const rgb_image & src, int32_t width, int32_t height);

// ggml_vec_gelu_f32 as llama.cpp's CPU backend computes it (GGML_GELU_FP16): 0 at or below -10, x at or above 10,
// else the F16 table entry of x rounded to F16. The table holds ggml_gelu_f32 (the tanh form) of every F16 value,
// rounded to F16, computed as GCC and clang compile it for an FMA target (llama.cpp's x86-64 builds with FMA and its
// ARM64 builds: 1 + a x^2 is one fused multiply-add). A ggml built without that contraction has a table that differs
// at one entry, x = -1.9990234375, by one F16 ulp.
float vision_gelu_ggml(float x);

// ggml_interpolate in GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS: a src_w x src_h grid of cells of n
// floats (cell (x, y) at src + (y * src_w + x) * n) resampled to dst_w x dst_h cells, as ggml's CPU operator does.
void vision_resize_grid_bilinear(const float * src, int32_t src_w, int32_t src_h, int64_t n, float * dst, int32_t dst_w,
                                 int32_t dst_h);

// The vision rotary table of one patch: cache[2*i] = cos, cache[2*i + 1] = sin of the angle that rotates the pair
// (i, i + d_head/2), for i < d_head/2, as ggml_mrope_cache_init builds it for GGML_ROPE_TYPE_VISION with mtmd's
// positions (y, x, y, x), sections d_head/4 each, base 10000. cache holds d_head floats.
void vision_rope_cache(int32_t y, int32_t x, int32_t d_head, float * cache);

// The token index of patch (px, py) on a grid nx_patches wide (even): the 2x2 windows in row-major order, the four
// patches of a window in row-major order (the qwen3vl graph's spatial merge).
int64_t vision_patch_index(int32_t px, int32_t py, int32_t nx_patches);

// The text model's positions of a picture's nx x ny rows placed at p0: pos4[4*i .. 4*i+3] = (t, y, x, z) =
// (p0, p0 + i / nx, p0 + i % nx, 0). The text after the picture continues at p0 + vision_text_advance(nx, ny).
void    vision_text_positions(int32_t nx, int32_t ny, int32_t p0, int32_t * pos4);
int32_t vision_text_advance(int32_t nx, int32_t ny);

// --- the GENI picture file (docs/qwen4moe/PROTOCOL.md 3.3, MMI1) ----------------------------------------------------

struct mmi1_picture {
    int64_t   start = 0;  // the position of the picture's first image token in the request's ids
    rgb_image image;      // already resized by the server
};

// Parses an MMI1 file: "MMI1", int32 count, then per picture int64 start, int32 width, int32 height and
// height x width x 3 bytes, all little-endian. Throws q4::error on a malformed or truncated file.
std::vector<mmi1_picture> vision_parse_mmi1(const uint8_t * data, size_t n_bytes);
std::vector<mmi1_picture> vision_read_mmi1(const std::string & path);

// --- the tower --------------------------------------------------------------------------------------------------------

struct vision_options {
    int  n_threads     = 0;     // 0: std::thread::hardware_concurrency()
    bool ggml_rounding = true;  // round as llama.cpp's CPU backend (see the top of this file); false: plain FP32
    int  gpu_device    = -1;    // >= 0: run the tower on that GPU when the engine set a GPU encoder (below)
};

// One named activation, reported as mtmd's graph names it (cb(cur, name, il): "name-il" inside block il, "name"
// outside), in ggml order (ne[0] contiguous). The patch rows are in the merge order. Reported: inp_raw
// [W, H, 3, frames] (the normalised pixels), patch_bias and inp_pos_emb [n_embd, n_patches], per block ln1, Qcur,
// Kcur, Vcur, Qcur_rope, Kcur_rope [d_head, n_head, n_patches], kqv_out, attn_out, ffn_inp, ffn_inp_normed, ffn_out,
// layer_out [n_embd, n_patches]; then the merger's ffn_up_b [n_mm_hidden, n_rows] (after mm.0 and its bias),
// ffn_gelu, and embeddings [n_out, n_rows] (the final rows). post_ln, when present, is reported as "norm_b-<n_layer>"
// (its last operation's name in mtmd's graph).
struct vision_tensor {
    const char *  name  = nullptr;
    const float * data  = nullptr;
    int64_t       ne[4] = {1, 1, 1, 1};
};
using vision_dump_fn = std::function<void(const vision_tensor &)>;

// The input of a GELU, just before it is read (with ggml_rounding: rounded to F16 for ggml's table): name as the
// GELU's output in the dumps ("ffn_gelu-<il>" in block il, "ffn_gelu" in the merger), n_rows rows of n values in the
// dumps' row order. For the oracle comparisons only (tests/qwen4moe/test_vision.cpp): an input that lies within float
// noise of an F16 rounding boundary may round the other way in llama.cpp, and the comparison's forced mode takes
// libmtmd's inputs there, as plan section 5 forces the QSA selection at near-ties.
struct vision_gelu_input {
    const char * name   = nullptr;
    float *      data   = nullptr;  // may be changed by the hook
    int64_t      n      = 0;        // values per row
    int64_t      n_rows = 0;
};
using vision_gelu_fn = std::function<void(const vision_gelu_input &)>;

// A picture's encode can be stopped from the outside (a STOP / PAUSE for the request, QUIT): fn() true ends it with
// vision_stopped at the next layer boundary - the tower reads a large picture for tens of seconds on the CPU.
using vision_stop_fn = std::function<bool()>;
struct vision_stopped : std::runtime_error {
    vision_stopped() : std::runtime_error("the picture read was stopped") {}
};

struct vision_output {
    int32_t width  = 0;  // the pixels encoded
    int32_t height = 0;
    int32_t nx     = 0;  // rows across and down: (width / patch) / 2, (height / patch) / 2
    int32_t ny     = 0;
    int32_t n_embd = 0;  // row width: the merger's output (the text model's n_embd)
    int32_t p0     = 0;  // the text position the picture was placed at
    int32_t n_pos  = 0;  // the text after the picture continues at p0 + n_pos (max(nx, ny))

    std::vector<float>   embd;  // nx * ny rows of n_embd floats
    std::vector<int32_t> pos;   // nx * ny rows of (t, y, x, z)

    int64_t n_rows() const { return (int64_t) nx * ny; }
};

// A GPU encode of what the tower computes on the CPU: the engine's main sets an encoder when the build carries one
// (q4_main.cpp, as maya-nemochonk does), and run() hands the request to it when gpu_device says so. The encoder fills
// `out` exactly as the CPU path does - the same rows, the same positions - or returns false and the CPU path runs
// instead (a tower it cannot take: quantised weights, no memory). The pictures arrive prepared (sides multiples of
// factor()); `frames` holds n_frames of them (1 a still, 2 a video pair, frame 0 through the first temporal kernel).
struct vision_gpu_request {
    const mmproj &   mp;
    const rgb_image *frames;
    int              n_frames;
    int32_t          p0;
    int              gpu_device;
};
using vision_gpu_encode_fn = bool (*)(const vision_gpu_request &, vision_output &, std::string &);
// The GPU backend's encoder (gpu/q4_vision.cu); declared here, defined only where a GPU build exists.
bool vision_encode_gpu(const vision_gpu_request & rq, vision_output & out, std::string & err);
void vision_set_gpu_encoder(vision_gpu_encode_fn fn);

// The GPU tower's room. By default the encoder cudaMallocs the room it encodes into; the engine's main can instead
// set a provider so the tower borrows the room from the backend, which lends it the VRAM the expert tiers had
// staged experts in (a card whose VRAM the experts hold entirely can then still run the GPU tower). acquire returns
// `need` bytes on `dev`, or nullptr when the backend has no room to lend; release returns them after the encode.
// Both null (the default): the encoder allocates and frees its own room.
struct vision_room_provider {
    std::function<uint8_t *(int dev, size_t need)>        acquire;
    std::function<void(int dev, uint8_t * room, size_t need)> release;
};
void vision_set_vision_room(vision_room_provider provider);
// The room provider the engine's main set (q4_main.cpp); the GPU encoder reads it. Empty when no provider was set.
extern vision_room_provider g_vision_room;

class vision_tower {
public:
    // The mmproj must outlive the tower. Throws q4::error when the options cannot be used.
    explicit vision_tower(const mmproj & mp, const vision_options & opt = {});
    ~vision_tower();

    vision_tower(const vision_tower &) = delete;
    vision_tower & operator=(const vision_tower &) = delete;

    const mmproj & proj() const;
    int            n_threads() const;
    int32_t        factor() const;      // patch x merge: the sides of an encoded picture are multiples of this
    int32_t        min_pixels() const;  // the pixel budget a still picture is sized into
    int32_t        max_pixels() const;

    // The size a decoded picture of width x height is resized to (vision_smart_resize with this file's budget).
    image_size target_size(int32_t width, int32_t height) const;
    // A decoded picture resized to target_size with the bicubic resampler (a copy when it is already that size).
    rgb_image prepare(const rgb_image & picture) const;
    // The rows a picture of this (prepared) size gives; 0 when the size is not a multiple of the factor.
    int64_t n_rows(int32_t width, int32_t height) const;
    // The most rows one encode takes: 4 times the pixel budget's maximum, at least 16384 (a picture or frame pair
    // beyond it is refused rather than allocated).
    int64_t max_rows() const;

    // Encodes one still picture whose sides are multiples of factor() (from MMI1, or from prepare()) placed at text
    // position p0. Throws q4::error for a picture of the wrong size or with too few bytes; vision_stopped when
    // `cancel` says so (between blocks).
    vision_output encode(const rgb_image & picture, int32_t p0 = 0, const vision_stop_fn * cancel = nullptr);
    // Encodes two video frames of the same size merged in time (Qwen-VL's temporal merge: the first frame through the
    // first temporal kernel, the second through the second). A clip's frames are taken in pairs; a last odd frame is
    // encoded alone with encode(), as mtmd does.
    vision_output encode_frames(const rgb_image & frame0, const rgb_image & frame1, int32_t p0 = 0,
                                const vision_stop_fn * cancel = nullptr);

    // While set, every named activation of the next encodes is reported (see vision_tensor). nullptr stops it.
    void set_dump(vision_dump_fn fn);
    // While set, every GELU input of the next encodes is shown to fn, which may change it (see vision_gelu_input).
    // nullptr stops it. The dumps report each input (ffn_up_b) before fn sees it.
    void set_gelu_hook(vision_gelu_fn fn);

private:
    struct impl;
    std::unique_ptr<impl> p_;
};

}  // namespace q4
