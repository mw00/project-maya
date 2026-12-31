// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// Live GPU mmproj vision encoder wired over q4_dev_ops + VisionLender and #2215
// reused-KV vision prefix skip helpers.

#include "src/vision/vision_live.h"

#include "gpu/q4a_mm.h"
#include "gpu/q4a_norm.h"
#include "q4_quant.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace maya::vision {

namespace {

constexpr size_t kAlign = 256u;

size_t align_up(size_t n, size_t a = kAlign) noexcept {
    return (n + a - 1u) & ~(a - 1u);
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char *ctx) {
    if (a != 0u && b > UINT64_MAX / a) {
        throw std::overflow_error(std::string("GpuVisionEncoder: integer overflow in ") + ctx);
    }
    return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b, const char *ctx) {
    if (b > UINT64_MAX - a) {
        throw std::overflow_error(std::string("GpuVisionEncoder: integer overflow in ") + ctx);
    }
    return a + b;
}

uint64_t checked_align_up_u64(uint64_t n, uint64_t a = kAlign) {
    const uint64_t rem = a - 1u;
    if (n > UINT64_MAX - rem) {
        throw std::overflow_error("GpuVisionEncoder: alignment overflow");
    }
    return (n + rem) & ~rem;
}

void layer_norm_cpu(const float * x, float * y, int64_t rows, int64_t n, float eps,
                    const float * w, const float * b) {
    for (int64_t r = 0; r < rows; ++r) {
        const float * xr = x + r * n;
        float *       yr = y + r * n;
        double sum = 0.0;
        for (int64_t i = 0; i < n; ++i) sum += static_cast<double>(xr[i]);
        const float mean = static_cast<float>(sum / static_cast<double>(n));
        double sq = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const float d = xr[i] - mean;
            yr[i] = d;
            sq += static_cast<double>(d * d);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(sq / static_cast<double>(n)) + eps);
        for (int64_t i = 0; i < n; ++i) {
            float v = yr[i] * scale;
            if (w) v *= w[i];
            if (b) v += b[i];
            yr[i] = v;
        }
    }
}

void add_bias_cpu(float * y, int64_t rows, int64_t n, const std::vector<float> & b) {
    if (b.empty()) return;
    for (int64_t r = 0; r < rows; ++r) {
        float * yr = y + r * n;
        for (int64_t i = 0; i < n; ++i) yr[i] += b[static_cast<size_t>(i)];
    }
}

void mul_scale_cpu(float * y, int64_t rows, int64_t n, const std::vector<float> & s) {
    if (s.empty()) return;
    for (int64_t r = 0; r < rows; ++r) {
        float * yr = y + r * n;
        for (int64_t i = 0; i < n; ++i) yr[i] *= s[static_cast<size_t>(i)];
    }
}

float gelu_tanh_f32(float x) {
    constexpr float kA = 0.044715f;
    constexpr float kC = 0.79788456080286535587989211986876f;
    return 0.5f * x * (1.0f + static_cast<float>(std::tanh(static_cast<double>(kC * x * std::fma(kA * x, x, 1.0f)))));
}

float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

void softmax_row_cpu(float * p, int64_t n, float scale) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n; ++i) {
        p[i] *= scale;
        if (p[i] > mx) mx = p[i];
    }
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float e = std::exp(p[i] - mx);
        p[i] = e;
        sum += static_cast<double>(e);
    }
    const float inv = static_cast<float>(1.0 / sum);
    for (int64_t i = 0; i < n; ++i) p[i] *= inv;
}

std::vector<float> decode_tensor_f32(const q4::gguf_tensor * t) {
    std::vector<float> out;
    if (!t) return out;
    out.resize(static_cast<size_t>(t->nelements()));
    const uint64_t rb = q4::row_bytes(t->type, t->ne[0]);
    for (int64_t r = 0; r < t->nrows(); ++r) {
        q4::dequantize_row(t->type, t->data + static_cast<uint64_t>(r) * rb,
                           out.data() + static_cast<size_t>(r * t->ne[0]), t->ne[0]);
    }
    return out;
}

uint64_t max_tensor_bytes(const q4::mmproj & mp) {
    const auto & w = mp.w();
    uint64_t mx = 0;
    auto consider = [&](const q4::gguf_tensor * t) {
        if (t && t->nbytes > mx) mx = t->nbytes;
    };
    consider(w.patch_w0);
    consider(w.patch_w1);
    consider(w.patch_merger_w);
    consider(w.mm0_w);
    consider(w.mm2_w);
    for (const auto & L : w.layers) {
        consider(L.qkv_w);
        consider(L.q_w);
        consider(L.k_w);
        consider(L.v_w);
        consider(L.o_w);
        consider(L.gate_w);
        consider(L.up_w);
        consider(L.down_w);
    }
    return mx;
}

}  // namespace

uint64_t hash_rgb_image(const q4::rgb_image & img) noexcept {
    uint64_t h = 1469598103934665603ull;
    const auto eat = [&h](const void * p, size_t n) {
        const auto * b = static_cast<const unsigned char *>(p);
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ static_cast<uint64_t>(b[i])) * 1099511628211ull;
        }
    };
    const int32_t wh[2] = {img.width, img.height};
    eat(wh, sizeof wh);
    if (!img.rgb.empty()) {
        eat(img.rgb.data(), img.rgb.size());
    }
    return h;
}

int64_t vision_prefix_mismatch_pos(const std::vector<VisionImageSpan> & prev,
                                   const std::vector<VisionImageSpan> & cur) noexcept {
    const size_t n = std::min(prev.size(), cur.size());
    for (size_t i = 0; i < n; ++i) {
        if (prev[i] != cur[i]) {
            return std::min(prev[i].start, cur[i].start);
        }
    }
    if (prev.size() < cur.size()) {
        return cur[n].start;
    }
    if (prev.size() > cur.size()) {
        return prev[n].start;
    }
    return INT64_MAX;
}

uint64_t hash_vision_spans_in_range(const std::vector<VisionImageSpan> & spans,
                                    int64_t range_begin, int64_t range_end) noexcept {
    uint64_t h = 0u;
    bool any = false;
    for (const auto & sp : spans) {
        const int64_t sp_end = sp.start + sp.length;
        if (sp_end <= range_begin || sp.start >= range_end) continue;
        if (!any) {
            h = 1469598103934665603ull;
            any = true;
        }
        auto mix = [&h](uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h *= 1099511628211ull;
        };
        mix(static_cast<uint64_t>(sp.start));
        mix(static_cast<uint64_t>(sp.length));
        mix(static_cast<uint64_t>(static_cast<uint32_t>(sp.p0)));
        mix(sp.content_hash);
    }
    return h;
}

std::vector<uint32_t> build_multimodal_prefix_keys(const uint32_t * tokens, uint32_t count,
                                                   const std::vector<VisionImageSpan> & spans) {
    std::vector<uint32_t> keys(count, 0u);
    if (tokens && count > 0u) {
        std::memcpy(keys.data(), tokens, static_cast<size_t>(count) * sizeof(uint32_t));
    }
    for (const auto & sp : spans) {
        if (sp.start < 0 || sp.length <= 0) continue;
        const uint64_t beg = static_cast<uint64_t>(sp.start);
        const uint64_t end = std::min<uint64_t>(count, beg + static_cast<uint64_t>(sp.length));
        for (uint64_t i = beg; i < end; ++i) {
            uint64_t mix = sp.content_hash ^ ((i - beg) * 0x9e3779b97f4a7c15ull) ^
                           (static_cast<uint64_t>(static_cast<uint32_t>(sp.p0)) << 32u);
            mix ^= mix >> 30u;
            mix *= 0xbf58476d1ce4e5b9ull;
            mix ^= mix >> 27u;
            keys[static_cast<size_t>(i)] = 0x80000000u | (static_cast<uint32_t>(mix) & 0x7fffffffu);
        }
    }
    return keys;
}

// ---------------------------------------------------------------------------
// ScopedVisionBorrow
// ---------------------------------------------------------------------------

ScopedVisionBorrow::ScopedVisionBorrow(VisionLender & lender, q4_dev_ops & ops, int dev,
                                       const q4_launch & launch, uint64_t bytes)
    : lender_(lender), ops_(ops), dev_(dev), launch_(launch) {
    const uint64_t want = static_cast<uint64_t>(align_up(static_cast<size_t>(std::max<uint64_t>(bytes, kAlign))));
    granted_ = lender_.lend(want);
    if (granted_ < want) {
        if (granted_ > 0) {
            lender_.reclaim(granted_);
            granted_ = 0;
        }
        throw q4::error("VisionLender: insufficient available VRAM budget (requested " +
                        std::to_string(want) + " bytes, available " + std::to_string(lender_.available()) + ")");
    }
    try {
        base_ = static_cast<uint8_t *>(ops_.alloc(dev_, static_cast<size_t>(granted_), q4_mem::device));
        if (!base_) {
            throw q4::error("VisionLender: device alloc returned null");
        }
        lender_.record_device_alloc(granted_);
        lender_.record_borrow_scope();
    } catch (...) {
        bool released_ok = true;
        if (base_) {
            void *p = base_;
            base_   = nullptr;  // never double-free or reuse on uncertain release (P0-7/P1-2)
            released_ok = false;
            try {
                ops_.release(dev_, p, q4_mem::device);
                released_ok = true;
            } catch (...) {
            }
        }
        if (released_ok) {
            lender_.reclaim(granted_);
            granted_ = 0;
        }
        throw;
    }
}

ScopedVisionBorrow::~ScopedVisionBorrow() noexcept {
    bool released_ok = true;
    if (base_) {
        void *p = base_;
        base_   = nullptr;  // permanently block reuse or double-free on uncertain release (P0-7/P1-2)
        released_ok = false;
        try { ops_.sync(launch_); } catch (...) {}
        try {
            ops_.release(dev_, p, q4_mem::device);
            released_ok = true;
        } catch (...) {
            // Uncertain release: preserve conservative lender charge so budget cannot oversubscribe.
        }
        if (released_ok) {
            lender_.record_device_release(granted_);
        }
    }
    if (released_ok && granted_ > 0) {
        lender_.reclaim(granted_);
        granted_ = 0;
    }
}

void * ScopedVisionBorrow::take(size_t bytes, size_t align) {
    const size_t a = std::max<size_t>(align, 16u);
    const size_t off = align_up(used_, a);
    const size_t sz  = std::max<size_t>(bytes, 16u);
    if (off + sz > static_cast<size_t>(granted_)) {
        throw q4::error("ScopedVisionBorrow: scratch slab overflow (" + std::to_string(off + sz) +
                        " > " + std::to_string(granted_) + ")");
    }
    used_ = off + sz;
    return base_ + off;
}

// ---------------------------------------------------------------------------
// GpuVisionEncoder
// ---------------------------------------------------------------------------

GpuVisionEncoder::GpuVisionEncoder(const q4::mmproj & mp, q4_dev_ops & ops, int dev, VisionLender & lender,
                                   std::function<uint64_t()> reserved_bytes_fn)
    : mp_(mp), ops_(ops), dev_(dev), lender_(lender), reserved_bytes_fn_(std::move(reserved_bytes_fn)) {}

uint64_t GpuVisionEncoder::estimate_borrow_bytes(int32_t width, int32_t height) const {
    const auto & hp = mp_.hp();
    const int64_t ps = hp.patch_size;
    if (width <= 0 || height <= 0 || ps <= 0 || (width % ps) != 0 || (height % ps) != 0) {
        throw std::invalid_argument("GpuVisionEncoder::estimate_borrow_bytes: invalid image dimensions");
    }
    const uint64_t E  = static_cast<uint64_t>(std::max<int64_t>(0, hp.n_embd));
    const uint64_t F  = static_cast<uint64_t>(std::max<int64_t>(0, hp.n_ff));
    const uint64_t psu = static_cast<uint64_t>(ps);
    const uint64_t K  = checked_mul_u64(3u, checked_mul_u64(psu, psu, "patch_size^2"), "3*patch_size^2");
    const uint64_t gx = static_cast<uint64_t>(width) / psu;
    const uint64_t gy = static_cast<uint64_t>(height) / psu;
    const uint64_t N  = checked_mul_u64(gx, gy, "N=gx*gy");
    const uint64_t R  = checked_mul_u64(gx / 2u, gy / 2u, "R=(gx/2)*(gy/2)");
    const uint64_t Hm = static_cast<uint64_t>(std::max<int64_t>(0, hp.n_mm_hidden));
    const uint64_t O  = static_cast<uint64_t>(std::max<int64_t>(0, hp.n_out));
    const uint64_t D  = static_cast<uint64_t>(std::max<int64_t>(0, hp.d_head));

    uint64_t total = 0u;
    auto add = [&](uint64_t b) {
        total = checked_add_u64(total, checked_align_up_u64(b), "slab_total");
    };
    auto f32_bytes = [&](uint64_t elems, const char *ctx) -> uint64_t {
        return checked_mul_u64(elems, sizeof(float), ctx);
    };

    // Persistent activations across layers: cur, ln, tmp
    const uint64_t ne_bytes = f32_bytes(checked_mul_u64(N, E, "N*E"), "N*E*f32");
    add(ne_bytes);
    add(ne_bytes);
    add(ne_bytes);
    // Largest staged weight matrix + 1D norm weight
    add(max_tensor_bytes(mp_));
    add(f32_bytes(E, "E*f32"));
    // Per-stage reusable scratch: max of (patch im2col, QKV + rope + attn, FFN gate+up, merger)
    const uint64_t patch_scratch =
        checked_align_up_u64(f32_bytes(checked_mul_u64(N, K, "N*K"), "N*K*f32"));
    const uint64_t nd_aligned =
        checked_align_up_u64(f32_bytes(checked_mul_u64(N, D, "N*D"), "N*D*f32"));
    const uint64_t nn_aligned =
        checked_align_up_u64(f32_bytes(checked_mul_u64(N, N, "N*N"), "N*N*f32"));
    const uint64_t n3e_aligned =
        checked_align_up_u64(f32_bytes(checked_mul_u64(checked_mul_u64(N, 3u, "N*3"), E, "N*3*E"), "N*3*E*f32"));
    uint64_t attn_scratch = checked_add_u64(n3e_aligned, nn_aligned, "attn_scratch");
    attn_scratch = checked_add_u64(attn_scratch, checked_mul_u64(4u, nd_aligned, "4*N*D"), "attn_scratch_nd");

    const uint64_t ffn_one =
        checked_align_up_u64(f32_bytes(checked_mul_u64(N, F, "N*F"), "N*F*f32"));
    const uint64_t ffn_scratch = checked_mul_u64(ffn_one, hp.use_swiglu_ffn ? 2u : 1u, "ffn_scratch");

    const uint64_t e4 = checked_mul_u64(4u, E, "4*E");
    const uint64_t merge_a =
        checked_align_up_u64(f32_bytes(checked_mul_u64(R, std::max(e4, Hm), "R*max(4E,Hm)"), "merge_a"));
    const uint64_t merge_b =
        checked_align_up_u64(f32_bytes(checked_mul_u64(R, std::max(Hm, O), "R*max(Hm,O)"), "merge_b"));
    const uint64_t merge_scratch = checked_add_u64(merge_a, merge_b, "merge_scratch");

    add(std::max({patch_scratch, attn_scratch, ffn_scratch, merge_scratch}));
    // Headroom for alignment padding
    add(4096u);
    return total;
}

bool GpuVisionEncoder::has_vram_headroom(uint64_t slab_bytes, uint64_t * live_free_out) const {
    const uint64_t aligned = static_cast<uint64_t>(align_up(static_cast<size_t>(std::max<uint64_t>(slab_bytes, kAlign))));
    if (aligned > lender_.available()) {
        if (live_free_out) *live_free_out = 0u;
        return false;
    }
    try {
        const q4_dev_info di = ops_.info(dev_);
        if (live_free_out) *live_free_out = di.mem_free;
        // Never skip the live comparison when mem_free == 0: a zero-free reading must fall back to CPU.
        if (di.mem_free == 0u) {
            return false;
        }
        uint64_t reserved = lender_.config().engine_reserve_bytes;
        if (reserved_bytes_fn_) {
            reserved = std::max(reserved, reserved_bytes_fn_());
        }
        if (reserved == 0u && di.mem_total > 0u) {
            reserved = std::min<uint64_t>(128ull << 20, di.mem_total / 16u);
        }
        if (di.mem_free < reserved || (di.mem_free - reserved) < aligned) {
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

bool GpuVisionEncoder::encode_image(const q4::rgb_image & picture, int32_t p0, q4::vision_output & out,
                                    std::string * error, const std::atomic<bool> * cancel) {
    last_encode_used_gpu_ = false;
    last_encode_path_     = "none";
    const auto & hp = mp_.hp();
    const int32_t f = static_cast<int32_t>(hp.factor());
    if (f <= 0 || picture.width <= 0 || picture.height <= 0 || picture.width % f != 0 || picture.height % f != 0) {
        if (error) *error = "GpuVisionEncoder: image dimensions must be positive multiples of patch * merge";
        return false;
    }
    uint64_t expect_rgb_u64 = 0u;
    try {
        expect_rgb_u64 = checked_mul_u64(
            checked_mul_u64(static_cast<uint64_t>(picture.width), static_cast<uint64_t>(picture.height), "width*height"),
            3u, "width*height*3");
    } catch (const std::exception & ex) {
        if (error) *error = ex.what();
        return false;
    }
    if (static_cast<uint64_t>(picture.rgb.size()) != expect_rgb_u64) {
        if (error) *error = "GpuVisionEncoder: RGB buffer size mismatch";
        return false;
    }
    if (cancel && cancel->load()) {
        if (error) *error = "cancelled";
        return false;
    }

    auto fallback_to_cpu = [&]() -> bool {
        if (cancel && cancel->load()) {
            if (error) *error = "cancelled";
            return false;
        }
        q4::vision_options vo{};
        q4::vision_tower   tw(mp_, vo);
        out = tw.encode(picture, p0);
        ++encode_calls_;
        ++cpu_fallbacks_;
        last_encode_used_gpu_ = false;
        last_encode_path_     = "cpu";
        if (error) error->clear();
        return true;
    };

    uint64_t slab_bytes = 0u;
    try {
        slab_bytes = estimate_borrow_bytes(picture.width, picture.height);
    } catch (const std::exception & ex) {
        if (error) *error = ex.what();
        return false;
    }
    if (!has_vram_headroom(slab_bytes)) {
        return fallback_to_cpu();
    }

    try {
        const bool ok = encode_image_gpu(picture, p0, slab_bytes, out, error, cancel);
        if (ok) {
            ++gpu_encodes_;
            last_encode_used_gpu_ = true;
            last_encode_path_     = "gpu";
        }
        return ok;
    } catch (const std::exception &) {
        if (cancel && cancel->load()) {
            if (error) *error = "cancelled";
            return false;
        }
        return fallback_to_cpu();
    }
}

bool GpuVisionEncoder::encode_image_gpu(const q4::rgb_image & picture, int32_t p0, uint64_t slab_bytes,
                                        q4::vision_output & out, std::string * error,
                                        const std::atomic<bool> * cancel) {
    const auto & hp = mp_.hp();
    const auto & w  = mp_.w();
    const int32_t W  = picture.width;
    const int32_t H  = picture.height;
    const int64_t ps = hp.patch_size;
    const int64_t E  = hp.n_embd;
    const int64_t F  = hp.n_ff;
    const int64_t K  = 3 * ps * ps;
    const int32_t gx = W / static_cast<int32_t>(ps);
    const int32_t gy = H / static_cast<int32_t>(ps);
    const int32_t nx = gx / 2;
    const int32_t ny = gy / 2;
    const int64_t N  = static_cast<int64_t>(gx) * gy;
    const int64_t NB = static_cast<int64_t>(nx) * ny;
    const int64_t NH = hp.n_head;
    const int64_t D  = hp.d_head;
    const bool    is_hy4     = hp.is_hy4_flash();
    const bool    is_qwen3vl = hp.is_qwen3vl();
    const bool    is_pixtral = hp.is_pixtral();
    const int64_t R = is_hy4 ? static_cast<int64_t>(nx + 1) * ny : NB;

    q4_launch launch{};
    launch.dev   = dev_;
    launch.queue = q4_queue_compute;

    ScopedVisionBorrow borrow(lender_, ops_, dev_, launch, slab_bytes);
    ++vram_borrows_;
    if (borrow.granted_bytes() > peak_vram_bytes_) {
        peak_vram_bytes_ = borrow.granted_bytes();
    }

    // Persistent allocations inside the single borrowed VRAM slab
    float *   d_cur = static_cast<float *>(borrow.take(static_cast<size_t>(N * E) * sizeof(float)));
    float *   d_ln  = static_cast<float *>(borrow.take(static_cast<size_t>(N * E) * sizeof(float)));
    float *   d_tmp = static_cast<float *>(borrow.take(static_cast<size_t>(N * E) * sizeof(float)));
    uint8_t * d_w   = static_cast<uint8_t *>(borrow.take(static_cast<size_t>(max_tensor_bytes(mp_))));
    float *   d_nw  = static_cast<float *>(borrow.take(static_cast<size_t>(E) * sizeof(float)));
    const size_t scratch_mark = borrow.mark();

    auto gpu_mm = [&](const q4::gguf_tensor * wt, int64_t n_in, int64_t n_out,
                      const float * d_x, int32_t T, float * d_y) {
        ops_.copy(launch, d_w, wt->data, wt->nbytes);
        q4a_mm a{};
        a.w.data      = d_w;
        a.w.row_bytes = q4::row_bytes(wt->type, n_in);
        a.w.type      = wt->type;
        a.w.n_in      = static_cast<int32_t>(n_in);
        a.w.n_out     = static_cast<int32_t>(n_out);
        a.x           = d_x;
        a.ldx         = static_cast<int32_t>(n_in);
        a.y           = d_y;
        a.ldy         = static_cast<int32_t>(n_out);
        a.T           = T;
        ops_.mm(launch, a);
    };

    auto gpu_mm_f32 = [&](const float * d_wf, int64_t n_in, int64_t n_out,
                          const float * d_x, int32_t T, float * d_y) {
        q4a_mm a{};
        a.w.data      = reinterpret_cast<const uint8_t *>(d_wf);
        a.w.row_bytes = static_cast<uint64_t>(n_in) * sizeof(float);
        a.w.type      = q4::T_F32;
        a.w.n_in      = static_cast<int32_t>(n_in);
        a.w.n_out     = static_cast<int32_t>(n_out);
        a.x           = d_x;
        a.ldx         = static_cast<int32_t>(n_in);
        a.y           = d_y;
        a.ldy         = static_cast<int32_t>(n_out);
        a.T           = T;
        ops_.mm(launch, a);
    };

    auto gpu_add_inplace = [&](float * d_dst, const float * d_src, int32_t rows, int32_t cols) {
        q4a_elem e{};
        e.op   = q4_elem_add;
        e.a    = d_dst;
        e.lda  = cols;
        e.b    = d_src;
        e.ldb  = cols;
        e.y    = d_dst;
        e.ldy  = cols;
        e.rows = rows;
        e.n    = cols;
        ops_.elem(launch, e);
    };

    auto gpu_rms_norm = [&](const float * d_x, float * d_y, int32_t rows, const q4::gguf_tensor * nw_t) {
        const float * nw_dev = nullptr;
        if (nw_t) {
            const auto nw_h = decode_tensor_f32(nw_t);
            ops_.copy(launch, d_nw, nw_h.data(), static_cast<size_t>(E) * sizeof(float));
            nw_dev = d_nw;
        }
        q4a_norm nm{};
        nm.x    = d_x;
        nm.ldx  = static_cast<int32_t>(E);
        nm.y    = d_y;
        nm.ldy  = static_cast<int32_t>(E);
        nm.rows = rows;
        nm.n    = static_cast<int32_t>(E);
        nm.eps  = hp.eps;
        nm.w    = nw_dev;
        ops_.norm(launch, nm);
    };

    // Host scratch buffers (never resident in GPU VRAM)
    std::vector<float> h_cur(static_cast<size_t>(N * E));
    std::vector<float> h_ln(static_cast<size_t>(N * E));
    std::vector<float> h_tmp(static_cast<size_t>(N * E));

    // --- 1. Patch normalization & im2col -> GPU patch embedding ---
    {
        borrow.rewind(scratch_mark);
        float * d_cols = static_cast<float *>(borrow.take(static_cast<size_t>(N * K) * sizeof(float)));
        std::vector<float> h_cols(static_cast<size_t>(N * K));
        const int64_t WH = static_cast<int64_t>(W) * H;
        if (is_hy4) {
            for (int32_t py = 0; py < gy; ++py) {
                for (int32_t pxx = 0; pxx < gx; ++pxx) {
                    float * dst = h_cols.data() + (static_cast<int64_t>(py) * gx + pxx) * K;
                    for (int64_t c = 0; c < 3; ++c) {
                        const float mean = hp.image_mean[c];
                        const float stdv = hp.image_std[c];
                        for (int64_t y = 0; y < ps; ++y) {
                            for (int64_t x = 0; x < ps; ++x) {
                                const size_t idx = (static_cast<size_t>(py * ps + y) * static_cast<size_t>(W) +
                                                    static_cast<size_t>(pxx * ps + x)) * 3u + static_cast<size_t>(c);
                                const float v = static_cast<float>(picture.rgb[idx]) * (1.0f / 255.0f);
                                dst[(c * ps + y) * ps + x] = (v - mean) / stdv;
                            }
                        }
                    }
                }
            }
        } else {
            const bool round_pix = is_qwen3vl && w.patch_w0->type != q4::T_BF16;
            std::vector<float> pix(static_cast<size_t>(WH * 3));
            for (int64_t i = 0; i < WH; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const float v = static_cast<float>(picture.rgb[static_cast<size_t>(3 * i + c)]) / 255.0f;
                    pix[static_cast<size_t>(c * WH + i)] = (v - hp.image_mean[c]) / hp.image_std[c];
                }
            }
            for (int32_t py = 0; py < gy; ++py) {
                for (int32_t px = 0; px < gx; ++px) {
                    float * row = h_cols.data() + q4::vision_patch_index(px, py, gx) * K;
                    for (int64_t c = 0; c < 3; ++c) {
                        for (int64_t kh = 0; kh < ps; ++kh) {
                            const float * src = pix.data() + c * WH + (py * ps + kh) * W + px * ps;
                            float *       dst = row + (c * ps + kh) * ps;
                            for (int64_t kw = 0; kw < ps; ++kw) {
                                dst[kw] = round_pix ? q4::fp16_to_fp32(q4::fp32_to_fp16(src[kw])) : src[kw];
                            }
                        }
                    }
                }
            }
        }
        ops_.copy(launch, d_cols, h_cols.data(), h_cols.size() * sizeof(float));
        gpu_mm(w.patch_w0, K, E, d_cols, static_cast<int32_t>(N), d_cur);
        if (w.patch_w1) {
            gpu_mm(w.patch_w1, K, E, d_cols, static_cast<int32_t>(N), d_tmp);
            gpu_add_inplace(d_cur, d_tmp, static_cast<int32_t>(N), static_cast<int32_t>(E));
        }
        ops_.copy(launch, h_cur.data(), d_cur, h_cur.size() * sizeof(float));
        ops_.sync(launch);
        if (w.patch_b) {
            add_bias_cpu(h_cur.data(), N, E, decode_tensor_f32(w.patch_b));
        }
        ops_.copy(launch, d_cur, h_cur.data(), h_cur.size() * sizeof(float));
    }

    // --- 2. Position embeddings (GPU elem add) ---
    if (w.pos_embd && hp.n_pos_side > 0) {
        const auto pos_src = decode_tensor_f32(w.pos_embd);
        const int32_t grid = static_cast<int32_t>(hp.n_pos_side);
        std::vector<float> pe(static_cast<size_t>(N * E));
        if (is_hy4) {
            const float sx = (static_cast<float>(gx) + 0.1f) / static_cast<float>(grid);
            const float sy = (static_cast<float>(gy) + 0.1f) / static_cast<float>(grid);
            for (int32_t y = 0; y < gy; ++y) {
                const float fy = (static_cast<float>(y) + 0.5f) / sy - 0.5f;
                int32_t y0 = static_cast<int32_t>(std::floor(fy));
                const int32_t y1 = std::clamp(y0 + 1, 0, grid - 1);
                y0 = std::clamp(y0, 0, grid - 1);
                const float wy1 = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f), wy0 = 1.0f - wy1;
                for (int32_t x = 0; x < gx; ++x) {
                    const float fx = (static_cast<float>(x) + 0.5f) / sx - 0.5f;
                    int32_t x0 = static_cast<int32_t>(std::floor(fx));
                    const int32_t x1 = std::clamp(x0 + 1, 0, grid - 1);
                    x0 = std::clamp(x0, 0, grid - 1);
                    const float wx1 = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f), wx0 = 1.0f - wx1;
                    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
                    const float * s00 = pos_src.data() + (static_cast<int64_t>(y0) * grid + x0) * E;
                    const float * s01 = pos_src.data() + (static_cast<int64_t>(y0) * grid + x1) * E;
                    const float * s10 = pos_src.data() + (static_cast<int64_t>(y1) * grid + x0) * E;
                    const float * s11 = pos_src.data() + (static_cast<int64_t>(y1) * grid + x1) * E;
                    float * dst = pe.data() + (static_cast<int64_t>(y) * gx + x) * E;
                    for (int64_t e = 0; e < E; ++e) {
                        dst[e] = w00 * s00[e] + w01 * s01[e] + w10 * s10[e] + w11 * s11[e];
                    }
                }
            }
        } else {
            std::vector<float> grid_buf;
            const float * src = pos_src.data();
            if (gx != grid || gy != grid) {
                grid_buf.resize(static_cast<size_t>(N * E));
                q4::vision_resize_grid_bilinear(pos_src.data(), grid, grid, E, grid_buf.data(), gx, gy);
                src = grid_buf.data();
            }
            for (int32_t py = 0; py < gy; ++py) {
                for (int32_t px = 0; px < gx; ++px) {
                    const int64_t i = q4::vision_patch_index(px, py, gx);
                    std::memcpy(pe.data() + i * E, src + (static_cast<int64_t>(py) * gx + px) * E,
                                static_cast<size_t>(E) * sizeof(float));
                }
            }
        }
        ops_.copy(launch, d_tmp, pe.data(), pe.size() * sizeof(float));
        gpu_add_inplace(d_cur, d_tmp, static_cast<int32_t>(N), static_cast<int32_t>(E));
    }

    // --- 3. Optional pre-norm ---
    if (w.pre_ln_w || w.pre_ln_b) {
        if (hp.use_rms_norm) {
            gpu_rms_norm(d_cur, d_cur, static_cast<int32_t>(N), w.pre_ln_w);
        } else {
            ops_.copy(launch, h_cur.data(), d_cur, h_cur.size() * sizeof(float));
            ops_.sync(launch);
            const auto nw = decode_tensor_f32(w.pre_ln_w);
            const auto nb = decode_tensor_f32(w.pre_ln_b);
            layer_norm_cpu(h_cur.data(), h_cur.data(), N, E, hp.eps,
                           nw.empty() ? nullptr : nw.data(), nb.empty() ? nullptr : nb.data());
            ops_.copy(launch, d_cur, h_cur.data(), h_cur.size() * sizeof(float));
        }
    }

    // Precompute 2D Vision RoPE table on host (uploaded during attention if use_2d_rope)
    std::vector<float> h_rope;
    if (hp.use_2d_rope) {
        h_rope.resize(static_cast<size_t>(N * D));
        if (is_pixtral) {
            const int64_t half_d = D / 2;
            const int64_t n_h    = (half_d + 1) / 2;
            const int64_t n_w    = half_d / 2;
            std::vector<double> inv_freq(static_cast<size_t>(half_d));
            const double theta = (hp.rope_theta > 0.0f) ? static_cast<double>(hp.rope_theta) : 10000.0;
            for (int64_t j = 0; j < half_d; ++j) {
                inv_freq[static_cast<size_t>(j)] = 1.0 / std::pow(theta, static_cast<double>(2 * j) / static_cast<double>(D));
            }
            for (int32_t py = 0; py < gy; ++py) {
                for (int32_t px = 0; px < gx; ++px) {
                    const int64_t i = q4::vision_patch_index(px, py, gx);
                    float * dst = h_rope.data() + i * D;
                    for (int64_t j = 0; j < n_h; ++j) {
                        const double a = static_cast<double>(py) * inv_freq[static_cast<size_t>(2 * j)];
                        dst[2 * j + 0] = static_cast<float>(std::cos(a));
                        dst[2 * j + 1] = static_cast<float>(std::sin(a));
                    }
                    for (int64_t j = 0; j < n_w; ++j) {
                        const double a = static_cast<double>(px) * inv_freq[static_cast<size_t>(2 * j + 1)];
                        dst[2 * (n_h + j) + 0] = static_cast<float>(std::cos(a));
                        dst[2 * (n_h + j) + 1] = static_cast<float>(std::sin(a));
                    }
                }
            }
        } else {
            for (int32_t py = 0; py < gy; ++py) {
                for (int32_t px = 0; px < gx; ++px) {
                    const int64_t i = q4::vision_patch_index(px, py, gx);
                    q4::vision_rope_cache(py, px, static_cast<int32_t>(D), h_rope.data() + i * D);
                }
            }
        }
    }

    // --- 4. ViT layers on GPU ---
    std::vector<float> h_q(static_cast<size_t>(N * E));
    std::vector<float> h_k(static_cast<size_t>(N * E));
    std::vector<float> h_v(static_cast<size_t>(N * E));
    std::vector<float> h_qkv;
    std::vector<float> h_qh(static_cast<size_t>(N * D));
    std::vector<float> h_kh(static_cast<size_t>(N * D));
    std::vector<float> h_vh_t(static_cast<size_t>(D * N));
    std::vector<float> h_scores(static_cast<size_t>(N * N));
    std::vector<float> h_att_h(static_cast<size_t>(N * D));
    std::vector<float> h_att(static_cast<size_t>(N * E));
    std::vector<float> h_up(static_cast<size_t>(N * F));
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(D));

    auto apply_block_norm = [&](const float * d_in, float * d_out,
                                const q4::gguf_tensor * nw_t, const q4::gguf_tensor * nb_t) {
        if (hp.use_rms_norm) {
            gpu_rms_norm(d_in, d_out, static_cast<int32_t>(N), nw_t);
            return;
        }
        ops_.copy(launch, h_cur.data(), d_in, h_cur.size() * sizeof(float));
        ops_.sync(launch);
        const auto nw = decode_tensor_f32(nw_t);
        const auto nb = decode_tensor_f32(nb_t);
        layer_norm_cpu(h_cur.data(), h_ln.data(), N, E, hp.eps,
                       nw.empty() ? nullptr : nw.data(), nb.empty() ? nullptr : nb.data());
        ops_.copy(launch, d_out, h_ln.data(), h_ln.size() * sizeof(float));
    };

    for (size_t il = 0; il < w.layers.size(); ++il) {
        if (cancel && cancel->load()) {
            if (error) *error = "cancelled";
            return false;
        }
        const auto & L = w.layers[il];

        // 4a. LN1
        apply_block_norm(d_cur, d_ln, L.ln1_w, L.ln1_b);

        // 4b. QKV projections on GPU + Vision M-RoPE on GPU
        borrow.rewind(scratch_mark);
        float * d_qkv   = static_cast<float *>(borrow.take(static_cast<size_t>(N * 3 * E) * sizeof(float)));
        float * d_rope  = static_cast<float *>(borrow.take(static_cast<size_t>(N * D) * sizeof(float)));
        float * d_sc    = static_cast<float *>(borrow.take(static_cast<size_t>(N * N) * sizeof(float)));
        float * d_qh    = static_cast<float *>(borrow.take(static_cast<size_t>(N * D) * sizeof(float)));
        float * d_kh    = static_cast<float *>(borrow.take(static_cast<size_t>(N * D) * sizeof(float)));
        float * d_ah    = static_cast<float *>(borrow.take(static_cast<size_t>(N * D) * sizeof(float)));

        float * d_q = d_qkv;
        float * d_k = d_qkv + N * E;
        float * d_v = d_qkv + 2 * N * E;

        if (L.q_w != nullptr) {
            gpu_mm(L.q_w, E, E, d_ln, static_cast<int32_t>(N), d_q);
            gpu_mm(L.k_w, E, E, d_ln, static_cast<int32_t>(N), d_k);
            gpu_mm(L.v_w, E, E, d_ln, static_cast<int32_t>(N), d_v);
            if (L.q_b || L.k_b || L.v_b) {
                ops_.copy(launch, h_q.data(), d_q, h_q.size() * sizeof(float));
                ops_.copy(launch, h_k.data(), d_k, h_k.size() * sizeof(float));
                ops_.copy(launch, h_v.data(), d_v, h_v.size() * sizeof(float));
                ops_.sync(launch);
                add_bias_cpu(h_q.data(), N, E, decode_tensor_f32(L.q_b));
                add_bias_cpu(h_k.data(), N, E, decode_tensor_f32(L.k_b));
                add_bias_cpu(h_v.data(), N, E, decode_tensor_f32(L.v_b));
                ops_.copy(launch, d_q, h_q.data(), h_q.size() * sizeof(float));
                ops_.copy(launch, d_k, h_k.data(), h_k.size() * sizeof(float));
                ops_.copy(launch, d_v, h_v.data(), h_v.size() * sizeof(float));
            }
        } else {
            gpu_mm(L.qkv_w, E, 3 * E, d_ln, static_cast<int32_t>(N), d_qkv);
            h_qkv.resize(static_cast<size_t>(N * 3 * E));
            ops_.copy(launch, h_qkv.data(), d_qkv, h_qkv.size() * sizeof(float));
            ops_.sync(launch);
            add_bias_cpu(h_qkv.data(), N, 3 * E, decode_tensor_f32(L.qkv_b));
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(h_q.data() + t * E, h_qkv.data() + t * 3 * E + 0 * E, static_cast<size_t>(E) * sizeof(float));
                std::memcpy(h_k.data() + t * E, h_qkv.data() + t * 3 * E + 1 * E, static_cast<size_t>(E) * sizeof(float));
                std::memcpy(h_v.data() + t * E, h_qkv.data() + t * 3 * E + 2 * E, static_cast<size_t>(E) * sizeof(float));
            }
            ops_.copy(launch, d_q, h_q.data(), h_q.size() * sizeof(float));
            ops_.copy(launch, d_k, h_k.data(), h_k.size() * sizeof(float));
            ops_.copy(launch, d_v, h_v.data(), h_v.size() * sizeof(float));
        }

        if (hp.use_2d_rope && !is_pixtral) {
            ops_.copy(launch, d_rope, h_rope.data(), h_rope.size() * sizeof(float));
            q4a_rope rp{};
            rp.rows          = static_cast<int32_t>(N * NH);
            rp.n             = static_cast<int32_t>(D);
            rp.ldx           = static_cast<int32_t>(D);
            rp.ldy           = static_cast<int32_t>(D);
            rp.rope          = d_rope;
            rp.rope_ld       = static_cast<int32_t>(D);
            rp.rope_rows_per = static_cast<int32_t>(NH);
            rp.n_rot         = static_cast<int32_t>(D);
            rp.x = d_q; rp.y = d_q;
            ops_.rope(launch, rp);
            rp.x = d_k; rp.y = d_k;
            ops_.rope(launch, rp);
        }

        // 4c. Multi-head self-attention via GPU mm (Q_h * K_h^T and P * V_h)
        ops_.copy(launch, h_q.data(), d_q, h_q.size() * sizeof(float));
        ops_.copy(launch, h_k.data(), d_k, h_k.size() * sizeof(float));
        ops_.copy(launch, h_v.data(), d_v, h_v.size() * sizeof(float));
        ops_.sync(launch);

        if (hp.use_2d_rope && is_pixtral) {
            const int64_t half_d = D / 2;
            for (int64_t t = 0; t < N; ++t) {
                const float * c = h_rope.data() + t * D;
                for (int64_t h = 0; h < NH; ++h) {
                    float * qh = h_q.data() + t * E + h * D;
                    float * kh = h_k.data() + t * E + h * D;
                    for (int64_t ic = 0; ic < half_d; ++ic) {
                        const float cs = c[2 * ic + 0], sn = c[2 * ic + 1];
                        const float q0 = qh[2 * ic + 0], q1 = qh[2 * ic + 1];
                        qh[2 * ic + 0] = q0 * cs - q1 * sn;
                        qh[2 * ic + 1] = q0 * sn + q1 * cs;
                        const float k0 = kh[2 * ic + 0], k1 = kh[2 * ic + 1];
                        kh[2 * ic + 0] = k0 * cs - k1 * sn;
                        kh[2 * ic + 1] = k0 * sn + k1 * cs;
                    }
                }
            }
        }

        for (int64_t h = 0; h < NH; ++h) {
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(h_qh.data() + t * D, h_q.data() + t * E + h * D, static_cast<size_t>(D) * sizeof(float));
                std::memcpy(h_kh.data() + t * D, h_k.data() + t * E + h * D, static_cast<size_t>(D) * sizeof(float));
                for (int64_t d = 0; d < D; ++d) {
                    h_vh_t[static_cast<size_t>(d * N + t)] = h_v[static_cast<size_t>(t * E + h * D + d)];
                }
            }
            ops_.copy(launch, d_qh, h_qh.data(), h_qh.size() * sizeof(float));
            ops_.copy(launch, d_kh, h_kh.data(), h_kh.size() * sizeof(float));
            // d_sc [N, N] = d_qh [N, D] * d_kh^T [D, N]
            gpu_mm_f32(d_kh, D, N, d_qh, static_cast<int32_t>(N), d_sc);
            ops_.copy(launch, h_scores.data(), d_sc, h_scores.size() * sizeof(float));
            ops_.sync(launch);
            for (int64_t t = 0; t < N; ++t) {
                softmax_row_cpu(h_scores.data() + t * N, N, attn_scale);
            }
            ops_.copy(launch, d_sc, h_scores.data(), h_scores.size() * sizeof(float));
            ops_.copy(launch, d_kh, h_vh_t.data(), h_vh_t.size() * sizeof(float));
            // d_ah [N, D] = d_sc [N, N] * d_vh [N, D] (where d_kh holds vh^T [D, N])
            gpu_mm_f32(d_kh, N, D, d_sc, static_cast<int32_t>(N), d_ah);
            ops_.copy(launch, h_att_h.data(), d_ah, h_att_h.size() * sizeof(float));
            ops_.sync(launch);
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(h_att.data() + t * E + h * D, h_att_h.data() + t * D,
                            static_cast<size_t>(D) * sizeof(float));
            }
        }
        ops_.copy(launch, d_ln, h_att.data(), h_att.size() * sizeof(float));

        // 4d. Output projection + bias + optional LayerScale + residual on GPU
        gpu_mm(L.o_w, E, E, d_ln, static_cast<int32_t>(N), d_tmp);
        if (L.o_b || L.ls1_w) {
            ops_.copy(launch, h_tmp.data(), d_tmp, h_tmp.size() * sizeof(float));
            ops_.sync(launch);
            add_bias_cpu(h_tmp.data(), N, E, decode_tensor_f32(L.o_b));
            mul_scale_cpu(h_tmp.data(), N, E, decode_tensor_f32(L.ls1_w));
            ops_.copy(launch, d_tmp, h_tmp.data(), h_tmp.size() * sizeof(float));
        }
        gpu_add_inplace(d_cur, d_tmp, static_cast<int32_t>(N), static_cast<int32_t>(E));

        // 4e. LN2 + FFN on GPU
        apply_block_norm(d_cur, d_ln, L.ln2_w, L.ln2_b);

        borrow.rewind(scratch_mark);
        float * d_up = static_cast<float *>(borrow.take(static_cast<size_t>(N * F) * sizeof(float)));
        if (L.gate_w != nullptr) {
            float * d_gate = static_cast<float *>(borrow.take(static_cast<size_t>(N * F) * sizeof(float)));
            gpu_mm(L.gate_w, E, F, d_ln, static_cast<int32_t>(N), d_gate);
            gpu_mm(L.up_w, E, F, d_ln, static_cast<int32_t>(N), d_up);
            if (L.gate_b || L.up_b) {
                std::vector<float> h_gate(static_cast<size_t>(N * F));
                ops_.copy(launch, h_gate.data(), d_gate, h_gate.size() * sizeof(float));
                ops_.copy(launch, h_up.data(), d_up, h_up.size() * sizeof(float));
                ops_.sync(launch);
                add_bias_cpu(h_gate.data(), N, F, decode_tensor_f32(L.gate_b));
                add_bias_cpu(h_up.data(), N, F, decode_tensor_f32(L.up_b));
                ops_.copy(launch, d_gate, h_gate.data(), h_gate.size() * sizeof(float));
                ops_.copy(launch, d_up, h_up.data(), h_up.size() * sizeof(float));
            }
            q4a_elem sw{};
            sw.op   = q4_elem_swiglu;
            sw.a    = d_gate;
            sw.lda  = static_cast<int32_t>(F);
            sw.b    = d_up;
            sw.ldb  = static_cast<int32_t>(F);
            sw.y    = d_up;
            sw.ldy  = static_cast<int32_t>(F);
            sw.rows = static_cast<int32_t>(N);
            sw.n    = static_cast<int32_t>(F);
            ops_.elem(launch, sw);
        } else {
            gpu_mm(L.up_w, E, F, d_ln, static_cast<int32_t>(N), d_up);
            ops_.copy(launch, h_up.data(), d_up, h_up.size() * sizeof(float));
            ops_.sync(launch);
            add_bias_cpu(h_up.data(), N, F, decode_tensor_f32(L.up_b));
            for (float & v : h_up) {
                v = is_qwen3vl ? q4::vision_gelu_ggml(v) : gelu_tanh_f32(v);
            }
            ops_.copy(launch, d_up, h_up.data(), h_up.size() * sizeof(float));
        }
        gpu_mm(L.down_w, F, E, d_up, static_cast<int32_t>(N), d_tmp);
        if (L.down_b || L.ls2_w) {
            ops_.copy(launch, h_tmp.data(), d_tmp, h_tmp.size() * sizeof(float));
            ops_.sync(launch);
            add_bias_cpu(h_tmp.data(), N, E, decode_tensor_f32(L.down_b));
            mul_scale_cpu(h_tmp.data(), N, E, decode_tensor_f32(L.ls2_w));
            ops_.copy(launch, d_tmp, h_tmp.data(), h_tmp.size() * sizeof(float));
        }
        gpu_add_inplace(d_cur, d_tmp, static_cast<int32_t>(N), static_cast<int32_t>(E));
    }

    if (cancel && cancel->load()) {
        if (error) *error = "cancelled";
        return false;
    }

    // --- 5. Post-norm + 2x2 Spatial Merger + Projector on GPU ---
    if (w.mm_pre_norm_w) {
        gpu_rms_norm(d_cur, d_cur, static_cast<int32_t>(N), w.mm_pre_norm_w);
    } else if (w.post_ln_w || w.post_ln_b) {
        ops_.copy(launch, h_cur.data(), d_cur, h_cur.size() * sizeof(float));
        ops_.sync(launch);
        const auto nw = decode_tensor_f32(w.post_ln_w);
        const auto nb = decode_tensor_f32(w.post_ln_b);
        layer_norm_cpu(h_cur.data(), h_cur.data(), N, E, hp.eps,
                       nw.empty() ? nullptr : nw.data(), nb.empty() ? nullptr : nb.data());
        ops_.copy(launch, d_cur, h_cur.data(), h_cur.size() * sizeof(float));
    }

    const int64_t Hm = hp.n_mm_hidden;
    const int64_t O  = hp.n_out;

    borrow.rewind(scratch_mark);
    float * d_m0 = static_cast<float *>(borrow.take(static_cast<size_t>(NB * std::max<int64_t>(4 * E, Hm)) * sizeof(float)));
    float * d_m1 = static_cast<float *>(borrow.take(static_cast<size_t>(NB * std::max<int64_t>(Hm, O)) * sizeof(float)));

    const float * d_mm0_in = d_cur;
    int64_t mm0_n_in = 4 * E;
    if (is_hy4) {
        ops_.copy(launch, h_cur.data(), d_cur, h_cur.size() * sizeof(float));
        ops_.sync(launch);
        std::vector<float> h_merged(static_cast<size_t>(NB * 4 * E));
        for (int64_t b = 0; b < NB; ++b) {
            const int64_t by = b / nx, bx = b % nx;
            float * dst = h_merged.data() + b * 4 * E;
            for (int64_t i = 0; i < 4 * E; ++i) {
                const int64_t ic = i >> 2, ky = (i >> 1) & 1, kx = i & 1;
                dst[i] = h_cur[static_cast<size_t>(((2 * by + ky) * gx + (2 * bx + kx)) * E + ic)];
            }
        }
        ops_.copy(launch, d_m0, h_merged.data(), h_merged.size() * sizeof(float));
        d_mm0_in = d_m0;
    } else if (w.patch_merger_w) {
        if (is_pixtral) {
            // Channel-major 2x2 spatial unfold matching Mistral PatchMerger: [NB, 4, E] -> [NB, E, 4].
            ops_.copy(launch, h_cur.data(), d_cur, h_cur.size() * sizeof(float));
            ops_.sync(launch);
            std::vector<float> h_unfolded(static_cast<size_t>(NB * 4 * E));
            for (int64_t b = 0; b < NB; ++b) {
                const float * src = h_cur.data() + b * 4 * E;
                float *       dst = h_unfolded.data() + b * 4 * E;
                for (int64_t e = 0; e < E; ++e) {
                    dst[4 * e + 0] = src[0 * E + e];
                    dst[4 * e + 1] = src[1 * E + e];
                    dst[4 * e + 2] = src[2 * E + e];
                    dst[4 * e + 3] = src[3 * E + e];
                }
            }
            ops_.copy(launch, d_m0, h_unfolded.data(), h_unfolded.size() * sizeof(float));
            gpu_mm(w.patch_merger_w, 4 * E, E, d_m0, static_cast<int32_t>(NB), d_cur);
            d_mm0_in = d_cur;
        } else {
            gpu_mm(w.patch_merger_w, 4 * E, E, d_cur, static_cast<int32_t>(NB), d_m0);
            d_mm0_in = d_m0;
        }
        mm0_n_in = E;
    }

    gpu_mm(w.mm0_w, mm0_n_in, Hm, d_mm0_in, static_cast<int32_t>(NB), d_m1);
    std::vector<float> h_hid(static_cast<size_t>(NB * Hm));
    ops_.copy(launch, h_hid.data(), d_m1, h_hid.size() * sizeof(float));
    ops_.sync(launch);
    add_bias_cpu(h_hid.data(), NB, Hm, decode_tensor_f32(w.mm0_b));
    for (float & v : h_hid) {
        if (hp.use_erf_gelu) {
            v = gelu_erf_f32(v);
        } else if (is_qwen3vl) {
            v = q4::vision_gelu_ggml(v);
        } else {
            v = gelu_tanh_f32(v);
        }
    }
    ops_.copy(launch, d_m0, h_hid.data(), h_hid.size() * sizeof(float));
    gpu_mm(w.mm2_w, Hm, O, d_m0, static_cast<int32_t>(NB), d_m1);

    std::vector<float> h_proj(static_cast<size_t>(NB * O));
    ops_.copy(launch, h_proj.data(), d_m1, h_proj.size() * sizeof(float));
    ops_.sync(launch);
    add_bias_cpu(h_proj.data(), NB, O, decode_tensor_f32(w.mm2_b));

    out.width  = W;
    out.height = H;
    out.n_embd = static_cast<int32_t>(O);
    out.p0     = p0;
    if (is_hy4) {
        out.nx    = nx + 1;
        out.ny    = ny;
        out.n_pos = static_cast<int32_t>(R);
        out.embd.resize(static_cast<size_t>(R * O));
        const auto nl = decode_tensor_f32(w.image_newline);
        for (int32_t by = 0; by < ny; ++by) {
            for (int32_t bx = 0; bx <= nx; ++bx) {
                const int64_t r = static_cast<int64_t>(by) * (nx + 1) + bx;
                float * dst = out.embd.data() + r * O;
                if (bx == nx) {
                    std::memcpy(dst, nl.data(), static_cast<size_t>(O) * sizeof(float));
                } else {
                    std::memcpy(dst, h_proj.data() + (static_cast<int64_t>(by) * nx + bx) * O,
                                static_cast<size_t>(O) * sizeof(float));
                }
            }
        }
        out.pos.resize(static_cast<size_t>(R * 4));
        for (int64_t i = 0; i < R; ++i) {
            out.pos[static_cast<size_t>(4 * i + 0)] = p0 + static_cast<int32_t>(i);
            out.pos[static_cast<size_t>(4 * i + 1)] = p0 + static_cast<int32_t>(i);
            out.pos[static_cast<size_t>(4 * i + 2)] = p0 + static_cast<int32_t>(i);
            out.pos[static_cast<size_t>(4 * i + 3)] = 0;
        }
    } else {
        out.nx    = nx;
        out.ny    = ny;
        out.n_pos = is_pixtral ? static_cast<int32_t>(R) : q4::vision_text_advance(nx, ny);
        out.embd  = std::move(h_proj);
        out.pos.resize(static_cast<size_t>(R * 4));
        if (is_pixtral) {
            for (int64_t i = 0; i < R; ++i) {
                out.pos[static_cast<size_t>(4 * i + 0)] = p0 + static_cast<int32_t>(i);
                out.pos[static_cast<size_t>(4 * i + 1)] = p0 + static_cast<int32_t>(i);
                out.pos[static_cast<size_t>(4 * i + 2)] = p0 + static_cast<int32_t>(i);
                out.pos[static_cast<size_t>(4 * i + 3)] = 0;
            }
        } else {
            q4::vision_text_positions(nx, ny, p0, out.pos.data());
        }
    }

    ++encode_calls_;
    if (error) error->clear();
    return true;
}

VisionLiveStats GpuVisionEncoder::stats() const noexcept {
    VisionLiveStats s{};
    s.encode_calls    = encode_calls_;
    s.gpu_encodes     = gpu_encodes_;
    s.vram_borrows    = vram_borrows_;
    s.peak_vram_bytes = peak_vram_bytes_;
    s.idle_vram_bytes = lender_.live_device_bytes();
    s.cpu_fallbacks   = cpu_fallbacks_;
    return s;
}

}  // namespace maya::vision
