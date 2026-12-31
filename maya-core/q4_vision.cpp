// Project Maya - Maya-Core
//
// The Qwen3-VL vision tower on the CPU, FP32: pre-processing, the ViT, the 2x2 merger and the text positions of its
// rows. See q4_vision.h for what is computed and how it is rounded.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - tools/mtmd/models/qwen3vl.cpp, tools/mtmd/mtmd-graph.cpp,
// tools/mtmd/mtmd-subcontext.cpp, tools/mtmd/mtmd-image.cpp, tools/mtmd/mtmd.cpp, tools/mtmd/mtmd-impl.h, and the ggml
// CPU operators the graph uses (ggml/src/ggml.c: conv_2d; ggml/src/ggml-cpu/ops.cpp: im2col, norm, rope, soft_max,
// upscale; ggml/src/ggml-cpu/vec.h: gelu; ggml/src/ggml-cpu/ggml-cpu.c: the vec_dot type of each weight type and
// ggml_cpu_init, which fills the F16 GELU table).

#include "q4_vision.h"

#include "q4_quant.h"
#include "q4_rope_math.h"
#include "q4_threads.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

namespace q4 {

namespace {

using vecf = std::vector<float>;

std::string fmt(const char * f, ...) {
    char    buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// --- arithmetic ---------------------------------------------------------------------------------------------------

// Eight float lanes summed pairwise, then a serial float tail: the reduction of the reference engine (q4_ref.cpp), so
// a dot product has one fixed order whatever the thread split.
float dot(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// rms_norm_row: x / sqrt(mean(x^2) + eps) * w (used by hy_v4_flash projector mm.pre_norm)
void rms_norm_row(const float * x, float * y, int64_t n, float eps, const float * w) {
    double sq = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sq += (double) x[i] * (double) x[i];
    }
    const float inv = 1.0f / std::sqrt((float) (sq / (double) n) + eps);
    for (int64_t i = 0; i < n; ++i) {
        y[i] = x[i] * inv * (w ? w[i] : 1.0f);
    }
}

float gelu_erf_f32(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.7071067811865475244f));
}

// ggml_norm (ggml_vec_sum_f32, ggml_vec_cvar_f32): the mean from a double sum, the variance of the centred values in
// double, x' = (x - mean) * (1 / sqrt(var + eps)); then build_norm's * w and + b when present.
void layer_norm_row(const float * x, float * y, int64_t n, float eps, const float * w, const float * b) {
    double sum = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        sum += (double) x[i];
    }
    const float mean = (float) sum / (float) n;
    double      sq   = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const float d = x[i] - mean;
        y[i]          = d;
        sq += (double) (d * d);
    }
    const float var   = (float) (sq / (double) n);
    const float scale = 1.0f / std::sqrt(var + eps);
    for (int64_t i = 0; i < n; ++i) {
        float v = y[i] * scale;
        if (w) {
            v = v * w[i];
        }
        if (b) {
            v = v + b[i];
        }
        y[i] = v;
    }
}

// exp(x) for x <= 0, as the softmax needs it: 2^n * p(r) with n = round(x / ln 2) (the 1.5 * 2^23 trick: round half
// to even, n read from the low bits of the sum), r = x - n ln 2 (ln 2 in two parts, so n ln 2 is exact), p the Taylor
// polynomial of degree 7 (|r| <= 0.35: truncation below 1e-8) and 2^n made from its exponent bits; 0 where 2^n is not
// a normal float (x below about -87.7, where exp is subnormal). x is clamped at -104 on its bits (negative floats
// order like their unsigned bits), so every step stays in range; + (x - x) turns a NaN (or infinite) x into a NaN, so
// a broken score spoils its row as in ggml. Only float arithmetic and integer operations, no branches: the loop
// vectorizes, and the result is the same with every compiler and C library. Within 1.3 ulp of exp (measured against
// the double exp at 4e7 points of [-110, 0]: 1.22 ulp at most; exp(0) = 1 exactly).
inline float exp_nonpos(float x) {
    uint32_t xb;
    std::memcpy(&xb, &x, sizeof(xb));
    xb = std::min(xb, 0xC2D00000u);  // -104.0f
    float xc;
    std::memcpy(&xc, &xb, sizeof(xc));
    const float t  = xc * 1.44269504088896341f + 12582912.0f;
    const float nf = t - 12582912.0f;
    uint32_t    tb;
    std::memcpy(&tb, &t, sizeof(tb));
    const int32_t n = (int32_t) (tb - 0x4B400000u);
    const float   r = (xc - nf * 0.693359375f) - nf * -2.12194440e-4f;
    float         p = 1.0f / 5040.0f;
    p               = p * r + 1.0f / 720.0f;
    p               = p * r + 1.0f / 120.0f;
    p               = p * r + 1.0f / 24.0f;
    p               = p * r + 1.0f / 6.0f;
    p               = p * r + 0.5f;
    p               = p * r + 1.0f;
    p               = p * r + 1.0f;
    const uint32_t bits = (uint32_t) std::max(n + 127, 0) << 23;
    float          two_n;
    std::memcpy(&two_n, &bits, sizeof(two_n));
    return p * two_n + (x - x);
}

// ggml_soft_max_ext without mask: w = s * scale, e = exp(w - max), the sum in double, then e * (float) (1 / sum).
// The maximum and the sum run in eight lanes (fixed order: the same result whatever the thread split).
void softmax_row(float * p, int64_t n, float scale) {
    float   mx8[8] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            p[i + k] = p[i + k] * scale;
            mx8[k]   = std::max(mx8[k], p[i + k]);
        }
    }
    float mx = mx8[0];
    for (int k = 1; k < 8; ++k) {
        mx = std::max(mx, mx8[k]);
    }
    for (; i < n; ++i) {
        p[i] = p[i] * scale;
        mx   = std::max(mx, p[i]);
    }
    for (int64_t j = 0; j < n; ++j) {
        p[j] = exp_nonpos(p[j] - mx);
    }
    double  s8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (i = 0; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            s8[k] += (double) p[i + k];
        }
    }
    double sum = ((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7]));
    for (; i < n; ++i) {
        sum += (double) p[i];
    }
    const float inv = (float) (1.0 / sum);
    for (int64_t j = 0; j < n; ++j) {
        p[j] *= inv;
    }
}

// ggml_gelu_f32: the tanh approximation (gelu_pytorch_tanh), 0.5 x (1 + tanh(sqrt(2/pi) x (1 + a x^2))), evaluated as
// GCC and clang compile ggml's expression for an FMA target (llama.cpp's x86-64 builds with FMA, and every ARM64
// build): 1 + a x x is one fused multiply-add (fma(a x, x, 1)), everything else is rounded step by step. ggml's F16
// table is made from this function, so the contraction decides its entries: without it, the entry of x =
// -1.9990234375 is one F16 ulp higher (-0.0454712 instead of the -0.0455017 that libmtmd's table holds), and every
// other entry is the same. std::fma rounds once on every platform, so the table is the same everywhere. tanh is taken
// in double and rounded to float: the table of glibc's tanhf (correctly rounded from glibc 2.41) and the Windows CRT's,
// also where the C library is Intel's (an icx/icpx build), whose tanhf rounds otherwise and changes the table.
constexpr float GELU_COEF_A    = 0.044715f;
constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + (float) std::tanh((double) (SQRT_2_OVER_PI * x * std::fma(GELU_COEF_A * x, x, 1.0f))));
}

// ggml_table_gelu_f16: the F16 result of ggml_gelu_f32 for every F16 input
const std::vector<uint16_t> & gelu_table() {
    static const std::vector<uint16_t> table = [] {
        std::vector<uint16_t> t(65536);
        for (uint32_t i = 0; i < 65536; ++i) {
            t[i] = fp32_to_fp16(gelu_tanh(fp16_to_fp32((uint16_t) i)));
        }
        return t;
    }();
    return table;
}

// ggml_vec_gelu_f32 with GGML_GELU_FP16 (as the CPU backend is built): 0 at or below -10, x at or above 10, else the
// table entry of the input rounded to F16
float gelu_ggml(const std::vector<uint16_t> & t, float v) {
    if (v <= -10.0f) {
        return 0.0f;
    }
    if (v >= 10.0f) {
        return v;
    }
    return fp16_to_fp32(t[fp32_to_fp16(v)]);
}

// GELU in place: ggml's (above), or without the ggml rounding the formula in FP32
void gelu_inplace(float * x, int64_t n, bool ggml_rounding) {
    if (!ggml_rounding) {
        for (int64_t i = 0; i < n; ++i) {
            x[i] = gelu_tanh(x[i]);
        }
        return;
    }
    const std::vector<uint16_t> & t = gelu_table();
    for (int64_t i = 0; i < n; ++i) {
        x[i] = gelu_ggml(t, x[i]);
    }
}

// How ggml's CPU matmul converts the activations of a weight type (type_traits_cpu[type].vec_dot_type)
enum class act_round { none, bf16, q8_0 };

act_round act_round_for(uint32_t type) {
    switch (type) {
        case T_BF16:
            return act_round::bf16;
        case T_Q8_0:
        case T_Q4_0:
        case T_Q5_0:
        case T_Q4_1:  // Q8_1: the same rounded values as Q8_0
        case T_Q5_1:
        case T_Q1_0:
        case T_Q2_0:
        case T_MXFP4:
        case T_NVFP4:
        case T_IQ4_NL:
            return act_round::q8_0;
        default:
            // F32, F16 and F8_E4M3 dot with F32 activations. The K, IQ (but IQ4_NL) and TQ formats dot with Q8_K
            // activations, which are not emulated.
            return act_round::none;
    }
}

// floor(v / 2^s) for any sign (the resampler's arithmetic shift, without implementation-defined behaviour)
int32_t shr_floor(int32_t v, int s) {
    const int64_t q = v;
    return (int32_t) (q >= 0 ? q >> s : -((-q + ((int64_t) 1 << s) - 1) >> s));
}

uint8_t clip8(int32_t v) {
    return (uint8_t) (v < 0 ? 0 : (v > 255 ? 255 : v));
}

// --- the bicubic resampler (img_tool::resize_pillow, RESIZE_ALGO_BICUBIC, Pillow's weights) ------------------------

constexpr int PRECISION_BITS = 32 - 8 - 2;

// the filter coefficients of one dimension: bounds[2*o] = first input pixel, bounds[2*o + 1] = count; returns ksize
int precompute_weights(int in_size, int out_size, std::vector<int> & bounds, std::vector<int32_t> & weights) {
    const double filter_support = 2.0;
    double       filterscale    = (double) in_size / out_size;
    const double scale          = filterscale;
    if (filterscale < 1.0) {
        filterscale = 1.0;
    }
    const double support = filter_support * filterscale;
    const int    ksize   = (int) std::ceil(support) * 2 + 1;

    std::vector<double> pre((size_t) out_size * (size_t) ksize);
    bounds.resize((size_t) out_size * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double       ww     = 0.0;
        const double ss     = 1.0 / filterscale;
        int          xmin   = (int) (center - support + 0.5);
        if (xmin < 0) {
            xmin = 0;
        }
        int xmax = (int) (center + support + 0.5);
        if (xmax > in_size) {
            xmax = in_size;
        }
        xmax -= xmin;
        double * k = pre.data() + (size_t) xx * (size_t) ksize;
        int      x = 0;
        for (; x < xmax; ++x) {
            const double w = vision_bicubic_filter(((double) (x + xmin) - center + 0.5) * ss);
            k[x]           = w;
            ww += w;
        }
        for (x = 0; x < xmax; ++x) {
            if (ww != 0.0) {
                k[x] /= ww;
            }
        }
        for (; x < ksize; ++x) {
            k[x] = 0;
        }
        bounds[(size_t) xx * 2 + 0] = xmin;
        bounds[(size_t) xx * 2 + 1] = xmax;
    }

    weights.resize(pre.size());
    const double fxp_scale = std::ldexp(1.0, PRECISION_BITS);
    for (size_t i = 0; i < pre.size(); ++i) {
        // Pillow adds +-0.5 and truncates toward zero
        weights[i] = (int32_t) (pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5));
    }
    return ksize;
}

std::vector<uint8_t> resample_horizontal(const uint8_t * src, int in_nx, int in_ny, int out_nx, int ksize,
                                         const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
    std::vector<uint8_t> out((size_t) out_nx * (size_t) in_ny * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t * src_row = src + (size_t) yy * (size_t) in_nx * 3;
        uint8_t *       dst_row = out.data() + (size_t) yy * (size_t) out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int       xmin = bounds[(size_t) xx * 2 + 0];
            const int       xcnt = bounds[(size_t) xx * 2 + 1];
            const int32_t * k    = weights.data() + (size_t) xx * (size_t) ksize;
            const uint8_t * p    = src_row + (size_t) xmin * 3;
            int32_t         ss0  = 1 << (PRECISION_BITS - 1);
            int32_t         ss1  = 1 << (PRECISION_BITS - 1);
            int32_t         ss2  = 1 << (PRECISION_BITS - 1);
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[(size_t) xx * 3 + 0] = clip8(shr_floor(ss0, PRECISION_BITS));
            dst_row[(size_t) xx * 3 + 1] = clip8(shr_floor(ss1, PRECISION_BITS));
            dst_row[(size_t) xx * 3 + 2] = clip8(shr_floor(ss2, PRECISION_BITS));
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t * src, int in_nx, int out_ny, int ksize,
                                       const std::vector<int> & bounds, const std::vector<int32_t> & weights) {
    const size_t         row_elems = (size_t) in_nx * 3;
    std::vector<uint8_t> out(row_elems * (size_t) out_ny);
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int       ymin = bounds[(size_t) yy * 2 + 0];
        const int       ycnt = bounds[(size_t) yy * 2 + 1];
        const int32_t * k    = weights.data() + (size_t) yy * (size_t) ksize;
        std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t * src_row = src + (size_t) (ymin + y) * row_elems;
            const int32_t   w       = k[y];
            for (size_t i = 0; i < row_elems; ++i) {
                acc[i] += src_row[i] * w;
            }
        }
        uint8_t * dst_row = out.data() + (size_t) yy * row_elems;
        for (size_t i = 0; i < row_elems; ++i) {
            dst_row[i] = clip8(shr_floor(acc[i], PRECISION_BITS));
        }
    }
    return out;
}

// --- little-endian reads (MMI1) ------------------------------------------------------------------------------------

int32_t rd_i32(const uint8_t * p) {
    const uint32_t u = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    int32_t        v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

int64_t rd_i64(const uint8_t * p) {
    uint64_t u = 0;
    for (int i = 7; i >= 0; --i) {
        u = (u << 8) | p[i];
    }
    int64_t v;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

// --- weights ---------------------------------------------------------------------------------------------------------

// a 2-D weight read in place: n_out rows of n_in values of `type`
struct wview {
    const uint8_t * data  = nullptr;
    uint32_t        type  = T_F32;
    int64_t         n_in  = 0;
    int64_t         n_out = 0;
    uint64_t        rb    = 0;

    const uint8_t * row(int64_t o) const { return data + (uint64_t) o * rb; }
};

wview view_of(const gguf_tensor * t) {
    wview w;
    w.data  = t->data;
    w.type  = t->type;
    w.n_in  = t->ne[0];
    w.n_out = t->nrows();
    w.rb    = row_bytes(t->type, t->ne[0]);
    return w;
}

wview view_of_2d(const gguf_tensor * t, int64_t n_in, int64_t n_out) {
    wview w;
    w.data  = t->data;
    w.type  = t->type;
    w.n_in  = n_in;
    w.n_out = n_out;
    w.rb    = row_bytes(t->type, n_in);
    return w;
}

// the whole tensor as FP32 (nullptr: empty)
vecf decode(const gguf_tensor * t) {
    vecf v;
    if (!t) {
        return v;
    }
    v.resize((size_t) t->nelements());
    const uint64_t rb = row_bytes(t->type, t->ne[0]);
    for (int64_t r = 0; r < t->nrows(); ++r) {
        dequantize_row(t->type, t->data + (uint64_t) r * rb, v.data() + r * t->ne[0], t->ne[0]);
    }
    return v;
}

const float * ptr_or_null(const vecf & v) {
    return v.empty() ? nullptr : v.data();
}

}  // namespace

// --- picture geometry --------------------------------------------------------------------------------------------------

image_size vision_smart_resize(int32_t width, int32_t height, int32_t factor, int32_t min_pixels, int32_t max_pixels) {
    if (factor <= 0) {
        throw error(fmt("smart_resize: factor %d is not positive", factor));
    }
    if (width <= 0 || height <= 0) {
        return {0, 0};
    }
    // calc_size_preserved_ratio with round_half_even, in float as mtmd computes it
    const int f               = factor;
    auto      round_by_factor = [f](float x) {
        const float q = x / (float) f;
        return (int64_t) std::nearbyint(q) * f;
    };
    auto ceil_by_factor  = [f](float x) { return (int64_t) std::ceil(x / (float) f) * f; };
    auto floor_by_factor = [f](float x) { return (int64_t) std::floor(x / (float) f) * f; };

    int64_t w_bar = std::max<int64_t>(f, round_by_factor((float) width));
    int64_t h_bar = std::max<int64_t>(f, round_by_factor((float) height));
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const float beta = std::sqrt((float) height * (float) width / (float) max_pixels);
        h_bar            = std::max<int64_t>(f, floor_by_factor((float) height / beta));
        w_bar            = std::max<int64_t>(f, floor_by_factor((float) width / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
        const float beta = std::sqrt((float) min_pixels / ((float) height * (float) width));
        h_bar            = ceil_by_factor((float) height * beta);
        w_bar            = ceil_by_factor((float) width * beta);
    }
    if (w_bar > INT32_MAX || h_bar > INT32_MAX) {
        throw error(fmt("smart_resize: %dx%d gives a size out of range", width, height));
    }
    return {(int32_t) w_bar, (int32_t) h_bar};
}

image_size vision_video_frame_size(int32_t n_frames, int32_t width, int32_t height, int32_t factor) {
    // mtmd_image_preprocessor_qwen3vl::smart_resize(width, height, factor, 4096, 25165824, n_frames, 2), in double
    if (factor <= 0 || n_frames <= 0 || width <= 0 || height <= 0) {
        throw error(fmt("video frame size: bad arguments (%d frames of %dx%d, factor %d)", n_frames, width, height,
                        factor));
    }
    const int64_t min_pixels      = 4096;
    const int64_t max_pixels      = 25165824;
    const int     temporal_factor = 2;
    double        h               = height;
    double        w               = width;
    if (h < factor || w < factor) {
        const double scale = std::max(factor / h, factor / w);
        h                  = (int) (h * scale);
        w                  = (int) (w * scale);
    }
    const int64_t t_bar = (int64_t) std::nearbyint((double) n_frames / temporal_factor) * temporal_factor;
    int64_t       h_bar = (int64_t) std::nearbyint(h / factor) * factor;
    int64_t       w_bar = (int64_t) std::nearbyint(w / factor) * factor;
    if (t_bar * h_bar * w_bar > max_pixels) {
        const double beta = std::sqrt(n_frames * h * w / (double) max_pixels);
        h_bar             = (int64_t) std::floor(h / beta / factor) * factor;
        w_bar             = (int64_t) std::floor(w / beta / factor) * factor;
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        const double beta = std::sqrt((double) min_pixels / (n_frames * h * w));
        h_bar             = (int64_t) std::ceil(h * beta / factor) * factor;
        w_bar             = (int64_t) std::ceil(w * beta / factor) * factor;
    }
    w_bar = std::max<int64_t>(factor, w_bar);
    h_bar = std::max<int64_t>(factor, h_bar);
    if (w_bar > INT32_MAX || h_bar > INT32_MAX) {
        throw error("video frame size out of range");
    }
    return {(int32_t) w_bar, (int32_t) h_bar};
}

image_size vision_snap_to_grid(int32_t width, int32_t height, int32_t factor) {
    if (factor <= 0 || width <= 0 || height <= 0) {
        throw error(fmt("snap to grid: bad arguments (%dx%d, factor %d)", width, height, factor));
    }
    const int64_t w = std::max<int64_t>(factor, (int64_t) std::nearbyint((double) width / factor) * factor);
    const int64_t h = std::max<int64_t>(factor, (int64_t) std::nearbyint((double) height / factor) * factor);
    return {(int32_t) std::min<int64_t>(w, INT32_MAX), (int32_t) std::min<int64_t>(h, INT32_MAX)};
}

float vision_gelu_ggml(float x) {
    return gelu_ggml(gelu_table(), x);
}

double vision_bicubic_filter(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) {
        x = -x;
    }
    if (x < 1.0) {
        return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    }
    if (x < 2.0) {
        return (((x - 5) * x + 8) * x - 4) * a;
    }
    return 0.0;
}

rgb_image vision_resize_bicubic(const rgb_image & src, int32_t width, int32_t height) {
    if (src.width <= 0 || src.height <= 0 || src.rgb.size() != (size_t) src.width * (size_t) src.height * 3) {
        throw error(fmt("resize: the picture (%dx%d, %zu bytes) is empty or its bytes do not match its size", src.width,
                        src.height, src.rgb.size()));
    }
    if (width <= 0 || width > 65536 || height <= 0 || height > 65536) {
        throw error(fmt("resize target %dx%d is out of range (max 65536)", width, height));
    }
    rgb_image dst;
    dst.width  = width;
    dst.height = height;
    if (width == src.width && height == src.height) {
        dst.rgb = src.rgb;
        return dst;
    }
    const bool need_h = width != src.width;
    const bool need_v = height != src.height;

    std::vector<int>     bounds_h, bounds_v;
    std::vector<int32_t> weights_h, weights_v;
    int                  ksize_h = 0, ksize_v = 0;
    if (need_h) {
        ksize_h = precompute_weights(src.width, width, bounds_h, weights_h);
    }
    if (need_v) {
        ksize_v = precompute_weights(src.height, height, bounds_v, weights_v);
    }
    if (need_h && need_v) {
        const std::vector<uint8_t> tmp =
            resample_horizontal(src.rgb.data(), src.width, src.height, width, ksize_h, bounds_h, weights_h);
        dst.rgb = resample_vertical(tmp.data(), width, height, ksize_v, bounds_v, weights_v);
    } else if (need_h) {
        dst.rgb = resample_horizontal(src.rgb.data(), src.width, src.height, width, ksize_h, bounds_h, weights_h);
    } else {
        dst.rgb = resample_vertical(src.rgb.data(), src.width, height, ksize_v, bounds_v, weights_v);
    }
    return dst;
}

void vision_resize_grid_bilinear(const float * src, int32_t src_w, int32_t src_h, int64_t n, float * dst, int32_t dst_w,
                                 int32_t dst_h) {
    // ggml_compute_forward_upscale_f32, GGML_SCALE_MODE_BILINEAR with GGML_SCALE_FLAG_ALIGN_CORNERS (pixel_offset 0)
    const int64_t ne00 = src_w, ne01 = src_h, ne0 = dst_w, ne1 = dst_h;
    float         sf0  = (float) ne0 / (float) ne00;
    float         sf1  = (float) ne1 / (float) ne01;
    sf0                = ne0 > 1 && ne00 > 1 ? (float) (ne0 - 1) / (float) (ne00 - 1) : sf0;
    sf1                = ne1 > 1 && ne01 > 1 ? (float) (ne1 - 1) / (float) (ne01 - 1) : sf1;
    for (int64_t i1 = 0; i1 < ne1; ++i1) {
        const float y  = (float) i1 / sf1;
        int64_t     y0 = (int64_t) std::floor(y);
        int64_t     y1 = y0 + 1;
        y0             = std::max<int64_t>(0, std::min<int64_t>(y0, ne01 - 1));
        y1             = std::max<int64_t>(0, std::min<int64_t>(y1, ne01 - 1));
        float dy       = y - (float) y0;
        dy             = std::max(0.0f, std::min(dy, 1.0f));
        for (int64_t i0 = 0; i0 < ne0; ++i0) {
            const float x  = (float) i0 / sf0;
            int64_t     x0 = (int64_t) std::floor(x);
            int64_t     x1 = x0 + 1;
            x0             = std::max<int64_t>(0, std::min<int64_t>(x0, ne00 - 1));
            x1             = std::max<int64_t>(0, std::min<int64_t>(x1, ne00 - 1));
            float dx       = x - (float) x0;
            dx             = std::max(0.0f, std::min(dx, 1.0f));

            const float * pa = src + (y0 * ne00 + x0) * n;
            const float * pb = src + (y0 * ne00 + x1) * n;
            const float * pc = src + (y1 * ne00 + x0) * n;
            const float * pd = src + (y1 * ne00 + x1) * n;
            float *       o  = dst + (i1 * ne0 + i0) * n;
            for (int64_t c = 0; c < n; ++c) {
                const float a = pa[c], b = pb[c], cc = pc[c], d = pd[c];
                o[c] = a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
            }
        }
    }
}

void vision_rope_cache(int32_t y, int32_t x, int32_t d_head, float * cache) {
    // ggml_mrope_cache_init for GGML_ROPE_TYPE_VISION (independent sections), positions (y, x, y, x), rope_yarn with
    // freq_scale 1 and ext_factor 0: cos and sin of each angle
    const int   s           = d_head / 4;
    const int   sections[4] = {s, s, s, s};
    const int   n_dims      = d_head / 2;
    const float theta_scale = q4r_pow(10000.0f, -2.0f / (float) n_dims);
    const int   sect_dims   = sections[0] + sections[1] + sections[2] + sections[3];
    const int   sec_w       = sections[1] + sections[0];
    const int   sec_e       = sections[2] + sec_w;
    const float base_t = (float) y, base_h = (float) x, base_w = (float) y, base_e = (float) x;
    float       th_t = base_t, th_h = base_h, th_w = base_w, th_e = base_e;
    for (int64_t i0 = 0; i0 < d_head; i0 += 2) {
        const int sector = sect_dims > 0 ? (int) ((i0 / 2) % sect_dims) : 0;
        if (sector == 0) {
            th_t = base_t;
        } else if (sector == sections[0]) {
            th_h = base_h;
        } else if (sector == sec_w) {
            th_w = base_w;
        } else if (sector == sec_e) {
            th_e = base_e;
        }
        float theta = th_t;
        if (sector >= sections[0] && sector < sec_w) {
            theta = th_h;
        } else if (sector >= sec_w && sector < sec_w + sections[2]) {
            theta = th_w;
        } else if (sector >= sec_w + sections[2]) {
            theta = th_e;
        }
        cache[i0 + 0] = q4r_cos(theta);
        cache[i0 + 1] = q4r_sin(theta);
        th_t *= theta_scale;
        th_w *= theta_scale;
        th_h *= theta_scale;
        th_e *= theta_scale;
    }
}

int64_t vision_patch_index(int32_t px, int32_t py, int32_t nx_patches) {
    const int64_t bx = px / 2, dx = px % 2, by = py / 2, dy = py % 2;
    return ((by * (nx_patches / 2) + bx) * 2 + dy) * 2 + dx;
}

void vision_text_positions(int32_t nx, int32_t ny, int32_t p0, int32_t * pos4) {
    const int64_t n = (int64_t) nx * ny;
    for (int64_t i = 0; i < n; ++i) {
        pos4[4 * i + 0] = p0;
        pos4[4 * i + 1] = p0 + (int32_t) (i / nx);
        pos4[4 * i + 2] = p0 + (int32_t) (i % nx);
        pos4[4 * i + 3] = 0;
    }
}

int32_t vision_text_advance(int32_t nx, int32_t ny) {
    return std::max(nx, ny);
}

// --- MMI1 --------------------------------------------------------------------------------------------------------------

namespace {

uint64_t validate_mmi1_picture_header(int32_t idx, int32_t count, int64_t start, int32_t width, int32_t height,
                                      uint64_t & total_bytes) {
    if (start < 0 || width <= 0 || height <= 0) {
        throw error(fmt("picture file: picture %d of %d has start %lld and size %dx%d", idx + 1, count,
                        (long long) start, width, height));
    }
    if (width > MMI1_MAX_SIDE || height > MMI1_MAX_SIDE) {
        throw error(fmt("picture file: picture %d (%dx%d) exceeds side limit %d", idx + 1, width, height,
                        MMI1_MAX_SIDE));
    }
    const uint64_t pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (pixels > MMI1_MAX_PIXELS) {
        throw error(fmt("picture file: picture %d (%dx%d = %llu pixels) exceeds pixel limit %llu", idx + 1, width,
                        height, (unsigned long long) pixels, (unsigned long long) MMI1_MAX_PIXELS));
    }
    const uint64_t nb = pixels * 3ull;
    if (nb > MMI1_MAX_BYTES || total_bytes > MMI1_MAX_BYTES - nb) {
        throw error(fmt("picture file: picture %d exceeds total byte limit %llu MiB", idx + 1,
                        (unsigned long long) (MMI1_MAX_BYTES >> 20)));
    }
    total_bytes += nb;
    return nb;
}

bool read_exact_stream(std::istream & in, uint8_t * dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        in.read(reinterpret_cast<char *>(dst + got), static_cast<std::streamsize>(n - got));
        const std::streamsize r = in.gcount();
        if (r <= 0) return false;
        got += static_cast<size_t>(r);
    }
    return true;
}

}  // namespace

std::vector<mmi1_picture> vision_parse_mmi1(const uint8_t * data, size_t n_bytes) {
    if (static_cast<uint64_t>(n_bytes) > MMI1_MAX_BYTES) {
        throw error(fmt("picture file: size %zu bytes exceeds limit %llu MiB", n_bytes,
                        (unsigned long long) (MMI1_MAX_BYTES >> 20)));
    }
    if (n_bytes < 8 || std::memcmp(data, "MMI1", 4) != 0) {
        throw error("picture file: not an MMI1 file");
    }
    const int32_t count = rd_i32(data + 4);
    if (count < 0 || count > MMI1_MAX_PICTURES) {
        throw error(fmt("picture file: picture count %d out of range [0, %d]", count, MMI1_MAX_PICTURES));
    }
    std::vector<mmi1_picture> out;
    out.reserve(static_cast<size_t>(count));
    size_t   at          = 8;
    uint64_t total_bytes = 8;
    for (int32_t k = 0; k < count; ++k) {
        if (n_bytes - at < 16) {
            throw error(fmt("picture file: truncated at picture %d of %d", k + 1, count));
        }
        mmi1_picture p;
        p.start        = rd_i64(data + at);
        p.image.width  = rd_i32(data + at + 8);
        p.image.height = rd_i32(data + at + 12);
        at += 16;
        if (16ull > MMI1_MAX_BYTES - total_bytes) {
            throw error(fmt("picture file: exceeds total byte limit %llu MiB",
                            (unsigned long long) (MMI1_MAX_BYTES >> 20)));
        }
        total_bytes += 16ull;
        const uint64_t nb = validate_mmi1_picture_header(k, count, p.start, p.image.width, p.image.height, total_bytes);
        if (nb > n_bytes - at) {
            throw error(fmt("picture file: picture %d (%dx%d) is truncated", k + 1, p.image.width, p.image.height));
        }
        p.image.rgb.assign(data + at, data + at + nb);
        at += static_cast<size_t>(nb);
        out.push_back(std::move(p));
    }
    if (at != n_bytes) {
        throw error(fmt("picture file: %zu bytes after the last picture", n_bytes - at));
    }
    return out;
}

std::vector<mmi1_picture> vision_read_mmi1_stream(std::istream & in, const std::string & label) {
    uint8_t hdr[8];
    if (!read_exact_stream(in, hdr, sizeof hdr)) {
        throw error("picture file: not an MMI1 file (" + label + ")");
    }
    if (std::memcmp(hdr, "MMI1", 4) != 0) {
        throw error("picture file: not an MMI1 file (" + label + ")");
    }
    const int32_t count = rd_i32(hdr + 4);
    if (count < 0 || count > MMI1_MAX_PICTURES) {
        throw error(fmt("picture file: picture count %d out of range [0, %d]", count, MMI1_MAX_PICTURES));
    }
    std::vector<mmi1_picture> out;
    out.reserve(static_cast<size_t>(count));
    uint64_t total_bytes = 8ull;
    for (int32_t k = 0; k < count; ++k) {
        uint8_t ph[16];
        if (!read_exact_stream(in, ph, sizeof ph)) {
            throw error(fmt("picture file: truncated at picture %d of %d", k + 1, count));
        }
        if (16ull > MMI1_MAX_BYTES - total_bytes) {
            throw error(fmt("picture file: exceeds total byte limit %llu MiB",
                            (unsigned long long) (MMI1_MAX_BYTES >> 20)));
        }
        total_bytes += 16ull;
        mmi1_picture p;
        p.start        = rd_i64(ph);
        p.image.width  = rd_i32(ph + 8);
        p.image.height = rd_i32(ph + 12);
        const uint64_t nb = validate_mmi1_picture_header(k, count, p.start, p.image.width, p.image.height, total_bytes);
        p.image.rgb.resize(static_cast<size_t>(nb));
        if (nb > 0 && !read_exact_stream(in, p.image.rgb.data(), static_cast<size_t>(nb))) {
            throw error(fmt("picture file: picture %d (%dx%d) is truncated", k + 1, p.image.width, p.image.height));
        }
        out.push_back(std::move(p));
    }
    uint8_t extra = 0;
    in.read(reinterpret_cast<char *>(&extra), 1);
    if (in.gcount() > 0) {
        throw error("picture file: trailing bytes after the last picture (" + label + ")");
    }
    if (in.bad()) {
        throw error("picture file: cannot read " + label);
    }
    return out;
}

std::vector<mmi1_picture> vision_read_mmi1(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw error("picture file: cannot open " + path);
    }
    // Pre-allocation size bound check on seekable files; non-seekable streams (FIFOs/pipes)
    // fall through cleanly to bounded streaming header-first validation.
    f.seekg(0, std::ios::end);
    const std::streampos end_pos = f.tellg();
    if (end_pos != std::streampos(-1) && !f.fail()) {
        const uint64_t fsz = static_cast<uint64_t>(end_pos);
        if (fsz > MMI1_MAX_BYTES) {
            throw error(fmt("picture file: size %llu bytes exceeds limit %llu MiB",
                            (unsigned long long) fsz, (unsigned long long) (MMI1_MAX_BYTES >> 20)));
        }
        f.seekg(0, std::ios::beg);
    } else {
        f.clear();
    }
    return vision_read_mmi1_stream(f, path);
}

// --- the tower -----------------------------------------------------------------------------------------------------------

struct vision_tower::impl {
    struct layer {
        vecf  ln1_w, ln1_b, qkv_b, q_b, k_b, v_b, o_b, ls1_w, ln2_w, ln2_b, gate_b, up_b, down_b, ls2_w;
        wview qkv, q, k, v, o, gate, up, down;
        bool  split_qkv = false;
        bool  has_gate  = false;
    };

    const mmproj &         mp;
    const mmproj_hparams & hp;
    vision_options         opt;
    thread_pool            tp;
    vision_dump_fn         dump;
    vision_gelu_fn         gelu_hook;

    int64_t E = 0, F = 0, n_head = 0, d_head = 0, ps = 0, K = 0;

    vecf               patch_w0, patch_w1, patch_b;  // kernels: E rows of K = 3 * ps * ps (channel, row, column)
    vecf               pos_embd;                     // n_pos_side^2 rows of E
    vecf               pre_ln_w, pre_ln_b, post_ln_w, post_ln_b, mm_pre_norm_w;
    std::vector<layer> layers;
    wview              patch_merger, mm0, mm2;
    vecf               mm0_b, mm2_b, image_newline;
    bool               round_pixels = true;  // the conv's im2col is F16 unless the kernel is BF16
    bool               is_hy4_flash = false;
    bool               is_qwen3vl   = true;
    bool               has_patch_merger = false;

    // the position embeddings of the last patch grid, in merge order
    int32_t pe_gx = -1, pe_gy = -1;
    vecf    pe;

    vecf xr;  // rounded activations of a matmul

    impl(const mmproj & m, const vision_options & o) : mp(m), hp(m.hp()), opt(o), tp(o.n_threads) {}

    void emit(const char * name, int il, const float * data, int64_t ne0, int64_t ne1, int64_t ne2 = 1,
              int64_t ne3 = 1) const {
        if (!dump) {
            return;
        }
        const std::string n = il >= 0 ? fmt("%s-%d", name, il) : std::string(name);
        vision_tensor     t;
        t.name  = n.c_str();
        t.data  = data;
        t.ne[0] = ne0;
        t.ne[1] = ne1;
        t.ne[2] = ne2;
        t.ne[3] = ne3;
        dump(t);
    }

    // y (T rows of w.n_out) = x (T rows of w.n_in) times the weight's rows
    void matmul(const wview & w, const float * x, int64_t T, float * y) {
        if (T <= 0 || w.n_out <= 0) {
            return;
        }
        const int64_t n_in  = w.n_in;
        const int64_t n_out = w.n_out;
        const float * xin   = x;
        const act_round r   = opt.ggml_rounding ? act_round_for(w.type) : act_round::none;
        if (r != act_round::none && !(r == act_round::q8_0 && n_in % 32 != 0)) {
            xr.resize((size_t) (T * n_in));
            tp.parallel_for(T, [&](int64_t t0, int64_t t1) {
                std::vector<uint8_t> q;
                for (int64_t t = t0; t < t1; ++t) {
                    const float * src = x + t * n_in;
                    float *       dst = xr.data() + t * n_in;
                    if (r == act_round::bf16) {
                        for (int64_t i = 0; i < n_in; ++i) {
                            dst[i] = bf16_to_fp32(fp32_to_bf16(src[i]));
                        }
                    } else {
                        q.resize((size_t) row_bytes(T_Q8_0, n_in));
                        quantize_row(T_Q8_0, src, q.data(), n_in);
                        dequantize_row(T_Q8_0, q.data(), dst, n_in);
                    }
                }
            });
            xin = xr.data();
        }
        const int64_t min_chunk = std::max<int64_t>(1, 65536 / std::max<int64_t>(1, n_in * T));
        tp.parallel_for(n_out, [&](int64_t o0, int64_t o1) {
            constexpr int64_t RB = 16;  // rows decoded together
            constexpr int64_t TB = 32;  // tokens per tile
            vecf              buf;
            const float *     rows[RB];
            for (int64_t ob = o0; ob < o1; ob += RB) {
                const int64_t oe = std::min(o1, ob + RB);
                if (w.type == T_F32) {
                    for (int64_t o = ob; o < oe; ++o) {
                        rows[o - ob] = (const float *) w.row(o);
                    }
                } else {
                    buf.resize((size_t) ((oe - ob) * n_in));
                    for (int64_t o = ob; o < oe; ++o) {
                        dequantize_row(w.type, w.row(o), buf.data() + (o - ob) * n_in, n_in);
                        rows[o - ob] = buf.data() + (o - ob) * n_in;
                    }
                }
                for (int64_t t0 = 0; t0 < T; t0 += TB) {
                    const int64_t t1 = std::min(T, t0 + TB);
                    for (int64_t o = ob; o < oe; ++o) {
                        const float * rw = rows[o - ob];
                        for (int64_t t = t0; t < t1; ++t) {
                            y[t * n_out + o] = dot(rw, xin + t * n_in, n_in);
                        }
                    }
                }
            }
        }, min_chunk);
    }

    void add_bias(float * y, int64_t T, int64_t n, const vecf & b) {
        if (b.empty()) {
            return;
        }
        tp.parallel_for(T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float * r = y + t * n;
                for (int64_t i = 0; i < n; ++i) {
                    r[i] = r[i] + b[(size_t) i];
                }
            }
        });
    }

    void norm_rows(const float * x, float * y, int64_t T, const vecf & w, const vecf & b) {
        tp.parallel_for(T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                layer_norm_row(x + t * E, y + t * E, E, hp.eps, ptr_or_null(w), ptr_or_null(b));
            }
        });
    }

    // the GELU of T rows of n values; name is the output's name in the dumps (the hook sees the input under it)
    void gelu_rows(const char * name, int il, float * x, int64_t T, int64_t n) {
        if (gelu_hook) {
            const std::string  nm = il >= 0 ? fmt("%s-%d", name, il) : std::string(name);
            vision_gelu_input  g;
            g.name   = nm.c_str();
            g.data   = x;
            g.n      = n;
            g.n_rows = T;
            gelu_hook(g);
        }
        tp.parallel_for(T, [&](int64_t t0, int64_t t1) {
            gelu_inplace(x + t0 * n, (t1 - t0) * n, opt.ggml_rounding);
        });
    }

    // the learned position embeddings of a gx x gy patch grid (resize_position_embeddings), in merge order
    void prepare_pos(int32_t gx, int32_t gy) {
        if (gx == pe_gx && gy == pe_gy) {
            return;
        }
        const int32_t n = (int32_t) hp.n_pos_side;
        vecf          grid;
        const float * src = pos_embd.data();
        if (gx != n || gy != n) {
            grid.resize((size_t) ((int64_t) gx * gy * E));
            vision_resize_grid_bilinear(pos_embd.data(), n, n, E, grid.data(), gx, gy);
            src = grid.data();
        }
        pe.resize((size_t) ((int64_t) gx * gy * E));
        for (int32_t py = 0; py < gy; ++py) {
            for (int32_t px = 0; px < gx; ++px) {
                const int64_t i = vision_patch_index(px, py, gx);
                std::memcpy(pe.data() + i * E, src + ((int64_t) py * gx + px) * E, sizeof(float) * (size_t) E);
            }
        }
        pe_gx = gx;
        pe_gy = gy;
    }

    vision_output run(const rgb_image & f0, const rgb_image & f1, bool video, int32_t p0);
    vision_output run_hy4_flash(const rgb_image & img, int32_t p0);
    vision_output run_family(const rgb_image & img, int32_t p0);
};

vision_output vision_tower::impl::run_family(const rgb_image & img, int32_t p0) {
    const int32_t W  = img.width;
    const int32_t H  = img.height;
    const int32_t gx = (int32_t) (W / ps);
    const int32_t gy = (int32_t) (H / ps);
    const int32_t nx = gx / 2;
    const int32_t ny = gy / 2;
    const int64_t N  = (int64_t) gx * gy;
    const int64_t R  = (int64_t) nx * ny;
    const int64_t WH = (int64_t) W * H;

    // 1. Normalized planar pixels -> im2col in 2x2 merge order [N, K]
    vecf pix((size_t) (WH * 3));
    for (int64_t i = 0; i < WH; ++i) {
        for (int c = 0; c < 3; ++c) {
            const float v  = (float) img.rgb[(size_t) (3 * i + c)] / 255.0f;
            pix[(size_t) (c * WH + i)] = (v - hp.image_mean[c]) / hp.image_std[c];
        }
    }
    vecf cols((size_t) (N * K));
    tp.parallel_for(gy, [&](int64_t y0, int64_t y1) {
        for (int64_t py = y0; py < y1; ++py) {
            for (int32_t px = 0; px < gx; ++px) {
                float * row = cols.data() + vision_patch_index(px, (int32_t) py, gx) * K;
                for (int64_t c = 0; c < 3; ++c) {
                    for (int64_t kh = 0; kh < ps; ++kh) {
                        const float * src = pix.data() + c * WH + (py * ps + kh) * W + (int64_t) px * ps;
                        float *       dst = row + (c * ps + kh) * ps;
                        std::memcpy(dst, src, (size_t) ps * sizeof(float));
                    }
                }
            }
        }
    });
    pix = vecf();

    // 2. Patch embedding (+ optional second temporal kernel + optional bias)
    vecf cur((size_t) (N * E));
    const bool has_w1 = !patch_w1.empty();
    const bool has_pb = !patch_b.empty();
    tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float *       o = cur.data() + t * E;
            const float * c = cols.data() + t * K;
            for (int64_t e = 0; e < E; ++e) {
                float v = dot(c, patch_w0.data() + e * K, K);
                if (has_w1) v += dot(c, patch_w1.data() + e * K, K);
                if (has_pb) v += patch_b[(size_t) e];
                o[e] = v;
            }
        }
    }, std::max<int64_t>(1, 65536 / std::max<int64_t>(1, E * K)));
    cols = vecf();

    // 3. Optional learned position embeddings (bilinear resize to gx x gy, merge order)
    if (!pos_embd.empty() && hp.n_pos_side > 0) {
        prepare_pos(gx, gy);
        for (int64_t i = 0; i < N * E; ++i) {
            cur[(size_t) i] += pe[(size_t) i];
        }
    }

    auto apply_norm = [&](const float * x, float * y, const vecf & nw, const vecf & nb) {
        if (hp.use_rms_norm) {
            tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
                for (int64_t t = t0; t < t1; ++t) {
                    rms_norm_row(x + t * E, y + t * E, E, hp.eps, ptr_or_null(nw));
                }
            });
        } else {
            norm_rows(x, y, N, nw, nb);
        }
    };

    if (!pre_ln_w.empty() || !pre_ln_b.empty()) {
        apply_norm(cur.data(), cur.data(), pre_ln_w, pre_ln_b);
    }

    // 4. Optional 2D vision RoPE cache
    const bool is_pixtral = hp.is_pixtral();
    vecf rope;
    if (hp.use_2d_rope) {
        rope.resize((size_t) (N * d_head));
        if (is_pixtral) {
            const int64_t half_d = d_head / 2;
            const int64_t n_h    = (half_d + 1) / 2;
            const int64_t n_w    = half_d / 2;
            std::vector<double> inv_freq((size_t) half_d);
            const double theta = (hp.rope_theta > 0.0f) ? (double) hp.rope_theta : 10000.0;
            for (int64_t j = 0; j < half_d; ++j) {
                inv_freq[(size_t) j] = 1.0 / std::pow(theta, (double) (2 * j) / (double) d_head);
            }
            tp.parallel_for(gy, [&](int64_t y0, int64_t y1) {
                for (int64_t py = y0; py < y1; ++py) {
                    for (int32_t px = 0; px < gx; ++px) {
                        const int64_t i = vision_patch_index(px, (int32_t) py, gx);
                        float * dst = rope.data() + i * d_head;
                        for (int64_t j = 0; j < n_h; ++j) {
                            const double a = (double) py * inv_freq[(size_t) (2 * j)];
                            dst[2 * j + 0] = (float) std::cos(a);
                            dst[2 * j + 1] = (float) std::sin(a);
                        }
                        for (int64_t j = 0; j < n_w; ++j) {
                            const double a = (double) px * inv_freq[(size_t) (2 * j + 1)];
                            dst[2 * (n_h + j) + 0] = (float) std::cos(a);
                            dst[2 * (n_h + j) + 1] = (float) std::sin(a);
                        }
                    }
                }
            });
        } else {
            tp.parallel_for(gy, [&](int64_t y0, int64_t y1) {
                for (int64_t py = y0; py < y1; ++py) {
                    for (int32_t px = 0; px < gx; ++px) {
                        const int64_t i = vision_patch_index(px, (int32_t) py, gx);
                        vision_rope_cache((int32_t) py, px, (int32_t) d_head, rope.data() + i * d_head);
                    }
                }
            });
        }
    }

    // 5. ViT blocks
    vecf ln((size_t) (N * E));
    vecf q((size_t) (N * E)), k((size_t) (N * E)), v((size_t) (N * E));
    vecf qkv;
    vecf kt((size_t) (E * N)), vt((size_t) (E * N));
    vecf att((size_t) (N * E)), tmp((size_t) (N * E)), up((size_t) (N * F)), gate;
    const float   scale = 1.0f / std::sqrt((float) d_head);
    const int64_t half  = d_head / 2;

    for (int il = 0; il < (int) layers.size(); ++il) {
        const layer & L = layers[(size_t) il];
        apply_norm(cur.data(), ln.data(), L.ln1_w, L.ln1_b);
        if (L.split_qkv) {
            matmul(L.q, ln.data(), N, q.data());
            add_bias(q.data(), N, E, L.q_b);
            matmul(L.k, ln.data(), N, k.data());
            add_bias(k.data(), N, E, L.k_b);
            matmul(L.v, ln.data(), N, v.data());
            add_bias(v.data(), N, E, L.v_b);
        } else {
            qkv.resize((size_t) (N * 3 * E));
            matmul(L.qkv, ln.data(), N, qkv.data());
            add_bias(qkv.data(), N, 3 * E, L.qkv_b);
            for (int64_t t = 0; t < N; ++t) {
                std::memcpy(q.data() + t * E, qkv.data() + t * 3 * E + 0 * E, (size_t) E * sizeof(float));
                std::memcpy(k.data() + t * E, qkv.data() + t * 3 * E + 1 * E, (size_t) E * sizeof(float));
                std::memcpy(v.data() + t * E, qkv.data() + t * 3 * E + 2 * E, (size_t) E * sizeof(float));
            }
        }
        if (hp.use_2d_rope) {
            tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
                for (int64_t t = t0; t < t1; ++t) {
                    const float * c = rope.data() + t * d_head;
                    for (int64_t h = 0; h < n_head; ++h) {
                        float * qh = q.data() + t * E + h * d_head;
                        float * kh = k.data() + t * E + h * d_head;
                        if (is_pixtral) {
                            for (int64_t ic = 0; ic < half; ++ic) {
                                const float cs = c[2 * ic + 0], sn = c[2 * ic + 1];
                                const float q0 = qh[2 * ic + 0], q1 = qh[2 * ic + 1];
                                qh[2 * ic + 0] = q0 * cs - q1 * sn;
                                qh[2 * ic + 1] = q0 * sn + q1 * cs;
                                const float k0 = kh[2 * ic + 0], k1 = kh[2 * ic + 1];
                                kh[2 * ic + 0] = k0 * cs - k1 * sn;
                                kh[2 * ic + 1] = k0 * sn + k1 * cs;
                            }
                        } else {
                            for (int64_t ic = 0; ic < half; ++ic) {
                                const float cs = c[2 * ic + 0], sn = c[2 * ic + 1];
                                const float q0 = qh[ic], q1 = qh[ic + half];
                                qh[ic]        = q0 * cs - q1 * sn;
                                qh[ic + half] = q0 * sn + q1 * cs;
                                const float k0 = kh[ic], k1 = kh[ic + half];
                                kh[ic]        = k0 * cs - k1 * sn;
                                kh[ic + half] = k0 * sn + k1 * cs;
                            }
                        }
                    }
                }
            });
        }
        tp.parallel_for(2 * E, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const bool    is_v = a >= E;
                const int64_t c    = is_v ? a - E : a;
                const float * src  = (is_v ? v.data() : k.data()) + c;
                float *       dst  = (is_v ? vt.data() : kt.data()) + c * N;
                for (int64_t j = 0; j < N; ++j) dst[j] = src[j * E];
            }
        });
        constexpr int64_t QT      = 8;
        const int64_t     n_tiles = (N + QT - 1) / QT;
        tp.parallel_for(n_head * n_tiles, [&](int64_t a0, int64_t a1) {
            vecf p((size_t) (QT * N));
            for (int64_t a = a0; a < a1; ++a) {
                const int64_t h  = a / n_tiles;
                const int64_t q0 = (a % n_tiles) * QT;
                const int64_t nq = std::min(QT, N - q0);
                const float * kh = kt.data() + h * d_head * N;
                const float * vh = vt.data() + h * d_head * N;
                for (int64_t i = 0; i < nq; ++i) {
                    const float * qr = q.data() + (q0 + i) * E + h * d_head;
                    float *       pr = p.data() + i * N;
                    for (int64_t j = 0; j < N; ++j) {
                        float sum = 0.0f;
                        for (int64_t d = 0; d < d_head; ++d) sum += qr[d] * kh[d * N + j];
                        pr[j] = sum;
                    }
                    softmax_row(pr, N, scale);
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    const float * vr = vh + d * N;
                    for (int64_t i = 0; i < nq; ++i) {
                        att[(size_t) ((q0 + i) * E + h * d_head + d)] = dot(vr, p.data() + i * N, N);
                    }
                }
            }
        }, std::max<int64_t>(1, 2048 / std::max<int64_t>(1, N)));

        matmul(L.o, att.data(), N, tmp.data());
        add_bias(tmp.data(), N, E, L.o_b);
        if (!L.ls1_w.empty()) {
            for (int64_t t = 0; t < N; ++t) {
                for (int64_t e = 0; e < E; ++e) tmp[(size_t) (t * E + e)] *= L.ls1_w[(size_t) e];
            }
        }
        for (int64_t i = 0; i < N * E; ++i) cur[(size_t) i] += tmp[(size_t) i];

        apply_norm(cur.data(), ln.data(), L.ln2_w, L.ln2_b);
        if (L.has_gate) {
            gate.resize((size_t) (N * F));
            matmul(L.gate, ln.data(), N, gate.data());
            add_bias(gate.data(), N, F, L.gate_b);
            matmul(L.up, ln.data(), N, up.data());
            add_bias(up.data(), N, F, L.up_b);
            for (int64_t i = 0; i < N * F; ++i) {
                const float g = gate[(size_t) i];
                const float s = g / (1.0f + std::exp(-g));
                up[(size_t) i] = s * up[(size_t) i];
            }
        } else {
            matmul(L.up, ln.data(), N, up.data());
            add_bias(up.data(), N, F, L.up_b);
            tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
                float * p = up.data() + t0 * F;
                const int64_t cnt = (t1 - t0) * F;
                for (int64_t i = 0; i < cnt; ++i) p[i] = gelu_tanh(p[i]);
            });
        }
        matmul(L.down, up.data(), N, tmp.data());
        add_bias(tmp.data(), N, E, L.down_b);
        if (!L.ls2_w.empty()) {
            for (int64_t t = 0; t < N; ++t) {
                for (int64_t e = 0; e < E; ++e) tmp[(size_t) (t * E + e)] *= L.ls2_w[(size_t) e];
            }
        }
        for (int64_t i = 0; i < N * E; ++i) cur[(size_t) i] += tmp[(size_t) i];
    }

    // 6. Post-norm + 2x2 merger + 2-layer MLP adapter
    if (!mm_pre_norm_w.empty()) {
        tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                rms_norm_row(cur.data() + t * E, cur.data() + t * E, E, hp.eps, mm_pre_norm_w.data());
            }
        });
    } else if (!post_ln_w.empty() || !post_ln_b.empty()) {
        norm_rows(cur.data(), cur.data(), N, post_ln_w, post_ln_b);
    }

    vecf merged;
    const float * mm0_in = cur.data();
    if (has_patch_merger) {
        merged.resize((size_t) (R * E));
        if (is_pixtral) {
            // Channel-major 2x2 spatial unfold matching Mistral PatchMerger: [R, 4, E] -> [R, E, 4].
            vecf unfolded((size_t) (R * 4 * E));
            for (int64_t b = 0; b < R; ++b) {
                const float * src = cur.data() + b * 4 * E;
                float *       dst = unfolded.data() + b * 4 * E;
                for (int64_t e = 0; e < E; ++e) {
                    dst[4 * e + 0] = src[0 * E + e];
                    dst[4 * e + 1] = src[1 * E + e];
                    dst[4 * e + 2] = src[2 * E + e];
                    dst[4 * e + 3] = src[3 * E + e];
                }
            }
            matmul(patch_merger, unfolded.data(), R, merged.data());
        } else {
            matmul(patch_merger, cur.data(), R, merged.data());
        }
        mm0_in = merged.data();
    }

    const int64_t Hm = mm0.n_out;
    const int64_t O  = mm2.n_out;
    vecf hid((size_t) (R * Hm));
    matmul(mm0, mm0_in, R, hid.data());
    add_bias(hid.data(), R, Hm, mm0_b);
    tp.parallel_for(R, [&](int64_t t0, int64_t t1) {
        float * p = hid.data() + t0 * Hm;
        const int64_t cnt = (t1 - t0) * Hm;
        for (int64_t i = 0; i < cnt; ++i) {
            p[i] = hp.use_erf_gelu ? gelu_erf_f32(p[i]) : gelu_tanh(p[i]);
        }
    });

    vision_output out;
    out.width  = W;
    out.height = H;
    out.nx     = nx;
    out.ny     = ny;
    out.n_embd = (int32_t) O;
    out.p0     = p0;
    out.n_pos  = is_pixtral ? (int32_t) R : vision_text_advance(nx, ny);
    out.embd.resize((size_t) (R * O));
    matmul(mm2, hid.data(), R, out.embd.data());
    add_bias(out.embd.data(), R, O, mm2_b);

    out.pos.resize((size_t) (R * 4));
    if (is_pixtral) {
        for (int64_t i = 0; i < R; ++i) {
            out.pos[(size_t) (4 * i + 0)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 1)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 2)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 3)] = 0;
        }
    } else {
        vision_text_positions(nx, ny, p0, out.pos.data());
    }
    return out;
}

vision_output vision_tower::impl::run_hy4_flash(const rgb_image & img, int32_t p0) {
    const int32_t W  = img.width;
    const int32_t H  = img.height;
    const int32_t gw = (int32_t) (W / ps);
    const int32_t gh = (int32_t) (H / ps);
    const int32_t ow = gw / 2;
    const int32_t oh = gh / 2;
    const int64_t N  = (int64_t) gw * gh;
    const int64_t NB = (int64_t) ow * oh;
    const int64_t R  = (int64_t) (ow + 1) * oh;

    // 1. Raster-order normalized patches: [N][3 * ps * ps]
    vecf px((size_t) (N * K));
    tp.parallel_for(gh, [&](int64_t y0, int64_t y1) {
        for (int64_t py = y0; py < y1; ++py) {
            for (int32_t pxx = 0; pxx < gw; ++pxx) {
                float * dst = px.data() + (py * gw + pxx) * K;
                for (int64_t c = 0; c < 3; ++c) {
                    const float mean = hp.image_mean[c];
                    const float stdv = hp.image_std[c];
                    for (int64_t y = 0; y < ps; ++y) {
                        for (int64_t x = 0; x < ps; ++x) {
                            const size_t idx = ((size_t) (py * ps + y) * (size_t) W + (size_t) (pxx * ps + x)) * 3 + (size_t) c;
                            const float v = (float) img.rgb[idx] * (1.0f / 255.0f);
                            dst[(c * ps + y) * ps + x] = (v - mean) / stdv;
                        }
                    }
                }
            }
        }
    });

    // 2. Resample position table [grid x grid][E] -> [gh x gw][E] matching hy4_vision.cu
    vecf cur((size_t) (N * E));
    {
        const int32_t grid = (int32_t) hp.n_pos_side;
        const float   sx   = ((float) gw + 0.1f) / (float) grid;
        const float   sy   = ((float) gh + 0.1f) / (float) grid;
        tp.parallel_for(gh, [&](int64_t r0, int64_t r1) {
            for (int64_t y = r0; y < r1; ++y) {
                const float fy = ((float) y + 0.5f) / sy - 0.5f;
                int32_t y0 = (int32_t) std::floor(fy);
                const int32_t y1 = std::clamp(y0 + 1, 0, grid - 1);
                y0 = std::clamp(y0, 0, grid - 1);
                const float wy1 = std::clamp(fy - (float) y0, 0.0f, 1.0f), wy0 = 1.0f - wy1;
                for (int32_t x = 0; x < gw; ++x) {
                    const float fx = ((float) x + 0.5f) / sx - 0.5f;
                    int32_t x0 = (int32_t) std::floor(fx);
                    const int32_t x1 = std::clamp(x0 + 1, 0, grid - 1);
                    x0 = std::clamp(x0, 0, grid - 1);
                    const float wx1 = std::clamp(fx - (float) x0, 0.0f, 1.0f), wx0 = 1.0f - wx1;
                    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
                    const float * s00 = pos_embd.data() + ((int64_t) y0 * grid + x0) * E;
                    const float * s01 = pos_embd.data() + ((int64_t) y0 * grid + x1) * E;
                    const float * s10 = pos_embd.data() + ((int64_t) y1 * grid + x0) * E;
                    const float * s11 = pos_embd.data() + ((int64_t) y1 * grid + x1) * E;
                    float *       dst = cur.data() + (y * gw + x) * E;
                    for (int64_t e = 0; e < E; ++e) {
                        dst[e] = w00 * s00[e] + w01 * s01[e] + w10 * s10[e] + w11 * s11[e];
                    }
                }
            }
        });
    }

    // 3. Patch embedding + bias added onto resampled position embeddings
    tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float *       o = cur.data() + t * E;
            const float * p = px.data() + t * K;
            for (int64_t e = 0; e < E; ++e) {
                o[e] += dot(p, patch_w0.data() + e * K, K) + patch_b[(size_t) e];
            }
        }
    }, std::max<int64_t>(1, 65536 / std::max<int64_t>(1, E * K)));
    px = vecf();
    emit("inp_pos_emb", -1, cur.data(), E, N);

    // 4. SigLIP ViT blocks (no RoPE, separate Q/K/V, tanh GELU)
    vecf ln((size_t) (N * E));
    vecf q((size_t) (N * E)), k((size_t) (N * E)), v((size_t) (N * E));
    vecf kt((size_t) (E * N)), vt((size_t) (E * N));
    vecf att((size_t) (N * E)), tmp((size_t) (N * E)), up((size_t) (N * F));
    const float scale = 1.0f / std::sqrt((float) d_head);

    for (int il = 0; il < (int) layers.size(); ++il) {
        const layer & L = layers[(size_t) il];
        norm_rows(cur.data(), ln.data(), N, L.ln1_w, L.ln1_b);
        matmul(L.q, ln.data(), N, q.data());
        add_bias(q.data(), N, E, L.q_b);
        matmul(L.k, ln.data(), N, k.data());
        add_bias(k.data(), N, E, L.k_b);
        matmul(L.v, ln.data(), N, v.data());
        add_bias(v.data(), N, E, L.v_b);

        tp.parallel_for(2 * E, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const bool    is_v = a >= E;
                const int64_t c    = is_v ? a - E : a;
                const float * src  = (is_v ? v.data() : k.data()) + c;
                float *       dst  = (is_v ? vt.data() : kt.data()) + c * N;
                for (int64_t j = 0; j < N; ++j) {
                    dst[j] = src[j * E];
                }
            }
        });

        constexpr int64_t QT      = 8;
        const int64_t     n_tiles = (N + QT - 1) / QT;
        tp.parallel_for(n_head * n_tiles, [&](int64_t a0, int64_t a1) {
            vecf p((size_t) (QT * N));
            for (int64_t a = a0; a < a1; ++a) {
                const int64_t h  = a / n_tiles;
                const int64_t q0 = (a % n_tiles) * QT;
                const int64_t nq = std::min(QT, N - q0);
                const float * kh = kt.data() + h * d_head * N;
                const float * vh = vt.data() + h * d_head * N;
                for (int64_t i = 0; i < nq; ++i) {
                    const float * qr = q.data() + (q0 + i) * E + h * d_head;
                    float *       pr = p.data() + i * N;
                    for (int64_t j = 0; j < N; ++j) {
                        float sum = 0.0f;
                        for (int64_t d = 0; d < d_head; ++d) {
                            sum += qr[d] * kh[d * N + j];
                        }
                        pr[j] = sum;
                    }
                    softmax_row(pr, N, scale);
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    const float * vr = vh + d * N;
                    for (int64_t i = 0; i < nq; ++i) {
                        att[(size_t) ((q0 + i) * E + h * d_head + d)] = dot(vr, p.data() + i * N, N);
                    }
                }
            }
        }, std::max<int64_t>(1, 2048 / std::max<int64_t>(1, N)));

        matmul(L.o, att.data(), N, tmp.data());
        add_bias(tmp.data(), N, E, L.o_b);
        for (int64_t i = 0; i < N * E; ++i) cur[(size_t) i] += tmp[(size_t) i];

        norm_rows(cur.data(), ln.data(), N, L.ln2_w, L.ln2_b);
        matmul(L.up, ln.data(), N, up.data());
        add_bias(up.data(), N, F, L.up_b);
        tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
            float * p = up.data() + t0 * F;
            const int64_t cnt = (t1 - t0) * F;
            for (int64_t i = 0; i < cnt; ++i) p[i] = gelu_tanh(p[i]);
        });
        matmul(L.down, up.data(), N, tmp.data());
        add_bias(tmp.data(), N, E, L.down_b);
        for (int64_t i = 0; i < N * E; ++i) cur[(size_t) i] += tmp[(size_t) i];
        emit("layer_out", il, cur.data(), E, N);
    }
    q = vecf(); k = vecf(); v = vecf(); kt = vecf(); vt = vecf(); att = vecf(); tmp = vecf(); up = vecf(); ln = vecf();

    // 5. Projector: RMSNorm -> 2x2 strided conv gather [ic*4 + ky*2 + kx] -> mm.0 -> exact GELU -> mm.2 -> place rows + newline
    tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            rms_norm_row(cur.data() + t * E, cur.data() + t * E, E, hp.eps, ptr_or_null(mm_pre_norm_w));
        }
    });
    const int64_t M4 = 4 * E;
    vecf merged((size_t) (NB * M4));
    tp.parallel_for(NB, [&](int64_t b0, int64_t b1) {
        for (int64_t b = b0; b < b1; ++b) {
            const int64_t by = b / ow, bx = b % ow;
            float * dst = merged.data() + b * M4;
            for (int64_t i = 0; i < M4; ++i) {
                const int64_t ic = i >> 2, ky = (i >> 1) & 1, kx = i & 1;
                dst[i] = cur[(size_t) (((2 * by + ky) * gw + (2 * bx + kx)) * E + ic)];
            }
        }
    });
    cur = vecf();

    const int64_t Hm = mm0.n_out;
    const int64_t O  = mm2.n_out;
    vecf hid((size_t) (NB * Hm));
    matmul(mm0, merged.data(), NB, hid.data());
    add_bias(hid.data(), NB, Hm, mm0_b);
    tp.parallel_for(NB, [&](int64_t b0, int64_t b1) {
        float * p = hid.data() + b0 * Hm;
        const int64_t cnt = (b1 - b0) * Hm;
        for (int64_t i = 0; i < cnt; ++i) p[i] = gelu_erf_f32(p[i]);
    });
    vecf proj((size_t) (NB * O));
    matmul(mm2, hid.data(), NB, proj.data());
    add_bias(proj.data(), NB, O, mm2_b);

    vision_output out;
    out.width  = W;
    out.height = H;
    out.nx     = ow + 1;
    out.ny     = oh;
    out.n_embd = (int32_t) O;
    out.p0     = p0;
    out.n_pos  = (int32_t) R;
    out.embd.resize((size_t) (R * O));
    for (int32_t by = 0; by < oh; ++by) {
        for (int32_t bx = 0; bx <= ow; ++bx) {
            const int64_t r = (int64_t) by * (ow + 1) + bx;
            float * dst = out.embd.data() + r * O;
            if (bx == ow) {
                std::memcpy(dst, image_newline.data(), (size_t) O * sizeof(float));
            } else {
                std::memcpy(dst, proj.data() + ((int64_t) by * ow + bx) * O, (size_t) O * sizeof(float));
            }
        }
    }
    emit("embeddings", -1, out.embd.data(), O, R);

    out.pos.resize((size_t) (R * 4));
    for (int64_t i = 0; i < R; ++i) {
        out.pos[(size_t) (4 * i + 0)] = p0 + (int32_t) i;
        out.pos[(size_t) (4 * i + 1)] = p0 + (int32_t) i;
        out.pos[(size_t) (4 * i + 2)] = p0 + (int32_t) i;
        out.pos[(size_t) (4 * i + 3)] = 0;
    }
    return out;
}

vision_output vision_tower::impl::run(const rgb_image & f0, const rgb_image & f1, bool video, int32_t p0) {
    const int32_t W  = f0.width;
    const int32_t H  = f0.height;
    const int32_t gx = (int32_t) (W / ps);  // patches across and down
    const int32_t gy = (int32_t) (H / ps);
    const int32_t nx = gx / 2;  // rows across and down
    const int32_t ny = gy / 2;
    const int64_t N  = (int64_t) gx * gy;
    const int64_t R  = (int64_t) nx * ny;
    const int     n_frames = video ? 2 : 1;

    // --- pixels: (v / 255 - mean) / std, planar [W, H, 3] per frame (inp_raw) ----------------------------------------
    const int64_t WH = (int64_t) W * H;
    vecf          pix((size_t) (WH * 3 * n_frames));
    for (int fr = 0; fr < n_frames; ++fr) {
        const rgb_image & img  = fr == 0 ? f0 : f1;
        float *           base = pix.data() + (int64_t) fr * 3 * WH;
        for (int64_t i = 0; i < WH; ++i) {
            for (int c = 0; c < 3; ++c) {
                const float v   = (float) img.rgb[(size_t) (3 * i + c)] / 255.0f;
                base[c * WH + i] = (v - hp.image_mean[c]) / hp.image_std[c];
            }
        }
    }
    emit("inp_raw", -1, pix.data(), W, H, 3, n_frames);

    // --- patch embedding: im2col rows (merge order) times the two temporal kernels ---------------------------------
    std::vector<vecf> cols((size_t) n_frames, vecf((size_t) (N * K)));
    for (int fr = 0; fr < n_frames; ++fr) {
        const float * base = pix.data() + (int64_t) fr * 3 * WH;
        float *       out  = cols[(size_t) fr].data();
        tp.parallel_for(gy, [&](int64_t y0, int64_t y1) {
            for (int64_t py = y0; py < y1; ++py) {
                for (int32_t px = 0; px < gx; ++px) {
                    float * row = out + vision_patch_index(px, (int32_t) py, gx) * K;
                    for (int64_t c = 0; c < 3; ++c) {
                        for (int64_t kh = 0; kh < ps; ++kh) {
                            const float * src = base + c * WH + (py * ps + kh) * W + (int64_t) px * ps;
                            float *       dst = row + (c * ps + kh) * ps;
                            for (int64_t kw = 0; kw < ps; ++kw) {
                                dst[kw] = round_pixels ? fp16_to_fp32(fp32_to_fp16(src[kw])) : src[kw];
                            }
                        }
                    }
                }
            }
        });
    }
    vecf cur((size_t) (N * E));
    {
        const float * c0 = cols[0].data();
        const float * c1 = cols[(size_t) (n_frames - 1)].data();
        tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float * o = cur.data() + t * E;
                for (int64_t e = 0; e < E; ++e) {
                    const float a = dot(c0 + t * K, patch_w0.data() + e * K, K);
                    const float b = dot(c1 + t * K, patch_w1.data() + e * K, K);
                    o[e]          = (a + b) + patch_b[(size_t) e];
                }
            }
        }, std::max<int64_t>(1, 65536 / std::max<int64_t>(1, 2 * E * K)));
    }
    cols.clear();
    emit("patch_bias", -1, cur.data(), E, N);

    prepare_pos(gx, gy);
    for (int64_t i = 0; i < N * E; ++i) {
        cur[(size_t) i] = cur[(size_t) i] + pe[(size_t) i];
    }
    emit("inp_pos_emb", -1, cur.data(), E, N);

    if (!pre_ln_w.empty() || !pre_ln_b.empty()) {
        norm_rows(cur.data(), cur.data(), N, pre_ln_w, pre_ln_b);
    }

    // --- rotary tables: one per patch, positions (y, x) of the patch in merge order ------------------------------------
    vecf rope((size_t) (N * d_head));
    tp.parallel_for(gy, [&](int64_t y0, int64_t y1) {
        for (int64_t py = y0; py < y1; ++py) {
            for (int32_t px = 0; px < gx; ++px) {
                const int64_t i = vision_patch_index(px, (int32_t) py, gx);
                vision_rope_cache((int32_t) py, px, (int32_t) d_head, rope.data() + i * d_head);
            }
        }
    });

    // --- the blocks ------------------------------------------------------------------------------------------------------
    vecf          ln((size_t) (N * E));
    vecf          qkv((size_t) (N * 3 * E));
    vecf          att((size_t) (N * E));
    vecf          tmp((size_t) (N * E));
    vecf          up((size_t) (N * F));
    vecf          kt, vt;
    vecf          scratch;
    const int64_t E3    = 3 * E;
    const int64_t half  = d_head / 2;
    const float   scale = 1.0f / std::sqrt((float) d_head);

    auto emit_part = [&](const char * name, int il, int64_t off) {
        if (!dump) {
            return;
        }
        scratch.resize((size_t) (N * E));
        for (int64_t t = 0; t < N; ++t) {
            std::memcpy(scratch.data() + t * E, qkv.data() + t * E3 + off, sizeof(float) * (size_t) E);
        }
        emit(name, il, scratch.data(), d_head, n_head, N);
    };

    for (int il = 0; il < (int) layers.size(); ++il) {
        const layer & L = layers[(size_t) il];

        norm_rows(cur.data(), ln.data(), N, L.ln1_w, L.ln1_b);
        emit("ln1", il, ln.data(), E, N);

        matmul(L.qkv, ln.data(), N, qkv.data());
        add_bias(qkv.data(), N, E3, L.qkv_b);
        emit_part("Qcur", il, 0);
        emit_part("Kcur", il, E);
        emit_part("Vcur", il, 2 * E);

        // vision M-RoPE on q and k: the pair (i, i + d_head/2) of every head
        tp.parallel_for(N, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                const float * c = rope.data() + t * d_head;
                for (int64_t part = 0; part < 2; ++part) {
                    for (int64_t h = 0; h < n_head; ++h) {
                        float * x = qkv.data() + t * E3 + part * E + h * d_head;
                        for (int64_t ic = 0; ic < half; ++ic) {
                            const float cs = c[2 * ic + 0];
                            const float sn = c[2 * ic + 1];
                            const float x0 = x[ic];
                            const float x1 = x[ic + half];
                            x[ic]          = x0 * cs - x1 * sn;
                            x[ic + half]   = x0 * sn + x1 * cs;
                        }
                    }
                }
            }
        });
        emit_part("Qcur_rope", il, 0);
        emit_part("Kcur_rope", il, E);

        // attention over every patch: kq = k . q, softmax(kq * scale), kqv = v . p. K and V are transposed per head
        // (kt, vt: row h * d_head + d holds that element of every patch), so the products run along the patches. A task
        // takes QT queries of one head and walks the keys in blocks of KB, which stay in cache for those queries. Every
        // score is q[0] k[0] + q[1] k[1] + ... in that order and every output one dot() along the patches, so neither
        // the tiling nor the thread count changes a result.
        kt.resize((size_t) (E * N));
        vt.resize((size_t) (E * N));
        tp.parallel_for(2 * E, [&](int64_t a0, int64_t a1) {
            for (int64_t a = a0; a < a1; ++a) {
                const bool    is_v = a >= E;
                const int64_t c    = is_v ? a - E : a;  // head c / d_head, element c % d_head
                const float * src  = qkv.data() + (is_v ? 2 * E : E) + c;
                float *       dst  = (is_v ? vt.data() : kt.data()) + c * N;
                for (int64_t k = 0; k < N; ++k) {
                    dst[k] = src[k * E3];
                }
            }
        });
        constexpr int64_t QT      = 8;    // queries per task
        constexpr int64_t KB      = 512;  // keys per block
        const int64_t     n_tiles = (N + QT - 1) / QT;
        tp.parallel_for(n_head * n_tiles, [&](int64_t a0, int64_t a1) {
            vecf p((size_t) (QT * N));
            for (int64_t a = a0; a < a1; ++a) {
                const int64_t h  = a / n_tiles;
                const int64_t q0 = (a % n_tiles) * QT;
                const int64_t nq = std::min(QT, N - q0);
                const float * kh = kt.data() + h * d_head * N;
                const float * vh = vt.data() + h * d_head * N;
                for (int64_t k0 = 0; k0 < N; k0 += KB) {
                    const int64_t nk = std::min(KB, N - k0);
                    for (int64_t i = 0; i < nq; ++i) {
                        const float * qr = qkv.data() + (q0 + i) * E3 + h * d_head;
                        float *       pr = p.data() + i * N + k0;
                        int64_t       j  = 0;
                        for (; j + 16 <= nk; j += 16) {  // 16 keys at a time, in registers
                            float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                            for (int64_t d = 0; d < d_head; ++d) {
                                const float   qd = qr[d];
                                const float * kr = kh + d * N + k0 + j;
                                for (int l = 0; l < 16; ++l) {
                                    acc[l] += qd * kr[l];
                                }
                            }
                            std::memcpy(pr + j, acc, sizeof(acc));
                        }
                        for (; j < nk; ++j) {  // the same sums, one key at a time
                            float sum = 0.0f;
                            for (int64_t d = 0; d < d_head; ++d) {
                                sum += qr[d] * kh[d * N + k0 + j];
                            }
                            pr[j] = sum;
                        }
                    }
                }
                for (int64_t i = 0; i < nq; ++i) {
                    softmax_row(p.data() + i * N, N, scale);
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    const float * vr = vh + d * N;
                    for (int64_t i = 0; i < nq; ++i) {
                        att[(size_t) ((q0 + i) * E + h * d_head + d)] = dot(vr, p.data() + i * N, N);
                    }
                }
            }
        }, std::max<int64_t>(1, 2048 / std::max<int64_t>(1, N)));
        emit("kqv_out", il, att.data(), E, N);

        matmul(L.o, att.data(), N, tmp.data());
        add_bias(tmp.data(), N, E, L.o_b);
        emit("attn_out", il, tmp.data(), E, N);

        for (int64_t i = 0; i < N * E; ++i) {
            cur[(size_t) i] = tmp[(size_t) i] + cur[(size_t) i];
        }
        emit("ffn_inp", il, cur.data(), E, N);

        norm_rows(cur.data(), ln.data(), N, L.ln2_w, L.ln2_b);
        emit("ffn_inp_normed", il, ln.data(), E, N);

        matmul(L.up, ln.data(), N, up.data());
        emit("ffn_up", il, up.data(), F, N);
        if (!L.up_b.empty()) {
            add_bias(up.data(), N, F, L.up_b);
            emit("ffn_up_b", il, up.data(), F, N);
        }
        gelu_rows("ffn_gelu", il, up.data(), N, F);
        emit("ffn_gelu", il, up.data(), F, N);
        matmul(L.down, up.data(), N, tmp.data());
        if (!L.down_b.empty()) {
            emit("ffn_down", il, tmp.data(), E, N);
            add_bias(tmp.data(), N, E, L.down_b);
        }
        emit("ffn_out", il, tmp.data(), E, N);

        for (int64_t i = 0; i < N * E; ++i) {
            cur[(size_t) i] = cur[(size_t) i] + tmp[(size_t) i];
        }
        emit("layer_out", il, cur.data(), E, N);
    }
    qkv  = vecf();
    att  = vecf();
    up   = vecf();
    kt   = vecf();
    vt   = vecf();
    tmp  = vecf();
    ln   = vecf();
    rope = vecf();

    // --- the merger: LayerNorm per patch, four patches (one 2x2 window) per row, mm.0, GELU, mm.2 ----------------------
    if (!post_ln_w.empty() || !post_ln_b.empty()) {
        norm_rows(cur.data(), cur.data(), N, post_ln_w, post_ln_b);
        emit(post_ln_b.empty() ? "norm_w" : "norm_b", (int) layers.size(), cur.data(), E, N);
    }
    const int64_t Hm = mm0.n_out;
    const int64_t O  = mm2.n_out;
    vecf          hid((size_t) (R * Hm));
    matmul(mm0, cur.data(), R, hid.data());
    emit("ffn_up", -1, hid.data(), Hm, R);
    add_bias(hid.data(), R, Hm, mm0_b);
    emit("ffn_up_b", -1, hid.data(), Hm, R);
    gelu_rows("ffn_gelu", -1, hid.data(), R, Hm);
    emit("ffn_gelu", -1, hid.data(), Hm, R);

    vision_output out;
    out.width  = W;
    out.height = H;
    out.nx     = nx;
    out.ny     = ny;
    out.n_embd = (int32_t) O;
    out.p0     = p0;
    out.n_pos  = vision_text_advance(nx, ny);
    out.embd.resize((size_t) (R * O));
    matmul(mm2, hid.data(), R, out.embd.data());
    emit("ffn_down", -1, out.embd.data(), O, R);
    add_bias(out.embd.data(), R, O, mm2_b);
    emit("embeddings", -1, out.embd.data(), O, R);

    out.pos.resize((size_t) (R * 4));
    vision_text_positions(nx, ny, p0, out.pos.data());
    return out;
}

vision_tower::vision_tower(const mmproj & mp, const vision_options & opt) : p_(new impl(mp, opt)) {
    impl &                 s  = *p_;
    const mmproj_hparams & hp = s.hp;
    const mmproj_tensors & w  = mp.w();

    s.E      = hp.n_embd;
    s.F      = hp.n_ff;
    s.n_head = hp.n_head;
    s.d_head = hp.d_head;
    s.ps     = hp.patch_size;
    s.K      = 3 * s.ps * s.ps;
    if (s.d_head < 4 || s.d_head % 2 != 0 || s.n_head * s.d_head != s.E || hp.n_merge != 2) {
        throw error(fmt("vision tower: unsupported geometry (%lld heads of %lld, width %lld, merge %u)",
                        (long long) s.n_head, (long long) s.d_head, (long long) s.E, hp.n_merge));
    }

    s.is_hy4_flash     = hp.is_hy4_flash();
    s.is_qwen3vl       = hp.is_qwen3vl();
    s.has_patch_merger = (w.patch_merger_w != nullptr);
    s.patch_w0      = decode(w.patch_w0);
    s.patch_w1      = decode(w.patch_w1);
    s.patch_b       = decode(w.patch_b);
    s.pos_embd      = decode(w.pos_embd);
    s.pre_ln_w      = decode(w.pre_ln_w);
    s.pre_ln_b      = decode(w.pre_ln_b);
    s.post_ln_w     = decode(w.post_ln_w);
    s.post_ln_b     = decode(w.post_ln_b);
    s.mm_pre_norm_w = decode(w.mm_pre_norm_w);
    s.image_newline = decode(w.image_newline);
    s.round_pixels  = s.is_qwen3vl && opt.ggml_rounding && w.patch_w0->type != T_BF16;

    s.layers.resize(w.layers.size());
    for (size_t il = 0; il < w.layers.size(); ++il) {
        const mmproj_layer & src = w.layers[il];
        impl::layer &        L   = s.layers[il];
        L.ln1_w     = decode(src.ln1_w);
        L.ln1_b     = decode(src.ln1_b);
        L.split_qkv = (src.q_w != nullptr);
        if (L.split_qkv) {
            L.q   = view_of(src.q_w);
            L.q_b = decode(src.q_b);
            L.k   = view_of(src.k_w);
            L.k_b = decode(src.k_b);
            L.v   = view_of(src.v_w);
            L.v_b = decode(src.v_b);
        } else {
            L.qkv   = view_of(src.qkv_w);
            L.qkv_b = decode(src.qkv_b);
        }
        L.o        = view_of(src.o_w);
        L.o_b      = decode(src.o_b);
        L.ls1_w    = decode(src.ls1_w);
        L.ln2_w    = decode(src.ln2_w);
        L.ln2_b    = decode(src.ln2_b);
        L.has_gate = (src.gate_w != nullptr);
        if (L.has_gate) {
            L.gate   = view_of(src.gate_w);
            L.gate_b = decode(src.gate_b);
        }
        L.up     = view_of(src.up_w);
        L.up_b   = decode(src.up_b);
        L.down   = view_of(src.down_w);
        L.down_b = decode(src.down_b);
        L.ls2_w  = decode(src.ls2_w);
    }
    if (s.has_patch_merger) {
        s.patch_merger = view_of(w.patch_merger_w);
    }
    if (s.is_hy4_flash) {
        s.mm0 = view_of_2d(w.mm0_w, 4 * s.E, (int64_t) hp.n_mm_hidden);
        s.mm2 = view_of_2d(w.mm2_w, (int64_t) hp.n_mm_hidden, (int64_t) hp.n_out);
    } else {
        s.mm0 = view_of(w.mm0_w);
        s.mm2 = view_of(w.mm2_w);
    }
    s.mm0_b = decode(w.mm0_b);
    s.mm2_b = decode(w.mm2_b);
}

vision_tower::~vision_tower() = default;

const mmproj & vision_tower::proj() const {
    return p_->mp;
}

int vision_tower::n_threads() const {
    return p_->tp.size();
}

int32_t vision_tower::factor() const {
    return (int32_t) p_->hp.factor();
}

int32_t vision_tower::min_pixels() const {
    return p_->hp.image_min_pixels;
}

int32_t vision_tower::max_pixels() const {
    return p_->hp.image_max_pixels;
}

int64_t vision_tower::max_rows() const {
    const int64_t f = factor();
    return std::max<int64_t>(16384, 4 * ((int64_t) max_pixels() / (f * f)));
}

image_size vision_tower::target_size(int32_t width, int32_t height) const {
    return vision_smart_resize(width, height, factor(), min_pixels(), max_pixels());
}

rgb_image vision_tower::prepare(const rgb_image & picture) const {
    const image_size t = target_size(picture.width, picture.height);
    if (t.width <= 0 || t.height <= 0) {
        throw error(fmt("picture of %dx%d pixels cannot be sized", picture.width, picture.height));
    }
    return vision_resize_bicubic(picture, t.width, t.height);
}

int64_t vision_tower::n_rows(int32_t width, int32_t height) const {
    const int32_t f = factor();
    if (width <= 0 || height <= 0 || width % f != 0 || height % f != 0) {
        return 0;
    }
    if (p_->is_hy4_flash) {
        return (int64_t) (height / f) * ((int64_t) (width / f) + 1);
    }
    return (int64_t) (width / f) * (height / f);
}

namespace {

void check_picture(const vision_tower & tw, const rgb_image & p, const char * what) {
    const int32_t f = tw.factor();
    if (p.width <= 0 || p.height <= 0 || p.width % f != 0 || p.height % f != 0) {
        throw error(fmt("%s of %dx%d pixels: the sides must be positive multiples of %d (patch x merge); resize it "
                        "first",
                        what, p.width, p.height, f));
    }
    if (p.rgb.size() != (size_t) p.width * (size_t) p.height * 3) {
        throw error(fmt("%s of %dx%d pixels has %zu bytes, not %zu", what, p.width, p.height, p.rgb.size(),
                        (size_t) p.width * (size_t) p.height * 3));
    }
    const int64_t rows = tw.n_rows(p.width, p.height);
    if (rows > tw.max_rows()) {
        throw error(fmt("%s of %dx%d pixels makes %lld rows, more than the %lld this tower takes", what, p.width,
                        p.height, (long long) rows, (long long) tw.max_rows()));
    }
}

void check_p0(int32_t p0, int32_t nx, int32_t ny) {
    if (p0 < 0 || (int64_t) p0 + vision_text_advance(nx, ny) > INT32_MAX) {
        throw error(fmt("picture position %d is out of range", p0));
    }
}

}  // namespace

vision_output vision_tower::encode(const rgb_image & picture, int32_t p0) {
    check_picture(*this, picture, "picture");
    const int32_t f = factor();
    if (p_->is_hy4_flash) {
        const int64_t rows = n_rows(picture.width, picture.height);
        if (p0 < 0 || (int64_t) p0 + rows > INT32_MAX) {
            throw error(fmt("picture position %d is out of range", p0));
        }
        return p_->run_hy4_flash(picture, p0);
    }
    check_p0(p0, picture.width / f, picture.height / f);
    if (!p_->is_qwen3vl) {
        return p_->run_family(picture, p0);
    }
    return p_->run(picture, picture, false, p0);
}

vision_output vision_tower::encode_frames(const rgb_image & frame0, const rgb_image & frame1, int32_t p0) {
    if (p_->is_hy4_flash) {
        throw error("vision tower: hy_v4_flash encodes single still images (not temporal frame pairs)");
    }
    check_picture(*this, frame0, "frame");
    check_picture(*this, frame1, "frame");
    if (frame0.width != frame1.width || frame0.height != frame1.height) {
        throw error(fmt("the two frames differ in size (%dx%d, %dx%d)", frame0.width, frame0.height, frame1.width,
                        frame1.height));
    }
    const int32_t f = factor();
    check_p0(p0, frame0.width / f, frame0.height / f);
    return p_->run(frame0, frame1, true, p0);
}

void vision_tower::set_dump(vision_dump_fn fn) {
    p_->dump = std::move(fn);
}

void vision_tower::set_gelu_hook(vision_gelu_fn fn) {
    p_->gelu_hook = std::move(fn);
}

}  // namespace q4
