// Project Maya - nemochonk
//
// NemoChonk (Pixtral-style) vision tower: preprocessing (OpenCV INTER_AREA), MMI1 reader,
// CPU reference encoder (FP32), and dispatch to on-demand GPU encoder when available.
#include "nc_vision.h"

#include "nc_model.h"
#include "nc_quant.h"
#include "nc_threads.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define NC_VIS_HAVE_AVX2_DISPATCH 1
#endif

namespace nc {
namespace {

int32_t round_half_even(double x) {
    const double f = std::floor(x);
    const double d = x - f;
    if (d > 0.5) { return (int32_t) (f + 1.0); }
    if (d < 0.5) { return (int32_t) f; }
    const int64_t fi = (int64_t) f;
    return (int32_t) ((fi & 1) ? fi + 1 : fi);
}

inline float bf16_to_f32(uint16_t u) {
    const uint32_t bits = (uint32_t) u << 16;
    float v;
    std::memcpy(&v, &bits, 4);
    return v;
}

inline float siluf(float x) {
    if (x >= 0.0f) { return x / (1.0f + std::exp(-x)); }
    const float e = std::exp(x);
    return x * (e / (1.0f + e));
}

inline float gelu_tanhf(float x) {
    constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;
    return 0.5f * x * (1.0f + std::tanh(k_sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
}

inline float gelu_exactf(float x) {
    constexpr float k_inv_sqrt2 = 0.7071067811865475f;
    return 0.5f * x * (1.0f + std::erff(x * k_inv_sqrt2));
}

void rms_norm_rows(thread_pool & tp, const float * x, const float * w, int64_t n_rows, int64_t dim, float eps,
                   float * y) {
    tp.parallel_for(n_rows, [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const float * xr = x + r * dim;
            float *       yr = y + r * dim;
            double sum = 0.0;
            for (int64_t i = 0; i < dim; ++i) { sum += (double) xr[i] * (double) xr[i]; }
            const float inv = 1.0f / std::sqrt((float) (sum / (double) dim) + eps);
            for (int64_t i = 0; i < dim; ++i) { yr[i] = (xr[i] * inv) * w[i]; }
        }
    }, 1);
}

inline void check_vision_cancel(const vision_hooks * hooks) {
    if (hooks && hooks->cancel && hooks->cancel()) {
        throw vision_cancelled();
    }
}

#ifdef NC_VIS_HAVE_AVX2_DISPATCH
__attribute__((target("avx2,fma")))
inline float vis_hsum256_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 s4 = _mm_add_ps(lo, hi);
    const __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    const __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

__attribute__((target("avx2,fma")))
void matmul_bf16_tile_avx2(const uint16_t * wb, const float * X, int64_t K, int64_t t0, int64_t t1,
                           float * Y, int64_t N, int64_t o0, int64_t o1, const float * bias) {
    for (int64_t o = o0; o < o1; ++o) {
        const uint16_t * wr = wb + o * K;
        const float bv = bias ? bias[o] : 0.0f;
        int64_t t = t0;
        for (; t + 4 <= t1; t += 4) {
            const float * x0 = X + (t + 0) * K;
            const float * x1 = X + (t + 1) * K;
            const float * x2 = X + (t + 2) * K;
            const float * x3 = X + (t + 3) * K;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int64_t k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + k));
                const __m256  wv  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
            }
            float s0 = vis_hsum256_ps(a0);
            float s1 = vis_hsum256_ps(a1);
            float s2 = vis_hsum256_ps(a2);
            float s3 = vis_hsum256_ps(a3);
            for (; k < K; ++k) {
                const float wv = bf16_to_f32(wr[k]);
                s0 += wv * x0[k];
                s1 += wv * x1[k];
                s2 += wv * x2[k];
                s3 += wv * x3[k];
            }
            Y[(t + 0) * N + o] = s0 + bv;
            Y[(t + 1) * N + o] = s1 + bv;
            Y[(t + 2) * N + o] = s2 + bv;
            Y[(t + 3) * N + o] = s3 + bv;
        }
        for (; t < t1; ++t) {
            const float * xt = X + t * K;
            __m256 a0 = _mm256_setzero_ps();
            int64_t k = 0;
            for (; k + 8 <= K; k += 8) {
                const __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(wr + k));
                const __m256  wv  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16));
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xt + k), a0);
            }
            float s = vis_hsum256_ps(a0);
            for (; k < K; ++k) { s += bf16_to_f32(wr[k]) * xt[k]; }
            Y[t * N + o] = s + bv;
        }
    }
}

__attribute__((target("avx2,fma")))
float dot_f32_avx2(const float * a, const float * b, int64_t n) {
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = vis_hsum256_ps(acc);
    for (; i < n; ++i) { s += a[i] * b[i]; }
    return s;
}

__attribute__((target("avx2,fma")))
void axpy_f32_avx2(float p, const float * x, float * y, int64_t n) {
    const __m256 vp = _mm256_set1_ps(p);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(vp, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) { y[i] += p * x[i]; }
}
#endif

// Y[T, N] = X[T, K] @ W[N, K]^T  (W stored as GGUF rows: N rows of K elements)
// Cache-tiled along T so X[t0..t1, :] stays hot in L2/L3 across all N weight rows,
// with cancellation checks between tiles so STOP ends promptly even on large images.
void matmul_cpu(thread_pool & tp, const gguf_tensor & W, const float * X, int64_t K, int64_t T, float * Y, int64_t N,
                const float * bias = nullptr, const vision_hooks * hooks = nullptr) {
    const uint64_t rb = row_bytes(W.type, K);
    constexpr int64_t kTileT = 64;
    if (W.type == T_BF16) {
        const uint16_t * wb = reinterpret_cast<const uint16_t *>(W.data);
#ifdef NC_VIS_HAVE_AVX2_DISPATCH
        static const bool use_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#endif
        for (int64_t t0 = 0; t0 < T; t0 += kTileT) {
            check_vision_cancel(hooks);
            const int64_t t1 = std::min(T, t0 + kTileT);
            tp.parallel_for(N, [&](int64_t o0, int64_t o1) {
#ifdef NC_VIS_HAVE_AVX2_DISPATCH
                if (use_avx2) {
                    matmul_bf16_tile_avx2(wb, X, K, t0, t1, Y, N, o0, o1, bias);
                    return;
                }
#endif
                for (int64_t o = o0; o < o1; ++o) {
                    const uint16_t * wr = wb + o * K;
                    const float bv = bias ? bias[o] : 0.0f;
                    int64_t t = t0;
                    for (; t + 4 <= t1; t += 4) {
                        const float * x0 = X + (t + 0) * K;
                        const float * x1 = X + (t + 1) * K;
                        const float * x2 = X + (t + 2) * K;
                        const float * x3 = X + (t + 3) * K;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        for (int64_t k = 0; k < K; ++k) {
                            const float wv = bf16_to_f32(wr[k]);
                            s0 += wv * x0[k];
                            s1 += wv * x1[k];
                            s2 += wv * x2[k];
                            s3 += wv * x3[k];
                        }
                        Y[(t + 0) * N + o] = s0 + bv;
                        Y[(t + 1) * N + o] = s1 + bv;
                        Y[(t + 2) * N + o] = s2 + bv;
                        Y[(t + 3) * N + o] = s3 + bv;
                    }
                    for (; t < t1; ++t) {
                        const float * xt = X + t * K;
                        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                        int64_t k = 0;
                        for (; k + 4 <= K; k += 4) {
                            s0 += bf16_to_f32(wr[k + 0]) * xt[k + 0];
                            s1 += bf16_to_f32(wr[k + 1]) * xt[k + 1];
                            s2 += bf16_to_f32(wr[k + 2]) * xt[k + 2];
                            s3 += bf16_to_f32(wr[k + 3]) * xt[k + 3];
                        }
                        float s = (s0 + s1) + (s2 + s3);
                        for (; k < K; ++k) { s += bf16_to_f32(wr[k]) * xt[k]; }
                        Y[t * N + o] = s + bv;
                    }
                }
            }, 8);
        }
        return;
    }
    if (W.type == T_F32) {
        const float * wf = reinterpret_cast<const float *>(W.data);
        for (int64_t t0 = 0; t0 < T; t0 += kTileT) {
            check_vision_cancel(hooks);
            const int64_t t1 = std::min(T, t0 + kTileT);
            tp.parallel_for(N, [&](int64_t o0, int64_t o1) {
                for (int64_t o = o0; o < o1; ++o) {
                    const float * wr = wf + o * K;
                    const float bv = bias ? bias[o] : 0.0f;
                    for (int64_t t = t0; t < t1; ++t) {
                        const float * xt = X + t * K;
                        float s = 0.0f;
                        for (int64_t k = 0; k < K; ++k) { s += wr[k] * xt[k]; }
                        Y[t * N + o] = s + bv;
                    }
                }
            }, 8);
        }
        return;
    }
    check_vision_cancel(hooks);
    tp.parallel_for(N, [&](int64_t o0, int64_t o1) {
        std::vector<float> wr((size_t) K);
        for (int64_t o = o0; o < o1; ++o) {
            dequantize_row(W.type, W.data + (size_t) o * rb, wr.data(), K);
            const float bv = bias ? bias[o] : 0.0f;
            for (int64_t t = 0; t < T; ++t) {
                const float * xt = X + t * K;
                float s = 0.0f;
                for (int64_t k = 0; k < K; ++k) { s += wr[(size_t) k] * xt[k]; }
                Y[t * N + o] = s + bv;
            }
        }
    }, 1);
}

// 1D axis weights for OpenCV INTER_AREA (downsample = exact box area; upsample = OpenCV INTER_AREA zoom-in rule).
struct area_tap {
    int32_t idx;
    float   wt;
};
struct area_axis {
    std::vector<int32_t>  off;
    std::vector<area_tap> taps;
};

area_axis build_area_axis(int32_t src_n, int32_t dst_n) {
    area_axis ax;
    ax.off.resize((size_t) dst_n + 1);
    const double scale = (double) src_n / (double) dst_n;
    const double inv_scale = (double) dst_n / (double) src_n;
    if (src_n >= dst_n) {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[(size_t) d] = (int32_t) ax.taps.size();
            const double s0 = (double) d * scale;
            const double s1 = std::min((double) src_n, (double) (d + 1) * scale);
            const int32_t i0 = std::max<int32_t>(0, (int32_t) std::floor(s0));
            const int32_t i1 = std::min<int32_t>(src_n, (int32_t) std::ceil(s1));
            const double inv_span = 1.0 / std::max(1e-12, s1 - s0);
            for (int32_t s = i0; s < i1; ++s) {
                const double lo = std::max(s0, (double) s);
                const double hi = std::min(s1, (double) (s + 1));
                const double w = hi - lo;
                if (w > 1e-12) { ax.taps.push_back({s, (float) (w * inv_span)}); }
            }
        }
    } else {
        for (int32_t d = 0; d < dst_n; ++d) {
            ax.off[(size_t) d] = (int32_t) ax.taps.size();
            int32_t sx = (int32_t) std::floor((double) d * scale);
            double fx = (double) (d + 1) - (double) (sx + 1) * inv_scale;
            fx = fx <= 0.0 ? 0.0 : fx - std::floor(fx);
            if (sx < 0) { sx = 0; fx = 0.0; }
            if (sx >= src_n - 1) { sx = src_n - 1; fx = 0.0; }
            if (fx <= 0.0) {
                ax.taps.push_back({sx, 1.0f});
            } else {
                ax.taps.push_back({sx, (float) (1.0 - fx)});
                ax.taps.push_back({sx + 1, (float) fx});
            }
        }
    }
    ax.off[(size_t) dst_n] = (int32_t) ax.taps.size();
    return ax;
}

template <typename T>
T read_le(const uint8_t * p) {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

}  // namespace

image_size vision_target_size(int32_t width, int32_t height, int32_t factor, int32_t max_image_size) {
    if (width <= 0 || height <= 0 || factor <= 0 || max_image_size < factor) { return {0, 0}; }
    int32_t w = width;
    int32_t h = height;
    const double ratio = std::max((double) h / (double) max_image_size, (double) w / (double) max_image_size);
    if (ratio > 1.0) {
        w = std::max<int32_t>(1, round_half_even((double) w / ratio));
        h = std::max<int32_t>(1, round_half_even((double) h / ratio));
    }
    const int32_t ncols = (w - 1) / factor + 1;
    const int32_t nrows = (h - 1) / factor + 1;
    return {ncols * factor, nrows * factor};
}

std::vector<float> vision_resize_area_f32(const rgb_image & src, int32_t dst_w, int32_t dst_h) {
    if (src.width <= 0 || src.height <= 0 || (int64_t) src.rgb.size() != (int64_t) src.width * src.height * 3) {
        throw error("vision_resize_area: invalid source image");
    }
    if (dst_w <= 0 || dst_h <= 0 || dst_w > 65536 || dst_h > 65536) {
        throw error("vision_resize_area: invalid target dimensions");
    }
    std::vector<float> out((size_t) dst_h * (size_t) dst_w * 3u);
    if (src.width == dst_w && src.height == dst_h) {
        for (size_t i = 0; i < out.size(); ++i) { out[i] = (float) src.rgb[i]; }
        return out;
    }
    const area_axis ax_x = build_area_axis(src.width, dst_w);
    const area_axis ax_y = build_area_axis(src.height, dst_h);

    // Horizontal pass: [src.height, dst_w, 3]
    std::vector<float> tmp((size_t) src.height * (size_t) dst_w * 3u, 0.0f);
    for (int32_t sy = 0; sy < src.height; ++sy) {
        const uint8_t * srow = src.rgb.data() + (size_t) sy * (size_t) src.width * 3u;
        float *         trow = tmp.data() + (size_t) sy * (size_t) dst_w * 3u;
        for (int32_t dx = 0; dx < dst_w; ++dx) {
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int32_t ti = ax_x.off[(size_t) dx]; ti < ax_x.off[(size_t) dx + 1]; ++ti) {
                const area_tap & tp = ax_x.taps[(size_t) ti];
                const uint8_t * px = srow + (size_t) tp.idx * 3u;
                r += tp.wt * (float) px[0];
                g += tp.wt * (float) px[1];
                b += tp.wt * (float) px[2];
            }
            trow[(size_t) dx * 3u + 0] = r;
            trow[(size_t) dx * 3u + 1] = g;
            trow[(size_t) dx * 3u + 2] = b;
        }
    }
    // Vertical pass: [dst_h, dst_w, 3]
    for (int32_t dy = 0; dy < dst_h; ++dy) {
        float * drow = out.data() + (size_t) dy * (size_t) dst_w * 3u;
        std::fill(drow, drow + (size_t) dst_w * 3u, 0.0f);
        for (int32_t ti = ax_y.off[(size_t) dy]; ti < ax_y.off[(size_t) dy + 1]; ++ti) {
            const area_tap & tp = ax_y.taps[(size_t) ti];
            const float * trow = tmp.data() + (size_t) tp.idx * (size_t) dst_w * 3u;
            const float w = tp.wt;
            for (size_t k = 0; k < (size_t) dst_w * 3u; ++k) { drow[k] += w * trow[k]; }
        }
    }
    return out;
}

rgb_image vision_resize_area(const rgb_image & src, int32_t dst_w, int32_t dst_h) {
    if (src.width == dst_w && src.height == dst_h &&
        (int64_t) src.rgb.size() == (int64_t) src.width * src.height * 3) {
        return src;
    }
    const std::vector<float> f = vision_resize_area_f32(src, dst_w, dst_h);
    rgb_image out;
    out.width  = dst_w;
    out.height = dst_h;
    out.rgb.resize(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        const float v = std::min(255.0f, std::max(0.0f, f[i]));
        out.rgb[i] = (uint8_t) std::lrintf(v);
    }
    return out;
}

std::vector<mmi1_picture> vision_parse_mmi1(const uint8_t * data, size_t n_bytes) {
    constexpr size_t   kMaxMmi1Bytes  = 1024ull << 20;
    constexpr int32_t  kMaxMmi1Pics   = 1024;
    constexpr int32_t  kMaxMmi1Side   = 16384;
    constexpr uint64_t kMaxMmi1Pixels = 64ull * 1024ull * 1024ull;
    if (!data || n_bytes < 8) { throw error("MMI1: file is too small"); }
    if (n_bytes > kMaxMmi1Bytes) {
        throw error("MMI1: file exceeds 1024 MiB limit");
    }
    if (std::memcmp(data, "MMI1", 4) != 0) { throw error("MMI1: bad magic (expected MMI1)"); }
    const int32_t count = read_le<int32_t>(data + 4);
    if (count < 0 || count > kMaxMmi1Pics) { throw error("MMI1: invalid picture count " + std::to_string(count)); }
    size_t off = 8;
    std::vector<mmi1_picture> out;
    out.reserve((size_t) count);
    for (int32_t i = 0; i < count; ++i) {
        if (off + 16 > n_bytes) { throw error("MMI1: truncated header for picture " + std::to_string(i)); }
        const int64_t start  = read_le<int64_t>(data + off + 0);
        const int32_t width  = read_le<int32_t>(data + off + 8);
        const int32_t height = read_le<int32_t>(data + off + 12);
        off += 16;
        if (start < 0) {
            throw error("MMI1: negative start offset for picture " + std::to_string(i));
        }
        if (width <= 0 || height <= 0 || width > kMaxMmi1Side || height > kMaxMmi1Side ||
            (uint64_t) width * (uint64_t) height > kMaxMmi1Pixels) {
            throw error("MMI1: invalid dimensions for picture " + std::to_string(i));
        }
        const uint64_t px_bytes = (uint64_t) width * (uint64_t) height * 3ull;
        if (px_bytes > (uint64_t) (n_bytes - off)) {
            throw error("MMI1: truncated pixel data for picture " + std::to_string(i));
        }
        mmi1_picture pic;
        pic.start        = start;
        pic.image.width  = width;
        pic.image.height = height;
        pic.image.rgb.assign(data + off, data + off + (size_t) px_bytes);
        off += (size_t) px_bytes;
        out.push_back(std::move(pic));
    }
    if (off != n_bytes) { throw error("MMI1: trailing bytes at end of file"); }
    return out;
}

std::vector<mmi1_picture> vision_read_mmi1(const std::string & path) {
    constexpr std::streamoff kMaxMmi1Bytes = (std::streamoff) (1024ull << 20);
    std::ifstream in(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
    if (!in) { throw error("MMI1: cannot open '" + path + "'"); }
    const std::streamoff sz = in.tellg();
    if (sz < 0) { throw error("MMI1: cannot size '" + path + "'"); }
    if (sz > kMaxMmi1Bytes) {
        throw error("MMI1: '" + path + "' exceeds 1024 MiB limit");
    }
    std::vector<uint8_t> buf((size_t) sz);
    in.seekg(0, std::ios::beg);
    if (sz > 0 && !in.read(reinterpret_cast<char *>(buf.data()), sz)) {
        throw error("MMI1: read failed for '" + path + "'");
    }
    return vision_parse_mmi1(buf.data(), buf.size());
}

struct vision_tower::impl {
    const mmproj & mp;
    vision_options opt;
    thread_pool    tp;

    std::vector<float> ln_pre_w;
    std::vector<float> pre_proj_norm_w;
    std::vector<float> adapter_b_in;
    std::vector<float> adapter_b_out;
    struct layer_norms {
        std::vector<float> attn_norm;
        std::vector<float> ffn_norm;
    };
    std::vector<layer_norms> norms;

    impl(const mmproj & m, const vision_options & o) : mp(m), opt(o), tp(o.n_threads) {
        const mmproj_tensors & w = mp.w();
        ln_pre_w = tensor_f32(*w.ln_pre);
        if (w.pre_proj_norm) { pre_proj_norm_w = tensor_f32(*w.pre_proj_norm); }
        if (w.adapter_b_in)  { adapter_b_in    = tensor_f32(*w.adapter_b_in); }
        if (w.adapter_b_out) { adapter_b_out   = tensor_f32(*w.adapter_b_out); }
        norms.resize(w.layers.size());
        for (size_t i = 0; i < w.layers.size(); ++i) {
            norms[i].attn_norm = tensor_f32(*w.layers[i].attn_norm);
            norms[i].ffn_norm  = tensor_f32(*w.layers[i].ffn_norm);
        }
    }

    vision_output make_output(int32_t width, int32_t height, int32_t p0, std::vector<float> && embd) const {
        const mmproj_hparams & hp = mp.hp();
        const int32_t factor = (int32_t) hp.factor();
        vision_output out;
        out.width  = width;
        out.height = height;
        out.nx     = width / factor;
        out.ny     = height / factor;
        out.n_embd = (int32_t) hp.n_out;
        out.n_pos  = out.ny * (out.nx + 1);
        out.embd   = std::move(embd);
        const int64_t nr = out.n_rows();
        out.pos.resize((size_t) nr * 4u);
        for (int64_t i = 0; i < nr; ++i) {
            out.pos[(size_t) (4 * i + 0)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 1)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 2)] = p0 + (int32_t) i;
            out.pos[(size_t) (4 * i + 3)] = 0;
        }
        return out;
    }

    std::vector<float> run_cpu(const float * chw, int32_t width, int32_t height,
                               const vision_hooks * hooks = nullptr) {
        check_vision_cancel(hooks);
        const mmproj_hparams & hp = mp.hp();
        const mmproj_tensors & w  = mp.w();
        const int64_t ps     = (int64_t) hp.patch_size;
        const int64_t merge  = (int64_t) hp.spatial_merge_size;
        const int64_t factor = (int64_t) hp.factor();
        if (width <= 0 || height <= 0 || width > (int32_t) hp.image_size || height > (int32_t) hp.image_size ||
            (width % factor) != 0 || (height % factor) != 0) {
            throw error("vision_tower: picture dimensions must be positive multiples of " + std::to_string(factor) +
                        " up to " + std::to_string(hp.image_size));
        }
        const int64_t ph = height / ps;
        const int64_t pw = width / ps;
        const int64_t N  = ph * pw;
        const int64_t D  = (int64_t) hp.n_embd;
        const int64_t F  = (int64_t) hp.n_ff;
        const int64_t H  = (int64_t) hp.n_head;
        const int64_t hd = (int64_t) hp.d_head;
        const int64_t patch_in = 3 * ps * ps;

        // 1. Pack CHW patches -> [N, 3*ps*ps] in (C, kh, kw) order
        std::vector<float> patches((size_t) (N * patch_in));
        tp.parallel_for(ph, [&](int64_t r0, int64_t r1) {
            for (int64_t pr = r0; pr < r1; ++pr) {
                for (int64_t pc = 0; pc < pw; ++pc) {
                    float * dst = patches.data() + (pr * pw + pc) * patch_in;
                    int64_t idx = 0;
                    for (int64_t c = 0; c < 3; ++c) {
                        const float * plane = chw + c * (int64_t) height * width;
                        for (int64_t ky = 0; ky < ps; ++ky) {
                            const float * row = plane + (pr * ps + ky) * width + pc * ps;
                            for (int64_t kx = 0; kx < ps; ++kx) { dst[idx++] = row[kx]; }
                        }
                    }
                }
            }
        }, 1);

        // 2. Patch conv linear + ln_pre
        std::vector<float> x((size_t) (N * D));
        std::vector<float> h((size_t) (N * D));
        matmul_cpu(tp, *w.patch_conv, patches.data(), patch_in, N, h.data(), D, nullptr, hooks);
        rms_norm_rows(tp, h.data(), ln_pre_w.data(), N, D, hp.eps, x.data());

        // 3. Precompute 2D RoPE cos/sin table: [N, hd/2]
        // Exact match to precompute_freqs_cis_2d in Mistral's pixtral.py:
        //   freqs[j] = 1 / theta^(2*j / hd), j = 0..hd/2-1
        //   first hd/4 pairs use row * freqs[2*k]; second hd/4 pairs use col * freqs[2*k + 1]
        const int64_t half    = hd / 2;
        const int64_t quarter = half / 2;
        std::vector<double> freqs((size_t) half);
        for (int64_t j = 0; j < half; ++j) {
            freqs[(size_t) j] = 1.0 / std::pow((double) hp.rope_theta, (double) (2 * j) / (double) hd);
        }
        std::vector<float> rope_cos((size_t) (N * half));
        std::vector<float> rope_sin((size_t) (N * half));
        for (int64_t pr = 0; pr < ph; ++pr) {
            for (int64_t pc = 0; pc < pw; ++pc) {
                const int64_t p = pr * pw + pc;
                float * cs = rope_cos.data() + p * half;
                float * sn = rope_sin.data() + p * half;
                for (int64_t k = 0; k < quarter; ++k) {
                    const double ah = (double) pr * freqs[(size_t) (2 * k)];
                    cs[k] = (float) std::cos(ah);
                    sn[k] = (float) std::sin(ah);
                    const double aw = (double) pc * freqs[(size_t) (2 * k + 1)];
                    cs[quarter + k] = (float) std::cos(aw);
                    sn[quarter + k] = (float) std::sin(aw);
                }
            }
        }

        // 4. 30 Transformer layers
        std::vector<float> q((size_t) (N * D));
        std::vector<float> k((size_t) (N * D));
        std::vector<float> v((size_t) (N * D));
        std::vector<float> attn_out((size_t) (N * D));
        std::vector<float> proj_out((size_t) (N * D));
        std::vector<float> gate((size_t) (N * F));
        std::vector<float> up((size_t) (N * F));
        const float attn_scale = 1.0f / std::sqrt((float) hd);

        auto apply_rope_2d = [&](float * tensor) {
            tp.parallel_for(N, [&](int64_t p0, int64_t p1) {
                for (int64_t p = p0; p < p1; ++p) {
                    const float * cs = rope_cos.data() + p * half;
                    const float * sn = rope_sin.data() + p * half;
                    for (int64_t hi = 0; hi < H; ++hi) {
                        float * vec = tensor + p * D + hi * hd;
                        for (int64_t j = 0; j < half; ++j) {
                            const float x0 = vec[2 * j + 0];
                            const float x1 = vec[2 * j + 1];
                            vec[2 * j + 0] = x0 * cs[j] - x1 * sn[j];
                            vec[2 * j + 1] = x0 * sn[j] + x1 * cs[j];
                        }
                    }
                }
            }, 1);
        };

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            check_vision_cancel(hooks);
            const mmproj_layer & l = w.layers[il];

            // Pre-attention RMSNorm
            rms_norm_rows(tp, x.data(), norms[il].attn_norm.data(), N, D, hp.eps, h.data());

            // Q, K, V projections + 2D RoPE
            matmul_cpu(tp, *l.wq, h.data(), D, N, q.data(), D, nullptr, hooks);
            matmul_cpu(tp, *l.wk, h.data(), D, N, k.data(), D, nullptr, hooks);
            matmul_cpu(tp, *l.wv, h.data(), D, N, v.data(), D, nullptr, hooks);
            apply_rope_2d(q.data());
            apply_rope_2d(k.data());
            check_vision_cancel(hooks);

            // Full bidirectional self-attention over all N patches of this image
            const int64_t total_hq = H * N;
#ifdef NC_VIS_HAVE_AVX2_DISPATCH
            static const bool use_attn_avx2 = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"));
#endif
            tp.parallel_for(total_hq, [&](int64_t job0, int64_t job1) {
                std::vector<float> scores((size_t) N);
                for (int64_t job = job0; job < job1; ++job) {
                    if ((job & 15) == 0 && hooks && hooks->cancel && hooks->cancel()) {
                        return;
                    }
                    const int64_t hi = job / N;
                    const int64_t qi = job % N;
                    const float * qv = q.data() + qi * D + hi * hd;
                    float mx = -std::numeric_limits<float>::infinity();
                    for (int64_t ki = 0; ki < N; ++ki) {
                        const float * kv = k.data() + ki * D + hi * hd;
                        float dot = 0.0f;
#ifdef NC_VIS_HAVE_AVX2_DISPATCH
                        if (use_attn_avx2) {
                            dot = dot_f32_avx2(qv, kv, hd);
                        } else
#endif
                        {
                            for (int64_t d = 0; d < hd; ++d) { dot += qv[d] * kv[d]; }
                        }
                        const float sc = dot * attn_scale;
                        scores[(size_t) ki] = sc;
                        if (sc > mx) { mx = sc; }
                    }
                    double sum = 0.0;
                    for (int64_t ki = 0; ki < N; ++ki) {
                        const float e = std::exp(scores[(size_t) ki] - mx);
                        scores[(size_t) ki] = e;
                        sum += (double) e;
                    }
                    const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
                    float * ov = attn_out.data() + qi * D + hi * hd;
                    std::fill(ov, ov + hd, 0.0f);
                    for (int64_t ki = 0; ki < N; ++ki) {
                        const float p = scores[(size_t) ki] * inv;
                        const float * vv = v.data() + ki * D + hi * hd;
#ifdef NC_VIS_HAVE_AVX2_DISPATCH
                        if (use_attn_avx2) {
                            axpy_f32_avx2(p, vv, ov, hd);
                        } else
#endif
                        {
                            for (int64_t d = 0; d < hd; ++d) { ov[d] += p * vv[d]; }
                        }
                    }
                }
            }, 1);
            check_vision_cancel(hooks);

            matmul_cpu(tp, *l.wo, attn_out.data(), D, N, proj_out.data(), D, nullptr, hooks);
            for (int64_t i = 0; i < N * D; ++i) { x[(size_t) i] += proj_out[(size_t) i]; }

            // Pre-FFN RMSNorm + SwiGLU FFN
            rms_norm_rows(tp, x.data(), norms[il].ffn_norm.data(), N, D, hp.eps, h.data());
            matmul_cpu(tp, *l.w1, h.data(), D, N, gate.data(), F, nullptr, hooks);
            matmul_cpu(tp, *l.w3, h.data(), D, N, up.data(), F, nullptr, hooks);
            tp.parallel_for(N * F, [&](int64_t i0, int64_t i1) {
                for (int64_t i = i0; i < i1; ++i) { gate[(size_t) i] = siluf(gate[(size_t) i]) * up[(size_t) i]; }
            }, 1024);
            matmul_cpu(tp, *l.w2, gate.data(), F, N, proj_out.data(), D, nullptr, hooks);
            for (int64_t i = 0; i < N * D; ++i) { x[(size_t) i] += proj_out[(size_t) i]; }

            if (hooks && hooks->progress) {
                hooks->progress((int32_t) (il + 1u), (int32_t) hp.n_layer, "CPU");
            }
        }
        check_vision_cancel(hooks);

        // 5. Pre-MM-projector RMSNorm (before patch_merger!)
        if (!pre_proj_norm_w.empty()) {
            rms_norm_rows(tp, x.data(), pre_proj_norm_w.data(), N, D, hp.eps, h.data());
            x.swap(h);
        }

        // 6. Patch merger (channel-major 2x2 unfold matching F.unfold / _merge_patches_by_index)
        const int64_t ny  = ph / merge;
        const int64_t nx  = pw / merge;
        const int64_t N_m = ny * nx;
        std::vector<float> feat_m;
        const float * adapter_in = nullptr;
        if (merge > 1 && w.patch_merger) {
            const int64_t m2 = merge * merge;
            std::vector<float> merged((size_t) (N_m * D * m2));
            tp.parallel_for(N_m, [&](int64_t i0, int64_t i1) {
                for (int64_t mi = i0; mi < i1; ++mi) {
                    const int64_t rm = mi / nx;
                    const int64_t cm = mi % nx;
                    float * dst = merged.data() + mi * (D * m2);
                    for (int64_t d = 0; d < D; ++d) {
                        for (int64_t dr = 0; dr < merge; ++dr) {
                            for (int64_t dc = 0; dc < merge; ++dc) {
                                const int64_t p = (rm * merge + dr) * pw + (cm * merge + dc);
                                dst[d * m2 + dr * merge + dc] = x[(size_t) (p * D + d)];
                            }
                        }
                    }
                }
            }, 1);
            feat_m.resize((size_t) (N_m * D));
            matmul_cpu(tp, *w.patch_merger, merged.data(), D * m2, N_m, feat_m.data(), D, nullptr, hooks);
            adapter_in = feat_m.data();
        } else {
            adapter_in = x.data();
        }

        // 7. Vision-language adapter: w_in -> GELU(tanh) -> w_out
        const int64_t n_out = (int64_t) hp.n_out;
        std::vector<float> mid((size_t) (N_m * n_out));
        matmul_cpu(tp, *w.adapter_w_in, adapter_in, D, N_m, mid.data(), n_out,
                   adapter_b_in.empty() ? nullptr : adapter_b_in.data(), hooks);
        tp.parallel_for(N_m * n_out, [&](int64_t i0, int64_t i1) {
            if (hp.gelu_tanh) {
                for (int64_t i = i0; i < i1; ++i) { mid[(size_t) i] = gelu_tanhf(mid[(size_t) i]); }
            } else {
                for (int64_t i = i0; i < i1; ++i) { mid[(size_t) i] = gelu_exactf(mid[(size_t) i]); }
            }
        }, 1024);
        std::vector<float> embd((size_t) (N_m * n_out));
        matmul_cpu(tp, *w.adapter_w_out, mid.data(), n_out, N_m, embd.data(), n_out,
                   adapter_b_out.empty() ? nullptr : adapter_b_out.data(), hooks);
        return embd;
    }
};

vision_tower::vision_tower(const mmproj & mp, const vision_options & opt) : p_(new impl(mp, opt)) {}
vision_tower::~vision_tower() = default;

const mmproj & vision_tower::proj() const { return p_->mp; }

rgb_image vision_tower::prepare(const rgb_image & pic) const {
    const mmproj_hparams & hp = p_->mp.hp();
    const int32_t factor = (int32_t) hp.factor();
    const int32_t max_sz = (int32_t) hp.image_size;
    if (pic.width > 0 && pic.height > 0 && (pic.width % factor) == 0 && (pic.height % factor) == 0 &&
        pic.width <= max_sz && pic.height <= max_sz) {
        return pic;
    }
    const image_size tgt = vision_target_size(pic.width, pic.height, factor, max_sz);
    return vision_resize_area(pic, tgt.width, tgt.height);
}

static vision_gpu_encode_fn g_vision_gpu_encode = nullptr;

void vision_set_gpu_encoder(vision_gpu_encode_fn fn) {
    g_vision_gpu_encode = fn;
}

namespace {

struct vision_shared_entry {
    int    gpu_device = -1;
    void * ptr        = nullptr;
    size_t bytes      = 0;
};

struct vision_shared_registry {
    std::mutex                       mu;
    std::vector<vision_shared_entry> entries;
};

vision_shared_registry & shared_registry() {
    static vision_shared_registry reg;
    return reg;
}

}  // namespace

void vision_set_shared_scratch(int gpu_device, void * ptr, size_t bytes) {
    auto & reg = shared_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.entries.erase(
        std::remove_if(reg.entries.begin(), reg.entries.end(),
                       [gpu_device](const vision_shared_entry & e) { return e.gpu_device == gpu_device; }),
        reg.entries.end());
    if (gpu_device >= 0 && ptr != nullptr && bytes > 0) {
        reg.entries.push_back(vision_shared_entry{gpu_device, ptr, bytes});
    }
}

void vision_clear_shared_scratch(int gpu_device, const void * expected_ptr) {
    auto & reg = shared_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    reg.entries.erase(
        std::remove_if(reg.entries.begin(), reg.entries.end(),
                       [gpu_device, expected_ptr](const vision_shared_entry & e) {
                           return e.gpu_device == gpu_device &&
                                  (expected_ptr == nullptr || e.ptr == expected_ptr);
                       }),
        reg.entries.end());
}

bool vision_get_shared_scratch(int gpu_device, void *& ptr, size_t & bytes) {
    auto & reg = shared_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    for (const auto & e : reg.entries) {
        if (e.gpu_device == gpu_device && e.ptr != nullptr && e.bytes > 0) {
            ptr   = e.ptr;
            bytes = e.bytes;
            return true;
        }
    }
    ptr   = nullptr;
    bytes = 0;
    return false;
}

namespace {

struct vision_lender_slot {
    uint64_t           token      = 0;
    int                gpu_device = -1;
    vision_vram_lender lender;
    bool               clearing   = false;
    bool               retired    = false;
    int                in_flight  = 0;
};

struct vision_lender_registry {
    std::mutex                                                      mu;
    std::condition_variable                                         cv;
    uint64_t                                                        next_token = 1;
    std::unordered_map<int, std::shared_ptr<vision_lender_slot>>    active;
    std::unordered_map<uint64_t, std::shared_ptr<vision_lender_slot>> by_token;
    std::unordered_set<int>                                         active_leases;
};

vision_lender_registry & lender_registry() {
    static vision_lender_registry reg;
    return reg;
}

}  // namespace

uint64_t vision_set_vram_lender(int gpu_device, vision_vram_lender lender) {
    auto & reg = lender_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    if (gpu_device < 0 || !lender.borrow || !lender.release) {
        if (gpu_device >= 0) {
            auto it = reg.active.find(gpu_device);
            if (it != reg.active.end()) {
                it->second->retired = true;
                reg.active.erase(it);
            }
        }
        return 0;
    }
    auto old_it = reg.active.find(gpu_device);
    if (old_it != reg.active.end()) {
        old_it->second->retired = true;
        reg.active.erase(old_it);
    }
    uint64_t token = reg.next_token++;
    if (token == 0) {
        token = reg.next_token++;
    }
    auto slot        = std::make_shared<vision_lender_slot>();
    slot->token      = token;
    slot->gpu_device = gpu_device;
    slot->lender     = std::move(lender);
    reg.active[gpu_device] = slot;
    reg.by_token[token]    = slot;
    return token;
}

void vision_clear_vram_lender(int gpu_device, uint64_t owner_token) {
    auto & reg = lender_registry();
    std::unique_lock<std::mutex> lk(reg.mu);
    std::shared_ptr<vision_lender_slot> slot;
    if (owner_token != 0) {
        auto act_it = reg.active.find(gpu_device);
        if (act_it != reg.active.end() && act_it->second->token == owner_token) {
            reg.active.erase(act_it);
        }
        auto tok_it = reg.by_token.find(owner_token);
        if (tok_it != reg.by_token.end()) {
            slot = tok_it->second;
            slot->clearing = true;
            reg.cv.wait(lk, [&]() { return slot->in_flight == 0; });
            reg.by_token.erase(owner_token);
        }
        return;
    }
    auto act_it = reg.active.find(gpu_device);
    if (act_it != reg.active.end()) {
        reg.active.erase(act_it);
    }
    std::vector<std::shared_ptr<vision_lender_slot>> matching;
    for (const auto & kv : reg.by_token) {
        if (kv.second && kv.second->gpu_device == gpu_device) {
            matching.push_back(kv.second);
        }
    }
    for (const auto & s : matching) {
        s->clearing = true;
    }
    for (const auto & s : matching) {
        reg.cv.wait(lk, [&]() { return s->in_flight == 0; });
        reg.by_token.erase(s->token);
    }
}

bool vision_get_vram_lender(int gpu_device, vision_vram_lender & out) {
    auto & reg = lender_registry();
    std::lock_guard<std::mutex> lk(reg.mu);
    auto it = reg.active.find(gpu_device);
    if (it != reg.active.end() && !it->second->clearing && !it->second->retired &&
        it->second->lender.borrow && it->second->lender.release) {
        out = it->second->lender;
        return true;
    }
    out = {};
    return false;
}

vision_vram_lease::vision_vram_lease(vision_vram_lease && other) noexcept
    : gpu_device_(other.gpu_device_),
      lease_ctx_(other.lease_ctx_),
      slot_guard_(std::move(other.slot_guard_)),
      active_(other.active_) {
    other.gpu_device_ = -1;
    other.lease_ctx_  = nullptr;
    other.slot_guard_.reset();
    other.active_     = false;
}

vision_vram_lease & vision_vram_lease::operator=(vision_vram_lease && other) noexcept {
    if (this != &other) {
        release();
        gpu_device_       = other.gpu_device_;
        lease_ctx_        = other.lease_ctx_;
        slot_guard_       = std::move(other.slot_guard_);
        active_           = other.active_;
        other.gpu_device_ = -1;
        other.lease_ctx_  = nullptr;
        other.slot_guard_.reset();
        other.active_     = false;
    }
    return *this;
}

bool vision_vram_lease::acquire(int gpu_device, size_t need_bytes) {
    if (active_) {
        release();
    }
    if (gpu_device < 0 || need_bytes == 0u) {
        return false;
    }
    auto & reg = lender_registry();
    std::shared_ptr<vision_lender_slot> slot;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        if (reg.active_leases.count(gpu_device) != 0u) {
            return false;
        }
        auto it = reg.active.find(gpu_device);
        if (it == reg.active.end() || it->second->clearing || it->second->retired ||
            !it->second->lender.borrow || !it->second->lender.release) {
            return false;
        }
        slot = it->second;
        ++slot->in_flight;
        reg.active_leases.insert(gpu_device);
    }

    void * ctx = nullptr;
    bool   ok  = false;
    try {
        ok = slot->lender.borrow(need_bytes, ctx);
    } catch (...) {
        ok = false;
    }
    if (!ok) {
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.active_leases.erase(gpu_device);
        --slot->in_flight;
        reg.cv.notify_all();
        return false;
    }
    gpu_device_ = gpu_device;
    lease_ctx_  = ctx;
    slot_guard_ = std::move(slot);
    active_     = true;
    return true;
}

void vision_vram_lease::release() noexcept {
    if (!active_) {
        return;
    }
    active_          = false;
    void * ctx       = lease_ctx_;
    const int dev    = gpu_device_;
    lease_ctx_       = nullptr;
    gpu_device_      = -1;
    std::shared_ptr<vision_lender_slot> slot =
        std::static_pointer_cast<vision_lender_slot>(std::move(slot_guard_));
    slot_guard_.reset();
    if (slot) {
        try {
            if (slot->lender.release) {
                slot->lender.release(ctx);
            }
        } catch (...) {
        }
        auto & reg = lender_registry();
        std::lock_guard<std::mutex> lk(reg.mu);
        reg.active_leases.erase(dev);
        if (slot->in_flight > 0) {
            --slot->in_flight;
        }
        reg.cv.notify_all();
    }
}

size_t vision_lend_target_bytes(size_t need_bytes, size_t margin_bytes) {
    if (need_bytes == 0u) {
        return 0u;
    }
    const size_t max_sz = std::numeric_limits<size_t>::max();
    if (need_bytes > max_sz - margin_bytes) {
        return max_sz;
    }
    return need_bytes + margin_bytes;
}

std::vector<size_t> vision_select_lend_candidates(const std::vector<vision_lend_candidate> & candidates,
                                                  size_t need_bytes,
                                                  size_t margin_bytes,
                                                  size_t * out_selected_bytes) {
    if (out_selected_bytes) {
        *out_selected_bytes = 0u;
    }
    if (need_bytes == 0u || candidates.empty()) {
        return {};
    }
    const size_t target = vision_lend_target_bytes(need_bytes, margin_bytes);
    std::vector<size_t> order;
    order.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (candidates[i].bytes > 0u) {
            order.push_back(i);
        }
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto & ca = candidates[a];
        const auto & cb = candidates[b];
        if (ca.is_full != cb.is_full) { return !ca.is_full; }
        if (ca.hits != cb.hits)       { return ca.hits < cb.hits; }
        if (ca.bytes != cb.bytes)     { return ca.bytes > cb.bytes; }
        return ca.layer_index < cb.layer_index;
    });
    std::vector<size_t> picked;
    size_t freed = 0u;
    for (size_t idx : order) {
        picked.push_back(idx);
        const size_t add = candidates[idx].bytes;
        if (freed > std::numeric_limits<size_t>::max() - add) {
            freed = std::numeric_limits<size_t>::max();
        } else {
            freed += add;
        }
        if (freed >= target) {
            break;
        }
    }
    // Refuse plans whose total reclaimable bytes fall short of the actual deficit.
    // The extra safety margin is preferred when available, not a hard floor above need_bytes.
    if (freed < need_bytes) {
        return {};
    }
    if (out_selected_bytes) {
        *out_selected_bytes = freed;
    }
    return picked;
}

vision_output vision_tower::encode_chw_cpu(const float * chw, int32_t width, int32_t height, int32_t p0,
                                           const vision_hooks * hooks) {
    return p_->make_output(width, height, p0, p_->run_cpu(chw, width, height, hooks));
}

vision_output vision_tower::encode_chw(const float * chw, int32_t width, int32_t height, int32_t p0,
                                       const vision_hooks * hooks) {
    check_vision_cancel(hooks);
    if (p_->opt.gpu_device >= 0 && g_vision_gpu_encode != nullptr) {
        std::vector<float> embd;
        std::string err;
        bool cancelled = false;
        if (g_vision_gpu_encode(p_->mp, chw, width, height, p_->opt.gpu_device, embd, err, hooks, &cancelled)) {
            return p_->make_output(width, height, p0, std::move(embd));
        }
        if (cancelled) {
            throw vision_cancelled();
        }
        std::fprintf(stderr, "maya-nemochonk: vision GPU path fell back to CPU (%s)\n", err.c_str());
    }
    return encode_chw_cpu(chw, width, height, p0, hooks);
}

vision_output vision_tower::encode(const rgb_image & pic, int32_t p0, const vision_hooks * hooks) {
    check_vision_cancel(hooks);
    const mmproj_hparams & hp = p_->mp.hp();
    const int32_t factor = (int32_t) hp.factor();
    const int32_t max_sz = (int32_t) hp.image_size;
    int32_t w = pic.width;
    int32_t h = pic.height;
    if (w <= 0 || h <= 0 || (int64_t) pic.rgb.size() != (int64_t) w * h * 3) {
        throw error("vision_tower::encode: invalid RGB image");
    }
    std::vector<float> rgb_f32;
    if ((w % factor) == 0 && (h % factor) == 0 && w <= max_sz && h <= max_sz) {
        rgb_f32.resize((size_t) w * (size_t) h * 3u);
        for (size_t i = 0; i < rgb_f32.size(); ++i) { rgb_f32[i] = (float) pic.rgb[i]; }
    } else {
        const image_size tgt = vision_target_size(w, h, factor, max_sz);
        rgb_f32 = vision_resize_area_f32(pic, tgt.width, tgt.height);
        w = tgt.width;
        h = tgt.height;
    }
    check_vision_cancel(hooks);
    std::vector<float> chw((size_t) 3u * (size_t) h * (size_t) w);
    const size_t plane = (size_t) h * (size_t) w;
    for (int c = 0; c < 3; ++c) {
        const float mean = hp.image_mean[c];
        const float inv_std = 1.0f / hp.image_std[c];
        float * dst = chw.data() + (size_t) c * plane;
        for (size_t i = 0; i < plane; ++i) {
            dst[i] = (rgb_f32[i * 3u + (size_t) c] * (1.0f / 255.0f) - mean) * inv_std;
        }
    }
    return encode_chw(chw.data(), w, h, p0, hooks);
}

}  // namespace nc
