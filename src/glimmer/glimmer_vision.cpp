// engine/src/glimmer/glimmer_vision.cpp - Vision encoder (host preprocessing, CPU path) for Muse-Glimmer 1.5 mmproj GGUF

#include "glimmer_vision.hpp"
#include "glimmer_vision_gpu.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "../../third_party/stb/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::glimmer {

namespace {

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float gelu_f32(float x) {
    return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
}

inline size_t ggml_row_bytes(int type, int n_in) {
    switch (type) {
    case 0:  return static_cast<size_t>(n_in) * 4;              // F32
    case 1:  return static_cast<size_t>(n_in) * 2;              // F16
    case 30: return static_cast<size_t>(n_in) * 2;              // BF16
    case 3:  return static_cast<size_t>(n_in / 32) * 20;        // Q4_1
    case 8:  return static_cast<size_t>(n_in / 32) * 34;        // Q8_0
    default: return 0;
    }
}

#if defined(__AVX2__)
inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, lo);
    lo = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}
#endif

float dot_row(int type, const uint8_t* wrow, const float* x, int n_in) {
    float acc = 0.0f;
#if defined(__AVX2__)
    if (type == 0) {
        __m256 vsum = _mm256_setzero_ps();
        const float* wf = reinterpret_cast<const float*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            vsum = _mm256_fmadd_ps(_mm256_loadu_ps(wf + i), _mm256_loadu_ps(x + i), vsum);
        }
        acc = hsum256(vsum);
        for (; i < n_in; ++i) acc += wf[i] * x[i];
        return acc;
    } else if (type == 8) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            const __m128i q0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 2));
            const __m128i q1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 18));
            const float* xb = x + b * 32;
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), _mm256_loadu_ps(xb + 0), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), _mm256_loadu_ps(xb + 8), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), _mm256_loadu_ps(xb + 16), s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), _mm256_loadu_ps(xb + 24), s);
            acc += d * hsum256(s);
        }
        return acc;
    } else if (type == 3) {
        const __m128i mask0f = _mm_set1_epi8(0x0F);
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = f16_to_f32(dh);
            const float m = f16_to_f32(mh);
            const __m128i qb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 4));
            const __m128i lo = _mm_and_si128(qb, mask0f);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(qb, 4), mask0f);
            const float* xb = x + b * 32;
            const __m256 x0 = _mm256_loadu_ps(xb + 0);
            const __m256 x1 = _mm256_loadu_ps(xb + 8);
            const __m256 x2 = _mm256_loadu_ps(xb + 16);
            const __m256 x3 = _mm256_loadu_ps(xb + 24);
            __m256 s = _mm256_setzero_ps();
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo)), x0, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo, 8))), x1, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi)), x2, s);
            s = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi, 8))), x3, s);
            const __m256 sx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            acc += d * hsum256(s) + m * hsum256(sx);
        }
        return acc;
    } else if (type == 30) {
        __m256 vsum = _mm256_setzero_ps();
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
        int i = 0;
        for (; i + 7 < n_in; i += 8) {
            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + i));
            const __m256i f32i = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            vsum = _mm256_fmadd_ps(_mm256_castsi256_ps(f32i), _mm256_loadu_ps(x + i), vsum);
        }
        acc = hsum256(vsum);
        for (; i < n_in; ++i) acc += bf16_to_f32(wb[i]) * x[i];
        return acc;
    }
#endif
    if (type == 0) {
        const float* wf = reinterpret_cast<const float*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += wf[i] * x[i];
    } else if (type == 30) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += bf16_to_f32(wb[i]) * x[i];
    } else if (type == 1) {
        const uint16_t* wh = reinterpret_cast<const uint16_t*>(wrow);
        for (int i = 0; i < n_in; ++i) acc += f16_to_f32(wh[i]) * x[i];
    } else if (type == 8) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            const float* xb = x + b * 32;
            float s = 0.0f;
            for (int j = 0; j < 32; ++j) s += static_cast<float>(qs[j]) * xb[j];
            acc += d * s;
        }
    } else if (type == 3) {
        const int nb = n_in >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 20;
            uint16_t dh, mh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&mh, blk + 2, 2);
            const float d = f16_to_f32(dh);
            const float m = f16_to_f32(mh);
            const uint8_t* qs = blk + 4;
            const float* xb = x + b * 32;
            float s = 0.0f, sx = 0.0f;
            for (int j = 0; j < 16; ++j) {
                const uint8_t qb = qs[j];
                const float x0 = xb[j];
                const float x1 = xb[j + 16];
                s  += static_cast<float>(qb & 0xF) * x0 + static_cast<float>(qb >> 4) * x1;
                sx += x0 + x1;
            }
            acc += d * s + m * sx;
        }
    }
    return acc;
}

inline uint16_t f32_to_f16(float f) {   // to nearest even, overflow to infinity
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const float a = std::fabs(f);
    if (!(a < 65520.0f)) return static_cast<uint16_t>(sign | (a != a ? 0x7E00u : 0x7C00u));
    if (a < 6.103515625e-05f) return static_cast<uint16_t>(sign | static_cast<uint32_t>(std::nearbyint(a * 16777216.0f)));
    u &= 0x7FFFFFFFu;
    const uint32_t rest = u & 0x1FFFu;
    uint32_t h = (u >> 13) - (112u << 10);
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

void row_to_f32(int type, const uint8_t* src, float* dst, int n) {
    if (type == 0) std::memcpy(dst, src, static_cast<size_t>(n) * 4);
    else if (type == 1 || type == 30) {
        for (int i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + static_cast<size_t>(i) * 2, 2);
            dst[i] = type == 1 ? f16_to_f32(h) : bf16_to_f32(h);
        }
    } else {   // Q8_0, Q4_1
        for (int b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + static_cast<size_t>(b) * (type == 8 ? 34 : 20);
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = f16_to_f32(dh), lo = f16_to_f32(mh);
            for (int j = 0; j < 32; ++j)
                dst[b * 32 + j] = type == 8 ? d * static_cast<float>(static_cast<int8_t>(p[2 + j]))
                                            : d * static_cast<float>(j < 16 ? p[4 + j] & 0xF : p[4 + j - 16] >> 4) + lo;
        }
    }
}

struct TensorInfo {
    std::vector<int64_t> dims;
    int type = 0;
    uint64_t offset = 0;
    size_t nbytes = 0;
};

struct RawTensor {
    const uint8_t* data = nullptr;
    int type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t row_bytes = 0;
};

struct LayerWeights {
    RawTensor ln1_w, ln1_b, ln2_w, ln2_b;
    RawTensor q_w, q_b, k_w, k_b, v_w, v_b, out_w, out_b;
    RawTensor ffn_up_w, ffn_up_b, ffn_down_w, ffn_down_b;
};

std::vector<float> to_f32(const RawTensor& t, size_t count) {   // a plain-float tensor of `count` values
    if (!t.data || (t.type != 0 && t.type != 1 && t.type != 30)) throw std::runtime_error("mmproj: a float tensor was expected");
    std::vector<float> v(count);
    row_to_f32(t.type, t.data, v.data(), static_cast<int>(count));
    return v;
}

void linear_batch(const RawTensor& w, const float* bias, const float* x, float* y, int T, int n_threads) {
    const int N = w.n_out;
    const int K = w.n_in;
    if (T <= 0 || N <= 0) return;
    const int workers = std::max(1, std::min(n_threads, N));
    auto run_range = [&](int r0, int r1) {
        for (int n = r0; n < r1; ++n) {
            const uint8_t* wrow = w.data + static_cast<size_t>(n) * w.row_bytes;
            const float b = bias ? bias[n] : 0.0f;
            for (int t = 0; t < T; ++t) {
                y[static_cast<size_t>(t) * N + n] = dot_row(w.type, wrow, x + static_cast<size_t>(t) * K, K) + b;
            }
        }
    };
    if (workers <= 1) {
        run_range(0, N);
        return;
    }
    std::vector<std::thread> pool;
    pool.reserve(workers);
    const int per = (N + workers - 1) / workers;
    for (int i = 0; i < workers; ++i) {
        const int r0 = i * per;
        const int r1 = std::min(N, r0 + per);
        if (r0 < r1) pool.emplace_back(run_range, r0, r1);
    }
    for (auto& th : pool) th.join();
}

void layer_norm_batch(const float* x, const float* w, const float* b, float* y, int T, int H, float eps) {
    for (int t = 0; t < T; ++t) {
        const float* xr = x + static_cast<size_t>(t) * H;
        float* yr = y + static_cast<size_t>(t) * H;
        double mean = 0.0;
        for (int i = 0; i < H; ++i) mean += xr[i];
        mean /= static_cast<double>(H);
        double var = 0.0;
        for (int i = 0; i < H; ++i) {
            const double d = xr[i] - mean;
            var += d * d;
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(H)) + eps);
        for (int i = 0; i < H; ++i) {
            yr[i] = (xr[i] - static_cast<float>(mean)) * inv * w[i] + (b ? b[i] : 0.0f);
        }
    }
}

} // namespace

struct GlimmerVision::Impl {
    std::vector<uint8_t> file_buf;
    std::unordered_map<std::string, TensorInfo> tensors;
    uint64_t data_offset = 0;

    int image_size = 896;
    int patch_size = 14;
    int merge_size = 2;
    int n_embd = 1536;
    int n_ff = 8960;
    int n_layers = 50;
    int n_head = 16;
    int proj_dim = 6656;
    float eps = 1e-5f;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std_v[3] = {0.5f, 0.5f, 0.5f};

    RawTensor patch_w0, patch_w1, pos_embd;
    RawTensor pre_ln_w, pre_ln_b, post_ln_w, post_ln_b;
    RawTensor mm0, mm1, mm2;
    std::vector<LayerWeights> layers;
    std::vector<float> patch, pos, pre_w, pre_b;   // the patch embedding [n_embd][3 P^2] (a picture fills both frames), ...
    float out_eps = 1e-5f;
    std::unique_ptr<VisionGpu> gpu;

    RawTensor get_tensor(const std::string& name, bool required = true) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        const auto& ti = it->second;
        size_t elems = 1;
        for (int64_t d : ti.dims) {
            if (d < 1 || static_cast<size_t>(d) > file_buf.size() / elems) throw std::runtime_error("mmproj tensor has a bad shape: " + name);
            elems *= static_cast<size_t>(d);
        }
        const size_t need = elems / static_cast<size_t>(ti.dims[0]) * ggml_row_bytes(ti.type, static_cast<int>(ti.dims[0]));
        if (need == 0) throw std::runtime_error("mmproj tensor has a type this encoder does not read: " + name);
        if (data_offset > file_buf.size() || ti.offset > file_buf.size() - data_offset || need > file_buf.size() - data_offset - ti.offset)
            throw std::runtime_error("mmproj tensor is outside the file: " + name);
        RawTensor r;
        r.data = file_buf.data() + data_offset + ti.offset;
        r.type = ti.type;
        if (ti.dims.size() == 1) {
            r.n_in = static_cast<int>(ti.dims[0]);
            r.n_out = 1;
        } else if (ti.dims.size() >= 2) {
            r.n_in = static_cast<int>(ti.dims[0]);
            r.n_out = static_cast<int>(ti.dims[1]);
        }
        r.row_bytes = ggml_row_bytes(r.type, r.n_in);
        return r;
    }

};

GlimmerVision::GlimmerVision() : impl_(std::make_unique<Impl>()) {}
GlimmerVision::~GlimmerVision() = default;

bool GlimmerVision::load(const std::string& mmproj_gguf, std::string& err) {
    FILE* f = std::fopen(mmproj_gguf.c_str(), "rb");
    if (!f) { err = "cannot open mmproj: " + mmproj_gguf; return false; }
#ifdef _WIN32
    _fseeki64(f, 0, SEEK_END);
    const int64_t fsz = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    const int64_t fsz = ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    if (fsz <= 24) { std::fclose(f); err = "mmproj too small"; return false; }
    impl_->file_buf.resize(static_cast<size_t>(fsz));
    const size_t nread = std::fread(impl_->file_buf.data(), 1, static_cast<size_t>(fsz), f);
    std::fclose(f);
    if (nread != static_cast<size_t>(fsz)) { err = "short read on mmproj"; return false; }

    size_t p = 0;
    auto rd_bytes = [&](void* dst, size_t n) -> bool {
        if (p + n > impl_->file_buf.size()) return false;
        std::memcpy(dst, impl_->file_buf.data() + p, n);
        p += n;
        return true;
    };
    auto rd_u32 = [&](uint32_t& v) { return rd_bytes(&v, 4); };
    auto rd_i32 = [&](int32_t& v) { return rd_bytes(&v, 4); };
    auto rd_f32 = [&](float& v) { return rd_bytes(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return rd_bytes(&v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
        uint64_t n = 0;
        if (!rd_u64(n) || p + n > impl_->file_buf.size()) return false;
        s.assign(reinterpret_cast<const char*>(impl_->file_buf.data() + p), static_cast<size_t>(n));
        p += static_cast<size_t>(n);
        return true;
    };
    auto val_sz = [](uint32_t ty) -> size_t {
        switch (ty) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
        }
    };

    char magic[4];
    uint32_t ver = 0;
    uint64_t nt = 0, nkv = 0;
    if (!rd_bytes(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd_u32(ver) || !rd_u64(nt) || !rd_u64(nkv)) {
        err = "invalid GGUF header in mmproj";
        return false;
    }

    for (uint64_t i = 0; i < nkv; ++i) {
        std::string k;
        uint32_t ty = 0;
        if (!rd_str(k) || !rd_u32(ty)) { err = "truncated mmproj metadata"; return false; }
        if (ty == 8) {
            std::string s;
            if (!rd_str(s)) { err = "truncated mmproj string"; return false; }
        } else if (ty == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!rd_u32(et) || !rd_u64(n)) { err = "truncated mmproj array"; return false; }
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j) { std::string s; if (!rd_str(s)) return false; }
            } else if (et == 6 && n == 3 && (k == "clip.vision.image_mean" || k == "clip.vision.image_std")) {
                float arr[3] = {};
                if (!rd_bytes(arr, 12)) return false;
                if (k == "clip.vision.image_mean") std::memcpy(impl_->mean, arr, 12);
                else std::memcpy(impl_->std_v, arr, 12);
            } else {
                p += static_cast<size_t>(n) * val_sz(et);
            }
        } else if (ty == 4) {
            uint32_t v = 0; rd_u32(v);
            if (k == "clip.vision.projection_dim") impl_->proj_dim = static_cast<int>(v);
            else if (k == "clip.vision.image_size") impl_->image_size = static_cast<int>(v);
            else if (k == "clip.vision.patch_size") impl_->patch_size = static_cast<int>(v);
            else if (k == "clip.vision.embedding_length") impl_->n_embd = static_cast<int>(v);
            else if (k == "clip.vision.feed_forward_length") impl_->n_ff = static_cast<int>(v);
            else if (k == "clip.vision.block_count") impl_->n_layers = static_cast<int>(v);
            else if (k == "clip.vision.attention.head_count") impl_->n_head = static_cast<int>(v);
            else if (k == "clip.vision.spatial_merge_size") impl_->merge_size = static_cast<int>(v);
        } else if (ty == 5) {
            int32_t v = 0; rd_i32(v);
        } else if (ty == 6) {
            float v = 0.0f; rd_f32(v);
            if (k == "clip.vision.attention.layer_norm_epsilon") impl_->eps = v;
        } else {
            p += val_sz(ty);
        }
    }

    impl_->tensors.clear();
    for (uint64_t i = 0; i < nt; ++i) {
        std::string name;
        uint32_t nd = 0, tt = 0;
        uint64_t off = 0;
        if (!rd_str(name) || !rd_u32(nd)) { err = "truncated mmproj tensor info"; return false; }
        TensorInfo ti;
        ti.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            uint64_t dv = 0;
            if (!rd_u64(dv)) return false;
            ti.dims[d] = static_cast<int64_t>(dv);
        }
        if (!rd_u32(tt) || !rd_u64(off)) return false;
        ti.type = static_cast<int>(tt);
        ti.offset = off;
        impl_->tensors.emplace(std::move(name), std::move(ti));
    }

    // GGUF data section starts aligned to 32 bytes
    impl_->data_offset = (static_cast<uint64_t>(p) + 31ULL) & ~31ULL;

    try {
        impl_->patch_w0 = impl_->get_tensor("v.patch_embd.weight");
        impl_->patch_w1 = impl_->get_tensor("v.patch_embd.weight.1", false);
        impl_->pos_embd = impl_->get_tensor("v.position_embd.weight");
        impl_->pre_ln_w = impl_->get_tensor("v.pre_ln.weight");
        impl_->pre_ln_b = impl_->get_tensor("v.pre_ln.bias");
        impl_->post_ln_w = impl_->get_tensor("v.post_ln.weight");
        impl_->post_ln_b = impl_->get_tensor("v.post_ln.bias");
        impl_->mm0 = impl_->get_tensor("mm.0.weight");
        impl_->mm1 = impl_->get_tensor("mm.1.weight");
        impl_->mm2 = impl_->get_tensor("mm.2.weight");
        impl_->layers.resize(impl_->n_layers);
        for (int l = 0; l < impl_->n_layers; ++l) {
            const std::string pfx = "v.blk." + std::to_string(l) + ".";
            auto& lw = impl_->layers[l];
            lw.ln1_w = impl_->get_tensor(pfx + "ln1.weight");
            lw.ln1_b = impl_->get_tensor(pfx + "ln1.bias");
            lw.ln2_w = impl_->get_tensor(pfx + "ln2.weight");
            lw.ln2_b = impl_->get_tensor(pfx + "ln2.bias");
            lw.q_w = impl_->get_tensor(pfx + "attn_q.weight");
            lw.q_b = impl_->get_tensor(pfx + "attn_q.bias");
            lw.k_w = impl_->get_tensor(pfx + "attn_k.weight");
            lw.k_b = impl_->get_tensor(pfx + "attn_k.bias");
            lw.v_w = impl_->get_tensor(pfx + "attn_v.weight");
            lw.v_b = impl_->get_tensor(pfx + "attn_v.bias");
            lw.out_w = impl_->get_tensor(pfx + "attn_out.weight");
            lw.out_b = impl_->get_tensor(pfx + "attn_out.bias");
            lw.ffn_up_w = impl_->get_tensor(pfx + "ffn_up.weight");
            lw.ffn_up_b = impl_->get_tensor(pfx + "ffn_up.bias");
            lw.ffn_down_w = impl_->get_tensor(pfx + "ffn_down.weight");
            lw.ffn_down_b = impl_->get_tensor(pfx + "ffn_down.bias");
        }
        Impl& m = *impl_;
        const int H = m.n_embd, pk = 3 * m.patch_size * m.patch_size, mm = m.merge_size * m.merge_size;
        if (H < 1 || m.n_head < 1 || H % m.n_head || (H / m.n_head) % 4 || m.patch_size < 1 || m.merge_size < 1)
            throw std::runtime_error("mmproj: unsupported vision geometry");
        auto elems = [&](const std::string& name) {
            int64_t n = 1;
            for (int64_t d : m.tensors.at(name).dims) n *= d;
            return n;
        };
        auto shape = [](const RawTensor& t, int in, int out, const char* what) {
            if (t.n_in != in || t.n_out != out) throw std::runtime_error(std::string("mmproj: unexpected shape of ") + what);
        };
        if (elems("v.patch_embd.weight") != static_cast<int64_t>(H) * pk ||
            (m.patch_w1.data && elems("v.patch_embd.weight.1") != static_cast<int64_t>(H) * pk))
            throw std::runtime_error("mmproj: unexpected shape of the patch embedding");
        const int side = static_cast<int>(std::lround(std::sqrt(static_cast<double>(m.pos_embd.n_out))));
        shape(m.pos_embd, H, side * side, "the position table");
        shape(m.mm0, mm * H, m.mm0.n_out, "mm.0");
        shape(m.mm1, m.mm0.n_out, m.mm0.n_out, "mm.1");
        shape(m.mm2, m.mm0.n_out, m.proj_dim, "mm.2");
        auto vec = [&](const RawTensor& t, int n, const char* what) {
            shape(t, n, 1, what);
            if (t.type != 0) throw std::runtime_error(std::string("mmproj: fp32 expected for ") + what);
        };
        for (const RawTensor* t : {&m.pre_ln_w, &m.pre_ln_b, &m.post_ln_w, &m.post_ln_b}) vec(*t, H, "a norm");
        for (const auto& l : m.layers) {
            for (const RawTensor* t : {&l.ln1_w, &l.ln1_b, &l.ln2_w, &l.ln2_b, &l.q_b, &l.k_b, &l.v_b, &l.out_b, &l.ffn_down_b})
                vec(*t, H, "a layer's norm or bias");
            vec(l.ffn_up_b, m.n_ff, "ffn_up.bias");
            for (const RawTensor* t : {&l.q_w, &l.k_w, &l.v_w, &l.out_w}) shape(*t, H, H, "an attention matrix");
            shape(l.ffn_up_w, H, m.n_ff, "ffn_up");
            shape(l.ffn_down_w, m.n_ff, H, "ffn_down");
        }
        m.patch = to_f32(m.patch_w0, static_cast<size_t>(H) * pk);
        if (m.patch_w1.data) {
            const std::vector<float> second = to_f32(m.patch_w1, m.patch.size());
            for (size_t i = 0; i < second.size(); ++i) m.patch[i] += second[i];
        }
        m.pos = to_f32(m.pos_embd, static_cast<size_t>(H) * m.pos_embd.n_out);
        m.pre_w = to_f32(m.pre_ln_w, static_cast<size_t>(H));
        m.pre_b = to_f32(m.pre_ln_b, static_cast<size_t>(H));
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    loaded_ = true;
    return true;
}

namespace {

template <class Fn> void parallel_rows(int n, int n_threads, const Fn& fn) {   // fn(first, last)
    const int per = std::max(1, (n + n_threads - 1) / n_threads);
    std::vector<std::thread> pool;
    for (int a = 0; a < n; a += per) pool.emplace_back([&fn, a, b = std::min(n, a + per)] { fn(a, b); });
    for (auto& t : pool) t.join();
}

// The size transformers' MuseGlimmerImageProcessor picks: whole cells (28 pixels), the count of rows and columns nearest the
// picture's shape, at most max_cells of them.
void plan_cells(int w, int h, int cell, int max_cells, int& rows, int& cols) {
    double ih = static_cast<double>(h) / cell, iw = static_cast<double>(w) / cell;
    const double ratio = iw / ih, want = static_cast<double>(h) / w;
    if (ih * iw > max_cells) {
        ih = std::sqrt(max_cells / ratio);
        iw = ih * ratio;
    }
    double best = 1e300;
    rows = cols = 0;
    for (const double r : {std::floor(ih), std::ceil(ih)})
        for (const double c : {std::floor(iw), std::ceil(iw)}) {
            if (r < 1 || c < 1 || r * c > max_cells || std::fabs(r / c - want) >= best) continue;
            best = std::fabs(r / c - want);
            rows = static_cast<int>(r);
            cols = static_cast<int>(c);
        }
    if (rows == 0) {   // a strip one cell wide and longer than the limit
        rows = std::min(max_cells, std::max(1, static_cast<int>(std::nearbyint(ih))));
        cols = std::min(max_cells / rows, std::max(1, static_cast<int>(std::nearbyint(iw))));
    }
}

// One axis of an antialiased Lanczos (a = 3) resize, Pillow's and torchvision's weights: src [lines][in][3 interleaved] read
// with a stride, dst likewise, rounded to 8 bits as they do.
void resize_axis(const uint8_t* src, uint8_t* dst, int in, int out, int lines, size_t step, size_t src_line, size_t dst_line,
                 int n_threads) {
    const double scale = static_cast<double>(in) / out, fs = std::max(1.0, scale), support = 3.0 * fs;
    auto lanczos = [](double x) {
        if (x <= -3.0 || x >= 3.0) return 0.0;
        if (x == 0.0) return 1.0;
        const double a = x * 3.14159265358979323846;
        return 3.0 * std::sin(a) * std::sin(a / 3.0) / (a * a);
    };
    parallel_rows(out, n_threads, [&](int o0, int o1) {
        std::vector<float> w;
        for (int o = o0; o < o1; ++o) {
            const double c = (o + 0.5) * scale;
            const int a = std::max(0, static_cast<int>(c - support + 0.5)), b = std::min(in, static_cast<int>(c + support + 0.5));
            double total = 0.0;
            w.assign(static_cast<size_t>(b - a), 0.0f);
            for (int i = a; i < b; ++i) total += lanczos((i + 0.5 - c) / fs);
            for (int i = a; i < b; ++i) w[static_cast<size_t>(i - a)] = static_cast<float>(lanczos((i + 0.5 - c) / fs) / total);
            for (int l = 0; l < lines; ++l)
                for (int ch = 0; ch < 3; ++ch) {
                    const uint8_t* s = src + static_cast<size_t>(l) * src_line + ch;
                    float v = 0.0f;
                    for (int i = a; i < b; ++i) v += w[static_cast<size_t>(i - a)] * s[static_cast<size_t>(i) * step];
                    dst[static_cast<size_t>(l) * dst_line + static_cast<size_t>(o) * step + ch] =
                        static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, std::floor(v + 0.5f))));
                }
        }
    });
}

// Two bilinear taps for position i of `size` in a table of `side` entries (align_corners false; outside the table is zero).
void taps(int i, int size, int side, int t[2], float w[2]) {
    const float at = (static_cast<float>(i) + 0.5f) * side / size - 0.5f, lo = std::floor(at);
    for (int o = 0; o < 2; ++o) {
        const int raw = static_cast<int>(lo) + o;
        w[o] = (raw >= 0 && raw < side) ? (o ? at - lo : 1.0f - (at - lo)) : 0.0f;
        t[o] = std::min(std::max(raw, 0), side - 1);
    }
}

constexpr int kWindow = 32;   // patches a side of an attention window
// The release's vision_config.layer_types: every fourth layer and the last see the whole picture, the others their window
// (the GGUF does not say).
bool full_layer(int l, int layers) { return l % 4 == 3 || l == layers - 1; }

}  // namespace

bool GlimmerVision::use_gpu(size_t spare_bytes, float out_eps, std::string& why) {
    if (!loaded_) { why = "not loaded"; return false; }
    Impl& m = *impl_;
    m.out_eps = out_eps;
    VisionDims d;
    d.width = m.n_embd; d.ff = m.n_ff; d.heads = m.n_head; d.layers = m.n_layers; d.merge = m.merge_size;
    d.proj_hidden = m.mm0.n_out; d.out = m.proj_dim; d.eps = m.eps; d.out_eps = out_eps;
    const int max_patches = kGpuTokens * m.merge_size * m.merge_size;
    const size_t need = VisionGpu::bytes(d, max_patches);
    if (need > spare_bytes) {
        why = "needs " + std::to_string(need >> 20) + " MiB of device memory, " + std::to_string(spare_bytes >> 20) + " MiB are free";
        return false;
    }
    auto gpu = VisionGpu::create(d, max_patches, why);
    if (!gpu) return false;
    const int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    auto half = [&](const RawTensor& t) {
        std::vector<uint16_t> h(static_cast<size_t>(t.n_out) * t.n_in);
        parallel_rows(t.n_out, n_threads, [&](int a, int b) {
            std::vector<float> row(static_cast<size_t>(t.n_in));
            for (int r = a; r < b; ++r) {
                row_to_f32(t.type, t.data + static_cast<size_t>(r) * t.row_bytes, row.data(), t.n_in);
                for (int i = 0; i < t.n_in; ++i) h[static_cast<size_t>(r) * t.n_in + i] = f32_to_f16(row[static_cast<size_t>(i)]);
            }
        });
        return h;
    };
    auto vec = [&](const RawTensor& t) { return to_f32(t, static_cast<size_t>(t.n_in)); };
    for (int l = 0; l < m.n_layers; ++l) {
        const auto& w = m.layers[static_cast<size_t>(l)];
        VisionLayerHost h;
        h.q = half(w.q_w); h.k = half(w.k_w); h.v = half(w.v_w); h.o = half(w.out_w); h.up = half(w.ffn_up_w); h.down = half(w.ffn_down_w);
        h.qb = vec(w.q_b); h.kb = vec(w.k_b); h.vb = vec(w.v_b); h.ob = vec(w.out_b); h.upb = vec(w.ffn_up_b); h.downb = vec(w.ffn_down_b);
        h.ln1w = vec(w.ln1_w); h.ln1b = vec(w.ln1_b); h.ln2w = vec(w.ln2_w); h.ln2b = vec(w.ln2_b);
        if (!gpu->set_layer(l, h, why)) return false;
    }
    if (!gpu->set_tail(vec(m.post_ln_w), vec(m.post_ln_b), half(m.mm0), half(m.mm1), half(m.mm2), why)) return false;
    m.gpu = std::move(gpu);
    m.layers.clear();                     // the card has them: give the file's memory back
    m.tensors.clear();
    std::vector<uint8_t>().swap(m.file_buf);
    return true;
}

bool GlimmerVision::on_gpu() const { return impl_->gpu != nullptr; }

int GlimmerVision::max_tokens() const { return on_gpu() ? kGpuTokens : kCpuTokens; }

bool GlimmerVision::image_tokens(const std::string& image_path, int& n, std::string& err) const {
    int w = 0, h = 0, c = 0, rows = 0, cols = 0;
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    if (!stbi_info(image_path.c_str(), &w, &h, &c) || w < 1 || h < 1) { err = "failed to decode image: " + image_path; return false; }
    plan_cells(w, h, impl_->patch_size * impl_->merge_size, max_tokens(), rows, cols);
    n = rows * cols;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }
    const Impl& m = *impl_;
    int img_w = 0, img_h = 0, img_c = 0;
    std::unique_ptr<unsigned char, decltype(&stbi_image_free)> raw(stbi_load(image_path.c_str(), &img_w, &img_h, &img_c, 3), &stbi_image_free);
    if (!raw || img_w < 1 || img_h < 1) { err = "failed to decode image: " + image_path; return false; }

    const int P = m.patch_size, H = m.n_embd, I = m.n_ff, n_head = m.n_head, head_dim = H / n_head, M = m.merge_size;
    const int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    int rows = 0, cols = 0;
    plan_cells(img_w, img_h, P * M, max_tokens(), rows, cols);
    const int gh = rows * M, gw = cols * M, n_patches = gh * gw, S_h = gh * P, S_w = gw * P;

    // resize, the width first
    std::vector<uint8_t> px(raw.get(), raw.get() + static_cast<size_t>(img_w) * img_h * 3);
    raw.reset();
    if (S_w != img_w) {
        std::vector<uint8_t> t(static_cast<size_t>(S_w) * img_h * 3);
        resize_axis(px.data(), t.data(), img_w, S_w, img_h, 3, static_cast<size_t>(img_w) * 3, static_cast<size_t>(S_w) * 3, n_threads);
        px.swap(t);
    }
    if (S_h != img_h) {
        std::vector<uint8_t> t(static_cast<size_t>(S_w) * S_h * 3);
        resize_axis(px.data(), t.data(), img_h, S_h, S_w, static_cast<size_t>(S_w) * 3, 3, 3, n_threads);
        px.swap(t);
    }

    // the patches in window order
    std::vector<int32_t> order;
    std::vector<int> wins;
    order.reserve(static_cast<size_t>(n_patches));
    for (int wy = 0; wy < gh; wy += kWindow)
        for (int wx = 0; wx < gw; wx += kWindow) {
            const int y1 = std::min(gh, wy + kWindow), x1 = std::min(gw, wx + kWindow);
            for (int y = wy; y < y1; ++y)
                for (int x = wx; x < x1; ++x) order.push_back(y * gw + x);
            wins.push_back((y1 - wy) * (x1 - wx));
        }

    // patch embedding + position + LayerNorm
    const int patch_k = 3 * P * P;
    const int pos_g = static_cast<int>(std::lround(std::sqrt(static_cast<double>(m.pos_embd.n_out))));
    std::vector<float> x(static_cast<size_t>(n_patches) * H);
    parallel_rows(n_patches, n_threads, [&](int a, int b) {
        std::vector<float> patch(static_cast<size_t>(patch_k)), e(static_cast<size_t>(H));
        for (int i = a; i < b; ++i) {
            const int r = order[static_cast<size_t>(i)], py = r / gw, pxl = r % gw;
            for (int c = 0; c < 3; ++c)
                for (int y = 0; y < P; ++y)
                    for (int k = 0; k < P; ++k)
                        patch[static_cast<size_t>((c * P + y) * P + k)] =
                            (px[(static_cast<size_t>(py * P + y) * S_w + pxl * P + k) * 3 + c] / 255.0f - m.mean[c]) / m.std_v[c];
            // The release reads the table for raster patch r at (r / gh, r % gh) of a gw x gh grid.
            int ta[2], tb[2];
            float wa[2], wb[2];
            taps(r / gh, gw, pos_g, ta, wa);
            taps(r % gh, gh, pos_g, tb, wb);
            for (int h = 0; h < H; ++h)
                e[static_cast<size_t>(h)] = dot_row(0, reinterpret_cast<const uint8_t*>(m.patch.data() + static_cast<size_t>(h) * patch_k),
                                                    patch.data(), patch_k);
            for (int u = 0; u < 2; ++u)
                for (int v = 0; v < 2; ++v) {
                    const float w = wa[u] * wb[v];
                    const float* t = m.pos.data() + static_cast<size_t>(ta[u] * pos_g + tb[v]) * H;
                    for (int h = 0; h < H; ++h) e[static_cast<size_t>(h)] += w * t[h];
                }
            layer_norm_batch(e.data(), m.pre_w.data(), m.pre_b.data(), x.data() + static_cast<size_t>(i) * H, 1, H, m.eps);
        }
    });

    const int n_tok = rows * cols;
    out.n_tokens = n_tok;
    out.nx = cols;
    out.ny = rows;
    out.proj_dim = m.proj_dim;
    out.emb.resize(static_cast<size_t>(n_tok) * m.proj_dim);
    if (m.gpu) {
        std::vector<char> full(static_cast<size_t>(m.n_layers));
        for (int l = 0; l < m.n_layers; ++l) full[static_cast<size_t>(l)] = full_layer(l, m.n_layers);
        return m.gpu->run(x.data(), order, wins, full, gh, gw, out.emb.data(), err);
    }

    const size_t cells = static_cast<size_t>(n_patches) * H;
    std::vector<float> norm(cells), q(cells), k(cells), v(cells), attn_out(cells), branch(cells), ffn(static_cast<size_t>(n_patches) * I);
    auto f32 = [](const RawTensor& t) { return reinterpret_cast<const float*>(t.data); };
    auto ln = [&](const RawTensor& w, const RawTensor& b, const std::vector<float>& src, std::vector<float>& dst) {
        parallel_rows(n_patches, n_threads, [&](int a, int e) {
            layer_norm_batch(src.data() + static_cast<size_t>(a) * H, f32(w), f32(b), dst.data() + static_cast<size_t>(a) * H, e - a, H, m.eps);
        });
    };
    auto gelu = [&](std::vector<float>& t) {
        parallel_rows(static_cast<int>(t.size() / 1024), n_threads, [&](int a, int e) {
            for (size_t i = static_cast<size_t>(a) * 1024; i < static_cast<size_t>(e) * 1024; ++i) t[i] = gelu_f32(t[i]);
        });
        for (size_t i = t.size() / 1024 * 1024; i < t.size(); ++i) t[i] = gelu_f32(t[i]);
    };
    // 2D rotary: a head's first half turns by the column + 1, its second by the row + 1 (the GGUF keeps the pairs adjacent)
    const int half_d = head_dim / 2, qtr_d = half_d / 2;
    std::vector<float> freq(static_cast<size_t>(qtr_d));
    for (int i = 0; i < qtr_d; ++i) freq[static_cast<size_t>(i)] = std::pow(10000.0f, -static_cast<float>(2 * i) / half_d);
    auto rope = [&](std::vector<float>& t) {
        parallel_rows(n_patches, n_threads, [&](int a, int e) {
            std::vector<float> cs(static_cast<size_t>(half_d)), sn(static_cast<size_t>(half_d));
            for (int i = a; i < e; ++i) {
                const int r = order[static_cast<size_t>(i)];
                for (int p = 0; p < half_d; ++p) {
                    const float ang = static_cast<float>((p < qtr_d ? r % gw : r / gw) + 1) * freq[static_cast<size_t>(p % qtr_d)];
                    cs[static_cast<size_t>(p)] = std::cos(ang);
                    sn[static_cast<size_t>(p)] = std::sin(ang);
                }
                for (int hd = 0; hd < n_head; ++hd) {
                    float* w = t.data() + static_cast<size_t>(i) * H + hd * head_dim;
                    for (int p = 0; p < half_d; ++p) {
                        const float x0 = w[2 * p], x1 = w[2 * p + 1];
                        w[2 * p] = x0 * cs[static_cast<size_t>(p)] - x1 * sn[static_cast<size_t>(p)];
                        w[2 * p + 1] = x0 * sn[static_cast<size_t>(p)] + x1 * cs[static_cast<size_t>(p)];
                    }
                }
            }
        });
    };
    const std::vector<int> whole{n_patches};
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int l = 0; l < m.n_layers; ++l) {
        const auto& lw = m.layers[static_cast<size_t>(l)];
        ln(lw.ln1_w, lw.ln1_b, x, norm);
        linear_batch(lw.q_w, f32(lw.q_b), norm.data(), q.data(), n_patches, n_threads);
        linear_batch(lw.k_w, f32(lw.k_b), norm.data(), k.data(), n_patches, n_threads);
        linear_batch(lw.v_w, f32(lw.v_b), norm.data(), v.data(), n_patches, n_threads);
        rope(q);
        rope(k);
        int first = 0;
        for (const int len : full_layer(l, m.n_layers) ? whole : wins) {
            parallel_rows(len, n_threads, [&](int a, int e) {
                std::vector<float> scores(static_cast<size_t>(len));
                for (int t = first + a; t < first + e; ++t)
                    for (int hd = 0; hd < n_head; ++hd) {
                        const size_t d0 = static_cast<size_t>(hd) * head_dim;
                        const uint8_t* qt = reinterpret_cast<const uint8_t*>(q.data() + static_cast<size_t>(t) * H + d0);
                        float mx = -1e30f, sum = 0.0f;
                        for (int s = 0; s < len; ++s) {
                            scores[static_cast<size_t>(s)] = attn_scale * dot_row(0, qt, k.data() + static_cast<size_t>(first + s) * H + d0, head_dim);
                            mx = std::max(mx, scores[static_cast<size_t>(s)]);
                        }
                        for (float& s : scores) sum += (s = std::exp(s - mx));
                        float* ot = attn_out.data() + static_cast<size_t>(t) * H + d0;
                        std::fill(ot, ot + head_dim, 0.0f);
                        for (int s = 0; s < len; ++s) {
                            const float w = scores[static_cast<size_t>(s)] / sum;
                            const float* vs = v.data() + static_cast<size_t>(first + s) * H + d0;
                            for (int d = 0; d < head_dim; ++d) ot[d] += w * vs[d];
                        }
                    }
            });
            first += len;
        }
        linear_batch(lw.out_w, f32(lw.out_b), attn_out.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < cells; ++i) x[i] += branch[i];
        ln(lw.ln2_w, lw.ln2_b, x, norm);
        linear_batch(lw.ffn_up_w, f32(lw.ffn_up_b), norm.data(), ffn.data(), n_patches, n_threads);
        gelu(ffn);
        linear_batch(lw.ffn_down_w, f32(lw.ffn_down_b), ffn.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < cells; ++i) x[i] += branch[i];
    }
    ln(m.post_ln_w, m.post_ln_b, x, norm);

    // the merge x merge squares, channel first, in raster order
    const int mm = M * M, merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    for (int i = 0; i < n_patches; ++i) {
        const int r = order[static_cast<size_t>(i)], py = r / gw, pxl = r % gw;
        float* dst = merged.data() + static_cast<size_t>(py / M * cols + pxl / M) * merged_dim + (py % M) * M + pxl % M;
        const float* src = norm.data() + static_cast<size_t>(i) * H;
        for (int c = 0; c < H; ++c) dst[c * mm] = src[c];
    }
    std::vector<float> h0(static_cast<size_t>(n_tok) * m.mm0.n_out), h1(static_cast<size_t>(n_tok) * m.mm1.n_out);
    linear_batch(m.mm0, nullptr, merged.data(), h0.data(), n_tok, n_threads);
    gelu(h0);
    linear_batch(m.mm1, nullptr, h0.data(), h1.data(), n_tok, n_threads);
    gelu(h1);
    linear_batch(m.mm2, nullptr, h1.data(), out.emb.data(), n_tok, n_threads);
    for (int t = 0; t < n_tok; ++t) {   // the text model's embeddings enter at RMS 1, and so do the picture's
        float* e = out.emb.data() + static_cast<size_t>(t) * m.proj_dim;
        double sum = 0.0;
        for (int i = 0; i < m.proj_dim; ++i) sum += static_cast<double>(e[i]) * e[i];
        const float inv = 1.0f / std::sqrt(static_cast<float>(sum / m.proj_dim) + m.out_eps);
        for (int i = 0; i < m.proj_dim; ++i) e[i] *= inv;
    }
    return true;
}

}  // namespace strata::glimmer
