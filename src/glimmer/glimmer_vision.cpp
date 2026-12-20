// engine/src/glimmer/glimmer_vision.cpp - Native CPU/RAM vision encoder for Muse-Glimmer 1.5 mmproj GGUF

#include "glimmer_vision.hpp"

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

    RawTensor get_tensor(const std::string& name, bool required = true) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            if (required) throw std::runtime_error("mmproj missing tensor: " + name);
            return RawTensor{};
        }
        const auto& ti = it->second;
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

    const float* get_f32(const std::string& name) const {
        return reinterpret_cast<const float*>(get_tensor(name).data);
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
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }

    proj_dim_ = impl_->proj_dim;
    image_size_ = impl_->image_size;
    loaded_ = true;
    return true;
}

bool GlimmerVision::encode_image_file(const std::string& image_path, VisionImageResult& out, std::string& err) const {
    if (!loaded_) { err = "vision encoder not loaded"; return false; }

    int img_w = 0, img_h = 0, img_c = 0;
    unsigned char* raw = stbi_load(image_path.c_str(), &img_w, &img_h, &img_c, 3);
    if (!raw) { err = "failed to decode image: " + image_path; return false; }

    const int P = impl_->patch_size;
    const int H = impl_->n_embd;
    const int I = impl_->n_ff;
    const int n_head = impl_->n_head;
    const int head_dim = H / n_head;
    const int M = impl_->merge_size;
    const int align = P * M; // 28 for P=14, M=2
    const int req = std::max(img_w, img_h);
    const int S = std::max(align * 8, std::min(impl_->image_size, ((req + align - 1) / align) * align));
    const int grid = S / P;
    const int n_patches = grid * grid;
    const int n_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));

    // Bilinear resize to S x S and normalize with (x/255 - mean) / std
    std::vector<float> pix(static_cast<size_t>(3) * S * S);
    for (int y = 0; y < S; ++y) {
        const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(S) - 0.5f;
        const int y0 = std::max(0, std::min(img_h - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(img_h - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int x = 0; x < S; ++x) {
            const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(S) - 0.5f;
            const int x0 = std::max(0, std::min(img_w - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(img_w - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            for (int c = 0; c < 3; ++c) {
                const float v00 = raw[(y0 * img_w + x0) * 3 + c];
                const float v01 = raw[(y0 * img_w + x1) * 3 + c];
                const float v10 = raw[(y1 * img_w + x0) * 3 + c];
                const float v11 = raw[(y1 * img_w + x1) * 3 + c];
                const float v0 = v00 + (v01 - v00) * fx;
                const float v1 = v10 + (v11 - v10) * fx;
                const float v = (v0 + (v1 - v0) * fy) / 255.0f;
                pix[(static_cast<size_t>(c) * S + y) * S + x] = (v - impl_->mean[c]) / impl_->std_v[c];
            }
        }
    }
    stbi_image_free(raw);

    // Patch embedding: [n_patches, H]
    const int patch_k = 3 * P * P;
    const float* pw0 = reinterpret_cast<const float*>(impl_->patch_w0.data);
    const float* pw1 = impl_->patch_w1.data ? reinterpret_cast<const float*>(impl_->patch_w1.data) : nullptr;
    std::vector<float> x(static_cast<size_t>(n_patches) * H, 0.0f);
    std::vector<float> patch_buf(static_cast<size_t>(patch_k));

    for (int py = 0; py < grid; ++py) {
        for (int px = 0; px < grid; ++px) {
            const int pid = py * grid + px;
            for (int c = 0; c < 3; ++c) {
                for (int dy = 0; dy < P; ++dy) {
                    const size_t src = (static_cast<size_t>(c) * S + (py * P + dy)) * S + (px * P);
                    std::memcpy(patch_buf.data() + (c * P + dy) * P, pix.data() + src, P * sizeof(float));
                }
            }
            float* dst = x.data() + static_cast<size_t>(pid) * H;
            for (int h = 0; h < H; ++h) {
                const float* w0 = pw0 + static_cast<size_t>(h) * patch_k;
                float acc = 0.0f;
                for (int k = 0; k < patch_k; ++k) acc += w0[k] * patch_buf[k];
                if (pw1) {
                    const float* w1 = pw1 + static_cast<size_t>(h) * patch_k;
                    for (int k = 0; k < patch_k; ++k) acc += w1[k] * patch_buf[k];
                }
                dst[h] = acc;
            }
        }
    }

    // Add learned position embeddings (bilinearly interpolated from 32x32 if grid != 32)
    const int pos_n = impl_->pos_embd.n_out;
    const int pos_g = static_cast<int>(std::round(std::sqrt(static_cast<double>(pos_n))));
    const float* pe = reinterpret_cast<const float*>(impl_->pos_embd.data);
    for (int py = 0; py < grid; ++py) {
        const float sy = (static_cast<float>(py) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
        const int y0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sy))));
        const int y1 = std::min(pos_g - 1, y0 + 1);
        const float fy = std::max(0.0f, std::min(1.0f, sy - static_cast<float>(y0)));
        for (int px = 0; px < grid; ++px) {
            const float sx = (static_cast<float>(px) + 0.5f) * static_cast<float>(pos_g) / static_cast<float>(grid) - 0.5f;
            const int x0 = std::max(0, std::min(pos_g - 1, static_cast<int>(std::floor(sx))));
            const int x1 = std::min(pos_g - 1, x0 + 1);
            const float fx = std::max(0.0f, std::min(1.0f, sx - static_cast<float>(x0)));
            const float* p00 = pe + static_cast<size_t>(y0 * pos_g + x0) * H;
            const float* p01 = pe + static_cast<size_t>(y0 * pos_g + x1) * H;
            const float* p10 = pe + static_cast<size_t>(y1 * pos_g + x0) * H;
            const float* p11 = pe + static_cast<size_t>(y1 * pos_g + x1) * H;
            float* dst = x.data() + static_cast<size_t>(py * grid + px) * H;
            for (int h = 0; h < H; ++h) {
                const float v0 = p00[h] + (p01[h] - p00[h]) * fx;
                const float v1 = p10[h] + (p11[h] - p10[h]) * fx;
                dst[h] += v0 + (v1 - v0) * fy;
            }
        }
    }

    // Pre-LN
    std::vector<float> norm(static_cast<size_t>(n_patches) * H);
    std::vector<float> q(static_cast<size_t>(n_patches) * H);
    std::vector<float> k(static_cast<size_t>(n_patches) * H);
    std::vector<float> v(static_cast<size_t>(n_patches) * H);
    std::vector<float> attn_out(static_cast<size_t>(n_patches) * H);
    std::vector<float> branch(static_cast<size_t>(n_patches) * H);
    std::vector<float> ffn(static_cast<size_t>(n_patches) * I);

    layer_norm_batch(x.data(), reinterpret_cast<const float*>(impl_->pre_ln_w.data),
                     reinterpret_cast<const float*>(impl_->pre_ln_b.data),
                     x.data(), n_patches, H, impl_->eps);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    for (int l = 0; l < impl_->n_layers; ++l) {
        const auto& lw = impl_->layers[l];
        layer_norm_batch(x.data(), reinterpret_cast<const float*>(lw.ln1_w.data),
                         reinterpret_cast<const float*>(lw.ln1_b.data),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(lw.q_w, reinterpret_cast<const float*>(lw.q_b.data), norm.data(), q.data(), n_patches, n_threads);
        linear_batch(lw.k_w, reinterpret_cast<const float*>(lw.k_b.data), norm.data(), k.data(), n_patches, n_threads);
        linear_batch(lw.v_w, reinterpret_cast<const float*>(lw.v_b.data), norm.data(), v.data(), n_patches, n_threads);

        // 2D RoPE (rope_base=10000): first half of head_dim uses 1-indexed width pos, second half uses height pos.
        const int half_d = head_dim >> 1;
        const int qtr_d = half_d >> 1;
        auto apply_rope_2d = [&](float* buf) {
            for (int t = 0; t < n_patches; ++t) {
                const float pos_w = static_cast<float>((t % grid) + 1);
                const float pos_h = static_cast<float>((t / grid) + 1);
                for (int hd = 0; hd < n_head; ++hd) {
                    float* vptr = buf + static_cast<size_t>(t) * H + hd * head_dim;
                    for (int i = 0; i < qtr_d; ++i) {
                        const float freq = std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(half_d));
                        const float aw = pos_w * freq;
                        const float cw = std::cos(aw), sw = std::sin(aw);
                        const float x0 = vptr[2 * i], x1 = vptr[2 * i + 1];
                        vptr[2 * i]     = x0 * cw - x1 * sw;
                        vptr[2 * i + 1] = x0 * sw + x1 * cw;

                        const float ah = pos_h * freq;
                        const float ch = std::cos(ah), sh = std::sin(ah);
                        const float y0 = vptr[half_d + 2 * i], y1 = vptr[half_d + 2 * i + 1];
                        vptr[half_d + 2 * i]     = y0 * ch - y1 * sh;
                        vptr[half_d + 2 * i + 1] = y0 * sh + y1 * ch;
                    }
                }
            }
        };
        apply_rope_2d(q.data());
        apply_rope_2d(k.data());

        // Multi-head bidirectional self-attention
        std::vector<std::thread> pool;
        const int heads_per = std::max(1, (n_head + n_threads - 1) / n_threads);
        for (int th = 0; th < n_threads; ++th) {
            const int h0 = th * heads_per;
            const int h1 = std::min(n_head, h0 + heads_per);
            if (h0 >= h1) break;
            pool.emplace_back([&, h0, h1]() {
                std::vector<float> scores(static_cast<size_t>(n_patches));
                for (int hd = h0; hd < h1; ++hd) {
                    const int d0 = hd * head_dim;
                    for (int t = 0; t < n_patches; ++t) {
                        const float* qt = q.data() + static_cast<size_t>(t) * H + d0;
                        float mx = -1e30f;
                        for (int s = 0; s < n_patches; ++s) {
                            const float* ks = k.data() + static_cast<size_t>(s) * H + d0;
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; ++d) dot += qt[d] * ks[d];
                            dot *= attn_scale;
                            scores[s] = dot;
                            if (dot > mx) mx = dot;
                        }
                        float sum = 0.0f;
                        for (int s = 0; s < n_patches; ++s) {
                            scores[s] = std::exp(scores[s] - mx);
                            sum += scores[s];
                        }
                        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float* ot = attn_out.data() + static_cast<size_t>(t) * H + d0;
                        for (int d = 0; d < head_dim; ++d) ot[d] = 0.0f;
                        for (int s = 0; s < n_patches; ++s) {
                            const float w = scores[s] * inv;
                            const float* vs = v.data() + static_cast<size_t>(s) * H + d0;
                            for (int d = 0; d < head_dim; ++d) ot[d] += w * vs[d];
                        }
                    }
                }
            });
        }
        for (auto& th : pool) th.join();

        linear_batch(lw.out_w, reinterpret_cast<const float*>(lw.out_b.data), attn_out.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];

        layer_norm_batch(x.data(), reinterpret_cast<const float*>(lw.ln2_w.data),
                         reinterpret_cast<const float*>(lw.ln2_b.data),
                         norm.data(), n_patches, H, impl_->eps);
        linear_batch(lw.ffn_up_w, reinterpret_cast<const float*>(lw.ffn_up_b.data), norm.data(), ffn.data(), n_patches, n_threads);
        for (float& val : ffn) val = gelu_f32(val);
        linear_batch(lw.ffn_down_w, reinterpret_cast<const float*>(lw.ffn_down_b.data), ffn.data(), branch.data(), n_patches, n_threads);
        for (size_t i = 0; i < x.size(); ++i) x[i] += branch[i];
    }

    // Post-LN
    layer_norm_batch(x.data(), reinterpret_cast<const float*>(impl_->post_ln_w.data),
                     reinterpret_cast<const float*>(impl_->post_ln_b.data),
                     x.data(), n_patches, H, impl_->eps);

    // 2x2 pixel-shuffle downsample -> [nx * ny, H * 4] CHANNEL-OUTER: out[c*(ds*ds)+s]
    const int nx = grid / M;
    const int ny = grid / M;
    const int n_tok = nx * ny;
    const int mm = M * M;
    const int merged_dim = mm * H;
    std::vector<float> merged(static_cast<size_t>(n_tok) * merged_dim);
    for (int my = 0; my < ny; ++my) {
        for (int mx = 0; mx < nx; ++mx) {
            float* dst = merged.data() + static_cast<size_t>(my * nx + mx) * merged_dim;
            int s = 0;
            for (int dy = 0; dy < M; ++dy) {
                for (int dx = 0; dx < M; ++dx) {
                    const float* src = x.data() + static_cast<size_t>((my * M + dy) * grid + (mx * M + dx)) * H;
                    for (int c = 0; c < H; ++c) {
                        dst[c * mm + s] = src[c];
                    }
                    ++s;
                }
            }
        }
    }

    // Projector: mm.0 (GELU) -> mm.1 (GELU) -> mm.2
    std::vector<float> h0(static_cast<size_t>(n_tok) * impl_->mm0.n_out);
    std::vector<float> h1(static_cast<size_t>(n_tok) * impl_->mm1.n_out);
    out.n_tokens = n_tok;
    out.nx = nx;
    out.ny = ny;
    out.proj_dim = impl_->mm2.n_out;
    out.emb.resize(static_cast<size_t>(n_tok) * out.proj_dim);

    linear_batch(impl_->mm0, nullptr, merged.data(), h0.data(), n_tok, n_threads);
    for (float& val : h0) val = gelu_f32(val);
    linear_batch(impl_->mm1, nullptr, h0.data(), h1.data(), n_tok, n_threads);
    for (float& val : h1) val = gelu_f32(val);
    linear_batch(impl_->mm2, nullptr, h1.data(), out.emb.data(), n_tok, n_threads);
    return true;
}

} // namespace strata::glimmer
