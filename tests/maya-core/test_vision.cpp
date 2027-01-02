// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - tools/mtmd/mtmd-image.cpp (smart_resize, the bicubic
// resampler), tools/mtmd/mtmd-subcontext.cpp (the vision positions), tools/mtmd/mtmd.cpp (the text positions),
// tools/mtmd/mtmd-model.cpp (the mmproj checks), ggml's CPU upscale and rope; the independent tower below follows
// the Hugging Face Qwen3-VL vision model the converter reads (Conv3D patch embedding, interpolated position table,
// rotate_half rotary embedding, softmax attention, tanh GELU, the 2x2 merger).
//
// Tests for the Qwen3-VL vision tower (maya-core/q4_vision.cpp) and the mmproj loader (q4_mmproj.cpp).
//   resize   smart_resize at edge sizes (half to even, the 8..4096-token budget, extreme aspect ratios, tiny and huge
//            pictures) against a float32 emulation of mtmd's arithmetic; the video sizing and the grid snap
//   bicubic  the Pillow-compatible resampler against the direct (double) two-pass formula: within one level, mostly
//            exact; one-pass cases, constant pictures, the copy, the size limits
//   posembd  the align-corners bilinear resize against the direct formula; identity, corners
//   rope     the vision rotary table against Qwen3-VL's formula (inv_freq over d_head/2, h then w); y drives the first
//            quarter of the rotated pairs, x the second
//   merge    the 2x2 merge order, the text positions (t, y, x, z) and the advance max(nx, ny)
//   mmi1     the GENI picture file: parse, truncation, bad magic, trailing bytes, a file read back
//   mmproj   a tiny mmproj written here loads; the 2.2c refusal (deepstack, wrong width) and the other refusals are
//            one line each
//   tower    on that mmproj: an independent double-precision tower agrees with the tower (and with the ggml rounding
//            emulation when given the same roundings); a still picture = two equal frames, bit for bit; 1 and 3
//            threads, bit for bit; F16, BF16 and Q8_0 weights; the dumps; the refusals; prepare()
//   ref      a picture's rows and positions go through q4_ref (ref_span) on a tiny text model whose n_embd the mmproj
//            matches; the text after the picture continues at p0 + max(nx, ny)
//   oracle   tests/maya-core/vision/, the libmtmd goldens (committed: a missing file fails), with the bars of its
//            manifest.json: the converter-written mmproj fixtures (the deepstack one refused); per picture case the
//            sizes nx x ny and the token grid exactly, the resized bytes exactly, the embeddings and the 41 probed
//            activations per chunk; llama.cpp's GELU table at every probed pair; the forced mode on the case whose
//            GELU inputs the golden holds whole; the end-to-end logits on q4tiny-full (bench/qwen4moe, skipped
//            without it) with libmtmd's picture rows, the tower's forced rows and the tower's own, top-1 identical
// Usage: test_vision (from the repository root, as ctest runs it)

#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_vision.h"
#include "q4o.h"

#include "vision/q4v_pictures.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECKF(cond, ...)                                                         \
    do {                                                                          \
        if (!(cond)) {                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);  \
            std::fprintf(stderr, __VA_ARGS__);                                    \
            std::fprintf(stderr, "\n");                                           \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

using vecf = std::vector<float>;
using vecd = std::vector<double>;
using veci = std::vector<int32_t>;

bool exists(const std::string & p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

std::string tmp_dir() {
    static std::string dir;
    if (dir.empty()) {
        const auto t = std::chrono::steady_clock::now().time_since_epoch().count();
        std::error_code ec;
        std::filesystem::path p = std::filesystem::temp_directory_path(ec);
        if (ec) {
            p = ".";
        }
        p /= "q4_test_vision_" + std::to_string((long long) (t % 1000000007));
        std::filesystem::create_directories(p, ec);
        dir = p.string();
    }
    return dir;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// --- deterministic values ------------------------------------------------------------------------------------------

uint64_t splitmix(uint64_t & s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z          = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001B3ull;
    }
    return h;
}

uint64_t fnv1a_bytes(const std::vector<uint8_t> & v) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint8_t c : v) {
        h ^= c;
        h *= 0x100000001B3ull;
    }
    return h;
}

// uniform in [-1, 1)
double sym(uint64_t & s) {
    return (double) (splitmix(s) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

// a picture with ramps and noise in every channel
q4::rgb_image make_rgb(int w, int h, uint64_t key) {
    q4::rgb_image p;
    p.width  = w;
    p.height = h;
    p.rgb.resize((size_t) w * (size_t) h * 3);
    uint64_t s = key * 0x2545F4914F6CDD1Dull + 17;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < 3; ++c) {
                const int ramp = c == 0 ? x * 255 / std::max(1, w - 1) : c == 1 ? y * 255 / std::max(1, h - 1)
                                                                                : (x + y) * 255 / std::max(1, w + h - 2);
                const int n = (int) (splitmix(s) & 0xFF);
                p.rgb[((size_t) y * w + x) * 3 + c] = (uint8_t) ((3 * ramp + n) / 4);
            }
        }
    }
    return p;
}

// --- comparisons ---------------------------------------------------------------------------------------------------

struct cmp {
    double max_abs = 0.0;  // max |got - ref|
    double ref_max = 0.0;  // max |ref|
    size_t n       = 0;
    bool   finite  = true;
    double rel() const { return ref_max > 0.0 ? max_abs / ref_max : max_abs; }
};

template <typename A, typename B> cmp compare(const A * ref, const B * got, size_t n) {
    cmp c;
    c.n = n;
    for (size_t i = 0; i < n; ++i) {
        const double r = (double) ref[i];
        const double g = (double) got[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            c.finite = false;
            continue;
        }
        c.max_abs = std::max(c.max_abs, std::fabs(g - r));
        c.ref_max = std::max(c.ref_max, std::fabs(r));
    }
    return c;
}

template <typename A, typename B> cmp compare(const std::vector<A> & ref, const std::vector<B> & got) {
    if (ref.size() != got.size()) {
        cmp c;
        c.max_abs = INFINITY;
        c.finite  = false;
        return c;
    }
    return compare(ref.data(), got.data(), ref.size());
}

bool same_bits(const vecf & a, const vecf & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool all_finite(const vecf & v) {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// runs fn, expecting q4::error; returns its message ("" when nothing was thrown)
std::string refusal(const std::function<void()> & fn) {
    try {
        fn();
    } catch (const q4::error & e) {
        return e.what()[0] ? e.what() : "(empty message)";
    } catch (const std::exception & e) {
        return std::string("(not a q4::error) ") + e.what();
    }
    return "";
}

bool one_line(const std::string & s) {
    return !s.empty() && s.find('\n') == std::string::npos && s.rfind("(not a q4::error)", 0) != 0;
}

// --- a GGUF writer (little-endian hosts) ---------------------------------------------------------------------------

struct gguf_out {
    struct kv {
        std::string          key;
        std::vector<uint8_t> val;  // type, then the value
    };
    struct tensor {
        std::string          name;
        std::vector<int64_t> ne;
        uint32_t             type = q4::T_F32;
        std::vector<uint8_t> data;
    };
    std::vector<kv>     kvs;
    std::vector<tensor> tensors;

    static void put32(std::vector<uint8_t> & b, uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            b.push_back((uint8_t) (v >> (8 * i)));
        }
    }
    static void put64(std::vector<uint8_t> & b, uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            b.push_back((uint8_t) (v >> (8 * i)));
        }
    }
    static void putstr(std::vector<uint8_t> & b, const std::string & s) {
        put64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    static void putf(std::vector<uint8_t> & b, float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        put32(b, u);
    }

    void set(const std::string & key, std::vector<uint8_t> v) {
        for (kv & k : kvs) {
            if (k.key == key) {
                k.val = std::move(v);
                return;
            }
        }
        kvs.push_back({ key, std::move(v) });
    }
    void erase_kv(const std::string & key) {
        kvs.erase(std::remove_if(kvs.begin(), kvs.end(), [&](const kv & k) { return k.key == key; }), kvs.end());
    }
    void str(const std::string & key, const std::string & v) {
        std::vector<uint8_t> b;
        put32(b, 8);
        putstr(b, v);
        set(key, b);
    }
    void u32(const std::string & key, uint32_t v) {
        std::vector<uint8_t> b;
        put32(b, 4);
        put32(b, v);
        set(key, b);
    }
    void f32(const std::string & key, float v) {
        std::vector<uint8_t> b;
        put32(b, 6);
        putf(b, v);
        set(key, b);
    }
    void boolean(const std::string & key, bool v) {
        std::vector<uint8_t> b;
        put32(b, 7);
        b.push_back(v ? 1 : 0);
        set(key, b);
    }
    void f32_arr(const std::string & key, const vecf & v) {
        std::vector<uint8_t> b;
        put32(b, 9);
        put32(b, 6);
        put64(b, v.size());
        for (float f : v) {
            putf(b, f);
        }
        set(key, b);
    }

    tensor * find(const std::string & name) {
        for (tensor & t : tensors) {
            if (t.name == name) {
                return &t;
            }
        }
        return nullptr;
    }
    void erase(const std::string & name) {
        tensors.erase(std::remove_if(tensors.begin(), tensors.end(), [&](const tensor & t) { return t.name == name; }),
                      tensors.end());
    }
    // stores values (row-major in ggml order, ne[0] contiguous) as `type`; returns the values as stored
    vecf add(const std::string & name, std::vector<int64_t> ne, const vecf & values, uint32_t type) {
        tensor t;
        t.name          = name;
        t.ne            = ne;
        t.type          = type;
        const int64_t n0 = ne[0];
        const int64_t nr = (int64_t) values.size() / n0;
        const uint64_t rb = q4::row_bytes(type, n0);
        t.data.resize((size_t) (rb * (uint64_t) nr));
        vecf back(values.size());
        for (int64_t r = 0; r < nr; ++r) {
            if (type == q4::T_F32) {
                std::memcpy(t.data.data() + r * rb, values.data() + r * n0, (size_t) rb);
            } else {
                q4::quantize_row(type, values.data() + r * n0, t.data.data() + r * rb, n0);
            }
            q4::dequantize_row(type, t.data.data() + r * rb, back.data() + r * n0, n0);
        }
        erase(name);
        tensors.push_back(std::move(t));
        return back;
    }

    std::vector<uint8_t> bytes() const {
        const uint64_t       align = 32;
        std::vector<uint8_t> b;
        put32(b, 0x46554747u);
        put32(b, 3);
        put64(b, tensors.size());
        put64(b, kvs.size());
        for (const kv & k : kvs) {
            putstr(b, k.key);
            b.insert(b.end(), k.val.begin(), k.val.end());
        }
        uint64_t off = 0;
        for (const tensor & t : tensors) {
            putstr(b, t.name);
            put32(b, (uint32_t) t.ne.size());
            for (int64_t d : t.ne) {
                put64(b, (uint64_t) d);
            }
            put32(b, t.type);
            put64(b, off);
            off += (t.data.size() + align - 1) / align * align;
        }
        while (b.size() % align) {
            b.push_back(0);
        }
        for (const tensor & t : tensors) {
            b.insert(b.end(), t.data.begin(), t.data.end());
            while (b.size() % align) {
                b.push_back(0);
            }
        }
        return b;
    }

    std::string save(const std::string & file) const {
        const std::string    path = tmp_dir() + "/" + file;
        const std::vector<uint8_t> b = bytes();
        std::ofstream        f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
        return path;
    }
};

// --- a tiny Qwen3-VL mmproj, as the converter lays it out ----------------------------------------------------------

const float k_mean[3] = { 0.48145466f, 0.4578275f, 0.40821073f };
const float k_std[3]  = { 0.26862954f, 0.26130258f, 0.27577711f };

struct tiny_spec {
    int         E = 32, n_head = 2, F = 64, n_layer = 2, ps = 2, side = 4, Hm = 128, out = 48;
    int         n_deepstack = 0;  // deepstack mergers on layers 1..n_deepstack
    uint32_t    wtype       = q4::T_F32;  // the matrices
    uint32_t    ptype       = q4::T_F32;  // the patch kernels
    bool        post_ln     = true;
    std::string projector   = "qwen3vl_merger";
    int32_t     min_pixels  = 0;  // written when > 0
    int32_t     max_pixels  = 0;
    uint64_t    seed        = 1;
};

struct tiny_mmproj {
    tiny_spec                   s;
    std::map<std::string, vecf> v;  // every tensor's values as stored
    gguf_out                    g;
};

tiny_mmproj make_tiny(const tiny_spec & s) {
    tiny_mmproj m;
    m.s         = s;
    gguf_out & g = m.g;
    g.str("general.architecture", "clip");
    g.boolean("clip.has_vision_encoder", true);
    g.str("clip.projector_type", s.projector);
    g.u32("clip.vision.embedding_length", (uint32_t) s.E);
    g.u32("clip.vision.attention.head_count", (uint32_t) s.n_head);
    g.u32("clip.vision.feed_forward_length", (uint32_t) s.F);
    g.u32("clip.vision.block_count", (uint32_t) s.n_layer);
    g.u32("clip.vision.projection_dim", (uint32_t) s.out);
    g.u32("clip.vision.image_size", (uint32_t) (s.side * s.ps));
    g.u32("clip.vision.patch_size", (uint32_t) s.ps);
    g.f32("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    g.boolean("clip.use_gelu", true);
    g.f32_arr("clip.vision.image_mean", { k_mean[0], k_mean[1], k_mean[2] });
    g.f32_arr("clip.vision.image_std", { k_std[0], k_std[1], k_std[2] });
    g.u32("clip.vision.spatial_merge_size", 2);
    if (s.min_pixels > 0) {
        g.u32("clip.vision.image_min_pixels", (uint32_t) s.min_pixels);
    }
    if (s.max_pixels > 0) {
        g.u32("clip.vision.image_max_pixels", (uint32_t) s.max_pixels);
    }

    // kind: 'l' linear (scale 1/sqrt(fan_in)), 'b' bias, 'w' norm weight, 'n' norm bias, 'e' table
    auto add = [&](const std::string & name, std::vector<int64_t> ne, char kind, double fan_in, uint32_t type) {
        size_t n = 1;
        for (int64_t d : ne) {
            n *= (size_t) d;
        }
        uint64_t st = fnv1a(name) ^ (s.seed * 0x9E3779B97F4A7C15ull);
        vecf     vals(n);
        for (size_t i = 0; i < n; ++i) {
            const double u = sym(st);
            double       x = 0.0;
            switch (kind) {
                case 'l': x = u * std::sqrt(3.0 / fan_in); break;
                case 'b': x = 0.1 * u; break;
                case 'w': x = 1.0 + 0.2 * u; break;
                case 'n': x = 0.1 * u; break;
                default: x = 0.5 * u; break;
            }
            vals[i] = (float) x;
        }
        m.v[name] = g.add(name, ne, vals, type);
    };
    const int64_t E = s.E, F = s.F, ps = s.ps, Hm = s.Hm, O = s.out;
    add("v.patch_embd.weight", { ps, ps, 3, E }, 'l', 2.0 * 3 * ps * ps, s.ptype);
    add("v.patch_embd.weight.1", { ps, ps, 3, E }, 'l', 2.0 * 3 * ps * ps, s.ptype);
    add("v.patch_embd.bias", { E }, 'b', 0, q4::T_F32);
    add("v.position_embd.weight", { E, (int64_t) s.side * s.side }, 'e', 0, q4::T_F32);
    for (int il = 0; il < s.n_layer; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        add(p + "ln1.weight", { E }, 'w', 0, q4::T_F32);
        add(p + "ln1.bias", { E }, 'n', 0, q4::T_F32);
        add(p + "attn_qkv.weight", { E, 3 * E }, 'l', (double) E, s.wtype);
        add(p + "attn_qkv.bias", { 3 * E }, 'b', 0, q4::T_F32);
        add(p + "attn_out.weight", { E, E }, 'l', (double) E, s.wtype);
        add(p + "attn_out.bias", { E }, 'b', 0, q4::T_F32);
        add(p + "ln2.weight", { E }, 'w', 0, q4::T_F32);
        add(p + "ln2.bias", { E }, 'n', 0, q4::T_F32);
        add(p + "ffn_up.weight", { E, F }, 'l', (double) E, s.wtype);
        add(p + "ffn_up.bias", { F }, 'b', 0, q4::T_F32);
        add(p + "ffn_down.weight", { F, E }, 'l', (double) F, s.wtype);
        add(p + "ffn_down.bias", { E }, 'b', 0, q4::T_F32);
    }
    for (int j = 1; j <= s.n_deepstack; ++j) {
        const std::string p = "v.deepstack." + std::to_string(j) + ".";
        add(p + "norm.weight", { 4 * E }, 'w', 0, q4::T_F32);
        add(p + "norm.bias", { 4 * E }, 'n', 0, q4::T_F32);
        add(p + "fc1.weight", { 4 * E, 4 * E }, 'l', 4.0 * E, s.wtype);
        add(p + "fc1.bias", { 4 * E }, 'b', 0, q4::T_F32);
        add(p + "fc2.weight", { 4 * E, O }, 'l', 4.0 * E, s.wtype);
        add(p + "fc2.bias", { O }, 'b', 0, q4::T_F32);
    }
    if (s.post_ln) {
        add("v.post_ln.weight", { E }, 'w', 0, q4::T_F32);
        add("v.post_ln.bias", { E }, 'n', 0, q4::T_F32);
    }
    add("mm.0.weight", { 4 * E, Hm }, 'l', 4.0 * E, s.wtype);
    add("mm.0.bias", { Hm }, 'b', 0, q4::T_F32);
    add("mm.2.weight", { Hm, O }, 'l', (double) Hm, s.wtype);
    add("mm.2.bias", { O }, 'b', 0, q4::T_F32);
    return m;
}

int g_file_no = 0;

std::string save_tiny(const tiny_mmproj & m) {
    return m.g.save("mmproj-" + std::to_string(++g_file_no) + ".gguf");
}

// --- an independent tower in double precision (the HF Qwen3-VL formulation) ----------------------------------------

struct naive_opts {
    bool f16_pixels = false;  // the conv reads F16 pixels (ggml's im2col)
    bool gelu_table = false;  // ggml's F16 GELU table
};

vecd naive_tower(const tiny_mmproj & M, const q4::rgb_image & f0, const q4::rgb_image & f1, const naive_opts & o) {
    const tiny_spec & s  = M.s;
    const int         E  = s.E, ps = s.ps, nh = s.n_head, dh = s.E / s.n_head, side = s.side;
    const int         W  = f0.width, H = f0.height, gx = W / ps, gy = H / ps, N = gx * gy, R = N / 4;
    const double      eps = 1e-6;
    auto V = [&](const std::string & n) -> const vecf & { return M.v.at(n); };

    // the normalized pixel, in float as mtmd computes it
    auto pixel = [&](const q4::rgb_image & im, int c, int y, int x) -> double {
        const float v = (float) im.rgb[((size_t) y * W + x) * 3 + c] / 255.0f;
        float       p = (v - k_mean[c]) / k_std[c];
        if (o.f16_pixels) {
            p = q4::fp16_to_fp32(q4::fp32_to_fp16(p));
        }
        return p;
    };
    auto gelu = [&](double x) -> double {
        if (!o.gelu_table) {
            return 0.5 * x * (1.0 + std::tanh(std::sqrt(2.0 / 3.14159265358979323846) * (x + 0.044715 * x * x * x)));
        }
        const float f = (float) x;
        if (f <= -10.0f) {
            return 0.0;
        }
        if (f >= 10.0f) {
            return f;
        }
        const float h = q4::fp16_to_fp32(q4::fp32_to_fp16(f));
        const float g = 0.5f * h * (1.0f + std::tanh(0.79788456080286535587989211986876f * h * (1.0f + 0.044715f * h * h)));
        return q4::fp16_to_fp32(q4::fp32_to_fp16(g));
    };
    auto layer_norm = [&](const vecd & a, const vecf * w, const vecf * b) {
        double m = 0.0;
        for (double x : a) {
            m += x;
        }
        m /= (double) a.size();
        double var = 0.0;
        for (double x : a) {
            var += (x - m) * (x - m);
        }
        var /= (double) a.size();
        vecd r(a.size());
        for (size_t i = 0; i < a.size(); ++i) {
            r[i] = (a[i] - m) / std::sqrt(var + eps) * (w ? (double) (*w)[i] : 1.0) + (b ? (double) (*b)[i] : 0.0);
        }
        return r;
    };
    auto linear = [&](const vecf & w, const vecf * b, const vecd & in, int n_out) {
        const size_t n_in = in.size();
        vecd         r((size_t) n_out);
        for (int oo = 0; oo < n_out; ++oo) {
            double acc = b ? (double) (*b)[(size_t) oo] : 0.0;
            for (size_t j = 0; j < n_in; ++j) {
                acc += (double) w[(size_t) oo * n_in + j] * in[j];
            }
            r[(size_t) oo] = acc;
        }
        return r;
    };

    // token order: the 2x2 windows row by row, the patches of a window row by row (the processor's flattening)
    veci tpx, tpy;
    for (int by = 0; by < gy / 2; ++by) {
        for (int bx = 0; bx < gx / 2; ++bx) {
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    tpx.push_back(2 * bx + dx);
                    tpy.push_back(2 * by + dy);
                }
            }
        }
    }

    // Conv3D over (frame 0, frame 1) with the two temporal kernel slices, then the interpolated position table
    // (fast_pos_embed_interpolate: linspace(0, side - 1, n) along each axis, bilinear)
    const vecf &      k0 = V("v.patch_embd.weight");
    const vecf &      k1 = V("v.patch_embd.weight.1");
    const vecf &      pb = V("v.patch_embd.bias");
    const vecf &      pt = V("v.position_embd.weight");
    std::vector<vecd> x((size_t) N, vecd((size_t) E));
    auto lin = [](int i, int n, int sd) { return n > 1 ? (double) i * (sd - 1) / (n - 1) : 0.0; };
    for (int i = 0; i < N; ++i) {
        const int    px = tpx[(size_t) i], py = tpy[(size_t) i];
        const double hy = lin(py, gy, side), wx = lin(px, gx, side);
        const int    h0 = (int) hy, w0 = (int) wx;
        const int    h1 = std::min(h0 + 1, side - 1), w1 = std::min(w0 + 1, side - 1);
        const double fy = hy - h0, fx = wx - w0;
        for (int e = 0; e < E; ++e) {
            double acc = pb[(size_t) e];
            for (int t = 0; t < 2; ++t) {
                const vecf &          k  = t ? k1 : k0;
                const q4::rgb_image & fr = t ? f1 : f0;
                for (int c = 0; c < 3; ++c) {
                    for (int kh = 0; kh < ps; ++kh) {
                        for (int kw = 0; kw < ps; ++kw) {
                            acc += (double) k[(size_t) (((e * 3 + c) * ps + kh) * ps + kw)] *
                                   pixel(fr, c, py * ps + kh, px * ps + kw);
                        }
                    }
                }
            }
            auto T = [&](int hh, int ww) { return (double) pt[(size_t) ((hh * side + ww) * E + e)]; };
            acc += (1 - fy) * (1 - fx) * T(h0, w0) + (1 - fy) * fx * T(h0, w1) + fy * (1 - fx) * T(h1, w0) +
                   fy * fx * T(h1, w1);
            x[(size_t) i][(size_t) e] = acc;
        }
    }

    // the rotary angles (VisionRotaryEmbedding over dim = d_head / 2: inv_freq[j] = 10000^(-2j/dim); the row's
    // frequencies, then the column's; rotate_half pairs i and i + d_head/2)
    const int dim   = dh / 2;
    auto      angle = [&](int i, int py, int px) {
        const int q = dim / 2;
        return i < q ? py * std::pow(10000.0, -2.0 * i / dim) : px * std::pow(10000.0, -2.0 * (i - q) / dim);
    };

    for (int il = 0; il < s.n_layer; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        std::vector<vecd> qkv((size_t) N);
        for (int i = 0; i < N; ++i) {
            const vecd h = layer_norm(x[(size_t) i], &V(p + "ln1.weight"), &V(p + "ln1.bias"));
            qkv[(size_t) i] = linear(V(p + "attn_qkv.weight"), &V(p + "attn_qkv.bias"), h, 3 * E);
            for (int part = 0; part < 2; ++part) {
                for (int hh = 0; hh < nh; ++hh) {
                    double * v = qkv[(size_t) i].data() + part * E + hh * dh;
                    for (int j = 0; j < dh / 2; ++j) {
                        const double a  = angle(j, tpy[(size_t) i], tpx[(size_t) i]);
                        const double v0 = v[j], v1 = v[j + dh / 2];
                        v[j]            = v0 * std::cos(a) - v1 * std::sin(a);
                        v[j + dh / 2]   = v1 * std::cos(a) + v0 * std::sin(a);
                    }
                }
            }
        }
        for (int i = 0; i < N; ++i) {
            vecd att((size_t) E, 0.0);
            for (int hh = 0; hh < nh; ++hh) {
                vecd   sc((size_t) N);
                double mx = -INFINITY;
                for (int k = 0; k < N; ++k) {
                    double d = 0.0;
                    for (int j = 0; j < dh; ++j) {
                        d += qkv[(size_t) i][(size_t) (hh * dh + j)] * qkv[(size_t) k][(size_t) (E + hh * dh + j)];
                    }
                    sc[(size_t) k] = d / std::sqrt((double) dh);
                    mx             = std::max(mx, sc[(size_t) k]);
                }
                double sum = 0.0;
                for (double & v : sc) {
                    v = std::exp(v - mx);
                    sum += v;
                }
                for (int k = 0; k < N; ++k) {
                    for (int j = 0; j < dh; ++j) {
                        att[(size_t) (hh * dh + j)] += sc[(size_t) k] / sum * qkv[(size_t) k][(size_t) (2 * E + hh * dh + j)];
                    }
                }
            }
            const vecd ao = linear(V(p + "attn_out.weight"), &V(p + "attn_out.bias"), att, E);
            for (int e = 0; e < E; ++e) {
                x[(size_t) i][(size_t) e] += ao[(size_t) e];
            }
        }
        for (int i = 0; i < N; ++i) {
            const vecd h = layer_norm(x[(size_t) i], &V(p + "ln2.weight"), &V(p + "ln2.bias"));
            vecd       u = linear(V(p + "ffn_up.weight"), &V(p + "ffn_up.bias"), h, s.F);
            for (double & v : u) {
                v = gelu(v);
            }
            const vecd d = linear(V(p + "ffn_down.weight"), &V(p + "ffn_down.bias"), u, E);
            for (int e = 0; e < E; ++e) {
                x[(size_t) i][(size_t) e] += d[(size_t) e];
            }
        }
    }
    if (s.post_ln) {
        for (int i = 0; i < N; ++i) {
            x[(size_t) i] = layer_norm(x[(size_t) i], &V("v.post_ln.weight"), &V("v.post_ln.bias"));
        }
    }
    vecd out;
    for (int r = 0; r < R; ++r) {
        vecd cat;
        for (int k = 0; k < 4; ++k) {
            cat.insert(cat.end(), x[(size_t) (4 * r + k)].begin(), x[(size_t) (4 * r + k)].end());
        }
        vecd h = linear(V("mm.0.weight"), &V("mm.0.bias"), cat, s.Hm);
        for (double & v : h) {
            v = gelu(v);
        }
        const vecd y = linear(V("mm.2.weight"), &V("mm.2.bias"), h, s.out);
        out.insert(out.end(), y.begin(), y.end());
    }
    return out;
}

q4::vision_options vopts(int n_threads, bool rounding = true) {
    q4::vision_options o;
    o.n_threads     = n_threads;
    o.ggml_rounding = rounding;
    return o;
}

q4::ref_options ropts(int n_threads = 2, uint32_t n_ubatch = 512) {
    q4::ref_options o;
    o.n_threads = n_threads;
    o.n_ubatch  = n_ubatch;
    return o;
}

q4::ref_span tspan(int32_t seq, const int32_t * toks, int64_t n, q4::ref_logits lg, const int32_t * pos = nullptr) {
    q4::ref_span s;
    s.seq    = seq;
    s.n      = n;
    s.tokens = toks;
    s.pos    = pos;
    s.logits = lg;
    return s;
}

q4::ref_span espan(int32_t seq, const float * embd, int64_t n, const int32_t * pos4, q4::ref_logits lg) {
    q4::ref_span s;
    s.seq    = seq;
    s.n      = n;
    s.embd   = embd;
    s.pos    = pos4;
    s.logits = lg;
    return s;
}

// =====================================================================================================================
// resize: smart_resize

struct rs_case {
    int w, h, ew, eh;
};

void part_resize() {
    // expected sizes from a float32 emulation of calc_size_preserved_ratio (numpy: rint for round half to even)
    const int32_t F32_ = 32, MN = 8 * 32 * 32, MX = 4096 * 32 * 32;
    const rs_case std_cases[] = {
        { 1, 1, 96, 96 },           { 16, 15, 96, 96 },         { 48, 80, 96, 128 },      { 112, 144, 128, 128 },
        { 32, 32, 96, 96 },         { 33, 33, 96, 96 },         { 64, 128, 64, 128 },     { 90, 90, 96, 96 },
        { 91, 91, 96, 96 },         { 96, 96, 96, 96 },         { 640, 480, 640, 480 },   { 1024, 768, 1024, 768 },
        { 1920, 1080, 1920, 1088 }, { 2048, 2048, 2048, 2048 }, { 2049, 2047, 2048, 2048 }, { 4000, 3000, 2336, 1760 },
        { 8000, 6000, 2336, 1760 }, { 1, 10000, 32, 9984 },     { 10000, 1, 9984, 32 },   { 4000, 100, 4000, 96 },
        { 100, 4000, 96, 4000 },    { 2047, 2049, 2048, 2048 }, { 65535, 3, 65536, 32 },  { 3, 65535, 32, 65536 },
        { 12345, 6789, 2752, 1504 },
    };
    int n = 0;
    for (const rs_case & c : std_cases) {
        const q4::image_size r = q4::vision_smart_resize(c.w, c.h, F32_, MN, MX);
        CHECKF(r.width == c.ew && r.height == c.eh, "%dx%d -> %dx%d, expected %dx%d", c.w, c.h, r.width, r.height,
               c.ew, c.eh);
        const int64_t tok = (int64_t) (r.width / 32) * (r.height / 32);
        CHECKF(r.width % 32 == 0 && r.height % 32 == 0 && tok >= 8 && tok <= 4096, "%dx%d -> %dx%d (%lld tokens)", c.w,
               c.h, r.width, r.height, (long long) tok);
        ++n;
    }
    // without bounds: only the rounding to multiples, half to even (1.5 -> 2, 2.5 -> 2, 3.5 -> 4, 4.5 -> 4)
    const rs_case free_cases[] = { { 48, 80, 64, 64 },     { 112, 144, 128, 128 }, { 16, 15, 32, 32 },
                                   { 80, 48, 64, 64 },     { 144, 112, 128, 128 }, { 176, 208, 192, 192 } };
    for (const rs_case & c : free_cases) {
        const q4::image_size r = q4::vision_smart_resize(c.w, c.h, 32, 0, 0);
        CHECKF(r.width == c.ew && r.height == c.eh, "unbounded %dx%d -> %dx%d, expected %dx%d", c.w, c.h, r.width,
               r.height, c.ew, c.eh);
        ++n;
    }
    // factor 8 (patch 4, the oracle's tiny tower), 8..4096 tokens
    const rs_case f8_cases[] = { { 1, 1, 24, 24 },     { 544, 472, 544, 472 }, { 1000, 1000, 512, 512 },
                                 { 640, 480, 584, 440 }, { 20, 12, 32, 24 },     { 7, 300, 8, 304 },
                                 { 3000, 2000, 624, 416 } };
    for (const rs_case & c : f8_cases) {
        const q4::image_size r = q4::vision_smart_resize(c.w, c.h, 8, 8 * 64, 4096 * 64);
        CHECKF(r.width == c.ew && r.height == c.eh, "factor 8: %dx%d -> %dx%d, expected %dx%d", c.w, c.h, r.width,
               r.height, c.ew, c.eh);
        ++n;
    }
    CHECK(q4::vision_smart_resize(0, 5, 32, MN, MX) == (q4::image_size{ 0, 0 }));
    CHECK(q4::vision_smart_resize(5, -1, 32, MN, MX) == (q4::image_size{ 0, 0 }));
    CHECK(!refusal([] { q4::vision_smart_resize(5, 5, 0, 0, 0); }).empty());

    // video: mtmd_image_preprocessor_qwen3vl::get_video_frame_size (double, 4096..25165824 pixels, temporal 2)
    struct vc {
        int nf, w, h, ew, eh;
    };
    const vc vcases[] = { { 2, 1920, 1080, 1920, 1088 }, { 8, 1920, 1080, 1920, 1088 }, { 64, 1280, 720, 832, 448 },
                          { 1, 10, 10, 64, 64 },         { 3, 20, 2000, 32, 3200 },     { 128, 3840, 2160, 576, 320 },
                          { 2, 16, 16, 64, 64 } };
    for (const vc & c : vcases) {
        const q4::image_size r = q4::vision_video_frame_size(c.nf, c.w, c.h, 32);
        CHECKF(r.width == c.ew && r.height == c.eh, "video %d x %dx%d -> %dx%d, expected %dx%d", c.nf, c.w, c.h,
               r.width, r.height, c.ew, c.eh);
        ++n;
    }
    // frames snapped to the grid: nearest multiple, half to even, at least one factor
    CHECK(q4::vision_snap_to_grid(50, 30, 8) == (q4::image_size{ 48, 32 }));
    CHECK(q4::vision_snap_to_grid(12, 20, 8) == (q4::image_size{ 16, 16 }));
    CHECK(q4::vision_snap_to_grid(3, 3, 8) == (q4::image_size{ 8, 8 }));
    CHECK(q4::vision_snap_to_grid(36, 44, 8) == (q4::image_size{ 32, 48 }));
    std::printf("resize: %d sizes checked\n", n);
}

// =====================================================================================================================
// bicubic: the resampler against the direct formula

double keys_cubic(double x) {
    const double a = -0.5;
    x              = std::fabs(x);
    if (x < 1.0) {
        return (a + 2.0) * x * x * x - (a + 3.0) * x * x + 1.0;
    }
    if (x < 2.0) {
        return a * x * x * x - 5.0 * a * x * x + 8.0 * a * x - 4.0 * a;
    }
    return 0.0;
}

// one pass of Pillow's separable resampling in double: weights of every input pixel centre against the output
// centre, normalized, the value rounded to 8 bits
q4::rgb_image direct_pass(const q4::rgb_image & in, int out_w, int out_h, bool horizontal) {
    q4::rgb_image o;
    o.width  = out_w;
    o.height = out_h;
    o.rgb.resize((size_t) out_w * (size_t) out_h * 3);
    const int    n_in  = horizontal ? in.width : in.height;
    const int    n_out = horizontal ? out_w : out_h;
    const double scale = (double) n_in / n_out;
    const double fs    = std::max(scale, 1.0);
    for (int oo = 0; oo < n_out; ++oo) {
        const double center = (oo + 0.5) * scale;
        vecd         w((size_t) n_in);
        double       ws = 0.0;
        for (int i = 0; i < n_in; ++i) {
            w[(size_t) i] = keys_cubic((i + 0.5 - center) / fs);
            ws += w[(size_t) i];
        }
        const int other = horizontal ? out_h : out_w;
        for (int k = 0; k < other; ++k) {
            for (int c = 0; c < 3; ++c) {
                double acc = 0.0;
                for (int i = 0; i < n_in; ++i) {
                    const int x = horizontal ? i : k, y = horizontal ? k : i;
                    acc += w[(size_t) i] * in.rgb[((size_t) y * in.width + x) * 3 + c];
                }
                const double v  = std::floor(acc / ws + 0.5);
                const int    x  = horizontal ? oo : k, y = horizontal ? k : oo;
                o.rgb[((size_t) y * out_w + x) * 3 + c] = (uint8_t) std::min(255.0, std::max(0.0, v));
            }
        }
    }
    return o;
}

q4::rgb_image direct_resize(const q4::rgb_image & s, int w, int h) {
    q4::rgb_image a = s;
    if (w != a.width) {
        a = direct_pass(a, w, a.height, true);
    }
    if (h != a.height) {
        a = direct_pass(a, a.width, h, false);
    }
    return a;
}

void part_bicubic() {
    struct bc {
        int sw, sh, w, h;
    };
    const bc cases[] = { { 37, 23, 64, 48 }, { 200, 150, 64, 40 }, { 64, 48, 64, 96 }, { 64, 48, 33, 48 },
                         { 5, 3, 128, 2 },   { 31, 97, 16, 200 },  { 62, 62, 64, 64 }, { 600, 520, 544, 472 } };
    size_t n_total = 0, n_exact = 0;
    int    worst = 0;
    for (const bc & c : cases) {
        const q4::rgb_image src = make_rgb(c.sw, c.sh, (uint64_t) (c.sw * 1000 + c.sh));
        const q4::rgb_image got = q4::vision_resize_bicubic(src, c.w, c.h);
        const q4::rgb_image ref = direct_resize(src, c.w, c.h);
        CHECK(got.width == c.w && got.height == c.h && got.rgb.size() == ref.rgb.size());
        int    mx    = 0;
        size_t exact = 0;
        for (size_t i = 0; i < std::min(got.rgb.size(), ref.rgb.size()); ++i) {
            const int d = std::abs((int) got.rgb[i] - (int) ref.rgb[i]);
            mx          = std::max(mx, d);
            exact += d == 0 ? 1 : 0;
        }
        CHECKF(mx <= 1, "%dx%d -> %dx%d: a byte differs by %d from the direct formula", c.sw, c.sh, c.w, c.h, mx);
        n_total += got.rgb.size();
        n_exact += exact;
        worst = std::max(worst, mx);
    }
    CHECKF(n_exact * 100 >= n_total * 95, "only %zu of %zu bytes equal the direct formula", n_exact, n_total);

    // a constant picture stays constant; the same size is a copy
    for (int v : { 0, 1, 77, 254, 255 }) {
        q4::rgb_image c;
        c.width  = 23;
        c.height = 17;
        c.rgb.assign((size_t) 23 * 17 * 3, (uint8_t) v);
        for (const q4::image_size & t : { q4::image_size{ 64, 32 }, q4::image_size{ 8, 8 }, q4::image_size{ 23, 40 } }) {
            const q4::rgb_image r = q4::vision_resize_bicubic(c, t.width, t.height);
            bool                ok = true;
            for (uint8_t b : r.rgb) {
                ok = ok && b == v;
            }
            CHECKF(ok, "constant %d does not stay constant at %dx%d", v, t.width, t.height);
        }
    }
    const q4::rgb_image p = make_rgb(19, 11, 5);
    CHECK(q4::vision_resize_bicubic(p, 19, 11).rgb == p.rgb);
    CHECK(!refusal([&] { q4::vision_resize_bicubic(p, 0, 11); }).empty());
    CHECK(!refusal([&] { q4::vision_resize_bicubic(p, 70000, 11); }).empty());
    q4::rgb_image bad = p;
    bad.rgb.pop_back();
    CHECK(!refusal([&] { q4::vision_resize_bicubic(bad, 8, 8); }).empty());
    std::printf("bicubic: %zu of %zu bytes equal the direct formula (%.3f%%), the others within %d\n", n_exact, n_total,
                100.0 * (double) n_exact / (double) n_total, worst);
}

// =====================================================================================================================
// posembd: the align-corners bilinear resize

void part_posembd() {
    struct pc {
        int sw, sh, dw, dh;
    };
    const pc cases[] = { { 4, 4, 6, 10 }, { 16, 16, 5, 3 }, { 3, 5, 3, 5 }, { 16, 16, 1, 1 }, { 2, 2, 8, 8 },
                         { 48, 48, 68, 59 }, { 16, 16, 136, 118 } };
    const int64_t n   = 7;
    double        err = 0.0;
    for (const pc & c : cases) {
        uint64_t st = (uint64_t) (c.sw * 31 + c.dh);
        vecf     src((size_t) (c.sw * c.sh * n));
        for (float & v : src) {
            v = (float) sym(st);
        }
        vecf dst((size_t) (c.dw * c.dh * n));
        q4::vision_resize_grid_bilinear(src.data(), c.sw, c.sh, n, dst.data(), c.dw, c.dh);
        double mx = 0.0;
        for (int y = 0; y < c.dh; ++y) {
            const double sy = c.dh > 1 && c.sh > 1 ? (double) y * (c.sh - 1) / (c.dh - 1) : (double) y * c.sh / c.dh;
            const int    y0 = std::min((int) std::floor(sy), c.sh - 1), y1 = std::min(y0 + 1, c.sh - 1);
            const double fy = std::min(1.0, std::max(0.0, sy - y0));
            for (int x = 0; x < c.dw; ++x) {
                const double sx = c.dw > 1 && c.sw > 1 ? (double) x * (c.sw - 1) / (c.dw - 1) : (double) x * c.sw / c.dw;
                const int    x0 = std::min((int) std::floor(sx), c.sw - 1), x1 = std::min(x0 + 1, c.sw - 1);
                const double fx = std::min(1.0, std::max(0.0, sx - x0));
                for (int64_t k = 0; k < n; ++k) {
                    auto S = [&](int yy, int xx) { return (double) src[(size_t) ((yy * c.sw + xx) * n + k)]; };
                    const double ref = (1 - fx) * (1 - fy) * S(y0, x0) + fx * (1 - fy) * S(y0, x1) +
                                       (1 - fx) * fy * S(y1, x0) + fx * fy * S(y1, x1);
                    mx = std::max(mx, std::fabs(ref - (double) dst[(size_t) ((y * c.dw + x) * n + k)]));
                }
            }
        }
        CHECKF(mx < 1e-5, "%dx%d -> %dx%d: max |err| %.3g against the direct formula", c.sw, c.sh, c.dw, c.dh, mx);
        err = std::max(err, mx);
        // the corners are the source's corners
        for (int64_t k = 0; k < n; ++k) {
            CHECK(dst[(size_t) k] == src[(size_t) k]);
            if (c.dw > 1 && c.dh > 1) {
                const float a = dst[(size_t) (((c.dh - 1) * c.dw + c.dw - 1) * n + k)];
                const float b = src[(size_t) (((c.sh - 1) * c.sw + c.sw - 1) * n + k)];
                // ggml divides by a float scale factor, so the far corner is the source's within float rounding
                CHECKF(std::fabs(a - b) <= 1e-5f * std::max(1.0f, std::fabs(b)), "%dx%d -> %dx%d: far corner %g vs %g",
                       c.sw, c.sh, c.dw, c.dh, (double) a, (double) b);
            }
        }
        if (c.sw == c.dw && c.sh == c.dh) {
            CHECK(same_bits(src, dst));
        }
    }
    std::printf("posembd: max |err| %.3g against the direct align-corners formula\n", err);
}

// =====================================================================================================================
// rope: the vision rotary table

void part_rope() {
    double err = 0.0;
    for (int d_head : { 16, 24, 72 }) {
        vecf c((size_t) d_head), c2((size_t) d_head);
        const int q = d_head / 4;
        for (const auto & yx : { std::pair<int, int>{ 0, 0 }, { 3, 5 }, { 17, 2 }, { 47, 47 }, { 0, 31 } }) {
            const int y = yx.first, x = yx.second;
            q4::vision_rope_cache(y, x, d_head, c.data());
            for (int i = 0; i < d_head / 2; ++i) {
                // Qwen3-VL: inv_freq[j] = 10000^(-2j / (d_head/2)); the first d_head/4 angles take the row, the next
                // d_head/4 the column
                const double a = i < q ? y * std::pow(10000.0, -4.0 * i / d_head)
                                       : x * std::pow(10000.0, -4.0 * (i - q) / d_head);
                const double e = std::max(std::fabs(std::cos(a) - c[(size_t) (2 * i)]),
                                          std::fabs(std::sin(a) - c[(size_t) (2 * i + 1)]));
                err = std::max(err, e);
                CHECKF(e < 2e-5, "d_head %d, (y %d, x %d), pair %d: err %.3g", d_head, y, x, i, e);
            }
            // the first quarter of the pairs depends on y only, the second on x only
            q4::vision_rope_cache(y, x + 7, d_head, c2.data());
            CHECK(std::memcmp(c.data(), c2.data(), sizeof(float) * (size_t) (2 * q)) == 0);
            q4::vision_rope_cache(y + 7, x, d_head, c2.data());
            CHECK(std::memcmp(c.data() + 2 * q, c2.data() + 2 * q, sizeof(float) * (size_t) (2 * q)) == 0);
            CHECK(std::memcmp(c.data(), c2.data(), sizeof(float) * (size_t) (2 * q)) != 0 || y + 7 == y);
        }
    }
    // a head size that is not a multiple of 4 (ggml's layout: the last pair falls in the third section, which mtmd
    // feeds the row again, from exponent 0)
    vecf c(10);
    q4::vision_rope_cache(3, 5, 10, c.data());
    CHECK(std::fabs(c[8] - std::cos(3.0f)) < 1e-6f && std::fabs(c[9] - std::sin(3.0f)) < 1e-6f);
    CHECK(std::fabs(c[4] - std::cos(5.0f)) < 1e-6f);
    std::printf("rope: max |err| %.3g against the Qwen3-VL rotary formula (positions < 48)\n", err);
}

// =====================================================================================================================
// merge: the merge order and the text positions

void part_merge() {
    const int order[16][2] = { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1, 1 }, { 2, 0 }, { 3, 0 }, { 2, 1 }, { 3, 1 },
                               { 0, 2 }, { 1, 2 }, { 0, 3 }, { 1, 3 }, { 2, 2 }, { 3, 2 }, { 2, 3 }, { 3, 3 } };
    for (int i = 0; i < 16; ++i) {
        CHECKF(q4::vision_patch_index(order[i][0], order[i][1], 4) == i, "patch (%d, %d)", order[i][0], order[i][1]);
    }
    std::vector<int> seen(24, 0);
    for (int py = 0; py < 4; ++py) {
        for (int px = 0; px < 6; ++px) {
            const int64_t i = q4::vision_patch_index(px, py, 6);
            CHECK(i >= 0 && i < 24);
            if (i >= 0 && i < 24) {
                ++seen[(size_t) i];
            }
        }
    }
    CHECK(std::all_of(seen.begin(), seen.end(), [](int k) { return k == 1; }));

    // a 3 x 2 picture at p0 = 5: (5, 5, 5, 0) (5, 5, 6, 0) (5, 5, 7, 0) (5, 6, 5, 0) (5, 6, 6, 0) (5, 6, 7, 0)
    veci       pos(24);
    q4::vision_text_positions(3, 2, 5, pos.data());
    const veci expect = { 5, 5, 5, 0, 5, 5, 6, 0, 5, 5, 7, 0, 5, 6, 5, 0, 5, 6, 6, 0, 5, 6, 7, 0 };
    CHECK(pos == expect);
    CHECK(q4::vision_text_advance(3, 2) == 3 && q4::vision_text_advance(2, 7) == 7 && q4::vision_text_advance(4, 4) == 4);
    std::printf("merge: order, positions and advance checked\n");
}

// =====================================================================================================================
// mmi1: the GENI picture file

void put_le(std::vector<uint8_t> & b, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) {
        b.push_back((uint8_t) (v >> (8 * i)));
    }
}

void part_mmi1() {
    const q4::rgb_image a = make_rgb(4, 2, 1), c = make_rgb(2, 3, 2);
    std::vector<uint8_t> b = { 'M', 'M', 'I', '1' };
    put_le(b, 2, 4);
    put_le(b, 7, 8);
    put_le(b, 4, 4);
    put_le(b, 2, 4);
    b.insert(b.end(), a.rgb.begin(), a.rgb.end());
    put_le(b, 30, 8);
    put_le(b, 2, 4);
    put_le(b, 3, 4);
    b.insert(b.end(), c.rgb.begin(), c.rgb.end());

    const auto p = q4::vision_parse_mmi1(b.data(), b.size());
    CHECK(p.size() == 2);
    if (p.size() == 2) {
        CHECK(p[0].start == 7 && p[0].image.width == 4 && p[0].image.height == 2 && p[0].image.rgb == a.rgb);
        CHECK(p[1].start == 30 && p[1].image.width == 2 && p[1].image.height == 3 && p[1].image.rgb == c.rgb);
    }
    std::vector<uint8_t> t = b;
    t.pop_back();
    CHECK(one_line(refusal([&] { q4::vision_parse_mmi1(t.data(), t.size()); })));
    t = b;
    t.push_back(0);
    CHECK(one_line(refusal([&] { q4::vision_parse_mmi1(t.data(), t.size()); })));
    t    = b;
    t[3] = '2';
    CHECK(one_line(refusal([&] { q4::vision_parse_mmi1(t.data(), t.size()); })));
    t    = b;
    t[8 + 8] = 0;  // width 0
    CHECK(one_line(refusal([&] { q4::vision_parse_mmi1(t.data(), t.size()); })));
    t = { 'M', 'M', 'I', '1' };
    put_le(t, 0xFFFFFFFFu, 4);  // count -1
    CHECK(one_line(refusal([&] { q4::vision_parse_mmi1(t.data(), t.size()); })));
    t = { 'M', 'M', 'I', '1' };
    put_le(t, 0, 4);
    CHECK(q4::vision_parse_mmi1(t.data(), t.size()).empty());

    const std::string path = tmp_dir() + "/pictures.mmi1";
    {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
    }
    const auto r = q4::vision_read_mmi1(path);
    CHECK(r.size() == 2 && r[1].image.rgb == c.rgb);
    CHECK(one_line(refusal([&] { q4::vision_read_mmi1(tmp_dir() + "/absent.mmi1"); })));
    std::printf("mmi1: parse, refusals and a file read back checked\n");
}

// =====================================================================================================================
// mmproj: loading and the refusals

void part_mmproj() {
    const tiny_mmproj m    = make_tiny(tiny_spec{});
    const std::string path = save_tiny(m);
    {
        const auto              mp = q4::mmproj::load(path);
        const q4::mmproj_hparams & h  = mp->hp();
        CHECK(h.projector == "qwen3vl_merger");
        CHECK(h.n_embd == 32 && h.n_head == 2 && h.d_head == 16 && h.n_ff == 64 && h.n_layer == 2);
        CHECK(h.patch_size == 2 && h.n_merge == 2 && h.factor() == 4 && h.n_pos_side == 4);
        CHECK(h.n_mm_hidden == 128 && h.n_out == 48 && h.n_deepstack == 0 && h.n_mmproj_embd() == 48);
        CHECK(h.eps == 1e-6f && h.image_mean[1] == k_mean[1] && h.image_std[2] == k_std[2]);
        CHECK(h.image_min_pixels == 8 * 16 && h.image_max_pixels == 4096 * 16);
        CHECK(mp->w().layers.size() == 2 && mp->w().post_ln_w && !mp->w().pre_ln_w);
        CHECK(mp->describe().size() >= 3 && mp->type_summary().find("f32") != std::string::npos);
        for (const std::string & l : mp->describe()) {
            std::printf("  %s\n", l.c_str());
        }
    }
    // the width check (2.2c): the rows must be the text model's n_embd wide
    {
        q4::mmproj_options o;
        o.n_embd_text = 48;
        CHECK(refusal([&] { q4::mmproj::load(path, o); }).empty());
        o.n_embd_text       = 64;
        const std::string e = refusal([&] { q4::mmproj::load(path, o); });
        CHECKF(one_line(e) && e.find("48") != std::string::npos && e.find("64") != std::string::npos, "%s", e.c_str());
        std::printf("  width 48 vs n_embd 64: %s\n", e.c_str());
    }
    // the pixel budget: the file's min/max-pixels keys are ignored (mtmd's Qwen3-VL case reads neither), and token
    // counts override one end each
    {
        tiny_spec s;
        s.min_pixels = 200;
        s.max_pixels = 5000;
        const std::string p = save_tiny(make_tiny(s));
        const auto        a = q4::mmproj::load(p);
        CHECK(a->hp().image_min_pixels == 8 * 16 && a->hp().image_max_pixels == 4096 * 16);
        q4::mmproj_options o;
        o.image_min_tokens = 10;
        const auto b       = q4::mmproj::load(p, o);
        CHECK(b->hp().image_min_pixels == 160 && b->hp().image_max_pixels == 4096 * 16);
        o.image_max_tokens = 100;
        const auto c       = q4::mmproj::load(p, o);
        CHECK(c->hp().image_min_pixels == 160 && c->hp().image_max_pixels == 1600);
    }
    // deepstack: refused with or without a text model (a Qwen3-VL deepstack mmproj is 48 * (1 + 1) = 96 wide)
    {
        tiny_spec s;
        s.n_deepstack       = 1;
        const std::string p = save_tiny(make_tiny(s));
        const std::string a = refusal([&] { q4::mmproj::load(p); });
        CHECKF(one_line(a) && a.find("deepstack") != std::string::npos, "%s", a.c_str());
        q4::mmproj_options o;
        o.n_embd_text       = 48;
        const std::string b = refusal([&] { q4::mmproj::load(p, o); });
        CHECKF(one_line(b) && b.find("deepstack") != std::string::npos && b.find("96") != std::string::npos &&
                   b.find("llama.cpp refuses it too") != std::string::npos,
               "%s", b.c_str());
        // a width that fits n_embd: llama.cpp takes such a file, the engine refuses it and does not claim otherwise
        o.n_embd_text       = 96;
        const std::string c = refusal([&] { q4::mmproj::load(p, o); });
        CHECKF(one_line(c) && c.find("deepstack") != std::string::npos &&
                   c.find("llama.cpp refuses") == std::string::npos && c.find("llama.cpp would take") != std::string::npos,
               "%s", c.c_str());
        std::printf("  deepstack: %s\n", b.c_str());
    }
    // the other refusals, one line each
    struct bad {
        const char *                    what;
        std::function<void(gguf_out &)> edit;
        const char *                    needle;
    };
    const int64_t E = 32;
    const std::vector<bad> bads = {
        { "another projector", [](gguf_out & g) { g.str("clip.projector_type", "qwen2vl_merger"); }, "qwen3vl_merger" },
        { "no projector", [](gguf_out & g) { g.erase_kv("clip.projector_type"); }, "qwen3vl_merger" },
        { "the projector key of the vision section",
          [](gguf_out & g) {
              g.erase_kv("clip.projector_type");
              g.str("clip.vision.projector_type", "qwen3vl_merger");
          },
          nullptr },
        { "another architecture", [](gguf_out & g) { g.str("general.architecture", "llama"); }, "clip" },
        { "no vision encoder", [](gguf_out & g) { g.boolean("clip.has_vision_encoder", false); }, "vision encoder" },
        { "qkv of the wrong shape",
          [&](gguf_out & g) { g.add("v.blk.1.attn_qkv.weight", { E, 3 * E + 1 }, vecf((size_t) (E * (3 * E + 1))), q4::T_F32); },
          "attn_qkv" },
        { "a missing ffn_down", [](gguf_out & g) { g.erase("v.blk.1.ffn_down.weight"); }, "ffn_down" },
        { "a missing merger", [](gguf_out & g) { g.erase("mm.2.weight"); }, "mm." },
        { "a merger of the wrong width",
          [&](gguf_out & g) { g.add("mm.0.weight", { 2 * E, 128 }, vecf((size_t) (2 * E * 128)), q4::T_F32); }, "mm.0" },
        { "quick GELU", [](gguf_out & g) { g.erase_kv("clip.use_gelu"); }, "GELU" },
        { "SiLU",
          [](gguf_out & g) {
              g.boolean("clip.use_gelu", false);
              g.boolean("clip.use_silu", true);
          },
          "SiLU" },
        { "heads of 2", [](gguf_out & g) { g.u32("clip.vision.attention.head_count", 16); }, "heads" },
        { "merge 3", [](gguf_out & g) { g.u32("clip.vision.spatial_merge_size", 3); }, "spatial_merge_size" },
        { "a position table that is not square",
          [&](gguf_out & g) { g.add("v.position_embd.weight", { E, 15 }, vecf((size_t) (E * 15)), q4::T_F32); },
          "square" },
        { "a gated FFN",
          [&](gguf_out & g) { g.add("v.blk.0.ffn_gate.weight", { E, 64 }, vecf((size_t) (E * 64)), q4::T_F32); }, "gate" },
        { "a class embedding", [&](gguf_out & g) { g.add("v.class_embd", { E }, vecf((size_t) E), q4::T_F32); }, "class" },
        { "no epsilon", [](gguf_out & g) { g.erase_kv("clip.vision.attention.layer_norm_epsilon"); }, "epsilon" },
        { "a short image_mean", [](gguf_out & g) { g.f32_arr("clip.vision.image_mean", { 0.5f, 0.5f }); }, "image_mean" },
        { "a zero image_std", [](gguf_out & g) { g.f32_arr("clip.vision.image_std", { 0.5f, 0.0f, 0.5f }); }, "deviation" },
    };
    int n_refused = 0;
    for (const bad & b : bads) {
        tiny_mmproj t = make_tiny(tiny_spec{});
        b.edit(t.g);
        const std::string p = save_tiny(t);
        const std::string e = refusal([&] { q4::mmproj::load(p); });
        if (b.needle == nullptr) {
            CHECKF(e.empty(), "%s: refused: %s", b.what, e.c_str());
            continue;
        }
        CHECKF(one_line(e) && e.find(b.needle) != std::string::npos, "%s: \"%s\"", b.what, e.c_str());
        n_refused += one_line(e) ? 1 : 0;
    }
    {
        const std::string p = tmp_dir() + "/not-a-gguf.gguf";
        std::ofstream(p) << "hello";
        CHECK(one_line(refusal([&] { q4::mmproj::load(p); })));
    }
    // GLM-5.3-Flash (glm5next / glm5-next / glm53 / glm-dsa) mmproj support
    {
        const int64_t gE = 32, gH = 2, gD = 16, gF = 64, gO = 48, gHm = 96, gPs = 2;
        const int     gL = 2;
        auto make_glm5next = [&](const std::string & proj_name) {
            gguf_out g;
            g.str("general.architecture", "clip");
            g.boolean("clip.has_vision_encoder", true);
            g.str("clip.projector_type", proj_name);
            g.boolean("clip.use_silu", true);
            g.u32("clip.vision.image_size", 28);
            g.u32("clip.vision.patch_size", static_cast<uint32_t>(gPs));
            g.u32("clip.vision.embedding_length", static_cast<uint32_t>(gE));
            g.u32("clip.vision.feed_forward_length", static_cast<uint32_t>(gF));
            g.u32("clip.vision.projection_dim", static_cast<uint32_t>(gO));
            g.u32("clip.vision.block_count", static_cast<uint32_t>(gL));
            g.u32("clip.vision.attention.head_count", static_cast<uint32_t>(gH));
            g.f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
            g.u32("clip.vision.spatial_merge_size", 2);
            g.f32_arr("clip.vision.image_mean", { k_mean[0], k_mean[1], k_mean[2] });
            g.f32_arr("clip.vision.image_std", { k_std[0], k_std[1], k_std[2] });
            g.f32("clip.vision.ffn_clamp", 10.0f);
            g.u32("clip.vision.image_min_tokens", 16);
            g.u32("clip.vision.image_max_tokens", 256);

            g.add("v.patch_embd.weight", { gPs, gPs, 3, gE }, vecf(static_cast<size_t>(gPs * gPs * 3 * gE), 0.05f), q4::T_F16);
            g.add("v.patch_embd.weight.1", { gPs, gPs, 3, gE }, vecf(static_cast<size_t>(gPs * gPs * 3 * gE), 0.05f), q4::T_F16);
            g.add("v.patch_embd.bias", { gE }, vecf(static_cast<size_t>(gE), 0.0f), q4::T_F32);
            for (int il = 0; il < gL; ++il) {
                const std::string p = "v.blk." + std::to_string(il) + ".";
                g.add(p + "ln1.weight", { gE }, vecf(static_cast<size_t>(gE), 1.0f), q4::T_F32);
                g.add(p + "ln2.weight", { gE }, vecf(static_cast<size_t>(gE), 1.0f), q4::T_F32);
                g.add(p + "attn_qkv.weight", { gE, 3 * gE }, vecf(static_cast<size_t>(gE * 3 * gE), 0.02f), q4::T_F16);
                g.add(p + "attn_qkv.bias", { 3 * gE }, vecf(static_cast<size_t>(3 * gE), 0.0f), q4::T_F32);
                g.add(p + "attn_q_norm.weight", { gD }, vecf(static_cast<size_t>(gD), 1.0f), q4::T_F32);
                g.add(p + "attn_k_norm.weight", { gD }, vecf(static_cast<size_t>(gD), 1.0f), q4::T_F32);
                g.add(p + "attn_out.weight", { gE, gE }, vecf(static_cast<size_t>(gE * gE), 0.02f), q4::T_F16);
                g.add(p + "attn_out.bias", { gE }, vecf(static_cast<size_t>(gE), 0.0f), q4::T_F32);
                g.add(p + "ffn_gate.weight", { gE, gF }, vecf(static_cast<size_t>(gE * gF), 0.02f), q4::T_F16);
                g.add(p + "ffn_gate.bias", { gF }, vecf(static_cast<size_t>(gF), 0.0f), q4::T_F32);
                g.add(p + "ffn_up.weight", { gE, gF }, vecf(static_cast<size_t>(gE * gF), 0.02f), q4::T_F16);
                g.add(p + "ffn_up.bias", { gF }, vecf(static_cast<size_t>(gF), 0.0f), q4::T_F32);
                g.add(p + "ffn_down.weight", { gF, gE }, vecf(static_cast<size_t>(gF * gE), 0.02f), q4::T_F16);
                g.add(p + "ffn_down.bias", { gE }, vecf(static_cast<size_t>(gE), 0.0f), q4::T_F32);
            }
            g.add("v.post_ln.weight", { gE }, vecf(static_cast<size_t>(gE), 1.0f), q4::T_F32);
            g.add("mm.patch_merger.weight", { 2, 2, gE, gO }, vecf(static_cast<size_t>(4 * gE * gO), 0.02f), q4::T_F16);
            g.add("mm.patch_merger.bias", { gO }, vecf(static_cast<size_t>(gO), 0.0f), q4::T_F32);
            g.add("mm.model.fc.weight", { gO, gO }, vecf(static_cast<size_t>(gO * gO), 0.02f), q4::T_F16);
            g.add("mm.post_norm.weight", { gO }, vecf(static_cast<size_t>(gO), 1.0f), q4::T_F32);
            g.add("mm.post_norm.bias", { gO }, vecf(static_cast<size_t>(gO), 0.0f), q4::T_F32);
            g.add("mm.gate.weight", { gO, gHm }, vecf(static_cast<size_t>(gO * gHm), 0.02f), q4::T_F16);
            g.add("mm.up.weight", { gO, gHm }, vecf(static_cast<size_t>(gO * gHm), 0.02f), q4::T_F16);
            g.add("mm.down.weight", { gHm, gO }, vecf(static_cast<size_t>(gHm * gO), 0.02f), q4::T_F16);
            return g;
        };
        for (const char * alias : { "glm5next", "glm5-next", "glm53", "glm-dsa" }) {
            const std::string p = make_glm5next(alias).save(std::string("mmproj-") + alias + ".gguf");
            q4::mmproj_options mo;
            mo.n_embd_text = static_cast<uint32_t>(gO);
            const auto mp = q4::mmproj::load(p, mo);
            CHECK(mp->hp().family == q4::mmproj_family::glm4v);
            CHECK(mp->hp().projector == alias);
            CHECK(mp->hp().use_rms_norm && mp->hp().use_swiglu_ffn && mp->hp().use_erf_gelu);
            CHECK(mp->hp().ffn_clamp == 10.0f);
            CHECK(mp->hp().n_out == static_cast<uint32_t>(gO) && mp->hp().n_mm_hidden == static_cast<uint32_t>(gHm));
            CHECK(mp->hp().image_min_pixels == 16 * 16 && mp->hp().image_max_pixels == 256 * 16);
            CHECK(mp->w().layers.size() == static_cast<size_t>(gL));
            CHECK(mp->w().layers[0].q_norm_w != nullptr && mp->w().layers[0].k_norm_w != nullptr);
            CHECK(mp->w().patch_merger_w != nullptr && mp->w().patch_merger_b != nullptr);
            CHECK(mp->w().mm_fc_w != nullptr && mp->w().mm_post_norm_w != nullptr && mp->w().mm_post_norm_b != nullptr);
            CHECK(mp->w().mm_gate_w != nullptr && mp->w().mm_up_w != nullptr && mp->w().mm_down_w != nullptr);
            mo.n_embd_text = static_cast<uint32_t>(gO + 16);
            CHECK(one_line(refusal([&] { q4::mmproj::load(p, mo); })));
        }
    }

    // DeepSeek-V4.1-Flash vision.json + sibling vision.bin -> mmproj_family::moonvit
    {
        const std::filesystem::path vdir = std::filesystem::path(tmp_dir()) / "ds4_vision_ok";
        std::error_code ec;
        std::filesystem::create_directories(vdir, ec);

        const int64_t D = 16, H = 2, I = 32, P = 2, M = 3, O = 24, nL = 2;
        std::vector<uint8_t> bin;
        struct vj_rec {
            std::string          name;
            std::string          dtype;
            uint64_t             off;
            uint64_t             nb;
            std::vector<int64_t> shape;
        };
        std::vector<vj_rec> recs;
        auto put_t = [&](const std::string & name, const std::string & dtype, std::vector<int64_t> shape, uint8_t fill) {
            const uint64_t elem_b = (dtype == "F32") ? 4u : 2u;
            uint64_t n = 1;
            for (int64_t d : shape) n *= static_cast<uint64_t>(d);
            const uint64_t nb = n * elem_b;
            const uint64_t off = bin.size();
            bin.resize(static_cast<size_t>(off + nb), fill);
            const size_t pad = (256u - (bin.size() % 256u)) % 256u;
            bin.resize(bin.size() + pad, 0u);
            recs.push_back({ name, dtype, off, nb, std::move(shape) });
        };

        put_t("aligner.w1.bias", "BF16", { O }, 0x11);
        put_t("aligner.w1.weight", "BF16", { O, D * M * M }, 0x12);
        put_t("aligner.w2.bias", "BF16", { O }, 0x13);
        put_t("aligner.w2.weight", "F32", { O, O }, 0x14);
        for (int64_t il = 0; il < nL; ++il) {
            const std::string b = "vision.blocks." + std::to_string(il) + ".";
            put_t(b + "norm1.weight", "BF16", { D }, 0x21);
            put_t(b + "norm2.weight", "BF16", { D }, 0x22);
            put_t(b + "attn.wqkv.weight", "BF16", { 3 * D, D }, 0x23);
            put_t(b + "attn.wqkv.bias", "BF16", { 3 * D }, 0x24);
            put_t(b + "attn.wo.weight", "BF16", { D, D }, 0x25);
            put_t(b + "attn.wo.bias", "BF16", { D }, 0x26);
            put_t(b + "mlp.w1.weight", "BF16", { 2 * I, D }, 0x27);
            put_t(b + "mlp.w2.weight", "BF16", { D, I }, 0x28);
        }
        put_t("vision.norm.weight", "BF16", { D }, 0x31);
        put_t("vision.patch_embed.proj.bias", "BF16", { D }, 0x32);
        put_t("vision.patch_embed.proj.weight", "BF16", { D, 3 * P * P }, 0x33);
        put_t("image_start", "BF16", { O }, 0x41);
        put_t("image_newline", "BF16", { O }, 0x42);
        put_t("image_end", "BF16", { O }, 0x43);

        {
            std::ofstream bf(vdir / "vision.bin", std::ios::binary);
            bf.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
        }
        auto build_vj = [&](const std::vector<vj_rec> & list, const std::string & extra_cfg = "") {
            std::ostringstream os;
            os << "{\"from\":\"test-ds4\",\"config\":{"
               << "\"vision.num_hidden_layers\":" << nL
               << ",\"vision.hidden_size\":" << D
               << ",\"vision.num_attention_heads\":" << H
               << ",\"vision.intermediate_size\":" << I
               << ",\"vision.patch_size\":" << P
               << ",\"vision.rope_theta\":10000"
               << ",\"vision.downsample_ratio\":" << M
               << ",\"vision.max_image_tokens\":512"
               << ",\"vision.min_pixels\":576"
               << ",\"image_token_id\":129264"
               << extra_cfg
               << "},\"tensors\":[";
            for (size_t i = 0; i < list.size(); ++i) {
                if (i) os << ",";
                os << "[\"" << list[i].name << "\",\"" << list[i].dtype << "\","
                   << list[i].off << "," << list[i].nb << ",[";
                for (size_t d = 0; d < list[i].shape.size(); ++d) {
                    if (d) os << ",";
                    os << list[i].shape[d];
                }
                os << "]]";
            }
            os << "]}";
            return os.str();
        };
        const std::string valid_json = build_vj(recs);
        {
            std::ofstream jf(vdir / "vision.json", std::ios::binary);
            jf << valid_json;
        }

        q4::mmproj_options mo;
        mo.n_embd_text = static_cast<uint32_t>(O);
        for (const std::string & load_arg : { (vdir / "vision.json").string(), vdir.string() }) {
            const auto mp = q4::mmproj::load(load_arg, mo);
            CHECK(mp->hp().family == q4::mmproj_family::moonvit);
            CHECK(!mp->has_gguf_file());
            CHECK(mp->hp().n_layer == static_cast<uint32_t>(nL) && mp->hp().n_embd == static_cast<uint32_t>(D));
            CHECK(mp->hp().n_merge == static_cast<uint32_t>(M) && mp->hp().n_out == static_cast<uint32_t>(O));
            CHECK(mp->hp().image_token_id == 129264);
            CHECK(mp->hp().use_rms_norm && mp->hp().use_swiglu_ffn && mp->hp().use_2d_rope);
            CHECK(mp->w().patch_w0 != nullptr && mp->w().patch_w0->data != nullptr);
            CHECK(mp->w().mm0_w != nullptr && mp->w().mm0_w->ne[0] == D * M * M && mp->w().mm0_w->ne[1] == O);
            CHECK(mp->w().mm2_w != nullptr && mp->w().mm2_w->type == q4::T_F32);
            CHECK(mp->w().image_start != nullptr && mp->w().image_newline != nullptr && mp->w().image_end != nullptr);
            CHECK(mp->w().layers.size() == static_cast<size_t>(nL));
            CHECK(mp->w().layers[0].gate_w != nullptr && mp->w().layers[0].up_w != nullptr);
            CHECK(mp->w().layers[0].up_w->data == mp->w().layers[0].gate_w->data + mp->w().layers[0].gate_w->nbytes);
            CHECK(mp->weight_bytes() > 0u);
            CHECK(mp->describe().size() == 4u);
            CHECK(mp->type_summary().find("bf16") != std::string::npos);
            CHECK(mp->type_summary().find("f32") != std::string::npos);
        }

        // Width mismatch refusal
        mo.n_embd_text = static_cast<uint32_t>(O + 8);
        CHECK(one_line(refusal([&] { q4::mmproj::load((vdir / "vision.json").string(), mo); })));

        // Path traversal refusal
        {
            const std::filesystem::path sub = vdir / "sub";
            std::filesystem::create_directories(sub, ec);
            const std::string trav = sub.string() + "/../vision.json";
            const std::string err = refusal([&] { q4::mmproj::load(trav); });
            CHECKF(one_line(err) && err.find("..") != std::string::npos, "traversal: %s", err.c_str());
        }

        // Malformed JSON, arbitrary JSON, duplicate key, duplicate tensor, OOB offset, overlap, bad dtype, missing tensor
        auto check_bad_vj = [&](const std::string & tag, const std::string & body, bool write_bin = true) {
            const std::filesystem::path bd = std::filesystem::path(tmp_dir()) / ("ds4_bad_" + tag);
            std::filesystem::create_directories(bd, ec);
            std::filesystem::remove(bd / "vision.bin", ec);
            if (write_bin) {
                std::ofstream bf(bd / "vision.bin", std::ios::binary);
                bf.write(reinterpret_cast<const char *>(bin.data()), static_cast<std::streamsize>(bin.size()));
            }
            {
                std::ofstream jf(bd / "vision.json", std::ios::binary);
                jf << body;
            }
            const std::string err = refusal([&] { q4::mmproj::load((bd / "vision.json").string()); });
            CHECKF(one_line(err), "bad vision.json %s was not refused: %s", tag.c_str(), err.c_str());
        };
        check_bad_vj("malformed", "{not valid json");
        check_bad_vj("arbitrary", "{\"hello\":\"world\"}");
        check_bad_vj("dup_key", build_vj(recs, ",\"vision.patch_size\":2"));
        check_bad_vj("missing_bin", valid_json, false);
        {
            auto r2 = recs;
            r2.push_back(recs[0]);
            check_bad_vj("dup_tensor", build_vj(r2));
        }
        {
            auto r2 = recs;
            r2[0].off = static_cast<uint64_t>(bin.size()) - 4u;
            check_bad_vj("oob_offset", build_vj(r2));
        }
        {
            auto r2 = recs;
            r2[1].off = r2[0].off;
            check_bad_vj("overlap", build_vj(r2));
        }
        {
            auto r2 = recs;
            r2[0].dtype = "Q4_K";
            check_bad_vj("bad_dtype", build_vj(r2));
        }
        {
            auto r2 = recs;
            r2[0].nb += 2u;
            check_bad_vj("bad_nbytes", build_vj(r2));
        }
        {
            auto r2 = recs;
            r2.erase(r2.begin() + 3);  // drop aligner.w2.weight
            check_bad_vj("missing_tensor", build_vj(r2));
        }
    }
    std::printf("mmproj: loads (including glm5next and ds4 vision.json); %d malformed files refused with one line\n", n_refused);
}

// =====================================================================================================================
// tower

struct dumped {
    std::string name;
    int64_t     ne[4];
    vecf        data;
};

void part_tower() {
    const auto        t0 = std::chrono::steady_clock::now();
    const tiny_mmproj M  = make_tiny(tiny_spec{});
    const auto        mp = q4::mmproj::load(save_tiny(M));
    q4::vision_tower  on(*mp, vopts(2, true));
    q4::vision_tower  off(*mp, vopts(2, false));
    CHECK(on.factor() == 4 && on.n_threads() == 2 && on.max_rows() == 16384);

    // 16 x 12 pixels: an 8 x 6 patch grid (the 4 x 4 table interpolated), 4 x 3 rows
    const q4::rgb_image a = make_rgb(16, 12, 11), b = make_rgb(16, 12, 12);
    const q4::vision_output o = on.encode(a, 5);
    CHECK(o.width == 16 && o.height == 12 && o.nx == 4 && o.ny == 3 && o.n_embd == 48 && o.p0 == 5 && o.n_pos == 4);
    CHECK(o.n_rows() == 12 && o.embd.size() == 12 * 48 && o.pos.size() == 12 * 4 && all_finite(o.embd));
    veci pos(48);
    q4::vision_text_positions(4, 3, 5, pos.data());
    CHECK(o.pos == pos);

    // against the independent tower: plain FP32, and with the same roundings as ggml
    const q4::vision_output of   = off.encode(a, 5);
    const vecd              ref  = naive_tower(M, a, a, naive_opts{});
    const vecd              refr = naive_tower(M, a, a, naive_opts{ true, true });
    const cmp               c0   = compare(ref, of.embd);
    const cmp               c1   = compare(refr, o.embd);
    const cmp               c2   = compare(ref, o.embd);
    CHECKF(c0.finite && c0.rel() < 1e-5, "FP32 tower vs reference: rel %.3g", c0.rel());
    CHECKF(c1.finite && c1.rel() < 1e-4, "rounding tower vs reference with the same roundings: rel %.3g", c1.rel());
    CHECKF(c2.rel() > c0.rel(), "the ggml roundings changed nothing (%.3g vs %.3g)", c2.rel(), c0.rel());
    std::printf("tower: rel err vs the double reference: FP32 %.3g; ggml rounding %.3g (%.3g against the plain "
                "reference)\n",
                c0.rel(), c1.rel(), c2.rel());

    // the position table without interpolation: an 8 x 8 picture is the 4 x 4 grid
    {
        const q4::rgb_image s = make_rgb(8, 8, 13);
        const cmp           c = compare(naive_tower(M, s, s, naive_opts{}), off.encode(s).embd);
        CHECKF(c.rel() < 1e-5, "8x8 picture: rel %.3g", c.rel());
    }
    // a non-square picture taller than wide, and a larger one
    for (const auto & wh : { std::pair<int, int>{ 8, 24 }, { 40, 32 } }) {
        const q4::rgb_image s = make_rgb(wh.first, wh.second, 14);
        const cmp           c = compare(naive_tower(M, s, s, naive_opts{}), off.encode(s).embd);
        CHECKF(c.rel() < 1e-5, "%dx%d picture: rel %.3g", wh.first, wh.second, c.rel());
    }

    // a still picture is two equal frames; two frames go through the two temporal kernels
    CHECK(same_bits(o.embd, on.encode_frames(a, a, 5).embd));
    CHECK(same_bits(of.embd, off.encode_frames(a, a, 5).embd));
    const q4::vision_output v = off.encode_frames(a, b, 0);
    const cmp               cv = compare(naive_tower(M, a, b, naive_opts{}), v.embd);
    CHECKF(cv.rel() < 1e-5, "two frames vs reference: rel %.3g", cv.rel());
    CHECK(!same_bits(v.embd, off.encode_frames(b, a, 0).embd));

    // thread counts do not change a bit (96 x 64 pixels: 1536 patches, enough for every stage to split; 1, 2, 3
    // and 4 threads)
    for (bool r : { true, false }) {
        const q4::rgb_image s  = make_rgb(96, 64, 15);
        const q4::rgb_image s2 = make_rgb(96, 64, 16);
        q4::vision_tower    t1(*mp, vopts(1, r));
        const vecf          e1 = t1.encode(s).embd;
        const vecf          f1 = t1.encode_frames(s, s2).embd;
        for (int nt : { 2, 3, 4 }) {
            q4::vision_tower tn(*mp, vopts(nt, r));
            CHECKF(same_bits(e1, tn.encode(s).embd), "1 vs %d threads (rounding %d)", nt, (int) r);
            CHECKF(same_bits(f1, tn.encode_frames(s, s2).embd), "frames: 1 vs %d threads (rounding %d)", nt, (int) r);
        }
    }

    // the dumps: mtmd's names in graph order; dumping changes nothing
    {
        std::vector<dumped> d;
        on.set_dump([&](const q4::vision_tensor & t) {
            dumped x;
            x.name = t.name;
            std::memcpy(x.ne, t.ne, sizeof(x.ne));
            const int64_t n = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3];
            x.data.assign(t.data, t.data + n);
            d.push_back(std::move(x));
        });
        const q4::vision_output od = on.encode(a, 5);
        on.set_dump(nullptr);
        CHECK(same_bits(od.embd, o.embd));
        std::vector<std::string> names;
        for (const dumped & x : d) {
            names.push_back(x.name);
        }
        std::vector<std::string> expect = { "inp_raw", "patch_bias", "inp_pos_emb" };
        for (int il = 0; il < 2; ++il) {
            for (const char * n : { "ln1", "Qcur", "Kcur", "Vcur", "Qcur_rope", "Kcur_rope", "kqv_out", "attn_out",
                                    "ffn_inp", "ffn_inp_normed", "ffn_up", "ffn_up_b", "ffn_gelu", "ffn_down",
                                    "ffn_out", "layer_out" }) {
                expect.push_back(std::string(n) + "-" + std::to_string(il));
            }
        }
        for (const char * n : { "norm_b-2", "ffn_up", "ffn_up_b", "ffn_gelu", "ffn_down", "embeddings" }) {
            expect.push_back(n);
        }
        CHECK(names == expect);
        if (names == expect) {
            CHECK(d[0].ne[0] == 16 && d[0].ne[1] == 12 && d[0].ne[2] == 3 && d[0].ne[3] == 1);
            CHECK(d[4].ne[0] == 16 && d[4].ne[1] == 2 && d[4].ne[2] == 48);  // Qcur-0 [d_head, n_head, n_patches]
            CHECK(d[1].ne[0] == 32 && d[1].ne[1] == 48);
            CHECK(same_bits(d.back().data, o.embd) && d.back().ne[0] == 48 && d.back().ne[1] == 12);
            // the layer output of the last block feeds the merger's LayerNorm; Vcur is the third of the qkv row
            const dumped & norm = d[d.size() - 6];
            CHECK(norm.ne[0] == 32 && norm.ne[1] == 48);
        }
        std::printf("tower: %zu activations dumped under mtmd's names\n", d.size());
    }

    // the conv's F16 pixels: an F32 kernel reads F16-rounded pixels, a BF16 kernel full ones
    for (uint32_t pt : { q4::T_F32, q4::T_BF16 }) {
        tiny_spec s;
        s.ptype                 = pt;
        const auto       mq     = q4::mmproj::load(save_tiny(make_tiny(s)));
        vecf             pb_on, pb_off;
        q4::vision_tower ton(*mq, vopts(2, true)), toff(*mq, vopts(2, false));
        ton.set_dump([&](const q4::vision_tensor & t) {
            if (std::strcmp(t.name, "patch_bias") == 0) {
                pb_on.assign(t.data, t.data + t.ne[0] * t.ne[1]);
            }
        });
        toff.set_dump([&](const q4::vision_tensor & t) {
            if (std::strcmp(t.name, "patch_bias") == 0) {
                pb_off.assign(t.data, t.data + t.ne[0] * t.ne[1]);
            }
        });
        ton.encode(a);
        toff.encode(a);
        CHECKF(same_bits(pb_on, pb_off) == (pt == q4::T_BF16), "patch embedding with a %s kernel",
               q4::type_name(pt));
    }

    // weight types: the same values stored as F16, BF16 and Q8_0
    const q4::rgb_image s40 = make_rgb(40, 32, 16);
    const vecf          f32o = on.encode(s40).embd;
    for (uint32_t wt : { q4::T_F16, q4::T_BF16, q4::T_Q8_0 }) {
        tiny_spec s;
        s.wtype                = wt;
        const auto       mq    = q4::mmproj::load(save_tiny(make_tiny(s)));
        q4::vision_tower tq(*mq, vopts(2, true)), tq_off(*mq, vopts(2, false));
        const vecf       e     = tq.encode(s40).embd;
        const vecf       e_off = tq_off.encode(s40).embd;
        const cmp        c     = compare(f32o, e);
        CHECKF(all_finite(e) && c.rel() < 5e-2, "%s weights vs F32: rel %.3g", q4::type_name(wt), c.rel());
        std::printf("tower: %s weights vs F32: rel %.3g\n", q4::type_name(wt), c.rel());
        CHECK(!same_bits(e, e_off));
    }

    // refusals
    CHECK(one_line(refusal([&] { on.encode(make_rgb(15, 12, 1)); })));
    CHECK(one_line(refusal([&] { on.encode(make_rgb(0, 12, 1)); })));
    {
        q4::rgb_image s = make_rgb(16, 12, 1);
        s.rgb.pop_back();
        CHECK(one_line(refusal([&] { on.encode(s); })));
    }
    CHECK(one_line(refusal([&] { on.encode_frames(a, make_rgb(16, 16, 1)); })));
    CHECK(one_line(refusal([&] { on.encode(a, -1); })));
    CHECK(one_line(refusal([&] { on.encode(make_rgb(1024, 1024, 1)); })));  // 65536 rows > max_rows
    CHECK(on.n_rows(16, 12) == 12 && on.n_rows(15, 12) == 0);

    // a decoded picture: smart_resize with the file's budget (128..65536 pixels at factor 4), then bicubic
    {
        const q4::rgb_image d = make_rgb(13, 9, 17);
        CHECK(on.target_size(13, 9) == (q4::image_size{ 16, 12 }));
        const q4::rgb_image pr = on.prepare(d);
        CHECK(pr.width == 16 && pr.height == 12 && pr.rgb == q4::vision_resize_bicubic(d, 16, 12).rgb);
        CHECK(on.encode(pr).n_rows() == 12);
        CHECK(on.target_size(2000, 1000) == q4::vision_smart_resize(2000, 1000, 4, 128, 65536));
    }
    std::printf("tower: %.2f s\n", seconds_since(t0));
}

// =====================================================================================================================
// ref: a picture's rows through the reference engine

void part_ref() {
    for (const char * v : { "q4tiny-split", "q4tiny-full" }) {
        const std::string path = std::string("bench/qwen4moe/") + v + ".gguf";
        if (!exists(path)) {
            std::printf("ref: %s skipped (no %s: run tools/qwen4/make_tiny_gguf.py)\n", v, path.c_str());
            continue;
        }
        const auto     m      = q4::model::load(path);
        const uint32_t n_embd = m->hp().n_embd;
        const int32_t  V      = (int32_t) m->hp().n_vocab;

        tiny_spec s;
        s.out = (int) n_embd;
        q4::mmproj_options mo;
        mo.n_embd_text      = n_embd;
        const auto      mp  = q4::mmproj::load(save_tiny(make_tiny(s)), mo);
        tiny_spec       sw  = s;
        sw.out              = (int) n_embd + 16;
        const std::string e = refusal([&] { q4::mmproj::load(save_tiny(make_tiny(sw)), mo); });
        CHECKF(one_line(e), "a %u-wide mmproj with a %u-wide model: \"%s\"", n_embd + 16, n_embd, e.c_str());

        q4::vision_tower        tw(*mp, vopts(2));
        const int32_t           p0  = 5;
        const q4::vision_output pic = tw.encode(make_rgb(16, 12, 21), p0);
        const q4::vision_output alt = tw.encode(make_rgb(16, 12, 22), p0);
        CHECK(pic.n_embd == (int32_t) n_embd && pic.n_rows() == 12 && pic.n_pos == 4);

        const veci toks = { 11 % V, 22 % V, 33 % V, 44 % V, 55 % V };
        const veci tail = { 66 % V, 77 % V, 88 % V };
        veci       tpos;
        for (int32_t i = 0; i < 3; ++i) {
            tpos.push_back(p0 + pic.n_pos + i);
        }
        auto spans = [&](int32_t seq, const q4::vision_output & img) {
            return std::vector<q4::ref_span>{ tspan(seq, toks.data(), 5, q4::ref_logits::none),
                                              espan(seq, img.embd.data(), img.n_rows(), img.pos.data(),
                                                    q4::ref_logits::none),
                                              tspan(seq, tail.data(), 3, q4::ref_logits::all, tpos.data()) };
        };
        q4::ref_engine e1(*m, ropts());
        q4::ref_output o1;
        const int32_t  s1 = e1.seq_new();
        e1.forward(spans(s1, pic), &o1);
        CHECK(o1.logits.size() == 3 && o1.logits[2].size() == (size_t) (3 * V) && all_finite(o1.logits[2]));
        CHECK(e1.seq_n_tokens(s1) == 5 + 12 + 3 && e1.seq_pos_max(s1) == p0 + pic.n_pos + 2);

        // the same in three calls; another picture changes the logits
        q4::ref_engine e2(*m, ropts());
        const int32_t  s2 = e2.seq_new();
        vecf           sep;
        for (const q4::ref_span & sp : spans(s2, pic)) {
            q4::ref_output o;
            e2.forward({ sp }, &o);
            sep = o.logits[0];
        }
        CHECK(same_bits(sep, o1.logits[2]));
        q4::ref_engine e3(*m, ropts());
        q4::ref_output o3;
        e3.forward(spans(e3.seq_new(), alt), &o3);
        CHECK(!same_bits(o3.logits[2], o1.logits[2]));
        std::printf("ref: %s (n_embd %u%s): 5 tokens, a 4x3 picture at t=%d, 3 tokens from t=%d; logits finite, "
                    "one call = three calls\n",
                    v, n_embd, m->hp().has_ple() ? ", PLE" : "", p0, p0 + pic.n_pos);
    }
}

// =====================================================================================================================
// oracle: tests/maya-core/vision, the libmtmd goldens of c1ba741d (README there), with the bars of its manifest.json.
// They are committed with this test, so a missing file fails it. Only the e2e logits need a generated file
// (bench/qwen4moe/q4tiny-full.gguf from tools/qwen4/make_tiny_gguf.py, as the other tests) and are skipped, with a
// message, without it.

std::string read_text(const std::string & path) {
    std::ifstream     f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::vector<uint8_t> read_bytes(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// the number after "key": in a JSON text (the first one), or fallback
double json_number(const std::string & text, const std::string & key, double fallback) {
    const size_t k = text.find("\"" + key + "\"");
    if (k == std::string::npos) {
        return fallback;
    }
    size_t c = text.find(':', k);
    if (c == std::string::npos) {
        return fallback;
    }
    ++c;
    while (c < text.size() && (text[c] == ' ' || text[c] == '\n' || text[c] == '\t')) {
        ++c;
    }
    char *       end = nullptr;
    const double v   = std::strtod(text.c_str() + c, &end);
    return end != text.c_str() + c ? v : fallback;
}

// the JSON object after "key": in a JSON text (the first one), from its '{' to the matching '}', or ""
std::string json_object(const std::string & text, const std::string & key) {
    const size_t k = text.find("\"" + key + "\"");
    const size_t c = k == std::string::npos ? k : text.find(':', k);
    const size_t b = c == std::string::npos ? c : text.find_first_not_of(" \t\r\n", c + 1);
    if (b == std::string::npos || text[b] != '{') {
        return std::string();
    }
    int  depth  = 0;
    bool in_str = false;
    for (size_t i = b; i < text.size(); ++i) {
        const char ch = text[i];
        if (in_str) {
            if (ch == '\\') {
                ++i;
            } else if (ch == '"') {
                in_str = false;
            }
        } else if (ch == '"') {
            in_str = true;
        } else if (ch == '{') {
            ++depth;
        } else if (ch == '}' && --depth == 0) {
            return text.substr(b, i - b + 1);
        }
    }
    return std::string();
}

// The bars (manifest.json "bars", plan section 5: each set by a measured run, recorded there with its value). A
// relative error is max |ours - libmtmd's| / max |libmtmd's| over one record or the rows compared.
struct oracle_bars {
    double act_early    = NAN;  // probed activations before the first GELU
    double act          = NAN;  // probed activations from the first GELU on
    double embd         = NAN;  // output embeddings
    double gelu_input   = NAN;  // forced mode: every GELU input
    double forced       = NAN;  // forced mode: probed activations and embeddings
    double logits       = NAN;  // e2e logits with libmtmd's rows and with the tower's forced rows
    double logits_tower = NAN;  // e2e logits after the picture with the tower's own rows
    double top1_margin  = NAN;  // top-1 must agree where libmtmd's top-1 / top-2 margin is above this

    bool complete() const {
        for (double b : { act_early, act, embd, gelu_input, forced, logits, logits_tower, top1_margin }) {
            if (!(b > 0.0 && b < 1.0)) {
                return false;
            }
        }
        return true;
    }
};

oracle_bars read_bars(const std::string & manifest) {
    const std::string all = json_object(manifest, "bars");
    const auto        bar = [&](const char * name) { return json_number(json_object(all, name), "bar", NAN); };
    oracle_bars       b;
    b.act_early    = bar("act_early");
    b.act          = bar("act");
    b.embd         = bar("embd");
    b.gelu_input   = bar("gelu_input");
    b.forced       = bar("forced");
    b.logits       = bar("logits");
    b.logits_tower = bar("logits_tower");
    b.top1_margin  = bar("top1_margin");
    return b;
}

// the worst value measured against each bar, and where
struct worst_value {
    double      v = 0.0;
    std::string where;

    void note(double x, const std::string & w) {
        if (x >= v) {
            v     = x;
            where = w;
        }
    }
};

struct oracle_worst {
    worst_value act_early, act, embd, gelu_input, forced, logits, logits_tower;
    double      min_margin = INFINITY;  // the smallest top-1 / top-2 margin of libmtmd's e2e logits
    size_t      n_forced   = 0;         // GELU inputs that took libmtmd's F16 rounding in the forced mode
    size_t      n_gelu_in  = 0;
};

q4::rgb_image case_picture(const q4v::picture_case & pc, int frame) {
    q4::rgb_image p;
    p.width  = pc.width;
    p.height = pc.height;
    p.rgb    = q4v::make_picture(pc.key + (uint32_t) frame, pc.width, pc.height);
    return p;
}

// the rows of a dumped tensor along its outermost (last non-1 ggml) dimension
struct dump_view {
    std::vector<uint64_t> dims;  // C order, as Q4O1 stores a ggml tensor
    vecf                  data;
};

dump_view as_view(const dumped & d) {
    dump_view v;
    int       nd = 4;
    while (nd > 1 && d.ne[nd - 1] == 1) {
        --nd;
    }
    for (int i = nd - 1; i >= 0; --i) {
        v.dims.push_back((uint64_t) d.ne[i]);
    }
    v.data = d.data;
    return v;
}

// clears the tower's dump and GELU hooks when the scope ends
struct hooks_off {
    q4::vision_tower & tw;

    ~hooks_off() {
        tw.set_dump(nullptr);
        tw.set_gelu_hook(nullptr);
    }
};

// The forced mode. llama.cpp's GELU is an F16 table: the input is rounded to F16 first. Where an input lies within
// float noise of an F16 rounding boundary, our float order and ggml's may round it to neighbouring F16 values, and
// the output steps by one F16 ulp (the "flips" that make most of the tower's difference from libmtmd). As plan
// section 5 continues with the oracle's selection at a QSA near-tie, the tower here takes libmtmd's input wherever
// the two give different table entries. Every input, forced or not, must lie within the bar gelu_input of libmtmd's
// (chunk<k>.gelu_in.<ffn_up_b name>, the inputs whole, stored for one case), so the mode cannot hide a real
// difference; the activations and embeddings that follow then meet the tight bar forced.
struct gelu_forcer {
    const q4o::file * g = nullptr;
    std::string       pre;  // "chunk<k>."
    double            tol      = 0.0;
    int               n_gelu   = 0;
    size_t            n_values = 0;
    size_t            n_forced = 0;  // inputs that took libmtmd's F16 rounding
    size_t            n_far    = 0;  // inputs beyond tol with a different table entry (a real difference)
    double            max_rel  = 0.0;
    std::string       worst;

    void operator()(const q4::vision_gelu_input & in) {
        ++n_gelu;
        // the GELU ffn_gelu-<l> reads ffn_up_b-<l>; the merger's ffn_gelu reads ffn_up_b
        const std::string nm  = in.name != nullptr ? in.name : "";
        const bool        ok  = nm.compare(0, 8, "ffn_gelu") == 0;
        const std::string rec = pre + "gelu_in.ffn_up_b" + (ok ? nm.substr(8) : std::string());
        if (!ok || !g->has(rec)) {
            CHECKF(false, "forced mode: no golden input for the GELU %s (%s)", nm.c_str(), rec.c_str());
            return;
        }
        const q4o::record & r = g->at(rec);
        if (r.dims.size() != 2 || r.dims[0] != (uint64_t) in.n_rows || r.dims[1] != (uint64_t) in.n) {
            CHECKF(false, "forced mode: %s has shape %s, the GELU %s %lld x %lld", rec.c_str(), r.shape_str().c_str(),
                   nm.c_str(), (long long) in.n_rows, (long long) in.n);
            return;
        }
        const vecf theirs = r.f32();
        double     tmax   = 0.0;
        for (float v : theirs) {
            tmax = std::max(tmax, (double) std::fabs(v));
        }
        for (size_t i = 0; i < theirs.size(); ++i) {
            float &      x   = in.data[i];
            const double rel = std::fabs((double) x - (double) theirs[i]) / (tmax > 0.0 ? tmax : 1.0);
            ++n_values;
            if (!(rel <= max_rel)) {
                max_rel = rel;
                worst   = nm;
            }
            if (q4::vision_gelu_ggml(x) == q4::vision_gelu_ggml(theirs[i])) {
                continue;
            }
            if (rel <= tol) {
                x = theirs[i];
                ++n_forced;
            } else {
                ++n_far;
            }
        }
    }
};

// The probed activations per image chunk (README of the goldens): patch_bias and inp_pos_emb, 12 per block (3
// blocks), the post-LayerNorm, the merger's ffn_up_b and ffn_gelu.
constexpr int k_probes_per_chunk = 41;

// llama.cpp's GELU table at the golden's probed (input, output) pairs of image chunk pre: ours gives every output
// bit for bit
void check_gelu_pairs(const std::string & cname, const q4o::file & g, const std::string & pre, size_t & n_pairs) {
    const std::string in_prefix = pre + "act.ffn_up_b";
    for (const q4o::record & r : g.records) {
        if (r.name.compare(0, in_prefix.size(), in_prefix) != 0) {
            continue;
        }
        const std::string out_name = pre + "act.ffn_gelu" + r.name.substr(in_prefix.size());
        if (!g.has(out_name)) {
            CHECKF(false, "%s: %s has no %s", cname.c_str(), r.name.c_str(), out_name.c_str());
            continue;
        }
        const vecf in  = r.f32();
        const vecf out = g.at(out_name).f32();
        size_t     bad = in.size() == out.size() ? 0 : 1;
        for (size_t i = 0; i < std::min(in.size(), out.size()); ++i) {
            const float y = q4::vision_gelu_ggml(in[i]);
            bad += std::memcmp(&y, &out[i], sizeof(float)) != 0 ? 1 : 0;
        }
        CHECKF(bad == 0, "%s: %zu of %zu outputs of %s differ from llama.cpp's GELU table", cname.c_str(), bad,
               out.size(), out_name.c_str());
        n_pairs += in.size();
    }
}

// The frames of image chunk pre resized by our pre-processing: libmtmd's size (nx x ny pixels) and libmtmd's bytes
// (the .rgb file and its FNV-1a-64) exactly. Returns the frames the tower is to read (empty when they cannot be
// made); n_same counts the bytes equal to libmtmd's.
std::vector<q4::rgb_image> resized_frames(const std::string & cname, const q4o::file & g, const std::string & pre,
                                          const q4::vision_tower & tw, const std::vector<q4::rgb_image> & frames,
                                          const std::string & dir, size_t & n_same) {
    const veci                 size = g.at(pre + "size").i32();
    const veci                 fr   = g.at(pre + "frames").i32();
    const std::vector<int64_t> fnv  = g.at(pre + "rgb_fnv1a64").i64();
    CHECKF(size.size() == 2 && !fr.empty() && fr.size() <= 2 && fnv.size() == fr.size(), "%s %s: records",
           cname.c_str(), pre.c_str());
    if (size.size() != 2 || fr.empty() || fr.size() > 2 || fnv.size() != fr.size()) {
        return {};
    }
    std::vector<q4::rgb_image> rs;
    for (size_t k = 0; k < fr.size(); ++k) {
        const int32_t f = fr[k];
        CHECKF(f >= 0 && (size_t) f < frames.size(), "%s: frame %d", cname.c_str(), f);
        if (f < 0 || (size_t) f >= frames.size()) {
            return {};
        }
        const q4::rgb_image & src = frames[(size_t) f];
        const q4::image_size  t   = frames.size() > 1 ? q4::vision_snap_to_grid(src.width, src.height, tw.factor())
                                                      : tw.target_size(src.width, src.height);
        CHECKF(t.width == size[0] && t.height == size[1], "%s: resized to %dx%d, libmtmd %dx%d", cname.c_str(),
               t.width, t.height, size[0], size[1]);
        q4::rgb_image r = q4::vision_resize_bicubic(src, t.width, t.height);
        CHECKF((int64_t) fnv1a_bytes(r.rgb) == fnv[k], "%s: the resized bytes of frame %d differ from libmtmd's",
               cname.c_str(), f);
        const std::string rgb_path =
            dir + "/" + cname + (frames.size() > 1 ? ".f" + std::to_string(f) : std::string()) + ".rgb";
        const std::vector<uint8_t> gold = read_bytes(rgb_path);
        size_t                     nd   = gold.size() == r.rgb.size() ? 0 : std::max(gold.size(), r.rgb.size());
        int                        md   = 0;
        for (size_t i = 0; i < std::min(gold.size(), r.rgb.size()); ++i) {
            nd += gold[i] != r.rgb[i] ? 1 : 0;
            md = std::max(md, std::abs((int) gold[i] - (int) r.rgb[i]));
        }
        CHECKF(nd == 0, "%s: %zu of %zu bytes differ (by up to %d) from %s (%zu bytes)", cname.c_str(), nd,
               r.rgb.size(), md, rgb_path.c_str(), gold.size());
        if (gold.size() == r.rgb.size()) {
            n_same += gold.size() - nd;
            r.rgb = gold;  // the tower reads libmtmd's bytes, whatever the resizer did
        }
        rs.push_back(std::move(r));
    }
    return rs;
}

struct chunk_report {
    double      embd  = 0.0;
    double      early = 0.0;  // the worst probe before the first GELU
    double      late  = 0.0;  // the worst probe from the first GELU on
    std::string late_name;
    int         n_act = 0;
    int32_t     nx    = 0;  // the rows across and down
    int32_t     ny    = 0;
};

// One encode of image chunk pre from frames rs (libmtmd's bytes) compared with its golden: the pixel size and the
// token grid exactly, the embeddings and every probed activation within their bars. With forcer: the forced mode.
chunk_report compare_chunk(const std::string & cname, const q4o::file & g, const std::string & pre,
                           q4::vision_tower & tw, const std::vector<q4::rgb_image> & rs, const oracle_bars & bars,
                           gelu_forcer * forcer, oracle_worst & w) {
    chunk_report                  rep;
    const std::string             where = cname + " " + pre.substr(0, pre.size() - 1) + (forcer ? " (forced)" : "");
    std::map<std::string, dumped> acts;
    q4::vision_output             out;
    {
        hooks_off off{ tw };
        tw.set_dump([&](const q4::vision_tensor & t) {
            dumped x;
            x.name = t.name;
            std::memcpy(x.ne, t.ne, sizeof(x.ne));
            x.data.assign(t.data, t.data + t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3]);
            acts[x.name] = std::move(x);
        });
        if (forcer != nullptr) {
            tw.set_gelu_hook([forcer](const q4::vision_gelu_input & in) { (*forcer)(in); });
        }
        out = rs.size() == 2 ? tw.encode_frames(rs[0], rs[1]) : tw.encode(rs[0]);
    }
    const veci size = g.at(pre + "size").i32();
    const veci grid = g.at(pre + "grid").i32();
    rep.nx          = out.nx;
    rep.ny          = out.ny;
    CHECKF(size.size() == 2 && grid.size() == 2 && out.width == size[0] && out.height == size[1] &&
               out.nx == grid[0] && out.ny == grid[1],
           "%s: %dx%d pixels, %dx%d rows; libmtmd %dx%d, %dx%d", where.c_str(), out.width, out.height, out.nx, out.ny,
           size.size() == 2 ? size[0] : -1, size.size() == 2 ? size[1] : -1, grid.size() == 2 ? grid[0] : -1,
           grid.size() == 2 ? grid[1] : -1);
    CHECK(g.at(pre + "n_tokens").i32().at(0) == out.nx * out.ny);
    CHECK(g.at(pre + "n_pos").i32().at(0) == out.n_pos);
    if (grid.size() != 2 || out.nx != grid[0] || out.ny != grid[1]) {
        return rep;
    }

    // the embeddings at the golden's rows
    const double embd_bar = forcer != nullptr ? bars.forced : bars.embd;
    const double late_bar = forcer != nullptr ? bars.forced : bars.act;
    const veci   rows     = g.at(pre + "embd_rows").i32();
    const vecf   gold     = g.at(pre + "embd").f32();
    const size_t E        = (size_t) out.n_embd;
    vecf         mine;
    for (int32_t r : rows) {
        if (r < 0 || r >= out.n_rows()) {
            CHECKF(false, "%s: golden row %d of %lld", where.c_str(), r, (long long) out.n_rows());
            return rep;
        }
        mine.insert(mine.end(), out.embd.begin() + (size_t) r * E, out.embd.begin() + (size_t) (r + 1) * E);
    }
    const cmp ce = compare(gold, mine);
    CHECKF(ce.finite && ce.rel() <= embd_bar, "%s: embeddings rel err %.3g > %.3g (max |err| %.3g)", where.c_str(),
           ce.rel(), embd_bar, ce.max_abs);
    rep.embd = ce.rel();
    (forcer != nullptr ? w.forced : w.embd).note(ce.rel(), where + " embeddings");

    // the probed activations: rows probe_patches (patch tensors) or probe_tokens (merger tensors) of the outermost
    // dimension
    const veci        pp    = g.at(pre + "probe_patches").i32();
    const veci        pt    = g.at(pre + "probe_tokens").i32();
    const std::string ap    = pre + "act.";
    bool              early = true;
    for (const q4o::record & r : g.records) {
        if (r.name.compare(0, ap.size(), ap) != 0) {
            continue;
        }
        const std::string name = r.name.substr(ap.size());
        early                  = early && name.compare(0, 8, "ffn_gelu") != 0;
        auto it                = acts.find(name);
        if (it == acts.end()) {
            CHECKF(false, "%s: libmtmd's %s has no counterpart in the tower's dumps", where.c_str(), name.c_str());
            continue;
        }
        const dump_view v = as_view(it->second);
        if (r.dims.empty() || v.dims.empty() || r.dims.size() != v.dims.size() ||
            !std::equal(r.dims.begin() + 1, r.dims.end(), v.dims.begin() + 1)) {
            CHECKF(false, "%s: %s has shape %s in libmtmd, a different one here", where.c_str(), name.c_str(),
                   r.shape_str().c_str());
            continue;
        }
        const size_t width = (size_t) (r.numel() / r.dims[0]);
        const veci * pr    = (int64_t) v.dims[0] == out.n_rows() * 4 ? &pp : &pt;
        const vecf   gr    = r.f32();
        vecf         sel;
        bool         ok = pr->size() == r.dims[0];
        for (size_t k = 0; ok && k < pr->size(); ++k) {
            const int32_t row = (*pr)[k];
            ok                = row >= 0 && (uint64_t) row < v.dims[0];
            if (ok) {
                sel.insert(sel.end(), v.data.begin() + (size_t) row * width, v.data.begin() + (size_t) (row + 1) * width);
            }
        }
        CHECKF(ok, "%s: probe rows of %s", where.c_str(), name.c_str());
        if (!ok) {
            continue;
        }
        const cmp    c     = compare(gr, sel);
        const double limit = early ? bars.act_early : late_bar;
        CHECKF(c.finite && c.rel() <= limit, "%s: %s rel err %.3g > %.3g", where.c_str(), name.c_str(), c.rel(), limit);
        if (std::getenv("Q4_VISION_VERBOSE")) {
            std::printf("  %s %-16s rel err %.3g (max |err| %.3g, max |value| %.3g)\n", where.c_str(), name.c_str(),
                        c.rel(), c.max_abs, c.ref_max);
        }
        if (early) {
            rep.early = std::max(rep.early, c.rel());
            w.act_early.note(c.rel(), where + " " + name);
        } else {
            if (c.rel() >= rep.late) {
                rep.late      = c.rel();
                rep.late_name = name;
            }
            (forcer != nullptr ? w.forced : w.act).note(c.rel(), where + " " + name);
        }
        ++rep.n_act;
    }
    CHECKF(rep.n_act == k_probes_per_chunk, "%s: %d probed activations compared, %d expected", where.c_str(),
           rep.n_act, k_probes_per_chunk);
    return rep;
}

// the argmax of a row of logits and its margin over the second largest
struct top_two {
    int64_t best   = 0;
    float   margin = 0.0f;
};

top_two top_of(const float * a, int64_t n) {
    top_two t;
    int64_t second = -1;
    for (int64_t i = 1; i < n; ++i) {
        if (a[i] > a[t.best]) {
            second = t.best;
            t.best = i;
        } else if (second < 0 || a[i] > a[second]) {
            second = i;
        }
    }
    t.margin = second >= 0 ? a[t.best] - a[second] : INFINITY;
    return t;
}

// e2e.q4o: text, the nonsquare picture, text on q4tiny-full. The rows of the picture go through q4_ref three times:
// libmtmd's (q4_ref's picture input alone), the tower's in the forced mode, and the tower's own; the logits before
// the picture, after it and of the eight greedy steps (teacher-forced: libmtmd's tokens) against libmtmd's.
void oracle_e2e(const std::string & dir, q4::vision_tower & tw, const oracle_bars & bars, oracle_worst & w) {
    const q4o::file g    = q4o::read(dir + "/e2e.q4o");
    const q4o::file gn   = q4o::read(dir + "/nonsquare.q4o");
    const veci      t0   = g.at("tokens0").i32();
    const veci      p0v  = g.at("pos0").i32();
    const vecf      l0   = g.at("logits0_last").f32();
    const int32_t   n    = g.at("image_n_tokens").i32().at(0);
    const int32_t   ip0  = g.at("image_pos0").i32().at(0);
    const veci      ipos = g.at("image_pos").i32();  // [4][n], section-major
    const vecf      iemb = g.at("image_embd").f32();
    const veci      t2   = g.at("tokens2").i32();
    const veci      p2   = g.at("pos2").i32();
    const vecf      l2   = g.at("logits2").f32();
    const veci      gt   = g.at("gen_tokens").i32();
    const veci      gp   = g.at("gen_pos").i32();
    const vecf      gl   = g.at("gen_logits").f32();
    const uint32_t  nub  = g.has("n_batch") ? (uint32_t) g.at("n_batch").i32().at(0) : 128;
    const size_t    V    = l0.size();

    // the goldens agree with each other: the picture's rows are case nonsquare's bit for bit, and libmtmd's greedy
    // tokens are the argmax of its own logits
    CHECKF(same_bits(iemb, gn.at("chunk0.embd").f32()), "e2e.q4o: image_embd is not nonsquare.q4o's chunk0.embd");
    const bool shapes = V > 0 && n > 0 && !t2.empty() && l2.size() == t2.size() * V && !gt.empty() &&
                        gp.size() == gt.size() && gl.size() == gt.size() * V && p0v.size() == t0.size() &&
                        p2.size() == t2.size() && ipos.size() == 4 * (size_t) n && iemb.size() % (size_t) n == 0;
    CHECKF(shapes, "e2e.q4o: records of unexpected sizes");
    if (!shapes) {
        return;
    }
    for (size_t k = 0; k < gt.size(); ++k) {
        const float * row = k == 0 ? l2.data() + (t2.size() - 1) * V : gl.data() + (k - 1) * V;
        CHECKF(top_of(row, (int64_t) V).best == gt[k], "e2e.q4o: greedy token %zu is not the argmax before it", k);
    }

    // the tower's rows, its own and in the forced mode, at mtmd's positions
    const q4v::picture_case * pc = q4v::find_case("nonsquare");
    CHECK(pc != nullptr);
    if (pc == nullptr) {
        return;
    }
    const q4::rgb_image     pic = tw.prepare(case_picture(*pc, 0));
    const q4::vision_output out = tw.encode(pic, ip0);
    gelu_forcer             fz;
    fz.g   = &gn;
    fz.pre = "chunk0.";
    fz.tol = bars.gelu_input;
    q4::vision_output outf;
    {
        hooks_off off{ tw };
        tw.set_gelu_hook([&fz](const q4::vision_gelu_input & in) { fz(in); });
        outf = tw.encode(pic, ip0);
    }
    CHECKF(fz.n_gelu == 4 && fz.n_far == 0 && fz.max_rel <= bars.gelu_input,
           "e2e forced mode: %d GELUs, %zu inputs beyond the bar, max rel %.3g", fz.n_gelu, fz.n_far, fz.max_rel);
    veci pos4((size_t) (4 * n));
    for (int32_t i = 0; i < n; ++i) {
        for (int j = 0; j < 4; ++j) {
            pos4[(size_t) (4 * i + j)] = ipos[(size_t) (j * n + i)];
        }
    }
    CHECKF(out.n_rows() == n && out.embd.size() == iemb.size() && outf.embd.size() == iemb.size(),
           "e2e: %lld rows of %d, libmtmd %d of %zu", (long long) out.n_rows(), out.n_embd, n,
           iemb.size() / (size_t) n);
    CHECKF(pos4 == out.pos && pos4 == outf.pos, "e2e: the picture's positions differ from mtmd's");
    CHECK(g.at("image_n_pos").i32().at(0) == out.n_pos);
    CHECK(p2[0] == ip0 + out.n_pos);
    const cmp ce = compare(iemb, out.embd);
    const cmp cf = compare(iemb, outf.embd);
    CHECKF(ce.finite && ce.rel() <= bars.embd && cf.finite && cf.rel() <= bars.forced,
           "e2e: picture rows rel err %.3g (bar %.3g), forced %.3g (bar %.3g)", ce.rel(), bars.embd, cf.rel(),
           bars.forced);
    if (out.embd.size() != iemb.size() || outf.embd.size() != iemb.size()) {
        return;
    }

    const std::string mpath = "bench/qwen4moe/q4tiny-full.gguf";
    if (!exists(mpath)) {
        std::printf("oracle: e2e logits skipped (no %s: run tools/qwen4/make_tiny_gguf.py)\n", mpath.c_str());
        return;
    }
    const auto m = q4::model::load(mpath);
    CHECK((size_t) m->hp().n_vocab == V && (size_t) m->hp().n_embd * (size_t) n == iemb.size());

    struct pass {
        const char *  what;
        const vecf *  rows;
        double        bar;  // after the picture
        worst_value * worst;
    };
    const pass passes[] = {
        { "libmtmd's rows", &iemb, bars.logits, &w.logits },
        { "the tower's forced rows", &outf.embd, bars.logits, &w.logits },
        { "the tower's own rows", &out.embd, bars.logits_tower, &w.logits_tower },
    };
    for (const pass & ps : passes) {
        q4::ref_engine e(*m, ropts(2, nub));
        const int32_t  s = e.seq_new();
        q4::ref_output o;
        e.forward({ tspan(s, t0.data(), (int64_t) t0.size(), q4::ref_logits::last, p0v.data()),
                    espan(s, ps.rows->data(), n, pos4.data(), q4::ref_logits::none),
                    tspan(s, t2.data(), (int64_t) t2.size(), q4::ref_logits::all, p2.data()) },
                  &o);
        vecf gen;
        for (size_t k = 0; k < gt.size(); ++k) {
            q4::ref_output og;
            e.forward({ tspan(s, &gt[k], 1, q4::ref_logits::all, &gp[k]) }, &og);
            gen.insert(gen.end(), og.logits[0].begin(), og.logits[0].end());
        }
        const cmp    c0    = compare(l0, o.logits[0]);
        const cmp    c2    = compare(l2, o.logits[2]);
        const cmp    cg    = compare(gl, gen);
        const double after = std::max(c2.rel(), cg.rel());
        // top-1 on every row: the last before the picture, every one after it, every greedy step
        size_t     n_rows = 0, n_checked = 0, n_same = 0;
        const auto top1   = [&](const float * ref, const float * got) {
            const top_two a = top_of(ref, (int64_t) V);
            ++n_rows;
            w.min_margin = std::min(w.min_margin, (double) a.margin);
            if (a.margin > bars.top1_margin) {
                ++n_checked;
                n_same += top_of(got, (int64_t) V).best == a.best ? 1 : 0;
            }
        };
        if (o.logits[0].size() == V && o.logits[2].size() == l2.size() && gen.size() == gl.size()) {
            top1(l0.data(), o.logits[0].data());
            for (size_t r = 0; r < t2.size(); ++r) {
                top1(l2.data() + r * V, o.logits[2].data() + r * V);
            }
            for (size_t k = 0; k < gt.size(); ++k) {
                top1(gl.data() + k * V, gen.data() + k * V);
            }
        }
        CHECKF(c0.finite && c2.finite && cg.finite && c0.rel() <= bars.logits && after <= ps.bar,
               "e2e with %s: logits rel err before the picture %.3g (bar %.3g), after %.3g, generated %.3g (bar %.3g)",
               ps.what, c0.rel(), bars.logits, c2.rel(), cg.rel(), ps.bar);
        CHECKF(n_rows == 1 + t2.size() + gt.size() && n_checked > 0 && n_same == n_checked,
               "e2e with %s: top-1 agrees on %zu of the %zu rows whose margin is above %.3g (%zu rows)", ps.what,
               n_same, n_checked, bars.top1_margin, n_rows);
        w.logits.note(c0.rel(), "e2e before the picture");
        ps.worst->note(after, std::string("e2e with ") + ps.what);
        std::printf("oracle: e2e with %-24s logits rel err %.2e before the picture, %.2e after it (%zu tokens), "
                    "%.2e generated (%zu); top-1 the same on %zu of %zu rows\n",
                    ps.what, c0.rel(), c2.rel(), t2.size(), cg.rel(), gt.size(), n_same, n_checked);
    }
    std::printf("oracle: e2e forced mode: %zu of %zu GELU inputs took libmtmd's F16 rounding; every input within "
                "%.2e of libmtmd's\n",
                fz.n_forced, fz.n_values, fz.max_rel);
}

void part_oracle() {
    const std::string dir = "tests/maya-core/vision";

    // every file committed with this test
    std::vector<std::string> files = { "manifest.json", "mmproj-q4vis-tiny-f32.gguf", "mmproj-q4vis-deepstack-f32.gguf",
                                       "e2e.q4o" };
    for (const q4v::picture_case & pc : q4v::cases()) {
        files.push_back(std::string(pc.name) + ".q4o");
        for (int f = 0; f < pc.n_frames; ++f) {
            const std::string frame = pc.n_frames > 1 ? ".f" + std::to_string(f) : std::string();
            files.push_back(std::string(pc.name) + frame + ".rgb");
        }
    }
    int n_missing = 0;
    for (const std::string & f : files) {
        if (!exists(dir + "/" + f)) {
            CHECKF(false, "%s/%s is missing (tools/qwen4/vision/README.md makes it)", dir.c_str(), f.c_str());
            ++n_missing;
        }
    }
    if (n_missing > 0) {
        return;
    }
    const std::string manifest = read_text(dir + "/manifest.json");
    const uint32_t    n_embd   = (uint32_t) json_number(manifest, "n_embd", 64);
    const oracle_bars bars     = read_bars(manifest);
    CHECKF(bars.complete(), "%s/manifest.json: the bars are incomplete (make_tiny_hf.py --manifest writes them)",
           dir.c_str());
    if (!bars.complete()) {
        return;
    }

    // the converter-written fixtures (1.2b): the tiny one loads next to its text partner, the deepstack one is
    // refused (2.2c)
    const std::string           tiny = dir + "/mmproj-q4vis-tiny-f32.gguf";
    const std::string           deep = dir + "/mmproj-q4vis-deepstack-f32.gguf";
    std::unique_ptr<q4::mmproj> mp;
    {
        q4::mmproj_options o;
        o.n_embd_text       = n_embd;
        const std::string e = refusal([&] { mp = q4::mmproj::load(tiny, o); });
        CHECKF(e.empty() && mp, "%s: %s", tiny.c_str(), e.c_str());
        if (mp) {
            const q4::mmproj_hparams & h = mp->hp();
            CHECK(h.n_layer == 3 && h.n_embd == 48 && h.n_head == 2 && h.d_head == 24 && h.n_ff == 112);
            CHECK(h.patch_size == 4 && h.factor() == 8 && h.n_pos_side == 16 && h.n_out == n_embd && h.n_deepstack == 0);
            CHECK(std::fabs(h.image_mean[0] - 0.48145466f) < 1e-7f && std::fabs(h.image_std[2] - 0.27577711f) < 1e-7f);
            CHECK(h.image_min_pixels == 8 * 64 && h.image_max_pixels == 4096 * 64);
            std::printf("oracle: %s loads with n_embd %u\n", tiny.c_str(), n_embd);
            for (const std::string & l : mp->describe()) {
                std::printf("  %s\n", l.c_str());
            }
        }
    }
    {
        q4::mmproj_options o;
        o.n_embd_text       = n_embd;
        const std::string a = refusal([&] { q4::mmproj::load(deep, o); });
        const std::string b = refusal([&] { q4::mmproj::load(deep); });
        CHECKF(one_line(a) && a.find("192") != std::string::npos && a.find(std::to_string(n_embd)) != std::string::npos,
               "%s", a.c_str());
        CHECKF(one_line(b) && b.find("deepstack") != std::string::npos, "%s", b.c_str());
        std::printf("oracle: %s refused: %s\n", deep.c_str(), a.c_str());
    }
    if (!mp) {
        return;
    }

    q4::vision_tower tw(*mp, vopts(3));
    // the sizes the cases document, from our smart_resize and grid snap alone
    {
        struct sz {
            const char * name;
            int          w, h;
        };
        for (const sz & s : { sz{ "square", 64, 64 }, sz{ "nonsquare", 96, 48 }, sz{ "small", 32, 24 },
                              sz{ "large", 544, 472 } }) {
            const q4v::picture_case * pc = q4v::find_case(s.name);
            CHECKF(pc != nullptr, "no case %s", s.name);
            if (pc != nullptr) {
                const q4::image_size t = tw.target_size(pc->width, pc->height);
                CHECKF(t.width == s.w && t.height == s.h, "case %s: %dx%d -> %dx%d, expected %dx%d", s.name, pc->width,
                       pc->height, t.width, t.height, s.w, s.h);
            }
        }
        const q4v::picture_case * clip = q4v::find_case("clip");
        CHECK(clip != nullptr && q4::vision_snap_to_grid(clip->width, clip->height, 8) == (q4::image_size{ 48, 32 }));
    }
    // llama.cpp's GELU table: the one entry an FMA build of ggml (llama.cpp's x86-64 and ARM64 builds) fills
    // differently from a build without contraction, -0.0455017 (-1491 / 32768) at x = -1.9990234375
    CHECKF(q4::vision_gelu_ggml(-1.9990234375f) == -1491.0f / 32768.0f, "GELU table at -1.9990234375: %.9g",
           (double) q4::vision_gelu_ggml(-1.9990234375f));
    // the whole table: every F16 input x with |x| < 10 (37,376 entries, ascending bit pattern), the F16 output, FNV-1a
    // 64 over the outputs' little-endian bytes. The value is the hash of ggml_table_gelu_f16 as an FMA build of
    // libggml-cpu fills it (a build without FMA gives 288ac46547d1fb59); a C library whose tanh rounds differently
    // changes it.
    {
        size_t   n = 0;
        uint64_t h = 1469598103934665603ull;
        for (uint32_t i = 0; i < 65536; ++i) {
            const float x = q4::fp16_to_fp32((uint16_t) i);
            if (!(std::fabs(x) < 10.0f)) {
                continue;
            }
            ++n;
            const uint16_t o = q4::fp32_to_fp16(q4::vision_gelu_ggml(x));
            for (int k = 0; k < 2; ++k) {
                h ^= (uint8_t) (o >> (8 * k));
                h *= 1099511628211ull;
            }
        }
        CHECKF(n == 37376 && h == 0xf0f8429dfdb90568ull, "GELU table: %zu entries, hash %016llx", n,
               (unsigned long long) h);
    }

    oracle_worst w;
    size_t       n_pairs     = 0;
    int          n_forced_ch = 0;
    for (const q4v::picture_case & pc : q4v::cases()) {
        const auto        t0    = std::chrono::steady_clock::now();
        const std::string gpath = dir + "/" + pc.name + ".q4o";
        std::vector<q4::rgb_image> frames;
        for (int f = 0; f < pc.n_frames; ++f) {
            frames.push_back(case_picture(pc, f));
        }
        std::string line;
        const std::string err = refusal([&] {
            try {
                const q4o::file g   = q4o::read(gpath);
                const veci      src = g.at("src_size").i32();
                CHECK(src.size() == 2 && src[0] == pc.width && src[1] == pc.height);
                const std::vector<int64_t> sf = g.at("src_fnv1a64").i64();
                CHECK(sf.size() == frames.size());
                for (size_t f = 0; f < std::min(sf.size(), frames.size()); ++f) {
                    CHECKF(sf[f] == (int64_t) fnv1a_bytes(frames[f].rgb), "%s: source frame %zu differs", pc.name, f);
                }
                if (pc.n_frames > 1) {
                    const veci           vc = g.at("video_config").i32();
                    const q4::image_size t = q4::vision_video_frame_size(pc.n_frames, pc.width, pc.height, tw.factor());
                    CHECKF(vc.size() == 4 && vc[2] == t.width && vc[3] == t.height,
                           "%s: video frame size %dx%d, libmtmd %dx%d", pc.name, t.width, t.height,
                           vc.size() == 4 ? vc[2] : -1, vc.size() == 4 ? vc[3] : -1);
                }
                const int32_t n_chunks = g.at("n_image_chunks").i32().at(0);
                CHECK(n_chunks == (pc.n_frames + 1) / 2);
                for (int32_t k = 0; k < n_chunks; ++k) {
                    const std::string pre    = "chunk" + std::to_string(k) + ".";
                    size_t            n_same = 0;
                    const std::vector<q4::rgb_image> rs = resized_frames(pc.name, g, pre, tw, frames, dir, n_same);
                    if (rs.empty()) {
                        continue;
                    }
                    check_gelu_pairs(pc.name, g, pre, n_pairs);
                    const chunk_report r = compare_chunk(pc.name, g, pre, tw, rs, bars, nullptr, w);
                    char buf[512];
                    std::snprintf(buf, sizeof(buf),
                                  "\n  chunk %d: %dx%d pixels -> %dx%d rows; resized bytes equal to libmtmd's: %zu; "
                                  "embeddings rel err %.2e; %d probes: before the first GELU %.2e, worst %s %.2e",
                                  k, rs[0].width, rs[0].height, r.nx, r.ny, n_same, r.embd, r.n_act, r.early,
                                  r.late_name.c_str(), r.late);
                    line += buf;
                    if (!g.has(pre + "gelu_in.ffn_up_b")) {
                        continue;
                    }
                    // the forced mode on the case whose GELU inputs the golden holds whole
                    gelu_forcer fz;
                    fz.g                  = &g;
                    fz.pre                = pre;
                    fz.tol                = bars.gelu_input;
                    const chunk_report rf = compare_chunk(pc.name, g, pre, tw, rs, bars, &fz, w);
                    CHECKF(fz.n_gelu == 4 && fz.n_far == 0 && fz.max_rel <= bars.gelu_input,
                           "%s forced mode: %d GELUs, %zu inputs beyond the bar, max rel %.3g (%s)", pc.name, fz.n_gelu,
                           fz.n_far, fz.max_rel, fz.worst.c_str());
                    w.gelu_input.note(fz.max_rel, std::string(pc.name) + " " + fz.worst);
                    w.n_forced += fz.n_forced;
                    w.n_gelu_in += fz.n_values;
                    ++n_forced_ch;
                    std::snprintf(buf, sizeof(buf),
                                  "\n  chunk %d, forced mode: %zu of %zu GELU inputs took libmtmd's F16 rounding "
                                  "(every input within %.2e); embeddings rel err %.2e; probes from the first GELU on "
                                  "%.2e (%s)",
                                  k, fz.n_forced, fz.n_values, fz.max_rel, rf.embd, rf.late, rf.late_name.c_str());
                    line += buf;
                }
            } catch (const std::runtime_error & x) {
                throw q4::error(x.what());
            }
        });
        CHECKF(err.empty(), "%s: %s", pc.name, err.c_str());
        std::printf("oracle: case %s (%.2f s):%s\n", pc.name, seconds_since(t0), line.c_str());
    }
    CHECKF(n_forced_ch == 1, "%d chunks with whole GELU inputs (chunk0.gelu_in.*), 1 expected", n_forced_ch);
    std::printf("oracle: GELU table: %zu probed (input, output) pairs of libmtmd, every output the same\n", n_pairs);

    const std::string err = refusal([&] {
        try {
            oracle_e2e(dir, tw, bars, w);
        } catch (const std::runtime_error & x) {
            throw q4::error(x.what());
        }
    });
    CHECKF(err.empty(), "e2e: %s", err.c_str());

    std::printf("oracle: worst relative errors against libmtmd (bars of %s/manifest.json):\n", dir.c_str());
    const auto row = [](const char * what, const worst_value & v, double bar) {
        std::printf("  %-38s %.2e (bar %.0e) %s\n", what, v.v, bar, v.where.c_str());
    };
    row("activations before the first GELU", w.act_early, bars.act_early);
    row("activations from the first GELU on", w.act, bars.act);
    row("embeddings", w.embd, bars.embd);
    row("forced mode: GELU inputs", w.gelu_input, bars.gelu_input);
    row("forced mode: activations, embeddings", w.forced, bars.forced);
    row("e2e logits", w.logits, bars.logits);
    row("e2e logits, the tower's own rows", w.logits_tower, bars.logits_tower);
    std::printf("  %-38s %.2e (top-1 checked above %.0e)\n", "smallest top-1 margin of libmtmd", w.min_margin,
                bars.top1_margin);
}

void guarded(const char * part, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s: exception: %s\n", part, e.what());
        ++g_fail;
    }
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    guarded("resize", part_resize);
    guarded("bicubic", part_bicubic);
    guarded("posembd", part_posembd);
    guarded("rope", part_rope);
    guarded("merge", part_merge);
    guarded("mmi1", part_mmi1);
    guarded("mmproj", part_mmproj);
    guarded("tower", part_tower);
    guarded("ref", part_ref);
    guarded("oracle", part_oracle);
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir(), ec);
    std::printf("runtime: %.2f s\n", seconds_since(t0));
    if (g_fail) {
        std::fprintf(stderr, "test_vision: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_vision: all checks passed\n");
    return 0;
}
