// lora_adapter.hpp: reading a llama.cpp LoRA adapter GGUF (its checks, pairs and scale) and merging a pair into a
// Q8_0 or Q4_0 projection as Q8_0, against a float reference. Synthetic files, no model, no GPU.
#include "maya/qwen/core/lora_adapter.hpp"
#include "maya/qwen/quant/dequant.hpp"
#include "maya/qwen/quant/fp16.hpp"
#include "maya/qwen/quant/q8_0_ref.hpp"
#include "gguf_fixture.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++failures;
    }
}

constexpr uint32_t kF32 = 0, kF16 = 1, kQ4_0 = 2, kQ8_0 = 8;

struct Spec {
    std::string type = "adapter", adapter = "lora", arch = "qwen4exp";
    float alpha = 8.0f;
    bool with_alpha = true;
    int64_t in = 64, out = 3, rank = 4, b_rank = 4;
    uint32_t a_type = kF16, b_type = kF16;
    bool with_b = true;
};

// A and B as written, row-major: A rank x in, B out x rank
struct Values {
    std::vector<float> a, b;
};

Values values(const Spec& s, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    Values v;
    v.a.resize((size_t) (s.rank * s.in));
    v.b.resize((size_t) (s.out * s.b_rank));
    for (float& x : v.a) x = maya::qwen::quant::fp16_to_fp32(maya::qwen::quant::fp32_to_fp16(u(rng)));
    for (float& x : v.b) x = maya::qwen::quant::fp16_to_fp32(maya::qwen::quant::fp32_to_fp16(u(rng)));
    return v;
}

void put(std::vector<uint8_t>& bytes, uint32_t type, const std::vector<float>& x) {
    for (float f : x) {
        if (type == kF16) {
            const uint16_t h = maya::qwen::quant::fp32_to_fp16(f);
            bytes.insert(bytes.end(), (const uint8_t*) &h, (const uint8_t*) &h + 2);
        } else {
            bytes.insert(bytes.end(), (const uint8_t*) &f, (const uint8_t*) &f + 4);
        }
    }
}

fs::path write_adapter(const fs::path& dir, const std::string& name, const Spec& s, const Values& v) {
    std::vector<fixture::Kv> kv = {fixture::str("general.architecture", s.arch), fixture::str("general.type", s.type),
                                   fixture::str("adapter.type", s.adapter)};
    if (s.with_alpha) kv.push_back(fixture::f32("adapter.lora.alpha", s.alpha));
    std::vector<fixture::Tensor> ts;
    fixture::Tensor a;
    a.name = "blk.3.attn_q.weight.lora_a";
    a.shape = {(uint64_t) s.in, (uint64_t) s.rank};
    a.type = s.a_type;
    ts.push_back(a);
    if (s.with_b) {
        fixture::Tensor b;
        b.name = "blk.3.attn_q.weight.lora_b";
        b.shape = {(uint64_t) s.b_rank, (uint64_t) s.out};
        b.type = s.b_type;
        ts.push_back(b);
    }
    const fs::path path = dir / name;
    const fixture::Written w = fixture::write(path, kv, ts);
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    std::vector<uint8_t> bytes;
    if (s.a_type == kF16 || s.a_type == kF32) {
        put(bytes, s.a_type, v.a);
        f.seekp((std::streamoff) (w.data_start + w.offsets[0]));
        f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    }
    if (s.with_b && (s.b_type == kF16 || s.b_type == kF32)) {
        bytes.clear();
        put(bytes, s.b_type, v.b);
        f.seekp((std::streamoff) (w.data_start + w.offsets[1]));
        f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    }
    return path;
}

bool refused(const fs::path& dir, const std::string& name, const Spec& s, const std::string& arch = "qwen4exp") {
    maya::qwen::core::LoraAdapter adapter;
    std::string err;
    const bool ok = adapter.open(write_adapter(dir, name, s, values(s, 1)).string(), arch, 1.0f, err);
    return !ok && !err.empty();
}

// The base rows dequantized, plus scale * B A: what a merge stands for before its Q8_0 rounding
std::vector<float> reference(uint32_t type, const std::vector<uint8_t>& base, int64_t ne0, int64_t ne1,
                             const maya::qwen::core::LoraPair& p) {
    std::vector<float> w((size_t) (ne0 * ne1));
    const int64_t row_bytes = type == kQ8_0 ? ne0 / 32 * 34 : ne0 / 32 * 18;
    for (int64_t o = 0; o < ne1; ++o) {
        maya::qwen::quant::dequant_row((maya::qwen::quant::Type) type, base.data() + o * row_bytes, w.data() + o * ne0, ne0);
        for (int64_t i = 0; i < ne0; ++i) {
            double d = 0.0;
            for (int64_t k = 0; k < p.rank; ++k)
                d += (double) p.b[(size_t) (o * p.rank + k)] * p.a[(size_t) (k * ne0 + i)];
            w[(size_t) (o * ne0 + i)] += (float) (p.scale * d);
        }
    }
    return w;
}

// Q4_0 blocks of random codes: value = (code - 8) * d
std::vector<uint8_t> random_q4_0(int64_t n, std::mt19937& rng) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    std::vector<uint8_t> out;
    for (int64_t b = 0; b < n / 32; ++b) {
        const uint16_t d = maya::qwen::quant::fp32_to_fp16(scale(rng));
        out.insert(out.end(), (const uint8_t*) &d, (const uint8_t*) &d + 2);
        for (int j = 0; j < 16; ++j) out.push_back((uint8_t) byte(rng));
    }
    return out;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("lora_adapter_test_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    using maya::qwen::core::LoraAdapter;
    using maya::qwen::core::LoraPair;

    {   // a valid adapter: one pair with its shapes, values and scale user * alpha / rank
        Spec s;
        const Values v = values(s, 7);
        LoraAdapter adapter;
        std::string err;
        check(adapter.open(write_adapter(dir, "ok.gguf", s, v).string(), "qwen4exp", 1.5f, err),
              "a valid adapter opens: " + err);
        const LoraPair* p = adapter.find("blk.3.attn_q.weight");
        check(p != nullptr && adapter.pairs().size() == 1, "one pair, found by the model's tensor name");
        if (p) {
            check(p->in == 64 && p->out == 3 && p->rank == 4, "its shapes");
            check(p->a == v.a && p->b == v.b, "its values");
            check(p->scale == 1.5f * 8.0f / 4.0f, "its scale is user * alpha / rank");
        }
        check(adapter.find("blk.7.attn_q.weight") == nullptr, "a tensor the adapter has no pair for");
    }
    {   // F32 halves, and no alpha: the scale is the user's
        Spec s;
        s.a_type = s.b_type = kF32;
        s.with_alpha = false;
        LoraAdapter adapter;
        std::string err;
        check(adapter.open(write_adapter(dir, "f32.gguf", s, values(s, 3)).string(), "qwen4exp", 0.5f, err) &&
                  adapter.find("blk.3.attn_q.weight")->scale == 0.5f,
              "F32 halves without alpha: the user's scale");
    }
    {   // what is refused
        Spec model;
        model.type = "model";
        check(refused(dir, "model.gguf", model), "a model file, not an adapter");
        Spec cvec;
        cvec.adapter = "control_vector";
        check(refused(dir, "cvec.gguf", cvec), "an adapter that is not a LoRA");
        check(refused(dir, "arch.gguf", Spec{}, "qwen35moe"), "an adapter for another architecture");
        Spec lone;
        lone.with_b = false;
        check(refused(dir, "lone.gguf", lone), "a lora_a without its lora_b");
        Spec ranks;
        ranks.b_rank = 5;
        check(refused(dir, "ranks.gguf", ranks), "halves whose ranks differ");
        Spec quantized;
        quantized.in = 64;
        quantized.a_type = kQ8_0;
        check(refused(dir, "q8.gguf", quantized), "a quantized half");
        LoraAdapter adapter;
        std::string err;
        check(!adapter.open((dir / "missing.gguf").string(), "qwen4exp", 1.0f, err) && !err.empty(), "a missing file");
    }

    std::mt19937 rng(20261128);
    {   // a zero B leaves a Q8_0 base byte for byte
        LoraPair p;
        p.in = 96;
        p.out = 5;
        p.rank = 2;
        p.scale = 2.0f;
        p.a.assign((size_t) (p.rank * p.in), 0.25f);
        p.b.assign((size_t) (p.out * p.rank), 0.0f);
        std::uniform_real_distribution<float> u(-2.0f, 2.0f);
        std::vector<float> w((size_t) (p.in * p.out));
        for (float& x : w) x = u(rng);
        const std::vector<uint8_t> base = maya::qwen::quant::q8_0_of(w.data(), w.size());
        std::vector<uint8_t> merged;
        std::string err;
        check(maya::qwen::core::lora_merge_q8_0(kQ8_0, base.data(), p.in, p.out, p, merged, err) && merged == base,
              "a zero adapter keeps the Q8_0 base: " + err);
    }
    {   // random Q8_0 and Q4_0 bases, pairs and scales: the merge is the reference within half a Q8_0 step per block
        int worst_case = -1;
        double worst = 0.0;
        for (int c = 0; c < 200; ++c) {
            const uint32_t type = c % 2 ? kQ4_0 : kQ8_0;
            LoraPair p;
            p.in = 32 * (1 + c % 4);
            p.out = 1 + c % 7;
            p.rank = 1 + c % 5;
            p.scale = std::uniform_real_distribution<float>(-3.0f, 3.0f)(rng);
            std::uniform_real_distribution<float> u(-0.5f, 0.5f);
            p.a.resize((size_t) (p.rank * p.in));
            p.b.resize((size_t) (p.out * p.rank));
            for (float& x : p.a) x = u(rng);
            for (float& x : p.b) x = u(rng);
            std::vector<uint8_t> base;
            if (type == kQ8_0) {
                std::vector<float> w((size_t) (p.in * p.out));
                for (float& x : w) x = u(rng) * 4.0f;
                base = maya::qwen::quant::q8_0_of(w.data(), w.size());
            } else {
                base = random_q4_0(p.in * p.out, rng);
            }
            std::vector<uint8_t> merged;
            std::string err;
            if (!maya::qwen::core::lora_merge_q8_0(type, base.data(), p.in, p.out, p, merged, err)) {
                check(false, "case " + std::to_string(c) + ": " + err);
                continue;
            }
            const std::vector<float> want = reference(type, base, p.in, p.out, p);
            std::vector<float> got(want.size());
            maya::qwen::quant::dequant_row(maya::qwen::quant::Type::Q8_0, merged.data(), got.data(), (int64_t) got.size());
            for (size_t b = 0; b < want.size() / 32; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(want[b * 32 + j]));
                const double step = amax / 127.0, bound = step * 0.5 + amax * 1e-3 + 1e-6;
                for (int j = 0; j < 32; ++j) {
                    const double e = std::fabs((double) got[b * 32 + j] - want[b * 32 + j]);
                    if (e > bound && e / bound > worst) {
                        worst = e / bound;
                        worst_case = c;
                    }
                }
            }
        }
        check(worst_case < 0, "every merge is within half a Q8_0 step of the reference (worst case " +
                                  std::to_string(worst_case) + ", " + std::to_string(worst) + " x the bound)");
    }
    {   // shapes that do not match the projection, and a type without a dequantizer
        LoraPair p;
        p.in = 64;
        p.out = 2;
        p.rank = 1;
        p.scale = 1.0f;
        p.a.assign(64, 0.1f);
        p.b.assign(2, 0.1f);
        std::vector<float> w(64 * 3, 0.5f);
        const std::vector<uint8_t> base = maya::qwen::quant::q8_0_of(w.data(), w.size());
        std::vector<uint8_t> merged;
        std::string err;
        check(!maya::qwen::core::lora_merge_q8_0(kQ8_0, base.data(), 64, 3, p, merged, err) && !err.empty(),
              "a pair whose out differs from the projection's rows");
        check(!maya::qwen::core::lora_merge_q8_0(kQ8_0, base.data(), 96, 2, p, merged, err) && !err.empty(),
              "a pair whose in differs from the projection's width");
        check(!maya::qwen::core::lora_merge_q8_0(kF16, base.data(), 64, 2, p, merged, err) && !err.empty(),
              "a projection type the merge does not dequantize");
    }
    fs::remove_all(dir);
    std::printf("lora_adapter: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
