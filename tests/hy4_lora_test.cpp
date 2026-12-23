// CPU tests for the Hy4 LoRA GGUF adapter loader and LoRA-add oracle (no GPU, no engine).
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "../src/hy4/hy4_lora.hpp"

static int g_fail = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);       \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

struct TensorSpec { std::string name; std::vector<uint64_t> shape; std::vector<float> data; };

static std::vector<uint8_t> make_gguf(const std::string& arch, const std::string& type,
                                      const std::string& atype, double alpha,
                                      const std::vector<TensorSpec>& tensors,
                                      uint32_t version = 3, bool bad_magic = false,
                                      int alpha_type = 6) {
    std::vector<uint8_t> b;
    auto u8 = [&](uint8_t v) { b.push_back(v); };
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) u8((uint8_t)(v >> (8 * i))); };
    auto u64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) u8((uint8_t)(v >> (8 * i))); };
    auto f32 = [&](float v) { uint32_t x; std::memcpy(&x, &v, 4); u32(x); };
    auto f64 = [&](double v) { uint64_t x; std::memcpy(&x, &v, 8); u64(x); };
    auto str = [&](const std::string& s) { u64(s.size()); b.insert(b.end(), s.begin(), s.end()); };
    u32(bad_magic ? 0x12345678u : 0x46554747u);
    u32(version);
    u64(tensors.size());
    u64(4);                                       // 4 string/numeric KV pairs
    str("general.architecture"); u32(8); str(arch);   // MetaType::STRING = 8
    str("general.type");         u32(8); str(type);
    str("adapter.type");         u32(8); str(atype);
    str("adapter.lora.alpha");   u32((uint32_t) alpha_type);
    if (alpha_type == 12) f64(alpha); else f32((float) alpha);
    uint64_t off = 0;
    for (const auto& t : tensors) {
        str(t.name);
        u32((uint32_t) t.shape.size());
        for (auto d : t.shape) u64(d);
        u32(0);                                   // F32
        u64(off);
        off += t.data.size() * sizeof(float);
    }
    while (b.size() % 32) u8(0);
    for (const auto& t : tensors)
        for (float v : t.data) f32(v);
    return b;
}

static std::string write_tmp(const std::string& name, const std::vector<uint8_t>& b) {
    static unsigned seq = 0;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string p = (std::filesystem::temp_directory_path() /
                          (name + "_" + std::to_string((long long) now) + "_" + std::to_string(++seq) + ".gguf")).string();
    std::ofstream f(p, std::ios::binary);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    return p;
}

static TensorSpec tensor(const std::string& name, std::vector<uint64_t> shape, float fill = 0.25f) {
    TensorSpec t; t.name = name; t.shape = shape;
    uint64_t n = 1; for (auto d : shape) n *= d;
    t.data.assign((size_t) n, fill);
    return t;
}

int main() {
    const std::string real = "/mnt/data_ssd/LLM/models/Hy4-Flash-Maya-GGUF/abliteration-lora.gguf";

    // 1. Real adapter file: format, alpha sentinel, pairs, scale, stable digest (skipped if absent).
    if (std::filesystem::exists(real)) {
        hy4::LoraFile l; std::string err;
        CHECK(l.load(real, 1.0f, err), ("real adapter load: " + err).c_str());
        CHECK(l.loaded, "real adapter loaded");
        CHECK(l.entries.size() == 65, "65 pairs");
        CHECK(l.alpha == 0.0, "alpha=0 sentinel");
        CHECK(l.scale == 1.0f, "alpha=0 keeps --lora-scale (1.0)");
        CHECK(l.tag.find("mode=lora_add:pairs=65") != std::string::npos, "lora tag");
        int w[3] = {0, 0, 0};
        for (const auto& e : l.entries) { ++w[(int) e.writer]; CHECK(e.E == 3072, "E=3072"); }
        CHECK(w[0] == 42 && w[1] == 16 && w[2] == 7, "writer distribution 42/16/7");
        const std::string d1 = l.digest;
        CHECK(l.load(real, 0.5f, err), ("real adapter load scale 0.5: " + err).c_str());
        CHECK(l.scale == 0.5f && l.digest == d1, "scale independent of payload digest");
        CHECK(l.load(real, 0.0f, err) && l.scale == 0.0f, "scale=0 disables effect");
    }

    // 2. Synthetic GGUF with non-zero alpha: scale = want_scale * alpha / rank.
    {
        auto b = make_gguf("hy_v4_flash", "adapter", "lora", 2.0,
            {tensor("blk.0.attn_output.weight.lora_a", {8, 1}),
             tensor("blk.0.attn_output.weight.lora_b", {1, 16})});
        const std::string p = write_tmp("hy4_lora_alpha", b);
        hy4::LoraFile l; std::string err;
        CHECK(l.load(p, 0.5f, err, 16, false), ("synthetic alpha load: " + err).c_str());
        CHECK(l.scale == 1.0f, "non-zero alpha multiplies by alpha/rank");
        const auto* e = l.find(0, hy4::LoraWriter::AttnOutput);
        CHECK(e != nullptr && e->K == 8 && e->E == 16, "pair lookup");
        if (!e) { std::printf("hy4_lora_test: ABORT\n"); return 1; }
        float x[8], y[16], y0[16];
        for (int i = 0; i < 8; ++i) x[i] = 0.5f * (i + 1);
        for (int i = 0; i < 16; ++i) y[i] = y0[i] = 1.0f;
        CHECK(l.apply_cpu(y, x, 1, 0, hy4::LoraWriter::AttnOutput), "apply_cpu found pair");
        float dot = 0.0f; for (int i = 0; i < 8; ++i) dot += x[i] * e->a[i];
        for (int i = 0; i < 16; ++i)
            CHECK(std::fabs(y[i] - (y0[i] + l.scale * dot * e->b[i])) < 1e-5f, "oracle matches definition");
        CHECK(!l.apply_cpu(y, x, 1, 0, hy4::LoraWriter::FfnRoutedUp), "missing writer early-out");
        std::remove(p.c_str());
    }

    // 3. T>1, scale=0 bit-identity, and naive double-loop agreement.
    {
        auto b = make_gguf("hy_v4_flash", "adapter", "lora", 0.0,
            {tensor("blk.3.ffn_routed_up.weight.lora_a", {5, 1}, -0.25f),
             tensor("blk.3.ffn_routed_up.weight.lora_b", {1, 7}, 0.75f)});
        const std::string p = write_tmp("hy4_lora_oracle", b);
        hy4::LoraFile l; std::string err;
        CHECK(l.load(p, 1.25f, err, 7, false), ("oracle load: " + err).c_str());
        const auto* e = l.find(3, hy4::LoraWriter::FfnRoutedUp);
        CHECK(e != nullptr, "oracle pair");
        if (!e) { std::printf("hy4_lora_test: ABORT\n"); return 1; }
        const int T = 3;
        float x[T * 5], y[T * 7], ref[T * 7], off[T * 7];
        for (int i = 0; i < T * 5; ++i) x[i] = 0.3f * (i - 4);
        for (int i = 0; i < T * 7; ++i) y[i] = ref[i] = off[i] = 0.1f * (i + 1);
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < 7; ++d) {
                float dot = 0.0f;
                for (int k = 0; k < 5; ++k) dot += x[t * 5 + k] * e->a[k];
                ref[t * 7 + d] += l.scale * dot * e->b[d];
            }
        CHECK(l.apply_cpu(y, x, T, 3, hy4::LoraWriter::FfnRoutedUp), "apply_cpu T>1");
        for (int i = 0; i < T * 7; ++i) CHECK(std::fabs(y[i] - ref[i]) < 1e-5f, "T>1 oracle");
        hy4::LoraFile z;
        CHECK(z.load(p, 0.0f, err, 7, false) && z.apply_cpu(off, x, T, 3, hy4::LoraWriter::FfnRoutedUp), "scale=0 apply");
        for (int i = 0; i < T * 7; ++i)
            CHECK(off[i] == 0.1f * (i + 1), "scale=0 leaves y bit-identical");
        std::remove(p.c_str());
    }

    // 4. Reject bad magic/version/arch/type/dtype/NaN/unpaired/truncated/negative scale.
    {
        auto base_tensors = std::vector<TensorSpec>{
            tensor("blk.0.attn_output.weight.lora_a", {8, 1}),
            tensor("blk.0.attn_output.weight.lora_b", {1, 3072})};
        std::vector<std::pair<std::string, std::vector<uint8_t>>> cases;
        cases.push_back({"bad magic", make_gguf("hy_v4_flash", "adapter", "lora", 0, base_tensors, 3, true)});
        cases.push_back({"v2", make_gguf("hy_v4_flash", "adapter", "lora", 0, base_tensors, 2)});
        cases.push_back({"wrong arch", make_gguf("llama", "adapter", "lora", 0, base_tensors)});
        cases.push_back({"wrong type", make_gguf("hy_v4_flash", "model", "lora", 0, base_tensors)});
        cases.push_back({"wrong adapter.type", make_gguf("hy_v4_flash", "adapter", "other", 0, base_tensors)});
        auto unpaired = base_tensors; unpaired.pop_back();
        cases.push_back({"unpaired", make_gguf("hy_v4_flash", "adapter", "lora", 0, unpaired)});
        auto shape = base_tensors; shape[0].shape = {8, 2};
        cases.push_back({"rank>1", make_gguf("hy_v4_flash", "adapter", "lora", 0, shape)});
        auto bad_e = base_tensors; bad_e[1].shape = {1, 512};
        cases.push_back({"wrong E", make_gguf("hy_v4_flash", "adapter", "lora", 0, bad_e)});
        auto nan = base_tensors; nan[0].data[0] = NAN;
        cases.push_back({"NaN", make_gguf("hy_v4_flash", "adapter", "lora", 0, nan)});
        auto trunc = make_gguf("hy_v4_flash", "adapter", "lora", 0, base_tensors);
        trunc.resize(trunc.size() - 16);
        cases.push_back({"truncated", trunc});
        for (size_t i = 0; i < cases.size(); ++i) {
            const std::string p = write_tmp("hy4_lora_bad_" + std::to_string(i), cases[i].second);
            hy4::LoraFile l; std::string err;
            CHECK(!l.load(p, 1.0f, err, 3072, false), ("reject " + cases[i].first).c_str());
            CHECK(!l.loaded, ("not loaded: " + cases[i].first).c_str());
            std::remove(p.c_str());
        }
        // Alpha type / range / scale overflow / strict geometry.
        {
            const std::string p = write_tmp("hy4_lora_f64alpha",
                make_gguf("hy_v4_flash", "adapter", "lora", 2.0, base_tensors, 3, false, 12));
            hy4::LoraFile l; std::string err;
            CHECK(l.load(p, 0.5f, err, 3072, false) && l.scale == 1.0f, "F64 alpha uses f, not u");
            std::remove(p.c_str());
        }
        {
            const std::string p = write_tmp("hy4_lora_nega",
                make_gguf("hy_v4_flash", "adapter", "lora", -1.0, base_tensors));
            hy4::LoraFile l; std::string err;
            CHECK(!l.load(p, 1.0f, err, 3072, false), "reject negative alpha");
            std::remove(p.c_str());
        }
        {
            const std::string p = write_tmp("hy4_lora_overflow",
                make_gguf("hy_v4_flash", "adapter", "lora", 1e38, base_tensors));
            hy4::LoraFile l; std::string err;
            CHECK(!l.load(p, 1e38f, err, 3072, false), "reject overflowing effective scale");
            std::remove(p.c_str());
        }
        {
            const std::string p = write_tmp("hy4_lora_geom",
                make_gguf("hy_v4_flash", "adapter", "lora", 0.0, base_tensors));
            hy4::LoraFile l; std::string err;
            CHECK(!l.load(p, 1.0f, err), "strict geometry rejects wrong K");
            std::remove(p.c_str());
        }
        if (std::filesystem::exists(real)) {
            hy4::LoraFile l; std::string err;
            CHECK(!l.load(real, -1.0f, err), "reject negative scale");
        }
    }

    std::printf("hy4_lora_test: %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);
    return g_fail ? 1 : 0;
}
