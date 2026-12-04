#include "maya/qwen/core/lora_adapter.hpp"

#include "maya/qwen/artifact/gguf_reader.hpp"
#include "maya/qwen/quant/dequant.hpp"
#include "maya/qwen/quant/fp16.hpp"
#include "maya/qwen/quant/q8_0_ref.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <thread>

namespace maya::qwen::core {
namespace {
constexpr uint32_t kF32 = 0, kF16 = 1, kBF16 = 30;

std::string text(const GgufFile& g, const std::string& key) {
    const MetaValue* v = g.get(key);
    return v != nullptr && v->type == MetaType::STRING ? v->s : std::string();
}

// A 2-D F32, F16 or BF16 tensor as floats, row-major
bool floats(const GgufFile& g, const TensorInfo& t, std::vector<float>& out, std::string& err) {
    if (t.shape.size() != 2 || (t.type != kF32 && t.type != kF16 && t.type != kBF16)) {
        err = "lora: " + t.name + " is " + t.type_name() + " with " + std::to_string(t.shape.size()) +
              " dimensions, not a 2-D F32, F16 or BF16 matrix";
        return false;
    }
    const uint64_t n = t.elements();
    const uint64_t bytes = n * (t.type == kF32 ? 4 : 2);
    if (t.offset > g.file_size() - g.data_start() || bytes > g.file_size() - g.data_start() - t.offset) {
        err = "lora: " + t.name + " runs past the end of the file";
        return false;
    }
    const uint8_t* p = g.tensor_data(t);
    out.resize((size_t) n);
    for (uint64_t i = 0; i < n; ++i) {
        if (t.type == kF32) {
            std::memcpy(&out[i], p + i * 4, 4);
        } else {
            uint16_t h;
            std::memcpy(&h, p + i * 2, 2);
            out[i] = t.type == kF16 ? quant::fp16_to_fp32(h) : quant::f32_from_bits((uint32_t) h << 16);
        }
    }
    return true;
}
}  // namespace

bool LoraAdapter::open(const std::string& path, const std::string& arch, float user_scale, std::string& err) {
    pairs_.clear();
    try {
        GgufFile g(path);
        if (text(g, "general.type") != "adapter" || text(g, "adapter.type") != "lora") {
            err = "lora: " + path + " is not a LoRA adapter (general.type '" + text(g, "general.type") +
                  "', adapter.type '" + text(g, "adapter.type") + "')";
            return false;
        }
        if (text(g, "general.architecture") != arch) {
            err = "lora: " + path + " is for '" + text(g, "general.architecture") + "', the model is '" + arch + "'";
            return false;
        }
        const MetaValue* alpha = g.get("adapter.lora.alpha");
        std::map<std::string, const TensorInfo*> as, bs;
        for (const auto& t : g.tensors()) {
            const bool is_a = t.name.ends_with(".lora_a"), is_b = t.name.ends_with(".lora_b");
            if (!is_a && !is_b) {
                err = "lora: " + t.name + " is not a lora_a or lora_b tensor";
                return false;
            }
            (is_a ? as : bs)[t.name.substr(0, t.name.size() - 7)] = &t;
        }
        for (const auto& [name, a] : as) {
            const auto b = bs.find(name);
            if (b == bs.end()) {
                err = "lora: " + name + " has a lora_a and no lora_b";
                return false;
            }
            LoraPair p;
            if (!floats(g, *a, p.a, err) || !floats(g, *b->second, p.b, err)) return false;
            p.in = (int64_t) a->shape[0];
            p.rank = (int64_t) a->shape[1];
            p.out = (int64_t) b->second->shape[1];
            if ((int64_t) b->second->shape[0] != p.rank || p.rank <= 0) {
                err = "lora: " + name + ": lora_a has rank " + std::to_string(p.rank) + ", lora_b " +
                      std::to_string(b->second->shape[0]);
                return false;
            }
            p.scale = alpha != nullptr ? user_scale * (float) alpha->f / (float) p.rank : user_scale;
            pairs_.emplace(name, std::move(p));
        }
        for (const auto& [name, b] : bs)
            if (!as.count(name)) {
                err = "lora: " + name + " has a lora_b and no lora_a";
                return false;
            }
        if (pairs_.empty()) {
            err = "lora: " + path + " holds no lora_a / lora_b pairs";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        err = std::string("lora: ") + e.what();
        pairs_.clear();
        return false;
    }
}

const LoraPair* LoraAdapter::find(const std::string& name) const {
    const auto it = pairs_.find(name);
    return it == pairs_.end() ? nullptr : &it->second;
}

bool lora_merge_q8_0(uint32_t type, const void* rows, int64_t ne0, int64_t ne1, const LoraPair& pair,
                     std::vector<uint8_t>& out, std::string& err) {
    if (pair.in != ne0 || pair.out != ne1) {
        err = "lora: the pair is " + std::to_string(pair.out) + " x " + std::to_string(pair.in) + ", the projection " +
              std::to_string(ne1) + " x " + std::to_string(ne0);
        return false;
    }
    int block_elements = 0, block_bytes = 0;
    if (!quant::can_dequant((quant::Type) type) || !block_geometry(type, block_elements, block_bytes) ||
        ne0 % 32 != 0 || ne0 % block_elements != 0) {
        err = std::string("lora: a ") + gguf_type_name(type) + " projection of width " + std::to_string(ne0) +
              " cannot be merged as Q8_0";
        return false;
    }
    const int64_t in_row = ne0 / block_elements * block_bytes, out_row = ne0 / 32 * 34;
    out.assign((size_t) (ne1 * out_row), 0);
    std::atomic<bool> ok{true};
    auto work = [&](int64_t r0, int64_t r1) {
        std::vector<float> w((size_t) ne0);
        for (int64_t o = r0; o < r1; ++o) {
            if (!quant::dequant_row((quant::Type) type, (const uint8_t*) rows + o * in_row, w.data(), ne0)) {
                ok = false;
                return;
            }
            for (int64_t k = 0; k < pair.rank; ++k) {
                const float c = pair.scale * pair.b[(size_t) (o * pair.rank + k)];
                const float* a = pair.a.data() + k * ne0;
                for (int64_t i = 0; i < ne0; ++i) w[(size_t) i] += c * a[i];
            }
            const std::vector<uint8_t> q = quant::q8_0_of(w.data(), (uint64_t) ne0);
            std::memcpy(out.data() + o * out_row, q.data(), q.size());
        }
    };
    const int64_t nt = std::min<int64_t>(ne1, std::clamp<int64_t>(std::thread::hardware_concurrency(), 1, 8));
    std::vector<std::thread> pool;
    for (int64_t t = 0; t < nt; ++t) pool.emplace_back(work, ne1 * t / nt, ne1 * (t + 1) / nt);
    for (auto& th : pool) th.join();
    if (!ok) err = std::string("lora: dequantizing a ") + gguf_type_name(type) + " row failed";
    return ok;
}

}  // namespace strata::core
