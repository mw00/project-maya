// tests/core/native_dense_lora_test.cpp - --lora: which adapters NativeDense takes, and the projections `load` serves with one.
//
// lora_targets reads headers only: an adapter is taken when every pair names a natively served projection of its shape.
// On a device, `load` serves a named projection as the merged Q8_0 lora_merge_q8_0 makes, leaves the others' file bytes as
// they are, loads as before without an adapter, and weight_bytes_for prices what `load` allocates.  Synthetic files only.
#include "gguf_fixture.hpp"

#include "maya/qwen/core/lora_adapter.hpp"
#include "maya/qwen/core/native_dense.hpp"
#include "maya/qwen/core/weights.hpp"
#include "maya/qwen/quant/fp16.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using maya::qwen::core::LoraAdapter;
using maya::qwen::core::NativeDense;
using maya::qwen::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-lora-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const char* Q = "blk.3.attn_q.weight";
const char* O = "blk.3.attn_output.weight";
constexpr uint64_t NE0 = 256, NE1 = 4;
constexpr uint32_t kF16 = 1, kQ4_0 = 2, kQ8_0 = 8;

std::vector<fixture::Kv> arch_keys() {
    return {fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", 48),
            fixture::u32("qwen4exp.embedding_length", 2560), fixture::u32("qwen4exp.expert_count", 512),
            fixture::u32("qwen4exp.expert_used_count", 10), fixture::u32("qwen4exp.attention.head_count", 24),
            fixture::u32("qwen4exp.attention.head_count_kv", 2)};
}

// Q4_0 blocks with finite scales, or Q8_0 blocks of random codes
std::vector<uint8_t> blocks(uint32_t type, uint64_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> scale(0.001f, 0.05f);
    std::vector<uint8_t> out;
    for (uint64_t b = 0; b < n / 32; ++b) {
        const uint16_t d = maya::qwen::quant::fp32_to_fp16(scale(rng));
        out.insert(out.end(), (const uint8_t*) &d, (const uint8_t*) &d + 2);
        for (int j = 0; j < (type == kQ4_0 ? 16 : 32); ++j) out.push_back((uint8_t) byte(rng));
    }
    return out;
}

// The model's shard: attn_q in `q_type`, attn_output as Q8_0, both with real blocks; returns their payloads
std::vector<std::vector<uint8_t>> write_model(const std::string& path, uint32_t q_type) {
    const fixture::Written w = fixture::write(path, arch_keys(), {{Q, {NE0, NE1}, q_type, 1}, {O, {NE0, NE1}, kQ8_0, 2}});
    std::vector<std::vector<uint8_t>> payloads = {blocks(q_type, NE0 * NE1, 11), blocks(kQ8_0, NE0 * NE1, 12)};
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    for (size_t i = 0; i < 2; ++i) {
        f.seekp((std::streamoff) (w.data_start + w.offsets[i]));
        f.write((const char*) payloads[i].data(), (std::streamsize) payloads[i].size());
    }
    return payloads;
}

// An adapter for the given tensors, each with in x out halves (F16, pattern values)
std::string write_adapter(const fs::path& dir, const std::string& name,
                          const std::vector<std::pair<std::string, std::pair<uint64_t, uint64_t>>>& targets) {
    std::vector<fixture::Tensor> ts;
    uint8_t seed = 3;
    for (const auto& [t, shape] : targets) {
        ts.push_back({t + ".lora_a", {shape.first, 2}, kF16, seed++});
        ts.push_back({t + ".lora_b", {2, shape.second}, kF16, seed++});
    }
    const fs::path path = dir / name;
    const fixture::Written w = fixture::write(path, {fixture::str("general.architecture", "qwen4exp"),
                                                     fixture::str("general.type", "adapter"),
                                                     fixture::str("adapter.type", "lora"),
                                                     fixture::f32("adapter.lora.alpha", 4.0f)}, ts);
    // small finite halves: the pattern bytes can spell NaN or infinity
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    for (size_t i = 0; i < ts.size(); ++i) {
        f.seekp((std::streamoff) (w.data_start + w.offsets[i]));
        const uint64_t n = ts[i].shape[0] * ts[i].shape[1];
        for (uint64_t j = 0; j < n; ++j) {
            const uint16_t h = maya::qwen::quant::fp32_to_fp16(0.01f * (float) ((j * 7 + i * 3) % 21) - 0.1f);
            f.write((const char*) &h, 2);
        }
    }
    return path.string();
}

bool targets(const std::string& shard, const std::string& adapter_path, std::string& err) {
    LoraAdapter a;
    return a.open(adapter_path, "qwen4exp", 1.0f, err) && NativeDense::lora_targets({shard}, a, err);
}

void write_pack(const fs::path& dir) {
    fs::create_directories(dir);
    std::string idx = "# align 256 pool 256 tensors 2\n";
    for (const char* n : {Q, O}) idx += std::string(n) + " 0 0 0 0 0 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> bytes(16);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

struct Loaded {
    bool ok = false;
    std::string err;
    std::set<std::string> skip;
    WeightTable wt;
    NativeDense dense;
    void* arena = nullptr;
    ~Loaded() { if (arena) cudaFree(arena); }
};

// generate.cpp's order: served_names, pool_bytes, the arena, NativeDense::load; then the pricing of the same walk
void load(const fs::path& pack, const std::string& shard, Loaded& l, uint64_t& priced) {
    const std::vector<std::string> shards{shard};
    if (!NativeDense::served_names(shards, false, l.skip, l.err)) return;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack.string(), pool, l.err, &l.skip)) return;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { l.err = "cudaMalloc"; return; }
    if (!l.wt.load(pack.string(), l.arena, pool ? pool : 256, l.err, &l.skip)) return;
    l.ok = l.dense.load(shards, l.wt, l.err, false) &&
           NativeDense::weight_bytes_for(shards, l.wt, false, 0, 48, priced, l.err);
}

std::vector<uint8_t> device_bytes(const WeightTable& wt, const char* name, int& type) {
    const auto& ref = wt.all().at(name);
    type = ref.native_type;
    std::vector<uint8_t> out(ref.native_bytes);
    if (ref.native_data == nullptr || cudaMemcpy(out.data(), ref.native_data, out.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
        out.clear();
    return out;
}
}  // namespace

int main() {
    TempDir tmp;
    const std::string shard = (tmp.path / "model.gguf").string();
    const std::vector<std::vector<uint8_t>> payloads = write_model(shard, kQ4_0);

    std::printf("1. lora_targets: what an adapter may name (headers only)\n");
    {
        std::string err;
        check(targets(shard, write_adapter(tmp.path, "ok.gguf", {{Q, {NE0, NE1}}, {O, {NE0, NE1}}}), err),
              "attn_q (Q4_0) and attn_output (Q8_0) of their shapes: taken " + err);
        err.clear();
        check(!targets(shard, write_adapter(tmp.path, "absent.gguf", {{"blk.9.attn_q.weight", {NE0, NE1}}}), err) &&
                  err.find("blk.9.attn_q.weight") != std::string::npos,
              "a projection the shards do not hold: refused, named");
        err.clear();
        check(!targets(shard, write_adapter(tmp.path, "shape.gguf", {{Q, {NE0 / 2, NE1}}}), err) && !err.empty(),
              "a pair of another shape: refused");
        const std::string other = (tmp.path / "other.gguf").string();
        fixture::write(other, arch_keys(), {{"token_embd.weight", {NE0, NE1}, kQ8_0, 1}, {Q, {NE0, NE1}, kF16, 2}});
        err.clear();
        check(!targets(other, write_adapter(tmp.path, "embd.gguf", {{"token_embd.weight", {NE0, NE1}}}), err) &&
                  !err.empty(),
              "a tensor the native projections do not serve (token_embd): refused");
        err.clear();
        check(!targets(other, write_adapter(tmp.path, "f16.gguf", {{Q, {NE0, NE1}}}), err) && !err.empty(),
              "a projection whose type has no native kernel (F16): refused");
    }

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_lora_test: no CUDA device, the load checks skipped (%s)\n", g_fail ? "FAIL" : "the rest ok");
        return g_fail ? 1 : 77;
    }
    const fs::path pack = tmp.path / "pack";
    write_pack(pack);

    std::printf("2. load without an adapter: the file's bytes and types\n");
    uint64_t priced_plain = 0;
    {
        NativeDense::set_lora(nullptr);
        Loaded l;
        load(pack, shard, l, priced_plain);
        check(l.ok, "loaded " + l.err);
        int tq = 0, to = 0;
        check(device_bytes(l.wt, Q, tq) == payloads[0] && tq == (int) kQ4_0, "attn_q: its Q4_0 bytes");
        check(device_bytes(l.wt, O, to) == payloads[1] && to == (int) kQ8_0, "attn_output: its Q8_0 bytes");
        check(priced_plain == l.dense.allocated_bytes(), "weight_bytes_for prices what load allocated");
    }

    std::printf("3. load with an adapter on attn_q: merged Q8_0 there, attn_output untouched\n");
    {
        LoraAdapter adapter;
        std::string err;
        check(adapter.open(write_adapter(tmp.path, "q.gguf", {{Q, {NE0, NE1}}}), "qwen4exp", 1.5f, err), "adapter " + err);
        std::vector<uint8_t> want;
        check(maya::qwen::core::lora_merge_q8_0(kQ4_0, payloads[0].data(), NE0, NE1, *adapter.find(Q), want, err),
              "the host merge " + err);
        NativeDense::set_lora(&adapter);
        Loaded l;
        uint64_t priced = 0;
        load(pack, shard, l, priced);
        NativeDense::set_lora(nullptr);
        check(l.ok, "loaded " + l.err);
        int tq = 0, to = 0;
        check(device_bytes(l.wt, Q, tq) == want && tq == (int) kQ8_0, "attn_q: the merged Q8_0 bytes, served as Q8_0");
        check(device_bytes(l.wt, O, to) == payloads[1] && to == (int) kQ8_0, "attn_output: its own Q8_0 bytes");
        check(priced == l.dense.allocated_bytes(), "weight_bytes_for prices the merged Q8_0");
        check(priced > priced_plain, "a Q4_0 projection served as Q8_0 costs more");
    }

    std::printf("native_dense_lora_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
