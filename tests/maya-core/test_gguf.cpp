// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Project Maya - qwen4moe
//
// Tests for the qwen4moe GGUF reader (maya-core/q4_gguf.cpp).
//   test_gguf                 writes small GGUF files (plain, aligned to 64, split in two, truncated) and reads them back
//   test_gguf FILE.gguf       prints the keys and tensors of FILE (to compare with another reader)

#include "q4_gguf.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

// Minimal GGUF writer for the test (little-endian hosts).
struct writer {
    std::vector<uint8_t> b;

    template <typename T> void put(T v) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string & s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_u32(const std::string & k, uint32_t v) { str(k); put<uint32_t>(4); put<uint32_t>(v); }
    void kv_u16(const std::string & k, uint16_t v) { str(k); put<uint32_t>(2); put<uint16_t>(v); }
    void kv_i32(const std::string & k, int32_t v) { str(k); put<uint32_t>(5); put<int32_t>(v); }
    void kv_f32(const std::string & k, float v) { str(k); put<uint32_t>(6); put<float>(v); }
    void kv_bool(const std::string & k, bool v) { str(k); put<uint32_t>(7); put<uint8_t>(v ? 1 : 0); }
    void kv_str(const std::string & k, const std::string & v) { str(k); put<uint32_t>(8); str(v); }
    void kv_arr_u64(const std::string & k, const std::vector<uint64_t> & v) {
        str(k); put<uint32_t>(9); put<uint32_t>(10); put<uint64_t>(v.size());
        for (uint64_t x : v) put<uint64_t>(x);
    }
    void kv_arr_i32(const std::string & k, const std::vector<int32_t> & v) {
        str(k); put<uint32_t>(9); put<uint32_t>(5); put<uint64_t>(v.size());
        for (int32_t x : v) put<int32_t>(x);
    }
    void kv_arr_bool(const std::string & k, const std::vector<bool> & v) {
        str(k); put<uint32_t>(9); put<uint32_t>(7); put<uint64_t>(v.size());
        for (bool x : v) put<uint8_t>(x ? 1 : 0);
    }
    void kv_arr_str(const std::string & k, const std::vector<std::string> & v) {
        str(k); put<uint32_t>(9); put<uint32_t>(8); put<uint64_t>(v.size());
        for (const auto & x : v) str(x);
    }
};

struct tensor_def {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type;
    std::vector<uint8_t> bytes;
};

// header + kvs (via callback) + tensor infos + padding + data
std::vector<uint8_t> build(uint32_t align, const std::function<void(writer &, uint64_t &)> & kvs,
                           const std::vector<tensor_def> & tensors) {
    writer kvw;
    uint64_t n_kv = 0;
    kvs(kvw, n_kv);
    if (align != 32) {
        kvw.kv_u32("general.alignment", align);
        ++n_kv;
    }
    writer w;
    w.put<uint32_t>(0x46554747u);
    w.put<uint32_t>(3);
    w.put<uint64_t>(tensors.size());
    w.put<uint64_t>(n_kv);
    w.b.insert(w.b.end(), kvw.b.begin(), kvw.b.end());
    uint64_t off = 0;
    std::vector<uint64_t> offs;
    for (const auto & t : tensors) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) w.put<int64_t>(d);
        w.put<uint32_t>(t.type);
        w.put<uint64_t>(off);
        offs.push_back(off);
        off += (t.bytes.size() + align - 1) / align * align;
    }
    while (w.b.size() % align) w.b.push_back(0);
    for (size_t i = 0; i < tensors.size(); ++i) {
        w.b.insert(w.b.end(), tensors[i].bytes.begin(), tensors[i].bytes.end());
        while ((w.b.size()) % align) w.b.push_back(0);
    }
    return w.b;
}

void save(const std::string & path, const std::vector<uint8_t> & b) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
}

std::vector<tensor_def> sample_tensors() {
    std::vector<tensor_def> ts;
    tensor_def a{"blk.0.attn_q.weight", {8, 4}, q4::T_F32, {}};
    for (int i = 0; i < 32; ++i) {
        float v = (float) i * 0.5f - 3.0f;
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        a.bytes.insert(a.bytes.end(), p, p + 4);
    }
    ts.push_back(a);
    tensor_def b{"token_embd.weight", {64, 3}, q4::T_Q8_0, std::vector<uint8_t>(2 * 34 * 3, 7)};
    ts.push_back(b);
    tensor_def c{"blk.0.ffn_gate_exps.weight", {32, 2, 4}, q4::T_F16, std::vector<uint8_t>(32 * 2 * 4 * 2, 1)};
    ts.push_back(c);
    return ts;
}

void sample_kvs(writer & w, uint64_t & n) {
    w.kv_str("general.architecture", "qwen4exp");                ++n;
    w.kv_u32("qwen4exp.block_count", 40);                         ++n;
    w.kv_u16("qwen4exp.small", 7);                                ++n;
    w.kv_i32("qwen4exp.signed", -5);                              ++n;
    w.kv_f32("qwen4exp.rope.freq_base", 1.0e7f);                  ++n;
    w.kv_bool("tokenizer.ggml.add_bos_token", false);             ++n;
    w.kv_arr_u64("qwen4exp.ple.layer_multipliers", {1, 3, 0xFFFFFFFFFFFFFFFFull}); ++n;
    w.kv_arr_i32("qwen4exp.attention.compress_ratios", {0, 0, 0, 4}); ++n;
    w.kv_arr_bool("qwen4exp.attention.recurrent_layers", {true, true, true, false}); ++n;
    w.kv_arr_str("tokenizer.ggml.tokens", {"a", "b", "<|im_start|>"}); ++n;
}

void test_plain(const std::string & dir, uint32_t align) {
    const std::string path = dir + "/q4_gguf_test_" + std::to_string(align) + ".gguf";
    save(path, build(align, sample_kvs, sample_tensors()));
    auto f = q4::gguf_model_file::open(path);
    CHECK(f->version() == 3);
    CHECK(f->n_parts() == 1);
    std::string arch;
    CHECK(f->get("general.architecture", arch) && arch == "qwen4exp");
    uint32_t n_layer = 0;
    CHECK(f->get("qwen4exp.block_count", n_layer) && n_layer == 40);
    uint32_t small = 0;
    CHECK(f->get("qwen4exp.small", small) && small == 7);
    int32_t sg = 0;
    CHECK(f->get("qwen4exp.signed", sg) && sg == -5);
    bool threw = false;
    try {
        uint32_t u = 0;
        f->get("qwen4exp.signed", u);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
    float fb = 0;
    CHECK(f->get("qwen4exp.rope.freq_base", fb) && fb == 1.0e7f);
    bool bos = true;
    CHECK(f->get("tokenizer.ggml.add_bos_token", bos) && !bos);
    std::vector<uint64_t> mul;
    CHECK(f->get_arr("qwen4exp.ple.layer_multipliers", mul) && mul.size() == 3 && mul[2] == 0xFFFFFFFFFFFFFFFFull);
    std::vector<uint32_t> cr;
    CHECK(f->get_key_or_arr("qwen4exp.attention.compress_ratios", cr, 4) && cr[3] == 4 && cr[0] == 0);
    threw = false;
    try {
        f->get_key_or_arr("qwen4exp.attention.compress_ratios", cr, 5);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
    std::vector<uint32_t> rec;
    CHECK(f->get_arr("qwen4exp.attention.recurrent_layers", rec) && rec.size() == 4 && rec[0] == 1 && rec[3] == 0);
    std::vector<uint32_t> bl;
    CHECK(f->get_key_or_arr("qwen4exp.block_count", bl, 3) && bl.size() == 3 && bl[2] == 40);
    std::vector<std::string> toks;
    CHECK(f->get_arr("tokenizer.ggml.tokens", toks) && toks.size() == 3 && toks[2] == "<|im_start|>");
    CHECK(!f->has("missing.key"));
    uint32_t dummy = 123;
    CHECK(!f->get("missing.key", dummy) && dummy == 123);

    CHECK(f->tensors().size() == 3);
    const q4::gguf_tensor * q = f->tensor("blk.0.attn_q.weight");
    CHECK(q && q->ne[0] == 8 && q->ne[1] == 4 && q->type == q4::T_F32 && q->nbytes == 128);
    if (q) {
        float v0 = 0, v31 = 0;
        std::memcpy(&v0, q->data, 4);
        std::memcpy(&v31, q->data + 31 * 4, 4);
        CHECK(v0 == -3.0f && v31 == 12.5f);
        CHECK(((uintptr_t) (q->data - (const uint8_t *) nullptr)) % 1 == 0);
    }
    const q4::gguf_tensor * e = f->tensor("token_embd.weight");
    CHECK(e && e->nbytes == 2 * 34 * 3 && e->data[0] == 7 && e->nrows() == 3);
    const q4::gguf_tensor * g = f->tensor("blk.0.ffn_gate_exps.weight");
    CHECK(g && g->n_dims == 3 && g->ne[2] == 4 && g->nbytes == 32 * 2 * 4 * 2 && g->shape_str() == "[32, 2, 4]");
    CHECK(f->data_bytes() == 128 + 204 + 512);
    std::remove(path.c_str());
}

void test_truncated(const std::string & dir) {
    const std::string path = dir + "/q4_gguf_test_trunc.gguf";
    std::vector<uint8_t> b = build(32, sample_kvs, sample_tensors());
    for (size_t cut : {size_t(3), size_t(20), size_t(100), b.size() - 1}) {
        std::vector<uint8_t> t(b.begin(), b.begin() + (long) cut);
        save(path, t);
        bool threw = false;
        try {
            q4::gguf_model_file::open(path);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw);
    }
    // bad magic
    std::vector<uint8_t> bad = b;
    bad[0] = 'X';
    save(path, bad);
    bool threw = false;
    try {
        q4::gguf_model_file::open(path);
    } catch (const q4::error & e) {
        threw = std::string(e.what()).find("not a GGUF") != std::string::npos;
    }
    CHECK(threw);
    std::remove(path.c_str());
}

void test_split(const std::string & dir) {
    const std::string prefix = dir + "/q4split";
    const std::string p1 = prefix + "-00001-of-00002.gguf";
    const std::string p2 = prefix + "-00002-of-00002.gguf";
    auto ts = sample_tensors();
    std::vector<tensor_def> t1(ts.begin(), ts.begin() + 2), t2(ts.begin() + 2, ts.end());
    save(p1, build(32, [](writer & w, uint64_t & n) {
        sample_kvs(w, n);
        w.kv_u16("split.no", 0); ++n;
        w.kv_u16("split.count", 2); ++n;
        w.kv_i32("split.tensors.count", 3); ++n;
    }, t1));
    save(p2, build(32, [](writer & w, uint64_t & n) {
        w.kv_u16("split.no", 1); ++n;
        w.kv_u16("split.count", 2); ++n;
        w.kv_i32("split.tensors.count", 3); ++n;
    }, t2));
    auto f = q4::gguf_model_file::open(p1);
    CHECK(f->n_parts() == 2);
    CHECK(f->tensors().size() == 3);
    const q4::gguf_tensor * g = f->tensor("blk.0.ffn_gate_exps.weight");
    CHECK(g && g->part == 1 && g->data[0] == 1);
    bool threw = false;
    try {
        q4::gguf_model_file::open(p2);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);
    std::remove(p1.c_str());
    std::remove(p2.c_str());
}

void test_split_metadata_only(const std::string & dir) {
    const std::string prefix = dir + "/q4split_metaonly";
    const std::string p1 = prefix + "-00001-of-00002.gguf";
    const std::string p2 = prefix + "-00002-of-00002.gguf";
    auto ts = sample_tensors();

    // Build part 1 with 0 tensors and NO trailing alignment padding so its size is not a multiple of 32.
    writer kvw;
    uint64_t n_kv = 0;
    sample_kvs(kvw, n_kv);
    kvw.kv_u16("split.no", 0); ++n_kv;
    kvw.kv_u16("split.count", 2); ++n_kv;
    kvw.kv_i32("split.tensors.count", (int32_t) ts.size()); ++n_kv;
    kvw.kv_str("test.unpadded_pad", "x"); ++n_kv;
    writer w1;
    w1.put<uint32_t>(0x46554747u);
    w1.put<uint32_t>(3);
    w1.put<uint64_t>(0);  // 0 tensors in metadata-only shard
    w1.put<uint64_t>(n_kv);
    w1.b.insert(w1.b.end(), kvw.b.begin(), kvw.b.end());
    if (w1.b.size() % 32 == 0) {
        // Ensure the header intentionally ends unaligned to exercise the 0-tensor guard.
        writer kvw2;
        uint64_t n_kv2 = 0;
        sample_kvs(kvw2, n_kv2);
        kvw2.kv_u16("split.no", 0); ++n_kv2;
        kvw2.kv_u16("split.count", 2); ++n_kv2;
        kvw2.kv_i32("split.tensors.count", (int32_t) ts.size()); ++n_kv2;
        kvw2.kv_str("test.unpadded_pad", "xx"); ++n_kv2;
        w1.b.clear();
        w1.put<uint32_t>(0x46554747u);
        w1.put<uint32_t>(3);
        w1.put<uint64_t>(0);
        w1.put<uint64_t>(n_kv2);
        w1.b.insert(w1.b.end(), kvw2.b.begin(), kvw2.b.end());
    }
    CHECK((w1.b.size() % 32) != 0);
    save(p1, w1.b);

    save(p2, build(32, [&](writer & w, uint64_t & n) {
        w.kv_u16("split.no", 1); ++n;
        w.kv_u16("split.count", 2); ++n;
        w.kv_i32("split.tensors.count", (int32_t) ts.size()); ++n;
    }, ts));

    auto f = q4::gguf_model_file::open(p1);
    CHECK(f->n_parts() == 2);
    CHECK(f->tensors().size() == ts.size());
    std::string arch;
    CHECK(f->get("general.architecture", arch) && arch == "qwen4exp");
    const q4::gguf_tensor * q = f->tensor("blk.0.attn_q.weight");
    CHECK(q && q->part == 1 && q->nbytes == 128);
    const q4::gguf_tensor * g = f->tensor("blk.0.ffn_gate_exps.weight");
    CHECK(g && g->part == 1 && g->data[0] == 1);

    // Ensure a shard WITH tensors truncated before alignment padding still fails cleanly.
    const std::string p_bad = dir + "/q4_gguf_test_trunc_align.gguf";
    writer w_bad;
    w_bad.put<uint32_t>(0x46554747u);
    w_bad.put<uint32_t>(3);
    w_bad.put<uint64_t>(1);
    w_bad.put<uint64_t>(0);
    w_bad.str("t");
    w_bad.put<uint32_t>(1);
    w_bad.put<int64_t>(4);
    w_bad.put<uint32_t>(q4::T_F32);
    w_bad.put<uint64_t>(0);
    CHECK((w_bad.b.size() % 32) != 0);
    save(p_bad, w_bad.b);
    bool threw = false;
    try {
        q4::gguf_model_file::open(p_bad);
    } catch (const q4::error &) {
        threw = true;
    }
    CHECK(threw);

    std::remove(p1.c_str());
    std::remove(p2.c_str());
    std::remove(p_bad.c_str());
}

int dump(const char * path) {
    try {
        auto f = q4::gguf_model_file::open(path);
        std::printf("version %u, %zu part(s), %zu keys, %zu tensors, %" PRIu64 " tensor bytes\n", f->version(),
                    f->n_parts(), f->kvs().size(), f->tensors().size(), f->data_bytes());
        for (const auto & kv : f->kvs()) {
            std::printf("kv %s %s", kv.key.c_str(), q4::gv_name(kv.type));
            if (kv.type == q4::gv::arr) {
                std::printf(" of %s x%" PRIu64, q4::gv_name(kv.arr_type), kv.n);
            } else if (kv.type == q4::gv::str) {
                std::printf(" \"%.40s\"", kv.s.c_str());
            }
            std::printf("\n");
        }
        for (const auto & t : f->tensors()) {
            std::printf("tensor %s %s %s %" PRIu64 "\n", t.name.c_str(), q4::type_name(t.type), t.shape_str().c_str(),
                        t.nbytes);
        }
    } catch (const q4::error & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc > 1) {
        return dump(argv[1]);
    }
    const char * tmp = std::getenv("TMPDIR");
    const std::string dir = tmp && *tmp ? tmp : ".";
    test_plain(dir, 32);
    test_plain(dir, 64);
    test_truncated(dir);
    test_split(dir);
    test_split_metadata_only(dir);
    if (g_fail) {
        std::fprintf(stderr, "test_gguf: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_gguf: all checks passed\n");
    return 0;
}
