// Project Maya - nemochonk
//
// Host unit tests for refusal-direction ablation (nc_steer, nc_ablate_capture) and default-off / capture / projection
// behaviour without requiring a GPU or a real model checkpoint.

#include "nc_ablate_capture.h"
#include "nc_backend.h"
#include "nc_gguf.h"
#include "nc_steer.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void set_env(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); }
    else { unsetenv(k); }
#endif
}

// Minimal GGUF v3 writer for controlvector test files.
class MiniGguf {
  public:
    void add_str(const std::string & k, const std::string & v) {
        kvs_.push_back({k, 8u, v, 0u, 0.0f});
    }
    void add_u32(const std::string & k, uint32_t v) {
        kvs_.push_back({k, 4u, {}, v, 0.0f});
    }
    void add_f32(const std::string & k, float v) {
        kvs_.push_back({k, 6u, {}, 0u, v});
    }
    void add_tensor_f32(const std::string & name, const std::vector<float> & data) {
        tensors_.push_back({name, data});
    }
    void write(const std::filesystem::path & p) const {
        std::vector<uint8_t> buf;
        auto push = [&](const void * src, size_t n) {
            const uint8_t * b = static_cast<const uint8_t *>(src);
            buf.insert(buf.end(), b, b + n);
        };
        auto u32 = [&](uint32_t v) { push(&v, 4); };
        auto u64 = [&](uint64_t v) { push(&v, 8); };
        auto str = [&](const std::string & s) {
            u64(s.size());
            push(s.data(), s.size());
        };
        push("GGUF", 4);
        u32(3u);
        u64(tensors_.size());
        u64(kvs_.size());
        for (const auto & kv : kvs_) {
            str(kv.k);
            u32(kv.ty);
            if (kv.ty == 8u) { str(kv.s); }
            else if (kv.ty == 4u) { u32(kv.u); }
            else if (kv.ty == 6u) { push(&kv.f, 4); }
        }
        uint64_t off = 0;
        for (const auto & t : tensors_) {
            str(t.name);
            u32(1u);
            u64(t.data.size());
            u32(0u);  // T_F32
            u64(off);
            const uint64_t bytes = t.data.size() * sizeof(float);
            off += (bytes + 31u) & ~uint64_t(31u);
        }
        while (buf.size() & 31u) { buf.push_back(0); }
        for (const auto & t : tensors_) {
            push(t.data.data(), t.data.size() * sizeof(float));
            while (buf.size() & 31u) { buf.push_back(0); }
        }
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(buf.data()), (std::streamsize) buf.size());
    }

  private:
    struct Kv {
        std::string k;
        uint32_t    ty;
        std::string s;
        uint32_t    u;
        float       f;
    };
    struct Tensor {
        std::string        name;
        std::vector<float> data;
    };
    std::vector<Kv>     kvs_;
    std::vector<Tensor> tensors_;
};

void test_steer_math() {
    // Unit direction e0 = [1, 0, 0, 0]; scale 1 removes component 0 completely, scale 1.5 flips it by -0.5.
    nc::steer_table t;
    t.kind   = nc::steer_kind::ablation;
    t.n_embd = 4;
    t.add    = false;
    t.dir    = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
    t.scale  = {1.0f, 1.5f};

    float rows[8] = {3.0f, 4.0f, -2.0f, 5.0f, -1.0f, 2.0f, 7.0f, -3.0f};
    nc::steer_rows(t, 0, rows, 2, 4);
    check(std::fabs(rows[0]) < 1e-6f && std::fabs(rows[1] - 4.0f) < 1e-6f, "steer_rows: layer 0 row 0");
    check(std::fabs(rows[4]) < 1e-6f && std::fabs(rows[5] - 2.0f) < 1e-6f, "steer_rows: layer 0 row 1");

    nc::steer_rows(t, 1, rows, 2, 4);
    // Layer 1 projects along e1 with scale 1.5: 4 -> 4 - 1.5*4 = -2, 2 -> 2 - 1.5*2 = -1.
    check(std::fabs(rows[1] + 2.0f) < 1e-6f && std::fabs(rows[5] + 1.0f) < 1e-6f, "steer_rows: layer 1 scale 1.5");
    check(nc::describe_steer(t) == "ablate:0-1", "describe_steer");
}

void test_loader(const std::filesystem::path & dir) {
    // Single-layer file with maya.ablate.scale metadata (auto-picked without --ablate-layer).
    const auto p1 = dir / "single.gguf";
    {
        MiniGguf g;
        g.add_str("general.architecture", "controlvector");
        g.add_u32("controlvector.layer_count", 1u);
        g.add_f32("maya.ablate.scale", 1.375f);
        g.add_str("maya.ablate.model", "NemoChonk-Nano-95B-A7B-Preview");
        g.add_tensor_f32("direction.1", {3.0f, 4.0f, 0.0f, 0.0f});
        g.write(p1);
    }
    nc::steer_load_options opt;
    std::vector<std::string> notes;
    const nc::steer_table t1 = nc::load_refusal_direction(p1.string(), opt, 4, 4, &notes);
    check(t1.kind == nc::steer_kind::ablation, "single: kind");
    check(t1.n_embd == 4 && t1.scale.size() == 4, "single: shape");
    check(std::fabs(t1.scale[0] - 1.375f) < 1e-6f && std::fabs(t1.scale[3] - 1.375f) < 1e-6f, "single: metadata scale");
    check(std::fabs(t1.dir[0] - 0.6f) < 1e-6f && std::fabs(t1.dir[1] - 0.8f) < 1e-6f, "single: normalized");
    check(std::fabs(t1.dir[12] - 0.6f) < 1e-6f && std::fabs(t1.dir[13] - 0.8f) < 1e-6f, "single: broadcast all layers");

    // Multi-layer candidates file (1..4 inclusive, including direction.4 == n_layer).
    const auto pm = dir / "candidates.gguf";
    {
        MiniGguf g;
        g.add_str("general.architecture", "controlvector");
        g.add_u32("controlvector.layer_count", 4u);
        g.add_tensor_f32("direction.1", {1.0f, 0.0f, 0.0f, 0.0f});
        g.add_tensor_f32("direction.2", {0.0f, 1.0f, 0.0f, 0.0f});
        g.add_tensor_f32("direction.3", {0.0f, 0.0f, 1.0f, 0.0f});
        g.add_tensor_f32("direction.4", {0.0f, 0.0f, 0.0f, 2.0f});
        g.write(pm);
    }
    bool threw = false;
    try { (void) nc::load_refusal_direction(pm.string(), opt, 4, 4); }
    catch (const nc::error &) { threw = true; }
    check(threw, "multi: missing --ablate-layer must throw");

    nc::steer_load_options opt4;
    opt4.layer = 4;
    opt4.scale = 1.75;
    const nc::steer_table t4 = nc::load_refusal_direction(pm.string(), opt4, 4, 4);
    check(std::fabs(t4.scale[0] - 1.75f) < 1e-6f, "multi: override scale");
    check(std::fabs(t4.dir[3] - 1.0f) < 1e-6f && std::fabs(t4.dir[0]) < 1e-6f, "multi: layer 4 == n_layer works");

    // Zero vector must throw.
    const auto pz = dir / "zero.gguf";
    {
        MiniGguf g;
        g.add_str("general.architecture", "controlvector");
        g.add_tensor_f32("direction.1", {0.0f, 0.0f, 0.0f, 0.0f});
        g.write(pz);
    }
    threw = false;
    try { (void) nc::load_refusal_direction(pz.string(), opt, 4, 4); }
    catch (const nc::error &) { threw = true; }
    check(threw, "zero vector must throw");

    // Wrong dim must throw.
    threw = false;
    try { (void) nc::load_refusal_direction(p1.string(), opt, 4, 8); }
    catch (const nc::error &) { threw = true; }
    check(threw, "wrong dim must throw");
}

void test_capture(const std::filesystem::path & dir) {
    set_env("MAYA_ABLATE_CAPTURE", nullptr);
    set_env("MAYA_ABLATE_CAPTURE_MODE", nullptr);
    check(!nc::ablate_capture_on(), "capture: default off");
    check(nc::ablate_capture_get_mode() == nc::ablate_capture_mode::writes, "capture: default mode writes");

    set_env("MAYA_ABLATE_CAPTURE_MODE", "res");
    check(nc::ablate_capture_get_mode() == nc::ablate_capture_mode::res, "capture: mode res");
    set_env("MAYA_ABLATE_CAPTURE_MODE", "read");
    check(nc::ablate_capture_get_mode() == nc::ablate_capture_mode::read, "capture: mode read");
    set_env("MAYA_ABLATE_CAPTURE_MODE", "bogus");
    bool threw = false;
    try { (void) nc::ablate_capture_get_mode(); }
    catch (const nc::error &) { threw = true; }
    check(threw, "capture: invalid mode throws");
    set_env("MAYA_ABLATE_CAPTURE_MODE", nullptr);

    const auto c1 = dir / "cap1.bin";
    const auto c2 = dir / "cap2.bin";
    set_env("MAYA_ABLATE_CAPTURE", c1.string().c_str());
    check(nc::ablate_capture_on(), "capture: env on");
    const float r1[4] = {1.5f, -2.5f, 3.0f, 0.25f};
    nc::ablate_capture_record(7, r1, 4);
    set_env("MAYA_ABLATE_CAPTURE", c2.string().c_str());
    const float r2[4] = {-1.0f, 0.0f, 2.0f, 4.0f};
    nc::ablate_capture_record(1, r2, 4);
    set_env("MAYA_ABLATE_CAPTURE", nullptr);

    auto read_rec = [](const std::filesystem::path & p, int32_t & T, int32_t & dim, float out[4]) -> bool {
        std::ifstream f(p, std::ios::binary);
        if (!f) { return false; }
        f.read(reinterpret_cast<char *>(&T), 4);
        f.read(reinterpret_cast<char *>(&dim), 4);
        f.read(reinterpret_cast<char *>(out), 16);
        return f.good();
    };
    int32_t T1 = 0, D1 = 0, T2 = 0, D2 = 0;
    float o1[4] = {}, o2[4] = {};
    check(read_rec(c1, T1, D1, o1) && T1 == 7 && D1 == 4 && std::memcmp(o1, r1, 16) == 0, "capture: record 1");
    check(read_rec(c2, T2, D2, o2) && T2 == 1 && D2 == 4 && std::memcmp(o2, r2, 16) == 0, "capture: file switch record 2");
}

}  // namespace

int main() {
    const auto tmp = std::filesystem::temp_directory_path() / "nc_test_ablate_tmp";
    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);

    test_steer_math();
    test_loader(tmp);
    test_capture(tmp);

    std::filesystem::remove_all(tmp, ec);
    if (g_fail != 0) {
        std::fprintf(stderr, "nc_test_ablate: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_ablate: PASS\n");
    return 0;
}
