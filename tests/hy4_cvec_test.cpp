// CPU tests for the Hy4 control-vector file loader and cache-identity tag helpers.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include <unistd.h>

#include "../src/hy4/hy4_cvec.hpp"

static int g_fail = 0;
#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__);       \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

static std::string write_file(const std::string& name, const std::vector<uint8_t>& b) {
    const std::string p = "/tmp/" + name + "_" + std::to_string((long long) getpid()) + ".bin";
    std::ofstream f(p, std::ios::binary);
    f.write((const char*) b.data(), (std::streamsize) b.size());
    return p;
}

static std::vector<uint8_t> make_file(int P, int H, int K, int E, float v = 1.0f, int zero_point = -1,
                                      int nan_at = -1) {
    std::vector<float> vals((size_t) P * H * K * E, v);
    if (zero_point >= 0) {
        for (int h = 0; h < H; ++h)
            for (int j = 0; j < K; ++j)
                for (int d = 0; d < E; ++d) vals[(((size_t) zero_point * H + h) * K + j) * E + d] = 0.0f;
    }
    if (nan_at >= 0) vals[(size_t) nan_at] = NAN;
    std::vector<uint8_t> b(16 + vals.size() * sizeof(float));
    int32_t hd[4] = {P, H, K, E};
    std::memcpy(b.data(), hd, 16);
    std::memcpy(b.data() + 16, vals.data(), vals.size() * sizeof(float));
    return b;
}

int main() {
    std::string err;
    // valid small file: point 0 all-zero, point >= 1 non-zero
    const int P = 3, H = 2, K = 2, E = 8;
    auto good = make_file(P, H, K, E, 1.0f, 0);
    const std::string pg = write_file("cvec_good", good);
    hy4::CvecFile c;
    CHECK(c.load(pg, P - 1, H, E, 1.0f, err), "valid file loads");
    CHECK(c.loaded && c.points == P && c.hc == H && c.k == K && E == 8, "shape preserved");
    CHECK(c.digest.size() == 32, "digest is 32 hex");
    CHECK(c.tag.rfind(" cvec=1:", 0) == 0 && c.tag.find(":k=2:") != std::string::npos &&
              c.tag.find(":scale=1:") != std::string::npos && c.tag.find(":points=0-2") != std::string::npos,
          "tag fields");
    CHECK(c.point_table(0) && c.point_table(0)[0] == 0.0f, "point 0 table present and zero");

    // bad shapes
    {
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(pg, P, H, E, 1.0f, e), "points mismatch rejected");
        CHECK(!x.load(pg, P - 1, H + 1, E, 1.0f, e), "hc mismatch rejected");
        CHECK(!x.load(pg, P - 1, H, E + 1, 1.0f, e), "E mismatch rejected");
        CHECK(!x.load(pg, P - 1, H, E, 0.0f, e), "scale 0 rejected");
        CHECK(!x.load(pg, P - 1, H, E, -1.0f, e), "negative scale rejected");
        CHECK(!x.load(pg, P - 1, H, E, NAN, e), "NaN scale rejected");
        CHECK(!x.load("", P - 1, H, E, 1.0f, e), "empty path rejected");
        CHECK(!x.load("/nonexistent/hy4_cvec.bin", P - 1, H, E, 1.0f, e), "missing file rejected");
    }
    // truncated / extra / NaN / zero point >= 1 / all zero
    {
        auto b = good;
        b.pop_back();
        auto p = write_file("cvec_trunc", b);
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(p, P - 1, H, E, 1.0f, e), "truncated rejected");
    }
    {
        auto b = good;
        b.push_back(0);
        auto p = write_file("cvec_extra", b);
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(p, P - 1, H, E, 1.0f, e), "extra bytes rejected");
    }
    {
        auto b = make_file(P, H, K, E, 1.0f, -1, 16 + 4);   // point 0 value NaN allowed? must still reject non-finite
        auto p = write_file("cvec_nan", b);
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(p, P - 1, H, E, 1.0f, e), "NaN rejected");
    }
    {
        auto b = make_file(P, H, K, E, 1.0f, 1);   // point 1 zero
        auto p = write_file("cvec_zero1", b);
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(p, P - 1, H, E, 1.0f, e), "zero direction at point >= 1 rejected");
    }
    {
        auto b = make_file(P, H, K, E, 1.0f);
        // zero all points >= 1, keep point 0 zero too
        for (size_t i = 16; i < b.size(); i += 4) {
            float z = 0.0f;
            std::memcpy(b.data() + i, &z, 4);
        }
        auto p = write_file("cvec_allzero", b);
        hy4::CvecFile x;
        std::string e;
        CHECK(!x.load(p, P - 1, H, E, 1.0f, e), "all-zero file rejected");
    }
    // identity parser: base + optional cvec tag + optional swatail=none, fixed order/exact
    {
        const std::string base = "hy4:pack:ctx:kv";
        const std::string tag = " cvec=1:abc:k=2:scale=1:mode=project:points=0-42";
        std::string out;
        bool sw = false;
        CHECK(hy4::split_cvec_identity(base, base, &out, &sw) && out.empty() && !sw, "identity base");
        CHECK(hy4::split_cvec_identity(base + tag, base, &out, &sw) && out == tag && !sw, "identity cvec");
        CHECK(hy4::split_cvec_identity(base + " swatail=none", base, &out, &sw) && out.empty() && sw, "identity swatail");
        CHECK(hy4::split_cvec_identity(base + tag + " swatail=none", base, &out, &sw) && out == tag && sw,
              "identity cvec+swatail");
        const std::string ltag = " lora=1:4e4c3bb7662ac83eeb088209d588681f:scale=1:mode=lora_add:pairs=65";
        CHECK(hy4::split_cvec_identity(base + ltag, base, &out, &sw) && out == ltag && !sw, "identity lora only");
        CHECK(hy4::split_cvec_identity(base + tag + ltag, base, &out, &sw) && out == tag + ltag && !sw,
              "identity cvec+lora combined");
        CHECK(hy4::split_cvec_identity(base + tag + ltag + " swatail=none", base, &out, &sw) &&
              out == tag + ltag && sw, "identity cvec+lora+swatail");
        CHECK(!hy4::split_cvec_identity(base + ltag + tag, base, &out, &sw), "wrong cvec/lora order rejected");
        CHECK(!hy4::split_cvec_identity(base + ltag + ltag, base, &out, &sw), "duplicate lora rejected");
        CHECK(!hy4::split_cvec_identity(base + " swatail=none" + tag, base, &out, &sw), "wrong suffix order rejected");
        CHECK(!hy4::split_cvec_identity(base + tag + tag, base, &out, &sw), "duplicate cvec rejected");
        CHECK(!hy4::split_cvec_identity(base + " extra", base, &out, &sw), "unknown suffix rejected");
        CHECK(!hy4::split_cvec_identity("other" + tag, base, &out, &sw), "wrong base rejected");
    }
    // real refusal-directions file (if present)
    {
        const std::string real = "/mnt/data_ssd/LLM/models/Hy4-Flash-Maya-GGUF/Hy4-flash-refusal-directions.bin";
        if (std::filesystem::exists(real)) {
            hy4::CvecFile x;
            std::string e;
            CHECK(x.load(real, 42, 4, 3072, 1.0f, e), "real refusal-directions file loads");
            CHECK(x.points == 43 && x.hc == 4 && x.k == 2 && x.E == 3072, "real file shape");
            if (!e.empty()) std::fprintf(stderr, "real load error: %s\n", e.c_str());
        }
    }
    for (const std::string& p : {pg}) std::remove(p.c_str());
    if (g_fail) {
        std::fprintf(stderr, "hy4_cvec_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("hy4_cvec_test: PASS\n");
    return 0;
}
