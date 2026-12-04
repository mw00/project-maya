// rope_yarn_golden_test: kernels/rope_yarn_math.hpp against the recorded golden file rope_current.txt
// (8 configurations x all pairs x 3 positions; written from the pre-rewrite build):
//   cfg   freq_scale / mscale / corr dims as %.17g text       -> bit-identical (compared as the same text)
//   args  the five float32 kernel arguments                    -> bit-identical
//   ramp  float32 ramp per pair                                -> bit-identical
//   angle theta, cos, sin float32 bits                         -> within 2 ulp (cos / sin come from the host libm)
// The RopeScaling members are mirrored here with the same one-line calls rope_scaling.hpp makes.
#include "maya/qwen/kernels/rope_yarn_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "vec_util.hpp"

using namespace maya::qwen::kernels;

namespace {

struct Cfg {
    const char* name;
    RopeScalingType type;
    double base, factor, fs_in, orig, ext, attn, bf, bs;
    int n_rot;
};

const Cfg kCfgs[] = {
    {"none", RopeScalingType::None, 1e7, 1.0, 0, 262144, 0, 1.0, 32, 1, 64},
    {"linear2", RopeScalingType::Linear, 1e7, 2.0, 0, 262144, 0, 1.0, 32, 1, 64},
    {"yarn4_big", RopeScalingType::YaRN, 1e7, 4.0, 0, 262144, 1.0, 1.0, 32, 1, 64},
    {"yarn4_small", RopeScalingType::YaRN, 1e4, 4.0, 0, 4096, 1.0, 1.0, 32, 1, 64},
    {"yarn8_128", RopeScalingType::YaRN, 1e6, 8.0, 0, 8192, 1.0, 1.0, 32, 1, 128},
    {"yarn4_ext05", RopeScalingType::YaRN, 1e7, 4.0, 0, 262144, 0.5, 1.2, 32, 1, 64},
    {"yarn2_fsin", RopeScalingType::YaRN, 1e7, 2.0, 0.4, 32768, 1.0, 1.0, 16, 2, 64},
    {"yarn_degenerate", RopeScalingType::YaRN, 1e4, 2.0, 0, 64, 1.0, 1.0, 32, 1, 8},
};

struct Args {
    float freq_scale, corr_low, corr_high, ext_factor, attn_factor;
};

const Cfg* find(const std::string& n) {
    for (const Cfg& c : kCfgs)
        if (n == c.name) return &c;
    return nullptr;
}

Args kernel_args(const Cfg& c) {
    if (c.type == RopeScalingType::None) return Args{1.f, 0.f, 0.f, 0.f, 1.f};
    double cd[2];
    yarn::corr_dims(c.n_rot, c.orig, c.bf, c.bs, c.base, cd);
    return Args{(float)yarn::freq_scale(c.type, c.fs_in, c.factor), (float)cd[0], (float)cd[1], (float)c.ext, (float)c.attn};
}

std::string fmt17(double v) {
    char b[64];
    std::snprintf(b, sizeof b, "%.17g", v);
    return b;
}

float from_hex(const std::string& s) {
    const uint32_t u = (uint32_t)std::strtoul(s.c_str(), nullptr, 16);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string path = argc > 1 ? argv[1] : cp2::data_dir() + "/rope-vectors/rope_current.txt";
    std::ifstream f(path);
    if (!f) {
        std::printf("FAIL: cannot open %s\n", path.c_str());
        return 1;
    }
    int bad = 0, ncfg = 0, nargs = 0, nramp = 0, nang = 0;
    int64_t worst = 0;
    std::string ln;
    while (std::getline(f, ln)) {
        std::istringstream ss(ln);
        std::vector<std::string> p;
        for (std::string t; ss >> t;) p.push_back(t);
        if (p.empty()) continue;
        const Cfg* c = p.size() > 1 ? find(p[1]) : nullptr;
        if (!c) { std::printf("FAIL unknown config in line: %s\n", ln.c_str()); ++bad; continue; }
        if (p[0] == "cfg") {
            // cfg <name> n_rot N invalid X freq_scale F mscale M corr LO HI
            double cd[2];
            yarn::corr_dims(c->n_rot, c->orig, c->bf, c->bs, c->base, cd);
            const double fs = yarn::freq_scale(c->type, c->fs_in, c->factor);
            const double ms = yarn::mscale(c->ext, c->attn, fs);
            const bool ok = p[7] == fmt17(fs) && p[9] == fmt17(ms) && p[11] == fmt17(cd[0]) && p[12] == fmt17(cd[1]);
            if (!ok) {
                ++bad;
                std::printf("FAIL cfg %s: got %s %s %s %s want %s %s %s %s\n", c->name, fmt17(fs).c_str(), fmt17(ms).c_str(), fmt17(cd[0]).c_str(), fmt17(cd[1]).c_str(),
                            p[7].c_str(), p[9].c_str(), p[11].c_str(), p[12].c_str());
            }
            ++ncfg;
        } else if (p[0] == "args") {
            const Args a = kernel_args(*c);
            const float w[5] = {from_hex(p[2]), from_hex(p[3]), from_hex(p[4]), from_hex(p[5]), from_hex(p[6])};
            const float g[5] = {a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor};
            for (int i = 0; i < 5; ++i)
                if (cp2::f2u(g[i]) != cp2::f2u(w[i])) { ++bad; std::printf("FAIL args %s field %d\n", c->name, i); }
            ++nargs;
        } else if (p[0] == "ramp") {
            const Args a = kernel_args(*c);
            const int pair = std::atoi(p[2].c_str());
            const float r = yarn::ramp(a.corr_low, a.corr_high, pair);
            if (cp2::f2u(r) != cp2::f2u(from_hex(p[3]))) { ++bad; std::printf("FAIL ramp %s pair %d\n", c->name, pair); }
            ++nramp;
        } else if (p[0] == "angle") {
            const Args a = kernel_args(*c);
            const int pair = std::atoi(p[2].c_str());
            const float theta = from_hex(p[4]);
            float co, si;
            yarn::scaled_angle(theta, a.freq_scale, a.corr_low, a.corr_high, a.ext_factor, a.attn_factor, pair, co, si);
            const int64_t u = std::max(cp2::ulp_diff(co, from_hex(p[5])), cp2::ulp_diff(si, from_hex(p[6])));
            if (u > worst) worst = u;
            if (u > 2) { ++bad; std::printf("FAIL angle %s pair %d pos %s: %lld ulp\n", c->name, pair, p[3].c_str(), (long long)u); }
            ++nang;
        }
    }
    std::printf("cfg %d  args %d  ramp %d (bit-exact)  angle %d (worst %lld ulp)  failures %d\n", ncfg, nargs, nramp, nang, (long long)worst, bad);
    if (ncfg != 8 || nargs != 8 || nramp == 0 || nang == 0) { std::printf("FAIL: golden file incomplete\n"); return 1; }
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
