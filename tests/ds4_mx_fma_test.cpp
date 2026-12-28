#include "../src/ds4/ds4_gguf_cpu.hpp"
#include "../src/ds4/ds4_mx_fma.hpp"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <stdexcept>

namespace gg = maya::ds4::gguf;
namespace d = maya::ds4::gguf::detail;
static float value(uint32_t bits) { float f; std::memcpy(&f, &bits, 4); return f; }
static uint32_t bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
// Blocks 0 and 8 update the same accumulator. The second dot is
// 12 * (127 + 127 + 87) + 5 = 4097, a double-rounding witness with the first block's addend.
// Subnormal and non-finite activation blocks: the scale may round to 0, or a tiny scale may make x/sc exceed 127.
// scalar and vector quantizers must give the same finite bytes (no int8 wrap, no division by 0); q8_round stays finite.
static void check_subnormal_activation() {
    constexpr int K = 256;
    std::vector<float> x(K);
    std::vector<uint8_t> a(gg::mx_act_bytes(K)), b(gg::mx_act_bytes(K));
    auto quant_both = [&] {
        gg::mx_quant(x.data(), K, a.data());
        gg::mx_quant_blocks_scalar(x.data(), 0, K / 32, b.data(), K);
        if (std::memcmp(a.data(), b.data(), a.size())) throw std::runtime_error("subnormal quant: scalar/vector differ");
    };
    // min subnormal: am/127 underflows to 0 -> all codes and scale 0 (no x/0, no UB cast)
    for (float& f : x) f = std::ldexp(1.0f, -149);
    quant_both();
    if (gg::mx_act_scale(a.data(), K, 0) != 0.0f) throw std::runtime_error("subnormal quant: tiny block kept a scale");
    for (int j = 0; j < 32; ++j)
        if (gg::mx_act_value(a.data(), 0, j) != 0) throw std::runtime_error("subnormal quant: tiny block kept a code");
    // 190 * min subnormal: the scale is 1 * min subnormal, x/sc = 190 -> both clamp to 127 (not int8 wrap)
    for (int j = 0; j < K; ++j) x[j] = (j & 1 ? -1.0f : 1.0f) * 190.0f * std::ldexp(1.0f, -149);
    quant_both();
    for (int j = 0; j < 32; ++j)
        if (std::abs(gg::mx_act_value(a.data(), 0, j)) > 127) throw std::runtime_error("subnormal quant: code past 127");
    for (int q = 0; q < 32; ++q) x[q] = (q == 0 ? std::numeric_limits<float>::quiet_NaN()
                                                : q == 1 ? std::numeric_limits<float>::infinity()
                                                : q == 2 ? -std::numeric_limits<float>::infinity() : 1.5f);
    quant_both();
    std::vector<float> out(K);
    gg::q8_round(x.data(), K, out.data());
    for (float f : out)
        if (!std::isfinite(f)) throw std::runtime_error("q8_round left a non-finite value");
}

static void check_rounding_dispatch() {
    // Two full groups so every vector tier can run the witness.
    constexpr int width = 512, row_bytes = width / 32 * 17;
    constexpr int qbytes = width, scale_lanes = width / 32;
    std::vector<uint8_t> weights(row_bytes), act(gg::mx_act_bytes(width));
    for (int offset = 0; offset < row_bytes; offset += 17) weights[offset] = 128;
    weights[1] = 1;
    weights[8 * 17 + 1] = 7;
    weights[8 * 17 + 2] = 7;
    weights[8 * 17 + 3] = 7;
    weights[8 * 17 + 4] = 1;
    act[0] = 1;
    act[256] = 127;
    act[257] = 127;
    act[258] = 87;
    act[259] = 5;
    auto set_lane = [&](int lane, float scale, int32_t correction) {
        std::memcpy(act.data() + qbytes + lane * sizeof(float), &scale, sizeof(scale));
        std::memcpy(act.data() + qbytes + scale_lanes * sizeof(float) + lane * sizeof(int32_t),
                    &correction, sizeof(correction));
    };
    set_lane(0, std::ldexp(1.0f, -53), -12);
    set_lane(8, std::ldexp(4097.0f, -24), -12 * (127 + 127 + 87 + 5));
    const void* activation[] = {act.data()};
    float reference = 0, result = 0;
    float* ref[] = {&reference};
    float* got[] = {&result};
    gg::mx_rows_reference(weights.data(), row_bytes, width, 0, 1, activation, 1, ref);
    const float a = 4097.0f, b = std::ldexp(a, -24), c = std::ldexp(1.0f, -53);
    const float rounded = static_cast<float>(static_cast<double>(a) * static_cast<double>(b) + c);
    if (bits(reference) != bits(std::fma(a, b, c)) || bits(reference) == bits(rounded))
        throw std::runtime_error("invalid row double-rounding witness");
    const char* opt_in = std::getenv("DS4_MX_FMA_UNGUARDED");
    const int tier = gg::mx_tier();
    const bool configurable_fma = tier == gg::kMxScalar || tier == gg::kMxSsse3;
    const bool unguarded = configurable_fma && opt_in && std::strcmp(opt_in, "1") == 0 && gg::mx_fast_fma_active();
    gg::mx_rows(weights.data(), row_bytes, width, 0, 1, activation, 1, got);
    if (bits(result) != bits(unguarded ? rounded : reference))
        throw std::runtime_error("wrong FMA mode on row double-rounding witness");
    for (int mode : {FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO}) {
        if (std::fesetround(mode) != 0) throw std::runtime_error("cannot set rounding mode");
        gg::mx_rows_reference(weights.data(), row_bytes, width, 0, 1, activation, 1, ref);
        gg::mx_rows(weights.data(), row_bytes, width, 0, 1, activation, 1, got);
        if (bits(result) != bits(reference)) throw std::runtime_error("directed rounding row did not fall back");
    }
    std::fesetround(FE_TONEAREST);
    gg::mx_rows_reference(weights.data(), row_bytes, width, 0, 1, activation, 1, ref);
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040u);
    gg::mx_rows(weights.data(), row_bytes, width, 0, 1, activation, 1, got);
    _mm_setcsr(csr);
    if (bits(result) != bits(reference)) throw std::runtime_error("FTZ/DAZ row did not fall back");
#endif
    std::printf("PASS rounding dispatch tier=%s unguarded=%d (FTZ/DAZ fallback checked on x86-64)\n",
                gg::mx_tier_name(gg::mx_tier()), unguarded);
}

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::strcmp(argv[1], "--require-avx1") == 0) {
            if (!gg::mx_tier_ok(gg::kMxAvx1)) {
                std::puts("SKIP: AVX1 tier is unavailable");
                return 77;
            }
            if (gg::mx_tier() != gg::kMxAvx1)
                throw std::runtime_error("AVX1 was supported but not selected");
            if (!d::fast_fma_environment_ok())
                throw std::runtime_error("AVX1 test requires round-to-nearest without FTZ/DAZ");
        }
        const char* fast_setting = std::getenv("DS4_MX_FAST_FMA");
        const bool expected_fast = fast_setting ? std::strcmp(fast_setting, "1") == 0
                                                : gg::mx_tier() == gg::kMxSsse3;
        if (gg::mx_fast_fma_requested() != expected_fast)
            throw std::runtime_error("wrong explicit or automatic FMA setting");
        check_rounding_dispatch();
        check_subnormal_activation();
        if (argc > 1 && std::strcmp(argv[1], "--dispatch") == 0) return 0;
        const int random_count = argc > 1 && std::strcmp(argv[1], "--smoke") == 0 ? 20000 : 5000000;
        std::mt19937 rng(0x5f4a9u);
        uint64_t tested = 0, naive_wrong = 0;
        auto check = [&](float a, float b, float c) {
            const float ref = std::fma(a,b,c);
            const float got = d::fast_fma_environment_ok() ? d::fma_guarded_rn(a,b,c) : std::fma(a,b,c);
            if (bits(ref) != bits(got)) {
                std::fprintf(stderr,"FMA mismatch a=%08x b=%08x c=%08x ref=%08x got=%08x\n",bits(a),bits(b),bits(c),bits(ref),bits(got));
                throw std::runtime_error("FMA bit parity");
            }
            ++tested;
        };
        const uint32_t special[] = {0,0x80000000u,1,0x80000001u,0x007fffffu,0x00800000u,0x80800000u,
            0x3f800000u,0xbf800000u,0x7f7fffffu,0xff7fffffu,0x7f800000u,0xff800000u,0x7fc12345u,0x7fa12345u};
        for (uint32_t a:special) for(uint32_t b:special) for(uint32_t c:special) check(value(a),value(b),value(c));
        for(int j=0;j<random_count;++j) check(value(rng()),value(rng()),value(rng()));
        for(int j=0;j<random_count;++j) check(float(int(rng()%98305)-49152),value(rng()),value(rng()));
        // Double rounding witnesses, including integer-dot inputs from the actual MXFP4 domain.
        for(int e=-90;e<=90;++e) for(float sign:{-1.0f,1.0f}) {
            const float a=4097.0f, b=std::ldexp(4097.0f,e-24), c=sign*std::ldexp(1.0f,e-53);
            const double p=(double)a*b, s=p+(double)c;
            naive_wrong += bits((float)s)!=bits(std::fma(a,b,c));
            check(a,b,c);check(-a,b,-c);check(a,-b,-c);
        }
        if(!naive_wrong) throw std::runtime_error("missing double-rounding witness");
        for(int mode:{FE_DOWNWARD,FE_UPWARD,FE_TOWARDZERO}) {
            std::fesetround(mode);
            if(d::fast_fma_environment_ok()) throw std::runtime_error("unsupported rounding accepted");
            for(int j=0;j<10000;++j)check(float(int(rng()%98305)-49152),value(rng()),value(rng()));
        }
        std::fesetround(FE_TONEAREST);
#if defined(__x86_64__) || defined(_M_X64)
        unsigned old=_mm_getcsr();_mm_setcsr(old|0x8040u);
        if(d::fast_fma_environment_ok())throw std::runtime_error("FTZ/DAZ accepted");
        for(int j=0;j<10000;++j)check(float(int(rng()%98305)-49152),value(rng()),value(rng()));
        _mm_setcsr(old);
#endif
        // Exercise actual selected row dispatch under each independent flag combination.
        constexpr int K=5120,R=17,N=9;const size_t rb=K/32*17,ab=gg::mx_act_bytes(K);
        std::vector<uint8_t>w(rb*R),act(ab*N);std::vector<float>x(K),ref(N*R),got(ref.size());
        for(size_t b=0;b<w.size();b+=17){w[b]=114+rng()%9;for(int j=1;j<17;++j)w[b+j]=uint8_t(rng());}
        std::vector<const void*>ap(N);std::vector<float*>rp(N),yp(N);
        for(int n=0;n<N;++n){for(float&f:x)f=float(int(rng()%65536)-32768)/32768.0f;gg::mx_quant(x.data(),K,act.data()+n*ab);ap[n]=act.data()+n*ab;rp[n]=ref.data()+n*R;yp[n]=got.data()+n*R;}
        gg::mx_rows_reference(w.data(),rb,K,0,R,ap.data(),N,rp.data());
        gg::mx_rows(w.data(),rb,K,0,R,ap.data(),N,yp.data());
        if(std::memcmp(ref.data(),got.data(),ref.size()*4))throw std::runtime_error("selected rows differ");
        std::printf("PASS %llu FMA triples bit-identical; %llu naive double-rounding errors rejected; ssse3=%d fast_requested=%d fast_active=%d tier=%s; %zu row outputs bit-identical\n",
                    (unsigned long long)tested,(unsigned long long)naive_wrong,gg::mx_ssse3_enabled(),gg::mx_fast_fma_requested(),gg::mx_fast_fma_active(),gg::mx_tier_name(gg::mx_tier()),ref.size());
        return 0;
    } catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}
}
