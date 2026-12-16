// src/kernels/cpu/expert_layout.cpp - plan v0.3 P6: the per-layer expert table.  See the header.
#include "maya/kernels/cpu/expert_layout.hpp"

#include "maya/platform/cpu_relax.hpp"

#include <cstdio>
#include <cstdlib>
#if defined(MAYA_X86) && defined(_MSC_VER)
// (MAYA_X86, not _MSC_VER: clang-cl on Windows on ARM defines _MSC_VER too, and its <immintrin.h> stops with
// "This header is only meant to be used on x86 and x64 architecture" - the probe below is the scalar one there)
#include <intrin.h>
#include <immintrin.h>
#elif defined(MAYA_X86)
#include <cpuid.h>
#endif
#include <fstream>
#include <sstream>

namespace maya::kernels::cpu {
namespace {
ExpertLayout g_layout;
}

const ExpertLayout& expert_layout() { return g_layout; }

#if !defined(MAYA_X86)
bool cpu_avx512_ok() { return false; }
bool cpu_avx512bw_ok() { return false; }
bool cpu_avx2_ok() { return false; }
bool cpu_avx1_ok() { return false; }
#else
bool cpu_avx512_ok() {
    static const bool ok = [] {
        if (const char* f = std::getenv("MAYA_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u)) return false;             // OSXSAVE
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1], ecx = r[2];
        return ((ebx >> 16) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u) && ((ecx >> 11) & 1u) && ((ecx >> 1) & 1u);
    }();
    return ok;
}

bool cpu_avx512bw_ok() {
    static const bool ok = [] {
        if (const char* f = std::getenv("MAYA_FORCE_AVX2"); f != nullptr && f[0] == '1') return false;
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        if (!((ecx1 >> 27) & 1u) || !((ecx1 >> 12) & 1u) || !((ecx1 >> 29) & 1u)) return false;   // OSXSAVE, FMA, F16C
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0xE6) != 0xE6) return false;          // the OS saves the AVX-512 state
        cpuid(7, 0);
        const unsigned ebx = r[1];
        return ((ebx >> 16) & 1u) && ((ebx >> 17) & 1u) && ((ebx >> 30) & 1u) && ((ebx >> 31) & 1u);   // F DQ BW VL
    }();
    return ok;
}

// AVX2 + FMA with the OS saving the YMM state (cpuid as cpu_avx512_ok does, so MSVC builds too): the AVX2 kernels'
// gate - a CPU without it (Sandy/Ivy Bridge) takes ggml-cpu's own kernels
bool cpu_avx2_ok() {
    static const bool ok = [] {
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7) return false;
        cpuid(1, 0);
        const unsigned ecx1 = r[2];
        if (!((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u) || !((ecx1 >> 12) & 1u)) return false;   // OSXSAVE, AVX, FMA
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0x6) != 0x6) return false;             // the OS saves the XMM and YMM state
        cpuid(7, 0);
        return ((r[1] >> 5) & 1u) != 0;                    // AVX2
    }();
    return ok;
}

// AVX without AVX2 (the 128-bit expert rows' gate, iq_avx1.cpp): AVX, SSE4.1, SSSE3 and OSXSAVE in CPUID leaf 1, the
// OS saving the XMM and YMM state, and no cpu_avx2_ok() - ggml-cpu, built for such a CPU, runs its __AVX__ dots
static bool cpu_avx1_probe() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 0, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
    if (r[0] < 1) return false;
    __cpuidex(x, 1, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
    if (r[0] < 1) return false;
    __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
#endif
    const unsigned ecx1 = r[2];
    if (!((ecx1 >> 9) & 1u) || !((ecx1 >> 19) & 1u) || !((ecx1 >> 27) & 1u) || !((ecx1 >> 28) & 1u))
        return false;   // SSSE3, SSE4.1, OSXSAVE, AVX
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    return (xcr0 & 0x6) == 0x6;   // the OS saves the XMM and YMM state
}

bool cpu_avx1_ok() {
    static const bool ok = !cpu_avx2_ok() && cpu_avx1_probe();
    return ok;
}

#endif  // MAYA_X86

// A CPU without AVX2 (and without AVX-512) has no kernel for these: say so instead of an illegal instruction.
// Run with the CPU expert lane off (MAYA_GLM_CPU_LANE=0) so the GPUs compute every expert.
[[noreturn]] static void no_simd_kernel(const char* what) {
    std::fprintf(stderr, "maya: %s needs AVX2 or AVX-512 and this CPU has neither; run with MAYA_GLM_CPU_LANE=0\n", what);
    std::abort();
}

void q2_rows_any(const uint8_t* w, size_t row_bytes, int nblocks, const ActQ* const* a, int nt, float* const* out,
                 int r0, int r1) {
    if (!q2_own_kernels()) no_simd_kernel("Q2_0 expert rows");
    if (cpu_avx512_ok()) q2_0_gguf_rows_multi(w, row_bytes, nblocks, a, nt, out, r0, r1);
    else if (!cpu_avx2_ok()) no_simd_kernel("Q2_0 expert rows");
    else q2_0_gguf_rows_multi_avx2(w, row_bytes, nblocks, a, nt, out, r0, r1);
}

void act_quant_any(const float* x, int n, ActQ& a) {
    if (!q2_own_kernels()) no_simd_kernel("the Q8_1 activation quantizer");
    if (cpu_avx512_ok()) act_quant_q8_1(x, n, a);
    else if (!cpu_avx2_ok()) no_simd_kernel("the Q8_1 activation quantizer");
    else act_quant_q8_1_avx2(x, n, a);
}

#if !defined(MAYA_NATIVE_EXPERTS)
// Without ggml-cpu no native pack loads (expert_layout_load refuses), so these are never reached.
bool native_experts_available() noexcept { return false; }
bool native_fmt(int, int, int64_t, int64_t, NativeFmt&, std::string& err) { err = "built without native experts"; return false; }
bool native_fmt_mixed(int, int, int, int64_t, int64_t, NativeFmt&, std::string& err) {
    err = "built without native experts";
    return false;
}
void native_quant_act(const NativeFmt&, const float*, void*) { std::abort(); }
void native_quant_h(const NativeFmt&, const float*, void*) { std::abort(); }
void native_gu_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) { std::abort(); }
void native_down_rows(const NativeFmt&, const uint8_t*, const void* const*, int, float* const*, int, int) { std::abort(); }
#endif

bool expert_layout_load(const std::string& pack_dir, int64_t n_layers, int64_t n_expert, std::string& err) {
    ExpertLayout L;
    L.n_layers = n_layers;
    L.n_expert = n_expert;
    std::ifstream in(pack_dir + "/native_experts.txt");
    if (!in) {
        L.total = (uint64_t) n_layers * (uint64_t) n_expert * (uint64_t) BLOB;
        g_layout = L;
        return true;
    }
#if !defined(MAYA_NATIVE_EXPERTS)
    err = "this pack has native (IQ) experts but the engine was built without MAYA_NATIVE_EXPERTS";
    return false;
#else
    L.native = true;
    L.fmt.resize((size_t) n_layers);
    L.offset.assign((size_t) n_layers, ~0ull);
    L.bytes.assign((size_t) n_layers, 0);
    L.max_blob = 0;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') {
            if (!line.empty() && line[0] == '#') {
                // v3 packs record their expert count in the header; a pruned model (the Qwen Coder) ships
                // fewer experts than the canonical geometry the caller passes, which is a compile-time
                // default, so the header wins.
                const size_t at = line.find("(n_expert ");
                if (at != std::string::npos) L.n_expert = std::atoll(line.c_str() + at + 10);
            }
            continue;
        }
        std::istringstream ss(line);
        long long l = -1, gt = -1, ut = -1, dt = -1;
        unsigned long long off = 0, blob = 0, go = 0, uo = 0, dox = 0;
        // the type column: one gate/up type, or "gate:up" on a mixed layer (unsloth's Qwen3.8 UD-IQ1_S blk.18)
        std::string gu;
        bool gu_ok = false;
        if (ss >> l >> gu) {
            char* end = nullptr;
            gt = std::strtoll(gu.c_str(), &end, 10);
            ut = gt;
            if (end != gu.c_str() && *end == ':') {
                const char* u0 = end + 1;
                ut = std::strtoll(u0, &end, 10);
                gu_ok = end != u0 && *end == 0;
            } else {
                gu_ok = end != gu.c_str() && *end == 0;
            }
        }
        if (!gu_ok || !(ss >> dt >> off >> blob) || l < 0 || l >= n_layers) {
            err = "native_experts.txt: a malformed line: " + line;
            return false;
        }
        NativeFmt f;
        if (!native_fmt_mixed((int) gt, (int) ut, (int) dt, H, FF, f, err)) return false;
        if (f.bytes != blob) {
            err = "native_experts.txt: layer " + std::to_string(l) + " blob is " + std::to_string(blob) +
                  " B but its formats make " + std::to_string(f.bytes);
            return false;
        }
        if (ss >> go >> uo >> dox) {   // v2 lines: the GGUF offsets
            if (L.gguf_off.empty()) L.gguf_off.assign((size_t) (3 * n_layers), 0);
            L.gguf_off[(size_t) (3 * l)] = go;
            L.gguf_off[(size_t) (3 * l + 1)] = uo;
            L.gguf_off[(size_t) (3 * l + 2)] = dox;
            std::string file, file_u, file_d; // v3/v4: 1 shard for layer or 3 shards (gate, up, down)
            if (ss >> file) {
                if (L.gguf_file.empty()) L.gguf_file.assign((size_t) (3 * n_layers), std::string());
                L.gguf_file[(size_t) (3 * l)] = file;
                L.gguf_file[(size_t) (3 * l + 1)] = (ss >> file_u) ? file_u : file;
                L.gguf_file[(size_t) (3 * l + 2)] = (ss >> file_d) ? file_d : file;
            }
        }
        L.fmt[(size_t) l] = f;
        L.offset[(size_t) l] = off;
        L.bytes[(size_t) l] = blob;
        if (blob > L.max_blob) L.max_blob = blob;
    }
    uint64_t at = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (L.offset[(size_t) l] != at) {
            err = "native_experts.txt: layer " + std::to_string(l) + " is missing or not contiguous";
            return false;
        }
        at += L.bytes[(size_t) l] * (uint64_t) L.n_expert;
    }
    L.total = at;
    g_layout = L;
    return true;
#endif
}

}  // namespace maya::kernels::cpu
