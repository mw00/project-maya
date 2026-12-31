// Project Maya - qwen4moe
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - build_hc_mix of src/models/qwen4exp.cpp.
//
// tests/maya-core/gpu_real/q4_real_hc_amd.cpp - the AMD body of the hyper-connection stream mixer
// (gpu/q4k_hc_amd.h) against the canonical body of the same launch (gpu/q4k_hc.h) on the device, at the real shape of
// Qwen4-35B-A3B (n_embd 2048, hc 4, n_rank 256) and at several chunk lengths, for the type the file holds for the gate
// weight (Q4_K) and the ones other quant families use (Q5_K, Q6_K, Q8_0, IQ1_S).
//
// What it holds: the same bits. The AMD body is the same arithmetic - the same decoded values, the same per-lane FMA
// chain, the same q4_sum16, the same stream sum - so every element must be equal to the last bit, and the AMD body must
// give the same bits run to run. A mismatch is a failure.
//
// Not a CTest: built by the lane's run script (hipcc against the tree, both bodies through their own entry points).
//
// usage: q4_real_hc_amd [--time N] [--embd E] [--hc H] [--rank R] [--tokens a,b,c] [--types q4k,q5k,q6k,q8_0,iq1s]

#include "gpu/q4k_hc.h"

#include "gpu/q4k_hc_amd.h"  // a HIP compilation only (Q4_HCA)

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void ck(hipError_t e, const char * what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "q4_real_hc_amd: %s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}

uint32_t g_seed = 0x9e3779b9u;
uint32_t rnd() {
    g_seed ^= g_seed << 13, g_seed ^= g_seed >> 17, g_seed ^= g_seed << 5;
    return g_seed;
}

void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) (v >> 8);
}

// a random FP16 scale of moderate size (2^-7 .. 2^-3), as the other real-file tests use
uint16_t sane_f16() {
    return (uint16_t) (((rnd() & 1u) << 15) | ((uint32_t) (7 + rnd() % 3u) << 10) | (rnd() & 0x3ffu));
}

// the block fields a type's decoder reads as FP16 scales
std::vector<int> f16_fields(uint32_t t) {
    switch (t) {
        case q4::T_Q4_K:
        case q4::T_Q5_K: return {0, 2};
        case q4::T_Q6_K: return {208};
        case q4::T_Q8_0:
        case q4::T_IQ1_S: return {0};
        default: return {};
    }
}

// n_out rows of n_in values: random codes, finite scales
std::vector<uint8_t> sane_rows(uint32_t t, int64_t n_in, int64_t n_out) {
    const uint64_t       rb = q4::row_bytes(t, n_in);
    std::vector<uint8_t> b((size_t) (rb * (uint64_t) n_out));
    int                  qk = 0, bytes = 0;
    q4d_block_of(t, qk, bytes);
    for (auto & x : b) {
        x = (uint8_t) rnd();
    }
    for (size_t k = 0; k < b.size() / (size_t) bytes; ++k) {
        uint8_t * blk = b.data() + k * (size_t) bytes;
        for (int off : f16_fields(t)) {
            put16(blk + off, sane_f16());
        }
    }
    return b;
}

double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#if defined(Q4_HCA)
template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) canon_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) amd_entry(const q4a_hc_mix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_up_mix_b<NT, TYPE>(q4_item(), lds, a);
}

// one type: the canonical body's mixed stream input, the AMD body's twice, and the device time of each
template <uint32_t TYPE>
bool one(const char * tname, int n_embd, int hc, int rank, const std::vector<int> & lens, int n_time) {
    const int64_t        rows = (int64_t) hc * n_embd;
    std::vector<uint8_t> wb   = sane_rows(TYPE, rank, rows);
    bool                 ok   = true;
    uint8_t *            dw   = nullptr;
    ck(hipMalloc(&dw, wb.size()), "malloc w");
    ck(hipMemcpy(dw, wb.data(), wb.size(), hipMemcpyHostToDevice), "copy w");
    q4_wdesc w{};
    w.data      = dw;
    w.row_bytes = q4::row_bytes(TYPE, rank);
    w.type      = TYPE;
    w.n_in      = rank;
    w.n_out     = rows;

    for (int T : lens) {
        std::vector<float> xn((size_t) T * (size_t) (hc * n_embd)), lo((size_t) T * (size_t) rank);
        for (auto & v : xn) {
            v = (float) (int32_t) (rnd() % 2001) / 1000.0f - 1.0f;
        }
        for (auto & v : lo) {
            v = (float) (int32_t) (rnd() % 2001) / 1000.0f - 1.0f;
        }
        const size_t nout = (size_t) T * (size_t) n_embd;
        float *      dxn = nullptr, *dlo = nullptr, *dout = nullptr;
        ck(hipMalloc(&dxn, xn.size() * sizeof(float)), "malloc xn");
        ck(hipMalloc(&dlo, lo.size() * sizeof(float)), "malloc lo");
        ck(hipMalloc(&dout, nout * sizeof(float)), "malloc out");
        ck(hipMemcpy(dxn, xn.data(), xn.size() * sizeof(float), hipMemcpyHostToDevice), "copy xn");
        ck(hipMemcpy(dlo, lo.data(), lo.size() * sizeof(float), hipMemcpyHostToDevice), "copy lo");

        q4a_hc_mix a{};
        a.w_up   = w;
        a.xn     = dxn;
        a.ldx    = hc * n_embd;
        a.lo     = dlo;
        a.ldl    = rank;
        a.mixed  = dout;
        a.ldm    = n_embd;
        a.T      = T;
        a.hc     = hc;
        a.n_embd = n_embd;

        const dim3 gc((unsigned) ((n_embd + 15) / 16), (unsigned) T, 1u);
        const dim3 ga((unsigned) ((n_embd + 15) / 16), (unsigned) ((T + Q4_HCA_T - 1) / Q4_HCA_T), 1u);

        std::vector<float> yc(nout), y1(nout), y2(nout);
        canon_entry<256, TYPE><<<gc, 256>>>(a);
        ck(hipDeviceSynchronize(), "sync");
        ck(hipMemcpy(yc.data(), dout, nout * sizeof(float), hipMemcpyDeviceToHost), "copy yc");
        amd_entry<256, TYPE><<<ga, 256>>>(a);
        ck(hipDeviceSynchronize(), "sync");
        ck(hipMemcpy(y1.data(), dout, nout * sizeof(float), hipMemcpyDeviceToHost), "copy y1");
        amd_entry<256, TYPE><<<ga, 256>>>(a);
        ck(hipDeviceSynchronize(), "sync");
        ck(hipMemcpy(y2.data(), dout, nout * sizeof(float), hipMemcpyDeviceToHost), "copy y2");

        const bool same = std::memcmp(yc.data(), y1.data(), nout * sizeof(float)) == 0;
        const bool rep  = std::memcmp(y1.data(), y2.data(), nout * sizeof(float)) == 0;
        ok              = ok && same && rep;
        std::printf("%-8s T %4d  n_embd %4d hc %d rank %3d   amd vs canonical %s, amd run to run %s\n", tname, T,
                    n_embd, hc, rank, same ? "identical" : "DIFFERENT", rep ? "identical" : "DIFFERENT");
        if (n_time > 0) {
            double t0 = now_s();
            canon_entry<256, TYPE><<<gc, 256>>>(a);
            ck(hipDeviceSynchronize(), "sync");
            double t1 = now_s();
            amd_entry<256, TYPE><<<ga, 256>>>(a);
            ck(hipDeviceSynchronize(), "sync");
            double t2 = now_s();
            for (int i = 0; i < n_time; ++i) {
                canon_entry<256, TYPE><<<gc, 256>>>(a);
            }
            ck(hipDeviceSynchronize(), "sync");
            double t3 = now_s();
            for (int i = 0; i < n_time; ++i) {
                amd_entry<256, TYPE><<<ga, 256>>>(a);
            }
            ck(hipDeviceSynchronize(), "sync");
            double t4 = now_s();
            const double bytes = (double) wb.size();  // (the one gate matrix a launch reads)
            std::printf("  canon %8.2f ms  amd %8.2f ms  (%.1f vs %.1f GB/s; %.3f ms first launch each)\n",
                        1e3 * (t3 - t2) / n_time, 1e3 * (t4 - t3) / n_time,
                        bytes * (double) n_time / (t3 - t2) / 1e9, bytes * (double) n_time / (t4 - t3) / 1e9,
                        1e3 * (t1 - t0), 1e3 * (t2 - t1));
        }
        ck(hipFree(dxn), "free");
        ck(hipFree(dlo), "free");
        ck(hipFree(dout), "free");
        std::fflush(stdout);
    }
    ck(hipFree(dw), "free");
    return ok;
}
#endif

std::vector<int> parse_ints(const std::string & s) {
    std::vector<int> out;
    size_t           i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) {
            j = s.size();
        }
        out.push_back(std::atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    int                n_embd = 2048, hc = 4, rank = 256, n_time = 0;
    std::vector<int>   lens   = {16, 17, 64, 512};
    std::string        types  = "q4k,q5k,q6k,q8_0,iq1s";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--time" && i + 1 < argc) {
            n_time = std::atoi(argv[++i]);
        } else if (a == "--embd" && i + 1 < argc) {
            n_embd = std::atoi(argv[++i]);
        } else if (a == "--hc" && i + 1 < argc) {
            hc = std::atoi(argv[++i]);
        } else if (a == "--rank" && i + 1 < argc) {
            rank = std::atoi(argv[++i]);
        } else if (a == "--tokens" && i + 1 < argc) {
            lens = parse_ints(argv[++i]);
        } else if (a == "--types" && i + 1 < argc) {
            types = argv[++i];
        }
    }
#if !defined(Q4_HCA)
    std::printf("q4_real_hc_amd: this is not a HIP compilation - nothing to test\n");
    return 0;
#else
    if (rank != Q4_HCA_K) {
        std::fprintf(stderr, "q4_real_hc_amd: --rank must be %d (the body's one-segment-per-lane rank)\n", Q4_HCA_K);
        return 2;
    }
    int fails = 0, n = 0;
    std::printf("q4_real_hc_amd: %d x %d gate rows of %d values, chunks:", hc, n_embd, rank);
    for (int T : lens) {
        std::printf(" %d", T);
    }
    std::printf("\n");
    for (size_t i = 0; i < types.size();) {  // (the comma list)
        const size_t      j     = types.find(',', i);
        const std::string one_t = types.substr(i, j == std::string::npos ? std::string::npos : j - i);
        ++n;
        bool ok = true;
        if (one_t == "q4k") {
            ok = one<q4::T_Q4_K>("q4_K", n_embd, hc, rank, lens, n_time);
        } else if (one_t == "q5k") {
            ok = one<q4::T_Q5_K>("q5_K", n_embd, hc, rank, lens, n_time);
        } else if (one_t == "q6k") {
            ok = one<q4::T_Q6_K>("q6_K", n_embd, hc, rank, lens, n_time);
        } else if (one_t == "q8_0") {
            ok = one<q4::T_Q8_0>("q8_0", n_embd, hc, rank, lens, n_time);
        } else if (one_t == "iq1s") {
            ok = one<q4::T_IQ1_S>("iq1_s", n_embd, hc, rank, lens, n_time);
        } else {
            std::fprintf(stderr, "q4_real_hc_amd: unknown type %s\n", one_t.c_str());
            return 2;
        }
        if (!ok) {
            ++fails;
        }
        if (j == std::string::npos) {
            break;
        }
        i = j + 1;
    }
    std::printf("q4_real_hc_amd: %d types, %d failed (bit identity against the canonical body, and run to run)\n", n,
                fails);
    return fails == 0 ? 0 : 1;
#endif
}
