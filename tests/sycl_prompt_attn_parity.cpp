// tests/sycl_prompt_attn_parity.cpp - src/platform/sycl_glm_prompt_attn_xmx.cpp against an exact reference on the host,
// and its rate.
//
// The reference is the engine kernel's arithmetic in double on the host: a cell's score is the dot of the head's query
// with its row, the weights the softmax over the token's cells, the context their sum of the rows; a negative cell or
// one past the token's count is none.  Checked, per shape (a row as halves, and as an INT8 record):
//   - a token without a cell, and one whose cells are all none: zeros, bit for bit;
//   - a token with one cell: that cell's row, bit for bit;
//   - the cells past a token's count change nothing: their rows replaced, the same bits;
//   - every token and head: the context's relative error against the reference, and the worst head.
// Then the kernel's rate on a prompt's shape (2048 tokens, 2048 cells a token, 128 heads), a call timed by the clock.
// It needs a GPU and no model.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#include "maya/sycl_compat/glm/maya_glm_sycl.h"

namespace {

constexpr int kKV = 512, kHead = 128, kSelMax = 2048, kCells = 6000, kBait = 64, kRec = kKV + kKV / 16;

struct Problem {
    int T = 0;
    float scale = 0.088f;
    std::vector<float> q;      // [T][kHead][kKV]
    std::vector<uint16_t> lat; // a row as halves: [kCells][kKV]
    std::vector<uint8_t> lat8; // a row as an INT8 record: [kCells][kRec]
    std::vector<float> rows;   // the shape's rows as floats, for the reference: [kCells][kKV]
    std::vector<int> cells;    // [T][kSelMax]: the last kBait rows lie past every token's count
    std::vector<int> nsel;     // [T]
};

float half_of(uint16_t bits) { return sycl::bit_cast<sycl::half, uint16_t>(bits); }
uint16_t bits_of(float x) { return sycl::bit_cast<uint16_t, sycl::half>(sycl::half(x)); }

// With edges, the first tokens are the corner cases (no cell; one cell that is none; 33 that are all none; one cell;
// counts around the step of 32 and its powers); the others have random counts, a twentieth of their cells none.
Problem make(bool q8, int T, bool edges) {
    Problem p;
    p.T = T;
    std::mt19937 rng(q8 ? 7u : 11u);
    std::normal_distribution<float> nrm(0.0f, 1.0f);
    p.q.resize((size_t)T * kHead * kKV);
    for (float& x : p.q) x = nrm(rng);
    p.lat.resize((size_t)kCells * kKV);
    p.lat8.assign((size_t)kCells * kRec, 0);
    p.rows.resize((size_t)kCells * kKV);
    for (int c = 0; c < kCells; ++c) {
        uint16_t* lat = p.lat.data() + (size_t)c * kKV;
        uint8_t* rec = p.lat8.data() + (size_t)c * kRec;
        float* row = p.rows.data() + (size_t)c * kKV;
        for (int b = 0; b < kKV / 32; ++b) {
            // a block's scale, rounded as the record keeps it
            const float d = half_of(bits_of(0.004f + 0.02f * (float)(rng() % 1000) / 1000.0f));
            uint16_t* d16 = (uint16_t*)(rec + kKV) + b;
            *d16 = bits_of(d);
            for (int j = 0; j < 32; ++j) {
                const int code = (int)(rng() % 256);
                rec[32 * b + j] = (uint8_t)code;
                if (q8) row[32 * b + j] = half_of(bits_of((float)(int8_t)code * d));
            }
        }
        for (int j = 0; j < kKV; ++j) {
            lat[j] = bits_of(nrm(rng));
            if (!q8) row[j] = half_of(lat[j]);
        }
    }
    p.cells.assign((size_t)T * kSelMax, -1);
    p.nsel.resize(T);
    static const int corner[] = {0, 1, 33, 1, 31, 32, 33, 63, 64, 65, 511, 512, 513, kSelMax - 1, kSelMax, 100};
    const int kCorners = (int)(sizeof corner / sizeof corner[0]);
    for (int t = 0; t < T; ++t) {
        int* cs = p.cells.data() + (size_t)t * kSelMax;
        const int ns = edges && t < kCorners ? corner[t] : kSelMax;
        p.nsel[t] = ns;
        for (int i = 0; i < kSelMax; ++i) {
            const bool none = (edges && (t == 1 || t == 2)) ? true : rng() % 20 == 0;
            cs[i] = i < ns ? (none ? -1 : (int)(rng() % (kCells - kBait))) : kCells - kBait + (int)(rng() % kBait);
        }
        if (edges && t == 3) cs[0] = kCells - kBait - 1;
    }
    return p;
}

// The engine kernel's arithmetic in double, for the tokens [t0, t1).
void reference(const Problem& p, int t0, int t1, float* ctx) {
    std::vector<double> w, l(kKV);
    std::vector<int> valid;
    for (int t = t0; t < t1; ++t) {
        const int ns = p.nsel[t], *cs = p.cells.data() + (size_t)t * kSelMax;
        valid.clear();
        for (int i = 0; i < ns; ++i)
            if (cs[i] >= 0) valid.push_back(cs[i]);
        w.resize(valid.size());
        for (int h = 0; h < kHead; ++h) {
            const float* q = p.q.data() + ((size_t)t * kHead + h) * kKV;
            float* o = ctx + ((size_t)t * kHead + h) * kKV;
            double m = -INFINITY;
            for (size_t i = 0; i < valid.size(); ++i) {
                const float* r = p.rows.data() + (size_t)valid[i] * kKV;
                double s = 0.0;
                for (int j = 0; j < kKV; ++j) s += (double)q[j] * r[j];
                w[i] = s * p.scale;
                m = std::max(m, w[i]);
            }
            std::fill(l.begin(), l.end(), 0.0);
            if (valid.empty()) {
                std::fill(o, o + kKV, 0.0f);
                continue;
            }
            double sum = 0.0;
            for (size_t i = 0; i < valid.size(); ++i) {
                w[i] = std::exp(w[i] - m);
                sum += w[i];
                const float* r = p.rows.data() + (size_t)valid[i] * kKV;
                for (int j = 0; j < kKV; ++j) l[j] += w[i] * r[j];
            }
            for (int j = 0; j < kKV; ++j) o[j] = (float)(l[j] / sum);
        }
    }
}

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

// One shape: the kernel twice (the second with the rows past every count replaced), the reference, the checks.
void check(sycl::queue& q, bool q8) {
    const Problem a = make(q8, 40, true);
    Problem b = a;
    for (int c = kCells - kBait; c < kCells; ++c) {
        if (q8) {
            for (int j = 0; j < kKV; ++j) b.lat8[(size_t)c * kRec + j] = (uint8_t)(255u - b.lat8[(size_t)c * kRec + j]);
            for (int s = 0; s < kKV / 32; ++s) b.lat8[(size_t)c * kRec + kKV + s] ^= 0x18;
        } else {
            for (int j = 0; j < kKV; ++j)
                b.lat[(size_t)c * kKV + j] = bits_of(3.0f * half_of(b.lat[(size_t)c * kKV + j]));
        }
    }
    const size_t n = (size_t)a.T * kHead * kKV, nlat = a.lat.size(), nrec = a.lat8.size();
    float* dq = sycl::malloc_device<float>(n, q);
    float* dctx[2] = {sycl::malloc_device<float>(n, q), sycl::malloc_device<float>(n, q)};
    uint16_t* dlat = sycl::malloc_device<uint16_t>(nlat, q);
    uint8_t* drec = sycl::malloc_device<uint8_t>(nrec, q);
    int* dcells = sycl::malloc_device<int>(a.cells.size(), q);
    int* dns = sycl::malloc_device<int>(a.nsel.size(), q);
    std::vector<float> ctx[2] = {std::vector<float>(n), std::vector<float>(n)};
    bool took = dq && dctx[0] && dctx[1] && dlat && drec && dcells && dns;
    for (int pass = 0; pass < 2 && took; ++pass) {
        const Problem& p = pass == 0 ? a : b;
        q.memcpy(dq, p.q.data(), n * sizeof(float));
        q.memcpy(dlat, p.lat.data(), nlat * 2);
        q.memcpy(drec, p.lat8.data(), nrec);
        q.memcpy(dcells, p.cells.data(), a.cells.size() * sizeof(int));
        q.memcpy(dns, p.nsel.data(), a.nsel.size() * sizeof(int));
        q.wait_and_throw();
        took = maya::sycl_compat::glm::prompt_attn_xmx(dq, q8 ? reinterpret_cast<const uint16_t*>(drec) : dlat, dcells,
                                                       dns, kSelMax, kHead, p.scale, p.T, dctx[pass], &q, q8);
        if (took) q.memcpy(ctx[pass].data(), dctx[pass], n * sizeof(float));
        q.wait_and_throw();
    }
    sycl::free(dq, q);
    sycl::free(dctx[0], q);
    sycl::free(dctx[1], q);
    sycl::free(dlat, q);
    sycl::free(drec, q);
    sycl::free(dcells, q);
    sycl::free(dns, q);
    if (!took) {
        expect(false, "the kernel is launched");
        return;
    }
    const char* shape = q8 ? "INT8 records" : "halves";
    expect(std::memcmp(ctx[0].data(), ctx[1].data(), n * sizeof(float)) == 0,
           "the rows past a token's count change nothing, bit for bit");
    for (const int t : {0, 1, 2}) {
        bool zero = true;
        for (size_t i = (size_t)t * kHead * kKV; i < (size_t)(t + 1) * kHead * kKV; ++i)
            zero = zero && ctx[0][i] == 0.0f;
        expect(zero, "a token without a cell gives zeros, bit for bit");
    }
    {
        const int cell = a.cells[(size_t)3 * kSelMax];
        bool same = cell >= 0;
        for (int h = 0; h < kHead && same; ++h)
            same = std::memcmp(ctx[0].data() + ((size_t)3 * kHead + h) * kKV, a.rows.data() + (size_t)cell * kKV,
                               kKV * sizeof(float)) == 0;
        expect(same, "a token with one cell gives that cell's row, bit for bit");
    }
    std::vector<float> ref(n);
    {
        const int kHost = 16;
        std::vector<std::thread> th;
        for (int k = 0; k < kHost; ++k)
            th.emplace_back(reference, std::cref(a), (int)((long long)a.T * k / kHost),
                            (int)((long long)a.T * (k + 1) / kHost), ref.data());
        for (std::thread& x : th) x.join();
    }
    double num = 0.0, den = 0.0, worst = 0.0;
    for (size_t r = 0; r < (size_t)a.T * kHead; ++r) {
        double rn = 0.0, rd = 0.0;
        for (int j = 0; j < kKV; ++j) {
            const double d = (double)ctx[0][r * kKV + j] - ref[r * kKV + j];
            rn += d * d;
            rd += (double)ref[r * kKV + j] * ref[r * kKV + j];
        }
        num += rn;
        den += rd;
        worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    std::printf("%s, 40 tokens: relative L2 %.3e, worst head %.3e\n", shape, rel, worst);
    expect(rel <= 2e-3 && worst <= 2e-2,
           "the context against the reference: relative L2 <= 2e-3 and worst head <= 2e-2");
}

// The kernel's rate on a prompt's shape: INT8 records, every token 2048 cells (a twentieth of them none).
void rate(sycl::queue& q) {
    const Problem p = make(true, 2048, false);
    const size_t n = (size_t)p.T * kHead * kKV, nlat = p.lat.size(), nrec = p.lat8.size();
    float* dq = sycl::malloc_device<float>(n, q);
    float* dctx = sycl::malloc_device<float>(n, q);
    uint16_t* dlat = sycl::malloc_device<uint16_t>(nlat, q);
    uint8_t* drec = sycl::malloc_device<uint8_t>(nrec, q);
    int* dcells = sycl::malloc_device<int>(p.cells.size(), q);
    int* dns = sycl::malloc_device<int>(p.nsel.size(), q);
    bool took = dq && dctx && dlat && drec && dcells && dns;
    if (took) {
        q.memcpy(dq, p.q.data(), n * sizeof(float));
        q.memcpy(dlat, p.lat.data(), nlat * 2);
        q.memcpy(drec, p.lat8.data(), nrec);
        q.memcpy(dcells, p.cells.data(), p.cells.size() * sizeof(int));
        q.memcpy(dns, p.nsel.data(), p.nsel.size() * sizeof(int));
        q.wait_and_throw();
        std::vector<double> ms;
        for (int i = 0; i < 6 && took; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            took = maya::sycl_compat::glm::prompt_attn_xmx(dq, reinterpret_cast<const uint16_t*>(drec), dcells, dns,
                                                           kSelMax, kHead, p.scale, p.T, dctx, &q, true);
            q.wait_and_throw();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        if (took) {
            long long live = 0;
            for (int t = 0; t < p.T; ++t)
                for (int i = 0; i < p.nsel[t]; ++i) live += p.cells[(size_t)t * kSelMax + i] >= 0;
            std::sort(ms.begin(), ms.end());
            const double med = ms[ms.size() / 2], ns_a_cell = med * 1e6 / (double)live;
            std::printf("rate: 2048 tokens x 2048 cells (%lld live), 128 heads, INT8: %.2f ms a call, %.1f ns a cell\n",
                        live, med, ns_a_cell);
            std::printf("      an 8K prompt's eleven sparse layers at this density: %.2f s\n",
                        ns_a_cell * 1e-9 * (double)live * (11.0 * 8662.0 / p.T));
        }
    }
    sycl::free(dq, q);
    sycl::free(dctx, q);
    sycl::free(dlat, q);
    sycl::free(drec, q);
    sycl::free(dcells, q);
    sycl::free(dns, q);
    expect(took, "the rate run: the kernel is launched");
}

}  // namespace

int main() {
    sycl::device d;
    try {
        d = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& x) {
        std::printf("no GPU for the test (%s)\n", x.what());
        return 77;
    }
    int rc = 1;
    try {
        // the queue is in order: a copy-back must wait for the kernel
        sycl::queue q{d, sycl::property_list{sycl::property::queue::in_order()}};
        std::printf("device: %s; the most a work-group's memory can be %zu KB\n", d.get_info<sycl::info::device::name>().c_str(),
                    (size_t)d.get_info<sycl::info::device::local_mem_size>() / 1024);
        check(q, false);
        check(q, true);
        if (!failures) rate(q);
        rc = failures ? 1 : 0;
        std::printf("%s\n", rc ? "prompt_attn_parity: FAILED" : "prompt_attn_parity: passed");
    } catch (const sycl::exception& x) {
        std::printf("prompt_attn_parity: FAILED: %s\n", x.what());
    }
    return rc;
}
