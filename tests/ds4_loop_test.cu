// tests/ds4_loop_test.cu - the looped adapter's kernels against a double-precision reference and their identities.
#include "../src/ds4/ds4_kernels.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace maya::ds4;

namespace {

#define CK(x)                                                                                                        \
    do {                                                                                                             \
        const cudaError_t e_ = (x);                                                                                  \
        if (e_ != cudaSuccess) {                                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                \
            std::exit(2);                                                                                            \
        }                                                                                                            \
    } while (0)

int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++fails;
    }
}

std::vector<float> rnd(size_t n, float sd, std::mt19937& g) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<float> v(n);
    for (float& x : v) x = d(g);
    return v;
}
float* up(const std::vector<float>& v) {
    float* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, v.size()) * 4));
    CK(cudaMemcpy(p, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
float* scratch(size_t n) {
    float* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(1, n) * 4));
    return p;
}
std::vector<float> down(const float* p, size_t n) {
    std::vector<float> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return v;
}
// the largest |got - want| over the largest |want|
double rel_err(const std::vector<float>& got, const std::vector<double>& want) {
    double e = 0, m = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        e = std::max(e, std::fabs((double) got[i] - want[i]));
        m = std::max(m, std::fabs(want[i]));
    }
    return m > 0 ? e / m : e;
}

// one site: groups of (in -> out) on T rows, x rows ldx apart (group g at g x_gs), y rows ldy apart (g at g y_gs)
void check_lora(const char* name, int in, int out, int groups, long long ldx, long long x_gs, long long ldy,
                long long y_gs, std::mt19937& g) {
    const int T = kWin, R = kLoraRank;
    const float scale = 2.0f;
    const auto x = rnd((size_t) T * ldx, 1.0f, g), y0 = rnd((size_t) T * ldy, 1.0f, g);
    const auto A = rnd((size_t) groups * in * R, 0.05f, g), B = rnd((size_t) groups * R * out, 0.05f, g);
    std::vector<double> want(y0.begin(), y0.end()), u(R);
    for (int t = 0; t < T; ++t)
        for (int gi = 0; gi < groups; ++gi) {
            for (int r = 0; r < R; ++r) {
                double a = 0;
                for (int i = 0; i < in; ++i)
                    a += (double) x[(size_t) t * ldx + gi * x_gs + i] * A[((size_t) gi * in + i) * R + r];
                u[(size_t) r] = a;
            }
            for (int o = 0; o < out; ++o) {
                double z = 0;
                for (int r = 0; r < R; ++r) z += u[(size_t) r] * B[((size_t) gi * R + r) * out + o];
                want[(size_t) t * ldy + gi * y_gs + o] += scale * z;
            }
        }
    LoraSite w;
    w.a = up(A);
    w.b = up(B);
    w.in = in, w.out = out, w.groups = groups;
    float *dx = up(x), *dy = up(y0), *part = scratch(lora_part_floats(T, in, groups));
    lora_add(w, scale, dx, ldx, x_gs, dy, ldy, y_gs, T, part, 0);
    const auto got = down(dy, y0.size());
    const double e = rel_err(got, want);
    std::printf("lora %-6s %5d -> %5d x %d: rel err %.2e\n", name, in, out, groups, e);
    expect(e < 1e-5, name);
    // token 5 alone: its row's bytes as among the 16
    float* dy1 = up(std::vector<float>(y0.begin() + 5 * ldy, y0.begin() + 6 * ldy));
    lora_add(w, scale, dx + 5 * ldx, ldx, x_gs, dy1, ldy, y_gs, 1, part, 0);
    const auto one = down(dy1, (size_t) ldy);
    expect(std::memcmp(one.data(), got.data() + 5 * ldy, (size_t) ldy * 4) == 0, "lora: a row alone");
    // B zero: y as it was
    CK(cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset((void*) w.b, 0, B.size() * 4));
    lora_add(w, scale, dx, ldx, x_gs, dy, ldy, y_gs, T, part, 0);
    const auto same = down(dy, y0.size());
    expect(std::memcmp(same.data(), y0.data(), y0.size() * 4) == 0, "lora: zero B");
    for (const void* p : {(const void*) w.a, (const void*) w.b, (const void*) dx, (const void*) dy, (const void*) dy1,
                          (const void*) part})
        CK(cudaFree((void*) p));
}

double rms(const double* v, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += v[i] * v[i];
    return std::sqrt(s / n + 1e-6);
}

void check_entry(std::mt19937& g) {
    const int T = kWin, H = 4, D = 5120, R = 128, rows = T * H;
    const auto a = rnd((size_t) rows * D, 1.0f, g), st = rnd((size_t) rows * D, 3.0f, g);
    const auto gs = rnd((size_t) H * D, 0.5f, g), gm = rnd((size_t) H * D, 0.5f, g);
    const auto ea = rnd((size_t) 2 * D * R, 0.02f, g), eb = rnd((size_t) R * D, 0.02f, g);
    std::vector<double> want((size_t) rows * D), ns(D), na(D), u(R);
    for (int row = 0; row < rows; ++row) {
        const float* ar = a.data() + (size_t) row * D;
        const float* sr = st.data() + (size_t) row * D;
        std::vector<double> ad(ar, ar + D), sd(sr, sr + D);
        const double ra = rms(ad.data(), D), rs = rms(sd.data(), D);
        for (int i = 0; i < D; ++i) ns[(size_t) i] = sd[(size_t) i] / rs, na[(size_t) i] = ad[(size_t) i] / ra;
        const double rn = rms(ns.data(), D);
        for (int r = 0; r < R; ++r) {
            double z = 0;
            for (int i = 0; i < D; ++i) z += ns[(size_t) i] * ea[(size_t) i * R + r];
            for (int i = 0; i < D; ++i) z += na[(size_t) i] * ea[(size_t) (D + i) * R + r];
            u[(size_t) r] = z;
        }
        const int j = row % H;
        for (int d = 0; d < D; ++d) {
            double delta = 0;
            for (int r = 0; r < R; ++r) delta += u[(size_t) r] * eb[(size_t) r * D + d];
            const double sh = ns[(size_t) d] * (ra / rn);
            want[(size_t) row * D + d] = ad[(size_t) d] + std::tanh((double) gs[(size_t) j * D + d]) * (sh - ad[(size_t) d]) +
                                         gm[(size_t) j * D + d] * delta;
        }
    }
    float *da = up(a), *dst = up(st), *dgs = up(gs), *dgm = up(gm), *dea = up(ea), *deb = up(eb);
    float *out = scratch(a.size()), *part = scratch(entry_part_floats(rows, D, R));
    loop_entry(da, dst, rows, H, D, dgs, dgm, dea, deb, R, out, part, 0);
    const auto got = down(out, a.size());
    const double e = rel_err(got, want);
    std::printf("entry  %d rows of %d, rank %d: rel err %.2e\n", rows, D, R, e);
    expect(e < 1e-5, "entry");
    // token 3's four rows alone
    float* out1 = scratch((size_t) H * D);
    loop_entry(da + (size_t) 3 * H * D, dst + (size_t) 3 * H * D, H, H, D, dgs, dgm, dea, deb, R, out1, part, 0);
    const auto one = down(out1, (size_t) H * D);
    expect(std::memcmp(one.data(), got.data() + (size_t) 3 * H * D, (size_t) H * D * 4) == 0, "entry: a token alone");
    // in place: out is the state
    loop_entry(da, dst, rows, H, D, dgs, dgm, dea, deb, R, dst, part, 0);
    const auto inpl = down(dst, a.size());
    expect(std::memcmp(inpl.data(), got.data(), got.size() * 4) == 0, "entry: in place");
    // zero gates: the anchor
    CK(cudaMemset(dgs, 0, gs.size() * 4));
    CK(cudaMemset(dgm, 0, gm.size() * 4));
    CK(cudaMemcpy(dst, st.data(), st.size() * 4, cudaMemcpyHostToDevice));
    loop_entry(da, dst, rows, H, D, dgs, dgm, dea, deb, R, out, part, 0);
    const auto anc = down(out, a.size());
    expect(std::memcmp(anc.data(), a.data(), a.size() * 4) == 0, "entry: zero gates");
    for (float* p : {da, dst, dgs, dgm, dea, deb, out, part, out1}) CK(cudaFree(p));
}

void check_cd(std::mt19937& g) {
    const int rows = kWin * 4, D = 5120;
    const float omega = 0.3f;
    const auto m = rnd((size_t) rows * D, 2.0f, g), r = rnd((size_t) rows * D, 2.0f, g);
    std::vector<double> want((size_t) rows * D), h(D);
    for (int row = 0; row < rows; ++row) {
        std::vector<double> md(m.begin() + (size_t) row * D, m.begin() + (size_t) (row + 1) * D);
        for (int i = 0; i < D; ++i) h[(size_t) i] = md[(size_t) i] + omega * (md[(size_t) i] - r[(size_t) row * D + i]);
        const double k = rms(md.data(), D) / rms(h.data(), D);
        for (int i = 0; i < D; ++i) want[(size_t) row * D + i] = h[(size_t) i] * k;
    }
    float *dm = up(m), *dr = up(r), *out = scratch(m.size());
    loop_cd(dm, dr, omega, rows, D, out, 0);
    const auto got = down(out, m.size());
    const double e = rel_err(got, want);
    std::printf("loopcd %d rows of %d, omega %.1f: rel err %.2e\n", rows, D, omega, e);
    expect(e < 1e-5, "loopcd");
    loop_cd(dm, dr, omega, rows, D, dm, 0);
    const auto inpl = down(dm, m.size());
    expect(std::memcmp(inpl.data(), got.data(), got.size() * 4) == 0, "loopcd: in place");
    CK(cudaMemcpy(dm, m.data(), m.size() * 4, cudaMemcpyHostToDevice));
    loop_cd(dm, dr, 0.0f, rows, D, out, 0);
    const auto zero = down(out, m.size());
    expect(std::memcmp(zero.data(), m.data(), m.size() * 4) == 0, "loopcd: omega 0");
    for (float* p : {dm, dr, out}) CK(cudaFree(p));
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("ds4_loop_test: no GPU - skipped\n");
        return 77;
    }
    std::mt19937 g(7);
    // the sites at their shapes: wq_b (the widest out), wo_a's 8 groups of heads, the shared expert's down
    check_lora("wq_b", 1280, 32768, 1, 1280, 0, 32768, 0, g);
    check_lora("wo_a", 4096, 1024, 8, 32768, 4096, 8192, 1024, g);
    check_lora("s2", 2304, 5120, 1, 2304, 0, 5120, 0, g);
    check_entry(g);
    check_cd(g);
    std::printf(fails == 0 ? "ds4_loop_test: OK\n" : "ds4_loop_test: %d FAILED\n", fails);
    return fails == 0 ? 0 : 1;
}
