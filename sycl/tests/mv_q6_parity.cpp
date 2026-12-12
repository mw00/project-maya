// sycl/tests/mv_q6_parity.cpp - sycl/native/mv_q6.cpp against the twin's mv_kernel_t<14>, bit for bit, and its rate.
//
// The reference is the twin's own mv with the door closed (MAYA_SYCL_MV_Q6=0, set here before the first call).  The
// weights are random Q6_K blocks (random low nibbles and high bits, byte scales from 1 to 63, scales from 0.25 to
// 1), the activations random Q8_1 blocks, as the engine's quantiser makes them.  Checked, for one job and for three
// in a batch:
//   - every output bit for bit the twin's, at n_in 256, 512, 1024, 1536, 2048, 4096, 6144, 8192, 12288 and 16384, each at
//     n_out 1, 7, 8, 9, 100, 1000 and 4096 (a last work-group of fewer rows, a row for every lane of one), with and
//     without a bias, at alpha 1 and 0.7;
//   - that the output buffer moved: the test's buffer holds a sentinel before the kernel and must not after;
//   - the door's word: it answers false and leaves done alone for a job whose n_in is not a multiple of 256 or whose
//     type is not Q6_K (a Q8_0 job), and takes the others of the same batch; the engine's door answers false while the
//     setting is 0; with a non-zero skip flag (an int the door reads on the host, once, before any launch) the door
//     launches nothing, marks the job done and answers true.
// Then the time of both on the device for the linear-attention projections (three jobs of 8192 rows x 4096) and for
// the head (154880 rows x 4096), timed as the bench times a kernel, each after a second of its own launches and the
// two in turn five times (the medians): a card's first launches after an idle stretch run at a lower clock.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

#define GGML_COMMON_DECL_SYCL
#include "ggml-common.h"
#include "maya/kernels/glm_fast.hpp"
#include "maya/sycl_mv_q6.hpp"

namespace {

namespace gf = maya::kernels::glmf;
constexpr uint32_t kSentinel = 0x7fa5a5a5u;
int failures = 0;

struct Case {
    int n_in, n_out;
    bool bias;
    float alpha;
};

// one job's weights, activation, bias and the outputs of the two kernels
struct Input {
    std::vector<uint8_t> w, xq;
    std::vector<float> bias;
    std::vector<uint32_t> y_ref, y_new;
    gf::MvJob job{};
    int nt = 1;

    Input(const Case& c, uint32_t& seed, int nt_ = 1) : nt(nt_) {
        const auto next = [&] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            return seed;
        };
        const size_t nb = size_t(c.n_in) / 256;
        w.resize(nb * size_t(c.n_out) * sizeof(block_q6_K));
        xq.resize(size_t(nt) * nb * 8 * sizeof(block_q8_1));
        for (size_t b = 0; b < size_t(nt) * nb * 8; ++b) {
            block_q8_1* x = (block_q8_1*)(xq.data() + b * sizeof(block_q8_1));
            x->ds[0] = sycl::bit_cast<ggml_half>(uint16_t(0x3c00 + (next() & 0x7f)));   // 1 to 2
            x->ds[1] = sycl::bit_cast<ggml_half>(uint16_t(0x3800 + (next() & 0xff)));
            for (int k = 0; k < 32; ++k) x->qs[k] = int8_t(next());
        }
        for (size_t r = 0; r < size_t(c.n_out); ++r)
            for (size_t b = 0; b < nb; ++b) {
                block_q6_K* blk = (block_q6_K*)(w.data() + (r * nb + b) * sizeof(block_q6_K));
                for (int k = 0; k < 128; ++k) blk->ql[k] = uint8_t(next());
                for (int k = 0; k < 64; ++k) blk->qh[k] = uint8_t(next());
                for (int k = 0; k < 16; ++k) blk->scales[k] = int8_t(1 + (next() % 63));
                blk->d = sycl::bit_cast<ggml_half>(uint16_t(0x3400 + (next() & 0x7ff)));   // 0.25 to 1
            }
        if (c.bias) {
            bias.resize(size_t(c.n_out));
            for (float& f : bias) f = (int(next() & 0xffff) - 32768) / 4096.0f;
        }
        job.w = w.data();
        job.xq = xq.data();
        job.bias = c.bias ? bias.data() : nullptr;
        job.alpha = c.alpha;
        job.type = 14;
        job.n_in = c.n_in;
        job.n_out = c.n_out;
        job.ncol = 1;
    }
};

struct OnDevice {
    uint8_t *w = nullptr, *xq = nullptr;
    float* bias = nullptr;
    uint32_t* y[2] = {nullptr, nullptr};
    size_t ny = 0;
};

OnDevice put(sycl::queue& q, const Input& in) {
    OnDevice d;
    d.ny = size_t(in.nt) * size_t(in.job.n_out);
    d.w = (uint8_t*)sycl::malloc_device(in.w.size(), q);
    d.xq = (uint8_t*)sycl::malloc_device(in.xq.size(), q);
    for (int k = 0; k < 2; ++k) d.y[k] = (uint32_t*)sycl::malloc_device(d.ny * 4, q);
    if (in.job.bias) d.bias = (float*)sycl::malloc_device(in.bias.size() * 4, q);
    if (!d.w || !d.xq || !d.y[0] || !d.y[1] || (in.job.bias && !d.bias)) {
        sycl::free(d.w, q);
        sycl::free(d.xq, q);
        sycl::free(d.y[0], q);
        sycl::free(d.y[1], q);
        sycl::free(d.bias, q);
        return OnDevice{};
    }
    q.memcpy(d.w, in.w.data(), in.w.size());
    q.memcpy(d.xq, in.xq.data(), in.xq.size());
    if (d.bias) q.memcpy(d.bias, in.bias.data(), in.bias.size() * 4);
    q.wait_and_throw();
    return d;
}
void take(sycl::queue& q, OnDevice& d) {
    sycl::free(d.w, q);
    sycl::free(d.xq, q);
    sycl::free(d.y[0], q);
    sycl::free(d.y[1], q);
    sycl::free(d.bias, q);
    d = OnDevice{};
}

int fail(const char* what, const Case& c, const char* how) {
    ++failures;
    std::printf("mv_q6_parity: %d x %d, bias %d, alpha %.2f: %s %s\n", c.n_in, c.n_out, int(c.bias), c.alpha, what, how);
    return 1;
}

// The batch's jobs on the device: the twin's mv into y[0] with the door closed, the port's kernel into y[1], compared
// bit for bit.  Answer false when something failed.
bool check(sycl::queue& q, const Case* cases, int n, uint32_t seed, int nt = 1) {
    bool ok = true;
    std::vector<Input> ins;
    std::vector<gf::MvJob> jobs(n);
    for (int i = 0; i < n; ++i) {
        ins.emplace_back(cases[i], seed, nt);
        jobs[i] = ins.back().job;
    }
    const int count = n;
    std::vector<OnDevice> dev(n);
    for (int i = 0; i < count; ++i) dev[i] = put(q, ins[i]);
    for (int i = 0; i < count && ok; ++i) ok = dev[i].w != nullptr;
    if (!ok) {
        std::printf("mv_q6_parity: FAILED: no room on the device for the batch\n");
        ++failures;
        return false;
    }
    for (int i = 0; i < count; ++i) {
        jobs[i].w = dev[i].w;
        jobs[i].xq = dev[i].xq;
        jobs[i].bias = dev[i].bias;
        jobs[i].y = (float*)dev[i].y[0];
        q.fill(dev[i].y[1], kSentinel, dev[i].ny);
    }
    if (nt == 1) gf::mv(jobs.data(), count, &q);
    else gf::mv_nt(jobs.data(), count, nt, &q);
    q.wait_and_throw();
    bool done[gf::kMaxMvJobs] = {};
    for (int i = 0; i < count; ++i) jobs[i].y = (float*)dev[i].y[1];
    const bool took = nt == 1 ? maya::gpuport::mv_q6_forced(jobs.data(), count, done, nullptr, &q)
                              : maya::gpuport::mv_q6_nt_forced(jobs.data(), count, nt, done, &q);
    q.wait_and_throw();
    if (!took) {
        std::printf("mv_q6_parity: the port's kernel (nt=%d) was not launched for a batch it is written for\n", nt);
        ++failures;
        ok = false;
    }
    for (int i = 0; i < count; ++i)
        if (!done[i]) {
            std::printf("mv_q6_parity: job %d (nt=%d, %d x %d) is not marked done\n", i, nt, cases[i].n_in, cases[i].n_out);
            ++failures;
            ok = false;
        }
    for (int i = 0; i < count; ++i) {
        const size_t ny = dev[i].ny;
        std::vector<uint32_t> ref(ny), got(ny);
        q.memcpy(ref.data(), dev[i].y[0], ny * 4);
        q.memcpy(got.data(), dev[i].y[1], ny * 4);
        q.wait_and_throw();
        size_t differ = 0, sentinel = 0, nonzero = 0;
        for (size_t r = 0; r < ny; ++r) {
            differ += ref[r] != got[r];
            sentinel += got[r] == kSentinel;
            nonzero += ref[r] != 0u;
        }
        if (sentinel && nonzero)
            fail("the output buffer did not move", cases[i], "(still the sentinel)");
        if (differ) {
            fail("differs from the twin's kernel", cases[i], "");
            std::printf("   nt=%d: %zu of %zu outputs differ; the first: idx %zu, the twin's %.9g, the port's %.9g\n", nt,
                        differ, ny, size_t(std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin()),
                        ((const float*)ref.data())[std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin()],
                        ((const float*)got.data())[std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin()]);
        }
        ok = ok && !differ && !(sentinel && nonzero);
    }
    for (int i = 0; i < count; ++i) take(q, dev[i]);
    return ok;
}

// The door's word on a job it is not written for, beside jobs it takes; the engine's door with the setting at 0; a
// skip flag that makes the kernel write nothing.
bool doors(sycl::queue& q) {
    const Case good{2048, 40, true, 1.0f}, odd{384, 40, false, 1.0f};
    uint32_t seed = 7717;
    Input g(good, seed), o(odd, seed);
    OnDevice dg = put(q, g), d_o = put(q, o);
    if (!dg.w || !d_o.w) {
        std::printf("mv_q6_parity: FAILED: no room on the device for the doors' jobs\n");
        ++failures;
        return false;
    }
    gf::MvJob jobs[2] = {g.job, o.job};
    jobs[0].w = dg.w;
    jobs[0].xq = dg.xq;
    jobs[0].bias = dg.bias;
    jobs[0].y = (float*)dg.y[1];
    jobs[1].w = d_o.w;
    jobs[1].xq = d_o.xq;
    jobs[1].bias = d_o.bias;
    jobs[1].y = (float*)d_o.y[1];
    q.fill(dg.y[1], kSentinel, size_t(good.n_out));
    q.fill(d_o.y[1], kSentinel, size_t(odd.n_out));
    q.wait_and_throw();
    bool ok = true;
    bool done[2] = {};
    bool took = maya::gpuport::mv_q6_forced(jobs, 2, done, nullptr, &q);
    q.wait_and_throw();
    if (!took || !done[0] || done[1]) {
        std::printf("mv_q6_parity: the door answered %d with done = {%d, %d} for {2048, 384} inputs: {1, 0} is its word\n", int(took),
                    int(done[0]), int(done[1]));
        ++failures;
        ok = false;
    }
    std::vector<uint32_t> got(size_t(good.n_out));
    q.memcpy(got.data(), dg.y[1], got.size() * 4);
    q.wait_and_throw();
    if (std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })) {
        std::printf("mv_q6_parity: the job the door took was not written\n");
        ++failures;
        ok = false;
    }
    std::fill(done, done + 2, false);
    q.fill(dg.y[1], kSentinel, size_t(good.n_out));
    q.wait_and_throw();
    gf::MvJob q8 = jobs[0];   // the same bytes read as Q8_0: the door's word on a type it does not take
    q8.type = 8;
    took = maya::gpuport::mv_q6_forced(&q8, 1, done, nullptr, &q);
    q.wait_and_throw();
    q.memcpy(got.data(), dg.y[1], got.size() * 4);
    q.wait_and_throw();
    if (took || done[0] || !std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })) {
        std::printf("mv_q6_parity: for a Q8_0 job the door answered %d and the buffer %s\n", int(took),
                    std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; }) ? "kept the sentinel" : "moved");
        ++failures;
        ok = false;
    }
    q.fill(dg.y[1], kSentinel, size_t(good.n_out));
    q.wait_and_throw();
    took = maya::gpuport::mv_q6(jobs, 1, done, nullptr, &q);   // MAYA_SYCL_MV_Q6=0 here
    q.wait_and_throw();
    std::fill(got.begin(), got.end(), 0);
    q.memcpy(got.data(), dg.y[1], got.size() * 4);
    q.wait_and_throw();
    if (took || done[0] || !std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })) {
        std::printf("mv_q6_parity: with MAYA_SYCL_MV_Q6=0 the door answered %d, done = %d, and the buffer %s\n", int(took),
                    int(done[0]), took ? "was launched" : std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })
                                                                                                      ? "kept the sentinel"
                                                                                                      : "moved");
        ++failures;
        ok = false;
    }
    int* skip_d = sycl::malloc_device<int>(1, q);
    const int one = 1, zero = 0;
    q.memcpy(skip_d, &one, sizeof(int));
    q.fill(dg.y[1], kSentinel, size_t(good.n_out));
    q.wait_and_throw();
    done[0] = false;
    took = maya::gpuport::mv_q6_forced(jobs, 1, done, skip_d, &q);
    q.wait_and_throw();
    q.memcpy(got.data(), dg.y[1], got.size() * 4);
    q.wait_and_throw();
    if (!took || !done[0] || !std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })) {
        std::printf("mv_q6_parity: with a device skip flag of 1 the door answered %d, done = %d, and the buffer %s\n", int(took),
                    int(done[0]), std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; }) ? "kept the sentinel"
                                                                                                      : "moved");
        ++failures;
        ok = false;
    }
    q.memcpy(skip_d, &zero, sizeof(int));
    q.fill(dg.y[1], kSentinel, size_t(good.n_out));
    q.wait_and_throw();
    done[0] = false;
    took = maya::gpuport::mv_q6_forced(jobs, 1, done, skip_d, &q);
    q.wait_and_throw();
    q.memcpy(got.data(), dg.y[1], got.size() * 4);
    q.wait_and_throw();
    if (!took || !done[0] || std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; })) {
        std::printf("mv_q6_parity: with a device skip flag of 0 the door answered %d, done = %d, and the buffer %s\n", int(took),
                    int(done[0]), std::all_of(got.begin(), got.end(), [](uint32_t v) { return v == kSentinel; }) ? "kept the sentinel"
                                                                                                      : "moved");
        ++failures;
        ok = false;
    }
    sycl::free(skip_d, q);
    done[0] = false;
    if (maya::gpuport::mv_q6_nt_forced(jobs, 1, 1, done, &q) || maya::gpuport::mv_q6_nt_forced(jobs, 1, 9, done, &q) ||
        maya::gpuport::mv_q6_nt(jobs, 1, 2, done, &q) || done[0]) {
        std::printf("mv_q6_parity: mv_q6_nt door accepted an invalid nt or MAYA_SYCL_MV_Q6=0\n");
        ++failures;
        ok = false;
    }
    take(q, dg);
    take(q, d_o);
    return ok;
}

// The time between the end of the empty command before a call and the start of the one after it, as the bench times a
// kernel (mvbench): its time on the device with the launch.  The median of ten.  (A queue's last event is no timer
// here: its start and end come out 0.2 us apart for every kernel.)
double gpu_us(sycl::queue& q, const std::function<void()>& f) {
    const int reps = 11;
    f();
    f();
    q.wait_and_throw();
    std::vector<sycl::event> ev(reps);
    for (int r = 0; r < reps; ++r) {
        f();
        ev[r] = q.single_task([=] {});
    }
    q.wait_and_throw();
    std::vector<double> d(reps - 1);
    for (int r = 1; r < reps; ++r)
        d[r - 1] = double(ev[r].get_profiling_info<sycl::info::event_profiling::command_start>() -
                          ev[r - 1].get_profiling_info<sycl::info::event_profiling::command_end>()) / 1e3;
    std::sort(d.begin(), d.end());
    return d[d.size() / 2];
}

// A second of the kernel, queued without a pause: a card measures its first launches after an idle stretch at a
// lower clock (2026-12-07, the two B60s of one PC, the twin's kernel on the projections straight after the parity
// checks: 381 us on the first and 509 on the second, the engine 484 and 362 on the same shape), and the block of
// launches that follows runs where the engine's do.
void warm(sycl::queue& q, const std::function<void()>& f, double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    do {
        for (int i = 0; i < 8; ++i) f();
        q.wait_and_throw();
    } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds);
}

// Both kernels timed in turn, five times over, after a second of each: the medians of the five medians, so the two
// are read in one clock state whatever the card does meanwhile.
std::pair<double, double> rate_of(sycl::queue& q, const std::function<void()>& twin, const std::function<void()>& port) {
    warm(q, twin, 1.0);
    warm(q, port, 1.0);
    std::vector<double> a, b;
    for (int round = 0; round < 5; ++round) {
        a.push_back(gpu_us(q, twin));
        b.push_back(gpu_us(q, port));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    return {a[a.size() / 2], b[b.size() / 2]};
}

void rate(sycl::queue& q, const char* what, int rows, int cols, int jobs_n, int nt = 1) {
    const Case c{cols, rows, false, 1.0f};
    uint32_t seed = 4242;
    const size_t n = size_t(jobs_n);
    std::vector<Input> ins;
    std::vector<gf::MvJob> jobs(n, gf::MvJob{});
    std::vector<OnDevice> dev(n);
    for (int j = 0; j < jobs_n; ++j) {
        ins.emplace_back(c, seed, nt);
        jobs[j] = ins.back().job;
        dev[j] = put(q, ins.back());
    }
    const double mb = double(jobs_n) * rows * (double(cols) / 256 * 210) / 1e6;
    if (!dev[0].w) {
        std::printf("mv_q6_parity: no room on the device for %s (%.0f MB): no rate\n", what, mb);
    } else {
        for (int j = 0; j < jobs_n; ++j) {
            jobs[j].w = dev[j].w;
            jobs[j].xq = dev[j].xq;
            jobs[j].bias = dev[j].bias;
            jobs[j].y = (float*)dev[j].y[0];
        }
        const auto [twin, port] = rate_of(
            q, [&] {
                if (nt == 1) gf::mv(jobs.data(), jobs_n, &q);
                else gf::mv_nt(jobs.data(), jobs_n, nt, &q);
            }, [&] {
                bool done[gf::kMaxMvJobs] = {};   // the door marks what it takes: a fresh array a call, or none is launched
                if (nt == 1) maya::gpuport::mv_q6_forced(jobs.data(), jobs_n, done, nullptr, &q);
                else maya::gpuport::mv_q6_nt_forced(jobs.data(), jobs_n, nt, done, &q);
            });
        std::printf("   %-34s nt=%d  the twin %8.1f us (%5.0f GB/s)   the port %8.1f us (%5.0f GB/s)   %.2fx\n", what, nt, twin,
                    mb / 1e3 / (twin * 1e-6), port, mb / 1e3 / (port * 1e-6), twin / port);
    }
    for (int j = 0; j < jobs_n; ++j) take(q, dev[j]);
}

}  // namespace

int main() {
    setenv("MAYA_SYCL_MV_Q6", "0", 1);   // read once, at the first call: the twin's kernels are the reference here
    sycl::device d;
    try {
        d = sycl::device(sycl::default_selector_v);
    } catch (const std::exception& x) {
        std::printf("no GPU for the test (%s)\n", x.what());
        return 77;
    }
    int rc = 1;
    try {
        // the queue is in order (a copy back must wait for the kernel) and timed on the device
        sycl::queue q{d, sycl::property_list{sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
        std::printf("device: %s\n", d.get_info<sycl::info::device::name>().c_str());
        std::fflush(stdout);
        uint32_t seed = 20261207;
        for (int n_in : {256, 512, 1024, 1536, 2048, 4096, 6144, 8192, 12288, 16384})
            for (int n_out : {1, 7, 8, 9, 100, 1000, 4096})
                for (int variant = 0; variant < 4; ++variant) {
                    const Case c{n_in, n_out, (variant & 1) != 0, (variant & 2) ? 0.7f : 1.0f};
                    check(q, &c, 1, seed);
                }
        for (int n_out : {9, 1000, 4096}) {
            const Case three[3] = {{2048, n_out, false, 1.0f}, {6144, n_out + 3, true, 0.7f}, {8192, 2 * n_out, true, 1.0f}};
            check(q, three, 3, seed);
        }
        for (int nt : {2, 3, 4, 5, 6, 7, 8}) {
            for (int n_in : {256, 768, 1536, 4096, 8192})
                for (int n_out : {1, 7, 8, 9, 100, 1024})
                    for (int variant = 0; variant < 2; ++variant) {
                        const Case c{n_in, n_out, variant == 1, variant == 1 ? 0.7f : 1.0f};
                        check(q, &c, 1, seed, nt);
                    }
            const Case three[3] = {{2048, 9, false, 1.0f}, {4096, 103, true, 0.7f}, {8192, 512, true, 1.0f}};
            check(q, three, 3, seed, nt);
        }
        std::fflush(stdout);
        doors(q);
        std::fflush(stdout);
        if (!failures) {
            for (int nt : {1, 2, 4}) {
                rate(q, "the projections: 3 jobs, 8192 rows x 4096", 8192, 4096, 3, nt);
                rate(q, "the head: 154880 rows x 4096", 154880, 4096, 1, nt);
            }
        }
        rc = failures ? 1 : 0;
        std::printf("%s (%d failures)\n", rc ? "mv_q6_parity: FAILED" : "mv_q6_parity: passed", failures);
    } catch (const sycl::exception& x) {
        std::printf("mv_q6_parity: FAILED: %s\n", x.what());
    }
    return rc;
}
