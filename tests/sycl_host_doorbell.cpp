// tests/sycl_host_doorbell.cpp - what a running kernel sees of the host's stores, and the host of the kernel's, on an
// Intel card: the GLM engine's waits for the host's answers stand on it (include/maya/sycl_compat/glm/
// maya_glm_sycl.h: host_written, host_read, host_publish; tools/intel_src_pass.py, LINE_PATCH).
//
// Each run launches one work-item that first makes its own store and then spins on a host word until it holds the
// run's number or a bound in reads is spent; the host watches the kernel's word from the launch and writes its own
// 5 ms after the launch (time is what is under test).  Checked, twenty runs each:
//   - the spin's read, host to card: host_written (the uncached read) ends the spin in every run, a few reads after
//     the store; a volatile read is reported beside it, the form the engine's kernels had;
//   - the payload after the spin: 1024 floats the host wrote before its doorbell are read by the kernel once its spin
//     ended, with volatile reads and with host_read, after an earlier kernel read the same words holding other values
//     (a line of them may sit in the card's cache): host_read must read every value right in every run; the volatile
//     reads' wrong values are counted and reported;
//   - the kernel's store, card to host: the host sees host_publish's word before its own 5 ms are up, while the kernel
//     still runs (the kernel then waits for the host's acknowledgement on a second word); a plain store is reported
//     beside it.
// A run in which host_written spends its bound, host_read reads a value wrong or host_publish's word is not seen
// within those 5 ms fails the test (exit 1).  It needs a GPU and no model.
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

namespace sc = maya::sycl_compat::glm;
using Clock = std::chrono::steady_clock;
constexpr int kRuns = 20;
constexpr unsigned long long kSpinBoundReads = 500000;
constexpr int kPayload = 1024;
constexpr double kHostWritesMs = 5.0;
int failures = 0;

enum class Publish { plain, uncached };
enum class Poll { plain, uncached };
enum class PayloadRead { none, plain, uncached };

struct Run {
    std::uint32_t* host_word;
    std::uint32_t* kernel_word;
    float* pay;
    unsigned long long* spin_reads;
    unsigned long long* wrong_values;
    std::uint32_t num;
    Publish publish;
    Poll poll;
    PayloadRead payload;
    bool fill_only;
    bool wait_for_ack;
    void operator()() const {
        if (publish == Publish::uncached) {
            sc::host_publish(*kernel_word, num);
        } else {
            *kernel_word = num;
        }
        if (fill_only) {
            float sum = 0.0f;
            for (int i = 0; i < kPayload; ++i) sum += pay[i];
            *spin_reads = sum != 0.0f ? 1u : 0u;
            return;
        }
        unsigned long long n = 0;
        for (;;) {
            const std::uint32_t v = poll == Poll::uncached ? sc::host_written(*host_word)
                                                            : *(const volatile std::uint32_t*) host_word;
            ++n;
            if (v == num || n >= kSpinBoundReads) break;
        }
        *spin_reads = n;
        unsigned long long wrong = 0;
        for (int i = 0; i < kPayload; ++i) {
            const float want = (float) (num * 1000u + (unsigned) i);
            const float got = payload == PayloadRead::uncached ? sc::host_read(pay[i])
                                                               : *(const volatile float*) (pay + i);
            wrong += got != want ? 1u : 0u;
        }
        *wrong_values = wrong;
        if (wait_for_ack) {
            for (unsigned long long m = 0; m < kSpinBoundReads; ++m) {
                if (*(const volatile std::uint32_t*) (host_word + 1) == num) break;
            }
        }
    }
};

struct Result {
    std::vector<double> kernel_ms;
    std::vector<double> host_saw_ms;
    std::vector<unsigned long long> spin_reads;
    std::vector<unsigned long long> wrong_values;

    Result() : kernel_ms(kRuns, 0.0), host_saw_ms(kRuns, -1.0), spin_reads(kRuns, 0), wrong_values(kRuns, 0) {}

    int spent_bound() const {
        return (int) std::count(spin_reads.begin(), spin_reads.end(), kSpinBoundReads);
    }
    int spins_ended() const {
        return kRuns - spent_bound();
    }
    int seen() const {
        return (int) std::count_if(host_saw_ms.begin(), host_saw_ms.end(), [](double t) { return t >= 0.0; });
    }
    int runs_all_right() const {
        return (int) std::count(wrong_values.begin(), wrong_values.end(), 0ull);
    }
    int words_late() const {
        return (int) std::count_if(host_saw_ms.begin(), host_saw_ms.end(),
                                   [](double t) { return t < 0.0 || t >= kHostWritesMs; });
    }
};

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

double mean(const std::vector<double>& v) {
    double sum = 0.0;
    for (const double x : v) sum += x;
    return v.empty() ? 0.0 : sum / (double) v.size();
}

unsigned long long mean(const std::vector<unsigned long long>& v) {
    unsigned long long sum = 0;
    for (const unsigned long long x : v) sum += x;
    return v.empty() ? 0 : sum / v.size();
}

unsigned long long most(const std::vector<unsigned long long>& v) {
    return *std::max_element(v.begin(), v.end());
}

double median_seen(const std::vector<double>& v) {
    std::vector<double> seen;
    for (const double x : v)
        if (x >= 0.0) seen.push_back(x);
    return seen.empty() ? 0.0 : seen[seen.size() / 2];
}

Result twenty_runs(sycl::queue& q, Publish publish, Poll poll, PayloadRead payload, bool wait_for_ack) {
    Result r;
    std::uint32_t* host_words = sycl::malloc_host<std::uint32_t>(2, q);
    std::uint32_t* kernel_word = sycl::malloc_host<std::uint32_t>(1, q);
    float* pay = sycl::malloc_host<float>(kPayload, q);
    unsigned long long* dev = sycl::malloc_device<unsigned long long>(2, q);
    for (int run = 0; run < kRuns; ++run) {
        const std::uint32_t num = (std::uint32_t) (run + 1);
        if (payload != PayloadRead::none) {
            for (int i = 0; i < kPayload; ++i) pay[i] = (float) ((run + 2) * 1000u + (unsigned) i);
            q.submit([&](sycl::handler& cgh) {
                cgh.single_task(Run{host_words, kernel_word, pay, dev, dev + 1, num, Publish::plain, Poll::uncached,
                                    PayloadRead::none, true, false});
            });
            q.wait();
        }
        for (int i = 0; i < kPayload; ++i) pay[i] = (float) (num * 1000u + (unsigned) i);
        host_words[0] = 0u;
        host_words[1] = 0u;
        *kernel_word = 0u;
        const auto t0 = Clock::now();
        auto ev = q.submit([&](sycl::handler& cgh) {
            cgh.single_task(Run{host_words, kernel_word, pay, dev, dev + 1, num, publish, poll, payload, false, wait_for_ack});
        });
        for (;;) {
            if (r.host_saw_ms[run] < 0.0 && *(const volatile std::uint32_t*) kernel_word == num)
                r.host_saw_ms[run] = ms_since(t0);
            if (ms_since(t0) >= kHostWritesMs) break;
        }
        *(volatile std::uint32_t*) host_words = num;
        if (wait_for_ack && r.host_saw_ms[run] >= 0.0) *(volatile std::uint32_t*) (host_words + 1) = num;
        ev.wait();
        r.kernel_ms[run] = ms_since(t0);
        unsigned long long back[2] = {};
        q.memcpy(back, dev, sizeof back).wait();
        r.spin_reads[run] = back[0];
        r.wrong_values[run] = back[1];
    }
    sycl::free(host_words, q);
    sycl::free(kernel_word, q);
    sycl::free(pay, q);
    sycl::free(dev, q);
    return r;
}

void line(const char* what, const Result& r) {
    std::printf("  %-15s the spin saw the store in %2d of %d runs (its bound spent in %d); the kernel %8.2f ms (mean); the "
                "spin's reads %7llu (mean), %llu (most); the host saw the kernel's word after %6.3f ms (median of those "
                "seen, %d runs)\n",
                what, r.spins_ended(), kRuns, r.spent_bound(), mean(r.kernel_ms), mean(r.spin_reads),
                most(r.spin_reads), median_seen(r.host_saw_ms), r.seen());
}

}  // namespace

int main() {
    try {
        sycl::queue q;
        const sycl::device d = q.get_device();
        std::printf("on: %s (driver %s)\n", d.get_info<sycl::info::device::name>().c_str(),
                    d.get_info<sycl::info::device::driver_version>().c_str());
        std::printf("the spin's read, host to card (the host writes %.0f ms after the launch):\n", kHostWritesMs);
        line("a volatile read:", twenty_runs(q, Publish::plain, Poll::plain, PayloadRead::none, false));
        const Result uncached_poll = twenty_runs(q, Publish::plain, Poll::uncached, PayloadRead::none, false);
        line("host_written:", uncached_poll);
        std::printf("the kernel's store, card to host (the kernel then waits for the host's acknowledgement):\n");
        line("a plain store:", twenty_runs(q, Publish::plain, Poll::uncached, PayloadRead::none, true));
        const Result uncached_publish = twenty_runs(q, Publish::uncached, Poll::uncached, PayloadRead::none, true);
        line("host_publish:", uncached_publish);
        std::printf("the payload after the spin (%d floats; an earlier kernel read the same words):\n", kPayload);
        const Result plain_payload = twenty_runs(q, Publish::plain, Poll::uncached, PayloadRead::plain, false);
        std::printf("  %-15s runs with every value right: %2d of %d; wrong values in a run: %llu (mean), %llu (most)\n",
                    "volatile reads:", plain_payload.runs_all_right(), kRuns, mean(plain_payload.wrong_values),
                    most(plain_payload.wrong_values));
        const Result uncached_payload = twenty_runs(q, Publish::plain, Poll::uncached, PayloadRead::uncached, false);
        std::printf("  %-15s runs with every value right: %2d of %d; wrong values in a run: %llu (mean), %llu (most)\n",
                    "host_read:", uncached_payload.runs_all_right(), kRuns, mean(uncached_payload.wrong_values),
                    most(uncached_payload.wrong_values));
        if (uncached_poll.spins_ended() != kRuns) {
            std::printf("FAIL: host_written spent its bound in %d runs\n", kRuns - uncached_poll.spins_ended());
            ++failures;
        }
        if (uncached_payload.spins_ended() != kRuns || uncached_payload.runs_all_right() != kRuns) {
            std::printf("FAIL: host_read spent its bound in %d runs and read a value wrong in %d runs\n",
                        kRuns - uncached_payload.spins_ended(), kRuns - uncached_payload.runs_all_right());
            ++failures;
        }
        if (uncached_publish.words_late() != 0) {
            std::printf("FAIL: host_publish's word was not seen within %.0f ms in %d runs\n", kHostWritesMs,
                        uncached_publish.words_late());
            ++failures;
        }
        std::printf(failures == 0 ? "PASS\n" : "FAILED\n");
        return failures == 0 ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::printf("FAILED: %s\n", e.what());
        return 2;
    }
}
