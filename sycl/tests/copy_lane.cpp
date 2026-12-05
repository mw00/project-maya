// tests/copy_lane.cpp - the port's copy lane on the card (include/maya/sycl_copy_lane.hpp): the lane opens (its own
// test at the opening is the first check: a copy of its after a stream's record, a stream's copy after its mark, its
// wait on a kernel's record); a layer's prestaged experts' worth of bytes (160 of 5.44 MB) go over it from host memory
// and come back through a stream that waited for the lane, as they were sent; more marks than the lane keeps go
// through a second turn of its ring, each a temporary a stream waits for, and the bytes are right after them; and,
// for the record, the same copies beside a stream's kernels. Skips (exit 77) where the card has no copy-only queue
// or the lane is refused.
#include "maya/sycl_queue.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void fill(unsigned char* p, size_t bytes, unsigned char seed) {
    for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<unsigned char>(i * 7 + seed);
}

bool comes_back_as_sent(sycl::queue& q, maya::gpuport::CopyLane& lane, unsigned char* host, unsigned char* card,
                        size_t blobs, size_t blob) {
    std::vector<unsigned char> back(blob);
    for (size_t i = 0; i < blobs; ++i) {
        fill(host + i * blob, blob, static_cast<unsigned char>(3 + i));
        lane.copy(card + i * blob, host + i * blob, blob);
    }
    maya::gpuport::stream_wait_lane(q, lane);
    for (size_t i = 0; i < blobs; ++i) {
        q.memcpy(back.data(), card + i * blob, blob).wait_and_throw();
        if (std::memcmp(back.data(), host + i * blob, blob) != 0) return false;
    }
    return true;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    maya::gpuport::require_gpu("copy_lane_test");
    sycl::queue q{sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    std::string why;
    std::unique_ptr<maya::gpuport::CopyLane> lane = maya::gpuport::CopyLane::open(q, why);
    if (lane == nullptr) {
        std::printf("SKIP: no copy lane on this card (%s)\n", why.c_str());
        return 77;
    }
    std::printf("%s: a lane is open; the runtime times its marks: %s\n",
                q.get_device().get_info<sycl::info::device::name>().c_str(), lane->marks_are_timed() ? "yes" : "no");

    const size_t blob = 5440000, blobs = 160;
    unsigned char* host = static_cast<unsigned char*>(sycl::malloc_host(blobs * blob, q));
    unsigned char* card = static_cast<unsigned char*>(sycl::malloc_device(blobs * blob, q));
    check(host != nullptr && card != nullptr, "no memory for the bytes");
    if (host == nullptr || card == nullptr) return 1;

    check(comes_back_as_sent(q, *lane, host, card, blobs, blob), "the bytes did not come back as they were sent");
    std::printf("  %zu blobs of %zu bytes over the lane and back through the stream: as sent\n", blobs, blob);

    const size_t turns = 2, marks = turns * (maya::gpuport::CopyLane::kEvents + 7);
    for (size_t k = 0; k < marks; ++k) {
        if (k % 101 == 0) lane->copy(card, host, blob);
        maya::gpuport::stream_wait_lane(q, *lane);
    }
    lane->sync();
    q.wait();
    check(comes_back_as_sent(q, *lane, host, card, 4, blob), "the bytes after the ring's second turn are not as sent");
    std::printf("  %zu marks, %zu turns of the ring, each waited for by the stream: the bytes after them are as sent\n",
                marks, turns);

    // A mark kept the way a prompt keeps its prestaging's: in an event object, polled while its copies run, waited for
    // by the port's stream wait after later marks were made, and the bytes are right behind the wait.
    for (size_t i = 0; i < blobs; ++i) fill(host + i * blob, blob, static_cast<unsigned char>(41 + i));
    for (size_t i = 0; i < blobs; ++i) lane->copy(card + i * blob, host + i * blob, blob);
    sycl::event ready = lane->mark();
    for (int k = 0; k < 3; ++k) lane->mark();
    const bool in_flight =
        ready.get_info<sycl::info::event::command_execution_status>() != sycl::info::event_command_status::complete;
    dpct::event_ptr kept = &ready;
    maya::gpuport::stream_wait_event(q, kept);
    bool as_sent = true;
    std::vector<unsigned char> back(blob);
    for (size_t i = 0; i < blobs && as_sent; ++i) {
        q.memcpy(back.data(), card + i * blob, blob).wait_and_throw();
        as_sent = std::memcmp(back.data(), host + i * blob, blob) == 0;
    }
    lane->sync();
    const bool landed =
        ready.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
    check(in_flight, "a mark polled while its copies ran said it was complete");
    check(as_sent, "the bytes behind a kept mark, waited for by the port's stream wait, are not as sent");
    check(landed, "a mark whose copies landed did not say it was complete");
    std::printf("  a mark kept in an event: polled %s its copies ran, waited for by the port's stream wait after 3 later "
                "marks: the bytes %s, then %s\n",
                in_flight ? "while" : "AFTER", as_sent ? "as sent" : "WRONG", landed ? "complete" : "NOT complete");

    const size_t items = blob / 16, rounded = (items + 255) / 256 * 256;
    const auto kernel = [&] {
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>{rounded, 256}, [=](sycl::nd_item<1> it) {
                const size_t i = it.get_global_id(0);
                if (i >= items) return;
                sycl::uint4 s(0, 0, 0, 0);
                for (int r = 0; r < 64; ++r) {
                    const sycl::uint4 v = reinterpret_cast<const sycl::uint4*>(card)[(i + r * 997) % (blob / 16)];
                    s.s0() += v.s0();
                    s.s1() += v.s1();
                }
                if (s.s0() == 0x7fffffffu && s.s1() == 0x7fffffffu) reinterpret_cast<sycl::uint4*>(card)[i] = s;
            });
        });
    };
    const int kernels = 24;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kernels; ++i) kernel();
    q.wait();
    const double kernels_alone = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < blobs; ++i) lane->copy(card + i * blob, host + i * blob, blob);
    lane->sync();
    const double copies_alone = ms_since(t0);
    t0 = std::chrono::steady_clock::now();
    for (size_t i = 0; i < blobs; ++i) lane->copy(card + i * blob, host + i * blob, blob);
    for (int i = 0; i < kernels; ++i) kernel();
    q.wait();
    lane->sync();
    const double together = ms_since(t0);
    std::printf("  for the record: %.0f ms of the lane's copies beside %.0f ms of the stream's kernels took %.0f ms "
                "together (%.0f as the sum of the two alone)\n",
                copies_alone, kernels_alone, together, copies_alone + kernels_alone);

    sycl::free(card, q);
    sycl::free(host, q);
    if (failures != 0) {
        std::printf("FAIL: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: the copy lane\n");
    return 0;
}
