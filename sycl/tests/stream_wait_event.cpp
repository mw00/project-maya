// tests/stream_wait_event.cpp - the port's cudaStreamWaitEvent (maya::gpuport::stream_wait_event,
// include/maya/sycl_queue.hpp; tools/fixups.py, pass 28) on two cards: an event recorded on the first card's stream
// after its copy into host memory, waited for on the second card's stream before its copy out of that memory, which is
// how maya's layer split hands rows from one part to the next. The rows the second card reads must be the first
// card's, from the thread that recorded and from another thread (the window pipe's crew, a thread a part); the same
// wait on a second stream of the first card is checked beside them, where the queue waits on the device as the tool
// wrote it. Skips (exit 77) where there are not two cards.
//
// Without the rule this is the tool's wait, the second queue's barrier over the first queue's event, which reset an
// Arc Pro B60's engine at the first hop of every two-card prompt (2026-11-30): nothing here makes that wait.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr size_t rows = size_t{16} << 20;     // 64 MiB: a copy that takes long enough for a missing wait to show
constexpr float unfilled = -1.0f;

float pattern(size_t i) { return (float) (i % 1009) + 0.25f; }

// The first card fills `from`, copies it into the host buffer `hop` and records `ev` there; whoever waits for `ev`
// on `to` copies the host buffer into `into`. Returns whether `into` holds the first card's rows.
bool hand_over(sycl::queue& first, sycl::queue& to, bool from_another_thread, const char* what) {
    float* from = sycl::malloc_device<float>(rows, first);
    float* into = sycl::malloc_device<float>(rows, to);
    float* hop = sycl::malloc_host<float>(rows, first);      // as the port makes a part's hop buffer
    if (from == nullptr || into == nullptr || hop == nullptr) {
        std::printf("FAIL: %s: no memory for the rows\n", what);
        return false;
    }
    std::fill(hop, hop + rows, unfilled);
    sycl::event filled = first.parallel_for(sycl::range<1>(rows), [=](sycl::id<1> i) { from[i] = pattern(i); });
    filled.wait();
    dpct::event_ptr ev = new sycl::event();
    first.memcpy(hop, from, rows * sizeof(float));           // the order maya writes: the copy, then the record
    dpct::sync_barrier(ev, &first);
    bool ok = true;
    if (from_another_thread) {
        std::thread other([&] {
            maya::gpuport::stream_wait_event(&to, ev);
            to.memcpy(into, hop, rows * sizeof(float));
            to.wait();
        });
        other.join();
    } else {
        maya::gpuport::stream_wait_event(&to, ev);
        to.memcpy(into, hop, rows * sizeof(float));
        to.wait();
    }
    std::vector<float> back(rows);
    to.memcpy(back.data(), into, rows * sizeof(float)).wait();
    size_t wrong = 0, never_filled = 0;
    for (size_t i = 0; i < rows; ++i)
        if (back[i] != pattern(i)) {
            never_filled += back[i] == unfilled;
            if (wrong < 3) std::printf("  %s: row %zu reads %g, not %g\n", what, i, back[i], pattern(i));
            ++wrong;
        }
    if (wrong) {
        std::printf("FAIL: %s: %zu of %zu rows are not the first card's (%zu never filled)\n", what, wrong, rows,
                    never_filled);
        ok = false;
    } else {
        std::printf("  %s: the %zu rows read are the first card's\n", what, rows);
    }
    delete ev;
    sycl::free(hop, first);
    sycl::free(into, to);
    sycl::free(from, first);
    return ok;
}

}  // namespace

int main() {
    try {
        const auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (gpus.size() < 2) {
            std::printf("SKIP: a stream's wait on another card's event needs two GPUs; %zu here\n", gpus.size());
            return 77;
        }
        // The queues as the port makes a part's streams: the tool library's device manager, a context a device.
        dpct::select_device(0);
        sycl::queue* first = dpct::get_current_device().create_queue(true);
        sycl::queue* first_again = dpct::get_current_device().create_queue(true);
        dpct::select_device(1);
        sycl::queue* second = dpct::get_current_device().create_queue(true);
        std::printf("%s and %s\n", first->get_device().get_info<sycl::info::device::name>().c_str(),
                    second->get_device().get_info<sycl::info::device::name>().c_str());
        int failures = 0;
        failures += !hand_over(*first, *first_again, false, "one card, a second stream");
        failures += !hand_over(*first, *second, false, "two cards, one thread");
        failures += !hand_over(*first, *second, true, "two cards, another thread");
        failures += !hand_over(*second, *first, true, "two cards, the other way round");
        first->wait();
        first_again->wait();
        second->wait();
        if (failures) {
            std::printf("FAIL: %d hand-over(s) went wrong\n", failures);
            return 1;
        }
        std::printf("PASS: a stream's wait on another card's event, 4 hand-overs\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
