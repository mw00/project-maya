// tests/elapsed_ms.cpp - the port's cudaEventElapsedTime (maya::gpuport::elapsed_ms, include/maya/sycl_queue.hpp) on a
// card. The tool's form of the call read both events through get_profiling_info, which returns when the event has: a
// prompt layer's reader, run right behind the call that issues the next layer's prestaging, stood there for every copy
// and then failed (an Arc Pro B60, 2026-12-04). The port's answers false at once for an event in flight, and the span
// once both have completed; an empty event and a queue without profiling answer false, with nothing thrown.
//
// The event in flight sits behind a kernel of some 600 ms: after the call has answered false the event must still not
// be complete, which a call that waited could not leave it.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"

#include <chrono>
#include <cstdio>
#include <exception>

namespace {

bool complete(const sycl::event& e) {
    return e.get_info<sycl::info::event::command_execution_status>() == sycl::info::event_command_status::complete;
}

}  // namespace

int main() {
    try {
        maya::gpuport::require_gpu("elapsed_ms_test");
        const sycl::device dev = dpct::get_current_device();
        sycl::queue q(dev, sycl::property_list{sycl::property::queue::enable_profiling{},
                                           sycl::property::queue::in_order{}});
        float* sink = sycl::malloc_device<float>(1, q);
        if (sink == nullptr) {
            std::printf("FAIL: no memory on %s\n", dev.get_info<sycl::info::device::name>().c_str());
            return 1;
        }
        std::printf("%s\n", dev.get_info<sycl::info::device::name>().c_str());
        int failures = 0;
        float ms = -1.0f;
        const sycl::event start = q.ext_oneapi_submit_barrier();
        q.single_task([=]() {
            float x = 1e-9f;
            for (int i = 0; i < 120000000; ++i) x = sycl::fma(x, 0.9999999f, 1e-9f);
            if (x == 12345.f) sink[0] = x;
        });
        const sycl::event end = q.ext_oneapi_submit_barrier();

        const auto t0 = std::chrono::steady_clock::now();
        const bool early = maya::gpuport::elapsed_ms(start, end, ms);
        const double took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const bool still_running = !complete(end);
        std::printf("  an event in flight: %s after %.3f ms; the event %s\n", early ? "true" : "false", took,
                    still_running ? "still not complete" : "COMPLETE: the call waited");
        failures += early || ms != -1.0f || !still_running;

        q.wait();
        const bool late = maya::gpuport::elapsed_ms(start, end, ms);
        const float direct = (end.get_profiling_info<sycl::info::event_profiling::command_end>() -
                              start.get_profiling_info<sycl::info::event_profiling::command_start>()) /
                             1000000.0f;
        std::printf("  both completed: %s, %.3f ms (read directly: %.3f ms)\n", late ? "true" : "false", ms, direct);
        failures += !late || !(ms > 0.0f) || ms != direct;

        const sycl::event empty;
        float kept = 7.0f;
        const bool empty_start = maya::gpuport::elapsed_ms(empty, end, kept);
        const bool empty_end = maya::gpuport::elapsed_ms(start, empty, kept);
        std::printf("  an empty event as the start: %s, as the end: %s; the caller's number kept: %s\n",
                    empty_start ? "true" : "false", empty_end ? "true" : "false", kept == 7.0f ? "yes" : "NO");
        failures += empty_start || empty_end || kept != 7.0f;

        sycl::queue plain(dev, sycl::property_list{sycl::property::queue::in_order{}});
        const sycl::event a = plain.ext_oneapi_submit_barrier(), b = plain.ext_oneapi_submit_barrier();
        plain.wait();
        ms = 5.0f;
        const bool unprofiled = maya::gpuport::elapsed_ms(a, b, ms);
        std::printf("  two completed events on a queue without profiling: %s\n", unprofiled ? "true" : "false");
        failures += unprofiled || ms != 5.0f;

        sycl::free(sink, q);
        if (failures) {
            std::printf("FAIL: elapsed_ms, %d wrong\n", failures);
            return 1;
        }
        std::printf("PASS: elapsed_ms: no wait for an event in flight, the span once both have completed\n");
        return 0;
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
}
