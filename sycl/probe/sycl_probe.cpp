// probe.cpp - B60 feasibility probe: device list, PCIe bandwidth, on-device read bandwidth, card-to-card copy.
// `--free`: the device list alone - nothing is allocated, so it can be asked while an engine runs on a card.
#include <sycl/sycl.hpp>

#include "maya/sycl_held_memory.hpp"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace sycl;
using clk = std::chrono::steady_clock;
static double ms_between(clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
static bool is_level_zero(const device& d) {
    return d.get_platform().get_info<info::platform::name>().find("Level-Zero") != std::string::npos;
}

int main(int argc, char** argv) {
    const bool only_free = argc > 1 && std::strcmp(argv[1], "--free") == 0;
    const size_t gib = (size_t)1 << 30;
    std::vector<device> gpus;
    for (auto& p : platform::get_platforms())
        for (auto& d : p.get_devices())
            if (d.is_gpu()) gpus.push_back(d);
    std::printf("gpu devices: %zu\n", gpus.size());
    for (size_t i = 0; i < gpus.size(); ++i) {
        auto& d = gpus[i];
        std::string pname = d.get_platform().get_info<info::platform::name>();
        std::string name = d.get_info<info::device::name>();
        std::string drv = d.get_info<info::device::driver_version>();
        double mem = double(d.get_info<info::device::global_mem_size>()) / double(gib);
        double free_gib = -1.0;
        if (is_level_zero(d)) free_gib = double(d.get_info<ext::intel::info::device::free_memory>()) / double(gib);
        std::string pci = "?";
        try {
            pci = d.get_info<ext::intel::info::device::pci_address>();
        } catch (...) {
        }
        std::printf("[%zu] lz=%d platform='%s' name='%s' driver='%s' mem=%.2fGiB free=%.2fGiB max_alloc=%.1fGiB "
                    "pci=%s\n", i,
                    is_level_zero(d) ? 1 : 0, pname.c_str(), name.c_str(), drv.c_str(), mem, free_gib,
                    double(d.get_info<info::device::max_mem_alloc_size>()) / double(gib), pci.c_str());
    }
    if (only_free) return 0;
    std::vector<std::shared_ptr<queue>> qs;
    std::vector<char*> devs(gpus.size(), nullptr);
    for (size_t i = 0; i < gpus.size(); ++i) {
        auto& d = gpus[i];
        if (!is_level_zero(d)) { qs.push_back(nullptr); continue; }
        try {
            auto q = std::make_shared<queue>(d, property_list{property::queue::in_order()});
            const size_t n = gib;
            char* dev = malloc_device<char>(n, *q);
            char* pin = (char*)malloc_host(n, *q);
            std::vector<char> page(n);
            std::memset(pin, 1, n);
            std::memset(page.data(), 2, n);
            q->memset(dev, 0, n).wait();
            double h2d_pin = 1e9, h2d_page = 1e9, d2h_pin = 1e9;
            for (int r = 0; r < 3; ++r) {
                auto t0 = clk::now(); q->memcpy(dev, pin, n).wait(); h2d_pin = std::min(h2d_pin, ms_between(t0, clk::now()));
                auto t1 = clk::now(); q->memcpy(dev, page.data(), n).wait(); h2d_page = std::min(h2d_page, ms_between(t1, clk::now()));
                auto t2 = clk::now(); q->memcpy(pin, dev, n).wait(); d2h_pin = std::min(d2h_pin, ms_between(t2, clk::now()));
            }
            std::printf("[%zu] H2D pinned %.2f GB/s | H2D pageable %.2f GB/s | D2H pinned %.2f GB/s\n", i,
                        n / h2d_pin / 1e6, n / h2d_page / 1e6, n / d2h_pin / 1e6);
            // the RAM tier's memory (include/maya/sycl_held_memory.hpp): whether this card here can hold it, a GiB of
            // it taken and timed, and its copies beside the runtime's own above
            {
                const auto th = clk::now();
                char* held = static_cast<char*>(maya::gpuport::held_malloc(n, *q));
                const double took = ms_between(th, clk::now());
                const double piece = double(maya::gpuport::held_piece_mb(*q)) / 1024.0;
                if (held == nullptr)
                    std::printf("[%zu] held host memory: none given\n", i);
                else if (!maya::gpuport::is_held(held))
                    std::printf("[%zu] held host memory: no, the runtime's own (a piece could be %.1f GiB)\n", i, piece);
                else {
                    std::memset(held, 1, n);
                    double h2d_held = 1e9, d2h_held = 1e9;
                    for (int r = 0; r < 3; ++r) {
                        auto t0 = clk::now(); q->memcpy(dev, held, n).wait(); h2d_held = std::min(h2d_held, ms_between(t0, clk::now()));
                        auto t1 = clk::now(); q->memcpy(held, dev, n).wait(); d2h_held = std::min(d2h_held, ms_between(t1, clk::now()));
                    }
                    std::printf("[%zu] held host memory: yes, a piece of at most %.1f GiB (1 GiB in %.2f s) | H2D held %.2f GB/s | "
                                "D2H held %.2f GB/s\n", i, piece, took / 1e3, n / h2d_held / 1e6, n / d2h_held / 1e6);
                }
                maya::gpuport::held_free(held, *q);
            }
            {
                const size_t cnt = gib / sizeof(float);
                float* buf = malloc_device<float>(cnt, *q);
                float* out = malloc_device<float>(256, *q);
                { std::vector<float> h(cnt); uint32_t x = 12345u; for (size_t i = 0; i < cnt; ++i) { x = x * 2654435761u + 1u; h[i] = (float)(x >> 13 & 0xffff) * 0.001f; } q->memcpy(buf, h.data(), cnt * sizeof(float)).wait(); }
                double best = 1e9;
                for (int r = 0; r < 5; ++r) {
                    auto t0 = clk::now();
                    q->submit([&](handler& h) {
                        h.parallel_for(nd_range<1>(range<1>(cnt / 16), range<1>(256)), [=](nd_item<1> it) {
                            size_t base = it.get_global_linear_id() * 16;
                            const float4* p4 = reinterpret_cast<const float4*>(buf + base);
                            float4 acc = p4[0] + p4[1] + p4[2] + p4[3];
                            float s = acc.x() + acc.y() + acc.z() + acc.w();
                            if (s == 12345.678f) out[it.get_local_linear_id()] = s;
                        });
                    }).wait();
                    best = std::min(best, ms_between(t0, clk::now()));
                }
                std::printf("[%zu] device read bandwidth ~%.0f GB/s (best of 5, 1 GiB)\n", i, (double)cnt * 4 / best / 1e6);
                free(buf, *q);
                free(out, *q);
            }
            devs[i] = dev;
            qs.push_back(q);
            free(pin, *q);
        } catch (const std::exception& e) {
            std::printf("[%zu] ERROR %s\n", i, e.what());
            qs.push_back(nullptr);
        }
    }
    for (size_t a = 0; a + 1 < gpus.size(); ++a) {
        for (size_t b = a + 1; b < gpus.size(); ++b) {
            if (!qs[a] || !qs[b] || !devs[a] || !devs[b]) continue;
            const size_t n = gib;
            try {
                auto t0 = clk::now();
                qs[a]->memcpy(devs[a], devs[b], n).wait();
                double direct = ms_between(t0, clk::now());
                std::printf("[%zu<-%zu] queue memcpy 1 GiB: %.2f GB/s\n", a, b, n / direct / 1e6);
            } catch (const std::exception& e) {
                std::printf("[%zu<-%zu] queue memcpy ERROR %s\n", a, b, e.what());
            }
            try {
                char* pin = (char*)malloc_host(n, *qs[b]);
                auto t0 = clk::now();
                qs[b]->memcpy(pin, devs[b], n).wait();
                auto t1 = clk::now();
                qs[a]->memcpy(devs[a], pin, n).wait();
                auto t2 = clk::now();
                std::printf("[%zu<-%zu] staged through pinned host: total %.2f GB/s (D2H %.2f, H2D %.2f)\n", a, b,
                            2.0 * n / ms_between(t0, t2) / 1e6, n / ms_between(t0, t1) / 1e6, n / ms_between(t1, t2) / 1e6);
                free(pin, *qs[b]);
            } catch (const std::exception& e) {
                std::printf("[%zu<-%zu] staged copy ERROR %s\n", a, b, e.what());
            }
        }
    }
    for (size_t i = 0; i < gpus.size(); ++i)
        if (qs[i] && devs[i]) free(devs[i], *qs[i]);
    return 0;
}
