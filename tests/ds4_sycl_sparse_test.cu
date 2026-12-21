// Model-free parity test. Run the same binary with MAYA_DS4_SYCL_SPARSE=0 and =1.
// --bench times the public FP4 path, including the unpack of the selected rows.
#include "ds4_sycl_sparse.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <new>
#include <numeric>
#include <type_traits>
#include <random>
#include <vector>

using namespace maya::ds4;

int main(int argc, char** argv) {
    constexpr int H = 64, D = 512, N = H * D, cap = 4096, offset = 3;
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    const bool fast = sycl_sparse::enabled();
    auto& queue = maya::sycl_compat::default_queue();
    std::printf("%s, SYCL sparse %s\n", queue.get_device().get_info<sycl::info::device::name>().c_str(),
                fast ? "on" : "off");
    const char* requested = std::getenv("MAYA_DS4_SYCL_SPARSE");
    if (requested && std::atoi(requested) == 1 && !fast) return 2;

    AttnRows ar{};
    ar.win0[0] = offset;
    ar.nwin[0] = 128;
    ar.nsel[0] = cap;
    Finish fin{};
    if (!sycl_sparse::fits(1, H, D, ar, cap, nullptr) || sycl_sparse::fits(2, H, D, ar, cap, nullptr) ||
        sycl_sparse::fits(1, H / 2, D, ar, cap, nullptr) || sycl_sparse::fits(1, H, D, ar, cap, &fin) ||
        sycl_sparse::fits(1, H, D, ar, cap - 1, nullptr)) return 3;
    ar.gen = 1;
    if (sycl_sparse::fits(1, H, D, ar, cap, nullptr)) return 3;
    ar.gen = 0;
    ar.nsel[0] = cap + 1;
    if (sycl_sparse::fits(1, H, D, ar, cap + 1, nullptr)) return 3;

    std::mt19937 rng(71);
    std::vector<float> query(N), bias(H), got(N), gold(N);
    std::vector<uint16_t> ring((offset + 128) * D);
    constexpr size_t pitch = kv_row_bytes(kKvFp4, D);
    std::vector<uint8_t> packed(cap * pitch);
    std::vector<int> order(cap), indices(cap);
    std::iota(indices.begin(), indices.end(), 0);
    order = indices;
    std::shuffle(order.begin(), order.end(), rng);
    for (auto& x : query) x = (int(rng() % 65535) - 32768) * .00005f;
    for (auto& x : bias) x = (int(rng() % 65535) - 32768) * .00015f;
    for (auto& x : ring) {
        float v = (int(rng() % 65535) - 32768) * .0001f;
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        x = uint16_t(bits >> 16);
    }
    for (size_t i = 0; i < packed.size(); ++i)
        packed[i] = i % pitch < D / 2 ? uint8_t(rng()) : uint8_t(40 + rng() % 17);

    auto upload = [&queue](const auto& v) {
        using T = typename std::decay_t<decltype(v)>::value_type;
        T* p = sycl::malloc_device<T>(v.size(), queue);
        if (!p) throw std::bad_alloc();
        queue.memcpy(p, v.data(), v.size() * sizeof(T));
        return p;
    };
    auto *q = upload(query), *sink = upload(bias), *out = upload(got);
    auto* win = upload(ring);
    auto* kv = upload(packed);
    auto *sel = upload(order), *identity = upload(indices);
    AttnScratch scr{sycl::malloc_device<uint16_t>(cap * D, queue), 1, cap};
    if (!scr.rows) return 4;
    const float scale = 1.f / std::sqrt(float(D));
    auto run = [&] {
        sparse_attn(q, win, kv, sel, cap, ar, sink, H, D, 1, scale, out, &queue, kKvFp4, 0, &scr);
    };
    int cases = 0;
    for (int n : {1, 31, 32, 33, 63, 64, 65, 127, 128, 129, 137, 160, 191, 192, 193, 255, 256, 384, 512,
                  640, 777, 1152, 2176, 4224}) {
        ar.nwin[0] = std::min(n, n == 137 ? 77 : 128);  // include a tile straddling the two inputs
        ar.nsel[0] = n - ar.nwin[0];
        run();
        queue.memcpy(got.data(), out, N * sizeof(float));
        // The FP4 call just unpacked the selected keys into scr in selection order.
        // The plain BF16 call takes the scalar path even with the opt-in enabled.
        queue.memset(out, 0xff, N * sizeof(float));
        sparse_attn(q, win, scr.rows, identity, cap, ar, sink, H, D, 1, scale, out, &queue, kKvBf16);
        queue.memcpy(gold.data(), out, N * sizeof(float)).wait_and_throw();
        for (int i = 0; i < N; ++i) {
            if (!std::isfinite(gold[i]) || std::memcmp(&gold[i], &got[i], sizeof(float))) {
                std::fprintf(stderr, "rows %d, index %d: %a vs reference %a\n", n, i, got[i], gold[i]);
                return 1;
            }
        }
        ++cases;
        if (!bench || (n != 128 && n != 256 && n != 640 && n != 1152 && n != 2176 && n != 4224)) continue;
        const int reps = n <= 640 ? 200 : 64;
        std::vector<double> times;
        for (int r = 0; r < 7; ++r) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) run();
            queue.wait_and_throw();
            times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / reps);
        }
        std::sort(times.begin(), times.end());
        std::printf("rows %d median %.2f us\n", n, times[times.size() / 2]);
    }
    for (void* p : std::vector<void*>{q, sink, out, win, kv, sel, identity, scr.rows}) sycl::free(p, queue);
    std::printf("%d cases: %d FP32 outputs matched bit for bit\n", cases, cases * N);
    return 0;
}
