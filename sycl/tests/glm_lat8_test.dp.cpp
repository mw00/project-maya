// sycl/tests/glm_lat8_test.dp.cpp - the INT8 latent records' FP16 reads (sycl/src/kernels/cuda/glm_lat8.dp.hpp) against
// the conversion they replaced, (half) ((float) q * (float) d): every code with every finite FP16 scale, bit for bit.
//
//   build-sycl-aot/sycl/tests/glm_lat8_test
//
// maya's tests/glm_lat8_test.cu, written for this backend by hand (the label sycl_glm). It needs a GPU and no model.
// It holds the line the tool had wrong until 2026-12-01: __hmul2(__hsub2(lo, bias), d) came out as `lo - bias * d`,
// the product binding first where the intrinsic subtracts first, so every latent the batched prompt kernels read came
// out near 1151 instead of q * d, and the first prompt through the batched path on this port attended to those.

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../src/kernels/cuda/glm_lat8.dp.hpp"
#include "maya/sycl_queue.hpp"

using namespace maya::kernels::glmb;

namespace {

constexpr int KV = 512, REC = KV + KV / 16;   // a record: 512 codes, 16 FP16 scales (544 bytes)
using Count = sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device>;
using Flag = sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device>;

// a work-item: one record's values [8 c8, 8 c8 + 8), through lat8_h8 and lat8_h4, against the F32 product rounded
// once; bad counts the words that differ, seen the reads, ex the first 8 (code, scale bits, got, want)
void check_kernel(const uint8_t* recs, int n_rec, unsigned long long* bad, unsigned long long* seen, unsigned* ex,
                  const sycl::nd_item<3>& item) {
    const int64_t i = (int64_t) item.get_global_id(0);
    if (i >= (int64_t) n_rec * (KV / 8)) return;
    const int cell = (int) (i / (KV / 8)), c8 = (int) (i % (KV / 8));
    const uint8_t* rec = recs + (size_t) REC * cell;
    const sycl::half d = ((const sycl::half*) (rec + KV))[c8 >> 2];
    if ((sycl::bit_cast<unsigned short, sycl::half>(d) & 0x7C00u) == 0x7C00u) return;   // Inf and NaN are no scale
    const sycl::uint4 v = lat8_h8(rec, KV, c8);
    const sycl::uint2 v0 = lat8_h4(rec, KV, 2 * c8), v1 = lat8_h4(rec, KV, 2 * c8 + 1);
    const unsigned got8[4] = {v.x(), v.y(), v.z(), v.w()}, got4[4] = {v0.x(), v0.y(), v1.x(), v1.y()};
    const float df = sycl::vec<sycl::half, 1>(d).convert<float>()[0];
    const signed char* q = (const signed char*) rec + 8 * c8;
    unsigned long long nbad = 0;
    for (int k = 0; k < 4; ++k) {
        const sycl::half2 r = sycl::float2((float) q[2 * k] * df, (float) q[2 * k + 1] * df)
                                  .convert<sycl::half, sycl::rounding_mode::rte>();
        const unsigned ref = sycl::bit_cast<unsigned, sycl::half2>(r);
        nbad += (got8[k] != ref) + (got4[k] != ref);
        for (int h = 0; h < 2; ++h)
            if (((got8[k] >> (16 * h)) & 0xFFFFu) != ((ref >> (16 * h)) & 0xFFFFu)) {
                const unsigned at = Flag(ex[0]).fetch_add(1u);
                if (at < 8) {
                    ex[1 + 4 * at] = (unsigned) (int) q[2 * k + h];
                    ex[2 + 4 * at] = sycl::bit_cast<unsigned short, sycl::half>(d);
                    ex[3 + 4 * at] = (got8[k] >> (16 * h)) & 0xFFFFu;
                    ex[4 + 4 * at] = (ref >> (16 * h)) & 0xFFFFu;
                }
            }
    }
    if (nbad != 0) Count(bad[0]).fetch_add(nbad);
    Count(seen[0]).fetch_add(1ull);
}

}  // namespace

int main() {
    maya::gpuport::require_gpu("glm_lat8_test");
    sycl::queue q = *dpct::get_current_device().create_queue(true);
    // 4096 records of 16 scales hold every FP16 bit pattern once; pass p puts code (c + 32 p) & 255 at value c, so over
    // the 8 passes every scale meets all 256 codes
    const int n_rec = 65536 / (KV / 32);
    std::vector<uint8_t> h((size_t) REC * n_rec);
    uint8_t* d_rec = sycl::malloc_device<uint8_t>(h.size(), q);
    unsigned long long* d_cnt = sycl::malloc_device<unsigned long long>(2, q);
    unsigned* d_ex = sycl::malloc_device<unsigned>(33, q);
    if (d_rec == nullptr || d_cnt == nullptr || d_ex == nullptr) {
        std::fprintf(stderr, "glm_lat8_test: no device memory\n");
        return 1;
    }
    q.memset(d_ex, 0, 33 * sizeof(unsigned)).wait();
    unsigned long long bad = 0, seen = 0;
    for (int p = 0; p < 8; ++p) {
        for (int r = 0; r < n_rec; ++r) {
            uint8_t* rec = h.data() + (size_t) REC * r;
            for (int c = 0; c < KV; ++c) rec[c] = (uint8_t) ((c + 32 * p) & 255);
            for (int gi = 0; gi < KV / 32; ++gi) {
                const uint16_t bits = (uint16_t) (r * (KV / 32) + gi);
                std::memcpy(rec + KV + 2 * gi, &bits, 2);
            }
        }
        unsigned long long c[2] = {0, 0};
        const int64_t n = (int64_t) n_rec * (KV / 8);
        q.memcpy(d_rec, h.data(), h.size()).wait();
        q.memset(d_cnt, 0, 2 * sizeof(unsigned long long)).wait();
        try {
            q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>((size_t) ((n + 255) / 256) * 256, 1, 1), sycl::range<3>(256, 1, 1)),
                                 [=](sycl::nd_item<3> item) { check_kernel(d_rec, n_rec, d_cnt, d_cnt + 1, d_ex, item); });
            });
            q.wait();
        } catch (const sycl::exception& e) {
            std::fprintf(stderr, "glm_lat8_test: launch: %s\n", e.what());
            return 1;
        }
        q.memcpy(c, d_cnt, sizeof c).wait();
        bad += c[0];
        seen += c[1];
    }
    unsigned ex[33] = {};
    q.memcpy(ex, d_ex, sizeof ex).wait();
    for (unsigned i = 0; i < ex[0] && i < 8; ++i)
        std::printf("  differs: code %d x scale 0x%04x: 0x%04x, the F32 product rounded once 0x%04x\n",
                    (int) ex[1 + 4 * i], ex[2 + 4 * i], ex[3 + 4 * i], ex[4 + 4 * i]);
    sycl::free(d_rec, q);
    sycl::free(d_cnt, q);
    sycl::free(d_ex, q);
    // 8 passes x 4096 records x 64 reads, less the 2048 scales that are Inf or NaN (x 32 values x 8 passes / 8 a read)
    const unsigned long long want = 8ull * n_rec * (KV / 8) - 2048ull * 32;
    std::printf("glm_lat8_test: %llu reads of 8 values (every code x every finite FP16 scale), %llu words differ%s\n",
                seen, bad, bad == 0 && seen == want ? " - OK" : " - FAIL");
    return bad == 0 && seen == want ? 0 : 1;
}
