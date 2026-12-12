// sycl/native/mv_q6.cpp - the one-column Q6_K mat-vec of glm_fast's mv, a row a warp as the twin's mv_kernel_t<14>,
// the row's blocks read in coalesced loads, in place of the twin's kernel for the jobs the door takes
// (sycl_mv_q6.hpp).
//
// Why.  The dense weights of Maya-M's decode (the linear-attention projections and outputs, the dense FFN, the
// attention projections, the shared experts, the head, the draft block's) are Q6_K, 210 bytes a block of 256 weights.
// The twin's kernel has a lane read its own slice of every block: the slice's four bytes of the low nibbles and four of
// the high bits as two 16-bit loads each, two scale bytes, a half, and for each of its two terms four activation bytes
// and a half.  Every load of the row is then 32 addresses 4 to 64 bytes apart, nine sectors for 210 bytes, and the
// head's 508 MB read at 226 GB/s (2304 us; 2026-12-07, one Arc Pro B60, random blocks with the blocks' layout, the
// twin's kernel copied beside this one).  The engine's dense marks held that: the three projections of 8192 rows x 4096
// at 362 us a layer for 82.5 MB.
//
// What the kernel does.  The lane keeps the twin's slice (its 8 weights of every block, ascending) and its sums in the
// twin's order, so the output is the twin's bit for bit (sycl/tests/mv_q6_parity.cpp).  The slice's fields are loaded
// where they lie, by the lanes that need them:
//   - the low nibbles: lane L's four bytes sit at 4 L of the block, a lane a word, the 32 lanes covering the block's
//     128 bytes once, one aligned load;
//   - the high bits: the word at 128 + 32 (L >> 4) + 4 (L & 7), two lanes sharing each of the block's 16 words;
//   - the scales and the block's scale: byte and half loads inside the block's last 32-byte sector;
//   - a block is 210 bytes, so every other block of a row starts two bytes past a word boundary: there the lane loads
//     the aligned word that holds the top two bytes of its field and takes the bottom two from its neighbour's word by
//     one shift of the sub-group (the lane above for the nibbles, the lane below for the high bits), the lanes at the
//     ends of the pattern loading that word themselves.  A 32-bit load off its alignment is not an option on this card.
//   - the signed values come as the twin's form for the cards without dp4a makes them, (q + 0x60) ^ 0x80 a byte: the
//     same integers as the saturating subtract of 32, two operations in place of the helper's per-byte conversion (the
//     helper kept the kernel at 1.26x the twin's, this form brings it to 1.65x);
//   - the term `sumf += d8 * (...)` is one statement in the twin and the port's flags let the compiler fuse it: the
//     kernel writes the fused multiply-add itself, and the row's sum and the block's product as separate operations,
//     as the twin's are (separate multiply and add here differed in the low bits of a third of the rows).
// Measured beside the twin's kernel in one process (random blocks with the blocks' layout, 2026-12-07, one Arc Pro
// B60): the head, 154880 rows x 4096 (508 MB), 2303 us against 1376 (226 against 378 GB/s), 1.67x; 1536 x 16384,
// 208 against 116, 1.79x; 8192 x 4096 and 4096 x 12288, 1.79x each.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>

#define GGML_COMMON_DECL_SYCL
#include "ggml-common.h"

#include "maya/kernels/glm_fast.hpp"
#include "maya/sycl_math.hpp"
#include "maya/sycl_mv_q6.hpp"
#include "maya/sycl_q6_row.hpp"
#include "maya/sycl_queue.hpp"

namespace maya_sycl_mv {
namespace gf = maya::kernels::glmf;
namespace gp = maya::gpuport;
namespace q6 = maya::gpuport::q6;

constexpr int kWarps = 8;

struct Job {
    const uint8_t* w;
    const uint8_t* xq;
    float* y;
    const float* bias;
    float alpha;
    int n_in, n_out;
};
struct Batch {
    Job j[gf::kMaxMvJobs];
    int blk_end[gf::kMaxMvJobs];
    const int* skip;
    int n;
};

__dpct_inline__ float mv_out(float alpha, float s, float bias) {
    return gp::fadd_rn(gp::fmul_rn(alpha, s), bias);
}

void kernel(const Batch b) {
    if (b.skip != nullptr && *b.skip) return;
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int bid = int(it.get_group(2));
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * kWarps + int(it.get_local_id(2) >> 5), lane = int(it.get_local_id(2)) & 31;
    const uint8_t* w = b.j[ji].w;
    const uint8_t* xq = b.j[ji].xq;
    float* y = b.j[ji].y;
    const float* bias = b.j[ji].bias;
    const float alpha = b.j[ji].alpha;
    const int n_out = b.j[ji].n_out, n_in = b.j[ji].n_in;
    if (row >= n_out) return;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(n_in >> 8) * q6::kBlock);
    const float v = q6::warp_sum(q6::lane_sum(rowp, xq, n_in, lane));
    if (lane == 0) y[row] = mv_out(alpha, v, bias ? bias[row] : 0.0f);
}

template <int NT>
void kernel_nt(const Batch b) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int bid = int(it.get_group(2));
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int row = (bid - blk0) * kWarps + int(it.get_local_id(2) >> 5), lane = int(it.get_local_id(2)) & 31;
    const uint8_t* w = b.j[ji].w;
    const uint8_t* xq = b.j[ji].xq;
    float* y = b.j[ji].y;
    const float* bias = b.j[ji].bias;
    const float alpha = b.j[ji].alpha;
    const int n_out = b.j[ji].n_out, n_in = b.j[ji].n_in;
    if (row >= n_out) return;
    const uint8_t* rowp = w + (size_t)row * ((size_t)(n_in >> 8) * q6::kBlock);
    float v[NT];
    q6::lane_sum_nt<NT>(rowp, xq, n_in, lane, v);
#pragma unroll
    for (int t = 0; t < NT; ++t) v[t] = q6::warp_sum(v[t]);
    if (lane == 0) {
        const float bv = bias ? bias[row] : 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) y[(size_t)t * n_out + row] = mv_out(alpha, v[t], bv);
    }
}

bool launch(const Batch& b, int blocks, sycl::queue& q) {
    try {
        q.parallel_for(sycl::nd_range<3>(sycl::range(1, 1, size_t(blocks)) * sycl::range(1, 1, kWarps * 32),
                                         sycl::range(1, 1, kWarps * 32)),
                       [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { kernel(b); });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "glm fast: the port's one-column Q6_K kernel is not launched (%s); the twin's kernel is\n", x.what());
        return false;
    }
    return true;
}

template <int NT>
bool launch_nt_one(const Batch& b, int blocks, sycl::queue& q) {
    try {
        q.parallel_for(sycl::nd_range<3>(sycl::range(1, 1, size_t(blocks)) * sycl::range(1, 1, kWarps * 32),
                                         sycl::range(1, 1, kWarps * 32)),
                       [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { kernel_nt<NT>(b); });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "glm fast: the port's %d-row Q6_K kernel is not launched (%s); the twin's kernel is\n", NT, x.what());
        return false;
    }
    return true;
}

bool launch_nt(const Batch& b, int nt, int blocks, sycl::queue& q) {
    switch (nt) {
        case 2: return launch_nt_one<2>(b, blocks, q);
        case 3: return launch_nt_one<3>(b, blocks, q);
        case 4: return launch_nt_one<4>(b, blocks, q);
        case 5: return launch_nt_one<5>(b, blocks, q);
        case 6: return launch_nt_one<6>(b, blocks, q);
        case 7: return launch_nt_one<7>(b, blocks, q);
        case 8: return launch_nt_one<8>(b, blocks, q);
        default: return false;
    }
}

static int mv_q6_asked() {
    static const int asked = [] {
        const char* e = getenv("MAYA_SYCL_MV_Q6");
        return e == nullptr ? 1 : atoi(e);
    }();
    return asked;
}

template <int Take>
static bool take(const gf::MvJob* jobs, int n, bool* done, const int* skip, const void* stream) {
    if (n <= 0 || n > gf::kMaxMvJobs) return false;
    Batch b = {};
    int taken[gf::kMaxMvJobs], m = 0, blocks = 0;
    for (int i = 0; i < n; ++i) {
        const gf::MvJob& J = jobs[i];
        if (done[i] || J.type != 14 || J.ncol != 1 || J.xq == nullptr || J.n_in <= 0 || (J.n_in & 255) != 0 || J.n_out <= 0)
            continue;
        b.j[m] = Job{(const uint8_t*)J.w, (const uint8_t*)J.xq, J.y, J.bias, J.alpha, J.n_in, J.n_out};
        blocks += (J.n_out + kWarps - 1) / kWarps;
        b.blk_end[m] = blocks;
        taken[m] = i;
        ++m;
    }
    if (m == 0) return false;
    b.skip = skip;
    b.n = m;
    sycl::queue& q = *gp::q_of(stream);
    if (!launch(b, blocks, q)) return false;
    for (int i = 0; i < m; ++i) done[taken[i]] = true;
    static bool said = false;
    if (Take && !said) {
        said = true;
        std::fprintf(stderr, "glm fast: the one-column Q6_K mat-vecs run the port's coalesced kernel (native/mv_q6.cpp)\n");
    }
    return true;
}

template <int Take>
static bool take_nt(const gf::MvJob* jobs, int n, int nt, bool* done, const void* stream) {
    if (n <= 0 || n > gf::kMaxMvJobs || nt < 2 || nt > 8) return false;
    Batch b = {};
    int taken[gf::kMaxMvJobs], m = 0, blocks = 0;
    for (int i = 0; i < n; ++i) {
        const gf::MvJob& J = jobs[i];
        if (done[i] || J.type != 14 || J.ncol != 1 || J.xq == nullptr || J.n_in <= 0 || (J.n_in & 255) != 0 || J.n_out <= 0)
            continue;
        b.j[m] = Job{(const uint8_t*)J.w, (const uint8_t*)J.xq, J.y, J.bias, J.alpha, J.n_in, J.n_out};
        blocks += (J.n_out + kWarps - 1) / kWarps;
        b.blk_end[m] = blocks;
        taken[m] = i;
        ++m;
    }
    if (m == 0) return false;
    b.skip = nullptr;
    b.n = m;
    sycl::queue& q = *gp::q_of(stream);
    if (!launch_nt(b, nt, blocks, q)) return false;
    for (int i = 0; i < m; ++i) done[taken[i]] = true;
    static bool said = false;
    if (Take && !said) {
        said = true;
        std::fprintf(stderr, "glm fast: the multi-row Q6_K mat-vecs run the port's coalesced kernel (native/mv_q6.cpp)\n");
    }
    return true;
}
}

namespace maya::gpuport {
bool mv_q6_forced(const kernels::glmf::MvJob* jobs, int n, bool* done, const int* skip, const void* stream) {
    return maya_sycl_mv::take<0>(jobs, n, done, skip, stream);
}
bool mv_q6(const kernels::glmf::MvJob* jobs, int n, bool* done, const int* skip, const void* stream) {
    return maya_sycl_mv::mv_q6_asked() ? maya_sycl_mv::take<1>(jobs, n, done, skip, stream) : false;
}
bool mv_q6_nt_forced(const kernels::glmf::MvJob* jobs, int n, int nt, bool* done, const void* stream) {
    return maya_sycl_mv::take_nt<0>(jobs, n, nt, done, stream);
}
bool mv_q6_nt(const kernels::glmf::MvJob* jobs, int n, int nt, bool* done, const void* stream) {
    return maya_sycl_mv::mv_q6_asked() ? maya_sycl_mv::take_nt<1>(jobs, n, nt, done, stream) : false;
}
}
