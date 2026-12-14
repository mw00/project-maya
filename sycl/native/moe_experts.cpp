// sycl/native/moe_experts.cpp - glm_fast's moe_gate_up and moe_down for the experts a decode token reads from the card
// itself (IQ2_S gate and up rows, IQ3_XXS and IQ3_S down rows), the sign bits applied by a table and every warp of the
// down kernel at work, in place of the twin's kernels for the calls the door takes (sycl_moe.hpp).
//
// Why.  A decode token of Maya-M on two B60s keeps about three of the eight experts it plans for a layer in the lead
// card's pool, and the twin's two kernels spend about 310 us a layer on them, 86 GB/s where the card reads 420.  Timed
// alone with the engine's shapes (2026-12-07, one Arc Pro B60, the twin's kernels copied beside these): gate and up at
// three experts 154 us, down 144; with the sign arithmetic taken out of the same kernels 79 and 81, with the codebook
// lookups taken out no change.  The signs are the cause: every byte of a codebook value gets its sign through dpct's
// byte-wise compare and subtract, several instructions for every four weights.  The down kernel loses more on top: a
// warp is one expert slot, so with three of eight slots resident five warps in eight stand at the barrier.  These
// kernels, the twin's bits: at three experts gate and up 120 to 141 us and down 69, at eight 255 and 178, the shared
// expert fused into the gate/up launch.
//
// What the kernels do.
//   - The lane keeps the twin's slice (a 32-weight part of each of its rows, the parts ascending) and its sums in the
//     twin's order, so the output is the twin's bit for bit (sycl/tests/moe_parity.cpp).
//   - The signs are not computed.  dpct's byte-wise helpers cost the twin several instructions for every four weights;
//     here a signed codebook value is (g ^ 0xFF) + 0x01 a byte, and the mask is read, not built: IQ2_S's and IQ3_S's
//     sign byte names its two masks in a 256-entry table (both at once, one read), IQ3_XXS's sign nibble is folded into
//     a 16 KB table the work-group builds from ggml's own (a code byte and a nibble are 12 bits), so its dots read
//     nothing for the signs.  A kernel's time follows the count of its reads from local memory, their width mattering
//     little: at three experts, the weights' reads the same in each, 16 reads a lane-iteration's four rows came to
//     79 us, 32 to 121, 48 to 145 (measured).  So a dot makes two reads a code byte where it can.
//   - The index and sign bytes are read in halves: every second block starts two bytes past a word boundary (a block is
//     82, 98 or 110 bytes), and the half of a warp whose blocks do must not take another path than the rest - both paths
//     would run, each with half the lanes (measured: the kernels half as fast).  The tables are read in local memory:
//     the same 16-entry mask table in device memory made the kernels slower than the twin's.
//   - The down kernel's warp takes four output rows for every expert of the plan in turn and adds each share as it goes:
//     the twin's sum over the slots in the slots' order, a slot that holds nothing adding its zero there as here.
//   - The shared expert's down rows, which ride the gate/up launch, are read as the port's Q6_K kernel reads a row
//     (sycl_q6_row.hpp): the twin's sums in the twin's order, at that kernel's rate.
//   - The launches are plain: neither kernel needs more than a work-group's barrier, so neither asks for a launch
//     property.  The twin's launcher carries the cooperative one and its kernel does not use it: on a B60 the twin's
//     two kernels give the same bits launched either way.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

#define GGML_COMMON_DECL_SYCL
#define GGML_COMMON_IMPL_SYCL
#include "ggml-common.h"

#include "maya/kernels/glm_fast.hpp"
#include "maya/sycl_math.hpp"
#include "maya/sycl_moe.hpp"
#include "maya/sycl_q6_row.hpp"
#include "maya/sycl_queue.hpp"

namespace maya_sycl_moe {
namespace gf = maya::kernels::glmf;
namespace gp = maya::gpuport;
namespace q6 = maya::gpuport::q6;

using q6::h2f;
using q6::warp_sum;

constexpr int kMaxK = 8;
constexpr int kGuThreads = 512;   // 16 warps: 2 gate and 2 up rows each, 32 h values a work-group (the twin's)
constexpr int kDnThreads = 256;   // 8 warps: 4 output rows each, every expert of the plan in turn

__dpct_inline__ float warp_max(float v) {
    const auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}

// glm_fast's q8_1_store_warp, as it is.
__dpct_inline__ void q8_1_store_warp(float v, block_q8_1* dst, int lane) {
    const float amax = warp_max(sycl::fabs(v));
    const float sum = warp_sum(v);
    const float d = sycl::fmin(amax / 127.0f, 65504.0f);
    const int8_t q = amax == 0.0f
                         ? 0
                         : (int8_t)sycl::fmax(
                               -127.0f, sycl::fmin(127.0f, sycl::round(v / d)));
    dst->qs[lane] = q;
    if (lane == 0) dst->ds =
        sycl::half2(d, sycl::fmax(-65504.0f, sycl::fmin(65504.0f, sum)));
}

// The tables a work-group stages, and what follows from a type's codebook:
//   IQ2_S: a 32-weight part holds four code bytes and a byte of high bits; a code byte and two high bits name eight
//          values of iq2s_grid.  The codebook stays as it is (2048 words) and the sign byte's two masks follow it:
//          masks[256], the 0xFF bytes of its low nibble and of its high nibble.  A dot makes two reads a code byte.
//   IQ3_XXS: a code byte names four values of iq3xxs_grid; a code byte and a sign nibble together are 12 bits, so the
//          work-group builds sgn[4096]: the four values with the sign folded in.  A dot makes two reads a code byte, and
//          none for the signs.
//   IQ3_S: as IQ2_S: its codebook (512 words), then the masks.
template <int T>
constexpr int code_words() {
    return T == 22 ? 2048 : T == 21 ? 512 : 256;
}
template <int T>
constexpr int sign_words() {
    return T == 18 ? 4096 : 512;
}
constexpr int kMasks = 16;

// Four signed values: with the sign set, (g ^ 0xFF) + 0x01; without it, g (the codebook's bytes are never zero, so no
// carry crosses a byte).
__dpct_inline__ uint32_t signed4(uint32_t g, uint32_t mask) {
    return (g ^ mask) + (mask & 0x01010101u);
}

template <int T>
__dpct_inline__ uint32_t* stage(const sycl::nd_item<3>& it) {
    constexpr int cw = code_words<T>(), sw = sign_words<T>(), words = cw + sw + kMasks;
    uint32_t* mem = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[words]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int lid = int(it.get_local_id(2)), nthreads = int(it.get_local_range(2));
    uint32_t* mm = mem + cw + sw;
    const uint32_t* src = T == 22 ? (const uint32_t*)iq2s_grid : T == 21 ? iq3s_grid : iq3xxs_grid;
    for (int e = lid; e < cw; e += nthreads) mem[e] = src[e];
    if (lid < 16) {
        uint32_t m = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            if ((lid >> i) & 1) m |= 0xFFu << (8 * i);
        mm[lid] = m;
    }
    it.barrier();
    for (int e = lid; e < sw; e += nthreads) {
        if (T == 18)
            mem[cw + e] = signed4(mem[e & 255], mm[e >> 8]);
        else   // word 2n: the 0xFF bytes of sign byte n's low nibble; word 2n + 1: of its high nibble
            mem[cw + e] = (e & 1) ? mm[e >> 5] : mm[(e >> 1) & 15];
    }
    it.barrier();
    return mem;
}

// The activation half of a dot, loaded once and reused across the rows: one q8_1 block (glm_fast's XV).
struct XV {
    int u[8];
    float d, s;
};
__dpct_inline__ XV load_xv(const block_q8_1* xb) {
    XV v;
    const int* q = (const int*)xb->qs;
#pragma unroll
    for (int i = 0; i < 8; ++i) v.u[i] = q[i];
    const sycl::float2 ds = xb->ds.convert<float, sycl::rounding_mode::automatic>();
    v.d = ds.x();
    v.s = ds.y();
    return v;
}

__dpct_inline__ uint32_t pair(const uint8_t* p) {
    return uint32_t(*(const uint16_t*)p) | uint32_t(*(const uint16_t*)(p + 2)) << 16;
}
// Byte e (0 to 7) of two words.
__dpct_inline__ uint32_t byte8(uint32_t q0, uint32_t q1, int e) {
    return ((e < 4 ? q0 : q1) >> (8 * (e & 3))) & 0xFFu;
}

// ---- gate and up rows: IQ2_S (type 22).  A block is 82 bytes: a half, 32 index bytes, 32 sign bytes, 8 high bits,
// 8 scales; a 32-weight part takes four index bytes, four sign bytes, one high byte and one scale byte.
__dpct_inline__ float dw_iq2_s(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* mem) {
    const uint8_t* b = row + (size_t)kbx * sizeof(block_iq2_s);
    const int ki = iqs >> 1;
    const uint32_t q4 = pair(b + 2 + 4 * ki), sg4 = pair(b + 34 + 4 * ki);
    const int qh = b[66 + ki], sc = b[74 + ki];
    const uint32_t* tab = mem, *masks = mem + 2048;
    int s0 = 0, s1 = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const sycl::uint2 g = ((const sycl::uint2*)tab)[((q4 >> (8 * j)) & 0xFFu) | uint32_t((qh << (8 - 2 * j)) & 0x300)];   // eight bytes an entry
        const sycl::uint2 m = *(const sycl::uint2*)(masks + 2 * ((sg4 >> (8 * j)) & 0xFFu));
        const int gl = int(signed4(g.x(), m.x())), gh = int(signed4(g.y(), m.y()));
        if (j < 2) {
            s0 = dpct::dp4a(gl, x.u[2 * j], s0);
            s0 = dpct::dp4a(gh, x.u[2 * j + 1], s0);
        } else {
            s1 = dpct::dp4a(gl, x.u[2 * j], s1);
            s1 = dpct::dp4a(gh, x.u[2 * j + 1], s1);
        }
    }
    const int sumi = (s0 * (sc & 0x0F) + s1 * (sc >> 4) + (s0 + s1) / 2) / 4;
    return h2f(*(const uint16_t*)b) * x.d * sumi;
}

// ---- down rows: IQ3_XXS (type 18).  A block is 98 bytes: a half, 64 index bytes (eight a 32-weight part), 32 bytes
// of signs and scales (four a part: seven sign bits and a parity bit for each of four groups, the scale in the top
// four bits).
__dpct_inline__ float dw_iq3_xxs(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* mem) {
    const uint8_t* b = row + (size_t)kbx * sizeof(block_iq3_xxs);
    const int ki = iqs >> 1;
    const uint32_t q0 = pair(b + 2 + 8 * ki), q1 = pair(b + 6 + 8 * ki), aux = pair(b + 66 + 4 * ki);
    const uint32_t* sgn = mem + 256;   // the codebook's 256 words, then the signed table
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t idx7 = (aux >> (7 * j)) & 0x7Fu;
        const uint32_t sg = idx7 | ((sycl::popcount(idx7) & 1u) << 7);   // glm_fast's unpack_ksigns: the eighth sign is the parity
        sumi = dpct::dp4a(int(sgn[byte8(q0, q1, 2 * j) | ((sg & 15u) << 8)]), x.u[2 * j], sumi);
        sumi = dpct::dp4a(int(sgn[byte8(q0, q1, 2 * j + 1) | ((sg & 0xF0u) << 4)]), x.u[2 * j + 1], sumi);
    }
    const int ls = aux >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    return h2f(*(const uint16_t*)b) * x.d * sumi;
}

// ---- down rows: IQ3_S (type 21).  A block is 110 bytes: a half, 64 index bytes, 8 high bits, 32 sign bytes, 4 scale
// bytes (a 4-bit scale a part).
__dpct_inline__ float dw_iq3_s(const uint8_t* row, int kbx, int iqs, const XV& x, const uint32_t* mem) {
    const uint8_t* b = row + (size_t)kbx * sizeof(block_iq3_s);
    const int ki = iqs >> 1;
    const uint32_t q0 = pair(b + 2 + 8 * ki), q1 = pair(b + 6 + 8 * ki), sg4 = pair(b + 74 + 4 * ki);
    const int qh = b[66 + ki], sc = b[106 + (ki >> 1)];
    const uint32_t* tab = mem, *masks = mem + 512;
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t g0 = tab[byte8(q0, q1, 2 * j) | uint32_t((qh << (8 - 2 * j)) & 0x100)];
        const uint32_t g1 = tab[byte8(q0, q1, 2 * j + 1) | uint32_t((qh << (7 - 2 * j)) & 0x100)];
        const sycl::uint2 m = *(const sycl::uint2*)(masks + 2 * ((sg4 >> (8 * j)) & 0xFFu));
        sumi = dpct::dp4a(int(signed4(g0, m.x())), x.u[2 * j], sumi);
        sumi = dpct::dp4a(int(signed4(g1, m.y())), x.u[2 * j + 1], sumi);
    }
    sumi *= 1 + 2 * ((sc >> ((iqs << 1) & 0x04)) & 0x0F);
    return h2f(*(const uint16_t*)b) * x.d * sumi;
}

// Four rows against the activation, the lane's parts ascending, as glm_fast's rows_dot: each part one product added to
// the row's sum.
template <int T>
__dpct_inline__ void dot_loop(const uint8_t* const* rows, const block_q8_1* x, int n, int lane, const uint32_t* mem, float (&acc)[4]) {
    for (int k = lane; k < n; k += 32) {
        const int kbx = k >> 3, ki = k & 7;
        const XV xv = load_xv(x + (kbx << 3) + ki);
#pragma unroll
        for (int r = 0; r < 4; ++r)
            acc[r] += T == 22 ? dw_iq2_s(rows[r], kbx, 2 * ki, xv, mem)
                     : T == 18 ? dw_iq3_xxs(rows[r], kbx, 2 * ki, xv, mem)
                               : dw_iq3_s(rows[r], kbx, 2 * ki, xv, mem);
    }
}
template <int T>
__dpct_inline__ void rows_dot4(const uint8_t* const* rows, const block_q8_1* x, int n_in, int lane, const uint32_t* mem, float (&s)[4]) {
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = 0.0f;
    dot_loop<T>(rows, x, n_in >> 5, lane, mem, acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = warp_sum(acc[r]);
}

// ---- gate and up: a work-group 32 h values of one expert (the chunk), a warp 2 gate and 2 up rows; with the shared
// expert, one more row of work-groups its down rows.
struct Gu {
    const unsigned long long* plan_ptr;
    const int* skip;
    int k, n_embd, n_ff;
    float limit;
    const block_q8_1* xq;
    block_q8_1* hq;
    const uint8_t* sh_down;
    const block_q8_1* sh_hq;
    int n_ff_sh;
    float* sh_out;
};

template <bool Shared>
void gate_up_kernel(const Gu a) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (a.skip != nullptr && *a.skip) return;
    const int ei = int(it.get_group(1)), chunk = int(it.get_group(2)),
              lane = int(it.get_local_id(2)) & 31, warp = int(it.get_local_id(2)) >> 5;
    if (Shared && ei == a.k) {
        const int n_chunks = int(it.get_group_range(2));
        const int per = (a.n_embd + n_chunks - 1) / n_chunks;
        const int r1 = sycl::min(a.n_embd, (chunk + 1) * per);
        for (int r = chunk * per + warp; r < r1; r += kGuThreads / 32) {
            const uint8_t* rowp = a.sh_down + (size_t)r * ((size_t)(a.n_ff_sh >> 8) * q6::kBlock);
            const float v = q6::warp_sum(q6::lane_sum(rowp, (const uint8_t*)a.sh_hq, a.n_ff_sh, lane));
            if (lane == 0) a.sh_out[r] = v;
        }
        return;
    }
    const unsigned long long ptr = a.plan_ptr[ei];
    if (ptr == 0ull) return;
    uint32_t* mem = stage<22>(it);
    auto& sg = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto& su = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const size_t rb = (size_t)(a.n_embd >> 8) * sizeof(block_iq2_s);
    const uint8_t* blob = (const uint8_t*)ptr;
    const int r0 = chunk * 32 + warp * 2;
    const uint8_t* rows[4] = {blob + (size_t)r0 * rb, blob + (size_t)(r0 + 1) * rb,
                              blob + ((size_t)a.n_ff + r0) * rb, blob + ((size_t)a.n_ff + r0 + 1) * rb};
    float s[4];
    rows_dot4<22>(rows, a.xq, a.n_embd, lane, mem, s);
    if (lane == 0) {
        sg[2 * warp] = s[0];
        sg[2 * warp + 1] = s[1];
        su[2 * warp] = s[2];
        su[2 * warp + 1] = s[3];
    }
    it.barrier();
    if (warp == 0) {
        const float g = sycl::fmin(sg[lane], a.limit);
        const float u = sycl::fmin(sycl::fmax(su[lane], -a.limit), a.limit);
        q8_1_store_warp((g / (1.0f + sycl::native::exp(-g))) * u, a.hq + (size_t)ei * (a.n_ff / 32) + chunk, lane);
    }
}

// ---- down: a work-group 32 output rows, a warp 4 of them for every expert of the plan in turn.
struct Dn {
    const unsigned long long* plan_ptr;
    const float* plan_w;
    const int* skip;
    const int* cpu_flag;
    const float* cpu_part;
    int k, n_embd, n_ff;
    size_t down_off;
    const block_q8_1* hq;
    const float* sh_out;
    float* out;
};

template <int T>
void down_kernel(const Dn a) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (a.skip != nullptr && *a.skip) return;
    uint32_t* mem = stage<T>(it);
    const int warp = int(it.get_local_id(2)) >> 5, lane = int(it.get_local_id(2)) & 31;
    const int r0 = (int(it.get_group(2)) * (kDnThreads / 32) + warp) * 4;
    using B = std::conditional_t<T == 18, block_iq3_xxs, block_iq3_s>;
    const size_t drb = (size_t)(a.n_ff >> 8) * sizeof(B);
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int e = 0; e < a.k; ++e) {
        const unsigned long long ptr = a.plan_ptr[e];
        float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ptr != 0ull) {
            const uint8_t* base = (const uint8_t*)ptr + a.down_off;
            const uint8_t* rows[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) rows[j] = base + (size_t)(r0 + j) * drb;
            rows_dot4<T>(rows, a.hq + (size_t)e * (a.n_ff / 32), a.n_ff, lane, mem, s);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) part[j] += a.plan_w[e] * s[j];
    }
    if (lane < 4) {
        const int j = lane, r = r0 + j;
        float m = part[j];
        if (*a.cpu_flag) m += a.cpu_part[r];
        a.out[r] = m + (a.sh_out != nullptr ? a.sh_out[r] : 0.0f);
    }
}

bool launch_gate_up(const Gu& a, int k, bool shared, sycl::queue& q) {
    const size_t gx = size_t(a.n_ff / 32), gy = size_t(k + (shared ? 1 : 0));
    const sycl::nd_range<3> nr(sycl::range<3>(1, gy, gx) * sycl::range<3>(1, 1, kGuThreads), sycl::range<3>(1, 1, kGuThreads));
    try {
        if (shared)
            q.parallel_for(nr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gate_up_kernel<true>(a); });
        else
            q.parallel_for(nr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { gate_up_kernel<false>(a); });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "glm fast: the port's expert gate/up kernel is not launched (%s); the twin's kernel is\n", x.what());
        return false;
    }
    return true;
}
template <int T>
bool launch_down(const Dn& a, sycl::queue& q) {
    const sycl::nd_range<3> nr(sycl::range<3>(1, 1, size_t(a.n_embd / 32)) * sycl::range<3>(1, 1, kDnThreads),
                               sycl::range<3>(1, 1, kDnThreads));
    try {
        q.parallel_for(nr, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { down_kernel<T>(a); });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "glm fast: the port's expert down kernel is not launched (%s); the twin's kernel is\n", x.what());
        return false;
    }
    return true;
}

template <bool Say>
static bool gate_up(int gu_type, const gf::MoeDev& d, int k, int n_embd, int n_ff, float limit, const void* xq, void* hq,
                    const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh, float* sh_out, const void* stream) {
    if (gu_type != 22 || k < 1 || k > kMaxK || n_embd <= 0 || (n_embd & 255) != 0 || n_ff <= 0 || (n_ff & 31) != 0 ||
        !xq || !hq || !d.plan_ptr)
        return false;
    const bool shared = sh_down != nullptr && sh_out != nullptr;   // the twin's `sh`
    if (shared && (sh_type != 14 || !sh_hq || n_ff_sh <= 0 || (n_ff_sh & 255) != 0)) return false;
    Gu a{d.plan_ptr,  d.skip, k, n_embd, n_ff, limit, (const block_q8_1*)xq, (block_q8_1*)hq,
         (const uint8_t*)sh_down, (const block_q8_1*)sh_hq, n_ff_sh, sh_out};
    if (!launch_gate_up(a, k, shared, *gp::q_of(stream))) return false;
    static bool said = false;
    if (Say && !said) {
        said = true;
        std::fprintf(stderr, "glm fast: the experts a token reads from its own card run the port's kernels (native/moe_experts.cpp)\n");
    }
    return true;
}
template <bool Say>
static bool down(int d_type, const gf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off, const void* hq,
                 const float* sh_out, float* out, const void* stream) {
    if ((d_type != 18 && d_type != 21) || k < 1 || k > kMaxK || n_embd <= 0 || (n_embd & 31) != 0 || n_ff <= 0 ||
        (n_ff & 255) != 0 || !hq || !out || !d.plan_ptr || !d.plan_w)
        return false;
    Dn a{d.plan_ptr,  d.plan_w, d.skip, d.cpu_flag, d.cpu_part, k, n_embd, n_ff, down_off,
         (const block_q8_1*)hq, sh_out, out};
    if (!(d_type == 18 ? launch_down<18>(a, *gp::q_of(stream)) : launch_down<21>(a, *gp::q_of(stream)))) return false;
    static bool said = false;
    if (Say && !said) {
        said = true;
        std::fprintf(stderr, "glm fast: the experts a token reads from its own card run the port's kernels (native/moe_experts.cpp)\n");
    }
    return true;
}
static int asked() {
    const char* e = getenv("MAYA_SYCL_MOE");
    return e == nullptr ? 1 : atoi(e);
}

static constexpr int kWinEnt = gf::kMaxWinTokens * 8;

static void win_group_kernel(const gf::MoeWin w) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    if (it.get_local_id(2) != 0) return;
    unsigned long long uniq[kWinEnt];
    int cnt[kWinEnt];
    int ent_g[kWinEnt];
    int ng = 0;
    for (int t = 0; t < w.T; ++t) {
        for (int i = 0; i < w.k; ++i) {
            const int e = t * 8 + i;
            const unsigned long long p = w.plan_ptr[e];
            if (p == 0ull) {
                ent_g[e] = -1;
                continue;
            }
            int g = 0;
            for (; g < ng; ++g)
                if (uniq[g] == p) break;
            if (g == ng) {
                uniq[ng] = p;
                cnt[ng] = 0;
                ++ng;
            }
            ent_g[e] = g;
            ++cnt[g];
        }
    }
    int pos = 0;
    for (int g = 0; g < ng; ++g) {
        w.grp_ptr[g] = uniq[g];
        w.grp_start[g] = pos;
        pos += cnt[g];
        cnt[g] = w.grp_start[g];
    }
    w.grp_start[ng] = pos;
    for (int t = 0; t < w.T; ++t) {
        for (int i = 0; i < w.k; ++i) {
            const int e = t * 8 + i;
            const int g = ent_g[e];
            if (g >= 0) w.grp_ent[cnt[g]++] = e;
        }
    }
    *w.n_groups = ng;
}

static void win_group_par_kernel(const gf::MoeWin w) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const auto grp = sycl::ext::oneapi::this_work_item::get_work_group<3>();
    auto& ptrs = *sycl::ext::oneapi::group_local_memory_for_overwrite<unsigned long long[kWinEnt]>(grp);
    auto& first = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[kWinEnt]>(grp);
    const int e = int(it.get_local_id(2));
    const int ne = w.T * 8;
    const unsigned long long p = (e < ne && (e & 7) < w.k) ? w.plan_ptr[e] : 0ull;
    ptrs[e] = p;
    it.barrier();
    int f = -1;
    if (p != 0ull) {
        f = e;
        for (int j = 0; j < e; ++j)
            if (ptrs[j] == p) {
                f = j;
                break;
            }
    }
    first[e] = f;
    it.barrier();
    if (f >= 0) {
        int start = 0, pos = 0;
        for (int j = 0; j < ne; ++j) start += first[j] >= 0 && first[j] < f;
        for (int j = 0; j < e; ++j) pos += first[j] == f;
        w.grp_ent[start + pos] = e;
        if (f == e) {
            int g = 0;
            for (int j = 0; j < e; ++j) g += first[j] == j;
            w.grp_ptr[g] = p;
            w.grp_start[g] = start;
        }
    }
    if (e == 0) {
        int ng = 0, tot = 0;
        for (int j = 0; j < ne; ++j) {
            ng += first[j] == j;
            tot += first[j] >= 0;
        }
        w.grp_start[ng] = tot;
        *w.n_groups = ng;
    }
}

static void win_gu_22_kernel(const gf::MoeWin w) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = int(it.get_group(1));
    if (g >= *w.n_groups) return;
    const unsigned long long ptr = w.grp_ptr[g];
    if (ptr == 0ull) return;
    uint32_t* mem = stage<22>(it);
    const auto grp = sycl::ext::oneapi::this_work_item::get_work_group<3>();
    auto& sg = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(grp);
    auto& su = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(grp);
    const int chunk = int(it.get_group(2));
    const int warp = int(it.get_local_id(2)) >> 5, lane = int(it.get_local_id(2)) & 31;
    const size_t rb = (size_t)(w.n_embd >> 8) * sizeof(block_iq2_s);
    const uint8_t* blob = (const uint8_t*)ptr;
    const int r0 = chunk * 32 + warp * 2;
    const uint8_t* rows[4] = {blob + (size_t)r0 * rb, blob + (size_t)(r0 + 1) * rb,
                              blob + ((size_t)w.n_ff + r0) * rb, blob + ((size_t)w.n_ff + r0 + 1) * rb};
    const int m0 = w.grp_start[g], m1 = w.grp_start[g + 1];
    for (int m = m0; m < m1; ++m) {
        const int ent = w.grp_ent[m];
        const int t = ent / 8;
        const auto* xq = (const block_q8_1*)((const uint8_t*)w.xq + (size_t)t * w.xq_stride);
        float s[4];
        rows_dot4<22>(rows, xq, w.n_embd, lane, mem, s);
        if (lane == 0) {
            sg[2 * warp] = s[0];
            sg[2 * warp + 1] = s[1];
            su[2 * warp] = s[2];
            su[2 * warp + 1] = s[3];
        }
        it.barrier();
        if (warp == 0) {
            const float gv = sycl::fmin(sg[lane], w.limit);
            const float uv = sycl::fmin(sycl::fmax(su[lane], -w.limit), w.limit);
            q8_1_store_warp((gv / (1.0f + sycl::native::exp(-gv))) * uv,
                            (block_q8_1*)w.hq + (size_t)ent * (w.n_ff / 32) + chunk, lane);
        }
        it.barrier();
    }
}

template <int T>
static void win_down_kernel(const gf::MoeWin w) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int g = int(it.get_group(1));
    if (g >= *w.n_groups) return;
    const unsigned long long ptr = w.grp_ptr[g];
    if (ptr == 0ull) return;
    uint32_t* mem = stage<T>(it);
    const int warp = int(it.get_local_id(2)) >> 5, lane = int(it.get_local_id(2)) & 31;
    const int r0 = (int(it.get_group(2)) * (kDnThreads / 32) + warp) * 4;
    using B = std::conditional_t<T == 18, block_iq3_xxs, block_iq3_s>;
    const size_t drb = (size_t)(w.n_ff >> 8) * sizeof(B);
    const uint8_t* base = (const uint8_t*)ptr + w.down_off;
    const uint8_t* rows[4] = {base + (size_t)(r0 + 0) * drb, base + (size_t)(r0 + 1) * drb,
                              base + (size_t)(r0 + 2) * drb, base + (size_t)(r0 + 3) * drb};
    const int m0 = w.grp_start[g], m1 = w.grp_start[g + 1];
    for (int m = m0; m < m1; ++m) {
        const int ent = w.grp_ent[m];
        float s[4];
        rows_dot4<T>(rows, (const block_q8_1*)w.hq + (size_t)ent * (w.n_ff / 32), w.n_ff, lane, mem, s);
        if (lane < 4) w.part[(size_t)ent * (size_t)w.n_embd + r0 + lane] = s[lane];
    }
}

static void win_combine_kernel(const gf::MoeWin w) {
    const auto it = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = int(it.get_group(1));
    const int j = int(it.get_group(2)) * 256 + int(it.get_local_id(2));
    if (j >= w.n_embd) return;
    float m = 0.0f;
    const int base = t * 8;
    for (int i = 0; i < w.k; ++i) {
        const int e = base + i;
        const float p = w.plan_ptr[e] != 0ull ? w.part[(size_t)e * (size_t)w.n_embd + j] : 0.0f;
        m += w.plan_w[e] * p;
    }
    if (w.cpu_flag != nullptr && w.cpu_flag[t] != 0) m += w.cpu_part[(size_t)t * (size_t)w.n_embd + j];
    w.out[(size_t)t * w.out_stride + j] = m + (w.sh_out != nullptr ? w.sh_out[(size_t)t * (size_t)w.n_embd + j] : 0.0f);
}

template <bool Say>
static bool win_experts(int gu_type, int d_type, const gf::MoeWin& w, const void* stream, bool par_group) {
    if (gu_type != 22 || (d_type != 18 && d_type != 21)) return false;
    if (w.T <= 0 || w.T > gf::kMaxWinTokens || w.k <= 0 || w.k > kMaxK) return false;
    if (w.n_embd <= 0 || (w.n_embd & 255) != 0 || w.n_ff <= 0 || (w.n_ff & 255) != 0) return false;
    if (!w.plan_ptr || !w.plan_w || !w.xq || !w.hq || !w.part || !w.out || !w.grp_ptr || !w.grp_start || !w.grp_ent ||
        !w.n_groups)
        return false;
    sycl::queue& q = *gp::q_of(stream);
    const int G = w.T * w.k;
    try {
        if (par_group) {
            const sycl::nd_range<3> nrg(sycl::range<3>(1, 1, kWinEnt), sycl::range<3>(1, 1, kWinEnt));
            q.parallel_for(nrg, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { win_group_par_kernel(w); });
        } else {
            const sycl::nd_range<3> nrg(sycl::range<3>(1, 1, 32), sycl::range<3>(1, 1, 32));
            q.parallel_for(nrg, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { win_group_kernel(w); });
        }
        const sycl::nd_range<3> nrgu(sycl::range<3>(1, size_t(G), size_t(w.n_ff / 32)) * sycl::range<3>(1, 1, kGuThreads),
                                     sycl::range<3>(1, 1, kGuThreads));
        q.parallel_for(nrgu, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { win_gu_22_kernel(w); });
        const sycl::nd_range<3> nrdn(sycl::range<3>(1, size_t(G), size_t(w.n_embd / 32)) * sycl::range<3>(1, 1, kDnThreads),
                                     sycl::range<3>(1, 1, kDnThreads));
        if (d_type == 18)
            q.parallel_for(nrdn, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { win_down_kernel<18>(w); });
        else
            q.parallel_for(nrdn, [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(32)]] { win_down_kernel<21>(w); });
        const sycl::nd_range<3> nrc(sycl::range<3>(1, size_t(w.T), size_t((w.n_embd + 255) / 256)) * sycl::range<3>(1, 1, 256),
                                    sycl::range<3>(1, 1, 256));
        q.parallel_for(nrc, [=](sycl::nd_item<3>) { win_combine_kernel(w); });
    } catch (const sycl::exception& x) {
        std::fprintf(stderr, "glm fast: the port's grouped expert kernel is not launched (%s); the twin's kernel is\n", x.what());
        return false;
    }
    static bool said = false;
    if (Say && !said) {
        said = true;
        std::fprintf(stderr, "glm fast: the grouped experts on the card run the port's kernels (native/moe_experts.cpp)\n");
    }
    return true;
}
}  // namespace maya_sycl_moe

namespace maya::gpuport {
bool moe_gate_up_forced(int gu_type, const kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                        const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh,
                        float* sh_out, const void* stream) {
    return maya_sycl_moe::gate_up<false>(gu_type, d, k, n_embd, n_ff, limit, xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, stream);
}
bool moe_gate_up(int gu_type, const kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit, const void* xq,
                 void* hq, const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh, float* sh_out,
                 const void* stream) {
    static const int a = maya_sycl_moe::asked();
    return a ? maya_sycl_moe::gate_up<true>(gu_type, d, k, n_embd, n_ff, limit, xq, hq, sh_down, sh_type, sh_hq, n_ff_sh, sh_out, stream)
             : false;
}
bool moe_down_forced(int d_type, const kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
                     const void* hq, const float* sh_out, float* out, const void* stream) {
    return maya_sycl_moe::down<false>(d_type, d, k, n_embd, n_ff, down_off, hq, sh_out, out, stream);
}
bool moe_down(int d_type, const kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off, const void* hq,
              const float* sh_out, float* out, const void* stream) {
    static const int a = maya_sycl_moe::asked();
    return a ? maya_sycl_moe::down<true>(d_type, d, k, n_embd, n_ff, down_off, hq, sh_out, out, stream) : false;
}
bool moe_win_experts_forced(int gu_type, int d_type, const kernels::glmf::MoeWin& w, const void* stream, bool par_group) {
    return maya_sycl_moe::win_experts<false>(gu_type, d_type, w, stream, par_group);
}
bool moe_win_experts(int gu_type, int d_type, const kernels::glmf::MoeWin& w, const void* stream, bool par_group) {
    static const int a = maya_sycl_moe::asked();
    return a ? maya_sycl_moe::win_experts<true>(gu_type, d_type, w, stream, par_group) : false;
}
}  // namespace maya::gpuport
