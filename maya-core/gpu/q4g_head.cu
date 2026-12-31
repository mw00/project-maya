// Project Maya - Maya-Core
//
// q4g_head.cu - the CUDA / HIP / emulation entry points and launchers of the output head's hand-off and the MTP
// block (gpu/q4k_head.h, docs/maya-core/GPU_DESIGN.md 4.11, 6.4). The SYCL twin is sycl/q4s_head.cpp.
//
//   void q4g_embed(q4g_stream_t s, const q4a_head & a);       the step's token rows and the hc copies of the residual
//   void q4g_mtp_in(q4g_stream_t s, const q4a_head & a);      the MTP block's norms and its eh_proj input rows
//   void q4g_draft_pick(q4g_stream_t s, const q4a_head & a);  the top-k of one logits row and the draft loop's stop
//   void q4g_row_top(s, logits, n_rows, n_vocab, k, ...);    the top-k lists of the verify step's logits rows
//   void q4g_head_check();                                    at context creation (rule R4): every instance the
//                                                             launchers use runs NT threads on this device
//
// The launchers check the launch before queueing anything (q4::error for a bad shape or a type without a decoder),
// queue the kernel on the stream and check the last error (Q4G_CHECK). The grids come from the record's capacity, not
// its live sizes, so a captured graph replays with only the record's bytes changed (6.3).

#include "q4k_head.h"

#include <algorithm>
#include <string>

// the work-group sizes of the three launches (rule R4: the launchers launch exactly NT threads)
constexpr int q4g_embed_nt      = 64;
constexpr int q4g_embed_raw_nt  = 128;
constexpr int q4g_mtp_in_nt     = 128;
constexpr int q4g_draft_pick_nt    = 512;
constexpr int q4g_draft_pick_p1_nt = 512;
constexpr int q4g_draft_pick_p1_nb = 64;
constexpr int q4g_draft_pick_p2_nt = 256;
constexpr int q4g_row_top_p1_nt    = 512;
constexpr int q4g_row_top_p2_nt    = 512;

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 1) q4k_embed_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_embed<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_embed_raw_entry(const uint8_t * raw, uint64_t row_bytes, int32_t T, int32_t n_embd, int32_t hc, float * res) {
    q4k_embed_raw<NT, TYPE>(q4_item(), raw, row_bytes, T, n_embd, hc, res);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mtp_in_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mtp_in<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_draft_pick_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_draft_pick<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_draft_pick_p1_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_draft_pick_p1<NT>(q4_item(), lds, a);
}

template <int NT, int NB> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_draft_pick_p2_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_draft_pick_p2<NT, NB>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_row_top_p1_entry(const float * logits, int32_t n_vocab, int32_t k,
                                                          q4a_top * scratch) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_row_top_p1<NT>(q4_item(), lds, logits, n_vocab, k, scratch);
}

template <int NT, int NB>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_row_top_p2_entry(int32_t k, const q4a_top * scratch, q4a_top * out) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_row_top_p2<NT, NB>(q4_item(), lds, k, scratch, out);
}

void q4g_embed(q4g_stream_t s, const q4a_head & a) {
    q4a_check_embed(a);
    // T is not read here: the record may reside in device memory (q4a_common.h: live sizes are read on the device),
    // and q4k_embed returns for every work-group past the live inputs - the grid is the record's capacity.
    // Without a table on the device the record carries the rows and nothing is decoded; the F32 instance then only
    // copies (q4k_embed reads the record's flags first), so a type without a decoder is no refusal here.
    int            qk   = 0, bytes = 0;
    const uint32_t type = q4d_block_of(a.embd.type, qk, bytes) ? a.embd.type : (uint32_t) q4::T_F32;
    void (*k)(const q4a_head) = nullptr;
    switch (type) {
#define Q4_CASE(T)                              \
    case q4::T_##T:                             \
        k = &q4k_embed_entry<q4g_embed_nt, q4::T_##T>; \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_embed: no decoder for type " + std::to_string(a.embd.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) (a.seq.T_cap > 0 ? a.seq.T_cap : 1), 1u, 1u), dim3((unsigned) q4g_embed_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_embed_raw_supported(uint32_t type) {
    int qk = 0, bytes = 0;
    return q4d_block_of(type, qk, bytes) && type != q4::T_F32;
}

bool q4g_embed_raw(q4g_stream_t s, const uint8_t * raw, uint32_t type, uint64_t row_bytes, int32_t T, int32_t n_embd,
                   int32_t hc, float * res) {
    if (raw == nullptr || res == nullptr || T <= 0 || n_embd <= 0 || hc <= 0 || !q4g_embed_raw_supported(type)) {
        return false;
    }
    void (*k)(const uint8_t *, uint64_t, int32_t, int32_t, int32_t, float *) = nullptr;
    switch (type) {
#define Q4_CASE(T)                                               \
    case q4::T_##T:                                              \
        k = &q4k_embed_raw_entry<q4g_embed_raw_nt, q4::T_##T>;   \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            return false;
    }
    Q4_LAUNCH(k, dim3((unsigned) T, 1u, 1u), dim3((unsigned) q4g_embed_raw_nt), 0, s, raw, row_bytes, T, n_embd, hc,
              res);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
}

void q4g_mtp_in(q4g_stream_t s, const q4a_head & a) {
    q4a_check_mtp_in(a);
    // T as q4g_embed: the record may reside in device memory; work-groups past T * hc return themselves on the device.
    void (*k)(const q4a_head) = &q4k_mtp_in_entry<q4g_mtp_in_nt>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.seq.T_cap > 0 ? a.seq.T_cap : 1) * a.hc), 1u, 1u),
              dim3((unsigned) q4g_mtp_in_nt), (size_t) Q4_RED_FLOATS(q4g_mtp_in_nt) * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_draft_pick(q4g_stream_t s, const q4a_head & a) {
    q4a_check_draft_pick(a);
    if (a.scratch != nullptr && a.n_vocab >= 4096) {
        void (*k1)(const q4a_head) = &q4k_draft_pick_p1_entry<q4g_draft_pick_p1_nt>;
        Q4_LAUNCH(k1, dim3((unsigned) q4g_draft_pick_p1_nb, 1u, 1u), dim3((unsigned) q4g_draft_pick_p1_nt),
                  q4k_draft_pick_p1_lds_bytes(q4g_draft_pick_p1_nt), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        void (*k2)(const q4a_head) = &q4k_draft_pick_p2_entry<q4g_draft_pick_p2_nt, q4g_draft_pick_p1_nb>;
        Q4_LAUNCH(k2, dim3(1u, 1u, 1u), dim3((unsigned) q4g_draft_pick_p2_nt),
                  q4k_draft_pick_p2_lds_bytes(q4g_draft_pick_p2_nt), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    void (*k)(const q4a_head) = &q4k_draft_pick_entry<q4g_draft_pick_nt>;
    Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4g_draft_pick_nt), q4k_draft_pick_lds_bytes(q4g_draft_pick_nt),
              s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_row_top(q4g_stream_t s, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                 void * out_dev) {
    if (logits == nullptr || scratch == nullptr || out_dev == nullptr || n_rows < 1 || n_vocab < 1 || k < 1 ||
        k > Q4A_ROW_K) {
        throw q4::error("row_top: bad launch (rows " + std::to_string(n_rows) + ", n_vocab " +
                        std::to_string(n_vocab) + ", k " + std::to_string(k) + ")");
    }
    q4a_top * sc  = static_cast<q4a_top *>(scratch);
    q4a_top * out = static_cast<q4a_top *>(out_dev);
    void (*k1)(const float *, int32_t, int32_t, q4a_top *) = &q4k_row_top_p1_entry<q4g_row_top_p1_nt>;
    Q4_LAUNCH(k1, dim3((unsigned) Q4A_ROW_NB, (unsigned) n_rows, 1u), dim3((unsigned) q4g_row_top_p1_nt),
              q4k_row_top_p1_lds_bytes(q4g_row_top_p1_nt), s, logits, n_vocab, k, sc);
    Q4G_CHECK(Q4G(GetLastError)());
    void (*k2)(int32_t, const q4a_top *, q4a_top *) = &q4k_row_top_p2_entry<q4g_row_top_p2_nt, Q4A_ROW_NB>;
    Q4_LAUNCH(k2, dim3((unsigned) n_rows, 1u, 1u), dim3((unsigned) q4g_row_top_p2_nt),
              q4k_row_top_p2_lds_bytes(q4g_row_top_p2_nt), s, k, (const q4a_top *) sc, out);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_head_check() {
#define Q4_CASE(T)                                                                                         \
    q4g_check_kernel(&q4k_embed_entry<q4g_embed_nt, q4::T_##T>, q4g_embed_nt, "q4k_embed<" #T ">");        \
    q4g_check_kernel(&q4k_embed_raw_entry<q4g_embed_raw_nt, q4::T_##T>, q4g_embed_raw_nt,                  \
                     "q4k_embed_raw<" #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_mtp_in_entry<q4g_mtp_in_nt>, q4g_mtp_in_nt, "q4k_mtp_in");
    q4g_check_kernel(&q4k_draft_pick_entry<q4g_draft_pick_nt>, q4g_draft_pick_nt, "q4k_draft_pick");
    q4g_check_kernel(&q4k_draft_pick_p1_entry<q4g_draft_pick_p1_nt>, q4g_draft_pick_p1_nt, "q4k_draft_pick_p1");
    q4g_check_kernel(&q4k_draft_pick_p2_entry<q4g_draft_pick_p2_nt, q4g_draft_pick_p1_nb>, q4g_draft_pick_p2_nt,
                     "q4k_draft_pick_p2");
    q4g_check_kernel(&q4k_row_top_p1_entry<q4g_row_top_p1_nt>, q4g_row_top_p1_nt, "q4k_row_top_p1");
    q4g_check_kernel(&q4k_row_top_p2_entry<q4g_row_top_p2_nt, Q4A_ROW_NB>, q4g_row_top_p2_nt, "q4k_row_top_p2");
}

#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
namespace {

struct q4_am_slot {
    float    v;
    int32_t  i;
    uint32_t bad;
    uint32_t pad;
};

constexpr int q4g_am_cap = 64;   // scratch slots per row reserved by the backend
constexpr int q4g_am_nt  = 256;

__global__ void Q4_LAUNCH_BOUNDS(q4g_am_nt)
    q4g_argmax_p1(const float * __restrict__ logits, int32_t n_vocab, q4_am_slot * __restrict__ scratch) {
    const int32_t row = (int32_t) blockIdx.y;
    const int32_t blk = (int32_t) blockIdx.x;
    const int32_t tid = (int32_t) threadIdx.x;
    const float * r   = logits + (int64_t) row * (int64_t) n_vocab;

    float    bv  = 0.0f;
    int32_t  bi  = -1;
    uint32_t bad = 0u;
    const int32_t stride = (int32_t) gridDim.x * q4g_am_nt;
    for (int32_t j = blk * q4g_am_nt + tid; j < n_vocab; j += stride) {
        const float    v    = r[j];
        const uint32_t bits = q4_as_u32(v);
        if ((bits & 0x7f800000u) == 0x7f800000u) {
            bad = 1u;
        } else if (bi < 0 || v > bv || (v == bv && j < bi)) {
            bv = v;
            bi = j;
        }
    }

    __shared__ float    sv[q4g_am_nt];
    __shared__ int32_t  si[q4g_am_nt];
    __shared__ uint32_t sb[q4g_am_nt];
    sv[tid] = bv;
    si[tid] = bi;
    sb[tid] = bad;
    __syncthreads();

    for (int off = q4g_am_nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float    ov = sv[tid + off];
            const int32_t  oi = si[tid + off];
            const uint32_t ob = sb[tid + off];
            sb[tid] |= ob;
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        scratch[(size_t) row * q4g_am_cap + (size_t) blk] = q4_am_slot{sv[0], si[0], sb[0], 0u};
    }
}

__global__ void Q4_LAUNCH_BOUNDS(q4g_am_cap)
    q4g_argmax_p2(const q4_am_slot * __restrict__ scratch, int32_t nb, int32_t * __restrict__ out_dev) {
    const int32_t row = (int32_t) blockIdx.x;
    const int32_t tid = (int32_t) threadIdx.x;
    const q4_am_slot sl = tid < nb ? scratch[(size_t) row * q4g_am_cap + (size_t) tid] : q4_am_slot{0, -1, 0, 0};

    __shared__ float    sv[q4g_am_cap];
    __shared__ int32_t  si[q4g_am_cap];
    __shared__ uint32_t sb[q4g_am_cap];
    sv[tid] = sl.v;
    si[tid] = sl.i;
    sb[tid] = sl.bad;
    __syncthreads();

    for (int off = q4g_am_cap >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float    ov = sv[tid + off];
            const int32_t  oi = si[tid + off];
            const uint32_t ob = sb[tid + off];
            sb[tid] |= ob;
            if (oi >= 0 && (si[tid] < 0 || ov > sv[tid] || (ov == sv[tid] && oi < si[tid]))) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_dev[row] = (sb[0] != 0u) ? -1 : si[0];
    }
}

}  // namespace

void q4g_argmax_rows(q4g_stream_t s, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev, int n_cu) {
    if (n_rows <= 0 || n_vocab <= 0 || logits == nullptr || scratch == nullptr || out_dev == nullptr) {
        return;
    }
    auto *    sc = static_cast<q4_am_slot *>(scratch);
    const int gx = std::min(q4g_am_cap, 1 + (n_vocab - 1) / q4g_am_nt);
    const int nb = n_cu > 0 ? std::min(gx, 2 * n_cu) : gx;
    Q4_LAUNCH(q4g_argmax_p1, dim3((unsigned) nb, (unsigned) n_rows, 1u),
              dim3((unsigned) q4g_am_nt), 0, s, logits, n_vocab, sc);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4_LAUNCH(q4g_argmax_p2, dim3((unsigned) n_rows, 1u, 1u), dim3((unsigned) q4g_am_cap), 0, s, sc, nb, out_dev);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif
