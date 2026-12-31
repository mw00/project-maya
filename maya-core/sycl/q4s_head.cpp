// Project Maya - Maya-Core
//
// q4s_head.cpp - the SYCL launchers of the output head's hand-off and the MTP block (gpu/q4k_head.h,
// docs/maya-core/GPU_DESIGN.md 4.11, 6.4): the same bodies as gpu/q4g_head.cu, under icpx -fsycl.
//
//   void q4s_embed(sycl::queue & q, const q4a_head & a);       the step's token rows and the hc copies of the residual
//   void q4s_mtp_in(sycl::queue & q, const q4a_head & a);      the MTP block's norms and its eh_proj input rows
//   void q4s_draft_pick(sycl::queue & q, const q4a_head & a);  the top-k of one logits row and the draft loop's stop
//   void q4s_head_check(sycl::queue & q);                      at context creation (rule R4): every instance the
//                                                              launchers use runs NT items on this device
//
// The kernels are submitted to q (asynchronous, in order); a bad shape or a type without a decoder throws q4::error
// before anything is submitted. Every kernel carries Q4S_KERNEL(NT) (the sub-group width, the work-group size, no
// optional aspect), and the grids come from the record's capacity, so a captured graph replays with only the record's
// bytes changed (6.3).

#include "../gpu/q4k_head.h"

#include <string>

namespace {

// the work-group sizes of the three launches (rule R4: the launchers launch exactly NT items)
constexpr int q4s_embed_nt      = 64;
constexpr int q4s_mtp_in_nt     = 128;
constexpr int q4s_draft_pick_nt    = 512;
constexpr int q4s_draft_pick_p1_nt = 512;
constexpr int q4s_draft_pick_p1_nb = 64;
constexpr int q4s_draft_pick_p2_nt = 256;
constexpr int q4s_row_top_p1_nt    = 512;
constexpr int q4s_row_top_p2_nt    = 512;

}  // namespace

// the kernels' names: q4s_head_check looks them up
template <int NT, uint32_t TYPE> class q4s_k_embed;
template <int NT> class q4s_k_mtp_in;
template <int NT> class q4s_k_draft_pick;
template <int NT> class q4s_k_draft_pick_p1;
template <int NT, int NB> class q4s_k_draft_pick_p2;
template <int NT> class q4s_k_row_top_p1;
template <int NT, int NB> class q4s_k_row_top_p2;
class q4s_k_argmax_p1;
class q4s_k_argmax_p2;

namespace {

struct q4s_am_slot {
    float    v;
    int32_t  i;
    uint32_t bad;
    uint32_t pad;
};

constexpr int q4s_am_nb = 64;
constexpr int q4s_am_nt = 256;

template <int NT, uint32_t TYPE> void q4s_embed_t(sycl::queue & q, const q4a_head & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_embed<NT, TYPE>>(q4s_range((size_t) (a.seq.T_cap > 0 ? a.seq.T_cap : 1), 1, 1, NT),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                  q4k_embed<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                              });
    });
}

template <int NT> void q4s_mtp_in_t(sycl::queue & q, const q4a_head & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) Q4_RED_FLOATS(NT) * sizeof(float)), h);
        h.parallel_for<q4s_k_mtp_in<NT>>(
            q4s_range((size_t) ((a.seq.T_cap > 0 ? a.seq.T_cap : 1) * a.hc), 1, 1, NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_mtp_in<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT> void q4s_draft_pick_t(sycl::queue & q, const q4a_head & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_draft_pick_lds_bytes(NT)), h);
        h.parallel_for<q4s_k_draft_pick<NT>>(q4s_range(1, 1, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_draft_pick<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

template <int NT> void q4s_draft_pick_p1_t(sycl::queue & q, const q4a_head & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_draft_pick_p1_lds_bytes(NT)), h);
        h.parallel_for<q4s_k_draft_pick_p1<NT>>(q4s_range((size_t) q4s_draft_pick_p1_nb, 1, 1, NT),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                    q4k_draft_pick_p1<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}

template <int NT, int NB> void q4s_draft_pick_p2_t(sycl::queue & q, const q4a_head & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_draft_pick_p2_lds_bytes(NT)), h);
        h.parallel_for<q4s_k_draft_pick_p2<NT, NB>>(q4s_range(1, 1, 1, NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
            q4k_draft_pick_p2<NT, NB>(q4_item(ndi), q4s_lds_ptr(lds), a);
        });
    });
}

}  // namespace

void q4s_embed(sycl::queue & q, const q4a_head & a) {
    q4a_check_embed(a);
    // T is not read here: the record is device memory on a GPU (q4a_common.h: the live sizes are read on the device),
    // and the kernel returns for every work-group past the live inputs - the grid is the record's capacity.
    // Without a table on the device the record carries the rows and nothing is decoded; the F32 instance then only
    // copies (q4k_embed reads the record's flags first), so a type without a decoder is no refusal here.
    int            qk   = 0, bytes = 0;
    const uint32_t type = q4d_block_of(a.embd.type, qk, bytes) ? a.embd.type : (uint32_t) q4::T_F32;
    switch (type) {
#define Q4_CASE(T)                          \
    case q4::T_##T:                         \
        q4s_embed_t<q4s_embed_nt, q4::T_##T>(q, a); \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_embed: no decoder for type " + std::to_string(a.embd.type));
    }
}

void q4s_mtp_in(sycl::queue & q, const q4a_head & a) {
    q4a_check_mtp_in(a);
    // T as q4s_embed: the record is device memory, the kernel's work-groups past T * hc return themselves
    q4s_mtp_in_t<q4s_mtp_in_nt>(q, a);
}

void q4s_draft_pick(sycl::queue & q, const q4a_head & a) {
    q4a_check_draft_pick(a);
    if (a.scratch != nullptr && a.n_vocab >= 4096) {
        q4s_draft_pick_p1_t<q4s_draft_pick_p1_nt>(q, a);
        q4s_draft_pick_p2_t<q4s_draft_pick_p2_nt, q4s_draft_pick_p1_nb>(q, a);
        return;
    }
    q4s_draft_pick_t<q4s_draft_pick_nt>(q, a);
}

void q4s_row_top(sycl::queue & q, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                 void * out_dev) {
    if (n_rows <= 0 || n_vocab <= 0 || k < 1 || k > Q4A_ROW_K || logits == nullptr || scratch == nullptr ||
        out_dev == nullptr) {
        throw q4::error("row_top: bad launch (rows " + std::to_string(n_rows) + ", n_vocab " +
                        std::to_string(n_vocab) + ", k " + std::to_string(k) + ")");
    }
    auto * sc  = static_cast<q4a_top *>(scratch);
    auto * out = static_cast<q4a_top *>(out_dev);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_row_top_p1_lds_bytes(q4s_row_top_p1_nt)), h);
        h.parallel_for<q4s_k_row_top_p1<q4s_row_top_p1_nt>>(
            q4s_range((size_t) Q4A_ROW_NB, (size_t) n_rows, 1u, q4s_row_top_p1_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_row_top_p1_nt) {
                q4k_row_top_p1<q4s_row_top_p1_nt>(q4_item(ndi), q4s_lds_ptr(lds), logits, n_vocab, k, sc);
            });
    });
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_row_top_p2_lds_bytes(q4s_row_top_p2_nt)), h);
        h.parallel_for<q4s_k_row_top_p2<q4s_row_top_p2_nt, Q4A_ROW_NB>>(
            q4s_range((size_t) n_rows, 1u, 1u, q4s_row_top_p2_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_row_top_p2_nt) {
                q4k_row_top_p2<q4s_row_top_p2_nt, Q4A_ROW_NB>(q4_item(ndi), q4s_lds_ptr(lds), k,
                                                              static_cast<const q4a_top *>(sc), out);
            });
    });
}

void q4s_argmax_rows(sycl::queue & q, const float * logits, int32_t n_rows, int32_t n_vocab, void * scratch,
                     int32_t * out_dev) {
    if (n_rows <= 0 || n_vocab <= 0 || logits == nullptr || scratch == nullptr || out_dev == nullptr) {
        return;
    }
    auto * sc = static_cast<q4s_am_slot *>(scratch);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) q4s_am_nt * (sizeof(float) + sizeof(int32_t) + sizeof(uint32_t))), h);
        h.parallel_for<q4s_k_argmax_p1>(
            q4s_range((size_t) q4s_am_nb, (size_t) n_rows, 1u, q4s_am_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_am_nt) {
                const q4_item   it(ndi);
                const int32_t   row    = it.by();
                const int32_t   blk    = it.bx();
                const int32_t   tid    = it.tid();
                const float *   r      = logits + (int64_t) row * (int64_t) n_vocab;
                float           bv     = 0.0f;
                int32_t         bi     = -1;
                uint32_t        bad    = 0u;
                const int32_t   stride = q4s_am_nb * q4s_am_nt;
                for (int32_t j = blk * q4s_am_nt + tid; j < n_vocab; j += stride) {
                    const float    v    = r[j];
                    const uint32_t bits = q4_as_u32(v);
                    if ((bits & 0x7f800000u) == 0x7f800000u) {
                        bad = 1u;
                    } else if (bi < 0 || v > bv || (v == bv && j < bi)) {
                        bv = v;
                        bi = j;
                    }
                }
                unsigned char * p  = q4s_lds_ptr(lds);
                float *         sv = q4_lds_take<float>(p, q4s_am_nt);
                int32_t *       si = q4_lds_take<int32_t>(p, q4s_am_nt);
                uint32_t *      sb = q4_lds_take<uint32_t>(p, q4s_am_nt);
                sv[tid]            = bv;
                si[tid]            = bi;
                sb[tid]            = bad;
                q4_sync(it);
                for (int off = q4s_am_nt >> 1; off > 0; off >>= 1) {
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
                    q4_sync(it);
                }
                if (tid == 0) {
                    sc[(size_t) row * (size_t) q4s_am_nb + (size_t) blk] = q4s_am_slot{sv[0], si[0], sb[0], 0u};
                }
            });
    });
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((size_t) q4s_am_nb * (sizeof(float) + sizeof(int32_t) + sizeof(uint32_t))), h);
        h.parallel_for<q4s_k_argmax_p2>(
            q4s_range((size_t) n_rows, 1u, 1u, q4s_am_nb), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_am_nb) {
                const q4_item     it(ndi);
                const int32_t     row = it.bx();
                const int32_t     tid = it.tid();
                const q4s_am_slot sl  = sc[(size_t) row * (size_t) q4s_am_nb + (size_t) tid];
                unsigned char *   p   = q4s_lds_ptr(lds);
                float *           sv  = q4_lds_take<float>(p, q4s_am_nb);
                int32_t *         si  = q4_lds_take<int32_t>(p, q4s_am_nb);
                uint32_t *        sb  = q4_lds_take<uint32_t>(p, q4s_am_nb);
                sv[tid]               = sl.v;
                si[tid]               = sl.i;
                sb[tid]               = sl.bad;
                q4_sync(it);
                for (int off = q4s_am_nb >> 1; off > 0; off >>= 1) {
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
                    q4_sync(it);
                }
                if (tid == 0) {
                    out_dev[row] = (sb[0] != 0u) ? -1 : si[0];
                }
            });
    });
}

void q4s_head_check(sycl::queue & q) {
#define Q4_CASE(T) q4s_check_kernel<q4s_k_embed<q4s_embed_nt, q4::T_##T>>(q, q4s_embed_nt, "q4k_embed<" #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_mtp_in<q4s_mtp_in_nt>>(q, q4s_mtp_in_nt, "q4k_mtp_in");
    q4s_check_kernel<q4s_k_draft_pick<q4s_draft_pick_nt>>(q, q4s_draft_pick_nt, "q4k_draft_pick");
    q4s_check_kernel<q4s_k_draft_pick_p1<q4s_draft_pick_p1_nt>>(q, q4s_draft_pick_p1_nt, "q4k_draft_pick_p1");
    q4s_check_kernel<q4s_k_draft_pick_p2<q4s_draft_pick_p2_nt, q4s_draft_pick_p1_nb>>(q, q4s_draft_pick_p2_nt,
                                                                                       "q4k_draft_pick_p2");
    q4s_check_kernel<q4s_k_row_top_p1<q4s_row_top_p1_nt>>(q, q4s_row_top_p1_nt, "q4k_row_top_p1");
    q4s_check_kernel<q4s_k_row_top_p2<q4s_row_top_p2_nt, Q4A_ROW_NB>>(q, q4s_row_top_p2_nt, "q4k_row_top_p2");
    q4s_check_kernel<q4s_k_argmax_p1>(q, q4s_am_nt, "q4s_argmax_p1");
    q4s_check_kernel<q4s_k_argmax_p2>(q, q4s_am_nb, "q4s_argmax_p2");
}
