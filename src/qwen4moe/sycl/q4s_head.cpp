// Project Maya - qwen4moe
//
// q4s_head.cpp - the SYCL launchers of the output head's hand-off and the MTP block (gpu/q4k_head.h,
// docs/qwen4moe/GPU_DESIGN.md 4.11, 6.4): the same bodies as gpu/q4g_head.cu, under icpx -fsycl.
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

}  // namespace

// the kernels' names: q4s_head_check looks them up
template <int NT, uint32_t TYPE> class q4s_k_embed;
template <int NT> class q4s_k_mtp_in;
template <int NT> class q4s_k_draft_pick;
template <int NT> class q4s_k_draft_pick_p1;
template <int NT, int NB> class q4s_k_draft_pick_p2;

namespace {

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

void q4s_head_check(sycl::queue & q) {
#define Q4_CASE(T) q4s_check_kernel<q4s_k_embed<q4s_embed_nt, q4::T_##T>>(q, q4s_embed_nt, "q4k_embed<" #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_mtp_in<q4s_mtp_in_nt>>(q, q4s_mtp_in_nt, "q4k_mtp_in");
    q4s_check_kernel<q4s_k_draft_pick<q4s_draft_pick_nt>>(q, q4s_draft_pick_nt, "q4k_draft_pick");
    q4s_check_kernel<q4s_k_draft_pick_p1<q4s_draft_pick_p1_nt>>(q, q4s_draft_pick_p1_nt, "q4k_draft_pick_p1");
    q4s_check_kernel<q4s_k_draft_pick_p2<q4s_draft_pick_p2_nt, q4s_draft_pick_p1_nb>>(q, q4s_draft_pick_p2_nt,
                                                                                       "q4k_draft_pick_p2");
}
