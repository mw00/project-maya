// Project Maya - qwen4moe
//
// q4g_head.cu - the CUDA / HIP / emulation entry points and launchers of the output head's hand-off and the MTP
// block (gpu/q4k_head.h, docs/qwen4moe/GPU_DESIGN.md 4.11, 6.4). The SYCL twin is sycl/q4s_head.cpp.
//
//   void q4g_embed(q4g_stream_t s, const q4a_head & a);       the step's token rows and the hc copies of the residual
//   void q4g_mtp_in(q4g_stream_t s, const q4a_head & a);      the MTP block's norms and its eh_proj input rows
//   void q4g_draft_pick(q4g_stream_t s, const q4a_head & a);  the top-k of one logits row and the draft loop's stop
//   void q4g_head_check();                                    at context creation (rule R4): every instance the
//                                                             launchers use runs NT threads on this device
//
// The launchers check the launch before queueing anything (q4::error for a bad shape or a type without a decoder),
// queue the kernel on the stream and check the last error (Q4G_CHECK). The grids come from the record's capacity, not
// its live sizes, so a captured graph replays with only the record's bytes changed (6.3).

#include "q4k_head.h"

#include <string>

// the work-group sizes of the launches (rule R4: the launchers launch exactly NT threads)
constexpr int q4g_embed_nt        = 64;
constexpr int q4g_mtp_in_nt       = 128;
constexpr int q4g_draft_pick_nt   = 512;
constexpr int q4g_draft_pick_p_nt = 256;
constexpr int q4g_draft_pick_p1_nt = 512;
constexpr int q4g_draft_pick_p1_nb = 64;
constexpr int q4g_draft_pick_p2_nt = 256;

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_embed_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_embed<NT, TYPE>(q4_item(), lds, a);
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

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_draft_pick_part_p1_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_draft_pick_part_p1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_draft_pick_part_p2_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_draft_pick_part_p2<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_greedy_pick_p1_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_greedy_pick_p1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_greedy_pick_p2_entry(const q4a_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_greedy_pick_p2<NT>(q4_item(), lds, a);
}

void q4g_embed(q4g_stream_t s, const q4a_head & a) {
    q4a_check_embed(a);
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

void q4g_mtp_in(q4g_stream_t s, const q4a_head & a) {
    q4a_check_mtp_in(a);
    void (*k)(const q4a_head) = &q4k_mtp_in_entry<q4g_mtp_in_nt>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.seq.T_cap > 0 ? a.seq.T_cap : 1) * a.hc), 1u, 1u),
              dim3((unsigned) q4g_mtp_in_nt), (size_t) Q4_RED_FLOATS(q4g_mtp_in_nt) * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_draft_pick(q4g_stream_t s, const q4a_head & a) {
    q4a_check_draft_pick(a);
    if (a.part != nullptr && a.n_part > 1 && a.n_vocab > 4096) {
        const size_t lds = q4k_draft_pick_lds_bytes(q4g_draft_pick_p_nt);
        void (*k1)(const q4a_head) = &q4k_draft_pick_part_p1_entry<q4g_draft_pick_p_nt>;
        void (*k2)(const q4a_head) = &q4k_draft_pick_part_p2_entry<q4g_draft_pick_p_nt>;
        Q4_LAUNCH(k1, dim3((unsigned) a.n_part, 1u, 1u), dim3((unsigned) q4g_draft_pick_p_nt), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        Q4_LAUNCH(k2, dim3(1u, 1u, 1u), dim3((unsigned) q4g_draft_pick_p_nt), lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (a.scratch != nullptr && a.top_out == nullptr && a.id_off == 0 && a.n_vocab >= 4096) {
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

void q4g_greedy_pick(q4g_stream_t s, const q4a_head & a) {
    if (a.logits == nullptr || (a.tokens == nullptr && a.top_out == nullptr) || a.part == nullptr || a.n_vocab < 1 ||
        a.n_max < 1 || a.n_part < 1) {
        throw q4::error("q4g_greedy_pick: bad arguments");
    }
    const size_t lds           = q4k_greedy_pick_lds_bytes(q4g_draft_pick_p_nt);
    void (*k1)(const q4a_head) = &q4k_greedy_pick_p1_entry<q4g_draft_pick_p_nt>;
    void (*k2)(const q4a_head) = &q4k_greedy_pick_p2_entry<q4g_draft_pick_p_nt>;
    Q4_LAUNCH(k1, dim3((unsigned) a.n_part, (unsigned) a.n_max, 1u), dim3((unsigned) q4g_draft_pick_p_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4_LAUNCH(k2, dim3(1u, (unsigned) a.n_max, 1u), dim3((unsigned) q4g_draft_pick_p_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_head_check() {
#define Q4_CASE(T)                                                                                     \
    q4g_check_kernel(&q4k_embed_entry<q4g_embed_nt, q4::T_##T>, q4g_embed_nt, "q4k_embed<" #T ">");
    Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
    q4g_check_kernel(&q4k_mtp_in_entry<q4g_mtp_in_nt>, q4g_mtp_in_nt, "q4k_mtp_in");
    q4g_check_kernel(&q4k_draft_pick_entry<q4g_draft_pick_nt>, q4g_draft_pick_nt, "q4k_draft_pick");
    q4g_check_kernel(&q4k_draft_pick_p1_entry<q4g_draft_pick_p1_nt>, q4g_draft_pick_p1_nt, "q4k_draft_pick_p1");
    q4g_check_kernel(&q4k_draft_pick_p2_entry<q4g_draft_pick_p2_nt, q4g_draft_pick_p1_nb>, q4g_draft_pick_p2_nt,
                     "q4k_draft_pick_p2");
    q4g_check_kernel(&q4k_draft_pick_part_p1_entry<q4g_draft_pick_p_nt>, q4g_draft_pick_p_nt, "q4k_draft_pick_part_p1");
    q4g_check_kernel(&q4k_draft_pick_part_p2_entry<q4g_draft_pick_p_nt>, q4g_draft_pick_p_nt, "q4k_draft_pick_part_p2");
    q4g_check_kernel(&q4k_greedy_pick_p1_entry<q4g_draft_pick_p_nt>, q4g_draft_pick_p_nt, "q4k_greedy_pick_p1");
    q4g_check_kernel(&q4k_greedy_pick_p2_entry<q4g_draft_pick_p_nt>, q4g_draft_pick_p_nt, "q4k_greedy_pick_p2");
}
