// Project Maya - qwen4moe
//
// q4g_fitq.cu - the CUDA / HIP / emulation launchers of FITQ matrices (gpu/q4k_fitq.h, docs/qwen4moe/FITQ.md).
//
//   int  q4g_fitq_slices(const q4a_mm & a, int n_cu);   the input slices a product of a takes (about four
//                                                        work-groups a compute unit, slices of at least 8 tiles)
//   void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part);
//                                                        q4_dev_ops::mm for a FITQ weight: the input transform of up to
//                                                        8 columns into xh (8 * K floats), the product in ks slices
//                                                        (ks > 1: part holds ks * 8 * view rows floats), until all T
//                                                        are done
//   void q4g_fitq_check();                               at context creation (rule R4)

#include "q4k_fitq.h"

#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_in_entry(const q4a_fitq_in a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_in<NT>(q4_item(), lds, a);
}

template <int NT, int CODE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_mm_entry(const q4a_fitq_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mm<NT, CODE>(q4_item(), lds, a);
}

template <int NT, bool PACKED> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_out_entry(const q4a_fitq_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_out<NT>(q4_item(), lds, a, PACKED);
}

using q4k_fitq_mm_fn = void (*)(const q4a_fitq_mm);
static q4k_fitq_mm_fn q4k_fitq_mm_kernel(int code) {
    switch (code) {
        case -1: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, -1>;
        case 0: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 0>;
        case 1: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 1>;
        case 2: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 2>;
        case 3: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 3>;
        case 4: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 4>;
        case 5: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 5>;
        case 6: return &q4k_fitq_mm_entry<q4k_fitq_mm_nt, 6>;
    }
    throw q4::error("q4g_fitq_mm: code type " + std::to_string(code) + " is not built");
}

int q4g_fitq_slices(const q4a_mm & a, int n_cu) {
    const int nb   = a.w.n_out / 128;
    const int kt   = a.w.n_in / 16;
    const int want = 4 * (n_cu > 0 ? n_cu : 32);
    int       ks   = (want + nb - 1) / nb;
    ks             = ks < kt / 8 ? ks : kt / 8;
    return ks < 1 ? 1 : ks;
}

void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part) {
    if (!q4::is_fitq_type(a.w.type) || a.w.fq == nullptr) {
        throw q4::error("q4g_fitq_mm: not a FITQ weight");
    }
    if (a.T <= 0 || a.w.n_out == 0) {
        return;
    }
    const q4_fitq_desc & d = *a.w.fq;
    if (a.w.fq_slice < 0 || a.w.fq_slice >= d.n_slices) {
        throw q4::error("q4g_fitq_mm: slice " + std::to_string(a.w.fq_slice) + " of " + std::to_string(d.n_slices));
    }
    const q4_fitq_slice & sl = d.slices[a.w.fq_slice];
    if (a.w.data == nullptr || a.w.n_out % 128 != 0 || sl.K != a.w.n_in || sl.K % 16 != 0 || a.tiles != nullptr ||
        sl.rot_out > 128 || 128 % sl.rot_out != 0) {
        throw q4::error("q4g_fitq_mm: a FITQ weight needs its record, view rows in blocks of 128, an output rotation "
                        "of at most 128 and no grouped tiles");
    }
    if (ks < 1 || (ks > 1 && part == nullptr)) {
        throw q4::error("q4g_fitq_mm: a split product needs its partial sums' buffer");
    }
    auto *      ki  = &q4k_fitq_in_entry<q4k_fitq_in_nt>;
    auto *      km  = q4k_fitq_mm_kernel(sl.code);
    auto *      ko  = sl.code >= 0 ? &q4k_fitq_out_entry<q4k_fitq_out_nt, true> : &q4k_fitq_out_entry<q4k_fitq_out_nt, false>;
    const int   seg = sl.rot_in > 256 ? sl.rot_in : 256;
    const int   nsg = (sl.K + seg - 1) / seg;
    const int   nsig = d.n_signs > 0 ? d.n_signs : 1;
    for (int32_t t0 = 0; t0 < a.T; t0 += q4k_fitq_tmax) {
        const int32_t tn = a.T - t0 < q4k_fitq_tmax ? a.T - t0 : q4k_fitq_tmax;
        q4a_fitq_in   h;
        h.x     = a.cols != nullptr ? a.x : a.x + (int64_t) t0 * a.ldx;
        h.ldx   = a.ldx;
        h.cols  = a.cols != nullptr ? a.cols + t0 : nullptr;
        h.perm  = d.in_perm;
        h.signs = sl.rot_in > 1 && d.in_signs != nullptr
                      ? d.in_signs + (uint64_t) (a.w.fq_slice % nsig) * (uint64_t) ((sl.K + 31) / 32)
                      : nullptr;
        h.xh    = xh;
        h.K     = sl.K;
        h.rot   = sl.rot_in;
        h.T     = tn;
        Q4_LAUNCH(ki, dim3((unsigned) nsg, (unsigned) tn, 1u), dim3((unsigned) q4k_fitq_in_nt),
                  (size_t) seg * sizeof(float), s, h);
        Q4G_CHECK(Q4G(GetLastError)());
        q4a_mm k = a;
        k.T      = tn;
        if (a.cols != nullptr) {
            k.cols = a.cols + t0;
        } else {
            k.y = a.y + (int64_t) t0 * a.ldy;
            if (a.y2 != nullptr) {
                k.y2 = a.y2 + (int64_t) t0 * a.ldy2;
            }
        }
        if (a.col_scale != nullptr) {
            k.col_scale = a.col_scale + t0;
        }
        q4a_fitq_mm x;
        x.mm            = k;
        x.span          = a.w.data;
        x.off_s_row     = sl.off_s_row;
        x.off_out_signs = sl.off_out_signs;
        x.off_payload   = sl.off_payload;
        x.unit          = sl.unit;
        x.K             = sl.K;
        x.rot_out       = sl.rot_out;
        x.rows_map      = d.rows_map;
        x.xh            = xh;
        x.ks            = ks;
        x.part          = part;
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) ks, 1u), dim3((unsigned) q4k_fitq_mm_nt),
                  q4k_fitq_mm_lds_bytes(), s, x);
        Q4G_CHECK(Q4G(GetLastError)());
        if (ks > 1) {
            Q4_LAUNCH(ko, dim3((unsigned) (a.w.n_out / 128), 1u, 1u), dim3((unsigned) q4k_fitq_out_nt),
                      (size_t) q4k_fitq_tmax * 128 * sizeof(float), s, x);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

void q4g_fitq_check() {
    q4g_check_kernel(&q4k_fitq_in_entry<q4k_fitq_in_nt>, q4k_fitq_in_nt, "q4k_fitq_in<256>");
    for (int c = -1; c <= 6; ++c) {
        q4g_check_kernel(q4k_fitq_mm_kernel(c), q4k_fitq_mm_nt, "q4k_fitq_mm<256, CODE>");
    }
    q4g_check_kernel(&q4k_fitq_out_entry<q4k_fitq_out_nt, true>, q4k_fitq_out_nt, "q4k_fitq_out<128>");
    q4g_check_kernel(&q4k_fitq_out_entry<q4k_fitq_out_nt, false>, q4k_fitq_out_nt, "q4k_fitq_out<128>");
}
