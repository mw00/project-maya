// Project Maya - qwen4moe
//
// q4g_exl3.cu - the CUDA / HIP / emulation launchers of EXL3 matrices (gpu/q4k_exl3.h, docs/qwen4moe/EXL3.md).
//
//   void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, float * xh);   q4_dev_ops::mm for an EXL3 weight: the input
//                                                                      transform of up to 8 columns into xh (8 * n_in
//                                                                      floats), then the product, until all T are done
//   void q4g_exl3_check();                                             at context creation (rule R4)

#include "q4k_exl3.h"

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_had_in_entry(const q4a_exl3_had a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_had_in<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_mm_entry(const q4a_mm a, const float * xh) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_mm<NT>(q4_item(), lds, a, xh);
}

void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, float * xh) {
    if (!q4::is_exl3_type(a.w.type)) {
        throw q4::error("q4g_exl3_mm: not an EXL3 weight");
    }
    if (a.T <= 0 || a.w.n_out == 0) {
        return;
    }
    if (a.w.data == nullptr || a.w.suh == nullptr || a.w.svh == nullptr || a.w.n_in % 128 != 0 ||
        a.w.n_out % 128 != 0 || a.tiles != nullptr || a.w.cb < 0 || a.w.cb > 2) {
        throw q4::error("q4g_exl3_mm: an EXL3 weight needs its trellis, suh and svh, sizes in blocks of 128 and no "
                        "grouped tiles");
    }
    auto * kh = &q4k_exl3_had_in_entry<q4k_exl3_had_nt>;
    auto * km = &q4k_exl3_mm_entry<q4k_exl3_mm_nt>;
    for (int32_t t0 = 0; t0 < a.T; t0 += q4k_exl3_tmax) {
        const int32_t tn = a.T - t0 < q4k_exl3_tmax ? a.T - t0 : q4k_exl3_tmax;
        q4a_exl3_had  h;
        h.x    = a.cols != nullptr ? a.x : a.x + (int64_t) t0 * a.ldx;
        h.ldx  = a.ldx;
        h.cols = a.cols != nullptr ? a.cols + t0 : nullptr;
        h.suh  = a.w.suh;
        h.xh   = xh;
        h.n_in = a.w.n_in;
        h.T    = tn;
        Q4_LAUNCH(kh, dim3((unsigned) (a.w.n_in / 128), (unsigned) tn, 1u), dim3((unsigned) q4k_exl3_had_nt),
                  128 * sizeof(float), s, h);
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
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), 1u, 1u), dim3((unsigned) q4k_exl3_mm_nt),
                  q4k_exl3_mm_lds_bytes(), s, k, (const float *) xh);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_exl3_check() {
    q4g_check_kernel(&q4k_exl3_had_in_entry<q4k_exl3_had_nt>, q4k_exl3_had_nt, "q4k_exl3_had_in<128>");
    q4g_check_kernel(&q4k_exl3_mm_entry<q4k_exl3_mm_nt>, q4k_exl3_mm_nt, "q4k_exl3_mm<256>");
}
