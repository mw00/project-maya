// Project Maya - qwen4moe
//
// q4g_exl3.cu - the CUDA / HIP / emulation launchers of EXL3 matrices (gpu/q4k_exl3.h, docs/qwen4moe/EXL3.md).
//
//   int  q4g_exl3_slices(const q4a_mm & a, int n_cu);                 the input slices a product of a takes (about
//                                                                      four work-groups a compute unit, slices of at
//                                                                      least 8 tiles)
//   void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part);
//                                                                      q4_dev_ops::mm for an EXL3 weight: the input
//                                                                      transform of up to 8 columns into xh (8 * n_in
//                                                                      floats), the product in ks slices (ks > 1: part
//                                                                      holds ks * 8 * n_out floats) and their sum,
//                                                                      until all T are done
//   void q4g_exl3_check();                                             at context creation (rule R4)

#include "q4k_exl3.h"

#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_had_in_entry(const q4a_exl3_had a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_had_in<NT>(q4_item(), lds, a);
}

template <int NT, int K, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_mm_entry(const q4a_exl3_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_mm<NT, K, TC>(q4_item(), lds, a);
}

// the product's kernel for K bits a weight and up to TC columns (1, 2, 4 or 8)
using q4k_exl3_mm_fn = void (*)(const q4a_exl3_mm);
template <int K> q4k_exl3_mm_fn q4k_exl3_mm_kernel_k(int TC) {
    switch (TC) {
        case 1: return &q4k_exl3_mm_entry<q4k_exl3_mm_nt, K, 1>;
        case 2: return &q4k_exl3_mm_entry<q4k_exl3_mm_nt, K, 2>;
        case 4: return &q4k_exl3_mm_entry<q4k_exl3_mm_nt, K, 4>;
        default: return &q4k_exl3_mm_entry<q4k_exl3_mm_nt, K, 8>;
    }
}

q4k_exl3_mm_fn q4k_exl3_mm_kernel(int K, int TC) {
    switch (K) {
        case 1: return q4k_exl3_mm_kernel_k<1>(TC);
        case 2: return q4k_exl3_mm_kernel_k<2>(TC);
        case 3: return q4k_exl3_mm_kernel_k<3>(TC);
        case 4: return q4k_exl3_mm_kernel_k<4>(TC);
        case 5: return q4k_exl3_mm_kernel_k<5>(TC);
        case 6: return q4k_exl3_mm_kernel_k<6>(TC);
        case 7: return q4k_exl3_mm_kernel_k<7>(TC);
        case 8: return q4k_exl3_mm_kernel_k<8>(TC);
    }
    throw q4::error("q4g_exl3_mm: " + std::to_string(K) + " bits a weight: 1 to 8 are built");
}

// the column count of the kernel for tn columns
int q4k_exl3_tc(int tn) {
    return tn <= 1 ? 1 : tn <= 2 ? 2 : tn <= 4 ? 4 : 8;
}

// grouped (q4_dev_ops::mm_group)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_had_in_g_entry(const q4a_exl3_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_had_in_g<NT>(q4_item(), lds, g);
}

template <int NT, int K, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_mm_g_entry(const q4a_exl3_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_mm_g<NT, K, TC>(q4_item(), lds, g);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_out_g_entry(const q4a_exl3_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_out_g<NT>(q4_item(), lds, g);
}

using q4k_exl3_mm_g_fn = void (*)(const q4a_exl3_group);
template <int K> q4k_exl3_mm_g_fn q4k_exl3_mm_g_kernel_k(int TC) {
    switch (TC) {
        case 1: return &q4k_exl3_mm_g_entry<q4k_exl3_mm_nt, K, 1>;
        case 2: return &q4k_exl3_mm_g_entry<q4k_exl3_mm_nt, K, 2>;
        case 4: return &q4k_exl3_mm_g_entry<q4k_exl3_mm_nt, K, 4>;
        default: return &q4k_exl3_mm_g_entry<q4k_exl3_mm_nt, K, 8>;
    }
}

q4k_exl3_mm_g_fn q4k_exl3_mm_g_kernel(int K, int TC) {
    switch (K) {
        case 1: return q4k_exl3_mm_g_kernel_k<1>(TC);
        case 2: return q4k_exl3_mm_g_kernel_k<2>(TC);
        case 3: return q4k_exl3_mm_g_kernel_k<3>(TC);
        case 4: return q4k_exl3_mm_g_kernel_k<4>(TC);
        case 5: return q4k_exl3_mm_g_kernel_k<5>(TC);
        case 6: return q4k_exl3_mm_g_kernel_k<6>(TC);
        case 7: return q4k_exl3_mm_g_kernel_k<7>(TC);
        case 8: return q4k_exl3_mm_g_kernel_k<8>(TC);
    }
    throw q4::error("q4g_exl3_mm_group: " + std::to_string(K) + " bits a weight: 1 to 8 are built");
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_out_entry(const q4a_exl3_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_out<NT>(q4_item(), lds, a);
}

int q4g_exl3_slices(const q4a_mm & a, int n_cu) {
    const int nb   = a.w.n_out / 128;
    const int kt   = a.w.n_in / 16;
    const int want = 4 * (n_cu > 0 ? n_cu : 32);
    int       ks   = (want + nb - 1) / nb;
    ks             = ks < kt / 8 ? ks : kt / 8;
    return ks < 1 ? 1 : ks;
}

void q4g_exl3_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part) {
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
    if (ks < 1 || (ks > 1 && part == nullptr)) {
        throw q4::error("q4g_exl3_mm: a split product needs its partial sums' buffer");
    }
    auto * kh = &q4k_exl3_had_in_entry<q4k_exl3_had_nt>;
    auto * ko = &q4k_exl3_out_entry<q4k_exl3_had_nt>;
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
        auto *      km = q4k_exl3_mm_kernel(q4::exl3_bits(a.w.type), q4k_exl3_tc(tn));
        q4a_exl3_mm x;
        x.mm   = k;
        x.xh   = xh;
        x.ks   = ks;
        x.part = part;
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) ks, 1u), dim3((unsigned) q4k_exl3_mm_nt),
                  q4k_exl3_mm_lds_bytes(), s, x);
        Q4G_CHECK(Q4G(GetLastError)());
        if (ks > 1) {
            Q4_LAUNCH(ko, dim3((unsigned) (a.w.n_out / 128), 1u, 1u), dim3((unsigned) q4k_exl3_had_nt),
                      (size_t) q4k_exl3_tmax * 128 * sizeof(float), s, x);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

// the grouped product (q4_dev_ops::mm_group): every matrix of mats (device memory) in one launch of each kernel; ks as
// the single product's (q4g_exl3_slices of base), xh tstride = max_T columns of n_in a matrix, part (ks > 1) ks *
// max_T * n_out floats a matrix
void q4g_exl3_mm_group(q4g_stream_t s, const q4a_mm & base, const q4a_mm_gm * mats, int n_mat, int max_T, int ks,
                       float * xh, float * part, const int32_t * n_dev) {
    if (!q4::is_exl3_type(base.w.type)) {
        throw q4::error("q4g_exl3_mm_group: not an EXL3 weight");
    }
    if (n_mat <= 0) {
        return;
    }
    if (mats == nullptr || max_T < 1 || max_T > q4k_exl3_tmax || base.w.n_in % 128 != 0 || base.w.n_out % 128 != 0 ||
        base.tiles != nullptr || base.w.cb < 0 || base.w.cb > 2 || n_mat > 65535 || xh == nullptr ||
        (ks > 1 && part == nullptr) || ks < 1) {
        throw q4::error("q4g_exl3_mm_group: a table of matrices of up to 8 columns, sizes in blocks of 128, its "
                        "scratch");
    }
    q4a_exl3_group g;
    g.base    = base;
    g.mats    = mats;
    g.n_mat   = n_mat;
    g.ks      = ks;
    g.tstride = max_T;
    g.xh      = xh;
    g.part    = ks > 1 ? part : nullptr;
    g.n_dev   = n_dev;
    auto * kh = &q4k_exl3_had_in_g_entry<q4k_exl3_had_nt>;
    Q4_LAUNCH(kh, dim3((unsigned) (base.w.n_in / 128), (unsigned) max_T, (unsigned) n_mat),
              dim3((unsigned) q4k_exl3_had_nt), 128 * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
    auto * km = q4k_exl3_mm_g_kernel(q4::exl3_bits(base.w.type), q4k_exl3_tc(max_T));
    Q4_LAUNCH(km, dim3((unsigned) (base.w.n_out / 128), (unsigned) ks, (unsigned) n_mat),
              dim3((unsigned) q4k_exl3_mm_nt), q4k_exl3_mm_lds_bytes(), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
    if (ks > 1) {
        auto * ko = &q4k_exl3_out_g_entry<q4k_exl3_had_nt>;
        Q4_LAUNCH(ko, dim3((unsigned) (base.w.n_out / 128), (unsigned) n_mat, 1u), dim3((unsigned) q4k_exl3_had_nt),
                  (size_t) q4k_exl3_tmax * 128 * sizeof(float), s, g);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_exl3_check() {
    q4g_check_kernel(&q4k_exl3_had_in_entry<q4k_exl3_had_nt>, q4k_exl3_had_nt, "q4k_exl3_had_in<128>");
    for (int K = 1; K <= 8; ++K) {
        for (int tc : {1, 2, 4, 8}) {
            q4g_check_kernel(q4k_exl3_mm_kernel(K, tc), q4k_exl3_mm_nt, "q4k_exl3_mm<256, K, TC>");
        }
    }
    q4g_check_kernel(&q4k_exl3_out_entry<q4k_exl3_had_nt>, q4k_exl3_had_nt, "q4k_exl3_out<128>");
    q4g_check_kernel(&q4k_exl3_had_in_g_entry<q4k_exl3_had_nt>, q4k_exl3_had_nt, "q4k_exl3_had_in_g<128>");
    for (int K = 1; K <= 8; ++K) {
        for (int tc : {1, 2, 4, 8}) {
            q4g_check_kernel(q4k_exl3_mm_g_kernel(K, tc), q4k_exl3_mm_nt, "q4k_exl3_mm_g<256, K, TC>");
        }
    }
    q4g_check_kernel(&q4k_exl3_out_g_entry<q4k_exl3_had_nt>, q4k_exl3_had_nt, "q4k_exl3_out_g<128>");
}
