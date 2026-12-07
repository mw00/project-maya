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

template <int NT, int K, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_fast_mm_entry(const q4a_exl3_fast a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_fast_mm<NT, K, TC>(q4_item(), lds, a);
}

using q4k_exl3_fast_fn = void (*)(const q4a_exl3_fast);
template <int K> q4k_exl3_fast_fn q4k_exl3_fast_kernel_k(int tc) {
    switch (tc) {
        case 1: return &q4k_exl3_fast_mm_entry<q4k_exl3_fast_nt, K, 1>;
        case 2: return &q4k_exl3_fast_mm_entry<q4k_exl3_fast_nt, K, 2>;
        case 4: return &q4k_exl3_fast_mm_entry<q4k_exl3_fast_nt, K, 4>;
        default: return &q4k_exl3_fast_mm_entry<q4k_exl3_fast_nt, K, 8>;
    }
}

q4k_exl3_fast_fn q4k_exl3_fast_kernel(int K, int tc) {
    switch (K) {
        case 1: return q4k_exl3_fast_kernel_k<1>(tc);
        case 2: return q4k_exl3_fast_kernel_k<2>(tc);
        case 3: return q4k_exl3_fast_kernel_k<3>(tc);
        case 4: return q4k_exl3_fast_kernel_k<4>(tc);
        case 5: return q4k_exl3_fast_kernel_k<5>(tc);
        case 6: return q4k_exl3_fast_kernel_k<6>(tc);
        case 7: return q4k_exl3_fast_kernel_k<7>(tc);
        case 8: return q4k_exl3_fast_kernel_k<8>(tc);
    }
    throw q4::error("q4g_exl3_fast_mm: only K = 1..8 are built");
}

int q4g_exl3_fast_max_kc_cap(int tc) {
    return tc <= 2 ? 8 : 4;
}

int q4g_exl3_fast_ksplit(int n_in, int total_blk, int n_cu, int tc) {
    (void) tc;
    const int kchunks = n_in >> 7;
    const int max_ks  = kchunks < 16 ? kchunks : 16;
    const int target  = 3 * (n_cu > 0 ? n_cu : 32);
    if (total_blk >= target) {
        return 1;
    }
    int ks_want = (target + total_blk - 1) / (total_blk > 0 ? total_blk : 1);
    if (ks_want > max_ks) {
        ks_want = max_ks;
    }
    const int mc = (kchunks + ks_want - 1) / ks_want;
    int       ks = (kchunks + mc - 1) / mc;
    if (ks < max_ks && (kchunks % ks) != 0 && (kchunks % (ks + 1)) == 0) {
        ++ks;
    }
    if (ks > max_ks) {
        ks = max_ks;
    }
    return ks < 1 ? 1 : ks;
}

void q4g_exl3_fast_mm(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws, float * const * ys,
                      const int32_t * ldys, int32_t n_mat, int ksplit, int32_t * counters, float * partials) {
    if (T <= 0 || n_mat <= 0) {
        return;
    }
    if (n_mat > q4k_exl3_fast_max_mats || ws == nullptr || ys == nullptr || ldys == nullptr || x == nullptr) {
        throw q4::error("q4g_exl3_fast_mm: bad matrix list");
    }
    const int K    = q4::exl3_bits(ws[0].type);
    const int n_in = ws[0].n_in;
    if (K < 1 || K > 8 || ws[0].cb != 2 || n_in <= 0 || (n_in & 127) != 0) {
        throw q4::error("q4g_exl3_fast_mm: requires EXL3 MUL1 (cb == 2), K = 1..8, n_in % 128 == 0");
    }
    q4a_exl3_fast base{};
    base.ldx    = ldx;
    base.n_in   = n_in;
    base.ksplit = ksplit;
    base.n_mat  = n_mat;
    int32_t blk = 0;
    for (int i = 0; i < n_mat; ++i) {
        const q4_wdesc & w = ws[i];
        if (!q4::is_exl3_type(w.type) || q4::exl3_bits(w.type) != K || w.cb != 2 || w.n_in != n_in || w.n_out <= 0 ||
            (w.n_out & 127) != 0 || w.data == nullptr || w.suh == nullptr || w.svh == nullptr || ys[i] == nullptr) {
            throw q4::error("q4g_exl3_fast_mm: incompatible matrix in multi-matrix batch");
        }
        q4a_exl3_mat & m = base.m[i];
        m.data           = w.data;
        m.suh            = w.suh;
        m.svh            = w.svh;
        m.y              = ys[i];
        m.ldy            = ldys[i];
        m.n_out          = w.n_out;
        m.blk0           = blk;
        m.nblk           = w.n_out >> 7;
        blk += m.nblk;
    }
    base.total_blk = blk;
    if (ksplit > 1 && (counters == nullptr || partials == nullptr)) {
        throw q4::error("q4g_exl3_fast_mm: split-K requires counters and partials");
    }
    base.counters   = counters;
    base.partials   = partials;
    const int kch   = n_in >> 7;
    const int sl_kc = (kch + ksplit - 1) / ksplit;
    for (int32_t t0 = 0; t0 < T; t0 += q4k_exl3_tmax) {
        const int32_t tn = T - t0 < q4k_exl3_tmax ? T - t0 : q4k_exl3_tmax;
        const int     tc = q4k_exl3_tc(tn);
        const int     mc = q4g_exl3_fast_max_kc_cap(tc);
        q4a_exl3_fast a  = base;
        a.x              = x + (int64_t) t0 * ldx;
        a.T              = tn;
        a.max_kc         = sl_kc < mc ? sl_kc : mc;
        if (a.max_kc < 1) {
            a.max_kc = 1;
        }
        for (int i = 0; i < n_mat; ++i) {
            a.m[i].y = ys[i] + (int64_t) t0 * ldys[i];
        }
        auto *       km  = q4k_exl3_fast_kernel(K, tc);
        const size_t lds = q4k_exl3_fast_lds_bytes(a.max_kc, tc);
        Q4_LAUNCH(km, dim3((unsigned) (base.total_blk * ksplit), 1u, 1u), dim3((unsigned) q4k_exl3_fast_nt), lds, s,
                  a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_had_in_f16_entry(const q4a_exl3_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_had_in_f16<NT>(q4_item(), lds, a);
}

template <int NT, int K> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_exl3_tc_mm_entry(const q4a_exl3_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_exl3_tc_mm<NT, K>(q4_item(), lds, a);
}

using q4k_exl3_tc_fn = void (*)(const q4a_exl3_tc);
q4k_exl3_tc_fn q4k_exl3_tc_kernel(int K) {
    switch (K) {
        case 1: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 1>;
        case 2: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 2>;
        case 3: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 3>;
        case 4: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 4>;
        case 5: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 5>;
        case 6: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 6>;
        case 7: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 7>;
        case 8: return &q4k_exl3_tc_mm_entry<q4k_exl3_tc_nt, 8>;
    }
    throw q4::error("q4g_exl3_tc_mm: only K = 1..8 are built");
}

bool q4g_exl3_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int dev = 0, maj = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    if (Q4G(DeviceGetAttribute)(&maj, Q4G(DevAttrComputeCapabilityMajor), dev) != Q4G(Success)) {
        return false;
    }
    return maj >= 7;
#else
    return false;
#endif
}

void q4g_exl3_tc_mm(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, const q4_wdesc * ws, float * const * ys,
                    const int32_t * ldys, int32_t n_mat, uint16_t * xh, float * xsc) {
    if (T <= 0 || n_mat <= 0) {
        return;
    }
    const size_t had_lds = 16u * sizeof(float) + (size_t) q4k_exl3_tc_nt * sizeof(float4);
    const size_t mm_lds  = q4k_exl3_tc_mm_lds();
    const int    K       = q4::exl3_bits(ws[0].type);
    auto *       kh      = &q4k_exl3_had_in_f16_entry<q4k_exl3_tc_nt>;
    auto *       km      = q4k_exl3_tc_kernel(K);
    for (int i = 0; i < n_mat; ++i) {
        const q4_wdesc & w = ws[i];
        q4a_exl3_tc      a{};
        a.x     = x;
        a.ldx   = ldx;
        a.n_in  = w.n_in;
        a.T     = T;
        a.data  = w.data;
        a.suh   = w.suh;
        a.svh   = w.svh;
        a.y     = ys[i];
        a.ldy   = ldys[i];
        a.n_out = w.n_out;
        a.xh    = xh;
        a.xsc   = xsc;
        Q4_LAUNCH(kh, dim3((unsigned) T, 1u, 1u), dim3((unsigned) q4k_exl3_tc_nt), had_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        Q4_LAUNCH(km, dim3((unsigned) (w.n_out >> 7), (unsigned) ((T + 63) / 64), 1u), dim3((unsigned) q4k_exl3_tc_nt),
                  mm_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_exl3_fast_check() {
    for (int K = 1; K <= 8; ++K) {
        for (int tc : {1, 2, 4, 8}) {
            q4g_check_kernel(q4k_exl3_fast_kernel(K, tc), q4k_exl3_fast_nt, "q4k_exl3_fast_mm<128, K, TC>");
        }
        q4g_check_kernel(q4k_exl3_tc_kernel(K), q4k_exl3_tc_nt, "q4k_exl3_tc_mm<256, K>");
        q4g_prefer_smem(q4k_exl3_tc_kernel(K));
    }
    q4g_check_kernel(&q4k_exl3_had_in_f16_entry<q4k_exl3_tc_nt>, q4k_exl3_tc_nt, "q4k_exl3_had_in_f16<256>");
}
