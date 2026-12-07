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

#include "q4k_fitq_imma.h"

#include <algorithm>
#include <cmath>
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

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_colstat_entry(const float * xh, int K, int T, float * cs) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_colstat<NT>(q4_item(), lds, xh, K, T, cs);
}

template <int NT, int CODE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_gemm_entry(const q4a_fitq_gemm g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_gemm<NT, CODE>(q4_item(), lds, g);
}

template <int NT, bool PACKED> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_gemm_out_entry(const q4a_fitq_gemm g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_gemm_out<NT>(q4_item(), lds, g, PACKED);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_ggemm_entry(const q4a_fitq_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_ggemm<NT>(q4_item(), lds, g);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_gout_entry(const q4a_fitq_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_gout<NT>(q4_item(), lds, g);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_gmv_entry(const q4a_fitq_group g, int ks, float * part) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item     it;
    const q4a_fitq_mm r = q4k_fitq_item(g, it.bz(), ks, part);
    switch (g.codes[g.mm.tiles[3 * it.bz()]]) {  // one code a work-group
        case 0: q4k_fitq_mm<NT, 0>(it, lds, r); break;
        case 1: q4k_fitq_mm<NT, 1>(it, lds, r); break;
        case 2: q4k_fitq_mm<NT, 2>(it, lds, r); break;
        case 3: q4k_fitq_mm<NT, 3>(it, lds, r); break;
        case 4: q4k_fitq_mm<NT, 4>(it, lds, r); break;
        case 5: q4k_fitq_mm<NT, 5>(it, lds, r); break;
        case 6: q4k_fitq_mm<NT, 6>(it, lds, r); break;
        default: q4k_fitq_mm<NT, -1>(it, lds, r); break;
    }
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_gmv_out_entry(const q4a_fitq_group g, int ks, float * part) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item     it;
    const q4a_fitq_mm r = q4k_fitq_item(g, it.bz(), ks, part);
    q4k_fitq_out<NT>(it, lds, r, g.codes[g.mm.tiles[3 * it.bz()]] >= 0);
}

// the words of one tile of a code (FORMAT.md 6.1 - 6.3; plain8: none)
static int fitq_words(int code) {
    static const int w[7] = {16, 20, 24, 28, 32, 40, 48};
    return code >= 0 && code < 7 ? w[code] : 0;
}

// the grouped product of a layer's routed experts (a.tiles; a.T column positions, a.col_expert their experts); ks:
// the GEMV form's input slices
static void q4g_fitq_grouped(q4g_stream_t s, const q4a_mm & a, int ks, float * xh, float * part) {
    const q4_fitq_desc &  d  = *a.w.fq;
    const q4_fitq_slice & sl = d.slices[0];
    const bool gmv = a.tile_max > 0 && a.tile_max <= q4k_fitq_tmax;  // the GEMV form
    if (a.w.experts == nullptr || d.codes == nullptr || d.units == nullptr || a.col_expert == nullptr ||
        a.cols == nullptr || a.n_tiles <= 0 || (part == nullptr && (!gmv || ks > 1)) || a.w.n_out % 128 != 0 ||
        ks < 1) {
        throw q4::error("q4g_fitq_mm: a grouped FITQ product needs the expert table, the codes and units, the columns' "
                        "experts, the tiles and its scratch");
    }
    const int seg = sl.rot_in > 256 ? sl.rot_in : 256;
    const int nsg = (sl.K + seg - 1) / seg;
    q4a_fitq_in h;
    h.x        = a.x;
    h.ldx      = a.ldx;
    h.cols     = a.cols;
    h.perm     = d.in_perm;
    h.signs    = sl.rot_in > 1 ? d.in_signs : nullptr;
    h.col_sign = sl.rot_in > 1 && d.n_signs > 1 ? a.col_expert : nullptr;
    h.xh       = xh;
    h.K        = sl.K;
    h.rot      = sl.rot_in;
    h.T        = a.T;
    auto * ki  = &q4k_fitq_in_entry<q4k_fitq_in_nt>;
    Q4_LAUNCH(ki, dim3((unsigned) nsg, (unsigned) a.T, 1u), dim3((unsigned) q4k_fitq_in_nt), (size_t) seg * sizeof(float),
              s, h);
    Q4G_CHECK(Q4G(GetLastError)());
    if (gmv) {  // the GEMV form: q4k_fitq_mm a tile, then the slices' sums
        q4a_fitq_group g;
        g.mm            = a;
        g.experts       = a.w.experts;
        g.codes         = d.codes;
        g.units         = d.units;
        g.off_s_row     = sl.off_s_row;
        g.off_out_signs = sl.off_out_signs;
        g.off_payload   = sl.off_payload;
        g.K             = sl.K;
        g.rot_out       = sl.rot_out;
        g.n_cols        = a.T;
        g.xh            = xh;
        int wmax        = 0;  // the group memory of the widest code among the slices
        bool p8         = false;
        for (int32_t i = 0; i < d.n_slices; ++i) {
            wmax = std::max(wmax, fitq_words(d.slices[i].code));
            p8   = p8 || d.slices[i].code < 0;
        }
        const size_t lds = std::max(q4k_fitq_mm_lds_bytes(wmax), p8 ? q4k_fitq_mm_lds_bytes(-1) : (size_t) 0);
        auto *       km  = &q4k_fitq_gmv_entry<q4k_fitq_mm_nt>;
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) ks, (unsigned) a.n_tiles),
                  dim3((unsigned) q4k_fitq_mm_nt), lds, s, g, ks, part);
        Q4G_CHECK(Q4G(GetLastError)());
        if (ks > 1) {
            auto * ko = &q4k_fitq_gmv_out_entry<q4k_fitq_out_nt>;
            Q4_LAUNCH(ko, dim3((unsigned) (a.w.n_out / 128), 1u, (unsigned) a.n_tiles), dim3((unsigned) q4k_fitq_out_nt),
                      (size_t) q4k_fitq_tmax * 128 * sizeof(float), s, g, ks, part);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        return;
    }
    float * raw = part;
    float * cs  = part + (uint64_t) a.T * (uint64_t) a.w.n_out;
    auto *  kc  = &q4k_fitq_colstat_entry<q4k_fitq_in_nt>;
    Q4_LAUNCH(kc, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_fitq_in_nt), (size_t) 2 * q4k_fitq_in_nt * sizeof(float),
              s, (const float *) xh, (int) sl.K, (int) a.T, cs);
    Q4G_CHECK(Q4G(GetLastError)());
    q4a_fitq_group g;
    g.mm            = a;
    g.experts       = a.w.experts;
    g.codes         = d.codes;
    g.units         = d.units;
    g.off_s_row     = sl.off_s_row;
    g.off_out_signs = sl.off_out_signs;
    g.off_payload   = sl.off_payload;
    g.K             = sl.K;
    g.rot_out       = sl.rot_out;
    g.n_cols        = a.T;
    g.xh            = xh;
    g.cstat         = cs;
    g.raw           = raw;
    auto * kg = &q4k_fitq_ggemm_entry<q4k_fitq_mm_nt>;
    Q4_LAUNCH(kg, dim3((unsigned) (a.w.n_out / 64), (unsigned) a.n_tiles, 1u), dim3((unsigned) q4k_fitq_mm_nt),
              q4k_fitq_gemm_lds_bytes(), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
    auto * ko = &q4k_fitq_gout_entry<q4k_fitq_out_nt>;
    Q4_LAUNCH(ko, dim3((unsigned) (a.w.n_out / 128), (unsigned) ((a.T + q4k_fitq_tmax - 1) / q4k_fitq_tmax), 1u),
              dim3((unsigned) q4k_fitq_out_nt), (size_t) q4k_fitq_tmax * 128 * sizeof(float), s, g);
    Q4G_CHECK(Q4G(GetLastError)());
}

using q4k_fitq_gemm_fn = void (*)(const q4a_fitq_gemm);
static q4k_fitq_gemm_fn q4k_fitq_gemm_kernel(int code) {
    switch (code) {
        case -1: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, -1>;
        case 0: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 0>;
        case 1: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 1>;
        case 2: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 2>;
        case 3: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 3>;
        case 4: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 4>;
        case 5: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 5>;
        case 6: return &q4k_fitq_gemm_entry<q4k_fitq_mm_nt, 6>;
    }
    throw q4::error("q4g_fitq_mm: code type " + std::to_string(code) + " is not built");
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

// the floats q4g_fitq_mm needs in xh and part for a launch of a (ks: q4g_fitq_slices' answer)
void q4g_fitq_scratch(const q4a_mm & a, int ks, uint64_t * xh_floats, uint64_t * part_floats) {
    if (a.tiles != nullptr && a.tile_max > 0 && a.tile_max <= q4k_fitq_tmax) {  // the grouped GEMV
        *xh_floats   = (uint64_t) a.T * (uint64_t) a.w.n_in;
        *part_floats = ks > 1 ? (uint64_t) a.n_tiles * (uint64_t) ks * q4k_fitq_tmax * (uint64_t) a.w.n_out : 0;
        return;
    }
    if (a.T > q4k_fitq_tmax || a.tiles != nullptr) {  // the GEMM: every column transformed at once, the raw sums and the column statistics
        *xh_floats   = (uint64_t) a.T * (uint64_t) a.w.n_in;
        *part_floats = (uint64_t) a.T * (uint64_t) a.w.n_out + 2 * (uint64_t) a.T;
        return;
    }
    *xh_floats   = (uint64_t) q4k_fitq_tmax * (uint64_t) a.w.n_in;
    *part_floats = ks > 1 ? (uint64_t) ks * q4k_fitq_tmax * (uint64_t) a.w.n_out : 0;
}

int q4g_fitq_slices(const q4a_mm & a, int n_cu) {
    // (from the whole matrix and the whole step: a device's share of either sums each row as one device does)
    const int rows = a.w.ks_rows > 0 ? a.w.ks_rows : a.w.n_out;
    const int nt   = a.ks_tiles > 0 ? a.ks_tiles : a.n_tiles;
    const int nb   = rows / 128 * (a.tiles != nullptr && nt > 0 ? nt : 1);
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
    if (a.tiles != nullptr) {
        q4g_fitq_grouped(s, a, ks, xh, part);
        return;
    }
    if (a.w.fq_slice < 0 || a.w.fq_slice >= d.n_slices) {
        throw q4::error("q4g_fitq_mm: slice " + std::to_string(a.w.fq_slice) + " of " + std::to_string(d.n_slices));
    }
    const q4_fitq_slice & sl = d.slices[a.w.fq_slice];
    if (a.w.data == nullptr || a.w.n_out % 128 != 0 || sl.K != a.w.n_in || sl.K % 16 != 0 || a.tiles != nullptr ||
        sl.rot_out > 128 || 128 % sl.rot_out != 0) {
        throw q4::error("q4g_fitq_mm: a FITQ weight needs its record, view rows in blocks of 128, an output rotation "
                        "of at most 128 and no grouped tiles");
    }
    if (ks < 1 || ((ks > 1 || a.T > q4k_fitq_tmax) && part == nullptr)) {
        throw q4::error("q4g_fitq_mm: a split product needs its partial sums' buffer");
    }
    auto *      ki  = &q4k_fitq_in_entry<q4k_fitq_in_nt>;
    auto *      km  = q4k_fitq_mm_kernel(sl.code);
    auto *      ko  = sl.code >= 0 ? &q4k_fitq_out_entry<q4k_fitq_out_nt, true> : &q4k_fitq_out_entry<q4k_fitq_out_nt, false>;
    const int   seg = sl.rot_in > 256 ? sl.rot_in : 256;
    const int   nsg = (sl.K + seg - 1) / seg;
    const int   nsig = d.n_signs > 0 ? d.n_signs : 1;
    const uint32_t * signs = sl.rot_in > 1 && d.in_signs != nullptr
                                 ? d.in_signs + (uint64_t) (a.w.fq_slice % nsig) * (uint64_t) ((sl.K + 31) / 32)
                                 : nullptr;
    if (a.T > q4k_fitq_tmax) {  // the prompt GEMM
        q4a_fitq_in h;
        h.x     = a.x;
        h.ldx   = a.ldx;
        h.cols  = a.cols;
        h.perm  = d.in_perm;
        h.signs = signs;
        h.xh    = xh;
        h.K     = sl.K;
        h.rot   = sl.rot_in;
        h.T     = a.T;
        Q4_LAUNCH(ki, dim3((unsigned) nsg, (unsigned) a.T, 1u), dim3((unsigned) q4k_fitq_in_nt),
                  (size_t) seg * sizeof(float), s, h);
        Q4G_CHECK(Q4G(GetLastError)());
        float * raw = part;
        float * cs  = part + (uint64_t) a.T * (uint64_t) a.w.n_out;
        auto * kc = &q4k_fitq_colstat_entry<q4k_fitq_in_nt>;
        Q4_LAUNCH(kc, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_fitq_in_nt),
                  (size_t) 2 * q4k_fitq_in_nt * sizeof(float), s, (const float *) xh, (int) sl.K, (int) a.T, cs);
        Q4G_CHECK(Q4G(GetLastError)());
        q4a_fitq_gemm g;
        g.m.mm            = a;
        g.m.span          = a.w.data;
        g.m.off_s_row     = sl.off_s_row;
        g.m.off_out_signs = sl.off_out_signs;
        g.m.off_payload   = sl.off_payload;
        g.m.unit          = sl.unit;
        g.m.K             = sl.K;
        g.m.rot_out       = sl.rot_out;
        g.m.rows_map      = d.rows_map;
        g.m.xh            = xh;
        g.cstat           = cs;
        g.raw             = raw;
        auto * kg0 = q4k_fitq_gemm_kernel(sl.code);
        Q4_LAUNCH(kg0, dim3((unsigned) (a.w.n_out / 64), (unsigned) ((a.T + 63) / 64), 1u),
                  dim3((unsigned) q4k_fitq_mm_nt), q4k_fitq_gemm_lds_bytes(), s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        auto * kg = sl.code >= 0 ? &q4k_fitq_gemm_out_entry<q4k_fitq_out_nt, true>
                                 : &q4k_fitq_gemm_out_entry<q4k_fitq_out_nt, false>;
        Q4_LAUNCH(kg, dim3((unsigned) (a.w.n_out / 128), (unsigned) ((a.T + q4k_fitq_tmax - 1) / q4k_fitq_tmax), 1u),
                  dim3((unsigned) q4k_fitq_out_nt), (size_t) q4k_fitq_tmax * 128 * sizeof(float), s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    for (int32_t t0 = 0; t0 < a.T; t0 += q4k_fitq_tmax) {
        const int32_t tn = a.T - t0 < q4k_fitq_tmax ? a.T - t0 : q4k_fitq_tmax;
        q4a_fitq_in   h;
        h.x     = a.cols != nullptr ? a.x : a.x + (int64_t) t0 * a.ldx;
        h.ldx   = a.ldx;
        h.cols  = a.cols != nullptr ? a.cols + t0 : nullptr;
        h.perm  = d.in_perm;
        h.signs = signs;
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
                  q4k_fitq_mm_lds_bytes(sl.code < 0 ? -1 : fitq_words(sl.code)), s, x);
        Q4G_CHECK(Q4G(GetLastError)());
        if (ks > 1) {
            Q4_LAUNCH(ko, dim3((unsigned) (a.w.n_out / 128), 1u, 1u), dim3((unsigned) q4k_fitq_out_nt),
                      (size_t) q4k_fitq_tmax * 128 * sizeof(float), s, x);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

// ================================================================================================================
// Fast sm_80+ IMMA A8 FITQ launchers (gpu/q4k_fitq_imma.h)

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_repack_packed_entry(const uint32_t * src, uint32_t * dst, int n_slabs, int K, int W) {
    q4k_fitq_repack_packed<NT>(q4_item(), src, dst, n_slabs, K, W);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_repack_plain8_entry(const uint8_t * src, uint32_t * dst, int n_slabs, int K) {
    q4k_fitq_repack_plain8<NT>(q4_item(), src, dst, n_slabs, K);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_copy_u4_entry(const uint32_t * src, uint32_t * dst, uint64_t n_u4) {
    q4k_fitq_copy_u4<NT>(q4_item(), src, dst, n_u4);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_rot_a8_2048_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8_2048<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_rot_a8_512_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8_512<NT>(q4_item(), lds, a);
}

template <int NT, bool IN_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_rot_a8_512_warp_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_rot_a8_512_warp<NT, IN_BF16>(q4_item(), a);
}

template <int NT, bool IN_BF16 = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_rot_a8_4096_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8_4096<NT, IN_BF16>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_fitq_rot_a8_gen_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8_gen<NT>(q4_item(), lds, a);
}

template <int CODE, int NT_TILES, bool KS1 = false>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_fitq_imma_mv_entry(const q4a_fitq_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    q4k_fitq_imma_mv<CODE, NT_TILES, KS1>(it, lds, a, it.bx(), it.by());
}

template <int CODE> __global__ void Q4_LAUNCH_BOUNDS(128, 3) q4k_fitq_imma_gemm_entry(const q4a_fitq_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     tb0 = it.by() * q4kf_imma_tok;
    const int     nth = a.mm.T - tb0 < q4kf_imma_tok ? a.mm.T - tb0 : q4kf_imma_tok;
    q4k_fitq_imma_gemm_tile<CODE>(it, lds, a, it.bx(), tb0, nth);
}

template <int CODE, bool BF16_OUT = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4k_fitq_imma_gemm256_entry(const q4a_fitq_imma a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    // 2D L2-cache CTA swizzle: group 8 output slabs across all token blocks so weight strips (~1 MB) stay L2-resident
    constexpr int GM     = 8;
    const int     n_ob   = it.nbx();
    const int     n_tb   = it.nby();
    const int     lin    = it.by() * n_ob + it.bx();
    const int     grp_sz = GM * n_tb;
    const int     grp    = lin / grp_sz;
    const int     rem    = lin - grp * grp_sz;
    const int     ob0    = grp * GM;
    const int     gm_eff = (ob0 + GM <= n_ob) ? GM : (n_ob - ob0);
    const int     tb_idx = rem / gm_eff;
    const int     ob     = ob0 + (rem - tb_idx * gm_eff);
    const int     tb0    = tb_idx * q4kf_imma_tok256;
    const int     nth    = a.mm.T - tb0 < q4kf_imma_tok256 ? a.mm.T - tb0 : q4kf_imma_tok256;
    q4k_fitq_imma_gemm256<CODE, true, true, BF16_OUT>(it, lds, a, ob, tb0, nth);
}

template <int CODE, int NT_TILES, bool KS1 = false>
__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4k_fitq_imma_gmv_code_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    if (g.d_meta != nullptr && it.bz() >= g.d_meta[1]) {
        return;
    }
    const q4a_fitq_imma r = q4kf_imma_group_item(g, it.bz());
    q4k_fitq_imma_mv<CODE, NT_TILES, KS1>(it, lds, r, it.bx(), it.by());
}

template <int NT_TILES, bool KS1 = false>
__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4k_fitq_imma_gmv_c26_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    if (g.d_meta != nullptr && it.bz() >= g.d_meta[1]) {
        return;
    }
    const int           e = g.mm.tiles[3 * it.bz()];
    const q4a_fitq_imma r = q4kf_imma_group_item(g, it.bz());
    q4k_fitq_imma_mv_dyn<true, NT_TILES, KS1>(it, lds, r, it.bx(), it.by(), g.codes[e]);
}

template <int NT_TILES, bool KS1 = false>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_fitq_imma_gmv_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    if (g.d_meta != nullptr && it.bz() >= g.d_meta[1]) {
        return;
    }
    const int           e = g.mm.tiles[3 * it.bz()];
    const q4a_fitq_imma r = q4kf_imma_group_item(g, it.bz());
    q4k_fitq_imma_mv_dyn<false, NT_TILES, KS1>(it, lds, r, it.bx(), it.by(), g.codes[e]);
}

template <int CODE>
__global__ void Q4_LAUNCH_BOUNDS(128, 3) q4k_fitq_imma_gpre_code_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        q4k_fitq_imma_gpre_code<CODE>(it, lds, r, it.bx());
        q4_sync(it);
    }
}

__global__ void Q4_LAUNCH_BOUNDS(128, 3) q4k_fitq_imma_gpre_c26_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const int           e = g.mm.tiles[3 * z];
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        switch (g.codes[e]) {
            case 2: q4k_fitq_imma_gpre_code<2>(it, lds, r, it.bx()); break;
            case 3: q4k_fitq_imma_gpre_code<3>(it, lds, r, it.bx()); break;
            case 4: q4k_fitq_imma_gpre_code<4>(it, lds, r, it.bx()); break;
            case 5: q4k_fitq_imma_gpre_code<5>(it, lds, r, it.bx()); break;
            default: q4k_fitq_imma_gpre_code<6>(it, lds, r, it.bx()); break;
        }
        q4_sync(it);
    }
}

__global__ void Q4_LAUNCH_BOUNDS(128, 3) q4k_fitq_imma_gpre_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const int           e = g.mm.tiles[3 * z];
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        switch (g.codes[e]) {
            case 0: q4k_fitq_imma_gpre_code<0>(it, lds, r, it.bx()); break;
            case 1: q4k_fitq_imma_gpre_code<1>(it, lds, r, it.bx()); break;
            case 2: q4k_fitq_imma_gpre_code<2>(it, lds, r, it.bx()); break;
            case 3: q4k_fitq_imma_gpre_code<3>(it, lds, r, it.bx()); break;
            case 4: q4k_fitq_imma_gpre_code<4>(it, lds, r, it.bx()); break;
            case 5: q4k_fitq_imma_gpre_code<5>(it, lds, r, it.bx()); break;
            case 6: q4k_fitq_imma_gpre_code<6>(it, lds, r, it.bx()); break;
            default: q4k_fitq_imma_gpre_code<-1>(it, lds, r, it.bx()); break;
        }
        q4_sync(it);
    }
}

template <int CODE, bool BF16_OUT = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4k_fitq_imma_gpre256_code_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        q4k_fitq_imma_gpre256_code<CODE, BF16_OUT>(it, lds, r, it.bx());
        q4_sync(it);
    }
}

template <bool BF16_OUT = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4k_fitq_imma_gpre256_c26_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const int           e = g.mm.tiles[3 * z];
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        q4k_fitq_imma_gpre256_dyn<true, BF16_OUT>(it, lds, r, it.bx(), g.codes[e]);
        q4_sync(it);
    }
}

template <bool BF16_OUT = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4k_fitq_imma_gpre256_entry(const q4a_fitq_imma_group g) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    const q4_item it;
    const int     n_tiles = g.d_meta != nullptr ? g.d_meta[1] : g.mm.n_tiles;
    for (int z = it.by(); z < n_tiles; z += it.nby()) {
        const int           e = g.mm.tiles[3 * z];
        const q4a_fitq_imma r = q4kf_imma_group_item(g, z);
        q4k_fitq_imma_gpre256_dyn<false, BF16_OUT>(it, lds, r, it.bx(), g.codes[e]);
        q4_sync(it);
    }
}

using q4k_fitq_imma_fn     = void (*)(const q4a_fitq_imma);
using q4k_fitq_imma_gmv_fn = void (*)(const q4a_fitq_imma_group);

template <int NT_TILES, bool KS1 = false> static q4k_fitq_imma_gmv_fn q4k_fitq_imma_gmv_kernel(const q4_fitq_desc & d) {
    if (d.uniform_code >= -1 && d.uniform_code <= 6) {
        switch (d.uniform_code) {
            case -1: return &q4k_fitq_imma_gmv_code_entry<-1, NT_TILES, KS1>;
            case 0: return &q4k_fitq_imma_gmv_code_entry<0, NT_TILES, KS1>;
            case 1: return &q4k_fitq_imma_gmv_code_entry<1, NT_TILES, KS1>;
            case 2: return &q4k_fitq_imma_gmv_code_entry<2, NT_TILES, KS1>;
            case 3: return &q4k_fitq_imma_gmv_code_entry<3, NT_TILES, KS1>;
            case 4: return &q4k_fitq_imma_gmv_code_entry<4, NT_TILES, KS1>;
            case 5: return &q4k_fitq_imma_gmv_code_entry<5, NT_TILES, KS1>;
            case 6: return &q4k_fitq_imma_gmv_code_entry<6, NT_TILES, KS1>;
        }
    }
    if (d.code_mask != 0u && (d.code_mask & 0x07u) == 0u) {
        return &q4k_fitq_imma_gmv_c26_entry<NT_TILES, KS1>;
    }
    return &q4k_fitq_imma_gmv_entry<NT_TILES, KS1>;
}

template <int NT_TILES, bool KS1 = false> static q4k_fitq_imma_fn q4k_fitq_imma_mv_kernel(int code) {
    switch (code) {
        case -1: return &q4k_fitq_imma_mv_entry<-1, NT_TILES, KS1>;
        case 0: return &q4k_fitq_imma_mv_entry<0, NT_TILES, KS1>;
        case 1: return &q4k_fitq_imma_mv_entry<1, NT_TILES, KS1>;
        case 2: return &q4k_fitq_imma_mv_entry<2, NT_TILES, KS1>;
        case 3: return &q4k_fitq_imma_mv_entry<3, NT_TILES, KS1>;
        case 4: return &q4k_fitq_imma_mv_entry<4, NT_TILES, KS1>;
        case 5: return &q4k_fitq_imma_mv_entry<5, NT_TILES, KS1>;
        case 6: return &q4k_fitq_imma_mv_entry<6, NT_TILES, KS1>;
    }
    throw q4::error("q4g_fitq_imma_mm: code type " + std::to_string(code) + " is not built");
}

static q4k_fitq_imma_gmv_fn q4k_fitq_imma_gpre_kernel(const q4_fitq_desc & d) {
    if (d.uniform_code >= -1 && d.uniform_code <= 6) {
        switch (d.uniform_code) {
            case -1: return &q4k_fitq_imma_gpre_code_entry<-1>;
            case 0: return &q4k_fitq_imma_gpre_code_entry<0>;
            case 1: return &q4k_fitq_imma_gpre_code_entry<1>;
            case 2: return &q4k_fitq_imma_gpre_code_entry<2>;
            case 3: return &q4k_fitq_imma_gpre_code_entry<3>;
            case 4: return &q4k_fitq_imma_gpre_code_entry<4>;
            case 5: return &q4k_fitq_imma_gpre_code_entry<5>;
            case 6: return &q4k_fitq_imma_gpre_code_entry<6>;
        }
    }
    if (d.code_mask != 0u && (d.code_mask & 0x07u) == 0u) {
        return &q4k_fitq_imma_gpre_c26_entry;
    }
    return &q4k_fitq_imma_gpre_entry;
}

template <bool BF16_OUT = false>
static q4k_fitq_imma_gmv_fn q4k_fitq_imma_gpre256_kernel(const q4_fitq_desc & d, size_t * lds_out) {
    if (d.uniform_code >= -1 && d.uniform_code <= 6) {
        *lds_out = q4kf_imma_gemm256_lds_of(d.uniform_code);
        switch (d.uniform_code) {
            case -1: return &q4k_fitq_imma_gpre256_code_entry<-1, BF16_OUT>;
            case 0: return &q4k_fitq_imma_gpre256_code_entry<0, BF16_OUT>;
            case 1: return &q4k_fitq_imma_gpre256_code_entry<1, BF16_OUT>;
            case 2: return &q4k_fitq_imma_gpre256_code_entry<2, BF16_OUT>;
            case 3: return &q4k_fitq_imma_gpre256_code_entry<3, BF16_OUT>;
            case 4: return &q4k_fitq_imma_gpre256_code_entry<4, BF16_OUT>;
            case 5: return &q4k_fitq_imma_gpre256_code_entry<5, BF16_OUT>;
            case 6: return &q4k_fitq_imma_gpre256_code_entry<6, BF16_OUT>;
        }
    }
    if (d.code_mask != 0u && (d.code_mask & 0x07u) == 0u) {
        *lds_out = q4kf_imma_gemm256_lds_of(6);
        return &q4k_fitq_imma_gpre256_c26_entry<BF16_OUT>;
    }
    *lds_out = q4kf_imma_gemm256_lds_of(-1);
    return &q4k_fitq_imma_gpre256_entry<BF16_OUT>;
}

static q4k_fitq_imma_fn q4k_fitq_imma_gemm_kernel(int code) {
    switch (code) {
        case -1: return &q4k_fitq_imma_gemm_entry<-1>;
        case 0: return &q4k_fitq_imma_gemm_entry<0>;
        case 1: return &q4k_fitq_imma_gemm_entry<1>;
        case 2: return &q4k_fitq_imma_gemm_entry<2>;
        case 3: return &q4k_fitq_imma_gemm_entry<3>;
        case 4: return &q4k_fitq_imma_gemm_entry<4>;
        case 5: return &q4k_fitq_imma_gemm_entry<5>;
        case 6: return &q4k_fitq_imma_gemm_entry<6>;
    }
    throw q4::error("q4g_fitq_imma_mm: code type " + std::to_string(code) + " is not built");
}

template <bool BF16_OUT = false>
static q4k_fitq_imma_fn q4k_fitq_imma_gemm256_kernel(int code) {
    switch (code) {
        case -1: return &q4k_fitq_imma_gemm256_entry<-1, BF16_OUT>;
        case 0: return &q4k_fitq_imma_gemm256_entry<0, BF16_OUT>;
        case 1: return &q4k_fitq_imma_gemm256_entry<1, BF16_OUT>;
        case 2: return &q4k_fitq_imma_gemm256_entry<2, BF16_OUT>;
        case 3: return &q4k_fitq_imma_gemm256_entry<3, BF16_OUT>;
        case 4: return &q4k_fitq_imma_gemm256_entry<4, BF16_OUT>;
        case 5: return &q4k_fitq_imma_gemm256_entry<5, BF16_OUT>;
        case 6: return &q4k_fitq_imma_gemm256_entry<6, BF16_OUT>;
    }
    throw q4::error("q4g_fitq_imma_mm: code type " + std::to_string(code) + " is not built");
}

static float fitq_centre_host(int code) {
    static const float c[7] = {32347.0f / 256.0f, 32347.0f / 256.0f, 32347.0f / 256.0f, 5376.0f / 256.0f,
                               7296.0f / 256.0f,  29312.0f / 256.0f, 28800.0f / 256.0f};
    return code >= 0 && code < 7 ? c[code] : 128.0f;
}

static uint64_t fitq_align64(uint64_t n) {
    return (n + 63u) & ~(uint64_t) 63u;
}

void q4g_fitq_repack_inplace(q4g_stream_t s, void * payload, void * tmp, size_t tmp_bytes, int N, int K, int code) {
    if (N <= 0 || K <= 0 || (N % 128) != 0 || (K % 64) != 0) {
        return;
    }
    const int    W          = code >= 0 ? fitq_words(code) : 64;
    const size_t slab_bytes = code >= 0 ? (size_t) 8u * (size_t) (K / 16) * (size_t) W * 4u
                                        : (size_t) 128u * (size_t) K;
    const int    n_slabs    = N / 128;
    const int    batch      = (int) std::max<size_t>(1u, tmp_bytes / slab_bytes);
    auto *       kp         = &q4k_fitq_repack_packed_entry<256>;
    auto *       k8         = &q4k_fitq_repack_plain8_entry<256>;
    auto *       kc         = &q4k_fitq_copy_u4_entry<256>;
    auto *       base       = static_cast<uint8_t *>(payload);
    auto *       tmp_u32    = static_cast<uint32_t *>(tmp);
    for (int sb = 0; sb < n_slabs; sb += batch) {
        const int      ns    = std::min(batch, n_slabs - sb);
        const size_t   bytes = (size_t) ns * slab_bytes;
        const uint64_t n_u4  = (uint64_t) bytes / 16u;
        const unsigned grid  = (unsigned) std::min<uint64_t>(4096u, (n_u4 + 255u) / 256u);
        uint8_t *      p     = base + (size_t) sb * slab_bytes;
        if (code >= 0) {
            Q4_LAUNCH(kp, dim3(grid), dim3(256u), 0, s, reinterpret_cast<const uint32_t *>(p), tmp_u32, ns, K, W);
        } else {
            Q4_LAUNCH(k8, dim3(grid), dim3(256u), 0, s, reinterpret_cast<const uint8_t *>(p), tmp_u32, ns, K);
        }
        Q4G_CHECK(Q4G(GetLastError)());
        Q4_LAUNCH(kc, dim3(grid), dim3(256u), 0, s, static_cast<const uint32_t *>(tmp_u32),
                  reinterpret_cast<uint32_t *>(p), n_u4);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

bool q4g_fitq_can_imma(const q4a_mm & a) {
    if (!q4::is_fitq_type(a.w.type) || a.w.fq == nullptr || !a.w.fq->repacked || a.T <= 0 || a.w.n_out <= 0 ||
        (a.w.n_out % 128) != 0) {
        return false;
    }
    const q4_fitq_desc & d = *a.w.fq;
    if (a.tiles != nullptr) {
        if (a.w.experts == nullptr || d.codes == nullptr || d.units == nullptr || a.cols == nullptr || a.n_tiles <= 0 ||
            a.tile_max <= 0 || a.tile_max > 128 || d.n_slices <= 0) {
            return false;
        }
        const q4_fitq_slice & sl = d.slices[0];
        return sl.K > 0 && (sl.K % 64) == 0 && sl.K <= 8192 && sl.rot_out >= 1 && sl.rot_out <= 128 &&
               (128 % sl.rot_out) == 0;
    }
    if (a.w.data == nullptr || a.w.fq_slice < 0 || a.w.fq_slice >= d.n_slices) {
        return false;
    }
    const q4_fitq_slice & sl = d.slices[a.w.fq_slice];
    return sl.K == a.w.n_in && sl.K > 0 && (sl.K % 64) == 0 && sl.K <= 8192 && sl.rot_out >= 1 && sl.rot_out <= 128 &&
           (128 % sl.rot_out) == 0;
}

static int q4g_fitq_clean_ks(int ks_raw, int kt) {
    const int lim = std::max(1, kt / 4);
    int       ks  = std::max(1, std::min(ks_raw, lim));
    if (lim % ks == 0) {
        return ks;
    }
    // Round to the nearest divisor of (kt / 4) so every split-K CTA executes an exact multiple of 4 K-tiles (zero
    // tail imbalance across warps and zero empty trailing waves).
    int best = 1;
    int bdst = std::abs(ks - 1);
    for (int d = 2; d <= lim; ++d) {
        if (lim % d == 0) {
            const int dist = std::abs(ks - d);
            if (dist < bdst || (dist == bdst && d > best)) {
                best = d;
                bdst = dist;
            }
        }
    }
    return best;
}

int q4g_fitq_imma_slices(const q4a_mm & a, int n_cu) {
    const int cu = n_cu > 0 ? n_cu : 32;
    if (a.tiles != nullptr) {
        if (a.tile_max > 16) {
            return 1;
        }
        const int rows = a.w.ks_rows > 0 ? a.w.ks_rows : a.w.n_out;
        const int nt   = a.ks_tiles > 0 ? a.ks_tiles : a.n_tiles;
        const int nb   = std::max(1, (rows / 128) * std::max(1, nt));
        const int kt   = a.w.n_in / 64;
        const int want = (cu >= 64) ? (3 * cu / 2) : (4 * cu);
        const int ks   = (want + nb - 1) / nb;
        return q4g_fitq_clean_ks(ks, kt);
    }
    if (a.T > 16) {
        return 1;
    }
    const int rows = a.w.ks_rows > 0 ? a.w.ks_rows : a.w.n_out;
    const int nb   = std::max(1, rows / 128);
    const int kt   = a.w.n_in / 64;
    if (cu >= 64) {
        if (nb >= 2 * cu) {
            return 1;
        }
        const int lim = std::max(1, kt / 4);
        if (nb <= 8) {
            return std::min(lim, std::max(1, (3 * cu + nb - 1) / nb));
        }
        // Wave-aligned split-K = 5 for 16/32/64-slab decode projections (~1/2/4 waves on 80-82 SM GPUs).
        return std::min(lim, 5);
    }
    const int want = 4 * cu;
    const int ks   = (want + nb - 1) / nb;
    return q4g_fitq_clean_ks(ks, kt);
}

void q4g_fitq_imma_scratch(const q4a_mm & a, int ks, uint64_t * x_floats, uint64_t * z_floats) {
    const uint64_t xq_b    = fitq_align64((uint64_t) a.T * (uint64_t) a.w.n_in);
    const uint64_t xamax_b = fitq_align64((uint64_t) a.T * 4u);
    const uint64_t xsum_b  = fitq_align64((uint64_t) a.T * 4u);
    *x_floats              = (xq_b + xamax_b + xsum_b + 3u) / 4u;

    const uint64_t zero_b = fitq_align64((uint64_t) a.w.n_in);
    uint64_t       acc_b  = 0u;
    uint64_t       cnt_b  = 0u;
    if (ks > 1) {
        const uint64_t t_pad = (a.tiles != nullptr ? (a.tile_max <= 8 ? 8u : 16u) : (a.T <= 8 ? 8u : 16u));
        const uint64_t n_grp = a.tiles != nullptr ? (uint64_t) a.n_tiles : 1u;
        acc_b                = fitq_align64(n_grp * t_pad * (uint64_t) a.w.n_out * 4u);
        cnt_b                = fitq_align64(n_grp * (uint64_t) (a.w.n_out / 128) * 4u);
    }
    *z_floats = (zero_b + acc_b + cnt_b + 3u) / 4u;
}

static void q4g_fitq_launch_rot_a8(q4g_stream_t s, const q4a_fitq_rot_a8 & h) {
    if (h.K == 2048 && h.rot == 2048) {
        auto * k = &q4k_fitq_rot_a8_2048_entry<256>;
        Q4_LAUNCH(k, dim3((unsigned) h.T), dim3(256u), (size_t) (2048u * 4u + 128u), s, h);
#if defined(Q4_GPU_CUDA)
    } else if (h.K == 512 && h.rot == 512 && h.perm == nullptr) {
        if (h.T <= 64) {
            auto * k = h.in_bf16 ? &q4k_fitq_rot_a8_512_warp_entry<32, true>
                                 : &q4k_fitq_rot_a8_512_warp_entry<32, false>;
            Q4_LAUNCH(k, dim3((unsigned) h.T), dim3(32u), 0, s, h);
        } else {
            auto * k = h.in_bf16 ? &q4k_fitq_rot_a8_512_warp_entry<256, true>
                                 : &q4k_fitq_rot_a8_512_warp_entry<256, false>;
            Q4_LAUNCH(k, dim3((unsigned) ((h.T + 7) / 8)), dim3(256u), 0, s, h);
        }
#endif
    } else if (h.K == 512 && h.rot == 512) {
        auto * k = &q4k_fitq_rot_a8_512_entry<64>;
        Q4_LAUNCH(k, dim3((unsigned) h.T), dim3(64u), (size_t) (512u * 4u + 64u), s, h);
    } else if (h.K == 4096 && h.rot == 4096) {
        auto * k = h.in_bf16 ? &q4k_fitq_rot_a8_4096_entry<256, true>
                             : &q4k_fitq_rot_a8_4096_entry<256, false>;
        Q4_LAUNCH(k, dim3((unsigned) h.T), dim3(256u), (size_t) (4096u * 4u + 128u), s, h);
    } else {
        auto * k = &q4k_fitq_rot_a8_gen_entry<256>;
        Q4_LAUNCH(k, dim3((unsigned) h.T), dim3(256u), (size_t) h.K * 4u + 128u, s, h);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_fitq_imma_rot_a8(q4g_stream_t s, const q4_wdesc & w, const float * x, int32_t ldx, int32_t T, float * x_buf) {
    if (w.fq == nullptr || w.fq->n_slices <= 0 || T <= 0) {
        return;
    }
    const q4_fitq_desc &  d       = *w.fq;
    const q4_fitq_slice & sl      = d.slices[0];
    auto *                xb      = reinterpret_cast<uint8_t *>(x_buf);
    const uint64_t        xq_b    = fitq_align64((uint64_t) T * (uint64_t) sl.K);
    const uint64_t        xamax_b = fitq_align64((uint64_t) T * 4u);
    q4a_fitq_rot_a8       h;
    h.x        = x;
    h.ldx      = ldx;
    h.cols     = nullptr;
    h.perm     = d.in_perm;
    h.signs    = sl.rot_in > 1 ? d.in_signs : nullptr;
    h.col_sign = nullptr;
    h.xq       = reinterpret_cast<int8_t *>(xb);
    h.xamax    = reinterpret_cast<float *>(xb + xq_b);
    h.xsum     = reinterpret_cast<int32_t *>(xb + xq_b + xamax_b);
    h.K        = sl.K;
    h.rot      = sl.rot_in;
    h.T        = T;
    q4g_fitq_launch_rot_a8(s, h);
}

void q4g_fitq_imma_mm(q4g_stream_t s, const q4a_mm & a, int ks, float * x_buf, float * z_buf) {
    const q4_fitq_desc & d = *a.w.fq;
    const bool           use_pre = (a.pre_xq != nullptr && a.pre_xq_T > 0 && a.tiles != nullptr);
    const int64_t        x_rows  = use_pre ? (int64_t) a.pre_xq_T : (int64_t) a.T;
    auto *               xb      = reinterpret_cast<uint8_t *>(use_pre ? const_cast<float *>(a.pre_xq) : x_buf);
    const uint64_t       xq_b    = fitq_align64((uint64_t) x_rows * (uint64_t) a.w.n_in);
    const uint64_t       xamax_b = fitq_align64((uint64_t) x_rows * 4u);
    int8_t *             xq      = reinterpret_cast<int8_t *>(xb);
    float *              xamax   = reinterpret_cast<float *>(xb + xq_b);
    int32_t *            xsum    = reinterpret_cast<int32_t *>(xb + xq_b + xamax_b);

    auto *         zb     = reinterpret_cast<uint8_t *>(z_buf);
    const uint64_t zero_b = fitq_align64((uint64_t) a.w.n_in);
    const int8_t * zero_x = reinterpret_cast<const int8_t *>(zb);

    if (a.tiles != nullptr) {
        const q4_fitq_slice & sl = d.slices[0];
        if (!use_pre) {
            q4a_fitq_rot_a8 h;
            h.x         = a.x;
            h.ldx       = a.ldx;
            h.cols      = a.cols;
            h.perm      = d.in_perm;
            h.signs     = sl.rot_in > 1 ? d.in_signs : nullptr;
            h.col_sign  = sl.rot_in > 1 && d.n_signs > 1 ? a.col_expert : nullptr;
            h.xq        = xq;
            h.xamax     = xamax;
            h.xsum      = xsum;
            h.K         = sl.K;
            h.rot       = sl.rot_in;
            h.T         = a.T;
            h.swiglu_in = a.swiglu_in && sl.K == 512 && sl.rot_in == 512 && d.in_perm == nullptr;
            q4g_fitq_launch_rot_a8(s, h);
        }

        const int             t_pad = a.tile_max <= 8 ? 8 : 16;
        const uint64_t        acc_b = ks > 1 ? fitq_align64((uint64_t) a.n_tiles * (uint64_t) t_pad *
                                                            (uint64_t) a.w.n_out * 4u)
                                             : 0u;
        q4a_fitq_imma_group   g;
        g.mm            = a;
        g.experts       = a.w.experts;
        g.codes         = d.codes;
        g.units         = d.units;
        g.off_s_row     = sl.off_s_row;
        g.off_out_signs = sl.off_out_signs;
        g.off_payload   = sl.off_payload;
        g.inv_rot       = 1.0f / (127.0f * std::sqrt((float) sl.rot_in) * std::sqrt((float) sl.rot_out));
        g.K             = sl.K;
        g.rot_out       = sl.rot_out;
        g.xq            = xq;
        g.xamax         = xamax;
        g.xsum          = xsum;
        g.zero_x        = zero_x;
        g.tok_div       = use_pre ? a.tok_div : 0;
        g.ks            = a.tile_max <= 16 ? ks : 1;
        g.t_pad         = t_pad;
        g.acc           = g.ks > 1 ? reinterpret_cast<int32_t *>(zb + zero_b) : nullptr;
        g.cnt           = g.ks > 1 ? reinterpret_cast<uint32_t *>(zb + zero_b + acc_b) : nullptr;

        if (a.tile_max <= 8) {
            auto * km = g.ks == 1 ? q4k_fitq_imma_gmv_kernel<1, true>(d) : q4k_fitq_imma_gmv_kernel<1, false>(d);
            Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) g.ks, (unsigned) a.n_tiles), dim3(128u),
                      q4kf_imma_mv_lds(1), s, g);
        } else if (a.tile_max <= 16) {
            auto * km = q4k_fitq_imma_gmv_kernel<2>(d);
            Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) g.ks, (unsigned) a.n_tiles), dim3(128u),
                      q4kf_imma_mv_lds(2), s, g);
        } else if (a.tile_max > 64) {
            size_t lds = q4kf_imma_gemm256_lds;
            auto * kp  = q4k_fitq_imma_gpre256_kernel(d, &lds);
            Q4_LAUNCH(kp, dim3((unsigned) (a.w.n_out / 128), (unsigned) a.n_tiles, 1u), dim3(256u), lds, s, g);
        } else {
            auto * kp = q4k_fitq_imma_gpre_kernel(d);
            Q4_LAUNCH(kp, dim3((unsigned) (a.w.n_out / 128), (unsigned) a.n_tiles, 1u), dim3(128u), q4kf_imma_gemm_lds,
                      s, g);
        }
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }

    const q4_fitq_slice & sl   = d.slices[a.w.fq_slice];
    const int             nsig = d.n_signs > 0 ? d.n_signs : 1;
    const uint32_t *      signs =
        sl.rot_in > 1 && d.in_signs != nullptr
            ? d.in_signs + (uint64_t) (a.w.fq_slice % nsig) * (uint64_t) ((sl.K + 31) / 32)
            : nullptr;

    const bool    bf16_out = (a.epi & 16) != 0;
    const bool    bf16_in  = (a.epi & 32) != 0;
    const int32_t base_epi = a.epi & 15;

    q4a_fitq_rot_a8 h;
    h.x       = a.x;
    h.ldx     = a.ldx;
    h.cols    = a.cols;
    h.perm    = d.in_perm;
    h.signs   = signs;
    h.xq      = xq;
    h.xamax   = xamax;
    h.xsum    = xsum;
    h.K       = sl.K;
    h.rot     = sl.rot_in;
    h.T       = a.T;
    h.in_bf16 = bf16_in && sl.K == 4096 && sl.rot_in == 4096;
    q4g_fitq_launch_rot_a8(s, h);

    const int      t_pad = a.T <= 8 ? 8 : 16;
    const uint64_t acc_b = (a.T <= 16 && ks > 1) ? fitq_align64((uint64_t) t_pad * (uint64_t) a.w.n_out * 4u) : 0u;
    q4a_fitq_imma  m;
    m.mm            = a;
    m.mm.epi        = base_epi;
    m.span          = a.w.data;
    m.off_s_row     = sl.off_s_row;
    m.off_out_signs = sl.off_out_signs;
    m.off_payload   = sl.off_payload;
    m.g_scale       = (sl.code >= 0 ? sl.unit : 1.0f) /
                      (127.0f * std::sqrt((float) sl.rot_in) * std::sqrt((float) sl.rot_out));
    m.centre        = fitq_centre_host(sl.code);
    m.K             = sl.K;
    m.rot_out       = sl.rot_out;
    m.rows_map      = d.rows_map;
    m.xq            = xq;
    m.xamax         = xamax;
    m.xsum          = xsum;
    m.zero_x        = zero_x;
    m.ks            = a.T <= 16 ? ks : 1;
    m.acc           = m.ks > 1 ? reinterpret_cast<int32_t *>(zb + zero_b) : nullptr;
    m.cnt           = m.ks > 1 ? reinterpret_cast<uint32_t *>(zb + zero_b + acc_b) : nullptr;

    const bool dense_fast = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                            base_epi == q4_epi_none && (a.ldy & 3) == 0 && (((uintptr_t) a.y & 15u) == 0u);
    if (a.T <= 8) {
        auto * km = m.ks == 1 ? q4k_fitq_imma_mv_kernel<1, true>(sl.code) : q4k_fitq_imma_mv_kernel<1, false>(sl.code);
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) m.ks, 1u), dim3(128u), q4kf_imma_mv_lds(1), s, m);
    } else if (a.T <= 16) {
        auto * km = q4k_fitq_imma_mv_kernel<2>(sl.code);
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) m.ks, 1u), dim3(128u), q4kf_imma_mv_lds(2), s, m);
    } else if (a.T >= 64 && dense_fast) {
        auto * kg = bf16_out ? q4k_fitq_imma_gemm256_kernel<true>(sl.code)
                             : q4k_fitq_imma_gemm256_kernel<false>(sl.code);
        Q4_LAUNCH(kg, dim3((unsigned) (a.w.n_out / 128), (unsigned) ((a.T + q4kf_imma_tok256 - 1) / q4kf_imma_tok256), 1u),
                  dim3(256u), q4kf_imma_gemm256_lds_of(sl.code), s, m);
    } else {
        auto * kg = q4k_fitq_imma_gemm_kernel(sl.code);
        Q4_LAUNCH(kg, dim3((unsigned) (a.w.n_out / 128), (unsigned) ((a.T + q4kf_imma_tok - 1) / q4kf_imma_tok), 1u),
                  dim3(128u), q4kf_imma_gemm_lds, s, m);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_fitq_imma_moe_dyn_scratch(const q4a_mm & a, int x_rows, int max_tiles, int ks, uint64_t * x_floats,
                                   uint64_t * z_floats) {
    const uint64_t xq_b    = fitq_align64((uint64_t) x_rows * (uint64_t) a.w.n_in);
    const uint64_t xamax_b = fitq_align64((uint64_t) x_rows * 4u);
    const uint64_t xsum_b  = fitq_align64((uint64_t) x_rows * 4u);
    *x_floats              = (xq_b + xamax_b + xsum_b + 3u) / 4u;

    const uint64_t zero_b = fitq_align64((uint64_t) a.w.n_in);
    uint64_t       acc_b  = 0u;
    uint64_t       cnt_b  = 0u;
    if (ks > 1 && a.tile_max <= 16) {
        const uint64_t t_pad = a.tile_max <= 8 ? 8u : 16u;
        acc_b                = fitq_align64((uint64_t) max_tiles * t_pad * (uint64_t) a.w.n_out * 4u);
        cnt_b                = fitq_align64((uint64_t) max_tiles * (uint64_t) (a.w.n_out / 128) * 4u);
    }
    *z_floats = (zero_b + acc_b + cnt_b + 3u) / 4u;
}

void q4g_fitq_imma_moe_dyn(q4g_stream_t s, const q4a_mm & a, const int32_t * tok_in, const int32_t * d_meta,
                           int x_rows, int max_tiles, int ks, float * x_buf, float * z_buf, bool bf16_in,
                           bool bf16_out) {
    const q4_fitq_desc &  d       = *a.w.fq;
    const q4_fitq_slice & sl      = d.slices[0];
    auto *                xb      = reinterpret_cast<uint8_t *>(x_buf);
    const uint64_t        xq_b    = fitq_align64((uint64_t) x_rows * (uint64_t) a.w.n_in);
    const uint64_t        xamax_b = fitq_align64((uint64_t) x_rows * 4u);
    int8_t *              xq      = reinterpret_cast<int8_t *>(xb);
    float *               xamax   = reinterpret_cast<float *>(xb + xq_b);
    int32_t *             xsum    = reinterpret_cast<int32_t *>(xb + xq_b + xamax_b);

    auto *         zb     = reinterpret_cast<uint8_t *>(z_buf);
    const uint64_t zero_b = fitq_align64((uint64_t) a.w.n_in);
    const int8_t * zero_x = reinterpret_cast<const int8_t *>(zb);

    q4a_fitq_rot_a8 h;
    h.x        = a.x;
    h.ldx      = a.ldx;
    h.cols     = nullptr;
    h.perm     = d.in_perm;
    h.signs    = sl.rot_in > 1 ? d.in_signs : nullptr;
    h.col_sign = (tok_in == nullptr && sl.rot_in > 1 && d.n_signs > 1) ? a.col_expert : nullptr;
    h.xq       = xq;
    h.xamax    = xamax;
    h.xsum     = xsum;
    h.K         = sl.K;
    h.rot       = sl.rot_in;
    h.T         = x_rows;
    h.d_n_rows  = tok_in == nullptr ? d_meta : nullptr;
    h.swiglu_in = a.swiglu_in && sl.K == 512 && sl.rot_in == 512 && d.in_perm == nullptr;
    h.in_bf16   = bf16_in && sl.K == 512 && sl.rot_in == 512 && d.in_perm == nullptr;
    q4g_fitq_launch_rot_a8(s, h);

    const int           t_pad = a.tile_max <= 8 ? 8 : 16;
    const int           eff_k = a.tile_max <= 16 ? ks : 1;
    const bool          use_bf16_out = bf16_out && a.tile_max > 16 && a.y2 == nullptr && a.col_scale == nullptr &&
                                       a.epi == q4_epi_none && (a.ldy & 3) == 0 && (((uintptr_t) a.y & 15u) == 0u);
    const uint64_t      acc_b = eff_k > 1 ? fitq_align64((uint64_t) max_tiles * (uint64_t) t_pad *
                                                         (uint64_t) a.w.n_out * 4u)
                                          : 0u;
    q4a_fitq_imma_group g;
    g.mm            = a;
    g.experts       = a.w.experts;
    g.codes         = d.codes;
    g.units         = d.units;
    g.off_s_row     = sl.off_s_row;
    g.off_out_signs = sl.off_out_signs;
    g.off_payload   = sl.off_payload;
    g.inv_rot       = 1.0f / (127.0f * std::sqrt((float) sl.rot_in) * std::sqrt((float) sl.rot_out));
    g.K             = sl.K;
    g.rot_out       = sl.rot_out;
    g.xq            = xq;
    g.xamax         = xamax;
    g.xsum          = xsum;
    g.zero_x        = zero_x;
    g.tok_in        = tok_in;
    g.d_meta        = d_meta;
    g.dense_out     = true;
    g.bf16_out      = use_bf16_out;
    g.ks            = eff_k;
    g.t_pad         = t_pad;
    g.acc           = eff_k > 1 ? reinterpret_cast<int32_t *>(zb + zero_b) : nullptr;
    g.cnt           = eff_k > 1 ? reinterpret_cast<uint32_t *>(zb + zero_b + acc_b) : nullptr;

    if (a.tile_max <= 8) {
        auto * km = eff_k == 1 ? q4k_fitq_imma_gmv_kernel<1, true>(d) : q4k_fitq_imma_gmv_kernel<1, false>(d);
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) eff_k, (unsigned) max_tiles), dim3(128u),
                  q4kf_imma_mv_lds(1), s, g);
    } else if (a.tile_max <= 16) {
        auto * km = q4k_fitq_imma_gmv_kernel<2>(d);
        Q4_LAUNCH(km, dim3((unsigned) (a.w.n_out / 128), (unsigned) eff_k, (unsigned) max_tiles), dim3(128u),
                  q4kf_imma_mv_lds(2), s, g);
    } else {
        size_t         lds = q4kf_imma_gemm256_lds;
        auto *         kp  = use_bf16_out ? q4k_fitq_imma_gpre256_kernel<true>(d, &lds)
                                          : q4k_fitq_imma_gpre256_kernel<false>(d, &lds);
        const unsigned gy  = (unsigned) std::min(1024, std::max(1, max_tiles));
        Q4_LAUNCH(kp, dim3((unsigned) (a.w.n_out / 128), gy, 1u), dim3(256u), lds, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

static void q4g_fitq_imma_check() {
    q4g_check_kernel(&q4k_fitq_repack_packed_entry<256>, 256, "q4k_fitq_repack_packed<256>");
    q4g_check_kernel(&q4k_fitq_repack_plain8_entry<256>, 256, "q4k_fitq_repack_plain8<256>");
    q4g_check_kernel(&q4k_fitq_copy_u4_entry<256>, 256, "q4k_fitq_copy_u4<256>");
    q4g_check_kernel(&q4k_fitq_rot_a8_2048_entry<256>, 256, "q4k_fitq_rot_a8_2048<256>");
    q4g_check_kernel(&q4k_fitq_rot_a8_512_entry<64>, 64, "q4k_fitq_rot_a8_512<64>");
    q4g_check_kernel(&q4k_fitq_rot_a8_512_warp_entry<32, false>, 32, "q4k_fitq_rot_a8_512_warp<32,F32>");
    q4g_check_kernel(&q4k_fitq_rot_a8_512_warp_entry<32, true>, 32, "q4k_fitq_rot_a8_512_warp<32,BF16>");
    q4g_check_kernel(&q4k_fitq_rot_a8_512_warp_entry<256, false>, 256, "q4k_fitq_rot_a8_512_warp<256,F32>");
    q4g_check_kernel(&q4k_fitq_rot_a8_512_warp_entry<256, true>, 256, "q4k_fitq_rot_a8_512_warp<256,BF16>");
    q4g_check_kernel(&q4k_fitq_rot_a8_4096_entry<256, false>, 256, "q4k_fitq_rot_a8_4096<256,F32>");
    q4g_check_kernel(&q4k_fitq_rot_a8_4096_entry<256, true>, 256, "q4k_fitq_rot_a8_4096<256,BF16>");
    q4g_check_kernel(&q4k_fitq_rot_a8_gen_entry<256>, 256, "q4k_fitq_rot_a8_gen<256>");
    for (int c = -1; c <= 6; ++c) {
        q4g_check_kernel(q4k_fitq_imma_mv_kernel<1, false>(c), 128, "q4k_fitq_imma_mv<CODE, 1>");
        q4g_check_kernel(q4k_fitq_imma_mv_kernel<1, true>(c), 128, "q4k_fitq_imma_mv<CODE, 1, KS1>");
        q4g_check_kernel(q4k_fitq_imma_mv_kernel<2>(c), 128, "q4k_fitq_imma_mv<CODE, 2>");
        q4g_check_kernel(q4k_fitq_imma_gemm_kernel(c), 128, "q4k_fitq_imma_gemm<CODE>");
        auto * k256 = q4k_fitq_imma_gemm256_kernel<false>(c);
        q4g_check_kernel(k256, 256, "q4k_fitq_imma_gemm256<CODE>");
        q4g_prefer_max_smem(k256);
        auto * k256b = q4k_fitq_imma_gemm256_kernel<true>(c);
        q4g_check_kernel(k256b, 256, "q4k_fitq_imma_gemm256<CODE,BF16>");
        q4g_prefer_max_smem(k256b);
    }
    q4g_check_kernel(&q4k_fitq_imma_gmv_entry<1, false>, 128, "q4k_fitq_imma_gmv<1>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_entry<1, true>, 128, "q4k_fitq_imma_gmv<1,KS1>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_c26_entry<1, true>, 128, "q4k_fitq_imma_gmv_c26<1,KS1>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_entry<2>, 128, "q4k_fitq_imma_gmv<2>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_c26_entry<1>, 128, "q4k_fitq_imma_gmv_c26<1>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_c26_entry<2>, 128, "q4k_fitq_imma_gmv_c26<2>");
    q4g_check_kernel(&q4k_fitq_imma_gmv_code_entry<4, 1>, 128, "q4k_fitq_imma_gmv_code<4,1>");
    q4g_check_kernel(&q4k_fitq_imma_gpre_code_entry<4>, 128, "q4k_fitq_imma_gpre_code<4>");
    q4g_check_kernel(&q4k_fitq_imma_gpre_c26_entry, 128, "q4k_fitq_imma_gpre_c26");
    q4g_check_kernel(&q4k_fitq_imma_gpre_entry, 128, "q4k_fitq_imma_gpre");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_code_entry<2, false>, 256, "q4k_fitq_imma_gpre256_code<2>");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_code_entry<4, false>, 256, "q4k_fitq_imma_gpre256_code<4>");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_c26_entry<false>, 256, "q4k_fitq_imma_gpre256_c26");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_entry<false>, 256, "q4k_fitq_imma_gpre256");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_code_entry<2, true>, 256, "q4k_fitq_imma_gpre256_code<2,BF16>");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_code_entry<4, true>, 256, "q4k_fitq_imma_gpre256_code<4,BF16>");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_c26_entry<true>, 256, "q4k_fitq_imma_gpre256_c26<BF16>");
    q4g_check_kernel(&q4k_fitq_imma_gpre256_entry<true>, 256, "q4k_fitq_imma_gpre256<BF16>");
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<-1, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<0, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<1, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<2, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<3, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<4, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<5, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<6, false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_c26_entry<false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_entry<false>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<-1, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<0, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<1, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<2, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<3, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<4, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<5, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_code_entry<6, true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_c26_entry<true>);
    q4g_prefer_max_smem(&q4k_fitq_imma_gpre256_entry<true>);
}

void q4g_fitq_check() {
    q4g_check_kernel(&q4k_fitq_in_entry<q4k_fitq_in_nt>, q4k_fitq_in_nt, "q4k_fitq_in<256>");
    for (int c = -1; c <= 6; ++c) {
        q4g_check_kernel(q4k_fitq_mm_kernel(c), q4k_fitq_mm_nt, "q4k_fitq_mm<256, CODE>");
    }
    q4g_check_kernel(&q4k_fitq_out_entry<q4k_fitq_out_nt, true>, q4k_fitq_out_nt, "q4k_fitq_out<128>");
    q4g_check_kernel(&q4k_fitq_out_entry<q4k_fitq_out_nt, false>, q4k_fitq_out_nt, "q4k_fitq_out<128>");
    q4g_check_kernel(&q4k_fitq_colstat_entry<q4k_fitq_in_nt>, q4k_fitq_in_nt, "q4k_fitq_colstat<256>");
    for (int c = -1; c <= 6; ++c) {
        q4g_check_kernel(q4k_fitq_gemm_kernel(c), q4k_fitq_mm_nt, "q4k_fitq_gemm<256, CODE>");
    }
    q4g_check_kernel(&q4k_fitq_gemm_out_entry<q4k_fitq_out_nt, true>, q4k_fitq_out_nt, "q4k_fitq_gemm_out<128>");
    q4g_check_kernel(&q4k_fitq_gemm_out_entry<q4k_fitq_out_nt, false>, q4k_fitq_out_nt, "q4k_fitq_gemm_out<128>");
    q4g_check_kernel(&q4k_fitq_ggemm_entry<q4k_fitq_mm_nt>, q4k_fitq_mm_nt, "q4k_fitq_ggemm<256>");
    q4g_check_kernel(&q4k_fitq_gout_entry<q4k_fitq_out_nt>, q4k_fitq_out_nt, "q4k_fitq_gout<128>");
    q4g_check_kernel(&q4k_fitq_gmv_entry<q4k_fitq_mm_nt>, q4k_fitq_mm_nt, "q4k_fitq_gmv<256>");
    q4g_check_kernel(&q4k_fitq_gmv_out_entry<q4k_fitq_out_nt>, q4k_fitq_out_nt, "q4k_fitq_gmv_out<128>");
    q4g_fitq_imma_check();
}
