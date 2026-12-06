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

#include <algorithm>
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
}
