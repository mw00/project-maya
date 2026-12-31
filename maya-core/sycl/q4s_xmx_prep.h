// Project Maya - Maya-Core
//
// q4s_xmx_prep.h - Shared POD argument structs and launchers for XMX F16 prep/dequant kernels (compiled for all
// SYCL targets in Q4_SYCL_TARGETS) and Xe1 Alchemist (acm_g10/acm_g11/acm_g12) SG=8 XMX GEMM kernels.

#pragma once

#include "../gpu/q4a_hc.h"
#include "../gpu/q4a_mm.h"
#include "../gpu/q4k_gemm_tc.h"
#include "q4_sycl.h"

#include <cstdint>

namespace q4s_xmx {

struct tc_gemm_args {
    q4a_mm           mm;
    const uint16_t * w16;
    const uint16_t * w16_lo;
    const float *    inv_wr;
    const uint16_t * x16;
    const uint16_t * x16_lo;
    const float *    inv_cs;
    int32_t          row_off;
    int32_t          n_rows;
    int32_t          nr_pad;
    int32_t          t_pad;
    int32_t          ldk;
    int32_t          is_f8;
};

struct tc_hcmix_args {
    const uint16_t * w16;
    const float *    inv_wr;
    const uint16_t * x16;
    const float *    inv_cs;
    const float *    xn;
    float *          mixed;
    int32_t          ldx;
    int32_t          ldm;
    int32_t          n_embd;
    int32_t          T;
    int32_t          t_pad;
    int32_t          ldk;
    float            alpha;
};

struct pf_x_args {
    const float *   x;
    const int32_t * cols;
    int32_t         ldx;
    int32_t         n_in;
    int32_t         ldk;
    int32_t         T;
    uint16_t *      x16;
    float *         inv_cs;
    int32_t         x_div     = 1;  // >1 when cols holds slot index t*x_div + j and x is indexed by token t
    int32_t         x_rows    = 0;  // upper bound on input rows in x (>0)
    int32_t         max_slots = 0;  // upper bound on physical slot index cols[t] (>0; 0 defaults to T)
};

struct head_x_args {
    const float * x;
    int32_t       H;
    int32_t       T;
    int32_t       t_pad;
    int32_t       ldx_h;
    int32_t       n_in;
    int32_t       ldk;
    uint16_t *    x16;
    float *       inv_cs;
};

struct head_w_args {
    q4_wdesc   w;
    int32_t    H;
    int32_t    nr_pad;
    int32_t    ldk;
    uint16_t * w16;
    float *    inv_wr;
};

struct head_hgemm_args {
    const uint16_t * w16;
    const float *    inv_wr;
    const uint16_t * x16;
    const float *    inv_cs;
    float *          out;
    int32_t          H;
    int32_t          T;
    int32_t          t_pad;
    int32_t          n_out;
    int32_t          nr_pad;
    int32_t          ldk;
    int32_t          ldy_h;
    float            scale;
};

struct pf_prep_args {
    const int32_t * tiles;
    int32_t             n_tiles;
    int32_t             slab_e;
    int32_t             n_slabs;
    int32_t             max_experts = 0;
    int32_t             total_cols  = 0;
    int32_t *           uniq_exp;
    int32_t *           tile_eloc;
    int32_t *           slab_u0;
    int32_t *           slab_un;
    int32_t *           slab_t0;
    int32_t *           slab_t1;
};

struct pf_wslab_args {
    q4_wdesc        w;
    const int32_t * uniq_exp;
    const int32_t * slab_u0;
    const int32_t * slab_un;
    uint16_t *      w16;
    float *         inv_wr;
    int32_t         slab_idx;
    int32_t         slab_e;
    int32_t         nr_pad;
    int32_t         max_experts = 0;
    int32_t         ldk;
};

struct pf_hgemm_args {
    q4a_mm           mm;
    const uint16_t * w16;
    const float *    inv_wr;
    const uint16_t * x16;
    const float *    inv_cs;
    const int32_t *  tile_eloc;
    const int32_t *  slab_t0;
    const int32_t *  slab_t1;
    int32_t          slab_idx;
    int32_t          nr_pad;
    int32_t          ldk;
    int32_t          is_f8;
};

}  // namespace q4s_xmx

// Multi-target SG=16 F16 prep and dequant launchers (maya-core/sycl/q4s_xmx_prep.cpp)
void q4s_prep_x_to_f16(sycl::queue & q, const q4a_tc_x & a, int32_t t_pad, bool split);
void q4s_prep_w_to_f16(sycl::queue & q, const q4a_tc_w & a, int32_t nr_pad, bool split);
void q4s_prep_pf_x_to_f16(sycl::queue & q, const q4s_xmx::pf_x_args & a, int32_t t_pad);
void q4s_prep_pf_slab_prep(sycl::queue & q, const q4s_xmx::pf_prep_args & a);
void q4s_prep_pf_w_slab(sycl::queue & q, const q4s_xmx::pf_wslab_args & a);
void q4s_prep_head_x_to_f16(sycl::queue & q, const q4s_xmx::head_x_args & a);
void q4s_prep_head_w_to_f16(sycl::queue & q, const q4s_xmx::head_w_args & a);
void q4s_prep_hcmix_gate(sycl::queue & q, const q4a_tc_hcmix & a);
void q4s_prep_check(sycl::queue & q);

// Xe1 Alchemist (acm_g10/acm_g11/acm_g12) SG=8 XMX launchers (maya-core/sycl/q4s_xmx_xe1.cpp)
bool         q4s_xmx_xe1_ready(sycl::queue & q);
bool         q4s_xmx_xe1_arch_emitted(const char * arch_name);
const char * q4s_xmx_xe1_emitted_targets();
void         q4s_xe1_hgemm(sycl::queue & q, const q4s_xmx::tc_gemm_args & a, bool fp22);
void q4s_xe1_hcmix4(sycl::queue & q, const q4s_xmx::tc_hcmix_args & a);
void q4s_xe1_pf_hgemm(sycl::queue & q, const q4s_xmx::pf_hgemm_args & a, int32_t max_tiles_slab);
void q4s_xe1_check(sycl::queue & q);
