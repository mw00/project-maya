// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext.h - internal declarations for the SYCL structural and model-specific *_ext launchers
// (q4s_ext_struct.cpp, q4s_ext_ik2.cpp, q4s_ext_nc.cpp, q4s_ext_glm53.cpp, q4s_ext_ds4.cpp, q4s_ext_hy4.cpp).
#pragma once

#include "../gpu/q4a_dflash2.h"
#include "../gpu/q4a_ds4.h"
#include "../gpu/q4a_glm53.h"
#include "../gpu/q4a_hy4.h"
#include "../gpu/q4a_ik2.h"
#include "../gpu/q4a_moe.h"
#include "../gpu/q4a_nc.h"
#include "../include/maya/core_blocks.h"

#include <sycl/sycl.hpp>

// Structural *_ext hooks + 512-expert router (q4s_ext_struct.cpp)
bool q4s_router_512_supported(const q4a_router & a);
void q4s_router_512(sycl::queue & q, const q4a_router & a);
void q4s_norm_rope_ext(sycl::queue & q, const maya_norm_rope_desc & d);
void q4s_epilogue_ext(sycl::queue & q, const maya_epilogue_desc & d);
void q4s_kda_ext(sycl::queue & q, const maya_kda_desc & d);
void q4s_mla_ext(sycl::queue & q, const maya_mla_desc & d);
void q4s_msa_ext(sycl::queue & q, const maya_msa_desc & d);
void q4s_swa_ext(sycl::queue & q, const maya_swa_desc & d);
void q4s_hc_stream_ext(sycl::queue & q, const maya_hc_stream_desc & d);
void q4s_kv_step_ext(sycl::queue & q, const maya_kv_step_desc & d);
void q4s_dflash2_conv(sycl::queue & q, const q4a_dflash2_conv & a);
void q4s_dflash2_selector(sycl::queue & q, const q4a_dflash2_selector & a);
void q4s_dflash2_attn(sycl::queue & q, const q4a_dflash2_attn & a);
void q4s_ext_struct_check(sycl::queue & q);

// Optional execution context passed from q4s_backend.cpp so plug-in SYCL launchers can route
// busy-expert and dense/head prefill through shared device XMX scratch while honoring --repeatable.
struct q4s_ext_ctx {
    void * (*get_scratch)(void * opaque, int dev, size_t bytes) = nullptr;
    size_t (*scratch_bytes)(void * opaque, int dev)             = nullptr;
    uint64_t (*scratch_gen)(void * opaque, int dev)             = nullptr;
    void * opaque                                               = nullptr;
    int    dev                                                  = 0;
    size_t l2_bytes                                             = 0;
    bool   prompt_fast                                          = false;
    bool   fast                                                 = false;
    bool   repeatable                                           = false;
    bool   recording                                            = false;
};

// Model-specific *_ext hooks
void q4s_ik2_ext(sycl::queue & q, const q4a_ik2 & a, const q4s_ext_ctx * ctx = nullptr);
void q4s_ik2_ext_check(sycl::queue & q);

void q4s_nc_ext(sycl::queue & q, const q4a_nc & a, const q4s_ext_ctx * ctx = nullptr);
void q4s_nc_ext_check(sycl::queue & q);

void q4s_glm53_ext(sycl::queue & q, const q4a_glm53 & a, const q4s_ext_ctx * ctx = nullptr);
void q4s_glm53_ext_check(sycl::queue & q);

void q4s_ds4_ext(sycl::queue & q, const q4a_ds4 & a, const q4s_ext_ctx * ctx = nullptr);
void q4s_ds4_ext_check(sycl::queue & q);

void q4s_hy4_ext(sycl::queue & q, const q4a_hy4 & a, const q4s_ext_ctx * ctx = nullptr);
void q4s_hy4_ext_check(sycl::queue & q);
