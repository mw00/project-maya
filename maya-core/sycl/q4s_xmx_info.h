// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4s_xmx_info.h - Shared host-facing Intel SYCL XMX image metadata and slab-budget policy declarations.
// Included by both sycl/q4s_xmx.h and host tests so there is a single source of truth across AOT,
// generic-only, and non-SG16 SYCL builds.

#pragma once

#include <cstddef>
#include <cstdint>

struct q4s_xmx_image_info {
    bool         xmx_ready               = false;
    bool         xe2_matched             = false;
    bool         xe1_matched             = false;
    const char * device_arch             = "unknown";
    const char * emitted_xe2_targets     = "";
    const char * emitted_xe1_targets     = "";
    const char * emitted_generic_targets = "";
    const char * fallback_reason         = "xmx_not_built_generic_fallback";
};

struct q4s_xmx_selftest_status {
    bool         prep_ran    = false;
    bool         slab_ran    = false;
    const char * skip_reason = "";
};

struct q4s_debug_counters {
    uint64_t paired_q8_launches        = 0;
    uint64_t paired_mxfp4_launches     = 0;
    uint64_t paired_nvfp4_launches     = 0;
    uint64_t paired_iq2s_launches      = 0;
    uint64_t moe_down_grouped_attempts = 0;
    uint64_t moe_down_grouped_ok       = 0;
    uint64_t moe_down_direct_slots     = 0;
    uint64_t moe_down_combines         = 0;
    uint64_t tc_scratch_gen_total      = 0;
    uint64_t tc_graph_pins_active      = 0;
};

q4s_xmx_image_info      q4s_xmx_image_status_for_arch(const char * arch_name);
size_t                  q4s_xmx_pf_slab_budget_for(uint64_t vram_bytes, bool integrated, size_t l2_bytes = 0);
q4s_xmx_selftest_status q4s_xmx_run_prep_and_slab_selftests();
q4s_debug_counters      q4s_get_debug_counters();
void                    q4s_note_paired_mm_launch(uint32_t wtype);

#if defined(SYCL_LANGUAGE_VERSION)
#    include <sycl/sycl.hpp>
#    if defined(Q4_CASE_SCOPE) && !defined(Q4_SYCL_HAS_XMX) && !defined(Q4_SYCL_XMX)
inline bool               q4s_xmx_ready(sycl::queue &) { return false; }
inline q4s_xmx_image_info q4s_xmx_image_status(sycl::queue &) { return q4s_xmx_image_info{}; }
#    else
bool               q4s_xmx_ready(sycl::queue & q);
q4s_xmx_image_info q4s_xmx_image_status(sycl::queue & q);
#    endif
#endif
