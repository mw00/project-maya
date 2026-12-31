// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - qwen4moe
//
// metal/q4m_structs.h - every struct the host passes to a Metal kernel, as one list: the context compares each one's
// size and alignment under the host compiler with the Metal compiler's (kernel q4m_sizes, metal/q4m_sizes.metal) when
// it starts, so a struct laid out differently by the two compilers is refused before any kernel reads it. (q4a_hc_mix_gate
// is defined in the body header gpu/q4k_hc.h, which the host side of Metal does not read: it holds pointers and ints.)
#pragma once

#include "../gpu/q4a_attn.h"
#include "../gpu/q4a_fb.h"
#include "../gpu/q4a_gdn.h"
#include "../gpu/q4a_hc.h"
#include "../gpu/q4a_head.h"
#include "../gpu/q4a_mm.h"
#include "../gpu/q4a_moe.h"
#include "../gpu/q4a_norm.h"
#include "../gpu/q4a_ple.h"
#include "../gpu/q4a_selftest.h"
#include "q4m_args.h"

#define Q4M_STRUCTS(X)                                                                                       \
    X(q4a_mm) X(q4a_decode) X(q4a_norm) X(q4a_rope) X(q4a_elem) X(q4a_steer) X(q4a_hc_mix) X(q4a_hc_combine)  \
    X(q4a_router) X(q4a_moe) X(q4a_attn_prep) X(q4a_attn) X(q4a_qsa_pool) X(q4a_qsa_sel)   \
    X(q4a_gdn) X(q4a_ple) X(q4a_head) X(q4a_selftest) X(q4a_fb) X(q4m_copy_args) X(q4m_fill_args)
