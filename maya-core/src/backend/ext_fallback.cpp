// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "q4_dev.h"

void q4_dev_ops::norm_rope_ext(const q4_launch &, const maya_norm_rope_desc & a) {
    if (maya_core_ref_norm_rope(&a) != 0) throw q4::error("norm_rope_ext reference refused the descriptor");
}

void q4_dev_ops::epilogue_ext(const q4_launch &, const maya_epilogue_desc & a) {
    if (maya_core_ref_epilogue(&a) != 0) throw q4::error("epilogue_ext reference refused the descriptor");
}

void q4_dev_ops::kda_ext(const q4_launch &, const maya_kda_desc & a) {
    if (maya_core_ref_kda(&a) != 0) throw q4::error("kda_ext reference refused the descriptor");
}

void q4_dev_ops::mla_ext(const q4_launch &, const maya_mla_desc & a) {
    if (maya_core_ref_mla(&a) != 0) throw q4::error("mla_ext reference refused the descriptor");
}

void q4_dev_ops::msa_ext(const q4_launch &, const maya_msa_desc & a) {
    if (maya_core_ref_msa(&a) != 0) throw q4::error("msa_ext reference refused the descriptor");
}

void q4_dev_ops::swa_ext(const q4_launch &, const maya_swa_desc & a) {
    if (maya_core_ref_swa(&a) != 0) throw q4::error("swa_ext reference refused the descriptor");
}

void q4_dev_ops::hc_stream_ext(const q4_launch &, const maya_hc_stream_desc & a) {
    if (maya_core_ref_hc_stream(&a) != 0) throw q4::error("hc_stream_ext reference refused the descriptor");
}

void q4_dev_ops::kv_step_ext(const q4_launch &, const maya_kv_step_desc & a) {
    if (maya_core_ref_kv_step(&a) != 0) throw q4::error("kv_step_ext reference refused the descriptor");
}

void q4_dev_ops::ik2_ext(const q4_launch &, const q4a_ik2 &) {
    throw q4::error("ik2_ext is not implemented by this backend");
}

void q4_dev_ops::nc_ext(const q4_launch &, const q4a_nc &) {
    throw q4::error("nc_ext is not implemented by this backend");
}

void q4_dev_ops::glm53_ext(const q4_launch &, const q4a_glm53 &) {
    throw q4::error("glm53_ext is not implemented by this backend");
}

void q4_dev_ops::ds4_ext(const q4_launch &, const q4a_ds4 &) {
    throw q4::error("ds4_ext is not implemented by this backend");
}

void q4_dev_ops::hy4_ext(const q4_launch &, const q4a_hy4 &) {
    throw q4::error("hy4_ext is not implemented by this backend");
}
