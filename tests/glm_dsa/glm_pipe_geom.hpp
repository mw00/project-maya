// tests/glm_dsa/glm_pipe_geom.hpp - the GLM-5.3 744B DSA geometry preset of glm_state_layout_test.cpp's glm53(), as
// one inline helper (hc 1, or mhc ? 4 : 1 for the mHC arena check).  Spliced verbatim from that test, so the numbers
// stay the verified ones; see tests/glm_dsa/glm_pipe_embed_spill_test.cpp for the checks that read it.
#pragma once

#include "maya/core/glm_model.hpp"

using maya::core::Glm5Geometry;
using maya::core::GlmArch;
using maya::core::GlmIdxKind;

inline Glm5Geometry glm53(bool mhc) {
    Glm5Geometry g;
    g.arch = GlmArch::GlmDsa;
    g.n_embd = 6144;
    g.n_layers = 78;
    g.nextn = 1;
    g.n_head = 64;
    g.n_head_kv.assign(78, 1);
    g.q_lora = 2048;
    g.kv_lora = 512;
    g.qk_nope = 192;
    g.qk_rope = 64;
    g.v_head = 256;
    g.idx_heads = 32;
    g.idx_key = 128;
    g.idx_top_k = 2048;
    g.idx_kpool = 1;
    g.idx_select_tail = 0;
    g.idx_rope = 64;
    g.idx_kind = GlmIdxKind::Token;
    g.hc = mhc ? 4 : 1;
    g.indexer_full.assign(79, 0);
    for (int il = 0; il < 79; ++il) g.indexer_full[(size_t) il] = il < 2 || (il - 2) % 4 == 0 || il == 78;
    g.n_expert = 256;
    g.dense_lead = 3;
    return g;
}
