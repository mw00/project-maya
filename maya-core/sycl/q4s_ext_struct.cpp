// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_ext_struct.cpp - SYCL launchers for the 8 structural *_ext hooks and 512-expert router
// (norm_rope_ext, epilogue_ext, kda_ext, mla_ext, msa_ext, swa_ext, hc_stream_ext, kv_step_ext, router_512),
// reusing the portable Q4_DEV bodies of gpu/q4k_w12.h, gpu/q4k_w34.h, and gpu/q4k_w567.h.

#include "../gpu/q4k_w567.h"
#include "q4s_ext.h"
#include "q4s_trig.h"

#include <string>

template <int NT> class q4s_k_router_512;
template <int NT> class q4s_k_epilogue_ext;
template <int NT> class q4s_k_kda_reg64;
template <int NT> class q4s_k_kda_gen;
template <int NT> class q4s_k_mla_decode;
template <int NT> class q4s_k_mla_prefill;
template <int NT> class q4s_k_swa_ext;
template <int NT> class q4s_k_hc_stream_ext;
template <int NT> class q4s_k_kv_step_plain;
template <int NT> class q4s_k_kv_step_hadamard;
template <int NT> class q4s_k_norm_rope_ext;
template <int NT> class q4s_k_msa_ext;
template <int NT> class q4s_k_dflash2_conv;
template <int NT> class q4s_k_dflash2_selector_proj;
template <int NT> class q4s_k_dflash2_selector_score;
template <int NT> class q4s_k_dflash2_kv_store;
template <int NT> class q4s_k_dflash2_attn;

namespace {

// SYCL override for q4k_norm_rope_ext using exact FP32 q4s_cosf/q4s_sinf (no fp64 aspect).
template <int NT>
Q4_DEV void q4s_norm_rope_ext_body(const q4_item & it, unsigned char * lds, const maya_norm_rope_desc d) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4s_norm_rope_ext_body: NT multiple of 64");
    const uint32_t streams = (d.hc_streams == 4u) ? 4u : 1u;
    const uint32_t total_r = d.rows * streams;
    const uint32_t tid     = (uint32_t) it.tid();
    const uint32_t cols    = d.cols;
    float * const  red     = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    for (uint32_t rs = (uint32_t) it.bx(); rs < total_r; rs += (uint32_t) it.nbx()) {
        const uint32_t      r   = rs / streams;
        const size_t        off = (size_t) rs * cols;
        const float * const x   = d.x + off;
        float * const       out = d.out + off;

        float mean = 0.0f;
        if (d.norm_kind == MAYA_NORM_LAYER) {
            float s = 0.0f;
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                s = s + x[i];
            }
            mean = q4_block_sum16<NT>(it, s, red) / (float) cols;
            q4_sync(it);
        }

        float sq = 0.0f;
        if (d.norm_kind == MAYA_NORM_LAYER) {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float dv = x[i] - mean;
                sq             = sq + dv * dv;
            }
        } else {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float xv = x[i];
                sq             = sq + xv * xv;
            }
        }
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, sq, red) / (float) cols + d.eps);
        q4_sync(it);

        const bool gemma = (d.norm_kind == MAYA_NORM_GEMMA_RMS);
        for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
            float v = (d.norm_kind == MAYA_NORM_LAYER) ? ((x[i] - mean) * inv) : (x[i] * inv);
            if (d.weight != nullptr) {
                v = v * (gemma ? (1.0f + d.weight[i]) : d.weight[i]);
            }
            if (d.bias != nullptr) {
                v = v + d.bias[i];
            }
            out[i] = v;
        }
        q4_sync(it);

        if (d.rope_kind != MAYA_ROPE_NONE) {
            const int32_t * const pos4 = d.positions + (size_t) r * 4u;
            if (d.rope_kind == MAYA_ROPE_MROPE) {
                uint32_t sec_off = 0u;
                for (uint32_t sec = 0u; sec < 4u; ++sec) {
                    const uint32_t dim = d.sections[sec];
                    if (dim == 0u) {
                        continue;
                    }
                    const uint32_t half = dim >> 1;
                    const float    pos  = (float) pos4[sec];
                    for (uint32_t i = tid; i < half; i += (uint32_t) NT) {
                        const float f  = q4w567_rope_freq(d.rope_kind, i, dim, d.rope_theta, d.rope_freq_scale,
                                                          d.yarn_ext_factor, d.yarn_beta_fast, d.yarn_beta_slow);
                        const float th = pos * f;
                        const float c  = q4s_cosf(th);
                        const float s  = q4s_sinf(th);
                        const float va = out[sec_off + i];
                        const float vb = out[sec_off + half + i];
                        out[sec_off + i]        = va * c - vb * s;
                        out[sec_off + half + i] = va * s + vb * c;
                    }
                    sec_off += dim;
                }
            } else {
                const uint32_t rotated = (d.rope_kind == MAYA_ROPE_FULL) ? cols : d.partial_rotary_dim;
                const uint32_t half    = rotated >> 1;
                const float    pos     = (float) pos4[0];
                for (uint32_t i = tid; i < half; i += (uint32_t) NT) {
                    const float f  = q4w567_rope_freq(d.rope_kind, i, rotated, d.rope_theta, d.rope_freq_scale,
                                                      d.yarn_ext_factor, d.yarn_beta_fast, d.yarn_beta_slow);
                    const float th = pos * f;
                    const float c  = q4s_cosf(th);
                    const float s  = q4s_sinf(th);
                    const float va = out[i];
                    const float vb = out[half + i];
                    out[i]        = va * c - vb * s;
                    out[half + i] = va * s + vb * c;
                }
            }
            q4_sync(it);
        }

        if (d.epilogue != MAYA_EPI_NONE) {
            for (uint32_t i = tid; i < cols; i += (uint32_t) NT) {
                const float av = out[i];
                float       rv = av;
                switch (d.epilogue) {
                    case MAYA_EPI_SILU: rv = q4x_silu(av); break;
                    case MAYA_EPI_SILU_CLAMP: rv = q4w_clamp(q4x_silu(av), d.clamp_lo, d.clamp_hi); break;
                    case MAYA_EPI_GELU: rv = q4w_gelu_tanh(av); break;
                    case MAYA_EPI_SCALE: rv = av * d.scale; break;
                    default: break;
                }
                out[i] = rv;
            }
            q4_sync(it);
        }
    }
}

}  // namespace

bool q4s_router_512_supported(const q4a_router & a) {
    return q4g_router_512_supported(a);
}

void q4s_router_512(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    constexpr int NT  = q4k_router_512_nt;
    const size_t  lds = q4a_router_512_lds(NT, a.k0);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_router_512<NT>>(q4s_range((size_t) a.T, 1u, 1u, (size_t) NT),
                                             [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                 q4k_router_512<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                             });
    });
}

void q4s_epilogue_ext(sycl::queue & q, const maya_epilogue_desc & d) {
    q4a_check_epilogue_ext(d);
    constexpr int NT = q4k_epilogue_nt;
    const size_t  gx = (size_t) ((d.cols + (uint32_t) NT - 1u) / (uint32_t) NT);
    const size_t  gy = (size_t) (d.rows < 65535u ? d.rows : 65535u);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_epilogue_ext<NT>>(q4s_range(gx, gy, 1u, (size_t) NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                   q4k_epilogue_ext<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                               });
    });
}

void q4s_kda_ext(sycl::queue & q, const maya_kda_desc & d) {
    q4a_check_kda_ext(d);
    if (d.head_dim <= 64u) {
        constexpr int NT  = q4k_kda_reg_nt;
        const size_t  lds = q4a_kda_lds(NT, d.head_dim);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_kda_reg64<NT>>(q4s_range((size_t) d.n_head, 1u, 1u, (size_t) NT),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                    q4k_kda_reg64<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                });
        });
    } else {
        constexpr int NT  = q4k_kda_gen_nt;
        const size_t  lds = q4a_kda_lds(NT, d.head_dim);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_kda_gen<NT>>(q4s_range((size_t) d.n_head, 1u, 1u, (size_t) NT),
                                              [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                  q4k_kda_gen<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                              });
        });
    }
}

void q4s_mla_ext(sycl::queue & q, const maya_mla_desc & d) {
    q4a_check_mla_ext(d);
    constexpr int NT = q4k_mla_nt;
    if (q4g_mla_prefill_supported(d) && q4a_mla_prefill_lds(NT, d) <= (size_t) Q4_LDS_MAX &&
        q4s_slm_fits(q, q4a_mla_prefill_lds(NT, d))) {
        const size_t lds = q4a_mla_prefill_lds(NT, d);
        const size_t gy  = (size_t) ((d.tokens + q4k_mla_pf_bq - 1u) / q4k_mla_pf_bq);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_mla_prefill<NT>>(q4s_range((size_t) d.n_head, gy, 1u, (size_t) NT),
                                                  [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                      q4k_mla_prefill<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                  });
        });
    } else {
        const size_t lds = q4a_mla_decode_lds(NT, d);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_mla_decode<NT>>(q4s_range((size_t) d.n_head, (size_t) d.tokens, 1u, (size_t) NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                     q4k_mla_decode<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                 });
        });
    }
}

void q4s_swa_ext(sycl::queue & q, const maya_swa_desc & d) {
    q4a_check_swa_ext(d);
    constexpr int NT  = q4k_swa_nt;
    const size_t  lds = q4a_swa_lds(NT, d.head_dim);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_swa_ext<NT>>(q4s_range((size_t) d.n_head, (size_t) d.tokens, 1u, (size_t) NT),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                              q4k_swa_ext<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                          });
    });
}

void q4s_hc_stream_ext(sycl::queue & q, const maya_hc_stream_desc & d) {
    q4a_check_hc_stream_ext(d);
    constexpr int NT = q4k_hc_stream_nt;
    const size_t  gx = (size_t) ((d.n_embd + (uint32_t) NT - 1u) / (uint32_t) NT);
    const size_t  gy = (size_t) (d.rows < 65535u ? d.rows : 65535u);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_hc_stream_ext<NT>>(q4s_range(gx, gy, 1u, (size_t) NT),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                    q4k_hc_stream_ext<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                });
    });
}

void q4s_kv_step_ext(sycl::queue & q, const maya_kv_step_desc & d) {
    q4a_check_kv_step_ext(d);
    constexpr int NT = q4k_kv_step_nt;
    if (d.op == 2u || d.format == MAYA_KV_FP4_HADAMARD) {
        const size_t lds = q4a_lds_step(0u, (size_t) d.values * sizeof(float));
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_kv_step_hadamard<NT>>(q4s_range(1u, 1u, 1u, (size_t) NT),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                           q4k_kv_step_hadamard<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                       });
        });
        return;
    }
    uint32_t n_items = d.values;
    if (d.op == 0u) {
        if (d.format == MAYA_KV_Q8 || d.format == MAYA_KV_FP8 || d.format == MAYA_KV_MLA_FP8) {
            n_items = d.values / 32u;
        } else if (d.format == MAYA_KV_FP4 || d.format == MAYA_KV_MLA_FP4) {
            n_items = d.values / 16u;
        }
    }
    const size_t gx = (size_t) ((n_items + (uint32_t) NT - 1u) / (uint32_t) NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_kv_step_plain<NT>>(q4s_range(gx > 0u ? gx : 1u, 1u, 1u, (size_t) NT),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                    q4k_kv_step_plain<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                });
    });
}

void q4s_norm_rope_ext(sycl::queue & q, const maya_norm_rope_desc & d) {
    q4a_check_norm_rope_ext(d);
    constexpr int  NT      = q4k_norm_rope_nt;
    const uint32_t streams = (d.hc_streams == 4u) ? 4u : 1u;
    const uint32_t total_r = d.rows * streams;
    const size_t   gx      = (size_t) (total_r < 65535u ? total_r : 65535u);
    const size_t   lds     = q4a_norm_rope_lds(NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_norm_rope_ext<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                    q4s_norm_rope_ext_body<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                                });
    });
}

void q4s_msa_ext(sycl::queue & q, const maya_msa_desc & d) {
    q4a_check_msa_ext(d);
    constexpr int NT  = q4k_msa_nt;
    const size_t  lds = q4a_msa_lds(NT, d.head_dim, d.top_k);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_msa_ext<NT>>(q4s_range((size_t) d.n_head, (size_t) d.tokens, 1u, (size_t) NT),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                              q4k_msa_ext<NT>(q4_item(ndi), q4s_lds_ptr(sm), d);
                                          });
    });
}

void q4s_dflash2_conv(sycl::queue & q, const q4a_dflash2_conv & a) {
    q4a_check_dflash2_conv(a);
    constexpr int NT = q4k_df2_conv_nt;
    const size_t  gx = (size_t) ((a.width + (uint32_t) NT - 1u) / (uint32_t) NT);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_dflash2_conv<NT>>(q4s_range(gx, 1u, 1u, (size_t) NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                   q4k_dflash2_conv<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                               });
    });
}

void q4s_dflash2_selector(sycl::queue & q, const q4a_dflash2_selector & a) {
    q4a_check_dflash2_selector(a);
    constexpr int      NT      = q4k_df2_sel_nt;
    constexpr uint32_t rows_bg = (uint32_t) (NT / 16);
    const size_t       gx1     = (size_t) ((a.rank + rows_bg - 1u) / rows_bg);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_dflash2_selector_proj<NT>>(q4s_range(gx1, (size_t) a.n_levels, 1u, (size_t) NT),
                                                        [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                            q4k_dflash2_selector_proj<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                        });
    });
    const size_t lds2 = q4a_df2_sel_score_lds(a.top_k);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds2), h);
        h.parallel_for<q4s_k_dflash2_selector_score<NT>>(q4s_range((size_t) a.n_levels, 1u, 1u, (size_t) NT),
                                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                                             q4k_dflash2_selector_score<NT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                         });
    });
}

void q4s_dflash2_attn(sycl::queue & q, const q4a_dflash2_attn & a) {
    q4a_check_dflash2_attn(a);
    constexpr int  NT_KV  = q4k_df2_kv_nt;
    const uint32_t stride = a.kv_heads * a.dim;
    const size_t   gx_kv  = (size_t) ((stride + (uint32_t) NT_KV - 1u) / (uint32_t) NT_KV);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(0u), h);
        h.parallel_for<q4s_k_dflash2_kv_store<NT_KV>>(q4s_range(gx_kv, (size_t) a.n_tokens, 1u, (size_t) NT_KV),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT_KV) {
                                                          q4k_dflash2_kv_store<NT_KV>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
    });
    if (a.op == 1u || a.op == 2u) {
        constexpr int NT_AT = q4k_df2_attn_nt;
        const size_t  lds   = q4a_df2_attn_lds(NT_AT, a.dim);
        q.submit([&](sycl::handler & h) {
            q4s_lds_acc sm(q4s_lds_size(lds), h);
            h.parallel_for<q4s_k_dflash2_attn<NT_AT>>(q4s_range((size_t) a.heads, (size_t) a.n_tokens, 1u, (size_t) NT_AT),
                                                      [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT_AT) {
                                                          q4k_dflash2_attn<NT_AT>(q4_item(ndi), q4s_lds_ptr(sm), a);
                                                      });
        });
    }
}

void q4s_ext_struct_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_router_512<q4k_router_512_nt>>(q, q4k_router_512_nt, "q4k_router_512<256>");
    q4s_check_kernel<q4s_k_epilogue_ext<q4k_epilogue_nt>>(q, q4k_epilogue_nt, "q4k_epilogue_ext<256>");
    q4s_check_kernel<q4s_k_kda_reg64<q4k_kda_reg_nt>>(q, q4k_kda_reg_nt, "q4k_kda_reg64<64>");
    q4s_check_kernel<q4s_k_kda_gen<q4k_kda_gen_nt>>(q, q4k_kda_gen_nt, "q4k_kda_gen<128>");
    q4s_check_kernel<q4s_k_mla_decode<q4k_mla_nt>>(q, q4k_mla_nt, "q4k_mla_decode<256>");
    q4s_check_kernel<q4s_k_mla_prefill<q4k_mla_nt>>(q, q4k_mla_nt, "q4k_mla_prefill<256>");
    q4s_check_kernel<q4s_k_swa_ext<q4k_swa_nt>>(q, q4k_swa_nt, "q4k_swa_ext<128>");
    q4s_check_kernel<q4s_k_hc_stream_ext<q4k_hc_stream_nt>>(q, q4k_hc_stream_nt, "q4k_hc_stream_ext<256>");
    q4s_check_kernel<q4s_k_kv_step_plain<q4k_kv_step_nt>>(q, q4k_kv_step_nt, "q4k_kv_step_plain<256>");
    q4s_check_kernel<q4s_k_kv_step_hadamard<q4k_kv_step_nt>>(q, q4k_kv_step_nt, "q4k_kv_step_hadamard<256>");
    q4s_check_kernel<q4s_k_norm_rope_ext<q4k_norm_rope_nt>>(q, q4k_norm_rope_nt, "q4k_norm_rope_ext<256>");
    q4s_check_kernel<q4s_k_msa_ext<q4k_msa_nt>>(q, q4k_msa_nt, "q4k_msa_ext<128>");
    q4s_check_kernel<q4s_k_dflash2_conv<q4k_df2_conv_nt>>(q, q4k_df2_conv_nt, "q4k_dflash2_conv<256>");
    q4s_check_kernel<q4s_k_dflash2_selector_proj<q4k_df2_sel_nt>>(q, q4k_df2_sel_nt, "q4k_dflash2_selector_proj<256>");
    q4s_check_kernel<q4s_k_dflash2_selector_score<q4k_df2_sel_nt>>(q, q4k_df2_sel_nt, "q4k_dflash2_selector_score<256>");
    q4s_check_kernel<q4s_k_dflash2_kv_store<q4k_df2_kv_nt>>(q, q4k_df2_kv_nt, "q4k_dflash2_kv_store<256>");
    q4s_check_kernel<q4s_k_dflash2_attn<q4k_df2_attn_nt>>(q, q4k_df2_attn_nt, "q4k_dflash2_attn<128>");
}
