// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4g_w34.cu - CUDA / HIP / emulation entry points and launchers for Wave 3 & Wave 4 GPU kernels (gpu/q4k_w34.h).

#include "q4k_w34.h"
#include "q4k_hy4.h"
#include "q4g_ctx.h"
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#include "q4g_rdna_h41i.h"
#endif

#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>

namespace {

inline bool q4g_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t a1 = (a_bytes > UINTPTR_MAX - a0) ? UINTPTR_MAX : (a0 + a_bytes);
    const uintptr_t b1 = (b_bytes > UINTPTR_MAX - b0) ? UINTPTR_MAX : (b0 + b_bytes);
    return a0 < b1 && b0 < a1;
}

unsigned q4g_ik2_checked_grid_dim(const char * op_name, int64_t width, int64_t tile, int axis = 0) {
    if (width <= 0 || tile <= 0) {
        throw q4::error(std::string(op_name) + ": invalid launch width");
    }
    const int64_t blocks = 1 + (width - 1) / tile;
    uint64_t max_dim = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) == Q4G(Success)) {
        static std::atomic<int> lim_cache[64][3] = {};
        int lim = (dev >= 0 && dev < 64 && axis >= 0 && axis < 3)
                      ? lim_cache[dev][axis].load(std::memory_order_acquire)
                      : 0;
        if (lim <= 0) {
            q4g_device_prop_t prop{};
            if (Q4G(GetDeviceProperties)(&prop, dev) == Q4G(Success)) {
                for (int i = 0; i < 3; ++i) {
                    if (dev >= 0 && dev < 64 && prop.maxGridSize[i] > 0) {
                        lim_cache[dev][i].store(prop.maxGridSize[i], std::memory_order_release);
                    }
                }
                if (axis >= 0 && axis < 3 && prop.maxGridSize[axis] > 0) {
                    lim = prop.maxGridSize[axis];
                }
            }
        }
        if (lim > 0) {
            max_dim = static_cast<uint64_t>(lim);
        }
    }
#else
    (void) axis;
#endif
    if (static_cast<uint64_t>(blocks) > max_dim) {
        throw q4::error(std::string(op_name) + ": launch grid dimension exceeds device limit");
    }
    return static_cast<unsigned>(blocks);
}

void q4g_ik2_validate_wdesc(const char * op_name, const char * role_name, const q4_wdesc & w, int32_t exp_in,
                            int32_t exp_out, int32_t n_expert, int32_t k_used, bool grouped_only) {
    if (exp_in <= 0 || exp_out <= 0) {
        throw q4::error(std::string(op_name) + ": invalid expected dims for " + role_name);
    }
    const bool has_data    = (w.data != nullptr);
    const bool has_experts = (w.experts != nullptr);
    if (!has_data && !has_experts) {
        throw q4::error(std::string(op_name) + ": null storage for " + role_name);
    }
    if (has_data && has_experts) {
        throw q4::error(std::string(op_name) + ": ambiguous data+experts storage for " + role_name);
    }
    if (w.n_in != exp_in || w.n_out != exp_out) {
        throw q4::error(std::string(op_name) + ": descriptor dimension mismatch for " + role_name);
    }
    int qk = 0, bpb = 0;
    if (!q4d_block_of(w.type, qk, bpb) || qk <= 0 || bpb <= 0) {
        throw q4::error(std::string(op_name) + ": unsupported weight type for " + role_name);
    }
    if (grouped_only) {
        if (w.type == q4::T_NVFP4) {
            if ((exp_in % 64) != 0) {
                throw q4::error(std::string(op_name) + ": NVFP4 block alignment mismatch for " + role_name);
            }
        } else if (w.type == q4::T_Q8_0) {
            if ((exp_in % 32) != 0) {
                throw q4::error(std::string(op_name) + ": Q8_0 block alignment mismatch for " + role_name);
            }
        } else {
            throw q4::error(std::string(op_name) + ": unsupported grouped type " + std::to_string(w.type) + " for " +
                            role_name);
        }
    } else if ((exp_in % qk) != 0) {
        throw q4::error(std::string(op_name) + ": block alignment mismatch for " + role_name);
    }
    const uint64_t fmt_rb = static_cast<uint64_t>(exp_in / qk) * static_cast<uint64_t>(bpb);
    if (w.row_bytes != fmt_rb) {
        throw q4::error(std::string(op_name) + ": row_bytes mismatch for " + role_name);
    }
    if (has_experts) {
        if ((reinterpret_cast<uintptr_t>(w.experts) & (alignof(const uint8_t *) - 1u)) != 0u) {
            throw q4::error(std::string(op_name) + ": misaligned experts pointer table for " + role_name);
        }
    } else {
        const size_t ptr_align = (w.type == q4::T_NVFP4) ? 4u : ((w.type == q4::T_Q8_0) ? 2u : 1u);
        if (ptr_align > 1u &&
            ((reinterpret_cast<uintptr_t>(w.data) & (ptr_align - 1u)) != 0u ||
             (w.row_bytes & (ptr_align - 1u)) != 0u ||
             (w.expert_stride & (ptr_align - 1u)) != 0u)) {
            throw q4::error(std::string(op_name) + ": misaligned contiguous storage for " + role_name);
        }
        const uint64_t rows_u = static_cast<uint64_t>(exp_out);
        if (w.row_bytes != 0u && rows_u > (std::numeric_limits<uint64_t>::max() / w.row_bytes)) {
            throw q4::error(std::string(op_name) + ": expert slice byte overflow for " + role_name);
        }
        const uint64_t min_slice = rows_u * w.row_bytes;
        const bool need_stride = (n_expert > 1) || (n_expert == 0 && k_used > 1) || (w.expert_stride != 0u);
        if (need_stride && w.expert_stride < min_slice) {
            throw q4::error(std::string(op_name) + ": contiguous expert_stride smaller than slice for " + role_name);
        }
        if (n_expert > 1) {
            const uint64_t span_experts = static_cast<uint64_t>(n_expert - 1);
            if (w.expert_stride > 0u &&
                span_experts > ((std::numeric_limits<uint64_t>::max() - min_slice) / w.expert_stride)) {
                throw q4::error(std::string(op_name) + ": contiguous expert span overflow for " + role_name);
            }
        }
    }
}

}  // namespace

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_swa_ext_entry(const maya_swa_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_swa_ext<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hc_stream_ext_entry(const maya_hc_stream_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hc_stream_ext<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_step_plain_entry(const maya_kv_step_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_step_plain<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_step_hadamard_entry(const maya_kv_step_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_step_hadamard<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_ring_pack_entry(const q4a_kv_ring_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_ring_pack<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_ring_unpack_entry(const q4a_kv_ring_op a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_ring_unpack<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kv_paged_attn_entry(const q4a_kv_paged_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kv_paged_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_engram_dequant_entry(const q4a_engram_dequant a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_engram_dequant<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nvfp4_iq_decode_rdna_entry(const q4a_rdna_iq_decode a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nvfp4_iq_decode_rdna<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_nvfp4_iq_gemv_rdna_entry(const q4a_rdna_iq_gemv a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nvfp4_iq_gemv_rdna<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dfly2_argmax_entry(const q4a_dfly2_verify a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dfly2_argmax<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dfly2_verify_reduce_entry(const q4a_dfly2_verify a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dfly2_verify_reduce<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dspark_fuse_norm_entry(const q4a_dspark_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dspark_fuse_norm<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dspark_proj_entry(const q4a_dspark_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dspark_proj<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dspark_logits_entry(const q4a_dspark_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dspark_logits<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dspark_pick_entry(const q4a_dspark_head a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dspark_pick<NT>(q4_item(), lds, a);
}

template <int NT, int MAX_NS> __global__ void Q4_CUDA_LB(NT, 1) q4k_ik2_attn_res_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_res<NT, MAX_NS>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_loop_ctrl_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_loop_ctrl<NT>(q4_item(), lds, a);
}

template <int NT, bool TAPS4> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_shortconv_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_shortconv<NT, TAPS4>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_head_prep_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_head_prep<NT>(q4_item(), lds, a);
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void __launch_bounds__(NT, 2) q4k_ik2_attn_wmma_rdna_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_wmma_rdna<NT>(q4_item(), lds, a);
}
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_CUDA_LB(NT, 2) q4k_ik2_attn_tc_sm80_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_tc_sm80<NT>(q4_item(), lds, a);
}

static bool q4g_ik2_attn_tc_ready(size_t lds_bytes) {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_ik2_attn_tc_sm80_entry<q4k_ik2_attn_nt>, 80, lds_bytes, q4g_peer_context_generation(),
                   q4k_ik2_attn_nt);
}
#endif
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_attn_pf4_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_pf4<NT>(q4_item(), lds, a);
}
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_attn_split_fused_hip_entry(const q4a_ik2 a,
                                                                                           uint32_t * split_done) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_split_fused_hip<NT>(q4_item(), lds, a, split_done);
}
#endif
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_attn_split_p1_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn_split_p1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_attn_split_p2_entry(const q4a_ik2 a) {
    q4k_ik2_attn_split_p2<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_attn_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_sigmoid_router_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_sigmoid_router<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_up_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_up<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_down_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_down<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_softcap_tanh_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_softcap_tanh<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_CUDA_LB(NT, 1) q4k_ik2_embed_norm_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_embed_norm<NT, TYPE>(q4_item(), lds, a);
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_ik2_sigmoid_router_w32_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_sigmoid_router_w32(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_up_fast_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_up_fast<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_down_fast_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_down_fast<NT, TYPE>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_CUDA_LB(NT, 2) q4k_ik2_attn_projs_entry(const q4a_ik2 a) {
    q4k_ik2_attn_projs<NT>(q4_item(), a);
}
template <int NT, int TC>
__global__ void Q4_CUDA_LB(NT, 2) q4k_ik2_attn_projs_batched_entry(const q4a_ik2 a) {
    q4k_ik2_attn_projs_batched<NT, TC>(q4_item(), a);
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_head_prep_fused_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_head_prep_fused<NT>(q4_item(), lds, a);
}

template <int NT, bool TAPS4> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_shortconv_kv_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_shortconv_kv<NT, TAPS4>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_conv_rollback_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_conv_rollback<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_mix_rms_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_mix_rms<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_norm_rope_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_norm_rope<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_init_block_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_init_block<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_attn_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_silu_mul_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_silu_mul<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_rnn_in_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_rnn_in<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_rnn_gates_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_rnn_gates<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_quant_rows_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_quant_rows<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_markov_pick_p1_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_markov_pick_p1<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_dspark_markov_pick_p2_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_dspark_markov_pick_p2<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_group_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_group<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, 2) q4k_ik2_moe_up_grouped_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_up_grouped<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_down_grouped_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_down_grouped<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, bool TAPS4> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_moe_reduce_conv_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_moe_reduce_conv<NT, TAPS4>(q4_item(), lds, a);
}

template <int NT, bool TAPS4> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_shortconv_add_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_shortconv_add<NT, TAPS4>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_shortconv_hist_finish_entry(const q4a_ik2 a) {
    q4k_ik2_shortconv_hist_finish<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_loop_up_blend_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_loop_up_blend<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_multi_norm_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_multi_norm<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_ik2_loop_down_entry(const q4a_ik2 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_ik2_loop_down<NT>(q4_item(), lds, a);
}

void q4g_swa_ext(q4g_stream_t s, const maya_swa_desc & d) {
    q4a_check_swa_ext(d);
    auto * const k   = &q4k_swa_ext_entry<q4k_swa_nt>;
    const size_t lds = q4a_swa_lds(q4k_swa_nt, d.head_dim);
    Q4_LAUNCH(k, dim3((unsigned) d.n_head, (unsigned) d.tokens, 1u), dim3((unsigned) q4k_swa_nt), lds, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_hc_stream_ext(q4g_stream_t s, const maya_hc_stream_desc & d) {
    q4a_check_hc_stream_ext(d);
    auto * const   k  = &q4k_hc_stream_ext_entry<q4k_hc_stream_nt>;
    const unsigned gx = (unsigned) ((d.n_embd + (uint32_t) q4k_hc_stream_nt - 1u) / (uint32_t) q4k_hc_stream_nt);
    const unsigned gy = (unsigned) (d.rows < 65535u ? d.rows : 65535u);
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_hc_stream_nt), 0u, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_step_ext(q4g_stream_t s, const maya_kv_step_desc & d) {
    q4a_check_kv_step_ext(d);
    if (d.op == 2u || d.format == MAYA_KV_FP4_HADAMARD) {
        auto * const k   = &q4k_kv_step_hadamard_entry<q4k_kv_step_nt>;
        const size_t lds = q4a_lds_step(0u, (size_t) d.values * sizeof(float));
        Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_kv_step_nt), lds, s, d);
        Q4G_CHECK(Q4G(GetLastError)());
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
    auto * const   k  = &q4k_kv_step_plain_entry<q4k_kv_step_nt>;
    const unsigned gx = (unsigned) ((n_items + (uint32_t) q4k_kv_step_nt - 1u) / (uint32_t) q4k_kv_step_nt);
    Q4_LAUNCH(k, dim3(gx > 0u ? gx : 1u, 1u, 1u), dim3((unsigned) q4k_kv_step_nt), 0u, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_ring_pack(q4g_stream_t s, const q4a_kv_ring_op & a) {
    q4a_check_kv_ring_op(a, true);
    if (a.n_tokens == 0u) {
        return;
    }
    auto * const k = &q4k_kv_ring_pack_entry<q4k_kv_ring_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.n_tokens, 1u, 1u), dim3((unsigned) q4k_kv_ring_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_ring_unpack(q4g_stream_t s, const q4a_kv_ring_op & a) {
    q4a_check_kv_ring_op(a, false);
    if (a.n_tokens == 0u) {
        return;
    }
    auto * const k = &q4k_kv_ring_unpack_entry<q4k_kv_ring_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.n_tokens, 1u, 1u), dim3((unsigned) q4k_kv_ring_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_kv_paged_attn(q4g_stream_t s, const q4a_kv_paged_attn & a) {
    q4a_check_kv_paged_attn(a);
    auto * const k   = &q4k_kv_paged_attn_entry<q4k_kv_paged_nt>;
    const size_t lds = q4a_swa_lds(q4k_kv_paged_nt, a.head_dim);
    Q4_LAUNCH(k, dim3((unsigned) a.n_head, (unsigned) a.tokens, 1u), dim3((unsigned) q4k_kv_paged_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_engram_dequant(q4g_stream_t s, const q4a_engram_dequant & a) {
    q4a_check_engram_dequant(a);
    if (a.n_rows == 0u) {
        return;
    }
    auto * const   k  = &q4k_engram_dequant_entry<q4k_engram_nt>;
    const unsigned gx = (unsigned) ((a.values + (uint32_t) q4k_engram_nt - 1u) / (uint32_t) q4k_engram_nt);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.n_rows, 1u), dim3((unsigned) q4k_engram_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_nvfp4_iq_decode_rdna(q4g_stream_t s, const q4a_rdna_iq_decode & a) {
    q4a_check_rdna_iq_decode(a);
    if (a.n_rows == 0 || a.n_experts == 0) {
        return;
    }
    void (*k)(const q4a_rdna_iq_decode) = nullptr;
    switch (a.w.type) {
#define Q4W34_CASE_DEC(T)                                                     \
    case q4::T_##T:                                                           \
        k = &q4k_nvfp4_iq_decode_rdna_entry<q4k_rdna_iq_nt, q4::T_##T>;       \
        break;
        Q4W34_RDNA_IQ_TYPES(Q4W34_CASE_DEC)
#undef Q4W34_CASE_DEC
        default:
            throw q4::error("rdna_iq_decode: unsupported type " + std::to_string(a.w.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) a.n_rows, (unsigned) a.n_experts, 1u), dim3((unsigned) q4k_rdna_iq_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_nvfp4_iq_gemv_rdna(q4g_stream_t s, const q4a_rdna_iq_gemv & a) {
    q4a_check_rdna_iq_gemv(a);
    if (a.T == 0) {
        return;
    }
    void (*k)(const q4a_rdna_iq_gemv) = nullptr;
    switch (a.w.type) {
#define Q4W34_CASE_GEMV(T)                                                  \
    case q4::T_##T:                                                         \
        k = &q4k_nvfp4_iq_gemv_rdna_entry<q4k_rdna_iq_nt, q4::T_##T>;       \
        break;
        Q4W34_RDNA_IQ_TYPES(Q4W34_CASE_GEMV)
#undef Q4W34_CASE_GEMV
        default:
            throw q4::error("rdna_iq_gemv: unsupported type " + std::to_string(a.w.type));
    }
    constexpr int  rows_bg = q4k_rdna_iq_nt / 16;
    const unsigned gx      = (unsigned) ((a.w.n_out + rows_bg - 1) / rows_bg);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_rdna_iq_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dfly2_verify_score(q4g_stream_t s, const q4a_dfly2_verify & a) {
    q4a_check_dfly2_verify(a);
    auto * const k1   = &q4k_dfly2_argmax_entry<q4k_drafter_nt>;
    const size_t lds1 = q4a_dfly2_argmax_lds(q4k_drafter_nt);
    Q4_LAUNCH(k1, dim3((unsigned) (a.n_drafts + 1u), 1u, 1u), dim3((unsigned) q4k_drafter_nt), lds1, s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    auto * const k2 = &q4k_dfly2_verify_reduce_entry<64>;
    Q4_LAUNCH(k2, dim3(1u, 1u, 1u), dim3(64u), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dspark_head_score(q4g_stream_t s, const q4a_dspark_head & a) {
    q4a_check_dspark_head(a);
    auto * const k1   = &q4k_dspark_fuse_norm_entry<q4k_drafter_nt>;
    const size_t lds1 = q4a_dspark_norm_lds(q4k_drafter_nt);
    Q4_LAUNCH(k1, dim3(1u, 1u, 1u), dim3((unsigned) q4k_drafter_nt), lds1, s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    constexpr int  rows_bg = q4k_drafter_nt / 16;
    auto * const   k2      = &q4k_dspark_proj_entry<q4k_drafter_nt>;
    const unsigned gx2     = (unsigned) ((a.draft_dim + (uint32_t) rows_bg - 1u) / (uint32_t) rows_bg);
    Q4_LAUNCH(k2, dim3(gx2, 1u, 1u), dim3((unsigned) q4k_drafter_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    if (a.vocab > 0u) {
        auto * const   k3  = &q4k_dspark_logits_entry<q4k_drafter_nt>;
        const unsigned gx3 = (unsigned) ((a.vocab + (uint32_t) rows_bg - 1u) / (uint32_t) rows_bg);
        Q4_LAUNCH(k3, dim3(gx3, 1u, 1u), dim3((unsigned) q4k_drafter_nt), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());

        if (a.best_token != nullptr || a.best_score != nullptr || a.step_confidence != nullptr) {
            auto * const k4   = &q4k_dspark_pick_entry<q4k_drafter_nt>;
            const size_t lds4 = q4a_dspark_pick_lds(q4k_drafter_nt);
            Q4_LAUNCH(k4, dim3(1u, 1u, 1u), dim3((unsigned) q4k_drafter_nt), lds4, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

namespace {
std::atomic<uint64_t> g_ik2_attn_wmma_rdna{0};
std::atomic<uint64_t> g_ik2_attn_pf4{0};
std::atomic<uint64_t> g_ik2_attn_split_fused{0};
std::atomic<uint64_t> g_ik2_attn_split_2pass{0};
std::atomic<uint64_t> g_ik2_attn_ordinary{0};
}  // namespace

q4g_ik2_attn_counts q4g_ik2_attn_get_counts() {
    q4g_ik2_attn_counts c{};
    c.wmma_rdna   = g_ik2_attn_wmma_rdna.load(std::memory_order_relaxed);
    c.pf4         = g_ik2_attn_pf4.load(std::memory_order_relaxed);
    c.split_fused = g_ik2_attn_split_fused.load(std::memory_order_relaxed);
    c.split_2pass = g_ik2_attn_split_2pass.load(std::memory_order_relaxed);
    c.ordinary    = g_ik2_attn_ordinary.load(std::memory_order_relaxed);
    return c;
}

void q4g_ik2_attn_reset_counts() {
    g_ik2_attn_wmma_rdna.store(0, std::memory_order_relaxed);
    g_ik2_attn_pf4.store(0, std::memory_order_relaxed);
    g_ik2_attn_split_fused.store(0, std::memory_order_relaxed);
    g_ik2_attn_split_2pass.store(0, std::memory_order_relaxed);
    g_ik2_attn_ordinary.store(0, std::memory_order_relaxed);
}

void q4g_ik2_ext(q4g_stream_t s, const q4a_ik2 & a, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.op == 1001 && a.aux_ptr != nullptr && a.aux_out != nullptr) {
        const auto * desc = static_cast<const maya::rdna_h41i::Ik2AttnResDualDesc *>(a.aux_ptr);
        *static_cast<int32_t *>(a.aux_out) =
            (fast_mode && a.fast_moe != 0 &&
             maya::rdna_h41i::try_ik2_attn_res_dual_rdna(reinterpret_cast<void *>(s), *desc, true))
                ? 1
                : 0;
        return;
    }
    if (a.op == 1002 && a.aux_ptr != nullptr && a.aux_out != nullptr) {
        const auto * desc = static_cast<const maya::rdna_h41i::Ik2F32RouterDesc *>(a.aux_ptr);
        *static_cast<int32_t *>(a.aux_out) =
            (fast_mode && a.fast_moe != 0 &&
             maya::rdna_h41i::try_ik2_f32_router_fused_rdna(reinterpret_cast<void *>(s), *desc, true))
                ? 1
                : 0;
        return;
    }
    if (a.op == 1003 && a.aux_ptr != nullptr && a.aux_out != nullptr) {
        const auto * desc = static_cast<const maya::rdna_h41i::Ik2LoopBlendNormDesc *>(a.aux_ptr);
        *static_cast<int32_t *>(a.aux_out) =
            (fast_mode && a.fast_moe != 0 &&
             maya::rdna_h41i::try_ik2_loop_blend_norm_rdna(reinterpret_cast<void *>(s), *desc, true))
                ? 1
                : 0;
        return;
    }
#else
    (void) fast_mode;
#endif
    switch (a.op) {
        case q4_ik2_attn_res: {
            if (a.T <= 0 || a.E <= 0 || a.n_states <= 0 || a.n_states > 16 || a.nq <= 0 || a.nq > 4) {
                throw q4::error("ik2_attn_res: invalid shape");
            }
            constexpr int nt  = 512;
            auto * const  k   = (a.n_states <= 8) ? &q4k_ik2_attn_res_entry<nt, 8>
                                                  : &q4k_ik2_attn_res_entry<nt, 16>;
            const size_t  lds = q4a_ik2_attn_res_lds(nt);
            Q4_LAUNCH(k, dim3((unsigned) a.T, (unsigned) a.nq, 1u), dim3((unsigned) nt), lds, s, a);
            break;
        }
        case q4_ik2_loop_ctrl: {
            if (a.T <= 0 || a.E <= 0) {
                return;
            }
            auto * const   k  = &q4k_ik2_loop_ctrl_entry<q4k_ik2_nt>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_shortconv: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv: invalid shape");
            }
            auto * const   k  = (a.taps == 4) ? &q4k_ik2_shortconv_entry<q4k_ik2_nt, true>
                                              : &q4k_ik2_shortconv_entry<q4k_ik2_nt, false>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_head_prep: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0) {
                throw q4::error("ik2_head_prep: invalid shape");
            }
            auto * const k   = &q4k_ik2_head_prep_entry<q4k_ik2_attn_nt>;
            const size_t lds = q4a_ik2_head_prep_lds(q4k_ik2_attn_nt);
            Q4_LAUNCH(k, dim3((unsigned) a.H, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
            break;
        }
        case q4_ik2_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.KVH > a.H || (a.H % a.KVH) != 0 ||
                a.D <= 0 || a.d_rel <= 0 || a.kv_fmt < 0 || a.kv_fmt > 2 ||
                (a.d_pos != nullptr && a.kv_cap <= 0) ||
                (a.d_pos == nullptr && a.pos0 < 0) ||
                (a.kv_cap > 0 && a.d_pos == nullptr &&
                 static_cast<int64_t>(a.pos0) + static_cast<int64_t>(a.T) > static_cast<int64_t>(a.kv_cap)) ||
                a.q == nullptr || a.k == nullptr || a.v == nullptr || a.r == nullptr ||
                a.sinks == nullptr || a.out == nullptr) {
                throw q4::error("ik2_attn: invalid shape, extent, or null buffer");
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            #if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.fast_moe != 0 && a.T >= 16 && a.D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr &&
                (a.kv_fmt == 0 || a.kv_fmt == 1) && a.d_rel <= 64 && maya::rdna_h41i::is_rdna_wmma_device()) {
                const size_t lds = q4k_ik2_attn_wmma_rdna_lds(a.d_rel);
                const unsigned gy = (unsigned) ((a.T + 63) / 64);
                g_ik2_attn_wmma_rdna.fetch_add(1, std::memory_order_relaxed);
                Q4_LAUNCH((&q4k_ik2_attn_wmma_rdna_entry<q4k_ik2_attn_nt>), dim3((unsigned) a.H, gy, 1u),
                          dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
                break;
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (a.fast_moe != 0 && a.T >= 16 && a.D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 2) && a.d_rel <= 64) {
                const size_t lds = q4k_ik2_attn_tc_sm80_lds(a.d_rel);
                if (q4g_ik2_attn_tc_ready(lds)) {
                    const unsigned gy = (unsigned) ((a.T + 63) / 64);
                    g_ik2_attn_pf4.fetch_add(1, std::memory_order_relaxed);
                    Q4_LAUNCH((&q4k_ik2_attn_tc_sm80_entry<q4k_ik2_attn_nt>), dim3((unsigned) a.H, gy, 1u),
                              dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
                    break;
                }
            }
#endif
            if (a.fast_moe != 0 && a.T >= 16 && a.D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr) {
                auto * const kpf = &q4k_ik2_attn_pf4_entry<q4k_ik2_attn_nt>;
                const size_t lds = q4a_lds_step(0u, (4u * 128u + 4u * (size_t) a.d_rel + 8u) * sizeof(float));
                const unsigned gy = (unsigned) ((a.T + 3) / 4);
                g_ik2_attn_pf4.fetch_add(1, std::memory_order_relaxed);
                Q4_LAUNCH(kpf, dim3((unsigned) a.H, gy, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
                break;
            }
            const uint64_t split_base_f  = 8ull * static_cast<uint64_t>(a.H) *
                                           static_cast<uint64_t>(q4k_ik2_attn_splits) * 130ull;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            const uint64_t fused_need_f  = split_base_f + 8ull * static_cast<uint64_t>(a.H);
            if (fast_mode && a.fast_moe != 0 && a.T <= 8 && a.D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr &&
                a.aux_out != nullptr && a.aux_out_floats >= fused_need_f && a.add_mode == 1 && a.d_rel <= 256 &&
                maya::rdna_h41i::is_rdna_wmma_device()) {
                const size_t lds = q4a_ik2_attn_lds(q4k_ik2_attn_nt, a.D, a.d_rel);
                if (lds <= (size_t) Q4_LDS_MAX) {
                    auto * const kf  = &q4k_ik2_attn_split_fused_hip_entry<q4k_ik2_attn_nt>;
                    uint32_t *   split_done = reinterpret_cast<uint32_t *>(static_cast<float *>(a.aux_out) + split_base_f);
                    g_ik2_attn_split_fused.fetch_add(1, std::memory_order_relaxed);
                    Q4_LAUNCH(kf, dim3((unsigned) a.H, (unsigned) a.T, (unsigned) q4k_ik2_attn_splits),
                              dim3((unsigned) q4k_ik2_attn_nt), lds, s, a, split_done);
                    break;
                }
            }
#endif
            if (a.fast_moe != 0 && a.T <= 8 && a.D == 128 && a.sel_count <= 0 && a.sel_pos == nullptr &&
                a.aux_out != nullptr && a.aux_out_floats >= split_base_f) {
                auto * const k1  = &q4k_ik2_attn_split_p1_entry<q4k_ik2_attn_nt>;
                const size_t lds = q4a_ik2_attn_lds(q4k_ik2_attn_nt, a.D, a.d_rel);
                g_ik2_attn_split_2pass.fetch_add(1, std::memory_order_relaxed);
                Q4_LAUNCH(k1, dim3((unsigned) a.H, (unsigned) a.T, (unsigned) q4k_ik2_attn_splits),
                          dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
                Q4G_CHECK(Q4G(GetLastError)());
                auto * const k2 = &q4k_ik2_attn_split_p2_entry<q4k_ik2_attn_nt>;
                Q4_LAUNCH(k2, dim3((unsigned) a.H, (unsigned) a.T, 1u),
                          dim3((unsigned) q4k_ik2_attn_nt), 0u, s, a);
                break;
            }
#endif
            auto * const k   = &q4k_ik2_attn_entry<q4k_ik2_attn_nt>;
            const size_t lds = q4a_ik2_attn_lds(q4k_ik2_attn_nt, a.D, a.d_rel);
            g_ik2_attn_ordinary.fetch_add(1, std::memory_order_relaxed);
            Q4_LAUNCH(k, dim3((unsigned) a.H, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
            break;
        }
        case q4_ik2_sigmoid_router: {
            if (a.T <= 0 || a.n_expert <= 0 || a.k_used <= 0 || a.k_used > a.n_expert) {
                throw q4::error("ik2_sigmoid_router: invalid shape");
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.n_expert <= 128) {
                auto * const k   = &q4k_ik2_sigmoid_router_w32_entry;
                const size_t lds = q4a_lds_step(0u, 144u * sizeof(float));
                Q4_LAUNCH(k, dim3((unsigned) a.T, 1u, 1u), dim3(128u), lds, s, a);
                break;
            }
#endif
            auto * const k   = &q4k_ik2_sigmoid_router_entry<q4k_ik2_nt>;
            const size_t lds = q4a_ik2_router_lds(a.n_expert);
            Q4_LAUNCH(k, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_moe_up: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.k_used <= 0 || a.n_ff <= 0 || a.E <= 0 || a.n_expert < 0 || a.x == nullptr ||
                a.sel == nullptr || a.out == nullptr ||
                n_slots > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                throw q4::error("ik2_moe_up: invalid shape");
            }
            if ((uint64_t) a.n_ff > (UINT64_MAX / sizeof(float)) / (uint64_t) n_slots) {
                throw q4::error("ik2_moe_up: extent overflow");
            }
            const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
            if (merged) {
                if (a.n_ff > std::numeric_limits<int32_t>::max() / 2) {
                    throw q4::error("ik2_moe_up: merged n_ff overflow");
                }
                q4g_ik2_validate_wdesc("ik2_moe_up", "w_gu", a.w_gu, a.E, 2 * a.n_ff, a.n_expert, a.k_used, false);
            } else {
                q4g_ik2_validate_wdesc("ik2_moe_up", "w_g", a.w_g, a.E, a.n_ff, a.n_expert, a.k_used, false);
                q4g_ik2_validate_wdesc("ik2_moe_up", "w_u", a.w_u, a.E, a.n_ff, a.n_expert, a.k_used, false);
                if (a.w_g.type != a.w_u.type) {
                    throw q4::error("ik2_moe_up: split gate/up type mismatch");
                }
                if (a.w_g.row_bytes != a.w_u.row_bytes) {
                    throw q4::error("ik2_moe_up: split gate/up row_bytes mismatch");
                }
            }
            const uint32_t wtype = merged ? a.w_gu.type : a.w_g.type;
            const unsigned gy    = q4g_ik2_checked_grid_dim("ik2_moe_up", n_slots, 1, 1);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.fast_moe != 0 && wtype == q4::T_NVFP4 && (a.E % 64) == 0) {
                auto * const   k  = &q4k_ik2_moe_up_fast_entry<256, q4::T_NVFP4>;
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_up", a.n_ff, 32, 0);
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), 0u, s, a);
                break;
            }
            if (a.fast_moe != 0 && wtype == q4::T_Q8_0 && (a.E % 32) == 0) {
                auto * const   k  = &q4k_ik2_moe_up_fast_entry<256, q4::T_Q8_0>;
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_up", a.n_ff, 8, 0);
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), 0u, s, a);
                break;
            }
#endif
            void (*k)(const q4a_ik2) = nullptr;
            switch (wtype) {
#define Q4W34_IK2_UP_CASE(T)                                            \
    case q4::T_##T:                                                     \
        k = &q4k_ik2_moe_up_entry<q4k_ik2_moe_nt, q4::T_##T>;           \
        break;
                Q4_WTYPES(Q4W34_IK2_UP_CASE)
#undef Q4W34_IK2_UP_CASE
                default:
                    throw q4::error("ik2_moe_up: unsupported weight type " + std::to_string(wtype));
            }
            constexpr int  rows_bg = q4k_ik2_moe_nt / 16;
            const unsigned gx      = q4g_ik2_checked_grid_dim("ik2_moe_up", a.n_ff, rows_bg, 0);
            Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_moe_nt), 0u, s, a);
            break;
        }
        case q4_ik2_moe_down: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.k_used <= 0 || a.n_ff <= 0 || a.E <= 0 || a.n_expert < 0 || a.x == nullptr ||
                a.sel == nullptr || a.wts == nullptr || a.out == nullptr ||
                n_slots > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                throw q4::error("ik2_moe_down: invalid shape");
            }
            q4g_ik2_validate_wdesc("ik2_moe_down", "w_d", a.w_d, a.n_ff, a.E, a.n_expert, a.k_used, false);
            const unsigned gy = q4g_ik2_checked_grid_dim("ik2_moe_down", a.T, 1, 1);
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.fast_moe != 0 &&
                ((a.w_d.type == q4::T_NVFP4 && (a.n_ff % 64) == 0) || (a.w_d.type == q4::T_Q8_0 && (a.n_ff % 32) == 0))) {
                const bool is_nvfp4 = (a.w_d.type == q4::T_NVFP4);
                if (is_nvfp4) {
#if defined(Q4_GPU_CUDA)
                    if (a.k_used >= 8) {
                        auto * const   k   = &q4k_ik2_moe_down_fast_entry<256, q4::T_NVFP4>;
                        const unsigned gx  = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, 4, 0);
                        const size_t   lds = q4a_lds_step(0u, 32u * sizeof(float));
                        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), lds, s, a);
                    } else {
                        auto * const   k   = &q4k_ik2_moe_down_fast_entry<128, q4::T_NVFP4>;
                        const unsigned gx  = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, 8, 0);
                        const size_t   lds = q4a_lds_step(0u, 32u * sizeof(float));
                        Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(128u), lds, s, a);
                    }
#else
                    auto * const   k   = &q4k_ik2_moe_down_fast_entry<256, q4::T_NVFP4>;
                    const unsigned gx  = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, 16, 0);
                    const size_t   lds = q4a_lds_step(0u, 64u * sizeof(float));
                    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), lds, s, a);
#endif
                } else {
                    auto * const   k   = &q4k_ik2_moe_down_fast_entry<256, q4::T_Q8_0>;
#if defined(Q4_GPU_CUDA)
                    const unsigned gx  = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, (a.k_used >= 8) ? 4 : 8, 0);
#else
                    const unsigned gx  = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, 8, 0);
#endif
                    const size_t   lds = q4a_lds_step(0u, 32u * sizeof(float));
                    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3(256u), lds, s, a);
                }
                break;
            }
#endif
            void (*k)(const q4a_ik2) = nullptr;
            switch (a.w_d.type) {
#define Q4W34_IK2_DN_CASE(T)                                            \
    case q4::T_##T:                                                     \
        k = &q4k_ik2_moe_down_entry<q4k_ik2_moe_nt, q4::T_##T>;         \
        break;
                Q4_WTYPES(Q4W34_IK2_DN_CASE)
#undef Q4W34_IK2_DN_CASE
                default:
                    throw q4::error("ik2_moe_down: unsupported weight type " + std::to_string(a.w_d.type));
            }
            constexpr int  rows_bg = q4k_ik2_moe_nt / 16;
            const unsigned gx      = q4g_ik2_checked_grid_dim("ik2_moe_down", a.E, rows_bg, 0);
            Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_moe_nt), 0u, s, a);
            break;
        }
        case q4_ik2_softcap_tanh: {
            if (a.E <= 0) {
                return;
            }
            auto * const   k  = &q4k_ik2_softcap_tanh_entry<q4k_ik2_nt>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_embed_norm: {
            if (a.T <= 0 || a.E <= 0 || (a.w_d.data == nullptr && a.w_d.experts == nullptr) || a.out == nullptr) {
                throw q4::error("ik2_embed_norm: invalid shape");
            }
            void (*k)(const q4a_ik2) = nullptr;
            switch (a.w_d.type) {
#define Q4W34_IK2_EMB_CASE(T)                                           \
    case q4::T_##T:                                                     \
        k = &q4k_ik2_embed_norm_entry<q4k_ik2_nt, q4::T_##T>;           \
        break;
                Q4_WTYPES(Q4W34_IK2_EMB_CASE)
#undef Q4W34_IK2_EMB_CASE
                default:
                    throw q4::error("ik2_embed_norm: unsupported weight type " + std::to_string(a.w_d.type));
            }
            const size_t lds = q4a_ik2_embed_norm_lds(q4k_ik2_nt);
            Q4_LAUNCH(k, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_head_prep_fused: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.D <= 0 || a.d_rel <= 0) {
                throw q4::error("ik2_head_prep_fused: invalid shape");
            }
            auto * const   k   = &q4k_ik2_head_prep_fused_entry<q4k_ik2_attn_nt>;
            const size_t   lds = q4a_ik2_head_prep_lds(q4k_ik2_attn_nt, (a.kv_fmt == 2) ? a.D : 0);
            const unsigned gx  = (unsigned) (2 * a.H + 2 * a.KVH);
            Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
            break;
        }
        case q4_ik2_shortconv_kv: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv_kv: invalid shape");
            }
            auto * const   k  = (a.taps == 4) ? &q4k_ik2_shortconv_kv_entry<q4k_ik2_nt, true>
                                              : &q4k_ik2_shortconv_kv_entry<q4k_ik2_nt, false>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, 2u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_shortconv_add: {
            if (a.T <= 0 || a.E <= 0 || a.taps <= 0 || a.taps > 8) {
                throw q4::error("ik2_shortconv_add: invalid shape");
            }
            constexpr int  nt = 64;
            auto * const   k  = (a.taps == 4) ? &q4k_ik2_shortconv_add_entry<nt, true>
                                              : &q4k_ik2_shortconv_add_entry<nt, false>;
            const unsigned gx = (unsigned) ((a.E + nt - 1) / nt);
            const bool     par4 = (a.taps == 4 && a.T >= 16 && a.rec_out == nullptr && a.x != a.out);
            const unsigned gy = par4 ? (unsigned) ((a.T + 15) / 16) : 1u;
            Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) nt), 0u, s, a);
            if (par4) {
                Q4G_CHECK(Q4G(GetLastError)());
                Q4_LAUNCH((&q4k_ik2_shortconv_hist_finish_entry<nt>), dim3(gx, 1u, 1u), dim3((unsigned) nt), 0u, s, a);
            }
            break;
        }
        case q4_ik2_loop_up_blend: {
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0 || a.n_ff > 1024) {
                throw q4::error("ik2_loop_up_blend: invalid shape");
            }
            constexpr int  nt      = 64;
            constexpr int  rows_bg = nt / 16;
            const unsigned gz      = (a.nq > 1) ? (unsigned) a.nq : 1u;
            auto * const   k       = &q4k_ik2_loop_up_blend_entry<nt>;
            const unsigned gx      = (unsigned) ((a.E + rows_bg - 1) / rows_bg);
            const unsigned gy      = (a.T >= 8) ? (unsigned) ((a.T + 7) / 8) : (unsigned) a.T;
            Q4_LAUNCH(k, dim3(gx, gy, gz), dim3((unsigned) nt), 0u, s, a);
            break;
        }
        case q4_ik2_multi_norm: {
            if (a.T <= 0 || a.E <= 0 || a.nq <= 0 || a.nq > 3) {
                throw q4::error("ik2_multi_norm: invalid shape");
            }
            auto * const k   = &q4k_ik2_multi_norm_entry<q4k_ik2_nt>;
            const size_t lds = q4a_ik2_embed_norm_lds(q4k_ik2_nt);
            Q4_LAUNCH(k, dim3((unsigned) a.nq, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_loop_down: {
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0) {
                throw q4::error("ik2_loop_down: invalid shape");
            }
            const unsigned gz  = (a.nq > 1) ? (unsigned) a.nq : 1u;
            auto * const   k   = &q4k_ik2_loop_down_entry<q4k_ik2_nt>;
            const size_t   lds = q4a_ik2_loop_down_lds(q4k_ik2_nt);
            const unsigned gy = (a.T >= 8) ? (unsigned) ((a.T + 7) / 8) : (unsigned) a.T;
            Q4_LAUNCH(k, dim3((unsigned) a.n_ff, gy, gz), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_attn_projs: {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.T <= 0 || a.E <= 0 || (a.E % 32) != 0 || a.nq <= 0 || a.nq > 6) {
                throw q4::error("ik2_attn_projs: invalid shape");
            }
            const int n_outs[6] = {a.H, a.KVH, a.D, a.d_rel, a.n_ff, a.n_expert};
            unsigned  gx        = 0u;
            for (int i = 0; i < a.nq; ++i) {
                gx += (unsigned) ((n_outs[i] + 7) / 8);
            }
            if (gx > 0u) {
                if (a.T == 4) {
                    Q4_LAUNCH((&q4k_ik2_attn_projs_batched_entry<256, 4>), dim3(gx, 1u, 1u), dim3(256u), 0u, s, a);
                } else if (a.T == 2) {
                    Q4_LAUNCH((&q4k_ik2_attn_projs_batched_entry<256, 2>), dim3(gx, 1u, 1u), dim3(256u), 0u, s, a);
                } else if (a.T == 3) {
                    Q4_LAUNCH((&q4k_ik2_attn_projs_batched_entry<256, 3>), dim3(gx, 1u, 1u), dim3(256u), 0u, s, a);
                } else if (a.T >= 5 && a.T <= 8) {
                    Q4_LAUNCH((&q4k_ik2_attn_projs_batched_entry<256, 8>), dim3(gx, 1u, 1u), dim3(256u), 0u, s, a);
                } else {
                    auto * const k = &q4k_ik2_attn_projs_entry<256>;
                    Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3(256u), 0u, s, a);
                }
            }
            break;
#else
            throw q4::error("ik2_attn_projs: unsupported on non-CUDA/HIP backend");
#endif
        }
        case q4_ik2_conv_rollback: {
            if (a.n_states <= 0 || a.taps <= 1 || a.aux_ptr == nullptr) {
                return;
            }
            auto * const k = &q4k_ik2_conv_rollback_entry<q4k_ik2_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.n_states, 1u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_dspark_mix_rms: {
            if (a.T <= 0 || a.E <= 0 || a.n_states <= 0 || a.n_ff <= 0 || a.x == nullptr || a.w == nullptr ||
                a.out == nullptr) {
                throw q4::error("ik2_dspark_mix_rms: invalid shape");
            }
            auto * const k   = &q4k_ik2_dspark_mix_rms_entry<q4k_ik2_nt>;
            const size_t lds = q4a_ik2_embed_norm_lds(q4k_ik2_nt);
            Q4_LAUNCH(k, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_dspark_norm_rope: {
            if (a.T <= 0 || a.H <= 0 || a.D <= 0 || (a.D & 1) != 0 || a.x == nullptr || a.w2 == nullptr ||
                a.out == nullptr) {
                throw q4::error("ik2_dspark_norm_rope: invalid shape");
            }
            auto * const k   = &q4k_ik2_dspark_norm_rope_entry<q4k_ik2_attn_nt>;
            size_t       lds = q4a_lds_step(0u, (size_t) a.D * sizeof(float));
            lds              = q4a_lds_step(lds, (size_t) Q4_RED_FLOATS(q4k_ik2_attn_nt) * sizeof(float));
            Q4_LAUNCH(k, dim3((unsigned) a.H, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
            break;
        }
        case q4_ik2_dspark_init_block: {
            if (a.T <= 0 || a.E <= 0 || a.x == nullptr || a.w == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_init_block: invalid shape");
            }
            auto * const   k  = &q4k_ik2_dspark_init_block_entry<q4k_ik2_nt>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_dspark_attn: {
            if (a.T <= 0 || a.H <= 0 || a.KVH <= 0 || a.D <= 0 || a.extent <= 0 || a.q == nullptr ||
                a.r == nullptr || a.rel_proj == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_attn: invalid shape");
            }
            auto * const k   = &q4k_ik2_dspark_attn_entry<q4k_ik2_attn_nt>;
            const size_t lds = q4a_ik2_dspark_attn_lds(q4k_ik2_attn_nt, a.D);
            Q4_LAUNCH(k, dim3((unsigned) a.H, (unsigned) a.T, 1u), dim3((unsigned) q4k_ik2_attn_nt), lds, s, a);
            break;
        }
        case q4_ik2_dspark_silu_mul: {
            if (a.E <= 0 || a.x == nullptr || a.y_in == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_silu_mul: invalid shape");
            }
            auto * const   k  = &q4k_ik2_dspark_silu_mul_entry<q4k_ik2_nt>;
            const unsigned gx = (unsigned) ((a.E + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_dspark_rnn_in: {
            if (a.E <= 0 || a.n_ff <= 0 || a.x == nullptr || a.y_in == nullptr || a.w == nullptr ||
                a.aux_ptr == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_rnn_in: invalid shape");
            }
            const int      tot = 2 * a.n_ff + 2 * a.E;
            auto * const   k   = &q4k_ik2_dspark_rnn_in_entry<q4k_ik2_nt>;
            const unsigned gx  = (unsigned) ((tot + q4k_ik2_nt - 1) / q4k_ik2_nt);
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            break;
        }
        case q4_ik2_dspark_rnn_gates: {
            if (a.n_ff <= 0 || a.x == nullptr || a.w == nullptr || a.k_out == nullptr || a.out == nullptr) {
                throw q4::error("ik2_dspark_rnn_gates: invalid shape");
            }
            constexpr int  nt = 64;
            auto * const   k  = &q4k_ik2_dspark_rnn_gates_entry<nt>;
            const unsigned gx = (unsigned) ((a.n_ff + nt - 1) / nt);
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) nt), 0u, s, a);
            break;
        }
        case q4_ik2_dspark_quant_rows: {
            if (a.T <= 0 || a.E <= 0 || a.extent < a.E || a.x == nullptr || a.aux_out == nullptr ||
                a.wts_out == nullptr) {
                throw q4::error("ik2_dspark_quant_rows: invalid shape");
            }
            auto * const k   = &q4k_ik2_dspark_quant_rows_entry<q4k_ik2_nt>;
            const size_t lds = q4a_ik2_embed_norm_lds(q4k_ik2_nt);
            Q4_LAUNCH(k, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_dspark_markov_pick: {
            if (a.E <= 0 || a.n_ff <= 0 || a.n_ff > 1024 || a.extent < a.E || a.x == nullptr || a.y_in == nullptr ||
                a.w2 == nullptr || a.wts_out == nullptr || a.sel_out == nullptr || a.aux_out == nullptr ||
                (a.mode == 1 && (a.aux_ptr == nullptr || (a.extent & 3) != 0)) || (a.mode == 0 && a.w == nullptr)) {
                throw q4::error("ik2_dspark_markov_pick: invalid shape");
            }
            int nb = a.n_states;
            if (nb <= 0) {
                const int per = (a.mode == 1) ? (q4k_ik2_nt * 4) : q4k_ik2_nt;
                nb            = (a.E + per - 1) / per;
                if (nb < 1) nb = 1;
                if (nb > 256) nb = 256;
            }
            q4a_ik2 p = a;
            p.n_states = nb;
            auto * const k1   = &q4k_ik2_dspark_markov_pick_p1_entry<q4k_ik2_nt>;
            const size_t lds1 = q4a_ik2_dspark_pick_lds(q4k_ik2_nt, a.n_ff);
            Q4_LAUNCH(k1, dim3((unsigned) nb, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds1, s, p);
            Q4G_CHECK(Q4G(GetLastError)());
            auto * const k2   = &q4k_ik2_dspark_markov_pick_p2_entry<q4k_ik2_nt>;
            const size_t lds2 = q4a_dspark_pick_lds(q4k_ik2_nt);
            Q4_LAUNCH(k2, dim3(1u, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds2, s, p);
            break;
        }
        case q4_ik2_moe_group: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.k_used <= 0 || n_slots > 8192 || a.n_expert <= 0 || a.n_expert > 256 ||
                a.sel == nullptr || a.aux_out == nullptr) {
                throw q4::error("ik2_moe_group: invalid shape");
            }
            auto * const k   = &q4k_ik2_moe_group_entry<q4k_ik2_nt>;
            const size_t lds = q4a_ik2_moe_group_lds();
            Q4_LAUNCH(k, dim3(1u, 1u, 1u), dim3((unsigned) q4k_ik2_nt), lds, s, a);
            break;
        }
        case q4_ik2_moe_up_grouped: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0 || a.k_used <= 0 || n_slots > 8192 || a.n_expert <= 0 ||
                a.n_expert > 256 || a.x == nullptr || a.aux_ptr == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_up_grouped: invalid shape");
            }
            if ((uint64_t) a.E > (UINT64_MAX / sizeof(float)) / (uint64_t) a.T ||
                (uint64_t) a.n_ff > (UINT64_MAX / sizeof(float)) / (uint64_t) n_slots) {
                throw q4::error("ik2_moe_up_grouped: activation extent overflow");
            }
            const size_t x_bytes     = (size_t) a.T * (size_t) a.E * sizeof(float);
            const size_t out_bytes   = (size_t) n_slots * (size_t) a.n_ff * sizeof(float);
            const size_t g_max       = (n_slots <= 64) ? 64u : (size_t) n_slots;
            const size_t meta_bytes  = (1u + 6u * g_max) * sizeof(int32_t);
            const size_t scale_bytes = (size_t) a.n_expert * sizeof(float);
            if (q4g_ranges_overlap(a.out, out_bytes, a.x, x_bytes) ||
                q4g_ranges_overlap(a.out, out_bytes, a.aux_ptr, meta_bytes) ||
                (a.scale_g != nullptr && q4g_ranges_overlap(a.out, out_bytes, a.scale_g, scale_bytes)) ||
                (a.scale_u != nullptr && q4g_ranges_overlap(a.out, out_bytes, a.scale_u, scale_bytes))) {
                throw q4::error("ik2_moe_up_grouped: output buffer overlaps inputs or metadata");
            }
            const bool merged = (a.w_gu.data != nullptr || a.w_gu.experts != nullptr);
            if (merged) {
                if (a.n_ff > std::numeric_limits<int32_t>::max() / 2) {
                    throw q4::error("ik2_moe_up_grouped: merged n_ff overflow");
                }
                q4g_ik2_validate_wdesc("ik2_moe_up_grouped", "w_gu", a.w_gu, a.E, 2 * a.n_ff, a.n_expert, a.k_used,
                                       true);
            } else {
                q4g_ik2_validate_wdesc("ik2_moe_up_grouped", "w_g", a.w_g, a.E, a.n_ff, a.n_expert, a.k_used, true);
                q4g_ik2_validate_wdesc("ik2_moe_up_grouped", "w_u", a.w_u, a.E, a.n_ff, a.n_expert, a.k_used, true);
                if (a.w_g.type != a.w_u.type) {
                    throw q4::error("ik2_moe_up_grouped: split gate/up type mismatch");
                }
                if (a.w_g.row_bytes != a.w_u.row_bytes) {
                    throw q4::error("ik2_moe_up_grouped: split gate/up row_bytes mismatch");
                }
            }
            const uint32_t ty = merged ? a.w_gu.type : a.w_g.type;
            const unsigned gy = q4g_ik2_checked_grid_dim("ik2_moe_up_grouped", n_slots, 1, 1);
            if (ty == q4::T_NVFP4 && (a.E % 64) == 0) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_up_grouped", a.n_ff, 16, 0);
#else
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_up_grouped", a.n_ff, 32, 0);
#endif
                auto * const   k  = &q4k_ik2_moe_up_grouped_entry<q4k_ik2_nt, q4::T_NVFP4>;
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            } else if (ty == q4::T_Q8_0 && (a.E % 32) == 0) {
#if defined(Q4_GPU_EMU)
                throw q4::error("ik2_moe_up_grouped: Q8_0 grouped kernel disabled on CPU-EMU (requires 32-lane warp)");
#else
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_up_grouped", a.n_ff, 8, 0);
                auto * const   k  = &q4k_ik2_moe_up_grouped_entry<q4k_ik2_nt, q4::T_Q8_0>;
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
#endif
            } else {
                throw q4::error("ik2_moe_up_grouped: unsupported type " + std::to_string(ty));
            }
            break;
        }
        case q4_ik2_moe_down_grouped: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.E <= 0 || a.n_ff <= 0 || a.k_used <= 0 || n_slots > 8192 || a.n_expert <= 0 ||
                a.n_expert > 256 || a.x == nullptr || a.aux_ptr == nullptr || a.wts == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_down_grouped: invalid shape");
            }
            if ((uint64_t) a.n_ff > (UINT64_MAX / sizeof(float)) / (uint64_t) n_slots ||
                (uint64_t) a.E > (UINT64_MAX / sizeof(float)) / (uint64_t) n_slots) {
                throw q4::error("ik2_moe_down_grouped: activation extent overflow");
            }
            const size_t x_bytes     = (size_t) n_slots * (size_t) a.n_ff * sizeof(float);
            const size_t out_bytes   = (size_t) n_slots * (size_t) a.E * sizeof(float);
            const size_t wts_bytes   = (size_t) n_slots * sizeof(float);
            const size_t g_max       = (n_slots <= 64) ? 64u : (size_t) n_slots;
            const size_t meta_bytes  = (1u + 6u * g_max) * sizeof(int32_t);
            const size_t scale_bytes = (size_t) a.n_expert * sizeof(float);
            if (q4g_ranges_overlap(a.out, out_bytes, a.x, x_bytes) ||
                q4g_ranges_overlap(a.out, out_bytes, a.aux_ptr, meta_bytes) ||
                q4g_ranges_overlap(a.out, out_bytes, a.wts, wts_bytes) ||
                (a.scale_d != nullptr && q4g_ranges_overlap(a.out, out_bytes, a.scale_d, scale_bytes))) {
                throw q4::error("ik2_moe_down_grouped: output buffer overlaps inputs or metadata");
            }
            q4g_ik2_validate_wdesc("ik2_moe_down_grouped", "w_d", a.w_d, a.n_ff, a.E, a.n_expert, a.k_used, true);
            const uint32_t ty = a.w_d.type;
            const unsigned gy = q4g_ik2_checked_grid_dim("ik2_moe_down_grouped", n_slots, 1, 1);
            if (ty == q4::T_NVFP4 && (a.n_ff % 64) == 0) {
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_down_grouped", a.E, 64, 0);
                auto * const   k  = &q4k_ik2_moe_down_grouped_entry<q4k_ik2_nt, q4::T_NVFP4>;
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
            } else if (ty == q4::T_Q8_0 && (a.n_ff % 32) == 0) {
#if defined(Q4_GPU_EMU)
                throw q4::error("ik2_moe_down_grouped: Q8_0 grouped kernel disabled on CPU-EMU (requires 32-lane warp)");
#else
                const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_down_grouped", a.E, 8, 0);
                auto * const   k  = &q4k_ik2_moe_down_grouped_entry<q4k_ik2_nt, q4::T_Q8_0>;
                Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_ik2_nt), 0u, s, a);
#endif
            } else {
                throw q4::error("ik2_moe_down_grouped: unsupported type " + std::to_string(ty));
            }
            break;
        }
        case q4_ik2_moe_reduce_conv: {
            const int64_t n_slots = static_cast<int64_t>(a.T) * static_cast<int64_t>(a.k_used);
            if (a.T <= 0 || a.E <= 0 || a.k_used <= 0 || n_slots > 8192 || a.x == nullptr || a.out == nullptr) {
                throw q4::error("ik2_moe_reduce_conv: invalid shape");
            }
            if (a.w != nullptr && a.hist != nullptr && (a.taps <= 0 || a.taps > 8)) {
                throw q4::error("ik2_moe_reduce_conv: invalid conv taps");
            }
            constexpr int  nt = 64;
            const unsigned gx = q4g_ik2_checked_grid_dim("ik2_moe_reduce_conv", a.E, nt, 0);
            auto * const   k  = (a.taps == 4) ? &q4k_ik2_moe_reduce_conv_entry<nt, true>
                                              : &q4k_ik2_moe_reduce_conv_entry<nt, false>;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) nt), 0u, s, a);
            break;
        }
        default:
            throw q4::error("ik2_ext: unknown op " + std::to_string(a.op));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
bool q4g_hy4_mla_volta_tc_ready();
#endif

void q4g_w34_check() {
    q4g_check_kernel(&q4k_swa_ext_entry<q4k_swa_nt>, q4k_swa_nt, "q4k_swa_ext<128>");
    q4g_check_kernel(&q4k_hc_stream_ext_entry<q4k_hc_stream_nt>, q4k_hc_stream_nt, "q4k_hc_stream_ext<256>");
    q4g_check_kernel(&q4k_kv_step_plain_entry<q4k_kv_step_nt>, q4k_kv_step_nt, "q4k_kv_step_plain<256>");
    q4g_check_kernel(&q4k_kv_step_hadamard_entry<q4k_kv_step_nt>, q4k_kv_step_nt, "q4k_kv_step_hadamard<256>");
    q4g_check_kernel(&q4k_kv_ring_pack_entry<q4k_kv_ring_nt>, q4k_kv_ring_nt, "q4k_kv_ring_pack<256>");
    q4g_check_kernel(&q4k_kv_ring_unpack_entry<q4k_kv_ring_nt>, q4k_kv_ring_nt, "q4k_kv_ring_unpack<256>");
    q4g_check_kernel(&q4k_kv_paged_attn_entry<q4k_kv_paged_nt>, q4k_kv_paged_nt, "q4k_kv_paged_attn<128>");
    q4g_check_kernel(&q4k_engram_dequant_entry<q4k_engram_nt>, q4k_engram_nt, "q4k_engram_dequant<256>");
    q4g_check_kernel(&q4k_dfly2_argmax_entry<q4k_drafter_nt>, q4k_drafter_nt, "q4k_dfly2_argmax<256>");
    q4g_check_kernel(&q4k_dfly2_verify_reduce_entry<64>, 64, "q4k_dfly2_verify_reduce<64>");
    q4g_check_kernel(&q4k_dspark_fuse_norm_entry<q4k_drafter_nt>, q4k_drafter_nt, "q4k_dspark_fuse_norm<256>");
    q4g_check_kernel(&q4k_dspark_proj_entry<q4k_drafter_nt>, q4k_drafter_nt, "q4k_dspark_proj<256>");
    q4g_check_kernel(&q4k_dspark_logits_entry<q4k_drafter_nt>, q4k_drafter_nt, "q4k_dspark_logits<256>");
    q4g_check_kernel(&q4k_dspark_pick_entry<q4k_drafter_nt>, q4k_drafter_nt, "q4k_dspark_pick<256>");
#define Q4W34_CHK_IQ(T)                                                                            \
    q4g_check_kernel(&q4k_nvfp4_iq_decode_rdna_entry<q4k_rdna_iq_nt, q4::T_##T>, q4k_rdna_iq_nt,   \
                     "q4k_nvfp4_iq_decode_rdna<256, " #T ">");                                     \
    q4g_check_kernel(&q4k_nvfp4_iq_gemv_rdna_entry<q4k_rdna_iq_nt, q4::T_##T>, q4k_rdna_iq_nt,     \
                     "q4k_nvfp4_iq_gemv_rdna<256, " #T ">");
    Q4W34_RDNA_IQ_TYPES(Q4W34_CHK_IQ)
#undef Q4W34_CHK_IQ
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // J01 / W3: Configure Volta MLA opt-in SMEM eagerly per device before graph capture.
    (void) q4g_hy4_mla_volta_tc_ready();
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_ik2_attn_split_fused_hip_entry<q4k_ik2_attn_nt>, q4k_ik2_attn_nt,
                     "q4k_ik2_attn_split_fused_hip<128>");
    maya::rdna_h41i::q4g_h41i_check();
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Wave W3 Hy4-Flash production GPU operators (q4k_hy4.h)

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_hc_init_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_init_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_hc_pre_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_pre_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_hc_post_norm_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_post_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_hc_head_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_head_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_rms_norm_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_rms_norm_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_engram_rows_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_engram_rows_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_engram_mix_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_engram_mix_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_rope_split_q_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_rope_split_q_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_kv_store_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_kv_store_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_rope_heads_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_rope_heads_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_cache_append_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_cache_append_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_pool_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_pool_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_score_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_score_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_select_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_select_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_attn_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_attn_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_sigmoid_mul_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_sigmoid_mul_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_swiglu_clamp_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_swiglu_clamp_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_route_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_moe_route_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_accum_add_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_accum_add_body<NT>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_gu_clamp_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_moe_gu_clamp_body<NT, TYPE>(q4_item(), lds, a);
}
template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_head_mm_body<NT, TYPE>(q4_item(), lds, a);
}
#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_decode_fast_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_decode_fast_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_decode_splitk_p1_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_decode_splitk_p1_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_decode_splitk_p2_entry(const q4a_hy4 a) {
    q4k_hy4_mla_decode_splitk_p2_body<NT>(q4_item(), a);
}
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_gu_clamp_q4_0_fast_entry(const q4a_hy4 a) {
    q4k_hy4_moe_gu_clamp_q4_0_fast_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_gu_clamp_q4_0_preq_entry(const q4a_hy4 a) {
    q4k_hy4_moe_gu_clamp_q4_0_preq_body<NT>(q4_item(), a);
}
template <int NT, uint32_t TYPE, bool GROUPED = true, int MAX_NB = 256>
__global__ void Q4_CUDA_LB(NT, GROUPED ? 2 : 4) q4k_hy4_moe_gu_clamp_iq_fast_entry(const q4a_hy4 a) {
    q4k_hy4_moe_gu_clamp_iq_fast_body<NT, TYPE, GROUPED, MAX_NB>(q4_item(), a);
}
template <int NT, int LANES> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_q8_0_fast_entry(const q4a_hy4 a) {
    q4k_hy4_head_mm_q8_0_fast_body<NT, LANES>(q4_item(), a);
}
template <int NT, int LANES, int BT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_q8_0_prefill_entry(const q4a_hy4 a) {
    q4k_hy4_head_mm_q8_0_prefill_body<NT, LANES, BT>(q4_item(), a);
}
template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_kquant_prefill_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_head_mm_kquant_prefill_body<NT, TYPE>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_score_fast_entry(const q4a_hy4 a) {
    q4k_hy4_ix_score_fast_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_ix_select_fast_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_ix_select_fast_body<NT>(q4_item(), lds, a);
}
__global__ void Q4_LAUNCH_BOUNDS(32) q4k_hy4_moe_route_warp32_entry(const q4a_hy4 a) {
    q4k_hy4_moe_route_warp32_body(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_route_2stage256_entry(const q4a_hy4 a) {
    q4k_hy4_moe_route_2stage256_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_moe_route_fast256_entry(const q4a_hy4 a) {
    q4k_hy4_moe_route_fast256_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_f16_fast_entry(const q4a_hy4 a) {
    q4k_hy4_head_mm_f16_fast_body<NT>(q4_item(), a);
}
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_prefill_tc_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_prefill_tc_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_head_mm_q8_0_tc_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_head_mm_q8_0_tc_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_pq8_imma_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_pq8_imma_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_pq8_imma_p1_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_pq8_imma_p1_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_nvfp4_imma_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_nvfp4_imma_body<NT>(q4_item(), lds, a);
}
bool q4g_hy4_mla_tc_ready() {
    static q4g_cuda_cap_cache c;
    constexpr size_t tc_lds =
        (size_t) 16 * 584 * sizeof(uint16_t) * 2u + (size_t) 4 * 16 * 16 * sizeof(float) +
        (size_t) 16 * 16 * sizeof(uint16_t) + (size_t) 3 * 16 * sizeof(float);
    return c.query(&q4k_hy4_mla_prefill_tc_entry<q4k_hy4_nt>, 80, tc_lds, q4g_peer_context_generation(), q4k_hy4_nt);
}
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_mla_prefill_volta_tc_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_prefill_volta_tc_body<NT>(q4_item(), lds, a);
}
template <int NT>
__global__ void Q4_CUDA_LB(NT, 1) q4k_hy4_mla_decode_tc_p1_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_mla_decode_tc_p1_body<NT>(q4_item(), lds, a);
}
#if defined(Q4_GPU_CUDA)
#if !defined(Q4_GPU_EMU)
// B06: Never classify cudaErrorInsufficientDriver or sticky context faults as optional capability misses.
static bool q4g_hy4_is_cap_miss_error(q4g_error_t e) {
    return e == cudaErrorInvalidDeviceFunction || e == cudaErrorNoKernelImageForDevice ||
           e == cudaErrorInvalidValue || e == cudaErrorNotSupported;
}
#endif
#endif

bool q4g_hy4_mla_volta_tc_ready() {
    constexpr size_t v_lds = q4k_hy4_mla_volta_tc_lds();
    int dev = 0;
    Q4G_CHECK(Q4G(GetDevice)(&dev));
    if (dev < 0) return false;

    const uint64_t     live_gen = q4g_peer_context_generation();
    const void * const fn_ptr   = reinterpret_cast<const void *>(&q4k_hy4_mla_prefill_volta_tc_entry<q4k_hy4_nt>);
    struct volta_cache_slot {
        uint64_t     ctx_gen = 0;
        const void * fn      = nullptr;
        int8_t       state   = 0;  // 0 = unknown, 1 = no, 2 = ready
    };
    static std::mutex       cache_mu;
    static volta_cache_slot configured[64];
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(cache_mu);
        if (configured[dev].ctx_gen == live_gen && configured[dev].fn == fn_ptr && configured[dev].state != 0) {
            return configured[dev].state == 2;
        }
    }

    const q4g_device_info di = q4g_query_device(dev);
    Q4G(FuncAttributes) attr{};
    const q4g_error_t ae = Q4G(FuncGetAttributes)(&attr, fn_ptr);
    bool ok = false;
    if (ae != Q4G(Success)) {
        if (q4g_hy4_is_cap_miss_error(ae)) {
            (void) Q4G(GetLastError)();
        } else {
            Q4G_CHECK(ae);
        }
    } else {
        int optin = 0;
        const q4g_error_t oe = Q4G(DeviceGetAttribute)(&optin, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), dev);
        if (oe != Q4G(Success)) {
            if (q4g_hy4_is_cap_miss_error(oe)) {
                (void) Q4G(GetLastError)();
                optin = 0;
            } else {
                Q4G_CHECK(oe);
            }
        }
        if (optin > 0 && attr.maxThreadsPerBlock >= q4k_hy4_nt &&
            q4k_hy4_mla_volta_tc_eligible(di.cc, attr.binaryVersion, attr.ptxVersion,
                                          di.caps.has_hmma884, di.caps.has_hmma1688,
                                          (size_t) optin, attr.sharedSizeBytes, v_lds)) {
            const q4g_error_t se = Q4G(FuncSetAttribute)(
                fn_ptr, Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) v_lds);
            if (se == Q4G(Success)) {
                ok = true;
            } else if (q4g_hy4_is_cap_miss_error(se)) {
                (void) Q4G(GetLastError)();
            } else {
                Q4G_CHECK(se);
            }
        }
    }

    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(cache_mu);
        configured[dev].ctx_gen = live_gen;
        configured[dev].fn      = fn_ptr;
        configured[dev].state   = ok ? 2 : 1;
    }
    return ok;
}
bool q4g_hy4_mla_decode_tc_ready() {
    static const bool enabled = []() -> bool {
        const char * e = std::getenv("MAYA_HY4_ATTN_TC");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    if (!enabled) return false;
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) return false;
    const void * const fn_ptr   = (const void *) &q4k_hy4_mla_decode_tc_p1_entry<q4k_hy4_nt>;
    const size_t       tc_lds   = q4k_hy4_mla_decode_tc_lds();
    const uint64_t     live_gen = q4g_peer_context_generation();
    struct tc_cache_slot {
        uint64_t     ctx_gen = 0u;
        const void * fn      = nullptr;
        int          state   = 0;
    };
    static std::mutex    cache_mu;
    static tc_cache_slot configured[64];
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(cache_mu);
        if (configured[dev].ctx_gen == live_gen && configured[dev].fn == fn_ptr && configured[dev].state != 0) {
            return configured[dev].state == 2;
        }
    }
    bool ok = q4g_cuda_kernel_capable_range_dev(dev, fn_ptr, 70, 0, tc_lds, q4k_hy4_nt);
    if (ok) {
        const q4g_error_t se = Q4G(FuncSetAttribute)(
            fn_ptr, Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) tc_lds);
        if (se != Q4G(Success)) {
            ok = false;
            (void) Q4G(GetLastError)();
        }
    }
    if (live_gen != 0u && dev < 64) {
        std::lock_guard<std::mutex> lk(cache_mu);
        configured[dev].ctx_gen = live_gen;
        configured[dev].fn      = fn_ptr;
        configured[dev].state   = ok ? 2 : 1;
    }
    return ok;
}
bool q4g_hy4_head_mm_tc_ready() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_hy4_head_mm_q8_0_tc_entry<q4k_hy4_nt>, 80, 0u, q4g_peer_context_generation(), q4k_hy4_nt);
}
bool q4g_hy4_pq8_imma_ready() {
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_hy4_pq8_imma_entry<q4k_hy4_nt>, 80, 0u, q4g_peer_context_generation(), q4k_hy4_nt);
}
#endif
#endif
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_hc_pre_bf16_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_pre_bf16_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_quant_x_q8_entry(const q4a_hy4 a) {
    q4k_hy4_quant_x_q8_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_quant_x_q8_1_entry(const q4a_hy4 a) {
    q4k_hy4_quant_x_q8_1_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_quant_x_q8_p1_entry(const q4a_hy4 a) {
    q4k_hy4_quant_x_q8_p1_body<NT>(q4_item(), a);
}
template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_pq8_gemv_entry(const q4a_hy4 a) {
    q4k_hy4_pq8_gemv_body<NT, TC>(q4_item(), a);
}
template <int NT, int TC, int LANES = 16> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_nvfp4_gemv_entry(const q4a_hy4 a) {
    q4k_hy4_nvfp4_gemv_body<NT, TC, LANES>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_argmax_val_entry(const q4a_hy4 a) {
    q4k_hy4_argmax_val_body<NT>(q4_item(), a);
}
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_hy4_dfly_conf_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_dfly_conf_body<NT>(q4_item(), lds, a);
}

namespace {
std::atomic<uint64_t> & q4g_hy4_splitk_counter() noexcept {
    static std::atomic<uint64_t> c{0u};
    return c;
}

inline bool hy4_checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0ull && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool hy4_spans_overlap_or_wrap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0ull || b_bytes == 0ull) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a_bytes > static_cast<uint64_t>(UINTPTR_MAX - a0) ||
        b_bytes > static_cast<uint64_t>(UINTPTR_MAX - b0)) {
        return true;
    }
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a_bytes);
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b_bytes);
    return (a0 < b1) && (b0 < a1);
}
}  // namespace

void q4g_hy4_validate_moe_gu_clamp(const q4a_hy4 & a) {
    if (a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
        a.w_g.n_in != a.w_u.n_in || a.w_g.n_out != a.w_u.n_out || a.w_g.type != a.w_u.type ||
        !a.x || !a.sel_idx || !a.out ||
        (a.w_g.data == nullptr && a.w_g.experts == nullptr) ||
        (a.w_u.data == nullptr && a.w_u.experts == nullptr)) {
        throw q4::error("hy4_ext: moe_gu_clamp invalid args");
    }
    const uint64_t gx_ord = (static_cast<uint64_t>(a.w_g.n_out) + 15ull) / 16ull;
    if (gx_ord > 2147483647ull || a.top_k > 65535 || a.T > 65535) {
        throw q4::error("hy4_ext: moe_gu_clamp grid dimensions exceed device launch limits");
    }
    const auto * ti = q4::get_type_info(a.w_g.type);
    if (ti == nullptr || ti->block == 0 || (static_cast<uint32_t>(a.w_g.n_in) % ti->block) != 0u) {
        throw q4::error("hy4_ext: moe_gu_clamp weight type or n_in block packing invalid");
    }
    const uint64_t min_rb = q4::row_bytes(a.w_g.type, a.w_g.n_in);
    if (min_rb == 0ull || a.w_g.row_bytes < min_rb || a.w_u.row_bytes < min_rb) {
        throw q4::error("hy4_ext: moe_gu_clamp weight row_bytes smaller than row extent");
    }
    uint64_t min_es_g = 0ull, min_es_u = 0ull;
    if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.w_g.n_out), a.w_g.row_bytes, min_es_g) ||
        !hy4_checked_mul_u64(static_cast<uint64_t>(a.w_u.n_out), a.w_u.row_bytes, min_es_u)) {
        throw q4::error("hy4_ext: moe_gu_clamp weight slice extent overflow");
    }
    uint64_t wg_span = min_es_g, wu_span = min_es_u;
    if (a.w_g.experts == nullptr) {
        if ((a.n_expert > 1 || a.w_g.expert_stride != 0ull) && a.w_g.expert_stride < min_es_g) {
            throw q4::error("hy4_ext: moe_gu_clamp w_g expert_stride smaller than slice extent");
        }
        if (a.n_expert > 1) {
            uint64_t tail = 0ull;
            if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.n_expert - 1), a.w_g.expert_stride, tail) ||
                tail > UINT64_MAX - min_es_g) {
                throw q4::error("hy4_ext: moe_gu_clamp w_g extent overflow");
            }
            wg_span = tail + min_es_g;
        }
    }
    if (a.w_u.experts == nullptr) {
        if ((a.n_expert > 1 || a.w_u.expert_stride != 0ull) && a.w_u.expert_stride < min_es_u) {
            throw q4::error("hy4_ext: moe_gu_clamp w_u expert_stride smaller than slice extent");
        }
        if (a.n_expert > 1) {
            uint64_t tail = 0ull;
            if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.n_expert - 1), a.w_u.expert_stride, tail) ||
                tail > UINT64_MAX - min_es_u) {
                throw q4::error("hy4_ext: moe_gu_clamp w_u extent overflow");
            }
            wu_span = tail + min_es_u;
        }
    }
    uint64_t tk = 0ull, x_el = 0ull, x_b = 0ull, sel_b = 0ull, out_el = 0ull, out_b = 0ull, tbl_b = 0ull;
    if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.top_k), tk) ||
        !hy4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.w_g.n_in), x_el) ||
        !hy4_checked_mul_u64(x_el, sizeof(float), x_b) ||
        !hy4_checked_mul_u64(tk, sizeof(int32_t), sel_b) ||
        !hy4_checked_mul_u64(tk, static_cast<uint64_t>(a.w_g.n_out), out_el) ||
        !hy4_checked_mul_u64(out_el, sizeof(float), out_b) ||
        !hy4_checked_mul_u64(static_cast<uint64_t>(a.n_expert), sizeof(const uint8_t *), tbl_b)) {
        throw q4::error("hy4_ext: moe_gu_clamp tensor extent overflow");
    }
    if (hy4_spans_overlap_or_wrap(a.out, out_b, a.x, x_b) ||
        hy4_spans_overlap_or_wrap(a.out, out_b, a.sel_idx, sel_b) ||
        (a.w_g.experts == nullptr && hy4_spans_overlap_or_wrap(a.out, out_b, a.w_g.data, wg_span)) ||
        (a.w_u.experts == nullptr && hy4_spans_overlap_or_wrap(a.out, out_b, a.w_u.data, wu_span)) ||
        (a.w_g.experts != nullptr && hy4_spans_overlap_or_wrap(a.out, out_b, a.w_g.experts, tbl_b)) ||
        (a.w_u.experts != nullptr && hy4_spans_overlap_or_wrap(a.out, out_b, a.w_u.experts, tbl_b))) {
        throw q4::error("hy4_ext: moe_gu_clamp output aliases input or weight buffer");
    }
    if (a.mode == 1 && a.w_g.type == q4::T_Q4_0 && a.x2 != nullptr) {
        uint64_t q_b = 0ull, nb_tot = 0ull, sc_b = 0ull;
        if ((a.w_g.n_in & 31) != 0 ||
            (reinterpret_cast<uintptr_t>(a.x2) & 15u) != 0u ||
            !hy4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.w_g.n_in), q_b) ||
            !hy4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.w_g.n_in >> 5), nb_tot) ||
            !hy4_checked_mul_u64(nb_tot, 2ull * sizeof(float), sc_b) ||
            q_b > UINT64_MAX - sc_b) {
            throw q4::error("hy4_ext: moe_gu_clamp invalid prequantized x2 layout or alignment");
        }
        const uint64_t x2_b = q_b + sc_b;
        if (hy4_spans_overlap_or_wrap(a.out, out_b, a.x2, x2_b)) {
            throw q4::error("hy4_ext: moe_gu_clamp output aliases prequantized x2 buffer");
        }
    }
}

void q4g_hy4_validate_head_mm(const q4a_hy4 & a) {
    if (a.T <= 0 || a.H <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
        a.ldx_h < a.w_g.n_in || a.ldy_h < a.w_g.n_out || !a.w_g.data || !a.x || !a.out) {
        throw q4::error("hy4_ext: head_mm invalid args");
    }
    if (a.H > 65535) {
        throw q4::error("hy4_ext: head_mm H exceeds device grid limit");
    }
    const auto * ti = q4::get_type_info(a.w_g.type);
    if (ti == nullptr || ti->block == 0 || (static_cast<uint32_t>(a.w_g.n_in) % ti->block) != 0u) {
        throw q4::error("hy4_ext: head_mm weight type or n_in block packing invalid");
    }
    const uint64_t min_rb = q4::row_bytes(a.w_g.type, a.w_g.n_in);
    if (min_rb == 0ull || a.w_g.row_bytes < min_rb) {
        throw q4::error("hy4_ext: head_mm weight row_bytes smaller than row extent");
    }
    uint64_t min_es = 0ull, w_span = 0ull, th = 0ull, x_el = 0ull, x_b = 0ull, y_el = 0ull, y_b = 0ull;
    if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.w_g.n_out), a.w_g.row_bytes, min_es)) {
        throw q4::error("hy4_ext: head_mm weight slice extent overflow");
    }
    if (a.H > 1) {
        if (a.w_g.expert_stride < min_es) {
            throw q4::error("hy4_ext: head_mm weight expert_stride smaller than slice extent");
        }
        uint64_t tail = 0ull;
        if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.H - 1), a.w_g.expert_stride, tail) ||
            tail > UINT64_MAX - min_es) {
            throw q4::error("hy4_ext: head_mm weight extent overflow");
        }
        w_span = tail + min_es;
    } else {
        w_span = min_es;
    }
    if (!hy4_checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.H), th) ||
        !hy4_checked_mul_u64(th, static_cast<uint64_t>(a.ldx_h), x_el) ||
        !hy4_checked_mul_u64(x_el, sizeof(float), x_b) ||
        !hy4_checked_mul_u64(th, static_cast<uint64_t>(a.ldy_h), y_el) ||
        !hy4_checked_mul_u64(y_el, sizeof(float), y_b)) {
        throw q4::error("hy4_ext: head_mm activation extent overflow");
    }
    if (hy4_spans_overlap_or_wrap(a.out, y_b, a.x, x_b) ||
        hy4_spans_overlap_or_wrap(a.out, y_b, a.w_g.data, w_span)) {
        throw q4::error("hy4_ext: head_mm output aliases input or weight buffer");
    }
}

uint64_t q4g_hy4_splitk_launch_count() {
    return q4g_hy4_splitk_counter().load(std::memory_order_relaxed);
}

void q4g_hy4_ext(q4g_stream_t s, const q4a_hy4 & a, bool fast_mode, bool prompt_fast, size_t scratch_bytes,
                 const q4_gpu_caps * caps) {
    constexpr int NT = q4k_hy4_nt;
    if (a.T <= 0 && a.op != q4_hy4_ix_pool) {
        throw q4::error("hy4_ext: T must be positive");
    }
    const size_t red_lds = q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(NT) * sizeof(float));
    switch (a.op) {
        case q4_hy4_hc_init: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: hc_init invalid args (HC in 1..8, E > 0)");
            }
            const int64_t total = (int64_t) a.T * a.HC * a.E;
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_hc_init_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_hc_pre: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x3 || !a.x4 || !a.out || !a.out2 ||
                (a.mode != 2 && !a.x2) || (a.mode == 2 && !a.w_g.data)) {
                throw q4::error("hy4_ext: hc_pre invalid args");
            }
            if (a.mode == 2) {
                const uint64_t need_he = static_cast<uint64_t>(a.HC) * static_cast<uint64_t>(a.E);
                const uint64_t need_rb = need_he * sizeof(uint16_t);
                bool mode2_ok = fast_mode && prompt_fast && a.HC == 4 && a.T > 16 &&
                                (need_he & 3ull) == 0ull && a.w_g.type == q4::T_BF16 &&
                                a.w_g.data != nullptr && a.w_g.n_in == static_cast<int32_t>(need_he) &&
                                a.w_g.n_out == 8 && a.w_g.row_bytes == need_rb &&
                                ((reinterpret_cast<uintptr_t>(a.w_g.data)) & 7u) == 0u;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                const bool rdna32_ok = (caps != nullptr) ? (caps->is_rdna_wmma && caps->warp == 32)
                                                         : maya::rdna_h41i::is_rdna_wmma_device();
                mode2_ok = mode2_ok && rdna32_ok;
#else
                (void) caps;
                mode2_ok = false;
#endif
                if (mode2_ok) {
                    const size_t lds = q4a_lds_step(q4a_lds_step(0u, 72u * sizeof(float)), 8u * sizeof(float));
                    Q4_LAUNCH((&q4k_hy4_hc_pre_bf16_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
                    break;
                }
                if (a.x2 == nullptr) {
                    throw q4::error("hy4_ext: hc_pre mode 2 requires qualified HIP wave32 device and dense 8x4E BF16 weights");
                }
            }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.mode == 1 && maya::rdna_h41i::try_hy4_hc_pre_rdna(reinterpret_cast<void *>(s), a, true)) {
                break;
            }
#endif
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_hc_pre_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_hc_post_norm: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.out) {
                throw q4::error("hy4_ext: hc_post_norm invalid args");
            }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (fast_mode && maya::rdna_h41i::try_hy4_hc_post_norm_rdna(reinterpret_cast<void *>(s), a, true)) {
                break;
            }
#endif
            Q4_LAUNCH((&q4k_hy4_hc_post_norm_entry<NT>), dim3((unsigned) a.T), dim3(NT), red_lds, s, a);
            break;
        }
        case q4_hy4_hc_head: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.x3 || !a.x4 || !a.out) {
                throw q4::error("hy4_ext: hc_head invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_hc_head_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_rms_norm: {
            if (a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: rms_norm invalid args");
            }
            Q4_LAUNCH((&q4k_hy4_rms_norm_entry<NT>), dim3((unsigned) a.T), dim3(NT), red_lds, s, a);
            break;
        }
        case q4_hy4_engram_rows: {
            if (a.cols <= 0 || a.eg_dim <= 0 || !a.raw_u8 || !a.x || !a.w || !a.out) {
                throw q4::error("hy4_ext: engram_rows invalid args");
            }
            const unsigned gy = (a.T > 65535) ? 65535u : (unsigned) a.T;
            Q4_LAUNCH((&q4k_hy4_engram_rows_entry<NT>), dim3((unsigned) a.cols, gy), dim3(NT), red_lds, s, a);
            break;
        }
        case q4_hy4_engram_mix: {
            if (a.HC < 1 || a.HC > 8 || a.E <= 0 || !a.x || !a.x2 || !a.x3 || !a.x4 || !a.x5 || !a.w || !a.out) {
                throw q4::error("hy4_ext: engram_mix invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, 8u * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_engram_mix_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_rope_split_q: {
            if (a.H <= 0 || a.KM <= a.ROT || a.KL <= 0 || a.ROT < 2 || (a.ROT & 1) != 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: rope_split_q invalid args");
            }
            const int64_t total = (int64_t) a.T * a.H * (a.ROT / 2);
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_rope_split_q_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_kv_store: {
            if (a.KL <= 0 || a.ROT < 2 || (a.ROT & 1) != 0 || a.kv_cap <= 0 ||
                (a.d_pos == nullptr && (a.pos0 < 0 || (int64_t) a.pos0 + (int64_t) a.T > (int64_t) a.kv_cap)) ||
                !a.x || !a.w || !a.state) {
                throw q4::error("hy4_ext: kv_store invalid args or cache overflow");
            }
            Q4_LAUNCH((&q4k_hy4_kv_store_entry<NT>), dim3((unsigned) a.T), dim3(NT), red_lds, s, a);
            break;
        }
        case q4_hy4_rope_heads: {
            if (a.IH <= 0 || a.ID < a.ROT || a.ROT < 2 || (a.ROT & 1) != 0 || !a.out) {
                throw q4::error("hy4_ext: rope_heads invalid args");
            }
            const int64_t total = (int64_t) a.T * a.IH * (a.ROT / 2);
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_rope_heads_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_ix_cache_append: {
            if (a.ID <= 0 || a.kv_cap <= 0 ||
                (a.d_pos == nullptr && (a.pos0 < 0 || (int64_t) a.pos0 + (int64_t) a.T > (int64_t) a.kv_cap)) ||
                !a.x || !a.x2 || !a.state) {
                throw q4::error("hy4_ext: ix_cache_append invalid args or cache overflow");
            }
            const int64_t total = (int64_t) a.T * a.ID;
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_ix_cache_append_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_ix_pool: {
            const int64_t t_eff  = (a.T > 0) ? static_cast<int64_t>(a.T) : 1;
            const int64_t kp_eff = (a.KPOOL > 0) ? static_cast<int64_t>(a.KPOOL) : 1;
            const int64_t np64   = (a.d_pos != nullptr) ? ((t_eff + kp_eff - 1) / kp_eff) : static_cast<int64_t>(a.n_pools);
            if (np64 <= 0) break;
            if (np64 > 2147483647ll) {
                throw q4::error("hy4_ext: ix_pool pool count overflow");
            }
            const int np = static_cast<int>(np64);
            if (a.ID <= 0 || a.ID < a.ROT || a.ROT < 2 || (a.ROT & 1) != 0 || a.KPOOL < 2 || a.KPOOL > 16 ||
                (a.d_pos == nullptr && a.g0 < 0) || !a.state || !a.state2 || !a.x || !a.w) {
                throw q4::error("hy4_ext: ix_pool invalid args");
            }
            const size_t lds = q4a_lds_step(red_lds, (size_t) a.ID * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_ix_pool_entry<NT>), dim3((unsigned) np), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_ix_score: {
            if (a.n_pools <= 0) break;
            if (a.IH <= 0 || a.ID <= 0 || a.KPOOL < 2 || !a.x || !a.x2 || !a.state2 || !a.scores) {
                throw q4::error("hy4_ext: ix_score invalid args");
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.ID == 128 && a.T <= 65535) {
                const unsigned gx = (unsigned) (((int64_t) a.n_pools + 7) / 8);
                Q4_LAUNCH((&q4k_hy4_ix_score_fast_entry<NT>), dim3(gx, (unsigned) a.T), dim3(NT), 0u, s, a);
                break;
            }
#endif
            const unsigned gx = (unsigned) (((int64_t) a.n_pools + (int64_t) NT - 1) / (int64_t) NT);
            const unsigned gy = (a.T > 65535) ? 65535u : (unsigned) a.T;
            Q4_LAUNCH((&q4k_hy4_ix_score_entry<NT>), dim3(gx, gy), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_ix_select: {
            if (a.KPOOL < 2 || a.top_pools < 0 || a.ldk <= 0 || !a.sel_idx || !a.sel_nk) {
                throw q4::error("hy4_ext: ix_select invalid args");
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (a.top_pools > 0 && a.top_pools <= 512) {
                Q4_LAUNCH((&q4k_hy4_ix_select_fast_entry<NT>), dim3((unsigned) a.T), dim3(NT),
                          q4k_hy4_ix_select_fast_lds(), s, a);
                break;
            }
#endif
            const size_t lds = (size_t) NT * (sizeof(float) + sizeof(int32_t));
            Q4_LAUNCH((&q4k_hy4_ix_select_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_mla_attn: {
            // B09: Validate ALL layout, stride, format, and mode bounds BEFORE any dispatch!
            if (a.T <= 0 || a.H <= 0 || a.KL <= 0 || a.KM <= 0 || a.kv_cap <= 0 || a.ROT < 0 || !a.x || !a.state || !a.out) {
                throw q4::error("hy4_ext: mla_attn invalid args");
            }
            const int64_t kr64 = (int64_t) a.KL + (int64_t) a.ROT;
            if (kr64 <= 0 || kr64 > (int64_t) INT32_MAX - 4) {
                throw q4::error("hy4_ext: mla_attn KL + ROT out of range");
            }
            if (a.kv_fmt != 0 && a.kv_fmt != 1 && a.kv_fmt != 3) {
                throw q4::error("hy4_ext: mla_attn unsupported kv_fmt " + std::to_string(a.kv_fmt));
            }
            if (a.mode < 0 || a.mode > 2 || a.N_SWA < 0 || a.g0 < 0) {
                throw q4::error("hy4_ext: mla_attn invalid mode, N_SWA, or g0");
            }
            if (a.attn_scale != 0.0f && (!std::isfinite(a.attn_scale) || a.attn_scale < 0.0f)) {
                throw q4::error("hy4_ext: mla_attn invalid attn_scale");
            }
            if (a.mode == 1) {
                if (!a.sel_idx || !a.sel_nk || a.ldk <= 0) {
                    throw q4::error("hy4_ext: mla_attn indexed mode requires sel_idx/sel_nk");
                }
            } else {
                const int64_t end_pos = (int64_t) a.pos0 + (int64_t) a.T;
                if (a.d_pos == nullptr && (a.pos0 < 0 || end_pos > (int64_t) INT32_MAX)) {
                    throw q4::error("hy4_ext: mla_attn invalid active range");
                }
            }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (maya::rdna_h41i::try_hy4_mla_attn_rdna(s, a, fast_mode, prompt_fast)) {
                break;
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (fast_mode && prompt_fast && a.T > 16 && a.mode == 0 && a.KL == 512 && a.ROT == 64 &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) && q4g_hy4_mla_tc_ready()) {
                constexpr size_t tc_lds =
                    (size_t) 16 * 584 * sizeof(uint16_t) * 2u + (size_t) 4 * 16 * 16 * sizeof(float) +
                    (size_t) 16 * 16 * sizeof(uint16_t) + (size_t) 3 * 16 * sizeof(float);
                const unsigned gx = (unsigned) (((int64_t) a.T + 15) / 16);
                Q4_LAUNCH((&q4k_hy4_mla_prefill_tc_entry<NT>), dim3(gx, (unsigned) a.H), dim3(NT), tc_lds, s, a);
                break;
            }
            if (fast_mode && prompt_fast && a.T > 16 && a.mode == 0 && a.KL == 512 && a.ROT == 64 &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) && q4g_hy4_mla_volta_tc_ready()) {
                constexpr size_t v_lds = q4k_hy4_mla_volta_tc_lds();
                const unsigned   gx    = (unsigned) (((int64_t) a.T + 15) / 16);
                Q4_LAUNCH((&q4k_hy4_mla_prefill_volta_tc_entry<NT>), dim3(gx, (unsigned) a.H), dim3(NT), v_lds, s, a);
                break;
            }
#endif
#if defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
            // B09: Restrict Split-K / HMMA TC fast path strictly to verified/sized scratch capacity
            // >= T * H * eff_splits * 516 floats AND 16-byte alignment on BOTH scratch and output and T <= 16.
            const int      ns_ctas         = q4k_hy4_mla_splitk_ns_ctas(a.H, a.T);
            const bool     splitk_shape_ok = (fast_mode && a.KL == 512 && a.ROT >= 0 && a.ROT <= 64 && a.T <= 16 &&
                                              (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3) && ns_ctas > 0);
            const uint64_t eff_splits      = splitk_shape_ok ? q4k_hy4_mla_splitk_eff_splits(a.H, a.T) : 0ull;
            const uint64_t need_splitk_bytes =
                splitk_shape_ok ? ((uint64_t) a.T * (uint64_t) a.H * eff_splits * 516ull * sizeof(float)) : UINT64_MAX;
            const bool splitk_aligned16 = (a.scratch != nullptr) &&
                                          ((((uintptr_t) a.scratch) & 15u) == 0u) &&
                                          ((((uintptr_t) a.out) & 15u) == 0u);
            const bool splitk_sized = (scratch_bytes > 0u) && (static_cast<uint64_t>(scratch_bytes) >= need_splitk_bytes);
            if (splitk_shape_ok && splitk_aligned16 && splitk_sized) {
                q4g_hy4_splitk_counter().fetch_add(1u, std::memory_order_relaxed);
                q4a_hy4 sk = a;
                sk.slot    = ns_ctas;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                if (a.ROT == 64 && a.H >= 16 && (a.H % 16) == 0 && q4g_hy4_mla_decode_tc_ready()) {
                    Q4_LAUNCH((&q4k_hy4_mla_decode_tc_p1_entry<NT>),
                              dim3((unsigned) ns_ctas, (unsigned) (a.H / 16), (unsigned) a.T), dim3(NT),
                              q4k_hy4_mla_decode_tc_lds(), s, sk);
                    Q4_LAUNCH((&q4k_hy4_mla_decode_splitk_p2_entry<32>),
                              dim3(4u, (unsigned) a.H, (unsigned) a.T), dim3(32u), 0u, s, sk);
                    break;
                }
#endif
                const size_t   p1_lds = (a.H == 4) ? (4u * 576u * sizeof(float)) : (2u * 576u * sizeof(float));
                const unsigned gz     = (a.H == 4) ? 1u : (unsigned) (a.H / 8);
                Q4_LAUNCH((&q4k_hy4_mla_decode_splitk_p1_entry<NT>),
                          dim3((unsigned) ns_ctas, (unsigned) a.T, gz), dim3(NT), p1_lds, s, sk);
#if defined(Q4_GPU_EMU)
                Q4_LAUNCH((&q4k_hy4_mla_decode_splitk_p2_entry<64>),
                          dim3(4u, (unsigned) a.H, (unsigned) a.T), dim3(64u), 0u, s, sk);
#else
                Q4_LAUNCH((&q4k_hy4_mla_decode_splitk_p2_entry<32>),
                          dim3(4u, (unsigned) a.H, (unsigned) a.T), dim3(32u), 0u, s, sk);
#endif
                break;
            }
            if (fast_mode && a.KL == 512 && a.ROT >= 0 && a.ROT <= 64 &&
                (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3)) {
                constexpr size_t dec_lds = (8u + 8u + 8u * 512u) * sizeof(float);
                Q4_LAUNCH((&q4k_hy4_mla_decode_fast_entry<NT>), dim3((unsigned) a.H, (unsigned) a.T), dim3(NT),
                          dec_lds, s, a);
                break;
            }
#endif
            (void) fast_mode;
            (void) prompt_fast;
            const size_t lds = q4a_lds_step(red_lds, (size_t) a.KL * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_mla_attn_entry<NT>), dim3((unsigned) a.H, (unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_sigmoid_mul: {
            if (a.E <= 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: sigmoid_mul invalid args");
            }
            const int64_t total = (int64_t) a.T * a.E;
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_sigmoid_mul_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_swiglu_clamp: {
            if (a.E <= 0 || !a.x || !a.x2 || !a.out) {
                throw q4::error("hy4_ext: swiglu_clamp invalid args");
            }
            const int64_t total = (int64_t) a.T * a.E;
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_swiglu_clamp_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_moe_route: {
            if (a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 256 || !a.x || !a.sel_idx || !a.out) {
                throw q4::error("hy4_ext: moe_route invalid args (top_k in 1..256)");
            }
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.n_expert <= 512 && a.top_k <= 32) {
                Q4_LAUNCH((&q4k_hy4_moe_route_2stage256_entry<NT>), dim3((unsigned) a.T), dim3(NT), 0u, s, a);
                break;
            }
#endif
            size_t lds = q4a_lds_step(0u, (size_t) NT * sizeof(float));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(float));
            lds        = q4a_lds_step(lds, (size_t) NT * sizeof(int32_t));
            lds        = q4a_lds_step(lds, (size_t) a.top_k * sizeof(int32_t));
            lds        = q4a_lds_step(lds, (size_t) a.top_k * sizeof(float));
            Q4_LAUNCH((&q4k_hy4_moe_route_entry<NT>), dim3((unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_accum_add: {
            if (a.E <= 0 || !a.x || !a.out || (a.mode == 1 && (!a.x2 || a.slot < 0 || a.slot >= a.top_k))) {
                throw q4::error("hy4_ext: accum_add invalid args");
            }
            const int64_t total = (int64_t) a.T * a.E;
            const unsigned gx   = (unsigned) ((total + NT - 1) / NT);
            Q4_LAUNCH((&q4k_hy4_accum_add_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_moe_gu_clamp: {
            q4g_hy4_validate_moe_gu_clamp(a);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.mode == 1 &&
                maya::rdna_h41i::try_hy4_moe_gu_clamp_rdna(reinterpret_cast<void *>(s), a, true)) {
                break;
            }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.mode == 1 && (a.w_g.n_in & 31) == 0 && a.w_g.n_in <= 4096) {
                void (*kf)(const q4a_hy4) = nullptr;
                const bool k256           = ((a.w_g.n_in & 255) == 0);
                const bool t1_nb64        = (a.T == 1 && a.w_g.n_in <= 2048);
                const bool t1_nb128       = (a.T == 1 && a.w_g.n_in > 2048);
#define Q4HY4_IQ_FAST_PICK(T)                                                                               \
    (t1_nb64 ? &q4k_hy4_moe_gu_clamp_iq_fast_entry<NT, q4::T_##T, false, 64>                                \
             : (t1_nb128 ? &q4k_hy4_moe_gu_clamp_iq_fast_entry<NT, q4::T_##T, false, 128>                   \
                         : &q4k_hy4_moe_gu_clamp_iq_fast_entry<NT, q4::T_##T, true, 256>))
                switch (a.w_g.type) {
                    case q4::T_Q4_0:
                        kf = (a.x2 != nullptr) ? &q4k_hy4_moe_gu_clamp_q4_0_preq_entry<NT>
                                               : &q4k_hy4_moe_gu_clamp_q4_0_fast_entry<NT>;
                        break;
                    case q4::T_Q8_0:    kf = Q4HY4_IQ_FAST_PICK(Q8_0); break;
                    case q4::T_Q4_K:    if (k256) kf = Q4HY4_IQ_FAST_PICK(Q4_K); break;
                    case q4::T_Q6_K:    if (k256) kf = Q4HY4_IQ_FAST_PICK(Q6_K); break;
                    case q4::T_IQ4_XS:  if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ4_XS); break;
                    case q4::T_IQ1_S:   if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ1_S); break;
                    case q4::T_IQ2_XXS: if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ2_XXS); break;
                    case q4::T_IQ2_S:   if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ2_S); break;
                    case q4::T_IQ3_XXS: if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ3_XXS); break;
                    case q4::T_IQ3_S:   if (k256) kf = Q4HY4_IQ_FAST_PICK(IQ3_S); break;
                    default: break;
                }
#undef Q4HY4_IQ_FAST_PICK
                if (kf != nullptr) {
                    const unsigned gx = (unsigned) ((a.w_g.n_out + 31) / 32);
                    Q4_LAUNCH(kf, dim3(gx, (unsigned) a.top_k, (unsigned) a.T), dim3(NT), 0u, s, a);
                    break;
                }
            }
#endif
            void (*k)(const q4a_hy4) = nullptr;
            switch (a.w_g.type) {
#define Q4HY4_GU_CASE(T) case q4::T_##T: k = &q4k_hy4_moe_gu_clamp_entry<NT, q4::T_##T>; break;
                Q4_WTYPES(Q4HY4_GU_CASE)
#undef Q4HY4_GU_CASE
                default:
                    throw q4::error("hy4_ext: moe_gu_clamp unsupported weight type " + std::to_string(a.w_g.type));
            }
            const size_t lds = (a.w_g.n_in <= 2048) ? q4a_lds_step(0u, (size_t) a.w_g.n_in * sizeof(float)) : 0u;
            const unsigned gx = (unsigned) ((a.w_g.n_out + 15) / 16);
            Q4_LAUNCH(k, dim3(gx, (unsigned) a.top_k, (unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_head_mm: {
            q4g_hy4_validate_head_mm(a);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (fast_mode && prompt_fast && a.mode == 1 && a.T > 16 &&
                maya::rdna_h41i::try_hy4_head_mm_wmma_rdna(reinterpret_cast<void *>(s), a, true)) {
                break;
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (fast_mode && prompt_fast && a.mode == 1 && a.T > 16 && a.w_g.type == q4::T_Q8_0 &&
                (a.w_g.n_in & 31) == 0 && q4g_hy4_head_mm_tc_ready()) {
                constexpr size_t hm_tc_lds = (size_t) 2 * 64 * 40 * sizeof(uint16_t);
                const unsigned   gx        = (unsigned) ((a.w_g.n_out + 63) / 64);
                const unsigned   gy        = (unsigned) ((a.T + 63) / 64);
                Q4_LAUNCH((&q4k_hy4_head_mm_q8_0_tc_entry<NT>), dim3(gx, gy, (unsigned) a.H), dim3(NT), hm_tc_lds, s,
                          a);
                break;
            }
#endif
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
            if (fast_mode && a.mode == 1 && a.w_g.type == q4::T_F16 && a.T <= 65535) {
                const unsigned gx = (unsigned) ((a.w_g.n_out + 3) / 4);
                Q4_LAUNCH((&q4k_hy4_head_mm_f16_fast_entry<128>),
                          dim3(gx, (unsigned) a.H, (unsigned) a.T), dim3(128u), 0u, s, a);
                break;
            }
            if (fast_mode && a.mode == 1 && a.w_g.type == q4::T_Q8_0 && (a.w_g.n_in & 31) == 0 && a.w_g.n_in <= 2048) {
                const int nb = a.w_g.n_in >> 5;
                if (a.T >= 2 && a.w_g.n_in <= 512) {
                    const unsigned gz = (unsigned) ((a.T + 7) / 8);
                    if (nb <= 8) {
                        const unsigned gx = (unsigned) ((a.w_g.n_out + 31) / 32);
                        Q4_LAUNCH((&q4k_hy4_head_mm_q8_0_prefill_entry<128, 4, 8>),
                                  dim3(gx, (unsigned) a.H, gz), dim3(128u), 0u, s, a);
                    } else {
                        const unsigned gx = (unsigned) ((a.w_g.n_out + 15) / 16);
                        Q4_LAUNCH((&q4k_hy4_head_mm_q8_0_prefill_entry<128, 8, 8>),
                                  dim3(gx, (unsigned) a.H, gz), dim3(128u), 0u, s, a);
                    }
                    break;
                }
                if (nb <= 8) {
                    const unsigned gx = (unsigned) ((a.w_g.n_out + 31) / 32);
                    Q4_LAUNCH((&q4k_hy4_head_mm_q8_0_fast_entry<128, 4>),
                              dim3(gx, (unsigned) a.H, (unsigned) a.T), dim3(128u), 0u, s, a);
                } else {
                    const unsigned gx = (unsigned) ((a.w_g.n_out + 15) / 16);
                    Q4_LAUNCH((&q4k_hy4_head_mm_q8_0_fast_entry<128, 8>),
                              dim3(gx, (unsigned) a.H, (unsigned) a.T), dim3(128u), 0u, s, a);
                }
                break;
            }
#if defined(Q4_GPU_CUDA)
            const bool kq_t_ok = (a.T >= 1);
#else
            const bool kq_t_ok = (prompt_fast && a.T > 16);
#endif
            if (a.mode == 1 && kq_t_ok && (a.w_g.n_in & 255) == 0 && a.w_g.n_in <= 1024 &&
                (a.w_g.type == q4::T_Q4_K || a.w_g.type == q4::T_Q6_K)) {
                const size_t   lds = (size_t) 4u * (size_t) a.w_g.n_in * sizeof(float);
                const unsigned gx  = (unsigned) ((a.w_g.n_out + 15) / 16);
                const unsigned gz  = (unsigned) ((a.T + 3) / 4);
                if (a.w_g.type == q4::T_Q4_K) {
                    Q4_LAUNCH((&q4k_hy4_head_mm_kquant_prefill_entry<NT, q4::T_Q4_K>),
                              dim3(gx, (unsigned) a.H, gz), dim3(NT), lds, s, a);
                } else {
                    Q4_LAUNCH((&q4k_hy4_head_mm_kquant_prefill_entry<NT, q4::T_Q6_K>),
                              dim3(gx, (unsigned) a.H, gz), dim3(NT), lds, s, a);
                }
                break;
            }
#endif
            void (*k)(const q4a_hy4) = nullptr;
            switch (a.w_g.type) {
#define Q4HY4_HM_CASE(T) case q4::T_##T: k = &q4k_hy4_head_mm_entry<NT, q4::T_##T>; break;
                Q4_WTYPES(Q4HY4_HM_CASE)
#undef Q4HY4_HM_CASE
                default:
                    throw q4::error("hy4_ext: head_mm unsupported weight type " + std::to_string(a.w_g.type));
            }
            const size_t lds = (a.w_g.n_in <= 2048) ? q4a_lds_step(0u, (size_t) a.w_g.n_in * sizeof(float)) : 0u;
            const unsigned gx = (unsigned) ((a.w_g.n_out + 15) / 16);
            Q4_LAUNCH(k, dim3(gx, (unsigned) a.H, (unsigned) a.T), dim3(NT), lds, s, a);
            break;
        }
        case q4_hy4_quant_x_q8: {
            if (a.T <= 0 || a.E <= 0 || (a.E & 31) != 0 || !a.x || !a.out) {
                throw q4::error("hy4_ext: quant_x_q8 invalid args");
            }
            const int nb    = a.E >> 5;
            const int tot_b = a.T * nb;
            const unsigned gx = (unsigned) ((tot_b + (NT >> 5) - 1) / (NT >> 5));
            if (a.mode == 1) {
                Q4_LAUNCH((&q4k_hy4_quant_x_q8_1_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            } else if (a.mode == 2) {
                Q4_LAUNCH((&q4k_hy4_quant_x_q8_p1_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            } else {
                Q4_LAUNCH((&q4k_hy4_quant_x_q8_entry<NT>), dim3(gx), dim3(NT), 0u, s, a);
            }
            break;
        }
        case q4_hy4_pq8_mm: {
            const int n_proj = a.slot > 0 ? a.slot : 1;
            if (a.T <= 0 || a.E <= 0 || (a.E & 31) != 0 || n_proj < 1 || n_proj > 3 || !a.x ||
                !a.w_g.data || a.w_g.n_out <= 0 || !a.out) {
                throw q4::error("hy4_ext: pq8_mm invalid args");
            }
            if (n_proj >= 2 && (!a.w_u.data || a.w_u.n_out <= 0 || !a.out2)) {
                throw q4::error("hy4_ext: pq8_mm invalid proj1 args");
            }
            if (n_proj >= 3 && (!a.x2 || a.H <= 0 || !a.state)) {
                throw q4::error("hy4_ext: pq8_mm invalid proj2 args");
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if ((a.mode & 1) != 0 && prompt_fast && a.T > 16 && q4g_hy4_pq8_imma_ready()) {
                static const bool force_p2 = []() {
                    const char *e = std::getenv("MAYA_HY4_PQ8_IMMA_P2");
                    return e != nullptr && std::strcmp(e, "1") == 0;
                }();
                const bool use_p2 = force_p2 || ((a.mode & 2) != 0) || (a.T < 64);
                constexpr size_t imma_lds_p2 = 2u * ((size_t) (64 * 48 * 3) + (size_t) (64 * 3) * sizeof(float));
                constexpr size_t imma_lds_p1 = 2u * ((size_t) (64 * 48 * 2) + (size_t) (64 * 2) * sizeof(float));
                const unsigned   gy          = (unsigned) ((a.T + 63) / 64);
                for (int p = 0; p < n_proj; ++p) {
                    q4a_hy4 k  = a;
                    k.slot     = 1;
                    if (p == 1) {
                        k.w_g = a.w_u;
                        k.out = a.out2;
                    } else if (p == 2) {
                        k.w_g.data  = reinterpret_cast<const uint8_t *>(a.x2);
                        k.w_g.n_out = a.H;
                        k.out       = a.state;
                    }
                    const unsigned gx = (unsigned) ((k.w_g.n_out + 63) / 64);
                    if (use_p2) {
                        Q4_LAUNCH((&q4k_hy4_pq8_imma_entry<NT>), dim3(gx, gy, 1u), dim3(NT), imma_lds_p2, s, k);
                    } else {
                        Q4_LAUNCH((&q4k_hy4_pq8_imma_p1_entry<NT>), dim3(gx, gy, 1u), dim3(NT), imma_lds_p1, s, k);
                    }
                }
                break;
            }
#endif
            const unsigned gx0 = (unsigned) ((a.w_g.n_out + 7) / 8);
            const unsigned gx1 = (n_proj >= 2) ? (unsigned) ((a.w_u.n_out + 7) / 8) : 0u;
            const unsigned gx2 = (n_proj >= 3) ? (unsigned) ((a.H + 7) / 8) : 0u;
            const unsigned gx  = gx0 + gx1 + gx2;
            for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                q4a_hy4 k = a;
                k.pos0    = t0;
                const int32_t rem = a.T - t0;
                if (rem == 1) {
                    Q4_LAUNCH((&q4k_hy4_pq8_gemv_entry<128, 1>), dim3(gx), dim3(128u), 0u, s, k);
                } else if (rem == 2) {
                    Q4_LAUNCH((&q4k_hy4_pq8_gemv_entry<128, 2>), dim3(gx), dim3(128u), 0u, s, k);
                } else if (rem <= 4) {
                    Q4_LAUNCH((&q4k_hy4_pq8_gemv_entry<128, 4>), dim3(gx), dim3(128u), 0u, s, k);
                } else {
                    Q4_LAUNCH((&q4k_hy4_pq8_gemv_entry<128, 8>), dim3(gx), dim3(128u), 0u, s, k);
                }
            }
            break;
        }
        case q4_hy4_nvfp4_mm: {
            const int n_proj = a.slot > 0 ? a.slot : 1;
            if (a.T <= 0 || a.E <= 0 || (a.E & 31) != 0 || n_proj < 1 || n_proj > 3 || !a.x ||
                !a.w_g.data || a.w_g.n_out <= 0 || !a.out) {
                throw q4::error("hy4_ext: nvfp4_mm invalid args");
            }
            if (n_proj >= 2 && (!a.w_u.data || a.w_u.n_out <= 0 || !a.out2)) {
                throw q4::error("hy4_ext: nvfp4_mm invalid proj1 args");
            }
            if (n_proj >= 3 && (!a.x2 || a.H <= 0 || !a.state)) {
                throw q4::error("hy4_ext: nvfp4_mm invalid proj2 args");
            }
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if ((a.mode & 1) != 0 && prompt_fast && a.T > 16 && q4g_hy4_pq8_imma_ready()) {
                static std::atomic<uint64_t> smem_carveout_mask{0ull};
                int cur_dev = 0;
                if (Q4G(GetDevice)(&cur_dev) == Q4G(Success) && cur_dev >= 0 && cur_dev < 64) {
                    const uint64_t bit = 1ull << (unsigned) cur_dev;
                    if ((smem_carveout_mask.load(std::memory_order_relaxed) & bit) == 0ull) {
                        (void) Q4G(FuncSetAttribute)((const void *) &q4k_hy4_nvfp4_imma_entry<NT>,
                                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
                        smem_carveout_mask.fetch_or(bit, std::memory_order_relaxed);
                    }
                }
                constexpr size_t lds_128 = 2u * 4u * ((size_t) (64 * 32 * 2) + (size_t) (64 * 2) * sizeof(float));
                const unsigned   gy      = (unsigned) ((a.T + 63) / 64);
                const unsigned   gx0     = (unsigned) ((a.w_g.n_out + 63) / 64);
                const unsigned   gx1     = (n_proj >= 2) ? (unsigned) ((a.w_u.n_out + 63) / 64) : 0u;
                const unsigned   gx2     = (n_proj >= 3) ? (unsigned) ((a.H + 63) / 64) : 0u;
                Q4_LAUNCH((&q4k_hy4_nvfp4_imma_entry<NT>), dim3(gx0 + gx1 + gx2, gy, 1u), dim3(NT), lds_128, s, a);
                break;
            }
#endif
            const unsigned gx0_8  = (unsigned) ((a.w_g.n_out + 7) / 8);
            const unsigned gx1_8  = (n_proj >= 2) ? (unsigned) ((a.w_u.n_out + 7) / 8) : 0u;
            const unsigned gx2_8  = (n_proj >= 3) ? (unsigned) ((a.H + 7) / 8) : 0u;
            const unsigned gx_8   = gx0_8 + gx1_8 + gx2_8;
            for (int32_t t0 = 0; t0 < a.T; t0 += 8) {
                q4a_hy4 k = a;
                k.pos0    = t0;
                const int32_t rem = a.T - t0;
                if (rem == 1) {
                    Q4_LAUNCH((&q4k_hy4_nvfp4_gemv_entry<64, 1, 8>), dim3(gx_8), dim3(64u), 0u, s, k);
                } else if (rem == 2) {
                    Q4_LAUNCH((&q4k_hy4_nvfp4_gemv_entry<64, 2, 8>), dim3(gx_8), dim3(64u), 0u, s, k);
                } else if (rem <= 4) {
                    Q4_LAUNCH((&q4k_hy4_nvfp4_gemv_entry<64, 4, 8>), dim3(gx_8), dim3(64u), 0u, s, k);
                } else {
                    Q4_LAUNCH((&q4k_hy4_nvfp4_gemv_entry<64, 8, 8>), dim3(gx_8), dim3(64u), 0u, s, k);
                }
            }
            break;
        }
        case q4_hy4_argmax_val: {
            if (a.T <= 0 || a.E <= 0 || !a.x || !a.out || !a.sel_idx) {
                throw q4::error("hy4_ext: argmax_val invalid args");
            }
            Q4_LAUNCH((&q4k_hy4_argmax_val_entry<NT>), dim3((unsigned) a.T), dim3(NT), 0u, s, a);
            break;
        }
        case q4_hy4_dfly_conf: {
            if (a.E <= 0 || !a.x || !a.out || (a.mode != 0 && a.mode != 1)) {
                throw q4::error("hy4_ext: dfly_conf invalid args");
            }
            if (a.mode == 0 && !a.w) {
                throw q4::error("hy4_ext: dfly_conf mode 0 requires w");
            }
            if (a.mode == 1 && !a.x2) {
                throw q4::error("hy4_ext: dfly_conf mode 1 requires x2 (max_val)");
            }
            Q4_LAUNCH((&q4k_hy4_dfly_conf_entry<NT>), dim3(1u), dim3(NT), red_lds, s, a);
            break;
        }
        default:
            throw q4::error("hy4_ext: unknown op " + std::to_string(a.op));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}
