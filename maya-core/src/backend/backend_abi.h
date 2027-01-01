// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#ifndef MAYA_BACKEND_ABI_H
#define MAYA_BACKEND_ABI_H
#include <stddef.h>
#include <stdint.h>
#include "include/maya/core_blocks.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MAYA_BACKEND_ABI_MAJOR 1u

/* The descriptors are borrowed for the duration of a call. Their definitions
   are shared with the launchers in this exact build of the device library. */
#define Q4_DEV_FAMILIES(X) \
    X(mm, q4a_mm) \
    X(quant_q8, q4a_mm) \
    X(norm, q4a_norm) \
    X(rope, q4a_rope) \
    X(elem, q4a_elem) \
    X(steer, q4a_steer) \
    X(hc_up_mix, q4a_hc) \
    X(hc_combine, q4a_hc) \
    X(router, q4a_router) \
    X(moe_count, q4a_moe) \
    X(moe_scan, q4a_moe) \
    X(moe_fill, q4a_moe) \
    X(moe_up, q4a_moe) \
    X(moe_down, q4a_moe) \
    X(attn_prep, q4a_attn_prep) \
    X(qsa_pool, q4a_qsa) \
    X(qsa_score, q4a_qsa) \
    X(qsa_topk, q4a_qsa) \
    X(attn, q4a_attn) \
    X(attn_merge, q4a_attn) \
    X(gdn_conv, q4a_gdn) \
    X(gdn_prep, q4a_gdn) \
    X(gdn_scan, q4a_gdn) \
    X(gdn_wy, q4a_gdn) \
    X(gdn_out, q4a_gdn) \
    X(ple_gate, q4a_ple) \
    X(ple_conv, q4a_ple) \
    X(embed, q4a_head) \
    X(mtp_in, q4a_head) \
    X(draft_pick, q4a_head) \
    X(decode_rows, q4a_mm) \
    X(selftest, q4a_selftest)

#define MAYA_DECLARE(name, type) struct type;
Q4_DEV_FAMILIES(MAYA_DECLARE)
#undef MAYA_DECLARE
struct q4a_fb;
struct q4a_hc_combine;
struct q4a_hc_mix;
struct q4a_win_commit;
struct q4_tc_budget;
struct q4_gpu_caps;
struct q4_launch;
struct q4a_ik2;
struct q4a_nc;
struct q4a_glm53;
struct q4a_ds4;
struct q4a_hy4;
struct q4a_dflash2_conv;
struct q4a_dflash2_selector;
struct q4a_dflash2_attn;
struct q4a_topp;

typedef struct maya_dispatch_v1 {
    uint32_t fast_cls;
    uint8_t fast, any_fast, prompt_fast, verify_window, kernels2, head_argmax, head_hi4, ablate;
} maya_dispatch_v1;

typedef struct maya_device_info_v1 {
    const char *backend, *name, *arch, *pci;
    int32_t index, warp, n_cu, cc;
    uint64_t mem_total, mem_free, max_alloc, lds_max, smem_per_sm, smem_optin, l2_bytes;
    double measured_bw_gbps;
    uint32_t clock_khz;
    uint8_t integrated, mma_f16, mma_bf16, dot_i8, graphs;
    const struct q4_gpu_caps *caps;
} maya_device_info_v1;

/* Synchronous visitor. The strings and capabilities expire on return. */
typedef int (*maya_device_sink_v1)(void *, const maya_device_info_v1 *);
/* NULL on success. Error text is valid until the next call on this thread. */
typedef const char *maya_backend_error;
#ifdef __cplusplus
typedef void (*maya_reclaim_cb_v1)(void *) noexcept;
#else
typedef void (*maya_reclaim_cb_v1)(void *);
#endif
typedef struct maya_backend_ops_v1 {
    uint32_t abi_major, struct_size;
    maya_backend_error (*probe)(void *, maya_device_sink_v1);
    maya_backend_error (*create)(const int32_t *, size_t, uint8_t repeatable, void **);
    void (*destroy)(void *);
    maya_backend_error (*n_devices)(void *, int32_t *);
    maya_backend_error (*info)(void *, int32_t, void *, maya_device_sink_v1);
    maya_backend_error (*alloc)(void *, int32_t, size_t, uint8_t, void **);
    maya_backend_error (*release)(void *, int32_t, void *, uint8_t);
    maya_backend_error (*copy)(void *, const struct q4_launch *, void *, const void *, size_t);
    maya_backend_error (*copy_peer)(void *, int32_t, void *, int32_t, const void *, size_t);
    maya_backend_error (*fill)(void *, const struct q4_launch *, void *, int32_t, size_t);
    maya_backend_error (*event_record)(void *, const struct q4_launch *, int32_t *);
    maya_backend_error (*event_wait)(void *, const struct q4_launch *, int32_t);
    maya_backend_error (*event_done)(void *, int32_t, uint8_t *);
    maya_backend_error (*event_free)(void *, int32_t);
    maya_backend_error (*sync)(void *, const struct q4_launch *);
    maya_backend_error (*graph_begin)(void *, const struct q4_launch *);
    maya_backend_error (*graph_end)(void *, const struct q4_launch *, int32_t *);
    maya_backend_error (*graph_launch)(void *, const struct q4_launch *, int32_t);
    maya_backend_error (*graph_free)(void *, int32_t);
#define MAYA_KERNEL(name, type) maya_backend_error (*name)(void *, const struct q4_launch *, const struct type *);
    Q4_DEV_FAMILIES(MAYA_KERNEL)
    MAYA_KERNEL(fb, q4a_fb)
#undef MAYA_KERNEL

    /* Nullable. A successful try with *used == 0 submitted no work. */
    maya_backend_error (*reserve_fast)(void *, int32_t, uint64_t);
    maya_backend_error (*reserve_fitq)(void *, int32_t, uint64_t);
    maya_backend_error (*reserve_tc)(void *, int32_t, const struct q4_tc_budget *);
    maya_backend_error (*set_bp4_head)(void *, int32_t, const uint8_t *, int32_t, float, void *);
    maya_backend_error (*kernels2_launches)(void *, uint64_t *);
    maya_backend_error (*mm_multi)(void *, const struct q4_launch *, const struct q4a_mm *, int32_t);
    maya_backend_error (*hc_combine_norm)(void *, const struct q4_launch *, const struct q4a_hc_combine *,
                                          const struct q4a_norm *);
    maya_backend_error (*shexp_gu_swiglu)(void *, const struct q4_launch *, const struct q4a_mm *gate, const struct q4a_mm *up, float * y, uint8_t *used);
    maya_backend_error (*shexp_down_swiglu)(void *, const struct q4_launch *, const struct q4a_mm *down, const float * shgu, int32_t ld, uint8_t *used);
    maya_backend_error (*gdn_step_t1)(void *, const struct q4_launch *, const struct q4a_gdn *g, uint8_t *used);
    maya_backend_error (*gdn_conv_prep)(void *, const struct q4_launch *, const struct q4a_gdn *g, uint8_t *used);
    maya_backend_error (*moe_pf_up)(void *, const struct q4_launch *, const struct q4a_moe *a, uint8_t *used);
    maya_backend_error (*moe_pf_up_bf16)(void *, const struct q4_launch *, const struct q4a_moe *a, uint8_t *used);
    maya_backend_error (*moe_pf_down_bf16)(void *, const struct q4_launch *, const struct q4a_moe *a, uint8_t bf16, const struct q4a_fb *combine, uint8_t *used);
    maya_backend_error (*hc_dec_fused_ok)(void *, const struct q4_launch *, uint8_t *used);
    maya_backend_error (*hc_norm_down_inj)(void *, const struct q4_launch *, const struct q4a_norm *n, const struct q4a_mm *down, const struct q4a_mm *inject, float * rstd, uint8_t *used);
    maya_backend_error (*hc_up_mix_recomp)(void *, const struct q4_launch *, const struct q4a_hc_mix *m, const float * res, const float * weights, int32_t groups, const float * rstd, uint8_t *used);
    maya_backend_error (*fitq_moe_down_hc)(void *, const struct q4_launch *, const struct q4a_moe *a, const float * inject, uint8_t *used);
    maya_backend_error (*fitq_moe_down_hc_norm)(void *, const struct q4_launch *, const struct q4a_moe *a, const struct q4a_hc_combine *combine, const struct q4a_norm *n, uint8_t *used);
    maya_backend_error (*fitq_moe_down_split)(void *, const struct q4_launch *, const struct q4a_moe *a, int32_t phase, uint8_t *used);
    maya_backend_error (*window_commit)(void *, const struct q4_launch *, const struct q4a_win_commit *a, uint8_t *used);
    maya_backend_error (*argmax_rows)(void *, const struct q4_launch *, const float * logits, int32_t rows, int32_t vocab, void * scratch, int32_t * out, uint8_t *used);
    maya_backend_error (*top_rows)(void *, const struct q4_launch *, const float * logits, int32_t rows, int32_t vocab, int32_t k, void * scratch, void * out, uint8_t *used);

    /* Setup returns nonzero context-local handles. Only launch is capture-safe. */
    maya_backend_error (*load_kernel_blob)(void *, int32_t, const void *, size_t, uint32_t *);
    maya_backend_error (*get_kernel_fn)(void *, uint32_t, const char *, size_t, uint32_t *);
    maya_backend_error (*launch_custom)(void *, const struct q4_launch *, uint32_t fn,
                                        uint32_t grid, uint32_t block, const void *, size_t, uint32_t lds);

    /* Nullable structural block fast paths. NULL runs the canonical CPU
       reference implementation from core_blocks.h. */
    maya_backend_error (*norm_rope_ext)(void *, const struct q4_launch *, const maya_norm_rope_desc *);
    maya_backend_error (*epilogue_ext)(void *, const struct q4_launch *, const maya_epilogue_desc *);
    maya_backend_error (*kda_ext)(void *, const struct q4_launch *, const maya_kda_desc *);
    maya_backend_error (*mla_ext)(void *, const struct q4_launch *, const maya_mla_desc *);
    maya_backend_error (*msa_ext)(void *, const struct q4_launch *, const maya_msa_desc *);
    maya_backend_error (*swa_ext)(void *, const struct q4_launch *, const maya_swa_desc *);
    maya_backend_error (*hc_stream_ext)(void *, const struct q4_launch *, const maya_hc_stream_desc *);
    maya_backend_error (*kv_step_ext)(void *, const struct q4_launch *, const maya_kv_step_desc *);

    /* Nullable v1.2.35 fast-path and registered-host hooks. */
    maya_backend_error (*mapped_host_base)(void *, void * mapping, void ** out);
    maya_backend_error (*shexp_pf_fused)(void *, const struct q4_launch *, const struct q4a_mm * gate,
                                         const struct q4a_mm * up, const struct q4a_mm * down, uint8_t * used);
    maya_backend_error (*gdn_pf_compact_ok)(void *, const struct q4_launch *, const struct q4a_gdn * g, uint8_t * used);
    maya_backend_error (*gdn_out_rot_mm)(void *, const struct q4_launch *, const struct q4a_gdn * g,
                                         const struct q4a_mm * a, uint8_t * used);
    maya_backend_error (*embed_raw_supported)(void *, uint32_t type, uint8_t * used);
    maya_backend_error (*embed_raw)(void *, const struct q4_launch *, const uint8_t * raw, uint32_t type,
                                    uint64_t row_bytes, int32_t T, int32_t n_embd, int32_t hc, float * res,
                                    uint8_t * used);
    /* Nullable Inkling-2 production GPU operator dispatch. */
    maya_backend_error (*ik2_ext)(void *, const struct q4_launch *, const struct q4a_ik2 *);
    /* Nullable NemoChonk production GPU operator dispatch. */
    maya_backend_error (*nc_ext)(void *, const struct q4_launch *, const struct q4a_nc *);
    /* Nullable GLM-5.3-Flash production GPU operator dispatch. */
    maya_backend_error (*glm53_ext)(void *, const struct q4_launch *, const struct q4a_glm53 *);
    /* Nullable DeepSeek-V4.1-Flash production GPU operator dispatch. */
    maya_backend_error (*ds4_ext)(void *, const struct q4_launch *, const struct q4a_ds4 *);
    /* Nullable Hy4-Flash production GPU operator dispatch. */
    maya_backend_error (*hy4_ext)(void *, const struct q4_launch *, const struct q4a_hy4 *);
    /* Nullable multi-GPU TP 1-hop P2P BF16 AllReduce communicator hooks (TpA2aCommunicator). */
    maya_backend_error (*tp_comm_create)(void *, const int32_t *devs, size_t n_devs, size_t max_floats,
                                         uint8_t mode, uint8_t high_prio, int32_t *comm_id_out,
                                         uint8_t *effective_mode_out, uint8_t *full_p2p_out, uint8_t *used);
    maya_backend_error (*tp_comm_destroy)(void *, int32_t comm_id);
    maya_backend_error (*tp_comm_all_reduce)(void *, int32_t comm_id, const float *const *rank_in,
                                             float *const *rank_out, size_t n_floats,
                                             const float *const *rank_residual, uint8_t sync_after);
    maya_backend_error (*tp_comm_capture)(void *, int32_t comm_id, const float *const *rank_in,
                                          float *const *rank_out, size_t n_floats,
                                          const float *const *rank_residual, int32_t *graph_id_out);
    maya_backend_error (*tp_comm_replay)(void *, int32_t comm_id, int32_t graph_id);
    maya_backend_error (*tp_comm_free_graph)(void *, int32_t comm_id, int32_t graph_id);
    maya_backend_error (*tp_comm_sync)(void *, int32_t comm_id);
    /* Nullable GPU-resident DFlash2 drafter kernels (H37). */
    maya_backend_error (*dflash2_conv)(void *, const struct q4_launch *, const struct q4a_dflash2_conv *,
                                       uint8_t *used);
    maya_backend_error (*dflash2_selector)(void *, const struct q4_launch *, const struct q4a_dflash2_selector *,
                                           uint8_t *used);
    maya_backend_error (*dflash2_attn)(void *, const struct q4_launch *, const struct q4a_dflash2_attn *,
                                       uint8_t *used);
    /* Nullable host_mapped -> GPU device pointer query (HIP/non-UVA alias resolution). */
    maya_backend_error (*device_ptr)(void *, void * host_mapped, void ** out);
    /* Nullable exact GPU nucleus / top-p sampler directly on device logits [n_vocab] (F31). */
    maya_backend_error (*topp_sample)(void *, const struct q4_launch *, const struct q4a_topp *, uint8_t *used);
    /* Nullable per-rank graph-capturable device-side P2P push-barrier BF16 AllReduce (H42c2). */
    maya_backend_error (*tp_comm_supports_rank_sync)(void *, int32_t comm_id, size_t n_floats, uint8_t *supported);
    maya_backend_error (*tp_comm_all_reduce_rank)(void *, int32_t comm_id, const struct q4_launch *, int32_t rank,
                                                  const float *in_ptr, float *out_ptr, size_t n_floats,
                                                  const float *residual_ptr, uint8_t *used);
    maya_backend_error (*tp_comm_all_reduce_rank_hc)(void *, int32_t comm_id, const struct q4_launch *, int32_t rank,
                                                     const float *in_ptr, float *out_ptr, size_t n_floats,
                                                     float *hc_streams, const float *hc_post, const float *hc_norm_w,
                                                     uint32_t hc_E, int32_t hc_count, float hc_eps, uint8_t *used);
    /* Nullable whole-step TP CUDA Graph device-side P2P-push barrier AllReduce hooks (H42e2). */
    maya_backend_error (*tp_comm_graph_barrier_info)(void *, int32_t comm_id, size_t *max_floats_out, uint8_t *supported);
    maya_backend_error (*tp_comm_graph_barrier_begin_step)(void *, int32_t comm_id, uint32_t seq_stride);
    maya_backend_error (*tp_comm_graph_barrier_rank)(void *, int32_t comm_id, int32_t rank, const float *in_ptr,
                                                     float *out_ptr, size_t n_floats, uint32_t seq_off,
                                                     const float *residual_ptr);
    /* Nullable FITQ scratch reallocation/recovery generation counter (0 when unsupported). */
    maya_backend_error (*fitq_scratch_generation)(void *, int32_t dev, uint64_t *gen_out);
    /* Nullable unified capture-visible scratch generation counter (FITQ + fast Q8 + TC). */
    maya_backend_error (*graph_scratch_generation)(void *, int32_t dev, uint64_t *gen_out);
    /* Nullable deferred release adoption transferring reclamation callback ownership to the backend. */
    maya_backend_error (*adopt_deferred_release)(void *, int32_t dev, void *p, uint8_t kind,
                                                 maya_reclaim_cb_v1 on_reclaimed, void *user,
                                                 uint8_t *adopted_out);
    /* Nullable release variant separating actual storage free from queue wait / async diagnostics.
       *freed_out is set to 1 iff p was null, already untracked, or native free succeeded;
       *had_error_out (when non-null) is set to 1 iff any queue wait, free, or async error occurred. */
    maya_backend_error (*release_checked)(void *, int32_t dev, void *p, uint8_t kind,
                                          uint8_t *freed_out, uint8_t *had_error_out);
    /* Nullable TP barrier fault check, communicator metadata/last-call queries, and step accounting flush
       (required across pack ABI so graph_barrier_begin_step closes bar_step_open and detects barrier faults). */
    maya_backend_error (*tp_comm_check_barrier_fault)(void *, int32_t comm_id, uint32_t *seq_out,
                                                      uint32_t *rank_out, uint32_t *peer_out,
                                                      uint32_t *block_out, uint8_t *faulted_out);
    maya_backend_error (*tp_comm_get_meta)(void *, int32_t comm_id, uint64_t *instance_id_out,
                                           uint64_t *direct_graph_gen_out, uint64_t *rs_graph_gen_out,
                                           uint8_t *peer_disabled_out, uint8_t *valid_out);
    maya_backend_error (*tp_comm_get_last_call)(void *, int32_t comm_id, uint8_t *algo_out, uint8_t *wire_fmt_out,
                                                uint64_t *wire_bytes_out, uint64_t *host_wire_bytes_out,
                                                uint64_t *peer_wire_bytes_out, uint64_t *n_floats_out,
                                                uint64_t *generation_out, uint32_t *n_ranks_out,
                                                uint8_t *flags_out, uint8_t *valid_out);
    maya_backend_error (*tp_comm_flush_rank_accounting)(void *, int32_t comm_id, uint8_t from_graph_replay,
                                                        uint32_t replayed_collectives, uint64_t replayed_wire_bytes);
    /* Nullable fast IEEE FP32 wire TP AllReduce (zero BF16 rounding, zero host sync for small decode tensors). */
    maya_backend_error (*tp_comm_all_reduce_fp32)(void *, int32_t comm_id, const float *const *rank_in,
                                                  float *const *rank_out, size_t n_floats,
                                                  const float *const *rank_residual, uint8_t sync_after,
                                                  uint8_t *used);
} maya_backend_ops_v1;

const maya_backend_ops_v1 *maya_gpu_ops_v1(void);
const maya_backend_ops_v1 *maya_sycl_ops_v1(void);

#ifdef __cplusplus
}
#endif
#endif /* MAYA_BACKEND_ABI_H */
