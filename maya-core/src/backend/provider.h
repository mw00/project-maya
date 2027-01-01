// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once
#include "backend_abi.h"
#include "q4_dev.h"
#include <cstdio>
#include <type_traits>

namespace maya::backend {
template<class F>
maya_backend_error protect(F f) noexcept {
    try {
        f();
        return nullptr;
    } catch (const std::exception &e) {
        static thread_local char message[1024];
        std::snprintf(message, sizeof message, "%s", e.what());
        return message;
    } catch (...) {
        return "unexpected device library error";
    }
}

inline void report_device(const q4_dev_info &d, void *user, maya_device_sink_v1 sink) {
    static_assert(std::is_trivially_copyable_v<q4_gpu_caps>);
    const maya_device_info_v1 info{d.backend.c_str(), d.name.c_str(), d.arch.c_str(), d.pci.c_str(),
        d.index, d.warp, d.n_cu, d.cc, d.mem_total, d.mem_free, d.max_alloc, d.lds_max,
        d.smem_per_sm, d.smem_optin, d.l2_bytes, d.measured_bw_gbps, d.clock_khz,
        d.integrated, d.mma_f16, d.mma_bf16, d.dot_i8, d.graphs, &d.caps};
    if (sink(user, &info)) throw q4::error("host rejected device information");
}

// Inherited default implementations must be advertised as absent. Only publish
// methods overridden by the device implementation.
template<class Device, auto Probe, auto Create>
maya_backend_ops_v1 describe() {
    using launch = const q4_launch *;
    maya_backend_ops_v1 t{};
    t.abi_major = MAYA_BACKEND_ABI_MAJOR;
    t.struct_size = sizeof t;
    t.probe = [](void *user, maya_device_sink_v1 sink) {
        return protect([&] {
            for (const auto &d : Probe()) report_device(d, user, sink);
        });
    };
    t.create = [](const int32_t *ids, size_t n, uint8_t repeatable, void **out) {
        *out = nullptr;
        return protect([&] {
            std::vector<int> devices;
            if (n) devices.assign(ids, ids + n);
            *out = Create(devices, repeatable != 0);
        });
    };
    t.destroy = [](void *ctx) { delete static_cast<Device *>(ctx); };

#define MAYA_BIND(name, params, expr) \
    t.name = [](void *ctx, MAYA_ARGS params) { \
        return protect([&] { auto &device = *static_cast<Device *>(ctx); expr; }); \
    }
#define MAYA_ARGS(...) __VA_ARGS__
#define MAYA_OPTION(name, params, expr) \
    if constexpr (!std::is_same_v<decltype(&Device::name), decltype(&q4_dev_ops::name)>) { \
        MAYA_BIND(name, params, expr); \
    }
    MAYA_BIND(n_devices, (int32_t *out), *out = device.n_devices());
    MAYA_BIND(info, (int32_t d, void *user, maya_device_sink_v1 sink), report_device(device.info(d), user, sink));
    MAYA_BIND(alloc, (int32_t d, size_t n, uint8_t k, void **out), *out = device.alloc(d, n, static_cast<q4_mem>(k)));
    MAYA_BIND(release, (int32_t d, void *p, uint8_t k), device.release(d, p, static_cast<q4_mem>(k)));
    MAYA_BIND(copy, (launch l, void *dst, const void *src, size_t n), device.copy(*l, dst, src, n));
    MAYA_BIND(copy_peer, (int32_t d, void *dst, int32_t s, const void *src, size_t n), device.copy_peer(d, dst, s, src, n));
    MAYA_BIND(fill, (launch l, void *p, int32_t b, size_t n), device.fill(*l, p, b, n));
    MAYA_BIND(event_record, (launch l, int32_t *out), *out = device.event_record(*l));
    MAYA_BIND(event_wait, (launch l, int32_t ev), device.event_wait(*l, ev));
    MAYA_BIND(event_done, (int32_t ev, uint8_t *out), *out = device.event_done(ev));
    MAYA_BIND(event_free, (int32_t ev), device.event_free(ev));
    MAYA_BIND(sync, (launch l), device.sync(*l));
    MAYA_BIND(graph_begin, (launch l), device.graph_begin(*l));
    MAYA_BIND(graph_end, (launch l, int32_t *out), *out = device.graph_end(*l));
    MAYA_BIND(graph_launch, (launch l, int32_t g), device.graph_launch(*l, g));
    MAYA_BIND(graph_free, (int32_t g), device.graph_free(g));
    MAYA_BIND(load_kernel_blob, (int32_t d, const void *image, size_t n, uint32_t *out),
              *out = device.load_kernel_blob(d, image, n));
    MAYA_BIND(get_kernel_fn, (uint32_t m, const char *name, size_t n, uint32_t *out),
              *out = device.get_kernel_fn(m, name, n));
    MAYA_BIND(launch_custom, (launch l, uint32_t fn, uint32_t grid, uint32_t block,
                              const void *args, size_t n, uint32_t lds),
              device.launch_custom(*l, fn, grid, block, args, n, lds));
#define MAYA_FAMILY(name, type) \
    static_assert(std::is_trivially_copyable_v<type> && std::is_standard_layout_v<type>); \
    MAYA_BIND(name, (launch l, const type *a), device.name(*l, *a));
    Q4_DEV_FAMILIES(MAYA_FAMILY)
    MAYA_FAMILY(fb, q4a_fb)
#undef MAYA_FAMILY
    MAYA_OPTION(reserve_fast, (int32_t d, uint64_t n), device.reserve_fast(d, n));
    MAYA_OPTION(reserve_fitq, (int32_t d, uint64_t n), device.reserve_fitq(d, n));
    MAYA_OPTION(reserve_tc, (int32_t d, const q4_tc_budget *b), device.reserve_tc(d, *b));
    MAYA_OPTION(set_bp4_head, (int32_t d, const uint8_t *p, int32_t n, float s, void *ctrl),
                device.set_bp4_head(d, p, n, s, ctrl));
    MAYA_OPTION(kernels2_launches, (uint64_t *out), *out = device.kernels2_launches());
    MAYA_OPTION(mm_multi, (launch l, const q4a_mm *a, int32_t n), device.mm_multi(*l, a, n));
    MAYA_OPTION(hc_combine_norm, (launch l, const q4a_hc_combine *c, const q4a_norm *n),
                device.hc_combine_norm(*l, *c, *n));
    MAYA_OPTION(shexp_gu_swiglu, (launch l, const q4a_mm *gate, const q4a_mm *up, float * y, uint8_t *used),
                *used = device.shexp_gu_swiglu(*l, *gate, *up, y));
    MAYA_OPTION(shexp_down_swiglu, (launch l, const q4a_mm *down, const float * shgu, int32_t ld, uint8_t *used),
                *used = device.shexp_down_swiglu(*l, *down, shgu, ld));
    MAYA_OPTION(gdn_step_t1, (launch l, const q4a_gdn *g, uint8_t *used),
                *used = device.gdn_step_t1(*l, *g));
    MAYA_OPTION(gdn_conv_prep, (launch l, const q4a_gdn *g, uint8_t *used),
                *used = device.gdn_conv_prep(*l, *g));
    MAYA_OPTION(moe_pf_up, (launch l, const q4a_moe *a, uint8_t *used),
                *used = device.moe_pf_up(*l, *a));
    MAYA_OPTION(moe_pf_up_bf16, (launch l, const q4a_moe *a, uint8_t *used),
                *used = device.moe_pf_up_bf16(*l, *a));
    MAYA_OPTION(moe_pf_down_bf16, (launch l, const q4a_moe *a, uint8_t bf16, const q4a_fb *combine, uint8_t *used),
                *used = device.moe_pf_down_bf16(*l, *a, bf16, *combine));
    MAYA_OPTION(hc_dec_fused_ok, (launch l, uint8_t *used),
                *used = device.hc_dec_fused_ok(*l));
    MAYA_OPTION(hc_norm_down_inj, (launch l, const q4a_norm *n, const q4a_mm *down, const q4a_mm *inject, float * rstd, uint8_t *used),
                *used = device.hc_norm_down_inj(*l, *n, *down, *inject, rstd));
    MAYA_OPTION(hc_up_mix_recomp, (launch l, const q4a_hc_mix *m, const float * res, const float * weights, int32_t groups, const float * rstd, uint8_t *used),
                *used = device.hc_up_mix_recomp(*l, *m, res, weights, groups, rstd));
    MAYA_OPTION(fitq_moe_down_hc, (launch l, const q4a_moe *a, const float * inject, uint8_t *used),
                *used = device.fitq_moe_down_hc(*l, *a, inject));
    MAYA_OPTION(fitq_moe_down_hc_norm, (launch l, const q4a_moe *a, const q4a_hc_combine *combine, const q4a_norm *n, uint8_t *used),
                *used = device.fitq_moe_down_hc_norm(*l, *a, *combine, *n));
    MAYA_OPTION(fitq_moe_down_split, (launch l, const q4a_moe *a, int32_t phase, uint8_t *used),
                *used = device.fitq_moe_down_split(*l, *a, phase));
    MAYA_OPTION(window_commit, (launch l, const q4a_win_commit *a, uint8_t *used),
                *used = device.window_commit(*l, *a));
    MAYA_OPTION(argmax_rows, (launch l, const float * logits, int32_t rows, int32_t vocab, void * scratch, int32_t * out, uint8_t *used),
                *used = device.argmax_rows(*l, logits, rows, vocab, scratch, out));
    MAYA_OPTION(top_rows, (launch l, const float * logits, int32_t rows, int32_t vocab, int32_t k, void * scratch, void * out, uint8_t *used),
                *used = device.top_rows(*l, logits, rows, vocab, k, scratch, out));
    MAYA_OPTION(norm_rope_ext, (launch l, const maya_norm_rope_desc *a), device.norm_rope_ext(*l, *a));
    MAYA_OPTION(epilogue_ext, (launch l, const maya_epilogue_desc *a), device.epilogue_ext(*l, *a));
    MAYA_OPTION(kda_ext, (launch l, const maya_kda_desc *a), device.kda_ext(*l, *a));
    MAYA_OPTION(mla_ext, (launch l, const maya_mla_desc *a), device.mla_ext(*l, *a));
    MAYA_OPTION(msa_ext, (launch l, const maya_msa_desc *a), device.msa_ext(*l, *a));
    MAYA_OPTION(swa_ext, (launch l, const maya_swa_desc *a), device.swa_ext(*l, *a));
    MAYA_OPTION(hc_stream_ext, (launch l, const maya_hc_stream_desc *a), device.hc_stream_ext(*l, *a));
    MAYA_OPTION(kv_step_ext, (launch l, const maya_kv_step_desc *a), device.kv_step_ext(*l, *a));
    MAYA_OPTION(mapped_host_base, (void *mapping, void **out), *out = device.mapped_host_base(mapping));
    MAYA_OPTION(shexp_pf_fused, (launch l, const q4a_mm *gate, const q4a_mm *up, const q4a_mm *down, uint8_t *used),
                *used = device.shexp_pf_fused(*l, *gate, *up, *down));
    MAYA_OPTION(gdn_pf_compact_ok, (launch l, const q4a_gdn *g, uint8_t *used),
                *used = device.gdn_pf_compact_ok(*l, *g));
    MAYA_OPTION(gdn_out_rot_mm, (launch l, const q4a_gdn *g, const q4a_mm *a, uint8_t *used),
                *used = device.gdn_out_rot_mm(*l, *g, *a));
    MAYA_OPTION(embed_raw_supported, (uint32_t type, uint8_t *used), *used = device.embed_raw_supported(type));
    MAYA_OPTION(embed_raw, (launch l, const uint8_t *raw, uint32_t type, uint64_t row_bytes, int32_t T,
                            int32_t n_embd, int32_t hc, float *res, uint8_t *used),
                *used = device.embed_raw(*l, raw, type, row_bytes, T, n_embd, hc, res));
    MAYA_OPTION(ik2_ext, (launch l, const q4a_ik2 *a), device.ik2_ext(*l, *a));
    MAYA_OPTION(nc_ext, (launch l, const q4a_nc *a), device.nc_ext(*l, *a));
    MAYA_OPTION(glm53_ext, (launch l, const q4a_glm53 *a), device.glm53_ext(*l, *a));
    MAYA_OPTION(ds4_ext, (launch l, const q4a_ds4 *a), device.ds4_ext(*l, *a));
    MAYA_OPTION(hy4_ext, (launch l, const q4a_hy4 *a), device.hy4_ext(*l, *a));
    MAYA_OPTION(tp_comm_create,
                (const int32_t *devs, size_t n_devs, size_t max_floats, uint8_t mode, uint8_t high_prio,
                 int32_t *comm_id_out, uint8_t *effective_mode_out, uint8_t *full_p2p_out, uint8_t *used),
                bool fp = false;
                *used = device.tp_comm_create(devs, n_devs, max_floats, mode, high_prio != 0, comm_id_out,
                                              effective_mode_out, &fp);
                if (full_p2p_out) *full_p2p_out = fp ? 1u : 0u);
    MAYA_OPTION(tp_comm_destroy, (int32_t comm_id), device.tp_comm_destroy(comm_id));
    MAYA_OPTION(tp_comm_all_reduce,
                (int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                 const float *const *rank_residual, uint8_t sync_after),
                device.tp_comm_all_reduce(comm_id, rank_in, rank_out, n_floats, rank_residual, sync_after != 0));
    MAYA_OPTION(tp_comm_capture,
                (int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                 const float *const *rank_residual, int32_t *graph_id_out),
                *graph_id_out = device.tp_comm_capture(comm_id, rank_in, rank_out, n_floats, rank_residual));
    MAYA_OPTION(tp_comm_replay, (int32_t comm_id, int32_t graph_id), device.tp_comm_replay(comm_id, graph_id));
    MAYA_OPTION(tp_comm_free_graph, (int32_t comm_id, int32_t graph_id), device.tp_comm_free_graph(comm_id, graph_id));
    MAYA_OPTION(tp_comm_sync, (int32_t comm_id), device.tp_comm_sync(comm_id));
    MAYA_OPTION(dflash2_conv, (launch l, const q4a_dflash2_conv *a, uint8_t *used),
                *used = device.dflash2_conv(*l, *a));
    MAYA_OPTION(dflash2_selector, (launch l, const q4a_dflash2_selector *a, uint8_t *used),
                *used = device.dflash2_selector(*l, *a));
    MAYA_OPTION(dflash2_attn, (launch l, const q4a_dflash2_attn *a, uint8_t *used),
                *used = device.dflash2_attn(*l, *a));
    MAYA_OPTION(device_ptr, (void *host_mapped, void **out), *out = device.device_ptr(host_mapped));
    MAYA_OPTION(topp_sample, (launch l, const q4a_topp *a, uint8_t *used), *used = device.topp_sample(*l, *a));
    MAYA_OPTION(tp_comm_supports_rank_sync, (int32_t comm_id, size_t n_floats, uint8_t *supported),
                *supported = device.tp_comm_supports_rank_sync(comm_id, n_floats) ? 1u : 0u);
    MAYA_OPTION(tp_comm_all_reduce_rank,
                (int32_t comm_id, launch l, int32_t rank, const float *in_ptr, float *out_ptr, size_t n_floats,
                 const float *residual_ptr, uint8_t *used),
                *used = device.tp_comm_all_reduce_rank(comm_id, *l, rank, in_ptr, out_ptr, n_floats, residual_ptr)
                            ? 1u
                            : 0u);
    MAYA_OPTION(tp_comm_all_reduce_rank_hc,
                (int32_t comm_id, launch l, int32_t rank, const float *in_ptr, float *out_ptr, size_t n_floats,
                 float *hc_streams, const float *hc_post, const float *hc_norm_w, uint32_t hc_E, int32_t hc_count,
                 float hc_eps, uint8_t *used),
                *used = device.tp_comm_all_reduce_rank_hc(comm_id, *l, rank, in_ptr, out_ptr, n_floats, hc_streams,
                                                          hc_post, hc_norm_w, hc_E, hc_count, hc_eps)
                            ? 1u
                            : 0u);
    MAYA_OPTION(tp_comm_graph_barrier_info, (int32_t comm_id, size_t *max_floats_out, uint8_t *supported),
                *supported = device.tp_comm_graph_barrier_info(comm_id, max_floats_out) ? 1u : 0u);
    MAYA_OPTION(tp_comm_graph_barrier_begin_step, (int32_t comm_id, uint32_t seq_stride),
                device.tp_comm_graph_barrier_begin_step(comm_id, seq_stride));
    MAYA_OPTION(tp_comm_graph_barrier_rank,
                (int32_t comm_id, int32_t rank, const float *in_ptr, float *out_ptr, size_t n_floats,
                 uint32_t seq_off, const float *residual_ptr),
                device.tp_comm_graph_barrier_rank(comm_id, rank, in_ptr, out_ptr, n_floats, seq_off, residual_ptr));
    MAYA_OPTION(fitq_scratch_generation, (int32_t d, uint64_t *out), *out = device.fitq_scratch_generation(d));
    MAYA_OPTION(graph_scratch_generation, (int32_t d, uint64_t *out), *out = device.graph_scratch_generation(d));
    MAYA_OPTION(adopt_deferred_release,
                (int32_t d, void *p, uint8_t k, maya_reclaim_cb_v1 on_reclaimed, void *user,
                 uint8_t *adopted_out),
                *adopted_out = device.adopt_deferred_release(d, p, static_cast<q4_mem>(k), on_reclaimed, user)
                                   ? 1u
                                   : 0u);
    MAYA_OPTION(release_checked,
                (int32_t d, void *p, uint8_t k, uint8_t *freed_out, uint8_t *had_error_out),
                std::string err;
                const q4_release_outcome r = device.release_checked(d, p, static_cast<q4_mem>(k), &err);
                if (freed_out != nullptr) *freed_out = (r.freed ? 1u : 0u) | (r.callback_invoked ? 2u : 0u);
                if (had_error_out != nullptr) *had_error_out = r.had_error ? 1u : 0u;
                if (r.had_error) throw q4::error(!err.empty() ? err : "release_checked wait/free error"));
    MAYA_OPTION(tp_comm_check_barrier_fault,
                (int32_t comm_id, uint32_t *seq_out, uint32_t *rank_out, uint32_t *peer_out,
                 uint32_t *block_out, uint8_t *faulted_out),
                const bool f = device.tp_comm_check_barrier_fault(comm_id, seq_out, rank_out, peer_out, block_out);
                if (faulted_out != nullptr) *faulted_out = f ? 1u : 0u);
    MAYA_OPTION(tp_comm_get_meta,
                (int32_t comm_id, uint64_t *instance_id_out, uint64_t *direct_graph_gen_out,
                 uint64_t *rs_graph_gen_out, uint8_t *peer_disabled_out, uint8_t *valid_out),
                q4_dev_ops::q4_tp_comm_meta m{};
                const bool ok = device.tp_comm_get_meta(comm_id, &m);
                if (instance_id_out != nullptr) *instance_id_out = m.instance_id;
                if (direct_graph_gen_out != nullptr) *direct_graph_gen_out = m.direct_graph_gen;
                if (rs_graph_gen_out != nullptr) *rs_graph_gen_out = m.rs_graph_gen;
                if (peer_disabled_out != nullptr) *peer_disabled_out = m.peer_disabled ? 1u : 0u;
                if (valid_out != nullptr) *valid_out = (ok && m.valid) ? 1u : 0u);
    MAYA_OPTION(tp_comm_get_last_call,
                (int32_t comm_id, uint8_t *algo_out, uint8_t *wire_fmt_out, uint64_t *wire_bytes_out,
                 uint64_t *host_wire_bytes_out, uint64_t *peer_wire_bytes_out, uint64_t *n_floats_out,
                 uint64_t *generation_out, uint32_t *n_ranks_out, uint8_t *flags_out, uint8_t *valid_out),
                q4_dev_ops::q4_tp_comm_last_call lc{};
                const bool ok = device.tp_comm_get_last_call(comm_id, &lc);
                if (algo_out != nullptr) *algo_out = lc.algo;
                if (wire_fmt_out != nullptr) *wire_fmt_out = lc.wire_fmt;
                if (wire_bytes_out != nullptr) *wire_bytes_out = lc.wire_bytes;
                if (host_wire_bytes_out != nullptr) *host_wire_bytes_out = lc.host_wire_bytes;
                if (peer_wire_bytes_out != nullptr) *peer_wire_bytes_out = lc.peer_wire_bytes;
                if (n_floats_out != nullptr) *n_floats_out = lc.n_floats;
                if (generation_out != nullptr) *generation_out = lc.generation;
                if (n_ranks_out != nullptr) *n_ranks_out = lc.n_ranks;
                if (flags_out != nullptr) {
                    *flags_out = (lc.used_host_path ? 1u : 0u) | (lc.has_residual ? 2u : 0u);
                }
                if (valid_out != nullptr) *valid_out = (ok && lc.valid) ? 1u : 0u);
    MAYA_OPTION(tp_comm_flush_rank_accounting,
                (int32_t comm_id, uint8_t from_graph_replay, uint32_t replayed_collectives,
                 uint64_t replayed_wire_bytes),
                device.tp_comm_flush_rank_accounting(comm_id, from_graph_replay != 0u, replayed_collectives,
                                                     replayed_wire_bytes));
    MAYA_OPTION(tp_comm_all_reduce_fp32,
                (int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                 const float *const *rank_residual, uint8_t sync_after, uint8_t *used),
                const bool ok = device.tp_comm_all_reduce_fp32(comm_id, rank_in, rank_out, n_floats, rank_residual,
                                                               sync_after != 0u);
                if (used != nullptr) *used = ok ? 1u : 0u);
#undef MAYA_OPTION
#undef MAYA_ARGS
#undef MAYA_BIND
    return t;
}
} // namespace maya::backend
