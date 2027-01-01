// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#include "client.h"
#include "gpu/q4a_mm.h"
#include "gpu/q4a_hc.h"
#include "gpu/q4a_norm.h"

#include <array>
#include <map>
#include <mutex>
#include <vector>

namespace {
constexpr size_t kMaxQ4DevOpsDestroyHooks = 16u;
std::mutex g_q4_dev_ops_destroy_hooks_mtx;
std::atomic<q4_dev_ops::destroy_hook_fn> g_q4_dev_ops_destroy_hooks[kMaxQ4DevOpsDestroyHooks]{};
} // namespace

void q4_dev_ops::register_destroy_hook(destroy_hook_fn fn) noexcept {
    if (!fn) return;
    std::lock_guard<std::mutex> lk(g_q4_dev_ops_destroy_hooks_mtx);
    for (size_t i = 0; i < kMaxQ4DevOpsDestroyHooks; ++i) {
        const auto cur = g_q4_dev_ops_destroy_hooks[i].load(std::memory_order_relaxed);
        if (cur == fn) return;
        if (cur == nullptr) {
            g_q4_dev_ops_destroy_hooks[i].store(fn, std::memory_order_release);
            return;
        }
    }
}

q4_dev_ops::~q4_dev_ops() {
    if (!has_destroy_hook_.load(std::memory_order_acquire)) return;
    for (size_t i = 0; i < kMaxQ4DevOpsDestroyHooks; ++i) {
        const auto fn = g_q4_dev_ops_destroy_hooks[i].load(std::memory_order_acquire);
        if (fn) fn(this);
    }
}

void q4_dev_ops::mm_multi(const q4_launch &l, const q4a_mm *a, int n) {
    for (int i = 0; i < n; ++i) mm(l, a[i]);
}

void q4_dev_ops::hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) {
    q4a_hc h{};
    h.combine = c;
    hc_combine(l, h);
    norm(l, n);
}

namespace q4 {
namespace {
void check(maya_backend_error error_text) {
    if (error_text) throw error(error_text);
}

const maya_backend_ops_v1 &validate(const maya_backend_ops_v1 *t) {
    if (!t || t->abi_major != MAYA_BACKEND_ABI_MAJOR || t->struct_size != sizeof *t)
        throw error("incompatible device operations table");
    if (!t->probe || !t->create || !t->destroy || !t->n_devices || !t->info ||
        !t->alloc || !t->release || !t->copy || !t->copy_peer || !t->fill ||
        !t->event_record || !t->event_wait || !t->event_done || !t->event_free || !t->sync ||
        !t->graph_begin || !t->graph_end || !t->graph_launch || !t->graph_free ||
#define MAYA_MISSING(name, type) !t->name ||
        Q4_DEV_FAMILIES(MAYA_MISSING)
#undef MAYA_MISSING
        !t->load_kernel_blob || !t->get_kernel_fn || !t->launch_custom || !t->fb) throw error("incomplete device operations table");
    return *t;
}

int receive(void *user, const maya_device_info_v1 *d) noexcept {
    if (!d || !d->caps || !d->backend || !d->name || !d->arch) return -1;
    try {
        auto &devices = *static_cast<std::vector<q4_dev_info> *>(user);
        devices.push_back({d->index, d->backend, d->name, d->arch, d->pci ? d->pci : "", d->warp, d->n_cu,
            d->mem_total, d->mem_free, d->max_alloc, d->integrated != 0,
            d->mma_f16 != 0, d->mma_bf16 != 0, d->dot_i8 != 0, d->graphs != 0, d->lds_max,
            d->cc, d->smem_per_sm, d->smem_optin, d->l2_bytes, d->measured_bw_gbps,
            d->clock_khz, *d->caps});
        return 0;
    } catch (...) {
        return -1;
    }
}

class Client final : public q4_dev_ops {
    const maya_backend_ops_v1 &api;
    void *ctx = nullptr;
    struct ClientGraph {
        int      dev         = -1;
        uint64_t fitq_gen    = 0u;
        uint64_t scratch_gen = 0u;
    };
    struct CapState {
        bool     active      = false;
        uint64_t fitq_gen    = 0u;
        uint64_t scratch_gen = 0u;
    };
    struct DeferredRelease {
        int                dev            = 0;
        void *             p              = nullptr;
        q4_mem             kind           = q4_mem::device;
        maya_reclaim_cb_v1 on_reclaimed   = nullptr;
        void *             user           = nullptr;
        bool               handled        = false;
        bool               release_failed = false;
    };
    struct LiveAlloc {
        int    dev  = 0;
        void * p    = nullptr;
        q4_mem kind = q4_mem::device;
    };
    mutable std::mutex                             graphs_mu_;
    std::map<int, ClientGraph>                     client_graphs_;
    std::vector<std::array<CapState, q4_n_queues>> active_caps_;
    std::vector<uint8_t>                           dev_drained_scratch_;
    mutable std::mutex                             deferred_mu_;
    std::vector<DeferredRelease>                   deferred_releases_;
    std::vector<LiveAlloc>                         live_alloc_tbl_;

    bool graphs_scratch_safe() const {
        // When a matched-layout ABI table omits fitq_scratch_generation while FITQ scratch can move via reserve_fitq,
        // or omits graph_scratch_generation while fast/TC scratch can move via reserve_fast/reserve_tc,
        // captured graphs cannot detect relocated scratch and must be disabled.
        const bool fitq_ok = (api.fitq_scratch_generation != nullptr || api.reserve_fitq == nullptr);
        const bool scr_ok  = (api.graph_scratch_generation != nullptr ||
                              (api.reserve_fast == nullptr && api.reserve_tc == nullptr));
        return fitq_ok && scr_ok;
    }
public:
    Client(const maya_backend_ops_v1 &table, const gpu_backend_options &opt) : api(table) {
        check(api.create(opt.devices.data(), opt.devices.size(), opt.repeatable, &ctx));
        if (!ctx) throw error("device library returned no context");
        try {
            int32_t nd = 0;
            check(api.n_devices(ctx, &nd));
            if (nd > 0) {
                active_caps_.resize(static_cast<size_t>(nd));
                dev_drained_scratch_.assign(static_cast<size_t>(nd), 0u);
            }
            if (api.adopt_deferred_release == nullptr) {
                deferred_releases_.reserve(64u);
                live_alloc_tbl_.reserve(64u);
            }
        } catch (...) {
            api.destroy(ctx);
            ctx = nullptr;
            throw;
        }
    }
    ~Client() override {
        (void) retry_retained_releases();
        std::vector<DeferredRelease> pending;
        {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            pending.swap(deferred_releases_);
        }
        if (!pending.empty()) {
            const size_t nd = dev_drained_scratch_.size();
            for (size_t d = 0; d < nd; ++d) {
                uint8_t ok = 1u;
                for (int q = 0; q < q4_n_queues; ++q) {
                    q4_launch l{};
                    l.dev   = static_cast<int>(d);
                    l.queue = q;
                    if (api.sync(ctx, &l) != nullptr) {
                        ok = 0u;
                    }
                }
                dev_drained_scratch_[d] = ok;
            }
            for (auto & dr : pending) {
                if (dr.p == nullptr) {
                    dr.handled = true;
                    continue;
                }
                const bool drained = (dr.dev >= 0 && static_cast<size_t>(dr.dev) < nd &&
                                      dev_drained_scratch_[static_cast<size_t>(dr.dev)] != 0u);
                if (drained) {
                    bool freed      = false;
                    bool cb_invoked = false;
                    if (api.release_checked != nullptr) {
                        uint8_t f = 0u, he = 0u;
                        (void) api.release_checked(ctx, dr.dev, dr.p, static_cast<uint8_t>(dr.kind), &f, &he);
                        freed      = ((f & 1u) != 0u);
                        cb_invoked = ((f & 2u) != 0u);
                    } else {
                        freed = (api.release(ctx, dr.dev, dr.p, static_cast<uint8_t>(dr.kind)) == nullptr);
                    }
                    if (freed) {
                        dr.handled = true;
                        if (dr.on_reclaimed != nullptr && !cb_invoked) {
                            dr.on_reclaimed(dr.user);
                            dr.on_reclaimed = nullptr;
                        }
                    } else {
                        dr.release_failed = true;
                    }
                }
            }
        }
        // P1.9: api.destroy(ctx) returns void and native teardown intentionally skips freeing when
        // undrained/quarantined. NEVER invoke unverified dr.on_reclaimed callbacks after api.destroy(ctx)
        // when pre-destroy drain/release did not prove storage was actually freed.
        api.destroy(ctx);
    }
    const maya_backend_ops_v1 *table() const override { return &api; }
    std::string fast_entries(int) const override {
        std::string names;
#define MAYA_ENTRY_NAME(name) if (api.name) { if (!names.empty()) names += ','; names += #name; }
        MAYA_ENTRY_NAME(reserve_fast)
        MAYA_ENTRY_NAME(reserve_fitq)
        MAYA_ENTRY_NAME(reserve_tc)
        MAYA_ENTRY_NAME(set_bp4_head)
        MAYA_ENTRY_NAME(mm_multi)
        MAYA_ENTRY_NAME(hc_combine_norm)
        MAYA_ENTRY_NAME(shexp_gu_swiglu)
        MAYA_ENTRY_NAME(shexp_down_swiglu)
        MAYA_ENTRY_NAME(gdn_step_t1)
        MAYA_ENTRY_NAME(gdn_conv_prep)
        MAYA_ENTRY_NAME(moe_pf_up)
        MAYA_ENTRY_NAME(moe_pf_up_bf16)
        MAYA_ENTRY_NAME(moe_pf_down_bf16)
        MAYA_ENTRY_NAME(hc_dec_fused_ok)
        MAYA_ENTRY_NAME(hc_norm_down_inj)
        MAYA_ENTRY_NAME(hc_up_mix_recomp)
        MAYA_ENTRY_NAME(fitq_moe_down_hc)
        MAYA_ENTRY_NAME(fitq_moe_down_hc_norm)
        MAYA_ENTRY_NAME(fitq_moe_down_split)
        MAYA_ENTRY_NAME(window_commit)
        MAYA_ENTRY_NAME(argmax_rows)
        MAYA_ENTRY_NAME(top_rows)
        MAYA_ENTRY_NAME(topp_sample)
        MAYA_ENTRY_NAME(norm_rope_ext)
        MAYA_ENTRY_NAME(epilogue_ext)
        MAYA_ENTRY_NAME(kda_ext)
        MAYA_ENTRY_NAME(mla_ext)
        MAYA_ENTRY_NAME(msa_ext)
        MAYA_ENTRY_NAME(swa_ext)
        MAYA_ENTRY_NAME(hc_stream_ext)
        MAYA_ENTRY_NAME(kv_step_ext)
        MAYA_ENTRY_NAME(mapped_host_base)
        MAYA_ENTRY_NAME(shexp_pf_fused)
        MAYA_ENTRY_NAME(gdn_pf_compact_ok)
        MAYA_ENTRY_NAME(gdn_out_rot_mm)
        MAYA_ENTRY_NAME(embed_raw_supported)
        MAYA_ENTRY_NAME(embed_raw)
#undef MAYA_ENTRY_NAME
        return names.empty() ? "none" : names;
    }

    void norm_rope_ext(const q4_launch &l, const maya_norm_rope_desc &a) override {
        if (api.norm_rope_ext) check(api.norm_rope_ext(ctx, &l, &a));
        else q4_dev_ops::norm_rope_ext(l, a);
    }
    void epilogue_ext(const q4_launch &l, const maya_epilogue_desc &a) override {
        if (api.epilogue_ext) check(api.epilogue_ext(ctx, &l, &a));
        else q4_dev_ops::epilogue_ext(l, a);
    }
    void kda_ext(const q4_launch &l, const maya_kda_desc &a) override {
        if (api.kda_ext) check(api.kda_ext(ctx, &l, &a));
        else q4_dev_ops::kda_ext(l, a);
    }
    void mla_ext(const q4_launch &l, const maya_mla_desc &a) override {
        if (api.mla_ext) check(api.mla_ext(ctx, &l, &a));
        else q4_dev_ops::mla_ext(l, a);
    }
    void msa_ext(const q4_launch &l, const maya_msa_desc &a) override {
        if (api.msa_ext) check(api.msa_ext(ctx, &l, &a));
        else q4_dev_ops::msa_ext(l, a);
    }
    void swa_ext(const q4_launch &l, const maya_swa_desc &a) override {
        if (api.swa_ext) check(api.swa_ext(ctx, &l, &a));
        else q4_dev_ops::swa_ext(l, a);
    }
    void hc_stream_ext(const q4_launch &l, const maya_hc_stream_desc &a) override {
        if (api.hc_stream_ext) check(api.hc_stream_ext(ctx, &l, &a));
        else q4_dev_ops::hc_stream_ext(l, a);
    }
    void kv_step_ext(const q4_launch &l, const maya_kv_step_desc &a) override {
        if (api.kv_step_ext) check(api.kv_step_ext(ctx, &l, &a));
        else q4_dev_ops::kv_step_ext(l, a);
    }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override {
        if (api.ik2_ext) check(api.ik2_ext(ctx, &l, &a));
        else q4_dev_ops::ik2_ext(l, a);
    }
    void nc_ext(const q4_launch &l, const q4a_nc &a) override {
        if (api.nc_ext) check(api.nc_ext(ctx, &l, &a));
        else q4_dev_ops::nc_ext(l, a);
    }
    void glm53_ext(const q4_launch &l, const q4a_glm53 &a) override {
        if (api.glm53_ext) check(api.glm53_ext(ctx, &l, &a));
        else q4_dev_ops::glm53_ext(l, a);
    }
    void ds4_ext(const q4_launch &l, const q4a_ds4 &a) override {
        if (api.ds4_ext) check(api.ds4_ext(ctx, &l, &a));
        else q4_dev_ops::ds4_ext(l, a);
    }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override {
        if (api.hy4_ext) check(api.hy4_ext(ctx, &l, &a));
        else q4_dev_ops::hy4_ext(l, a);
    }
    bool tp_comm_create(const int32_t *devs, size_t n_devs, size_t max_floats, uint8_t mode, bool high_prio,
                        int32_t *comm_id_out, uint8_t *effective_mode_out, bool *full_p2p_out) override {
        if (!api.tp_comm_create) return false;
        uint8_t used{};
        uint8_t fp{};
        check(api.tp_comm_create(ctx, devs, n_devs, max_floats, mode, high_prio ? 1u : 0u,
                                 comm_id_out, effective_mode_out, &fp, &used));
        if (full_p2p_out) *full_p2p_out = (fp != 0u);
        return used != 0u;
    }
    void tp_comm_destroy(int32_t comm_id) override {
        if (api.tp_comm_destroy) check(api.tp_comm_destroy(ctx, comm_id));
    }
    void tp_comm_all_reduce(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                            const float *const *rank_residual, bool sync_after) override {
        if (api.tp_comm_all_reduce) {
            check(api.tp_comm_all_reduce(ctx, comm_id, rank_in, rank_out, n_floats, rank_residual,
                                         sync_after ? 1u : 0u));
        } else {
            q4_dev_ops::tp_comm_all_reduce(comm_id, rank_in, rank_out, n_floats, rank_residual, sync_after);
        }
    }
    bool tp_comm_all_reduce_fp32(int32_t comm_id, const float *const *rank_in, float *const *rank_out,
                                 size_t n_floats, const float *const *rank_residual, bool sync_after) override {
        if (!api.tp_comm_all_reduce_fp32) return false;
        uint8_t used{};
        check(api.tp_comm_all_reduce_fp32(ctx, comm_id, rank_in, rank_out, n_floats, rank_residual,
                                          sync_after ? 1u : 0u, &used));
        return used != 0u;
    }
    int32_t tp_comm_capture(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                            const float *const *rank_residual) override {
        if (!api.tp_comm_capture) return -1;
        int32_t gid = -1;
        check(api.tp_comm_capture(ctx, comm_id, rank_in, rank_out, n_floats, rank_residual, &gid));
        return gid;
    }
    void tp_comm_replay(int32_t comm_id, int32_t graph_id) override {
        if (api.tp_comm_replay) check(api.tp_comm_replay(ctx, comm_id, graph_id));
        else q4_dev_ops::tp_comm_replay(comm_id, graph_id);
    }
    void tp_comm_free_graph(int32_t comm_id, int32_t graph_id) override {
        if (api.tp_comm_free_graph) check(api.tp_comm_free_graph(ctx, comm_id, graph_id));
    }
    void tp_comm_sync(int32_t comm_id) override {
        if (api.tp_comm_sync) check(api.tp_comm_sync(ctx, comm_id));
    }
    bool tp_comm_supports_rank_sync(int32_t comm_id, size_t n_floats) const override {
        if (!api.tp_comm_supports_rank_sync) return false;
        uint8_t sup{};
        check(api.tp_comm_supports_rank_sync(ctx, comm_id, n_floats, &sup));
        return sup != 0u;
    }
    bool tp_comm_all_reduce_rank(int32_t comm_id, const q4_launch &l, int32_t rank, const float *in_ptr,
                                 float *out_ptr, size_t n_floats, const float *residual_ptr) override {
        if (!api.tp_comm_all_reduce_rank) return false;
        uint8_t used{};
        check(api.tp_comm_all_reduce_rank(ctx, comm_id, &l, rank, in_ptr, out_ptr, n_floats, residual_ptr, &used));
        return used != 0u;
    }
    bool tp_comm_all_reduce_rank_hc(int32_t comm_id, const q4_launch &l, int32_t rank, const float *in_ptr,
                                    float *out_ptr, size_t n_floats, float *hc_streams, const float *hc_post,
                                    const float *hc_norm_w, uint32_t hc_E, int32_t hc_count, float hc_eps) override {
        if (!api.tp_comm_all_reduce_rank_hc) return false;
        uint8_t used{};
        check(api.tp_comm_all_reduce_rank_hc(ctx, comm_id, &l, rank, in_ptr, out_ptr, n_floats, hc_streams, hc_post,
                                             hc_norm_w, hc_E, hc_count, hc_eps, &used));
        return used != 0u;
    }
    bool tp_comm_graph_barrier_info(int32_t comm_id, size_t *max_floats_out) override {
        if (!api.tp_comm_graph_barrier_info) {
            if (max_floats_out) *max_floats_out = 0u;
            return false;
        }
        uint8_t sup{};
        size_t mf = 0u;
        check(api.tp_comm_graph_barrier_info(ctx, comm_id, &mf, &sup));
        if (max_floats_out) *max_floats_out = mf;
        return sup != 0u;
    }
    void tp_comm_graph_barrier_begin_step(int32_t comm_id, uint32_t seq_stride) override {
        if (api.tp_comm_graph_barrier_begin_step) {
            check(api.tp_comm_graph_barrier_begin_step(ctx, comm_id, seq_stride));
        } else {
            q4_dev_ops::tp_comm_graph_barrier_begin_step(comm_id, seq_stride);
        }
    }
    void tp_comm_graph_barrier_rank(int32_t comm_id, int32_t rank, const float *in_ptr, float *out_ptr,
                                    size_t n_floats, uint32_t seq_off, const float *residual_ptr) override {
        if (api.tp_comm_graph_barrier_rank) {
            check(api.tp_comm_graph_barrier_rank(ctx, comm_id, rank, in_ptr, out_ptr, n_floats, seq_off, residual_ptr));
        } else {
            q4_dev_ops::tp_comm_graph_barrier_rank(comm_id, rank, in_ptr, out_ptr, n_floats, seq_off, residual_ptr);
        }
    }
    bool tp_comm_check_barrier_fault(int32_t comm_id, uint32_t *seq_out, uint32_t *rank_out, uint32_t *peer_out,
                                     uint32_t *block_out) override {
        if (!api.tp_comm_check_barrier_fault) {
            return false;
        }
        uint8_t faulted = 0u;
        check(api.tp_comm_check_barrier_fault(ctx, comm_id, seq_out, rank_out, peer_out, block_out, &faulted));
        return faulted != 0u;
    }
    bool tp_comm_get_meta(int32_t comm_id, q4_tp_comm_meta *out) const override {
        if (out) *out = q4_tp_comm_meta{};
        if (!api.tp_comm_get_meta) return false;
        uint64_t iid = 0u, dgen = 0u, rgen = 0u;
        uint8_t pdis = 0u, valid = 0u;
        check(api.tp_comm_get_meta(ctx, comm_id, &iid, &dgen, &rgen, &pdis, &valid));
        if (out) {
            out->instance_id      = iid;
            out->direct_graph_gen = dgen;
            out->rs_graph_gen     = rgen;
            out->peer_disabled    = (pdis != 0u);
            out->valid            = (valid != 0u);
        }
        return valid != 0u;
    }
    bool tp_comm_get_last_call(int32_t comm_id, q4_tp_comm_last_call *out) const override {
        if (out) *out = q4_tp_comm_last_call{};
        if (!api.tp_comm_get_last_call) return false;
        uint8_t algo = 0u, wf = 0u, flags = 0u, valid = 0u;
        uint64_t wb = 0u, hwb = 0u, pwb = 0u, nf = 0u, gen = 0u;
        uint32_t nr = 0u;
        check(api.tp_comm_get_last_call(ctx, comm_id, &algo, &wf, &wb, &hwb, &pwb, &nf, &gen, &nr, &flags, &valid));
        if (out) {
            out->algo            = algo;
            out->wire_fmt        = wf;
            out->wire_bytes      = wb;
            out->host_wire_bytes = hwb;
            out->peer_wire_bytes = pwb;
            out->n_floats        = nf;
            out->generation      = gen;
            out->n_ranks         = nr;
            out->used_host_path  = (flags & 1u) != 0u;
            out->has_residual    = (flags & 2u) != 0u;
            out->valid           = (valid != 0u);
        }
        return valid != 0u;
    }
    void tp_comm_flush_rank_accounting(int32_t comm_id, bool from_graph_replay, uint32_t replayed_collectives,
                                       uint64_t replayed_wire_bytes) override {
        if (api.tp_comm_flush_rank_accounting) {
            check(api.tp_comm_flush_rank_accounting(ctx, comm_id, from_graph_replay ? 1u : 0u, replayed_collectives,
                                                    replayed_wire_bytes));
        }
    }
    bool dflash2_conv(const q4_launch &l, const q4a_dflash2_conv &a) override {
        uint8_t used{};
        if (api.dflash2_conv) check(api.dflash2_conv(ctx, &l, &a, &used));
        return used != 0;
    }
    bool dflash2_selector(const q4_launch &l, const q4a_dflash2_selector &a) override {
        uint8_t used{};
        if (api.dflash2_selector) check(api.dflash2_selector(ctx, &l, &a, &used));
        return used != 0;
    }
    bool dflash2_attn(const q4_launch &l, const q4a_dflash2_attn &a) override {
        uint8_t used{};
        if (api.dflash2_attn) check(api.dflash2_attn(ctx, &l, &a, &used));
        return used != 0;
    }
    void *mapped_host_base(void *mapping) const override {
        if (!api.mapped_host_base) return mapping;
        void *out = mapping;
        check(api.mapped_host_base(ctx, mapping, &out));
        return out;
    }
    void *device_ptr(void *host_mapped) const override {
        if (!api.device_ptr || !host_mapped) return host_mapped;
        void *out = host_mapped;
        check(api.device_ptr(ctx, host_mapped, &out));
        return out;
    }
    bool shexp_pf_fused(const q4_launch &l, const q4a_mm &gate, const q4a_mm &up, const q4a_mm &down) override {
        uint8_t used{};
        if (api.shexp_pf_fused) check(api.shexp_pf_fused(ctx, &l, &gate, &up, &down, &used));
        return used != 0;
    }
    bool gdn_pf_compact_ok(const q4_launch &l, const q4a_gdn &g) override {
        uint8_t used{};
        if (api.gdn_pf_compact_ok) check(api.gdn_pf_compact_ok(ctx, &l, &g, &used));
        return used != 0;
    }
    bool gdn_out_rot_mm(const q4_launch &l, const q4a_gdn &g, const q4a_mm &a) override {
        uint8_t used{};
        if (api.gdn_out_rot_mm) check(api.gdn_out_rot_mm(ctx, &l, &g, &a, &used));
        return used != 0;
    }
    bool embed_raw_supported(uint32_t type) const override {
        uint8_t used{};
        if (api.embed_raw_supported) check(api.embed_raw_supported(ctx, type, &used));
        return used != 0;
    }
    bool embed_raw(const q4_launch &l, const uint8_t *raw, uint32_t type, uint64_t row_bytes, int32_t T,
                   int32_t n_embd, int32_t hc, float *res) override {
        uint8_t used{};
        if (api.embed_raw) check(api.embed_raw(ctx, &l, raw, type, row_bytes, T, n_embd, hc, res, &used));
        return used != 0;
    }

    uint32_t load_kernel_blob(int d, const void *image, size_t bytes) override {
        uint32_t result{};
        check(api.load_kernel_blob(ctx, d, image, bytes, &result));
        return result;
    }
    uint32_t get_kernel_fn(uint32_t module, const char *name, size_t bytes) override {
        uint32_t result{};
        check(api.get_kernel_fn(ctx, module, name, bytes, &result));
        return result;
    }
    void launch_custom(const q4_launch &l, uint32_t fn, uint32_t grid, uint32_t block,
                       const void *args, size_t n, uint32_t lds) override {
        check(api.launch_custom(ctx, &l, fn, grid, block, args, n, lds));
    }
    int n_devices() const override { int32_t n{}; check(api.n_devices(ctx, &n)); return n; }
    q4_dev_info info(int dev) const override {
        std::vector<q4_dev_info> devices;
        check(api.info(ctx, dev, &devices, receive));
        if (devices.size() != 1) throw error("missing or duplicate device information");
        if (!graphs_scratch_safe()) {
            devices.front().graphs = false;
        }
        return std::move(devices.front());
    }
    void *alloc(int dev, size_t n, q4_mem k) override {
        if (api.adopt_deferred_release == nullptr) {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            const size_t need_live = live_alloc_tbl_.size() + 1u;
            if (live_alloc_tbl_.capacity() < need_live) {
                live_alloc_tbl_.reserve(
                    std::max<size_t>(need_live, std::max<size_t>(live_alloc_tbl_.capacity() * 2u, 64u)));
            }
            const size_t need_def = deferred_releases_.size() + live_alloc_tbl_.size() + 1u;
            if (deferred_releases_.capacity() < need_def) {
                deferred_releases_.reserve(
                    std::max<size_t>(need_def, std::max<size_t>(deferred_releases_.capacity() * 2u, 64u)));
            }
        }
        void *p = nullptr;
        check(api.alloc(ctx, dev, n, static_cast<uint8_t>(k), &p));
        if (p != nullptr && api.adopt_deferred_release == nullptr) {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            live_alloc_tbl_.push_back(LiveAlloc{dev, p, k});
        }
        return p;
    }
    void release(int dev, void *p, q4_mem k) override {
        check(api.release(ctx, dev, p, static_cast<uint8_t>(k)));
        if (p != nullptr && api.adopt_deferred_release == nullptr) {
            maya_reclaim_cb_v1 cb   = nullptr;
            void *             user = nullptr;
            {
                std::lock_guard<std::mutex> lk(deferred_mu_);
                for (size_t i = 0; i < live_alloc_tbl_.size(); ++i) {
                    if (live_alloc_tbl_[i].p == p && live_alloc_tbl_[i].dev == dev && live_alloc_tbl_[i].kind == k) {
                        live_alloc_tbl_[i] = live_alloc_tbl_.back();
                        live_alloc_tbl_.pop_back();
                        break;
                    }
                }
                for (size_t i = 0; i < deferred_releases_.size(); ++i) {
                    if (deferred_releases_[i].p == p && deferred_releases_[i].dev == dev &&
                        deferred_releases_[i].kind == k) {
                        cb   = deferred_releases_[i].on_reclaimed;
                        user = deferred_releases_[i].user;
                        deferred_releases_[i] = deferred_releases_.back();
                        deferred_releases_.pop_back();
                        break;
                    }
                }
            }
            if (cb != nullptr) {
                cb(user);
            }
        }
    }
    q4_release_outcome release_checked(int dev, void *p, q4_mem k,
                                       std::string *err_out = nullptr) noexcept override {
        if (err_out != nullptr) err_out->clear();
        if (p == nullptr) return {true, false, false};
        bool freed      = false;
        bool had_err    = false;
        bool cb_invoked = false;
        if (api.release_checked != nullptr) {
            uint8_t f = 0u, he = 0u;
            const char *msg = api.release_checked(ctx, dev, p, static_cast<uint8_t>(k), &f, &he);
            if (msg != nullptr) {
                he = 1u;
                if (err_out != nullptr) {
                    try { *err_out = msg; } catch (...) {}
                }
            }
            freed      = ((f & 1u) != 0u);
            cb_invoked = ((f & 2u) != 0u);
            had_err    = (he != 0u);
        } else {
            const char *msg = api.release(ctx, dev, p, static_cast<uint8_t>(k));
            if (msg != nullptr) {
                had_err = true;
                if (err_out != nullptr) {
                    try { *err_out = msg; } catch (...) {}
                }
            } else {
                freed = true;
            }
        }
        if (freed && api.adopt_deferred_release == nullptr) {
            maya_reclaim_cb_v1 cb   = nullptr;
            void *             user = nullptr;
            {
                std::lock_guard<std::mutex> lk(deferred_mu_);
                for (size_t i = 0; i < live_alloc_tbl_.size(); ++i) {
                    if (live_alloc_tbl_[i].p == p && live_alloc_tbl_[i].dev == dev && live_alloc_tbl_[i].kind == k) {
                        live_alloc_tbl_[i] = live_alloc_tbl_.back();
                        live_alloc_tbl_.pop_back();
                        break;
                    }
                }
                for (size_t i = 0; i < deferred_releases_.size(); ++i) {
                    if (deferred_releases_[i].p == p && deferred_releases_[i].dev == dev &&
                        deferred_releases_[i].kind == k) {
                        cb   = deferred_releases_[i].on_reclaimed;
                        user = deferred_releases_[i].user;
                        deferred_releases_[i] = deferred_releases_.back();
                        deferred_releases_.pop_back();
                        break;
                    }
                }
            }
            if (cb != nullptr && !cb_invoked) {
                cb(user);
                cb_invoked = true;
            }
        }
        return {freed, had_err, cb_invoked};
    }
    bool adopt_deferred_release(int dev, void *p, q4_mem k,
                                maya_reclaim_cb_v1 on_reclaimed, void *user) noexcept override {
        if (p == nullptr) return false;
        if (api.adopt_deferred_release != nullptr) {
            uint8_t adopted = 0u;
            if (api.adopt_deferred_release(ctx, dev, p, static_cast<uint8_t>(k), on_reclaimed, user, &adopted) != nullptr) {
                return false;
            }
            return adopted != 0u;
        }
        try {
            std::lock_guard<std::mutex> lk(deferred_mu_);
            // P1.9: Deduplicate already-adopted entries and reject wrong dev/kind on the same pointer.
            for (auto & dr : deferred_releases_) {
                if (dr.p == p) {
                    if (dr.dev != dev || dr.kind != k) {
                        return false;
                    }
                    if (on_reclaimed != nullptr && dr.on_reclaimed == nullptr) {
                        dr.on_reclaimed = on_reclaimed;
                        dr.user         = user;
                    }
                    return true;
                }
            }
            // P1.9: Validate ownership against live allocations before adopting.
            bool found_live = false;
            for (size_t i = 0; i < live_alloc_tbl_.size(); ++i) {
                if (live_alloc_tbl_[i].p == p && live_alloc_tbl_[i].dev == dev && live_alloc_tbl_[i].kind == k) {
                    live_alloc_tbl_[i] = live_alloc_tbl_.back();
                    live_alloc_tbl_.pop_back();
                    found_live = true;
                    break;
                }
            }
            if (!found_live) {
                return false;
            }
            deferred_releases_.push_back(DeferredRelease{dev, p, k, on_reclaimed, user, false, false});
            return true;
        } catch (...) {
            return false;
        }
    }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        check(api.copy(ctx, &l, dst, src, n));
    }
    void copy_peer(int d, void *dst, int s, const void *src, size_t n) override {
        check(api.copy_peer(ctx, d, dst, s, src, n));
    }
    void fill(const q4_launch &l, void *dst, int b, size_t n) override { check(api.fill(ctx, &l, dst, b, n)); }
    int event_record(const q4_launch &l) override { int32_t e{}; check(api.event_record(ctx, &l, &e)); return e; }
    void event_wait(const q4_launch &l, int e) override { check(api.event_wait(ctx, &l, e)); }
    bool event_done(int e) override { uint8_t done{}; check(api.event_done(ctx, e, &done)); return done != 0; }
    void event_free(int e) override { check(api.event_free(ctx, e)); }
    void sync(const q4_launch &l) override { check(api.sync(ctx, &l)); }
    void graph_begin(const q4_launch &l) override {
        if (!graphs_scratch_safe()) {
            throw error("graph_begin: disabled because backend lacks scratch generation callbacks while scratch can move");
        }
        if (l.dev < 0 || static_cast<size_t>(l.dev) >= active_caps_.size() ||
            l.queue < 0 || l.queue >= q4_n_queues) {
            throw error("graph_begin: invalid device or queue index");
        }
        const uint64_t fg0 = fitq_scratch_generation(l.dev);
        const uint64_t sg0 = graph_scratch_generation(l.dev);
        check(api.graph_begin(ctx, &l));
        {
            std::lock_guard<std::mutex> lk(graphs_mu_);
            active_caps_[static_cast<size_t>(l.dev)][static_cast<size_t>(l.queue)] = CapState{true, fg0, sg0};
        }
    }
    int graph_end(const q4_launch &l) override {
        if (!graphs_scratch_safe()) {
            throw error("graph_end: disabled because backend lacks scratch generation callbacks while scratch can move");
        }
        if (l.dev < 0 || static_cast<size_t>(l.dev) >= active_caps_.size() ||
            l.queue < 0 || l.queue >= q4_n_queues) {
            throw error("graph_end: invalid device or queue index");
        }
        CapState cap{};
        auto take_cap = [&]() noexcept {
            std::lock_guard<std::mutex> lk(graphs_mu_);
            CapState &slot = active_caps_[static_cast<size_t>(l.dev)][static_cast<size_t>(l.queue)];
            cap            = slot;
            slot           = CapState{};
        };
        int32_t g{};
        try {
            check(api.graph_end(ctx, &l, &g));
        } catch (...) {
            take_cap();
            throw;
        }
        take_cap();
        try {
            const uint64_t fg1 = fitq_scratch_generation(l.dev);
            const uint64_t sg1 = graph_scratch_generation(l.dev);
            if (!cap.active || fg1 != cap.fitq_gen || sg1 != cap.scratch_gen) {
                throw error("graph_end: scratch generation changed during capture");
            }
            {
                std::lock_guard<std::mutex> lk(graphs_mu_);
                client_graphs_[g] = ClientGraph{l.dev, cap.fitq_gen, cap.scratch_gen};
            }
        } catch (...) {
            (void) api.graph_free(ctx, g);
            throw;
        }
        return g;
    }
    void graph_launch(const q4_launch &l, int g) override {
        if (!graphs_scratch_safe()) {
            throw error("graph_launch: disabled because backend lacks scratch generation callbacks while scratch can move");
        }
        ClientGraph cg{};
        {
            std::lock_guard<std::mutex> lk(graphs_mu_);
            const auto it = client_graphs_.find(g);
            if (it == client_graphs_.end()) {
                throw error("graph_launch: unknown or unbound graph handle");
            }
            cg = it->second;
        }
        if (cg.dev != l.dev) {
            throw error("graph_launch: graph captured on a different device");
        }
        if (fitq_scratch_generation(l.dev) != cg.fitq_gen) {
            throw error("graph_launch: captured graph invalidated by FITQ scratch generation change");
        }
        if (graph_scratch_generation(l.dev) != cg.scratch_gen) {
            throw error("graph_launch: captured graph invalidated by scratch storage generation change");
        }
        check(api.graph_launch(ctx, &l, g));
    }
    void graph_free(int g) override {
        {
            std::lock_guard<std::mutex> lk(graphs_mu_);
            client_graphs_.erase(g);
        }
        check(api.graph_free(ctx, g));
    }

#define MAYA_FORWARD(name, type) \
    void name(const q4_launch &l, const type &a) override { check(api.name(ctx, &l, &a)); }
    Q4_DEV_FAMILIES(MAYA_FORWARD)
    MAYA_FORWARD(fb, q4a_fb)
#undef MAYA_FORWARD

    void reserve_fast(int d, uint64_t n) override { if (api.reserve_fast) check(api.reserve_fast(ctx, d, n)); }
    void reserve_fitq(int d, uint64_t n) override { if (api.reserve_fitq) check(api.reserve_fitq(ctx, d, n)); }
    uint64_t fitq_scratch_generation(int d) const override {
        uint64_t gen = 0u;
        if (api.fitq_scratch_generation) check(api.fitq_scratch_generation(ctx, d, &gen));
        return gen;
    }
    uint64_t graph_scratch_generation(int d) const override {
        if (api.graph_scratch_generation) {
            uint64_t gen = 0u;
            check(api.graph_scratch_generation(ctx, d, &gen));
            return gen;
        }
        return fitq_scratch_generation(d);
    }
    void reserve_tc(int d, const q4_tc_budget &b) override { if (api.reserve_tc) check(api.reserve_tc(ctx, d, &b)); }
    void set_bp4_head(int d, const uint8_t *p, int32_t n, float s, void *ctrl) override {
        if (api.set_bp4_head) check(api.set_bp4_head(ctx, d, p, n, s, ctrl));
    }
    uint64_t kernels2_launches() const override {
        uint64_t count{};
        if (api.kernels2_launches) check(api.kernels2_launches(ctx, &count));
        return count;
    }
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override {
        if (api.mm_multi) check(api.mm_multi(ctx, &l, a, n));
        else q4_dev_ops::mm_multi(l, a, n);
    }
    void hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) override {
        if (api.hc_combine_norm) check(api.hc_combine_norm(ctx, &l, &c, &n));
        else q4_dev_ops::hc_combine_norm(l, c, n);
    }
    bool shexp_gu_swiglu(const q4_launch &l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        uint8_t used{};
        if (api.shexp_gu_swiglu) check(api.shexp_gu_swiglu(ctx, &l, &gate, &up, y, &used));
        return used != 0;
    }
    bool shexp_down_swiglu(const q4_launch &l, const q4a_mm & down, const float * shgu, int32_t ld) override {
        uint8_t used{};
        if (api.shexp_down_swiglu) check(api.shexp_down_swiglu(ctx, &l, &down, shgu, ld, &used));
        return used != 0;
    }
    bool gdn_step_t1(const q4_launch &l, const q4a_gdn & g) override {
        uint8_t used{};
        if (api.gdn_step_t1) check(api.gdn_step_t1(ctx, &l, &g, &used));
        return used != 0;
    }
    bool gdn_conv_prep(const q4_launch &l, const q4a_gdn & g) override {
        uint8_t used{};
        if (api.gdn_conv_prep) check(api.gdn_conv_prep(ctx, &l, &g, &used));
        return used != 0;
    }
    bool moe_pf_up(const q4_launch &l, const q4a_moe & a) override {
        uint8_t used{};
        if (api.moe_pf_up) check(api.moe_pf_up(ctx, &l, &a, &used));
        return used != 0;
    }
    bool moe_pf_up_bf16(const q4_launch &l, const q4a_moe & a) override {
        uint8_t used{};
        if (api.moe_pf_up_bf16) check(api.moe_pf_up_bf16(ctx, &l, &a, &used));
        return used != 0;
    }
    bool moe_pf_down_bf16(const q4_launch &l, const q4a_moe & a, bool bf16, const q4a_fb & combine) override {
        uint8_t used{};
        if (api.moe_pf_down_bf16) check(api.moe_pf_down_bf16(ctx, &l, &a, bf16, &combine, &used));
        return used != 0;
    }
    bool hc_dec_fused_ok(const q4_launch &l) override {
        uint8_t used{};
        if (api.hc_dec_fused_ok) check(api.hc_dec_fused_ok(ctx, &l, &used));
        return used != 0;
    }
    bool hc_norm_down_inj(const q4_launch &l, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inject, float * rstd) override {
        uint8_t used{};
        if (api.hc_norm_down_inj) check(api.hc_norm_down_inj(ctx, &l, &n, &down, &inject, rstd, &used));
        return used != 0;
    }
    bool hc_up_mix_recomp(const q4_launch &l, const q4a_hc_mix & m, const float * res, const float * weights, int32_t groups, const float * rstd) override {
        uint8_t used{};
        if (api.hc_up_mix_recomp) check(api.hc_up_mix_recomp(ctx, &l, &m, res, weights, groups, rstd, &used));
        return used != 0;
    }
    bool fitq_moe_down_hc(const q4_launch &l, const q4a_moe & a, const float * inject) override {
        uint8_t used{};
        if (api.fitq_moe_down_hc) check(api.fitq_moe_down_hc(ctx, &l, &a, inject, &used));
        return used != 0;
    }
    bool fitq_moe_down_hc_norm(const q4_launch &l, const q4a_moe & a, const q4a_hc_combine & combine, const q4a_norm & n) override {
        uint8_t used{};
        if (api.fitq_moe_down_hc_norm) check(api.fitq_moe_down_hc_norm(ctx, &l, &a, &combine, &n, &used));
        return used != 0;
    }
    bool fitq_moe_down_split(const q4_launch &l, const q4a_moe & a, int32_t phase) override {
        uint8_t used{};
        if (api.fitq_moe_down_split) check(api.fitq_moe_down_split(ctx, &l, &a, phase, &used));
        return used != 0;
    }
    bool window_commit(const q4_launch &l, const q4a_win_commit & a) override {
        uint8_t used{};
        if (api.window_commit) check(api.window_commit(ctx, &l, &a, &used));
        return used != 0;
    }
    bool argmax_rows(const q4_launch &l, const float * logits, int32_t rows, int32_t vocab, void * scratch, int32_t * out) override {
        uint8_t used{};
        if (api.argmax_rows) check(api.argmax_rows(ctx, &l, logits, rows, vocab, scratch, out, &used));
        return used != 0;
    }
    bool top_rows(const q4_launch &l, const float * logits, int32_t rows, int32_t vocab, int32_t k, void * scratch, void * out) override {
        uint8_t used{};
        if (api.top_rows) check(api.top_rows(ctx, &l, logits, rows, vocab, k, scratch, out, &used));
        return used != 0;
    }
    bool topp_sample(const q4_launch &l, const q4a_topp &a) override {
        uint8_t used{};
        if (api.topp_sample) check(api.topp_sample(ctx, &l, &a, &used));
        return used != 0;
    }
};
} // namespace

void validate_backend(const maya_backend_ops_v1 *table) { (void) validate(table); }

std::unique_ptr<q4_dev_ops> open_backend(const maya_backend_ops_v1 *table, const gpu_backend_options &opt) {
    return std::make_unique<Client>(validate(table), opt);
}

std::vector<q4_dev_info> probe_backend(const maya_backend_ops_v1 *table) {
    std::vector<q4_dev_info> devices;
    check(validate(table).probe(&devices, receive));
    return devices;
}
} // namespace q4
