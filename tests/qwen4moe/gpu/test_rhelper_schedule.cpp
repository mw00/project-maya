// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Exercise the actual MoE schedule with real FITQ RAM slots and emulated kernels.
// Include its private runner so no production-only testing entrypoint is needed.
#include "../../../src/qwen4moe/q4_dev_forward.cpp"
#include "q4t_tiny_fitq.h"
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace {
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
// The optional SYCL split contract is emulated; arithmetic still runs in the real
// emulated moe_down kernel. This lets a CPU test detect the early return seam.
struct SplitOps : q4_dev_ops, q4_dev_fb, q4_dev_hcfast_ops {
    std::unique_ptr<q4_dev_ops> in = q4::make_gpu_dev_ops({});
    q4_dev_fb * fb_in = dynamic_cast<q4_dev_fb *>(in.get());
    int split_calls = 0;
    int n_devices() const override { return in->n_devices(); }
    q4_dev_info info(int d) const override { return in->info(d); }
    void * alloc(int d, size_t n, q4_mem k) override { return in->alloc(d,n,k); }
    void release(int d, void * p, q4_mem k) override { in->release(d,p,k); }
    void copy(const q4_launch & l, void * d, const void * s, size_t n) override { in->copy(l,d,s,n); }
    void copy_peer(int d, void * p, int s, const void * q, size_t n) override { in->copy_peer(d,p,s,q,n); }
    void fill(const q4_launch & l, void * p, int b, size_t n) override { in->fill(l,p,b,n); }
    int event_record(const q4_launch & l) override { return in->event_record(l); }
    void event_wait(const q4_launch & l, int e) override { in->event_wait(l,e); }
    bool event_done(int e) override { return in->event_done(e); }
    void event_free(int e) override { in->event_free(e); }
    void sync(const q4_launch & l) override { in->sync(l); }
    void graph_begin(const q4_launch & l) override { in->graph_begin(l); }
    int graph_end(const q4_launch & l) override { return in->graph_end(l); }
    void graph_launch(const q4_launch & l, int g) override { in->graph_launch(l,g); }
    void graph_free(int g) override { in->graph_free(g); }
#define FWD(name, arg) void name(const q4_launch & l, const arg & a) override { in->name(l,a); }
    Q4_DEV_FAMILIES(FWD)
#undef FWD
    void fb(const q4_launch & l, const q4a_fb & a) override { fb_in->fb(l,a); }
    void set_fast(bool b) override { fb_in->set_fast(b); }
    void set_fast_class(uint32_t c) override { fb_in->set_fast_class(c); }
    void reserve_fast(int d, uint64_t n) override { fb_in->reserve_fast(d,n); }
    void reserve_fitq(int d, uint64_t n) override { fb_in->reserve_fitq(d,n); }
    void hc_combine_norm(const q4_launch &, const q4a_hc_combine &, const q4a_norm &) override {}
    bool shexp_gu_swiglu(const q4_launch &, const q4a_mm &, const q4a_mm &, float *) override { return false; }
    bool gdn_step_t1(const q4_launch &, const q4a_gdn &) override { return false; }
    bool fitq_moe_down_split(const q4_launch & l, const q4a_moe & a, int phase) override {
        ++split_calls;
        if (phase == 2) in->moe_down(l,a);
        return true;
    }
};
}
int main() {
#if defined(__linux__)
    try {
        const auto dir = std::filesystem::temp_directory_path() / ("q4-helper-lane-" + std::to_string(::getpid()));
        q4t::tiny_fitq_opts fo;
        fo.n_layers = 2; fo.n_expert = 8; fo.n_used = 2; fo.idx_dim = 32; fo.mtp = false;
        auto m = q4::model::load(q4t::make_tiny_fitq(dir, fo));
        SplitOps ops;
        ops.reserve_fast(0, 1 << 20); ops.reserve_fitq(0, 1 << 20);
        q4_mem_need need; need.fixed = 1 << 20; need.n_ctx = 32; need.t_cap = 2;
        q4_mem_knobs knobs; knobs.experts_vram_pct = 25; knobs.experts_ram_pct = 50;
        q4w_plan plan;
        q4w_options wo; wo.embd = 0;
        const auto split = q4_mem_plan(*m, wo, ops.info(0), 0, 0, need, knobs, plan);
        std::printf("schedule plan: budget %llu RAM budget %llu bytes %llu/%llu/%llu\n",
                    (unsigned long long)split.budget, (unsigned long long)split.ram_experts,
                    (unsigned long long)plan.dev_bytes[0], (unsigned long long)plan.ram_bytes, (unsigned long long)plan.file_bytes);
        q4w_upload(ops, plan);
        {
            q4_expert_tiers tiers(ops, plan, 2, {}, 1);
            require(tiers.n_ram() && tiers.n_file(), "fixture must have RAM and file experts");
            int ram = -1, file = -1;
            for (int e = 0; e < 8; ++e) {
                if (tiers.tier(0,e) == q4w_tier::ram) ram = e;
                if (tiers.tier(0,e) == q4w_tier::file) file = e;
            }
            const auto & hp = m->hp();
            const int E = hp.n_embd, k = hp.n_expert_used[0];
            q4_fwd f;
            f.ops = &ops; f.fb = &ops; f.m = m.get(); f.plan = &plan; f.tiers = &tiers;
            f.T_cap = 2; f.n_ctx = 32; f.fast = q4fast_experts; f.prefill = 0; f.host_sel = true;
            std::vector<std::vector<float>> buffers;
            for (auto n : q4_dev_forward_bufs(*m, 2, 32, false)) buffers.emplace_back(std::max<uint64_t>(1,n),0);
            for (auto & b : buffers) f.buf.push_back(b.data());
            std::vector<int32_t> ids(q4_dev_forward_ints(*m, 2, 32)); f.dev_i32 = ids.data();
            std::vector<float> weights(2*k); f.dev_f32 = weights.data();
            q4_fwd_lane lane; lane.on = true; lane.t_max = 2; f.lane = &lane;
            q4::Q4RhRegion rh;
            std::string err;
            require(rh.open_lead("q4-schedule-" + std::to_string(::getpid()), hp.n_layer, hp.n_expert, E, k, 2, 0, 0, err), err.c_str());
            for (size_t i = 0; i < size_t(hp.n_layer)*hp.n_expert; ++i)
                rh.lead_vram_mask[i] = tiers.tier(i/hp.n_expert,i%hp.n_expert) != q4w_tier::file;
            f.rh = &rh;
            q4_step step{};
            std::vector<float> router_weights(E*hp.n_expert, 0);
            q4w_layer L = plan.dev.layers[0];
            L.down_sh = {}; // isolate routed arithmetic
            L.gate_inp = {}; L.gate_inp.type = q4::T_F32;
            L.gate_inp.data = reinterpret_cast<const uint8_t *>(router_weights.data());
            L.gate_inp.n_in = E; L.gate_inp.n_out = hp.n_expert;
            L.gate_inp.row_bytes = E*sizeof(float);
            std::fill_n(f.buf[B_CUR], 2*E, 0.125f);
            for (bool pin : {false,true}) for (bool zc : {false,true}) {
                if (zc && !pin) continue;
                std::vector<float> pin_rows(2*k*E), pin_cur(2*E);
                std::vector<int32_t> pin_sel(2*k);
                lane.rows_pin = pin ? pin_rows.data() : nullptr;
                lane.cur_pin = pin ? pin_cur.data() : nullptr;
                lane.sel_pin = pin ? pin_sel.data() : nullptr;
                lane.wsl2_sycl_fast = zc;
                for (int T : {1,2}) for (bool reverse : {false,true}) {
                    std::fill(router_weights.begin(),router_weights.end(),0);
                    router_weights[(reverse ? file : ram)*E] = 4;
                    router_weights[(reverse ? ram : file)*E] = 2;
                    // Reference: same local RAM computation, remote slots stay null and zero;
                    // no helper/prepare, and fresh lane rows (the feature-off path).
                    f.rh_on = false; f.host_sel = false;
                    lane.rows.assign(2*k*E,0); std::fill(pin_rows.begin(),pin_rows.end(),0);
                    std::fill(buffers[B_DOWN].begin(),buffers[B_DOWN].end(),0);
                    runner r{f,step,hp,dims_of(*m,2,32),T,false,false,{}};
                    ops.split_calls = 0;
                    r.moe(0,L);
                    require(!zc || ops.split_calls == 2, "feature-off zero-copy split path changed");
                    std::vector<float> expected(f.buf[B_BLK],f.buf[B_BLK]+T*E);
                    for (auto & v : expected) v += 0.25f;
                    f.rh_on = true; f.host_sel = true;
                    lane.rows.assign(2*k*E,73); std::fill(pin_rows.begin(),pin_rows.end(),73);
                    const auto seq = f.rh_seq + 1, slot = (seq-1)%q4::kQ4RhSlots;
                    std::fill_n(rh.slot_out[slot],T*E,0.25f);
                    rh.hdr->done_seq.store(seq,std::memory_order_release);
                    ops.split_calls = 0;
                    r.moe(0,L);
                    require(f.rh_seq == seq, "actual schedule did not publish the helper job");
                    for (int i = 0; i < T*E; ++i)
                        require(std::isfinite(f.buf[B_BLK][i]) && std::fabs(f.buf[B_BLK][i]-expected[i]) < 1e-5f,
                                "remote + RAM lane: stale remote rows or skipped helper merge");
                    require(ops.split_calls == 0, "remote job entered the early-return zero-copy split path");
                }
            }
        }
        q4w_release(ops, plan);
        std::filesystem::remove_all(dir);
        std::puts("actual helper/RAM MoE schedule: PASS (pageable, pinned, zero-copy; T=1,2; swapped slots)");
        return 0;
    } catch (const std::exception & e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
#else
    return 77;
#endif
}