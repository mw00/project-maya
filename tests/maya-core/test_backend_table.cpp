// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Run a real placement and forward against a host recorder. Device addresses
// are represented by first-use IDs so aliases matter and ASLR does not.
#include "q4_model.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_mm_multi.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "src/backend/client.h"
#include "src/backend/provider.h"
#include "src/backend/blobs.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>
#include <type_traits>

namespace {
bool graphs_available = true;

struct Recorder final : q4_dev_ops {
    int events = 0, graphs = 0;
    uint64_t fast_cap = 0, graph_gen = 0;
    std::map<const void *, size_t> ids;
    std::ostringstream trace;

    template<class T> void value(T x) {
        if constexpr (std::is_pointer_v<T>) {
            trace << ' ' << (x ? ids.emplace(x, ids.size() + 1).first->second : 0);
        } else if constexpr (std::is_same_v<T, float>) {
            uint32_t bits;
            std::memcpy(&bits, &x, sizeof bits);
            trace << ' ' << bits;
        } else {
            trace << ' ' << +x;
        }
    }
    template<class... Args> void fields(Args... args) { (value(args), ...); }

    // Named fields only. Object padding is not part of a descriptor.
    void value(const q4_wdesc &a) {
        fields(a.data, a.experts, a.row_bytes, a.expert_stride, a.type, a.n_in, a.n_out,
               a.scale, a.fitq, a.fitq_rot_in, a.fitq_rot_out, a.fitq_shared_in, a.fitq_code_mask, a.fitq_dom_code,
               a.fitq_repacked);
    }
    void value(const q4a_seq &a) {
        fields(a.step, a.rec, a.T_cap);
    }
    void value(const q4a_state &a) {
        fields(a.base, a.slot_bytes, a.off, a.win);
    }
    void value(const q4a_kv &a) {
        fields(a.pages, a.page_bytes, a.page_cells, a.page_tab, a.max_pages, a.k_off, a.v_off,
               a.kp_off, a.kv_type, a.nkv, a.hd, a.cell_pos, a.n_ctx);
    }
    void value(const q4a_hc_mix &a) {
        fields(a.w_up, a.xn, a.ldx, a.lo, a.ldl, a.mixed, a.ldm,
               a.T, a.hc, a.n_embd);
    }
    void value(const q4a_hc_combine &a) {
        fields(a.res, a.ldr, a.blk, a.ldb, a.inject, a.T, a.hc,
               a.n_embd);
    }
    void value(const q4a_qsa_pool &a) {
        fields(a.seq, a.kv, a.st, a.ka, a.kraw, a.ldk, a.k_norm,
               a.kp, a.idim, a.n_rot, a.eps);
    }
    void value(const q4a_qsa_sel &a) {
        fields(a.seq, a.kv, a.iq, a.ih, a.idim, a.kp, a.top_k,
               a.wgt, a.t0, a.score, a.ld_score, a.pools, a.ld_pools, a.n_sel);
    }
    void value(const q4a_win_commit &a) {
        fields(a.rec, a.argmax_in, a.out_buf, a.slot_dst, a.win_base, a.slot_bytes, a.off_tok,
               a.T, a.kpool, a.kraw_row_bytes, a.n_qsa);
        for (int i = 0; i < 16; ++i) value(a.pool_off[i]);
        for (int i = 0; i < 16; ++i) value(a.kraw_base[i]);
    }
    void value(const q4a_fb &a) {
        fields(a.op, a.seq, a.n, a.hc, a.a, a.b, a.y,
               a.alpha, a.yi, a.n_ctx, a.k0, a.k_il, a.wts, a.lwt);
    }
    void value(const q4a_mm &a) {
        fields(a.w, a.x, a.ldx, a.y, a.ldy, a.T, a.alpha,
               a.epi, a.n_lo, a.y2, a.ldy2, a.col_scale, a.cols, a.tiles,
               a.n_tiles, a.csx);
    }
    void value(const q4a_norm &a) {
        fields(a.x, a.ldx, a.y, a.ldy, a.rows, a.n, a.eps,
               a.w, a.w_groups, a.post, a.z, a.ldz, a.rope, a.rope_ld,
               a.rope_rows_per, a.n_rot);
    }
    void value(const q4a_rope &a) {
        fields(a.x, a.ldx, a.y, a.ldy, a.rows, a.n, a.rope,
               a.rope_ld, a.rope_rows_per, a.n_rot);
    }
    void value(const q4a_elem &a) {
        fields(a.op, a.a, a.lda, a.b, a.ldb, a.y, a.ldy,
               a.rows, a.n, a.alpha);
    }
    void value(const q4a_steer &a) {
        fields(a.y, a.ldy, a.rows, a.n, a.dir, a.scale);
    }
    void value(const q4a_hc &a) {
        fields(a.mix, a.combine);
    }
    void value(const q4a_router &a) {
        fields(a.logits, a.ld, a.sg_logit, a.T, a.ne, a.k0, a.n_groups,
               a.n_group_used, a.sel, a.wts, a.sg, a.counts, a.k_il, a.rot_x,
               a.rot_ldx, a.rot_fitq, a.rot_k);
    }
    void value(const q4a_moe &a) {
        fields(a.gate_up, a.gate, a.up, a.down, a.cur, a.ldx, a.T,
               a.sel, a.lsel, a.k0, a.k_il, a.wts, a.lwt, a.act,
               a.lda, a.lane, a.ldlane, a.sh, a.ldh, a.out, a.ldo,
               a.n_ff, a.n_embd, a.n_expert, a.counts, a.tiles, a.n_tiles, a.bucket,
               a.n_tiles_used, a.zero_counts);
    }
    void value(const q4a_attn_prep &a) {
        fields(a.seq, a.kv, a.qg, a.ldqg, a.k, a.ldk, a.v,
               a.ldv, a.q_norm, a.k_norm, a.q, a.gate, a.nh, a.n_rot,
               a.eps, a.iq, a.ldiq, a.iq_norm, a.iq_out, a.ih, a.idim);
    }
    void value(const q4a_qsa &a) {
        fields(a.pool, a.sel, a.pools_cap, a.max_pools);
    }
    void value(const q4a_attn &a) {
        fields(a.seq, a.kv, a.q, a.gate, a.nh, a.scale, a.kp,
               a.pools, a.ld_pools, a.n_sel, a.t0, a.ns_max, a.fast_slots, a.part,
               a.out, a.pregate);
    }
    void value(const q4a_gdn &a) {
        fields(a.seq, a.st, a.ssm_off, a.Hk, a.Hv, a.S, a.dc,
               a.eps, a.qkv, a.ld_qkv, a.z, a.ld_z, a.b, a.ld_b,
               a.al, a.ld_al, a.conv_w, a.dt, a.a, a.norm_w, a.x,
               a.x_raw, a.beta, a.g, a.o, a.y, a.ld_y, a.wy,
               a.wy_floats);
    }
    void value(const q4a_ple &a) {
        fields(a.seq, a.st, a.keyn, a.query, a.value, a.norm_w, a.conv_w,
               a.gate, a.gated, a.normalized, a.conv, a.res, a.n_embd, a.hc,
               a.kern, a.ngram, a.hist, a.eps);
    }
    void value(const q4a_head &a) {
        fields(a.seq, a.embd, a.hc, a.n_embd, a.seg, a.res, a.rows,
               a.h, a.e, a.hnorm, a.enorm, a.eps, a.hn, a.cat,
               a.logits, a.n_vocab, a.k, a.p_min, a.i, a.n_max, a.stop,
               a.tokens, a.p_top, a.scratch);
    }
    void value(const q4a_selftest &a) {
        fields(a.nt, a.n_groups, a.x, a.tf, a.ti, a.gf, a.gi,
               a.info);
    }


    void start(const char *name, const q4_launch &l) {
        const auto &m = l.mode;
        trace << '\n' << name;
        fields(l.dev, l.queue, m.fast_cls, m.fast, m.any_fast, m.prompt_fast, m.verify_window,
               m.kernels2, m.head_argmax, m.head_hi4);
    }
    int n_devices() const override { return 1; }
    q4_dev_info info(int d) const override {
        if (d) throw q4::error("bad test device");
        q4_dev_info di{};
        di.name = "host";
        di.backend = "emu";
        di.arch = "emu32";
        di.graphs = graphs_available;
        di.mem_total = di.mem_free = di.max_alloc = 8ull << 30;
        return di;
    }
    void *alloc(int, size_t n, q4_mem) override {
        void *p = std::calloc(1, n);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void release(int, void *p, q4_mem) override { std::free(p); }
    void copy(const q4_launch &, void *dst, const void *src, size_t n) override { std::memmove(dst, src, n); }
    void copy_peer(int, void *dst, int, const void *src, size_t n) override { std::memmove(dst, src, n); }
    void fill(const q4_launch &, void *dst, int b, size_t n) override { std::memset(dst, b, n); }
    int event_record(const q4_launch &) override { return ++events; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return true; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    q4::blob_store<uint32_t, uint32_t> blobs;
    uint32_t load_kernel_blob(int dev, const void *data, size_t bytes) override {
        if (bytes != 1 || *static_cast<const uint8_t *>(data) != 42) throw q4::error("bad test blob");
        blobs.images.push_back({dev, 1024, 12});
        return uint32_t(blobs.images.size());
    }
    uint32_t get_kernel_fn(uint32_t module, const char *name, size_t bytes) override {
        const auto &image = blobs.lookup(module, name, bytes);
        if (image.native != 12 || std::strcmp(name, "record")) throw q4::error("no test symbol");
        blobs.entries.push_back({module, bytes, 17});
        return uint32_t(blobs.entries.size());
    }
    void launch_custom(const q4_launch &l, uint32_t fn, uint32_t grid, uint32_t block,
                       const void *args, size_t n, uint32_t lds) override {
        const auto symbol = blobs.check(l, fn, grid, block, args, n, lds);
        trace << "\ncustom";
        fields(symbol, grid, block, *static_cast<const uint32_t *>(args), lds);
    }
    void graph_begin(const q4_launch &) override { trace << "\nbegin"; }
    int graph_end(const q4_launch &) override { trace << "\nend"; return ++graphs; }
    void graph_launch(const q4_launch &, int g) override { trace << "\nlaunch " << g; }
    void graph_free(int) override {}
    void reserve_fast(int d, uint64_t n) override {
        trace << "\nreserve";
        fields(d, n);
        if (n > fast_cap) {
            fast_cap = n;
            ++graph_gen;
        }
    }
    uint64_t graph_scratch_generation(int) const override { return graph_gen; }
#define RECORD(name, type) \
    void name(const q4_launch &l, const type &a) override { start(#name, l); value(a); }
    Q4_DEV_FAMILIES(RECORD)
    RECORD(fb, q4a_fb)
#undef RECORD
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override {
        start("mm_multi", l);
        value(n);
        for (int i = 0; i < n; ++i) value(a[i]);
    }
    void hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) override {
        start("hc_combine_norm", l);
        fields(c, n);
    }
    bool shexp_gu_swiglu(const q4_launch &l, const q4a_mm & gate, const q4a_mm & up, float * y) override {
        start("shexp_gu_swiglu", l);
        fields(gate, up, y);
        return false;
    }
    bool shexp_down_swiglu(const q4_launch &l, const q4a_mm & down, const float * shgu, int32_t ld) override {
        start("shexp_down_swiglu", l);
        fields(down, shgu, ld);
        return false;
    }
    bool gdn_step_t1(const q4_launch &l, const q4a_gdn & g) override {
        start("gdn_step_t1", l);
        fields(g);
        return false;
    }
    bool gdn_conv_prep(const q4_launch &l, const q4a_gdn & g) override {
        start("gdn_conv_prep", l);
        fields(g);
        return false;
    }
    bool moe_pf_up(const q4_launch &l, const q4a_moe & a) override {
        start("moe_pf_up", l);
        fields(a);
        return false;
    }
    bool moe_pf_up_bf16(const q4_launch &l, const q4a_moe & a) override {
        start("moe_pf_up_bf16", l);
        fields(a);
        return false;
    }
    bool moe_pf_down_bf16(const q4_launch &l, const q4a_moe & a, bool bf16, const q4a_fb & combine) override {
        start("moe_pf_down_bf16", l);
        fields(a, bf16, combine);
        return false;
    }
    bool hc_dec_fused_ok(const q4_launch &l) override {
        start("hc_dec_fused_ok", l);
        return false;
    }
    bool hc_norm_down_inj(const q4_launch &l, const q4a_norm & n, const q4a_mm & down, const q4a_mm & inject, float * rstd) override {
        start("hc_norm_down_inj", l);
        fields(n, down, inject, rstd);
        return false;
    }
    bool hc_up_mix_recomp(const q4_launch &l, const q4a_hc_mix & m, const float * res, const float * weights, int32_t groups, const float * rstd) override {
        start("hc_up_mix_recomp", l);
        fields(m, res, weights, groups, rstd);
        return false;
    }
    bool fitq_moe_down_hc(const q4_launch &l, const q4a_moe & a, const float * inject) override {
        start("fitq_moe_down_hc", l);
        fields(a, inject);
        return false;
    }
    bool fitq_moe_down_hc_norm(const q4_launch &l, const q4a_moe & a, const q4a_hc_combine & combine, const q4a_norm & n) override {
        start("fitq_moe_down_hc_norm", l);
        fields(a, combine, n);
        return false;
    }
    bool fitq_moe_down_split(const q4_launch &l, const q4a_moe & a, int32_t phase) override {
        start("fitq_moe_down_split", l);
        fields(a, phase);
        return false;
    }
    bool window_commit(const q4_launch &l, const q4a_win_commit & a) override {
        start("window_commit", l);
        fields(a);
        return false;
    }
};

Recorder *current = nullptr;
Recorder *open_test(const std::vector<int> &, bool) { return current = new Recorder; }
std::vector<q4_dev_info> probe_test() { return {Recorder().info(0)}; }

#define require(ok) do { if (!(ok)) throw q4::error("backend table test failed: " #ok); } while (0)

auto test_table() { return maya::backend::describe<Recorder, probe_test, open_test>(); }

void controls() {
    auto table = test_table();
    require(table.mm_multi && table.hc_combine_norm && !table.reserve_tc && !table.top_rows);
    require(q4::probe_backend(&table).at(0).name == "host");
    table.mm_multi = nullptr;
    table.hc_combine_norm = nullptr;
    table.gdn_step_t1 = nullptr;
    auto c = q4::open_backend(&table, {});
    q4_launch first{}, second{};
    c->begin_step(first);
    require(!first.mode.any_fast);
    c->select_class(first, 1, true);
    c->begin_step(second);
    require(second.mode.any_fast && !second.mode.fast);
    q4a_mm a[2]{};
    c->mm_multi({}, a, 2);
    c->hc_combine_norm({}, {}, {});
    require(!c->gdn_step_t1({}, {}));
    auto log = current->trace.str();
    require(log.find("\nmm ") == 0 && log.find("\nmm ", 1) != std::string::npos &&
            log.find("\nhc_combine ") < log.find("\nnorm ") && log.find("\nnorm ") != std::string::npos);
    bool rejected = false;
    try { c->info(1); } catch (const q4::error &e) { rejected = std::string(e.what()) == "bad test device"; }
    require(rejected);
    uint8_t image = 42;
    uint32_t arg = 21;
    auto module = c->load_kernel_blob(0, &image, sizeof image);
    auto fn = c->get_kernel_fn(module, "record", sizeof arg);
    auto must_reject = [](auto call) {
        try { call(); } catch (const q4::error &) { return; }
        require(false);
    };
    must_reject([&] { c->get_kernel_fn(0, "record", 4); });
    must_reject([&] { c->get_kernel_fn(module, "missing", 4); });
    must_reject([&] { c->launch_custom({}, 0, 2, 32, &arg, 4, 72); });
    must_reject([&] { c->launch_custom({1}, fn, 2, 32, &arg, 4, 72); });
    must_reject([&] { c->launch_custom({0, q4_queue_copy}, fn, 2, 32, &arg, 4, 72); });
    must_reject([&] { c->launch_custom({}, fn, 2, 32, &arg, 3, 72); });
    must_reject([&] { c->launch_custom({}, fn, 2, 32, &arg, 4, 1025); });
    c->graph_begin({});
    c->launch_custom({}, fn, 2, 32, &arg, sizeof arg, 72);
    const int g_custom = c->graph_end({});
    require(current->trace.str().find("\nbegin\ncustom 17 2 32 21 72\nend") != std::string::npos);

    // N1.5 / P1.5: Verify Recorder advances graph_scratch_generation on reserve_fast growth, keeps equal
    // reservations unchanged, and Client rejects stale graph replay after scratch growth!
    const uint64_t gg0 = c->graph_scratch_generation(0);
    c->graph_launch({}, g_custom);
    c->reserve_fast(0, 64);
    const uint64_t gg1 = c->graph_scratch_generation(0);
    c->reserve_fast(0, 64);
    const uint64_t gg2 = c->graph_scratch_generation(0);
    c->reserve_fast(0, 128);
    const uint64_t gg3 = c->graph_scratch_generation(0);
    require(gg1 > gg0 && gg2 == gg1 && gg3 > gg2);
    must_reject([&] { c->graph_launch({}, g_custom); });
    c->graph_free(g_custom);

    // F5.1.3 / P1.9: Verify Client release_checked separates actual free outcome cleanly.
    void * chk_p = c->alloc(0, 64, q4_mem::device);
    const q4_release_outcome rc_out = c->release_checked(0, chk_p, q4_mem::device, nullptr);
    require(rc_out.freed && !rc_out.had_error);
    c.reset();
    for (int i = 0; i < 6; ++i) {
        auto bad = test_table();
        if (i == 0) bad.struct_size--;
        if (i == 1) bad.abi_major++;
        if (i == 2) bad.mm = nullptr;
        if (i == 3) bad.load_kernel_blob = nullptr;
        if (i == 4) bad.get_kernel_fn = nullptr;
        if (i == 5) bad.launch_custom = nullptr;
        rejected = false;
        try { q4::validate_backend(&bad); } catch (const q4::error &) { rejected = true; }
        require(rejected);
    }
}

std::string run(const q4::model &m, bool exact, bool capture) {
    q4::gpu_backend_options opt;
    opt.n_ctx = 512;
    opt.n_seq_max = 1;
    opt.n_ubatch = 32;
    graphs_available = capture;
    opt.graphs = capture;
    opt.repeatable = exact;
    opt.mtp = m.has_mtp();
    opt.kv_type = "f32";
    opt.vram_reserve = 0;
    auto table = test_table();
    auto dev = q4::open_backend(&table, opt);
    auto engine = q4::make_dev_backend(m, opt, std::move(dev));
    const auto lines = engine->device_info();
    require(lines.size() == 1 && lines[0].find(capture ? "capture=whole" : "capture=eager") != std::string::npos);
    require(lines[0].find("mm_multi") != std::string::npos);
    int seq = engine->seq_new();
    for (int count : {12, 1, 1, 4}) {
        std::vector<int32_t> ids(count, 17);
        std::vector<float> scores;
        q4::seq_input in{};
        in.n = count;
        in.tokens = ids.data();
        q4::append_options append{};
        append.logits = q4::logits_mode::all;
        append.logits_out = &scores;
        engine->append(seq, in, append);
    }
    engine->seq_free(seq);
    const auto stats = engine->capture_stat();
    require(stats.find(capture ? "graph_whole=3" : "graph_whole=0") != std::string::npos);
    return current->trace.str();
}
} // namespace

int main(int argc, char **) {
    try {
        controls();
        for (auto name : {"full", "split", "sparse", "wide", "conv", "fp8", "trunk"}) {
            const std::string folder = std::string(name) == "trunk" ? "layouts/" : "";
            const std::string path = "bench/qwen4moe/" + folder + "q4tiny-" + name + ".gguf";
            if (!std::filesystem::exists(path)) return 77;
            auto model = q4::model::load(path);
            for (bool exact : {true, false}) {
                for (bool capture : {false, true}) {
                    auto log = run(*model, exact, capture);
                    require(log.find("\nmm ") != std::string::npos && log.find("\nmoe_down ") != std::string::npos);
                    require((log.find("\nlaunch ") != std::string::npos) == capture);
                    if (argc > 1) std::cout << name << ' ' << exact << ' ' << capture << log << '\n';
                }
            }
        }
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
