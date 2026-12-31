// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Unit tests for all v1.2.45 clean-room ports in maya-core (src/exec/v1244_guards.h & v1245_guards.h):
//   #2299, #2314, #2317, #2312, #2319, #2296, #2303, #2308, #2325,
//   #2279, #2249, #2157, #2050, #2306, #2302, #2301, #2297, #2289, #2283, #2298.

#include "src/exec/v1244_guards.h"
#include "src/exec/v1245_guards.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_v1245_ports_test FAIL: " + msg);
}

void test_2299_mtp_dedup_2d_4d() {
    using namespace maya::exec::v1245;
    TensorDedupDesc a{1, 1024u * 64u * 2u, {1024, 64, 1, 1}, 2};
    TensorDedupDesc b{1, 1024u * 64u * 2u, {1024, 64, 1, 1}, 4};
    TensorDedupDesc c{0, 1024u * 64u * 2u, {1024, 64, 1, 1}, 4};
    TensorDedupDesc d{1, 1024u * 64u * 2u, {64, 1024, 1, 1}, 2};
    require(same_gguf_tensor_shape_bytes(a, b), "2D and 4D with identical extents must match");
    require(!same_gguf_tensor_shape_bytes(a, c), "different dtype must fail");
    require(!same_gguf_tensor_shape_bytes(a, d), "different extents must fail");
}

void test_2314_nc_striped_merge() {
    using namespace maya::exec::v1245;
    require(nc_can_merge_batched_step(true, false, false, false), "non-striped with idx0 merges");
    require(!nc_can_merge_batched_step(false, false, false, false), "missing idx0 must not merge");
    require(!nc_can_merge_batched_step(true, true, false, false), "stripe_pt must block merge");
    require(!nc_can_merge_batched_step(true, false, true, false), "stripe_k must block merge");
    require(!nc_can_merge_batched_step(true, false, false, true), "striped conv must block merge");
    const uint64_t f0 = nc_batch_graph_flags(1u, true, false, false, 0, 4u);
    const uint64_t f1 = nc_batch_graph_flags(1u, true, true, false, 0, 4u);
    require(f0 != f1 && ((f1 ^ f0) == (1ull << 9)), "striped flag must toggle bit 9 in graph fingerprint");
}

void test_2317_hy4_rdna4_auto() {
    using namespace maya::exec::v1244;
    // DS4 (default rdna4_auto=false): RDNA 4 auto stays disabled.
    require(select_rdna_iq1_pf_mode(6, "gfx1201", false) == 0, "DS4 RDNA 4 auto stays off");
    require(select_rdna_iq1_pf_mode(6, "gfx1200", false) == 0, "DS4 RDNA 4 gfx1200 stays off");
    // Hy4 (rdna4_auto=true): RDNA 4 auto re-enabled.
    require(select_rdna_iq1_pf_mode(6, "gfx1201", true) == 6, "Hy4 RDNA 4 auto enabled");
    require(select_rdna_iq1_pf_mode(6, "gfx1200", true) == 6, "Hy4 RDNA 4 gfx1200 enabled");
    require(select_rdna_iq1_pf_mode(0, "gfx1201", true) == 0, "explicit disable stays off");
    require(select_rdna_iq1_pf_mode(6, "gfx1030", true) == 0, "non-RDNA3/4 stays off");
}

void test_2312_rdna_attn_layout() {
    using namespace maya::exec::v1245;
    require(rdna_prompt_attn_layout_consistent(4, 4), "all subbatches packed -> ok");
    require(rdna_prompt_attn_layout_consistent(4, 0), "none packed -> ok");
    require(!rdna_prompt_attn_layout_consistent(4, 3), "mixed packed/unpacked -> rejected");
    const size_t off_whole = rdna_pack_heads_elem_offset(3, 66, 0, 68, 576);
    const size_t off_piece = rdna_pack_heads_elem_offset(3, 2, 64, 68, 576);
    require(off_whole == off_piece, "piecewise head-major offset must match whole chunk");
}

void test_2319_dfly_graph_cache() {
    using namespace maya::exec::v1245;
    struct FakeExec { int seq; int n; };
    struct FakeSess { int snap = 0, snap_nk = 0, hring = 0; std::array<int, 5> kv{}, tag{}, hrows{}; };
    std::array<FakeSess, 4> sess{};
    DflyGraphCache<FakeExec *> cache;
    std::set<FakeExec *> live;
    auto destroy = [&](FakeExec *ex) { require(live.erase(ex) == 1u, "double destroy"); delete ex; };
    auto make_k = [&](int seq, int n, const FakeSess &s) {
        DflyGraphKey k{};
        require(make_dfly_graph_key(seq, n, 5, &s.snap, &s.snap_nk, &s.hring,
                                    [&](int li) {
                                        return DflyGraphLayerPtrs{&s.kv[static_cast<size_t>(li)],
                                                                  &s.tag[static_cast<size_t>(li)],
                                                                  &s.hrows[static_cast<size_t>(li)]};
                                    },
                                    k),
                "make_dfly_graph_key failed");
        return k;
    };
    for (int s = 0; s < 4; ++s) {
        auto k = make_k(s, 5, sess[static_cast<size_t>(s)]);
        cache.mark_seen(k);
        auto *ex = new FakeExec{s, 5};
        live.insert(ex);
        cache.store(k, ex, destroy);
    }
    require(cache.active_count() == 4u, "4 independent slots cached");
    for (int s = 0; s < 4; ++s) {
        auto *got = cache.lookup(make_k(s, 5, sess[static_cast<size_t>(s)]));
        require(got != nullptr && got->seq == s, "slot lookup mismatch");
    }
    int alt = 0;
    auto mutated = make_k(1, 5, sess[1]);
    mutated.layers[2].kv = &alt;
    require(cache.lookup(mutated) == nullptr, "mutated kv pointer must miss");
    cache.reconcile(mutated, destroy);
    require(live.size() == 3u, "reconcile must destroy invalidated slot graph");
    require(cache.lookup(make_k(0, 5, sess[0])) != nullptr, "slot 0 unaffected");
    cache.clear(destroy);
    require(live.empty() && cache.active_count() == 0u, "clear must destroy all graphs");
}

void test_2296_hy4_tp_kv_host() {
    using namespace maya::exec::v1245;
    struct Host { int *tag; uint16_t *rows; };
    struct BatchSlot { int seq; };
    int tag = 0;
    uint16_t row = 0;
    Host h{&tag, &row};
    require(hy4_kv_host_store(h, 0, 0).rows == &row, "rank 0 slot 0 keeps host rows");
    require(hy4_kv_host_store(h, 1, 0).rows == nullptr, "follower slot 0 suppresses duplicate write");
    require(hy4_kv_host_store(h, 1, 2).rows == &row, "follower extra slot preserves private host rows");
    require(hy4_kv_host_store_for(h, 2, BatchSlot{3}).rows == &row, "batch slot 3 preserves private host rows");
    require(hy4_kv_host_store_for(h, 2, BatchSlot{0}).rows == nullptr, "batch slot 0 follower suppressed");
}

void test_2303_hy4_slot_load_dfly2() {
    using namespace maya::exec::v1245;
    require(hy4_slot_layer_has_indexer_caches(false, false), "trunk indexed has indexer caches");
    require(!hy4_slot_layer_has_indexer_caches(true, false), "SWA skips indexer caches");
    require(!hy4_slot_layer_has_indexer_caches(false, true), "DFly2 TP shadow skips indexer caches");
    require(!hy4_slot_load_needs_ext_rebind(false, false), "df off -> no rebind");
    require(hy4_slot_load_needs_ext_rebind(true, false), "non-shadow -> rebind");
    require(!hy4_slot_load_needs_ext_rebind(true, true, false), "pure remote shadow -> no rebind");
    require(hy4_slot_load_needs_ext_rebind(true, true, true), "mixed layer-split local slot -> rebind");
    int64_t p0 = 1024;
    int t = 8, nr = 4;
    hy4_reset_dfly_slot_cursor(p0, t, nr);
    require(p0 == -1 && t == 0 && nr == 0, "cursor reset");
}

void test_2308_2325_light_buf_fence_throttle() {
    using namespace maya::exec::v1245;
    LightBufRetryGate g;
    require(g.allow_retry(1000, 2000, true, 5000), "initial attempt allowed");
    g.record_failure(1000);
    for (unsigned i = 1; i < LightBufRetryGate::kRetryCooldown; ++i) {
        require(!g.allow_retry(1000, 2000, true, 5000), "throttled during cooldown");
    }
    require(!g.allow_retry(1000, 2000, true, 1500), "blocked when VRAM headroom still too low");
    for (unsigned i = 1; i < LightBufRetryGate::kRetryCooldown; ++i) {
        require(!g.allow_retry(1000, 2000, true, 5000), "re-throttled after insufficient headroom");
    }
    require(g.allow_retry(1000, 2000, true, 5000), "allowed once cooldown expires and VRAM fits");
    g.record_success();
    bool need_sync = true;
    for (int i = 0; i < LightBufRetryGate::kActRing; ++i) {
        const int slot = g.next_ring_slot(need_sync);
        require(slot == i && !need_sync, "fresh ring slot unarmed");
        g.arm_slot(slot);
    }
    const int wrapped = g.next_ring_slot(need_sync);
    require(wrapped == 0 && need_sync, "wrapped ring slot must require event sync");
}

void test_2279_chunk_oom() {
    using namespace maya::exec::v1245;
    const std::string a = hy4_chunk_oom_error(57600, true, 262144, false);
    require(a.find("--chunk 57600") != std::string::npos && a.find("omit --chunk") != std::string::npos,
            "explicit chunk OOM names --chunk");
    const std::string b = hy4_chunk_oom_error(0, false, 262144, false);
    require(b.find("--chunk") == std::string::npos && b.find("--max-context smaller") != std::string::npos,
            "auto chunk OOM omits --chunk");
}

void test_2249_markov_q8_rule() {
    using namespace maya::exec::v1245;
    require(ds4_markov_q8_env(nullptr) == 2 && ds4_markov_q8_env("1") == 1 && ds4_markov_q8_env("0") == 0,
            "env valid values");
    require(ds4_markov_q8_env("2") == -1 && ds4_markov_q8_env("") == -1, "env invalid values");
    require(ds4_markov_q8_default_on(3, 256, true, 129280ull * 256ull * 2ull, 129280), "default on");
    require(!ds4_markov_q8_default_on(0, 256, true, 129280ull * 256ull * 2ull, 129280), "no mtp -> off");
    require(!ds4_markov_q8_default_on(3, 24, true, 129280ull * 24ull * 2ull, 129280), "bad rank -> off");
    require(!ds4_markov_q8_default_on(3, 256, false, 129280ull * 256ull * 2ull, 129280), "not f16/bf16 -> off");
}

void test_2157_engram_validation() {
    using namespace maya::exec::v1245;
    uint64_t cols = 0;
    require(ds4_engram_header_ok(129280, 2, 4, 8, 256, 2, 517980u, cols) && cols == 24u, "valid ds4 header");
    require(!ds4_engram_header_ok(129280, 2, 4, 8, 256, 2, 517979u, cols), "truncated file rejected");
    require(!ds4_engram_header_ok(-1, 2, 4, 8, 256, 2, 517980u, cols), "negative vocab rejected");
    require(ds4_engram_geometry_ok(129280, 61, 129280, 2, {1, 15}), "valid geometry");
    require(!ds4_engram_geometry_ok(129280, 61, 129280, 2, {1, 1}), "duplicate layer rejected");
    require(!ds4_engram_geometry_ok(129280, 61, 129280, 2, {1, 61}), "out of range layer rejected");
}

void test_2050_rhelper_shm() {
    using namespace maya::exec::v1245;
    require(ds4_rh_register_error_msg("not supported").find(": not supported") != std::string::npos,
            "error includes GPU detail");
    require(ds4_rh_register_error_msg(nullptr) ==
                "a helper in another engine: registering its shared memory with the GPU",
            "null error clean");
#if !defined(_WIN32)
    const std::string name = "/maya-v1245-test-" + std::to_string(static_cast<long long>(::getpid()));
    ::shm_unlink(name.c_str());
    int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    require(fd >= 0, "shm_open");
    require(::ftruncate(fd, 4096) == 0, "ftruncate");
    void *p = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    require(p != MAP_FAILED, "mmap");
    auto *base = static_cast<uint8_t *>(p);
    size_t bytes = 4096;
    bool reg = true;
    int calls = 0;
    ds4_rh_unmap_shm(base, bytes, reg, name, true, [&](void *ptr) { if (ptr == p) ++calls; });
    require(base == nullptr && bytes == 0 && !reg && calls == 1, "unmap + unregister");
    int fd2 = ::shm_open(name.c_str(), O_RDWR, 0600);
    require(fd2 < 0 && errno == ENOENT, "shm unlinked");
#endif
}

void test_opt_ins_2306_2302_2301_2297_2289_2283_2298() {
    using namespace maya::exec::v1245;
    // #2306
    require(hy4_ix_split_fits(262144, 4) && !hy4_ix_split_fits(262148, 4), "65536 pools boundary");
    require(!hy4_ix_split_enabled(nullptr, true, 262144, 4) && hy4_ix_split_enabled("1", false, 262144, 4),
            "explicit HY4_IX_SPLIT=1 required at 65536 pools");
    require(hy4_ix_split_enabled(nullptr, true, 262140, 4), "default preserved below 65536");

    // #2302
    int s_tok = 1, e1 = 2, e2 = 3;
    TpPstreamAsyncState<int *, int *> parent_own{&s_tok, &e1, &e2, false}, view_own{};
    TpPstreamAsyncState<int *, int *> *parent_ref = nullptr, *view_ref = nullptr;
    bind_tp_pstream_view(parent_own, parent_ref, view_own, view_ref);
    tp_pstream_async_state(view_own, view_ref).pending = true;
    require(parent_own.pending && &tp_pstream_async_state(view_own, view_ref) == &parent_own,
            "staggered view shares canonical async state");

    // #2301
    require(hy4_eg_threads(nullptr, 72, 64, true, false).effective == 16, "direct auto=16");
    require(hy4_eg_threads(nullptr, 72, 64, true, true).effective == 24, "embedding auto=24");
    require(hy4_eg_threads("32", 160, 40, false).effective == 32, "override=32");
    require(hy4_eg_threads("32", 160, 7, true).effective == 7, "clamped by allowed");
    require(hy4_eg_threads("999", 160, 160, true).effective == 64, "clamped by 64");
    require(!hy4_eg_threads("bad", 72, 64, true).overridden, "invalid falls back");

    // #2297
    require(hy4_pstream_parse_bytes("32") == 32000000000ull, "32 GB");
    require(hy4_pstream_parse_bytes("0.000000001") == 1ull, "1 byte");
    require(hy4_pstream_parse_bytes("0") == 0ull && hy4_pstream_parse_bytes("-1") == 0ull, "disabled");
    struct RankLayer { int il; size_t blob; std::vector<char> stream_e; };
    RankLayer a{2, 7, {1, 0, 1}}, b{2, 11, {0, 1}}, big{5, 40, {1}}, tail{9, 5, {1, 1}};
    std::vector<RankLayer *> ls = {&tail, &b, &big, &a};
    const uint64_t used = hy4_pstream_select_layers(ls, 35u);
    require(used == 35u && ls.size() == 3u && ls[0] == &b && ls[1] == &a && ls[2] == &tail,
            "whole-layer cap admission");

    // #2289
    require(hy4_lane_wave_on("1") && !hy4_lane_wave_on("0") && !hy4_lane_wave_on(nullptr), "wave flag");
    require(hy4_lane_wave_chunk(128, 1536, 8, 1, 63, true) == 96, "wave chunk 96");
    require(hy4_lane_wave_chunk(128, 1536, 8, 1, 78, true) == 32, "wave chunk 32");
    require(hy4_lane_wave_chunk(128, 1536, 4, 1, 63, true) == 128, "1-4 groups unchanged");

    // #2283
    NcBatchRowsMs gc;
    double step = 0.0, row = 0.0;
    gc.observe(1, 1, 7.3);
    gc.observe(2, 2, 8.4);
    gc.observe(4, 4, 13.5);
    require(!gc.line_convs(4, 4, step, row), "need 2 row counts in a conv group");
    gc.observe(4, 5, 13.6);
    gc.observe(4, 6, 13.8);
    gc.observe(4, 7, 14.8);
    gc.observe(4, 8, 16.0);
    require(gc.line_convs(4, 4, step, row) && row > 0.5 && row < 0.8, "pooled slope within 4 convs");
    gc.observe(4, 8, 200.0);
    require(gc.gms[4][8] > 16.0 && gc.gms[4][8] < 18.0, "held-up round capped at 1.5x");
    for (int i = 0; i < NcBatchRowsMs::kProbeEvery; ++i) gc.fitted(8, 0);
    require(gc.probe_due(), "probe due after 32 cut rounds");
    gc.fitted(8, 2);
    require(!gc.probe_due(), "probe resets on taken drafts");

    // #2298
    require(ds4_slot_prefault_threads(nullptr) == 0 && ds4_slot_prefault_threads("3") == 0, "unsupported lanes");
    require(ds4_slot_prefault_threads("1") == 1 && ds4_slot_prefault_threads("4") == 4 &&
            ds4_slot_prefault_threads("8") == 8, "supported lanes");
    std::vector<uint8_t> small_buf;
    require(ds4_slot_prefault_prepare(small_buf, 1024u, 2) == 0, "below 32 MiB skips prefault");
}

}  // namespace

int main() {
    test_2299_mtp_dedup_2d_4d();
    test_2314_nc_striped_merge();
    test_2317_hy4_rdna4_auto();
    test_2312_rdna_attn_layout();
    test_2319_dfly_graph_cache();
    test_2296_hy4_tp_kv_host();
    test_2303_hy4_slot_load_dfly2();
    test_2308_2325_light_buf_fence_throttle();
    test_2279_chunk_oom();
    test_2249_markov_q8_rule();
    test_2157_engram_validation();
    test_2050_rhelper_shm();
    test_opt_ins_2306_2302_2301_2297_2289_2283_2298();
    std::printf("q4_v1245_ports_test: PASS (13/13 groups)\n");
    return 0;
}
