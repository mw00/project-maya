// Unit tests for DS4 chunk all-reduce scratch reservation and group-wide MoE slab-AR agreement.
#include "../src/ds4/ds4_ar_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace maya::ds4;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

static void test_dma_staging_vs_zc_scratch() {
    // 4 members, 2048 x 4096 FP16 slab, DMA enabled, no host reducer.
    const size_t rows = 2048;
    const size_t D = 4096;
    const size_t n = rows * D;           // 8,388,608 floats
    const size_t n4 = n / 4;             // 2,097,152 uint2s
    const size_t own_bytes = 8u * n4;    // 16 MiB
    const size_t stage_bytes = 8u * (n4 + 4u * ((n4 + 3u) / 4u));   // 32 MiB

    // DS4_AR_ZC=0 -> staging copy active (nm=4 > 0).
    ChunkArConfig zc0;
    zc0.nm = 4;
    zc0.dma = true;
    zc0.has_hred = false;
    zc0.has_sums = true;
    zc0.has_bflags = true;
    zc0.ar_f16 = true;
    zc0.zc_max = 0;
    CHECK(chunk_ar_transport(zc0) == ChunkArTransport::kDmaF16Stage);
    CHECK(chunk_ar_scratch_raw_bytes(zc0, n) == stage_bytes);
    const size_t slot_zc0 = chunk_ar_slot_bytes(zc0, n);
    CHECK(slot_zc0 == ar_align256(stage_bytes + 128u));
    CHECK(slot_zc0 > stage_bytes);
    CHECK(chunk_ar_reserve_bytes(zc0, n, 4) == slot_zc0);   // non-host transport uses 1 slot

    // DS4_AR_ZC=1 with nm=4 -> still staging copy (4 > 1)!
    ChunkArConfig zc1 = zc0;
    zc1.zc_max = 1;
    CHECK(chunk_ar_transport(zc1) == ChunkArTransport::kDmaF16Stage);
    CHECK(chunk_ar_scratch_raw_bytes(zc1, n) == stage_bytes);
    CHECK(chunk_ar_slot_bytes(zc1, n) == slot_zc0);

    // DS4_AR_ZC=4 (default) with nm=4 -> zero-copy active (4 <= 4), only own_bytes needed.
    ChunkArConfig zc4 = zc0;
    zc4.zc_max = 4;
    CHECK(chunk_ar_transport(zc4) == ChunkArTransport::kDmaF16Zc);
    CHECK(chunk_ar_scratch_raw_bytes(zc4, n) == own_bytes);
    const size_t slot_zc4 = chunk_ar_slot_bytes(zc4, n);
    CHECK(slot_zc4 == ar_align256(own_bytes + 128u));
    CHECK(slot_zc4 < stage_bytes);

    // 8 members with default zc_max=4 and no host reducer -> staging copy active (8 > 4).
    ChunkArConfig nm8 = zc4;
    nm8.nm = 8;
    CHECK(chunk_ar_transport(nm8) == ChunkArTransport::kDmaF16Stage);
    const size_t expected_nm8 = 8u * (n4 + 8u * ((n4 + 7u) / 8u));
    CHECK(chunk_ar_scratch_raw_bytes(nm8, n) == expected_nm8);

    // Non-divisible n4 % nm != 0 (nm=3, n=100*4 floats -> n4=100, cq=ceil(100/3)=34, nm*cq=102).
    ChunkArConfig nm3 = zc0;
    nm3.nm = 3;
    CHECK(chunk_ar_scratch_raw_bytes(nm3, 400u) == 8u * (100u + 3u * 34u));

    // Host reducer transport -> single own buffer per slot, full duplex multiplies by fd_slots.
    ChunkArConfig hred = zc0;
    hred.has_hred = true;
    CHECK(chunk_ar_transport(hred) == ChunkArTransport::kHost);
    CHECK(chunk_ar_scratch_raw_bytes(hred, n) == own_bytes);
    CHECK(chunk_ar_reserve_bytes(hred, n, 2) == 2u * slot_zc4);

    // Peer / FP32 / non-DMA transports use zero c.y scratch.
    ChunkArConfig peer = zc0;
    peer.peer_arb_on = true;
    CHECK(chunk_ar_scratch_raw_bytes(peer, n) == 0);
    ChunkArConfig f32 = zc0;
    f32.ar_f16 = false;
    CHECK(chunk_ar_scratch_raw_bytes(f32, n) == 0);
    ChunkArConfig nodma = zc0;
    nodma.dma = false;
    CHECK(chunk_ar_scratch_raw_bytes(nodma, n) == 0);

    // Cache & MoE sl_h16 overlap checks inside c.y:
    // Case A: c.C = 2048 -> y_bytes = 32 MiB. Under zc0 (slot_zc0 = 32 MiB + 256), BOTH cache and sl_h16 must decline!
    const size_t y_small = 2048u * D * sizeof(float);
    const size_t cache_need = 4u * 1024u * 1024u;
    const size_t FF = 2048;
    CHECK(!chunk_ar_can_place_after(slot_zc0, cache_need, y_small));
    CHECK(chunk_ar_remaining_rows(slot_zc0, FF * sizeof(uint16_t), y_small) == 0);

    // Case B: c.C = 4096 -> y_bytes = 64 MiB. Under zc0, cache & sl_h16 start at slot_zc0 >= stage_bytes (zero overlap!).
    const size_t y_large = 4096u * D * sizeof(float);
    CHECK(chunk_ar_can_place_after(slot_zc0, cache_need, y_large));
    // Verify disjoint ranges: [0, stage_bytes) vs [slot_zc0, slot_zc0 + cache_need)
    CHECK(slot_zc0 >= stage_bytes);
    CHECK(slot_zc0 + cache_need <= y_large);

    const int rem_rows = chunk_ar_remaining_rows(slot_zc0, FF * sizeof(uint16_t), y_large);
    // Remaining space is ~32 MiB - 256 B -> ~8191 rows of 2048 FP16 (4096 bytes/row), fits c.C = 4096 cleanly with zero overlap.
    CHECK(rem_rows >= 4096);
    CHECK(slot_zc0 + (size_t) rem_rows * FF * sizeof(uint16_t) <= y_large);

    // Case C: c.C = 4096, large MoE slice (2560 rows, D=4096 -> stage_bytes = 40 MiB).
    // Remaining space ~24 MiB -> 6143 rows for FF=2048, or for FF=4096 (8192 B/row) only 3071 < 4096 -> declines c.y!
    const size_t moe_slot = chunk_ar_slot_bytes(zc0, 2560u * D);
    CHECK(moe_slot >= 40u * 1024u * 1024u);
    CHECK(chunk_ar_remaining_rows(moe_slot, 4096u * sizeof(uint16_t), y_large) < 4096);
}

static void test_group_moe_slab_agreement() {
    MoeSlabGroupCfg cfg;
    cfg.moe_slab_mode = 2;
    cfg.moe_slab_pct = -1;
    cfg.fused_moe_acc = -1;
    cfg.overlap = true;
    cfg.hip_build = false;
    cfg.T = 4096;
    cfg.D = 4096;
    cfg.n_vs = 384;
    cfg.nh_stream = 64;

    MoeSlabMember ok_mem;
    ok_mem.mma_ok = true;
    ok_mem.fmt = 0;
    ok_mem.n_cls = 1;
    ok_mem.flow = false;
    ok_mem.has_ar_s = true;
    ok_mem.has_row_w = true;
    ok_mem.has_h16 = true;
    ok_mem.xsum = false;
    ok_mem.has_ring = true;
    ok_mem.ring_n = 64;
    ok_mem.ring_parts = 4;
    ok_mem.chunk_cap = 4096;
    ok_mem.bounds_cap = 4096;

    // 1. Homogeneous 4-member Ampere+ group with sufficient rings -> all agree on 2-slab schedule (2560 + 1536).
    std::vector<MoeSlabMember> homo(4, ok_mem);
    MoeSlabPlan p_ok = plan_group_moe_slab_ar(cfg, homo.data(), 4);
    CHECK(p_ok.use_slab);
    CHECK(p_ok.ar_count == 2);
    CHECK(p_ok.s0.size() == 2 && p_ok.na.size() == 2);
    CHECK(p_ok.na[0] == 2560 && p_ok.na[1] == 1536);
    CHECK(p_ok.ar_elems[0] == 2560 * cfg.D && p_ok.ar_elems[1] == 1536 * cfg.D);

    // 2. Mixed-capability group: 3 Ampere+ + 1 Volta (mma_ok = false) -> EVERY member declines and issues 1 full sum.
    std::vector<MoeSlabMember> mixed_cap = homo;
    mixed_cap[2].mma_ok = false;
    MoeSlabPlan p_mixed = plan_group_moe_slab_ar(cfg, mixed_cap.data(), 4);
    CHECK(!p_mixed.use_slab);
    CHECK(p_mixed.ar_count == 1);
    CHECK(p_mixed.ar_elems.size() == 1 && p_mixed.ar_elems[0] == cfg.T * cfg.D);

    // 3. Unequal-ring group: member 3 has ring_n=32, ring_parts=4 (B=8, nb=8 > 4) while others have ring_n=64 (nb=4 <= 4).
    //    EVERY member must decline so sequence counts & element counts match (single full sum).
    std::vector<MoeSlabMember> unequal_ring = homo;
    unequal_ring[3].ring_n = 32;
    MoeSlabPlan p_ring = plan_group_moe_slab_ar(cfg, unequal_ring.data(), 4);
    CHECK(!p_ring.use_slab);
    CHECK(p_ring.ar_count == 1);
    CHECK(p_ring.ar_elems[0] == cfg.T * cfg.D);

    // 4. All experts resident (nh_stream = 0), even with ring_n = 0 -> fits and agrees on slab schedule.
    MoeSlabGroupCfg cfg_res = cfg;
    cfg_res.nh_stream = 0;
    std::vector<MoeSlabMember> no_ring = homo;
    for (auto& m : no_ring) {
        m.has_ring = false;
        m.ring_n = 0;
    }
    MoeSlabPlan p_res = plan_group_moe_slab_ar(cfg_res, no_ring.data(), 4);
    CHECK(p_res.use_slab);
    CHECK(p_res.ar_count == 2);

    // 5. One member lacks temporary space (row_w / h16 / bounds_cap / chunk_cap) or has non-EXL3 layout -> all decline.
    {
        auto m = homo;
        m[1].has_row_w = false;
        CHECK(!plan_group_moe_slab_ar(cfg, m.data(), 4).use_slab);
    }
    {
        auto m = homo;
        m[1].has_h16 = false;
        CHECK(!plan_group_moe_slab_ar(cfg, m.data(), 4).use_slab);
    }
    {
        auto m = homo;
        m[1].bounds_cap = 512;
        CHECK(!plan_group_moe_slab_ar(cfg, m.data(), 4).use_slab);
    }
    {
        auto m = homo;
        m[1].fmt = 5;   // FITQ
        CHECK(!plan_group_moe_slab_ar(cfg, m.data(), 4).use_slab);
    }
    {
        auto m = homo;
        m[0].n_cls = 2;   // mixed classes
        CHECK(!plan_group_moe_slab_ar(cfg, m.data(), 4).use_slab);
    }
    {
        auto c2 = cfg;
        c2.fused_moe_acc = 0;   // explicit disable
        CHECK(!plan_group_moe_slab_ar(c2, homo.data(), 4).use_slab);
    }
    {
        auto c2 = cfg;
        c2.rhp_any = true;   // helper prompt on member 0 must disable slab AR across whole group
        CHECK(!plan_group_moe_slab_ar(c2, homo.data(), 4).use_slab);
    }
}

static void test_p2p_flag_ownership_and_safe_reset() {
    // Active HostReducer: BOTH chunk flag arrays must be excluded from P2P relocation so
    // HostReducer and every GPU rank keep the exact same live host-mapped pointer.
    {
        ArChunkFlagPolicy pol;
        pol.has_host_reducer = true;
        pol.is_chunk_flags = true;
        CHECK(!p2p_can_relocate_buffer(pol));

        ArChunkFlagPolicy pol_b;
        pol_b.has_host_reducer = true;
        pol_b.is_chunk_bflags = true;
        CHECK(!p2p_can_relocate_buffer(pol_b));

        // Unrelated decode buffers (G.ar.*) remain eligible for P2P relocation!
        ArChunkFlagPolicy pol_other;
        pol_other.has_host_reducer = true;
        pol_other.is_chunk_flags = false;
        pol_other.is_chunk_bflags = false;
        CHECK(p2p_can_relocate_buffer(pol_other));
    }

    // Without HostReducer: chunk flag arrays may relocate to device memory, and reset MUST
    // dispatch cudaMemset/hipMemset (never CPU std::memset) once marked kDeviceOnly.
    {
        ArChunkFlagPolicy pol;
        pol.has_host_reducer = false;
        pol.is_chunk_flags = true;
        CHECK(p2p_can_relocate_buffer(pol));
        pol.is_chunk_flags = false;
        pol.is_chunk_bflags = true;
        CHECK(p2p_can_relocate_buffer(pol));
    }

    // Simulate a p2p_place pass with HostReducer active: decode buffer moves, chunk flags stay host-mapped
    // and retain identical pointers across model descriptor and HostReducer copy.
    {
        unsigned host_decode_flags[32] = {};
        unsigned host_chunk_flags[32] = {};
        unsigned host_chunk_bflags[64] = {};
        unsigned dev_decode_flags[32] = {};
        unsigned* ar_flags = host_decode_flags;
        unsigned* arb_flags = host_chunk_flags;
        unsigned* arb_bflags = host_chunk_bflags;
        const unsigned* hred_bflags_copy = arb_bflags;
        ArMemKind arb_flags_mem = ArMemKind::kHostMapped;
        ArMemKind arb_bflags_mem = ArMemKind::kHostMapped;

        auto try_relocate = [&](unsigned*& field, unsigned* dev_dst, bool has_hred, bool is_cf, bool is_cbf,
                                ArMemKind* mem_kind) {
            ArChunkFlagPolicy pol{has_hred, is_cf, is_cbf};
            if (!p2p_can_relocate_buffer(pol)) return false;
            field = dev_dst;
            if (mem_kind != nullptr) *mem_kind = ArMemKind::kDeviceOnly;
            return true;
        };

        CHECK(try_relocate(ar_flags, dev_decode_flags, true, false, false, nullptr));
        CHECK(!try_relocate(arb_flags, dev_decode_flags, true, true, false, &arb_flags_mem));
        CHECK(!try_relocate(arb_bflags, dev_decode_flags, true, false, true, &arb_bflags_mem));
        CHECK(ar_flags == dev_decode_flags);
        CHECK(arb_flags == host_chunk_flags);
        CHECK(arb_bflags == host_chunk_bflags);
        CHECK(arb_bflags == hred_bflags_copy);
        CHECK(choose_flag_clear_op(arb_flags, arb_flags_mem) == FlagClearOp::kHostMemset);
        CHECK(choose_flag_clear_op(arb_bflags, arb_bflags_mem) == FlagClearOp::kHostMemset);

        // Partial placement without host reducer: flags relocated to device, bflags stayed host-mapped.
        ArMemKind flags_mem2 = ArMemKind::kHostMapped;
        ArMemKind bflags_mem2 = ArMemKind::kHostMapped;
        unsigned* f2 = host_chunk_flags;
        unsigned* bf2 = host_chunk_bflags;
        CHECK(try_relocate(f2, dev_decode_flags, false, true, false, &flags_mem2));
        CHECK(choose_flag_clear_op(f2, flags_mem2) == FlagClearOp::kDeviceMemset);
        CHECK(choose_flag_clear_op(bf2, bflags_mem2) == FlagClearOp::kHostMemset);
        CHECK(choose_flag_clear_op(nullptr, ArMemKind::kDeviceOnly) == FlagClearOp::kNone);
        CHECK(choose_flag_clear_op(nullptr, ArMemKind::kHostMapped) == FlagClearOp::kNone);
    }
}

static void test_group_cpu_prefill_unequal_rings() {
    CpuPrefillGroupCfg cfg;
    cfg.has_cpre = true;
    cfg.has_hred = true;
    cfg.has_bflags = true;
    cfg.peer_arb_on = false;
    cfg.layer_exl3_ok = true;
    cfg.cpu_env = 1;
    cfg.moe_slab_mode = 0;
    cfg.min_uncached = 128;
    cfg.sur = 1536;
    cfg.skip_heat = false;   // DS4_SKIP_HEAT=0
    cfg.spec_head = false;   // speculative head copies disabled
    cfg.spec_cap = 0;
    cfg.yc_n = 0;
    cfg.n_host = 64;
    cfg.chunk_T = 2048;
    cfg.T = 2048;

    CpuPrefillMember small_ring;
    small_ring.chunk_cap = 2048;
    small_ring.ring_n = 16;   // 16 * 2 * 4 = 128 < 256 -> shallow=true, skips=true
    small_ring.ring_parts = 4;
    small_ring.cold = 256;    // 4 layers x 64 host experts
    small_ring.n_layers = 4;

    CpuPrefillMember large_ring = small_ring;
    large_ring.ring_n = 64;   // 64 * 2 * 4 = 512 >= 256 -> shallow=false, skips=false (T=2048 > 1536)

    // 1. Both rank orderings (small,large and large,small) across 4 eligible layers:
    //    Since large_ring cannot skip unpicked/CPU experts, EVERY rank MUST decline CPU prefill!
    for (int order = 0; order < 2; ++order) {
        std::vector<CpuPrefillMember> mems(4, order == 0 ? large_ring : small_ring);
        if (order == 0) mems[0] = small_ring;   // (small, large, large, large)
        else mems[3] = large_ring;              // (small, small, small, large)
        if (order == 1) {
            mems = {large_ring, small_ring, small_ring, small_ring};   // (large, small, ...)
        }
        uint64_t cpu_seq[4] = {};
        for (int layer = 0; layer < 4; ++layer) {
            CpuPrefillGroupPlan plans[4];
            for (int r = 0; r < 4; ++r) plans[r] = plan_group_cpu_prefill(cfg, mems.data(), 4);
            for (int r = 0; r < 4; ++r) {
                CHECK(!plans[r].use_cpu);
                CHECK(plans[r].use_cpu == plans[0].use_cpu);
                CHECK(plans[r].j_min == plans[0].j_min);
                if (plans[r].use_cpu) ++cpu_seq[r];
            }
        }
        for (int r = 0; r < 4; ++r) CHECK(cpu_seq[r] == 0);
    }

    // 2. Homogeneous shallow rings across 4 eligible layers -> ALL ranks agree on use_cpu=true and identical cpu_seq!
    {
        std::vector<CpuPrefillMember> all_small(4, small_ring);
        uint64_t cpu_seq[4] = {};
        for (int layer = 0; layer < 4; ++layer) {
            CpuPrefillGroupPlan p = plan_group_cpu_prefill(cfg, all_small.data(), 4);
            CHECK(p.use_cpu);
            CHECK(p.j_min == 0);
            for (int r = 0; r < 4; ++r) ++cpu_seq[r];
        }
        for (int r = 0; r < 4; ++r) CHECK(cpu_seq[r] == 4);
    }

    // 3. Mismatched ring partition counts (P=4 vs P=8) with speculative head copies + DS4_SPEC_PARTS=2:
    //    Both rank orderings must compute the exact same group-wide speculative cutoff j_min = max(2*(16/4), 2*(16/8)) = 8.
    {
        CpuPrefillGroupCfg scfg = cfg;
        scfg.spec_head = true;
        scfg.spec_cap = 2;

        CpuPrefillMember p4 = small_ring;
        p4.ring_n = 16;
        p4.ring_parts = 4;   // batch=4, lim=8
        CpuPrefillMember p8 = small_ring;
        p8.ring_n = 16;
        p8.ring_parts = 8;   // batch=2, lim=4

        std::vector<CpuPrefillMember> ord_a = {p4, p8, p4, p8};
        std::vector<CpuPrefillMember> ord_b = {p8, p4, p8, p4};
        CpuPrefillGroupPlan pa = plan_group_cpu_prefill(scfg, ord_a.data(), 4);
        CpuPrefillGroupPlan pb = plan_group_cpu_prefill(scfg, ord_b.data(), 4);
        CHECK(pa.use_cpu && pb.use_cpu);
        CHECK(pa.j_min == 8 && pb.j_min == 8);
    }

    // 4. Both rings shallow but unequal sizes (16 vs 24) with spec_head=true, spec_cap=0 -> j_min = 24 in both orderings.
    {
        CpuPrefillGroupCfg scfg = cfg;
        scfg.spec_head = true;
        scfg.spec_cap = 0;

        CpuPrefillMember r16 = small_ring;
        r16.ring_n = 16;
        CpuPrefillMember r24 = small_ring;
        r24.ring_n = 24;   // 24 * 2 * 4 = 192 < 256 -> still shallow

        std::vector<CpuPrefillMember> ord_a = {r16, r24, r16, r24};
        std::vector<CpuPrefillMember> ord_b = {r24, r16, r24, r16};
        CpuPrefillGroupPlan pa = plan_group_cpu_prefill(scfg, ord_a.data(), 4);
        CpuPrefillGroupPlan pb = plan_group_cpu_prefill(scfg, ord_b.data(), 4);
        CHECK(pa.use_cpu && pb.use_cpu);
        CHECK(pa.j_min == 24 && pb.j_min == 24);
    }

    // 5. Member 0 has rhp=true -> entire group declines CPU prefill cleanly.
    {
        std::vector<CpuPrefillMember> mems(4, small_ring);
        mems[0].rhp = true;
        CHECK(!plan_group_cpu_prefill(cfg, mems.data(), 4).use_cpu);
    }

    // 6. GGUF + direct_gpu_join: works for solo GPU (nm == 1) and TP2 with peer_arb_on=true and staged ring.
    {
        CpuPrefillGroupCfg gcfg = cfg;
        gcfg.has_hred = false;
        gcfg.has_bflags = false;
        gcfg.peer_arb_on = true;
        gcfg.layer_exl3_ok = false;
        gcfg.layer_gguf_ok = true;
        gcfg.direct_gpu_join = true;

        CpuPrefillMember staged = small_ring;
        staged.has_stage = true;
        std::vector<CpuPrefillMember> tp1 = {staged};
        std::vector<CpuPrefillMember> tp2 = {staged, staged};
        CHECK(plan_group_cpu_prefill(gcfg, tp1.data(), 1).use_cpu);
        CHECK(plan_group_cpu_prefill(gcfg, tp2.data(), 2).use_cpu);

        // EXL3 with staged ring still declines even with direct_gpu_join.
        CpuPrefillGroupCfg ecfg = gcfg;
        ecfg.layer_gguf_ok = false;
        ecfg.layer_exl3_ok = true;
        CHECK(!plan_group_cpu_prefill(ecfg, tp2.data(), 2).use_cpu);
    }
}

static void test_gguf_flow_host_reducer_route() {
    // 4-member file-backed GGUF split with DS4_FLOW_TP=1, DS4_AR_HOST=4, DMA on, peer off:
    // HostReducer leaves G.arb.data and G.arb.sums null. BOTH values of DS4_FLOW_AR_DMA (0 and 1)
    // MUST select kChunkAllreduce so generic allreduce() can never dereference null G.arb.data!
    {
        FlowArConfig c_off;
        c_off.nm = 4;
        c_off.flow_ar_dma = false;   // DS4_FLOW_AR_DMA unset / 0
        c_off.dma = true;
        c_off.has_hred = true;
        c_off.peer_arb_on = false;
        c_off.has_arb_data = false;
        c_off.has_arb_sums = false;
        CHECK(choose_flow_ar_route(c_off) == FlowArRoute::kChunkAllreduce);

        FlowArConfig c_on = c_off;
        c_on.flow_ar_dma = true;     // DS4_FLOW_AR_DMA=1
        CHECK(choose_flow_ar_route(c_on) == FlowArRoute::kChunkAllreduce);
    }

    // Without host reducer (generic buffers allocated): DS4_FLOW_AR_DMA=0 uses generic allreduce,
    // DS4_FLOW_AR_DMA=1 with nm > 2 uses chunk_allreduce, nm == 2 stays generic.
    {
        FlowArConfig c_gen;
        c_gen.nm = 4;
        c_gen.flow_ar_dma = false;
        c_gen.dma = true;
        c_gen.has_hred = false;
        c_gen.peer_arb_on = false;
        c_gen.has_arb_data = true;
        c_gen.has_arb_sums = true;
        CHECK(choose_flow_ar_route(c_gen) == FlowArRoute::kGenericAllreduce);

        FlowArConfig c_dma = c_gen;
        c_dma.flow_ar_dma = true;
        CHECK(choose_flow_ar_route(c_dma) == FlowArRoute::kChunkAllreduce);

        FlowArConfig c_pair = c_dma;
        c_pair.nm = 2;
        c_pair.has_arb_sums = false;
        CHECK(choose_flow_ar_route(c_pair) == FlowArRoute::kGenericAllreduce);
    }
}

int main() {
    test_dma_staging_vs_zc_scratch();
    test_group_moe_slab_agreement();
    test_p2p_flag_ownership_and_safe_reset();
    test_group_cpu_prefill_unequal_rings();
    test_gguf_flow_host_reducer_route();
    std::printf("ds4_ar_plan_test: ok\n");
    return 0;
}
