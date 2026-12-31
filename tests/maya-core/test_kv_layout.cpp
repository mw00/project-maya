// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#include "gpu/q4a_common.h"
#include "q4_kv_state.h"
#include "q4_model.h"
#include "q4_dev_tiers.h"

#include <cstdio>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    constexpr uint64_t mb = 1ull << 20;
    q4_stream_pins pins{896 * mb};
    pins.reserve(384 * mb, 0);
    pins.reserve(320 * mb, 64 * mb);
    CHECK(pins.staging_limit() == 128 * mb);
    CHECK(q4_stream_pins::plain_experts(true, false, false, UINT64_MAX));
    CHECK(!q4_stream_pins::plain_experts(true, false, false, 896 * mb));
    CHECK(q4_stream_pins::dma_size(3 * mb, 300 * mb, pins.staging_limit()) == 126 * mb);
    pins.reserve(128 * mb, 0);  // all experts fit in VRAM, no staging needed
    CHECK(pins.staging_limit() == 0);
    try { pins.reserve(0, 1); return 1; } catch (const q4::error &) {}
    try { pins.reserve(UINT64_MAX, 1); return 1; } catch (const q4::error &) {}
    try { q4_stream_pins::dma_size(mb, mb, mb - 1); return 1; } catch (const q4::error &) {}

    using F = q4::kv_format;
    q4::hparams hp{};
    hp.n_layer = 2;
    hp.n_layer_all = 3;
    hp.head_dim = 256;
    hp.n_head_kv = {2, 2, 2};
    hp.is_recr = {true, false, false};
    hp.kpool = 4;
    hp.compress_ratios = {0, 4, 4};
    hp.indexer_head_size = 128;
    const q4::kv_config cfg{F::kvarn6, F::kvarn4, 128, 8};
    const auto l = q4_plan_kv(hp, 1, 2, true, cfg, 8192, 512);
    CHECK(l.page_cells == 256 && l.kv_type == q4a_kv_q8_0 && l.formats[1].fit_iters == 8);
    CHECK(l.k_off[0] == q4_none && l.k_off[1] == 0);
    CHECK(l.v_off[1] == 8 * (768 + 2048 * 6));
    CHECK(l.kp_off[1] == l.v_off[1] + 8 * (768 + 2048 * 4));
    CHECK(l.k_off[2] == l.kp_off[1] + 64 * 136 && l.page_bytes == l.k_off[2] + 2 * 512 * 272 + 64 * 136);
    CHECK(l.ring_cells == 1024 && l.ring_slot_bytes == 4 * 1024 * 2 * 256 * 2);
    CHECK(l.ring_k_off[2] == l.ring_slot_bytes / 2);
    CHECK(q4_plan_kv(hp, 1, 2, false, cfg, 384, 512).ring_cells == 512);

    const auto stream = q4_plan_kv(hp, 0, 2, true, cfg, 8192, 512, 4096);
    CHECK(l.vram_per_slot(32) == l.page_bytes * 32 + l.ring_slot_bytes);
    CHECK(stream.page_bytes == l.page_bytes && stream.ring_slot_bytes == l.ring_slot_bytes);
    CHECK(stream.clock_off[0] == q4_none && stream.clock_off[1] == 0);
    CHECK(stream.clock_off[2] == stream.clocks[1].bytes);
    CHECK(stream.clock_slot_bytes == stream.clocks[1].bytes + stream.clocks[2].bytes);
    CHECK(stream.vram_per_slot(32) == stream.clock_slot_bytes + l.ring_slot_bytes);
    CHECK(stream.vram_per_slot(32) < l.vram_per_slot(32));
    const auto trunk = q4_plan_kv(hp, 0, 2, false, cfg, 8192, 512, 4096);
    const auto draft = q4_plan_kv(hp, 2, 2, true, cfg, 8192, 512, 4096);
    CHECK(trunk.vram_per_slot(32) + draft.vram_per_slot(32) == stream.vram_per_slot(32));
    CHECK(draft.formats[2].k == F::q8 && draft.formats[2].v == F::q8);
    CHECK(stream.clocks[2].frame_bytes == 16 * 272 && stream.clocks[2].groups == 0);
    CHECK(q4::kv_saved_first(stream.formats[1], 383) == 128);
    CHECK(q4::kv_saved_first(stream.formats[2], 383) == 255);
    for (F k : {F::kvarn2, F::kvarn4, F::kvarn5, F::kvarn8}) {
        const auto plan = q4_plan_kv(hp, 1, 2, true, {k, k}, 8192, 512, 4096);
        const auto row = k <= F::kvarn4 ? 144u : 272u;
        const auto type = k <= F::kvarn4 ? F::q4_0 : F::q8;
        CHECK(plan.formats[1].k == k && plan.formats[1].v == k);
        CHECK(plan.formats[2].k == type && plan.formats[2].v == type);
        CHECK(plan.v_off[2] - plan.k_off[2] == 512 * row);
        CHECK(plan.kp_off[2] - plan.v_off[2] == 512 * row);
        CHECK(plan.clocks[2].frame_bytes == 16 * row && plan.clocks[2].groups == 0);
        CHECK(plan.ring_k_off[2] == q4_none && plan.ring_v_off[2] == q4_none);
        CHECK(q4::kv_saved_first(plan.formats[2], 127) == 127);
    }
    for (F v : {F::q8, F::q4_0}) {
        const auto mixed = q4_plan_kv(hp, 1, 2, true, {F::q8, v}, 8192, 512, 4097);
        CHECK(mixed.formats[2].k == F::q8 && mixed.formats[2].v == v);
        CHECK(mixed.clocks[1].capacity == 1025 && mixed.ring_slot_bytes == 0);
        CHECK(mixed.clocks[1].frame_bytes == 8 * (272 + (v == F::q8 ? 272 : 144)));
    }

    const int32_t tab[] = {0, 1, 3, 2};
    std::vector<uint8_t> pages(4 * l.page_bytes), ring(2 * l.ring_slot_bytes);
    q4a_kv a{};
    a.pages = pages.data();
    a.page_bytes = l.page_bytes;
    a.page_cells = l.page_cells;
    a.page_tab = tab;
    a.max_pages = 2;
    a.k_off = l.k_off[1];
    a.v_off = l.v_off[1];
    a.k_bits = q4::kvarn_bits(l.formats[1].k);
    a.v_bits = q4::kvarn_bits(l.formats[1].v);
    a.nkv = 2;
    a.hd = 256;
    a.ring = ring.data();
    a.ring_cells = l.ring_cells;
    a.ring_slot_bytes = l.ring_slot_bytes;
    a.ring_k_off = l.ring_k_off[1];
    a.ring_v_off = l.ring_v_off[1];
    a.tail = l.formats[1].tail;
    CHECK(q4a_kv_tile(a, 1, 511, 1, 1, true) + 8960 == a.pages + 2 * l.page_bytes + l.kp_off[1]);
    CHECK(q4a_kv_tile(a, 1, 128, 0, 0, false) == a.pages + 3 * l.page_bytes + l.v_off[1] / 2);
    CHECK(q4a_ring_row(a, 1, 2047, 1, true) + 256 ==
          reinterpret_cast<uint16_t *>(a.ring + l.ring_slot_bytes + l.ring_k_off[2]));
    for (int q = 0; q < 2048; ++q) {
        for (int c = 0; c <= q + 1; ++c) {
            CHECK(q4a_in_tail(a, q, c) == (c <= q && c >= cfg.tail_start(q)));
        }
    }

    const auto mixed = q4_plan_kv(hp, 0, 2, false, {F::q8, F::q4_0, 128}, 8192, 512);
    CHECK(mixed.v_off[1] == 512 * 272 && mixed.kp_off[1] == 512 * (272 + 144));
    a.k_bits = a.v_bits = 0;
    a.kv_type = mixed.kv_type;
    a.v_q4 = mixed.formats[1].v == F::q4_0;
    a.v_off = mixed.v_off[1];
    CHECK(q4a_v_row(a, 0, 255, 1) + 144 == a.pages + mixed.kp_off[1]);
    CHECK(q4a_k_row(a, 0, 255, 1) + 272 == a.pages + mixed.v_off[1]);
    CHECK(q4a_in_tail(a, 256, 129) && !q4a_in_tail(a, 256, 128));
    const auto old = q4_plan_kv(hp, 1, 2, false, q4a_kv_f16);
    CHECK(old.ring_slot_bytes == 0 && old.page_bytes == 2 * 512 * 512 + 64 * 256);
    std::puts("KV page, ring and tail checks passed");
    return 0;
}
