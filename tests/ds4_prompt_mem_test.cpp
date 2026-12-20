// tests/ds4_prompt_mem_test.cpp - the DeepSeek engine's prompt-path and memory rules (src/ds4/ds4_prompt_mem.hpp),
// each against the cases it was written for.  CPU only, no model.
#include "../src/ds4/ds4_prompt_mem.hpp"

#include <cstdio>

namespace d = maya::ds4;

static int fails = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);   \
            ++fails;                                                   \
        }                                                              \
    } while (0)

int main() {
    {   // switches: unset / empty -1, else 0 or 1
        CHECK(d::tri_of(nullptr) == -1 && d::tri_of("") == -1);
        CHECK(d::tri_of("0") == 0 && d::tri_of("1") == 1 && d::tri_of("2") == 1);
    }
    {   // the path by length: off unless asked, 96 by default, length:N moves it, never below one token
        CHECK(d::prompt_pick_length(nullptr) == 0);
        CHECK(d::prompt_pick_length("") == 0);
        CHECK(d::prompt_pick_length("adaptive") == 0);
        CHECK(d::prompt_pick_length("lengthy") == 0);
        CHECK(d::prompt_pick_length("length:") == 0);
        CHECK(d::prompt_pick_length("length") == 96);
        CHECK(d::prompt_pick_length("length:400") == 400);
        CHECK(d::prompt_pick_length("length:0") == 1 && d::prompt_pick_length("length:-5") == 1);
        const int m = d::prompt_pick_length("length");
        for (int rep = 0; rep < 3; ++rep) {   // (the same prompt, the same path, every time)
            CHECK(!d::prompt_by_length(2, m));
            CHECK(!d::prompt_by_length(28, m));
            CHECK(!d::prompt_by_length(95, m));
            CHECK(d::prompt_by_length(96, m));
            CHECK(d::prompt_by_length(8192, m));
        }
    }
    {   // the chunk fallback: halves in whole 16s down to 256, then windows (0)
        CHECK(d::chunk_fallback(16384) == 8192);
        CHECK(d::chunk_fallback(4096) == 2048);
        CHECK(d::chunk_fallback(1000) == 496);
        CHECK(d::chunk_fallback(512) == 256);
        CHECK(d::chunk_fallback(511) == 0 && d::chunk_fallback(256) == 0 && d::chunk_fallback(0) == 0);
        int c = 16384, tries = 0;
        while (c > 0) c = d::chunk_fallback(c), ++tries;
        CHECK(tries == 7);   // 8192 4096 2048 1024 512 256 0
    }
    {   // the staging ring: 64 MB a GB of the device's room, 400 to 1200 MB
        const double GB = 1e9;
        CHECK(d::staging_ring_mb(0.0) == 400 && d::staging_ring_mb(-5 * GB) == 400);
        CHECK(d::staging_ring_mb(4 * GB) == 400);
        CHECK(d::staging_ring_mb(6.25 * GB) == 400);
        CHECK(d::staging_ring_mb(10 * GB) == 640);
        CHECK(d::staging_ring_mb(18.75 * GB) == 1200);
        CHECK(d::staging_ring_mb(80 * GB) == 1200);
    }
    {   // the ring's slots by the link (#609): ~10 ms of it a batch, 1 to 400 MB's worth, at most 1/16 of the room
        const double GB = 1e9;
        const size_t v100 = 6912000, cmp = 10234000, l40s = 18800640;   // (an expert blob: 256-aligned stride)
        CHECK(d::ring_slots(0, v100, 0, 4) == 4 * (int) (((size_t) 400 << 20) / v100 / 4));   // (not measured: 400 MB)
        CHECK(d::ring_slots(11.5 * GB, v100, 22 * GB, 4) == 60);   // (PCIe 3 x16: the 400 MB ring, as before)
        CHECK(d::ring_slots(1.63 * GB, cmp, 50 * GB, 4) == 4);     // (Gen2 x4: one a batch)
        CHECK(d::ring_slots(6.2 * GB, cmp, 50 * GB, 4) == 4);      // (Gen2 x16: 1.65 ms an expert - one a batch, #609)
        CHECK(d::ring_slots(8.0 * GB, v100, 50 * GB, 4) == 44);    // (0.86 ms an expert: ~10 ms a batch, 11)
        CHECK(d::ring_slots(6.0 * GB, v100, 50 * GB, 4) == 4);     // (1.15 ms an expert: one a batch)
        const size_t x3full = 13312512;                              // (EXL3 2.9 bpw, a whole expert: 12.7 MB)
        CHECK(d::ring_slots(12.3 * GB, x3full, 28 * GB, 4) == 28);   // (1.03 ms on PCIe 3 x16: the link-sized batch, 7)
        CHECK(d::ring_slots(7.9 * GB, x3full, 28 * GB, 4) == 4);     // (under 8 GB/s: one a batch, as before)
        CHECK(d::ring_slots(12.3 * GB, x3full, 28 * GB, 4, 1e300) == 4);   // (MAYA_DS4_RING_FAST_LINK=0: one a batch)
        {   // #1143: 6.4 MB experts on links that read 6.4-6.8 GB/s from one start to the next: one answer for all of them
            const size_t x3 = 6400000;
            for (double g = 6.45; g <= 6.81; g += 0.1) CHECK(d::ring_slots(g * GB, x3, 28 * GB, 4) == 40);
            CHECK(d::ring_slots(5.6 * GB, x3, 28 * GB, 4) == 4);   // (1.14 ms an expert: still one a batch)
        }
        CHECK(d::ring_slots(25 * GB, l40s, 30 * GB, 4) == 20);     // (PCIe 4 x16, big blobs: 400 MB, as before)
        CHECK(d::ring_slots(11.5 * GB, v100, 1 * GB, 4) == 8);     // (1 GB of room: 62 MB, 2 a batch)
        CHECK(d::ring_slots(11.5 * GB, v100, 0.01 * GB, 4) == 4);  // (at least one a batch)
        CHECK(d::ring_slots(11.5 * GB, 0, 0, 4) == 4);
    }
    {   // --mmap-experts auto beside an integrated GPU: none, unless DS4_COPY_ALL=1 (and they fit); =0 never
        const double GB = 1e9, spare = 8.0 * (1ull << 30);
        CHECK(d::copy_all_auto(100 * GB, 200 * GB, spare, false, -1));
        CHECK(!d::copy_all_auto(195 * GB, 200 * GB, spare, false, -1));   // (fits, but not with the spare)
        CHECK(!d::copy_all_auto(100 * GB, 200 * GB, spare, true, -1));
        CHECK(d::copy_all_auto(100 * GB, 200 * GB, spare, true, 1));
        CHECK(!d::copy_all_auto(195 * GB, 200 * GB, spare, true, 1));
        CHECK(!d::copy_all_auto(100 * GB, 200 * GB, spare, false, 0));
        CHECK(!d::copy_all_auto(100 * GB, 200 * GB, spare, true, 0));
    }
    {   // --mmap-experts auto, a part: when not all fit with the spare and the RAM holds at least part_min of them
        const double GB = 1e9, spare = 8.0 * (1ull << 30), m = d::kAutoPartMin;
        CHECK(d::copy_part_auto(116.9 * GB, 111.3 * GB, spare, m, false, -1));    // (#1075: 128 GB, one R9700)
        CHECK(d::copy_part_auto(116.9 * GB, 120.0 * GB, spare, m, false, -1));    // (fits, but not with the spare)
        CHECK(!d::copy_part_auto(116.9 * GB, 130.0 * GB, spare, m, false, -1));   // (all of them: copy_all_auto's)
        CHECK(!d::copy_part_auto(116.9 * GB, 50.0 * GB, spare, m, false, -1));    // (64 GB: a small part, none)
        CHECK(!d::copy_part_auto(116.9 * GB, 20.0 * GB, spare, m, false, -1));    // (32 GB)
        CHECK(!d::copy_part_auto(116.9 * GB, 111.3 * GB, spare, m, true, -1));    // (integrated GPU)
        CHECK(d::copy_part_auto(116.9 * GB, 111.3 * GB, spare, m, true, 1));
        CHECK(!d::copy_part_auto(116.9 * GB, 111.3 * GB, spare, m, false, 0));
        CHECK(!d::copy_part_auto(116.9 * GB, 111.3 * GB, spare, 1.01, false, -1));   // (above 1: never a part)
        CHECK(!d::copy_part_auto(116.9 * GB, 120.0 * GB, spare, 1.01, false, -1));   // (above 1 even when can > all)
        CHECK(d::copy_part_auto(116.9 * GB, 50.0 * GB, spare, 0.4, false, -1));
        CHECK(!d::copy_part_auto(0, 50.0 * GB, spare, m, false, -1));
        CHECK(!d::copy_part_auto(116.9 * GB, 0.0, spare, 0.0, false, -1));
        CHECK(d::copy_part_min(nullptr) == m);
        CHECK(d::copy_part_min("") == m);
        CHECK(d::copy_part_min("abc") == m);
        CHECK(d::copy_part_min("0.5x") == m);
        CHECK(d::copy_part_min("-0.1") == m);
        CHECK(d::copy_part_min("nan") == m);
        CHECK(d::copy_part_min("0") == 0.0);
        CHECK(d::copy_part_min("0.85") == 0.85);
        CHECK(d::copy_part_min("1.01") == 1.01);
    }
    {   // the huge-page arena: unset -> only when reserved-free + on-demand holds every copy; 0 / 1 force it
        const uint64_t GiB = 1ull << 30, page = 2ull << 20, need = 150 * GiB;
        struct Pool {   // (the two kinds of pool, as maya::platform::HugePool counts them)
            uint64_t reserved_free = 0, on_demand = 0;
            uint64_t total() const { return reserved_free + on_demand; }
        };
        const Pool none{}, reserved{160 * GiB, 0}, demand{0, 160 * GiB}, mixed{60 * GiB, 100 * GiB};
        CHECK(!d::copy_hugetlb_on(-1, none.total(), need));   // (no pool: the ordinary arena, as before)
        CHECK(!d::copy_hugetlb_on(-1, need - page, need));   // (one page short)
        CHECK(d::copy_hugetlb_on(-1, need, need));
        CHECK(d::copy_hugetlb_on(-1, reserved.total(), need));
        CHECK(d::copy_hugetlb_on(-1, demand.total(), need));
        CHECK(d::copy_hugetlb_on(-1, mixed.total(), need));
        CHECK(!d::copy_hugetlb_on(-1, demand.total(), 0));   // (no copies)
        CHECK(!d::copy_hugetlb_on(0, reserved.total(), need));
        CHECK(!d::copy_hugetlb_on(0, demand.total(), need));
        CHECK(!d::copy_hugetlb_on(0, mixed.total(), need));
        CHECK(d::copy_hugetlb_on(1, none.total(), need));
        CHECK(d::copy_hugetlb_on(1, need - page, need));
        const uint64_t room = 200 * GiB;
        CHECK(room + d::copy_room_extra(d::copy_hugetlb_on(-1, none.total(), need), none.reserved_free) == room);
        CHECK(room + d::copy_room_extra(d::copy_hugetlb_on(-1, demand.total(), need), demand.reserved_free) == room);
        CHECK(room + d::copy_room_extra(d::copy_hugetlb_on(-1, reserved.total(), need), reserved.reserved_free) ==
              room + reserved.reserved_free);
        CHECK(room + d::copy_room_extra(d::copy_hugetlb_on(-1, mixed.total(), need), mixed.reserved_free) ==
              room + mixed.reserved_free);
        CHECK(d::copy_room_extra(false, reserved.reserved_free) == 0);
        CHECK(d::round_up(1, page) == page && d::round_up(page, page) == page);
        CHECK(d::round_up(page + 1, page) == 2 * page && d::round_up(0, page) == 0);
    }
    {   // an integrated GPU's room: MemAvailable less the headroom when larger, the driver's figure otherwise, at most
        // the device's total
        const uint64_t GiB = 1ull << 30, head = 6 * GiB, tot = 120 * GiB, unknown = ~uint64_t{0};
        CHECK(d::uma_free(55 * GiB, tot, 115 * GiB, head) == 109 * GiB);
        CHECK(d::uma_free(55 * GiB, tot, 60 * GiB, head) == 55 * GiB);
        CHECK(d::uma_free(55 * GiB, tot, unknown, head) == 55 * GiB);      // (MemAvailable not known)
        CHECK(d::uma_free(55 * GiB, tot, 5 * GiB, head) == 55 * GiB);      // (less than the headroom)
        CHECK(d::uma_free(55 * GiB, 100 * GiB, 200 * GiB, head) == 100 * GiB);
    }
    {   // Linux AMD APU unified-memory headroom and cap: never promise more than MemAvailable - headroom
        const uint64_t GiB = 1ull << 30, unknown = ~uint64_t{0};
        CHECK(d::uma_headroom(64 * GiB) == 8 * GiB);        // (floor: 8 GiB on 64 GB)
        CHECK(d::uma_headroom(128 * GiB) == 128 * GiB / 10);
        CHECK(d::uma_headroom(192 * GiB) == 192 * GiB / 10);
        CHECK(d::uma_headroom(unknown) == 8 * GiB);
        CHECK(d::uma_headroom(192 * GiB, 0.0) == 0);        // (explicit 0 headroom)
        CHECK(d::uma_headroom(192 * GiB, 16.0) == 16 * GiB);
        const uint64_t h192 = d::uma_headroom(192 * GiB);
        // driver reports 176 GiB GTT free, but MemAvailable is 148 GiB (desktop/tmpfs/pinned): cap to 148 - 19.2
        CHECK(d::uma_cap_free(176 * GiB, 148 * GiB, h192) == 148 * GiB - h192);
        // driver reports less than MemAvailable - headroom (GTT limit or existing GPU use): keep driver figure
        CHECK(d::uma_cap_free(60 * GiB, 148 * GiB, h192) == 60 * GiB);
        // MemAvailable below headroom -> 0 (never underflow)
        CHECK(d::uma_cap_free(176 * GiB, 10 * GiB, h192) == 0);
        // MemAvailable unknown -> driver figure unchanged
        CHECK(d::uma_cap_free(176 * GiB, unknown, h192) == 176 * GiB);
    }
    {   // mid-load expert arena fallback: shrinks strictly below planned_slots to what fits beside reserve
        const uint64_t MiB = 1ull << 20;
        const size_t unit = 6750000;   // (~6.44 MiB per expert, Maya-XS)
        CHECK(d::shrink_slots_to_fit(384, unit, 1068 * MiB, 1024 * MiB) == (int) ((44 * MiB) / unit));
        CHECK(d::shrink_slots_to_fit(384, unit, 900 * MiB, 1024 * MiB) == 0);     // (below reserve -> CPU lane)
        CHECK(d::shrink_slots_to_fit(384, unit, 4000 * MiB, 1024 * MiB) == 192);  // (fragmentation -> halve)
        CHECK(d::shrink_slots_to_fit(1, unit, 4000 * MiB, 1024 * MiB) == 0);      // (1 slot fails -> 0)
        CHECK(d::shrink_slots_to_fit(0, unit, 4000 * MiB, 1024 * MiB) == 0);
        CHECK(d::shrink_slots_to_fit(384, 0, 4000 * MiB, 1024 * MiB) == 0);
    }
    {   // #794: the pin took a GPU's room - near empty after it, or its free read failed after a good one
        CHECK(d::pin_took_vram(1412, 0, 256));       // (the reports: ~1.4 GB free without the pin, 0 with it)
        CHECK(d::pin_took_vram(1412, -1, 256));      // (the read failed after the pin)
        CHECK(d::pin_took_vram(256, 255, 256));
        CHECK(!d::pin_took_vram(1412, 1400, 256));   // (a few MiB less: not the failure)
        CHECK(!d::pin_took_vram(1412, 300, 256));
        CHECK(!d::pin_took_vram(200, 0, 256));       // (already near empty before: not the pin's doing)
        CHECK(!d::pin_took_vram(-1, 0, 256));        // (nothing to compare with)
        CHECK(!d::pin_took_vram(1412, 0, 0));        // (the check off)
    }
    {   // (v1.2.18) a Linux AMD APU's cap: only the shared part held to MemAvailable less headroom
        const uint64_t GiB = 1ull << 30, unknown = ~uint64_t{0};
        // the report: a 96 GiB BIOS carve-out, about 32 GiB left as system RAM, MemAvailable about 25 GiB: the budget
        // stays what v1.2.16 gave (the driver's free), not MemAvailable less headroom (~17 GiB, v1.2.17's cut)
        const uint64_t head_r = d::uma_headroom(32 * GiB);                       // (8 GiB: max(8, 10%))
        CHECK(head_r == 8 * GiB);
        CHECK(d::uma_cap_free_dedicated(95 * GiB, 25 * GiB, head_r, true, 96 * GiB, 1 * GiB) == 95 * GiB);
        CHECK(d::uma_cap_free(95 * GiB, 25 * GiB, head_r) == 17 * GiB);          // (the old rule's cut, for the record)
        CHECK(!d::uma_mostly_shared(true, 96 * GiB, 96 * GiB));                  // (dedicated: not the shared kind)
        // Sun: a 0.5 GiB carve-out, HIP's GTT limit 176 GiB free of 189, MemAvailable 165 GiB: capped as v1.2.17
        const uint64_t head_s = d::uma_headroom(188 * GiB);
        const uint64_t half = GiB / 2;
        CHECK(d::uma_cap_free_dedicated(176 * GiB, 165 * GiB, head_s, true, half, half / 4) ==
              std::min<uint64_t>(176 * GiB, (half - half / 4) + (165 * GiB - head_s)));
        CHECK(d::uma_cap_free_dedicated(176 * GiB, 165 * GiB, head_s, true, half, half / 4) < 160 * GiB);
        CHECK(d::uma_mostly_shared(true, half, 189 * GiB));
        // sysfs unreadable: no cap at all (v1.2.16's figures), and not treated as the shared kind
        CHECK(d::uma_cap_free_dedicated(176 * GiB, 20 * GiB, head_s, false, 0, 0) == 176 * GiB);
        CHECK(!d::uma_mostly_shared(false, 0, 189 * GiB));
        // MemAvailable unknown: the driver's figure
        CHECK(d::uma_cap_free_dedicated(176 * GiB, unknown, head_s, true, half, 0) == 176 * GiB);
        // a full carve-out and no room: what the carve-out has free, never more than the driver says
        CHECK(d::uma_cap_free_dedicated(10 * GiB, 4 * GiB, 8 * GiB, true, 96 * GiB, 90 * GiB) == 6 * GiB);
        CHECK(d::uma_cap_free_dedicated(3 * GiB, 4 * GiB, 8 * GiB, true, 96 * GiB, 90 * GiB) == 3 * GiB);
    }
    {   // #918, #1774: copied-expert pin default off on Windows + NVIDIA + >1 GPU; explicit env overrides everywhere
        using B = d::CopyPinBackend;
        using R = d::CopyPinReason;
        // Default (unset / empty): only Windows + NVIDIA + multi-GPU turns the pin off
        for (const char* unset : {static_cast<const char*>(nullptr), ""}) {
            auto r = d::copy_pin_decision(true, B::Nvidia, 2, unset);
            CHECK(!r.pin && r.reason == R::DefaultOffWinMulti && d::copy_pin_skip_line(r) != nullptr);
            r = d::copy_pin_decision(true, B::Nvidia, 4, unset);
            CHECK(!r.pin && r.reason == R::DefaultOffWinMulti);
            // Single-GPU Windows NVIDIA stays on
            r = d::copy_pin_decision(true, B::Nvidia, 1, unset);
            CHECK(r.pin && r.reason == R::DefaultOn && d::copy_pin_skip_line(r) == nullptr);
            // Windows AMD and Intel stay on even with multiple GPUs
            r = d::copy_pin_decision(true, B::Amd, 2, unset);
            CHECK(r.pin && r.reason == R::DefaultOn);
            r = d::copy_pin_decision(true, B::Intel, 2, unset);
            CHECK(r.pin && r.reason == R::DefaultOn);
            // Linux stays on across all backends and GPU counts
            for (B be : {B::Nvidia, B::Amd, B::Intel}) {
                for (int ng : {1, 2, 4, 8}) {
                    r = d::copy_pin_decision(false, be, ng, unset);
                    CHECK(r.pin && r.reason == R::DefaultOn && d::copy_pin_skip_line(r) == nullptr);
                }
            }
        }
        // Explicit DS4_COPY_PIN=1 forces pin ON everywhere, including Windows multi-GPU NVIDIA
        for (bool win : {false, true}) {
            for (B be : {B::Nvidia, B::Amd, B::Intel}) {
                for (int ng : {1, 2, 4}) {
                    auto on = d::copy_pin_decision(win, be, ng, "1");
                    CHECK(on.pin && on.reason == R::EnvOn && d::copy_pin_skip_line(on) == nullptr);
                    auto off = d::copy_pin_decision(win, be, ng, "0");
                    CHECK(!off.pin && off.reason == R::EnvOff && d::copy_pin_skip_line(off) != nullptr);
                }
            }
        }
    }
    {   // UMA / post-VRAM warm_bytes clamping and page-cache expert residency reporting
        const uint64_t GiB = 1ull << 30, unknown = ~uint64_t{0};
        // 128 GiB Strix Halo (shared UMA): pre-place_experts warm_bytes was 40.5 GiB, but after allocating ~99 GiB of
        // GTT VRAM only 15 GiB of MemAvailable remains beside an 8 GiB margin -> warm_bytes clamps to 7 GiB.
        CHECK(d::clamp_warm_bytes(41 * GiB, 15 * GiB, 8 * GiB, 41 * GiB) == 7 * GiB);
        // If post-VRAM MemAvailable is at or below the margin, warm_bytes clamps to 0 (never negative / wrap).
        CHECK(d::clamp_warm_bytes(41 * GiB, 6 * GiB, 8 * GiB, 41 * GiB) == 0);
        // Discrete GPU with plenty of RAM: bounded only by actual non-VRAM expert need.
        CHECK(d::clamp_warm_bytes(60 * GiB, 150 * GiB, 8 * GiB, 40 * GiB) == 40 * GiB);
        // Unknown avail (~0): preserves min(warm_bytes, need).
        CHECK(d::clamp_warm_bytes(50 * GiB, unknown, 8 * GiB, 40 * GiB) == 40 * GiB);
        // Page-cache expert count: Linux measured mincore takes precedence and clamps to [0, cpu_experts].
        const double blob = 9.13 * 1048576.0;   // ~9.13 MiB/expert (DeepSeek)
        CHECK(d::page_cache_ram_experts(4492, blob, 40 * GiB, 10 * GiB, 920) == 920);
        CHECK(d::page_cache_ram_experts(4492, blob, 40 * GiB, 10 * GiB, 9999) == 4492);
        CHECK(d::page_cache_ram_experts(4492, blob, 40 * GiB, 10 * GiB, 0) == 0);
        // Windows / fallback (measured_resident < 0): capped by min(warm_bytes, avail_now).
        const int win_n = d::page_cache_ram_experts(4492, blob, 40 * GiB, 7 * GiB, -1);
        CHECK(win_n > 750 && win_n < 850);
        // When warm_bytes was already re-clamped to 7 GiB and 12 GiB is free, uses warm_bytes.
        const int win_n2 = d::page_cache_ram_experts(4492, blob, 7 * GiB, 12 * GiB, -1);
        CHECK(win_n2 == win_n);
        // Unknown avail (~0) falls back to warm_bytes; zero cpu_experts or blob returns 0.
        CHECK(d::page_cache_ram_experts(0, blob, 7 * GiB, 12 * GiB, -1) == 0);
        CHECK(d::page_cache_ram_experts(4492, 0.0, 7 * GiB, 12 * GiB, -1) == 0);
    }
    {   // #1815: GGUF uneven TP member slices must be multiples of kGgufExpertTile (BN = 64 in mx_geometry)
        int bad = -1;
        // MXFP4 / IQ4_NL (blk = 32) on DeepSeek n_ff = 2304:
        // --tp 8 gives n_ff = 288 (4.5 tiles of 64) -> rejected, bad_slice = 288
        CHECK(!d::gguf_tp_splitb_ok(2304, 32, 8, &bad) && bad == 288);
        // --tp 5 gives 480 / 448 and --tp 7 gives 352 / 320 -> rejected on the unaligned slice
        CHECK(!d::gguf_tp_splitb_ok(2304, 32, 5, &bad) && bad == 480);
        CHECK(!d::gguf_tp_splitb_ok(2304, 32, 7, &bad) && bad == 352);
        // --tp 2 (1152), 3 (768), 4 (576), 6 (384), 9 (256) are all multiples of 64 -> accepted
        for (int w : {1, 2, 3, 4, 6, 9}) CHECK(d::gguf_tp_splitb_ok(2304, 32, w, &bad) && bad == 0);
        // 256-value expert types (Maya-XS/S/M, IQ1..Q4_K): every whole block is already a multiple of 64
        for (int w = 1; w <= 9; ++w) CHECK(d::gguf_tp_splitb_ok(2304, 256, w, &bad) && bad == 0);
        CHECK(!d::gguf_tp_splitb_ok(2304, 256, 10, &bad) && bad == 0);   // (fewer blocks than members)
        // Fallback width simulation for --tp 8 with heads=64, o_groups=8:
        // even mode (default): drops to 2 (1152 % 128 == 0); uneven mode: drops to 4 (576 % 64 == 0)
        int tp_even = 8;
        while (tp_even > 1 && (!d::gguf_tp_ff_fits(2304, 32, tp_even, false) || 64 % tp_even != 0 || 8 % tp_even != 0))
            --tp_even;
        CHECK(tp_even == 2);
        int tp_uneven = 8;
        while (tp_uneven > 1 && (!d::gguf_tp_ff_fits(2304, 32, tp_uneven, true) || 64 % tp_uneven != 0 || 8 % tp_uneven != 0))
            --tp_uneven;
        CHECK(tp_uneven == 4);
        // DS4_TP_SHARES: catches unaligned member slices and accepts valid 64-aligned ones
        const int s_bad8[8] = {1, 1, 1, 1, 1, 1, 1, 1};           // 288 each -> invalid
        CHECK(!d::gguf_tp_shares_ok(2304, 32, s_bad8, 8, &bad) && bad == 288);
        const int s_ok8[8] = {5, 5, 5, 5, 4, 4, 4, 4};            // 320 / 256 -> valid (sum 36, unit 64)
        CHECK(d::gguf_tp_shares_ok(2304, 32, s_ok8, 8, &bad) && bad == 0);
        const int s_bad2[2] = {5, 3};                             // 1440 / 864 -> invalid (sum 8, unit 288)
        CHECK(!d::gguf_tp_shares_ok(2304, 32, s_bad2, 2, &bad) && bad == 1440);
        const int s_ok2[2] = {3, 1};                              // 1728 / 576 -> valid (sum 4, unit 576)
        CHECK(d::gguf_tp_shares_ok(2304, 32, s_ok2, 2, &bad) && bad == 0);
        const int s_zero[2] = {2, 0};                             // non-positive weight -> invalid (bad = 0)
        CHECK(!d::gguf_tp_shares_ok(2304, 32, s_zero, 2, &bad) && bad == 0);
        // With explicit 8-way DS4_TP_SHARES present, width 8 passes the top-level ff check so the shares validator runs
        CHECK(d::gguf_tp_ff_fits(2304, 32, 8, true, true));
    }
    if (fails == 0) std::printf("ds4 prompt / memory rules: ok\n");
    return fails == 0 ? 0 : 1;
}
