// Unit tests for nemochonk unified-memory (UMA / APU) budgeting and anti-double-counting.
// Tests synthetic hardware layouts (small carve-out GTT APU, large BIOS carve-out APU,
// tight-RAM APU, mixed APU + discrete GPU, pure discrete GPU, overrides).

#include "nc_uma_plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint64_t GiB = 1ull << 30;

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void test_small_carveout_halo_fits_whole() {
    // Small carve-out APU (0.5 GiB dedicated + 176 GiB GTT) on 187 GiB RAM, 182 GiB avail.
    nc::uma_dev_mem dev;
    dev.integrated   = true;
    dev.vram_known   = true;
    dev.driver_free  = 176 * GiB;
    dev.driver_total = 176 * GiB;
    dev.vram_total   = 512ull << 20;  // 0.5 GiB
    dev.vram_used    = 160ull << 20;  // ~0.16 GiB used

    const uint64_t ram_total = 187 * GiB;
    const uint64_t ram_avail = 182 * GiB;
    const nc::uma_dev_plan p = nc::uma_plan_device(dev, ram_total, ram_avail);

    check(p.integrated, "halo: integrated");
    check(p.shares_ram, "halo: mostly shared");
    // headroom = max(8 GiB, 18.7 GiB) = 18.7 GiB -> room ~= 163.3 GiB -> eff_free ~= 163.6 GiB (< 176 GiB)
    const uint64_t head = nc::uma_headroom_bytes(ram_total);
    check(head == ram_total / 10, "halo: 10% headroom");
    const uint64_t expected_free = (dev.vram_total - dev.vram_used) + (ram_avail - head);
    check(p.effective_free == expected_free, "halo: capped to dedicated_free + (ram_avail - headroom)");
    check(p.effective_free > 160 * GiB && p.effective_free < 170 * GiB, "halo: effective_free in expected range");

    // Model planned at 62 GiB on Halo -> remaining host RAM budget must subtract ~61.66 GiB (no double count).
    const uint64_t planned = 62 * GiB;
    const uint64_t ram_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p}, {planned});
    const uint64_t shared_planned = planned - p.dedicated_free;
    check(ram_budget == (ram_avail - head) - shared_planned, "halo: no double counting with host RAM");
    check(planned + ram_budget + head <= ram_avail + p.dedicated_free + 1024, "halo: total <= physical memory");
}

void test_tight_uma_no_oom_double_count() {
    // 64 GiB shared-RAM APU with 60 GiB avail, trying to run a 60 GiB model.
    nc::uma_dev_mem dev;
    dev.integrated   = true;
    dev.vram_known   = true;
    dev.driver_free  = 58 * GiB;
    dev.driver_total = 58 * GiB;
    dev.vram_total   = 512ull << 20;
    dev.vram_used    = 128ull << 20;

    const uint64_t ram_total = 64 * GiB;
    const uint64_t ram_avail = 60 * GiB;
    const nc::uma_dev_plan p = nc::uma_plan_device(dev, ram_total, ram_avail);
    const uint64_t head = nc::uma_headroom_bytes(ram_total);
    check(head == 8 * GiB, "64 GiB box: 8 GiB floor headroom");
    // Device takes full effective_free (~52.375 GiB) -> host RAM budget for spill must be 0 (NOT 48 GiB!).
    const uint64_t ram_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p}, {p.effective_free});
    check(ram_budget == 0, "tight UMA: host RAM budget is 0 when APU already uses full shared RAM pool");
}

void test_large_bios_carveout_preserved() {
    // 96 GiB BIOS carve-out + 32 GiB system RAM (28 GiB avail).
    nc::uma_dev_mem dev;
    dev.integrated   = true;
    dev.vram_known   = true;
    dev.driver_free  = 95 * GiB;
    dev.driver_total = 96 * GiB;
    dev.vram_total   = 96 * GiB;
    dev.vram_used    = 1 * GiB;

    const uint64_t ram_total = 32 * GiB;
    const uint64_t ram_avail = 28 * GiB;
    const nc::uma_dev_plan p = nc::uma_plan_device(dev, ram_total, ram_avail);
    check(!p.shares_ram, "96 GiB carve-out: not mostly shared");
    check(p.effective_free == 95 * GiB, "96 GiB carve-out: keeps full 95 GiB free");
    check(p.dedicated_free == 95 * GiB, "96 GiB carve-out: dedicated_free == 95 GiB");

    // Because carve-out is separate from system RAM, host RAM keeps its full budget for overflow.
    const uint64_t ram_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p}, {95 * GiB});
    const uint64_t expected_discrete = ram_avail - std::max<uint64_t>(4 * GiB, ram_avail / 5);
    check(ram_budget == expected_discrete, "96 GiB carve-out: host RAM stays available");
}

void test_mixed_apu_plus_discrete_gpu() {
    // Mixed box: GPU0 = discrete 24 GiB, GPU1 = shared-RAM APU (0.5 GiB carve-out + 120 GiB GTT on 128 GiB RAM).
    nc::uma_dev_mem dgpu;
    dgpu.integrated   = false;
    dgpu.driver_free  = 23 * GiB;
    dgpu.driver_total = 24 * GiB;

    nc::uma_dev_mem apu;
    apu.integrated   = true;
    apu.vram_known   = true;
    apu.driver_free  = 120 * GiB;
    apu.driver_total = 120 * GiB;
    apu.vram_total   = 512ull << 20;
    apu.vram_used    = 128ull << 20;

    const uint64_t ram_total = 128 * GiB;
    const uint64_t ram_avail = 120 * GiB;
    const nc::uma_dev_plan p0 = nc::uma_plan_device(dgpu, ram_total, ram_avail);
    const nc::uma_dev_plan p1 = nc::uma_plan_device(apu, ram_total, ram_avail);

    check(!p0.shares_ram && p0.effective_free == 23 * GiB, "mixed: discrete GPU untouched");
    check(p1.shares_ram, "mixed: APU marked shared");

    // GPU0 plans 22 GiB (in GDDR6, NOT RAM), GPU1 plans 50 GiB (in shared RAM).
    const uint64_t head = nc::uma_headroom_bytes(ram_total);
    const uint64_t ram_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p0, p1}, {22 * GiB, 50 * GiB});
    const uint64_t expected = (ram_avail - head) - (50 * GiB - p1.dedicated_free);
    check(ram_budget == expected, "mixed: discrete GPU does not shrink host RAM, APU shared usage does");
}

void test_pure_discrete_unchanged() {
    nc::uma_dev_mem d0;
    d0.integrated   = false;
    d0.driver_free  = 23 * GiB;
    d0.driver_total = 24 * GiB;

    const uint64_t ram_total = 64 * GiB;
    const uint64_t ram_avail = 50 * GiB;
    const nc::uma_dev_plan p0 = nc::uma_plan_device(d0, ram_total, ram_avail);
    const uint64_t ram_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p0}, {22 * GiB});
    check(ram_budget == 40 * GiB, "pure discrete: keeps classic ram_avail - max(4G, ram_avail/5)");

    // Explicit --ram-gb always wins.
    check(nc::uma_host_ram_budget(ram_total, ram_avail, {p0}, {22 * GiB}, 12) == 12 * GiB,
          "explicit --ram-gb override wins");
}

void test_unknown_sysfs_container_vs_windows() {
    // Linux container without sysfs: assume_shared_if_unknown = true -> caps safely and prevents double count.
    nc::uma_dev_mem linux_no_sysfs;
    linux_no_sysfs.integrated               = true;
    linux_no_sysfs.vram_known               = false;
    linux_no_sysfs.assume_shared_if_unknown = true;
    linux_no_sysfs.driver_free              = 120 * GiB;
    linux_no_sysfs.driver_total             = 120 * GiB;

    const nc::uma_dev_plan pl = nc::uma_plan_device(linux_no_sysfs, 128 * GiB, 100 * GiB);
    check(pl.shares_ram, "linux no-sysfs APU: shares_ram");
    check(pl.effective_free == 100 * GiB - nc::uma_headroom_bytes(128 * GiB),
          "linux no-sysfs APU: capped to ram_avail - headroom");

    // Windows without sysfs: assume_shared_if_unknown = false -> does not crush a BIOS carve-out.
    nc::uma_dev_mem win_no_sysfs = linux_no_sysfs;
    win_no_sysfs.assume_shared_if_unknown = false;
    const nc::uma_dev_plan pw = nc::uma_plan_device(win_no_sysfs, 32 * GiB, 24 * GiB);
    check(pw.effective_free == 120 * GiB, "windows unknown carve-out: preserves driver_free");
}

void test_pin_limit_unpinned_cpu_moe_vs_pinned() {
    // Issue #1865: discrete 24 GiB GPU on 64 GiB RAM (50 GiB avail).
    // uma_host_ram_budget reserves 20% (10 GiB) -> 40 GiB budget.
    // On Windows HIP, host_pin_limit_bytes() = min(64/2, avail_pf) - 2 GiB = 30 GiB.
    nc::uma_dev_mem d0;
    d0.integrated   = false;
    d0.driver_free  = 23 * GiB;
    d0.driver_total = 24 * GiB;

    const uint64_t ram_total    = 64 * GiB;
    const uint64_t ram_avail    = 50 * GiB;
    const uint64_t pin_limit    = 30 * GiB;  // Windows HIP half-RAM - 2 GiB or Linux TTM pages_limit
    const uint64_t commit_limit = 58 * GiB;  // Normal Windows commit headroom (RAM + pagefile)
    const nc::uma_dev_plan p0   = nc::uma_plan_device(d0, ram_total, ram_avail);
    const uint64_t base_budget  = nc::uma_host_ram_budget(ram_total, ram_avail, {p0}, {22 * GiB});
    check(base_budget == 40 * GiB, "issue #1865: base budget keeps 20% OS headroom (40 GiB)");

    // All MoE layers use plain unpinned CPU-MoE -> pin limit skipped, full 40 GiB kept.
    check(nc::apply_host_ram_caps(base_budget, -1, /*ram_experts_unpinned=*/true, pin_limit, commit_limit) == 40 * GiB,
          "issue #1865: unpinned CPU-MoE skips half-RAM pin limit");

    // Any MoE layer uses pinned cudaHostAlloc (TP, mixed helper, MAYA_NC_CPU_MOE=0, or unsupported dims) -> capped.
    check(nc::apply_host_ram_caps(base_budget, -1, /*ram_experts_unpinned=*/false, pin_limit, commit_limit) == 30 * GiB,
          "issue #1865: pinned RAM experts keep pin limit");

    // Tight Windows commit limit (e.g. pagefile disabled) still bounds unpinned CPU-MoE safely.
    check(nc::apply_host_ram_caps(base_budget, -1, /*ram_experts_unpinned=*/true, pin_limit, 34 * GiB) == 34 * GiB,
          "issue #1865: unpinned CPU-MoE still respects commit headroom");

    // Linux HIP (no Windows commit limit, ~0ull) with TTM pages_limit: unpinned skips TTM pin cap, pinned keeps it.
    check(nc::apply_host_ram_caps(base_budget, -1, /*ram_experts_unpinned=*/true, pin_limit) == 40 * GiB,
          "issue #1865: Linux HIP unpinned CPU-MoE skips TTM pin limit");
    check(nc::apply_host_ram_caps(base_budget, -1, /*ram_experts_unpinned=*/false, pin_limit) == 30 * GiB,
          "issue #1865: Linux HIP pinned RAM keeps TTM pin limit");

    // Explicit --ram-gb override always bypasses automatic pin/commit caps.
    const uint64_t ovr_budget = nc::uma_host_ram_budget(ram_total, ram_avail, {p0}, {22 * GiB}, 45);
    check(nc::apply_host_ram_caps(ovr_budget, 45, /*ram_experts_unpinned=*/false, pin_limit, 34 * GiB) == 45 * GiB,
          "issue #1865: explicit --ram-gb bypasses automatic caps");

    // CPU-MoE dimension gate matches MXFP4 (% 32) and IQ (% 256) requirements.
    check(nc::cpu_moe_dims_supported(1024, 2048, false), "cpu_moe_dims: MXFP4 1024x2048 supported");
    check(nc::cpu_moe_dims_supported(32, 32, false), "cpu_moe_dims: MXFP4 32x32 supported");
    check(!nc::cpu_moe_dims_supported(48, 32, false), "cpu_moe_dims: MXFP4 non-multiple of 32 rejected");
    check(!nc::cpu_moe_dims_supported(0, 32, false), "cpu_moe_dims: L=0 rejected");
    check(!nc::cpu_moe_dims_supported(32, -32, false), "cpu_moe_dims: negative Fx rejected");
    check(nc::cpu_moe_dims_supported(1024, 2048, true), "cpu_moe_dims: IQ 1024x2048 supported");
    check(nc::cpu_moe_dims_supported(256, 256, true), "cpu_moe_dims: IQ 256x256 supported");
    check(!nc::cpu_moe_dims_supported(128, 256, true), "cpu_moe_dims: IQ L%256!=0 rejected");
    check(!nc::cpu_moe_dims_supported(256, 128, true), "cpu_moe_dims: IQ Fx%256!=0 rejected");
    check(!nc::cpu_moe_dims_supported(0, 256, true), "cpu_moe_dims: IQ L=0 rejected");
}

}  // namespace

int main() {
    test_small_carveout_halo_fits_whole();
    test_tight_uma_no_oom_double_count();
    test_large_bios_carveout_preserved();
    test_mixed_apu_plus_discrete_gpu();
    test_pure_discrete_unchanged();
    test_unknown_sysfs_container_vs_windows();
    test_pin_limit_unpinned_cpu_moe_vs_pinned();
    if (g_fail) {
        std::fprintf(stderr, "nc_test_uma_plan: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("nc_test_uma_plan: ALL PASS\n");
    return 0;
}
