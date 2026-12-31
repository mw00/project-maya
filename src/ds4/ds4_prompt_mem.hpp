// src/ds4/ds4_prompt_mem.hpp - the DeepSeek engine's small rules for its prompt path and its memory: which way a
// prompt goes, the chunk its buffers fall back to, the staging ring, the RAM copies of the CPU lane's experts - pure
// functions, CPU only, shared by ds4_model.cu and tests/ds4_prompt_mem_test.cpp
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace maya::ds4 {

// a 0 / 1 switch: -1 when it is not set (or empty), else whether it is non-zero
inline int tri_of(const char* v) { return v == nullptr || *v == 0 ? -1 : std::atoi(v) != 0; }

// ---- which way a prompt goes
// The timing pick (pick_path) predicts each path's time from this run's measured speeds, earlier prompts' times and
// the page cache's state, so the same prompt can take the chunked pass in one run and windows of 16 in the next - and
// the two round differently, so its logits differ.  The length rule: the chunked pass from kPromptFlowMin tokens,
// windows below - the same prompt always the same path.
constexpr int kPromptFlowMin = 96;

// DS4_PROMPT_PICK: "length" (from kPromptFlowMin tokens) or "length:N" (from N, at least 1) -> the length from which
// the chunked pass is taken; anything else, or unset: 0 (the timing pick)
inline int prompt_pick_length(const char* v) {
    if (v == nullptr || std::strncmp(v, "length", 6) != 0) return 0;
    if (v[6] == 0) return kPromptFlowMin;
    if (v[6] != ':' || v[7] == 0) return 0;
    return std::max(1, std::atoi(v + 7));
}
inline bool prompt_by_length(int tokens, int flow_min) { return tokens >= flow_min; }

// ---- the chunk buffers that do not fit: the next chunk to try - half (whole 16s), and 0 (windows of 16) below 256
constexpr int kChunkFloor = 256;
inline int chunk_fallback(int chunk) {
    const int h = chunk / 2 / 16 * 16;
    return h >= kChunkFloor ? h : 0;
}

// ---- the staging ring (MB) from a device's VRAM room for experts (bytes): 64 MB a GB of it, 400 to 1200 MB
inline int staging_ring_mb(double room_bytes) {
    const double mb = std::max(0.0, room_bytes) / 1e9 * 64.0;
    return (int) std::min(1200.0, std::max(400.0, mb));
}

// ---- the staging ring's slots by default (#609): the prompt path streams a layer's CPU-lane experts through the ring
// in `parts` batches, so a batch is what a layer waits for before it computes on it.  A batch of about kRingBatchS of
// this device's measured link (link: bytes a second, 0 = not measured) - a slow link waits less for each, a fast one
// keeps the batch it had - at least one slot, never more than kRingMaxMB (the fixed default before) and never more
// than 1/16 of the device's VRAM room for experts (room: bytes, 0 = not known).  Measured: 2x CMP 170HX on PCIe Gen2
// x4 / x16 read prompts fastest at 1-3 slots a batch, an L40S at 5 of 18.8 MB (the most tried), a V100 on PCIe 3 x16
// (6.9 MB experts) at 15, the 400 MB ring - smaller rings were slower there.  A link that takes kRingSlowS or more
// for one expert takes one a batch: the CMP 170HX on Gen2 x16 (9 MB experts, 6.2 GB/s: 1.5 ms each) read 4K-32K
// prompts 2-3.5% faster at one a batch than at the 6 of ~10 ms (#609).  slow_bps (kRingSlowBps; no limit with
// MAYA_DS4_RING_FAST_LINK=0): the rule only on a link under it - a PCIe 3 x16 link (~12 GB/s) with large experts
// takes a millisecond for one too (3x V100, EXL3 2.9 bpw: 12.7 MB, 1.03 ms), and there one a batch read prompts 2-4%
// slower than the link-sized batch.  The larger ring takes VRAM experts, and an EXL3 pack's sums follow which experts
// are in VRAM: the answers can move slightly, the quality the same (KLD within noise).  -> the slots (a multiple of
// parts)
constexpr double kRingBatchS = 0.010;
constexpr double kRingSlowS = 0.001;
// (1.1 ms where the link rule applies (a link under slow_bps): the link is measured at each start and reads 0.1-0.2 GB/s
// apart from one start to the next, so a card whose expert took ~1.0 ms flipped between the link-sized batch and one
// a batch (#1143: 6.4 MB over 6.5-6.7 GB/s, 40 slots read a 29.7K prompt in 22.6 s, 4 slots in 27.2 s).  Every
// measured case for one a batch is at 1.15 ms or more.  slow_bps off (MAYA_DS4_RING_FAST_LINK=0) keeps kRingSlowS.)
constexpr double kRingSlowBandS = 0.0011;
constexpr double kRingSlowBps = 8e9;
constexpr int kRingMaxMB = 400;
inline int ring_slots(double link, size_t stride, double room, int parts, double slow_bps = kRingSlowBps) {
    if (stride == 0 || parts <= 0) return parts;
    const double cap_b = std::min((double) ((size_t) kRingMaxMB << 20), room > 0 ? room / 16.0 : 1e300);
    const int cap = std::max(1, (int) (cap_b / (double) stride) / parts);   // (batches of the cap)
    const int want = link <= 0 ? cap
                   : (double) stride / link >= (slow_bps < 1e200 ? kRingSlowBandS : kRingSlowS) && link < slow_bps ? 1
                   : (int) (link * kRingBatchS / (double) stride);
    return std::max(1, std::min(cap, want)) * parts;
}

// ---- --mmap-experts auto: every CPU-lane expert copied into RAM (all bytes) when they fit what the process can get
// (can) with `spare` more - never beside an integrated GPU, whose own allocations come out of the same RAM (force:
// DS4_COPY_ALL, -1 unset, 0 never, 1 the fit alone decides, integrated or not)
inline bool copy_all_auto(double all, double can, double spare, bool integrated, int force) {
    if (force == 0 || (integrated && force < 0)) return false;
    return all + spare <= can;
}

// ---- --mmap-experts auto when not all of them fit (copy_all_auto false): the most-routed part copied, sized as
// --mmap-experts off sizes it, when the RAM the process can get holds at least `part_min` of the CPU lane's bytes.  A
// part copied cost decode on 32 / 64 GB of RAM (#339) - a small share of the experts there, the rest read from the SSD
// beside copies that took the page cache's room; with most of them in RAM the SSD reads are few and every turn's prompt
// is read sooner (#1075: 128 GB, 111.3 of 116.9 GB copied, first tokens 7-20 % sooner, decode the same).  Not beside an
// integrated GPU, nor with DS4_COPY_ALL=0 (force as in copy_all_auto); part_min above 1 turns it off
constexpr double kAutoPartMin = 0.80;
// parse MAYA_DS4_COPY_PART_MIN: empty, unreadable, negative or NaN keeps kAutoPartMin
inline double copy_part_min(const char* v) {
    if (v == nullptr || *v == '\0') return kAutoPartMin;
    char* end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v) return kAutoPartMin;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0' || !(x >= 0.0) || x != x) return kAutoPartMin;
    return x;
}
inline bool copy_part_auto(double all, double can, double spare, double part_min, bool integrated, int force) {
    if (force == 0 || (integrated && force < 0) || all <= 0 || can <= 0 || part_min > 1.0) return false;
    return all + spare > can && can >= part_min * all;
}

// ---- the copies on explicit huge pages: env DS4_COPY_HUGETLB (-1 unset, 0 off, 1 on); pool: the free bytes of the
// kernel's reserved pool; need: the copies' bytes, each allocation rounded up to whole pages.  Unset: on only when the
// pool already holds all of them (no pool reserved: the ordinary arena, as before)
inline bool copy_hugetlb_on(int env, uint64_t pool, uint64_t need) {
    if (env >= 0) return env != 0;
    return pool > 0 && need > 0 && pool >= need;
}

// ---- the copies as the runtime's own host memory, pinned as they are: the cards DMA from where they lie, as after a
// pin (cp_pin).  The SYCL build's compatibility layer refuses cudaHostRegister, so there a pin of ordinary memory fails
// in every start and the prompt path stages every copy.  One NUMA part, as the DMA in place needs; not on the 2 MB
// pool (copy_hugetlb_on); only where the pin is on (copy_pin_decision).  DS4_COPY_HOST says it by hand on that build
// (-1 unset, 0 off, 1 on)
inline bool copy_host_on(bool sycl_build, int numa_parts, bool huge, int host_env, bool pin) {
    if (!sycl_build || numa_parts != 1 || huge || !pin) return false;
    return host_env < 0 || host_env != 0;
}

inline uint64_t round_up(uint64_t bytes, uint64_t page) { return page == 0 ? bytes : (bytes + page - 1) / page * page; }

// ---- an integrated GPU's room (Linux, NVIDIA): the driver's free figure counts only MemFree there, while the page
// cache (the model's files just read) is what the kernel can still give back - MemAvailable (~0: not known) less
// headroom when that is larger, at most the device's total
inline uint64_t uma_free(uint64_t driver_free, uint64_t total, uint64_t mem_available, uint64_t headroom) {
    if (mem_available == ~uint64_t{0} || mem_available <= headroom) return driver_free;
    return std::min(std::max(driver_free, mem_available - headroom), std::max(total, driver_free));
}

// ---- an integrated GPU's room (Linux, AMD APU / HIP): the driver's free figure is the GTT limit (often nearly all of
// RAM), ignoring what the OS, tmpfs, pinned host buffers and other programs hold in the same RAM.  Keep headroom
// (max(8 GiB, 10% of RAM), or override_gib when >= 0) free in MemAvailable and cap the driver figure by what remains
inline uint64_t uma_headroom(uint64_t ram_total, double override_gib = -1.0) {
    if (override_gib >= 0.0) return (uint64_t) (override_gib * 1073741824.0);
    if (ram_total == 0 || ram_total == ~uint64_t{0}) return uint64_t{8} << 30;
    return std::max<uint64_t>(uint64_t{8} << 30, ram_total / 10);
}
inline uint64_t uma_cap_free(uint64_t driver_free, uint64_t mem_available, uint64_t headroom) {
    if (mem_available == ~uint64_t{0}) return driver_free;
    const uint64_t room = mem_available > headroom ? mem_available - headroom : 0;
    return std::min(driver_free, room);
}
// ---- the same, knowing the APU's DEDICATED graphics memory (amdgpu sysfs: mem_info_vram_total / _used, the BIOS
// carve-out).  Only the shared part is held to MemAvailable less headroom; what the carve-out has free is never in
// MemAvailable and is never reduced by it.  A 96 GiB carve-out beside 32 GiB of RAM keeps its 96 GiB (v1.2.17 cut it to
// MemAvailable less headroom, ~17 GiB); a 0.5 GiB carve-out with the rest in GTT is capped as before.  vram_known
// false (no sysfs: not amdgpu, a container): the driver's figure, as v1.2.16 - never less than v1.2.16 placed
inline uint64_t uma_cap_free_dedicated(uint64_t driver_free, uint64_t mem_available, uint64_t headroom, bool vram_known,
                                       uint64_t vram_total, uint64_t vram_used) {
    if (!vram_known || mem_available == ~uint64_t{0}) return driver_free;
    const uint64_t dedicated_free = vram_total > vram_used ? vram_total - vram_used : 0;
    const uint64_t room = mem_available > headroom ? mem_available - headroom : 0;
    return std::min(driver_free, dedicated_free + room);
}
// whether an APU's graphics memory is mostly SHARED system RAM (a small carve-out, the rest GTT: Sun's 0.5 GiB of 189)
// rather than a dedicated carve-out (a BIOS that sets 96 GiB aside): the shared kind's allocations come out of the RAM
// the CPU lane also needs.  Unknown (no sysfs): false, as v1.2.16 treated every Linux AMD APU
inline bool uma_mostly_shared(bool vram_known, uint64_t vram_total, uint64_t driver_total) {
    return vram_known && driver_total > 0 && vram_total * 2 < driver_total;
}

// ---- file-backed expert read-ahead budget after GPU VRAM / copy allocations: bound warm_bytes to the remaining
// non-VRAM expert bytes (`need`) and to actual post-allocation available RAM less `margin` (`avail == ~0` means
// unknown).  On unified-memory APUs, VRAM allocations come out of the same physical RAM, so pre-allocation
// MemAvailable double-counts the GPU pool and would otherwise over-warm and over-report RAM residency.
inline uint64_t clamp_warm_bytes(uint64_t warm_bytes, uint64_t avail, uint64_t margin, uint64_t need) {
    uint64_t out = std::min(warm_bytes, need);
    if (avail != ~uint64_t{0}) {
        const uint64_t room = avail > margin ? avail - margin : 0;
        out = std::min(out, room);
    }
    return out;
}

// ---- how many file-backed (OS page cache) CPU-lane experts are currently in RAM for Model::tiers().
// When `measured_resident >= 0` (Linux live mincore probe), use the measured resident count clamped to [0, cpu_experts].
// Otherwise (Windows, where QueryWorkingSetEx excludes the Standby List, or unmapped fallback), cap `warm_bytes` by
// live available physical RAM (`avail_now`, ~0 unknown) so reported RAM never exceeds physical memory.
inline int page_cache_ram_experts(int cpu_experts, double cpu_blob, uint64_t warm_bytes, uint64_t avail_now,
                                  int measured_resident) {
    if (cpu_experts <= 0) return 0;
    if (measured_resident >= 0) return std::min(cpu_experts, measured_resident);
    if (cpu_blob <= 0.0) return 0;
    const uint64_t cap = avail_now == ~uint64_t{0} ? warm_bytes : std::min(warm_bytes, avail_now);
    return (int) std::min<double>((double) cpu_experts, (double) cap / cpu_blob);
}

// ---- mid-load expert arena fallback: how many slots of unit_bytes still fit in free_now while keeping reserve_bytes
// free; always strictly less than planned_slots so a retry after an allocation failure never asks for the same size
inline int shrink_slots_to_fit(int planned_slots, size_t unit_bytes, uint64_t free_now, uint64_t reserve_bytes) {
    if (planned_slots <= 1 || unit_bytes == 0) return 0;
    const uint64_t avail = free_now > reserve_bytes ? free_now - reserve_bytes : 0;
    const uint64_t fit = avail / unit_bytes;
    if (fit >= (uint64_t) planned_slots) return planned_slots / 2;
    return (int) fit;
}

// ---- #794 (Windows, NVIDIA, several GPUs): with the CPU lane's RAM copies pinned (cp_pin) every GPU read "0 MiB
// free" after the load and the first request failed with out of memory on CUDA0; without the pin (DS4_COPY_PIN=0) the
// same load had ~1.4 GB free on each GPU and ran.  pre / post: a GPU's free VRAM in MiB just before and just after the
// pin (-1: the driver's read failed).  It took the GPU's room when its read failed after a good one, or when it had at
// least floor_mib free before and under floor_mib after - page-locked host memory takes no VRAM by itself, so a GPU
// the pin leaves near empty is that failure.  A GPU already under floor_mib before is not the pin's doing; floor_mib
// <= 0: the check is off
inline bool pin_took_vram(long long pre, long long post, long long floor_mib) {
    if (floor_mib <= 0 || pre < 0) return false;
    if (post < 0) return true;
    return pre >= floor_mib && post < floor_mib;
}

// ---- #918, #1774 (Windows, NVIDIA, several GPUs): pinning the CPU lane's RAM copies can hit Windows WDDM's
// per-process lock cap and leave a card unable to allocate for the rest of the run, even after the refused pin is
// given back.  Default the copied-expert pin OFF on Windows when the engine uses NVIDIA and more than one GPU, and ON
// everywhere else (Linux, single-GPU Windows, AMD, Intel).  DS4_COPY_PIN / MAYA_DS4_COPY_PIN=1 forces it on and =0
// forces it off everywhere.
enum class CopyPinBackend { Nvidia, Amd, Intel };
enum class CopyPinReason { DefaultOn, DefaultOffWinMulti, EnvOn, EnvOff };
struct CopyPinDecision {
    bool pin = true;
    CopyPinReason reason = CopyPinReason::DefaultOn;
};

inline CopyPinDecision copy_pin_decision(bool is_windows, CopyPinBackend backend, int gpu_count, const char* env_val) {
    const int tri = tri_of(env_val);
    if (tri == 0) return {false, CopyPinReason::EnvOff};
    if (tri == 1) return {true, CopyPinReason::EnvOn};
    if (is_windows && backend == CopyPinBackend::Nvidia && gpu_count > 1)
        return {false, CopyPinReason::DefaultOffWinMulti};
    return {true, CopyPinReason::DefaultOn};
}

inline CopyPinDecision copy_pin_decide_host(int gpu_count, const char* env_val) {
#if defined(_WIN32)
    constexpr bool win = true;
#else
    constexpr bool win = false;
#endif
#if defined(MAYA_USE_HIP)
    constexpr CopyPinBackend be = CopyPinBackend::Amd;
#elif defined(MAYA_USE_SYCL)
    constexpr CopyPinBackend be = CopyPinBackend::Intel;
#else
    constexpr CopyPinBackend be = CopyPinBackend::Nvidia;
#endif
    return copy_pin_decision(win, be, gpu_count, env_val);
}

// Plain one-line start-up message when the copied-expert pin is skipped (nullptr when pinning proceeds).
inline const char* copy_pin_skip_line(CopyPinDecision d) {
    if (d.pin) return nullptr;
    if (d.reason == CopyPinReason::DefaultOffWinMulti)
        return "ds4: copied-expert pin off by default on Windows with multiple NVIDIA GPUs (set DS4_COPY_PIN=1 to enable); the prompt path stages them";
    return "ds4: copied-expert pin off (DS4_COPY_PIN=0); the prompt path stages them";
}

// ---- GGUF tensor-parallel expert FFN alignment (#1815): the tiled prompt kernels (BN = 64 in ds4_gguf.cu and
// ds4_iq.cu) require every TP member's FFN slice to be a positive multiple of kGgufExpertTile (64 columns) as well as
// a multiple of the expert block size `blk` (32 for MXFP4 / IQ4_NL, 256 for IQ1..Q4_K).
constexpr int kGgufExpertTile = 64;

inline bool gguf_tp_splitb_ok(int n_ff, int blk, int tp, int* bad_slice = nullptr) {
    if (bad_slice) *bad_slice = 0;
    if (tp <= 1) return true;
    if (n_ff <= 0 || blk <= 0 || n_ff % blk != 0) return false;
    const int b = n_ff / blk;
    if (b < tp) return false;
    const int q = b / tp, r = b % tp;
    const int lo = q * blk;
    const int hi = (q + 1) * blk;
    if (lo <= 0 || lo % kGgufExpertTile != 0) {
        if (bad_slice) *bad_slice = lo;
        return false;
    }
    if (r != 0 && hi % kGgufExpertTile != 0) {
        if (bad_slice) *bad_slice = hi;
        return false;
    }
    return true;
}

inline bool gguf_tp_shares_ok(int n_ff, int blk, const int* weights, int n_weights, int* bad_slice = nullptr) {
    if (bad_slice) *bad_slice = 0;
    if (n_ff <= 0 || blk <= 0 || weights == nullptr || n_weights <= 0) return false;
    int sum = 0;
    for (int j = 0; j < n_weights; ++j) {
        if (weights[j] <= 0) return false;
        sum += weights[j];
    }
    if (sum <= 0 || n_ff % sum != 0) return false;
    const int unit = n_ff / sum;
    if (unit % blk != 0) return false;
    for (int j = 0; j < n_weights; ++j) {
        const int slice = unit * weights[j];
        if (slice <= 0 || slice % kGgufExpertTile != 0) {
            if (bad_slice) *bad_slice = slice;
            return false;
        }
    }
    return true;
}

inline bool gguf_tp_ff_fits(int n_ff, int blk, int w, bool uneven, bool has_matching_shares = false,
                            int* bad_slice = nullptr) {
    if (bad_slice) *bad_slice = 0;
    if (w <= 1) return true;
    if (!uneven) return n_ff % w == 0 && (n_ff / w) % blk == 0 && (n_ff / w) % 128 == 0;
    if (has_matching_shares) return n_ff > 0 && blk > 0 && n_ff % blk == 0 && n_ff / blk >= w;
    return gguf_tp_splitb_ok(n_ff, blk, w, bad_slice);
}

}  // namespace maya::ds4
