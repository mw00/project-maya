// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// H41j1 host/shared-core unit tests:
//   - Lease-safe GGUF unmap (> 55 GiB default, refcounted across consumers)
//   - Fast CRC32C & parallel per-GPU cold upload (#2129)
//   - Shared 1-copy TP host KV (#2128)
//   - Distributed IDX0 / IDX_POOL / IDX_STRIPE (#2121 / #2127)
//   - Offset-sorted SSD layer-ahead prefetch (#2141)
//   - NCEPROF1 expert profile serialization, CRC check & exponential blend
#include "q4_gguf.h"
#include "src/exec/cold_start_policy.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_kv_store.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_u32(std::vector<uint8_t> &b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void write_u64(std::vector<uint8_t> &b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void write_str(std::vector<uint8_t> &b, const std::string &s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

fs::path create_tiny_gguf(const fs::path &p) {
    std::vector<uint8_t> buf;
    buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
    write_u32(buf, 3u);  // version
    write_u64(buf, 1u);  // n_tensors
    write_u64(buf, 1u);  // n_kv

    // KV: general.architecture = "hy4"
    write_str(buf, "general.architecture");
    write_u32(buf, 8u);  // string
    write_str(buf, "hy4");

    // Tensor: w0, 1D [16], F32 (type 0), offset 0
    write_str(buf, "w0");
    write_u32(buf, 1u);
    write_u64(buf, 16u);
    write_u32(buf, 0u);  // F32
    write_u64(buf, 0u);  // offset

    while ((buf.size() % 32u) != 0u) buf.push_back(0u);
    // 16 floats = 64 bytes
    for (int i = 0; i < 16; ++i) {
        float val = static_cast<float>(i + 1);
        uint8_t raw[4];
        std::memcpy(raw, &val, 4);
        buf.insert(buf.end(), raw, raw + 4);
    }

    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return p;
}

void test_fast_crc32c_and_parallel_upload() {
    // RFC 3720 / Castagnoli standard check value for ASCII "123456789" is 0xE3069283.
    const char *vec = "123456789";
    const uint32_t c = maya::exec::fast_crc32c(vec, 9u);
    check(c == 0xE3069283u, "fast_crc32c matches RFC 3720 vector 0xE3069283");

    // Incremental chaining matches one-shot.
    std::vector<uint8_t> payload(4099u);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
    const uint32_t whole = maya::exec::fast_crc32c(payload.data(), payload.size());
    uint32_t part        = maya::exec::fast_crc32c(payload.data(), 1003u);
    part                 = maya::exec::fast_crc32c(payload.data() + 1003u, payload.size() - 1003u, part);
    check(whole == part, "fast_crc32c incremental seed chaining matches one-shot");

    // Parallel per-GPU cold upload runs all GPUs and propagates exceptions cleanly.
    std::atomic<uint32_t> mask{0u};
    maya::exec::parallel_gpu_cold_upload(4u, [&](size_t g) {
        mask.fetch_or(1u << static_cast<uint32_t>(g));
    });
    check(mask.load() == 0xFu, "parallel_gpu_cold_upload visits all 4 GPUs");

    bool caught = false;
    try {
        maya::exec::parallel_gpu_cold_upload(3u, [](size_t g) {
            if (g == 2u) throw std::runtime_error("injected gpu2 upload failure");
        });
    } catch (const std::runtime_error &e) {
        caught = (std::string(e.what()).find("gpu2") != std::string::npos);
    }
    check(caught, "parallel_gpu_cold_upload rethrows worker exception cleanly");
}

void test_lease_safe_gguf_unmap() {
    const fs::path tmp = fs::temp_directory_path() / "maya_h41j1_gguf_lease_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path gpath = create_tiny_gguf(tmp / "tiny.gguf");

    auto mf = q4::gguf_model_file::open({gpath.string()});
    check(!mf->is_unmapped(), "fresh gguf_model_file starts mapped");
    check(mf->total_mapped_bytes() > 0u, "total_mapped_bytes > 0 while mapped");
    check(mf->tensor("w0") != nullptr && mf->tensor("w0")->data != nullptr, "tensor data pointer valid while mapped");

    // Below threshold: must NOT unmap.
    check(!mf->try_unmap_over_threshold(maya::exec::kDefaultGgufUnmapThresholdBytes),
          "file below 55 GiB threshold stays mapped");
    check(!mf->is_unmapped(), "file remains mapped below threshold");

    // Over threshold (use 16 bytes threshold for unit test) while 2 leases are active: MUST NOT unmap!
    {
        auto lease1 = mf->acquire_mmap_lease();
        auto lease2 = mf->acquire_mmap_lease();
        check(mf->mmap_lease_count() == 2u, "two active mmap leases counted");
        check(!mf->try_unmap_over_threshold(16u, /*defer_if_leased=*/true),
              "try_unmap_over_threshold refuses immediate unmap while leased");
        check(!mf->is_unmapped(), "file stays mapped while leases are held");
        check(mf->tensor("w0")->data != nullptr, "tensor data stays valid while leases are held");

        lease1.reset();
        check(mf->mmap_lease_count() == 1u, "one active lease remains after first release");
        check(!mf->is_unmapped(), "file still mapped while second lease is held");
    }
    // Once last lease drops, deferred unmap fires automatically!
    check(mf->mmap_lease_count() == 0u, "zero active leases after scope exit");
    check(mf->is_unmapped(), "deferred unmap executes automatically when last lease drops");
    check(mf->total_mapped_bytes() == 0u, "total_mapped_bytes is 0 after unmap");
    check(mf->tensor("w0")->data == nullptr, "tensor data pointer cleared after unmap");
    auto late_lease = mf->acquire_mmap_lease();
    check(!static_cast<bool>(late_lease), "acquire_mmap_lease fails closed after unmap");

    fs::remove_all(tmp, ec);
}

void test_shared_tp_host_kv() {
    auto slab = std::make_shared<maya::kv::SharedTpHostKvSlab>(4u, 1024u, 256u, MAYA_KV_F16);
    check(slab->tp_degree() == 4u, "SharedTpHostKvSlab tp_degree == 4");
    check(slab->allocated_bytes() == 1024u * 256u, "SharedTpHostKvSlab allocates single copy");
    check(slab->saved_bytes() == 3u * 1024u * 256u, "SharedTpHostKvSlab saves (tp-1) host copies");

    maya::kv::GpuStore ranks[4];
    for (int r = 0; r < 4; ++r) {
        ranks[r].attach_shared_tp_host_kv(slab);
        check(ranks[r].has_shared_tp_host_kv(), "rank attached to shared TP host KV slab");
        check(ranks[r].shared_tp_host_kv()->raw_ptr() == slab->raw_ptr(), "all 4 TP ranks share exact host pointer");
        check(ranks[r].shared_tp_host_kv_saved_bytes() == 3u * 1024u * 256u, "saved_bytes reported on GpuStore");
    }
    slab->row_ptr(42)[0] = 0xABu;
    check(ranks[3].shared_tp_host_kv()->row_ptr(42)[0] == 0xABu, "write visible across all TP ranks");
}

void test_distributed_indexing() {
    using namespace maya::exec;
    check(parse_dist_index_mode("idx0", 4u, 65536u) == DistIndexMode::idx0, "parse idx0");
    check(parse_dist_index_mode("idx_pool", 4u, 65536u) == DistIndexMode::idx_pool, "parse idx_pool");
    check(parse_dist_index_mode("idx_stripe", 4u, 4096u) == DistIndexMode::idx_stripe, "parse idx_stripe");
    check(parse_dist_index_mode("auto", 4u, 65536u) == DistIndexMode::idx_stripe, "auto long ctx selects idx_stripe");
    check(parse_dist_index_mode("auto", 4u, 8192u) == DistIndexMode::idx_pool, "auto short ctx selects idx_pool");
    check(parse_dist_index_mode("idx_stripe", 1u, 65536u) == DistIndexMode::idx0, "tp=1 forces idx0");

    // Bijective round-trip for IDX_STRIPE across TP=4
    const auto stripe = DistIndexPlan::create(DistIndexMode::idx_stripe, 4u);
    uint32_t sum_cap = 0;
    for (uint32_t r = 0; r < 4u; ++r) sum_cap += stripe.rank_capacity(r, 1003u);
    check(sum_cap == 1003u, "IDX_STRIPE per-rank capacities sum exactly to total_ctx");
    for (uint32_t pos = 0; pos < 1003u; ++pos) {
        const uint32_t r = stripe.owner_rank(pos);
        const uint32_t s = stripe.local_slot(pos);
        check(stripe.global_pos(r, s) == pos, "IDX_STRIPE global_pos(owner_rank, local_slot) == pos");
    }

    // Bijective round-trip & proportional capacities for weighted IDX_POOL (24 GiB + 12 GiB)
    const auto pool = DistIndexPlan::create(DistIndexMode::idx_pool, 2u,
                                            {24ULL << 30, 12ULL << 30});
    check(pool.rank_weights[0] == 2u && pool.rank_weights[1] == 1u, "IDX_POOL weights 24G:12G as 2:1");
    check(pool.rank_capacity(0u, 300u) == 200u && pool.rank_capacity(1u, 300u) == 100u,
          "IDX_POOL allocates 2:1 capacity across asymmetric GPUs");
    for (uint32_t pos = 0; pos < 300u; ++pos) {
        check(pool.global_pos(pool.owner_rank(pos), pool.local_slot(pos)) == pos,
              "IDX_POOL global_pos round-trip exact");
    }

    // Striped top-K exact merge with tie-breaking
    std::vector<std::vector<DistIndexCandidate>> per_rank = {
        {{12u, 3.5f}, {4u, 2.0f}},
        {{1u, 2.0f}, {9u, 5.0f}},
        {{6u, 3.5f}, {2u, 1.0f}},
    };
    const auto merged = merge_striped_topk(per_rank, 4u);
    check(merged.size() == 4u, "merge_striped_topk returns top_k=4");
    check(merged[0].pos == 9u && merged[1].pos == 6u && merged[2].pos == 12u && merged[3].pos == 1u,
          "merge_striped_topk orders by score descending, pos ascending on ties");
}

void test_ssd_offset_sorted_prefetch() {
    using namespace maya::exec;
    std::vector<SsdReadSpan> raw = {
        {-1, 0u, 500000u, 4096u},
        {-1, 0u, 100000u, 4096u},
        {-1, 0u, 108192u, 4096u},  // gap 4096 <= 65536 -> merges with 100000
        {-1, 1u, 20000u, 8192u},
        {-1, 0u, 102000u, 4096u},  // overlaps 100000..104096
    };
    const auto sorted = SsdLayerPrefetcher::sort_and_coalesce(raw, 65536u);
    check(sorted.size() == 3u, "sort_and_coalesce merges overlapping/adjacent spans on same file");
    check(sorted[0].file_id == 0u && sorted[0].offset == 100000u && sorted[0].length == 12288u,
          "first coalesced span covers 100000..112288");
    check(sorted[1].file_id == 0u && sorted[1].offset == 500000u && sorted[1].length == 4096u,
          "distant span kept separate and sorted ascending");
    check(sorted[2].file_id == 1u && sorted[2].offset == 20000u && sorted[2].length == 8192u,
          "second file sorted after file 0");

    SsdLayerPrefetcher pf;
#if defined(__linux__)
    const fs::path tmpf = fs::temp_directory_path() / "maya_h41j1_prefetch_span.bin";
    {
        std::ofstream ofs(tmpf, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> zeros(65536u, 0x5Au);
        ofs.write(reinterpret_cast<const char *>(zeros.data()), static_cast<std::streamsize>(zeros.size()));
    }
    int fd = ::open(tmpf.c_str(), O_RDONLY);
    check(fd >= 0, "open temp file for posix_fadvise prefetch");
    if (fd >= 0) {
        const size_t n = pf.prefetch_layer({{fd, 0u, 16384u, 4096u}, {fd, 0u, 0u, 4096u}}, 65536u);
        check(n == 1u, "prefetch_layer coalesced 2 spans into 1 fadvise call");
        ::close(fd);
    }
    std::error_code ec;
    fs::remove(tmpf, ec);
#else
    const size_t n = pf.prefetch_layer({{-1, 0u, 16384u, 4096u}, {-1, 0u, 0u, 4096u}}, 65536u);
    check(n == 1u, "prefetch_layer coalesced 2 spans into 1");
#endif
    const auto st = pf.stats();
    check(st.calls == 1u && st.spans_in == 2u && st.spans_coalesced == 1u && st.bytes_prefetched == 20480u,
          "SsdLayerPrefetcher stats accurate");
}

void test_nceprof1_blend() {
    using namespace maya::exec;
    NcExpertProfile base{2u, 4u, {100u, 200u, 0u, 50u, 10u, 20u, 30u, 40u}};
    NcExpertProfile obs{2u, 4u, {300u, 0u, 400u, 50u, 90u, 60u, 30u, 0u}};

    const auto blob = serialize_nceprof1(base);
    check(!blob.empty() && std::memcmp(blob.data(), "NCEPROF1", 8u) == 0, "NCEPROF1 magic written");

    NcExpertProfile decoded{};
    check(deserialize_nceprof1(blob.data(), blob.size(), decoded), "NCEPROF1 deserializes cleanly");
    check(decoded.n_layer == 2u && decoded.n_expert == 4u && decoded.counts == base.counts,
          "NCEPROF1 round-trip exact");

    // Flip 1 byte in payload -> CRC32C must reject
    auto corrupt = blob;
    if (!corrupt.empty()) corrupt[corrupt.size() - 1u] ^= 0x01u;
    NcExpertProfile bad{};
    check(!deserialize_nceprof1(corrupt.data(), corrupt.size(), bad), "NCEPROF1 rejects corrupted CRC32C");

    // Weighted blend (alpha = 0.25 -> 0.75 * base + 0.25 * obs)
    const auto blended = blend_nceprof1(base, obs, 0.25f);
    check(blended.valid(), "blended NCEPROF1 valid");
    check(blended.counts[0] == 150u && blended.counts[1] == 150u && blended.counts[2] == 100u &&
          blended.counts[3] == 50u,
          "blend_nceprof1 exact weighted EMA on layer 0");
    check(blended.counts[4] == 30u && blended.counts[5] == 30u && blended.counts[6] == 30u &&
          blended.counts[7] == 30u,
          "blend_nceprof1 exact weighted EMA on layer 1");

    // File save/load round-trip
    const fs::path p = fs::temp_directory_path() / "maya_h41j1_test.nceprof1";
    check(save_nceprof1_file(p.string(), blended), "save_nceprof1_file succeeds");
    NcExpertProfile loaded{};
    check(load_nceprof1_file(p.string(), loaded) && loaded.counts == blended.counts,
          "load_nceprof1_file round-trip exact");

    // Live ExpertPoolPolicy::load_profile integration with NCEPROF1 binary profile
    ExpertPoolPolicy pol;
    pol.add_group({0u, 4u, 1024u});
    pol.add_group({1u, 4u, 1024u});
    const auto scores = pol.load_profile(p.string());
    check(scores.size() == 8u && scores[0] == blended.counts[0] && scores[7] == blended.counts[7],
          "ExpertPoolPolicy::load_profile natively reads NCEPROF1 binary profiles");
    std::error_code ec;
    fs::remove(p, ec);
}

}  // namespace

int main() {
    test_fast_crc32c_and_parallel_upload();
    test_lease_safe_gguf_unmap();
    test_shared_tp_host_kv();
    test_distributed_indexing();
    test_ssd_offset_sorted_prefetch();
    test_nceprof1_blend();

    if (g_fail == 0) {
        std::printf("PASS: all H41j1 shared-core cold-start/IDX/prefetch/NCEPROF1 tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
    return 1;
}
