// Unit & regression test for DS4 EXL3 MTP cache:
// - source identity + cache version binding
// - second load cache hit
// - in-place pack rebuild invalidation
// - wrong version / type / size rejection
// - concurrent startup atomic writer safety (unique exclusive temp files, checked close, zero leftover .tmp)

#include "../src/ds4/ds4_mtp_cache.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace mc = maya::ds4::mtp_cache;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

bool make_header(const std::string& pack_dir, uint64_t quant_type, const std::vector<uint8_t>& payload,
                 const std::string& src_file_path, mc::Header& hdr_out) {
    mc::SourceHash h;
    std::vector<uint8_t> scratch;
    h.update_str("ds4-exl3-mtp-cache-v2");
    h.update_u64(quant_type);
    h.update_u64((uint64_t) payload.size());
    bool ok = mc::hash_file_contents(h, pack_dir + "/ds4.txt", scratch) &&
              mc::hash_file_contents(h, pack_dir + "/tensors.txt", scratch);
    maya::ds4::os::fd_t fd = maya::ds4::os::open_ro(src_file_path);
    if (fd == maya::ds4::os::kBadFd) {
        ok = false;
    } else {
        uint64_t sz = 0ull;
        if (!mc::fd_size_checked(fd, sz)) {
            ok = false;
        } else {
            h.update_u64(sz);
            if (!mc::hash_fd_slice_full(h, fd, 0ull, sz, scratch)) ok = false;
        }
        maya::ds4::os::close_fd(fd);
    }
    hdr_out = mc::Header{};
    hdr_out.quant_type  = quant_type;
    hdr_out.total_bytes = (uint64_t) payload.size();
    h.finish(hdr_out.source_id);
    return ok;
}

}  // namespace

int main() {
    const fs::path tmp_dir = fs::temp_directory_path() / ("ds4_mtp_cache_test_" + std::to_string(
#if defined(_WIN32)
        (long long) _getpid()
#else
        (long long) ::getpid()
#endif
    ));
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    const std::string pack_dir = tmp_dir.string();
    const std::string shard    = (tmp_dir / "shard0.safetensors").string();
    const std::string cpath    = (tmp_dir / "mtp-iq2_xxs-L60.bin").string();

    {
        std::ofstream(pack_dir + "/ds4.txt") << "version 1\n";
        std::ofstream(pack_dir + "/tensors.txt") << "file 0 shard0.safetensors\n";
        std::ofstream sf(shard, std::ios::binary);
        std::string sdata(1024, 'A');
        sf.write(sdata.data(), (std::streamsize) sdata.size());
    }

    const std::vector<uint8_t> payload1(4096, 0x5Au);
    mc::Header hdr1{};
    check(make_header(pack_dir, 19ull, payload1, shard, hdr1), "initial source identity read succeeds");

    // 1. Cold miss, atomic write, second load cache hit
    std::vector<uint8_t> out(payload1.size(), 0u);
    check(!mc::read_cache(cpath, hdr1, out.data(), out.size()), "cold cache miss before write");
    check(mc::write_cache_atomic(cpath, hdr1, payload1.data(), payload1.size()), "atomic cache write succeeds");
    check(mc::read_cache(cpath, hdr1, out.data(), out.size()), "second load cache hit");
    check(out == payload1, "cached payload matches byte-for-byte");

    // 2. Wrong cache version / quant type / size rejected
    {
        mc::Header bad_ver = hdr1;
        bad_ver.version = mc::kCacheVersion + 1ull;
        check(!mc::read_cache(cpath, bad_ver, out.data(), out.size()), "mismatched cache version rejected");

        mc::Header bad_ty = hdr1;
        bad_ty.quant_type = 20ull;
        check(!mc::read_cache(cpath, bad_ty, out.data(), out.size()), "mismatched quant type rejected");

        std::vector<uint8_t> short_out(payload1.size() - 64u, 0u);
        mc::Header bad_sz = hdr1;
        bad_sz.total_bytes = short_out.size();
        check(!mc::read_cache(cpath, bad_sz, short_out.data(), short_out.size()), "unexpected file size rejected");
    }

    // 3. Rebuilt pack in place: interior byte 512 flipped (metadata & byte length identical -> cache MISS!)
    {
        std::ofstream sf(shard, std::ios::binary | std::ios::trunc);
        std::string sdata(1024, 'A');
        sdata[512] = 'B';  // interior byte strictly outside first/last 64 bytes!
        sf.write(sdata.data(), (std::streamsize) sdata.size());
    }
    const std::vector<uint8_t> payload2(4096, 0xC3u);
    mc::Header hdr2{};
    check(make_header(pack_dir, 19ull, payload2, shard, hdr2), "interior-edit source identity read succeeds");
    check(std::memcmp(hdr1.source_id, hdr2.source_id, 32) != 0, "interior byte 512 flip changes source_id");
    check(!mc::read_cache(cpath, hdr2, out.data(), out.size()), "stale cache rejected after interior byte 512 flip");
    check(mc::write_cache_atomic(cpath, hdr2, payload2.data(), payload2.size()), "rebuilt cache write succeeds");
    check(mc::read_cache(cpath, hdr2, out.data(), out.size()) && out == payload2,
          "rebuilt cache loads new payload cleanly");

    // 3b. Failed identity read (missing file / out-of-range slice) MUST report failure and decline cache reuse
    {
        mc::Header bad_hdr{};
        check(!make_header(pack_dir, 19ull, payload2, (tmp_dir / "missing.safetensors").string(), bad_hdr),
              "missing source shard fails identity read");
        mc::SourceHash sh;
        std::vector<uint8_t> scratch;
        check(!mc::hash_file_contents(sh, (tmp_dir / "no_such_meta.txt").string(), scratch),
              "missing pack metadata file fails identity read");
        maya::ds4::os::fd_t sfd = maya::ds4::os::open_ro(shard);
        check(sfd != maya::ds4::os::kBadFd, "opened shard for out-of-range slice check");
        if (sfd != maya::ds4::os::kBadFd) {
            check(!mc::hash_fd_slice_full(sh, sfd, 0ull, 2048ull, scratch),
                  "short/truncated tensor slice read fails identity read");
            maya::ds4::os::close_fd(sfd);
        }
    }

    // 3c. Multi-chunk (>1 MiB) streaming digest catches interior flip past chunk boundary
    {
        const std::string big_shard = (tmp_dir / "big_shard.safetensors").string();
        std::vector<uint8_t> big(2u * 1024u * 1024u + 137u, 0x2Au);
        {
            std::ofstream bf(big_shard, std::ios::binary | std::ios::trunc);
            bf.write(reinterpret_cast<const char*>(big.data()), (std::streamsize) big.size());
        }
        mc::Header bh1{}, bh2{};
        check(make_header(pack_dir, 19ull, payload2, big_shard, bh1), "multi-chunk >1 MiB hash 1 succeeds");
        big[1500000u] ^= 0x01u;  // 1-bit flip in the second 1 MiB chunk
        {
            std::ofstream bf(big_shard, std::ios::binary | std::ios::trunc);
            bf.write(reinterpret_cast<const char*>(big.data()), (std::streamsize) big.size());
        }
        check(make_header(pack_dir, 19ull, payload2, big_shard, bh2), "multi-chunk >1 MiB hash 2 succeeds");
        check(std::memcmp(bh1.source_id, bh2.source_id, 32) != 0,
              "1-bit interior flip past 1 MiB chunk boundary changes source_id");
    }

    // 4. Concurrent startup: 8 threads simultaneously writing to the same cache path
    constexpr int kWriters = 8;
    std::atomic<int> ok_cnt{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kWriters; ++t) {
        threads.emplace_back([&, t]() {
            for (int r = 0; r < 6; ++r) {
                std::vector<uint8_t> p(4096, (uint8_t) (0x30u + t));
                if (mc::write_cache_atomic(cpath, hdr2, p.data(), p.size())) {
                    ok_cnt.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }
    for (auto& th : threads) th.join();
    check(ok_cnt.load() >= 1, "concurrent writers succeeded");

    // Final file must be whole, non-corrupted (all bytes identical to one writer's fill), and 0 leftover .tmp files
    std::vector<uint8_t> final_out(4096, 0u);
    check(mc::read_cache(cpath, hdr2, final_out.data(), final_out.size()),
          "final cache valid after concurrent writes");
    bool uniform = !final_out.empty();
    for (uint8_t b : final_out) {
        if (b != final_out[0]) { uniform = false; break; }
    }
    check(uniform, "final cache payload is not torn across concurrent writers");

    int leftover_tmps = 0;
    for (const auto& ent : fs::directory_iterator(tmp_dir)) {
        const std::string fn = ent.path().filename().string();
        if (fn.find(".tmp.") != std::string::npos) ++leftover_tmps;
    }
    check(leftover_tmps == 0, "zero leftover temporary files after concurrent writes");

    fs::remove_all(tmp_dir, ec);

    if (g_fail != 0) {
        std::fprintf(stderr, "ds4_mtp_cache_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("ds4_mtp_cache_test: PASS\n");
    return 0;
}
