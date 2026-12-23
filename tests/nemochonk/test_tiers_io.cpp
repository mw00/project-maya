// Project Maya - nemochonk
//
// Unit and regression tests for cross-platform direct I/O (Windows FILE_FLAG_NO_BUFFERING /
// Linux O_DIRECT), incremental clean-page release (Windows VirtualUnlock / Linux MADV_DONTNEED),
// parallel SSD/RAM staging reads, and working-set behavior during model load (issue #1883).
#include "nc_backend.h"
#include "nc_cuda.h"
#include "nc_gguf.h"
#include "nc_model.h"
#include "gpu/nc_tiers.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#include <psapi.h>
#else
#include <unistd.h>
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

struct ScopedTempDir {
    std::filesystem::path path;
    explicit ScopedTempDir(const char * prefix)
        : ScopedTempDir(prefix, std::filesystem::temp_directory_path(), 256) {}
    ScopedTempDir(const char * prefix, const std::filesystem::path & base, uint64_t max_attempts) {
#ifdef _WIN32
        const uint64_t pid = static_cast<uint64_t>(::_getpid());
#else
        const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
        static std::atomic<uint64_t> seq{0};
        const uint64_t now = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        for (uint64_t attempt = 0; attempt < max_attempts; ++attempt) {
            const uint64_t id = seq.fetch_add(1, std::memory_order_relaxed);
            const auto cand = base / (std::string(prefix) + "_" + std::to_string(pid) + "_" +
                                      std::to_string(now) + "_" + std::to_string(id));
            std::error_code ec;
            if (std::filesystem::create_directory(cand, ec) && !ec) {
                path = cand;
                return;
            }
        }
        throw std::runtime_error(std::string("ScopedTempDir: exclusive directory creation failed under ") +
                                 base.string());
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    ScopedTempDir(const ScopedTempDir &) = delete;
    ScopedTempDir & operator=(const ScopedTempDir &) = delete;
};

void check(bool cond, const char * name, const std::string & detail = "") {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << name << (detail.empty() ? "" : (" (" + detail + ")")) << "\n";
    }
}

uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

void fill_pattern(uint8_t * dst, size_t n, uint64_t seed) {
    size_t i = 0;
    while (i + 8 <= n) {
        const uint64_t v = splitmix64(seed + i);
        std::memcpy(dst + i, &v, 8);
        i += 8;
    }
    if (i < n) {
        const uint64_t v = splitmix64(seed + i);
        std::memcpy(dst + i, &v, n - i);
    }
}

uint64_t process_working_set_bytes() {
#ifdef _WIN32
    using Fn = BOOL (WINAPI *)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
    static Fn fn = reinterpret_cast<Fn>(
        ::GetProcAddress(::GetModuleHandleA("kernel32.dll"), "K32GetProcessMemoryInfo"));
    if (!fn) { return 0; }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (!fn(::GetCurrentProcess(), reinterpret_cast<PPROCESS_MEMORY_COUNTERS>(&pmc), sizeof(pmc))) {
        return 0;
    }
    return (uint64_t) pmc.WorkingSetSize;
#elif defined(__linux__)
    std::ifstream f("/proc/self/statm");
    uint64_t sz_pages = 0, rss_pages = 0;
    if (!(f >> sz_pages >> rss_pages)) { return 0; }
    const long ps = ::sysconf(_SC_PAGESIZE);
    return rss_pages * (uint64_t) (ps > 0 ? ps : 4096);
#else
    return 0;
#endif
}

struct BufWriter {
    std::vector<uint8_t> b;
    template <typename T>
    void pod(T v) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string & s) {
        pod<uint64_t>((uint64_t) s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) {
        str(k);
        pod<uint32_t>(8u);  // gv::str
        str(v);
    }
    void align(size_t a) {
        while (b.size() % a != 0) { b.push_back(0); }
    }
};

// Write a valid GGUF file containing one large byte tensor (non-4K-aligned tail at EOF).
std::filesystem::path write_pattern_gguf(const std::filesystem::path & path, size_t payload_bytes, uint64_t seed) {
    BufWriter w;
    w.pod<uint32_t>(0x46554747u);  // "GGUF"
    w.pod<uint32_t>(3u);           // version 3
    w.pod<uint64_t>(1u);           // 1 tensor
    w.pod<uint64_t>(1u);           // 1 KV
    w.kv_str("general.name", "tiers-io-test");

    // Tensor "blob": f32 [payload_bytes/4] (or 1D u8? use T_F32 with 4-byte multiple + extra trailing pad bytes after)
    const int64_t n_f32 = (int64_t) (payload_bytes / 4u);
    w.str("blob");
    w.pod<uint32_t>(1u);   // n_dims
    w.pod<int64_t>(n_f32);
    w.pod<uint32_t>(0u);   // T_F32
    w.pod<uint64_t>(0u);   // offset
    w.align(32);

    const size_t data_off = w.b.size();
    const size_t actual_bytes = (size_t) n_f32 * 4u + 137u;  // deliberate non-sector-aligned EOF tail
    w.b.resize(data_off + actual_bytes);
    fill_pattern(w.b.data() + data_off, actual_bytes, seed);

    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(w.b.data()), (std::streamsize) w.b.size());
    out.close();
    return path;
}

void test_direct_file_parity_and_concurrency() {
    ScopedTempDir td("nc_test_tiers_io");
    const auto & tmp = td.path;
    std::error_code ec;
    const auto path = write_pattern_gguf(tmp / "pattern_8m.gguf", 8u << 20, 0x123456789abcdef0ull);

    auto gf = nc::gguf_model_file::open(path.string());
    const uint8_t * base = gf->part_data(0);
    const uint64_t  fsize = gf->part_size(0);
    check(base != nullptr && fsize > (8u << 20), "pattern gguf opened and mapped");

    const nc::gguf_tensor * blob = gf->tensor("blob");
    check(blob != nullptr && blob->data == base + blob->file_offset, "tensor data == base + file_offset");

    // 1) Direct I/O handle (FILE_FLAG_NO_BUFFERING on Windows, O_DIRECT on Linux; falls back gracefully on tmpfs)
    nc::tiers::DirectFile df_dio;
    check(df_dio.open(path.string(), fsize, /*want_direct=*/true), "DirectFile open(want_direct=true)");
    check(df_dio.is_open(), "DirectFile is_open() == true");
#ifdef _WIN32
    check(df_dio.is_direct(), "Windows DirectFile opens with FILE_FLAG_NO_BUFFERING");
#endif

    // 2) Buffered handle (want_direct = false)
    nc::tiers::DirectFile df_buf;
    check(df_buf.open(path.string(), fsize, /*want_direct=*/false), "DirectFile open(want_direct=false)");
    check(df_buf.is_open() && !df_buf.is_direct(), "DirectFile buffered mode reports is_direct() == false");

    auto verify_reads = [&](nc::tiers::DirectFile & df, const char * tag) {
        // Out-of-bounds checks
        uint8_t tiny[16]{};
        check(!df.read_at(tiny, 1, fsize), (std::string(tag) + ": reject offset == size").c_str());
        check(!df.read_at(tiny, 16, fsize - 8), (std::string(tag) + ": reject read past EOF").c_str());
        check(df.read_at(tiny, 0, fsize), (std::string(tag) + ": zero-length read succeeds").c_str());

        // Aligned offset + aligned destination + multi-MB body
        nc::tiers::AlignedBounce ab;
        const size_t aligned_len = 3u << 20;
        uint8_t * dst_a = ab.get(aligned_len, 4096u);
        check(dst_a != nullptr && df.read_at(dst_a, aligned_len, 4096u),
              (std::string(tag) + ": aligned 3 MiB read").c_str());
        check(dst_a && std::memcmp(dst_a, base + 4096u, aligned_len) == 0,
              (std::string(tag) + ": aligned 3 MiB bit-exact").c_str());

        // Unaligned offset, unaligned dst, spanning multiple 4K pages
        struct SliceCase { uint64_t off; size_t len; };
        const SliceCase cases[] = {
            {0, 17},
            {13, 4095},
            {4095, 2},
            {4097, 100003},
            {blob->file_offset, 262144},
            {blob->file_offset + 777, (2u << 20) + 513},
            {fsize - 137u, 137u},            // exact unaligned EOF tail
            {fsize - 5000u, 5000u},          // crosses 4K boundary right to exact EOF
            {fsize - 1u, 1u},                // exact last byte
        };
        bool all_ok = true;
        for (const auto & c : cases) {
            std::vector<uint8_t> buf(c.len + 7u, 0x5au);
            uint8_t * unaligned_dst = buf.data() + 3u;
            if (!df.read_at(unaligned_dst, c.len, c.off) ||
                std::memcmp(unaligned_dst, base + c.off, c.len) != 0) {
                all_ok = false;
                break;
            }
        }
        check(all_ok, (std::string(tag) + ": unaligned + EOF slices bit-exact").c_str());
    };

    verify_reads(df_dio, "direct");
    verify_reads(df_buf, "buffered");

    // 3) Multi-threaded concurrent read_at sharing a single DirectFile (tests Windows OVERLAPPED thread safety)
    {
        std::atomic<int> bad{0};
        constexpr int kThreads = 8;
        constexpr int kIters = 16;
        std::vector<std::thread> th;
        th.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            th.emplace_back([&, t]() {
                std::vector<uint8_t> buf;
                for (int it = 0; it < kIters; ++it) {
                    const uint64_t h = splitmix64((uint64_t) t * 1000ull + (uint64_t) it);
                    const size_t len = (size_t) (512u + (h % (256u << 10)));
                    const uint64_t off = (splitmix64(h) % (fsize - len));
                    buf.resize(len);
                    if (!df_dio.read_at(buf.data(), len, off) ||
                        std::memcmp(buf.data(), base + off, len) != 0) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto & x : th) { x.join(); }
        check(bad.load() == 0, "8-thread concurrent DirectFile::read_at bit-exact",
              "bad=" + std::to_string(bad.load()));
    }

    // 4) read_slice_no_cache + run_ssd_jobs (direct I/O AND mmap + drop_clean_pages fallback)
    {
        const size_t slice_len = 512u << 10;
        const size_t n_jobs = 12;
        std::vector<uint8_t> out_dio(n_jobs * slice_len, 0);
        std::vector<uint8_t> out_drop(n_jobs * slice_len, 0);
        std::vector<nc::tiers::SsdCopyJob> jobs_dio, jobs_drop;
        for (size_t i = 0; i < n_jobs; ++i) {
            const uint64_t off = blob->file_offset + i * slice_len;
            jobs_dio.push_back({out_dio.data() + i * slice_len, base + off, &df_dio, off, slice_len});
            jobs_drop.push_back({out_drop.data() + i * slice_len, base + off, nullptr, off, slice_len});
        }
        nc::tiers::run_ssd_jobs(jobs_dio, /*drop_mmap=*/true);
        nc::tiers::run_ssd_jobs(jobs_drop, /*drop_mmap=*/true);
        check(std::memcmp(out_dio.data(), out_drop.data(), out_dio.size()) == 0,
              "run_ssd_jobs direct vs mmap+drop bit-exact");

        // Verify mapping remains valid and readable after drop_clean_pages (preserves Tier-2/SSD/reload paths)
        std::vector<uint8_t> reread(slice_len);
        check(nc::tiers::read_slice_no_cache(nullptr, base + blob->file_offset, blob->file_offset,
                                             reread.data(), slice_len, /*allow_drop=*/true),
              "read_slice_no_cache fallback succeeds");
        check(std::memcmp(reread.data(), out_dio.data(), slice_len) == 0,
              "mapping remains bit-exact after drop_clean_pages");
    }

    // 5) Closing DirectFile + unmapping releases all OS file handles (removable on Windows)
    df_dio.close();
    df_buf.close();
    gf->unmap_files();
    check(!df_dio.is_open() && !gf->is_mapped(), "handles closed and file unmapped");
    const bool removed = std::filesystem::remove(path, ec);
    check(removed && !ec, "file removable after DirectFile::close + unmap_files");
}

void test_direct_disable_fallback_partial_and_overlap() {
    ScopedTempDir td("nc_test_tiers_fb");
    const auto path = write_pattern_gguf(td.path / "fallback_2m.gguf", 2u << 20, 0xabcdef0123456789ull);

    auto gf = nc::gguf_model_file::open(path.string());
    const uint8_t * base  = gf->part_data(0);
    const uint64_t  fsize = gf->part_size(0);
    check(base != nullptr && fsize > (2u << 20), "fallback test gguf opened");

    // 1) Immediate (mode 1) and pending (mode 2) unsupported direct errors must switch to a real
    // buffered handle (bh_ / bfd_), never reusing an unbuffered primary handle for unaligned reads.
    for (int mode : {1, 2}) {
        nc::tiers::DirectFile df;
        check(df.open(path.string(), fsize, /*want_direct=*/true),
              mode == 1 ? "fallback mode 1: open" : "fallback mode 2: open");
        const bool primary_unbuf = df.primary_is_unbuffered();
        df.set_test_direct_fail_mode(mode);

        // Unaligned offset, unaligned length, unaligned destination pointer: would fail on FILE_FLAG_NO_BUFFERING h_!
        std::vector<uint8_t> buf(50000 + 7u, 0x33u);
        uint8_t * unaligned_dst = buf.data() + 3u;
        const bool ok_u = df.read_at(unaligned_dst, 50000, 13);
        check(ok_u && std::memcmp(unaligned_dst, base + 13, 50000) == 0,
              mode == 1 ? "immediate direct error falls back to buffered unaligned read"
                        : "pending direct error falls back to buffered unaligned read");
        check(!df.is_direct(),
              mode == 1 ? "immediate direct error disables direct_" : "pending direct error disables direct_");
        if (primary_unbuf) {
            check(df.has_buffered_handle(),
                  mode == 1 ? "immediate direct error opens dedicated buffered handle"
                            : "pending direct error opens dedicated buffered handle");
        }

        // Subsequent unaligned reads (after direct_ is already false) must still use the buffered handle.
        std::vector<uint8_t> buf2(7777 + 5u, 0x44u);
        const bool ok_u2 = df.read_at(buf2.data() + 1u, 7777, fsize - 7777);
        check(ok_u2 && std::memcmp(buf2.data() + 1u, base + (fsize - 7777), 7777) == 0,
              mode == 1 ? "subsequent unaligned read after immediate disable succeeds"
                        : "subsequent unaligned read after pending disable succeeds");
        df.close();
    }

    // 2) Short partial reads loop to completion in both aligned direct and buffered modes, and stop on zero progress.
    {
        nc::tiers::DirectFile df;
        check(df.open(path.string(), fsize, /*want_direct=*/true), "partial read test: open");
        df.set_test_max_read_chunk(4096u);
        nc::tiers::AlignedBounce ab;
        const size_t len = 128u << 10;
        uint8_t * dst_a = ab.get(len, 4096u);
        check(dst_a != nullptr && df.read_at(dst_a, len, 4096u) && std::memcmp(dst_a, base + 4096u, len) == 0,
              "short partial aligned direct read completes bit-exact");

        // Trigger fallback to buffered and force short unaligned 1337-byte chunks.
        df.set_test_direct_fail_mode(1);
        df.set_test_max_read_chunk(1337u);
        std::vector<uint8_t> buf(len + 9u, 0x77u);
        check(df.read_at(buf.data() + 5u, len, 777u) && std::memcmp(buf.data() + 5u, base + 777u, len) == 0,
              "short partial buffered unaligned read completes bit-exact");

        // Zero progress terminates immediately and returns false.
        df.set_test_zero_progress(true);
        check(!df.read_at(buf.data(), 4096u, 0u), "zero-progress read fails cleanly without looping");
        df.close();
    }

    // 3) Overlapping multi-threaded unaligned reads while direct I/O is disabled mid-flight.
    {
        nc::tiers::DirectFile df;
        check(df.open(path.string(), fsize, /*want_direct=*/true), "concurrent fallback: open");
        const bool primary_unbuf = df.primary_is_unbuffered();
        df.set_test_direct_fail_mode(1);

        std::atomic<int> bad{0};
        constexpr int kThreads = 8;
        constexpr int kIters   = 24;
        std::vector<std::thread> th;
        th.reserve(kThreads);
        for (int t = 0; t < kThreads; ++t) {
            th.emplace_back([&, t]() {
                std::vector<uint8_t> buf;
                for (int it = 0; it < kIters; ++it) {
                    const uint64_t h   = splitmix64((uint64_t) t * 7919ull + (uint64_t) it);
                    // Deliberately overlap the same [4096 .. 135168] hot range with unaligned offsets and lengths.
                    const uint64_t off = 4096ull + (h % 32768ull) + 1ull;
                    const size_t   len = 123u + (size_t) (splitmix64(h) % 65536ull);
                    buf.resize(len + 5u);
                    uint8_t * dst = buf.data() + (1u + (it % 3));
                    if (!df.read_at(dst, len, off) || std::memcmp(dst, base + off, len) != 0) {
                        bad.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            });
        }
        for (auto & x : th) { x.join(); }
        check(bad.load() == 0, "8-thread overlapping unaligned reads after direct disable bit-exact",
              "bad=" + std::to_string(bad.load()));
        check(!df.is_direct(), "concurrent direct disable leaves direct_ == false");
        if (primary_unbuf) {
            check(df.has_buffered_handle(), "concurrent direct disable opens dedicated buffered handle");
        }
        df.close();
    }

    gf->unmap_files();
}

void test_working_set_drop_behavior() {
    // Use a 48 MiB mapped file to verify incremental page release / direct I/O avoids working-set accumulation.
    ScopedTempDir td("nc_test_tiers_ws");
    const auto & tmp = td.path;
    const size_t sz_bytes = 48u << 20;
    const auto path = write_pattern_gguf(tmp / "ws_48m.gguf", sz_bytes, 0xfeedfacecafe0001ull);

    auto gf = nc::gguf_model_file::open(path.string());
    const nc::gguf_tensor * blob = gf->tensor("blob");
    check(blob != nullptr && blob->nbytes >= sz_bytes, "48 MiB test gguf mapped");

    nc::tiers::DirectFile df;
    check(df.open(path.string(), gf->part_size(0), /*want_direct=*/true), "48 MiB DirectFile opened");

    std::vector<uint8_t> stage(4u << 20);
    // Warm up stage buffer so its private pages are already in the working set before measuring.
    std::memset(stage.data(), 0x11, stage.size());

    const uint64_t ws_before_dio = process_working_set_bytes();
    uint64_t checksum_dio = 0;
    for (uint64_t off = 0; off < blob->nbytes; off += stage.size()) {
        const size_t chunk = (size_t) std::min<uint64_t>(stage.size(), blob->nbytes - off);
        check(nc::tiers::read_slice_no_cache(&df, blob->data + off, blob->file_offset + off,
                                             stage.data(), chunk, /*allow_drop=*/true),
              "48 MiB streaming chunk read");
        checksum_dio += stage[0] + stage[chunk - 1];
    }
    const uint64_t ws_after_dio = process_working_set_bytes();

    // Now intentionally fault all 48 MiB of the mapped file into the active working set via naive memcpy,
    // then drop them with drop_clean_pages().
    uint64_t checksum_mmap = 0;
    for (uint64_t off = 0; off < blob->nbytes; off += stage.size()) {
        const size_t chunk = (size_t) std::min<uint64_t>(stage.size(), blob->nbytes - off);
        std::memcpy(stage.data(), blob->data + off, chunk);
        checksum_mmap += stage[0] + stage[chunk - 1];
    }
    const uint64_t ws_after_fault = process_working_set_bytes();
    nc::tiers::drop_clean_pages(blob->data, blob->nbytes);
    const uint64_t ws_after_drop = process_working_set_bytes();

    check(checksum_dio == checksum_mmap, "48 MiB streaming checksum matches mmap checksum");
    if (ws_before_dio > 0 && ws_after_fault > 0) {
        const int64_t dio_delta_mib   = (int64_t) (ws_after_dio - ws_before_dio) / (1024 * 1024);
        const int64_t fault_delta_mib = (int64_t) (ws_after_fault - ws_after_dio) / (1024 * 1024);
        const int64_t drop_freed_mib  = (int64_t) (ws_after_fault - ws_after_drop) / (1024 * 1024);
        std::cout << "ws_telemetry(48MiB): dio_delta=" << dio_delta_mib << " MiB"
                  << " fault_delta=" << fault_delta_mib << " MiB"
                  << " drop_freed=" << drop_freed_mib << " MiB"
                  << " is_direct=" << (df.is_direct() ? 1 : 0) << "\n";
#ifdef _WIN32
        check(df.is_direct(), "Windows 48 MiB DirectFile remains direct through non-aligned EOF");
#endif
        // Streaming read must not accumulate the 48 MiB mapped file in the active working set
        check(dio_delta_mib < 24, "streaming read avoids mapped working-set blowup",
              "dio_delta_mib=" + std::to_string(dio_delta_mib));
        // If naive fault grew working set by >=24 MiB, drop_clean_pages must reclaim at least half of it
        if (fault_delta_mib >= 24) {
            check(drop_freed_mib >= 16, "drop_clean_pages reclaims faulted mapped pages",
                  "drop_freed_mib=" + std::to_string(drop_freed_mib));
        }
    }

    df.close();
    gf->unmap_files();
}

// Optional multi-GB real-GGUF load-simulation benchmark (--bench-gguf <path> --ram-gib N --vram-gib M --mode <old|dio|drop>).
// Measures real OS working set, minimum available physical RAM, and throughput on Windows/Linux without needing a GPU.
int run_bench_gguf(const std::string & path, double vram_gib, double ram_gib, const std::string & mode) {
    auto avail_phys_bytes = []() -> uint64_t {
#ifdef _WIN32
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        return ::GlobalMemoryStatusEx(&ms) ? (uint64_t) ms.ullAvailPhys : 0ull;
#elif defined(__linux__)
        std::ifstream f("/proc/meminfo");
        std::string k;
        uint64_t v = 0;
        std::string u;
        while (f >> k >> v >> u) {
            if (k == "MemAvailable:") { return v * 1024ull; }
        }
        return 0ull;
#else
        return 0ull;
#endif
    };

    const uint64_t avail_start = avail_phys_bytes();
    auto gf = nc::gguf_model_file::open(path);
    std::vector<std::unique_ptr<nc::tiers::DirectFile>> dfs(gf->n_parts());
    const bool want_dio = (mode == "dio");
    for (size_t p = 0; p < gf->n_parts(); ++p) {
        dfs[p] = std::make_unique<nc::tiers::DirectFile>();
        (void) dfs[p]->open(gf->part_path(p), gf->part_size(p), want_dio);
    }

    const uint64_t vram_target = (uint64_t) (vram_gib * (double) (1ull << 30));
    const uint64_t ram_target  = (uint64_t) (ram_gib  * (double) (1ull << 30));
    const size_t   chunk_sz    = 16u << 20;

    // Reusable 16 MiB staging buffer (simulating VRAM H2D staging)
    nc::tiers::AlignedBounce stage_b;
    uint8_t * stage = stage_b.get(chunk_sz, 4096u);
    if (!stage) { std::cerr << "stage alloc failed\n"; return 2; }
    std::memset(stage, 0, chunk_sz);

    // Private RAM allocations simulating RAM-resident experts (interleaved with VRAM chunks, matching layer load)
    std::vector<uint8_t *> ram_blocks;
    auto free_ram = [&]() {
        for (uint8_t * p : ram_blocks) {
#ifdef _WIN32
            ::_aligned_free(p);
#else
            std::free(p);
#endif
        }
        ram_blocks.clear();
    };

    uint64_t vram_done = 0, ram_done = 0;
    uint64_t min_avail = avail_start;
    uint64_t peak_ws   = process_working_set_bytes();
    uint64_t checksum  = 0;
    const auto t0 = std::chrono::steady_clock::now();

    size_t part_idx = 0;
    uint64_t part_off = 0;
    auto next_slice = [&](size_t want, size_t & p_out, uint64_t & off_out, size_t & len_out) -> bool {
        while (part_idx < gf->n_parts()) {
            const uint64_t psz = gf->part_size(part_idx);
            if (part_off < psz) {
                p_out   = part_idx;
                off_out = part_off;
                len_out = (size_t) std::min<uint64_t>(want, psz - part_off);
                part_off += len_out;
                return true;
            }
            ++part_idx;
            part_off = 0;
        }
        // Wrap around if targets exceed file size
        part_idx = 0;
        part_off = 0;
        const uint64_t psz = gf->part_size(0);
        p_out   = 0;
        off_out = 0;
        len_out = (size_t) std::min<uint64_t>(want, psz);
        part_off = len_out;
        return len_out > 0;
    };

    auto do_read = [&](size_t p, uint64_t off, size_t len, uint8_t * dst) {
        const uint8_t * msrc = gf->part_data(p) + off;
        if (mode == "old") {
            std::memcpy(dst, msrc, len);
        } else if (mode == "drop") {
            std::memcpy(dst, msrc, len);
            nc::tiers::drop_clean_pages(msrc, len);
        } else {
            nc::tiers::read_slice_no_cache(dfs[p].get(), msrc, off, dst, len, /*allow_drop=*/true);
        }
    };

    // Interleave 1 VRAM chunk : 2 RAM chunks (mirrors ~1:2.5 VRAM:RAM expert ratio per layer)
    int step = 0;
    while (vram_done < vram_target || ram_done < ram_target) {
        const bool do_ram = (ram_done < ram_target) && (vram_done >= vram_target || (step % 3) != 0);
        ++step;
        size_t p = 0, len = 0;
        uint64_t off = 0;
        const size_t want = (size_t) std::min<uint64_t>(chunk_sz, do_ram ? (ram_target - ram_done) : (vram_target - vram_done));
        if (!next_slice(want, p, off, len)) { break; }
        if (do_ram) {
#ifdef _WIN32
            uint8_t * blk = static_cast<uint8_t *>(::_aligned_malloc(len, 4096u));
#else
            void * vp = nullptr;
            uint8_t * blk = (::posix_memalign(&vp, 4096u, len) == 0) ? static_cast<uint8_t *>(vp) : nullptr;
#endif
            if (!blk) {
                std::cerr << "RAM alloc failed at ram_done=" << (ram_done >> 20) << " MiB\n";
                break;
            }
            ram_blocks.push_back(blk);
            do_read(p, off, len, blk);
            checksum += blk[0] + blk[len - 1];
            ram_done += len;
        } else {
            do_read(p, off, len, stage);
            checksum += stage[0] + stage[len - 1];
            vram_done += len;
        }
        const uint64_t a = avail_phys_bytes();
        const uint64_t w = process_working_set_bytes();
        if (a > 0 && a < min_avail) { min_avail = a; }
        if (w > peak_ws) { peak_ws = w; }
    }

    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t ws_end_before_unmap = process_working_set_bytes();
    const uint64_t avail_end_before_unmap = avail_phys_bytes();

    dfs.clear();
    gf->unmap_files();
    const uint64_t ws_after_unmap = process_working_set_bytes();
    const uint64_t avail_after_unmap = avail_phys_bytes();
    const double total_gib = (double) (vram_done + ram_done) / (double) (1ull << 30);

    std::printf("bench mode=%s total=%.2fGiB (vram=%.2f ram=%.2f) time=%.2fs bw=%.2fGiB/s "
                "avail_start=%.2fGiB min_avail=%.2fGiB avail_end=%.2fGiB avail_unmap=%.2fGiB "
                "peak_ws=%.2fGiB ws_end=%.2fGiB ws_unmap=%.2fGiB csum=%llu\n",
                mode.c_str(), total_gib,
                (double) vram_done / (double) (1ull << 30),
                (double) ram_done / (double) (1ull << 30),
                secs, total_gib / std::max(1e-6, secs),
                (double) avail_start / (double) (1ull << 30),
                (double) min_avail / (double) (1ull << 30),
                (double) avail_end_before_unmap / (double) (1ull << 30),
                (double) avail_after_unmap / (double) (1ull << 30),
                (double) peak_ws / (double) (1ull << 30),
                (double) ws_end_before_unmap / (double) (1ull << 30),
                (double) ws_after_unmap / (double) (1ull << 30),
                (unsigned long long) checksum);
    free_ram();
    return 0;
}

void test_scoped_temp_dir_failure_preserves_sentinel() {
    ScopedTempDir outer("nc_tiers_sentinel_root");
#ifdef _WIN32
    const uint64_t pid = static_cast<uint64_t>(::_getpid());
#else
    const uint64_t pid = static_cast<uint64_t>(::getpid());
#endif
    const auto sentinel_dir  = outer.path / (std::string("nc_tiers_fail_") + std::to_string(pid));
    const auto sentinel_file = sentinel_dir / "sentinel.txt";
    std::error_code ec;
    check(std::filesystem::create_directory(sentinel_dir, ec) && !ec,
          "temp-dir test: create pre-existing PID-named sentinel directory");
    {
        std::ofstream f(sentinel_file, std::ios::binary);
        f << "KEEP-SENTINEL";
    }

    // 1. Exhausted attempts must throw cleanly and never fall back to removing the PID-named sentinel directory.
    bool threw_zero = false;
    try {
        ScopedTempDir bad("nc_tiers_fail", outer.path, /*max_attempts=*/0);
    } catch (const std::runtime_error &) {
        threw_zero = true;
    }
    check(threw_zero, "temp-dir failure (0 attempts): throws runtime_error instead of PID fallback");
    check(std::filesystem::exists(sentinel_file),
          "temp-dir failure (0 attempts): pre-existing PID-named sentinel survives untouched");
    {
        std::ifstream f(sentinel_file, std::ios::binary);
        std::string content;
        std::getline(f, content);
        check(content == "KEEP-SENTINEL", "temp-dir failure (0 attempts): sentinel contents unchanged");
    }

    // 2. Real OS create_directory failure (parent is a regular file) throws cleanly without touching parent or sentinel.
    const auto not_a_dir = outer.path / "not_a_dir.txt";
    {
        std::ofstream f(not_a_dir, std::ios::binary);
        f << "REGULAR-FILE";
    }
    bool threw_os = false;
    try {
        ScopedTempDir bad_os("nc_tiers_fail", not_a_dir, /*max_attempts=*/4);
    } catch (const std::runtime_error &) {
        threw_os = true;
    }
    check(threw_os, "temp-dir failure (non-directory parent): throws runtime_error");
    check(std::filesystem::exists(not_a_dir), "temp-dir failure (non-directory parent): regular file survives");
    check(std::filesystem::exists(sentinel_file), "temp-dir failure (non-directory parent): sentinel survives");
}

}  // namespace

int main(int argc, char ** argv) {
    std::string bench_gguf;
    std::string bench_mode = "dio";
    double bench_vram_gib = 8.0;
    double bench_ram_gib  = 16.0;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--bench-gguf") { bench_gguf = argv[++i]; }
        else if (arg == "--mode") { bench_mode = argv[++i]; }
        else if (arg == "--vram-gib") { bench_vram_gib = std::atof(argv[++i]); }
        else if (arg == "--ram-gib") { bench_ram_gib = std::atof(argv[++i]); }
    }
    if (!bench_gguf.empty()) {
        return run_bench_gguf(bench_gguf, bench_vram_gib, bench_ram_gib, bench_mode);
    }

    test_direct_file_parity_and_concurrency();
    test_direct_disable_fallback_partial_and_overlap();
    test_working_set_drop_behavior();
    test_scoped_temp_dir_failure_preserves_sentinel();
    std::cout << "nc_test_tiers_io: " << g_pass << " passed, " << g_fail << " failed\n";
    return g_fail == 0 ? 0 : 1;
}
