// maya-ds4's Engram reader (src/ds4/ds4_engram_io.hpp): a batch read ahead (submit low) waits behind the others - a
// prompt's next part's rows behind the decode's - and every read gives the file's bytes either way.  A file in the
// temp folder, the reader's own threads; no model, no GPU.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_engram_io.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <unistd.h>
#include <vector>

using maya::ds4::EgBatch;
using maya::ds4::EgRead;
using maya::ds4::EgReader;

namespace {

constexpr uint32_t kRow = 64;
std::vector<uint8_t> data;

// n rows of the file into dst, row i from a hashed offset
void fill(EgBatch& b, std::vector<uint8_t>& dst, int n, uint64_t salt) {
    dst.assign((size_t) n * kRow, 0);
    b.clear();
    for (int i = 0; i < n; ++i) {
        EgRead r;
        r.file = 0;
        r.off = ((uint64_t) i * 2654435761u + salt) % (data.size() - kRow);
        r.n = kRow;
        r.dst = dst.data() + (size_t) i * kRow;
        b.reads.push_back(r);
    }
}
bool same(const EgBatch& b) {
    for (size_t i = 0; i < b.reads.size(); ++i)
        if (!b.ok[i] || std::memcmp(b.reads[i].dst, data.data() + b.reads[i].off, kRow) != 0) return false;
    return true;
}

}  // namespace

int main() {
    char name[] = "/tmp/maya-engram-reader-XXXXXX";
    const int fd = mkstemp(name);
    assert(fd >= 0);
    close(fd);
    data.resize(4 << 20);
    for (size_t i = 0; i < data.size(); ++i) data[i] = (uint8_t) ((i * 131) ^ (i >> 9));
    {
        std::ofstream f(name, std::ios::binary);
        f.write((const char*) data.data(), (std::streamsize) data.size());
    }
    // one thread: a large batch read ahead, then a small one asked for - the small one is done first (it waits for at
    // most the job the thread is on), the large one after it; both the file's bytes
    {
        EgReader rd;
        rd.start({name}, 1);
        auto ahead = std::make_unique<EgBatch>();
        auto now = std::make_unique<EgBatch>();
        std::vector<uint8_t> a, b;
        fill(*ahead, a, 20000, 7);
        fill(*now, b, 64, 99);
        rd.submit(*ahead, true);
        rd.submit(*now);
        rd.wait(*now);
        rd.wait(*ahead);
        assert(same(*now) && same(*ahead));
        assert(now->t1.load() <= ahead->t1.load());
        rd.stop();
    }
    // several threads: batches read ahead alone (nothing else queued) are read at once; mixed ones all land
    {
        EgReader rd;
        rd.start({name}, 4);
        std::vector<std::unique_ptr<EgBatch>> bs;
        std::vector<std::vector<uint8_t>> dst(6);
        for (int i = 0; i < 6; ++i) {
            bs.emplace_back(new EgBatch());
            fill(*bs.back(), dst[(size_t) i], 3000 + 500 * i, (uint64_t) i * 1000003u);
            rd.submit(*bs.back(), i % 2 == 0);
        }
        for (auto& b : bs) rd.wait(*b);
        for (auto& b : bs) assert(same(*b));
        auto alone = std::make_unique<EgBatch>();
        std::vector<uint8_t> c;
        fill(*alone, c, 5000, 12345);
        rd.submit(*alone, true);
        rd.wait(*alone);
        assert(same(*alone));
        auto none = std::make_unique<EgBatch>();   // (an empty batch: done at once, either queue)
        rd.submit(*none, true);
        rd.wait(*none);
        rd.stop();
    }
    std::remove(name);

    // O_DIRECT path (Linux): test single-row reads (raw + mx8) and coalesced zone reads on an NVMe-backed file
    // in the current working directory (falls back transparently to buffered on tmpfs), verifying bit-exact bytes.
    {
        const std::string dpath = "./maya-engram-direct-test.bin";
        {
            std::ofstream f(dpath, std::ios::binary | std::ios::trunc);
            f.write((const char*) data.data(), (std::streamsize) data.size());
        }
        EgReader rd;
        rd.start({dpath}, 4, {1});
        auto b_raw = std::make_unique<EgBatch>();
        std::vector<uint8_t> dst_raw;
        fill(*b_raw, dst_raw, 512, 424242);
        rd.submit(*b_raw);
        rd.wait(*b_raw);
        assert(same(*b_raw));

        // Coalesced zone reads (exercises 512B-aligned zone offsets that are not 4 KiB-aligned under Linux O_DIRECT).
        auto b_zone = std::make_unique<EgBatch>();
        std::vector<uint8_t> dst_zone(256 * kRow, 0);
        for (int i = 0; i < 256; ++i) {
            EgRead r;
            r.file = 0;
            r.off = 512u + (uint64_t) i * 192u;   // starts at offset 512 (non-4K aligned), dense enough to form zones
            r.n = kRow;
            r.dst = dst_zone.data() + (size_t) i * kRow;
            b_zone->reads.push_back(r);
        }
        rd.submit_zones(*b_zone, 65536);
        rd.wait(*b_zone);
        assert(same(*b_zone));

        // MXFP8 33-byte [scale, 32 codes] row unpack via O_DIRECT.
        auto b_mx = std::make_unique<EgBatch>();
        constexpr uint32_t kMxGroups = 16;
        constexpr uint32_t kMxRow = kMxGroups * 33;
        std::vector<uint8_t> mx_codes(64 * kMxGroups * 32, 0), mx_scales(64 * kMxGroups, 0);
        for (int i = 0; i < 64; ++i) {
            EgRead r;
            r.file = 0;
            r.off = 777u + (uint64_t) i * 4099u;
            r.n = kMxRow;
            r.dst = mx_codes.data() + (size_t) i * kMxGroups * 32;
            r.scales = mx_scales.data() + (size_t) i * kMxGroups;
            r.mx8 = true;
            b_mx->reads.push_back(r);
        }
        rd.submit(*b_mx);
        rd.wait(*b_mx);
        for (int i = 0; i < 64; ++i) {
            assert(b_mx->ok[(size_t) i] == 1);
            const uint8_t* ref = data.data() + b_mx->reads[(size_t) i].off;
            for (uint32_t k = 0; k < kMxGroups; ++k) {
                assert(mx_scales[(size_t) i * kMxGroups + k] == ref[(size_t) k * 33]);
                assert(std::memcmp(mx_codes.data() + ((size_t) i * kMxGroups + k) * 32, ref + (size_t) k * 33 + 1, 32) == 0);
            }
        }
        rd.stop();
        std::remove(dpath.c_str());
    }
    std::printf("ds4_engram_reader_test: all checks passed\n");
    return 0;
}
