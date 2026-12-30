// tests/glm_slot_io_test.cpp - unit tests for maya::core::slot_io::SlotFileWriter / SlotFileReader
// (Linux O_DIRECT + buffered fallback, arbitrary unaligned header/payload/trailer byte exactness).
#include "glm_slot_io.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void run_roundtrip(const std::string& path, bool req_direct) {
    // Unaligned header (197 B) + large 4.5 MiB payload + unaligned trailer (311 B) — mimics MAYALST3!
    std::vector<uint8_t> hdr(197), payload((4u << 20) + 524288u + 13u), trailer(311);
    for (size_t i = 0; i < hdr.size(); ++i) hdr[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
    for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>((i * 131u ^ (i >> 7)) & 0xffu);
    for (size_t i = 0; i < trailer.size(); ++i) trailer[i] = static_cast<uint8_t>((i * 53u + 99u) & 0xffu);

    std::string err;
    maya::core::slot_io::SlotFileWriter w;
    check(w.open(path, req_direct, err), "SlotFileWriter::open");
    check(w.write(hdr.data(), hdr.size()), "write header");
    // Write payload in mixed chunk sizes (aligned 1 MiB + odd 333333 B + remainder).
    size_t pos = 0;
    const size_t steps[] = {1u << 20, 333333u, 2u << 20, payload.size()};
    for (size_t st : steps) {
        if (pos >= payload.size()) break;
        const size_t n = std::min(st, payload.size() - pos);
        check(w.write(payload.data() + pos, n), "write payload chunk");
        pos += n;
    }
    check(w.write(trailer.data(), trailer.size()), "write trailer");
    check(w.finish(err), "SlotFileWriter::finish");
    const uint64_t expected_total = hdr.size() + payload.size() + trailer.size();
    check(w.bytes_written() == expected_total, "exact bytes_written");
    check(std::filesystem::file_size(path) == expected_total, "exact on-disk file size");

    // Read back with BOTH direct=req_direct and direct=!req_direct to prove 100% cross-mode byte identity!
    for (bool read_direct : {req_direct, !req_direct}) {
        maya::core::slot_io::SlotFileReader r;
        check(r.open(path, read_direct, err), "SlotFileReader::open");
        std::vector<uint8_t> rh(hdr.size()), rp(payload.size());
        std::string rt;
        check(r.read(rh.data(), rh.size()), "read header");
        check(std::memcmp(rh.data(), hdr.data(), hdr.size()) == 0, "header bit-exact");
        size_t rpos = 0;
        const size_t rsteps[] = {777777u, size_t{2} << 20, payload.size()};
        for (size_t st : rsteps) {
            if (rpos >= payload.size()) break;
            const size_t n = std::min(st, payload.size() - rpos);
            check(r.read(rp.data() + rpos, n), "read payload chunk");
            rpos += n;
        }
        check(std::memcmp(rp.data(), payload.data(), payload.size()) == 0, "payload bit-exact");
        check(r.read_rest(rt), "read_rest trailer");
        check(rt.size() == trailer.size() && std::memcmp(rt.data(), trailer.data(), trailer.size()) == 0,
              "trailer bit-exact");
    }
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    const std::string tmp = (std::filesystem::temp_directory_path() / "maya_glm_slot_io_tmp.bin").string();
    const std::string cwd = "./maya_glm_slot_io_cwd.bin";
    run_roundtrip(tmp, false);
    run_roundtrip(tmp, true);   // exercises fallback if /tmp is tmpfs
    run_roundtrip(cwd, false);
    run_roundtrip(cwd, true);   // exercises Linux O_DIRECT on NVMe
    if (g_fail) {
        std::fprintf(stderr, "glm_slot_io_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("glm_slot_io_test: ok\n");
    return 0;
}
