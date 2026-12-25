// The link's exchange (src/core/glm_helper_link.cpp), CPU only: /proc/buddyinfo's free 2 MB blocks read aright (the
// zone's name is no count; orders 9 and up count, each by its size); the helper program's end of the exchange
// (xchg_map_huge) maps the block with the file's zeros in it and, where the machine has free 2 MB blocks, its pages
// whole in huge ones (else that one check is skipped, with the count printed); the lead's end (xchg_map), in a child
// process, reads what the helper's end wrote and the other way round.
#include "maya/core/glm_helper_link.hpp"

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <string>

namespace hl = maya::core::hlink;

namespace {
int fails = 0;
void expect(bool ok, const char* what, const std::string& detail = "") {
    if (!ok) {
        ++fails;
        std::fprintf(stderr, "FAIL %s %s\n", what, detail.c_str());
    }
}
}  // namespace

int main() {
    const size_t mb = (size_t) 1 << 20;
    const std::string buddy =
        "Node 0, zone      DMA      1      1      1      1      1      1      1      1      0      1      2 \n"
        "Node 0, zone    DMA32    256    297    820    572    341    195    112     94     87      0      0 \n"
        "Node 0, zone   Normal  72475  56984  31135  19437   8239   2658   1135     690     355      7      0 \n";
    // (DMA: one block of order 9 and two of order 10, 2 and 4 MB: 10 MB; DMA32: none of order 9, its 87 being order
    // 8's; Normal: 7 of order 9, 14 MB)
    const size_t want = 10 * mb + 14 * mb;
    const size_t got = hl::huge_free_in(buddy);
    expect(got == want, "buddyinfo's free 2 MB blocks: orders 9 and up of every zone, each by its size, the name and the lower orders no count",
           std::to_string(got) + " against " + std::to_string(want));
    expect(hl::huge_free_in("") == 0, "an empty buddyinfo");
    expect(hl::huge_free_in("Node 0, zone   Normal\n") == 0, "a zone without counts");
    size_t free_before = 0;
    expect(hl::huge_free_bytes(free_before), "/proc/buddyinfo is read");
    if (fails) return 1;

    const size_t bytes = 8 * mb + 4096;
    const int fd = hl::xchg_create(bytes);
    expect(fd >= 0, "xchg_create makes the exchange's file");
    if (fd < 0) return 1;
    expect(hl::xchg_map_huge(-1, bytes) == nullptr, "xchg_map_huge of no file");
    expect(hl::xchg_map(-1, bytes) == nullptr, "xchg_map of no file");
    unsigned char* helper = (unsigned char*) hl::xchg_map_huge(fd, bytes);
    expect(helper != nullptr, "xchg_map_huge maps the exchange");
    if (helper == nullptr) return 1;
    bool zeros = true;
    for (size_t off = 0; off + 4096 <= bytes; off += 4096) zeros = zeros && helper[off] == 0 && helper[off + 4095] == 0;
    expect(zeros, "the exchange holds the file's zeros");
    const long kb = hl::huge_mapped_kb(helper);
    expect(kb >= 0, "the figure of the mapping's pages in huge ones is read");
    // (the two edges of the mapping, a partial huge page each, may stay small)
    const size_t could = bytes >= 4 * mb ? bytes - 4 * mb : 0;
    if (free_before >= bytes + 64 * mb) {
        expect((size_t) kb * 1024 >= could, "with free 2 MB blocks the exchange's pages are whole in huge ones, its two edges apart",
               std::to_string(kb) + " kB in huge pages of " + std::to_string(bytes / 1024) + " kB, " +
                   std::to_string(free_before / mb) + " MB of free 2 MB blocks before");
    } else {
        std::printf("skipped the huge-page check: %zu MB of free 2 MB blocks before\n", free_before / mb);
    }
    if (fails) return 1;

    for (size_t off = 0; off + 4096 <= bytes; off += 4096)
        for (size_t i = 0; i < 4096; ++i) helper[off + i] = (unsigned char) (i * 7 + off / 4096 + 3);
    const pid_t child = fork();
    if (child == 0) {
        int bad = 0;
        const unsigned char* lead = (const unsigned char*) hl::xchg_map(fd, bytes);
        if (lead == nullptr) _exit(2);
        for (size_t off = 0; off + 4096 <= bytes && bad == 0; off += 4096)
            for (size_t i = 0; i < 4096; ++i)
                if (lead[off + i] != (unsigned char) (i * 7 + off / 4096 + 3)) ++bad;
        for (size_t i = 0; i < 4096; ++i) ((unsigned char*) lead)[i] = (unsigned char) (i * 11 + 5);
        _exit(bad == 0 ? 0 : 1);
    }
    int st = 0;
    expect(child > 0 && waitpid(child, &st, 0) == child && WIFEXITED(st) && WEXITSTATUS(st) == 0,
           "the lead's mapping reads the helper's end's bytes");
    bool back = true;
    for (size_t i = 0; i < 4096; ++i) back = back && helper[i] == (unsigned char) (i * 11 + 5);
    expect(back, "the helper's end reads what the lead's mapping wrote");
    if (fails == 0) std::printf("glm helper link test: ok (%zu kB of the exchange in huge pages)\n", kb < 0 ? 0 : (size_t) kb);
    return fails == 0 ? 0 : 1;
}
