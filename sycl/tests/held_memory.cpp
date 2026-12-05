// tests/held_memory.cpp - the port's held host memory on the card (include/maya/sycl_held_memory.hpp): sizes a tier
// piece has and sizes it does not (a byte, a page less one, a page, an odd count, an odd gibibyte fraction), each
// taken, filled with a pattern, read whole by the card and summed against the processor's own sum, freed and taken
// again; and a shared block of the helper link, whose memory file a second program inherits: the card reads what the
// processor wrote, a child program (this one started over) sums the same bytes through the inherited descriptor alone,
// the export's descriptor is not inherited, and more than one import is refused with a reason. Skips (exit 77) where
// the memory cannot be held on this machine; MAYA_HOST_HELD=0 skips too.
#include "maya/sycl_held_memory.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

unsigned long long processor_sum(const unsigned char* p, size_t bytes) {
    unsigned long long total = 0;
    for (size_t i = 0; i < bytes; ++i) total += p[i];
    return total;
}

unsigned long long card_sum(sycl::queue& q, const unsigned char* p, size_t bytes) {
    constexpr size_t stretch = size_t{16} << 20;
    const size_t n = (bytes + stretch - 1) / stretch;
    unsigned long long* parts = sycl::malloc_device<unsigned long long>(n, q);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const size_t begin = i[0] * stretch, end = std::min(bytes, begin + stretch);
            unsigned long long s = 0;
            for (size_t b = begin; b < end; ++b) s += p[b];
            parts[i[0]] = s;
        });
    }).wait_and_throw();
    std::vector<unsigned long long> back(n);
    q.memcpy(back.data(), parts, n * sizeof back[0]).wait_and_throw();
    sycl::free(parts, q);
    unsigned long long total = 0;
    for (unsigned long long v : back) total += v;
    return total;
}

int failures = 0;

void check(bool ok, const char* what, size_t bytes) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s (%zu bytes)\n", what, bytes);
    }
}

#ifdef __linux__
// The child a shared block's descriptors are handed to (this program again, --through-fd <fd> <bytes> <export fd>):
// the sum of the file's first `bytes` read through the inherited descriptor alone, and whether the export's descriptor
// is open in the child. Its one line is "<sum in hex> <o or c>".
int through_fd(int fd, size_t bytes, int export_fd) {
    std::vector<unsigned char> buf(size_t{1} << 20);
    unsigned long long total = 0;
    for (size_t at = 0; at < bytes;) {
        const ssize_t got = pread(fd, buf.data(), std::min(bytes - at, buf.size()), static_cast<off_t>(at));
        if (got <= 0) {
            std::printf("FAIL: the inherited descriptor gave no bytes at %zu: %s\n", at, std::strerror(errno));
            return 2;
        }
        for (ssize_t i = 0; i < got; ++i) total += buf[i];
        at += static_cast<size_t>(got);
    }
    std::printf("%llx %c\n", total, fcntl(export_fd, F_GETFD) != -1 ? 'o' : 'c');
    return 0;
}

// This program started again with a shared block's descriptors: the child's sum of the file and whether the export's
// descriptor was open there. The descriptors' numbers are written before the fork: between a fork and the exec the
// child makes only the calls a signal handler may.
std::pair<unsigned long long, bool> child_reads(int fd, size_t bytes, int export_fd) {
    char number[3][32];
    std::snprintf(number[0], sizeof number[0], "%d", fd);
    std::snprintf(number[1], sizeof number[1], "%zu", bytes);
    std::snprintf(number[2], sizeof number[2], "%d", export_fd);
    int to_parent[2];
    if (pipe(to_parent) != 0) return {1, true};
    const pid_t pid = fork();
    if (pid == 0) {
        if (dup2(to_parent[1], STDOUT_FILENO) == -1 || close(to_parent[0]) == -1 || close(to_parent[1]) == -1) _exit(126);
        execl("/proc/self/exe", "held_memory_test", "--through-fd", number[0], number[1], number[2], static_cast<char*>(nullptr));
        _exit(127);
    }
    close(to_parent[1]);
    std::string out;
    char buf[256];
    ssize_t n;
    while ((n = read(to_parent[0], buf, sizeof buf)) > 0) out.append(buf, static_cast<size_t>(n));
    close(to_parent[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    unsigned long long sum = 1;
    char flag = 'o';
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || std::sscanf(out.c_str(), "%llx %c", &sum, &flag) != 2) {
        ++failures;
        std::printf("FAIL: the program started with the descriptors did not answer (status %d): %s\n", status,
                    out.c_str());
        return {1, true};
    }
    return {sum, flag == 'o'};
}
#endif

}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef __linux__
    if (argc == 5 && std::strcmp(argv[1], "--through-fd") == 0)
        return through_fd(std::atoi(argv[2]), static_cast<size_t>(std::atoll(argv[3])), std::atoi(argv[4]));
#else
    (void) argc;
    (void) argv;
#endif
    sycl::queue q{sycl::property::queue::in_order{}};
    if (!maya::gpuport::host_memory_can_be_held(q)) {
        std::printf("SKIP: host memory cannot be held on this machine (not Linux, no /dev/udmabuf for this account, "
                    "no Level Zero runtime under SYCL, or MAYA_HOST_HELD=0)\n");
        return 77;
    }
    const int64_t piece = maya::gpuport::held_piece_mb(q);
    std::printf("%s; a piece of at most %lld MiB\n", q.get_device().get_info<sycl::info::device::name>().c_str(),
                (long long) piece);
    check(piece > 0 && piece <= 16384, "the piece is larger than a card's allocation or none", 0);
    const size_t odd_gib = static_cast<size_t>(0.3333 * 1073741824.0);
    const size_t sizes[] = {1, 4095, 4096, 12345, 300000, (size_t{64} << 20) | 1, odd_gib};
    for (const size_t bytes : sizes) {
        unsigned char* p = static_cast<unsigned char*>(maya::gpuport::held_malloc(bytes, q));
        check(p != nullptr, "no memory given", bytes);
        if (p == nullptr) break;
        check(maya::gpuport::is_held(p), "the memory is the runtime's own, not held", bytes);
        bool zeroed = true;
        for (size_t i = 0; i < bytes; ++i) zeroed = zeroed && p[i] == 0;
        check(zeroed, "the memory did not come zeroed", bytes);
        for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<unsigned char>(i * 131 + 7);
        const unsigned long long mine = processor_sum(p, bytes);
        const unsigned long long theirs = card_sum(q, p, bytes);
        check(theirs == mine, "the card's sum of the memory is not the processor's", bytes);
        maya::gpuport::held_free(p, q);
        p = static_cast<unsigned char*>(maya::gpuport::held_malloc(bytes, q));
        check(p != nullptr && maya::gpuport::is_held(p), "freed, the memory could not be taken again", bytes);
        if (p == nullptr) break;
        bool zeroed_again = true;
        for (size_t i = 0; i < bytes; i += 4097) zeroed_again = zeroed_again && p[i] == 0;
        check(zeroed_again, "taken again, the memory is not zeroed", bytes);
        maya::gpuport::held_free(p, q);
        maya::gpuport::held_free(nullptr, q);
        std::printf("  %zu bytes: held, zeroed, the card's sum %llx = the processor's, freed and taken again\n", bytes,
                    mine);
    }
#ifdef __linux__
    // a shared block of the helper link: its memory file is a second program's to inherit, its memory the card's to read
    {
        const size_t bytes = (size_t{3} << 20) + 12345;
        int fd = -1, export_fd = -1;
        const char* why = nullptr;
        unsigned char* p = static_cast<unsigned char*>(maya::gpuport::held_shared_malloc(bytes, q, fd, &why));
        check(p != nullptr, why, bytes);
        if (p != nullptr) {
            check(fd >= 0 && (fcntl(fd, F_GETFD) & FD_CLOEXEC) == 0, "the shared block's descriptor is closed at an exec",
                  bytes);
            {
                std::lock_guard<std::mutex> lk(maya::gpuport::detail::held_mutex());
                export_fd = maya::gpuport::detail::held_buffers()[p].export_handle;
            }
            check(export_fd >= 0 && (fcntl(export_fd, F_GETFD) & FD_CLOEXEC) != 0,
                  "the export's descriptor is not closed at an exec", bytes);
            for (size_t i = 0; i < bytes; ++i) p[i] = static_cast<unsigned char>(i * 31 + 3);
            const unsigned long long mine = processor_sum(p, bytes);
            check(card_sum(q, p, bytes) == mine, "the card's sum of the shared memory is not the processor's", bytes);
            const auto [theirs, export_open] = child_reads(fd, bytes, export_fd);
            check(theirs == mine, "a program that inherited the descriptor summed other bytes", bytes);
            check(!export_open, "the export's descriptor was inherited by the other program", bytes);
            maya::gpuport::held_free(p, q);
            const int still = fcntl(fd, F_GETFD);
            check(still == -1 && errno == EBADF, "freed, the shared block's descriptor is open still", bytes);
            std::printf("  a shared block of %zu bytes: the card's sum %llx = the processor's = a second program's through "
                        "the inherited descriptor\n", bytes, mine);
        }
        const size_t most = static_cast<size_t>(q.get_device().get_info<sycl::info::device::max_mem_alloc_size>());
        int refused_fd = 0;
        const char* refused_why = nullptr;
        const void* refused = maya::gpuport::held_shared_malloc(most + 4096, q, refused_fd, &refused_why);
        check(refused == nullptr && refused_fd == -1 && refused_why != nullptr && refused_why[0] != '\0',
              "more than the card's largest import was taken, or refused without a reason", most + 4096);
    }
#endif
    if (failures != 0) {
        std::printf("FAIL: %d check(s) failed\n", failures);
        return 1;
    }
    std::printf("PASS: held host memory, %zu sizes%s\n", sizeof sizes / sizeof sizes[0],
#ifdef __linux__
                ", and a shared block for the helper link"
#else
                ""
#endif
    );
    return 0;
}
