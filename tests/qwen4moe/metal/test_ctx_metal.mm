// Project Maya - qwen4moe
//
// test_ctx_metal.mm - the Metal device context (src/qwen4moe/metal/q4m_ctx.h; docs/qwen4moe/GPU_DESIGN.md 5.7): the
// device's facts, memory of both kinds by its addresses, copies in every direction (pageable uploads through the
// staging ring and around it, downloads, device to device, pinned), fills, the order of a queue across command
// buffers, events between the two queues, the barriers inside a command buffer, a read-only file mapping read in place
// (map_host), refusals (host_mapped, a second device, peers, graphs, a kernel the library lacks, too much group-local
// memory), and a kernel through launch. Without a Metal GPU of family Apple7 on macOS 27 it skips (exit 77).

#include "metal/q4m_args.h"
#include "metal/q4m_ctx.h"

#include "q4_gguf.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

bool throws(const std::function<void()> & f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> v(n);
    uint32_t             x = seed;
    for (auto & b : v) {
        x = x * 1664525u + 1013904223u;
        b = (uint8_t) (x >> 24);
    }
    return v;
}

// the context alone: every kernel family refused
struct ctx_only final : q4m_ops_base {
    using q4m_ops_base::q4m_ops_base;
#define Q4M_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("ctx_only: no " #name); }
    Q4_DEV_FAMILIES(Q4M_STUB)
#undef Q4M_STUB
};

}  // namespace

int main() {
    std::unique_ptr<q4m_ops_base> ops;
    try {
        ops = std::make_unique<ctx_only>(std::vector<int>{});
    } catch (const q4::error & e) {
        std::printf("SKIP %s\n", e.what());
        return 77;
    }
    q4m_ops_base &    o  = *ops;
    const q4_dev_info di = o.info(0);
    std::printf("device: %s (%s), %d cores, %.1f GiB working set, largest buffer %.1f GiB, %llu bytes group-local\n",
                di.name.c_str(), di.arch.c_str(), di.n_cu, di.mem_total / 1073741824.0, di.max_alloc / 1073741824.0,
                (unsigned long long) di.lds_max);
    check(o.n_devices() == 1 && di.backend == "metal" && di.warp == 32 && di.integrated && !di.graphs,
          "info: one device, metal, width 32, integrated, no graphs");
    check(di.lds_max >= 32768 && di.mem_total > 0 && di.max_alloc > 0, "info: limits reported");

    const q4_launch lc{ 0, q4_queue_compute }, lq{ 0, q4_queue_copy };

    // memory and copies
    const size_t n   = (size_t) 3 << 20;  // above no ring limit; a second case below passes the ring
    auto         src = pattern(n, 7);
    void *       d0  = o.alloc(0, n, q4_mem::device);
    void *       d1  = o.alloc(0, n, q4_mem::device);
    void *       pin = o.alloc(0, n, q4_mem::host_pinned);
    check(d0 != nullptr && d1 != nullptr && pin != nullptr && o.host_view(pin) == pin, "alloc: device and pinned");
    o.copy(lc, d0, src.data(), n);                // pageable -> device (staging ring)
    o.copy(lc, d1, d0, n);                        // device -> device
    o.copy(lc, pin, d1, n);                       // device -> pinned
    std::vector<uint8_t> back(n, 0);
    o.sync(lc);
    check(std::memcmp(pin, src.data(), n) == 0, "copy: pageable -> device -> device -> pinned");
    o.copy(lc, back.data(), d1, n);  // device -> pageable (synchronous)
    check(back == src, "copy: device -> pageable");
    src.assign(n, 0);  // the ring copied the source: reusing it at once changes nothing
    std::vector<uint8_t> again(n, 0);
    o.copy(lc, again.data(), d0, n);
    check(again == back, "copy: the source may be reused once the call returns");

    // a copy above the staging ring (16 MiB): drained, then written directly
    const size_t big  = (size_t) 40 << 20;
    auto         bsrc = pattern(big, 11);
    void *       db   = o.alloc(0, big, q4_mem::device);
    o.copy(lc, db, bsrc.data(), big);
    std::vector<uint8_t> bback(big, 0);
    o.copy(lc, bback.data(), db, big);
    check(bback == bsrc, "copy: 40 MiB through and around the ring");

    // offsets inside allocations, odd sizes and alignments
    auto odd = pattern(1001, 3);
    o.copy(lc, static_cast<uint8_t *>(d0) + 13, odd.data(), odd.size());
    o.copy(lc, static_cast<uint8_t *>(pin) + 7, static_cast<uint8_t *>(d0) + 13, odd.size());
    o.sync(lc);
    check(std::memcmp(static_cast<uint8_t *>(pin) + 7, odd.data(), odd.size()) == 0, "copy: unaligned offsets");

    // fills
    o.fill(lc, d0, 0xab, n);
    o.fill(lc, static_cast<uint8_t *>(d0) + 5, 0x00, 11);
    o.copy(lc, back.data(), d0, n);
    bool fill_ok = true;
    for (size_t i = 0; i < n; ++i) {
        fill_ok = fill_ok && back[i] == ((i >= 5 && i < 16) ? 0x00 : 0xab);
    }
    check(fill_ok, "fill: whole and partial, unaligned");
    std::vector<uint8_t> host(64, 1);
    o.fill(lc, host.data(), 0x5a, host.size());
    check(host == std::vector<uint8_t>(64, 0x5a), "fill: pageable memory");

    // the order of one queue over many command buffers, and events between the queues
    bool order_ok = true;
    for (int r = 0; r < 20; ++r) {
        const uint8_t v = (uint8_t) (r + 1);
        o.fill(lq, d1, v, n);                    // the copy queue writes d1
        const int ev = o.event_record(lq);
        o.event_wait(lc, ev);                    // the compute queue waits for it, then reads it
        o.copy(lc, pin, d1, n);
        const int ev2 = o.event_record(lc);
        while (!o.event_done(ev2)) {
        }
        order_ok = order_ok && static_cast<uint8_t *>(pin)[0] == v && static_cast<uint8_t *>(pin)[n - 1] == v;
        o.event_free(ev);
        o.event_free(ev2);
    }
    check(order_ok, "events: the compute queue sees the copy queue's work after event_wait (20 rounds)");
    check(o.live_events() == 0, "events: freed");

    // barriers inside one command buffer (q4m_ctx.h, "Order"): copies and fills name their ranges, so a launch waits
    // only for one that writes what it reads, or reads or writes what it writes. Each case runs 10 rounds of 3 MiB,
    // which a missing barrier would race.
    {
        const size_t         m    = n / 4;  // four quarters of d0: a, b, c, e
        uint8_t * const      q0   = static_cast<uint8_t *>(d0);
        uint8_t * const      qa   = q0, *qb = q0 + m, *qc = q0 + 2 * m, *qe = q0 + 3 * m;
        std::vector<uint8_t> out(m);
        bool                 chain_ok = true, fan_ok = true, war_ok = true, unnamed_ok = true;
        uint64_t             chain_b = 0, fan_b = 0, war_b = 0, unnamed_b = 0;
        for (int r = 0; r < 10; ++r) {
            const auto pa = pattern(m, 100 + (uint32_t) r);
            o.copy(lc, qa, pa.data(), m);
            o.sync(lc);
            uint64_t b0 = o.barriers();
            o.copy(lc, qb, qa, m);  // a -> b -> c -> e: each reads what the one before wrote
            o.copy(lc, qc, qb, m);
            o.copy(lc, qe, qc, m);
            chain_b += o.barriers() - b0;
            o.copy(lc, out.data(), qe, m);
            chain_ok = chain_ok && out == pa;

            o.fill(lc, q0 + m, 0, 3 * m);
            o.sync(lc);
            b0 = o.barriers();
            o.copy(lc, qb, qa, m);  // a -> b, a -> c, a -> e: one source, three destinations
            o.copy(lc, qc, qa, m);
            o.copy(lc, qe, qa, m);
            fan_b += o.barriers() - b0;
            for (uint8_t * q : { qb, qc, qe }) {
                o.copy(lc, out.data(), q, m);
                fan_ok = fan_ok && out == pa;
            }

            b0 = o.barriers();
            o.copy(lc, qc, qb, m);       // reads b
            o.fill(lc, qb, 0x77, m);     // then writes b: after the read
            war_b += o.barriers() - b0;
            o.copy(lc, out.data(), qc, m);
            war_ok = war_ok && out == pa;

            q4m_copy_args ca;  // the copy kernel through launch, naming nothing: a barrier before and after
            ca.dst = qe;
            ca.src = qa;
            ca.n   = m;
            o.fill(lc, qe, 0, m);
            b0 = o.barriers();
            o.launch(lc, "q4m_copy", q4m_grid{ 256u, 1u, 1u }, q4m_bytes_nt, 0, ca);
            o.copy(lc, qc, qe, m);
            unnamed_b += o.barriers() - b0;
            o.copy(lc, out.data(), qc, m);
            unnamed_ok = unnamed_ok && out == pa;
        }
        check(chain_ok && chain_b == 20, "barriers: a chain of three copies, a barrier between each two (" +
                                             std::to_string(chain_b) + " in 10 rounds)");
        check(fan_ok && fan_b == 0, "barriers: three copies of one source, none between them (" +
                                        std::to_string(fan_b) + " in 10 rounds)");
        check(war_ok && war_b == 10, "barriers: a fill after a copy that reads its range waits (" +
                                         std::to_string(war_b) + " in 10 rounds)");
        check(unnamed_ok && unnamed_b == 20, "barriers: a launch naming nothing, a barrier before and after (" +
                                                 std::to_string(unnamed_b) + " in 10 rounds)");
    }

    // map_host: a file mapped read-only, read by the device where it is (the weights' path), from an odd offset
    {
        const size_t fbytes = ((size_t) 1 << 20) + 777;  // whole pages and a tail
        const auto   fsrc   = pattern(fbytes, 19);
        const char * tmp    = std::getenv("TMPDIR");
        std::string  path   = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/q4m_map_XXXXXX";
        const int    fd     = mkstemp(path.data());
        const bool   wrote  = fd >= 0 && write(fd, fsrc.data(), fbytes) == (ssize_t) fbytes;
        void *       fm     = wrote ? mmap(nullptr, fbytes, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        check(fm != MAP_FAILED, "map_host: a file mapped read-only");
        if (fm != MAP_FAILED) {
            const size_t   off = 4096 + 37, len = fbytes - off - 5;
            const uint8_t * hp = static_cast<const uint8_t *>(fm) + off;
            void *          dm = o.map_host(0, hp, len);
            check(dm != nullptr && o.host_view(dm) == hp, "map_host: a GPU address for the bytes, the host's in view");
            if (dm != nullptr) {
                o.copy(lc, d0, dm, len);  // the device reads the mapping (a copy kernel)
                std::vector<uint8_t> got(len, 0);
                o.copy(lc, got.data(), d0, len);
                check(std::memcmp(got.data(), fsrc.data() + off, len) == 0, "map_host: the device reads the file's bytes");
                o.release(0, dm, q4_mem::device);
            }
            munmap(fm, fbytes);
        }
        if (fd >= 0) {
            close(fd);
            unlink(path.c_str());
        }
    }

    // refusals
    check(throws([&] { o.alloc(0, 64, q4_mem::host_mapped); }), "refused: host_mapped");
    check(throws([&] { o.alloc(1, 64, q4_mem::device); }), "refused: device 1");
    check(throws([&] { o.copy_peer(0, d0, 0, d1, 16); }), "refused: copy_peer");
    check(throws([&] { o.graph_begin(lc); }), "refused: graphs");
    check(throws([&] { o.launch(lc, "q4m_no_such_kernel", q4m_grid{}, 64, 0, nullptr, 0); }),
          "refused: a kernel the library lacks");
    check(throws([&] { o.launch(lc, "q4m_copy", q4m_grid{}, 64, di.lds_max + 16, nullptr, 0); }),
          "refused: more group-local memory than the device has");
    check(throws([&] { o.launch(lc, "q4m_selftest_64", q4m_grid{}, 128, 0, nullptr, 0); }),
          "refused: more threads than the kernel was built for");
    check(o.has_kernel("q4m_norm_row") && o.has_kernel("q4m_gemv_Q4_K_8") && !o.has_kernel("q4m_nope"),
          "has_kernel");

    for (void * p : { d0, d1, db }) {
        o.release(0, p, q4_mem::device);
    }
    o.release(0, pin, q4_mem::host_pinned);
    std::printf("%s: %d failure(s), %llu kernels launched\n", failures ? "FAILED" : "PASSED", failures,
                (unsigned long long) o.launches());
    return failures ? 1 : 0;
}
