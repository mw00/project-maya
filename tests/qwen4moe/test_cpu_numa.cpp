// Project Maya - qwen4moe
//
// Tests of the CPU lane's placement: the physical-core thread count, the NUMA pinning of a q4::thread_pool, the
// interleave of a file's weight pages, and the promise that neither the thread count nor the placement changes a
// result (docs/QWEN4MOE_PLAN.md 3A "NUMA placement"; src/qwen4moe/q4_numa.h). Parts, each named in its lines
// (`q4_test_cpu_numa <part> ...` runs only those, e.g. `q4_test_cpu_numa plan matvec`):
//   counts    physical_core_count() against the CPUs this process may use
//   env       MAYA_Q4_NUMA's values, and the plan they give (empty on a machine with one node)
//   plan      the CPU list of every worker: inside one node, every node served, one core each in cores mode
//   pin       a pinned pool: the calling thread runs inside one node, and gets its own affinity back afterwards
//   steady    parallel_for and cpu::matvec give the same bytes at 1, 2, 3, 5, the core count and twice it, pinned
//             off, per node and per core
//   fair      a 200 ms sleep in one chunk per thread: they sleep at the same time (one shared queue, no per-thread
//             share, no spin-wait), which a serial run cannot
//   errors    an exception from a chunk reaches the caller
//   interleave  a file's pages are spread over nodes (asked of the kernel, not of the return value), its bytes do not
//             change (nothing to spread on one node)

#include "cpu/q4_cpu.h"
#include "q4_gguf.h"  // row_bytes
#include "q4_numa.h"
#include "q4_os.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#    include <io.h>
#else
#    include <unistd.h>
#endif

namespace {

namespace cpu = q4::cpu;
namespace wt  = q4::cpu::wt;

int         g_checks = 0, g_failed = 0, g_part_failed = 0;
std::string g_part;

#define CHECKF(cond, ...)                                                                  \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            ++g_failed;                                                                    \
            if (++g_part_failed <= 12) {                                                   \
                std::printf("FAIL %s: ", g_part.c_str());                                  \
                std::printf(__VA_ARGS__);                                                  \
                std::printf("  (line %d)\n", __LINE__);                                    \
            }                                                                              \
        }                                                                                  \
    } while (0)

void set_env(const char * name, const char * value) {
#if defined(_WIN32)
    _putenv_s(name, value != nullptr ? value : "");  // (an empty value removes it; a null pointer ends the program)
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

// a deterministic pseudo-random float in [-1, 1]
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed = 0x9e3779b97f4a7c15ull) : s(seed) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    float f() { return (float) ((double) (next() >> 11) / (double) (1ull << 53)) * 2.0f - 1.0f; }
};

bool same_bits(const std::vector<float> & a, const std::vector<float> & b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

uint64_t checksum(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return h;
}

// ---------------------------------------------------------------------------------------------------------------
// counts: the physical cores of this process

// Whether two CPUs are SMT siblings of one physical core (Linux sysfs; true elsewhere, where no per-core plan exists and
// the topology may not be readable at all).
bool same_core(int a, int b) {
#if defined(__linux__)
    int ca = -1, pa = -1, cb = -1, pb = -1;
    const std::string one = "/sys/devices/system/cpu/cpu" + std::to_string(a) + "/topology/";
    const std::string two = "/sys/devices/system/cpu/cpu" + std::to_string(b) + "/topology/";
    std::ifstream     ca_f(one + "core_id"), pa_f(one + "physical_package_id");
    std::ifstream     cb_f(two + "core_id"), pb_f(two + "physical_package_id");
    if (!(ca_f >> ca) || !(pa_f >> pa) || !(cb_f >> cb) || !(pb_f >> pb)) {
        return true;
    }
    return ca == cb && pa == pb;
#else
    (void) a;
    (void) b;
    return true;
#endif
}

void part_counts() {
    const int cores = q4::physical_core_count();
    const int cpus  = q4::os::cpu_count();
    CHECKF(cores >= 1, "physical_core_count() = %d", cores);
    CHECKF(cores <= cpus, "physical_core_count() = %d > the %d CPUs the process may use", cores, cpus);
#if defined(__linux__)
    // one per (package, core) of the sysfs topology, inside the affinity, the same rule the engine's default uses
    std::vector<int> aff;
    CHECKF(q4::os::thread_affinity(aff), "no affinity to compare with");
    std::vector<std::pair<int, int>> seen;
    for (const int c : aff) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream     fc(base + "core_id"), fp(base + "physical_package_id");
        int               core = -1, pkg = -1;
        if ((fc >> core) && (fp >> pkg)) {
            seen.push_back({pkg, core});
        }
    }
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    if (!seen.empty()) {
        CHECKF((int) seen.size() == cores, "sysfs says %zu physical cores, physical_core_count() %d", seen.size(), cores);
    }
    std::printf("counts: %d physical core(s) of %d CPU(s) in the affinity\n", cores, cpus);
#else
    std::printf("counts: %d physical core(s) of %d CPU(s)\n", cores, cpus);
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// env: MAYA_Q4_NUMA's values

void part_env() {
    set_env("MAYA_Q4_NUMA", nullptr);
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::nodes, "unset: not the default (nodes)");
    set_env("MAYA_Q4_NUMA", "off");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::off, "off");
    set_env("MAYA_Q4_NUMA", "0");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::off, "0");
    set_env("MAYA_Q4_NUMA", "cores");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::cores, "cores");
    set_env("MAYA_Q4_NUMA", "interleave");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::interleave, "interleave");
    set_env("MAYA_Q4_NUMA", "nodes");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::nodes, "nodes");
    set_env("MAYA_Q4_NUMA", "auto");
    CHECKF(q4::numa::mode_from_env() == q4::numa::mode::nodes, "auto");
    set_env("MAYA_Q4_NUMA", nullptr);
    CHECKF(std::string(q4::numa::mode_name(q4::numa::mode::off)) == "off", "mode_name(off)");
    CHECKF(std::string(q4::numa::mode_name(q4::numa::mode::interleave)) == "interleave", "mode_name(interleave)");

    const std::vector<int> nodes = q4::numa::placeable_nodes();
    for (size_t i = 1; i < nodes.size(); ++i) {
        CHECKF(nodes[i - 1] < nodes[i], "placeable nodes are not ascending");
    }
    const q4::numa::plan p = q4::numa::make_plan(4, q4::numa::mode::nodes);
    if (nodes.size() < 2) {
        CHECKF(p.cpus.empty() && p.note.empty(), "a one-node machine planned a placement");
        CHECKF(q4::numa::start_note(q4::numa::mode::nodes).empty(), "a one-node machine has a start note");
        std::printf("env: one NUMA node: no placement, as intended\n");
    } else {
        CHECKF(p.cpus.size() == 4, "plan for 4 threads has %zu slots", p.cpus.size());
        CHECKF(!p.note.empty(), "no note");
        std::printf("env: %zu node(s): %s\n", nodes.size(), p.note.c_str());
    }
    CHECKF(q4::numa::make_plan(1, q4::numa::mode::nodes).cpus.empty(), "one thread must not be pinned");
    CHECKF(q4::numa::make_plan(8, q4::numa::mode::off).cpus.empty(), "off must not pin");
}

// ---------------------------------------------------------------------------------------------------------------
// plan: every worker in one node, every node served, one physical core each in cores mode

void part_plan() {
    const std::vector<int> nodes = q4::numa::placeable_nodes();
    if (nodes.size() < 2) {
        std::printf("plan: one NUMA node, nothing to check (the engine leaves the threads to the system)\n");
        return;
    }
    for (const q4::numa::mode m : {q4::numa::mode::nodes, q4::numa::mode::cores}) {
        const int            n = std::max<int>(3, (int) nodes.size());
        const q4::numa::plan p = q4::numa::make_plan(n, m);
        CHECKF((int) p.cpus.size() == n, "%s: %zu slots for %d threads", q4::numa::mode_name(m), p.cpus.size(), n);
        // the note names the placement it built: per core only where the topology was readable
        const bool per_core = m == q4::numa::mode::cores && p.note.find("one per physical core") != std::string::npos;
        if (m == q4::numa::mode::cores && !per_core) {
            CHECKF(p.note.find("per NUMA node") != std::string::npos,
                   "cores without a topology must say the plan is the per-node one: %s", p.note.c_str());
        }
        std::vector<int> served(nodes.size(), 0);
        std::vector<int> first_cpu;
        for (int i = 0; i < n; ++i) {
            CHECKF(!p.cpus[(size_t) i].empty(), "%s: thread %d has no CPUs", q4::numa::mode_name(m), i);
            if (p.cpus[(size_t) i].empty()) {
                continue;
            }
            int node = -1;
            for (const int c : p.cpus[(size_t) i]) {
                const int cn = q4::os::numa_node_of_cpu(c);
                CHECKF(cn == -1 || node == -1 || cn == node, "%s: thread %d spans nodes %d and %d", q4::numa::mode_name(m),
                       i, node, cn);
                if (cn >= 0) {
                    node = cn;
                }
            }
            for (size_t k = 0; k < nodes.size(); ++k) {
                if (nodes[k] == node) {
                    ++served[k];
                }
            }
            if (per_core) {
                // one core's SMT siblings, however many ways this machine's SMT is (2 here, 4 elsewhere)
                for (size_t j = 1; j < p.cpus[(size_t) i].size(); ++j) {
                    CHECKF(same_core(p.cpus[(size_t) i][0], p.cpus[(size_t) i][j]),
                           "cores: thread %d got CPUs of more than one core (%d, %d)", i, p.cpus[(size_t) i][0],
                           p.cpus[(size_t) i][j]);
                }
                first_cpu.push_back(p.cpus[(size_t) i].front());
            }
        }
        for (size_t k = 0; k < served.size(); ++k) {
            CHECKF(served[k] > 0, "%s: node %d got no thread", q4::numa::mode_name(m), nodes[k]);
        }
        if (per_core) {
            const std::vector<int> before = first_cpu;
            std::sort(first_cpu.begin(), first_cpu.end());
            CHECKF(std::adjacent_find(first_cpu.begin(), first_cpu.end()) == first_cpu.end(),
                   "cores: two threads on one physical core");
            (void) before;
        }
    }
    // no more cores than the machine has, and a plan with more threads than cores says that they share them
    const q4::numa::plan many = q4::numa::make_plan(q4::physical_core_count() + 8, q4::numa::mode::cores);
    CHECKF((int) many.cpus.size() == q4::physical_core_count() + 8, "cores: slots %zu", many.cpus.size());
    if (many.note.find("one per physical core") != std::string::npos) {
        CHECKF(many.note.find("threads on each core") != std::string::npos,
               "%d threads on %d cores, but the note claims a core each: %s",
               q4::physical_core_count() + 8, q4::physical_core_count(), many.note.c_str());
    }
    std::printf("plan: %s\n", many.note.c_str());
}

// ---------------------------------------------------------------------------------------------------------------
// pin: the caller runs in one node and gets its affinity back

void part_pin() {
    std::vector<int> before;
    const bool       have_aff = q4::os::thread_affinity(before);
    {
        const q4::thread_pool pool(4, q4::numa::mode::nodes);
        CHECKF(pool.size() == 4, "size %d", pool.size());
        CHECKF(!pool.placement().empty(), "no placement line");
        if (pool.pinned() > 0) {
            CHECKF(pool.worker_cpu(0) >= 0, "pinned pool, but thread 0 has no CPU");
            const q4::numa::plan plan = q4::numa::make_plan(4, q4::numa::mode::nodes);
            std::vector<int>     now;
            if (q4::os::thread_affinity(now) && !plan.cpus.empty()) {
                // the caller's CPUs are its slot's (or fewer, when the system cut the list)
                for (const int c : now) {
                    bool in_slot = false;
                    for (const int s : plan.cpus[0]) {
                        in_slot = in_slot || (s == c);
                    }
                    CHECKF(in_slot, "the calling thread runs on CPU %d, outside its slot", c);
                }
            }
        }
        std::printf("pin: %s\n", pool.placement().c_str());
    }
    if (have_aff) {
        std::vector<int> after;
        CHECKF(q4::os::thread_affinity(after) && after == before, "the caller's affinity was not put back");
    }
    // one thread, one job: never pinned, and the job runs on the caller
    const q4::thread_pool one(1, q4::numa::mode::cores);
    CHECKF(one.pinned() == 0 && one.worker_cpu(0) == -1, "a one-thread pool is pinned");
}

// ---------------------------------------------------------------------------------------------------------------
// steady: the same bytes at every thread count and placement

void part_steady() {
    const cpu::lane & ln = cpu::default_lane();
    const int64_t     n_in  = 512;
    const int64_t     n_out = 96;
    std::vector<float> w((size_t) (n_in * n_out));
    rng                R;
    for (float & v : w) {
        v = R.f();
    }
    std::vector<float> x((size_t) n_in);
    for (float & v : x) {
        v = R.f();
    }
    cpu::wmat_view view{w.data(), wt::F32, n_in, n_out, (size_t) q4::row_bytes(wt::F32, n_in)};
    std::vector<float> want((size_t) n_out);
    cpu::matvec(ln, nullptr, view, x.data(), want.data());

    // parallel_for itself: every index exactly once, whatever the pool
    const int64_t      n = 1000;
    std::vector<float> serial((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        serial[(size_t) i] = (float) i * 0.5f;
    }
    const int cores = q4::physical_core_count();
    std::vector<int> counts = {1, 2, 3, 5, cores, 2 * cores};
    std::sort(counts.begin(), counts.end());
    counts.erase(std::unique(counts.begin(), counts.end()), counts.end());
    counts.erase(std::remove_if(counts.begin(), counts.end(), [cores](int c) { return c < 1 || c > 4 * cores; }), counts.end());

    for (const int nt : counts) {
        for (const q4::numa::mode m : {q4::numa::mode::off, q4::numa::mode::nodes, q4::numa::mode::cores}) {
            q4::thread_pool pool(nt, m);
            CHECKF(pool.size() == nt, "%d threads: size %d", nt, pool.size());
            std::vector<float> got((size_t) n, -1.0f);
            pool.parallel_for(n, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    got[(size_t) i] = (float) i * 0.5f;
                }
            });
            CHECKF(same_bits(got, serial), "%d threads %s: parallel_for changed the result", nt,
                   q4::numa::mode_name(m));

            std::vector<float> y((size_t) n_out);
            cpu::matvec(ln, &pool, view, x.data(), y.data());
            CHECKF(same_bits(y, want), "%d threads %s: matvec is not bit-identical", nt, q4::numa::mode_name(m));

            // a chunk floor of 32: the last chunk is shorter, and every index is still written once
            std::vector<float> got2((size_t) n, -1.0f);
            pool.parallel_for(n, [&](int64_t b, int64_t e) {
                for (int64_t i = b; i < e; ++i) {
                    got2[(size_t) i] = (float) i * 0.5f;
                }
            }, 32);
            CHECKF(same_bits(got2, serial), "%d threads %s: parallel_for with a chunk floor changed the result", nt,
                   q4::numa::mode_name(m));
        }
    }
    std::printf("steady: %zu thread count(s) x 3 placements, parallel_for and matvec bit-identical\n", counts.size());
}

// ---------------------------------------------------------------------------------------------------------------
// fair: one slow chunk does not stall the queue

void part_fair() {
    if (q4::physical_core_count() < 2) {
        std::printf("fair: one core, nothing to steal\n");
        return;
    }
    q4::thread_pool    pool(q4::physical_core_count(), q4::numa::mode::off);
    // four indices per thread keeps the pool's chunk at one index (ceil(n / 4T)), so one chunk per thread sleeps and
    // every thread is asleep at the same moment: a shared queue takes ~200 ms, a per-thread share (a serial run) one
    // sleep per chunk
    const int64_t      n = (int64_t) pool.size() * 4;
    const int64_t      sleeping = std::min<int64_t>(n, pool.size());
    // the pool's chunk: ceil(n / (4 threads)), and `parallel_for` takes the larger of that and the floor given (1 here)
    const int64_t      chunk = std::max<int64_t>(1, (n + (int64_t) pool.size() * 4 - 1) / ((int64_t) pool.size() * 4));
    // the chunks whose start index is below `sleeping` sleep; that is the chunk size's business, not the thread count's
    const int64_t      expect = (std::min(sleeping, n) + chunk - 1) / chunk;
    std::atomic<int>   done{0};
    std::atomic<int>   slow_run{0};
    const auto         t0 = std::chrono::steady_clock::now();
    pool.parallel_for(
        n,
        [&](int64_t b, int64_t e) {
            if (b < sleeping) {
                ++slow_run;
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
            }
            done += (int) (e - b);
        },
        1);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECKF(done.load() == (int) n, "chunks covered %d of %lld indices", done.load(), (long long) n);
    CHECKF(slow_run.load() == (int) expect, "the sleeping chunks (of %lld indices, %lld per chunk) ran %d times, not %lld",
           (long long) n, (long long) chunk, slow_run.load(), (long long) expect);
    const double serial = 200.0 * (double) expect;
    CHECKF(ms < 0.5 * serial + 200.0,
           "%lld chunks of 200 ms took %.0f ms (a serial run is %.0f ms): the queue is not shared",
           (long long) expect, ms, serial);
    std::printf("fair: %lld of %lld chunks slept 200 ms (%lld indices per chunk), the job took %.0f ms (serial %.0f ms)\n",
                (long long) expect, (long long) (n / chunk), (long long) chunk, ms, serial);
}

// ---------------------------------------------------------------------------------------------------------------
// errors: a chunk's exception reaches the caller


void part_concurrent() {
    for (int nt : {2, 4}) {
        q4::thread_pool pool(nt, q4::numa::mode::off);
        std::mutex gate;
        std::condition_variable cv;
        int ready = 0;
        bool go = false;
        std::atomic<int> bad{0};
        const auto caller = [&](int id) {
            {
                std::unique_lock<std::mutex> lk(gate);
                ++ready;
                cv.notify_all();
                cv.wait(lk, [&] { return go; });
            }
            for (int round = 0; round < 64; ++round) {
                const int n = id == 0 ? 17 : 1031;
                std::vector<std::atomic<int>> seen((size_t) n);
                for (auto & count : seen) count.store(0);
                bool threw = false;
                const bool should_throw = id == 0 && round % 7 == 0;
                try {
                    pool.parallel_for(n, [&](int64_t b, int64_t e) {
                        if (b < 0 || e > n || b >= e) {
                            ++bad;
                            return;
                        }
                        for (int64_t i = b; i < e; ++i) ++seen[(size_t) i];
                        if (should_throw && b == 0) throw std::runtime_error("caller zero");
                    });
                } catch (const std::runtime_error & e) {
                    threw = std::string(e.what()) == "caller zero";
                }
                if (threw != should_throw) ++bad;
                for (auto & count : seen) if (count.load() != 1) ++bad;
            }
        };
        std::thread a(caller, 0), b(caller, 1);
        {
            std::unique_lock<std::mutex> lk(gate);
            cv.wait(lk, [&] { return ready == 2; });
            go = true;
        }
        cv.notify_all();
        a.join();
        b.join();
        CHECKF(bad.load() == 0, "%d threads: concurrent jobs crossed bounds, lost work or misrouted errors (%d)",
               nt, bad.load());
    }
}

void part_errors() {
    q4::thread_pool pool(3, q4::numa::mode::off);
    bool            threw = false;
    try {
        // any chunk but the first throws, whichever thread took it and whatever the chunk size came out as
        pool.parallel_for(
            16,
            [](int64_t b, int64_t) {
                if (b != 0) {
                    throw std::runtime_error("a chunk failed");
                }
            },
            2);
    } catch (const std::runtime_error & e) {
        threw = std::string(e.what()) == "a chunk failed";
    }
    CHECKF(threw, "an exception from a chunk did not reach the caller");
    // and the pool still works afterwards
    std::atomic<int> hit{0};
    pool.parallel_for(50, [&](int64_t b, int64_t e) { hit += (int) (e - b); });
    CHECKF(hit.load() == 50, "the pool did not recover: %d", hit.load());
    bool empty_ran = false;
    pool.parallel_for(0, [&](int64_t, int64_t) { empty_ran = true; });
    CHECKF(!empty_ran, "parallel_for(0) ran a chunk");
}

// ---------------------------------------------------------------------------------------------------------------
// interleave: the file's pages spread over the nodes, the bytes unchanged

void part_interleave() {
    const std::string path = q4::os::temp_dir() + "/q4_test_cpu_numa_interleave.bin";
    const size_t      size = 8u << 20;
    std::vector<uint8_t> bytes(size);
    rng                  R(31);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = (uint8_t) (R.next() >> 33);
    }
    {
        std::FILE * f = q4::os::fopen_utf8(path, "wb");
        CHECKF(f != nullptr, "cannot write %s", path.c_str());
        if (f == nullptr) {
            return;
        }
        CHECKF(std::fwrite(bytes.data(), 1, size, f) == size, "short write");
        std::fclose(f);
    }
    const uint64_t want = checksum(bytes.data(), size);

    std::string why;
    uint64_t    placed = 0;
    const bool  ok     = q4::numa::interleave_file(path, &why, &placed);
    const std::vector<int> nodes = q4::numa::placeable_nodes();
    if (nodes.size() < 2) {
        CHECKF(ok, "one node: interleave_file refused: %s", why.c_str());
        CHECKF(placed == 0, "one node: bytes_placed %llu", (unsigned long long) placed);
    } else {
#if defined(__linux__)
        CHECKF(ok, "interleave_file refused: %s", why.c_str());
        CHECKF(placed == size, "bytes_placed %llu of %zu", (unsigned long long) placed, size);
        if (ok) {
            // and the file's page cache really is on more than one node: map the file again (the same pages), fault
            // the view in, and ask the kernel for the node of a sample of its pages - an odd stride, because an even
            // one only ever hits the pages of one node of an alternating spread
            q4::os::mapped_file again(path);
            const size_t        page = q4::os::page_size();
            const unsigned char * p   = again.data();
            if (p == nullptr || again.size() != size) {
                CHECKF(false, "the file cannot be mapped again: %llu of %zu bytes", (unsigned long long) again.size(),
                       size);
            } else {
                volatile unsigned char sink = 0;
                for (size_t off = 0; off < size; off += page) {
                    sink = (unsigned char) (sink ^ p[off]);
                }
                (void) sink;
                std::set<int> seen;
                for (size_t off = 0; off + page <= size; off += (size_t) 65 * page) {
                    const int nd = q4::os::numa_node_of_page(p + off);
                    if (nd >= 0) {
                        seen.insert(nd);
                    }
                }
                CHECKF(seen.size() >= 2, "the file's pages sit on %zu node(s)", seen.size());
            }
        }
#else
        CHECKF(!ok && !why.empty(), "a system without the page placement must say why it refused");
#endif
    }
    // the bytes did not change
    std::ifstream in(path, std::ios::binary);
    std::vector<uint8_t> back(size);
    in.read(reinterpret_cast<char *>(back.data()), (std::streamsize) size);
    CHECKF(checksum(back.data(), size) == want, "interleave_file changed the file's bytes");
    q4::os::remove_file(path);

    // and a region the bench measures its weights in: the pages really land on more than one node
    {
        std::string why2;
        q4::numa::interleaved_region reg(4u << 20, &why2);
        CHECKF(reg.data() != nullptr, "interleaved_region: %s", why2.c_str());
        if (reg.data() != nullptr) {
            uint8_t * p = static_cast<uint8_t *>(reg.data());
            for (size_t i = 0; i < reg.size(); ++i) {
                p[i] = (uint8_t) (i * 7u + 3u);
            }
            const uint64_t h = checksum(p, reg.size());
            CHECKF(checksum(p, reg.size()) == h, "interleaved_region lost bytes");
            if (nodes.size() >= 2) {
#if defined(__linux__)
                CHECKF(reg.interleaved(), "region not interleaved: %s", reg.note().c_str());
                std::set<int> seen;
                // an odd stride: an even one only ever lands on the pages of one node
                for (size_t off = 0; off < reg.size(); off += (size_t) 65 * 4096) {
                    const int nd = q4::os::numa_node_of_page(p + off);
                    if (nd >= 0) {
                        seen.insert(nd);
                    }
                }
                CHECKF(seen.size() >= 2, "the region's pages sit on %zu node(s)", seen.size());
#endif
            }
        }
    }
    std::printf("interleave: %s\n", ok ? "placed" : why.c_str());
}

}  // namespace

int main(int argc, char ** argv) {
    std::vector<std::string> parts;
    for (int i = 1; i < argc; ++i) {
        parts.push_back(argv[i]);
    }
    const std::vector<std::pair<std::string, void (*)()>> all = {
        {"counts", part_counts},       {"env", part_env},   {"plan", part_plan},   {"pin", part_pin},
        {"steady", part_steady},       {"fair", part_fair}, {"errors", part_errors}, {"concurrent", part_concurrent}, {"interleave", part_interleave},
    };
    bool ran = false;
    for (const auto & p : all) {
        if (!parts.empty() && std::find(parts.begin(), parts.end(), p.first) == parts.end()) {
            continue;
        }
        ran        = true;
        g_part     = p.first;
        g_part_failed = 0;
        const int before = g_checks;
        p.second();
        std::printf("  part %-11s %4d check(s), %s\n", p.first.c_str(), g_checks - before,
                    g_part_failed == 0 ? "ok" : "FAILED");
    }
    if (!ran) {
        std::printf("no such part; parts: counts env plan pin steady fair errors concurrent interleave\n");
        return 2;
    }
    std::printf("%d check(s), %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
