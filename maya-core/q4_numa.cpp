// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Project Maya - Maya-Core
//
// NUMA placement of the CPU lane (see q4_numa.h): the switch, the threads' CPUs, and the placing of the weight pages.
// Linux: sched_setaffinity through q4_os and the raw mbind / get_mempolicy / move_pages / madvise calls. Windows:
// processor groups through q4_os. Nothing here is taken from another engine; the system calls are used as the kernel
// documents them.

#include "q4_numa.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__)
#    include <sys/mman.h>
#    include <sys/syscall.h>
#    include <unistd.h>
#    include <cerrno>
#endif

namespace q4 {
namespace numa {
namespace {

bool env_is_off(const std::string & v) { return v == "0" || v == "off" || v == "no"; }

// The CPUs of one physical core (Linux) inside the process's affinity.
struct core_slot {
    int           node = -1;
    os::cpu_list  cpus;
};

os::cpu_list allowed_cpus() {
    os::cpu_list c;
    if (os::thread_affinity(c) && !c.empty()) {
        return c;
    }
    c.clear();
    for (int i = 0; i < os::cpu_count_online(); ++i) {
        c.push_back(i);
    }
    return c;
}

os::cpu_list intersect(const os::cpu_list & a, const os::cpu_list & b) {
    os::cpu_list r;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(r));
    return r;
}

#if defined(__linux__)
// One entry per physical core: the CPUs of its SMT siblings inside `allowed`, the node of the first of them.
std::vector<core_slot> linux_cores(const os::cpu_list & allowed) {
    std::set<std::pair<int, int>>       seen;
    std::vector<core_slot>             cores;
    for (const int c : allowed) {
        const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        std::ifstream     fc(base + "core_id"), fp(base + "physical_package_id"), fs(base + "core_cpus_list");
        int               core = -1, pkg = -1;
        if (!(fc >> core) || !(fp >> pkg)) {
            continue;  // no topology (a container without /sys): the caller falls back to the nodes
        }
        if (!seen.insert({pkg, core}).second) {
            continue;
        }
        os::cpu_list siblings;
        std::string  text;
        if (!(fs >> text) || !os::parse_cpu_list(text, siblings) || siblings.empty()) {
            siblings.push_back(c);
        }
        core_slot s;
        s.node = os::numa_node_of_cpu(c);
        s.cpus = intersect(siblings, allowed);
        if (s.cpus.empty()) {
            s.cpus.push_back(c);
        }
        cores.push_back(std::move(s));
    }
    // node by node, so that the round-robin below spreads the workers over the sockets
    std::stable_sort(cores.begin(), cores.end(), [](const core_slot & a, const core_slot & b) {
        if (a.node != b.node) {
            return a.node < b.node;
        }
        return a.cpus.front() < b.cpus.front();
    });
    return cores;
}
#endif

// The node lists of the placeable nodes, in node order.
std::vector<std::pair<int, os::cpu_list>> node_lists(const os::cpu_list & allowed) {
    std::vector<std::pair<int, os::cpu_list>> out;
    for (const os::numa_node & n : os::numa_nodes()) {
        os::cpu_list c = intersect(n.cpus, allowed);
        if (!c.empty()) {
            out.push_back({n.id, std::move(c)});
        }
    }
    return out;
}

// Whether a plan of one slot per physical core can be built here (Linux with a readable sysfs topology).
bool per_core_slots() {
#if defined(__linux__)
    return linux_cores(allowed_cpus()).size() >= 2;
#else
    return false;
#endif
}

#if defined(__linux__)
// The mempolicy numbers of <linux/mempolicy.h>, which the build does not include.
constexpr int mpol_interleave = 3;
#endif

#if defined(__linux__) && defined(SYS_get_mempolicy) && defined(SYS_move_pages)
constexpr int mpol_f_node = 1;  // get_mempolicy: the node, not the mode
constexpr int mpol_f_addr = 2;  // ... of the page at the address

// The node a mapped page sits on, -1 when the kernel will not say.
int page_node(const void * p) {
    int node = -1;
    if (syscall(SYS_get_mempolicy, &node, nullptr, 0UL, const_cast<void *>(p),
                (unsigned long) (mpol_f_node | mpol_f_addr)) != 0) {
        return -1;
    }
    return node;
}

// The index of node among ids, ids.size() when it is not one of them.
size_t slot_of(const std::vector<int> & ids, int node) {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (ids[i] == node) {
            return i;
        }
    }
    return ids.size();
}

// The node counts of the pages sampled with an odd stride: an even stride only ever hits the pages of one node of an
// alternating spread. The last slot counts the pages on a node outside ids.
std::vector<size_t> sampled_slots(const unsigned char * base, size_t pages, size_t page, const std::vector<int> & ids) {
    std::vector<size_t> seen(ids.size() + 1, 0);
    size_t              step = pages / 4096;
    step                     = std::max<size_t>(1, step) | 1;
    for (size_t i = 0; i < pages; i += step) {
        ++seen[slot_of(ids, page_node(base + i * page))];
    }
    return seen;
}

// Every placeable node holds at least a quarter of the even share, and none more than four times it: what a spread
// looks like from a sample, and what a single node never does (whatever the sample's stride).
bool even_enough(const std::vector<size_t> & seen) {
    const size_t n = seen.size() - 1;
    size_t       total = 0, allowed = 0;
    for (size_t i = 0; i < n; ++i) {
        total += seen[i];
        allowed += seen[i] ? 1 : 0;
    }
    if (total == 0 || allowed < 2) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (seen[i] * 4 * n < total || seen[i] * n > 4 * total) {
            return false;
        }
    }
    return true;
}
#endif

}  // namespace

mode mode_from_env() {
    const char * v = std::getenv("MAYA_Q4_NUMA");
    if (v == nullptr || *v == 0) {
        return mode::nodes;  // auto: placeable_nodes() is empty on a single-node machine, and there nothing is pinned
    }
    const std::string s = v;
    if (env_is_off(s)) {
        return mode::off;
    }
    if (s == "cores" || s == "core") {
        return mode::cores;
    }
    if (s == "interleave" || s == "interleaved") {
        return mode::interleave;
    }
    if (s == "nodes" || s == "node" || s == "1" || s == "on" || s == "yes" || s == "auto") {
        return mode::nodes;
    }
    return mode::nodes;  // an unknown value is the default, as the other engines read their switch
}

const char * mode_name(mode m) {
    switch (m) {
        case mode::off: return "off";
        case mode::nodes: return "nodes";
        case mode::cores: return "cores";
        case mode::interleave: return "interleave";
    }
    return "off";
}

std::string mode_env_text() {
    const char * v = std::getenv("MAYA_Q4_NUMA");
    return v ? std::string(v) : std::string();
}

std::vector<int> placeable_nodes() {
    const os::cpu_list                         allowed = allowed_cpus();
    const std::vector<std::pair<int, os::cpu_list>> lists = node_lists(allowed);
    std::vector<int>                           ids;
    for (const auto & n : lists) {
        ids.push_back(n.first);
    }
    if (ids.size() < 2) {
        return {};
    }
    return ids;
}

plan make_plan(int n_threads, mode m) {
    plan p;
    if (n_threads < 2 || m == mode::off) {
        return p;  // one thread has nothing to spread, and pinning it would only take its freedom away
    }
    const os::cpu_list                         allowed = allowed_cpus();
    const std::vector<std::pair<int, os::cpu_list>> lists = node_lists(allowed);
    if (lists.size() < 2) {
        return p;  // one node: the system's placement is the node's already
    }

    std::vector<os::cpu_list> slots;      // the CPUs of each slot, node by node
    std::vector<int>          slot_node;  // the node of each slot
    bool                      per_core = false;

    if (m == mode::cores) {
#if defined(__linux__)
        std::vector<core_slot> cores = linux_cores(allowed);
        if ((int) cores.size() >= 2) {
            per_core = true;
            // round-robin over the nodes: slot j of node i before slot j + 1 of node i
            std::vector<std::vector<core_slot>> by_node(lists.size());
            for (const core_slot & c : cores) {
                for (size_t i = 0; i < lists.size(); ++i) {
                    if (lists[i].first == c.node) {
                        by_node[i].push_back(c);
                        break;
                    }
                }
            }
            for (size_t round = 0;; ++round) {
                bool any = false;
                for (size_t i = 0; i < by_node.size(); ++i) {
                    if (round < by_node[i].size()) {
                        slots.push_back(by_node[i][round].cpus);
                        slot_node.push_back(lists[i].first);
                        any = true;
                    }
                }
                if (!any) {
                    break;
                }
            }
        }
#endif
    }
    if (slots.empty()) {
        // nodes, or cores without a usable topology: one slot per node
        for (const auto & n : lists) {
            slots.push_back(n.second);
            slot_node.push_back(n.first);
        }
    }
    if (slots.empty()) {
        return p;
    }

    p.cpus.resize((size_t) n_threads);
    std::vector<int> per_node_count(lists.size(), 0);
    for (int i = 0; i < n_threads; ++i) {
        const size_t s = (size_t) i % slots.size();
        p.cpus[(size_t) i] = slots[s];
        for (size_t k = 0; k < lists.size(); ++k) {
            if (lists[k].first == slot_node[s]) {
                ++per_node_count[k];
                break;
            }
        }
    }

    std::string dist;
    for (size_t k = 0; k < lists.size(); ++k) {
        dist += (k ? "/" : "") + std::to_string(per_node_count[k]);
    }
    p.note = std::to_string(n_threads) + " threads pinned " +
             (per_core ? std::string("one per physical core") : std::string("per NUMA node")) + " over " +
             std::to_string(lists.size()) + " nodes (" + dist + ")";
    if (per_core && (size_t) n_threads > slots.size()) {
        // more threads than cores: the slot list wraps, and the note must not claim a core each
        const size_t share = ((size_t) n_threads + slots.size() - 1) / slots.size();
        p.note += ", " + std::to_string(share) + " threads on each core";
    }
    return p;
}

std::string start_note(mode m) {
    if (m == mode::off) {
        return "";
    }
    const std::vector<int> ids = placeable_nodes();
    if (ids.size() < 2) {
        return "";
    }
    std::string s = "NUMA: " + std::to_string(ids.size()) + " node(s)";
    for (size_t i = 0; i < ids.size(); ++i) {
        s += (i ? "," : " ") + std::to_string(ids[i]);
    }
    s += ", the CPU threads pinned " +
         std::string(m == mode::cores && per_core_slots() ? "per physical core" : "per node");
    if (m == mode::interleave) {
        s += ", the weight pages placed over the nodes";
    }
    return s;
}

bool interleave_file(const std::string & path, std::string * why, uint64_t * bytes_placed) {
    if (bytes_placed) {
        *bytes_placed = 0;
    }
    const std::vector<int> ids = placeable_nodes();
    if (ids.size() < 2) {
        return true;  // one node: every page is on it already
    }
#if !defined(__linux__) || !defined(SYS_get_mempolicy) || !defined(SYS_move_pages)
    (void) path;
    if (why) {
        *why = "the weight pages of a mapped file cannot be placed on this system (the threads are pinned)";
    }
    return false;
#else
    try {
        os::mapped_file f(path);
        if (f.size() == 0 || f.data() == nullptr) {
            if (why) {
                *why = "the file is empty";
            }
            return false;
        }
        const size_t    page  = os::page_size();
        const size_t    pages = (size_t) ((f.size() + page - 1) / page);
        unsigned char * base  = const_cast<unsigned char *>(f.data());

        // a huge page is placed whole on one node, which undoes the spread
        if (::madvise(base, (size_t) f.size(), MADV_NOHUGEPAGE) != 0) {
            // not fatal: only a hint, and an older kernel may not have it
        }

        // 1. into the page cache: each page is allocated on the node of the CPU that faults it in, so this pass only
        // makes the file resident, wherever the CPUs are
        volatile unsigned char sink = 0;
        for (size_t i = 0; i < pages; ++i) {
            sink = (unsigned char) (sink ^ base[i * page]);
        }
        (void) sink;

        // 2. onto the nodes: block i of the file on ids[i % n], and only the pages on another node are moved, so a file
        // that a previous start spread costs the scan and nothing else. A block, not a page: the page cache holds a
        // file's pages in folios of several pages (16 KiB, 64 KiB) and move_pages migrates a folio whole, so a per-page
        // target makes every move drag its neighbours to the wrong node (measured: the pass then left the file on one
        // node). A folio is at most 2 MiB and aligned, so it never straddles a block.
        const size_t        block = std::max<size_t>(1, (2u << 20) / page);
        std::vector<size_t> seen  = sampled_slots(base, pages, page, ids);
        if (!even_enough(seen)) {
            const size_t        chunk = 1u << 16;
            std::vector<void *> addrs(chunk);
            std::vector<int>    want(chunk), status(chunk);
            size_t              failed = 0;
            std::string         move_why;
            for (size_t first = 0; first < pages; first += chunk) {
                const size_t n = std::min(chunk, pages - first);
                size_t       k = 0;
                for (size_t i = 0; i < n; ++i) {
                    const size_t idx  = first + i;
                    const int    node = ids[(idx / block) % ids.size()];
                    if (page_node(base + idx * page) == node) {
                        continue;
                    }
                    addrs[k] = base + idx * page;
                    want[k]  = node;
                    ++k;
                }
                if (k == 0) {
                    continue;
                }
                errno = 0;
                const long rc = syscall(SYS_move_pages, 0, (unsigned long) k, addrs.data(), want.data(), status.data(), 0);
                if (rc < 0) {
                    failed += k;
                    if (move_why.empty()) {
                        move_why = std::string("move_pages: ") + std::strerror(errno);
                    }
                    continue;
                }
                for (size_t i = 0; i < k; ++i) {
                    if (status[i] < 0) {
                        ++failed;  // a page the kernel would not move (pinned, busy)
                    }
                }
            }
            seen = sampled_slots(base, pages, page, ids);
            if (!even_enough(seen)) {
                // a page the kernel refuses to move (EBUSY: it sits in a larger page-cache folio, or is pinned) stays
                // where it was; what the mode promises is the spread, and the sample is the one that decides it
                if (why) {
                    *why = (move_why.empty() ? std::string("move_pages") : move_why) + ": " + std::to_string(failed) +
                           " page(s) would not move and the pages did not spread over the nodes";
                }
                return false;
            }
        }
        if (pages >= ids.size() && !even_enough(seen)) {
            if (why) {
                *why = "the pages did not spread over the nodes";
            }
            return false;
        }
        if (bytes_placed) {
            *bytes_placed = f.size();
        }
        return true;
    } catch (const std::exception & e) {
        if (why) {
            *why = e.what();  // the caller warns about this part, it does not fail the start
        }
        return false;
    }
#endif
}

interleaved_region::interleaved_region(size_t bytes, std::string * why) : size_(bytes) {
    if (bytes == 0) {
        note_ = "an empty region";
        return;
    }
    const std::vector<int> ids = placeable_nodes();
#if !defined(__linux__)
    (void) why;
    data_ = std::malloc(bytes);
    note_ = data_ ? "a plain allocation (this system cannot place anonymous pages)" : "out of memory";
    if (data_ == nullptr && why) {
        *why = note_;
    }
    return;
#else
    void * m = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (m == MAP_FAILED) {
        note_ = std::string("mmap: ") + std::strerror(errno);
        if (why) {
            *why = note_;
        }
        return;
    }
    data_ = m;
    if (::madvise(data_, bytes, MADV_NOHUGEPAGE) != 0) {
        // not fatal: a huge page would be placed whole on one node, which only costs the spread
    }
    if (ids.size() >= 2) {
        // anonymous pages do follow the mapping's policy - unlike a file's page-cache pages, so mbind is the whole
        // pass here
        const size_t               bits = 8 * sizeof(unsigned long);
        const int                  top  = *std::max_element(ids.begin(), ids.end());
        std::vector<unsigned long> mask((size_t) top / bits + 1, 0UL);
        for (const int n : ids) {
            mask[(size_t) n / bits] |= 1UL << ((size_t) n % bits);
        }
        // the mempolicy calls count maxnode - 1 bits (get_nodes() starts with --maxnode), so the vector's bits plus
        // one: with 65 the kernel reads BITS_TO_LONGS(64), the mask's only word, and keeps every bit of it
        const unsigned long maxnode = (unsigned long) (mask.size() * bits + 1);
        if (syscall(SYS_mbind, data_, (unsigned long) bytes, mpol_interleave, mask.data(), maxnode, 0U) != 0) {
            note_ = std::string("mbind: ") + std::strerror(errno);
            if (why) {
                *why = note_;
            }
        } else {
            interleaved_ = true;
        }
    }
    // the first touch of every page happens here, under the policy; the caller copies its data in afterwards
    std::memset(data_, 0, bytes);
#endif
}

interleaved_region::~interleaved_region() {
    if (data_ == nullptr) {
        return;
    }
#if defined(__linux__)
    ::munmap(data_, size_);
#else
    std::free(data_);
#endif
    data_ = nullptr;
}

}  // namespace numa
}  // namespace q4