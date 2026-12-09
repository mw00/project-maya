// Project Maya - qwen4moe
//
// NUMA placement of the CPU lane (docs/QWEN4MOE_PLAN.md: 3A "NUMA placement"): the threads of a q4::thread_pool and the
// weight pages the lane reads. Linux without libnuma: sched_setaffinity for the threads and mbind / get_mempolicy /
// move_pages for the pages, the thread calls through q4_os where it already has them and the page calls through the raw
// system calls here. Windows: the threads are placed per NUMA node through q4_os (this build has no per-core placement
// there, and no placing of a mapped file's pages, which the system does not offer).
//
// The switch is one environment variable, MAYA_Q4_NUMA, as the other engines of the family have one (MAYA_GLM_NUMA,
// IK2_LANE_NUMA):
//   "" | auto    the default: on a machine with two or more NUMA nodes the threads are pinned per node, else off
//   off | 0      no placement: the system schedules the threads and places the pages
//   nodes        the threads pinned to the CPUs of one node each
//   cores        the threads pinned to one physical core each (its CPUs), node by node; without a readable CPU
//                topology (Windows, a container without /sys) the plan is the per-node one, and the note says so
//   interleave   as nodes, and the model file's weight pages placed over the nodes at start-up
// Every value falls back to auto when the machine has one node (or the system reports no node).

#pragma once

#include "q4_os.h"

#include <cstddef>
#include <string>
#include <vector>

namespace q4 {
namespace numa {

enum class mode {
    off,         // no placement
    nodes,       // each worker on the CPUs of one NUMA node
    cores,       // each worker on the CPUs of one physical core
    interleave,  // as nodes, plus the weight pages interleaved over the nodes
};

mode        mode_from_env();          // MAYA_Q4_NUMA, read on every call
const char * mode_name(mode m);       // "off", "nodes", "cores", "interleave"
std::string  mode_env_text();         // what MAYA_Q4_NUMA says ("", "auto", "cores", ...), for a WARNING line

// The NUMA nodes this process may use: those with at least one CPU inside the calling thread's affinity. Empty when the
// machine reports one node (or none), where there is nothing to place.
std::vector<int> placeable_nodes();

// The CPUs each worker of an n-thread pool is pinned to, index 0 being the thread that makes the pool. Empty lists, and
// an empty plan, mean no pinning. note describes the plan in one line for the bench and the log.
struct plan {
    std::vector<os::cpu_list> cpus;
    std::string               note;
};
plan make_plan(int n_threads, mode m);

// Spreads the pages of a model file over the placeable nodes. The kernel does not let a policy steer where a file's
// page-cache pages are allocated - they land on the node of the CPU that faults them in, whatever the mapping's
// mbind() and the task's set_mempolicy() say (measured on a two-node machine: /proc/self/numa_maps shows every page on
// the faulting node) - so the file is mapped read-only, every page is read once to bring it into the page cache, and
// then move_pages puts each 2 MiB block of the file on the next node, the placement MPOL_INTERLEAVE would give. A block,
// not a page: the page cache holds a file's pages in folios of several pages and a folio is migrated whole, so a
// per-page target drags its neighbours to the wrong node and leaves the file on one node (measured). Only the blocks
// that sit on another node are moved, so a file a previous start spread costs a scan and nothing else; a page the kernel
// will not move on its own stays where it was, and what the return value reports is the spread a sample shows.
// MADV_NOHUGEPAGE: a transparent huge page is placed whole on one node and undoes the spread. The bytes are not
// changed. The placement holds until the page cache drops the pages (a page faulted in again lands on the faulting
// CPU's node). true also when the machine has one node (nothing to spread). When the system refuses, false with why.
bool interleave_file(const std::string & path, std::string * why, uint64_t * bytes_placed = nullptr);

// An owned, page-aligned region of `bytes` whose pages are interleaved over the placeable nodes: the region is mapped,
// put under mbind(MPOL_INTERLEAVE) and written once, so the first touch of every page happens under that policy. The
// caller fills it afterwards (the plain copy keeps the data; the pages stay where they landed). A machine with one node
// gives a plain region, and the placement is "on that node" - nothing is refused for that.
class interleaved_region {
  public:
    explicit interleaved_region(size_t bytes, std::string * why = nullptr);
    ~interleaved_region();
    interleaved_region(const interleaved_region &)             = delete;
    interleaved_region & operator=(const interleaved_region &) = delete;

    void *      data() const { return data_; }
    size_t      size() const { return size_; }
    bool        interleaved() const { return interleaved_; }
    const std::string & note() const { return note_; }  // "", or why it is a plain region

  private:
    void *      data_        = nullptr;
    size_t      size_        = 0;
    bool        interleaved_ = false;
    std::string note_;
};

// One line for the engine's start-up log, "" when there is nothing to say (off, or a single node).
std::string start_note(mode m);

}  // namespace numa
}  // namespace q4
