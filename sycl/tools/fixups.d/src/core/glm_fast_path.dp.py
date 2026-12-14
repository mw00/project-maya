import re

WAKE = re.compile(
    r"    // the link is timed with the GPU awake \(see glm_link_wake\): 400 ms for the clocks and the link to ramp up, then\n"
    r"    // 1\.1 s of the kernel left for both measurements below\n"
    r"    dpct::queue_ptr wake = &dpct::get_in_order_queue\(\);\n"
    r"(    /\* DPCT1025: The SYCL queue is created ignoring the flag and priority options\. \*/\n)?"
    r"    if \(DPCT_CHECK_ERROR\(\n            wake = dpct::get_current_device\(\)\.create_queue\(true\)\) == 0\) \{\n"
    r".*?"
    r"        std::this_thread::sleep_for\(std::chrono::milliseconds\(400\)\);\n"
    r"    \}\n", re.S)
WOKE = (
    "    // the link is timed with the GPU awake (maya::gpuport::busy_for, on a thread: compute kernels for the 1.5 s\n"
    "    // its kernel spun): 400 ms for the clocks and the link to ramp up, then 1.1 s of it left for both measurements\n"
    "    // below\n"
    "    dpct::queue_ptr wake = &dpct::get_in_order_queue();\n"
    "    std::jthread wake_thread;\n"
    "\\1"
    "    if (DPCT_CHECK_ERROR(wake = dpct::get_current_device().create_queue(true)) == 0) {\n"
    "        wake_thread = std::jthread([wake] {\n"
    "            maya::gpuport::busy_for(*wake, std::chrono::nanoseconds(1500ull * 1000000ull));\n"
    "        });\n"
    "        std::this_thread::sleep_for(std::chrono::milliseconds(400));\n"
    "    }\n")
SPUN = re.compile(r"// Keeps the GPU out of its idle P-state for ns nanoseconds\..*?"
                  r"__dpct_inline__ static void glm_link_wake\(unsigned long long ns\) \{.*?\n\}\n\n", re.S)


def woke(s):
    if "maya::gpuport::busy_for(*wake" in s:
        return s
    s, n = WAKE.subn(WOKE, s, count=1)
    if n != 1:
        raise SystemExit("fixups: the link's wake-up no longer opens as it did (tools/fixups.d/src/core/glm_fast_path.dp.py)")
    return s


def no_device_spin(s):
    if "glm_link_wake(unsigned long long ns) {" not in s:
        return s
    return SPUN.sub("", s, count=1)


# maya releases through cudaFreeHost what pin_alloc took through cudaHostAlloc. The tool wrote the C allocator's
# free(p) for that release, and the C allocator faults on the runtime's memory: the first run of the real model on the
# card died at the RAM tier's first probe (gdb, 2026-11-26). The runtime freed it since - and the tier's memory is held
# since 2026-12-01 (HELD_ALLOC below), and what is held is released by the port's function, which gives the runtime's
# own memory to the runtime. So the function takes the tool's text, the runtime's free and its own.
PIN_FREE_TOOL = "static void pin_free(void* p, size_t bytes) {\n    free(p);\n"
PIN_FREE_RUNTIME = "static void pin_free(void* p, size_t bytes) {\n    sycl::free((void *) p, dpct::get_in_order_queue());\n"
PIN_FREE_HELD = "static void pin_free(void* p, size_t bytes) {\n    maya::gpuport::held_free((void *) p, dpct::get_in_order_queue());\n"


def pin_free(s):
    for have in (PIN_FREE_TOOL, PIN_FREE_RUNTIME):
        if have in s:
            return s.replace(have, PIN_FREE_HELD)
    if PIN_FREE_HELD in s:
        return s
    raise SystemExit("fixups: pin_free no longer opens as it did (tools/fixups.d/src/core/glm_fast_path.dp.py)")


# maya's RAM tier is page-locked host memory: the card copies experts out of it and the processor's lane reads them in
# place, by one address on both sides. The port took the runtime's host allocation for it, which on an Intel card under
# the xe driver is a buffer object that the driver's shrinker backs up whenever the kernel reclaims for a large-page
# allocation - any program's - and from then on the lane's every page fault waits for the card job holding the object:
# two of nine starts stood at 3.7 to 8.5 s a token after a prompt (G008, 2026-12-01). No process can ask for an object
# the driver may not take. So the port takes the tier from maya::gpuport::held_malloc (include/maya/
# sycl_held_memory.hpp): the pages of a memory file, held by the kernel's exporter and imported by the runtime at the
# processor's address, nothing the shrinker sees - measured the object's equal on the card and 66 to 67 GB/s on the
# processor, and unmoved by the provocation that backed 18 GB of the object up and took the card's job. Where it
# cannot be had the function answers with the runtime's own memory, as before.
HELD_ALLOC = (
    "    const dpct::err0 e =\n"
    "        DPCT_CHECK_ERROR(*p = (void *)sycl::malloc_host(\n"
    "                             bytes, dpct::get_in_order_queue()));\n",
    "    const dpct::err0 e =\n"
    "        DPCT_CHECK_ERROR(*p = (void *)maya::gpuport::held_malloc(\n"
    "                             bytes, dpct::get_in_order_queue()));\n")
# One import of held memory may not be larger than the card's largest allocation (22.7 GiB on the Arc Pro B60: 22 GB
# imports, 24 GB is refused), where the runtime's own host memory is not so bound. maya pins a tier class in pieces of
# MAYA_GLM_PIN_PIECE_MB, 1024 on Windows (a block of many GB takes far more of Windows' per-process pinning budget than
# its size) and in one block elsewhere: on the port the one block is the held pieces' size where memory can be held,
# and one block as before where it cannot.
HELD_PIECES = (
    "#ifdef _WIN32\n"
    "                                                                          : 1024;\n"
    "#else\n"
    "                                                                          : 0;\n"
    "#endif\n",
    "#ifdef _WIN32\n"
    "                                                                          : 1024;\n"
    "#else\n"
    "                                                                          : maya::gpuport::held_piece_mb(dpct::get_in_order_queue());\n"
    "#endif\n")
# maya's own teardown frees each piece of the tier with cudaFree, beside the pin_free above. The port's line freed it
# through the runtime, which releases held memory too but leaves its file and its export handle open for the rest of
# the process, in the holder's bookkeeping: so that line goes through the port's function as well.
HELD_TEARDOWN = (
    "                sycl::free(R.part(i), dpct::get_in_order_queue());\n",
    "                maya::gpuport::held_free(R.part(i), dpct::get_in_order_queue());\n")
# MAYA_GLM_EXPERT_HELPER=link: the tier in shared memory, which the helper program maps too. maya takes a class as one
# block and registers it; on the port the block is held memory (sycl/src/core/glm_helper_link.cpp, its rules file) and
# one import is no larger than the card's largest allocation, so the class goes through pieces as a pinned tier does, a
# held block each - and the helper's regions are the pieces, for this function gathers them from the parts. The flag
# `registered` stays unset: it means one mapping of numa_pinned's, and the teardown would release the first piece as
# the whole tier.
LINK_TIER = re.compile(
    r"                // MAYA_GLM_EXPERT_HELPER=link: the tier in shared memory, which the helper program maps too\n"
    r"                if \(maya::core::hlink::wanted\(\)\) \{\n"
    r".*?"                                   # maya's: one shared block, registered
    r"                    return false;\n"
    r"                \}\n", re.S)
LINK_TIER_PIECES = (
    "                // MAYA_GLM_EXPERT_HELPER=link: the tier in shared memory, which the helper program maps too. The\n"
    "                // port takes it in pieces, a held block each (shared_tier)\n"
    "                if (maya::core::hlink::wanted()) {\n"
    "                    if ((p = shared_tier(R, n)) != nullptr) break;\n"
    "                    err = \"glm helper link: the shared RAM tier did not \"\n"
    "                          \"allocate or register\";\n"
    "                    return false;\n"
    "                }\n")
UNPIN_TIER = "        const auto unpin_tier = [&](FastState::RamClass& R, void* p, int64_t n) {\n"
SHARED_TIER = (
    "        // The SYCL port, MAYA_GLM_EXPERT_HELPER=link: the shared tier as the loop above takes a pinned one, a held\n"
    "        // block a piece with the descriptor the helper program inherits. A piece that is refused ends the start, as\n"
    "        // maya's refused block does.\n"
    "        const auto shared_tier = [&](FastState::RamClass& R, int64_t n) -> void* {\n"
    "            R.parts.clear();\n"
    "            const int64_t per = R.per_part > 0 ? R.per_part : n;\n"
    "            for (int64_t s = 0; s < n; s += per) {\n"
    "                void* const q = maya::core::hlink::shared_alloc((size_t) std::min<int64_t>(per, n - s) * R.stride);\n"
    "                if (q == nullptr) return nullptr;\n"
    "                R.parts.push_back((uint8_t*) q);\n"
    "            }\n"
    "            return R.parts.empty() ? nullptr : R.parts[0];\n"
    "        };\n"
    + UNPIN_TIER)


def link_tier_in_pieces(s, replaced):
    if "if ((p = shared_tier(R, n)) != nullptr) break;" in s:
        return s
    s, n = LINK_TIER.subn(lambda m: LINK_TIER_PIECES, s, count=1)
    if n != 1:
        raise SystemExit("fixups: the link's tier branch no longer opens as it did (tools/fixups.d/src/core/glm_fast_path.dp.py)")
    return replaced(UNPIN_TIER, SHARED_TIER)(s)


# The stall line names the last route and the last disk answer. On this backend a token also stood still between two
# routes, and nothing said where: the lines after it name the service thread's route, the host's last CPU-lane answer,
# the card's waits that gave up, and - with MAYA_GLM_PROF=1, maya's own event after every launch - the first phase of
# the token that did not complete, with the phases around it. The first such report ended with the token's last 32
# launches, all behind the stall: a token marks some 400 phases, and the one that held the stream was far ahead of
# them (G004: the second route, of layer 4).
STALL = (
    "                std::fprintf(stderr, \"glm fast: token %lld waiting > 10 s - CUDA%d last route seq %u, last answer %u\\n\",\n"
    "                             (long long) p, m->dev_, last, (unsigned int) Fm->resp_h->seq);\n",
    "                std::fprintf(stderr, \"glm fast: token %lld waiting > 10 s - CUDA%d last route seq %u, last answer %u\\n\",\n"
    "                             (long long) p, m->dev_, last, (unsigned int) Fm->resp_h->seq);\n"
    "                // the stall's place: the service thread's route, the host's last CPU-lane answer, the card's waits\n"
    "                // that gave up, and - with MAYA_GLM_PROF=1, maya's own event after every launch - the first phase\n"
    "                // of this token that did not complete, with the phases around it\n"
    "                {\n"
    "                    const unsigned int at = Fm->svc_next.load(std::memory_order_relaxed);\n"
    "                    const gf::MoeRequest* r0 =\n"
    "                        gf::ring_entry(Fm->ring_h, at - 1u, Fm->md.ring_n, Fm->md.ring_stride);\n"
    "                    const unsigned int* wd = Fm->wait_diag_h;\n"
    "                    std::fprintf(stderr, \"glm fast: CUDA%d the service thread is at route %u (phase %d); \"\n"
    "                                         \"the route before: layer %d, miss mask %u, fetch mask %u, promo mask %u, \"\n"
    "                                         \"CPU mask %u; the host's last CPU-lane answer %u; the card's waits that \"\n"
    "                                         \"gave up: %u (kind %u, seq %u, saw %u)\\n\",\n"
    "                                 m->dev_, at, Fm->svc_phase.load(std::memory_order_relaxed), r0->layer,\n"
    "                                 (unsigned) r0->miss_mask, (unsigned) r0->fetch_mask, (unsigned) r0->promo_mask,\n"
    "                                 (unsigned) r0->cpu_mask, Fm->cpu_ans_h ? (unsigned) Fm->cpu_ans_h->seq : 0u,\n"
    "                                 wd ? wd[0] : 0u, wd ? wd[1] : 0u, wd ? wd[2] : 0u, wd ? wd[3] : 0u);\n"
    "                    if (Fm->prof_on) {\n"
    "                        size_t stuck = Fm->pn;\n"
    "                        for (size_t i = 0; i < stuck; ++i)\n"
    "                            if (maya::gpuport::event_state(*Fm->pev[i]) != \"complete\") stuck = i;\n"
    "                        std::fprintf(stderr, \"glm fast: CUDA%d this token's marked phases: %zu, the first not \"\n"
    "                                     \"complete is [%zu]\\n\", m->dev_, Fm->pn, stuck);\n"
    "                        for (size_t i = stuck > 3 ? stuck - 3 : 0; i < Fm->pn && i < stuck + 6; ++i)\n"
    "                            std::fprintf(stderr, \"   [%zu] %s: %s\\n\", i, Fm->pname[i],\n"
    "                                         maya::gpuport::event_state(*Fm->pev[i]).c_str());\n"
    "                    }\n"
    "                }\n")

# maya's watchdog speaks once. The report comes again every minute after the first: a wait that gives up and the next
# that stands, or a stall that moves, show only in the later reports.
WATCHDOG = (
    "    bool warned = false;\n",
    "    int reports = 0;\n")
REPORT_AGAIN = (
    "        if (!warned && std::chrono::steady_clock::now() - tw > std::chrono::seconds(10)) {\n"
    "            warned = true;\n",
    "        if (std::chrono::steady_clock::now() - tw > std::chrono::seconds(10 + 60 * reports)) {\n"
    "            ++reports;\n")

# maya's decode layers replay as captured graphs in a CUDA build by default, and AMD (HIP) builds keep direct launches
# unless MAYA_GLM_KDA_GRAPH is 1. The port took the CUDA default, and after a prompt read in batches its decode stood:
# 45 to 130 s a token, each layer's wait kernel spinning for the processor lane to its bound. The lane's threads were
# in the driver's execution lock with no syscall of their own: page faults on the host expert tier, which this driver
# serves (the tier is mapped from /dev/dri/renderD128), and a card execution holds that lock while it runs - a
# replayed layer, with the kernel that waits for the lane inside it. A direct launch is one short execution, and the
# faults pass between them: the same prompt with every graph off (MAYA_GLM_KDA_GRAPH=0) decoded at 7.9 tok/s, and
# with the KDA layers' graphs alone it stood as with all of them (G008, 2026-12-01, a1/prof-8192-*).
# So the port keeps direct launches as maya's HIP build does. The switch is read at every call, as maya reads it.
DIRECT_LAUNCHES = (
    "static bool kda_graph_wanted() {\n"
    "    const char* e = getenv(\"MAYA_GLM_KDA_GRAPH\");\n"
    "    if (e != nullptr && e[0] != '\\0') return std::atoi(e) != 0;\n"
    "#if defined(MAYA_USE_HIP)\n"
    "#if defined(_WIN32)\n"
    "    return false;\n"
    "#else\n"
    "    return maya::kernels::glm_hip_hc::enabled();\n"
    "#endif\n"
    "#else\n"
    "    static const bool defer = [] {\n"
    "        const char* d = getenv(\"MAYA_GLM_DEFER_CPU\");\n"
    "        return d != nullptr && std::atoi(d) != 0;\n"
    "    }();\n"
    "    return !defer;\n"
    "#endif\n"
    "}\n",
    "static bool kda_graph_wanted() {\n"
    "    const char* e = getenv(\"MAYA_GLM_KDA_GRAPH\");\n"
    "    // the port keeps direct launches unless they are asked for, as maya's HIP build does\n"
    "    // (sycl/tools/fixups.d/src/core/glm_fast_path.dp.py), and says which it does once\n"
    "    const bool wanted = e != nullptr && e[0] != '\\0' && std::atoi(e) != 0;\n"
    "    static int said = -1;\n"
    "    if (said != (int) wanted) {\n"
    "        said = (int) wanted;\n"
    "        std::fprintf(stderr, \"glm KDA graphs: %s (MAYA_GLM_KDA_GRAPH is %s)\\n\", wanted ? \"on, as maya's CUDA build\" :\n"
    "                     \"off, direct launches: the port's default, as maya's HIP build\", e && e[0] ? e : \"unset\");\n"
    "    }\n"
    "    return wanted;\n}\n")
GRAPH_DEFAULT_SAID = (
    "// needs direct launches); AMD (HIP) builds keep direct launches unless it is 1.\n",
    "// needs direct launches); AMD (HIP) builds and the SYCL port keep direct launches unless it is 1.\n")


def apply(edit, sub, replaced, calls):
    edit(pin_free)
    edit(replaced(*HELD_ALLOC))
    edit(replaced(*HELD_PIECES))
    edit(replaced(*HELD_TEARDOWN))
    edit(lambda s: link_tier_in_pieces(s, replaced))
    edit(replaced(*DIRECT_LAUNCHES))
    edit(replaced(*GRAPH_DEFAULT_SAID))
    edit(replaced(*STALL))
    edit(replaced(*WATCHDOG))
    edit(replaced(*REPORT_AGAIN))
    # The NUMA-bound RAM arena is mapped and bound to its nodes, and on CUDA made device-accessible by registering it.
    # This backend has no such registration (maya::gpuport::can_register_host_memory), so the function answers nullptr
    # at the question it put to the driver, and its callers take the runtime's host memory.
    edit(replaced(
        "    int dev = 0, ok = 0;\n"
        "    dev = dpct::get_current_device_id();\n"
        "    if (cudaDeviceGetAttribute(\n"
        "            &ok, cudaDevAttrCanUseHostPointerForRegisteredMem, dev) != 0 ||\n"
        "        !ok) {\n",
        "    int dev = 0;\n"
        "    dev = dpct::get_current_device_id();\n"
        "    if (!maya::gpuport::can_register_host_memory()) {\n"))
    # The link is timed with the GPU awake: maya's kernel spun one thread on the device clock for 1.5 s. This backend
    # has no device clock to spin on, and a spin that long is what makes the xe driver reset the GT: the GPU is kept
    # busy with compute from a thread instead (maya::gpuport::busy_for), and the device function with its assembly
    # goes. The thread is joined before the queue it submitted to is waited for and destroyed.
    edit(woke)
    edit(no_device_spin)
    edit(replaced("    if (wake != &dpct::get_in_order_queue()) {\n        wake->wait();\n",
                  "    if (wake_thread.joinable()) wake_thread.join();\n"
                  "    if (wake != &dpct::get_in_order_queue()) {\n        wake->wait();\n"))
    # MAYA_GLM_NSYS=<from>,<to> is maya's window for NVIDIA's profiler, opened and closed in the decode loop by the CUDA
    # profiler API. There is no SYCL call for either, as there was none for the NVTX range the tool removed above them,
    # so both go and the setting does nothing on the port.
    edit(sub(r"^[ \t]*if \(np == nsys_(?:from|to)\) cudaProfiler(?:Start|Stop)\(\);\n", "", flags=re.M))
