// maya-glm-helper: the GLM expert helper as a program of its own (MAYA_GLM_EXPERT_HELPER=link, glm_helper_link.hpp).
// The lead engine starts it with the memfds of its control block and its shared RAM tier; this program maps them,
// registers the tier with its own GPU (an AMD APU's: it then reads the experts in place) and serves the lead's
// requests with GlmExpertHelper (integrated mode) until the lead quits or ends.  Linux only.
//   maya-glm-helper --ctl FD --region FD:BYTES:LEAD_ADDRESS [--region ...]
// MAYA_GLM_HELPER_DEVICE: this program's GPU (default 0).
#include "maya/core/glm_helper_link.hpp"
#include "maya/core/remote_experts.hpp"
#include "maya/prefill/moe_mmq.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace hl = maya::core::hlink;

#if defined(__linux__) && defined(MAYA_USE_HIP) && __has_include(<linux/udmabuf.h>) && __has_include(<linux/kfd_ioctl.h>)
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <linux/kfd_ioctl.h>
#include <linux/udmabuf.h>
#define MAYA_HELPER_DMABUF 1
namespace {
// An AMD helper maps a shared block as buffers of its own (MAYA_GLM_HELPER_DMABUF, default on; 0: the host
// registration below, as before): the memfd's pages are wrapped in dma-bufs (/dev/udmabuf, pieces of the module's
// size limit) and imported into the GPU's address space at one reserved, contiguous range.  A host registration is
// a user-pointer range the AMD driver tracks: whenever the kernel tries to move one of its pages (memory compaction
// keeps retrying these pages, the NVIDIA lead pins them) the driver stops this program's queues and re-validates the
// registration - seconds to minutes on a 137 GB tier.  Imported pages are pinned buffers with no such tracking, so
// compaction no longer stops the queues.  Same pages, same bytes: the experts' maths does not change.
// Any step that fails undoes what it did and returns false (the caller registers the block as before).
uint32_t kfd_gpu_id(int dev) {
    hipDeviceProp_t pr{};
    if (hipGetDeviceProperties(&pr, dev) != hipSuccess) return 0;
    for (int n = 0; n < 64; ++n) {
        const std::string base = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(n);
        FILE* f = std::fopen((base + "/properties").c_str(), "r");
        if (f == nullptr) break;
        char key[64];
        unsigned long long v = 0, loc = ~0ull, dom = ~0ull;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2) {
            if (std::strcmp(key, "location_id") == 0) loc = v;
            else if (std::strcmp(key, "domain") == 0) dom = v;
        }
        std::fclose(f);
        if (loc == ~0ull || (int) (loc >> 8) != pr.pciBusID || (int) ((loc >> 3) & 31) != pr.pciDeviceID ||
            (dom != ~0ull && (int) dom != pr.pciDomainID)) continue;
        f = std::fopen((base + "/gpu_id").c_str(), "r");
        unsigned id = 0;
        if (f != nullptr) {
            if (std::fscanf(f, "%u", &id) != 1) id = 0;
            std::fclose(f);
        }
        return id;
    }
    return 0;
}

bool import_block(int memfd, size_t bytes, int dev, uint8_t*& gpu, size_t& pieces, std::string& why) {
    static int kfd = -1, ub = -1;
    static uint32_t gpu_id = 0;
    static size_t piece = 0;
    if (const char* v = std::getenv("MAYA_GLM_HELPER_DMABUF"); v != nullptr && std::strcmp(v, "0") == 0) {
        why = "off (MAYA_GLM_HELPER_DMABUF=0)";
        return false;
    }
    if (piece == 0) {
        size_t mb = 64;   // (the udmabuf module's default size limit)
        if (FILE* f = std::fopen("/sys/module/udmabuf/parameters/size_limit_mb", "r")) {
            unsigned long long m = 0;
            if (std::fscanf(f, "%llu", &m) == 1 && m > 0) mb = (size_t) m;
            std::fclose(f);
        }
        piece = mb << 20;
        ub = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
        kfd = open("/dev/kfd", O_RDWR | O_CLOEXEC);   // (the same driver process as the runtime's own handle)
        gpu_id = kfd_gpu_id(dev);
    }
    if (ub < 0) { why = "no /dev/udmabuf access"; return false; }
    if (kfd < 0 || gpu_id == 0) { why = "the GPU's driver id was not found"; return false; }
    const size_t span = (bytes + 4095) & ~(size_t) 4095;
    struct stat st{};
    if (fstat(memfd, &st) != 0 || (size_t) st.st_size < span) { why = "the block is not a whole number of pages"; return false; }
    if (fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK) != 0) { why = "the block cannot be sealed"; return false; }
    void* va = nullptr;
    if (hipMemAddressReserve(&va, span, (size_t) 2 << 20, nullptr, 0) != hipSuccess || va == nullptr) {
        hipGetLastError();
        why = "no GPU address range";
        return false;
    }
    std::vector<uint64_t> handles;
    const auto undo = [&](const char* w) {
        for (uint64_t h : handles) {
            kfd_ioctl_unmap_memory_from_gpu_args u{};
            u.handle = h;
            u.device_ids_array_ptr = (uint64_t) (uintptr_t) &gpu_id;
            u.n_devices = 1;
            ioctl(kfd, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u);
            kfd_ioctl_free_memory_of_gpu_args fr{};
            fr.handle = h;
            ioctl(kfd, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fr);
        }
        hipMemAddressFree(va, span);
        hipGetLastError();
        why = w;
        return false;
    };
    for (size_t off = 0; off < span; off += piece) {
        udmabuf_create c{};
        c.memfd = (uint32_t) memfd;
        c.flags = UDMABUF_FLAGS_CLOEXEC;
        c.offset = off;
        c.size = std::min(piece, span - off);
        const int b = ioctl(ub, UDMABUF_CREATE, &c);
        if (b < 0) return undo("a dma-buf was refused");
        kfd_ioctl_import_dmabuf_args ia{};
        ia.va_addr = (uint64_t) (uintptr_t) va + off;
        ia.gpu_id = gpu_id;
        ia.dmabuf_fd = (uint32_t) b;
        const bool imported = ioctl(kfd, AMDKFD_IOC_IMPORT_DMABUF, &ia) == 0;
        ::close(b);   // (the imported buffer holds its own reference)
        if (!imported) return undo("the driver did not import a dma-buf");
        handles.push_back(ia.handle);
        kfd_ioctl_map_memory_to_gpu_args ma{};
        ma.handle = ia.handle;
        ma.device_ids_array_ptr = (uint64_t) (uintptr_t) &gpu_id;
        ma.n_devices = 1;
        if (ioctl(kfd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &ma) != 0 || ma.n_success != 1)
            return undo("the driver did not map a dma-buf");
    }
    gpu = (uint8_t*) va;
    pieces = handles.size();
    return true;
}
}  // namespace
#endif

int main(int argc, char** argv) {
#ifndef __linux__
    std::fprintf(stderr, "maya-glm-helper: Linux only\n");
    return 2;
#else
    struct Region { int fd; size_t bytes; uintptr_t lead; uint8_t* mine; };
    std::vector<Region> rs;
    int ctl_fd = -1, xfd = -1, xcap = 0;
    unsigned long long xbytes = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--ctl") == 0) ctl_fd = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--xchg") == 0) {   // the prompt exchange: FD:BYTES:CAP_TOKENS
            if (std::sscanf(argv[i + 1], "%d:%llu:%d", &xfd, &xbytes, &xcap) != 3) xfd = -1;
        }
        else if (std::strcmp(argv[i], "--region") == 0) {
            Region r{};
            unsigned long long b = 0, l = 0;
            if (std::sscanf(argv[i + 1], "%d:%llu:%llu", &r.fd, &b, &l) != 3) {
                std::fprintf(stderr, "maya-glm-helper: bad --region %s\n", argv[i + 1]);
                return 2;
            }
            r.bytes = (size_t) b;
            r.lead = (uintptr_t) l;
            rs.push_back(r);
        }
    }
    if (ctl_fd < 0) {
        std::fprintf(stderr, "usage: maya-glm-helper --ctl FD --region FD:BYTES:LEAD_ADDRESS ...\n");
        return 2;
    }
    void* cp = mmap(nullptr, sizeof(hl::Ctl), PROT_READ | PROT_WRITE, MAP_SHARED, ctl_fd, 0);
    if (cp == MAP_FAILED || ((hl::Ctl*) cp)->magic != hl::kMagic) {
        std::fprintf(stderr, "maya-glm-helper: the control block did not map\n");
        return 3;
    }
    hl::Ctl* c = (hl::Ctl*) cp;
    const char* dv = std::getenv("MAYA_GLM_HELPER_DEVICE");
    const int dev = dv != nullptr ? std::atoi(dv) : 0;
#ifdef MAYA_USE_HIP
    // MAYA_GLM_HELPER_SPIN=1: spin in each call's stream wait instead of blocking - measured no faster (GLM-5.3-Flash
    // decode 34.8/32.5 tok/s blocking vs 34.7-34.8/31.2-32.6 spinning, a Radeon 8065S helper), and a spinning core
    // heats the APU the GPU shares, so it is off unless asked
    if (const char* sp = std::getenv("MAYA_GLM_HELPER_SPIN"); sp != nullptr && std::strcmp(sp, "0") != 0) {
        hipSetDevice(dev);
        hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    if (cudaSetDevice(dev) != cudaSuccess) {
        std::fprintf(stderr, "maya-glm-helper: GPU %d did not open\n", dev);
        return 4;
    }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    const auto t0 = std::chrono::steady_clock::now();
    double gb = 0;
    std::vector<std::pair<void*, size_t>> regions;
    // A RAM-tier block registered in pieces (MAYA_GLM_HELPER_REG_GB, default 1; 0: whole) when this GPU maps them
    // back to back: the kernel moving one page (memory compaction - the NVIDIA lead pins these pages, so it retries
    // them) stops this program's queues until the AMD driver re-validates the registration that holds the page - one
    // piece instead of the whole tier (a 96 GB block: 30-70 s a time on a Radeon 8065S, measured; a 1 GB piece well
    // under a second).  Not back to back (or a piece fails): the block registered whole, as before.
    static const size_t reg_piece = [] {
        const char* v = std::getenv("MAYA_GLM_HELPER_REG_GB");
        const double g = v != nullptr ? std::atof(v) : 1.0;
        return g > 0 ? ((size_t) (g * 1073741824.0) + 4095) & ~(size_t) 4095 : (size_t) 0;
    }();
    const auto register_pieces = [&](void* p, size_t bytes) -> bool {
        if (reg_piece == 0 || bytes <= reg_piece) return false;
        uint8_t* b = (uint8_t*) p;
        std::vector<uint8_t*> done;
        bool ok = true;
        uint8_t* d0 = nullptr;
        for (size_t off = 0; off < bytes && ok; off += reg_piece) {
            const size_t n = std::min(reg_piece, bytes - off);
            if (cudaHostRegister(b + off, n, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
                cudaGetLastError();
                ok = false;
                break;
            }
            done.push_back(b + off);
            void* d = nullptr;
            ok = cudaHostGetDevicePointer(&d, b + off, 0) == cudaSuccess;
            if (ok && off == 0) d0 = (uint8_t*) d;
            ok = ok && (uint8_t*) d == d0 + off;
        }
        if (!ok) {
            for (uint8_t* q : done) cudaHostUnregister(q);
            cudaGetLastError();
            std::fprintf(stderr, "maya-glm-helper: the RAM tier registered whole (its pieces did not map back to back)\n");
            return false;
        }
        std::fprintf(stderr, "maya-glm-helper: a %.2f GB RAM-tier block registered in %zu pieces of %.2f GB "
                             "(MAYA_GLM_HELPER_REG_GB)\n", bytes / 1073741824.0, done.size(), reg_piece / 1073741824.0);
        return true;
    };
    for (auto& r : rs) {
        void* p = mmap(nullptr, r.bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r.fd, 0);
        if (p == MAP_FAILED) {
            std::fprintf(stderr, "maya-glm-helper: a RAM-tier block (%.2f GB) did not map\n", r.bytes / 1073741824.0);
            return 5;
        }
        madvise(p, r.bytes, MADV_HUGEPAGE);
        bool imported = false;
#ifdef MAYA_HELPER_DMABUF
        if (prop.integrated)
        {
            uint8_t* g = nullptr;
            size_t np = 0;
            std::string why;
            imported = import_block(r.fd, r.bytes, dev, g, np, why);
            if (imported) {
                hl::add_device_view(p, r.bytes, g);
                std::fprintf(stderr, "maya-glm-helper: a %.2f GB RAM-tier block imported as %zu GPU buffers (not "
                                     "registered; MAYA_GLM_HELPER_DMABUF=0: registered as before)\n",
                             r.bytes / 1073741824.0, np);
            } else {
                std::fprintf(stderr, "maya-glm-helper: RAM-tier block import: %s - registered instead\n", why.c_str());
            }
        }
#endif
        // A discrete card only uploads its experts from these pages (copies into its own VRAM): nothing registered.
        // Registered in pieces, an upload that crosses two pieces is refused ("cache upload: invalid argument");
        // registered whole, one page the kernel moves stops this program's queues until the driver has re-validated
        // the whole block (a 62 GB block on an R9700: about 10 s a time, four times in one answer, measured).
        // MAYA_GLM_HELPER_REG_DISCRETE=1: the block registered whole, as a faster upload path (A/B).
        static const bool reg_discrete = [] {
            const char* v = std::getenv("MAYA_GLM_HELPER_REG_DISCRETE");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool want_reg = prop.integrated || reg_discrete;
        if (want_reg && !imported && !(prop.integrated && register_pieces(p, r.bytes)) &&
            cudaHostRegister(p, r.bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            std::fprintf(stderr, "maya-glm-helper: GPU %d could not register a RAM-tier block (%.2f GB): %s\n", dev,
                         r.bytes / 1073741824.0, cudaGetErrorString(cudaGetLastError()));
            return 6;
        }
        if (!want_reg)
            std::fprintf(stderr, "maya-glm-helper: a %.2f GB RAM-tier block mapped, not registered (a discrete GPU: it "
                                 "uploads its experts)\n", r.bytes / 1073741824.0);
        r.mine = (uint8_t*) p;
        regions.push_back({p, r.bytes});
        gb += r.bytes / 1073741824.0;
    }
    std::fprintf(stderr, "maya-glm-helper: GPU %d (%s) mapped %.2f GB of the lead's RAM tier in %.1f s\n", dev, prop.name,
                 gb, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    // the prompt exchange: mapped at kOpen, when the lead's request says this GPU reads it (optional: without it the
    // lead streams its prompts' experts as before)
    uint8_t* xchg = nullptr;
    const auto mine = [&](uint64_t lead, size_t bytes) -> const uint8_t* {
        for (const auto& r : rs) {
            const uintptr_t off = (uintptr_t) lead - r.lead;
            if ((uintptr_t) lead >= r.lead && off <= r.bytes && bytes <= r.bytes - off) return r.mine + off;
        }
        return nullptr;
    };
    const pid_t lead = getppid();
    __atomic_store_n(&c->ready, 1u, __ATOMIC_RELEASE);
    maya::core::GlmExpertHelper h;
    int n_embd = 0;
    uint32_t last = c->rep.load(std::memory_order_acquire);
    for (;;) {
        uint32_t seq = 0;
        for (uint64_t spin = 0;; ++spin) {
            seq = c->req.load(std::memory_order_acquire);
            if (seq != last) break;
            if ((spin & 0xffff) == 0xffff && getppid() != lead) {   // (the lead ended without a word)
                h.close();
                return 0;
            }
            if (spin > (1ull << 24)) std::this_thread::sleep_for(std::chrono::microseconds(20));   // (idle a while)
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        last = seq;
        std::string err;
        bool ok = true;
        switch (c->op) {
        case hl::kOpen: {
            // (the link's layout stamp, glm_helper_link.hpp layout_stamp(): this program's goes into the answer before
            // anything else; a lead built from another tree asked with another, and the open fails with the line)
            c->stamp_ans = hl::kLayoutStamp;
            if (c->stamp_req != hl::kLayoutStamp) {
                char why[256];
                std::snprintf(why, sizeof why,
                             "the lead's link layout stamp %.16llx differs from this program's %.16llx: built from another tree",
                             (unsigned long long) c->stamp_req, (unsigned long long) hl::kLayoutStamp);
                err = why;
                ok = false;
            }
            if (ok) ok = h.open(dev, (int) c->a, (int) c->b, regions, err, c->x3_on != 0);
            n_embd = (int) c->a;
            // the prompt exchange (its fd came with the start): for the GPU the lead asked it for (its request's c: bit 0
            // an integrated helper, bit 1 a discrete one; a lead built before it leaves 0: an integrated helper's)
            if (ok && xfd >= 0 && xbytes > 0 && (h.integrated() ? ((c->c & 1) != 0 || c->c == 0) : (c->c & 2) != 0)) {
                void* p = hl::xchg_map_huge(xfd, (size_t) xbytes);
                // (registered, not imported: the prompt path's runtime calls take its addresses, which an imported range
                // the runtime does not know would refuse; in huge pages where the machine had them, glm_helper_link.hpp:
                // xchg_map_huge - each page the kernel's compaction tries stops this program's queues)
                if (p != nullptr && cudaHostRegister(p, (size_t) xbytes, cudaHostRegisterPortable | cudaHostRegisterMapped) !=
                                           cudaSuccess) {
                    (void) cudaGetLastError();
                    munmap(p, (size_t) xbytes);
                    p = nullptr;
                }
                if (p != nullptr) {
                    xchg = (uint8_t*) p;
                    const long kb = hl::huge_mapped_kb(p);
                    std::fprintf(stderr, "maya-glm-helper: the prompt exchange %.2f GB mapped%s%.2f GB in huge pages\n",
                                 xbytes / 1073741824.0, kb < 0 ? "" : ", ", kb < 0 ? 0.0 : kb / 1048576.0);
                } else std::fprintf(stderr, "maya-glm-helper: the prompt exchange did not map\n");
            }
            if (xfd >= 0) ::close(xfd);   // (mapped or not: a mapping holds its own reference to the file)
            xfd = -1;
            // (the lead's request, before its answer takes the field: bit 2 - the exchange's x and out in 16-bit rows,
            // MAYA_GLM_LINK_PF_ROWS16 there)
            const hl::PfRows rows = (c->c & 4) != 0 ? hl::PfRows::F16 : hl::PfRows::F32;
            c->c = xchg != nullptr ? 1 : 0;   // (the answer: 1, this program reads the exchange)
            // (the window call: kComputeWin; an expert by key - a prompt's, a fetch's: kCapOwn, which this build always
            // has; a prompt expert read from the tier into this card's VRAM: kCapStaged, when the card held the slots)
#if defined(MAYA_USE_HIP)
            if (ok && !h.integrated() && !h.pf_staged_alloc(err)) {
                std::fprintf(stderr, "maya-glm-helper: %s (a prompt's tier experts are staged on the lead as before)\n",
                             err.c_str());
                err.clear();
            }
#endif
            c->caps = ok ? (h.win_ready() ? hl::kCapWin : 0u) | hl::kCapOwn |
                              (h.pf_staged_slots() > 0 ? hl::kCapStaged : 0u) |
                              (c->x3_on != 0 ? 0u : hl::kCapRows16)
                        : 0u;
            c->d = ok && h.integrated() ? 1 : 0;   // (0: a discrete card - where its prompts come from is the lead's MAYA_GLM_HELPER_PROMPT, open_link)
            if (ok && xchg != nullptr && !h.pf_attach(xchg, (size_t) xbytes, xcap, rows, err)) {
                std::fprintf(stderr, "maya-glm-helper: %s (the lead's prompts stream as before)\n", err.c_str());
                err.clear();
                (void) cudaHostUnregister(xchg);
                munmap(xchg, (size_t) xbytes);
                xchg = nullptr;
                c->c = 0;
            } else if (ok && xchg != nullptr) {
                for (int t = 0; t < 64; ++t)
                    c->pf_types[t] = (uint8_t) h.pf_type_bits(t);
#ifdef MAYA_USE_HIP
                c->x3_pf = c->x3_on != 0 ? 1 : 0;   // (an EXL3 pack: its experts' prompt rows through pf_run_x3)
                if (c->x3_on != 0 && !h.pf_x3_init(err)) {   // (its scratch now, not in the first prompt)
                    std::fprintf(stderr, "maya-glm-helper: %s (EXL3 prompt calls will fail)\n", err.c_str());
                    err.clear();
                    c->x3_pf = 0;
                }
#endif
            }
            // (with 16-bit rows the prompt path takes more VRAM than with 32, at the first prompt call, after the
            // cache is sized: the difference is added to the cache's headroom before that)
            if (ok && !h.integrated())
                h.set_prompt_hold(h.pf_rows16_need());
            break;
        }
        case hl::kPrompt:
        case hl::kPromptX3: {
            const auto p0 = std::chrono::steady_clock::now();
            // the experts' blobs: lead addresses in the shared tier, as this program maps them
            static std::vector<const uint8_t*> blobs;
            static std::vector<const uint8_t*> tier;   // (Ctl::d = 3: an expert's bytes in the tier, read for this call)
            const int pn = std::max(0, std::min(c->pf_n, hl::kPfMaxExperts));
            blobs.assign((size_t) pn, nullptr);
            tier.clear();
            if (c->d == 3) tier.assign((size_t) pn, nullptr);
            if (xchg != nullptr) {
                size_t sb = 0;   // (the call's exchange slot: glm_helper_link.hpp pf_slot_layout)
                const hl::PfLayout sl = hl::pf_slot_layout((size_t) xcap, (size_t) n_embd, c->pf_slot, &sb,
                                                       h.pf_rows16() ? hl::PfRows::F16 : hl::PfRows::F32);
                const uint64_t* lp = (const uint64_t*) (xchg + sb + sl.keys);
                if (c->d == 2 || c->d == 3) {   // by key (kCapOwn): the bytes this helper holds itself, as its GPU reads them
                    for (int j = 0; j < pn && ok; ++j) {
                        size_t b = 0;
                        if (c->d == 3 && (lp[j] & hl::kStagedAddr) != 0) {   // (by its address: read from the tier, kCapStaged)
                            if ((tier[(size_t) j] = mine(lp[j] & ~hl::kStagedAddr, 1)) == nullptr) {
                                ok = false;
                                err = "a prompt expert outside the shared RAM tier";
                            }
                        } else if ((blobs[(size_t) j] = h.held((int) lp[j], b, err)) == nullptr) ok = false;
                    }
                } else {
                    for (int j = 0; j < pn; ++j) blobs[(size_t) j] = mine(lp[j], 1);   // lead addresses in the tier
                }
            }
            if (c->op == hl::kPromptX3) {   // an EXL3 pack's experts: the layer's blob layout came with the call
                maya::kernels::exl3::ExpertLayout lay;
                for (int r = 0; r < 3; ++r) {
                    lay.suh[r] = (size_t) c->x3_suh[r];
                    lay.svh[r] = (size_t) c->x3_svh[r];
                    lay.trellis[r] = (size_t) c->x3_trellis[r];
                    lay.k2[r] = c->x3_k2[r];
                    lay.gg_type[r] = c->x3_gg[r];
                }
                lay.cb = c->x3_cb;
                lay.fmt = c->x3_fmt;
                ok = xchg != nullptr && h.pf_run_x3(lay, c->limit, c->pf_T, c->pf_K, pn, c->pf_rows, c->pf_r0,
                                                    blobs.data(), err, c->pf_slot);
            } else {
                ok = xchg != nullptr && h.pf_run(c->gu_type, c->d_type, (size_t) c->down_off, c->limit,
                                                 c->pf_dsa != 0, c->pf_T, c->pf_K, pn, c->pf_rows, c->pf_r0,
                                                 blobs.data(), err, c->pf_slot, c->d == 3 ? tier.data() : nullptr);
            }
            if (xchg == nullptr) err = "no prompt exchange";
            c->pf_gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
            break;
        }
        case hl::kReserve:
            ok = h.reserve((int) c->a, (size_t) c->b, err);
            if (ok) c->b = (int64_t) (h.available() + h.used());   // (what this GPU holds: a discrete card's VRAM budget)
            break;
        case hl::kInsert: {
            // (c->d = 2: the bytes are in the stage, not the lead's tier - an expert the lead's RAM tier does not
            // hold; a value no replacement uses, so a lead built before it is read as it was)
            const uint8_t* p = c->d == 2 ? c->stage : mine(c->host, (size_t) c->b);
            ok = p != nullptr && h.insert((int) c->a, p, (size_t) c->b, (size_t) c->c, err);
            if (p == nullptr) err = "an expert outside the shared RAM tier";
            break;
        }
        case hl::kReplace: {
            const uint8_t* p = c->d != 0 ? c->stage : mine(c->host, 1);
            ok = p != nullptr && h.replace((int) c->a, (int) c->b, p, err);
            if (p == nullptr) err = "a replacement outside the shared RAM tier";
            break;
        }
        case hl::kFetch: {   // the bytes of experts this helper owns (kCapOwn): its VRAM, into the stage, for the lead
            const auto* fc = (const hl::FetchCall*) c->stage;
            if (fc->n <= 0 || fc->n > hl::kFetchMax) {
                ok = false;
                err = "a fetch of " + std::to_string(fc->n) + " experts";
            }
            for (int i = 0; ok && i < fc->n; ++i) {
                size_t bytes = 0;
                const uint8_t* src = h.held(fc->keys[i], bytes, err);
                if (src == nullptr) {
                    ok = false;
                    break;
                }
                if (bytes > hl::kStage) {
                    ok = false;
                    err = "an expert larger than the stage";
                    break;
                }
                if (fc->off[i] < 4096 || fc->off[i] > hl::kStage - bytes) {
                    ok = false;
                    err = "a fetch's place is outside the stage";
                } else if (cudaMemcpy(c->stage + fc->off[i], src, bytes, cudaMemcpyDefault) != cudaSuccess) {
                    ok = false;
                    err = std::string("the copy out of the helper's memory: ") + cudaGetErrorString(cudaGetLastError());
                }
            }
            break;
        }
        case hl::kCompute:
            ok = h.compute(c->gu_type, c->d_type, (size_t) c->down_off, c->limit, c->ne, c->keys, c->w, c->x, c->out, err);
            break;
        case hl::kComputeWin: {   // a verify window's layer: the header and the rows in the stage
            const auto w0 = std::chrono::steady_clock::now();
            auto* wc = (hl::WinCall*) c->stage;
            ok = h.win_run(c->gu_type, c->d_type, (size_t) c->down_off, c->limit, *wc,
                           (const float*) (c->stage + hl::win_x_off()), (float*) (c->stage + hl::win_out_off()), err);
            wc->gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - w0).count();
            break;
        }
        case hl::kComputeX3: {   // an EXL3 pack's experts: the layer's blob layout came with the call
            maya::kernels::exl3::ExpertLayout lay;
            for (int r = 0; r < 3; ++r) {
                lay.suh[r] = (size_t) c->x3_suh[r];
                lay.svh[r] = (size_t) c->x3_svh[r];
                lay.trellis[r] = (size_t) c->x3_trellis[r];
                lay.k2[r] = c->x3_k2[r];
                lay.gg_type[r] = c->x3_gg[r];
            }
            lay.cb = c->x3_cb;
            lay.fmt = c->x3_fmt;
            ok = h.compute_exl3(lay, c->limit, c->ne, c->keys, c->w, c->x, c->out, err);
            break;
        }
        case hl::kQuit:
            h.close();
            c->status = 0;
            c->rep.store(seq, std::memory_order_release);
            return 0;
        default:
            ok = false;
            err = "unknown request " + std::to_string(c->op);
        }
        c->status = ok ? 0 : 1;
        if (!ok) {
            std::snprintf(c->err, sizeof c->err, "%s", err.c_str());
            std::fprintf(stderr, "maya-glm-helper: %s\n", err.c_str());
        }
        c->rep.store(seq, std::memory_order_release);
    }
#endif
}
