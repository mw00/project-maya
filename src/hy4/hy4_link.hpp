// src/hy4/hy4_link.hpp - maya-hy4's link (HY4_LINK_EXE): the routed experts the lead's VRAM does not hold computed on
// another GPU by a second maya-hy4, in place of the CPU lane.  The lead (this engine as always: every layer, the
// caches, the head, the drafts and the experts its VRAM holds) starts the helper (`maya-hy4 --link-helper`, e.g. the
// HIP build on an AMD GPU beside an NVIDIA card - two GPU runtimes, so two programs) and shares one block of memory
// with it: the header below, each MoE layer's masks, and the rows of one call.  The helper loads the routed experts
// its memory holds (a unified-memory APU: what the RAM leaves; a card: its VRAM) and answers a call - a layer's picks
// and weights, its latent rows - with each token's weighted sum of the experts it takes, as the CPU lane answers it.
//
// An entry of an expert the lead's VRAM holds is the lead's own; else the helper's when it owns the expert; else the
// CPU lane's.  The helper computes with the engine's own expert kernels, so its sums differ from the CPU lane's in
// the last bits (as the GPU's own experts do) and are the same from run to run.
//
// No GPU in this header: the layout, the block and the wait (the tests run them without one).  Linux only.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hy4::link {

// (no <immintrin.h> here: this header is read by the GPU compilers too, and nvcc's front end stops in its newer parts)
/// The spin-wait hint
inline void relax() {
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
    __asm__ __volatile__("pause");
#elif defined(__GNUC__) && defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}
/// A word another program's GPU writes (the call's answer): read and written as it lies
inline uint32_t peek(const uint32_t* p) { return *(const volatile uint32_t*) p; }
inline void poke(uint32_t* p, uint32_t v) { *(volatile uint32_t*) p = v; }

constexpr uint32_t kMagic = 0x4b4c3448u;   // "H4LK"
constexpr uint32_t kVersion = 1;           // (the block's layout: a lead and a helper of two versions do not link)
constexpr int kMaxLayers = 96;
constexpr size_t kPage = 4096;

/// A MoE layer's routed experts as the lead holds them: the helper lays its blobs out the same (its own reading of
/// the pack must come to these, or it does not start)
struct LayerInfo {
    int32_t il = 0;              // the layer
    int32_t tg = 0, td = 0;      // ggml's types of gate / up and of down
    int32_t ffe = 0;             // an expert's width
    float limit = 0.0f;          // the SwiGLU clamp
    uint32_t n_res = 0;          // the experts the lead's VRAM holds (said in the helper's log)
    uint64_t tr[3] = {0, 0, 0};  // gate, up, down in a blob
    uint64_t blob = 0;
};

struct Hdr {
    uint32_t magic = 0, version = 0;
    // the lead's: the model's shape and the block's parts
    int32_t n_layers = 0;        // the MoE layers listed in layer[] (a call names one by its place there)
    int32_t n_expert = 0, n_used = 0, n_lat = 0;
    int32_t t_cap = 0;           // the most tokens a call brings (the lead's prompt chunk)
    int32_t win = 0;             // the token path's tokens at most (k::kMaxWin)
    uint64_t bytes = 0;
    uint64_t off_owned = 0, off_vram = 0, off_rank = 0, off_ids = 0, off_w = 0, off_lat = 0, off_out = 0;
    LayerInfo layer[kMaxLayers];
    // the lead's state
    alignas(64) std::atomic<uint32_t> lead_ready;   // 1: its own memory is allocated - the helper sizes its share now
    std::atomic<uint32_t> quit;                      // 1: the helper ends
    std::atomic<uint32_t> vram_gen;                  // raised after the lead rewrote a vram mask (between requests)
    // the helper's state
    alignas(64) std::atomic<uint32_t> ready;         // 1: loaded; 2: it could not (err)
    uint32_t prompt_ok = 0;      // 1: prompt chunks too (its scratch for t_cap tokens is there)
    uint32_t integrated = 0;     // 1: its GPU's memory is the system's RAM
    int64_t owned = 0;           // the routed experts it holds, over the layers
    uint64_t owned_bytes = 0;
    double load_s = 0.0;
    char gpu[128] = {0};         // its GPU's name
    char err[256] = {0};
    // a call: the lead writes its rows (ids, w, lat), the layer and the tokens, then req; the helper's GPU writes out
    // and then rep (the call's sequence), or its host writes bad (a call it could not run)
    alignas(64) std::atomic<uint32_t> req;
    int32_t job_slot = 0, job_T = 0;
    alignas(64) uint32_t rep = 0;
    alignas(64) std::atomic<uint32_t> bad;
    char pad_[60] = {0};
};

struct Layout {
    size_t owned = 0;   // [n_layers][n_expert] bytes: 1 the helper holds the expert (written once, at its load)
    size_t vram = 0;    // [n_layers][n_expert] bytes: 1 the lead's VRAM holds it now (the lead's; vram_gen)
    size_t rank = 0;    // [n_layers][n_expert] uint16: the expert's place in the lead's order, 0 the most routed
    size_t ids = 0;     // [t_cap][16] int32: a call's picks, n_used a token
    size_t w = 0;       // [t_cap][16] float: their weights
    size_t lat = 0;     // [t_cap][n_lat] float: the latent rows
    size_t out = 0;     // [t_cap][n_lat] float: the helper's sums
    size_t bytes = 0;
};
inline size_t page_up(size_t b) { return (b + kPage - 1) & ~(kPage - 1); }
inline Layout layout(int n_layers, int n_expert, int n_lat, int t_cap) {
    Layout o;
    size_t at = page_up(sizeof(Hdr));
    const size_t m = (size_t) n_layers * (size_t) n_expert;
    o.owned = at, at += page_up(m);
    o.vram = at, at += page_up(m);
    o.rank = at, at += page_up(m * sizeof(uint16_t));
    o.ids = at, at += page_up((size_t) t_cap * 16 * sizeof(int32_t));
    o.w = at, at += page_up((size_t) t_cap * 16 * sizeof(float));
    o.lat = at, at += page_up((size_t) t_cap * (size_t) n_lat * sizeof(float));
    o.out = at, at += page_up((size_t) t_cap * (size_t) n_lat * sizeof(float));
    o.bytes = at;
    return o;
}
/// The header's offsets set from the layout (the lead), and checked against it (the helper: a block of another shape
/// is not this model's)
inline void put_layout(Hdr& h, const Layout& l) {
    h.bytes = l.bytes;
    h.off_owned = l.owned, h.off_vram = l.vram, h.off_rank = l.rank;
    h.off_ids = l.ids, h.off_w = l.w, h.off_lat = l.lat, h.off_out = l.out;
}
inline bool same_layout(const Hdr& h, const Layout& l) {
    return h.bytes == l.bytes && h.off_owned == l.owned && h.off_vram == l.vram && h.off_rank == l.rank &&
           h.off_ids == l.ids && h.off_w == l.w && h.off_lat == l.lat && h.off_out == l.out;
}

/// The experts a helper of `room` bytes holds a layer (the same count on every layer, n_expert at most): `per` the
/// bytes of one expert of every layer together.  All of them where they fit
inline int owned_a_layer(double room, double per, int n_expert) {
    if (per <= 0 || room <= 0) return 0;
    const double n = room / per;
    return n >= (double) n_expert ? n_expert : (int) n;
}
/// ... and which: the first `n` of the lead's order (rank: 0 the most routed) that its VRAM does not hold - where the
/// helper cannot hold all, an expert the lead computes itself would take a place for nothing.  n >= n_expert: all.
/// own[e] = 1; returns the count
inline int pick_owned(const uint16_t* rank, const uint8_t* vram, int n_expert, int n, uint8_t* own) {
    std::memset(own, 0, (size_t) n_expert);
    if (n >= n_expert) {
        std::memset(own, 1, (size_t) n_expert);
        return n_expert;
    }
    int got = 0;
    for (int r = 0; r < n_expert && got < n; ++r)   // (the ranks are a permutation: each place once)
        for (int e = 0; e < n_expert; ++e)
            if (rank[e] == (uint16_t) r) {
                if (!vram[e]) own[e] = 1, ++got;
                break;
            }
    return got;
}

/// A call's picks outside the lead's VRAM (on_lane(e)) split: the helper's (it owns the expert) are counted, the
/// others handed to cpu(t, e, w) - the CPU lane's entries.  Returns the helper's entries
template <class OnLane, class Cpu>
int split(const int* ids, const float* w, int T, int n_used, const uint8_t* owned, OnLane&& on_lane, Cpu&& cpu) {
    int mine = 0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < n_used; ++j) {
            const int e = ids[t * n_used + j];
            if (!on_lane(e)) continue;
            if (owned != nullptr && owned[e]) ++mine;
            else cpu(t, e, w[t * n_used + j]);
        }
    return mine;
}

enum Wait { kDone = 0, kBad = 1, kGone = 2, kTimeout = 3 };
/// The lead waits for call `seq`: kDone once the helper's GPU wrote rep, kBad when the helper said it could not run
/// it, kGone when alive() says the helper ended, kTimeout after timeout_s (now(): seconds).  A spin: the answer comes
/// within a millisecond on the token path, and a thread that sleeps comes back late
template <class Alive, class Now>
int wait(const Hdr& h, uint32_t seq, double timeout_s, Alive&& alive, Now&& now) {
    double t0 = -1.0;
    for (uint64_t spin = 0;; ++spin) {
        if (peek(&h.rep) == seq) return kDone;
        if ((spin & 1023) == 1023) {
            if (h.bad.load(std::memory_order_acquire) == seq) return kBad;
            const double t = now();
            if (t0 < 0) t0 = t;
            if ((spin & 65535) == 65535 && !alive()) return kGone;
            if (t - t0 > timeout_s) return kTimeout;
        }
        relax();
    }
}

#if defined(__linux__)
/// The lead's: a block of `bytes` both programs map (a memfd the helper inherits: no name in the file system, gone
/// with the two of them), every page there and zero; nullptr where the system gives none.  fd: the helper's handle
inline void* create(size_t bytes, int& fd) {
    fd = memfd_create("maya-hy4-link", 0);   // (no MFD_CLOEXEC: the helper inherits it)
    if (fd < 0) return nullptr;
    if (ftruncate(fd, (off_t) bytes) != 0) {
        ::close(fd);
        fd = -1;
        return nullptr;
    }
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    if (p == MAP_FAILED) {
        ::close(fd);
        fd = -1;
        return nullptr;
    }
    return p;
}
/// The helper's: the lead's block (fd inherited, `bytes` as the lead said - the file must hold them)
inline void* attach(int fd, size_t bytes) {
    struct stat st {};
    if (fd < 0 || fstat(fd, &st) != 0 || (size_t) st.st_size < bytes) return nullptr;
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, 0);
    return p == MAP_FAILED ? nullptr : p;
}
inline void release(void* p, size_t bytes, int fd) {
    if (p != nullptr) munmap(p, bytes);
    if (fd >= 0) ::close(fd);
}
#else
inline void* create(size_t, int& fd) {
    fd = -1;
    return nullptr;
}
inline void* attach(int, size_t) { return nullptr; }
inline void release(void*, size_t, int) {}
#endif

/// maya-hy4 --link-helper FD:BYTES --pack P (hy4_link_helper.cu): the helper's program - the lead's block mapped, the
/// experts loaded, the calls answered until the lead says quit or ends.  The exit code
int helper_main(const std::string& pack, int fd, size_t bytes);
/// maya-hy4 --link-bench L --pack P: layer L's experts on this GPU alone (no lead) - a token's call, a window's and a
/// prompt chunk's timed as the link runs them, in --bench-lane's units (n_call experts a token, n_tok tokens a call)
int bench_main(const std::string& pack, int layer, int n_call, int n_tok);

}  // namespace hy4::link
