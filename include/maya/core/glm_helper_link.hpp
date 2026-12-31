#pragma once
// MAYA_GLM_EXPERT_HELPER=link: the GLM expert helper in a second program (Linux).  The lead (this engine, e.g. a CUDA
// build on an NVIDIA card) keeps the trunk; its RAM tier lives in shared memory (memfd) that the helper program (e.g.
// a HIP build on an AMD APU, maya-glm-helper) maps and registers with its own GPU, so the helper reads the experts it
// owns in place - the same ownership, routing and answers as the in-process integrated helper, across two GPU
// runtimes.  Requests and answers go through one shared control block: the input row, the plan (keys, weights) and
// the result row, a sequence number each way (spin-wait).
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace maya::core::hlink {

inline bool wanted() {
#ifdef __linux__
    const char* h = std::getenv("MAYA_GLM_EXPERT_HELPER");
    return h != nullptr && std::strcmp(h, "link") == 0;
#else
    return false;
#endif
}

constexpr uint32_t kMagic = 0x4d474c4bu;   // "MGLK"
constexpr int kMaxEmbd = 8192;
constexpr size_t kStage = (size_t) 64 << 20;   // an insert's or a replacement's bytes when they are not in the shared tier; a fetch's

// MAYA_GLM_HELPER_PROMPT: where a prompt takes an expert a DISCRETE linked helper owns.  ram: as any expert outside
// the lead's pool - staged from the RAM tier's copy, or read from the pack where the tier holds none (the first
// behaviour); helper: computed there (the prompt exchange, each expert by key: kCapOwn, from the copy in the helper's
// own VRAM).  An integrated helper (an APU) reads the tier in place: none of this is for it.
enum class Prompt { Ram, Helper };
inline bool prompt_from(const char* word, Prompt& out) {
    if (word == nullptr || *word == '\0' || std::strcmp(word, "ram") == 0) out = Prompt::Ram;
    else if (std::strcmp(word, "helper") == 0) out = Prompt::Helper;
    else return false;
    return true;
}
inline Prompt prompt() {
    Prompt p = Prompt::Ram;   // (a word that is none of them: fast_helper_setup refuses the start and says so)
    (void) prompt_from(std::getenv("MAYA_GLM_HELPER_PROMPT"), p);
    return p;
}
inline const char* prompt_name(Prompt p) {
    return p == Prompt::Helper ? "helper" : "ram";
}
// MAYA_GLM_HELPER_STAGED=1 (with "helper", a DISCRETE linked helper that answers kCapStaged): the RAM-tier experts a
// prompt would stage onto the lead's GPU are read by the helper from the mapped tier into its VRAM and computed there
// - the call names each by its LEAD address (kPrompt with Ctl::d = 3).
inline bool staged_on() {
    const char* v = std::getenv("MAYA_GLM_HELPER_STAGED");
    return v != nullptr && std::strcmp(v, "1") == 0;
}
// The rows a prompt call's window holds (MAYA_GLM_LINK_PF_WIN, default 8192).  With MAYA_GLM_HELPER_STAGED the lead
// hands the tier's experts over while the call's rows (its tokens by the experts a token routes) fit staged_rows_cap:
// beyond it a prompt is staged on the lead's GPU, as without the setting.  Measured on two B60s and two MI50s with
// Maya-L: a 2K prompt's halves 4.0 and 4.25 s with the bound, 10.9 and 5.8 s without the setting; an 8K prompt left
// to the helper (no bound) took card 1's half from 11.5 s to 22.4 s.  A call reads each of its tier experts once (82
// to 85 experts, 164 to 170 copies, 1 GB a 2K call; none twice), so the bound has no bytes to save: why the helper
// loses at 8K is not placed (maya-l-staged-2026-12-21, section 8).
inline int64_t staged_rows_cap() {
    const char* v = std::getenv("MAYA_GLM_LINK_PF_WIN");
    const int w = v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : 8192;
    return 2 * (int64_t) std::max(w, 256);
}
// MAYA_GLM_LINK_PF_ROWS16=1 (with "helper", a DISCRETE linked helper that answers kCapRows16): the prompt exchange
// carries x and the weighted sum in 16-bit rows instead of 32.  The lead sends the FFN's input as it holds it for its
// own GEMMs (fp16, S->x16), the helper widens it once for its quantizer, accumulates the sum in its VRAM and writes it
// back as fp16, and the lead adds it through its fp16 add.  A call's two copies are half the bytes: on the B60 that
// sits on a Gen3 x4 port they were 66 MB a layer at 2048 tokens, about 37 ms.
inline bool pf_rows16_on() {
    const char* v = std::getenv("MAYA_GLM_LINK_PF_ROWS16");
    return v != nullptr && std::strcmp(v, "1") == 0;
}
// The form of the exchange's x and out: 32-bit floats, or 16-bit (fp16) with MAYA_GLM_LINK_PF_ROWS16.
enum class PfRows : int32_t { F32 = 0, F16 = 1 };
constexpr size_t pf_row_bytes(PfRows r) { return r == PfRows::F16 ? sizeof(uint16_t) : sizeof(float); }
// fp16 <-> float on the host, by bits, for a thread that writes or reads the exchange's 16-bit rows (the rounding is
// to nearest, ties to even, as the cards')
inline uint16_t f32_to_f16_bits(float f) {
    uint32_t w;
    std::memcpy(&w, &f, sizeof w);
    const uint32_t sign = (w >> 16) & 0x8000u, e = (w >> 23) & 0xffu;
    uint32_t m = w & 0x7fffffu;
    if (e == 0xffu) return (uint16_t) (sign | 0x7c00u | (m != 0 ? 0x200u : 0u));
    const int32_t n = (int32_t) e - 127 + 15;
    if (n >= 0x1f) return (uint16_t) (sign | 0x7c00u);
    if (n <= 0) {   // zero, or fp16's subnormals
        if (n < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - n), half = 1u << (shift - 1), rest = m & ((1u << shift) - 1u);
        const uint32_t r = (m >> shift) + ((rest > half || (rest == half && ((m >> shift) & 1u) != 0)) ? 1u : 0u);
        return (uint16_t) (sign | r);
    }
    const uint32_t rest = m & 0x1fffu;
    const uint32_t r = (m >> 13) + ((rest > 0x1000u || (rest == 0x1000u && ((m >> 13) & 1u) != 0)) ? 1u : 0u);
    return (uint16_t) (sign | (((uint32_t) n << 10) + r));   // (r at 0x400 carries into the exponent)
}
inline float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu, w;
    if (e == 0x1fu)
        w = sign | 0x7f800000u | (m << 13);
    else if (e != 0)
        w = sign | ((e + 127 - 15) << 23) | (m << 13);
    else if (m == 0)
        w = sign;
    else {
        uint32_t ex = 127 - 15 + 1;
        while ((m & 0x400u) == 0) {
            m <<= 1;
            --ex;
        }
        w = sign | (ex << 23) | ((m & 0x3ffu) << 13);
    }
    float f;
    std::memcpy(&f, &w, sizeof f);
    return f;
}
// kPrompt's Ctl::d: how a prompt call names its experts - by their lead addresses (an integrated helper reads the tier
// in place), by their keys (kCapOwn), or by either (an address has kStagedAddr set: kCapStaged)
enum class PfForm : int64_t { Addresses = 0, Keys = 2, KeysAndAddresses = 3 };

enum Op : int32_t { kOpen = 1, kReserve = 2, kInsert = 3, kReplace = 4, kCompute = 5, kQuit = 6, kPfOpen = 7, kPrompt = 8, kComputeX3 = 9, kPromptX3 = 10, kComputeWin = 11, kFetch = 12 };

// The prompt exchange (a second memfd): one MoE layer of a prompt chunk at a time.  The lead writes the chunk's FFN
// input x (T rows), the sorted rows' positions and weights (pos/rw, T x K) and, for the rows of the experts the helper
// owns, each row's token and each expert's key and row count; the helper computes those experts in place and writes
// the weighted sum of their rows per token into out (T rows), which the lead adds into its FFN output.  x and out are
// floats, or 16-bit rows with MAYA_GLM_LINK_PF_ROWS16 (PfRows::F16): the layout is the smaller for it, and every
// caller of the exchange is of one form.
constexpr int kPfMaxK = 16, kPfMaxExperts = 2048;
// Ctl::pf_types: what the helper's prompt products do with a ggml type - MMQ multiplies it; the fused kernel decodes
// it as a gate/up, as a down matrix.  A layer's pair: 1 fused (gate/up and down), 2 MMQ's gate/up and the fused
// down, 0 MMQ, -1 no product (the lead keeps such a layer).
constexpr int kPfMmq = 1, kPfFusedGu = 2, kPfFusedDown = 4;
inline int pf_pair_mode(int gu_bits, int d_bits) {
    if ((gu_bits & kPfFusedGu) && (d_bits & kPfFusedDown)) return 1;
    if ((gu_bits & kPfMmq) && (d_bits & kPfFusedDown)) return 2;
    if ((gu_bits & kPfMmq) && (d_bits & kPfMmq)) return 0;
    return -1;
}
struct PfLayout {
    size_t x = 0, out = 0, pos = 0, rw = 0, rtok = 0, keys = 0, cnts = 0, bytes = 0;
    constexpr PfLayout(size_t cap_tokens, size_t n_embd, PfRows rows) {
        const auto up = [](size_t b) { return (b + 4095) & ~(size_t) 4095; };
        const size_t rows_bytes = cap_tokens * n_embd * pf_row_bytes(rows);
        size_t at = 0;
        x = at;    at += up(rows_bytes);
        out = at;  at += up(rows_bytes);
        pos = at;  at += up(cap_tokens * kPfMaxK * sizeof(int32_t));
        rw = at;   at += up(cap_tokens * kPfMaxK * sizeof(float));
        rtok = at; at += up((cap_tokens * kPfMaxK + 512) * sizeof(int32_t));
        keys = at; at += up(kPfMaxExperts * sizeof(uint64_t));   // each expert's blob: a LEAD address (shared tier); or its KEY (kPrompt with Ctl::d = 2: kCapOwn); or either (Ctl::d = 3: an address has kStagedAddr set)
        cnts = at; at += up(kPfMaxExperts * sizeof(int32_t));
        bytes = at;
    }
};
// The exchange's slots: slot 0 = one layout for chunks up to cap tokens; slots 1 and 2 = two layouts for up to cap / 2
// tokens each, side by side in the same bytes (the staggered prompt pipeline keeps one chunk half's layer in each
// while the other's is computed).  base: the slot's first byte in the exchange.
inline PfLayout pf_slot_layout(size_t cap_tokens, size_t n_embd, int slot, size_t* base, PfRows rows) {
    if (slot <= 0) {
        *base = 0;
        return PfLayout(cap_tokens, n_embd, rows);
    }
    const PfLayout h(cap_tokens / 2, n_embd, rows);
    *base = (size_t) (slot - 1) * h.bytes;
    return h;
}
constexpr size_t pf_exchange_bytes(size_t cap_tokens, size_t n_embd, PfRows rows) {
    const size_t one = PfLayout(cap_tokens, n_embd, rows).bytes, two = 2 * PfLayout(cap_tokens / 2, n_embd, rows).bytes;
    return one > two ? one : two;
}

// kComputeWin: a verify window's layer in ONE call - every token's own plan (its keys and weights, in its route's
// order), input row and result row; the helper runs the token path's kernels for all of them in one gate/up and one
// down launch (kernels::glmf::moe_experts_multi), so each token's sum is kCompute's for it, bit for bit.  The call
// lives in Ctl::stage (which only a kReplace, a kInsert whose bytes are not in the shared tier - Ctl::d = 2, no
// replacement's value - or a kFetch uses otherwise, never beside a call): the header at 0, the input rows at
// win_x_off(), the result rows at win_out_off(), a row every kMaxEmbd floats.  Ctl::caps says whether the helper
// program has it (kCapWin, kOpen's answer; a helper built before it leaves 0 there).
constexpr uint32_t kCapWin = 1u;
constexpr int kWinTokens = 16;
struct WinCall {
    int32_t T, k;                    // the tokens; the widest plan among them (ne[t] <= k <= 8)
    int32_t ne[kWinTokens];
    int32_t keys[kWinTokens][8];
    float w[kWinTokens][8];
    double gpu_ms;                   // the helper's answer: its time for the call (host clock, ms)
};
constexpr size_t win_x_off() { return 4096; }
constexpr size_t win_out_off() { return win_x_off() + (size_t) kWinTokens * kMaxEmbd * sizeof(float); }

// kCapOwn (kOpen's answer): this helper program holds each expert it owns at an address its GPU reads itself - a
// discrete card's VRAM copy, an APU's mapped tier - and so takes an expert by KEY: a prompt's (kPrompt with Ctl::d = 2:
// PfLayout::keys are keys) and a fetch's.  kFetch: the bytes of experts the helper owns, for a lead that keeps no host
// copy of them (a discrete helper beside a lead of another vendor: no card-to-card copy exists between the two
// runtimes, so the bytes go the helper's VRAM -> Ctl::stage -> the lead).  The call's header at the stage's start, the
// lead's places for the blobs after it (each aligned, together at most fetch_room() bytes); the helper copies
// and answers.  A helper built before it leaves the bit out of caps.
constexpr uint32_t kCapOwn = 2u;
// kCapStaged (kOpen's answer): this helper program, a discrete card's, reads a prompt expert the lead names by its
// tier address into a slot of its VRAM and computes it there (kPrompt with Ctl::d = 3: PfLayout::keys are keys and
// addresses, an address with kStagedAddr set) - the experts the lead would otherwise stage onto its own GPU
// (MAYA_GLM_HELPER_STAGED).  A helper built before it leaves the bit out of caps, and the lead stages them.
constexpr uint32_t kCapStaged = 4u;
// kCapRows16 (kOpen's answer): this helper program takes the exchange's x and out as 16-bit rows where the lead's
// request asks for them (kOpen's request, Ctl::c bit 2; MAYA_GLM_LINK_PF_ROWS16 on the lead).  A helper built before it
// leaves the bit out of caps, and the lead that asked stops with a line rather than let it read half a row as a float.
constexpr uint32_t kCapRows16 = 8u;
constexpr uint64_t kStagedAddr = 1ull << 63;
constexpr int kFetchMax = 32;
struct FetchCall {
    int32_t n;                     // the experts, each a key the helper owns (keys[0..n))
    int32_t keys[kFetchMax];
    uint64_t off[kFetchMax];       // each blob's place in the stage, as the lead asked for it
};
constexpr size_t fetch_room() { return kStage - 4096; }   // the bytes a call's blobs have, after the header's page

struct alignas(64) Ctl {
    uint32_t magic;
    uint32_t ready;                 // the helper program set it once its regions are mapped and registered
    char pad0[56];
    std::atomic<uint32_t> req;      // the lead: the request's sequence (written last)
    char pad1[60];
    std::atomic<uint32_t> rep;      // the helper: the sequence it answered (written last)
    int32_t status;                 // 0: done; else err holds why
    uint32_t caps;                  // kOpen's answer: what this helper program can do beyond the first calls (kCapWin)
    char pad2[52];
    int32_t op, ne, gu_type, d_type;
    uint64_t down_off;
    float limit;
    int32_t keys[8];
    float w[8];
    int64_t a, b, c, d;
    uint64_t host;                  // a pointer in the LEAD's address space (translated by the helper)
    int32_t pf_T, pf_K, pf_n, pf_rows, pf_r0, pf_dsa, pf_nff, pf_slot;   // kPrompt: the layer's chunk (PfLayout; pf_slot: pf_slot_layout)
    double pf_gpu_ms;               // kPrompt: the helper's time for it (host clock, ms)
    uint8_t pf_types[64];           // kOpen's answer: the helper's prompt products by ggml type (kPfMmq | kPfFusedGu | kPfFusedDown)
    // kOpen: x3_on = 1 for an EXL3 pack's experts (the helper makes its EXL3 kernels' scratch), its answer x3_pf = 1
    // when the helper's prompt products cover EXL3 experts; kComputeX3 / kPromptX3: the layer's blob layout
    // (kernels::exl3::ExpertLayout, field by field) - the call is kCompute's / kPrompt's otherwise
    int32_t x3_on, x3_cb, x3_fmt, x3_k2[3], x3_gg[3], x3_pf;
    uint64_t x3_suh[3], x3_svh[3], x3_trellis[3];
    // kOpen: the link's layout stamp (layout_stamp()): stamp_req in the lead's request, stamp_ans in the helper program's
    // answer, written before its status; a helper program built from another tree does not answer the lead's stamp (one
    // built before the stamp leaves 0 there, or writes its own error text over the place) and the lead stops with a line
    uint64_t stamp_req, stamp_ans;
    char err[512];
    float x[kMaxEmbd];
    float out[kMaxEmbd];
    uint8_t stage[kStage];
};

/// lead side: a shared, mapped block of `bytes` (memfd + mmap MAP_SHARED, every page faulted in); nullptr on failure.
/// The caller registers it with its own runtime.
void* shared_alloc(size_t bytes);
/// the shared blocks made so far: base, bytes, memfd
struct Block { void* base; size_t bytes; int fd; };
/// The link's layout stamp: a number each end computes from the header it was built with - the control block's size,
/// alignment and the offset of every field of it, the window and fetch calls' layouts, the exchange's layout for both
/// forms of its rows, and the constants a call's fields are bounded by.  kOpen carries it both ways: the lead writes
/// its stamp into its request (Ctl::stamp_req) and the helper program answers with its own (Ctl::stamp_ans, before
/// its status).  A helper program built from another tree does not answer the lead's stamp - one built before the
/// stamp leaves 0 there, or writes its own error text over the place - and the lead stops with one line instead of
/// reading a call's fields under another layout (remote_experts.cpp, open_link).
constexpr uint64_t stamp_byte(uint64_t h, uint64_t b) { return (h ^ (b & 0xffu)) * 0x100000001b3ull; }
constexpr uint64_t stamp_value(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) h = stamp_byte(h, v >> (8 * i));
    return h;
}
template <class... N>
constexpr uint64_t stamp_values(uint64_t h, N... n) {
    const uint64_t all[] = {(uint64_t) n..., 1u};
    for (uint64_t v : all) h = stamp_value(h, v);
    return h;
}
constexpr uint64_t layout_stamp() {
    constexpr PfLayout l32(8192, 8192, PfRows::F32), l16(8192, 8192, PfRows::F16);
    return stamp_values(0xcbf29ce484222325ull,
        kMagic, kMaxEmbd, kStage, kPfMaxK, kPfMaxExperts, kWinTokens, kFetchMax, kCapWin, kCapOwn, kCapStaged, kCapRows16,
        kStagedAddr, (int) kOpen, (int) kCompute, (int) kQuit, (int) kPfOpen, (int) kPrompt, (int) kComputeX3, (int) kPromptX3,
        (int) kComputeWin, (int) kFetch, win_x_off(), win_out_off(), fetch_room(), sizeof(WinCall), sizeof(FetchCall),
        offsetof(WinCall, T), offsetof(WinCall, ne), offsetof(WinCall, keys), offsetof(WinCall, w), offsetof(WinCall, gpu_ms),
        offsetof(FetchCall, n), offsetof(FetchCall, keys), offsetof(FetchCall, off),
        l32.x, l32.out, l32.pos, l32.rw, l32.rtok, l32.keys, l32.cnts, l32.bytes,
        l16.x, l16.out, l16.pos, l16.rw, l16.rtok, l16.keys, l16.cnts, l16.bytes,
        pf_exchange_bytes(8192, 8192, PfRows::F32), pf_exchange_bytes(8192, 8192, PfRows::F16),
        sizeof(Ctl), alignof(Ctl),
        offsetof(Ctl, magic), offsetof(Ctl, ready), offsetof(Ctl, req), offsetof(Ctl, rep), offsetof(Ctl, status),
        offsetof(Ctl, caps), offsetof(Ctl, op), offsetof(Ctl, ne), offsetof(Ctl, gu_type), offsetof(Ctl, d_type),
        offsetof(Ctl, down_off), offsetof(Ctl, limit), offsetof(Ctl, keys), offsetof(Ctl, w), offsetof(Ctl, a), offsetof(Ctl, b),
        offsetof(Ctl, c), offsetof(Ctl, d), offsetof(Ctl, host), offsetof(Ctl, pf_T), offsetof(Ctl, pf_K), offsetof(Ctl, pf_n),
        offsetof(Ctl, pf_rows), offsetof(Ctl, pf_r0), offsetof(Ctl, pf_dsa), offsetof(Ctl, pf_nff), offsetof(Ctl, pf_slot),
        offsetof(Ctl, pf_gpu_ms), offsetof(Ctl, pf_types), offsetof(Ctl, x3_on), offsetof(Ctl, x3_cb), offsetof(Ctl, x3_fmt),
        offsetof(Ctl, x3_k2), offsetof(Ctl, x3_gg), offsetof(Ctl, x3_pf), offsetof(Ctl, x3_suh), offsetof(Ctl, x3_svh),
        offsetof(Ctl, x3_trellis), offsetof(Ctl, stamp_req), offsetof(Ctl, stamp_ans), offsetof(Ctl, err), offsetof(Ctl, x),
        offsetof(Ctl, out), offsetof(Ctl, stage));
}
constexpr uint64_t kLayoutStamp = layout_stamp();
const std::vector<Block>& blocks();
/// a fresh control block (memfd); its fd in fd
Ctl* ctl_alloc(int& fd);
/// whether [p, p + bytes) lies in one of the shared blocks (the helper program can read it in place)
bool in_shared(const void* p, size_t bytes);
/// of a /proc/buddyinfo text, the bytes in free 2 MB blocks and up: every zone's counts of orders 9 and up, each by
/// its size
size_t huge_free_in(const std::string& text);
/// /proc/buddyinfo read into free_bytes by that rule, false when the file cannot be read
bool huge_free_bytes(size_t& free_bytes);
/// of the mapping holding p, the KB in huge pages (/proc/self/smaps), or -1 when it cannot be read
long huge_mapped_kb(const void* p);
/// the prompt exchange (not in blocks()), in three steps - the memory file first (xchg_create: its fd, -1 on failure;
/// no page allocated yet, the helper program inherits the fd); its pages written, once the helper's answer says it
/// reads it (xchg_map_huge: the helper program's side, which registers the whole block with its card - its pages made
/// huge as far as the machine gives blocks for, in a bounded wait, the rest left as before; nullptr on failure);
/// and the lead's mapping of them, populated as ever (xchg_map; nullptr on failure).  An exchange nobody reads would be
/// pinned RAM for nothing: 1 GiB at the default chunk.
int xchg_create(size_t bytes);
void* xchg_map_huge(int fd, size_t bytes);
void* xchg_map(int fd, size_t bytes);
/// helper side: [host, host + bytes) is a block this process's GPU reads at its own address `dev` (the block's pages
/// imported as buffers, not a registration of the host range); device_view: the GPU address standing for host
/// pointer p, nullptr when p lies in no such block (the caller then asks its runtime, as before)
void add_device_view(const void* host, size_t bytes, void* dev);
void* device_view(const void* p);

}  // namespace maya::core::hlink
