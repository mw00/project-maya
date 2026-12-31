// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// v1245_guards.h - clean-room runtime guards, invariants, and opt-in helpers ported from v1.2.45:
//   #2299: NemoChonk MTP embedding dedup across 2D/4D GGUF tensors
//   #2314: NemoChonk avoid merged batched step for striped conversations
//   #2312: Hy4 single head-major layout invariant for RDNA prompt chunk attention
//   #2319: Hy4 per-(slot, n) DFly2/2.1 draft CUDA/HIP graph cache keyed by bound pointers
//   #2296: Hy4 preserve private host KV rows on extra TP slots during prefill/decode
//   #2303: Hy4 slot_load DFly2 shadow KV and cache rebind invariants
//   #2308 / #2325: DS4 compact expert host ring slot event fence, retry throttle, sticky-error guard
//   #2279: Hy4 explicit --chunk OOM planner diagnostic
//   #2249: DS4 pure-host markov-head Q8_0 env/default rule
//   #2157: DS4 engram.bin header and geometry validation
//   #2050: DS4 rhelper POSIX shared memory teardown and GPU error formatting
//   #2306: Hy4 HY4_IX_SPLIT=1 admission of 65,536 aligned pools (256K at KP=4)
//   #2302: Hy4 HY4_TP_PSTREAM_ASYNC canonical async stream state across staggered views
//   #2301: Hy4 HY4_EG_THREADS shared Engram crew sizing
//   #2297: Hy4 HY4_TP_PSTREAM_MAX_GB whole-layer pinned expert cap
//   #2289: Hy4 HY4_LANE_WAVE=1 wave-balanced CPU lane row blocks
//   #2283: NemoChonk MAYA_NC_BATCH_FIT_CONVS=1 per-conversation batched drafting slope + probe
//   #2298: DS4 MAYA_DS4_SLOT_PREFAULT Linux MADV_POPULATE_WRITE snapshot buffer prep
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#elif !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace maya::exec::v1245 {

// ---- #2299: NemoChonk MTP embedding dedup across 2D/4D GGUF tensors ----------------------------

struct TensorDedupDesc {
    int32_t  dtype  = 0;
    uint64_t nbytes = 0;
    uint64_t ne[4]  = {1, 1, 1, 1};
    uint32_t n_dims = 0;
};

// GGUF represents equivalent 2D [C, R] and 4D [C, R, 1, 1] tensors with identical canonical ne[0..3],
// dtype, and nbytes. Ignore n_dims differences so MTP embedding dedup matches both encodings.
inline bool same_gguf_tensor_shape_bytes(const TensorDedupDesc &a, const TensorDedupDesc &b) noexcept {
    if (a.dtype != b.dtype || a.nbytes != b.nbytes) return false;
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) return false;
    }
    return true;
}

// ---- #2314: NemoChonk striped conversation merged-batched-step guard ---------------------------

inline uint64_t nc_batch_graph_flags(uint32_t kv_mode, bool sel, bool striped, bool vw, int32_t own,
                                     uint64_t n_rows) noexcept {
    return static_cast<uint64_t>(kv_mode) |
           (static_cast<uint64_t>(sel ? 1u : 0u) << 8) |
           (static_cast<uint64_t>(striped ? 1u : 0u) << 9) |
           (static_cast<uint64_t>(vw ? 1u : 0u) << 10) |
           (static_cast<uint64_t>(static_cast<uint32_t>(own)) << 16) |
           (n_rows << 48);
}

inline bool nc_can_merge_batched_step(bool has_idx0, bool has_stripe_pt, bool has_stripe_k,
                                      bool conv_striped) noexcept {
    if (!has_idx0) return false;
    if (has_stripe_pt || has_stripe_k || conv_striped) return false;
    return true;
}

// ---- #2312: Hy4 RDNA prompt chunk attention single-layout invariant ----------------------------

inline bool rdna_prompt_attn_layout_consistent(int total_subbatches, int packed_subbatches) noexcept {
    if (packed_subbatches <= 0) return true;
    return total_subbatches > 0 && packed_subbatches == total_subbatches;
}

inline size_t rdna_pack_heads_elem_offset(int h, int t, int t0, int t_tot, int ldd) noexcept {
    const int eff_tot = t_tot > 0 ? t_tot : (t0 + t + 1);
    const int eff_t0  = t_tot > 0 ? t0 : 0;
    return (static_cast<size_t>(h) * static_cast<size_t>(eff_tot) + static_cast<size_t>(eff_t0 + t)) *
           static_cast<size_t>(ldd);
}

// ---- #2319: Hy4 per-(slot, n) DFly2/2.1 draft CUDA/HIP graph cache -----------------------------

inline constexpr int kMaxDflyGraphLayers = 16;
inline constexpr int kMaxDflyGraphN      = 16;

struct DflyGraphLayerPtrs {
    const void *kv    = nullptr;
    const void *tag   = nullptr;
    const void *hrows = nullptr;

    bool operator==(const DflyGraphLayerPtrs &o) const noexcept {
        return kv == o.kv && tag == o.tag && hrows == o.hrows;
    }
    bool operator!=(const DflyGraphLayerPtrs &o) const noexcept { return !(*this == o); }
};

struct DflyGraphKey {
    int seq      = 0;
    int n        = 0;
    int n_layers = 0;
    const void *snap    = nullptr;
    const void *snap_nk = nullptr;
    const void *hring   = nullptr;
    std::array<DflyGraphLayerPtrs, kMaxDflyGraphLayers> layers{};

    bool operator==(const DflyGraphKey &o) const noexcept {
        if (seq != o.seq || n != o.n || n_layers != o.n_layers ||
            snap != o.snap || snap_nk != o.snap_nk || hring != o.hring) {
            return false;
        }
        if (n_layers < 0 || n_layers > kMaxDflyGraphLayers) return false;
        for (int i = 0; i < n_layers; ++i) {
            if (layers[static_cast<size_t>(i)] != o.layers[static_cast<size_t>(i)]) return false;
        }
        return true;
    }
    bool operator!=(const DflyGraphKey &o) const noexcept { return !(*this == o); }
};

template <class LayerGetter>
inline bool make_dfly_graph_key(int seq, int n, int n_layers, const void *snap, const void *snap_nk,
                                const void *hring, LayerGetter &&get_layer, DflyGraphKey &out) {
    out = DflyGraphKey{};
    if (seq < 0 || n < 1 || n > kMaxDflyGraphN || n_layers < 0 || n_layers > kMaxDflyGraphLayers) {
        return false;
    }
    if (snap == nullptr || snap_nk == nullptr || hring == nullptr) return false;
    out.seq      = seq;
    out.n        = n;
    out.n_layers = n_layers;
    out.snap     = snap;
    out.snap_nk  = snap_nk;
    out.hring    = hring;
    for (int i = 0; i < n_layers; ++i) {
        const DflyGraphLayerPtrs lp = get_layer(i);
        if (lp.kv == nullptr) return false;
        out.layers[static_cast<size_t>(i)] = lp;
    }
    return true;
}

template <class GraphExec>
class DflyGraphCache {
  public:
    struct Entry {
        DflyGraphKey key{};
        GraphExec    exec    = nullptr;
        bool         has_key = false;
        bool         valid   = false;
        bool         seen    = false;
        bool         failed  = false;
    };

    struct Slot {
        std::array<Entry, kMaxDflyGraphN + 1> by_n{};
    };

    static bool valid_index(int seq, int n) noexcept {
        return seq >= 0 && n >= 1 && n <= kMaxDflyGraphN;
    }

    template <class DestroyFn>
    void reconcile(const DflyGraphKey &key, DestroyFn &&destroy) {
        if (!valid_index(key.seq, key.n) || static_cast<size_t>(key.seq) >= slots_.size()) return;
        Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        if (e.has_key && e.key != key) {
            if (e.exec != nullptr) {
                destroy(e.exec);
                e.exec = nullptr;
            }
            e.key    = key;
            e.valid  = false;
            e.seen   = false;
            e.failed = false;
        }
    }

    GraphExec lookup(const DflyGraphKey &key) const noexcept {
        if (!valid_index(key.seq, key.n) || static_cast<size_t>(key.seq) >= slots_.size()) return nullptr;
        const Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        return (e.valid && e.exec != nullptr && e.has_key && e.key == key) ? e.exec : nullptr;
    }

    bool seen(const DflyGraphKey &key) const noexcept {
        if (!valid_index(key.seq, key.n) || static_cast<size_t>(key.seq) >= slots_.size()) return false;
        const Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        return e.has_key && e.key == key && e.seen;
    }

    bool failed(const DflyGraphKey &key) const noexcept {
        if (!valid_index(key.seq, key.n) || static_cast<size_t>(key.seq) >= slots_.size()) return false;
        const Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        return e.has_key && e.key == key && e.failed;
    }

    void mark_seen(const DflyGraphKey &key) {
        if (!valid_index(key.seq, key.n)) return;
        if (static_cast<size_t>(key.seq) >= slots_.size()) slots_.resize(static_cast<size_t>(key.seq) + 1u);
        Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        if (e.has_key && e.key != key) {
            if (e.exec != nullptr) return;
            e.valid  = false;
            e.failed = false;
        }
        e.key     = key;
        e.has_key = true;
        e.seen    = true;
    }

    void mark_failed(const DflyGraphKey &key) {
        if (!valid_index(key.seq, key.n)) return;
        if (static_cast<size_t>(key.seq) >= slots_.size()) slots_.resize(static_cast<size_t>(key.seq) + 1u);
        Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        if (e.has_key && e.key != key && e.exec != nullptr) return;
        e.key     = key;
        e.has_key = true;
        e.failed  = true;
    }

    template <class DestroyFn>
    void store(const DflyGraphKey &key, GraphExec exec, DestroyFn &&destroy) {
        if (!valid_index(key.seq, key.n)) {
            if (exec != nullptr) destroy(exec);
            return;
        }
        if (static_cast<size_t>(key.seq) >= slots_.size()) slots_.resize(static_cast<size_t>(key.seq) + 1u);
        Entry &e = slots_[static_cast<size_t>(key.seq)].by_n[static_cast<size_t>(key.n)];
        if (e.exec != nullptr && e.exec != exec) destroy(e.exec);
        e.key     = key;
        e.has_key = true;
        e.exec    = exec;
        e.valid   = (exec != nullptr);
        e.seen    = true;
        e.failed  = false;
    }

    template <class DestroyFn>
    void clear(DestroyFn &&destroy) {
        for (Slot &slot : slots_) {
            for (Entry &e : slot.by_n) {
                if (e.exec != nullptr) {
                    destroy(e.exec);
                    e.exec = nullptr;
                }
                e.has_key = false;
                e.valid   = false;
                e.seen    = false;
                e.failed  = false;
            }
        }
        slots_.clear();
    }

    size_t active_count() const noexcept {
        size_t total = 0;
        for (const Slot &slot : slots_) {
            for (const Entry &e : slot.by_n) {
                if (e.valid && e.exec != nullptr) ++total;
            }
        }
        return total;
    }

    size_t slot_count() const noexcept { return slots_.size(); }

  private:
    std::vector<Slot> slots_;
};

// ---- #2296: Hy4 preserve private host KV rows on extra TP slots --------------------------------

template <class Host>
constexpr Host hy4_kv_host_store(Host host, int tpm, int seq) noexcept {
    if (seq == 0 && tpm > 0) host.rows = nullptr;
    return host;
}

template <class Host, class BatchSlot>
constexpr Host hy4_kv_host_store_for(Host host, int tpm, const BatchSlot &slot) noexcept {
    return hy4_kv_host_store(host, tpm, slot.seq);
}

// ---- #2303: Hy4 slot_load DFly2 shadow KV and cache rebind invariants --------------------------

constexpr bool hy4_slot_layer_has_indexer_caches(bool swa, bool ext) noexcept {
    return !swa && !ext;
}

constexpr void hy4_reset_dfly_slot_cursor(int64_t &snap_p0, int &snap_T, int &tp_snap_nr) noexcept {
    snap_p0    = -1;
    snap_T     = 0;
    tp_snap_nr = 0;
}

constexpr bool hy4_slot_load_needs_ext_rebind(bool df_on, bool tp_shadow,
                                              bool has_local_slot = false) noexcept {
    return df_on && (!tp_shadow || has_local_slot);
}

// ---- #2308 / #2325: DS4 compact expert host ring slot fence & retry throttle -------------------

struct LightBufRetryGate {
    static constexpr int      kActRing       = 16;
    static constexpr unsigned kRetryCooldown = 64u;
    size_t   failed_need = 0;
    unsigned retries     = 0;
    int      act_slot    = 0;
    std::array<bool, kActRing> act_armed{};

    // Returns true if allocation should be attempted now; false if throttled or insufficient headroom.
    bool allow_retry(size_t need, size_t total_need_with_margin, bool mem_info_ok,
                     size_t free_bytes) noexcept {
        if (failed_need == 0) return true;
        if (failed_need == need && ++retries < kRetryCooldown) return false;
        retries = 0;
        if (!mem_info_ok || free_bytes < total_need_with_margin) {
            failed_need = need;
            return false;
        }
        return true;
    }

    void record_failure(size_t need) noexcept {
        failed_need = need;
        retries     = 0;
    }

    void record_success() noexcept {
        failed_need = 0;
        retries     = 0;
        act_slot    = 0;
        act_armed.fill(false);
    }

    int next_ring_slot(bool &need_sync) noexcept {
        const int slot = act_slot;
        act_slot       = (slot + 1) % kActRing;
        need_sync      = act_armed[static_cast<size_t>(slot)];
        act_armed[static_cast<size_t>(slot)] = false;
        return slot;
    }

    void arm_slot(int slot) noexcept {
        if (slot >= 0 && slot < kActRing) act_armed[static_cast<size_t>(slot)] = true;
    }
};

// ---- #2279: Hy4 explicit --chunk OOM planner diagnostic ----------------------------------------

inline std::string format_hy4_chunk_vram_error(int requested_chunk, bool base_fits, long long max_ctx,
                                               int suggested_chunk = 512) {
    if (requested_chunk > 0 && base_fits) {
        const int smaller = suggested_chunk > 0 && suggested_chunk < requested_chunk
                                ? suggested_chunk
                                : (requested_chunk > 256 ? requested_chunk / 2 : 256);
        return "explicit --prefill-chunk " + std::to_string(requested_chunk) +
               " exceeds available VRAM headroom; omit --prefill-chunk for auto or try --prefill-chunk " +
               std::to_string(smaller);
    }
    std::string msg = "model does not fit in VRAM at --max-context " + std::to_string(max_ctx);
    if (requested_chunk > 0) {
        msg += " with --prefill-chunk " + std::to_string(requested_chunk) +
               " (try a smaller --prefill-chunk, a smaller --max-context, or more GPUs)";
    } else {
        msg += " (try a smaller --max-context, a smaller quant, or more GPUs)";
    }
    return msg;
}

inline std::string hy4_chunk_oom_error(int requested_chunk, bool base_fits, long long max_ctx,
                                       bool q8_auto) {
    if (requested_chunk > 0 && base_fits) {
        return "requested --chunk " + std::to_string(requested_chunk) +
               " does not fit in VRAM; omit --chunk for auto or pass a smaller value";
    }
    constexpr long long kLeastCtx = 4096;
    std::string msg =
        std::string("the model's dense parts and caches do not fit in the GPUs' VRAM even with every routed "
                    "expert on the CPU") +
        (q8_auto ? " and the latent cache in 8-bit rows" : "");
    if (max_ctx > kLeastCtx) {
        msg += requested_chunk > 0
                   ? " (a smaller --chunk or --max-context, a smaller size of the model, or more GPUs)"
                   : " (--max-context smaller, a smaller size of the model, or more GPUs)";
    } else {
        msg += requested_chunk > 0
                   ? " (a smaller --chunk, a smaller size of the model, a card with more VRAM, or more GPUs)"
                   : " (at the smallest context, 4096 tokens: a smaller size of the model, a card with more VRAM, "
                     "or more GPUs)";
    }
    return msg;
}

// ---- #2249: DS4 pure-host markov-head Q8_0 rule ------------------------------------------------

inline int ds4_markov_q8_env(const char *value) noexcept {
    if (value == nullptr) return 2;
    if (std::strcmp(value, "1") == 0) return 1;
    if (std::strcmp(value, "0") == 0) return 0;
    return -1;
}

inline bool ds4_markov_q8_default_on(int n_mtp, int d_rank, bool head_f16_bf16, uint64_t head_bytes,
                                     int vocab) noexcept {
    return n_mtp > 0 && d_rank > 0 && (d_rank % 32) == 0 && head_f16_bf16 && vocab > 0 &&
           head_bytes == static_cast<uint64_t>(vocab) * static_cast<uint64_t>(d_rank) * 2u;
}

// ---- #2157: DS4 engram.bin header & geometry validation ----------------------------------------

inline bool ds4_engram_header_ok(int64_t vocab, int64_t layers, int64_t ngram, int64_t heads, int64_t hd,
                                 int64_t pad, uint64_t file_bytes, uint64_t &cols) noexcept {
    cols = 0;
    if (file_bytes < 28u || vocab <= 0 || vocab > (1ll << 30) || layers < 0 || layers > (1ll << 20) ||
        ngram < 2 || ngram > 8 || heads <= 0 || heads > (1ll << 16) || hd <= 0 || hd > (1ll << 16) ||
        pad < 0 || pad >= vocab) {
        return false;
    }
    cols = static_cast<uint64_t>(ngram - 1) * static_cast<uint64_t>(heads);
    const uint64_t need = 28u + 4u * static_cast<uint64_t>(vocab) +
                          8u * static_cast<uint64_t>(layers) * static_cast<uint64_t>(ngram) +
                          16u * static_cast<uint64_t>(layers) * cols;
    return need == file_bytes;
}

inline bool ds4_engram_geometry_ok(int model_vocab, int model_n_layers, int eg_vocab, int eg_layers,
                                   const std::vector<int> &layer_ids) noexcept {
    if (eg_vocab != model_vocab || static_cast<int>(layer_ids.size()) != eg_layers) return false;
    for (size_t i = 0; i < layer_ids.size(); ++i) {
        const int id = layer_ids[i];
        if (id < 0 || id >= model_n_layers) return false;
        for (size_t j = 0; j < i; ++j) {
            if (layer_ids[j] == id) return false;
        }
    }
    return true;
}

// ---- #2050: DS4 rhelper POSIX shm teardown & error formatting ----------------------------------

inline std::string ds4_rh_register_error_msg(const char *gpu_err) {
    std::string msg = "a helper in another engine: registering its shared memory with the GPU";
    if (gpu_err != nullptr && *gpu_err != '\0') {
        msg += ": ";
        msg += gpu_err;
    }
    return msg;
}

template <class UnregisterFn>
inline void ds4_rh_unmap_shm(uint8_t *&base, size_t &bytes, bool &registered, const std::string &name,
                             bool unlink_shm, UnregisterFn &&unregister_fn) {
#if defined(_WIN32)
    (void) base;
    (void) bytes;
    (void) registered;
    (void) name;
    (void) unlink_shm;
    (void) unregister_fn;
#else
    if (base != nullptr) {
        if (registered) {
            unregister_fn(base);
            registered = false;
        }
        if (bytes > 0) (void) ::munmap(base, bytes);
        base = nullptr;
    }
    bytes = 0;
    if (unlink_shm && !name.empty()) (void) ::shm_unlink(name.c_str());
#endif
}

// ---- #2306: Hy4 HY4_IX_SPLIT=1 admission of 65,536 aligned pools -------------------------------

constexpr bool hy4_ix_split_fits(int64_t max_ctx, int pool) noexcept {
    return pool > 0 && max_ctx > 0 && max_ctx <= int64_t{65536} * pool;
}

inline bool hy4_ix_split_enabled(const char *env, bool backend_default, int64_t ctx, int pool) noexcept {
    if (ctx == int64_t{65536} * pool) return env != nullptr && std::strcmp(env, "1") == 0;
    return env != nullptr ? std::atoi(env) != 0 : backend_default;
}

// ---- #2302: Hy4 HY4_TP_PSTREAM_ASYNC canonical async stream state across views -----------------

template <typename StreamT, typename EventT>
struct TpPstreamAsyncState {
    StreamT s        = nullptr;
    EventT  ev_route = nullptr;
    EventT  ev_done  = nullptr;
    bool    pending  = false;
};

template <typename StreamT, typename EventT>
inline TpPstreamAsyncState<StreamT, EventT> &tp_pstream_async_state(
    TpPstreamAsyncState<StreamT, EventT> &own, TpPstreamAsyncState<StreamT, EventT> *ref) noexcept {
    return ref != nullptr ? *ref : own;
}

template <typename StreamT, typename EventT>
inline void bind_tp_pstream_view(const TpPstreamAsyncState<StreamT, EventT> &parent_own,
                                 TpPstreamAsyncState<StreamT, EventT> *parent_ref,
                                 TpPstreamAsyncState<StreamT, EventT> &view_own,
                                 TpPstreamAsyncState<StreamT, EventT> *&view_ref) noexcept {
    view_ref = parent_ref != nullptr
                   ? parent_ref
                   : const_cast<TpPstreamAsyncState<StreamT, EventT> *>(&parent_own);
    view_own = TpPstreamAsyncState<StreamT, EventT>{};
}

// ---- #2301: Hy4 HY4_EG_THREADS shared Engram crew sizing ---------------------------------------

struct Hy4EgThreads {
    int  effective  = 0;
    bool overridden = false;
};

inline Hy4EgThreads hy4_eg_threads(const char *raw, int hardware, int allowed, bool direct,
                                   bool embedding = false) noexcept {
    const int automatic = embedding ? std::min(24, std::max(8, hardware / 3))
                                    : std::max(4, std::min(direct ? 16 : 8, hardware > 0 ? hardware : 8));
    if (raw == nullptr || *raw == '\0') return {automatic, false};
    int n = 0;
    for (const char *p = raw; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return {automatic, false};
        n = std::min(64, n * 10 + (*p - '0'));
    }
    if (n == 0) return {automatic, false};
    return {std::min(n, std::max(1, allowed)), true};
}

// ---- #2297: Hy4 HY4_TP_PSTREAM_MAX_GB whole-layer pinned expert budget -------------------------

inline uint64_t hy4_pstream_parse_bytes(const char *s) noexcept {
    if (s == nullptr || *s < '0' || *s > '9') return 0;
    constexpr uint64_t kGb = 1000000000ull;
    uint64_t whole = 0, fraction = 0;
    while (*s >= '0' && *s <= '9') {
        const unsigned digit = static_cast<unsigned>(*s++ - '0');
        if (whole > (UINT64_MAX / kGb - digit) / 10u) return 0;
        whole = whole * 10u + digit;
    }
    if (*s == '.') {
        ++s;
        if (*s == '\0') return 0;
        for (uint64_t unit = kGb / 10u; *s != '\0'; unit /= 10u) {
            if (unit == 0 || *s < '0' || *s > '9') return 0;
            fraction += static_cast<uint64_t>(*s++ - '0') * unit;
        }
    }
    if (*s != '\0' || whole > (UINT64_MAX - fraction) / kGb) return 0;
    return whole * kGb + fraction;
}

template <class Layer>
inline uint64_t hy4_pstream_select_layers(std::vector<Layer *> &layers, uint64_t cap) {
    std::stable_sort(layers.begin(), layers.end(),
                     [](const Layer *a, const Layer *b) { return a->il < b->il; });
    uint64_t remaining = cap;
    size_t   kept      = 0;
    for (size_t first = 0, end = 0; first < layers.size(); first = end) {
        end = first + 1u;
        while (end < layers.size() && layers[end]->il == layers[first]->il) ++end;
        uint64_t left = remaining;
        size_t   i    = first;
        for (; i < end; ++i) {
            const auto &rank  = *layers[i];
            const size_t cnt  = static_cast<size_t>(
                std::count_if(rank.stream_e.begin(), rank.stream_e.end(), [](char c) { return c != 0; }));
            if (rank.blob == 0 || cnt > SIZE_MAX / rank.blob || cnt > left / rank.blob) break;
            left -= static_cast<uint64_t>(cnt) * static_cast<uint64_t>(rank.blob);
        }
        if (i != end) continue;
        remaining = left;
        for (i = first; i < end; ++i) layers[kept++] = layers[i];
    }
    layers.resize(kept);
    return cap - remaining;
}

// ---- #2289: Hy4 HY4_LANE_WAVE=1 wave-balanced CPU lane row blocks ------------------------------

inline bool hy4_lane_wave_on(const char *s) noexcept {
    return s != nullptr && std::strcmp(s, "1") == 0;
}

inline int hy4_lane_wave_chunk(int stock, int rows, int groups, int tokens, int workers, bool on) noexcept {
    if (!on || tokens != 1 || groups < 5 || groups > 16 || workers < 1 || stock != 128 ||
        rows <= 0 || (rows % 128) != 0) {
        return stock;
    }
    const long long team = 1LL + workers;
    const auto cost = [groups, rows, team](int chunk) -> long long {
        const long long jobs = 1LL * groups * (rows / chunk);
        return ((jobs + team - 1LL) / team) * chunk;
    };
    int best = stock;
    for (int chunk = 96; chunk >= 32; chunk -= 32) {
        if ((rows % chunk) == 0 && cost(chunk) < cost(best)) best = chunk;
    }
    return best;
}

// ---- #2283: NemoChonk MAYA_NC_BATCH_FIT_CONVS=1 per-conversation pooled slope ------------------

struct NcBatchRowsMs {
    static constexpr int kMaxRows    = 32;
    static constexpr int kMaxConvs   = 16;
    static constexpr int kProbeEvery = 32;

    double ms[kMaxRows + 1]                  = {};
    bool   known[kMaxRows + 1]               = {};
    double gms[kMaxConvs + 1][kMaxRows + 1]  = {};
    bool   gknown[kMaxConvs + 1][kMaxRows + 1] = {};
    int    cut_run                           = 0;

    void observe(int rows, double t) noexcept {
        if (rows < 1 || rows > kMaxRows || !(t > 0.0) || !std::isfinite(t)) return;
        ms[rows]    = known[rows] ? 0.8 * ms[rows] + 0.2 * t : t;
        known[rows] = true;
    }

    void observe(int convs, int rows, double t) noexcept {
        observe(rows, t);
        if (convs < 1 || convs > kMaxConvs || rows < convs || rows > kMaxRows || !(t > 0.0) ||
            !std::isfinite(t)) {
            return;
        }
        double &m          = gms[convs][rows];
        m                  = gknown[convs][rows] ? 0.8 * m + 0.2 * std::min(t, 1.5 * m) : t;
        gknown[convs][rows] = true;
    }

    bool probe_due() const noexcept { return cut_run >= kProbeEvery; }

    void fitted(int offered, int taken) noexcept {
        if (offered > 0) cut_run = taken > 0 ? 0 : cut_run + 1;
    }

    bool line(int rows, double &step_ms, double &row_ms) const noexcept {
        double n = 0.0, sx = 0.0, sy = 0.0;
        for (int r = 1; r <= kMaxRows; ++r) {
            if (known[r]) {
                n += 1.0;
                sx += r;
                sy += ms[r];
            }
        }
        if (n < 2.0) return false;
        const double mx = sx / n, my = sy / n;
        double sxx = 0.0, sxy = 0.0;
        for (int r = 1; r <= kMaxRows; ++r) {
            if (known[r]) {
                sxx += (static_cast<double>(r) - mx) * (static_cast<double>(r) - mx);
                sxy += (static_cast<double>(r) - mx) * (ms[r] - my);
            }
        }
        if (!(sxx > 0.0)) return false;
        const double b = sxy / sxx;
        step_ms        = my + b * (static_cast<double>(rows) - mx);
        row_ms         = b;
        return b > 0.0 && step_ms > 0.0;
    }

    bool line_convs(int convs, int rows, double &step_ms, double &row_ms) const noexcept {
        double sxx = 0.0, sxy = 0.0, own_x = 0.0, own_y = 0.0;
        bool   own = false;
        for (int g = 1; g <= kMaxConvs; ++g) {
            double n = 0.0, sx = 0.0, sy = 0.0;
            for (int r = g; r <= kMaxRows; ++r) {
                if (gknown[g][r]) {
                    n += 1.0;
                    sx += r;
                    sy += gms[g][r];
                }
            }
            if (n < 1.0) continue;
            const double mx = sx / n, my = sy / n;
            for (int r = g; r <= kMaxRows; ++r) {
                if (gknown[g][r]) {
                    sxx += (static_cast<double>(r) - mx) * (static_cast<double>(r) - mx);
                    sxy += (static_cast<double>(r) - mx) * (gms[g][r] - my);
                }
            }
            if (g == convs) {
                own   = true;
                own_x = mx;
                own_y = my;
            }
        }
        if (!(sxx > 0.0)) return false;
        const double b = sxy / sxx;
        if (!(b > 0.0) || !own) return false;
        step_ms = own_y + b * (static_cast<double>(rows) - own_x);
        row_ms  = b;
        return step_ms > 0.0;
    }
};

inline bool nc_batch_fit_convs_enabled(const char *env) noexcept {
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

// ---- #2298: DS4 Linux MAYA_DS4_SLOT_PREFAULT with MADV_POPULATE_WRITE --------------------------

inline bool ds4_slot_prefault_supported(int n) noexcept {
    return n == 1 || n == 2 || n == 4 || n == 8;
}

inline int ds4_slot_prefault_threads(const char *v) noexcept {
    if (v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    const int n = v[0] - '0';
    return ds4_slot_prefault_supported(n) ? n : 0;
}

inline int ds4_slot_prefault_prepare(std::vector<uint8_t> &out, size_t bytes, int lanes) noexcept {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    if (!ds4_slot_prefault_supported(lanes) || bytes < (size_t(32) << 20) || out.capacity() != 0) {
        return 0;
    }
    const long page = ::sysconf(_SC_PAGESIZE);
    if (page <= 0) return 0;
    const size_t ps = static_cast<size_t>(page);
    const size_t n  = static_cast<size_t>(lanes);
    try {
        out.reserve(bytes);
    } catch (...) {
        return 0;
    }
    if (out.data() == nullptr) return 0;
    const uintptr_t base = reinterpret_cast<uintptr_t>(out.data());
    const size_t    skip = (ps - base % ps) % ps;
    if (bytes > UINTPTR_MAX - base || skip >= bytes) return 0;
    const size_t pages = (bytes - skip) / ps;
    if (pages < n) return 0;
    const size_t chunk = pages / n;
    const size_t extra = pages % n;
    std::array<bool, 8> ok{};
    const auto touch = [&](size_t i) {
        const size_t start = chunk * i + (i < extra ? i : extra);
        const size_t count = chunk + (i < extra ? 1u : 0u);
        void *p            = reinterpret_cast<void *>(base + skip + start * ps);
        ok[i]              = ::madvise(p, count * ps, MADV_POPULATE_WRITE) == 0;
    };
    std::array<std::thread, 7> workers;
    try {
        for (size_t i = 1u; i < n; ++i) workers[i - 1u] = std::thread(touch, i);
        touch(0);
    } catch (...) {
    }
    for (auto &t : workers) {
        if (t.joinable()) t.join();
    }
    for (size_t i = 0; i < n; ++i) {
        if (!ok[i]) return 0;
    }
    return lanes;
#else
    (void) out;
    (void) bytes;
    (void) lanes;
    return 0;
#endif
}

}  // namespace maya::exec::v1245
