#pragma once

#include <array>
#include <cstddef>
#include <vector>

namespace hy4 {

inline constexpr int kMaxDflyGraphLayers = 16;
inline constexpr int kMaxDflyGraphN = 16;

// Per-layer cache pointers baked into a captured DFly2/2.1 draft CUDA/HIP graph.
// Under --parallel N, seq_bind() swaps each slot's kv/tag/hrows (directly for df.tp_shadow or via
// ext_rebind() for trunk-borrowed layers), and attn_core() both reads (kv_pick / attention) and
// writes (kv_store) through these pointers during draft graph replay.
struct DflyGraphLayerPtrs {
    const void* kv = nullptr;
    const void* tag = nullptr;
    const void* hrows = nullptr;

    bool operator==(const DflyGraphLayerPtrs& o) const {
        return kv == o.kv && tag == o.tag && hrows == o.hrows;
    }
    bool operator!=(const DflyGraphLayerPtrs& o) const { return !(*this == o); }
};

// Every per-slot pointer and shape invariant baked into a captured DFly2/2.1 draft graph.
struct DflyGraphKey {
    int seq = 0;
    int n = 0;
    int n_layers = 0;
    const void* snap = nullptr;
    const void* snap_nk = nullptr;
    const void* hring = nullptr;
    const void* rp = nullptr;   // the block's M-RoPE positions (a conversation with pictures), else null
    std::array<DflyGraphLayerPtrs, kMaxDflyGraphLayers> layers{};

    bool operator==(const DflyGraphKey& o) const {
        if (seq != o.seq || n != o.n || n_layers != o.n_layers ||
            snap != o.snap || snap_nk != o.snap_nk || hring != o.hring || rp != o.rp)
            return false;
        if (n_layers < 0 || n_layers > kMaxDflyGraphLayers) return false;
        for (int i = 0; i < n_layers; ++i)
            if (layers[(size_t) i] != o.layers[(size_t) i]) return false;
        return true;
    }
    bool operator!=(const DflyGraphKey& o) const { return !(*this == o); }
};

template <class LayerGetter>
inline bool make_dfly_graph_key(int seq, int n, int n_layers,
                                const void* snap, const void* snap_nk, const void* hring,
                                LayerGetter&& get_layer, DflyGraphKey& out) {
    out = DflyGraphKey{};
    if (seq < 0 || n < 1 || n > kMaxDflyGraphN || n_layers < 0 || n_layers > kMaxDflyGraphLayers)
        return false;
    if (snap == nullptr || snap_nk == nullptr || hring == nullptr)
        return false;
    out.seq = seq;
    out.n = n;
    out.n_layers = n_layers;
    out.snap = snap;
    out.snap_nk = snap_nk;
    out.hring = hring;
    for (int i = 0; i < n_layers; ++i) {
        const DflyGraphLayerPtrs lp = get_layer(i);
        if (lp.kv == nullptr) return false;
        out.layers[(size_t) i] = lp;
    }
    return true;
}

// Per-(slot, n) cache for captured DFly2/2.1 draft graphs.
// Keyed by sequence slot and validated against every bound session pointer before replay so
// concurrent --parallel N conversations never replay another slot's graph or corrupt its KV cache.
template <class GraphExec>
class DflyGraphCache {
  public:
    struct Entry {
        DflyGraphKey key{};
        GraphExec exec = nullptr;
        bool has_key = false;
        bool valid = false;
        bool seen = false;
        bool failed = false;
    };

    struct Slot {
        std::array<Entry, kMaxDflyGraphN + 1> by_n{};
    };

    static bool valid_index(int seq, int n) {
        return seq >= 0 && n >= 1 && n <= kMaxDflyGraphN;
    }

    template <class DestroyFn>
    void reconcile(const DflyGraphKey& key, DestroyFn&& destroy) {
        if (!valid_index(key.seq, key.n) || (size_t) key.seq >= slots_.size()) return;
        Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        if (e.has_key && e.key != key) {
            if (e.exec != nullptr) {
                destroy(e.exec);
                e.exec = nullptr;
            }
            e.key = key;
            e.valid = false;
            e.seen = false;
            e.failed = false;
        }
    }

    GraphExec lookup(const DflyGraphKey& key) const {
        if (!valid_index(key.seq, key.n) || (size_t) key.seq >= slots_.size()) return nullptr;
        const Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        return (e.valid && e.exec != nullptr && e.has_key && e.key == key) ? e.exec : nullptr;
    }

    bool seen(const DflyGraphKey& key) const {
        if (!valid_index(key.seq, key.n) || (size_t) key.seq >= slots_.size()) return false;
        const Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        return e.has_key && e.key == key && e.seen;
    }

    bool failed(const DflyGraphKey& key) const {
        if (!valid_index(key.seq, key.n) || (size_t) key.seq >= slots_.size()) return false;
        const Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        return e.has_key && e.key == key && e.failed;
    }

    void mark_seen(const DflyGraphKey& key) {
        if (!valid_index(key.seq, key.n)) return;
        if ((size_t) key.seq >= slots_.size()) slots_.resize((size_t) key.seq + 1);
        Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        if (e.has_key && e.key != key) {
            if (e.exec != nullptr) return;   // caller must reconcile() before overwriting a live exec
            e.valid = false;
            e.failed = false;
        }
        e.key = key;
        e.has_key = true;
        e.seen = true;
    }

    void mark_failed(const DflyGraphKey& key) {
        if (!valid_index(key.seq, key.n)) return;
        if ((size_t) key.seq >= slots_.size()) slots_.resize((size_t) key.seq + 1);
        Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        if (e.has_key && e.key != key && e.exec != nullptr) return;
        e.key = key;
        e.has_key = true;
        e.failed = true;
    }

    template <class DestroyFn>
    void store(const DflyGraphKey& key, GraphExec exec, DestroyFn&& destroy) {
        if (!valid_index(key.seq, key.n)) {
            if (exec != nullptr) destroy(exec);
            return;
        }
        if ((size_t) key.seq >= slots_.size()) slots_.resize((size_t) key.seq + 1);
        Entry& e = slots_[(size_t) key.seq].by_n[(size_t) key.n];
        if (e.exec != nullptr && e.exec != exec) destroy(e.exec);
        e.key = key;
        e.has_key = true;
        e.exec = exec;
        e.valid = (exec != nullptr);
        e.seen = true;
        e.failed = false;
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Slot& slot : slots_) {
            for (Entry& e : slot.by_n) {
                if (e.exec != nullptr) {
                    destroy(e.exec);
                    e.exec = nullptr;
                }
                e.has_key = false;
                e.valid = false;
                e.seen = false;
                e.failed = false;
            }
        }
        slots_.clear();
    }

    size_t active_count() const {
        size_t total = 0;
        for (const Slot& slot : slots_)
            for (const Entry& e : slot.by_n)
                if (e.valid && e.exec != nullptr) ++total;
        return total;
    }

    size_t slot_count() const { return slots_.size(); }

  private:
    std::vector<Slot> slots_;
};

}   // namespace hy4
