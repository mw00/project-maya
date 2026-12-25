// src/ds4/ds4_mtp_graph_policy.hpp - Per-sequence CUDA graph eligibility and cache policy for DS4_MTP_GRAPH.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::ds4 {

inline constexpr int kMaxMtpGraphLayers = 8;

struct MtpGraphLayerInfo {
    int dev = -1;
    int nm = 1;
    int eg = -1;
    int k_exp = 0;
    bool host_free = false;
    const void* win = nullptr;
};

struct MtpGraphGateInput {
    bool enabled = false;
    bool failed = false;
    int64_t p0 = 0;
    int win = 0;
    int T = 0;
    int n_mtp = 0;
    int d_dev = 0;
    int mtp_chain_prefix = 0;
    bool has_dump = false;
    bool prof_window = false;
    bool graphs_on = false;
    bool ablate_loaded = false;
    bool prior_zero = true;
    std::array<MtpGraphLayerInfo, kMaxMtpGraphLayers> layers{};
};

// Host-free MTP blocks run on d_dev's single stream without TP collectives, host Engram staging, or stream-sync dumps.
inline bool mtp_graph_eligible(const MtpGraphGateInput& in) {
    if (!in.enabled || in.failed) return false;
    if (in.n_mtp <= 0 || in.n_mtp > kMaxMtpGraphLayers || in.T < 1 || in.win < 1 || in.p0 < in.win) return false;
    if (in.mtp_chain_prefix != 0 || in.has_dump || in.prof_window || in.graphs_on || in.ablate_loaded || !in.prior_zero)
        return false;
    for (int i = 0; i < in.n_mtp; ++i) {
        const MtpGraphLayerInfo& ml = in.layers[(size_t) i];
        if (ml.dev != in.d_dev || ml.nm != 1 || ml.eg >= 0 || !ml.host_free || ml.win == nullptr) return false;
    }
    return true;
}

// Every device pointer and shape invariant baked into a captured MTP graph.
// Under --parallel N, seq_bind(s) swaps each MTP block's l.win to sqs[s].win[k], so graphs must be cached per slot
// and validated against the bound ring and hidden-state pointers before replay.
struct MtpGraphKey {
    int seq = 0;
    int T = 0;
    int n_mtp = 0;
    bool async_win = false;
    const void* h = nullptr;
    const void* h2 = nullptr;
    std::array<const void*, kMaxMtpGraphLayers> win{};

    bool operator==(const MtpGraphKey& o) const {
        if (seq != o.seq || T != o.T || n_mtp != o.n_mtp || async_win != o.async_win || h != o.h || h2 != o.h2)
            return false;
        if (n_mtp < 0 || n_mtp > kMaxMtpGraphLayers) return false;
        for (int i = 0; i < n_mtp; ++i)
            if (win[(size_t) i] != o.win[(size_t) i]) return false;
        return true;
    }
    bool operator!=(const MtpGraphKey& o) const { return !(*this == o); }
};

inline MtpGraphKey make_mtp_graph_key(int seq, int T, bool async_win, const void* h, const void* h2,
                                      const MtpGraphGateInput& in) {
    MtpGraphKey key{};
    key.seq = seq < 0 ? 0 : seq;
    key.T = T;
    key.n_mtp = (in.n_mtp >= 0 && in.n_mtp <= kMaxMtpGraphLayers) ? in.n_mtp : 0;
    key.async_win = async_win;
    key.h = h;
    key.h2 = h2;
    for (int i = 0; i < key.n_mtp; ++i) key.win[(size_t) i] = in.layers[(size_t) i].win;
    return key;
}

// During stream capture, layer() already ran once on the host and added T * k_exp; pure graph replays skip layer() on
// the host and must advance st.experts / st.draft_experts by the same amount.
inline int64_t mtp_graph_replay_experts(bool captured_now, int T, const MtpGraphGateInput& in) {
    if (captured_now || T <= 0 || in.n_mtp <= 0 || in.n_mtp > kMaxMtpGraphLayers) return 0;
    int64_t total = 0;
    for (int i = 0; i < in.n_mtp; ++i)
        if (in.layers[(size_t) i].k_exp > 0) total += (int64_t) T * (int64_t) in.layers[(size_t) i].k_exp;
    return total;
}

template <class GraphExec>
class MtpGraphCache {
  public:
    struct Slot {
        MtpGraphKey key{};
        GraphExec exec = nullptr;
        bool valid = false;
    };

    GraphExec lookup(const MtpGraphKey& key) const {
        if (key.seq < 0 || (size_t) key.seq >= slots_.size()) return nullptr;
        const Slot& s = slots_[(size_t) key.seq];
        return (s.valid && s.exec != nullptr && s.key == key) ? s.exec : nullptr;
    }

    template <class DestroyFn>
    void store(const MtpGraphKey& key, GraphExec exec, DestroyFn&& destroy) {
        if (key.seq < 0) {
            if (exec != nullptr) destroy(exec);
            return;
        }
        if ((size_t) key.seq >= slots_.size()) slots_.resize((size_t) key.seq + 1);
        Slot& s = slots_[(size_t) key.seq];
        if (s.exec != nullptr && s.exec != exec) destroy(s.exec);
        s.key = key;
        s.exec = exec;
        s.valid = (exec != nullptr);
    }

    template <class DestroyFn>
    void clear(DestroyFn&& destroy) {
        for (Slot& s : slots_) {
            if (s.exec != nullptr) {
                destroy(s.exec);
                s.exec = nullptr;
            }
            s.valid = false;
        }
        slots_.clear();
    }

    size_t active_count() const {
        size_t n = 0;
        for (const Slot& s : slots_)
            if (s.valid && s.exec != nullptr) ++n;
        return n;
    }

    size_t slot_capacity() const { return slots_.size(); }

  private:
    std::vector<Slot> slots_;
};

}  // namespace maya::ds4
