// include/strata/core/peer_experts.hpp - multi-GPU: a second expert tier on another GPU.
//
// The primary GPU (device 0) keeps everything it had: the dense weights, the KV cache, the MTP layer, its own
// adaptive expert tier and the captured verify graph.  This class adds an expert tier on a SECOND card.  From
// the verify graph's point of view nothing changes: for each layer the pool thread decides which routed experts
// the primary computes (its VRAM tier, the PCIe share), and every remaining expert is a "CPU row" the graph reads
// from mapped host memory after the pool raises its flag.  The peer takes the rows whose experts it holds: the
// pool thread launches them on the peer right after publishing the primary's plan, the CPU computes the rest at
// the same time, and the peer's rows are written into the same mapped rows before the pool returns.
//
// The peer computes with the SAME kernels as the primary's hit path (q8_1 activations + native_expert_grouped),
// from the same activation values, so an expert gives bit-identical rows on either card.
//
// The tier follows the conversation like the primary's: `adapt` swaps the most-routed experts that neither card
// holds into the peer's least-used slots (per layer, so a slot keeps its layer's blob size).
#pragma once

#include "strata/core/expert_cache.hpp"
#include "strata/core/expert_source.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

/// multi-GPU: set once at startup when a peer device is configured (--peer-device N).  The mapped host buffers
/// the peer card writes into are then allocated with cudaHostAllocPortable; without a peer the flag stays off.
void set_peer_portable(bool on);
bool peer_portable();

/// the entries one layer of a window can route (a window's rows x top-10): every array of the autonomous plan holds all of them
inline constexpr int kPeerPlanCap = strata::kernels::kWindowMaxT * 10;
struct PeerPlanDevice {
    unsigned long long ptr[kPeerPlanCap];
    int32_t start[kPeerPlanCap + 1];
    int32_t count[4];
    int32_t dst[kPeerPlanCap];
    int32_t tok[kPeerPlanCap];
    int32_t out_row[kPeerPlanCap];
};

class PeerExperts {
public:
    PeerExperts() = default;
    ~PeerExperts();
    PeerExperts(const PeerExperts&) = delete;
    PeerExperts& operator=(const PeerExperts&) = delete;

    /// Opens the tier on `device`: fills it with the first pairs of `ranked` that `primary` does not hold, as many
    /// as fit in the card's free memory minus `reserve_mib` (`max_slots` > 0 caps the count).
    bool open(int device, const std::vector<std::pair<int32_t, int32_t>>& ranked, const ExpertCache& primary,
              ExpertSource& src, int64_t n_layers, int64_t n_expert, int reserve_mib, int64_t max_slots,
              std::string& err);
    void close();
    bool valid() const { return device_ >= 0; }
    int device() const { return device_; }

    /// Whether the peer holds (layer, expert) right now.
    bool has(int64_t layer, int64_t expert) const { return res_[(size_t) (layer * n_expert_ + expert)] >= 0; }

    /// The device address of (layer, expert)'s blob on the peer, or null when it is not resident.
    const uint8_t* slot_ptr(int64_t layer, int64_t expert) {
        const int32_t sl = res_[(size_t) (layer * n_expert_ + expert)];
        return sl >= 0 ? cache_.device_slot(sl) : nullptr;
    }
    /// Whether the primary (device 0) and the peer can read each other's memory directly (NVLink / PCIe P2P).
    bool p2p() const { return p2p_; }

    /// Starts the peer's share of one layer: the entries i with kind[i] == 2 (x: n_tok rows of n_embd floats).
    /// multi-GPU: with `out` (pinned, portable host rows) the peer writes its rows straight into
    /// out[entry] with a scatter kernel (no D2H copy + host memcpy in finish); STRATA_PEER_DIRECT=0: the old way.
    bool launch(int64_t layer, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, const int32_t* kind,
                std::string& err, float* out = nullptr, uint32_t want_flag = 0);
    /// Waits for the launched share and writes its rows into `out` (row i = entry i, n_embd floats).
    bool finish(float* out, std::string& err);

    /// Adaptive tier: swap up to `max_swaps` experts routed at least twice that neither the primary (`res0`, slot
    /// or -1) nor the peer holds into the peer's least-used slots.  Copies run on the peer's refill stream; a
    /// swapped-in expert becomes resident at `apply_pending`.  Call only between verify windows.
    bool adapt(const float* usage, const int32_t* res0, int max_swaps, std::string& err);
    void apply_pending(bool wait);
    /// STRATA_ADAPT_OVERLAP=1 with a peer: adapt() then issues its copies in layer order and raises `*landed` to each
    /// layer as that layer's copies land (host functions on the refill stream), marking `(*has)[layer]` and `*last`
    /// first; the verify window holds such a layer's plan back until then (AdaptGate).  Call once after open().
    /// `copy_signal`: the landing is told by a stream-ordered D2H copy of the layer number into a pinned int instead
    /// (no callback thread to schedule beside the pool's spinning workers); that int is returned, null when host
    /// functions are used.
    volatile int32_t* set_overlap_gate(std::atomic<int32_t>* landed, std::vector<uint8_t>* has, int32_t* last,
                                       bool copy_signal);
    /// The pending swaps enter the residency table now, their copies still landing (the gate protects every read);
    /// apply_pending(true) after the window still waits for them and clears the list.
    void flip_pending();
    bool has_pending() const { return !pending_.empty(); }

    int64_t resident() const { return resident_; }
    /// the last launch writes its rows into the host rows itself (the caller must not touch them)
    bool launched_direct() const { return launched_direct_; }
    /// whether a launch given host rows writes them itself (STRATA_PEER_DIRECT, default on): then the caller need not
    /// zero a peer row at all, whether the launch has happened yet or not
    static bool direct_mode();
    void set_target_flag(volatile uint32_t* h_flag);
    bool signaled_target_flag() const { return signaled_target_flag_; }
    bool bind_verifier_buffers(int par, volatile uint32_t* h_seq, volatile uint32_t* h_flag,
                               const float* h_x, const int32_t* h_ids, float* h_ymiss);
    bool launch_window(int par, int64_t lb, int64_t le, int T, int k, uint32_t want_flag_start, int G = 1);    bool autonomous() const { return autonomous_; }
    void set_autonomous(bool on) { autonomous_ = on; }
    double gib() const { return cache_.gib(); }
    int64_t entries() const { return entries_; }      ///< routed entries the peer computed
    int64_t experts() const { return experts_; }      ///< distinct (layer, expert) the peer computed
    int64_t swaps() const { return swaps_; }
    double ms_wait = 0;                               ///< host time spent in finish() waiting for the peer
    double ms_launch = 0;                             ///< host time spent in launch() (grouping, copies, kernel launches)
    int64_t launches = 0;                             ///< layer launches that gave the peer at least one row
    int64_t rows_sent = 0;                            ///< STRATA_UNIEP_MULTICAST: activation rows sent to the peer ...
    int64_t rows_window = 0;                          ///< ... out of the window rows of those launches

private:
    int device_ = -1;
    bool p2p_ = false;
    int64_t n_layers_ = 0, n_expert_ = 0;
    ExpertCache cache_;
    ExpertSource* src_ = nullptr;
    std::vector<int32_t> res_;                        ///< [n_layers * n_expert] -> peer slot or -1
    std::vector<std::pair<int32_t, int32_t>> pending_;   ///< (residency index, slot) once the copies land
    struct Tick { std::atomic<int32_t>* counter; int32_t layer; };
    std::atomic<int32_t>* gate_landed_ = nullptr;        ///< set_overlap_gate: the counter, per-layer marks and the last layer
    std::vector<uint8_t>* gate_has_ = nullptr;
    int32_t* gate_last_ = nullptr;
    std::vector<Tick> ticks_;                            ///< one per layer (stable storage for the host functions)
    int32_t* d_gate_vals_ = nullptr;                     ///< device [n_layers]: the layer numbers, the source of the signal copies
    volatile int32_t* h_gate_ = nullptr;                 ///< pinned int those copies write (null: host functions)
    int64_t resident_ = 0, entries_ = 0, experts_ = 0, swaps_ = 0;
    cudaStream_t stream_ = nullptr, refill_ = nullptr;
    cudaEvent_t refill_ev_ = nullptr;
    float* h_x_ = nullptr;   float* d_x_ = nullptr;   // n_tok x n_embd
    float* h_out_ = nullptr; float* d_out_ = nullptr; // compact rows
    void* h_meta_ = nullptr; void* d_meta_ = nullptr; // groups: ptr | start | dst | tok | count
    uint8_t* d_q8_ = nullptr;
    void* d_scratch_ = nullptr;
    const float* d_sx_ = nullptr;                     // APR: device sign vectors (x: H, h: FF); nullptr = identity
    const float* d_sh_ = nullptr;
    std::vector<int32_t> row_of_;                     ///< compact row -> original entry
    std::vector<int32_t> uniep_sent_, uniep_compact_; ///< STRATA_UNIEP_MULTICAST: the rows sent, and each row's compact index
    int64_t launched_rows_ = 0;
    bool launched_direct_ = false;
    volatile uint32_t* h_done_seq_ = nullptr;
    uint32_t* d_done_seq_ = nullptr;
    int* d_blocks_finished_ = nullptr;
    volatile uint32_t* h_target_flag_ = nullptr;
    uint32_t* d_target_flag_ = nullptr;
    bool signaled_target_flag_ = false;
    uint32_t seq_ = 0;
    bool autonomous_ = false;
    uint32_t* d_seq_[2] = {nullptr, nullptr};
    uint32_t* d_target_flag_p_[2] = {nullptr, nullptr};
    const float* d_m_x_[2] = {nullptr, nullptr};
    const int32_t* d_m_ids_[2] = {nullptr, nullptr};
    float* d_m_ymiss_[2] = {nullptr, nullptr};
    int32_t* d_res_peer_ = nullptr;
    unsigned long long* d_slot_off_peer_ = nullptr;
    PeerPlanDevice* d_plans_ = nullptr;
    int* d_blocks_finished_arr_ = nullptr;
    int32_t* h_res_pin_ = nullptr;        ///< pinned copy of res_ the device table is uploaded from (a copy from pageable memory is not ordered)
    cudaEvent_t res_ev_ = nullptr;        ///< recorded on refill_ after that upload; stream_ waits on it before a window's plan kernels
    bool res_ev_pending_ = false;
    void upload_device_table();           ///< res_ -> d_res_peer_ on refill_, then res_ev_
};

}  // namespace strata::core
