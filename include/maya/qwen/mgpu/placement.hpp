// include/strata/mgpu/placement.hpp - the shared multi-GPU layer, part (c): where each expert lives, and where each layer runs.
//
// Pure functions: (model expert byte table, ranked hotness, DeviceSet, budgets, workload) in, a placement and its predicted decode window
// out.  No GPU call and no GPU header, so every rule here is unit-tested on a CPU runner with synthetic topologies (tests/mgpu/placement_test.cpp).
//
// plan_experts replaces the fixed STRATA_PEER_HOT constant (generate.cpp: 0.45, measured on a fast-link pair, wrong on a Gen4 x2 peer) by the
// minimum of a cost model of one decode window:
//
//   per layer  t_l = max( t_primary, max over peers p ( t_peer(p) + t_xfer(p) + 2 x latency(p) ), t_host )
//   per window t_window = sum over layers of t_l
//
// t_primary reads the dense bytes plus the routed experts the primary holds; t_peer(p) reads what peer p holds; t_xfer(p) moves the window's
// activations to the peer and its result rows back over the MEASURED link (the exact `Rows` mode moves one row per routed entry, the
// `SumPartials` mode one row per token); t_host reads the experts that live in RAM or on disk.  A layer waits for its slowest resource
// because the next layer needs this layer's output.  The bytes an expert costs a window are blob x P(touched), with P = 1 - (1 - top_k x m)^T
// for a pair that takes a share m of its layer's routed picks and a window of T rows (a window reads the union of its rows' experts).
//
// Which experts a card holds follows `Capacity first`: every card is filled to its budget with the hottest pairs, in rank order (PlanOptions).
// What the cost model decides is the SPLIT of those pairs: the hot pairs are dealt to the cards by smooth weighted round robin with weights
// (1 - sum f, f_1, .., f_P) and the search picks f, so f = argmin t_window: near an even share where the link is fast, near 0 where it is not.
// The person's flag still wins: PlanOptions::fixed_shares.
//
// Numbers marked ESTIMATE in the defaults are bandwidth maths, not measurements; the DeviceSet carries the measured ones.
#pragma once

#include "maya/qwen/mgpu/device_set.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace maya::qwen::mgpu {

// ------------------------------------------------------------------------------------------------------------------ inputs

struct ExpertGeom {
    int n_layers = 0, n_experts = 0, top_k = 0;
    std::vector<uint64_t> layer_blob_bytes;   // one expert's bytes in each layer (size n_layers; a single entry applies to all)
    std::vector<uint64_t> expert_bytes;       // optional [layer * n_experts + e] bytes, overrides the layer figure where non-zero
    uint64_t blob(int layer, int expert) const;
    uint64_t total_bytes() const;
    bool valid(std::string& err) const;
};

struct RankedPair { int layer = 0, expert = 0; };
struct RankedPairs {
    std::vector<RankedPair> order;   // hottest first; pairs not listed are the coldest, in (layer, expert) order
    // optional, parallel to `order`: the probability that one routed pick of that layer is this expert (per layer, over all experts, sums to <= 1).
    // Empty: a per-layer Zipf over the listed order with exponent `zipf_s` (ESTIMATE: the STRP profile file carries a ranking and no counts).
    std::vector<double> mass;
    double zipf_s = 1.0;
};

enum class Exact { Rows, OrderedPartials, SumPartials };   // PLAN-MULTIGPU.md 3.3 (levels 0, 1, 2); `Rows` is the default
const char* exact_name(Exact e);

struct Workload {
    int window_rows = 8;                   // T: rows of one verify / decode window (slots x draft)
    uint64_t hidden = 2560;                // H: floats per activation row
    uint64_t dense_bytes = 0;              // bytes the primary reads every window beside the routed experts: dense weights, attention, KV, head
    double mem_eff = 0.7;                  // share of the measured device bandwidth the expert kernels reach (ESTIMATE)
    double host_gbps = 25.0;               // what the CPU pool / pinned RAM serves experts at (ESTIMATE; a probe can set it)
    double ssd_gbps = 3.0;                 // ESTIMATE
    Exact exact = Exact::Rows;
};

struct PlanOptions {
    bool capacity_first = true;            // fill every card with experts (the owner's decision: capacity first)
    std::vector<double> fixed_shares;      // the flag override: f per non-primary card in device order (STRATA_PEER_HOT for one peer); empty = search
    int max_gpus = 0;                      // 0 = all cards with a budget
};

struct PlanInput {
    ExpertGeom geom;
    RankedPairs hot;
    DeviceSet devices;
    std::vector<uint64_t> budget_bytes;    // per device index: what is left for experts after dense weights, KV, reserves (0 = the card holds none)
    uint64_t host_ram_budget = ~0ull;      // bytes of experts RAM may hold; the rest goes to the SSD tier
    Workload wl;
    PlanOptions opt;
    int primary = -1;                      // -1: devices.primary()
};

// ------------------------------------------------------------------------------------------------------------------ result

struct Tier {
    enum Kind { Primary, Peer, PinnedRam, Ssd } kind = Primary;
    int device = -1;                       // index in the DeviceSet; -1 for RAM and SSD
};

struct DeviceLoad {                        // predicted per-window figures of one card (ms summed over the layers)
    int device = -1;
    uint64_t bytes = 0;                    // expert bytes placed on it
    uint64_t pairs = 0;
    double mass = 0.0;                     // share of all routed picks it serves
    double read_ms = 0.0;                  // time reading experts (and, for the primary, the dense bytes)
    double xfer_ms = 0.0;                  // activations out and rows back over its link (peers)
    double wait_ms = 0.0;                  // time the layer spends waiting for it as the slowest resource
};

struct Placement {
    std::vector<uint8_t> tier_of;          // [layer * n_experts + e] -> index into `tiers`
    std::vector<Tier> tiers;
    std::vector<DeviceLoad> loads;         // one per GPU tier, in tier order
    std::vector<double> share;             // f per non-primary GPU in tier order; the share of the hot pairs it was dealt
    double est_window_ms = 0.0;
    double est_window_ms_primary_only = 0.0;   // the same model with every other card empty (what the extra cards must beat)
    double gpu_mass = 0.0;                 // routed picks served from GPU memory
    double host_ms = 0.0;
    uint64_t ram_bytes = 0, ssd_bytes = 0;
    std::string why;                       // one paragraph: what was chosen and what decided it
    std::vector<std::string> notes;        // problems and recommendations ("the extra card does not pay: ...")
    bool ok = false;
};

Placement plan_experts(const PlanInput& in);

// ------------------------------------------------------------------------------------------------------------------ layers

// The layer split's cost model of generate.cpp (`--layer-split auto`, 0.33 ms per layer at 84 SMs x 2.617 GHz, 190 ms per unit of routed mass
// no cache holds, per-stage link scale from 4x gap, coverage curve 1 - (1 - f)^3) as a pure function over contiguous layer ranges.
struct LayerCosts {
    ExpertGeom geom;                        // for the caches' contents: which pairs a stage's cache can hold
    RankedPairs hot;
    std::vector<uint64_t> weight_bytes;     // per layer: dense weights that move with the layer (a single entry applies to all)
    std::vector<uint64_t> budget_bytes;     // per device index: room before the stage's weights and KV (0 = the card is not used)
    double layer_ms_ref = 0.33, ref_speed = 84.0 * 2.617;   // fitted on the 5080 + 3090 rig: ms per layer at SMs x GHz = ref_speed
    double miss_ms = 190.0;                 // ms per unit of routed mass no cache holds (the CPU pool in decode, the PCIe stream in prompts)
    double cover_b = 3.0;                   // the coverage curve of the fit: mass of a held prefix of fraction f = 1 - (1 - f)^b
    double link_scale_min = 4.0;            // gap between the fastest and a stage's host link from which its miss term scales
    uint64_t handoff_bytes = 0;             // activation bytes crossing a stage border per window; priced only when price_handoff
    bool price_handoff = false;
};

struct LayerSplit {
    std::vector<int> first_layer;           // per stage: its first layer (stage 0 starts at 0)
    std::vector<int> device;                // per stage: index in the DeviceSet
    std::vector<double> stage_ms;           // per stage: layers x layer_ms + miss term
    std::vector<double> held_mass;          // per stage: share of the stage's routed mass its cache holds
    double est_window_ms = 0.0;
    std::string why;
    bool ok = false;
};

LayerSplit plan_layers(const LayerCosts& costs, const DeviceSet& devices, uint64_t kv_per_layer_bytes);

// helper shared by the tests and the tools: a synthetic ranked profile (every layer's experts in a fixed pseudo-random order, interleaved by rank)
RankedPairs synthetic_ranking(const ExpertGeom& g, uint32_t seed);

}  // namespace strata::mgpu
