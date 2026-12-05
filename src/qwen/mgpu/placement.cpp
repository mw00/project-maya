// src/mgpu/placement.cpp - plan_experts and plan_layers.  Pure arithmetic over a DeviceSet; no GPU call.  Model and defaults: placement.hpp.
#include "maya/qwen/mgpu/placement.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace maya::qwen::mgpu {

const char* exact_name(Exact e) {
    switch (e) {
        case Exact::Rows: return "rows";
        case Exact::OrderedPartials: return "ordered_partials";
        default: return "sum_partials";
    }
}

// ---------------------------------------------------------------------------------------------------------------- geometry

uint64_t ExpertGeom::blob(int layer, int expert) const {
    if (!expert_bytes.empty()) {
        const size_t k = (size_t) layer * (size_t) n_experts + (size_t) expert;
        if (k < expert_bytes.size() && expert_bytes[k] != 0) return expert_bytes[k];
    }
    if (layer_blob_bytes.empty()) return 0;
    return layer_blob_bytes[std::min<size_t>((size_t) layer, layer_blob_bytes.size() - 1)];
}

uint64_t ExpertGeom::total_bytes() const {
    uint64_t t = 0;
    for (int l = 0; l < n_layers; ++l)
        for (int e = 0; e < n_experts; ++e) t += blob(l, e);
    return t;
}

bool ExpertGeom::valid(std::string& err) const {
    if (n_layers <= 0 || n_experts <= 0 || top_k <= 0) { err = "geometry needs n_layers, n_experts and top_k above zero"; return false; }
    if (top_k > n_experts) { err = "top_k is larger than n_experts"; return false; }
    if (layer_blob_bytes.empty() && expert_bytes.empty()) { err = "geometry has no expert byte table"; return false; }
    if (layer_blob_bytes.size() > 1 && layer_blob_bytes.size() != (size_t) n_layers) { err = "layer_blob_bytes must have one entry per layer"; return false; }
    if (!expert_bytes.empty() && expert_bytes.size() != (size_t) n_layers * (size_t) n_experts) { err = "expert_bytes must have n_layers x n_experts entries"; return false; }
    if (n_layers > 4096 || n_experts > 65536 || (uint64_t) n_layers * (uint64_t) n_experts > 4u * 1024u * 1024u) { err = "geometry is larger than the planner supports"; return false; }
    return true;
}

RankedPairs synthetic_ranking(const ExpertGeom& g, uint32_t seed) {
    RankedPairs r;
    std::vector<std::vector<int>> perm((size_t) g.n_layers, std::vector<int>((size_t) g.n_experts));
    uint64_t s = 0x9E3779B97F4A7C15ull ^ seed;
    auto next = [&]() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
    for (int l = 0; l < g.n_layers; ++l) {
        std::iota(perm[(size_t) l].begin(), perm[(size_t) l].end(), 0);
        for (int i = g.n_experts - 1; i > 0; --i) std::swap(perm[(size_t) l][(size_t) i], perm[(size_t) l][(size_t) (next() % (uint64_t) (i + 1))]);
    }
    for (int rank = 0; rank < g.n_experts; ++rank)
        for (int l = 0; l < g.n_layers; ++l) r.order.push_back({l, perm[(size_t) l][(size_t) rank]});
    return r;
}

// ---------------------------------------------------------------------------------------------------------------- preparation

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

struct Prep {
    int L = 0, E = 0, K = 0;
    size_t N = 0;
    std::vector<int32_t> order;        // pair ids (layer * E + e), hottest first, a permutation of all pairs
    std::vector<double> mass;          // per pair id: probability that one routed pick of its layer is this expert
    std::vector<uint64_t> blob;        // per pair id
    std::vector<double> touched;       // per pair id: P(the window touches it)
    std::vector<double> entries;       // per pair id: expected routed entries (rows) per window
    uint64_t min_blob = 0;
    int dropped = 0;                   // ranked pairs ignored (out of range or repeated)
};

Prep prepare(const ExpertGeom& g, const RankedPairs& hot, int window_rows) {
    Prep p;
    p.L = g.n_layers;
    p.E = g.n_experts;
    p.K = g.top_k;
    p.N = (size_t) p.L * (size_t) p.E;
    std::vector<uint8_t> seen(p.N, 0);
    std::vector<double> given(p.N, -1.0);
    const bool explicit_mass = hot.mass.size() == hot.order.size() && !hot.order.empty();
    std::vector<double> rank_in_layer((size_t) p.L, 0.0);
    std::vector<double> zipf(p.N, 0.0);
    p.order.reserve(p.N);
    for (size_t i = 0; i < hot.order.size(); ++i) {
        const RankedPair& rp = hot.order[i];
        if (rp.layer < 0 || rp.layer >= p.L || rp.expert < 0 || rp.expert >= p.E) { ++p.dropped; continue; }
        const size_t id = (size_t) rp.layer * (size_t) p.E + (size_t) rp.expert;
        if (seen[id]) { ++p.dropped; continue; }
        seen[id] = 1;
        p.order.push_back((int32_t) id);
        if (explicit_mass) given[id] = std::max(0.0, hot.mass[i]);
        else zipf[id] = std::pow(rank_in_layer[(size_t) rp.layer] += 1.0, -std::max(0.0, hot.zipf_s));
    }
    for (size_t id = 0; id < p.N; ++id) {
        if (seen[id]) continue;
        p.order.push_back((int32_t) id);
        const int l = (int) (id / (size_t) p.E);
        if (!explicit_mass) zipf[id] = std::pow(rank_in_layer[(size_t) l] += 1.0, -std::max(0.0, hot.zipf_s));
    }
    p.mass.assign(p.N, 0.0);
    for (int l = 0; l < p.L; ++l) {
        const size_t b = (size_t) l * (size_t) p.E;
        if (explicit_mass) {
            double listed = 0.0;
            int unlisted = 0;
            for (int e = 0; e < p.E; ++e) {
                if (given[b + (size_t) e] >= 0.0) listed += given[b + (size_t) e];
                else ++unlisted;
            }
            const double rest = unlisted > 0 ? std::max(0.0, 1.0 - listed) / unlisted : 0.0;
            for (int e = 0; e < p.E; ++e) p.mass[b + (size_t) e] = given[b + (size_t) e] >= 0.0 ? given[b + (size_t) e] : rest;
        } else {
            double z = 0.0;
            for (int e = 0; e < p.E; ++e) z += zipf[b + (size_t) e];
            for (int e = 0; e < p.E; ++e) p.mass[b + (size_t) e] = z > 0.0 ? zipf[b + (size_t) e] / z : 1.0 / p.E;
        }
    }
    p.blob.assign(p.N, 0);
    p.touched.assign(p.N, 0.0);
    p.entries.assign(p.N, 0.0);
    p.min_blob = ~0ull;
    const double T = std::max(1, window_rows);
    for (int l = 0; l < p.L; ++l)
        for (int e = 0; e < p.E; ++e) {
            const size_t id = (size_t) l * (size_t) p.E + (size_t) e;
            p.blob[id] = g.blob(l, e);
            if (p.blob[id] > 0) p.min_blob = std::min(p.min_blob, p.blob[id]);
            const double q = std::min(1.0, (double) p.K * p.mass[id]);
            p.touched[id] = 1.0 - std::pow(1.0 - q, T);
            p.entries[id] = T * (double) p.K * p.mass[id];
        }
    if (p.min_blob == ~0ull) p.min_blob = 1;
    return p;
}

constexpr int kRam = 100, kSsd = 101;

struct Assign {
    std::vector<int16_t> where;        // per pair id: GPU slot g (0 = primary), kRam or kSsd
    std::vector<uint64_t> used;        // per GPU slot
    std::vector<uint64_t> pairs;
    uint64_t ram = 0, ssd = 0;
};

struct Ctx {
    const Prep* p = nullptr;
    const PlanInput* in = nullptr;
    std::vector<int> gpus;             // device indices; gpus[0] = primary
    std::vector<uint64_t> budget;      // per GPU slot
    double bw(size_t g) const {        // GB/s the expert kernels read at on slot g
        const double m = in->devices.dev((size_t) gpus[g]).mem_bw_gbps;
        return (m > 0.0 ? m : 300.0) * std::max(0.05, in->wl.mem_eff);
    }
};

// smooth weighted round robin over the cards that still have room, by the hot pairs' rank
void assign_pairs(const Ctx& c, const std::vector<double>& w, Assign& a) {
    const Prep& p = *c.p;
    const size_t G = c.gpus.size();
    a.where.assign(p.N, (int16_t) kRam);
    a.used.assign(G, 0);
    a.pairs.assign(G, 0);
    std::vector<double> cur(G, 0.0);
    uint64_t ram_left = c.in->host_ram_budget;
    a.ram = a.ssd = 0;
    bool any_room = true;
    for (size_t r = 0; r < p.N; ++r) {
        const int32_t id = p.order[r];
        const uint64_t b = p.blob[(size_t) id];
        int pick = -1;
        if (any_room) {
            double wsum = 0.0;
            bool eligible_any = false;
            bool room_any = false;
            for (size_t g = 0; g < G; ++g) {
                if (c.budget[g] < a.used[g] + p.min_blob) continue;
                room_any = true;
                if (a.used[g] + b > c.budget[g]) continue;
                eligible_any = true;
                if (w[g] > 0.0) { cur[g] += w[g]; wsum += w[g]; }
            }
            if (!room_any) any_room = false;
            if (eligible_any) {
                double best = -kInf;
                for (size_t g = 0; g < G; ++g) {
                    if (a.used[g] + b > c.budget[g] || c.budget[g] < a.used[g] + p.min_blob || w[g] <= 0.0) continue;
                    if (cur[g] > best) { best = cur[g]; pick = (int) g; }
                }
                if (pick >= 0) cur[(size_t) pick] -= wsum;
                else {   // every card with a weight is full: the first card (primary, then peers) with room takes it
                    for (size_t g = 0; g < G; ++g)
                        if (a.used[g] + b <= c.budget[g]) { pick = (int) g; break; }
                }
            }
        }
        if (pick >= 0) {
            a.where[(size_t) id] = (int16_t) pick;
            a.used[(size_t) pick] += b;
            ++a.pairs[(size_t) pick];
        } else if (b <= ram_left) {
            ram_left -= b;
            a.ram += b;
        } else {
            a.where[(size_t) id] = (int16_t) kSsd;
            a.ssd += b;
        }
    }
}

struct Eval {
    double ms = 0.0;
    double gpu_ms = 0.0;               // the same sum without the host tiers: the GPUs' own critical path
    double host_ms = 0.0;
    // what the search minimizes: the window time, plus 1 percent of the GPUs' critical path as a tie-break.  When the host tiers dominate (the model
    // does not fit the cards) the window time is flat in the split; this keeps the GPU work balanced for the day the host is faster than the estimate.
    double score() const { return ms + 0.01 * gpu_ms; }
    double gpu_mass = 0.0;
    std::vector<DeviceLoad> loads;     // per GPU slot
};

double ms_of(double bytes, double gbps) { return gbps > 0.0 ? bytes / (gbps * 1e6) : 0.0; }

// the link figures primary -> peer and back, with a sane fallback when the probe left a hole
struct PeerLink { double in_gbps, out_gbps, lat_us; };
PeerLink peer_link(const DeviceSet& d, size_t primary, size_t peer) {
    PeerLink l{};
    const Link& fwd = d.link(primary, peer);
    const Link& back = d.link(peer, primary);
    l.in_gbps = fwd.gbps() > 0.0 ? fwd.gbps() : std::min(d.dev(primary).d2h_gbps, d.dev(peer).h2d_gbps);
    l.out_gbps = back.gbps() > 0.0 ? back.gbps() : std::min(d.dev(peer).d2h_gbps, d.dev(primary).h2d_gbps);
    if (l.in_gbps <= 0.0) l.in_gbps = 3.0;
    if (l.out_gbps <= 0.0) l.out_gbps = 3.0;
    l.lat_us = fwd.latency_us() + back.latency_us();
    if (l.lat_us <= 0.0) l.lat_us = d.dev(primary).d2h_us + d.dev(peer).h2d_us + d.dev(peer).d2h_us + d.dev(primary).h2d_us;
    return l;
}

Eval evaluate(const Ctx& c, const Assign& a) {
    const Prep& p = *c.p;
    const Workload& wl = c.in->wl;
    const size_t G = c.gpus.size();
    const size_t L = (size_t) p.L;
    std::vector<double> bytes(G * L, 0.0), rows(G * L, 0.0), ram(L, 0.0), ssd(L, 0.0);
    std::vector<double> mass(G, 0.0);
    for (size_t id = 0; id < p.N; ++id) {
        const size_t l = id / (size_t) p.E;
        const int w = a.where[id];
        const double by = (double) p.blob[id] * p.touched[id];
        if (w == kRam) ram[l] += by;
        else if (w == kSsd) ssd[l] += by;
        else {
            bytes[(size_t) w * L + l] += by;
            rows[(size_t) w * L + l] += p.entries[id];
            mass[(size_t) w] += p.mass[id];
        }
    }
    Eval e;
    e.loads.resize(G);
    std::vector<PeerLink> link(G);
    for (size_t g = 1; g < G; ++g) link[g] = peer_link(c.in->devices, (size_t) c.gpus[0], (size_t) c.gpus[g]);
    const double act_bytes = (double) wl.window_rows * (double) wl.hidden * 4.0;
    const double dense_l = (double) wl.dense_bytes / (double) L;
    for (size_t g = 0; g < G; ++g) {
        e.loads[g].device = c.gpus[g];
        e.loads[g].bytes = a.used[g];
        e.loads[g].pairs = a.pairs[g];
        e.loads[g].mass = mass[g] / (double) L;
        e.gpu_mass += mass[g] / (double) L;
    }
    for (size_t l = 0; l < L; ++l) {
        const double t_primary = ms_of(dense_l + bytes[l], c.bw(0));
        double tl = t_primary;
        int arg = 0;                                   // 0 primary, 1.. peers, -1 host
        double branch_read[8] = {0}, branch_xfer[8] = {0};
        for (size_t g = 1; g < G; ++g) {
            const double ent = rows[g * L + l];
            if (ent <= 0.0 && bytes[g * L + l] <= 0.0) continue;
            const double active = std::min(1.0, ent);   // the chance the peer has at least one row in this layer
            const double out = wl.exact == Exact::SumPartials ? act_bytes : ent * (double) wl.hidden * 4.0;
            const double rd = ms_of(bytes[g * L + l], c.bw(g));
            const double xf = ms_of(act_bytes, link[g].in_gbps) + ms_of(out, link[g].out_gbps);
            const double br = active * (rd + xf + link[g].lat_us / 1000.0);
            if (g < 8) { branch_read[g] = active * rd; branch_xfer[g] = active * (xf + link[g].lat_us / 1000.0); }
            if (br > tl) { tl = br; arg = (int) g; }
        }
        const double t_host = ms_of(ram[l], wl.host_gbps) + ms_of(ssd[l], wl.ssd_gbps);
        e.gpu_ms += tl;
        if (t_host > tl) { tl = t_host; arg = -1; }
        e.host_ms += t_host;
        e.ms += tl;
        e.loads[0].read_ms += t_primary;
        for (size_t g = 1; g < G && g < 8; ++g) { e.loads[g].read_ms += branch_read[g]; e.loads[g].xfer_ms += branch_xfer[g]; }
        if (arg >= 0) e.loads[(size_t) arg].wait_ms += tl;
    }
    return e;
}

struct Result {
    Assign a;
    Eval ev;
    std::vector<double> f;             // per non-primary slot
};

std::vector<double> weights_of(const std::vector<double>& f) {
    std::vector<double> w(f.size() + 1);
    double s = 0.0;
    for (size_t i = 0; i < f.size(); ++i) { w[i + 1] = f[i]; s += f[i]; }
    w[0] = std::max(0.0, 1.0 - s);
    return w;
}

Result run(const Ctx& c, const std::vector<double>& f) {
    Result r;
    r.f = f;
    assign_pairs(c, weights_of(f), r.a);
    r.ev = evaluate(c, r.a);
    return r;
}

// f = argmin t_window.  Strictly-better moves only, starting from the cheapest start, so ties keep the smaller cross-card share.
Result search(const Ctx& c, const std::vector<double>* fixed) {
    const size_t P = c.gpus.size() - 1;
    if (P == 0) return run(c, {});
    if (fixed != nullptr) {
        std::vector<double> f(P, 0.0);
        double s = 0.0;
        for (size_t i = 0; i < P && i < fixed->size(); ++i) { f[i] = std::clamp((*fixed)[i], 0.0, 1.0); s += f[i]; }
        if (s > 1.0) for (double& x : f) x /= s;
        return run(c, f);
    }
    const double eps = 1e-9;
    Result best = run(c, std::vector<double>(P, 0.0));
    auto consider = [&](const std::vector<double>& f) {
        Result r = run(c, f);
        if (r.ev.score() < best.ev.score() * (1.0 - eps)) { best = std::move(r); return true; }
        return false;
    };
    if (P == 1) {
        for (int i = 1; i <= 20; ++i) consider({i * 0.05});
    } else {
        consider(std::vector<double>(P, 1.0 / (double) (P + 1)));
        double bsum = 0.0;
        for (size_t g = 0; g <= P; ++g) bsum += c.bw(g);
        std::vector<double> fb(P);
        for (size_t g = 1; g <= P; ++g) fb[g - 1] = c.bw(g) / bsum;
        consider(fb);
    }
    for (double step : {0.2, 0.1, 0.05, 0.02, 0.01}) {
        for (int round = 0; round < 64; ++round) {
            bool moved = false;
            for (size_t i = 0; i < P; ++i) {
                for (double d : {step, -step}) {
                    std::vector<double> f = best.f;
                    f[i] = std::clamp(f[i] + d, 0.0, 1.0);
                    double s = 0.0;
                    for (double x : f) s += x;
                    if (s > 1.0 + 1e-12 || f[i] == best.f[i]) continue;
                    if (consider(f)) moved = true;
                }
            }
            if (!moved) break;
        }
    }
    return best;
}

std::string fmt(const char* f, double a, double b = 0, double c = 0, double d = 0) {
    char buf[320];
    std::snprintf(buf, sizeof(buf), f, a, b, c, d);
    return buf;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------- plan_experts

Placement plan_experts(const PlanInput& in) {
    Placement out;
    std::string err;
    if (!in.geom.valid(err)) { out.why = err; return out; }
    if (in.devices.size() == 0) { out.why = "the device set is empty"; return out; }
    if (in.budget_bytes.size() != in.devices.size()) { out.why = "budget_bytes needs one entry per device"; return out; }
    const int primary = in.primary >= 0 ? in.primary : in.devices.primary();
    if (primary < 0 || (size_t) primary >= in.devices.size()) { out.why = "no primary device"; return out; }

    const Prep prep = prepare(in.geom, in.hot, in.wl.window_rows);
    Ctx base;
    base.p = &prep;
    base.in = &in;
    auto make_ctx = [&](const std::vector<int>& peers) {
        Ctx c = base;
        c.gpus = {primary};
        c.budget = {in.budget_bytes[(size_t) primary]};
        for (int d : peers) { c.gpus.push_back(d); c.budget.push_back(in.budget_bytes[(size_t) d]); }
        return c;
    };
    std::vector<int> all_peers;
    for (size_t d = 0; d < in.devices.size(); ++d) {
        if ((int) d == primary || in.budget_bytes[d] == 0) continue;
        if (in.opt.max_gpus > 0 && (int) all_peers.size() + 1 >= in.opt.max_gpus) break;
        all_peers.push_back((int) d);
    }
    const std::vector<double>* fixed = in.opt.fixed_shares.empty() ? nullptr : &in.opt.fixed_shares;

    // what the extra cards must beat: the primary alone, everything else in RAM
    const Ctx solo = make_ctx({});
    const Result r_solo = search(solo, nullptr);
    out.est_window_ms_primary_only = r_solo.ev.ms;

    Ctx chosen = make_ctx(all_peers);
    Result best = search(chosen, fixed);
    if (!in.opt.capacity_first && fixed == nullptr && !all_peers.empty()) {
        // the cards may be left empty when they do not pay: every subset of the peers, the smaller set wins a tie
        const size_t P = all_peers.size();
        for (uint32_t mask = 0; mask < (1u << P); ++mask) {
            std::vector<int> sub;
            for (size_t i = 0; i < P; ++i) if (mask & (1u << i)) sub.push_back(all_peers[i]);
            if (sub.size() == all_peers.size()) continue;
            Ctx cs = make_ctx(sub);
            Result rs = search(cs, nullptr);
            if (rs.ev.score() < best.ev.score() * (1.0 - 1e-9) ||
                (rs.ev.score() <= best.ev.score() * (1.0 + 1e-9) && cs.gpus.size() < chosen.gpus.size())) { best = std::move(rs); chosen = cs; }
        }
    }

    // tiers: the used GPUs, then RAM, then SSD
    out.tiers.push_back({Tier::Primary, primary});
    for (size_t g = 1; g < chosen.gpus.size(); ++g) out.tiers.push_back({Tier::Peer, chosen.gpus[g]});
    const size_t ntier_gpu = chosen.gpus.size();
    out.tiers.push_back({Tier::PinnedRam, -1});
    out.tiers.push_back({Tier::Ssd, -1});
    out.tier_of.assign(prep.N, 0);
    for (size_t id = 0; id < prep.N; ++id) {
        const int w = best.a.where[id];
        out.tier_of[id] = (uint8_t) (w == kRam ? ntier_gpu : w == kSsd ? ntier_gpu + 1 : (size_t) w);
    }
    out.loads = best.ev.loads;
    out.share = best.f;
    out.est_window_ms = best.ev.ms;
    out.gpu_mass = best.ev.gpu_mass;
    out.host_ms = best.ev.host_ms;
    out.ram_bytes = best.a.ram;
    out.ssd_bytes = best.a.ssd;
    out.ok = true;

    // the explanation
    std::string w = "plan: " + std::to_string(chosen.gpus.size()) + " GPU(s), " + exact_name(in.wl.exact) + " mode, T=" + std::to_string(in.wl.window_rows) +
                    ", predicted " + fmt("%.2f", out.est_window_ms) + " ms per window (model; primary alone " + fmt("%.2f", out.est_window_ms_primary_only) + " ms).";
    for (size_t g = 1; g < chosen.gpus.size(); ++g) {
        const PeerLink pl = peer_link(in.devices, (size_t) primary, (size_t) chosen.gpus[g]);
        w += " Peer " + std::to_string(chosen.gpus[g]) + " is dealt " + fmt("%.0f", 100.0 * best.f[g - 1]) + "% of the hot pairs (link " +
             fmt("%.1f", pl.in_gbps) + "/" + fmt("%.1f", pl.out_gbps) + " GB/s, " + fmt("%.0f", pl.lat_us) + " us round trip" +
             (fixed != nullptr ? ", fixed by the caller)." : ", chosen by the cost model).");
    }
    w += " GPUs serve " + fmt("%.1f", 100.0 * out.gpu_mass) + "% of routed picks; RAM " + fmt("%.1f", (double) out.ram_bytes / (1u << 30)) + " GiB, SSD " +
         fmt("%.1f", (double) out.ssd_bytes / (1u << 30)) + " GiB.";
    out.why = w;
    if (prep.dropped > 0) out.notes.push_back(std::to_string(prep.dropped) + " ranked pair(s) ignored (out of range or repeated)");
    if (in.opt.capacity_first && chosen.gpus.size() > 1 && out.est_window_ms > out.est_window_ms_primary_only * 1.01)
        out.notes.push_back("the extra card(s) do not pay in this model: " + fmt("%.2f", out.est_window_ms) + " ms against " +
                            fmt("%.2f", out.est_window_ms_primary_only) + " ms on the primary alone; capacity first keeps them (capacity_first=false lets the planner leave them out)");
    if (best.a.ram == 0 && best.a.ssd == 0) out.notes.push_back("every expert fits on the cards");
    for (size_t g = 0; g < chosen.gpus.size(); ++g)
        if (in.devices.dev((size_t) chosen.gpus[g]).mem_bw_gbps <= 0.0) { out.notes.push_back("device " + std::to_string(chosen.gpus[g]) + " has no measured memory bandwidth; 300 GB/s assumed"); }
    return out;
}

// ---------------------------------------------------------------------------------------------------------------- plan_layers

namespace {

struct StageCost { double ms = kInf, held_mass = 0.0; };

}  // namespace

LayerSplit plan_layers(const LayerCosts& lc, const DeviceSet& dset, uint64_t kv_per_layer_bytes) {
    LayerSplit out;
    std::string err;
    if (!lc.geom.valid(err)) { out.why = err; return out; }
    if (lc.budget_bytes.size() != dset.size()) { out.why = "budget_bytes needs one entry per device"; return out; }
    std::vector<int> used;
    for (size_t d = 0; d < dset.size(); ++d) if (lc.budget_bytes[d] > 0) used.push_back((int) d);
    const int S = (int) used.size();
    const int L = lc.geom.n_layers;
    if (S == 0) { out.why = "no device has a budget"; return out; }
    if (S > L) { out.why = "more devices than layers"; return out; }
    if (!lc.weight_bytes.empty() && lc.weight_bytes.size() > 1 && lc.weight_bytes.size() != (size_t) L) { out.why = "weight_bytes needs one entry per layer"; return out; }
    auto weight = [&](int l) -> uint64_t {
        return lc.weight_bytes.empty() ? 0 : lc.weight_bytes[std::min<size_t>((size_t) l, lc.weight_bytes.size() - 1)];
    };

    // the profile's rank mass: the 0.1.39 power law up to 3 stages, the coverage curve from 4 (as generate.cpp does), by position in the full ranking
    const Prep prep = prepare(lc.geom, lc.hot, 1);
    const size_t R = prep.N;
    std::vector<double> rmass(R);
    double total_mass = 0.0;
    for (size_t r = 0; r < R; ++r) {
        if (S < 4) total_mass += (rmass[r] = std::pow((double) r + 1.0, -1.2));
        else {
            const double hi = std::pow(1.0 - (double) r / (double) R, lc.cover_b);
            const double lo = std::pow(1.0 - (double) (r + 1) / (double) R, lc.cover_b);
            total_mass += (rmass[r] = hi - lo);
        }
    }
    total_mass = std::max(total_mass, 1e-9);

    std::vector<double> host_gbps((size_t) S);
    std::vector<double> layer_ms((size_t) S);
    for (int i = 0; i < S; ++i) {
        const DeviceInfo& d = dset.dev((size_t) used[(size_t) i]);
        host_gbps[(size_t) i] = d.h2d_gbps;
        layer_ms[(size_t) i] = lc.layer_ms_ref * lc.ref_speed / std::max(1.0, d.speed());
    }
    double fastest = 0.0;
    for (double b : host_gbps) fastest = std::max(fastest, b);
    std::vector<double> link_scale((size_t) S, 1.0);
    for (int i = 0; i < S; ++i) {
        if (fastest <= 0.0 || host_gbps[(size_t) i] <= 0.0) continue;
        const double r = fastest / host_gbps[(size_t) i];
        link_scale[(size_t) i] = r >= lc.link_scale_min ? std::min(r, 64.0) : 1.0;
    }

    // cost of a range on a device, memoized (position in `used`, lb, le)
    std::vector<StageCost> memo((size_t) S * (size_t) (L + 1) * (size_t) (L + 1));
    std::vector<uint8_t> have(memo.size(), 0);
    auto stage = [&](int pos, int lb, int le) -> const StageCost& {
        const size_t k = ((size_t) pos * (size_t) (L + 1) + (size_t) lb) * (size_t) (L + 1) + (size_t) le;
        if (have[k]) return memo[k];
        have[k] = 1;
        StageCost sc;
        uint64_t fixed = 0;
        for (int l = lb; l < le; ++l) fixed += weight(l) + kv_per_layer_bytes;
        const uint64_t room = lc.budget_bytes[(size_t) used[(size_t) pos]];
        if (fixed <= room) {
            const uint64_t cap = room - fixed;
            uint64_t u = 0;
            bool full = false;
            double mass_in = 0.0, held = 0.0;
            for (size_t r = 0; r < R; ++r) {
                const int32_t id = prep.order[r];
                const int l = (int) ((size_t) id / (size_t) prep.E);
                if (l < lb || l >= le) continue;
                mass_in += rmass[r];
                if (full) continue;
                if (u + prep.blob[(size_t) id] > cap) { full = true; continue; }
                u += prep.blob[(size_t) id];
                held += rmass[r];
            }
            sc.held_mass = mass_in > 0.0 ? held / mass_in : 1.0;
            sc.ms = (double) (le - lb) * layer_ms[(size_t) pos] + lc.miss_ms * link_scale[(size_t) pos] * std::max(0.0, mass_in - held) / total_mass;
        }
        memo[k] = sc;
        return memo[k];
    };

    auto hop_ms = [&](int a, int b) {
        if (!lc.price_handoff) return 0.0;
        const Link& l = dset.link((size_t) used[(size_t) a], (size_t) used[(size_t) b]);
        return l.latency_us() / 1000.0 + ms_of((double) lc.handoff_bytes, l.gbps());
    };

    struct Best { double total = kInf, mx = kInf; std::vector<int> cuts; std::vector<int> perm; };
    Best best;
    std::vector<int> perm((size_t) S);
    std::iota(perm.begin(), perm.end(), 0);
    const bool all_perms = S <= 4;
    do {
        // DP over the cuts for this device order: f[s][l] = best (total, slowest stage) with the first s+1 stages covering layers [0, l)
        struct Cell { double total = kInf, mx = kInf; int from = -1; };
        std::vector<Cell> f((size_t) S * (size_t) (L + 1));
        for (int s = 0; s < S; ++s)
            for (int l = s + 1; l <= L - (S - 1 - s); ++l) {
                Cell bc;
                if (s == 0) {
                    const StageCost& sc = stage(perm[0], 0, l);
                    if (sc.ms < kInf) { bc.total = sc.ms; bc.mx = sc.ms; bc.from = 0; }
                } else {
                    for (int k = s; k < l; ++k) {
                        const Cell& pc = f[(size_t) (s - 1) * (size_t) (L + 1) + (size_t) k];
                        if (pc.total >= kInf) continue;
                        const StageCost& sc = stage(perm[(size_t) s], k, l);
                        if (sc.ms >= kInf) continue;
                        const double t = pc.total + sc.ms + hop_ms(perm[(size_t) s - 1], perm[(size_t) s]);
                        const double m = std::max(pc.mx, sc.ms);
                        if (t < bc.total - 1e-6 || (t <= bc.total + 1e-6 && m < bc.mx - 1e-12)) { bc.total = t; bc.mx = m; bc.from = k; }
                    }
                }
                f[(size_t) s * (size_t) (L + 1) + (size_t) l] = bc;
            }
        const Cell& end = f[(size_t) (S - 1) * (size_t) (L + 1) + (size_t) L];
        if (end.total < kInf && (end.total < best.total - 1e-6 || (end.total <= best.total + 1e-6 && end.mx < best.mx - 1e-12))) {
            best.total = end.total;
            best.mx = end.mx;
            best.perm = perm;
            best.cuts.assign((size_t) S, 0);
            int l = L;
            for (int s = S - 1; s >= 0; --s) {
                const int from = f[(size_t) s * (size_t) (L + 1) + (size_t) l].from;
                best.cuts[(size_t) s] = s == 0 ? 0 : from;
                l = from;
            }
        }
    } while (all_perms && std::next_permutation(perm.begin(), perm.end()));

    if (best.total >= kInf) { out.why = "no contiguous split fits the cards' budgets with these weights"; return out; }
    for (int s = 0; s < S; ++s) {
        const int lb = best.cuts[(size_t) s];
        const int le = s + 1 < S ? best.cuts[(size_t) s + 1] : L;
        const StageCost& sc = stage(best.perm[(size_t) s], lb, le);
        out.first_layer.push_back(lb);
        out.device.push_back(used[(size_t) best.perm[(size_t) s]]);
        out.stage_ms.push_back(sc.ms);
        out.held_mass.push_back(sc.held_mass);
    }
    out.est_window_ms = best.total;
    std::string w = "layer split:";
    for (int s = 0; s < S; ++s) {
        const int le = s + 1 < S ? out.first_layer[(size_t) s + 1] : L;
        w += " [" + std::to_string(out.first_layer[(size_t) s]) + "," + std::to_string(le) + ") on device " + std::to_string(out.device[(size_t) s]) + " (" +
             fmt("%.2f", out.stage_ms[(size_t) s]) + " ms, cache holds " + fmt("%.1f", 100.0 * out.held_mass[(size_t) s]) + "% of its mass);";
    }
    out.why = w + " predicted " + fmt("%.2f", out.est_window_ms) + " ms per window.";
    out.ok = true;
    return out;
}

}  // namespace strata::mgpu
