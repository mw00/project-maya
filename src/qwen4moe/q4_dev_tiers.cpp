// Project Maya - qwen4moe
//
// q4_dev_tiers.cpp - the memory side of the GPU backend: the device budget, the KV pages' place, the routed experts'
// hot order and their RAM and drive tiers (see q4_dev_tiers.h).

#include "q4_dev_tiers.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <sstream>
#include <thread>

namespace {

using q4::error;

constexpr uint64_t k_al    = 256;           // the plan's alignment (q4_dev_weights.cpp)
constexpr uint64_t k_chunk = 1ull << 30;    // pinned chunks of the RAM tier and the ring, at most
constexpr uint64_t k_gib   = 1ull << 30;

uint64_t rup(uint64_t n, uint64_t a) {
    return (n + a - 1) / a * a;
}

uint64_t sub0(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

std::string mib(uint64_t b) {
    return std::to_string((b + (1u << 19)) >> 20) + " MiB";
}

int env_int(const char * name, int lo, int hi, int def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == 0) {
        return def;
    }
    char *     end = nullptr;
    const long x   = std::strtol(v, &end, 10);
    if (end == v || *end != 0 || x < lo || x > hi) {
        throw error(std::string(name) + "=" + v + ": a whole number from " + std::to_string(lo) + " to " +
                    std::to_string(hi) + " is expected");
    }
    return (int) x;
}

// copies or direct-reads (dst, src, n) with up to `threads` threads
struct copy_job {
    uint8_t *              dst      = nullptr;
    const uint8_t *        src      = nullptr;
    uint64_t               n        = 0;
    q4::os::direct_file *  df       = nullptr;
    uint64_t               file_off = 0;
};

void run_copies(const std::vector<copy_job> & jobs, int threads, uint64_t * direct_reads = nullptr,
                uint64_t * direct_bytes = nullptr) {
    uint64_t total      = 0;
    bool     has_direct = false;
    for (const copy_job & j : jobs) {
        total += j.n;
        if (j.df != nullptr) {
            has_direct = true;
            if (direct_reads != nullptr) {
                ++(*direct_reads);
            }
            if (direct_bytes != nullptr) {
                *direct_bytes += j.n;
            }
        }
    }
    const auto exec_one = [](const copy_job & j) {
        if (j.df != nullptr) {
            const size_t got = j.df->read(j.dst, (size_t) j.n, j.file_off);
            if (got != (size_t) j.n) {
                throw error("q4_expert_tiers: short direct read (" + std::to_string(got) + " of " +
                            std::to_string(j.n) + " bytes)");
            }
        } else {
            std::memcpy(j.dst, j.src, (size_t) j.n);
        }
    };
    const int nt = has_direct
                       ? (int) std::min<size_t>((size_t) std::max(threads, 1), std::min<size_t>(jobs.size(), 8))
                       : (int) std::min<uint64_t>((uint64_t) std::max(threads, 1), std::max<uint64_t>(total >> 23, 1));
    if (nt <= 1 || jobs.size() < 2) {
        for (const copy_job & j : jobs) {
            exec_one(j);
        }
        return;
    }
    std::mutex               em;
    std::exception_ptr       ep;
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) {
        th.emplace_back([&jobs, &exec_one, &em, &ep, t, nt]() {
            try {
                for (size_t i = (size_t) t; i < jobs.size(); i += (size_t) nt) {
                    exec_one(jobs[i]);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(em);
                if (!ep) {
                    ep = std::current_exception();
                }
            }
        });
    }
    for (std::thread & x : th) {
        x.join();
    }
    if (ep) {
        std::rethrow_exception(ep);
    }
}

// pinned bytes of the drive tier's ring for plan q (one device), were every expert it leaves outside VRAM read from
// the drive: as many slots as the most such experts of a layer (at most t_cap * k; t_cap 0: no bound), each one expert
// of every expert tensor of the layer (q4_expert_tiers' slot)
uint64_t ring_bound(const q4::hparams & hp, const q4w_plan & q, int64_t t_cap) {
    int64_t k_max = 1;
    for (uint32_t k : hp.n_expert_used) {
        k_max = std::max<int64_t>(k_max, k);
    }
    std::vector<uint64_t> lb(q.n_planned, 0);
    for (const q4w_tensor & t : q.tensors) {
        if (t.experts && t.kind == q4w_kind::raw && t.layer >= 0 && (uint32_t) t.layer < q.n_planned) {
            lb[(size_t) t.layer] += rup(t.expert_bytes, k_al);
        }
    }
    int64_t  n_max = 0;
    uint64_t b_max = 0;
    for (uint32_t il = 0; il < q.n_planned && il < q.host.layers.size(); ++il) {
        int64_t n = 0;
        for (q4w_tier t : q.host.layers[il].expert_tier) {
            n += t != q4w_tier::vram ? 1 : 0;
        }
        if (n > 0) {
            n_max = std::max(n_max, n);
            b_max = std::max(b_max, lb[il]);
        }
    }
    if (t_cap > 0) {
        n_max = std::min(n_max, t_cap * k_max);
    }
    return (uint64_t) n_max * b_max;
}

}  // namespace

q4_mem_knobs q4_mem_knobs_env() {
    q4_mem_knobs k;
    const int cap = env_int("MAYA_Q4_GPU_VRAM_MIB", 1, 1 << 30, 0);
    k.vram_cap         = (uint64_t) cap << 20;
    k.experts_vram_pct = env_int("MAYA_Q4_GPU_EXPERTS_VRAM", 0, 100, -1);
    k.experts_ram_pct  = env_int("MAYA_Q4_GPU_EXPERTS_RAM", 0, 100, -1);
    k.kv_ram           = env_int("MAYA_Q4_GPU_KV_RAM", 0, 1, -1);
    k.expert_tables    = env_int("MAYA_Q4_GPU_EXPERT_TABLES", 0, 1, 0) == 1;
    k.direct_io        = env_int("MAYA_Q4_DIRECT_IO", 0, 1, 0) == 1;
    if (const char * p = std::getenv("MAYA_Q4_EXPERT_PROFILE")) {
        k.profile = p;
    }
    if (const char * p = std::getenv("MAYA_Q4_EXPERT_PROFILE_OUT")) {
        k.profile_out = p;
    }
    return k;
}

uint64_t q4_dev_usable(const q4_dev_info & di, uint64_t vram_reserve, const q4::os::memory_info & mi,
                       uint64_t vram_cap) {
    uint64_t u = 0;
    if (di.integrated) {  // the device's memory is the host's: leave the system max(8 GiB, 8 % of RAM), and the
                          // reserve the user asked for
        const uint64_t keep = std::max<uint64_t>(8 * k_gib, mi.ram_total / 100 * 8);
        u = std::min<uint64_t>(sub0(di.mem_free, vram_reserve), sub0(q4::os::usable_ram(mi), keep));
    } else {
        u = sub0(di.mem_free, vram_reserve);
    }
    return vram_cap > 0 ? std::min(u, vram_cap) : u;
}

std::vector<uint64_t> q4_expert_profile_read(const std::string & path, uint32_t n_planned, uint32_t n_expert) {
    if (path.empty() || n_expert == 0) {
        return {};
    }
    std::ifstream f(path);
    std::string   magic;
    uint64_t      nl = 0, ne = 0;
    if (!f || !(f >> magic >> nl >> ne) || magic != "q4-expert-profile") {
        throw error("expert profile " + path + ": not a q4-expert-profile file");
    }
    if (nl != n_planned || ne != n_expert) {
        throw error("expert profile " + path + ": " + std::to_string(nl) + " layers of " + std::to_string(ne) +
                    " experts, the model plans " + std::to_string(n_planned) + " of " + std::to_string(n_expert));
    }
    std::vector<uint64_t> cnt((size_t) n_planned * n_expert, 0);
    uint64_t              il = 0, e = 0, c = 0;
    while (f >> il >> e >> c) {
        if (il >= n_planned || e >= n_expert) {
            throw error("expert profile " + path + ": layer " + std::to_string(il) + " expert " + std::to_string(e) +
                        " is out of range");
        }
        cnt[(size_t) (il * n_expert + e)] = c;
    }
    if (!f.eof()) {
        throw error("expert profile " + path + ": a line is not <layer> <expert> <count>");
    }
    return cnt;
}

static std::vector<uint32_t> hot_order_from_counts(const std::vector<uint64_t> & cnt, uint32_t n_planned,
                                                   uint32_t n_expert) {
    std::vector<uint32_t> order;
    if (cnt.empty() || n_expert == 0) {
        return order;
    }
    order.reserve((size_t) n_planned * n_expert);
    // index order (expert-major), then a stable sort by count
    for (uint32_t x = 0; x < n_expert; ++x) {
        for (uint32_t l = 0; l < n_planned; ++l) {
            order.push_back(l * n_expert + x);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&cnt](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
    return order;
}

std::vector<uint32_t> q4_expert_hot_order(const std::string & path, uint32_t n_planned, uint32_t n_expert) {
    const std::vector<uint64_t> cnt = q4_expert_profile_read(path, n_planned, n_expert);
    return hot_order_from_counts(cnt, n_planned, n_expert);
}

void q4_expert_profile_write(const std::string & path, uint32_t n_planned, uint32_t n_expert,
                             const std::vector<uint64_t> & counts) {
    std::ostringstream o;
    o << "q4-expert-profile " << n_planned << ' ' << n_expert << '\n';
    for (uint32_t il = 0; il < n_planned; ++il) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            const size_t x = (size_t) il * n_expert + e;
            if (x < counts.size() && counts[x] > 0) {
                o << il << ' ' << e << ' ' << counts[x] << '\n';
            }
        }
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << o.str();
    if (!f) {
        throw error("expert profile " + path + ": cannot write it");
    }
}

q4_mem_split q4_mem_plan(const q4::model & m, q4w_options wo, const q4_dev_info & di, uint64_t vram_reserve,
                         uint64_t ram_experts_opt, const q4_mem_need & need, const q4_mem_knobs & k, q4w_plan & plan) {
    q4_mem_split              s;
    const q4::os::memory_info mi = q4::os::query_memory();
    s.usable                     = q4_dev_usable(di, vram_reserve, mi, k.vram_cap);
    s.pin_budget                 = q4::os::pin_budget_for(mi).bytes;
    // an integrated GPU's device memory is the host's: what the device side takes is not left to pin
    const auto pin_left = [&](uint64_t dev_takes) {
        return di.integrated ? sub0(s.pin_budget, dev_takes) : s.pin_budget;
    };

    // pass 1: every expert in VRAM; what the weights take besides the routed experts, and the experts as slots
    wo.budget.clear();
    wo.ram_experts = UINT64_MAX;
    wo.hot.clear();
    wo.expert_tables = wo.expert_tables || k.expert_tables;
    q4w_plan p1    = q4w_make_plan(m, wo);
    uint64_t total = 0, whole = 0, slots = 0, exact = 0, tabs = 0;
    for (uint64_t x : p1.dev_bytes) {
        total += x;
    }
    for (const q4w_tensor & t : p1.tensors) {
        if (t.experts && t.kind == q4w_kind::raw) {
            const uint64_t ne = (uint64_t) t.t->ne[2];
            whole += t.slots ? ne * rup(t.expert_bytes, k_al) + rup(8 * ne, k_al) : rup(t.bytes, k_al);
            slots += ne * rup(t.expert_bytes, k_al);
            exact += ne * t.expert_bytes;
            tabs += rup(8 * ne, k_al) + k_al;
        }
    }
    const uint64_t w_fixed = sub0(total, whole) + tabs;  // (`whole`: the expert tensors' part of `total`)
    const uint64_t w_all   = total;

    // the KV pages: in VRAM below a 64K context; from 64K up in RAM when VRAM is short of every expert
    const uint64_t room_kv = sub0(s.usable, need.fixed + need.kv);
    if (k.kv_ram >= 0) {
        s.kv_ram = k.kv_ram == 1 && need.kv > 0;
    } else {
        s.kv_ram = need.n_ctx >= 65536 && need.kv > 0 && room_kv < w_all &&
                   need.kv <= pin_left(need.fixed + std::min(sub0(s.usable, need.fixed), w_all)) / 2;
    }
    const uint64_t dev_other = need.fixed + (s.kv_ram ? 0 : need.kv);
    if (s.usable < dev_other + w_fixed) {
        if (!di.integrated) {
            throw error("GPU backend: the device has " + mib(s.usable) + " for this backend; the state, scratch" +
                        std::string(s.kv_ram ? "" : " and KV pages") + " need " + mib(dev_other) +
                        " and the weights besides the routed experts " + mib(w_fixed) +
                        " (a shorter context, fewer parallel sequences or the q8 KV cache need less)");
        }
        // an APU's memory is the host's: below the system's share the run still takes what it needs
        s.notes.push_back("integrated GPU: the memory budget (" + mib(s.usable) +
                          ") is below what the backend needs (" +
                          mib(dev_other + w_fixed) + "); taking it from the system's share");
        s.usable = dev_other + w_fixed;
    }
    uint64_t budget = s.usable - dev_other;
    if (k.experts_vram_pct >= 0) {
        budget = std::min<uint64_t>(budget, w_fixed + slots / 100 * (uint64_t) k.experts_vram_pct +
                                                (slots % 100) * (uint64_t) k.experts_vram_pct / 100);
    }
    s.pin_budget = pin_left(dev_other + std::min(budget, w_all));
    s.notes.push_back(std::string("device memory for the backend: ") + mib(s.usable) +
                      (di.integrated ? " (integrated: min(GPU free - reserve, MemAvailable - max(8 GiB, 8 % of RAM)))"
                                     : " (free less the reserve)") +
                      (k.vram_cap > 0 ? ", capped by MAYA_Q4_GPU_VRAM_MIB" : ""));
    if (s.kv_ram) {
        s.notes.push_back("KV pages in RAM: " + mib(need.kv) + " (pinned, read in place by the GPU)");
    }
    if (!k.profile.empty()) {
        s.profile_counts = q4_expert_profile_read(k.profile, p1.n_planned, m.hp().n_expert);
    }
    if (budget >= w_all && k.experts_vram_pct < 0) {  // every expert in VRAM
        s.budget      = UINT64_MAX;
        s.ram_experts = 0;
        plan          = std::move(p1);
        return s;
    }

    // pass 2: the experts in hot order within the budget; the RAM tier within the pin budget, less the drive tier's
    // ring when experts are left to the drive (q4_expert_tiers pins the ring before the RAM tier can be short of it)
    wo.hot = hot_order_from_counts(s.profile_counts, p1.n_planned, m.hp().n_expert);
    if (wo.mtp && p1.n_planned > m.hp().n_layer && m.hp().n_expert > 0) {
        const uint32_t ne      = m.hp().n_expert;
        const uint32_t mtp_il  = m.hp().n_layer;
        const uint32_t mtp_beg = mtp_il * ne;
        const uint32_t mtp_end = mtp_beg + ne;
        bool           any_mtp = false;
        if (s.profile_counts.size() >= mtp_end) {
            for (uint32_t x = mtp_beg; x < mtp_end; ++x) {
                if (s.profile_counts[x] > 0) {
                    any_mtp = true;
                    break;
                }
            }
        }
        if (any_mtp) {
            // Weight profiled MTP layer counts by 1.5x so hot MTP experts stay in VRAM (~99.7% hit) without pinning
            // cold/zero-count MTP experts ahead of hot trunk experts.
            std::vector<uint64_t> weighted = s.profile_counts;
            for (uint32_t x = mtp_beg; x < mtp_end; ++x) {
                weighted[x] += weighted[x] >> 1;
            }
            wo.hot = hot_order_from_counts(weighted, p1.n_planned, ne);
        } else {
            // Without MTP profile counts, pin MTP layer experts in VRAM first so speculative draft steps run hot.
            std::vector<uint32_t> pinned;
            pinned.reserve(wo.hot.size() + ne);
            for (uint32_t x = mtp_beg; x < mtp_end; ++x) {
                pinned.push_back(x);
            }
            for (uint32_t x : wo.hot) {
                if (x < mtp_beg || x >= mtp_end) {
                    pinned.push_back(x);
                }
            }
            wo.hot = std::move(pinned);
        }
    }
    p1     = q4w_plan();
    s.hot  = wo.hot;
    wo.budget.assign(1, budget);
    wo.ram_experts   = UINT64_MAX;
    const q4w_plan q = q4w_make_plan(m, wo);  // every expert outside VRAM in RAM
    const uint64_t o = q.ram_bytes + q.file_bytes;
    uint64_t       want = o;  // the RAM tier the options and knobs allow
    if (ram_experts_opt > 0) {
        want = std::min(want, ram_experts_opt);
    }
    if (k.experts_ram_pct >= 0) {
        want = std::min(want, o / 100 * (uint64_t) k.experts_ram_pct + (o % 100) * k.experts_ram_pct / 100);
    }
    uint64_t ram = sub0(s.pin_budget, s.kv_ram ? need.kv : 0);
    ram          = sub0(ram, ram / 16);  // the rest of the process's pinned memory
    if (std::min(ram, want) < o) {
        s.ring = ring_bound(m.hp(), q, need.t_cap);
        ram    = sub0(ram, s.ring);
    }
    ram            = std::min(ram, want);
    wo.ram_experts = ram;
    plan           = q4w_make_plan(m, wo);
    s.budget       = budget;
    s.ram_experts  = ram;
    (void) exact;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------

q4_expert_tiers::q4_expert_tiers(q4_dev_ops & ops, q4w_plan & plan, int32_t T_cap, const std::vector<uint32_t> & hot,
                                 int n_threads, uint64_t pin_cap, bool direct_io)
    : ops_(ops), plan_(plan), pin_cap_(pin_cap), direct_req_(direct_io) {
    try {
        build(T_cap, hot, n_threads);
    } catch (...) {
        release_all();  // no destructor runs for a constructor that throws
        throw;
    }
}

void q4_expert_tiers::build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads) {
    q4w_plan &          plan = plan_;
    const q4::hparams & hp   = plan.m->hp();
    n_expert_              = hp.n_expert;
    n_planned_             = plan.n_planned;
    threads_               = n_threads > 0 ? n_threads
                                           : (int) std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    const size_t n_all     = (size_t) n_planned_ * n_expert_;
    counts_.assign(n_all, 0);
    heat_.assign(n_all, 0.0f);
    prev_host_counts_.assign(n_all, 0);
    tier_.assign(n_all, q4w_tier::vram);
    where_.assign(n_all, -1);
    for (uint32_t il = 0; il < n_planned_; ++il) {
        const q4w_layer & L = plan.host.layers[il];
        for (size_t e = 0; e < L.expert_tier.size() && e < n_expert_; ++e) {
            tier_[il * n_expert_ + e] = L.expert_tier[e];
        }
    }
    layer_tabs_.assign(n_planned_, {});
    layer_bytes_.assign(n_planned_, 0);
    for (const q4w_tensor & t : plan.tensors) {
        if (!t.experts || !t.slots || t.kind != q4w_kind::raw || t.dev != 0 || t.layer < 0 || t.dtable == nullptr) {
            continue;
        }
        table tb;
        tb.t      = &t;
        tb.layer  = t.layer;
        tb.eb     = t.expert_bytes;
        tb.off    = layer_bytes_[(size_t) t.layer];
        tb.dtable = t.dtable;
        tb.addr.assign(n_expert_, nullptr);
        for (size_t x = 0; x < t.expert_ptrs.size() && x < n_expert_; ++x) {
            tb.addr[x] = t.expert_ptrs[x];
        }
        layer_bytes_[(size_t) t.layer] += rup(t.expert_bytes, k_al);
        by_table_[t.dtable] = tabs_.size();
        layer_tabs_[(size_t) t.layer].push_back(tabs_.size());
        tabs_.push_back(std::move(tb));
    }

    // the RAM tier: the plan's RAM experts in hot order, packed into pinned mapped chunks; past what can be pinned,
    // the drive tier
    std::vector<uint32_t> order;
    {
        std::vector<uint8_t> seen(n_all, 0);
        for (uint32_t x : hot) {
            if (x < n_all && !seen[x]) {
                seen[x] = 1;
                order.push_back(x);
            }
        }
        for (uint32_t e = 0; e < n_expert_; ++e) {
            for (uint32_t il = 0; il < n_planned_; ++il) {
                if (!seen[(size_t) il * n_expert_ + e]) {
                    order.push_back(il * n_expert_ + e);
                }
            }
        }
    }
    struct placed_t {
        uint32_t x;      // il * n_expert + e
        size_t   chunk;  // its chunk
        uint64_t off;    // its offset there
    };
    std::vector<placed_t>                       placed;
    std::vector<std::pair<uint8_t *, uint64_t>> chunks;  // the RAM tier's pinned chunks, in hot order
    uint64_t                                    used = 0, cap = 0, left = 0;
    bool                                        pin_ok = true;
    for (uint32_t x : order) {
        left += tier_[x] == q4w_tier::ram ? layer_bytes_[x / n_expert_] : 0;
    }
    for (uint32_t x : order) {
        if (tier_[x] != q4w_tier::ram) {
            continue;
        }
        const uint64_t eb = layer_bytes_[x / n_expert_];
        if (pin_ok && used + eb > cap) {
            const uint64_t want = std::max<uint64_t>(eb, std::min(k_chunk, left));
            try {
                chunks.emplace_back(static_cast<uint8_t *>(pin(want)), want);
                used = 0;
                cap  = want;
            } catch (const std::exception &) {
                pin_ok = false;  // the rest: the drive tier
            }
        }
        left -= eb;
        if (!pin_ok) {
            tier_[x] = q4w_tier::file;
            continue;
        }
        placed.push_back({x, chunks.size() - 1, used});
        used += eb;
    }

    // the drive tier's ring: enough slots for every drive expert one layer of a step can pick. When it cannot be
    // pinned, the RAM tier's last (coldest) chunk goes back: its experts are read from the drive too; then again
    int64_t k_max = 1;
    for (uint32_t k : hp.n_expert_used) {
        k_max = std::max<int64_t>(k_max, k);
    }
    for (;;) {
        int64_t  file_max = 0;
        uint64_t sb       = 0;
        for (uint32_t il = 0; il < n_planned_; ++il) {
            int64_t nf = 0;
            for (uint32_t e = 0; e < n_expert_; ++e) {
                nf += tier_[il * n_expert_ + e] == q4w_tier::file ? 1 : 0;
            }
            if (nf > 0) {
                file_max = std::max(file_max, nf);
                sb       = std::max(sb, layer_bytes_[il]);
            }
        }
        if (file_max == 0) {
            break;
        }
        const int32_t n_slots = (int32_t) std::max<int64_t>(1, std::min<int64_t>(file_max, (int64_t) T_cap * k_max));
        const int32_t per     = (int32_t) std::max<uint64_t>(1, k_chunk / sb);
        std::vector<std::pair<uint8_t *, int32_t>> got;  // the ring's chunks and their slots
        try {
            for (int32_t s0 = 0; s0 < n_slots; s0 += per) {
                const int32_t n = std::min(per, n_slots - s0);
                got.emplace_back(static_cast<uint8_t *>(pin(sb * (uint64_t) n)), n);
            }
        } catch (const std::exception & ex) {
            for (const auto & g : got) {
                unpin(g.first);
            }
            if (chunks.empty()) {
                throw error("GPU backend: the drive tier's ring (" + std::to_string(n_slots) + " slots, " +
                            mib(sb * (uint64_t) n_slots) + ") cannot be pinned: " + ex.what());
            }
            while (!placed.empty() && placed.back().chunk == chunks.size() - 1) {
                tier_[placed.back().x] = q4w_tier::file;
                placed.pop_back();
            }
            unpin(chunks.back().first);
            chunks.pop_back();
            continue;
        }
        ring_slots_ = n_slots;
        slot_bytes_ = sb;
        for (const auto & g : got) {
            ring_bytes_ += sb * (uint64_t) g.second;
            for (int32_t i = 0; i < g.second; ++i) {
                slot_.push_back(g.first + (uint64_t) i * sb);
            }
        }
        slot_owner_.assign((size_t) ring_slots_, -1);
        slot_used_.assign((size_t) ring_slots_, 0);
        break;
    }

    // the RAM tier's copies from the mapped file, and its table entries
    std::vector<copy_job> jobs;
    for (const placed_t & p : placed) {
        const uint32_t il = p.x / n_expert_, e = p.x % n_expert_;
        uint8_t *      at = chunks[p.chunk].first + p.off;
        for (size_t ti : layer_tabs_[il]) {
            table & tb = tabs_[ti];
            jobs.push_back({at + tb.off, tb.t->t->data + (uint64_t) e * tb.eb, tb.eb});
            tb.addr[e] = at + tb.off;
        }
    }
    for (const auto & c : chunks) {
        ram_bytes_ += c.second;
    }
    run_copies(jobs, threads_);
    for (size_t x = 0; x < n_all; ++x) {
        ++n_[(int) tier_[x]];
    }
    // the plan says what the tiers hold now
    for (uint32_t il = 0; il < n_planned_; ++il) {
        for (q4w_views * v : {&plan.host, &plan.dev}) {
            if (il < v->layers.size()) {
                q4w_layer & L = v->layers[il];
                for (size_t e = 0; e < L.expert_tier.size() && e < n_expert_; ++e) {
                    L.expert_tier[e] = tier_[il * n_expert_ + e];
                }
            }
        }
    }
    const q4_launch l{0, q4_queue_compute};
    for (table & tb : tabs_) {
        write_table(l, tb);
    }
    ops_.sync(l);
    // Pre-allocate pinned staging buffer for dynamic hot-cache promotion so cudaMallocHost never stalls mid-decode.
    if (can_promote()) {
        uint64_t max_lb = 0;
        for (uint64_t lb : layer_bytes_) {
            max_lb = std::max(max_lb, lb);
        }
        const uint64_t pre = std::max(max_lb, std::min<uint64_t>(max_lb * 12u, 24ull << 20));
        if (pre > 0) {
            try {
                promo_stage_       = static_cast<uint8_t *>(ops_.alloc(0, (size_t) pre, q4_mem::host_pinned));
                promo_stage_bytes_ = pre;
            } catch (...) {
                promo_stage_       = nullptr;
                promo_stage_bytes_ = 0;
            }
        }
    }
    // Direct I/O (O_DIRECT / FILE_FLAG_NO_BUFFERING) handles for drive-tier experts when requested.
    if (direct_req_ && ring_slots_ > 0 && plan_.m != nullptr) {
        const q4::gguf_model_file & mf = plan_.m->file();
        direct_files_.resize(mf.n_parts());
        q4::os::direct_options dop;
        dop.direct = true;
        dop.hint   = q4::os::access_hint::random;
        for (size_t i = 0; i < mf.n_parts(); ++i) {
            try {
                auto df = std::unique_ptr<q4::os::direct_file>(new q4::os::direct_file(mf.part_path(i), dop));
                if (df->direct()) {
                    direct_active_ = true;
                }
                direct_files_[i] = std::move(df);
            } catch (...) {
            }
        }
    }
}

void q4_expert_tiers::set_profile_prior(const std::string & in_path, const std::vector<uint64_t> & prior) {
    profile_in    = in_path;
    prior_counts_ = prior;
    if (n_expert_ == 0 || prior.empty()) {
        return;
    }
    for (uint32_t il = 0; il < n_planned_; ++il) {
        const size_t x0 = (size_t) il * n_expert_;
        uint64_t     mx = 0;
        for (uint32_t e = 0; e < n_expert_ && x0 + e < prior.size(); ++e) {
            if (prior[x0 + e] > mx) {
                mx = prior[x0 + e];
            }
        }
        if (mx == 0) {
            continue;
        }
        const float denom = std::log1p((float) mx);
        if (denom <= 0.0f) {
            continue;
        }
        // Mild log-scaled prior in [0, 2.0]: protects globally-hot profile experts from premature eviction on a
        // short prompt while still letting genuinely hot domain experts promote rapidly.
        for (uint32_t e = 0; e < n_expert_ && x0 + e < prior.size() && x0 + e < heat_.size(); ++e) {
            if (prior[x0 + e] > 0) {
                heat_[x0 + e] = 2.0f * (std::log1p((float) prior[x0 + e]) / denom);
            }
        }
    }
}

q4_expert_tiers::~q4_expert_tiers() {
    if (!profile_out.empty()) {
        uint64_t session_sum = 0;
        for (uint64_t c : counts_) {
            session_sum += c;
        }
        const bool merge_same = !prior_counts_.empty() && !profile_in.empty() && profile_out == profile_in;
        if (session_sum > 0 || !merge_same) {
            try {
                if (merge_same) {
                    std::vector<uint64_t> merged = counts_;
                    for (size_t i = 0; i < merged.size() && i < prior_counts_.size(); ++i) {
                        const uint64_t add = prior_counts_[i];
                        merged[i] = merged[i] > UINT64_MAX - add ? UINT64_MAX : merged[i] + add;
                    }
                    q4_expert_profile_write(profile_out, n_planned_, n_expert_, merged);
                } else {
                    q4_expert_profile_write(profile_out, n_planned_, n_expert_, counts_);
                }
            } catch (...) {
            }
        }
    }
    release_all();
}

void q4_expert_tiers::release_all() noexcept {
    if (promo_stage_ != nullptr) {
        try {
            ops_.release(0, promo_stage_, q4_mem::host_pinned);
        } catch (...) {
        }
        promo_stage_       = nullptr;
        promo_stage_bytes_ = 0;
    }
    for (auto it = mapped_.rbegin(); it != mapped_.rend(); ++it) {
        try {
            ops_.release(0, it->first, q4_mem::host_mapped);
        } catch (...) {
        }
    }
    mapped_.clear();
    pinned_ = 0;
}

void * q4_expert_tiers::pin(uint64_t bytes) {
    const uint64_t n = std::max<uint64_t>(bytes, 16);
    if (pin_cap_ != UINT64_MAX && pinned_ + n > pin_cap_) {
        throw error("q4_expert_tiers: " + mib(n) + " more would pass the pin cap of " + mib(pin_cap_));
    }
    void * p = ops_.alloc(0, (size_t) n, q4_mem::host_mapped);
    mapped_.emplace_back(p, n);
    pinned_ += n;
    return p;
}

void q4_expert_tiers::unpin(void * p) {
    for (auto it = mapped_.begin(); it != mapped_.end(); ++it) {
        if (it->first == p) {
            pinned_ -= it->second;
            mapped_.erase(it);
            ops_.release(0, p, q4_mem::host_mapped);
            return;
        }
    }
}

void * q4_expert_tiers::map_alloc(uint64_t bytes) {
    void * p = pin(bytes);
    map_bytes_ += bytes;
    return p;
}

void q4_expert_tiers::write_table(const q4_launch & l, table & t) {
    // a pageable source: the copy is done when it returns, ordered after the work queued on l
    ops_.copy(l, t.dtable, t.addr.data(), t.addr.size() * sizeof(const uint8_t *));
}

void q4_expert_tiers::prepare(const q4_launch & l, int il, const int32_t * sel, int64_t n) {
    if (il < 0 || (uint32_t) il >= n_planned_) {
        throw error("q4_expert_tiers: layer " + std::to_string(il) + " is not planned");
    }
    ++calls_;
    const size_t x0 = (size_t) il * n_expert_;
    for (int64_t s = 0; s < n; ++s) {
        if (sel[s] < 0 || (uint32_t) sel[s] >= n_expert_) {
            throw error("q4_expert_tiers: expert " + std::to_string(sel[s]) + " is out of range");
        }
        ++counts_[x0 + (size_t) sel[s]];
    }
    if (ring_slots_ == 0 || layer_tabs_[(size_t) il].empty()) {
        return;
    }
    // the drive experts asked for, once each: hits keep their slot; misses take a free slot or the least recently
    // used one of an earlier call
    std::vector<int32_t> miss;
    for (int64_t s = 0; s < n; ++s) {
        const size_t x = x0 + (size_t) sel[s];
        if (tier_[x] != q4w_tier::file) {
            continue;
        }
        const int32_t w = where_[x];
        if (w >= 0 && slot_used_[(size_t) w] == calls_) {
            continue;  // asked for twice in this call
        }
        ++lookups_;
        if (w >= 0) {
            ++hits_;
            slot_used_[(size_t) w] = calls_;
        } else if (std::find(miss.begin(), miss.end(), sel[s]) == miss.end()) {
            miss.push_back(sel[s]);
        } else {
            --lookups_;
        }
    }
    if (miss.empty()) {
        return;
    }
    ops_.sync(l);  // the work queued before may still read the slots about to be reused
    std::vector<uint8_t>  dirty(tabs_.size(), 0);
    std::vector<copy_job> jobs;
    for (int32_t e : miss) {
        int32_t  best = -1;
        uint64_t when = UINT64_MAX;
        for (int32_t k = 0; k < ring_slots_; ++k) {
            if (slot_owner_[(size_t) k] < 0) {
                best = k;
                break;
            }
            if (slot_used_[(size_t) k] < calls_ && slot_used_[(size_t) k] < when) {
                best = k;
                when = slot_used_[(size_t) k];
            }
        }
        if (best < 0) {
            throw error("q4_expert_tiers: the drive ring has no free slot (" + std::to_string(ring_slots_) + " slots)");
        }
        const int64_t old = slot_owner_[(size_t) best];
        if (old >= 0) {
            const uint32_t oil = (uint32_t) (old / n_expert_), oe = (uint32_t) (old % n_expert_);
            for (size_t ti : layer_tabs_[oil]) {
                tabs_[ti].addr[oe] = nullptr;
                dirty[ti]          = 1;
            }
            where_[(size_t) old] = -1;
        }
        uint8_t * slot = slot_[(size_t) best];
        for (size_t ti : layer_tabs_[(size_t) il]) {
            table &  tb = tabs_[ti];
            copy_job cj;
            cj.dst = slot + tb.off;
            cj.src = tb.t->t->data + (uint64_t) e * tb.eb;
            cj.n   = tb.eb;
            if (!direct_files_.empty() && plan_.m != nullptr) {
                uint32_t part_idx = 0;
                uint64_t file_off = 0;
                if (plan_.m->file().locate_expert(*tb.t->t, (uint64_t) e, tb.eb, part_idx, file_off) &&
                    part_idx < direct_files_.size() && direct_files_[part_idx] != nullptr) {
                    cj.df       = direct_files_[part_idx].get();
                    cj.file_off = file_off;
                }
            }
            jobs.push_back(cj);
            tb.addr[(size_t) e] = slot + tb.off;
            dirty[ti]           = 1;
        }
        slot_owner_[(size_t) best] = (int64_t) (x0 + (size_t) e);
        slot_used_[(size_t) best]  = calls_;
        where_[x0 + (size_t) e]    = best;
    }
    run_copies(jobs, threads_, &direct_reads_, &direct_bytes_);
    for (size_t ti = 0; ti < tabs_.size(); ++ti) {
        if (dirty[ti]) {
            write_table(l, tabs_[ti]);
        }
    }
}

const uint8_t * q4_expert_tiers::expert(const void * t, int64_t e) const {
    const auto it = by_table_.find(t);
    if (it == by_table_.end() || e < 0 || (uint64_t) e >= n_expert_) {
        throw error("q4_expert_tiers: not an expert table of these tiers, or expert " + std::to_string(e));
    }
    const uint8_t * p = tabs_[it->second].addr[(size_t) e];
    if (p == nullptr) {
        throw error("q4_expert_tiers: expert " + std::to_string(e) + " of layer " +
                    std::to_string(tabs_[it->second].layer) + " has no device address (not prepared)");
    }
    return p;
}

bool q4_expert_tiers::can_promote() const {
    if (n_expert_ == 0 || tabs_.empty()) {
        return false;
    }
    const uint32_t nl = std::min(n_planned_, plan_.n_layer);
    for (uint32_t il = 0; il < nl; ++il) {
        if (layer_tabs_[il].empty()) {
            continue;
        }
        bool has_v = false, has_o = false;
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const q4w_tier tr = tier_[(size_t) il * n_expert_ + e];
            if (tr == q4w_tier::vram) {
                has_v = true;
            } else {
                has_o = true;
            }
        }
        if (has_v && has_o) {
            return true;
        }
    }
    return false;
}

size_t q4_expert_tiers::promote(const q4_launch & l, const std::vector<uint32_t> * dev_delta, int32_t max_swaps,
                                const std::vector<std::vector<int8_t>> * helper_of,
                                std::vector<swap_record> * out_swaps) {
    if (out_swaps != nullptr) {
        out_swaps->clear();
    }
    if (max_swaps <= 0 || n_expert_ == 0 || tabs_.empty()) {
        return 0;
    }
    const size_t n_all = (size_t) n_planned_ * n_expert_;
    for (size_t x = 0; x < n_all; ++x) {
        const uint64_t dh = counts_[x] >= prev_host_counts_[x] ? counts_[x] - prev_host_counts_[x] : 0;
        prev_host_counts_[x] = counts_[x];
        const uint64_t dd    = (dev_delta != nullptr && x < dev_delta->size()) ? (*dev_delta)[x] : 0;
        heat_[x]             = heat_[x] * 0.85f + (float) (dh + dd);
    }

    struct cand_t {
        float    gain;
        uint32_t il;
        uint32_t hot_e;
        uint32_t cold_e;
    };
    std::vector<cand_t> cands;
    const uint32_t      nl = std::min(n_planned_, plan_.n_layer);
    std::vector<std::pair<float, uint32_t>> vram_e, miss_e;
    for (uint32_t il = 0; il < nl; ++il) {
        if (layer_tabs_[il].empty() || layer_bytes_[il] == 0) {
            continue;
        }
        vram_e.clear();
        miss_e.clear();
        const size_t x0 = (size_t) il * n_expert_;
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const q4w_tier tr = tier_[x0 + e];
            if (tr == q4w_tier::vram) {
                vram_e.emplace_back(heat_[x0 + e], e);
            } else {
                if (helper_of != nullptr && il < helper_of->size() && e < (*helper_of)[il].size() &&
                    (*helper_of)[il][e] >= 0) {
                    continue;  // already resides in helper GPU VRAM
                }
                if (heat_[x0 + e] >= 1.0f) {
                    miss_e.emplace_back(heat_[x0 + e], e);
                }
            }
        }
        if (vram_e.empty() || miss_e.empty()) {
            continue;
        }
        std::sort(vram_e.begin(), vram_e.end(), [](const auto & a, const auto & b) {
            return a.first < b.first || (a.first == b.first && a.second > b.second);
        });
        std::sort(miss_e.begin(), miss_e.end(), [](const auto & a, const auto & b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        const size_t np = std::min(vram_e.size(), miss_e.size());
        for (size_t k = 0; k < np; ++k) {
            const float hh = miss_e[k].first;
            const float hc = vram_e[k].first;
            if ((hc <= 0.0f && hh >= 1.0f) || (hh >= 1.5f && hh >= hc * 1.25f + 1.5f)) {
                cands.push_back({hh - hc, il, miss_e[k].second, vram_e[k].second});
            } else {
                break;
            }
        }
    }
    if (cands.empty()) {
        return 0;
    }
    std::sort(cands.begin(), cands.end(), [](const cand_t & a, const cand_t & b) {
        return a.gain > b.gain || (a.gain == b.gain && (a.il < b.il || (a.il == b.il && a.hot_e < b.hot_e)));
    });
    if ((int32_t) cands.size() > max_swaps) {
        cands.resize((size_t) max_swaps);
    }

    // Reuse pre-allocated pinned promo_stage_ whenever it fits at least one expert (loop wraps cleanly on overflow).
    uint64_t sum_stage = 0, max_stage = 0;
    for (const cand_t & c : cands) {
        sum_stage += layer_bytes_[c.il];
        max_stage = std::max(max_stage, layer_bytes_[c.il]);
    }
    if (promo_stage_ == nullptr || max_stage > promo_stage_bytes_) {
        const uint64_t need_stage = std::max(max_stage, std::min<uint64_t>(sum_stage, 24ull << 20));
        if (promo_stage_ != nullptr) {
            ops_.release(0, promo_stage_, q4_mem::host_pinned);
            promo_stage_       = nullptr;
            promo_stage_bytes_ = 0;
        }
        promo_stage_       = static_cast<uint8_t *>(ops_.alloc(0, (size_t) need_stage, q4_mem::host_pinned));
        promo_stage_bytes_ = need_stage;
    }

    ops_.sync(l);  // wait for in-flight compute before mutating VRAM/RAM slots
    std::vector<uint8_t>  dirty(tabs_.size(), 0);
    std::vector<copy_job> backfill;
    size_t                done      = 0;
    uint64_t              stage_off = 0;
    auto                  flush_backfill = [&]() {
        if (!backfill.empty()) {
            ops_.sync(l);
            run_copies(backfill, threads_);
            backfill.clear();
        }
    };
    for (const cand_t & c : cands) {
        const size_t   x0       = (size_t) c.il * n_expert_;
        const size_t   hot_x    = x0 + c.hot_e;
        const size_t   cold_x   = x0 + c.cold_e;
        const q4w_tier hot_tier = tier_[hot_x];
        if (hot_tier == q4w_tier::vram || tier_[cold_x] != q4w_tier::vram) {
            continue;
        }
        const uint64_t lb = layer_bytes_[c.il];
        if (stage_off + lb > promo_stage_bytes_) {
            flush_backfill();
            ops_.sync(l);  // finish in-flight H2D/D2H DMAs before wrapping promo_stage_
            stage_off = 0;
        }
        uint8_t * slot_stg = promo_stage_ + stage_off;
        stage_off += lb;
        // RAM<->VRAM swap: D2H resident cold_e from VRAM -> pinned promo_stage_, then H2D hot_e directly from its
        // pinned RAM slot -> VRAM (zero disk/mmap page faults!), followed by parallel RAM->RAM backfill after sync.
        for (size_t ti : layer_tabs_[c.il]) {
            table &   tb        = tabs_[ti];
            uint8_t * vram_slot = const_cast<uint8_t *>(tb.addr[c.cold_e]);
            uint8_t * stg       = slot_stg + tb.off;
            if (hot_tier == q4w_tier::ram && tb.addr[c.hot_e] != nullptr) {
                uint8_t * ram_slot = const_cast<uint8_t *>(tb.addr[c.hot_e]);
                ops_.copy(l, stg, vram_slot, (size_t) tb.eb);       // D2H: save cold_e from VRAM
                ops_.copy(l, vram_slot, ram_slot, (size_t) tb.eb);  // H2D: promote hot_e directly from pinned RAM
                copy_job bj;
                bj.dst = ram_slot;
                bj.src = stg;
                bj.n   = tb.eb;
                backfill.push_back(bj);
                tb.addr[c.hot_e]  = vram_slot;
                tb.addr[c.cold_e] = ram_slot;
            } else {
                bool read_ok = false;
                if (!direct_files_.empty() && plan_.m != nullptr) {
                    uint32_t part_idx = 0;
                    uint64_t file_off = 0;
                    if (plan_.m->file().locate_expert(*tb.t->t, (uint64_t) c.hot_e, tb.eb, part_idx, file_off) &&
                        part_idx < direct_files_.size() && direct_files_[part_idx] != nullptr) {
                        const size_t got = direct_files_[part_idx]->read(stg, (size_t) tb.eb, file_off);
                        if (got == (size_t) tb.eb) {
                            ++direct_reads_;
                            direct_bytes_ += tb.eb;
                            read_ok = true;
                        }
                    }
                }
                if (!read_ok) {
                    std::memcpy(stg, tb.t->t->data + (uint64_t) c.hot_e * tb.eb, (size_t) tb.eb);
                }
                ops_.copy(l, vram_slot, stg, (size_t) tb.eb);
                tb.addr[c.hot_e]  = vram_slot;
                tb.addr[c.cold_e] = nullptr;
            }
            dirty[ti] = 1;
        }
        if (hot_tier == q4w_tier::file && where_[hot_x] >= 0) {
            slot_owner_[(size_t) where_[hot_x]] = -1;
            where_[hot_x]                       = -1;
        }
        tier_[hot_x]  = q4w_tier::vram;
        tier_[cold_x] = hot_tier;
        heat_[hot_x] += 1.0f;  // hysteresis cushion against immediate re-eviction
        for (q4w_views * v : {&plan_.host, &plan_.dev}) {
            if (c.il < v->layers.size()) {
                auto & et = v->layers[c.il].expert_tier;
                if (c.hot_e < et.size()) et[c.hot_e] = q4w_tier::vram;
                if (c.cold_e < et.size()) et[c.cold_e] = hot_tier;
            }
        }
        if (out_swaps != nullptr) {
            out_swaps->push_back({(int32_t) c.il, (int32_t) c.hot_e, (int32_t) c.cold_e, hot_tier});
        }
        ++done;
    }
    flush_backfill();
    for (size_t ti = 0; ti < tabs_.size(); ++ti) {
        if (dirty[ti]) {
            write_table(l, tabs_[ti]);
        }
    }
    if (done > 0) {
        ops_.sync(l);
    }
    return done;
}
