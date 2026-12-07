// Project Maya - qwen4moe
//
// q4_dev_tiers.cpp - the memory side of the GPU backend: the device budget, the KV pages' place, the routed experts'
// hot order and their RAM and drive tiers (see q4_dev_tiers.h).

#include "q4_dev_tiers.h"

#include "q4_threads.h"

#include <algorithm>
#include <atomic>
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

// copies (dst, src, n) with up to `threads` threads
struct copy_job {
    uint8_t *       dst;
    const uint8_t * src;
    uint64_t        n;
};

void run_copies(const std::vector<copy_job> & jobs, int threads) {
    uint64_t total = 0;
    for (const copy_job & j : jobs) {
        total += j.n;
    }
    const int nt = (int) std::min<uint64_t>((uint64_t) std::max(threads, 1), std::max<uint64_t>(total >> 23, 1));
    if (nt <= 1 || jobs.size() < 2) {
        for (const copy_job & j : jobs) {
            std::memcpy(j.dst, j.src, (size_t) j.n);
        }
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) {
        th.emplace_back([&jobs, t, nt]() {
            for (size_t i = (size_t) t; i < jobs.size(); i += (size_t) nt) {
                std::memcpy(jobs[i].dst, jobs[i].src, (size_t) jobs[i].n);
            }
        });
    }
    for (std::thread & x : th) {
        x.join();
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
    k.kv_more          = env_int("MAYA_Q4_KV_MORE", 0, 1, 0) == 1;
    k.expert_tables    = env_int("MAYA_Q4_GPU_EXPERT_TABLES", 0, 1, 0) == 1;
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

std::vector<uint32_t> q4_expert_hot_order(const std::string & path, uint32_t n_planned, uint32_t n_expert) {
    std::vector<uint32_t> order;
    if (path.empty() || n_expert == 0) {
        return order;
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
    // index order (expert-major), then a stable sort by count
    for (uint32_t x = 0; x < n_expert; ++x) {
        for (uint32_t l = 0; l < n_planned; ++l) {
            order.push_back(l * n_expert + x);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&cnt](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
    return order;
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

    // pass 1: every expert in VRAM; what the weights take besides the routed experts, and the experts as slots (on
    // the layers' device: expert parallel's further devices come in pass 2)
    const std::vector<uint64_t> ep_budget = wo.ep_budget;
    const int                   tp        = wo.tp;  // (tensor parallel needs pass 2's devices)
    wo.ep_budget.clear();
    wo.tp = 1;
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
            uint64_t       t_slots = 0, t_exact = 0;
            for (uint64_t x = 0; x < ne; ++x) {
                const uint64_t xb = t.expert_size(x);
                t_exact += xb;
                t_slots += rup(xb, k_al);
            }
            whole += t.slots ? t_slots + rup(8 * ne, k_al) : rup(t.bytes, k_al);
            slots += t_slots;
            exact += t_exact;
            tabs += rup(8 * ne, k_al) + k_al;
        }
    }
    const uint64_t w_fixed = sub0(total, whole) + tabs;  // (`whole`: the expert tensors' part of `total`)
    const uint64_t w_all   = total;

    // the KV pages: in VRAM below a 64K context; from 64K up in RAM when VRAM is short of every expert
    const uint64_t room_kv = sub0(s.usable, need.fixed + need.kraw + need.kv);
    if (k.kv_ram >= 0) {
        s.kv_ram = k.kv_ram == 1 && need.kv > 0;
    } else {
        s.kv_ram = need.n_ctx >= 65536 && need.kv > 0 && room_kv < w_all &&
                   need.kv <= pin_left(need.fixed + std::min(sub0(s.usable, need.fixed), w_all)) / 2;
    }
    if (k.kv_stream == 1 && need.kv_window > 0 && need.kv > need.kv_window) {
        s.kv_ram = true;  // streaming asked for: the pages in RAM, the window in VRAM
    }
    if (k.kv_more && k.kv_stream < 0 && k.kv_ram < 0 && !s.kv_ram && need.kv_window > 0 &&
        need.kv > need.kv_window && room_kv < w_all &&
        need.kv <= pin_left(need.fixed + std::min(sub0(s.usable, need.fixed), w_all)) / 2) {
        s.kv_ram = true;  // the pages fit, the experts do not: the window in VRAM, the rest of the room to experts
    }
    s.kv_stream = s.kv_ram && k.kv_stream != 0 && need.kv_window > 0 && need.kv_window < need.kv;
    s.kraw_host = s.kv_stream && need.kraw > 0 &&
                  need.kv + need.kraw <= pin_left(need.fixed + std::min(sub0(s.usable, need.fixed), w_all)) / 2;
    const uint64_t dev_other =
        need.fixed + (s.kraw_host ? 0 : need.kraw) + (s.kv_ram ? (s.kv_stream ? need.kv_window : 0) : need.kv);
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
    if (s.kv_stream) {
        s.notes.push_back("KV streaming: every sequence's newest pages in VRAM (" + mib(need.kv_window) +
                          "), the older in RAM (" + mib(need.kv) + " pinned, read in place by the GPU)");
    } else if (s.kv_ram) {
        s.notes.push_back("KV pages in RAM: " + mib(need.kv) + " (pinned, read in place by the GPU)");
    }
    if (budget >= w_all && k.experts_vram_pct < 0 && ep_budget.empty() && tp <= 1) {  // every expert in VRAM
        s.budget      = UINT64_MAX;
        s.ram_experts = 0;
        plan          = std::move(p1);
        return s;
    }

    // pass 2: the experts in hot order within the budget; the RAM tier within the pin budget, less the drive tier's
    // ring when experts are left to the drive (q4_expert_tiers pins the ring before the RAM tier can be short of it)
    try {  // (a profile of another shape - the MTP block planned or not, another model - is left out, with a note)
        wo.hot = q4_expert_hot_order(k.profile, p1.n_planned, m.hp().n_expert);
    } catch (const std::exception & e) {
        wo.hot.clear();
        s.notes.push_back(std::string("the expert profile is not used: ") + e.what());
    }
    p1     = q4w_plan();
    s.hot  = wo.hot;
    wo.budget.assign(1, budget);
    wo.ep_budget     = ep_budget;
    wo.tp            = tp;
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
    uint64_t ram = sub0(s.pin_budget, (s.kv_ram ? need.kv : 0) + (s.kraw_host ? need.kraw : 0));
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
                                 int n_threads, uint64_t pin_cap, int direct_io)
    : ops_(ops), plan_(plan), pin_cap_(pin_cap), direct_io_mode_(direct_io) {
    try {
        build(T_cap, hot, n_threads, direct_io);
    } catch (...) {
        release_all();  // no destructor runs for a constructor that throws
        throw;
    }
}

void q4_expert_tiers::open_direct_files(bool open_for_ram) {
    int mode = direct_io_mode_;
    if (const char * ev = std::getenv("MAYA_Q4_DIRECT_IO")) {
        const std::string sv(ev);
        if (sv == "0" || sv == "off" || sv == "false") {
            mode = 0;
        } else if (sv == "1" || sv == "on" || sv == "true") {
            mode = 1;
        } else if (sv == "auto") {
            mode = -1;
        }
    }
    if (mode == 0 || plan_.m == nullptr) {
        return;
    }
    if (mode < 0 && ring_slots_ == 0 && !open_for_ram) {
        return;
    }
    const q4::gguf_model_file & mf = plan_.m->file();
    if (mf.n_parts() == 0 || mf.is_exl3()) {
        return;
    }
    dfiles_.resize(mf.n_parts());
    q4::os::direct_options dop;
    dop.direct = true;
    dop.hint   = q4::os::access_hint::random;
    size_t n_direct = 0;
    for (size_t p = 0; p < mf.n_parts(); ++p) {
        const std::string & path = mf.part_path(p);
        if (path.empty()) {
            continue;
        }
        try {
            dfiles_[p].reset(new q4::os::direct_file(path, dop));
            if (dfiles_[p]->direct()) {
                ++n_direct;
            } else if (direct_note_.empty() && !dfiles_[p]->fallback_reason().empty()) {
                direct_note_ = dfiles_[p]->fallback_reason();
            }
        } catch (const std::exception & ex) {
            if (direct_note_.empty()) {
                direct_note_ = ex.what();
            }
            dfiles_[p].reset();
        }
    }
    direct_active_ = n_direct > 0;
    if (!direct_active_) {
        // Keep handles closed when O_DIRECT was refused (mmap memcpy stays zero-copy against page cache).
        dfiles_.clear();
        return;
    }
    const int n_io = std::max(1, std::min(8, threads_));
    if (n_io > 1) {
        io_pool_.reset(new q4::thread_pool(n_io, q4::numa::mode::off));
    }
    io_bounce_.resize((size_t) n_io);
}

q4_expert_tiers::read_job q4_expert_tiers::make_read_job(uint8_t * dst, const table & tb, size_t e) const {
    read_job j;
    j.dst = dst;
    j.src = tb.t->expert_src(e);
    j.n   = tb.t->expert_size(e);
    // Experts from a separate external MTP file live in model::mtp_file(), not model::file()'s parts.
    if (tb.layer >= (int) plan_.n_layer && plan_.m != nullptr && plan_.m->mtp_file() != nullptr) {
        return j;
    }
    uint32_t part = 0;
    uint64_t foff = UINT64_MAX;
    uint64_t fsz  = 0;
    if (direct_active_ && tb.t->expert_file_loc(e, part, foff, fsz) && fsz == j.n && part < dfiles_.size() &&
        dfiles_[part] && dfiles_[part]->direct()) {
        j.part     = part;
        j.file_off = foff;
    }
    return j;
}

void q4_expert_tiers::run_reads(const std::vector<read_job> & jobs) {
    if (jobs.empty()) {
        return;
    }
    bool any_direct = false;
    for (const read_job & j : jobs) {
        if (j.file_off != UINT64_MAX) {
            any_direct = true;
            break;
        }
    }
    if (!any_direct) {
        std::vector<copy_job> cj;
        cj.reserve(jobs.size());
        for (const read_job & j : jobs) {
            cj.push_back({j.dst, j.src, j.n});
        }
        run_copies(cj, threads_);
        return;
    }
    std::atomic<uint64_t> n_dir{0}, b_dir{0};
    auto exec_one = [&](size_t wslot, const read_job & j) {
        if (j.file_off == UINT64_MAX || j.part >= dfiles_.size() || !dfiles_[j.part]) {
            std::memcpy(j.dst, j.src, (size_t) j.n);
            return;
        }
        q4::os::direct_file & df    = *dfiles_[j.part];
        const size_t          align = std::max<size_t>(4096u, df.alignment());
        uint64_t              woff  = 0;
        size_t                wlen  = 0;
        q4::os::direct_file::window(j.file_off, (size_t) j.n, align, woff, wlen);
        // Clamp window read length to the file size if the last sector extends past EOF; direct_file::read handles
        // aligned tail reads safely against EOF while reading straight into our page-aligned host_buffer.
        q4::os::host_buffer & buf = io_bounce_[wslot];
        if (buf.size() < wlen) {
            q4::os::host_alloc_options ha;
            ha.check_commit = false;
            buf             = q4::os::host_buffer(wlen, ha);
        }
        const size_t got = df.read(buf.data(), wlen, woff);
        const size_t lead = (size_t) (j.file_off - woff);
        if (got < lead + (size_t) j.n) {
            throw error("q4_expert_tiers: short Direct I/O read from " + df.path());
        }
        std::memcpy(j.dst, static_cast<const uint8_t *>(buf.data()) + lead, (size_t) j.n);
        n_dir.fetch_add(1, std::memory_order_relaxed);
        b_dir.fetch_add(j.n, std::memory_order_relaxed);
    };
    const size_t n_workers = io_pool_ ? (size_t) io_pool_->size() : 1u;
    if (n_workers <= 1 || jobs.size() <= 1) {
        for (const read_job & j : jobs) {
            exec_one(0, j);
        }
    } else {
        const size_t nw = std::min(n_workers, jobs.size());
        io_pool_->parallel_for((int64_t) nw, [&](int64_t a, int64_t b) {
            for (int64_t w = a; w < b; ++w) {
                for (size_t i = (size_t) w; i < jobs.size(); i += nw) {
                    exec_one((size_t) w, jobs[i]);
                }
            }
        }, 1);
    }
    direct_reads_ += n_dir.load(std::memory_order_relaxed);
    direct_bytes_ += b_dir.load(std::memory_order_relaxed);
}

void q4_expert_tiers::build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads, int direct_io) {
    direct_io_mode_        = direct_io;
    q4w_plan &          plan = plan_;
    const q4::hparams & hp   = plan.m->hp();
    n_expert_              = hp.n_expert;
    n_planned_             = plan.n_planned;
    threads_               = n_threads > 0 ? n_threads
                                           : (int) std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    const size_t n_all     = (size_t) n_planned_ * n_expert_;
    counts_.assign(n_all, 0);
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
        if (!t.experts || !t.slots || t.kind != q4w_kind::raw || t.dev < 0 || t.layer < 0 || t.dtable == nullptr) {
            continue;
        }
        table tb;
        tb.t      = &t;
        tb.dev    = t.dev;
        tb.layer  = t.layer;
        tb.eb     = t.expert_bytes;
        tb.off    = layer_bytes_[(size_t) t.layer];
        tb.dtable = t.dtable;
        tb.addr.assign(n_expert_, nullptr);
        tb.cap.assign(n_expert_, t.expert_bytes);
        for (size_t x = 0; x < t.expert_ptrs.size() && x < n_expert_; ++x) {
            tb.addr[x] = t.expert_ptrs[x];
            if (t.expert_ptrs[x] != nullptr) {
                tb.cap[x] = t.expert_size(x);
            } else if (tier_[(size_t) t.layer * n_expert_ + x] == q4w_tier::vram) {
                // VRAM expert resident on an EP peer device (dev > 0): no slot on dev 0.
                tb.cap[x] = 0;
            }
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

    // Open Direct I/O handles when drive-tier exists (auto) or explicitly requested (direct_io=on)
    open_direct_files(!placed.empty() && direct_io_mode_ == 1);

    // the RAM tier's copies from the model file (Direct I/O when requested, else mapped file), and its table entries
    std::vector<read_job> jobs;
    jobs.reserve(placed.size() * 2);
    for (const placed_t & p : placed) {
        const uint32_t il = p.x / n_expert_, e = p.x % n_expert_;
        uint8_t *      at = chunks[p.chunk].first + p.off;
        for (size_t ti : layer_tabs_[il]) {
            table & tb = tabs_[ti];
            jobs.push_back(make_read_job(at + tb.off, tb, e));
            tb.addr[e] = at + tb.off;
        }
    }
    for (const auto & c : chunks) {
        ram_bytes_ += c.second;
    }
    run_reads(jobs);
    for (size_t x = 0; x < n_all; ++x) {
        ++n_[(int) tier_[x]];
    }
    sync_tiers_to_plan();
    std::vector<uint8_t> dev_touched;
    for (table & tb : tabs_) {
        write_table(q4_launch{tb.dev, q4_queue_compute}, tb);
        if ((size_t) tb.dev >= dev_touched.size()) {
            dev_touched.resize((size_t) tb.dev + 1u, 0u);
        }
        dev_touched[(size_t) tb.dev] = 1u;
    }
    for (size_t d = 0; d < dev_touched.size(); ++d) {
        if (dev_touched[d]) {
            ops_.sync(q4_launch{(int) d, q4_queue_compute});
        }
    }
}

// the plan says what the tiers hold now
void q4_expert_tiers::sync_tiers_to_plan() {
    for (uint32_t il = 0; il < n_planned_; ++il) {
        for (q4w_views * v : {&plan_.host, &plan_.dev}) {
            if (il < v->layers.size()) {
                q4w_layer & L = v->layers[il];
                for (size_t e = 0; e < L.expert_tier.size() && e < n_expert_; ++e) {
                    const q4w_tier tr = tier_[il * n_expert_ + e];
                    L.expert_tier[e]  = tr;
                    if (e < L.expert_dev.size()) {
                        if (tr != q4w_tier::vram) {
                            L.expert_dev[e] = -1;
                        } else if (L.expert_dev[e] < 0) {
                            L.expert_dev[e] = (int8_t) L.dev;
                        }
                    }
                }
            }
        }
    }
}

int q4_expert_tiers::adapt(const q4_launch & l, int max_swaps, int max_layer, bool cpu_lane_hint) {
    const size_t n_all = (size_t) n_planned_ * n_expert_;
    if (max_swaps <= 0 || tabs_.empty() || n_all == 0) {
        return 0;
    }
    const uint32_t il_lim = (max_layer > 0 && (uint32_t) max_layer < n_planned_) ? (uint32_t) max_layer : n_planned_;
    if (heat_.size() != n_all) {
        heat_.assign(n_all, 0.0f);
        counts_seen_.assign(n_all, 0);
    }
    const uint64_t dv      = routed_[0] - adapt_routed0_[0];
    const uint64_t dr      = routed_[1] - adapt_routed0_[1];
    const uint64_t df      = routed_[2] - adapt_routed0_[2];
    adapt_routed0_[0]      = routed_[0];
    adapt_routed0_[1]      = routed_[1];
    adapt_routed0_[2]      = routed_[2];
    const uint64_t dtot    = dv + dr + df;
    const double   win_hit = dtot > 0 ? (double) dv / (double) dtot : 0.0;
    const bool     has_file = n_[2] > 0;
    // Retain longer Zipf history when running VRAM+RAM only, and apply adaptive hysteresis once VRAM hit rate is high
    // so steady-state decode stops thrashing PCIe swaps while keeping cold-start warmup and drive-tier tests fast.
    const float decay    = (!has_file && n_expert_ >= 32) ? 0.70f : 0.5f;
    float       gain_min = 1.0f;
    int         swap_cap = max_swaps;
    if (!has_file && n_expert_ >= 32 && dtot >= 256) {
        if (cpu_lane_hint) {
            // Hybrid AVX-512 CPU lane overlaps RAM experts with GPU VRAM experts: ramp swaps aggressively during cold
            // warmup so VRAM hit rate reaches 94%+ within the first ~300 tokens, then throttle to <= 4-8 swaps so
            // steady-state async adapt() finishes hidden inside MTP draft_step() with zero wait_adapt() GPU stall.
            if (win_hit >= 0.95) {
                gain_min = 5.0f;
                swap_cap = std::min(max_swaps, 2);
            } else if (win_hit >= 0.93) {
                gain_min = 3.5f;
                swap_cap = std::min(max_swaps, 4);
            } else if (win_hit >= 0.90) {
                gain_min = 2.0f;
                swap_cap = std::min(max_swaps, 8);
            } else if (win_hit >= 0.85) {
                gain_min = 1.5f;
                swap_cap = std::min(max_swaps, 14);
            } else {
                gain_min = 1.0f;
                swap_cap = std::min(max_swaps, 24);
            }
        } else if (win_hit >= 0.94) {
            gain_min = 5.0f;
            swap_cap = std::min(max_swaps, 4);
        } else if (win_hit >= 0.90) {
            gain_min = 3.0f;
            swap_cap = std::min(max_swaps, 16);
        } else if (win_hit >= 0.85) {
            gain_min = 1.8f;
            swap_cap = std::min(max_swaps, 32);
        } else {
            gain_min = 1.0f;
            swap_cap = std::min(max_swaps, 64);
        }
    }
    for (uint32_t il = 0; il < n_planned_; ++il) {
        const auto & ltabs = layer_tabs_[il];
        if (ltabs.empty() || tabs_[ltabs[0]].dev != l.dev) {
            continue;
        }
        const size_t x0 = (size_t) il * n_expert_;
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const size_t x  = x0 + e;
            heat_[x]        = decay * heat_[x] + (float) (counts_[x] - counts_seen_[x]);
            counts_seen_[x] = counts_[x];
        }
    }
    // per layer: its lower tier's hottest against its upper tier's coldest, pair by pair while the gain holds
    struct swap_t {
        float    gain;
        uint32_t il, up, down;  // up: the expert that moves up, down: the one that gives its place
        bool     vram;          // RAM -> VRAM (else drive -> RAM)
    };
    std::vector<swap_t>   cand;
    std::vector<uint32_t> lo, hi;
    std::vector<uint64_t> hi_cap(n_expert_, 0);
    std::vector<uint8_t>  hi_used;
    const size_t          n_tab_max = tabs_.size();
    std::vector<uint64_t> req_sz(n_tab_max, 0);
    for (uint32_t il = 0; il < il_lim; ++il) {
        const auto & ltabs = layer_tabs_[il];
        if (ltabs.empty() || tabs_[ltabs[0]].dev != l.dev) {
            continue;
        }
        const float * h = heat_.data() + (size_t) il * n_expert_;
        for (int pass = 0; pass < 2; ++pass) {  // RAM -> VRAM, drive -> RAM
            if (pass == 1 && !has_file) {
                continue;
            }
            const q4w_tier from = pass == 0 ? q4w_tier::ram : q4w_tier::file;
            const q4w_tier to   = pass == 0 ? q4w_tier::vram : q4w_tier::ram;
            lo.clear();
            hi.clear();
            float hi_min = 1e30f;
            for (uint32_t e = 0; e < n_expert_; ++e) {
                const q4w_tier t = tier_[(size_t) il * n_expert_ + e];
                if (t == from) {
                    if (pass == 0 && tabs_[ltabs[0]].addr[e] == nullptr) {
                        continue;
                    }
                    lo.push_back(e);
                } else if (t == to) {
                    // Only experts with a live dev-0 / pinned slot (addr != nullptr) can be evicted on dev 0;
                    // EP peer-device VRAM experts (dev > 0) have addr == nullptr in dev-0 tables.
                    if (tabs_[ltabs[0]].addr[e] == nullptr) {
                        continue;
                    }
                    hi.push_back(e);
                    if (h[e] < hi_min) {
                        hi_min = h[e];
                    }
                }
            }
            if (lo.empty() || hi.empty()) {
                continue;
            }
            // Prune low-tier experts that cannot possibly beat even the coldest upper-tier expert by gain_min
            size_t lo_keep = 0;
            for (size_t i = 0; i < lo.size(); ++i) {
                if (h[lo[i]] - hi_min > gain_min) {
                    lo[lo_keep++] = lo[i];
                }
            }
            lo.resize(lo_keep);
            if (lo.empty()) {
                continue;
            }
            std::sort(lo.begin(), lo.end(),
                      [h](uint32_t a, uint32_t b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
            const float lo_max = h[lo[0]];
            size_t      hi_keep = 0;
            for (size_t j = 0; j < hi.size(); ++j) {
                if (lo_max - h[hi[j]] > gain_min) {
                    const uint32_t e   = hi[j];
                    uint64_t       sum = 0;
                    for (size_t ti : ltabs) {
                        sum += tabs_[ti].cap[e];
                    }
                    hi_cap[e]     = sum;
                    hi[hi_keep++] = e;
                }
            }
            hi.resize(hi_keep);
            if (hi.empty()) {
                continue;
            }
            std::sort(hi.begin(), hi.end(), [h, &hi_cap](uint32_t a, uint32_t b) {
                if (h[a] != h[b]) {
                    return h[a] < h[b];
                }
                if (hi_cap[a] != hi_cap[b]) {
                    return hi_cap[a] < hi_cap[b];
                }
                return a < b;
            });
            hi_used.assign(hi.size(), 0);
            size_t first_j = 0;
            for (size_t i = 0; i < lo.size(); ++i) {
                while (first_j < hi.size() && hi_used[first_j]) {
                    ++first_j;
                }
                if (first_j >= hi.size() || h[lo[i]] - h[hi[first_j]] <= gain_min) {
                    break;
                }
                for (size_t k = 0; k < ltabs.size(); ++k) {
                    req_sz[k] = tabs_[ltabs[k]].t->expert_size(lo[i]);
                }
                size_t best_j = hi.size();
                for (size_t j = first_j; j < hi.size(); ++j) {
                    if (hi_used[j]) {
                        continue;
                    }
                    if (h[lo[i]] - h[hi[j]] <= gain_min) {
                        break;
                    }
                    bool fits = true;
                    for (size_t k = 0; k < ltabs.size(); ++k) {
                        if (req_sz[k] > tabs_[ltabs[k]].cap[hi[j]]) {
                            fits = false;
                            break;
                        }
                    }
                    if (fits) {
                        best_j = j;
                        break;
                    }
                }
                if (best_j < hi.size()) {
                    hi_used[best_j] = 1;
                    cand.push_back({h[lo[i]] - h[hi[best_j]], il, lo[i], hi[best_j], pass == 0});
                }
            }
        }
    }
    if (cand.empty()) {
        return 0;
    }
    std::stable_sort(cand.begin(), cand.end(), [](const swap_t & a, const swap_t & b) { return a.gain > b.gain; });
    std::vector<uint8_t>  dirty(tabs_.size(), 0), touched(n_all, 0);
    bool                  drained = false;
    std::vector<read_job> jobs;
    int                   made = 0;
    for (const swap_t & s : cand) {
        const size_t xu = (size_t) s.il * n_expert_ + s.up, xd = (size_t) s.il * n_expert_ + s.down;
        if (made >= swap_cap) {
            break;
        }
        if (touched[xu] || touched[xd]) {  // (an expert moves once a call)
            continue;
        }
        bool fits = true;  // up's bytes fit down's place in every tensor of the layer
        for (size_t ti : layer_tabs_[s.il]) {
            const table & tb = tabs_[ti];
            if (tb.addr[s.down] == nullptr || (s.vram && tb.addr[s.up] == nullptr)) {
                fits = false;
                break;
            }
            fits = fits && tb.t->expert_size(s.up) <= tb.cap[s.down] &&
                   (!s.vram || tb.t->expert_size(s.down) <= tb.cap[s.up]);
        }
        if (!fits) {
            continue;
        }
        if (s.vram) {
            // up's pinned bytes and down's VRAM slot exchange: down -> scratch, up -> down's slot, scratch -> up's
            // old place, queued in that order on l. The scratch is device memory: every copy then has the device on
            // one side and keeps the queue's order (a host-to-host copy may run on the host at once)
            if ((size_t) l.dev >= scratch_.size()) {
                scratch_.resize((size_t) l.dev + 1u, nullptr);
            }
            if (scratch_[(size_t) l.dev] == nullptr) {
                uint64_t sb = 0;
                for (uint64_t b : layer_bytes_) {
                    sb = std::max(sb, b);
                }
                try {
                    scratch_[(size_t) l.dev] = static_cast<uint8_t *>(ops_.alloc(l.dev, (size_t) sb, q4_mem::device));
                } catch (const std::exception &) {
                    continue;  // (no device room: the tiers stay as they are)
                }
            }
            uint8_t * sc = scratch_[(size_t) l.dev];
            for (size_t ti : layer_tabs_[s.il]) {
                table &         tb = tabs_[ti];
                const uint8_t * v  = tb.addr[s.down];
                const uint8_t * r  = tb.addr[s.up];
                const uint64_t  nd = tb.t->expert_size(s.down), nu = tb.t->expert_size(s.up);
                ops_.copy(l, sc + tb.off, v, (size_t) nd);
                ops_.copy(l, const_cast<uint8_t *>(v), r, (size_t) nu);
                ops_.copy(l, const_cast<uint8_t *>(r), sc + tb.off, (size_t) nd);
                tb.addr[s.up]   = v;
                tb.addr[s.down] = r;
                std::swap(tb.cap[s.up], tb.cap[s.down]);
                dirty[ti] = 1;
            }
            tier_[xu] = q4w_tier::vram;
            tier_[xd] = q4w_tier::ram;
        } else {
            // down's pinned place takes up's bytes from the mapped file; down goes to the drive
            if (!drained) {
                ops_.sync(l);  // (the work queued before may read the place, or up's ring slot)
                drained = true;
            }
            const int32_t w = where_[xu];
            if (w >= 0) {  // up was in the ring: its slot is free again
                slot_owner_[(size_t) w] = -1;
                where_[xu]              = -1;
            }
            for (size_t ti : layer_tabs_[s.il]) {
                table &   tb = tabs_[ti];
                uint8_t * p  = const_cast<uint8_t *>(tb.addr[s.down]);
                jobs.push_back(make_read_job(p, tb, s.up));
                tb.addr[s.up]   = p;
                tb.addr[s.down] = nullptr;
                tb.cap[s.up]    = tb.cap[s.down];
                tb.cap[s.down]  = tb.eb;
                dirty[ti]       = 1;
            }
            tier_[xu] = q4w_tier::ram;
            tier_[xd] = q4w_tier::file;
        }
        touched[xu] = touched[xd] = 1;
        ++promotions_;
        ++made;
    }
    run_reads(jobs);
    for (size_t ti = 0; ti < tabs_.size(); ++ti) {
        if (dirty[ti]) {
            write_table(l, tabs_[ti]);
        }
    }
    sync_tiers_to_plan();
    return made;
}

q4_expert_tiers::~q4_expert_tiers() {
    if (!profile_out.empty()) {
        try {
            q4_expert_profile_write(profile_out, n_planned_, n_expert_, counts_);
        } catch (...) {
        }
    }
    release_all();
}

void q4_expert_tiers::release_all() noexcept {
    for (size_t d = 0; d < scratch_.size(); ++d) {
        if (scratch_[d] != nullptr) {
            try {
                ops_.release((int) d, scratch_[d], q4_mem::device);
            } catch (...) {
            }
            scratch_[d] = nullptr;
        }
    }
    scratch_.clear();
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

void q4_expert_tiers::ingest_counts(const int32_t * gpu_counts, size_t n) {
    if (gpu_counts == nullptr) {
        return;
    }
    const size_t lim = std::min(n, counts_.size());
    for (size_t x = 0; x < lim; ++x) {
        const int32_t c = gpu_counts[x];
        if (c > 0) {
            counts_[x] += (uint64_t) c;
            routed_[(int) tier_[x]] += (uint64_t) c;
        }
    }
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
        const size_t x = x0 + (size_t) sel[s];
        ++counts_[x];
        ++routed_[(int) tier_[x]];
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
    file_reads_ += (uint64_t) miss.size();
    ops_.sync(l);  // the work queued before may still read the slots about to be reused
    std::vector<uint8_t>  dirty(tabs_.size(), 0);
    std::vector<read_job> jobs;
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
            table & tb = tabs_[ti];
            jobs.push_back(make_read_job(slot + tb.off, tb, (size_t) e));
            tb.addr[(size_t) e] = slot + tb.off;
            dirty[ti]           = 1;
        }
        slot_owner_[(size_t) best] = (int64_t) (x0 + (size_t) e);
        slot_used_[(size_t) best]  = calls_;
        where_[x0 + (size_t) e]    = best;
    }
    run_reads(jobs);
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
