// Project Maya - qwen4moe
//
// In-place GPU runtime auto-calibration (q4_gpu_cal.h).

#include "q4_gpu_cal.h"

#include "q4_cal.h"
#include "q4_threads.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ostream>
#include <string>
#include <vector>

namespace q4 {

namespace {

using clk = std::chrono::steady_clock;

double secs_since(clk::time_point a) {
    return std::chrono::duration<double>(clk::now() - a).count();
}

std::string fmt(const char * f, double v) {
    char b[64];
    std::snprintf(b, sizeof b, f, v);
    return b;
}

int32_t greedy_token(const std::vector<float> & row, uint32_t n_vocab) {
    if (row.empty()) {
        return 0;
    }
    const size_t n = std::min<size_t>(row.size(), (size_t) n_vocab);
    int32_t      best = 0;
    float        hi   = row[0];
    for (size_t i = 1; i < n; ++i) {
        if (row[i] > hi) {
            hi   = row[i];
            best = (int32_t) i;
        }
    }
    return best;
}

uint64_t file_experts_of(const backend_info & bi) {
    const uint64_t vr = bi.experts_vram + bi.experts_ram;
    return bi.experts_total > vr ? (bi.experts_total - vr) : 0;
}

}  // namespace

std::string gpu_cal_device_key(const q4_dev_ops & ops) {
    const int                n = ops.n_devices();
    std::vector<std::string> labels;
    labels.reserve((size_t) std::max(0, n));
    for (int d = 0; d < n; ++d) {
        const q4_dev_info di = ops.info(d);
        std::string       s  = di.name;
        if (di.mem_total > 0) {
            const long long gib = std::max<long long>(1, std::llround((double) di.mem_total / (double) (1ull << 30)));
            if (!s.empty()) {
                s += " ";
            }
            s += std::to_string(gib) + "GiB";
        }
        if (!di.arch.empty()) {
            if (!s.empty()) {
                s += " ";
            }
            s += di.arch;
        }
        if (!s.empty()) {
            labels.push_back(std::move(s));
        }
    }
    return cal_gpu_desc(labels);
}

bool gpu_lane_cal_read(const std::string & path, const std::string & model_key, const std::string & backend_name,
                       const std::string & engine, const std::string & host_gpu, const std::string & host_driver,
                       const backend_info & bi, gpu_lane_cal_result & out, std::string * warn) {
    cal_record rec;
    if (!cal_get(path, "gpu_lane", model_key, backend_name, engine, rec, warn, host_gpu, host_driver)) {
        return false;
    }
    int64_t enabled = -1, threads = 0, rec_tp = 1, rec_vram = 0, rec_file = 0;
    if (!rec.integer("enabled", enabled) || (enabled != 0 && enabled != 1)) {
        if (warn) {
            *warn = "a gpu_lane record of " + path + " has an unusable enabled field";
        }
        return false;
    }
    if (!rec.integer("threads", threads) || threads < 0 || threads > 4096) {
        threads = 0;
    }
    if (rec.integer("tp", rec_tp) && rec_tp != std::max(1, (int) bi.tp)) {
        return false;
    }
    const uint64_t cur_file = file_experts_of(bi);
    if (rec.integer("file_experts", rec_file) && ((rec_file > 0) != (cur_file > 0))) {
        return false;
    }
    if (rec.integer("vram_experts", rec_vram) && rec_vram > 0) {
        const double diff = std::fabs((double) bi.experts_vram - (double) rec_vram);
        if (diff > 0.20 * (double) rec_vram) {
            return false;
        }
    }

    out            = gpu_lane_cal_result{};
    out.applied    = true;
    out.from_cache = true;
    out.enabled    = enabled != 0;
    out.threads    = out.enabled ? (int) threads : 0;
    rec.number("tok_s", out.tok_s);
    rec.number("off_tok_s", out.off_tok_s);
    rec.number("on_tok_s", out.on_tok_s);
    return true;
}

bool gpu_lane_cal_write(const std::string & path, const std::string & model_key, const std::string & backend_name,
                        const std::string & engine, const std::string & host_gpu, const std::string & host_driver,
                        const backend_info & bi, const gpu_lane_cal_result & res, std::string * warn) {
    cal_record r;
    r.kind = "gpu_lane";
    r.set("model", model_key);
    r.set("backend", backend_name);
    r.set("engine", engine);
    r.set("enabled", res.enabled ? "1" : "0");
    r.set("threads", std::to_string(res.enabled ? res.threads : 0));
    r.set("tok_s", fmt("%.2f", res.tok_s));
    r.set("off_tok_s", fmt("%.2f", res.off_tok_s));
    r.set("on_tok_s", fmt("%.2f", res.on_tok_s));
    r.set("vram_experts", std::to_string((unsigned long long) bi.experts_vram));
    r.set("ram_experts", std::to_string((unsigned long long) bi.experts_ram));
    r.set("file_experts", std::to_string((unsigned long long) file_experts_of(bi)));
    r.set("tp", std::to_string(std::max(1, (int) bi.tp)));
    return cal_put(path, r, warn, host_gpu, host_driver);
}

gpu_lane_cal_result calibrate_gpu_lane(backend & be, const gpu_lane_cal_request & rq, std::ostream & log) {
    gpu_lane_cal_result res;
    if (!be.cpu_lane_tunable()) {
        return res;
    }
    const backend_info bi0 = be.info();
    std::string        warn;
    if (!rq.cal_file.empty() && !rq.remeasure) {
        gpu_lane_cal_result cached;
        if (gpu_lane_cal_read(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, rq.host_gpu, rq.host_driver, bi0,
                              cached, &warn)) {
            const int th = cached.enabled ? (rq.forced_threads > 0 ? rq.forced_threads : cached.threads) : 0;
            be.set_cpu_lane(cached.enabled, th);
            cached.threads = cached.enabled ? be.info().n_threads : 0;
            cached.why     = "measured on this PC before (" + rq.cal_file + ")";
            log << "maya-qwen4moe: gpu_lane: "
                << (cached.enabled ? ("on (" + std::to_string(cached.threads) + " threads)") : std::string("off"))
                << " - " << cached.why << '\n';
            log.flush();
            return cached;
        }
        if (!warn.empty()) {
            log << "maya-qwen4moe: WARNING - " << warn << '\n';
        }
    }
    if (!rq.allow_measure) {
        return res;
    }

    // Build candidate thread counts: always benchmark `off` first, then 1-3 physical-core thread counts.
    struct cand {
        bool   on      = false;
        int    threads = 0;
        double tok_s   = 0.0;
    };
    std::vector<cand> cs;
    cs.push_back({false, 0, 0.0});
    if (rq.forced_threads > 0) {
        cs.push_back({true, rq.forced_threads, 0.0});
    } else {
        const int phys = std::max(1, physical_core_count());
        auto      add  = [&](int t) {
            t = std::max(2, std::min(t, phys));
            for (const cand & x : cs) {
                if (x.on && x.threads == t) {
                    return;
                }
            }
            cs.push_back({true, t, 0.0});
        };
        if (phys >= 2) {
            if (phys <= 6) {
                add(phys > 2 ? phys - 1 : phys);
            } else if (phys <= 16) {
                add(phys / 2);
                add(phys - 2);
            } else {
                add(8);
                add(12);
                add(std::min(20, phys - 2));
            }
        }
    }
    if (cs.size() < 2) {
        return res;
    }

    const uint32_t n_vocab = bi0.n_vocab;
    if (n_vocab == 0 || bi0.n_ctx < 20) {
        return res;
    }

    // Construct a short valid prompt that fits comfortably alongside warmup + benchmark decode tokens.
    const int64_t n_bench = std::max<int64_t>(4, std::min<int64_t>(rq.bench_tokens, bi0.n_ctx - 12));
    const size_t  max_p   = (size_t) std::max<int64_t>(4, std::min<int64_t>(24, bi0.n_ctx - n_bench - 8));
    std::vector<int32_t> prompt;
    for (int32_t id : rq.prompt) {
        if (id >= 0 && (uint32_t) id < n_vocab) {
            prompt.push_back(id);
            if (prompt.size() >= max_p) {
                break;
            }
        }
    }
    if (prompt.size() < 4) {
        prompt.clear();
        const size_t n_syn = std::min<size_t>(16, max_p);
        for (size_t i = 0; i < n_syn; ++i) {
            if (n_vocab > 96) {
                const uint32_t span = std::min<uint32_t>(n_vocab - 64, 1024);
                prompt.push_back((int32_t) (32u + (uint32_t) ((17u * i + 5u) % span)));
            } else {
                prompt.push_back((int32_t) (i % n_vocab));
            }
        }
    }

    const bool init_on      = bi0.cpu_lane;
    const int  init_threads = bi0.n_threads;
    const auto t_all        = clk::now();
    int32_t    seq          = -1;
    int32_t    rp_id        = -1;
    auto       cleanup      = [&]() {
        if (rp_id >= 0) {
            try {
                be.rp_free(rp_id);
            } catch (...) {
            }
            rp_id = -1;
        }
        if (seq >= 0) {
            try {
                be.seq_free(seq);
            } catch (...) {
            }
            seq = -1;
        }
    };

    try {
        seq = be.seq_new();
        std::vector<float> row;
        append_options     ao;
        ao.logits     = logits_mode::last;
        ao.logits_out = &row;
        seq_input pin;
        pin.n      = (int64_t) prompt.size();
        pin.tokens = prompt.data();
        be.append(seq, pin, ao);

        // Warm up GPU kernels / page caches before taking the shared restore point so every candidate decodes the
        // exact same token trajectory and hits the exact same routed experts.
        int32_t tok = greedy_token(row, n_vocab);
        for (int w = 0; w < 3; ++w) {
            seq_input one;
            one.n      = 1;
            one.tokens = &tok;
            be.append(seq, one, ao);
            tok = greedy_token(row, n_vocab);
        }
        const restore_point rp       = be.rp_take(seq);
        rp_id                        = rp.id;
        const int32_t base_tok       = tok;

        // Pre-warm the expert hot-cache across the exact benchmark trajectory once before timing any candidate so the
        // first candidate (`off`) does not pay cold-start expert swaps and hand a warmed VRAM cache to later `on` runs.
        {
            be.set_cpu_lane(false, 0);
            int32_t cur = base_tok;
            for (int64_t w = 0; w < n_bench + 3; ++w) {
                seq_input one;
                one.n      = 1;
                one.tokens = &cur;
                be.append(seq, one, ao);
                cur = greedy_token(row, n_vocab);
            }
        }

        for (cand & c : cs) {
            be.seq_restore(seq, rp_id);
            be.set_cpu_lane(c.on, c.on ? c.threads : 0);
            int32_t cur = base_tok;
            // Warm up the candidate's thread pool / staging buffers / CUDA graph capture before timing.
            for (int w = 0; w < 3; ++w) {
                seq_input one;
                one.n      = 1;
                one.tokens = &cur;
                be.append(seq, one, ao);
                cur = greedy_token(row, n_vocab);
            }
            const auto t0   = clk::now();
            int64_t    done = 0;
            for (; done < n_bench; ++done) {
                seq_input one;
                one.n      = 1;
                one.tokens = &cur;
                be.append(seq, one, ao);
                cur = greedy_token(row, n_vocab);
                if (done + 1 >= 4 && secs_since(t0) >= rq.per_cand_budget_s) {
                    ++done;
                    break;
                }
            }
            const double dt = secs_since(t0);
            c.tok_s         = dt > 0.0 ? (double) done / dt : 0.0;
        }
        cleanup();
    } catch (const std::exception & e) {
        cleanup();
        be.set_cpu_lane(init_on, init_on ? init_threads : 0);
        log << "maya-qwen4moe: WARNING - gpu_lane calibration failed: " << e.what() << '\n';
        return res;
    }

    size_t best_on = 1;
    for (size_t i = 2; i < cs.size(); ++i) {
        if (cs[i].tok_s > cs[best_on].tok_s) {
            best_on = i;
        }
    }
    const double off_rate = cs[0].tok_s;
    const double on_rate  = cs[best_on].tok_s;
    // When >= 67% of experts fit in VRAM (>90% runtime hit), `off` runs whole-step CUDA graphs without 40-layer host
    // syncs (a big win on MTP verify); require a clear >12% T=1 margin before enabling cpu_lane automatically.
    const double win_mult = (bi0.experts_vram >= bi0.experts_ram * 2) ? 1.12 : 1.03;
    const bool   win_on   = on_rate > off_rate * win_mult;
    const int    win_th   = win_on ? cs[best_on].threads : 0;

    be.set_cpu_lane(win_on, win_th);

    res.applied   = true;
    res.measured  = true;
    res.enabled   = win_on;
    res.threads   = win_on ? be.info().n_threads : 0;
    res.tok_s     = win_on ? on_rate : off_rate;
    res.off_tok_s = off_rate;
    res.on_tok_s  = on_rate;

    std::string detail;
    for (const cand & c : cs) {
        if (!detail.empty()) {
            detail += ", ";
        }
        if (c.on) {
            detail += "on@" + std::to_string(c.threads) + "t " + fmt("%.2f", c.tok_s) + " tok/s";
        } else {
            detail += "off " + fmt("%.2f", c.tok_s) + " tok/s";
        }
    }
    res.why = "measured " + detail;
    log << "maya-qwen4moe: measured this PC once in " << fmt("%.1f", secs_since(t_all)) << " s: gpu_lane - "
        << (res.enabled ? ("on (" + std::to_string(res.threads) + " threads)") : std::string("off")) << " (" << detail
        << ")\n";
    log.flush();

    if (!rq.cal_file.empty()) {
        std::string werr;
        if (!gpu_lane_cal_write(rq.cal_file, rq.model_key, rq.backend_name, rq.engine, rq.host_gpu, rq.host_driver,
                                be.info(), res, &werr)) {
            log << "maya-qwen4moe: WARNING - " << werr << '\n';
        }
    }
    return res;
}

}  // namespace q4
