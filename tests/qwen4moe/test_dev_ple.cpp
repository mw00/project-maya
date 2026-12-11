// Project Maya - qwen4moe
//
// Tests for the PLE row cache (src/qwen4moe/q4_dev_ple.h/.cpp; docs/qwen4moe/GPU_DESIGN.md section 4.10):
//   index     q4_row_index (open addressing, backward-shift deletion) against a std::unordered_map under random
//             insert, erase and find sequences, at several capacities
//   cache     the cache against a std::unordered_map model of the pinned rows under random pin, unpin, prefetch and
//             gather sequences on a synthetic table: every pinned row stays resident with the table's bytes, the
//             structure's invariants hold after every operation; two threads at once
//   records   the step records of a 600-input run (tokens with EOS cuts, a picture, more tokens) on q4tiny-full and
//             q4tiny-wide are bit-identical with no cache and the cache at 0, 1, 3, all but one and all rows (read
//             in the background and up front), prefetch on and off, with and without threads; their PLE rows equal
//             the reference's ple_embd bit for bit
//   decode    one-input steps after prefetch_next of four candidates: every row of the step is a hit
//   types     tables of F32, F16, BF16, Q8_0, Q5_1, IQ4_NL, IQ1_S and IQ1_M rows of random bytes (NaN and Inf scales):
//             bit for bit with dequantize_row and the scale at every capacity; the counters add up
//   prefault  q4_ple_prefault reads a flat table and a two-shard FITQ table (rows and scales) of a file that is not
//             in the page cache into it; MAYA_Q4_PLE_PREFAULT=0 reads nothing; stopping a read of 16 GB (sparse) waits
//             for no more than one stretch of it
//   offsets   sparse files the size of the real tables (160,003,584 rows of 128 values in IQ4_NL, Q5_1, Q8_0 and
//             BF16, 11.5 to 41 GB): the rows across every 4 GiB boundary come back through the cache and straight
//             from the mapping
// Usage: test_dev_ple (from the repository root, as ctest runs it). The records and decode parts read the tiny models
// of bench/qwen4moe; make them first, as CI does:
//   python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check tests/qwen4moe/tiny_manifest.json
// Without them those parts skip with a note naming that command.

#include "q4_dev_ple.h"
#include "q4_dev_step.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#    define Q4_TEST_MMAP 1
#endif

namespace {

int g_fail = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

const std::string k_dir = "bench/qwen4moe/";
// what makes the tiny models (the step CI runs before the CPU tests)
const char * const k_make_tiny =
    "run python3 tools/qwen4/make_tiny_gguf.py --out bench/qwen4moe --variant all --check tests/qwen4moe/tiny_manifest.json";

// ----------------------------------------------------------------------------------------------------------------

void test_index() {
    std::mt19937 rng(11);
    size_t       n_ops = 0;
    for (uint32_t cap : { 1u, 2u, 3u, 7u, 64u, 1000u }) {
        q4_row_index                           idx(cap);
        std::unordered_map<uint32_t, uint32_t> model;  // row -> slot
        std::vector<uint32_t>                  free_slots;
        for (uint32_t s = 0; s < cap; ++s) {
            free_slots.push_back(s);
        }
        const uint32_t key_range = 3 * cap + 5;
        for (int op = 0; op < 20000; ++op, ++n_ops) {
            const uint32_t row = (uint32_t) (rng() % key_range) * 2654435761u;  // spread, with collisions
            const uint32_t r   = rng() % 3;
            if (r == 0 && !free_slots.empty() && !model.count(row)) {
                const uint32_t s = free_slots.back();
                free_slots.pop_back();
                idx.insert(row, s);
                model[row] = s;
            } else if (r == 1) {
                const bool was = model.count(row) != 0;
                CHECK(idx.erase(row) == was);
                if (was) {
                    free_slots.push_back(model[row]);
                    model.erase(row);
                }
            } else {
                const auto it = model.find(row);
                CHECK(idx.find(row) == (it == model.end() ? q4_row_index::none : it->second));
            }
            CHECK(idx.size() == model.size());
            if (op % 997 == 0) {
                const std::string e = idx.check();
                CHECKF(e.empty(), "cap %u: %s", cap, e.c_str());
            }
        }
        for (const auto & kv : model) {
            CHECK(idx.find(kv.first) == kv.second && idx.row_of(kv.second) == kv.first);
        }
        CHECK(idx.check().empty());
        CHECK(idx.buckets() >= 2 * cap && (idx.buckets() & (idx.buckets() - 1)) == 0);
    }
    std::printf("index: %zu random insert / erase / find operations equal a std::unordered_map\n", n_ops);
}

// a synthetic F32 table: n rows of hd floats, random bits
struct fake_table {
    std::vector<float> v;
    q4_ple_table       t;

    fake_table(uint64_t n, int32_t hd, uint32_t seed) {
        std::mt19937                          rng(seed);
        std::uniform_real_distribution<float> d(-2.0f, 2.0f);
        v.resize((size_t) (n * (uint64_t) hd));
        for (float & x : v) {
            x = d(rng);
        }
        t.data      = reinterpret_cast<const uint8_t *>(v.data());
        t.n_rows    = n;
        t.row_bytes = (uint64_t) hd * 4;
        t.type      = q4::T_F32;
        t.head_dim  = hd;
    }
};

void test_cache_model() {
    const fake_table ft(500, 8, 5);
    std::mt19937     rng(17);
    size_t           n_ops = 0;
    for (uint64_t cap : { 0ull, 1ull, 3ull, 17ull, 250ull, 499ull, 500ull }) {
        q4_ple_cache c(ft.t, cap, false);
        // the model: handles of the pins still held, each (row, slot)
        std::vector<std::pair<uint32_t, uint32_t>> held;
        std::unordered_map<uint32_t, int>          pinned;  // row -> pins held through a slot
        for (int op = 0; op < 3000; ++op, ++n_ops) {
            const uint32_t r = rng() % 4;
            if (r == 0 || held.empty()) {
                // pin a few rows (duplicates included), batch or row by row
                const size_t          n = 1 + rng() % 6;
                std::vector<uint32_t> rows(n), slots(n);
                for (uint32_t & x : rows) {
                    x = rng() % 64 < 48 ? rng() % 40 : rng() % 500;  // a hot set and a cold tail
                }
                c.pin(rows.data(), n, slots.data(), rng() % 2 == 0, nullptr);
                for (size_t i = 0; i < n; ++i) {
                    held.emplace_back(rows[i], slots[i]);
                    if (slots[i] != q4_ple_cache::direct) {
                        ++pinned[rows[i]];
                    }
                }
            } else if (r == 1) {
                // unpin a random handle
                const size_t k = rng() % held.size();
                c.unpin(&held[k].second, 1);
                if (held[k].second != q4_ple_cache::direct && --pinned[held[k].first] == 0) {
                    pinned.erase(held[k].first);
                }
                held[k] = held.back();
                held.pop_back();
            } else if (r == 2) {
                std::vector<uint32_t> rows(1 + rng() % 8);
                for (uint32_t & x : rows) {
                    x = rng() % 500;
                }
                c.prefetch(rows.data(), rows.size(), nullptr);
            } else {
                std::vector<uint32_t> rows(1 + rng() % 8);
                for (uint32_t & x : rows) {
                    x = rng() % 500;
                }
                std::vector<float> out(rows.size() * 8);
                c.gather(rows.data(), rows.size(), out.data(), rng() % 2 == 0, nullptr);
                for (size_t i = 0; i < rows.size(); ++i) {
                    CHECK(std::memcmp(out.data() + i * 8, ft.v.data() + (size_t) rows[i] * 8, 32) == 0);
                }
            }
            // every pin held: the row is resident in its slot, with the table's bytes
            for (const auto & h : held) {
                const uint8_t * p = c.row_data(h.first, h.second);
                CHECK(std::memcmp(p, ft.t.data + (uint64_t) h.first * ft.t.row_bytes, (size_t) ft.t.row_bytes) == 0);
                if (h.second != q4_ple_cache::direct) {
                    CHECK(c.resident(h.first));
                }
            }
            if (!c.whole()) {
                CHECK(c.n_pinned() == pinned.size());
            }
            if (op % 101 == 0) {
                const std::string e = c.check();
                CHECKF(e.empty(), "cap %llu: %s", (unsigned long long) cap, e.c_str());
            }
        }
        for (const auto & h : held) {
            c.unpin(&h.second, 1);
        }
        CHECK(c.n_pinned() == 0 && c.check().empty());
        const q4_ple_cache::counters s = c.stats();
        CHECK(s.hits <= s.lookups && s.lookups == s.hits + s.rows_read + s.bypass + s.waits);
        std::printf("cache %3llu of 500 rows: %llu lookups, %llu hits, %llu rows read, %llu bypassed, %llu waited\n",
                    (unsigned long long) cap, (unsigned long long) s.lookups, (unsigned long long) s.hits,
                    (unsigned long long) s.rows_read, (unsigned long long) s.bypass, (unsigned long long) s.waits);
    }

    // two threads at once (and a pool for the reads), then the invariants
    for (uint64_t cap : { 3ull, 64ull, 500ull }) {
        q4_ple_cache      c(ft.t, cap, true);
        q4::thread_pool   pool(2);
        std::atomic<int>  bad{ 0 };
        const auto        worker = [&](uint32_t seed, q4::thread_pool * p) {
            std::mt19937 r(seed);
            for (int it = 0; it < 2000; ++it) {
                std::vector<uint32_t> rows(1 + r() % 16);
                for (uint32_t & x : rows) {
                    x = r() % 500;
                }
                std::vector<float> out(rows.size() * 8);
                c.gather(rows.data(), rows.size(), out.data(), r() % 2 == 0, p);
                for (size_t i = 0; i < rows.size(); ++i) {
                    if (std::memcmp(out.data() + i * 8, ft.v.data() + (size_t) rows[i] * 8, 32) != 0) {
                        ++bad;
                    }
                }
            }
        };
        std::thread a(worker, 1u, &pool);
        worker(2u, nullptr);
        a.join();
        CHECK(bad == 0);
        c.wait_loaded();
        CHECK(c.check().empty() && c.n_pinned() == 0);
    }
    std::printf("cache: %zu random operations against the model; two threads at 3, 64 and 500 rows\n", n_ops);
}

// ----------------------------------------------------------------------------------------------------------------
// the step records with every cache configuration

struct span_in {
    std::vector<int32_t> tokens;
    std::vector<float>   embd;
    std::vector<int32_t> pos;
    int64_t              n = 0;
};

std::vector<span_in> make_spans(const q4::model & m, uint32_t seed) {
    const q4::hparams &                    hp = m.hp();
    std::mt19937                           rng(seed);
    std::uniform_int_distribution<int32_t> tok(0, (int32_t) hp.n_vocab - 1);
    std::uniform_real_distribution<float>  val(-1.0f, 1.0f);
    const int32_t                          eos = (int32_t) hp.ple_eos_token_id;
    std::vector<span_in>                   spans(3);
    for (int i = 0; i < 300; ++i) {
        spans[0].tokens.push_back(i % 17 == 3 ? eos : tok(rng));
    }
    spans[0].n = 300;
    for (int r = 0; r < 100; ++r) {
        for (uint32_t i = 0; i < hp.n_embd; ++i) {
            spans[1].embd.push_back(val(rng));
        }
        spans[1].pos.insert(spans[1].pos.end(), { 300, 300 + r / 10, 300 + r % 10, 0 });
    }
    spans[1].n = 100;
    for (int i = 0; i < 200; ++i) {
        spans[2].tokens.push_back(i % 23 == 0 ? eos : tok(rng));
    }
    spans[2].n = 200;
    return spans;
}

std::vector<std::vector<float>> reference_ple(const q4::model & m, const std::vector<span_in> & spans, uint32_t U) {
    std::vector<std::vector<float>> out;
    q4::ref_options                 ro;
    ro.n_threads = 2;
    ro.n_ubatch  = U;
    q4::ref_engine eng(m, ro);
    const int32_t  seq = eng.seq_new();
    eng.set_dump([&](const q4::ref_tensor & t) {
        if (std::strcmp(t.name, "ple_embd") == 0) {
            out.emplace_back(t.data, t.data + t.ne[0] * t.ne[1]);
        }
    });
    for (const span_in & s : spans) {
        q4::ref_span sp;
        sp.seq    = seq;
        sp.n      = s.n;
        sp.tokens = s.tokens.empty() ? nullptr : s.tokens.data();
        sp.embd   = s.embd.empty() ? nullptr : s.embd.data();
        sp.pos    = s.pos.empty() ? nullptr : s.pos.data();
        sp.logits = q4::ref_logits::none;
        eng.forward({ sp });
    }
    return out;
}

struct built {
    std::vector<std::vector<uint8_t>> recs;
    std::vector<q4_step>              heads;
};

built build_all(const q4::model & m, const std::vector<span_in> & spans, uint32_t U, q4_ple_cache * cache,
                bool prefetch, q4::thread_pool * pool) {
    q4_step_options opt;
    opt.ple_prefetch = prefetch;
    opt.pool         = pool;
    q4_step_builder b(m, (int32_t) U, false, opt, cache);
    q4_cells        cells;
    built           r;
    std::vector<uint8_t> buf(b.layout().bytes + 16, 0x5a);
    uint8_t *            rec = buf.data();
    while (reinterpret_cast<uintptr_t>(rec) % 16 != 0) {
        ++rec;
    }
    for (const span_in & s : spans) {
        for (int64_t b0 = 0; b0 < s.n; b0 += U) {
            q4_step_input in;
            in.T      = std::min<int64_t>(U, s.n - b0);
            in.tokens = s.tokens.empty() ? nullptr : s.tokens.data() + b0;
            in.embd   = s.embd.empty() ? nullptr : s.embd.data() + b0 * m.hp().n_embd;
            in.pos    = s.pos.empty() ? nullptr : s.pos.data() + b0 * 4;
            in.n_out  = 1;
            r.heads.push_back(b.build(cells, in, rec));
            r.recs.emplace_back(rec, rec + b.layout().bytes);
        }
    }
    return r;
}

void test_records() {
    for (const char * v : { "full", "wide" }) {
        const std::string path = k_dir + "q4tiny-" + v + ".gguf";
        if (!std::filesystem::exists(path)) {
            std::printf("records %s: skipped (no %s: %s)\n", v, path.c_str(), k_make_tiny);
            continue;
        }
        auto               m     = q4::model::load(path);
        const q4_ple_table tab   = q4_ple_table_of(*m);
        const uint32_t     U     = 64;
        const auto         spans = make_spans(*m, 77);
        const auto         ref   = reference_ple(*m, spans, U);
        const built        base  = build_all(*m, spans, U, nullptr, true, nullptr);
        CHECK(ref.size() == base.recs.size());
        const int64_t E    = m->hp().n_embd;
        size_t        nval = 0;
        for (size_t ub = 0; ub < std::min(ref.size(), base.recs.size()); ++ub) {
            const q4_step & h = base.heads[ub];
            CHECK((int64_t) ref[ub].size() == h.T * E);
            CHECKF(std::memcmp(base.recs[ub].data() + h.off_ple, ref[ub].data(), ref[ub].size() * 4) == 0,
                   "%s micro-batch %zu: PLE rows differ from ple_embd", v, ub);
            nval += ref[ub].size();
        }
        std::printf("records %s: %zu micro-batches, %zu PLE values equal ple_embd bit for bit (table %llu rows of "
                    "%llu bytes, %s)\n",
                    v, base.recs.size(), nval, (unsigned long long) tab.n_rows, (unsigned long long) tab.row_bytes,
                    q4::type_name(tab.type));

        q4::thread_pool pool(2);
        struct cfg {
            int64_t cap;  // -1: no cache object
            bool    background;
        };
        const std::vector<cfg> cfgs = { { -1, false },
                                        { 0, false },
                                        { 1, false },
                                        { 3, false },
                                        { (int64_t) tab.n_rows - 1, false },
                                        { (int64_t) tab.n_rows, true },
                                        { (int64_t) tab.n_rows, false } };
        int n_runs = 0;
        for (const cfg & c : cfgs) {
            for (int prefetch = 0; prefetch < 2; ++prefetch) {
                for (int threads = 0; threads < 2; ++threads) {
                    std::unique_ptr<q4_ple_cache> cache;
                    if (c.cap >= 0) {
                        cache = std::make_unique<q4_ple_cache>(tab, (uint64_t) c.cap, c.background);
                    }
                    const built r = build_all(*m, spans, U, cache.get(), prefetch != 0, threads ? &pool : nullptr);
                    bool        same = r.recs.size() == base.recs.size();
                    for (size_t i = 0; same && i < r.recs.size(); ++i) {
                        same = r.recs[i] == base.recs[i];
                    }
                    CHECKF(same, "%s: cache %lld (background %d), prefetch %d, threads %d: the records differ", v,
                           (long long) c.cap, (int) c.background, prefetch, threads);
                    if (cache) {
                        const std::string e = cache->check();
                        CHECKF(e.empty(), "%s", e.c_str());
                        CHECK(cache->n_pinned() == 0);
                        {
                            const q4_ple_cache::counters s = cache->stats();
                            CHECKF(s.lookups == s.hits + s.rows_read + s.bypass + s.waits,
                                   "%s: lookups %llu != hits %llu + read %llu + bypass %llu + waits %llu", v,
                                   (unsigned long long) s.lookups, (unsigned long long) s.hits,
                                   (unsigned long long) s.rows_read, (unsigned long long) s.bypass,
                                   (unsigned long long) s.waits);
                        }
                        if (threads && prefetch) {
                            const q4_ple_cache::counters s = cache->stats();
                            std::printf("  %s cache %5lld rows%s: %7llu lookups, %7llu hits (%.1f%%), %5llu rows read, "
                                        "%6llu bypassed\n",
                                        v, (long long) c.cap, cache->whole() ? (c.background ? " (whole, bg)" : " (whole)") : "",
                                        (unsigned long long) s.lookups, (unsigned long long) s.hits,
                                        s.lookups ? 100.0 * (double) s.hits / (double) s.lookups : 0.0,
                                        (unsigned long long) s.rows_read, (unsigned long long) s.bypass);
                        }
                    }
                    ++n_runs;
                }
            }
        }
        std::printf("records %s: %d runs (no cache; 0, 1, 3, %llu, %llu rows; prefetch on and off; threads on and off) "
                    "bit-identical\n",
                    v, n_runs, (unsigned long long) tab.n_rows - 1, (unsigned long long) tab.n_rows);
    }
}

void test_decode_prefetch() {
    const std::string path = k_dir + "q4tiny-full.gguf";
    if (!std::filesystem::exists(path)) {
        std::printf("decode: skipped (no %s: %s)\n", path.c_str(), k_make_tiny);
        return;
    }
    auto               m   = q4::model::load(path);
    const q4_ple_table tab = q4_ple_table_of(*m);
    q4_ple_cache       cache(tab, 64, false);
    q4_step_options    opt;
    q4_step_builder    b(*m, 1, false, opt, &cache);
    q4_step_builder    plain(*m, 1, false, opt, nullptr);
    q4_cells           cells, cells2;
    std::vector<uint8_t> buf(b.layout().bytes + 32), buf2(b.layout().bytes + 32);
    uint8_t *            rec  = buf.data();
    uint8_t *            rec2 = buf2.data();
    while (reinterpret_cast<uintptr_t>(rec) % 16 != 0) {
        ++rec;
    }
    while (reinterpret_cast<uintptr_t>(rec2) % 16 != 0) {
        ++rec2;
    }
    std::mt19937 rng(5);
    int          all_hit = 0, steps = 0;
    for (int i = 0; i < 200; ++i) {
        const int32_t tok     = (int32_t) (rng() % m->hp().n_vocab);
        const int32_t cand[4] = { (int32_t) (rng() % m->hp().n_vocab), tok, (int32_t) (rng() % m->hp().n_vocab),
                                  (int32_t) (rng() % m->hp().n_vocab) };
        b.prefetch_next(cells, cand, 4);
        const q4_ple_cache::counters s0 = cache.stats();
        q4_step_input                in;
        in.T      = 1;
        in.tokens = &tok;
        in.n_out  = 1;
        b.build(cells, in, rec);
        plain.build(cells2, in, rec2);
        const q4_ple_cache::counters s1 = cache.stats();
        CHECK(std::memcmp(rec, rec2, b.layout().bytes) == 0);
        all_hit += (s1.hits - s0.hits) == (s1.lookups - s0.lookups);
        ++steps;
    }
    CHECK(all_hit == steps);
    std::printf("decode: %d of %d one-input steps found every PLE row prefetched (cache of 64 rows)\n", all_hit, steps);
}

// The rows of `t` decoded as q4_ple_decode does (dequantize_row, then the scale), for the bitwise comparisons.
std::vector<float> decode_ref(const q4_ple_table & t, const uint32_t * rows, size_t n) {
    std::vector<float> out(n * (size_t) t.head_dim);
    for (size_t k = 0; k < n; ++k) {
        float * d = out.data() + k * (size_t) t.head_dim;
        q4::dequantize_row(t.type, t.data + (uint64_t) rows[k] * t.row_bytes, d, t.head_dim);
        if (t.has_scale) {
            for (int32_t i = 0; i < t.head_dim; ++i) {
                d[i] = d[i] * t.scale;
            }
        }
    }
    return out;
}

// The table types the real PLE tables use (IQ4_NL, Q5_1, Q8_0, BF16) and the ones a smaller quant could use (IQ1_S,
// IQ1_M), plus F16 and F32, as random bytes (NaN and Inf scales included): every row that comes back through the
// cache, at any capacity and either gather mode, has the bits of dequantize_row (and the scale).
void test_types() {
    const uint32_t types[] = { q4::T_F32, q4::T_F16, q4::T_BF16, q4::T_Q8_0, q4::T_Q5_1,
                               q4::T_IQ4_NL, q4::T_IQ1_S, q4::T_IQ1_M };
    std::mt19937   rng(29);
    size_t         n_rows_checked = 0;
    for (uint32_t type : types) {
        if (!q4::quant_can_dequantize(type)) {
            CHECKF(false, "type %s cannot be decoded", q4::type_name(type));
            continue;
        }
        const int32_t        hd = 256;  // a multiple of every block size
        const uint64_t       rb = q4::row_bytes(type, hd);
        const uint64_t       nr = 2000;
        std::vector<uint8_t> bytes((size_t) (nr * rb));
        for (uint8_t & b : bytes) {
            b = (uint8_t) rng();
        }
        q4_ple_table t;
        t.data      = bytes.data();
        t.n_rows    = nr;
        t.row_bytes = rb;
        t.type      = type;
        t.head_dim  = hd;
        t.has_scale = (type % 2) == 0;
        t.scale     = 0.375f;
        for (uint64_t cap : { (uint64_t) 0, (uint64_t) 7, (uint64_t) 300, nr }) {
            q4_ple_cache c(t, cap, false);
            for (int round = 0; round < 6; ++round) {
                std::vector<uint32_t> want(1 + rng() % 200);
                for (uint32_t & r : want) {
                    r = rng() % 4 == 0 ? rng() % 16 : (uint32_t) (rng() % nr);  // duplicates and a hot set
                }
                std::vector<float> out(want.size() * (size_t) hd);
                c.gather(want.data(), want.size(), out.data(), round % 2 == 0, nullptr);
                const std::vector<float> ref = decode_ref(t, want.data(), want.size());
                CHECKF(std::memcmp(out.data(), ref.data(), out.size() * 4) == 0, "%s cache %llu round %d",
                       q4::type_name(type), (unsigned long long) cap, round);
                n_rows_checked += want.size();
            }
            const q4_ple_cache::counters s = c.stats();
            CHECK(c.check().empty() && s.lookups == s.hits + s.rows_read + s.bypass + s.waits);
        }
    }
    std::printf("types: %zu rows of 8 table types (random bytes) bit for bit through the cache\n", n_rows_checked);
}

#if defined(Q4_TEST_MMAP)
// the share of the pages of [p, p + n) in the page cache (-1 when mincore fails)
double resident_share(const void * p, uint64_t n) {
    const uint64_t page = (uint64_t) sysconf(_SC_PAGESIZE);
    const uint64_t a    = (uint64_t) reinterpret_cast<uintptr_t>(p);
    const uint64_t a0   = a / page * page;  // mincore wants a page-aligned start
    const uint64_t np   = (a + n - a0 + page - 1) / page;
    std::vector<unsigned char> v((size_t) np);
    if (::mincore(reinterpret_cast<void *>((uintptr_t) a0), (size_t) (np * page), v.data()) != 0) {
        return -1.0;
    }
    uint64_t in = 0;
    for (unsigned char b : v) {
        in += (b & 1u);
    }
    return (double) in / (double) np;
}

// waits up to 20 s for the whole of [p, p + n) to be in the page cache
bool wait_resident(const void * p, uint64_t n) {
    for (int i = 0; i < 2000; ++i) {
        if (resident_share(p, n) >= 1.0) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}
#endif

// q4_ple_prefault: a cold table ends up in the page cache, and a stop does not wait for the whole read.
void test_prefault() {
#if defined(Q4_TEST_MMAP) && defined(POSIX_FADV_DONTNEED)
    const uint64_t    bytes = 48ull << 20;
    const std::string path  = (std::filesystem::temp_directory_path() / "q4_test_dev_ple_prefault.bin").string();
    int               fd    = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    {
        std::mt19937         rng(77);
        std::vector<uint8_t> buf(1u << 20);
        for (uint64_t o = 0; o < bytes; o += buf.size()) {
            for (uint8_t & b : buf) {
                b = (uint8_t) rng();
            }
            CHECK(::pwrite(fd, buf.data(), buf.size(), (off_t) o) == (ssize_t) buf.size());
        }
        CHECK(::fsync(fd) == 0);
    }
    void * map = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_SHARED, fd, 0);
    CHECK(map != MAP_FAILED);
    if (map == MAP_FAILED) {
        ::close(fd);
        std::filesystem::remove(path);
        return;
    }
    const uint8_t * base = static_cast<const uint8_t *>(map);
    const char *    old  = std::getenv("MAYA_Q4_PLE_PREFAULT");
    const std::string keep = old != nullptr ? old : "";
    auto evict = [&]() {
        (void) ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        return resident_share(base, bytes);
    };
    // the flat (GGUF) table: 32 MB of 136-byte rows from byte 4096
    q4_ple_table flat;
    flat.data      = base + 4096;
    flat.row_bytes = 136;
    flat.n_rows    = (32ull << 20) / 136;
    flat.type      = q4::T_Q8_0;
    flat.head_dim  = 128;
    const uint64_t flat_n = flat.n_rows * flat.row_bytes;
    // a FITQ table of two shards: rows of 72 bytes, then 64; each shard's scales after its rows
    q4::fitq_table_desc fd2;
    fd2.head_dim = 128;
    q4::fitq_table_shard a, b;
    a.n_rows = 100000; a.row_bytes = 72; a.data = base + (4ull << 20);
    a.scale  = reinterpret_cast<const uint16_t *>(a.data + a.n_rows * a.row_bytes);
    b.row_start = a.n_rows;
    b.n_rows = 150000; b.row_bytes = 64; b.data = base + (16ull << 20);
    b.scale  = reinterpret_cast<const uint16_t *>(b.data + b.n_rows * b.row_bytes);
    fd2.shards = { a, b };
    fd2.total_rows = a.n_rows + b.n_rows;
    fd2.max_row_bytes = 72;
    q4_ple_table fq;
    fq.fitq      = &fd2;
    fq.n_rows    = fd2.total_rows;
    fq.row_bytes = 8 + 72;
    fq.head_dim  = 128;

    const double cold = evict();
    if (cold < 0.0 || cold > 0.5) {
        std::printf("prefault: skipped (the page cache keeps the file here: %.2f resident)\n", cold);
    } else {
        ::setenv("MAYA_Q4_PLE_PREFAULT", "0", 1);
        {
            q4_ple_prefault off;
            off.start(flat);
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        const double after_off = resident_share(flat.data, flat_n);
        CHECKF(after_off < 0.5, "off: %.2f resident", after_off);
        ::setenv("MAYA_Q4_PLE_PREFAULT", "1", 1);
        {
            q4_ple_prefault on;
            on.start(flat);
            CHECK(wait_resident(flat.data, flat_n));
        }
        evict();
        {
            q4_ple_prefault on;
            on.start(fq);
            CHECK(wait_resident(a.data, a.n_rows * a.row_bytes));
            CHECK(wait_resident(a.scale, a.n_rows * 2));
            CHECK(wait_resident(b.data, b.n_rows * b.row_bytes));
            CHECK(wait_resident(b.scale, b.n_rows * 2));
        }
        std::printf("prefault: a flat and a two-shard FITQ table read into the page cache (cold %.2f); off reads %.2f\n",
                    cold, after_off);
    }
    ::munmap(map, (size_t) bytes);
    ::close(fd);
    std::filesystem::remove(path);

    // stop: a 16 GB sparse table, the prefault dropped at once
    const std::string big = (std::filesystem::temp_directory_path() / "q4_test_dev_ple_prefault_big.bin").string();
    const uint64_t    bb  = 16ull << 30;
    fd                    = ::open(big.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    void * bm             = MAP_FAILED;
    if (fd >= 0 && ::ftruncate(fd, (off_t) bb) == 0) {
        bm = ::mmap(nullptr, (size_t) bb, PROT_READ, MAP_SHARED, fd, 0);
    }
    if (bm == MAP_FAILED) {
        std::printf("prefault: stop skipped (no sparse mapping of 16 GB)\n");
    } else {
        q4_ple_table t;
        t.data      = static_cast<const uint8_t *>(bm);
        t.row_bytes = 256;
        t.n_rows    = bb / 256;
        t.type      = q4::T_BF16;
        t.head_dim  = 128;
        ::setenv("MAYA_Q4_PLE_PREFAULT", "1", 1);  // on whatever the RAM
        const auto t0 = std::chrono::steady_clock::now();
        {
            q4_ple_prefault p;
            p.start(t);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        CHECKF(s < 5.0, "stop took %.2f s", s);
        std::printf("prefault: a 16 GB read stopped after %.2f s\n", s);
        ::munmap(bm, (size_t) bb);
    }
    if (fd >= 0) {
        ::close(fd);
    }
    std::filesystem::remove(big);
    if (old != nullptr) {
        ::setenv("MAYA_Q4_PLE_PREFAULT", keep.c_str(), 1);
    } else {
        ::unsetenv("MAYA_Q4_PLE_PREFAULT");
    }
#else
    std::printf("prefault: skipped (no POSIX mapping here)\n");
#endif
}

// Sparse files the size of the real tables (160,003,584 rows of 128 values: IQ4_NL 72 B rows, 11.5 GB; Q5_1 96 B,
// 15.4 GB; Q8_0 136 B, 21.8 GB; BF16 256 B, 41 GB): random rows at the start, the end and across every 4 GiB
// boundary come back through the cache and straight from the mapping with the bits of dequantize_row.
void test_big_offsets() {
#if defined(Q4_TEST_MMAP)
    const uint64_t n_rows = 160003584ull, hd = 128;
    std::mt19937   rng(31);
    for (uint32_t type : { q4::T_IQ4_NL, q4::T_Q5_1, q4::T_Q8_0, q4::T_BF16 }) {
        const uint64_t    rb    = q4::row_bytes(type, (int64_t) hd);
        const uint64_t    bytes = n_rows * rb;
        const std::string path  = (std::filesystem::temp_directory_path() / "q4_test_dev_ple_big.bin").string();
        const int         fd    = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
        if (fd < 0 || ::ftruncate(fd, (off_t) bytes) != 0) {
            std::printf("offsets: skipped (no sparse file of %llu bytes)\n", (unsigned long long) bytes);
            if (fd >= 0) {
                ::close(fd);
            }
            std::filesystem::remove(path);
            return;
        }
        // rows 0, 1, the last, and the rows on both sides of every multiple of 4 GiB
        std::vector<uint32_t> rows = { 0u, 1u, (uint32_t) (n_rows - 1) };
        for (uint64_t g = 1; (g << 32) < bytes; ++g) {
            const uint64_t r = (g << 32) / rb;  // the row that holds (or starts at) byte g * 4 GiB
            rows.push_back((uint32_t) r);
            rows.push_back((uint32_t) (r - 1));
            if (r + 1 < n_rows) {
                rows.push_back((uint32_t) (r + 1));
            }
        }
        std::vector<uint8_t> row((size_t) rb);
        for (uint32_t r : rows) {
            for (uint8_t & b : row) {
                b = (uint8_t) rng();
            }
            CHECK(::pwrite(fd, row.data(), (size_t) rb, (off_t) ((uint64_t) r * rb)) == (ssize_t) rb);
        }
        void * map = ::mmap(nullptr, (size_t) bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED) {
            std::printf("offsets: skipped (no mapping of %llu bytes)\n", (unsigned long long) bytes);
            ::close(fd);
            std::filesystem::remove(path);
            return;
        }
        q4_ple_table t;
        t.data      = static_cast<const uint8_t *>(map);
        t.n_rows    = n_rows;
        t.row_bytes = rb;
        t.type      = type;
        t.head_dim  = (int32_t) hd;
        t.has_scale = true;
        t.scale     = 0.25f;
        std::vector<uint32_t> want = rows;
        want.push_back(rows[3]);  // a duplicate
        const std::vector<float> ref = decode_ref(t, want.data(), want.size());
        for (uint64_t cap : { 0ull, 4096ull }) {
            q4_ple_cache c(t, cap, false);
            CHECK(!c.whole());
            std::vector<float> out(want.size() * hd);
            c.gather(want.data(), want.size(), out.data(), true, nullptr);
            CHECKF(std::memcmp(out.data(), ref.data(), out.size() * 4) == 0, "%s cache %llu", q4::type_name(type),
                   (unsigned long long) cap);
            const uint32_t last = (uint32_t) (n_rows - 1);
            CHECK((uint64_t) (c.row_data(last, q4_ple_cache::direct) - t.data) == (uint64_t) last * rb);
            CHECK(c.check().empty());
        }
        ::munmap(map, (size_t) bytes);
        ::close(fd);
        std::filesystem::remove(path);
        std::printf("offsets: %s, a %llu-row table (%.1f GB, sparse): %zu rows up to byte %llu, across every 4 GiB "
                    "boundary, through the cache and the mapping\n",
                    q4::type_name(type), (unsigned long long) n_rows, (double) bytes / 1e9, rows.size(),
                    (unsigned long long) ((n_rows - 1) * rb));
    }
#else
    std::printf("offsets: skipped (no POSIX mapping here)\n");
#endif
}

}  // namespace

int main() {
    const auto t0 = std::chrono::steady_clock::now();
    try {
        test_index();
        test_cache_model();
        test_types();
        test_prefault();
        test_big_offsets();
        test_decode_prefetch();
        test_records();
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        ++g_fail;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (g_fail) {
        std::fprintf(stderr, "test_dev_ple: %d check(s) failed (%.1f s)\n", g_fail, s);
        return 1;
    }
    std::printf("test_dev_ple: all checks passed (%.1f s)\n", s);
    return 0;
}
