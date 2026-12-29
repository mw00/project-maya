// Project Maya - qwen4moe
//
// Tests for the host side of a GPU step (src/qwen4moe/q4_dev_step.h/.cpp; docs/qwen4moe/GPU_DESIGN.md 3.6 to 3.8,
// 4.5, 4.10 and 4.14), against the CPU reference's dumps on the tiny models in bench/qwen4moe:
//   layout   record areas 16-byte aligned, disjoint, inside the record, the same for every step of a capacity
//   rope     the records' RoPE rows, applied on the CPU (q4_rope_rotate), give Qcur and the layer's second Kcur from
//            Qcur_normed and Kcur_normed, and indexer_q and indexer_pool_k_new from the norm dumps before them times
//            the norm weights, bit for bit: tokens in steps of 1, 7 and 64 inputs, a picture's embedding rows, on
//            every loadable tiny model and on a copy of q4tiny-full whose rope.section_order is "zyxt"
//   embd     host-decoded token rows (q4_step_tok_rows) equal model.input_embed; embedding rows are copied unchanged
//   ple      the records' PLE rows equal ple_embd (the rows straight from the mapping; q4_dev_ple has the cache runs)
//   cells    tok_le against a linear search; positions that go back are refused
//   inputs   bad steps throw and leave the cells as they were; a record depends only on its inputs
//   state    the state block and KV page layouts (aligned, disjoint, the expected sizes), the addresses of
//            gpu/q4a_common.h, the page bookkeeping against a model
// Usage: test_dev_step (from the repository root, as ctest runs it). Parts that need a missing model skip with a note.

#include "gpu/q4a_common.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_dev_step.h"
#include "q4_dev_weights.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_ref.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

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

template <class F> bool throws(F && f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

const std::string k_dir = "bench/qwen4moe/";

std::vector<float> weights(const q4::gguf_tensor * t) {
    std::vector<float> w((size_t) t->nelements());
    q4::dequantize_row(t->type, t->data, w.data(), t->nelements());
    return w;
}

// ----------------------------------------------------------------------------------------------------------------
// a copy of a GGUF file with one more string key (the "zyxt" section order on a tiny model)

bool gguf_add_string_kv(const std::string & src, const std::string & dst, const std::string & key,
                        const std::string & val) {
    std::ifstream in(src, std::ios::binary);
    if (!in) {
        return false;
    }
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    size_t     at  = 0;
    const auto get = [&](size_t n) {
        uint64_t v = 0;
        std::memcpy(&v, b.data() + at, n);
        at += n;
        return v;
    };
    const auto skip_str = [&] { at += (size_t) get(8); };
    const auto scalar   = [](uint32_t t) -> size_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    if (b.size() < 24 || std::memcmp(b.data(), "GGUF", 4) != 0) {
        return false;
    }
    at                         = 8;
    const uint64_t n_tensors   = get(8);
    const uint64_t n_kv        = get(8);
    uint64_t       align       = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const uint64_t    kl = get(8);
        const std::string k((const char *) b.data() + at, (size_t) kl);
        at += (size_t) kl;
        const uint32_t t = (uint32_t) get(4);
        if (t == 8) {
            skip_str();
        } else if (t == 9) {
            const uint32_t et = (uint32_t) get(4);
            const uint64_t n  = get(8);
            if (et == 8) {
                for (uint64_t j = 0; j < n; ++j) {
                    skip_str();
                }
            } else {
                at += (size_t) (n * scalar(et));
            }
        } else {
            const size_t n = scalar(t);
            if (k == "general.alignment" && t == 4) {
                align = get(4);
            } else {
                at += n;
            }
        }
    }
    const size_t kv_end = at;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        skip_str();
        const uint32_t nd = (uint32_t) get(4);
        at += 8 * nd + 4 + 8;
    }
    const size_t ti_end     = at;
    const size_t data_start = (ti_end + align - 1) / align * align;

    std::vector<uint8_t> o(b.begin(), b.begin() + 16);
    const auto           put = [&](uint64_t v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            o.push_back((uint8_t) (v >> (8 * i)));
        }
    };
    put(n_kv + 1, 8);
    o.insert(o.end(), b.begin() + 24, b.begin() + (std::ptrdiff_t) kv_end);
    put(key.size(), 8);
    o.insert(o.end(), key.begin(), key.end());
    put(8, 4);
    put(val.size(), 8);
    o.insert(o.end(), val.begin(), val.end());
    o.insert(o.end(), b.begin() + (std::ptrdiff_t) kv_end, b.begin() + (std::ptrdiff_t) ti_end);
    while (o.size() % align != 0) {
        o.push_back(0);
    }
    o.insert(o.end(), b.begin() + (std::ptrdiff_t) data_start, b.end());
    std::ofstream out(dst, std::ios::binary);
    out.write((const char *) o.data(), (std::streamsize) o.size());
    return (bool) out;
}

// ----------------------------------------------------------------------------------------------------------------
// the reference's dumps, kept by micro-batch, name, layer and occurrence

struct dump_rec {
    int                ub  = 0;
    std::string        name;
    int                il  = -1;
    int                occ = 0;
    int64_t            ne[4] = { 1, 1, 1, 1 };
    std::vector<float> data;
};

struct dump_log {
    std::set<std::string>                          want;
    std::vector<dump_rec>                          recs;
    int                                            ub = -1;
    std::map<std::tuple<int, std::string, int>, int> occ;

    void on(const q4::ref_tensor & t) {
        std::string  name = t.name;
        int          il   = -1;
        const size_t dash = name.rfind('-');
        if (dash != std::string::npos && dash + 1 < name.size() &&
            std::all_of(name.begin() + (std::ptrdiff_t) dash + 1, name.end(), [](char c) { return c >= '0' && c <= '9'; })) {
            il   = std::stoi(name.substr(dash + 1));
            name = name.substr(0, dash);
        }
        if (name == "model.input_embed") {
            ++ub;  // the start of a micro-batch (after its ple_embd)
        }
        if (!want.count(name)) {
            return;
        }
        dump_rec r;
        r.ub   = name == "ple_embd" ? ub + 1 : ub;  // ple_embd comes before the micro-batch's input
        r.name = name;
        r.il   = il;
        r.occ  = occ[std::make_tuple(r.ub, name, il)]++;
        int64_t n = 1;
        for (int i = 0; i < 4; ++i) {
            r.ne[i] = t.ne[i];
            n *= t.ne[i];
        }
        r.data.assign(t.data, t.data + n);
        recs.push_back(std::move(r));
    }

    const dump_rec * find(int ub_, const std::string & name, int il, int occ_) const {
        for (const dump_rec & r : recs) {
            if (r.ub == ub_ && r.name == name && r.il == il && r.occ == occ_) {
                return &r;
            }
        }
        return nullptr;
    }

    // the last dump called `name` of (ub_, il) before the dump `before`
    const dump_rec * last_before(const dump_rec * before, const std::string & name) const {
        const dump_rec * best = nullptr;
        for (const dump_rec & r : recs) {
            if (&r == before) {
                break;
            }
            if (r.ub == before->ub && r.il == before->il && r.name == name) {
                best = &r;
            }
        }
        return best;
    }
};

bool same_bits(const float * a, const float * b, size_t n, size_t * first_bad = nullptr) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        if (x != y) {
            if (first_bad) {
                *first_bad = i;
            }
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------------------------------------------
// one run: the same inputs through the reference (its dumps) and through the step builder (the records)

struct span_in {
    std::vector<int32_t> tokens;  // or
    std::vector<float>   embd;    // rows of n_embd
    std::vector<int32_t> pos;     // embd: 4 per row
    int64_t              n = 0;
};

struct run_result {
    std::vector<std::vector<uint8_t>> recs;  // one record per micro-batch, in order
    std::vector<q4_step>              heads;
    dump_log                          log;
    q4_step_layout                    lay;
};

std::vector<span_in> make_spans(const q4::model & m, int n_tok1, int n_pic, int n_tok2, uint32_t seed) {
    const q4::hparams &                     hp = m.hp();
    std::mt19937                            rng(seed);
    std::uniform_int_distribution<int32_t>  tok(0, (int32_t) hp.n_vocab - 1);
    std::uniform_real_distribution<float>   val(-1.0f, 1.0f);
    std::vector<span_in>                    spans;
    const int32_t                           eos = hp.has_ple() ? (int32_t) hp.ple_eos_token_id : -1;
    int32_t                                 last = -1;
    const auto                              tokens = [&](int n) {
        span_in s;
        s.n = n;
        for (int i = 0; i < n; ++i) {
            // an EOS now and then (it cuts the PLE window)
            s.tokens.push_back(eos >= 0 && i % 13 == 5 ? eos : tok(rng));
        }
        last += n;
        spans.push_back(std::move(s));
    };
    if (n_tok1 > 0) {
        tokens(n_tok1);
    }
    if (n_pic > 0) {
        span_in s;
        s.n           = n_pic;
        const int32_t t = last + 1;
        for (int r = 0; r < n_pic; ++r) {
            for (uint32_t i = 0; i < hp.n_embd; ++i) {
                s.embd.push_back(val(rng));
            }
            // a picture: rows share t; y, x across a grid 4 wide; z set so that a "zyxt" order matters
            s.pos.insert(s.pos.end(), { t, t + r / 4, t + r % 4, 3 + r % 5 });
        }
        last = t;
        spans.push_back(std::move(s));
    }
    if (n_tok2 > 0) {
        tokens(n_tok2);
    }
    return spans;
}

run_result run(const q4::model & m, const std::vector<span_in> & spans, uint32_t U, bool dumps,
               const std::set<std::string> & want) {
    run_result r;
    // the reference
    if (dumps) {
        q4::ref_options ro;
        ro.n_threads = 2;
        ro.n_ubatch  = U;
        q4::ref_engine eng(m, ro);
        const int32_t  seq = eng.seq_new();
        r.log.want         = want;
        eng.set_dump([&](const q4::ref_tensor & t) { r.log.on(t); });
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
        eng.set_dump(nullptr);
    }
    // the records, micro-batch by micro-batch as the reference splits each span
    q4_step_options opt;
    opt.tok_rows = true;
    q4_step_builder b(m, (int32_t) U, false, opt, nullptr);
    r.lay = b.layout();
    q4_cells cells;
    for (const span_in & s : spans) {
        for (int64_t b0 = 0; b0 < s.n; b0 += U) {
            const int64_t T = std::min<int64_t>(U, s.n - b0);
            q4_step_input in;
            in.T      = T;
            in.tokens = s.tokens.empty() ? nullptr : s.tokens.data() + b0;
            in.embd   = s.embd.empty() ? nullptr : s.embd.data() + b0 * m.hp().n_embd;
            in.pos    = s.pos.empty() ? nullptr : s.pos.data() + b0 * 4;
            in.n_out  = 1;
            std::vector<uint8_t> rec(b.layout().bytes + 16);
            uint8_t *            base = rec.data();
            while (reinterpret_cast<uintptr_t>(base) % 16 != 0) {
                ++base;
            }
            const q4_step h = b.build(cells, in, base);
            r.heads.push_back(h);
            r.recs.emplace_back(base, base + b.layout().bytes);
        }
    }
    return r;
}

// ----------------------------------------------------------------------------------------------------------------

void test_layout() {
    for (int32_t T : { 1, 7, 64, 512 }) {
        for (int kp : { 0, 4, 8 }) {
            for (int flags = 0; flags < 8; ++flags) {
                q4_step_dims d;
                d.T_cap  = T;
                d.n_rot  = 64;
                d.n_embd = 2048;
                d.hc_dim = 4 * 2048;
                d.kpool  = kp;
                d.embd   = flags & 1;
                d.ple    = flags & 2;
                d.mtp    = flags & 4;
                const q4_step_layout L = q4_step_plan(d);
                struct area {
                    uint32_t off;
                    uint64_t bytes;
                };
                const area a[] = {
                    { L.off_tok, (uint64_t) T * 4 },
                    { L.off_pin, (uint64_t) T * 16 },
                    { L.off_rope, (uint64_t) T * 64 * 4 },
                    { L.off_rope_pool, (uint64_t) L.pools_cap * 64 * 4 },
                    { L.off_embd, d.embd ? (uint64_t) T * 2048 * 4 : 0 },
                    { L.off_ple, d.ple ? (uint64_t) T * 2048 * 4 : 0 },
                    { L.off_out, (uint64_t) T * 4 },
                    { L.off_mtp_h, d.mtp ? 4ull * 2048 * 4 : 0 },
                };
                CHECK(L.bytes % 16 == 0);
                CHECK(L.pools_cap == (kp ? (T + kp - 1) / kp : 0));
                for (size_t i = 0; i < 8; ++i) {
                    CHECK(a[i].off % 16 == 0);
                    CHECK(a[i].off >= q4_step_header_bytes);
                    CHECK(a[i].off + a[i].bytes <= L.bytes);
                    for (size_t j = 0; j < i; ++j) {
                        const bool disjoint = a[i].off >= a[j].off + a[j].bytes || a[j].off >= a[i].off + a[i].bytes;
                        CHECK(disjoint || a[i].bytes == 0 || a[j].bytes == 0);
                    }
                }
            }
        }
    }
    // the largest step of a pools-of-1 geometry: every input completes a pool
    {
        q4_step_dims d;
        d.T_cap  = 9;
        d.n_rot  = 8;
        d.n_embd = 16;
        d.kpool  = 1;
        CHECK(q4_step_plan(d).pools_cap == 9);
    }
    q4_step_dims bad;
    bad.T_cap = 0;
    CHECK(throws([&] { q4_step_plan(bad); }));
    bad.T_cap = 4;
    bad.n_rot = 3;
    bad.n_embd = 8;
    CHECK(throws([&] { q4_step_plan(bad); }));
    q4_step_dims big;
    big.T_cap  = 1 << 20;
    big.n_rot  = 64;
    big.n_embd = 8192;
    big.ple    = true;
    CHECK(throws([&] { q4_step_plan(big); }));  // past 32-bit offsets
    std::printf("layout: 96 geometries, areas aligned and disjoint; header %zu bytes in %u\n", sizeof(q4_step),
                q4_step_header_bytes);
}

void test_cells() {
    std::mt19937 rng(7);
    for (int it = 0; it < 200; ++it) {
        q4_cells c;
        int32_t  t = (int32_t) (rng() % 3);
        const int n = (int) (rng() % 40);
        for (int i = 0; i < n; ++i) {
            q4_cell x;
            x.tok = (int32_t) (rng() % 100);
            x.t   = t;
            c.push(x);
            t += (int32_t) (rng() % 3);  // repeats and gaps
        }
        for (int64_t p = -2; p < t + 3; ++p) {
            int32_t want = -1;
            for (int64_t i = 0; i < c.size(); ++i) {
                if (c[i].t <= p) {
                    want = c[i].tok;
                }
            }
            CHECK(c.tok_le(p) == want);
        }
        if (!c.empty()) {
            q4_cell back;
            back.t = c.pos_max() - 1;
            CHECK(throws([&] { c.push(back); }));
        }
    }
    std::printf("cells: tok_le equals a linear search on 200 random cell lists\n");
}

void check_rope(const q4::model & m, const run_result & r, const char * what, size_t * n_vals) {
    const q4::hparams &  hp    = m.hp();
    const q4_rope_params rp    = q4_rope_params_of(m);
    const int32_t        n_rot = rp.n_rot;
    size_t               n_q = 0, n_k = 0, n_iq = 0, n_ip = 0;
    for (size_t ub = 0; ub < r.recs.size(); ++ub) {
        const uint8_t * rec  = r.recs[ub].data();
        const q4_step & h    = r.heads[ub];
        const float *   rows = reinterpret_cast<const float *>(rec + h.off_rope);
        const float *   prow = reinterpret_cast<const float *>(rec + h.off_rope_pool);
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            const dump_rec * qn = r.log.find((int) ub, "Qcur_normed", (int) il, 0);
            const dump_rec * kn = r.log.find((int) ub, "Kcur_normed", (int) il, 0);
            const dump_rec * qc = r.log.find((int) ub, "Qcur", (int) il, 0);
            const dump_rec * kc = r.log.find((int) ub, "Kcur", (int) il, 1);  // the second: after the rotation
            if (hp.is_recr[il]) {
                CHECK(qn == nullptr && kc == nullptr);
                continue;
            }
            CHECKF(qn && kn && qc && kc, "%s: micro-batch %zu layer %u lacks a dump", what, ub, il);
            if (!(qn && kn && qc && kc)) {
                continue;
            }
            const int64_t hd = qn->ne[0];
            CHECK(qn->ne[2] == h.T && kn->ne[2] == h.T);
            for (const auto & pr : { std::make_pair(qn, qc), std::make_pair(kn, kc) }) {
                const int64_t      heads = pr.first->ne[1];
                std::vector<float> x(pr.first->data);
                for (int64_t t = 0; t < h.T; ++t) {
                    for (int64_t hh = 0; hh < heads; ++hh) {
                        q4_rope_rotate(rows + t * n_rot, n_rot, x.data() + (t * heads + hh) * hd);
                    }
                }
                size_t bad = 0;
                CHECKF(same_bits(x.data(), pr.second->data.data(), x.size(), &bad),
                       "%s: %s-%u micro-batch %zu: element %zu %.9g vs %.9g", what, pr.second->name.c_str(), il, ub,
                       bad, x[bad], pr.second->data[bad]);
                (pr.first == qn ? n_q : n_k) += x.size();
            }
            if (!hp.is_qsa(il)) {
                continue;
            }
            const q4::layer_tensors & L = m.w().layers[il];
            // indexer queries: the norm before them times idx_q_norm, rotated at the input's position
            const dump_rec * iq = r.log.find((int) ub, "indexer_q", (int) il, 0);
            CHECKF(iq != nullptr, "%s: no indexer_q-%u", what, il);
            if (iq) {
                const dump_rec * nq = r.log.last_before(iq, "norm");
                CHECK(nq && nq->data.size() == iq->data.size());
                if (nq && nq->data.size() == iq->data.size()) {
                    const std::vector<float> w     = weights(L.idx_q_norm);
                    const int64_t            idim  = iq->ne[0];
                    const int64_t            heads = iq->ne[1];
                    std::vector<float>       y(nq->data.size());
                    for (int64_t t = 0; t < h.T; ++t) {
                        for (int64_t hh = 0; hh < heads; ++hh) {
                            float * v = y.data() + (t * heads + hh) * idim;
                            for (int64_t i = 0; i < idim; ++i) {
                                v[i] = nq->data[(size_t) ((t * heads + hh) * idim + i)] * w[(size_t) i];
                            }
                            q4_rope_rotate(rows + t * n_rot, n_rot, v);
                        }
                    }
                    size_t bad = 0;
                    CHECKF(same_bits(y.data(), iq->data.data(), y.size(), &bad),
                           "%s: indexer_q-%u micro-batch %zu: element %zu %.9g vs %.9g", what, il, ub, bad, y[bad],
                           iq->data[bad]);
                    n_iq += y.size();
                }
            }
            // new pooled keys: the norm before them times idx_k_norm, rotated at [t, y, x, t] of the pool's first cell
            const dump_rec * pk = r.log.find((int) ub, "indexer_pool_k_new", (int) il, 0);
            const int32_t    nn = h.n_pools - h.pool0;
            CHECKF((pk != nullptr) == (nn > 0), "%s: indexer_pool_k_new-%u in micro-batch %zu: %d new pools", what, il,
                   ub, nn);
            if (pk && nn > 0) {
                CHECK(pk->ne[1] == nn);
                const dump_rec * np = r.log.last_before(pk, "norm");
                CHECK(np && np->data.size() == pk->data.size());
                if (np && np->data.size() == pk->data.size()) {
                    const std::vector<float> w    = weights(L.idx_k_norm);
                    const int64_t            idim = pk->ne[0];
                    std::vector<float>       y(np->data.size());
                    for (int64_t k = 0; k < pk->ne[1]; ++k) {
                        float * v = y.data() + k * idim;
                        for (int64_t i = 0; i < idim; ++i) {
                            v[i] = np->data[(size_t) (k * idim + i)] * w[(size_t) i];
                        }
                        q4_rope_rotate(prow + k * n_rot, n_rot, v);
                    }
                    size_t bad = 0;
                    CHECKF(same_bits(y.data(), pk->data.data(), y.size(), &bad),
                           "%s: indexer_pool_k_new-%u micro-batch %zu: element %zu %.9g vs %.9g", what, il, ub, bad,
                           y[bad], pk->data[bad]);
                    n_ip += y.size();
                }
            }
        }
    }
    std::printf("rope %s: %zu micro-batches; bit-equal values: Qcur %zu, Kcur %zu, indexer_q %zu, "
                "indexer_pool_k_new %zu\n",
                what, r.recs.size(), n_q, n_k, n_iq, n_ip);
    *n_vals += n_q + n_k + n_iq + n_ip;
}

void check_inputs(const q4::model & m, const run_result & r, const std::vector<span_in> & spans, const char * what) {
    const q4::hparams & hp = m.hp();
    const int64_t       E  = hp.n_embd;
    size_t              n_tok = 0, n_ple = 0;
    // the inputs of each micro-batch, again
    std::vector<const float *> embd_rows;
    for (const span_in & s : spans) {
        for (int64_t i = 0; i < s.n; ++i) {
            embd_rows.push_back(s.embd.empty() ? nullptr : s.embd.data() + i * E);
        }
    }
    size_t at = 0;
    for (size_t ub = 0; ub < r.recs.size(); ++ub) {
        const uint8_t *  rec = r.recs[ub].data();
        const q4_step &  h   = r.heads[ub];
        const float *    e   = reinterpret_cast<const float *>(rec + h.off_embd);
        const dump_rec * ie  = r.log.find((int) ub, "model.input_embed", -1, 0);
        CHECK(ie != nullptr && ie->ne[1] == h.T);
        if (ie) {
            size_t bad = 0;
            CHECKF(same_bits(e, ie->data.data(), (size_t) (h.T * E), &bad),
                   "%s: micro-batch %zu input row value %zu: %.9g vs %.9g", what, ub, bad, e[bad], ie->data[bad]);
            n_tok += (size_t) (h.T * E);
        }
        if (h.flags & q4_step_embd) {
            for (int64_t t = 0; t < h.T; ++t) {
                CHECK(std::memcmp(e + t * E, embd_rows[at + (size_t) t], (size_t) E * 4) == 0);
            }
        } else {
            CHECK(h.flags & q4_step_tok_rows);
        }
        if (hp.has_ple()) {
            const float *    pr = reinterpret_cast<const float *>(rec + h.off_ple);
            const dump_rec * pe = r.log.find((int) ub, "ple_embd", -1, 0);
            CHECK(pe != nullptr && pe->ne[1] == h.T);
            if (pe) {
                size_t bad = 0;
                CHECKF(same_bits(pr, pe->data.data(), (size_t) (h.T * E), &bad),
                       "%s: micro-batch %zu ple_embd value %zu: %.9g vs %.9g", what, ub, bad, pr[bad], pe->data[bad]);
                n_ple += (size_t) (h.T * E);
            }
        }
        at += (size_t) h.T;
    }
    std::printf("embd %s: model.input_embed %zu values, ple_embd %zu values, bit for bit\n", what, n_tok, n_ple);
}

void test_rope_and_inputs(size_t * n_vals) {
    const std::set<std::string> want = { "Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "norm", "indexer_q",
                                         "indexer_pool_k_new", "ple_embd", "model.input_embed" };
    for (const char * v : { "full", "split", "sparse", "wide" }) {
        const std::string path = k_dir + "q4tiny-" + v + ".gguf";
        if (!std::filesystem::exists(path)) {
            std::printf("rope %s: skipped (no %s)\n", v, path.c_str());
            continue;
        }
        auto m = q4::model::load(path);
        struct cfg {
            uint32_t U;
            int      n1, pic, n2;
        };
        const std::vector<cfg> cfgs = std::string(v) == "full"
                                          ? std::vector<cfg>{ { 1, 9, 6, 4 }, { 7, 23, 12, 9 }, { 64, 300, 150, 150 } }
                                          : std::vector<cfg>{ { 7, 23, 12, 9 }, { 64, 100, 40, 60 } };
        for (const cfg & c : cfgs) {
            const auto        spans = make_spans(*m, c.n1, c.pic, c.n2, 1234u + c.U);
            const run_result  r     = run(*m, spans, c.U, true, want);
            const std::string what  = std::string(v) + " U=" + std::to_string(c.U) + " (" +
                                     std::to_string(c.n1 + c.pic + c.n2) + " inputs)";
            check_rope(*m, r, what.c_str(), n_vals);
            check_inputs(*m, r, spans, what.c_str());
        }
    }

    // "zyxt": a copy of q4tiny-full with rope.section_order = "zyxt"
    const std::string src = k_dir + "q4tiny-full.gguf";
    if (!std::filesystem::exists(src)) {
        std::printf("zyxt: skipped (no %s)\n", src.c_str());
        return;
    }
    const std::string dst = (std::filesystem::temp_directory_path() / "q4_test_dev_step_zyxt.gguf").string();
    auto              m0  = q4::model::load(src);
    if (!gguf_add_string_kv(src, dst, m0->hp().arch + ".rope.section_order", "zyxt")) {
        std::fprintf(stderr, "FAIL: could not write %s\n", dst.c_str());
        ++g_fail;
        return;
    }
    {
        auto                 m  = q4::model::load(dst);
        const q4_rope_params rp = q4_rope_params_of(*m);
        CHECK(rp.zyxt && !q4_rope_params_of(*m0).zyxt);
        for (const uint32_t U : { 1u, 7u }) {
            const auto        spans = make_spans(*m, 9, 13, 5, 99u + U);
            const run_result  r     = run(*m, spans, U, true, want);
            const std::string what  = "full-zyxt U=" + std::to_string(U);
            check_rope(*m, r, what.c_str(), n_vals);
            check_inputs(*m, r, spans, what.c_str());
            // the swap matters: an embedding row's rows differ from those at its unswapped position
            int differ = 0;
            for (size_t ub = 0; ub < r.recs.size(); ++ub) {
                const q4_step & h = r.heads[ub];
                if (!(h.flags & q4_step_embd)) {
                    continue;
                }
                const int32_t * pin  = reinterpret_cast<const int32_t *>(r.recs[ub].data() + h.off_pin);
                const float *   rows = reinterpret_cast<const float *>(r.recs[ub].data() + h.off_rope);
                for (int64_t t = 0; t < h.T; ++t) {
                    std::vector<float> plain((size_t) rp.n_rot);
                    q4_rope_row(rp, pin + t * 4, plain.data());
                    differ += std::memcmp(plain.data(), rows + t * rp.n_rot, (size_t) rp.n_rot * 4) != 0;
                    int32_t pr[4];
                    q4_input_pos(rp, true, pin + t * 4, pr);
                    CHECK(pr[0] == pin[t * 4 + 3] && pr[1] == pin[t * 4 + 1] && pr[2] == pin[t * 4 + 2] &&
                          pr[3] == pin[t * 4 + 0]);
                }
            }
            CHECK(differ > 0);
            std::printf("zyxt U=%u: %d embedding rows whose rows differ from the unswapped position\n", U, differ);
        }
    }
    std::filesystem::remove(dst);
}

void test_builder_inputs() {
    const std::string path = k_dir + "q4tiny-full.gguf";
    if (!std::filesystem::exists(path)) {
        std::printf("inputs: skipped (no %s)\n", path.c_str());
        return;
    }
    auto              m = q4::model::load(path);
    q4_step_options   opt;
    q4_step_builder   b(*m, 8, true, opt, nullptr);
    q4_cells          cells;
    std::vector<uint8_t> buf(b.layout().bytes + 16);
    uint8_t *            rec = buf.data();
    while (reinterpret_cast<uintptr_t>(rec) % 16 != 0) {
        ++rec;
    }
    std::vector<int32_t> toks = { 1, 2, 3, 4, 5 };
    q4_step_input        in;
    in.T      = 5;
    in.tokens = toks.data();
    in.n_out  = 1;
    b.build(cells, in, rec);
    CHECK(cells.size() == 5 && cells.pos_max() == 4);

    const auto unchanged = [&](const q4_step_input & bad) {
        const int64_t n = cells.size();
        const bool    t = throws([&] { b.build(cells, bad, rec); });
        return t && cells.size() == n && cells.pos_max() == 4;
    };
    q4_step_input x = in;
    x.T             = 0;
    CHECK(unchanged(x));
    x   = in;
    x.T = 9;  // over the capacity
    std::vector<int32_t> nine(9, 1);
    x.tokens = nine.data();
    CHECK(unchanged(x));
    x                         = in;
    std::vector<int32_t> oov  = { 1, (int32_t) m->hp().n_vocab };
    x.T                       = 2;
    x.tokens                  = oov.data();
    CHECK(unchanged(x));
    x                         = in;
    std::vector<int32_t> back = { 4 };
    x.T                       = 1;
    x.pos                     = back.data();  // not after the last position
    CHECK(unchanged(x));
    x       = in;
    x.n_out = 6;
    CHECK(unchanged(x));
    x                         = in;
    std::vector<int32_t> outs = { 3, 2 };
    x.n_out                   = 2;
    x.out                     = outs.data();
    CHECK(unchanged(x));
    x = in;
    std::vector<float> rows(5 * m->hp().n_embd, 0.5f);
    x.embd = rows.data();  // both tokens and rows
    CHECK(unchanged(x));
    x.tokens = nullptr;  // rows without positions
    CHECK(unchanged(x));
    CHECK(throws([&] { b.build(cells, in, rec + 4); }));  // misaligned record
    x      = in;
    x.slot = -1;  // before the state block
    CHECK(unchanged(x));
    int n_bad = 10;
    {
        // the MTP flag on a builder without MTP room; a slot past n_slots
        q4_step_options o2;
        o2.n_slots = 4;
        q4_step_builder      b2(*m, 8, false, o2, nullptr);
        std::vector<uint8_t> buf2(b2.layout().bytes + 16);
        uint8_t *            rec2 = buf2.data();
        while (reinterpret_cast<uintptr_t>(rec2) % 16 != 0) {
            ++rec2;
        }
        const auto unchanged2 = [&](const q4_step_input & bad) {
            const int64_t n = cells.size();
            const bool    t = throws([&] { b2.build(cells, bad, rec2); });
            return t && cells.size() == n && cells.pos_max() == 4;
        };
        x       = in;
        x.flags = q4_step_mtp;
        CHECK(unchanged2(x));
        x      = in;
        x.slot = 4;
        CHECK(unchanged2(x));
        x.slot = 3;  // the last slot is fine
        q4_cells c3 = cells;
        CHECK(!throws([&] { b2.build(c3, x, rec2); }) && c3.size() == 10);
        n_bad += 2;
    }
    {
        // a cache over another table with the same head size is refused by the constructor
        const q4_ple_table   own = q4_ple_table_of(*m);
        std::vector<uint8_t> other((size_t) (10 * own.head_dim * 4), 0);
        q4_ple_table         t2 = own;
        t2.data                 = other.data();
        t2.n_rows               = 10;
        t2.type                 = q4::T_F32;
        t2.row_bytes            = (uint64_t) own.head_dim * 4;
        t2.has_scale            = false;
        q4_ple_cache foreign(t2, 4, false);
        CHECK(throws([&] { q4_step_builder bf(*m, 8, true, opt, &foreign); }));
        q4_ple_cache mine(own, 64, false);
        CHECK(!throws([&] { q4_step_builder bm(*m, 8, true, opt, &mine); }));
    }

    // a record depends only on its inputs: the same step into buffers of different garbage
    std::vector<uint8_t> b1(b.layout().bytes + 16, 0xab), b2(b.layout().bytes + 16, 0xcd);
    uint8_t *            r1 = b1.data();
    uint8_t *            r2 = b2.data();
    while (reinterpret_cast<uintptr_t>(r1) % 16 != 0) {
        ++r1;
    }
    while (reinterpret_cast<uintptr_t>(r2) % 16 != 0) {
        ++r2;
    }
    q4_cells             c1 = cells, c2 = cells;
    std::vector<int32_t> t3 = { 7, 8, 9 };
    std::vector<float>   mh(m->hp().hc_dim(), 0.25f);
    q4_step_input        s;
    s.T      = 3;
    s.tokens = t3.data();
    s.n_out  = 3;
    s.mtp_h  = mh.data();
    s.slot   = 2;
    s.flags  = q4_step_mtp;
    const q4_step h1 = b.build(c1, s, r1);
    const q4_step h2 = b.build(c2, s, r2);
    CHECK(std::memcmp(r1, r2, b.layout().bytes) == 0);
    CHECK(h1.T == 3 && h1.n0 == 5 && h1.slot == 2 && h1.n_out == 3 && (h1.flags & q4_step_mtp) && h2.n0 == 5);
    const int32_t * outr = reinterpret_cast<const int32_t *>(r1 + h1.off_out);
    CHECK(outr[0] == 0 && outr[1] == 1 && outr[2] == 2);
    CHECK(std::memcmp(r1 + h1.off_mtp_h, mh.data(), mh.size() * 4) == 0);
    // pools: q4tiny-full has kp = 4; cells 0..7 after the step: two complete pools, the second new
    CHECK(h1.n_pools == 2 && h1.pool0 == 1);
    // Compare the active bytes of a compact verify step against an independent full-layout
    // step. Cross a pool boundary and finish the compact PLE gather after the draft overlap.
    q4_step_options short_opt;
    short_opt.zero_tail = false;
    short_opt.tok_rows  = true;
    q4_step_builder short_b(*m, 8, false, short_opt, nullptr);
    s.flags = 0;
    s.mtp_h = nullptr;
    c1 = c2 = cells;
    const auto full = short_b.build(c1, s, r1);
    const auto tiny = short_b.build(c2, s, r2, true, true);
    short_b.predecode_last_ple();
    short_b.finish_ple(s.T, r2);
    CHECK(tiny.off_out < full.off_out);
    CHECK(tiny.n_pools == 2 && tiny.pool0 == 1);
    const size_t e = (size_t) m->hp().n_embd, rot = (size_t) short_b.layout().dims.n_rot;
    CHECK(std::memcmp(r1 + full.off_tok, r2 + tiny.off_tok, s.T * 4) == 0);
    CHECK(std::memcmp(r1 + full.off_pin, r2 + tiny.off_pin, s.T * 16) == 0);
    CHECK(std::memcmp(r1 + full.off_rope, r2 + tiny.off_rope, s.T * rot * 4) == 0);
    CHECK(std::memcmp(r1 + full.off_rope_pool, r2 + tiny.off_rope_pool, rot * 4) == 0);
    CHECK(std::memcmp(r1 + full.off_embd, r2 + tiny.off_embd, s.T * e * 4) == 0);
    CHECK(std::memcmp(r1 + full.off_ple, r2 + tiny.off_ple, s.T * e * 4) == 0);
    CHECK(std::memcmp(r1 + full.off_out, r2 + tiny.off_out, s.n_out * 4) == 0);
    std::printf("inputs: %d bad steps refused with the cells unchanged, a foreign PLE cache refused; records equal "
                "over different garbage\n",
                n_bad);
}

bool has_qsa(const q4::hparams & hp) {
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if (hp.is_qsa(il)) {
            return true;
        }
    }
    return false;
}

void test_state_kv() {
    for (const char * v : { "full", "split", "sparse", "wide" }) {
        const std::string path = k_dir + "q4tiny-" + v + ".gguf";
        if (!std::filesystem::exists(path)) {
            continue;
        }
        auto                m  = q4::model::load(path);
        const q4::hparams & hp = m->hp();
        for (int mtp = 0; mtp < 2; ++mtp) {
            // the unfinished pools' raw keys are in the KV type (3.6, 3.7); the rest is FP32
            for (uint32_t skv : { (uint32_t) q4::T_F32, (uint32_t) q4::T_F16, (uint32_t) q4::T_Q8_0 }) {
                if (skv == q4::T_Q8_0 && has_qsa(hp) && hp.indexer_head_size % 32 != 0) {
                    CHECK(throws([&] { q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, mtp, skv); }));
                    continue;
                }
                const q4_state_layout S = q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, mtp, skv);
                uint64_t              want = 0;
                std::vector<std::pair<uint64_t, uint64_t>> parts;
                const auto add = [&](uint64_t off, uint64_t bytes) {
                    if (off == q4_none) {
                        return;
                    }
                    CHECK(off % 256 == 0);
                    parts.emplace_back(off, bytes);
                    want += bytes;
                };
                const uint32_t n_layers = mtp ? hp.n_layer_all : hp.n_layer;
                for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
                    const bool on = il < n_layers;
                    CHECK((S.conv[il] != q4_none) == (on && hp.is_recr[il] != 0));
                    CHECK((S.pool[il] != q4_none) == (on && hp.is_qsa(il)));
                    add(S.conv[il], hp.gdn_conv_state_floats() * 4);
                    add(S.ssm[il], hp.gdn_ssm_state_floats() * 4);
                    if (S.pool[il] != q4_none) {
                        add(S.pool[il], (uint64_t) hp.kpool * q4::row_bytes(skv, hp.indexer_head_size));
                    }
                }
                CHECK((S.ple_hist != q4_none) == hp.has_ple());
                add(S.ple_hist, hp.ple_state_floats() * 4);
                add(S.last_h, hp.hc_dim() * 4);
                std::sort(parts.begin(), parts.end());
                for (size_t i = 1; i < parts.size(); ++i) {
                    CHECK(parts[i - 1].first + parts[i - 1].second <= parts[i].first);
                }
                CHECK(!parts.empty() && parts.back().first + parts.back().second <= S.slot_bytes);
                if (skv == q4::T_F16) {
                    std::printf("state %s%s f16: slot %llu bytes (%llu bytes of state)\n", v, mtp ? " +mtp" : "",
                                (unsigned long long) S.slot_bytes, (unsigned long long) want);
                }
            }
        }
        // a split: [0, k) and [k, n) hold every trunk layer's part once
        const int32_t   k = (int32_t) hp.n_layer / 2;
        q4_state_layout A = q4_plan_state(hp, 0, k, false, false, q4::T_F16),
                        B = q4_plan_state(hp, k, (int32_t) hp.n_layer, true, false, q4::T_F16);
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            CHECK(((A.conv[il] != q4_none) + (B.conv[il] != q4_none)) == (hp.is_recr[il] ? 1 : 0));
        }
        CHECK(A.last_h == q4_none && B.last_h != q4_none);

        for (uint32_t kv : { (uint32_t) q4::T_F32, (uint32_t) q4::T_F16, (uint32_t) q4::T_Q8_0 }) {
            if (kv == q4::T_Q8_0 && (hp.head_dim % 32 != 0 || (has_qsa(hp) && hp.indexer_head_size % 32 != 0))) {
                CHECK(throws([&] { q4_plan_kv(hp, 0, (int32_t) hp.n_layer, false, kv); }));
                continue;
            }
            const q4_kv_layout K = q4_plan_kv(hp, 0, (int32_t) hp.n_layer, true, kv);
            CHECK(K.page_cells % 256 == 0 && (hp.kpool == 0 || K.page_cells % (int32_t) hp.kpool == 0));
            const uint64_t rb = q4_kv_row_bytes(kv, (int32_t) hp.head_dim);
            CHECK(rb == q4::row_bytes(kv, hp.head_dim) && rb == q4a_kv_row_bytes(kv, (int32_t) hp.head_dim));
            std::vector<std::pair<uint64_t, uint64_t>> parts;
            for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
                if (hp.is_recr[il]) {
                    CHECK(K.k_off[il] == q4_none);
                    continue;
                }
                const uint64_t kvb = (uint64_t) K.page_cells * hp.n_head_kv[il] * rb;
                parts.emplace_back(K.k_off[il], kvb);
                parts.emplace_back(K.v_off[il], kvb);
                if (hp.is_qsa(il)) {
                    parts.emplace_back(K.kp_off[il], (uint64_t) (K.page_cells / hp.kpool) *
                                                         q4::row_bytes(kv, hp.indexer_head_size));
                }
            }
            std::sort(parts.begin(), parts.end());
            for (size_t i = 0; i < parts.size(); ++i) {
                CHECK(parts[i].first % 256 == 0);
                CHECK(i == 0 || parts[i - 1].first + parts[i - 1].second <= parts[i].first);
            }
            CHECK(parts.back().first + parts.back().second <= K.page_bytes);

            // q4a_common.h's addresses on a page table
            q4_kv_pages pages(8, K.page_cells, 2, 4);
            CHECK(pages.reserve(1, 3 * (int64_t) K.page_cells - 5));
            for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
                if (hp.is_recr[il]) {
                    continue;
                }
                q4a_kv a{};
                a.pages      = reinterpret_cast<uint8_t *>((uintptr_t) 0x100000);
                a.page_bytes = K.page_bytes;
                a.page_cells = K.page_cells;
                a.page_tab   = pages.table().data();
                a.max_pages  = 4;
                a.k_off      = K.k_off[il];
                a.v_off      = K.v_off[il];
                a.kp_off     = K.kp_off[il];
                a.kv_type    = kv;
                a.nkv        = (int32_t) hp.n_head_kv[il];
                a.hd         = (int32_t) hp.head_dim;
                for (int32_t c : { 0, 1, K.page_cells - 1, K.page_cells, 2 * K.page_cells + 7 }) {
                    const int32_t p = pages.page(1, c);
                    for (int32_t hh = 0; hh < a.nkv; ++hh) {
                        const uint64_t want = 0x100000 + (uint64_t) p * K.page_bytes + K.k_off[il] +
                                              ((uint64_t) (c % K.page_cells) * a.nkv + hh) * rb;
                        CHECK((uint64_t) reinterpret_cast<uintptr_t>(q4a_k_row(a, 1, c, hh)) == want);
                        CHECK((uint64_t) reinterpret_cast<uintptr_t>(q4a_v_row(a, 1, c, hh)) ==
                              want - K.k_off[il] + K.v_off[il]);
                    }
                    if (hp.is_qsa(il)) {
                        const int32_t kp = (int32_t) hp.kpool;
                        const int32_t pk = c / kp;
                        const uint64_t want = 0x100000 + (uint64_t) pages.page(1, pk * kp) * K.page_bytes +
                                              K.kp_off[il] +
                                              (uint64_t) ((pk * kp % K.page_cells) / kp) *
                                                  q4::row_bytes(kv, hp.indexer_head_size);
                        CHECK((uint64_t) reinterpret_cast<uintptr_t>(
                                  q4a_pool_key(a, 1, pk, kp, (int32_t) hp.indexer_head_size)) == want);
                    }
                }
            }
            if (kv == q4::T_F16) {
                std::printf("kv %s f16: page %d cells, %llu bytes; %.1f bytes per input\n", v, K.page_cells,
                            (unsigned long long) K.page_bytes, (double) K.page_bytes / K.page_cells);
            }
        }
        CHECK(throws([&] { q4_plan_kv(hp, 0, (int32_t) hp.n_layer, false, q4::T_Q4_0); }));
        CHECK(throws([&] { q4_plan_state(hp, 0, (int32_t) hp.n_layer + 1, true, false, q4::T_F16); }));
        CHECK(throws([&] { q4_plan_state(hp, 0, (int32_t) hp.n_layer, true, false, q4::T_Q4_0); }) ||
              !has_qsa(hp));
    }
    static_assert((uint32_t) q4a_kv_f32 == (uint32_t) q4::T_F32 && (uint32_t) q4a_kv_f16 == (uint32_t) q4::T_F16 &&
                      (uint32_t) q4a_kv_q8_0 == (uint32_t) q4::T_Q8_0,
                  "q4a_common.h KV type ids");

    // the page bookkeeping against a model: random reserve / truncate / copy
    std::mt19937 rng(3);
    for (int it = 0; it < 50; ++it) {
        const int32_t n_pages = 1 + (int32_t) (rng() % 12), slots = 1 + (int32_t) (rng() % 4), maxp = 1 + (int32_t) (rng() % 6);
        const int32_t P       = 256;
        q4_kv_pages   pg(n_pages, P, slots, maxp);
        std::vector<int64_t> len((size_t) slots, 0);
        for (int op = 0; op < 200; ++op) {
            const int32_t  s   = (int32_t) (rng() % (uint32_t) slots);
            const uint64_t ver = pg.version();
            switch (rng() % 3) {
                case 0: {
                    const int64_t n  = (int64_t) (rng() % (uint32_t) (P * 7));
                    const bool    ok = pg.reserve(s, n);
                    const int64_t need = (n + P - 1) / P;
                    if (ok) {
                        len[(size_t) s] = std::max<int64_t>(len[(size_t) s], need);
                    } else {
                        CHECK(need > maxp || need - pg.n_pages(s) > pg.n_free() || pg.version() == ver);
                    }
                    break;
                }
                case 1: {
                    const int64_t n = (int64_t) (rng() % (uint32_t) (P * 7));
                    pg.truncate(s, n);
                    len[(size_t) s] = std::min<int64_t>(len[(size_t) s], (n + P - 1) / P);
                    break;
                }
                default: {
                    const int32_t d = (int32_t) (rng() % (uint32_t) slots);
                    try {
                        const auto pairs = pg.copy(s, d);
                        CHECK((int64_t) pairs.size() == (s == d ? 0 : len[(size_t) s]));
                        if (s != d) {
                            len[(size_t) d] = len[(size_t) s];
                        }
                    } catch (const q4::error &) {
                        // refused before anything changed: dst keeps its pages (a restore point is not lost)
                        CHECK(pg.version() == ver && pg.n_pages(d) == len[(size_t) d]);
                    }
                }
            }
            // every slot holds its pages; no page twice; the free list holds the rest
            std::vector<int> seen((size_t) n_pages, 0);
            int              used = 0;
            for (int32_t q = 0; q < slots; ++q) {
                CHECK(pg.n_pages(q) == len[(size_t) q]);
                for (int32_t k = 0; k < maxp; ++k) {
                    const int32_t p = pg.table()[(size_t) q * (size_t) maxp + (size_t) k];
                    CHECK((p >= 0) == (k < pg.n_pages(q)));
                    if (p >= 0) {
                        CHECK(p < n_pages && seen[(size_t) p]++ == 0);
                        ++used;
                    }
                }
            }
            CHECK(used + pg.n_free() == n_pages);
        }
    }
    {
        // a copy the pool cannot hold leaves dst as it was; one that fits only with dst's own pages succeeds
        q4_kv_pages pg(4, 256, 3, 4);
        CHECK(pg.reserve(0, 3 * 256) && pg.reserve(1, 256) && pg.n_free() == 0);
        CHECK(throws([&] { pg.copy(0, 1); }));  // 3 pages wanted: dst's 1 and none free
        CHECK(pg.n_pages(1) == 1 && pg.n_pages(0) == 3 && pg.n_free() == 0);
        CHECK(pg.copy(1, 0).size() == 1 && pg.n_pages(0) == 1 && pg.n_free() == 2);  // fits with dst's own pages
    }
    std::printf("pages: 50 random runs of 200 reserve / truncate / copy against a model\n");
}

// q4_dev_wait over a fake event that completes after a number of polls
struct poll_ops : q4_dev_ops {
    int polls = 0, ready_after = 0;
    int n_devices() const override { return 1; }
    q4_dev_info info(int) const override { return {}; }
    void * alloc(int, size_t n, q4_mem) override { return ::operator new(n); }
    void release(int, void * p, q4_mem) override { ::operator delete(p); }
    void copy(const q4_launch &, void *, const void *, size_t) override {}
    void copy_peer(int, void *, int, const void *, size_t) override {}
    void fill(const q4_launch &, void *, int, size_t) override {}
    int  event_record(const q4_launch &) override { return 0; }
    void event_wait(const q4_launch &, int) override {}
    bool event_done(int) override { return ++polls > ready_after; }
    void event_free(int) override {}
    void sync(const q4_launch &) override {}
    void graph_begin(const q4_launch &) override {}
    int  graph_end(const q4_launch &) override { return 0; }
    void graph_launch(const q4_launch &, int) override {}
    void graph_free(int) override {}
#define Q4_STUB(name, arg) \
    void name(const q4_launch &, const arg &) override { throw q4::error("stub"); }
    Q4_DEV_FAMILIES(Q4_STUB)
#undef Q4_STUB
};

void test_wait_and_arena() {
    poll_ops ops;
    ops.ready_after = 1000;
    const auto t0   = std::chrono::steady_clock::now();
    q4_dev_wait(ops, 0);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ops.polls == 1001);
    std::printf("wait: %d polls in %.2f ms\n", ops.polls, ms);

    // the sleep phase: an event done about 8 ms after the first poll; the largest gap between two polls must stay at
    // most 1.5 ms (design 3.8: never more than about 1 ms between polls). Three tries, against scheduler noise on a
    // loaded machine.
    struct timed_ops : poll_ops {
        std::vector<std::chrono::steady_clock::time_point> at;
        bool event_done(int) override {
            at.push_back(std::chrono::steady_clock::now());
            return at.back() - at.front() >= std::chrono::milliseconds(8);
        }
    };
    double worst = 1e9;
    size_t n_polls = 0;
    for (int attempt = 0; attempt < 3 && worst > 1.5; ++attempt) {
        timed_ops tops;
        tops.at.reserve(1 << 20);
        q4_dev_wait(tops, 0);
        double gap = 0;
        for (size_t i = 1; i < tops.at.size(); ++i) {
            gap = std::max(gap, std::chrono::duration<double, std::milli>(tops.at[i] - tops.at[i - 1]).count());
        }
        worst   = std::min(worst, gap);
        n_polls = tops.at.size();
    }
    CHECK(worst <= 1.5);
    std::printf("wait: sleep phase, largest gap between polls %.3f ms (%zu polls over 8 ms)\n", worst, n_polls);

    q4_arena a(ops, 0, q4_mem::device, 4096);
    uint8_t * p1 = static_cast<uint8_t *>(a.take(100));
    uint8_t * p2 = static_cast<uint8_t *>(a.take(10, 16));
    uint8_t * p3 = static_cast<uint8_t *>(a.take(5000));  // larger than a chunk: its own
    uint8_t * p4 = static_cast<uint8_t *>(a.take(64, 1024));
    CHECK(reinterpret_cast<uintptr_t>(p1) % 256 == 0 && reinterpret_cast<uintptr_t>(p2) % 16 == 0);
    CHECK(reinterpret_cast<uintptr_t>(p3) % 256 == 0 && reinterpret_cast<uintptr_t>(p4) % 1024 == 0);
    CHECK(p2 >= p1 + 100 && a.n_chunks() >= 2);
    a.reset();
    CHECK(a.take(100) == p1 && a.take(10, 16) == p2 && a.take(5000) == p3 && a.take(64, 1024) == p4);
    CHECK(throws([&] { a.take(8, 3); }));
}

void test_tc_budget() {
    const std::string path = "bench/qwen4moe/q4tiny-full.gguf";
    if (!std::ifstream(path)) {
        return;
    }
    auto               m       = q4::model::load(path);
    const q4_tc_budget b_small = q4_dev_tc_budget(*m, 8, 64, true, false);
    CHECK(b_small.bytes() == 0);
    const q4_tc_budget b_nohead = q4_dev_tc_budget(*m, 2048, 131072, false, false);
    const q4_tc_budget b_2048   = q4_dev_tc_budget(*m, 2048, 131072, true, false);
    CHECK(b_2048.w16 == (32ULL << 20));  // clamped at 32M uint16s (64 MiB each for w16 and w16_lo)
    CHECK(b_2048.x16 >= b_2048.x16_lo && b_2048.x16_lo > 0);
    CHECK(b_2048.wr >= b_nohead.wr && b_2048.wr <= 32768ULL);
    CHECK(b_2048.cs > 0 && b_2048.hcg > 0);
    const uint64_t expect_bytes = (2u * b_2048.w16 + b_2048.x16 + b_2048.x16_lo) * sizeof(uint16_t) +
                                  (b_2048.wr + b_2048.cs + b_2048.hcg) * sizeof(float);
    CHECK(b_2048.bytes() == expect_bytes);
    const q4_tc_budget b_mtp = q4_dev_tc_budget(*m, 2048, 131072, true, true);
    CHECK(b_mtp.x16_lo >= b_2048.x16_lo);
    CHECK(b_mtp.bytes() >= b_2048.bytes());
    std::printf("tc_budget: T=2048 ctx=131072 -> %.1f MiB (non-head %.1f MiB, with MTP %.1f MiB)\n",
                (double) b_2048.bytes() / (1024.0 * 1024.0), (double) b_nohead.bytes() / (1024.0 * 1024.0),
                (double) b_mtp.bytes() / (1024.0 * 1024.0));
}

void test_slab_upload() {
    const std::string path = "bench/qwen4moe/q4tiny-full.gguf";
    if (!std::ifstream(path)) {
        return;
    }
    auto m = q4::model::load(path);
    struct slab_ops : poll_ops {
        uint64_t max_alloc_bytes = 1ULL << 30;
        size_t   dev_allocs      = 0;
        size_t   live_dev_allocs = 0;
        uint64_t largest_dev     = 0;
        q4_dev_info info(int) const override {
            q4_dev_info di;
            di.max_alloc = max_alloc_bytes;
            return di;
        }
        void * alloc(int, size_t n, q4_mem kind) override {
            if (kind == q4_mem::device) {
                ++dev_allocs;
                ++live_dev_allocs;
                largest_dev = std::max<uint64_t>(largest_dev, (uint64_t) n);
            }
            return ::operator new(n);
        }
        void release(int, void * p, q4_mem kind) override {
            if (kind == q4_mem::device && p != nullptr) {
                --live_dev_allocs;
            }
            ::operator delete(p);
        }
        void copy(const q4_launch &, void * dst, const void * src, size_t n) override { std::memcpy(dst, src, n); }
    };

    // Case 1: split-tier tables with large max_alloc -> all raw matrices, experts, and tables pack into 1 raw slab
    // (plus 1 vector pool), matching p.dev_bytes[0] with zero per-tensor fragmentation.
    q4w_options wo;
    wo.expert_tables = true;
    q4w_plan p       = q4w_make_plan(*m, wo);
    size_t   n_exp_tensors = 0;
    size_t   n_res_total   = 0;
    uint64_t max_item      = 0;
    for (q4w_layer & L : p.host.layers) {
        for (size_t x = 0; x < L.expert_tier.size(); ++x) {
            if ((x & 1u) != 0) {
                L.expert_tier[x] = q4w_tier::ram;
            }
        }
    }
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::raw) {
            if (e.experts && e.slots) {
                ++n_exp_tensors;
                const uint64_t stride = (e.expert_bytes + 255u) & ~uint64_t{255};
                max_item              = std::max(max_item, stride);
                for (q4w_tier t : p.host.layers[(size_t) e.layer].expert_tier) {
                    n_res_total += (t == q4w_tier::vram ? 1u : 0u);
                }
            } else {
                max_item = std::max<uint64_t>(max_item, (e.bytes + 255u) & ~uint64_t{255});
            }
        }
    }
    CHECK(n_exp_tensors > 0 && n_res_total > 2 * n_exp_tensors);

    slab_ops ops1;
    q4w_upload(ops1, p);
    bool has_vec = false;
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind == q4w_kind::vec) {
            has_vec = true;
        }
    }
    CHECK(ops1.dev_allocs == (has_vec ? 2u : 1u));
    for (const q4w_tensor & e : p.tensors) {
        if (e.kind != q4w_kind::raw) {
            continue;
        }
        if (!e.experts || !e.slots) {
            CHECK(e.dptr != nullptr);
            CHECK(std::memcmp(e.dptr, e.t->data, (size_t) e.bytes) == 0);
            continue;
        }
        const auto &   tiers  = p.host.layers[(size_t) e.layer].expert_tier;
        const uint64_t stride = (e.expert_bytes + 255u) & ~uint64_t{255};
        uint8_t *      base   = nullptr;
        uint64_t       k      = 0;
        for (size_t x = 0; x < tiers.size(); ++x) {
            if (tiers[x] == q4w_tier::vram) {
                CHECK(e.expert_ptrs[x] != nullptr);
                if (base == nullptr) {
                    base = e.expert_ptrs[x];
                }
                CHECK(e.expert_ptrs[x] == base + k * stride);
                CHECK(std::memcmp(e.expert_ptrs[x], e.t->data + (uint64_t) x * e.expert_bytes,
                                  (size_t) e.expert_bytes) == 0);
                ++k;
            } else {
                CHECK(e.expert_ptrs[x] == nullptr);
            }
        }
        CHECK(e.dtable != nullptr);
        std::vector<uint64_t> tab(tiers.size(), 0);
        std::memcpy(tab.data(), e.dtable, tiers.size() * sizeof(uint64_t));
        for (size_t x = 0; x < tiers.size(); ++x) {
            CHECK(tab[x] == (uint64_t) (uintptr_t) e.expert_ptrs[x]);
        }
    }
    q4w_release(ops1, p);
    CHECK(ops1.live_dev_allocs == 0);

    // Case 2: tight max_alloc (2 * max_item) -> splits cleanly into multiple bounded slabs <= max_alloc, byte-exact.
    q4w_plan p2 = q4w_make_plan(*m, wo);
    for (q4w_layer & L : p2.host.layers) {
        for (size_t x = 0; x < L.expert_tier.size(); ++x) {
            if ((x & 1u) != 0) {
                L.expert_tier[x] = q4w_tier::ram;
            }
        }
    }
    slab_ops ops2;
    ops2.max_alloc_bytes = 2u * max_item;
    q4w_upload(ops2, p2);
    CHECK(ops2.largest_dev <= ops2.max_alloc_bytes);
    CHECK(ops2.dev_allocs > ops1.dev_allocs && ops2.dev_allocs < n_res_total);
    for (const q4w_tensor & e : p2.tensors) {
        if (e.kind != q4w_kind::raw) {
            continue;
        }
        if (!e.experts || !e.slots) {
            CHECK(e.dptr != nullptr);
            CHECK(std::memcmp(e.dptr, e.t->data, (size_t) e.bytes) == 0);
            continue;
        }
        const auto & tiers = p2.host.layers[(size_t) e.layer].expert_tier;
        for (size_t x = 0; x < tiers.size(); ++x) {
            if (tiers[x] == q4w_tier::vram) {
                CHECK(e.expert_ptrs[x] != nullptr);
                CHECK(std::memcmp(e.expert_ptrs[x], e.t->data + (uint64_t) x * e.expert_bytes,
                                  (size_t) e.expert_bytes) == 0);
            }
        }
    }
    q4w_release(ops2, p2);
    CHECK(ops2.live_dev_allocs == 0);
    std::printf("slab_upload: %zu resident experts across %zu tensors -> %zu allocs (tight max_alloc -> %zu, max %.1f KiB)\n",
                n_res_total, n_exp_tensors, ops1.dev_allocs, ops2.dev_allocs, (double) ops2.largest_dev / 1024.0);
}

}  // namespace

int main() {
    const auto t0     = std::chrono::steady_clock::now();
    size_t     n_vals = 0;
    try {
        test_layout();
        test_cells();
        test_wait_and_arena();
        test_state_kv();
        test_tc_budget();
        test_slab_upload();
        test_builder_inputs();
        test_rope_and_inputs(&n_vals);
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        ++g_fail;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (g_fail) {
        std::fprintf(stderr, "test_dev_step: %d check(s) failed (%.1f s)\n", g_fail, s);
        return 1;
    }
    std::printf("test_dev_step: all checks passed (%zu RoPE values bit for bit, %.1f s)\n", n_vals, s);
    return 0;
}
