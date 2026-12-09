// Project Maya - qwen4moe
//
// The state record of one sequence, proven on the CPU reference backend (src/qwen4moe/q4_backend_cpu.cpp) with every
// tiny MoE model of bench/qwen4moe (tools/qwen4/make_tiny_gguf.py; the engine refuses the dense one), with and
// without the MTP block:
//   - a restore point at EVERY position of a run (the first, inside and at both edges of a k-pool block, after the
//     PLE's end-of-sequence id while it is still in the n-gram window, inside and at the edges of a micro-batch and
//     of a picture's rows): after seq_restore the logits of the same tokens, and of other tokens, equal a fresh
//     run's bit for bit; so do the MTP drafts;
//   - the drafting lane's use: a point, k rejected drafts appended, the point restored, the accepted token appended;
//   - a point restored onto a copy of its sequence, several times, and after the sequence moved on;
//   - the state as bytes (docs/qwen4moe/STATE.md): seq_write / seq_read and rp_write / rp_read give the same logits
//     and the same bytes again; bytes cut at any length or damaged anywhere are refused or load without a fault, and a
//     refused read leaves the sequence as it was;
//   - the Step 5 review's leftovers: an append that throws part way keeps no restore point; memory() counts the
//     pooled keys and the MTP block.
// What plan 3A lists for the record and where the CPU reference holds it (q4_ref.cpp, seq_state):
//   GDN S and conv windows ............ gdn[].ssm, gdn[].conv            uncuttable: in a restore point
//   the PLE conv window ............... ple_conv                         uncuttable: in a restore point
//   the pending h row (MTP) ........... last_h                           uncuttable: in a restore point
//   attention K/V ..................... trunk.attn[].k / .v              cut back to the point's length
//   indexer raw keys .................. trunk.attn[].kraw                cut back
//   pooled keys and the pool layout ... trunk.attn[].kpool               the complete blocks are kept; a block the
//                                                                        cut reopens is pooled again when it fills
//   per-cell token id and (t, y, x) ... trunk.cells                      cut back
//   the MTP block's K/V and indexer ... mtp.cells, mtp.attn[]            cut back (one cell per input)
// Usage: test_state (from the repository root, as ctest runs it). A model that is absent is skipped, and said so;
// the exit code is then CTest's skip code (77), not a pass.

#include "q4_backend.h"
#include "q4_model.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fail   = 0;
bool g_skipped = false;

#define CHECKF(cond, ...)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                   \
            std::fprintf(stderr, "\n");                                          \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)
#define CHECK(cond) CHECKF(cond, "%s", "")

using ids_t  = std::vector<int32_t>;
using rows_t = std::vector<float>;

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

bool same_bits(const float * a, const float * b, size_t n) {
    return std::memcmp(a, b, n * sizeof(float)) == 0;
}

// appends tokens, returning a row for every one of them
rows_t run(q4::backend & be, int32_t seq, const int32_t * t, int64_t n, int64_t chunk,
           const std::vector<int64_t> & snap_at = {}, std::vector<q4::restore_point> * snaps = nullptr) {
    rows_t             rows;
    q4::seq_input      in;
    in.n      = n;
    in.tokens = t;
    q4::append_options ao;
    ao.logits     = q4::logits_mode::all;
    ao.logits_out = &rows;
    ao.chunk      = chunk;
    ao.snap_at    = snap_at;
    const q4::append_result r = be.append(seq, in, ao);
    if (snaps) {
        *snaps = r.snaps;
    }
    return rows;
}

struct setup {
    std::string name;
    bool        mtp = false;
};

// One model, with or without its MTP block.
void state_of(const q4::model & m, const setup & su) {
    const q4::hparams & hp = m.hp();
    const uint32_t      V  = hp.n_vocab;
    const int64_t       kp = std::max<uint32_t>(1, hp.kpool);
    const char *        nm = su.name.c_str();

    q4::cpu_backend_options co;
    co.n_threads = 2;
    co.n_ctx     = 256;
    co.n_seq_max = 4;
    co.n_ubatch  = 5;  // micro-batches smaller than a k-pool block of 8 and not a divisor of 4
    co.mtp       = su.mtp;
    std::unique_ptr<q4::backend> be = q4::make_cpu_backend(m, co);
    CHECK(be->info().mtp == su.mtp && be->state_io());

    // the tokens: ordinary ids, and the PLE's end-of-sequence id twice (it cuts the n-gram window of what follows:
    // points right after it, and one to three tokens later, restore a window that still holds it)
    const int64_t L = 3 * kp + 7;
    ids_t         tok;
    for (int64_t i = 0; i < L + 6; ++i) {
        tok.push_back((int32_t) (16 + mix(1000 + (uint64_t) i) % (V - 32)));
    }
    const int32_t eos = (int32_t) hp.ple_eos_token_id;
    if (eos >= 0 && (uint32_t) eos < V) {
        tok[(size_t) (kp + 1)] = eos;
        tok[(size_t) (2 * kp)] = eos;
    }
    ids_t other;  // what a rejected draft, or an edited prompt, holds instead
    for (int64_t i = 0; i < L; ++i) {
        other.push_back((int32_t) (16 + mix(77000 + (uint64_t) i) % (V - 32)));
    }

    // the fresh run: every row, read one token at a time
    const int32_t a = be->seq_new();
    std::vector<int64_t> every;
    for (int64_t p = 1; p <= L; ++p) {
        every.push_back(p);
    }
    std::vector<q4::restore_point> rp;
    const rows_t                   fresh = run(*be, a, tok.data(), L, 1, every, &rp);
    CHECK(fresh.size() == (size_t) L * V && rp.size() == (size_t) L);
    // the same tokens in steps of 7 (micro-batches of 5 inside): the same rows, so a prompt read in chunks and a
    // decode one token at a time agree on this backend
    {
        const int32_t f = be->seq_new();
        const rows_t  r7 = run(*be, f, tok.data(), L, 7);
        CHECKF(r7.size() == fresh.size() && same_bits(r7.data(), fresh.data(), fresh.size()), "%s: steps of 7", nm);
        be->seq_free(f);
    }
    uint64_t rp_bytes = 0;
    for (const q4::restore_point & r : rp) {
        CHECKF(r.pos >= 1 && r.pos <= L && r.bytes > 0 && r.bytes == rp[0].bytes && r.bytes == be->rp_bytes_at(r.pos),
               "%s: point at %lld holds %llu bytes", nm, (long long) r.pos, (unsigned long long) r.bytes);
        rp_bytes += r.bytes;
    }
    CHECK(be->memory().restore_points == rp_bytes);

    // the fresh rows of the edited runs: tok[0..p) then other[p..): one fresh sequence per p
    const int32_t b = be->seq_new();
    const int32_t c = be->seq_new();
    int           bad_same = 0, bad_other = 0, bad_copy = 0, bad_draft = 0, bad_len = 0;
    const int64_t n_tail = 4;
    for (int64_t p = 1; p <= L; ++p) {
        // 1. the same tokens again from the point (descending p would need no re-read: ascending re-reads the rest
        //    each time, which also proves a point survives its sequence moving on and being restored elsewhere)
        be->seq_restore(a, rp[(size_t) (p - 1)].id);
        bad_len += be->seq_len(a) != p;
        if (p < L) {
            const rows_t r = run(*be, a, tok.data() + p, L - p, 3);
            bad_same += !(r.size() == (size_t) (L - p) * V && same_bits(r.data(), fresh.data() + (size_t) p * V, r.size()));
        }
        // 2. other tokens from the point, against a fresh sequence that read tok[0..p) + other
        be->seq_restore(a, rp[(size_t) (p - 1)].id);
        const rows_t ro = run(*be, a, other.data(), n_tail, 2);
        be->seq_clear(b);
        run(*be, b, tok.data(), p, 4);
        std::vector<int32_t> d_fresh, d_rest;
        if (su.mtp) {
            be->draft(b, other[0], 3, 0.0f, d_fresh);
        }
        const rows_t rf = run(*be, b, other.data(), n_tail, 1);
        bad_other += !(ro.size() == rf.size() && same_bits(ro.data(), rf.data(), rf.size()));
        // 3. onto a copy of the sequence (which now holds p + n_tail inputs, the first p the point's)
        be->seq_copy(a, c);
        be->seq_restore(c, rp[(size_t) (p - 1)].id);
        if (su.mtp) {
            // the drafts after a restore are the fresh sequence's, and drafting leaves the sequence as it was
            be->draft(c, other[0], 3, 0.0f, d_rest);
            bad_draft += d_rest != d_fresh || d_rest.empty();
        }
        const rows_t rc = run(*be, c, other.data(), n_tail, 4);
        bad_copy += !(rc.size() == rf.size() && same_bits(rc.data(), rf.data(), rf.size()));
        // a back to the whole run for the next p
        be->seq_restore(a, rp[(size_t) (p - 1)].id);
        if (p < L) {
            run(*be, a, tok.data() + p, L - p, 512);
        }
    }
    CHECKF(bad_len == 0, "%s: %d restores left another length", nm, bad_len);
    CHECKF(bad_same == 0, "%s: %d of %lld positions: the same tokens after a restore differ", nm, bad_same, (long long) L);
    CHECKF(bad_other == 0, "%s: %d of %lld positions: other tokens after a restore differ", nm, bad_other, (long long) L);
    CHECKF(bad_copy == 0, "%s: %d of %lld positions: a restore onto a copy differs", nm, bad_copy, (long long) L);
    CHECKF(bad_draft == 0, "%s: %d of %lld positions: the MTP drafts after a restore differ", nm, bad_draft, (long long) L);

    // the drafting lane: at every length n, a point, k drafts appended and verified (rows for all), the point
    // restored, one accepted token appended: its row is the fresh run's. The point is freed each time.
    {
        const uint64_t held = be->memory().restore_points;
        be->seq_clear(b);
        int bad = 0;
        for (int64_t n = 1; n < L; ++n) {
            const rows_t r1 = run(*be, b, tok.data() + (n - 1), 1, 1);
            bad += !same_bits(r1.data(), fresh.data() + (size_t) (n - 1) * V, V);
            const q4::restore_point p = be->rp_take(b);
            const int64_t           k = 1 + (n % 4);
            run(*be, b, other.data(), k, 512);  // the drafts, all rejected
            be->seq_restore(b, p.id);
            be->rp_free(p.id);
            bad += be->seq_len(b) != n;
        }
        CHECKF(bad == 0, "%s: %d draft rollbacks differ from the fresh run", nm, bad);
        CHECK(be->memory().restore_points == held);
    }

    // a point at a length the sequence no longer has is refused, and so is a point that is gone
    {
        be->seq_clear(b);
        run(*be, b, tok.data(), 2, 1);
        bool threw = false;
        try {
            be->seq_restore(b, rp[4].id);  // at 5 inputs
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw && be->seq_len(b) == 2);
        const rows_t r = run(*be, b, tok.data() + 2, 2, 1);
        CHECK(same_bits(r.data(), fresh.data() + 2 * (size_t) V, 2 * (size_t) V));
    }

    // --- the state as bytes ------------------------------------------------------------------------------------
    // a at L inputs; its bytes read into c give the same rows, and the same bytes again
    std::vector<uint8_t> sq;
    be->seq_restore(a, rp[(size_t) (L - 3)].id);  // at L - 2: a k-pool block is open unless L - 2 is a multiple
    be->seq_write(a, sq);
    const rows_t tail_a = run(*be, a, tok.data() + (L - 2), 2, 1);
    CHECK(same_bits(tail_a.data(), fresh.data() + (size_t) (L - 2) * V, 2 * (size_t) V));
    be->seq_clear(c);
    be->seq_read(c, sq.data(), sq.size());
    CHECK(be->seq_len(c) == L - 2);
    {
        std::vector<uint8_t> again;
        be->seq_write(c, again);
        CHECK(again == sq);
        const rows_t r = run(*be, c, tok.data() + (L - 2), 2, 1);
        CHECK(same_bits(r.data(), fresh.data() + (size_t) (L - 2) * V, 2 * (size_t) V));
    }
    // memory() counts what the bytes hold: the pooled keys and the MTP block included (the record adds its header
    // and one count per buffer)
    {
        be->seq_clear(b);
        be->seq_clear(c);
        be->seq_restore(a, rp[(size_t) (L - 3)].id);
        const q4::backend_memory mm = be->memory();
        CHECKF(mm.sequences <= sq.size() + 2 * mm.state_per_seq && mm.sequences + 1024 >= sq.size() + 2 * mm.state_per_seq,
               "%s: memory() says %llu bytes of sequences, the one that holds inputs writes %zu (+ 2 empty)", nm,
               (unsigned long long) mm.sequences, sq.size());
        CHECK(mm.kv_per_input > 0 && mm.state_per_seq > 0 && mm.state_per_seq <= rp[0].bytes &&
              rp[0].bytes <= mm.state_per_seq + 4096);
    }
    // a restore point through bytes: restored onto the sequence read from bytes
    {
        std::vector<uint8_t> pb;
        const int64_t        p = kp + 2;  // one past the end-of-sequence id, inside a block
        be->rp_write(rp[(size_t) (p - 1)].id, pb);
        const q4::restore_point q = be->rp_read(pb.data(), pb.size());
        CHECK(q.pos == p && q.bytes == pb.size() && q.id != rp[(size_t) (p - 1)].id);
        be->seq_read(c, sq.data(), sq.size());
        be->seq_restore(c, q.id);
        const rows_t r = run(*be, c, tok.data() + p, L - p, 4);
        CHECK(same_bits(r.data(), fresh.data() + (size_t) p * V, r.size()));
        be->rp_free(q.id);

        // damaged restore-point bytes: every cut is refused; a flipped byte is refused or loads
        int not_refused = 0;
        for (size_t cut = 0; cut < pb.size(); cut += (cut < 200 ? 1 : pb.size() / 97 + 1)) {
            try {
                const q4::restore_point x = be->rp_read(pb.data(), cut);
                be->rp_free(x.id);
                ++not_refused;
            } catch (const q4::error &) {
            }
        }
        CHECKF(not_refused == 0, "%s: %d cut restore points were read", nm, not_refused);
        const uint64_t held = be->memory().restore_points;
        for (size_t at = 0; at < std::min<size_t>(pb.size(), 160); ++at) {
            std::vector<uint8_t> d = pb;
            d[at] ^= 0x41;
            try {
                const q4::restore_point x = be->rp_read(d.data(), d.size());
                be->rp_free(x.id);
            } catch (const q4::error &) {
            }
        }
        CHECK(be->memory().restore_points == held);
    }
    // damaged sequence bytes: a cut at any length is refused and leaves the sequence as it was; a flipped byte in
    // the header or the cells is refused or loads, and never faults (run under a sanitizer in CI)
    {
        be->seq_clear(c);
        run(*be, c, tok.data(), 3, 1);
        int not_refused = 0, changed = 0;
        for (size_t cut = 0; cut < sq.size(); cut += (cut < 300 ? 1 : sq.size() / 211 + 1)) {
            try {
                be->seq_read(c, sq.data(), cut);
                ++not_refused;
            } catch (const q4::error &) {
            }
            changed += be->seq_len(c) != 3;
        }
        CHECKF(not_refused == 0 && changed == 0, "%s: %d cut states were read, %d changed the sequence", nm,
               not_refused, changed);
        const rows_t r = run(*be, c, tok.data() + 3, 1, 1);
        CHECK(same_bits(r.data(), fresh.data() + 3 * (size_t) V, V));
        std::vector<uint8_t> big = sq;
        big.push_back(0);
        bool threw = false;
        try {
            be->seq_read(c, big.data(), big.size());
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw);
        const size_t head = std::min<size_t>(sq.size(), 120 + 16 * (size_t) L + 64);
        for (size_t at = 0; at < head; ++at) {
            std::vector<uint8_t> d = sq;
            d[at] ^= (uint8_t) (1u << (at % 8));
            try {
                be->seq_read(c, d.data(), d.size());
            } catch (const q4::error &) {
            }
        }
        // a state that holds more inputs than the context is refused
        q4::cpu_backend_options small = co;
        small.n_ctx                   = L - 3;
        std::unique_ptr<q4::backend> be2 = q4::make_cpu_backend(m, small);
        const int32_t                s2  = be2->seq_new();
        threw                            = false;
        try {
            be2->seq_read(s2, sq.data(), sq.size());
        } catch (const q4::error &) {
            threw = true;
        }
        CHECK(threw && be2->seq_len(s2) == 0);
        // and one saved with the MTP block the other way
        q4::cpu_backend_options flip = co;
        flip.mtp                     = !su.mtp;
        if (!flip.mtp || m.has_mtp()) {
            std::unique_ptr<q4::backend> be3 = q4::make_cpu_backend(m, flip);
            const int32_t                s3  = be3->seq_new();
            threw                            = false;
            try {
                be3->seq_read(s3, sq.data(), sq.size());
            } catch (const q4::error &) {
                threw = true;
            }
            CHECK(threw && be3->seq_len(s3) == 0);
        }
    }

    // --- an append that throws part way keeps no restore point -------------------------------------------------
    {
        const uint64_t held = be->memory().restore_points;
        be->seq_clear(b);
        rows_t             rows;
        q4::seq_input      in;
        in.n      = 9;
        in.tokens = tok.data();
        q4::append_options ao;
        ao.logits_out = &rows;
        ao.chunk      = 2;
        ao.snap_at    = {2, 4, 9};
        ao.progress   = [](int64_t done, int64_t) -> bool {
            if (done >= 6) {
                throw q4::error("a failing step");
            }
            return true;
        };
        bool threw = false;
        try {
            be->append(b, in, ao);
        } catch (const q4::error &) {
            threw = true;
        }
        CHECKF(threw && be->memory().restore_points == held, "%s: %llu bytes of restore points leaked", nm,
               (unsigned long long) (be->memory().restore_points - held));
        // and a stop keeps the points it reached, no others
        be->seq_clear(b);
        ao.progress = [](int64_t done, int64_t) { return done < 4; };
        const q4::append_result r = be->append(b, in, ao);
        CHECK(r.n_done == 4 && r.snaps.size() == 2 && be->seq_len(b) == 4 &&
              be->memory().restore_points == held + r.snaps[0].bytes + r.snaps[1].bytes);
        for (const q4::restore_point & x : r.snaps) {
            be->rp_free(x.id);
        }
    }

    // --- a picture's rows: points inside the picture, at its edges and in the text after it ----------------------
    if (be->info().embd_input) {
        const uint32_t E  = be->info().n_embd;
        const int64_t  n0 = 5, nx = 3, ny = 2, n1 = 6;
        std::vector<float>   emb((size_t) (nx * ny) * E);
        std::vector<int32_t> pos;
        for (size_t i = 0; i < emb.size(); ++i) {
            emb[i] = (float) ((double) (mix(555 + i) >> 40) / (double) (1ull << 24) - 0.5) * 0.2f;
        }
        for (int64_t i = 0; i < nx * ny; ++i) {
            const int32_t p0 = (int32_t) n0;
            pos.push_back(p0);
            pos.push_back(p0 + (int32_t) (i / nx));
            pos.push_back(p0 + (int32_t) (i % nx));
            pos.push_back(0);
        }
        // reads text n0, the picture's rows [r0, r1), text n1; returns the rows of the final text
        auto read = [&](int32_t s, int64_t from, std::vector<q4::restore_point> * pts) {
            const int64_t total = n0 + nx * ny + n1;
            rows_t        out;
            for (int64_t i = from; i < total; ++i) {
                rows_t             row;
                q4::seq_input      in;
                q4::append_options ao;
                ao.logits     = q4::logits_mode::last;
                ao.logits_out = &row;
                in.n          = 1;
                if (i < n0) {
                    in.tokens = tok.data() + i;
                } else if (i < n0 + nx * ny) {
                    in.embd = emb.data() + (size_t) (i - n0) * E;
                    in.pos  = pos.data() + 4 * (i - n0);
                } else {
                    in.tokens = tok.data() + (i - nx * ny);
                }
                be->append(s, in, ao);
                if (pts) {
                    pts->push_back(be->rp_take(s));
                }
                if (i >= n0 + nx * ny) {
                    out.insert(out.end(), row.begin(), row.end());
                }
            }
            return out;
        };
        be->seq_clear(a);
        std::vector<q4::restore_point> pts;
        const rows_t                   want = read(a, 0, &pts);
        int                            bad  = 0;
        for (size_t i = 0; i + 1 < pts.size(); ++i) {
            be->seq_restore(a, pts[i].id);
            const rows_t  got  = read(a, pts[i].pos, nullptr);
            const size_t  skip = want.size() - got.size();
            bad += !(got.size() <= want.size() && same_bits(got.data(), want.data() + skip, got.size()));
        }
        CHECKF(bad == 0, "%s: %d of %zu positions around a picture differ after a restore", nm, bad, pts.size());
        // the picture through bytes
        std::vector<uint8_t> pic;
        be->seq_restore(a, pts[(size_t) (n0 + 3)].id);
        be->seq_write(a, pic);
        be->seq_clear(c);
        be->seq_read(c, pic.data(), pic.size());
        const rows_t got = read(c, n0 + 4, nullptr);
        CHECK(got.size() == want.size() && same_bits(got.data(), want.data(), got.size()));
        for (const q4::restore_point & x : pts) {
            be->rp_free(x.id);
        }
    }

    for (const q4::restore_point & r : rp) {
        be->rp_free(r.id);
    }
    CHECK(be->memory().restore_points == 0);
}

}  // namespace

int main() {
    const auto   t0      = std::chrono::steady_clock::now();
    const char * names[] = {"full", "split", "sparse", "wide"};  // (the dense one is not a MoE: refused)
    int          ran     = 0;
    for (const char * n : names) {
        const std::string path = std::string("bench/qwen4moe/q4tiny-") + n + ".gguf";
        std::error_code   ec;
        if (!std::filesystem::exists(path, ec)) {
            std::printf("%-12s %s is absent (tools/qwen4/make_tiny_gguf.py writes it): skipped\n", n, path.c_str());
            g_skipped = true;
            continue;
        }
        for (int mtp = 0; mtp < 2; ++mtp) {
            const int  f0 = g_fail, c0 = g_checks;
            const auto t  = std::chrono::steady_clock::now();
            setup      su;
            su.name = std::string(n) + (mtp ? "+mtp" : "");
            su.mtp  = mtp != 0;
            try {
                std::unique_ptr<q4::model> m = q4::model::load(path);
                if (mtp && !m->has_mtp()) {
                    continue;
                }
                state_of(*m, su);
                ++ran;
            } catch (const std::exception & e) {
                std::fprintf(stderr, "FAIL %s: exception: %s\n", su.name.c_str(), e.what());
                ++g_fail;
            }
            std::printf("%-12s %4d checks, %d failed, %.2f s\n", su.name.c_str(), g_checks - c0, g_fail - f0,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        }
    }
    std::printf("test_state: %d setups, %d checks, %d failed, %.2f s\n", ran, g_checks, g_fail,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_fail ? 1 : (g_skipped ? 77 : 0);
}
