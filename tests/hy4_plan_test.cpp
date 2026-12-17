// maya-hy4's --kv auto and its pictures' room where the layers are split over the GPUs (one GPU too) -
// src/hy4/hy4_plan.hpp's kv_pick: a start that fits with F16 rows (and the largest picture's room where pictures are
// on) stays as it was; then 8-bit rows with that room, F16 and 8-bit rows with a smaller picture's room, F16 rows
// text only, 8-bit rows text only; nothing that fits no way.
#include "../src/hy4/hy4_plan.hpp"

#include <set>
#include <functional>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

// a card's free VRAM against the model's own parts: `dense` + the cache (F16: `kv`, 8-bit rows: 58% of it) + a
// picture's room; `tried`: what kv_pick asked, in order ("f" / "q" the rows; "V" the largest picture's room, "v" a
// smaller one's, "-" none)
const long long kMax = 16384;   // (the tower's largest picture, in patches)
struct Card {
    double vram, dense, kv, vis;   // (vis: the largest picture's room; a smaller one's: 0.25 * vis + 0.75 * vis * n / kMax)
    std::string tried;
    double room(long long n) const { return n >= kMax ? vis : 0.25 * vis + 0.75 * vis * (double) n / (double) kMax; }
    bool operator()(bool q8, double r) {
        tried += q8 ? 'q' : 'f';
        tried += r == 0 ? '-' : r >= vis ? 'V' : 'v';
        return dense + (q8 ? 0.58 * kv : kv) + r <= vram;
    }
};

// (n_min == kMax: no smaller picture - the order of the six steps alone)
hy4::KvPick pick(Card& c, int kv, bool vision, bool vision_auto, long long n_min = kMax) {
    return hy4::kv_pick(c, kv == 1, kv < 0, vision, vision_auto, kMax, n_min, [&](long long n) { return c.room(n); });
}

}  // namespace

int main() {
    // fits with F16 rows: F16, nothing else asked (the start is the one before --kv auto reached this layout)
    for (int kv : {-1, 0}) {
        Card c{8.0, 6.0, 1.0, 0.8, ""};
        const hy4::KvPick p = pick(c, kv, true, true);
        CHECK(p.fits && !p.q8 && p.vision && p.patches == kMax);
        CHECK(c.tried == "fV");
    }
    // pictures go before the rows' precision: where F16 rows + a picture's room do not fit but 8-bit rows + the room
    // do, 8-bit rows with pictures - even where F16 rows alone would fit
    {
        Card c{7.5, 6.0, 1.0, 0.8, ""};
        const hy4::KvPick p = pick(c, -1, true, true);
        CHECK(p.fits && p.q8 && p.vision && p.patches == kMax);
        CHECK(c.tried == "fVqV");
    }
    // ... then F16 rows text only, then 8-bit rows text only (pictures not asked for by name)
    {
        Card c{7.3, 6.0, 1.0, 0.8, ""};
        const hy4::KvPick p = pick(c, -1, true, true);
        CHECK(p.fits && !p.q8 && !p.vision);
        CHECK(c.tried == "fVqVf-");
        Card d{7.3, 6.0, 2.0, 0.8, ""};
        const hy4::KvPick q = pick(d, -1, true, true);
        CHECK(q.fits && q.q8 && !q.vision);
        CHECK(d.tried == "fVqVf-q-");
        Card e{7.3, 6.0, 2.0, 0.8, ""};   // (--vision on: the room is never given up)
        const hy4::KvPick r = pick(e, -1, true, false);
        CHECK(!r.fits && !r.q8 && r.vision);
        CHECK(e.tried == "fVqV");
        Card f{7.3, 6.0, 1.0, 0.8, ""};   // (--kv f16: pictures given up, never the rows)
        const hy4::KvPick t = pick(f, 0, true, true);
        CHECK(t.fits && !t.q8 && !t.vision);
        CHECK(f.tried == "fVf-");
    }
    // a smaller picture before no picture: the most patches that fit, F16 rows before 8-bit rows
    {
        Card c{7.3, 6.0, 1.0, 0.8, ""};   // (0.3 left with F16 rows: a room of 0.2 + 0.6 * n / kMax)
        const hy4::KvPick p = pick(c, -1, true, true, 1024);
        CHECK(p.fits && !p.q8 && p.vision);
        CHECK(p.patches >= 1024 && p.patches < kMax && c.room(p.patches) <= 0.3 + 1e-9 && c.room(p.patches + 64) > 0.3);
        CHECK(c.tried.rfind("fVqVfv", 0) == 0 && c.tried.find('-') == std::string::npos);
        Card d{7.4, 6.0, 2.0, 0.8, ""};   // (F16 rows: none; 8-bit rows: 0.24 left)
        const hy4::KvPick q = pick(d, -1, true, true, 1024);
        CHECK(q.fits && q.q8 && q.vision && q.patches >= 1024 && q.patches < kMax);
        CHECK(d.room(q.patches) <= 0.24 + 1e-9);
        Card e{7.3, 6.0, 2.0, 0.8, ""};   // (not the smallest picture's room either: text only, 8-bit rows)
        const hy4::KvPick r = pick(e, -1, true, true, 1024);
        CHECK(r.fits && r.q8 && !r.vision && r.patches == 0);
        CHECK(e.tried == "fVqVfvqvf-q-");
        Card f{7.3, 6.0, 1.0, 0.8, ""};   // (--vision on takes the smaller picture too)
        const hy4::KvPick t = pick(f, -1, true, false, 1024);
        CHECK(t.fits && !t.q8 && t.vision && t.patches < kMax);
        Card h{7.4, 6.0, 2.0, 0.8, ""};   // (--kv f16: no 8-bit rows for a picture - text only does not fit either)
        const hy4::KvPick u = pick(h, 0, true, true, 1024);
        CHECK(!u.fits && !u.q8 && !u.vision);
        CHECK(h.tried == "fVfvf-");
    }
    // pictures off: 8-bit rows only where F16 rows do not fit (--kv auto; the plan then says so in an INFO line)
    {
        Card c{7.3, 6.0, 2.0, 0.0, ""};
        const hy4::KvPick p = pick(c, -1, false, true);
        CHECK(p.fits && p.q8 && !p.vision);
        CHECK(c.tried == "f-q-");
        Card d{7.3, 6.0, 1.0, 0.0, ""};
        const hy4::KvPick q = pick(d, -1, false, true);
        CHECK(q.fits && !q.q8 && !q.vision);
        CHECK(d.tried == "f-");
    }
    // --kv f16 never takes 8-bit rows; --kv q8 never F16
    {
        Card c{7.3, 6.0, 2.0, 0.0, ""};
        const hy4::KvPick p = pick(c, 0, false, true);
        CHECK(!p.fits && !p.q8);
        CHECK(c.tried == "f-");
        Card d{9.0, 6.0, 2.0, 0.0, ""};
        const hy4::KvPick q = pick(d, 1, false, true);
        CHECK(q.fits && q.q8);
        CHECK(d.tried == "q-");
        Card e{7.9, 6.0, 2.0, 0.8, ""};
        const hy4::KvPick r = pick(e, 1, true, true);
        CHECK(r.fits && r.q8 && !r.vision);
        CHECK(e.tried == "qVq-");
    }
    // fits no way: no start (the plan's error), with pictures not asked for by name their room given up first
    {
        Card c{7.0, 6.0, 2.0, 0.8, ""};
        const hy4::KvPick p = pick(c, -1, true, true);
        CHECK(!p.fits && !p.q8 && !p.vision);
        CHECK(c.tried == "fVqVf-q-");
    }
    // a picture's room lent by the prompt buffers (vision_keep): nothing kept free, so a card the model's own parts
    // fill reads the largest picture with the rows a text-only start has - no 8-bit rows, no smaller picture, no
    // pictures turned off for the room
    {
        CHECK(hy4::vision_keep(0.8, 0.9) == 0.0 && hy4::vision_keep(0.8, 0.8) == 0.0);
        CHECK(hy4::vision_keep(0.75, 0.5) == 0.25 && hy4::vision_keep(0.8, 0.0) == 0.8);
        auto lent = [](Card& c, double lend, int kv, bool vision_auto) {
            return hy4::kv_pick(c, kv == 1, kv < 0, true, vision_auto, kMax, 1024,
                                [&](long long n) { return hy4::vision_keep(c.room(n), lend); });
        };
        Card a{7.0, 6.0, 1.0, 0.8, ""};   // (no room for a picture beside F16 rows: before, pictures off - 8-bit rows)
        const hy4::KvPick p = lent(a, 0.9, -1, true);
        CHECK(p.fits && !p.q8 && p.vision && p.patches == kMax);
        CHECK(a.tried == "f-");
        Card b{7.0, 6.0, 1.5, 0.8, ""};   // (8-bit rows for the context alone, as a text-only start: the picture whole)
        const hy4::KvPick q = lent(b, 0.9, -1, true);
        CHECK(q.fits && q.q8 && q.vision && q.patches == kMax);
        CHECK(b.tried == "f-q-");
        // buffers smaller than the largest picture's room (a small chunk): only what they lack is counted ...
        Card c{7.35, 6.0, 1.0, 0.8, ""};   // (0.5 lent: 0.3 more - before, 0.8 did not fit beside F16 rows)
        const hy4::KvPick r = lent(c, 0.5, -1, true);
        CHECK(r.fits && !r.q8 && r.vision && r.patches == kMax);
        CHECK(c.tried == "fv");
        // ... and where that does not fit with the rows asked for (--kv f16), the largest picture the buffers hold
        Card d{7.0, 6.0, 1.0, 0.8, ""};
        const hy4::KvPick s = lent(d, 0.5, 0, true);
        CHECK(s.fits && !s.q8 && s.vision && s.patches >= 1024 && s.patches < kMax);
        CHECK(d.room(s.patches) <= 0.5 + 1e-9 && d.room(s.patches + 64) > 0.5);
        // nothing lent at all (HY4_VISION_LEND=0): the plan as before
        Card e{7.3, 6.0, 1.0, 0.8, ""}, f{7.3, 6.0, 1.0, 0.8, ""};
        const hy4::KvPick t = lent(e, 0.0, -1, true), u = pick(f, -1, true, true, 1024);
        CHECK(t.fits == u.fits && t.q8 == u.q8 && t.vision == u.vision && t.patches == u.patches && e.tried == f.tried);
    }
    // --chunk auto (chunk_pick): the largest chunk whose plan keeps the layout, the cache's rows and the pictures of
    // the plan at the base chunk.  A rig in GB: every card `vram` free beyond the reserve; a tensor-parallel member
    // needs `member`, the head's GPU the head and the MTP block (`head`), a picture's room and a chunk's scratch
    // (`per_k` GB a 1024 tokens) - twice where the block's pass has a scratch of its own, once where it runs in line
    // (the plan's two tries); where a member does not fit: the layer split (it holds everything here), with 8-bit
    // rows above `q8_above` tokens a chunk and a smaller picture above `small_above`
    struct Rig {
        double vram, member, head, vis, per_k;
        int cards, q8_above, small_above;
        std::string tried;
        bool own = false;
        hy4::ChunkTry operator()(int chunk) {
            tried += std::to_string(chunk) + " ";
            const double s = per_k * chunk / 1024.0, rows = hy4::mtp_rows_bytes(chunk, 3072) / 1e9;
            hy4::ChunkTry t;
            t.ok = vram >= head + rows + vis + s;                 // (the layer split's main GPU)
            t.q8 = chunk > q8_above;
            t.vision = vis > 0;
            t.pixels = !t.vision ? 0 : chunk > small_above ? 1 << 20 : 4 << 20;
            own = false;
            if (cards >= 2) {
                own = member + head + rows + vis + 2 * s <= vram;
                if (own || member + head + rows + vis + s <= vram) t.tp = cards, t.ok = true;
            }
            return t;
        }
    };
    const int kCands[2] = {4096, 2048};
    CHECK(hy4::mtp_rows_bytes(1024, 3072) == 1024.0 * 3072 * 20);
    {   // the MTP block's room (#1295): the download's BF16 block exactly as before (0.56 of it), a block quantized in
        // the file at its own size - the Q3_K / Q8_0 block of 1,686,941,344 bytes no longer counted as 0.94 GB
        const double bf16 = 7486183072.0 + 36 * 256.0 + 123456789.0;   // (its tensors, 256 a tensor, some cache)
        CHECK(hy4::mtp_block_bytes(bf16, 0) == bf16 * 0.56);
        const double q = 1686941344.0 + 36 * 256.0, cache = 123456789.0;
        const double got = hy4::mtp_block_bytes(q + cache, q);
        CHECK(got == 0.56 * cache + q);
        CHECK(got > q && got < q + cache);
        CHECK(hy4::mtp_block_bytes(q + cache, 0.5 * q) < got);   // (half of it BF16: less)
        // (HY4_MTP_Q4K: the experts' Q8_0 bytes less their Q4_K bytes come off the BF16 block's room, never below kept)
        CHECK(hy4::mtp_block_bytes(bf16, 0, 0) == bf16 * 0.56);
        CHECK(hy4::mtp_block_bytes(bf16, 0, 1.8e9) == bf16 * 0.56 - 1.8e9);
        CHECK(hy4::mtp_block_bytes(q + cache, q, 1e12) == q);
        // Start-up log line (#1295): distinguish pure BF16, pre-quantized Q3_K, and mixed blocks
        CHECK(hy4::mtp_load_info(20, 0, false, "BF16", 2.9) ==
              "INFO the MTP block (drafts): its BF16 matrices rounded to Q8_0 in 2.9 s");
        CHECK(hy4::mtp_load_info(17, 0, true, "BF16", 19.4) ==
              "INFO the MTP block (drafts): its BF16 matrices rounded to Q8_0, its routed experts to Q4_K (HY4_MTP_Q4K) in 19.4 s");
        CHECK(hy4::mtp_load_info(0, 20, false, "Q3_K", 1.5) ==
              "INFO the MTP block (drafts): loaded as quantized (routed experts Q3_K, no BF16 tensors rounded) in 1.5 s");
        CHECK(hy4::mtp_load_info(0, 20, false, "", 1.5) ==
              "INFO the MTP block (drafts): loaded as quantized (no BF16 tensors rounded) in 1.5 s");
        CHECK(hy4::mtp_load_info(3, 17, false, "Q3_K", 1.8) ==
              "INFO the MTP block (drafts): its 3 remaining BF16 tensors rounded to Q8_0 (17 quantized kept) in 1.8 s");
        CHECK(hy4::mtp_load_info(1, 19, false, "Q3_K", 1.6) ==
              "INFO the MTP block (drafts): its 1 remaining BF16 tensor rounded to Q8_0 (19 quantized kept) in 1.6 s");
        CHECK(hy4::mtp_load_info(0, 17, true, "BF16", 17.2) ==
              "INFO the MTP block (drafts): its remaining BF16 routed experts rounded to Q4_K (HY4_MTP_Q4K) (17 quantized kept) in 17.2 s");
    }
    {   // three roomy cards: 4096, tensor parallel, the pass on its own scratch - asked for the base, then the largest
        Rig r{32.0, 17.0, 4.6, 0.83, 1.15, 3, 1 << 30, 1 << 30, ""};
        CHECK(hy4::chunk_pick(r, kCands, 1024) == 4096);
        CHECK(r.tried == "1024 4096 " && r.own);
    }
    {   // two cards with the block (Jupiter's failing start): 4096 would cost tensor parallel - 2048, the pass in line
        Rig r{31.0, 22.5, 4.6, 0.83, 1.15, 2, 1 << 30, 1 << 30, ""};
        CHECK(r(1024).tp == 2 && r.own);                          // (the own scratch is in the plan at 1024 alone)
        CHECK(r(2048).tp == 2 && !r.own);
        CHECK(r(4096).tp == 0 && r(4096).ok);                     // (the layer split holds it: not taken for a chunk)
        r.tried.clear();
        CHECK(hy4::chunk_pick(r, kCands, 1024) == 2048);
        CHECK(r.tried == "1024 4096 2048 ");
    }
    {   // a group that holds every expert at the base and a part of them (the CPU lane's the others) above it: a chunk
        //  never costs an expert its place in the group's VRAM; a group that holds a part at the base takes the chunk
        struct Lane {
            int all_up_to;
            hy4::ChunkTry operator()(int chunk) {
                hy4::ChunkTry t;
                t.ok = true;
                t.tp = 4;
                t.lane = chunk > all_up_to;
                return t;
            }
        };
        Lane full{2048}, part{0};
        CHECK(hy4::chunk_pick(full, kCands, 1024) == 2048);
        CHECK(hy4::chunk_pick(part, kCands, 1024) == 4096);
    }
    {   // the layer split on cards that hold a part of the experts: a chunk above 2048 whose scratch would push experts
        //  to the CPU lane is not taken (2048 is, as before); a card with room to spare beyond the experts takes 4096
        struct Split {
            long long spare_k;   // the chunk (tokens) up to which the cards' spare room covers the scratch
            hy4::ChunkTry operator()(int chunk) {
                hy4::ChunkTry t;
                t.ok = true;
                t.res = 13120 + (chunk <= spare_k ? 2829 : 2829 - (chunk - spare_k) / 1024 * 943);
                return t;
            }
        };
        Split tight{1024}, room{2048}, all{4096};
        auto above = [](int n) { return [n](const hy4::ChunkTry&) { return n; }; };
        CHECK(hy4::chunk_pick(tight, kCands, 1024, above(2048)) == 2048);
        CHECK(hy4::chunk_pick(room, kCands, 1024, above(2048)) == 2048);
        CHECK(hy4::chunk_pick(all, kCands, 1024, above(2048)) == 4096);
        CHECK(hy4::chunk_pick(tight, kCands, 1024, above(1024)) == 1024);   // (no chunk may cost an expert)
        CHECK(hy4::chunk_pick(tight, kCands, 1024, above(0)) == 4096);      // (the experts not weighed)
        CHECK(hy4::chunk_pick(tight, kCands, 1024) == 4096);
        // HY4_CHUNK_KEEP_EXPERTS unset: only where the two-GPU pipeline can run; set, it decides everywhere
        hy4::ChunkTry split, tp2, helper, pictures, piped;   // (piped: HY4_PP_VISION=2, the pictures' prompts in the pipeline too)
        tp2.tp = 2, helper.tp = -2, pictures.vision = true, piped.vision = piped.piped = true;
        const int two = hy4::kNvBuild ? 2048 : 0;
        for (const char* unset : {(const char*) nullptr, ""}) {
            CHECK(hy4::chunk_keep(unset, 2, split) == two);
            CHECK(hy4::chunk_keep(unset, 1, split) == 0 && hy4::chunk_keep(unset, 3, split) == 0);
            CHECK(hy4::chunk_keep(unset, 2, helper) == 0);   // (its half chunks overlap by themselves)
            CHECK(hy4::chunk_keep(unset, 2, tp2) == 0 && hy4::chunk_keep(unset, 2, pictures) == 0);
            CHECK(hy4::chunk_keep(unset, 2, piped) == two);
            CHECK(hy4::chunk_keep(unset, 1, piped) == 0 && hy4::chunk_keep(unset, 3, piped) == 0);
        }
        for (size_t n : {1, 2, 3})
            for (const hy4::ChunkTry& t : {split, tp2, helper, pictures, piped})
                CHECK(hy4::chunk_keep("1", n, t) == 2048 && hy4::chunk_keep("0", n, t) == 0);
    }
    {   // the helper split's graphs: a text, a picture, the text again - three lookups, two graphs; any other part differs too
        std::map<hy4::HsGraphKey, int> graphs;
        int made = 0;
        auto graph = [&](const hy4::HsGraphKey& k) {
            auto it = graphs.find(k);
            return it != graphs.end() ? it->second : (graphs[k] = ++made);
        };
        const int text = graph({1, 1, 64, false}), picture = graph({1, 1, 64, true});
        CHECK(text != picture && graph({1, 1, 64, false}) == text && made == 2);
        CHECK(graph({1, 1, 64, true}) == picture && made == 2);
        graph({2, 1, 64, true}), graph({1, 0, 64, true}), graph({1, 1, 128, true});
        CHECK(made == 5 && graph({1, 1, 64, true}) == picture && graph({1, 1, 64, false}) == text);
    }
#if defined(__unix__)
    {   // HY4_STREAM_DMA's pages: registered only where the RAM keeps its headroom (a PC of 48 GB, Hy4-flash Maya-S)
        const double ram = 49.3e9, head = hy4::ram_headroom(ram, nullptr);
        CHECK(head == 8.0 * 1073741824.0);
        CHECK(hy4::ram_headroom(256e9, nullptr) == 0.1 * 256e9);
        CHECK(hy4::ram_headroom(ram, "4") == 4.0 * 1073741824.0 && hy4::ram_headroom(ram, "-1") == 0.0);
        using R = hy4::DmaRoom;
        for (bool asked : {false, true}) {
            CHECK(hy4::dma_room(45e9, ram, 13.9e9, head, asked) == R::fits);       // two GPUs of 24 GB
            CHECK(hy4::dma_room(45e9, ram, 37.4e9, head, asked) == R::headroom);   // one
            CHECK(hy4::dma_room(120e9, 128e9, 37.4e9, hy4::ram_headroom(128e9, nullptr), asked) == R::fits);
            CHECK(hy4::dma_room(0, ram, 1e9, 0, asked) == R::headroom);            // (the RAM not known)
            CHECK(hy4::dma_room(head + 1e9, ram, 1e9, head, asked) == R::fits);
            CHECK(hy4::dma_room(head + 1e9 - 1, ram, 1e9, head, asked) == R::headroom);
        }
        CHECK(hy4::dma_room(47e9, ram, 37.4e9, head, false) == R::half);   // one GPU, the headroom just kept
        CHECK(hy4::dma_room(47e9, ram, 37.4e9, head, true) == R::fits);    // ... HY4_STREAM_DMA=1
    }
    {   // HY4_ROUTE_THREE's split: the best of all splits by its own estimate, the fewest tokens to the lane, caps kept
        const hy4::ThreeRates r{15.716, 47.5895, 168.3043};
        const double blob = 2709504, row = 1536 * 4;
        auto prompt = [](int n, double top, double fall) {   // (tokens an expert: falling, at least 1)
            std::vector<std::pair<int, int>> by;
            for (int i = 0; i < n; ++i) by.emplace_back(std::max(1, (int) (top / (1 + fall * i))), (i * 7919) % 512);
            std::sort(by.begin(), by.end());
            return by;
        };
        auto same = [](const hy4::ThreeSplit& a, const hy4::ThreeSplit& b) {
            return a.first == b.first && a.own == b.own && a.lane == b.lane && a.us == b.us;
        };
        for (int rows : {17, 100, 600, 1200, 2048})
            for (int n : {0, 1, 5, 60, 154, 300})
                for (int late : {1, 24}) {
                    const auto by = prompt(n, rows / 5.0 + 1, 0.15);
                    const hy4::ThreeSplit s = hy4::three_split(by, blob, rows, row, 358, r, late, 128);
                    CHECK(s.first >= 0 && s.own >= 0 && s.lane >= 0 && s.first + s.own + s.lane == n);
                    CHECK(s.first + s.own <= 128);
                    CHECK(same(s, hy4::three_split(by, blob, rows, row, 358, r, late, 128)));   // (no state, no clock)
                    const double end = std::max(s.lane_us, std::max(s.own_us, s.first_us));
                    CHECK(s.us >= end && (s.first > 0 || s.us == end));
                    for (int cap = 0; cap <= 128; cap += 16) {   // (fewer slots: never a better estimate, never over the cap)
                        const hy4::ThreeSplit c = hy4::three_split(by, blob, rows, row, 358, r, late, cap);
                        CHECK(c.us >= s.us && c.first + c.own <= cap && c.first + c.own + c.lane == n);
                    }
                }
        // a chunk of 2,048 rows on two RTX 3090s: the first GPU the most, the lane most of the rarely used ones
        const hy4::ThreeSplit s = hy4::three_split(prompt(154, 400, 0.15), blob, 2048, row, 358, r, 24, 128);
        CHECK(s.first > s.own && s.lane > 0 && s.first > 0);
        // a first GPU on a hopeless link gets nothing: the layer is split two ways as before
        CHECK(hy4::three_split(prompt(154, 400, 0.15), blob, 2048, row, 358, {15.716, 1e6, 168.3043}, 24, 128).first == 0);
        // a faster lane never gets fewer experts
        CHECK(hy4::three_split(prompt(154, 400, 0.15), blob, 2048, row, 358, {7.0, 47.5895, 168.3043}, 24, 128).lane >= s.lane);
    }
    {   // the settings measured on NVIDIA alone, and the DFly2 drafter's layout on two GPUs
        unsetenv("HY4_PP");
        CHECK(hy4::nv_switch("HY4_PP") == hy4::kNvBuild);
        setenv("HY4_PP", "", 1);
        CHECK(hy4::nv_switch("HY4_PP") == hy4::kNvBuild);
        setenv("HY4_PP", "0", 1);
        CHECK(!hy4::nv_switch("HY4_PP"));
        setenv("HY4_PP", "1", 1);
        CHECK(hy4::nv_switch("HY4_PP"));
        unsetenv("HY4_DFLY_SPLIT");
        CHECK(!hy4::dfly_split(1) && hy4::dfly_split(2) == hy4::kNvBuild && !hy4::dfly_split(3));
        setenv("HY4_DFLY_SPLIT", "1", 1);
        CHECK(!hy4::dfly_split(1) && hy4::dfly_split(2) && hy4::dfly_split(3));
        setenv("HY4_DFLY_SPLIT", "0", 1);
        CHECK(!hy4::dfly_split(2) && !hy4::dfly_split(3));
        unsetenv("HY4_DFLY_SPLIT");
        // (the ones with levels: empty is the default too, a number is kept within them)
        unsetenv("HY4_PP");
        CHECK(hy4::nv_level("HY4_PP", 2, 3) == (hy4::kNvBuild ? 2 : 0));
        setenv("HY4_PP", "", 1);
        CHECK(hy4::nv_level("HY4_PP", 2, 3) == (hy4::kNvBuild ? 2 : 0));
        const struct { const char* v; int level; } levels[] = {{"0", 0}, {"1", 1}, {"3", 3}, {"9", 3}, {"-1", 0}};
        for (const auto& c : levels) {
            setenv("HY4_PP", c.v, 1);
            CHECK(hy4::nv_level("HY4_PP", 2, 3) == c.level);
        }
        unsetenv("HY4_PP");
    }
#endif
    {   // one card: the largest chunk the model's own parts leave room for
        Rig r{9.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 1 << 30, ""};
        CHECK(hy4::chunk_pick(r, kCands, 1024) == 2048);
        Rig big{31.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 1 << 30, ""};
        CHECK(hy4::chunk_pick(big, kCands, 1024) == 4096);
    }
    {   // pictures and the cache's rows go first: a chunk that would make the pictures smaller, or the rows 8-bit, is
        //  not taken; one that keeps them is
        Rig r{31.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 2048, ""};
        CHECK(hy4::chunk_pick(r, kCands, 1024) == 2048);
        Rig q{31.0, 0, 4.6, 0.83, 1.15, 1, 1024, 1 << 30, ""};
        CHECK(hy4::chunk_pick(q, kCands, 1024) == 1024);
        Rig both{31.0, 0, 4.6, 0.83, 1.15, 1, 512, 512, ""};     // (already so at the base: nothing lost by 4096)
        CHECK(hy4::chunk_pick(both, kCands, 1024) == 4096);
        Rig off{31.0, 0, 4.6, 0.0, 1.15, 1, 1 << 30, 1 << 30, ""};   // (pictures off: the chunk alone)
        CHECK(hy4::chunk_pick(off, kCands, 1024) == 4096);
    }
    {   // nothing above the base fits: the base; the base does not fit either: the base, asked once (its own error)
        Rig r{7.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 1 << 30, ""};
        CHECK(hy4::chunk_pick(r, kCands, 1024) == 1024);
        CHECK(r.tried == "1024 4096 2048 ");
        Rig none{5.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 1 << 30, ""};
        CHECK(hy4::chunk_pick(none, kCands, 1024) == 1024);
        CHECK(none.tried == "1024 ");
        Rig low{31.0, 0, 4.6, 0.83, 1.15, 1, 1 << 30, 1 << 30, ""};   // (a base above a candidate: never below it)
        CHECK(hy4::chunk_pick(low, kCands, 2048) == 4096);
        CHECK(low.tried == "2048 4096 ");
    }
    // The dense prompt path's span (dense_pick) and what its buffers come to (dense_bytes: the plan's count and the
    // scratch's allocation are these same functions).
    {
        const size_t sub = 64, kvr = 576, MB = 1u << 20;
        // at the base span a window layer's scores are the larger buffer where the window is long, the span's
        // otherwise; a member of three's 11 heads count as 11, a card's 32 (and more) as 32
        CHECK(hy4::dense_att_values(sub, 32, 128, 8192) == sub * 32 * 8192);
        CHECK(hy4::dense_att_values(sub, 64, 128, 8192) == sub * 32 * 8192);
        CHECK(hy4::dense_att_values(sub, 64, 8192, 8192) == sub * 64 * (8192 + 64 + 8));
        CHECK(hy4::dense_att_values(sub, 11, 128, 24576) == sub * 11 * 24576);
        CHECK(hy4::dense_kbuf_rows(128, 4096, 8192, sub) == 8192 + 64);
        CHECK(hy4::dense_kbuf_rows(8192, 4096, 8192, sub) == 8192 + 4096);
        // 8192 -> 24576 positions on a whole card: 192 MB of scores and probabilities, 4 MB of mask, 18 MB of rows
        const size_t b0 = hy4::dense_bytes(sub, 32, 128, 4096, 8192, kvr), b1 = hy4::dense_bytes(sub, 32, 128, 4096, 24576, kvr);
        CHECK(b1 - b0 == 192 * MB + 4 * MB + 16384 * kvr * 2);
        CHECK(b1 - b0 > 210 * MB && b1 - b0 < 220 * MB);
        // ... on a tensor-parallel member of three (11 heads): 66 MB of scores, the same mask and rows
        const size_t m0 = hy4::dense_bytes(sub, 11, 128, 4096, 8192, kvr), m1 = hy4::dense_bytes(sub, 11, 128, 4096, 24576, kvr);
        CHECK(m1 - m0 == 66 * MB + 4 * MB + 16384 * kvr * 2);
        // never smaller for a longer span
        for (size_t d = 8192; d < 65536; d += 8192)
            CHECK(hy4::dense_bytes(sub, 32, 128, 1024, d + 8192, kvr) > hy4::dense_bytes(sub, 32, 128, 1024, d, kvr));
    }
    {
        // a rig in GB: a plan that needs `need` + `per_8k` a 8192 positions of span on a card of `vram`; tensor
        // parallel (and the MTP pass's own scratch, which counts the span twice) where that fits, the layer split
        // (8-bit rows above `q8_above` positions, a smaller picture above `small_above`) otherwise
        struct Span {
            double vram, need, per_8k;
            bool tp, mtp;
            int q8_above, small_above;
            std::string tried;
            long long res_8k = 0;   // (the routed experts a card that holds a part of them gives up a 8192 positions)
            hy4::ChunkTry operator()(int d) {
                tried += std::to_string(d) + " ";
                const double s = per_8k * d / 8192.0;
                hy4::ChunkTry t;
                t.ok = need + s <= vram + 1.0;                     // (the layer split holds 1 GB more)
                t.q8 = d > q8_above;
                t.vision = true;
                t.pixels = d > small_above ? 1 << 20 : 4 << 20;
                t.res = 8000 - res_8k * (d / 8192 - 1);
                if (tp && need + s <= vram) {
                    t.tp = 3;
                    t.ok = true;
                    t.own = mtp && need + 2 * s <= vram;
                }
                return t;
            }
        };
        const int kSpans[2] = {24576, 16384};
        Span roomy{16.0, 14.0, 0.075, true, true, 1 << 30, 1 << 30, ""};
        CHECK(hy4::dense_pick(roomy, kSpans, 8192) == 24576);
        CHECK(roomy.tried == "8192 24576 ");
        // the largest span would cost the MTP pass its own scratch: the next one
        Span own{14.36, 14.0, 0.075, true, true, 1 << 30, 1 << 30, ""};
        CHECK(own(8192).own && !own(24576).own && own(24576).tp == 3 && own(16384).own);
        own.tried.clear();
        CHECK(hy4::dense_pick(own, kSpans, 8192) == 16384);
        CHECK(own.tried == "8192 24576 16384 ");
        // ... or the output head's rows over the members (a slice a member, `head_gb`): the span that keeps them
        struct Head : Span {
            double head_gb;
            hy4::ChunkTry operator()(int d) {
                hy4::ChunkTry t = Span::operator()(d);
                t.head = t.tp > 0 && need + per_8k * d / 8192.0 + head_gb <= vram;
                return t;
            }
        };
        Head head{{14.3, 14.0, 0.075, true, false, 1 << 30, 1 << 30, ""}, 0.11};
        CHECK(head(8192).head && head(24576).tp == 3 && !head(24576).head && head(16384).head);
        head.tried.clear();
        CHECK(hy4::dense_pick(head, kSpans, 8192) == 16384);
        CHECK(head.tried == "8192 24576 16384 ");
        // any longer span would cost tensor parallel (the layer split would hold it): the base
        Span tight{14.1, 14.0, 0.075, true, false, 1 << 30, 1 << 30, ""};
        CHECK(tight(16384).ok && tight(16384).tp == 0);
        CHECK(hy4::dense_pick(tight, kSpans, 8192) == 8192);
        // ... or the cache's F16 rows, or the pictures' size: the base; the span that keeps them is taken
        Span q{16.0, 14.0, 0.075, false, false, 8192, 1 << 30, ""};
        CHECK(hy4::dense_pick(q, kSpans, 8192) == 8192);
        Span pic{16.0, 14.0, 0.075, false, false, 1 << 30, 16384, ""};
        CHECK(hy4::dense_pick(pic, kSpans, 8192) == 16384);
        // a card that holds a part of the routed experts would give some up for any longer span (other experts on
        // the CPU lane: slower decoding, other rounding in every answer): the base - its start as it was
        Span part{16.0, 14.0, 0.075, false, false, 1 << 30, 1 << 30, "", 41};
        CHECK(part(8192).res == 8000 && part(16384).res == 7959 && part(16384).ok);
        part.tried.clear();
        CHECK(hy4::dense_pick(part, kSpans, 8192) == 8192);
        CHECK(part.tried == "8192 24576 16384 ");
        // a plan that does not fit at the base is asked once (its own error), and no candidate at or below the base
        Span none{10.0, 14.0, 0.075, false, false, 1 << 30, 1 << 30, ""};
        CHECK(hy4::dense_pick(none, kSpans, 8192) == 8192);
        CHECK(none.tried == "8192 ");
        Span low{16.0, 14.0, 0.075, false, false, 1 << 30, 1 << 30, ""};
        CHECK(hy4::dense_pick(low, kSpans, 16384) == 24576);
        CHECK(low.tried == "16384 24576 ");
        // one span named (HY4_DENSE_MAX): taken where it fits, the base where not
        const int one[1] = {32768};
        Span named{16.0, 14.0, 0.075, true, false, 1 << 30, 1 << 30, ""};
        CHECK(hy4::dense_pick(named, one, 8192) == 32768);
        Span named_tight{14.2, 14.0, 0.075, true, false, 1 << 30, 1 << 30, ""};
        CHECK(hy4::dense_pick(named_tight, one, 8192) == 8192);
    }
    {   // the DFly2 drafter's key lists: the picks below pos in their order, then the block's own rows up to each
        const int picks[6] = {8, 9, 0, 1, 12, -1};
        int keys[3 * 8], nk[3];
        CHECK(hy4::dfly_keys(picks, 6, 12, 3, keys, 8, nk) == 7);
        CHECK(nk[0] == 5 && nk[1] == 6 && nk[2] == 7);
        const int want2[7] = {8, 9, 0, 1, 12, 13, 14};
        for (int i = 0; i < 7; ++i) CHECK(keys[2 * 8 + i] == want2[i]);
        CHECK(keys[0 * 8 + 4] == 12 && keys[1 * 8 + 5] == 13);
        CHECK(hy4::dfly_keys(picks, 6, 13, 3, keys, 8, nk) == 8 && keys[4] == 12 && keys[5] == 13 && nk[2] == 8);
        CHECK(hy4::dfly_keys(picks, 6, 13, 4, keys, 8, nk) == 0);   // (too narrow: refused)
        CHECK(hy4::dfly_keys(picks, 0, 0, 2, keys, 8, nk) == 2 && nk[0] == 1 && keys[8 + 1] == 1);
        // its kv_b rows: a head's 2 key rows, then its 3 value rows; the key matrix transposed
        CHECK(hy4::dfly_kvb_k_row(0, 1, 2, 3) == 1 && hy4::dfly_kvb_k_row(2, 0, 2, 3) == 10);
        CHECK(hy4::dfly_kvb_v_row(0, 0, 2, 3) == 2 && hy4::dfly_kvb_v_row(1, 2, 2, 3) == 9);
        const float k[2 * 4] = {1, 2, 3, 4, 5, 6, 7, 8};
        float o[4 * 2];
        hy4::dfly_k_b(k, 2, 4, o);
        CHECK(o[0] == 1 && o[1] == 5 && o[2] == 2 && o[3] == 6 && o[6] == 4 && o[7] == 8);
        CHECK(hy4::dfly_bytes(1e9, 2e8, 5, 16, 2112, 3072, 9216) > 1.2e9 &&
              hy4::dfly_bytes(1e9, 2e8, 5, 16, 2112, 3072, 9216) < 1.25e9);
    }
    // the experts in VRAM (INFO vram_slots): the layer split's own map; tensor parallel's members' and helpers' maps,
    // an expert held when any of them holds a slice of it (its blocks round the members: every expert on some member)
    {
        const std::vector<int> split = {0, -1, 1, -1, -1, 2, -1, -1};   // (3 of 8 in VRAM, 5 on the CPU lane)
        CHECK(hy4::experts_held(8, {&split}) == 3);
        const std::vector<int> all = {0, 1, 2, 3, 4, 5, 6, 7};
        CHECK(hy4::experts_held(8, {&all}) == 8);
        // two members, an expert of one block on member 0 or 1 only: each half, together all
        const std::vector<int> m0 = {0, -1, 1, -1, 2, -1, 3, -1}, m1 = {-1, 0, -1, 1, -1, 2, -1, 3};
        CHECK(hy4::experts_held(8, {&m0}) == 4);
        CHECK(hy4::experts_held(8, {&m0, &m1}) == 8);
        // three members and a helper's units: an expert held twice counts once
        const std::vector<int> t0 = {0, 1, -1, -1, 2, -1, -1, -1}, t1 = {-1, 0, 1, -1, -1, 2, -1, -1},
                               t2 = {-1, -1, 0, 1, -1, -1, 2, -1}, hp = {-1, -1, -1, 0, -1, -1, 1, 2};
        CHECK(hy4::experts_held(8, {&t0, &t1, &t2, &hp}) == 8);
        CHECK(hy4::experts_held(8, {&t0, &t1, &t2}) == 7);   // (expert 7: the helper's alone)
        // the old count's case: the head's placeholder layer (no map) holds none - the members hold them all
        const std::vector<int> none;
        CHECK(hy4::experts_held(8, {&none}) == 0);
        CHECK(hy4::experts_held(8, {&none, &m0, &m1}) == 8);
        CHECK(hy4::experts_held(8, {nullptr, &m0}) == 4);
        const std::vector<int> short_map = {0, 1};   // (past a map's end: not held there)
        CHECK(hy4::experts_held(8, {&short_map}) == 2);
        CHECK(hy4::experts_held(0, {&all}) == 0);
    }
    {   // HY4_STREAM_DMA_FOLLOW's steps: matrices of 148.5 pages at odd places, experts trading places, as HY4_HOT swaps them.
        // Two tensors end to end (e < ne, the rest): the border lies inside a page, so a run may span both
        uint32_t seed = 7;
        auto rnd = [&](uint32_t n) { return (seed = seed * 1664525u + 1013904223u, (seed >> 8) % n); };
        const uintptr_t pg = 4096, st = 608256;
        const int ne = 64;
        for (int tail = 0; tail < 40; ++tail) {
            const uintptr_t base = 0x10000000 + 128 * rnd(32);
            std::vector<char> out_((size_t) 2 * ne, 0);
            for (int e = 0; e < 2 * ne; ++e) out_[(size_t) e] = rnd(3) == 0;
            auto runs = [&] {
                std::vector<hy4::PageRun> v;
                for (int e = 0; e < 2 * ne; ++e)
                    if (out_[(size_t) e]) v.emplace_back((base + e * st) & ~(pg - 1), (base + (e + 1) * st + pg - 1) & ~(pg - 1));
                return hy4::merge_runs(v);
            };
            out_[(size_t) ne - 1] = out_[(size_t) ne] = 1;   // (the run over the border, there at first)
            std::vector<hy4::PageRun> have = runs();
            for (int round = 0; round < 10; ++round) {
                if (round == 0) out_[(size_t) ne] = 0;   // (... then one side of it goes)
                for (int k = 0; round > 0 && k < 6; ++k) std::swap(out_[rnd(2 * ne)], out_[rnd(2 * ne)]);
                const std::vector<hy4::PageRun> want = runs();
                std::vector<hy4::RunStep> steps = hy4::run_steps(have, want);
                std::stable_sort(steps.begin(), steps.end(), [](const auto& a, const auto& b) { return a.net() < b.net(); });
                const uint64_t limit = std::max(hy4::run_bytes(have), hy4::run_bytes(want));
                // (every other round cut short, as by a request: the next one goes on from what is registered then)
                size_t left = round % 2 == 1 ? rnd((uint32_t) steps.size() + 1) : steps.size();
                const bool cut = left < steps.size();
                for (const hy4::RunStep& s : steps) {
                    if (left-- == 0) break;
                    for (const hy4::PageRun& r : s.release) {
                        const auto it = std::find(have.begin(), have.end(), r);   // (only what is registered, and whole)
                        CHECK(it != have.end());
                        have.erase(it);
                    }
                    for (const hy4::PageRun& r : s.add) {
                        for (const hy4::PageRun& h : have) CHECK(r.second <= h.first || h.second <= r.first);   // (no page twice)
                        have.push_back(r);
                        CHECK(hy4::run_bytes(have) <= limit);
                    }
                }
                std::sort(have.begin(), have.end());
                CHECK(cut || have == want);
                CHECK(cut || hy4::run_steps(have, want).empty());
            }
        }
        const std::vector<hy4::PageRun> nothing, page(1, hy4::PageRun(4096, 8192));
        CHECK(hy4::run_steps(nothing, nothing).empty() && hy4::run_steps(nothing, page).size() == 1);
    }
    {   // HY4_STREAM_DMA_MB: experts end to end in files (EXL3 at K 2.5 and K 3: one run of bytes each, at any address), a
        // part of them outside VRAM, the limit below and above what they take, swaps, the follower's rounds
        using Runs = std::vector<hy4::PageRun>;
        using Choose = std::function<std::vector<uint8_t>(const std::vector<hy4::DmaCand>&, uint64_t)>;
        const uintptr_t pg = 4096;
        // "" where everything holds, else what did not
        auto play = [&](size_t bytes, int n, int n_out, uint64_t limit, int rounds, bool refuse, const Choose& choose) -> std::string {
            uint32_t seed = 11;
            auto rnd = [&](uint32_t m) { return (seed = seed * 1664525u + 1013904223u, (seed >> 8) % m); };
            auto at = [&](int e) { return (uintptr_t) 0x10000123 + (uintptr_t) e * (bytes + 32); };
            std::vector<uint8_t> out((size_t) n, 0);
            std::vector<float> score((size_t) n);
            for (float& s : score) s = (float) rnd(100000);
            for (int k = 0; k < n_out;)
                if (uint8_t& o = out[rnd((uint32_t) n)]; !o) o = 1, ++k;
            Runs have;
            std::set<hy4::PageRun> refused;
            auto covered = [&](int e) {
                for (const hy4::PageRun& r : have)
                    if (at(e) >= r.first && at(e) + bytes <= r.second) return true;
                return false;
            };
            for (int round = 0; round <= rounds; ++round) {
                for (int k = 0; round > 0 && k < 8; ++k) {   // (a swap: one goes into VRAM, another leaves it)
                    const int a = (int) rnd((uint32_t) n), b = (int) rnd((uint32_t) n);
                    if (out[(size_t) a] != out[(size_t) b]) std::swap(out[(size_t) a], out[(size_t) b]);
                }
                std::vector<hy4::DmaCand> c;
                std::vector<int> who;
                for (int e = 0; e < n; ++e)
                    if (out[(size_t) e]) c.push_back({hy4::dma_cost(bytes), covered(e), {0, score[(size_t) e]}}), who.push_back(e);
                const std::vector<uint8_t> want = choose(c, limit);
                if (want.size() != c.size()) return "size";
                Runs w;
                size_t took = 0;
                float least = 1e30f, left = -1;   // (the new ones' lowest score, the highest of those left out)
                for (size_t i = 0; i < c.size(); ++i) {
                    took += want[i];
                    if (c[i].here && !want[i]) return "one that was registered and is still outside was dropped";
                    if (!c[i].here) (want[i] ? least : left) = want[i] ? std::min(least, c[i].need.second) : std::max(left, c[i].need.second);
                    if (want[i]) w.emplace_back(at(who[i]) & ~(pg - 1), (at(who[i]) + bytes + pg - 1) & ~(pg - 1));
                }
                if (least < left) return "order";
                if (took != std::min<size_t>(c.size(), limit / (bytes + 8192))) return "count";
                w = hy4::merge_runs(w);
                if (hy4::run_bytes(w) > limit) return "limit";
                std::vector<hy4::RunStep> steps = hy4::run_steps(have, w);
                std::stable_sort(steps.begin(), steps.end(), [](const auto& a, const auto& b) { return a.net() < b.net(); });
                for (const hy4::RunStep& s : steps) {
                    for (const hy4::PageRun& r : s.release) have.erase(std::find(have.begin(), have.end(), r));
                    for (const hy4::PageRun& r : s.add) {
                        if (refuse && (refused.count(r) || rnd(20) == 0)) {   // (the driver says no, the old run is gone already)
                            refused.insert(r);
                            continue;
                        }
                        have.push_back(r);
                        if (hy4::run_bytes(have) > limit) return "limit on the way";
                    }
                }
                std::sort(have.begin(), have.end());
                for (size_t i = 1; i < have.size(); ++i)
                    if (have[i].first < have[i - 1].second) return "a page twice";
                for (int e = 0; e < n; ++e)
                    if (!out[(size_t) e] && covered(e)) return "one in VRAM is still registered";
                for (size_t i = 0; !refuse && i < c.size(); ++i)
                    if (covered(who[i]) != (want[i] != 0)) return "one chosen is not covered, or one not chosen is";
            }
            return "";
        };
        for (const size_t bytes : {(size_t) 2230284, (size_t) 2672652})
            for (const uint64_t limit : {0ull, 5000000ull, 400000000ull, 10000000000ull})   // (300 outside: 0.67 and 0.80 GB)
                for (const bool refuse : {false, true}) {
                    const std::string bad = play(bytes, 900, 300, limit, 125, refuse, hy4::dma_choose);
                    if (!bad.empty()) std::fprintf(stderr, "dma_choose, %zu bytes, limit %llu, refused runs %d: %s\n", bytes,
                                                   (unsigned long long) limit, refuse, bad.c_str());
                    CHECK(bad.empty());
                }
        // the faults it has to find
        const uint64_t lim = 150 * 2672652ull + 1000;   // (150 experts by their bytes, 149 with the pages at their ends)
        auto found = [&](const Choose& f) { return play(2672652, 900, 300, lim, 20, false, f); };
        CHECK(!found([](const auto& c, uint64_t) { return hy4::dma_choose(c, UINT64_MAX); }).empty());   // (no limit)
        CHECK(found([](auto c, uint64_t l) { for (auto& x : c) x.cost -= 8192; return hy4::dma_choose(c, l); }) == "count");
        CHECK(found([](auto c, uint64_t l) { for (auto& x : c) x.need.second = -x.need.second; return hy4::dma_choose(c, l); }) == "order");
        CHECK(!found([](auto c, uint64_t l) { for (auto& x : c) x.here = false; return hy4::dma_choose(c, l); }).empty());
        // the sizes that count: 15,450 MB of K 3 (2,672,652 bytes) and of K 2.5
        std::vector<hy4::DmaCand> k3(9020, {hy4::dma_cost(2672652), false, {0, 1.0f}}), k25(6642, {hy4::dma_cost(2230284), false, {0, 1.0f}});
        auto count = [](const std::vector<uint8_t>& v) { return std::count(v.begin(), v.end(), (uint8_t) 1); };
        CHECK(count(hy4::dma_choose(k3, 15450000000ull)) == 5763 && count(hy4::dma_choose(k25, 15450000000ull)) == 6642);
    }
    CHECK(hy4::vision_both(nullptr) == hy4::VisionBoth::timed && hy4::vision_both("") == hy4::VisionBoth::timed);
    CHECK(hy4::vision_both("0") == hy4::VisionBoth::off && hy4::vision_both("1") == hy4::VisionBoth::on);
    CHECK(hy4::vision_both("auto") == hy4::VisionBoth::timed && hy4::vision_both("on") == hy4::VisionBoth::on);
    CHECK(hy4::vision_both("off") == hy4::VisionBoth::off);
    // HY4_DFLY_SPLIT's layout: kept where it fits with half of the other layout's experts or more, and where nothing else fits
    // (a rig as the engine's placement: 42 layers in order over the GPUs, each its own parts and the same share of 512 experts,
    //  the head on the last GPU with layers 25 on - or on the first, the largest, and the GPUs filled in turn. In GB)
    {
        struct Held {
            bool fits;
            long long experts;
        };
        auto rig = [](std::vector<double> room, bool last) {
            const double dense = 0.2, expert = 0.0023, head = 1.5;
            const size_t hg = last ? room.size() - 1 : (size_t) (std::max_element(room.begin(), room.end()) - room.begin());
            room[hg] -= head;
            for (int n = 512; n >= 0; --n) {
                size_t gi = 0;
                double left = room[0];
                bool ok = true;
                for (int il = 0; il < 42 && ok; ++il) {
                    const double need = dense + n * expert;
                    if (last && il == 25 && gi < hg) left = room[gi = hg];
                    while (ok && need > left) {
                        if (++gi == room.size()) ok = false;
                        else left = room[gi];
                    }
                    left -= need;
                }
                if (ok) return Held{true, 42LL * n};
            }
            return Held{false, 0};
        };
        auto keeps = [&](const std::vector<double>& room) {
            const Held a = rig(room, true), b = rig(room, false);
            return hy4::dfly_split_holds(a.fits, a.experts, b.fits, b.experts);
        };
        CHECK(!rig({22, 4}, true).fits && rig({22, 4}, false).fits && !keeps({22, 4}));   // the small card last: no start before
        CHECK(rig({22, 7}, true).fits && !keeps({22, 7}));                                 // ... or next to no experts
        CHECK(keeps({7, 22}));                                                             // the small card first
        CHECK(keeps({22, 22}) && rig({22, 22}, true).experts > 0);                         // two equal ones
        CHECK(!hy4::dfly_split(1));                                                        // one card: no such layout
    }
    CHECK(hy4::dfly_split_holds(true, 14719, true, 14719) && hy4::dfly_split_holds(true, 13000, true, 14719));
    CHECK(hy4::dfly_split_holds(true, 500, true, 1000) && !hy4::dfly_split_holds(true, 499, true, 1000));
    CHECK(!hy4::dfly_split_holds(false, 0, true, 9000) && !hy4::dfly_split_holds(false, 0, true, 0));
    CHECK(hy4::dfly_split_holds(true, 0, false, 0) && hy4::dfly_split_holds(false, 0, false, 0));
    // HY4_VISION_BOTH=auto: the second tower only below 1.5 times the head GPU's time, never by a time that was not taken
    CHECK(hy4::vision_both_pays(344, 343) && hy4::vision_both_pays(344, 500) && !hy4::vision_both_pays(344, 516));
    CHECK(!hy4::vision_both_pays(344, 900) && !hy4::vision_both_pays(0, 0) && !hy4::vision_both_pays(344, 0));
    // the RAM for an EXL3 pack's experts outside VRAM: K 2.5 here 13.9 GB, with room 17.3; not known: no warning
    CHECK(hy4::ram_holds_lane(42e9, 13.9e9) && hy4::ram_holds_lane(17.3e9, 13.9e9) && !hy4::ram_holds_lane(17.2e9, 13.9e9));
    CHECK(hy4::ram_holds_lane(0, 13.9e9) && hy4::ram_holds_lane(3e9, 0));
    {   // HY4_STREAM_DMA_MB not set, EXL3 experts: PCs of 16, 24, 32, 48 and 64 GB (MemTotal), K 2, 2.5 and 3 outside two 24 GB cards
        struct Pc { double total, avail; long long mb; double locked[3]; };   // (GB locked: 0 none)
        const double lane[3] = {4.6e9, 13.95e9, 24.2e9};
        for (const Pc& c : {Pc{16.5e9, 13.4e9, 4900, {4.6, 0, 0}}, Pc{16.5e9, 12.0e9, 4900, {0, 0, 0}}, Pc{25.1e9, 19.0e9, 7500, {4.6, 7.5, 0}},
                            Pc{33.4e9, 27.0e9, 10000, {4.6, 10.0, 0}}, Pc{49.3e9, 41.0e9, 14700, {4.6, 13.95, 14.7}},
                            Pc{66.8e9, 58.0e9, 20000, {4.6, 13.95, 20.0}}}) {
            const long long mb = hy4::dma_auto_mb(c.total);
            CHECK(mb == c.mb);
            for (int k = 0; k < 3; ++k) {   // (as the engine asks: the experts in RAM at all, then the headroom)
                const double want = std::min(lane[k], mb * 1e6);
                const bool on = hy4::ram_holds_lane(c.avail, lane[k]) &&
                                hy4::dma_room(c.avail, c.total, want, hy4::ram_headroom(c.total, nullptr), false) == hy4::DmaRoom::fits;
                CHECK((on ? want : 0) == c.locked[k] * 1e9);
            }
        }
        CHECK(hy4::dma_auto_mb(0) == 0 && hy4::dma_auto_mb(48180940.0 * 1024) == 14800);   // (not known; 48 GB here)
    }
    std::puts("hy4_plan_test: ok");
    return 0;
}
