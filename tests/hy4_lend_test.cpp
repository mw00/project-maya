// maya-hy4's HY4_LEND (the idle prompt arena lent to routed experts in decode): src/hy4/hy4_lend.hpp's pure parts,
// no GPU -
//  - slot_addr: a slot below n1 (the layer's n_res) is base + s * stride, a lent one (>= n1) its lend table's entry
//    lend[s - n1]; no table (lending off): base + s * stride for every slot; 64-bit offsets (a 50 MB blob, slot 600)
//  - lend_off_reason: each reason's exact text (the INFO line's parenthesis), first match wins in the contract's order,
//    nullptr where nothing refuses; HY4_HOT (upstream's default) is no reason, and nothing is read from the environment
//  - lend_carve_stage: the prompt carve takes the staging slots for a full chunk, past HY4_LEND_NOSTAGE, and whenever
//    HY4_PSTREAM streams the chunk (the F3 case: a short chunk PSTREAM writes into the staging slots)
//  - lend_rec_off / lend_n_records / lend_kept: the records hottest at the top, their count, and which survive a prompt
//    carve of [0, need) - exactly the ones wholly at or above need (a seeded random sweep against the definition)
#include "../src/hy4/hy4_lend.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {

using u64 = unsigned long long;

// (a fake base: slot_addr only does arithmetic on it, nothing is read)
const uint8_t* fake_base() { return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x7f3a00000000ull)); }
u64 at(const uint8_t* base, size_t stride, long long s) {
    return (u64) reinterpret_cast<uintptr_t>(base) + (u64) s * (u64) stride;
}

bool same(const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; }

void set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}

// (HY4_HOT is not a LendGate field: the hot set is no reason to refuse)
template <typename G, typename = void>
struct has_hot : std::false_type {};
template <typename G>
struct has_hot<G, decltype((void) std::declval<G&>().hot, void())> : std::true_type {};
template <typename G, typename = void>
struct has_hy4_hot : std::false_type {};
template <typename G>
struct has_hy4_hot<G, decltype((void) std::declval<G&>().hy4_hot, void())> : std::true_type {};

const char* const kUnset = "HY4_LEND unset";
const char* const kMtp = "the MTP block is loaded; HY4_LEND_MTP=1 lends beside it";
const char* const kDfly = "the DFly2 drafter is loaded";
const char* const kTp = "tensor parallel";
const char* const kHelper = "helper split";
const char* const kParallel = "--parallel N";
const char* const kFetch = "the GPU fetch";
const char* const kGrow = "HY4_KV_GROW (it renumbers the expert slots)";
const char* const kChunk = "no prompt chunks (--chunk at the token window)";
const char* const kAll = "every expert in VRAM";

// a start lending is on for: asked, prompt chunks past the window, some expert outside VRAM, nothing else
hy4::LendGate on() {
    hy4::LendGate g;
    g.asked = true;
    g.chunk = 1024;
    g.window = 64;
    g.experts_outside = true;
    return g;
}

int test_slot_addr() {
    const uint8_t* base = fake_base();
    const size_t stride = 4096 + 64;
    // no table: base + s stride, slots past n1 too (v1.1.86's address), whatever n1 says
    for (int n1 : {0, 1, 7, 64})
        for (int s = 0; s < 200; ++s) CHECK(hy4::slot_addr(base, stride, s, nullptr, n1) == at(base, stride, s));
    // a table: below n1 the slot's own place, from n1 on the table's entries (not base-relative, in any order)
    const int n1 = 7;
    std::vector<u64> lend = {0x10000000ull, 0x5000ull, 0xdead0000ull, 0x7f3a00000000ull - 0x1000ull, 0x2ull,
                             0xffffffffffff0000ull};
    for (int s = 0; s < n1; ++s) CHECK(hy4::slot_addr(base, stride, s, lend.data(), n1) == at(base, stride, s));
    for (int k = 0; k < (int) lend.size(); ++k) CHECK(hy4::slot_addr(base, stride, n1 + k, lend.data(), n1) == lend[k]);
    // the boundary: n1 - 1 the last resident slot, n1 the first lent one
    CHECK(hy4::slot_addr(base, stride, n1 - 1, lend.data(), n1) == at(base, stride, n1 - 1));
    CHECK(hy4::slot_addr(base, stride, n1, lend.data(), n1) == lend[0]);
    // n1 = 0: every slot lent (lend[s])
    for (int s = 0; s < (int) lend.size(); ++s) CHECK(hy4::slot_addr(base, stride, s, lend.data(), 0) == lend[s]);
    // n1 = 1: slot 0 the base itself
    CHECK(hy4::slot_addr(base, stride, 0, lend.data(), 1) == at(base, stride, 0));
    CHECK(hy4::slot_addr(base, stride, 1, lend.data(), 1) == lend[0]);
    // 64-bit offsets: a ~50 MB blob, slot ~600 (30 GB past base) - no 32-bit wrap, with and without a table
    const size_t big = 50ull * 1024 * 1024 + 12345;
    for (int s : {0, 1, 85, 86, 599, 600, 601, 4095}) {
        CHECK(hy4::slot_addr(base, big, s, nullptr, 0) == at(base, big, s));
        CHECK(hy4::slot_addr(base, big, s, lend.data(), 4096) == at(base, big, s));   // (all below n1)
    }
    CHECK(hy4::slot_addr(base, big, 600, nullptr, 0) - (u64) reinterpret_cast<uintptr_t>(base) == 600ull * big);
    CHECK(600ull * big > 0xffffffffull);
    {   // n1 itself large: slot 600 + k lent
        std::vector<u64> t(8);
        for (int k = 0; k < 8; ++k) t[(size_t) k] = 0x900000000000ull + (u64) k * big;
        for (int s = 590; s < 608; ++s)
            CHECK(hy4::slot_addr(base, big, s, t.data(), 600) == (s < 600 ? at(base, big, s) : t[(size_t) (s - 600)]));
    }
    // int's largest slot without a table: still base + s stride in 64 bits
    CHECK(hy4::slot_addr(base, 4096, 2147483647, nullptr, 0) == at(base, 4096, 2147483647));
    return 0;
}

int test_off_reason() {
    // every condition clear: on
    CHECK(hy4::lend_off_reason(on()) == nullptr);
    // HY4_HOT is not a field (upstream's default hot set must not refuse lending)
    static_assert(!has_hot<hy4::LendGate>::value, "LendGate must not carry HY4_HOT");
    static_assert(!has_hy4_hot<hy4::LendGate>::value, "LendGate must not carry HY4_HOT");
    // defaults: not asked
    CHECK(same(hy4::lend_off_reason(hy4::LendGate{}), kUnset));
    {
        const hy4::LendGate d;
        CHECK(!d.asked && !d.mtp && !d.lend_mtp && !d.dfly && d.tp == 1 && !d.helper_split && d.parallel == 1 &&
              !d.gpu_fetch && !d.kv_grow && d.chunk == 0 && d.window == 0 && !d.experts_outside);
    }
    // each reason alone, its exact text
    {
        hy4::LendGate g = on();
        g.asked = false;
        CHECK(same(hy4::lend_off_reason(g), kUnset));
    }
    {
        hy4::LendGate g = on();
        g.mtp = true;
        CHECK(same(hy4::lend_off_reason(g), kMtp));
        g.lend_mtp = true;   // (HY4_LEND_MTP=1: lends beside the MTP block)
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    {
        hy4::LendGate g = on();
        g.lend_mtp = true;   // (HY4_LEND_MTP without the block: nothing)
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    {
        hy4::LendGate g = on();
        g.dfly = true;
        CHECK(same(hy4::lend_off_reason(g), kDfly));
        g.lend_dfly = true;
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    for (int tp : {2, 3, 4, 8}) {
        hy4::LendGate g = on();
        g.tp = tp;
        CHECK(same(hy4::lend_off_reason(g), kTp));
    }
    for (int tp : {0, 1}) {   // (tp > 1 is the reason: 1 and an unset 0 are not)
        hy4::LendGate g = on();
        g.tp = tp;
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    {
        hy4::LendGate g = on();
        g.helper_split = true;
        CHECK(same(hy4::lend_off_reason(g), kHelper));
    }
    for (int p : {2, 4, 8}) {
        hy4::LendGate g = on();
        g.parallel = p;
        CHECK(same(hy4::lend_off_reason(g), kParallel));
    }
    for (int p : {0, 1}) {
        hy4::LendGate g = on();
        g.parallel = p;
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    {
        hy4::LendGate g = on();
        g.gpu_fetch = true;
        CHECK(same(hy4::lend_off_reason(g), kFetch));
    }
    {   // F2: HY4_KV_GROW refused
        hy4::LendGate g = on();
        g.kv_grow = true;
        CHECK(same(hy4::lend_off_reason(g), kGrow));
    }
    {   // chunk <= window: refused at and below; one past is on
        hy4::LendGate g = on();
        g.chunk = g.window;
        CHECK(same(hy4::lend_off_reason(g), kChunk));
        g.chunk = g.window - 1;
        CHECK(same(hy4::lend_off_reason(g), kChunk));
        g.chunk = 0;
        CHECK(same(hy4::lend_off_reason(g), kChunk));
        g.chunk = g.window + 1;
        CHECK(hy4::lend_off_reason(g) == nullptr);
        g.chunk = 256;
        g.window = 256;
        CHECK(same(hy4::lend_off_reason(g), kChunk));
    }
    {
        hy4::LendGate g = on();
        g.experts_outside = false;
        CHECK(same(hy4::lend_off_reason(g), kAll));
    }
    // precedence: every condition set, then cleared one at a time in the contract's order - each step the next reason
    {
        hy4::LendGate g;
        g.asked = false;
        g.mtp = true;
        g.lend_mtp = false;
        g.dfly = true;
        g.tp = 4;
        g.helper_split = true;
        g.parallel = 4;
        g.gpu_fetch = true;
        g.kv_grow = true;
        g.chunk = 64;
        g.window = 64;
        g.experts_outside = false;
        CHECK(same(hy4::lend_off_reason(g), kUnset));
        g.asked = true;
        CHECK(same(hy4::lend_off_reason(g), kMtp));
        g.lend_mtp = true;
        CHECK(same(hy4::lend_off_reason(g), kDfly));
        g.dfly = false;
        CHECK(same(hy4::lend_off_reason(g), kTp));
        g.tp = 1;
        CHECK(same(hy4::lend_off_reason(g), kHelper));
        g.helper_split = false;
        CHECK(same(hy4::lend_off_reason(g), kParallel));
        g.parallel = 1;
        CHECK(same(hy4::lend_off_reason(g), kFetch));
        g.gpu_fetch = false;
        CHECK(same(hy4::lend_off_reason(g), kGrow));
        g.kv_grow = false;
        CHECK(same(hy4::lend_off_reason(g), kChunk));
        g.chunk = 1024;
        CHECK(same(hy4::lend_off_reason(g), kAll));
        g.experts_outside = true;
        CHECK(hy4::lend_off_reason(g) == nullptr);
    }
    // pairs: the earlier reason wins over the later in every pair (10 conditions, the contract's order)
    {
        auto set = [](hy4::LendGate& g, int i) {
            switch (i) {
                case 0: g.asked = false; break;
                case 1: g.mtp = true; g.lend_mtp = false; break;
                case 2: g.dfly = true; break;
                case 3: g.tp = 2; break;
                case 4: g.helper_split = true; break;
                case 5: g.parallel = 2; break;
                case 6: g.gpu_fetch = true; break;
                case 7: g.kv_grow = true; break;
                case 8: g.chunk = g.window; break;
                default: g.experts_outside = false; break;
            }
        };
        const char* const text[10] = {kUnset, kMtp, kDfly, kTp, kHelper, kParallel, kFetch, kGrow, kChunk, kAll};
        for (int a = 0; a < 10; ++a)
            for (int b = a; b < 10; ++b) {
                hy4::LendGate g = on();
                set(g, b);
                set(g, a);
                if (!same(hy4::lend_off_reason(g), text[a])) {
                    std::fprintf(stderr, "reasons %d + %d: \"%s\", wanted \"%s\"\n", a, b,
                                 hy4::lend_off_reason(g) ? hy4::lend_off_reason(g) : "(null)", text[a]);
                    return 1;
                }
            }
    }
    // the cases named in the contract: KV_GROW with tensor parallel -> tensor parallel; asked=false over everything
    {
        hy4::LendGate g = on();
        g.kv_grow = true;
        g.tp = 2;
        CHECK(same(hy4::lend_off_reason(g), kTp));
        g.mtp = true;
        g.lend_mtp = true;
        CHECK(same(hy4::lend_off_reason(g), kTp));
        g.asked = false;
        CHECK(same(hy4::lend_off_reason(g), kUnset));
    }
    // a pure function of the gate: the environment (HY4_HOT on, HY4_LEND=0, HY4_KV_GROW=1, HY4_FETCH=1) changes nothing
    set_env("HY4_HOT", "1");
    set_env("HY4_LEND", "0");
    set_env("HY4_KV_GROW", "1");
    set_env("HY4_FETCH", "1");
    set_env("HY4_LEND_MTP", "0");
    CHECK(hy4::lend_off_reason(on()) == nullptr);
    {
        hy4::LendGate g = on();
        g.mtp = true;
        g.lend_mtp = true;
        CHECK(hy4::lend_off_reason(g) == nullptr);
        g.asked = false;
        CHECK(same(hy4::lend_off_reason(g), kUnset));
    }
    // the same text on every call (the INFO line's parenthesis)
    {
        hy4::LendGate g = on();
        g.kv_grow = true;
        CHECK(std::string(hy4::lend_off_reason(g)) == std::string(hy4::lend_off_reason(g)));
    }
    return 0;
}

int test_carve_stage() {
    const long long chunk = 1024, nostage = 512, min_T = 128;
    // a full chunk: staged (with and without PSTREAM)
    for (bool ps : {false, true}) {
        CHECK(hy4::lend_carve_stage(chunk, chunk, nostage, ps, min_T));
        CHECK(hy4::lend_carve_stage(chunk + 1, chunk, nostage, ps, min_T));
    }
    // past HY4_LEND_NOSTAGE: staged; at it and below without PSTREAM: not
    CHECK(hy4::lend_carve_stage(nostage + 1, chunk, nostage, false, min_T));
    CHECK(hy4::lend_carve_stage(chunk - 1, chunk, nostage, false, min_T));
    CHECK(!hy4::lend_carve_stage(nostage, chunk, nostage, false, min_T));
    CHECK(!hy4::lend_carve_stage(nostage - 1, chunk, nostage, false, min_T));
    CHECK(!hy4::lend_carve_stage(min_T, chunk, nostage, false, min_T));   // (PSTREAM off: its min_T means nothing)
    CHECK(!hy4::lend_carve_stage(1, chunk, nostage, false, min_T));
    CHECK(!hy4::lend_carve_stage(0, chunk, nostage, false, min_T));
    // F3: PSTREAM streams the chunk (T >= its min T) - staged even at or below NOSTAGE
    CHECK(hy4::lend_carve_stage(min_T, chunk, nostage, true, min_T));
    CHECK(hy4::lend_carve_stage(min_T + 1, chunk, nostage, true, min_T));
    CHECK(hy4::lend_carve_stage(300, chunk, nostage, true, min_T));
    CHECK(hy4::lend_carve_stage(nostage, chunk, nostage, true, min_T));
    // ... and below its min T (PSTREAM does not stream it) at or below NOSTAGE: not
    CHECK(!hy4::lend_carve_stage(min_T - 1, chunk, nostage, true, min_T));
    CHECK(!hy4::lend_carve_stage(1, chunk, nostage, true, min_T));
    // PSTREAM's min T above NOSTAGE: past NOSTAGE staged anyway, below it not
    CHECK(hy4::lend_carve_stage(600, chunk, nostage, true, 700));
    CHECK(!hy4::lend_carve_stage(400, chunk, nostage, true, 700));
    CHECK(!hy4::lend_carve_stage(nostage, chunk, nostage, true, nostage + 1));
    CHECK(hy4::lend_carve_stage(nostage, chunk, nostage, true, nostage));
    // a chunk at or below NOSTAGE: the full chunk staged, one short of it not
    CHECK(hy4::lend_carve_stage(256, 256, nostage, false, min_T));
    CHECK(!hy4::lend_carve_stage(255, 256, nostage, false, min_T));
    CHECK(hy4::lend_carve_stage(512, 512, nostage, false, min_T));   // (T == chunk == nostage)
    CHECK(!hy4::lend_carve_stage(511, 512, nostage, false, min_T));
    // NOSTAGE 0: every carve staged
    CHECK(hy4::lend_carve_stage(1, chunk, 0, false, min_T));
    // the whole definition over a grid
    for (long long c : {1LL, 64LL, 128LL, 512LL, 1024LL, 4096LL})
        for (long long ns : {0LL, 1LL, 127LL, 512LL, 2048LL})
            for (long long mt : {1LL, 64LL, 128LL, 600LL})
                for (int ps = 0; ps < 2; ++ps)
                    for (long long T = 0; T <= c + 2; T += (c > 600 ? 7 : 1)) {
                        const bool want = T >= c || T > ns || (ps != 0 && T >= mt);
                        if (hy4::lend_carve_stage(T, c, ns, ps != 0, mt) != want) {
                            std::fprintf(stderr, "lend_carve_stage(%lld, %lld, %lld, %d, %lld) != %d\n", T, c, ns, ps,
                                         mt, (int) want);
                            return 1;
                        }
                    }
    return 0;
}

int test_records() {
    const size_t MB = 1024ull * 1024;
    // offsets: from the top down, hottest (r = 0) at the top, each rec_b below the one before
    {
        const size_t top = 1000, rec = 100;
        CHECK(hy4::lend_rec_off(top, rec, 0) == 900);
        CHECK(hy4::lend_rec_off(top, rec, 1) == 800);
        CHECK(hy4::lend_rec_off(top, rec, 9) == 0);
        for (int r = 0; r < 9; ++r) CHECK(hy4::lend_rec_off(top, rec, r) - hy4::lend_rec_off(top, rec, r + 1) == rec);
        CHECK(hy4::lend_rec_off(top, rec, 0) + rec == top);   // (record 0 ends exactly at the top)
    }
    {   // GB-scale: a 20 GB room's top, 48 MB records, record 400 (no 32-bit products)
        const size_t top = 20ull * 1024 * MB, rec = 48 * MB + 4096;
        CHECK(hy4::lend_rec_off(top, rec, 0) == top - rec);
        CHECK(hy4::lend_rec_off(top, rec, 400) == top - 401ull * rec);
        CHECK(hy4::lend_rec_off(top, rec, 89) == top - 90ull * rec);
    }
    // counts
    CHECK(hy4::lend_n_records(0, 1000, 100) == 10);
    CHECK(hy4::lend_n_records(50, 1000, 100) == 9);    // (a partial record at the floor: not a record)
    CHECK(hy4::lend_n_records(100, 1000, 100) == 9);
    CHECK(hy4::lend_n_records(101, 1000, 100) == 8);
    CHECK(hy4::lend_n_records(901, 1000, 100) == 0);
    CHECK(hy4::lend_n_records(900, 1000, 100) == 1);
    CHECK(hy4::lend_n_records(1000, 1000, 100) == 0);   // (floor == top)
    CHECK(hy4::lend_n_records(2000, 1000, 100) == 0);   // (top < floor: no wrap)
    CHECK(hy4::lend_n_records(1001, 1000, 100) == 0);
    CHECK(hy4::lend_n_records(0, 1000, 0) == 0);        // (rec_b == 0)
    CHECK(hy4::lend_n_records(0, 0, 0) == 0);
    CHECK(hy4::lend_n_records(0, 0, 100) == 0);
    CHECK(hy4::lend_n_records(1200 * MB, 20ull * 1024 * MB, 48 * MB) == (int) ((20ull * 1024 - 1200) / 48));
    {   // every record of the count lies in [floor, top), one more would not
        const size_t floor = 1234567, top = 9876543210ull, rec = 31 * MB + 17;
        const int n = hy4::lend_n_records(floor, top, rec);
        CHECK(n > 0);
        CHECK(hy4::lend_rec_off(top, rec, n - 1) >= floor);
        CHECK(top - (size_t) (n + 1) * rec < floor || top < (size_t) (n + 1) * rec);
    }
    // kept: top 1000, records of 100 at 900, 800, ..., 0 (r = 0 .. 9)
    {
        const size_t top = 1000, rec = 100;
        const int n = 10;
        CHECK(hy4::lend_kept(0, top, rec, n) == 10);      // (need below every record: all kept)
        CHECK(hy4::lend_kept(0, top, rec, 4) == 4);       // (capped at n_rec)
        CHECK(hy4::lend_kept(1, top, rec, n) == 9);       // (inside record 9: it goes)
        CHECK(hy4::lend_kept(100, top, rec, n) == 9);     // (on record 8's start: 8 stays, 9 goes)
        CHECK(hy4::lend_kept(101, top, rec, n) == 8);     // (one byte into record 8: it goes)
        CHECK(hy4::lend_kept(199, top, rec, n) == 8);
        CHECK(hy4::lend_kept(200, top, rec, n) == 8);
        CHECK(hy4::lend_kept(850, top, rec, n) == 1);     // (inside record 1)
        CHECK(hy4::lend_kept(900, top, rec, n) == 1);     // (on record 0's start: the hottest stays)
        CHECK(hy4::lend_kept(901, top, rec, n) == 0);     // (into the hottest: none)
        CHECK(hy4::lend_kept(1000, top, rec, n) == 0);    // (need == top)
        CHECK(hy4::lend_kept(5000, top, rec, n) == 0);    // (need above every record)
        CHECK(hy4::lend_kept(0, top, rec, 0) == 0);       // (no records)
        CHECK(hy4::lend_kept(500, top, rec, 0) == 0);
    }
    {   // records over a floor (the decode carve's end): need at or below the floor keeps all
        const size_t floor = 150, top = 1000, rec = 100;
        const int n = hy4::lend_n_records(floor, top, rec);   // (8: 900 .. 200)
        CHECK(n == 8);
        CHECK(hy4::lend_kept(0, top, rec, n) == 8);
        CHECK(hy4::lend_kept(150, top, rec, n) == 8);
        CHECK(hy4::lend_kept(200, top, rec, n) == 8);
        CHECK(hy4::lend_kept(201, top, rec, n) == 7);
    }
    {   // GB-scale: need inside record 37 and on its start
        const size_t top = 20ull * 1024 * MB, rec = 48 * MB + 4096;
        const int n = hy4::lend_n_records(1200 * MB, top, rec);
        const size_t o37 = hy4::lend_rec_off(top, rec, 37);
        CHECK(hy4::lend_kept(o37, top, rec, n) == 38);
        CHECK(hy4::lend_kept(o37 + 1, top, rec, n) == 37);
        CHECK(hy4::lend_kept(o37 + rec - 1, top, rec, n) == 37);
        CHECK(hy4::lend_kept(o37 + rec, top, rec, n) == 37);   // (record 36's start)
    }
    // the definition, seeded random rooms: kept records never overlap [0, need), every evicted one does, the kept are
    // r = 0 .. kept - 1, and every record lies in [floor, top) without overlapping another
    {
        std::mt19937_64 rng(0x4c454e44ull);   // ("LEND")
        long long checked = 0;
        for (int it = 0; it < 8000; ++it) {
            const bool big = (it & 1) != 0;
            const size_t rec = big ? MB + rng() % (64 * MB) : 64 + rng() % 4096;
            const size_t floor = big ? rng() % (2048 * MB) : rng() % 100000;
            const size_t top = floor + (big ? rng() % (24ull * 1024 * MB) : rng() % 400000);
            const int n = hy4::lend_n_records(floor, top, rec);
            CHECK(n == (int) ((top - floor) / rec));
            size_t need;
            switch (rng() % 5) {
                case 0: need = rng() % (top + rec + 1); break;
                case 1: need = n > 0 ? hy4::lend_rec_off(top, rec, (int) (rng() % (size_t) n)) : 0; break;  // (a start)
                case 2: need = n > 0 ? hy4::lend_rec_off(top, rec, (int) (rng() % (size_t) n)) + 1 : 1; break;
                case 3: need = floor > 0 ? rng() % floor : 0; break;   // (in the decode carve)
                default: need = top + rng() % 1000; break;
            }
            const int k = hy4::lend_kept(need, top, rec, n);
            CHECK(k >= 0 && k <= n);
            int brute = 0;
            for (int r = 0; r < n; ++r) {
                const size_t o = hy4::lend_rec_off(top, rec, r);
                CHECK(o >= floor && o + rec <= top);
                if (r > 0) CHECK(o + rec == hy4::lend_rec_off(top, rec, r - 1));   // (adjacent, no overlap)
                const bool overlaps = o < need;   // ([o, o + rec) meets [0, need))
                if (r < k) CHECK(!overlaps);
                else CHECK(overlaps);
                brute += o >= need;
                ++checked;
            }
            CHECK(brute == k);
            if (need <= floor) CHECK(k == n);
            if (n > 0 && need > hy4::lend_rec_off(top, rec, 0)) CHECK(k == 0);   // (into the hottest: none kept)
        }
        std::printf("  lend_kept: %lld records checked over 8000 seeded rooms\n", checked);
    }
    return 0;
}

}  // namespace

int main() {
    if (test_slot_addr()) return 1;
    std::puts("  slot_addr: ok");
    if (test_off_reason()) return 1;
    std::puts("  lend_off_reason: ok");
    if (test_carve_stage()) return 1;
    std::puts("  lend_carve_stage: ok");
    if (test_records()) return 1;
    std::puts("  lend_rec_off / lend_n_records / lend_kept: ok");
    std::puts("hy4_lend_test: ok");
    return 0;
}
