// src/spec/global_lookup_test.cpp - GlobalLookupRing unit tests (bounded ring, owner segments, determinism).
#include "maya/spec/global_lookup.hpp"

#include <cstdio>
#include <thread>
#include <vector>

using maya::spec::GlobalLookupRing;

namespace {
int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++failures; } } while (0)

int32_t out[64];
}  // namespace

int main() {
    // 1) wrap: capacity 8 keeps only the last 8 tokens; a match must still yield a continuation.
    {
        GlobalLookupRing r(8, 4, 16);
        const int32_t a[] = {1, 2, 3, 4, 5, 6};
        r.append(a, 6, 1);
        int ml = 0;
        int32_t suf[] = {9, 1, 2, 3, 4};   // suffix ending 1,2,3,4 -> continuation 5,6
        int k = r.propose(suf, 5, 8, 2, out, &ml);
        CHECK(k == 2 && out[0] == 5 && out[1] == 6);
        CHECK(ml == 4);
        const int32_t b[] = {7, 8, 9, 10, 11};
        r.append(b, 5, 1);
        CHECK(r.size() == 8);
        int32_t old_suf[] = {0, 1, 2, 3, 4};   // 1,2,3,4 was evicted (ring now 4..11)
        CHECK(r.propose(old_suf, 5, 8, 2, out, &ml) == 0);
        int32_t new_suf[] = {5, 6, 7, 8, 9, 10};
        k = r.propose(new_suf, 6, 8, 2, out, &ml);
        CHECK(k == 1 && out[0] == 11);
        CHECK(ml == 6);
    }
    // 2) cross-request match and current-request exclusion.
    {
        GlobalLookupRing r(1024, 4, 16);
        const int32_t req1[] = {10, 11, 12, 13, 14, 15, 16};
        r.append(req1, 7, 1);
        // request 2 has its own history; a match of its suffix appears in request 1 (13,14,15,16 -> continuation none
        // if matched at end; use 10..13 -> 14,15,16)
        const int32_t req2[] = {10, 11, 12, 13, 99};
        r.append(req2, 5, 2);
        int ml = 0;
        int32_t suf[] = {7, 10, 11, 12, 13};   // owner 2's own tokens 10..13 exist in req2, but owner skipped
        int k = r.propose(suf, 5, 8, 2, out, &ml);
        CHECK(k == 3 && out[0] == 14 && out[1] == 15 && out[2] == 16);
        CHECK(ml == 4);
    }
    // 3) boundary: continuation never crosses into another request's segment.
    {
        GlobalLookupRing r(1024, 4, 16);
        const int32_t req1[] = {1, 2, 3, 4};       // ends at 4: nothing after it in this segment
        r.append(req1, 4, 1);
        const int32_t req2[] = {5, 6, 7, 8};
        r.append(req2, 4, 2);
        int ml = 0;
        int32_t suf[] = {1, 2, 3, 4};   // matches req1 at its end; req2 follows but is another segment
        CHECK(r.propose(suf, 4, 8, 3, out, &ml) == 0);
    }
    // 4) same committed sequence -> same ring (owners differ but structure and answers same).
    {
        GlobalLookupRing a(256, 4, 16), b(256, 4, 16);
        const int32_t t[] = {5, 4, 3, 2, 1, 9, 8, 7, 6, 5};
        a.append(t, 10, 1);
        b.append(t, 10, 7);
        int32_t suf[] = {4, 3, 2, 1};
        int m1 = 0, m2 = 0;
        int k1 = a.propose(suf, 4, 1, 2, out, &m1);
        int32_t ob[64];
        int k2 = b.propose(suf, 4, 1, 8, ob, &m2);
        CHECK(k1 == k2 && m1 == m2);
        for (int i = 0; i < k1; ++i) CHECK(out[i] == ob[i]);
        CHECK(k1 == 1 && out[0] == 9);
    }
    // 5) bounded memory/long stream: ring stays at capacity and index rebuild path is exercised.
    {
        GlobalLookupRing r(1024, 4, 8);
        std::vector<int32_t> big(200000);
        for (size_t i = 0; i < big.size(); ++i) big[i] = (int32_t) (i % 97);
        for (size_t o = 0; o < big.size(); o += 5000) r.append(big.data() + o, std::min<size_t>(5000, big.size() - o), 1);
        CHECK(r.size() == 1024);
        int ml = 0;
        int32_t suf[] = {big[big.size() - 8], big[big.size() - 7], big[big.size() - 6], big[big.size() - 5],
                         big[big.size() - 4]};
        int k = r.propose(suf, 5, 4, 2, out, &ml);
        CHECK(k == 0 || ml >= 4);   // periodic stream may match; the ring must stay bounded and safe
    }
    // 5b) two threads interleaving append/propose (mutex; bounded; no crash; valid proposals only).
    {
        GlobalLookupRing r(256, 4, 8);
        std::atomic<int> bad{0};
        auto worker = [&](uint64_t owner, int32_t base) {
            std::vector<int32_t> seq(600);
            for (int i = 0; i < 600; ++i) seq[i] = base + (i % 17);
            int32_t o[16];
            for (int i = 0; i < 600; i += 2) {
                r.append(&seq[i], 2, owner);
                int32_t suf[6] = {base, base + 1, base + 2, base + 3, base + 4, base + 5};
                int ml = 0;
                int k = r.propose(suf, 6, 8, owner + 100, o, &ml);
                if (k < 0 || k > 8 || (k > 0 && ml < 4)) ++bad;
            }
        };
        std::thread t1(worker, 1, 1000), t2(worker, 2, 2000);
        t1.join(); t2.join();
        CHECK(bad.load() == 0);
        CHECK(r.size() <= 256);
    }
    // 5c) rebuild after wrap must not index wrapped-over slots: a fresh long stream still proposes its real tail.
    {
        GlobalLookupRing r(32, 4, 8);
        std::vector<int32_t> seq(400);
        for (int i = 0; i < 400; ++i) seq[i] = i + 1;
        r.append(seq.data(), seq.size(), 1);
        int ml = 0;
        int32_t suf[5] = {3, 4, 5, 6, 7};   // position 7 ends 4-gram 4,5,6,7 -> continuation 8,9,...
        // positions 0..2 wrapped out (lo=368); this suffix has no valid occurrence in the last 32 -> no proposal
        CHECK(r.propose(suf, 5, 4, 2, out, &ml) == 0);
        // (the last 2 tokens alone are too short for a key; the case below uses the last 4)
        int32_t suf2[4] = {seq[396], seq[397], seq[398], seq[399]};
        CHECK(r.propose(suf2, 4, 4, 2, out, &ml) == 0);   // ends at ring tail: no continuation after it
    }
    // 6) short suffix / too few history -> no proposal.
    {
        GlobalLookupRing r(64, 4, 8);
        const int32_t t[] = {1, 2, 3};
        r.append(t, 3, 1);
        int32_t suf[] = {1, 2, 3};
        CHECK(r.propose(suf, 3, 4, 2, out, nullptr) == 0);
    }
    // 8) a wrapped ring must not rebuild its table on nearly every append: at capacity the ring
    // sits at ~50% table load (its distinct keys over a 2x table), so a 50% trigger refires every
    // few appends (~550 us/token, a full rebuild per ~3 tokens); 75% rebuilds only as stale keys
    // accumulate. (the regression: thousands of rebuilds here before the fix)
    {
        GlobalLookupRing r(4096, 4, 8);
        std::vector<int32_t> seq(20000);
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = (int32_t) (i * 2654435761u);   // distinct-ish
        for (size_t i = 0; i < seq.size(); i += 64) r.append(&seq[i], std::min<size_t>(64, seq.size() - i), 1);
        CHECK(r.size() == 4096);
        CHECK(r.rebuilds() < 50);
        r.clear();
        CHECK(r.size() == 0);
        CHECK(r.rebuilds() == 0);
    }

    if (failures == 0) std::printf("global_lookup_test: ALL OK\n");
return failures == 0 ? 0 : 1;
}

