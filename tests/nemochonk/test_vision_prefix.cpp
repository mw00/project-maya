// Project Maya - nemochonk
//
// Unit tests for #1915 Part A (nested thread_pool::parallel_for deadlock freedom) and
// Part B (picture_reuse_cap + convo::prepare per-picture prefix cache clamping across
// live turns, restore points, mid-prompt cancels, and kept-conversation swaps).
#include "nc_backend.h"
#include "nc_convo.h"
#include "nc_serve.h"
#include "nc_threads.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_fail;
    }
}

struct mock_backend final : nc::backend {
    nc::backend_info info_{};
    int32_t          next_seq_ = 1;
    int32_t          next_rp_  = 1;
    std::map<int32_t, int64_t> seqs_;
    std::map<int32_t, int64_t> rps_;

    mock_backend() {
        info_.name       = "mock";
        info_.n_vocab    = 1024;
        info_.n_embd     = 64;
        info_.n_ctx      = 4096;
        info_.n_threads  = 2;
    }

    const nc::backend_info & info() const override { return info_; }
    nc::backend_memory       memory() const override { return {}; }
    nc::backend_counters     counters() const override { return {}; }

    int32_t seq_new() override {
        const int32_t id = next_seq_++;
        seqs_[id] = 0;
        return id;
    }
    void seq_free(int32_t seq) override { seqs_.erase(seq); }
    void seq_clear(int32_t seq) override { seqs_[seq] = 0; }
    void seq_copy(int32_t src, int32_t dst) override { seqs_[dst] = seqs_[src]; }
    int64_t seq_len(int32_t seq) const override {
        auto it = seqs_.find(seq);
        return it == seqs_.end() ? 0 : it->second;
    }

    nc::append_result append(int32_t seq, const nc::seq_input & in, const nc::append_options & opt) override {
        nc::append_result r{};
        const int64_t start = seqs_[seq];
        seqs_[seq] = start + in.n;
        r.n_done   = in.n;
        for (int64_t sp : opt.snap_at) {
            if (sp > start && sp <= start + in.n) {
                const int32_t rid = next_rp_++;
                rps_[rid] = sp;
                r.snaps.push_back(nc::restore_point{rid, sp, 1024});
            }
        }
        return r;
    }

    nc::restore_point rp_take(int32_t seq) override {
        const int32_t rid = next_rp_++;
        const int64_t pos = seqs_[seq];
        rps_[rid] = pos;
        return nc::restore_point{rid, pos, 1024};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override { seqs_[seq] = rps_.at(rp); }

    bool state_io() const override { return true; }
    void seq_write(int32_t seq, std::vector<uint8_t> & out) const override {
        const int64_t len = seq_len(seq);
        out.resize(sizeof(int64_t));
        std::memcpy(out.data(), &len, sizeof(int64_t));
    }
    void seq_read(int32_t seq, const uint8_t * data, size_t n) override {
        if (n != sizeof(int64_t)) { throw nc::error("bad mock seq state"); }
        int64_t len = 0;
        std::memcpy(&len, data, sizeof(int64_t));
        seqs_[seq] = len;
    }
    void rp_write(int32_t rp, std::vector<uint8_t> & out) const override {
        const int64_t pos = rps_.at(rp);
        out.resize(sizeof(int64_t));
        std::memcpy(out.data(), &pos, sizeof(int64_t));
    }
    nc::restore_point rp_read(const uint8_t * data, size_t n) override {
        if (n != sizeof(int64_t)) { throw nc::error("bad mock rp state"); }
        int64_t pos = 0;
        std::memcpy(&pos, data, sizeof(int64_t));
        const int32_t rid = next_rp_++;
        rps_[rid] = pos;
        return nc::restore_point{rid, pos, 1024};
    }
    uint64_t rp_bytes_at(int64_t) const override { return 1024; }
};

void test_nested_thread_pool() {
    nc::thread_pool tp(4);
    std::atomic<int64_t> total{0};
    tp.parallel_for(32, [&](int64_t a0, int64_t a1) {
        for (int64_t a = a0; a < a1; ++a) {
            tp.parallel_for(16, [&](int64_t b0, int64_t b1) {
                int64_t sub = 0;
                for (int64_t b = b0; b < b1; ++b) {
                    tp.parallel_for(4, [&](int64_t c0, int64_t c1) {
                        for (int64_t c = c0; c < c1; ++c) {
                            sub += 1;
                        }
                    }, 1);
                }
                total.fetch_add(sub, std::memory_order_relaxed);
            }, 1);
        }
    }, 1);
    check(total.load() == 32 * 16 * 4, "nested thread_pool::parallel_for exact sum without deadlock");
}

void test_picture_reuse_cap() {
    using pm = nc::picture_mark;
    std::vector<pm> empty;
    std::vector<pm> p1 = {{10, 0xaaa, 8}};
    std::vector<pm> p2 = {{10, 0xaaa, 8}, {30, 0xbbb, 6}};
    std::vector<pm> p2_diff_mid = {{10, 0xaaa, 8}, {30, 0xccc, 6}};
    std::vector<pm> p2_shifted  = {{10, 0xaaa, 8}, {35, 0xbbb, 6}};
    std::vector<pm> p2_span     = {{10, 0xaaa, 8}, {30, 0xbbb, 9}};
    std::vector<pm> p3 = {{10, 0xaaa, 8}, {30, 0xbbb, 6}, {50, 0xddd, 4}};

    check(nc::picture_reuse_cap(empty, empty) == INT64_MAX, "empty vs empty == INT64_MAX");
    check(nc::picture_reuse_cap(p2, p2) == INT64_MAX, "identical picture lists == INT64_MAX");
    check(nc::picture_reuse_cap(p2, p3) == 50, "append new picture caps at new picture start");
    check(nc::picture_reuse_cap(empty, p1) == 10, "text-only -> picture caps at picture start");
    check(nc::picture_reuse_cap(p2, p1) == 30, "remove last picture caps at removed picture start");
    check(nc::picture_reuse_cap(p1, empty) == 10, "remove all pictures caps at first picture start");
    check(nc::picture_reuse_cap(p2, p2_diff_mid) == 30, "replace picture digest caps at picture start");
    check(nc::picture_reuse_cap(p2, p2_shifted) == 30, "shift picture start caps at min(old, new)");
    check(nc::picture_reuse_cap(p2_shifted, p2) == 30, "shift picture earlier caps at min(old, new)");
    check(nc::picture_reuse_cap(p2, p2_span) == 30, "changed span_len caps at picture start");
}

void test_convo_picture_prefix_reuse() {
    mock_backend be;
    nc::convo_options opt;
    opt.points_max   = 16;
    opt.points_bytes = 1024 * 1024;
    opt.every        = 10;
    opt.keep_max     = 4;
    opt.keep_min     = 8;

    nc::convo cv(be, opt, [](const std::string &) {});

    auto run_turn = [&](const std::vector<int32_t> & ids,
                        const std::vector<nc::picture_mark> & pics,
                        const nc::convo_marks & mk = {},
                        bool cold = false,
                        int64_t cancel_after = -1) -> int64_t {
        std::vector<int64_t> snaps;
        const int64_t reused = cv.prepare(ids, mk, snaps, cold, pics);
        const int64_t rem    = (int64_t) ids.size() - reused;
        const int64_t todo   = (cancel_after >= 0 && cancel_after < rem) ? cancel_after : rem;
        if (todo > 0) {
            nc::seq_input in{todo, ids.data() + reused, nullptr};
            nc::append_options ao{};
            for (int64_t sp : snaps) {
                if (sp > reused && sp <= reused + todo) { ao.snap_at.push_back(sp); }
            }
            const nc::append_result ar = be.append(cv.seq(), in, ao);
            cv.read(ids, reused, ar.n_done, ar.snaps);
        }
        return reused;
    };

    // Build Turn 1: 40 tokens, pic0 at 10 (span 8), pic1 at 25 (span 5)
    std::vector<int32_t> t1(40);
    for (int i = 0; i < 40; ++i) { t1[(size_t) i] = 100 + i; }
    std::vector<nc::picture_mark> pics1 = {{10, 0x1111, 8}, {25, 0x2222, 5}};
    nc::convo_marks mk1;
    mk1.marks = {10, 25};
    check(run_turn(t1, pics1, mk1) == 0, "Turn 1 cold start reused == 0");

    // Turn 2: append 20 tokens including a new 3rd picture at 45 (span 6)
    std::vector<int32_t> t2 = t1;
    for (int i = 40; i < 60; ++i) { t2.push_back(100 + i); }
    std::vector<nc::picture_mark> pics2 = {{10, 0x1111, 8}, {25, 0x2222, 5}, {45, 0x3333, 6}};
    nc::convo_marks mk2;
    mk2.marks = {10, 25, 45};
    const int64_t r2 = run_turn(t2, pics2, mk2);
    check(r2 == 40, "Turn 2 appending new picture reuses all 40 prior tokens");

    // Turn 3: replace pic1 (at 25) with different pixel digest, same token IDs!
    std::vector<nc::picture_mark> pics3 = {{10, 0x1111, 8}, {25, 0x9999, 5}, {45, 0x3333, 6}};
    const int64_t r3 = run_turn(t2, pics3, mk2);
    check(r3 == 25, "Turn 3 replacing middle picture clamps reuse at 25");

    // Turn 4: remove pic1 (keep only pic0 at 10)
    std::vector<int32_t> t4 = t2;
    t4.push_back(200);
    std::vector<nc::picture_mark> pics4 = {{10, 0x1111, 8}};
    const int64_t r4 = run_turn(t4, pics4, mk1);
    check(r4 == 25, "Turn 4 removing pic1 clamps reuse at 25");

    // Turn 5: text-only prompt sharing prefix before pic0 (10)
    std::vector<int32_t> t5 = t4;
    t5.push_back(201);
    const int64_t r5 = run_turn(t5, {}, mk1);
    check(r5 == 10, "Turn 5 removing all pictures clamps reuse at pic0 start (10)");

    // Turn 6: mid-prompt cancel BEFORE reading new picture at 30 -> next turn with different pic at 30 must not poison prefix
    std::vector<int32_t> t6(50);
    for (int i = 0; i < 50; ++i) { t6[(size_t) i] = 300 + i; }
    std::vector<nc::picture_mark> pics6a = {{30, 0xaaaa, 5}};
    nc::convo_marks mk6;
    mk6.marks = {20};
    (void) run_turn(t6, pics6a, mk6, /*cold=*/false, /*cancel_after=*/22);
    // Live length is 22 (< 30), so pic at 30 was NEVER read. Next turn has pic at 30 with digest 0xbbbb:
    std::vector<nc::picture_mark> pics6b = {{30, 0xbbbb, 5}};
    const int64_t r6 = run_turn(t6, pics6b, mk6);
    check(r6 == 22, "Turn 6 mid-prompt cancel before pic preserves clean prefix reuse (22)");
}

void test_convo_picture_boundary_points() {
    nc::convo_options opt;
    opt.points_max   = 8;
    opt.points_bytes = 1024 * 1024;
    opt.every        = 0;  // (no periodic points: only picture boundaries can serve the reuse)
    opt.keep_max     = 0;

    auto run_turn = [](nc::convo & cv, mock_backend & be, const std::vector<int32_t> & ids,
                       const std::vector<nc::picture_mark> & pics, bool cold = false) -> int64_t {
        std::vector<int64_t> snaps;
        const int64_t reused = cv.prepare(ids, nc::convo_marks(), snaps, cold, pics);
        const int64_t rem    = (int64_t) ids.size() - reused;
        if (rem > 0) {
            nc::seq_input in{rem, ids.data() + reused, nullptr};
            nc::append_options ao{};
            for (int64_t sp : snaps) {
                if (sp > reused && sp <= (int64_t) ids.size()) { ao.snap_at.push_back(sp); }
            }
            const nc::append_result ar = be.append(cv.seq(), in, ao);
            cv.read(ids, reused, ar.n_done, ar.snaps);
        }
        return reused;
    };

    const std::vector<int32_t> text{1, 2, 3, 4, 5, 6};
    std::vector<int32_t> extended = text;
    extended.insert(extended.end(), {10, 10, 10, 12, 10, 10, 10, 13, 7, 8});
    const std::vector<nc::picture_mark> red{{6, 0x1111, 8}};
    const std::vector<nc::picture_mark> blue{{6, 0x2222, 8}};

    {
        // A cold read plans a restore point at the picture start, so a later picture change resumes there.
        mock_backend be;
        nc::convo     cv(be, opt, [](const std::string &) {});
        check(run_turn(cv, be, extended, red, /*cold=*/true) == 0, "boundary cold read starts at 0");
        const int64_t r = run_turn(cv, be, extended, blue);
        check(r == 6, "boundary cold read planned the picture start");
    }
    {
        // A picture starting exactly at the live end takes its restore point, so a later change resumes there.
        mock_backend be;
        nc::convo     cv(be, opt, [](const std::string &) {});
        check(run_turn(cv, be, text, {}) == 0, "boundary text read starts at 0");
        check(run_turn(cv, be, extended, red) == 6, "boundary picture at live end reuses the text");
        const int64_t r = run_turn(cv, be, extended, blue);
        check(r == 6, "boundary picture at live end took its restore point");
    }
}

void test_picture_needs_encode_and_cache() {
    // Issue #2215: pictures wholly covered by reused KV prefix skip vision encoding;
    // adaptive host RAM cache budget + bounded LRU avoids 512 MiB thrash and oversized wipes.
    check(!nc::picture_needs_encode(10, 8, 18), "picture ending exactly at reused skips encode");
    check(!nc::picture_needs_encode(10, 8, 50), "picture wholly inside reused skips encode");
    check(nc::picture_needs_encode(10, 8, 17), "picture straddling reused boundary needs encode");
    check(nc::picture_needs_encode(18, 8, 18), "picture starting at reused needs encode");
    check(nc::picture_needs_encode(0, 8, 0), "cold start (reused == 0) needs encode");

    constexpr uint64_t MiB = UINT64_C(1) << 20;
    constexpr uint64_t GiB = UINT64_C(1) << 30;
    check(nc::default_vision_cache_bytes(0) == 2048 * MiB, "unknown host RAM falls back to 2048 MiB");
    check(nc::default_vision_cache_bytes(8 * GiB) == 512 * MiB, "8 GiB host RAM clamps to 512 MiB floor");
    check(nc::default_vision_cache_bytes(16 * GiB) == 512 * MiB, "16 GiB host RAM yields 512 MiB");
    check(nc::default_vision_cache_bytes(32 * GiB) == 1024 * MiB, "32 GiB host RAM yields 1024 MiB");
    check(nc::default_vision_cache_bytes(64 * GiB) == 2048 * MiB, "64 GiB host RAM yields 2048 MiB");
    check(nc::default_vision_cache_bytes(256 * GiB) == 4096 * MiB, "256 GiB host RAM clamps to 4096 MiB ceiling");

    // 32 pictures totaling ~737 MiB must all stay cached under 1024 MiB budget (0 evictions, 100% hit rate).
    nc::picture_lru_cache<int> cache(1024 * MiB, 512);
    for (int i = 0; i < 32; ++i) {
        check(cache.put("pic-" + std::to_string(i), i, 23 * MiB), "32-pic insert succeeds");
    }
    check(cache.size() == 32 && cache.bytes() == 32 * 23 * MiB, "all 32 pictures retained in 1024 MiB cache");
    for (int i = 0; i < 32; ++i) {
        const int * v = cache.find("pic-" + std::to_string(i));
        check(v != nullptr && *v == i, "all 32 pictures hit on second pass");
    }

    // Oversized single entry (> cap) must not wipe existing entries.
    check(!cache.put("huge", 999, 2048 * MiB), "oversized entry rejected");
    check(cache.size() == 32 && cache.find("pic-0") != nullptr, "oversized entry leaves existing cache intact");

    // Tight byte cap evicts LRU entries cleanly while keeping MRU entries (pic-31 from loop, then pic-0 above).
    cache.set_limits(50 * MiB, 512);
    check(cache.size() == 2 && cache.bytes() == 46 * MiB, "set_limits shrinks cache to fit byte cap");
    check(cache.find("pic-0") != nullptr && cache.find("pic-31") != nullptr && cache.find("pic-1") == nullptr,
          "MRU entries survive set_limits while LRU entries evict");

    // cap == 0 disables caching and clears existing entries.
    cache.set_limits(0, 512);
    check(cache.size() == 0 && cache.bytes() == 0, "cap == 0 clears cache");
    check(!cache.put("x", 1, 1 * MiB) && cache.size() == 0, "cap == 0 refuses inserts");
}

}  // namespace

int main() {
    test_nested_thread_pool();
    test_picture_reuse_cap();
    test_convo_picture_prefix_reuse();
    test_convo_picture_boundary_points();
    test_picture_needs_encode_and_cache();
    if (g_fail != 0) {
        std::cerr << g_fail << " check(s) FAILED\n";
        return 1;
    }
    std::cout << "nc_test_vision_prefix: ALL PASS\n";
    return 0;
}
