// tests/hy4_read_pics_test.cpp - the restore points of a prompt read between answers (--parallel N, --snap-every) behind a
// conversation with a picture: a later branch of that prompt has to find them.  The engine's own lines, cut out of
// src/hy4/hy4_model.cu by tools/test_hy4_read_one.py: what rd_begin (two GPUs, the read at once) and rd1_chunk (one GPU, a
// chunk at a time) do to the sequence before they read, and snap_id, the points' name.  No GPU, no model
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "hy4_ring.hpp"
#include "hy4_snap.hpp"

using namespace hy4;

struct Engine {
    static constexpr int64_t kStep = 2048;
    int64_t ring = 16896, ring_lo = 0, end = 0, mtp_done = 0, mtp_apos = 0;
    std::vector<int> tokens;
    std::vector<SnapPoint> snaps = std::vector<SnapPoint>(8);
#include "read_pics_id.inc"
    void two(const int* ids, int n, int64_t pos0) {
#include "read_pics_two.inc"
    }
    void one(const int* ids, int T, int64_t p0) {
#include "read_pics_one.inc"
    }
    void read_to(int64_t to) {   // (the windows and their points)
        for (int64_t s = (end / kStep + 1) * kStep; s <= to; s += kStep) snaps[(size_t) (s / kStep - 1)] = SnapPoint{s, snap_id(s)};
        end = to;
    }
};

int main() {
    int bad = 0;
    for (const bool two : {true, false})
        for (const int from : {0, 1000}) {   // (from: the start both prompts share, before the picture)
            Engine m;
            std::vector<int> a(9000, 7), b(9000, 7);
            for (size_t i = 1000; i < a.size(); ++i) a[i] = 8, b[i] = 9;
            const std::vector<SnapPic> pics{{1500, 42}};
            m.tokens = a;                    // (the conversation before: read_prompt gives its picture)
            m.snap_pic = pics;
            m.read_to(8192);
            if (snap_pick(m.snaps, a.data(), 8192, m.end, pics) != 3) ++bad, std::fprintf(stderr, "FAIL the picture's own points\n");
            if (two) {
                m.two(b.data() + from, 9000 - from, from);
                m.read_to(9000);
            } else {
                for (int p = from; p < 9000; p += 4096) {
                    const int T = std::min(4096, 9000 - p);
                    m.one(b.data() + p, T, p);
                    m.read_to(p + T);
                }
            }
            const int64_t at = snap_pick(m.snaps, b.data(), 8192, m.end);
            if (at != 3 || m.tokens != b)
                ++bad, std::fprintf(stderr, "FAIL %s, read from %d: a branch at 8192 finds point %lld, not 3\n",
                                    two ? "two GPUs" : "one GPU", from, (long long) at);
        }
    std::printf("hy4_read_pics_test: 4 reads, %d faults: %s\n", bad, bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
