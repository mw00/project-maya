// maya-ds4's admission serialisation (src/ds4/ds4_admit.hpp): when a request waits for one still reading its prompt,
// and what it would reuse from the state that one leaves.  No GPU, no model: a conversation here is its prompt, its
// restore points and the conditions admission compares (ablation, pictures, a free conversation).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../src/ds4/ds4_admit.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using maya::ds4::PicKey;
using maya::ds4::SerialAct;
using maya::ds4::SerialAsk;
using maya::ds4::serial_hold;
using maya::ds4::serial_reuse;

namespace {

std::vector<int> run(int start, int n) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(start + i);
    return v;
}

std::vector<int> cat(std::vector<int> a, const std::vector<int>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

// a conversation whose prompt is `ids`, reading, with the restore points a read of it keeps: the marks, then the end
// and the position before it (as a read leaves them)
SerialAct reading(const std::vector<int>& ids, const std::vector<int64_t>& marks = {}) {
    SerialAct a;
    a.ids = &ids;
    a.reading = true;
    a.points = marks;
    const int64_t tot = (int64_t) ids.size();
    a.points.push_back(tot);
    if (tot > 0) a.points.push_back(tot - 1);
    return a;
}

SerialAsk asking(const std::vector<int>& ids, int64_t free_reuse = 0, bool free_ok = true) {
    SerialAsk b;
    b.ids = &ids;
    b.free_ok = free_ok;
    b.free_reuse = free_reuse;
    return b;
}

}  // namespace

int main() {
    // ---- serial_reuse: what the state the reading prompt leaves offers the waiter
    {   // the waiter continues the state's whole prompt: the whole prompt
        const std::vector<int> a = run(1, 1000);
        const std::vector<int> b = cat(a, {9999});
        assert(serial_reuse(reading(a), asking(b)) == 1000);
    }
    {   // an edited history: the latest restore point at or before where the two first differ
        const std::vector<int> a = run(1, 1000);
        const SerialAct x = reading(a, {200, 400, 800});
        std::vector<int> b = a;
        b[600] = 77777;
        assert(serial_reuse(x, asking(b)) == 400);
        b = a;
        b[400] = 77777;   // (a point at the first difference: the state there is the same tokens)
        assert(serial_reuse(x, asking(b)) == 400);
        b = a;
        b[399] = 77777;
        assert(serial_reuse(x, asking(b)) == 200);
        // a state with no restore point in the shared part offers nothing (the rewind is to token 0)
        assert(serial_reuse(reading(a), asking(b)) == 0);
    }
    {   // the prompt's last token is always read: a waiter that is a prefix of the state is taken back to a point
        const std::vector<int> a = run(1, 1000);
        const std::vector<int> short_b = run(1, 500);
        assert(serial_reuse(reading(a), asking(short_b)) == 0);              // (no point at or before 499)
        assert(serial_reuse(reading(a, {300}), asking(short_b)) == 300);
        // the state is a prefix of the waiter: the state's whole prompt (its end point is short of the waiter's end)
        assert(serial_reuse(reading(short_b), asking(a)) == 500);
        // the same prompt either side: the position before its last token at most
        assert(serial_reuse(reading(a), asking(a)) == 999);
    }
    {   // the same picture at the same place keeps the shared run; another picture (or none) cuts it at the span's start
        const std::vector<int> a = run(1, 1000);
        SerialAct x = reading(a, {300, 600});
        SerialAsk b = asking(a);   // (the same tokens: shares up to 1000; the state's end point is not short of b's end)
        b.pics = {{500, 111}};
        assert(serial_reuse(x, b) == 300);   // (the waiter's picture 500: cut at 500 -> the point at 300)
        x.pics = b.pics;                     // (the same picture: no cut; the prompts are the same, so the
        assert(serial_reuse(x, b) == 999);    //  position before the waiter's last token)
        x.pics = {{500, 111}};
        b.pics = {{500, 222}};               // (another picture at 500)
        assert(serial_reuse(x, b) == 300);
        x.pics = {{800, 111}};
        b.pics = {{800, 222}};               // (another picture at 800: cut at 800 -> the point at 600)
        assert(serial_reuse(x, b) == 600);
        // a picture the waiter has and another it does not: the first shared span of either
        x.pics = {{200, 5}, {700, 1}};
        b.pics = {{200, 5}, {700, 1}};
        assert(serial_reuse(x, b) == 999);
        // a waiter extending the state, with a picture only the state read at 900: cut at 900 -> 600
        const std::vector<int> e = cat(a, {3});
        x.pics = {{900, 111}};
        b = asking(e);
        assert(serial_reuse(x, b) == 600);
        b.pics = {{900, 111}};
        assert(serial_reuse(x, b) == 1000);
    }
    {   // ablation settings that differ share nothing
        const std::vector<int> a = run(1, 1000);
        SerialAct x = reading(a, {300, 600});
        SerialAsk b = asking(a);
        x.ablated = true;
        assert(serial_reuse(x, b) == 0);
        x.ablated = false;
        b.ablated = true;
        assert(serial_reuse(x, b) == 0);
        x.ablated = true;
        assert(serial_reuse(x, b) == 999);
    }
    {   // empty inputs
        const std::vector<int> a = run(1, 1000), e;
        assert(serial_reuse(reading(a), asking(e)) == 0);
        assert(serial_reuse(reading(e), asking(a)) == 0);
        SerialAct nil;
        assert(serial_reuse(nil, asking(a)) == 0);
        assert(serial_reuse(reading(a), SerialAsk{}) == 0);
    }

    // ---- serial_hold: which reading request a waiter waits for (-1: none)
    {   // only a reading request holds: an answering one does not
        const std::vector<int> a = run(1, 10000);
        const std::vector<int> b = cat(a, {42});
        SerialAct x = reading(a);
        x.reading = false;   // A finished reading: answering
        assert(serial_hold({x}, asking(b), 4096).act == -1);
        x.reading = true;
        const auto h = serial_hold({x}, asking(b), 4096);
        assert(h.act == 0 && h.reuse == 10000);
    }
    {   // cold and stopped requests never wait; serial_min 0 (off) never holds
        const std::vector<int> a = run(1, 10000);
        const std::vector<int> b = cat(a, {42});
        const std::vector<SerialAct> acts{reading(a)};
        SerialAsk q = asking(b);
        q.cold = true;
        assert(serial_hold(acts, q, 4096).act == -1);
        q.cold = false;
        q.stopped = true;
        assert(serial_hold(acts, q, 4096).act == -1);
        q.stopped = false;
        assert(serial_hold(acts, q, 4096).act == 0);
        assert(serial_hold(acts, q, 0).act == -1);
    }
    {   // thresholds: serial_min, and half the request's own length
        const std::vector<int> a = run(1, 10000);
        const std::vector<int> b = run(1, 10000);   // same tokens: reuses 9999
        const std::vector<SerialAct> acts{reading(a)};
        assert(serial_hold(acts, asking(b), 9999).act == 0);
        assert(serial_hold(acts, asking(b), 10000).act == -1);
        // half of the waiter: a state whose tokens share 10000 with a 21000-token waiter offers 10000 < 10500
        assert(serial_hold({reading(a)}, asking(run(1, 21000)), 4096).act == -1);
        assert(serial_hold({reading(a)}, asking(run(1, 20000)), 4096).act == 0);   // (10000 == its half)
    }
    {   // what a free conversation (or a slot or a kept start) offers: wait only where clearly more (margin)
        const std::vector<int> a = run(1, 10000);
        const std::vector<int> b = cat(a, {42});
        const std::vector<SerialAct> acts{reading(a)};
        assert(serial_reuse(reading(a), asking(b)) == 10000);
        assert(serial_hold(acts, asking(b, 9900, true), 4096).act == -1);    // (free offers 9900: within the margin)
        assert(serial_hold(acts, asking(b, 5904, true), 4096).act == -1);    // (10000 == 5904 + 4096: not clearly more)
        assert(serial_hold(acts, asking(b, 5903, true), 4096).act == 0);     // (clearly more: wait)
        assert(serial_hold(acts, asking(b, 0, false), 4096).act == 0);       // (no free conversation: wait)
        assert(serial_hold(acts, asking(b, 0, true), 4096).act == 0);        // (a free empty one: reuse 0: wait)
    }
    {   // several reading requests: the one offering the most holds
        const std::vector<int> a = run(1, 20000);
        const std::vector<int> b = run(1, 30000);
        const std::vector<int> c = cat(run(1, 30000), {7});
        const std::vector<int> d = cat(run(1, 15000), {9});
        // c continues b's whole prompt (30000); against a it shares 20000 (a's end point)
        const std::vector<SerialAct> acts{reading(a, {5000, 15000}), reading(b)};
        const auto h = serial_hold(acts, asking(c), 4096);
        assert(h.act == 1 && h.reuse == 30000);
        // d is a's first 15000 tokens and more: a's mark at 15000 is at or before where they first differ (15000)
        const auto h2 = serial_hold(acts, asking(d), 4096);
        assert(h2.act == 0 && h2.reuse == 15000);
    }
    {   // an answering request never shadows a reading one
        const std::vector<int> a = run(1, 10000), b = run(1, 10000);
        const std::vector<int> c = cat(run(1, 10000), {5});
        SerialAct ans = reading(a);
        ans.reading = false;
        const std::vector<SerialAct> acts{ans, reading(b)};
        const auto h = serial_hold(acts, asking(c), 4096);
        assert(h.act == 1 && h.reuse == 10000);
    }
    {   // pictures and ablation in serial_hold: sharing the tokens but not the picture or the setting never waits
        const std::vector<int> a = run(1, 10000);
        const std::vector<int> b = cat(run(1, 10000), {5});
        SerialAct x = reading(a, {3000, 6000});
        SerialAsk q = asking(b);
        x.pics = {{4000, 111}};
        q.pics = {{4000, 222}};
        assert(serial_hold({x}, q, 4096).act == -1);   // (cut at 4000: the latest point is 3000 < half)
        q.pics = {{4000, 111}};
        const auto h = serial_hold({x}, q, 4096);
        assert(h.act == 0 && h.reuse == 10000);
        q.pics.clear();
        assert(serial_hold({x}, q, 4096).act == -1);   // (the state has a picture the waiter has not)
        x.pics.clear();
        x.ablated = true;
        assert(serial_hold({x}, q, 4096).act == -1);
        q.ablated = true;
        assert(serial_hold({x}, q, 4096).act == 0);
    }

    std::printf("ds4_admit_test: ok\n");
    return 0;
}
