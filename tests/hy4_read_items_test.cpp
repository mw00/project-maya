// tests/hy4_read_items_test.cpp - the prompt read between the Rows (hy4_read_items.hpp) in a simulation of the runner's
// two stage threads: queues of slot numbers and read chunks, random times a half, a STOP at any moment.  Checked: each
// chunk's stage 0 once and in order, its stage 1 after it, once and in order; stage 0 never more than two chunks ahead of
// stage 1's hand-off; the read ends once, with its last queued chunk, and with a STOP after the first chunk that saw it;
// the Rows go on beside the read, but none is in stage 0 while the read's last chunk is in stage 1 (it has the first GPU
// too, HY4_ROUTE_THREE); a second read, wanted at any moment, begun only when the first is settled; every item taken in the order it came; no stall (live reaches 0).  The planted faults
// (the bound left out, the STOP left out, the last chunk not waiting for stage 0, stage 0 not held, the
// second read asked for by `on` and `due`) have to be FOUND, else the checks prove nothing
#include <cstdio>
#include <deque>
#include <random>
#include <string>
#include <vector>

#include "hy4_read_items.hpp"

using namespace hy4;

struct Case {
    int N = 4;          // (the read's chunks)
    int slots = 2;      // (Rows slots with requests: 0, 1 or 2)
    int rounds = 6;     // (each slot's Rows before its requests end)
    int post_at = 3;    // (the time the read comes)
    int next_at = 20;   // (the time a second one comes)
    int stop_at = -1;   // (the time its STOP comes, -1: none)
    unsigned seed = 1;
    bool no_bound = false, no_stop = false, no_wait = false, no_hold = false, by_flags = false;   // (planted faults)
};

struct Item {
    int v;
    long seq;
};

struct Worker {
    bool busy = false, blocked = false;
    Item it{-1, 0};
    int left = 0;
};

// one run: "" or what went wrong
static int second = 0;   // (runs in which the second read ran too)
static std::string run(const Case& c) {
    std::mt19937 rng(c.seed), who(c.seed + 77777);
    std::uniform_int_distribution<int> dur(1, 6);
    std::deque<Item> q[2];
    long seq = 0;
    long last_seq[2] = {-1, -1};
    ReadItems ri;
    constexpr int kEnd = -2;   // (stage 1's rd_end, the lock not held: `on` false, `due` not yet true)
    int live = 0, taken = -1, next0 = 0, next1 = 0, begun = 0, told = 0, max_ahead = 0, stop_seen_k = -1, place = -1;
    int rows_left[kRowSlots] = {0, 0}, rows_in_read = 0;
    bool due = false;
    for (int s = 0; s < c.slots; ++s) {
        rows_left[s] = c.rounds;
        ++live;
        q[0].push_back(Item{s, seq++});
    }
    Worker w[2];
    for (int t = 0; t < 100000; ++t) {
        const bool stop = c.stop_at >= 0 && t >= c.stop_at;
        if (!w[0].busy && !w[0].blocked && due) {   // (rd_turn, stage 0: the read settled, its request told)
            if (next0 != next1) return "stage 0 ran " + std::to_string(next0) + " chunks, stage 1 " + std::to_string(next1);
            const int want = stop_seen_k >= 0 ? stop_seen_k + 1 : c.N;
            if (next1 != want) return std::to_string(next1) + " chunks read, " + std::to_string(want) + " expected";
            due = false;
            place = -1;
            ++told;
            --live;
        }
        // (... a line: the next read asked for and begun.  The first one whatever runs, the second one while a run goes on)
        const bool wanted = begun == 0 ? t >= c.post_at : begun == 1 && t >= c.next_at && live > 0;
        if (!w[0].busy && !w[0].blocked && wanted && (c.by_flags ? !ri.on && !due : ReadItems::may_begin(place, false))) {
            if (place >= 0) return "a read not settled was overwritten: its request is never told";
            ri = ReadItems();
            ri.begin(c.N);
            place = begun++;
            next0 = next1 = 0;
            taken = stop_seen_k = -1;
            ++live;
            q[0].push_back(Item{ReadItems::item(0), seq++});
        }
        const int lead = (int) (who() & 1);   // (either thread may get the runner's lock first)
        for (int i = 0; i < 2; ++i) {
            const int st = i ^ lead;
            Worker& x = w[st];
            const bool held = st == 0 && !c.no_hold && !ri.may_rows0();   // (rows_stage: rows_held0)
            if (!x.busy && !x.blocked && !q[st].empty() && !held) {
                x.it = q[st].front();
                q[st].pop_front();
                if (x.it.seq < last_seq[st]) return "stage " + std::to_string(st) + " took an item out of order";
                last_seq[st] = x.it.seq;
                x.blocked = true;
                if (st == 0 && !ReadItems::is_read(x.it.v)) ri.rows0 = true;
                if (st == 1 && ReadItems::is_read(x.it.v) && ri.last(ReadItems::chunk(x.it.v))) ri.alone1 = true;
            }
            if (x.blocked) {
                const int v = x.it.v;
                if (st == 0 && ReadItems::is_read(v) && !c.no_bound && !ReadItems::may_run0(ReadItems::chunk(v), taken))
                    continue;   // (rd_stage0 waits for chunk k - 2's hand-off)
                if (st == 1 && ReadItems::is_read(v) && ri.last(ReadItems::chunk(v)) && !c.no_wait && !ri.may_last1())
                    continue;   // (rd_turn: the Rows in stage 0 ends first)
                x.blocked = false;
                x.busy = true;
                x.left = dur(rng);
                if (ReadItems::is_read(v)) {
                    const int k = ReadItems::chunk(v);
                    if (st == 0) {
                        if (k != next0) return "stage 0 ran chunk " + std::to_string(k) + ", expected " + std::to_string(next0);
                        if (k - taken - 1 > max_ahead) max_ahead = k - taken - 1;
                    } else {
                        if (k != next1) return "stage 1 ran chunk " + std::to_string(k) + ", expected " + std::to_string(next1);
                        if (k >= next0) return "stage 1 ran chunk " + std::to_string(k) + " before its stage 0";
                    }
                }
            }
        }
        if (w[0].busy && !ReadItems::is_read(w[0].it.v) && w[1].busy && ReadItems::is_read(w[1].it.v) &&
            ri.last(ReadItems::chunk(w[1].it.v)))
            return "a Rows in stage 0 beside the read's last chunk in stage 1";
        for (int st = 0; st < 2; ++st) {
            Worker& x = w[st];
            if (!x.busy || --x.left > 0) continue;
            x.busy = false;
            const int v = x.it.v;
            if (st == 0 && !ReadItems::is_read(v)) ri.rows0 = false;
            if (st == 1 && ReadItems::is_read(v)) ri.alone1 = false;
            if (ReadItems::is_read(v)) {
                const int k = ReadItems::chunk(v);
                if (st == 0) {
                    ++next0;
                    int to1, n0;
                    if (stop && stop_seen_k < 0) stop_seen_k = k;   // (the first chunk whose stage 0 ended after the STOP)
                    ri.after0(k, stop && !c.no_stop, to1, n0);
                    q[1].push_back(Item{to1, seq++});
                    if (n0 >= 0) q[0].push_back(Item{n0, seq++});
                } else {
                    ++next1;
                    taken = k;   // (its copy in done: pp.copied)
                    if (ri.after1(k)) {   // (rd_end runs on without the lock)
                        x.it.v = kEnd;
                        x.busy = true;
                        x.left = dur(rng);
                    }
                }
            } else if (v == kEnd) {
                due = true;
            } else if (st == 0) {
                q[1].push_back(Item{v, seq++});
            } else {
                if (ri.on) ++rows_in_read;
                if (--rows_left[v] > 0) q[0].push_back(Item{v, seq++});
                else --live;
            }
        }
        if (begun > 0 && live == 0 && !w[0].busy && !w[1].busy && !w[0].blocked && !w[1].blocked && q[0].empty() &&
            q[1].empty()) {
            if (told != begun) return std::to_string(begun) + " reads begun, " + std::to_string(told) + " told";
            second += begun == 2;
            if (c.stop_at >= 0 && c.stop_at < c.post_at && next1 != 1) return "a STOP before the read: more than its first chunk";
            if (max_ahead > 2) return "stage 0 ran " + std::to_string(max_ahead) + " chunks ahead of stage 1";
            if (c.slots > 0 && c.N >= 4 && c.rounds >= 6 && rows_in_read == 0) return "no Rows went on beside the read";
            return "";
        }
    }
    return "stalled: live " + std::to_string(live);
}

int main() {
    int runs = 0, bad = 0, found_bound = 0, found_stop = 0, found_wait = 0, found_hold = 0, found_flags = 0, both = 0;
    for (unsigned seed = 1; seed <= 40; ++seed)
        for (int N : {1, 2, 3, 4, 7, 12})
            for (int slots : {0, 1, 2})
                for (int stop : {-1, 0, 5, 9, 14, 30}) {
                    Case c;
                    c.N = N;
                    c.slots = slots;
                    c.rounds = 6 + (int) (seed % 5);
                    c.post_at = (int) (seed % 7);
                    c.next_at = c.post_at + (int) (seed * 7 % 60);
                    c.stop_at = stop;
                    c.seed = seed * 131 + (unsigned) (N * 7 + slots * 3);
                    second = 0;
                    const std::string why = run(c);
                    both += second;
                    ++runs;
                    if (!why.empty()) {
                        if (++bad <= 10)
                            std::fprintf(stderr, "FAIL N=%d slots=%d stop=%d seed=%u: %s\n", N, slots, stop, c.seed, why.c_str());
                    }
                    if (N >= 4) {   // (the planted faults: each has to be found somewhere)
                        Case f = c;
                        f.no_bound = true;
                        if (!run(f).empty()) ++found_bound;
                        f = c;
                        f.no_stop = true;
                        if (stop >= 0 && !run(f).empty()) ++found_stop;
                    }
                    Case f = c;
                    f.no_wait = true;
                    if (!run(f).empty()) ++found_wait;
                    f = c;
                    f.no_hold = true;
                    if (!run(f).empty()) ++found_hold;
                    f = c;
                    f.by_flags = true;
                    if (!run(f).empty()) ++found_flags;
                }
    std::printf("hy4_read_items_test: %d runs (%d with a second read), %d failed; planted faults found: no bound %d times, no STOP %d times, "
                "no wait for stage 0 %d times, stage 0 not held %d times, a read not settled overwritten %d times\n",
                runs, both, bad, found_bound, found_stop, found_wait, found_hold, found_flags);
    if (bad > 0) return 1;
    if (found_bound == 0 || found_stop == 0 || found_wait == 0 || found_hold == 0 || found_flags == 0 || both == 0) {
        std::fprintf(stderr, "FAIL: a planted fault was not found (the checks prove nothing)\n");
        return 1;
    }
    std::printf("hy4_read_items_test: OK\n");
    return 0;
}
