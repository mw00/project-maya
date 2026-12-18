// src/hy4/hy4_rows.hpp - --parallel N for Hy4-Flash: ROWS, one token window that carries the rows of several requests.
//
// Request r brings a SEGMENT of rows [first, first + rows): its token and its drafts, at the consecutive positions
// pos .. pos + rows - 1 of its own sequence.  The segments lie back to back in run order, at most kRowsMax rows and
// kParMax requests in one Rows.  The Rows go through the trunk once:
//   - once for all rows: the norms, the residual mixing, every dense GEMV, the routed experts (grouped form), the CPU
//     lane's call on the union of the rows' experts, the Engram mix, the head (logits for every row)
//   - per segment: attention and the caches (KV, the indexer's rows, the sliding rings) of the segment's request, its
//     Engram rows (looked up from ITS tokens), its drafter state and ring, its accept
// A row's bits are the ones it gets in its request's own window alone (tests/hy4_rows_test.cu): the Rows
// only share the reading of the weights.
//
// What works on the types below, and where:
//   the runner (hy4_rows_run.inc): share_rows / rows_build / rows_check here, Rows through one card and over the two
//        stages (two of them alternate, RowSlot), every segment's rows of logits to its request's accept, the log
//        (RowsLog), and Impl's accessors for the others (hy4_chats_state.inc):
//          const Rows& rows_at(int stage)              the Rows a stage's thread works on now (segments in row order);
//                                                      n == 0 whenever the stage runs anything else (a window alone, a
//                                                      prompt's chunk, a STOP's tail): cleared at each Rows' end
//          ChatRows place_rows(int place, int il)      a place's caches of layer il, by value: the layer's own fields
//                                                      while the place is bound at the layer's stage (Chats::c[place] is
//                                                      stale then), else Chats::c[place].rows[il]
//        A Rows of ONE segment runs as a window alone: the runner binds its place first (chat_bind(stage, seg[0].place))
//        and passes p0 = seg[0].pos, attn_core and the drafter then work on the bound place as for a request alone.  A
//        Rows of 2 or more needs no binding for attention, snapshot or ring (each reaches its place).  HY4_AHEAD (the next
//        window's T 1 attention queued on stage 1) is off while a stage holds Rows of 2 or more.
//        chat_bind(stage, place) stays callable (a prompt read's chunk runs as one sequence at its place)
//   attention per segment (hy4_rows_attn.inc: attn_rows, taken where rows_at(stage).n > 1): for s in rows_at(stage).seg,
//        the cache kernels on rows [s.first, s.first + s.rows) with p0 = s.pos and place_rows(s.place, il)
//   the request table: places handed out to requests (Chats::c[place]), kParMax (= kChatsMax), MAYA_PAR_MAX, as many as
//        fit or a NOTE, the Engram sets (hy4_eg_sets.hpp: eg_sets[eg_set_of_rows(slot)], one a RowSlot, kRowsMax rows):
//        engram_window(const Rows&) on stage 0's thread once a Rows before stage 0 lets it go looks row t up into row t of
//        its slot's set, each segment from its own place's tokens (all before s.pos), and the runner sets sh[0/1].eg_slot
//        to the slot's set and leaves win_begin's own lookup out
//   the drafter per segment (hy4_rows_draft.inc): the live drafter state of a place (bound or not: its snap_of /
//        hring_store), the ring store per segment in head_tail(..., const Rows*), the drafts of the requests still running
//        (rows_draft), their count from share_rows
//   prompt reads between Rows (hy4_read_items.hpp): RunItem's kRead (one read at a time, its own Engram rows of a chunk)
//   the tests: rows_check, share_rows, rows_build on the CPU (tests/hy4_rows_cpu_test.cpp); on the GPU --rows-check (one
//        Rows on given inputs, every layer's output, the logits and the cache rows) against each request alone
// Everything here is plain C++ (no CUDA): the CPU tests take it as it is.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "hy4_chats_max.hpp"

namespace hy4 {

inline constexpr int kRowsMax = 16;          // a Rows' rows at most (= kMaxWin: ds4_iq's GEMVs and the window buffers)
inline constexpr int kParMax = kChatsMax;    // requests at once at most (one cap: --parallel, MAYA_PAR_MAX caps it lower)
inline constexpr int kRowSlots = 2;          // Rows in flight at most: one a stage (one card: one)
static_assert(kParMax <= kRowsMax, "every request needs a row of its own");

// One request's rows in a Rows
struct RowSeg {
    int rid = -1;           // the request (the protocol's id: what its accept and its lines carry)
    int place = -1;         // its place in the request table: Chats::c[place] holds its caches, sequence, Engram rows and
                            // drafter state
    int first = 0;          // its first row
    int rows = 0;           // its rows: 1 + its drafts (1 .. kRowsMax)
    int64_t pos = 0;        // the position of its first row (its token's); row first + i is at pos + i
};

// The segments in order, and what every row needs to know without looking its segment up
struct Rows {
    int slot = 0;                       // the RowSlot it runs in (its pinned rows, its Engram set, its events)
    int n = 0;                          // segments
    int T = 0;                          // rows (= seg[n - 1].first + seg[n - 1].rows)
    RowSeg seg[kParMax];
    // by row (t < T)
    int ids[kRowsMax] = {};             // the token of row t (the segment's token, then its drafts)
    int row_seg[kRowsMax] = {};         // its segment
    int64_t row_pos[kRowsMax] = {};     // its position in its request's sequence
    long long round = 0;                // (the runner's count: logs and tests)
};

// What a running request asks of the next Rows (the runner's input, one entry a request in the order they run)
struct RowWant {
    int rid = -1, place = -1;
    int64_t pos = 0;                    // the position of its token
    int tok = -1;                       // its token (row 0 of its segment)
    int drafts = 0;                     // the drafts it would like (its own n_draft / drafts() rule); fewer may be given
};

// The rows each request gets: everyone 1 + the drafts it wants, and while that is over `cap` the request with the most
// rows gives one up (equal: the later one), never below 1.  Equal wants give ds4's shares (2 requests: 7 drafts each,
// 4: 3, 8: 1), and what one does not want goes to the others (3 wanting 5: 6 + 5 + 5 rows).  n <= cap is the caller's
// (kParMax <= kRowsMax).  Greedy verify keeps the same tokens with fewer drafts: this changes speed only
inline std::vector<int> share_rows(const std::vector<int>& drafts, int cap = kRowsMax) {
    std::vector<int> r(drafts.size());
    int sum = 0;
    for (size_t i = 0; i < drafts.size(); ++i) sum += r[i] = 1 + std::max(0, drafts[i]);
    while (sum > cap) {
        size_t big = 0;
        for (size_t i = 1; i < r.size(); ++i)
            if (r[i] >= r[big]) big = i;
        if (r[big] <= 1) break;   // (n > cap: nothing left to give)
        --r[big];
        --sum;
    }
    return r;
}

// The Rows of `want` (in that order) with rows[i] rows for request i (share_rows'); draft_ids(i, d) gives request i's
// draft d (d < rows[i] - 1).  Nothing is cut or left out: "" and `out` whole, else the reason and `out` untouched (more
// requests than kParMax, rows.size() != want.size(), a request with no row, over kRowsMax rows in all)
template <typename DraftIds>
inline std::string rows_build(const std::vector<RowWant>& want, const std::vector<int>& rows, int slot, DraftIds draft_ids,
                              Rows& out) {
    if (want.empty() || want.size() > (size_t) kParMax) return "requests " + std::to_string(want.size());
    if (rows.size() != want.size()) return "rows for " + std::to_string(rows.size()) + " of " + std::to_string(want.size());
    int sum = 0;
    for (int r : rows) {
        if (r < 1) return "a request with no row";
        sum += r;
    }
    if (sum > kRowsMax) return "rows " + std::to_string(sum);
    Rows p;
    p.slot = slot;
    for (size_t i = 0; i < want.size(); ++i) {
        RowSeg& s = p.seg[p.n++];
        s.rid = want[i].rid;
        s.place = want[i].place;
        s.first = p.T;
        s.rows = rows[i];
        s.pos = want[i].pos;
        for (int k = 0; k < s.rows; ++k, ++p.T) {
            p.ids[p.T] = k == 0 ? want[i].tok : draft_ids((int) i, k - 1);
            p.row_seg[p.T] = p.n - 1;
            p.row_pos[p.T] = s.pos + k;
        }
    }
    out = p;
    return "";
}

// "" when the Rows are whole: 1 .. kParMax segments back to back from row 0, each 1 or more rows, T <= kRowsMax, every
// request, place and row-0 token set, the rows' segment and positions as their segment says, no request and no place
// twice, a slot that exists
inline std::string rows_check(const Rows& p) {
    if (p.n < 1 || p.n > kParMax) return "segments " + std::to_string(p.n);
    if (p.T < 1 || p.T > kRowsMax) return "rows " + std::to_string(p.T);
    if (p.slot < 0 || p.slot >= kRowSlots) return "slot " + std::to_string(p.slot);
    int next = 0;
    for (int i = 0; i < p.n; ++i) {
        const RowSeg& s = p.seg[i];
        const std::string at = "segment " + std::to_string(i);
        if (s.first != next || s.rows < 1) return at + " not where the one before ends";
        if (s.rid < 0 || s.place < 0) return at + " has no request or no place";
        if (p.ids[s.first] < 0) return at + " has no token";
        for (int j = 0; j < i; ++j)
            if (p.seg[j].rid == s.rid || p.seg[j].place == s.place)
                return "request or place twice (segments " + std::to_string(j) + ", " + std::to_string(i) + ")";
        for (int k = 0; k < s.rows; ++k)
            if (p.row_seg[s.first + k] != i || p.row_pos[s.first + k] != s.pos + k)
                return "row " + std::to_string(s.first + k) + " not its segment's";
        next = s.first + s.rows;
    }
    if (next != p.T) return "rows past the last segment";
    return "";
}

// The two-stage split: request i of the running ones (in their order) goes into slot i % 2, so that two Rows alternate
// over the stages with about half the rows each; one card or one request: all in slot 0.  A request enters a Rows only
// after its previous accept, so when its index changes (another request ended) it may skip one Rows whose slot was built
// already: no request is in every round, nothing may assume it.  Its place's caches are written by one Rows at a time
inline int rows_slot_of(int i, int running, bool two_stages) { return two_stages && running > 1 ? i % kRowSlots : 0; }

// The log (stderr): a line when the number of requests or their rows change, only where 2 or more requests share a Rows
// ("maya-hy4: rows: 3 requests, 9 rows (4+3+2)"), none with one (the c1 arm shows its absence); and at a run's end the
// count of steps with 2 or more ("maya-hy4: rows: 1234 steps of 2 or more requests").  Nothing a step in the timed decode
struct RowsLog {
    std::string last;
    long long multi = 0;
    // the line to print for this step, or ""
    std::string step(const Rows& p) {
        if (p.n < 2) {
            last.clear();
            return "";
        }
        ++multi;
        std::string s = "maya-hy4: rows: " + std::to_string(p.n) + " requests, " + std::to_string(p.T) + " rows (";
        for (int i = 0; i < p.n; ++i) s += (i ? "+" : "") + std::to_string(p.seg[i].rows);
        s += ")";
        if (s == last) return "";
        last = s;
        return s;
    }
    std::string end() const { return "maya-hy4: rows: " + std::to_string(multi) + " steps of 2 or more requests"; }
};

// What the runner's stage queues carry (runner.q[stage]): Rows, or a chunk of the one prompt read between them
enum class RunKind { kRows, kRead };
struct RunItem {
    RunKind kind = RunKind::kRows;
    int index = 0;                      // kRows: its RowSlot.  kRead: the read's chunk
};

}  // namespace hy4
