// src/hy4/hy4_read_items.hpp - --parallel N: a prompt read between the running requests' Rows, as items of the
// runner's two queues (hy4_rows_run.inc).  The queues hold slot numbers 0 .. kRowSlots - 1 for Rows, and kRowSlots + k for
// the read's chunk k.  One read at a time.  Each stage's thread takes items in the order they came:
//   - the read starts with chunk 0 at the back of stage 0's queue, live + 1 for it;
//   - after chunk k's stage 0: chunk k into stage 1's queue, chunk k + 1 into stage 0's while the read has more (a STOP seen
//     then: no chunk after k);
//   - after chunk k's stage 1: the read ends with its last queued chunk (live - 1, Impl::rd_end);
//   - chunk k's stage 0 waits until chunk k - 2's stage 1 has taken its state (the two host buffers of the hand-off and the
//     ring of three position rows), never for a Rows;
//   - the read's last chunk's stage 1 has the FIRST GPU too, as in a read alone (HY4_ROUTE_THREE: part of its experts are
//     computed there, in stage 0's own buffers): it waits for the Rows in stage 0, and stage 0 begins none until it is done;
//   - the next read is asked for and begun once the one before it is settled: its place, set by stage 0's thread when it
//     begins and cleared there when it is settled, says so.  Not `on`: stage 1 ends the read (on false) some time before it
//     says that it is to be settled (due), and a read begun in between would wipe one whose request was never told.
// The rules alone, no CUDA: tests/hy4_read_items_test.cpp runs them in a two-stage simulation
#pragma once

#include "hy4_rows.hpp"

namespace hy4 {

struct ReadItems {
    int N = 0;         // (the read's chunks)
    int stop_at = 0;   // (chunks queued at most: N, or fewer once a STOP is seen)
    bool on = false;
    bool rows0 = false;    // (a Rows is in stage 0: its thread sets and clears it, the runner's lock held)
    bool alone1 = false;   // (the last chunk is in stage 1 or waits for rows0 to end: stage 0 begins no Rows)

    static int item(int k) { return kRowSlots + k; }
    static bool is_read(int it) { return it >= kRowSlots; }
    static int chunk(int it) { return it - kRowSlots; }
    // chunk k's stage 0 may run once stage 1 has taken chunk `taken`'s state (-1: none yet)
    static bool may_run0(int k, int taken) { return k < 2 || taken >= k - 2; }

    // whether a read may be asked for or begun: place, that of the read not settled yet (-1: none), waiting: one is asked for
    static bool may_begin(int place, bool waiting) { return place < 0 && !waiting; }
    // whether chunk k, taken by stage 1, is the read's last one (after0 has run for it: stop_at stands)
    bool last(int k) const { return k + 1 >= stop_at; }
    // stage 0 may begin a Rows / stage 1 may run the last chunk (alone1 set before)
    bool may_rows0() const { return !alone1; }
    bool may_last1() const { return !rows0; }

    void begin(int n) {
        N = stop_at = n;
        on = n > 0;
    }
    // after chunk k's stage 0 (the runner's lock held): the items that follow it.  next0 -1: nothing for stage 0
    void after0(int k, bool stop, int& to1, int& next0) {
        if (stop && k + 1 < stop_at) stop_at = k + 1;
        to1 = item(k);
        next0 = k + 1 < stop_at ? item(k + 1) : -1;
    }
    // after chunk k's stage 1 (the runner's lock held): true when it was the read's last
    bool after1(int k) {
        if (k + 1 < stop_at) return false;
        on = false;
        return true;
    }
};

}  // namespace hy4
