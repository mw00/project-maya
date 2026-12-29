#ifdef NDEBUG
#undef NDEBUG
#endif
#include "ds4_cache_swap.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

// Inject failure at the production prepare_cache_swap boundary: source read, first or later member's copy/wait.
// The outgoing active slot must remain usable even when the spare was already partially written.
int main() {
    for (int failure = -1; failure < 3; ++failure) {
        std::array<int, 2> active{41, 41}, spare{-7, -7};
        int read_calls = 0, copy_calls = 0, inflight = 1, incoming = 9;
        bool pending = true;
        const bool ready = maya::ds4::prepare_cache_swap(2, [&] {
            ++read_calls;
            return failure != 0;
        }, [&](int member) {
            ++copy_calls;
            spare[(size_t) member] = 99;  // enqueue may already have modified part of the spare before wait fails
            return failure != member + 1;
        });
        assert(read_calls == 1);
        assert(ready == (failure == -1));
        if (!maya::ds4::discard_failed_cache_swap(ready, pending, incoming, inflight)) {
            active = spare;  // the production cache_switch's publication branch
            pending = false;
            incoming = -1;
            --inflight;
        }
        assert(!pending && incoming == -1 && inflight == 0);
        assert(active == (failure == -1 ? std::array<int, 2>{99, 99} : std::array<int, 2>{41, 41}));
        assert(copy_calls == (failure == 0 ? 0 : failure == 1 ? 1 : 2));
        // Failed reservations can be retried; readiness must not leak from the previous attempted move.
        pending = true; incoming = 10; inflight = 1;
        const bool retry = maya::ds4::prepare_cache_swap(2, [] { return true; }, [](int) { return true; });
        assert(retry && !maya::ds4::discard_failed_cache_swap(retry, pending, incoming, inflight));
        assert(pending && incoming == 10 && inflight == 1);
    }
    // The table inputs (tick_flush): in turn; an input whose reader is done is taken without a wait; one whose reader
    // still runs is waited for, its own event only; an error at either step gives -1 (the caller aborts).
    {
        constexpr int kSlots = 4;
        std::array<int, kSlots> state{0, 0, 0, 0};   // the event's query: 0 done, 1 not yet, -1 an error
        int next = 0, waits = 0, last_wait = -1;
        bool wait_ok = true;
        auto take = [&] {
            return maya::ds4::take_table_input(next, kSlots, [&](int k) { return state[(size_t) k]; },
                                                 [&](int k) {
                                                     ++waits;
                                                     last_wait = k;
                                                     if (wait_ok) state[(size_t) k] = 0;
                                                     return wait_ok;
                                                 });
        };
        for (int t = 0; t < 2 * kSlots; ++t) {   // ordinary ticks: every reader done before its input comes round
            assert(take() == t % kSlots);
            state[(size_t) (t % kSlots)] = 0;
        }
        assert(waits == 0);
        for (int t = 0; t < kSlots; ++t) {   // back-to-back flushes: each input's reader still queued
            assert(take() == t);
            state[(size_t) t] = 1;
        }
        assert(waits == 0);
        assert(take() == 0 && waits == 1 && last_wait == 0);   // (the oldest input: its own reader waited for)
        assert(take() == 1 && waits == 2 && last_wait == 1);
        state[2] = -1;
        assert(take() == -1 && waits == 2);   // (a query error: no wait, an error)
        wait_ok = false;
        assert(take() == -1 && waits == 3 && last_wait == 3);   // (a wait error)
        assert(next == 0);
    }
    // #2166: cache_tick ordering (switch -> tick_flush with tab_set + swap_go on every device -> queue)
    // and TP2 ordered MXFP4 H2D/D2H swap fences.
    {
        std::vector<std::string> events;
        std::array<bool, 2> tab_flushed{false, false};
        std::array<bool, 2> swap_go_recorded{false, false};
        bool worker_woken = false;
        maya::ds4::run_cache_tick_phases(
            [&] {
                events.push_back("switch");
                assert(!tab_flushed[0] && !tab_flushed[1]);
                assert(!swap_go_recorded[0] && !swap_go_recorded[1]);
                assert(!worker_woken);
            },
            [&] {
                events.push_back("flush");
                for (size_t di = 0; di < 2; ++di) {
                    tab_flushed[di] = true;
                    swap_go_recorded[di] = true;
                }
                assert(!worker_woken);
            },
            [&] {
                events.push_back("queue");
                // Non-head device (di == 1) must also have tab_set and swap_go recorded before cache_loop wakes.
                assert(tab_flushed[0] && tab_flushed[1]);
                assert(swap_go_recorded[0] && swap_go_recorded[1]);
                worker_woken = true;
            });
        assert(events.size() == 3 && events[0] == "switch" && events[1] == "flush" && events[2] == "queue");
        assert(worker_woken);

        // TP2 MXFP4 H2D + copy_mode D2H: every member must wait on swap_go/off_turn before copying.
        std::vector<std::string> trace;
        std::array<int, 2> spare_vram{-1, -1};
        std::array<int, 2> active_vram{77, 88};
        std::array<int, 2> ram_out{-1, -1};
        auto wait_member = [&](int m) {
            assert(swap_go_recorded[(size_t) m]);
            trace.push_back("wait" + std::to_string(m));
            return true;
        };
        const bool h2d_ok = maya::ds4::prepare_ordered_cache_swap(
            2,
            [&] {
                trace.push_back("read_in");
                return true;
            },
            wait_member,
            [&](int m) {
                trace.push_back("h2d" + std::to_string(m));
                spare_vram[(size_t) m] = 100 + m;
                return true;
            });
        assert(h2d_ok && spare_vram == (std::array<int, 2>{100, 101}));
        const bool d2h_ok = maya::ds4::copy_out_ordered_cache_swap(
            2,
            wait_member,
            [&](int m) {
                trace.push_back("d2h" + std::to_string(m));
                ram_out[(size_t) m] = active_vram[(size_t) m];
                return true;
            });
        assert(d2h_ok && ram_out == active_vram);
        const std::vector<std::string> expect_trace{
            "read_in", "wait0", "h2d0", "wait1", "h2d1", "wait0", "d2h0", "wait1", "d2h1"};
        assert(trace == expect_trace);

        // If wait_member fails on non-head TP2 member 1 (e.g. shutdown or stream wait error), member 1's copy
        // must not execute and the swap must be discarded without mutating active slots.
        for (int fail_wait_m = 0; fail_wait_m < 2; ++fail_wait_m) {
            std::array<int, 2> copied{0, 0};
            const bool ok = maya::ds4::prepare_ordered_cache_swap(
                2, [] { return true; },
                [&](int m) { return m != fail_wait_m; },
                [&](int m) {
                    copied[(size_t) m] = 1;
                    return true;
                });
            assert(!ok);
            assert(copied[(size_t) fail_wait_m] == 0);
            if (fail_wait_m == 0) assert(copied[1] == 0);
            bool pending = true;
            int incoming = 5, inflight = 1;
            assert(maya::ds4::discard_failed_cache_swap(ok, pending, incoming, inflight));
            assert(!pending && incoming == -1 && inflight == 0);
        }
        for (int fail_d2h_wait = 0; fail_d2h_wait < 2; ++fail_d2h_wait) {
            std::array<int, 2> copied_out{0, 0};
            const bool ok = maya::ds4::copy_out_ordered_cache_swap(
                2,
                [&](int m) { return m != fail_d2h_wait; },
                [&](int m) {
                    copied_out[(size_t) m] = 1;
                    return true;
                });
            assert(!ok);
            assert(copied_out[(size_t) fail_d2h_wait] == 0);
            if (fail_d2h_wait == 0) assert(copied_out[1] == 0);
        }
    }
    // Off-turn idle_ev gating: only multi-group pipeline topologies have an off-turn window, and the head group
    // (when not back_group) is already idle from the tick on (fenced by swap_go / rc_go).
    {
        // Single-GPU / single-group TP (e.g. --tp 2, --tp 4): never wait on idle_ev.
        assert(!maya::ds4::copy_uses_idle_fence(0, 0, 0, -1));
        assert(!maya::ds4::copy_uses_idle_fence(1, 0, 0, -1));
        assert(!maya::ds4::copy_uses_idle_fence(1, 0, 0, 0));

        // Multi-group pipeline (2 groups, group 1 holds head, no back_grp): group 0 waits, head group 1 goes at once.
        assert(maya::ds4::copy_uses_idle_fence(2, 0, 1, -1));
        assert(!maya::ds4::copy_uses_idle_fence(2, 1, 1, -1));

        // Multi-group with DS4_SPLIT n@g (head group also runs early layers as back_grp): both groups wait.
        assert(maya::ds4::copy_uses_idle_fence(2, 0, 0, 0));
        assert(maya::ds4::copy_uses_idle_fence(2, 1, 0, 0));

        // 3-group pipeline (group 2 holds head): groups 0 and 1 wait, head group 2 goes at once.
        assert(maya::ds4::copy_uses_idle_fence(3, 0, 2, -1));
        assert(maya::ds4::copy_uses_idle_fence(3, 1, 2, -1));
        assert(!maya::ds4::copy_uses_idle_fence(3, 2, 2, -1));
    }
    std::puts("ds4_cache_swap_test: ok");
}
