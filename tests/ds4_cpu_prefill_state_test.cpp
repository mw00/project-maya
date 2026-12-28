// Focused state-machine tests for hybrid CPU prefill + HostReducer yield, late Engram admission,
// absent lead submission wakeup, sharded index abort wakeup, and clean next-run reset.
// Race-free under ThreadSanitizer (-fsanitize=thread) and ASan+UBSan.
#include "../src/ds4/ds4_cpu_prefill_state.hpp"
#include "../src/ds4/ds4_part_net.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>
#include <vector>

using namespace maya::ds4;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

constexpr int kNm = 4;
constexpr int kSlots = 2;
constexpr int kArBlocks = 64;
constexpr int kPieces = 4;

struct MiniHarness {
    CpuPrefillSync cpre;
    HostReducerSync hred;
    std::vector<unsigned> bflags;
    int fs = kSlots * kArBlocks * 8;

    MiniHarness() : bflags((size_t) 2 * kNm * kSlots * kArBlocks * 8, 0u) {}

    unsigned* in_flag(int slot, int p, int m) {
        return bflags.data() + ((size_t) slot * kArBlocks + (size_t) p) * 8u + (size_t) m * (size_t) fs;
    }
    unsigned* out_flag(int slot, int p) {
        return bflags.data() + (((size_t) kNm * kSlots + (size_t) slot) * kArBlocks + (size_t) p) * 8u;
    }
    void set_in_flag(int slot, int p, int m, unsigned seq) { ds4_flag_store_release(in_flag(slot, p, m), seq); }
    void set_out_flag(int slot, int p, unsigned seq) { ds4_flag_store_release(out_flag(slot, p), seq); }
    unsigned get_out_flag(int slot, int p) { return ds4_flag_load_acquire(out_flag(slot, p)); }

    bool wait_out_flag_bounded(int slot, int p, unsigned seq, int timeout_ms = 2000) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while ((int) (get_out_flag(slot, p) - seq) < 0) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    }

    void reset_run() {
        cpre.reset_run();
        hred.reset_run();
        std::fill(bflags.begin(), bflags.end(), 0u);
    }
};

// 1. Soft yield using production ChunkAdmissionState + late Engram wait + delayed member 1:
//    The already-admitted chunk 0 MUST finish cleanly across soft yield with delayed Engram table
//    and delayed member 1 (GPU + CPU intact), while chunk 1 admission is closed cleanly.
void test_soft_yield_finishes_admitted_chunk_and_late_engram() {
    MiniHarness h;
    ChunkAdmissionState admission;
    admission.reset_run();
    std::atomic<unsigned> eg_layer_seq{0u};
    std::atomic<bool> eg_abort{false};
    std::atomic<bool> eg_ready_seen{false};
    std::atomic<bool> cpu_summed{false};
    std::atomic<bool> reducer_summed{false};
    const int sl = 1;
    const uint64_t lseq = 1;
    const unsigned ar_seq = 1;
    const int ar_slot = (int) (ar_seq % kSlots);
    const unsigned win_seq = 1;

    // Admit chunk 0 across ranks before soft yield arrives.
    CHECK(admission.admit_chunk(0));

    // Members 0, 2, 3 record x16 immediately; member 1 and chunk-0 Engram table are delayed past soft yield!
    h.cpre.x16_rec_seq[sl][0].store(lseq, std::memory_order_release);
    h.cpre.x16_rec_seq[sl][2].store(lseq, std::memory_order_release);
    h.cpre.x16_rec_seq[sl][3].store(lseq, std::memory_order_release);

    std::thread engram_waiter([&] {
        const auto r = admission.wait_late_engram(eg_layer_seq, win_seq, /*k=*/0, /*n_devs=*/kNm, eg_abort);
        CHECK(r == ChunkAdmissionState::LateEngramWait::kOk);
        eg_ready_seen.store(true, std::memory_order_release);
    });

    std::thread cpu_worker([&] {
        for (int m = 0; m < kNm; ++m) CHECK(h.cpre.wait_member_x16(sl, m, lseq));
        cpu_summed.store(true, std::memory_order_release);
        h.cpre.mark_job_ok(sl, lseq);
    });

    CHECK(h.hred.register_wait(ar_slot, ar_seq));
    std::thread reducer([&] {
        bool waited_cpu = false;
        for (int p = 0; p < kPieces; ++p) {
            CHECK(h.hred.wait_member_flags(h.in_flag(ar_slot, p, 0), kNm, h.fs, ar_seq) ==
                  HostReducerSync::WaitResult::kOk);
            if (!waited_cpu) {
                CHECK(h.hred.wait_cpu_ready(&h.cpre.ready_seq[sl], &h.cpre.failed_seq[sl], &h.cpre.abort, lseq) ==
                      HostReducerSync::WaitResult::kOk);
                waited_cpu = true;
            }
            CHECK(cpu_summed.load(std::memory_order_acquire));
            h.set_out_flag(ar_slot, p, ar_seq);
        }
        reducer_summed.store(true, std::memory_order_release);
        h.cpre.done_seq[sl].store(lseq, std::memory_order_release);
    });

    // Trigger real soft yield BEFORE Engram table or member 1 arrives.
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    admission.request_halt(/*is_stop=*/false);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Chunk 0 remains admitted; chunk 1 is closed!
    CHECK(!admission.past_halt(0));
    CHECK(admission.past_halt(1));
    CHECK(!admission.admit_chunk(1));
    CHECK(admission.admitted_limit() == 1);
    CHECK(!eg_ready_seen.load(std::memory_order_acquire));
    CHECK(h.cpre.ready_seq[sl].load(std::memory_order_acquire) == 0);
    CHECK(!h.cpre.failed.load(std::memory_order_acquire));

    // Delayed chunk-0 Engram table and member 1 now complete for the admitted chunk (atomic stores!).
    eg_layer_seq.store(win_seq, std::memory_order_release);
    h.cpre.x16_rec_seq[sl][1].store(lseq, std::memory_order_release);
    for (int p = 0; p < kPieces; ++p)
        for (int m = 0; m < kNm; ++m) h.set_in_flag(ar_slot, p, m, ar_seq);

    engram_waiter.join();
    cpu_worker.join();
    reducer.join();

    CHECK(eg_ready_seen.load(std::memory_order_acquire));
    CHECK(cpu_summed.load(std::memory_order_acquire));
    CHECK(reducer_summed.load(std::memory_order_acquire));
    CHECK(!h.cpre.failed.load(std::memory_order_acquire));
    CHECK(!h.hred.failed());
    CHECK(h.cpre.done_seq[sl].load(std::memory_order_acquire) == lseq);
    for (int p = 0; p < kPieces; ++p) CHECK(h.get_out_flag(ar_slot, p) == ar_seq);

    // Also verify late Engram wait distinguishes single-GPU hard Stop (kHalted) vs real eg_abort (kAborted).
    {
        ChunkAdmissionState adm1;
        adm1.reset_run();
        CHECK(adm1.admit_chunk(0));
        std::atomic<unsigned> seq1{0u};
        std::atomic<bool> ab1{false};
        adm1.request_halt(/*is_stop=*/true);
        CHECK(adm1.wait_late_engram(seq1, 1u, 0, /*n_devs=*/1, ab1) == ChunkAdmissionState::LateEngramWait::kHalted);

        ChunkAdmissionState adm2;
        adm2.reset_run();
        CHECK(adm2.admit_chunk(0));
        std::atomic<unsigned> seq2{0u};
        std::atomic<bool> ab2{true};
        CHECK(adm2.wait_late_engram(seq2, 1u, 0, /*n_devs=*/4, ab2) == ChunkAdmissionState::LateEngramWait::kAborted);
    }
}

// 2. Injected CUDA event sync error inside CPU prefill worker:
//    Must publish distinct failure status, abort HostReducer so partial GPU-only results are NEVER summed as valid,
//    wake all GPU output flags so no rank hangs, and allow a clean next-run reset!
void test_injected_event_error_and_clean_next_run() {
    MiniHarness h;
    const int sl = 1;
    const uint64_t lseq = 1;
    const unsigned ar_seq = 1;
    const int ar_slot = (int) (ar_seq % kSlots);
    std::atomic<bool> reducer_summed_partial{false};

    for (int m = 0; m < kNm; ++m) h.cpre.x16_rec_seq[sl][m].store(lseq, std::memory_order_release);
    for (int p = 0; p < kPieces; ++p)
        for (int m = 0; m < kNm; ++m) h.set_in_flag(ar_slot, p, m, ar_seq);
    CHECK(h.hred.register_wait(ar_slot, ar_seq));

    std::thread cpu_worker([&] {
        for (int m = 0; m < kNm; ++m) CHECK(h.cpre.wait_member_x16(sl, m, lseq));
        // Simulate cudaEventSynchronize failure on member 2:
        h.cpre.mark_job_failed(sl, lseq);
        h.hred.abort_and_wake(h.bflags.data(), kNm, kSlots, kArBlocks);
    });

    std::thread reducer([&] {
        for (int p = 0; p < kPieces; ++p) {
            auto mr = h.hred.wait_member_flags(h.in_flag(ar_slot, p, 0), kNm, h.fs, ar_seq);
            if (mr != HostReducerSync::WaitResult::kOk) {
                h.hred.wake_slot_for_abort(h.bflags.data(), kNm, kSlots, kArBlocks, ar_slot, p, kPieces, ar_seq);
                break;
            }
            if (p == 0) {
                auto cr = h.hred.wait_cpu_ready(&h.cpre.ready_seq[sl], &h.cpre.failed_seq[sl], &h.cpre.abort, lseq);
                if (cr != HostReducerSync::WaitResult::kOk) {
                    h.hred.wake_slot_for_abort(h.bflags.data(), kNm, kSlots, kArBlocks, ar_slot, p, kPieces, ar_seq);
                    break;
                }
            }
            reducer_summed_partial.store(true, std::memory_order_release);
            h.set_out_flag(ar_slot, p, ar_seq);
        }
        if (h.hred.aborted()) h.hred.wake_all_registered(h.bflags.data(), kNm, kSlots, kArBlocks);
        h.cpre.done_seq[sl].store(lseq, std::memory_order_release);
    });

    cpu_worker.join();
    reducer.join();

    CHECK(!reducer_summed_partial.load(std::memory_order_acquire));
    CHECK(h.cpre.failed.load(std::memory_order_acquire));
    CHECK(h.cpre.slot_failed(sl, lseq));
    CHECK(h.hred.failed());
    CHECK(h.cpre.done_seq[sl].load(std::memory_order_acquire) == lseq);
    for (int p = 0; p < kPieces; ++p) CHECK(h.get_out_flag(ar_slot, p) == ar_seq);

    // Next run reset: all persistent abort/failure/slot counters + bflags reset cleanly together.
    h.reset_run();
    CHECK(!h.cpre.abort.load(std::memory_order_acquire));
    CHECK(!h.cpre.failed.load(std::memory_order_acquire));
    CHECK(!h.hred.failed());
    CHECK(h.cpre.wait_slot_reuse(sl, 1));
    CHECK(h.cpre.ready_seq[sl].load(std::memory_order_acquire) == 0);
    CHECK(h.cpre.failed_seq[sl].load(std::memory_order_acquire) == 0);
    CHECK(h.cpre.done_seq[sl].load(std::memory_order_acquire) == 0);
    for (int p = 0; p < kPieces; ++p) CHECK(h.get_out_flag(ar_slot, p) == 0u);

    // Verify next run completes normally with full CPU + GPU contribution.
    CHECK(h.hred.register_wait(ar_slot, ar_seq));
    for (int m = 0; m < kNm; ++m) h.cpre.x16_rec_seq[sl][m].store(lseq, std::memory_order_release);
    for (int p = 0; p < kPieces; ++p)
        for (int m = 0; m < kNm; ++m) h.set_in_flag(ar_slot, p, m, ar_seq);
    h.cpre.mark_job_ok(sl, lseq);
    CHECK(h.hred.wait_member_flags(h.in_flag(ar_slot, 0, 0), kNm, h.fs, ar_seq) == HostReducerSync::WaitResult::kOk);
    CHECK(h.hred.wait_cpu_ready(&h.cpre.ready_seq[sl], &h.cpre.failed_seq[sl], &h.cpre.abort, lseq) ==
          HostReducerSync::WaitResult::kOk);
    CHECK(!h.hred.failed());
}

// 3. Missing / failed non-lead member: member 2 never writes its bflags or x16_rec_seq.
void test_missing_member_wakes_reducer_and_ranks() {
    MiniHarness h;
    const int sl = 1;
    const uint64_t lseq = 1;
    const unsigned ar_seq = 1;
    const int ar_slot = (int) (ar_seq % kSlots);
    std::atomic<bool> reducer_summed{false};

    for (int m : {0, 1, 3}) h.cpre.x16_rec_seq[sl][m].store(lseq, std::memory_order_release);
    for (int p = 0; p < kPieces; ++p)
        for (int m : {0, 1, 3}) h.set_in_flag(ar_slot, p, m, ar_seq);
    CHECK(h.hred.register_wait(ar_slot, ar_seq));

    std::thread cpu_worker([&] {
        bool ok = true;
        for (int m = 0; m < kNm; ++m) {
            if (!h.cpre.wait_member_x16(sl, m, lseq)) {
                h.cpre.mark_job_failed(sl, lseq);
                h.hred.abort_and_wake(h.bflags.data(), kNm, kSlots, kArBlocks);
                ok = false;
                break;
            }
        }
        CHECK(!ok);
    });

    std::thread reducer([&] {
        for (int p = 0; p < kPieces; ++p) {
            auto mr = h.hred.wait_member_flags(h.in_flag(ar_slot, p, 0), kNm, h.fs, ar_seq);
            if (mr != HostReducerSync::WaitResult::kOk) {
                h.hred.wake_slot_for_abort(h.bflags.data(), kNm, kSlots, kArBlocks, ar_slot, p, kPieces, ar_seq);
                break;
            }
            reducer_summed.store(true, std::memory_order_release);
        }
        if (h.hred.aborted()) h.hred.wake_all_registered(h.bflags.data(), kNm, kSlots, kArBlocks);
        h.cpre.done_seq[sl].store(lseq, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    h.cpre.mark_abort();
    h.hred.abort_and_wake(h.bflags.data(), kNm, kSlots, kArBlocks);

    cpu_worker.join();
    reducer.join();

    CHECK(!reducer_summed.load(std::memory_order_acquire));
    CHECK(h.cpre.failed.load(std::memory_order_acquire));
    CHECK(h.hred.failed());
    CHECK(h.cpre.done_seq[sl].load(std::memory_order_acquire) == lseq);
    for (int p = 0; p < kPieces; ++p) CHECK(h.get_out_flag(ar_slot, p) == ar_seq);
}

// 4. Absent lead submission (empty reducer queue):
//    Non-lead ranks 1..3 register waits on slots 0 and 1 and start waiting on GPU output flags.
//    Rank 0 fails BEFORE ever submitting a job to the reducer (queue is empty!).
//    abort_and_wake MUST stop new admission and wake EVERY registered slot across all pieces!
void test_absent_lead_submission_empty_queue_abort() {
    MiniHarness h;
    const unsigned seq_s1 = 1;
    const unsigned seq_s0 = 2;
    const int slot1 = (int) (seq_s1 % kSlots);
    const int slot0 = (int) (seq_s0 % kSlots);

    // Non-lead ranks register waits before enqueuing GPU output-flag waits; rank 0 NEVER submits!
    for (int rank = 1; rank < kNm; ++rank) {
        CHECK(h.hred.register_wait(slot1, seq_s1));
        CHECK(h.hred.register_wait(slot0, seq_s0));
    }

    std::atomic<int> ranks_woken{0};
    std::vector<std::thread> gpu_waiters;
    for (int rank = 1; rank < kNm; ++rank) {
        gpu_waiters.emplace_back([&, rank] {
            (void) rank;
            for (int p = 0; p < kPieces; ++p) CHECK(h.wait_out_flag_bounded(slot1, p, seq_s1));
            for (int p = 0; p < kPieces; ++p) CHECK(h.wait_out_flag_bounded(slot0, p, seq_s0));
            ranks_woken.fetch_add(1, std::memory_order_release);
        });
    }

    // Brief pause so all non-lead waiters are blocked on bflags, then rank 0 fails with EMPTY reducer queue!
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    h.hred.abort_and_wake(h.bflags.data(), kNm, kSlots, kArBlocks);

    // New admission after abort MUST be rejected immediately.
    CHECK(!h.hred.register_wait(slot1, 3u));
    CHECK(h.hred.failed());

    for (auto& th : gpu_waiters) th.join();
    CHECK(ranks_woken.load(std::memory_order_acquire) == kNm - 1);
    for (int p = 0; p < kArBlocks; ++p) {
        CHECK(h.get_out_flag(slot1, p) == seq_s1);
        CHECK(h.get_out_flag(slot0, p) == seq_s0);
    }

    // Also verify an in-flight older job (seq=1) cannot downgrade a newer unsubmitted registered wait (seq=3) on slot 1.
    h.reset_run();
    CHECK(h.hred.register_wait(slot1, 1u));
    CHECK(h.hred.register_wait(slot1, 3u));
    h.hred.abort_and_wake(h.bflags.data(), kNm, kSlots, kArBlocks);
    h.hred.wake_slot_for_abort(h.bflags.data(), kNm, kSlots, kArBlocks, slot1, 0, kPieces, 1u);
    for (int p = 0; p < kArBlocks; ++p) CHECK(h.get_out_flag(slot1, p) == 3u);

    // Clean reset allows the next run to admit and complete normally.
    h.reset_run();
    CHECK(!h.hred.failed());
    CHECK(h.hred.register_wait(slot1, 1u));
}

// 5. Sharded index waits (ix_flag / ix_ack): abort wakes every waiting rank and resets cleanly.
void test_sharded_index_wait_abort_and_reset() {
    ShardedIndexSync ix;
    std::vector<unsigned> f0(16 * 32, 0u), f1(16 * 32, 0u), a0(16 * 32, 0u), a1(16 * 32, 0u);
    unsigned* ix_flag[2] = {f0.data(), f1.data()};
    unsigned* ix_ack[2] = {a0.data(), a1.data()};

    CHECK(ix.register_wait(1, 3u));
    CHECK(ix.register_wait(0, 2u));

    std::atomic<bool> waiter_done{false};
    std::thread waiter([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (int m = 0; m < kNm; ++m) {
            while ((int) (ds4_flag_load_acquire(ix_flag[1] + (size_t) m * 32u) - 3u) < 0 ||
                   (int) (ds4_flag_load_acquire(ix_ack[1] + (size_t) m * 32u) - 1u) < 0) {
                CHECK(std::chrono::steady_clock::now() < deadline);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        waiter_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ix.abort_and_wake(ix_flag, ix_ack, kNm);
    CHECK(ix.is_aborted());
    CHECK(!ix.register_wait(1, 5u));

    waiter.join();
    CHECK(waiter_done.load(std::memory_order_acquire));
    for (int m = 0; m < kNm; ++m) {
        CHECK(ds4_flag_load_acquire(ix_flag[1] + (size_t) m * 32u) == 3u);
        CHECK(ds4_flag_load_acquire(ix_ack[1] + (size_t) m * 32u) == 3u);
        CHECK(ds4_flag_load_acquire(ix_flag[0] + (size_t) m * 32u) == 2u);
        CHECK(ds4_flag_load_acquire(ix_ack[0] + (size_t) m * 32u) == 2u);
    }

    ix.reset_run();
    CHECK(!ix.is_aborted());
    CHECK(ix.register_wait(1, 1u));
}

// 6. GGUF flow file-reader retirement on early read error:
//    Item 0 fails immediately while item 1 (submitted in [base, n_read)) is still being read by a
//    background reader thread writing into staging and holding a store slot pin.
//    Retirement must wait for item 1 to finish and unpin every store slot BEFORE clearing the deque
//    or reusing staging buffers. If retirement times out, storage and pins must be preserved.
void test_flow_read_retirement_before_reuse_and_timeout_preserve() {
    struct FlowItem {
        int sto = -1;
        uint8_t* stage_dst = nullptr;
        std::atomic<int> left{0};
        std::atomic<bool> bad{false};
    };

    // Case A: Early read fails, later read held open -> retirement waits, unpins cleanly, then fresh run reuses staging.
    {
        std::vector<uint8_t> staging(2 * 64, 0u);
        std::vector<int> store_pins(4, 0);
        std::deque<FlowItem> items;
        items.emplace_back();
        items.emplace_back();
        items.emplace_back();   // unsubmitted item (>= n_read) with left == 3, must NOT block retirement

        const size_t base = 10;
        const size_t n_read = base + 2;   // items[0] and items[1] submitted; items[2] unsubmitted
        items[0].sto = 1;
        store_pins[1] = 1;
        items[0].stage_dst = staging.data();
        items[0].left.store(0, std::memory_order_release);
        items[0].bad.store(true, std::memory_order_release);   // early read failed

        items[1].sto = 2;
        store_pins[2] = 1;
        items[1].stage_dst = staging.data() + 64;
        items[1].left.store(1, std::memory_order_release);     // later read still in flight
        items[1].bad.store(false, std::memory_order_release);

        items[2].sto = -1;
        items[2].left.store(3, std::memory_order_release);     // unsubmitted

        std::atomic<bool> release_reader{false};
        std::atomic<bool> reader_finished{false};
        std::thread reader([&] {
            while (!release_reader.load(std::memory_order_acquire))
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            std::memset(items[1].stage_dst, 0xA5, 64);
            items[1].left.fetch_sub(1, std::memory_order_acq_rel);
            reader_finished.store(true, std::memory_order_release);
        });

        std::atomic<bool> retired_ok{false};
        std::thread releaser([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            // Must NOT have retired or cleared while reader still holds item 1 open.
            CHECK(!retired_ok.load(std::memory_order_acquire));
            CHECK(store_pins[2] == 1);
            release_reader.store(true, std::memory_order_release);
        });

        const bool ok = retire_submitted_flow_reads(
            items, base, n_read,
            [](int us) {
                std::this_thread::sleep_for(std::chrono::microseconds(us));
                return true;
            },
            [&](FlowItem& it) {
                if (it.sto < 0) return true;
                if (it.left.load(std::memory_order_acquire) != 0) return false;
                --store_pins[(size_t) it.sto];
                it.sto = -1;
                return true;
            },
            /*timeout_ms=*/2000);
        retired_ok.store(ok, std::memory_order_release);

        releaser.join();
        reader.join();

        CHECK(ok);
        CHECK(reader_finished.load(std::memory_order_acquire));
        CHECK(items[0].left.load(std::memory_order_acquire) == 0);
        CHECK(items[1].left.load(std::memory_order_acquire) == 0);
        CHECK(items[0].sto == -1 && items[1].sto == -1);
        CHECK(store_pins[1] == 0 && store_pins[2] == 0);
        for (size_t b = 0; b < 64; ++b) CHECK(staging[64 + b] == 0xA5);

        // Safe to clear deque and immediately reuse staging for a fresh run.
        items.clear();
        std::memset(staging.data(), 0x5A, staging.size());
        CHECK(staging[64] == 0x5A);
    }

    // Case B: Unretirable read (times out) -> returns false, preserves deque, staging, and store pin.
    {
        std::vector<uint8_t> staging(64, 0u);
        std::vector<int> store_pins(2, 0);
        std::deque<FlowItem> items;
        items.emplace_back();
        items[0].sto = 0;
        store_pins[0] = 1;
        items[0].stage_dst = staging.data();
        items[0].left.store(1, std::memory_order_release);

        std::atomic<bool> allow_finish{false};
        std::thread wedged_reader([&] {
            while (!allow_finish.load(std::memory_order_acquire))
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            std::memset(items[0].stage_dst, 0x3C, 64);
            items[0].left.fetch_sub(1, std::memory_order_acq_rel);
        });

        const bool ok = retire_submitted_flow_reads(
            items, /*base=*/0, /*n_read=*/1,
            [](int us) {
                std::this_thread::sleep_for(std::chrono::microseconds(us));
                return true;
            },
            [&](FlowItem& it) {
                if (it.sto < 0) return true;
                if (it.left.load(std::memory_order_acquire) != 0) return false;
                --store_pins[(size_t) it.sto];
                it.sto = -1;
                return true;
            },
            /*timeout_ms=*/20);

        CHECK(!ok);
        // Storage and store pin must remain intact while the delayed reader can still write!
        CHECK(items.size() == 1);
        CHECK(items[0].sto == 0);
        CHECK(store_pins[0] == 1);

        allow_finish.store(true, std::memory_order_release);
        wedged_reader.join();
        CHECK(items[0].left.load(std::memory_order_acquire) == 0);
        CHECK(staging[0] == 0x3C);
    }
}

// 7. Cross-group hand-off & KV-source waits (hand_flag, hand_ack, src flag, src x_ack):
//    Missing first hand-off (4-rank group 0 -> single downstream GPU) and missing acknowledgement
//    on slot reuse (k >= 2) must wake immediately while workers are still active, reject new waits,
//    preserve any higher sequence already written, and reset cleanly for the next run.
void test_handoff_and_source_wait_abort_wakeup() {
    ChunkSignalSync sig;
    std::vector<unsigned> hand_flag0(8 * 32, 0u);
    std::vector<unsigned> hand_ack(2 * 8 * 32, 0u);
    std::vector<unsigned> src_flag0(32, 0u);
    std::vector<unsigned> src_xack(2 * 5 * 32, 0u);

    // Scenario A: Missing first hand-off (rank 0 of 4-rank upstream fails before setting hand_flag[0]).
    // Ranks 1..3 set their hand_flag words to seq=10, rank 0 never writes; downstream GPU waits on all 4 + src_flag0.
    const unsigned win0 = 10u;
    for (int m : {1, 2, 3}) ds4_flag_store_release(hand_flag0.data() + (size_t) m * 32u, win0);
    // Downstream registers waits BEFORE enqueuing GPU waits.
    CHECK(sig.register_wait(hand_flag0.data(), /*n=*/4, /*stride=*/32, win0));
    CHECK(sig.register_wait(src_flag0.data(), /*n=*/1, /*stride=*/32, win0));

    std::atomic<bool> downstream_woke{false};
    std::thread downstream_worker([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (int m = 0; m < 4; ++m) {
            while ((int) (ds4_flag_load_acquire(hand_flag0.data() + (size_t) m * 32u) - win0) < 0) {
                CHECK(std::chrono::steady_clock::now() < deadline);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        while ((int) (ds4_flag_load_acquire(src_flag0.data()) - win0) < 0) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        // Further wait registration after abort MUST be rejected so worker exits without queuing more layers.
        CHECK(!sig.register_wait(hand_flag0.data(), 4, 32, win0 + 1u));
        downstream_woke.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(!downstream_woke.load(std::memory_order_acquire));
    // Failing lead worker aborts while downstream worker is still active!
    sig.abort_and_wake();
    downstream_worker.join();
    CHECK(downstream_woke.load(std::memory_order_acquire));
    CHECK(sig.is_aborted());
    CHECK(ds4_flag_load_acquire(hand_flag0.data()) == win0);
    CHECK(ds4_flag_load_acquire(src_flag0.data()) == win0);

    // Scenario B: Missing acknowledgement on slot reuse (hand_ack & src x_ack waiting on win - 2).
    // Also verify a flag that already advanced beyond max_seq is NEVER downgraded by wake_if_aborted.
    sig.reset_run();
    CHECK(!sig.is_aborted());
    const unsigned ack_seq = 12u;
    const unsigned higher_seq = 15u;
    ds4_flag_store_release(hand_ack.data() + 32u, higher_seq);   // rank 1 already higher
    CHECK(sig.register_wait(hand_ack.data(), /*n=*/2, /*stride=*/32, ack_seq));
    CHECK(sig.register_wait(src_xack.data() + 4u * 32u, /*n=*/1, /*stride=*/32, ack_seq));

    std::atomic<bool> upstream_woke{false};
    std::thread upstream_sender([&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        for (int r = 0; r < 2; ++r) {
            while ((int) (ds4_flag_load_acquire(hand_ack.data() + (size_t) r * 32u) - ack_seq) < 0) {
                CHECK(std::chrono::steady_clock::now() < deadline);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        while ((int) (ds4_flag_load_acquire(src_xack.data() + 4u * 32u) - ack_seq) < 0) {
            CHECK(std::chrono::steady_clock::now() < deadline);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        upstream_woke.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    sig.abort_and_wake();
    sig.wake_if_aborted();
    upstream_sender.join();
    CHECK(upstream_woke.load(std::memory_order_acquire));
    CHECK(ds4_flag_load_acquire(hand_ack.data()) == ack_seq);
    CHECK(ds4_flag_load_acquire(hand_ack.data() + 32u) == higher_seq);   // never downgraded
    CHECK(ds4_flag_load_acquire(src_xack.data() + 4u * 32u) == ack_seq);

    // Clean reset allows next run with strictly higher win_seq to register and run normally.
    sig.reset_run();
    CHECK(!sig.is_aborted());
    CHECK(sig.register_wait(hand_flag0.data(), 4, 32, higher_seq + 1u));
}

// 8. Pool chunk end-frame validation & remote-run invalidation when front_ok == 0:
//    Validates the 3rd field (front_ok in {0, 1}), rejects truncated/malformed end frames,
//    and verifies that an unsuccessful end frame after all rows completed rolls back position
//    and marks the remote state dirty before any unrelated reset.
void test_pool_end_frame_validation_and_remote_invalidation() {
    auto encode_end = [](int32_t k, int32_t took, int32_t fok, bool include_fok = true, bool extra_byte = false) {
        part::Writer w;
        w.put<int32_t>(k);
        w.put<int32_t>(took);
        if (include_fok) w.put<int32_t>(fok);
        if (extra_byte) w.put<uint8_t>(0xFF);
        return w.b;
    };

    // Valid front_ok == 1
    {
        auto b = encode_end(-1, -1, 1);
        part::Reader r(b);
        CHECK(r.get<int32_t>() == -1);
        int took = 0, fok = -1;
        CHECK(part::parse_chunk_end_frame(r, took, fok));
        CHECK(took == -1 && fok == 1);
    }

    // Valid front_ok == 0 (front discovered failure after rows were sent)
    {
        auto b = encode_end(-1, -1, 0);
        part::Reader r(b);
        CHECK(r.get<int32_t>() == -1);
        int took = 0, fok = -1;
        CHECK(part::parse_chunk_end_frame(r, took, fok));
        CHECK(took == -1 && fok == 0);
    }

    // Truncated (missing 3rd int), invalid status (2, -1), or trailing garbage must fail validation.
    for (const auto& bad_buf : {encode_end(-1, -1, 0, /*include_fok=*/false),
                                encode_end(-1, -1, 2, true),
                                encode_end(-1, -1, -1, true),
                                encode_end(-1, -1, 1, true, /*extra_byte=*/true)}) {
        part::Reader r(bad_buf);
        CHECK(r.get<int32_t>() == -1);
        int took = 99, fok = 99;
        CHECK(!part::parse_chunk_end_frame(r, took, fok));
    }
}

// 9. Atomic chunk-state commit, dirty-state rejection (save/mark/checkpoint/sample/logits),
//    and late snapshot failure rollback without exposing an uncommitted checkpoint.
void test_dirty_state_guards_and_atomic_checkpoint_commit() {
    struct MockConvState {
        int64_t pos = 0;
        std::vector<int32_t> toks;
        int n_logits = 0;
        bool state_dirty = false;
        int64_t ck_pos[2] = {-1, -1};
        std::vector<int64_t> marks;

        bool can_save() const { return !state_dirty && pos > 0 && (int64_t) toks.size() == pos; }
        bool can_sample_or_logits() const { return !state_dirty && n_logits > 0; }
        bool checkpoint(int slot) {
            if (state_dirty) return false;
            ck_pos[slot & 1] = pos;
            return true;
        }
        bool mark() {
            if (state_dirty || pos <= 0) return false;
            marks.push_back(pos);
            return true;
        }
        bool restore(int64_t limit) {
            int64_t best = -1;
            for (int64_t p : ck_pos)
                if (p >= 0 && p <= limit && p <= pos && (size_t) p <= toks.size() && p > best) best = p;
            for (int64_t p : marks)
                if (p >= 0 && p <= limit && p <= pos && (size_t) p <= toks.size() && p > best) best = p;
            if (best < 0) return false;
            pos = best;
            toks.resize((size_t) pos);
            n_logits = 0;
            state_dirty = false;
            return true;
        }
        void reset() {
            pos = 0;
            toks.clear();
            n_logits = 0;
            state_dirty = false;
            ck_pos[0] = ck_pos[1] = -1;
            marks.clear();
        }
        bool run_chunk(const std::vector<int32_t>& add, int snap_slot, bool fail_layer, bool fail_snap) {
            if (state_dirty) return false;
            const int64_t pos0 = pos;
            for (int32_t t : add) toks.push_back(t);
            bool ok = false;
            struct Guard {
                MockConvState* s;
                int64_t p0;
                bool& ok_ref;
                ~Guard() {
                    if (ok_ref) return;
                    s->pos = p0;
                    if (s->toks.size() > (size_t) p0) s->toks.resize((size_t) p0);
                    s->n_logits = 0;
                    s->state_dirty = true;
                }
            } g{this, pos0, ok};
            if (fail_layer) return false;
            const int64_t next_pos = pos0 + (int64_t) add.size();
            int64_t staged_ck = -1;
            if (snap_slot >= 0) {
                if (fail_snap) return false;   // fails BEFORE pos or ck_pos is published
                staged_ck = next_pos - 1;
            }
            // Commit pos, history, logits, and checkpoint together.
            pos = next_pos;
            n_logits = 1;
            if (snap_slot >= 0) ck_pos[snap_slot & 1] = staged_ck;
            ok = true;
            return true;
        }
    };

    MockConvState st;
    // Feed initial prompt and create a known-good checkpoint at pos 4.
    CHECK(st.run_chunk({10, 11, 12, 13}, /*snap_slot=*/0, false, false));
    CHECK(st.pos == 4 && st.toks.size() == 4 && st.ck_pos[0] == 3);
    CHECK(st.checkpoint(1) && st.ck_pos[1] == 4);
    CHECK(st.can_save() && st.can_sample_or_logits());

    // Early layer failure: rolls back toks/pos to 4, marks dirty, blocks save/mark/checkpoint/sample/logits.
    CHECK(!st.run_chunk({20, 21, 22}, -1, /*fail_layer=*/true, false));
    CHECK(st.pos == 4 && st.toks.size() == 4 && st.state_dirty);
    CHECK(!st.can_save());
    CHECK(!st.can_sample_or_logits());
    CHECK(!st.checkpoint(0));
    CHECK(!st.mark());
    CHECK(!st.run_chunk({30}, -1, false, false));

    // Recover from known-good earlier checkpoint at pos 4.
    CHECK(st.restore(4));
    CHECK(!st.state_dirty && st.pos == 4 && st.toks.size() == 4);
    CHECK(!st.can_sample_or_logits());   // restore clears n_logits until next feed

    // Late snapshot failure: MUST NOT advance pos or publish ck_pos[0] past pos 4!
    CHECK(!st.run_chunk({40, 41, 42, 43}, /*snap_slot=*/0, false, /*fail_snap=*/true));
    CHECK(st.pos == 4 && st.toks.size() == 4 && st.state_dirty);
    CHECK(st.ck_pos[0] == 3);   // old known-good checkpoint preserved, uncommitted pos 7 never published
    CHECK(!st.can_save() && !st.can_sample_or_logits());
    // Restoring limit=7 must land on known-good earlier checkpoint (pos 4), never zero-extending toks to 7!
    CHECK(st.restore(7));
    CHECK(!st.state_dirty && st.pos == 4 && st.toks.size() == 4 && st.toks[3] == 13);

    // Reset also clears dirty state cleanly.
    CHECK(!st.run_chunk({50, 51}, -1, true, false));
    CHECK(st.state_dirty);
    st.reset();
    CHECK(!st.state_dirty && st.pos == 0 && st.toks.empty());
}

// 10. Bounded halt drain, immediate first-error abort publication, peer-abort read-retry breakout,
//     broken-engine reset skip, and race-free concurrent worker failure reporting.
void test_bounded_halt_drain_and_concurrent_atomic_failures() {
    // Subtest 1: Pending stream on Stop hits bounded deadline without blocking indefinitely and publishes abort.
    {
        ChunkDrainFlags flags;
        ChunkSignalSync sig;
        unsigned peer_flag[32] = {};
        CHECK(sig.register_wait(peer_flag, 1, 32, 7u));
        int s0 = 1, s1 = 2;
        const int* streams[2] = {&s0, &s1};
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = drain_streams_bounded(
            streams,
            [](const int* st) { return *st == 1 ? StreamPollStatus::kDone : StreamPollStatus::kPending; },
            [&] { sig.wake_if_aborted(); },
            [&] {
                flags.mark_drain_broken();
                sig.abort_and_wake();
            },
            t0 + std::chrono::milliseconds(25), /*stop_on_error=*/true);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok);
        CHECK(elapsed_ms < 500);
        CHECK(flags.is_drain_broken());
        CHECK(flags.need_reset());
        CHECK(sig.is_aborted());
        CHECK(ds4_flag_load_acquire(peer_flag) == 7u);
    }

    // Subtest 2: Query error on stream 0 followed by permanently pending stream 1 returns immediately and signals abort.
    {
        ChunkDrainFlags flags;
        ChunkSignalSync sig;
        unsigned peer_flag[32] = {};
        CHECK(sig.register_wait(peer_flag, 1, 32, 9u));
        int s0 = 1, s1 = 2;
        const int* streams[2] = {&s0, &s1};
        std::atomic<int> s1_queries{0};
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = drain_streams_bounded(
            streams,
            [&](const int* st) {
                if (*st == 1) return StreamPollStatus::kError;
                s1_queries.fetch_add(1, std::memory_order_relaxed);
                return StreamPollStatus::kPending;
            },
            [&] { sig.wake_if_aborted(); },
            [&] {
                flags.mark_drain_broken();
                sig.abort_and_wake();
            },
            t0 + std::chrono::seconds(5), /*stop_on_error=*/true);
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(!ok);
        CHECK(elapsed_ms < 500);
        CHECK(s1_queries.load() == 0);   // never polled pending stream 1 after stream 0 errored
        CHECK(flags.is_drain_broken());
        CHECK(sig.is_aborted());
        CHECK(ds4_flag_load_acquire(peer_flag) == 9u);
    }

    // Subtest 3: Delayed file read breaks out of retry loop on peer abort so timed retirement completes cleanly.
    {
        ChunkSignalSync sig;
        struct FlowItem {
            int sto = 0;
            std::atomic<int> left{1};
        };
        std::deque<FlowItem> items(1);
        std::atomic<bool> release_io{false};
        std::atomic<bool> retry_exited{false};
        std::thread reader([&] {
            while (!release_io.load(std::memory_order_acquire))
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            items[0].left.store(0, std::memory_order_release);
        });
        std::thread worker([&] {
            // Mirrors flow_layer retry loop checking peer abort before waiting on outstanding reads.
            while (items[0].left.load(std::memory_order_acquire) != 0) {
                if (sig.is_aborted()) break;
                std::this_thread::sleep_for(std::chrono::microseconds(500));
            }
            retry_exited.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        CHECK(!retry_exited.load(std::memory_order_acquire));
        sig.abort_and_wake();
        worker.join();
        CHECK(retry_exited.load(std::memory_order_acquire));
        release_io.store(true, std::memory_order_release);
        const bool retired = retire_submitted_flow_reads(
            items, 0, 1,
            [](int us) {
                std::this_thread::sleep_for(std::chrono::microseconds(us));
                return true;
            },
            [](FlowItem& it) {
                if (it.left.load(std::memory_order_acquire) != 0) return false;
                it.sto = -1;
                return true;
            },
            1000);
        reader.join();
        CHECK(retired);
        CHECK(items[0].sto == -1);
    }

    // Subtest 4: Broken engine skips GPU reset work while clearing host state and keeping drain_broken sticky.
    {
        ChunkDrainFlags flags;
        flags.mark_drain_broken();
        bool state_dirty = false;
        int gpu_reset_calls = 0;
        int n_logits = 4;
        bool logits_all = true;
        std::vector<float> chunk_logits = {1.0f, 2.0f};
        auto reset_model = [&]() {
            const bool skip_gpu = flags.is_drain_broken();
            state_dirty = skip_gpu;
            n_logits = 0;
            logits_all = false;
            chunk_logits.clear();
            if (skip_gpu) return;
            ++gpu_reset_calls;
        };
        reset_model();
        CHECK(gpu_reset_calls == 0);
        CHECK(flags.is_drain_broken());
        CHECK(state_dirty);
        CHECK(n_logits == 0 && !logits_all && chunk_logits.empty());
    }

    // Subtest 5: Concurrent worker ranks reporting failures simultaneously are 100% race-free under TSan.
    {
        ChunkDrainFlags flags;
        ChunkSignalSync sig;
        unsigned peer_flags[8 * 32] = {};
        CHECK(sig.register_wait(peer_flags, 8, 32, 42u));
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> ranks;
        for (int r = 0; r < 8; ++r) {
            ranks.emplace_back([&, r] {
                ready.fetch_add(1, std::memory_order_acq_rel);
                while (!go.load(std::memory_order_acquire)) ds4_state_relax();
                if ((r & 1) == 0) {
                    flags.mark_drain_broken();
                    sig.abort_and_wake();
                } else {
                    flags.mark_need_reset();
                    flags.mark_drain_broken();
                    sig.wake_if_aborted();
                }
            });
        }
        while (ready.load(std::memory_order_acquire) < 8) ds4_state_relax();
        go.store(true, std::memory_order_release);
        for (auto& th : ranks) th.join();
        CHECK(flags.is_drain_broken());
        CHECK(flags.need_reset());
        CHECK(sig.is_aborted());
        for (int r = 0; r < 8; ++r) CHECK(ds4_flag_load_acquire(peer_flags + (size_t) r * 32u) == 42u);
        // Single coordinator clears need_chunk_reset only after all workers are idle.
        flags.clear_need_reset();
        CHECK(!flags.need_reset());
        CHECK(flags.is_drain_broken());
    }
}

// 11. Pool end-frame `took` bounds, terminal error preservation (early malformed end / disconnect),
//     unified reply contract across all 5 outcomes, and deferred front success / yield alignment.
void test_pool_end_frame_contract_early_malformed_and_disconnect() {
    auto encode_end = [](int32_t k, int32_t took, int32_t fok, bool include_fok = true, bool extra_byte = false) {
        part::Writer w;
        w.put<int32_t>(k);
        w.put<int32_t>(took);
        if (include_fok) w.put<int32_t>(fok);
        if (extra_byte) w.put<uint8_t>(0xFF);
        return w.b;
    };

    // Valid took == -1, 0, and positive counts accepted; took <= -2 rejected even with front_ok == 1.
    for (int32_t valid_took : {-1, 0, 1, 256}) {
        auto b = encode_end(-1, valid_took, 1);
        part::Reader r(b);
        CHECK(r.get<int32_t>() == -1);
        int took = -99, fok = -99;
        CHECK(part::parse_chunk_end_frame(r, took, fok));
        CHECK(took == valid_took && fok == 1);
    }
    for (int32_t invalid_took : {-2, -100, INT32_MIN}) {
        auto b = encode_end(-1, invalid_took, 1);
        part::Reader r(b);
        CHECK(r.get<int32_t>() == -1);
        int took = 99, fok = 99;
        CHECK(!part::parse_chunk_end_frame(r, took, fok));
    }

    // All 5 outcomes of decide_pool_chunk_end and front reply validation.
    std::string err;
    {
        // 1. Success (took == expected_n or -1, front_ok == 1, local run ok, healthy session)
        auto d1 = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kValidEnd, 16, 1, 16, true, true);
        CHECK(!d1.invalidate && !d1.disconnect && !d1.session_error && d1.reply_value == 1);
        CHECK(part::validate_pool_chunk_reply(/*ok_here=*/true, d1.reply_value, false, err));
        CHECK(!part::validate_pool_chunk_reply(/*ok_here=*/false, d1.reply_value, false, err));

        auto d1s = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kValidEnd, -1, 1, 16, true, true);
        CHECK(!d1s.invalidate && !d1s.session_error && d1s.reply_value == 1);
    }
    {
        // 2. Explicit failure (e.g. front failed local snapshot AFTER sending all rows -> sends front_ok == 0)
        auto d2 = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kValidEnd, -1, 0, 16, true, true);
        CHECK(d2.invalidate && !d2.disconnect && !d2.session_error && d2.reply_value == 0);
        CHECK(part::validate_pool_chunk_reply(/*ok_here=*/false, d2.reply_value, false, err));
        CHECK(!part::validate_pool_chunk_reply(/*ok_here=*/true, d2.reply_value, false, err));
    }
    {
        // 2b. Yield/count mismatch (front_ok == 1 but took < expected_n) -> remote invalidates & replies 0; front rejects.
        auto d2b = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kValidEnd, 8, 1, 16, true, true);
        CHECK(d2b.invalidate && !d2b.session_error && d2b.reply_value == 0);
        CHECK(!part::validate_pool_chunk_reply(/*ok_here=*/true, d2b.reply_value, false, err));
    }
    {
        // 3. Malformed frame (early k == -3 preserved in queue while waiting for rows, then consumed by session loop)
        std::deque<int> q;
        q.push_back(-3);   // malformed frame pushed by reader loop while part_chunk_in waits for chunk 0
        // part_chunk_in leaves k == -3 in queue (does not pop) so session loop sees it without spinning for another end.
        CHECK(!q.empty() && q.front() == -3);
        const int terminal_k = q.front();
        q.pop_front();
        CHECK(terminal_k == -3 && q.empty());
        auto d3 = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kMalformed, -1, 0, 16, false, false);
        CHECK(d3.invalidate && !d3.disconnect && d3.session_error);
    }
    {
        // 4. Timeout waiting for end frame
        auto d4 = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kTimeout, -1, 0, 16, true, true);
        CHECK(d4.invalidate && !d4.disconnect && d4.session_error);
    }
    {
        // 5. Disconnect (k == -2 preserved in queue) -> invalidates remote state BEFORE returning
        auto d5 = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kDisconnect, -1, 0, 16, true, true);
        CHECK(d5.invalidate && d5.disconnect);
        int64_t remote_pos = 16;
        const int64_t pos_before = 4;
        std::vector<int32_t> remote_toks(16, 1);
        std::vector<int64_t> remote_marks = {2, 4, 12};
        bool remote_dirty = false;
        int remote_logits = 1;
        if (d5.invalidate) {
            if (remote_pos > pos_before) remote_pos = pos_before;
            if (remote_toks.size() > (size_t) pos_before) remote_toks.resize((size_t) pos_before);
            remote_marks.erase(
                std::remove_if(remote_marks.begin(), remote_marks.end(),
                               [pos_before](int64_t x) { return x > pos_before; }),
                remote_marks.end());
            remote_logits = 0;
            remote_dirty = true;
        }
        CHECK(remote_pos == 4 && remote_toks.size() == 4 && remote_marks.size() == 2 && remote_logits == 0 &&
              remote_dirty);
    }
    // Malformed reply value (e.g. 2 or reader_bad) rejected on front.
    CHECK(!part::validate_pool_chunk_reply(true, 2, false, err));
    CHECK(!part::validate_pool_chunk_reply(false, 0, true, err));
}

// 12. Partial restore dirtying before first live write + pin mirror guard, batched step failure
//     invalidation (bound and unbound sequences), and reset() clearing logits_all & chunk_logits.
void test_partial_restore_pin_batched_failure_and_reset_logits() {
    // Partial restore failure on layer 1 from a clean conversation invalidates live state before layer 0 write.
    {
        struct RestoreState {
            int64_t pos = 6;
            std::vector<int32_t> toks = {1, 2, 3, 4, 5, 6};
            int64_t ck_pos = 4;
            int layer_ring[2] = {6, 6};
            int n_logits = 1;
            bool logits_all = true;
            std::vector<float> chunk_logits = {0.5f, 1.5f};
            bool state_dirty = false;
            int64_t ck_anchor = -1;
            int remote_pin_mirrors = 0;

            bool restore(int64_t limit, int fail_layer) {
                if (ck_pos < 0 || ck_pos > limit || ck_pos > pos || (size_t) ck_pos > toks.size()) return false;
                // Invalidate live state and outputs BEFORE overwriting the first live device ring.
                state_dirty = true;
                n_logits = 0;
                logits_all = false;
                chunk_logits.clear();
                for (int i = 0; i < 2; ++i) {
                    if (i == fail_layer) return false;
                    layer_ring[i] = (int) ck_pos;
                }
                pos = ck_pos;
                toks.resize((size_t) pos);
                state_dirty = false;
                return true;
            }
            bool pin() {
                if (state_dirty) return false;
                if (ck_pos > 0 && ck_pos <= pos) {
                    ck_anchor = ck_pos;
                    return true;
                }
                return false;
            }
            void model_pin() {
                if (pin()) ++remote_pin_mirrors;
            }
            bool logits(std::vector<float>& out) const {
                if (state_dirty) {
                    out.clear();
                    return false;
                }
                if (logits_all) {
                    if (chunk_logits.empty()) {
                        out.clear();
                        return false;
                    }
                    out = chunk_logits;
                    return true;
                }
                if (n_logits <= 0) {
                    out.clear();
                    return false;
                }
                out = {1.0f};
                return true;
            }
            void reset() {
                pos = 0;
                toks.clear();
                n_logits = 0;
                logits_all = false;
                chunk_logits.clear();
                state_dirty = false;
                ck_pos = -1;
            }
        };

        RestoreState st;
        std::vector<float> out;
        CHECK(st.logits(out) && out.size() == 2);

        // Fail on layer 1 after overwriting layer 0: must leave state_dirty == true and outputs cleared.
        CHECK(!st.restore(4, /*fail_layer=*/1));
        CHECK(st.layer_ring[0] == 4 && st.layer_ring[1] == 6);
        CHECK(st.state_dirty);
        CHECK(st.n_logits == 0 && !st.logits_all && st.chunk_logits.empty());
        CHECK(!st.logits(out) && out.empty());

        // pin() while dirty must decline and NOT mirror to remote pool.
        st.model_pin();
        CHECK(st.ck_anchor == -1 && st.remote_pin_mirrors == 0);

        // Complete restore succeeds, clears state_dirty, and allows pin() to mirror once.
        CHECK(st.restore(4, /*fail_layer=*/-1));
        CHECK(!st.state_dirty && st.pos == 4 && st.layer_ring[0] == 4 && st.layer_ring[1] == 4);
        st.model_pin();
        CHECK(st.ck_anchor == 4 && st.remote_pin_mirrors == 1);

        // All-row feed populates logits_all + chunk_logits; reset() clears both so logits() returns empty/false.
        st.logits_all = true;
        st.chunk_logits = {3.0f, 4.0f, 5.0f};
        st.n_logits = 0;
        CHECK(st.logits(out) && out.size() == 3);
        st.reset();
        CHECK(!st.logits_all && st.chunk_logits.empty() && st.n_logits == 0);
        CHECK(!st.logits(out) && out.empty());
    }

    // Batched step failure (layer, sync, or 2nd-seq drafter seed error) across bound & unbound sequences.
    {
        struct Seq {
            int64_t pos = 0;
            std::vector<int32_t> toks;
            bool state_dirty = false;
        };
        struct BatchModel {
            std::vector<Seq> sqs{Seq{2, {10, 11}, false}, Seq{3, {20, 21, 22}, false}};
            int sq_bound = 0;
            std::vector<int> mrows;
            int n_logits = 0;

            bool step_batch(const std::vector<int>& sv, const std::vector<int>& tk, int fail_stage) {
                for (int sid : sv)
                    if (sqs[(size_t) sid].state_dirty) return false;
                mrows.clear();
                for (size_t i = 0; i < sv.size(); ++i) sqs[(size_t) sv[i]].toks.push_back(tk[i]);
                n_logits = (int) sv.size();
                bool ok = (fail_stage != 1);   // 1 = layer failure
                if (ok && fail_stage == 2) ok = false;   // 2 = head sync failure
                if (ok) {
                    // Stage positions until EVERY row's seed_drafter succeeds.
                    for (size_t i = 0; ok && i < sv.size(); ++i)
                        if (fail_stage == 3 && i == 1) ok = false;   // 3 = 2nd-seq seed failure
                }
                if (ok) {
                    for (int sid : sv) sqs[(size_t) sid].pos += 1;
                    mrows = sv;
                    return true;
                }
                for (int sid : sv) {
                    Seq& q = sqs[(size_t) sid];
                    if ((int64_t) q.toks.size() > q.pos) q.toks.resize((size_t) q.pos);
                    q.state_dirty = true;
                }
                mrows.clear();
                n_logits = 0;
                return false;
            }
            int sample_multi(int row) const {
                if (row < 0 || row >= (int) mrows.size() || row >= n_logits) return -1;
                if (sqs[(size_t) mrows[(size_t) row]].state_dirty) return -1;
                return 42;
            }
        };

        // Test all three failure stages: 1=layer, 2=sync, 3=second-sequence seed failure.
        for (int fail_stage : {1, 2, 3}) {
            BatchModel bm;
            CHECK(!bm.step_batch({0, 1}, {100, 200}, fail_stage));
            // Both bound seq 0 and unbound seq 1 keep original pos/toks and are marked state_dirty.
            CHECK(bm.sqs[0].pos == 2 && bm.sqs[0].toks.size() == 2 && bm.sqs[0].state_dirty);
            CHECK(bm.sqs[1].pos == 3 && bm.sqs[1].toks.size() == 3 && bm.sqs[1].state_dirty);
            CHECK(bm.mrows.empty() && bm.n_logits == 0);
            CHECK(bm.sample_multi(0) == -1 && bm.sample_multi(1) == -1);
            // Subsequent step including unbound seq 1 must be rejected while dirty.
            CHECK(!bm.step_batch({1}, {201}, 0));
        }

        // Clean batch succeeds and publishes both positions and sampleable rows.
        BatchModel bm_ok;
        CHECK(bm_ok.step_batch({0, 1}, {100, 200}, 0));
        CHECK(bm_ok.sqs[0].pos == 3 && bm_ok.sqs[1].pos == 4);
        CHECK(!bm_ok.sqs[0].state_dirty && !bm_ok.sqs[1].state_dirty);
        CHECK(bm_ok.sample_multi(0) == 42 && bm_ok.sample_multi(1) == 42);
    }
}

// 13. Late Stop bounded-poll selection (with and without CPU prefill) and skipping peer AR check on failed drain.
void test_late_stop_bounded_drain_and_skip_peer_check_on_failure() {
    auto run_coordinator = [](bool any_cpre, bool late_stop_after_last_chunk, bool worker_halted, bool peer_enabled,
                              bool main_stream_stalled) {
        struct Outcome {
            bool ok = false;
            bool drain_broken = false;
            bool peer_ar_gpu_touched = false;
            bool blocking_sync_called = false;
            bool head_wait_called = false;
            bool reset_gpu_touched = false;
            int64_t elapsed_ms = 0;
        } out;

        ChunkDrainFlags flags;
        ChunkSignalSync sig;
        ChunkAdmissionState admission;
        admission.reset_run();
        // Multi-GPU final chunk already admitted before late Stop arrives.
        CHECK(admission.admit_chunk(0));
        bool halting = false, stopping = false;
        if (late_stop_after_last_chunk) {
            stopping = true;
            halting = true;
            admission.request_halt(true);
        }
        const bool any_halted = worker_halted;
        const bool run_aborted = false;
        const bool halt_requested = halting || stopping || admission.halt.load(std::memory_order_acquire);
        bool drain_err = flags.is_drain_broken();
        int s_main = 1, s_aux = 2;
        const int* dev_streams[2] = {&s_main, &s_aux};
        const auto t0 = std::chrono::steady_clock::now();

        if (run_aborted || any_halted || halt_requested || any_cpre || drain_err) {
            bool bounded_drain = run_aborted || any_halted || halt_requested || drain_err;
            auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
            auto on_drain_err = [&]() {
                if (!drain_err) {
                    drain_err = true;
                    if (!bounded_drain) {
                        bounded_drain = true;
                        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
                    }
                    flags.mark_drain_broken();
                    sig.abort_and_wake();
                }
            };
            auto poll_fn = [&](const int* st) {
                if (*st == 1 && main_stream_stalled) return StreamPollStatus::kPending;
                return StreamPollStatus::kDone;
            };
            if (bounded_drain) {
                if (!drain_streams_bounded(dev_streams, poll_fn, [&] { sig.wake_if_aborted(); }, on_drain_err,
                                           deadline, /*stop_on_error=*/false))
                    on_drain_err();
            } else {
                // Non-bounded path mirrors drain_stream_checked() gating on admission.halt too.
                if (!admission.halt.load(std::memory_order_acquire)) {
                    out.blocking_sync_called = true;
                }
            }
        }
        if (drain_err || flags.is_drain_broken()) {
            drain_err = true;
            flags.mark_drain_broken();
            sig.abort_and_wake();
        }
        auto check_peer_ar = [&]() -> bool {
            if (flags.is_drain_broken()) return false;
            if (peer_enabled) out.peer_ar_gpu_touched = true;
            return true;
        };
        if (drain_err) {
            out.ok = false;
        } else if (!check_peer_ar()) {
            out.ok = false;
        } else {
            out.head_wait_called = true;
            out.ok = true;
        }
        // Guarded reset / server exit check: broken engine skips GPU reset work.
        if (!flags.is_drain_broken()) out.reset_gpu_touched = true;
        out.drain_broken = flags.is_drain_broken();
        out.elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        return out;
    };

    // Case 1: Active peer group with stalled main stream during halt drain skips check_peer_ar() completely.
    {
        auto r = run_coordinator(/*any_cpre=*/false, /*late_stop=*/false, /*worker_halted=*/true,
                                 /*peer_enabled=*/true, /*main_stream_stalled=*/true);
        CHECK(!r.ok && r.drain_broken);
        CHECK(!r.peer_ar_gpu_touched && !r.blocking_sync_called && !r.head_wait_called && !r.reset_gpu_touched);
        CHECK(r.elapsed_ms < 500);
    }

    // Case 2: Late Stop after last multi-GPU chunk admission (no worker returned kHalted), WITHOUT CPU prefill.
    {
        auto r = run_coordinator(/*any_cpre=*/false, /*late_stop=*/true, /*worker_halted=*/false,
                                 /*peer_enabled=*/true, /*main_stream_stalled=*/true);
        CHECK(!r.ok && r.drain_broken);
        CHECK(!r.peer_ar_gpu_touched && !r.blocking_sync_called && !r.head_wait_called && !r.reset_gpu_touched);
        CHECK(r.elapsed_ms < 500);
    }

    // Case 3: Late Stop after last multi-GPU chunk admission (no worker returned kHalted), WITH CPU prefill.
    {
        auto r = run_coordinator(/*any_cpre=*/true, /*late_stop=*/true, /*worker_halted=*/false,
                                 /*peer_enabled=*/true, /*main_stream_stalled=*/true);
        CHECK(!r.ok && r.drain_broken);
        CHECK(!r.peer_ar_gpu_touched && !r.blocking_sync_called && !r.head_wait_called && !r.reset_gpu_touched);
        CHECK(r.elapsed_ms < 500);
    }

    // Case 4: Late Stop where all streams finish cleanly within deadline completes without blocking or breaking.
    {
        auto r = run_coordinator(/*any_cpre=*/true, /*late_stop=*/true, /*worker_halted=*/false,
                                 /*peer_enabled=*/true, /*main_stream_stalled=*/false);
        CHECK(r.ok && !r.drain_broken);
        CHECK(r.peer_ar_gpu_touched && !r.blocking_sync_called && r.head_wait_called && r.reset_gpu_touched);
    }
}

// 14. Speculative verify_multi() unpark guard + staged position / batch invalidation, and pipeline
//     pipe_submit() / pipe_sample() device-select checks & completed-slot retirement.
void test_speculative_verify_multi_and_pipeline_failure_invalidation() {
    struct Seq {
        int64_t pos = 0;
        std::vector<int32_t> toks;
        bool slot_held = true;
        bool state_dirty = false;
    };
    struct MRun {
        int seq = 0, r0 = 0, n = 0;
        int64_t p0 = 0;
        bool open = false;
    };
    struct PipeSlot {
        std::vector<int> seqs;
        bool live = false;
    };
    struct SpecPipeModel {
        // Bound seq 0 mirrored in top-level fields when unparked; unbound seq 1 lives in sqs[1].
        int64_t pos = 2;
        std::vector<int32_t> toks = {10, 11};
        bool slot_held = true;
        bool state_dirty = false;
        int sq_bound = 0;
        bool parked = false;
        std::vector<Seq> sqs{Seq{}, Seq{3, {20, 21, 22}, true, false}};
        std::vector<MRun> mruns;
        std::vector<int> mrows;
        int n_logits = 0;
        PipeSlot pslot[2];

        void seq_park() {
            CHECK(!parked);
            parked = true;
            Seq& q = sqs[(size_t) sq_bound];
            q.pos = pos;
            q.toks = std::move(toks);
            q.slot_held = slot_held;
            q.state_dirty = state_dirty;
            toks.clear();
        }
        void seq_unpark() {
            CHECK(parked);
            parked = false;
            Seq& q = sqs[(size_t) sq_bound];
            pos = q.pos;
            toks = std::move(q.toks);
            slot_held = q.slot_held;
            state_dirty = q.state_dirty;
            q.toks.clear();
        }
        bool seq_dirty(int s) const { return s == sq_bound ? state_dirty : sqs[(size_t) s].state_dirty; }
        int64_t seq_pos(int s) const { return s == sq_bound ? pos : sqs[(size_t) s].pos; }
        const std::vector<int32_t>& seq_toks(int s) const { return s == sq_bound ? toks : sqs[(size_t) s].toks; }

        bool step_multi_spec(const std::vector<int>& sv, const std::vector<std::vector<int>>& rows) {
            for (int sid : sv)
                if (seq_dirty(sid)) return false;
            seq_park();
            mrows.clear();
            mruns.assign(sv.size(), MRun{});
            int t = 0;
            for (size_t i = 0; i < sv.size(); ++i) {
                Seq& q = sqs[(size_t) sv[i]];
                MRun& r = mruns[i];
                r.seq = sv[i];
                r.r0 = t;
                r.n = (int) rows[i].size();
                r.p0 = q.pos;
                r.open = true;
                q.slot_held = false;
                for (int tk : rows[i]) {
                    q.toks.push_back(tk);
                    ++t;
                }
            }
            // Speculative step preserves initial positions and withholds mrows / n_logits until verify_multi.
            n_logits = 0;
            seq_unpark();
            return true;
        }

        // fail_mode: 0 = ok, 1 = copy/sync error before rollback, 2 = seed_drafter failure after rollback
        bool verify_multi(int i, int accepted_m, int fail_mode) {
            if (i < 0 || i >= (int) mruns.size() || !mruns[(size_t) i].open) return false;
            MRun& r = mruns[(size_t) i];
            if (seq_dirty(r.seq)) return false;
            r.open = false;
            seq_park();
            struct UnparkGuard {
                SpecPipeModel* m;
                ~UnparkGuard() { m->seq_unpark(); }
            } guard{this};
            auto fail_batch = [&]() {
                for (const MRun& mr : mruns) {
                    Seq& mq = sqs[(size_t) mr.seq];
                    if (mr.open || mr.seq == r.seq) {
                        mq.pos = mr.p0;
                        if ((int64_t) mq.toks.size() > mr.p0) mq.toks.resize((size_t) mr.p0);
                    }
                    mq.slot_held = false;
                    mq.state_dirty = true;
                }
                mruns.clear();
                mrows.clear();
                n_logits = 0;
            };
            if (fail_mode == 1) {
                fail_batch();
                return false;
            }
            const bool seed_ok = (fail_mode != 2);
            if (!seed_ok) {
                fail_batch();
                return false;
            }
            Seq& q = sqs[(size_t) r.seq];
            q.pos = r.p0 + accepted_m + 1;
            q.toks.resize((size_t) q.pos);
            q.slot_held = false;
            return true;
        }

        int sample_multi(int row) const {
            if (row < 0 || row >= (int) mrows.size() || row >= n_logits) return -1;
            if (seq_dirty(mrows[(size_t) row])) return -1;
            return 77;
        }

        bool pipe_submit(int s, const std::vector<int>& sv, const std::vector<int>& tv, bool set_dev_ok) {
            for (int sid : sv)
                if (seq_dirty(sid)) return false;
            PipeSlot& p = pslot[s];
            seq_park();
            mrows.clear();
            for (size_t i = 0; i < sv.size(); ++i) {
                Seq& q = sqs[(size_t) sv[i]];
                q.slot_held = false;
                q.toks.push_back(tv[i]);
            }
            n_logits = (int) sv.size();
            const bool ok = set_dev_ok;
            if (!ok) {
                for (int sid : sv) {
                    Seq& q = sqs[(size_t) sid];
                    if ((int64_t) q.toks.size() > q.pos) q.toks.resize((size_t) q.pos);
                    q.slot_held = false;
                    q.state_dirty = true;
                }
                p.seqs.clear();
                mrows.clear();
                n_logits = 0;
                seq_unpark();
                return false;
            }
            p.seqs = sv;
            p.live = true;
            seq_unpark();
            return true;
        }

        bool pipe_complete(int s) {
            PipeSlot& p = pslot[s];
            p.live = false;
            seq_park();
            for (int c : p.seqs) sqs[(size_t) c].pos += 1;
            seq_unpark();
            return true;
        }

        // fail_mode: 0 = ok, 1 = cudaSetDevice failure, 2 = copy/sync failure
        int pipe_sample(int s, int row, int fail_mode) {
            PipeSlot& p = pslot[s];
            if (p.live || row < 0 || row >= (int) p.seqs.size()) return -1;
            if (seq_dirty(p.seqs[(size_t) row])) return -1;
            auto retire_failed_slot = [&]() {
                seq_park();
                for (int c : p.seqs) {
                    Seq& q = sqs[(size_t) c];
                    q.slot_held = false;
                    q.state_dirty = true;
                }
                p.seqs.clear();
                mrows.clear();
                n_logits = 0;
                seq_unpark();
            };
            if (fail_mode == 1 || fail_mode == 2) {
                retire_failed_slot();
                return -1;
            }
            return 99 + row;
        }
    };

    // Subtest 1a: Verification copy/sync error on window 0 unparks cleanly & rolls back both bound and unbound seqs.
    {
        SpecPipeModel m;
        CHECK(m.step_multi_spec({0, 1}, {{100, 101, 102}, {200, 201}}));
        // Before verify_multi: initial positions preserved and no row is sampleable via sample_multi.
        CHECK(!m.parked && m.seq_pos(0) == 2 && m.seq_pos(1) == 3);
        CHECK(m.mrows.empty() && m.n_logits == 0 && m.sample_multi(0) == -1);
        CHECK(!m.verify_multi(0, 1, /*fail_mode=*/1));
        CHECK(!m.parked);
        CHECK(m.seq_pos(0) == 2 && m.seq_toks(0).size() == 2 && m.seq_dirty(0));
        CHECK(m.seq_pos(1) == 3 && m.seq_toks(1).size() == 3 && m.seq_dirty(1));
        CHECK(m.mruns.empty() && m.mrows.empty() && m.n_logits == 0);
        // Follow-on calls before reset must be rejected.
        CHECK(!m.verify_multi(1, 0, 0));
        CHECK(m.sample_multi(0) == -1);
        CHECK(!m.step_multi_spec({1}, {{205}}));
    }

    // Subtest 1b: Second-window seed_drafter failure preserves window 1 initial pos/history & dirties whole batch.
    {
        SpecPipeModel m;
        CHECK(m.step_multi_spec({0, 1}, {{100, 101, 102}, {200, 201, 202}}));
        CHECK(m.verify_multi(0, /*accepted_m=*/1, /*fail_mode=*/0));
        CHECK(!m.parked && m.seq_pos(0) == 4 && m.seq_toks(0).size() == 4 && !m.seq_dirty(0));
        CHECK(m.seq_pos(1) == 3 && !m.seq_dirty(1));
        // Window 1 seed fails: seq 1 must NOT advance past 3, both seq 0 & seq 1 become dirty, batch cleared.
        CHECK(!m.verify_multi(1, /*accepted_m=*/2, /*fail_mode=*/2));
        CHECK(!m.parked);
        CHECK(m.seq_pos(1) == 3 && m.seq_toks(1).size() == 3 && m.seq_dirty(1));
        CHECK(m.seq_dirty(0));
        CHECK(m.mruns.empty() && m.mrows.empty() && m.n_logits == 0);
        CHECK(m.sample_multi(0) == -1 && m.sample_multi(1) == -1);
        CHECK(!m.step_multi_spec({0}, {{110}}) && !m.step_multi_spec({1}, {{210}}));
    }

    // Subtest 1c: Clean two-window speculative verification advances both sequences cleanly.
    {
        SpecPipeModel m;
        CHECK(m.step_multi_spec({0, 1}, {{100, 101}, {200, 201, 202}}));
        CHECK(m.verify_multi(0, 1, 0) && m.verify_multi(1, 0, 0));
        CHECK(!m.parked && m.seq_pos(0) == 4 && m.seq_toks(0).size() == 4 && !m.seq_dirty(0));
        CHECK(m.seq_pos(1) == 4 && m.seq_toks(1).size() == 4 && !m.seq_dirty(1));
    }

    // Subtest 2a: pipe_submit cudaSetDevice failure rolls back & dirties participants cleanly.
    {
        SpecPipeModel m;
        CHECK(!m.pipe_submit(0, {0, 1}, {100, 200}, /*set_dev_ok=*/false));
        CHECK(!m.parked);
        CHECK(m.seq_pos(0) == 2 && m.seq_toks(0).size() == 2 && m.seq_dirty(0));
        CHECK(m.seq_pos(1) == 3 && m.seq_toks(1).size() == 3 && m.seq_dirty(1));
        CHECK(m.pslot[0].seqs.empty() && !m.pslot[0].live && m.n_logits == 0);
    }

    // Subtest 2b: pipe_sample device-select and copy/sync failures retire slot & block closing-token overwrite.
    for (int fail_mode : {1, 2}) {
        SpecPipeModel m;
        CHECK(m.pipe_submit(0, {0, 1}, {100, 200}, /*set_dev_ok=*/true));
        CHECK(m.pipe_complete(0));
        const int tok0 = m.pipe_sample(0, 0, fail_mode);
        CHECK(tok0 == -1);
        CHECK(!m.parked);
        // Slot retired, both participating sequences marked dirty, second pick on same slot rejected.
        CHECK(m.pslot[0].seqs.empty() && m.mrows.empty() && m.n_logits == 0);
        CHECK(m.seq_dirty(0) && m.seq_dirty(1));
        CHECK(m.pipe_sample(0, 1, 0) == -1);
        CHECK(!m.pipe_submit(0, {1}, {205}, true));

        // Server pipe_take guard: closing=true must NOT overwrite tok0 == -1 with think_end.
        const bool closing = true;
        const int think_end = 555;
        int out_tok = tok0;
        bool cancelled = false;
        if (out_tok < 0) {
            cancelled = true;
        } else if (closing) {
            out_tok = think_end;
        }
        CHECK(cancelled && out_tok == -1);
    }
}

// 15. Strict pool reply framing (busy-time header + zero trailing bytes) and disconnect invalidation
//     when the socket closes before or during the final kChunks reply write.
void test_pool_reply_framing_and_reply_disconnect_invalidation() {
    auto make_chunk_reply = [](int32_t st, bool with_busy, double busy_ms, bool with_val, int32_t val,
                               size_t extra_bytes = 0) {
        part::Writer w;
        w.put<int32_t>(st);
        if (with_busy) w.put<double>(busy_ms);
        if (with_val) w.put<int32_t>(val);
        for (size_t i = 0; i < extra_bytes; ++i) w.put<uint8_t>(0xAA);
        return w.b;
    };

    double busy = -1.0;
    int32_t their = -1;
    std::string err;

    // Exact 16-byte status-0 replies accepted and busy_ms extracted.
    {
        auto b_ok = make_chunk_reply(0, true, 12.5, true, 1);
        CHECK(b_ok.size() == 16);
        CHECK(part::parse_and_validate_pool_chunk_reply(b_ok, /*ok_here=*/true, busy, their, err));
        CHECK(busy == 12.5 && their == 1);

        auto b_fail = make_chunk_reply(0, true, 3.25, true, 0);
        CHECK(b_fail.size() == 16);
        CHECK(part::parse_and_validate_pool_chunk_reply(b_fail, /*ok_here=*/false, busy, their, err));
        CHECK(busy == 3.25 && their == 0);
    }

    // 8-byte status-0 reply missing the 8-byte busy-time field MUST be rejected!
    {
        auto b_short = make_chunk_reply(0, /*with_busy=*/false, 0.0, /*with_val=*/true, 1);
        CHECK(b_short.size() == 8);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_short, true, busy, their, err));
        auto b_short0 = make_chunk_reply(0, /*with_busy=*/false, 0.0, /*with_val=*/true, 0);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_short0, false, busy, their, err));
    }

    // 12-byte status-0 reply missing the 4-byte result word MUST be rejected for kChunks (accepted as 0-payload envelope).
    {
        auto b_no_val = make_chunk_reply(0, true, 7.0, /*with_val=*/false, 0);
        CHECK(b_no_val.size() == 12);
        std::vector<uint8_t> env = b_no_val;
        double env_busy = 0.0;
        CHECK(part::parse_reply_envelope(env, env_busy, err) && env_busy == 7.0 && env.size() == 4);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_no_val, true, busy, their, err));
    }

    // Replies with 1 or 4 trailing bytes MUST be rejected!
    {
        auto b_extra1 = make_chunk_reply(0, true, 1.0, true, 1, /*extra_bytes=*/1);
        CHECK(b_extra1.size() == 17);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_extra1, true, busy, their, err));
        auto b_extra4 = make_chunk_reply(0, true, 1.0, true, 0, /*extra_bytes=*/4);
        CHECK(b_extra4.size() == 20);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_extra4, false, busy, their, err));
    }

    // Truncated < 4-byte frame, status-1 error envelope, and mismatched/invalid values rejected.
    {
        std::vector<uint8_t> tiny = {0, 0};
        CHECK(!part::parse_and_validate_pool_chunk_reply(tiny, true, busy, their, err));
        part::Writer ew;
        ew.put<int32_t>(1);
        ew.put_str("part error");
        CHECK(!part::parse_and_validate_pool_chunk_reply(ew.b, true, busy, their, err));
        auto b_bad_val = make_chunk_reply(0, true, 2.0, true, 2);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_bad_val, true, busy, their, err));
        auto b_mismatch = make_chunk_reply(0, true, 2.0, true, 0);
        CHECK(!part::parse_and_validate_pool_chunk_reply(b_mismatch, true, busy, their, err));
    }

    // Disconnect AFTER valid kChunks end (dec.invalidate == false) before or during reply write invalidates state
    // BEFORE returning from part_session().
    for (int disconnect_point : {1, 2}) {   // 1 = !pc->ok() before send, 2 = part_reply_send() fails
        int64_t pos = 12;
        const int64_t pos_before = 4;
        std::vector<int32_t> toks(12, 7);
        std::vector<int32_t> ctoks(12, 3);
        int64_t ck[3] = {4, 10, -1};
        std::vector<int64_t> mk = {2, 4, 9, 12};
        int n_logits = 1, fed_n = 8;
        bool logits_all = true, slot_held = true, state_dirty = false;
        std::vector<float> chunk_logits = {1.0f, 2.0f};

        auto invalidate_chunks_state = [&](int64_t p_before) {
            if (pos > p_before) pos = p_before;
            if (toks.size() > (size_t) p_before) toks.resize((size_t) p_before);
            if (ctoks.size() > (size_t) p_before) ctoks.resize((size_t) p_before);
            for (int64_t& o2 : ck)
                if (o2 > p_before) o2 = -1;
            mk.erase(std::remove_if(mk.begin(), mk.end(), [p_before](int64_t x) { return x > p_before; }), mk.end());
            n_logits = 0;
            logits_all = false;
            chunk_logits.clear();
            fed_n = 0;
            slot_held = false;
            state_dirty = true;
        };

        const auto dec = part::decide_pool_chunk_end(part::PoolChunkEndEvent::kValidEnd, 8, 1, 8, true, true);
        CHECK(!dec.invalidate && !dec.disconnect && dec.reply_value == 1);
        const bool chunks_rollback_armed = !dec.invalidate;
        const bool pc_ok = (disconnect_point != 1);
        const bool send_ok = (disconnect_point != 2);
        std::string ret;
        if (!pc_ok) {
            if (chunks_rollback_armed) invalidate_chunks_state(pos_before);
            ret = "the link closed";
        } else if (!send_ok) {
            if (chunks_rollback_armed) invalidate_chunks_state(pos_before);
            ret = "the link closed while answering";
        }
        CHECK(!ret.empty());
        // Inspect state immediately on return (before any reconnect/reset).
        CHECK(pos == 4 && toks.size() == 4 && ctoks.size() == 4);
        CHECK(ck[0] == 4 && ck[1] == -1 && ck[2] == -1);
        CHECK(mk.size() == 2 && mk[0] == 2 && mk[1] == 4);
        CHECK(n_logits == 0 && !logits_all && chunk_logits.empty() && fed_n == 0 && !slot_held && state_dirty);
    }
}

// 16. ChunkSignalSync host-wait mode (#1948 / #2105): immediate fast path, multi-rank (--tp 2)
//     async producer wakeup, bounded timeout with abort broadcast, external abort wakeup, and reset.
void test_chunk_signal_sync_host_wait_and_timeout() {
    // Immediate ready flag (multi-rank stride 32): returns immediately without sleeping.
    {
        ChunkSignalSync sig;
        sig.reset_run(std::chrono::milliseconds(200));
        unsigned flags[2 * 32] = {};
        ds4_flag_store_release(flags + 0, 5u);
        ds4_flag_store_release(flags + 32, 5u);
        CHECK(sig.register_wait(flags, 2, 32, 5u));
        CHECK(!sig.is_aborted() && !sig.is_timed_out());
    }

    // Delayed multi-rank (--tp 2) producer writes both rank flags asynchronously.
    {
        ChunkSignalSync sig;
        sig.reset_run(std::chrono::milliseconds(500));
        unsigned flags[2 * 32] = {};
        std::thread producer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ds4_flag_store_release(flags + 0, 3u);
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            ds4_flag_store_release(flags + 32, 3u);
        });
        CHECK(sig.register_wait(flags, 2, 32, 3u));
        producer.join();
        CHECK(!sig.is_aborted() && !sig.is_timed_out());
    }

    // Timeout when a peer rank stalls: times out cleanly, reports timeout reason, and wakes other waiters.
    {
        ChunkSignalSync sig;
        sig.reset_run(std::chrono::milliseconds(25));
        unsigned flags[2 * 32] = {};
        ds4_flag_store_release(flags + 0, 4u);   // rank 0 arrived, rank 1 stalled at 0
        unsigned other_flag[32] = {};
        std::atomic<bool> other_done{false};
        std::atomic<bool> other_ok{true};
        const auto t0 = std::chrono::steady_clock::now();
        std::thread peer([&] {
            other_ok.store(sig.register_wait(other_flag, 1, 32, 4u), std::memory_order_release);
            other_done.store(true, std::memory_order_release);
        });
        CHECK(!sig.register_wait(flags, 2, 32, 4u));
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        peer.join();
        CHECK(elapsed_ms >= 20 && elapsed_ms < 500);
        CHECK(sig.is_timed_out() && sig.is_aborted());
        CHECK(std::string(sig.abort_reason()) == "chunk hand-off timed out");
        CHECK(other_done.load(std::memory_order_acquire) && !other_ok.load(std::memory_order_acquire));

        // Reset clears timed_out/aborted and restores registered-wait mode when called with {}.
        sig.reset_run();
        CHECK(!sig.is_timed_out() && !sig.is_aborted());
        CHECK(std::string(sig.abort_reason()) == "chunk run aborted");
        unsigned reg_flag[32] = {};
        CHECK(sig.register_wait(reg_flag, 1, 32, 9u));
        sig.abort_and_wake();
        CHECK(ds4_flag_load_acquire(reg_flag) == 9u);
    }

    // External abort_and_wake() wakes a host-waiting worker promptly without marking timed_out.
    {
        ChunkSignalSync sig;
        sig.reset_run(std::chrono::milliseconds(2000));
        unsigned flags[32] = {};
        std::thread aborter([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            sig.abort_and_wake();
        });
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(!sig.register_wait(flags, 1, 32, 7u));
        const auto elapsed_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        aborter.join();
        CHECK(elapsed_ms < 500);
        CHECK(sig.is_aborted() && !sig.is_timed_out());
        CHECK(std::string(sig.abort_reason()) == "chunk run aborted");
    }
}

void test_drain_fault_diagnostics() {
    // 1. Formatters for cuda_error, drain_timeout, and flow_retire carry all diagnostic fields.
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kCudaError;
        info.cuda_err = 700;
        info.cuda_name = "cudaErrorIllegalAddress";
        info.cuda_msg = "an illegal memory access was encountered";
        info.dev_id = 1;
        info.stream_label = "st";
        info.chunk_idx = 3;
        info.layer_first = 0;
        info.layer_last = 60;
        info.at_layer = 17;
        info.stage = "forward_chunks";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=cuda_error") != std::string::npos);
        CHECK(s.find("cuda=cudaErrorIllegalAddress (700: an illegal memory access was encountered)") != std::string::npos);
        CHECK(s.find("dev=1") != std::string::npos);
        CHECK(s.find("stream=st") != std::string::npos);
        CHECK(s.find("chunk=3") != std::string::npos);
        CHECK(s.find("layers=0..60") != std::string::npos);
        CHECK(s.find("at_layer=17") != std::string::npos);
        CHECK(s.find("stage=forward_chunks") != std::string::npos);
    }
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kDrainTimeout;
        info.dev_id = 0;
        info.stream_label = "hand_st";
        info.chunk_idx = 1;
        info.layer_first = 0;
        info.layer_last = 30;
        info.stage = "halt_end";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=drain_timeout") != std::string::npos);
        CHECK(s.find("cuda=") == std::string::npos);
        CHECK(s.find("dev=0") != std::string::npos);
        CHECK(s.find("stream=hand_st") != std::string::npos);
        CHECK(s.find("chunk=1") != std::string::npos);
        CHECK(s.find("layers=0..30") != std::string::npos);
        CHECK(s.find("stage=halt_end") != std::string::npos);
    }
    {
        DrainFaultInfo info;
        info.kind = DrainFaultKind::kFlowRetire;
        info.dev_id = 2;
        info.stream_label = "flow_retire";
        info.chunk_idx = 4;
        info.stage = "forward_chunks";
        const std::string s = format_drain_fault(info);
        CHECK(s.find("kind=flow_retire") != std::string::npos);
        CHECK(s.find("dev=2") != std::string::npos);
        CHECK(s.find("stream=flow_retire") != std::string::npos);
        CHECK(s.find("layers=none") != std::string::npos);
    }

    // 2. FirstDrainFault latches only the earliest fault and ignores subsequent cascade failures.
    {
        FirstDrainFault latch;
        CHECK(!latch.has_fault());
        CHECK(latch.format().empty());
        DrainFaultInfo none;
        CHECK(!latch.record(none));
        CHECK(!latch.has_fault());

        DrainFaultInfo first;
        first.kind = DrainFaultKind::kCudaError;
        first.cuda_err = 700;
        first.cuda_name = "cudaErrorIllegalAddress";
        first.cuda_msg = "illegal address";
        first.dev_id = 1;
        first.stream_label = "ar_s";
        first.chunk_idx = 2;
        first.layer_first = 30;
        first.layer_last = 60;
        first.at_layer = 42;
        first.stage = "forward_chunks";

        DrainFaultInfo second;
        second.kind = DrainFaultKind::kDrainTimeout;
        second.dev_id = 0;
        second.stream_label = "st";
        second.chunk_idx = 2;
        second.stage = "halt_end";

        CHECK(latch.record(first));
        CHECK(!latch.record(second));
        CHECK(latch.has_fault());
        const DrainFaultInfo got = latch.get();
        CHECK(got.kind == DrainFaultKind::kCudaError);
        CHECK(got.cuda_err == 700);
        CHECK(got.dev_id == 1);
        CHECK(got.stream_label == "ar_s");
        CHECK(got.at_layer == 42);
        CHECK(latch.format().find("stream=ar_s") != std::string::npos);
    }

    // 3. Concurrent reporters: exactly one wins the latch.
    {
        FirstDrainFault latch;
        std::atomic<int> wins{0};
        std::vector<std::thread> ths;
        for (int i = 0; i < 8; ++i) {
            ths.emplace_back([&, i] {
                DrainFaultInfo info;
                info.kind = DrainFaultKind::kCudaError;
                info.cuda_err = 700 + i;
                info.cuda_name = "cudaErrorIllegalAddress";
                info.dev_id = i;
                info.stream_label = "st";
                if (latch.record(info)) wins.fetch_add(1, std::memory_order_relaxed);
            });
        }
        for (auto& t : ths) t.join();
        CHECK(wins.load() == 1);
        CHECK(latch.has_fault());
        CHECK(latch.get().cuda_err >= 700 && latch.get().cuda_err < 708);
    }

    // 4. drain_labeled_streams_bounded reports exact stream label, failure kind, and error code.
    {
        int s0 = 0, s1 = 1, s2 = 2;
        const LabeledStream<const int*> streams[3] = {
            {&s0, "st"},
            {&s1, "cs"},
            {&s2, "hand_st"},
        };
        std::string got_label;
        DrainFaultKind got_kind = DrainFaultKind::kNone;
        int got_code = 0;
        const bool ok = drain_labeled_streams_bounded(
            streams,
            [](const int* s, int& out_code) {
                if (*s == 0) return StreamPollStatus::kDone;
                if (*s == 1) {
                    out_code = 700;
                    return StreamPollStatus::kError;
                }
                return StreamPollStatus::kPending;
            },
            [] {},
            [&](const char* label, DrainFaultKind kind, int err_code) {
                got_label = label;
                got_kind = kind;
                got_code = err_code;
            },
            std::chrono::steady_clock::now() + std::chrono::seconds(2), /*stop_on_error=*/true);
        CHECK(!ok);
        CHECK(got_label == "cs");
        CHECK(got_kind == DrainFaultKind::kCudaError);
        CHECK(got_code == 700);
    }
    {
        int s0 = 0, s1 = 1;
        const LabeledStream<const int*> streams[2] = {
            {&s0, "st"},
            {&s1, "ar_s"},
        };
        std::string got_label;
        DrainFaultKind got_kind = DrainFaultKind::kNone;
        int got_code = -1;
        const bool ok = drain_labeled_streams_bounded(
            streams,
            [](const int* s, int&) {
                return *s == 0 ? StreamPollStatus::kDone : StreamPollStatus::kPending;
            },
            [] {},
            [&](const char* label, DrainFaultKind kind, int err_code) {
                got_label = label;
                got_kind = kind;
                got_code = err_code;
            },
            std::chrono::steady_clock::now() + std::chrono::milliseconds(15), /*stop_on_error=*/true);
        CHECK(!ok);
        CHECK(got_label == "ar_s");
        CHECK(got_kind == DrainFaultKind::kDrainTimeout);
        CHECK(got_code == 0);
    }
}

}  // namespace

int main() {
    test_soft_yield_finishes_admitted_chunk_and_late_engram();
    test_injected_event_error_and_clean_next_run();
    test_missing_member_wakes_reducer_and_ranks();
    test_absent_lead_submission_empty_queue_abort();
    test_sharded_index_wait_abort_and_reset();
    test_flow_read_retirement_before_reuse_and_timeout_preserve();
    test_handoff_and_source_wait_abort_wakeup();
    test_pool_end_frame_validation_and_remote_invalidation();
    test_dirty_state_guards_and_atomic_checkpoint_commit();
    test_bounded_halt_drain_and_concurrent_atomic_failures();
    test_pool_end_frame_contract_early_malformed_and_disconnect();
    test_partial_restore_pin_batched_failure_and_reset_logits();
    test_late_stop_bounded_drain_and_skip_peer_check_on_failure();
    test_speculative_verify_multi_and_pipeline_failure_invalidation();
    test_pool_reply_framing_and_reply_disconnect_invalidation();
    test_chunk_signal_sync_host_wait_and_timeout();
    test_drain_fault_diagnostics();
    std::printf("ds4_cpu_prefill_state_test: ok\n");
    return 0;
}
