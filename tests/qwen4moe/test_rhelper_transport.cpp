// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Original cold-transport tests: synthetic CPU work, never a model or GPU.
#include "q4_rhelper.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__linux__)
namespace {
using namespace q4;
int assertions = 0;
void require(bool ok, const char * what) {
    ++assertions;
    if (!ok) throw std::runtime_error(what);
}
template<class F> void rejects(F run, const char * what) {
    bool threw = false;
    try { run(); } catch (const std::exception &) { threw = true; }
    require(threw, what);
}
std::string fresh() {
    static int counter = 0;
    return "maya-q4-test-" + std::to_string(::getpid()) + '-' + std::to_string(++counter);
}
void lead(Q4RhRegion & r, const std::string & name) {
    std::string error;
    const bool ok = r.open_lead(name, 2, 4, 8, 2, 16, 1, Q4_RH_MODE_COLD, error);
    require(ok, error.c_str());
}
void attach(Q4RhRegion & r, const std::string & name) {
    std::string error;
    const bool ok = r.open_helper(name, 2, 4, 8, 2, 1, error);
    require(ok, error.c_str());
}
template<class F> void await(F ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < deadline, "IPC deadline expired");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}
struct Child {
    pid_t pid;
    explicit Child(pid_t p) : pid(p) { require(p >= 0, "fork failed"); }
    ~Child() { if (pid > 0) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); } }
    void success() {
        int status = 0;
        require(::waitpid(pid, &status, 0) == pid, "waitpid failed");
        pid = -1;
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "helper subprocess failed");
    }
};

void configuration_and_layout() {
    Q4RhRegion r;
    std::string error;
    require(!r.open_lead(fresh(), 2, 4, 8, 2, 16, 0, 1, error), "hot configuration accepted");
    require(!r.open_lead(fresh(), 2, 4, 8, 2, 16, 2, 0, error), "invalid MTP flag accepted");
    require(!r.open_lead(fresh(), 0, 4, 8, 2, 16, 0, 0, error), "empty geometry accepted");
    require(!r.open_lead(fresh(), 2, 4, 8, 5, 16, 0, 0, error), "oversized top-k accepted");
    for (const char * name : {"", "/", "..", "../escape", "two/parts", "bad name", "//two"})
        require(!r.open_lead(name, 2, 4, 8, 2, 16, 0, 0, error), "invalid name accepted");
    require(!r.open_helper(fresh(), 2, 4, 8, 2, 0, error), "absent region accepted");
    require(error.find("timed out") != std::string::npos, "missing-region timeout diagnostic");
    require(r.hdr == nullptr && r.shm_fd == -1, "failed open retained resources");
    Q4RhConfig cfg{2, 4, 8, 2, 16, 1, 0};
    const Q4RhLayout layout(cfg);
    require(cfg.total_layers() == 3, "MTP row missing");
    const size_t experts = cfg.total_layers() * cfg.n_exp;
    std::vector<std::pair<size_t, size_t>> spans{
        {0, sizeof(Q4RhHdr)}, {layout.jobs, sizeof(Q4RhJob) * kQ4RhJobSlots},
        {layout.lead, experts}, {layout.helper, experts}, {layout.order, experts * sizeof(uint16_t)}};
    for (size_t s = 0; s < kQ4RhSlots; ++s) {
        spans.push_back({layout.lat[s], cfg.max_T * cfg.L * sizeof(float)});
        spans.push_back({layout.ids[s], cfg.max_T * cfg.k * sizeof(int32_t)});
        spans.push_back({layout.wts[s], cfg.max_T * cfg.k * sizeof(float)});
        spans.push_back({layout.out[s], cfg.max_T * cfg.L * sizeof(float)});
    }
    size_t end = 0;
    for (auto [start, length] : spans) {
        require(start % 64 == 0, "section is not cache-line aligned");
        require(start >= end && length <= layout.bytes - start, "section overlaps or exceeds mapping");
        end = start + length;
    }
    require(layout.bytes % 64 == 0, "total extent is not aligned");
    rejects([] { (void) Q4RhLayout::product(SIZE_MAX, 2); }, "multiplication overflow accepted");
    Q4RhLayout huge(cfg);
    huge.bytes = SIZE_MAX;
    rejects([&] { huge.reserve(1, 1); }, "alignment overflow accepted");
    huge.bytes = SIZE_MAX - 127;
    rejects([&] { huge.reserve(128, 1); }, "extent overflow accepted");
    cfg.max_T = cfg.L = 65536;
    rejects([&] { (void) Q4RhLayout(cfg); }, "signed kernel-index overflow accepted");
    lead(r, '/' + fresh());
    require(r.name.front() != '/', "normalized name incompatible with capacity hint path");
    const int fd = r.shm_fd;
    const std::string path = '/' + r.name;
    r.close(); r.close();
    require(::fcntl(fd, F_GETFD) == -1 && errno == EBADF, "close leaked region fd");
    require(::shm_open(path.c_str(), O_RDONLY, 0) == -1 && errno == ENOENT, "close leaked region name");
}

void wire_rejections() {
    Q4RhRegion r, peer;
    const std::string name = fresh();
    lead(r, name);
    std::string error;
    r.hdr->initialized.store(0);
    r.hdr->version = 3;
    require(!peer.open_helper(name, 2, 4, 8, 2, 0, error), "old schema accepted");
    require(error.find("schema mismatch") != std::string::npos, "old schema timed out instead of explicit rejection");
    r.hdr->version = kQ4RhVersion;
    r.hdr->initialized.store(1, std::memory_order_release);
    r.hdr->magic ^= 1;
    require(!peer.open_helper(name, 2, 4, 8, 2, 0, error), "foreign family accepted");
    r.hdr->magic = kQ4RhMagic;
    require(!peer.open_helper(name, 3, 4, 8, 2, 0, error), "different model accepted");
    const auto bytes = r.hdr->region_bytes;
    r.hdr->region_bytes += 64;
    require(!peer.open_helper(name, 2, 4, 8, 2, 0, error), "forged mapping size accepted");
    r.hdr->region_bytes = bytes;
    r.hdr->geometry.has_mtp = 2;
    require(!peer.open_helper(name, 2, 4, 8, 2, 0, error), "invalid wire geometry accepted");
    r.hdr->geometry.has_mtp = 1;
    require(!::ftruncate(r.shm_fd, static_cast<off_t>(bytes + 64)), "test resize failed");
    require(!peer.open_helper(name, 2, 4, 8, 2, 0, error), "wrong actual object size accepted");
    require(!::ftruncate(r.shm_fd, static_cast<off_t>(bytes)), "test restore failed");
    Q4RhRegion other_lead;
    require(!other_lead.open_lead(name, 2, 4, 8, 2, 16, 1, 0, error), "second live lead replaced region");
    attach(peer, name);
    require(peer.cfg.has_mtp == 1 && peer.cfg.max_T == 16, "wire geometry not recovered");
    Q4RhRegion duplicate;
    require(!duplicate.open_helper(name, 2, 4, 8, 2, 0, error), "second helper accepted");
    require(!r.hdr->dead.load(), "rejected duplicate killed valid helper");
    peer.close();
    require(r.hdr->dead.load() == 1, "helper exit did not signal failure");
    require(!duplicate.open_helper(name, 2, 4, 8, 2, 0, error), "helper reattached to an old generation");
}

void sequencing() {
    const Q4RhConfig c{2, 4, 8, 2, 16, 1, 0};
    std::string error;
    Q4RhJob j{2, 16, kQ4RhFlagPrefill, 0};
    require(q4_rh_validate_job(c, j, 1, 1, error), "valid MTP prefill rejected");
    for (uint64_t published : {0ull, 2ull, 65ull})
        require(!q4_rh_validate_job(c, j, 1, published, error), "skipped publication accepted");
    require(!q4_rh_validate_job(c, j, 0, 0, error), "zero generation accepted");
    require(!q4_rh_validate_job(c, j, UINT64_MAX, UINT64_MAX, error), "wrapping generation accepted");
    for (int32_t layer : {-1, 3}) {
        auto bad = j; bad.layer_idx = layer;
        require(!q4_rh_validate_job(c, bad, 1, 1, error), "invalid layer accepted");
    }
    for (int32_t tokens : {-1, 0, 17}) {
        auto bad = j; bad.T = tokens;
        require(!q4_rh_validate_job(c, bad, 1, 1, error), "invalid token extent accepted");
    }
    for (uint32_t slot : {1u, 2u, UINT32_MAX}) {
        auto bad = j; bad.data_slot = slot;
        require(!q4_rh_validate_job(c, bad, 1, 1, error), "invalid or wrong-generation slot accepted");
    }
    for (uint32_t flags : {kQ4RhFlagZeroOut, kQ4RhFlagPromote, 8u, UINT32_MAX}) {
        auto bad = j; bad.flags = flags;
        require(!q4_rh_validate_job(c, bad, 1, 1, error), "completion or unsupported request flags accepted");
    }
    int32_t ids[] = {0, 3, 1, 2};
    require(q4_rh_validate_router_ids(ids, 2, 2, 4, error), "valid ids rejected");
    ids[3] = 4;
    require(!q4_rh_validate_router_ids(ids, 2, 2, 4, error), "out-of-range id accepted");
    ids[3] = -1;
    require(!q4_rh_validate_router_ids(ids, 2, 2, 4, error), "negative id accepted");
    require(!q4_rh_validate_router_ids(nullptr, 1, 2, 4, error), "null router tensor accepted");
    require(!q4_rh_validate_router_ids(ids, 0, 2, 4, error), "empty router tensor accepted");
    require(!q4_rh_validate_router_ids(ids, INT32_MAX, 2, 4, error), "oversized router tensor accepted");
    require(q4_rh_check_lead_ack(0, 1, 0) == NC_RH_ACK_WAIT, "pending completion misclassified");
    require(q4_rh_check_lead_ack(1, 1, 0) == NC_RH_ACK_OK, "exact completion rejected");
    require(q4_rh_check_lead_ack(2, 1, 0) == NC_RH_ACK_ERROR, "future completion accepted");
    require(q4_rh_check_lead_ack(1, 1, 1) == NC_RH_ACK_ERROR, "dead helper completion accepted");
    require(q4_rh_check_lead_ack(0, 0, 0) == NC_RH_ACK_ERROR, "zero completion accepted");
}

void process_exchange() {
    Q4RhRegion r;
    const auto name = fresh();
    lead(r, name);
    for (size_t p = 0; p < 12; ++p) r.lead_vram_mask[p] = p % 2 == 0;
    r.hdr->bits_ready.store(1, std::memory_order_release);
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::alarm(10);
        try {
            Q4RhRegion helper;
            attach(helper, name);
            require(helper.hdr->bits_ready.load(std::memory_order_acquire), "mask was not published");
            for (size_t p = 0; p < 12; ++p) helper.helper_mask[p] = !helper.lead_vram_mask[p];
            helper.hdr->helper_ready.store(1, std::memory_order_release);
            for (uint64_t seq = 1; seq <= 130; ++seq) {
                await([&] { return helper.hdr->job_seq.load(std::memory_order_acquire) >= seq; });
                const size_t index = (seq - 1) % kQ4RhJobSlots;
                const auto job = helper.jobs[index];
                std::string error;
                require(q4_rh_validate_job(helper.cfg, job, seq, helper.hdr->job_seq.load(), error), error.c_str());
                const size_t slot = job.data_slot;
                require(q4_rh_validate_router_ids(helper.slot_ids[slot], job.T, 2, 4, error), error.c_str());
                bool hit = false;
                for (int t = 0; t < job.T; ++t) {
                    for (int d = 0; d < 8; ++d) {
                        float sum = 0;
                        for (int p = 0; p < 2; ++p) {
                            const int e = helper.slot_ids[slot][t * 2 + p];
                            if (helper.helper_mask[job.layer_idx * 4 + e]) {
                                hit = true;
                                // Synthetic expert: scale each input by e+1.
                                sum += helper.slot_wts[slot][t * 2 + p] * (e + 1) * helper.slot_lat[slot][t * 8 + d];
                            }
                        }
                        helper.slot_out[slot][t * 8 + d] = sum;
                    }
                }
                if (!hit) helper.jobs[index].flags |= kQ4RhFlagZeroOut;
                helper.hdr->helper_pick_seen.fetch_add(job.T * 2);
                helper.hdr->done_seq.store(seq, std::memory_order_release);
            }
            await([&] { return helper.hdr->quit.load(std::memory_order_acquire); });
            helper.close();
            ::_exit(0);
        } catch (const std::exception & e) {
            std::cerr << "child: " << e.what() << '\n';
            ::_exit(1);
        }
    }
    Child child(pid);
    await([&] { return r.hdr->helper_ready.load(std::memory_order_acquire); });
    for (size_t p = 0; p < 12; ++p) require(r.helper_mask[p] == !r.lead_vram_mask[p], "complement publication lost");
    uint64_t seen = 0;
    for (uint64_t seq = 1; seq <= 130; ++seq) {
        const int T = seq % 2 ? 1 : 9;
        const bool zero = seq % 5 == 0;
        const size_t slot = (seq - 1) % 2, index = (seq - 1) % kQ4RhJobSlots;
        for (int t = 0; t < T; ++t) {
            r.slot_ids[slot][2 * t] = zero ? 0 : 1;
            r.slot_ids[slot][2 * t + 1] = 2;
            r.slot_wts[slot][2 * t] = 0.5f;
            r.slot_wts[slot][2 * t + 1] = 0.25f;
            for (int d = 0; d < 8; ++d) r.slot_lat[slot][t * 8 + d] = float(seq + t + d);
        }
        r.jobs[index] = Q4RhJob{int32_t(seq % 3), T, T > 8 ? kQ4RhFlagPrefill : 0u, uint32_t(slot)};
        r.hdr->job_seq.store(seq, std::memory_order_release);
        await([&] { return r.hdr->done_seq.load(std::memory_order_acquire) >= seq; });
        require(q4_rh_check_lead_ack(r.hdr->done_seq.load(), seq, r.hdr->dead.load()) == NC_RH_ACK_OK,
                "subprocess completion not exact");
        require(bool(r.jobs[index].flags & kQ4RhFlagZeroOut) == zero, "zero-hit completion flag incorrect");
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < 8; ++d)
                require(r.slot_out[slot][t * 8 + d] == (zero ? 0.f : float(seq + t + d)), "weighted result lost in IPC");
        seen += T * 2;
    }
    require(r.hdr->helper_pick_seen.load() == seen, "shared monitoring counter lost");
    r.hdr->quit.store(1, std::memory_order_release);
    child.success();
}

void stale_and_cancelled() {
    const auto stale = fresh();
    const pid_t pid = ::fork();
    if (pid == 0) {
        Q4RhRegion abandoned;
        std::string error;
        ::_exit(abandoned.open_lead(stale, 2, 4, 8, 2, 16, 1, 0, error) ? 0 : 1);
    }
    Child child(pid); child.success();
    Q4RhRegion peer, replacement;
    std::string error;
    require(!peer.open_helper(stale, 2, 4, 8, 2, 0, error), "abandoned lead accepted");
    lead(replacement, stale);
    replacement.hdr->quit.store(1);
    require(!peer.open_helper(stale, 2, 4, 8, 2, 0, error), "cancelled generation accepted");
    replacement.close();
    const auto used = fresh();
    lead(replacement, used);
    replacement.hdr->job_seq.store(1);
    require(!peer.open_helper(used, 2, 4, 8, 2, 0, error), "used generation accepted");

    // A destructor must not unlink a new object which has taken the same name.
    const auto reused = fresh();
    Q4RhRegion old, current, attached;
    lead(old, reused);
    attach(attached, reused);
    require(!attached.generation_replaced(), "attached helper rejected live lead");
    require(!::shm_unlink(('/' + reused).c_str()), "test unlink failed");
    require(attached.generation_replaced(), "attached helper kept abandoned generation");
    lead(current, reused);
    require(attached.generation_replaced(), "replacement hid abandoned generation");
    old.close();
    Q4RhRegion new_helper;
    attach(new_helper, reused);
    require(!new_helper.generation_replaced(), "replacement helper rejected live lead");
    require(!current.hdr->quit.load(), "old owner cancelled replacement");
}
} // namespace
#endif

int main() {
#if !defined(__linux__)
    std::cout << "SKIP: Linux shared-memory transport\n";
    return 77;
#else
    try {
        configuration_and_layout();
        wire_rejections();
        sequencing();
        process_exchange();
        stale_and_cancelled();
        std::cout << "rhelper transport: PASS (" << assertions << " assertions; 130 subprocess jobs)\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
#endif
}
