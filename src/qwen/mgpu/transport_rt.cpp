// src/mgpu/transport_rt.cpp - the two working transports (peer copy, host-staged) and make_transport.  GPU builds.  Contract: transport.hpp.
#include "maya/qwen/mgpu/transport.hpp"

#include "rt_util.hpp"

#include <atomic>
#include <memory>
#include <thread>
#include <vector>

namespace maya::qwen::mgpu {

namespace {

constexpr size_t kAlign = 256;
size_t round_up(size_t n) { return (n + kAlign - 1) / kAlign * kAlign; }

struct Slot {
    rt::DevBuf recv;                   // on the receiving card
    rt::HostBuf pinned;                // host-staged only
    rt::Event posted;                  // on the sending card, recorded at the end of post()
    rt::Event consumed;                // on the receiving card, recorded by release()
    std::atomic<uint64_t> post_epoch{0}, wait_epoch{0}, rel_epoch{0};
    size_t n = 0;
};

// the slot ring, the epoch checks and the event plumbing shared by both transports; a subclass says how the bytes move
class SlotTransport : public Transport {
public:
    SlotTransport(int a, int b, const TransportOptions& o) : a_(a), b_(b), opt_(o) {
        if (opt_.slots < 1) opt_.slots = 1;
        if (opt_.slots > 16) opt_.slots = 16;
    }
    ~SlotTransport() override { drain(); }
    size_t capacity() const override { return opt_.capacity_bytes; }
    int a() const override { return a_; }
    int b() const override { return b_; }
    const std::string& last_error() const override { return err_; }
    void abort() override { aborted_.store(true, std::memory_order_release); }
    bool aborted() const override { return aborted_.load(std::memory_order_acquire); }

    bool open(std::string& err) override {
        if (a_ == b_) { err = "a transport needs two different devices"; return false; }
        if (opt_.capacity_bytes == 0) { err = "capacity_bytes is zero"; return false; }
        const size_t cap = round_up(opt_.capacity_bytes);
        for (int dir = 0; dir < 2; ++dir) {
            const int from = dir == 0 ? a_ : b_, to = dir == 0 ? b_ : a_;
            for (int k = 0; k < opt_.slots; ++k) {
                auto sl = std::make_unique<Slot>();
                if (!sl->recv.alloc(to, cap)) { err = "cannot allocate a receive buffer on device " + std::to_string(to); return false; }
                if (needs_pinned() && !sl->pinned.alloc(cap, false)) { err = "cannot allocate pinned staging memory"; return false; }
                if (!sl->posted.create(from, false) || !sl->consumed.create(to, false)) { err = "cannot create transport events"; return false; }
                slots_[dir].push_back(std::move(sl));
            }
        }
        if (!open_extra(err)) return false;
        opened_ = true;
        return true;
    }

    void* recv_buffer(int to, uint64_t epoch) override {
        Slot* s = slot_for(to, epoch);
        return s != nullptr ? s->recv.get() : nullptr;
    }
    const void* host_view(int to, uint64_t epoch) override {
        Slot* s = slot_for(to, epoch);
        return s != nullptr && needs_pinned() ? s->pinned.get() : nullptr;
    }

    bool post(int from, const void* src, size_t n, uint64_t epoch, StreamHandle stream) override {
        if (!opened_) return fail("post on a transport that is not open");
        if (aborted()) return fail("aborted");
        if (from != a_ && from != b_) return fail("post: device is not an endpoint of this transport");
        if (epoch == 0) return fail("post: epochs start at 1");
        if (n > opt_.capacity_bytes) return fail("post: payload larger than the transport's capacity");
        const int to = other(from);
        Slot* s = slot_at(dir_of(from), epoch);
        const uint64_t prev = s->post_epoch.load(std::memory_order_acquire);
        DeviceGuard g(from);
        if (!g.ok()) return fail(std::string("post: ") + g.error());
        cudaStream_t cs = (cudaStream_t) stream;
        if (prev != 0) {
            if (prev >= epoch) return fail("post: epoch " + std::to_string(epoch) + " is not newer than the slot's epoch " + std::to_string(prev));
            if (s->rel_epoch.load(std::memory_order_acquire) < prev) return fail("post: slot is busy, epoch " + std::to_string(prev) + " was not released");
            if (cudaStreamWaitEvent(cs, s->consumed.get(), 0) != cudaSuccess) return cuda_fail("post: waiting for the slot's consumer");
        }
        if (!move(*s, from, to, src, n, cs)) return false;
        if (cudaEventRecord(s->posted.get(), cs) != cudaSuccess) return cuda_fail("post: recording the signal");
        s->n = n;
        s->post_epoch.store(epoch, std::memory_order_release);
        return true;
    }

    bool wait_device(int to, uint64_t epoch, StreamHandle stream) override {
        if (!opened_) return fail("wait on a transport that is not open");
        if (aborted()) return fail("aborted");
        if (to != a_ && to != b_) return fail("wait: device is not an endpoint of this transport");
        Slot* s = slot_at(dir_of(other(to)), epoch);
        if (epoch == 0 || s->post_epoch.load(std::memory_order_acquire) != epoch)
            return fail("wait: epoch " + std::to_string(epoch) + " was not posted (or its slot was reused); post before waiting");
        DeviceGuard g(to);
        if (!g.ok()) return fail(std::string("wait: ") + g.error());
        cudaStream_t cs = (cudaStream_t) stream;
        if (cudaStreamWaitEvent(cs, s->posted.get(), 0) != cudaSuccess) return cuda_fail("wait: stream wait");
        if (!land(*s, other(to), to, cs)) return false;
        s->wait_epoch.store(epoch, std::memory_order_release);
        return true;
    }

    bool wait_host(int to, uint64_t epoch, std::chrono::milliseconds timeout) override {
        if (!opened_) return fail("wait on a transport that is not open");
        if (to != a_ && to != b_) return fail("wait: device is not an endpoint of this transport");
        if (epoch == 0) return fail("wait: epochs start at 1");
        Slot* s = slot_at(dir_of(other(to)), epoch);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (unsigned spin = 0;; ++spin) {
            if (aborted()) return fail("aborted");
            if (s->post_epoch.load(std::memory_order_acquire) == epoch) {
                const cudaError_t e = cudaEventQuery(s->posted.get());
                if (e == cudaSuccess) { s->wait_epoch.store(epoch, std::memory_order_release); return true; }
                if (e != cudaErrorNotReady) return cuda_fail("wait_host: event query");
            }
            if (std::chrono::steady_clock::now() >= deadline) return fail("wait_host: timed out waiting for epoch " + std::to_string(epoch));
            if (spin < 2000) std::this_thread::yield();
            else std::this_thread::sleep_for(std::chrono::microseconds(25));
        }
    }

    bool release(int to, uint64_t epoch, StreamHandle stream) override {
        if (!opened_) return fail("release on a transport that is not open");
        if (to != a_ && to != b_) return fail("release: device is not an endpoint of this transport");
        Slot* s = slot_at(dir_of(other(to)), epoch);
        if (epoch == 0 || s->post_epoch.load(std::memory_order_acquire) != epoch) return fail("release: epoch " + std::to_string(epoch) + " is not the slot's epoch");
        DeviceGuard g(to);
        if (!g.ok()) return fail(std::string("release: ") + g.error());
        if (cudaEventRecord(s->consumed.get(), (cudaStream_t) stream) != cudaSuccess) return cuda_fail("release: recording the consumer event");
        s->rel_epoch.store(epoch, std::memory_order_release);
        return true;
    }

protected:
    // buffers and events go with their owners; wait for the cards first so no queued copy outlives its memory
    void drain() {
        for (int d : {a_, b_}) {
            DeviceGuard g(d);
            if (g.ok()) (void) cudaDeviceSynchronize();
        }
        (void) cudaGetLastError();
    }
    virtual bool needs_pinned() const = 0;
    virtual bool open_extra(std::string&) { return true; }
    // sender side: enqueue the movement of n bytes on the sender's stream (current device = from)
    virtual bool move(Slot& s, int from, int to, const void* src, size_t n, cudaStream_t cs) = 0;
    // receiver side: enqueue what remains to make the payload readable on the receiver's stream (current device = to)
    virtual bool land(Slot& s, int from, int to, cudaStream_t cs) = 0;

    bool fail(const std::string& m) { err_ = m; return false; }
    bool cuda_fail(const char* what) {
        const cudaError_t e = cudaGetLastError();
        err_ = std::string(what) + ": " + cudaGetErrorString(e);
        return false;
    }
    int other(int d) const { return d == a_ ? b_ : a_; }
    int dir_of(int from) const { return from == a_ ? 0 : 1; }
    Slot* slot_at(int dir, uint64_t epoch) {
        const size_t k = (size_t) ((epoch == 0 ? 1 : epoch) - 1) % slots_[dir].size();
        return slots_[dir][k].get();
    }
    Slot* slot_for(int to, uint64_t epoch) {
        if (!opened_ || (to != a_ && to != b_)) return nullptr;
        return slot_at(dir_of(other(to)), epoch);
    }

    int a_, b_;
    TransportOptions opt_;
    std::vector<std::unique_ptr<Slot>> slots_[2];
    std::string err_;
    std::atomic<bool> aborted_{false};
    bool opened_ = false;
};

// ---------------------------------------------------------------------------------------------------------------- peer copy

class PeerCopyTransport final : public SlotTransport {
public:
    using SlotTransport::SlotTransport;
    ~PeerCopyTransport() override {
        // enable/disable are per process; only what this object switched on is switched off again
        drain();
        for (int k = 0; k < 2; ++k) {
            if (!on_[k]) continue;
            DeviceGuard g(k == 0 ? a_ : b_);
            if (g.ok()) (void) cudaDeviceDisablePeerAccess(k == 0 ? b_ : a_);
            (void) cudaGetLastError();
        }
    }
    Mode mode() const override { return Mode::PeerCopy; }

protected:
    bool needs_pinned() const override { return false; }
    bool open_extra(std::string& err) override {
        for (int k = 0; k < 2; ++k) {
            const int me = k == 0 ? a_ : b_, peer = k == 0 ? b_ : a_;
            int can = 0;
            if (cudaDeviceCanAccessPeer(&can, me, peer) != cudaSuccess || !can) { (void) cudaGetLastError(); err = "no peer access from device " + std::to_string(me) + " to " + std::to_string(peer); return false; }
            DeviceGuard g(me);
            const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
            (void) cudaGetLastError();
            if (e == cudaSuccess) on_[k] = true;
            else if (e != cudaErrorPeerAccessAlreadyEnabled) { err = std::string("cannot enable peer access: ") + cudaGetErrorString(e); return false; }
        }
        return true;
    }
    bool move(Slot& s, int from, int to, const void* src, size_t n, cudaStream_t cs) override {
        if (cudaMemcpyPeerAsync(s.recv.get(), to, src, from, n, cs) != cudaSuccess) return cuda_fail("post: peer copy");
        return true;
    }
    bool land(Slot&, int, int, cudaStream_t) override { return true; }   // the copy already wrote the receiver's buffer

private:
    bool on_[2] = {false, false};
};

// ---------------------------------------------------------------------------------------------------------------- host staged

class HostStagedTransport final : public SlotTransport {
public:
    using SlotTransport::SlotTransport;
    Mode mode() const override { return Mode::HostStaged; }

protected:
    bool needs_pinned() const override { return true; }
    bool move(Slot& s, int, int, const void* src, size_t n, cudaStream_t cs) override {
        if (cudaMemcpyAsync(s.pinned.get(), src, n, cudaMemcpyDeviceToHost, cs) != cudaSuccess) return cuda_fail("post: device to host copy");
        return true;
    }
    bool land(Slot& s, int, int, cudaStream_t cs) override {
        if (s.n != 0 && cudaMemcpyAsync(s.recv.get(), s.pinned.get(), s.n, cudaMemcpyHostToDevice, cs) != cudaSuccess) return cuda_fail("wait: host to device copy");
        return true;
    }
};

}  // namespace

std::unique_ptr<Transport> make_transport(const DeviceSet& s, size_t a, size_t b, Mode requested, const TransportOptions& opt, std::string* why) {
    std::string local;
    std::string& w = why != nullptr ? *why : local;
    w.clear();
    if (a >= s.size() || b >= s.size() || a == b) { w = "bad device pair"; return nullptr; }
    const int da = s.dev(a).ordinal, db = s.dev(b).ordinal;
    if (requested == Mode::Doorbell) {
        std::string err;
        auto stub = make_doorbell_stub(da, db);
        if (!stub->open(err)) w += err + "; ";
    }
    ChoiceInput ci;
    ci.requested = requested;
    ci.doorbell_implemented = false;
    std::string cw;
    const Mode first = choose_mode(s, a, b, ci, &cw);
    w += cw;
    for (Mode m : {first, Mode::HostStaged}) {
        std::unique_ptr<Transport> t;
        if (m == Mode::PeerCopy) t = std::make_unique<PeerCopyTransport>(da, db, opt);
        else t = std::make_unique<HostStagedTransport>(da, db, opt);
        std::string err;
        if (t->open(err)) return t;
        w += "; " + std::string(mode_name(m)) + " did not open: " + err;
        if (m == Mode::HostStaged) break;
    }
    return nullptr;
}

}  // namespace strata::mgpu
