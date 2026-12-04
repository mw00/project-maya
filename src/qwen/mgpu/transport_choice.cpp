// src/mgpu/transport_choice.cpp - the pure half of the transport layer: mode names, the choice from a measured Link, and the Doorbell stub.
// No GPU header.  The two working transports and make_transport are in transport_rt.cpp (GPU builds).
#include "maya/qwen/mgpu/transport.hpp"

#include <atomic>

namespace maya::qwen::mgpu {

const char* mode_name(Mode m) {
    switch (m) {
        case Mode::PeerCopy: return "peer_copy";
        case Mode::HostStaged: return "host_staged";
        case Mode::Doorbell: return "doorbell";
        default: return "auto";
    }
}

namespace {

bool p2p_path(Path p) { return p == Path::P2PNvlink || p == Path::P2PDirect; }

// P2P can run when the runtime allows it and the data test passed; it is chosen when it is also not worse than staging through the host (need_fast)
bool peer_copy_ok(const Link& l, std::string* why, bool need_fast = true) {
    if (!p2p_path(l.path)) { if (why) *why += "no P2P path on this pair" + (l.why.empty() ? std::string() : " (" + l.why + ")") + "; "; return false; }
    if (!l.data_ok) { if (why) *why += "P2P data test did not pass; "; return false; }
    if (l.path == Path::P2PNvlink || !need_fast) return true;
    const bool fast = l.gbps_p2p >= 0.8 * l.gbps_staged;
    const bool lat = l.lat_staged_us <= 0.0 || l.lat_p2p_us <= 0.0 || l.lat_p2p_us <= l.lat_staged_us;
    if (!fast || !lat) { if (why) *why += "P2P is slower than staging through the host on this pair; "; return false; }
    return true;
}

class DoorbellStub final : public Transport {
public:
    DoorbellStub(int a, int b) : a_(a), b_(b) {}
    Mode mode() const override { return Mode::Doorbell; }
    bool open(std::string& err) override {
        err = "doorbell transport is not implemented in P0 (P1 brings the mapped-flag protocol of PR #7310)";
        err_ = err;
        return false;
    }
    size_t capacity() const override { return 0; }
    void* recv_buffer(int, uint64_t) override { return nullptr; }
    const void* host_view(int, uint64_t) override { return nullptr; }
    bool post(int, const void*, size_t, uint64_t, StreamHandle) override { return fail(); }
    bool wait_device(int, uint64_t, StreamHandle) override { return fail(); }
    bool wait_host(int, uint64_t, std::chrono::milliseconds) override { return fail(); }
    bool release(int, uint64_t, StreamHandle) override { return fail(); }
    void abort() override { aborted_.store(true); }
    bool aborted() const override { return aborted_.load(); }
    int a() const override { return a_; }
    int b() const override { return b_; }
    const std::string& last_error() const override { return err_; }

private:
    bool fail() { err_ = "doorbell transport is a stub in P0"; return false; }
    int a_, b_;
    std::string err_;
    std::atomic<bool> aborted_{false};
};

}  // namespace

std::unique_ptr<Transport> make_doorbell_stub(int a, int b) { return std::make_unique<DoorbellStub>(a, b); }

Mode choose_mode(const DeviceSet& s, size_t a, size_t b, const ChoiceInput& in, std::string* why) {
    std::string local;
    std::string* w = why != nullptr ? why : &local;
    w->clear();
    if (a >= s.size() || b >= s.size() || a == b) { *w = "bad device pair"; return Mode::HostStaged; }
    // the pair is judged by the worse direction: a transport carries both
    const Link& fwd = s.link(a, b);
    const Link& back = s.link(b, a);
    std::string pw;
    const bool peer = peer_copy_ok(fwd, &pw) && peer_copy_ok(back, &pw);   // fast enough to prefer, both ways
    const bool can = peer_copy_ok(fwd, nullptr, false) && peer_copy_ok(back, nullptr, false);   // able to run, both ways
    if (!peer && pw.empty()) pw = "P2P is not proven in the other direction; ";

    switch (in.requested) {
        case Mode::PeerCopy:
            if (can) { *w = peer ? "peer copy as asked" : "peer copy as asked (P2P is proven and exact but slower than staging through the host on this pair)"; return Mode::PeerCopy; }
            *w = "peer copy asked for but " + pw + "using host-staged instead";
            return Mode::HostStaged;
        case Mode::HostStaged:
            *w = "host-staged as asked";
            return Mode::HostStaged;
        case Mode::Doorbell:
            if (in.doorbell_implemented) { *w = "doorbell as asked"; return Mode::Doorbell; }
            *w = std::string("doorbell asked for but it is not implemented yet; ") + (peer ? "using peer copy instead" : "using host-staged instead");
            return peer ? Mode::PeerCopy : Mode::HostStaged;
        case Mode::Auto:
        default:
            break;
    }
    if (peer) {
        *w = fwd.path == Path::P2PNvlink ? "NVLink pair: peer copy" : "P2P proven and not slower than staging: peer copy";
        return Mode::PeerCopy;
    }
    if (in.doorbell_implemented) { *w = pw + "the host would sit in the per-layer loop: doorbell"; return Mode::Doorbell; }
    *w = pw + "host-staged (the doorbell is not implemented yet)";
    return Mode::HostStaged;
}

}  // namespace strata::mgpu
