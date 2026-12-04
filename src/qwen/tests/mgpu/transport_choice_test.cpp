// tests/mgpu/transport_choice_test.cpp - which transport a measured link gets (pure), and what the doorbell stub does.  CPU only, no GPU.
#include "maya/qwen/mgpu/transport.hpp"

#include <chrono>
#include <cstdio>
#include <string>

using namespace maya::qwen::mgpu;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    ++g_fail;
}
bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }

DeviceSet pair() { return make_synthetic(Backend::Cuda, {SyntheticDevice(), SyntheticDevice()}); }
}  // namespace

int main() {
    ChoiceInput autoc;
    std::string why;
    // 1. a host-bridge pair (the z440 shape): host-staged, and the reason says why
    {
        DeviceSet s = pair();
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::HostStaged, "no P2P: host-staged");
        check(has(why, "no P2P path"), "the reason names the missing P2P path: " + why);
    }
    // 2. NVLink: peer copy
    {
        DeviceSet s = pair();
        set_p2p(s, 0, 1, 50.0, 8.0, true);
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::PeerCopy && has(why, "NVLink"), "an NVLink pair gets peer copy: " + why);
    }
    // 3. P2P without atomics: peer copy only when proven and not slower than staging
    {
        DeviceSet s = pair();
        set_p2p(s, 0, 1, 20.0, 9.0, false);
        const double staged = s.link(0, 1).gbps_staged;   // 24 GB/s from the defaults
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::PeerCopy, "P2P at 20 GB/s against 24 staged is within 80 percent: peer copy");
        set_p2p(s, 0, 1, 0.5 * staged, 9.0, false);
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::HostStaged && has(why, "slower than staging"), "P2P at half the staged speed: host-staged: " + why);
        set_p2p(s, 0, 1, 30.0, 400.0, false);   // fast but a slow first byte
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::HostStaged, "P2P with a higher latency than staging: host-staged");
        set_p2p(s, 0, 1, 30.0, 9.0, false);
        s.link_mut(0, 1).data_ok = false;
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::HostStaged && has(why, "data test"), "P2P whose data test failed: host-staged: " + why);
    }
    // 3b. asking for peer copy by name is honoured when it can run, even where Auto would not pick it (the rented A6000 pair: 10.1 and 7.1 GB/s against 11.3 staged)
    {
        DeviceSet s = pair();
        set_p2p(s, 0, 1, 20.0, 9.0, false);
        s.link_mut(1, 0).gbps_p2p = 0.3 * s.link(1, 0).gbps_staged;   // fast one way, slow the other
        ChoiceInput c;
        check(choose_mode(s, 0, 1, c, &why) == Mode::HostStaged && has(why, "slower than staging"), "Auto: slow in one direction is host-staged, and the reason says so: " + why);
        c.requested = Mode::PeerCopy;
        check(choose_mode(s, 0, 1, c, &why) == Mode::PeerCopy && has(why, "slower"), "peer copy asked for by name runs when P2P is proven and exact, and says it is slower: " + why);
        s.link_mut(1, 0).data_ok = false;
        check(choose_mode(s, 0, 1, c, &why) == Mode::HostStaged, "but never when the data test failed");
    }
    // 4. a pair is judged by its worse direction
    {
        DeviceSet s = pair();
        set_p2p(s, 0, 1, 50.0, 8.0, true);
        s.link_mut(1, 0).data_ok = false;
        check(choose_mode(s, 0, 1, autoc, &why) == Mode::HostStaged, "P2P proven one way only: host-staged");
        check(choose_mode(s, 1, 0, autoc, &why) == Mode::HostStaged, "and the same from the other end");
    }
    // 5. a request that cannot run falls back, with the reason
    {
        DeviceSet s = pair();
        ChoiceInput c;
        c.requested = Mode::PeerCopy;
        check(choose_mode(s, 0, 1, c, &why) == Mode::HostStaged && has(why, "asked for"), "peer copy asked for on a host-bridge pair: host-staged with a reason: " + why);
        c.requested = Mode::HostStaged;
        set_p2p(s, 0, 1, 50.0, 8.0, true);
        check(choose_mode(s, 0, 1, c, &why) == Mode::HostStaged, "host-staged asked for on an NVLink pair is honoured");
        c.requested = Mode::PeerCopy;
        check(choose_mode(s, 0, 1, c, &why) == Mode::PeerCopy, "peer copy asked for on an NVLink pair is honoured");
        c.requested = Mode::Doorbell;
        check(choose_mode(s, 0, 1, c, &why) == Mode::PeerCopy && has(why, "not implemented"), "doorbell is not implemented in P0: peer copy on NVLink: " + why);
        DeviceSet h = pair();
        check(choose_mode(h, 0, 1, c, &why) == Mode::HostStaged && has(why, "not implemented"), "doorbell on a host-bridge pair falls to host-staged: " + why);
        c.doorbell_implemented = true;
        check(choose_mode(h, 0, 1, c, &why) == Mode::Doorbell, "doorbell once it exists, when asked for");
        ChoiceInput a2;
        a2.doorbell_implemented = true;
        check(choose_mode(h, 0, 1, a2, &why) == Mode::Doorbell && has(why, "per-layer loop"), "auto on a host-bridge pair picks the doorbell once it exists: " + why);
        check(choose_mode(s, 0, 1, a2, &why) == Mode::PeerCopy, "auto on an NVLink pair stays on peer copy");
    }
    // 6. bad indices
    {
        DeviceSet s = pair();
        check(choose_mode(s, 0, 0, autoc, &why) == Mode::HostStaged && has(why, "bad"), "the same device twice is refused");
        check(choose_mode(s, 0, 5, autoc, &why) == Mode::HostStaged, "an index outside the set is refused");
        check(choose_mode(s, 0, 1, autoc, nullptr) == Mode::HostStaged, "a null reason pointer is fine");
    }
    // 7. the doorbell stub
    {
        auto d = make_doorbell_stub(0, 1);
        std::string err;
        check(d->mode() == Mode::Doorbell && d->a() == 0 && d->b() == 1, "stub identity");
        check(!d->open(err) && has(err, "not implemented") && has(err, "P1"), "the stub's open says it is not implemented and names P1: " + err);
        check(!d->post(0, nullptr, 8, 1, nullptr) && !d->wait_device(1, 1, nullptr) && !d->wait_host(1, 1, std::chrono::milliseconds(1)) && !d->release(1, 1, nullptr), "every call fails");
        check(d->recv_buffer(1, 1) == nullptr && d->host_view(1, 1) == nullptr && d->capacity() == 0, "no buffers");
        check(!d->aborted(), "not aborted at first");
        d->abort();
        check(d->aborted(), "abort sticks");
        check(!d->last_error().empty(), "the last error is set");
    }
    check(std::string(mode_name(Mode::PeerCopy)) == "peer_copy" && std::string(mode_name(Mode::Auto)) == "auto", "mode names");

    if (g_fail != 0) { std::fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    std::puts("mgpu_transport_choice_test: all checks passed");
    return 0;
}
