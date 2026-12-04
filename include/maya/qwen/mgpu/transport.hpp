// include/strata/mgpu/transport.hpp - the shared multi-GPU layer, part (b): how bytes cross between two cards and how the receiver learns they have.
//
// One Transport connects two devices a and b (runtime ordinals) in both directions.  A sender POSTS n bytes from a device pointer on its card
// with an EPOCH (1, 2, 3, ...: the window or layer sequence number); the receiver WAITS for that epoch, on a stream (wait_device) or on the host
// (wait_host), and then reads the payload from `recv_buffer(to, epoch)`, a device pointer on its own card.  Nothing here knows an engine's kernels
// (PLAN-MULTIGPU.md 3.1: share protocol, not kernels).
//
// Three implementations, picked by `choose_mode` from the measured Link:
//   PeerCopy    cudaMemcpyPeerAsync / hipMemcpyPeerAsync straight into the receiver's buffer, then an event.  Only where Link.data_ok (P2P proven).
//   HostStaged  device -> pinned host memory on the sender's stream, event, then host -> device on the receiver's stream.  Works everywhere.
//   Doorbell    the mapped-host-memory flag protocol of PR #7310 (a GPU writes a flag the other GPU's kernel spins on, no host in the loop).
//               A STUB in P0: open() says it is not implemented and make_transport falls back.  P1 fills it from #7310's reviewed code.
//
// Contract (stream-ordered, host-ordered, checked at run time and answered with `false`, never with silence):
//   - post(epoch) must be enqueued before wait_device(epoch) / wait_host(epoch) for the same epoch is called (the wait refuses an epoch that was
//     never posted: waiting on an event that was never recorded would pass at once and read garbage).  A Doorbell transport lifts this, because its
//     wait is a device-side spin.
//   - A slot holds one epoch; epoch e uses slot (e - 1) % slots.  Before epoch e + slots is posted the receiver must have called release(e) with the
//     stream its consumption was enqueued on: the sender's stream then waits for that event, so a slot is never rewritten while a reader may still use it.
//   - abort() makes every later post/wait return false and every wait_host return at once; a spinning Doorbell kernel exits on the same word.
#pragma once

#include "maya/qwen/mgpu/device_set.hpp"

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>

namespace maya::qwen::mgpu {

using StreamHandle = void*;   // cudaStream_t / hipStream_t; nullptr = the legacy default stream of the device

enum class Mode { Auto, PeerCopy, HostStaged, Doorbell };
const char* mode_name(Mode m);

struct TransportOptions {
    size_t capacity_bytes = 1u << 20;   // the largest payload of one post
    int slots = 2;                      // epochs in flight per direction
};

class Transport {
public:
    virtual ~Transport() = default;
    virtual Mode mode() const = 0;
    // Allocates the buffers and events.  false: this transport cannot run here (why in `err`); the caller falls back.
    virtual bool open(std::string& err) = 0;
    virtual size_t capacity() const = 0;
    // The payload of `epoch` as a device pointer on `to`, valid for reading after wait_device(to, epoch, s) on stream s.
    virtual void* recv_buffer(int to, uint64_t epoch) = 0;
    // The payload as host memory, valid after wait_host(to, epoch) (HostStaged only; nullptr elsewhere).
    virtual const void* host_view(int to, uint64_t epoch) = 0;
    // Enqueue the copy of n bytes from `src` (device memory of `from`) on stream `s` of `from`, and the signal.
    virtual bool post(int from, const void* src, size_t n, uint64_t epoch, StreamHandle s) = 0;
    // Enqueue on stream `s` of `to` the wait for `epoch` (and, for HostStaged, the upload into recv_buffer).
    virtual bool wait_device(int to, uint64_t epoch, StreamHandle s) = 0;
    // Block the calling host thread until the payload of `epoch` has landed or the time is up or abort() was called.
    virtual bool wait_host(int to, uint64_t epoch, std::chrono::milliseconds timeout) = 0;
    // The receiver is done enqueueing its reads of `epoch` on stream `s` (of `to`): the slot may be rewritten once they ran.
    virtual bool release(int to, uint64_t epoch, StreamHandle s) = 0;
    virtual void abort() = 0;
    virtual bool aborted() const = 0;
    virtual int a() const = 0;
    virtual int b() const = 0;
    virtual const std::string& last_error() const = 0;
};

// The choice, pure: from the measured link of the pair (a CPU unit test drives it with synthetic topologies).
//   requested == Auto: PeerCopy when the pair is NVLink, or P2P with data_ok whose peer copy is at least 80 percent as fast as the staged route and no slower
//                      in latency; Doorbell when it is implemented and the host would otherwise sit in the per-layer loop; HostStaged otherwise.
//   requested != Auto: that mode if it can run on this link, else the best one that can, with the reason in `why`.
struct ChoiceInput {
    Mode requested = Mode::Auto;
    bool doorbell_implemented = false;   // false in P0
};
Mode choose_mode(const DeviceSet& s, size_t a, size_t b, const ChoiceInput& in, std::string* why);

// Build and open the transport for the pair of device INDICES (a, b) of the set.  Never returns a half-open object: nullptr and `why` when none could open.
// Fallback order on a failed open: the next mode down (Doorbell -> PeerCopy -> HostStaged); `why` records every step.
std::unique_ptr<Transport> make_transport(const DeviceSet& s, size_t a, size_t b, Mode requested, const TransportOptions& opt, std::string* why);

// The Doorbell stub (CPU-only, in strata_mgpu): open() fails with a message naming P1.  Exposed so tests can check the stub's behaviour.
std::unique_ptr<Transport> make_doorbell_stub(int a, int b);

}  // namespace strata::mgpu
