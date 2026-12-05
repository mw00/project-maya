// include/maya/sycl_copy_lane.hpp - the SYCL port: the card's copy engine, for the experts a prompt stages.
//
// Every queue a SYCL program has on a card runs its commands one after another there (an Arc Pro B60 under the xe
// driver, oneAPI 2026.2, 2026-12-04): 160 copies of 5.44 MB on one in-order queue beside 160 products on another,
// with nothing ordering the two, left 0.0 ms of the products' 18 ms inside the copies' 126 ms; the same with the
// copies' queue in a context of its own, with a kernel of one queue moving the bytes, and under the runtime's
// copy-engine settings. A prompt of 8K tokens on the x8 card is a third copying (160 prestaged experts and 43 to 99
// staged ones a layer, 5.44 MB each at 6.9 GB/s), so the port's compute stream and copy stream, made to overlap, gave
// none.
//
// The driver gives a card a second command queue group, copy-only (Level Zero's ordinal 1), and a command list of
// that group runs beside the compute group's: the copies above beside the products above took 126 ms together against
// 216 ms as the sum of the two alone, a submitted list and an immediate one alike. No SYCL queue goes there. This lane
// does, itself: an immediate command list of that group in the SYCL context.
// - copy(dst, src, bytes): a copy, after all the lane was told to wait for and after what it queued before;
// - wait_for(event): a SYCL event of the same context, a stream's record: what the lane queues after runs after it;
// - mark(): an event, complete when all the lane queued before it is done; a stream waits for it as for any event
//   (the tool's stream_wait_event), and its state answers a poll as an event's does. The event is the lane's and is
//   given to the mark kEvents later, so a mark is kept no longer than that.
//
// A stream that waits for the lane holds the card's one compute queue: nothing submitted after the wait runs, on any
// stream, until the wait is over. A kernel of 88 ms on one queue, a second queue waiting for the lane busy behind it
// for 64 ms more, a short kernel on the first queue after that: the short kernel began when the waiting queue passed
// the mark, 63.6 ms after the long kernel ended, against 0.0 ms with no waiting stream. So the stream that waits for a
// mark is the one whose next command needs what the lane copied, and nothing that could run sooner is submitted behind
// such a wait. The port's prestaging first had its copy stream wait for a mark after every few copies: the next layer's
// attention stood behind the last of them, as much in the card's way as a copy on a queue of its own (the layer ended
// 128 ms after its last staged copy either way). The compute stream takes the prestaged experts over now, at the
// batches that read them.
//
// Nothing here holds the thread. The lane keeps the events it was told to wait for until a later mark says the card
// has passed the wait: the runtime gives a destroyed event's handle to its next record, and a wait that had not run
// by then would be a wait on a signal to come.
//
// Level Zero's definitions of what this needs are here under names of the port's own (oneapi-src/level-zero,
// include/ze_api.h, API 1.19), and the loader's calls are looked up by name, as sycl_held_memory.hpp does: nothing
// is installed for this. Where the loader is missing, where the card has no copy-only group, where the lane's own
// test at its opening fails, there is no lane and the port copies as before; a command of an open lane that the driver
// refuses ends the process with its reason. The port asks for a lane when
// MAYA_SYCL_COPY_LANE is set (FastState::copy_lane): opt-in, as it drives a driver queue by name and was measured on
// two Arc Pro B60s of one PC.
#pragma once
#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#ifdef __linux__
#include <dlfcn.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace maya::gpuport {
namespace detail {

using ZeHandle = void*;
using ZeResult = int32_t;
constexpr ZeResult kZeSuccess = 0;
constexpr uint32_t kZeQueueCompute = 1u << 0, kZeQueueCopy = 1u << 1;   // a queue group's flags
constexpr uint32_t kZeEventTimestamps = 1u << 2;                         // an event pool's flags
constexpr uint32_t kZeScopeDevice = 1u << 1;                             // an event's signal scope

struct ZeQueueGroupProperties {
    int32_t type = 0x6;
    const void* next = nullptr;
    uint32_t flags = 0;
    size_t max_fill = 0;
    uint32_t queues = 0;
};
struct ZeCommandQueueDesc {
    int32_t type = 0xe;
    const void* next = nullptr;
    uint32_t ordinal = 0;
    uint32_t index = 0;
    uint32_t flags = 0;
    int32_t mode = 0;
    int32_t priority = 0;
};
struct ZeEventPoolDesc {
    int32_t type = 0x10;
    const void* next = nullptr;
    uint32_t flags = 0;
    uint32_t count = 0;
};
struct ZeEventDesc {
    int32_t type = 0x11;
    const void* next = nullptr;
    uint32_t index = 0;
    uint32_t signal = 0;
    uint32_t wait = 0;
};

struct ZeLaneCalls {
    ZeResult (*queue_groups)(ZeHandle, uint32_t*, ZeQueueGroupProperties*) = nullptr;
    ZeResult (*list_open)(ZeHandle, ZeHandle, const ZeCommandQueueDesc*, ZeHandle*) = nullptr;
    ZeResult (*list_copy)(ZeHandle, void*, const void*, size_t, ZeHandle, uint32_t, const ZeHandle*) = nullptr;
    ZeResult (*list_barrier)(ZeHandle, ZeHandle, uint32_t, const ZeHandle*) = nullptr;
    ZeResult (*list_wait)(ZeHandle, uint32_t, const ZeHandle*) = nullptr;
    ZeResult (*list_sync)(ZeHandle, uint64_t) = nullptr;
    ZeResult (*list_close)(ZeHandle) = nullptr;
    ZeResult (*pool_open)(ZeHandle, const ZeEventPoolDesc*, uint32_t, const ZeHandle*, ZeHandle*) = nullptr;
    ZeResult (*pool_close)(ZeHandle) = nullptr;
    ZeResult (*event_open)(ZeHandle, const ZeEventDesc*, ZeHandle*) = nullptr;
    ZeResult (*event_close)(ZeHandle) = nullptr;
    ZeResult (*event_state)(ZeHandle) = nullptr;
    ZeResult (*event_reset)(ZeHandle) = nullptr;
    ZeResult (*event_wait)(ZeHandle, uint64_t) = nullptr;
    bool complete() const {
        return queue_groups && list_open && list_copy && list_barrier && list_wait && list_sync && list_close &&
               pool_open && pool_close && event_open && event_close && event_state && event_reset && event_wait;
    }
};

// The loader the SYCL runtime opened (its Level Zero adapter opens libze_loader.so.1 by name too, so this is the
// same one), and the calls in it; a loader without one of them leaves the set incomplete.
inline const ZeLaneCalls& ze_lane_calls() {
    static const ZeLaneCalls calls = [] {
        ZeLaneCalls c;
        if (void* loader = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL)) {
            auto sym = [loader](const char* name) { return dlsym(loader, name); };
            c.queue_groups = reinterpret_cast<decltype(c.queue_groups)>(sym("zeDeviceGetCommandQueueGroupProperties"));
            c.list_open = reinterpret_cast<decltype(c.list_open)>(sym("zeCommandListCreateImmediate"));
            c.list_copy = reinterpret_cast<decltype(c.list_copy)>(sym("zeCommandListAppendMemoryCopy"));
            c.list_barrier = reinterpret_cast<decltype(c.list_barrier)>(sym("zeCommandListAppendBarrier"));
            c.list_wait = reinterpret_cast<decltype(c.list_wait)>(sym("zeCommandListAppendWaitOnEvents"));
            c.list_sync = reinterpret_cast<decltype(c.list_sync)>(sym("zeCommandListHostSynchronize"));
            c.list_close = reinterpret_cast<decltype(c.list_close)>(sym("zeCommandListDestroy"));
            c.pool_open = reinterpret_cast<decltype(c.pool_open)>(sym("zeEventPoolCreate"));
            c.pool_close = reinterpret_cast<decltype(c.pool_close)>(sym("zeEventPoolDestroy"));
            c.event_open = reinterpret_cast<decltype(c.event_open)>(sym("zeEventCreate"));
            c.event_close = reinterpret_cast<decltype(c.event_close)>(sym("zeEventDestroy"));
            c.event_state = reinterpret_cast<decltype(c.event_state)>(sym("zeEventQueryStatus"));
            c.event_reset = reinterpret_cast<decltype(c.event_reset)>(sym("zeEventHostReset"));
            c.event_wait = reinterpret_cast<decltype(c.event_wait)>(sym("zeEventHostSynchronize"));
        }
        return c;
    }();
    return calls;
}

inline ZeHandle ze_handle(const sycl::event& e) {
    return reinterpret_cast<ZeHandle>(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(e));
}
}  // namespace detail

class CopyLane {
public:
    // How many marks a lane keeps before it gives an event a second use. A layer of an 8K prompt takes about 70.
    static constexpr size_t kEvents = 1024;
    static constexpr uint64_t kTestNs = uint64_t {5} * 1000 * 1000 * 1000;

    // The lane on the card of `q`, in the context of `q`; null when there is none, and `why` then says what was
    // refused. The lane tests itself before it answers: a copy of its after a stream's record, and a stream's copy
    // after its mark.
    static std::unique_ptr<CopyLane> open(sycl::queue& q, std::string& why);
    ~CopyLane();
    CopyLane(const CopyLane&) = delete;
    CopyLane& operator=(const CopyLane&) = delete;

    // A copy, after all the lane was told to wait for and after what it queued before.
    void copy(void* dst, const void* src, size_t bytes) {
        if (calls_.list_copy(list_, dst, src, bytes, nullptr, 0, nullptr) != detail::kZeSuccess) refuse("copy");
        ++copies_;
        bytes_ += bytes;
    }
    // What the lane queues after runs after `e`, an event a stream of the lane's context recorded.
    void wait_for(const sycl::event& e) {
        const detail::ZeHandle h = detail::ze_handle(e);
        if (h == nullptr) return;
        if (calls_.list_wait(list_, 1, &h) != detail::kZeSuccess) refuse("wait for a stream's event");
        held_.push_back(Held{e, kNone, 0});
    }
    // An event, complete when all the lane queued before it is done.
    sycl::event mark() {
        const size_t slot = next_;
        const detail::ZeHandle ev = events_[slot];
        calls_.event_reset(ev);
        if (calls_.list_barrier(list_, ev, 0, nullptr) != detail::kZeSuccess) refuse("mark");
        ++marks_;
        for (auto& h : held_)
            if (h.after == kNone) {
                h.after = slot;
                h.after_mark = marks_;
            }
        release();
        next_ = (next_ + 1) % kEvents;
        sycl::backend_input_t<sycl::backend::ext_oneapi_level_zero, sycl::event> native;
        native.NativeHandle = reinterpret_cast<ze_event_handle_t>(ev);
        native.Ownership = sycl::ext::oneapi::level_zero::ownership::keep;
        return sycl::make_event<sycl::backend::ext_oneapi_level_zero>(native, context_of_sycl_);
    }
    // The thread waits for all the lane queued.
    void sync() { calls_.list_sync(list_, UINT64_MAX); }

    uint64_t bytes_copied() const { return bytes_; }
    uint32_t copies() const { return copies_; }
    uint32_t marks() const { return marks_; }
    // Whether the runtime times the lane's marks (a diagnostic that reads them needs to know).
    bool marks_are_timed() const { return timed_; }

private:
    struct Held {
        sycl::event event;
        size_t after;        // the first mark queued after the wait (kNone: none yet)
        uint64_t after_mark; // that mark's number, to tell the ring's second turn from its first
    };
    static constexpr size_t kNone = static_cast<size_t>(-1);

    CopyLane() = default;
    bool test(sycl::queue& q, std::string& why);
    void release();
    // The driver's refusal of one of the lane's commands: none of the port's streams would see it, and what reads the
    // slot the command was for would read what was there. A prompt answers from what the lane copied, so the process
    // ends here, with its reason.
    [[noreturn]] void refuse(const char* what) const {
        std::fprintf(stderr,
                     "maya: the card's copy engine refused the copy lane's %s (after %u copies of %.2f GB, %llu marks); "
                     "an answer read from a slot the lane did not fill would be wrong, so the process ends\n",
                     what, copies_, double(bytes_) / 1e9, static_cast<unsigned long long>(marks_));
        std::fflush(stderr);
        std::exit(70);
    }

    detail::ZeLaneCalls calls_ = detail::ze_lane_calls();
    detail::ZeHandle device_ = nullptr, context_ = nullptr, list_ = nullptr, pool_ = nullptr;
    sycl::context context_of_sycl_;
    std::vector<detail::ZeHandle> events_;
    size_t next_ = 0;
    uint64_t marks_ = 0;
    bool timed_ = false;
    std::deque<Held> held_;
    uint64_t bytes_ = 0;
    uint32_t copies_ = 0;
};

// An event the lane was told to wait for is kept until a mark queued after its wait is complete: the list is one
// order, so a complete mark says every command before it, that wait among them, has run. A mark of the ring's
// earlier turn proves nothing: its event has been given to a later mark.
inline void CopyLane::release() {
    while (!held_.empty() && held_.front().after != kNone && marks_ - held_.front().after_mark < kEvents) {
        const detail::ZeHandle after = events_[held_.front().after];
        if (calls_.event_state(after) != detail::kZeSuccess) break;
        held_.pop_front();
    }
}

inline bool CopyLane::test(sycl::queue& q, std::string& why) {
    why.clear();
    const size_t n = size_t {1} << 20;
    std::vector<uint8_t> from_host(n), from_card(n), back(n);
    for (size_t i = 0; i < n; ++i) {
        from_host[i] = static_cast<uint8_t>(i * 7 + 3);
        from_card[i] = static_cast<uint8_t>(i * 13 + 11);
    }
    uint8_t* host = static_cast<uint8_t*>(sycl::malloc_host(n, q));
    uint8_t* card = static_cast<uint8_t*>(sycl::malloc_device(n, q));
    uint8_t* moved = static_cast<uint8_t*>(sycl::malloc_device(n, q));
    if (host == nullptr || card == nullptr || moved == nullptr) {
        why = "no memory for the lane's test";
    } else {
        std::memcpy(host, from_host.data(), n);
        q.memset(card, 0, n).wait();
        q.memset(moved, 0, n).wait();
        // 1. The lane's copy lands after a stream's record, and a stream sees it after the lane's mark.
        wait_for(q.ext_oneapi_submit_barrier());
        copy(card, host, n);
        const sycl::event done = mark();
        const bool landed = calls_.event_wait(detail::ze_handle(done), kTestNs) == detail::kZeSuccess;
        if (!landed) {
            why = "the lane's first copy did not finish";
        } else {
            q.ext_oneapi_submit_barrier({done});
            q.memcpy(back.data(), card, n).wait();
            if (std::memcmp(back.data(), from_host.data(), n) != 0) {
                why = "the lane's copy did not land as it was sent";
            } else {
                // 2. The lane waits: a kernel takes its time and only then writes the card's bytes; a copy the lane
                //    queued after the kernel's record must find them, not the zeros that were there.
                const uint32_t* words = reinterpret_cast<const uint32_t*>(from_card.data());
                uint32_t* out = reinterpret_cast<uint32_t*>(card);
                q.submit([&](sycl::handler& h) {
                    h.single_task([=]() {
                        float x = 1e-9f;
                        for (int i = 0; i < 40000000; ++i) x = sycl::fma(x, 0.9999999f, 1e-9f);
                        if (x == 12345.f) out[0] = 0;
                        for (size_t i = 0; i < n / 4; ++i) out[i] = words[i];
                    });
                });
                wait_for(q.ext_oneapi_submit_barrier());
                copy(moved, card, n);
                const sycl::event last = mark();
                if (calls_.event_wait(detail::ze_handle(last), kTestNs) != detail::kZeSuccess) {
                    why = "the lane's copy after the kernel did not finish";
                } else {
                    q.ext_oneapi_submit_barrier({last});
                    q.memcpy(back.data(), moved, n).wait();
                    if (std::memcmp(back.data(), from_card.data(), n) != 0) {
                        why = "the lane's copy ran before what it was told to wait for";
                    } else {
                        try {
                            timed_ = last.get_profiling_info<sycl::info::event_profiling::command_end>() > 0;
                        } catch (const sycl::exception&) {
                            timed_ = false;
                        }
                    }
                }
            }
        }
        sync();
        q.wait();
    }
    sycl::free(moved, q);
    sycl::free(card, q);
    sycl::free(host, q);
    return why.empty();
}

inline std::unique_ptr<CopyLane> CopyLane::open(sycl::queue& q, std::string& why) {
    const detail::ZeLaneCalls& z = detail::ze_lane_calls();
    if (!z.complete()) {
        why = "no Level Zero loader in this process with the calls the lane needs";
        return nullptr;
    }
    if (q.get_backend() != sycl::backend::ext_oneapi_level_zero) {
        why = "not a Level Zero device";
        return nullptr;
    }
    std::unique_ptr<CopyLane> lane(new CopyLane());
    lane->device_ = reinterpret_cast<detail::ZeHandle>(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_device()));
    lane->context_ = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context());
    lane->context_of_sycl_ = q.get_context();
    uint32_t groups = 0;
    if (z.queue_groups(lane->device_, &groups, nullptr) != detail::kZeSuccess || groups == 0) {
        why = "the driver did not say which queues the card has";
        return nullptr;
    }
    std::vector<detail::ZeQueueGroupProperties> props(groups);
    if (z.queue_groups(lane->device_, &groups, props.data()) != detail::kZeSuccess) {
        why = "the driver did not say which queues the card has";
        return nullptr;
    }
    uint32_t ordinal = UINT32_MAX;
    for (uint32_t i = 0; i < groups; ++i)
        if (props[i].flags & detail::kZeQueueCopy && !(props[i].flags & detail::kZeQueueCompute) && props[i].queues > 0) {
            ordinal = i;
            break;
        }
    if (ordinal == UINT32_MAX) {
        why = "the card has no queue of its own for copies";
        return nullptr;
    }
    detail::ZeCommandQueueDesc queue;
    queue.ordinal = ordinal;
    if (z.list_open(lane->context_, lane->device_, &queue, &lane->list_) != detail::kZeSuccess) {
        why = "the card's copy queue refused a command list";
        return nullptr;
    }
    detail::ZeEventPoolDesc pool;
    pool.flags = detail::kZeEventTimestamps;
    pool.count = static_cast<uint32_t>(kEvents);
    if (z.pool_open(lane->context_, &pool, 0, nullptr, &lane->pool_) != detail::kZeSuccess) {
        // a card that will not time the lane's events still copies: the diagnostic that reads the marks then reads zeros
        pool.flags = 0;
        if (z.pool_open(lane->context_, &pool, 0, nullptr, &lane->pool_) != detail::kZeSuccess) {
            why = "the card refused the lane's events";
            z.list_sync(lane->list_, kTestNs);
            z.list_close(lane->list_);
            lane->list_ = nullptr;
            return nullptr;
        }
    }
    lane->events_.assign(kEvents, nullptr);
    for (size_t i = 0; i < kEvents; ++i) {
        detail::ZeEventDesc desc;
        desc.index = static_cast<uint32_t>(i);
        desc.signal = detail::kZeScopeDevice;
        if (z.event_open(lane->pool_, &desc, &lane->events_[i]) != detail::kZeSuccess) {
            why = "the card refused one of the lane's events";
            return nullptr;
        }
    }
    if (!lane->test(q, why)) return nullptr;
    why.clear();
    return lane;
}

inline CopyLane::~CopyLane() {
    if (list_ != nullptr) {
        calls_.list_sync(list_, kTestNs);
        calls_.list_close(list_);
    }
    for (detail::ZeHandle ev : events_)
        if (ev != nullptr) calls_.event_close(ev);
    if (pool_ != nullptr) calls_.pool_close(pool_);
}
}  // namespace maya::gpuport
#else
#include <memory>
#include <string>
namespace maya::gpuport {
// Where there is no loader to open, there is no lane: the port copies as before.
class CopyLane {
public:
    static std::unique_ptr<CopyLane> open(sycl::queue&, std::string& why) {
        why = "no copy lane on this system";
        return nullptr;
    }
    void copy(void*, const void*, size_t) {}
    void wait_for(const sycl::event&) {}
    sycl::event mark() { return sycl::event(); }
    void sync() {}
};
}  // namespace maya::gpuport
#endif
