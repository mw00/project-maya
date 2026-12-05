// sycl/include/maya/sycl_event_record.hpp - what an event remembers of its record: the device of the stream that
// recorded it.
//
// cudaEventRecord(event, stream) came out as dpct::sync_barrier(event, stream), which notes the record here, and a
// stream's wait on the event asks about it (maya::gpuport::stream_wait_event, sycl/include/maya/sycl_queue.hpp),
// because the runtime will not say which device an event belongs to.  An event object is recorded again and again, so
// what is kept is the record itself: a device answers only while the event object still holds the record that was
// noted.
#pragma once
#include <sycl/sycl.hpp>
#include <mutex>
#include <unordered_map>

namespace maya::gpuport {
struct EventRecord {
    sycl::event recorded;
    sycl::device device;
};
inline std::mutex& event_records_mutex() {
    static std::mutex m;
    return m;
}
inline std::unordered_map<const sycl::event*, EventRecord>& event_records() {
    static std::unordered_map<const sycl::event*, EventRecord> table;
    return table;
}
inline void note_event_record(const sycl::event* event, const sycl::queue& q) {
    std::lock_guard<std::mutex> lock(event_records_mutex());
    event_records()[event] = EventRecord{*event, q.get_device()};
}
// Whether `event` still holds a record that was noted on a stream of another device than `q`'s.
inline bool event_recorded_elsewhere(const sycl::event* event, const sycl::queue& q) {
    std::lock_guard<std::mutex> lock(event_records_mutex());
    auto& table = event_records();
    auto it = table.find(event);
    return it != table.end() && it->second.recorded == *event && it->second.device != q.get_device();
}
}  // namespace maya::gpuport
