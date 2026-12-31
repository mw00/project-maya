// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// kv_cold_store.cpp - 4 KiB sector-aligned Direct-I/O L4 cold KV block archive,
// bounded Warm Pinned-RAM LRU block cache, gap-coalesced sparse top-K range
// reader, and cross-platform rotational HDD guard.
#include "kv_cold_store.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <malloc.h>
#    include <windows.h>
#    include <winioctl.h>
#else
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#    if defined(__linux__)
#        include <sys/sysmacros.h>
#    endif
#endif

namespace maya::kv {
namespace {

size_t align_up_sector(size_t n) {
    return ((n + kColdSectorBytes - 1u) / kColdSectorBytes) * kColdSectorBytes;
}

class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer &)            = delete;
    AlignedBuffer &operator=(const AlignedBuffer &) = delete;

    AlignedBuffer(AlignedBuffer &&o) noexcept : ptr_(o.ptr_), cap_(o.cap_) {
        o.ptr_ = nullptr;
        o.cap_ = 0;
    }

    AlignedBuffer &operator=(AlignedBuffer &&o) noexcept {
        if (this != &o) {
            release();
            ptr_   = o.ptr_;
            cap_   = o.cap_;
            o.ptr_ = nullptr;
            o.cap_ = 0;
        }
        return *this;
    }

    uint8_t *ensure(size_t bytes) {
        const size_t need = align_up_sector(std::max<size_t>(bytes, kColdSectorBytes));
        if (need <= cap_ && ptr_ != nullptr) return ptr_;
        void *nb = nullptr;
#if defined(_WIN32)
        nb = _aligned_malloc(need, kColdSectorBytes);
        if (!nb) throw std::bad_alloc();
#else
        if (posix_memalign(&nb, kColdSectorBytes, need) != 0 || !nb) {
            throw std::bad_alloc();
        }
#endif
        release();
        ptr_ = static_cast<uint8_t *>(nb);
        cap_ = need;
        return ptr_;
    }

    uint8_t *data() const { return ptr_; }
    size_t   capacity() const { return cap_; }

    void release() noexcept {
        if (!ptr_) return;
#if defined(_WIN32)
        _aligned_free(ptr_);
#else
        std::free(ptr_);
#endif
        ptr_ = nullptr;
        cap_ = 0;
    }

private:
    uint8_t *ptr_ = nullptr;
    size_t   cap_ = 0;
};

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string &s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (n <= 1) return {};
    std::wstring w(static_cast<size_t>(n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

std::string wide_to_utf8(const wchar_t *w) {
    if (!w || !*w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}
#endif

// Walk a Linux sysfs block directory (handling partitions and DM/LVM/MD slave chains).
StorageProbeResult inspect_sysfs_dir(const std::filesystem::path &sysfs_root,
                                     const std::filesystem::path &block_dir,
                                     std::unordered_set<std::string> &visited,
                                     int depth) {
    StorageProbeResult out{};
    if (depth > 8) return out;

    std::error_code ec;
    std::filesystem::path cur = std::filesystem::weakly_canonical(block_dir, ec);
    if (ec) cur = block_dir.lexically_normal();
    const std::string key = cur.string();
    if (!visited.insert(key).second) return out;

    // 1. Check virtual/DM/LVM/MD/LUKS slaves first: if ANY underlying slave is rotational,
    //    the composite device is rotational.
    const std::filesystem::path slaves_dir = cur / "slaves";
    if (std::filesystem::is_directory(slaves_dir, ec)) {
        bool saw_non_rot = false;
        std::string non_rot_dev;
        for (const auto &entry : std::filesystem::directory_iterator(slaves_dir, ec)) {
            const std::string slave_name = entry.path().filename().string();
            if (slave_name.empty() || slave_name[0] == '.') continue;
            // Resolve via <sysfs_root>/class/block/<slave_name> or <sysfs_root>/block/<slave_name>
            std::filesystem::path next_dir = sysfs_root / "class" / "block" / slave_name;
            if (!std::filesystem::exists(next_dir, ec)) {
                next_dir = sysfs_root / "block" / slave_name;
            }
            if (!std::filesystem::exists(next_dir, ec)) {
                next_dir = entry.path();
            }
            const StorageProbeResult sr = inspect_sysfs_dir(sysfs_root, next_dir, visited, depth + 1);
            if (sr.kind == StorageKind::rotational) {
                StorageProbeResult res = sr;
                if (res.detail.empty()) {
                    res.detail = "rotational slave " + sr.device_name + " behind " + cur.filename().string();
                }
                return res;
            }
            if (sr.kind == StorageKind::non_rotational) {
                saw_non_rot = true;
                if (non_rot_dev.empty()) non_rot_dev = sr.device_name;
            }
        }
        if (saw_non_rot) {
            out.kind        = StorageKind::non_rotational;
            out.device_name = non_rot_dev.empty() ? cur.filename().string() : non_rot_dev;
            out.detail      = "all slaves non-rotational";
            return out;
        }
    }

    // 2. Check queue/rotational on this block device or its parent (handles partitions like sda1 -> sda,
    //    nvme0n1p2 -> nvme0n1).
    auto read_trimmed = [](const std::filesystem::path &p) -> std::string {
        std::ifstream f(p);
        std::string s;
        if (!std::getline(f, s)) return {};
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
            s.pop_back();
        }
        size_t i = 0;
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        return s.substr(i);
    };
    std::filesystem::path walk = cur;
    for (int up = 0; up < 4; ++up) {
        const std::filesystem::path rot_file = walk / "queue" / "rotational";
        std::ifstream rf(rot_file);
        int val = -1;
        if (rf >> val) {
            out.device_name = walk.filename().string();
            if (val == 1) {
                // Hyper-V / WSL2 virtual SCSI VHDX disks (vendor="Msft", model="Virtual Disk") hardcode
                // queue/rotational == 1 even when hosted on an NVMe SSD; treat their physical media as unknown.
                const std::string vendor = read_trimmed(walk / "device" / "vendor");
                const std::string model  = read_trimmed(walk / "device" / "model");
                if (vendor == "Msft" && model == "Virtual Disk") {
                    out.kind   = StorageKind::unknown;
                    out.detail = "Hyper-V/WSL2 virtual disk (queue/rotational unreliable)";
                } else {
                    out.kind   = StorageKind::rotational;
                    out.detail = rot_file.string() + " == 1";
                }
            } else if (val == 0) {
                out.kind   = StorageKind::non_rotational;
                out.detail = rot_file.string() + " == 0";
            }
            return out;
        }
        if (!walk.has_parent_path() || walk == walk.parent_path()) break;
        walk = walk.parent_path();
    }

    return out;
}

#if defined(__linux__)
std::string unescape_mount_path(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 3 < s.size() &&
            s[i + 1] >= '0' && s[i + 1] <= '7' &&
            s[i + 2] >= '0' && s[i + 2] <= '7' &&
            s[i + 3] >= '0' && s[i + 3] <= '7') {
            const int v = (s[i + 1] - '0') * 64 + (s[i + 2] - '0') * 8 + (s[i + 3] - '0');
            out.push_back(static_cast<char>(v));
            i += 3;
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

bool find_mountinfo_source(const std::string &abs_path, std::string &fstype_out, std::string &source_out) {
    std::ifstream mf("/proc/self/mountinfo");
    if (!mf) return false;
    size_t best_len = 0;
    bool found = false;
    std::string line;
    while (std::getline(mf, line)) {
        const size_t sep = line.find(" - ");
        if (sep == std::string::npos) continue;
        std::istringstream left(line.substr(0, sep));
        std::string f1, f2, f3, f4, mount_point;
        if (!(left >> f1 >> f2 >> f3 >> f4 >> mount_point)) continue;
        mount_point = unescape_mount_path(mount_point);
        bool match = false;
        if (mount_point == "/") {
            match = !abs_path.empty() && abs_path[0] == '/';
        } else if (abs_path.size() >= mount_point.size() &&
                   abs_path.compare(0, mount_point.size(), mount_point) == 0 &&
                   (abs_path.size() == mount_point.size() || abs_path[mount_point.size()] == '/')) {
            match = true;
        }
        if (!match || mount_point.size() < best_len) continue;

        std::istringstream right(line.substr(sep + 3));
        std::string fstype, source;
        if (!(right >> fstype >> source)) continue;
        best_len   = mount_point.size();
        fstype_out = fstype;
        source_out = source;
        found      = true;
    }
    return found;
}
#endif

// Bounded O(1) Warm Pinned-RAM LRU Block Cache backed by a single contiguous slab.
class WarmBlockCache {
public:
    WarmBlockCache() = default;
    ~WarmBlockCache() { release(); }

    WarmBlockCache(const WarmBlockCache &)            = delete;
    WarmBlockCache &operator=(const WarmBlockCache &) = delete;

    void init(size_t block_payload_bytes, size_t max_bytes,
              void *(*alloc_fn)(size_t, void *), void (*free_fn)(void *, void *), void *ctx) {
        release();
        block_bytes_ = block_payload_bytes;
        alloc_fn_    = alloc_fn;
        free_fn_     = free_fn;
        alloc_ctx_   = ctx;
        if (block_bytes_ == 0 || max_bytes < block_bytes_) {
            n_slots_ = 0;
            return;
        }
        n_slots_ = max_bytes / block_bytes_;
        const size_t slab_bytes = n_slots_ * block_bytes_;
        if (alloc_fn_ != nullptr && free_fn_ != nullptr) {
            slab_ = static_cast<uint8_t *>(alloc_fn_(slab_bytes, alloc_ctx_));
            if (!slab_) throw std::bad_alloc();
            custom_alloc_ = true;
        } else {
            slab_ = fallback_buf_.ensure(slab_bytes);
            custom_alloc_ = false;
        }
        slots_.assign(n_slots_, Slot{});
        for (size_t i = 0; i < n_slots_; ++i) {
            slots_[i].prev = kInvalid;
            slots_[i].next = kInvalid;
        }
        free_slots_.reserve(n_slots_);
        for (size_t i = n_slots_; i > 0; --i) {
            free_slots_.push_back(static_cast<uint32_t>(i - 1u));
        }
        head_ = kInvalid;
        tail_ = kInvalid;
        used_ = 0;
        map_.reserve(n_slots_ * 2u);
    }

    void release() noexcept {
        map_.clear();
        slots_.clear();
        free_slots_.clear();
        head_    = kInvalid;
        tail_    = kInvalid;
        used_    = 0;
        n_slots_ = 0;
        if (slab_ != nullptr) {
            if (custom_alloc_ && free_fn_ != nullptr) {
                try {
                    free_fn_(slab_, alloc_ctx_);
                } catch (...) {
                }
            } else {
                fallback_buf_.release();
            }
            slab_         = nullptr;
            custom_alloc_ = false;
        }
    }

    bool enabled() const { return n_slots_ > 0 && slab_ != nullptr; }
    size_t capacity_bytes() const { return n_slots_ * block_bytes_; }
    size_t used_bytes() const { return used_ * block_bytes_; }

    bool lookup(uint32_t block_id, uint8_t *dst) {
        if (!enabled()) return false;
        auto it = map_.find(block_id);
        if (it == map_.end()) return false;
        const uint32_t idx = it->second;
        move_to_front(idx);
        std::memcpy(dst, slab_ + static_cast<size_t>(idx) * block_bytes_, block_bytes_);
        return true;
    }

    struct EvictedEntry {
        bool     evicted  = false;
        bool     dirty    = false;
        uint32_t block_id = 0;
    };

    // Update an already-cached block in place (keeps warm cache coherent on overwrites).
    void update_if_present(uint32_t block_id, const uint8_t *src, bool mark_dirty = false) {
        if (!enabled()) return;
        auto it = map_.find(block_id);
        if (it == map_.end()) return;
        const uint32_t idx = it->second;
        std::memcpy(slab_ + static_cast<size_t>(idx) * block_bytes_, src, block_bytes_);
        slots_[idx].dirty = mark_dirty;
        move_to_front(idx);
    }

    // Insert or update a block in the LRU cache. If an older block is evicted and is dirty,
    // copies its payload into `evicted_payload_out` before overwriting the slab slot.
    EvictedEntry insert_ex(uint32_t block_id, const uint8_t *src, bool mark_dirty,
                           std::vector<uint8_t> *evicted_payload_out) {
        EvictedEntry ev{};
        if (!enabled()) return ev;
        auto it = map_.find(block_id);
        if (it != map_.end()) {
            const uint32_t idx = it->second;
            std::memcpy(slab_ + static_cast<size_t>(idx) * block_bytes_, src, block_bytes_);
            if (mark_dirty) slots_[idx].dirty = true;
            move_to_front(idx);
            return ev;
        }
        uint32_t idx = kInvalid;
        if (!free_slots_.empty()) {
            idx = free_slots_.back();
            free_slots_.pop_back();
            ++used_;
        } else {
            idx         = tail_;
            ev.evicted  = true;
            ev.dirty    = slots_[idx].dirty;
            ev.block_id = slots_[idx].block_id;
            if (ev.dirty && evicted_payload_out != nullptr) {
                const uint8_t *old_ptr = slab_ + static_cast<size_t>(idx) * block_bytes_;
                evicted_payload_out->assign(old_ptr, old_ptr + block_bytes_);
            }
            unlink(idx);
            map_.erase(slots_[idx].block_id);
        }
        slots_[idx].block_id = block_id;
        slots_[idx].occupied = true;
        slots_[idx].dirty    = mark_dirty;
        std::memcpy(slab_ + static_cast<size_t>(idx) * block_bytes_, src, block_bytes_);
        push_front(idx);
        map_[block_id] = idx;
        return ev;
    }

    // Insert or update a clean block in the LRU cache. Returns true if an older block was evicted.
    bool insert(uint32_t block_id, const uint8_t *src) {
        return insert_ex(block_id, src, /*mark_dirty=*/false, nullptr).evicted;
    }

    // Collect all dirty cached blocks (sorted by block_id) and mark them clean.
    void drain_dirty(std::vector<std::pair<uint32_t, std::vector<uint8_t>>> &out) {
        if (!enabled() || map_.empty()) return;
        for (const auto &kv : map_) {
            const uint32_t idx = kv.second;
            if (!slots_[idx].dirty) continue;
            const uint8_t *ptr = slab_ + static_cast<size_t>(idx) * block_bytes_;
            out.emplace_back(kv.first, std::vector<uint8_t>(ptr, ptr + block_bytes_));
            slots_[idx].dirty = false;
        }
        std::sort(out.begin(), out.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
    }

    void invalidate_from(uint32_t min_block_id) {
        if (!enabled() || map_.empty()) return;
        for (auto it = map_.begin(); it != map_.end();) {
            if (it->first >= min_block_id) {
                const uint32_t idx = it->second;
                unlink(idx);
                slots_[idx].occupied = false;
                slots_[idx].dirty    = false;
                free_slots_.push_back(idx);
                --used_;
                it = map_.erase(it);
            } else {
                ++it;
            }
        }
    }

    void clear() {
        if (!enabled()) return;
        map_.clear();
        free_slots_.clear();
        for (size_t i = n_slots_; i > 0; --i) {
            const uint32_t idx = static_cast<uint32_t>(i - 1u);
            slots_[idx].occupied = false;
            slots_[idx].dirty    = false;
            slots_[idx].prev     = kInvalid;
            slots_[idx].next     = kInvalid;
            free_slots_.push_back(idx);
        }
        head_ = kInvalid;
        tail_ = kInvalid;
        used_ = 0;
    }

private:
    static constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
    struct Slot {
        uint32_t block_id = 0;
        uint32_t prev     = kInvalid;
        uint32_t next     = kInvalid;
        bool     occupied = false;
        bool     dirty    = false;
    };

    void unlink(uint32_t idx) {
        const uint32_t p = slots_[idx].prev;
        const uint32_t n = slots_[idx].next;
        if (p != kInvalid) {
            slots_[p].next = n;
        } else {
            head_ = n;
        }
        if (n != kInvalid) {
            slots_[n].prev = p;
        } else {
            tail_ = p;
        }
        slots_[idx].prev = kInvalid;
        slots_[idx].next = kInvalid;
    }

    void push_front(uint32_t idx) {
        slots_[idx].prev = kInvalid;
        slots_[idx].next = head_;
        if (head_ != kInvalid) {
            slots_[head_].prev = idx;
        } else {
            tail_ = idx;
        }
        head_ = idx;
    }

    void move_to_front(uint32_t idx) {
        if (idx == head_) return;
        unlink(idx);
        push_front(idx);
    }

    size_t         block_bytes_  = 0;
    size_t         n_slots_      = 0;
    size_t         used_         = 0;
    uint8_t       *slab_         = nullptr;
    bool           custom_alloc_ = false;
    void *(*alloc_fn_)(size_t, void *) = nullptr;
    void (*free_fn_)(void *, void *)   = nullptr;
    void          *alloc_ctx_    = nullptr;
    AlignedBuffer  fallback_buf_;
    std::vector<Slot>     slots_;
    std::vector<uint32_t> free_slots_;
    std::unordered_map<uint32_t, uint32_t> map_;
    uint32_t head_ = kInvalid;
    uint32_t tail_ = kInvalid;
};

}  // namespace

StorageProbeResult probe_sysfs_block_tree(const std::string &sysfs_root, const std::string &block_name) {
    StorageProbeResult out{};
    if (sysfs_root.empty() || block_name.empty()) return out;
    const std::filesystem::path root(sysfs_root);
    std::error_code ec;
    std::filesystem::path dir = root / "class" / "block" / block_name;
    if (!std::filesystem::exists(dir, ec)) {
        dir = root / "block" / block_name;
    }
    if (!std::filesystem::exists(dir, ec)) return out;
    std::unordered_set<std::string> visited;
    return inspect_sysfs_dir(root, dir, visited, 0);
}

StorageProbeResult probe_storage_device(const std::string &path) {
    StorageProbeResult out{};
    if (path.empty()) return out;

#if defined(_WIN32)
    std::filesystem::path target(path);
    std::error_code ec;
    while (!target.empty() && !std::filesystem::exists(target, ec)) {
        if (!target.has_parent_path() || target == target.parent_path()) break;
        target = target.parent_path();
    }
    const std::wstring wp = utf8_to_wide(target.empty() ? path : target.string());
    if (wp.empty()) return out;
    wchar_t mount[MAX_PATH + 1] = {};
    wchar_t vol[MAX_PATH + 1]   = {};
    if (!GetVolumePathNameW(wp.c_str(), mount, MAX_PATH)) return out;
    out.device_name = wide_to_utf8(mount);
    if (!GetVolumeNameForVolumeMountPointW(mount, vol, MAX_PATH)) return out;
    std::wstring dev(vol);
    if (!dev.empty() && dev.back() == L'\\') dev.pop_back();
    HANDLE h = CreateFileW(dev.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return out;

    STORAGE_PROPERTY_QUERY q{};
    q.PropertyId = StorageDeviceSeekPenaltyProperty;
    q.QueryType  = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR d{};
    DWORD got = 0;
    const BOOL ok = DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof(q), &d, sizeof(d), &got, nullptr);
    CloseHandle(h);
    if (!ok || got < sizeof(d)) return out;
    if (d.IncursSeekPenalty) {
        out.kind   = StorageKind::rotational;
        out.detail = "IOCTL_STORAGE_QUERY_PROPERTY DeviceSeekPenaltyProperty: IncursSeekPenalty=TRUE";
    } else {
        out.kind   = StorageKind::non_rotational;
        out.detail = "IOCTL_STORAGE_QUERY_PROPERTY DeviceSeekPenaltyProperty: IncursSeekPenalty=FALSE";
    }
    return out;
#elif defined(__linux__)
    std::filesystem::path target(path);
    std::error_code ec;
    if (!target.is_absolute()) {
        target = std::filesystem::current_path(ec) / target;
    }
    std::filesystem::path probe_path = target;
    while (!probe_path.empty() && !std::filesystem::exists(probe_path, ec)) {
        if (!probe_path.has_parent_path() || probe_path == probe_path.parent_path()) break;
        probe_path = probe_path.parent_path();
    }
    if (probe_path.empty()) return out;

    struct stat st {};
    if (::stat(probe_path.c_str(), &st) != 0) return out;
    const unsigned maj = major(st.st_dev);
    const unsigned min = minor(st.st_dev);

    char sys_dev[128];
    std::snprintf(sys_dev, sizeof(sys_dev), "/sys/dev/block/%u:%u", maj, min);
    if (std::filesystem::exists(sys_dev, ec)) {
        std::unordered_set<std::string> visited;
        StorageProbeResult sr = inspect_sysfs_dir("/sys", sys_dev, visited, 0);
        if (sr.kind != StorageKind::unknown) return sr;
    }

    // Fallback for btrfs/overlayfs/tmpfs/mountpoints where st_dev is not directly in /sys/dev/block:
    std::filesystem::path abs_probe = std::filesystem::weakly_canonical(probe_path, ec);
    if (ec) abs_probe = probe_path.lexically_normal();
    std::string fstype, source;
    if (find_mountinfo_source(abs_probe.string(), fstype, source)) {
        if (fstype == "tmpfs" || fstype == "ramfs" || fstype == "devtmpfs") {
            out.kind        = StorageKind::non_rotational;
            out.device_name = fstype;
            out.detail      = "in-memory filesystem (" + fstype + ")";
            return out;
        }
        if (source.rfind("/dev/", 0) == 0) {
            struct stat dst {};
            if (::stat(source.c_str(), &dst) == 0 && S_ISBLK(dst.st_mode)) {
                char dev_sys[128];
                std::snprintf(dev_sys, sizeof(dev_sys), "/sys/dev/block/%u:%u",
                              major(dst.st_rdev), minor(dst.st_rdev));
                if (std::filesystem::exists(dev_sys, ec)) {
                    std::unordered_set<std::string> visited;
                    StorageProbeResult sr = inspect_sysfs_dir("/sys", dev_sys, visited, 0);
                    if (sr.kind != StorageKind::unknown) return sr;
                }
            }
        }
    }
    return out;
#else
    (void)path;
    return out;
#endif
}

void require_non_rotational_storage(const std::string &path, const StorageProbeFn &probe) {
    const StorageProbeResult res = probe ? probe(path) : probe_storage_device(path);
    if (res.kind == StorageKind::rotational) {
        std::string msg = "ColdKvStore: refusing L4 KV cold spill on rotational spinning HDD path '";
        msg += path;
        msg += "'";
        if (!res.device_name.empty()) {
            msg += " (device=" + res.device_name + ")";
        }
        if (!res.detail.empty()) {
            msg += " [" + res.detail + "]";
        }
        msg += "; use an NVMe/SSD path instead";
        throw std::runtime_error(msg);
    }
}

std::vector<CoalescedRun> plan_coalesced_runs(const std::vector<uint32_t> &sorted_unique_ids,
                                              size_t block_disk_bytes,
                                              uint32_t max_gap_blocks,
                                              size_t max_span_bytes) {
    std::vector<CoalescedRun> runs;
    if (sorted_unique_ids.empty() || block_disk_bytes == 0) return runs;
    const size_t effective_span = std::max(max_span_bytes, block_disk_bytes);

    CoalescedRun cur{};
    cur.first_block = sorted_unique_ids[0];
    cur.last_block  = sorted_unique_ids[0];
    cur.gap_blocks  = 0;

    for (size_t i = 1; i < sorted_unique_ids.size(); ++i) {
        const uint32_t bid = sorted_unique_ids[i];
        if (bid <= cur.last_block) continue;
        const uint32_t gap = bid - cur.last_block - 1u;
        const uint64_t new_blocks = static_cast<uint64_t>(bid - cur.first_block) + 1ull;
        const bool within_gap  = (gap <= max_gap_blocks);
        const bool within_span = (new_blocks <= effective_span / block_disk_bytes);
        if (within_gap && within_span) {
            cur.last_block  = bid;
            cur.gap_blocks += gap;
        } else {
            runs.push_back(cur);
            cur.first_block = bid;
            cur.last_block  = bid;
            cur.gap_blocks  = 0;
        }
    }
    runs.push_back(cur);
    return runs;
}

struct ColdKvStore::Impl {
    ColdKvConfig      cfg{};
    size_t            block_payload_bytes = 0;
    size_t            block_disk_bytes    = 0;
    uint32_t          block_count         = 0;
    std::atomic<bool> direct_active{false};
    ColdKvStats       stats{};
    AlignedBuffer     bounce;
    WarmBlockCache    warm;

    // Shared lock allows concurrent foreground pread and background pwrite; unique lock serializes
    // rare O_DIRECT fallback reopen, truncate, and teardown.
    mutable std::shared_mutex io_mtx;

    // Optional async background writer state (active only when cfg.async_writer == true).
    struct PendingBatch {
        uint32_t                                    block_begin = 0;
        uint32_t                                    block_count = 0;
        std::shared_ptr<const std::vector<uint8_t>> payload;
        uint64_t                                    seq = 0;
    };
    struct InflightBlock {
        uint64_t                                    seq = 0;
        std::shared_ptr<const std::vector<uint8_t>> payload;
        size_t                                      byte_offset = 0;
    };
    mutable std::mutex                          async_mtx;
    std::condition_variable                     async_cv_work;
    std::condition_variable                     async_cv_space;
    std::deque<PendingBatch>                    async_queue;
    std::unordered_map<uint32_t, InflightBlock> inflight_blocks;
    size_t                                      async_queued_bytes     = 0;
    uint64_t                                    async_seq              = 0;
    uint64_t                                    async_inflight_batches = 0;
    uint64_t                                    async_disk_write_ops   = 0;
    uint64_t                                    async_disk_write_bytes = 0;
    uint64_t                                    async_completed_blocks = 0;
    bool                                        async_stop             = false;
    std::exception_ptr                          async_err;
    AlignedBuffer                               async_bounce;
    std::thread                                 async_thread;

#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
#else
    int fd = -1;
#endif

    void open_file() {
        require_non_rotational_storage(cfg.path, cfg.storage_probe);
#if defined(_WIN32)
        const std::wstring wp = utf8_to_wide(cfg.path);
        if (wp.empty()) throw std::runtime_error("ColdKvStore: invalid UTF-8 path: " + cfg.path);
        DWORD flags = FILE_ATTRIBUTE_NORMAL;
        if (cfg.direct_io) flags |= FILE_FLAG_NO_BUFFERING;
        handle = CreateFileW(wp.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS, flags, nullptr);
        if (handle != INVALID_HANDLE_VALUE && cfg.direct_io) {
            direct_active.store(true, std::memory_order_release);
        } else if (handle == INVALID_HANDLE_VALUE && cfg.direct_io && !cfg.require_direct_io) {
            handle = CreateFileW(wp.c_str(), GENERIC_READ | GENERIC_WRITE,
                                 FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
            direct_active.store(false, std::memory_order_release);
        }
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("ColdKvStore: CreateFileW failed for " + cfg.path);
        }
#else
        int flags = O_RDWR | O_CREAT;
#    ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#    endif
        int direct_flags = flags;
#    ifdef O_DIRECT
        if (cfg.direct_io) direct_flags |= O_DIRECT;
#    endif
        fd = ::open(cfg.path.c_str(), direct_flags, 0600);
#    ifdef O_DIRECT
        if (fd >= 0 && cfg.direct_io) {
            direct_active.store(true, std::memory_order_release);
        } else if (fd < 0 && cfg.direct_io && (errno == EINVAL || errno == EOPNOTSUPP)) {
            if (cfg.require_direct_io) {
                throw std::runtime_error("ColdKvStore: O_DIRECT required but unsupported on " + cfg.path);
            }
            fd = ::open(cfg.path.c_str(), flags, 0600);
            direct_active.store(false, std::memory_order_release);
        }
#    elif defined(__APPLE__) && defined(F_NOCACHE)
        if (fd >= 0 && cfg.direct_io) {
            if (::fcntl(fd, F_NOCACHE, 1) == 0) {
                direct_active.store(true, std::memory_order_release);
            } else if (cfg.require_direct_io) {
                ::close(fd);
                fd = -1;
                throw std::runtime_error("ColdKvStore: F_NOCACHE required but failed on " + cfg.path);
            }
        }
#    endif
        if (fd < 0) {
            throw std::runtime_error("ColdKvStore: cannot open " + cfg.path + " (" + std::strerror(errno) + ")");
        }
#endif
        stats.direct_io_active = direct_active.load(std::memory_order_acquire);
    }

    void close_file() noexcept {
        std::unique_lock<std::shared_mutex> lk(io_mtx);
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
#endif
        if (cfg.remove_on_close && !cfg.path.empty()) {
            std::remove(cfg.path.c_str());
        }
    }

    void drop_direct_io() {
        std::unique_lock<std::shared_mutex> lk(io_mtx);
        if (!direct_active.load(std::memory_order_acquire)) return;
        if (cfg.require_direct_io) {
            throw std::runtime_error("ColdKvStore: direct I/O required but refused on " + cfg.path);
        }
        direct_active.store(false, std::memory_order_release);
#if defined(_WIN32)
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
        const std::wstring wp = utf8_to_wide(cfg.path);
        handle = CreateFileW(wp.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                             FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("ColdKvStore: buffered reopen failed for " + cfg.path);
        }
#else
#    ifdef O_DIRECT
        const int fl = ::fcntl(fd, F_GETFL);
        if (fl != -1 && ::fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) {
            return;
        }
#    endif
        ::close(fd);
        int flags = O_RDWR | O_CREAT;
#    ifdef O_CLOEXEC
        flags |= O_CLOEXEC;
#    endif
        fd = ::open(cfg.path.c_str(), flags, 0600);
        if (fd < 0) {
            throw std::runtime_error("ColdKvStore: buffered reopen failed for " + cfg.path);
        }
#endif
    }

    void pwrite_aligned(uint64_t offset, const uint8_t *buf, size_t nbytes) {
        if (nbytes == 0) return;
        size_t done = 0;
        while (done < nbytes) {
            bool need_fallback = false;
            {
                std::shared_lock<std::shared_mutex> lk(io_mtx);
#if defined(_WIN32)
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 0x40000000u));
                OVERLAPPED ov{};
                const uint64_t cur = offset + done;
                ov.Offset     = static_cast<DWORD>(cur & 0xffffffffull);
                ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
                DWORD wrote = 0;
                if (!WriteFile(handle, buf + done, chunk, &wrote, &ov)) {
                    const DWORD err = GetLastError();
                    if (direct_active.load(std::memory_order_acquire) && done == 0 &&
                        (err == ERROR_INVALID_PARAMETER || err == ERROR_NOT_SUPPORTED)) {
                        need_fallback = true;
                    } else {
                        throw std::runtime_error("ColdKvStore: WriteFile failed on " + cfg.path);
                    }
                } else {
                    if (wrote == 0) throw std::runtime_error("ColdKvStore: short WriteFile on " + cfg.path);
                    done += wrote;
                }
#else
                const ssize_t w = ::pwrite(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    if (direct_active.load(std::memory_order_acquire) && done == 0 &&
                        (errno == EINVAL || errno == EOPNOTSUPP)) {
                        need_fallback = true;
                    } else {
                        throw std::runtime_error("ColdKvStore: pwrite failed on " + cfg.path + " (" + std::strerror(errno) + ")");
                    }
                } else {
                    if (w == 0) throw std::runtime_error("ColdKvStore: zero-byte pwrite on " + cfg.path);
                    done += static_cast<size_t>(w);
                }
#endif
            }
            if (need_fallback) {
                drop_direct_io();
            }
        }
    }

    void pread_aligned(uint64_t offset, uint8_t *buf, size_t nbytes) {
        if (nbytes == 0) return;
        size_t done = 0;
        while (done < nbytes) {
            bool need_fallback = false;
            {
                std::shared_lock<std::shared_mutex> lk(io_mtx);
#if defined(_WIN32)
                const DWORD chunk = static_cast<DWORD>(std::min<size_t>(nbytes - done, 0x40000000u));
                OVERLAPPED ov{};
                const uint64_t cur = offset + done;
                ov.Offset     = static_cast<DWORD>(cur & 0xffffffffull);
                ov.OffsetHigh = static_cast<DWORD>(cur >> 32);
                DWORD got = 0;
                if (!ReadFile(handle, buf + done, chunk, &got, &ov)) {
                    const DWORD err = GetLastError();
                    if (direct_active.load(std::memory_order_acquire) && done == 0 &&
                        (err == ERROR_INVALID_PARAMETER || err == ERROR_NOT_SUPPORTED)) {
                        need_fallback = true;
                    } else {
                        throw std::runtime_error("ColdKvStore: ReadFile failed on " + cfg.path);
                    }
                } else {
                    if (got == 0) throw std::runtime_error("ColdKvStore: unexpected EOF reading " + cfg.path);
                    done += got;
                }
#else
                const ssize_t r = ::pread(fd, buf + done, nbytes - done, static_cast<off_t>(offset + done));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    if (direct_active.load(std::memory_order_acquire) && done == 0 &&
                        (errno == EINVAL || errno == EOPNOTSUPP)) {
                        need_fallback = true;
                    } else {
                        throw std::runtime_error("ColdKvStore: pread failed on " + cfg.path + " (" + std::strerror(errno) + ")");
                    }
                } else {
                    if (r == 0) throw std::runtime_error("ColdKvStore: unexpected EOF reading " + cfg.path);
                    done += static_cast<size_t>(r);
                }
#endif
            }
            if (need_fallback) {
                drop_direct_io();
            }
        }
    }

    void truncate_file(uint64_t new_bytes) {
        std::unique_lock<std::shared_mutex> lk(io_mtx);
#if defined(_WIN32)
        LARGE_INTEGER li{};
        li.QuadPart = static_cast<LONGLONG>(new_bytes);
        if (!SetFilePointerEx(handle, li, nullptr, FILE_BEGIN) || !SetEndOfFile(handle)) {
            throw std::runtime_error("ColdKvStore: SetEndOfFile failed on " + cfg.path);
        }
#else
        while (::ftruncate(fd, static_cast<off_t>(new_bytes)) != 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("ColdKvStore: ftruncate failed on " + cfg.path + " (" + std::strerror(errno) + ")");
        }
#endif
    }

    void write_run_sync(AlignedBuffer &scratch, uint32_t block_begin, uint32_t n, const uint8_t *src,
                        uint64_t &ops_out, uint64_t &bytes_out) {
        const size_t disk_bytes = static_cast<size_t>(n) * block_disk_bytes;
        uint8_t *buf            = scratch.ensure(disk_bytes);
        const size_t tail_pad   = block_disk_bytes - block_payload_bytes;
        for (uint32_t i = 0; i < n; ++i) {
            const uint8_t *in_blk = src + static_cast<size_t>(i) * block_payload_bytes;
            uint8_t *out_blk      = buf + static_cast<size_t>(i) * block_disk_bytes;
            std::memcpy(out_blk, in_blk, block_payload_bytes);
            if (tail_pad > 0) {
                std::memset(out_blk + block_payload_bytes, 0, tail_pad);
            }
        }
        const uint64_t off = static_cast<uint64_t>(block_begin) * block_disk_bytes;
        pwrite_aligned(off, buf, disk_bytes);
        ++ops_out;
        bytes_out += disk_bytes;
    }

    void start_async_writer() {
        if (!cfg.async_writer) return;
        async_thread = std::thread([this]() { async_worker_loop(); });
    }

    void async_worker_loop() {
        for (;;) {
            PendingBatch job{};
            {
                std::unique_lock<std::mutex> lk(async_mtx);
                async_cv_work.wait(lk, [&]() { return !async_queue.empty() || async_stop; });
                if (async_queue.empty() && async_stop) break;
                job = std::move(async_queue.front());
                async_queue.pop_front();
            }

            std::exception_ptr err;
            uint64_t ops_delta   = 0;
            uint64_t bytes_delta = 0;
            try {
                write_run_sync(async_bounce, job.block_begin, job.block_count, job.payload->data(),
                               ops_delta, bytes_delta);
            } catch (...) {
                err = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lk(async_mtx);
                if (err && !async_err) async_err = err;
                for (uint32_t i = 0; i < job.block_count; ++i) {
                    auto it = inflight_blocks.find(job.block_begin + i);
                    if (it != inflight_blocks.end() && it->second.seq == job.seq) {
                        inflight_blocks.erase(it);
                    }
                }
                const size_t pbytes = job.payload ? job.payload->size() : 0u;
                async_queued_bytes = (async_queued_bytes >= pbytes) ? (async_queued_bytes - pbytes) : 0u;
                if (async_inflight_batches > 0u) --async_inflight_batches;
                async_disk_write_ops   += ops_delta;
                async_disk_write_bytes += bytes_delta;
                if (!err) async_completed_blocks += job.block_count;
            }
            async_cv_space.notify_all();
        }
    }

    void rethrow_async_error_if_any() {
        if (!cfg.async_writer) return;
        std::exception_ptr err;
        {
            std::lock_guard<std::mutex> lk(async_mtx);
            err = async_err;
        }
        if (err) std::rethrow_exception(err);
    }

    bool lookup_inflight(uint32_t block_id, uint8_t *dst) {
        if (!cfg.async_writer) return false;
        std::shared_ptr<const std::vector<uint8_t>> payload;
        size_t byte_off = 0;
        {
            std::lock_guard<std::mutex> lk(async_mtx);
            auto it = inflight_blocks.find(block_id);
            if (it == inflight_blocks.end()) return false;
            payload  = it->second.payload;
            byte_off = it->second.byte_offset;
        }
        std::memcpy(dst, payload->data() + byte_off, block_payload_bytes);
        return true;
    }

    void submit_disk_write_run(uint32_t block_begin, uint32_t n_blocks, const uint8_t *src) {
        if (n_blocks == 0u) return;
        const size_t   max_chunk_bytes = std::max(cfg.max_coalesce_span_bytes, block_disk_bytes);
        const uint32_t max_chunk_blks  = static_cast<uint32_t>(std::max<size_t>(1u, max_chunk_bytes / block_disk_bytes));
        const size_t   queue_cap       = std::max(cfg.async_queue_max_bytes, block_payload_bytes);

        uint32_t done = 0;
        while (done < n_blocks) {
            const uint32_t n     = std::min<uint32_t>(n_blocks - done, max_chunk_blks);
            const uint8_t *chunk = src + static_cast<size_t>(done) * block_payload_bytes;
            if (!cfg.async_writer) {
                write_run_sync(bounce, block_begin + done, n, chunk,
                               stats.disk_write_ops, stats.disk_write_bytes);
            } else {
                const size_t pbytes = static_cast<size_t>(n) * block_payload_bytes;
                auto buf = std::make_shared<std::vector<uint8_t>>(chunk, chunk + pbytes);
                {
                    std::unique_lock<std::mutex> lk(async_mtx);
                    async_cv_space.wait(lk, [&]() {
                        return async_err != nullptr || async_queued_bytes == 0u ||
                               (async_queued_bytes + pbytes <= queue_cap);
                    });
                    if (async_err) std::rethrow_exception(async_err);
                    const uint64_t seq = ++async_seq;
                    for (uint32_t i = 0; i < n; ++i) {
                        inflight_blocks[block_begin + done + i] =
                            InflightBlock{seq, buf, static_cast<size_t>(i) * block_payload_bytes};
                    }
                    async_queue.push_back(PendingBatch{block_begin + done, n, std::move(buf), seq});
                    async_queued_bytes += pbytes;
                    ++async_inflight_batches;
                }
                stats.async_writes_queued += n;
                async_cv_work.notify_one();
            }
            done += n;
        }
    }

    void flush_dirty_blocks_vec(std::vector<std::pair<uint32_t, std::vector<uint8_t>>> &dirty) {
        if (dirty.empty()) return;
        if (dirty.size() > 1u) {
            std::sort(dirty.begin(), dirty.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });
        }
        stats.write_back_flushes += dirty.size();

        size_t i = 0;
        std::vector<uint8_t> packed;
        while (i < dirty.size()) {
            const uint32_t run_begin = dirty[i].first;
            size_t j = i + 1u;
            while (j < dirty.size() && dirty[j].first == run_begin + static_cast<uint32_t>(j - i)) {
                ++j;
            }
            const uint32_t run_len = static_cast<uint32_t>(j - i);
            if (run_len == 1u) {
                submit_disk_write_run(run_begin, 1u, dirty[i].second.data());
            } else {
                packed.resize(static_cast<size_t>(run_len) * block_payload_bytes);
                for (uint32_t k = 0; k < run_len; ++k) {
                    std::memcpy(packed.data() + static_cast<size_t>(k) * block_payload_bytes,
                                dirty[i + k].second.data(), block_payload_bytes);
                }
                submit_disk_write_run(run_begin, run_len, packed.data());
            }
            i = j;
        }
    }

    void flush_warm_dirty() {
        if (!cfg.write_back || !warm.enabled()) return;
        std::vector<std::pair<uint32_t, std::vector<uint8_t>>> dirty;
        warm.drain_dirty(dirty);
        if (!dirty.empty()) {
            flush_dirty_blocks_vec(dirty);
        }
    }

    void drain_async_writer(uint32_t discard_from_block = std::numeric_limits<uint32_t>::max()) {
        if (!cfg.async_writer) return;
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lk(async_mtx);
            if (discard_from_block != std::numeric_limits<uint32_t>::max()) {
                for (auto it = async_queue.begin(); it != async_queue.end();) {
                    if (it->block_begin >= discard_from_block) {
                        for (uint32_t i = 0; i < it->block_count; ++i) {
                            auto mi = inflight_blocks.find(it->block_begin + i);
                            if (mi != inflight_blocks.end() && mi->second.seq == it->seq) {
                                inflight_blocks.erase(mi);
                            }
                        }
                        const size_t pbytes = it->payload ? it->payload->size() : 0u;
                        async_queued_bytes  = (async_queued_bytes >= pbytes) ? (async_queued_bytes - pbytes) : 0u;
                        if (async_inflight_batches > 0u) --async_inflight_batches;
                        it = async_queue.erase(it);
                    } else {
                        ++it;
                    }
                }
            }
            async_cv_space.wait(lk, [&]() { return async_queue.empty() && async_inflight_batches == 0u; });
            err = async_err;
        }
        if (err) std::rethrow_exception(err);
    }

    ~Impl() {
        if (cfg.write_back && !cfg.remove_on_close) {
            try {
                flush_warm_dirty();
            } catch (...) {
            }
        }
        if (async_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(async_mtx);
                if (cfg.remove_on_close) {
                    async_queue.clear();
                    inflight_blocks.clear();
                    async_queued_bytes = 0u;
                }
                async_stop = true;
            }
            async_cv_work.notify_all();
            async_thread.join();
        }
        warm.release();
        close_file();
    }
};

ColdKvStore::ColdKvStore(const ColdKvConfig &cfg) : p_(std::make_unique<Impl>()) {
    if (cfg.path.empty()) throw std::runtime_error("ColdKvStore: empty path");
    if (cfg.row_bytes == 0) throw std::runtime_error("ColdKvStore: row_bytes must be > 0");
    if (cfg.block_rows == 0) throw std::runtime_error("ColdKvStore: block_rows must be > 0");
    if (cfg.row_bytes > std::numeric_limits<size_t>::max() / cfg.block_rows) {
        throw std::runtime_error("ColdKvStore: block_payload_bytes overflow");
    }

    p_->cfg                 = cfg;
    p_->block_payload_bytes = cfg.row_bytes * static_cast<size_t>(cfg.block_rows);
    p_->block_disk_bytes    = align_up_sector(p_->block_payload_bytes);
    p_->open_file();
    p_->warm.init(p_->block_payload_bytes, cfg.warm_cache_bytes,
                  cfg.alloc_warm, cfg.free_warm, cfg.alloc_ctx);
    p_->stats.warm_bytes_cap  = p_->warm.capacity_bytes();
    p_->stats.warm_bytes_used = p_->warm.used_bytes();
    p_->start_async_writer();
}

ColdKvStore::~ColdKvStore() = default;
ColdKvStore::ColdKvStore(ColdKvStore &&) noexcept = default;
ColdKvStore &ColdKvStore::operator=(ColdKvStore &&) noexcept = default;

void ColdKvStore::write_blocks(uint32_t block_begin, uint32_t block_count, const uint8_t *src) {
    if (block_count == 0) return;
    if (!src) throw std::runtime_error("ColdKvStore: null write source");
    p_->rethrow_async_error_if_any();

    if (p_->cfg.write_back && p_->warm.enabled()) {
        std::vector<std::pair<uint32_t, std::vector<uint8_t>>> evicted_dirty;
        for (uint32_t i = 0; i < block_count; ++i) {
            const uint8_t *in_blk = src + static_cast<size_t>(i) * p_->block_payload_bytes;
            std::vector<uint8_t> ev_buf;
            const auto ev = p_->warm.insert_ex(block_begin + i, in_blk, /*mark_dirty=*/true, &ev_buf);
            ++p_->stats.write_back_absorbs;
            ++p_->stats.blocks_written;
            if (ev.evicted) ++p_->stats.warm_evictions;
            if (ev.dirty) evicted_dirty.emplace_back(ev.block_id, std::move(ev_buf));
        }
        if (!evicted_dirty.empty()) {
            p_->flush_dirty_blocks_vec(evicted_dirty);
        }
    } else {
        for (uint32_t i = 0; i < block_count; ++i) {
            const uint8_t *in_blk = src + static_cast<size_t>(i) * p_->block_payload_bytes;
            p_->warm.update_if_present(block_begin + i, in_blk, /*mark_dirty=*/false);
        }
        p_->submit_disk_write_run(block_begin, block_count, src);
        p_->stats.blocks_written += block_count;
    }

    const uint32_t end_blk = block_begin + block_count;
    if (end_blk > p_->block_count) p_->block_count = end_blk;
    p_->stats.warm_bytes_used = p_->warm.used_bytes();
}

void ColdKvStore::read_blocks(const uint32_t *block_ids, uint32_t count, uint8_t *dst) {
    if (count == 0) return;
    if (!block_ids || !dst) throw std::runtime_error("ColdKvStore: null read arguments");
    p_->rethrow_async_error_if_any();

    // 1. Check Warm LRU cache first, then pending async write queue, and deduplicate disk misses.
    std::unordered_map<uint32_t, std::vector<uint32_t>> miss_slots;
    std::vector<uint32_t> miss_ids;
    miss_ids.reserve(count);

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t bid = block_ids[i];
        if (bid >= p_->block_count) {
            throw std::runtime_error("ColdKvStore: block_id " + std::to_string(bid) +
                                     " out of range (block_count=" + std::to_string(p_->block_count) + ")");
        }
        uint8_t *slot_dst = dst + static_cast<size_t>(i) * p_->block_payload_bytes;
        if (p_->warm.lookup(bid, slot_dst)) {
            ++p_->stats.warm_hits;
            ++p_->stats.blocks_read;
        } else if (p_->lookup_inflight(bid, slot_dst)) {
            ++p_->stats.inflight_read_hits;
            ++p_->stats.blocks_read;
        } else {
            ++p_->stats.warm_misses;
            auto &vec = miss_slots[bid];
            if (vec.empty()) miss_ids.push_back(bid);
            vec.push_back(i);
        }
    }

    if (miss_ids.empty()) {
        p_->stats.warm_bytes_used = p_->warm.used_bytes();
        return;
    }

    // 2. Sort unique misses and coalesce into gap-bridged sector-aligned runs.
    std::sort(miss_ids.begin(), miss_ids.end());
    const std::vector<CoalescedRun> runs = plan_coalesced_runs(
        miss_ids, p_->block_disk_bytes, p_->cfg.max_coalesce_gap_blocks, p_->cfg.max_coalesce_span_bytes);

    // 3. Execute one sector-aligned direct-I/O read per coalesced run and scatter payloads.
    std::vector<std::pair<uint32_t, std::vector<uint8_t>>> evicted_dirty;
    size_t miss_cursor = 0;
    for (const CoalescedRun &run : runs) {
        const uint32_t run_blks   = run.last_block - run.first_block + 1u;
        const size_t   run_bytes  = static_cast<size_t>(run_blks) * p_->block_disk_bytes;
        const uint64_t run_offset = static_cast<uint64_t>(run.first_block) * p_->block_disk_bytes;
        uint8_t *buf = p_->bounce.ensure(run_bytes);

        p_->pread_aligned(run_offset, buf, run_bytes);
        ++p_->stats.disk_read_ops;
        p_->stats.disk_read_bytes      += run_bytes;
        ++p_->stats.coalesced_runs;
        p_->stats.coalesced_gap_blocks += run.gap_blocks;

        while (miss_cursor < miss_ids.size() && miss_ids[miss_cursor] <= run.last_block) {
            const uint32_t bid = miss_ids[miss_cursor++];
            const uint8_t *blk_src = buf + static_cast<size_t>(bid - run.first_block) * p_->block_disk_bytes;
            const auto &out_indices = miss_slots[bid];
            for (uint32_t out_i : out_indices) {
                std::memcpy(dst + static_cast<size_t>(out_i) * p_->block_payload_bytes,
                            blk_src, p_->block_payload_bytes);
                ++p_->stats.blocks_read;
            }
            std::vector<uint8_t> ev_buf;
            const auto ev = p_->warm.insert_ex(bid, blk_src, /*mark_dirty=*/false,
                                               p_->cfg.write_back ? &ev_buf : nullptr);
            if (ev.evicted) ++p_->stats.warm_evictions;
            if (ev.dirty) evicted_dirty.emplace_back(ev.block_id, std::move(ev_buf));
        }
    }
    if (!evicted_dirty.empty()) {
        p_->flush_dirty_blocks_vec(evicted_dirty);
    }

    p_->stats.warm_bytes_used = p_->warm.used_bytes();
}

void ColdKvStore::truncate_blocks(uint32_t new_block_count) {
    if (new_block_count > p_->block_count) {
        throw std::runtime_error("ColdKvStore: truncate target exceeds block_count");
    }
    p_->warm.invalidate_from(new_block_count);
    p_->drain_async_writer(new_block_count);
    p_->block_count = new_block_count;
    p_->truncate_file(static_cast<uint64_t>(new_block_count) * p_->block_disk_bytes);
    p_->stats.warm_bytes_used = p_->warm.used_bytes();
}

void ColdKvStore::clear_warm_cache() {
    p_->flush_warm_dirty();
    p_->warm.clear();
    p_->stats.warm_bytes_used = 0;
}

void ColdKvStore::flush() {
    p_->flush_warm_dirty();
    p_->drain_async_writer();
    p_->stats.warm_bytes_used = p_->warm.used_bytes();
}

const std::string &ColdKvStore::path() const { return p_->cfg.path; }
size_t             ColdKvStore::row_bytes() const { return p_->cfg.row_bytes; }
uint32_t           ColdKvStore::block_rows() const { return p_->cfg.block_rows; }
size_t             ColdKvStore::block_payload_bytes() const { return p_->block_payload_bytes; }
size_t             ColdKvStore::block_disk_bytes() const { return p_->block_disk_bytes; }
uint32_t           ColdKvStore::block_count() const { return p_->block_count; }
bool               ColdKvStore::is_direct_io() const { return p_->direct_active.load(std::memory_order_acquire); }
ColdKvStats        ColdKvStore::stats() const {
    ColdKvStats out = p_->stats;
    out.direct_io_active = p_->direct_active.load(std::memory_order_acquire);
    if (p_->cfg.async_writer) {
        std::lock_guard<std::mutex> lk(p_->async_mtx);
        out.disk_write_ops         += p_->async_disk_write_ops;
        out.disk_write_bytes       += p_->async_disk_write_bytes;
        out.async_writes_completed  = p_->async_completed_blocks;
    }
    return out;
}

void direct_write_file_bytes(const std::string &path, const uint8_t *src, size_t nbytes,
                             bool direct_io, bool *used_direct_out,
                             const StorageProbeFn &probe) {
    require_non_rotational_storage(path, probe);
    if (nbytes == 0) {
        if (used_direct_out) *used_direct_out = false;
        return;
    }
    if (!src) throw std::runtime_error("direct_write_file_bytes: null source");

    ColdKvConfig cfg{};
    cfg.path          = path;
    cfg.row_bytes     = nbytes;
    cfg.block_rows    = 1u;
    cfg.direct_io     = direct_io;
    cfg.storage_probe = probe;

    ColdKvStore store(cfg);
    store.write_blocks(0u, 1u, src);
    if (used_direct_out) *used_direct_out = store.is_direct_io();
}

void direct_read_file_bytes(const std::string &path, uint8_t *dst, size_t nbytes,
                            bool direct_io, bool *used_direct_out,
                            const StorageProbeFn &probe) {
    require_non_rotational_storage(path, probe);
    if (nbytes == 0) {
        if (used_direct_out) *used_direct_out = false;
        return;
    }
    if (!dst) throw std::runtime_error("direct_read_file_bytes: null destination");

    // Open existing sector-aligned file via ColdKvStore logic with 1 block of nbytes.
    AlignedBuffer bounce;
    const size_t disk_bytes = align_up_sector(nbytes);
    uint8_t *buf = bounce.ensure(disk_bytes);

    bool direct_active = false;
#if defined(_WIN32)
    const std::wstring wp = utf8_to_wide(path);
    if (wp.empty()) throw std::runtime_error("direct_read_file_bytes: invalid path: " + path);
    DWORD flags = FILE_ATTRIBUTE_NORMAL;
    if (direct_io) flags |= FILE_FLAG_NO_BUFFERING;
    HANDLE h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_EXISTING, flags, nullptr);
    if (h != INVALID_HANDLE_VALUE && direct_io) {
        direct_active = true;
    } else if (h == INVALID_HANDLE_VALUE && direct_io) {
        h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        direct_active = false;
    }
    if (h == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("direct_read_file_bytes: cannot open " + path);
    }
    size_t done = 0;
    while (done < disk_bytes) {
        const DWORD chunk = static_cast<DWORD>(std::min<size_t>(disk_bytes - done, 0x40000000u));
        OVERLAPPED ov{};
        ov.Offset     = static_cast<DWORD>(done & 0xffffffffull);
        ov.OffsetHigh = static_cast<DWORD>(static_cast<uint64_t>(done) >> 32);
        DWORD got = 0;
        if (!ReadFile(h, buf + done, chunk, &got, &ov)) {
            const DWORD err = GetLastError();
            if (direct_active && done == 0 && (err == ERROR_INVALID_PARAMETER || err == ERROR_NOT_SUPPORTED)) {
                CloseHandle(h);
                direct_active = false;
                h = CreateFileW(wp.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (h == INVALID_HANDLE_VALUE) {
                    throw std::runtime_error("direct_read_file_bytes: buffered reopen failed for " + path);
                }
                continue;
            }
            CloseHandle(h);
            throw std::runtime_error("direct_read_file_bytes: ReadFile failed for " + path);
        }
        if (got == 0) break;
        done += got;
    }
    CloseHandle(h);
    if (done < nbytes) {
        throw std::runtime_error("direct_read_file_bytes: short read from " + path);
    }
#else
    int flags = O_RDONLY;
#    ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#    endif
    int direct_flags = flags;
#    ifdef O_DIRECT
    if (direct_io) direct_flags |= O_DIRECT;
#    endif
    int fd = ::open(path.c_str(), direct_flags);
#    ifdef O_DIRECT
    if (fd >= 0 && direct_io) {
        direct_active = true;
    } else if (fd < 0 && direct_io && (errno == EINVAL || errno == EOPNOTSUPP)) {
        fd = ::open(path.c_str(), flags);
        direct_active = false;
    }
#    elif defined(__APPLE__) && defined(F_NOCACHE)
    if (fd >= 0 && direct_io && ::fcntl(fd, F_NOCACHE, 1) == 0) {
        direct_active = true;
    }
#    endif
    if (fd < 0) {
        throw std::runtime_error("direct_read_file_bytes: cannot open " + path + " (" + std::strerror(errno) + ")");
    }
    size_t done = 0;
    while (done < disk_bytes) {
        const ssize_t r = ::pread(fd, buf + done, disk_bytes - done, static_cast<off_t>(done));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (direct_active && done == 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
                ::close(fd);
                direct_active = false;
                fd = ::open(path.c_str(), flags);
                if (fd < 0) throw std::runtime_error("direct_read_file_bytes: buffered reopen failed for " + path);
                continue;
            }
            ::close(fd);
            throw std::runtime_error("direct_read_file_bytes: pread failed for " + path);
        }
        if (r == 0) break;
        done += static_cast<size_t>(r);
    }
    ::close(fd);
    if (done < nbytes) {
        throw std::runtime_error("direct_read_file_bytes: short read from " + path);
    }
#endif
    std::memcpy(dst, buf, nbytes);
    if (used_direct_out) *used_direct_out = direct_active;
}

}  // namespace maya::kv
