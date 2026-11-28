#include "../src/ik2/ik2_session_disk.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

struct Scratch {
    fs::path path = fs::temp_directory_path() / ("ik2-session-disk-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

int main() try {
    using ik2::SessionDisk;
    Scratch scratch;
    constexpr uint64_t budget = 5 << 20;
    const std::vector<int> a = {10, 20, 30}, b = {10, 50, 60}, c = {70, 80, 90};
    const std::vector<int> more_a = {10, 20, 30, 99};
    const std::vector<uint64_t> image = {0, 123};
    const auto cache_dir = scratch.path / "cache";
    const auto state_file = scratch.path / "model";
    check(ik2::session_disk_budget(nullptr) == 0 && ik2::session_disk_budget("0") == 0 &&
          ik2::session_disk_budget("0.25") == (256ull << 20), "parse disk budget");
    fs::create_directories(scratch.path);
    std::ofstream(state_file) << "old model";
    const auto mtime = fs::last_write_time(state_file);
    uint64_t old_key = 1, new_key = 1;
    check(SessionDisk::identify_model_file(state_file, old_key), "identify model file");
    std::ofstream(state_file, std::ios::trunc) << "new model";
    fs::last_write_time(state_file, mtime);
    check(SessionDisk::identify_model_file(state_file, new_key) && old_key != new_key,
          "model change time detects an edit with identical size and mtime");
    std::vector<uint8_t> state(2 << 20, 42);
    const auto n = SessionDisk::chunk_bytes;
    auto save = [&](SessionDisk::Transfer& x) {
        return x.write(state.data(), n) && x.write(state.data() + n, n);
    };
    std::vector<uint8_t> restored(state.size());
    auto load = [&](SessionDisk::Transfer& x) {
        return x.bytes(restored.data(), n) && x.bytes(restored.data() + n, n);
    };
    {
        SessionDisk disk, concurrent;
        check(disk.start(cache_dir, 1, budget, 1, 32), "open session cache");
        check(!concurrent.start(cache_dir, 2, budget, 1, 32), "block concurrent writer with another key");
        check(disk.put(a, image, 3, state.size(), disk.end(), save), "save A");
        check(disk.put(b, {}, 3, state.size(), disk.end(), save), "save B");
        check(disk.find(more_a, {}, 0, 3) == disk.end(), "different image must miss");
        const auto hit = disk.find(more_a, image, 0, 3);
        check(hit != disk.end(), "find A by prefix");
        check(disk.take(hit, more_a, image, state.size(), load) && restored == state, "restore exact A bytes");
        check(!disk.put(c, {}, 3, budget, disk.end(), save) && disk.count() == 2, "oversized write leaves entries alone");
        check(!disk.put(c, {}, 3, state.size(), disk.end(), [](auto&) { return false; }) && disk.count() == 2,
              "failed write leaves entries alone");
        check(disk.put(c, {}, 3, state.size(), disk.end(), save), "save C under pressure");
        check(disk.find(b, {}, 0, 3) == disk.end(), "evict least recently used B");
        check(disk.count() == 2, "completed files fit budget");
    }
    {
        SessionDisk disk;
        std::ofstream(cache_dir / "maya-ik2" / ".tmp") << "interrupted write";
        check(disk.start(cache_dir, 1, budget, 1, 32) && disk.count() == 2, "reopen completed snapshots");
        check(!fs::exists(cache_dir / "maya-ik2" / ".tmp"), "discard interrupted write");
        auto hit = disk.find(more_a, image, 0, 3);
        check(hit != disk.end(), "find A after reopen");
        check(disk.take(hit, more_a, image, state.size(), load) && restored == state, "restore A after reopen");
        {
            std::fstream file(hit->path, std::ios::in | std::ios::out | std::ios::binary);
            file.seekp(-16, std::ios::end);
            file.put(0);
        }
        check(!disk.take(hit, more_a, image, state.size(), load), "reject corrupted state");
        check(disk.find(more_a, image, 0, 3) == disk.end(), "discard corrupted entry");
    }
    {
        SessionDisk disk;
        check(disk.start(cache_dir, 2, budget, 1, 32) && disk.count() == 0, "isolate model identity");
        check(disk.find(c, {}, 0, 3) == disk.end(), "refuse another model's token prefix");
        check(disk.put(a, {}, 3, state.size(), disk.end(), save), "write a different model's state");
        check(disk.put(b, {}, 3, state.size(), disk.end(), save), "older model files share the byte budget");
    }
    {
        SessionDisk disk;
        check(disk.start(cache_dir, 1, budget, 1, 32) && disk.count() == 0, "older incompatible file was evicted");
    }
    std::puts("Inkling disk session storage checks passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Inkling disk session storage test: %s\n", e.what());
    return 1;
}
