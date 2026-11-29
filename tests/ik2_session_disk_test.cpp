#include "../src/ik2/ik2_session_disk.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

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

struct Payload {
    std::vector<uint8_t> rolling;
    std::vector<uint8_t> kv;
    int bytes_per_token;
    std::vector<std::pair<int, int>> kv_ranges;

    Payload(size_t rolling_size, const std::vector<int>& ids, int per_token, uint8_t seed)
        : rolling(rolling_size), kv(ids.size() * static_cast<size_t>(per_token)), bytes_per_token(per_token) {
        for (size_t i = 0; i < rolling.size(); ++i)
            rolling[i] = static_cast<uint8_t>(seed + i * 17);
        for (size_t token = 0; token < ids.size(); ++token)
            for (int byte = 0; byte < bytes_per_token; ++byte)
                kv[token * bytes_per_token + byte] = static_cast<uint8_t>(ids[token] * 13 + byte * 29);
    }

    template <class Transfer>
    bool transfer_rolling(Transfer& io) {
        const size_t first = std::min<size_t>(rolling.size(), 17);
        return io.bytes(rolling.data(), first) && io.bytes(rolling.data() + first, rolling.size() - first);
    }

    bool transfer_kv(ik2::SessionDisk::Transfer& io, int begin, int end) {
        kv_ranges.emplace_back(begin, end);
        if (begin < 0 || end < begin || static_cast<size_t>(end) * bytes_per_token > kv.size()) return false;
        const size_t offset = static_cast<size_t>(begin) * bytes_per_token;
        const size_t bytes = static_cast<size_t>(end - begin) * bytes_per_token;
        return io.bytes(kv.data() + offset, bytes);
    }
};

static uint64_t size_on_disk(const fs::path& path) {
    std::error_code ec;
    const auto result = fs::file_size(path, ec);
    if (ec) throw std::runtime_error("could not get session cache file size");
    return result;
}

static ik2::SessionDisk::Save put(ik2::SessionDisk& disk, const std::vector<int>& ids,
                                  const std::vector<uint64_t>& sig, int pos, Payload& payload,
                                  ik2::SessionDisk::Iterator keep) {
    return disk.put(ids, sig, pos, payload.rolling.size(), payload.bytes_per_token, keep,
                    [&](auto& io) { return payload.transfer_rolling(io); },
                    [&](auto& io, int begin, int end) { return payload.transfer_kv(io, begin, end); });
}

static bool take(ik2::SessionDisk& disk, ik2::SessionDisk::Iterator entry,
                 const std::vector<int>& ids, const std::vector<uint64_t>& sig, Payload& payload) {
    return disk.take(entry, ids, sig, payload.rolling.size(), payload.bytes_per_token,
                     [&](auto& io) { return payload.transfer_rolling(io); },
                     [&](auto& io, int begin, int end) { return payload.transfer_kv(io, begin, end); });
}

static void flip_last_byte(const fs::path& path) {
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    if (!file) throw std::runtime_error("open file to corrupt");
    file.seekg(-1, std::ios::end);
    char value = 0;
    file.get(value);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(value ^ 0x5a));
}

int main() try {
    using ik2::SessionDisk;
    using std::chrono::hours;
    Scratch scratch;
    constexpr uint64_t budget = 9 << 20;
    constexpr int kv_bytes_per_token = 64;
    constexpr size_t rolling_bytes = 2 << 20;
    const std::vector<int> a = {10, 20, 30, 40, 50};
    const std::vector<int> extended_a = {10, 20, 30, 40, 99};
    const std::vector<int> a_checkpoint = {10, 20, 30, 40};
    const std::vector<int> branch = {10, 20, 30, 77, 88};
    const std::vector<uint64_t> sig_a = {101, 202, 303, 404, 505};
    const std::vector<uint64_t> sig_extended = {101, 202, 303, 404, 909};
    const std::vector<uint64_t> sig_branch = {101, 202, 303, 707, 808};
    const auto cache_dir = scratch.path / "cache";
    const auto state_file = scratch.path / "model";
    check(ik2::session_disk_budget(nullptr) == 0 && ik2::session_disk_budget("0") == 0 &&
          ik2::session_disk_budget("0.25") == (256ull << 20), "parse disk budget");
    check(ik2::session_disk_ttl(nullptr) == hours(0) && ik2::session_disk_ttl("0") == hours(0) &&
          ik2::session_disk_ttl("48") == hours(48) && ik2::session_disk_ttl("96") == hours(96) &&
          ik2::session_disk_ttl("48.5") == hours(0), "parse disk cache expiry");
    fs::create_directories(scratch.path);
    std::ofstream(state_file) << "old model";
    const auto mtime = fs::last_write_time(state_file);
    uint64_t old_key = 1, new_key = 1;
    check(SessionDisk::identify_model_file(state_file, old_key), "identify model file");
    std::ofstream(state_file, std::ios::trunc) << "new model";
    fs::last_write_time(state_file, mtime);
    check(SessionDisk::identify_model_file(state_file, new_key) && old_key != new_key,
          "model change time detects an edit with identical size and mtime");

    Payload a3(rolling_bytes, {a[0], a[1], a[2]}, kv_bytes_per_token, 4);
    Payload a4(rolling_bytes, a_checkpoint, kv_bytes_per_token, 4);
    a4.rolling[SessionDisk::rolling_block_bytes] ^= 1;
    Payload b5(rolling_bytes, branch, kv_bytes_per_token, 11);
    const auto disk_dir = cache_dir / "maya-ik2";
    uint64_t branch_committed_size = 0;
    fs::create_directories(scratch.path);
    {
        SessionDisk disk, concurrent;
        check(disk.start(cache_dir, 1, budget, 1, 32), "open session cache");
        check(!concurrent.start(cache_dir, 2, budget, 1, 32), "block concurrent writer with another key");

        const auto first = put(disk, a, sig_a, 3, a3, disk.end());
        check(first.ok && first.reused == 0, "save first line without a reused prefix");
        auto hit = disk.find(a, sig_a, 0, 3);
        check(hit != disk.end(), "find saved line");
        const auto base_manifest = hit->path;
        auto base_log = base_manifest;
        base_log.replace_extension(".kv");
        const uint64_t first_log_size = size_on_disk(base_log);
        check(first.rolling_written == rolling_bytes &&
              first.written == size_on_disk(base_manifest) + first_log_size + rolling_bytes,
              "initial logical write counts all three cache files");

        a4.kv_ranges.clear();
        const auto extension = put(disk, extended_a, sig_extended, 4, a4, disk.end());
        check(extension.ok && extension.reused == 3, "extend a line using its three-token KV prefix");
        check(hit->path == base_manifest, "same-line extension keeps the manifest path");
        const uint64_t extended_log_size = size_on_disk(base_log);
        const uint64_t appended_bytes = extended_log_size - first_log_size;
        check(appended_bytes >= kv_bytes_per_token && appended_bytes < first_log_size,
              "line extension appends only the new KV record");
        check(extension.rolling_written == SessionDisk::rolling_block_bytes &&
              extension.written == size_on_disk(base_manifest) + appended_bytes + extension.rolling_written,
              "extension writes exactly one modified rolling block");
        check(std::find(a4.kv_ranges.begin(), a4.kv_ranges.end(), std::make_pair(3, 4)) != a4.kv_ranges.end(),
              "line extension transfers only the new token range");
        a4.kv_ranges.clear();
        const auto duplicate = put(disk, extended_a, sig_extended, 4, a4, disk.end());
        check(duplicate.ok && duplicate.written == 0 && a4.kv_ranges.empty() &&
              size_on_disk(base_log) == extended_log_size, "identical checkpoint appends no bytes");

        Payload restored_a4(rolling_bytes, a_checkpoint, kv_bytes_per_token, 0);
        auto exact = disk.find(extended_a, sig_extended, 0, 4);
        check(exact != disk.end() && take(disk, exact, extended_a, sig_extended, restored_a4),
              "restore an extended line");
        check(restored_a4.rolling == a4.rolling && restored_a4.kv == a4.kv,
              "restored rolling state and all KV tokens match");

        const auto branch_save = put(disk, branch, sig_branch, 5, b5, exact);
        check(branch_save.ok && branch_save.reused == 0, "branch without a matching rolling snapshot starts a new KV log");
        auto branch_entry = disk.find(branch, sig_branch, 0, 5);
        check(branch_entry != disk.end() && branch_entry->path != base_manifest,
              "divergent branch gets its own manifest and KV log");
        check(fs::exists(base_manifest) && fs::exists(base_log), "branch leaves its source line intact");
        check(std::find(b5.kv_ranges.begin(), b5.kv_ranges.end(), std::make_pair(0, 5)) != b5.kv_ranges.end(),
              "branch writes its KV range from the beginning");
        Payload restored_branch(rolling_bytes, branch, kv_bytes_per_token, 0);
        check(take(disk, branch_entry, branch, sig_branch, restored_branch), "restore branched line");
        check(restored_branch.rolling == b5.rolling && restored_branch.kv == b5.kv,
              "branched restore includes shared prefix and divergent suffix");

        Payload failed_extension(rolling_bytes, a, kv_bytes_per_token, 13);
        auto source_log = base_manifest;
        source_log.replace_extension(".kv");
        const uint64_t source_committed_size = size_on_disk(source_log);
        const auto failed = disk.put(a, sig_a, 5, failed_extension.rolling.size(),
                                     failed_extension.bytes_per_token, disk.end(),
                                     [&](auto& io) { return failed_extension.transfer_rolling(io); },
                                     [&](auto& io, int begin, int end) {
                                         if (begin < 0 || end <= begin) return false;
                                         const size_t offset = static_cast<size_t>(begin) * kv_bytes_per_token;
                                         const size_t count = static_cast<size_t>(end - begin) * kv_bytes_per_token;
                                         if (offset + count > failed_extension.kv.size()) return false;
                                         (void) io.bytes(failed_extension.kv.data() + offset, count);
                                         return false;
                                     });
        check(!failed.ok, "failed suffix transfer does not commit a line extension");
        check(fs::exists(base_manifest) && size_on_disk(source_log) == source_committed_size,
              "failed extension preserves the prior manifest and KV log");
        auto still_a = disk.find(extended_a, sig_extended, 0, 4);
        Payload after_failure(rolling_bytes, a_checkpoint, kv_bytes_per_token, 0);
        check(still_a != disk.end() && take(disk, still_a, extended_a, sig_extended, after_failure),
              "prior line remains readable after a failed extension");
        check(after_failure.kv == a4.kv && after_failure.rolling == a4.rolling,
              "failed extension leaves the committed bytes intact");

        // The process may stop after appending KV bytes but before publishing its manifest.
        // Start must discard both this tail and a leftover temporary manifest.
        const auto branch_manifest = branch_entry->path;
        auto branch_log = branch_manifest;
        branch_log.replace_extension(".kv");
        branch_committed_size = size_on_disk(branch_log);
        std::ofstream(branch_log, std::ios::binary | std::ios::app).write("crash-tail", 10);
        std::ofstream(disk_dir / ".tmp", std::ios::binary) << "interrupted manifest";
        std::ofstream(disk_dir / "999.roll", std::ios::binary) << "uncommitted rolling state";
    }
    {
        SessionDisk disk;
        check(disk.start(cache_dir, 1, budget, 1, 32), "restart session cache");
        check(!fs::exists(disk_dir / ".tmp"), "discard interrupted temporary manifest");
        check(!fs::exists(disk_dir / "999.roll"), "remove orphaned rolling state on restart");
        auto branch_hit = disk.find(branch, sig_branch, 0, 5);
        check(branch_hit != disk.end(), "find branch after restart");
        auto branch_log = branch_hit->path;
        branch_log.replace_extension(".kv");
        check(size_on_disk(branch_log) == branch_committed_size,
              "truncate appended KV crash tail to last committed boundary");
        auto a_hit = disk.find(extended_a, sig_extended, 0, 4);
        Payload restored_a4(rolling_bytes, a_checkpoint, kv_bytes_per_token, 0);
        check(a_hit != disk.end() && take(disk, a_hit, extended_a, sig_extended, restored_a4),
              "restore extended line after restart");
        check(restored_a4.kv == a4.kv && restored_a4.rolling == a4.rolling,
              "restart preserves committed extension data");
        auto b_hit = disk.find(branch, sig_branch, 0, 5);
        Payload restored_b5(rolling_bytes, branch, kv_bytes_per_token, 0);
        check(b_hit != disk.end() && take(disk, b_hit, branch, sig_branch, restored_b5),
              "restore branch after restart");
        check(restored_b5.kv == b5.kv && restored_b5.rolling == b5.rolling,
              "restart preserves committed branch data");
    }

    // Corrupt a completed record and make sure it is rejected and removed.
    {
        const auto corrupt_cache = scratch.path / "corrupt-cache";
        SessionDisk disk;
        check(disk.start(corrupt_cache, 7, budget, 1, 32), "open corruption-test cache");
        const std::vector<int> ids = {1, 2, 3};
        const std::vector<uint64_t> sig = {11, 22, 33};
        Payload saved(64, ids, kv_bytes_per_token, 17);
        const auto result = put(disk, ids, sig, 3, saved, disk.end());
        check(result.ok, "save corruption-test line");
        auto hit = disk.find(ids, sig, 0, 3);
        check(hit != disk.end(), "find corruption-test line");
        const auto manifest = hit->path;
        flip_last_byte(manifest);
        Payload output(64, ids, kv_bytes_per_token, 0);
        check(!take(disk, hit, ids, sig, output), "reject corrupted manifest state");
        check(disk.find(ids, sig, 0, 3) == disk.end(), "remove corrupted line");
        check(put(disk, ids, sig, 3, saved, disk.end()).ok, "replace discarded line");
        hit = disk.find(ids, sig, 0, 3);
        check(hit != disk.end(), "find replacement line");
        auto log = hit->path;
        log.replace_extension(".kv");
        flip_last_byte(log);
        check(!take(disk, hit, ids, sig, output) && !fs::exists(log), "reject and remove a damaged KV log");
        check(put(disk, ids, sig, 3, saved, disk.end()).ok, "replace discarded log");
        hit = disk.find(ids, sig, 0, 3);
        check(hit != disk.end(), "find regenerated line");
        auto roll = hit->path;
        roll.replace_extension(".roll");
        flip_last_byte(roll);
        check(!take(disk, hit, ids, sig, output) && !fs::exists(roll), "reject and remove damaged rolling state");
    }

    // A missing (zero-filled) block needs no disk write. Clearing and repopulating a block also works.
    {
        SessionDisk disk;
        check(disk.start(scratch.path / "zero-cache", 8, budget, 1, 32), "open zero-block cache");
        const std::vector<int> ids = {1, 2, 3, 4};
        const std::vector<uint64_t> sig;
        Payload payload(2 * SessionDisk::rolling_block_bytes + 17, ids, kv_bytes_per_token, 0);
        std::fill(payload.rolling.begin(), payload.rolling.end(), uint8_t{0});
        payload.rolling.back() = 42;
        const auto first = put(disk, ids, sig, 2, payload, disk.end());
        check(first.ok && first.rolling_written == 17, "write only the nonzero short block");
        payload.rolling.back() = 0;
        const auto cleared = put(disk, ids, sig, 3, payload, disk.end());
        check(cleared.ok && cleared.reused == 2 && cleared.rolling_written == 0,
              "clear a committed block without another data write");
        Payload output(payload.rolling.size(), ids, kv_bytes_per_token, 44);
        auto hit = disk.find(ids, sig, 0, 3);
        check(hit != disk.end() && take(disk, hit, ids, sig, output) && output.rolling == payload.rolling,
              "restore zero blocks after clearing a populated block");
        payload.rolling.back() = 73;
        const auto repopulated = put(disk, ids, sig, 4, payload, disk.end());
        check(repopulated.ok && repopulated.reused == 3 && repopulated.rolling_written == 17,
              "update a zero block with a short write");
        hit = disk.find(ids, sig, 0, 4);
        check(hit != disk.end() && take(disk, hit, ids, sig, output) && output.rolling == payload.rolling,
              "restore a repopulated block");
    }

    // An upgrade discards incompatible legacy cache files and opens an empty, usable store.
    {
        const auto root = scratch.path / "legacy-cache";
        const auto dir = root / "maya-ik2";
        {
            SessionDisk disk;
            check(disk.start(root, 10, budget, 1, 32), "create private cache directory");
        }
        constexpr uint64_t legacy_magic = 0x324b534944324b49ULL;
        const uint64_t legacy_header[] = {legacy_magic, 10, 1, 0, 0, 24};
        std::ofstream(dir / "1.ik2", std::ios::binary)
            .write(reinterpret_cast<const char*>(legacy_header), sizeof legacy_header);
        std::ofstream(dir / "1.kv") << "legacy KV";
        std::ofstream(dir / "keep.txt") << "other file";
        SessionDisk disk;
        check(disk.start(root, 10, budget, 1, 32) && disk.count() == 0,
              "open the disk store after a format upgrade");
        check(!fs::exists(dir / "1.ik2") && !fs::exists(dir / "1.kv") && fs::exists(dir / "keep.txt"),
              "remove legacy files within the cache filename namespace");
        const std::vector<int> ids{1, 2, 3};
        Payload payload(128, ids, kv_bytes_per_token, 29);
        check(put(disk, ids, {}, 3, payload, disk.end()).ok, "save the first checkpoint in the new format");
    }

    // Keep the current restore source pinned while making room for another large line.
    {
        const auto protected_cache = scratch.path / "protected-cache";
        SessionDisk disk;
        check(disk.start(protected_cache, 9, budget, 1, 32), "open protected-victim cache");
        const std::vector<int> first_ids = {1, 2, 3};
        const std::vector<int> second_ids = {4, 5, 6};
        const std::vector<int> third_ids = {7, 8, 9};
        const std::vector<uint64_t> first_sig = {1, 2, 3};
        const std::vector<uint64_t> second_sig = {4, 5, 6};
        const std::vector<uint64_t> third_sig = {7, 8, 9};
        Payload first_payload(rolling_bytes, first_ids, kv_bytes_per_token, 21);
        Payload second_payload(rolling_bytes, second_ids, kv_bytes_per_token, 22);
        Payload third_payload(rolling_bytes, third_ids, kv_bytes_per_token, 23);
        check(put(disk, first_ids, first_sig, 3, first_payload, disk.end()).ok, "save first LRU line");
        check(put(disk, second_ids, second_sig, 3, second_payload, disk.end()).ok, "save second LRU line");
        auto protected_entry = disk.find(second_ids, second_sig, 0, 3);
        check(protected_entry != disk.end(), "find line to protect");
        check(put(disk, third_ids, third_sig, 3, third_payload, protected_entry).ok,
              "save a new line while protecting the selected victim");
        check(disk.find(second_ids, second_sig, 0, 3) != disk.end(), "keep iterator protects its cache entry");
        check(disk.find(first_ids, first_sig, 0, 3) == disk.end(), "evict the unprotected least-recently-used line");
        check(disk.count() == 2, "protected-victim write stays within the byte budget");
    }

    // Model identities remain isolated even when their token prefixes happen to match.
    {
        const auto model_cache = scratch.path / "model-cache";
        const std::vector<int> ids = {42, 43, 44};
        const std::vector<uint64_t> sig = {1, 2, 3};
        Payload saved(64, ids, kv_bytes_per_token, 31);
        {
            SessionDisk disk;
            check(disk.start(model_cache, 100, budget, 1, 32), "open first model cache");
            check(put(disk, ids, sig, 3, saved, disk.end()).ok, "save first model line");
        }
        {
            SessionDisk disk;
            check(disk.start(model_cache, 200, budget, 1, 32) && disk.count() == 0,
                  "isolate another model's entries");
            check(disk.find(ids, sig, 0, 3) == disk.end(), "refuse another model's token prefix");
        }
    }

    // Exercise large sequence positions with small KV rows: 100,000 to 110,000 tokens.
    {
        const auto long_cache = scratch.path / "long-cache";
        std::vector<int> ids_100k(100000), ids_110k(110000);
        for (size_t i = 0; i < ids_110k.size(); ++i) ids_110k[i] = static_cast<int>(i + 1);
        for (size_t i = 0; i < ids_100k.size(); ++i) ids_100k[i] = ids_110k[i];
        const std::vector<uint64_t> no_sig;
        constexpr int row_bytes = 1;
        Payload first_payload(64, ids_100k, row_bytes, 51);
        Payload extended_payload(64, ids_110k, row_bytes, 51);
        SessionDisk disk;
        check(disk.start(long_cache, 12, 2 << 20, 1, 120000), "open long-sequence cache");
        const auto first = put(disk, ids_100k, no_sig, 100000, first_payload, disk.end());
        check(first.ok && first.reused == 0, "save 100,000-token prefix");
        auto prefix = disk.find(ids_110k, no_sig, 0, 100000);
        check(prefix != disk.end(), "find long prefix for extension");
        auto log_path = prefix->path;
        log_path.replace_extension(".kv");
        const uint64_t old_log_bytes = size_on_disk(log_path);
        const auto extended = put(disk, ids_110k, no_sig, 110000, extended_payload, disk.end());
        check(extended.ok && extended.reused == 100000, "extend 100,000 cached tokens to 110,000");
        const uint64_t appended = size_on_disk(log_path) - old_log_bytes;
        check(appended >= 10000 && appended < old_log_bytes, "append only the 10,000 small KV rows");
        check(extended.rolling_written == 0 && extended.written == size_on_disk(prefix->path) + appended,
              "long extension write accounting matches manifest and suffix record");
        check(std::find(extended_payload.kv_ranges.begin(), extended_payload.kv_ranges.end(),
                        std::make_pair(100000, 110000)) != extended_payload.kv_ranges.end(),
              "long extension callback receives the exact suffix range");
        Payload restored(64, ids_110k, row_bytes, 0);
        auto full = disk.find(ids_110k, no_sig, 0, 110000);
        check(full != disk.end() && take(disk, full, ids_110k, no_sig, restored),
              "restore the 110,000-token line");
        check(restored.kv == extended_payload.kv && restored.rolling == extended_payload.rolling,
              "long-sequence restart data matches the saved payload");
    }

    // An expiry sweep deletes a whole checkpoint, ignores other files, and yields to a live engine.
    {
        const auto root = scratch.path / "expiry-cache";
        const auto dir = root / "maya-ik2";
        const std::vector<int> first{1, 2, 3}, second{4, 5, 6}, third{7, 8, 9};
        const std::vector<uint64_t> sig;
        Payload first_data(128, first, kv_bytes_per_token, 7);
        Payload second_data(128, second, kv_bytes_per_token, 8);
        Payload third_data(128, third, kv_bytes_per_token, 9);
        fs::path stale, recent, offline;
        {
            SessionDisk disk;
            check(disk.start(root, 31, budget, 1, 32, hours(96)), "start expiry-test cache");
            check(put(disk, first, sig, 3, first_data, disk.end()).ok &&
                  put(disk, second, sig, 3, second_data, disk.end()).ok &&
                  put(disk, third, sig, 3, third_data, disk.end()).ok, "populate expiry-test cache");
            stale = disk.find(first, sig, 0, 3)->path;
            recent = disk.find(second, sig, 0, 3)->path;
            offline = disk.find(third, sig, 0, 3)->path;
            check(SessionDisk::prune_expired(root, hours(96)) == SessionDisk::PruneResult::busy,
                  "offline sweep cannot evict from a live cache");
        }
        const auto now = fs::file_time_type::clock::now();
        fs::last_write_time(stale, now - hours(100));
        fs::last_write_time(offline, now - hours(100));
        fs::last_write_time(recent, now - hours(90));
        std::ofstream(dir / "other.ik2") << "untouched";
        fs::last_write_time(dir / "other.ik2", now - hours(100));
        const auto removed = [](const fs::path& p) {
            return !fs::exists(p) && !fs::exists(fs::path(p).replace_extension(".kv")) &&
                   !fs::exists(fs::path(p).replace_extension(".roll"));
        };
        {
            SessionDisk disk;
            check(disk.start(root, 31, budget, 1, 32, hours(96)) && disk.count() == 1,
                  "startup expires inactive checkpoints");
            check(removed(stale) && removed(offline), "startup deletes all stale data files");
            auto hit = disk.find(second, sig, 0, 3);
            check(hit != disk.end() && take(disk, hit, second, sig, second_data), "restore refreshes expiry");
            disk.expire(now + hours(10));
            check(disk.count() == 1, "recently restored checkpoint survives");
            disk.expire(now + hours(100));
            check(disk.count() == 0 && removed(recent), "running engine prunes idle checkpoints");
            check(put(disk, third, sig, 3, third_data, disk.end()).ok, "seed the offline-prune case");
            offline = disk.find(third, sig, 0, 3)->path;
        }
        fs::last_write_time(offline, now - hours(50));
        check(SessionDisk::prune_expired(root, hours(96)) == SessionDisk::PruneResult::ok && fs::exists(offline),
              "four-day offline policy keeps a two-day-old checkpoint");
        check(SessionDisk::prune_expired(root, hours(48)) == SessionDisk::PruneResult::ok && removed(offline),
              "two-day offline policy removes all files");
        check(fs::exists(dir / "other.ik2"), "offline expiry preserves non-cache files");
    }

    // The ordinary LRU path still evicts the coldest unprotected line.
    {
        const auto lru_cache = scratch.path / "lru-cache";
        SessionDisk disk;
        check(disk.start(lru_cache, 11, budget, 1, 32), "open LRU cache");
        const std::vector<int> first_ids = {10, 11, 12};
        const std::vector<int> second_ids = {20, 21, 22};
        const std::vector<int> third_ids = {30, 31, 32};
        const std::vector<uint64_t> sig = {1, 2, 3};
        Payload first_payload(rolling_bytes, first_ids, kv_bytes_per_token, 41);
        Payload second_payload(rolling_bytes, second_ids, kv_bytes_per_token, 42);
        Payload third_payload(rolling_bytes, third_ids, kv_bytes_per_token, 43);
        check(put(disk, first_ids, sig, 3, first_payload, disk.end()).ok, "save first LRU entry");
        check(put(disk, second_ids, sig, 3, second_payload, disk.end()).ok, "save second LRU entry");
        auto recent = disk.find(first_ids, sig, 0, 3);
        check(recent != disk.end() && take(disk, recent, first_ids, sig, first_payload), "touch first LRU entry");
        check(put(disk, third_ids, sig, 3, third_payload, disk.end()).ok, "save third LRU entry under pressure");
        check(disk.find(second_ids, sig, 0, 3) == disk.end(), "evict least recently used second entry");
        check(disk.count() == 2, "completed files fit the shared budget");
    }

    std::puts("Inkling disk session storage checks passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "Inkling disk session storage test: %s\n", e.what());
    return 1;
}
