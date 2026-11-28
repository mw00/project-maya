// Disk-backed Inkling snapshots. The engine supplies the state in bounded pieces.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <aclapi.h>
#include <io.h>
#include <sddl.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace ik2 {

inline uint64_t session_disk_budget(const char* value) {
    if (!value || !*value) return 0;
    char* end = nullptr;
    const double gb = std::strtod(value, &end);
    if (*end || !std::isfinite(gb) || gb < 0 || gb >= 8589934592.0) {
        std::fprintf(stderr, "session cache: invalid IK2_SESSION_CACHE_DISK_GB\n");
        return 0;
    }
    return static_cast<uint64_t>(gb * 1073741824.0);
}

class SessionDisk {
    using Path = std::filesystem::path;
public:
    static constexpr size_t chunk_bytes = 1 << 20;

    // This checksum guards against damaged files. Split transfers must follow the same order on save and restore.
    static uint64_t checksum(uint64_t hash, const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        while (n >= sizeof(uint64_t)) {
            uint64_t word;
            std::memcpy(&word, p, sizeof word);
            hash = (hash ^ word) * 1099511628211ULL;
            p += sizeof word;
            n -= sizeof word;
        }
        while (n--) hash = (hash ^ *p++) * 1099511628211ULL;
        return hash;
    }

    // File ID and change time distinguish both replacements and in-place edits, even if the mtime was preserved.
    // This reads metadata only, so reopening a multi-GiB checkpoint does not hash the weights a second time.
    static bool identify_model_file(const Path& path, uint64_t& key) {
        std::error_code ec;
        const Path canonical = std::filesystem::canonical(path, ec);
        if (ec) return false;
#ifdef _WIN32
        const HANDLE file = CreateFileW(canonical.c_str(), FILE_READ_ATTRIBUTES,
                                        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        BY_HANDLE_FILE_INFORMATION info{};
        FILE_BASIC_INFO basic{};
        const bool ok = GetFileInformationByHandle(file, &info) &&
                        GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof basic);
        CloseHandle(file);
        if (!ok || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return false;
        const uint64_t identity[] = {info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow,
                                     info.nFileSizeHigh, info.nFileSizeLow,
                                     static_cast<uint64_t>(basic.LastWriteTime.QuadPart),
                                     static_cast<uint64_t>(basic.ChangeTime.QuadPart)};
#else
        struct stat info{};
        if (::stat(canonical.c_str(), &info) != 0 || !S_ISREG(info.st_mode)) return false;
#if defined(__APPLE__)
        const auto& change = info.st_ctimespec;
        const auto& modified = info.st_mtimespec;
#else
        const auto& change = info.st_ctim;
        const auto& modified = info.st_mtim;
#endif
        const uint64_t identity[] = {static_cast<uint64_t>(info.st_dev), static_cast<uint64_t>(info.st_ino),
                                     static_cast<uint64_t>(info.st_size), static_cast<uint64_t>(change.tv_sec),
                                     static_cast<uint64_t>(change.tv_nsec), static_cast<uint64_t>(modified.tv_sec),
                                     static_cast<uint64_t>(modified.tv_nsec)};
#endif
        const auto name = canonical.u8string();
        key = checksum(key, name.c_str(), name.size() + 1);
        key = checksum(key, identity, sizeof identity);
        // A few short samples also cover filesystems that coalesce changes to their file metadata.
        const auto size = std::filesystem::file_size(canonical, ec);
        if (ec || size == 0 || size > static_cast<uintmax_t>(std::numeric_limits<std::streamoff>::max())) return false;
        std::ifstream in(canonical, std::ios::binary);
        char sample[4096];
        const auto n = std::min<uintmax_t>(sizeof sample, size);
        const unsigned samples = size <= n ? 1 : 9;
        for (unsigned i = 0; i < samples; ++i) {
            const auto offset = samples == 1 ? 0 : ((size - n) / (samples - 1)) * i;
            in.seekg(static_cast<std::streamoff>(offset));
            if (!in.read(sample, static_cast<std::streamsize>(n))) return false;
            key = checksum(key, sample, static_cast<size_t>(n));
        }
        return true;
    }

    struct Entry {
        Path path;
        uint64_t bytes;
        uint64_t key;
        uint64_t kv_bytes;
        int pos;
        std::filesystem::file_time_type used;
    };
    using Iterator = std::list<Entry>::iterator;

    struct Save {
        bool ok = false;
        uint64_t written = 0;   // logical bytes written for this completed checkpoint
        int reused = 0;         // KV tokens already in the append log
    };

    class Transfer {
    public:
        Transfer(std::FILE* f, bool save) : file_(f), save_(save) {}

        bool bytes(void* data, size_t n) {
            if (save_) return write(data, n);
            if (n == 0) return true;
            if (std::fread(data, 1, n, file_) != n) return false;
            add(data, n);
            return true;
        }

        bool write(const void* data, size_t n) {
            if (n == 0) return true;
            if (std::fwrite(data, 1, n, file_) != n) return false;
            add(data, n);
            return true;
        }

        bool finish(uint64_t expected) {
            if (total_ != expected) return false;
            if (save_) return std::fwrite(&hash_, sizeof hash_, 1, file_) == 1;
            uint64_t stored = 0;
            return std::fread(&stored, sizeof stored, 1, file_) == 1 && stored == hash_;
        }

    private:
        void add(const void* data, size_t n) {
            total_ += n;
            hash_ = checksum(hash_, data, n);
        }

        std::FILE* file_;
        bool save_;
        uint64_t total_ = 0;
        uint64_t hash_ = 14695981039346656037ULL;
    };

    bool start(const Path& root, uint64_t key, uint64_t budget, int min_pos, int context) {
        if (root.empty() || budget == 0) return false;
        std::error_code ec;
        std::filesystem::create_directories(root, ec);
        if (ec) return false;
        key_ = key;
        context_ = context;
        budget_ = budget;
        dir_ = root / "maya-ik2";
        if (!private_directory(dir_)) return false;
        lock_ = file(dir_ / ".lock", true, true);
        if (!lock_ || !lock_file(lock_.get())) return false;
        std::filesystem::remove(dir_ / ".tmp", ec);
        std::vector<Path> logs;
        for (std::filesystem::directory_iterator it(dir_, ec), last; !ec && it != last; it.increment(ec)) {
            const auto& path = it->path();
            const auto ext = path.extension();
            if (ext != ".ik2" && ext != ".kv") continue;
            const auto stem = path.stem().u8string();
            if (stem.empty() || !std::all_of(stem.begin(), stem.end(), [](auto ch) { return ch >= '0' && ch <= '9'; }) ||
                !std::filesystem::is_regular_file(it->symlink_status(ec)))
                continue;
            if (ext == ".kv") {
                logs.push_back(path);
                continue;
            }
            const auto size = it->file_size(ec);
            if (ec) continue;
            const auto used = it->last_write_time(ec);
            if (ec) continue;
            File f(file(path, false));
            Header h{};
            if (!f || !read_header(f.get(), h, size) || !recover_log(log_path(path), h.kv_bytes) ||
                (h.key == key_ && (h.pos < static_cast<uint64_t>(min_pos) || h.pos >= static_cast<uint64_t>(context)))) {
                f.reset();
                std::filesystem::remove(path, ec);
                continue;
            }
            entries_.push_back({path, size + h.kv_bytes, h.key, h.kv_bytes, static_cast<int>(h.pos), used});
            used_ += size + h.kv_bytes;
        }
        if (ec) return false;
        for (auto path : logs) {
            path.replace_extension(".ik2");
            const auto found = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& entry) {
                return entry.path == path;
            });
            if (found == entries_.end()) {
                std::filesystem::remove(log_path(path), ec);
                if (ec) return false;
            }
        }
        return trim(0, end(), end());
    }

    Iterator end() { return entries_.end(); }
    size_t count() const {
        return std::count_if(entries_.begin(), entries_.end(), [&](const Entry& entry) { return entry.key == key_; });
    }

    Iterator find(const std::vector<int>& ids, const std::vector<uint64_t>& sig, size_t better_than,
                  size_t max_pos, const Entry* exclude = nullptr) {
        auto best = end();
        for (auto it = entries_.begin(); it != end(); ++it) {
            const size_t pos = static_cast<size_t>(it->pos);
            if (&*it == exclude || it->key != key_ || pos <= better_than || pos > max_pos ||
                (best != end() && it->pos <= best->pos))
                continue;
            File f(file(it->path, false));
            Header h{};
            if (!f || !read_header(f.get(), h, it->bytes - it->kv_bytes) || h.key != key_ || h.pos != pos ||
                h.kv_bytes != it->kv_bytes)
                continue;
            Transfer x(f.get(), false);
            if (match(x, h, ids, sig)) best = it;
        }
        return best;
    }

    template <class Rolling, class Kv>
    Save put(const std::vector<int>& ids, const std::vector<uint64_t>& sig, int pos, uint64_t rolling_bytes,
             uint64_t kv_bytes_per_token, Iterator keep, Rolling&& rolling, Kv&& kv) {
        static_assert(sizeof(int) == 4);
        if (pos <= 0 || pos >= context_ || static_cast<size_t>(pos) > ids.size() || rolling_bytes > budget_)
            return {};
        auto base = find(ids, sig, 0, pos);
        if (base != end() && base->pos == pos) {
            touch(*base);
            return {true, 0, pos};
        }
        // The caller is about to restore keep. Leave its manifest pointing at the old position.
        if (base == keep && keep != end()) base = find(ids, sig, 0, pos - 1, &*keep);
        const int old_pos = base == end() ? 0 : base->pos;
        const uint64_t old_kv = base == end() ? 0 : base->kv_bytes;
        const uint64_t held = keep == end() ? 0 : keep->bytes;
        const uint64_t suffix = static_cast<uint64_t>(pos - old_pos);
        const uint64_t overhead = sizeof(KvRecord) + sizeof(uint64_t);
        if (budget_ < overhead || kv_bytes_per_token > (budget_ - overhead) / suffix) return {};
        const KvRecord record{static_cast<uint64_t>(pos), suffix * kv_bytes_per_token};
        const uint64_t append = sizeof record + record.bytes + sizeof(uint64_t);
        if (old_kv > budget_ - append) return {};
        size_t sig_count = std::min(static_cast<size_t>(pos), sig.size());
        while (sig_count > 0 && sig[sig_count - 1] == 0) --sig_count;
        const Header h{magic, key_, static_cast<uint64_t>(pos), sig_count, rolling_bytes, old_kv + append};
        const uint64_t manifest = entry_bytes(h);
        if (held > budget_ || h.kv_bytes > budget_ - held || manifest > budget_ - held - h.kv_bytes) return {};
        const uint64_t total = manifest + h.kv_bytes;
        std::error_code ec;
        if (std::filesystem::space(dir_, ec).available < manifest + append || ec) return {};
        const Path path = base == end() ? next_path(ec) : base->path;
        if (ec) return {};
        const Path tmp = dir_ / ".tmp";
        const Path log = log_path(path);
        if (!save_manifest(tmp, h, ids, sig, rolling)) {
            std::filesystem::remove(tmp, ec);
            return {};
        }
        if (!append_log(log, old_pos, old_kv, record, kv) || !trim(total, keep, base)) {
            discard_append(log, old_kv);
            std::filesystem::remove(tmp, ec);
            return {};
        }
        publish(tmp, path, ec);
        if (ec) {
            discard_append(log, old_kv);
            std::filesystem::remove(tmp, ec);
            return {};
        }
        const Entry fresh{path, total, key_, h.kv_bytes, pos, std::filesystem::file_time_type::clock::now()};
        if (base == end()) {
            entries_.push_back(fresh);
        } else {
            used_ -= base->bytes;
            *base = fresh;
        }
        used_ += total;
        return {true, manifest + append, old_pos};
    }

    template <class Rolling, class Kv>
    bool take(Iterator it, const std::vector<int>& ids, const std::vector<uint64_t>& sig, uint64_t rolling_bytes,
              uint64_t kv_bytes_per_token, Rolling&& rolling, Kv&& kv) {
        File f(file(it->path, false));
        Header h{};
        const uint64_t manifest = it->bytes - it->kv_bytes;
        if (f && read_header(f.get(), h, manifest) && h.key == key_ && h.pos == static_cast<uint64_t>(it->pos) &&
            h.state == rolling_bytes && h.kv_bytes == it->kv_bytes) {
            Transfer x(f.get(), false);
            if (match(x, h, ids, sig) && load_log(log_path(it->path), h, kv_bytes_per_token, kv) &&
                rolling(x) && x.finish(manifest - sizeof(Header) - sizeof(uint64_t))) {
                evict_pages(f.get());
                touch(*it);
                return true;
            }
        }
        f.reset();
        erase(it);
        return false;
    }

private:
    struct Header {
        uint64_t magic, key, pos, sigs, state, kv_bytes;
    };
    struct KvRecord {
        uint64_t end, bytes;   // positions since the previous record, with a checksum after the payload
    };
    static constexpr uint64_t magic = 0x324b534944324b49ULL;   // IK2DISK2
    struct CloseFile {
        void operator()(std::FILE* file) const { std::fclose(file); }
    };
    using File = std::unique_ptr<std::FILE, CloseFile>;
    Path dir_;
    std::list<Entry> entries_;
    File lock_;
    uint64_t key_ = 0, budget_ = 0, used_ = 0, serial_ = 0;
    int context_ = 0;

    static bool private_directory(const Path& path) {
#ifdef _WIN32
        HANDLE token = nullptr;
        if (!OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &token)) return false;
        DWORD len = 0;
        GetTokenInformation(token, TokenUser, nullptr, 0, &len);
        std::vector<uint8_t> info(len);
        const bool got_user = GetTokenInformation(token, TokenUser, info.data(), len, &len) != 0;
        CloseHandle(token);
        if (!got_user) return false;
        const auto user = reinterpret_cast<const TOKEN_USER*>(info.data())->User.Sid;
        LPWSTR sid = nullptr;
        if (!ConvertSidToStringSidW(user, &sid)) return false;
        const std::wstring sddl = std::wstring(L"O:") + sid + L"D:P(A;OICI;FA;;;" + sid + L")(A;OICI;FA;;;SY)";
        LocalFree(sid);
        PSECURITY_DESCRIPTOR security = nullptr;
        if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl.c_str(), SDDL_REVISION_1, &security, nullptr))
            return false;
        SECURITY_ATTRIBUTES sa{sizeof(SECURITY_ATTRIBUTES), security, FALSE};
        const bool created = CreateDirectoryW(path.c_str(), &sa) != 0 || GetLastError() == ERROR_ALREADY_EXISTS;
        LocalFree(security);
        if (!created) return false;
        const DWORD attrs = GetFileAttributesW(path.c_str());
        if (attrs == INVALID_FILE_ATTRIBUTES || !(attrs & FILE_ATTRIBUTE_DIRECTORY) || (attrs & FILE_ATTRIBUTE_REPARSE_POINT))
            return false;
        PSID owner = nullptr;
        PACL acl = nullptr;
        security = nullptr;
        if (GetNamedSecurityInfoW(path.c_str(), SE_FILE_OBJECT, DACL_SECURITY_INFORMATION | OWNER_SECURITY_INFORMATION,
                                  &owner, nullptr, &acl, nullptr, &security) != ERROR_SUCCESS)
            return false;
        SECURITY_DESCRIPTOR_CONTROL control{};
        DWORD revision = 0;
        bool ok = owner && EqualSid(owner, user) && acl && GetSecurityDescriptorControl(security, &control, &revision) &&
                  (control & SE_DACL_PROTECTED);
        for (DWORD i = 0; ok && i < acl->AceCount; ++i) {
            LPVOID entry = nullptr;
            if (!GetAce(acl, i, &entry) || static_cast<const ACE_HEADER*>(entry)->AceType != ACCESS_ALLOWED_ACE_TYPE) {
                ok = false;
                break;
            }
            PSID allowed = &static_cast<ACCESS_ALLOWED_ACE*>(entry)->SidStart;
            ok = EqualSid(allowed, user) || IsWellKnownSid(allowed, WinLocalSystemSid);
        }
        LocalFree(security);
        return ok;
#else
        if (::mkdir(path.c_str(), 0700) != 0 && errno != EEXIST) return false;
        struct stat st{};
        return ::lstat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == ::geteuid() &&
               !(st.st_mode & 0077);
#endif
    }

    static File file(const Path& path, bool save, bool lock = false, bool update = false) {
        std::FILE* f = nullptr;
#ifdef _WIN32
        (void) _wfopen_s(&f, path.c_str(), lock ? L"ab+" : update ? L"rb+" : save ? L"wb" : L"rb");
#else
        const int mode = lock ? O_RDWR | O_CREAT : update ? O_RDWR : save ? O_WRONLY | O_CREAT | O_TRUNC : O_RDONLY;
        const int fd = ::open(path.c_str(), mode | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == ::geteuid() && !(st.st_mode & 0077))
                f = ::fdopen(fd, lock || update ? "rb+" : save ? "wb" : "rb");
            if (!f) ::close(fd);
        }
#endif
        return File(f);
    }

    void publish(const Path& tmp, const Path& path, std::error_code& ec) const {
#ifdef _WIN32
        if (!MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_WRITE_THROUGH | MOVEFILE_REPLACE_EXISTING))
            ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
#else
        std::filesystem::rename(tmp, path, ec);
        if (ec) return;
        const int fd = ::open(dir_.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
        if (fd >= 0) {
            (void) ::fsync(fd);
            ::close(fd);
        }
#endif
    }

    static bool lock_file(std::FILE* f) {
#ifdef _WIN32
        OVERLAPPED ov{};
        return LockFileEx(reinterpret_cast<HANDLE>(_get_osfhandle(_fileno(f))),
                          LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &ov) != 0;
#else
        return ::flock(::fileno(f), LOCK_EX | LOCK_NB) == 0;
#endif
    }

    static void evict_pages(std::FILE* f) {
#ifdef __linux__
        (void) ::posix_fadvise(::fileno(f), 0, 0, POSIX_FADV_DONTNEED);
#else
        (void) f;
#endif
    }

    static bool sync(std::FILE* f) {
        if (std::fflush(f) != 0) return false;
#ifdef _WIN32
        if (_commit(_fileno(f)) != 0) return false;
#else
        if (::fsync(::fileno(f)) != 0) return false;
#endif
        evict_pages(f);
        return true;
    }

    static uint64_t entry_bytes(const Header& h) {
        return sizeof(Header) + h.pos * sizeof(int) + h.sigs * sizeof(uint64_t) + h.state + sizeof(uint64_t);
    }

    static bool read_header(std::FILE* f, Header& h, uint64_t size) {
        return std::fread(&h, sizeof h, 1, f) == 1 && h.magic == magic &&
               h.pos > 0 && h.pos <= static_cast<uint64_t>(std::numeric_limits<int>::max()) && h.sigs <= h.pos &&
               h.kv_bytes >= sizeof(KvRecord) + sizeof(uint64_t) &&
               h.kv_bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
               size >= h.state && size - h.state == entry_bytes({magic, h.key, h.pos, h.sigs, 0, 0});
    }

    static Path log_path(Path path) { return path.replace_extension(".kv"); }

    Path next_path(std::error_code& ec) {
        while (!ec) {
            Path path = dir_ / (std::to_string(++serial_) + ".ik2");
            if (!std::filesystem::exists(path, ec) && !ec && !std::filesystem::exists(log_path(path), ec))
                return path;
        }
        return {};
    }

    // The manifest only points to an fsynced prefix of the log. A crash after an append can leave extra bytes.
    static bool recover_log(const Path& path, uint64_t committed) {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(path, ec)) || ec) return false;
        const auto size = std::filesystem::file_size(path, ec);
        if (ec || size < committed) return false;
        if (size > committed) std::filesystem::resize_file(path, committed, ec);
        return !ec;
    }

    static void discard_append(const Path& path, uint64_t committed) {
        if (committed != 0) {
            (void) recover_log(path, committed);
        } else {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    template <class Rolling>
    static bool save_manifest(const Path& path, const Header& h, const std::vector<int>& ids,
                              const std::vector<uint64_t>& sig, Rolling& rolling) {
        File f(file(path, true));
        if (!f) return false;
        Transfer x(f.get(), true);
        const bool ok = std::fwrite(&h, sizeof h, 1, f.get()) == 1 &&
                        x.write(ids.data(), h.pos * sizeof(int)) && x.write(sig.data(), h.sigs * sizeof(uint64_t)) &&
                        rolling(x) && x.finish(entry_bytes(h) - sizeof(Header) - sizeof(uint64_t)) && sync(f.get());
        return std::fclose(f.release()) == 0 && ok;
    }

    template <class Kv>
    static bool append_log(const Path& path, int begin, uint64_t committed, const KvRecord& rec, Kv& kv) {
        if (committed && !recover_log(path, committed)) return false;
        File f(file(path, true, false, committed != 0));
        if (!f) return false;
#ifdef _WIN32
        if (_fseeki64(f.get(), 0, SEEK_END) != 0) return false;
#else
        if (::fseeko(f.get(), 0, SEEK_END) != 0) return false;
#endif
        Transfer x(f.get(), true);
        const bool ok = std::fwrite(&rec, sizeof rec, 1, f.get()) == 1 &&
                        kv(x, begin, static_cast<int>(rec.end)) && x.finish(rec.bytes) && sync(f.get());
        return std::fclose(f.release()) == 0 && ok;
    }

    template <class Kv>
    static bool load_log(const Path& path, const Header& h, uint64_t kv_bytes_per_token, Kv& kv) {
        File f(file(path, false));
        if (!f) return false;
        constexpr uint64_t overhead = sizeof(KvRecord) + sizeof(uint64_t);
        uint64_t begin = 0, remaining = h.kv_bytes;
        while (remaining > 0) {
            KvRecord rec{};
            if (remaining < overhead || std::fread(&rec, sizeof rec, 1, f.get()) != 1 ||
                rec.end <= begin || rec.end > h.pos || rec.bytes > remaining - overhead)
                return false;
            const uint64_t delta = rec.end - begin;
            if (rec.bytes / delta != kv_bytes_per_token || rec.bytes % delta != 0) return false;
            Transfer x(f.get(), false);
            if (!kv(x, static_cast<int>(begin), static_cast<int>(rec.end)) || !x.finish(rec.bytes)) return false;
            remaining -= rec.bytes + overhead;
            begin = rec.end;
        }
        evict_pages(f.get());
        return begin == h.pos;
    }

    static bool match(Transfer& x, const Header& h, const std::vector<int>& ids, const std::vector<uint64_t>& sig) {
        if (h.pos > ids.size()) return false;
        std::vector<int> tokens(h.pos);
        if (!x.bytes(tokens.data(), tokens.size() * sizeof(int)) ||
            !std::equal(tokens.begin(), tokens.end(), ids.begin()))
            return false;
        std::vector<uint64_t> signatures(h.sigs);
        if (!x.bytes(signatures.data(), signatures.size() * sizeof(uint64_t))) return false;
        for (size_t i = 0; i < h.pos; ++i)
            if ((i < h.sigs ? signatures[i] : 0) != (i < sig.size() ? sig[i] : 0)) return false;
        return true;
    }

    void touch(Entry& entry) {
        entry.used = std::filesystem::file_time_type::clock::now();
        std::error_code ec;
        std::filesystem::last_write_time(entry.path, entry.used, ec);
    }

    bool erase(Iterator it) {
        std::error_code ec;
        std::filesystem::remove(it->path, ec);
        if (ec) return false;
        std::filesystem::remove(log_path(it->path), ec);
        if (ec) return false;
        used_ -= it->bytes;
        entries_.erase(it);
        return true;
    }

    bool trim(uint64_t incoming, Iterator keep, Iterator replaced) {
        const uint64_t credit = replaced == end() ? 0 : replaced->bytes;
        while (incoming > budget_ || used_ - credit > budget_ - incoming) {
            auto lru = end();
            for (auto it = entries_.begin(); it != end(); ++it)
                if (it != keep && it != replaced && (lru == end() || it->used < lru->used)) lru = it;
            if (lru == end() || !erase(lru)) return false;
        }
        return true;
    }
};

}  // namespace ik2
