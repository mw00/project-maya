// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Only test-owned files under TMPDIR may be made verity-protected.
#include "q4_gguf.h"
#include "q4_model.h"
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#if defined(__linux__) && __has_include(<linux/fsverity.h>)
#define Q4_TEST_FSVERITY 1
#include <cerrno>
#include <cstdarg>
#include <fcntl.h>
#include <linux/fsverity.h>
#include <sys/ioctl.h>
#include <unistd.h>

namespace {
std::string replace_path, replacement, grow_before_measure;
}
extern "C" int __real_ioctl(int fd, unsigned long op, ...);
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    va_list ap;
    va_start(ap, op);
    void * arg = va_arg(ap, void *);
    va_end(ap);
    if (op == FS_IOC_MEASURE_VERITY && !grow_before_measure.empty()) {
        // The inode can change between pre-measure fstat and measurement.
        const auto size = std::filesystem::file_size(grow_before_measure) + 4096;
        const int writer = ::open(grow_before_measure.c_str(), O_WRONLY | O_CLOEXEC);
        if (writer < 0 || ::ftruncate(writer, size)) std::abort();
        ::close(writer);
        fsverity_enable_arg enable{};
        enable.version = 1; enable.hash_algorithm = 1; enable.block_size = 4096;
        if (__real_ioctl(fd, FS_IOC_ENABLE_VERITY, &enable)) std::abort();
        grow_before_measure.clear();
    }
    const int result = __real_ioctl(fd, op, arg);
    // Replace *after* the actual kernel measurement but *before* mmap/parsing.
    // A loader that measured one open and maps a second open fails this test.
    if (result == 0 && op == FS_IOC_MEASURE_VERITY && !replace_path.empty()) {
        if (::rename(replacement.c_str(), replace_path.c_str())) std::abort();
        replace_path.clear();
    }
    return result;
}
#endif

namespace {
void require(bool ok, const char * why) { if (!ok) throw std::runtime_error(why); }
template<class File> auto verified_open(const std::string & path) {
    // Baseline characterization: absence of the opt-in must not disguise the
    // existing unsafe loader accepting mutable bytes as a passing test.
    if constexpr (requires { File::open_verity(path); }) return File::open_verity(path);
    else return File::open_file(path);
}
template<class Model> auto verified_model(const std::string & path) {
    if constexpr (requires { Model::load_verity(path); }) return Model::load_verity(path);
    else return Model::load(path);
}
template<class F> void rejects_verity(F run) {
    try { run(); } catch (const q4::error & e) {
        require(std::string(e.what()).find("verity") != std::string::npos,
                "unverified bytes were parsed before verity measurement");
        return;
    }
    throw std::runtime_error("identity opt-in accepted an unprotected GGUF");
}
std::vector<uint8_t> tiny(float weight) {
    std::vector<uint8_t> bytes;
    auto put = [&](auto value) {
        const auto * p = reinterpret_cast<const uint8_t *>(&value);
        bytes.insert(bytes.end(), p, p + sizeof(value));
    };
    put(uint32_t(0x46554747)); put(uint32_t(3)); put(uint64_t(1)); put(uint64_t(0));
    put(uint64_t(4));
    for (char c : std::string("test")) bytes.push_back(c);
    put(uint32_t(1)); put(uint64_t(1)); put(uint32_t(0)); put(uint64_t(0));
    while (bytes.size() % 32) bytes.push_back(0);
    put(weight);
    while (bytes.size() % 32) bytes.push_back(0);
    return bytes;
}
void save(const std::string & path, float weight) {
    const auto bytes = tiny(weight);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    require(bool(f), "cannot write test-owned GGUF");
}
#if defined(Q4_TEST_FSVERITY)
void enable_test_owned(const std::string & path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    require(fd >= 0, "cannot open test-owned file for verity enable");
    fsverity_enable_arg arg{};
    arg.version = 1; arg.hash_algorithm = FS_VERITY_HASH_ALG_SHA256; arg.block_size = 4096;
    const int result = __real_ioctl(fd, FS_IOC_ENABLE_VERITY, &arg);
    const int e = errno;
    ::close(fd);
    if (result != 0) throw std::runtime_error(std::string("test scratch fs-verity enable failed: ") + std::strerror(e));
}
#endif
}

int main() {
#if defined(Q4_TEST_FSVERITY)
    try {
        const char * tmp = std::getenv("TMPDIR");
        require(tmp && *tmp, "TMPDIR must identify an isolated test scratch directory");
        std::string pattern = std::string(tmp) + "/q4-verity-test-XXXXXX";
        require(::mkdtemp(pattern.data()) != nullptr, "mkdtemp failed");
        struct Cleanup { std::string p; ~Cleanup() { std::filesystem::remove_all(p); } } cleanup{pattern};
        const q4::gguf_verity_identity absent{};
        require(!(absent == absent), "two unverified identities must never establish equality");
        const std::string path = pattern + "/tiny.gguf";
        save(path, 1.f);
        require(q4::gguf_model_file::open_file(path)->n_parts() == 1,
                "ordinary feature-off GGUF loader changed");
        rejects_verity([&] { (void) verified_open<q4::gguf_model_file>(path); });
        { std::ofstream f(path, std::ios::binary); f << "not a GGUF"; }
        rejects_verity([&] { (void) verified_open<q4::gguf_model_file>(path); });
        std::cout << "verity negative and feature-off loader: PASS\n";
        const std::string fixture = "bench/qwen4moe/q4tiny-full.gguf";
        require(std::filesystem::exists(fixture), "test requires generated tiny full GGUF, not installed assets");
        rejects_verity([&] { (void) verified_model<q4::model>(fixture); });
        const char * enable = std::getenv("MAYA_Q4_TEST_ENABLE_VERITY");
        if (!enable || std::string(enable) != "1") {
            std::cout << "SKIP positive verity: explicitly set MAYA_Q4_TEST_ENABLE_VERITY=1 for test-owned scratch files\n";
            return 0;
        }
        save(path, 1.f);
        const auto other = pattern + "/other.gguf", same = pattern + "/same.gguf";
        save(other, 2.f); save(same, 1.f);
        enable_test_owned(path); enable_test_owned(other); enable_test_owned(same);
        auto a = verified_open<q4::gguf_model_file>(path);
        auto b = verified_open<q4::gguf_model_file>(other);
        auto c = verified_open<q4::gguf_model_file>(same);
        require(a->verity_identity().valid(), "successful load lacks measured identity");
        require(a->verity_identity() == c->verity_identity(), "identical verity assets disagree");
        require(!(a->verity_identity() == b->verity_identity()), "same-shape wrong weights have equal identity");
        require(::open(path.c_str(), O_WRONLY | O_CLOEXEC) < 0 && errno == EPERM,
                "in-place modification of verity file was not refused by kernel");
        replace_path = path; replacement = other;
        auto pinned = verified_open<q4::gguf_model_file>(path);
        require(replace_path.empty(), "exact-fd replacement seam was not exercised");
        auto replaced = verified_open<q4::gguf_model_file>(path);
        require(pinned->verity_identity() == a->verity_identity(), "measurement switched to replacement inode");
        require(replaced->verity_identity() == b->verity_identity(), "new open did not observe same-path replacement");
        float weight = 0;
        std::memcpy(&weight, pinned->tensor("test")->data, sizeof(weight));
        require(weight == 1.f, "mmap/parse reopened pathname after measuring the retained fd");
        std::memcpy(&weight, replaced->tensor("test")->data, sizeof(weight));
        require(weight == 2.f, "same-path replacement did not load new tensor bytes");
        const std::string grown = pattern + "/grown.gguf";
        save(grown, 3.f);
        grow_before_measure = grown;
        auto resized = verified_open<q4::gguf_model_file>(grown);
        require(grow_before_measure.empty(), "pre-measure size race was not exercised");
        require(resized->verity_identity().file_bytes == std::filesystem::file_size(grown),
                "loader trusted mutable pre-measure inode size");
        std::cout << "verity kernel measurement, equal/counterfeit weights, in-place rejection, exact-fd path replacement: PASS\n";
        const std::string full = pattern + "/q4tiny-full.gguf";
        std::filesystem::copy_file(fixture, full);
        enable_test_owned(full);
        auto model = verified_model<q4::model>(full);
        require(model->file().verity_identity().valid() && model->files().size() == 1 && !model->mtp_file(),
                "model identity did not retain exactly one immutable asset with embedded selections");
        std::cout << "verity tiny full-model load (embedded PLE/MTP, one retained asset): PASS\n";
        q4::load_options opt;
        opt.immutable_gguf = true;
        q4::model_files files;
        files.model = {full}; files.ple = "must-not-open-ple.gguf";
        rejects_verity([&] { (void) q4::model::load(files, opt); });
        files.ple.clear(); files.mtp = "must-not-open-mtp.gguf";
        rejects_verity([&] { (void) q4::model::load(files, opt); });
        rejects_verity([&] { (void) q4::model::load(std::vector<std::string>{full, full}, opt); });
        const auto split = pattern + "/split.gguf";
        std::filesystem::copy_file("bench/qwen4moe/layouts/q4tiny-full-00001-of-00002.gguf", split);
        enable_test_owned(split);
        rejects_verity([&] { (void) verified_open<q4::gguf_model_file>(split); });
        const auto fitq = pattern + "/model.fitq";
        { std::ofstream out(fitq, std::ios::binary); out << "FITQnot-a-GGUF"; }
        enable_test_owned(fitq);
        bool rejected = false;
        try { (void) verified_open<q4::gguf_model_file>(fitq); } catch (const q4::error &) { rejected = true; }
        require(rejected, "GGUF-only verity loader accepted FITQ content");
        const auto trunk = pattern + "/q4tiny-trunk.gguf";
        std::filesystem::copy_file("bench/qwen4moe/layouts/q4tiny-trunk.gguf", trunk);
        std::filesystem::copy_file("bench/qwen4moe/layouts/mtp-q4tiny-trunk.gguf", pattern + "/mtp-q4tiny-trunk.gguf");
        enable_test_owned(trunk);
        auto no_external_mtp = verified_model<q4::model>(trunk);
        require(!no_external_mtp->has_mtp() && !no_external_mtp->mtp_file(), "verity loader auto-discovered mutable MTP sidecar");
        std::cout << "verity explicit external assets, split GGUF, FITQ refusal and no sidecar discovery: PASS\n";
        return 0;
    } catch (const std::exception & e) { std::cerr << e.what() << '\n'; return 1; }
#else
    return 77;
#endif
}