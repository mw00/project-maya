// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// Tests for the operating-system layer (maya-core/q4_os.cpp). They run on Linux in CI and, built with MinGW-w64, on
// Windows (or Wine). Every check holds on both: where a system refuses something (page locking, NUMA placement,
// direct I/O, symbolic links) the documented fallback is what is checked.
//   test_os                       every check
//   test_os --child-stdio ARG     the child process of the stdio check: stdio_for_protocol(), then echoes stdin and ARG
//   test_os --child-text ARG      the same child without stdio_for_protocol() (the check's control on Windows)
// gpu_wait's 1 ms rule is proven on a fake clock. Its real-clock runs depend on the scheduler as well (a shared machine
// takes the CPU away for milliseconds), so their gaps are only reported, unless Q4_TEST_STRICT_TIMING=1 is set (on a
// quiet test PC): then they count.

#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#    define _CRT_SECURE_NO_WARNINGS  // MSVC's C4996 for the C runtime's file calls
#endif

#include "q4_os.h"

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>  // SetEnvironmentVariableW, CreateSymbolicLinkW, VirtualAlloc
#    include <winioctl.h>  // FSCTL_SET_SPARSE
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace os = q4::os;
using clk    = std::chrono::steady_clock;

int g_fail   = 0;
int g_checks = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

#define CHECK_MSG(cond, ...)                                                       \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);   \
            std::fprintf(stderr, __VA_ARGS__);                                     \
            std::fputc('\n', stderr);                                              \
            ++g_fail;                                                              \
        }                                                                          \
    } while (0)

constexpr uint64_t KiB = uint64_t(1) << 10;
constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

#if defined(_WIN32)
const char sep = '\\';
#else
const char sep = '/';
#endif

bool contains(const std::string & s, const std::string & sub) {
    return s.find(sub) != std::string::npos;
}

std::string hex(const std::string & s) {
    static const char digits[] = "0123456789abcdef";
    std::string       o;
    for (const char c : s) {
        o += digits[((unsigned char) c) >> 4];
        o += digits[((unsigned char) c) & 15];
    }
    return o;
}

// throws os::os_error (its message in msg)
template <class F> bool throws_os_error(F && fn, std::string * msg = nullptr) {
    try {
        fn();
    } catch (const os::os_error & e) {
        if (msg) {
            *msg = e.what();
        }
        return true;
    } catch (...) {
        return false;
    }
    return false;
}

// the test file's bytes: no period a misplaced read could hide in
uint8_t pat(uint64_t i) {
    uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ULL;
    x ^= x >> 31;
    x *= 0xBF58476D1CE4E5B9ULL;
    return (uint8_t) (x >> 56);
}

bool same_as_pattern(const uint8_t * p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (p[i] != pat(off + i)) {
            std::fprintf(stderr, "  byte %llu differs: %u, expected %u\n", (unsigned long long) (off + i),
                         (unsigned) p[i], (unsigned) pat(off + i));
            return false;
        }
    }
    return true;
}

bool write_file(const std::string & path, const std::string & bytes) {
    std::FILE * f = os::fopen_utf8(path, "wb");
    if (!f) {
        return false;
    }
    const bool ok = bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
    return std::fclose(f) == 0 && ok;
}

bool write_pattern(const std::string & path, uint64_t size) {
    std::string b((size_t) size, '\0');
    for (uint64_t i = 0; i < size; ++i) {
        b[(size_t) i] = (char) pat(i);
    }
    return write_file(path, b);
}

bool read_file(const std::string & path, std::string & out) {
    std::FILE * f = os::fopen_utf8(path, "rb");
    if (!f) {
        return false;
    }
    out.clear();
    char   buf[65536];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
        out.append(buf, n);
    }
    std::fclose(f);
    return true;
}

std::vector<std::string> g_cleanup;  // files to delete at the end

// ---------------------------------------------------------------------------------------------------------------
// UTF-8 and UTF-16

void test_utf8() {
    const std::string good[] = {
        "",
        "plain ASCII",
        "\xc3\xbc\xc3\xb1\xc3\xaf",  // U+00FC U+00F1 U+00EF
        "\xe6\xa8\xa1\xe5\x9e\x8b",  // U+6A21 U+578B
        "\xf0\x9f\x98\x80",          // U+1F600, a surrogate pair in UTF-16
        "\xef\xbf\xbf",              // U+FFFF
        "\xf4\x8f\xbf\xbf",          // U+10FFFF, the last code point
        "\xee\x80\x80",              // U+E000, just past the surrogates
        std::string("a\0b", 3),      // an embedded NUL
    };
    for (const std::string & s : good) {
        std::u16string u;
        std::string    back;
        CHECK_MSG(os::utf8_to_utf16(s, u), "refused %s", hex(s).c_str());
        CHECK_MSG(os::utf16_to_utf8(u, back) && back == s, "no round trip for %s", hex(s).c_str());
    }
    std::u16string u;
    CHECK(os::utf8_to_utf16("\xf0\x9f\x98\x80", u) && u.size() == 2 && u[0] == 0xD83D && u[1] == 0xDE00);
    CHECK(os::utf8_to_utf16("\xc3\xbc", u) && u.size() == 1 && u[0] == 0x00FC);
    CHECK(os::utf8_to_utf16("\xe6\xa8\xa1", u) && u.size() == 1 && u[0] == 0x6A21);

    const char * bad[] = {
        "\xc0\x80",              // an overlong NUL
        "\xc1\xbf",              // an overlong U+007F
        "\xe0\x80\xaf",          // an overlong '/'
        "\xf0\x82\x82\xac",      // an overlong U+20AC
        "\xed\xa0\x80",          // U+D800, a surrogate
        "\xed\xbf\xbf",          // U+DFFF, a surrogate
        "\xf4\x90\x80\x80",      // U+110000
        "\xe2\x82",              // truncated
        "a\xc3",                 // truncated at the end
        "\x80",                  // a lone continuation byte
        "\xc3\x28",              // a bad continuation byte
        "\xf8\x88\x80\x80\x80",  // a five-byte form
        "\xff",
    };
    for (const char * b : bad) {
        std::u16string o = u"x";
        CHECK_MSG(!os::utf8_to_utf16(b, o) && o.empty(), "accepted %s", hex(b).c_str());
    }
    const std::u16string bad16[] = {
        std::u16string(1, (char16_t) 0xD800),          // a lone high surrogate
        std::u16string(1, (char16_t) 0xDC00),          // a lone low surrogate
        std::u16string{ (char16_t) 0xD800, u'a' },     // high, then not a low one
        std::u16string{ u'a', (char16_t) 0xDBFF },     // high at the end
        std::u16string{ (char16_t) 0xDC00, (char16_t) 0xD800 },  // the pair the wrong way round
    };
    for (const std::u16string & b : bad16) {
        std::string o = "x";
        CHECK(!os::utf16_to_utf8(b, o) && o.empty());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The Windows command line (split_command_line, the C runtime's rules)

std::vector<std::string> split(const std::string & cl) {
    std::u16string u;
    if (!os::utf8_to_utf16(cl, u)) {
        return { "<bad utf-8>" };
    }
    std::vector<std::string> out;
    for (const std::u16string & a : os::split_command_line(u)) {
        std::string s;
        os::utf16_to_utf8(a, s);
        out.push_back(s);
    }
    return out;
}

void test_command_line() {
    struct cmd_case {
        const char *             line;
        std::vector<std::string> args;
    };
    const cmd_case cases[] = {
        // the examples of Microsoft's "Parsing C++ command-line arguments"
        { R"(prog "a b c" d e)", { "prog", "a b c", "d", "e" } },
        { R"(prog "ab\"c" "\\" d)", { "prog", R"(ab"c)", R"(\)", "d" } },
        { R"(prog a\\\b d"e f"g h)", { "prog", R"(a\\\b)", "de fg", "h" } },
        { R"(prog a\\\"b c d)", { "prog", R"(a\"b)", "c", "d" } },
        { R"(prog a\\\\"b c" d e)", { "prog", R"(a\\b c)", "d", "e" } },
        { R"(prog a"b"" c d)", { "prog", R"(ab" c d)" } },
        // the program: quotes group, backslashes are plain
        { R"("C:\Program Files\Maya\maya-core.exe" --serve)", { R"(C:\Program Files\Maya\maya-core.exe)", "--serve" } },
        { R"(C:\a\b.exe x)", { R"(C:\a\b.exe)", "x" } },
        { R"(C:\"Program Files"\x.exe a)", { R"(C:\Program Files\x.exe)", "a" } },
        { R"("C:\x\\" b)", { R"(C:\x\\)", "b" } },
        // empty, unterminated, tabs, spaces at the end
        { R"(prog "" b)", { "prog", "", "b" } },
        { "prog \"a b", { "prog", "a b" } },
        { "prog\ta\t\tb", { "prog", "a", "b" } },
        { "prog a   ", { "prog", "a" } },
        { "prog", { "prog" } },
        { "", {} },
        // UTF-8 (the test converts to UTF-16 and back)
        { "prog --model \"C:\\M\xc3\xbc\xe6\xa8\xa1\\\xf0\x9f\x98\x80.gguf\"",
          { "prog", "--model", "C:\\M\xc3\xbc\xe6\xa8\xa1\\\xf0\x9f\x98\x80.gguf" } },
    };
    for (const cmd_case & c : cases) {
        const std::vector<std::string> got = split(c.line);
        std::string                    shown;
        for (const std::string & a : got) {
            shown += "[" + a + "]";
        }
        CHECK_MSG(got == c.args, "split(%s) gave %s", c.line, shown.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Paths and the environment

void set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    std::u16string n;
    std::u16string v;
    os::utf8_to_utf16(name, n);
    os::utf8_to_utf16(value, v);
    const std::wstring wn(n.begin(), n.end());
    const std::wstring wv(v.begin(), v.end());
    SetEnvironmentVariableW(wn.c_str(), wv.c_str());
#else
    ::setenv(name.c_str(), value.c_str(), 1);
#endif
}

void test_paths(const std::string & dir) {
    CHECK(!dir.empty());
    CHECK(os::file_exists(dir));
    uint64_t    sz  = 0;
    std::string why;
    CHECK(!os::file_size(dir, sz, &why) && !why.empty());  // a directory has no file size

    const std::string self = os::executable_path();
    CHECK_MSG(!self.empty() && os::file_exists(self), "executable_path() gave '%s'", self.c_str());
    CHECK(os::file_size(self, sz) && sz > 0);

    std::string abs;
    CHECK(os::absolute_path("q4os-relative-name", abs));
#if defined(_WIN32)
    CHECK_MSG(abs.size() > 3 && (abs[1] == ':' || abs.compare(0, 2, "\\\\") == 0), "%s", abs.c_str());
#else
    CHECK_MSG(!abs.empty() && abs[0] == '/', "%s", abs.c_str());
#endif
    CHECK(abs.size() > 18 && abs.compare(abs.size() - 18, 18, "q4os-relative-name") == 0);
    CHECK(!os::absolute_path("", abs));

    const std::string missing = dir + sep + "q4os-no-such-file-\xc3\xbc";
    why.clear();
    CHECK(!os::file_exists(missing));
    CHECK(!os::file_size(missing, sz, &why) && !why.empty());
    CHECK(!os::remove_file(missing));

    std::string v;
    CHECK(os::env_get("PATH", v) && !v.empty());
    CHECK(!os::env_get("Q4_OS_TEST_NEVER_SET_7f3a", v));
    const std::string value = "M\xc3\xbc\xe6\xa8\xa1-\xf0\x9f\x98\x80 x";
    set_env("Q4_OS_TEST_VALUE", value);
    v.clear();
    CHECK(os::env_get("Q4_OS_TEST_VALUE", v) && v == value);
    // a long value: Windows reports the size it needs and the call is made again
    const std::string long_value(5000, 'v');
    set_env("Q4_OS_TEST_LONG", long_value);
    CHECK(os::env_get("Q4_OS_TEST_LONG", v) && v == long_value);
}

// ---------------------------------------------------------------------------------------------------------------
// mapped_file

void test_mapped_file(const std::string & path, uint64_t size, const std::string & dir, const std::string & tag) {
    {
        os::mapped_file m(path);
        CHECK(m.size() == size);
        CHECK(m.path() == path);
        CHECK(m.data() != nullptr && same_as_pattern(m.data(), 0, (size_t) size));
        const os::access_hint hints[] = { os::access_hint::sequential, os::access_hint::random,
                                          os::access_hint::willneed, os::access_hint::normal,
                                          os::access_hint::dontneed };
        for (const os::access_hint h : hints) {
            const bool whole = m.advise(0, 0, h);
            const bool part  = m.advise(4097, 100000, h);
#if defined(_WIN32)
            // Windows has willneed (Windows 8 and later) and dontneed; the others are chosen at open
            if (h == os::access_hint::dontneed) {
                CHECK(whole && part);
            }
            (void) whole;
            (void) part;
#else
            CHECK(whole && part);
#endif
        }
        // dontneed drops pages from memory, never the data
        CHECK(same_as_pattern(m.data(), 0, (size_t) size));
        CHECK(!m.advise(size, 10, os::access_hint::willneed));       // past the end
        (void) m.advise(size - 1, 1000000, os::access_hint::willneed);  // clamped to the file
    }
    for (const os::access_hint h : { os::access_hint::sequential, os::access_hint::random, os::access_hint::willneed }) {
        os::mapped_file m(path, h);
        CHECK(m.size() == size && same_as_pattern(m.data() + size / 2, size / 2, 4096));
    }
    // an empty file maps to nothing
    const std::string empty = dir + sep + "q4os-" + tag + "-empty.bin";
    CHECK(write_file(empty, ""));
    g_cleanup.push_back(empty);
    {
        os::mapped_file m(empty);
        CHECK(m.size() == 0 && m.data() == nullptr);
        CHECK(!m.advise(0, 0, os::access_hint::willneed));
    }
    // errors name the path
    std::string msg;
    const std::string missing = dir + sep + "q4os-" + tag + "-missing.bin";
    CHECK(throws_os_error([&] { os::mapped_file m(missing); }, &msg) && contains(msg, missing));
    CHECK(throws_os_error([&] { os::mapped_file m(dir); }, &msg));

    // a real GGUF, when the tiny models are there: the mapping and stdio read the same bytes
    const std::string gguf = "bench/qwen4moe/q4tiny-full.gguf";
    if (os::file_exists(gguf)) {
        os::mapped_file m(gguf, os::access_hint::random);
        std::string     bytes;
        CHECK(read_file(gguf, bytes) && bytes.size() == m.size());
        CHECK(m.size() > 4 && std::memcmp(m.data(), "GGUF", 4) == 0);
        CHECK(!bytes.empty() && std::memcmp(m.data(), bytes.data(), bytes.size()) == 0);
    } else {
        std::printf("  mapped_file: %s absent (tools/qwen4/make_tiny_gguf.py makes it): that part skipped\n",
                    gguf.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// direct_file

// n bytes at off through f into a misaligned destination, checked against the pattern
bool read_and_check(os::direct_file & f, uint64_t size, uint64_t off, size_t n, size_t misalign,
                    std::vector<uint8_t> & buf) {
    if (buf.size() < n + misalign + 1) {
        buf.resize(n + misalign + 1);
    }
    uint8_t *      dst  = buf.data() + misalign;
    const size_t   got  = f.read(dst, n, off);
    const uint64_t want = off >= size ? 0 : std::min<uint64_t>(n, size - off);
    if (got != want) {
        std::fprintf(stderr, "  read(%zu at %llu) gave %zu bytes, expected %llu\n", n, (unsigned long long) off, got,
                     (unsigned long long) want);
        return false;
    }
    return same_as_pattern(dst, off, got);
}

void report_direct(const char * what, const os::direct_file & f) {
    std::printf("  %s: %s, alignment %zu%s%s\n", what, f.direct() ? "direct" : "buffered", f.alignment(),
                f.fallback_reason().empty() ? "" : ", fallback: ", f.fallback_reason().c_str());
}

void test_direct_file(const std::string & path, uint64_t size, const std::string & dir, const std::string & tag) {
    std::vector<uint8_t> buf;
    std::mt19937_64      rng(20261204);
    {
        os::direct_file f(path);
        report_direct("direct_file", f);
        CHECK(f.size() == size && f.path() == path);
        const bool started_direct = f.direct();
        if (started_direct) {
            const size_t a = f.alignment();
            CHECK(a >= 512 && (a & (a - 1)) == 0);
        } else {
            CHECK(f.alignment() == 1 && !f.fallback_reason().empty());
        }
        // the whole file into a page-aligned buffer: the copy-free path
        os::host_buffer hb((size_t) size + 65536);
        CHECK(f.read(hb.data(), (size_t) size, 0) == size);
        CHECK(same_as_pattern(static_cast<const uint8_t *>(hb.data()), 0, (size_t) size));
        // aligned offset and buffer, a length that is not a whole number of blocks
        CHECK(f.read(hb.data(), 3 * 4096 + 5, 8192) == 3 * 4096 + 5);
        CHECK(same_as_pattern(static_cast<const uint8_t *>(hb.data()), 8192, 3 * 4096 + 5));
        // anything else: lengths around the block sizes and past the bounce buffer, offsets past the end
        const size_t lengths[] = { 0, 1, 7, 511, 512, 513, 4095, 4096, 4097, 65539, (size_t) (1536 * KiB) + 5 };
        int          bad       = 0;
        for (int i = 0; i < 400; ++i) {
            const uint64_t off      = rng() % (size + 9000);
            const size_t   n        = lengths[rng() % (sizeof lengths / sizeof lengths[0])];
            const size_t   misalign = (size_t) (rng() % 64);
            bad += read_and_check(f, size, off, n, misalign, buf) ? 0 : 1;
        }
        CHECK_MSG(bad == 0, "%d of 400 random reads were wrong", bad);
        CHECK(read_and_check(f, size, size, 100, 3, buf));        // at the end: nothing
        CHECK(read_and_check(f, size, size - 10, 100, 3, buf));   // across the end
        CHECK(read_and_check(f, size, 0, (size_t) size, 1, buf));  // the whole file, misaligned
        if (started_direct && !f.direct()) {
            CHECK(!f.fallback_reason().empty());  // the file system refused the reads themselves
            report_direct("direct_file after the reads", f);
        }
        uint64_t win_off = 0;
        size_t   win_len = 0;
        os::direct_file::window(5000, 100, 4096, win_off, win_len);
        CHECK(win_off == 4096 && win_len == 4096);
        os::direct_file::window(4095, 2, 4096, win_off, win_len);
        CHECK(win_off == 0 && win_len == 8192);
        os::direct_file::window(8192, 4096, 4096, win_off, win_len);
        CHECK(win_off == 8192 && win_len == 4096);
        os::direct_file::window(77, 5, 0, win_off, win_len);
        CHECK(win_off == 77 && win_len == 5);
        for (int i = 0; i < 1000; ++i) {
            const uint64_t off = rng() % (1ULL << 40);
            const size_t   n   = (size_t) (rng() % (1 << 22));
            const size_t   a   = size_t(512) << (rng() % 5);
            os::direct_file::window(off, n, a, win_off, win_len);
            if (!(win_off <= off && off + n <= win_off + win_len && win_off % a == 0 && win_len % a == 0 &&
                  win_len < n + 2 * a)) {
                ++bad;
            }
        }
        CHECK(bad == 0);
    }
    // buffered from the start
    {
        os::direct_options o;
        o.direct = false;
        os::direct_file f(path, o);
        CHECK(!f.direct() && f.alignment() == 1 && f.fallback_reason().empty());
        CHECK(read_and_check(f, size, 12345, 100000, 5, buf));
    }
    // the system refuses direct I/O at open: buffered, with the reason
    os::testing::set_faults(os::testing::fault_direct_open);
    {
        os::direct_file f(path);
        CHECK(!f.direct() && contains(f.fallback_reason(), "simulated"));
        CHECK(read_and_check(f, size, 4096, 70000, 0, buf));
    }
    // ... or refuses the first read: that read and every later one go through the page cache
    os::testing::set_faults(os::testing::fault_direct_read);
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        CHECK(read_and_check(f, size, 0, 200000, 0, buf));
        if (was_direct) {
            CHECK(!f.direct() && contains(f.fallback_reason(), "simulated"));
        }
        os::testing::set_faults(0);
        CHECK(read_and_check(f, size, 1, 300000, 7, buf));
    }
    // ... or answers short before the end of the file (a network file system): the same
    os::testing::set_faults(os::testing::fault_direct_short);
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        CHECK(read_and_check(f, size, 8192, 500000, 0, buf));
        if (was_direct) {
            CHECK(!f.direct() && contains(f.fallback_reason(), "before the end of the file"));
        }
        CHECK(read_and_check(f, size, size - 5000, 5000, 0, buf));  // up to the end
    }
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        CHECK(read_and_check(f, size, size - 4096 - 77, 4096 + 77, 0, buf));  // reaches the end: no fallback
        if (was_direct) {
            CHECK(f.direct());
        }
    }
    os::testing::set_faults(0);
    // several threads at once, and the fallback taken while they read
    {
        os::direct_file  f(path);
        const bool       was_direct = f.direct();
        std::atomic<int> wrong{ 0 };
        const auto       phase      = [&](unsigned seed) {
            std::vector<std::thread> threads;
            for (unsigned t = 0; t < 4; ++t) {
                threads.emplace_back([&, t] {
                    std::mt19937_64      r(seed * 31 + t);
                    std::vector<uint8_t> b;
                    for (int i = 0; i < 150; ++i) {
                        const uint64_t off = r() % size;
                        const size_t   n   = (size_t) (r() % (300 * KiB)) + 1;
                        if (!read_and_check(f, size, off, n, (size_t) (r() % 16), b)) {
                            ++wrong;
                        }
                    }
                });
            }
            for (std::thread & th : threads) {
                th.join();
            }
        };
        phase(1);
        os::testing::set_faults(os::testing::fault_direct_read);
        phase(2);
        os::testing::set_faults(0);
        CHECK_MSG(wrong.load() == 0, "%d threaded reads were wrong", wrong.load());
        if (was_direct) {
            CHECK(!f.direct());
        }
    }
    // an offset at or past the end reads nothing, however large (2^63 and up would be a negative off_t, which the
    // kernel answers with the EINVAL that otherwise means "no direct I/O"), and the file stays as it was
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        os::host_buffer hb(64 * KiB);
        CHECK(f.read(hb.data(), 4096, size) == 0);
        CHECK(f.read(hb.data(), 4096, (uint64_t(1) << 63) + 4096) == 0);
        CHECK(f.read(hb.data(), 4096, ~(uint64_t) 0) == 0);
        CHECK(f.read(hb.data(), 4096, size + 4096 - size % 4096) == 0);
        CHECK(f.direct() == was_direct);
        if (was_direct) {
            CHECK(f.fallback_reason().empty());
        }
        CHECK(read_and_check(f, size, size - 3, 4096, 0, buf));  // the last 3 bytes, and nothing past them
    }
    // the caller's memory refuses a direct read (memory a driver mapped): that read goes through the page cache, and
    // the file stays direct
    os::testing::set_faults(os::testing::fault_direct_memory);
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        os::host_buffer hb(256 * KiB + 4096);
        CHECK(f.read(hb.data(), 256 * KiB, 3 * 4096) == 256 * KiB);  // aligned: straight into the caller's memory
        CHECK(same_as_pattern(static_cast<const uint8_t *>(hb.data()), 3 * 4096, 256 * KiB));
        CHECK(read_and_check(f, size, 1000, 70000, 3, buf));  // unaligned: the bounce buffer, which is not refused
        CHECK(f.direct() == was_direct);
        if (was_direct) {
            CHECK(f.fallback_reason().empty());
        }
    }
    os::testing::set_faults(0);
    // memory that cannot be written at all: the read fails with os_error (no crash), and the file stays direct
    {
        os::direct_file f(path);
        const bool      was_direct = f.direct();
        const size_t    len        = 64 * KiB;
#if defined(_WIN32)
        void * ro = VirtualAlloc(nullptr, len, MEM_RESERVE | MEM_COMMIT, PAGE_READONLY);
#else
        void * ro = ::mmap(nullptr, len, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ro == MAP_FAILED) {
            ro = nullptr;
        }
#endif
        if (ro) {
            std::string msg;
            CHECK_MSG(throws_os_error([&] { f.read(ro, len, 0); }, &msg) && contains(msg, path),
                      "a read into read-only memory: %s", msg.c_str());
            CHECK(f.direct() == was_direct);
#if defined(_WIN32)
            VirtualFree(ro, 0, MEM_RELEASE);
#else
            ::munmap(ro, len);
#endif
            CHECK(read_and_check(f, size, 4096, 100000, 0, buf));
        }
    }
    std::string msg;
    const std::string missing = dir + sep + "q4os-" + tag + "-missing.bin";
    CHECK(throws_os_error([&] { os::direct_file f(missing); }, &msg) && contains(msg, missing));
#if defined(__linux__)
    // tmpfs: direct I/O since Linux 6.6, refused before; either way the bytes are right
    if (os::file_exists("/dev/shm")) {
        const std::string shm = "/dev/shm/q4os-" + tag + ".bin";
        if (write_pattern(shm, 300000)) {
            g_cleanup.push_back(shm);
            os::direct_file f(shm);
            report_direct("direct_file on tmpfs", f);
            CHECK(read_and_check(f, 300000, 1000, 250000, 3, buf));
            CHECK(read_and_check(f, 300000, 0, 300000, 0, buf));
        }
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Symbolic links count as their targets (a model in a Hugging Face cache snapshot is a link into blobs/)

bool make_symlink(const std::string & link, const std::string & target) {
#if defined(_WIN32)
    // Developer Mode or the symbolic-link privilege is needed: SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE asks for
    // the first (Windows 10 1703 and later)
    std::u16string l;
    std::u16string t;
    if (!os::utf8_to_utf16(link, l) || !os::utf8_to_utf16(target, t)) {
        return false;
    }
    const std::wstring wl(l.begin(), l.end());
    const std::wstring wt(t.begin(), t.end());
    if (CreateSymbolicLinkW(wl.c_str(), wt.c_str(), 0x2) == 0) {
        return false;
    }
    return GetFileAttributesW(wl.c_str()) != INVALID_FILE_ATTRIBUTES;  // (Wine answers success and makes none)
#else
    return ::symlink(target.c_str(), link.c_str()) == 0;
#endif
}

void test_links(const std::string & target, uint64_t size, const std::string & dir, const std::string & tag) {
    const std::string link = dir + sep + "q4os-" + tag + "-link.bin";
    if (!make_symlink(link, target)) {
        std::printf("  links: the system refused to create a symbolic link: skipped\n");
        return;
    }
    g_cleanup.push_back(link);
    uint64_t sz = 0;
    CHECK(os::file_exists(link));
    CHECK_MSG(os::file_size(link, sz) && sz == size, "file_size through a link gave %llu", (unsigned long long) sz);
    {
        os::mapped_file m(link);
        CHECK(m.size() == size && same_as_pattern(m.data(), 0, 4096));
    }
    {
        os::direct_file      f(link);
        std::vector<uint8_t> buf;
        CHECK(f.size() == size && read_and_check(f, size, 100, 5000, 1, buf));
    }
    // a link whose target is missing does not exist, as for stat()
    const std::string dangling = dir + sep + "q4os-" + tag + "-dangling.bin";
    if (make_symlink(dangling, dir + sep + "q4os-" + tag + "-nowhere.bin")) {
        g_cleanup.push_back(dangling);
        std::string why;
        CHECK(!os::file_exists(dangling));
        CHECK(!os::file_size(dangling, sz, &why) && !why.empty());
    }
    std::printf("  links: file_size and the openers follow a symbolic link\n");
}

#if !defined(_WIN32)
// A FIFO (or a device) is refused at once, never waited on: open() of a FIFO without a writer blocks unless O_NONBLOCK
void test_fifo(const std::string & dir, const std::string & tag) {
    const std::string fifo = dir + "/q4os-" + tag + ".fifo";
    if (::mkfifo(fifo.c_str(), 0600) != 0) {
        std::printf("  fifo: mkfifo refused (%s): skipped\n", std::strerror(errno));
        return;
    }
    g_cleanup.push_back(fifo);
    // if an open does wait for a writer, one comes after 5 s (so that the test ends) and the check below fails
    std::atomic<bool> done{ false };
    std::atomic<bool> rescued{ false };
    std::thread       watchdog([&] {
        for (int i = 0; i < 500 && !done.load(); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load()) {
            rescued.store(true);
            const int w = ::open(fifo.c_str(), O_WRONLY | O_NONBLOCK);  // lets a reader blocked in open() go on
            if (w >= 0) {
                ::close(w);
            }
        }
    });
    std::string msg;
    CHECK_MSG(throws_os_error([&] { os::mapped_file m(fifo); }, &msg) && contains(msg, "not a regular file"), "%s",
              msg.c_str());
    CHECK_MSG(throws_os_error([&] { os::direct_file f(fifo); }, &msg) && contains(msg, "not a regular file"), "%s",
              msg.c_str());
    os::direct_options buffered;
    buffered.direct = false;
    CHECK_MSG(throws_os_error([&] { os::direct_file f(fifo, buffered); }, &msg) && contains(msg, "not a regular file"),
              "%s", msg.c_str());
    uint64_t sz = 0;
    CHECK(os::file_exists(fifo) && !os::file_size(fifo, sz));
    done.store(true);
    watchdog.join();
    CHECK_MSG(!rescued.load(), "an open waited on the FIFO for a writer");
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// A file over 4 GiB, and a short relative path under a deep current directory

// A sparse file of size bytes with the pattern in the parts {offset, length} and holes elsewhere (a few MiB on disk).
// false, with no file left and why set, when the file system refuses sparse files.
bool write_sparse(const std::string & path, uint64_t size, const std::vector<std::pair<uint64_t, size_t>> & parts,
                  std::string & why) {
    std::vector<uint8_t> b;
    bool                 ok = false;
#if defined(_WIN32)
    std::u16string w16;
    if (!os::utf8_to_utf16(path, w16)) {
        why = "not UTF-8";
        return false;
    }
    const std::wstring w(w16.begin(), w16.end());
    const HANDLE       h =
        CreateFileW(w.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        why = "CreateFileW: Windows error " + std::to_string(GetLastError());
        return false;
    }
    DWORD         ret = 0;
    LARGE_INTEGER li;
    li.QuadPart = (LONGLONG) size;
    ok          = DeviceIoControl(h, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &ret, nullptr) &&
         SetFilePointerEx(h, li, nullptr, FILE_BEGIN) && SetEndOfFile(h);
    for (size_t k = 0; ok && k < parts.size(); ++k) {
        b.resize(parts[k].second);
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = pat(parts[k].first + i);
        }
        DWORD done  = 0;
        li.QuadPart = (LONGLONG) parts[k].first;
        ok          = SetFilePointerEx(h, li, nullptr, FILE_BEGIN) &&
             WriteFile(h, b.data(), (DWORD) b.size(), &done, nullptr) && done == b.size();
    }
    if (!ok) {
        why = "Windows error " + std::to_string(GetLastError());
    }
    CloseHandle(h);
#else
    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
    if (fd < 0) {
        why = std::string("open: ") + std::strerror(errno);
        return false;
    }
    ok = ::ftruncate(fd, (off_t) size) == 0;
    for (size_t k = 0; ok && k < parts.size(); ++k) {
        b.resize(parts[k].second);
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = pat(parts[k].first + i);
        }
        ok = ::pwrite(fd, b.data(), b.size(), (off_t) parts[k].first) == (ssize_t) b.size();
    }
    if (!ok) {
        why = std::strerror(errno);
    }
    struct stat st;
    if (ok && (::fstat(fd, &st) != 0 || (uint64_t) st.st_blocks * 512 > size / 4)) {
        ok  = false;  // the holes take room: not a sparse file
        why = "the file system fills the holes";
    }
    ::close(fd);
#endif
    if (!ok) {
        os::remove_file(path);
    }
    return ok;
}

// Reads across the 4 GiB line (OVERLAPPED OffsetHigh on Windows) and the 64-bit sizes (win_stat, GetFileSizeEx, fstat)
void test_large_file(const std::string & dir, const std::string & tag) {
    if (sizeof(void *) < 8) {
        std::printf("  large file: a 32-bit build cannot map 5 GiB: skipped\n");
        return;
    }
    const std::string path = dir + sep + "q4os-" + tag + "-big.bin";
    const uint64_t    size = 5 * GiB + 4321;  // an end that is not aligned
    const uint64_t    line = 4 * GiB;
    const std::vector<std::pair<uint64_t, size_t>> parts = {
        { line - 256 * KiB, (size_t) (512 * KiB) },
        { size - 64 * KiB,  (size_t) (64 * KiB)  }
    };
    std::string why;
    if (!write_sparse(path, size, parts, why)) {
        std::printf("  large file: no sparse file here (%s): skipped\n", why.c_str());
        return;
    }
    g_cleanup.push_back(path);
    uint64_t got = 0;
    CHECK(os::file_size(path, got) && got == size);
    std::vector<uint8_t> buf;
    for (int pass = 0; pass < 2; ++pass) {
        os::direct_options o;
        o.direct = pass == 0;
        os::direct_file f(path, o);
        CHECK(f.size() == size);
        CHECK(read_and_check(f, size, line - 4096, 8192, 0, buf));    // aligned, across the line
        CHECK(read_and_check(f, size, line - 1000, 5000, 3, buf));    // misaligned, across it
        CHECK(read_and_check(f, size, line, 4096, 0, buf));           // at it
        CHECK(read_and_check(f, size, line + 1, 200000, 1, buf));     // past it, misaligned
        CHECK(read_and_check(f, size, size - 10000, 20000, 5, buf));  // across the end
        if (pass == 0) {
            report_direct("direct_file over 4 GiB", f);
        }
    }
    os::mapped_file m(path);
    CHECK(m.size() == size);
    CHECK(same_as_pattern(m.data() + (line - 1000), line - 1000, 5000));
    CHECK(same_as_pattern(m.data() + (size - 10000), size - 10000, 10000));
    std::printf("  large file: a sparse 5 GiB file read and mapped across the 4 GiB line\n");
}

// The current directory moved for one check, and put back (with the check's file and directory deleted) however the
// check ends.
struct deep_cwd {
    std::string deep;
    std::string file;
    bool        made  = false;
    bool        moved = false;
#if defined(_WIN32)
    std::wstring old;

    static std::wstring wide(const std::string & s) {
        std::u16string w;
        os::utf8_to_utf16(s, w);
        return std::wstring(w.begin(), w.end());
    }

    bool enter() {
        made = CreateDirectoryW(wide(deep).c_str(), nullptr) != 0;
        wchar_t     b[4096];
        const DWORD n = GetCurrentDirectoryW(4096, b);
        if (!made || n == 0 || n >= 4096) {
            return false;
        }
        old.assign(b, n);
        moved = SetCurrentDirectoryW(wide(deep).c_str()) != 0;
        return moved;
    }

    ~deep_cwd() {
        if (moved) {
            SetCurrentDirectoryW(old.c_str());
        }
        if (made) {
            os::remove_file(deep + sep + file);
            RemoveDirectoryW(wide(deep).c_str());
        }
    }
#else
    std::string old;

    bool enter() {
        made = ::mkdir(deep.c_str(), 0700) == 0;
        char b[4096];
        if (!made || !::getcwd(b, sizeof b)) {
            return false;
        }
        old   = b;
        moved = ::chdir(deep.c_str()) == 0;
        return moved;
    }

    ~deep_cwd() {
        if (moved && ::chdir(old.c_str()) != 0) {
            std::fprintf(stderr, "  cannot go back to %s\n", old.c_str());
        }
        if (made) {
            os::remove_file(deep + sep + file);
            ::rmdir(deep.c_str());
        }
    }
#endif
};

// A short relative name whose full path passes MAX_PATH (the deep directory, about 200 characters, plus the name): it
// too goes out in the \\?\ form on Windows
void test_deep_cwd(const std::string & dir, const std::string & tag) {
    deep_cwd c;
    c.deep = dir + sep + "q4os-" + tag + "-";
    c.deep.append(c.deep.size() < 200 ? 200 - c.deep.size() : 1, 'D');
    c.file = "q4os-rel-" + std::string(115, 'R') + ".bin";
    if (!c.enter()) {
        std::printf("  deep cwd: cannot make or enter %s: skipped\n", c.deep.c_str());
        return;
    }
    CHECK(c.deep.size() + 1 + c.file.size() > 260);
    CHECK(write_pattern(c.file, 70000));
    uint64_t got = 0;
    CHECK(os::file_size(c.file, got) && got == 70000);
    {
        os::mapped_file m(c.file);
        CHECK(m.size() == 70000 && same_as_pattern(m.data(), 0, 70000));
        os::direct_file      f(c.file);
        std::vector<uint8_t> buf;
        CHECK(read_and_check(f, 70000, 5, 60000, 1, buf));
    }
    CHECK(os::remove_file(c.file) && !os::file_exists(c.file));
    std::printf("  deep cwd: a %zu-character relative name under a %zu-character current directory\n",
                c.file.size(), c.deep.size());
}

// ---------------------------------------------------------------------------------------------------------------
// Host memory

bool all_zero(const void * p, size_t n) {
    const uint8_t * b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        if (b[i] != 0) {
            return false;
        }
    }
    return true;
}

void test_host_buffer() {
    const size_t ps = os::page_size();
    CHECK(ps >= 4096 && (ps & (ps - 1)) == 0);
    {
        os::host_buffer e;
        CHECK(e.data() == nullptr && e.size() == 0 && !e.locked() && e.numa_node() == -1);
        os::host_buffer z(0);
        CHECK(z.data() == nullptr && z.size() == 0);
    }
    {
        os::host_buffer b(100000);
        CHECK(b.data() != nullptr && b.size() == 100000 && !b.locked() && b.note().empty());
        CHECK(reinterpret_cast<uintptr_t>(b.data()) % ps == 0);
        CHECK(all_zero(b.data(), b.size()));
        std::memset(b.data(), 0x5A, b.size());
        void *          p = b.data();
        os::host_buffer c(std::move(b));
        CHECK(c.data() == p && c.size() == 100000 && b.data() == nullptr && b.size() == 0);
        os::host_buffer d;
        d = std::move(c);
        CHECK(d.data() == p && c.data() == nullptr && static_cast<uint8_t *>(d.data())[99999] == 0x5A);
        d = os::host_buffer(5000);  // the old buffer is freed
        CHECK(d.size() == 5000 && all_zero(d.data(), 5000));
        d.reset();
        CHECK(d.data() == nullptr && d.size() == 0);
    }
    const os::memory_info mi = os::query_memory();
    // page-locked
    {
        os::host_alloc_options o;
        o.lock = true;
        os::host_buffer b(MiB, o);
        std::printf("  host_buffer 1 MiB locked: %s%s%s\n", b.locked() ? "yes" : "no", b.note().empty() ? "" : ", ",
                    b.note().c_str());
        CHECK(b.locked() == b.note().empty());
#if defined(_WIN32)
        CHECK(b.locked());
        (void) mi;
#else
        if (mi.lock_limit >= 4 * MiB) {
            CHECK(b.locked());  // the limit allows it
        }
#endif
        std::memset(b.data(), 1, b.size());
    }
#if !defined(_WIN32)
    // over RLIMIT_MEMLOCK: still a buffer, pageable, and the note names the limit
    if (mi.lock_limit < 256 * MiB) {
        os::host_alloc_options o;
        o.lock = true;
        os::host_buffer b((size_t) mi.lock_limit + 2 * MiB, o);
        CHECK(!b.locked() && contains(b.note(), "RLIMIT_MEMLOCK"));
        CHECK(b.data() != nullptr);
    } else {
        std::printf("  host_buffer: page locking is not limited here (CAP_IPC_LOCK or no RLIMIT_MEMLOCK): the "
                    "over-the-limit fallback is covered by the simulated refusal only\n");
    }
#endif
    os::testing::set_faults(os::testing::fault_lock);
    {
        os::host_alloc_options o;
        o.lock = true;
        os::host_buffer b(MiB, o);
        CHECK(!b.locked() && contains(b.note(), "simulated") && b.data() != nullptr);
    }
    os::testing::set_faults(0);
    // NUMA placement: node 0 exists everywhere
    {
        os::host_alloc_options o;
        o.numa_node = 0;
        o.populate  = true;
        os::host_buffer b(4 * MiB, o);
        const int       page_node = os::numa_node_of_page(b.data());
        std::printf("  host_buffer on node 0: %s%s%s; first page on node %d\n",
                    b.numa_node() == 0 ? "placed" : "not placed", b.note().empty() ? "" : ", ", b.note().c_str(),
                    page_node);
        if (b.numa_node() == 0) {
            CHECK(!contains(b.note(), "NUMA"));
            CHECK(page_node == 0 || page_node == -1);
        } else {
            CHECK(b.numa_node() == -1 && contains(b.note(), "NUMA node 0"));
        }
        CHECK(all_zero(b.data(), b.size()));
    }
    {
        os::host_alloc_options o;
        o.numa_node = 4000;  // no machine has it
        os::host_buffer b(MiB, o);
        CHECK(b.data() != nullptr && b.numa_node() == -1 && contains(b.note(), "NUMA node 4000"));
    }
    os::testing::set_faults(os::testing::fault_numa);
    {
        os::host_alloc_options o;
        o.numa_node = 0;
        os::host_buffer b(MiB, o);
        CHECK(b.numa_node() == -1 && contains(b.note(), "simulated"));
    }
    os::testing::set_faults(0);
    // the NUMA-local helper: the calling thread's node on a NUMA machine, the system's placement on one node; a node
    // given in the options wins
    {
        const size_t    nodes = os::numa_nodes().size();
        const int       here  = os::current_numa_node();
        os::host_buffer b     = os::local_host_buffer(2 * MiB);
        CHECK(b.data() != nullptr && b.size() == 2 * MiB && all_zero(b.data(), b.size()));
        if (nodes <= 1 || here < 0) {
            CHECK(b.numa_node() == -1 && b.note().empty());
        } else {
            CHECK_MSG(b.numa_node() == here || contains(b.note(), "NUMA node"), "node %d, note %s", b.numa_node(),
                      b.note().c_str());
        }
        os::host_alloc_options o;
        o.numa_node             = 0;
        const os::host_buffer c = os::local_host_buffer(MiB, o);
        CHECK(c.numa_node() == 0 || contains(c.note(), "NUMA node 0"));
    }
    {
        os::host_alloc_options o;
        o.huge_pages = true;
        o.populate   = true;
        os::host_buffer b(8 * MiB, o);
        CHECK(b.data() != nullptr && all_zero(b.data(), b.size()));
    }
    // what cannot be had is refused with the size in the message (on Windows by the commit check, before trying)
    std::string msg;
    CHECK(throws_os_error([] { os::host_buffer b((size_t) 1 << 50); }, &msg) && contains(msg, "cannot allocate") &&
          contains(msg, "1024.0 TiB"));
    std::printf("  host_buffer(1 PiB): %s\n", msg.c_str());
#if defined(_WIN32)
    CHECK(contains(msg, "commit limit"));
#endif
    CHECK(throws_os_error([] {
        os::host_alloc_options o;
        o.check_commit = false;
        os::host_buffer b((size_t) 1 << 50, o);
    }));
    CHECK(throws_os_error([] { os::host_buffer b(~(size_t) 0); }, &msg) && contains(msg, "too large"));
}

void test_commit() {
    // Windows' numbers: 32 GiB RAM, a page file of 8 GiB, 6 GiB of commit left
    os::commit_info w;
    w.known     = true;
    w.enforced  = true;
    w.windows   = true;
    w.ram_total = 32 * GiB;
    w.limit     = 40 * GiB;
    w.available = 6 * GiB;
    CHECK(os::check_commit(4 * GiB, w).fits);  // 4 GiB + 1 GiB headroom
    CHECK(os::check_commit(5 * GiB, w).fits);
    os::commit_verdict v = os::check_commit(5 * GiB + 1, w);
    CHECK(!v.fits && v.shortfall == 1 && v.pagefile_hint == 9 * GiB);
    v = os::check_commit(12 * GiB, w);
    CHECK(!v.fits && v.shortfall == 7 * GiB && v.pagefile_hint == 15 * GiB);
    CHECK_MSG(contains(v.message, "12.0 GiB") && contains(v.message, "commit limit has 6.0 GiB left of 40.0 GiB") &&
                  contains(v.message, "page file of 15 GB (15360 MB") && contains(v.message, "Virtual memory"),
              "%s", v.message.c_str());
    std::printf("  check_commit (Windows): %s\n", v.message.c_str());
    CHECK(os::check_commit(6 * GiB, w, 0).fits);
    CHECK(!os::check_commit(6 * GiB + 1, w, 0).fits);
    v = os::check_commit(GiB << 20, w);  // 1 PiB: past the largest page file Windows manages (3 times RAM)
    CHECK(!v.fits && contains(v.message, "lower the RAM caps") && !contains(v.message, "page file of"));
    CHECK(v.pagefile_hint == 0);  // nothing for INFO pagefile_hint_gb to suggest
    v = os::check_commit(85 * GiB, w);  // a page file of 88 GB: within 3 times RAM (96 GiB), still suggested
    CHECK_MSG(!v.fits && v.pagefile_hint == 88 * GiB && contains(v.message, "page file of 88 GB"), "%s",
              v.message.c_str());
    v = os::check_commit(93 * GiB, w);  // 96 GB: exactly 3 times RAM
    CHECK(!v.fits && v.pagefile_hint == 96 * GiB);
    v = os::check_commit(94 * GiB, w);  // 97 GB: past it
    CHECK(!v.fits && v.pagefile_hint == 0 && contains(v.message, "lower the RAM caps"));
    v = os::check_commit(~(uint64_t) 0, w);  // no overflow
    CHECK(!v.fits && v.shortfall == ~(uint64_t) 0 - 6 * GiB);
    CHECK_MSG(v.pagefile_hint == 0 && contains(v.message, "lower the RAM caps") && !contains(v.message, "page file of"),
              "%s", v.message.c_str());  // page file + shortfall would wrap past 2^64
    w.ram_total = 0;                     // RAM unknown: the 3-times-RAM cap is off, the saturation still holds
    v           = os::check_commit(~(uint64_t) 0 - 8 * GiB, w);
    CHECK(!v.fits && v.pagefile_hint == 0 && contains(v.message, "lower the RAM caps"));
    w.ram_total = 32 * GiB;
    // Linux in strict overcommit
    os::commit_info l;
    l.known     = true;
    l.enforced  = true;
    l.limit     = 8 * GiB;
    l.available = 2 * GiB;
    v           = os::check_commit(4 * GiB, l);
    CHECK(!v.fits && v.pagefile_hint == 0 && contains(v.message, "vm.overcommit_memory=2"));
    l.enforced = false;
    CHECK(os::check_commit(400 * GiB, l).fits);
    CHECK(os::check_commit(400 * GiB, os::commit_info()).fits);  // unknown: never refused

    const os::commit_info c = os::query_commit();
#if defined(_WIN32)
    CHECK(c.known && c.enforced && c.windows && c.limit > 0 && c.available <= c.limit);
#elif defined(__linux__)
    std::string oc;
    std::FILE * f = std::fopen("/proc/sys/vm/overcommit_memory", "rb");
    if (f) {
        char b[16] = { 0 };
        oc         = std::fgets(b, sizeof b, f) ? b : "";
        std::fclose(f);
    }
    CHECK(c.known && c.limit > 0 && c.available <= c.limit && c.ram_total > 0);
    CHECK(c.enforced == (!oc.empty() && oc[0] == '2'));
#endif
}

void test_memory() {
    const os::memory_info m = os::query_memory();
    std::printf("  memory: RAM %s, available %s, lock limit %s, cgroup limit %s (%s used), usable %s\n",
                os::format_bytes(m.ram_total).c_str(), os::format_bytes(m.ram_available).c_str(),
                m.lock_limit == ~(uint64_t) 0 ? "unlimited" : os::format_bytes(m.lock_limit).c_str(),
                m.cgroup_limit ? os::format_bytes(m.cgroup_limit).c_str() : "none",
                os::format_bytes(m.cgroup_used).c_str(), os::format_bytes(os::usable_ram(m)).c_str());
    CHECK(m.ram_total > 0 && m.ram_available > 0 && m.ram_available <= m.ram_total && m.ram_available_known);
    CHECK(m.commit.ram_available_known == m.ram_available_known);
    CHECK(m.wsl == os::wsl_version());
    CHECK(m.cgroup_limit > 0 || m.cgroup_used == 0);
    CHECK(os::usable_ram(m) <= m.ram_available);

    const auto mem = [](uint64_t total, uint64_t avail) {
        os::memory_info x;
        x.ram_total     = total;
        x.ram_available = avail;
        return x;
    };
    os::pin_budget b = os::pin_budget_for(mem(64 * GiB, 48 * GiB));  // headroom 8 GiB (an eighth)
    CHECK_MSG(b.bytes == 40 * GiB && contains(b.why, "less 8.0 GiB"), "%s", b.why.c_str());
    b = os::pin_budget_for(mem(16 * GiB, 12 * GiB));  // headroom 4 GiB (the floor)
    CHECK(b.bytes == 8 * GiB);
    b = os::pin_budget_for(mem(8 * GiB, 3 * GiB));
    CHECK(b.bytes == 0);
    b = os::pin_budget_for(mem(0, 0));
    CHECK(b.bytes == 0 && contains(b.why, "unknown"));
    b = os::pin_budget_for(mem(64 * GiB, 48 * GiB + 123457));
    CHECK(b.bytes % MiB == 0 && b.bytes == 40 * GiB);
    os::memory_info x = mem(32 * GiB, 30 * GiB);
    x.wsl             = 2;
    b                 = os::pin_budget_for(x);
    CHECK_MSG(b.bytes == os::wsl_pin_cap && contains(b.why, "WSL2"), "%s", b.why.c_str());
    x                    = mem(64 * GiB, 48 * GiB);
    x.commit.known       = true;
    x.commit.enforced    = true;
    x.commit.windows     = true;
    x.commit.available   = 10 * GiB;
    b                    = os::pin_budget_for(x);
    CHECK_MSG(b.bytes == 9 * GiB && contains(b.why, "commit"), "%s", b.why.c_str());
    x              = mem(64 * GiB, 48 * GiB);
    x.cgroup_limit = 16 * GiB;
    x.cgroup_used  = 6 * GiB;
    CHECK(os::usable_ram(x) == 10 * GiB);
    b = os::pin_budget_for(x);  // 10 GiB of room less 4 GiB (an eighth of 16 GiB is less than the floor)
    CHECK_MSG(b.bytes == 6 * GiB && contains(b.why, "cgroup"), "%s", b.why.c_str());
    x.cgroup_used = 20 * GiB;  // over the limit already
    CHECK(os::usable_ram(x) == 0 && os::pin_budget_for(x).bytes == 0);
    // no memory available at all (MemAvailable 0 kB under memory pressure) is an answer, not an unknown: nothing pinned
    x = mem(64 * GiB, 0);
    CHECK(os::usable_ram(x) == 0);
    b = os::pin_budget_for(x);
    CHECK_MSG(b.bytes == 0 && contains(b.why, "RAM available 0 B"), "%s", b.why.c_str());
    // a system that reports no available figure: RAM tiers go by the total
    x.ram_available_known = false;
    CHECK(os::usable_ram(x) == 64 * GiB);
    b = os::pin_budget_for(x);
    CHECK_MSG(b.bytes == 56 * GiB && contains(b.why, "no free figure"), "%s", b.why.c_str());
    x.cgroup_limit = 16 * GiB;  // and within a cgroup's room all the same
    x.cgroup_used  = 6 * GiB;
    CHECK(os::usable_ram(x) == 10 * GiB && os::pin_budget_for(x).bytes == 6 * GiB);

    const os::pin_budget here = os::query_pin_budget();
    std::printf("  pin budget here: %s (%s)\n", os::format_bytes(here.bytes).c_str(), here.why.c_str());
    CHECK(here.bytes <= os::usable_ram(os::query_memory()) + 64 * MiB);
}

// ---------------------------------------------------------------------------------------------------------------
// CPUs, affinity and NUMA

bool sorted_unique(const os::cpu_list & l) {
    for (size_t i = 1; i < l.size(); ++i) {
        if (l[i] <= l[i - 1]) {
            return false;
        }
    }
    return true;
}

void test_cpu_lists() {
    os::cpu_list l;
    CHECK(os::parse_cpu_list("0-3,8,10-11\n", l) && l == (os::cpu_list{ 0, 1, 2, 3, 8, 10, 11 }));
    CHECK(os::format_cpu_list(l) == "0-3,8,10-11");
    CHECK(os::parse_cpu_list("5", l) && l == os::cpu_list{ 5 });
    CHECK(os::parse_cpu_list("", l) && l.empty());
    CHECK(os::parse_cpu_list("\n", l) && l.empty());
    CHECK(os::parse_cpu_list("2,1-2,0", l) && l == (os::cpu_list{ 0, 1, 2 }));  // sorted, no duplicates
    CHECK(os::parse_cpu_list("0-127", l) && l.size() == 128);
    for (const char * bad : { "3-1", "1,,2", "1,", ",1", "a", "0-", "-1", "1 2", "4194304", "0-4194304" }) {
        CHECK_MSG(!os::parse_cpu_list(bad, l) && l.empty(), "accepted '%s'", bad);
    }
    CHECK(os::format_cpu_list({}) == "");
    CHECK(os::format_cpu_list({ 7, 1, 2, 3, 3, 9 }) == "1-3,7,9");
    CHECK(os::format_cpu_list({ 64, 65, 66, 127 }) == "64-66,127");
}

// The processor-group arithmetic the Windows calls use, on layouts this machine does not have: two groups of 64 and
// 16 (an 80-CPU machine), two of 40 (Windows splits 80 CPUs evenly), four groups (224 CPUs), empty groups.
void test_groups() {
    const os::group_layout l = os::make_group_layout({ 64, 16 });
    CHECK((l.base == std::vector<int>{ 0, 64 }) && (l.count == std::vector<int>{ 64, 16 }));
    CHECK(os::group_cpu(l, 0, 0) == 0 && os::group_cpu(l, 0, 63) == 63);
    CHECK(os::group_cpu(l, 1, 0) == 64 && os::group_cpu(l, 1, 15) == 79);
    CHECK(os::group_cpu(l, 1, 16) == -1 && os::group_cpu(l, 2, 0) == -1);
    CHECK(os::group_cpu(l, 0, -1) == -1 && os::group_cpu(l, 0, 64) == -1);
    uint16_t g   = 99;
    int      num = -7;
    CHECK(os::split_group_cpu(l, 64, g, num) && g == 1 && num == 0);
    CHECK(os::split_group_cpu(l, 63, g, num) && g == 0 && num == 63);
    CHECK(!os::split_group_cpu(l, 80, g, num) && !os::split_group_cpu(l, -1, g, num));
    for (int c = 0; c < 80; ++c) {
        CHECK_MSG(os::split_group_cpu(l, c, g, num) && os::group_cpu(l, g, num) == c, "CPU %d", c);
    }

    os::cpu_list got;
    os::group_mask_cpus(l, 1, 0x8001, got);
    CHECK((got == os::cpu_list{ 64, 79 }));
    got.clear();
    os::group_mask_cpus(l, 1, ~uint64_t(0), got);  // bits past the group's 16 are ignored
    CHECK(got.size() == 16 && got.front() == 64 && got.back() == 79 && sorted_unique(got));
    got.clear();
    os::group_mask_cpus(l, 0, ~uint64_t(0), got);
    CHECK(got.size() == 64 && got.front() == 0 && got.back() == 63 && sorted_unique(got));
    got.clear();
    os::group_mask_cpus(l, 2, ~uint64_t(0), got);
    CHECK(got.empty());

    // a list that spans groups is cut to the group that holds most of it
    os::group_pick p = os::pick_group(l, { 70, 71, 3 });
    CHECK(p.ok && p.group == 1 && p.mask == ((uint64_t(1) << 6) | (uint64_t(1) << 7)) && p.used == 2 && p.groups == 2);
    CHECK_MSG(contains(p.why, "span 2 processor groups") && contains(p.why, "group 1's 2 were used") &&
                  contains(p.why, "1 left out"),
              "%s", p.why.c_str());
    p = os::pick_group(l, { 65, 64 });
    CHECK(p.ok && p.group == 1 && p.mask == 3 && p.used == 2 && p.groups == 1 && p.why.empty());
    p = os::pick_group(l, { 64, 63 });  // a tie: the lower group
    CHECK(p.ok && p.group == 0 && p.mask == (uint64_t(1) << 63) && p.used == 1 && p.groups == 2);
    p = os::pick_group(l, { 5, 5, 5 });
    CHECK(p.ok && p.group == 0 && p.mask == 32 && p.used == 1 && p.groups == 1 && p.why.empty());
    p = os::pick_group(l, { 3, 80 });
    CHECK(!p.ok && contains(p.why, "CPU 80 does not exist"));
    p = os::pick_group(l, { -1 });
    CHECK(!p.ok && !p.why.empty());
    p = os::pick_group(l, {});
    CHECK(!p.ok && !p.why.empty());

    // 80 CPUs in two groups of 40: group 1 starts at CPU 40
    const os::group_layout h = os::make_group_layout({ 40, 40 });
    CHECK(os::group_cpu(h, 1, 0) == 40 && os::group_cpu(h, 0, 40) == -1 && os::group_cpu(h, 1, 39) == 79);
    CHECK(os::split_group_cpu(h, 40, g, num) && g == 1 && num == 0);
    CHECK(os::split_group_cpu(h, 39, g, num) && g == 0 && num == 39);
    got.clear();
    os::group_mask_cpus(h, 0, ~uint64_t(0), got);
    CHECK(got.size() == 40 && got.back() == 39);
    p = os::pick_group(h, { 0, 1, 2, 40, 41, 42, 43 });
    CHECK(p.ok && p.group == 1 && p.mask == 0xF && p.used == 4 && p.groups == 2 && contains(p.why, "3 left out"));

    // four groups: CPU numbers past 64 bits of mask
    const os::group_layout w = os::make_group_layout({ 64, 64, 64, 32 });
    for (int c = 0; c < 224; ++c) {
        CHECK_MSG(os::split_group_cpu(w, c, g, num) && g == c / 64 && num == c % 64 && os::group_cpu(w, g, num) == c,
                  "CPU %d", c);
    }
    CHECK(!os::split_group_cpu(w, 224, g, num));
    p = os::pick_group(w, { 130, 200, 223 });
    CHECK(p.ok && p.group == 3 && p.mask == ((uint64_t(1) << 8) | (uint64_t(1) << 31)) && p.used == 2);

    // counts are clamped to 0..64; an empty group holds no CPU
    const os::group_layout e = os::make_group_layout({ 100, -3, 8 });
    CHECK((e.count == std::vector<int>{ 64, 0, 8 }) && (e.base == std::vector<int>{ 0, 64, 64 }));
    CHECK(os::split_group_cpu(e, 64, g, num) && g == 2 && num == 0);
    CHECK(os::group_cpu(e, 1, 0) == -1 && os::group_cpu(e, 2, 7) == 71);
    const os::group_layout none = os::make_group_layout({});
    CHECK(os::group_cpu(none, 0, 0) == -1 && !os::split_group_cpu(none, 0, g, num));
    CHECK(!os::pick_group(none, { 0 }).ok);
}

void test_affinity() {
    const int n      = os::cpu_count();
    const int online = os::cpu_count_online();
    std::printf("  cpus: %d online, %d usable, quota %.2f, groups %zu, now on CPU %d (node %d)\n", online, n,
                os::cpu_quota(), os::processor_groups().size(), os::current_cpu(), os::current_numa_node());
    CHECK(n >= 1 && online >= 1 && n <= online);
    CHECK(os::cpu_quota() >= 0.0);

    os::cpu_list saved;
    CHECK(os::thread_affinity(saved) && !saved.empty() && sorted_unique(saved));
#if defined(__linux__)
    CHECK((int) saved.size() == n);
#endif
    const int now = os::current_cpu();
    CHECK(now == -1 || std::binary_search(saved.begin(), saved.end(), now));

    const std::vector<os::cpu_list> groups = os::processor_groups();
    os::cpu_list                    all;
    CHECK(!groups.empty());
    for (const os::cpu_list & g : groups) {
        CHECK(!g.empty() && sorted_unique(g));
#if defined(_WIN32)
        CHECK(g.size() <= 64);  // a Windows group; elsewhere the one entry holds every CPU online (80 on a big box)
#endif
        all.insert(all.end(), g.begin(), g.end());
    }
    std::sort(all.begin(), all.end());
    CHECK(sorted_unique(all));  // disjoint
    CHECK(std::includes(all.begin(), all.end(), saved.begin(), saved.end()));

    // a worker pins itself: its own affinity changes, the main thread's does not, the guard puts it back
    bool        refused = false;
    std::string refused_why;
    std::thread t([&] {
        os::cpu_list before;
        CHECK(os::thread_affinity(before) && before == saved);
        {
            os::affinity_guard g;
            CHECK(g.saved());
            for (const int target : { before.front(), before.back() }) {
                std::string why;
                if (!os::set_thread_affinity({ target }, &why)) {
                    refused     = true;  // a sandbox that forbids it; checked below
                    refused_why = why;
                    return;
                }
                CHECK(why.empty());
                os::cpu_list got;
                CHECK(os::thread_affinity(got) && got == os::cpu_list{ target });
                std::this_thread::yield();
                const int c = os::current_cpu();
                CHECK_MSG(c == -1 || c == target, "pinned to CPU %d, runs on %d", target, c);
                const int node = os::current_numa_node();
                CHECK(node == -1 || os::numa_node_of_cpu(target) == -1 || node == os::numa_node_of_cpu(target));
#if defined(__linux__)
                CHECK(os::cpu_count() == 1);  // the calling thread's affinity
#endif
            }
            if (before.size() >= 2) {
                const os::cpu_list two{ before.front(), before.back() };
                os::cpu_list       got;
                CHECK(os::set_thread_affinity(two) && os::thread_affinity(got) && got == two);
            }
            // refusals leave the affinity as it was
            os::cpu_list prev;
            os::thread_affinity(prev);
            std::string why;
            CHECK(!os::set_thread_affinity({}, &why) && !why.empty());
            CHECK(!os::set_thread_affinity({ 99999 }, &why) && !why.empty());
            CHECK(!os::set_thread_affinity({ before.front(), -1 }, &why) && !why.empty());  // unsorted, negative
            // a usable CPU plus one past every online CPU: Linux would apply the first alone without a word
            CHECK_MSG(!os::set_thread_affinity({ before.front(), all.back() + 1 }, &why) && !why.empty(),
                      "pinning to CPUs %d and %d was accepted", before.front(), all.back() + 1);
#if defined(__linux__)
            CHECK_MSG(contains(why, "CPUs " + std::to_string(all.back() + 1) + " are not available"), "%s",
                      why.c_str());
#endif
            os::cpu_list after;
            CHECK(os::thread_affinity(after) && after == prev);
        }
        os::cpu_list restored;
        CHECK(os::thread_affinity(restored) && restored == before);
    });
    t.join();
    if (refused) {
        std::printf("  affinity: the system refused to pin a thread (%s): skipped\n", refused_why.c_str());
        CHECK(contains(refused_why, "not permitted") || contains(refused_why, "denied"));
    }
    os::cpu_list main_after;
    CHECK(os::thread_affinity(main_after) && main_after == saved);
}

void test_numa() {
    const std::vector<os::numa_node> nodes = os::numa_nodes();
    CHECK(!nodes.empty());
    os::cpu_list all;
    for (const os::numa_node & nd : nodes) {
        std::printf("  numa node %d: CPUs %s, memory %s (%s free)\n", nd.id, os::format_cpu_list(nd.cpus).c_str(),
                    os::format_bytes(nd.mem_total).c_str(), os::format_bytes(nd.mem_free).c_str());
        CHECK(nd.id >= 0 && sorted_unique(nd.cpus));
        all.insert(all.end(), nd.cpus.begin(), nd.cpus.end());
    }
    for (size_t i = 1; i < nodes.size(); ++i) {
        CHECK(nodes[i].id > nodes[i - 1].id);
    }
    std::sort(all.begin(), all.end());
    CHECK(sorted_unique(all));  // a CPU is in one node
    os::cpu_list mine;
    if (os::thread_affinity(mine)) {
        CHECK(std::includes(all.begin(), all.end(), mine.begin(), mine.end()));
        for (const int c : mine) {
            const int id = os::numa_node_of_cpu(c);
            CHECK(id >= 0);
        }
    }
    CHECK(os::numa_node_of_cpu(1 << 21) == -1);
    const int here = os::current_numa_node();
    bool      known = here == -1;
    for (const os::numa_node & nd : nodes) {
        known = known || nd.id == here;
    }
    CHECK(known);
#if defined(__linux__)
    if (os::file_exists("/sys/devices/system/node/node0")) {
        CHECK(nodes[0].id == 0 && nodes[0].mem_total > 0);
    }
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// stdio for the serve protocol

int child_main(int argc, char ** argv, bool protocol) {
    if (protocol) {
        os::stdio_for_protocol();
    }
    const std::vector<std::string> args = os::utf8_args(argc, argv);
    std::string                    in;
    char                           b[4096];
    size_t                         k = 0;
    while ((k = std::fread(b, 1, sizeof b, stdin)) > 0) {
        in.append(b, k);
    }
    bool ok = os::write_line(stdout, "args " + std::to_string(args.size()) + " " + hex(args.size() > 2 ? args[2] : ""));
    ok      = os::write_line(stdout, "stdin " + hex(in)) && ok;
    ok      = os::write_line(stdout, std::string("Z\x1aZ")) && ok;
    ok      = os::write_line(stdout, "end\n") && ok;
    return ok ? 0 : 3;
}

std::string shell_quote(const std::string & s) {
#if defined(_WIN32)
    return "\"" + s + "\"";  // the test's own names: no quotes in them
#else
    std::string o = "'";
    for (const char c : s) {
        o += c == '\'' ? std::string("'\\''") : std::string(1, c);
    }
    return o + "'";
#endif
}

// runs the test binary as a child with stdin from a file; false when it could not be started
bool run_child(const std::string & self, const char * mode, const std::string & arg, const std::string & input,
               std::string & out, int & status) {
    std::string cmd = shell_quote(self) + " " + mode + " " + shell_quote(arg) + " < " + shell_quote(input);
#if defined(_WIN32)
    cmd = "\"" + cmd + "\"";  // cmd.exe /c drops the outer pair
    std::u16string u;
    if (!os::utf8_to_utf16(cmd, u)) {
        return false;
    }
    const std::wstring w(u.begin(), u.end());
    std::FILE *        p = _wpopen(w.c_str(), L"rb");
#else
    std::FILE * p = ::popen(cmd.c_str(), "r");
#endif
    if (!p) {
        return false;
    }
    out.clear();
    char   b[4096];
    size_t k = 0;
    while ((k = std::fread(b, 1, sizeof b, p)) > 0) {
        out.append(b, k);
    }
#if defined(_WIN32)
    status = _pclose(p);
#else
    status = ::pclose(p);
#endif
    return true;
}

void test_stdio(const std::string & dir, const std::string & tag) {
    // write_line: one \n at the end, bytes as given, flushed
    const std::string path = dir + sep + "q4os-" + tag + "-lines.txt";
    g_cleanup.push_back(path);
    std::FILE * f = os::fopen_utf8(path, "wb");
    CHECK(f != nullptr);
    if (f) {
        CHECK(os::write_line(f, "abc"));
        CHECK(os::write_line(f, "def\n"));
        CHECK(os::write_line(f, ""));
        CHECK(os::write_line(f, std::string("x\x1ay\r")));
        std::string now;
        CHECK(read_file(path, now) && now == std::string("abc\ndef\n\nx\x1ay\r\n"));  // flushed already
        std::fclose(f);
    }
    CHECK(!os::write_line(nullptr, "x"));

    // a child process in protocol mode: what it reads and writes passes byte for byte (Windows: binary mode, so no
    // \r\n translation and no end of input at 0x1A), and its arguments arrive in UTF-8
    const std::string self = os::executable_path();
    const std::string input = dir + sep + "q4os-" + tag + "-stdin.bin";
    g_cleanup.push_back(input);
    const std::string in_bytes = std::string("PING 1\r\nA\x1a") + "B\n\xc3\xbc\r\n";
    CHECK(write_file(input, in_bytes));
    const std::string arg      = "M\xc3\xbc\xe6\xa8\xa1-\xf0\x9f\x98\x80 two";
    const std::string expected = "args 3 " + hex(arg) + "\nstdin " + hex(in_bytes) + "\nZ\x1aZ\nend\n";
    std::string       out;
    int               status = -1;
    CHECK(run_child(self, "--child-stdio", arg, input, out, status));
    CHECK_MSG(status == 0 && out == expected, "child (protocol mode) exit %d, wrote %s, expected %s", status,
              hex(out).c_str(), hex(expected).c_str());
    // the control: without stdio_for_protocol() Windows' text mode changes the bytes (elsewhere nothing does)
    CHECK(run_child(self, "--child-text", arg, input, out, status));
#if defined(_WIN32)
    CHECK_MSG(out != expected, "text mode changed nothing: the check cannot see binary mode");
#else
    CHECK(status == 0 && out == expected);
#endif
    CHECK(os::stdio_binary());
}

// ---------------------------------------------------------------------------------------------------------------
// WSL

void test_wsl() {
    struct wsl_case {
        const char * osrelease;
        const char * version;
        int          want;
    };
    const wsl_case cases[] = {
        { "5.15.153.1-microsoft-standard-WSL2",
          "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@941d701f84f1) (gcc (GCC) 12.2.0, GNU ld (GNU "
          "Binutils) 2.40) #1 SMP Fri Mar 29 23:14:13 UTC 2024",
          2 },
        { "6.6.36.3-microsoft-standard-WSL2+", "", 2 },  // a kernel built by the user
        { "5.10.16.3-microsoft-custom", "", 2 },
        { "4.4.0-19041-Microsoft",
          "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) (gcc version 5.4.0 (GCC) ) #1237-Microsoft "
          "Sat Sep 11 14:32:00 PST 2021",
          1 },
        { "", "Linux version 4.4.0-19041-Microsoft (Microsoft@Microsoft.com) (gcc version 5.4.0 (GCC) ) #1237", 1 },
        { "6.8.0-49-generic", "Linux version 6.8.0-49-generic (buildd@lcy02-amd64-103) #49-Ubuntu SMP", 0 },
        { "6.18.44-fc-v1252", "Linux version 6.18.44-fc-v1252 (builder@sandboxing) #1 SMP PREEMPT_DYNAMIC", 0 },
        { "", "", 0 },
    };
    for (const wsl_case & c : cases) {
        const int got = os::wsl_version_from(c.osrelease, c.version);
        CHECK_MSG(got == c.want, "wsl_version_from('%s') gave %d, expected %d", c.osrelease, got, c.want);
    }
    const std::string w = os::wsl_drive_warning_for("/mnt/c/models/q.gguf", 2);
    CHECK(contains(w, "/mnt/c/models/q.gguf") && contains(w, "/mnt/c") && contains(w, "0.6 GB/s"));
    CHECK(!os::wsl_drive_warning_for("/mnt/d", 2).empty());
    CHECK(!os::wsl_drive_warning_for("/mnt/e/x", 1).empty());
    for (const char * p : { "/mnt/wsl/x.gguf", "/mnt/cd/x", "/home/u/models/q.gguf", "/mnt/", "/mnt/1/x", "/mntc/x" }) {
        CHECK_MSG(os::wsl_drive_warning_for(p, 2).empty(), "warned for %s", p);
    }
    CHECK(os::wsl_drive_warning_for("/mnt/c/x", 0).empty());
#if defined(__linux__)
    std::string r;
    std::string v;
    read_file("/proc/sys/kernel/osrelease", r);
    read_file("/proc/version", v);
    CHECK(os::wsl_version() == os::wsl_version_from(r, v));
    std::printf("  wsl: %d\n", os::wsl_version());
#else
    CHECK(os::wsl_version() == 0);
#endif
    if (os::wsl_version() == 0) {
        CHECK(os::wsl_drive_warning("/mnt/c/models/q.gguf").empty());
    }
}

// ---------------------------------------------------------------------------------------------------------------
// gpu_wait

struct fake_gpu {
    int64_t                               now    = 0;
    int64_t                               step   = 0;  // every clock read moves time on by this much
    std::vector<int64_t>                  nap_takes;  // nap k moves time on by nap_takes[k % size]; none: what it asks
    int                                   ready_after = 0;
    int                                   fail_at     = 0;  // the query call that fails (1-based); 0: none
    int                                   polls       = 0;
    int                                   queries     = 0;
    std::vector<int64_t>                  naps;  // what each nap asked for
    std::vector<std::pair<char, int64_t>> log;   // 'q', 'r' or 's' (a nap's end), at the fake time

    os::wait_status run(os::gpu_wait_options o, os::gpu_wait_stats & st, bool with_query = true) {
        o.clock_ns = [this] {
            now += step;
            return now;
        };
        o.sleeper = [this](int64_t ns) {
            now += nap_takes.empty() ? ns : nap_takes[naps.size() % nap_takes.size()];
            naps.push_back(ns);
            log.emplace_back('s', now);
        };
        const auto ready = [this] {
            log.emplace_back('r', now);
            return ++polls >= ready_after;
        };
        const auto query = [this] {
            log.emplace_back('q', now);
            return ++queries != fail_at;
        };
        return os::gpu_wait(ready, with_query ? std::function<bool()>(query) : std::function<bool()>(), o, &st);
    }

    // the longest fake time between two queries, and from the start and to the end
    int64_t max_gap(int64_t t0, int64_t t1) const {
        int64_t last = t0;
        int64_t gap  = 0;
        for (const auto & e : log) {
            if (e.first == 'q') {
                gap  = std::max(gap, e.second - last);
                last = e.second;
            }
        }
        return std::max(gap, t1 - last);
    }

    // the same for the queries from fake time `from` on (and from the last one to the end)
    int64_t max_gap_from(int64_t from, int64_t t1) const {
        int64_t last = -1;
        int64_t gap  = 0;
        for (const auto & e : log) {
            if (e.first == 'q' && e.second >= from) {
                gap  = last >= 0 ? std::max(gap, e.second - last) : gap;
                last = e.second;
            }
        }
        return last >= 0 ? std::max(gap, t1 - last) : t1 - from;
    }

    // the fake time at which nap n (1-based) ended; -1 when there was none
    int64_t nap_end(size_t n) const {
        size_t seen = 0;
        for (const auto & e : log) {
            if (e.first == 's' && ++seen == n) {
                return e.second;
            }
        }
        return -1;
    }
};

// Linux: how long the calling thread has been runnable but kept off every CPU, in ns (schedstat's second field);
// -1 where the system does not say
int64_t run_delay_ns() {
#if defined(__linux__)
    std::string s;
    long long   on_cpu  = 0;
    long long   waiting = 0;
    if (read_file("/proc/thread-self/schedstat", s) && std::sscanf(s.c_str(), "%lld %lld", &on_cpu, &waiting) == 2) {
        return (int64_t) waiting;
    }
#endif
    return -1;
}

void test_gpu_wait() {
    const int64_t ms = 1000000;
    // the rule: a query before the first poll, then at least every 1 ms
    for (const int64_t step : { int64_t(1000), int64_t(37000), int64_t(260000), int64_t(499000), int64_t(900000) }) {
        fake_gpu g;
        g.step        = step;
        g.ready_after = 400;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st) == os::wait_status::ready);
        CHECK(!g.log.empty() && g.log.front().first == 'q');
        CHECK(st.polls == 400 && g.polls == 400 && st.queries == g.queries);
        const int64_t gap = g.max_gap(step, g.now);
        CHECK_MSG(gap <= ms && st.max_query_gap_ns <= ms, "clock step %lld ns: a query gap of %lld ns",
                  (long long) step, (long long) gap);
        // and not a query on every poll: about one per half millisecond
        CHECK_MSG(st.queries <= st.waited_ns / (ms / 2) + 2, "clock step %lld ns: %lld queries in %lld ns",
                  (long long) step, (long long) st.queries, (long long) st.waited_ns);
        CHECK(st.waited_ns == g.now - step);
    }
    // a poll slower than the rule allows: the wait cannot keep it, and its stats say so
    {
        fake_gpu g;
        g.step        = 3 * ms / 2;
        g.ready_after = 10;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st) == os::wait_status::ready);
        CHECK(st.max_query_gap_ns >= 3 * ms / 2 && st.queries == 10);
    }
    // a tighter rule
    {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 300;
        os::gpu_wait_options o;
        o.query_every_ns = 200000;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::ready);
        CHECK(g.max_gap(g.step, g.now) <= 200000);
    }
    // a timeout
    {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 1 << 30;
        os::gpu_wait_options o;
        o.timeout_ns = 10 * ms;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::timed_out);
        CHECK(st.waited_ns >= 10 * ms && st.waited_ns <= 10 * ms + 3 * g.step);
        CHECK(st.queries >= 15 && g.max_gap(g.step, g.now) <= ms);
    }
    // the runtime reports an error: the wait ends there
    {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 1 << 30;
        g.fail_at     = 3;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st) == os::wait_status::query_failed);
        CHECK(st.queries == 3 && g.log.back().first == 'q');
    }
    {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 5;
        g.fail_at     = 1;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st) == os::wait_status::query_failed);
        CHECK(st.queries == 1 && st.polls == 0);
    }
    // ready at once; no query function
    {
        fake_gpu g;
        g.step        = 1000;
        g.ready_after = 1;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st) == os::wait_status::ready);
        CHECK(st.polls == 1 && st.queries == 1);
    }
    {
        fake_gpu g;
        g.step        = 300000;
        g.ready_after = 20;
        os::gpu_wait_stats st;
        CHECK(g.run(os::gpu_wait_options(), st, false) == os::wait_status::ready);
        CHECK(st.queries == 0 && st.polls == 20 && st.max_query_gap_ns == 0);
    }
    // sleeping between polls: a nap after every poll past the spin, and the same rule
    {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 300;
        os::gpu_wait_options o;
        o.sleep_ns = 100000;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::ready);
        CHECK(st.polls == 300 && st.queries == g.queries);
        CHECK(g.max_gap(g.step, g.now) <= ms && st.max_query_gap_ns <= ms);
        CHECK(st.naps == 298 && g.naps.size() == 298);  // the first pass spins, the last poll sees the flag
        CHECK(std::all_of(g.naps.begin(), g.naps.end(), [](int64_t n) { return n == 100000; }));
    }
    // a nap asks for at most a quarter of query_every_ns
    for (const auto & c : { std::make_pair(50 * ms, int64_t(250000)), std::make_pair(int64_t(1), int64_t(1)) }) {
        fake_gpu g;
        g.step        = 37000;
        g.ready_after = 20;
        os::gpu_wait_options o;
        o.sleep_ns = c.first;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::ready && st.polls == 20 && st.naps == 18);
        CHECK_MSG(std::all_of(g.naps.begin(), g.naps.end(), [&](int64_t n) { return n == c.second; }),
                  "sleep_ns %lld: a nap asked for %lld ns", (long long) c.first, (long long) g.naps.front());
        CHECK(g.max_gap(g.step, g.now) <= ms);
    }
    {
        fake_gpu g;
        g.step        = 7000;
        g.ready_after = 50;
        os::gpu_wait_options o;
        o.sleep_ns       = 100000;
        o.query_every_ns = 200000;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::ready && st.naps > 0);
        CHECK(!g.naps.empty() && g.naps.front() == 50000 && g.max_gap(g.step, g.now) <= 200000);
    }
    // a timer too coarse for the bound (about 1 ms whatever is asked, as Wine's, which now and then wakes sooner):
    // four naps show it, then the wait yields and keeps the rule. A 0.3 ms timer is fine for 0.1 ms naps, and so is
    // one with two of its first four naps preempted.
    const std::vector<std::vector<int64_t>> timers = { { 1200000 },
                                                       { 1000000, 150000, 1050000, 1100000 },
                                                       { 300000 },
                                                       { 100000, 5000000, 100000, 3000000 } };
    for (const std::vector<int64_t> & takes : timers) {
        const bool coarse = takes[0] >= ms;
        fake_gpu   g;
        g.step        = 37000;
        g.nap_takes   = takes;
        g.ready_after = 200;
        os::gpu_wait_options o;
        o.sleep_ns = 100000;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st) == os::wait_status::ready && st.polls == 200);
        CHECK_MSG(coarse ? st.naps == 4 : st.naps > 4, "naps of %lld ns: %lld naps", (long long) takes[0],
                  (long long) st.naps);
        CHECK((size_t) st.naps == g.naps.size());
        if (takes.size() == 1) {  // (the preempted naps break the rule themselves)
            const int64_t gap = g.max_gap_from(g.nap_end(4), g.now);
            CHECK_MSG(g.nap_end(4) > 0 && gap <= ms, "naps of %lld ns: a query gap of %lld ns after the fourth nap",
                      (long long) takes[0], (long long) gap);
        }
    }
    {
        fake_gpu g;  // no query: nothing to keep, every pass past the spin naps
        g.step        = 37000;
        g.nap_takes   = { 1200000 };
        g.ready_after = 20;
        os::gpu_wait_options o;
        o.sleep_ns = 100000;
        os::gpu_wait_stats st;
        CHECK(g.run(o, st, false) == os::wait_status::ready && st.naps == 18 && st.queries == 0);
    }
    // real time: another thread sets the flag after 30 ms, while the waiting thread yields between polls, then while
    // it sleeps 100 us between them. What holds whatever the scheduler does is checked here; the gaps between queries
    // depend on the scheduler as well (a shared machine keeps a runnable thread off the CPU for milliseconds: the run
    // delay), so they are reported, and only with Q4_TEST_STRICT_TIMING=1 they count (each mode may run 3 times).
    const char * strict_env = std::getenv("Q4_TEST_STRICT_TIMING");
    const bool   strict     = strict_env && std::strcmp(strict_env, "1") == 0;
    const auto   ns         = [] {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count();
    };
    for (const int64_t nap : { int64_t(0), int64_t(100000) }) {
        const char * mode      = nap > 0 ? "sleeping 100 us" : "yielding";
        bool         timing_ok = false;
        for (int attempt = 1; attempt <= (strict ? 3 : 1) && !timing_ok; ++attempt) {
            std::atomic<bool>    flag{ false };
            std::atomic<int64_t> set_at{ 0 };
            std::vector<int64_t> at;
            at.reserve(1 << 20);
            const int64_t delay0 = run_delay_ns();
            std::thread writer([&] {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
                set_at.store(ns(), std::memory_order_relaxed);
                flag.store(true, std::memory_order_release);
            });
            const auto query = [&] {
                if (at.size() < at.capacity()) {
                    at.push_back(ns());
                }
                return true;
            };
            os::gpu_wait_options o;
            o.sleep_ns = nap;
            os::gpu_wait_stats    st;
            const os::wait_status r = os::gpu_wait([&] { return flag.load(std::memory_order_acquire); }, query, o, &st);
            const int64_t done_at = ns();
            const int64_t delay1  = run_delay_ns();
            writer.join();
            CHECK(r == os::wait_status::ready);
            CHECK(set_at.load() > 0 && done_at >= set_at.load());  // not ready before the flag was set
            CHECK(!at.empty() && st.queries == (int64_t) at.size() && st.polls >= 1);
            CHECK(nap > 0 || st.naps == 0);
            int64_t worst = st.max_query_gap_ns;  // includes the last query to the end
            size_t  late  = 0;
            for (size_t i = 1; i < at.size(); ++i) {
                const int64_t gap = at[i] - at[i - 1];
                worst             = std::max(worst, gap);
                late += gap > ms ? 1 : 0;
            }
            const size_t gaps = at.size() - 1;
            const double mean = gaps > 0 ? (double) (at.back() - at.front()) / (double) gaps : 0.0;
            char         delay[48];
            if (delay0 >= 0 && delay1 >= delay0) {
                std::snprintf(delay, sizeof delay, "%.1f ms", (double) (delay1 - delay0) / 1e6);
            } else {
                std::snprintf(delay, sizeof delay, "not known");
            }
            std::printf("  gpu_wait (real clock, %s, run %d): %.1f ms, %lld queries, %lld naps, mean gap %.0f us, "
                        "worst %.0f us, %zu of %zu over 1 ms, run delay %s\n",
                        mode, attempt, (double) st.waited_ns / 1e6, (long long) st.queries, (long long) st.naps,
                        mean / 1e3, (double) worst / 1e3, late, gaps, delay);
            timing_ok = gaps > 0 && mean <= (double) ms && late * 20 <= gaps && worst < 200 * ms;
        }
        if (strict) {
            CHECK_MSG(timing_ok, "real clock, %s: the query gaps were too long in 3 runs", mode);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Reports

void test_report() {
    CHECK(os::format_bytes(0) == "0 B");
    CHECK(os::format_bytes(100) == "100 B");
    CHECK(os::format_bytes(1023) == "1023 B");
    CHECK(os::format_bytes(1024) == "1 KiB");
    CHECK(os::format_bytes(12 * KiB) == "12 KiB");
    CHECK(os::format_bytes(896 * MiB) == "896 MiB");
    CHECK(os::format_bytes(3 * GiB / 2) == "1.5 GiB");
    CHECK(os::format_bytes(2 * 1024 * GiB) == "2.0 TiB");
    const std::string d = os::describe_system();
    CHECK(d.compare(0, 4, "os: ") == 0 && contains(d, "CPUs") && contains(d, "RAM") && contains(d, "pin budget"));
}

// runs one part of the test; an exception it lets out is a failure, and the other parts still run
void section(const char * name, const std::function<void()> & fn) {
    try {
        fn();
    } catch (const std::exception & e) {
        std::fprintf(stderr, "FAIL %s: exception: %s\n", name, e.what());
        ++g_fail;
    } catch (...) {
        std::fprintf(stderr, "FAIL %s: unknown exception\n", name);
        ++g_fail;
    }
    os::testing::set_faults(0);  // a part that failed half-way leaves no simulated refusal behind
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--child-stdio") == 0) {
        return child_main(argc, argv, true);
    }
    if (argc >= 3 && std::strcmp(argv[1], "--child-text") == 0) {
        return child_main(argc, argv, false);
    }
    const auto t0 = clk::now();
    std::printf("%s\n", os::describe_system().c_str());

    const std::vector<std::string> args = os::utf8_args(argc, argv);
    CHECK((int) args.size() == argc && !args.empty() && !args[0].empty());

    std::random_device rd;
    char               tagbuf[32];
    std::snprintf(tagbuf, sizeof tagbuf, "%08x", (unsigned) rd() ^ (unsigned) clk::now().time_since_epoch().count());
    const std::string tag = tagbuf;
    const std::string dir = os::temp_dir();

    section("utf8", test_utf8);
    section("command line", test_command_line);
    section("paths", [&] { test_paths(dir); });
    section("cpu lists", test_cpu_lists);
    section("processor groups", test_groups);
    section("report", test_report);
    section("wsl", test_wsl);

    // a file with a non-ASCII name, and one whose path is longer than Windows' MAX_PATH
    const uint64_t    size  = 3 * MiB + 4321;
    const std::string uni   = dir + sep + "q4os-" + tag + "-M\xc3\xbc\xe6\xa8\xa1-\xf0\x9f\x98\x80.bin";
    const std::string longp = dir + sep + "q4os-" + tag + "-" + std::string(230, 'L') + ".bin";
    if (write_pattern(uni, size)) {
        g_cleanup.push_back(uni);
        uint64_t got = 0;
        CHECK(os::file_exists(uni) && os::file_size(uni, got) && got == size);
        section("mapped_file", [&] { test_mapped_file(uni, size, dir, tag); });
        section("direct_file", [&] { test_direct_file(uni, size, dir, tag); });
        section("links", [&] { test_links(uni, size, dir, tag); });
    } else {
        // Wine maps names through the locale's charset: run it with a UTF-8 LANG
        CHECK_MSG(false, "cannot write %s", uni.c_str());
    }
    if (write_pattern(longp, 70000)) {
        g_cleanup.push_back(longp);
        section("long path", [&] {
#if defined(_WIN32)
            CHECK(longp.size() > 260);  // past MAX_PATH: opened in the \\?\ form
#endif
            uint64_t got = 0;
            CHECK(os::file_size(longp, got) && got == 70000);
            os::mapped_file m(longp);
            CHECK(m.size() == 70000 && same_as_pattern(m.data(), 0, 70000));
            os::direct_file      f(longp);
            std::vector<uint8_t> buf;
            CHECK(read_and_check(f, 70000, 5, 60000, 1, buf));
        });
    } else {
        CHECK_MSG(false, "cannot write %s", longp.c_str());
    }
    section("deep cwd", [&] { test_deep_cwd(dir, tag); });
    section("large file", [&] { test_large_file(dir, tag); });
#if !defined(_WIN32)
    section("fifo", [&] { test_fifo(dir, tag); });
#endif

    section("host_buffer", test_host_buffer);
    section("commit", test_commit);
    section("memory", test_memory);
    section("affinity", test_affinity);
    section("l3 and thp", [] {
        CHECK(os::parse_sysfs_cache_size("98304K") == 98304ull * 1024ull);
        CHECK(os::parse_sysfs_cache_size("32M\n") == 32ull * 1024ull * 1024ull);
        CHECK(os::parse_sysfs_cache_size("1G") == 1024ull * 1024ull * 1024ull);
        CHECK(os::parse_sysfs_cache_size("65536") == 65536ull);
        CHECK(os::parse_sysfs_cache_size("") == 0ull);
        CHECK(os::parse_sysfs_cache_size("0K") == 0ull);
        CHECK(os::parse_sysfs_cache_size("invalid") == 0ull);

        CHECK(os::parse_thp_defrag_safe("always defer defer+madvise madvise [never]\n"));
        CHECK(os::parse_thp_defrag_safe("always [defer] defer+madvise madvise never\n"));
        CHECK(!os::parse_thp_defrag_safe("always defer [defer+madvise] madvise never\n"));
        CHECK(!os::parse_thp_defrag_safe("always defer defer+madvise [madvise] never\n"));
        CHECK(!os::parse_thp_defrag_safe("[always] defer defer+madvise madvise never\n"));
        CHECK(!os::parse_thp_defrag_safe(""));

        const uint64_t l3 = os::l3_cache_bytes();
        const bool     thp_ok = os::thp_defrag_safe();
        std::printf("  l3_cache: %s, thp_defrag_safe: %s\n", os::format_bytes(l3).c_str(), thp_ok ? "yes" : "no");
        CHECK(l3 == 0ull || l3 >= 256ull * 1024ull);
    });
    section("numa", test_numa);
    section("stdio", [&] { test_stdio(dir, tag); });
    section("gpu_wait", test_gpu_wait);

    for (const std::string & p : g_cleanup) {
        CHECK_MSG(os::remove_file(p), "cannot delete %s", p.c_str());
        CHECK(!os::file_exists(p));
    }
    const double secs = std::chrono::duration<double>(clk::now() - t0).count();
    if (g_fail) {
        std::fprintf(stderr, "test_os: %d of %d checks failed (%.2f s)\n", g_fail, g_checks, secs);
        return 1;
    }
    std::printf("test_os: all %d checks passed (%.2f s)\n", g_checks, secs);
    return 0;
}
