// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <spawn.h>
#include <sys/wait.h>
extern char **environ;
#endif
#ifdef Q4_TEST_SYCL
#include <sycl/sycl.hpp>
#include "q4s_probe.h"
#endif
#if defined(Q4_TEST_GPU) || defined(Q4_TEST_SYCL)
#include "q4_dev.h"
#endif

#define Q4_CASE(name, entry, ...) int run_##entry(int, char **);
#include "cases.inc"
#undef Q4_CASE

namespace {
struct Case {
    const char *name;
    int (*run)(int, char **);
    bool manual;
    std::vector<std::string> args;
};
const Case cases[] = {
#define Q4_CASE(name, entry, ...) {#name, run_##entry, __VA_ARGS__},
#include "cases.inc"
#undef Q4_CASE
};

bool available() {
#ifdef Q4_TEST_SYCL
    // Explicit CPU selection remains useful on hosts with an OpenCL CPU runtime.
    const char *selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const bool cpu = selector && std::string(selector).find(":cpu") != std::string::npos;
    if (cpu) {
        // Validate the installed table before probing an optional CPU runtime.
        (void)q4::probe_gpu_devices();
        return q4s_loader_supported() && !sycl::device::get_devices(sycl::info::device_type::cpu).empty();
    }
#endif
#if defined(Q4_TEST_GPU) || defined(Q4_TEST_SYCL)
    return !q4::probe_gpu_devices().empty();
#else
    return true;
#endif
}

int execute(const Case &test, int argc, char **argv) {
    if (std::string(test.name) == "q4_gpu_test_multi_w32") {
#ifdef _WIN32
        _putenv_s("Q4_EMU_DEVICES", "3");
#else
        setenv("Q4_EMU_DEVICES", "3", 1);
#endif
    }
    auto args = test.args;
    std::vector<char *> words{argv[0]};
    for (auto &arg : args) words.push_back(arg.data());
    words.insert(words.end(), argv + 3, argv + argc);
    words.push_back(nullptr);
    return test.run(static_cast<int>(words.size() - 1), words.data());
}

// A fresh process per case contains exits, signals, environment changes and
// cached device state. No shell interprets paths or test arguments.
int child(char *exe, const char *name) {
#ifdef _WIN32
    const std::string quoted = std::string("\"") + exe + "\"";
    return static_cast<int>(_spawnlp(_P_WAIT, exe, quoted.c_str(), "--case", name, nullptr));
#else
    char mode[] = "--case";
    char *args[] = {exe, mode, const_cast<char *>(name), nullptr};
    pid_t pid;
    if (posix_spawnp(&pid, exe, nullptr, nullptr, args, environ) != 0) return -1;
    int status;
    while (waitpid(pid, &status, 0) == -1) {
        if (errno != EINTR) return -1;
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
#endif
}

int usage() {
    std::fprintf(stderr, "Usage: maya_test_%s [--list] [--filter SUBSTRING] [--json FILE]\n"
                         "       maya_test_%s --case NAME [case arguments...]\n", Q4_RUNNER, Q4_RUNNER);
    return 2;
}
}

int main(int argc, char **argv) try {
    // The stdio test starts this executable again. Its child verifies the raw
    // command line (including the Unicode argument on Windows) and exact bytes.
#ifdef Q4_OS_CHILD
    if (argc == 3 && (std::string(argv[1]) == "--child-stdio" || std::string(argv[1]) == "--child-text"))
        return run_q4_test_os(argc, argv);
#endif
    bool list = false;
    std::string filter, path;
    const bool single = argc >= 3 && std::string(argv[1]) == "--case";
    for (int i = 1; !single && i < argc; ++i) {
        const std::string opt = argv[i];
        if (opt == "--list") list = true;
        else if (opt == "--filter" && i + 1 < argc && *argv[i + 1]) filter = argv[++i];
        else if (opt == "--json" && i + 1 < argc && *argv[i + 1]) path = argv[++i];
        else return usage();
    }
    if (list && !path.empty()) return usage();

    std::vector<const Case *> selected;
    for (const auto &test : cases) {
        if (single ? std::string(test.name) == argv[2]
                   : (list || !test.manual) && std::string(test.name).find(filter) != std::string::npos)
            selected.push_back(&test);
    }
    if (selected.empty()) {
        std::fprintf(stderr, "No matching cases in %s\n", Q4_RUNNER);
        return 2;
    }
    if (list) {
        for (auto test : selected) std::printf("%s%s\n", test->name, test->manual ? " (manual)" : "");
        return 0;
    }
    std::ofstream json;
    if (!path.empty()) {
        json.exceptions(std::ios::badbit | std::ios::failbit);
        json.open(path);
        json << "{\"backend\":\"" Q4_RUNNER "\",\"cases\":[";
    }
    int unavailable = 0;
    try {
        if (!available()) {
            std::printf("SKIP: no %s device available\n", Q4_RUNNER);
            unavailable = 77;
        }
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FAIL %s: %s\n", Q4_RUNNER, error.what());
        unavailable = 1;
    }
    if (single) return unavailable ? unavailable : execute(*selected.front(), argc, argv);

    int failed = 0, passed = 0, skipped = 0;
    for (auto test : selected) {
        const auto start = std::chrono::steady_clock::now();
        const int code = unavailable ? unavailable : child(argv[0], test->name);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start).count();
        const char *status = code == 0 ? "PASS" : code == 77 ? "SKIP" : "FAIL";
        if (code == 0) ++passed;
        else if (code == 77) ++skipped;
        else ++failed;
        std::printf("%s %s (%d)\n", status, test->name, code);
        std::fflush(stdout);
        if (json.is_open()) {
            if (test != selected.front()) json << ',';
            json << "{\"name\":\"" << test->name << "\",\"status\":\"" << status
                 << "\",\"code\":" << code << ",\"ms\":" << ms << "}";
        }
    }
    if (json.is_open()) {
        json << "],\"passed\":" << passed << ",\"failed\":" << failed << ",\"skipped\":" << skipped << "}\n";
        json.close();
    }
    std::printf("%s: %d passed, %d failed, %d skipped\n", Q4_RUNNER, passed, failed, skipped);
    return failed ? 1 : passed ? 0 : 77;
} catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL %s: %s\n", Q4_RUNNER, error.what());
    return 1;
}
