// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#if defined(__linux__)
#include "include/maya/side_table.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

namespace {
constexpr char exe[] = "/proc/self/exe";

int exe_fds() {
    int count = 0;
    for (const auto & fd : std::filesystem::directory_iterator("/proc/self/fd")) {
        std::error_code ec; if (std::filesystem::equivalent(fd.path(), exe, ec) && !ec) ++count;
    }
    return count;
}

bool check_fds(int expected, const char * stage) {
    const int actual = exe_fds();
    if (actual == expected) return true;
    std::fprintf(stderr, "%s: expected %d executable descriptors, got %d\n", stage, expected, actual);
    return false;
}
}  // namespace

int main() {
    using namespace maya::side;
    table_desc table{};
    table.struct_size = sizeof table;
    table.type = row_int8;
    table.values = 1;
    table.encoded = 1;
    table.rows = 2 * std::filesystem::file_size(exe);

    const int baseline = exe_fds();
    std::string error;
    auto reader = open_sharded_files({exe, exe}, table, 0, false, &error);
    if (!reader) {
        std::fprintf(stderr, "opening two shards failed: %s\n", error.c_str());
        return 1;
    }
    if (!check_fds(baseline + 2, "two shards open")) return 1;
    reader.reset();
    if (!check_fds(baseline, "reader destroyed")) return 1;

    if (open_sharded_files({exe, ""}, table, 0, false, &error) ||
        error != "empty shard path at index 1") {
        std::fprintf(stderr, "expected rejection of the second shard, got: %s\n", error.c_str());
        return 1;
    }
    if (!check_fds(baseline, "empty second path")) return 1;

    ++table.rows;
    if (open_sharded_files({exe, exe}, table, 0, false, &error) ||
        error != "sharded table shorter than expected rows") {
        std::fprintf(stderr, "expected rejection of the short table, got: %s\n", error.c_str());
        return 1;
    }
    return check_fds(baseline, "short table") ? 0 : 1;
}
#else
int main() { return 77; }
#endif
