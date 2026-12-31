// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// H41g unit test: Hub .gguf_file resolution in inspect.cpp (Maya-XS-8GB / Hy4.1).
#include "src/exec/inspect.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_file(const fs::path &p, const std::string &bytes) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

int main() {
    const fs::path tmp = fs::temp_directory_path() / "maya_h41g_inspect_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Directory with bare Hub .gguf_file (Maya-XS-8GB) + companion mmproj/dfly2
    {
        const fs::path dir = tmp / "bare_hub";
        const fs::path hub = dir / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file";
        const fs::path engram = dir / "Hy4.1-Flash-engram-00002-of-00002.gguf";
        const fs::path mmproj = dir / "mmproj-Hy4.1-Flash-Q8_0.gguf";
        const fs::path dfly = dir / "dfly2-Hy4.1-Q6_K.gguf";
        write_file(hub, "GGUF");
        write_file(engram, "GGUF");
        write_file(mmproj, "GGUF");
        write_file(dfly, "GGUF");

        const std::string resolved = maya::exec::resolve_model_input_path(dir.string());
        check(fs::path(resolved).filename() == hub.filename(),
              "directory scan resolves first-shard Hub .gguf_file over companions");
    }

    // 2. Directory with explicit <.gguf_file> pointer file targeting a .gguf_file
    {
        const fs::path dir = tmp / "ptr_hub";
        const fs::path hub = dir / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file";
        const fs::path other = dir / "zz-other-00001-of-00002.gguf";
        write_file(hub, "GGUF");
        write_file(other, "GGUF");
        write_file(dir / ".gguf_file", hub.filename().string() + "\n");

        const std::string resolved = maya::exec::resolve_model_input_path(dir.string());
        check(fs::path(resolved).filename() == hub.filename(),
              "<dir>/.gguf_file pointer overrides directory scan");
    }

    // 3. Direct .gguf_file path passes through untouched
    {
        const fs::path hub = tmp / "direct" / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file";
        write_file(hub, "GGUF");
        const std::string resolved = maya::exec::resolve_model_input_path(hub.string());
        check(resolved == hub.string(), "direct .gguf_file path resolves cleanly");
    }

    // 4. When both .gguf and .gguf_file first shards exist, .gguf is preferred
    {
        const fs::path dir = tmp / "prefer_gguf";
        const fs::path hub = dir / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf_file";
        const fs::path local = dir / "Hy4.1-Flash-Maya-XS-8GB-00001-of-00002.gguf";
        write_file(hub, "GGUF");
        write_file(local, "GGUF");

        const std::string resolved = maya::exec::resolve_model_input_path(dir.string());
        check(fs::path(resolved).filename() == local.filename(),
              "local .gguf preferred over .gguf_file when both exist");
    }

    fs::remove_all(tmp, ec);
    if (g_fail == 0) {
        std::printf("PASS: all H41g inspect .gguf_file tests passed\n");
        return 0;
    }
    return 1;
}
