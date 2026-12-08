// CPU-only test for the per-KV-directory engine lock.
// Build:
//   g++ -std=c++17 -O2 -I src tests/ling_kv_lock_test.cpp -o /tmp/ling_kv_lock_test
#include <cassert>
#include <filesystem>
#include <iostream>
#include <string>

#include "ling/ling_kv_lock.hpp"

int main() {
    const std::filesystem::path root =
        std::filesystem::temp_directory_path() / "ling-kv-lock-test";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);
    assert(!ec);

    std::string err;
    ling::KvDirLock first;
    assert(first.acquire(root.string(), err));
    assert(first.held());
    std::cout << "first lock ok\n";

    ling::KvDirLock second;
    assert(!second.acquire(root.string(), err));
    assert(!second.held());
    std::cout << "second lock rejected: " << err << "\n";

    first.release();
    assert(!first.held());
    assert(second.acquire(root.string(), err));
    assert(second.held());
    std::cout << "second lock ok after release\n";

    // A trailing separator must resolve to the same sibling lock file.
    second.release();
    ling::KvDirLock slash;
    assert(slash.acquire(root.string() + "/", err));
    ling::KvDirLock dup;
    assert(!dup.acquire(root.string(), err));
    slash.release();
    std::cout << "trailing slash maps to the same lock\n";

    ling::KvDirLock empty;
    assert(!empty.acquire(std::string(), err));
    std::cout << "KV LOCK TEST OK\n";
    return 0;
}
