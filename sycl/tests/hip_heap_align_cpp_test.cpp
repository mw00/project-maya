// A C++ program's routes into the allocator, run under hip_heap_align.c like the engines:
//   LD_PRELOAD=<dir>/hip_heap_align.so <this program>
// new, new[], aligned new, std::string, std::vector, std::shared_ptr and std::thread all end in malloc, free,
// realloc and the aligned functions. Exit code 0 when every block is where it should be and keeps its content.
#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <vector>

int main() {
    auto *numbers = new long long[300];
    for (int i = 0; i < 300; i++) numbers[i] = i;
    if ((reinterpret_cast<uintptr_t>(numbers) & 31) != 0 || numbers[299] != 299) return 1;
    delete[] numbers;
    const char *text = "text that is longer than the fifteen characters a string keeps inside";
    auto *texts = new std::string[40]{text};
    if (texts[0] != text || !texts[39].empty()) return 3;
    delete[] texts;
    auto *aligned = static_cast<char *>(::operator new(5000, std::align_val_t(128)));
    if (reinterpret_cast<uintptr_t>(aligned) % 128 != 0) return 2;
    ::operator delete(aligned, std::align_val_t(128));
    std::vector<std::string> words;
    for (int i = 0; i < 10000; i++) words.push_back(std::string(50 + i % 200, 'a' + i % 26));
    size_t sum = 0;
    for (const auto &word : words) sum += word.size();
    auto shared = std::make_shared<std::string>("shared");
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; t++) {
        threads.emplace_back([t] {
            std::vector<std::string> own;
            for (int i = 0; i < 2000; i++) own.push_back(std::string(200 + t, 'A' + t));
            size_t total = 0;
            for (const auto &word : own) {
                if (word.size() != static_cast<size_t>(200 + t) || word[0] != 'A' + t) std::abort();
                total += word.size();
            }
            if (total != static_cast<size_t>(2000) * (200 + t)) std::abort();
        });
    }
    for (auto &thread : threads) thread.join();
    std::printf("c++ under the aligning allocator: %zu %zu\n", sum, shared->size());
    return 0;
}
