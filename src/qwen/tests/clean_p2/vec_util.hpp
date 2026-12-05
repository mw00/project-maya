// Shared helpers of the clean-room round tests (P2): load the spec vectors from tests/data/clean_p2.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace cp2 {

#ifndef MAYA_QWEN_CLEAN_P2_DATA
#define MAYA_QWEN_CLEAN_P2_DATA "tests/data/clean_p2"
#endif

inline std::string data_dir() {
    const char* e = std::getenv("MAYA_CLEAN_P2_DATA");
    return e && *e ? std::string(e) : std::string(MAYA_QWEN_CLEAN_P2_DATA);
}

inline bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    out.resize((size_t)n);
    const size_t got = n ? std::fread(out.data(), 1, (size_t)n, f) : 0;
    std::fclose(f);
    return got == (size_t)n;
}

// one decimal value per line
inline bool read_values(const std::string& path, std::vector<double>& out) {
    std::vector<uint8_t> raw;
    if (!read_file(path, raw)) return false;
    std::string s((const char*)raw.data(), raw.size());
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find('\n', i);
        if (j == std::string::npos) j = s.size();
        std::string ln = s.substr(i, j - i);
        i = j + 1;
        if (ln.empty() || ln[0] == '#') continue;
        out.push_back(std::strtod(ln.c_str(), nullptr));
    }
    return true;
}

inline uint32_t f2u(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

// float32 distance in units in the last place (monotone integer mapping); 0 for equal incl. +0/-0
inline int64_t ulp_diff(float a, float b) {
    if (a == b) return 0;
    auto key = [](float f) -> int64_t {
        const uint32_t u = f2u(f);
        return (u & 0x80000000u) ? -(int64_t)(u & 0x7FFFFFFFu) : (int64_t)u;
    };
    const int64_t d = key(a) - key(b);
    return d < 0 ? -d : d;
}

}  // namespace cp2
