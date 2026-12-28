// src/ds4/ds4_slot_experts.hpp - Per-conversation expert profile sidecar (.experts) beside KV slots (WS3).
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace maya::ds4 {

constexpr uint64_t kSlotExpertsMagic = 0x3130505845345344ull;   // "DS4EXP01" (little endian)
constexpr uint32_t kSlotExpertsVersion = 1;
constexpr uint32_t kSlotExpertsMaxCount = 16384;

inline std::string slot_experts_path(const std::string& bin_path) {
    if (bin_path.size() >= 4 && bin_path.compare(bin_path.size() - 4, 4, ".bin") == 0)
        return bin_path.substr(0, bin_path.size() - 4) + ".experts";
    return bin_path + ".experts";
}

inline bool slot_experts_write(const std::string& path, uint32_t nl, uint64_t n_exp_sum,
                               const std::vector<std::pair<int, int>>& pairs) {
    namespace fs = std::filesystem;
    if (nl == 0 || n_exp_sum == 0) return false;
    const std::string tmp = path + ".tmp";
    const uint32_t count = (uint32_t) std::min<size_t>(pairs.size(), kSlotExpertsMaxCount);
    std::vector<uint16_t> raw;
    raw.reserve((size_t) count * 2);
    uint32_t valid_count = 0;
    for (uint32_t i = 0; i < count; ++i) {
        const int l = pairs[i].first, e = pairs[i].second;
        if (l < 0 || l >= (int) nl || e < 0 || e > 65535) continue;
        raw.push_back((uint16_t) l);
        raw.push_back((uint16_t) e);
        ++valid_count;
    }
    bool wrote_ok = false;
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        const uint32_t ver = kSlotExpertsVersion;
        f.write((const char*) &kSlotExpertsMagic, 8);
        f.write((const char*) &ver, 4);
        f.write((const char*) &nl, 4);
        f.write((const char*) &n_exp_sum, 8);
        f.write((const char*) &valid_count, 4);
        if (valid_count > 0) f.write((const char*) raw.data(), (std::streamsize) (raw.size() * sizeof(uint16_t)));
        f.write((const char*) &kSlotExpertsMagic, 8);
        f.flush();
        wrote_ok = (bool) f;
    }
    if (!wrote_ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

inline bool slot_experts_read(const std::string& path, uint32_t exp_nl, uint64_t exp_n_exp_sum,
                              std::vector<std::pair<int, int>>& out) {
    out.clear();
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    uint64_t m0 = 0, n_exp_sum = 0, m1 = 0;
    uint32_t ver = 0, nl = 0, count = 0;
    if (!f.read((char*) &m0, 8) || m0 != kSlotExpertsMagic) return false;
    if (!f.read((char*) &ver, 4) || ver != kSlotExpertsVersion) return false;
    if (!f.read((char*) &nl, 4) || nl == 0 || nl != exp_nl) return false;
    if (!f.read((char*) &n_exp_sum, 8) || n_exp_sum != exp_n_exp_sum) return false;
    if (!f.read((char*) &count, 4) || count > kSlotExpertsMaxCount) return false;
    std::vector<uint16_t> raw((size_t) count * 2);
    if (count > 0 && !f.read((char*) raw.data(), (std::streamsize) (raw.size() * sizeof(uint16_t)))) return false;
    if (!f.read((char*) &m1, 8) || m1 != kSlotExpertsMagic) return false;
    // Reject trailing garbage
    char extra = 0;
    if (f.read(&extra, 1)) return false;
    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const int l = (int) raw[(size_t) i * 2];
        const int e = (int) raw[(size_t) i * 2 + 1];
        if (l < 0 || l >= (int) exp_nl) { out.clear(); return false; }
        out.emplace_back(l, e);
    }
    return true;
}

}   // namespace maya::ds4
