// include/strata/q4lite/q4_file.hpp - a Qwen4-35B-A3B `.strata v1.1` file opened for the engine (CPU only): the container reader
// (strata::artifact::StrataFileReader), the parsed manifest, by-name access to Section 1 / 2 tensors and the Section 3 / 4 expert slabs.
// The pattern of strata::ling32::Ling32File; kept separate so that Ling stays untouched.
#pragma once

#include "strata/artifact/strata_reader.hpp"
#include "strata/q4lite/q4_manifest.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::q4lite {

constexpr uint64_t kPage16K = 16384;

// Superblock bytes (256 weights) of an expert/dense code id (strata::quant::sk::SkCode; 7 = S2_E8P).  0 = unknown.
inline int sk_bytes(int code) {
    switch (code) {
        case 1: return 58;   // S1.5 ternary
        case 2: return 70;   // S2_K
        case 3: return 102;  // S3_K
        case 4: return 134;  // S4_K
        case 5: return 166;  // S5_K
        case 6: return 198;  // S6_K
        case 7: return 70;   // S2_E8P (E8 lattice codebook)
        case 8: return 262;  // S8_K
        default: return 0;
    }
}

class Q4File {
public:
    // Opens and validates: a 16 KiB-layout file whose manifest is a qwen4_moe one (or an MTP / shard sidecar).
    bool open(const std::string& path, std::string& err, bool keep_text = false);
    void close() { rd_.close(); man_ = Manifest{}; path_.clear(); }
    const std::string& path() const noexcept { return path_; }

    const Manifest& man() const noexcept { return man_; }
    const Q4Cfg& cfg() const noexcept { return man_.cfg; }
    const artifact::StrataFileReader& reader() const noexcept { return rd_; }
    uint64_t section_offset(int id) const { return rd_.header().sections[id].file_offset; }
    uint64_t section_bytes(int id) const { return rd_.header().sections[id].byte_length; }

    // Raw bytes of a tensor of Section 1 (section = 1) or Section 2 (section = 2).
    bool read_tensor(const TensorInfo& t, int section, std::vector<uint8_t>& out, std::string& err) const;
    bool read_tensor(const TensorInfo& t, int section, void* dst, std::string& err) const;
    // Section 1 / 2 tensor decoded to float32 (S_K 4/5/6/8, BF16, F16, F32).  Other formats are refused.
    bool read_float(const TensorInfo& t, int section, std::vector<float>& out, std::string& err) const;

    // The Section 3 entry of routed expert `eid` of layer `il`.
    const artifact::StrataExpertEntry& expert(int il, int eid) const {
        return rd_.expert_directory()[static_cast<size_t>(il) * man_.n_experts_per_layer + eid];
    }
    uint64_t expert_file_offset(int il, int eid) const { return section_offset(4) + expert(il, eid).body_offset; }
    // Checks the directory against the manifest: count, ids, alignment, slab sizes, dn_offset, no overlap / gap.
    bool validate_directory(std::string& err) const;

private:
    artifact::StrataFileReader rd_;
    Manifest man_;
    std::string path_;
};

}  // namespace strata::q4lite
