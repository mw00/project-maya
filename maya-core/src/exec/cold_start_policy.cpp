// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cold_start_policy.cpp - Implementation of H41j1 shared-core cold-start, fast CRC32C,
// parallel per-GPU cold upload, distributed indexing (IDX0/IDX_POOL/IDX_STRIPE),
// offset-sorted SSD layer-ahead prefetch, and NCEPROF1 profile blend.
#include "cold_start_policy.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#endif

#if defined(__SSE4_2__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define MAYA_HAVE_HW_CRC32C_X86 1
#else
#define MAYA_HAVE_HW_CRC32C_X86 0
#endif

namespace maya::exec {
namespace {

constexpr uint32_t kCrc32cPoly = 0x82F63B78u;

struct Crc32cTables {
    uint32_t t[8][256]{};
    Crc32cTables() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? ((c >> 1) ^ kCrc32cPoly) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = t[0][i];
            for (int slice = 1; slice < 8; ++slice) {
                c = (c >> 8) ^ t[0][c & 0xFFu];
                t[slice][i] = c;
            }
        }
    }
};

const Crc32cTables &crc32c_tables() {
    static const Crc32cTables tbl;
    return tbl;
}

bool eq_ci_trim(const char *s, const char *lit) noexcept {
    if (s == nullptr || lit == nullptr) return false;
    while (*s && std::isspace(static_cast<unsigned char>(*s))) ++s;
    const char *e = s;
    while (*e) ++e;
    while (e > s && std::isspace(static_cast<unsigned char>(*(e - 1)))) --e;
    const size_t n = static_cast<size_t>(e - s);
    size_t i = 0;
    for (; i < n && lit[i] != '\0'; ++i) {
        const unsigned char a = static_cast<unsigned char>(s[i]);
        const unsigned char b = static_cast<unsigned char>(lit[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return i == n && lit[i] == '\0';
}

void append_u32_le(std::vector<uint8_t> &buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void append_u64_le(std::vector<uint8_t> &buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
    }
}

uint32_t read_u32_le(const uint8_t *p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

uint64_t read_u64_le(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) {
        v |= static_cast<uint64_t>(p[i]) << (8 * i);
    }
    return v;
}

std::filesystem::path utf8_fs_path(const std::string &s) {
#if defined(__cpp_char8_t)
    std::u8string u8(reinterpret_cast<const char8_t *>(s.data()), s.size());
    return std::filesystem::path(u8);
#else
    return std::filesystem::u8path(s);
#endif
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. Fast CRC32C & Parallel Per-GPU Cold Upload
// -----------------------------------------------------------------------------

uint32_t fast_crc32c(const void *data, size_t len, uint32_t seed) noexcept {
    if (data == nullptr || len == 0u) return seed;
    const auto *p = static_cast<const uint8_t *>(data);
    uint32_t crc  = ~seed;

#if MAYA_HAVE_HW_CRC32C_X86
    uint64_t crc64 = crc;
    while (len >= 8u) {
        uint64_t word = 0;
        std::memcpy(&word, p, sizeof(word));
        crc64 = _mm_crc32_u64(crc64, word);
        p += 8u;
        len -= 8u;
    }
    crc = static_cast<uint32_t>(crc64);
    while (len >= 1u) {
        crc = _mm_crc32_u8(crc, *p++);
        --len;
    }
    return ~crc;
#else
    const auto &tbl = crc32c_tables();
    while (len >= 8u) {
        uint32_t lo = 0, hi = 0;
        std::memcpy(&lo, p, 4u);
        std::memcpy(&hi, p + 4u, 4u);
        lo ^= crc;
        crc = tbl.t[7][lo & 0xFFu] ^ tbl.t[6][(lo >> 8) & 0xFFu] ^
              tbl.t[5][(lo >> 16) & 0xFFu] ^ tbl.t[4][(lo >> 24) & 0xFFu] ^
              tbl.t[3][hi & 0xFFu] ^ tbl.t[2][(hi >> 8) & 0xFFu] ^
              tbl.t[1][(hi >> 16) & 0xFFu] ^ tbl.t[0][(hi >> 24) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    while (len-- > 0u) {
        crc = (crc >> 8) ^ tbl.t[0][(crc ^ *p++) & 0xFFu];
    }
    return ~crc;
#endif
}

void parallel_gpu_cold_upload(size_t n_gpus, const std::function<void(size_t)> &upload_fn) {
    if (n_gpus == 0u || !upload_fn) return;
    if (n_gpus == 1u) {
        upload_fn(0u);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(n_gpus);
    std::mutex err_mu;
    std::exception_ptr first_err = nullptr;

    for (size_t g = 0; g < n_gpus; ++g) {
        workers.emplace_back([g, &upload_fn, &err_mu, &first_err]() {
            try {
                upload_fn(g);
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    for (auto &t : workers) {
        if (t.joinable()) t.join();
    }
    if (first_err) {
        std::rethrow_exception(first_err);
    }
}

// -----------------------------------------------------------------------------
// 2. Distributed Indexer: IDX0 / IDX_POOL / IDX_STRIPE
// -----------------------------------------------------------------------------

const char *dist_index_mode_name(DistIndexMode mode) noexcept {
    switch (mode) {
        case DistIndexMode::idx0:       return "IDX0";
        case DistIndexMode::idx_pool:   return "IDX_POOL";
        case DistIndexMode::idx_stripe: return "IDX_STRIPE";
    }
    return "IDX0";
}

DistIndexMode parse_dist_index_mode(const char *env_val, uint32_t tp_degree, uint32_t max_ctx) noexcept {
    if (tp_degree <= 1u) return DistIndexMode::idx0;
    if (eq_ci_trim(env_val, "idx0") || eq_ci_trim(env_val, "0") || eq_ci_trim(env_val, "rank0")) {
        return DistIndexMode::idx0;
    }
    if (eq_ci_trim(env_val, "idx_pool") || eq_ci_trim(env_val, "pool")) return DistIndexMode::idx_pool;
    if (eq_ci_trim(env_val, "idx_stripe") || eq_ci_trim(env_val, "stripe")) return DistIndexMode::idx_stripe;
    // Auto policy: stripe for multi-GPU long contexts, pool for shorter multi-GPU contexts.
    return (max_ctx >= 32768u) ? DistIndexMode::idx_stripe : DistIndexMode::idx_pool;
}

DistIndexPlan DistIndexPlan::create(DistIndexMode mode, uint32_t tp_degree,
                                    const std::vector<uint64_t> &rank_free_bytes) {
    DistIndexPlan p{};
    p.tp_degree = std::max<uint32_t>(1u, tp_degree);
    p.mode      = (p.tp_degree <= 1u) ? DistIndexMode::idx0 : mode;
    p.rank_weights.assign(p.tp_degree, 1u);
    if (p.mode == DistIndexMode::idx_pool && rank_free_bytes.size() == p.tp_degree) {
        uint64_t min_nz = 0;
        for (uint64_t b : rank_free_bytes) {
            if (b > 0u && (min_nz == 0u || b < min_nz)) min_nz = b;
        }
        if (min_nz > 0u) {
            for (uint32_t r = 0; r < p.tp_degree; ++r) {
                const uint64_t ratio = (rank_free_bytes[r] + min_nz / 2u) / min_nz;
                p.rank_weights[r] = static_cast<uint32_t>(std::clamp<uint64_t>(ratio, 1u, 16u));
            }
        }
    }
    return p;
}

uint32_t DistIndexPlan::owner_rank(uint32_t pos) const noexcept {
    if (tp_degree <= 1u || mode == DistIndexMode::idx0) return 0u;
    if (mode == DistIndexMode::idx_stripe) return pos % tp_degree;
    // IDX_POOL: weighted round-robin cycle so larger-headroom GPUs hold proportionally more index rows.
    uint32_t total_w = 0u;
    for (uint32_t w : rank_weights) total_w += std::max<uint32_t>(1u, w);
    if (total_w == 0u) return pos % tp_degree;
    uint32_t rem = pos % total_w;
    for (uint32_t r = 0; r < tp_degree; ++r) {
        const uint32_t w = std::max<uint32_t>(1u, rank_weights[r]);
        if (rem < w) return r;
        rem -= w;
    }
    return 0u;
}

uint32_t DistIndexPlan::local_slot(uint32_t pos) const noexcept {
    if (tp_degree <= 1u || mode == DistIndexMode::idx0) return pos;
    if (mode == DistIndexMode::idx_stripe) return pos / tp_degree;
    uint32_t total_w = 0u;
    for (uint32_t w : rank_weights) total_w += std::max<uint32_t>(1u, w);
    if (total_w == 0u) return pos / tp_degree;
    const uint32_t cycle = pos / total_w;
    uint32_t rem         = pos % total_w;
    for (uint32_t r = 0; r < tp_degree; ++r) {
        const uint32_t w = std::max<uint32_t>(1u, rank_weights[r]);
        if (rem < w) return cycle * w + rem;
        rem -= w;
    }
    return pos;
}

uint32_t DistIndexPlan::global_pos(uint32_t rank, uint32_t slot) const noexcept {
    if (tp_degree <= 1u || mode == DistIndexMode::idx0) return slot;
    if (mode == DistIndexMode::idx_stripe) return slot * tp_degree + rank;
    uint32_t total_w = 0u;
    uint32_t prefix  = 0u;
    for (uint32_t r = 0; r < tp_degree; ++r) {
        const uint32_t w = std::max<uint32_t>(1u, rank_weights[r]);
        if (r < rank) prefix += w;
        total_w += w;
    }
    const uint32_t rw = (rank < rank_weights.size()) ? std::max<uint32_t>(1u, rank_weights[rank]) : 1u;
    const uint32_t cycle = slot / rw;
    const uint32_t in_r  = slot % rw;
    return cycle * total_w + prefix + in_r;
}

uint32_t DistIndexPlan::rank_capacity(uint32_t rank, uint32_t total_ctx) const noexcept {
    if (rank >= tp_degree || total_ctx == 0u) return 0u;
    if (tp_degree <= 1u || mode == DistIndexMode::idx0) return (rank == 0u) ? total_ctx : 0u;
    if (mode == DistIndexMode::idx_stripe) {
        return (total_ctx + tp_degree - 1u - rank) / tp_degree;
    }
    uint32_t total_w = 0u;
    uint32_t prefix  = 0u;
    for (uint32_t r = 0; r < tp_degree; ++r) {
        const uint32_t w = std::max<uint32_t>(1u, rank_weights[r]);
        if (r < rank) prefix += w;
        total_w += w;
    }
    const uint32_t rw        = std::max<uint32_t>(1u, rank_weights[rank]);
    const uint32_t full_cyc  = total_ctx / total_w;
    const uint32_t tail      = total_ctx % total_w;
    const uint32_t tail_for_r = (tail > prefix) ? std::min<uint32_t>(rw, tail - prefix) : 0u;
    return full_cyc * rw + tail_for_r;
}

std::vector<DistIndexCandidate> merge_striped_topk(
    const std::vector<std::vector<DistIndexCandidate>> &per_rank, uint32_t top_k) {
    std::vector<DistIndexCandidate> merged;
    if (top_k == 0u) return merged;
    size_t total = 0u;
    for (const auto &v : per_rank) total += v.size();
    merged.reserve(total);
    for (const auto &v : per_rank) {
        merged.insert(merged.end(), v.begin(), v.end());
    }
    auto cmp = [](const DistIndexCandidate &a, const DistIndexCandidate &b) {
        const bool a_nan = std::isnan(a.score);
        const bool b_nan = std::isnan(b.score);
        if (a_nan != b_nan) return !a_nan;
        if (a.score != b.score) return a.score > b.score;
        return a.pos < b.pos;
    };
    if (merged.size() > top_k) {
        std::nth_element(merged.begin(), merged.begin() + top_k, merged.end(), cmp);
        merged.resize(top_k);
    }
    std::sort(merged.begin(), merged.end(), cmp);
    return merged;
}

// -----------------------------------------------------------------------------
// 3. Offset-Sorted SSD Layer-Ahead Prefetch (#2141)
// -----------------------------------------------------------------------------

std::vector<SsdReadSpan> SsdLayerPrefetcher::sort_and_coalesce(std::vector<SsdReadSpan> spans,
                                                               uint64_t max_merge_gap) {
    spans.erase(std::remove_if(spans.begin(), spans.end(),
                               [](const SsdReadSpan &s) { return s.length == 0u; }),
                spans.end());
    if (spans.empty()) return spans;

    std::sort(spans.begin(), spans.end(), [](const SsdReadSpan &a, const SsdReadSpan &b) {
        if (a.file_id != b.file_id) return a.file_id < b.file_id;
        if (a.fd != b.fd) return a.fd < b.fd;
        if (a.offset != b.offset) return a.offset < b.offset;
        return a.length > b.length;
    });

    std::vector<SsdReadSpan> out;
    out.reserve(spans.size());
    out.push_back(spans[0]);
    for (size_t i = 1; i < spans.size(); ++i) {
        SsdReadSpan &cur       = out.back();
        const SsdReadSpan &nxt = spans[i];
        const uint64_t cur_end = cur.offset + cur.length;
        const bool same_file   = (cur.file_id == nxt.file_id && cur.fd == nxt.fd);
        if (same_file && nxt.offset <= cur_end + max_merge_gap) {
            const uint64_t nxt_end = nxt.offset + nxt.length;
            if (nxt_end > cur_end) {
                cur.length = nxt_end - cur.offset;
            }
        } else {
            out.push_back(nxt);
        }
    }
    return out;
}

size_t SsdLayerPrefetcher::prefetch_layer(std::vector<SsdReadSpan> spans, uint64_t max_merge_gap) {
    const uint64_t in_count = spans.size();
    auto merged             = sort_and_coalesce(std::move(spans), max_merge_gap);
    uint64_t bytes          = 0u;
    for (const auto &sp : merged) {
        bytes += sp.length;
#if defined(__linux__)
        if (sp.fd >= 0 && sp.length > 0u) {
            (void) ::posix_fadvise(sp.fd, static_cast<off_t>(sp.offset),
                                   static_cast<off_t>(sp.length), POSIX_FADV_WILLNEED);
        }
#endif
    }
    calls_.fetch_add(1u, std::memory_order_relaxed);
    spans_in_.fetch_add(in_count, std::memory_order_relaxed);
    spans_coalesced_.fetch_add(merged.size(), std::memory_order_relaxed);
    bytes_prefetched_.fetch_add(bytes, std::memory_order_relaxed);
    return merged.size();
}

SsdPrefetchStats SsdLayerPrefetcher::stats() const noexcept {
    SsdPrefetchStats s{};
    s.calls            = calls_.load(std::memory_order_relaxed);
    s.spans_in         = spans_in_.load(std::memory_order_relaxed);
    s.spans_coalesced  = spans_coalesced_.load(std::memory_order_relaxed);
    s.bytes_prefetched = bytes_prefetched_.load(std::memory_order_relaxed);
    return s;
}

void SsdLayerPrefetcher::reset_stats() noexcept {
    calls_.store(0u, std::memory_order_relaxed);
    spans_in_.store(0u, std::memory_order_relaxed);
    spans_coalesced_.store(0u, std::memory_order_relaxed);
    bytes_prefetched_.store(0u, std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// 4. NCEPROF1 Profile Serialization & Blend
// -----------------------------------------------------------------------------

namespace {
constexpr char kNceProfMagic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
constexpr uint32_t kNceProfVersion = 1u;
constexpr size_t kNceProfHeaderBytes = 24u;        // 8 magic + 4 version + 4 n_layer + 4 n_expert + 4 crc32c
constexpr size_t kNceProfLegacyHeaderBytes = 20u;  // v1.2.45 layout: 8 magic + 4 n_layer + 4 n_expert + 4 has_mtp
constexpr uint64_t kNceProfMaxEntries = (1ULL << 26);

enum class NceProfFormat : uint8_t {
    Invalid = 0,
    V1Crc   = 1,
    Legacy  = 2,
};

struct NceProfHeaderInfo {
    NceProfFormat format         = NceProfFormat::Invalid;
    uint32_t      n_layer        = 0;
    uint32_t      n_expert       = 0;
    bool          has_mtp        = false;
    uint32_t      stored_crc     = 0;
    uint64_t      expected_bytes = 0;
};

NceProfHeaderInfo parse_nceprof1_header(const uint8_t *hdr, size_t hdr_len, uint64_t total_len) {
    NceProfHeaderInfo info{};
    if (hdr == nullptr || hdr_len < kNceProfLegacyHeaderBytes || total_len < kNceProfLegacyHeaderBytes) {
        return info;
    }
    if (std::memcmp(hdr, kNceProfMagic, 8u) != 0) {
        return info;
    }

    // 1. Primary 24-byte CRC32C-checked layout (total_len % 8 == 0).
    if (hdr_len >= kNceProfHeaderBytes && total_len >= kNceProfHeaderBytes) {
        const uint32_t version    = read_u32_le(hdr + 8u);
        const uint32_t n_layer    = read_u32_le(hdr + 12u);
        const uint32_t n_expert   = read_u32_le(hdr + 16u);
        const uint32_t stored_crc = read_u32_le(hdr + 20u);
        if (version == kNceProfVersion && n_layer > 0u && n_expert > 0u) {
            const uint64_t n_entries = static_cast<uint64_t>(n_layer) * static_cast<uint64_t>(n_expert);
            if (n_entries <= kNceProfMaxEntries) {
                const uint64_t expected = kNceProfHeaderBytes + n_entries * sizeof(uint64_t);
                if (total_len == expected) {
                    info.format         = NceProfFormat::V1Crc;
                    info.n_layer        = n_layer;
                    info.n_expert       = n_expert;
                    info.has_mtp        = false;
                    info.stored_crc     = stored_crc;
                    info.expected_bytes = expected;
                    return info;
                }
            }
        }
    }

    // 2. Legacy v1.2.45 20-byte layout:
    //    8 magic + u32 n_layer + u32 n_expert + u32 has_mtp (0 or 1) + u64[(n_layer + has_mtp) * n_expert].
    //    Exact length satisfies total_len % 8 == 4, disjoint from 24-byte layout (total_len % 8 == 0).
    const uint32_t leg_layers  = read_u32_le(hdr + 8u);
    const uint32_t leg_experts = read_u32_le(hdr + 12u);
    const uint32_t leg_has_mtp = read_u32_le(hdr + 16u);
    if (leg_layers == 0u || leg_experts == 0u || leg_has_mtp > 1u) {
        return info;
    }
    const uint64_t total_rows    = static_cast<uint64_t>(leg_layers) + static_cast<uint64_t>(leg_has_mtp);
    const uint64_t total_entries = total_rows * static_cast<uint64_t>(leg_experts);
    if (total_entries > kNceProfMaxEntries) {
        return info;
    }
    const uint64_t expected = kNceProfLegacyHeaderBytes + total_entries * sizeof(uint64_t);
    if (total_len != expected) {
        return info;
    }
    info.format         = NceProfFormat::Legacy;
    info.n_layer        = leg_layers;
    info.n_expert       = leg_experts;
    info.has_mtp        = (leg_has_mtp == 1u);
    info.expected_bytes = expected;
    return info;
}
}  // namespace

std::vector<uint8_t> serialize_nceprof1(const NcExpertProfile &prof) {
    if (!prof.valid()) return {};
    const size_t n_entries = prof.counts.size();
    std::vector<uint8_t> buf;
    buf.reserve(kNceProfHeaderBytes + n_entries * sizeof(uint64_t));
    buf.insert(buf.end(), kNceProfMagic, kNceProfMagic + 8);
    append_u32_le(buf, kNceProfVersion);
    append_u32_le(buf, prof.n_layer);
    append_u32_le(buf, prof.n_expert);
    append_u32_le(buf, 0u);  // CRC placeholder at offset 20
    for (uint64_t c : prof.counts) {
        append_u64_le(buf, c);
    }
    const uint32_t crc = fast_crc32c(buf.data() + kNceProfHeaderBytes, n_entries * sizeof(uint64_t));
    buf[20] = static_cast<uint8_t>(crc & 0xFFu);
    buf[21] = static_cast<uint8_t>((crc >> 8) & 0xFFu);
    buf[22] = static_cast<uint8_t>((crc >> 16) & 0xFFu);
    buf[23] = static_cast<uint8_t>((crc >> 24) & 0xFFu);
    return buf;
}

bool deserialize_nceprof1(const uint8_t *data, size_t len, NcExpertProfile &out) {
    if (data == nullptr || len < kNceProfLegacyHeaderBytes) return false;
    const NceProfHeaderInfo hi = parse_nceprof1_header(data, std::min(len, kNceProfHeaderBytes), len);
    if (hi.format == NceProfFormat::Invalid) return false;

    const size_t trunk_entries = static_cast<size_t>(hi.n_layer) * static_cast<size_t>(hi.n_expert);
    NcExpertProfile tmp{};
    tmp.n_layer  = hi.n_layer;
    tmp.n_expert = hi.n_expert;
    tmp.has_mtp  = hi.has_mtp;

    if (hi.format == NceProfFormat::V1Crc) {
        const size_t payload_bytes = trunk_entries * sizeof(uint64_t);
        const uint32_t calc_crc = fast_crc32c(data + kNceProfHeaderBytes, payload_bytes);
        if (calc_crc != hi.stored_crc) return false;
        tmp.counts.resize(trunk_entries);
        const uint8_t *p = data + kNceProfHeaderBytes;
        for (size_t i = 0; i < trunk_entries; ++i) {
            tmp.counts[i] = read_u64_le(p + i * 8u);
        }
        out = std::move(tmp);
        return true;
    }

    // Legacy 20-byte layout with optional separate MTP row (has_mtp == 1).
    tmp.counts.resize(trunk_entries);
    const uint8_t *p = data + kNceProfLegacyHeaderBytes;
    for (size_t i = 0; i < trunk_entries; ++i) {
        tmp.counts[i] = read_u64_le(p + i * 8u);
    }
    if (hi.has_mtp) {
        tmp.mtp_counts.resize(hi.n_expert);
        const uint8_t *mp = p + trunk_entries * 8u;
        for (size_t i = 0; i < hi.n_expert; ++i) {
            tmp.mtp_counts[i] = read_u64_le(mp + i * 8u);
        }
    }
    out = std::move(tmp);
    return true;
}

bool save_nceprof1_file(const std::string &path, const NcExpertProfile &prof) {
    const auto blob = serialize_nceprof1(prof);
    if (blob.empty() || path.empty()) return false;
    std::ofstream ofs(utf8_fs_path(path), std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    return static_cast<bool>(ofs);
}

bool load_nceprof1_file(const std::string &path, NcExpertProfile &out) {
    if (path.empty()) return false;
    std::ifstream ifs(utf8_fs_path(path), std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    const std::streamoff sz = ifs.tellg();
    if (sz < static_cast<std::streamoff>(kNceProfLegacyHeaderBytes)) return false;
    const uint64_t total_len = static_cast<uint64_t>(sz);

    // Read only the fixed header and validate exact file byte size BEFORE allocating or reading the payload.
    const size_t hdr_read = static_cast<size_t>(std::min<uint64_t>(total_len, kNceProfHeaderBytes));
    uint8_t hdr[kNceProfHeaderBytes]{};
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char *>(hdr), static_cast<std::streamsize>(hdr_read))) return false;
    const NceProfHeaderInfo hi = parse_nceprof1_header(hdr, hdr_read, total_len);
    if (hi.format == NceProfFormat::Invalid || hi.expected_bytes != total_len) return false;

    std::vector<uint8_t> buf(static_cast<size_t>(total_len));
    std::memcpy(buf.data(), hdr, hdr_read);
    if (total_len > hdr_read) {
        if (!ifs.read(reinterpret_cast<char *>(buf.data() + hdr_read),
                      static_cast<std::streamsize>(total_len - hdr_read))) {
            return false;
        }
    }
    return deserialize_nceprof1(buf.data(), buf.size(), out);
}

NcExpertProfile blend_nceprof1(const NcExpertProfile &base, const NcExpertProfile &observed, float alpha) {
    if (!base.valid()) return observed;
    if (!observed.valid()) return base;
    if (base.n_layer != observed.n_layer || base.n_expert != observed.n_expert) return observed;

    const double a = std::clamp<double>(static_cast<double>(alpha), 0.0, 1.0);
    const double b = 1.0 - a;

    NcExpertProfile out{};
    out.n_layer  = base.n_layer;
    out.n_expert = base.n_expert;
    out.counts.resize(base.counts.size(), 0u);

    for (size_t i = 0; i < out.counts.size(); ++i) {
        const double blended = b * static_cast<double>(base.counts[i]) +
                               a * static_cast<double>(observed.counts[i]);
        out.counts[i] = static_cast<uint64_t>(std::llround(std::max(0.0, blended)));
    }
    if (base.has_mtp && observed.has_mtp) {
        out.has_mtp = true;
        out.mtp_counts.resize(base.n_expert, 0u);
        for (size_t i = 0; i < out.mtp_counts.size(); ++i) {
            const double blended = b * static_cast<double>(base.mtp_counts[i]) +
                                   a * static_cast<double>(observed.mtp_counts[i]);
            out.mtp_counts[i] = static_cast<uint64_t>(std::llround(std::max(0.0, blended)));
        }
    } else if (observed.has_mtp) {
        out.has_mtp    = true;
        out.mtp_counts = observed.mtp_counts;
    } else if (base.has_mtp) {
        out.has_mtp    = true;
        out.mtp_counts = base.mtp_counts;
    }
    return out;
}

}  // namespace maya::exec
