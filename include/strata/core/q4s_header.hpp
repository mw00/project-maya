// include/strata/core/q4s_header.hpp - Per-expert 256-byte blob header and layout metadata for Q4S (.strata Section 4) experts.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::core {

/// Synthetic NativeFmt type id for Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation) experts.
/// Bypasses ggml type tables (like tq_supported).
inline constexpr int kNativeTypeQ4s = 150;

/// 256-byte header prepended to every Q4S expert blob in VRAM (and synthesized by Q4sExpertSource::blob_parts).
/// Part 0 (offset 0, 256 B): Q4sBlobHeader.
/// Part 1 (offset 256, body_bytes): raw .strata Section 4 expert slab body unchanged.
inline constexpr uint32_t kQ4sBlobMagic = 0x31533451u;  // "Q4S1" little-endian
inline constexpr size_t kQ4sHeaderBytes = 256;

inline constexpr uint16_t kQ4sFlagHasSxd = 1u << 0;

struct alignas(64) Q4sBlobHeader {
    uint32_t magic = kQ4sBlobMagic;  ///< 0x31533451 ("Q4S1")
    uint8_t  gu_code = 0;            ///< S_K code (1..8) of W_gu [2*n_ff, n_embd]
    uint8_t  dn_code = 0;            ///< S_K code (1..8) of W_dn [n_embd, n_ff]
    uint16_t flags = 0;              ///< bit 0 (kQ4sFlagHasSxd): body starts with fp16 S_xd[n_ff]
    uint32_t dn_off = 0;             ///< byte offset of W_dn from start of body (blob + 256)
    uint32_t body_bytes = 0;         ///< byte length of raw Section 4 slab body
    int32_t  sxd_off = 0;            ///< byte offset of fp16 S_xd[n_ff] from start of body (0 for trunk layers, -1 when absent e.g. MTP.strata)
    uint32_t gu_off = 0;             ///< byte offset of W_gu from start of body (2 * n_ff when sxd_off >= 0, 0 when sxd_off < 0)
    uint32_t layer = 0;              ///< layer index (0..n_layers-1, or 0 for MTP)
    uint32_t expert = 0;             ///< expert index (0..n_expert-1)
    uint8_t  reserved[224] = {};     ///< zero-padded to 256 bytes
};
static_assert(sizeof(Q4sBlobHeader) == kQ4sHeaderBytes, "Q4sBlobHeader must be 256 bytes");

/// Metadata entry for one (layer, expert) in ExpertLayout's per-expert Q4S mode (`sk == true`, native_experts.txt v6).
/// Line syntax in native_experts.txt v6:
///   # strata native experts v6 (n_expert 256)
///   sk <layer> <expert> <gu_code> <dn_code> <dn_off> <body_bytes> [sxd_off]
/// When sxd_off is omitted, defaults to 0 (gu_off = 2 * n_ff, flags = kQ4sFlagHasSxd).
/// When sxd_off < 0, gu_off = 0 and flags = 0 (MTP.strata).
struct Q4sExpertMeta {
    uint8_t  gu_code = 0;
    uint8_t  dn_code = 0;
    uint16_t flags = kQ4sFlagHasSxd;
    uint32_t dn_off = 0;
    uint32_t body_bytes = 0;
    int32_t  sxd_off = 0;
    uint32_t gu_off = 0;
};

inline Q4sBlobHeader make_q4s_blob_header(const Q4sExpertMeta& m, uint32_t layer, uint32_t expert) {
    Q4sBlobHeader h{};
    h.magic = kQ4sBlobMagic;
    h.gu_code = m.gu_code;
    h.dn_code = m.dn_code;
    h.flags = m.flags;
    h.dn_off = m.dn_off;
    h.body_bytes = m.body_bytes;
    h.sxd_off = m.sxd_off;
    h.gu_off = m.gu_off;
    h.layer = layer;
    h.expert = expert;
    return h;
}

inline Q4sBlobHeader make_q4s_blob_header(uint8_t gu_code, uint8_t dn_code,
                                          uint32_t dn_off, uint32_t body_bytes,
                                          int32_t sxd_off, uint32_t gu_off,
                                          uint32_t layer, uint32_t expert) {
    Q4sExpertMeta m{};
    m.gu_code = gu_code;
    m.dn_code = dn_code;
    m.flags = (sxd_off >= 0) ? kQ4sFlagHasSxd : 0u;
    m.dn_off = dn_off;
    m.body_bytes = body_bytes;
    m.sxd_off = sxd_off;
    m.gu_off = gu_off;
    return make_q4s_blob_header(m, layer, expert);
}

}  // namespace strata::core
