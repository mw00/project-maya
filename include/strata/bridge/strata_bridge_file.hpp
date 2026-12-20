// include/strata/bridge/strata_bridge_file.hpp - the `.strata-bridge` container: translator weights for one
// (source model -> target model) hybrid cache bridge (q4_cache_bridge.hpp), versioned and checksummed.
//
// Layout (all integers little-endian, offsets in bytes from the start of the file):
//
//   [0, 512)                 header (BridgeHeaderLayout below; two GeometryRecord blocks for source and target)
//   [512, 512 + 160 * n)     tensor index, one 160-byte entry per tensor (BridgeEntryLayout)
//   [data_offset, file_end)  tensor payloads, each starting on a 64-byte boundary (data_offset itself is 64-aligned)
//
// Integrity: header_crc is the CRC-32 (IEEE 802.3 polynomial, the one zlib.crc32 computes) of the 512 header bytes
// with the header_crc field read as zero, followed by the whole index.  Each index entry carries the CRC-32 of its
// payload.  The loader refuses: a wrong magic, a newer version, a size field that disagrees with the file, a
// truncated or over-long file, an entry outside the data region or not 64-aligned, a byte count that disagrees with
// its dtype and shape, a duplicate or unterminated name, and any checksum mismatch.  terminal/tools/q4_bridge_train.py
// writes the same bytes (its tests compare a golden file written by both sides).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::bridge {

inline constexpr char kBridgeMagic[8] = {'S', 'T', 'R', 'A', 'T', 'A', 'B', 'R'};
inline constexpr uint32_t kBridgeVersion = 1;
inline constexpr uint32_t kBridgeHeaderBytes = 512;
inline constexpr uint32_t kBridgeEntryBytes = 160;
inline constexpr uint32_t kBridgeAlign = 64;
inline constexpr uint32_t kBridgeMaxDims = 6;
inline constexpr uint32_t kBridgeNameBytes = 64;
inline constexpr uint32_t kBridgeModelIdBytes = 64;
inline constexpr uint32_t kBridgeMaxTensors = 1u << 20;

/// Header flags.
inline constexpr uint32_t kBridgeFlagL0Codebook = 1u << 0;   ///< l0.proj + l0.codebook present (token-id recovery)

/// Byte offsets of the fixed header fields (the Python exporter uses the same table).
struct BridgeHeaderLayout {
    static constexpr size_t magic = 0;            // char[8]
    static constexpr size_t version = 8;          // u32
    static constexpr size_t header_bytes = 12;    // u32 (= 512)
    static constexpr size_t entry_bytes = 16;     // u32 (= 160)
    static constexpr size_t n_tensors = 20;       // u32
    static constexpr size_t index_offset = 24;    // u64 (= 512)
    static constexpr size_t data_offset = 32;     // u64, 64-aligned
    static constexpr size_t file_bytes = 40;      // u64
    static constexpr size_t header_crc = 48;      // u32
    static constexpr size_t flags = 52;           // u32
    static constexpr size_t nu = 56;              // u32: source QSA layers per target QSA layer
    static constexpr size_t replay_tail = 60;     // u32: template tail tokens the target replays natively
    static constexpr size_t src_model = 64;       // char[64], NUL-padded
    static constexpr size_t dst_model = 128;      // char[64]
    static constexpr size_t src_geometry = 192;   // GeometryRecord (128 bytes)
    static constexpr size_t dst_geometry = 320;   // GeometryRecord (128 bytes)
    static constexpr size_t alignment = 448;      // u32 (= 64)
    static constexpr size_t token_dim = 452;      // u32: width of e_T(id) appended to the K/V/indexer inputs (0: none)
    static constexpr size_t l0_dim = 456;         // u32: codebook width (0 without the codebook)
    // [460, 512) reserved, zero
};

/// Byte offsets inside one 128-byte geometry record.
struct GeometryRecordLayout {
    static constexpr size_t n_layers = 0, n_gdn = 4, n_qsa = 8, gdn_hk = 12, gdn_hv = 16, gdn_dk = 20, gdn_dv = 24,
                            conv_channels = 28, conv_hist = 32, qsa_kv_heads = 36, qsa_head_dim = 40, rope_dims = 44,
                            idx_dim = 48, idx_block = 52, d_embed = 56, vocab = 60, ple_hist = 64, qsa_interval = 68,
                            rope_theta = 72 /* f64 */, norm_eps = 80 /* f64 */;
    static constexpr size_t bytes = 128;   // [88, 128) reserved, zero
};

/// Byte offsets inside one 160-byte index entry.
struct BridgeEntryLayout {
    static constexpr size_t name = 0;        // char[64], NUL-terminated
    static constexpr size_t dtype = 64;      // u32 (BridgeDType)
    static constexpr size_t ndim = 68;       // u32, 1..6
    static constexpr size_t shape = 72;      // u64[6], unused dims = 0
    static constexpr size_t offset = 120;    // u64, relative to data_offset, 64-aligned
    static constexpr size_t nbytes = 128;    // u64
    static constexpr size_t crc = 136;       // u32, CRC-32 of the payload
    // [140, 160) reserved, zero
};

enum class BridgeDType : uint32_t { F32 = 0, BF16 = 1 };
inline size_t dtype_bytes(BridgeDType t) { return t == BridgeDType::BF16 ? 2 : 4; }

/// The shape of one hybrid (Gated DeltaNet + QSA) model, as far as its cache is concerned.  Runtime data, not a
/// compile-time constant: one bridge library serves every geometry pair.
struct HybridGeometry {
    uint32_t n_layers = 0;        ///< trunk layers
    uint32_t n_gdn = 0;           ///< Gated DeltaNet layers
    uint32_t n_qsa = 0;           ///< QSA (sparse full-attention) layers
    uint32_t gdn_hk = 16;         ///< key heads (q/k groups)
    uint32_t gdn_hv = 0;          ///< value heads (= hk * VPK)
    uint32_t gdn_dk = 128;        ///< state rows (key width)
    uint32_t gdn_dv = 128;        ///< state columns (value width)
    uint32_t conv_channels = 0;   ///< conv history channels: 2 * hk * dk + hv * dv
    uint32_t conv_hist = 3;       ///< conv history taps carried (conv kernel - 1)
    uint32_t qsa_kv_heads = 2;
    uint32_t qsa_head_dim = 256;
    uint32_t rope_dims = 64;      ///< rotated leading slice of each head (and of the indexer key)
    uint32_t idx_dim = 128;       ///< raw / pooled indexer key width
    uint32_t idx_block = 4;       ///< cells per pooled indexer key
    uint32_t d_embed = 0;         ///< token embedding width
    uint32_t vocab = 248320;
    uint32_t ple_hist = 9;        ///< layer-2 PLE conv history steps (0: none)
    uint32_t qsa_interval = 4;    ///< every qsa_interval-th layer is QSA
    double rope_theta = 1e7;
    double norm_eps = 1e-6;       ///< indexer RMSNorm epsilon

    uint32_t vpk() const { return gdn_hk ? gdn_hv / gdn_hk : 0; }
    uint32_t kv_width() const { return qsa_kv_heads * qsa_head_dim; }
    bool operator==(const HybridGeometry&) const = default;
};

/// Shapes from the engine's geometry headers (include/strata/core/geometries/*.hpp).
HybridGeometry geometry_qwen4_35b_a3b();      ///< q4_lite: L=40, GDN 30 x 32 heads (VPK 2), QSA 10 x 2 x 256, n_embd 2048
HybridGeometry geometry_qwen38_flash_next();  ///< L=48, GDN 36 x 48 heads (VPK 3), QSA 12 x 2 x 256, n_embd 2560
HybridGeometry geometry_qwen36_35b_a3b();     ///< same cache shape as Qwen4-35B-A3B
/// Validates internal consistency (hv divisible by hk, n_gdn + n_qsa = n_layers, rope_dims even and <= head_dim ...).
bool geometry_valid(const HybridGeometry& g, std::string* why);

/// One tensor of a bridge file.  Payloads are held as FP32 in memory; `dtype` is the on-disk encoding.
struct BridgeTensor {
    std::string name;
    BridgeDType dtype = BridgeDType::F32;
    std::vector<uint64_t> shape;
    std::vector<float> data;
    uint64_t numel() const;
};

struct BridgeFile {
    uint32_t version = kBridgeVersion;
    uint32_t flags = 0;
    uint32_t nu = 2;
    uint32_t replay_tail = 12;
    uint32_t token_dim = 0;
    uint32_t l0_dim = 0;
    std::string src_model;
    std::string dst_model;
    HybridGeometry src;
    HybridGeometry dst;
    std::vector<BridgeTensor> tensors;

    const BridgeTensor* find(const std::string& name) const;
    BridgeTensor* find(const std::string& name);
};

/// CRC-32 (IEEE, reflected, init/final 0xFFFFFFFF): zlib.crc32(data, crc).
uint32_t crc32_update(uint32_t crc, const void* data, size_t n);
inline uint32_t crc32(const void* data, size_t n) { return crc32_update(0, data, n); }

/// FP32 <-> BF16, round to nearest even (no NaN payload preservation: weights are finite).
uint16_t f32_to_bf16(float f);
float bf16_to_f32(uint16_t h);

/// Serialize / parse.  Both return false with a reason in *err and leave outputs unspecified on failure.
bool serialize_bridge(const BridgeFile& f, std::vector<uint8_t>& out, std::string* err);
bool parse_bridge(const uint8_t* bytes, size_t n, BridgeFile& out, std::string* err);
bool write_bridge_file(const std::string& path, const BridgeFile& f, std::string* err);
bool load_bridge_file(const std::string& path, BridgeFile& out, std::string* err);

}  // namespace strata::bridge
