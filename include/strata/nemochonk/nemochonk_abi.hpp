#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_abi.hpp
//
// Canonical Strata ABI, `.strata v1.2 / v3.1` binary container layout,
// parameterized + production 44-block Megatron topology, codec identifiers,
// hardware target descriptors, and zero-lock CPU/GPU synchronization primitives
// for `NemoChonk-Nano-95B-A7B` (`strata-nemochonk`).
//
// Compatible with C++20 host compilers, NVIDIA CUDA (`sm_60..sm_121`),
// AMD HIP/ROCm (`gfx906..gfx1201`), Apple Metal (`OBJCXX/MSL`), and Intel SYCL.
// =============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_NC_HD __host__ __device__ inline
#else
#define STRATA_NC_HD inline
#endif

namespace strata::nemochonk {

// OCP MXFP4 E2M1 nibble decode without a memory LUT (usable in device code, no local
// stack array): magnitudes x2 = {0,1,2,3,4,6,8,12} packed as nibbles of 0xC8643210.
STRATA_NC_HD int8_t mxfp4_nib_doubled_i8(uint32_t nib) noexcept {
    const int32_t mag2 = static_cast<int32_t>((0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu);
    return static_cast<int8_t>((nib & 8u) ? -mag2 : mag2);
}
STRATA_NC_HD float mxfp4_nib_e2m1_f32(uint32_t nib) noexcept {
    return 0.5f * static_cast<float>(mxfp4_nib_doubled_i8(nib));
}

// -----------------------------------------------------------------------------
// 1. Container & Alignment Constants (`.strata v1.2`, `16 KiB` Page-Aligned)
// -----------------------------------------------------------------------------
inline constexpr uint32_t kPageAlignBytes       = 16384u; // 16 KiB (O_DIRECT / Metal no-copy / VMM)
inline constexpr uint32_t kTensorAlignBytes     = 256u;   // Section 1 & Section 2 internal tensor alignment
inline constexpr uint32_t kSuperblockWeights    = 256u;   // S_K / S2_E8P superblock width
inline constexpr uint32_t kSubgroupWeights      = 64u;    // 4 x 64w sub-groups per superblock
inline constexpr uint32_t kMxfp4BlockWeights    = 32u;    // OCP MXFP4 UE8M0 block width
inline constexpr uint32_t kVmmGranuleBytes      = 2u * 1024u * 1024u; // 2 MiB physical VMM granule
inline constexpr uint32_t kMaxRunningSlots      = 8u;     // C1 .. C8 continuous batching support
inline constexpr uint32_t kMaxSpecTreeNodes     = 8u;     // Target tree verify width per slot
inline constexpr uint32_t kMaxBatchVerifyRows   = kMaxRunningSlots * kMaxSpecTreeNodes; // 64 rows max
inline constexpr uint32_t kMaxSpecTreeDepth     = 6u;     // Anchor (0) + 5 DMTP draft steps (1..5)
inline constexpr uint32_t kDefaultDraftCtxRows  = 1024u;  // Live prompt/output dynamic vocab rows

inline constexpr uint8_t kStrataMagicV12[8] = {'S', 'T', 'R', 'A', 'T', 'A', '\0', '\x01'};
inline constexpr uint8_t kSelfCheckMagic[8] = {'S', 'T', 'C', 'H', 'K', '3',  '1',  '\0'};
inline constexpr uint8_t kDmtp5Magic[8]     = {'D', 'M', 'T', 'P', '5', 'V',  '3',  '1'};

STRATA_NC_HD constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return ((v + a - 1ull) / a) * a;
}

// -----------------------------------------------------------------------------
// 2. Codec Wire Identifiers (`CODEC_MXFP4 = 9` + `S2_E8P..S8_K`)
// -----------------------------------------------------------------------------
enum CodecId : uint8_t {
    CODEC_NONE   = 0u,
    CODEC_S1_5   = 1u, // Legacy ternary (58 B / 256w)
    CODEC_S2_K   = 2u, // 70 B / 256w
    CODEC_S3_K   = 3u, // 102 B / 256w (3.1875 bpw, BS == 2 mod 4)
    CODEC_S4_K   = 4u, // 134 B / 256w (4.1875 bpw, BS == 2 mod 4)
    CODEC_S5_K   = 5u, // 166 B / 256w (5.1875 bpw, BS == 2 mod 4)
    CODEC_S6_K   = 6u, // 198 B / 256w (6.1875 bpw, BS == 2 mod 4)
    CODEC_S2_E8P = 7u, //  70 B / 256w (2.1875 bpw, 8D Gosset 2*E8 lattice, BS == 2 mod 4)
    CODEC_S8_K   = 8u, // 262 B / 256w (8.1875 bpw, signed int8, BS == 2 mod 4)
    CODEC_MXFP4  = 9u, // 136 B / 256w (4.2500 bpw, contiguous planar E2M1 + UE8M0, BS == 0 mod 4)
    CODEC_BF16   = 16u,
    CODEC_F32    = 17u,
    CODEC_I32    = 18u,
    CODEC_I16    = 19u,
    CODEC_U16    = 20u,
    CODEC_U8     = 21u,
};

STRATA_NC_HD constexpr uint32_t codec_bytes_per_256(uint8_t code) noexcept {
    switch (code) {
        case CODEC_S1_5:   return 58u;
        case CODEC_S2_K:   return 70u;
        case CODEC_S3_K:   return 102u;
        case CODEC_S4_K:   return 134u;
        case CODEC_S5_K:   return 166u;
        case CODEC_S6_K:   return 198u;
        case CODEC_S2_E8P: return 70u;
        case CODEC_S8_K:   return 262u;
        case CODEC_MXFP4:  return 136u;
        case CODEC_BF16:   return 512u;
        case CODEC_F32:    return 1024u;
        default:           return 0u;
    }
}

STRATA_NC_HD constexpr const char* codec_name(uint8_t code) noexcept {
    switch (code) {
        case CODEC_S2_K:   return "S2_K";
        case CODEC_S3_K:   return "S3_K";
        case CODEC_S4_K:   return "S4_K";
        case CODEC_S5_K:   return "S5_K";
        case CODEC_S6_K:   return "S6_K";
        case CODEC_S2_E8P: return "S2_E8P";
        case CODEC_S8_K:   return "S8_K";
        case CODEC_MXFP4:  return "MXFP4";
        case CODEC_BF16:   return "BF16";
        case CODEC_F32:    return "F32";
        default:           return "UNKNOWN";
    }
}

// Exact tensor byte length for `[rows, cols]` under `code`
STRATA_NC_HD constexpr uint64_t encoded_matrix_bytes(uint64_t rows, uint64_t cols, uint8_t code) noexcept {
    const uint64_t n = rows * cols;
    switch (code) {
        case CODEC_F32:   return n * 4ull;
        case CODEC_BF16:  return n * 2ull;
        case CODEC_I32:   return n * 4ull;
        case CODEC_I16:
        case CODEC_U16:   return n * 2ull;
        case CODEC_U8:    return n;
        case CODEC_MXFP4: return (n / 2ull) + (n / 32ull); // Plane 0 E2M1 + Plane 1 UE8M0
        default:          return (n / kSuperblockWeights) * codec_bytes_per_256(code);
    }
}

// -----------------------------------------------------------------------------
// 3. Packed `.strata v1.2` Binary Container Structures
// -----------------------------------------------------------------------------
#pragma pack(push, 1)
struct StrataSectionEntryV12 {
    uint64_t file_offset; // 16 KiB-aligned offset
    uint64_t byte_length; // 16 KiB-aligned length
    uint8_t  sha256[32];  // SHA-256 digest
    uint32_t section_id;  // 0..5
    uint32_t flags;       // section flags
    uint64_t reserved;    // unpadded payload size or 0
};
static_assert(sizeof(StrataSectionEntryV12) == 64);

struct StrataFileHeaderV12 {
    uint8_t               magic[8];             // +0x0000: "STRATA\0\x01"
    uint32_t              flags;                // +0x0008: 1 = v1.2 16K + mixed codecs (bit 8 = multi-part v1.3)
    uint16_t              profile;              // +0x000C: 0=TieredCore, 1=UnifiedCore, 3=VisionShard, 4=DrafterShard
    uint16_t              num_sections;         // +0x000E: 6
    uint16_t              tile_layout_id;       // +0x0010: 1 (< 4096 selects 0x20 section table)
    uint16_t              part_index;           // +0x0012: 0 for single-file, 1..N for multi-part (-01.strata .. -NN.strata)
    uint16_t              part_count;           // +0x0014: 0 or 1 for single-file, N for multi-part
    uint8_t               header_pad0[10];      // +0x0016..0x001F: zeros
    StrataSectionEntryV12 sections[6];          // +0x0020..0x019F: 384 B
    uint8_t               companion_sha256[32]; // +0x01A0..0x01BF: pack / companion binding digest
    uint8_t               zero_pad[15936];      // +0x01C0..0x3FFF: pad to 16,384 B
};
static_assert(sizeof(StrataFileHeaderV12) == 16384);
static_assert(offsetof(StrataFileHeaderV12, sections) == 0x20);

struct StrataExpertEntryV11 {
    uint16_t expert_id;   // +0x00: 0 .. n_experts-1
    uint8_t  w1_code_id;  // +0x02: w1 [expert_hidden, latent_dim] codec
    uint8_t  w2_code_id;  // +0x03: w2 [latent_dim, expert_hidden] codec
    uint16_t cluster_id;  // +0x04: 16 KiB page count band
    uint16_t flags;       // +0x06: bit 0 = w1_fwht128 (0 in v3.1), bit 1 = w2_fwht128
    uint64_t body_offset; // +0x08: offset relative to Section 4 start (16 KiB aligned)
    uint32_t body_bytes;  // +0x10: total 16 KiB-aligned slab size
    uint32_t w2_offset;   // +0x14: 256 B-aligned byte offset of w2 inside slab
    uint32_t aux0;        // +0x18: Megatron physical layer ID `lid` (or STRP rank)
    uint32_t aux1;        // +0x1C: IEEE-754 float32 empirical `p_hit` bits

    STRATA_NC_HD constexpr bool w1_fwht128() const noexcept { return (flags & 0x1u) != 0u; }
    STRATA_NC_HD constexpr bool w2_fwht128() const noexcept { return (flags & 0x2u) != 0u; }
    STRATA_NC_HD float empirical_p_hit() const noexcept { return std::bit_cast<float>(aux1); }
};
static_assert(sizeof(StrataExpertEntryV11) == 32);

struct StrpProfileRecord {
    uint16_t moe_slot;
    uint16_t expert_id;
    float    p_hit;
    float    gate_mass;
    uint32_t slab_bytes;
};
static_assert(sizeof(StrpProfileRecord) == 16);

struct DMTP5Header {
    uint8_t  magic[8];               // "DMTP5V31"
    uint32_t version;                // 310
    uint32_t num_continuation_slots; // 4 (MTP-2..5 parallel slots after exact Pass-1 MTP-1)
    uint32_t lora_rank;              // 64
    uint32_t pinned_top_experts;     // 64
    uint32_t screen_vocab_size;      // 32768 (production) or scaled in tiny fixture
    uint32_t max_tree_nodes;         // 8
    float    dcut_entropy_thresh;    // 2.4f
    float    dcut_min_cum_conf;      // 0.35f
    uint32_t litetree_proj_dim;      // 64
    uint32_t dynamic_ctx_rows;       // 1024 dynamic prompt/output vocab rows
    uint8_t  reserved[16];
};
static_assert(sizeof(DMTP5Header) == 64);

struct Section5SelfCheckHeader {
    uint8_t  magic[8];    // "STCHK31\0"
    uint32_t num_records; // count of codec golden vectors
    uint32_t flags;
};
static_assert(sizeof(Section5SelfCheckHeader) == 16);
#pragma pack(pop)

// -----------------------------------------------------------------------------
// 4. 3-Stream WideResidual & 44-Block Megatron Topology
// -----------------------------------------------------------------------------
struct WideResidualCoeffs {
    float alpha[3]{1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f}; // sigmoid(read_logit[s])
    float w[3]{1.0f, 1.0f, 1.0f};                           // 2 * sigmoid(write_logit[s])
    float gamma[3]{0.95f, 0.95f, 0.95f};                    // 1 - max_forget * sigmoid(-ret_logit[s])

    STRATA_NC_HD static WideResidualCoeffs from_logits(
        const float r_l[3], const float w_l[3], const float ret_l[3], float max_forget = 0.1f
    ) noexcept {
        WideResidualCoeffs c{};
        for (int s = 0; s < 3; ++s) {
            c.alpha[s] = 1.0f / (1.0f + std::exp(-r_l[s]));
            c.w[s]     = 2.0f / (1.0f + std::exp(-w_l[s]));
            c.gamma[s] = 1.0f - max_forget * (1.0f / (1.0f + std::exp(ret_l[s])));
        }
        return c;
    }
};

enum class MixerKind : uint8_t {
    None        = 0, // '-' DenseFFN-only sublayers (L1, L3, L69, L71)
    GdpP3       = 1, // 'M' / 'ME' Gated DeltaProduct (P=3 Householder)
    NopeDsaMqa  = 2, // '*E' NoPE 16:1 512-Latent Sparse-MQA + Top-2048 DSA Indexer
};

enum class FfnKind : uint8_t {
    None            = 0, // Standalone 'M' mixer blocks
    DenseRelu2      = 1, // '-' Clamped-ReLU^2 DenseFFN
    ShortcutMoE     = 2, // '*E' / 'ME' Latent-768 2-Matrix Clamped-ReLU^2 ShortcutMoE + SharedExpert
};

struct MegatronBlockDesc {
    uint16_t  lid        = 0; // Logical Megatron layer ID (0..71 in production)
    MixerKind mixer      = MixerKind::None;
    FfnKind   ffn        = FfnKind::None;
    int16_t   mixer_slot = -1; // 0..31 for GDP, 0..7 for DSA, -1 if None
    int16_t   ffn_slot   = -1; // 0..3 for Dense, 0..27 for MoE, -1 if None
};

// Canonical 44-block Megatron topology for `NemoChonk-Nano-95B-A7B-Preview`
// covering all 72 logical sublayers (32 GDP + 8 NoPE DSA + 4 DenseFFN + 28 ShortcutMoE):
//   - 4x  '-'  DenseFFN-only: L1, L3, L69, L71
//   - 12x 'M'  Standalone GDP: L0, L2, L4, L11, L20, L29, L38, L47, L56, L63, L68, L70
//   - 8x  '*E' NoPE DSA + ShortcutMoE: L5, L12, L21, L30, L39, L48, L57, L64
//   - 20x 'ME' GDP + ShortcutMoE: L7, L9, L14, L16, L18, L23, L25, L27, L32, L34,
//                                 L36, L41, L43, L45, L50, L52, L54, L59, L61, L66
inline std::vector<MegatronBlockDesc> make_production_44_blocks() {
    constexpr uint16_t kLids[44] = {
        0, 1, 2, 3, 4, 5, 7, 9, 11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
        36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 69, 70, 71
    };
    const auto is_dense = [](uint16_t l) { return l == 1 || l == 3 || l == 69 || l == 71; };
    const auto is_dsa   = [](uint16_t l) {
        return l == 5 || l == 12 || l == 21 || l == 30 || l == 39 || l == 48 || l == 57 || l == 64;
    };
    const auto is_m_only = [](uint16_t l) {
        return l == 0 || l == 2 || l == 4 || l == 11 || l == 20 || l == 29 ||
               l == 38 || l == 47 || l == 56 || l == 63 || l == 68 || l == 70;
    };

    std::vector<MegatronBlockDesc> blocks;
    blocks.reserve(44);
    int16_t gdp_idx = 0, dsa_idx = 0, dense_idx = 0, moe_idx = 0;
    for (uint16_t lid : kLids) {
        MegatronBlockDesc b{};
        b.lid = lid;
        if (is_dense(lid)) {
            b.mixer = MixerKind::None;
            b.ffn = FfnKind::DenseRelu2;
            b.ffn_slot = dense_idx++;
        } else if (is_m_only(lid)) {
            b.mixer = MixerKind::GdpP3;
            b.mixer_slot = gdp_idx++;
            b.ffn = FfnKind::None;
        } else if (is_dsa(lid)) {
            b.mixer = MixerKind::NopeDsaMqa;
            b.mixer_slot = dsa_idx++;
            b.ffn = FfnKind::ShortcutMoE;
            b.ffn_slot = moe_idx++;
        } else {
            b.mixer = MixerKind::GdpP3;
            b.mixer_slot = gdp_idx++;
            b.ffn = FfnKind::ShortcutMoE;
            b.ffn_slot = moe_idx++;
        }
        blocks.push_back(b);
    }
    return blocks;
}

// Parameterized runtime model configuration (defaults to full 95B-A7B production shapes;
// scaled down automatically when opening synthetic tiny CTest `.strata` fixtures).
struct ModelConfig {
    std::string arch                  = "nemochonk_nano_v31";
    uint32_t    dim                   = 3072u;
    uint32_t    vocab_size            = 262144u;
    uint32_t    tekken_special_tokens = 1000u;
    uint32_t    max_context           = 1048576u;
    uint32_t    n_logical_sublayers   = 72u;
    uint32_t    n_megatron_blocks     = 44u;

    // GDP P=3 sublayers (32 in production)
    uint32_t    n_gdp_layers          = 32u;
    uint32_t    gdp_heads             = 24u;
    uint32_t    gdp_dk                = 128u;
    uint32_t    gdp_dv                = 64u;
    uint32_t    gdp_householder_p     = 3u;
    uint32_t    gdp_conv_kernel       = 4u;

    // NoPE 16:1 512-Latent Sparse-MQA + DSA Indexer sublayers (8 in production)
    uint32_t    n_dsa_layers          = 8u;
    uint32_t    dsa_q_heads           = 16u;
    uint32_t    dsa_kv_heads          = 1u;
    uint32_t    dsa_head_dim          = 256u;  // K=256 + V=256 -> shared 512-wide KV latent!
    uint32_t    dsa_kv_latent_dim     = 512u;  // [K_256 | V_256] shared MQA latent
    uint32_t    dsa_idx_heads         = 4u;
    uint32_t    dsa_idx_dim           = 128u;
    uint32_t    dsa_topk              = 2048u;
    bool        nope                  = true;

    // DenseFFN & Latent-768 ShortcutMoE sublayers (4 Dense + 28 MoE in production)
    uint32_t    n_dense_layers        = 4u;
    uint32_t    dense_hidden_dim      = 12288u;
    uint32_t    n_moe_layers          = 28u;
    uint32_t    n_experts             = 512u;
    uint32_t    experts_top_k         = 10u;
    uint32_t    latent_dim            = 768u;
    uint32_t    expert_hidden_dim     = 4096u;
    uint32_t    shared_hidden_dim     = 4096u;

    float       routed_scale          = 3.16f;
    float       clamp_scale           = 16.0f;
    uint32_t    wide_streams          = 3u;
    float       wide_max_forget       = 0.1f;
    float       rms_eps               = 1e-5f;
    bool        expert_norm_absorbed  = true;

    // Section-2 Draft Screening Head
    uint32_t    screen_vocab_size     = 32768u;
    uint32_t    draft_ctx_rows        = kDefaultDraftCtxRows;

    std::vector<MegatronBlockDesc> blocks = make_production_44_blocks();

    uint32_t gdp_q_dim() const noexcept { return gdp_heads * gdp_dk; }                   // 3072
    uint32_t gdp_k_dim() const noexcept { return gdp_heads * gdp_householder_p * gdp_dk; } // 9216
    uint32_t gdp_v_dim() const noexcept { return gdp_heads * gdp_householder_p * gdp_dv; } // 4608
    uint32_t gdp_conv_channels() const noexcept { return gdp_q_dim() + gdp_k_dim() + gdp_v_dim(); } // 16896
    uint32_t gdp_gate_dim() const noexcept { return gdp_heads * gdp_dv; }                // 1536
    uint32_t gdp_fused_in_dim() const noexcept {
        return gdp_conv_channels() + gdp_gate_dim() + gdp_heads + (gdp_heads * gdp_householder_p); // 18528
    }
    uint32_t total_routed_experts() const noexcept { return n_moe_layers * n_experts; }
};

// -----------------------------------------------------------------------------
// 5. Hardware Target Matrix & Memory/KV Enums
// -----------------------------------------------------------------------------
enum class TargetArchFamily : uint8_t {
    // NVIDIA CUDA (Pascal GTX 10-series -> Blackwell / DGX Spark GB10)
    CudaPascalSm60_61      = 0,  // GTX 1080 Ti / P100 / P40 (dp4a / sm60 arithmetic dot)
    CudaVoltaSm70          = 1,  // Tesla V100 / Titan V (FP16 WMMA + Volta latency-pipelined attn)
    CudaTuringSm75         = 2,  // RTX 2080 Ti / T4 (m16n8k8 FP16 + m8n8k16 INT8 + active-block top-k)
    CudaAmpereSm80_86      = 3,  // A100 / RTX 3090 / 3060 / A6000 (FP16 E2M1 unpack + INT8 m16n8k32 + peer-ampere)
    CudaAdaSm89            = 4,  // RTX 4090 / L40S / 6000 Ada (3x prmt E2M1 + UE8M0 FP8/INT8 m16n8k32)
    CudaHopperSm90a        = 5,  // H100 / H200 (FP8 WGMMA + TMA + PDL)
    CudaBlackwellSm100_120 = 6,  // B200 / RTX 5090, 5080, 5070, RTX PRO 6000 (native mxf8f6f4 + PDL + CondGraph)
    CudaDgxSparkSm121      = 7,  // DGX Spark GB10 (sm_121 64-SM compact bulk tile + 128 GB UMA + Arm64 NEON)

    // AMD ROCm / HIP (RDNA2/3/3.5 Strix Halo/4 R9700 + CDNA)
    HipCdnaGfx906          = 10, // MI50 / Radeon VII Wave64 compat
    HipCdnaGfx90a_942      = 11, // MI250X / MI300X Wave64 MFMA
    HipCdna4Gfx950         = 12, // MI350 native block-scaled FP4 MFMA
    HipRdna2Gfx1030        = 13, // RX 6800/6900 XT Wave32 v_dot4_i32_iu8
    HipRdna3Gfx1100        = 14, // RX 7900 XTX / W7900 Wave32 IU8/F16 WMMA
    HipStrixHaloGfx1151    = 15, // Ryzen AI Max+ 395 (40 CU RDNA3.5 + 128 GB UMA zero-copy + Zen 5 AVX-512)
    HipRdna4Gfx1201        = 16, // RX 9070 XT / Radeon AI PRO R9700 (GPU_MAX_HW_QUEUES=1 + sysfs cap + FP8/IU8 WMMA)

    // Apple Silicon Metal (macOS UMA)
    MetalAppleSiliconUma   = 20, // M1/M2/M3/M4/M5 Max/Ultra (16 KiB zero-copy MTLStorageModeShared + simdgroup_matrix)

    // Intel SYCL / Level Zero (XMX)
    SyclXeHpg              = 30, // Arc A770 / A750 (SG16 XMX)
    SyclXe2Battlemage      = 31, // Arc B580 / Pro B70 (SG16 select_from_group + 8x16x32 INT8 XMX)
    SyclXe3Uma             = 32, // Panther Lake UMA

    // Host Deterministic Graph-Capture & Warp Simulator
    HostSimGpu             = 40,
};

STRATA_NC_HD constexpr const char* target_arch_name(TargetArchFamily f) noexcept {
    switch (f) {
        case TargetArchFamily::CudaPascalSm60_61:      return "cuda-pascal-sm60_61";
        case TargetArchFamily::CudaVoltaSm70:          return "cuda-volta-sm70";
        case TargetArchFamily::CudaTuringSm75:         return "cuda-turing-sm75";
        case TargetArchFamily::CudaAmpereSm80_86:      return "cuda-ampere-sm80_86";
        case TargetArchFamily::CudaAdaSm89:            return "cuda-ada-sm89";
        case TargetArchFamily::CudaHopperSm90a:        return "cuda-hopper-sm90a";
        case TargetArchFamily::CudaBlackwellSm100_120: return "cuda-blackwell-sm100_120";
        case TargetArchFamily::CudaDgxSparkSm121:      return "cuda-dgx-spark-sm121-uma";
        case TargetArchFamily::HipCdnaGfx906:          return "hip-cdna-gfx906";
        case TargetArchFamily::HipCdnaGfx90a_942:      return "hip-cdna-gfx90a_942";
        case TargetArchFamily::HipCdna4Gfx950:         return "hip-cdna4-gfx950";
        case TargetArchFamily::HipRdna2Gfx1030:        return "hip-rdna2-gfx1030";
        case TargetArchFamily::HipRdna3Gfx1100:        return "hip-rdna3-gfx1100";
        case TargetArchFamily::HipStrixHaloGfx1151:    return "hip-strix-halo-gfx1151-uma";
        case TargetArchFamily::HipRdna4Gfx1201:        return "hip-rdna4-gfx1201";
        case TargetArchFamily::MetalAppleSiliconUma:   return "metal-apple-silicon-uma";
        case TargetArchFamily::SyclXeHpg:              return "sycl-xe-hpg";
        case TargetArchFamily::SyclXe2Battlemage:      return "sycl-xe2-battlemage";
        case TargetArchFamily::SyclXe3Uma:             return "sycl-xe3-uma";
        case TargetArchFamily::HostSimGpu:             return "host-sim-gpu";
    }
    return "unknown";
}

STRATA_NC_HD constexpr bool is_uma_target(TargetArchFamily f) noexcept {
    return f == TargetArchFamily::CudaDgxSparkSm121 ||
           f == TargetArchFamily::HipStrixHaloGfx1151 ||
           f == TargetArchFamily::MetalAppleSiliconUma ||
           f == TargetArchFamily::SyclXe3Uma;
}

enum class KvCacheFormat : uint8_t {
    FP8_E4M3   = 0, // 640 B/tok/DSA-layer -> 5,120 B/tok (5.0 KiB/tok) across 8 DSA layers
    K8V4_Paged = 1, // INT8 K + 4-bit V + FP8 IK -> 448 B/tok/DSA-layer -> 3,584 B/tok (3.5 KiB/tok)
    BF16_Exact = 2, // BF16 K/V + FP8 IK -> 1,152 B/tok/DSA-layer
};

STRATA_NC_HD constexpr uint32_t dsa_layer_bytes_per_token(
    KvCacheFormat fmt, uint32_t head_dim = 256u, uint32_t idx_dim = 128u
) noexcept {
    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:   return head_dim + head_dim + idx_dim;               // 640 B
        case KvCacheFormat::K8V4_Paged: return head_dim + (head_dim / 2u) + 32u + idx_dim;  // 544 B or 448 B compact
        case KvCacheFormat::BF16_Exact: return 2u * head_dim + 2u * head_dim + idx_dim;     // 1152 B
    }
    return head_dim * 2u + idx_dim;
}

// -----------------------------------------------------------------------------
// 6. Zero-Lock Page-Locked `JoinWord` for Parallel CPU + GPU MoE Co-Execution
// -----------------------------------------------------------------------------
struct alignas(64) JoinWord {
    std::atomic<uint64_t> completed_epoch{0};
    std::atomic<uint32_t> pending_tasks{0};
    std::atomic<uint32_t> status_flags{0};

    void arm(uint32_t num_tasks) noexcept {
        pending_tasks.store(num_tasks, std::memory_order_relaxed);
    }

    // Called by the last finishing CPU worker thread after flushing `host_partial` outputs:
    void complete_one(uint64_t target_epoch) noexcept {
        if (pending_tasks.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
            completed_epoch.store(target_epoch, std::memory_order_release);
        }
    }

    // Spun on by GPU combine kernel / simulator stream without `cudaStreamSynchronize`:
    void wait_epoch(uint64_t target_epoch) const noexcept {
        while (completed_epoch.load(std::memory_order_acquire) < target_epoch) {
            // spin-yield
        }
    }
};

} // namespace strata::nemochonk
