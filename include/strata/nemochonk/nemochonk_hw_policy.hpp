#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_hw_policy.hpp
//
// Strata NemoChonk hardware capability matrix, platform quirk guards,
// Windows WDDM / UMA VRAM reservation rules, Linux amdgpu sysfs telemetry,
// and process working-set trimming helpers across all 20 TargetArchFamily
// targets.
//
// 100% first-party Strata C++20; zero external runtime dependencies.
// =============================================================================

#include "strata/nemochonk/nemochonk_abi.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Architecture Policy Constants
// -----------------------------------------------------------------------------
inline constexpr uint32_t kBlackwellS32ToF32BiasBits     = 0x4B400000u; // 12582912.0f (S32->F32 bias trick)
inline constexpr uint32_t kPascalVramReserveMib          = 384u;
inline constexpr uint32_t kDiscreteBaseVramReserveMib    = 544u;
inline constexpr uint32_t kWddmRuntimeReserveOverheadMib = 256u;
inline constexpr uint32_t kAdaL2CachePinMib              = 72u;
inline constexpr uint32_t kBlackwellL2CachePinMib        = 96u;
inline constexpr uint32_t kStrixHaloMallBypassMib        = 32u;
inline constexpr uint32_t kRdna4MallBypassMib            = 64u;
inline constexpr uint32_t kSyclMandatorySubGroupSize     = 16u;
inline constexpr uint32_t kRdnaWaveSize                  = 32u;
inline constexpr uint32_t kCdnaWaveSize                  = 64u;
inline constexpr uint32_t kNvidiaWarpSize                = 32u;

enum class BackendVendor : uint8_t {
    Unknown    = 0,
    NvidiaCuda = 1,
    AmdHip     = 2,
    AppleMetal = 3,
    IntelSycl  = 4,
    HostSim    = 5,
};

enum class MatrixIsaKind : uint8_t {
    None                           = 0,
    CudaDp4aOrArith                = 1,
    CudaWmmaFp16                   = 2,
    CudaMmaM16N8K8Fp16_M8N8K16Int8 = 3,
    CudaMmaM16N8K16Fp16_M16N8K32Int8 = 4,
    CudaAdaFp8Int8M16N8K32         = 5,
    CudaHopperFp8Wgmma             = 6,
    CudaBlackwellMxf8f6f4          = 7,
    HipCdnaMfma                    = 8,
    HipCdna4Fp4Mfma                = 9,
    HipRdna2Dot4Dpp                = 10,
    HipRdna3WmmaIu8W32             = 11,
    HipRdna4WmmaFp8Iu8W32          = 12,
    MetalSimdgroup8x8              = 13,
    SyclXeXmx8x16x32               = 14,
    HostSimFallback                = 15,
};

enum class HostCoComputeIsa : uint8_t {
    None           = 0,
    X86Avx2        = 1,
    X86Avx512Zen5  = 2,
    Arm64Neon      = 3,
};

enum class GraphExecutionMode : uint8_t {
    None                   = 0,
    CudaGraphStandard      = 1,
    CudaGraphConditionalIf = 2, // cudaGraphCondTypeIf
    HipGraphWarmupPadZero  = 3,
    MetalCommandBuffer     = 4,
    LevelZeroCommandGraph  = 5,
    HostSimReplay          = 6,
};

struct HardwareCapabilityProfile {
    TargetArchFamily   arch                         = TargetArchFamily::HostSimGpu;
    BackendVendor      vendor                       = BackendVendor::HostSim;
    const char*        arch_name                    = "host-sim-gpu";
    const char*        isa_tag                      = "host_sim";
    MatrixIsaKind      matrix_isa                   = MatrixIsaKind::HostSimFallback;
    HostCoComputeIsa   host_co_compute              = HostCoComputeIsa::X86Avx2;
    GraphExecutionMode graph_mode                   = GraphExecutionMode::HostSimReplay;

    // Execution width
    uint32_t           warp_size                    = 32u;
    uint32_t           sub_group_size               = 32u;

    // NVIDIA CUDA family traits
    bool               has_dp4a                     = false;
    bool               sm60_arith_dp4a_fallback     = false;
    bool               fp16_wmma                    = false;
    bool               volta_latency_pipelined_attn = false;
    bool               non_cluster_gdp              = false;
    bool               m16n8k8_fp16                 = false;
    bool               m8n8k16_int8                 = false;
    bool               turing_active_block_topk     = false;
    bool               m16n8k16_fp16                = false;
    bool               m16n8k32_int8                = false;
    bool               e2m1_sw_unpack_fp16_clamp    = false;
    bool               cp_async                     = false;
    bool               peer_ampere_eligible         = false;
    bool               ada_3x_prmt_e2m1_unpack      = false;
    bool               ue8m0_fp8_int8_m16n8k32      = false;
    bool               hopper_fp8_wgmma             = false;
    bool               tma                          = false;
    bool               pdl                          = false;
    bool               pdl_prewait_loads            = false;
    bool               native_mxf8f6f4_m16n8k64_w4a8 = false;
    bool               hardware_ue8m0               = false;
    bool               s32_to_f32_bias_trick        = false;
    bool               cuda_graph_cond_if           = false;
    uint32_t           l2_cache_pin_mib             = 0u;
    bool               compact_64sm_bulk_copy_tiles = false;
    bool               requires_sm120_vs_sm121_guard = false;

    // AMD ROCm / HIP family traits
    bool               hip_wave32                   = false;
    bool               hip_wave64                   = false;
    bool               cdna_wave64_mfma             = false;
    bool               cdna4_f8f6f4_mfma            = false;
    bool               rdna2_v_dot4_dpp             = false;
    bool               rdna3_wmma_iu8_w32           = false;
    bool               rdna3_v_perm_e2m1_2cycle     = false;
    bool               rdna4_wmma_fp8_iu8_w32       = false;
    bool               hip_single_hw_queue_required = false;
    bool               amdgpu_sysfs_vram_required   = false;
    bool               hip_graph_warmup_pad_zero    = false;
    uint32_t           mall_bypass_mib              = 0u;

    // Apple Silicon Metal traits
    bool               metal_shared_zero_copy_16k   = false;
    bool               metal_simdgroup_8x8          = false;

    // Intel SYCL / Level Zero traits
    bool               sycl_sg16_mandatory          = false;
    bool               sycl_select_from_group_e2m1_lut = false;
    bool               sycl_xmx_8x16x32_int8_joint_matrix = false;
    bool               level_zero_command_graph     = false;

    // Unified Memory & Reservation traits
    bool               uma_zero_copy                = false;
    bool               zero_pcie_staging            = false;
    bool               stack_vram_and_ram_floors    = true;
    uint32_t           vram_reserve_mib             = 0u;
};

struct SmBinaryCompatResult {
    bool        compatible = true;
    std::string reason;
};

struct AmdgpuSysfsVramInfo {
    bool        valid            = false;
    uint64_t    vram_total_bytes = 0u;
    uint64_t    vram_used_bytes  = 0u;
    uint64_t    vram_free_bytes  = 0u;
    uint64_t    gtt_total_bytes  = 0u;
    uint64_t    gtt_used_bytes   = 0u;
    std::string pci_bdf;
    std::string error;
};

struct TrimWorkingSetResult {
    bool        ok               = false;
    bool        supported        = false;
    uint64_t    rss_before_bytes = 0u;
    uint64_t    rss_after_bytes  = 0u;
    uint64_t    trimmed_bytes    = 0u;
    std::string platform_note;
};

// -----------------------------------------------------------------------------
// 2. Policy Queries & Classification Helpers
// -----------------------------------------------------------------------------

/// Returns canonical capability and quirk profile for any TargetArchFamily.
HardwareCapabilityProfile get_hw_policy(TargetArchFamily arch) noexcept;

/// Variant aware of sub-architecture compute capability (e.g. Pascal sm_60 vs sm_61).
HardwareCapabilityProfile query_hw_policy(TargetArchFamily arch, int cc_major = -1, int cc_minor = -1) noexcept;

/// Returns all 20 supported TargetArchFamily enum values in canonical order.
const std::vector<TargetArchFamily>& all_target_arch_families() noexcept;

/// Classify NVIDIA compute capability (major, minor) into TargetArchFamily.
TargetArchFamily classify_cuda_arch(int cc_major, int cc_minor) noexcept;

/// Classify AMD gcnArchName (e.g. "gfx1151", "gfx1201:xnack-") into TargetArchFamily.
TargetArchFamily classify_hip_arch(std::string_view gcn_arch) noexcept;

/// Classify Intel SYCL device string & UMA status into TargetArchFamily.
TargetArchFamily classify_sycl_arch(std::string_view device_name, bool is_uma) noexcept;

/// Explicit sm_120 != sm_121 binary mismatch guard and CUDA SM compatibility check.
SmBinaryCompatResult check_sm_binary_compatibility(
    int compiled_sm, int runtime_cc_major, int runtime_cc_minor) noexcept;

/// Checks whether a secondary GPU target can act as a peer expert accelerator
/// alongside a primary GPU target (e.g., --peer-ampere sm_80/86 alongside sm_89/120).
bool is_peer_pair_compatible(TargetArchFamily primary, TargetArchFamily peer) noexcept;

// -----------------------------------------------------------------------------
// 3. AMD RDNA4 & Linux Sysfs VRAM Guards
// -----------------------------------------------------------------------------

/// Sets `GPU_MAX_HW_QUEUES=1` pre-init for RDNA4 (gfx1201) command queue stability.
bool enforce_rdna4_single_hw_queue(bool overwrite = true) noexcept;

/// Applies architecture-mandatory pre-initialization environment variables (e.g. RDNA4).
bool apply_pre_init_platform_quirks(TargetArchFamily arch) noexcept;

/// Reads `/sys/bus/pci/devices/<bdf>/mem_info_vram_{total,used}` on Linux to bypass
/// `hipMemGetInfo` under-reporting and prevent silent amdgpu KFD PCIe eviction.
AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram(const std::string& pci_bdf);

/// Testable variant reading from a caller-provided sysfs PCI root directory.
AmdgpuSysfsVramInfo read_linux_amdgpu_sysfs_vram_at(
    const std::string& sysfs_pci_root, const std::string& pci_bdf);

// -----------------------------------------------------------------------------
// 4. VRAM Reserve, Unified Memory Budget & Working-Set Trim
// -----------------------------------------------------------------------------

/// Computes VRAM reservation floor in bytes:
///   - 0 on UMA targets (no stacked VRAM floor + RAM reserve) and HostSimGpu
///   - 384 MiB base on Pascal (plus WDDM runtime overhead on Windows)
///   - 544 MiB base on modern discrete GPUs (plus WDDM runtime overhead on Windows)
uint64_t compute_vram_reserve_bytes(TargetArchFamily arch, bool is_windows_wddm) noexcept;

/// Computes usable memory budget for tiering without double-stacking VRAM floor + RAM reserve on UMA.
uint64_t compute_unified_memory_budget_bytes(
    TargetArchFamily arch,
    uint64_t         total_physical_bytes,
    uint64_t         avail_physical_bytes,
    uint64_t         os_ram_reserve_bytes,
    bool             is_windows_wddm) noexcept;

/// Reclaims freed process working set pages (Windows EmptyWorkingSet / SetProcessWorkingSetSizeEx,
/// Linux glibc malloc_trim, macOS malloc_zone_pressure_relief), powering `POST /v1/trim`.
TrimWorkingSetResult trim_process_working_set() noexcept;

/// Advises OS to drop clean page-cache pages on a file-backed region (`madvise(MADV_DONTNEED)` on POSIX).
bool release_file_mapped_working_set(const void* addr, size_t bytes) noexcept;

} // namespace strata::nemochonk
