// src/ds4/ds4_iq.cuh - a GGUF's routed experts in ggml's low-bit block types on the device for maya-ds4: the i-quants
// IQ1_S, IQ1_M, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS and the K-quants Q2_K, Q3_K, Q4_K (256 values a block, ggml's
// layouts: ggml-common.h, llama.cpp MIT), IQ4_NL (32 values a block); Q5_K and Q6_K for a GGUF's dense matrices.  ds4_gguf.cu sends an expert
// layer's gate / up, or its down, here when that role is not MXFP4 (x3::ExpertLayout::fmt kFmtMXFP4 with K[r] = role
// r's ggml type; K[r] == kTypeMXFP4: ds4_gguf.cu's own kernels).
//
// Every weight is decoded exactly (ggml's dequantize_row_*: a block scale times an integer scale times a grid or code
// value) and every product takes the activations rounded to int8 per 32 values with an F32 scale (ds4_gguf.cu's
// q8_quant): a 32-value sub-block's sum is an exact integer dot (dp4a) times its scales in F32 - no integer division as
// llama.cpp's vecdotq takes (its sums truncate), so these are the double reference's sums to F32 rounding.  A window's
// entry gets the token path's bits (the same kernel, the same order).  IQ1_S / IQ1_M's +-1/8 shift of each grid value
// (IQ1S_DELTA, a sign a sub-block or a group of 8) rides in the integer dot: the codes are 8 g +- 1 (g in {-1, 0, 1}),
// the scale d / 8 - so the dot carries the int8 activations' group sums exactly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::gguf::iq {

// ggml type ids
constexpr int kQ2_K = 10, kQ3_K = 11, kQ4_K = 12, kQ5_K = 13, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ3_XXS = 18, kIQ1_S = 19,
              kIQ4_NL = 20, kIQ3_S = 21, kIQ2_S = 22, kIQ4_XS = 23, kIQ1_M = 29;
// the dense matrices' types (a GGUF's attention, shared experts, output head - maya-mm3's MiniMax quants): the GEMVs
// (mv), the FP16 rows (f16_rows) and decode_values only - not the routed experts' kernels
constexpr int kQ8_0 = 8, kQ6_K = 14;

/// The routed experts' activation between gate / up and down (Args::act, SetArgs::act):
///   kActSwiglu  DeepSeek's clamped SwiGLU: g = min(g, limit), u = clamp(u, -limit, limit), silu(g) u (limit 0: none)
///   kActOai     MiniMax's swigluoai (gpt-oss's, llama.cpp's LLM_FFN_SWIGLU_OAI_MOE): the same clamps, then
///               g sigmoid(kOaiAlpha g) (u + 1)
constexpr int kActSwiglu = 0, kActOai = 1;
constexpr float kOaiAlpha = 1.702f;

/// Whether the routed experts' kernels take this ggml type.
bool supported(int type);
/// Whether the experts' kernels take it with the clamped SwiGLU (kActSwiglu: gate_up, down, the light and the set
/// forms): the experts' types, Q6_K and Q8_0 (maya-hy4's); down_supported: the same
bool expert_supported(int type);
bool down_supported(int type);
/// Whether the GEMVs and FP16 rows take it (the experts' types and the dense ones: Q8_0, Q6_K).
bool mv_supported(int type);
/// Values a block of the type (32: Q8_0, IQ4_NL; 256: the others).
inline int block_values(int type) { return type == kQ8_0 || type == kIQ4_NL ? 32 : 256; }
/// Bytes of a block of the type (0: not one of these).
int block_bytes(int type);
/// Bytes of a row of k values (k a multiple of the type's block).
inline size_t row_bytes(int type, int64_t k) { return (size_t) (k / block_values(type)) * (size_t) block_bytes(type); }
/// The type's name ("?" when unknown).
const char* name(int type);

/// The token / window experts (ds4_gguf.cu's MxArgs, with the roles' types): group g = an expert (grp_ptr null: expert g
/// of the plan, plan_ptr[g] its blob or 0, its entry g, input row 0; else blob grp_ptr[g], entries grp_ent[grp_start[g]
/// ..], entry e's input row e >> 3).  x / h as int8 rows with an F32 scale per 32 (xq, xd: rows of n_embd; hq, hd: row e
/// = entry e, rows of n_ff).
struct Args {
    const unsigned long long* plan_ptr = nullptr;
    const unsigned long long* grp_ptr = nullptr;
    const int *grp_start = nullptr, *grp_ent = nullptr, *n_groups = nullptr;
    size_t tr[3] = {0, 0, 0};   // the roles' offsets in a blob
    int n_embd = 0, n_ff = 0;
    float limit = 0.0f;
    const int8_t* xq = nullptr;
    const float* xd = nullptr;
    const int8_t* hq = nullptr;
    const float* hd = nullptr;
    float* h = nullptr;      // [entries][n_ff]: the activation (act's)
    float* part = nullptr;   // [entries][n_embd]: each entry's down output
    int tg = 0, td = 0;      // gate / up's type, down's
    int act = kActSwiglu;    // the activation (kActOai: MiniMax's)
    int tu = 0;              // the up's type when it is not the gate's (0: tg; any act): gate and up then in two passes,
                             // the gate's sums in h first - each value the same as one pass gives
    int pexp = 0;            // 1: the token kernels' SwiGLU takes exp_portable (ds4_par_exp.h, DS4_LANE_PARITY), the
                             // CPU lane's exp bit for bit, in place of CUDA's expf (its ex2.approx)
};
/// grid (n_ff / 8, groups): h of every entry (ne_max: a group's most entries).  false: a type not covered.
bool gate_up(const Args& a, int groups, int ne_max, cudaStream_t s);
/// grid (n_embd / 8, groups): part of every entry.
bool down(const Args& a, int groups, int ne_max, cudaStream_t s);

/// The prompt path's expert sets (ds4_gguf.cu's SetK): expert i's blob at wbase + i stride owns the sorted rows
/// [bounds[i], bounds[i + 1]) (local row = sorted row - row0); gate / up: h16[local] = F16 swiglu over x[idx[local]]
/// (F32 rows, ldx); down: y[local] = down(h16[local]) (F16 rows in, ldx; F32 out, ldo).  A set's experts of at most 16
/// rows take the token kernels' form (each weight read once, the rows' inputs rounded to int8 per 32 as the token path
/// rounds them; MAYA_DS4_NO_LIGHT=1: never), the others GEMM tiles (tensor cores on CUDA, F16 operands).
struct SetArgs {
    const uint8_t* wbase = nullptr;
    size_t stride = 0;
    size_t tr[3] = {0, 0, 0};
    const int* bounds = nullptr;
    int row0 = 0, max_rows = 0, n_exp = 0;
    int n_embd = 0, n_ff = 0;
    float limit = 0.0f;
    const float* xf = nullptr;
    const int* idx = nullptr;
    const uint16_t* xh = nullptr;
    int ldx = 0;
    uint16_t* h = nullptr;
    float* y = nullptr;
    int ldo = 0;
    int tg = 0, td = 0;
    int skip_le = 0;   // (the tiles) the experts of at most this many rows are left out: the light kernels took them
    int xh_vec = 0;    // (launch_set's: xh 16-byte aligned rows - the tensor-core tiles load 8 values at once)
    int skip_ge = 0;   // (the tiles) > 0: the experts of at least this many rows are left out - the caller's GEMMs
    int act = kActSwiglu;      // the activation (Args::act)
    int tu = 0;                // the up's type when it is not the gate's (0: tg; any act) - two passes, as Args::tu
    float* graw = nullptr;     // ... the gate's F32 sums between them: [local rows][n_ff] (the caller's scratch)
    const uint32_t* tiles = nullptr;   // optional compact (expert<<16 | row_tile) list to skip empty blocks
    int n_tiles = 0;
};
#if defined(MAYA_USE_HIP)
// Host metadata for a prompt set, valid only within this scope; nested calls restore their caller's metadata.
// Keeping it here leaves the shared EXL3/GGUF SetArgs ABI unchanged.
class MmqRowsScope {
public:
    MmqRowsScope(int total_rows, const int* host_bounds);
    ~MmqRowsScope();
    MmqRowsScope(const MmqRowsScope&) = delete;
    MmqRowsScope& operator=(const MmqRowsScope&) = delete;
private:
    int previous_rows_;
    const int* previous_bounds_;
};
// The prompt set's scratch for its int8 activations (the fused experts, MAYA_DS4_PREFILL_FUSED): the caller's down
// output rows, which the set's gate / up leaves unused until its down writes them; nested scopes restore their caller's.
class FusedScratchScope {
public:
    FusedScratchScope(void* scratch, size_t bytes);
    ~FusedScratchScope();
    FusedScratchScope(const FusedScratchScope&) = delete;
    FusedScratchScope& operator=(const FusedScratchScope&) = delete;
private:
    void* previous_;
    size_t previous_bytes_;
};
#endif
bool set_gate_up(const SetArgs& a, cudaStream_t s);
bool set_down(const SetArgs& a, cudaStream_t s);
/// The busy experts' path (a prompt's experts of many rows): one expert's matrix - n rows of k values, row_bytes(k)
/// apart - as FP16 rows (ldd apart), the values the tensor-core tiles multiply (their loader's, rounded to FP16 the same
/// way), for the caller's GEMM: the tiles decode an expert's weights again for every 64 of its rows.
bool f16_rows(int type, const uint8_t* w, int k, int n, uint16_t* dst, int ldd, cudaStream_t s);
/// dst[r] = x[idx[r]] for r < n (FP16 rows of k values; x ldx apart, dst k apart)
void gather_f16(const uint16_t* x, int ldx, const int* idx, int n, int k, uint16_t* dst, cudaStream_t s);
/// h[r][c] = FP16 of the tiles' clamped SwiGLU of gu[r][c] (gate) and gu[r][ff + c] (up), F32 rows ld apart
void swiglu_f16(const float* gu, int ld, int n, int ff, float limit, uint16_t* h, int ldh, cudaStream_t s);
/// The light form alone (the set's experts of at most 16 rows; the others untouched), for any of these types and MXFP4
/// (tg / td 39: ds4_gguf.cu's experts): false (nothing launched) when it is switched off - the caller's tiles take every
/// expert then; true: they take those of more rows (skip_le 16).
bool light_gate_up(const SetArgs& a, cudaStream_t s);
bool light_down(const SetArgs& a, cudaStream_t s);

/// GEMV jobs on such matrices (an expert's views on the host-routed path): y[c][r] = alpha (row r . x_c) + bias[r] for
/// ncol activations, x as int8 rows (xq + c k, scales xd + c k / 32).
struct MvJob {
    const uint8_t* w = nullptr;
    size_t ld = 0;   // bytes a row
    int type = 0, k = 0, n = 0, ncol = 1;
    const int8_t* xq = nullptr;
    const float* xd = nullptr;
    float* y = nullptr;
    size_t ycs = 0;
    const float* bias = nullptr;
    float alpha = 1.0f;
};
bool mv(const MvJob* jobs, int n, cudaStream_t s);
/// H jobs alike but for their offsets, in one launch (a 3D matrix's heads): job h = b with w + h w_stride (bytes),
/// xq + h xq_stride, xd + h xd_stride, y + h y_stride; each row's sums as mv's.  false: a type or size mv refuses.
bool mv_heads(const MvJob& b, int H, size_t w_stride, size_t xq_stride, size_t xd_stride, size_t y_stride,
              cudaStream_t s);
/// (tests) mv_heads's short-row form (MAYA_IQ_MV_RW: rows of at most 16 sub-blocks packed 2 or 4 a warp, the same
/// bits): 1 / 0 on / off whatever the environment, -1 back to MAYA_IQ_MV_RW (default: on with gfx1100)
void set_mv_rows(int on);
/// (tests) whether mv_heads packs short rows on the current GPU now (set_mv_rows, else MAYA_IQ_MV_RW, else gfx1100)
bool mv_rows_on();

/// (tests) every value of n rows of k (rows row_bytes(type, k) apart, on the device) as the kernels decode them: sub =
/// the token / window / light kernels' codes times their scales (d s q - m; IQ1_M through the persistent kernels'
/// code table while those are on), tile = the prompt tiles' loader (F32, before their F16) - both ggml's
/// dequantize_row_* values to the bit.  false: a type not covered.
bool decode_values(int type, const uint8_t* w, int k, int n, float* sub, float* tile, cudaStream_t s);

/// The token / window kernels and the light sets of experts of <= 4 rows for the types of a large codebook (IQ1_S,
/// IQ1_M, IQ2_S: 8 KiB and more), maya-ds4's on CUDA: a grid of the blocks the device holds at once, each block loading
/// its codebook once and taking work items (a group, a tile of rows) round it - IQ1_M's codes then from a table of 4096
/// entries (ds4_iq1_codes.hpp).  Each output the same lanes' sums in the same order as the full grid's: the same bits.
/// DS4_IQ_PERSIST=0 (MAYA_DS4_IQ_PERSIST): the full grids, as before (HIP and maya-mm3: always); unset: on for a device of
/// compute capability 8.0 and up, off below (a V100 is about 2% slower with them); 1: on everywhere.  (tests)
/// set_persist(1 / 0): on / off for the calls after it, -1: the environment's again.
bool persist_on();
void set_persist(int on);

}  // namespace maya::ds4::gguf::iq

// (Intel: include/maya/sycl_compat/ds4/ds4_verify.h - a window's dense GEMVs on mv_kernel; every other build, CUDA's
//  choice of rows a warp)
#if !defined(DS4_XE_MV_ONE)
#define DS4_XE_MV_ONE(max_c) false
#endif
// (Intel: include/maya/sycl_compat/ds4/ds4_xmx_light.h - the token and window kernels' int8 dots on the hardware's dp4a,
//  DS4_XE_DP4A; every other build, the one instance of each kernel as before)
#if !defined(DS4_XE_HW)
#define DS4_XE_HW false
#define DS4_XE_DP4A() false
#endif

// (Intel: DS4_XE_REPACK, include/maya/sycl_compat/ds4/ds4_xe_mv.h - here, below the lines tools/intel_src_pass.py
//  names in this file)
#include <chrono>
#include <cstdio>
#include <vector>
namespace maya::ds4::gguf::iq {
// a dense Q6_K matrix re-packed at load for Intel Xe: not a ggml id.  The same bytes, the matrix's (not a row's)
// n * k / 32 sub-blocks in four regions - LO 16 bytes a sub-block (its 32 low nibbles: word i byte b, value 4i+b's low
// nibble and value 4(i+4)+b's above it), HI 8 (the 32 two-bit highs: word j byte b bits 2u, value 4(4j+u)+b's), SC 2
// (its two int8 scales), then D 2 a block (d) - row r's sub-block sb at r * k / 32 + sb.  So a row range of it is not
// a matrix: only mv (any column count) and f16_rows take it, its base 16-byte aligned.
constexpr int kQ6_KX = 114;
/// src (n rows x k of Q6_K blocks, rows contiguous) -> dst in kQ6_KX's form (the same size; host memory)
void repack_q6k(const uint8_t* src, uint8_t* dst, int k, int n);
/// The type a dense matrix of type t runs as, w its host bytes bound for the device at dp: Intel with DS4_XE_REPACK on
/// (default), a Q6_K matrix at a 16-byte aligned dp - w re-packed (repack_q6k), kQ6_KX; else t, w as it was.  The
/// count, bytes and host time are printed at exit ("ds4: DS4_XE_REPACK: ...").
inline int xe_repack(std::vector<uint8_t>& w, int t, const void* dp, int k, int n) {
#if defined(MAYA_DS4_XE_MV)
    if (t != kQ6_K || ((uintptr_t) dp & 15u) != 0 || !::maya::sycl_compat::ds4::xe_repack_on()) return t;
    struct Tally {
        int n = 0;
        double bytes = 0, s = 0;
        ~Tally() {
            if (n > 0) std::fprintf(stderr, "ds4: DS4_XE_REPACK: %d Q6_K matrices re-packed, %.2f GB, %.2f s on the host\n", n, bytes / 1e9, s);
        }
    };
    static Tally tally;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> o(w.size());
    repack_q6k(w.data(), o.data(), k, n);
    w.swap(o);
    ++tally.n;
    tally.bytes += (double) w.size();
    tally.s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return kQ6_KX;
#else
    (void) w, (void) dp, (void) k, (void) n;
    return t;
#endif
}
}  // namespace maya::ds4::gguf::iq

// (Intel: DS4_XE_DRAFT_HEAD, include/maya/sycl_compat/ds4/ds4_xe_win.h - the lazy drafter's head rows up to b, its stage's
//  end, made in one pass up to lim instead; every other build b)
namespace maya::ds4::gguf::iq {
inline int xe_draft_head(int b, int lim) {
#if defined(MAYA_DS4_XE_WIN)
    return ::maya::sycl_compat::ds4::xe_draft_head_on() ? lim : b;
#else
    (void) lim;
    return b;
#endif
}
}  // namespace maya::ds4::gguf::iq
