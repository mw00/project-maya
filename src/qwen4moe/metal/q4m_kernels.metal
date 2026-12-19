// Project Maya - qwen4moe
//
// q4m_kernels.metal - the whole Metal library of the qwen4moe backend: every q4m_*.metal entry file. The build
// flattens it into one source (tools/qwen4/metal_flatten.py) and embeds it; the backend compiles it once at start
// (MSL 4.1, MTLMathModeSafe, precise math).

#include "q4m_attn.metal"
#include "q4m_ctx.metal"
#include "q4m_fb.metal"
#include "q4m_gdn.metal"
#include "q4m_gemm_fast.metal"
#include "q4m_gemv1.metal"
#include "q4m_gemvmc.metal"
#include "q4m_hc.metal"
#include "q4m_head.metal"
#include "q4m_mm.metal"
#include "q4m_moe.metal"
#include "q4m_norm.metal"
#include "q4m_ple.metal"
#include "q4m_selftest.metal"
#include "q4m_sizes.metal"
