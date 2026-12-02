// The Intel build of the GLM engine has no EXL3 kernels yet: the entry points of include/maya/kernels/exl3.hpp, each
// saying "not here".  A GGUF model never reaches them (supported() and its relatives answer no, so a pack of EXL3
// matrices is refused when it is opened).  Compiled only by the Intel targets (CMakeLists.txt, MAYA_ENABLE_SYCL).
#include "maya/kernels/exl3.hpp"

#include <atomic>
#include <cstdio>

namespace maya::kernels::exl3 {

namespace {
std::atomic<int> g_refused{0};
void refused(const char* what) {
    if (g_refused.fetch_add(1, std::memory_order_relaxed) == 0)
        std::fprintf(stderr, "exl3: %s - this build (Intel GPUs) has no EXL3 kernels\n", what);
}
}  // namespace

Mat view(const Mat& m, int, int) { return m; }
bool k2_supported(int, int) { return false; }
bool supported(const Mat&) { return false; }
bool mv(const MvJob*, int, cudaStream_t) {
    refused("mv");
    return false;
}
void set_skip(const int*) {}
int mv_splits(const Mat&) { return 1; }
int mv_cols(const Mat&) { return 1; }
bool prepare(cudaStream_t) { return true; }
bool mixed_supported(const ExpertLayout&) { return false; }
void moe_gate_up(const MoeArgs&, const float*, float*, cudaStream_t) { refused("moe_gate_up"); }
void moe_down(const MoeArgs&, const float*, const float*, float*, cudaStream_t) { refused("moe_down"); }
bool win_experts(const WinArgs&, cudaStream_t) {
    refused("win_experts");
    return false;
}
bool several_ok() { return false; }
bool mma_supported() { return false; }
bool prompt_tc() { return false; }
bool prompt_wmma() { return false; }
void set_gate_up(const SetArgs&, const float*, int, const int*, uint16_t*, int, cudaStream_t) { refused("set_gate_up"); }
void set_down(const SetArgs&, const uint16_t*, int, float*, int, cudaStream_t) { refused("set_down"); }
void gemm_rows(const Mat&, const uint16_t*, int, int, float*, int, float, cudaStream_t) { refused("gemm_rows"); }
void reconstruct_rows(const Mat&, uint16_t*, bool, cudaStream_t) { refused("reconstruct_rows"); }
void reconstruct_inner_rows(const Mat&, uint16_t*, cudaStream_t) { refused("reconstruct_inner_rows"); }
void rows_rot_f16(const float*, int, const int*, int, int, const uint16_t*, uint16_t*, cudaStream_t) {
    refused("rows_rot_f16");
}
void rows_rot_out(float*, int, int, int, const uint16_t*, cudaStream_t) { refused("rows_rot_out"); }
void reconstruct_inner(const Mat&, uint16_t*, cudaStream_t) { refused("reconstruct_inner"); }
// Not an EXL3 kernel, though exl3.hpp declares it: the prompt path's gather of one expert's rows for its FP16
// products (out[r][c] = FP16(x[idx ? idx[r] : r][c]), rounded to nearest) - every expert takes it on Intel.
void rows_f16(const float* x, int ldx, const int* idx, int nrows, int ncols, uint16_t* out, cudaStream_t s) {
    if (nrows <= 0 || ncols <= 0) return;
    namespace sc = maya::sycl_compat;
    const size_t cols = (size_t) ncols, ld = (size_t) ldx;
    sc::Prof& P = sc::prof();
    const double t0 = P.mode ? sc::Prof::now() : 0.0;
    sycl::event e = sc::queue_of(s).parallel_for(sycl::range<2>((size_t) nrows, cols), [=](sycl::id<2> i) {
        const size_t r = i[0], c = i[1];
        const size_t src = idx != nullptr ? (size_t) idx[r] : r;
        out[r * cols + c] = sycl::bit_cast<uint16_t>((sycl::half) x[src * ld + c]);
    });
    if (P.mode) {
        const double t1 = sc::Prof::now();
        if (P.mode >= 2) e.wait();
        P.add("rows_f16 (Intel)", t1 - t0, sc::Prof::now() - t1);
    }
}
bool legacy_f32() { return false; }
bool prefer_legacy_f32(int) { return false; }
void legacy_decode_table(int, bool, float*, cudaStream_t) { refused("legacy_decode_table"); }
// (a refused call is counted: the engine's own check after a step reports it as a failed launch, never a wrong answer)
int launch_errors() { return g_refused.load(std::memory_order_relaxed); }

}  // namespace maya::kernels::exl3
