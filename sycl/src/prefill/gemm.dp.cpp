// src/prefill/gemm.cu - see include/maya/prefill/gemm.hpp.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "maya/prefill/gemm.hpp"
#include "maya/kernels/dequant_bf16.hpp"
#include "maya/prefill/failure.hpp"
#include <dpct/blas_utils.hpp>

#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <dpct/lib_common_utils.hpp>

#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <set>
#include <tuple>
#endif

namespace maya::prefill {
namespace {

// A failed cuBLAS call (an allocation, most of the time) ends this request, not the process: the reason is thrown
// and the caller turns it into an error for the request (include/maya/prefill/failure.hpp).
void ck(int s, const char *what) {
    if (s != 0) {
        std::fprintf(stderr, "prefill gemm: %s: cuBLAS status %d\n", what, (int) s);
        maya::prefill::fail(std::string("prefill gemm: ") + what + ": cuBLAS status " + std::to_string((int) s));
    }
}

#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
struct HipLtCallKey {
    maya::prefill::hipblaslt::InputType type;
    int t;
    int n;
    int k;
    int ldy;
    uint32_t beta_bits;

    bool operator<(const HipLtCallKey& other) const {
        return std::tie(type, n, k, ldy, t, beta_bits) <
               std::tie(other.type, other.n, other.k, other.ldy, other.t, other.beta_bits);
    }
};

struct HipLtCachedAlgo {
    bool supported = false;
    hipblasLtMatmulAlgo_t algo{};
    size_t workspace_bytes = 0;
};

struct HipLtState {
    hipblasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    std::map<HipLtCallKey, HipLtCachedAlgo> cache;
    // Every table whose header names this card and hipBLASLt version, in the order given. One hipBLASLt version can
    // number its solutions differently from build to build (AMD's Windows wheels vs a Linux ROCm of the same
    // version), so a shape takes the first table whose solution this build accepts, then plain hipBLAS.
    struct NamedTable {
        std::string path;
        maya::prefill::hipblaslt::TuningTable table;
        bool announced = false;
    };
    std::vector<NamedTable> tables;
    uint64_t lt_launches = 0;
    uint64_t fallbacks = 0;
    std::set<std::tuple<maya::prefill::hipblaslt::InputType, int, int, int, int>> fallback_shapes;

    ~HipLtState() {
        if (std::getenv("MAYA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: hipBLASLt summary launches=%llu fallbacks=%llu unique_fallback_shapes=%zu\n",
                         (unsigned long long) lt_launches, (unsigned long long) fallbacks, fallback_shapes.size());
            for (const auto& shape : fallback_shapes) {
                const auto type = std::get<0>(shape);
                std::fprintf(stderr, "prefill gemm: fallback shape dtype=%s T=%d N=%d K=%d ldy=%d\n",
                             type == maya::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16",
                             std::get<1>(shape), std::get<2>(shape), std::get<3>(shape), std::get<4>(shape));
            }
        }
        if (handle) hipblasLtDestroy(handle);
    }
};

struct HipLtDescriptors {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t a = nullptr;
    hipblasLtMatrixLayout_t b = nullptr;
    hipblasLtMatrixLayout_t c = nullptr;

    ~HipLtDescriptors() {
        if (op) hipblasLtMatmulDescDestroy(op);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (c) hipblasLtMatrixLayoutDestroy(c);
    }

    bool init(hipDataType type, int t, int n, int k, int ldy) {
        const hipblasOperation_t trans_a = HIPBLAS_OP_T;
        const hipblasOperation_t trans_b = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) !=
                HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&a, type, k, n, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&b, type, k, t, k) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, t, ldy) != HIPBLAS_STATUS_SUCCESS) {
            return false;
        }
        return true;
    }
};

std::unique_ptr<HipLtState> create_hipblaslt_state(void* workspace, size_t workspace_bytes) {
    const char* path = std::getenv("MAYA_HIPBLASLT_TUNING");
    if (!path || !*path) return nullptr;

    auto state = std::make_unique<HipLtState>();
    state->workspace = workspace;
    state->workspace_bytes = workspace_bytes;
    if (hipblasLtCreate(&state->handle) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt handle creation failed; using hipBLASEx\n");
        return nullptr;
    }

    int version = 0;
    if (hipblasLtGetVersion(state->handle, &version) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt version query failed; using hipBLASEx\n");
        return nullptr;
    }
    int device = 0;
    hipDeviceProp_t properties{};
    if (hipGetDevice(&device) != hipSuccess || hipGetDeviceProperties(&properties, device) != hipSuccess) {
        std::fprintf(stderr, "prefill gemm: HIP device query failed; using hipBLASEx\n");
        return nullptr;
    }
    std::string arch(properties.gcnArchName);
    const auto suffix = arch.find(':');
    if (suffix != std::string::npos) arch.resize(suffix);

    // A path list (':' on Linux, ';' on Windows; split_table_list) - one table per architecture, for a layer split
    // across different cards: each device keeps every table whose header names its architecture and hipBLASLt
    // version, in this order (resolve_hipblaslt_algo takes, per shape, the first of them whose solution this
    // hipBLASLt build accepts).
    std::string error;
    size_t rows = 0;
    for (const std::string& one : maya::prefill::hipblaslt::split_table_list(path)) {
        maya::prefill::hipblaslt::TuningTable table;
        std::string e;
        if (table.load(one, arch, version, e)) {
            rows += table.rows().size();
            state->tables.push_back({one, std::move(table), false});
        } else {
            error += (error.empty() ? "" : "; ") + one + ": " + e;
        }
    }
    if (state->tables.empty()) {
        std::fprintf(stderr, "prefill gemm: %s; using hipBLASEx\n", error.c_str());
        return nullptr;
    }
    if (state->tables.size() == 1) {
        std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu rows, %s, version %d)\n", rows,
                     arch.c_str(), version);
    } else {
        std::fprintf(stderr, "prefill gemm: hipBLASLt tuning enabled (%zu tables, %zu rows, %s, version %d)\n",
                     state->tables.size(), rows, arch.c_str(), version);
    }
    return state;
}

HipLtCachedAlgo resolve_hipblaslt_algo(HipLtState& state, maya::prefill::hipblaslt::InputType type, int t,
                                       int n, int k, int ldy, float beta) {
    uint32_t beta_bits = 0;
    static_assert(sizeof(beta_bits) == sizeof(beta));
    std::memcpy(&beta_bits, &beta, sizeof(beta));
    const HipLtCallKey key{type, t, n, k, ldy, beta_bits};
    const auto cached = state.cache.find(key);
    if (cached != state.cache.end()) return cached->second;

    HipLtCachedAlgo resolved;
    const bool verbose = std::getenv("MAYA_HIPBLASLT_VERBOSE") != nullptr;
    HipLtDescriptors desc;
    bool desc_ready = false, any_row = false;
    // Once per shape (the result is cached): the first table, in the given order, whose row for this shape names a
    // solution this hipBLASLt build has and accepts; none -> plain hipBLAS.
    for (auto& named : state.tables) {
        const auto* row = named.table.closest(type, n, k, ldy, t);
        if (!row) continue;
        any_row = true;
        if (!desc_ready) {
            const hipDataType input_type = type == maya::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
            if (!desc.init(input_type, t, n, k, ldy)) {
                return state.cache.emplace(key, resolved).first->second;
            }
            desc_ready = true;
        }

        std::vector<int> solution_ids{row->solution_id};
        std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
        if (hipblaslt_ext::getAlgosFromIndex(state.handle, solution_ids, candidates) != HIPBLAS_STATUS_SUCCESS ||
            candidates.empty() || candidates.front().state != HIPBLAS_STATUS_SUCCESS ||
            hipblaslt_ext::getIndexFromAlgo(candidates.front().algo) != row->solution_id) {
            if (verbose) {
                std::fprintf(stderr, "prefill gemm: Lt fallback; solution %d unavailable for T=%d N=%d K=%d ldy=%d\n",
                             row->solution_id, t, n, k, ldy);
            }
            continue;
        }

        const float alpha = 1.0f;
        size_t required_workspace = 0;
        auto algo = candidates.front().algo;
        if (hipblaslt_ext::matmulIsAlgoSupported(state.handle, desc.op, &alpha, desc.a, desc.b, &beta, desc.c,
                                                 desc.c, algo, required_workspace) != HIPBLAS_STATUS_SUCCESS) {
            if (verbose) {
                std::fprintf(stderr,
                             "prefill gemm: Lt fallback; solution %d rejects actual T=%d N=%d K=%d ldy=%d beta=%.9g\n",
                             row->solution_id, t, n, k, ldy, beta);
            }
            continue;
        }

        resolved.supported = true;
        resolved.algo = algo;
        resolved.workspace_bytes = required_workspace;
        if (state.tables.size() > 1 && !named.announced) {   // (one table: the load line already says it)
            named.announced = true;
            std::fprintf(stderr, "prefill gemm: hipBLASLt table in use: %s\n", named.path.c_str());
        }
        if (verbose) {
            std::fprintf(stderr,
                         "prefill gemm: Lt solution=%d dtype=%s T=%d N=%d K=%d ldy=%d beta=%.9g workspace=%zu\n",
                         row->solution_id, type == maya::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t,
                         n, k, ldy, beta, required_workspace);
        }
        return state.cache.emplace(key, resolved).first->second;
    }
    if (!any_row) {
        // A miss is not harmless: the heuristic can be several times slower than a
        // tuned solution, and it is silent. GLM's projections ran at ~1.4% of fp16
        // peak on gfx1151 for want of four rows here, which no log line showed.
        // The cache above means this prints once per distinct shape.
        std::fprintf(stderr, "prefill gemm: Lt fallback; no calibration for dtype=%s T=%d N=%d K=%d ldy=%d "
                             "(tune it: tune_hipblaslt --shape %d,%d,%d)\n",
                     type == maya::prefill::hipblaslt::InputType::bf16 ? "bf16" : "f16", t, n, k, ldy, t, n, k);
    }
    return state.cache.emplace(key, resolved).first->second;
}

bool try_hipblaslt(void* opaque_state, maya::prefill::hipblaslt::InputType type, const uint16_t* x,
                   const uint16_t* w, float* y, int64_t t, int64_t n, int64_t k, int64_t ldy, float beta,
                   void* stream) {
    auto* state = static_cast<HipLtState*>(opaque_state);
    if (!state || t <= 0 || n <= 0 || k <= 0 || t > INT_MAX || n > INT_MAX || k > INT_MAX || ldy > INT_MAX ||
        ldy < n) {
        return false;
    }
    const auto resolved = resolve_hipblaslt_algo(*state, type, (int) t, (int) n, (int) k, (int) ldy, beta);
    if (!resolved.supported) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        return false;
    }
    if (resolved.workspace_bytes > state->workspace_bytes) {
        ++state->fallbacks;
        state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
        if (std::getenv("MAYA_HIPBLASLT_VERBOSE")) {
            std::fprintf(stderr, "prefill gemm: Lt fallback; solution needs %zu workspace bytes, have %zu\n",
                         resolved.workspace_bytes, state->workspace_bytes);
        }
        return false;
    }

    HipLtDescriptors desc;
    const hipDataType input_type = type == maya::prefill::hipblaslt::InputType::bf16 ? HIP_R_16BF : HIP_R_16F;
    if (!desc.init(input_type, (int) t, (int) n, (int) k, (int) ldy)) return false;
    const float alpha = 1.0f;
    const hipblasStatus_t status = hipblasLtMatmul(state->handle, desc.op, &alpha, w, desc.a, x, desc.b, &beta, y,
                                                   desc.c, y, desc.c, &resolved.algo, state->workspace,
                                                   state->workspace_bytes, (hipStream_t) stream);
    if (status == HIPBLAS_STATUS_SUCCESS) {
        ++state->lt_launches;
        return true;
    }

    std::fprintf(stderr, "prefill gemm: hipBLASLt launch failed with status %d\n", (int) status);
    if (beta != 0.0f) {
        std::fprintf(stderr, "prefill gemm: refusing a fallback after hipBLASLt failed with nonzero beta\n");
        maya::prefill::fail("prefill gemm: hipBLASLt launch failed with nonzero beta");
    }
    auto* mutable_state = static_cast<HipLtState*>(opaque_state);
    uint32_t beta_bits = 0;
    std::memcpy(&beta_bits, &beta, sizeof(beta_bits));
    auto cached = mutable_state->cache.find(HipLtCallKey{type, (int) t, (int) n, (int) k, (int) ldy, beta_bits});
    if (cached != mutable_state->cache.end()) cached->second.supported = false;
    ++mutable_state->fallbacks;
    mutable_state->fallback_shapes.emplace(type, (int) t, (int) n, (int) k, (int) ldy);
    return false;
}
#endif

}  // namespace

Gemm::~Gemm() {
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    delete static_cast<HipLtState*>(hipblaslt_state_);
#endif
    if (handle_) delete ((dpct::blas::descriptor_ptr)handle_);
    if (!external_) {
        if (scratch_) sycl::free((void *) scratch_, dpct::get_in_order_queue());
        if (workspace_) sycl::free((void *) workspace_, dpct::get_in_order_queue());
    }
}

bool Gemm::init_external(void *stream, uint16_t *scratch, int64_t scratch_elems,
                         void *workspace, size_t ws_bytes,
                         std::string &err) try {
    dpct::blas::descriptor_ptr h = nullptr;
    if (DPCT_CHECK_ERROR(h = new dpct::blas::descriptor()) != 0) {
        err = "prefill gemm: cublasCreate failed"; return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    h->set_queue(maya::gpuport::q_of(stream));
    workspace_ = workspace;
    /* DPCT1026: The call to cublasSetWorkspace was removed because this functionality is redundant in SYCL. */
    h->set_math_mode(dpct::blas::math_mode::mm_default);
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws_bytes).release();
#endif
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    /* DPCT1026: The call to cublasSetWorkspace was removed because this functionality is redundant in SYCL. */
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    if (hipblaslt_state_) {
        auto* state = static_cast<HipLtState*>(hipblaslt_state_);
        state->workspace = workspace_;
        state->workspace_bytes = ws_bytes;
    }
#endif
}

bool Gemm::init(void *stream, int64_t scratch_elems, std::string &err) try {
    dpct::blas::descriptor_ptr h = nullptr;
    if (DPCT_CHECK_ERROR(h = new dpct::blas::descriptor()) != 0) {
        err = "prefill gemm: cublasCreate failed"; return false;
    }
    handle_ = h;
    stream_ = stream;
    h->set_queue(maya::gpuport::q_of(stream));
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later).
    const size_t ws = 32u << 20;
    if (DPCT_CHECK_ERROR(workspace_ = (void *)sycl::malloc_device(
                             ws, dpct::get_in_order_queue())) != 0) {
        err = "prefill gemm: workspace"; return false;
    }
    /* DPCT1026: The call to cublasSetWorkspace was removed because this functionality is redundant in SYCL. */
    h->set_math_mode(dpct::blas::math_mode::mm_default);
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    hipblaslt_state_ = create_hipblaslt_state(workspace_, ws).release();
#endif
    if (scratch_elems > 0 &&
        DPCT_CHECK_ERROR(
            scratch_ = (uint16_t *)sycl::malloc_device(
                (size_t)scratch_elems * 2, dpct::get_in_order_queue())) != 0) {
        err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB";
        return false;
    }
    scratch_elems_ = scratch_elems;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, maya::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        return;
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(DPCT_CHECK_ERROR(dpct::blas::gemm(
           (dpct::blas::descriptor_ptr)handle_, oneapi::mkl::transpose::trans,
           oneapi::mkl::transpose::nontrans, (int)N, (int)T, (int)K, &alpha, W,
           dpct::library_data_t::real_bfloat16, (int)K, X,
           dpct::library_data_t::real_bfloat16, (int)K, &beta, Y,
           dpct::library_data_t::real_float, (int)ldy,
           dpct::compute_type::f32)),
       "cublasGemmEx");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    const float alpha = 1.0f;
#if defined(__HIPCC__) && defined(MAYA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, maya::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        return;
    }
#endif
    ck(DPCT_CHECK_ERROR(dpct::blas::gemm(
           (dpct::blas::descriptor_ptr)handle_, oneapi::mkl::transpose::trans,
           oneapi::mkl::transpose::nontrans, (int)N, (int)T, (int)K, &alpha, W,
           dpct::library_data_t::real_half, (int)K, X,
           dpct::library_data_t::real_half, (int)K, &beta, Y,
           dpct::library_data_t::real_float, (int)ldy,
           dpct::compute_type::f32)),
       "cublasGemmEx f16");
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) {
            std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K);
            maya::prefill::fail("prefill gemm: the scratch is too small for K=" + std::to_string((long long) K));
        }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            maya::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    maya::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace maya::prefill
