#pragma once

#ifndef MAYA_USE_HIP

#include <cublasLt.h>

#include <array>
#include <cstdint>

namespace ik2 {

// Fixed workspace-free FP16 / FP32 algorithms measured on the RTX PRO 6000 Blackwell.
// The table covers ranges that improved both expert projections on both cards.
class ExpertLt {
    static constexpr int width = 4608;
    static constexpr int hidden = 2304;
    struct Layout {
        cublasLtMatrixLayout_t weights = nullptr, input = nullptr;
    };
    struct Recipe {
        cublasLtMatmulTile_t tile;
        int custom;
    };
    static constexpr Recipe recipes[] = {
        {CUBLASLT_MATMUL_TILE_256x128, 144},
        {CUBLASLT_MATMUL_TILE_192x128, 30},
        {CUBLASLT_MATMUL_TILE_192x144, 30},
    };
    static int recipe(int rows) {
        static constexpr struct { int first, last, index; } bands[] = {
            {2339, 2560, 0}, {2641, 2915, 1}, {3052, 3200, 2},
            {3600, 3884, 0}, {4002, 4441, 2}, {4696, 5244, 0},
            {5381, 5518, 2}, {5655, 5792, 1}, {5929, 6477, 0},
            {7953, 7984, 0},
        };
        for (const auto& band : bands) {
            if (rows < band.first) break;
            if (rows <= band.last) return band.index;
        }
        return -1;
    }

    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t result = nullptr;
    std::array<Layout, 2> input_layout{};
    std::array<cublasLtMatmulAlgo_t, std::size(recipes)> algorithms{};
    bool ready = false;

public:
    ExpertLt() = default;
    ExpertLt(const ExpertLt&) = delete;
    ExpertLt& operator=(const ExpertLt&) = delete;
    ~ExpertLt() {
        for (const auto& l : input_layout) {
            if (l.weights) cublasLtMatrixLayoutDestroy(l.weights);
            if (l.input) cublasLtMatrixLayoutDestroy(l.input);
        }
        if (result) cublasLtMatrixLayoutDestroy(result);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }

    bool setup(int device) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
            major != 12 || minor != 0 || cublasLtGetVersion() != 130800) return false;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        if (cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&result, CUDA_R_32F, width, 1, width) != CUBLAS_STATUS_SUCCESS)
            return false;
        for (size_t i = 0; i < input_layout.size(); ++i) {
            const int k = i == 0 ? width : hidden;
            auto& l = input_layout[i];
            if (cublasLtMatrixLayoutCreate(&l.weights, CUDA_R_16F, k, width, k) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatrixLayoutCreate(&l.input, CUDA_R_16F, k, 1, k) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        for (size_t i = 0; i < algorithms.size(); ++i) {
            auto& algo = algorithms[i];
            const int stages = CUBLASLT_MATMUL_STAGES_64xAUTO;
            const int tile = recipes[i].tile;
            if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F,
                                      CUDA_R_32F, CUDA_R_32F, 67, &algo) != CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)) !=
                    CUBLAS_STATUS_SUCCESS ||
                cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &recipes[i].custom,
                                                     sizeof(recipes[i].custom)) != CUBLAS_STATUS_SUCCESS)
                return false;
        }
        ready = true;
        return true;
    }

    bool matmul(const uint16_t* weights, const uint16_t* input, int n, int k, int rows, float* out,
                cudaStream_t stream) {
        if (!ready || n != width || (k != width && k != hidden)) return false;
        const int index = recipe(rows);
        if (index < 0) return false;
        const auto& l = input_layout[k == width ? 0 : 1];
        const uint64_t columns = rows;
        if (cublasLtMatrixLayoutSetAttribute(l.input, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) !=
                CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutSetAttribute(result, CUBLASLT_MATRIX_LAYOUT_COLS, &columns, sizeof(columns)) !=
                CUBLAS_STATUS_SUCCESS)
            return false;
        const float one = 1.0f, zero = 0.0f;
        return cublasLtMatmul(handle, operation, &one, weights, l.weights, input, l.input, &zero, out, result,
                              out, result, &algorithms[index], nullptr, 0, stream) == CUBLAS_STATUS_SUCCESS;
    }
};

}  // namespace ik2

#endif  // MAYA_USE_HIP
