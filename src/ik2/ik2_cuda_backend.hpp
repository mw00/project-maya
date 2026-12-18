#pragma once

#include <cmath>

#include "ik2_kernels.cuh"
#include "ik2_off.cuh"

#include <string>
#include <sys/stat.h>

// The engine owns streams, graph caches, weights and KV. The module only launches kernels on the supplied streams.
#define IK2_CUDA_BACKEND_KERNELS(X) \
    X(mv_blocks)                    \
    X(mv_blocks_rows)               \
    X(attn_flash_f16)                \
    X(attn_flash_fp8)                \
    X(attn_decode_mma_f16)           \
    X(attn_decode_mma_fp8)           \
    X(experts_gate_up_swiglu)        \
    X(experts_down)                  \
    X(experts_gate_up_swiglu_mem)    \
    X(experts_down_mem)              \
    X(moe_combine_conv)              \
    X(moe_combine_conv_split)        \
    X(off_fetch_copy)

namespace ik2 {

struct CudaBackendApi {
    static constexpr uint32_t kVersion = 1;
    uint32_t version;
    uint32_t size;
#define IK2_KERNEL_FIELD(name) decltype(&k::name) name;
    IK2_CUDA_BACKEND_KERNELS(IK2_KERNEL_FIELD)
#undef IK2_KERNEL_FIELD
};

class CudaBackend {
public:
    void watch(const std::string& path) { path_ = path; }
    const CudaBackendApi* api() const { return api_; }
    // Call on the dispatch thread between requests. Before replacing a live module, quiesce must drain GPU work
    // and destroy graphs that may hold its kernels. A failed load leaves the previous API available.
    bool refresh(void (*quiesce)());

private:
    std::string path_;
    struct stat attempted_{};
    bool have_attempted_ = false;
    bool missing_ = false;
    void* module_ = nullptr;
    const CudaBackendApi* api_ = nullptr;
};

}  // namespace ik2

extern "C" const ik2::CudaBackendApi* maya_ik2_cuda_backend_v1();
