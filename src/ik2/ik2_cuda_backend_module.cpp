#include "ik2_cuda_backend.hpp"

extern "C" const ik2::CudaBackendApi* maya_ik2_cuda_backend_v1() {
    static const ik2::CudaBackendApi api{
        ik2::CudaBackendApi::kVersion, sizeof(ik2::CudaBackendApi),
#define IK2_KERNEL_ADDRESS(name) &ik2::k::name,
        IK2_CUDA_BACKEND_KERNELS(IK2_KERNEL_ADDRESS)
#undef IK2_KERNEL_ADDRESS
    };
    return &api;
}
