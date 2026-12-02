// src/hy4/hy4_link_gpu.cuh - the link helper's GPU side (hy4_link.hpp): the routed experts this GPU holds, a blob an
// expert as the lead's GPUs hold theirs, and a call computed with the engine's own expert kernels - the token form
// (a plan), the window form (grouped entries) and the prompt form (the sets), as hy4_model.cu's routed_token and
// experts_sets queue them.  Used by maya-hy4 --link-helper / --link-bench and by tests/hy4_link_gpu_test.cu.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "hy4_link.hpp"

namespace hy4::link {

class Gpu {
public:
    Gpu() = default;
    ~Gpu();
    Gpu(const Gpu&) = delete;
    Gpu& operator=(const Gpu&) = delete;

    /// The device opened (its stream, the token path's scratch): the model's experts a layer, the picks a token, the
    /// latent rows' width, the widest expert
    bool open(int dev, int n_expert, int n_used, int n_lat, int ffe_max, std::string& err);
    /// The prompt path's scratch for calls of up to t_cap tokens (false: no memory for it - prompt calls then fail)
    bool prompt_scratch(int t_cap, std::string& err);
    /// What open's and prompt_scratch's buffers take
    static size_t token_bytes(int n_used, int n_lat, int ffe_max);
    static size_t prompt_bytes(int n_expert, int n_lat, int ffe_max, int t_cap);

    /// A layer's n_own blobs allocated; its place among the layers (-1: err)
    int add_layer(const LayerInfo& li, int n_own, std::string& err);
    /// Blobs first .. first + n - 1 of a layer from host memory (n blobs back to back)
    bool put_blobs(int layer, int first, int n, const uint8_t* host, std::string& err);
    /// The layer's take table, [n_expert]: the slot of each expert a call computes here, -1 for the others
    bool set_take(int layer, const int* take, std::string& err);

    /// A call queued on the stream: ids [T][n_used], w [T][n_used], lat [T][n_lat] -> out [T][n_lat], each token's
    /// weighted sum of the experts the layer's take table names (rows with none: 0); then *flag = seq.  The pointers
    /// are the device's (its own memory, or host memory mapped for it).  T <= the window: w's entries of experts not
    /// taken are zeroed in place.  T above it needs prompt_scratch, and waits for the sort before it queues the sets
    bool run(int layer, int T, const int* ids, float* w, const float* lat, float* out, unsigned* flag, unsigned seq,
             std::string& err);

    cudaStream_t stream() const { return s_; }
    int device() const { return dev_; }
    bool integrated() const { return integrated_; }
    const std::string& name() const { return name_; }
    int layers() const { return (int) L_.size(); }

private:
    struct Layer {
        LayerInfo li;
        uint8_t* blobs = nullptr;
        int n_own = 0;
        int* take = nullptr;
    };
    template <class T>
    bool alloc(T*& p, size_t n, std::string& err);

    int dev_ = -1;
    bool integrated_ = false;
    std::string name_;
    cudaStream_t s_ = nullptr;
    int ne_ = 0, nu_ = 0, lat_ = 0, ffe_ = 0, t_cap_ = 0;
    std::vector<Layer> L_;
    std::vector<void*> allocs_;
    // the token path
    int8_t *xq_ = nullptr, *x2q_ = nullptr, *ehq_ = nullptr;
    float *xd_ = nullptr, *x2d_ = nullptr, *eh_ = nullptr, *ehd_ = nullptr, *part_ = nullptr;
    unsigned long long *grp_ptr_ = nullptr, *plan_ = nullptr;
    int *grp_start_ = nullptr, *grp_ent_ = nullptr, *n_groups_ = nullptr;
    // the prompt path
    uint16_t* sh16_ = nullptr;
    float* sy_ = nullptr;
    int *bounds_ = nullptr, *stok_ = nullptr, *srow_ = nullptr;
};

}  // namespace hy4::link
