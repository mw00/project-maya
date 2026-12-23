#pragma once

#include "nc_threads.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nc {

class gguf_model_file;
struct exl3_mat;

struct exl3_mapped_region {
    void * data;
    size_t bytes;
};
std::vector<exl3_mapped_region> exl3_model_mappings(const gguf_model_file & model);


bool exl3_is_dir(const std::string & path);
std::unique_ptr<gguf_model_file> open_exl3(const std::string & path);

void exl3_decode_row(const exl3_mat & m, int64_t row, float * dst);
void exl3_matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs, int64_t T,
                 float * y, int64_t ys, thread_pool & tp);

// Optional acceleration for packed projections in the reference forward pass.
struct exl3_projection {
    const exl3_mat * mat;
    const int32_t * perm;
    float * output;
    int64_t stride;
};

// One routed expert in profile order. layer_up / layer_down are the layer's
// expert arrays (the pointers passed to routed_device), so expert indexes them.
struct exl3_ranked_expert {
    const exl3_mat * up;
    const exl3_mat * down;
    const exl3_mat * layer_up;
    const exl3_mat * layer_down;
    int expert;
};

class exl3_device {
public:
    virtual ~exl3_device() = default;
    virtual void matmul(const exl3_mat & m, const int32_t * perm, const float * x, int64_t xs,
                        int64_t T, float * y, int64_t ys) = 0;
    virtual bool project(const exl3_projection * jobs, int count, const float * x, int64_t xs, int tokens) = 0;
    virtual bool routed(const exl3_mat * up, const exl3_mat * down, int experts,
                        const float * latent, int tokens, int topk,
                        const int32_t * ids, const float * weights, float * result) = 0;
    virtual bool enable_mapped_routes(const std::vector<exl3_mapped_region> & regions) = 0;
    virtual bool mapped_routes_enabled() const = 0;
    virtual bool mapped_routes_ready(size_t layers) const = 0;
    // tokens rows (up to 8: a decode step or a draft verify window), each with its own topk ids and weights;
    // latent and result hold one row of width up[0].k per token.
    virtual bool routed_from_device_ids(const exl3_mat * up, const exl3_mat * down, int experts,
                                        const float * latent, int tokens, int topk, const int32_t * ids,
                                        const float * weights, float * result, void * stream) = 0;
    // Loads the leading experts into the packed cache, then (with mapped
    // decode slots) the following ones into the decode slots. Returns the
    // number of experts made resident in either.
    virtual size_t warm_experts(const std::vector<exl3_ranked_expert> & ranked) = 0;
    virtual void warm_matrix(const exl3_mat & m, const int32_t * perm) = 0;
    virtual void read_routes_device(const int32_t * ids, int count, void * stream) = 0;
    virtual bool project_device(const exl3_projection * jobs, int count,
                                const float * x, int xs, int tokens, void * stream) = 0;
    virtual void matmul_device(const exl3_mat & m, const int32_t * perm, const float * x, int xs,
                               int tokens, float * y, int ys, void * stream) = 0;
    virtual void routed_device(const exl3_mat * up, const exl3_mat * down, int experts,
                               const float * latent, int tokens, int topk, const float * weights, float * result,
                               void * stream, uint64_t * route_counts = nullptr) = 0;
    virtual const std::string & description() const = 0;
    virtual uint64_t bytes() const = 0;
};

#if defined(NC_WITH_HIP)
std::shared_ptr<exl3_device> make_exl3_hip_device(int device, uint64_t reserve, uint64_t cache_cap);
#endif

}  // namespace nc
