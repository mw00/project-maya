// src/core/glm_ablate.cu - refusal ablation on Maya's GLM engine (see glm_ablate.hpp): the projection kernel, the
// direction's load onto every part of the split, and the per-conversation switch.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "maya/sycl_queue.hpp"
#include "glm_ablate.hpp"

#include "maya/core/glm_model.hpp"

#include "ablate_capture.hpp"         // (MAYA_ABLATE_CAPTURE: the direction fitting's read-out)
#include "../mm3/mm3_ablate.hpp"   // (the control vector loader maya-mm3 uses: the same direction files)

#include <algorithm>
#include <string>
#include <vector>
#include <cmath>

namespace maya::core {

namespace glmabl {

namespace {
constexpr int kThreads = 256;

__dpct_inline__ void project_out_kernel(float *__restrict__ y,
                                        const float *__restrict__ r,
                                        float scale, int dim) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &red =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kThreads]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    y += (size_t)item_ct1.get_group(2) * (size_t)dim;
    float d = 0.0f;
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim; e += kThreads) d +=
        r[e] * y[e];
    red[item_ct1.get_local_id(2)] = d;
    /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
    item_ct1.barrier();
#pragma unroll
    for (int o = kThreads / 2; o > 0;
         o >>= 1) { // (a fixed tree: the same bits on every device of a kind)
        if (item_ct1.get_local_id(2) < o) red[item_ct1.get_local_id(2)] +=
            red[item_ct1.get_local_id(2) + o];
        /* DPCT1118: SYCL group functions and algorithms must be encountered in converged control flow. You may need to adjust the code. */
        /* DPCT1065: Consider replacing sycl::nd_item::barrier() with sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access to global memory. */
        item_ct1.barrier();
    }
    const float a = scale * red[0];
#pragma unroll
    for (int e = item_ct1.get_local_id(2); e < dim; e += kThreads) y[e] -=
        a * r[e];
}
}  // namespace

void project_out(float* y, const float* r, float scale, int dim, int T, void* stream) {
    if (T <= 0 || y == nullptr || r == nullptr) return;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        ((sycl::queue *)(maya::gpuport::q_of(stream)))
            ->parallel_for<dpct_kernel_name<class project_out_kernel_12e43e>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) *
                                      sycl::range(1, 1, kThreads),
                                  sycl::range(1, 1, kThreads)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    project_out_kernel(y, r, scale, dim);
                });
    }
}

}  // namespace glmabl

bool Glm5Model::ablate_load(const std::string &path, int layer, float scale,
                            bool on, std::string &err) try {
    std::vector<float> r;
    std::string what;
    if (!mm3::ablate::load(path, layer, g_.n_embd, scale, r, what, err, "maya's GLM engine")) return false;
    int dev0 = 0;
    dev0 = dpct::get_current_device_id();
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {   // (a copy on every part's card)
        /* DPCT1093: The "m->dev_" device may be not the one intended for use. Adjust the selected device if needed. */
        dpct::select_device(m->dev_);
        if (m->abl_r_ == nullptr &&
            DPCT_CHECK_ERROR(m->abl_r_ = sycl::malloc_device<float>(
                                 r.size(), dpct::get_in_order_queue())) != 0) {
            /* DPCT1026: The call to cudaGetLastError was removed because this functionality is redundant in SYCL. */
            m->abl_r_ = nullptr;
            /* DPCT1093: The "dev0" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev0);
            err = "--ablate: the direction (" + std::to_string(r.size() * sizeof(float)) + " bytes) did not fit on CUDA" +
                  std::to_string(m->dev_);
            return false;
        }
        /* DPCT1114: cudaMemcpy is migrated to asynchronization memcpy, assuming in the original code the source host memory is pageable memory. If the memory is not pageable, call wait() on event return by memcpy API to ensure synchronization behavior. */
        if (DPCT_CHECK_ERROR(dpct::get_in_order_queue().memcpy(
                m->abl_r_, r.data(), r.size() * sizeof(float)).wait()) != 0) {
            /* DPCT1093: The "dev0" device may be not the one intended for use. Adjust the selected device if needed. */
            dpct::select_device(dev0);
            err = "--ablate: the direction's copy to CUDA" + std::to_string(m->dev_) + " failed";
            return false;
        }
        m->abl_scale_ = scale;
        m->abl_on_.assign((size_t) std::max(1, m->seq_count()), on ? 1 : 0);
    }
    /* DPCT1093: The "dev0" device may be not the one intended for use. Adjust the selected device if needed. */
    dpct::select_device(dev0);
    abl_what_ = "glm: " + what;
    return true;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void Glm5Model::set_ablate_seq(int sq, bool on) {
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get())
        if (sq >= 0 && sq < (int) m->abl_on_.size()) m->abl_on_[(size_t) sq] = on ? 1 : 0;
}

void Glm5Model::ablate(float *y, int T, dpct::queue_ptr s) const {
    if (T <= 0 || !abl_seq_on(cur_seq_)) return;
    if (ablcap::on()) return ablcap::put(y, T, g_.n_embd, s);   // (a fitting run: read out, not projected)
    glmabl::project_out(y, abl_r_, abl_scale_, g_.n_embd, T, s);
}

void Glm5Model::ablate_runs(float *y, const int *seqs, int n,
                            dpct::queue_ptr s) const {
    if (abl_r_ == nullptr || n <= 0) return;
    uint8_t on[64] = {};
    const int k = std::min(n, 64);
    bool any = false;
    for (int i = 0; i < k; ++i) {
        on[i] = abl_seq_on(seqs[i]) ? 1 : 0;
        any = any || on[i] != 0;
    }
    if (!any) return;
    const int E = g_.n_embd;
    for (const auto& ru : glmabl::runs(on, k))
        glmabl::project_out(y + (size_t) ru.first * E, abl_r_, abl_scale_, E, ru.second - ru.first, s);
}

}  // namespace maya::core
