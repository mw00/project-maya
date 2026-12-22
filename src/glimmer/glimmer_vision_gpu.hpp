#pragma once
// src/glimmer/glimmer_vision_gpu.hpp - the transformer part of the Muse Glimmer image encoder on a CUDA card (cuBLAS, fp16
// weights; no tensor-core instructions of its own, so it runs from Volta on). glimmer_vision.cpp prepares the rows.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::glimmer {

struct VisionDims {
    int width = 0, ff = 0, heads = 0, layers = 0, merge = 2, proj_hidden = 0, out = 0;
    float eps = 1e-5f, out_eps = 1e-5f;
};

struct VisionLayerHost {   // one layer's tensors: matrices as fp16 rows [n_out][n_in], vectors as fp32
    std::vector<uint16_t> q, k, v, o, up, down;
    std::vector<float> qb, kb, vb, ob, upb, downb, ln1w, ln1b, ln2w, ln2b;
};

class VisionGpu {
public:
    ~VisionGpu();
    /// Bytes of device memory an encoder for pictures of up to `max_patches` patches takes.
    static size_t bytes(const VisionDims& d, int max_patches);
    static std::unique_ptr<VisionGpu> create(const VisionDims& d, int max_patches, std::string& err);

    bool set_layer(int l, const VisionLayerHost& h, std::string& err);
    bool set_tail(const std::vector<float>& postw, const std::vector<float>& postb, const std::vector<uint16_t>& m0,
                  const std::vector<uint16_t>& m1, const std::vector<uint16_t>& m2, std::string& err);

    /// x [n][width]: the pre-normed rows in window order; order[i]: row i's raster patch of the gh x gw grid; wins: the
    /// windows' lengths, in order; full[l]: layer l attends over the whole picture. out [n / merge^2][out].
    bool run(const float* x, const std::vector<int32_t>& order, const std::vector<int>& wins, const std::vector<char>& full,
             int gh, int gw, float* out, std::string& err);

private:
    VisionGpu();
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::glimmer
