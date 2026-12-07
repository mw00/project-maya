// Project Maya - qwen4moe
//
// q4_route.cpp - the GPU backend's host routing of a step (q4_route.h).

#include "q4_route.h"

#include <algorithm>
#include <cmath>
#include <numeric>

// q4_route.h: the reference's softmax with std::exp, group-limited routing, the
// top k0 in the total order (probability descending, index ascending: the reference's std::sort leaves ties in no
// defined order), the weights over their double sum clamped.
void q4_route_host(std::vector<float> & probs, int64_t T, int64_t ne, int64_t k0, const q4::hparams & hp,
                   std::vector<int32_t> & sel, std::vector<float> & wts) {
    for (int64_t t = 0; t < T; ++t) {  // softmax (the reference's softmax_inplace at scale 1)
        float * x  = probs.data() + t * ne;
        float   mx = -INFINITY;
        for (int64_t i = 0; i < ne; ++i) {
            x[i] *= 1.0f;
            mx = std::max(mx, x[i]);
        }
        double sum = 0.0;
        for (int64_t i = 0; i < ne; ++i) {
            const float e = std::exp(x[i] - mx);
            x[i]          = e;
            sum += (double) e;
        }
        const float inv = (float) (1.0 / sum);
        for (int64_t i = 0; i < ne; ++i) {
            x[i] *= inv;
        }
    }
    std::vector<float> selp = probs;
    if (hp.n_expert_groups > 1) {
        const int64_t ng = hp.n_expert_groups, per = ne / ng, nused = hp.n_group_used;
        std::vector<int32_t> ord((size_t) std::max(per, ng));
        std::vector<float>   gsc((size_t) ng);
        for (int64_t t = 0; t < T; ++t) {
            const float * pr = selp.data() + t * ne;
            for (int64_t gi = 0; gi < ng; ++gi) {
                const float * gp = pr + gi * per;
                std::iota(ord.begin(), ord.begin() + per, 0);
                std::sort(ord.begin(), ord.begin() + per, [gp](int32_t a, int32_t b) { return gp[a] > gp[b]; });
                double sum = 0.0;
                sum += (double) gp[ord[0]];
                sum += (double) gp[ord[1]];
                gsc[(size_t) gi] = (float) sum;
            }
            std::iota(ord.begin(), ord.begin() + ng, 0);
            std::sort(ord.begin(), ord.begin() + ng, [&](int32_t a, int32_t b) { return gsc[a] > gsc[b]; });
            std::vector<uint8_t> keep_g((size_t) ng, 0);
            for (int64_t j = 0; j < nused; ++j) {
                keep_g[(size_t) ord[(size_t) j]] = 1;
            }
            float * row = selp.data() + t * ne;
            for (int64_t gi = 0; gi < ng; ++gi) {
                if (!keep_g[(size_t) gi]) {
                    std::fill(row + gi * per, row + (gi + 1) * per, -INFINITY);
                }
            }
        }
    }
    sel.assign((size_t) (T * k0), 0);
    wts.assign((size_t) (T * k0), 0.0f);
    std::vector<int32_t> o((size_t) ne);
    for (int64_t t = 0; t < T; ++t) {
        const float * pr = selp.data() + t * ne;
        std::iota(o.begin(), o.end(), 0);
        std::sort(o.begin(), o.end(),
                  [pr](int32_t a, int32_t b) { return pr[a] > pr[b] || (pr[a] == pr[b] && a < b); });
        double sum = 0.0;
        for (int64_t j = 0; j < k0; ++j) {
            sel[(size_t) (t * k0 + j)] = o[(size_t) j];
            wts[(size_t) (t * k0 + j)] = probs[(size_t) (t * ne + o[(size_t) j])];
            sum += (double) wts[(size_t) (t * k0 + j)];
        }
        const float wclamp = std::max((float) sum, 6.103515625e-5f);
        for (int64_t j = 0; j < k0; ++j) {
            wts[(size_t) (t * k0 + j)] = wts[(size_t) (t * k0 + j)] / wclamp;
        }
    }
}
