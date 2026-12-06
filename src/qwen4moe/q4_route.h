// Project Maya - qwen4moe
//
// q4_route.h - the GPU backend's host routing of a step's T inputs (q4_dev_forward.cpp moe): probs holds the router
// logits [T][ne] and is softmaxed in place (the reference's softmax with std::exp); sel and wts get the experts and
// weights of the slots [T][k0]: group-limited routing when the model has expert groups, the top k0 in the total
// order (probability descending, index ascending), the weights over their double sum clamped to 6.103515625e-5.
// The device router (gpu/q4k_route.h) gives the same bits; tests/qwen4moe/gpu/test_route.cpp holds the two together.
#pragma once

#include "q4_model.h"  // q4::hparams

#include <cstdint>
#include <vector>

void q4_route_host(std::vector<float> & probs, int64_t T, int64_t ne, int64_t k0, const q4::hparams & hp,
                   std::vector<int32_t> & sel, std::vector<float> & wts);
