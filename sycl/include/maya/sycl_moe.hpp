// sycl/include/maya/sycl_moe.hpp - glm_fast's moe_gate_up and moe_down for the experts a decode token reads from the card
// itself: IQ2_S gate and up rows, IQ3_XXS and IQ3_S down rows, the sign bits applied by a table and every warp of the
// down kernel at work (sycl/native/moe_experts.cpp), taken before glm_fast's launchers run their own kernels.
#pragma once
#include <cstddef>

namespace maya::kernels::glmf {
struct MoeDev;
struct MoeWin;
}

namespace maya::gpuport {
// moe_gate_up takes a call whose gate and up rows are IQ2_S (type 22), whose plan holds 1 to 8 experts and whose sizes
// are multiples of 256 (the inputs) and 32 (the h values); when the launch carries the shared expert's down rows (the
// twin's fused form) they are Q6_K rows of a multiple of 256 inputs, read as the port's Q6_K kernel reads a row.  A
// call it does not take is left whole to the twin's launcher, which answers as if the door were not there.  skip is the
// calling thread's set_skip flag (non-zero there: the kernels do nothing, as the twin's do).  Both answer whether they
// launched.
// moe_gate_up and moe_down are the engine's doors: MAYA_SYCL_MOE=0 keeps the twin's kernels.  The _forced forms are the
// same without the setting, for the test.
bool moe_gate_up_forced(int gu_type, const maya::kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                        const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh,
                        float* sh_out, const void* stream);
bool moe_gate_up(int gu_type, const maya::kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, float limit,
                 const void* xq, void* hq, const void* sh_down, int sh_type, const void* sh_hq, int n_ff_sh,
                 float* sh_out, const void* stream);
// moe_down takes a call whose down rows are IQ3_XXS (type 18) or IQ3_S (21), whose plan holds 1 to 8 experts and whose
// sizes are multiples of 32 (the output rows) and 256 (a row's inputs).
bool moe_down_forced(int d_type, const maya::kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
                     const void* hq, const float* sh_out, float* out, const void* stream);
bool moe_down(int d_type, const maya::kernels::glmf::MoeDev& d, int k, int n_embd, int n_ff, size_t down_off,
              const void* hq, const float* sh_out, float* out, const void* stream);
bool moe_win_experts_forced(int gu_type, int d_type, const maya::kernels::glmf::MoeWin& w, const void* stream,
                            bool par_group = false);
bool moe_win_experts(int gu_type, int d_type, const maya::kernels::glmf::MoeWin& w, const void* stream,
                     bool par_group = false);
}  // namespace maya::gpuport
