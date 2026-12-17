// Project Maya - nemochonk
//
// The backends that run NemoChonk, behind maya-qwen4moe's backend interface (q4_backend.h): the engine process and
// its protocol are that engine's (q4_serve), only the model and its forward pass are NemoChonk's.

#pragma once

#include "q4_backend.h"

#include <memory>

namespace nc {

class model;

struct cpu_options {
    int     n_threads = 0;  // 0: the physical cores
    int64_t n_ctx     = 4096;
    int32_t n_seq_max = 1;
};

// the FP32 CPU reference (nc_cpu.cpp)
std::unique_ptr<q4::backend> make_cpu_backend(const model & m, const cpu_options & o);

struct gpu_options {
    int      device       = 0;              // the runtime's device id
    int64_t  n_ctx        = 32768;
    int32_t  n_seq_max    = 1;
    int32_t  n_rp_max     = 4;              // restore points the VRAM plan leaves room for
    uint64_t vram_reserve = 2560ull << 20;  // bytes left free (the desktop's share of the card)
    int64_t  max_slots    = 0;              // expert slots at most (0: what fits)
};

// the GPU backend (nc_gpu.cpp; built when maya-qwen4moe's CUDA/HIP library is: NC_WITH_GPU)
std::unique_ptr<q4::backend> make_gpu_backend(const model & m, const gpu_options & o);
// its "VRAM dev=.. total=.. weights=.. kv=.. pool=.." line for the server's GPU map ("" for another backend)
std::string gpu_vram_line(const q4::backend & be);

}  // namespace nc
