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

}  // namespace nc
