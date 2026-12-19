// Project Maya - nemochonk
// The CUDA backend (built when MAYA_ENABLE_CUDA is ON and src/nemochonk/gpu/*.cu exists).
#pragma once

#include "nc_backend.h"
#include "nc_model.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

struct cuda_backend_options {
    std::vector<int>    devices;       // runtime device ordinals (empty: all visible devices)
    std::vector<int>    layer_counts;  // exact layer count per device (empty: auto)
    int64_t             n_ctx     = 4096;
    int32_t             n_seq_max = 1;
    uint32_t            n_ubatch  = 512;
    std::string         kv        = "f16";  // f16, q8, f32
    uint64_t            vram_reserve = 512ull << 20;
    bool                mtp       = false;
    int64_t             expert_cache_mib = -1;  // -1: auto, 0: none in VRAM, >0: MiB cap across GPUs
    int64_t             ram_gb           = -1;  // -1: auto, 0: none in RAM (SSD tier), >0: GiB cap
    bool                vram_reserve_set = false;  // true when caller explicitly set vram_reserve
    bool                discrete_only    = false;  // skip integrated GPUs when devices is empty
    std::string         gpu_arch;                  // optional arch/name substring filter when devices is empty
    int                 n_threads        = 0;      // CPU threads for hybrid RAM-expert lane (0: physical cores)
    std::string         rhelper_name;              // POSIX SHM name for cross-vendor CUDA/HIP remote helper (lead)
    std::string         rhelper_mode     = "auto"; // "auto", "cold" (complementary), or "hot" (hottest experts)
};

std::unique_ptr<backend> make_cuda_backend(const model & m, const cuda_backend_options & opt);

// Runs an experts-only CUDA/HIP helper process serving MoE expert slices to a lead process over POSIX SHM.
int run_cuda_rhelper_serve(const model & m, const cuda_backend_options & opt, const std::string & shm_name);

}  // namespace nc
