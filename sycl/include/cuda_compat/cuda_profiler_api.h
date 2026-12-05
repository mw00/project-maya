// cuda_profiler_api.h - the CUDA header of that name for a twin that still includes it (glm_fast_path.cu names
// cudaProfilerStart and cudaProfilerStop, which the tool leaves as they are). tools/migrate.sh mounts this directory
// for the parse as well: the CUDA headers it parses with do not contain this one. An Intel card has no profiler behind
// these two names, so both do nothing and answer cudaSuccess.
#pragma once
#define cudaProfilerStart() (0)
#define cudaProfilerStop() (0)
