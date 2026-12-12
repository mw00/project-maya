// nvtx3/nvToolsExt.h - NVTX's header of that name for a twin that still includes it (glm_fast_path.cu opens a
// range per phase of a decoding step when MAYA_GLM_SPEC_PROF is set). tools/migrate.sh mounts this directory for the
// parse as well: the CUDA headers it parses with do not contain NVTX. The ranges are Nsight's to show, and nothing
// shows them on an Intel card: both calls do nothing and answer NVTX's success, as cuda_profiler_api.h beside it does.
#pragma once
inline int nvtxRangePushA(const char *) { return 0; }
inline int nvtxRangePop() { return 0; }
