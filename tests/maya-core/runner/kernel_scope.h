// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
#pragma once

// Inline launcher tests include implementation files. Keep standard headers and
// the host ABI global. Their device code, including SYCL kernel identities and
// emulated runtime state, belongs to the case (or shared width) namespace.
#include <atomic>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <numeric>
#include <random>
#include <set>
#include <thread>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif
#ifdef Q4_GPU_EMU
#include <ucontext.h>
#else
#include <sycl/sycl.hpp>
#endif

#include "q4_canon.h"
#include "q4_convo.h"
#include "q4_dev_forward.h"
#include "q4_dev_hcfast.h"
#include "q4_dev_lane.h"
#include "q4_dev_mm_multi.h"
#include "q4_dev_tiers.h"
#include "q4_draft.h"
#include "q4_exact.h"
#include "q4_fitq.h"
#include "q4_fitq_scratch.h"
#include "q4_os.h"
#include "q4_quant.h"
#include "q4_ref.h"
#include "q4_sampler.h"
#include "q4_steer.h"
#include "gpu/q4a_attn.h"
#include "gpu/q4a_head.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_nc.h"
#include "gpu/q4a_glm53.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_dflash2.h"
#include "gpu/q4a_ple.h"
#include "gpu/q4a_selftest.h"
#include "src/backend/client.h"
#include "src/backend/provider.h"
#include "src/quant/iq_tables.h"

// The provider publishes a C symbol. Unlike C++ functions it keeps the same
// linker name inside a namespace, so give each inline provider its own entry.
#define Q4_JOIN_IMPL(a, b) a##b
#define Q4_JOIN(a, b) Q4_JOIN_IMPL(a, b)
#define maya_gpu_ops_v1 Q4_JOIN(Q4_CASE_SCOPE, _gpu_ops_v1)
#define maya_sycl_ops_v1 Q4_JOIN(Q4_CASE_SCOPE, _sycl_ops_v1)

// Keep lookup of a private factory unambiguous even with host argument types.
#define make_gpu_dev_ops scoped_gpu_dev_ops
namespace Q4_CASE_SCOPE::q4 {
using namespace ::q4;
std::unique_ptr<q4_dev_ops> scoped_gpu_dev_ops(const gpu_backend_options &);
std::unique_ptr<backend> make_gpu_backend(const model &, const gpu_backend_options &);
}

// Assertions in the kernel harness use ::q4t to avoid local name shadowing.
namespace Q4_CASE_SCOPE::q4t {}
namespace q4t = Q4_CASE_SCOPE::q4t;
