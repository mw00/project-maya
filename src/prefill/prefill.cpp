// src/prefill/prefill.cpp - maya::prefill::mmq for a build without the llama.cpp sources.
#include "maya/prefill/moe_mmq.hpp"

#ifndef MAYA_PREFILL_MMQ
// A build without the llama.cpp sources (no MAYA_NATIVE_EXPERTS): no MMQ, the FP16 expert path everywhere.
namespace maya::prefill::mmq {
bool built() { return false; }
bool supported(int) { return false; }
size_t matrix_bytes(int, int64_t, int64_t) { return 0; }
size_t q8_bytes(int64_t, int64_t) { return 0; }
void quantize(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {}
Context::Context() {}
Context::~Context() {}
void Context::run(const Product&, void*) {}
void gather_native(const void*, const void*, size_t, const void*, size_t, void*, void*, void*) {}
void gather_strata_q2(const uint8_t*, void*, void*, void*) {}
void swiglu(const float*, float*, int64_t, int64_t, bool, void*) {}
void iota(int32_t*, int64_t, void*) {}
bool set_whole_tiles(bool) { return false; }
bool whole_tiles() { return false; }
}  // namespace maya::prefill::mmq
#endif
