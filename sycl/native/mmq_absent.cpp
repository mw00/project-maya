// sycl/native/mmq_absent.cpp - the half of include/maya/prefill/moe_mmq.hpp and moe_mmq_strata.hpp that a build without
// maya_mmq still has to answer.  A CUDA or HIP build compiles llama.cpp's MMQ prompt kernels (ggml-cuda's mmq.cuh for
// the packs' types, from a patched copy of ggml's sources) into that library, and maya_engine and maya_prefill link
// it.  None of it is ported here.
//
// src/prefill/prefill.cpp answers the calls it makes itself when MAYA_PREFILL_MMQ is not defined ("no MMQ, the FP16
// expert path everywhere"), and this build compiles that block as it is.  The functions below are the rest: every
// query answers no, so the prompt path never plans an MMQ product (glm prefill: "this build has no MMQ kernels - the
// prompt runs token by token").  The layout sums are the ones src/prefill/moe_mmq.cu works out: properties of the
// formats, not of the kernels.
#include "maya/prefill/moe_mmq.hpp"
#include "maya/prefill/moe_mmq_strata.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace {

// the formats' constants (ggml-cuda's common.cuh and mmq.cuh), as src/prefill/moe_mmq.cu reads them
constexpr int QK8_1 = 32;            // the values of one q8_1 block
constexpr int Q8_BLOCK_BYTES = 144;  // one block_q8_1_mmq: 16 B of scales and sums, then 128 int8

int64_t pad512(int64_t n) { return (n + 511) / 512 * 512; }

}  // namespace

namespace maya::prefill::mmq {

// (there are no kernels whose scratch a chunk's leftover VRAM could hold: nothing to lend it to)
void pool_slab(int dev, void *base, size_t bytes) {
    (void) dev;
    (void) base;
    (void) bytes;
}

size_t q8_block_bytes() { return Q8_BLOCK_BYTES; }

void Context::run_glu(const Product &, float, void *) {
    // src/prefill/moe_mmq.cu, for a build without the fused product
    std::fprintf(stderr, "prefill mmq: this build has no fused gate/up product\n");
    std::exit(1);
}

bool glu_supported(int, int64_t) { return false; }

// no product was refused: none was asked for
int launch_errors() { return 0; }

bool to_f16_supported(int) { return false; }
bool to_f16(int, const void *, uint16_t *, int64_t, void *) { return false; }

}  // namespace maya::prefill::mmq

namespace maya::prefill::mmq_strata {

int block_bytes() { return Q8_BLOCK_BYTES; }

int64_t blocks(int64_t rows, int64_t cols) { return rows * pad512(cols) / (4 * QK8_1); }

// the header's answer for a type MMQ does not cover
int ds_halves(int) { return 0; }

bool sm70_check(int, int, int64_t, int, std::string &why) {
    why = "this build has no MMQ prompt kernels (no sm_70 instance to check)";
    return false;
}

}  // namespace maya::prefill::mmq_strata
