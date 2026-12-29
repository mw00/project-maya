// SPDX-License-Identifier: MIT
// GPU kernel 0-ULP invariance tests for maya-glimmer (FQ4 W4A8 + W4A4 RHT32 + TMA cleanup).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/fq4.h"
#include "core/qtype.h"
#include "core/w4a4.h"
#include "glimmer_rt.h"

namespace {

static void die(const char* msg, int line) {
  std::fprintf(stderr, "[test_glimmer_gpu] FAIL at line %d: %s\n", line, msg);
  std::exit(1);
}

#define CHECK(cond) do { if (!(cond)) die(#cond, __LINE__); } while (0)
#define CHECK_CUDA(expr) do { \
  cudaError_t _e = (expr); \
  if (_e != cudaSuccess) { \
    std::fprintf(stderr, "[test_glimmer_gpu] CUDA error %d (%s) at line %d\n", \
                 (int)_e, cudaGetErrorString(_e), __LINE__); \
    std::exit(1); \
  } \
} while (0)

static uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

static float rand_sym(uint32_t& s) {
  return (static_cast<float>(xorshift32(s) & 0xFFFFu) / 32767.5f) - 1.0f;
}

// IEEE-754 binary16 encoding for normal/zero values (for uniform Q4_K block headers).
static uint16_t f32_to_f16(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<uint16_t>(sign);
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Build a synthetic uniform Q4_K matrix [rows, cols] (144 bytes per 256-element block).
// Uniform Q4_K means all 8 sub-blocks share the exact same 6-bit (sc, m) pair so FQ4 takes it losslessly.
static std::vector<uint8_t> make_uniform_q4k(uint32_t rows, uint32_t cols, uint32_t seed) {
  CHECK((cols % 256u) == 0u);
  uint32_t nb = cols / 256u;
  std::vector<uint8_t> out(static_cast<size_t>(rows) * nb * 144u, 0u);
  uint32_t rng = seed;
  for (uint32_t r = 0; r < rows; ++r) {
    for (uint32_t b = 0; b < nb; ++b) {
      uint8_t* blk = out.data() + (static_cast<size_t>(r) * nb + b) * 144u;
      float d_val = 0.01f + 0.03f * std::fabs(rand_sym(rng));
      float dmin_val = 0.005f + 0.02f * std::fabs(rand_sym(rng));
      uint16_t hd = f32_to_f16(d_val);
      uint16_t hm = f32_to_f16(dmin_val);
      std::memcpy(blk + 0, &hd, 2);
      std::memcpy(blk + 2, &hm, 2);
      uint8_t sc = static_cast<uint8_t>(1u + (xorshift32(rng) % 15u));
      uint8_t m = static_cast<uint8_t>(1u + (xorshift32(rng) % 15u));
      // Pack identical (sc, m) across all 8 Q4_K sub-blocks (standard GGML Q4_K layout).
      for (int j = 0; j < 4; ++j) {
        blk[4 + j] = static_cast<uint8_t>((sc & 0x3Fu) | ((sc & 0x30u) << 2));
        blk[8 + j] = static_cast<uint8_t>((m & 0x3Fu) | ((m & 0x30u) << 2));
        blk[12 + j] = static_cast<uint8_t>((sc & 0x0Fu) | ((m & 0x0Fu) << 4));
      }
      for (int k = 0; k < 128; ++k) {
        blk[16 + k] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
      }
    }
  }
  return out;
}

static void test_fq4_invariance(cudaStream_t stream) {
  const uint32_t rows = 256;
  const uint32_t cols = 512;
  const uint32_t max_m = 64;

  auto h_q4k_a = make_uniform_q4k(rows, cols, 0x12345678u);
  auto h_q4k_b = make_uniform_q4k(rows, cols, 0x87654321u);

  std::vector<float> h_x(static_cast<size_t>(max_m) * cols);
  uint32_t rng = 0xCAFEBABEu;
  for (auto& v : h_x) v = rand_sym(rng) * 1.5f;

  void* d_q4k_a = nullptr;
  void* d_q4k_b = nullptr;
  CHECK_CUDA(cudaMalloc(&d_q4k_a, h_q4k_a.size()));
  CHECK_CUDA(cudaMalloc(&d_q4k_b, h_q4k_b.size()));
  CHECK_CUDA(cudaMemcpy(d_q4k_a, h_q4k_a.data(), h_q4k_a.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_q4k_b, h_q4k_b.data(), h_q4k_b.size(), cudaMemcpyHostToDevice));

  Fq4Scan* d_scan = nullptr;
  CHECK_CUDA(cudaMalloc(&d_scan, sizeof(Fq4Scan)));
  Fq4Scan init_scan = FQ4_SCAN_INIT;
  CHECK_CUDA(cudaMemcpy(d_scan, &init_scan, sizeof(Fq4Scan), cudaMemcpyHostToDevice));
  CHECK(fq4_scan_q4k(d_q4k_a, rows, cols, d_scan, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  Fq4Scan h_scan{};
  CHECK_CUDA(cudaMemcpy(&h_scan, d_scan, sizeof(Fq4Scan), cudaMemcpyDeviceToHost));
  CHECK(h_scan.uniform == 1);

  uint32_t base = fq4_pack_base(&h_scan, cols);
  uint64_t w_bytes = fq4_mat_bytes(base, rows, cols);
  CHECK(w_bytes > 0);

  Fq4Mat mat_a{nullptr, base}, mat_b{nullptr, base};
  CHECK_CUDA(cudaMalloc(&mat_a.w, w_bytes));
  CHECK_CUDA(cudaMalloc(&mat_b.w, w_bytes));
  CHECK(fq4_repack_q4k(d_q4k_a, rows, cols, &mat_a, stream));
  CHECK(fq4_repack_q4k(d_q4k_b, rows, cols, &mat_b, stream));

  float* d_x = nullptr;
  float* d_y = nullptr;
  float* d_y2 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y, static_cast<size_t>(max_m) * rows * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y2, static_cast<size_t>(max_m) * rows * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

  Fq4Act act{};
  act.cols = cols;
  act.cap_rows = max_m;
  CHECK_CUDA(cudaMalloc(&act.q, static_cast<size_t>(max_m) * cols * sizeof(int8_t)));
  CHECK_CUDA(cudaMalloc(&act.sx, static_cast<size_t>(max_m) * (cols / FQ4_ACT_GROUP) * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&act.xsum, static_cast<size_t>(max_m) * (cols / FQ4_GROUP) * sizeof(float)));

  // Reference: M = 1 row by row
  std::vector<float> ref_a(static_cast<size_t>(max_m) * rows);
  std::vector<float> ref_b(static_cast<size_t>(max_m) * rows);
  for (uint32_t t = 0; t < max_m; ++t) {
    CHECK(fq4_quant_x(d_x + static_cast<size_t>(t) * cols, cols, 1u, cols, &act, stream));
    CHECK(fq4_mat(&mat_a, rows, cols, &act, 1u, d_y, rows, stream));
    CHECK(fq4_mat(&mat_b, rows, cols, &act, 1u, d_y2, rows, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(ref_a.data() + static_cast<size_t>(t) * rows, d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_b.data() + static_cast<size_t>(t) * rows, d_y2, rows * sizeof(float), cudaMemcpyDeviceToHost));
  }
  // Sanity: outputs must be finite and non-zero
  double sum_abs = 0.0;
  for (float v : ref_a) {
    CHECK(std::isfinite(v));
    sum_abs += std::fabs(v);
  }
  CHECK(sum_abs > 1.0);

  // Batch invariance across M = 4, 16, 33, 64 (single + multi)
  const uint32_t shapes[] = {4u, 16u, 33u, 64u};
  std::vector<float> got_a(static_cast<size_t>(max_m) * rows);
  std::vector<float> got_b(static_cast<size_t>(max_m) * rows);
  for (uint32_t m : shapes) {
    CHECK(fq4_quant_x(d_x, cols, m, cols, &act, stream));
    CHECK(fq4_mat(&mat_a, rows, cols, &act, m, d_y, rows, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(got_a.data(), d_y, static_cast<size_t>(m) * rows * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(got_a.data(), ref_a.data(), static_cast<size_t>(m) * rows * sizeof(float)) == 0);

    Fq4Out outs[2] = {
      {&mat_a, rows, d_y, rows},
      {&mat_b, rows, d_y2, rows},
    };
    CHECK(fq4_mat_multi(outs, 2u, cols, &act, m, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(got_a.data(), d_y, static_cast<size_t>(m) * rows * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_b.data(), d_y2, static_cast<size_t>(m) * rows * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(got_a.data(), ref_a.data(), static_cast<size_t>(m) * rows * sizeof(float)) == 0);
    CHECK(std::memcmp(got_b.data(), ref_b.data(), static_cast<size_t>(m) * rows * sizeof(float)) == 0);
  }

  cudaFree(act.q);
  cudaFree(act.sx);
  cudaFree(act.xsum);
  cudaFree(d_x);
  cudaFree(d_y);
  cudaFree(d_y2);
  cudaFree(mat_a.w);
  cudaFree(mat_b.w);
  cudaFree(d_scan);
  cudaFree(d_q4k_a);
  cudaFree(d_q4k_b);
  std::printf("[test_glimmer_gpu] fq4 W4A8 0-ULP invariance M=1..64 (single + multi): ok\n");
}

static void test_w4a4_invariance(cudaStream_t stream) {
  const uint32_t rows = 256;
  const uint32_t cols = 512;
  const uint32_t max_m = 64;

  auto h_q4k_g = make_uniform_q4k(rows, cols, 0x11223344u);
  auto h_q4k_u = make_uniform_q4k(rows, cols, 0x55667788u);

  std::vector<float> h_x(static_cast<size_t>(max_m) * cols);
  uint32_t rng = 0xDEADBEEFu;
  for (auto& v : h_x) v = rand_sym(rng) * 1.25f;

  CHECK(w4a4_takes(QTYPE_Q4_K, rows, cols));
  uint64_t w_bytes = w4a4_mat_bytes(rows, cols);
  CHECK(w_bytes > 0);

  void *d_src_g = nullptr, *d_src_u = nullptr, *d_wg = nullptr, *d_wu = nullptr;
  CHECK_CUDA(cudaMalloc(&d_src_g, h_q4k_g.size()));
  CHECK_CUDA(cudaMalloc(&d_src_u, h_q4k_u.size()));
  CHECK_CUDA(cudaMalloc(&d_wg, w_bytes));
  CHECK_CUDA(cudaMalloc(&d_wu, w_bytes));
  CHECK_CUDA(cudaMemcpy(d_src_g, h_q4k_g.data(), h_q4k_g.size(), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_src_u, h_q4k_u.data(), h_q4k_u.size(), cudaMemcpyHostToDevice));
  CHECK(w4a4_repack(QTYPE_Q4_K, d_src_g, rows, cols, d_wg, stream));
  CHECK(w4a4_repack(QTYPE_Q4_K, d_src_u, rows, cols, d_wu, stream));

  float *d_x = nullptr, *d_yg = nullptr, *d_yu = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_yg, static_cast<size_t>(max_m) * rows * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_yu, static_cast<size_t>(max_m) * rows * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

  W4a4Act act_in{}, act_ref{}, act_fused{};
  act_in.cols = cols;
  act_in.cap_rows = max_m;
  CHECK_CUDA(cudaMalloc(&act_in.q, w4a4_act_q_bytes(max_m, cols)));
  CHECK_CUDA(cudaMalloc(&act_in.sx, w4a4_act_sx_bytes(max_m, cols)));

  act_ref.cols = rows;
  act_ref.cap_rows = max_m;
  CHECK_CUDA(cudaMalloc(&act_ref.q, w4a4_act_q_bytes(max_m, rows)));
  CHECK_CUDA(cudaMalloc(&act_ref.sx, w4a4_act_sx_bytes(max_m, rows)));

  act_fused.cols = rows;
  act_fused.cap_rows = max_m;
  CHECK_CUDA(cudaMalloc(&act_fused.q, w4a4_act_q_bytes(max_m, rows)));
  CHECK_CUDA(cudaMalloc(&act_fused.sx, w4a4_act_sx_bytes(max_m, rows)));

  std::vector<float> ref_g(static_cast<size_t>(max_m) * rows);
  for (uint32_t t = 0; t < max_m; ++t) {
    CHECK(w4a4_quant_x(d_x + static_cast<size_t>(t) * cols, cols, 1u, cols, &act_in, stream));
    CHECK(w4a4_mat(d_wg, rows, cols, &act_in, 1u, d_yg, rows, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaMemcpy(ref_g.data() + static_cast<size_t>(t) * rows, d_yg, rows * sizeof(float), cudaMemcpyDeviceToHost));
  }
  double sum_abs = 0.0;
  for (float v : ref_g) {
    CHECK(std::isfinite(v));
    sum_abs += std::fabs(v);
  }
  CHECK(sum_abs > 1.0);

  const uint32_t shapes[] = {4u, 16u, 33u, 64u};
  std::vector<float> got_g(static_cast<size_t>(max_m) * rows);
  for (uint32_t m : shapes) {
    CHECK(w4a4_quant_x(d_x, cols, m, cols, &act_in, stream));
    CHECK(w4a4_mat(d_wg, rows, cols, &act_in, m, d_yg, rows, stream));
    CHECK(w4a4_mat(d_wu, rows, cols, &act_in, m, d_yu, rows, stream));
    CHECK(w4a4_swiglu_quant(d_yg, d_yu, m, rows, nullptr, &act_ref, stream));
    CHECK(w4a4_gate_up_swiglu(d_wg, d_wu, rows, cols, &act_in, m, &act_fused, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    CHECK_CUDA(cudaMemcpy(got_g.data(), d_yg, static_cast<size_t>(m) * rows * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(got_g.data(), ref_g.data(), static_cast<size_t>(m) * rows * sizeof(float)) == 0);

    std::vector<uint8_t> hq1(w4a4_act_q_bytes(m, rows)), hq2(w4a4_act_q_bytes(m, rows));
    std::vector<float> hs1(m * (rows / W4A4_GROUP)), hs2(m * (rows / W4A4_GROUP));
    CHECK_CUDA(cudaMemcpy(hq1.data(), act_ref.q, hq1.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hq2.data(), act_fused.q, hq2.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs1.data(), act_ref.sx, hs1.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hs2.data(), act_fused.sx, hs2.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hq1.data(), hq2.data(), hq1.size()) == 0);
    CHECK(std::memcmp(hs1.data(), hs2.data(), hs1.size() * sizeof(float)) == 0);
  }

  cudaFree(act_in.q);
  cudaFree(act_in.sx);
  cudaFree(act_ref.q);
  cudaFree(act_ref.sx);
  cudaFree(act_fused.q);
  cudaFree(act_fused.sx);
  cudaFree(d_x);
  cudaFree(d_yg);
  cudaFree(d_yu);
  cudaFree(d_wg);
  cudaFree(d_wu);
  cudaFree(d_src_g);
  cudaFree(d_src_u);
  std::printf("[test_glimmer_gpu] w4a4 RHT32 0-ULP invariance M=1..64 (mat + fused gate_up_swiglu): ok\n");
}

}  // namespace

int main() {
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  CHECK(dev_count > 0);
  CHECK_CUDA(cudaSetDevice(0));

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  test_fq4_invariance(stream);
  test_w4a4_invariance(stream);

#if defined(GLIMMER_HAVE_SM120A)
  gl_fq4_tma_cleanup();
#endif
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUDA(cudaGetLastError());

  std::printf("[test_glimmer_gpu] ALL PASSED\n");
  return 0;
}
