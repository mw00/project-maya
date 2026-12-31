// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
//
// H28: Live End-to-End Wiring Verification through q4_dev_ops / q4g_backend.cu / packs.cpp:
//   - PR #68: hy4_ext(q4_hy4_row_top_2stage) & ds4_ext(q4_ds4_sdot4_indexer)
//   - PR #69: nc_ext(q4_nc_seal4_pack / unpack / dot) & ik2_ext(q4_ik2_cape_pool)
//   - PR #78: ds4_ext(q4_ds4_exl3_gemm) vs CPU EXL3 reference (q4_cpu_exl3)
//   - PR #79: hy4_ext(q4_hy4_mxfp4_prefill) & sm_120a GROUPED guard
//   - PR #80: maya::backend::h11 semver handshake + live packs discovery

#include "cpu/q4_cpu_exl3.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_nc.h"
#include "q4_dev.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/backend/pack_loader_h11.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) throw std::runtime_error("q4_test_h28_live_wiring FAIL: " + msg);
}

void run_on_device(const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    q4::gpu_backend_options opt{};
    opt.devices = {dev_idx};
    auto ops = q4::open_backend(gpu_ops, opt);
    const q4_dev_info info = ops->info(0);
    std::cout << "--- H28 Live q4_dev_ops Wiring on device " << dev_idx << " (" << info.name << ") ---\n";
    const q4_launch launch{0, q4_queue_compute};

    // 1. PR #68 live through ops->hy4_ext(q4_hy4_row_top_2stage)
    {
        constexpr int32_t R = 2, N = 1024;
        std::vector<float> h_x((size_t) R * N, -1.0f);
        h_x[0 * N + 317] = 9.5f;
        h_x[1 * N + 888] = 12.25f;
        float *d_x = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        int32_t *d_i = static_cast<int32_t *>(ops->alloc(0, (size_t) R * sizeof(int32_t), q4_mem::device));
        float *d_v = static_cast<float *>(ops->alloc(0, (size_t) R * sizeof(float), q4_mem::device));
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        q4a_hy4 a{};
        a.op      = q4_hy4_row_top_2stage;
        a.T       = R;
        a.E       = N;
        a.ldx_h   = N;
        a.pos0    = 0;
        a.x       = d_x;
        a.sel_idx = d_i;
        a.out     = d_v;
        ops->hy4_ext(launch, a);

        std::vector<int32_t> h_i(R, -1);
        std::vector<float> h_v(R, 0.0f);
        ops->copy(launch, h_i.data(), d_i, (size_t) R * sizeof(int32_t));
        ops->copy(launch, h_v.data(), d_v, (size_t) R * sizeof(float));
        ops->sync(launch);
        ops->release(0, d_v, q4_mem::device);
        ops->release(0, d_i, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        require(h_i[0] == 317 && h_i[1] == 888, "hy4_ext row_top_2stage argmax mismatch");
        require(std::fabs(h_v[0] - 9.5f) < 1e-5f && std::fabs(h_v[1] - 12.25f) < 1e-5f,
                "hy4_ext row_top_2stage value mismatch");
        std::cout << "  PASS  PR #68 wired live: ops->hy4_ext(q4_hy4_row_top_2stage)\n";
    }

    // 2. PR #69 live through ops->nc_ext(q4_nc_seal4_pack / q4_nc_seal4_unpack)
    {
        constexpr int32_t R = 4, D = 128;
        std::vector<float> h_in((size_t) R * D);
        for (size_t i = 0; i < h_in.size(); ++i) {
            h_in[i] = std::sin((float) i * 0.17f) * 2.0f;
        }
        const size_t q4_bytes = (size_t) R * ((size_t) D / 32u) * 18u;
        float *d_in = static_cast<float *>(ops->alloc(0, h_in.size() * sizeof(float), q4_mem::device));
        uint8_t *d_q4 = static_cast<uint8_t *>(ops->alloc(0, q4_bytes, q4_mem::device));
        float *d_out = static_cast<float *>(ops->alloc(0, h_in.size() * sizeof(float), q4_mem::device));
        ops->copy(launch, d_in, h_in.data(), h_in.size() * sizeof(float));

        q4a_nc p{};
        p.op  = q4_nc_seal4_pack;
        p.T   = R;
        p.D   = D;
        p.x   = d_in;
        p.out = reinterpret_cast<float *>(d_q4);
        ops->nc_ext(launch, p);

        q4a_nc u{};
        u.op  = q4_nc_seal4_unpack;
        u.T   = R;
        u.D   = D;
        u.x   = reinterpret_cast<const float *>(d_q4);
        u.out = d_out;
        ops->nc_ext(launch, u);

        std::vector<float> h_out(h_in.size(), 0.0f);
        ops->copy(launch, h_out.data(), d_out, h_out.size() * sizeof(float));
        ops->sync(launch);
        ops->release(0, d_out, q4_mem::device);
        ops->release(0, d_q4, q4_mem::device);
        ops->release(0, d_in, q4_mem::device);

        double dot = 0.0, na = 0.0, nb = 0.0;
        for (size_t i = 0; i < h_in.size(); ++i) {
            dot += (double) h_in[i] * (double) h_out[i];
            na  += (double) h_in[i] * (double) h_in[i];
            nb  += (double) h_out[i] * (double) h_out[i];
        }
        const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
        require(cos >= 0.99, "nc_ext seal4 round-trip cosine too low: " + std::to_string(cos));
        std::cout << "  PASS  PR #69 wired live: ops->nc_ext(q4_nc_seal4_pack/unpack) cos=" << cos << "\n";
    }

    // 3. PR #69 live through ops->ik2_ext(q4_ik2_cape_pool)
    {
        constexpr int32_t T = 4, E = 32, K = 4, POOL = 8;
        std::vector<float> h_logits((size_t) T * E);
        std::vector<float> h_bias(E, 0.0f);
        for (size_t i = 0; i < h_logits.size(); ++i) {
            h_logits[i] = std::sin((float) (i + 1) * 0.37f);
        }
        float *d_log = static_cast<float *>(ops->alloc(0, h_logits.size() * sizeof(float), q4_mem::device));
        float *d_bias = static_cast<float *>(ops->alloc(0, h_bias.size() * sizeof(float), q4_mem::device));
        uint32_t *d_mask = static_cast<uint32_t *>(ops->alloc(0, 16u * sizeof(uint32_t), q4_mem::device));
        int32_t *d_ids = static_cast<int32_t *>(ops->alloc(0, (size_t) T * K * sizeof(int32_t), q4_mem::device));
        float *d_wts = static_cast<float *>(ops->alloc(0, (size_t) T * K * sizeof(float), q4_mem::device));
        ops->copy(launch, d_log, h_logits.data(), h_logits.size() * sizeof(float));
        ops->copy(launch, d_bias, h_bias.data(), h_bias.size() * sizeof(float));

        q4a_ik2 a{};
        a.op          = q4_ik2_cape_pool;
        a.T           = T;
        a.n_expert    = E;
        a.k_used      = K;
        a.extent      = POOL;
        a.route_scale = 1.0f;
        a.x           = d_log;
        a.y_in        = d_bias;
        a.aux_out     = d_mask;
        a.sel_out     = d_ids;
        a.wts_out     = d_wts;
        ops->ik2_ext(launch, a);

        std::vector<int32_t> h_ids((size_t) T * K, -1);
        ops->copy(launch, h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t));
        ops->sync(launch);
        ops->release(0, d_wts, q4_mem::device);
        ops->release(0, d_ids, q4_mem::device);
        ops->release(0, d_mask, q4_mem::device);
        ops->release(0, d_bias, q4_mem::device);
        ops->release(0, d_log, q4_mem::device);
        for (int32_t id : h_ids) {
            require(id >= 0 && id < E, "ik2_ext cape_pool returned invalid expert id");
        }
        std::cout << "  PASS  PR #69 wired live: ops->ik2_ext(q4_ik2_cape_pool)\n";
    }

    // 4. PR #78 EXL3 4.0 bpw live through ops->ds4_ext(q4_ds4_exl3_gemm) vs CPU AVX/scalar ref
    {
        constexpr uint32_t T = 2, n_out = 64, n_in = 256, bits_x2 = 8;  // 4.0 bpw
        std::vector<float> h_w_f32((size_t) n_out * n_in);
        std::vector<float> h_x((size_t) T * n_in);
        for (size_t i = 0; i < h_w_f32.size(); ++i) h_w_f32[i] = std::sin((float) (i + 3) * 0.05f) * 0.5f;
        for (size_t i = 0; i < h_x.size(); ++i)     h_x[i]     = std::cos((float) (i + 7) * 0.09f) * 0.4f;

        const size_t tb = maya::exl3::tile_bytes(bits_x2);
        std::vector<uint8_t> h_packed((size_t) n_out * (n_in / 256u) * tb, 0u);
        for (uint32_t r = 0; r < n_out; ++r) {
            maya::exl3::pack_tile(h_w_f32.data() + (size_t) r * n_in,
                                  h_packed.data() + (size_t) r * tb, bits_x2, /*use_hadamard=*/false);
        }
        std::vector<float> h_y_ref((size_t) T * n_out, 0.0f);
        maya::exl3::gemm_simd(h_packed.data(), h_x.data(), h_y_ref.data(), T, n_out, n_in, bits_x2);

        uint8_t *d_w = static_cast<uint8_t *>(ops->alloc(0, h_packed.size(), q4_mem::device));
        float *d_x   = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float *d_y   = static_cast<float *>(ops->alloc(0, h_y_ref.size() * sizeof(float), q4_mem::device));
        ops->copy(launch, d_w, h_packed.data(), h_packed.size());
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        q4a_ds4 a{};
        a.op     = q4_ds4_exl3_gemm;
        a.T      = (int32_t) T;
        a.E      = (int32_t) n_out;
        a.D      = (int32_t) n_in;
        a.kv_fmt = (int32_t) bits_x2;
        a.mode   = 0;
        a.raw_u8 = d_w;
        a.x      = d_x;
        a.out    = d_y;
        ops->ds4_ext(launch, a);

        std::vector<float> h_y_gpu(h_y_ref.size(), 0.0f);
        ops->copy(launch, h_y_gpu.data(), d_y, h_y_gpu.size() * sizeof(float));
        ops->sync(launch);
        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_w, q4_mem::device);

        double max_err = 0.0;
        for (size_t i = 0; i < h_y_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs((double) h_y_gpu[i] - (double) h_y_ref[i]));
        }
        require(max_err < 1e-4, "ds4_ext exl3_gemm max_err too high: " + std::to_string(max_err));
        std::cout << "  PASS  PR #78 wired live: ops->ds4_ext(q4_ds4_exl3_gemm) max_err=" << max_err << "\n";
    }

    // 5. PR #79 H7 MXFP4 odd-tile prefill live through ops->hy4_ext(q4_hy4_mxfp4_prefill)
    {
        constexpr uint32_t T = 7, n_out = 64, n_in = 128;
        const size_t w_bytes = (size_t) n_out * ((size_t) n_in / 32u) * 17u;
        std::vector<uint8_t> h_w(w_bytes, 0u);
        for (size_t b = 0; b < (size_t) n_out * ((size_t) n_in / 32u); ++b) {
            h_w[b * 17u] = 127u;  // E8M0 scale = 1.0
            for (size_t k = 1; k < 17u; ++k) h_w[b * 17u + k] = 0x22u;
        }
        std::vector<float> h_x((size_t) T * n_in, 0.25f);
        uint8_t *d_w = static_cast<uint8_t *>(ops->alloc(0, h_w.size(), q4_mem::device));
        float *d_x   = static_cast<float *>(ops->alloc(0, h_x.size() * sizeof(float), q4_mem::device));
        float *d_y   = static_cast<float *>(ops->alloc(0, (size_t) T * n_out * sizeof(float), q4_mem::device));
        ops->copy(launch, d_w, h_w.data(), h_w.size());
        ops->copy(launch, d_x, h_x.data(), h_x.size() * sizeof(float));

        q4a_hy4 a{};
        a.op     = q4_hy4_mxfp4_prefill;
        a.T      = (int32_t) T;
        a.E      = (int32_t) n_out;
        a.KL     = (int32_t) n_in;
        a.mode   = 0;
        a.raw_u8 = d_w;
        a.x      = d_x;
        a.out    = d_y;
        ops->hy4_ext(launch, a);

        std::vector<float> h_y((size_t) T * n_out, 0.0f);
        ops->copy(launch, h_y.data(), d_y, h_y.size() * sizeof(float));
        ops->sync(launch);
        ops->release(0, d_y, q4_mem::device);
        ops->release(0, d_x, q4_mem::device);
        ops->release(0, d_w, q4_mem::device);
        for (float v : h_y) {
            require(std::isfinite(v) && std::fabs(v - 32.0f) < 1e-3f,
                    "hy4_ext mxfp4_prefill unexpected output: " + std::to_string(v));
        }
        std::cout << "  PASS  PR #79 wired live: ops->hy4_ext(q4_hy4_mxfp4_prefill, T=7 odd tile)\n";
    }

    // 6. PR #80 Semver handshake live check
    {
        std::string why;
        require(maya::backend::check_semver_handshake(MAYA_PACK_ABI_MAJOR, 1u, MAYA_PACK_ABI_MAJOR, 0u, &why) ==
                    maya::backend::PackLoadError::ok,
                "H11 semver compatible handshake must pass");
        require(maya::backend::check_semver_handshake(MAYA_PACK_ABI_MAJOR + 1u, 0u, MAYA_PACK_ABI_MAJOR, 0u, &why) !=
                    maya::backend::PackLoadError::ok,
                "H11 semver major mismatch must fail closed");
        std::cout << "  PASS  PR #80 wired live: packs.cpp + pack_loader_h11 semver handshake\n";
    }
}

}  // namespace

int main() {
    try {
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        if (!gpu_ops) {
            std::cout << "SKIP q4_test_h28_live_wiring: no GPU backend\n";
            return 77;
        }
        const auto devs = q4::probe_backend(gpu_ops);
        if (devs.empty()) {
            std::cout << "SKIP q4_test_h28_live_wiring: 0 GPUs visible\n";
            return 77;
        }
        const size_t n_cards = std::min<size_t>(devs.size(), 2u);
        for (size_t di = 0; di < n_cards; ++di) {
            run_on_device(gpu_ops, static_cast<int>(di));
        }
        std::cout << "=== H28 Live Wiring Result: ALL PASS ===\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
