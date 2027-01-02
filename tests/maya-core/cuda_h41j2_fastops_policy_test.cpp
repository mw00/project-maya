// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// H41j2 live GPU + shared-core test:
//   - All 7 compiled q4g_backend.cu Track 3A/3B fast ops wired through q4_dev_ops:
//       1) q4_ds4_sdot4_indexer
//       2) q4_ds4_mxfp4_down_r2
//       3) q4_hy4_mla_prompt_f16
//       4) q4_hy4_row_top_2stage
//       5) q4_nc_seal4_pack / unpack / dot
//       6) q4_nc_q8_float_gemv
//       7) q4_ik2_cape_pool & q4_ik2_case_skip
//   - ds4_v1243_policy (#2199 ParLookupGate, #2108 chunk cap, #2137 tier hysteresis)
//   - Same-vendor APU helper planner
//   - Reversible HY4_LEND idle prompt-arena lending (#1432)
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_hy4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_nc.h"
#include "q4_dev.h"
#include "q4_quant.h"
#include "src/backend/client.h"
#include "src/exec/ds4_v1243_policy.h"
#include "src/exec/fast_ops_policy.h"
#include "src/exec/nc_ik2_v1243_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const char *msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fail;
    }
}

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int32_t  e = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = (u >> 13) & 0x3FFu;
    if (e <= 0) return static_cast<uint16_t>(s);
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | m);
}

void test_policies_apu_and_hy4_lend() {
    using namespace maya::exec;

    // 1. DS4 #2199 ParLookupGate
    maya::ds4::ParLookupGate gate;
    const float conf[3] = {0.9f, 0.9f, 0.9f};
    double q_ds[3]{};
    maya::ds4::ParLookupGate::conf_chain(conf, 3, q_ds);
    check(std::fabs(q_ds[2] - 0.729) < 1e-6, "ParLookupGate conf_chain exact");
    gate.observe(16, 4, 4);
    std::vector<double> out_q;
    const int ext = gate.extend(q_ds, 3, 6, 16, 0.30, out_q);
    check(ext > 3 && static_cast<int>(out_q.size()) == ext, "ParLookupGate extends when bucket rate high");

    // 2. DS4 #2108 prompt chunk cap & #2137 tier hysteresis
    const uint32_t cap = ds4_prompt_chunk_cap(1024u, 2ULL << 30, 4ULL << 20, 1ULL << 30, 32u);
    check(cap == 256u, "#2108 ds4_prompt_chunk_cap clamps 1024 -> 256 under 1 GiB usable headroom");
    const uint32_t cap_min = ds4_prompt_chunk_cap(1024u, 512ULL << 20, 4ULL << 20, 1ULL << 30, 32u);
    check(cap_min == 32u, "#2108 ds4_prompt_chunk_cap honors min_chunk floor");

    // Hysteresis: layer=512 MiB, reserve=512 MiB, hysteresis=128 MiB -> keep resident at 1050 MiB,
    // stay streamed at 1050 MiB (needs 1152 MiB to promote back!).
    check(!ds4_should_stream_layer(512ULL << 20, 1050ULL << 20, 512ULL << 20, false, 128ULL << 20),
          "#2137 resident layer stays resident above layer+reserve");
    check(ds4_should_stream_layer(512ULL << 20, 1050ULL << 20, 512ULL << 20, true, 128ULL << 20),
          "#2137 streamed layer stays streamed within hysteresis band");
    check(!ds4_should_stream_layer(512ULL << 20, 1200ULL << 20, 512ULL << 20, true, 128ULL << 20),
          "#2137 streamed layer promotes back once hysteresis headroom is met");

    // 3. Same-vendor APU helper planner
    check(detect_gpu_vendor("AMD Radeon RX 7900 XTX") == GpuVendor::amd, "detect AMD vendor");
    check(detect_gpu_vendor("Intel(R) Arc(TM) B580") == GpuVendor::intel, "detect Intel vendor");
    check(detect_gpu_vendor("NVIDIA GeForce RTX 3090") == GpuVendor::nvidia, "detect NVIDIA vendor");

    ApuDeviceDesc amd_dgpu{0, GpuVendor::amd, false, 24ULL << 30, 20ULL << 30};
    ApuDeviceDesc intel_igpu{1, GpuVendor::intel, true, 16ULL << 30, 12ULL << 30};
    ApuDeviceDesc amd_apu{2, GpuVendor::amd, true, 32ULL << 30, 24ULL << 30};
    const auto cross_only = plan_same_vendor_apu_helper(amd_dgpu, {intel_igpu}, 64ULL << 30, 1ULL << 30);
    check(!cross_only.eligible, "same-vendor APU helper rejects cross-vendor iGPU");
    const auto matched = plan_same_vendor_apu_helper(amd_dgpu, {intel_igpu, amd_apu}, 64ULL << 30, 1ULL << 30);
    check(matched.eligible && matched.helper_index == 2 && matched.budget_bytes == (23ULL << 30),
          "same-vendor APU helper picks AMD APU capped by free VRAM & half host RAM");

    // 4. Reversible HY4_LEND idle prompt-arena lending (#1432)
    PromptArenaLender lender(512ULL << 20, true);
    check(lender.check().empty(), "HY4_LEND initial invariants clean");
    const uint64_t g1 = lender.lend_for_decode(256ULL << 20);
    check(g1 == (256ULL << 20) && lender.lent_bytes() == (256ULL << 20), "HY4_LEND grants decode lend");
    const uint64_t g2 = lender.lend_for_decode(400ULL << 20);
    check(g2 == (256ULL << 20) && lender.lent_bytes() == (512ULL << 20), "HY4_LEND clamps at arena_bytes");
    const uint64_t r1 = lender.reclaim_for_prefill();
    check(r1 == (512ULL << 20) && lender.lent_bytes() == 0u && lender.generation() == 3u,
          "HY4_LEND reclaims 100% cleanly before prefill and bumps generation");
    check(lender.check().empty(), "HY4_LEND post-reclaim invariants clean");
}

void test_gpu_fast_ops(q4_dev_ops &ops, int dev, const q4_launch &launch) {
    // 1. q4_nc_seal4_pack / unpack / dot
    {
        const int32_t T = 4, D = 64;
        std::vector<float> h_src(static_cast<size_t>(T) * D);
        for (size_t i = 0; i < h_src.size(); ++i) {
            h_src[i] = static_cast<float>((static_cast<int>(i % 15) - 7)) * 0.25f;
        }
        const size_t q4_row_b = static_cast<size_t>(D / 32) * 18u;
        float   *d_src = static_cast<float *>(ops.alloc(dev, h_src.size() * sizeof(float), q4_mem::device));
        uint8_t *d_q4  = static_cast<uint8_t *>(ops.alloc(dev, static_cast<size_t>(T) * q4_row_b, q4_mem::device));
        float   *d_dec = static_cast<float *>(ops.alloc(dev, h_src.size() * sizeof(float), q4_mem::device));
        float   *d_sc  = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * sizeof(float), q4_mem::device));
        ops.copy(launch, d_src, h_src.data(), h_src.size() * sizeof(float));

        q4a_nc pk{};
        pk.op = q4_nc_seal4_pack; pk.T = T; pk.D = D; pk.x = d_src; pk.out = reinterpret_cast<float *>(d_q4);
        ops.nc_ext(launch, pk);

        q4a_nc up{};
        up.op = q4_nc_seal4_unpack; up.T = T; up.D = D; up.x = reinterpret_cast<const float *>(d_q4); up.out = d_dec;
        ops.nc_ext(launch, up);

        q4a_nc dt{};
        dt.op = q4_nc_seal4_dot; dt.kv_cap = T; dt.D = D; dt.attn_scale = 1.0f;
        dt.x = d_src; dt.x2 = reinterpret_cast<const float *>(d_q4); dt.scores = d_sc;
        ops.nc_ext(launch, dt);

        std::vector<float> h_dec(h_src.size()), h_sc(T);
        ops.copy(launch, h_dec.data(), d_dec, h_dec.size() * sizeof(float));
        ops.copy(launch, h_sc.data(), d_sc, h_sc.size() * sizeof(float));
        ops.sync(launch);

        float max_err = 0.0f;
        for (size_t i = 0; i < h_src.size(); ++i) max_err = std::max(max_err, std::fabs(h_dec[i] - h_src[i]));
        float ref_dot0 = 0.0f;
        for (int c = 0; c < D; ++c) ref_dot0 += h_src[c] * h_dec[c];
        check(max_err < 0.35f, "q4_nc_seal4 pack/unpack round-trip accurate");
        check(std::fabs(h_sc[0] - ref_dot0) < 1e-2f, "q4_nc_seal4_dot matches unpacked dot product");

        ops.release(dev, d_src, q4_mem::device);
        ops.release(dev, d_q4, q4_mem::device);
        ops.release(dev, d_dec, q4_mem::device);
        ops.release(dev, d_sc, q4_mem::device);
    }

    // 2. q4_nc_q8_float_gemv (T=2, n_out=16, n_in=64, Q8_0)
    {
        const int32_t T = 2, N = 16, K = 64;
        const size_t rb = q4::row_bytes(q4::T_Q8_0, K);
        std::vector<uint8_t> hw(static_cast<size_t>(N) * rb, 0u);
        const uint16_t one_f16 = f32_to_f16(1.0f);
        for (int n = 0; n < N; ++n) {
            for (int blk = 0; blk < K / 32; ++blk) {
                uint8_t *bp = hw.data() + static_cast<size_t>(n) * rb + static_cast<size_t>(blk) * 34u;
                std::memcpy(bp, &one_f16, 2u);
                for (int j = 0; j < 32; ++j) bp[2 + j] = static_cast<uint8_t>(static_cast<int8_t>((n + 1) <= 8 ? (n + 1) : 1));
            }
        }
        std::vector<float> hx(static_cast<size_t>(T) * K, 0.5f);
        uint8_t *dw = static_cast<uint8_t *>(ops.alloc(dev, hw.size(), q4_mem::device));
        float   *dx = static_cast<float *>(ops.alloc(dev, hx.size() * sizeof(float), q4_mem::device));
        float   *dy = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * N * sizeof(float), q4_mem::device));
        ops.copy(launch, dw, hw.data(), hw.size());
        ops.copy(launch, dx, hx.data(), hx.size() * sizeof(float));

        q4a_nc ga{};
        ga.op = q4_nc_q8_float_gemv; ga.T = T; ga.E = N; ga.D = K;
        ga.w = reinterpret_cast<const float *>(dw); ga.x = dx; ga.out = dy;
        ops.nc_ext(launch, ga);

        std::vector<float> hy(static_cast<size_t>(T) * N);
        ops.copy(launch, hy.data(), dy, hy.size() * sizeof(float));
        ops.sync(launch);

        // Row 0 has weight=1 everywhere, x=0.5 everywhere -> dot = 64 * 0.5 = 32.0
        check(std::fabs(hy[0] - 32.0f) < 1e-3f && std::fabs(hy[1] - 64.0f) < 1e-3f,
              "q4_nc_q8_float_gemv matches exact Q8_0 dot product");

        ops.release(dev, dw, q4_mem::device);
        ops.release(dev, dx, q4_mem::device);
        ops.release(dev, dy, q4_mem::device);
    }

    // 3. q4_ik2_cape_pool & q4_ik2_case_skip
    {
        const int32_t T = 16, E = 32, K = 4, pool = 8;
        std::vector<float> hlog(static_cast<size_t>(T) * E);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < E; ++e) hlog[t * E + e] = static_cast<float>(e) * 0.1f + (e == 29 ? 5.0f : 0.0f);
        }
        std::vector<float> hbias(E, 0.0f);
        float    *dlog  = static_cast<float *>(ops.alloc(dev, hlog.size() * sizeof(float), q4_mem::device));
        float    *dbias = static_cast<float *>(ops.alloc(dev, hbias.size() * sizeof(float), q4_mem::device));
        uint32_t *dmask = static_cast<uint32_t *>(ops.alloc(dev, 4u * sizeof(uint32_t), q4_mem::device));
        int32_t  *dsel  = static_cast<int32_t *>(ops.alloc(dev, static_cast<size_t>(T) * K * sizeof(int32_t), q4_mem::device));
        float    *dwts  = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * K * sizeof(float), q4_mem::device));
        ops.copy(launch, dlog, hlog.data(), hlog.size() * sizeof(float));
        ops.copy(launch, dbias, hbias.data(), hbias.size() * sizeof(float));

        q4a_ik2 cp{};
        cp.op = q4_ik2_cape_pool; cp.T = T; cp.n_expert = E; cp.k_used = K; cp.extent = pool;
        cp.route_scale = 1.0f; cp.x = dlog; cp.y_in = dbias;
        cp.aux_out = reinterpret_cast<float *>(dmask); cp.sel_out = dsel; cp.wts_out = dwts;
        ops.ik2_ext(launch, cp);

        q4a_ik2 cs{};
        cs.op = q4_ik2_case_skip; cs.T = 1; cs.n_expert = E; cs.k_used = K; cs.mode = 1;
        cs.route_scale = 1.0f; cs.x = dlog; cs.y_in = dbias; cs.w = dlog;
        cs.aux_out = reinterpret_cast<float *>(dmask); cs.sel_out = dsel; cs.wts_out = dwts;
        ops.ik2_ext(launch, cs);

        q4a_ik2 pm{};
        pm.op = q4_ik2_profimoe; pm.T = 1; pm.n_expert = E; pm.k_used = 8; pm.mode = 2;
        pm.route_scale = 1.0f; pm.x = dlog; pm.y_in = dbias; pm.w = nullptr;
        pm.aux_out = reinterpret_cast<float *>(dmask); pm.sel_out = dsel; pm.wts_out = dwts;
        ops.ik2_ext(launch, pm);

        std::vector<int32_t> hsel(8);
        std::vector<float> hwts(8);
        ops.copy(launch, hsel.data(), dsel, 8 * sizeof(int32_t));
        ops.copy(launch, hwts.data(), dwts, 8 * sizeof(float));
        ops.sync(launch);

        bool found29 = false;
        int  zero_cnt = 0;
        for (int k = 0; k < 8; ++k) {
            if (hsel[k] == 29) found29 = true;
            if (hwts[k] == 0.0f) ++zero_cnt;
        }
        check(found29 && zero_cnt == 2 && hwts[0] > 0.0f,
              "q4_ik2_cape_pool, q4_ik2_case_skip & q4_ik2_profimoe dispatch cleanly on GPU");

        ops.release(dev, dlog, q4_mem::device);
        ops.release(dev, dbias, q4_mem::device);
        ops.release(dev, dmask, q4_mem::device);
        ops.release(dev, dsel, q4_mem::device);
        ops.release(dev, dwts, q4_mem::device);
    }

    // 4. q4_hy4_row_top_2stage (2-stage row argmax across T=2 rows, ncols=512, idx_offset=0)
    {
        const int32_t T = 2, ncols = 512;
        std::vector<float> hsc(static_cast<size_t>(T) * ncols, -1.0f);
        hsc[0 * ncols + 333] = 9.5f;
        hsc[0 * ncols + 17]  = 8.0f;
        hsc[1 * ncols + 412] = 7.25f;
        float   *dsc  = static_cast<float *>(ops.alloc(dev, hsc.size() * sizeof(float), q4_mem::device));
        int32_t *dsel = static_cast<int32_t *>(ops.alloc(dev, static_cast<size_t>(T) * sizeof(int32_t), q4_mem::device));
        float   *dval = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * sizeof(float), q4_mem::device));
        ops.copy(launch, dsc, hsc.data(), hsc.size() * sizeof(float));

        q4a_hy4 rt{};
        rt.op = q4_hy4_row_top_2stage; rt.T = T; rt.E = ncols; rt.ldx_h = ncols; rt.pos0 = 0;
        rt.x = dsc; rt.sel_idx = dsel; rt.out = dval;
        ops.hy4_ext(launch, rt);

        std::vector<int32_t> hsel(static_cast<size_t>(T));
        std::vector<float>   hval(static_cast<size_t>(T));
        ops.copy(launch, hsel.data(), dsel, hsel.size() * sizeof(int32_t));
        ops.copy(launch, hval.data(), dval, hval.size() * sizeof(float));
        ops.sync(launch);

        check(hsel[0] == 333 && hsel[1] == 412 &&
              std::fabs(hval[0] - 9.5f) < 1e-4f && std::fabs(hval[1] - 7.25f) < 1e-4f,
              "q4_hy4_row_top_2stage finds exact 2-stage row argmax indices and values on GPU");

        ops.release(dev, dsc, q4_mem::device);
        ops.release(dev, dsel, q4_mem::device);
        ops.release(dev, dval, q4_mem::device);
    }

    // 5. q4_hy4_mla_prompt_f16 (T=16, H=2, KM=192, KL=128)
    {
        const uint32_t T = 16, H = 2, KM = 192, KL = 128;
        const uint16_t h1 = f32_to_f16(0.25f);
        std::vector<uint16_t> hq(static_cast<size_t>(T) * H * KM, h1);
        std::vector<uint16_t> hk(static_cast<size_t>(T) * KM, h1);
        std::vector<uint16_t> hv(static_cast<size_t>(T) * KL, f32_to_f16(1.0f));
        uint16_t *dq = static_cast<uint16_t *>(ops.alloc(dev, hq.size() * sizeof(uint16_t), q4_mem::device));
        uint16_t *dk = static_cast<uint16_t *>(ops.alloc(dev, hk.size() * sizeof(uint16_t), q4_mem::device));
        uint16_t *dv = static_cast<uint16_t *>(ops.alloc(dev, hv.size() * sizeof(uint16_t), q4_mem::device));
        float    *do_ = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * H * KL * sizeof(float), q4_mem::device));
        ops.copy(launch, dq, hq.data(), hq.size() * sizeof(uint16_t));
        ops.copy(launch, dk, hk.data(), hk.size() * sizeof(uint16_t));
        ops.copy(launch, dv, hv.data(), hv.size() * sizeof(uint16_t));

        q4a_hy4 ma{};
        ma.op = q4_hy4_mla_prompt_f16; ma.T = static_cast<int32_t>(T); ma.H = static_cast<int32_t>(H);
        ma.KM = static_cast<int32_t>(KM); ma.KL = static_cast<int32_t>(KL);
        ma.ldx_h = static_cast<int32_t>(KM); ma.ldy_h = static_cast<int32_t>(KL);
        ma.attn_scale = 1.0f / std::sqrt(static_cast<float>(KM));
        ma.x = reinterpret_cast<const float *>(dq);
        ma.x2 = reinterpret_cast<const float *>(dk);
        ma.x3 = reinterpret_cast<const float *>(dv);
        ma.out = do_;
        ops.hy4_ext(launch, ma);

        std::vector<float> ho(static_cast<size_t>(T) * H * KL);
        ops.copy(launch, ho.data(), do_, ho.size() * sizeof(float));
        ops.sync(launch);
        // Since all V == 1.0, softmax-weighted average of V is strictly 1.0 everywhere.
        float max_e = 0.0f;
        for (float v : ho) max_e = std::max(max_e, std::fabs(v - 1.0f));
        check(max_e < 1e-2f, "q4_hy4_mla_prompt_f16 produces exact causal attention average");

        ops.release(dev, dq, q4_mem::device);
        ops.release(dev, dk, q4_mem::device);
        ops.release(dev, dv, q4_mem::device);
        ops.release(dev, do_, q4_mem::device);
    }

    // 6. q4_ds4_sdot4_indexer (IH=4, ID=32, n_keys=16)
    {
        const int32_t IH = 4, ID = 32, NK = 16;
        std::vector<int8_t> hq(static_cast<size_t>(IH) * ID, 2);
        std::vector<float>  hqs(IH, 0.5f), hw(IH, 1.0f), hks(NK, 0.25f);
        std::vector<int8_t> hk(static_cast<size_t>(NK) * ID, 1);
        for (int c = 0; c < ID; ++c) hk[7 * ID + c] = 4;  // key 7 has 4x larger dot

        int8_t *dq  = static_cast<int8_t *>(ops.alloc(dev, hq.size(), q4_mem::device));
        float  *dqs = static_cast<float *>(ops.alloc(dev, hqs.size() * sizeof(float), q4_mem::device));
        float  *dw  = static_cast<float *>(ops.alloc(dev, hw.size() * sizeof(float), q4_mem::device));
        int8_t *dk  = static_cast<int8_t *>(ops.alloc(dev, hk.size(), q4_mem::device));
        float  *dks = static_cast<float *>(ops.alloc(dev, hks.size() * sizeof(float), q4_mem::device));
        float  *dsc = static_cast<float *>(ops.alloc(dev, NK * sizeof(float), q4_mem::device));
        ops.copy(launch, dq, hq.data(), hq.size());
        ops.copy(launch, dqs, hqs.data(), hqs.size() * sizeof(float));
        ops.copy(launch, dw, hw.data(), hw.size() * sizeof(float));
        ops.copy(launch, dk, hk.data(), hk.size());
        ops.copy(launch, dks, hks.data(), hks.size() * sizeof(float));

        q4a_ds4 sd{};
        sd.op = q4_ds4_sdot4_indexer; sd.IH = IH; sd.ID = ID; sd.n_keys = NK;
        sd.raw_u8 = reinterpret_cast<const uint8_t *>(dq);
        sd.x = dqs; sd.w = dw; sd.w2 = reinterpret_cast<const float *>(dk); sd.x2 = dks; sd.scores = dsc;
        ops.ds4_ext(launch, sd);

        std::vector<float> hsc(NK);
        ops.copy(launch, hsc.data(), dsc, NK * sizeof(float));
        ops.sync(launch);
        check(hsc[7] > hsc[0] * 3.5f && std::fabs(hsc[0] - 32.0f) < 1e-2f,
              "q4_ds4_sdot4_indexer matches exact int8 sdot4 score");

        ops.release(dev, dq, q4_mem::device);
        ops.release(dev, dqs, q4_mem::device);
        ops.release(dev, dw, q4_mem::device);
        ops.release(dev, dk, q4_mem::device);
        ops.release(dev, dks, q4_mem::device);
        ops.release(dev, dsc, q4_mem::device);
    }

    // 7. q4_ds4_mxfp4_down_r2 (T=1, top_k=2, E=64, D=64, MXFP4)
    {
        const int32_t T = 1, K = 2, E = 64, D = 64;
        const size_t rb = q4::row_bytes(q4::T_MXFP4, D);
        std::vector<uint8_t> hw(static_cast<size_t>(E) * rb, 0u);
        // Set E8M0 scale = 127 (2^0 = 1.0) and MXFP4 nibble 0x2 (+1.0) -> every weight = 1.0
        for (int r = 0; r < E; ++r) {
            for (int blk = 0; blk < D / 32; ++blk) {
                uint8_t *bp = hw.data() + static_cast<size_t>(r) * rb + static_cast<size_t>(blk) * 17u;
                bp[0] = 127u;
                std::memset(bp + 1, 0x22u, 16u);
            }
        }
        uint8_t *dw0 = static_cast<uint8_t *>(ops.alloc(dev, hw.size(), q4_mem::device));
        ops.copy(launch, dw0, hw.data(), hw.size());
        const uint8_t *hptrs[2] = {dw0, dw0};
        void *dptrs = ops.alloc(dev, sizeof(hptrs), q4_mem::device);
        ops.copy(launch, dptrs, hptrs, sizeof(hptrs));

        std::vector<float> hact(static_cast<size_t>(T) * K * D, 0.25f);
        std::vector<float> hwts(static_cast<size_t>(T) * K, 0.5f);
        float *dact = static_cast<float *>(ops.alloc(dev, hact.size() * sizeof(float), q4_mem::device));
        float *dwts = static_cast<float *>(ops.alloc(dev, hwts.size() * sizeof(float), q4_mem::device));
        float *dout = static_cast<float *>(ops.alloc(dev, static_cast<size_t>(T) * E * sizeof(float), q4_mem::device));
        ops.copy(launch, dact, hact.data(), hact.size() * sizeof(float));
        ops.copy(launch, dwts, hwts.data(), hwts.size() * sizeof(float));

        q4a_ds4 mx{};
        mx.op = q4_ds4_mxfp4_down_r2; mx.T = T; mx.top_k = K; mx.E = E; mx.D = D;
        mx.w = reinterpret_cast<const float *>(dptrs); mx.x = dact; mx.x2 = dwts; mx.out = dout;
        ops.ds4_ext(launch, mx);

        std::vector<float> hout(E);
        ops.copy(launch, hout.data(), dout, E * sizeof(float));
        ops.sync(launch);
        // 2 experts * 0.5 weight * (64 * 0.25 * 1.0) = 16.0
        check(std::fabs(hout[0] - 16.0f) < 1e-2f && std::fabs(hout[E - 1] - 16.0f) < 1e-2f,
              "q4_ds4_mxfp4_down_r2 matches exact MXFP4 2-row down accumulation");

        ops.release(dev, dw0, q4_mem::device);
        ops.release(dev, dptrs, q4_mem::device);
        ops.release(dev, dact, q4_mem::device);
        ops.release(dev, dwts, q4_mem::device);
        ops.release(dev, dout, q4_mem::device);
    }
}

}  // namespace

int main() {
    test_policies_apu_and_hy4_lend();

    const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
    if (!gpu_ops) {
        std::printf("SKIP GPU portion: no GPU backend\n");
        return g_fail == 0 ? 0 : 1;
    }

    q4::gpu_backend_options opt{};
    opt.devices    = {0};
    opt.repeatable = false;
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::open_backend(gpu_ops, opt);
    } catch (const std::exception & e) {
        std::printf("SKIP GPU portion: %s\n", e.what());
        return g_fail == 0 ? 77 : 1;
    }
    q4_launch launch{};
    launch.dev   = 0;
    launch.queue = q4_queue_compute;

    test_gpu_fast_ops(*ops, 0, launch);

    if (g_fail == 0) {
        std::printf("PASS: all H41j2 Track 3A/3B fast-ops, DS4 policy, APU helper & HY4_LEND tests passed\n");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d check(s)\n", g_fail);
    return 1;
}
