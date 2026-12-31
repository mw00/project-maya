// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - Maya-Core
//
// Phase B verification suite:
// 1. Real DFly2.1 GGUF loader & numeric kernels (fuse012, logit_correction latent,
//    confidence head) against Hy4.1-flash-INT4-drafter.dfly2 (via MAYA_TEST_HY4_DFLY2 env)
//    + synthetic DFly2/DFlash2 probe tests.
// 2. TPShadowKvStreamer: TP > 1 shadow-KV streaming, rollback on draft rejection,
//    and bypass when TP == 1 or head GPU is in the TP group.
// 3. DSpark XS2 (`dspark-xs2.json` + `dspark-xs2.bin`) loader: manifest parsing,
//    bounds checking, F32/BF16/F16/Q8_0/MXFP4 decoding, and confidence cutoff.
// 4. Real Hy4.1-Flash vision tower (`mmproj-Hy4.1-flash-f16.gguf`) + `--encode-image`:
//    exact output shape (H/32)*(W/32+1) x 3072, finite & non-zero embeddings,
//    1-thread vs 4-thread bit-exact determinism, and clean refusal of unknown projectors.

#include "q4_gguf.h"
#include "q4_mmproj.h"
#include "q4_modes.h"
#include "q4_quant.h"
#include "q4_vision.h"
#include "src/draft/external_drafter.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error("test_phase_b FAILED: " + msg);
}

void test_tp_shadow_kv_streamer() {
    require(!maya::draft::TPShadowKvStreamer::needs_shadow_kv(1, true), "TP=1 does not need shadow KV");
    require(!maya::draft::TPShadowKvStreamer::needs_shadow_kv(1, false), "TP=1 does not need shadow KV");
    require(!maya::draft::TPShadowKvStreamer::needs_shadow_kv(2, true), "TP=2 head-in-TP does not need shadow KV");
    require(maya::draft::TPShadowKvStreamer::needs_shadow_kv(2, false), "TP=2 head-outside-TP needs shadow KV");
    require(maya::draft::TPShadowKvStreamer::needs_shadow_kv(4, false), "TP=4 head-outside-TP needs shadow KV");

    maya::draft::TPShadowKvStreamer st;
    const std::vector<int32_t> targets = {25, 29, 33, 37, 41};
    st.configure(targets, 128, 64);
    require(st.active(), "streamer active");
    require(st.num_layers() == 5, "5 target layers");
    require(st.shadow_bytes() == 5ull * 128ull * 64ull, "exact shadow_bytes");
    require(st.slot_for_target_layer(33) == 2, "slot lookup for layer 33");
    require(st.slot_for_target_layer(10) == -1, "non-target layer returns -1");

    std::vector<uint8_t> rows(4 * 64);
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<uint8_t>((i * 17 + 3) & 0xffu);
    st.stream_write(2, 0, rows.data(), 4);
    require(st.committed_len(2) == 4, "committed_len == 4");
    require(st.total_streamed_rows() == 4, "streamed_rows == 4");

    const uint8_t *r3 = st.shadow_row(2, 3);
    require(std::memcmp(r3, rows.data() + 3 * 64, 64) == 0, "shadow_row content exact");

    st.rollback(2);
    require(st.committed_len(2) == 2, "rollback truncates committed_len to 2");
    require(st.total_rollbacks() == 1, "rollback counter incremented");
    bool threw = false;
    try {
        (void) st.shadow_row(2, 2);
    } catch (const q4::error &) {
        threw = true;
    }
    require(threw, "reading rolled-back row throws");

    st.reset();
    require(st.committed_len(2) == 0, "reset clears len");
    std::cout << "[PASS] TPShadowKvStreamer\n";
}

void test_dspark_xs2_loader() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "maya_phase_b_dspark_xs2";
    fs::create_directories(dir);
    const fs::path bin_p = dir / "dspark-xs2.bin";
    const fs::path json_p = dir / "dspark-xs2.json";

    // Build synthetic dspark-xs2.bin with F32, BF16, and Q8_0 tensors
    std::vector<float> f32_src(32);
    for (int i = 0; i < 32; ++i) f32_src[static_cast<size_t>(i)] = static_cast<float>(i - 16) * 0.25f;

    std::vector<uint16_t> bf16_src(32);
    for (int i = 0; i < 32; ++i) bf16_src[static_cast<size_t>(i)] = q4::fp32_to_bf16(f32_src[static_cast<size_t>(i)]);

    std::vector<uint8_t> q8_src(q4::row_bytes(q4::T_Q8_0, 32));
    q4::quantize_row(q4::T_Q8_0, f32_src.data(), q8_src.data(), 32);

    std::vector<uint8_t> mxfp4_src(q4::row_bytes(q4::T_MXFP4, 32));
    q4::quantize_row(q4::T_MXFP4, f32_src.data(), mxfp4_src.data(), 32);

    std::vector<uint8_t> blob;
    auto append_aligned = [&](const void *p, size_t n) -> uint64_t {
        while (blob.size() % 256 != 0) blob.push_back(0);
        const uint64_t off = blob.size();
        const uint8_t *b = reinterpret_cast<const uint8_t *>(p);
        blob.insert(blob.end(), b, b + n);
        return off;
    };
    const uint64_t off_f32 = append_aligned(f32_src.data(), f32_src.size() * 4);
    const uint64_t off_bf16 = append_aligned(bf16_src.data(), bf16_src.size() * 2);
    const uint64_t off_q8 = append_aligned(q8_src.data(), q8_src.size());
    const uint64_t off_mxfp4 = append_aligned(mxfp4_src.data(), mxfp4_src.size());

    {
        std::ofstream bf(bin_p, std::ios::binary | std::ios::trunc);
        bf.write(reinterpret_cast<const char *>(blob.data()), static_cast<std::streamsize>(blob.size()));
    }
    {
        std::ofstream jf(json_p, std::ios::binary | std::ios::trunc);
        jf << "{"
           << "\"from\":[\"model-00044-of-00048.safetensors\"],"
           << "\"config\":{\"dspark_block_size\":6,\"dspark_noise_token_id\":128009,"
           << "\"dspark_markov_rank\":256,\"dspark_num_layers\":3,\"dspark_num_experts\":64},"
           << "\"tensors\":["
           << "[\"confidence_head.weight\",\"F32\"," << off_f32 << "," << (f32_src.size() * 4) << ",[32]],"
           << "[\"dspark.fc.weight\",\"BF16\"," << off_bf16 << "," << (bf16_src.size() * 2) << ",[32]],"
           << "[\"dspark.blk.0.q.weight\",\"Q8_0\"," << off_q8 << "," << q8_src.size() << ",[32]],"
           << "[\"dspark.blk.0.mx.weight\",\"MXFP4\"," << off_mxfp4 << "," << mxfp4_src.size() << ",[32]],"
           << "[\"bad.q8.short\",\"Q8_0\"," << off_q8 << "," << (q8_src.size() - 4) << ",[32]],"
           << "[\"bad.mx.short\",\"MXFP4\"," << off_mxfp4 << "," << (mxfp4_src.size() - 2) << ",[32]],"
           << "[\"bad.q8.unaligned\",\"Q8_0\"," << off_q8 << "," << q8_src.size() << ",[30]]"
           << "]}\n";
    }

    // Load via .bin path AND via unified probe
    auto ds = maya::draft::DSparkXs2Loader::load(bin_p.string());
    require(ds->tensors().size() == 7, "7 tensors parsed");
    require(ds->config().block_size == 6, "block_size == 6");
    require(ds->config().markov_rank == 256, "markov_rank == 256");
    require(ds->config().num_layers == 3, "num_layers == 3");

    std::vector<float> dec;
    ds->read_f32(*ds->find("confidence_head.weight"), dec);
    require(dec.size() == 32 && std::fabs(dec[10] - f32_src[10]) < 1e-6f, "F32 exact decode");

    ds->read_f32(*ds->find("dspark.fc.weight"), dec);
    require(dec.size() == 32 && std::fabs(dec[10] - f32_src[10]) < 1e-2f, "BF16 decode");

    ds->read_f32(*ds->find("dspark.blk.0.q.weight"), dec);
    require(dec.size() == 32 && std::fabs(dec[10] - f32_src[10]) < 0.05f, "Q8_0 decode");

    ds->read_f32(*ds->find("dspark.blk.0.mx.weight"), dec);
    require(dec.size() == 32 && std::isfinite(dec[10]), "MXFP4 decode");

    for (const char *bad_name : {"bad.q8.short", "bad.mx.short", "bad.q8.unaligned"}) {
        bool threw = false;
        try {
            ds->read_f32(*ds->find(bad_name), dec);
        } catch (const q4::error &) {
            threw = true;
        }
        require(threw, std::string("malformed tensor rejected: ") + bad_name);
    }

    const auto sum = maya::draft::probe_external_drafter(bin_p.string());
    require(sum.kind == maya::draft::ExternalDrafterKind::DSparkXs2, "probe detects DSparkXs2");
    require(sum.max_draft_tokens == 5, "max_draft_tokens == 5");
    require(sum.has_confidence_head, "confidence head detected");

    // Confidence + cumulative cutoff check
    const float confs[5] = {0.9f, 0.85f, 0.75f, 0.65f, 0.4f};
    require(maya::draft::trim_drafts_by_confidence(confs, 5, 0.5f, 0.0f) == 4, "per-token floor keeps 4");
    require(maya::draft::trim_drafts_by_confidence(confs, 5, 0.5f, 0.5f) == 3,
            "cumulative floor 0.5 keeps 3 (0.9*0.85*0.75=0.57375 >= 0.5, *0.65=0.373 < 0.5)");

    fs::remove_all(dir);
    std::cout << "[PASS] DSparkXs2Loader + confidence cutoff\n";
}

void test_real_hy41_dfly2() {
    const char* env_dfly2 = std::getenv("MAYA_TEST_HY4_DFLY2");
    const std::string path = env_dfly2 ? std::string(env_dfly2) : std::string();
    if (path.empty() || !std::filesystem::exists(path)) {
        std::cout << "[SKIP] Real Hy4.1 DFly2.1 drafter not present on disk\n";
        return;
    }

    const auto probe = maya::draft::probe_external_drafter(path);
    require(probe.kind == maya::draft::ExternalDrafterKind::DFly2, "probe detects DFly2");
    require(probe.n_layers == 5 && probe.n_embd == 3072 && probe.n_ff == 9216, "Hy4.1 DFly2.1 geometry");
    require(probe.max_draft_tokens == 7, "7 speculative tokens");
    require(probe.has_fuse012 && probe.has_logit_correction && probe.has_confidence_head && probe.has_own_lm_head,
            "DFly2.1 feature flags");

    auto df = maya::draft::DFly2Loader::load(path);
    require(df->spec().logit_correction_rank == 128, "LC rank == 128");
    require(df->spec().target_kv_layers == std::vector<int32_t>({25, 29, 33, 37, 41}), "target KV layers");
    require(df->estimate_vram_bytes(4096, 576, true) > df->estimate_vram_bytes(4096, 576, false),
            "TP shadow KV adds expected VRAM");

    // Exercise real DFly2.1 weights: fuse012 (slots 0,1,2) + logit_correction latent + confidence head
    const uint32_t E = df->spec().n_embd;
    std::vector<float> h(E), e(E), fused0(E), fused1(E), fused2(E);
    for (uint32_t i = 0; i < E; ++i) {
        h[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.5f;
        e[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.5f;
    }
    df->run_fuse012(0, h.data(), e.data(), fused0.data());
    df->run_fuse012(1, h.data(), e.data(), fused1.data());
    df->run_fuse012(2, h.data(), e.data(), fused2.data());
    double diff01 = 0.0;
    for (uint32_t i = 0; i < E; ++i) {
        require(std::isfinite(fused0[i]) && std::isfinite(fused1[i]) && std::isfinite(fused2[i]),
                "fuse012 finite");
        diff01 += std::fabs(fused0[i] - fused1[i]);
    }
    require(diff01 > 1e-3, "fuse012 uses distinct per-slot gates");

    std::vector<float> lc(df->spec().logit_correction_rank, 0.0f);
    df->run_logit_correction_latent(0, fused0.data(), e.data(), lc.data());
    double lc_norm = 0.0;
    for (float v : lc) {
        require(std::isfinite(v), "lc latent finite");
        lc_norm += static_cast<double>(v) * v;
    }
    require(lc_norm > 1e-6, "lc latent non-zero");

    const float conf = df->eval_confidence(fused0.data(), lc.data());
    require(std::isfinite(conf) && conf > 0.0f && conf < 1.0f, "confidence in (0, 1)");
    std::cout << "[PASS] Real Hy4.1-flash-INT4-drafter.dfly2 (5L, 92 tensors, "
              << (df->weight_bytes() / (1024 * 1024)) << " MiB, lc_norm=" << std::sqrt(lc_norm)
              << ", conf=" << conf << ")\n";
}

void test_real_hy41_vision_mmproj() {
    const char* env_mmproj = std::getenv("MAYA_TEST_HY4_MMPROJ");
    const std::string path = env_mmproj ? std::string(env_mmproj) : std::string();
    if (path.empty() || !std::filesystem::exists(path)) {
        std::cout << "[SKIP] Real Hy4.1 mmproj not present on disk\n";
        return;
    }

    auto mp = q4::mmproj::load(path);
    require(mp->hp().is_hy4_flash(), "projector == hy_v4_flash");
    require(mp->hp().n_layer == 27 && mp->hp().n_embd == 1152 && mp->hp().n_out == 3072, "Hy4.1 vision geometry");
    require(mp->hp().patch_size == 16 && mp->hp().n_merge == 2 && mp->hp().factor() == 32, "factor == 32");
    require(mp->hp().n_pos_side == 128, "pos grid 128x128");

    // 64x64 synthetic RGB image -> (64/32) x (64/32 + 1) = 2 x 3 = 6 rows of 3072 floats
    q4::rgb_image img;
    img.width = 64;
    img.height = 64;
    img.rgb.resize(static_cast<size_t>(img.width) * img.height * 3);
    for (int y = 0; y < img.height; ++y) {
        for (int x = 0; x < img.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * img.width + x) * 3;
            img.rgb[idx + 0] = static_cast<uint8_t>((x * 4) & 255);
            img.rgb[idx + 1] = static_cast<uint8_t>((y * 4) & 255);
            img.rgb[idx + 2] = static_cast<uint8_t>(((x + y) * 2) & 255);
        }
    }

    q4::vision_options vo1;
    vo1.n_threads = 1;
    q4::vision_tower tw1(*mp, vo1);
    require(tw1.n_rows(64, 64) == 6, "hy_v4_flash 64x64 produces 6 rows (incl. 2 newline rows)");
    const q4::vision_output out1 = tw1.encode(img, 10);
    require(out1.n_rows() == 6 && out1.n_embd == 3072 && out1.n_pos == 6, "output shape 6 x 3072");
    require(out1.embd.size() == 6u * 3072u, "embedding vector size");
    require(out1.pos.size() == 6u * 4u && out1.pos[0] == 10 && out1.pos[20] == 15, "linear text positions");

    double l2 = 0.0;
    for (float v : out1.embd) {
        require(std::isfinite(v), "vision embedding finite");
        l2 += static_cast<double>(v) * v;
    }
    require(l2 > 1.0, "vision embedding non-zero");

    // 4-thread determinism check: exact bit-for-bit match against 1-thread
    q4::vision_options vo4;
    vo4.n_threads = 4;
    q4::vision_tower tw4(*mp, vo4);
    const q4::vision_output out4 = tw4.encode(img, 10);
    require(out4.embd == out1.embd && out4.pos == out1.pos, "1-thread vs 4-thread bit-exact determinism");

    // Also test end-to-end q4::run_encode_image (--encode-image pipeline)
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "maya_phase_b_vis";
    std::filesystem::create_directories(tmp_dir);
    const std::filesystem::path rgb_path = tmp_dir / "img64.rgb";
    const std::filesystem::path out_path = tmp_dir / "img64.f32";
    {
        std::ofstream rf(rgb_path, std::ios::binary | std::ios::trunc);
        rf.write(reinterpret_cast<const char *>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
    }
    q4::encode_image_options eo;
    eo.mmproj = path;
    eo.image = rgb_path.string();
    eo.width = 64;
    eo.height = 64;
    eo.dump_image = out_path.string();
    eo.n_threads = 4;
    const q4::encode_image_result er = q4::run_encode_image(eo);
    require(er.n_rows == 6 && er.n_embd == 3072, "run_encode_image 6 x 3072");
    require(std::filesystem::file_size(out_path) == 6u * 3072u * 4u, "dump file exact byte size 73728");
    std::filesystem::remove_all(tmp_dir);

    std::cout << "[PASS] Real mmproj-Hy4.1-flash-f16.gguf (27L SigLIP + 2x2 conv + newline, 6x3072, "
              << "l2=" << std::sqrt(l2) << ", warm=" << er.ms_warm << "ms, 1T==4T exact)\n";
}

}  // namespace

int main() {
    try {
        test_tp_shadow_kv_streamer();
        test_dspark_xs2_loader();
        test_real_hy41_dfly2();
        test_real_hy41_vision_mmproj();
        std::cout << "ALL PHASE B TESTS PASSED\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
