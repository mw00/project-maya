// Spec: docs/maya-core/spec/mongrelkv.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Comprehensive MongrelKV test suite:
//   - Official cross-language conformance fixtures (11 positive, 24 negative + corrupt CRC32,
//     3 FP64 RoPE pairs, HMAC-SHA256 golden manifest, bound provenance bundle, negative security)
//   - POSIX confined filesystem security (O_NOFOLLOW, component-wise symlinks, traversal, FIFO)
//   - Sparse global-only MKKV v1/v2 hydration + FP64 RoPE rebasing + empty-SWA unpolluted attention
//   - End-to-end real Qwen4 MHSP v1/v2 (FP32 / Int8Group32 / Bf16) hydration on live q4::backend
//     and q4::serve_session with logit parity, two-phase atomicity, and prefix/slot/SSD isolation
//   - Fail-closed UnsupportedArchitecture on CHSP v1/v2 and MKKV-on-GDN

#include "q4_backend.h"
#include "q4_convo.h"
#include "q4_model.h"
#include "q4_mongrelkv.h"
#include "q4_serve.h"
#include "src/exec/state_tx_guards.h"

#include "mongrelkv.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace {

int g_failed = 0;
int g_passed = 0;

#define T_CHECK(cond)                                                               \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failed;                                                             \
            return;                                                                 \
        }                                                                           \
    } while (0)

#define T_CHECK_MSG(cond, msg)                                                                        \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, #cond, (msg).c_str());  \
            ++g_failed;                                                                               \
            return;                                                                                   \
        }                                                                                             \
    } while (0)

std::vector<uint8_t> read_raw_file(const std::filesystem::path & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return {};
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

bool write_raw_file(const std::filesystem::path & p, const uint8_t * data, size_t len) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    if (len > 0) f.write(reinterpret_cast<const char *>(data), (std::streamsize) len);
    return (bool) f;
}

std::string sha256_hex_of(const uint8_t * data, size_t len) {
    uint8_t d[MK_SHA256_BYTES];
    char hex[MK_SHA256_HEX_LEN + 1];
    mk_sha256(data, len, d);
    mk_hex_encode(d, MK_SHA256_BYTES, hex);
    return hex;
}

void sha256_update_f32_le(mk_sha256_ctx_t * ctx, const float * vals, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &vals[i], sizeof(u));
        const uint8_t le[4] = {
            (uint8_t) (u & 0xFFu), (uint8_t) ((u >> 8) & 0xFFu),
            (uint8_t) ((u >> 16) & 0xFFu), (uint8_t) ((u >> 24) & 0xFFu),
        };
        mk_sha256_update(ctx, le, 4u);
    }
}

std::string resolve_conformance_dir(int argc, char ** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--conformance") == 0) {
            return argv[i + 1];
        }
    }
    if (const char * env = std::getenv("MONGRELKV_CONFORMANCE_DIR"); env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "none") == 0 || std::strcmp(env, "offline") == 0) {
            return {};
        }
        return env;
    }
    namespace fs = std::filesystem;
#ifdef Q4_MONGRELKV_DEFAULT_CONFORMANCE_DIR
    {
        std::error_code ec;
        const fs::path def(Q4_MONGRELKV_DEFAULT_CONFORMANCE_DIR);
        if (fs::exists(def / "vectors.json", ec)) {
            return def.string();
        }
    }
#endif
    const std::vector<fs::path> cands = {
        fs::path("../mongrelkv/conformance"),
        fs::path("../../mongrelkv/conformance"),
        fs::path("../../../mongrelkv/conformance"),
    };
    for (const auto & c : cands) {
        std::error_code ec;
        if (fs::exists(c / "vectors.json", ec)) {
            return c.string();
        }
    }
    return "";
}

std::filesystem::path make_temp_dir(const char * tag) {
    namespace fs = std::filesystem;
    const auto base = fs::temp_directory_path();
    for (int k = 0; k < 1000; ++k) {
        auto dir = base / (std::string("maya_mk_test_") + tag + "_" + std::to_string(k));
        std::error_code ec;
        if (fs::create_directories(dir, ec) && !ec) {
            return dir;
        }
    }
    return {};
}

// -------------------------------------------------------------------------------------------------------------
// 1. Official Conformance Suite: Positive Fixtures (11/11)
// -------------------------------------------------------------------------------------------------------------

void test_conformance_positive(const std::filesystem::path & conf) {
    struct mkkv_vec {
        const char * file;
        size_t       bytes;
        uint32_t     crc32;
        const char * sha256;
        const char * deq_sha256;
    };
    const mkkv_vec mkkvs[] = {
        {"positive/mkkv_v1_bf16.mkkv", 65644, 941205060u,
         "9fe679fa6717f90237d722b4c6845226fe9e743cb7ab10f126a493acd37dcf0c",
         "3edafa604180b8ea3e0bf22231df6434fcf9f13f033877ac840e7a3bb327178f"},
        {"positive/mkkv_v1_int8_g32.mkkv", 34924, 3996514973u,
         "efdcc4e7d1e7dcb3f53cf3d2da3586ed760565e9f4cfe1cfad5d9e7828184775",
         "c8f03c35933af39972517d5f088f8808bdebe629590ff9cec87d268b5cc41f6c"},
        {"positive/mkkv_v1_int4_g32.mkkv", 18540, 3871239063u,
         "ef7998b261a52f80c2d79f611a502f10e2332298dbfa3e096a6732d50e0317ab",
         "944eae0fcc0f8cc0c19f5d815a566e2f2be8df8bf6882d8819c3fdeb458ddc9e"},
        {"positive/mkkv_v2_mixed_l23q8_restq4.mkkv", 22644, 1280629799u,
         "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746",
         "6f893fc8f01c75b488d5d76a77c773e2e039218f7994a177664bd1a7492c1a85"},
        {"positive/mkkv_v1_fa_plus_22_int4.mkkv", 20866, 536289303u,
         "ab0def03f571a17c5ac7f38e31fd8fb8efeaaa84c22b985c87e511fce89715b5",
         "776648e2aadfa36917174c99a6eefdebc293136b1ff126ffd8bf74ec27009af8"},
    };
    q4::mongrelkv_policy pol;
    pol.allowed_dirs.push_back(conf.string());

    for (const auto & v : mkkvs) {
        q4::mongrelkv_load_request req;
        req.page_path = v.file;
        req.check_crc32 = true;
        req.expected_crc32 = v.crc32;
        req.expected_sha256 = v.sha256;
        q4::mongrelkv_loaded_page loaded;
        std::string err;
        T_CHECK_MSG(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::ok, err);
        T_CHECK(loaded.format == q4::mongrelkv_page_format::mkkv);
        T_CHECK(loaded.wire_bytes.size() == v.bytes);

        mk_mkkv_page_t mp{};
        T_CHECK(mk_mkkv_parse(loaded.wire_bytes.data(), loaded.wire_bytes.size(), 1, &mp) == MK_OK);
        mk_sha256_ctx_t dctx;
        mk_sha256_init(&dctx);
        for (uint16_t i = 0; i < mp.n_layers; ++i) {
            const size_t nel = (size_t) mp.n_tokens * mp.n_kv_heads * mp.layers[i].head_dim;
            std::vector<float> kf(nel), vf(nel);
            T_CHECK(mk_mkkv_dequantize_layer(&mp, i, kf.data(), vf.data(), nel) == MK_OK);
            sha256_update_f32_le(&dctx, kf.data(), nel);
            sha256_update_f32_le(&dctx, vf.data(), nel);
        }
        uint8_t dig[MK_SHA256_BYTES];
        char dhex[MK_SHA256_HEX_LEN + 1];
        mk_sha256_final(&dctx, dig);
        mk_hex_encode(dig, MK_SHA256_BYTES, dhex);
        T_CHECK(std::strcmp(dhex, v.deq_sha256) == 0);
        mk_mkkv_page_free(&mp);
    }

    struct mhsp_vec {
        const char * file;
        size_t       bytes;
        uint32_t     crc32;
        const char * sha256;
        const char * kv_sha;
        const char * state_sha;
        const char * ple_sha;
    };
    const mhsp_vec mhsps[] = {
        {"positive/mhsp_v1.mhsp", 13460, 980082579u,
         "38b2087bca00f24d9ee70e7c50b42d3909c476f4af58b1c99cff60cce3f16818",
         "1f3724172d7034da5deeee6095d3ca1744dea62a75b413c59dd009fb5ffe8848",
         "ed0370db2808afa126c0f77d54c7193f282cdab62459892e125a278a302a4877",
         "ee0ac3210173bb655dc3909454bb5e439ab72eec0801f49c430ce767af4e1c7d"},
        {"positive/mhsp_v2_int8_g32.mhsp", 9492, 3727687454u,
         "01d8a74f5255ef44d33263c8b06476a493feea91c86c45b80850db1acf037341",
         "f674d323300fa586b9d7330d85ca31455bf004c78700245c69a8fb5c4814b986",
         "6ecb5ab93cf7f0802c194f343e3a676c48d700c4db2bd39ad33ae268d35ca1a9",
         "8aaae2a8cbe081f28b3c0330ec7371085363c6a3a1679ae596a1286f8d584d9b"},
        {"positive/mhsp_v2_bf16.mhsp", 11412, 1976802018u,
         "2d597d8d88c605bb6529e6ea22a90305cf79ce9f91874c3167e43eb2feacd7aa",
         "1f3724172d7034da5deeee6095d3ca1744dea62a75b413c59dd009fb5ffe8848",
         "ed0370db2808afa126c0f77d54c7193f282cdab62459892e125a278a302a4877",
         "ee0ac3210173bb655dc3909454bb5e439ab72eec0801f49c430ce767af4e1c7d"},
    };
    for (const auto & v : mhsps) {
        q4::mongrelkv_load_request req;
        req.page_path = v.file;
        req.check_crc32 = true;
        req.expected_crc32 = v.crc32;
        req.expected_sha256 = v.sha256;
        q4::mongrelkv_loaded_page loaded;
        std::string err;
        T_CHECK_MSG(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::ok, err);
        T_CHECK(loaded.format == q4::mongrelkv_page_format::mhsp);
        T_CHECK(loaded.wire_bytes.size() == v.bytes);

        mk_mhsp_page_t hp{};
        T_CHECK(mk_mhsp_decode(loaded.wire_bytes.data(), loaded.wire_bytes.size(), &hp) == MK_OK);
        mk_sha256_ctx_t kv_ctx, st_ctx, ple_ctx;
        mk_sha256_init(&kv_ctx);
        mk_sha256_init(&st_ctx);
        mk_sha256_init(&ple_ctx);
        const size_t kv_nel = (size_t) hp.envelope.n_pos * hp.header.n_kv_heads * hp.header.head_dim;
        std::vector<float> tmp(kv_nel);
        for (size_t i = 0; i < hp.n_layer_rows; ++i) {
            const auto & lr = hp.layers[i];
            if ((lr.row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
                T_CHECK(mk_hybrid_kv_dequantize(lr.k_bytes, lr.kv_bytes_len, hp.header.kv_type,
                                                hp.envelope.n_pos, hp.header.n_kv_heads, hp.header.head_dim,
                                                tmp.data(), kv_nel) == MK_OK);
                sha256_update_f32_le(&kv_ctx, tmp.data(), kv_nel);
                T_CHECK(mk_hybrid_kv_dequantize(lr.v_bytes, lr.kv_bytes_len, hp.header.kv_type,
                                                hp.envelope.n_pos, hp.header.n_kv_heads, hp.header.head_dim,
                                                tmp.data(), kv_nel) == MK_OK);
                sha256_update_f32_le(&kv_ctx, tmp.data(), kv_nel);
            }
            if ((lr.row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
                sha256_update_f32_le(&st_ctx, lr.gdn_state, lr.gdn_state_len);
            }
        }
        sha256_update_f32_le(&ple_ctx, hp.ple_conv, hp.ple_conv_len);
        uint8_t d1[32], d2[32], d3[32];
        char h1[65], h2[65], h3[65];
        mk_sha256_final(&kv_ctx, d1);  mk_hex_encode(d1, 32, h1);
        mk_sha256_final(&st_ctx, d2);  mk_hex_encode(d2, 32, h2);
        mk_sha256_final(&ple_ctx, d3); mk_hex_encode(d3, 32, h3);
        T_CHECK(std::strcmp(h1, v.kv_sha) == 0);
        T_CHECK(std::strcmp(h2, v.state_sha) == 0);
        T_CHECK(std::strcmp(h3, v.ple_sha) == 0);
        mk_mhsp_page_free(&hp);
    }

    struct chsp_vec {
        const char * file;
        size_t       bytes;
        uint32_t     crc32;
        const char * sha256;
        const char * kv_sha;
        const char * ssm_sha;
        const char * lh_sha;
    };
    const chsp_vec chsps[] = {
        {"positive/chsp_v1.chsp", 13662, 2803906185u,
         "2b82a0c0264b0b69d067817a0913c8b5a7b6f1d3d95c6bae60d6d07376727a38",
         "544a6dcd9caa8536206f46e2b1204b20a700e449ea5eb67fa1d2b7ab9342f370",
         "9f62c915dbc3d43e6af2bc27873c6d8c12526090e8dac42e907fb8711e255f43",
         "eb92e3f5d5e736b7d611283915102aeff0da10f33e067bad6977611cae06ea7e"},
        {"positive/chsp_v2_int8_g32.chsp", 6686, 924671442u,
         "c01ee21bfec7a98d1df39e1eeaa5018be72b2046db2b33cf76313e79bf18ed97",
         "b190086cb7fcf22657b41f73b21c36f117ec684c1a2c5ca4ed09809079f8d912",
         "1164c59b552c401397e40a60660003ff5d05c7a980482cabdd0822a9cbc8e25c",
         "baaf7c21374a00a08d800c0d2454ce6525937f3946263e6abec2944081ef6f5e"},
        {"positive/chsp_v2_bf16.chsp", 9566, 190263807u,
         "84164b6dd3ba741ddeb3efff3d37d87f9f83338320bba335e91059d431e145f4",
         "544a6dcd9caa8536206f46e2b1204b20a700e449ea5eb67fa1d2b7ab9342f370",
         "9f62c915dbc3d43e6af2bc27873c6d8c12526090e8dac42e907fb8711e255f43",
         "eb92e3f5d5e736b7d611283915102aeff0da10f33e067bad6977611cae06ea7e"},
    };
    for (const auto & v : chsps) {
        q4::mongrelkv_load_request req;
        req.page_path = v.file;
        req.check_crc32 = true;
        req.expected_crc32 = v.crc32;
        req.expected_sha256 = v.sha256;
        q4::mongrelkv_loaded_page loaded;
        std::string err;
        T_CHECK_MSG(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::ok, err);
        T_CHECK(loaded.format == q4::mongrelkv_page_format::chsp);
        T_CHECK(loaded.wire_bytes.size() == v.bytes);

        mk_chsp_page_t cp{};
        T_CHECK(mk_chsp_decode(loaded.wire_bytes.data(), loaded.wire_bytes.size(), &cp) == MK_OK);
        T_CHECK(cp.header.rope_dim == 0u);  // pure-NoPE preserved!

        mk_sha256_ctx_t kv_ctx, ssm_ctx, lh_ctx;
        mk_sha256_init(&kv_ctx);
        mk_sha256_init(&ssm_ctx);
        mk_sha256_init(&lh_ctx);
        const size_t kv_nel = (size_t) cp.envelope.n_pos * cp.header.n_kv_heads * cp.header.head_dim;
        std::vector<float> tmp(kv_nel);
        for (size_t i = 0; i < cp.n_attn_layers; ++i) {
            T_CHECK(mk_hybrid_kv_dequantize(cp.attn_layers[i].k_bytes, cp.attn_layers[i].kv_bytes_len,
                                            cp.header.kv_type, cp.envelope.n_pos, cp.header.n_kv_heads,
                                            cp.header.head_dim, tmp.data(), kv_nel) == MK_OK);
            sha256_update_f32_le(&kv_ctx, tmp.data(), kv_nel);
            T_CHECK(mk_hybrid_kv_dequantize(cp.attn_layers[i].v_bytes, cp.attn_layers[i].kv_bytes_len,
                                            cp.header.kv_type, cp.envelope.n_pos, cp.header.n_kv_heads,
                                            cp.header.head_dim, tmp.data(), kv_nel) == MK_OK);
            sha256_update_f32_le(&kv_ctx, tmp.data(), kv_nel);
        }
        for (size_t i = 0; i < cp.n_mamba_layers; ++i) {
            sha256_update_f32_le(&ssm_ctx, cp.mamba_layers[i].ssm_state, cp.mamba_layers[i].ssm_len);
        }
        sha256_update_f32_le(&lh_ctx, cp.last_hidden, cp.last_hidden_len);
        uint8_t d1[32], d2[32], d3[32];
        char h1[65], h2[65], h3[65];
        mk_sha256_final(&kv_ctx, d1);  mk_hex_encode(d1, 32, h1);
        mk_sha256_final(&ssm_ctx, d2); mk_hex_encode(d2, 32, h2);
        mk_sha256_final(&lh_ctx, d3);  mk_hex_encode(d3, 32, h3);
        T_CHECK(std::strcmp(h1, v.kv_sha) == 0);
        T_CHECK(std::strcmp(h2, v.ssm_sha) == 0);
        T_CHECK(std::strcmp(h3, v.lh_sha) == 0);
        mk_chsp_page_free(&cp);

        // CHSP must fail closed with unsupported_architecture on Project Maya.
        std::string chsp_err;
        T_CHECK(q4::mongrelkv_validate_chsp_fail_closed(
                    loaded.wire_bytes.data(), loaded.wire_bytes.size(), pol, chsp_err) ==
                q4::mongrelkv_status::unsupported_architecture);
    }
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 2. Official Conformance Suite: Adversarial Negative Fixtures (24/24 + Corrupt CRC32)
// -------------------------------------------------------------------------------------------------------------

void test_conformance_negative(const std::filesystem::path & conf) {
    const char * neg_files[] = {
        "negative/bad_magic.bin",
        "negative/mkkv_bad_version.mkkv",
        "negative/mkkv_truncated_header.mkkv",
        "negative/mkkv_truncated_payload.mkkv",
        "negative/mkkv_trailing_bytes.mkkv",
        "negative/mkkv_nonzero_flags.mkkv",
        "negative/mkkv_v2_quant_id_zero.mkkv",
        "negative/mkkv_nan_bf16.mkkv",
        "negative/mkkv_nan_scale.mkkv",
        "negative/mkkv_inf_scale.mkkv",
        "negative/mkkv_out_of_range_layer.mkkv",
        "negative/mhsp_bad_version.mhsp",
        "negative/mhsp_truncated.mhsp",
        "negative/mhsp_enable_thinking_set.mhsp",
        "negative/mhsp_nan_recurrent.mhsp",
        "negative/mhsp_v2_q_min_i8.mhsp",
        "negative/mhsp_v2_neg_scale.mhsp",
        "negative/mhsp_v2_zero_scale_nonzero_q.mhsp",
        "negative/mhsp_nan_f16_kv.mhsp",
        "negative/chsp_f32_kv_rejected.chsp",
        "negative/chsp_truncated.chsp",
        "negative/chsp_nan_last_hidden.chsp",
        "negative/chsp_nan_q8_scale.chsp",
        "negative/chsp_n_pos_gt_tmax.chsp",
    };

    for (const char * rel : neg_files) {
        const auto bytes = read_raw_file(conf / rel);
        T_CHECK(!bytes.empty());
        const mk_format_t fmt = mk_detect_format(bytes.data(), bytes.size());
        if (fmt == MK_FORMAT_MKKV) {
            mk_mkkv_page_t mp{};
            mk_status_t st = mk_mkkv_parse(bytes.data(), bytes.size(), 1, &mp);
            if (st == MK_OK) {
                for (uint16_t i = 0; i < mp.n_layers && st == MK_OK; ++i) {
                    const size_t nel = (size_t) mp.n_tokens * mp.n_kv_heads * mp.layers[i].head_dim;
                    std::vector<float> kf(nel), vf(nel);
                    st = mk_mkkv_dequantize_layer(&mp, i, kf.data(), vf.data(), nel);
                }
                mk_mkkv_page_free(&mp);
            }
            T_CHECK(st != MK_OK);
        } else if (fmt == MK_FORMAT_MHSP) {
            mk_mhsp_page_t hp{};
            T_CHECK(mk_mhsp_decode(bytes.data(), bytes.size(), &hp) != MK_OK);
        } else if (fmt == MK_FORMAT_CHSP) {
            mk_chsp_page_t cp{};
            T_CHECK(mk_chsp_decode(bytes.data(), bytes.size(), &cp) != MK_OK);
        } else {
            T_CHECK(fmt == MK_FORMAT_UNKNOWN);
        }
    }

    // Corrupt CRC32 negative security case
    q4::mongrelkv_policy pol;
    pol.allowed_dirs.push_back(conf.string());
    q4::mongrelkv_load_request req;
    req.page_path = "negative/mkkv_corrupt_crc32.mkkv";
    req.check_crc32 = true;
    req.expected_crc32 = 1280629799u;
    q4::mongrelkv_loaded_page loaded;
    std::string err;
    T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::security_violation);
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 3. Official Conformance Suite: FP64 RoPE Rebasing (3/3) + Fail-Closed Guards
// -------------------------------------------------------------------------------------------------------------

void test_conformance_rope(const std::filesystem::path & conf) {
    struct rope_vec {
        const char *    in_file;
        const char *    out_file;
        mk_rope_style_t style;
        size_t          head_dim;
        size_t          rope_dim;
        double          rope_base;
        int64_t         delta_pos;
        size_t          n_vecs;
        size_t          unrot_a0, unrot_a1, unrot_b0, unrot_b1;
    };
    const rope_vec vecs[] = {
        {"rope/gemma4_proportional_hd512_rd128_d64_in.f32",
         "rope/gemma4_proportional_hd512_rd128_d64_out.f32",
         MK_ROPE_PROPORTIONAL, 512, 128, 1000000.0, 64, 2, 64, 256, 320, 512},
        {"rope/neox_hd64_rd32_d16_in.f32",
         "rope/neox_hd64_rd32_d16_out.f32",
         MK_ROPE_NEOX, 64, 32, 10000.0, 16, 2, 32, 64, 0, 0},
        {"rope/norm_hd64_rd32_dneg8_in.f32",
         "rope/norm_hd64_rd32_dneg8_out.f32",
         MK_ROPE_NORM, 64, 32, 10000.0, -8, 2, 32, 64, 0, 0},
    };
    for (const auto & v : vecs) {
        const auto in_b  = read_raw_file(conf / v.in_file);
        const auto out_b = read_raw_file(conf / v.out_file);
        const size_t nel = v.n_vecs * v.head_dim;
        T_CHECK(in_b.size() == nel * sizeof(float));
        T_CHECK(out_b.size() == nel * sizeof(float));

        std::vector<float> keys(nel), orig(nel), want(nel);
        std::memcpy(keys.data(), in_b.data(), in_b.size());
        std::memcpy(orig.data(), in_b.data(), in_b.size());
        std::memcpy(want.data(), out_b.data(), out_b.size());

        mk_rope_params_t rp{};
        rp.style = v.style;
        rp.head_dim = v.head_dim;
        rp.rope_dim = v.rope_dim;
        rp.rope_base = v.rope_base;
        rp.freq_scale = 1.0;
        rp.has_k_norm_after_rope = 0;

        T_CHECK(mk_rope_rebase_keys_f32(keys.data(), v.n_vecs, v.delta_pos, &rp) == MK_OK);
        for (size_t i = 0; i < nel; ++i) {
            T_CHECK(std::fabs(keys[i] - want[i]) < 1e-6f);
        }
        // Unrotated coordinates MUST be preserved bit-for-bit.
        for (size_t k = 0; k < v.n_vecs; ++k) {
            for (size_t j = v.unrot_a0; j < v.unrot_a1; ++j) {
                T_CHECK(std::memcmp(&keys[k * v.head_dim + j], &orig[k * v.head_dim + j], sizeof(float)) == 0);
            }
            for (size_t j = v.unrot_b0; j < v.unrot_b1; ++j) {
                T_CHECK(std::memcmp(&keys[k * v.head_dim + j], &orig[k * v.head_dim + j], sizeof(float)) == 0);
            }
        }
        // Post-RoPE K-norm guard MUST fail closed for delta_pos != 0.
        rp.has_k_norm_after_rope = 1;
        T_CHECK(mk_rope_rebase_keys_f32(keys.data(), v.n_vecs, v.delta_pos, &rp) == MK_ERR_UNSUPPORTED);
    }
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 4. Security, Provenance, HMAC-SHA256, Confined POSIX I/O, and Prefix-Cache Salt Isolation
// -------------------------------------------------------------------------------------------------------------

void test_security_and_filesystem(const std::filesystem::path & conf) {
    // 4a. Golden HMAC manifest vector
    const auto gm = read_raw_file(conf / "security/golden_manifest.json");
    T_CHECK(!gm.empty());
    const char * golden_key = "mindfall-hmac-golden-key";
    T_CHECK(mk_verify_manifest_json_hmac(gm.data(), gm.size(),
                                         reinterpret_cast<const uint8_t *>(golden_key),
                                         std::strlen(golden_key)) == MK_OK);
    T_CHECK(mk_verify_manifest_json_hmac(gm.data(), gm.size(),
                                         reinterpret_cast<const uint8_t *>("wrong-hmac-key"), 14) ==
            MK_ERR_HMAC_MISMATCH);
    T_CHECK(mk_verify_manifest_json_hmac(gm.data(), gm.size(),
                                         reinterpret_cast<const uint8_t *>(""), 0) != MK_OK);

    // 4b. Complete bound provenance bundle (positive + negative security cases)
    q4::mongrelkv_policy pol;
    pol.allowed_dirs.push_back(conf.string());
    pol.hmac_key = "mongrelkv-conformance-bundle-key";
    pol.require_hmac = true;
    pol.expected_system_prompt_sha256 = "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
    pol.require_system_prompt_sha256 = true;
    pol.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
    pol.require_base_fingerprint = true;
    pol.expected_is_oscar_rv_folded = 1;

    q4::mongrelkv_load_request req;
    req.page_path = "security/bound_page.mkkv";
    req.check_crc32 = true;
    req.expected_crc32 = 1280629799u;
    req.expected_sha256 = "99fa206f7fbf42d3295463ea38b1cf5718bf473bd01eb88b2a16c18ae519b746";
    q4::mongrelkv_loaded_page loaded;
    std::string err;
    T_CHECK_MSG(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::ok, err);
    T_CHECK(loaded.provenance.present && loaded.provenance.hmac_verified && loaded.provenance.raw_verified);
    T_CHECK(loaded.provenance.is_oscar_rv_folded);
    T_CHECK(loaded.isolation_salt.rfind("mongrelkv:", 0) == 0);

    // Negative: wrong HMAC key
    {
        auto p2 = pol;
        p2.hmac_key = "wrong-hmac-key";
        T_CHECK(q4::mongrelkv_load_and_verify(p2, req, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Negative: wrong system_prompt_sha256
    {
        auto p2 = pol;
        p2.expected_system_prompt_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        T_CHECK(q4::mongrelkv_load_and_verify(p2, req, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Negative: wrong vo_basis_sha256
    {
        auto p2 = pol;
        p2.expected_base_fingerprint = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";
        T_CHECK(q4::mongrelkv_load_and_verify(p2, req, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Negative: wrong is_oscar_rv_folded
    {
        auto p2 = pol;
        p2.expected_is_oscar_rv_folded = 0;
        T_CHECK(q4::mongrelkv_load_and_verify(p2, req, loaded, err) == q4::mongrelkv_status::security_violation);
    }

    // 4c. Filesystem confinement + manifest-less bypass + missing .raw + string bool coercion + FIFO
    namespace fs = std::filesystem;
    const fs::path tmp = make_temp_dir("sec");
    T_CHECK(!tmp.empty());
    struct dir_cleaner {
        fs::path p;
        ~dir_cleaner() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleaner{tmp};

    const fs::path allow_dir = tmp / "allowed";
    const fs::path outside_dir = tmp / "outside";
    fs::create_directories(allow_dir / "sub");
    fs::create_directories(outside_dir);

    const auto page_bytes = read_raw_file(conf / "security/bound_page.mkkv");
    T_CHECK(write_raw_file(allow_dir / "nomani.mkkv", page_bytes.data(), page_bytes.size()));
    T_CHECK(write_raw_file(allow_dir / "sub/real.mkkv", page_bytes.data(), page_bytes.size()));
    T_CHECK(write_raw_file(outside_dir / "secret.mkkv", page_bytes.data(), page_bytes.size()));

    // Disabled allowlist fails closed.
    {
        q4::mongrelkv_policy disabled;
        q4::mongrelkv_load_request r;
        r.page_path = "nomani.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(disabled, r, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Manifest-less provenance bypass fails closed.
    {
        q4::mongrelkv_policy p;
        p.allowed_dirs.push_back(allow_dir.string());
        p.expected_system_prompt_sha256 = "e72ee908c9e5a8f5a3f9ff0aa8f17df2d9a840a401d5358cf93d97c440b5ac1b";
        q4::mongrelkv_load_request r;
        r.page_path = "nomani.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(p, r, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Missing .raw sidecar when manifest declares content_hash/checksum fails closed.
    {
        const auto mbytes = read_raw_file(conf / "security/bound_page.manifest.json");
        T_CHECK(write_raw_file(allow_dir / "noraw.mkkv", page_bytes.data(), page_bytes.size()));
        T_CHECK(write_raw_file(allow_dir / "noraw.manifest.json", mbytes.data(), mbytes.size()));
        q4::mongrelkv_policy p;
        p.allowed_dirs.push_back(allow_dir.string());
        q4::mongrelkv_load_request r;
        r.page_path = "noraw.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(p, r, loaded, err) == q4::mongrelkv_status::security_violation);
    }
    // Non-boolean string "false" for is_oscar_rv_folded and enable_thinking=true fail closed.
    {
        const std::string bad_fold =
            "{\"base_fingerprint\":{\"schema\":\"mindfall.base_vo_fingerprint.v2\","
            "\"vo_basis_sha256\":\"19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420\","
            "\"is_oscar_rv_folded\":\"false\"}}";
        T_CHECK(write_raw_file(allow_dir / "badfold.mkkv", page_bytes.data(), page_bytes.size()));
        T_CHECK(write_raw_file(allow_dir / "badfold.manifest.json",
                               reinterpret_cast<const uint8_t *>(bad_fold.data()), bad_fold.size()));
        const std::string bad_think = "{\"enable_thinking\":true}";
        T_CHECK(write_raw_file(allow_dir / "badthink.mkkv", page_bytes.data(), page_bytes.size()));
        T_CHECK(write_raw_file(allow_dir / "badthink.manifest.json",
                               reinterpret_cast<const uint8_t *>(bad_think.data()), bad_think.size()));
        q4::mongrelkv_policy p;
        p.allowed_dirs.push_back(allow_dir.string());
        q4::mongrelkv_load_request r1, r2;
        r1.page_path = "badfold.mkkv";
        r2.page_path = "badthink.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(p, r1, loaded, err) == q4::mongrelkv_status::security_violation);
        T_CHECK(q4::mongrelkv_load_and_verify(p, r2, loaded, err) == q4::mongrelkv_status::security_violation);
    }

    q4::mongrelkv_policy p_allow;
    p_allow.allowed_dirs.push_back(allow_dir.string());

    // Traversal, embedded NUL, and tilde rejected.
    {
        q4::mongrelkv_load_request r;
        r.page_path = "../outside/secret.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(p_allow, r, loaded, err) == q4::mongrelkv_status::security_violation);
        r.page_path = "~/secret.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(p_allow, r, loaded, err) == q4::mongrelkv_status::security_violation);
        r.page_path = std::string("nomani.mkkv\0extra", 17);
        T_CHECK(q4::mongrelkv_load_and_verify(p_allow, r, loaded, err) == q4::mongrelkv_status::security_violation);
    }

#if !defined(_WIN32)
    // Leaf symlink, intra-directory symlink, intermediate directory symlink, and POSIX FIFO rejected!
    T_CHECK(::symlink((outside_dir / "secret.mkkv").c_str(), (allow_dir / "leaf_escape.mkkv").c_str()) == 0);
    T_CHECK(::symlink((allow_dir / "sub/real.mkkv").c_str(), (allow_dir / "intra_link.mkkv").c_str()) == 0);
    T_CHECK(::symlink(outside_dir.c_str(), (allow_dir / "dir_escape").c_str()) == 0);
    T_CHECK(::mkfifo((allow_dir / "hang_fifo.mkkv").c_str(), 0600) == 0);

    for (const char * bad_rel : {"leaf_escape.mkkv", "intra_link.mkkv", "dir_escape/secret.mkkv", "hang_fifo.mkkv"}) {
        q4::mongrelkv_load_request r;
        r.page_path = bad_rel;
        T_CHECK(q4::mongrelkv_load_and_verify(p_allow, r, loaded, err) == q4::mongrelkv_status::security_violation);
    }
#endif

    // Prefix-cache salt isolation & standard caller salt escaping
    const std::string s_a = q4::mongrelkv_compute_cache_salt("tenant-a", 0, "sp1", "bf1", {"pg1"});
    const std::string s_b = q4::mongrelkv_compute_cache_salt("tenant-b", 0, "sp1", "bf1", {"pg1"});
    const std::string s_off = q4::mongrelkv_compute_cache_salt("tenant-a", 64, "sp1", "bf1", {"pg1"});
    T_CHECK(s_a.rfind("mongrelkv:", 0) == 0 && s_a.size() == 10u + 64u);
    T_CHECK(s_a != s_b && s_a != s_off);
    T_CHECK(q4::mongrelkv_escape_standard_salt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef");
    T_CHECK(q4::mongrelkv_escape_standard_salt("ordinary-salt") == "ordinary-salt");

    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 5. Sparse Global-Only MKKV v1/v2 Hydration + RoPE Rebasing + Empty-SWA Unpolluted Attention
// -------------------------------------------------------------------------------------------------------------

void test_sparse_mkkv_and_empty_swa(const std::filesystem::path & conf) {
    // Bolt E4B hybrid Global ({5,11,17,23}, hd=512) + SWA ({0,4,22}, hd=256, window=512) cache.
    const std::vector<q4::sparse_layer_config> cfg = {
        {0,  256, 2, false, 512},
        {4,  256, 2, false, 512},
        {5,  512, 2, true,  0},
        {11, 512, 2, true,  0},
        {17, 512, 2, true,  0},
        {22, 256, 2, false, 512},
        {23, 512, 2, true,  0},
    };
    q4::sparse_kv_cache cache(cfg, 128);

    // Poison SWA layers with prior-tenant data and NaNs across [0, 128) to verify scrubbing!
    for (auto & lb : cache.mutable_layers()) {
        if (!lb.config.is_global) {
            std::fill(lb.k.begin(), lb.k.end(), std::numeric_limits<float>::quiet_NaN());
            std::fill(lb.v.begin(), lb.v.end(), 1337.0f);
            std::fill(lb.populated.begin(), lb.populated.end(), 1u);
        }
    }

    const auto mkkv_v2 = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
    T_CHECK(!mkkv_v2.empty());
    q4::sparse_rope_config rope;
    rope.style = q4::mongrelkv_rope_style::proportional;
    rope.rope_dim = 128;
    rope.rope_base = 1000000.0;
    rope.freq_scale = 1.0;

    const std::string salt = q4::mongrelkv_compute_cache_salt("tenant-a", 64, "", "", {sha256_hex_of(mkkv_v2.data(), mkkv_v2.size())});
    std::string err;

    // Fail-closed RoPE restrictions for non-zero delta_pos:
    {
        auto r_knorm = rope;
        r_knorm.has_k_norm_after_rope = true;
        T_CHECK(cache.hydrate_mkkv(mkkv_v2.data(), mkkv_v2.size(), 64, 0, r_knorm, salt, true, err) ==
                q4::mongrelkv_status::unsupported_architecture);
        auto r_yarn = rope;
        r_yarn.yarn_ext_factor = 1.0;
        T_CHECK(cache.hydrate_mkkv(mkkv_v2.data(), mkkv_v2.size(), 64, 0, r_yarn, salt, true, err) ==
                q4::mongrelkv_status::unsupported_architecture);
        // Scope with local SWA layer (fa_plus_22) MUST reject non-zero delta_pos!
        const auto mkkv_local = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        T_CHECK(cache.hydrate_mkkv(mkkv_local.data(), mkkv_local.size(), 64, 0, rope, salt, true, err) ==
                q4::mongrelkv_status::invalid_request);
    }

    // Hydrate sparse global-only MKKV v2 at pos_offset=64!
    T_CHECK_MSG(cache.hydrate_mkkv(mkkv_v2.data(), mkkv_v2.size(), 64, 0, rope, salt, true, err) ==
                q4::mongrelkv_status::ok, err);
    T_CHECK(cache.seq_len() == 68u);
    T_CHECK(cache.isolation_salt() == salt);
    T_CHECK(cache.swa_skip_spans().size() == 1u);
    T_CHECK(cache.swa_skip_spans()[0].start == 64 && cache.swa_skip_spans()[0].len == 4);

    // Verify SWA layers were scrubbed across [64, 68) (no NaN, no 1337.0f, populated == 0).
    for (const auto & lb : cache.layers()) {
        if (!lb.config.is_global) {
            const size_t stride = (size_t) lb.config.n_kv_heads * lb.config.head_dim;
            for (size_t t = 64; t < 68; ++t) {
                T_CHECK(lb.populated[t] == 0u);
                for (size_t j = 0; j < stride; ++j) {
                    T_CHECK(lb.k[t * stride + j] == 0.0f && lb.v[t * stride + j] == 0.0f);
                }
            }
        }
    }

    // Append 2 continuation tokens at positions 68 and 69 to SWA layer 22 (cleanly ignoring [0, 64) by resetting them
    // to unpopulated, simulating a clean empty-SWA continuation after sparse global hydration at pos_offset=64).
    for (auto & lb : cache.mutable_layers()) {
        if (!lb.config.is_global) {
            for (size_t t = 0; t < 64; ++t) lb.populated[t] = 0u;
        }
    }
    const size_t swa_stride = 2u * 256u;
    std::vector<float> k68(swa_stride, 0.25f), v68(swa_stride, 1.0f);
    std::vector<float> k69(swa_stride, 0.50f), v69(swa_stride, 3.0f);
    T_CHECK(cache.append_token_kv(22, k68.data(), v68.data(), swa_stride));
    cache.advance_seq_len(69);
    T_CHECK(cache.append_token_kv(22, k69.data(), v69.data(), swa_stride));
    cache.advance_seq_len(70);

    // SWA layer 22 visible positions at query_pos=69 MUST be ONLY {68, 69} — ZERO skipped slots in [64, 68)!
    const auto swa_vis = cache.visible_positions(22, 69);
    T_CHECK(swa_vis.size() == 2u && swa_vis[0] == 68 && swa_vis[1] == 69);
    // Global layer 23 visible positions at query_pos=69 MUST include the 4 hydrated MKKV tokens {64,65,66,67}!
    const auto glob_vis = cache.visible_positions(23, 69);
    T_CHECK(glob_vis.size() == 4u && glob_vis[0] == 64 && glob_vis[3] == 67);

    // Verify SWA attention output has ZERO denominator dilution from skipped [64, 68):
    // with uniform q=1.0, k68=0.25, k69=0.50, v68=1.0, v69=3.0 -> exact 2-token softmax over {68, 69}!
    std::vector<float> q_swa(256, 1.0f), out_swa;
    T_CHECK_MSG(cache.attend_head(22, 0, 69, q_swa.data(), out_swa, err), err);
    const double s68 = 256.0 * 0.25 / std::sqrt(256.0);
    const double s69 = 256.0 * 0.50 / std::sqrt(256.0);
    const double w68 = std::exp(s68 - s69) / (std::exp(s68 - s69) + 1.0);
    const double w69 = 1.0 / (std::exp(s68 - s69) + 1.0);
    const float expected_v = (float) (w68 * 1.0 + w69 * 3.0);
    for (float x : out_swa) {
        T_CHECK(std::fabs(x - expected_v) < 1e-5f);
    }

    // Two-phase atomicity: injecting NaN MKKV fails closed and leaves existing global layer 23 untouched!
    const auto nan_mkkv = read_raw_file(conf / "negative/mkkv_nan_bf16.mkkv");
    std::vector<float> snap_k23;
    for (const auto & lb : cache.layers()) {
        if (lb.config.layer_id == 23) snap_k23 = lb.k;
    }
    T_CHECK(cache.hydrate_mkkv(nan_mkkv.data(), nan_mkkv.size(), 64, 0, rope, salt, true, err) !=
            q4::mongrelkv_status::ok);
    for (const auto & lb : cache.layers()) {
        if (lb.config.layer_id == 23) T_CHECK(lb.k == snap_k23);
    }
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 6. Real End-to-End Qwen4 MHSP v1/v2 Hydration, Logit Parity, Atomicity, Isolation & Serve Protocol
// -------------------------------------------------------------------------------------------------------------

// Blocking in-memory pipe streambuf so serve_session can process GEN -> DONE interactively before QUIT.
class mem_pipe_buf final : public maya::exec::InterruptibleStreamBuf {
  public:
    void interrupt_read() noexcept override {
        try {
            close();
        } catch (...) {
        }
    }
    void push(const std::string & s) {
        std::lock_guard<std::mutex> lk(mu_);
        for (char c : s) q_.push_back(c);
        cv_.notify_all();
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu_);
        closed_ = true;
        cv_.notify_all();
    }
    std::string read_line() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            auto it = std::find(q_.begin(), q_.end(), '\n');
            if (it != q_.end()) {
                std::string line(q_.begin(), it);
                q_.erase(q_.begin(), it + 1);
                return line;
            }
            if (closed_) {
                std::string rest(q_.begin(), q_.end());
                q_.clear();
                return rest;
            }
            cv_.wait(lk);
        }
    }

  protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return !q_.empty() || closed_; });
        if (q_.empty()) return traits_type::eof();
        ch_ = q_.front();
        q_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }
    int_type overflow(int_type c) override {
        if (traits_type::eq_int_type(c, traits_type::eof())) return traits_type::not_eof(c);
        std::lock_guard<std::mutex> lk(mu_);
        q_.push_back(traits_type::to_char_type(c));
        cv_.notify_all();
        return c;
    }
    std::streamsize xsputn(const char * s, std::streamsize n) override {
        std::lock_guard<std::mutex> lk(mu_);
        for (std::streamsize i = 0; i < n; ++i) q_.push_back(s[i]);
        cv_.notify_all();
        return n;
    }

  private:
    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<char>        q_;
    bool                    closed_ = false;
    char                    ch_ = 0;
};

int32_t argmax_of(const std::vector<float> & logits) {
    int32_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
        if (logits[i] > logits[(size_t) best]) best = (int32_t) i;
    }
    return best;
}

double cosine_sim(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * (double) b[i];
        na += (double) a[i] * (double) a[i];
        nb += (double) b[i] * (double) b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

void test_real_qwen4_mhsp_e2e(const std::filesystem::path & conf) {
    namespace fs = std::filesystem;
    const fs::path gguf_path = fs::path("bench/qwen4moe/q4tiny-full.gguf");
    std::error_code ec;
    if (!fs::exists(gguf_path, ec)) {
        std::printf("  [skip] %s absent; run tools/qwen4/make_tiny_gguf.py to enable live Qwen4 GGUF E2E\n",
                    gguf_path.string().c_str());
        return;
    }

    auto mdl = q4::model::load(gguf_path.string());
    const q4::hparams & hp = mdl->hp();

    q4::cpu_backend_options bo;
    bo.n_threads = 2;
    bo.n_ctx = 128;
    bo.n_seq_max = 4;
    bo.mtp = mdl->has_mtp();
    auto be = q4::make_cpu_backend(*mdl, bo);

    const std::vector<int32_t> prefix = {3, 7, 11, 15, 19, 23};
    const std::vector<int32_t> cont   = {27, 31};
    std::vector<int32_t> full_ids = prefix;
    full_ids.insert(full_ids.end(), cont.begin(), cont.end());

    // 6a. Ground-truth normal prefill: prefix -> capture Q4RS, then append continuation -> ground-truth logits.
    const int32_t s_ref = be->seq_new();
    {
        q4::seq_input in;
        in.n = (int64_t) prefix.size();
        in.tokens = prefix.data();
        q4::append_options ao;
        ao.logits = q4::logits_mode::none;
        be->append(s_ref, in, ao);
    }
    std::vector<uint8_t> q4rs_prefix;
    be->seq_write(s_ref, q4rs_prefix);

    std::vector<float> gt_logits;
    {
        q4::seq_input in;
        in.n = (int64_t) cont.size();
        in.tokens = cont.data();
        q4::append_options ao;
        ao.logits = q4::logits_mode::last;
        ao.logits_out = &gt_logits;
        be->append(s_ref, in, ao);
    }
    const int32_t gt_top = argmax_of(gt_logits);

    // 6b. Extract MHSP v1 (FP32 GDN, F16 KV), MHSP v2 Int8Group32 (Q8_0 KV), and MHSP v2 Bf16 (F16 KV),
    // write them to an allowlisted directory, hydrate into fresh sequences, and verify continuation logit parity!
    const fs::path tmp = make_temp_dir("q4e2e");
    T_CHECK(!tmp.empty());
    struct dir_cleaner {
        fs::path p;
        ~dir_cleaner() {
            std::error_code e;
            fs::remove_all(p, e);
        }
    } cleaner{tmp};

    uint8_t model_fp[32], tok_fp[32], adapter_fp[32];
    std::memset(model_fp, 0x11, 32);
    std::memset(tok_fp, 0x22, 32);
    std::memset(adapter_fp, 0x00, 32);

    struct variant {
        const char * name;
        uint8_t      kv_type;
        int          rec_quant;
        double       min_cosine;
    };
    const variant vars[] = {
        {"prefix_v1_f16.mhsp",    MK_HYBRID_KV_F16,  0, 0.9999},
        {"prefix_v2_i8_q8.mhsp",  MK_HYBRID_KV_Q8_0, 1, 0.9990},
        {"prefix_v2_bf16.mhsp",   MK_HYBRID_KV_F16,  2, 0.9998},
    };

    q4::mongrelkv_policy pol;
    pol.allowed_dirs.push_back(tmp.string());
    {
        char mhex[65], thex[65], ahex[65];
        mk_hex_encode(model_fp, 32, mhex);
        mk_hex_encode(tok_fp, 32, thex);
        mk_hex_encode(adapter_fp, 32, ahex);
        pol.expected_model_fingerprint = mhex;
        pol.expected_tokenizer_fingerprint = thex;
        pol.expected_adapter_fingerprint = ahex;
    }

    size_t v1_bytes = 0, v2_i8_bytes = 0;
    for (const auto & v : vars) {
        std::vector<uint8_t> mhsp_blob;
        std::string err;
        T_CHECK_MSG(q4::mongrelkv_q4rs_to_mhsp(
                        q4rs_prefix.data(), q4rs_prefix.size(), hp, be->info().kv_type, be->info().mtp,
                        (uint32_t) be->info().n_ctx, v.kv_type, v.rec_quant,
                        model_fp, tok_fp, adapter_fp, mhsp_blob, err) == q4::mongrelkv_status::ok,
                    err);
        if (v.rec_quant == 0) v1_bytes = mhsp_blob.size();
        if (v.rec_quant == 1) v2_i8_bytes = mhsp_blob.size();
        T_CHECK(write_raw_file(tmp / v.name, mhsp_blob.data(), mhsp_blob.size()));

        const int32_t s_hyd = be->seq_new();
        q4::mongrelkv_load_request req;
        req.page_path = v.name;
        req.tenant_id = "tenant-e2e";
        req.check_crc32 = true;
        req.expected_crc32 = mk_crc32(mhsp_blob.data(), mhsp_blob.size());
        const auto inj = q4::mongrelkv_inject_q4_backend(*be, s_hyd, hp, pol, req);
        T_CHECK_MSG(inj.status == q4::mongrelkv_status::ok, inj.error);
        T_CHECK(inj.n_tokens == (uint32_t) prefix.size());
        T_CHECK(inj.prefix_tokens == prefix);

        std::vector<float> hyd_logits;
        q4::seq_input cin;
        cin.n = (int64_t) cont.size();
        cin.tokens = cont.data();
        q4::append_options cao;
        cao.logits = q4::logits_mode::last;
        cao.logits_out = &hyd_logits;
        be->append(s_hyd, cin, cao);

        const double cos = cosine_sim(gt_logits, hyd_logits);
        T_CHECK(cos >= v.min_cosine);
        T_CHECK(argmax_of(hyd_logits) == gt_top);
        be->seq_free(s_hyd);
    }
    T_CHECK(v2_i8_bytes < v1_bytes);  // v2 Int8Group32 compresses recurrent state!

    // 6c. Fail-closed UnsupportedArchitecture for CHSP and MKKV on live Qwen4 GDN backend + two-phase atomicity.
    {
        const auto chsp_b = read_raw_file(conf / "positive/chsp_v2_int8_g32.chsp");
        const auto mkkv_b = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        T_CHECK(write_raw_file(tmp / "cascade.chsp", chsp_b.data(), chsp_b.size()));
        T_CHECK(write_raw_file(tmp / "bolt.mkkv", mkkv_b.data(), mkkv_b.size()));

        std::vector<uint8_t> before_state;
        be->seq_write(s_ref, before_state);

        q4::mongrelkv_policy p_open;
        p_open.allowed_dirs.push_back(tmp.string());
        q4::mongrelkv_load_request rc, rm;
        rc.page_path = "cascade.chsp";
        rm.page_path = "bolt.mkkv";

        const auto res_c = q4::mongrelkv_inject_q4_backend(*be, s_ref, hp, p_open, rc);
        T_CHECK(res_c.status == q4::mongrelkv_status::unsupported_architecture);
        const auto res_m = q4::mongrelkv_inject_q4_backend(*be, s_ref, hp, p_open, rm);
        T_CHECK(res_m.status == q4::mongrelkv_status::unsupported_architecture);

        // Live s_ref state must be byte-identical after rejected injections!
        std::vector<uint8_t> after_state;
        be->seq_write(s_ref, after_state);
        T_CHECK(before_state == after_state);
    }

    // 6d. Prefix / slot / SSD (Q4CV) cache isolation via q4::convo!
    {
        q4::convo_options co;
        co.points_max = 4;
        co.keep_max = 2;
        co.keep_min = 2;
        co.file = (tmp / "slots.q4cv").string();
        co.key = "test-isolation-key";
        q4::convo cv(*be, co, nullptr);

        const std::string salt = q4::mongrelkv_compute_cache_salt("tenant-a", 0, "", "", {"0000000000000000000000000000000000000000000000000000000000000001"});
        cv.inject_mongrel_kv(prefix, q4rs_prefix, salt);
        T_CHECK(cv.isolation_salt() == salt);
        T_CHECK(cv.injected_prefix_len() == (int64_t) prefix.size());

        // Pinning & saving MUST NOT persist a MongrelKV-isolated conversation!
        cv.keep();
        cv.save();
        {
            q4::convo cv2(*be, co, nullptr);
            cv2.load();
            T_CHECK(cv2.kept() == 0u);
        }

        // Standard text request with the EXACT SAME token IDs MUST NOT alias or reuse the injected state!
        std::vector<int64_t> snaps;
        const int64_t std_reused = cv.prepare(full_ids, q4::convo_marks{}, snaps, false);
        T_CHECK(std_reused == 0);
        T_CHECK(cv.isolation_salt().empty());
        T_CHECK(cv.kept() == 0u);
    }

    // 6e. End-to-end q4::serve_session stdio protocol test!
    {
        std::string ids_csv;
        for (size_t i = 0; i < full_ids.size(); ++i) {
            if (i) ids_csv += ",";
            ids_csv += std::to_string(full_ids[i]);
        }

        auto run_interactive = [&](const q4::serve_options & so, const std::vector<std::string> & reqs,
                                   std::string & all_out) -> int {
            mem_pipe_buf in_buf, out_buf;
            std::istream in(&in_buf);
            std::ostream out(&out_buf);
            std::ostringstream log;
            int rc = -1;
            std::thread worker([&] {
                q4::serve_session sess(*be, so, in, out, log);
                rc = sess.run();
                out_buf.close();
            });
            // Wait for READY
            for (;;) {
                const std::string line = out_buf.read_line();
                all_out += line + "\n";
                if (line.rfind("READY ", 0) == 0 || line.empty()) break;
            }
            for (const std::string & req_line : reqs) {
                in_buf.push(req_line + "\n");
                for (;;) {
                    const std::string line = out_buf.read_line();
                    all_out += line + "\n";
                    if (line.rfind("DONE ", 0) == 0 || line.empty()) break;
                }
            }
            in_buf.push("QUIT\n");
            in_buf.close();
            worker.join();
            return rc;
        };

        // With MongrelKV enabled: INFO advertises mongrel_kv=1, valid MHSP injects with reused==6,
        // traversal and mismatched fingerprint fail closed with security_violation,
        // and MKKV / CHSP fail closed with unsupported_architecture.
        q4::serve_options so;
        so.n_ctx = 128;
        so.mongrelkv = pol;
        so.model_hp = &hp;

        // [P2] Corrupt/NaN MKKV in serve_session must report invalid_request (not unsupported_architecture).
        const auto nan_mkkv = read_raw_file(conf / "negative/mkkv_nan_bf16.mkkv");
        T_CHECK(write_raw_file(tmp / "nan.mkkv", nan_mkkv.data(), nan_mkkv.size()));

        std::string out_s;
        const int rc1 = run_interactive(
            so,
            {
                "GEN 2 temperature=0 mongrel_kv_path=prefix_v1_f16.mhsp mongrel_kv_tenant=alice " + ids_csv,
                "GEN 2 temperature=0 mongrel_kv_path=prefix_v1_f16.mhsp mongrel_kv_tenant=org%2Fteam-a " + ids_csv,
                "GEN 2 temperature=0 mongrel_kv_path=prefix_v1_f16.mhsp mongrel_kv_tenant=bad%00id " + ids_csv,
                "GEN 2 temperature=0 mongrel_kv_path=../escape.mhsp " + ids_csv,
                "GEN 2 temperature=0 mongrel_kv_path=cascade.chsp " + ids_csv,
                "GEN 2 temperature=0 mongrel_kv_path=bolt.mkkv " + ids_csv,
            },
            out_s);
        T_CHECK(rc1 == 0);
        T_CHECK_MSG(out_s.find("mongrel_kv=1") != std::string::npos, out_s);
        T_CHECK_MSG(out_s.find("T " + std::to_string(gt_top) + "\n") != std::string::npos, out_s);
        T_CHECK_MSG(out_s.find(" 6 0 0\n") != std::string::npos, out_s);  // DONE field 8: reused == 6!
        T_CHECK_MSG(out_s.find("ERR ") != std::string::npos && out_s.find("tenant id") != std::string::npos, out_s);
        T_CHECK_MSG(out_s.find("ERR mongrel_kv:security_violation: MongrelKV path rejected") != std::string::npos, out_s);
        T_CHECK_MSG(out_s.find("ERR mongrel_kv:security_violation: hybrid envelope model_fingerprint mismatch") != std::string::npos, out_s);
        T_CHECK_MSG(out_s.find("ERR mongrel_kv:security_violation: MKKV manifest model_fingerprint missing or mismatch") != std::string::npos, out_s);

        // [P2] Parallel slot picker must NEVER prefix-match standard requests against a MongrelKV-isolated slot!
        {
            q4::serve_options so_par = so;
            so_par.parallel = 2;
            std::string par_out;
            mem_pipe_buf in_buf, out_buf;
            std::istream in(&in_buf);
            std::ostream out(&out_buf);
            std::ostringstream log;
            int rc_par = -1;
            std::thread worker([&] {
                q4::serve_session sess(*be, so_par, in, out, log);
                rc_par = sess.run();
                out_buf.close();
            });
            for (;;) {
                const std::string line = out_buf.read_line();
                par_out += line + "\n";
                if (line.rfind("READY ", 0) == 0 || line.empty()) break;
            }
            auto send_and_wait = [&](const std::string & cmd) -> std::string {
                in_buf.push(cmd + "\n");
                std::string chunk;
                for (;;) {
                    const std::string line = out_buf.read_line();
                    chunk += line + "\n";
                    if (line.rfind("DONE ", 0) == 0 || line.rfind("ERR ", 0) == 0 || line.empty()) break;
                }
                return chunk;
            };
            // Req 1: standard request warms slot 0 with full_ids.
            const std::string c1 = send_and_wait("GEN 1 rid=1 temperature=0 " + ids_csv);
            // Req 2: MongrelKV-injected request populates slot 1 (isolated) with same full_ids.
            const std::string c2 = send_and_wait("GEN 1 rid=2 temperature=0 mongrel_kv_path=prefix_v1_f16.mhsp mongrel_kv_tenant=alice " + ids_csv);
            // Req 3: standard request with exact same full_ids MUST reuse slot 0 (standard), NOT isolated slot 1!
            const std::string c3 = send_and_wait("GEN 1 rid=3 temperature=0 " + ids_csv);
            in_buf.push("QUIT\n");
            in_buf.close();
            worker.join();
            T_CHECK(rc_par == 0);
            T_CHECK_MSG(c1.find("DONE 1 ") != std::string::npos, c1);
            T_CHECK_MSG(c2.find("DONE 2 ") != std::string::npos && c2.find(" 6 0 0\n") != std::string::npos, c2);
            // Standard Req 3 reuses slot 0's full prefix (reused >= 6 from standard slot, NOT 0 from isolated slot 1).
            T_CHECK_MSG(c3.find("DONE 3 ") != std::string::npos && c3.find(" 0 0 0\n") == std::string::npos, c3);
        }

        // Without a conflicting fingerprint pin: CHSP & valid MKKV return explicit UnsupportedArchitecture,
        // while corrupt/NaN MKKV reports invalid_request (MKKV parse failed).
        q4::serve_options so_open;
        so_open.n_ctx = 128;
        so_open.mongrelkv.allowed_dirs.push_back(tmp.string());
        so_open.model_hp = &hp;
        std::string out_open;
        T_CHECK(run_interactive(
                    so_open,
                    {
                        "GEN 1 temperature=0 mongrel_kv_path=cascade.chsp " + ids_csv,
                        "GEN 1 temperature=0 mongrel_kv_path=bolt.mkkv " + ids_csv,
                        "GEN 1 temperature=0 mongrel_kv_path=nan.mkkv " + ids_csv,
                    },
                    out_open) == 0);
        T_CHECK_MSG(out_open.find("ERR mongrel_kv:unsupported_architecture: UnsupportedArchitecture: Project Maya does not run Cascade 3") != std::string::npos, out_open);
        T_CHECK_MSG(out_open.find("ERR mongrel_kv:unsupported_architecture: UnsupportedArchitecture: MKKV attention-only pages") != std::string::npos, out_open);
        T_CHECK_MSG(out_open.find("ERR mongrel_kv:invalid_request: MKKV parse failed") != std::string::npos, out_open);

        // With MongrelKV disabled (default): INFO does NOT advertise mongrel_kv=1,
        // and any GEN carrying mongrel_kv_path fails closed!
        q4::serve_options so_off;
        so_off.n_ctx = 128;
        std::string out2_s;
        const int rc2 = run_interactive(
            so_off,
            {"GEN 1 temperature=0 mongrel_kv_path=prefix_v1_f16.mhsp " + ids_csv},
            out2_s);
        T_CHECK(rc2 == 0);
        T_CHECK(out2_s.find("mongrel_kv=1") == std::string::npos);
        T_CHECK_MSG(out2_s.find("ERR mongrel_kv:security_violation:") != std::string::npos, out2_s);
    }

    be->seq_free(s_ref);
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 7. PR-Review Regressions: GDN V-Head Permute (HF-Grouped <-> GGUF-Tiled), HMAC Key File, Closed Schema,
//    Mandatory Page-Digest Binding, Untrusted Page-Dir BFP Rejection, Hybrid Cross-Check, & SWA Scrub
// -------------------------------------------------------------------------------------------------------------

void test_pr_review_regressions(const std::filesystem::path & conf) {
    namespace fs = std::filesystem;
    const fs::path tmp = make_temp_dir("prrev");
    T_CHECK(!tmp.empty());
    struct dir_cleaner {
        fs::path p;
        ~dir_cleaner() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleaner{tmp};

    // 7a. Explicit HF-grouped <-> GGUF-tiled GDN V-head permutation on BOTH gdn_state AND gdn_conv_state!
    //     With Hk=2, Hv=4 (vpk=2): HF-grouped head indices [0,1,2,3] = (qh,v)={(0,0),(0,1),(1,0),(1,1)}
    //     map to GGUF-tiled head indices v*Hk+qh: hf 0->0, hf 1->2, hf 2->1, hf 3->3!
    {
        q4::hparams hp{};
        hp.n_embd = 8;
        hp.hc_mult = 2;
        hp.n_layer = 2;
        hp.head_dim = 8;
        hp.n_head = {2, 2};
        hp.n_head_kv = {1, 1};
        hp.is_recr = {1, 0};
        hp.is_ple = {0, 0};
        hp.compress_ratios = {0, 0};
        hp.kpool = 0;
        hp.indexer_head_size = 0;
        hp.ssm_n_group = 2;     // Hk = 2
        hp.ssm_dt_rank = 4;     // Hv = 4 -> vpk = 2
        hp.ssm_d_state = 4;     // S = 4
        hp.ssm_d_inner = 16;
        hp.ssm_d_conv = 3;      // k1 = 2
        hp.n_vocab = 64;

        const uint32_t n_pos = 2;
        const size_t hk = 2, hv = 4, s = 4, k1 = 2;
        const size_t qk_ch = 2 * hk * s;  // 16
        const size_t cd = qk_ch + hv * s; // 32

        std::vector<int32_t> tok_hist = {5, 9};
        std::vector<float> conv_hf(k1 * cd, 0.0f);
        for (size_t t = 0; t < k1; ++t) {
            for (size_t c = 0; c < qk_ch; ++c) {
                conv_hf[t * cd + c] = 100.0f + (float) (t * 100 + c);
            }
            for (size_t hf_h = 0; hf_h < hv; ++hf_h) {
                for (size_t dv = 0; dv < s; ++dv) {
                    const size_t c = qk_ch + hf_h * s + dv;
                    conv_hf[t * cd + c] = 1000.0f * (float) (hf_h + 1) + 10.0f * (float) t + (float) dv;
                }
            }
        }
        std::vector<float> state_hf(hv * s * s, 0.0f);
        for (size_t hf_h = 0; hf_h < hv; ++hf_h) {
            for (size_t idx = 0; idx < s * s; ++idx) {
                state_hf[hf_h * s * s + idx] = 5000.0f * (float) (hf_h + 1) + (float) idx;
            }
        }
        const size_t kv_bytes = (size_t) n_pos * 1u * 8u * 2u;  // F16
        std::vector<uint8_t> zero_kv(kv_bytes, 0u);
        std::vector<float> last_h(hp.hc_dim(), 0.25f);

        mk_mhsp_page_t mp{};
        std::memcpy(mp.envelope.magic, "MHSP", 4);
        mp.envelope.version = MK_HYBRID_VERSION_V1;
        mp.envelope.n_pos = n_pos;
        mp.envelope.tmax = 32;
        {
            mk_sha256_ctx_t sctx;
            mk_sha256_init(&sctx);
            for (int32_t tk : tok_hist) {
                const uint32_t u = (uint32_t) tk;
                const uint8_t le[4] = {(uint8_t) u, (uint8_t) (u >> 8), (uint8_t) (u >> 16), (uint8_t) (u >> 24)};
                mk_sha256_update(&sctx, le, 4u);
            }
            mk_sha256_final(&sctx, mp.envelope.prefix_token_sha256);
        }
        mp.header.hidden = hp.n_embd;
        mp.header.n_layers = 2;
        mp.header.n_qsa = 1;
        mp.header.n_gdn = 1;
        mp.header.n_kv_heads = 1;
        mp.header.head_dim = 8;
        mp.header.idx_hd = 0;
        mp.header.idx_kpool = 0;
        mp.header.ple_index = 0;
        mp.header.hc = hp.hc_mult;
        mp.header.gdn_nk = hp.ssm_n_group;
        mp.header.gdn_nv = hp.ssm_dt_rank;
        mp.header.gdn_dk = hp.ssm_d_state;
        mp.header.gdn_dv = hp.ssm_d_state;
        mp.header.gdn_dconv = hp.ssm_d_conv;
        mp.header.ple_conv_k = 1;
        mp.header.ple_ngram = 0;
        mp.header.vocab = hp.n_vocab;
        mp.header.kv_type = MK_HYBRID_KV_F16;
        mp.header.has_mtp = 0;
        mp.header.enable_thinking = 0;

        mk_mhsp_layer_t rows[2]{};
        rows[0].row.layer_id = 0;
        rows[0].row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
        rows[0].row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
        rows[0].row.pool_stride = 1;
        rows[0].row.n_pool = n_pos;
        rows[0].gdn_conv_state = conv_hf.data();
        rows[0].gdn_conv_len = conv_hf.size();
        rows[0].gdn_state = state_hf.data();
        rows[0].gdn_state_len = state_hf.size();

        rows[1].row.layer_id = 1;
        rows[1].row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
        rows[1].row.presence = MK_MHSP_PRESENCE_KV;
        rows[1].row.pool_stride = 1;
        rows[1].row.n_pool = n_pos;
        rows[1].k_bytes = zero_kv.data();
        rows[1].v_bytes = zero_kv.data();
        rows[1].kv_bytes_len = zero_kv.size();

        mp.layers = rows;
        mp.n_layer_rows = 2;
        mp.tok_hist = tok_hist.data();
        mp.tok_hist_len = tok_hist.size();
        mp.last_h_nextn = last_h.data();
        mp.last_h_nextn_len = last_h.size();

        uint8_t * wire = nullptr;
        size_t wire_len = 0;
        T_CHECK(mk_mhsp_encode(&mp, MK_RECURRENT_FP32, &wire, &wire_len) == MK_OK);

        std::vector<uint8_t> q4rs;
        std::vector<int32_t> out_tok;
        uint32_t out_nl = 0;
        std::string err;
        q4::mongrelkv_policy pol;
        T_CHECK_MSG(q4::mongrelkv_mhsp_to_q4rs(wire, wire_len, hp, "f32", false, 32, 0, pol,
                                               q4rs, out_tok, out_nl, err) == q4::mongrelkv_status::ok,
                    err);
        mk_free(wire);

        // Parse Q4RS directly to verify GGUF-tiled V-head permutation in BOTH conv [cd, k1] AND ssm [Hv, S, S]!
        size_t off = 4 + 4 + 12 * 8 + 4;       // header
        off += 8 + n_pos * 16 + 4;             // trunk cells + n_attn
        off += 8 + (8 + n_pos * 8 * 4) * 2 + 16; // 1 non-QSA attn layer (nkv + K + V + kraw0 + kpool0)
        off += 4;                              // n_gdn
        uint64_t conv_cnt = 0;
        std::memcpy(&conv_cnt, q4rs.data() + off, 8);
        off += 8;
        T_CHECK(conv_cnt == cd * k1);
        std::vector<float> q4_conv(conv_cnt);
        std::memcpy(q4_conv.data(), q4rs.data() + off, conv_cnt * sizeof(float));
        off += conv_cnt * sizeof(float);

        uint64_t ssm_cnt = 0;
        std::memcpy(&ssm_cnt, q4rs.data() + off, 8);
        off += 8;
        T_CHECK(ssm_cnt == hv * s * s);
        std::vector<float> q4_ssm(ssm_cnt);
        std::memcpy(q4_ssm.data(), q4rs.data() + off, ssm_cnt * sizeof(float));

        // Expected mapping: gguf_h = 0 <- hf_h 0, gguf_h = 1 <- hf_h 2, gguf_h = 2 <- hf_h 1, gguf_h = 3 <- hf_h 3!
        const size_t expected_hf_for_gguf[4] = {0, 2, 1, 3};
        for (size_t gguf_h = 0; gguf_h < 4; ++gguf_h) {
            const size_t hf_h = expected_hf_for_gguf[gguf_h];
            for (size_t idx = 0; idx < s * s; ++idx) {
                T_CHECK(q4_ssm[gguf_h * s * s + idx] == 5000.0f * (float) (hf_h + 1) + (float) idx);
            }
            for (size_t dv = 0; dv < s; ++dv) {
                for (size_t t = 0; t < k1; ++t) {
                    const size_t c = qk_ch + gguf_h * s + dv;
                    T_CHECK(q4_conv[c * k1 + t] == 1000.0f * (float) (hf_h + 1) + 10.0f * (float) t + (float) dv);
                }
            }
        }
        // Q/K channels must NOT be permuted.
        for (size_t c = 0; c < qk_ch; ++c) {
            for (size_t t = 0; t < k1; ++t) {
                T_CHECK(q4_conv[c * k1 + t] == 100.0f + (float) (t * 100 + c));
            }
        }

        // Round-trip Q4RS -> MHSP and confirm exact inverse permutation back to HF-grouped order!
        std::vector<uint8_t> rt_mhsp;
        uint8_t zfp[32]{};
        T_CHECK_MSG(q4::mongrelkv_q4rs_to_mhsp(q4rs.data(), q4rs.size(), hp, "f32", false, 32,
                                               MK_HYBRID_KV_F16, 0, zfp, zfp, zfp, rt_mhsp, err) ==
                        q4::mongrelkv_status::ok,
                    err);
        mk_mhsp_page_t rt{};
        T_CHECK(mk_mhsp_decode(rt_mhsp.data(), rt_mhsp.size(), &rt) == MK_OK);
        T_CHECK(rt.layers[0].gdn_state_len == state_hf.size());
        T_CHECK(rt.layers[0].gdn_conv_len == conv_hf.size());
        for (size_t i = 0; i < state_hf.size(); ++i) T_CHECK(rt.layers[0].gdn_state[i] == state_hf[i]);
        for (size_t i = 0; i < conv_hf.size(); ++i) T_CHECK(rt.layers[0].gdn_conv_state[i] == conv_hf[i]);
        mk_mhsp_page_free(&rt);
    }

#if !defined(_WIN32)
    // 7b. Hardened mongrelkv_read_hmac_key_file: 0600 ok; 0644, symlink, FIFO -> security_violation.
    {
        const fs::path key_ok = tmp / "hmac_ok.key";
        const std::string kv = "secret-key\n";
        T_CHECK(write_raw_file(key_ok, reinterpret_cast<const uint8_t *>(kv.data()), kv.size()));
        T_CHECK(::chmod(key_ok.c_str(), 0600) == 0);
        std::string out_k, err;
        T_CHECK_MSG(q4::mongrelkv_read_hmac_key_file(key_ok.string(), out_k, err) == q4::mongrelkv_status::ok, err);
        T_CHECK(out_k == "secret-key");

        const fs::path key_644 = tmp / "hmac_644.key";
        T_CHECK(write_raw_file(key_644, reinterpret_cast<const uint8_t *>(kv.data()), kv.size()));
        T_CHECK(::chmod(key_644.c_str(), 0644) == 0);
        T_CHECK(q4::mongrelkv_read_hmac_key_file(key_644.string(), out_k, err) ==
                q4::mongrelkv_status::security_violation);

        const fs::path key_sym = tmp / "hmac_sym.key";
        T_CHECK(::symlink(key_ok.c_str(), key_sym.c_str()) == 0);
        T_CHECK(q4::mongrelkv_read_hmac_key_file(key_sym.string(), out_k, err) ==
                q4::mongrelkv_status::security_violation);

        const fs::path key_fifo = tmp / "hmac_fifo.key";
        T_CHECK(::mkfifo(key_fifo.c_str(), 0600) == 0);
        T_CHECK(q4::mongrelkv_read_hmac_key_file(key_fifo.string(), out_k, err) ==
                q4::mongrelkv_status::security_violation);
    }
#endif

    // 7c. Closed manifest schema, untrusted page-dir mindfall_base_fingerprint.json rejection,
    //     Mandatory Page-Digest Binding under HMAC, and hybrid envelope<->manifest cross-check!
    {
        const fs::path allow = tmp / "allow";
        fs::create_directories(allow);
        const auto mkkv_b = read_raw_file(conf / "security/bound_page.mkkv");
        const auto bfp_b  = read_raw_file(conf / "security/mindfall_base_fingerprint.json");
        T_CHECK(write_raw_file(allow / "mindfall_base_fingerprint.json", bfp_b.data(), bfp_b.size()));

        auto write_mkkv_case = [&](const char * stem, const std::string & mjson) {
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".mkkv"), mkkv_b.data(), mkkv_b.size()));
            T_CHECK(write_raw_file(allow / (std::string(stem) + ".manifest.json"),
                                   reinterpret_cast<const uint8_t *>(mjson.data()), mjson.size()));
        };
        write_mkkv_case("unknown_key", "{\"enable_thinking\":false,\"unsigned_alias\":\"x\"}");
        write_mkkv_case("no_bfp_dir_fallback", "{\"enable_thinking\":false}");

        q4::mongrelkv_policy pol;
        pol.allowed_dirs.push_back(allow.string());
        q4::mongrelkv_load_request req;
        q4::mongrelkv_loaded_page loaded;
        std::string err;

        req.page_path = "unknown_key.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::security_violation);

        // Untrusted page-dir mindfall_base_fingerprint.json MUST NOT satisfy require_base_fingerprint!
        q4::mongrelkv_policy pol_bfp = pol;
        pol_bfp.require_base_fingerprint = true;
        pol_bfp.expected_base_fingerprint = "19bc4da26d8ec113e3c5dc42dca2cc9227f249accc8e9dbc021266ee3687d420";
        req.page_path = "no_bfp_dir_fallback.mkkv";
        T_CHECK(q4::mongrelkv_load_and_verify(pol_bfp, req, loaded, err) == q4::mongrelkv_status::security_violation);

        // Mandatory Page-Digest Binding under HMAC: unbound_hmac_manifest.json MUST fail closed!
        if (fs::is_regular_file(conf / "security/unbound_hmac_manifest.json")) {
            const auto ub = read_raw_file(conf / "security/unbound_hmac_manifest.json");
            const auto raw = read_raw_file(conf / "security/bound_page.raw");
            T_CHECK(write_raw_file(allow / "unbound.mkkv", mkkv_b.data(), mkkv_b.size()));
            T_CHECK(write_raw_file(allow / "unbound.raw", raw.data(), raw.size()));
            T_CHECK(write_raw_file(allow / "unbound.manifest.json", ub.data(), ub.size()));
            q4::mongrelkv_policy pol_ub = pol;
            pol_ub.hmac_key = "mongrelkv-conformance-bundle-key";
            pol_ub.require_hmac = true;
            req.page_path = "unbound.mkkv";
            T_CHECK(q4::mongrelkv_load_and_verify(pol_ub, req, loaded, err) == q4::mongrelkv_status::security_violation);
        }

        // Hybrid MHSP envelope<->manifest cross-check (n_pos, family, model_fingerprint, captured_token_origin).
        const auto mhsp_b = read_raw_file(conf / "positive/mhsp_v1.mhsp");
        mk_mhsp_page_t mp{};
        T_CHECK(mk_mhsp_decode(mhsp_b.data(), mhsp_b.size(), &mp) == MK_OK);
        char mhex[65], thex[65], ahex[65], phex[65];
        mk_hex_encode(mp.envelope.model_fingerprint, 32, mhex);
        mk_hex_encode(mp.envelope.tokenizer_fingerprint, 32, thex);
        mk_hex_encode(mp.envelope.adapter_fingerprint, 32, ahex);
        mk_hex_encode(mp.envelope.prefix_token_sha256, 32, phex);
        const uint32_t n_pos = mp.envelope.n_pos;
        const uint32_t tmax = mp.envelope.tmax;
        mk_mhsp_page_free(&mp);

        const std::string raw_txt = "maya hybrid raw";
        uint8_t raw_sha[32], comb_sha[32];
        mk_sha256(reinterpret_cast<const uint8_t *>(raw_txt.data()), raw_txt.size(), raw_sha);
        mk_combined_page_checksum(reinterpret_cast<const uint8_t *>(raw_txt.data()), raw_txt.size(),
                                  mhsp_b.data(), mhsp_b.size(), comb_sha);
        char raw_hex[65], comb_hex[65];
        mk_hex_encode(raw_sha, 32, raw_hex);
        mk_hex_encode(comb_sha, 32, comb_hex);

        auto write_hyb = [&](const std::string & stem, uint32_t mf_npos, const char * fam,
                             const char * mf_model, int mf_origin) {
            T_CHECK(write_raw_file(allow / (stem + ".mhsp"), mhsp_b.data(), mhsp_b.size()));
            T_CHECK(write_raw_file(allow / (stem + ".raw"),
                                   reinterpret_cast<const uint8_t *>(raw_txt.data()), raw_txt.size()));
            const std::string mf =
                std::string("{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,") +
                "\"principal_scope\":[1,1],\"policy_generation\":1,\"transaction_generation\":1," +
                "\"valid_from_ts\":0,\"valid_to_ts\":0,\"content_hash\":\"" + raw_hex + "\"," +
                "\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"" + thex + "\"," +
                "\"token_ids\":[],\"byte_token_map\":[],\"embedder_fingerprint\":\"\"," +
                "\"representation_kind\":\"qwen4_hybrid_state\",\"model_fingerprint\":\"" + mf_model + "\"," +
                "\"adapter_fingerprint\":\"" + ahex + "\",\"layer_set\":[],\"shape\":[]," +
                "\"dtype\":\"fp32\",\"quantization\":\"none\",\"position_contract\":\"prefix_only\"," +
                "\"payload_reference\":\"" + stem + ".mhsp\",\"checksum\":\"" + comb_hex + "\"," +
                "\"manifest_schema\":1,\"prefix_token_sha256\":\"" + phex + "\"," +
                "\"n_pos\":" + std::to_string(mf_npos) + ",\"tmax\":" + std::to_string(tmax) +
                ",\"enable_thinking\":false,\"family\":\"" + fam + "\"" +
                (mf_origin != 0 ? ",\"captured_token_origin\":" + std::to_string(mf_origin) : "") + "}";
            T_CHECK(write_raw_file(allow / (stem + ".manifest.json"),
                                   reinterpret_cast<const uint8_t *>(mf.data()), mf.size()));
        };

        write_hyb("hyb_ok", n_pos, "qwen4", mhex, 0);
        req.page_path = "hyb_ok.mhsp";
        T_CHECK_MSG(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::ok, err);

        write_hyb("hyb_bad_npos", n_pos + 5u, "qwen4", mhex, 0);
        req.page_path = "hyb_bad_npos.mhsp";
        T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::security_violation);

        write_hyb("hyb_bad_fam", n_pos, "cascade", mhex, 0);
        req.page_path = "hyb_bad_fam.mhsp";
        T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::security_violation);

        write_hyb("hyb_bad_orig", n_pos, "qwen4", mhex, 7);
        req.page_path = "hyb_bad_orig.mhsp";
        T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) == q4::mongrelkv_status::security_violation);
    }

    // 7d. sparse_kv_cache: overflow guard, local-SWA pos_offset > 0 when delta_pos == 0,
    //     and cross-tenant SWA scrubbing across [0, pos_offset)!
    {
        const std::vector<q4::sparse_layer_config> cfg = {
            {0,  256, 2, false, 512},
            {5,  512, 2, true,  0},
            {11, 512, 2, true,  0},
            {17, 512, 2, true,  0},
            {22, 256, 2, false, 512},
            {23, 512, 2, true,  0},
        };
        q4::sparse_kv_cache cache(cfg, 64);
        const auto mkkv_v2 = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        const auto mkkv_local = read_raw_file(conf / "positive/mkkv_v1_fa_plus_22_int4.mkkv");
        q4::sparse_rope_config rope;
        rope.style = q4::mongrelkv_rope_style::proportional;
        rope.rope_dim = 128;
        std::string err;

        // Overflow guard on INT64_MAX
        T_CHECK(cache.hydrate_mkkv(mkkv_v2.data(), mkkv_v2.size(), std::numeric_limits<int64_t>::max(), 0,
                                   rope, "mongrelkv:a", true, err) == q4::mongrelkv_status::invalid_request);
        // Local SWA with pos_offset == 4 and captured_token_origin == 4 (delta_pos == 0!) MUST still fail closed!
        T_CHECK(cache.hydrate_mkkv(mkkv_local.data(), mkkv_local.size(), 4, 4,
                                   rope, "mongrelkv:a", false, err) == q4::mongrelkv_status::invalid_request);

        // Cross-tenant reuse: poison BOTH SWA layer 0 AND global layer 23 across [0, 8), then hydrate
        // with a new tenant salt at pos_offset=4 -> [0, 4) MUST be scrubbed in BOTH SWA and global layers!
        auto & l0 = cache.mutable_layers()[0];
        std::fill(l0.k.begin(), l0.k.begin() + 8 * 512, 42.0f);
        std::fill(l0.v.begin(), l0.v.begin() + 8 * 512, -99.0f);
        for (size_t i = 0; i < 8; ++i) l0.populated[i] = 1u;
        auto & l23 = cache.mutable_layers()[4];
        std::fill(l23.k.begin(), l23.k.begin() + 8 * 1024, 77.0f);
        std::fill(l23.v.begin(), l23.v.begin() + 8 * 1024, -88.0f);
        for (size_t i = 0; i < 8; ++i) l23.populated[i] = 1u;

        T_CHECK_MSG(cache.hydrate_mkkv(mkkv_v2.data(), mkkv_v2.size(), 4, 0,
                                       rope, "mongrelkv:newtenant", true, err) == q4::mongrelkv_status::ok,
                    err);
        T_CHECK(cache.visible_positions(0, 7).empty());
        for (size_t i = 0; i < 8; ++i) T_CHECK(cache.layers()[0].populated[i] == 0u);
        for (size_t i = 0; i < 4; ++i) {
            T_CHECK(cache.layers()[4].populated[i] == 0u);
            T_CHECK(cache.layers()[4].k[i * 1024] == 0.0f);
            T_CHECK(cache.layers()[4].v[i * 1024] == 0.0f);
        }
        const auto vis23 = cache.visible_positions(23, 7);
        T_CHECK(vis23.size() == 4u && vis23.front() == 4 && vis23.back() == 7);
    }

    // 7e. Standard cache_salt isolation in q4::convo (live, kept RAM, and Q4CV SSD file).
    {
        const fs::path tiny_gguf = fs::path("bench/qwen4moe/q4tiny-full.gguf");
        std::error_code ec;
        if (fs::exists(tiny_gguf, ec)) {
            auto mdl = q4::model::load(tiny_gguf.string());
            q4::cpu_backend_options bopt;
            bopt.n_ctx = 64;
            bopt.n_threads = 1;
            bopt.n_seq_max = 2;
            auto be = q4::make_cpu_backend(*mdl, bopt);
            const fs::path td = make_temp_dir("salt");
            struct td_guard {
                fs::path p;
                ~td_guard() {
                    std::error_code ec2;
                    fs::remove_all(p, ec2);
                }
            } td_cleaner{td};
            q4::convo_options copt;
            copt.keep_max = 2;
            copt.keep_min = 2;
            copt.file = (td / "salted.q4cv").string();
            copt.key = "salt-test-key";
            q4::convo cv(*be, copt, {});

            const std::vector<int32_t> p1 = {1, 2, 3, 4};
            const std::vector<int32_t> p2 = {1, 2, 3, 4, 5};
            std::vector<int64_t> snap;
            q4::convo_marks mk;
            T_CHECK(cv.prepare(p1, mk, snap, false, {}, true, "tenant-a") == 0);
            q4::seq_input in;
            in.tokens = p1.data();
            in.n = (int64_t) p1.size();
            q4::append_options ao;
            ao.snap_at = snap;
            auto res = be->append(cv.seq(), in, ao);
            cv.read(p1, 0, (int64_t) p1.size(), res.snaps);
            T_CHECK(cv.cache_salt() == "tenant-a");

            // Ephemeral keep=0 fork with mismatched salt MUST NOT reuse tenant-a's live sequence;
            // matching salt may reuse tenant-a read-only and restore tenant-a cleanly on end_ephemeral().
            T_CHECK(cv.prepare(p2, mk, snap, false, {}, false, "tenant-b") == 0);
            cv.end_ephemeral();
            T_CHECK(cv.prepare(p2, mk, snap, false, {}, false, "tenant-a") == 4);
            cv.end_ephemeral();
            T_CHECK(cv.cache_salt() == "tenant-a");

            // Different cache_salt MUST NOT reuse tenant-a's live sequence; tenant-a is stashed in kept RAM.
            T_CHECK(cv.prepare(p2, mk, snap, false, {}, true, "tenant-b") == 0);
            T_CHECK(cv.cache_salt() == "tenant-b");
            T_CHECK(cv.kept() == 1u);

            // Returning as tenant-a reuses tenant-a's kept conversation (4 tokens), never unsalted or tenant-b.
            T_CHECK(cv.prepare(p2, mk, snap, false, {}, true, "") == 0);
            T_CHECK(cv.prepare(p2, mk, snap, false, {}, true, "tenant-a") == 4);

            // Salted conversations MUST NOT be written into shared Q4CV SSD files.
            cv.save();
            q4::convo cv2(*be, copt, {});
            cv2.load();
            T_CHECK(cv2.kept() == 0u);
        }
    }

    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 8. Fast Hardware/Table CRC32 & SHA-256 Parity, Fused Parallel MHSP->Q4RS Parity, & Trailing-64 kraw Packing
// -------------------------------------------------------------------------------------------------------------

void test_fast_crypto_and_mhsp_perf_parity(const std::filesystem::path & conf) {
    // 8a. Fast IEEE 802.3 CRC32 vs <mongrelkv.h> mk_crc32 parity across empty, 1..257 B,
    //     unaligned offsets, incremental chunking, and multi-MiB buffers.
    {
        T_CHECK(q4::mongrelkv_crc32(nullptr, 0u) == mk_crc32(nullptr, 0u));
        const uint8_t dummy = 0x5Au;
        T_CHECK(q4::mongrelkv_crc32(&dummy, 0u) == mk_crc32(&dummy, 0u));

        std::vector<uint8_t> small(300u);
        for (size_t i = 0; i < small.size(); ++i) {
            small[i] = (uint8_t) ((i * 73u + 19u) ^ (i >> 2u));
        }
        for (size_t len = 1u; len <= 257u; ++len) {
            const uint32_t want = mk_crc32(small.data(), len);
            const uint32_t got  = q4::mongrelkv_crc32(small.data(), len);
            T_CHECK(got == want);
        }
        // Unaligned offsets 0..15 across multiple lengths (including <64 and >=64 PCLMUL threshold).
        for (size_t off = 0u; off < 16u; ++off) {
            for (size_t len : {size_t(0), size_t(1), size_t(7), size_t(15), size_t(63),
                               size_t(64), size_t(65), size_t(79), size_t(80), size_t(127),
                               size_t(128), size_t(129), size_t(257)}) {
                T_CHECK(q4::mongrelkv_crc32(small.data() + off, len) ==
                        mk_crc32(small.data() + off, len));
            }
        }
        // Incremental chunked CRC32 parity.
        {
            const size_t chunks[] = {1, 3, 7, 15, 63, 64, 65, 19, 63};
            uint32_t inc = 0u;
            size_t pos = 0u;
            for (size_t c : chunks) {
                inc = q4::mongrelkv_crc32_update(inc, small.data() + pos, c);
                pos += c;
            }
            T_CHECK(inc == mk_crc32(small.data(), pos));
        }
        // Multi-MiB random-pattern buffer (aligned + unaligned + incremental).
        const size_t big_sz = 3u * 1024u * 1024u + 13u;
        std::vector<uint8_t> big(big_sz + 7u);
        uint32_t st = 0x12345678u;
        for (uint8_t & b : big) {
            st = st * 1664525u + 1013904223u;
            b = (uint8_t) (st >> 24u);
        }
        T_CHECK(q4::mongrelkv_crc32(big.data(), big_sz) == mk_crc32(big.data(), big_sz));
        T_CHECK(q4::mongrelkv_crc32(big.data() + 3u, big_sz) == mk_crc32(big.data() + 3u, big_sz));
        uint32_t c_part = q4::mongrelkv_crc32_update(0u, big.data(), 100003u);
        c_part = q4::mongrelkv_crc32_update(c_part, big.data() + 100003u, big_sz - 100003u);
        T_CHECK(c_part == mk_crc32(big.data(), big_sz));
    }

    // 8b. Fast SHA-256 (SHA-NI / ARM64 SHA2 / scalar) vs <mongrelkv.h> mk_sha256 parity
    //     across empty, boundary block sizes, incremental chunks, unaligned offsets, and multi-MiB.
    {
        auto check_sha_eq = [](const uint8_t * p, size_t n) -> bool {
            uint8_t want[32], got[32];
            mk_sha256(p, n, want);
            q4::mongrelkv_sha256(p, n, got);
            return std::memcmp(want, got, 32) == 0;
        };
        T_CHECK(check_sha_eq(nullptr, 0u));
        // Known FIPS 180-4 empty digest
        {
            uint8_t d[32];
            char hex[65];
            q4::mongrelkv_sha256(nullptr, 0u, d);
            mk_hex_encode(d, 32, hex);
            T_CHECK(std::strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0);
        }

        std::vector<uint8_t> small(300u);
        for (size_t i = 0; i < small.size(); ++i) small[i] = (uint8_t) ((i * 131u + 7u) & 0xFFu);

        const size_t boundary_lens[] = {
            0, 1, 2, 3, 54, 55, 56, 57, 62, 63, 64, 65, 118, 119, 120, 127, 128, 129, 191, 192, 193, 255, 256, 257
        };
        for (size_t len : boundary_lens) {
            T_CHECK(check_sha_eq(small.data(), len));
            T_CHECK(check_sha_eq(small.data() + 3u, len));
            T_CHECK(check_sha_eq(small.data() + 7u, len));
        }

        // Incremental streaming chunks (awkward splits + 1-byte-at-a-time).
        {
            const size_t splits[] = {1, 55, 8, 63, 1, 65, 13, 64, 30};
            q4::mongrelkv_sha256_ctx fctx{};
            q4::mongrelkv_sha256_init(fctx);
            size_t pos = 0u;
            for (size_t s : splits) {
                q4::mongrelkv_sha256_update(fctx, small.data() + pos, s);
                pos += s;
            }
            uint8_t got[32], want[32];
            q4::mongrelkv_sha256_final(fctx, got);
            mk_sha256(small.data(), pos, want);
            T_CHECK(std::memcmp(got, want, 32) == 0);

            q4::mongrelkv_sha256_init(fctx);
            for (size_t i = 0; i < 195u; ++i) {
                q4::mongrelkv_sha256_update(fctx, &small[i], 1u);
            }
            q4::mongrelkv_sha256_final(fctx, got);
            mk_sha256(small.data(), 195u, want);
            T_CHECK(std::memcmp(got, want, 32) == 0);
        }

        // Multi-MiB buffer
        const size_t big_sz = 3u * 1024u * 1024u + 19u;
        std::vector<uint8_t> big(big_sz + 5u);
        uint32_t st = 0xDEADBEEFu;
        for (uint8_t & b : big) {
            st = st * 1103515245u + 12345u;
            b = (uint8_t) (st >> 16u);
        }
        T_CHECK(check_sha_eq(big.data(), big_sz));
        T_CHECK(check_sha_eq(big.data() + 5u, big_sz));
    }

    // 8c. mongrelkv_mhsp_to_q4rs bit-exact parity for F16, Q8_0, mismatched F16<->Q8_0/F32
    //     (both serial small and multi-threaded parallel large), kraw_f32 trailing-64 packing
    //     for n_pos <= 64 AND n_pos > 64, and negative NaN/Inf/corrupt-digest checks!
    {
        auto build_test_mhsp = [&](q4::hparams & hp, uint32_t n_pos, uint8_t src_kv_type,
                                   uint32_t n_qsa, uint32_t n_gdn,
                                   std::vector<std::vector<float>> & out_ref_k,
                                   std::vector<std::vector<float>> & out_ref_v,
                                   std::vector<std::vector<float>> & out_ref_ring) -> std::vector<uint8_t> {
            hp = q4::hparams{};
            hp.n_embd = 64;
            hp.hc_mult = 2;
            hp.n_layer = n_qsa + n_gdn;
            hp.head_dim = 64;
            hp.n_head.assign(hp.n_layer, 4);
            hp.n_head_kv.assign(hp.n_layer, 2);
            hp.is_recr.assign(hp.n_layer, 0);
            hp.is_ple.assign(hp.n_layer, 0);
            hp.compress_ratios.assign(hp.n_layer, 0);
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (il < n_gdn) hp.is_recr[il] = 1;
                else hp.compress_ratios[il] = 4;
            }
            hp.is_ple[0] = 1;
            hp.ple_n_heads = 2;
            hp.ple_conv_kernel = 3;
            hp.ple_ngram_size = 2;
            hp.kpool = 4;
            hp.indexer_head_size = 64;
            hp.ssm_n_group = 2;
            hp.ssm_dt_rank = 4;
            hp.ssm_d_state = 8;
            hp.ssm_d_inner = 32;
            hp.ssm_d_conv = 3;
            hp.n_vocab = 4096;

            std::vector<int32_t> tok_hist(n_pos);
            for (uint32_t i = 0; i < n_pos; ++i) tok_hist[i] = (int32_t) ((i * 13u + 5u) % hp.n_vocab);

            const size_t kv_el = (size_t) n_pos * 2u * 64u;
            const size_t ring_el = MK_MHSP_INDEXER_RING_ENTRIES * 64u;
            const size_t n_pool = n_pos / hp.kpool;
            const size_t pool_el = n_pool * 64u;

            out_ref_k.resize(n_qsa);
            out_ref_v.resize(n_qsa);
            out_ref_ring.resize(n_qsa);
            std::vector<std::vector<uint8_t>> k_wires(n_qsa), v_wires(n_qsa);
            std::vector<std::vector<float>> pools(n_qsa);

            uint32_t rng = 0xCAFEBABEu + n_pos + src_kv_type * 997u;
            auto next_f = [&]() -> float {
                rng = rng * 1664525u + 1013904223u;
                const int32_t s = (int32_t) (rng >> 8u) - (1 << 23);
                return (float) s / (float) (1 << 22);  // [-2.0, 2.0]
            };

            for (uint32_t qi = 0; qi < n_qsa; ++qi) {
                std::vector<float> kf(kv_el), vf(kv_el);
                for (size_t i = 0; i < kv_el; ++i) {
                    kf[i] = next_f();
                    vf[i] = next_f();
                }
                if (src_kv_type == MK_HYBRID_KV_F16) {
                    k_wires[qi].resize(kv_el * 2u);
                    v_wires[qi].resize(kv_el * 2u);
                    for (size_t i = 0; i < kv_el; ++i) {
                        uint16_t hk = 0, hv = 0;
                        mk_f32_to_f16_finite(kf[i], &hk);
                        mk_f32_to_f16_finite(vf[i], &hv);
                        k_wires[qi][i * 2 + 0] = (uint8_t) (hk & 0xFFu);
                        k_wires[qi][i * 2 + 1] = (uint8_t) ((hk >> 8u) & 0xFFu);
                        v_wires[qi][i * 2 + 0] = (uint8_t) (hv & 0xFFu);
                        v_wires[qi][i * 2 + 1] = (uint8_t) ((hv >> 8u) & 0xFFu);
                    }
                } else {
                    uint8_t * kp = nullptr, * vp = nullptr;
                    size_t kl = 0, vl = 0;
                    mk_hybrid_kv_quantize_q8_0(kf.data(), kv_el, &kp, &kl);
                    mk_hybrid_kv_quantize_q8_0(vf.data(), kv_el, &vp, &vl);
                    k_wires[qi].assign(kp, kp + kl);
                    v_wires[qi].assign(vp, vp + vl);
                    mk_free(kp);
                    mk_free(vp);
                }
                out_ref_k[qi].resize(kv_el);
                out_ref_v[qi].resize(kv_el);
                mk_hybrid_kv_dequantize(k_wires[qi].data(), k_wires[qi].size(), src_kv_type,
                                        n_pos, 2u, 64u, out_ref_k[qi].data(), kv_el);
                mk_hybrid_kv_dequantize(v_wires[qi].data(), v_wires[qi].size(), src_kv_type,
                                        n_pos, 2u, 64u, out_ref_v[qi].data(), kv_el);

                out_ref_ring[qi].resize(ring_el);
                for (float & x : out_ref_ring[qi]) x = next_f();
                pools[qi].resize(pool_el);
                for (float & x : pools[qi]) x = next_f();
            }

            const size_t conv_el = (size_t) (hp.ssm_d_conv - 1u) * (size_t) hp.gdn_conv_dim();
            const size_t state_el = (size_t) hp.gdn_ssm_state_floats();
            std::vector<float> gdn_conv(conv_el, 0.25f), gdn_state(state_el, -0.5f);
            std::vector<float> ple_conv((size_t) hp.ple_hist() * (size_t) hp.hc_dim(), 0.125f);
            std::vector<float> last_h((size_t) hp.hc_dim(), 0.75f);

            mk_mhsp_page_t mp{};
            std::memcpy(mp.envelope.magic, "MHSP", 4);
            mp.envelope.version = MK_HYBRID_VERSION_V1;
            mp.envelope.n_pos = n_pos;
            mp.envelope.tmax = n_pos + 64u;
            q4::mongrelkv_sha256_ctx sctx{};
            q4::mongrelkv_sha256_init(sctx);
            for (int32_t tk : tok_hist) {
                const uint32_t u = (uint32_t) tk;
                const uint8_t le[4] = {(uint8_t) u, (uint8_t) (u >> 8), (uint8_t) (u >> 16), (uint8_t) (u >> 24)};
                q4::mongrelkv_sha256_update(sctx, le, 4u);
            }
            q4::mongrelkv_sha256_final(sctx, mp.envelope.prefix_token_sha256);

            mp.header.hidden = hp.n_embd;
            mp.header.n_layers = hp.n_layer;
            mp.header.n_qsa = n_qsa;
            mp.header.n_gdn = n_gdn;
            mp.header.n_kv_heads = 2;
            mp.header.head_dim = hp.head_dim;
            mp.header.idx_hd = hp.indexer_head_size;
            mp.header.idx_kpool = hp.kpool;
            mp.header.ple_index = 0;
            mp.header.hc = hp.hc_mult;
            mp.header.gdn_nk = hp.ssm_n_group;
            mp.header.gdn_nv = hp.ssm_dt_rank;
            mp.header.gdn_dk = hp.ssm_d_state;
            mp.header.gdn_dv = hp.ssm_d_state;
            mp.header.gdn_dconv = hp.ssm_d_conv;
            mp.header.ple_conv_k = hp.ple_conv_kernel;
            mp.header.ple_ngram = hp.ple_ngram_size;
            mp.header.vocab = hp.n_vocab;
            mp.header.kv_type = src_kv_type;
            mp.header.has_mtp = 0;
            mp.header.enable_thinking = 0;

            std::vector<mk_mhsp_layer_t> rows(hp.n_layer);
            uint32_t qi = 0;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                auto & lr = rows[il];
                lr.row.layer_id = (uint16_t) il;
                lr.row.pool_stride = hp.kpool;
                lr.row.n_pool = (uint32_t) n_pool;
                if (hp.is_recr[il]) {
                    lr.row.layer_type = MK_MHSP_LAYER_TYPE_GDN;
                    lr.row.presence = MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV;
                    lr.gdn_conv_state = gdn_conv.data();
                    lr.gdn_conv_len = gdn_conv.size();
                    lr.gdn_state = gdn_state.data();
                    lr.gdn_state_len = gdn_state.size();
                } else {
                    lr.row.layer_type = MK_MHSP_LAYER_TYPE_QSA;
                    lr.row.presence = MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER;
                    lr.k_bytes = k_wires[qi].data();
                    lr.v_bytes = v_wires[qi].data();
                    lr.kv_bytes_len = k_wires[qi].size();
                    lr.indexer_ring = out_ref_ring[qi].data();
                    lr.indexer_ring_len = out_ref_ring[qi].size();
                    lr.indexer_pooled_keys = pools[qi].data();
                    lr.indexer_pooled_len = pools[qi].size();
                    ++qi;
                }
            }
            mp.layers = rows.data();
            mp.n_layer_rows = rows.size();
            mp.ple_conv = ple_conv.data();
            mp.ple_conv_len = ple_conv.size();
            mp.tok_hist = tok_hist.data();
            mp.tok_hist_len = tok_hist.size();
            mp.last_h_nextn = last_h.data();
            mp.last_h_nextn_len = last_h.size();

            uint8_t * wire = nullptr;
            size_t wire_len = 0;
            const mk_status_t st = mk_mhsp_encode(&mp, MK_RECURRENT_FP32, &wire, &wire_len);
            if (st != MK_OK) return {};
            std::vector<uint8_t> out(wire, wire + wire_len);
            mk_free(wire);
            return out;
        };

        // Reference scalar packer to verify bit-exact parity of fused & trailing-64 paths.
        auto ref_pack = [](const float * vals, size_t n_el, const std::string & dst_t) -> std::vector<uint8_t> {
            std::vector<uint8_t> out;
            if (dst_t == "f32") {
                out.resize(n_el * 4u);
                for (size_t i = 0; i < n_el; ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &vals[i], 4);
                    out[i * 4 + 0] = (uint8_t) (u & 0xFFu);
                    out[i * 4 + 1] = (uint8_t) ((u >> 8) & 0xFFu);
                    out[i * 4 + 2] = (uint8_t) ((u >> 16) & 0xFFu);
                    out[i * 4 + 3] = (uint8_t) ((u >> 24) & 0xFFu);
                }
            } else if (dst_t == "f16") {
                out.resize(n_el * 2u);
                for (size_t i = 0; i < n_el; ++i) {
                    uint16_t h = 0;
                    mk_f32_to_f16_finite(vals[i], &h);
                    out[i * 2 + 0] = (uint8_t) (h & 0xFFu);
                    out[i * 2 + 1] = (uint8_t) ((h >> 8) & 0xFFu);
                }
            } else {
                const size_t nb = n_el / 32u;
                out.resize(nb * 34u);
                for (size_t b = 0; b < nb; ++b) {
                    const float * blk = vals + b * 32u;
                    float amax = 0.0f;
                    for (size_t j = 0; j < 32u; ++j) amax = std::max(amax, std::fabs(blk[j]));
                    uint16_t db = 0;
                    mk_f32_to_f16_finite(amax / 127.0f, &db);
                    const float deff = mk_f16_to_f32(db);
                    const float id = (deff > 0.0f) ? (1.0f / deff) : 0.0f;
                    uint8_t * dp = out.data() + b * 34u;
                    dp[0] = (uint8_t) (db & 0xFFu);
                    dp[1] = (uint8_t) ((db >> 8) & 0xFFu);
                    for (size_t j = 0; j < 32u; ++j) {
                        int q = (int) std::lrintf(blk[j] * id);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        dp[2u + j] = (uint8_t) (int8_t) q;
                    }
                }
            }
            return out;
        };

        // Test n_pos=12 (<= 64), n_pos=132 (> 64, serial/borderline), and n_pos=512 (> 64, multi-threaded parallel!)
        for (uint32_t n_pos : {12u, 132u, 512u}) {
            const uint32_t n_qsa = 4u, n_gdn = 2u;
            for (uint8_t src_t : {(uint8_t) MK_HYBRID_KV_F16, (uint8_t) MK_HYBRID_KV_Q8_0}) {
                q4::hparams hp{};
                std::vector<std::vector<float>> ref_k, ref_v, ref_ring;
                const auto wire = build_test_mhsp(hp, n_pos, src_t, n_qsa, n_gdn, ref_k, ref_v, ref_ring);
                T_CHECK(!wire.empty());

                for (const std::string & dst_t : {std::string("f16"), std::string("q8"), std::string("f32")}) {
                    std::vector<uint8_t> q4rs;
                    std::vector<int32_t> tok_out;
                    uint32_t nl = 0;
                    std::string err;
                    q4::mongrelkv_policy pol;
                    T_CHECK_MSG(q4::mongrelkv_mhsp_to_q4rs(
                                    wire.data(), wire.size(), hp, dst_t, false, n_pos + 64u, 0,
                                    pol, q4rs, tok_out, nl, err) == q4::mongrelkv_status::ok,
                                err);
                    T_CHECK(tok_out.size() == n_pos);
                    T_CHECK(nl == hp.n_layer);

                    // Walk Q4RS attention layers and verify BIT-EXACT match on K, V, and kraw (prefix zeros + tail 64)!
                    size_t off = 4u + 4u + 12u * 8u + 4u;  // fixed header
                    off += 8u + (size_t) n_pos * 16u + 4u; // trunk cells + n_attn
                    const size_t kv_el = (size_t) n_pos * 2u * 64u;
                    const size_t idx_dim = 64u;
                    const size_t n_pool = n_pos / 4u;
                    for (uint32_t qi = 0; qi < n_qsa; ++qi) {
                        off += 8u;  // nkv
                        uint64_t k_cnt = 0;
                        std::memcpy(&k_cnt, q4rs.data() + off, 8u);
                        off += 8u;
                        T_CHECK(k_cnt == kv_el);
                        const auto exp_k = ref_pack(ref_k[qi].data(), kv_el, dst_t);
                        T_CHECK(off + exp_k.size() <= q4rs.size());
                        T_CHECK(std::memcmp(q4rs.data() + off, exp_k.data(), exp_k.size()) == 0);
                        off += exp_k.size();

                        uint64_t v_cnt = 0;
                        std::memcpy(&v_cnt, q4rs.data() + off, 8u);
                        off += 8u;
                        T_CHECK(v_cnt == kv_el);
                        const auto exp_v = ref_pack(ref_v[qi].data(), kv_el, dst_t);
                        T_CHECK(off + exp_v.size() <= q4rs.size());
                        T_CHECK(std::memcmp(q4rs.data() + off, exp_v.data(), exp_v.size()) == 0);
                        off += exp_v.size();

                        uint64_t kraw_cnt = 0;
                        std::memcpy(&kraw_cnt, q4rs.data() + off, 8u);
                        off += 8u;
                        T_CHECK(kraw_cnt == (uint64_t) n_pos * idx_dim);
                        std::vector<float> ref_kraw((size_t) n_pos * idx_dim, 0.0f);
                        const uint32_t rstart = (n_pos > 64u) ? (n_pos - 64u) : 0u;
                        for (uint32_t p = rstart; p < n_pos; ++p) {
                            const size_t slot = (size_t) (p & 63u);
                            std::memcpy(ref_kraw.data() + (size_t) p * idx_dim,
                                        ref_ring[qi].data() + slot * idx_dim,
                                        idx_dim * sizeof(float));
                        }
                        const auto exp_kraw = ref_pack(ref_kraw.data(), ref_kraw.size(), dst_t);
                        T_CHECK(off + exp_kraw.size() <= q4rs.size());
                        T_CHECK(std::memcmp(q4rs.data() + off, exp_kraw.data(), exp_kraw.size()) == 0);
                        off += exp_kraw.size();

                        uint64_t pool_cnt = 0;
                        std::memcpy(&pool_cnt, q4rs.data() + off, 8u);
                        off += 8u;
                        T_CHECK(pool_cnt == (uint64_t) n_pool * idx_dim);
                        const size_t pool_bytes = (dst_t == "f32") ? (n_pool * idx_dim * 4u)
                                                  : (dst_t == "f16") ? (n_pool * idx_dim * 2u)
                                                  : ((n_pool * idx_dim / 32u) * 34u);
                        off += pool_bytes;
                    }
                }
            }
        }

        // Negative checks: corrupted CRC32, corrupted SHA-256, and NaN/Inf MHSP wire blobs!
        {
            const auto mhsp_ok = read_raw_file(conf / "positive/mhsp_v1.mhsp");
            T_CHECK(!mhsp_ok.empty());
            q4::mongrelkv_policy pol;
            pol.allow_inline_pages = true;

            q4::mongrelkv_load_request req;
            req.is_inline = true;
            req.inline_bytes = mhsp_ok;
            req.check_crc32 = true;
            req.expected_crc32 = q4::mongrelkv_crc32(mhsp_ok.data(), mhsp_ok.size()) ^ 1u;
            q4::mongrelkv_loaded_page loaded;
            std::string err;
            T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) ==
                    q4::mongrelkv_status::security_violation);

            req.check_crc32 = false;
            std::string bad_sha = sha256_hex_of(mhsp_ok.data(), mhsp_ok.size());
            bad_sha[0] = (bad_sha[0] == '0') ? '1' : '0';
            req.expected_sha256 = bad_sha;
            T_CHECK(q4::mongrelkv_load_and_verify(pol, req, loaded, err) ==
                    q4::mongrelkv_status::security_violation);

            // Corrupt NaN F16 KV and Inf F16 KV in MHSP wire fail closed and leave out_q4rs empty!
            q4::hparams hp{};
            std::vector<std::vector<float>> rk, rv, rr;
            auto bad_mhsp = build_test_mhsp(hp, 8u, MK_HYBRID_KV_F16, 1u, 1u, rk, rv, rr);
            T_CHECK(!bad_mhsp.empty());
            // KV payload starts right after 152 (envelope) + 76 (fixed hdr) + 2*16 (layer rows) = 260
            bad_mhsp[260] = 0x00u;
            bad_mhsp[261] = 0x7Eu;  // FP16 qNaN
            std::vector<uint8_t> out_q4rs;
            std::vector<int32_t> out_tok;
            uint32_t out_nl = 0;
            T_CHECK(q4::mongrelkv_mhsp_to_q4rs(bad_mhsp.data(), bad_mhsp.size(), hp, "q8", false, 64, 0,
                                               pol, out_q4rs, out_tok, out_nl, err) != q4::mongrelkv_status::ok);
            T_CHECK(out_q4rs.empty());

            bad_mhsp[260] = 0x00u;
            bad_mhsp[261] = 0x7Cu;  // FP16 +Inf
            T_CHECK(q4::mongrelkv_mhsp_to_q4rs(bad_mhsp.data(), bad_mhsp.size(), hp, "f32", false, 64, 0,
                                               pol, out_q4rs, out_tok, out_nl, err) != q4::mongrelkv_status::ok);
            T_CHECK(out_q4rs.empty());
        }
    }

    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 9. Wave 2: I4/MKKV Complete Global-Layer Coverage + scope_id=8 + I7 Bounded Hydrated Q4RS Cache
// -------------------------------------------------------------------------------------------------------------

void test_wave2_mkkv_scope8_global_coverage_and_q4rs_cache(const std::filesystem::path & conf) {
    // 9a. I4/MKKV: scope_id=8 (MK_SCOPE_GENERIC_GLOBAL) + complete global-layer coverage enforcement.
    {
        // Gemma 4 30L geometry: global layers {5, 11, 17, 23, 29}, SWA subset {0, 4, 22, 28}.
        const std::vector<q4::sparse_layer_config> cfg30 = {
            {0,  256, 2, false, 512},
            {4,  256, 2, false, 512},
            {5,  512, 2, true,  0},
            {11, 512, 2, true,  0},
            {17, 512, 2, true,  0},
            {22, 256, 2, false, 512},
            {23, 512, 2, true,  0},
            {28, 256, 2, false, 512},
            {29, 512, 2, true,  0},
        };
        q4::sparse_kv_cache cache30(cfg30, 128);
        const uint32_t n_tok = 4u;
        const size_t nel = (size_t) n_tok * 2u * 512u;
        std::vector<float> kv_k(nel), kv_v(nel);
        for (size_t i = 0; i < nel; ++i) {
            kv_k[i] = (float) ((int) (i % 19) - 9) * 0.125f;
            kv_v[i] = (float) ((int) (i % 13) - 6) * 0.125f;
        }
        const uint16_t g30[5] = {5u, 11u, 17u, 23u, 29u};
        std::vector<mk_mkkv_layer_input_t> in30(5);
        for (size_t i = 0; i < 5u; ++i) {
            in30[i] = mk_mkkv_layer_input_t{
                g30[i], 512u, 1u,
                (i == 4u) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32,
                kv_k.data(), kv_v.data()};
        }
        uint8_t * wire30 = nullptr;
        size_t wire30_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 2u, in30.data(), 5u, 0, &wire30, &wire30_len) == MK_OK);
        std::vector<uint8_t> blob30(wire30, wire30 + wire30_len);
        mk_free(wire30);

        // Partial scope_id=8 page (only 4 of 5 global layers, omitting layer 29).
        uint8_t * wire_partial = nullptr;
        size_t wire_partial_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 2u, in30.data(), 4u, 0, &wire_partial, &wire_partial_len) == MK_OK);
        std::vector<uint8_t> blob_partial(wire_partial, wire_partial + wire_partial_len);
        mk_free(wire_partial);

        q4::sparse_rope_config rope;
        rope.style = q4::mongrelkv_rope_style::proportional;
        rope.rope_dim = 128;
        rope.rope_base = 1000000.0;
        rope.freq_scale = 1.0;
        const std::string salt30 = q4::mongrelkv_compute_cache_salt(
            "tenant-g4-30l", 32, "", "", {sha256_hex_of(blob30.data(), blob30.size())});
        std::string err;

        // strict_bolt_geometry=true MUST reject scope_id=8!
        T_CHECK(cache30.hydrate_mkkv(blob30.data(), blob30.size(), 32, 0, rope, salt30, true, err) !=
                q4::mongrelkv_status::ok);

        // Complete 5-global scope_id=8 succeeds when strict_bolt_geometry=false!
        T_CHECK_MSG(cache30.hydrate_mkkv(blob30.data(), blob30.size(), 32, 0, rope, salt30, false, err) ==
                    q4::mongrelkv_status::ok, err);
        T_CHECK(cache30.seq_len() == 36u);
        T_CHECK(cache30.visible_positions(29, 35).size() == 4u);
        T_CHECK(cache30.visible_positions(28, 35).empty());

        // Snapshot layer 29 before adversarial partial-global injection to verify atomicity.
        std::vector<float> snap_k29;
        for (const auto & lb : cache30.layers()) {
            if (lb.config.layer_id == 29) snap_k29 = lb.k;
        }

        // Partial-global 24L Bolt page (missing layer 29) MUST fail closed with geometry_mismatch!
        const auto bolt24 = read_raw_file(conf / "positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        T_CHECK(cache30.hydrate_mkkv(bolt24.data(), bolt24.size(), 32, 0, rope, salt30, false, err) ==
                q4::mongrelkv_status::geometry_mismatch);
        // Partial-global scope_id=8 (4 of 5 global layers) MUST also fail closed with geometry_mismatch!
        T_CHECK(cache30.hydrate_mkkv(blob_partial.data(), blob_partial.size(), 32, 0, rope, salt30, false, err) ==
                q4::mongrelkv_status::geometry_mismatch);
        // Phase-1 atomicity: layer 29 remains untouched after failed partial-global injections.
        for (const auto & lb : cache30.layers()) {
            if (lb.config.layer_id == 29) T_CHECK(lb.k == snap_k29);
        }

        // Gemma 4 E2B owning layers (15 owning layers, globals {4, 9, 14}, n_kv_heads=1).
        const std::vector<q4::sparse_layer_config> cfg_e2b = {
            {0,  256, 1, false, 512},
            {4,  512, 1, true,  0},
            {9,  512, 1, true,  0},
            {14, 512, 1, true,  0},
        };
        q4::sparse_kv_cache cache_e2b(cfg_e2b, 64);
        const size_t nel1 = (size_t) n_tok * 1u * 512u;
        std::vector<float> k1(nel1, 0.25f), v1(nel1, -0.25f);
        mk_mkkv_layer_input_t in_e2b[3] = {
            {4u,  512u, 1u, MK_MKKV_QUANT_BF16,     k1.data(), v1.data()},
            {9u,  512u, 1u, MK_MKKV_QUANT_BF16,     k1.data(), v1.data()},
            {14u, 512u, 1u, MK_MKKV_QUANT_INT8_G32, k1.data(), v1.data()},
        };
        uint8_t * w_e2b = nullptr;
        size_t w_e2b_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 1u, in_e2b, 3u, 0, &w_e2b, &w_e2b_len) == MK_OK);
        const std::string salt_e2b = q4::mongrelkv_compute_cache_salt(
            "tenant-e2b", 0, "", "", {sha256_hex_of(w_e2b, w_e2b_len)});
        T_CHECK_MSG(cache_e2b.hydrate_mkkv(w_e2b, w_e2b_len, 0, 0, rope, salt_e2b, false, err) ==
                    q4::mongrelkv_status::ok, err);
        mk_free(w_e2b);

        // Partial E2B ({4, 9}, omitting 14) MUST fail closed!
        uint8_t * w_e2b_bad = nullptr;
        size_t w_e2b_bad_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tok, 1u, in_e2b, 2u, 0, &w_e2b_bad, &w_e2b_bad_len) == MK_OK);
        T_CHECK(cache_e2b.hydrate_mkkv(w_e2b_bad, w_e2b_bad_len, 0, 0, rope, salt_e2b, false, err) ==
                q4::mongrelkv_status::geometry_mismatch);
        mk_free(w_e2b_bad);
    }

    // 9b. I7: Bounded, tenant- & geometry-isolated hydrated Q4RS cache in mongrelkv_inject_q4_backend.
    {
        struct recording_backend final : q4::backend {
            q4::backend_info bi;
            std::vector<uint8_t> last_q4rs;
            int seq_read_calls = 0;

            const q4::backend_info & info() const override { return bi; }
            q4::backend_memory memory() const override { return {}; }
            q4::backend_counters counters() const override { return {}; }
            int32_t seq_new() override { return 0; }
            void seq_free(int32_t) override {}
            void seq_clear(int32_t) override {}
            void seq_copy(int32_t, int32_t) override {}
            int64_t seq_len(int32_t) const override { return 0; }
            q4::append_result append(int32_t, const q4::seq_input &, const q4::append_options &) override { return {}; }
            q4::restore_point rp_take(int32_t) override { return {}; }
            void rp_free(int32_t) override {}
            void seq_restore(int32_t, int32_t) override {}
            bool state_io() const override { return true; }
            void seq_read(int32_t, const uint8_t * data, size_t n) override {
                ++seq_read_calls;
                last_q4rs.assign(data, data + n);
            }
        };

        const auto mhsp_raw = read_raw_file(conf / "positive/mhsp_v2_int8_g32.mhsp");
        T_CHECK(!mhsp_raw.empty());
        mk_mhsp_page_t mp{};
        T_CHECK(mk_mhsp_decode(mhsp_raw.data(), mhsp_raw.size(), &mp) == MK_OK);
        const mk_mhsp_header_t & h = mp.header;

        q4::hparams hp{};
        hp.n_embd = h.hidden;
        hp.n_layer = h.n_layers;
        hp.head_dim = h.head_dim;
        hp.indexer_head_size = h.idx_hd;
        hp.kpool = h.idx_kpool;
        hp.hc_mult = h.hc;
        hp.ssm_n_group = h.gdn_nk;
        hp.ssm_dt_rank = h.gdn_nv;
        hp.ssm_d_state = h.gdn_dk;
        hp.ssm_d_conv = h.gdn_dconv;
        hp.n_vocab = h.vocab;
        hp.ple_conv_kernel = h.ple_conv_k;
        hp.ple_ngram_size = h.ple_ngram;
        hp.ple_n_heads = (mp.ple_conv_len > 0u) ? 2u : 0u;
        hp.ssm_d_inner = h.gdn_nv * h.gdn_dv;
        hp.n_head.assign(hp.n_layer, h.n_kv_heads * 2u);
        hp.is_recr.assign(hp.n_layer, 0);
        hp.is_ple.assign(hp.n_layer, 0);
        hp.compress_ratios.assign(hp.n_layer, 0);
        hp.n_head_kv.assign(hp.n_layer, h.n_kv_heads);
        for (size_t i = 0; i < mp.n_layer_rows; ++i) {
            const auto & r = mp.layers[i].row;
            if (r.layer_id < hp.n_layer && r.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
                hp.is_recr[r.layer_id] = 1;
            } else if (r.layer_id < hp.n_layer && r.layer_type == MK_MHSP_LAYER_TYPE_QSA &&
                       (r.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                hp.compress_ratios[r.layer_id] = h.idx_kpool;
            }
        }
        if (h.ple_index < hp.n_layer && mp.ple_conv_len > 0u) {
            hp.is_ple[h.ple_index] = 1;
        }
        char real_m_hex[65];
        mk_hex_encode(mp.envelope.model_fingerprint, 32, real_m_hex);
        const uint32_t exp_npos = mp.envelope.n_pos;
        const bool exp_mtp = (h.has_mtp != 0u);
        mk_mhsp_page_free(&mp);

        recording_backend be;
        be.bi.name = "mock";
        be.bi.kv_type = "f16";
        be.bi.mtp = exp_mtp;
        be.bi.n_ctx = (int64_t) exp_npos + 64;

        q4::mongrelkv_policy pol;
        pol.allow_inline_pages = true;
        pol.expected_model_fingerprint = real_m_hex;

        q4::mongrelkv_clear_hydrated_cache();
        q4::mongrelkv_set_hydrated_cache_limits(64u * 1024u * 1024u, 16u);
        q4::mongrelkv_reset_hydrated_cache_stats();

        q4::mongrelkv_load_request req;
        req.is_inline = true;
        req.inline_bytes = mhsp_raw;
        req.tenant_id = "tenant-a";

        // Cold injection: cache miss -> decodes & caches Q4RS.
        const auto r1 = q4::mongrelkv_inject_q4_backend(be, 0, hp, pol, req);
        T_CHECK_MSG(r1.status == q4::mongrelkv_status::ok, r1.error);
        T_CHECK(r1.n_tokens == exp_npos);
        const std::vector<uint8_t> first_q4rs = be.last_q4rs;
        auto st1 = q4::mongrelkv_get_hydrated_cache_stats();
        T_CHECK(st1.misses == 1u && st1.hits == 0u && st1.entries == 1u && st1.total_bytes >= first_q4rs.size());

        // Warm injection (same tenant + page): cache HIT -> bit-exact Q4RS directly to seq_read!
        const auto r2 = q4::mongrelkv_inject_q4_backend(be, 1, hp, pol, req);
        T_CHECK_MSG(r2.status == q4::mongrelkv_status::ok, r2.error);
        T_CHECK(be.last_q4rs == first_q4rs);
        T_CHECK(r2.prefix_tokens == r1.prefix_tokens);
        auto st2 = q4::mongrelkv_get_hydrated_cache_stats();
        T_CHECK(st2.misses == 1u && st2.hits == 1u && st2.entries == 1u);

        // Cache hit MUST still enforce per-request fingerprint policy and n_ctx capacity fail-closed!
        {
            q4::mongrelkv_policy bad_pol = pol;
            bad_pol.expected_model_fingerprint = std::string(64, 'f');
            const auto r_bad_fp = q4::mongrelkv_inject_q4_backend(be, 2, hp, bad_pol, req);
            T_CHECK(r_bad_fp.status == q4::mongrelkv_status::security_violation);

            recording_backend tiny_be = be;
            tiny_be.bi.n_ctx = (int64_t) exp_npos - 1;
            const auto r_tiny = q4::mongrelkv_inject_q4_backend(tiny_be, 2, hp, pol, req);
            T_CHECK(r_tiny.status == q4::mongrelkv_status::capacity_exceeded);
        }

        // Cross-tenant isolation: tenant-b MUST miss tenant-a's cached Q4RS entry!
        q4::mongrelkv_load_request req_b = req;
        req_b.tenant_id = "tenant-b";
        const auto r3 = q4::mongrelkv_inject_q4_backend(be, 0, hp, pol, req_b);
        T_CHECK_MSG(r3.status == q4::mongrelkv_status::ok, r3.error);
        auto st3 = q4::mongrelkv_get_hydrated_cache_stats();
        T_CHECK(st3.misses == 2u && st3.entries == 2u);

        // Bounded LRU eviction via set_limits(max_bytes, max_entries=1) retains exactly 1 entry.
        q4::mongrelkv_set_hydrated_cache_limits(64u * 1024u * 1024u, 1u);
        auto st4 = q4::mongrelkv_get_hydrated_cache_stats();
        T_CHECK(st4.entries == 1u && st4.evictions >= 1u);
        q4::mongrelkv_clear_hydrated_cache();
        q4::mongrelkv_set_hydrated_cache_limits(256u * 1024u * 1024u, 16u);
    }
    ++g_passed;
}

// -------------------------------------------------------------------------------------------------------------
// 10. Self-contained offline tests (run even without external conformance vectors in CI)
// -------------------------------------------------------------------------------------------------------------

void test_self_contained_offline() {
    namespace fs = std::filesystem;

    // 10a. Fast CRC32 & SHA-256 bit-exact parity with <mongrelkv.h>.
    {
        std::vector<uint8_t> buf(4099u);
        for (size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
        }
        T_CHECK(q4::mongrelkv_crc32(buf.data(), buf.size()) == mk_crc32(buf.data(), buf.size()));
        uint8_t h1[32] = {}, h2[32] = {};
        q4::mongrelkv_sha256(buf.data(), buf.size(), h1);
        mk_sha256(buf.data(), buf.size(), h2);
        T_CHECK(std::memcmp(h1, h2, 32) == 0);
    }

    // 10b. MKKV v2 scope_id=8 (generic_global) roundtrip + mandatory global coverage + prior-tenant SWA/global scrub
    //      + scope_id=9 (generic_mla K-only 1-plane) fail-closed unsupported_architecture.
    {
        const uint32_t n_tokens = 3u;
        const uint16_t n_kv_heads = 2u;
        const uint16_t head_dim = 64u;
        const size_t n_el = static_cast<size_t>(n_tokens) * n_kv_heads * head_dim;
        std::vector<float> k_in(n_el), v_in(n_el);
        for (size_t i = 0; i < n_el; ++i) {
            k_in[i] = 0.05f * static_cast<float>(static_cast<int>(i % 19u) - 9);
            v_in[i] = -0.04f * static_cast<float>(static_cast<int>((i * 3u) % 17u) - 8);
        }
        // Encode scope_id=8 generic_global page covering layers {4, 9}.
        mk_mkkv_layer_input_t l8[2] = {};
        l8[0].layer_id = 4u; l8[0].head_dim = head_dim; l8[0].is_global = 1u; l8[0].quant = MK_MKKV_QUANT_BF16;
        l8[0].k_f32 = k_in.data(); l8[0].v_f32 = v_in.data();
        l8[1] = l8[0]; l8[1].layer_id = 9u;
        uint8_t * wire8 = nullptr; size_t wire8_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_GLOBAL, n_tokens, n_kv_heads, l8, 2u, 0, &wire8, &wire8_len) == MK_OK);
        std::vector<uint8_t> page8(wire8, wire8 + wire8_len);
        mk_free(wire8);

        std::vector<q4::sparse_layer_config> geom = {
            {0u, head_dim, n_kv_heads, false, 4u},
            {4u, head_dim, n_kv_heads, true, 0u},
            {9u, head_dim, n_kv_heads, true, 0u},
        };
        q4::sparse_kv_cache cache(geom, 16u);
        // Seed prior-tenant SWA & global state.
        std::vector<float> old_row(static_cast<size_t>(n_kv_heads) * head_dim, 7.5f);
        T_CHECK(cache.append_token_kv(0u, old_row.data(), old_row.data(), old_row.size()));
        T_CHECK(cache.append_token_kv(4u, old_row.data(), old_row.data(), old_row.size()));
        T_CHECK(cache.append_token_kv(9u, old_row.data(), old_row.data(), old_row.size()));
        cache.advance_seq_len(1u);

        q4::sparse_rope_config rope{};
        rope.style = q4::mongrelkv_rope_style::proportional;
        rope.rope_dim = 32u;
        std::string err;
        const std::string salt = q4::mongrelkv_compute_cache_salt("tenant-a", 2u, "", "", {"0000000000000000000000000000000000000000000000000000000000000001"});
        T_CHECK_MSG(cache.hydrate_mkkv(page8.data(), page8.size(), 2, 0, rope, salt, false, err) == q4::mongrelkv_status::ok, err);
        // Prior-tenant SWA & pre-offset global slots MUST be scrubbed to 0 and unpopulated!
        T_CHECK(cache.layers()[0].populated[0] == 0u);
        T_CHECK(cache.layers()[0].k[0] == 0.0f && cache.layers()[0].v[0] == 0.0f);
        T_CHECK(cache.layers()[1].populated[0] == 0u && cache.layers()[1].k[0] == 0.0f);
        T_CHECK(cache.visible_positions(0u, 4).empty());
        T_CHECK(cache.visible_positions(4u, 4).size() == 3u);

        // Encode scope_id=9 generic_mla (K-only 1-plane) -> must fail closed with unsupported_architecture.
        mk_mkkv_layer_input_t l9 = {};
        l9.layer_id = 4u; l9.head_dim = head_dim; l9.is_global = 1u; l9.quant = MK_MKKV_QUANT_BF16;
        l9.k_f32 = k_in.data();
        l9.v_f32 = nullptr;
        uint8_t * wire9 = nullptr; size_t wire9_len = 0u;
        T_CHECK(mk_mkkv_encode_v2(MK_SCOPE_GENERIC_MLA, n_tokens, n_kv_heads, &l9, 1u, 0, &wire9, &wire9_len) == MK_OK);
        std::vector<uint8_t> page9(wire9, wire9 + wire9_len);
        mk_free(wire9);
        err.clear();
        T_CHECK(cache.hydrate_mkkv(page9.data(), page9.size(), 0, 0, rope, salt, false, err) == q4::mongrelkv_status::unsupported_architecture);
    }

    // 10c. O_NOFOLLOW confined loading + traversal rejection + live tiny-GGUF MHSP roundtrip & cache_salt isolation.
    {
        const fs::path tmp = fs::temp_directory_path() / "maya_v2_mk_offline_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp / "root", ec);
        T_CHECK(write_raw_file(tmp / "outside.bin", reinterpret_cast<const uint8_t *>("secret"), 6u));
        q4::mongrelkv_policy pol;
        pol.allowed_dirs.push_back((tmp / "root").string());
        q4::mongrelkv_load_request bad_req;
        bad_req.page_path = "../outside.bin";
        q4::mongrelkv_loaded_page lp;
        std::string err;
        T_CHECK(q4::mongrelkv_load_and_verify(pol, bad_req, lp, err) == q4::mongrelkv_status::security_violation);
#if !defined(_WIN32)
        T_CHECK(::symlink((tmp / "outside.bin").c_str(), (tmp / "root/sym.mkkv").c_str()) == 0);
        bad_req.page_path = "sym.mkkv";
        err.clear();
        T_CHECK(q4::mongrelkv_load_and_verify(pol, bad_req, lp, err) == q4::mongrelkv_status::security_violation);
#endif
        const fs::path gguf_path = fs::path("bench/qwen4moe/q4tiny-full.gguf");
        if (fs::is_regular_file(gguf_path)) {
            auto mdl = q4::model::load(gguf_path.string());
            q4::cpu_backend_options bo;
            bo.n_ctx = 64;
            bo.n_seq_max = 4;
            bo.n_threads = 2;
            auto be = q4::make_cpu_backend(*mdl, bo);
            const q4::hparams & hp = mdl->hp();
            const std::vector<int32_t> prefix = {1, 2, 3, 4};
            const std::vector<int32_t> full_ids = {1, 2, 3, 4, 5, 6};
            const int32_t s0 = be->seq_new();
            std::vector<float> lg0;
            q4::seq_input in0; in0.tokens = prefix.data(); in0.n = static_cast<int64_t>(prefix.size());
            q4::append_options ao0; ao0.logits = q4::logits_mode::last; ao0.logits_out = &lg0;
            be->append(s0, in0, ao0);
            std::vector<uint8_t> q4rs0;
            be->seq_write(s0, q4rs0);
            be->seq_free(s0);

            uint8_t fp[32]; std::memset(fp, 0x3Au, sizeof(fp));
            std::vector<uint8_t> mhsp_v2;
            T_CHECK_MSG(q4::mongrelkv_q4rs_to_mhsp(q4rs0.data(), q4rs0.size(), hp, be->info().kv_type,
                                                   be->info().mtp, 64u, 0u, 1, fp, fp, fp, mhsp_v2, err) == q4::mongrelkv_status::ok, err);
            T_CHECK(write_raw_file(tmp / "root/p.mhsp", mhsp_v2.data(), mhsp_v2.size()));

            q4::mongrelkv_clear_hydrated_cache();
            q4::mongrelkv_reset_hydrated_cache_stats();
            const int32_t s1 = be->seq_new();
            q4::mongrelkv_load_request lreq;
            lreq.page_path = "p.mhsp";
            lreq.tenant_id = "offline-t1";
            const auto r1 = q4::mongrelkv_inject_q4_backend(*be, s1, hp, pol, lreq);
            T_CHECK_MSG(r1.status == q4::mongrelkv_status::ok, r1.error);
            T_CHECK(r1.n_tokens == 4u);
            const auto r2 = q4::mongrelkv_inject_q4_backend(*be, s1, hp, pol, lreq);
            T_CHECK_MSG(r2.status == q4::mongrelkv_status::ok, r2.error);
            const auto cstats = q4::mongrelkv_get_hydrated_cache_stats();
            T_CHECK(cstats.hits == 1u && cstats.misses == 1u && cstats.entries == 1u && cstats.total_bytes > q4rs0.size());
            be->seq_free(s1);

            // Standard cache_salt isolation + keep=0 ephemeral isolation in convo.
            q4::convo_options copt;
            copt.keep_max = 2; copt.keep_min = 2;
            q4::convo cv(*be, copt, {});
            std::vector<int64_t> snaps;
            T_CHECK(cv.prepare(prefix, {}, snaps, false, {}, true, "salt-a") == 0);
            auto ar = be->append(cv.seq(), in0, ao0);
            cv.read(prefix, 0, static_cast<int64_t>(prefix.size()), ar.snaps);
            T_CHECK(cv.prepare(full_ids, {}, snaps, false, {}, false, "salt-b") == 0);
            cv.end_ephemeral();
            T_CHECK(cv.prepare(full_ids, {}, snaps, false, {}, false, "salt-a") == 4);
            cv.end_ephemeral();
        }
        fs::remove_all(tmp, ec);
    }

    ++g_passed;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::string conf_s = resolve_conformance_dir(argc, argv);
    std::printf("Running MayaEngine (maya-core) MongrelKV tests (conformance=%s)...\n",
                conf_s.empty() ? "<offline>" : conf_s.c_str());

    test_self_contained_offline();
    if (!conf_s.empty()) {
        const std::filesystem::path conf(conf_s);
        test_conformance_positive(conf);
        test_conformance_negative(conf);
        test_conformance_rope(conf);
        test_security_and_filesystem(conf);
        test_sparse_mkkv_and_empty_swa(conf);
        test_real_qwen4_mhsp_e2e(conf);
        test_pr_review_regressions(conf);
        test_fast_crypto_and_mhsp_perf_parity(conf);
        test_wave2_mkkv_scope8_global_coverage_and_q4rs_cache(conf);
    } else {
        std::printf("Note: external MongrelKV conformance fixtures not found; ran self-contained offline suite.\n");
    }

    std::printf("MayaEngine (maya-core) MongrelKV tests: %s (%d groups passed, %d failed)\n",
                g_failed == 0 ? "PASS" : "FAIL", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
