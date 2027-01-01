// Spec: docs/maya-core/spec/mongrelkv.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// MongrelKV integration (MKKV v1/v2 sparse global-only KV, MHSP v1/v2 Qwen4 hybrid state,
// and CHSP v1/v2 fail-closed validation/dispatch). Consumes the canonical single-header
// <mongrelkv.h> library directly with zero duplicated wire codec code.

#pragma once

#ifndef Q4_ENABLE_MONGRELKV
#define Q4_ENABLE_MONGRELKV 1
#endif

#include "q4_backend.h"
#include "q4_model.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

enum class mongrelkv_status : int {
    ok = 0,
    invalid_request = 1,
    security_violation = 2,
    unsupported_architecture = 3,
    geometry_mismatch = 4,
    capacity_exceeded = 5,
    io_error = 6,
};

#if Q4_ENABLE_MONGRELKV
const char * mongrelkv_status_code(mongrelkv_status st);
#else
inline const char * mongrelkv_status_code(mongrelkv_status st) {
    switch (st) {
        case mongrelkv_status::ok: return "ok";
        case mongrelkv_status::invalid_request: return "invalid_request";
        case mongrelkv_status::security_violation: return "security_violation";
        case mongrelkv_status::unsupported_architecture: return "unsupported_architecture";
        case mongrelkv_status::geometry_mismatch: return "geometry_mismatch";
        case mongrelkv_status::capacity_exceeded: return "capacity_exceeded";
        case mongrelkv_status::io_error: return "io_error";
    }
    return "invalid_request";
}
#endif

enum class mongrelkv_page_format : uint8_t {
    unknown = 0,
    mkkv = 1,
    mhsp = 2,
    chsp = 3,
};

enum class mongrelkv_rope_style : uint8_t {
    proportional = 0,
    neox = 1,
    norm = 2,
    none = 3,
};

struct mongrelkv_policy {
    // Opt-in directory allowlist (--enable-mongrel-kv-dir). Disk loading fails closed when empty.
    std::vector<std::string> allowed_dirs;

    // Opt-in inline payload loading (disabled by default per spec/SECURITY.md).
    bool   allow_inline_pages = false;
    size_t max_inline_bytes   = 256u * 1024u * 1024u;

    // Optional manifest HMAC-SHA256 key. When require_hmac is true, an empty key fails closed.
    std::string hmac_key;
    bool        require_hmac = false;

    // Optional provenance expectations (must come from a verified sidecar manifest).
    std::string expected_system_prompt_sha256;
    bool        require_system_prompt_sha256 = false;

    std::string expected_base_fingerprint;  // vo_basis_sha256 (64 lowercase hex)
    bool        require_base_fingerprint = false;
    int         expected_is_oscar_rv_folded = -1;  // -1: unchecked, 0: false, 1: true

    // Optional hybrid envelope fingerprint expectations (64 lowercase hex each; empty = unchecked).
    std::string expected_model_fingerprint;
    std::string expected_tokenizer_fingerprint;
    std::string expected_adapter_fingerprint;

    bool enabled() const { return !allowed_dirs.empty() || allow_inline_pages; }
};

struct mongrelkv_manifest_provenance {
    bool        present = false;
    bool        hmac_verified = false;
    bool        raw_verified = false;
    bool        has_is_oscar_rv_folded = false;
    bool        is_oscar_rv_folded = false;
    int64_t     captured_token_origin = 0;
    std::string content_hash;
    std::string checksum;
    std::string system_prompt_sha256;
    std::string vo_basis_sha256;
    std::string base_fingerprint_schema;
    std::string payload_reference;
    std::string model_fingerprint;
};

struct mongrelkv_load_request {
    // Exactly one of page_path or inline_bytes may be supplied.
    std::string          page_path;
    std::vector<uint8_t> inline_bytes;
    bool                 is_inline = false;

    std::string tenant_id = "default";
    int64_t     pos_offset = 0;

    // Optional integrity pins supplied by caller/scheduler (verified in constant time).
    bool        check_crc32 = false;
    uint32_t    expected_crc32 = 0;
    std::string expected_sha256;
};

struct mongrelkv_loaded_page {
    mongrelkv_page_format         format = mongrelkv_page_format::unknown;
    std::vector<uint8_t>          wire_bytes;
    uint32_t                      crc32 = 0;
    std::string                   sha256_hex;
    mongrelkv_manifest_provenance provenance;
    std::string                   isolation_salt;
};

struct mongrelkv_inject_result {
    mongrelkv_status      status = mongrelkv_status::ok;
    mongrelkv_page_format format = mongrelkv_page_format::unknown;
    uint32_t              n_tokens = 0;
    uint32_t              n_layers = 0;
    std::string           page_sha256;
    std::string           isolation_salt;
    std::vector<int32_t>  prefix_tokens;
    std::string           error;
};

// Cryptographic prefix-cache isolation salt per spec/SECURITY.md section 5:
//   mongrelkv:<SHA256("mongrelkv:salt_v1:" || tenant_id || "\0" || le32(pos_offset) || "\0" ||
//                     system_prompt_sha256 || "\0" || base_fingerprint || ("\0" || page_sha256)*)>
std::string mongrelkv_compute_cache_salt(
    const std::string & tenant_id,
    uint32_t pos_offset,
    const std::string & system_prompt_sha256,
    const std::string & base_fingerprint,
    const std::vector<std::string> & page_sha256s);

// Escape any non-MongrelKV request cache_salt starting with "mongrelkv:" to "standard:" + salt.
#if Q4_ENABLE_MONGRELKV
std::string mongrelkv_escape_standard_salt(const std::string & caller_salt);
#else
inline std::string mongrelkv_escape_standard_salt(const std::string & caller_salt) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
        return std::string("standard:") + caller_salt;
    }
    return caller_salt;
}
#endif

#if Q4_ENABLE_MONGRELKV

// Load, confine, verify manifest/HMAC/provenance/CRC32/SHA-256, and detect wire format.
// Fails closed on any violation.
mongrelkv_status mongrelkv_load_and_verify(
    const mongrelkv_policy & policy,
    const mongrelkv_load_request & req,
    mongrelkv_loaded_page & out,
    std::string & err);

// Strict base64 decoder for opt-in inline page payloads.
bool mongrelkv_base64_decode(const std::string & b64, size_t max_out_bytes, std::vector<uint8_t> & out,
                             std::string & err);

// Fast hardware-accelerated / table-driven IEEE 802.3 CRC32 and FIPS 180-4 SHA-256
// (bit-exact with <mongrelkv.h> mk_crc32 / mk_sha256).
uint32_t mongrelkv_crc32_update(uint32_t crc, const uint8_t * data, size_t len);
uint32_t mongrelkv_crc32(const uint8_t * data, size_t len);

struct mongrelkv_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
};

void mongrelkv_sha256_init(mongrelkv_sha256_ctx & ctx);
void mongrelkv_sha256_update(mongrelkv_sha256_ctx & ctx, const uint8_t * data, size_t len);
void mongrelkv_sha256_final(mongrelkv_sha256_ctx & ctx, uint8_t out_digest[32]);
void mongrelkv_sha256(const uint8_t * data, size_t len, uint8_t out_digest[32]);

// Load an HMAC key from a 0600 regular file via O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC (<= 4096 bytes).
mongrelkv_status mongrelkv_read_hmac_key_file(const std::string & path, std::string & out_key, std::string & err);

// --- MHSP v1/v2 (Qwen4 GDN + QSA + PLE + MTP) hydration & extraction ------------------------------------------

// Validate and translate a decoded MHSP v1/v2 wire blob into a Q4RS v1 sequence state buffer
// matching the loaded model geometry and backend kv_type ("f32", "f16", "q8").
// Performs full two-phase validation before producing out_q4rs.
mongrelkv_status mongrelkv_mhsp_to_q4rs(
    const uint8_t * wire,
    size_t wire_len,
    const hparams & hp,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    int64_t n_ctx,
    int64_t pos_offset,
    const mongrelkv_policy & policy,
    std::vector<uint8_t> & out_q4rs,
    std::vector<int32_t> & out_tok_hist,
    uint32_t & out_n_layers,
    std::string & err);

// Extract a live Q4RS v1 sequence state (from backend::seq_write) into an official MHSP v1/v2 binary blob.
// recurrent_quant: 0 = v1 FP32, 1 = v2 Int8Group32, 2 = v2 Bf16.
// mhsp_kv_type: 0 = F16, 1 = Q8_0.
mongrelkv_status mongrelkv_q4rs_to_mhsp(
    const uint8_t * q4rs,
    size_t q4rs_len,
    const hparams & hp,
    const std::string & backend_kv_type,
    bool mtp_enabled,
    uint32_t tmax,
    uint8_t mhsp_kv_type,
    int recurrent_quant,
    const uint8_t model_fp[32],
    const uint8_t tok_fp[32],
    const uint8_t adapter_fp[32],
    std::vector<uint8_t> & out_mhsp,
    std::string & err);

// End-to-end atomic hydration into a q4::backend sequence for any MongrelKV format:
//   - MHSP v1/v2 -> native Qwen4 Q4RS hydration via be.seq_read() (using bounded hydrated Q4RS cache)
//   - MKKV v1/v2 -> fails closed with unsupported_architecture on hybrid GDN/PLE models
//   - CHSP v1/v2 -> strictly validated via mk_chsp_decode(), then fails closed with unsupported_architecture
mongrelkv_inject_result mongrelkv_inject_q4_backend(
    backend & be,
    int32_t seq,
    const hparams & hp,
    const mongrelkv_policy & policy,
    const mongrelkv_load_request & req);

// Bounded, thread-safe, tenant- & geometry-isolated hydrated Q4RS cache statistics & controls (I7).
struct mongrelkv_hydrated_cache_stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    size_t   entries = 0;
    size_t   total_bytes = 0;
    size_t   max_bytes = 0;
    size_t   max_entries = 0;
};

mongrelkv_hydrated_cache_stats mongrelkv_get_hydrated_cache_stats();
void mongrelkv_set_hydrated_cache_limits(size_t max_bytes, size_t max_entries);
void mongrelkv_clear_hydrated_cache();
void mongrelkv_reset_hydrated_cache_stats();

// --- MKKV v1/v2 sparse global-only KV cache + FP64 RoPE rebasing + empty-SWA semantics ------------------------

struct sparse_layer_config {
    uint16_t layer_id = 0;
    uint16_t head_dim = 0;
    uint16_t n_kv_heads = 0;
    bool     is_global = true;
    uint32_t swa_window = 0;  // sliding window size for local SWA layers (0 for global layers)
};

struct sparse_rope_config {
    mongrelkv_rope_style style = mongrelkv_rope_style::proportional;
    uint32_t             rope_dim = 128;
    double               rope_base = 1000000.0;
    double               freq_scale = 1.0;
    bool                 has_k_norm_after_rope = false;
    double               yarn_ext_factor = 0.0;
};

struct sparse_swa_skip_span {
    int64_t start = 0;
    int64_t len = 0;
};

// Concrete sparse Global + SWA KV cache implementing MKKV v1/v2 two-phase atomic hydration,
// FP64 RoPE rebasing, prior-tenant SWA scrubbing, and unpolluted empty-SWA attention masks
// (zero softmax denominator dilution on unpopulated SWA prefix spans).
struct sparse_kv_layer_buffer {
    sparse_layer_config config;
    std::vector<float>  k;        // [capacity * n_kv_heads * head_dim]
    std::vector<float>  v;        // [capacity * n_kv_heads * head_dim]
    std::vector<uint8_t> populated;  // [capacity]: 1 = valid KV written, 0 = empty/skipped
};

class sparse_kv_cache {
  public:
    sparse_kv_cache(std::vector<sparse_layer_config> layers, uint32_t max_tokens);

    uint32_t max_tokens() const { return max_tokens_; }
    uint32_t seq_len() const { return seq_len_; }
    const std::string & isolation_salt() const { return isolation_salt_; }
    const std::vector<sparse_swa_skip_span> & swa_skip_spans() const { return swa_skips_; }
    const std::vector<sparse_kv_layer_buffer> & layers() const { return layers_; }
    std::vector<sparse_kv_layer_buffer> & mutable_layers() { return layers_; }

    void clear();

    // Append one continuation token's K/V across all layers at position seq_len().
    // Returns false if full or shape mismatches.
    bool append_token_kv(uint16_t layer_id, const float * k_row, const float * v_row, size_t elems);
    void advance_seq_len(uint32_t new_len);

    // Two-phase atomic MKKV v1/v2 hydration:
    //   1. Parses & validates MKKV v1/v2 via mk_mkkv_parse() (finite check, overflow check, geometry check).
    //   2. Dequantizes all layers via mk_mkkv_dequantize_layer().
    //   3. Enforces spec/MKKV-v2.md section 6 fail-closed RoPE restrictions and rebases Keys in FP64
    //      via mk_rope_rebase_keys_f32() by delta_pos = pos_offset - captured_token_origin.
    //   4. Atomically commits hydrated global layers, scrubs prior-tenant data in omitted SWA layers
    //      across [pos_offset, pos_offset + n_tokens), records SWA skip spans so SWA attention
    //      never attends to unpopulated slots, and binds the cryptographic isolation salt.
    mongrelkv_status hydrate_mkkv(
        const uint8_t * wire,
        size_t wire_len,
        int64_t pos_offset,
        int64_t captured_token_origin,
        const sparse_rope_config & rope,
        const std::string & isolation_salt,
        bool strict_bolt_geometry,
        std::string & err);

    // Returns the exact valid key positions visible to a query at `query_pos` on `layer_id`.
    // For global layers: all populated positions <= query_pos.
    // For local SWA layers: populated positions in (query_pos - swa_window, query_pos] excluding
    // any unpopulated SWA skip span (guaranteeing zero phantom-zero denominator dilution).
    std::vector<int64_t> visible_positions(uint16_t layer_id, int64_t query_pos) const;

    // Exact FP32 causal scaled dot-product attention for one query head against hydrated cache.
    // Uses visible_positions() so skipped SWA spans contribute zero weight and zero denominator mass.
    bool attend_head(uint16_t layer_id, uint16_t kv_head, int64_t query_pos,
                     const float * q_vec, std::vector<float> & out_vec, std::string & err) const;

  private:
    const sparse_kv_layer_buffer * find_layer(uint16_t layer_id) const;
    sparse_kv_layer_buffer *       find_layer_mut(uint16_t layer_id);

    std::vector<sparse_kv_layer_buffer> layers_;
    uint32_t                            max_tokens_ = 0;
    uint32_t                            seq_len_ = 0;
    std::string                         isolation_salt_;
    std::vector<sparse_swa_skip_span>   swa_skips_;
};

// Direct validation helper for CHSP v1/v2 (returns unsupported_architecture when structurally valid,
// or invalid_request/security_violation on malformed/corrupt pages).
mongrelkv_status mongrelkv_validate_chsp_fail_closed(
    const uint8_t * wire,
    size_t wire_len,
    const mongrelkv_policy & policy,
    std::string & err);

// Direct validation helper for MKKV v1/v2 on Qwen4 engines (validates via mk_mkkv_parse first so
// corrupt/NaN/truncated MKKV blobs report invalid_request/security_violation, while valid MKKV
// blobs fail closed with unsupported_architecture).
mongrelkv_status mongrelkv_validate_mkkv_fail_closed(
    const uint8_t * wire,
    size_t wire_len,
    std::string & err);
#endif  // Q4_ENABLE_MONGRELKV

}  // namespace q4
