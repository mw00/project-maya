/* Spec: docs/maya-core/spec/mongrelkv.md */
/* SPDX-License-Identifier: Apache-2.0 */
/*
 * mongrelkv.h — Single-header C11 / C++17 reference library for MongrelKV
 * (Mindfall Approach 2 binary memory pages: MKKV v1/v2, MHSP v1/v2, CHSP v1/v2).
 *
 * Repository: https://github.com/VisorCraft/MongrelKV
 * Upstream dual-licensed: MIT OR Apache-2.0 (used here under Apache-2.0)
 *
 * Usage:
 *   In exactly ONE C or C++ translation unit:
 *       #define MONGRELKV_IMPLEMENTATION
 *       #include "mongrelkv.h"
 *
 *   In all other translation units:
 *       #include "mongrelkv.h"
 *
 *   Optionally define MONGRELKV_STATIC before including to give all functions
 *   internal (static) linkage.
 *
 * Dependencies:
 *   - C11 libc + <math.h> (link with -lm on Unix)
 *   - POSIX.1-2008 (<fcntl.h>, <sys/stat.h>, <unistd.h>) for mk_read_file_confined().
 *     When compiling strict -std=c11 and including standard headers BEFORE mongrelkv.h,
 *     pass -D_POSIX_C_SOURCE=200809L (or -D_XOPEN_SOURCE=700) on the compiler command
 *     line so O_NOFOLLOW, O_DIRECTORY, and openat() are exposed. Inspect availability
 *     at runtime via mk_has_confined_posix_loader() (or MK_HAS_CONFINED_POSIX_LOADER
 *     in the implementation TU).
 *
 * Ownership & error-path contract:
 *   - Every decode/parse/encode/load function resets all non-NULL caller output
 *     pointers/structs to zero/NULL BEFORE validating other arguments or platform
 *     capabilities, so calling the corresponding *_free() or mk_free() after any
 *     error return is always safe.
 *
 * Security & correctness invariants:
 *   - Fail closed on bad magic, version, flags, reserved bytes, truncation,
 *     trailing bytes, size/element overflow, >256 MiB wire or expanded FP32
 *     decompression-bomb ceiling, >4 MiB manifest JSON ceiling, unknown or
 *     duplicate JSON keys, and non-finite FP32/FP16/BF16 values.
 *   - Constant-time digest & HMAC-SHA256 verification with key-pad zeroization.
 *   - Descriptor-pinned openat(..., O_NOFOLLOW | O_DIRECTORY) + leaf O_NONBLOCK
 *     + fstat(S_ISREG) confined file loading preventing traversal, symlink escape,
 *     root/intermediate directory TOCTOU races, and FIFO hangs.
 *   - Zero external library dependencies; compiles cleanly under:
 *       cc  -std=c11   -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined
 *       c++ -std=c++17 -Wall -Wextra -Werror           -fsanitize=address,undefined
 */

#ifndef MONGRELKV_H_INCLUDED
#define MONGRELKV_H_INCLUDED

#if !defined(_WIN32) && !defined(_XOPEN_SOURCE) && !defined(_POSIX_C_SOURCE) && \
    !defined(_GNU_SOURCE) && !defined(__APPLE__)
#define _XOPEN_SOURCE 700
#endif

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
static_assert(CHAR_BIT == 8, "MongrelKV requires 8-bit bytes");
static_assert(sizeof(float) == 4, "MongrelKV requires 32-bit IEEE binary32 float");
static_assert(sizeof(double) == 8, "MongrelKV requires 64-bit IEEE binary64 double");
static_assert(sizeof(uint32_t) == 4, "MongrelKV requires 32-bit uint32_t");
#else
_Static_assert(CHAR_BIT == 8, "MongrelKV requires 8-bit bytes");
_Static_assert(sizeof(float) == 4, "MongrelKV requires 32-bit IEEE binary32 float");
_Static_assert(sizeof(double) == 8, "MongrelKV requires 64-bit IEEE binary64 double");
_Static_assert(sizeof(uint32_t) == 4, "MongrelKV requires 32-bit uint32_t");
#endif

#ifdef MONGRELKV_STATIC
#if defined(__GNUC__) || defined(__clang__)
#define MK_API static __attribute__((unused))
#else
#define MK_API static
#endif
#else
#define MK_API extern
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Constants
 * ========================================================================== */

#define MK_MAX_PAGE_BYTES           ((size_t)(256u * 1024u * 1024u))
#define MK_MAX_MANIFEST_BYTES       ((size_t)(4u * 1024u * 1024u))
#define MK_FINGERPRINT_BYTES        ((size_t)32u)
#define MK_SHA256_BYTES             ((size_t)32u)
#define MK_SHA256_HEX_LEN           ((size_t)64u)
#define MK_ROPE_MAX_DELTA_POS       ((int64_t)9007199254740991LL) /* 2^53 - 1 */
#define MK_ROPE_MAX_HEAD_DIM        ((size_t)65536u)
#define MK_CACHE_SALT_BUF_LEN       ((size_t)75u) /* "mongrelkv:" (10) + 64 hex + NUL */
#define MK_MONGRELKV_SALT_PREFIX    "mongrelkv:"
#define MK_STANDARD_SALT_ESCAPE_PREFIX "standard:"
#define MK_BASE_FINGERPRINT_SCHEMA_V1 "mindfall.base_vo_fingerprint.v1"
#define MK_BASE_FINGERPRINT_SCHEMA_V2 "mindfall.base_vo_fingerprint.v2"

/* MKKV (sparse global / mixed attention KV page) */
#define MK_MKKV_VERSION_V1          ((uint16_t)1u)
#define MK_MKKV_VERSION_V2          ((uint16_t)2u)
#define MK_MKKV_QUANT_MIXED_V2      ((uint8_t)0xFFu)
#define MK_MKKV_HEADER_BYTES        ((size_t)20u)
#define MK_MKKV_V1_LAYER_DESC_BYTES ((size_t)22u)
#define MK_MKKV_V2_LAYER_DESC_BYTES ((size_t)24u)
#define MK_MKKV_GROUP_SIZE          ((uint16_t)32u)
#define MK_MKKV_MAX_GENERIC_LAYERS  ((size_t)64u)

/* Bolt E4B canonical geometry */
#define MK_BOLT_N_KV_HEADS          ((uint16_t)2u)
#define MK_BOLT_LOCAL_HEAD_DIM      ((uint16_t)256u)
#define MK_BOLT_GLOBAL_HEAD_DIM     ((uint16_t)512u)

/* Shared Hybrid Envelope (MHSP / CHSP) */
#define MK_HYBRID_VERSION_V1        ((uint16_t)1u)
#define MK_HYBRID_VERSION_V2        ((uint16_t)2u)
#define MK_HYBRID_ENVELOPE_BYTES    ((size_t)152u)
#define MK_HYBRID_GROUP_SIZE        ((size_t)32u)

#define MK_HYBRID_FLAG_ENABLE_THINKING     ((uint16_t)0x0001u)
#define MK_HYBRID_FLAG_RECURRENT_MASK      ((uint16_t)0x000Eu)
#define MK_HYBRID_FLAG_RECURRENT_INT8_G32  ((uint16_t)0x0002u)
#define MK_HYBRID_FLAG_RECURRENT_BF16      ((uint16_t)0x0004u)

#define MK_HYBRID_KV_F16            ((uint8_t)0u)
#define MK_HYBRID_KV_Q8_0           ((uint8_t)1u)
#define MK_CHSP_KV_F32_REJECTED     ((uint8_t)2u)

/* MHSP (Qwen4 hybrid GDN + QSA + PLE state page) */
#define MK_MHSP_FIXED_HEADER_BYTES  ((size_t)76u)
#define MK_MHSP_LAYER_ROW_BYTES     ((size_t)16u)
#define MK_MHSP_INDEXER_RING_ENTRIES ((size_t)64u)

#define MK_MHSP_PRESENCE_KV         ((uint8_t)0x01u)
#define MK_MHSP_PRESENCE_INDEXER    ((uint8_t)0x02u)
#define MK_MHSP_PRESENCE_GDN        ((uint8_t)0x04u)
#define MK_MHSP_PRESENCE_CONV       ((uint8_t)0x08u)

#define MK_MHSP_LAYER_TYPE_GDN      ((uint8_t)1u)
#define MK_MHSP_LAYER_TYPE_QSA      ((uint8_t)2u)
#define MK_MHSP_LAYER_TYPE_MTP      ((uint8_t)3u)

/* CHSP (Cascade 3 hybrid Mamba-2 + attention/NoPE state page) */
#define MK_CHSP_FIXED_HEADER_BYTES  ((size_t)58u)

/* ============================================================================
 * Status & Enumerations
 * ========================================================================== */

typedef enum mk_status {
    MK_OK                      =   0,
    MK_ERR_INVALID_ARG         =  -1,
    MK_ERR_TRUNCATED           =  -2,
    MK_ERR_TRAILING_BYTES      =  -3,
    MK_ERR_BAD_MAGIC           =  -4,
    MK_ERR_UNSUPPORTED_VERSION =  -5,
    MK_ERR_BAD_FLAGS           =  -6,
    MK_ERR_BAD_HEADER          =  -7,
    MK_ERR_OVERFLOW            =  -8,
    MK_ERR_SIZE_LIMIT          =  -9,
    MK_ERR_NON_FINITE          = -10,
    MK_ERR_BAD_QUANT           = -11,
    MK_ERR_CRC_MISMATCH        = -12,
    MK_ERR_DIGEST_MISMATCH     = -13,
    MK_ERR_HMAC_MISMATCH       = -14,
    MK_ERR_SECURITY            = -15,
    MK_ERR_IO                  = -16,
    MK_ERR_ALLOC               = -17,
    MK_ERR_BUFFER_TOO_SMALL    = -18,
    MK_ERR_UNSUPPORTED         = -19
} mk_status_t;

typedef enum mk_format {
    MK_FORMAT_UNKNOWN = 0,
    MK_FORMAT_MKKV    = 1,
    MK_FORMAT_MHSP    = 2,
    MK_FORMAT_CHSP    = 3
} mk_format_t;

typedef enum mk_mkkv_scope {
    MK_SCOPE_FULL_0_23         = 0,
    MK_SCOPE_TOP_17_23         = 1,
    MK_SCOPE_DONOR_22_23       = 2,
    MK_SCOPE_DONOR_23_ONLY     = 3,
    MK_SCOPE_FA_5_11_17_23     = 4,
    MK_SCOPE_FA_PLUS_22        = 5,
    MK_SCOPE_FA_PLUS_TOP17     = 6,
    MK_SCOPE_TOP_11_23         = 7,
    MK_SCOPE_GENERIC_GLOBAL    = 8,
    MK_SCOPE_GENERIC_MLA       = 9
} mk_mkkv_scope_t;

typedef enum mk_mkkv_quant {
    MK_MKKV_QUANT_BF16     = 0,
    MK_MKKV_QUANT_INT8_G32 = 1,
    MK_MKKV_QUANT_INT4_G32 = 2
} mk_mkkv_quant_t;

typedef enum mk_hybrid_recurrent_quant {
    MK_RECURRENT_FP32     = 0,
    MK_RECURRENT_INT8_G32 = 1,
    MK_RECURRENT_BF16     = 2
} mk_hybrid_recurrent_quant_t;

typedef enum mk_rope_style {
    MK_ROPE_PROPORTIONAL = 0, /* Gemma4 / Bolt: pairs (j, j + head_dim/2), base^(-2j / head_dim) */
    MK_ROPE_NEOX         = 1, /* NeoX split-half: pairs (j, j + rope_dim/2), base^(-2j / rope_dim) */
    MK_ROPE_NORM         = 2, /* Interleaved NORM: pairs (2j, 2j + 1), base^(-2j / rope_dim) */
    MK_ROPE_NONE         = 3  /* Pure NoPE (e.g. Cascade 3 rope_dim == 0): no-op */
} mk_rope_style_t;

/* ============================================================================
 * Data Structures
 * ========================================================================== */

typedef struct mk_sha256_ctx {
    uint32_t state[8];
    uint64_t total_bits;
    uint8_t  buf[64];
    size_t   buf_len;
} mk_sha256_ctx_t;

/* Zero-copy view of one layer inside a parsed MKKV v1/v2 buffer. */
typedef struct mk_mkkv_layer_view {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant;
    const uint8_t  *k_data;
    size_t          k_data_len;
    const uint8_t  *v_data;
    size_t          v_data_len;
    const uint8_t  *k_scales_f16;
    size_t          k_scales_len;
    const uint8_t  *v_scales_f16;
    size_t          v_scales_len;
} mk_mkkv_layer_view_t;

typedef struct mk_mkkv_page {
    uint16_t              version;
    mk_mkkv_scope_t       scope;
    mk_mkkv_quant_t       page_quant;
    uint16_t              group_size;
    uint16_t              n_kv_heads;
    uint32_t              n_tokens;
    uint16_t              n_layers;
    uint8_t               is_mixed_v2;
    mk_mkkv_layer_view_t *layers;
} mk_mkkv_page_t;

/* Owned input description for encoding an MKKV v1 or v2 page from FP32 K/V. */
typedef struct mk_mkkv_layer_input {
    uint16_t        layer_id;
    uint16_t        head_dim;
    uint8_t         is_global;
    mk_mkkv_quant_t quant; /* used per-layer in v2; must match page quant in v1 */
    const float    *k_f32; /* [n_tokens * n_kv_heads * head_dim] */
    const float    *v_f32; /* [n_tokens * n_kv_heads * head_dim] */
} mk_mkkv_layer_input_t;

/* Shared 152-byte envelope for MHSP and CHSP. */
typedef struct mk_hybrid_envelope {
    uint8_t                     magic[4];
    uint16_t                    version;
    uint16_t                    flags;
    uint32_t                    header_bytes;
    uint32_t                    payload_bytes;
    uint32_t                    n_pos;
    uint32_t                    tmax;
    uint8_t                     model_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     tokenizer_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     adapter_fingerprint[MK_FINGERPRINT_BYTES];
    uint8_t                     prefix_token_sha256[MK_FINGERPRINT_BYTES];
    mk_hybrid_recurrent_quant_t recurrent_quant;
} mk_hybrid_envelope_t;

/* MHSP (Qwen4) fixed family header (76 bytes). */
typedef struct mk_mhsp_header {
    uint32_t hidden;
    uint32_t n_layers;
    uint32_t n_qsa;
    uint32_t n_gdn;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t idx_hd;
    uint32_t idx_kpool;
    uint32_t ple_index;
    uint32_t hc;
    uint32_t gdn_nk;
    uint32_t gdn_nv;
    uint32_t gdn_dk;
    uint32_t gdn_dv;
    uint32_t gdn_dconv;
    uint32_t ple_conv_k;
    uint32_t ple_ngram;
    uint32_t vocab;
    uint8_t  kv_type;
    uint8_t  has_mtp;
    uint8_t  enable_thinking;
    uint8_t  reserved;
} mk_mhsp_header_t;

typedef struct mk_mhsp_layer_row {
    uint16_t layer_id;
    uint8_t  layer_type;
    uint8_t  presence;
    uint32_t pool_stride;
    uint32_t n_pool;
    uint32_t reserved;
} mk_mhsp_layer_row_t;

typedef struct mk_mhsp_layer {
    mk_mhsp_layer_row_t row;
    uint8_t            *k_bytes;
    uint8_t            *v_bytes;
    size_t              kv_bytes_len;
    float              *indexer_ring;        /* [64 * idx_hd] if MK_MHSP_PRESENCE_INDEXER */
    size_t              indexer_ring_len;
    float              *indexer_pooled_keys; /* [n_pool * idx_hd] */
    size_t              indexer_pooled_len;
    float              *gdn_conv_state;      /* [(gdn_dconv-1) * gdn_c] if MK_MHSP_PRESENCE_CONV */
    size_t              gdn_conv_len;
    float              *gdn_state;           /* [gdn_nv * gdn_dv * gdn_dk] FP32 restored if MK_MHSP_PRESENCE_GDN */
    size_t              gdn_state_len;
} mk_mhsp_layer_t;

typedef struct mk_mhsp_page {
    mk_hybrid_envelope_t envelope;
    mk_mhsp_header_t     header;
    mk_mhsp_layer_t     *layers;
    size_t               n_layer_rows;
    float               *ple_conv;     /* [(ple_conv_k-1) * ple_ngram * hc * hidden] */
    size_t               ple_conv_len;
    int32_t             *tok_hist;     /* [n_pos] */
    size_t               tok_hist_len;
    float               *last_h_nextn; /* [hc * hidden] */
    size_t               last_h_nextn_len;
} mk_mhsp_page_t;

/* CHSP (Cascade 3) family header (58 fixed + variable position_contract & layer_pattern). */
typedef struct mk_chsp_header {
    uint32_t hidden;
    uint32_t n_mamba;
    uint32_t n_attn;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rope_dim;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_inner_size;
    uint32_t ssm_n_groups;
    uint32_t ssm_state_size;
    uint32_t ssm_n_heads;
    uint32_t ssm_head_dim;
    uint8_t  kv_type;
    uint8_t  last_hidden_valid;
    uint8_t *position_contract;
    uint16_t position_contract_len;
    uint8_t *layer_pattern;
    uint16_t layer_pattern_len;
} mk_chsp_header_t;

typedef struct mk_chsp_mamba_layer {
    float *conv_state; /* [(ssm_conv_kernel-1) * conv_dim] */
    size_t conv_len;
    float *ssm_state;  /* [ssm_n_heads * ssm_head_dim * ssm_state_size] FP32 restored */
    size_t ssm_len;
} mk_chsp_mamba_layer_t;

typedef struct mk_chsp_attn_layer {
    uint8_t *k_bytes;
    uint8_t *v_bytes;
    size_t   kv_bytes_len;
} mk_chsp_attn_layer_t;

typedef struct mk_chsp_page {
    mk_hybrid_envelope_t   envelope;
    mk_chsp_header_t       header;
    mk_chsp_mamba_layer_t *mamba_layers;
    size_t                 n_mamba_layers;
    mk_chsp_attn_layer_t  *attn_layers;
    size_t                 n_attn_layers;
    float                 *last_hidden; /* [hidden] */
    size_t                 last_hidden_len;
} mk_chsp_page_t;

/* RoPE position rebasing parameters. */
typedef struct mk_rope_params {
    mk_rope_style_t style;
    size_t          head_dim;
    size_t          rope_dim;
    double          rope_base;
    double          freq_scale;            /* 1.0 for standard RoPE; must be finite and > 0.0 */
    int             has_k_norm_after_rope; /* non-zero fails closed when delta_pos != 0 */
    double          ext_factor;            /* YaRN ext_factor: must be finite; != 0.0 fails closed on delta_pos != 0 */
    const double   *freq_factors;          /* optional per-pair divisor factors [rope_dim/2], finite & > 0 */
    size_t          freq_factors_len;      /* must be 0 when freq_factors == NULL, else rope_dim / 2 */
} mk_rope_params_t;

/* Owned UTF-8 string (NUL-terminated for convenience; len preserves exact byte count). */
typedef struct mk_str {
    char  *ptr;
    size_t len;
} mk_str_t;

typedef struct mk_u64_pair {
    uint64_t first;
    uint64_t second;
} mk_u64_pair_t;

typedef struct mk_chunk_span {
    mk_str_t id;
    uint32_t start;
    uint32_t end;
} mk_chunk_span_t;

typedef struct mk_ordered_revision {
    int64_t  memory_id;
    int64_t  revision_id;
    int64_t  lineage_id;
    mk_str_t content_hash;
    int64_t  valid_from_ts;
    int64_t  valid_to_ts;
    int64_t  repo_id;
} mk_ordered_revision_t;

typedef struct mk_base_fingerprint {
    int       has_schema;
    mk_str_t  schema;
    int       has_base_model_name_or_path;
    mk_str_t  base_model_name_or_path;
    int       has_vo_basis_sha256;
    mk_str_t  vo_basis_sha256;
    int       has_is_oscar_rv_folded;
    uint8_t   is_oscar_rv_folded;
    int       has_rotation_kind;
    mk_str_t  rotation_kind;
    int       has_rotation_layers;
    uint32_t *rotation_layers;
    size_t    rotation_layers_len;
    int       has_rotation_sha256;
    mk_str_t  rotation_sha256;
} mk_base_fingerprint_t;

typedef struct mk_manifest {
    int64_t                memory_id;
    int64_t                revision_id;
    int                    has_parent_id;
    int64_t                parent_id;
    int64_t                lineage_id;
    int64_t                principal_scope[2];
    uint64_t               policy_generation;
    uint64_t               transaction_generation;
    int64_t                valid_from_ts;
    int64_t                valid_to_ts;
    mk_str_t               content_hash;
    mk_u64_pair_t         *source_byte_ranges;
    size_t                 source_byte_ranges_len;
    mk_str_t               tokenizer_fingerprint;
    uint32_t              *token_ids;
    size_t                 token_ids_len;
    mk_u64_pair_t         *byte_token_map;
    size_t                 byte_token_map_len;
    mk_str_t               embedder_fingerprint;
    mk_str_t               representation_kind;
    mk_str_t               model_fingerprint;
    int                    has_adapter_fingerprint;
    mk_str_t               adapter_fingerprint;
    uint16_t              *layer_set;
    size_t                 layer_set_len;
    uint64_t              *shape;
    size_t                 shape_len;
    mk_str_t               dtype;
    mk_str_t               quantization;
    mk_str_t               position_contract;
    mk_str_t               payload_reference;
    mk_str_t               checksum;
    int                    has_manifest_hmac_hex;
    mk_str_t               manifest_hmac_hex;
    int                    has_manifest_schema;
    uint32_t               manifest_schema;
    mk_ordered_revision_t *ordered_revisions;
    size_t                 ordered_revisions_len;
    int                    has_prefix_token_sha256;
    mk_str_t               prefix_token_sha256;
    int                    has_n_pos;
    uint32_t               n_pos;
    int                    has_tmax;
    uint32_t               tmax;
    int                    has_enable_thinking;
    uint8_t                enable_thinking;
    int                    has_separator;
    mk_str_t               separator;
    int                    has_family;
    mk_str_t               family;
    int                    has_question_sha256;
    mk_str_t               question_sha256;
    int                    has_system_prompt_sha256;
    mk_str_t               system_prompt_sha256;
    mk_chunk_span_t       *chunk_spans;
    size_t                 chunk_spans_len;
    int                    has_rank0_chunk_id;
    mk_str_t               rank0_chunk_id;
    uint8_t                chunk_layout_unknown;
    int64_t               *constituent_memory_ids;
    size_t                 constituent_memory_ids_len;
    int                    has_captured_token_origin;
    uint32_t               captured_token_origin;
    int                    has_base_fingerprint;
    mk_base_fingerprint_t  base_fingerprint;
} mk_manifest_t;

/* Complete authenticated-bundle verification policy (mk_verify_manifest_bundle). */
typedef struct mk_bundle_policy {
    int            check_crc32;
    uint32_t       expected_crc32;
    const char    *expected_page_sha256;
    const uint8_t *hmac_key;
    size_t         hmac_key_len;
    int            require_manifest;
    int            require_checksum;
    int            require_system_prompt_sha256;
    const char    *expected_system_prompt_sha256;
    int            require_base_fingerprint;
    const char    *expected_vo_basis_sha256;
    int            check_is_oscar_rv_folded;
    int            expected_is_oscar_rv_folded;
    const char    *expected_model_fingerprint;
    const char    *expected_tokenizer_fingerprint;
    const char    *expected_adapter_fingerprint;
    const char    *expected_prefix_token_sha256;
    int            is_hybrid_page;
    int            check_principal_scope;
    int64_t        expected_principal_scope[2];
    int            check_min_policy_generation;
    uint64_t       min_policy_generation;
    int            check_min_transaction_generation;
    uint64_t       min_transaction_generation;
    int            check_valid_ts;
    int64_t        current_unix_ts;
} mk_bundle_policy_t;

/* Optional low-level primitive expectations for mk_verify_page_security().
 * Prefer mk_verify_manifest_bundle() to establish authenticated manifest provenance. */
typedef struct mk_security_expectations {
    int         check_crc32;
    uint32_t    expected_crc32;
    const char *expected_sha256_hex;            /* NULL to skip */
    const char *expected_system_prompt_sha256;  /* NULL to skip */
    const char *observed_system_prompt_sha256;  /* required when expected != NULL */
    const char *expected_base_fingerprint_hex;  /* NULL to skip (vo_basis_sha256 / digest) */
    const char *observed_base_fingerprint_hex;  /* required when expected != NULL */
} mk_security_expectations_t;

/* ============================================================================
 * Public Function Declarations
 * ========================================================================== */

/* Status & format utilities */
MK_API const char *mk_status_str(mk_status_t st);
MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len);
MK_API int         mk_has_confined_posix_loader(void);
MK_API void        mk_free(void *ptr);

/* CRC32, SHA-256, HMAC-SHA256, canonical manifest JSON, bundle & cache-salt security */
MK_API uint32_t    mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len);
MK_API uint32_t    mk_crc32(const uint8_t *data, size_t len);

MK_API void        mk_sha256_init(mk_sha256_ctx_t *ctx);
MK_API void        mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len);
MK_API void        mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]);
MK_API void        mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex);
MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]);

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]);
MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex);
MK_API mk_status_t mk_base_fingerprint_parse(
    const uint8_t *json, size_t len, int require_schema, mk_base_fingerprint_t *out);
MK_API void        mk_base_fingerprint_free(mk_base_fingerprint_t *fp);
MK_API mk_status_t mk_manifest_parse(
    const uint8_t *json, size_t len, mk_manifest_t *out);
MK_API void        mk_manifest_free(mk_manifest_t *manifest);
MK_API mk_status_t mk_manifest_canonical_signing_json(
    const mk_manifest_t *manifest, uint8_t **out_json, size_t *out_len);
MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len);
MK_API mk_status_t mk_verify_manifest_bundle(
    const uint8_t *page_bytes, size_t page_len,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest);
MK_API mk_status_t mk_verify_manifest_bundle_prehashed(
    const uint8_t *page_bytes, size_t page_len,
    int has_page_crc32, uint32_t page_crc32,
    const uint8_t *page_sha256_or_null,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest);
MK_API mk_status_t mk_derive_cache_salt(
    const char *tenant_id,
    uint32_t pos_offset,
    const char *system_prompt_sha256,
    const char *base_fingerprint_hex,
    const char *const *page_sha256s,
    size_t n_pages,
    char out_salt[MK_CACHE_SALT_BUF_LEN]);
MK_API mk_status_t mk_escape_standard_cache_salt(
    const char *raw_salt,
    char *out_buf, size_t out_cap, size_t *out_len);

MK_API int         mk_ct_eq(const void *a, const void *b, size_t len);
MK_API int         mk_ct_eq_hex32(const char *hex_a, const char *hex_b);
MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]);
MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp);

/* IEEE-754 FP16 / BF16 <-> FP32 conversion */
MK_API float       mk_bf16_to_f32(uint16_t bits);
MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out);
MK_API float       mk_f16_to_f32(uint16_t bits);
MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out);
MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out);

/* MKKV v1 / v2 codec */
MK_API int         mk_mkkv_is_global_layer(uint16_t layer_id);
MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count);
MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out);
MK_API void        mk_mkkv_page_free(mk_mkkv_page_t *page);
MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32);
MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems);
MK_API mk_status_t mk_mkkv_dequantize_tensor_to_bf16(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, uint16_t *out_bf16);
MK_API mk_status_t mk_mkkv_dequantize_tensor_to_f16(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, uint16_t *out_f16);
MK_API mk_status_t mk_mkkv_dequantize_layer_to_bf16(
    const mk_mkkv_page_t *page, size_t layer_idx,
    uint16_t *out_k_bf16, uint16_t *out_v_bf16, size_t out_elems);
MK_API mk_status_t mk_mkkv_dequantize_layer_to_f16(
    const mk_mkkv_page_t *page, size_t layer_idx,
    uint16_t *out_k_f16, uint16_t *out_v_f16, size_t out_elems);
MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len);
MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len);

/* Shared hybrid envelope, recurrent-state, and attention KV helpers */
MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out);
MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter);
MK_API mk_status_t mk_hybrid_envelope_verify_serving_contract(
    const mk_hybrid_envelope_t *env,
    const uint8_t expected_model[MK_FINGERPRINT_BYTES],
    const uint8_t expected_tokenizer[MK_FINGERPRINT_BYTES],
    const uint8_t expected_adapter[MK_FINGERPRINT_BYTES],
    const uint8_t expected_prefix_token_sha256[MK_FINGERPRINT_BYTES]);
MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes);
MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32);
MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim);
MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems);
MK_API mk_status_t mk_hybrid_kv_quantize_q8_0(
    const float *values, size_t n_elements,
    uint8_t **out_bytes, size_t *out_len);

/* MHSP v1 / v2 (Qwen4) codec */
MK_API mk_status_t mk_mhsp_decode(
    const uint8_t *data, size_t len, mk_mhsp_page_t *out);
MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_mhsp_page_free(mk_mhsp_page_t *page);

/* CHSP v1 / v2 (Cascade 3) codec */
MK_API mk_status_t mk_chsp_decode(
    const uint8_t *data, size_t len, mk_chsp_page_t *out);
MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len);
MK_API void        mk_chsp_page_free(mk_chsp_page_t *page);

/* FP64-accumulated RoPE position rebasing */
MK_API mk_status_t mk_rope_rebase_keys_f32_checked(
    float *keys, size_t keys_len, size_t n_vecs, int64_t delta_pos,
    const mk_rope_params_t *params);
MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params);

/* Confined POSIX file & bundle loaders (single pinned parent dirfd, O_NOFOLLOW + O_NONBLOCK + fstat S_ISREG) */
typedef struct {
    uint8_t *page_bytes;
    size_t   page_len;
    uint8_t *manifest_json;
    size_t   manifest_len;
    int      has_manifest;
    uint8_t *raw_bytes;
    size_t   raw_len;
    int      has_raw;
} mk_confined_bundle_t;

MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len);
MK_API mk_status_t mk_read_confined_bundle(
    const char *allowed_dir, const char *req_path, size_t max_page_bytes,
    mk_confined_bundle_t *out);
MK_API void mk_confined_bundle_free(mk_confined_bundle_t *bundle);

#ifdef __cplusplus
}
#endif

/* ============================================================================
 * Implementation
 * ========================================================================== */
#ifdef MONGRELKV_IMPLEMENTATION

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if !defined(_WIN32) && defined(O_NOFOLLOW) && defined(O_DIRECTORY)
#define MK_HAS_CONFINED_POSIX_LOADER 1
#else
#define MK_HAS_CONFINED_POSIX_LOADER 0
#endif

#if !defined(MONGRELKV_DISABLE_HW_SHA256) && \
    defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 7) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 6))
#define MK_HAS_X86_SHANI_DISPATCH 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define MK_HAS_X86_SHANI_DISPATCH 0
#endif

#if !defined(MONGRELKV_DISABLE_HW_SHA256) && \
    defined(__aarch64__) && \
    (defined(__LITTLE_ENDIAN__) || \
     (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)) && \
    ((defined(__clang__) && __clang_major__ >= 7) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 7))
#define MK_HAS_ARM64_SHA2_DISPATCH 1
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#else
#define MK_HAS_ARM64_SHA2_DISPATCH 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ----------------------------------------------------------------------------
 * Internal overflow-checked arithmetic, UB-free signed byte, & endian helpers
 * -------------------------------------------------------------------------- */

static int8_t mk_u8_to_i8(uint8_t b) {
    return (b < 128u) ? (int8_t)b : (int8_t)((int)b - 256);
}

static uint8_t mk_i8_to_u8(int q) {
    return (q >= 0) ? (uint8_t)q : (uint8_t)(256 + q);
}

static int mk_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int mk_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int mk_add_size(size_t a, size_t b, size_t *out) {
    if (b > SIZE_MAX - a) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static mk_status_t mk_checked_byte_len(
    const uint64_t *factors, size_t n_factors, size_t max_bytes, size_t *out) {
    uint64_t total = 1u;
    size_t i;
    for (i = 0u; i < n_factors; ++i) {
        if (!mk_mul_u64(total, factors[i], &total)) {
            return MK_ERR_OVERFLOW;
        }
    }
    if (total > (uint64_t)max_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (size_t)total;
    return MK_OK;
}

static uint16_t mk_read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8u));
}

static uint32_t mk_read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8u) |
           ((uint32_t)p[2] << 16u) |
           ((uint32_t)p[3] << 24u);
}

static int32_t mk_read_i32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    int32_t s = 0;
    memcpy(&s, &u, sizeof(s));
    return s;
}

static float mk_read_f32_le(const uint8_t *p) {
    uint32_t u = mk_read_u32_le(p);
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static void mk_write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
}

static void mk_write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8u) & 0xFFu);
    p[2] = (uint8_t)((v >> 16u) & 0xFFu);
    p[3] = (uint8_t)((v >> 24u) & 0xFFu);
}

static void mk_write_i32_le(uint8_t *p, int32_t v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_write_f32_le(uint8_t *p, float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    mk_write_u32_le(p, u);
}

static void mk_secure_zero(void *ptr, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)ptr;
    size_t i;
    for (i = 0u; i < len; ++i) {
        p[i] = 0u;
    }
}

typedef struct mk_buf {
    uint8_t *data;
    size_t   len;
    size_t   cap;
} mk_buf_t;

static mk_status_t mk_buf_reserve(mk_buf_t *b, size_t add) {
    size_t need = 0u;
    size_t new_cap;
    uint8_t *p;
    if (!mk_add_size(b->len, add, &need)) {
        return MK_ERR_OVERFLOW;
    }
    if (need > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (need <= b->cap) {
        return MK_OK;
    }
    new_cap = (b->cap == 0u) ? 256u : b->cap;
    while (new_cap < need) {
        if (new_cap > MK_MAX_PAGE_BYTES / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->data, new_cap);
    if (p == NULL) {
        return MK_ERR_ALLOC;
    }
    b->data = p;
    b->cap = new_cap;
    return MK_OK;
}

static mk_status_t mk_buf_push_bytes(mk_buf_t *b, const void *src, size_t n) {
    mk_status_t st;
    if (n == 0u) {
        return MK_OK;
    }
    st = mk_buf_reserve(b, n);
    if (st != MK_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return MK_OK;
}

static mk_status_t mk_buf_push_u8(mk_buf_t *b, uint8_t v) {
    return mk_buf_push_bytes(b, &v, 1u);
}

static mk_status_t mk_buf_push_u16(mk_buf_t *b, uint16_t v) {
    uint8_t tmp[2];
    mk_write_u16_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 2u);
}

static mk_status_t mk_buf_push_u32(mk_buf_t *b, uint32_t v) {
    uint8_t tmp[4];
    mk_write_u32_le(tmp, v);
    return mk_buf_push_bytes(b, tmp, 4u);
}

static mk_status_t mk_buf_push_f32_slice(mk_buf_t *b, const float *vals, size_t n) {
    mk_status_t st;
    size_t nbytes = 0u;
    size_t i;
    if (n == 0u) {
        return MK_OK;
    }
    if (vals == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (n > MK_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n * 4u;
    st = mk_buf_reserve(b, nbytes);
    if (st != MK_OK) {
        return st;
    }
    for (i = 0u; i < n; ++i) {
        if (!isfinite(vals[i])) {
            return MK_ERR_NON_FINITE;
        }
        mk_write_f32_le(b->data + b->len + i * 4u, vals[i]);
    }
    b->len += nbytes;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * Status & Format Utilities
 * -------------------------------------------------------------------------- */

MK_API const char *mk_status_str(mk_status_t st) {
    switch (st) {
        case MK_OK:                      return "ok";
        case MK_ERR_INVALID_ARG:         return "invalid argument";
        case MK_ERR_TRUNCATED:           return "truncated buffer";
        case MK_ERR_TRAILING_BYTES:      return "trailing unparsed bytes";
        case MK_ERR_BAD_MAGIC:           return "unknown or mismatched magic";
        case MK_ERR_UNSUPPORTED_VERSION: return "unsupported wire version";
        case MK_ERR_BAD_FLAGS:           return "invalid or non-zero reserved flags";
        case MK_ERR_BAD_HEADER:          return "invalid header geometry or field";
        case MK_ERR_OVERFLOW:            return "integer size overflow";
        case MK_ERR_SIZE_LIMIT:          return "page or expanded size exceeds 256 MiB ceiling";
        case MK_ERR_NON_FINITE:          return "non-finite floating-point value (NaN/Inf)";
        case MK_ERR_BAD_QUANT:           return "invalid quantization code or non-canonical block";
        case MK_ERR_CRC_MISMATCH:        return "CRC32 mismatch";
        case MK_ERR_DIGEST_MISMATCH:     return "SHA-256 or fingerprint mismatch";
        case MK_ERR_HMAC_MISMATCH:       return "HMAC-SHA256 verification failed";
        case MK_ERR_SECURITY:            return "security policy violation";
        case MK_ERR_IO:                  return "I/O error";
        case MK_ERR_ALLOC:               return "out of memory";
        case MK_ERR_BUFFER_TOO_SMALL:    return "output buffer too small";
        case MK_ERR_UNSUPPORTED:         return "unsupported operation";
    }
    return "unknown error";
}

MK_API mk_format_t mk_detect_format(const uint8_t *data, size_t len) {
    if (data == NULL || len < 4u) {
        return MK_FORMAT_UNKNOWN;
    }
    if (memcmp(data, "MKKV", 4u) == 0) {
        return MK_FORMAT_MKKV;
    }
    if (memcmp(data, "MHSP", 4u) == 0) {
        return MK_FORMAT_MHSP;
    }
    if (memcmp(data, "CHSP", 4u) == 0) {
        return MK_FORMAT_CHSP;
    }
    return MK_FORMAT_UNKNOWN;
}

MK_API int mk_has_confined_posix_loader(void) {
    return MK_HAS_CONFINED_POSIX_LOADER;
}

MK_API void mk_free(void *ptr) {
    free(ptr);
}

/* ----------------------------------------------------------------------------
 * IEEE 802.3 / ISO 3309 CRC32 (Slicing-by-8, thread-safe read-only LUT)
 * -------------------------------------------------------------------------- */

static const uint32_t MK_CRC32_T[8][256] = {
    {
        0x00000000u, 0x77073096u, 0xee0e612cu, 0x990951bau, 0x076dc419u, 0x706af48fu, 0xe963a535u, 0x9e6495a3u,
        0x0edb8832u, 0x79dcb8a4u, 0xe0d5e91eu, 0x97d2d988u, 0x09b64c2bu, 0x7eb17cbdu, 0xe7b82d07u, 0x90bf1d91u,
        0x1db71064u, 0x6ab020f2u, 0xf3b97148u, 0x84be41deu, 0x1adad47du, 0x6ddde4ebu, 0xf4d4b551u, 0x83d385c7u,
        0x136c9856u, 0x646ba8c0u, 0xfd62f97au, 0x8a65c9ecu, 0x14015c4fu, 0x63066cd9u, 0xfa0f3d63u, 0x8d080df5u,
        0x3b6e20c8u, 0x4c69105eu, 0xd56041e4u, 0xa2677172u, 0x3c03e4d1u, 0x4b04d447u, 0xd20d85fdu, 0xa50ab56bu,
        0x35b5a8fau, 0x42b2986cu, 0xdbbbc9d6u, 0xacbcf940u, 0x32d86ce3u, 0x45df5c75u, 0xdcd60dcfu, 0xabd13d59u,
        0x26d930acu, 0x51de003au, 0xc8d75180u, 0xbfd06116u, 0x21b4f4b5u, 0x56b3c423u, 0xcfba9599u, 0xb8bda50fu,
        0x2802b89eu, 0x5f058808u, 0xc60cd9b2u, 0xb10be924u, 0x2f6f7c87u, 0x58684c11u, 0xc1611dabu, 0xb6662d3du,
        0x76dc4190u, 0x01db7106u, 0x98d220bcu, 0xefd5102au, 0x71b18589u, 0x06b6b51fu, 0x9fbfe4a5u, 0xe8b8d433u,
        0x7807c9a2u, 0x0f00f934u, 0x9609a88eu, 0xe10e9818u, 0x7f6a0dbbu, 0x086d3d2du, 0x91646c97u, 0xe6635c01u,
        0x6b6b51f4u, 0x1c6c6162u, 0x856530d8u, 0xf262004eu, 0x6c0695edu, 0x1b01a57bu, 0x8208f4c1u, 0xf50fc457u,
        0x65b0d9c6u, 0x12b7e950u, 0x8bbeb8eau, 0xfcb9887cu, 0x62dd1ddfu, 0x15da2d49u, 0x8cd37cf3u, 0xfbd44c65u,
        0x4db26158u, 0x3ab551ceu, 0xa3bc0074u, 0xd4bb30e2u, 0x4adfa541u, 0x3dd895d7u, 0xa4d1c46du, 0xd3d6f4fbu,
        0x4369e96au, 0x346ed9fcu, 0xad678846u, 0xda60b8d0u, 0x44042d73u, 0x33031de5u, 0xaa0a4c5fu, 0xdd0d7cc9u,
        0x5005713cu, 0x270241aau, 0xbe0b1010u, 0xc90c2086u, 0x5768b525u, 0x206f85b3u, 0xb966d409u, 0xce61e49fu,
        0x5edef90eu, 0x29d9c998u, 0xb0d09822u, 0xc7d7a8b4u, 0x59b33d17u, 0x2eb40d81u, 0xb7bd5c3bu, 0xc0ba6cadu,
        0xedb88320u, 0x9abfb3b6u, 0x03b6e20cu, 0x74b1d29au, 0xead54739u, 0x9dd277afu, 0x04db2615u, 0x73dc1683u,
        0xe3630b12u, 0x94643b84u, 0x0d6d6a3eu, 0x7a6a5aa8u, 0xe40ecf0bu, 0x9309ff9du, 0x0a00ae27u, 0x7d079eb1u,
        0xf00f9344u, 0x8708a3d2u, 0x1e01f268u, 0x6906c2feu, 0xf762575du, 0x806567cbu, 0x196c3671u, 0x6e6b06e7u,
        0xfed41b76u, 0x89d32be0u, 0x10da7a5au, 0x67dd4accu, 0xf9b9df6fu, 0x8ebeeff9u, 0x17b7be43u, 0x60b08ed5u,
        0xd6d6a3e8u, 0xa1d1937eu, 0x38d8c2c4u, 0x4fdff252u, 0xd1bb67f1u, 0xa6bc5767u, 0x3fb506ddu, 0x48b2364bu,
        0xd80d2bdau, 0xaf0a1b4cu, 0x36034af6u, 0x41047a60u, 0xdf60efc3u, 0xa867df55u, 0x316e8eefu, 0x4669be79u,
        0xcb61b38cu, 0xbc66831au, 0x256fd2a0u, 0x5268e236u, 0xcc0c7795u, 0xbb0b4703u, 0x220216b9u, 0x5505262fu,
        0xc5ba3bbeu, 0xb2bd0b28u, 0x2bb45a92u, 0x5cb36a04u, 0xc2d7ffa7u, 0xb5d0cf31u, 0x2cd99e8bu, 0x5bdeae1du,
        0x9b64c2b0u, 0xec63f226u, 0x756aa39cu, 0x026d930au, 0x9c0906a9u, 0xeb0e363fu, 0x72076785u, 0x05005713u,
        0x95bf4a82u, 0xe2b87a14u, 0x7bb12baeu, 0x0cb61b38u, 0x92d28e9bu, 0xe5d5be0du, 0x7cdcefb7u, 0x0bdbdf21u,
        0x86d3d2d4u, 0xf1d4e242u, 0x68ddb3f8u, 0x1fda836eu, 0x81be16cdu, 0xf6b9265bu, 0x6fb077e1u, 0x18b74777u,
        0x88085ae6u, 0xff0f6a70u, 0x66063bcau, 0x11010b5cu, 0x8f659effu, 0xf862ae69u, 0x616bffd3u, 0x166ccf45u,
        0xa00ae278u, 0xd70dd2eeu, 0x4e048354u, 0x3903b3c2u, 0xa7672661u, 0xd06016f7u, 0x4969474du, 0x3e6e77dbu,
        0xaed16a4au, 0xd9d65adcu, 0x40df0b66u, 0x37d83bf0u, 0xa9bcae53u, 0xdebb9ec5u, 0x47b2cf7fu, 0x30b5ffe9u,
        0xbdbdf21cu, 0xcabac28au, 0x53b39330u, 0x24b4a3a6u, 0xbad03605u, 0xcdd70693u, 0x54de5729u, 0x23d967bfu,
        0xb3667a2eu, 0xc4614ab8u, 0x5d681b02u, 0x2a6f2b94u, 0xb40bbe37u, 0xc30c8ea1u, 0x5a05df1bu, 0x2d02ef8du
    },
    {
        0x00000000u, 0x191b3141u, 0x32366282u, 0x2b2d53c3u, 0x646cc504u, 0x7d77f445u, 0x565aa786u, 0x4f4196c7u,
        0xc8d98a08u, 0xd1c2bb49u, 0xfaefe88au, 0xe3f4d9cbu, 0xacb54f0cu, 0xb5ae7e4du, 0x9e832d8eu, 0x87981ccfu,
        0x4ac21251u, 0x53d92310u, 0x78f470d3u, 0x61ef4192u, 0x2eaed755u, 0x37b5e614u, 0x1c98b5d7u, 0x05838496u,
        0x821b9859u, 0x9b00a918u, 0xb02dfadbu, 0xa936cb9au, 0xe6775d5du, 0xff6c6c1cu, 0xd4413fdfu, 0xcd5a0e9eu,
        0x958424a2u, 0x8c9f15e3u, 0xa7b24620u, 0xbea97761u, 0xf1e8e1a6u, 0xe8f3d0e7u, 0xc3de8324u, 0xdac5b265u,
        0x5d5daeaau, 0x44469febu, 0x6f6bcc28u, 0x7670fd69u, 0x39316baeu, 0x202a5aefu, 0x0b07092cu, 0x121c386du,
        0xdf4636f3u, 0xc65d07b2u, 0xed705471u, 0xf46b6530u, 0xbb2af3f7u, 0xa231c2b6u, 0x891c9175u, 0x9007a034u,
        0x179fbcfbu, 0x0e848dbau, 0x25a9de79u, 0x3cb2ef38u, 0x73f379ffu, 0x6ae848beu, 0x41c51b7du, 0x58de2a3cu,
        0xf0794f05u, 0xe9627e44u, 0xc24f2d87u, 0xdb541cc6u, 0x94158a01u, 0x8d0ebb40u, 0xa623e883u, 0xbf38d9c2u,
        0x38a0c50du, 0x21bbf44cu, 0x0a96a78fu, 0x138d96ceu, 0x5ccc0009u, 0x45d73148u, 0x6efa628bu, 0x77e153cau,
        0xbabb5d54u, 0xa3a06c15u, 0x888d3fd6u, 0x91960e97u, 0xded79850u, 0xc7cca911u, 0xece1fad2u, 0xf5facb93u,
        0x7262d75cu, 0x6b79e61du, 0x4054b5deu, 0x594f849fu, 0x160e1258u, 0x0f152319u, 0x243870dau, 0x3d23419bu,
        0x65fd6ba7u, 0x7ce65ae6u, 0x57cb0925u, 0x4ed03864u, 0x0191aea3u, 0x188a9fe2u, 0x33a7cc21u, 0x2abcfd60u,
        0xad24e1afu, 0xb43fd0eeu, 0x9f12832du, 0x8609b26cu, 0xc94824abu, 0xd05315eau, 0xfb7e4629u, 0xe2657768u,
        0x2f3f79f6u, 0x362448b7u, 0x1d091b74u, 0x04122a35u, 0x4b53bcf2u, 0x52488db3u, 0x7965de70u, 0x607eef31u,
        0xe7e6f3feu, 0xfefdc2bfu, 0xd5d0917cu, 0xcccba03du, 0x838a36fau, 0x9a9107bbu, 0xb1bc5478u, 0xa8a76539u,
        0x3b83984bu, 0x2298a90au, 0x09b5fac9u, 0x10aecb88u, 0x5fef5d4fu, 0x46f46c0eu, 0x6dd93fcdu, 0x74c20e8cu,
        0xf35a1243u, 0xea412302u, 0xc16c70c1u, 0xd8774180u, 0x9736d747u, 0x8e2de606u, 0xa500b5c5u, 0xbc1b8484u,
        0x71418a1au, 0x685abb5bu, 0x4377e898u, 0x5a6cd9d9u, 0x152d4f1eu, 0x0c367e5fu, 0x271b2d9cu, 0x3e001cddu,
        0xb9980012u, 0xa0833153u, 0x8bae6290u, 0x92b553d1u, 0xddf4c516u, 0xc4eff457u, 0xefc2a794u, 0xf6d996d5u,
        0xae07bce9u, 0xb71c8da8u, 0x9c31de6bu, 0x852aef2au, 0xca6b79edu, 0xd37048acu, 0xf85d1b6fu, 0xe1462a2eu,
        0x66de36e1u, 0x7fc507a0u, 0x54e85463u, 0x4df36522u, 0x02b2f3e5u, 0x1ba9c2a4u, 0x30849167u, 0x299fa026u,
        0xe4c5aeb8u, 0xfdde9ff9u, 0xd6f3cc3au, 0xcfe8fd7bu, 0x80a96bbcu, 0x99b25afdu, 0xb29f093eu, 0xab84387fu,
        0x2c1c24b0u, 0x350715f1u, 0x1e2a4632u, 0x07317773u, 0x4870e1b4u, 0x516bd0f5u, 0x7a468336u, 0x635db277u,
        0xcbfad74eu, 0xd2e1e60fu, 0xf9ccb5ccu, 0xe0d7848du, 0xaf96124au, 0xb68d230bu, 0x9da070c8u, 0x84bb4189u,
        0x03235d46u, 0x1a386c07u, 0x31153fc4u, 0x280e0e85u, 0x674f9842u, 0x7e54a903u, 0x5579fac0u, 0x4c62cb81u,
        0x8138c51fu, 0x9823f45eu, 0xb30ea79du, 0xaa1596dcu, 0xe554001bu, 0xfc4f315au, 0xd7626299u, 0xce7953d8u,
        0x49e14f17u, 0x50fa7e56u, 0x7bd72d95u, 0x62cc1cd4u, 0x2d8d8a13u, 0x3496bb52u, 0x1fbbe891u, 0x06a0d9d0u,
        0x5e7ef3ecu, 0x4765c2adu, 0x6c48916eu, 0x7553a02fu, 0x3a1236e8u, 0x230907a9u, 0x0824546au, 0x113f652bu,
        0x96a779e4u, 0x8fbc48a5u, 0xa4911b66u, 0xbd8a2a27u, 0xf2cbbce0u, 0xebd08da1u, 0xc0fdde62u, 0xd9e6ef23u,
        0x14bce1bdu, 0x0da7d0fcu, 0x268a833fu, 0x3f91b27eu, 0x70d024b9u, 0x69cb15f8u, 0x42e6463bu, 0x5bfd777au,
        0xdc656bb5u, 0xc57e5af4u, 0xee530937u, 0xf7483876u, 0xb809aeb1u, 0xa1129ff0u, 0x8a3fcc33u, 0x9324fd72u
    },
    {
        0x00000000u, 0x01c26a37u, 0x0384d46eu, 0x0246be59u, 0x0709a8dcu, 0x06cbc2ebu, 0x048d7cb2u, 0x054f1685u,
        0x0e1351b8u, 0x0fd13b8fu, 0x0d9785d6u, 0x0c55efe1u, 0x091af964u, 0x08d89353u, 0x0a9e2d0au, 0x0b5c473du,
        0x1c26a370u, 0x1de4c947u, 0x1fa2771eu, 0x1e601d29u, 0x1b2f0bacu, 0x1aed619bu, 0x18abdfc2u, 0x1969b5f5u,
        0x1235f2c8u, 0x13f798ffu, 0x11b126a6u, 0x10734c91u, 0x153c5a14u, 0x14fe3023u, 0x16b88e7au, 0x177ae44du,
        0x384d46e0u, 0x398f2cd7u, 0x3bc9928eu, 0x3a0bf8b9u, 0x3f44ee3cu, 0x3e86840bu, 0x3cc03a52u, 0x3d025065u,
        0x365e1758u, 0x379c7d6fu, 0x35dac336u, 0x3418a901u, 0x3157bf84u, 0x3095d5b3u, 0x32d36beau, 0x331101ddu,
        0x246be590u, 0x25a98fa7u, 0x27ef31feu, 0x262d5bc9u, 0x23624d4cu, 0x22a0277bu, 0x20e69922u, 0x2124f315u,
        0x2a78b428u, 0x2bbade1fu, 0x29fc6046u, 0x283e0a71u, 0x2d711cf4u, 0x2cb376c3u, 0x2ef5c89au, 0x2f37a2adu,
        0x709a8dc0u, 0x7158e7f7u, 0x731e59aeu, 0x72dc3399u, 0x7793251cu, 0x76514f2bu, 0x7417f172u, 0x75d59b45u,
        0x7e89dc78u, 0x7f4bb64fu, 0x7d0d0816u, 0x7ccf6221u, 0x798074a4u, 0x78421e93u, 0x7a04a0cau, 0x7bc6cafdu,
        0x6cbc2eb0u, 0x6d7e4487u, 0x6f38fadeu, 0x6efa90e9u, 0x6bb5866cu, 0x6a77ec5bu, 0x68315202u, 0x69f33835u,
        0x62af7f08u, 0x636d153fu, 0x612bab66u, 0x60e9c151u, 0x65a6d7d4u, 0x6464bde3u, 0x662203bau, 0x67e0698du,
        0x48d7cb20u, 0x4915a117u, 0x4b531f4eu, 0x4a917579u, 0x4fde63fcu, 0x4e1c09cbu, 0x4c5ab792u, 0x4d98dda5u,
        0x46c49a98u, 0x4706f0afu, 0x45404ef6u, 0x448224c1u, 0x41cd3244u, 0x400f5873u, 0x4249e62au, 0x438b8c1du,
        0x54f16850u, 0x55330267u, 0x5775bc3eu, 0x56b7d609u, 0x53f8c08cu, 0x523aaabbu, 0x507c14e2u, 0x51be7ed5u,
        0x5ae239e8u, 0x5b2053dfu, 0x5966ed86u, 0x58a487b1u, 0x5deb9134u, 0x5c29fb03u, 0x5e6f455au, 0x5fad2f6du,
        0xe1351b80u, 0xe0f771b7u, 0xe2b1cfeeu, 0xe373a5d9u, 0xe63cb35cu, 0xe7fed96bu, 0xe5b86732u, 0xe47a0d05u,
        0xef264a38u, 0xeee4200fu, 0xeca29e56u, 0xed60f461u, 0xe82fe2e4u, 0xe9ed88d3u, 0xebab368au, 0xea695cbdu,
        0xfd13b8f0u, 0xfcd1d2c7u, 0xfe976c9eu, 0xff5506a9u, 0xfa1a102cu, 0xfbd87a1bu, 0xf99ec442u, 0xf85cae75u,
        0xf300e948u, 0xf2c2837fu, 0xf0843d26u, 0xf1465711u, 0xf4094194u, 0xf5cb2ba3u, 0xf78d95fau, 0xf64fffcdu,
        0xd9785d60u, 0xd8ba3757u, 0xdafc890eu, 0xdb3ee339u, 0xde71f5bcu, 0xdfb39f8bu, 0xddf521d2u, 0xdc374be5u,
        0xd76b0cd8u, 0xd6a966efu, 0xd4efd8b6u, 0xd52db281u, 0xd062a404u, 0xd1a0ce33u, 0xd3e6706au, 0xd2241a5du,
        0xc55efe10u, 0xc49c9427u, 0xc6da2a7eu, 0xc7184049u, 0xc25756ccu, 0xc3953cfbu, 0xc1d382a2u, 0xc011e895u,
        0xcb4dafa8u, 0xca8fc59fu, 0xc8c97bc6u, 0xc90b11f1u, 0xcc440774u, 0xcd866d43u, 0xcfc0d31au, 0xce02b92du,
        0x91af9640u, 0x906dfc77u, 0x922b422eu, 0x93e92819u, 0x96a63e9cu, 0x976454abu, 0x9522eaf2u, 0x94e080c5u,
        0x9fbcc7f8u, 0x9e7eadcfu, 0x9c381396u, 0x9dfa79a1u, 0x98b56f24u, 0x99770513u, 0x9b31bb4au, 0x9af3d17du,
        0x8d893530u, 0x8c4b5f07u, 0x8e0de15eu, 0x8fcf8b69u, 0x8a809decu, 0x8b42f7dbu, 0x89044982u, 0x88c623b5u,
        0x839a6488u, 0x82580ebfu, 0x801eb0e6u, 0x81dcdad1u, 0x8493cc54u, 0x8551a663u, 0x8717183au, 0x86d5720du,
        0xa9e2d0a0u, 0xa820ba97u, 0xaa6604ceu, 0xaba46ef9u, 0xaeeb787cu, 0xaf29124bu, 0xad6fac12u, 0xacadc625u,
        0xa7f18118u, 0xa633eb2fu, 0xa4755576u, 0xa5b73f41u, 0xa0f829c4u, 0xa13a43f3u, 0xa37cfdaau, 0xa2be979du,
        0xb5c473d0u, 0xb40619e7u, 0xb640a7beu, 0xb782cd89u, 0xb2cddb0cu, 0xb30fb13bu, 0xb1490f62u, 0xb08b6555u,
        0xbbd72268u, 0xba15485fu, 0xb853f606u, 0xb9919c31u, 0xbcde8ab4u, 0xbd1ce083u, 0xbf5a5edau, 0xbe9834edu
    },
    {
        0x00000000u, 0xb8bc6765u, 0xaa09c88bu, 0x12b5afeeu, 0x8f629757u, 0x37def032u, 0x256b5fdcu, 0x9dd738b9u,
        0xc5b428efu, 0x7d084f8au, 0x6fbde064u, 0xd7018701u, 0x4ad6bfb8u, 0xf26ad8ddu, 0xe0df7733u, 0x58631056u,
        0x5019579fu, 0xe8a530fau, 0xfa109f14u, 0x42acf871u, 0xdf7bc0c8u, 0x67c7a7adu, 0x75720843u, 0xcdce6f26u,
        0x95ad7f70u, 0x2d111815u, 0x3fa4b7fbu, 0x8718d09eu, 0x1acfe827u, 0xa2738f42u, 0xb0c620acu, 0x087a47c9u,
        0xa032af3eu, 0x188ec85bu, 0x0a3b67b5u, 0xb28700d0u, 0x2f503869u, 0x97ec5f0cu, 0x8559f0e2u, 0x3de59787u,
        0x658687d1u, 0xdd3ae0b4u, 0xcf8f4f5au, 0x7733283fu, 0xeae41086u, 0x525877e3u, 0x40edd80du, 0xf851bf68u,
        0xf02bf8a1u, 0x48979fc4u, 0x5a22302au, 0xe29e574fu, 0x7f496ff6u, 0xc7f50893u, 0xd540a77du, 0x6dfcc018u,
        0x359fd04eu, 0x8d23b72bu, 0x9f9618c5u, 0x272a7fa0u, 0xbafd4719u, 0x0241207cu, 0x10f48f92u, 0xa848e8f7u,
        0x9b14583du, 0x23a83f58u, 0x311d90b6u, 0x89a1f7d3u, 0x1476cf6au, 0xaccaa80fu, 0xbe7f07e1u, 0x06c36084u,
        0x5ea070d2u, 0xe61c17b7u, 0xf4a9b859u, 0x4c15df3cu, 0xd1c2e785u, 0x697e80e0u, 0x7bcb2f0eu, 0xc377486bu,
        0xcb0d0fa2u, 0x73b168c7u, 0x6104c729u, 0xd9b8a04cu, 0x446f98f5u, 0xfcd3ff90u, 0xee66507eu, 0x56da371bu,
        0x0eb9274du, 0xb6054028u, 0xa4b0efc6u, 0x1c0c88a3u, 0x81dbb01au, 0x3967d77fu, 0x2bd27891u, 0x936e1ff4u,
        0x3b26f703u, 0x839a9066u, 0x912f3f88u, 0x299358edu, 0xb4446054u, 0x0cf80731u, 0x1e4da8dfu, 0xa6f1cfbau,
        0xfe92dfecu, 0x462eb889u, 0x549b1767u, 0xec277002u, 0x71f048bbu, 0xc94c2fdeu, 0xdbf98030u, 0x6345e755u,
        0x6b3fa09cu, 0xd383c7f9u, 0xc1366817u, 0x798a0f72u, 0xe45d37cbu, 0x5ce150aeu, 0x4e54ff40u, 0xf6e89825u,
        0xae8b8873u, 0x1637ef16u, 0x048240f8u, 0xbc3e279du, 0x21e91f24u, 0x99557841u, 0x8be0d7afu, 0x335cb0cau,
        0xed59b63bu, 0x55e5d15eu, 0x47507eb0u, 0xffec19d5u, 0x623b216cu, 0xda874609u, 0xc832e9e7u, 0x708e8e82u,
        0x28ed9ed4u, 0x9051f9b1u, 0x82e4565fu, 0x3a58313au, 0xa78f0983u, 0x1f336ee6u, 0x0d86c108u, 0xb53aa66du,
        0xbd40e1a4u, 0x05fc86c1u, 0x1749292fu, 0xaff54e4au, 0x322276f3u, 0x8a9e1196u, 0x982bbe78u, 0x2097d91du,
        0x78f4c94bu, 0xc048ae2eu, 0xd2fd01c0u, 0x6a4166a5u, 0xf7965e1cu, 0x4f2a3979u, 0x5d9f9697u, 0xe523f1f2u,
        0x4d6b1905u, 0xf5d77e60u, 0xe762d18eu, 0x5fdeb6ebu, 0xc2098e52u, 0x7ab5e937u, 0x680046d9u, 0xd0bc21bcu,
        0x88df31eau, 0x3063568fu, 0x22d6f961u, 0x9a6a9e04u, 0x07bda6bdu, 0xbf01c1d8u, 0xadb46e36u, 0x15080953u,
        0x1d724e9au, 0xa5ce29ffu, 0xb77b8611u, 0x0fc7e174u, 0x9210d9cdu, 0x2aacbea8u, 0x38191146u, 0x80a57623u,
        0xd8c66675u, 0x607a0110u, 0x72cfaefeu, 0xca73c99bu, 0x57a4f122u, 0xef189647u, 0xfdad39a9u, 0x45115eccu,
        0x764dee06u, 0xcef18963u, 0xdc44268du, 0x64f841e8u, 0xf92f7951u, 0x41931e34u, 0x5326b1dau, 0xeb9ad6bfu,
        0xb3f9c6e9u, 0x0b45a18cu, 0x19f00e62u, 0xa14c6907u, 0x3c9b51beu, 0x842736dbu, 0x96929935u, 0x2e2efe50u,
        0x2654b999u, 0x9ee8defcu, 0x8c5d7112u, 0x34e11677u, 0xa9362eceu, 0x118a49abu, 0x033fe645u, 0xbb838120u,
        0xe3e09176u, 0x5b5cf613u, 0x49e959fdu, 0xf1553e98u, 0x6c820621u, 0xd43e6144u, 0xc68bceaau, 0x7e37a9cfu,
        0xd67f4138u, 0x6ec3265du, 0x7c7689b3u, 0xc4caeed6u, 0x591dd66fu, 0xe1a1b10au, 0xf3141ee4u, 0x4ba87981u,
        0x13cb69d7u, 0xab770eb2u, 0xb9c2a15cu, 0x017ec639u, 0x9ca9fe80u, 0x241599e5u, 0x36a0360bu, 0x8e1c516eu,
        0x866616a7u, 0x3eda71c2u, 0x2c6fde2cu, 0x94d3b949u, 0x090481f0u, 0xb1b8e695u, 0xa30d497bu, 0x1bb12e1eu,
        0x43d23e48u, 0xfb6e592du, 0xe9dbf6c3u, 0x516791a6u, 0xccb0a91fu, 0x740cce7au, 0x66b96194u, 0xde0506f1u
    },
    {
        0x00000000u, 0x3d6029b0u, 0x7ac05360u, 0x47a07ad0u, 0xf580a6c0u, 0xc8e08f70u, 0x8f40f5a0u, 0xb220dc10u,
        0x30704bc1u, 0x0d106271u, 0x4ab018a1u, 0x77d03111u, 0xc5f0ed01u, 0xf890c4b1u, 0xbf30be61u, 0x825097d1u,
        0x60e09782u, 0x5d80be32u, 0x1a20c4e2u, 0x2740ed52u, 0x95603142u, 0xa80018f2u, 0xefa06222u, 0xd2c04b92u,
        0x5090dc43u, 0x6df0f5f3u, 0x2a508f23u, 0x1730a693u, 0xa5107a83u, 0x98705333u, 0xdfd029e3u, 0xe2b00053u,
        0xc1c12f04u, 0xfca106b4u, 0xbb017c64u, 0x866155d4u, 0x344189c4u, 0x0921a074u, 0x4e81daa4u, 0x73e1f314u,
        0xf1b164c5u, 0xccd14d75u, 0x8b7137a5u, 0xb6111e15u, 0x0431c205u, 0x3951ebb5u, 0x7ef19165u, 0x4391b8d5u,
        0xa121b886u, 0x9c419136u, 0xdbe1ebe6u, 0xe681c256u, 0x54a11e46u, 0x69c137f6u, 0x2e614d26u, 0x13016496u,
        0x9151f347u, 0xac31daf7u, 0xeb91a027u, 0xd6f18997u, 0x64d15587u, 0x59b17c37u, 0x1e1106e7u, 0x23712f57u,
        0x58f35849u, 0x659371f9u, 0x22330b29u, 0x1f532299u, 0xad73fe89u, 0x9013d739u, 0xd7b3ade9u, 0xead38459u,
        0x68831388u, 0x55e33a38u, 0x124340e8u, 0x2f236958u, 0x9d03b548u, 0xa0639cf8u, 0xe7c3e628u, 0xdaa3cf98u,
        0x3813cfcbu, 0x0573e67bu, 0x42d39cabu, 0x7fb3b51bu, 0xcd93690bu, 0xf0f340bbu, 0xb7533a6bu, 0x8a3313dbu,
        0x0863840au, 0x3503adbau, 0x72a3d76au, 0x4fc3fedau, 0xfde322cau, 0xc0830b7au, 0x872371aau, 0xba43581au,
        0x9932774du, 0xa4525efdu, 0xe3f2242du, 0xde920d9du, 0x6cb2d18du, 0x51d2f83du, 0x167282edu, 0x2b12ab5du,
        0xa9423c8cu, 0x9422153cu, 0xd3826fecu, 0xeee2465cu, 0x5cc29a4cu, 0x61a2b3fcu, 0x2602c92cu, 0x1b62e09cu,
        0xf9d2e0cfu, 0xc4b2c97fu, 0x8312b3afu, 0xbe729a1fu, 0x0c52460fu, 0x31326fbfu, 0x7692156fu, 0x4bf23cdfu,
        0xc9a2ab0eu, 0xf4c282beu, 0xb362f86eu, 0x8e02d1deu, 0x3c220dceu, 0x0142247eu, 0x46e25eaeu, 0x7b82771eu,
        0xb1e6b092u, 0x8c869922u, 0xcb26e3f2u, 0xf646ca42u, 0x44661652u, 0x79063fe2u, 0x3ea64532u, 0x03c66c82u,
        0x8196fb53u, 0xbcf6d2e3u, 0xfb56a833u, 0xc6368183u, 0x74165d93u, 0x49767423u, 0x0ed60ef3u, 0x33b62743u,
        0xd1062710u, 0xec660ea0u, 0xabc67470u, 0x96a65dc0u, 0x248681d0u, 0x19e6a860u, 0x5e46d2b0u, 0x6326fb00u,
        0xe1766cd1u, 0xdc164561u, 0x9bb63fb1u, 0xa6d61601u, 0x14f6ca11u, 0x2996e3a1u, 0x6e369971u, 0x5356b0c1u,
        0x70279f96u, 0x4d47b626u, 0x0ae7ccf6u, 0x3787e546u, 0x85a73956u, 0xb8c710e6u, 0xff676a36u, 0xc2074386u,
        0x4057d457u, 0x7d37fde7u, 0x3a978737u, 0x07f7ae87u, 0xb5d77297u, 0x88b75b27u, 0xcf1721f7u, 0xf2770847u,
        0x10c70814u, 0x2da721a4u, 0x6a075b74u, 0x576772c4u, 0xe547aed4u, 0xd8278764u, 0x9f87fdb4u, 0xa2e7d404u,
        0x20b743d5u, 0x1dd76a65u, 0x5a7710b5u, 0x67173905u, 0xd537e515u, 0xe857cca5u, 0xaff7b675u, 0x92979fc5u,
        0xe915e8dbu, 0xd475c16bu, 0x93d5bbbbu, 0xaeb5920bu, 0x1c954e1bu, 0x21f567abu, 0x66551d7bu, 0x5b3534cbu,
        0xd965a31au, 0xe4058aaau, 0xa3a5f07au, 0x9ec5d9cau, 0x2ce505dau, 0x11852c6au, 0x562556bau, 0x6b457f0au,
        0x89f57f59u, 0xb49556e9u, 0xf3352c39u, 0xce550589u, 0x7c75d999u, 0x4115f029u, 0x06b58af9u, 0x3bd5a349u,
        0xb9853498u, 0x84e51d28u, 0xc34567f8u, 0xfe254e48u, 0x4c059258u, 0x7165bbe8u, 0x36c5c138u, 0x0ba5e888u,
        0x28d4c7dfu, 0x15b4ee6fu, 0x521494bfu, 0x6f74bd0fu, 0xdd54611fu, 0xe03448afu, 0xa794327fu, 0x9af41bcfu,
        0x18a48c1eu, 0x25c4a5aeu, 0x6264df7eu, 0x5f04f6ceu, 0xed242adeu, 0xd044036eu, 0x97e479beu, 0xaa84500eu,
        0x4834505du, 0x755479edu, 0x32f4033du, 0x0f942a8du, 0xbdb4f69du, 0x80d4df2du, 0xc774a5fdu, 0xfa148c4du,
        0x78441b9cu, 0x4524322cu, 0x028448fcu, 0x3fe4614cu, 0x8dc4bd5cu, 0xb0a494ecu, 0xf704ee3cu, 0xca64c78cu
    },
    {
        0x00000000u, 0xcb5cd3a5u, 0x4dc8a10bu, 0x869472aeu, 0x9b914216u, 0x50cd91b3u, 0xd659e31du, 0x1d0530b8u,
        0xec53826du, 0x270f51c8u, 0xa19b2366u, 0x6ac7f0c3u, 0x77c2c07bu, 0xbc9e13deu, 0x3a0a6170u, 0xf156b2d5u,
        0x03d6029bu, 0xc88ad13eu, 0x4e1ea390u, 0x85427035u, 0x9847408du, 0x531b9328u, 0xd58fe186u, 0x1ed33223u,
        0xef8580f6u, 0x24d95353u, 0xa24d21fdu, 0x6911f258u, 0x7414c2e0u, 0xbf481145u, 0x39dc63ebu, 0xf280b04eu,
        0x07ac0536u, 0xccf0d693u, 0x4a64a43du, 0x81387798u, 0x9c3d4720u, 0x57619485u, 0xd1f5e62bu, 0x1aa9358eu,
        0xebff875bu, 0x20a354feu, 0xa6372650u, 0x6d6bf5f5u, 0x706ec54du, 0xbb3216e8u, 0x3da66446u, 0xf6fab7e3u,
        0x047a07adu, 0xcf26d408u, 0x49b2a6a6u, 0x82ee7503u, 0x9feb45bbu, 0x54b7961eu, 0xd223e4b0u, 0x197f3715u,
        0xe82985c0u, 0x23755665u, 0xa5e124cbu, 0x6ebdf76eu, 0x73b8c7d6u, 0xb8e41473u, 0x3e7066ddu, 0xf52cb578u,
        0x0f580a6cu, 0xc404d9c9u, 0x4290ab67u, 0x89cc78c2u, 0x94c9487au, 0x5f959bdfu, 0xd901e971u, 0x125d3ad4u,
        0xe30b8801u, 0x28575ba4u, 0xaec3290au, 0x659ffaafu, 0x789aca17u, 0xb3c619b2u, 0x35526b1cu, 0xfe0eb8b9u,
        0x0c8e08f7u, 0xc7d2db52u, 0x4146a9fcu, 0x8a1a7a59u, 0x971f4ae1u, 0x5c439944u, 0xdad7ebeau, 0x118b384fu,
        0xe0dd8a9au, 0x2b81593fu, 0xad152b91u, 0x6649f834u, 0x7b4cc88cu, 0xb0101b29u, 0x36846987u, 0xfdd8ba22u,
        0x08f40f5au, 0xc3a8dcffu, 0x453cae51u, 0x8e607df4u, 0x93654d4cu, 0x58399ee9u, 0xdeadec47u, 0x15f13fe2u,
        0xe4a78d37u, 0x2ffb5e92u, 0xa96f2c3cu, 0x6233ff99u, 0x7f36cf21u, 0xb46a1c84u, 0x32fe6e2au, 0xf9a2bd8fu,
        0x0b220dc1u, 0xc07ede64u, 0x46eaaccau, 0x8db67f6fu, 0x90b34fd7u, 0x5bef9c72u, 0xdd7beedcu, 0x16273d79u,
        0xe7718facu, 0x2c2d5c09u, 0xaab92ea7u, 0x61e5fd02u, 0x7ce0cdbau, 0xb7bc1e1fu, 0x31286cb1u, 0xfa74bf14u,
        0x1eb014d8u, 0xd5ecc77du, 0x5378b5d3u, 0x98246676u, 0x852156ceu, 0x4e7d856bu, 0xc8e9f7c5u, 0x03b52460u,
        0xf2e396b5u, 0x39bf4510u, 0xbf2b37beu, 0x7477e41bu, 0x6972d4a3u, 0xa22e0706u, 0x24ba75a8u, 0xefe6a60du,
        0x1d661643u, 0xd63ac5e6u, 0x50aeb748u, 0x9bf264edu, 0x86f75455u, 0x4dab87f0u, 0xcb3ff55eu, 0x006326fbu,
        0xf135942eu, 0x3a69478bu, 0xbcfd3525u, 0x77a1e680u, 0x6aa4d638u, 0xa1f8059du, 0x276c7733u, 0xec30a496u,
        0x191c11eeu, 0xd240c24bu, 0x54d4b0e5u, 0x9f886340u, 0x828d53f8u, 0x49d1805du, 0xcf45f2f3u, 0x04192156u,
        0xf54f9383u, 0x3e134026u, 0xb8873288u, 0x73dbe12du, 0x6eded195u, 0xa5820230u, 0x2316709eu, 0xe84aa33bu,
        0x1aca1375u, 0xd196c0d0u, 0x5702b27eu, 0x9c5e61dbu, 0x815b5163u, 0x4a0782c6u, 0xcc93f068u, 0x07cf23cdu,
        0xf6999118u, 0x3dc542bdu, 0xbb513013u, 0x700de3b6u, 0x6d08d30eu, 0xa65400abu, 0x20c07205u, 0xeb9ca1a0u,
        0x11e81eb4u, 0xdab4cd11u, 0x5c20bfbfu, 0x977c6c1au, 0x8a795ca2u, 0x41258f07u, 0xc7b1fda9u, 0x0ced2e0cu,
        0xfdbb9cd9u, 0x36e74f7cu, 0xb0733dd2u, 0x7b2fee77u, 0x662adecfu, 0xad760d6au, 0x2be27fc4u, 0xe0beac61u,
        0x123e1c2fu, 0xd962cf8au, 0x5ff6bd24u, 0x94aa6e81u, 0x89af5e39u, 0x42f38d9cu, 0xc467ff32u, 0x0f3b2c97u,
        0xfe6d9e42u, 0x35314de7u, 0xb3a53f49u, 0x78f9ececu, 0x65fcdc54u, 0xaea00ff1u, 0x28347d5fu, 0xe368aefau,
        0x16441b82u, 0xdd18c827u, 0x5b8cba89u, 0x90d0692cu, 0x8dd55994u, 0x46898a31u, 0xc01df89fu, 0x0b412b3au,
        0xfa1799efu, 0x314b4a4au, 0xb7df38e4u, 0x7c83eb41u, 0x6186dbf9u, 0xaada085cu, 0x2c4e7af2u, 0xe712a957u,
        0x15921919u, 0xdececabcu, 0x585ab812u, 0x93066bb7u, 0x8e035b0fu, 0x455f88aau, 0xc3cbfa04u, 0x089729a1u,
        0xf9c19b74u, 0x329d48d1u, 0xb4093a7fu, 0x7f55e9dau, 0x6250d962u, 0xa90c0ac7u, 0x2f987869u, 0xe4c4abccu
    },
    {
        0x00000000u, 0xa6770bb4u, 0x979f1129u, 0x31e81a9du, 0xf44f2413u, 0x52382fa7u, 0x63d0353au, 0xc5a73e8eu,
        0x33ef4e67u, 0x959845d3u, 0xa4705f4eu, 0x020754fau, 0xc7a06a74u, 0x61d761c0u, 0x503f7b5du, 0xf64870e9u,
        0x67de9cceu, 0xc1a9977au, 0xf0418de7u, 0x56368653u, 0x9391b8ddu, 0x35e6b369u, 0x040ea9f4u, 0xa279a240u,
        0x5431d2a9u, 0xf246d91du, 0xc3aec380u, 0x65d9c834u, 0xa07ef6bau, 0x0609fd0eu, 0x37e1e793u, 0x9196ec27u,
        0xcfbd399cu, 0x69ca3228u, 0x582228b5u, 0xfe552301u, 0x3bf21d8fu, 0x9d85163bu, 0xac6d0ca6u, 0x0a1a0712u,
        0xfc5277fbu, 0x5a257c4fu, 0x6bcd66d2u, 0xcdba6d66u, 0x081d53e8u, 0xae6a585cu, 0x9f8242c1u, 0x39f54975u,
        0xa863a552u, 0x0e14aee6u, 0x3ffcb47bu, 0x998bbfcfu, 0x5c2c8141u, 0xfa5b8af5u, 0xcbb39068u, 0x6dc49bdcu,
        0x9b8ceb35u, 0x3dfbe081u, 0x0c13fa1cu, 0xaa64f1a8u, 0x6fc3cf26u, 0xc9b4c492u, 0xf85cde0fu, 0x5e2bd5bbu,
        0x440b7579u, 0xe27c7ecdu, 0xd3946450u, 0x75e36fe4u, 0xb044516au, 0x16335adeu, 0x27db4043u, 0x81ac4bf7u,
        0x77e43b1eu, 0xd19330aau, 0xe07b2a37u, 0x460c2183u, 0x83ab1f0du, 0x25dc14b9u, 0x14340e24u, 0xb2430590u,
        0x23d5e9b7u, 0x85a2e203u, 0xb44af89eu, 0x123df32au, 0xd79acda4u, 0x71edc610u, 0x4005dc8du, 0xe672d739u,
        0x103aa7d0u, 0xb64dac64u, 0x87a5b6f9u, 0x21d2bd4du, 0xe47583c3u, 0x42028877u, 0x73ea92eau, 0xd59d995eu,
        0x8bb64ce5u, 0x2dc14751u, 0x1c295dccu, 0xba5e5678u, 0x7ff968f6u, 0xd98e6342u, 0xe86679dfu, 0x4e11726bu,
        0xb8590282u, 0x1e2e0936u, 0x2fc613abu, 0x89b1181fu, 0x4c162691u, 0xea612d25u, 0xdb8937b8u, 0x7dfe3c0cu,
        0xec68d02bu, 0x4a1fdb9fu, 0x7bf7c102u, 0xdd80cab6u, 0x1827f438u, 0xbe50ff8cu, 0x8fb8e511u, 0x29cfeea5u,
        0xdf879e4cu, 0x79f095f8u, 0x48188f65u, 0xee6f84d1u, 0x2bc8ba5fu, 0x8dbfb1ebu, 0xbc57ab76u, 0x1a20a0c2u,
        0x8816eaf2u, 0x2e61e146u, 0x1f89fbdbu, 0xb9fef06fu, 0x7c59cee1u, 0xda2ec555u, 0xebc6dfc8u, 0x4db1d47cu,
        0xbbf9a495u, 0x1d8eaf21u, 0x2c66b5bcu, 0x8a11be08u, 0x4fb68086u, 0xe9c18b32u, 0xd82991afu, 0x7e5e9a1bu,
        0xefc8763cu, 0x49bf7d88u, 0x78576715u, 0xde206ca1u, 0x1b87522fu, 0xbdf0599bu, 0x8c184306u, 0x2a6f48b2u,
        0xdc27385bu, 0x7a5033efu, 0x4bb82972u, 0xedcf22c6u, 0x28681c48u, 0x8e1f17fcu, 0xbff70d61u, 0x198006d5u,
        0x47abd36eu, 0xe1dcd8dau, 0xd034c247u, 0x7643c9f3u, 0xb3e4f77du, 0x1593fcc9u, 0x247be654u, 0x820cede0u,
        0x74449d09u, 0xd23396bdu, 0xe3db8c20u, 0x45ac8794u, 0x800bb91au, 0x267cb2aeu, 0x1794a833u, 0xb1e3a387u,
        0x20754fa0u, 0x86024414u, 0xb7ea5e89u, 0x119d553du, 0xd43a6bb3u, 0x724d6007u, 0x43a57a9au, 0xe5d2712eu,
        0x139a01c7u, 0xb5ed0a73u, 0x840510eeu, 0x22721b5au, 0xe7d525d4u, 0x41a22e60u, 0x704a34fdu, 0xd63d3f49u,
        0xcc1d9f8bu, 0x6a6a943fu, 0x5b828ea2u, 0xfdf58516u, 0x3852bb98u, 0x9e25b02cu, 0xafcdaab1u, 0x09baa105u,
        0xfff2d1ecu, 0x5985da58u, 0x686dc0c5u, 0xce1acb71u, 0x0bbdf5ffu, 0xadcafe4bu, 0x9c22e4d6u, 0x3a55ef62u,
        0xabc30345u, 0x0db408f1u, 0x3c5c126cu, 0x9a2b19d8u, 0x5f8c2756u, 0xf9fb2ce2u, 0xc813367fu, 0x6e643dcbu,
        0x982c4d22u, 0x3e5b4696u, 0x0fb35c0bu, 0xa9c457bfu, 0x6c636931u, 0xca146285u, 0xfbfc7818u, 0x5d8b73acu,
        0x03a0a617u, 0xa5d7ada3u, 0x943fb73eu, 0x3248bc8au, 0xf7ef8204u, 0x519889b0u, 0x6070932du, 0xc6079899u,
        0x304fe870u, 0x9638e3c4u, 0xa7d0f959u, 0x01a7f2edu, 0xc400cc63u, 0x6277c7d7u, 0x539fdd4au, 0xf5e8d6feu,
        0x647e3ad9u, 0xc209316du, 0xf3e12bf0u, 0x55962044u, 0x90311ecau, 0x3646157eu, 0x07ae0fe3u, 0xa1d90457u,
        0x579174beu, 0xf1e67f0au, 0xc00e6597u, 0x66796e23u, 0xa3de50adu, 0x05a95b19u, 0x34414184u, 0x92364a30u
    },
    {
        0x00000000u, 0xccaa009eu, 0x4225077du, 0x8e8f07e3u, 0x844a0efau, 0x48e00e64u, 0xc66f0987u, 0x0ac50919u,
        0xd3e51bb5u, 0x1f4f1b2bu, 0x91c01cc8u, 0x5d6a1c56u, 0x57af154fu, 0x9b0515d1u, 0x158a1232u, 0xd92012acu,
        0x7cbb312bu, 0xb01131b5u, 0x3e9e3656u, 0xf23436c8u, 0xf8f13fd1u, 0x345b3f4fu, 0xbad438acu, 0x767e3832u,
        0xaf5e2a9eu, 0x63f42a00u, 0xed7b2de3u, 0x21d12d7du, 0x2b142464u, 0xe7be24fau, 0x69312319u, 0xa59b2387u,
        0xf9766256u, 0x35dc62c8u, 0xbb53652bu, 0x77f965b5u, 0x7d3c6cacu, 0xb1966c32u, 0x3f196bd1u, 0xf3b36b4fu,
        0x2a9379e3u, 0xe639797du, 0x68b67e9eu, 0xa41c7e00u, 0xaed97719u, 0x62737787u, 0xecfc7064u, 0x205670fau,
        0x85cd537du, 0x496753e3u, 0xc7e85400u, 0x0b42549eu, 0x01875d87u, 0xcd2d5d19u, 0x43a25afau, 0x8f085a64u,
        0x562848c8u, 0x9a824856u, 0x140d4fb5u, 0xd8a74f2bu, 0xd2624632u, 0x1ec846acu, 0x9047414fu, 0x5ced41d1u,
        0x299dc2edu, 0xe537c273u, 0x6bb8c590u, 0xa712c50eu, 0xadd7cc17u, 0x617dcc89u, 0xeff2cb6au, 0x2358cbf4u,
        0xfa78d958u, 0x36d2d9c6u, 0xb85dde25u, 0x74f7debbu, 0x7e32d7a2u, 0xb298d73cu, 0x3c17d0dfu, 0xf0bdd041u,
        0x5526f3c6u, 0x998cf358u, 0x1703f4bbu, 0xdba9f425u, 0xd16cfd3cu, 0x1dc6fda2u, 0x9349fa41u, 0x5fe3fadfu,
        0x86c3e873u, 0x4a69e8edu, 0xc4e6ef0eu, 0x084cef90u, 0x0289e689u, 0xce23e617u, 0x40ace1f4u, 0x8c06e16au,
        0xd0eba0bbu, 0x1c41a025u, 0x92cea7c6u, 0x5e64a758u, 0x54a1ae41u, 0x980baedfu, 0x1684a93cu, 0xda2ea9a2u,
        0x030ebb0eu, 0xcfa4bb90u, 0x412bbc73u, 0x8d81bcedu, 0x8744b5f4u, 0x4beeb56au, 0xc561b289u, 0x09cbb217u,
        0xac509190u, 0x60fa910eu, 0xee7596edu, 0x22df9673u, 0x281a9f6au, 0xe4b09ff4u, 0x6a3f9817u, 0xa6959889u,
        0x7fb58a25u, 0xb31f8abbu, 0x3d908d58u, 0xf13a8dc6u, 0xfbff84dfu, 0x37558441u, 0xb9da83a2u, 0x7570833cu,
        0x533b85dau, 0x9f918544u, 0x111e82a7u, 0xddb48239u, 0xd7718b20u, 0x1bdb8bbeu, 0x95548c5du, 0x59fe8cc3u,
        0x80de9e6fu, 0x4c749ef1u, 0xc2fb9912u, 0x0e51998cu, 0x04949095u, 0xc83e900bu, 0x46b197e8u, 0x8a1b9776u,
        0x2f80b4f1u, 0xe32ab46fu, 0x6da5b38cu, 0xa10fb312u, 0xabcaba0bu, 0x6760ba95u, 0xe9efbd76u, 0x2545bde8u,
        0xfc65af44u, 0x30cfafdau, 0xbe40a839u, 0x72eaa8a7u, 0x782fa1beu, 0xb485a120u, 0x3a0aa6c3u, 0xf6a0a65du,
        0xaa4de78cu, 0x66e7e712u, 0xe868e0f1u, 0x24c2e06fu, 0x2e07e976u, 0xe2ade9e8u, 0x6c22ee0bu, 0xa088ee95u,
        0x79a8fc39u, 0xb502fca7u, 0x3b8dfb44u, 0xf727fbdau, 0xfde2f2c3u, 0x3148f25du, 0xbfc7f5beu, 0x736df520u,
        0xd6f6d6a7u, 0x1a5cd639u, 0x94d3d1dau, 0x5879d144u, 0x52bcd85du, 0x9e16d8c3u, 0x1099df20u, 0xdc33dfbeu,
        0x0513cd12u, 0xc9b9cd8cu, 0x4736ca6fu, 0x8b9ccaf1u, 0x8159c3e8u, 0x4df3c376u, 0xc37cc495u, 0x0fd6c40bu,
        0x7aa64737u, 0xb60c47a9u, 0x3883404au, 0xf42940d4u, 0xfeec49cdu, 0x32464953u, 0xbcc94eb0u, 0x70634e2eu,
        0xa9435c82u, 0x65e95c1cu, 0xeb665bffu, 0x27cc5b61u, 0x2d095278u, 0xe1a352e6u, 0x6f2c5505u, 0xa386559bu,
        0x061d761cu, 0xcab77682u, 0x44387161u, 0x889271ffu, 0x825778e6u, 0x4efd7878u, 0xc0727f9bu, 0x0cd87f05u,
        0xd5f86da9u, 0x19526d37u, 0x97dd6ad4u, 0x5b776a4au, 0x51b26353u, 0x9d1863cdu, 0x1397642eu, 0xdf3d64b0u,
        0x83d02561u, 0x4f7a25ffu, 0xc1f5221cu, 0x0d5f2282u, 0x079a2b9bu, 0xcb302b05u, 0x45bf2ce6u, 0x89152c78u,
        0x50353ed4u, 0x9c9f3e4au, 0x121039a9u, 0xdeba3937u, 0xd47f302eu, 0x18d530b0u, 0x965a3753u, 0x5af037cdu,
        0xff6b144au, 0x33c114d4u, 0xbd4e1337u, 0x71e413a9u, 0x7b211ab0u, 0xb78b1a2eu, 0x39041dcdu, 0xf5ae1d53u,
        0x2c8e0fffu, 0xe0240f61u, 0x6eab0882u, 0xa201081cu, 0xa8c40105u, 0x646e019bu, 0xeae10678u, 0x264b06e6u
    }
};

MK_API uint32_t mk_crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    const uint8_t *p = data;
    if (data == NULL || len == 0u) {
        return crc;
    }
    while (len >= 8u) {
        uint32_t lo = mk_read_u32_le(p) ^ c;
        uint32_t hi = mk_read_u32_le(p + 4u);
        c = MK_CRC32_T[7][lo & 0xFFu] ^
            MK_CRC32_T[6][(lo >> 8u) & 0xFFu] ^
            MK_CRC32_T[5][(lo >> 16u) & 0xFFu] ^
            MK_CRC32_T[4][(lo >> 24u) & 0xFFu] ^
            MK_CRC32_T[3][hi & 0xFFu] ^
            MK_CRC32_T[2][(hi >> 8u) & 0xFFu] ^
            MK_CRC32_T[1][(hi >> 16u) & 0xFFu] ^
            MK_CRC32_T[0][(hi >> 24u) & 0xFFu];
        p += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        c = (c >> 8u) ^ MK_CRC32_T[0][(c ^ (uint32_t)(*p)) & 0xFFu];
        ++p;
        --len;
    }
    return c ^ 0xFFFFFFFFu;
}

MK_API uint32_t mk_crc32(const uint8_t *data, size_t len) {
    return mk_crc32_update(0u, data, len);
}

/* ----------------------------------------------------------------------------
 * FIPS 180-4 SHA-256 & RFC 2104 HMAC-SHA256
 * (Optional runtime-dispatched x86_64 SHA-NI & ARM64 SHA2 with C11 fallback)
 * -------------------------------------------------------------------------- */

static const uint32_t MK_SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static uint32_t mk_rotr32(uint32_t x, unsigned int n) {
    return (x >> n) | (x << (32u - n));
}

static void mk_sha256_transform_scalar(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, c, d, e, f, g, h;
    unsigned int i;

    for (i = 0u; i < 16u; ++i) {
        w[i] = ((uint32_t)block[i * 4u] << 24u) |
               ((uint32_t)block[i * 4u + 1u] << 16u) |
               ((uint32_t)block[i * 4u + 2u] << 8u) |
               ((uint32_t)block[i * 4u + 3u]);
    }
    for (i = 16u; i < 64u; ++i) {
        uint32_t s0 = mk_rotr32(w[i - 15u], 7u) ^ mk_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
        uint32_t s1 = mk_rotr32(w[i - 2u], 17u) ^ mk_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
        w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
    }

    a = state[0];
    b = state[1];
    c = state[2];
    d = state[3];
    e = state[4];
    f = state[5];
    g = state[6];
    h = state[7];

    for (i = 0u; i < 64u; ++i) {
        uint32_t S1 = mk_rotr32(e, 6u) ^ mk_rotr32(e, 11u) ^ mk_rotr32(e, 25u);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + MK_SHA256_K[i] + w[i];
        uint32_t S0 = mk_rotr32(a, 2u) ^ mk_rotr32(a, 13u) ^ mk_rotr32(a, 22u);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

#if MK_HAS_X86_SHANI_DISPATCH
static int mk_cpu_has_shani(void) {
#if defined(__SHA__) && defined(__SSE4_1__)
    return 1;
#else
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) {
        return v;
    }
    unsigned int eax = 0u, ebx = 0u, ecx = 0u, edx = 0u;
    v = 0;
    if (__get_cpuid(0u, &eax, &ebx, &ecx, &edx) != 0 && eax >= 7u) {
        unsigned int e1a = 0u, e1b = 0u, e1c = 0u, e1d = 0u;
        unsigned int e7a = 0u, e7b = 0u, e7c = 0u, e7d = 0u;
        if (__get_cpuid(1u, &e1a, &e1b, &e1c, &e1d) != 0 &&
            (e1c & (1u << 19)) != 0u && /* SSE4.1 */
            __get_cpuid_count(7u, 0u, &e7a, &e7b, &e7c, &e7d) != 0 &&
            (e7b & (1u << 29)) != 0u) { /* SHA-NI */
            v = 1;
        }
    }
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
#endif
}

__attribute__((target("sha,sse4.1")))
static void mk_sha256_transform_x86_shani(
    uint32_t state[8], const uint8_t *blocks, size_t n_blocks) {
    const __m128i shuf_mask = _mm_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    __m128i abcd = _mm_loadu_si128((const __m128i *)&state[0]);
    __m128i efgh = _mm_loadu_si128((const __m128i *)&state[4]);
    __m128i t0 = _mm_shuffle_epi32(abcd, 0xB1);
    __m128i t1 = _mm_shuffle_epi32(efgh, 0x1B);
    __m128i state0 = _mm_alignr_epi8(t0, t1, 8);        /* ABEF */
    __m128i state1 = _mm_blend_epi16(t1, t0, 0xF0);     /* CDGH */
    size_t bi;

#define MK_SHANI_4ROUNDS(m, k_idx) do {                                      \
    __m128i _msg = _mm_add_epi32(                                            \
        (m), _mm_loadu_si128((const __m128i *)&MK_SHA256_K[(k_idx)]));       \
    state1 = _mm_sha256rnds2_epu32(state1, state0, _msg);                    \
    _msg = _mm_shuffle_epi32(_msg, 0x0E);                                    \
    state0 = _mm_sha256rnds2_epu32(state0, state1, _msg);                    \
} while (0)

#define MK_SHANI_NEXT_MSG(m0, m1, m2, m3) do {                               \
    (m0) = _mm_sha256msg1_epu32((m0), (m1));                                 \
    (m0) = _mm_add_epi32((m0), _mm_alignr_epi8((m3), (m2), 4));              \
    (m0) = _mm_sha256msg2_epu32((m0), (m3));                                 \
} while (0)

    for (bi = 0u; bi < n_blocks; ++bi) {
        const uint8_t *blk = blocks + bi * 64u;
        __m128i abef_save = state0;
        __m128i cdgh_save = state1;
        __m128i msg0 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk +  0u)), shuf_mask);
        __m128i msg1 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 16u)), shuf_mask);
        __m128i msg2 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 32u)), shuf_mask);
        __m128i msg3 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(blk + 48u)), shuf_mask);

        MK_SHANI_4ROUNDS(msg0,  0u); MK_SHANI_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_SHANI_4ROUNDS(msg1,  4u); MK_SHANI_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_SHANI_4ROUNDS(msg2,  8u); MK_SHANI_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_SHANI_4ROUNDS(msg3, 12u); MK_SHANI_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_SHANI_4ROUNDS(msg0, 16u); MK_SHANI_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_SHANI_4ROUNDS(msg1, 20u); MK_SHANI_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_SHANI_4ROUNDS(msg2, 24u); MK_SHANI_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_SHANI_4ROUNDS(msg3, 28u); MK_SHANI_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_SHANI_4ROUNDS(msg0, 32u); MK_SHANI_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_SHANI_4ROUNDS(msg1, 36u); MK_SHANI_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_SHANI_4ROUNDS(msg2, 40u); MK_SHANI_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_SHANI_4ROUNDS(msg3, 44u); MK_SHANI_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_SHANI_4ROUNDS(msg0, 48u);
        MK_SHANI_4ROUNDS(msg1, 52u);
        MK_SHANI_4ROUNDS(msg2, 56u);
        MK_SHANI_4ROUNDS(msg3, 60u);

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

#undef MK_SHANI_NEXT_MSG
#undef MK_SHANI_4ROUNDS

    t0 = _mm_shuffle_epi32(state0, 0x1B);
    t1 = _mm_shuffle_epi32(state1, 0xB1);
    abcd = _mm_blend_epi16(t0, t1, 0xF0);
    efgh = _mm_alignr_epi8(t1, t0, 8);
    _mm_storeu_si128((__m128i *)&state[0], abcd);
    _mm_storeu_si128((__m128i *)&state[4], efgh);
}
#endif

#if MK_HAS_ARM64_SHA2_DISPATCH
static int mk_cpu_has_arm64_sha2(void) {
#if defined(__ARM_FEATURE_SHA2)
    return 1;
#elif defined(__linux__)
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) {
        return v;
    }
    {
        unsigned long hwcap = getauxval(AT_HWCAP);
        /* Linux aarch64 HWCAP_SHA2 == (1UL << 6) */
        v = ((hwcap & (1UL << 6)) != 0UL) ? 1 : 0;
    }
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
#elif defined(__APPLE__)
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (v >= 0) {
        return v;
    }
    {
        int val = 0;
        size_t sz = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_SHA256", &val, &sz, NULL, 0) == 0) {
            v = (val != 0) ? 1 : 0;
        } else {
            v = 0;
        }
    }
    __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    return v;
#else
    return 0;
#endif
}

__attribute__((target("+crypto")))
static void mk_sha256_transform_arm64_sha2(
    uint32_t state[8], const uint8_t *blocks, size_t n_blocks) {
    uint32x4_t state0 = vld1q_u32(&state[0]);
    uint32x4_t state1 = vld1q_u32(&state[4]);
    size_t bi;

#define MK_ARM64_4ROUNDS(m, k_idx) do {                                      \
    uint32x4_t _tmp = vaddq_u32((m), vld1q_u32(&MK_SHA256_K[(k_idx)]));      \
    uint32x4_t _s0 = state0;                                                 \
    state0 = vsha256hq_u32(state0, state1, _tmp);                            \
    state1 = vsha256h2q_u32(state1, _s0, _tmp);                              \
} while (0)

#define MK_ARM64_NEXT_MSG(m0, m1, m2, m3) do {                               \
    (m0) = vsha256su1q_u32(vsha256su0q_u32((m0), (m1)), (m2), (m3));         \
} while (0)

    for (bi = 0u; bi < n_blocks; ++bi) {
        const uint8_t *blk = blocks + bi * 64u;
        uint32x4_t abcd_save = state0;
        uint32x4_t efgh_save = state1;
        uint32x4_t msg0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0u)));
        uint32x4_t msg1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16u)));
        uint32x4_t msg2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32u)));
        uint32x4_t msg3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48u)));

        MK_ARM64_4ROUNDS(msg0,  0u); MK_ARM64_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_ARM64_4ROUNDS(msg1,  4u); MK_ARM64_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_ARM64_4ROUNDS(msg2,  8u); MK_ARM64_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_ARM64_4ROUNDS(msg3, 12u); MK_ARM64_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_ARM64_4ROUNDS(msg0, 16u); MK_ARM64_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_ARM64_4ROUNDS(msg1, 20u); MK_ARM64_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_ARM64_4ROUNDS(msg2, 24u); MK_ARM64_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_ARM64_4ROUNDS(msg3, 28u); MK_ARM64_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_ARM64_4ROUNDS(msg0, 32u); MK_ARM64_NEXT_MSG(msg0, msg1, msg2, msg3);
        MK_ARM64_4ROUNDS(msg1, 36u); MK_ARM64_NEXT_MSG(msg1, msg2, msg3, msg0);
        MK_ARM64_4ROUNDS(msg2, 40u); MK_ARM64_NEXT_MSG(msg2, msg3, msg0, msg1);
        MK_ARM64_4ROUNDS(msg3, 44u); MK_ARM64_NEXT_MSG(msg3, msg0, msg1, msg2);

        MK_ARM64_4ROUNDS(msg0, 48u);
        MK_ARM64_4ROUNDS(msg1, 52u);
        MK_ARM64_4ROUNDS(msg2, 56u);
        MK_ARM64_4ROUNDS(msg3, 60u);

        state0 = vaddq_u32(state0, abcd_save);
        state1 = vaddq_u32(state1, efgh_save);
    }

#undef MK_ARM64_NEXT_MSG
#undef MK_ARM64_4ROUNDS

    vst1q_u32(&state[0], state0);
    vst1q_u32(&state[4], state1);
}
#endif

static void mk_sha256_transform_blocks(
    uint32_t state[8], const uint8_t *blocks, size_t n_blocks) {
    size_t bi;
    if (n_blocks == 0u) {
        return;
    }
#if MK_HAS_X86_SHANI_DISPATCH
    if (mk_cpu_has_shani()) {
        mk_sha256_transform_x86_shani(state, blocks, n_blocks);
        return;
    }
#elif MK_HAS_ARM64_SHA2_DISPATCH
    if (mk_cpu_has_arm64_sha2()) {
        mk_sha256_transform_arm64_sha2(state, blocks, n_blocks);
        return;
    }
#endif
    for (bi = 0u; bi < n_blocks; ++bi) {
        mk_sha256_transform_scalar(state, blocks + bi * 64u);
    }
}

MK_API void mk_sha256_init(mk_sha256_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
    ctx->total_bits = 0u;
    ctx->buf_len = 0u;
}

MK_API void mk_sha256_update(mk_sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    size_t offset = 0u;
    if (ctx == NULL || data == NULL || len == 0u) {
        return;
    }
    ctx->total_bits += ((uint64_t)len) * 8u;
    if (ctx->buf_len > 0u) {
        size_t need = 64u - ctx->buf_len;
        size_t take = (len < need) ? len : need;
        memcpy(ctx->buf + ctx->buf_len, data, take);
        ctx->buf_len += take;
        offset += take;
        if (ctx->buf_len == 64u) {
            mk_sha256_transform_blocks(ctx->state, ctx->buf, 1u);
            ctx->buf_len = 0u;
        }
    }
    if (offset + 64u <= len) {
        size_t n_blocks = (len - offset) / 64u;
        mk_sha256_transform_blocks(ctx->state, data + offset, n_blocks);
        offset += n_blocks * 64u;
    }
    if (offset < len) {
        ctx->buf_len = len - offset;
        memcpy(ctx->buf, data + offset, ctx->buf_len);
    }
}

MK_API void mk_sha256_final(mk_sha256_ctx_t *ctx, uint8_t out_digest[MK_SHA256_BYTES]) {
    unsigned int i;
    if (ctx == NULL || out_digest == NULL) {
        return;
    }
    ctx->buf[ctx->buf_len++] = 0x80u;
    if (ctx->buf_len > 56u) {
        memset(ctx->buf + ctx->buf_len, 0, 64u - ctx->buf_len);
        mk_sha256_transform_blocks(ctx->state, ctx->buf, 1u);
        ctx->buf_len = 0u;
    }
    memset(ctx->buf + ctx->buf_len, 0, 56u - ctx->buf_len);
    for (i = 0u; i < 8u; ++i) {
        ctx->buf[56u + i] = (uint8_t)((ctx->total_bits >> ((7u - i) * 8u)) & 0xFFu);
    }
    mk_sha256_transform_blocks(ctx->state, ctx->buf, 1u);
    for (i = 0u; i < 8u; ++i) {
        out_digest[i * 4u]      = (uint8_t)((ctx->state[i] >> 24u) & 0xFFu);
        out_digest[i * 4u + 1u] = (uint8_t)((ctx->state[i] >> 16u) & 0xFFu);
        out_digest[i * 4u + 2u] = (uint8_t)((ctx->state[i] >> 8u) & 0xFFu);
        out_digest[i * 4u + 3u] = (uint8_t)(ctx->state[i] & 0xFFu);
    }
    mk_secure_zero(ctx, sizeof(*ctx));
}

MK_API void mk_sha256(const uint8_t *data, size_t len, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, data, len);
    mk_sha256_final(&ctx, out_digest);
}

MK_API void mk_hex_encode(const uint8_t *bytes, size_t len, char *out_hex) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    size_t i;
    if (out_hex == NULL) {
        return;
    }
    if (bytes != NULL) {
        for (i = 0u; i < len; ++i) {
            out_hex[i * 2u]      = HEX[(bytes[i] >> 4u) & 0x0Fu];
            out_hex[i * 2u + 1u] = HEX[bytes[i] & 0x0Fu];
        }
    }
    out_hex[len * 2u] = '\0';
}

static int mk_hex_nibble(char c) {
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return 10 + (c - 'a');
    }
    if (c >= 'A' && c <= 'F') {
        return 10 + (c - 'A');
    }
    return -1;
}

MK_API mk_status_t mk_hex_decode_32(const char *hex, uint8_t out_digest[MK_SHA256_BYTES]) {
    size_t i;
    if (hex == NULL || out_digest == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (strlen(hex) != MK_SHA256_HEX_LEN) {
        return MK_ERR_INVALID_ARG;
    }
    for (i = 0u; i < MK_SHA256_BYTES; ++i) {
        int hi = mk_hex_nibble(hex[i * 2u]);
        int lo = mk_hex_nibble(hex[i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            return MK_ERR_INVALID_ARG;
        }
        out_digest[i] = (uint8_t)(((unsigned int)hi << 4u) | (unsigned int)lo);
    }
    return MK_OK;
}

MK_API int mk_ct_eq(const void *a, const void *b, size_t len) {
    const uint8_t *pa = (const uint8_t *)a;
    const uint8_t *pb = (const uint8_t *)b;
    volatile uint8_t diff = 0u;
    size_t i;
    if (a == NULL || b == NULL) {
        return 0;
    }
    for (i = 0u; i < len; ++i) {
        diff = (uint8_t)(diff | (uint8_t)(pa[i] ^ pb[i]));
    }
    return (diff == 0u) ? 1 : 0;
}

MK_API int mk_ct_eq_hex32(const char *hex_a, const char *hex_b) {
    uint8_t da[MK_SHA256_BYTES];
    uint8_t db[MK_SHA256_BYTES];
    if (mk_hex_decode_32(hex_a, da) != MK_OK || mk_hex_decode_32(hex_b, db) != MK_OK) {
        return 0;
    }
    return mk_ct_eq(da, db, MK_SHA256_BYTES);
}

MK_API mk_status_t mk_hmac_sha256(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    uint8_t out_mac[MK_SHA256_BYTES]) {
    uint8_t k_block[64];
    uint8_t ipad[64];
    uint8_t opad[64];
    uint8_t inner_digest[MK_SHA256_BYTES];
    mk_sha256_ctx_t ctx;
    size_t i;

    if (key == NULL || key_len == 0u || out_mac == NULL || (msg == NULL && msg_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    memset(k_block, 0, sizeof(k_block));
    if (key_len > 64u) {
        mk_sha256(key, key_len, k_block);
    } else {
        memcpy(k_block, key, key_len);
    }
    for (i = 0u; i < 64u; ++i) {
        ipad[i] = (uint8_t)(k_block[i] ^ 0x36u);
        opad[i] = (uint8_t)(k_block[i] ^ 0x5Cu);
    }

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, ipad, sizeof(ipad));
    if (msg_len > 0u) {
        mk_sha256_update(&ctx, msg, msg_len);
    }
    mk_sha256_final(&ctx, inner_digest);

    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, opad, sizeof(opad));
    mk_sha256_update(&ctx, inner_digest, sizeof(inner_digest));
    mk_sha256_final(&ctx, out_mac);

    mk_secure_zero(k_block, sizeof(k_block));
    mk_secure_zero(ipad, sizeof(ipad));
    mk_secure_zero(opad, sizeof(opad));
    mk_secure_zero(inner_digest, sizeof(inner_digest));
    return MK_OK;
}

MK_API mk_status_t mk_hmac_sha256_verify_hex(
    const uint8_t *key, size_t key_len,
    const uint8_t *msg, size_t msg_len,
    const char *expected_hex) {
    uint8_t expected[MK_SHA256_BYTES];
    uint8_t actual[MK_SHA256_BYTES];
    mk_status_t st;
    if (expected_hex == NULL || mk_hex_decode_32(expected_hex, expected) != MK_OK) {
        return MK_ERR_HMAC_MISMATCH;
    }
    st = mk_hmac_sha256(key, key_len, msg, msg_len, actual);
    if (st != MK_OK) {
        return st;
    }
    st = mk_ct_eq(actual, expected, MK_SHA256_BYTES) ? MK_OK : MK_ERR_HMAC_MISMATCH;
    mk_secure_zero(actual, sizeof(actual));
    mk_secure_zero(expected, sizeof(expected));
    return st;
}

static int mk_json_is_ws(uint8_t c) {
    return (c == ' ' || c == '\t' || c == '\r' || c == '\n') ? 1 : 0;
}

static void mk_str_free(mk_str_t *s) {
    if (s != NULL) {
        free(s->ptr);
        s->ptr = NULL;
        s->len = 0u;
    }
}

static int mk_str_eq_lit(const mk_str_t *s, const char *lit) {
    size_t n = strlen(lit);
    return (s != NULL && s->ptr != NULL && s->len == n && memcmp(s->ptr, lit, n) == 0) ? 1 : 0;
}

static int mk_str_decode_hex32(const mk_str_t *s, uint8_t out_digest[MK_SHA256_BYTES]) {
    size_t start = 0u, end;
    size_t i;
    if (s == NULL || s->ptr == NULL) {
        return 0;
    }
    end = s->len;
    while (start < end && mk_json_is_ws((uint8_t)s->ptr[start])) {
        ++start;
    }
    while (end > start && mk_json_is_ws((uint8_t)s->ptr[end - 1u])) {
        --end;
    }
    if ((end - start) != MK_SHA256_HEX_LEN) {
        return 0;
    }
    for (i = 0u; i < MK_SHA256_BYTES; ++i) {
        int hi = mk_hex_nibble(s->ptr[start + i * 2u]);
        int lo = mk_hex_nibble(s->ptr[start + i * 2u + 1u]);
        if (hi < 0 || lo < 0) {
            return 0;
        }
        out_digest[i] = (uint8_t)(((unsigned int)hi << 4u) | (unsigned int)lo);
    }
    return 1;
}

static int mk_cstr_decode_hex32_trimmed(const char *s, uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_str_t tmp;
    if (s == NULL) {
        return 0;
    }
    /* Safe cast: mk_str_decode_hex32 only reads through tmp.ptr. */
    tmp.ptr = (char *)(uintptr_t)s;
    tmp.len = strlen(s);
    return mk_str_decode_hex32(&tmp, out_digest);
}

static int mk_str_ct_eq_cstr_hex32(const mk_str_t *s, const char *expected_hex) {
    uint8_t a[MK_SHA256_BYTES];
    uint8_t b[MK_SHA256_BYTES];
    if (!mk_str_decode_hex32(s, a) || !mk_cstr_decode_hex32_trimmed(expected_hex, b)) {
        return 0;
    }
    return mk_ct_eq(a, b, MK_SHA256_BYTES);
}

static int mk_str_ct_eq_cstr(const mk_str_t *s, const char *expected) {
    size_t elen;
    if (s == NULL || s->ptr == NULL || expected == NULL) {
        return 0;
    }
    elen = strlen(expected);
    if (s->len != elen) {
        return 0;
    }
    return mk_ct_eq(s->ptr, expected, elen);
}

typedef struct mk_json_cur {
    const uint8_t *s;
    size_t         len;
    size_t         pos;
} mk_json_cur_t;

static void mk_json_skip_ws(mk_json_cur_t *j) {
    while (j->pos < j->len && mk_json_is_ws(j->s[j->pos])) {
        j->pos += 1u;
    }
}

static mk_status_t mk_jbuf_reserve(mk_buf_t *b, size_t add, size_t max_bytes) {
    size_t need = 0u;
    size_t new_cap;
    uint8_t *p;
    if (!mk_add_size(b->len, add, &need)) {
        return MK_ERR_OVERFLOW;
    }
    if (need > max_bytes) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (need <= b->cap) {
        return MK_OK;
    }
    new_cap = (b->cap == 0u) ? 64u : b->cap;
    while (new_cap < need) {
        if (new_cap > max_bytes / 2u) {
            new_cap = need;
            break;
        }
        new_cap *= 2u;
    }
    p = (uint8_t *)realloc(b->data, new_cap);
    if (p == NULL) {
        return MK_ERR_ALLOC;
    }
    b->data = p;
    b->cap = new_cap;
    return MK_OK;
}

static mk_status_t mk_jbuf_push(mk_buf_t *b, const void *src, size_t n, size_t max_bytes) {
    mk_status_t st;
    if (n == 0u) {
        return MK_OK;
    }
    st = mk_jbuf_reserve(b, n, max_bytes);
    if (st != MK_OK) {
        return st;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return MK_OK;
}

static mk_status_t mk_jbuf_push_ch(mk_buf_t *b, char ch, size_t max_bytes) {
    uint8_t u = (uint8_t)ch;
    return mk_jbuf_push(b, &u, 1u, max_bytes);
}

static mk_status_t mk_jbuf_push_lit(mk_buf_t *b, const char *lit, size_t max_bytes) {
    return mk_jbuf_push(b, lit, strlen(lit), max_bytes);
}

static mk_status_t mk_jbuf_push_utf8_cp(mk_buf_t *b, uint32_t cp, size_t max_bytes) {
    uint8_t tmp[4];
    size_t n = 0u;
    if (cp <= 0x7Fu) {
        tmp[0] = (uint8_t)cp;
        n = 1u;
    } else if (cp <= 0x7FFu) {
        tmp[0] = (uint8_t)(0xC0u | (cp >> 6u));
        tmp[1] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 2u;
    } else if (cp <= 0xFFFFu) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) {
            return MK_ERR_BAD_HEADER;
        }
        tmp[0] = (uint8_t)(0xE0u | (cp >> 12u));
        tmp[1] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        tmp[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 3u;
    } else if (cp <= 0x10FFFFu) {
        tmp[0] = (uint8_t)(0xF0u | (cp >> 18u));
        tmp[1] = (uint8_t)(0x80u | ((cp >> 12u) & 0x3Fu));
        tmp[2] = (uint8_t)(0x80u | ((cp >> 6u) & 0x3Fu));
        tmp[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
        n = 4u;
    } else {
        return MK_ERR_BAD_HEADER;
    }
    return mk_jbuf_push(b, tmp, n, max_bytes);
}

static int mk_json_parse_hex4(const uint8_t *p, uint32_t *out) {
    uint32_t acc = 0u;
    size_t k;
    for (k = 0u; k < 4u; ++k) {
        int nib = mk_hex_nibble((char)p[k]);
        if (nib < 0) {
            return 0;
        }
        acc = (acc << 4u) | (uint32_t)nib;
    }
    *out = acc;
    return 1;
}

static mk_status_t mk_json_parse_string(mk_json_cur_t *j, mk_str_t *out) {
    mk_buf_t b;
    mk_status_t st;
    memset(&b, 0, sizeof(b));
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] != '"') {
        return MK_ERR_BAD_HEADER;
    }
    j->pos += 1u;

    while (j->pos < j->len) {
        uint8_t c = j->s[j->pos];
        if (c == '"') {
            uint8_t nul = 0u;
            j->pos += 1u;
            st = mk_jbuf_push(&b, &nul, 1u, MK_MAX_MANIFEST_BYTES + 1u);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            out->ptr = (char *)b.data;
            out->len = b.len - 1u;
            return MK_OK;
        }
        if (c < 0x20u) {
            free(b.data);
            return MK_ERR_BAD_HEADER;
        }
        if (c == '\\') {
            uint8_t esc;
            if (j->pos + 1u >= j->len) {
                free(b.data);
                return MK_ERR_TRUNCATED;
            }
            esc = j->s[j->pos + 1u];
            j->pos += 2u;
            if (esc == '"' || esc == '\\' || esc == '/') {
                st = mk_jbuf_push(&b, &esc, 1u, MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'b') {
                st = mk_jbuf_push_ch(&b, '\b', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'f') {
                st = mk_jbuf_push_ch(&b, '\f', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'n') {
                st = mk_jbuf_push_ch(&b, '\n', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'r') {
                st = mk_jbuf_push_ch(&b, '\r', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 't') {
                st = mk_jbuf_push_ch(&b, '\t', MK_MAX_MANIFEST_BYTES);
            } else if (esc == 'u') {
                uint32_t u1 = 0u, cp = 0u;
                if (j->pos + 4u > j->len) {
                    free(b.data);
                    return MK_ERR_TRUNCATED;
                }
                if (!mk_json_parse_hex4(j->s + j->pos, &u1)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                j->pos += 4u;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                    uint32_t u2 = 0u;
                    if (j->pos + 6u > j->len || j->s[j->pos] != '\\' || j->s[j->pos + 1u] != 'u') {
                        free(b.data);
                        return MK_ERR_BAD_HEADER;
                    }
                    if (!mk_json_parse_hex4(j->s + j->pos + 2u, &u2) ||
                        u2 < 0xDC00u || u2 > 0xDFFFu) {
                        free(b.data);
                        return MK_ERR_BAD_HEADER;
                    }
                    j->pos += 6u;
                    cp = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                } else if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                } else {
                    cp = u1;
                }
                st = mk_jbuf_push_utf8_cp(&b, cp, MK_MAX_MANIFEST_BYTES);
            } else {
                free(b.data);
                return MK_ERR_BAD_HEADER;
            }
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            continue;
        }
        if (c < 0x80u) {
            j->pos += 1u;
            st = mk_jbuf_push(&b, &c, 1u, MK_MAX_MANIFEST_BYTES);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            continue;
        }
        /* Strict UTF-8 multibyte validation (RFC 3629). */
        {
            size_t seq_len = 0u;
            if (c >= 0xC2u && c <= 0xDFu) {
                if (j->pos + 2u > j->len || (j->s[j->pos + 1u] & 0xC0u) != 0x80u) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 2u;
            } else if (c >= 0xE0u && c <= 0xEFu) {
                uint8_t b1, b2;
                if (j->pos + 3u > j->len) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                b1 = j->s[j->pos + 1u];
                b2 = j->s[j->pos + 2u];
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u ||
                    (c == 0xE0u && b1 < 0xA0u) || (c == 0xEDu && b1 >= 0xA0u)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 3u;
            } else if (c >= 0xF0u && c <= 0xF4u) {
                uint8_t b1, b2, b3;
                if (j->pos + 4u > j->len) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                b1 = j->s[j->pos + 1u];
                b2 = j->s[j->pos + 2u];
                b3 = j->s[j->pos + 3u];
                if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u ||
                    (c == 0xF0u && b1 < 0x90u) || (c == 0xF4u && b1 > 0x8Fu)) {
                    free(b.data);
                    return MK_ERR_BAD_HEADER;
                }
                seq_len = 4u;
            } else {
                free(b.data);
                return MK_ERR_BAD_HEADER;
            }
            st = mk_jbuf_push(&b, j->s + j->pos, seq_len, MK_MAX_MANIFEST_BYTES);
            if (st != MK_OK) {
                free(b.data);
                return st;
            }
            j->pos += seq_len;
        }
    }
    free(b.data);
    return MK_ERR_TRUNCATED;
}

static int mk_json_try_null(mk_json_cur_t *j) {
    mk_json_skip_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "null", 4u) == 0) {
        j->pos += 4u;
        return 1;
    }
    return 0;
}

static mk_status_t mk_json_parse_bool(mk_json_cur_t *j, uint8_t *out) {
    mk_json_skip_ws(j);
    if (j->pos + 4u <= j->len && memcmp(j->s + j->pos, "true", 4u) == 0) {
        j->pos += 4u;
        *out = 1u;
        return MK_OK;
    }
    if (j->pos + 5u <= j->len && memcmp(j->s + j->pos, "false", 5u) == 0) {
        j->pos += 5u;
        *out = 0u;
        return MK_OK;
    }
    return MK_ERR_BAD_HEADER;
}

static mk_status_t mk_json_parse_u64(mk_json_cur_t *j, uint64_t *out) {
    uint64_t acc = 0u;
    size_t start;
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] < '0' || j->s[j->pos] > '9') {
        return MK_ERR_BAD_HEADER;
    }
    start = j->pos;
    if (j->s[j->pos] == '0') {
        j->pos += 1u;
        if (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            uint64_t d = (uint64_t)(j->s[j->pos] - '0');
            if (acc > (UINT64_MAX - d) / 10u) {
                return MK_ERR_OVERFLOW;
            }
            acc = acc * 10u + d;
            j->pos += 1u;
        }
    }
    if (j->pos == start) {
        return MK_ERR_BAD_HEADER;
    }
    if (j->pos < j->len && (j->s[j->pos] == '.' || j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        return MK_ERR_BAD_HEADER;
    }
    *out = acc;
    return MK_OK;
}

static mk_status_t mk_json_parse_i64(mk_json_cur_t *j, int64_t *out) {
    int neg = 0;
    uint64_t mag = 0u;
    uint64_t lim;
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] == '-') {
        neg = 1;
        j->pos += 1u;
        if (j->pos >= j->len) {
            return MK_ERR_TRUNCATED;
        }
    }
    if (j->s[j->pos] < '0' || j->s[j->pos] > '9') {
        return MK_ERR_BAD_HEADER;
    }
    lim = neg ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)INT64_MAX;
    if (j->s[j->pos] == '0') {
        j->pos += 1u;
        if (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        while (j->pos < j->len && j->s[j->pos] >= '0' && j->s[j->pos] <= '9') {
            uint64_t d = (uint64_t)(j->s[j->pos] - '0');
            if (mag > (lim - d) / 10u) {
                return MK_ERR_OVERFLOW;
            }
            mag = mag * 10u + d;
            j->pos += 1u;
        }
    }
    if (j->pos < j->len && (j->s[j->pos] == '.' || j->s[j->pos] == 'e' || j->s[j->pos] == 'E')) {
        return MK_ERR_BAD_HEADER;
    }
    if (!neg) {
        *out = (int64_t)mag;
    } else if (mag == ((uint64_t)INT64_MAX + 1u)) {
        *out = INT64_MIN;
    } else {
        *out = -(int64_t)mag;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_u32(mk_json_cur_t *j, uint32_t *out) {
    uint64_t v = 0u;
    mk_status_t st = mk_json_parse_u64(j, &v);
    if (st != MK_OK) {
        return st;
    }
    if (v > (uint64_t)UINT32_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (uint32_t)v;
    return MK_OK;
}

static mk_status_t mk_json_parse_u16(mk_json_cur_t *j, uint16_t *out) {
    uint64_t v = 0u;
    mk_status_t st = mk_json_parse_u64(j, &v);
    if (st != MK_OK) {
        return st;
    }
    if (v > (uint64_t)UINT16_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out = (uint16_t)v;
    return MK_OK;
}

static mk_status_t mk_json_expect_ch(mk_json_cur_t *j, char ch) {
    mk_json_skip_ws(j);
    if (j->pos >= j->len) {
        return MK_ERR_TRUNCATED;
    }
    if (j->s[j->pos] != (uint8_t)ch) {
        return MK_ERR_BAD_HEADER;
    }
    j->pos += 1u;
    return MK_OK;
}

static mk_status_t mk_json_parse_u32_array(
    mk_json_cur_t *j, uint32_t **out_arr, size_t *out_len) {
    uint32_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint32_t v = 0u;
        st = mk_json_parse_u32(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint32_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint32_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint32_t *)realloc(arr, ncap * sizeof(uint32_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u16_array(
    mk_json_cur_t *j, uint16_t **out_arr, size_t *out_len) {
    uint16_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint16_t v = 0u;
        st = mk_json_parse_u16(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint16_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint16_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint16_t *)realloc(arr, ncap * sizeof(uint16_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u64_array(
    mk_json_cur_t *j, uint64_t **out_arr, size_t *out_len) {
    uint64_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        uint64_t v = 0u;
        st = mk_json_parse_u64(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            uint64_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(uint64_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (uint64_t *)realloc(arr, ncap * sizeof(uint64_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_i64_array(
    mk_json_cur_t *j, int64_t **out_arr, size_t *out_len) {
    int64_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        int64_t v = 0;
        st = mk_json_parse_i64(j, &v);
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            int64_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(int64_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (int64_t *)realloc(arr, ncap * sizeof(int64_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = v;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_u64_pair_array(
    mk_json_cur_t *j, mk_u64_pair_t **out_arr, size_t *out_len) {
    mk_u64_pair_t *arr = NULL;
    size_t len = 0u, cap = 0u;
    mk_status_t st = mk_json_expect_ch(j, '[');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == ']') {
        j->pos += 1u;
        *out_arr = NULL;
        *out_len = 0u;
        return MK_OK;
    }
    for (;;) {
        mk_u64_pair_t pair;
        pair.first = 0u;
        pair.second = 0u;
        st = mk_json_expect_ch(j, '[');
        if (st == MK_OK) st = mk_json_parse_u64(j, &pair.first);
        if (st == MK_OK) st = mk_json_expect_ch(j, ',');
        if (st == MK_OK) st = mk_json_parse_u64(j, &pair.second);
        if (st == MK_OK) st = mk_json_expect_ch(j, ']');
        if (st != MK_OK) {
            free(arr);
            return st;
        }
        if (len == cap) {
            size_t ncap = (cap == 0u) ? 8u : (cap * 2u);
            mk_u64_pair_t *na;
            if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_u64_pair_t)) {
                free(arr);
                return MK_ERR_SIZE_LIMIT;
            }
            na = (mk_u64_pair_t *)realloc(arr, ncap * sizeof(mk_u64_pair_t));
            if (na == NULL) {
                free(arr);
                return MK_ERR_ALLOC;
            }
            arr = na;
            cap = ncap;
        }
        arr[len++] = pair;
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            free(arr);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == ']') {
            j->pos += 1u;
            *out_arr = arr;
            *out_len = len;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            free(arr);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API void mk_base_fingerprint_free(mk_base_fingerprint_t *fp) {
    if (fp == NULL) {
        return;
    }
    mk_str_free(&fp->schema);
    mk_str_free(&fp->base_model_name_or_path);
    mk_str_free(&fp->vo_basis_sha256);
    mk_str_free(&fp->rotation_kind);
    free(fp->rotation_layers);
    mk_str_free(&fp->rotation_sha256);
    memset(fp, 0, sizeof(*fp));
}

static mk_status_t mk_base_fingerprint_validate(
    const mk_base_fingerprint_t *fp, int require_schema) {
    uint8_t dig[MK_SHA256_BYTES];
    if (fp->has_schema) {
        if (!mk_str_eq_lit(&fp->schema, MK_BASE_FINGERPRINT_SCHEMA_V1) &&
            !mk_str_eq_lit(&fp->schema, MK_BASE_FINGERPRINT_SCHEMA_V2)) {
            return MK_ERR_SECURITY;
        }
    } else if (require_schema) {
        return MK_ERR_SECURITY;
    }
    if (fp->has_vo_basis_sha256 && !mk_str_decode_hex32(&fp->vo_basis_sha256, dig)) {
        return MK_ERR_SECURITY;
    }
    if (fp->has_rotation_sha256 && !mk_str_decode_hex32(&fp->rotation_sha256, dig)) {
        return MK_ERR_SECURITY;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_base_fingerprint_obj(
    mk_json_cur_t *j, mk_base_fingerprint_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(j);
    if (j->pos < j->len && j->s[j->pos] == '}') {
        j->pos += 1u;
        return MK_OK;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_base_fingerprint_free(out);
            return st;
        }
        if (mk_str_eq_lit(&key, "schema")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "base_model_name_or_path")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "vo_basis_sha256")) bit = 1u << 2u;
        else if (mk_str_eq_lit(&key, "is_oscar_rv_folded")) bit = 1u << 3u;
        else if (mk_str_eq_lit(&key, "rotation_kind")) bit = 1u << 4u;
        else if (mk_str_eq_lit(&key, "rotation_layers")) bit = 1u << 5u;
        else if (mk_str_eq_lit(&key, "rotation_sha256")) bit = 1u << 6u;
        else {
            mk_str_free(&key);
            mk_base_fingerprint_free(out);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_base_fingerprint_free(out);
            return MK_ERR_SECURITY;
        }
        seen |= bit;

        if (!mk_json_try_null(j)) {
            if (bit == (1u << 0u)) {
                st = mk_json_parse_string(j, &out->schema);
                if (st == MK_OK) out->has_schema = 1;
            } else if (bit == (1u << 1u)) {
                st = mk_json_parse_string(j, &out->base_model_name_or_path);
                if (st == MK_OK) out->has_base_model_name_or_path = 1;
            } else if (bit == (1u << 2u)) {
                st = mk_json_parse_string(j, &out->vo_basis_sha256);
                if (st == MK_OK) out->has_vo_basis_sha256 = 1;
            } else if (bit == (1u << 3u)) {
                st = mk_json_parse_bool(j, &out->is_oscar_rv_folded);
                if (st == MK_OK) out->has_is_oscar_rv_folded = 1;
            } else if (bit == (1u << 4u)) {
                st = mk_json_parse_string(j, &out->rotation_kind);
                if (st == MK_OK) out->has_rotation_kind = 1;
            } else if (bit == (1u << 5u)) {
                st = mk_json_parse_u32_array(j, &out->rotation_layers, &out->rotation_layers_len);
                if (st == MK_OK) out->has_rotation_layers = 1;
            } else {
                st = mk_json_parse_string(j, &out->rotation_sha256);
                if (st == MK_OK) out->has_rotation_sha256 = 1;
            }
            if (st != MK_OK) {
                mk_base_fingerprint_free(out);
                return st;
            }
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_base_fingerprint_free(out);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_base_fingerprint_free(out);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API mk_status_t mk_base_fingerprint_parse(
    const uint8_t *json, size_t len, int require_schema, mk_base_fingerprint_t *out) {
    mk_json_cur_t cur;
    mk_status_t st;
    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (json == NULL || len == 0u || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_MANIFEST_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    cur.s = json;
    cur.len = len;
    cur.pos = 0u;
    st = mk_json_parse_base_fingerprint_obj(&cur, out);
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(&cur);
    if (cur.pos != cur.len) {
        mk_base_fingerprint_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    st = mk_base_fingerprint_validate(out, require_schema);
    if (st != MK_OK) {
        mk_base_fingerprint_free(out);
        return st;
    }
    return MK_OK;
}

static mk_status_t mk_json_parse_ordered_rev_obj(
    mk_json_cur_t *j, mk_ordered_revision_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_str_free(&out->content_hash);
            return st;
        }
        if (mk_str_eq_lit(&key, "memory_id")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "revision_id")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "lineage_id")) bit = 1u << 2u;
        else if (mk_str_eq_lit(&key, "content_hash")) bit = 1u << 3u;
        else if (mk_str_eq_lit(&key, "valid_from_ts")) bit = 1u << 4u;
        else if (mk_str_eq_lit(&key, "valid_to_ts")) bit = 1u << 5u;
        else if (mk_str_eq_lit(&key, "repo_id")) bit = 1u << 6u;
        else {
            mk_str_free(&key);
            mk_str_free(&out->content_hash);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_str_free(&out->content_hash);
            return MK_ERR_SECURITY;
        }
        seen |= bit;
        if (bit == (1u << 0u)) st = mk_json_parse_i64(j, &out->memory_id);
        else if (bit == (1u << 1u)) st = mk_json_parse_i64(j, &out->revision_id);
        else if (bit == (1u << 2u)) st = mk_json_parse_i64(j, &out->lineage_id);
        else if (bit == (1u << 3u)) st = mk_json_parse_string(j, &out->content_hash);
        else if (bit == (1u << 4u)) st = mk_json_parse_i64(j, &out->valid_from_ts);
        else if (bit == (1u << 5u)) st = mk_json_parse_i64(j, &out->valid_to_ts);
        else st = mk_json_parse_i64(j, &out->repo_id);
        if (st != MK_OK) {
            mk_str_free(&out->content_hash);
            return st;
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_str_free(&out->content_hash);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            if (seen != 0x7Fu) {
                mk_str_free(&out->content_hash);
                return MK_ERR_BAD_HEADER;
            }
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_str_free(&out->content_hash);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

static mk_status_t mk_json_parse_chunk_span_obj(
    mk_json_cur_t *j, mk_chunk_span_t *out) {
    uint32_t seen = 0u;
    mk_status_t st;
    memset(out, 0, sizeof(*out));
    st = mk_json_expect_ch(j, '{');
    if (st != MK_OK) {
        return st;
    }
    for (;;) {
        mk_str_t key;
        uint32_t bit = 0u;
        key.ptr = NULL;
        key.len = 0u;
        st = mk_json_parse_string(j, &key);
        if (st == MK_OK) st = mk_json_expect_ch(j, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_str_free(&out->id);
            return st;
        }
        if (mk_str_eq_lit(&key, "id")) bit = 1u << 0u;
        else if (mk_str_eq_lit(&key, "start")) bit = 1u << 1u;
        else if (mk_str_eq_lit(&key, "end")) bit = 1u << 2u;
        else {
            mk_str_free(&key);
            mk_str_free(&out->id);
            return MK_ERR_SECURITY;
        }
        mk_str_free(&key);
        if ((seen & bit) != 0u) {
            mk_str_free(&out->id);
            return MK_ERR_SECURITY;
        }
        seen |= bit;
        if (bit == (1u << 0u)) st = mk_json_parse_string(j, &out->id);
        else if (bit == (1u << 1u)) st = mk_json_parse_u32(j, &out->start);
        else st = mk_json_parse_u32(j, &out->end);
        if (st != MK_OK) {
            mk_str_free(&out->id);
            return st;
        }
        mk_json_skip_ws(j);
        if (j->pos >= j->len) {
            mk_str_free(&out->id);
            return MK_ERR_TRUNCATED;
        }
        if (j->s[j->pos] == '}') {
            j->pos += 1u;
            if (seen != 0x07u) {
                mk_str_free(&out->id);
                return MK_ERR_BAD_HEADER;
            }
            return MK_OK;
        }
        if (j->s[j->pos] != ',') {
            mk_str_free(&out->id);
            return MK_ERR_BAD_HEADER;
        }
        j->pos += 1u;
    }
}

MK_API void mk_manifest_free(mk_manifest_t *m) {
    size_t i;
    if (m == NULL) {
        return;
    }
    mk_str_free(&m->content_hash);
    free(m->source_byte_ranges);
    mk_str_free(&m->tokenizer_fingerprint);
    free(m->token_ids);
    free(m->byte_token_map);
    mk_str_free(&m->embedder_fingerprint);
    mk_str_free(&m->representation_kind);
    mk_str_free(&m->model_fingerprint);
    mk_str_free(&m->adapter_fingerprint);
    free(m->layer_set);
    free(m->shape);
    mk_str_free(&m->dtype);
    mk_str_free(&m->quantization);
    mk_str_free(&m->position_contract);
    mk_str_free(&m->payload_reference);
    mk_str_free(&m->checksum);
    mk_str_free(&m->manifest_hmac_hex);
    if (m->ordered_revisions != NULL) {
        for (i = 0u; i < m->ordered_revisions_len; ++i) {
            mk_str_free(&m->ordered_revisions[i].content_hash);
        }
        free(m->ordered_revisions);
    }
    mk_str_free(&m->prefix_token_sha256);
    mk_str_free(&m->separator);
    mk_str_free(&m->family);
    mk_str_free(&m->question_sha256);
    mk_str_free(&m->system_prompt_sha256);
    if (m->chunk_spans != NULL) {
        for (i = 0u; i < m->chunk_spans_len; ++i) {
            mk_str_free(&m->chunk_spans[i].id);
        }
        free(m->chunk_spans);
    }
    mk_str_free(&m->rank0_chunk_id);
    free(m->constituent_memory_ids);
    mk_base_fingerprint_free(&m->base_fingerprint);
    memset(m, 0, sizeof(*m));
}

static int mk_manifest_field_index(const mk_str_t *key) {
    static const char *const FIELDS[42] = {
        "memory_id",              /* 0 */
        "revision_id",            /* 1 */
        "parent_id",              /* 2 */
        "lineage_id",             /* 3 */
        "principal_scope",        /* 4 */
        "policy_generation",      /* 5 */
        "transaction_generation", /* 6 */
        "valid_from_ts",          /* 7 */
        "valid_to_ts",            /* 8 */
        "content_hash",           /* 9 */
        "source_byte_ranges",     /* 10 */
        "tokenizer_fingerprint",  /* 11 */
        "token_ids",              /* 12 */
        "byte_token_map",         /* 13 */
        "embedder_fingerprint",   /* 14 */
        "representation_kind",    /* 15 */
        "model_fingerprint",      /* 16 */
        "adapter_fingerprint",    /* 17 */
        "layer_set",              /* 18 */
        "shape",                  /* 19 */
        "dtype",                  /* 20 */
        "quantization",           /* 21 */
        "position_contract",      /* 22 */
        "payload_reference",      /* 23 */
        "checksum",               /* 24 */
        "manifest_hmac_hex",      /* 25 */
        "manifest_schema",        /* 26 */
        "ordered_revisions",      /* 27 */
        "prefix_token_sha256",    /* 28 */
        "n_pos",                  /* 29 */
        "tmax",                   /* 30 */
        "enable_thinking",        /* 31 */
        "separator",              /* 32 */
        "family",                 /* 33 */
        "question_sha256",        /* 34 */
        "system_prompt_sha256",   /* 35 */
        "chunk_spans",            /* 36 */
        "rank0_chunk_id",         /* 37 */
        "chunk_layout_unknown",   /* 38 */
        "constituent_memory_ids", /* 39 */
        "captured_token_origin",  /* 40 */
        "base_fingerprint"        /* 41 */
    };
    int idx;
    for (idx = 0; idx < 42; ++idx) {
        if (mk_str_eq_lit(key, FIELDS[idx])) {
            return idx;
        }
    }
    return -1;
}

MK_API mk_status_t mk_manifest_parse(
    const uint8_t *json, size_t len, mk_manifest_t *out) {
    /* Non-Option fields without #[serde(default)] in MemoryPageManifest (bits 0..24 except 2 & 17). */
    const uint64_t REQUIRED_MASK =
        (UINT64_C(1) << 0u)  | (UINT64_C(1) << 1u)  | (UINT64_C(1) << 3u)  |
        (UINT64_C(1) << 4u)  | (UINT64_C(1) << 5u)  | (UINT64_C(1) << 6u)  |
        (UINT64_C(1) << 7u)  | (UINT64_C(1) << 8u)  | (UINT64_C(1) << 9u)  |
        (UINT64_C(1) << 10u) | (UINT64_C(1) << 11u) | (UINT64_C(1) << 12u) |
        (UINT64_C(1) << 13u) | (UINT64_C(1) << 14u) | (UINT64_C(1) << 15u) |
        (UINT64_C(1) << 16u) | (UINT64_C(1) << 18u) | (UINT64_C(1) << 19u) |
        (UINT64_C(1) << 20u) | (UINT64_C(1) << 21u) | (UINT64_C(1) << 22u) |
        (UINT64_C(1) << 23u) | (UINT64_C(1) << 24u);
    mk_json_cur_t cur;
    uint64_t seen = 0u;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (json == NULL || len == 0u || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_MANIFEST_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    cur.s = json;
    cur.len = len;
    cur.pos = 0u;
    st = mk_json_expect_ch(&cur, '{');
    if (st != MK_OK) {
        return st;
    }
    mk_json_skip_ws(&cur);
    if (cur.pos < cur.len && cur.s[cur.pos] == '}') {
        return MK_ERR_BAD_HEADER;
    }

    for (;;) {
        mk_str_t key;
        int fidx;
        uint64_t bit;
        key.ptr = NULL;
        key.len = 0u;

        st = mk_json_parse_string(&cur, &key);
        if (st == MK_OK) st = mk_json_expect_ch(&cur, ':');
        if (st != MK_OK) {
            mk_str_free(&key);
            mk_manifest_free(out);
            return st;
        }
        fidx = mk_manifest_field_index(&key);
        mk_str_free(&key);
        if (fidx < 0) {
            mk_manifest_free(out);
            return MK_ERR_SECURITY;
        }
        bit = UINT64_C(1) << (unsigned int)fidx;
        if ((seen & bit) != 0u) {
            mk_manifest_free(out);
            return MK_ERR_SECURITY;
        }
        seen |= bit;

        switch (fidx) {
            case 0:  st = mk_json_parse_i64(&cur, &out->memory_id); break;
            case 1:  st = mk_json_parse_i64(&cur, &out->revision_id); break;
            case 2:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_i64(&cur, &out->parent_id);
                    if (st == MK_OK) out->has_parent_id = 1;
                }
                break;
            case 3:  st = mk_json_parse_i64(&cur, &out->lineage_id); break;
            case 4:
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) st = mk_json_parse_i64(&cur, &out->principal_scope[0]);
                if (st == MK_OK) st = mk_json_expect_ch(&cur, ',');
                if (st == MK_OK) st = mk_json_parse_i64(&cur, &out->principal_scope[1]);
                if (st == MK_OK) st = mk_json_expect_ch(&cur, ']');
                break;
            case 5:  st = mk_json_parse_u64(&cur, &out->policy_generation); break;
            case 6:  st = mk_json_parse_u64(&cur, &out->transaction_generation); break;
            case 7:  st = mk_json_parse_i64(&cur, &out->valid_from_ts); break;
            case 8:  st = mk_json_parse_i64(&cur, &out->valid_to_ts); break;
            case 9:  st = mk_json_parse_string(&cur, &out->content_hash); break;
            case 10: st = mk_json_parse_u64_pair_array(&cur, &out->source_byte_ranges, &out->source_byte_ranges_len); break;
            case 11: st = mk_json_parse_string(&cur, &out->tokenizer_fingerprint); break;
            case 12: st = mk_json_parse_u32_array(&cur, &out->token_ids, &out->token_ids_len); break;
            case 13: st = mk_json_parse_u64_pair_array(&cur, &out->byte_token_map, &out->byte_token_map_len); break;
            case 14: st = mk_json_parse_string(&cur, &out->embedder_fingerprint); break;
            case 15: st = mk_json_parse_string(&cur, &out->representation_kind); break;
            case 16: st = mk_json_parse_string(&cur, &out->model_fingerprint); break;
            case 17:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->adapter_fingerprint);
                    if (st == MK_OK) out->has_adapter_fingerprint = 1;
                }
                break;
            case 18: st = mk_json_parse_u16_array(&cur, &out->layer_set, &out->layer_set_len); break;
            case 19: st = mk_json_parse_u64_array(&cur, &out->shape, &out->shape_len); break;
            case 20: st = mk_json_parse_string(&cur, &out->dtype); break;
            case 21: st = mk_json_parse_string(&cur, &out->quantization); break;
            case 22: st = mk_json_parse_string(&cur, &out->position_contract); break;
            case 23: st = mk_json_parse_string(&cur, &out->payload_reference); break;
            case 24: st = mk_json_parse_string(&cur, &out->checksum); break;
            case 25:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->manifest_hmac_hex);
                    if (st == MK_OK) out->has_manifest_hmac_hex = 1;
                }
                break;
            case 26:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->manifest_schema);
                    if (st == MK_OK) out->has_manifest_schema = 1;
                }
                break;
            case 27: {
                mk_ordered_revision_t *arr = NULL;
                size_t alen = 0u, acap = 0u;
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) {
                    mk_json_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ']') {
                        cur.pos += 1u;
                    } else {
                        for (;;) {
                            mk_ordered_revision_t item;
                            st = mk_json_parse_ordered_rev_obj(&cur, &item);
                            if (st != MK_OK) {
                                break;
                            }
                            if (alen == acap) {
                                size_t ncap = (acap == 0u) ? 4u : (acap * 2u);
                                mk_ordered_revision_t *na;
                                if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_ordered_revision_t)) {
                                    mk_str_free(&item.content_hash);
                                    st = MK_ERR_SIZE_LIMIT;
                                    break;
                                }
                                na = (mk_ordered_revision_t *)realloc(arr, ncap * sizeof(mk_ordered_revision_t));
                                if (na == NULL) {
                                    mk_str_free(&item.content_hash);
                                    st = MK_ERR_ALLOC;
                                    break;
                                }
                                arr = na;
                                acap = ncap;
                            }
                            arr[alen++] = item;
                            mk_json_skip_ws(&cur);
                            if (cur.pos >= cur.len) {
                                st = MK_ERR_TRUNCATED;
                                break;
                            }
                            if (cur.s[cur.pos] == ']') {
                                cur.pos += 1u;
                                break;
                            }
                            if (cur.s[cur.pos] != ',') {
                                st = MK_ERR_BAD_HEADER;
                                break;
                            }
                            cur.pos += 1u;
                        }
                    }
                }
                out->ordered_revisions = arr;
                out->ordered_revisions_len = alen;
                break;
            }
            case 28:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->prefix_token_sha256);
                    if (st == MK_OK) out->has_prefix_token_sha256 = 1;
                }
                break;
            case 29:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->n_pos);
                    if (st == MK_OK) out->has_n_pos = 1;
                }
                break;
            case 30:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->tmax);
                    if (st == MK_OK) out->has_tmax = 1;
                }
                break;
            case 31:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_bool(&cur, &out->enable_thinking);
                    if (st == MK_OK) out->has_enable_thinking = 1;
                }
                break;
            case 32:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->separator);
                    if (st == MK_OK) out->has_separator = 1;
                }
                break;
            case 33:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->family);
                    if (st == MK_OK) out->has_family = 1;
                }
                break;
            case 34:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->question_sha256);
                    if (st == MK_OK) out->has_question_sha256 = 1;
                }
                break;
            case 35:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->system_prompt_sha256);
                    if (st == MK_OK) out->has_system_prompt_sha256 = 1;
                }
                break;
            case 36: {
                mk_chunk_span_t *arr = NULL;
                size_t alen = 0u, acap = 0u;
                st = mk_json_expect_ch(&cur, '[');
                if (st == MK_OK) {
                    mk_json_skip_ws(&cur);
                    if (cur.pos < cur.len && cur.s[cur.pos] == ']') {
                        cur.pos += 1u;
                    } else {
                        for (;;) {
                            mk_chunk_span_t item;
                            st = mk_json_parse_chunk_span_obj(&cur, &item);
                            if (st != MK_OK) {
                                break;
                            }
                            if (alen == acap) {
                                size_t ncap = (acap == 0u) ? 4u : (acap * 2u);
                                mk_chunk_span_t *na;
                                if (ncap > MK_MAX_MANIFEST_BYTES / sizeof(mk_chunk_span_t)) {
                                    mk_str_free(&item.id);
                                    st = MK_ERR_SIZE_LIMIT;
                                    break;
                                }
                                na = (mk_chunk_span_t *)realloc(arr, ncap * sizeof(mk_chunk_span_t));
                                if (na == NULL) {
                                    mk_str_free(&item.id);
                                    st = MK_ERR_ALLOC;
                                    break;
                                }
                                arr = na;
                                acap = ncap;
                            }
                            arr[alen++] = item;
                            mk_json_skip_ws(&cur);
                            if (cur.pos >= cur.len) {
                                st = MK_ERR_TRUNCATED;
                                break;
                            }
                            if (cur.s[cur.pos] == ']') {
                                cur.pos += 1u;
                                break;
                            }
                            if (cur.s[cur.pos] != ',') {
                                st = MK_ERR_BAD_HEADER;
                                break;
                            }
                            cur.pos += 1u;
                        }
                    }
                }
                out->chunk_spans = arr;
                out->chunk_spans_len = alen;
                break;
            }
            case 37:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_string(&cur, &out->rank0_chunk_id);
                    if (st == MK_OK) out->has_rank0_chunk_id = 1;
                }
                break;
            case 38:
                st = mk_json_parse_bool(&cur, &out->chunk_layout_unknown);
                break;
            case 39:
                st = mk_json_parse_i64_array(&cur, &out->constituent_memory_ids, &out->constituent_memory_ids_len);
                break;
            case 40:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_u32(&cur, &out->captured_token_origin);
                    if (st == MK_OK) out->has_captured_token_origin = 1;
                }
                break;
            case 41:
                if (!mk_json_try_null(&cur)) {
                    st = mk_json_parse_base_fingerprint_obj(&cur, &out->base_fingerprint);
                    if (st == MK_OK) out->has_base_fingerprint = 1;
                }
                break;
            default:
                st = MK_ERR_SECURITY;
                break;
        }
        if (st != MK_OK) {
            mk_manifest_free(out);
            return st;
        }

        mk_json_skip_ws(&cur);
        if (cur.pos >= cur.len) {
            mk_manifest_free(out);
            return MK_ERR_TRUNCATED;
        }
        if (cur.s[cur.pos] == '}') {
            cur.pos += 1u;
            break;
        }
        if (cur.s[cur.pos] != ',') {
            mk_manifest_free(out);
            return MK_ERR_BAD_HEADER;
        }
        cur.pos += 1u;
    }

    mk_json_skip_ws(&cur);
    if (cur.pos != cur.len) {
        mk_manifest_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    if ((seen & REQUIRED_MASK) != REQUIRED_MASK) {
        mk_manifest_free(out);
        return MK_ERR_BAD_HEADER;
    }
    if (out->has_base_fingerprint) {
        st = mk_base_fingerprint_validate(&out->base_fingerprint, 0);
        if (st != MK_OK) {
            mk_manifest_free(out);
            return st;
        }
    }
    return MK_OK;
}

static mk_status_t mk_jbuf_push_u64_dec(mk_buf_t *b, uint64_t v) {
    char digits[24];
    size_t n = 0u, k;
    char rev[24];
    if (v == 0u) {
        return mk_jbuf_push_ch(b, '0', MK_MAX_MANIFEST_BYTES);
    }
    while (v > 0u) {
        digits[n++] = (char)('0' + (v % 10u));
        v /= 10u;
    }
    for (k = 0u; k < n; ++k) {
        rev[k] = digits[n - 1u - k];
    }
    return mk_jbuf_push(b, rev, n, MK_MAX_MANIFEST_BYTES);
}

static mk_status_t mk_jbuf_push_i64_dec(mk_buf_t *b, int64_t v) {
    uint64_t mag;
    mk_status_t st;
    if (v >= 0) {
        return mk_jbuf_push_u64_dec(b, (uint64_t)v);
    }
    st = mk_jbuf_push_ch(b, '-', MK_MAX_MANIFEST_BYTES);
    if (st != MK_OK) {
        return st;
    }
    mag = (v == INT64_MIN) ? ((uint64_t)INT64_MAX + 1u) : (uint64_t)(-v);
    return mk_jbuf_push_u64_dec(b, mag);
}

static mk_status_t mk_jbuf_push_json_str(mk_buf_t *b, const mk_str_t *s) {
    static const char HEX[16] = {
        '0', '1', '2', '3', '4', '5', '6', '7',
        '8', '9', 'a', 'b', 'c', 'd', 'e', 'f'
    };
    mk_status_t st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    size_t i;
    if (st != MK_OK) {
        return st;
    }
    if (s != NULL && s->ptr != NULL) {
        for (i = 0u; i < s->len && st == MK_OK; ++i) {
            uint8_t c = (uint8_t)s->ptr[i];
            if (c == '"') st = mk_jbuf_push_lit(b, "\\\"", MK_MAX_MANIFEST_BYTES);
            else if (c == '\\') st = mk_jbuf_push_lit(b, "\\\\", MK_MAX_MANIFEST_BYTES);
            else if (c == '\b') st = mk_jbuf_push_lit(b, "\\b", MK_MAX_MANIFEST_BYTES);
            else if (c == '\f') st = mk_jbuf_push_lit(b, "\\f", MK_MAX_MANIFEST_BYTES);
            else if (c == '\n') st = mk_jbuf_push_lit(b, "\\n", MK_MAX_MANIFEST_BYTES);
            else if (c == '\r') st = mk_jbuf_push_lit(b, "\\r", MK_MAX_MANIFEST_BYTES);
            else if (c == '\t') st = mk_jbuf_push_lit(b, "\\t", MK_MAX_MANIFEST_BYTES);
            else if (c < 0x20u) {
                char uesc[6];
                uesc[0] = '\\'; uesc[1] = 'u'; uesc[2] = '0'; uesc[3] = '0';
                uesc[4] = HEX[(c >> 4u) & 0x0Fu];
                uesc[5] = HEX[c & 0x0Fu];
                st = mk_jbuf_push(b, uesc, 6u, MK_MAX_MANIFEST_BYTES);
            } else {
                st = mk_jbuf_push(b, &c, 1u, MK_MAX_MANIFEST_BYTES);
            }
        }
    }
    if (st == MK_OK) {
        st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    }
    return st;
}

static mk_status_t mk_jbuf_push_key(mk_buf_t *b, int *first, const char *key) {
    mk_status_t st = MK_OK;
    if (!(*first)) {
        st = mk_jbuf_push_ch(b, ',', MK_MAX_MANIFEST_BYTES);
    }
    *first = 0;
    if (st == MK_OK) st = mk_jbuf_push_ch(b, '"', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_lit(b, key, MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_lit(b, "\":", MK_MAX_MANIFEST_BYTES);
    return st;
}

static mk_status_t mk_jbuf_push_base_fingerprint(
    mk_buf_t *b, const mk_base_fingerprint_t *fp) {
    int first = 1;
    size_t i;
    mk_status_t st = mk_jbuf_push_ch(b, '{', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK && fp->has_schema) {
        st = mk_jbuf_push_key(b, &first, "schema");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->schema);
    }
    if (st == MK_OK && fp->has_base_model_name_or_path) {
        st = mk_jbuf_push_key(b, &first, "base_model_name_or_path");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->base_model_name_or_path);
    }
    if (st == MK_OK && fp->has_vo_basis_sha256) {
        st = mk_jbuf_push_key(b, &first, "vo_basis_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->vo_basis_sha256);
    }
    if (st == MK_OK && fp->has_is_oscar_rv_folded) {
        st = mk_jbuf_push_key(b, &first, "is_oscar_rv_folded");
        if (st == MK_OK) st = mk_jbuf_push_lit(b, fp->is_oscar_rv_folded ? "true" : "false", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && fp->has_rotation_kind) {
        st = mk_jbuf_push_key(b, &first, "rotation_kind");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->rotation_kind);
    }
    if (st == MK_OK && fp->has_rotation_layers) {
        st = mk_jbuf_push_key(b, &first, "rotation_layers");
        if (st == MK_OK) st = mk_jbuf_push_ch(b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < fp->rotation_layers_len && st == MK_OK; ++i) {
            if (i > 0u) st = mk_jbuf_push_ch(b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(b, (uint64_t)fp->rotation_layers[i]);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && fp->has_rotation_sha256) {
        st = mk_jbuf_push_key(b, &first, "rotation_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(b, &fp->rotation_sha256);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(b, '}', MK_MAX_MANIFEST_BYTES);
    return st;
}

MK_API mk_status_t mk_manifest_canonical_signing_json(
    const mk_manifest_t *m, uint8_t **out_json, size_t *out_len) {
    mk_buf_t b;
    int first = 1;
    size_t i;
    mk_status_t st;

    if (out_json != NULL) {
        *out_json = NULL;
    }
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (m == NULL || out_json == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }

    memset(&b, 0, sizeof(b));
    st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);

    /* Exact canonical MemoryPageManifest field order (omitting manifest_hmac_hex). */
    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "memory_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->memory_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "revision_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->revision_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "parent_id");
    if (st == MK_OK) {
        st = m->has_parent_id ? mk_jbuf_push_i64_dec(&b, m->parent_id)
                              : mk_jbuf_push_lit(&b, "null", MK_MAX_MANIFEST_BYTES);
    }

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "lineage_id");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->lineage_id);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "principal_scope");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->principal_scope[0]);
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->principal_scope[1]);
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "policy_generation");
    if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->policy_generation);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "transaction_generation");
    if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->transaction_generation);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "valid_from_ts");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->valid_from_ts);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "valid_to_ts");
    if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->valid_to_ts);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "content_hash");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->content_hash);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "source_byte_ranges");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->source_byte_ranges_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->source_byte_ranges[i].first);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->source_byte_ranges[i].second);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "tokenizer_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->tokenizer_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "token_ids");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->token_ids_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->token_ids[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "byte_token_map");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->byte_token_map_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->byte_token_map[i].first);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->byte_token_map[i].second);
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "embedder_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->embedder_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "representation_kind");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->representation_kind);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "model_fingerprint");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->model_fingerprint);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "adapter_fingerprint");
    if (st == MK_OK) {
        st = m->has_adapter_fingerprint ? mk_jbuf_push_json_str(&b, &m->adapter_fingerprint)
                                        : mk_jbuf_push_lit(&b, "null", MK_MAX_MANIFEST_BYTES);
    }

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "layer_set");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->layer_set_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->layer_set[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "shape");
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
    for (i = 0u; i < m->shape_len && st == MK_OK; ++i) {
        if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, m->shape[i]);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "dtype");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->dtype);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "quantization");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->quantization);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "position_contract");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->position_contract);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "payload_reference");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->payload_reference);

    if (st == MK_OK) st = mk_jbuf_push_key(&b, &first, "checksum");
    if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->checksum);

    /* Optional fields (manifest_hmac_hex intentionally omitted from signing bytes). */
    if (st == MK_OK && m->has_manifest_schema) {
        st = mk_jbuf_push_key(&b, &first, "manifest_schema");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->manifest_schema);
    }
    if (st == MK_OK && m->ordered_revisions_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "ordered_revisions");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->ordered_revisions_len && st == MK_OK; ++i) {
            const mk_ordered_revision_t *r = &m->ordered_revisions[i];
            int rf = 1;
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "memory_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->memory_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "revision_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->revision_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "lineage_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->lineage_id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "content_hash");
            if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &r->content_hash);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "valid_from_ts");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->valid_from_ts);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "valid_to_ts");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->valid_to_ts);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &rf, "repo_id");
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, r->repo_id);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_prefix_token_sha256) {
        st = mk_jbuf_push_key(&b, &first, "prefix_token_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->prefix_token_sha256);
    }
    if (st == MK_OK && m->has_n_pos) {
        st = mk_jbuf_push_key(&b, &first, "n_pos");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->n_pos);
    }
    if (st == MK_OK && m->has_tmax) {
        st = mk_jbuf_push_key(&b, &first, "tmax");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->tmax);
    }
    if (st == MK_OK && m->has_enable_thinking) {
        st = mk_jbuf_push_key(&b, &first, "enable_thinking");
        if (st == MK_OK) st = mk_jbuf_push_lit(&b, m->enable_thinking ? "true" : "false", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_separator) {
        st = mk_jbuf_push_key(&b, &first, "separator");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->separator);
    }
    if (st == MK_OK && m->has_family) {
        st = mk_jbuf_push_key(&b, &first, "family");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->family);
    }
    if (st == MK_OK && m->has_question_sha256) {
        st = mk_jbuf_push_key(&b, &first, "question_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->question_sha256);
    }
    if (st == MK_OK && m->has_system_prompt_sha256) {
        st = mk_jbuf_push_key(&b, &first, "system_prompt_sha256");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->system_prompt_sha256);
    }
    if (st == MK_OK && m->chunk_spans_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "chunk_spans");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->chunk_spans_len && st == MK_OK; ++i) {
            const mk_chunk_span_t *cs = &m->chunk_spans[i];
            int cf = 1;
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '{', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "id");
            if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &cs->id);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "start");
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)cs->start);
            if (st == MK_OK) st = mk_jbuf_push_key(&b, &cf, "end");
            if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)cs->end);
            if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_rank0_chunk_id) {
        st = mk_jbuf_push_key(&b, &first, "rank0_chunk_id");
        if (st == MK_OK) st = mk_jbuf_push_json_str(&b, &m->rank0_chunk_id);
    }
    if (st == MK_OK && m->chunk_layout_unknown != 0u) {
        st = mk_jbuf_push_key(&b, &first, "chunk_layout_unknown");
        if (st == MK_OK) st = mk_jbuf_push_lit(&b, "true", MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->constituent_memory_ids_len > 0u) {
        st = mk_jbuf_push_key(&b, &first, "constituent_memory_ids");
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, '[', MK_MAX_MANIFEST_BYTES);
        for (i = 0u; i < m->constituent_memory_ids_len && st == MK_OK; ++i) {
            if (i > 0u) st = mk_jbuf_push_ch(&b, ',', MK_MAX_MANIFEST_BYTES);
            if (st == MK_OK) st = mk_jbuf_push_i64_dec(&b, m->constituent_memory_ids[i]);
        }
        if (st == MK_OK) st = mk_jbuf_push_ch(&b, ']', MK_MAX_MANIFEST_BYTES);
    }
    if (st == MK_OK && m->has_captured_token_origin) {
        st = mk_jbuf_push_key(&b, &first, "captured_token_origin");
        if (st == MK_OK) st = mk_jbuf_push_u64_dec(&b, (uint64_t)m->captured_token_origin);
    }
    if (st == MK_OK && m->has_base_fingerprint) {
        st = mk_jbuf_push_key(&b, &first, "base_fingerprint");
        if (st == MK_OK) st = mk_jbuf_push_base_fingerprint(&b, &m->base_fingerprint);
    }
    if (st == MK_OK) st = mk_jbuf_push_ch(&b, '}', MK_MAX_MANIFEST_BYTES);
    if (st != MK_OK) {
        free(b.data);
        return st;
    }
    *out_json = b.data;
    *out_len = b.len;
    return MK_OK;
}

MK_API mk_status_t mk_verify_manifest_json_hmac(
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *key, size_t key_len) {
    mk_manifest_t m;
    uint8_t *canon = NULL;
    size_t canon_len = 0u;
    uint8_t tag_bytes[MK_SHA256_BYTES];
    uint8_t actual_mac[MK_SHA256_BYTES];
    mk_status_t st;

    if (manifest_json == NULL || manifest_len == 0u || key == NULL || key_len == 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_manifest_parse(manifest_json, manifest_len, &m);
    if (st != MK_OK) {
        return st;
    }
    if (!m.has_manifest_hmac_hex || !mk_str_decode_hex32(&m.manifest_hmac_hex, tag_bytes)) {
        mk_manifest_free(&m);
        return MK_ERR_HMAC_MISMATCH;
    }
    st = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
    mk_manifest_free(&m);
    if (st != MK_OK) {
        mk_secure_zero(tag_bytes, sizeof(tag_bytes));
        return st;
    }
    st = mk_hmac_sha256(key, key_len, canon, canon_len, actual_mac);
    free(canon);
    if (st == MK_OK) {
        st = mk_ct_eq(actual_mac, tag_bytes, MK_SHA256_BYTES) ? MK_OK : MK_ERR_HMAC_MISMATCH;
    }
    mk_secure_zero(actual_mac, sizeof(actual_mac));
    mk_secure_zero(tag_bytes, sizeof(tag_bytes));
    return st;
}

MK_API mk_status_t mk_verify_manifest_bundle_prehashed(
    const uint8_t *page_bytes, size_t page_len,
    int has_page_crc32, uint32_t page_crc32,
    const uint8_t *page_sha256_or_null,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest) {
    mk_manifest_t m;
    mk_hybrid_envelope_t hyb_env;
    int have_hyb_env = 0;
    int need_manifest;
    int require_binding;
    mk_status_t st;

    if (out_manifest != NULL) {
        memset(out_manifest, 0, sizeof(*out_manifest));
    }
    if (page_bytes == NULL || policy == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (has_raw_sidecar && raw_bytes == NULL && raw_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }

    if (policy->check_crc32) {
        uint32_t act_crc = has_page_crc32 ? page_crc32 : mk_crc32(page_bytes, page_len);
        if (act_crc != policy->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (policy->expected_page_sha256 != NULL) {
        uint8_t exp_d[MK_SHA256_BYTES], act_d[MK_SHA256_BYTES];
        const uint8_t *actual_ptr;
        if (!mk_cstr_decode_hex32_trimmed(policy->expected_page_sha256, exp_d)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        if (page_sha256_or_null != NULL) {
            actual_ptr = page_sha256_or_null;
        } else {
            mk_sha256(page_bytes, page_len, act_d);
            actual_ptr = act_d;
        }
        if (!mk_ct_eq(actual_ptr, exp_d, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    /* Binary hybrid envelope verification when policy->is_hybrid_page != 0 (spec/SECURITY.md §2). */
    if (policy->is_hybrid_page) {
        uint8_t exp_d[MK_FINGERPRINT_BYTES];
        st = mk_hybrid_envelope_decode(page_bytes, page_len, &hyb_env);
        if (st != MK_OK) {
            return st;
        }
        have_hyb_env = 1;
        if (policy->expected_model_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_model_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_tokenizer_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_tokenizer_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_adapter_fingerprint != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_adapter_fingerprint, exp_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
        if (policy->expected_prefix_token_sha256 != NULL) {
            if (!mk_cstr_decode_hex32_trimmed(policy->expected_prefix_token_sha256, exp_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, exp_d, MK_FINGERPRINT_BYTES)) {
                return MK_ERR_SECURITY;
            }
        }
    }

    need_manifest = (policy->require_manifest != 0) ||
                    (policy->hmac_key != NULL) ||
                    (policy->require_checksum != 0) ||
                    (policy->require_system_prompt_sha256 != 0) ||
                    (policy->expected_system_prompt_sha256 != NULL) ||
                    (policy->require_base_fingerprint != 0) ||
                    (policy->expected_vo_basis_sha256 != NULL) ||
                    (policy->check_is_oscar_rv_folded != 0) ||
                    (!have_hyb_env && policy->expected_model_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_tokenizer_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_adapter_fingerprint != NULL) ||
                    (!have_hyb_env && policy->expected_prefix_token_sha256 != NULL) ||
                    (policy->check_principal_scope != 0) ||
                    (policy->check_min_policy_generation != 0) ||
                    (policy->check_min_transaction_generation != 0) ||
                    (policy->check_valid_ts != 0);

    if (manifest_json == NULL || manifest_len == 0u) {
        return need_manifest ? MK_ERR_SECURITY : MK_OK;
    }

    st = mk_manifest_parse(manifest_json, manifest_len, &m);
    if (st != MK_OK) {
        return st;
    }

    if (m.has_enable_thinking && m.enable_thinking != 0u) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->is_hybrid_page && m.has_captured_token_origin && m.captured_token_origin != 0u) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }

    if (policy->hmac_key != NULL) {
        uint8_t *canon = NULL;
        size_t canon_len = 0u;
        uint8_t tag_d[MK_SHA256_BYTES], act_mac[MK_SHA256_BYTES];
        if (policy->hmac_key_len == 0u) {
            mk_manifest_free(&m);
            return MK_ERR_INVALID_ARG;
        }
        if (!m.has_manifest_hmac_hex || !mk_str_decode_hex32(&m.manifest_hmac_hex, tag_d)) {
            mk_manifest_free(&m);
            return MK_ERR_HMAC_MISMATCH;
        }
        st = mk_manifest_canonical_signing_json(&m, &canon, &canon_len);
        if (st != MK_OK) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            mk_manifest_free(&m);
            return st;
        }
        st = mk_hmac_sha256(policy->hmac_key, policy->hmac_key_len, canon, canon_len, act_mac);
        free(canon);
        if (st != MK_OK || !mk_ct_eq(act_mac, tag_d, MK_SHA256_BYTES)) {
            mk_secure_zero(tag_d, sizeof(tag_d));
            mk_secure_zero(act_mac, sizeof(act_mac));
            mk_manifest_free(&m);
            return (st != MK_OK) ? st : MK_ERR_HMAC_MISMATCH;
        }
        mk_secure_zero(tag_d, sizeof(tag_d));
        mk_secure_zero(act_mac, sizeof(act_mac));
    }

    require_binding = (policy->require_checksum != 0) || (policy->hmac_key != NULL);
    if (require_binding) {
        uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
        uint8_t act_raw[MK_SHA256_BYTES], act_comb[MK_SHA256_BYTES];
        mk_sha256_ctx_t rctx, cctx;
        uint8_t sep = 0x01u;
        if (!mk_str_decode_hex32(&m.content_hash, exp_ch) ||
            !mk_str_decode_hex32(&m.checksum, exp_cs)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (!has_raw_sidecar) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        mk_sha256_init(&rctx);
        if (raw_bytes != NULL && raw_len > 0u) {
            mk_sha256_update(&rctx, raw_bytes, raw_len);
        }
        cctx = rctx;
        mk_sha256_final(&rctx, act_raw);
        if (!mk_ct_eq(act_raw, exp_ch, MK_SHA256_BYTES)) {
            mk_secure_zero(&cctx, sizeof(cctx));
            mk_manifest_free(&m);
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256_update(&cctx, &sep, 1u);
        if (page_len > 0u) {
            mk_sha256_update(&cctx, page_bytes, page_len);
        }
        mk_sha256_final(&cctx, act_comb);
        if (!mk_ct_eq(act_comb, exp_cs, MK_SHA256_BYTES)) {
            mk_manifest_free(&m);
            return MK_ERR_DIGEST_MISMATCH;
        }
    } else if (m.content_hash.len > 0u || m.checksum.len > 0u) {
        uint8_t exp_ch[MK_SHA256_BYTES], exp_cs[MK_SHA256_BYTES];
        uint8_t act_d[MK_SHA256_BYTES];
        mk_sha256_ctx_t rctx;
        int check_ch = (m.content_hash.len > 0u);
        int check_cs = (m.checksum.len > 0u);
        if (!has_raw_sidecar) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (check_ch && !mk_str_decode_hex32(&m.content_hash, exp_ch)) {
            mk_manifest_free(&m);
            return MK_ERR_DIGEST_MISMATCH;
        }
        if (check_cs && !mk_str_decode_hex32(&m.checksum, exp_cs)) {
            mk_manifest_free(&m);
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256_init(&rctx);
        if (raw_bytes != NULL && raw_len > 0u) {
            mk_sha256_update(&rctx, raw_bytes, raw_len);
        }
        if (check_ch) {
            mk_sha256_ctx_t tmp_ctx = rctx;
            mk_sha256_final(&tmp_ctx, act_d);
            if (!mk_ct_eq(act_d, exp_ch, MK_SHA256_BYTES)) {
                mk_secure_zero(&rctx, sizeof(rctx));
                mk_manifest_free(&m);
                return MK_ERR_DIGEST_MISMATCH;
            }
        }
        if (check_cs) {
            uint8_t sep = 0x01u;
            mk_sha256_update(&rctx, &sep, 1u);
            if (page_len > 0u) {
                mk_sha256_update(&rctx, page_bytes, page_len);
            }
            mk_sha256_final(&rctx, act_d);
            if (!mk_ct_eq(act_d, exp_cs, MK_SHA256_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_DIGEST_MISMATCH;
            }
        } else {
            mk_secure_zero(&rctx, sizeof(rctx));
        }
    }

    /* Authenticated manifest system_prompt_sha256 provenance */
    if (policy->require_system_prompt_sha256 || policy->expected_system_prompt_sha256 != NULL) {
        uint8_t tmp_d[MK_SHA256_BYTES];
        if (!m.has_system_prompt_sha256 || !mk_str_decode_hex32(&m.system_prompt_sha256, tmp_d)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (policy->expected_system_prompt_sha256 != NULL &&
            !mk_str_ct_eq_cstr_hex32(&m.system_prompt_sha256, policy->expected_system_prompt_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Authenticated manifest base_fingerprint provenance (vo_basis_sha256 + fold state) */
    if (policy->require_base_fingerprint || policy->expected_vo_basis_sha256 != NULL) {
        uint8_t tmp_d[MK_SHA256_BYTES];
        if (!m.has_base_fingerprint || !m.base_fingerprint.has_vo_basis_sha256 ||
            !mk_str_decode_hex32(&m.base_fingerprint.vo_basis_sha256, tmp_d)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (policy->expected_vo_basis_sha256 != NULL &&
            !mk_str_ct_eq_cstr_hex32(&m.base_fingerprint.vo_basis_sha256, policy->expected_vo_basis_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_is_oscar_rv_folded) {
        if (!m.has_base_fingerprint || !m.base_fingerprint.has_is_oscar_rv_folded ||
            (m.base_fingerprint.is_oscar_rv_folded != 0u) != (policy->expected_is_oscar_rv_folded != 0)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Cross-check manifest fields against binary hybrid envelope when policy->is_hybrid_page != 0 */
    if (have_hyb_env) {
        uint8_t m_d[MK_FINGERPRINT_BYTES];
        if (m.has_n_pos && m.n_pos != hyb_env.n_pos) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (m.has_tmax && m.tmax != hyb_env.tmax) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
        if (m.has_family) {
            const char *exp_fam = (memcmp(hyb_env.magic, "MHSP", 4u) == 0) ? "qwen4" : "cascade";
            if (!mk_str_ct_eq_cstr(&m.family, exp_fam)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.model_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.model_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.model_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.tokenizer_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.tokenizer_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.tokenizer_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.has_adapter_fingerprint && m.adapter_fingerprint.len > 0u) {
            if (!mk_str_decode_hex32(&m.adapter_fingerprint, m_d) ||
                !mk_ct_eq(hyb_env.adapter_fingerprint, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
        if (m.has_prefix_token_sha256) {
            if (!mk_str_decode_hex32(&m.prefix_token_sha256, m_d) ||
                !mk_ct_eq(hyb_env.prefix_token_sha256, m_d, MK_FINGERPRINT_BYTES)) {
                mk_manifest_free(&m);
                return MK_ERR_SECURITY;
            }
        }
    }

    /* Model / tokenizer / adapter / prefix identities */
    if (policy->expected_model_fingerprint != NULL &&
        !mk_str_ct_eq_cstr(&m.model_fingerprint, policy->expected_model_fingerprint)) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->expected_tokenizer_fingerprint != NULL &&
        !mk_str_ct_eq_cstr(&m.tokenizer_fingerprint, policy->expected_tokenizer_fingerprint)) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->expected_adapter_fingerprint != NULL) {
        if (!m.has_adapter_fingerprint ||
            !mk_str_ct_eq_cstr(&m.adapter_fingerprint, policy->expected_adapter_fingerprint)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->expected_prefix_token_sha256 != NULL) {
        if (!m.has_prefix_token_sha256 ||
            !mk_str_ct_eq_cstr_hex32(&m.prefix_token_sha256, policy->expected_prefix_token_sha256)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    /* Tenant authorization & validity window */
    if (policy->check_principal_scope) {
        if (m.principal_scope[0] != policy->expected_principal_scope[0] ||
            m.principal_scope[1] != policy->expected_principal_scope[1]) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }
    if (policy->check_min_policy_generation && m.policy_generation < policy->min_policy_generation) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->check_min_transaction_generation &&
        m.transaction_generation < policy->min_transaction_generation) {
        mk_manifest_free(&m);
        return MK_ERR_SECURITY;
    }
    if (policy->check_valid_ts) {
        if (policy->current_unix_ts < m.valid_from_ts ||
            (m.valid_to_ts > 0 && policy->current_unix_ts > m.valid_to_ts)) {
            mk_manifest_free(&m);
            return MK_ERR_SECURITY;
        }
    }

    if (out_manifest != NULL) {
        *out_manifest = m;
    } else {
        mk_manifest_free(&m);
    }
    return MK_OK;
}

MK_API mk_status_t mk_verify_manifest_bundle(
    const uint8_t *page_bytes, size_t page_len,
    const uint8_t *manifest_json, size_t manifest_len,
    const uint8_t *raw_bytes, size_t raw_len,
    int has_raw_sidecar,
    const mk_bundle_policy_t *policy,
    mk_manifest_t *out_manifest) {
    return mk_verify_manifest_bundle_prehashed(
        page_bytes, page_len, 0, 0u, NULL,
        manifest_json, manifest_len,
        raw_bytes, raw_len, has_raw_sidecar,
        policy, out_manifest);
}

static void mk_sha256_update_trimmed_lower(mk_sha256_ctx_t *ctx, const char *s) {
    size_t start = 0u, end, k;
    if (s == NULL) {
        return;
    }
    end = strlen(s);
    while (start < end && mk_json_is_ws((uint8_t)s[start])) {
        ++start;
    }
    while (end > start && mk_json_is_ws((uint8_t)s[end - 1u])) {
        --end;
    }
    for (k = start; k < end; ++k) {
        uint8_t c = (uint8_t)s[k];
        if (c >= 'A' && c <= 'Z') {
            c = (uint8_t)(c + ('a' - 'A'));
        }
        mk_sha256_update(ctx, &c, 1u);
    }
}

MK_API mk_status_t mk_derive_cache_salt(
    const char *tenant_id,
    uint32_t pos_offset,
    const char *system_prompt_sha256,
    const char *base_fingerprint_hex,
    const char *const *page_sha256s,
    size_t n_pages,
    char out_salt[MK_CACHE_SALT_BUF_LEN]) {
    mk_sha256_ctx_t ctx;
    uint8_t nul = 0u;
    uint8_t le_pos[4];
    uint8_t dig[MK_SHA256_BYTES];
    size_t i;

    if (out_salt != NULL) {
        out_salt[0] = '\0';
    }
    if (tenant_id == NULL || out_salt == NULL || (n_pages > 0u && page_sha256s == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    for (i = 0u; i < n_pages; ++i) {
        if (page_sha256s[i] == NULL) {
            return MK_ERR_INVALID_ARG;
        }
    }

    mk_write_u32_le(le_pos, pos_offset);
    mk_sha256_init(&ctx);
    mk_sha256_update(&ctx, (const uint8_t *)"mongrelkv:salt_v1:", 18u);
    mk_sha256_update(&ctx, (const uint8_t *)tenant_id, strlen(tenant_id));
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update(&ctx, le_pos, 4u);
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update_trimmed_lower(&ctx, system_prompt_sha256);
    mk_sha256_update(&ctx, &nul, 1u);
    mk_sha256_update_trimmed_lower(&ctx, base_fingerprint_hex);
    for (i = 0u; i < n_pages; ++i) {
        mk_sha256_update(&ctx, &nul, 1u);
        mk_sha256_update_trimmed_lower(&ctx, page_sha256s[i]);
    }
    mk_sha256_final(&ctx, dig);

    memcpy(out_salt, MK_MONGRELKV_SALT_PREFIX, 10u);
    mk_hex_encode(dig, MK_SHA256_BYTES, out_salt + 10u);
    return MK_OK;
}

MK_API mk_status_t mk_escape_standard_cache_salt(
    const char *raw_salt,
    char *out_buf, size_t out_cap, size_t *out_len) {
    size_t raw_len, need;
    int needs_escape;
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (out_buf != NULL && out_cap > 0u) {
        out_buf[0] = '\0';
    }
    if (raw_salt == NULL || out_buf == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    raw_len = strlen(raw_salt);
    needs_escape = (raw_len >= 10u && memcmp(raw_salt, MK_MONGRELKV_SALT_PREFIX, 10u) == 0) ? 1 : 0;
    need = raw_len + (needs_escape ? 9u : 0u);
    if (out_cap <= need) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    if (needs_escape) {
        memcpy(out_buf, MK_STANDARD_SALT_ESCAPE_PREFIX, 9u);
        memcpy(out_buf + 9u, raw_salt, raw_len + 1u);
    } else {
        memcpy(out_buf, raw_salt, raw_len + 1u);
    }
    if (out_len != NULL) {
        *out_len = need;
    }
    return MK_OK;
}

MK_API mk_status_t mk_combined_page_checksum(
    const uint8_t *raw, size_t raw_len,
    const uint8_t *page, size_t page_len,
    uint8_t out_digest[MK_SHA256_BYTES]) {
    mk_sha256_ctx_t ctx;
    uint8_t sep;
    if (out_digest == NULL ||
        (raw == NULL && raw_len > 0u) ||
        (page == NULL && page_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    sep = (page != NULL) ? 0x01u : 0x00u;
    mk_sha256_init(&ctx);
    if (raw != NULL && raw_len > 0u) {
        mk_sha256_update(&ctx, raw, raw_len);
    }
    mk_sha256_update(&ctx, &sep, 1u);
    if (page != NULL && page_len > 0u) {
        mk_sha256_update(&ctx, page, page_len);
    }
    mk_sha256_final(&ctx, out_digest);
    return MK_OK;
}

MK_API mk_status_t mk_verify_page_security(
    const uint8_t *page_bytes, size_t page_len,
    const mk_security_expectations_t *exp) {
    if (page_bytes == NULL || exp == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (exp->check_crc32) {
        uint32_t actual_crc = mk_crc32(page_bytes, page_len);
        if (actual_crc != exp->expected_crc32) {
            return MK_ERR_CRC_MISMATCH;
        }
    }
    if (exp->expected_sha256_hex != NULL) {
        uint8_t expected[MK_SHA256_BYTES];
        uint8_t actual[MK_SHA256_BYTES];
        if (mk_hex_decode_32(exp->expected_sha256_hex, expected) != MK_OK) {
            return MK_ERR_DIGEST_MISMATCH;
        }
        mk_sha256(page_bytes, page_len, actual);
        if (!mk_ct_eq(actual, expected, MK_SHA256_BYTES)) {
            return MK_ERR_DIGEST_MISMATCH;
        }
    }
    if (exp->expected_system_prompt_sha256 != NULL) {
        if (exp->observed_system_prompt_sha256 == NULL ||
            !mk_ct_eq_hex32(exp->expected_system_prompt_sha256,
                           exp->observed_system_prompt_sha256)) {
            return MK_ERR_SECURITY;
        }
    }
    if (exp->expected_base_fingerprint_hex != NULL) {
        if (exp->observed_base_fingerprint_hex == NULL ||
            !mk_ct_eq_hex32(exp->expected_base_fingerprint_hex,
                           exp->observed_base_fingerprint_hex)) {
            return MK_ERR_SECURITY;
        }
    }
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * IEEE-754 FP16 / BF16 <-> FP32 & Round-Ties-Even
 * -------------------------------------------------------------------------- */

static float mk_round_ties_even_f32(float x) {
    float f, diff, half_f;
    if (fabsf(x) >= 8388608.0f) {
        return x;
    }
    f = floorf(x);
    diff = x - f;
    if (diff > 0.5f) {
        return f + 1.0f;
    }
    if (diff < 0.5f) {
        return f;
    }
    half_f = f * 0.5f;
    if (floorf(half_f) == half_f) {
        return f;
    }
    return f + 1.0f;
}

MK_API float mk_bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16u;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

MK_API mk_status_t mk_bf16_to_f32_finite(uint16_t bits, float *out) {
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = mk_bf16_to_f32(bits);
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_bf16_finite(float val, uint16_t *out) {
    uint32_t u = 0u;
    uint32_t rounding_bias;
    uint16_t bits;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&u, &val, sizeof(u));
    rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    bits = (uint16_t)((u + rounding_bias) >> 16u);
    if ((bits & 0x7F80u) == 0x7F80u) {
        return MK_ERR_NON_FINITE;
    }
    *out = bits;
    return MK_OK;
}

MK_API float mk_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h >> 15u)) << 31u;
    uint32_t exp  = ((uint32_t)(h >> 10u)) & 0x1Fu;
    uint32_t frac = ((uint32_t)h) & 0x03FFu;
    uint32_t bits;
    float f = 0.0f;

    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 0u;
            uint32_t fl = frac;
            while ((fl & 0x0400u) == 0u) {
                fl <<= 1u;
                e += 1u;
            }
            fl &= 0x03FFu;
            bits = sign | ((127u - 15u + 1u - e) << 23u) | (fl << 13u);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (frac << 13u);
    }
    memcpy(&f, &bits, sizeof(f));
    return f;
}

MK_API mk_status_t mk_f16_to_f32_finite(uint16_t bits, float *out) {
    float v;
    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((bits & 0x7C00u) == 0x7C00u) {
        return MK_ERR_NON_FINITE;
    }
    v = mk_f16_to_f32(bits);
    if (!isfinite(v)) {
        return MK_ERR_NON_FINITE;
    }
    *out = v;
    return MK_OK;
}

MK_API mk_status_t mk_f32_to_f16_finite(float val, uint16_t *out) {
    uint32_t bits = 0u;
    uint16_t sign;
    int32_t exp;
    uint32_t frac;
    int32_t unb;
    uint16_t h_exp;
    uint16_t h_frac;
    uint32_t rem;

    if (out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!isfinite(val)) {
        return MK_ERR_NON_FINITE;
    }
    memcpy(&bits, &val, sizeof(bits));
    sign = (uint16_t)(((bits >> 31u) & 1u) << 15u);
    exp  = (int32_t)((bits >> 23u) & 0xFFu);
    frac = bits & 0x007FFFFFu;

    unb = exp - 127 + 15;
    if (unb >= 0x1F) {
        return MK_ERR_NON_FINITE;
    }
    if (unb <= 0) {
        uint32_t mant;
        unsigned int shift;
        uint32_t half_lsb;
        uint32_t rem_mask;
        uint32_t out_mant;
        if (unb < -10) {
            *out = sign;
            return MK_OK;
        }
        mant = frac | 0x00800000u;
        shift = (unsigned int)(14 - unb);
        half_lsb = 1u << (shift - 1u);
        rem_mask = (1u << shift) - 1u;
        out_mant = mant >> shift;
        rem = mant & rem_mask;
        if (rem > half_lsb || (rem == half_lsb && (out_mant & 1u) == 1u)) {
            out_mant += 1u;
        }
        *out = (uint16_t)(sign | (uint16_t)out_mant);
        return MK_OK;
    }
    h_exp = (uint16_t)unb;
    h_frac = (uint16_t)(frac >> 13u);
    rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_frac & 1u) == 1u)) {
        h_frac = (uint16_t)(h_frac + 1u);
        if (h_frac == 0x0400u) {
            h_frac = 0u;
            h_exp = (uint16_t)(h_exp + 1u);
            if (h_exp >= 0x1Fu) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    *out = (uint16_t)(sign | (uint16_t)(h_exp << 10u) | h_frac);
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * MKKV v1 / v2 Codec
 * -------------------------------------------------------------------------- */

static const uint16_t MK_SCOPE_LAYERS_FULL_0_23[24] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
static const uint16_t MK_SCOPE_LAYERS_TOP_17_23[7]     = { 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_22_23[2]   = { 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_DONOR_23_ONLY[1] = { 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_5_11_17_23[4] = { 5, 11, 17, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_22[5]    = { 5, 11, 17, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_FA_PLUS_TOP17[9] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
static const uint16_t MK_SCOPE_LAYERS_TOP_11_23[13]    = {
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};

MK_API int mk_mkkv_is_global_layer(uint16_t layer_id) {
    return (layer_id == 5u || layer_id == 11u || layer_id == 17u || layer_id == 23u ||
            layer_id == 29u || layer_id == 35u || layer_id == 41u) ? 1 : 0;
}

MK_API mk_status_t mk_mkkv_scope_layers(
    mk_mkkv_scope_t scope, const uint16_t **out_layers, size_t *out_count) {
    if (out_layers != NULL) {
        *out_layers = NULL;
    }
    if (out_count != NULL) {
        *out_count = 0u;
    }
    if (out_layers == NULL || out_count == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    switch (scope) {
        case MK_SCOPE_FULL_0_23:
            *out_layers = MK_SCOPE_LAYERS_FULL_0_23;
            *out_count = 24u;
            return MK_OK;
        case MK_SCOPE_TOP_17_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_17_23;
            *out_count = 7u;
            return MK_OK;
        case MK_SCOPE_DONOR_22_23:
            *out_layers = MK_SCOPE_LAYERS_DONOR_22_23;
            *out_count = 2u;
            return MK_OK;
        case MK_SCOPE_DONOR_23_ONLY:
            *out_layers = MK_SCOPE_LAYERS_DONOR_23_ONLY;
            *out_count = 1u;
            return MK_OK;
        case MK_SCOPE_FA_5_11_17_23:
            *out_layers = MK_SCOPE_LAYERS_FA_5_11_17_23;
            *out_count = 4u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_22:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_22;
            *out_count = 5u;
            return MK_OK;
        case MK_SCOPE_FA_PLUS_TOP17:
            *out_layers = MK_SCOPE_LAYERS_FA_PLUS_TOP17;
            *out_count = 9u;
            return MK_OK;
        case MK_SCOPE_TOP_11_23:
            *out_layers = MK_SCOPE_LAYERS_TOP_11_23;
            *out_count = 13u;
            return MK_OK;
        case MK_SCOPE_GENERIC_GLOBAL:
        case MK_SCOPE_GENERIC_MLA:
            /* Dynamic 1..=64 strictly ascending global/MLA layers carried in page descriptors. */
            *out_layers = NULL;
            *out_count = 0u;
            return MK_OK;
    }
    return MK_ERR_BAD_HEADER;
}

static uint16_t mk_mkkv_quant_group_size(mk_mkkv_quant_t q) {
    return (q == MK_MKKV_QUANT_BF16) ? 0u : MK_MKKV_GROUP_SIZE;
}

static mk_status_t mk_mkkv_quant_from_v1_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 0u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 1u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_quant_from_v2_u8(uint8_t v, mk_mkkv_quant_t *out) {
    if (v == 1u) { *out = MK_MKKV_QUANT_BF16; return MK_OK; }
    if (v == 2u) { *out = MK_MKKV_QUANT_INT8_G32; return MK_OK; }
    if (v == 3u) { *out = MK_MKKV_QUANT_INT4_G32; return MK_OK; }
    return MK_ERR_BAD_QUANT;
}

static uint8_t mk_mkkv_quant_to_v2_u8(mk_mkkv_quant_t q) {
    if (q == MK_MKKV_QUANT_BF16) { return 1u; }
    if (q == MK_MKKV_QUANT_INT8_G32) { return 2u; }
    return 3u;
}

static mk_status_t mk_mkkv_expected_layer_lens(
    mk_mkkv_quant_t quant, uint32_t n_tokens, uint16_t n_kv_heads, uint16_t head_dim,
    size_t *out_n_el, size_t *out_data_len, size_t *out_scales_len) {
    uint64_t n_el = 0u;
    uint64_t tmp = 0u;
    if (n_tokens == 0u || n_kv_heads == 0u || head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_tokens, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    *out_n_el = (size_t)n_el;
    if (quant == MK_MKKV_QUANT_BF16) {
        uint64_t dlen = 0u;
        if (!mk_mul_u64(n_el, 2u, &dlen) || dlen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)dlen;
        *out_scales_len = 0u;
        return MK_OK;
    }
    if ((head_dim % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        uint64_t slen = 0u;
        if (!mk_mul_u64(n_el / 32u, 2u, &slen) ||
            n_el > (uint64_t)MK_MAX_PAGE_BYTES ||
            slen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)n_el;
        *out_scales_len = (size_t)slen;
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT4_G32) {
        uint64_t slen = 0u;
        uint64_t dlen = n_el / 2u;
        if ((n_el % 2u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64(n_el / 32u, 2u, &slen) ||
            dlen > (uint64_t)MK_MAX_PAGE_BYTES ||
            slen > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_data_len = (size_t)dlen;
        *out_scales_len = (size_t)slen;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_mkkv_validate_finite_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant) {
    size_t i;
    if (quant == MK_MKKV_QUANT_BF16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7F80u) == 0x7F80u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (quant == MK_MKKV_QUANT_INT8_G32) {
        size_t n_groups = scales_len / 2u;
        size_t g, j;
        if (scales_len != n_groups * 2u || data_len != n_groups * 32u) {
            return MK_ERR_BAD_HEADER;
        }
        for (g = 0u; g < n_groups; ++g) {
            uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
            float scale = 0.0f;
            mk_status_t st;
            if ((s_bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                if (!isfinite((float)q * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    for (i = 0u; i < scales_len; i += 2u) {
        uint16_t s_bits = mk_read_u16_le(scales_f16 + i);
        if ((s_bits & 0x7C00u) == 0x7C00u) {
            return MK_ERR_NON_FINITE;
        }
    }
    return MK_OK;
}

MK_API void mk_mkkv_page_free(mk_mkkv_page_t *page) {
    if (page == NULL) {
        return;
    }
    free(page->layers);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_mkkv_parse(
    const uint8_t *data, size_t len, int strict_bolt_geometry, mk_mkkv_page_t *out) {
    uint16_t version, group_size, n_kv_heads, n_layers, flags;
    uint8_t scope_byte, quant_byte;
    uint32_t n_tokens;
    mk_mkkv_scope_t scope;
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    int is_mla = 0;
    int is_generic_global = 0;
    uint16_t prev_lid = 0u;
    mk_mkkv_quant_t page_quant = MK_MKKV_QUANT_BF16;
    mk_mkkv_layer_view_t *layers = NULL;
    size_t pos = MK_MKKV_HEADER_BYTES;
    uint64_t expanded_fp32_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_MKKV_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MKKV", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }

    version    = mk_read_u16_le(data + 4u);
    scope_byte = data[6u];
    quant_byte = data[7u];
    group_size = mk_read_u16_le(data + 8u);
    n_kv_heads = mk_read_u16_le(data + 10u);
    n_tokens   = mk_read_u32_le(data + 12u);
    n_layers   = mk_read_u16_le(data + 16u);
    flags      = mk_read_u16_le(data + 18u);

    if (flags != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (scope_byte > (uint8_t)MK_SCOPE_GENERIC_MLA) {
        return MK_ERR_BAD_HEADER;
    }
    scope = (mk_mkkv_scope_t)scope_byte;
    is_mla = (scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    is_generic_global = (scope == MK_SCOPE_GENERIC_GLOBAL || is_mla) ? 1 : 0;
    if (is_generic_global) {
        /* strict_bolt_geometry stays exclusively for 24-owning-layer Bolt E4B scopes 0..=7. */
        if (strict_bolt_geometry) {
            return MK_ERR_BAD_HEADER;
        }
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || (size_t)n_layers > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
        exp_count = (size_t)n_layers;
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
        if (n_tokens == 0u || n_kv_heads == 0u || (size_t)n_layers != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    if (version == MK_MKKV_VERSION_V1) {
        st = mk_mkkv_quant_from_v1_u8(quant_byte, &page_quant);
        if (st != MK_OK) {
            return st;
        }
        if (group_size != mk_mkkv_quant_group_size(page_quant)) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (version == MK_MKKV_VERSION_V2) {
        if (quant_byte != MK_MKKV_QUANT_MIXED_V2) {
            return MK_ERR_BAD_QUANT;
        }
        if (group_size != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        return MK_ERR_UNSUPPORTED_VERSION;
    }

    layers = (mk_mkkv_layer_view_t *)calloc(exp_count, sizeof(mk_mkkv_layer_view_t));
    if (layers == NULL) {
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < exp_count; ++i) {
        size_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                ? MK_MKKV_V1_LAYER_DESC_BYTES
                                : MK_MKKV_V2_LAYER_DESC_BYTES;
        size_t desc_end = 0u;
        const uint8_t *d;
        uint16_t lid, head_dim;
        uint8_t is_global;
        int exp_global;
        mk_mkkv_quant_t lq;
        uint32_t k_len, v_len, ks_len, vs_len;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        size_t end_off = 0u;
        uint64_t layer_fp32 = 0u;

        if (!mk_add_size(pos, desc_bytes, &desc_end) || desc_end > len) {
            free(layers);
            return MK_ERR_TRUNCATED;
        }
        d = data + pos;
        pos = desc_end;

        lid = mk_read_u16_le(d + 0u);
        head_dim = mk_read_u16_le(d + 2u);
        if (is_generic_global) {
            if (i > 0u && lid <= prev_lid) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            prev_lid = lid;
            exp_global = 1;
        } else {
            if (lid != exp_layers[i]) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            exp_global = mk_mkkv_is_global_layer(lid);
        }

        if (version == MK_MKKV_VERSION_V1) {
            if (d[4u] > 1u) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[5u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = d[4u];
            lq = page_quant;
            k_len  = mk_read_u32_le(d + 6u);
            v_len  = mk_read_u32_le(d + 10u);
            ks_len = mk_read_u32_le(d + 14u);
            vs_len = mk_read_u32_le(d + 18u);
        } else {
            uint8_t layer_gs;
            st = mk_mkkv_quant_from_v2_u8(d[4u], &lq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            layer_gs = d[5u];
            if ((uint16_t)layer_gs != mk_mkkv_quant_group_size(lq)) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
            if (d[6u] != 0u || d[7u] != 0u) {
                free(layers);
                return MK_ERR_BAD_FLAGS;
            }
            is_global = (uint8_t)exp_global;
            k_len  = mk_read_u32_le(d + 8u);
            v_len  = mk_read_u32_le(d + 12u);
            ks_len = mk_read_u32_le(d + 16u);
            vs_len = mk_read_u32_le(d + 20u);
        }

        if ((int)is_global != exp_global) {
            free(layers);
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry) {
            uint16_t exp_hd = is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
            if (head_dim != exp_hd) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }
        }

        st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, head_dim,
                                         &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(layers);
            return st;
        }
        {
            size_t exp_v_dlen = is_mla ? 0u : exp_dlen;
            size_t exp_v_slen = is_mla ? 0u : exp_slen;
            uint64_t plane_bytes = is_mla ? 4u : 8u;
            if ((size_t)k_len != exp_dlen || (size_t)v_len != exp_v_dlen ||
                (size_t)ks_len != exp_slen || (size_t)vs_len != exp_v_slen) {
                free(layers);
                return MK_ERR_BAD_HEADER;
            }

            /* Decompression-bomb guard: unified 256 MiB ceiling across wire and expanded FP32 KV (or K-only MLA). */
            if (!mk_mul_u64((uint64_t)n_el, plane_bytes, &layer_fp32) ||
                !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes) ||
                expanded_fp32_bytes > (uint64_t)MK_MAX_PAGE_BYTES) {
                free(layers);
                return MK_ERR_SIZE_LIMIT;
            }

            layers[i].layer_id = lid;
            layers[i].head_dim = head_dim;
            layers[i].is_global = is_global;
            layers[i].quant = lq;

            if (!mk_add_size(pos, exp_dlen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].k_data = data + pos;
            layers[i].k_data_len = exp_dlen;
            pos = end_off;

            if (!mk_add_size(pos, exp_v_dlen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].v_data = (exp_v_dlen > 0u) ? (data + pos) : NULL;
            layers[i].v_data_len = exp_v_dlen;
            pos = end_off;

            if (!mk_add_size(pos, exp_slen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].k_scales_f16 = (exp_slen > 0u) ? (data + pos) : NULL;
            layers[i].k_scales_len = exp_slen;
            pos = end_off;

            if (!mk_add_size(pos, exp_v_slen, &end_off) || end_off > len) {
                free(layers);
                return MK_ERR_TRUNCATED;
            }
            layers[i].v_scales_f16 = (exp_v_slen > 0u) ? (data + pos) : NULL;
            layers[i].v_scales_len = exp_v_slen;
            pos = end_off;

            st = mk_mkkv_validate_finite_tensor(layers[i].k_data, layers[i].k_data_len,
                                                layers[i].k_scales_f16, layers[i].k_scales_len, lq);
            if (st != MK_OK) {
                free(layers);
                return st;
            }
            if (!is_mla) {
                st = mk_mkkv_validate_finite_tensor(layers[i].v_data, layers[i].v_data_len,
                                                    layers[i].v_scales_f16, layers[i].v_scales_len, lq);
                if (st != MK_OK) {
                    free(layers);
                    return st;
                }
            }
        }
    }

    if (pos != len) {
        free(layers);
        return MK_ERR_TRAILING_BYTES;
    }

    out->version = version;
    out->scope = scope;
    out->page_quant = page_quant;
    out->group_size = group_size;
    out->n_kv_heads = n_kv_heads;
    out->n_tokens = n_tokens;
    out->n_layers = n_layers;
    out->is_mixed_v2 = (version == MK_MKKV_VERSION_V2) ? 1u : 0u;
    out->layers = layers;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_dequantize_tensor(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, float *out_f32) {
    size_t i;

    if (out_f32 == NULL || (data == NULL && data_len > 0u) ||
        (scales_f16 == NULL && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t exp_bytes = 0u;
        if (n_elements > SIZE_MAX / 2u) {
            return MK_ERR_OVERFLOW;
        }
        exp_bytes = n_elements * 2u;
        if (data_len != exp_bytes || scales_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            mk_status_t st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }

    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t exp_scales = n_groups * 2u;
        size_t g;

        if (quant == MK_MKKV_QUANT_INT8_G32) {
            if (data_len != n_elements || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
                float scale = 0.0f;
                mk_status_t st;
                size_t j;
                if ((s_bits & 0x7C00u) == 0x7C00u) {
                    return MK_ERR_NON_FINITE;
                }
                if ((s_bits & 0x8000u) != 0u) {
                    return MK_ERR_BAD_QUANT;
                }
                st = mk_f16_to_f32_finite(s_bits, &scale);
                if (st != MK_OK) {
                    return st;
                }
                for (j = 0u; j < 32u; ++j) {
                    int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                    float v;
                    if (q == INT8_MIN) {
                        return MK_ERR_BAD_QUANT;
                    }
                    if (s_bits == 0u && q != 0) {
                        return MK_ERR_BAD_QUANT;
                    }
                    v = (float)q * scale;
                    if (!isfinite(v)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + j] = v;
                }
            }
            return MK_OK;
        }

        if (quant == MK_MKKV_QUANT_INT4_G32) {
            if (data_len != n_elements / 2u || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t b;
                if (st != MK_OK) {
                    return st;
                }
                for (b = 0u; b < 16u; ++b) {
                    uint8_t packed = data[g * 16u + b];
                    /* UB-free two's-complement 4-bit sign extension into [-8, 7]. */
                    int lo = (int)(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                    int hi = (int)(packed >> 4u)   - (((packed & 0x80u) != 0u) ? 16 : 0);
                    float v0 = (float)lo * scale;
                    float v1 = (float)hi * scale;
                    if (!isfinite(v0) || !isfinite(v1)) {
                        return MK_ERR_NON_FINITE;
                    }
                    out_f32[g * 32u + b * 2u]      = v0;
                    out_f32[g * 32u + b * 2u + 1u] = v1;
                }
            }
            return MK_OK;
        }
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_mkkv_dequantize_layer(
    const mk_mkkv_page_t *page, size_t layer_idx,
    float *out_k, float *out_v, size_t out_elems) {
    const mk_mkkv_layer_view_t *lv;
    uint64_t n_el = 0u, tmp = 0u;
    int is_mla;
    mk_status_t st;

    if (page == NULL || page->layers == NULL || layer_idx >= (size_t)page->n_layers ||
        out_k == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    is_mla = (page->scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    if (is_mla ? (out_v != NULL) : (out_v == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    lv = &page->layers[layer_idx];
    if (is_mla && (lv->v_data_len != 0u || lv->v_scales_len != 0u)) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)page->n_tokens, (uint64_t)page->n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)lv->head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    st = mk_mkkv_dequantize_tensor(lv->k_data, lv->k_data_len,
                                   lv->k_scales_f16, lv->k_scales_len,
                                   lv->quant, (size_t)n_el, out_k);
    if (st != MK_OK || is_mla) {
        return st;
    }
    return mk_mkkv_dequantize_tensor(lv->v_data, lv->v_data_len,
                                     lv->v_scales_f16, lv->v_scales_len,
                                     lv->quant, (size_t)n_el, out_v);
}

MK_API mk_status_t mk_mkkv_dequantize_tensor_to_bf16(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, uint16_t *out_bf16) {
    size_t i;

    if (out_bf16 == NULL || (data == NULL && data_len > 0u) ||
        (scales_f16 == NULL && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t exp_bytes;
        if (n_elements > SIZE_MAX / 2u) {
            return MK_ERR_OVERFLOW;
        }
        exp_bytes = n_elements * 2u;
        if (data_len != exp_bytes || scales_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                return MK_ERR_NON_FINITE;
            }
            out_bf16[i] = bits;
        }
        return MK_OK;
    }

    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t exp_scales = n_groups * 2u;
        size_t g;

        if (quant == MK_MKKV_QUANT_INT8_G32) {
            if (data_len != n_elements || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
                float scale = 0.0f;
                mk_status_t st;
                size_t j;
                if ((s_bits & 0x7C00u) == 0x7C00u) {
                    return MK_ERR_NON_FINITE;
                }
                if ((s_bits & 0x8000u) != 0u) {
                    return MK_ERR_BAD_QUANT;
                }
                st = mk_f16_to_f32_finite(s_bits, &scale);
                if (st != MK_OK) {
                    return st;
                }
                for (j = 0u; j < 32u; ++j) {
                    int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                    float v;
                    if (q == INT8_MIN) {
                        return MK_ERR_BAD_QUANT;
                    }
                    if (s_bits == 0u && q != 0) {
                        return MK_ERR_BAD_QUANT;
                    }
                    v = (float)q * scale;
                    st = mk_f32_to_bf16_finite(v, &out_bf16[g * 32u + j]);
                    if (st != MK_OK) {
                        return st;
                    }
                }
            }
            return MK_OK;
        }

        if (quant == MK_MKKV_QUANT_INT4_G32) {
            if (data_len != n_elements / 2u || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t b;
                if (st != MK_OK) {
                    return st;
                }
                for (b = 0u; b < 16u; ++b) {
                    uint8_t packed = data[g * 16u + b];
                    int lo = (int)(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                    int hi = (int)(packed >> 4u)   - (((packed & 0x80u) != 0u) ? 16 : 0);
                    st = mk_f32_to_bf16_finite((float)lo * scale, &out_bf16[g * 32u + b * 2u]);
                    if (st != MK_OK) {
                        return st;
                    }
                    st = mk_f32_to_bf16_finite((float)hi * scale, &out_bf16[g * 32u + b * 2u + 1u]);
                    if (st != MK_OK) {
                        return st;
                    }
                }
            }
            return MK_OK;
        }
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_mkkv_dequantize_tensor_to_f16(
    const uint8_t *data, size_t data_len,
    const uint8_t *scales_f16, size_t scales_len,
    mk_mkkv_quant_t quant, size_t n_elements, uint16_t *out_f16) {
    size_t i;

    if (out_f16 == NULL || (data == NULL && data_len > 0u) ||
        (scales_f16 == NULL && scales_len > 0u)) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t exp_bytes;
        if (n_elements > SIZE_MAX / 2u) {
            return MK_ERR_OVERFLOW;
        }
        exp_bytes = n_elements * 2u;
        if (data_len != exp_bytes || scales_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            float v = 0.0f;
            mk_status_t st = mk_bf16_to_f32_finite(bits, &v);
            if (st != MK_OK) {
                return st;
            }
            st = mk_f32_to_f16_finite(v, &out_f16[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }

    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t exp_scales = n_groups * 2u;
        size_t g;

        if (quant == MK_MKKV_QUANT_INT8_G32) {
            if (data_len != n_elements || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                uint16_t s_bits = mk_read_u16_le(scales_f16 + g * 2u);
                float scale = 0.0f;
                mk_status_t st;
                size_t j;
                if ((s_bits & 0x7C00u) == 0x7C00u) {
                    return MK_ERR_NON_FINITE;
                }
                if ((s_bits & 0x8000u) != 0u) {
                    return MK_ERR_BAD_QUANT;
                }
                st = mk_f16_to_f32_finite(s_bits, &scale);
                if (st != MK_OK) {
                    return st;
                }
                for (j = 0u; j < 32u; ++j) {
                    int8_t q = mk_u8_to_i8(data[g * 32u + j]);
                    float v;
                    if (q == INT8_MIN) {
                        return MK_ERR_BAD_QUANT;
                    }
                    if (s_bits == 0u && q != 0) {
                        return MK_ERR_BAD_QUANT;
                    }
                    v = (float)q * scale;
                    st = mk_f32_to_f16_finite(v, &out_f16[g * 32u + j]);
                    if (st != MK_OK) {
                        return st;
                    }
                }
            }
            return MK_OK;
        }

        if (quant == MK_MKKV_QUANT_INT4_G32) {
            if (data_len != n_elements / 2u || scales_len != exp_scales) {
                return MK_ERR_BAD_HEADER;
            }
            for (g = 0u; g < n_groups; ++g) {
                float scale = 0.0f;
                mk_status_t st = mk_f16_to_f32_finite(
                    mk_read_u16_le(scales_f16 + g * 2u), &scale);
                size_t b;
                if (st != MK_OK) {
                    return st;
                }
                for (b = 0u; b < 16u; ++b) {
                    uint8_t packed = data[g * 16u + b];
                    int lo = (int)(packed & 0x0Fu) - (((packed & 0x08u) != 0u) ? 16 : 0);
                    int hi = (int)(packed >> 4u)   - (((packed & 0x80u) != 0u) ? 16 : 0);
                    st = mk_f32_to_f16_finite((float)lo * scale, &out_f16[g * 32u + b * 2u]);
                    if (st != MK_OK) {
                        return st;
                    }
                    st = mk_f32_to_f16_finite((float)hi * scale, &out_f16[g * 32u + b * 2u + 1u]);
                    if (st != MK_OK) {
                        return st;
                    }
                }
            }
            return MK_OK;
        }
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_mkkv_dequantize_layer_to_bf16(
    const mk_mkkv_page_t *page, size_t layer_idx,
    uint16_t *out_k_bf16, uint16_t *out_v_bf16, size_t out_elems) {
    const mk_mkkv_layer_view_t *lv;
    uint64_t n_el = 0u, tmp = 0u;
    int is_mla;
    mk_status_t st;

    if (page == NULL || page->layers == NULL || layer_idx >= (size_t)page->n_layers ||
        out_k_bf16 == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    is_mla = (page->scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    if (is_mla ? (out_v_bf16 != NULL) : (out_v_bf16 == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    lv = &page->layers[layer_idx];
    if (is_mla && (lv->v_data_len != 0u || lv->v_scales_len != 0u)) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)page->n_tokens, (uint64_t)page->n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)lv->head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    st = mk_mkkv_dequantize_tensor_to_bf16(lv->k_data, lv->k_data_len,
                                           lv->k_scales_f16, lv->k_scales_len,
                                           lv->quant, (size_t)n_el, out_k_bf16);
    if (st != MK_OK || is_mla) {
        return st;
    }
    return mk_mkkv_dequantize_tensor_to_bf16(lv->v_data, lv->v_data_len,
                                             lv->v_scales_f16, lv->v_scales_len,
                                             lv->quant, (size_t)n_el, out_v_bf16);
}

MK_API mk_status_t mk_mkkv_dequantize_layer_to_f16(
    const mk_mkkv_page_t *page, size_t layer_idx,
    uint16_t *out_k_f16, uint16_t *out_v_f16, size_t out_elems) {
    const mk_mkkv_layer_view_t *lv;
    uint64_t n_el = 0u, tmp = 0u;
    int is_mla;
    mk_status_t st;

    if (page == NULL || page->layers == NULL || layer_idx >= (size_t)page->n_layers ||
        out_k_f16 == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    is_mla = (page->scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    if (is_mla ? (out_v_f16 != NULL) : (out_v_f16 == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    lv = &page->layers[layer_idx];
    if (is_mla && (lv->v_data_len != 0u || lv->v_scales_len != 0u)) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)page->n_tokens, (uint64_t)page->n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)lv->head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    st = mk_mkkv_dequantize_tensor_to_f16(lv->k_data, lv->k_data_len,
                                          lv->k_scales_f16, lv->k_scales_len,
                                          lv->quant, (size_t)n_el, out_k_f16);
    if (st != MK_OK || is_mla) {
        return st;
    }
    return mk_mkkv_dequantize_tensor_to_f16(lv->v_data, lv->v_data_len,
                                            lv->v_scales_f16, lv->v_scales_len,
                                            lv->quant, (size_t)n_el, out_v_f16);
}

MK_API mk_status_t mk_mkkv_quantize_tensor(
    const float *values, size_t n_elements, mk_mkkv_quant_t quant,
    uint8_t **out_data, size_t *out_data_len,
    uint8_t **out_scales, size_t *out_scales_len) {
    if (out_data != NULL) { *out_data = NULL; }
    if (out_data_len != NULL) { *out_data_len = 0u; }
    if (out_scales != NULL) { *out_scales = NULL; }
    if (out_scales_len != NULL) { *out_scales_len = 0u; }
    if (values == NULL || out_data == NULL || out_data_len == NULL ||
        out_scales == NULL || out_scales_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }

    if (quant == MK_MKKV_QUANT_BF16) {
        size_t dlen;
        uint8_t *buf;
        size_t i;
        if (n_elements > MK_MAX_PAGE_BYTES / 2u) {
            return MK_ERR_SIZE_LIMIT;
        }
        dlen = n_elements * 2u;
        buf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        if (buf == NULL) {
            return MK_ERR_ALLOC;
        }
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            mk_status_t st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                free(buf);
                return st;
            }
            mk_write_u16_le(buf + i * 2u, bits);
        }
        *out_data = buf;
        *out_data_len = dlen;
        return MK_OK;
    }

    if (quant != MK_MKKV_QUANT_INT8_G32 && quant != MK_MKKV_QUANT_INT4_G32) {
        return MK_ERR_BAD_QUANT;
    }
    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    {
        size_t n_groups = n_elements / 32u;
        size_t dlen = (quant == MK_MKKV_QUANT_INT8_G32) ? n_elements : (n_elements / 2u);
        size_t slen = n_groups * 2u;
        uint8_t *dbuf;
        uint8_t *sbuf;
        float qmax = (quant == MK_MKKV_QUANT_INT8_G32) ? 127.0f : 7.0f;
        size_t g;

        if (dlen > MK_MAX_PAGE_BYTES || slen > MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        dbuf = (uint8_t *)malloc(dlen > 0u ? dlen : 1u);
        sbuf = (uint8_t *)malloc(slen > 0u ? slen : 1u);
        if (dbuf == NULL || sbuf == NULL) {
            free(dbuf);
            free(sbuf);
            return MK_ERR_ALLOC;
        }
        for (g = 0u; g < n_groups; ++g) {
            const float *grp = values + g * 32u;
            float amax = 0.0f;
            float raw_scale, s_eff_raw, s_eff;
            uint16_t s_bits = 0u;
            mk_status_t st;
            size_t j;

            for (j = 0u; j < 32u; ++j) {
                float ax;
                if (!isfinite(grp[j])) {
                    free(dbuf);
                    free(sbuf);
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(grp[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            raw_scale = (amax > 0.0f) ? (amax / qmax) : 1.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff_raw);
            if (st != MK_OK) {
                free(dbuf);
                free(sbuf);
                return st;
            }
            if (amax > 0.0f && s_eff_raw == 0.0f) {
                /* Clamp underflowing scale to smallest positive FP16 subnormal (2^-24)
                 * so valid encoding never emits (s_bits == 0, q != 0). */
                s_bits = 0x0001u;
                s_eff_raw = mk_f16_to_f32(s_bits);
            }
            mk_write_u16_le(sbuf + g * 2u, s_bits);
            s_eff = (s_eff_raw > 0.0f) ? s_eff_raw : 1.0f;

            if (quant == MK_MKKV_QUANT_INT8_G32) {
                for (j = 0u; j < 32u; ++j) {
                    float r = mk_round_ties_even_f32(grp[j] / s_eff);
                    int qi;
                    if (r < -127.0f) { r = -127.0f; }
                    if (r >  127.0f) { r =  127.0f; }
                    qi = (int)r;
                    dbuf[g * 32u + j] = mk_i8_to_u8(qi);
                }
            } else {
                for (j = 0u; j < 16u; ++j) {
                    float r0 = mk_round_ties_even_f32(grp[j * 2u] / s_eff);
                    float r1 = mk_round_ties_even_f32(grp[j * 2u + 1u] / s_eff);
                    int q0, q1;
                    if (r0 < -8.0f) { r0 = -8.0f; }
                    if (r0 >  7.0f) { r0 =  7.0f; }
                    if (r1 < -8.0f) { r1 = -8.0f; }
                    if (r1 >  7.0f) { r1 =  7.0f; }
                    q0 = (int)r0;
                    q1 = (int)r1;
                    dbuf[g * 16u + j] = (uint8_t)((((unsigned int)q0) & 0x0Fu) |
                                                  ((((unsigned int)q1) & 0x0Fu) << 4u));
                }
            }
        }
        *out_data = dbuf;
        *out_data_len = dlen;
        *out_scales = sbuf;
        *out_scales_len = slen;
        return MK_OK;
    }
}

static mk_status_t mk_mkkv_encode_impl(
    uint16_t version, mk_mkkv_scope_t scope, mk_mkkv_quant_t page_quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    const uint16_t *exp_layers = NULL;
    size_t exp_count = 0u;
    int is_mla = 0;
    int is_generic_global = 0;
    mk_buf_t out;
    uint64_t expanded_fp32_bytes = 0u;
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (layers == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }

    is_mla = (scope == MK_SCOPE_GENERIC_MLA) ? 1 : 0;
    is_generic_global = (scope == MK_SCOPE_GENERIC_GLOBAL || is_mla) ? 1 : 0;
    if (is_generic_global) {
        /* strict_bolt_geometry stays exclusively for 24-owning-layer Bolt E4B scopes 0..=7. */
        if (strict_bolt_geometry) {
            return MK_ERR_BAD_HEADER;
        }
        if (n_tokens == 0u || n_kv_heads == 0u ||
            n_layers == 0u || n_layers > MK_MKKV_MAX_GENERIC_LAYERS) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        st = mk_mkkv_scope_layers(scope, &exp_layers, &exp_count);
        if (st != MK_OK) {
            return st;
        }
        if (n_tokens == 0u || n_kv_heads == 0u || n_layers != exp_count) {
            return MK_ERR_BAD_HEADER;
        }
        if (strict_bolt_geometry && n_kv_heads != MK_BOLT_N_KV_HEADS) {
            return MK_ERR_BAD_HEADER;
        }
    }

    /* Pass 1: validate ALL layers and aggregate expanded FP32 + wire budgets BEFORE allocating/quantizing. */
    {
        uint64_t total_wire_bytes = (uint64_t)MK_MKKV_HEADER_BYTES;
        uint64_t desc_bytes = (version == MK_MKKV_VERSION_V1)
                                  ? (uint64_t)MK_MKKV_V1_LAYER_DESC_BYTES
                                  : (uint64_t)MK_MKKV_V2_LAYER_DESC_BYTES;
        uint64_t plane_bytes = is_mla ? 4u : 8u;
        uint16_t prev_lid = 0u;
        for (i = 0u; i < n_layers; ++i) {
            const mk_mkkv_layer_input_t *li = &layers[i];
            mk_mkkv_quant_t lq = (version == MK_MKKV_VERSION_V1) ? page_quant : li->quant;
            size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
            uint64_t layer_fp32 = 0u, layer_wire = 0u;
            if (li->k_f32 == NULL || (is_mla ? (li->v_f32 != NULL) : (li->v_f32 == NULL))) {
                return MK_ERR_BAD_HEADER;
            }
            if (is_generic_global) {
                if ((i > 0u && li->layer_id <= prev_lid) || li->is_global != 1u) {
                    return MK_ERR_BAD_HEADER;
                }
                prev_lid = li->layer_id;
            } else {
                if (li->layer_id != exp_layers[i] ||
                    (int)li->is_global != mk_mkkv_is_global_layer(li->layer_id)) {
                    return MK_ERR_BAD_HEADER;
                }
            }
            if (version == MK_MKKV_VERSION_V1 && li->quant != page_quant) {
                return MK_ERR_BAD_QUANT;
            }
            if (strict_bolt_geometry) {
                uint16_t exp_hd = li->is_global ? MK_BOLT_GLOBAL_HEAD_DIM : MK_BOLT_LOCAL_HEAD_DIM;
                if (li->head_dim != exp_hd) {
                    return MK_ERR_BAD_HEADER;
                }
            }
            st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, li->head_dim,
                                             &n_el, &exp_dlen, &exp_slen);
            if (st != MK_OK) {
                return st;
            }
            if (!mk_mul_u64((uint64_t)n_el, plane_bytes, &layer_fp32) ||
                !mk_add_u64(expanded_fp32_bytes, layer_fp32, &expanded_fp32_bytes) ||
                expanded_fp32_bytes > (uint64_t)MK_MAX_PAGE_BYTES) {
                return MK_ERR_SIZE_LIMIT;
            }
            if (!mk_add_u64(desc_bytes, (uint64_t)exp_dlen, &layer_wire) ||
                (!is_mla && !mk_add_u64(layer_wire, (uint64_t)exp_dlen, &layer_wire)) ||
                !mk_add_u64(layer_wire, (uint64_t)exp_slen, &layer_wire) ||
                (!is_mla && !mk_add_u64(layer_wire, (uint64_t)exp_slen, &layer_wire)) ||
                !mk_add_u64(total_wire_bytes, layer_wire, &total_wire_bytes) ||
                total_wire_bytes > (uint64_t)MK_MAX_PAGE_BYTES) {
                return MK_ERR_SIZE_LIMIT;
            }
        }
    }

    memset(&out, 0, sizeof(out));
    st = mk_buf_push_bytes(&out, "MKKV", 4u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, version);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)scope);
    if (st == MK_OK) st = mk_buf_push_u8(&out, (version == MK_MKKV_VERSION_V1)
                                                   ? (uint8_t)page_quant
                                                   : MK_MKKV_QUANT_MIXED_V2);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (version == MK_MKKV_VERSION_V1)
                                                    ? mk_mkkv_quant_group_size(page_quant)
                                                    : 0u);
    if (st == MK_OK) st = mk_buf_push_u16(&out, n_kv_heads);
    if (st == MK_OK) st = mk_buf_push_u32(&out, n_tokens);
    if (st == MK_OK) st = mk_buf_push_u16(&out, (uint16_t)n_layers);
    if (st == MK_OK) st = mk_buf_push_u16(&out, 0u);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }

    for (i = 0u; i < n_layers; ++i) {
        const mk_mkkv_layer_input_t *li = &layers[i];
        mk_mkkv_quant_t lq = (version == MK_MKKV_VERSION_V1) ? page_quant : li->quant;
        size_t n_el = 0u, exp_dlen = 0u, exp_slen = 0u;
        uint8_t *kd = NULL, *vd = NULL, *ks = NULL, *vs = NULL;
        size_t kd_len = 0u, vd_len = 0u, ks_len = 0u, vs_len = 0u;

        st = mk_mkkv_expected_layer_lens(lq, n_tokens, n_kv_heads, li->head_dim,
                                         &n_el, &exp_dlen, &exp_slen);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
        st = mk_mkkv_quantize_tensor(li->k_f32, n_el, lq, &kd, &kd_len, &ks, &ks_len);
        if (st == MK_OK && !is_mla) {
            st = mk_mkkv_quantize_tensor(li->v_f32, n_el, lq, &vd, &vd_len, &vs, &vs_len);
        }
        if (st == MK_OK) {
            st = mk_buf_push_u16(&out, li->layer_id);
        }
        if (st == MK_OK) st = mk_buf_push_u16(&out, li->head_dim);
        if (version == MK_MKKV_VERSION_V1) {
            if (st == MK_OK) st = mk_buf_push_u8(&out, li->is_global ? 1u : 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        } else {
            if (st == MK_OK) st = mk_buf_push_u8(&out, mk_mkkv_quant_to_v2_u8(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, (uint8_t)mk_mkkv_quant_group_size(lq));
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
            if (st == MK_OK) st = mk_buf_push_u8(&out, 0u);
        }
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)kd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vd_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)ks_len);
        if (st == MK_OK) st = mk_buf_push_u32(&out, (uint32_t)vs_len);
        if (st == MK_OK && kd_len > 0u) st = mk_buf_push_bytes(&out, kd, kd_len);
        if (st == MK_OK && vd_len > 0u) st = mk_buf_push_bytes(&out, vd, vd_len);
        if (st == MK_OK && ks_len > 0u) st = mk_buf_push_bytes(&out, ks, ks_len);
        if (st == MK_OK && vs_len > 0u) st = mk_buf_push_bytes(&out, vs, vs_len);

        free(kd);
        free(vd);
        free(ks);
        free(vs);
        if (st != MK_OK) {
            free(out.data);
            return st;
        }
    }

    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

MK_API mk_status_t mk_mkkv_encode_v1(
    mk_mkkv_scope_t scope, mk_mkkv_quant_t quant,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V1, scope, quant, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry, out_bytes, out_len);
}

MK_API mk_status_t mk_mkkv_encode_v2(
    mk_mkkv_scope_t scope,
    uint32_t n_tokens, uint16_t n_kv_heads,
    const mk_mkkv_layer_input_t *layers, size_t n_layers,
    int strict_bolt_geometry, uint8_t **out_bytes, size_t *out_len) {
    return mk_mkkv_encode_impl(MK_MKKV_VERSION_V2, scope, MK_MKKV_QUANT_BF16, n_tokens, n_kv_heads,
                               layers, n_layers, strict_bolt_geometry, out_bytes, out_len);
}

/* ----------------------------------------------------------------------------
 * Shared Hybrid Envelope, Recurrent-State Codec, & Hybrid KV Helpers
 * -------------------------------------------------------------------------- */

static int mk_hybrid_quant_is_valid(mk_hybrid_recurrent_quant_t q) {
    return (q == MK_RECURRENT_FP32 || q == MK_RECURRENT_INT8_G32 || q == MK_RECURRENT_BF16) ? 1 : 0;
}

static uint16_t mk_hybrid_quant_version(mk_hybrid_recurrent_quant_t q) {
    return (q == MK_RECURRENT_FP32) ? MK_HYBRID_VERSION_V1 : MK_HYBRID_VERSION_V2;
}

static uint16_t mk_hybrid_quant_flags(mk_hybrid_recurrent_quant_t q) {
    if (q == MK_RECURRENT_INT8_G32) {
        return MK_HYBRID_FLAG_RECURRENT_INT8_G32;
    }
    if (q == MK_RECURRENT_BF16) {
        return MK_HYBRID_FLAG_RECURRENT_BF16;
    }
    return 0u;
}

static mk_status_t mk_hybrid_resolve_quant(
    uint16_t version, uint16_t flags, mk_hybrid_recurrent_quant_t *out) {
    if ((flags & MK_HYBRID_FLAG_ENABLE_THINKING) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (version == MK_HYBRID_VERSION_V1) {
        if (flags != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        *out = MK_RECURRENT_FP32;
        return MK_OK;
    }
    if (version == MK_HYBRID_VERSION_V2) {
        uint16_t known = (uint16_t)(MK_HYBRID_FLAG_ENABLE_THINKING | MK_HYBRID_FLAG_RECURRENT_MASK);
        uint16_t qbits;
        if ((flags & (uint16_t)(~known)) != 0u) {
            return MK_ERR_BAD_FLAGS;
        }
        qbits = (uint16_t)(flags & MK_HYBRID_FLAG_RECURRENT_MASK);
        if (qbits == MK_HYBRID_FLAG_RECURRENT_INT8_G32) {
            *out = MK_RECURRENT_INT8_G32;
            return MK_OK;
        }
        if (qbits == MK_HYBRID_FLAG_RECURRENT_BF16) {
            *out = MK_RECURRENT_BF16;
            return MK_OK;
        }
        return MK_ERR_BAD_QUANT;
    }
    return MK_ERR_UNSUPPORTED_VERSION;
}

MK_API mk_status_t mk_hybrid_envelope_decode(
    const uint8_t *data, size_t len, mk_hybrid_envelope_t *out) {
    mk_status_t st;
    uint64_t total = 0u;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (len < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0 && memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    memcpy(out->magic, data, 4u);
    out->version       = mk_read_u16_le(data + 4u);
    out->flags         = mk_read_u16_le(data + 6u);
    out->header_bytes  = mk_read_u32_le(data + 8u);
    out->payload_bytes = mk_read_u32_le(data + 12u);
    out->n_pos         = mk_read_u32_le(data + 16u);
    out->tmax          = mk_read_u32_le(data + 20u);
    memcpy(out->model_fingerprint,     data + 24u,  MK_FINGERPRINT_BYTES);
    memcpy(out->tokenizer_fingerprint, data + 56u,  MK_FINGERPRINT_BYTES);
    memcpy(out->adapter_fingerprint,   data + 88u,  MK_FINGERPRINT_BYTES);
    memcpy(out->prefix_token_sha256,   data + 120u, MK_FINGERPRINT_BYTES);

    st = mk_hybrid_resolve_quant(out->version, out->flags, &out->recurrent_quant);
    if (st != MK_OK) {
        return st;
    }
    if ((size_t)out->header_bytes < MK_HYBRID_ENVELOPE_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    if (out->n_pos == 0u || out->tmax == 0u || out->n_pos > out->tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_add_u64((uint64_t)out->header_bytes, (uint64_t)out->payload_bytes, &total)) {
        return MK_ERR_OVERFLOW;
    }
    if (total > (uint64_t)MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }
    if (total != (uint64_t)len) {
        return (total > (uint64_t)len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

static mk_status_t mk_hybrid_envelope_encode_into(
    const mk_hybrid_envelope_t *env, mk_buf_t *out) {
    mk_status_t st;
    st = mk_buf_push_bytes(out, env->magic, 4u);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->version);
    if (st == MK_OK) st = mk_buf_push_u16(out, env->flags);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->header_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->payload_bytes);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->n_pos);
    if (st == MK_OK) st = mk_buf_push_u32(out, env->tmax);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->model_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->tokenizer_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->adapter_fingerprint, MK_FINGERPRINT_BYTES);
    if (st == MK_OK) st = mk_buf_push_bytes(out, env->prefix_token_sha256, MK_FINGERPRINT_BYTES);
    return st;
}

MK_API mk_status_t mk_hybrid_envelope_verify_fingerprints(
    const mk_hybrid_envelope_t *env,
    const uint8_t *expected_model,
    const uint8_t *expected_tokenizer,
    const uint8_t *expected_adapter) {
    if (env == NULL || expected_model == NULL || expected_tokenizer == NULL) {
        return MK_ERR_SECURITY;
    }
    if (!mk_ct_eq(env->model_fingerprint, expected_model, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->tokenizer_fingerprint, expected_tokenizer, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (expected_adapter != NULL &&
        !mk_ct_eq(env->adapter_fingerprint, expected_adapter, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_envelope_verify_serving_contract(
    const mk_hybrid_envelope_t *env,
    const uint8_t expected_model[MK_FINGERPRINT_BYTES],
    const uint8_t expected_tokenizer[MK_FINGERPRINT_BYTES],
    const uint8_t expected_adapter[MK_FINGERPRINT_BYTES],
    const uint8_t expected_prefix_token_sha256[MK_FINGERPRINT_BYTES]) {
    if (env == NULL || expected_model == NULL || expected_tokenizer == NULL ||
        expected_adapter == NULL || expected_prefix_token_sha256 == NULL) {
        return MK_ERR_SECURITY;
    }
    if (!mk_ct_eq(env->model_fingerprint, expected_model, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->tokenizer_fingerprint, expected_tokenizer, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->adapter_fingerprint, expected_adapter, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    if (!mk_ct_eq(env->prefix_token_sha256, expected_prefix_token_sha256, MK_FINGERPRINT_BYTES)) {
        return MK_ERR_DIGEST_MISMATCH;
    }
    return MK_OK;
}

MK_API mk_status_t mk_hybrid_recurrent_encoded_len(
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, size_t *out_bytes) {
    uint64_t n = (uint64_t)n_elements;
    if (out_bytes == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (quant == MK_RECURRENT_FP32) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 4u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_BF16) {
        uint64_t f[2];
        f[0] = n;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out_bytes);
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        uint64_t n_groups = (n == 0u) ? 0u : ((n - 1u) / MK_HYBRID_GROUP_SIZE + 1u);
        uint64_t scale_bytes = 0u, total = 0u;
        if (!mk_mul_u64(n_groups, 2u, &scale_bytes) ||
            !mk_add_u64(scale_bytes, n, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > (uint64_t)MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        *out_bytes = (size_t)total;
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_decode(
    const uint8_t *data, size_t data_len,
    size_t n_elements, mk_hybrid_recurrent_quant_t quant, float *out_f32) {
    size_t exp_len = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || (out_f32 == NULL && n_elements > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_len) {
        return (data_len < exp_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (quant == MK_RECURRENT_FP32) {
        for (i = 0u; i < n_elements; ++i) {
            float v = mk_read_f32_le(data + i * 4u);
            if (!isfinite(v)) {
                return MK_ERR_NON_FINITE;
            }
            out_f32[i] = v;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_BF16) {
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = mk_read_u16_le(data + i * 2u);
            st = mk_bf16_to_f32_finite(bits, &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t cursor = 0u;
        size_t out_pos = 0u;
        size_t remaining = n_elements;
        while (remaining > 0u) {
            size_t group_len = (remaining < MK_HYBRID_GROUP_SIZE) ? remaining : MK_HYBRID_GROUP_SIZE;
            uint16_t s_bits = mk_read_u16_le(data + cursor);
            float scale = 0.0f;
            size_t j;
            cursor += 2u;
            if ((s_bits & 0x8000u) != 0u) {
                return MK_ERR_BAD_QUANT;
            }
            st = mk_f16_to_f32_finite(s_bits, &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < group_len; ++j) {
                int8_t q = mk_u8_to_i8(data[cursor + j]);
                float v;
                if (q == INT8_MIN) {
                    return MK_ERR_BAD_QUANT;
                }
                if (s_bits == 0u && q != 0) {
                    return MK_ERR_BAD_QUANT;
                }
                v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[out_pos + j] = v;
            }
            cursor += group_len;
            out_pos += group_len;
            remaining -= group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_buf_push_recurrent(
    mk_buf_t *out, const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant) {
    size_t exp_len = 0u;
    mk_status_t st;

    if (values == NULL && n_elements > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_recurrent_encoded_len(n_elements, quant, &exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_FP32) {
        return mk_buf_push_f32_slice(out, values, n_elements);
    }
    st = mk_buf_reserve(out, exp_len);
    if (st != MK_OK) {
        return st;
    }
    if (quant == MK_RECURRENT_BF16) {
        size_t i;
        for (i = 0u; i < n_elements; ++i) {
            uint16_t bits = 0u;
            st = mk_f32_to_bf16_finite(values[i], &bits);
            if (st != MK_OK) {
                return st;
            }
            mk_write_u16_le(out->data + out->len, bits);
            out->len += 2u;
        }
        return MK_OK;
    }
    if (quant == MK_RECURRENT_INT8_G32) {
        size_t pos = 0u;
        while (pos < n_elements) {
            size_t group_len = ((n_elements - pos) < MK_HYBRID_GROUP_SIZE)
                                   ? (n_elements - pos)
                                   : MK_HYBRID_GROUP_SIZE;
            const float *chunk = values + pos;
            uint8_t q_buf[MK_HYBRID_GROUP_SIZE];
            float amax = 0.0f;
            float raw_scale, s_eff = 0.0f;
            uint16_t s_bits = 0u;
            int any_nonzero = 0;
            size_t j;

            for (j = 0u; j < group_len; ++j) {
                float ax;
                if (!isfinite(chunk[j])) {
                    return MK_ERR_NON_FINITE;
                }
                ax = fabsf(chunk[j]);
                if (ax > amax) {
                    amax = ax;
                }
            }
            if (amax == 0.0f) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
                pos += group_len;
                continue;
            }
            raw_scale = amax / 127.0f;
            st = mk_f32_to_f16_finite(raw_scale, &s_bits);
            if (st != MK_OK) {
                return st;
            }
            st = mk_f16_to_f32_finite(s_bits, &s_eff);
            if (st != MK_OK) {
                return st;
            }
            if (s_eff == 0.0f) {
                /* Clamp underflowing scale to smallest positive FP16 subnormal (2^-24). */
                s_bits = 0x0001u;
                s_eff = mk_f16_to_f32(s_bits);
            }
            for (j = 0u; j < group_len; ++j) {
                float r = mk_round_ties_even_f32(chunk[j] / s_eff);
                int qi;
                if (r < -127.0f) { r = -127.0f; }
                if (r >  127.0f) { r =  127.0f; }
                qi = (int)r;
                if (qi != 0) {
                    any_nonzero = 1;
                }
                q_buf[j] = mk_i8_to_u8(qi);
            }
            if (!any_nonzero) {
                mk_write_u16_le(out->data + out->len, 0u);
                out->len += 2u;
                memset(out->data + out->len, 0, group_len);
                out->len += group_len;
            } else {
                mk_write_u16_le(out->data + out->len, s_bits);
                out->len += 2u;
                memcpy(out->data + out->len, q_buf, group_len);
                out->len += group_len;
            }
            pos += group_len;
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_recurrent_encode(
    const float *values, size_t n_elements, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    mk_buf_t b;
    mk_status_t st;
    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    memset(&b, 0, sizeof(b));
    st = mk_buf_push_recurrent(&b, values, n_elements, quant);
    if (st != MK_OK) {
        free(b.data);
        return st;
    }
    *out_bytes = b.data;
    *out_len = b.len;
    return MK_OK;
}

static mk_status_t mk_hybrid_kv_head_bytes(uint8_t kv_type, uint32_t head_dim, size_t *out) {
    uint64_t f[2];
    if (head_dim == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        f[0] = (uint64_t)head_dim;
        f[1] = 2u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out);
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
        f[0] = (uint64_t)(head_dim / 32u);
        f[1] = 34u;
        return mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, out);
    }
    return MK_ERR_BAD_QUANT;
}

static mk_status_t mk_hybrid_kv_tensor_bytes(
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim, size_t *out) {
    size_t hb = 0u;
    uint64_t f[3];
    mk_status_t st = mk_hybrid_kv_head_bytes(kv_type, head_dim, &hb);
    if (st != MK_OK) {
        return st;
    }
    f[0] = (uint64_t)n_pos;
    f[1] = (uint64_t)n_kv_heads;
    f[2] = (uint64_t)hb;
    return mk_checked_byte_len(f, 3u, MK_MAX_PAGE_BYTES, out);
}

MK_API mk_status_t mk_hybrid_kv_validate_finite(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim) {
    size_t exp_bytes = 0u;
    mk_status_t st;
    size_t i;

    if (data == NULL && data_len > 0u) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < data_len; i += 2u) {
            uint16_t bits = mk_read_u16_le(data + i);
            if ((bits & 0x7C00u) == 0x7C00u) {
                return MK_ERR_NON_FINITE;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        for (i = 0u; i < data_len; i += 34u) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[i + 2u + j]);
                if (!isfinite((float)q * scale)) {
                    return MK_ERR_NON_FINITE;
                }
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_kv_dequantize(
    const uint8_t *data, size_t data_len,
    uint8_t kv_type, uint32_t n_pos, uint32_t n_kv_heads, uint32_t head_dim,
    float *out_f32, size_t out_elems) {
    size_t exp_bytes = 0u;
    uint64_t n_el = 0u, tmp = 0u;
    mk_status_t st;
    size_t i;

    if ((data == NULL && data_len > 0u) || out_f32 == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_hybrid_kv_tensor_bytes(kv_type, n_pos, n_kv_heads, head_dim, &exp_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (data_len != exp_bytes) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_pos, (uint64_t)n_kv_heads, &tmp) ||
        !mk_mul_u64(tmp, (uint64_t)head_dim, &n_el) ||
        n_el > (uint64_t)SIZE_MAX) {
        return MK_ERR_OVERFLOW;
    }
    if (out_elems < (size_t)n_el) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }

    if (kv_type == MK_HYBRID_KV_F16) {
        for (i = 0u; i < (size_t)n_el; ++i) {
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 2u), &out_f32[i]);
            if (st != MK_OK) {
                return st;
            }
        }
        return MK_OK;
    }
    if (kv_type == MK_HYBRID_KV_Q8_0) {
        size_t n_blocks = (size_t)n_el / 32u;
        for (i = 0u; i < n_blocks; ++i) {
            float scale = 0.0f;
            size_t j;
            st = mk_f16_to_f32_finite(mk_read_u16_le(data + i * 34u), &scale);
            if (st != MK_OK) {
                return st;
            }
            for (j = 0u; j < 32u; ++j) {
                int8_t q = mk_u8_to_i8(data[i * 34u + 2u + j]);
                float v = (float)q * scale;
                if (!isfinite(v)) {
                    return MK_ERR_NON_FINITE;
                }
                out_f32[i * 32u + j] = v;
            }
        }
        return MK_OK;
    }
    return MK_ERR_BAD_QUANT;
}

MK_API mk_status_t mk_hybrid_kv_quantize_q8_0(
    const float *values, size_t n_elements,
    uint8_t **out_bytes, size_t *out_len) {
    size_t n_blocks, total_bytes = 0u, b, j;
    uint64_t f[2];
    uint8_t *buf;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if ((values == NULL && n_elements > 0u) || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if ((n_elements % 32u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    n_blocks = n_elements / 32u;
    f[0] = (uint64_t)n_blocks;
    f[1] = 34u;
    st = mk_checked_byte_len(f, 2u, MK_MAX_PAGE_BYTES, &total_bytes);
    if (st != MK_OK) {
        return st;
    }
    buf = (uint8_t *)malloc(total_bytes > 0u ? total_bytes : 1u);
    if (buf == NULL) {
        return MK_ERR_ALLOC;
    }
    for (b = 0u; b < n_blocks; ++b) {
        const float *blk = values + b * 32u;
        uint8_t *dst = buf + b * 34u;
        float amax = 0.0f;
        uint16_t s_bits = 0u;
        float s_eff = 0.0f;
        for (j = 0u; j < 32u; ++j) {
            float ax;
            if (!isfinite(blk[j])) {
                free(buf);
                return MK_ERR_NON_FINITE;
            }
            ax = fabsf(blk[j]);
            if (ax > amax) {
                amax = ax;
            }
        }
        if (amax == 0.0f) {
            memset(dst, 0, 34u);
            continue;
        }
        st = mk_f32_to_f16_finite(amax / 127.0f, &s_bits);
        if (st == MK_OK) {
            st = mk_f16_to_f32_finite(s_bits, &s_eff);
        }
        if (st != MK_OK) {
            free(buf);
            return st;
        }
        if (s_eff == 0.0f) {
            s_bits = 0x0001u;
            s_eff = mk_f16_to_f32(s_bits);
        }
        mk_write_u16_le(dst, s_bits);
        /* Direct FP32 division matching spec/MHSP-v2.md (never reciprocal multiply). */
        for (j = 0u; j < 32u; ++j) {
            float r = mk_round_ties_even_f32(blk[j] / s_eff);
            int qi;
            if (r < -127.0f) { r = -127.0f; }
            if (r >  127.0f) { r =  127.0f; }
            qi = (int)r;
            dst[2u + j] = mk_i8_to_u8(qi);
        }
    }
    *out_bytes = buf;
    *out_len = total_bytes;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * MHSP v1 / v2 (Qwen4) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_mhsp_geometry(
    const mk_mhsp_header_t *h, uint32_t n_pos,
    size_t *out_kv_bytes, size_t *out_kv_fp32_pair_bytes, size_t *out_ring_el,
    size_t *out_conv_el, size_t *out_state_el,
    size_t *out_ple_el, size_t *out_nextn_el) {
    uint64_t gdn_keys = 0u, gdn_vals = 0u, gdn_c = 0u;
    uint32_t max_layers;
    uint64_t f4[4];
    mk_status_t st;

    if (h->enable_thinking != 0u || h->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (h->has_mtp > 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->vocab == 0u || h->gdn_dconv == 0u || h->ple_conv_k == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    max_layers = (h->has_mtp != 0u) ? 65535u : 65536u;
    if (h->n_layers > max_layers ||
        ((uint64_t)h->n_qsa + (uint64_t)h->n_gdn) != (uint64_t)h->n_layers) {
        return MK_ERR_BAD_HEADER;
    }
    if ((h->n_layers > 0u && h->ple_index >= h->n_layers) || h->ple_ngram > 64u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes(h->kv_type, n_pos, h->n_kv_heads, h->head_dim, out_kv_bytes);
    if (st != MK_OK) {
        return st;
    }
    /* Full materialized FP32 attention KV bytes for one layer (K + V). */
    f4[0] = 2u;
    f4[1] = (uint64_t)n_pos;
    f4[2] = (uint64_t)h->n_kv_heads;
    f4[3] = (uint64_t)h->head_dim;
    {
        size_t kv_el_pair = 0u;
        st = mk_checked_byte_len(f4, 4u, MK_MAX_PAGE_BYTES / 4u, &kv_el_pair);
        if (st != MK_OK) {
            return st;
        }
        *out_kv_fp32_pair_bytes = kv_el_pair * 4u;
    }
    if (!mk_mul_u64((uint64_t)h->gdn_nk, (uint64_t)h->gdn_dk, &gdn_keys) ||
        !mk_mul_u64(gdn_keys, 2u, &gdn_keys) ||
        !mk_mul_u64((uint64_t)h->gdn_nv, (uint64_t)h->gdn_dv, &gdn_vals) ||
        !mk_add_u64(gdn_keys, gdn_vals, &gdn_c)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = (uint64_t)(h->gdn_dconv - 1u);
    f4[1] = gdn_c;
    st = mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->gdn_nv;
    f4[1] = (uint64_t)h->gdn_dk;
    f4[2] = (uint64_t)h->gdn_dv;
    st = mk_checked_byte_len(f4, 3u, MK_MAX_PAGE_BYTES, out_state_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)(h->ple_conv_k - 1u);
    f4[1] = (uint64_t)h->ple_ngram;
    f4[2] = (uint64_t)h->hc;
    f4[3] = (uint64_t)h->hidden;
    st = mk_checked_byte_len(f4, 4u, MK_MAX_PAGE_BYTES, out_ple_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->hc;
    f4[1] = (uint64_t)h->hidden;
    st = mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_nextn_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)MK_MHSP_INDEXER_RING_ENTRIES;
    f4[1] = (uint64_t)h->idx_hd;
    return mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_ring_el);
}

static mk_status_t mk_mhsp_validate_row(
    const mk_mhsp_header_t *h, const mk_mhsp_layer_row_t *row, uint32_t n_pos) {
    if (row->layer_type != MK_MHSP_LAYER_TYPE_GDN &&
        row->layer_type != MK_MHSP_LAYER_TYPE_QSA &&
        row->layer_type != MK_MHSP_LAYER_TYPE_MTP) {
        return MK_ERR_BAD_HEADER;
    }
    if (row->reserved != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if ((row->presence & (uint8_t)(~0x0Fu)) != 0u) {
        return MK_ERR_BAD_FLAGS;
    }
    if (row->layer_type == MK_MHSP_LAYER_TYPE_GDN) {
        if ((row->presence & (uint8_t)(~(MK_MHSP_PRESENCE_GDN | MK_MHSP_PRESENCE_CONV))) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else if (row->layer_type == MK_MHSP_LAYER_TYPE_QSA) {
        if ((row->presence & (uint8_t)(~(MK_MHSP_PRESENCE_KV | MK_MHSP_PRESENCE_INDEXER))) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        /* MTP row permits only KV (indexer presence is forbidden per spec/MHSP-v2.md §4.1). */
        if ((row->presence & (uint8_t)(~MK_MHSP_PRESENCE_KV)) != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (row->pool_stride == 0u || row->n_pool != (n_pos / row->pool_stride)) {
        return MK_ERR_BAD_HEADER;
    }
    if ((row->presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
        if (h->idx_hd == 0u || h->idx_kpool == 0u ||
            row->pool_stride > 64u || row->pool_stride != h->idx_kpool) {
            return MK_ERR_BAD_HEADER;
        }
    }
    return MK_OK;
}

static mk_status_t mk_mhsp_validate_table(
    const mk_mhsp_header_t *h, const mk_mhsp_layer_row_t *rows, size_t n_rows) {
    uint32_t qsa_rows = 0u, gdn_rows = 0u, mtp_rows = 0u;
    uint8_t *seen = NULL;
    size_t i;

    if (h->n_layers > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_layers > 0u) {
        seen = (uint8_t *)calloc((size_t)h->n_layers, 1u);
        if (seen == NULL) {
            return MK_ERR_ALLOC;
        }
    }
    for (i = 0u; i < n_rows; ++i) {
        const mk_mhsp_layer_row_t *r = &rows[i];
        if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA || r->layer_type == MK_MHSP_LAYER_TYPE_GDN) {
            if (r->layer_type == MK_MHSP_LAYER_TYPE_QSA) {
                qsa_rows += 1u;
            } else {
                gdn_rows += 1u;
            }
            if ((uint32_t)r->layer_id >= h->n_layers || seen == NULL || seen[r->layer_id] != 0u) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
            seen[r->layer_id] = 1u;
        } else if (r->layer_type == MK_MHSP_LAYER_TYPE_MTP) {
            mtp_rows += 1u;
            if ((uint32_t)r->layer_id != h->n_layers) {
                free(seen);
                return MK_ERR_BAD_HEADER;
            }
        } else {
            free(seen);
            return MK_ERR_BAD_HEADER;
        }
    }
    free(seen);
    if (qsa_rows != h->n_qsa || gdn_rows != h->n_gdn || mtp_rows != (uint32_t)h->has_mtp) {
        return MK_ERR_BAD_HEADER;
    }
    return MK_OK;
}

MK_API void mk_mhsp_page_free(mk_mhsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    if (page->layers != NULL) {
        for (i = 0u; i < page->n_layer_rows; ++i) {
            free(page->layers[i].k_bytes);
            free(page->layers[i].v_bytes);
            free(page->layers[i].indexer_ring);
            free(page->layers[i].indexer_pooled_keys);
            free(page->layers[i].gdn_conv_state);
            free(page->layers[i].gdn_state);
        }
        free(page->layers);
    }
    free(page->ple_conv);
    free(page->tok_hist);
    free(page->last_h_nextn);
    memset(page, 0, sizeof(*page));
}

static mk_status_t mk_read_f32_alloc(
    const uint8_t *buf, size_t buf_len, size_t *pos, size_t n_el, float **out) {
    size_t nbytes = 0u, end = 0u, i;
    float *arr;
    if (n_el > MK_MAX_PAGE_BYTES / 4u) {
        return MK_ERR_SIZE_LIMIT;
    }
    nbytes = n_el * 4u;
    if (!mk_add_size(*pos, nbytes, &end) || end > buf_len) {
        return MK_ERR_TRUNCATED;
    }
    arr = (float *)malloc((n_el > 0u ? n_el : 1u) * sizeof(float));
    if (arr == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < n_el; ++i) {
        float v = mk_read_f32_le(buf + *pos + i * 4u);
        if (!isfinite(v)) {
            free(arr);
            return MK_ERR_NON_FINITE;
        }
        arr[i] = v;
    }
    *pos = end;
    *out = arr;
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_decode(const uint8_t *data, size_t len, mk_mhsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_mhsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t kv_bytes = 0u, kv_fp32_pair_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t expected_rows_u64 = 0u;
    size_t expected_rows = 0u;
    size_t pos = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    size_t ple_bytes = 0u, tok_hist_bytes = 0u, nextn_bytes = 0u;
    size_t expected_body = 0u, expanded_body = 0u, expanded_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "MHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MK_MHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_BAD_HEADER;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden          = mk_read_u32_le(fh + 0u);
    h.n_layers        = mk_read_u32_le(fh + 4u);
    h.n_qsa           = mk_read_u32_le(fh + 8u);
    h.n_gdn           = mk_read_u32_le(fh + 12u);
    h.n_kv_heads      = mk_read_u32_le(fh + 16u);
    h.head_dim        = mk_read_u32_le(fh + 20u);
    h.idx_hd          = mk_read_u32_le(fh + 24u);
    h.idx_kpool       = mk_read_u32_le(fh + 28u);
    h.ple_index       = mk_read_u32_le(fh + 32u);
    h.hc              = mk_read_u32_le(fh + 36u);
    h.gdn_nk          = mk_read_u32_le(fh + 40u);
    h.gdn_nv          = mk_read_u32_le(fh + 44u);
    h.gdn_dk          = mk_read_u32_le(fh + 48u);
    h.gdn_dv          = mk_read_u32_le(fh + 52u);
    h.gdn_dconv       = mk_read_u32_le(fh + 56u);
    h.ple_conv_k      = mk_read_u32_le(fh + 60u);
    h.ple_ngram       = mk_read_u32_le(fh + 64u);
    h.vocab           = mk_read_u32_le(fh + 68u);
    h.kv_type         = fh[72u];
    h.has_mtp         = fh[73u];
    h.enable_thinking = fh[74u];
    h.reserved        = fh[75u];

    st = mk_mhsp_geometry(&h, env.n_pos, &kv_bytes, &kv_fp32_pair_bytes, &ring_el,
                          &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }

    if (!mk_add_u64((uint64_t)h.n_layers, (uint64_t)h.has_mtp, &expected_rows_u64) ||
        expected_rows_u64 > (uint64_t)(payload_len / MK_MHSP_LAYER_ROW_BYTES)) {
        return MK_ERR_TRUNCATED;
    }
    expected_rows = (size_t)expected_rows_u64;

    rows = (mk_mhsp_layer_row_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        const uint8_t *rp = payload + pos;
        rows[i].layer_id    = mk_read_u16_le(rp + 0u);
        rows[i].layer_type  = rp[2u];
        rows[i].presence    = rp[3u];
        rows[i].pool_stride = mk_read_u32_le(rp + 4u);
        rows[i].n_pool      = mk_read_u32_le(rp + 8u);
        rows[i].reserved    = mk_read_u32_le(rp + 12u);
        pos += MK_MHSP_LAYER_ROW_BYTES;
        st = mk_mhsp_validate_row(&h, &rows[i], env.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
    }
    st = mk_mhsp_validate_table(&h, rows, expected_rows);
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    /* Pre-validate exact wire body bytes AND full materialized FP32 ceiling before allocating. */
    f3[0] = (uint64_t)ple_el;   f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_bytes);
    if (st == MK_OK) {
        f3[0] = (uint64_t)env.n_pos; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_hist_bytes);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)nextn_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_bytes);
    }
    if (st != MK_OK) {
        free(rows);
        return st;
    }

    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = rows[i].presence;
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            size_t kv_pair = 0u;
            f3[0] = 2u; f3[1] = (uint64_t)kv_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_pair);
            if (st != MK_OK || !mk_add_size(expected_body, kv_pair, &expected_body) ||
                !mk_add_size(expanded_body, kv_fp32_pair_bytes, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t ring_b = 0u, pooled_b = 0u;
            f3[0] = (uint64_t)ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
            if (st == MK_OK) {
                f3[0] = (uint64_t)rows[i].n_pool; f3[1] = (uint64_t)h.idx_hd; f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pooled_b);
            }
            if (st != MK_OK ||
                !mk_add_size(expected_body, ring_b, &expected_body) ||
                !mk_add_size(expected_body, pooled_b, &expected_body) ||
                !mk_add_size(expanded_body, ring_b, &expanded_body) ||
                !mk_add_size(expanded_body, pooled_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            size_t conv_b = 0u;
            f3[0] = (uint64_t)conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
            if (st != MK_OK || !mk_add_size(expected_body, conv_b, &expected_body) ||
                !mk_add_size(expanded_body, conv_b, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u, fp32_sb = 0u;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st == MK_OK) {
                f3[0] = (uint64_t)state_el; f3[1] = 4u;
                st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
            }
            if (st != MK_OK || !mk_add_size(expected_body, wire_sb, &expected_body) ||
                !mk_add_size(expanded_body, fp32_sb, &expanded_body)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_OVERFLOW;
            }
        }
    }
    if (!mk_add_size(expected_body, ple_bytes, &expected_body) ||
        !mk_add_size(expected_body, tok_hist_bytes, &expected_body) ||
        !mk_add_size(expected_body, nextn_bytes, &expected_body)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (expected_body != (payload_len - pos)) {
        free(rows);
        return (expected_body > (payload_len - pos)) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }
    if (!mk_add_size((size_t)env.header_bytes, expected_rows * MK_MHSP_LAYER_ROW_BYTES, &expanded_total) ||
        !mk_add_size(expanded_total, expanded_body, &expanded_total) ||
        !mk_add_size(expanded_total, ple_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, tok_hist_bytes, &expanded_total) ||
        !mk_add_size(expanded_total, nextn_bytes, &expanded_total)) {
        free(rows);
        return MK_ERR_OVERFLOW;
    }
    if (expanded_total > MK_MAX_PAGE_BYTES) {
        free(rows);
        return MK_ERR_SIZE_LIMIT;
    }

    out->envelope = env;
    out->header = h;
    out->n_layer_rows = expected_rows;
    out->layers = (mk_mhsp_layer_t *)calloc(expected_rows > 0u ? expected_rows : 1u,
                                            sizeof(mk_mhsp_layer_t));
    if (out->layers == NULL) {
        free(rows);
        memset(out, 0, sizeof(*out));
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < expected_rows; ++i) {
        out->layers[i].row = rows[i];
    }
    free(rows);

    /* Section 1: QSA / MTP KV (K then V per layer) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            uint8_t *kb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            uint8_t *vb = (uint8_t *)malloc(kv_bytes > 0u ? kv_bytes : 1u);
            if (kb == NULL || vb == NULL) {
                free(kb);
                free(vb);
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            memcpy(kb, payload + pos, kv_bytes);
            pos += kv_bytes;
            memcpy(vb, payload + pos, kv_bytes);
            pos += kv_bytes;
            out->layers[i].k_bytes = kb;
            out->layers[i].v_bytes = vb;
            out->layers[i].kv_bytes_len = kv_bytes;

            st = mk_hybrid_kv_validate_finite(kb, kv_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(vb, kv_bytes, h.kv_type,
                                                  env.n_pos, h.n_kv_heads, h.head_dim);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
        }
    }

    /* Section 2: Indexer state (64-entry ring + pooled keys) */
    for (i = 0u; i < expected_rows; ++i) {
        if ((out->layers[i].row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0u;
            f3[0] = (uint64_t)out->layers[i].row.n_pool;
            f3[1] = (uint64_t)h.idx_hd;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &pooled_el);
            if (st == MK_OK) {
                st = mk_read_f32_alloc(payload, payload_len, &pos, ring_el,
                                       &out->layers[i].indexer_ring);
            }
            if (st == MK_OK) {
                out->layers[i].indexer_ring_len = ring_el;
                st = mk_read_f32_alloc(payload, payload_len, &pos, pooled_el,
                                       &out->layers[i].indexer_pooled_keys);
            }
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].indexer_pooled_len = pooled_el;
        }
    }

    /* Section 3: GDN conv_state (FP32) + gdn_state (v1 FP32 / v2 disk-quant -> FP32) */
    for (i = 0u; i < expected_rows; ++i) {
        uint8_t p = out->layers[i].row.presence;
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                                   &out->layers[i].gdn_conv_state);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            out->layers[i].gdn_conv_len = conv_el;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            size_t wire_sb = 0u;
            float *s_f32;
            st = mk_hybrid_recurrent_encoded_len(state_el, env.recurrent_quant, &wire_sb);
            if (st != MK_OK) {
                mk_mhsp_page_free(out);
                return st;
            }
            s_f32 = (float *)malloc((state_el > 0u ? state_el : 1u) * sizeof(float));
            if (s_f32 == NULL) {
                mk_mhsp_page_free(out);
                return MK_ERR_ALLOC;
            }
            st = mk_hybrid_recurrent_decode(payload + pos, wire_sb, state_el,
                                            env.recurrent_quant, s_f32);
            if (st != MK_OK) {
                free(s_f32);
                mk_mhsp_page_free(out);
                return st;
            }
            pos += wire_sb;
            out->layers[i].gdn_state = s_f32;
            out->layers[i].gdn_state_len = state_el;
        }
    }

    /* Section 4: PLE conv_state, tok_hist, last_h_nextn */
    st = mk_read_f32_alloc(payload, payload_len, &pos, ple_el, &out->ple_conv);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->ple_conv_len = ple_el;

    out->tok_hist = (int32_t *)malloc((size_t)env.n_pos * sizeof(int32_t));
    if (out->tok_hist == NULL) {
        mk_mhsp_page_free(out);
        return MK_ERR_ALLOC;
    }
    out->tok_hist_len = (size_t)env.n_pos;
    {
        uint8_t tok_sha[MK_SHA256_BYTES];
        const uint8_t *tok_wire = payload + pos;
        for (i = 0u; i < (size_t)env.n_pos; ++i) {
            int32_t tok = mk_read_i32_le(payload + pos);
            pos += 4u;
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)h.vocab) {
                mk_mhsp_page_free(out);
                return MK_ERR_BAD_HEADER;
            }
            out->tok_hist[i] = tok;
        }
        /* Normative spec/MHSP-v2.md invariant: prefix_token_sha256 == SHA256(le32(tok_hist)). */
        mk_sha256(tok_wire, (size_t)env.n_pos * 4u, tok_sha);
        if (!mk_ct_eq(tok_sha, env.prefix_token_sha256, MK_SHA256_BYTES)) {
            mk_mhsp_page_free(out);
            return MK_ERR_DIGEST_MISMATCH;
        }
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, nextn_el, &out->last_h_nextn);
    if (st != MK_OK) {
        mk_mhsp_page_free(out);
        return st;
    }
    out->last_h_nextn_len = nextn_el;

    if (pos != payload_len) {
        mk_mhsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_mhsp_encode(
    const mk_mhsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t kv_bytes = 0u, kv_fp32_pair_bytes = 0u, ring_el = 0u, conv_el = 0u, state_el = 0u, ple_el = 0u, nextn_el = 0u;
    uint64_t exp_rows_u64 = 0u;
    mk_mhsp_layer_row_t *rows = NULL;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u, n_gdn_rows = 0u, n_kv_rows = 0u, expanded_total = 0u;
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!mk_hybrid_quant_is_valid(quant)) {
        return MK_ERR_BAD_QUANT;
    }

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    st = mk_mhsp_geometry(&page->header, page->envelope.n_pos, &kv_bytes, &kv_fp32_pair_bytes,
                          &ring_el, &conv_el, &state_el, &ple_el, &nextn_el);
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_u64((uint64_t)page->header.n_layers, (uint64_t)page->header.has_mtp, &exp_rows_u64) ||
        (uint64_t)page->n_layer_rows != exp_rows_u64) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_layer_rows > 0u && page->layers == NULL) ||
        (ple_el > 0u && page->ple_conv == NULL) ||
        (page->tok_hist == NULL) ||
        (nextn_el > 0u && page->last_h_nextn == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    if (page->ple_conv_len != ple_el || page->tok_hist_len != (size_t)page->envelope.n_pos ||
        page->last_h_nextn_len != nextn_el) {
        return MK_ERR_BAD_HEADER;
    }

    rows = (mk_mhsp_layer_row_t *)calloc(page->n_layer_rows > 0u ? page->n_layer_rows : 1u,
                                         sizeof(mk_mhsp_layer_row_t));
    if (rows == NULL) {
        return MK_ERR_ALLOC;
    }
    for (i = 0u; i < page->n_layer_rows; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        uint8_t p = l->row.presence;
        rows[i] = l->row;
        st = mk_mhsp_validate_row(&page->header, &rows[i], page->envelope.n_pos);
        if (st != MK_OK) {
            free(rows);
            return st;
        }
        /* Fail closed on orphan K or V buffers as well as mismatched presence flags. */
        if (((p & MK_MHSP_PRESENCE_KV) != 0u) != (l->k_bytes != NULL) ||
            ((p & MK_MHSP_PRESENCE_KV) != 0u) != (l->v_bytes != NULL) ||
            ((p & MK_MHSP_PRESENCE_KV) != 0u && l->kv_bytes_len != kv_bytes) ||
            ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) != (l->indexer_ring != NULL) ||
            ((p & MK_MHSP_PRESENCE_CONV) != 0u) != (l->gdn_conv_state != NULL) ||
            ((p & MK_MHSP_PRESENCE_GDN) != 0u) != (l->gdn_state != NULL)) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
            n_kv_rows += 1u;
        }
        if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
            if (l->gdn_state_len != state_el) {
                free(rows);
                return MK_ERR_BAD_HEADER;
            }
            n_gdn_rows += 1u;
        }
        if ((p & MK_MHSP_PRESENCE_CONV) != 0u && l->gdn_conv_len != conv_el) {
            free(rows);
            return MK_ERR_BAD_HEADER;
        }
        if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            uint64_t f2[2];
            size_t pooled_el = 0u;
            f2[0] = (uint64_t)l->row.n_pool;
            f2[1] = (uint64_t)page->header.idx_hd;
            st = mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES, &pooled_el);
            if (st != MK_OK || l->indexer_ring_len != ring_el ||
                l->indexer_pooled_len != pooled_el ||
                (pooled_el > 0u && l->indexer_pooled_keys == NULL)) {
                free(rows);
                return (st != MK_OK) ? st : MK_ERR_BAD_HEADER;
            }
        }
    }
    st = mk_mhsp_validate_table(&page->header, rows, page->n_layer_rows);
    free(rows);
    if (st != MK_OK) {
        return st;
    }

    /* Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers. */
    {
        size_t row_table_b = 0u, ple_b = 0u, tok_b = 0u, nextn_b = 0u;
        size_t kv_wire_pair = 0u, ring_b = 0u, conv_b = 0u, wire_sb = 0u, fp32_sb = 0u;
        size_t wire_body = 0u, exp_body = 0u, tail_b = 0u, pre_payload = 0u;
        uint64_t f3[3];
        header_bytes = MK_HYBRID_ENVELOPE_BYTES + MK_MHSP_FIXED_HEADER_BYTES;
        f3[0] = (uint64_t)page->n_layer_rows; f3[1] = (uint64_t)MK_MHSP_LAYER_ROW_BYTES;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &row_table_b);
        if (st == MK_OK) {
            f3[0] = (uint64_t)ple_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ple_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->envelope.n_pos; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &tok_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)nextn_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &nextn_b);
        }
        if (st == MK_OK) {
            f3[0] = 2u; f3[1] = (uint64_t)kv_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &kv_wire_pair);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)ring_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &ring_b);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)conv_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
        }
        if (st == MK_OK) {
            st = mk_hybrid_recurrent_encoded_len(state_el, quant, &wire_sb);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)state_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
        }
        if (st != MK_OK) {
            return st;
        }
        for (i = 0u; i < page->n_layer_rows; ++i) {
            uint8_t p = page->layers[i].row.presence;
            if ((p & MK_MHSP_PRESENCE_KV) != 0u) {
                if (!mk_add_size(wire_body, kv_wire_pair, &wire_body) ||
                    !mk_add_size(exp_body, kv_fp32_pair_bytes, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_INDEXER) != 0u) {
                size_t pool_b = 0u;
                f3[0] = (uint64_t)page->layers[i].row.n_pool;
                f3[1] = (uint64_t)page->header.idx_hd;
                f3[2] = 4u;
                st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &pool_b);
                if (st != MK_OK) {
                    return st;
                }
                if (!mk_add_size(wire_body, ring_b, &wire_body) ||
                    !mk_add_size(wire_body, pool_b, &wire_body) ||
                    !mk_add_size(exp_body, ring_b, &exp_body) ||
                    !mk_add_size(exp_body, pool_b, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_CONV) != 0u) {
                if (!mk_add_size(wire_body, conv_b, &wire_body) ||
                    !mk_add_size(exp_body, conv_b, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
            if ((p & MK_MHSP_PRESENCE_GDN) != 0u) {
                if (!mk_add_size(wire_body, wire_sb, &wire_body) ||
                    !mk_add_size(exp_body, fp32_sb, &exp_body)) {
                    return MK_ERR_OVERFLOW;
                }
            }
        }
        if (!mk_add_size(ple_b, tok_b, &tail_b) ||
            !mk_add_size(tail_b, nextn_b, &tail_b) ||
            !mk_add_size(row_table_b, wire_body, &pre_payload) ||
            !mk_add_size(pre_payload, tail_b, &pre_payload) ||
            !mk_add_size(header_bytes, pre_payload, &total)) {
            return MK_ERR_OVERFLOW;
        }
        if (total > MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        if (!mk_add_size(header_bytes, row_table_b, &expanded_total) ||
            !mk_add_size(expanded_total, exp_body, &expanded_total) ||
            !mk_add_size(expanded_total, tail_b, &expanded_total)) {
            return MK_ERR_OVERFLOW;
        }
        if (expanded_total > MK_MAX_PAGE_BYTES) {
            return MK_ERR_SIZE_LIMIT;
        }
        (void)n_gdn_rows;
        (void)n_kv_rows;
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_mhsp_header_t *h = &page->header;
        uint32_t u32s[18];
        u32s[0]  = h->hidden;     u32s[1]  = h->n_layers;  u32s[2]  = h->n_qsa;
        u32s[3]  = h->n_gdn;      u32s[4]  = h->n_kv_heads; u32s[5] = h->head_dim;
        u32s[6]  = h->idx_hd;     u32s[7]  = h->idx_kpool; u32s[8]  = h->ple_index;
        u32s[9]  = h->hc;         u32s[10] = h->gdn_nk;    u32s[11] = h->gdn_nv;
        u32s[12] = h->gdn_dk;     u32s[13] = h->gdn_dv;    u32s[14] = h->gdn_dconv;
        u32s[15] = h->ple_conv_k; u32s[16] = h->ple_ngram; u32s[17] = h->vocab;
        for (i = 0u; i < 18u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->has_mtp);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->enable_thinking);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->reserved);
    }

    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_row_t *r = &page->layers[i].row;
        st = mk_buf_push_u16(&payload, r->layer_id);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->layer_type);
        if (st == MK_OK) st = mk_buf_push_u8(&payload, r->presence);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->pool_stride);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->n_pool);
        if (st == MK_OK) st = mk_buf_push_u32(&payload, r->reserved);
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_KV) != 0u) {
            st = mk_hybrid_kv_validate_finite(l->k_bytes, kv_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
            if (st == MK_OK) {
                st = mk_hybrid_kv_validate_finite(l->v_bytes, kv_bytes, page->header.kv_type,
                                                  page->envelope.n_pos, page->header.n_kv_heads,
                                                  page->header.head_dim);
            }
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->k_bytes, kv_bytes);
            if (st == MK_OK) st = mk_buf_push_bytes(&payload, l->v_bytes, kv_bytes);
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_INDEXER) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->indexer_ring, l->indexer_ring_len);
            if (st == MK_OK) {
                st = mk_buf_push_f32_slice(&payload, l->indexer_pooled_keys, l->indexer_pooled_len);
            }
        }
    }
    for (i = 0u; i < page->n_layer_rows && st == MK_OK; ++i) {
        const mk_mhsp_layer_t *l = &page->layers[i];
        if ((l->row.presence & MK_MHSP_PRESENCE_CONV) != 0u) {
            st = mk_buf_push_f32_slice(&payload, l->gdn_conv_state, l->gdn_conv_len);
        }
        if (st == MK_OK && (l->row.presence & MK_MHSP_PRESENCE_GDN) != 0u) {
            st = mk_buf_push_recurrent(&payload, l->gdn_state, l->gdn_state_len, quant);
        }
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->ple_conv, page->ple_conv_len);
    {
        mk_sha256_ctx_t tok_ctx;
        uint8_t tok_sha[MK_SHA256_BYTES];
        mk_sha256_init(&tok_ctx);
        for (i = 0u; i < page->tok_hist_len && st == MK_OK; ++i) {
            int32_t tok = page->tok_hist[i];
            uint8_t le[4];
            if (tok < 0 || (uint64_t)(uint32_t)tok >= (uint64_t)page->header.vocab) {
                st = MK_ERR_BAD_HEADER;
                break;
            }
            mk_write_i32_le(le, tok);
            mk_sha256_update(&tok_ctx, le, 4u);
            st = mk_buf_push_bytes(&payload, le, 4u);
        }
        if (st == MK_OK) {
            mk_sha256_final(&tok_ctx, tok_sha);
            if (!mk_ct_eq(tok_sha, page->envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
                st = MK_ERR_DIGEST_MISMATCH;
            }
        }
    }
    if (st == MK_OK) st = mk_buf_push_f32_slice(&payload, page->last_h_nextn, page->last_h_nextn_len);

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK) {
        uint64_t exp_t = (uint64_t)total;
        if (n_gdn_rows > 0u) {
            size_t fp32_sb = 0u, wire_sb = 0u;
            uint64_t f2[2];
            f2[0] = (uint64_t)state_el; f2[1] = 4u;
            st = mk_checked_byte_len(f2, 2u, MK_MAX_PAGE_BYTES, &fp32_sb);
            if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(state_el, quant, &wire_sb);
            if (st == MK_OK) {
                size_t delta = (fp32_sb > wire_sb) ? (fp32_sb - wire_sb) : 0u;
                uint64_t extra = 0u;
                if (!mk_mul_u64((uint64_t)delta, (uint64_t)n_gdn_rows, &extra) ||
                    !mk_add_u64(exp_t, extra, &exp_t)) {
                    st = MK_ERR_OVERFLOW;
                }
            }
        }
        if (st == MK_OK && n_kv_rows > 0u) {
            uint64_t wire_kv_pair = 0u, kv_delta = 0u, extra = 0u;
            if (!mk_mul_u64(2u, (uint64_t)kv_bytes, &wire_kv_pair)) {
                st = MK_ERR_OVERFLOW;
            } else {
                kv_delta = ((uint64_t)kv_fp32_pair_bytes > wire_kv_pair)
                               ? ((uint64_t)kv_fp32_pair_bytes - wire_kv_pair)
                               : 0u;
                if (!mk_mul_u64(kv_delta, (uint64_t)n_kv_rows, &extra) ||
                    !mk_add_u64(exp_t, extra, &exp_t)) {
                    st = MK_ERR_OVERFLOW;
                }
            }
        }
        if (st == MK_OK) {
            if (exp_t > (uint64_t)MK_MAX_PAGE_BYTES) {
                st = MK_ERR_SIZE_LIMIT;
            } else {
                expanded_total = (size_t)exp_t;
                (void)expanded_total;
            }
        }
    }
    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "MHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * CHSP v1 / v2 (Cascade 3) Codec
 * -------------------------------------------------------------------------- */

static mk_status_t mk_chsp_validate_metadata(
    const uint8_t *pc, uint16_t pc_len,
    const uint8_t *lp, uint16_t lp_len,
    uint32_t n_mamba, uint32_t n_attn) {
    size_t i;
    for (i = 0u; i < (size_t)pc_len; ++i) {
        if (pc[i] < 0x20u || pc[i] > 0x7Eu) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (lp_len > 0u) {
        uint32_t cnt_m = 0u, cnt_a = 0u;
        for (i = 0u; i < (size_t)lp_len; ++i) {
            uint8_t c = lp[i];
            if (c == 'M') {
                cnt_m += 1u;
            } else if (c == 'A' || c == '*') {
                cnt_a += 1u;
            } else if (c == 'E' || c == '-') {
                /* MoE / MLP layer marker */
            } else {
                return MK_ERR_BAD_HEADER;
            }
        }
        if (cnt_m != n_mamba || cnt_a != n_attn) {
            return MK_ERR_BAD_HEADER;
        }
    }
    return MK_OK;
}

static mk_status_t mk_chsp_geometry(
    const mk_chsp_header_t *h, uint32_t n_pos,
    size_t *out_conv_el, size_t *out_ssm_el,
    size_t *out_attn_tensor_bytes, size_t *out_attn_fp32_pair_bytes) {
    uint64_t groups = 0u, conv_dim = 0u;
    uint64_t f4[4];
    mk_status_t st;

    if (h->last_hidden_valid != 1u || h->hidden == 0u || h->head_dim == 0u ||
        h->n_kv_heads == 0u || h->ssm_conv_kernel == 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 65536u || h->n_attn > 65536u) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->rope_dim != 0u && ((h->rope_dim % 2u) != 0u || h->rope_dim > h->head_dim)) {
        return MK_ERR_BAD_HEADER;
    }
    if (h->n_mamba > 0u) {
        uint64_t expected_inner = 0u;
        if (h->ssm_n_heads == 0u || h->ssm_head_dim == 0u || h->ssm_state_size == 0u) {
            return MK_ERR_BAD_HEADER;
        }
        if (!mk_mul_u64((uint64_t)h->ssm_n_heads, (uint64_t)h->ssm_head_dim, &expected_inner) ||
            expected_inner != (uint64_t)h->ssm_inner_size) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (h->kv_type != MK_HYBRID_KV_F16 && h->kv_type != MK_HYBRID_KV_Q8_0) {
        return MK_ERR_BAD_QUANT;
    }
    st = mk_hybrid_kv_tensor_bytes(h->kv_type, n_pos, h->n_kv_heads, h->head_dim,
                                   out_attn_tensor_bytes);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = 2u;
    f4[1] = (uint64_t)n_pos;
    f4[2] = (uint64_t)h->n_kv_heads;
    f4[3] = (uint64_t)h->head_dim;
    {
        size_t attn_el_pair = 0u;
        st = mk_checked_byte_len(f4, 4u, MK_MAX_PAGE_BYTES / 4u, &attn_el_pair);
        if (st != MK_OK) {
            return st;
        }
        *out_attn_fp32_pair_bytes = attn_el_pair * 4u;
    }
    if (!mk_mul_u64((uint64_t)h->ssm_n_groups, (uint64_t)h->ssm_state_size, &groups) ||
        !mk_mul_u64(groups, 2u, &groups) ||
        !mk_add_u64((uint64_t)h->ssm_inner_size, groups, &conv_dim)) {
        return MK_ERR_OVERFLOW;
    }
    f4[0] = (uint64_t)(h->ssm_conv_kernel - 1u);
    f4[1] = conv_dim;
    st = mk_checked_byte_len(f4, 2u, MK_MAX_PAGE_BYTES, out_conv_el);
    if (st != MK_OK) {
        return st;
    }
    f4[0] = (uint64_t)h->ssm_n_heads;
    f4[1] = (uint64_t)h->ssm_head_dim;
    f4[2] = (uint64_t)h->ssm_state_size;
    return mk_checked_byte_len(f4, 3u, MK_MAX_PAGE_BYTES, out_ssm_el);
}

MK_API void mk_chsp_page_free(mk_chsp_page_t *page) {
    size_t i;
    if (page == NULL) {
        return;
    }
    free(page->header.position_contract);
    free(page->header.layer_pattern);
    if (page->mamba_layers != NULL) {
        for (i = 0u; i < page->n_mamba_layers; ++i) {
            free(page->mamba_layers[i].conv_state);
            free(page->mamba_layers[i].ssm_state);
        }
        free(page->mamba_layers);
    }
    if (page->attn_layers != NULL) {
        for (i = 0u; i < page->n_attn_layers; ++i) {
            free(page->attn_layers[i].k_bytes);
            free(page->attn_layers[i].v_bytes);
        }
        free(page->attn_layers);
    }
    free(page->last_hidden);
    memset(page, 0, sizeof(*page));
}

MK_API mk_status_t mk_chsp_decode(const uint8_t *data, size_t len, mk_chsp_page_t *out) {
    mk_hybrid_envelope_t env;
    mk_chsp_header_t h;
    const uint8_t *fh;
    const uint8_t *payload;
    size_t fh_len, payload_len;
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u, attn_fp32_pair_bytes = 0u;
    size_t conv_bytes = 0u, ssm_bytes = 0u, mamba_layer_b = 0u;
    size_t total_mamba = 0u, total_attn = 0u, last_hidden_b = 0u, exp_payload = 0u;
    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u, exp_total_attn = 0u, exp_total = 0u;
    uint64_t f3[3];
    size_t pos = 0u;
    size_t i;
    mk_status_t st;

    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
    if (data == NULL || out == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (len < 4u) {
        return MK_ERR_TRUNCATED;
    }
    if (memcmp(data, "CHSP", 4u) != 0) {
        return MK_ERR_BAD_MAGIC;
    }
    st = mk_hybrid_envelope_decode(data, len, &env);
    if (st != MK_OK) {
        return st;
    }
    fh_len = (size_t)env.header_bytes - MK_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MK_CHSP_FIXED_HEADER_BYTES) {
        return MK_ERR_TRUNCATED;
    }
    fh = data + MK_HYBRID_ENVELOPE_BYTES;
    payload = data + env.header_bytes;
    payload_len = (size_t)env.payload_bytes;

    memset(&h, 0, sizeof(h));
    h.hidden                = mk_read_u32_le(fh + 0u);
    h.n_mamba               = mk_read_u32_le(fh + 4u);
    h.n_attn                = mk_read_u32_le(fh + 8u);
    h.n_heads               = mk_read_u32_le(fh + 12u);
    h.n_kv_heads            = mk_read_u32_le(fh + 16u);
    h.head_dim              = mk_read_u32_le(fh + 20u);
    h.rope_dim              = mk_read_u32_le(fh + 24u);
    h.ssm_conv_kernel       = mk_read_u32_le(fh + 28u);
    h.ssm_inner_size        = mk_read_u32_le(fh + 32u);
    h.ssm_n_groups          = mk_read_u32_le(fh + 36u);
    h.ssm_state_size        = mk_read_u32_le(fh + 40u);
    h.ssm_n_heads           = mk_read_u32_le(fh + 44u);
    h.ssm_head_dim          = mk_read_u32_le(fh + 48u);
    h.kv_type               = fh[52u];
    h.last_hidden_valid     = fh[53u];
    h.position_contract_len = mk_read_u16_le(fh + 54u);
    h.layer_pattern_len     = mk_read_u16_le(fh + 56u);

    {
        size_t need_fh = MK_CHSP_FIXED_HEADER_BYTES +
                         (size_t)h.position_contract_len +
                         (size_t)h.layer_pattern_len;
        if (need_fh != fh_len) {
            return (need_fh > fh_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
        }
    }
    st = mk_chsp_validate_metadata(
        fh + MK_CHSP_FIXED_HEADER_BYTES, h.position_contract_len,
        fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len, h.layer_pattern_len,
        h.n_mamba, h.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry(&h, env.n_pos, &conv_el, &ssm_el, &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }

    /* Validate exact wire payload length AND full materialized FP32 decompression-bomb ceiling. */
    f3[0] = (uint64_t)conv_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_bytes);
    if (st == MK_OK) st = mk_hybrid_recurrent_encoded_len(ssm_el, env.recurrent_quant, &ssm_bytes);
    if (st == MK_OK && !mk_add_size(conv_bytes, ssm_bytes, &mamba_layer_b)) {
        st = MK_ERR_OVERFLOW;
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)mamba_layer_b;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
        st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size(total_mamba, total_attn, &exp_payload) ||
        !mk_add_size(exp_payload, last_hidden_b, &exp_payload)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_payload != payload_len) {
        return (exp_payload > payload_len) ? MK_ERR_TRUNCATED : MK_ERR_TRAILING_BYTES;
    }

    if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
        return MK_ERR_OVERFLOW;
    }
    f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
    st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)h.n_attn; f3[1] = (uint64_t)attn_fp32_pair_bytes;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn);
    }
    if (st != MK_OK) {
        return st;
    }
    if (!mk_add_size((size_t)env.header_bytes, exp_total_mamba, &exp_total) ||
        !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
        !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
        return MK_ERR_OVERFLOW;
    }
    if (exp_total > MK_MAX_PAGE_BYTES) {
        return MK_ERR_SIZE_LIMIT;
    }

    out->envelope = env;
    out->header = h;
    if (h.position_contract_len > 0u) {
        out->header.position_contract = (uint8_t *)malloc((size_t)h.position_contract_len + 1u);
        if (out->header.position_contract == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.position_contract, fh + MK_CHSP_FIXED_HEADER_BYTES,
               h.position_contract_len);
        out->header.position_contract[h.position_contract_len] = 0u;
    }
    if (h.layer_pattern_len > 0u) {
        out->header.layer_pattern = (uint8_t *)malloc((size_t)h.layer_pattern_len + 1u);
        if (out->header.layer_pattern == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(out->header.layer_pattern,
               fh + MK_CHSP_FIXED_HEADER_BYTES + h.position_contract_len,
               h.layer_pattern_len);
        out->header.layer_pattern[h.layer_pattern_len] = 0u;
    }

    out->n_mamba_layers = (size_t)h.n_mamba;
    out->mamba_layers = (mk_chsp_mamba_layer_t *)calloc(
        out->n_mamba_layers > 0u ? out->n_mamba_layers : 1u, sizeof(mk_chsp_mamba_layer_t));
    out->n_attn_layers = (size_t)h.n_attn;
    out->attn_layers = (mk_chsp_attn_layer_t *)calloc(
        out->n_attn_layers > 0u ? out->n_attn_layers : 1u, sizeof(mk_chsp_attn_layer_t));
    if (out->mamba_layers == NULL || out->attn_layers == NULL) {
        mk_chsp_page_free(out);
        return MK_ERR_ALLOC;
    }

    for (i = 0u; i < out->n_mamba_layers; ++i) {
        float *ssm_f32;
        st = mk_read_f32_alloc(payload, payload_len, &pos, conv_el,
                               &out->mamba_layers[i].conv_state);
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
        out->mamba_layers[i].conv_len = conv_el;

        ssm_f32 = (float *)malloc((ssm_el > 0u ? ssm_el : 1u) * sizeof(float));
        if (ssm_f32 == NULL) {
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        st = mk_hybrid_recurrent_decode(payload + pos, ssm_bytes, ssm_el,
                                        env.recurrent_quant, ssm_f32);
        if (st != MK_OK) {
            free(ssm_f32);
            mk_chsp_page_free(out);
            return st;
        }
        pos += ssm_bytes;
        out->mamba_layers[i].ssm_state = ssm_f32;
        out->mamba_layers[i].ssm_len = ssm_el;
    }

    for (i = 0u; i < out->n_attn_layers; ++i) {
        uint8_t *kb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        uint8_t *vb = (uint8_t *)malloc(attn_bytes > 0u ? attn_bytes : 1u);
        if (kb == NULL || vb == NULL) {
            free(kb);
            free(vb);
            mk_chsp_page_free(out);
            return MK_ERR_ALLOC;
        }
        memcpy(kb, payload + pos, attn_bytes);
        pos += attn_bytes;
        memcpy(vb, payload + pos, attn_bytes);
        pos += attn_bytes;
        out->attn_layers[i].k_bytes = kb;
        out->attn_layers[i].v_bytes = vb;
        out->attn_layers[i].kv_bytes_len = attn_bytes;

        st = mk_hybrid_kv_validate_finite(kb, attn_bytes, h.kv_type,
                                          env.n_pos, h.n_kv_heads, h.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(vb, attn_bytes, h.kv_type,
                                              env.n_pos, h.n_kv_heads, h.head_dim);
        }
        if (st != MK_OK) {
            mk_chsp_page_free(out);
            return st;
        }
    }

    st = mk_read_f32_alloc(payload, payload_len, &pos, (size_t)h.hidden, &out->last_hidden);
    if (st != MK_OK) {
        mk_chsp_page_free(out);
        return st;
    }
    out->last_hidden_len = (size_t)h.hidden;

    if (pos != payload_len) {
        mk_chsp_page_free(out);
        return MK_ERR_TRAILING_BYTES;
    }
    return MK_OK;
}

MK_API mk_status_t mk_chsp_encode(
    const mk_chsp_page_t *page, mk_hybrid_recurrent_quant_t quant,
    uint8_t **out_bytes, size_t *out_len) {
    size_t conv_el = 0u, ssm_el = 0u, attn_bytes = 0u, attn_fp32_pair_bytes = 0u;
    mk_buf_t fh, payload, out;
    mk_hybrid_envelope_t env;
    size_t header_bytes = 0u, total = 0u;
    size_t exp_mamba_el = 0u, exp_mamba_layer = 0u, exp_total_mamba = 0u;
    size_t exp_total_attn = 0u, last_hidden_b = 0u, exp_total = 0u;
    uint64_t f3[3];
    size_t i;
    mk_status_t st;

    if (out_bytes != NULL) { *out_bytes = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (page == NULL || out_bytes == NULL || out_len == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (!mk_hybrid_quant_is_valid(quant)) {
        return MK_ERR_BAD_QUANT;
    }

    if (page->envelope.n_pos == 0u || page->envelope.tmax == 0u ||
        page->envelope.n_pos > page->envelope.tmax) {
        return MK_ERR_BAD_HEADER;
    }
    if ((page->n_mamba_layers > 0u && page->mamba_layers == NULL) ||
        (page->n_attn_layers > 0u && page->attn_layers == NULL) ||
        (page->last_hidden == NULL) ||
        (page->header.position_contract_len > 0u && page->header.position_contract == NULL) ||
        (page->header.layer_pattern_len > 0u && page->header.layer_pattern == NULL)) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_chsp_validate_metadata(
        page->header.position_contract, page->header.position_contract_len,
        page->header.layer_pattern, page->header.layer_pattern_len,
        page->header.n_mamba, page->header.n_attn);
    if (st != MK_OK) {
        return st;
    }
    st = mk_chsp_geometry(&page->header, page->envelope.n_pos, &conv_el, &ssm_el,
                          &attn_bytes, &attn_fp32_pair_bytes);
    if (st != MK_OK) {
        return st;
    }
    if (page->n_mamba_layers != (size_t)page->header.n_mamba ||
        page->n_attn_layers != (size_t)page->header.n_attn ||
        page->last_hidden_len != (size_t)page->header.hidden) {
        return MK_ERR_BAD_HEADER;
    }

    /* Pre-validate aggregate wire AND expanded FP32 budgets BEFORE allocating payload buffers. */
    {
        size_t conv_b = 0u, ssm_b = 0u, mamba_layer_w = 0u;
        size_t total_mamba_w = 0u, total_attn_w = 0u, pre_payload = 0u;
        size_t fh_len_pre = MK_CHSP_FIXED_HEADER_BYTES
                            + (size_t)page->header.position_contract_len
                            + (size_t)page->header.layer_pattern_len;
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh_len_pre, &header_bytes)) {
            return MK_ERR_OVERFLOW;
        }
        f3[0] = (uint64_t)conv_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &conv_b);
        if (st == MK_OK) {
            st = mk_hybrid_recurrent_encoded_len(ssm_el, quant, &ssm_b);
        }
        if (st == MK_OK && !mk_add_size(conv_b, ssm_b, &mamba_layer_w)) {
            st = MK_ERR_OVERFLOW;
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_mamba; f3[1] = (uint64_t)mamba_layer_w;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &total_mamba_w);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_attn; f3[1] = 2u; f3[2] = (uint64_t)attn_bytes;
            st = mk_checked_byte_len(f3, 3u, MK_MAX_PAGE_BYTES, &total_attn_w);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.hidden; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
        }
        if (st == MK_OK) {
            if (!mk_add_size(total_mamba_w, total_attn_w, &pre_payload) ||
                !mk_add_size(pre_payload, last_hidden_b, &pre_payload) ||
                !mk_add_size(header_bytes, pre_payload, &total)) {
                st = MK_ERR_OVERFLOW;
            } else if (total > MK_MAX_PAGE_BYTES) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st == MK_OK && !mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
            st = MK_ERR_OVERFLOW;
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
        }
        if (st == MK_OK) {
            f3[0] = (uint64_t)page->header.n_attn; f3[1] = (uint64_t)attn_fp32_pair_bytes;
            st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn);
        }
        if (st == MK_OK) {
            if (!mk_add_size(header_bytes, exp_total_mamba, &exp_total) ||
                !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
                !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
                st = MK_ERR_OVERFLOW;
            } else if (exp_total > MK_MAX_PAGE_BYTES) {
                st = MK_ERR_SIZE_LIMIT;
            }
        }
        if (st != MK_OK) {
            return st;
        }
    }

    memset(&fh, 0, sizeof(fh));
    memset(&payload, 0, sizeof(payload));
    memset(&out, 0, sizeof(out));

    {
        const mk_chsp_header_t *h = &page->header;
        uint32_t u32s[13];
        u32s[0]  = h->hidden;          u32s[1]  = h->n_mamba;
        u32s[2]  = h->n_attn;          u32s[3]  = h->n_heads;
        u32s[4]  = h->n_kv_heads;      u32s[5]  = h->head_dim;
        u32s[6]  = h->rope_dim;        u32s[7]  = h->ssm_conv_kernel;
        u32s[8]  = h->ssm_inner_size;  u32s[9]  = h->ssm_n_groups;
        u32s[10] = h->ssm_state_size;  u32s[11] = h->ssm_n_heads;
        u32s[12] = h->ssm_head_dim;
        for (i = 0u; i < 13u && st == MK_OK; ++i) {
            st = mk_buf_push_u32(&fh, u32s[i]);
        }
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->kv_type);
        if (st == MK_OK) st = mk_buf_push_u8(&fh, h->last_hidden_valid);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_u16(&fh, h->layer_pattern_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->position_contract, h->position_contract_len);
        if (st == MK_OK) st = mk_buf_push_bytes(&fh, h->layer_pattern, h->layer_pattern_len);
    }

    for (i = 0u; i < page->n_mamba_layers && st == MK_OK; ++i) {
        const mk_chsp_mamba_layer_t *ml = &page->mamba_layers[i];
        if (ml->conv_len != conv_el || ml->ssm_len != ssm_el) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_buf_push_f32_slice(&payload, ml->conv_state, conv_el);
        if (st == MK_OK) {
            st = mk_buf_push_recurrent(&payload, ml->ssm_state, ssm_el, quant);
        }
    }
    for (i = 0u; i < page->n_attn_layers && st == MK_OK; ++i) {
        const mk_chsp_attn_layer_t *al = &page->attn_layers[i];
        if (al->kv_bytes_len != attn_bytes || al->k_bytes == NULL || al->v_bytes == NULL) {
            st = MK_ERR_BAD_HEADER;
            break;
        }
        st = mk_hybrid_kv_validate_finite(al->k_bytes, attn_bytes, page->header.kv_type,
                                          page->envelope.n_pos, page->header.n_kv_heads,
                                          page->header.head_dim);
        if (st == MK_OK) {
            st = mk_hybrid_kv_validate_finite(al->v_bytes, attn_bytes, page->header.kv_type,
                                              page->envelope.n_pos, page->header.n_kv_heads,
                                              page->header.head_dim);
        }
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->k_bytes, attn_bytes);
        if (st == MK_OK) st = mk_buf_push_bytes(&payload, al->v_bytes, attn_bytes);
    }
    if (st == MK_OK) {
        st = mk_buf_push_f32_slice(&payload, page->last_hidden, page->last_hidden_len);
    }

    if (st == MK_OK) {
        if (!mk_add_size(MK_HYBRID_ENVELOPE_BYTES, fh.len, &header_bytes) ||
            !mk_add_size(header_bytes, payload.len, &total)) {
            st = MK_ERR_OVERFLOW;
        } else if (total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }
    if (st == MK_OK) {
        if (!mk_add_size(conv_el, ssm_el, &exp_mamba_el)) {
            st = MK_ERR_OVERFLOW;
        }
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)exp_mamba_el; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_mamba_layer);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.n_mamba; f3[1] = (uint64_t)exp_mamba_layer;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_mamba);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.n_attn; f3[1] = (uint64_t)attn_fp32_pair_bytes;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &exp_total_attn);
    }
    if (st == MK_OK) {
        f3[0] = (uint64_t)page->header.hidden; f3[1] = 4u;
        st = mk_checked_byte_len(f3, 2u, MK_MAX_PAGE_BYTES, &last_hidden_b);
    }
    if (st == MK_OK) {
        if (!mk_add_size(header_bytes, exp_total_mamba, &exp_total) ||
            !mk_add_size(exp_total, exp_total_attn, &exp_total) ||
            !mk_add_size(exp_total, last_hidden_b, &exp_total)) {
            st = MK_ERR_OVERFLOW;
        } else if (exp_total > MK_MAX_PAGE_BYTES) {
            st = MK_ERR_SIZE_LIMIT;
        }
    }

    if (st == MK_OK) {
        env = page->envelope;
        memcpy(env.magic, "CHSP", 4u);
        env.version = mk_hybrid_quant_version(quant);
        env.flags = mk_hybrid_quant_flags(quant);
        env.header_bytes = (uint32_t)header_bytes;
        env.payload_bytes = (uint32_t)payload.len;
        st = mk_hybrid_envelope_encode_into(&env, &out);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, fh.data, fh.len);
        if (st == MK_OK) st = mk_buf_push_bytes(&out, payload.data, payload.len);
    }

    free(fh.data);
    free(payload.data);
    if (st != MK_OK) {
        free(out.data);
        return st;
    }
    *out_bytes = out.data;
    *out_len = out.len;
    return MK_OK;
}

/* ----------------------------------------------------------------------------
 * FP64-Accumulated RoPE Position Rebasing
 * -------------------------------------------------------------------------- */

MK_API mk_status_t mk_rope_rebase_keys_f32_checked(
    float *keys, size_t keys_len, size_t n_vecs, int64_t delta_pos,
    const mk_rope_params_t *params) {
    size_t head_dim, rope_dim, pairs, v, j;
    uint64_t need_el = 0u;
    double denom, dp;
    double *cos_tbl;
    double *sin_tbl;

    if (params == NULL || (keys == NULL && n_vecs > 0u)) {
        return MK_ERR_INVALID_ARG;
    }
    if (params->style != MK_ROPE_PROPORTIONAL &&
        params->style != MK_ROPE_NEOX &&
        params->style != MK_ROPE_NORM &&
        params->style != MK_ROPE_NONE) {
        return MK_ERR_INVALID_ARG;
    }
    head_dim = params->head_dim;
    rope_dim = params->rope_dim;

    if (head_dim == 0u || head_dim > MK_ROPE_MAX_HEAD_DIM || (head_dim % 2u) != 0u) {
        return MK_ERR_BAD_HEADER;
    }
    if (delta_pos < -MK_ROPE_MAX_DELTA_POS || delta_pos > MK_ROPE_MAX_DELTA_POS) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_vecs, (uint64_t)head_dim, &need_el) ||
        need_el > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return MK_ERR_OVERFLOW;
    }
    if ((size_t)need_el > keys_len) {
        return MK_ERR_BUFFER_TOO_SMALL;
    }
    if (!isfinite(params->rope_base) || params->rope_base <= 1.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->freq_scale) || params->freq_scale <= 0.0) {
        return MK_ERR_BAD_HEADER;
    }
    if (!isfinite(params->ext_factor)) {
        return MK_ERR_BAD_HEADER;
    }

    /* Validate rotary configuration BEFORE any NoPE early return (spec/MKKV-v2.md §6). */
    if (params->style == MK_ROPE_NONE) {
        if (rope_dim != 0u || params->freq_factors != NULL || params->freq_factors_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    } else {
        if ((rope_dim % 2u) != 0u || rope_dim > head_dim) {
            return MK_ERR_BAD_HEADER;
        }
        if (rope_dim > 0u) {
            if (params->freq_factors != NULL) {
                if (params->freq_factors_len != (rope_dim / 2u)) {
                    return MK_ERR_BAD_HEADER;
                }
                for (j = 0u; j < params->freq_factors_len; ++j) {
                    if (!isfinite(params->freq_factors[j]) || params->freq_factors[j] <= 0.0) {
                        return MK_ERR_BAD_HEADER;
                    }
                }
            } else if (params->freq_factors_len != 0u) {
                return MK_ERR_BAD_HEADER;
            }
        } else if (params->freq_factors != NULL || params->freq_factors_len != 0u) {
            return MK_ERR_BAD_HEADER;
        }
    }
    if (delta_pos != 0 &&
        (params->has_k_norm_after_rope != 0 || params->ext_factor != 0.0)) {
        return MK_ERR_UNSUPPORTED;
    }

    /* Validate finiteness across all vectors BEFORE mutating any element. */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < head_dim; ++j) {
            if (!isfinite(vec[j])) {
                return MK_ERR_NON_FINITE;
            }
        }
    }
    dp = (double)delta_pos * params->freq_scale;
    if (!isfinite(dp)) {
        return MK_ERR_NON_FINITE;
    }
    if (params->style == MK_ROPE_NONE || rope_dim == 0u || delta_pos == 0 || n_vecs == 0u) {
        return MK_OK;
    }

    pairs = rope_dim / 2u;
    if (pairs > SIZE_MAX / sizeof(double)) {
        return MK_ERR_OVERFLOW;
    }
    if (params->style == MK_ROPE_PROPORTIONAL) {
        denom = (double)head_dim;
    } else {
        denom = (double)rope_dim;
    }

    cos_tbl = (double *)malloc(pairs * sizeof(double));
    sin_tbl = (double *)malloc(pairs * sizeof(double));
    if (cos_tbl == NULL || sin_tbl == NULL) {
        free(cos_tbl);
        free(sin_tbl);
        return MK_ERR_ALLOC;
    }
    for (j = 0u; j < pairs; ++j) {
        double exponent = -(2.0 * (double)j) / denom;
        double theta = dp * pow(params->rope_base, exponent);
        double c, s;
        if (params->freq_factors != NULL) {
            theta /= params->freq_factors[j];
        }
        c = cos(theta);
        s = sin(theta);
        if (!isfinite(theta) || !isfinite(c) || !isfinite(s)) {
            free(cos_tbl);
            free(sin_tbl);
            return MK_ERR_NON_FINITE;
        }
        cos_tbl[j] = c;
        sin_tbl[j] = s;
    }

    /* Phase 1: Validate every rotated FP64 value fits in [-FLT_MAX, FLT_MAX] BEFORE narrowing. */
    for (v = 0u; v < n_vecs; ++v) {
        const float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1, y0_d, y1_d;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            y0_d = x0 * cos_tbl[j] - x1 * sin_tbl[j];
            y1_d = x0 * sin_tbl[j] + x1 * cos_tbl[j];
            if (!isfinite(y0_d) || fabs(y0_d) > (double)FLT_MAX ||
                !isfinite(y1_d) || fabs(y1_d) > (double)FLT_MAX) {
                free(cos_tbl);
                free(sin_tbl);
                return MK_ERR_NON_FINITE;
            }
        }
    }

    /* Phase 2: All outputs verified representable -> commit rotations in-place. */
    for (v = 0u; v < n_vecs; ++v) {
        float *vec = keys + v * head_dim;
        for (j = 0u; j < pairs; ++j) {
            size_t i0, i1;
            double x0, x1, y0_d, y1_d;
            if (params->style == MK_ROPE_PROPORTIONAL) {
                i0 = j;
                i1 = j + (head_dim / 2u);
            } else if (params->style == MK_ROPE_NEOX) {
                i0 = j;
                i1 = j + (rope_dim / 2u);
            } else {
                i0 = 2u * j;
                i1 = 2u * j + 1u;
            }
            x0 = (double)vec[i0];
            x1 = (double)vec[i1];
            y0_d = x0 * cos_tbl[j] - x1 * sin_tbl[j];
            y1_d = x0 * sin_tbl[j] + x1 * cos_tbl[j];
            vec[i0] = (float)y0_d;
            vec[i1] = (float)y1_d;
        }
    }

    free(cos_tbl);
    free(sin_tbl);
    return MK_OK;
}

MK_API mk_status_t mk_rope_rebase_keys_f32(
    float *keys, size_t n_vecs, int64_t delta_pos, const mk_rope_params_t *params) {
    uint64_t need_el = 0u;
    if (params == NULL) {
        return MK_ERR_INVALID_ARG;
    }
    if (params->head_dim == 0u || params->head_dim > MK_ROPE_MAX_HEAD_DIM) {
        return MK_ERR_BAD_HEADER;
    }
    if (!mk_mul_u64((uint64_t)n_vecs, (uint64_t)params->head_dim, &need_el) ||
        need_el > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return MK_ERR_OVERFLOW;
    }
    return mk_rope_rebase_keys_f32_checked(keys, (size_t)need_el, n_vecs, delta_pos, params);
}

/* ----------------------------------------------------------------------------
 * POSIX Confined File Loader (descriptor-pinned root + openat O_NOFOLLOW)
 * -------------------------------------------------------------------------- */

#if MK_HAS_CONFINED_POSIX_LOADER
static mk_status_t mk_open_confined_parent_dirfd(
    const char *allowed_dir, const char *req_path,
    int *out_dir_fd, char out_leaf[256]) {
    const char *rel = NULL;
    int dir_fd = -1;
    int dir_flags = O_RDONLY | O_DIRECTORY;
    struct stat st_buf;
    size_t req_len;
    const char *p;
    mk_status_t status = MK_OK;

#ifdef O_CLOEXEC
    dir_flags |= O_CLOEXEC;
#endif
    if (out_dir_fd != NULL) { *out_dir_fd = -1; }
    if (allowed_dir == NULL || req_path == NULL || out_dir_fd == NULL || out_leaf == NULL ||
        allowed_dir[0] == '\0' || req_path[0] == '\0') {
        return MK_ERR_INVALID_ARG;
    }

    req_len = strlen(req_path);
    if (req_path[0] == '~' || strchr(req_path, '\\') != NULL || req_path[req_len - 1u] == '/') {
        return MK_ERR_SECURITY;
    }

    dir_fd = open(allowed_dir, dir_flags);
    if (dir_fd < 0) {
        return (errno == ENOTDIR || errno == EACCES || errno == ELOOP)
                   ? MK_ERR_SECURITY
                   : MK_ERR_IO;
    }
    if (fstat(dir_fd, &st_buf) != 0 || !S_ISDIR(st_buf.st_mode)) {
        close(dir_fd);
        return MK_ERR_SECURITY;
    }

    if (req_path[0] == '/') {
        size_t raw_root_len = strlen(allowed_dir);
        while (raw_root_len > 1u && allowed_dir[raw_root_len - 1u] == '/') {
            raw_root_len -= 1u;
        }
        if (raw_root_len == 1u && allowed_dir[0] == '/') {
            rel = req_path + 1u;
        } else if (allowed_dir[0] == '/' &&
                   strncmp(req_path, allowed_dir, raw_root_len) == 0 &&
                   req_path[raw_root_len] == '/') {
            rel = req_path + raw_root_len + 1u;
#if (defined(_XOPEN_SOURCE) && _XOPEN_SOURCE >= 500) || defined(_GNU_SOURCE) || \
    defined(__APPLE__) || defined(_DEFAULT_SOURCE)
        } else {
            char *canon_dir = realpath(allowed_dir, NULL);
            if (canon_dir != NULL) {
                size_t canon_len = strlen(canon_dir);
                while (canon_len > 1u && canon_dir[canon_len - 1u] == '/') {
                    canon_dir[--canon_len] = '\0';
                }
                if (canon_len == 1u && canon_dir[0] == '/') {
                    rel = req_path + 1u;
                } else if (strncmp(req_path, canon_dir, canon_len) == 0 &&
                           req_path[canon_len] == '/') {
                    rel = req_path + canon_len + 1u;
                }
                free(canon_dir);
            }
#endif
        }
        if (rel == NULL || rel[0] == '\0') {
            close(dir_fd);
            return MK_ERR_SECURITY;
        }
    } else {
        rel = req_path;
    }

    p = rel;
    while (*p != '\0') {
        const char *slash = strchr(p, '/');
        size_t comp_len = (slash != NULL) ? (size_t)(slash - p) : strlen(p);
        char comp[256];
        int is_last = (slash == NULL);

        if (comp_len == 0u || comp_len >= sizeof(comp)) {
            status = MK_ERR_SECURITY;
            goto fail;
        }
        if ((comp_len == 1u && p[0] == '.') ||
            (comp_len == 2u && p[0] == '.' && p[1] == '.')) {
            status = MK_ERR_SECURITY;
            goto fail;
        }
        memcpy(comp, p, comp_len);
        comp[comp_len] = '\0';

        if (!is_last) {
            int next_fd = openat(dir_fd, comp, dir_flags | O_NOFOLLOW);
            if (next_fd < 0) {
                status = (errno == ELOOP || errno == ENOTDIR || errno == EACCES)
                             ? MK_ERR_SECURITY
                             : MK_ERR_IO;
                goto fail;
            }
            close(dir_fd);
            dir_fd = next_fd;
            p = slash + 1u;
            if (*p == '\0') {
                status = MK_ERR_SECURITY;
                goto fail;
            }
        } else {
            memcpy(out_leaf, comp, comp_len + 1u);
            *out_dir_fd = dir_fd;
            return MK_OK;
        }
    }
    status = MK_ERR_SECURITY;
fail:
    if (dir_fd >= 0) {
        close(dir_fd);
    }
    return status;
}

static mk_status_t mk_read_confined_leaf_fd(
    int dir_fd, const char *leaf_name, size_t max_bytes, int optional,
    uint8_t **out_data, size_t *out_len, int *out_found) {
    int leaf_fd = -1;
    int leaf_flags = O_RDONLY | O_NOFOLLOW;
    struct stat st_buf;
    uint8_t *buf = NULL;
    size_t cap = 0u, total = 0u;
    mk_status_t status = MK_OK;

#ifdef O_CLOEXEC
    leaf_flags |= O_CLOEXEC;
#endif
#ifdef O_NONBLOCK
    leaf_flags |= O_NONBLOCK;
#endif
    if (out_data != NULL) { *out_data = NULL; }
    if (out_len != NULL) { *out_len = 0u; }
    if (out_found != NULL) { *out_found = 0; }
    if (dir_fd < 0 || leaf_name == NULL || leaf_name[0] == '\0' ||
        out_data == NULL || out_len == NULL ||
        max_bytes == 0u || max_bytes > MK_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }

    leaf_fd = openat(dir_fd, leaf_name, leaf_flags);
    if (leaf_fd < 0) {
        if (optional && errno == ENOENT) {
            return MK_OK;
        }
        return (errno == ELOOP || errno == EACCES || errno == EISDIR)
                   ? MK_ERR_SECURITY
                   : MK_ERR_IO;
    }
    if (fstat(leaf_fd, &st_buf) != 0) {
        status = MK_ERR_IO;
        goto cleanup;
    }
    if (!S_ISREG(st_buf.st_mode)) {
        status = MK_ERR_SECURITY;
        goto cleanup;
    }
    if (st_buf.st_size < 0 || (uint64_t)st_buf.st_size > (uint64_t)max_bytes) {
        status = MK_ERR_SIZE_LIMIT;
        goto cleanup;
    }

    cap = (size_t)st_buf.st_size;
    if (cap == 0u) {
        cap = 64u;
    }
    buf = (uint8_t *)malloc(cap);
    if (buf == NULL) {
        status = MK_ERR_ALLOC;
        goto cleanup;
    }

    for (;;) {
        uint8_t chunk[16384];
        ssize_t n = read(leaf_fd, chunk, sizeof(chunk));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            status = MK_ERR_IO;
            goto cleanup;
        }
        if (n == 0) {
            break;
        }
        if ((size_t)n > max_bytes - total) {
            status = MK_ERR_SIZE_LIMIT;
            goto cleanup;
        }
        if (total + (size_t)n > cap) {
            size_t new_cap = cap * 2u;
            uint8_t *nb;
            if (new_cap < total + (size_t)n) {
                new_cap = total + (size_t)n;
            }
            if (new_cap > max_bytes) {
                new_cap = max_bytes;
            }
            nb = (uint8_t *)realloc(buf, new_cap);
            if (nb == NULL) {
                status = MK_ERR_ALLOC;
                goto cleanup;
            }
            buf = nb;
            cap = new_cap;
        }
        memcpy(buf + total, chunk, (size_t)n);
        total += (size_t)n;
    }

    *out_data = buf;
    *out_len = total;
    if (out_found != NULL) {
        *out_found = 1;
    }
    buf = NULL;
    status = MK_OK;

cleanup:
    free(buf);
    if (leaf_fd >= 0) {
        close(leaf_fd);
    }
    return status;
}
#endif

MK_API void mk_confined_bundle_free(mk_confined_bundle_t *bundle) {
    if (bundle == NULL) {
        return;
    }
    free(bundle->page_bytes);
    free(bundle->manifest_json);
    free(bundle->raw_bytes);
    memset(bundle, 0, sizeof(*bundle));
}

MK_API mk_status_t mk_read_file_confined(
    const char *allowed_dir, const char *req_path, size_t max_bytes,
    uint8_t **out_data, size_t *out_len) {
    if (out_data != NULL) { *out_data = NULL; }
    if (out_len != NULL) { *out_len = 0u; }

#if !MK_HAS_CONFINED_POSIX_LOADER
    (void)allowed_dir;
    (void)req_path;
    (void)max_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    int dir_fd = -1;
    char leaf[256];
    int found = 0;
    mk_status_t st;
    if (out_data == NULL || out_len == NULL || max_bytes == 0u || max_bytes > MK_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_open_confined_parent_dirfd(allowed_dir, req_path, &dir_fd, leaf);
    if (st != MK_OK) {
        return st;
    }
    st = mk_read_confined_leaf_fd(dir_fd, leaf, max_bytes, 0, out_data, out_len, &found);
    close(dir_fd);
    return st;
#endif
}

MK_API mk_status_t mk_read_confined_bundle(
    const char *allowed_dir, const char *req_path, size_t max_page_bytes,
    mk_confined_bundle_t *out) {
    if (out != NULL) {
        memset(out, 0, sizeof(*out));
    }
#if !MK_HAS_CONFINED_POSIX_LOADER
    (void)allowed_dir;
    (void)req_path;
    (void)max_page_bytes;
    return MK_ERR_UNSUPPORTED;
#else
    int dir_fd = -1;
    char leaf[256];
    char sidecar[300];
    const char *dot;
    size_t stem_len;
    size_t leaf_len;
    mk_status_t st;

    if (out == NULL || max_page_bytes == 0u || max_page_bytes > MK_MAX_PAGE_BYTES) {
        return MK_ERR_INVALID_ARG;
    }
    st = mk_open_confined_parent_dirfd(allowed_dir, req_path, &dir_fd, leaf);
    if (st != MK_OK) {
        return st;
    }

    /* Read page, sibling .raw, and sibling .manifest.json from the SAME pinned parent dir_fd! */
    {
        int page_found = 0;
        st = mk_read_confined_leaf_fd(dir_fd, leaf, max_page_bytes, 0,
                                      &out->page_bytes, &out->page_len, &page_found);
    }
    if (st != MK_OK) {
        close(dir_fd);
        mk_confined_bundle_free(out);
        return st;
    }

    leaf_len = strlen(leaf);
    dot = strrchr(leaf, '.');
    stem_len = (dot != NULL && dot > leaf) ? (size_t)(dot - leaf) : leaf_len;

    if (stem_len + 4u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, stem_len);
        memcpy(sidecar + stem_len, ".raw", 5u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, max_page_bytes, 1,
                                      &out->raw_bytes, &out->raw_len, &out->has_raw);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }

    if (stem_len + 14u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, stem_len);
        memcpy(sidecar + stem_len, ".manifest.json", 15u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, MK_MAX_MANIFEST_BYTES, 1,
                                      &out->manifest_json, &out->manifest_len, &out->has_manifest);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }
    if (!out->has_manifest && leaf_len + 14u < sizeof(sidecar)) {
        memcpy(sidecar, leaf, leaf_len);
        memcpy(sidecar + leaf_len, ".manifest.json", 15u);
        st = mk_read_confined_leaf_fd(dir_fd, sidecar, MK_MAX_MANIFEST_BYTES, 1,
                                      &out->manifest_json, &out->manifest_len, &out->has_manifest);
        if (st != MK_OK) {
            close(dir_fd);
            mk_confined_bundle_free(out);
            return st;
        }
    }

    close(dir_fd);
    return MK_OK;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* MONGRELKV_IMPLEMENTATION */
#endif /* MONGRELKV_H_INCLUDED */
