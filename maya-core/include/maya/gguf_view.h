// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#ifndef MAYA_GGUF_VIEW_H
#define MAYA_GGUF_VIEW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Read-only host view of one GGUF file: metadata lookups and the tensor
   directory. The host owns every string and the tensor bytes; all pointers
   stay valid for the lifetime of the view. Callbacks return 1 when the key or
   tensor exists, 0 when it is absent and -1 on a type, size or I/O error. */
#define MAYA_GGUF_VIEW_ABI_MAJOR 1u

typedef struct maya_gguf_tensor {
    uint32_t struct_size;
    uint32_t n_dims;      /* number of dimensions that are not 1, 1 to 4 */
    int64_t ne[4];        /* ggml order: ne[0] is the contiguous dimension */
    uint32_t type;        /* GGUF ggml type id */
    uint64_t nbytes;      /* bytes in data */
    const void *data;     /* file bytes, may be null when the host does not map them */
} maya_gguf_tensor;

typedef struct maya_gguf_view {
    uint32_t struct_size;
    const char *format;       /* "gguf", "fitq", or "exl3" */
    const char *architecture; /* general.architecture or model type */
    const void *context;
    /* Unsigned scalar integer metadata (any GGUF integer width; booleans return -1). */
    int (*meta_u64)(const void *context, const char *key, uint64_t *out);
    /* Float metadata (f32 or f64). */
    int (*meta_f32)(const void *context, const char *key, float *out);
    /* String metadata. The host keeps the returned bytes alive. */
    int (*meta_str)(const void *context, const char *key, const char **out, uint32_t *len);
    /* Numeric or boolean array metadata. Fills up to cap elements and always
       reports the total count in *count. For a string array no elements are
       copied and *count is its element count (the token list size). */
    int (*meta_array)(const void *context, const char *key, uint64_t *out, uint32_t cap, uint32_t *count);
    /* Tensor directory lookup by exact name. */
    int (*tensor)(const void *context, const char *name, maya_gguf_tensor *out);
    /* Optional trailing callback (present when struct_size covers it): returns 1 if
       any metadata key starts with `prefix` (ASCII case-insensitive), 0 otherwise. */
    int (*has_key_prefix)(const void *context, const char *prefix);
    /* Optional trailing callback (present when struct_size covers it): strict boolean
       metadata lookup. Returns 1 for GGUF bool (*out = 0 or 1), 0 if absent, -1 otherwise. */
    int (*meta_bool)(const void *context, const char *key, int *out);
    /* Optional trailing callback (present when struct_size covers it): strictly integer-only
       array metadata (any GGUF integer element type; rejects GGUF boolean arrays with -1). */
    int (*meta_int_array)(const void *context, const char *key, uint64_t *out, uint32_t cap, uint32_t *count);
    /* Optional trailing callback (present when struct_size covers it): strictly boolean-only
       array metadata (GGUF bool arrays only; rejects non-boolean arrays with -1). */
    int (*meta_bool_array)(const void *context, const char *key, uint8_t *out, uint32_t cap, uint32_t *count);
} maya_gguf_view;

/* Minimum required v1 prefix covering struct_size through tensor (excluding optional trailing extensions). */
#define MAYA_GGUF_VIEW_V1_REQUIRED_SIZE offsetof(maya_gguf_view, has_key_prefix)

#ifdef __cplusplus
}
#endif
#endif
