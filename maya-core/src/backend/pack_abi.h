// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/packs.md
#ifndef MAYA_PACK_ABI_H
#define MAYA_PACK_ABI_H

#include "backend_abi.h"

#define MAYA_PACK_ABI_MAJOR 1u
#define MAYA_PACK_ABI_MINOR 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef struct maya_pack_v1 {
    uint32_t abi_major, struct_size;
    const char *id;
    const char *build_id;
    const maya_backend_ops_v1 *ops;
} maya_pack_v1;

typedef const maya_pack_v1 *(*maya_pack_entry_fn)(void);

/* Semver-capable H11 dynamic backend pack descriptor (exact major, minor >= min_minor). */
typedef struct maya_pack_v2 {
    uint32_t abi_major;
    uint32_t abi_minor;
    uint32_t struct_size;
    uint32_t flags;
    const char *id;
    const char *vendor;
    const char *build_id;
    const maya_backend_ops_v1 *ops;
} maya_pack_v2;

typedef const maya_pack_v2 *(*maya_pack_v2_entry_fn)(void);

#ifdef __cplusplus
}
#endif

#if defined(_WIN32)
#define MAYA_PACK_EXPORT __declspec(dllexport)
#else
#define MAYA_PACK_EXPORT __attribute__((visibility("default")))
#endif
#endif /* MAYA_PACK_ABI_H */
