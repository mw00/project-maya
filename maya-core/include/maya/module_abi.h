// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#ifndef MAYA_MODULE_ABI_H
#define MAYA_MODULE_ABI_H

#include "ops.h"
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define MAYA_MODULE_ABI_MAJOR 1u
#define MAYA_MODULE_ABI_MINOR 0u

typedef struct maya_arch maya_arch;
typedef struct maya_core_v1 maya_core_v1;
typedef struct maya_model_files maya_model_files;
typedef struct maya_geometry maya_geometry;
typedef struct maya_binder maya_binder;
typedef struct maya_state_layout maya_state_layout;
typedef struct maya_plan_req maya_plan_req;
typedef struct maya_cost_model maya_cost_model;
typedef struct maya_state_xform_req maya_state_xform_req;
typedef struct maya_kv_sink maya_kv_sink;
typedef struct maya_drafter_hooks_v1 maya_drafter_hooks_v1;
typedef struct maya_vision_hooks_v1 maya_vision_hooks_v1;
typedef struct maya_blob_set_v1 maya_blob_set_v1;

/* Borrowed UTF-8 header data. Architecture is the GGUF architecture or
   the model type. Metadata returns NULL for an absent key. */
typedef struct maya_file_view {
    uint32_t struct_size;
    const char *format, *architecture;
    const void *context;
    const char *(*metadata)(const void *context, const char *key);
} maya_file_view;

typedef struct maya_probe_result {
    uint32_t struct_size;
    int32_t score; /* positive to accept, zero to decline */
    const char *reason; /* optional static string owned by the module */
} maya_probe_result;

typedef struct maya_err {
    char message[256]; /* caller storage, always NUL terminated */
} maya_err;

/* All int callbacks return zero on success. The module owns its strings,
   table and instances. Only destroy may release a successful create.
   abi_minor is the minimum required host minor. Only append new fields. */
typedef struct maya_module_v1 {
    uint32_t abi_major, abi_minor, struct_size;
    const char *id, *module_version, *build_info;
    int  (*probe)(const maya_file_view *, maya_probe_result *);
    int  (*create)(const maya_core_v1 *, const maya_model_files *, maya_arch **, maya_err *);
    void (*destroy)(maya_arch *);
    int  (*geometry)(maya_arch *, maya_geometry *);
    int  (*bind)(maya_arch *, maya_binder *);
    int  (*state)(maya_arch *, maya_state_layout *);
    int  (*forward)(maya_arch *, maya_step *, const maya_ops_v1 *);

    /* Optional. Check struct_size before accessing a trailing field. */
    int (*cost_override)(maya_arch *, const maya_plan_req *, maya_cost_model *);
    int (*state_xform)(maya_arch *, const maya_state_xform_req *);
    int (*info)(maya_arch *, maya_kv_sink *);
    const maya_drafter_hooks_v1 *drafter;
    const maya_vision_hooks_v1 *vision;
    const maya_blob_set_v1 *blobs;
} maya_module_v1;

#define MAYA_MODULE_REQUIRED_SIZE offsetof(maya_module_v1, cost_override)
typedef const maya_module_v1 *(*maya_module_entry_fn)(uint32_t engine_abi_major);

/* Define MAYA_MODULE_BUILD in the shared library, or supply a unique
   MAYA_STATIC_ENTRY identifier for a statically linked module. */
#if defined(MAYA_STATIC_ENTRY)
# define MAYA_ENTRY MAYA_STATIC_ENTRY
# define MAYA_EXPORT
#elif defined(MAYA_MODULE_BUILD)
# define MAYA_ENTRY maya_module_entry
# if defined(_WIN32)
#  define MAYA_EXPORT __declspec(dllexport)
# else
#  define MAYA_EXPORT __attribute__((visibility("default")))
# endif
#else
# define MAYA_ENTRY maya_module_entry
# define MAYA_EXPORT
#endif

/* Return NULL for an incompatible host. No exception may escape the ABI. */
MAYA_EXPORT const maya_module_v1 *MAYA_ENTRY(uint32_t engine_abi_major);

#ifdef __cplusplus
}
#endif
#endif
