// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/blobs.md
#ifndef MAYA_TEST_REVERSE_H
#define MAYA_TEST_REVERSE_H
#include "maya/maya_gpu.h"

typedef struct {
    maya_u64 input;
    maya_u64 output;
    maya_u32 count;
    maya_u32 bias;
} reverse_args;

#if defined(__OPENCL_C_VERSION__)
_Static_assert(sizeof(reverse_args) == 24 && __builtin_offsetof(reverse_args, count) == 16, "argument layout");
#else
#include <stddef.h>
static_assert(sizeof(reverse_args) == 24 && offsetof(reverse_args, count) == 16);
#endif

#if !defined(MAYA_BLOB_HOST)
MAYA_BLOB_ENTRY(reverse_row, reverse_args) {
    const maya_u32 i = MAYA_LANE;
    const maya_u64 base = (maya_u64)MAYA_GROUP * args.count;
    if (i < args.count)
        MAYA_LOCAL(maya_u32)[i] = MAYA_GLOBAL(const maya_u32, args.input)[base + i];
    MAYA_BARRIER();
    if (i < args.count)
        MAYA_GLOBAL(maya_u32, args.output)[base + i] =
            MAYA_LOCAL(maya_u32)[args.count - 1 - i] + args.bias;
    MAYA_RETURN();
}
#endif
#endif
