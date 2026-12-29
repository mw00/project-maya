/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_UPLOAD_H
#define GLIMMER_UPLOAD_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "err.h"
#include "gl_gguf.h"
#include "ledger.h"

#define GPU_READ_PIECE (64ull << 20)

typedef bool (*gpu_upload_skip)(const GgufTensor *t, void *arg);
bool gpu_upload_table(GlLedger *l, const Gguf *g, uint64_t piece, gpu_upload_skip skip, void *arg, void ***dev,
                      char *err);
void gpu_free_table(GlLedger *l, const Gguf *g, void **dev, const bool *shared);
uint64_t gpu_table_bytes(const Gguf *g, void *const *dev, const bool *shared);

struct GpuBufs;
void *gpu_joint_concat(struct GpuBufs *bufs, GlLedger *l, const Gguf *g, void **dev, bool *in_joint,
                       const GgufTensor *const *t, int k, void **slot_out);

#endif
