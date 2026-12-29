/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_GPU_BUFS_H
#define GLIMMER_GPU_BUFS_H

/* a component's buffers recorded as they are made and freed from the record (src/mem/hip_bufs.c) - one list a buffer,
   never an allocation's and a teardown's kept in step by hand. device memory or pinned host memory, each through one
   ledger, freed in reverse */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "err.h"
#include "ledger.h"

/* every buffer zeroed and GPU_BUFS_PAD bytes past its end, every family's */
#define GPU_BUFS_PAD 16

typedef struct GpuWant
{
  void *p;        /* the pointer's address (a float **, an int32_t **, ...) */
  uint64_t bytes; /* 0: one byte (a buffer every step reads the address of) */
} GpuWant;

typedef struct GpuBuf
{
  void **p;  /* the pointer's address: NULLed when freed */
  bool host; /* pinned host memory (ledger_host_malloc's), else the device's */
} GpuBuf;

typedef struct GpuBufs
{
  GpuBuf *slot; /* the record, grown as it fills */
  uint32_t n, cap;
  uint64_t bytes; /* the bytes it holds (pads included): a build's own count of what it made */
  GlLedger *ledger; /* what they were taken from (borrowed: the build's; every call on one GpuBufs the same) */
} GpuBufs;

/* each wanted buffer allocated on the device through l (glimmer/mem/ledger.h; NULL counts nothing) and recorded; false
   at the first refused (those before it recorded: gpu_bufs_free frees them) */
bool gpu_bufs_alloc(GpuBufs *b, GlLedger *l, const GpuWant *want, size_t n);
/* one device buffer, or one of pinned host memory (portable: hipHostMallocPortable for multi-GPU), recorded alike */
bool gpu_bufs_one(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes);
bool gpu_bufs_host(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes);
bool gpu_bufs_host_portable(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes);
/* pinned host memory mapped and coherent (the GPU reads what the CPU wrote, uncached: hipHostMallocMapped |
   hipHostMallocCoherent), recorded alike */
bool gpu_bufs_mapped(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes);
/* coherent mapped host memory paired with its GPU device alias (*dev_p via hipHostGetDevicePointer; ONLY *host_p is
   registered in b, never the device alias). on failure *dev_p is NULL */
bool gpu_bufs_mapped_ptr(GpuBufs *b, GlLedger *l, void *host_p, void *dev_p, uint64_t bytes);
/* a device buffer made through l elsewhere (gpu_read_tensor's: p its pointer's address, bytes its size)
   recorded as if made here; false (nothing recorded: the caller frees it) without memory for the record */
bool gpu_bufs_adopt(GpuBufs *b, GlLedger *l, void *p, uint64_t bytes);
/* every recorded buffer freed, the last made first, its pointer NULL; the record gone - before the memory holding the
   pointers is (the record writes NULL to each) */
void gpu_bufs_free(GpuBufs *b);
/* report an allocation failure with ledger's reason if non-empty, else fallback (never emits an empty error string) */
bool gpu_fail_alloc(const GlLedger *l, char err[GL_ERR_CAP], const char *fallback);

/* phase-aliased device scratch arena carving (256-byte aligned slices across disjoint execution phases) */
#define GPU_ARENA_ALIGN 256ull

typedef struct GpuArenaSlice
{
  void **p;       /* pointer variable to receive the carved slice address (NULL if bytes == 0) */
  uint64_t bytes; /* 0: slice skipped (*p set to NULL) */
} GpuArenaSlice;

static inline uint64_t gpu_arena_align(uint64_t n) { return (n + GPU_ARENA_ALIGN - 1u) & ~(GPU_ARENA_ALIGN - 1u); }

static inline uint64_t gpu_arena_bytes(uint64_t base, const GpuArenaSlice *s, size_t n)
{
  uint64_t off = gpu_arena_align(base);
  for (size_t i = 0; i < n; i++)
  {
    if (!s[i].bytes)
      continue;
    off = gpu_arena_align(off) + s[i].bytes;
  }
  return off;
}

static inline uint64_t gpu_arena_carve(uint8_t *arena, uint64_t base, const GpuArenaSlice *s, size_t n)
{
  uint64_t off = gpu_arena_align(base);
  for (size_t i = 0; i < n; i++)
  {
    if (!s[i].bytes)
    {
      if (s[i].p)
        *s[i].p = NULL;
      continue;
    }
    off = gpu_arena_align(off);
    if (s[i].p)
      *s[i].p = arena + off;
    off += s[i].bytes;
  }
  return off;
}

#endif
