/* SPDX-License-Identifier: MIT */
#ifndef MAYA_GLIMMER_RT_H
#define MAYA_GLIMMER_RT_H

/* Explicit C11-compatible GPU runtime seam. Host C11 translation units call only these functions;
   all CUDA/HIP runtime headers live strictly in gpu/glimmer_rt.cu (compiled as CUDA or HIP C++20). */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef void *GlStream;
typedef void *GlEvent;
typedef void *GlGraph;
typedef void *GlGraphExec;

typedef enum GlMemcpyKind
{
  GL_MEMCPY_H2D = 0,
  GL_MEMCPY_D2H = 1,
  GL_MEMCPY_D2D = 2,
} GlMemcpyKind;

typedef struct GlDeviceInfo
{
  char name[128];
  char pci[32];
  int device_id;
  int arch_major;
  int arch_minor;
  int sm_count;
  int bus_width_bits;
  uint64_t total_vram;
  bool integrated;
  bool is_hip;
} GlDeviceInfo;

bool gl_rt_init(int device_id, char *err, size_t err_cap);
bool gl_rt_get_device(int *device_id);
bool gl_rt_device_info(int device_id, GlDeviceInfo *out);
bool gl_rt_mem_info(uint64_t *free_b, uint64_t *total_b);
bool gl_rt_alive(void);
bool gl_rt_last_error_ok(void);
void gl_rt_clear_error(void);
const char *gl_rt_last_err(void);

bool gl_rt_malloc(void **p, size_t bytes);
void gl_rt_free(void *p);
/* mapped_coherent=true requests coherent device-mapped pinned memory (hipHostMallocMapped|Coherent on AMD,
   cudaHostAllocMapped on CUDA) so GPU writes to overflow/scan/control flags are immediately host-visible. */
bool gl_rt_host_alloc(void **p, size_t bytes, bool mapped_coherent);
void gl_rt_host_free(void *p);
bool gl_rt_host_dev_ptr(void **dev_p, void *host_p);

bool gl_rt_memcpy(void *dst, const void *src, size_t n, GlMemcpyKind kind);
bool gl_rt_memcpy_async(void *dst, const void *src, size_t n, GlMemcpyKind kind, GlStream st);
bool gl_rt_memcpy2d_async(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
                          GlMemcpyKind kind, GlStream st);
bool gl_rt_memset(void *dst, int val, size_t n);
bool gl_rt_memset_async(void *dst, int val, size_t n, GlStream st);

bool gl_rt_device_sync(void);
bool gl_rt_stream_create(GlStream *st);
void gl_rt_stream_destroy(GlStream st);
bool gl_rt_stream_sync(GlStream st);
/* Returns 1 if idle/complete, 0 if still busy, -1 on runtime error. */
int gl_rt_stream_query(GlStream st);

bool gl_rt_event_create(GlEvent *ev, bool with_timing);
void gl_rt_event_destroy(GlEvent ev);
bool gl_rt_event_record(GlEvent ev, GlStream st);
bool gl_rt_event_sync(GlEvent ev);
/* Returns 1 if complete, 0 if not ready, -1 on runtime error. */
int gl_rt_event_query(GlEvent ev);
bool gl_rt_event_elapsed_ms(GlEvent start, GlEvent end, float *ms_out);
bool gl_rt_stream_wait_event(GlStream st, GlEvent ev);

bool gl_rt_graphs_supported(void);
bool gl_rt_graph_begin(GlStream st);
bool gl_rt_graph_end(GlStream st, GlGraph *g);
bool gl_rt_graph_instantiate(GlGraph g, GlGraphExec *exec);
bool gl_rt_graph_launch(GlGraphExec exec, GlStream st);
void gl_rt_graph_destroy(GlGraph g);
void gl_rt_graph_exec_destroy(GlGraphExec exec);

#ifdef __cplusplus
}
#endif

#endif
