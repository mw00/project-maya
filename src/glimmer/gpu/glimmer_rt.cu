/* SPDX-License-Identifier: MIT */
#include "glimmer_rt.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

namespace
{

thread_local char g_last_err[256] = "";
bool g_dead = false;

bool rt_check(cudaError_t rc)
{
  if (rc == cudaSuccess)
    return true;
  const char *msg = cudaGetErrorString(rc);
  std::snprintf(g_last_err, sizeof g_last_err, "%s (%d)", msg ? msg : "gpu error", (int)rc);
  if (rc != cudaErrorMemoryAllocation && rc != cudaErrorInvalidValue && rc != cudaErrorNotReady
#if !defined(MAYA_USE_HIP)
      && rc != cudaErrorStreamCaptureUnsupported && rc != cudaErrorStreamCaptureInvalidated
      && rc != cudaErrorStreamCaptureMerge && rc != cudaErrorStreamCaptureUnmatched
      && rc != cudaErrorStreamCaptureUnjoined && rc != cudaErrorStreamCaptureIsolation
      && rc != cudaErrorStreamCaptureImplicit && rc != cudaErrorCapturedEvent
#endif
  )
    g_dead = true;
  return false;
}

cudaMemcpyKind to_kind(GlMemcpyKind k)
{
  switch (k)
  {
  case GL_MEMCPY_H2D:
    return cudaMemcpyHostToDevice;
  case GL_MEMCPY_D2H:
    return cudaMemcpyDeviceToHost;
  case GL_MEMCPY_D2D:
  default:
    return cudaMemcpyDeviceToDevice;
  }
}

} // namespace

extern "C" {

bool gl_rt_init(int device_id, char *err, size_t err_cap)
{
  int count = 0;
  if (!rt_check(cudaGetDeviceCount(&count)) || count <= 0)
  {
    if (err && err_cap)
      std::snprintf(err, err_cap, "glimmer: no GPU found (%s)", g_last_err);
    return false;
  }
  if (device_id < 0 || device_id >= count)
  {
    if (err && err_cap)
      std::snprintf(err, err_cap, "glimmer: invalid device id %d (count %d)", device_id, count);
    return false;
  }
  if (!rt_check(cudaSetDevice(device_id)))
  {
    if (err && err_cap)
      std::snprintf(err, err_cap, "glimmer: cudaSetDevice(%d) failed: %s", device_id, g_last_err);
    return false;
  }
  g_dead = false;
  return true;
}

bool gl_rt_get_device(int *device_id)
{
  if (!device_id)
    return false;
  return rt_check(cudaGetDevice(device_id));
}

bool gl_rt_device_info(int device_id, GlDeviceInfo *out)
{
  if (!out)
    return false;
  std::memset(out, 0, sizeof *out);
  out->device_id = device_id;
#if defined(MAYA_USE_HIP)
  out->is_hip = true;
#else
  out->is_hip = false;
#endif
  cudaDeviceProp prop;
  if (!rt_check(cudaGetDeviceProperties(&prop, device_id)))
    return false;
  std::snprintf(out->name, sizeof out->name, "%.127s", prop.name);
  out->arch_major = prop.major;
  out->arch_minor = prop.minor;
  out->sm_count = prop.multiProcessorCount;
  out->bus_width_bits = prop.memoryBusWidth;
  out->total_vram = (uint64_t)prop.totalGlobalMem;
  int integrated = 0;
  if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id) == cudaSuccess)
    out->integrated = integrated != 0;
  else
    out->integrated = prop.integrated != 0;
  char pci[32] = "";
  if (cudaDeviceGetPCIBusId(pci, (int)sizeof pci, device_id) == cudaSuccess)
    std::snprintf(out->pci, sizeof out->pci, "%s", pci);
  return true;
}

bool gl_rt_mem_info(uint64_t *free_b, uint64_t *total_b)
{
  size_t f = 0, t = 0;
  if (!rt_check(cudaMemGetInfo(&f, &t)))
    return false;
  if (free_b)
    *free_b = (uint64_t)f;
  if (total_b)
    *total_b = (uint64_t)t;
  return true;
}

bool gl_rt_alive(void) { return !g_dead; }
bool gl_rt_last_error_ok(void) { return rt_check(cudaGetLastError()); }
void gl_rt_clear_error(void) { (void)cudaGetLastError(); }
const char *gl_rt_last_err(void) { return g_last_err; }

bool gl_rt_malloc(void **p, size_t bytes)
{
  if (!p)
    return false;
  *p = nullptr;
  return rt_check(cudaMalloc(p, bytes ? bytes : 1));
}

void gl_rt_free(void *p)
{
  if (p)
    (void)cudaFree(p);
}

bool gl_rt_host_alloc(void **p, size_t bytes, bool mapped_coherent)
{
  if (!p)
    return false;
  *p = nullptr;
  const size_t n = bytes ? bytes : 1;
#if defined(MAYA_USE_HIP)
  const unsigned int flags = mapped_coherent ? (hipHostMallocMapped | hipHostMallocCoherent) : hipHostMallocDefault;
  return rt_check(hipHostMalloc(p, n, flags));
#else
  const unsigned int flags = mapped_coherent ? cudaHostAllocMapped : cudaHostAllocDefault;
  return rt_check(cudaHostAlloc(p, n, flags));
#endif
}

void gl_rt_host_free(void *p)
{
  if (p)
    (void)cudaFreeHost(p);
}

bool gl_rt_host_dev_ptr(void **dev_p, void *host_p)
{
  if (!dev_p || !host_p)
    return false;
  *dev_p = nullptr;
  return rt_check(cudaHostGetDevicePointer(dev_p, host_p, 0));
}

bool gl_rt_memcpy(void *dst, const void *src, size_t n, GlMemcpyKind kind)
{
  if (!n)
    return true;
  return rt_check(cudaMemcpy(dst, src, n, to_kind(kind)));
}

bool gl_rt_memcpy_async(void *dst, const void *src, size_t n, GlMemcpyKind kind, GlStream st)
{
  if (!n)
    return true;
  return rt_check(cudaMemcpyAsync(dst, src, n, to_kind(kind), (cudaStream_t)st));
}

bool gl_rt_memcpy2d_async(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
                          GlMemcpyKind kind, GlStream st)
{
  if (!width || !height)
    return true;
  return rt_check(cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, to_kind(kind), (cudaStream_t)st));
}

bool gl_rt_memset(void *dst, int val, size_t n)
{
  if (!n)
    return true;
  return rt_check(cudaMemset(dst, val, n)) && rt_check(cudaStreamSynchronize(nullptr));
}

bool gl_rt_memset_async(void *dst, int val, size_t n, GlStream st)
{
  if (!n)
    return true;
  return rt_check(cudaMemsetAsync(dst, val, n, (cudaStream_t)st));
}

bool gl_rt_device_sync(void) { return rt_check(cudaDeviceSynchronize()); }

bool gl_rt_stream_create(GlStream *st)
{
  if (!st)
    return false;
  cudaStream_t s = nullptr;
  if (!rt_check(cudaStreamCreate(&s)))
    return false;
  *st = (GlStream)s;
  return true;
}

void gl_rt_stream_destroy(GlStream st)
{
  if (st)
    (void)cudaStreamDestroy((cudaStream_t)st);
}

bool gl_rt_stream_sync(GlStream st) { return rt_check(cudaStreamSynchronize((cudaStream_t)st)); }

int gl_rt_stream_query(GlStream st)
{
  const cudaError_t rc = cudaStreamQuery((cudaStream_t)st);
  if (rc == cudaSuccess)
    return 1;
  if (rc == cudaErrorNotReady)
    return 0;
  (void)rt_check(rc);
  return -1;
}

bool gl_rt_event_create(GlEvent *ev, bool with_timing)
{
  if (!ev)
    return false;
  cudaEvent_t e = nullptr;
  const unsigned int flags = with_timing ? 0u : cudaEventDisableTiming;
  if (!rt_check(cudaEventCreateWithFlags(&e, flags)))
    return false;
  *ev = (GlEvent)e;
  return true;
}

void gl_rt_event_destroy(GlEvent ev)
{
  if (ev)
    (void)cudaEventDestroy((cudaEvent_t)ev);
}

bool gl_rt_event_record(GlEvent ev, GlStream st) { return rt_check(cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)st)); }

bool gl_rt_event_sync(GlEvent ev) { return rt_check(cudaEventSynchronize((cudaEvent_t)ev)); }

int gl_rt_event_query(GlEvent ev)
{
  const cudaError_t rc = cudaEventQuery((cudaEvent_t)ev);
  if (rc == cudaSuccess)
    return 1;
  if (rc == cudaErrorNotReady)
    return 0;
  (void)rt_check(rc);
  return -1;
}

bool gl_rt_event_elapsed_ms(GlEvent start, GlEvent end, float *ms_out)
{
  float ms = 0.0f;
  if (!rt_check(cudaEventElapsedTime(&ms, (cudaEvent_t)start, (cudaEvent_t)end)))
    return false;
  if (ms_out)
    *ms_out = ms;
  return true;
}

bool gl_rt_stream_wait_event(GlStream st, GlEvent ev)
{
  return rt_check(cudaStreamWaitEvent((cudaStream_t)st, (cudaEvent_t)ev, 0));
}

bool gl_rt_graphs_supported(void)
{
#if defined(MAYA_USE_HIP)
  return false;
#else
  return true;
#endif
}

static bool rt_check_soft(cudaError_t rc)
{
  if (rc == cudaSuccess)
    return true;
  (void)cudaGetLastError();
  const char *msg = cudaGetErrorString(rc);
  std::snprintf(g_last_err, sizeof g_last_err, "%s (%d)", msg ? msg : "gpu error", (int)rc);
  return false;
}

bool gl_rt_graph_begin(GlStream st)
{
  return rt_check_soft(cudaStreamBeginCapture((cudaStream_t)st, cudaStreamCaptureModeThreadLocal));
}

bool gl_rt_graph_end(GlStream st, GlGraph *g)
{
  if (!g)
    return false;
  cudaGraph_t gr = nullptr;
  if (!rt_check_soft(cudaStreamEndCapture((cudaStream_t)st, &gr)))
    return false;
  *g = (GlGraph)gr;
  return true;
}

bool gl_rt_graph_instantiate(GlGraph g, GlGraphExec *exec)
{
  if (!exec || !g)
    return false;
  cudaGraphExec_t ge = nullptr;
#if !defined(MAYA_USE_HIP) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (!rt_check_soft(cudaGraphInstantiate(&ge, (cudaGraph_t)g, 0)))
    return false;
#else
  if (!rt_check_soft(cudaGraphInstantiate(&ge, (cudaGraph_t)g, nullptr, nullptr, 0)))
    return false;
#endif
  *exec = (GlGraphExec)ge;
  return true;
}

bool gl_rt_graph_launch(GlGraphExec exec, GlStream st)
{
  return rt_check(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)st));
}

void gl_rt_graph_destroy(GlGraph g)
{
  if (g)
    (void)cudaGraphDestroy((cudaGraph_t)g);
}

void gl_rt_graph_exec_destroy(GlGraphExec exec)
{
  if (exec)
    (void)cudaGraphExecDestroy((cudaGraphExec_t)exec);
}

} // extern "C"
