/* SPDX-License-Identifier: MIT */
#include "gpu_util.h"
#include "gl_rt_c.h"

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#define GL_CPU_PAUSE() _mm_pause()
#else
#define GL_CPU_PAUSE() YieldProcessor()
#endif
#else
#include <time.h>
#if defined(__x86_64__) || defined(__i386__)
#define GL_CPU_PAUSE() __asm__ volatile("pause" ::: "memory")
#elif defined(__aarch64__)
#define GL_CPU_PAUSE() __asm__ volatile("yield" ::: "memory")
#else
#define GL_CPU_PAUSE() ((void)0)
#endif
#endif

bool gpu_alive(void) { return gl_rt_device_sync(); }

void *gpu_event_create(void)
{
  GlEvent ev = NULL;
  return gl_rt_event_create(&ev, false) ? (void *)ev : NULL;
}

void gpu_event_destroy(void *ev) { gl_rt_event_destroy((GlEvent)ev); }

static bool poll_ready(int (*query)(void *), void *h, bool spin)
{
  int rc;
  if (spin)
  {
    while ((rc = query(h)) == 0)
      GL_CPU_PAUSE();
    return rc > 0;
  }
  const double deadline = gl_now_s() + 50e-6;
  while (gl_now_s() < deadline)
  {
    rc = query(h);
    if (rc != 0)
      return rc > 0;
    GL_CPU_PAUSE();
  }
  long ns = 20000L;
  while ((rc = query(h)) == 0)
  {
#if defined(_WIN32)
    if (ns < 100000L)
      SwitchToThread();
    else
      Sleep(1);
#else
    struct timespec ts = {0, ns};
    nanosleep(&ts, NULL);
#endif
    if (ns < 200000L)
      ns *= 2L;
  }
  return rc > 0;
}

bool gpu_event_wait(void *ev, bool spin) { return ev && poll_ready(gl_rt_event_query, ev, spin); }

bool gpu_stream_wait(void *ev, void *stream, bool spin)
{
  if (!ev)
    return gpu_stream_drain(stream);
  return gl_rt_event_record((GlEvent)ev, (GlStream)stream) && poll_ready(gl_rt_event_query, ev, spin);
}

bool gpu_stream_drain(void *stream) { return poll_ready(gl_rt_stream_query, stream, false); }
