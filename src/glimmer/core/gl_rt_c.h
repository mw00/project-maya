/* SPDX-License-Identifier: MIT */
#ifndef GLIMMER_CORE_RT_C_H
#define GLIMMER_CORE_RT_C_H

#include "err.h"
#include "glimmer_rt.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define GL_HAS_GPU_GRAPHS 1

#define GL_HOST_DEFAULT 0u
#define GL_HOST_PORTABLE 0u
#define GL_HOST_MAPPED_COHERENT 1u

static inline bool gl_rt_fail(char err[GL_ERR_CAP], const char *what)
{
  const char *msg = gl_rt_last_err();
  return gl_fail(err, "%s: %s", what, (msg && msg[0]) ? msg : "GPU runtime error");
}

double gl_now_s(void);

#endif
