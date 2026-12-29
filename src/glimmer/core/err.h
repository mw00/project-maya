/* SPDX-License-Identifier: MIT */
#ifndef GL_ERR_CAP_H
#define GL_ERR_CAP_H
#include <stdbool.h>
#include <stddef.h>

#ifndef GL_ERR_CAP
#define GL_ERR_CAP 512u
#endif

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define GL_PRINTF_LIKE(f, a) __attribute__((format(printf, f, a)))
#else
#define GL_PRINTF_LIKE(f, a)
#endif

bool gl_fail(char err[GL_ERR_CAP], const char *fmt, ...) GL_PRINTF_LIKE(2, 3);
void gl_context(char err[GL_ERR_CAP], const char *who);
int gl_env_int(const char *name, int def, int lo, int hi);

static inline void gl_clear(char err[GL_ERR_CAP])
{
  if (err)
    err[0] = 0;
}

#ifdef __cplusplus
}
#endif

#endif
