/* SPDX-License-Identifier: MIT */
#include "err.h"

#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

bool gl_fail(char err[GL_ERR_CAP], const char *fmt, ...)
{
  if (!err || err[0])
    return false;
  va_list ap;
  va_start(ap, fmt);
  const int n = vsnprintf(err, GL_ERR_CAP, fmt, ap);
  va_end(ap);
  if (n < 0)
    err[0] = 0;
  else if ((size_t)n >= GL_ERR_CAP && GL_ERR_CAP >= 4)
    memcpy(err + GL_ERR_CAP - 4, "...", 4);
  return false;
}

void gl_context(char err[GL_ERR_CAP], const char *who)
{
  if (!err || !who || !*who)
    return;
  if (!err[0])
  {
    gl_fail(err, "%s: failed, no cause given", who);
    return;
  }
  const size_t wl = strlen(who);
  if (strncmp(err, who, wl) == 0 && err[wl] == ':' && err[wl + 1] == ' ')
    return;
  char tmp[GL_ERR_CAP];
  memcpy(tmp, err, GL_ERR_CAP);
  err[0] = 0;
  gl_fail(err, "%s: %s", who, tmp);
}

int gl_env_int(const char *name, int def, int lo, int hi)
{
  const char *v = getenv(name);
  if (!v || !*v)
    return def;
  char *end = NULL;
  const long x = strtol(v, &end, 10);
  if (end == v || *end != 0 || x < lo || x > hi)
    return def;
  return (int)x;
}
