/* SPDX-License-Identifier: MIT */
#include "overflow.h"
#include "gl_rt_c.h"

bool overflow_reset(OverflowFlag *o, char err[GL_ERR_CAP])
{
  const bool ok = gl_rt_memset(o->dev, 0, o->bytes);
  o->owed = !ok;
  return ok || gl_rt_fail(err, OVERFLOW_RESET);
}

bool overflow_settle(OverflowFlag *o, char err[GL_ERR_CAP]) { return !o->owed || overflow_reset(o, err); }

bool overflow_fetch(OverflowFlag *o, void *stream)
{
  return !o->pin || gl_rt_memcpy_async(o->pin, o->dev, o->bytes, GL_MEMCPY_D2H, (GlStream)stream);
}
