/* SPDX-License-Identifier: MIT */
#ifndef MAYA_GLIMMER_SERVE_H
#define MAYA_GLIMMER_SERVE_H

#include "glimmer_engine.h"
#include "glimmer_protocol.h"

namespace glimmer
{

int run_serve(GlEngine *eng, const CliArgs &args);
int run_bench(GlEngine *eng, const CliArgs &args);

} // namespace glimmer

#endif
