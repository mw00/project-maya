/* SPDX-License-Identifier: MIT */
#include <csignal>
#include <cstdio>
#include <iostream>
#include <string>

#include "glimmer_engine.h"
#include "glimmer_protocol.h"
#include "glimmer_serve.h"

int main(int argc, char **argv)
{
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
#if !defined(_WIN32)
  std::signal(SIGPIPE, SIG_IGN);
#endif
  glimmer::CliArgs args;
  std::string err;
  if (!glimmer::parse_cli(argc, argv, args, err))
  {
    std::fprintf(stderr, "maya-glimmer: %s\n", err.c_str());
    return 2;
  }
  if (args.want_help)
  {
    std::fputs(glimmer::cli_help().c_str(), stdout);
    return 0;
  }
  if (args.want_version)
  {
    std::printf("maya-glimmer %s\n", GLIMMER_VERSION);
    return 0;
  }

  GlEngineConfig cfg = {};
  cfg.model_path = args.model_path.c_str();
  cfg.draft_path = (!args.draft_off && !args.draft_path.empty()) ? args.draft_path.c_str() : nullptr;
  cfg.max_context = args.max_context;
  cfg.prefill_chunk = args.prefill_chunk;
  cfg.parallel = args.parallel;
  cfg.kv_tokens = args.kv_tokens;
  cfg.kv_gb = args.kv_gb;
  cfg.budget_gb = args.budget_gb;
  cfg.reserve_gb = args.reserve_gb;
  cfg.device_id = args.device_id;
  cfg.kv_format = args.kv_format;
  cfg.int4 = args.int4;
  cfg.no_w4a8 = args.no_w4a8;
  cfg.no_graphs = args.no_graphs;
  cfg.draft_widths = args.draft_widths;
  cfg.draft_max = args.draft_max;
  cfg.draft_cum = args.draft_cum;

  char eerr[GL_ERR_CAP] = "";
  GlEngine *eng = gl_engine_create(&cfg, eerr);
  if (!eng)
  {
    std::fprintf(stderr, "maya-glimmer: %s\n", eerr[0] ? eerr : "engine init failed");
    return 1;
  }

  int rc = 0;
  if (args.serve)
    rc = glimmer::run_serve(eng, args);
  else
    rc = glimmer::run_bench(eng, args);

  gl_engine_destroy(eng);
  return rc;
}
