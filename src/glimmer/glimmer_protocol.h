/* SPDX-License-Identifier: MIT */
#ifndef MAYA_GLIMMER_PROTOCOL_H
#define MAYA_GLIMMER_PROTOCOL_H

/* Pure-host CLI and Maya stdio wire protocol parser/formatter (zero GPU deps; directly unit-testable). */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "glimmer_types.h"

namespace glimmer
{

struct CliArgs
{
  bool want_help = false;
  bool want_version = false;
  bool serve = false;
  bool bench = false;
  bool int4 = false;
  bool no_w4a8 = false;
  bool no_graphs = false;
  bool no_slots = false;
  bool draft_widths = false;
  bool draft_off = false;
  std::string model_path;
  std::string draft_path;
  uint32_t max_context = 32768;
  uint32_t prefill_chunk = 2048;
  uint32_t parallel = 1;
  uint32_t kv_tokens = 0;
  double kv_gb = 0.0;
  double budget_gb = 0.0;
  double reserve_gb = 0.0;
  int device_id = 0;
  GlKvFormat kv_format = GL_KV_AUTO;
  uint32_t draft_max = 0;
  float draft_cum = 0.0f;
  uint32_t bench_tokens = 128;
  uint32_t bench_prompt = 2048;
  std::vector<int32_t> eos_override;
};

struct ThinkBudgetSpec
{
  bool active = false;
  uint32_t soft = 0;
  uint32_t hard = 0;
  int32_t open_id = -1;
  int32_t end_id = -1;
  int32_t end_also = -1;
  std::vector<int32_t> stop_ids;
  std::vector<int32_t> weak_ids;
  std::vector<int32_t> dig_ids;
  std::vector<std::vector<int32_t>> after_seqs; /* think_after=id,id;id,id */
};

struct GenRequest
{
  int64_t rid = 0; /* 0 in single mode; >=1 in multi mode */
  int32_t slot = -1;
  uint32_t max_new = 0;
  bool cold = false;
  bool spec = true;
  uint32_t spec_max = 0;
  float spec_min_p = 0.0f;
  float spec_cum = 0.0f;
  GlSampling samp = {0.0f, 1.0f, 0u, 0.0f, 1ull, 1.0f, 0.0f, 0.0f, 64};
  std::vector<GlBiasEntry> logit_bias;
  std::vector<std::vector<int32_t>> starts;
  std::vector<int32_t> stop_ids;
  ThinkBudgetSpec think;
  std::vector<int32_t> prompt;
};

struct DoneStats
{
  uint32_t generated = 0;
  uint32_t prompt_tokens = 0;
  double prompt_ms = 0.0;
  double decode_ms = 0.0;
  const char *finish = "stop"; /* "stop" | "length" | "cancel" */
  uint32_t drafts_accepted = 0;
  uint32_t drafts_offered = 0;
  uint32_t reused = 0;
  uint32_t hits = 0;
  uint32_t lookups = 0;
};

bool parse_cli(int argc, const char *const *argv, CliArgs &out, std::string &err);
std::string cli_help();

/* Parse one GEN line from Maya serve/server.py. Unknown key=value pairs are ignored per Maya contract.
   Malformed numeric values, missing/empty prompt, or out-of-range bounds fail closed with a clear err. */
bool parse_gen_line(const std::string &line, bool multi_mode, GenRequest &out, std::string &err);

std::string fmt_info_lines(const GlEngineStats &st, const char *version, const std::vector<int32_t> &eos);
std::string fmt_vram_line(const GlEngineStats &st);
std::string fmt_ready_line(uint32_t max_context, uint32_t multi);
std::string fmt_pp_line(int64_t rid, bool multi, uint32_t read, uint32_t total, double prompt_ms, double tok_s,
                        uint32_t reused);
std::string fmt_tok_line(int64_t rid, bool multi, int32_t tok);
std::string fmt_done_line(int64_t rid, bool multi, const DoneStats &d);
std::string fmt_err_line(int64_t rid, bool multi, const std::string &msg);
std::string fmt_stat_line(double tok_s, double ms_tok, uint32_t active);

/* Pure deterministic draft-width helpers (also exposed to tests). */
uint32_t draft_width_us_cpp(const GlDraftWidths *w, uint32_t rows);
uint32_t draft_width_budget_cpp(const GlDraftWidths *w, uint32_t n, uint32_t rows, const int *avail, const int *cap,
                                const float *conf, uint32_t stride, uint32_t budget);

} // namespace glimmer

#endif
