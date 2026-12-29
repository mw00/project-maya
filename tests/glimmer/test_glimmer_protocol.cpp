/* SPDX-License-Identifier: MIT */
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/kv_pool.h"
#include "glimmer_protocol.h"

using namespace glimmer;

static int g_fail = 0;

static void check(bool ok, const char *what)
{
  if (!ok)
  {
    std::fprintf(stderr, "FAIL: %s\n", what);
    g_fail++;
  }
}

static void test_cli()
{
  CliArgs a;
  std::string err;

  const char *v1[] = {"maya-glimmer", "--serve", "--model", "/m.gguf", "--draft", "/d.gguf",
                      "--max-context", "65536", "--parallel", "4", "--kv", "q8", "--eos", "200001,200008"};
  check(parse_cli((int)(sizeof v1 / sizeof *v1), v1, a, err), "cli valid full");
  check(a.serve && a.model_path == "/m.gguf" && a.draft_path == "/d.gguf", "cli paths");
  check(a.max_context == 65536 && a.parallel == 4 && a.kv_format == GL_KV_Q8_0, "cli ctx/par/kv");
  check(a.eos_override.size() == 2 && a.eos_override[0] == 200001 && a.eos_override[1] == 200008, "cli eos");

  const char *v2[] = {"maya-glimmer", "-m", "/m.gguf", "--kv-f16", "--int4", "--drafting", "off", "--gpus", "0"};
  check(parse_cli((int)(sizeof v2 / sizeof *v2), v2, a, err), "cli aliases + int4 + drafting off");
  check(a.model_path == "/m.gguf" && a.kv_format == GL_KV_F16 && a.int4 && a.draft_off, "cli alias values");

  const char *v3[] = {"maya-glimmer", "--model", "/m.gguf", "--draft-widths"};
  check(parse_cli((int)(sizeof v3 / sizeof *v3), v3, a, err) && a.draft_widths, "cli draft-widths ok");

  /* Cross-flag conflict refusals */
  const char *bad1[] = {"maya-glimmer", "--model", "/m.gguf", "--draft-widths", "--draft-max", "8"};
  check(!parse_cli((int)(sizeof bad1 / sizeof *bad1), bad1, a, err), "cli draft-widths + draft-max refused");

  const char *bad2[] = {"maya-glimmer", "--model", "/m.gguf", "--draft-widths", "--draft-cum", "0.3"};
  check(!parse_cli((int)(sizeof bad2 / sizeof *bad2), bad2, a, err), "cli draft-widths + draft-cum refused");

  const char *bad3[] = {"maya-glimmer", "--model", "/m.gguf", "--parallel", "999"};
  check(!parse_cli((int)(sizeof bad3 / sizeof *bad3), bad3, a, err), "cli parallel > GL_MAX_LANES refused");

  const char *bad4[] = {"maya-glimmer", "--model", "/m.gguf", "--unknown-flag-xyz"};
  check(!parse_cli((int)(sizeof bad4 / sizeof *bad4), bad4, a, err), "cli unknown flag refused");

  const char *bad5[] = {"maya-glimmer", "--model", "/m.gguf", "--int4", "--no-w4a8"};
  check(!parse_cli((int)(sizeof bad5 / sizeof *bad5), bad5, a, err), "cli int4 + no-w4a8 refused");

  const char *v_help[] = {"maya-glimmer", "--help"};
  check(parse_cli(2, v_help, a, err) && a.want_help && cli_help().find("--draft-widths") != std::string::npos,
        "cli help");
}

static void test_gen_parser()
{
  GenRequest r;
  std::string err;

  /* Single-stream greedy with unknown future keys ignored */
  check(parse_gen_line("GEN 128 temperature=0 future_key=hello 200000,10,20,30", false, r, err), "gen single greedy");
  check(r.rid == 0 && r.max_new == 128 && r.samp.temperature == 0.0f, "gen single fields");
  check(r.prompt.size() == 4 && r.prompt[0] == 200000 && r.prompt[3] == 30, "gen single prompt");

  /* Multi-stream sampled + penalties + logit_bias + starts + think budget + stop_ids */
  const std::string line =
      "GEN 256 rid=7 slot=2 temperature=0.7 top_p=0.95 top_k=40 min_p=0.05 seed=42 "
      "penalty_repeat=1.1 penalty_freq=0.2 penalty_present=0.3 penalty_last_n=64 "
      "logit_bias=10:-5.5,20:2.0 starts=100,101;200,201 stop_ids=200001,200008 "
      "think_open=200023 think_end=200007 think_soft=64 think_hard=96 think_after=200007,200022 1,2,3";
  check(parse_gen_line(line, true, r, err), "gen multi rich");
  check(r.rid == 7 && r.slot == 2 && r.max_new == 256, "gen multi rid/slot");
  check(std::fabs(r.samp.temperature - 0.7f) < 1e-5f && r.samp.top_k == 40 && r.samp.seed == 42, "gen multi samp");
  check(std::fabs(r.samp.penalty_repeat - 1.1f) < 1e-5f && r.samp.penalty_last_n == 64, "gen multi penalties");
  check(r.logit_bias.size() == 2 && r.logit_bias[0].id == 10 && std::fabs(r.logit_bias[0].bias + 5.5f) < 1e-5f,
        "gen multi bias");
  check(r.starts.size() == 2 && r.starts[0].size() == 2 && r.starts[1][0] == 200, "gen multi starts");
  check(r.stop_ids.size() == 2 && r.stop_ids[1] == 200008, "gen multi stop_ids");
  check(r.think.active && r.think.open_id == 200023 && r.think.end_id == 200007 && r.think.soft == 64 &&
            r.think.hard == 96 && r.think.after_seqs.size() == 1 && r.think.after_seqs[0].size() == 2,
        "gen multi think");
  check(r.prompt.size() == 3 && r.prompt[2] == 3, "gen multi prompt");

  /* Adversarial / malformed GEN lines must fail closed */
  check(!parse_gen_line("GEN 0 1,2,3", false, r, err), "gen max_new=0 refused");
  check(!parse_gen_line("GEN 10", false, r, err), "gen missing prompt refused");
  check(!parse_gen_line("GEN 10 temperature=nan 1,2", false, r, err), "gen NaN temperature refused");
  check(!parse_gen_line("GEN 10 temperature=-1 1,2", false, r, err), "gen negative temperature refused");
  check(!parse_gen_line("GEN 10 1,abc,3", false, r, err), "gen bad token id refused");
  check(!parse_gen_line("GEN 10 -5,2", false, r, err), "gen negative token id refused");
  check(!parse_gen_line("GEN 10 1,2,3", true, r, err), "gen multi without rid refused");
  check(!parse_gen_line("NOTGEN 10 1,2", false, r, err), "non-GEN rejected");
}

static void test_formatters()
{
  GlEngineStats st = {};
  st.vocab = 202048;
  st.max_context = 32768;
  st.device_id = 0;
  std::snprintf(st.pci, sizeof st.pci, "0000:01:00.0");
  std::snprintf(st.kv_name, sizeof st.kv_name, "q4_1");
  std::snprintf(st.backend, sizeof st.backend, "cuda");
  st.has_drafter = true;
  st.vram_total = 32ull << 30;
  st.vram_free = 14ull << 30;
  st.weights_bytes = 15ull << 30;

  const std::string info = fmt_info_lines(st, "0.1.0", {200001, 200008});
  check(info.find("INFO ") != std::string::npos && info.find("engine_kind=glimmer") != std::string::npos &&
            info.find("eos=200001,200008") != std::string::npos && info.find("spec=dflash2") != std::string::npos,
        "fmt_info_lines");

  const std::string vram = fmt_vram_line(st);
  check(vram.find("VRAM dev=0 pci=0000:01:00.0") == 0, "fmt_vram_line");

  check(fmt_ready_line(32768, 1) == "READY 32768 stop\n", "fmt_ready single");
  check(fmt_ready_line(32768, 4) == "READY 32768 stop multi=4\n", "fmt_ready multi");
  check(fmt_tok_line(0, false, 42) == "T 42\n", "fmt_tok single");
  check(fmt_tok_line(7, true, 42) == "T 7 42\n", "fmt_tok multi");
  check(fmt_err_line(7, true, "bad\nline") == "ERR 7 bad line\n", "fmt_err sanitizes newlines");

  DoneStats d;
  d.generated = 10, d.prompt_tokens = 25, d.prompt_ms = 12.5, d.decode_ms = 50.0, d.finish = "stop",
  d.drafts_accepted = 6, d.drafts_offered = 10, d.reused = 20;
  const std::string ds_single = fmt_done_line(0, false, d);
  const std::string ds_multi = fmt_done_line(3, true, d);
  check(ds_single.rfind("DONE 10 25 ", 0) == 0 && ds_single.find(" stop 6 10 20 0 0\n") != std::string::npos,
        "fmt_done single");
  check(ds_multi.rfind("DONE 3 10 25 ", 0) == 0 && ds_multi.find(" stop 6 10 20 0 0\n") != std::string::npos,
        "fmt_done multi");
}

static void test_draft_widths()
{
  GlDraftWidths w = {};
  w.n = 3;
  w.w[0] = {4, 100};
  w.w[1] = {8, 110};
  w.w[2] = {12, 200};
  w.step = 4;
  w.step_us = 90;
  w.base_us = 10;

  check(draft_width_us_cpp(&w, 1) == 100 && draft_width_us_cpp(&w, 4) == 100 && draft_width_us_cpp(&w, 5) == 110,
        "draft_width_us steps");
  check(draft_width_us_cpp(&w, 13) == 290 && draft_width_us_cpp(&w, 17) == 380, "draft_width_us extrapolation");

  int avail[2] = {8, 8}, cap[2] = {8, 8};
  float conf[16];
  for (int i = 0; i < 16; i++)
    conf[i] = 0.95f;
  check(draft_width_budget_cpp(&w, 2, 2, avail, cap, conf, 8, 7) == 6, "draft_width_budget stops at step");
  check(draft_width_budget_cpp(nullptr, 2, 2, avail, cap, conf, 8, 7) == 7, "draft_width_budget NULL passthrough");
  GlDraftWidths over = w;
  over.n = GL_DRAFT_WIDTHS_MAX + 1;
  check(draft_width_budget_cpp(&over, 2, 2, avail, cap, conf, 8, 7) == 7, "draft_width_budget over-n passthrough");
  conf[0] = conf[8] = NAN;
  check(draft_width_budget_cpp(&w, 2, 2, avail, cap, conf, 8, 7) == 0, "draft_width_budget NaN fail-closed");
}

static void test_kv_pool_default()
{
  const uint64_t page = 2ull << 20, plenty = 1ull << 40;
  check(kv_tokens_auto(8192, 1, page, plenty) == 8192, "kv default: one lane, one context");
  check(kv_tokens_auto(8192, 2, page, plenty) == 16384, "kv default: a context a lane");
  check(kv_tokens_auto(700, 4, page, plenty) == 4 * 1024, "kv default: each lane's pages whole");
  check(kv_tokens_auto(1048576, 4, page, 14ull << 30) == 3584 * KV_PAGE_TOKENS, "kv default: half the spare memory");
  check(kv_tokens_auto(1048576, 4, page, 0) == 1048576, "kv default: never under one context");
  check(kv_tokens_auto(8192, 0, page, plenty) == 8192, "kv default: no lanes given is one");
}

int main()
{
  test_cli();
  test_gen_parser();
  test_formatters();
  test_draft_widths();
  test_kv_pool_default();
  if (g_fail)
  {
    std::fprintf(stderr, "[test_glimmer_protocol] %d FAILED\n", g_fail);
    return 1;
  }
  std::printf("[test_glimmer_protocol] ok\n");
  return 0;
}
