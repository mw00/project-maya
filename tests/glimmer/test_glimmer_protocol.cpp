/* SPDX-License-Identifier: MIT */
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "core/kv_pool.h"
#include "glimmer_protocol.h"
#include "glimmer_sched.h"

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

  const char *v3[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--draft-widths"};
  check(parse_cli((int)(sizeof v3 / sizeof *v3), v3, a, err) && a.draft_widths, "cli draft-widths ok");

  /* Cross-flag conflict refusals */
  const char *bad0[] = {"maya-glimmer", "--model", "/m.gguf", "--draft-widths"};
  check(!parse_cli((int)(sizeof bad0 / sizeof *bad0), bad0, a, err), "cli draft-widths without draft refused");

  const char *bad0b[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--drafting", "off",
                         "--draft-widths"};
  check(!parse_cli((int)(sizeof bad0b / sizeof *bad0b), bad0b, a, err), "cli draft-widths + drafting off refused");

  const char *bad0c[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--int4", "--draft-widths"};
  check(!parse_cli((int)(sizeof bad0c / sizeof *bad0c), bad0c, a, err), "cli draft-widths + int4 refused");

  const char *bad0d[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--no-w4a8", "--draft-widths"};
  check(!parse_cli((int)(sizeof bad0d / sizeof *bad0d), bad0d, a, err), "cli draft-widths + no-w4a8 refused");

  const char *bad1[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--draft-widths", "--draft-max", "8"};
  check(!parse_cli((int)(sizeof bad1 / sizeof *bad1), bad1, a, err), "cli draft-widths + draft-max refused");

  const char *bad2[] = {"maya-glimmer", "--model", "/m.gguf", "--draft", "/d.gguf", "--draft-widths", "--draft-cum",
                        "0.3"};
  check(!parse_cli((int)(sizeof bad2 / sizeof *bad2), bad2, a, err), "cli draft-widths + draft-cum refused");

  const char *bad3[] = {"maya-glimmer", "--model", "/m.gguf", "--parallel", "999"};
  check(!parse_cli((int)(sizeof bad3 / sizeof *bad3), bad3, a, err), "cli parallel > GL_MAX_LANES refused");

  const char *bad3b[] = {"maya-glimmer", "--model", "/m.gguf", "--parallel", " -1"};
  check(!parse_cli((int)(sizeof bad3b / sizeof *bad3b), bad3b, a, err), "cli leading-space negative parallel refused");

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

  /* Maya wire aliases: think_budget, think_stop (singular), >128 weak/dig stop IDs, spec=N */
  std::string big_ids;
  for (int i = 0; i < 200; i++)
  {
    if (i)
      big_ids.push_back(',');
    big_ids += std::to_string(1000 + i);
  }
  const std::string alias_line =
      "GEN 64 rid=11 spec=8 think_budget=48 think_end=200007 think_stop=10,11 think_weak=" + big_ids +
      " think_dig=" + big_ids + " 1,2,3";
  check(parse_gen_line(alias_line, true, r, err), "gen wire aliases + >128 think stop tables");
  check(r.spec_max == 7 && r.think.hard == 48 && r.think.stop_ids.size() == 2 && r.think.weak_ids.size() == 200 &&
            r.think.dig_ids.size() == 200,
        "gen wire alias values");

  /* spec=0 and spec=1 both disable drafting (Maya verify window 1 = anchor only); spec>=2 enables drafting */
  check(parse_gen_line("GEN 16 spec=0 1,2", false, r, err) && !r.spec && r.spec_max == 0, "gen spec=0 off");
  check(parse_gen_line("GEN 16 spec=1 1,2", false, r, err) && !r.spec && r.spec_max == 0, "gen spec=1 off");
  check(parse_gen_line("GEN 16 spec=2 1,2", false, r, err) && r.spec && r.spec_max == 1, "gen spec=2 max=1");

  /* starts= supports up to GL_MAX_START_SEQS (256) sequences of length GL_MAX_START_LEN (32) */
  std::string seq32;
  for (int j = 0; j < 32; j++)
  {
    if (j)
      seq32.push_back(',');
    seq32 += std::to_string(10 + j);
  }
  std::string starts256;
  for (int i = 0; i < 256; i++)
  {
    if (i)
      starts256.push_back(';');
    starts256 += seq32;
  }
  check(parse_gen_line("GEN 16 starts=" + starts256 + " 1,2", false, r, err) && r.starts.size() == 256 &&
            r.starts[0].size() == 32,
        "gen starts 256x32 accepted");
  check(!parse_gen_line("GEN 16 starts=" + starts256 + ";1,2 1,2", false, r, err), "gen starts 257 refused");
  check(!parse_gen_line("GEN 16 starts=" + seq32 + ",99 1,2", false, r, err), "gen starts len 33 refused");

  /* rid= pre-scan ensures multi-mode parse errors still route ERR <rid> */
  check(!parse_gen_line("GEN 0 rid=17 1,2,3", true, r, err) && r.rid == 17, "gen rid preserved on max_new=0");
  check(!parse_gen_line("GEN 10 temperature=nan rid=19 1,2", true, r, err) && r.rid == 19,
        "gen rid preserved on bad option");
  check(!parse_gen_line("GEN 10 rid=21", true, r, err) && r.rid == 21, "gen rid preserved on missing prompt");
  check(!parse_gen_line("GEN rid=23 1,2,3", true, r, err) && r.rid == 23, "gen rid preserved on missing max_new");
  check(!parse_gen_line("GEN 10 rid=bad rid=29 1,2,3", true, r, err) && r.rid == 29,
        "gen rid preserved past earlier bad rid=");

  /* Leading '+' must be rejected on signed integer fields too */
  check(!parse_gen_line("GEN 10 rid=+5 1,2,3", true, r, err), "gen rid=+5 refused");
  check(!parse_gen_line("GEN 10 slot=+1 1,2,3", false, r, err), "gen slot=+1 refused");

  /* Adversarial / malformed GEN lines must fail closed */
  check(!parse_gen_line("GEN 0 1,2,3", false, r, err), "gen max_new=0 refused");
  check(!parse_gen_line("GEN 10", false, r, err), "gen missing prompt refused");
  check(!parse_gen_line("GEN 10 temperature=nan 1,2", false, r, err), "gen NaN temperature refused");
  check(!parse_gen_line("GEN 10 temperature=-1 1,2", false, r, err), "gen negative temperature refused");
  check(!parse_gen_line("GEN 10 1,abc,3", false, r, err), "gen bad token id refused");
  check(!parse_gen_line("GEN 10 -5,2", false, r, err), "gen negative token id refused");
  check(!parse_gen_line("GEN 10 1,2,3", true, r, err), "gen multi without rid refused");
  check(!parse_gen_line("NOTGEN 10 1,2", false, r, err), "non-GEN rejected");
  const std::string nul_line("GEN 10 temperature=0\0bad 1,2", 28);
  check(!parse_gen_line(nul_line, false, r, err), "gen embedded NUL refused");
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
  check(info.find("INFO engine=0.1.0 engine_kind=glimmer") == 0 &&
            info.find("eos=200001,200008") != std::string::npos && info.find("spec=dflash2") != std::string::npos &&
            info.find("starts=1") != std::string::npos,
        "fmt_info_lines");

  const std::string vram = fmt_vram_line(st);
  check(vram.find("VRAM dev=0 pci=0000:01:00.0 total=34359738368 free=15032385536 weights=16106127360") == 0,
        "fmt_vram_line byte fields");

  const std::string stat = fmt_stat_line(123.4, 8.10, 2);
  check(stat == "STAT tok_s=123.4 ms_tok=8.10 active=2\n", "fmt_stat_line kv format");

  check(fmt_ready_line(32768, 1) == "READY 32768 stop\n", "fmt_ready single");
  check(fmt_ready_line(32768, 4) == "READY 32768 stop multi=4\n", "fmt_ready multi");
  check(fmt_tok_line(0, false, 42) == "T 42\n", "fmt_tok single");
  check(fmt_tok_line(7, true, 42) == "T 7 42\n", "fmt_tok multi");
  check(fmt_err_line(7, true, "bad\nline\t\x1b\x7f") == "ERR 7 bad line   \n", "fmt_err sanitizes control chars");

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
  /* When rows > n (non-drafted sibling lanes in the same step), baseline exp_tok must count rows, not n. */
  int avail1[1] = {4}, cap1[1] = {4};
  float low_conf[4] = {0.1f, 0.1f, 0.1f, 0.1f};
  /* At rows=4, adding 1 row jumps from 100us -> 110us (+10% cost) for only +0.1 tok over 4.0 (+2.5%): must return 0. */
  check(draft_width_budget_cpp(&w, 1, 4, avail1, cap1, low_conf, 4, 4) == 0,
        "draft_width_budget baseline uses rows not n");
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

static void test_kv_sched()
{
  /* 16 pages of 512 tokens. reading: {reading, pos, prompt, pages, age} */
  KvPlan p{16, 512, {}};
  uint32_t streak = 0;
  check(kv_prompt_fits_pool(p, 16 * 512 - 1), "sched: a prompt and its first token fill the pool");
  check(!kv_prompt_fits_pool(p, 16 * 512), "sched: no page for the first token");
  check(kv_pick_waiting(p, {}, streak) == -1, "sched: nothing waits");
  check(kv_pick_waiting(p, {4950}, streak) == 0, "sched: an empty pool admits");

  p.lanes = {{true, 0, 4950, 0, 1}};
  check(kv_pick_waiting(p, {4950}, streak) == -1, "sched: a prompt being read keeps its pages");
  check(kv_pick_waiting(p, {2000}, streak) == 0, "sched: a shorter one fits beside it");
  p.lanes = {{false, 5000, 4950, 10, 1}};
  check(kv_pick_waiting(p, {5 * 512 - 1}, streak) == 0, "sched: five pages beside ten and a reserve");
  check(kv_pick_waiting(p, {5 * 512}, streak) == -1, "sched: an answering lane's next page is kept");

  streak = 0;
  for (uint32_t i = 0; i < kBackfillStreakMax; i++)
    check(kv_pick_waiting(p, {4950, 4000, 100}, streak) == 2, "sched: a short one goes ahead of the blocked");
  check(kv_pick_waiting(p, {4950, 4000, 100}, streak) == -1, "sched: but not forever");
  p.lanes.clear();
  check(kv_pick_waiting(p, {4950, 100}, streak) == 0 && streak == 0, "sched: then the first");

  p.lanes = {{false, 5000, 4950, 10, 1}, {true, 1024, 4950, 2, 2}};
  check(kv_piece(p, p.lanes[1], 2048, 0) == 3 * 512, "sched: a piece up to the free pages less the reserve");
  check(kv_piece(p, p.lanes[1], 2048, 3) == 0, "sched: pages this step already promised");
  check(kv_piece(p, p.lanes[1], 100, 0) == 100, "sched: a piece that fits is whole");
  p.lanes[1].pos = 1000;
  check(kv_piece(p, p.lanes[1], 2048, 3) == 24, "sched: the rest of a page held costs none");
  check(kv_need(p, p.lanes[1], 25) == 1 && kv_need(p, p.lanes[1], 24) == 0, "sched: pages for more tokens");

  /* full pool, an answer on a page's edge */
  p.lanes = {{false, 4096, 4000, 8, 1}, {true, 1024, 4000, 4, 2}, {true, 512, 4000, 4, 3}};
  check(kv_pick_victim(p) == 2, "sched: the youngest reading lane goes back");
  p.lanes[0].pos = 4000;
  check(kv_pick_victim(p) == -1, "sched: room in the page held: no victim");
  p.lanes = {{false, 4096, 4000, 8, 7}, {false, 4000, 4000, 8, 9}};
  check(kv_pick_victim(p) == 1, "sched: no lane reads: the youngest answer");
  p.lanes = {{true, 4096, 5000, 8, 1}, {true, 4096, 5000, 8, 2}};
  check(kv_pick_victim(p) == 1, "sched: readers alone and stuck: the youngest");
  p.lanes = {{true, 4096, 5000, 8, 1}};
  check(kv_pick_victim(p) == -1, "sched: a reader with room goes on");
  /* a reading lane holding 0 pages cannot free any: fall back to the youngest answering lane instead of -1 */
  p.lanes = {{false, 4096, 1024, 8, 1}, {false, 4096, 1024, 8, 2}, {true, 0, 100, 0, 3}};
  check(kv_pick_victim(p) == 1, "sched: 0-page reader does not block evicting youngest answer");
  /* if another reading lane holds pages, still prefer that reader over answering lanes */
  p.lanes = {{false, 4096, 1024, 8, 1}, {false, 3584, 1024, 7, 2}, {true, 512, 1000, 1, 3}, {true, 0, 100, 0, 4}};
  check(kv_pick_victim(p) == 2, "sched: reader with pages still preferred over answering lanes");
  check(kv_pick_victim(KvPlan{0, 512, {{false, 4096, 4000, 0, 1}}}) == -1, "sched: no pool, no victim");

  /* two answers at a page's end, one page free past their own tokens */
  p.lanes = {{false, 510, 500, 1, 1}, {false, 1022, 500, 2, 2}};
  p.total = 4;
  const float conf[2][4] = {{0.9f, 0.9f, 0.9f, 0.9f}, {0.9f, 0.5f, 0.5f, 0.5f}};
  uint32_t take[2] = {4, 4};
  kv_trim_drafts(p, &conf[0][0], 4, take);
  check(take[0] == 4 && take[1] == 1, "sched: the least likely drafts give way");
  uint32_t fits[2] = {1, 1};
  kv_trim_drafts(p, &conf[0][0], 4, fits);
  check(fits[0] == 1 && fits[1] == 1, "sched: drafts in a held page stay");
}

int main()
{
  test_cli();
  test_gen_parser();
  test_formatters();
  test_draft_widths();
  test_kv_pool_default();
  test_kv_sched();
  if (g_fail)
  {
    std::fprintf(stderr, "[test_glimmer_protocol] %d FAILED\n", g_fail);
    return 1;
  }
  std::printf("[test_glimmer_protocol] ok\n");
  return 0;
}
