/* SPDX-License-Identifier: MIT */
#include "glimmer_protocol.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace glimmer
{

namespace
{

bool has_bad_ws_or_nul(const std::string &s)
{
  return s.empty() || std::isspace((unsigned char)s[0]) || s.find('\0') != std::string::npos;
}

bool parse_u32_strict(const std::string &s, uint32_t &out, uint32_t lo, uint32_t hi)
{
  if (has_bad_ws_or_nul(s) || s[0] == '-' || s[0] == '+')
    return false;
  char *end = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || !end || (size_t)(end - s.c_str()) != s.size() || v < lo || v > hi)
    return false;
  out = (uint32_t)v;
  return true;
}

bool parse_u64_strict(const std::string &s, uint64_t &out)
{
  if (has_bad_ws_or_nul(s) || s[0] == '-' || s[0] == '+')
    return false;
  char *end = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (errno != 0 || !end || (size_t)(end - s.c_str()) != s.size())
    return false;
  out = (uint64_t)v;
  return true;
}

bool parse_i64_strict(const std::string &s, int64_t &out, int64_t lo, int64_t hi)
{
  if (has_bad_ws_or_nul(s) || s[0] == '+')
    return false;
  char *end = nullptr;
  errno = 0;
  long long v = std::strtoll(s.c_str(), &end, 10);
  if (errno != 0 || !end || (size_t)(end - s.c_str()) != s.size() || v < lo || v > hi)
    return false;
  out = (int64_t)v;
  return true;
}

bool parse_i32_strict(const std::string &s, int32_t &out, int32_t lo, int32_t hi)
{
  int64_t v = 0;
  if (!parse_i64_strict(s, v, lo, hi))
    return false;
  out = (int32_t)v;
  return true;
}

bool parse_f32_strict(const std::string &s, float &out, float lo, float hi)
{
  if (has_bad_ws_or_nul(s))
    return false;
  char *end = nullptr;
  errno = 0;
  float v = std::strtof(s.c_str(), &end);
  if (errno != 0 || !end || (size_t)(end - s.c_str()) != s.size() || !std::isfinite(v) || v < lo || v > hi)
    return false;
  out = v;
  return true;
}

bool parse_f64_strict(const std::string &s, double &out, double lo, double hi)
{
  if (has_bad_ws_or_nul(s))
    return false;
  char *end = nullptr;
  errno = 0;
  double v = std::strtod(s.c_str(), &end);
  if (errno != 0 || !end || (size_t)(end - s.c_str()) != s.size() || !std::isfinite(v) || v < lo || v > hi)
    return false;
  out = v;
  return true;
}

bool parse_id_list(const std::string &s, std::vector<int32_t> &out, size_t max_count, bool allow_empty)
{
  out.clear();
  if (s.empty())
    return allow_empty;
  size_t pos = 0;
  while (pos <= s.size())
  {
    const size_t comma = s.find(',', pos);
    const std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    int32_t id = 0;
    if (!parse_i32_strict(tok, id, 0, std::numeric_limits<int32_t>::max()))
      return false;
    if (max_count && out.size() >= max_count)
      return false;
    out.push_back(id);
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return !out.empty();
}

bool parse_seq_list(const std::string &s, std::vector<std::vector<int32_t>> &out, size_t max_seqs, size_t max_len)
{
  out.clear();
  if (s.empty())
    return true;
  size_t pos = 0;
  while (pos <= s.size())
  {
    const size_t semi = s.find(';', pos);
    const std::string part = (semi == std::string::npos) ? s.substr(pos) : s.substr(pos, semi - pos);
    if (out.size() >= max_seqs)
      return false;
    std::vector<int32_t> seq;
    if (!parse_id_list(part, seq, max_len, false))
      return false;
    out.push_back(std::move(seq));
    if (semi == std::string::npos)
      break;
    pos = semi + 1;
  }
  return true;
}

bool parse_bias_list(const std::string &s, std::vector<GlBiasEntry> &out)
{
  out.clear();
  if (s.empty())
    return true;
  size_t pos = 0;
  while (pos <= s.size())
  {
    const size_t comma = s.find(',', pos);
    const std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    const size_t colon = item.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= item.size())
      return false;
    int32_t id = 0;
    float bias = 0.0f;
    if (!parse_i32_strict(item.substr(0, colon), id, 0, std::numeric_limits<int32_t>::max()))
      return false;
    if (!parse_f32_strict(item.substr(colon + 1), bias, -100.0f, 100.0f))
      return false;
    if (out.size() >= GL_MAX_LOGIT_BIAS)
      return false;
    out.push_back(GlBiasEntry{id, bias});
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return true;
}

std::string sanitize_single_line(const std::string &msg)
{
  std::string r = msg;
  for (char &c : r)
  {
    if ((unsigned char)c < 0x20u || c == 0x7f)
      c = ' ';
  }
  return r;
}

} // namespace

std::string cli_help()
{
  return
      "maya-glimmer (Muse Glimmer 1.5 native CUDA/HIP engine)\n"
      "Usage: maya-glimmer --model <path.gguf> [options]\n"
      "  -m, --model <path>        Model GGUF path (required unless --help/--version)\n"
      "  --draft <path>            Optional DFlash-2 drafter GGUF path\n"
      "  --serve                   Run Maya stdio engine server protocol\n"
      "  --bench                   Run local prompt/decode benchmark\n"
      "  --max-context <N>         Maximum context length (default: 32768)\n"
      "  --prefill-chunk <N>       Prefill chunk tokens per step (default: 2048)\n"
      "  --parallel <N>            Concurrent serve lanes, 1..64 (default: 1)\n"
      "  --kv <q4|q8|f16>          Global NoPE KV format (default: q4)\n"
      "  --kv-f16                  Alias for --kv f16\n"
      "  --kv-q8                   Alias for --kv q8\n"
      "  --kv-tokens <N>           Global KV pool capacity in tokens\n"
      "  --kv-gb <GB>              Global KV pool capacity in GiB\n"
      "  --budget-gb <GB>          VRAM budget hint in GiB\n"
      "  --reserve-gb <GB>         Host RAM reserve in GiB\n"
      "  --gpus <id>               GPU device id (default: 0)\n"
      "  --int4                    Enable opt-in W4A4 (RHT32 + INT4) execution\n"
      "  --no-w4a8                 Disable FQ4 W4A8 repack (W4A16 fallback)\n"
      "  --no-graphs               Disable GPU Graph capture/replay\n"
      "  --no-slots                Disable in-memory KV prefix cache slots\n"
      "  --drafting <on|off>       Enable/disable DFlash-2 speculative drafting\n"
      "  --draft-widths            Enable verify-width adaptive draft budgeting\n"
      "  --draft-max <N>           Maximum draft tokens per round\n"
      "  --draft-cum <F>           Cumulative confidence floor (0..1)\n"
      "  --eos <id,id,...>         Override EOS stop token IDs\n"
      "  --bench-prompt <N>        Benchmark prompt length (default: 2048)\n"
      "  --bench-tokens <N>        Benchmark decode tokens (default: 128)\n"
      "  --version                 Print version and exit\n"
      "  -h, --help                Show this help\n";
}

bool parse_cli(int argc, const char *const *argv, CliArgs &out, std::string &err)
{
  out = CliArgs{};
  err.clear();
  auto need_val = [&](int &i, const char *flag, std::string &val) -> bool {
    if (i + 1 >= argc)
    {
      err = std::string("missing value for ") + flag;
      return false;
    }
    val = argv[++i];
    return true;
  };

  for (int i = 1; i < argc; i++)
  {
    const std::string a = argv[i];
    std::string v;
    if (a == "-h" || a == "--help")
    {
      out.want_help = true;
      return true;
    }
    if (a == "--version" || a == "-V")
    {
      out.want_version = true;
      return true;
    }
    if (a == "--serve")
      out.serve = true;
    else if (a == "--bench")
      out.bench = true;
    else if (a == "--int4")
      out.int4 = true;
    else if (a == "--no-w4a8" || a == "--no-int8")
      out.no_w4a8 = true;
    else if (a == "--no-graphs")
      out.no_graphs = true;
    else if (a == "--no-slots")
      out.no_slots = true;
    else if (a == "--draft-widths")
      out.draft_widths = true;
    else if (a == "--kv-f16")
      out.kv_format = GL_KV_F16;
    else if (a == "--kv-q8")
      out.kv_format = GL_KV_Q8_0;
    else if (a == "-m" || a == "--model")
    {
      if (!need_val(i, a.c_str(), out.model_path))
        return false;
    }
    else if (a == "--draft" || a == "--drafter")
    {
      if (!need_val(i, a.c_str(), out.draft_path))
        return false;
    }
    else if (a == "--max-context" || a == "--ctx" || a == "-c")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.max_context, 64u, 1048576u))
      {
        err = "invalid --max-context: " + v;
        return false;
      }
    }
    else if (a == "--prefill-chunk" || a == "--max-tokens")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.prefill_chunk, 16u, 32768u))
      {
        err = "invalid --prefill-chunk: " + v;
        return false;
      }
    }
    else if (a == "--parallel" || a == "--multi" || a == "-np")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.parallel, 1u, GL_MAX_LANES))
      {
        err = "invalid --parallel (must be 1..64): " + v;
        return false;
      }
    }
    else if (a == "--kv")
    {
      if (!need_val(i, a.c_str(), v))
        return false;
      if (v == "auto" || v == "q4" || v == "q4_1")
        out.kv_format = GL_KV_Q4_1;
      else if (v == "q8" || v == "q8_0")
        out.kv_format = GL_KV_Q8_0;
      else if (v == "f16" || v == "fp16")
        out.kv_format = GL_KV_F16;
      else
      {
        err = "unknown --kv format: " + v;
        return false;
      }
    }
    else if (a == "--kv-tokens")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.kv_tokens, 64u, 4194304u))
      {
        err = "invalid --kv-tokens: " + v;
        return false;
      }
    }
    else if (a == "--kv-gb")
    {
      if (!need_val(i, a.c_str(), v) || !parse_f64_strict(v, out.kv_gb, 0.0, 4096.0))
      {
        err = "invalid --kv-gb: " + v;
        return false;
      }
    }
    else if (a == "--budget-gb")
    {
      if (!need_val(i, a.c_str(), v) || !parse_f64_strict(v, out.budget_gb, 0.0, 4096.0))
      {
        err = "invalid --budget-gb: " + v;
        return false;
      }
    }
    else if (a == "--reserve-gb")
    {
      if (!need_val(i, a.c_str(), v) || !parse_f64_strict(v, out.reserve_gb, 0.0, 4096.0))
      {
        err = "invalid --reserve-gb: " + v;
        return false;
      }
    }
    else if (a == "--gpus" || a == "--gpu" || a == "--device")
    {
      if (!need_val(i, a.c_str(), v))
        return false;
      if (v != "auto" && !parse_i32_strict(v, out.device_id, 0, 63))
      {
        err = "invalid --gpus (single GPU id expected): " + v;
        return false;
      }
    }
    else if (a == "--drafting")
    {
      if (!need_val(i, a.c_str(), v))
        return false;
      if (v == "off" || v == "0" || v == "false" || v == "none")
        out.draft_off = true;
      else if (v == "on" || v == "1" || v == "true" || v == "auto")
        out.draft_off = false;
      else
      {
        err = "invalid --drafting value: " + v;
        return false;
      }
    }
    else if (a == "--draft-max")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.draft_max, 1u, GL_MAX_BLOCK))
      {
        err = "invalid --draft-max: " + v;
        return false;
      }
    }
    else if (a == "--draft-cum")
    {
      if (!need_val(i, a.c_str(), v) || !parse_f32_strict(v, out.draft_cum, 0.0f, 1.0f))
      {
        err = "invalid --draft-cum: " + v;
        return false;
      }
    }
    else if (a == "--eos")
    {
      if (!need_val(i, a.c_str(), v) || !parse_id_list(v, out.eos_override, GL_MAX_EOS, false))
      {
        err = "invalid --eos token list: " + v;
        return false;
      }
    }
    else if (a == "--bench-prompt")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.bench_prompt, 1u, 1048576u))
      {
        err = "invalid --bench-prompt: " + v;
        return false;
      }
    }
    else if (a == "--bench-tokens")
    {
      if (!need_val(i, a.c_str(), v) || !parse_u32_strict(v, out.bench_tokens, 1u, 131072u))
      {
        err = "invalid --bench-tokens: " + v;
        return false;
      }
    }
    else
    {
      err = "unknown option: " + a;
      return false;
    }
  }

  if (out.model_path.empty())
  {
    err = "missing required --model <path.gguf>";
    return false;
  }
  if (out.int4 && out.no_w4a8)
  {
    err = "--int4 and --no-w4a8 are mutually exclusive";
    return false;
  }
  if (out.draft_widths && (out.draft_max > 0 || out.draft_cum > 0.0f))
  {
    err = "--draft-widths cannot be combined with --draft-max or --draft-cum";
    return false;
  }
  if (out.draft_widths && (out.draft_off || out.draft_path.empty() || out.int4 || out.no_w4a8))
  {
    err = "--draft-widths requires an active W4A8 drafter (--draft without --drafting off, --int4, or --no-w4a8)";
    return false;
  }
  if (out.kv_tokens > 0 && out.kv_gb > 0.0)
  {
    err = "--kv-tokens and --kv-gb are mutually exclusive";
    return false;
  }
  return true;
}

bool parse_gen_line(const std::string &line, bool multi_mode, GenRequest &out, std::string &err)
{
  out = GenRequest{};
  err.clear();

  if (line.find('\0') != std::string::npos)
  {
    err = "NUL byte in GEN command";
    return false;
  }

  std::istringstream iss(line);
  std::vector<std::string> toks;
  std::string w;
  while (iss >> w)
    toks.push_back(std::move(w));

  /* Pre-scan rid= across all tokens (including a misplaced/final rid= when prompt is missing) so parse
     failures still route ERR <rid> in multi mode instead of hanging the client. */
  bool saw_rid = false;
  if (!toks.empty() && toks[0] == "GEN")
  {
    for (size_t i = 1; i < toks.size(); i++)
    {
      if (toks[i].rfind("rid=", 0) == 0)
      {
        int64_t r = 0;
        if (parse_i64_strict(toks[i].substr(4), r, 1, std::numeric_limits<int64_t>::max()))
        {
          out.rid = r;
          saw_rid = true;
          break;
        }
      }
    }
  }

  if (toks.size() < 3 || toks[0] != "GEN")
  {
    err = "malformed GEN command";
    return false;
  }
  if (!parse_u32_strict(toks[1], out.max_new, 1u, 1048576u))
  {
    err = "invalid max_new in GEN";
    return false;
  }

  for (size_t i = 2; i + 1 < toks.size(); i++)
  {
    const std::string &kv = toks[i];
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || eq == 0)
    {
      err = "malformed GEN option: " + kv;
      return false;
    }
    const std::string k = kv.substr(0, eq);
    const std::string v = kv.substr(eq + 1);
    if (k == "rid")
    {
      if (!parse_i64_strict(v, out.rid, 1, std::numeric_limits<int64_t>::max()))
      {
        err = "invalid rid: " + v;
        return false;
      }
      saw_rid = true;
    }
    else if (k == "slot")
    {
      if (!parse_i32_strict(v, out.slot, -1, 1024))
      {
        err = "invalid slot: " + v;
        return false;
      }
    }
    else if (k == "cold")
    {
      uint32_t b = 0;
      if (!parse_u32_strict(v, b, 0u, 1u))
      {
        err = "invalid cold: " + v;
        return false;
      }
      out.cold = b != 0;
    }
    else if (k == "spec")
    {
      uint32_t b = 0;
      if (!parse_u32_strict(v, b, 0u, GL_MAX_BLOCK + 1u))
      {
        err = "invalid spec: " + v;
        return false;
      }
      /* Maya serve protocol: spec=0 or spec=1 disables drafting (verify window 1 = anchor only);
         spec=2..17 enables drafting with verify window W (1 anchor + W-1 drafts). */
      out.spec = b >= 2u;
      if (b >= 2u && out.spec_max == 0u)
        out.spec_max = b - 1u;
    }
    else if (k == "spec_max")
    {
      if (!parse_u32_strict(v, out.spec_max, 0u, GL_MAX_BLOCK))
      {
        err = "invalid spec_max: " + v;
        return false;
      }
    }
    else if (k == "spec_min_p")
    {
      if (!parse_f32_strict(v, out.spec_min_p, 0.0f, 1.0f))
      {
        err = "invalid spec_min_p: " + v;
        return false;
      }
    }
    else if (k == "spec_cum")
    {
      if (!parse_f32_strict(v, out.spec_cum, 0.0f, 1.0f))
      {
        err = "invalid spec_cum: " + v;
        return false;
      }
    }
    else if (k == "temperature" || k == "temp")
    {
      if (!parse_f32_strict(v, out.samp.temperature, 0.0f, 100.0f))
      {
        err = "invalid temperature: " + v;
        return false;
      }
    }
    else if (k == "top_p")
    {
      if (!parse_f32_strict(v, out.samp.top_p, 0.0f, 1.0f))
      {
        err = "invalid top_p: " + v;
        return false;
      }
    }
    else if (k == "top_k")
    {
      if (!parse_u32_strict(v, out.samp.top_k, 0u, 1000000u))
      {
        err = "invalid top_k: " + v;
        return false;
      }
    }
    else if (k == "min_p")
    {
      if (!parse_f32_strict(v, out.samp.min_p, 0.0f, 1.0f))
      {
        err = "invalid min_p: " + v;
        return false;
      }
    }
    else if (k == "seed")
    {
      if (!parse_u64_strict(v, out.samp.seed))
      {
        err = "invalid seed: " + v;
        return false;
      }
    }
    else if (k == "penalty_repeat" || k == "repeat_penalty")
    {
      if (!parse_f32_strict(v, out.samp.penalty_repeat, 0.0f, 10.0f))
      {
        err = "invalid penalty_repeat: " + v;
        return false;
      }
    }
    else if (k == "penalty_freq" || k == "frequency_penalty")
    {
      if (!parse_f32_strict(v, out.samp.penalty_freq, -10.0f, 10.0f))
      {
        err = "invalid penalty_freq: " + v;
        return false;
      }
    }
    else if (k == "penalty_present" || k == "presence_penalty")
    {
      if (!parse_f32_strict(v, out.samp.penalty_present, -10.0f, 10.0f))
      {
        err = "invalid penalty_present: " + v;
        return false;
      }
    }
    else if (k == "penalty_last_n" || k == "repeat_last_n")
    {
      if (!parse_i32_strict(v, out.samp.penalty_last_n, -1, 131072))
      {
        err = "invalid penalty_last_n: " + v;
        return false;
      }
    }
    else if (k == "logit_bias")
    {
      if (!parse_bias_list(v, out.logit_bias))
      {
        err = "invalid logit_bias: " + v;
        return false;
      }
    }
    else if (k == "starts")
    {
      if (!parse_seq_list(v, out.starts, GL_MAX_START_SEQS, GL_MAX_START_LEN))
      {
        err = "invalid starts: " + v;
        return false;
      }
    }
    else if (k == "stop_ids")
    {
      if (!parse_id_list(v, out.stop_ids, GL_MAX_STOP_IDS, true))
      {
        err = "invalid stop_ids: " + v;
        return false;
      }
    }
    else if (k == "think_soft")
    {
      if (!parse_u32_strict(v, out.think.soft, 0u, 1048576u))
      {
        err = "invalid think_soft: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_hard" || k == "think_budget")
    {
      if (!parse_u32_strict(v, out.think.hard, 0u, 1048576u))
      {
        err = "invalid " + k + ": " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_open")
    {
      if (!parse_i32_strict(v, out.think.open_id, -1, std::numeric_limits<int32_t>::max()))
      {
        err = "invalid think_open: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_end")
    {
      if (!parse_i32_strict(v, out.think.end_id, -1, std::numeric_limits<int32_t>::max()))
      {
        err = "invalid think_end: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_end_also")
    {
      if (!parse_i32_strict(v, out.think.end_also, -1, std::numeric_limits<int32_t>::max()))
      {
        err = "invalid think_end_also: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_stops" || k == "think_stop")
    {
      if (!parse_id_list(v, out.think.stop_ids, 1048576u, true))
      {
        err = "invalid " + k + ": " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_weak")
    {
      if (!parse_id_list(v, out.think.weak_ids, 1048576u, true))
      {
        err = "invalid think_weak: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_dig")
    {
      if (!parse_id_list(v, out.think.dig_ids, 1048576u, true))
      {
        err = "invalid think_dig: " + v;
        return false;
      }
      out.think.active = true;
    }
    else if (k == "think_after")
    {
      if (!parse_seq_list(v, out.think.after_seqs, GL_MAX_START_SEQS, GL_MAX_THINK_SEQ))
      {
        err = "invalid think_after: " + v;
        return false;
      }
      out.think.active = true;
    }
    /* Unknown future keys are silently ignored per Maya serve protocol contract. */
  }

  if (multi_mode && !saw_rid)
  {
    err = "multi mode GEN requires rid=<id>";
    return false;
  }

  const std::string &prompt_tok = toks.back();
  if (prompt_tok.find('=') != std::string::npos || !parse_id_list(prompt_tok, out.prompt, 1048576u, false))
  {
    err = "missing or malformed prompt token ids";
    return false;
  }
  return true;
}

std::string fmt_info_lines(const GlEngineStats &st, const char *version, const std::vector<int32_t> &eos)
{
  std::ostringstream os;
  os << "INFO engine=" << (version && *version ? version : "0.1.0")
     << " engine_kind=glimmer"
     << " backend=" << (st.backend[0] ? st.backend : "cuda")
     << " vocab=" << st.vocab
     << " max_context=" << st.max_context
     << " kv=" << (st.kv_name[0] ? st.kv_name : "q4_1")
     << " quant=" << (st.int4 ? "w4a4" : st.w4a8 ? "w4a8" : "w4a16")
     << " dflash=" << (st.has_drafter ? 1 : 0)
     << " spec=" << (st.has_drafter ? "dflash2" : "off")
     << " starts=1";
  if (!eos.empty())
  {
    os << " eos=";
    for (size_t i = 0; i < eos.size(); i++)
    {
      if (i)
        os << ',';
      os << eos[i];
    }
  }
  os << "\n";
  return os.str();
}

std::string fmt_vram_line(const GlEngineStats &st)
{
  /* Integer byte fields matching serve/gpu_map.py BYTES contract. */
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "VRAM dev=%d pci=%s total=%llu free=%llu weights=%llu kv=%llu drafter=%llu\n",
                st.device_id, st.pci[0] ? st.pci : "0000:00:00.0", (unsigned long long)st.vram_total,
                (unsigned long long)st.vram_free, (unsigned long long)st.weights_bytes, (unsigned long long)st.kv_bytes,
                (unsigned long long)st.drafter_bytes);
  return std::string(buf);
}

std::string fmt_ready_line(uint32_t max_context, uint32_t multi)
{
  std::ostringstream os;
  os << "READY " << max_context << " stop";
  if (multi > 1)
    os << " multi=" << multi;
  os << "\n";
  return os.str();
}

std::string fmt_pp_line(int64_t rid, bool multi, uint32_t read, uint32_t total, double prompt_ms, double tok_s,
                        uint32_t reused)
{
  char buf[256];
  if (multi)
    std::snprintf(buf, sizeof buf, "PP %lld %u %u %.2f %.1f %u\n", (long long)rid, read, total, prompt_ms, tok_s,
                  reused);
  else
    std::snprintf(buf, sizeof buf, "PP %u %u %.2f %.1f %u\n", read, total, prompt_ms, tok_s, reused);
  return std::string(buf);
}

std::string fmt_tok_line(int64_t rid, bool multi, int32_t tok)
{
  char buf[64];
  if (multi)
    std::snprintf(buf, sizeof buf, "T %lld %d\n", (long long)rid, tok);
  else
    std::snprintf(buf, sizeof buf, "T %d\n", tok);
  return std::string(buf);
}

std::string fmt_done_line(int64_t rid, bool multi, const DoneStats &d)
{
  char buf[320];
  const char *fin = (d.finish && d.finish[0]) ? d.finish : "stop";
  if (multi)
    std::snprintf(buf, sizeof buf, "DONE %lld %u %u %.2f %.2f %s %u %u %u %u %u\n", (long long)rid, d.generated,
                  d.prompt_tokens, d.prompt_ms, d.decode_ms, fin, d.drafts_accepted, d.drafts_offered, d.reused,
                  d.hits, d.lookups);
  else
    std::snprintf(buf, sizeof buf, "DONE %u %u %.2f %.2f %s %u %u %u %u %u\n", d.generated, d.prompt_tokens,
                  d.prompt_ms, d.decode_ms, fin, d.drafts_accepted, d.drafts_offered, d.reused, d.hits, d.lookups);
  return std::string(buf);
}

std::string fmt_err_line(int64_t rid, bool multi, const std::string &msg)
{
  const std::string clean = sanitize_single_line(msg);
  if (multi && rid > 0)
    return "ERR " + std::to_string(rid) + " " + clean + "\n";
  return "ERR " + clean + "\n";
}

std::string fmt_stat_line(double tok_s, double ms_tok, uint32_t active)
{
  char buf[128];
  std::snprintf(buf, sizeof buf, "STAT tok_s=%.1f ms_tok=%.2f active=%u\n", tok_s, ms_tok, active);
  return std::string(buf);
}

uint32_t draft_width_us_cpp(const GlDraftWidths *w, uint32_t rows)
{
  if (!w || !w->n || w->n > GL_DRAFT_WIDTHS_MAX || !rows)
    return 0u;
  for (uint32_t i = 0; i < w->n; i++)
    if (rows <= w->w[i].rows)
      return w->w[i].us;
  const uint32_t last_r = w->w[w->n - 1u].rows;
  const uint32_t last_us = w->w[w->n - 1u].us;
  if (!w->step || !w->step_us)
    return last_us;
  const uint32_t extra = (rows - last_r + w->step - 1u) / w->step;
  return last_us + extra * w->step_us;
}

uint32_t draft_width_budget_cpp(const GlDraftWidths *w, uint32_t n, uint32_t rows, const int *avail, const int *cap,
                                const float *conf, uint32_t stride, uint32_t budget)
{
  if (!w || !w->n || w->n > GL_DRAFT_WIDTHS_MAX || !n || !avail || !cap || !conf || !stride || !budget)
    return budget;
  const uint32_t max_add = std::min(budget, n * stride);
  std::vector<float> p(n, 1.0f);
  std::vector<int> used(n, 0);
  double best_rate = 0.0;
  uint32_t best_add = 0u;
  double exp_tok = (double)rows;
  const uint32_t base = w->base_us + n * w->lane_us;
  const uint32_t t0 = draft_width_us_cpp(w, rows) + base;
  if (t0 > 0)
    best_rate = exp_tok / (double)t0;

  for (uint32_t add = 1u; add <= max_add; add++)
  {
    int best_i = -1;
    double best_gain = -1.0;
    for (uint32_t i = 0; i < n; i++)
    {
      const int u = used[i];
      if (u >= avail[i] || u >= cap[i] || (uint32_t)u >= stride)
        continue;
      const float c = conf[(size_t)i * stride + (size_t)u];
      if (!std::isfinite(c) || c < 0.0f || c > 1.0f)
        return 0u; /* fail closed on corrupted/NaN confidence */
      const double g = (double)p[i] * (double)c;
      if (g > best_gain)
      {
        best_gain = g;
        best_i = (int)i;
      }
    }
    if (best_i < 0)
      break;
    const float c = conf[(size_t)best_i * stride + (size_t)used[best_i]];
    p[best_i] *= c;
    used[best_i]++;
    exp_tok += (double)p[best_i];
    const uint32_t t = draft_width_us_cpp(w, rows + add) + base;
    if (t == 0)
      continue;
    const double rate = exp_tok / (double)t;
    if (rate > best_rate)
    {
      best_rate = rate;
      best_add = add;
    }
  }
  return best_add;
}

} // namespace glimmer
