/* SPDX-License-Identifier: MIT */
#include "glimmer_serve.h"
#include "glimmer_sched.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace glimmer
{

namespace
{

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point a, Clock::time_point b)
{
  return std::chrono::duration<double, std::milli>(b - a).count();
}

bool write_stdout(const std::string &s)
{
  if (s.empty())
    return true;
  if (std::fwrite(s.data(), 1, s.size(), stdout) != s.size() || std::fflush(stdout) != 0)
    return false;
  return true;
}

/* Host-side exact sampler matching ops_sample (HF order: temperature -> top_k -> min_p -> top_p -> inverse CDF)
   used ONLY when host-side modifiers (penalties, logit_bias, starts, or thinking budget) are active. */
int32_t host_sample_logits(std::vector<float> &logits, const GlSampling &samp, uint64_t pos_key,
                           const std::vector<int32_t> &history, const std::vector<GlBiasEntry> &bias,
                           const std::vector<int32_t> *allowed, const std::vector<int32_t> *banned)
{
  const uint32_t V = (uint32_t)logits.size();
  if (!V)
    return 0;

  /* 1. Penalties over last penalty_last_n tokens */
  const bool has_pen = (samp.penalty_repeat != 1.0f && samp.penalty_repeat > 0.0f) || samp.penalty_freq != 0.0f ||
                       samp.penalty_present != 0.0f;
  if (has_pen && !history.empty() && samp.penalty_last_n != 0)
  {
    const size_t n_hist = history.size();
    const size_t start = (samp.penalty_last_n < 0 || (size_t)samp.penalty_last_n >= n_hist)
                             ? 0
                             : (n_hist - (size_t)samp.penalty_last_n);
    std::unordered_map<int32_t, int32_t> counts;
    counts.reserve(n_hist - start);
    for (size_t i = start; i < n_hist; i++)
    {
      const int32_t id = history[i];
      if (id >= 0 && (uint32_t)id < V)
        counts[id]++;
    }
    for (const auto &kv : counts)
    {
      float &x = logits[(size_t)kv.first];
      if (!std::isfinite(x))
        continue;
      if (samp.penalty_repeat != 1.0f && samp.penalty_repeat > 0.0f)
      {
        const double scaled = (x > 0.0f) ? ((double)x / (double)samp.penalty_repeat)
                                         : ((double)x * (double)samp.penalty_repeat);
        const float lim = std::numeric_limits<float>::max();
        x = scaled > (double)lim ? lim : scaled < -(double)lim ? -lim : (float)scaled;
      }
      x -= (float)kv.second * samp.penalty_freq + samp.penalty_present;
    }
  }

  /* 2. Logit bias */
  for (const auto &b : bias)
    if (b.id >= 0 && (uint32_t)b.id < V)
      logits[(size_t)b.id] += b.bias;

  /* 3. Allow / ban masks */
  if (allowed && !allowed->empty())
  {
    std::vector<uint8_t> keep(V, 0);
    for (int32_t id : *allowed)
      if (id >= 0 && (uint32_t)id < V)
        keep[(size_t)id] = 1;
    for (uint32_t i = 0; i < V; i++)
      if (!keep[i])
        logits[i] = -std::numeric_limits<float>::infinity();
  }
  if (banned && !banned->empty())
  {
    for (int32_t id : *banned)
      if (id >= 0 && (uint32_t)id < V)
        logits[(size_t)id] = -std::numeric_limits<float>::infinity();
  }

  /* 4. Greedy or deterministic inverse-CDF draw */
  float max_v = -std::numeric_limits<float>::infinity();
  int32_t best_id = -1;
  for (uint32_t i = 0; i < V; i++)
  {
    if (std::isnan(logits[i]))
      return -1;
    if (logits[i] > max_v)
    {
      max_v = logits[i];
      best_id = (int32_t)i;
    }
  }
  if (best_id < 0 || !std::isfinite(max_v))
    return -1;
  if (samp.temperature <= 0.0f)
    return best_id;

  const float inv_t = 1.0f / samp.temperature;
  struct Pair
  {
    float p;
    int32_t id;
  };
  std::vector<Pair> cands;
  cands.reserve(256);
  const float min_cut = (samp.min_p > 0.0f) ? samp.min_p : 0.0f;
  for (uint32_t i = 0; i < V; i++)
  {
    if (!std::isfinite(logits[i]))
      continue;
    const float p = std::exp((logits[i] - max_v) * inv_t);
    if (p >= min_cut && p > 0.0f)
      cands.push_back({p, (int32_t)i});
  }
  if (cands.empty())
    return best_id;

  std::sort(cands.begin(), cands.end(), [](const Pair &a, const Pair &b) {
    return a.p != b.p ? a.p > b.p : a.id < b.id;
  });
  if (samp.top_k > 0 && samp.top_k < cands.size())
  {
    const float kth = cands[samp.top_k - 1u].p;
    size_t keep = samp.top_k;
    while (keep < cands.size() && cands[keep].p == kth)
      keep++;
    cands.resize(keep);
  }
  if (samp.top_p > 0.0f && samp.top_p < 1.0f && cands.size() > 1)
  {
    double tot = 0.0;
    for (const auto &c : cands)
      tot += (double)c.p;
    const double lim = (double)samp.top_p * tot;
    double run = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); keep++)
    {
      run += (double)cands[keep].p;
      if (run >= lim)
      {
        const float tau = cands[keep].p;
        keep++;
        while (keep < cands.size() && cands[keep].p == tau)
          keep++;
        break;
      }
    }
    if (keep > 0 && keep < cands.size())
      cands.resize(keep);
  }
  std::sort(cands.begin(), cands.end(), [](const Pair &a, const Pair &b) { return a.id < b.id; });
  double sum = 0.0;
  for (const auto &c : cands)
    sum += (double)c.p;
  const double target = (double)gl_draw_uniform(samp.seed, pos_key) * sum;
  double acc = 0.0;
  for (const auto &c : cands)
  {
    acc += (double)c.p;
    if (acc > target)
      return c.id;
  }
  return cands.back().id;
}

/* Thinking budget + forced starts controller per active lane */
struct LaneModifiers
{
  bool has_pen = false;
  bool has_bias = false;
  bool has_starts = false;
  std::vector<std::vector<int32_t>> active_starts;
  size_t start_pos = 0;

  ThinkBudgetSpec think;
  bool in_think = false;
  bool think_done = false;
  bool force_end = false;
  uint32_t think_toks = 0;
  int32_t think_prev = -1;
  std::vector<int32_t> sorted_stops;
  std::vector<int32_t> sorted_weak;
  std::vector<int32_t> sorted_dig;
  bool forcing_after = false;
  std::vector<std::vector<int32_t>> after_active;
  size_t after_pos = 0;

  static bool has_id(const std::vector<int32_t> &sorted, int32_t id)
  {
    return !sorted.empty() && std::binary_search(sorted.begin(), sorted.end(), id);
  }

  void init(const GenRequest &req)
  {
    has_pen = (req.samp.penalty_repeat != 1.0f && req.samp.penalty_repeat > 0.0f) || req.samp.penalty_freq != 0.0f ||
              req.samp.penalty_present != 0.0f;
    has_bias = !req.logit_bias.empty();
    active_starts = req.starts;
    has_starts = !active_starts.empty();
    start_pos = 0;
    think = req.think;
    in_think = think.active && think.open_id < 0;
    think_done = false;
    force_end = false;
    think_toks = 0;
    think_prev = -1;
    sorted_stops = think.stop_ids;
    sorted_weak = think.weak_ids;
    sorted_dig = think.dig_ids;
    std::sort(sorted_stops.begin(), sorted_stops.end());
    std::sort(sorted_weak.begin(), sorted_weak.end());
    std::sort(sorted_dig.begin(), sorted_dig.end());
    forcing_after = false;
    after_active.clear();
    after_pos = 0;
    /* Check if prompt already ended with think_open (e.g. prefill opened thinking). */
    if (think.active && think.open_id >= 0 && !req.prompt.empty() && req.prompt.back() == think.open_id)
      in_think = true;
  }

  bool needs_host() const
  {
    return has_pen || has_bias || has_starts || forcing_after ||
           (think.active && !think_done && in_think &&
            (force_end || (think.hard > 0 && think_toks >= think.hard)));
  }

  /* Compute allowed / banned sets for the next token. */
  void next_constraints(std::vector<int32_t> &allowed, std::vector<int32_t> &banned) const
  {
    allowed.clear();
    banned.clear();
    if (has_starts && !active_starts.empty())
    {
      for (const auto &seq : active_starts)
        if (start_pos < seq.size())
          allowed.push_back(seq[start_pos]);
      return;
    }
    if (forcing_after && !after_active.empty())
    {
      for (const auto &seq : after_active)
        if (after_pos < seq.size())
          allowed.push_back(seq[after_pos]);
      return;
    }
    if (think.active && !think_done && in_think)
    {
      if ((force_end || (think.hard > 0 && think_toks >= think.hard)) && think.end_id >= 0)
      {
        allowed.push_back(think.end_id);
        if (think.end_also >= 0)
          allowed.push_back(think.end_also);
      }
    }
  }

  void observe(int32_t tok)
  {
    if (has_starts)
    {
      std::vector<std::vector<int32_t>> next;
      for (const auto &seq : active_starts)
        if (start_pos < seq.size() && seq[start_pos] == tok && start_pos + 1 < seq.size())
          next.push_back(seq);
      active_starts = std::move(next);
      start_pos++;
      if (active_starts.empty())
        has_starts = false;
    }
    if (forcing_after)
    {
      std::vector<std::vector<int32_t>> next;
      for (const auto &seq : after_active)
        if (after_pos < seq.size() && seq[after_pos] == tok && after_pos + 1 < seq.size())
          next.push_back(seq);
      after_active = std::move(next);
      after_pos++;
      if (after_active.empty())
        forcing_after = false;
    }
    if (think.active && !think_done)
    {
      if (!in_think && think.open_id >= 0 && tok == think.open_id)
      {
        in_think = true;
        think_prev = -1;
      }
      else if (in_think)
      {
        if ((think.end_id >= 0 && tok == think.end_id) || (think.end_also >= 0 && tok == think.end_also))
        {
          in_think = false;
          think_done = true;
          force_end = false;
          if (!think.after_seqs.empty())
          {
            forcing_after = true;
            after_active = think.after_seqs;
            after_pos = 0;
          }
        }
        else
        {
          think_toks++;
          if (think.soft > 0 && think_toks >= think.soft && think.end_id >= 0)
          {
            if (has_id(sorted_stops, tok) || (has_id(sorted_weak, tok) && !has_id(sorted_dig, think_prev)))
              force_end = true;
          }
          think_prev = tok;
        }
      }
    }
  }
};

/* Simple in-memory LRU KV prefix cache storing full serialized sequence state (Global KV + SWA rings). */
struct PrefixSlot
{
  std::vector<int32_t> tokens;
  std::vector<uint8_t> state;
  uint64_t last_use = 0;
};

struct PrefixCache
{
  bool enabled = true;
  uint32_t max_slots = 4;
  uint64_t max_bytes = 4ull << 30;
  uint64_t total_bytes = 0;
  uint64_t clock = 0;
  std::vector<PrefixSlot> slots;

  int find_best(const std::vector<int32_t> &prompt, uint32_t &matched_out) const
  {
    matched_out = 0;
    if (!enabled || prompt.size() < 2)
      return -1;
    int best = -1;
    for (size_t i = 0; i < slots.size(); i++)
    {
      const auto &st = slots[i].tokens;
      if (st.empty() || st.size() >= prompt.size())
        continue;
      /* Require exact prefix match (strictly shorter than prompt so we always feed >= 1 fresh token for logits). */
      if (std::equal(st.begin(), st.end(), prompt.begin()) && st.size() > matched_out)
      {
        matched_out = (uint32_t)st.size();
        best = (int)i;
      }
    }
    return best;
  }

  void evict_one()
  {
    if (slots.empty())
      return;
    size_t victim = 0;
    for (size_t i = 1; i < slots.size(); i++)
      if (slots[i].last_use < slots[victim].last_use)
        victim = i;
    total_bytes -= (uint64_t)slots[victim].state.size();
    slots.erase(slots.begin() + (ptrdiff_t)victim);
  }

  void save(const GlSeq *seq, const std::vector<int32_t> &tokens)
  {
    if (!enabled || tokens.size() < 16)
      return;
    const uint64_t nb = gl_seq_state_bytes(seq);
    if (!nb || nb > (2ull << 30) || (max_bytes && nb > max_bytes))
      return;
    std::vector<uint8_t> buf;
    try
    {
      buf.resize((size_t)nb);
    }
    catch (const std::bad_alloc &)
    {
      return;
    }
    char err[GL_ERR_CAP] = "";
    if (!gl_seq_save_mem(seq, buf.data(), nb, err))
      return;
    /* Replace identical prefix */
    for (auto &sl : slots)
    {
      if (sl.tokens == tokens)
      {
        total_bytes -= (uint64_t)sl.state.size();
        sl.state = std::move(buf);
        total_bytes += (uint64_t)sl.state.size();
        sl.last_use = ++clock;
        while (max_bytes && total_bytes > max_bytes && slots.size() > 1)
          evict_one();
        return;
      }
    }
    while ((!slots.empty() && slots.size() >= max_slots) ||
           (max_bytes && !slots.empty() && total_bytes + nb > max_bytes))
      evict_one();
    try
    {
      slots.push_back({tokens, std::move(buf), ++clock});
      total_bytes += nb;
    }
    catch (const std::bad_alloc &)
    {
    }
  }
};

struct InCmd
{
  enum Kind
  {
    GEN,
    STOP_ALL,
    STOP_RID,
    QUIT
  } kind = QUIT;
  int64_t rid = 0;
  std::string raw;
};

struct InputQueue : std::enable_shared_from_this<InputQueue>
{
  std::mutex mu;
  std::condition_variable cv;
  std::deque<InCmd> gens;
  std::unordered_set<int64_t> cancel_rids;
  bool stop_all = false;  /* a STOP came: every lane, and the first stop_gens of gens */
  bool wrap_all = false;  /* WRAP came: active thinking lanes close reasoning at next token */
  size_t stop_gens = 0;
  std::atomic<bool> quit_now{false}; /* explicit QUIT command: cancel work and exit immediately */
  std::atomic<bool> eof{false};      /* stdin EOF: drain queued/active work cleanly before exit */
  std::thread reader;

  void start()
  {
    auto self = shared_from_this();
    reader = std::thread([self]() {
      std::string line;
      while (std::getline(std::cin, line))
      {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
          line.pop_back();
        if (line.empty())
          continue;
        std::lock_guard<std::mutex> lk(self->mu);
        if (line == "QUIT")
        {
          self->quit_now.store(true);
          self->cv.notify_all();
          return;
        }
        if (line == "WRAP")
        {
          self->wrap_all = true;
          self->cv.notify_all();
          continue;
        }
        if (line == "STOP")
        {
          self->stop_every();
          self->cv.notify_all();
          continue;
        }
        if (line.rfind("STOP ", 0) == 0)
        {
          const std::string arg = line.substr(5);
          if (!arg.empty() && !std::isspace((unsigned char)arg[0]) && arg[0] != '+' && arg[0] != '-' &&
              arg.find('\0') == std::string::npos)
          {
            char *end = nullptr;
            errno = 0;
            long long rid = std::strtoll(arg.c_str(), &end, 10);
            if (errno == 0 && end && (size_t)(end - arg.c_str()) == arg.size() && rid > 0)
              self->cancel_rids.insert((int64_t)rid);
          }
          self->cv.notify_all();
          continue;
        }
        self->gens.push_back({InCmd::GEN, 0, std::move(line)});
        /* Always notify on push so partial buffered lines never leave a queued GEN stalled. */
        self->cv.notify_all();
      }
      std::lock_guard<std::mutex> lk(self->mu);
      self->eof.store(true);
      self->cv.notify_all();
    });
  }

  void stop_every() /* mu held */
  {
    stop_all = true;
    stop_gens = gens.size();
    cancel_rids.clear();
  }

  void finish(bool broken_stdout)
  {
    if (!reader.joinable())
      return;
    /* If stdout broke while stdin is still open, reader may be blocked in getline(cin): detach so exit does not hang. */
    if (broken_stdout && !eof.load() && !quit_now.load())
      reader.detach();
    else
      reader.join();
  }

  bool is_cancelled(int64_t rid)
  {
    std::lock_guard<std::mutex> lk(mu);
    return cancel_rids.count(rid) > 0;
  }

  void clear_cancel(int64_t rid)
  {
    std::lock_guard<std::mutex> lk(mu);
    cancel_rids.erase(rid);
  }
};

/* a request without a lane: the pool or the lanes are full, or its lane gave its pages back */
struct Waiting
{
  GenRequest req;
  std::optional<Clock::time_point> t0; /* its first admission: one sent back keeps its clock */
};

/* a prompt's piece while other lanes answer: they wait for no more than this between two rounds */
constexpr uint32_t kInterleaveTokens = 2048;

struct ActiveLane
{
  GenRequest req;
  GlSeq *seq = nullptr;
  LaneModifiers mod;
  std::vector<int32_t> history;
  uint32_t prompt_done = 0;
  uint32_t reused = 0;
  uint32_t generated = 0;
  uint32_t drafts_accepted = 0;
  uint32_t drafts_offered = 0;
  int32_t pending_tok = -1;
  bool prefilling = true;
  uint64_t age = 0;
  bool seeded = false;
  Clock::time_point t_prompt_start;
  double prompt_ms = 0.0;
  Clock::time_point t_decode_start;
  bool decode_started = false;
};

bool is_stop_tok(int32_t tok, const std::vector<int32_t> &base_eos, const std::vector<int32_t> &req_stops)
{
  for (int32_t e : base_eos)
    if (tok == e)
      return true;
  for (int32_t s : req_stops)
    if (tok == s)
      return true;
  return false;
}

} // namespace

int run_serve(GlEngine *eng, const CliArgs &args)
{
  GlEngineStats st = {};
  gl_engine_stats(eng, &st);

  std::vector<int32_t> eos = args.eos_override;
  if (eos.empty())
  {
    for (uint32_t i = 0; i < st.n_eos; i++)
      eos.push_back(st.eos_ids[i]);
  }
  const uint32_t eff_ctx = args.max_context < st.max_context ? args.max_context : st.max_context;
  const uint32_t raw_chunk = args.prefill_chunk ? args.prefill_chunk : 2048u;
  const uint32_t prefill_chunk = std::min(raw_chunk, eff_ctx);
  const uint32_t max_lanes = st.round_tokens ? std::min(args.parallel, st.round_tokens) : args.parallel;
  const bool multi = max_lanes > 1;

  if (args.draft_widths && st.draft_widths.n == 0)
  {
    std::fprintf(stderr, "maya-glimmer: --draft-widths: no measured verify curve for this GPU/settings\n");
    return 1;
  }

  bool stdout_ok = true;
  auto emit_out = [&](const std::string &s) {
    if (stdout_ok && !write_stdout(s))
      stdout_ok = false;
  };

  emit_out(fmt_info_lines(st, GLIMMER_VERSION, eos));
  emit_out(fmt_vram_line(st));
  emit_out(fmt_ready_line(eff_ctx, max_lanes));
  if (!stdout_ok)
    return 0;

  auto iq = std::make_shared<InputQueue>();
  iq->start();

  PrefixCache pcache;
  pcache.enabled = !args.no_slots;
  pcache.max_slots = std::max<uint32_t>(4u, max_lanes * 2u);

  std::vector<std::unique_ptr<ActiveLane>> lanes;
  std::deque<Waiting> waiting;
  uint32_t wait_streak = 0;
  uint64_t admitted = 0;
  bool last_read = false; /* the last step read a prompt: answers go next */
  std::vector<float> host_logits(st.vocab);
  std::vector<int32_t> allowed, banned;

  const auto finish_lane = [&](size_t idx, const char *reason) {
    ActiveLane &L = *lanes[idx];
    DoneStats d;
    d.generated = L.generated;
    d.prompt_tokens = (uint32_t)L.req.prompt.size();
    d.prompt_ms = L.prompt_ms;
    d.decode_ms = L.decode_started ? elapsed_ms(L.t_decode_start, Clock::now()) : 0.0;
    d.finish = reason;
    d.drafts_accepted = L.drafts_accepted;
    d.drafts_offered = L.drafts_offered;
    d.reused = L.reused;
    emit_out(fmt_done_line(L.req.rid, multi, d));
    iq->clear_cancel(L.req.rid);
    if (L.seq)
      gl_seq_destroy(L.seq);
    lanes.erase(lanes.begin() + (ptrdiff_t)idx);
  };

  const auto fail_lane = [&](size_t idx, const std::string &msg) {
    ActiveLane &L = *lanes[idx];
    emit_out(fmt_err_line(L.req.rid, multi, msg));
    iq->clear_cancel(L.req.rid);
    if (L.seq)
      gl_seq_destroy(L.seq);
    lanes.erase(lanes.begin() + (ptrdiff_t)idx);
  };

  const auto cancel_waiting = [&](const GenRequest &req) {
    DoneStats d;
    d.prompt_tokens = (uint32_t)req.prompt.size();
    d.finish = "cancel";
    emit_out(fmt_done_line(req.rid, multi, d));
    iq->clear_cancel(req.rid);
  };

  const auto kv_plan = [&]() {
    KvPlan p{st.kv_pages, st.kv_page_tokens, {}};
    for (const auto &L : lanes)
      p.lanes.push_back({L->prefilling, (uint32_t)gl_seq_position(L->seq), (uint32_t)L->req.prompt.size(),
                         gl_seq_pages(L->seq), L->age});
    return p;
  };

  /* a lane's pages back to the pool: a reading one waits again, first in line, what it read kept for its return */
  const auto give_back = [&](size_t idx) {
    ActiveLane &L = *lanes[idx];
    char note[96];
    std::snprintf(note, sizeof note, "NOTE kv-pool: %s rid=%lld (%u pages freed)\n",
                  L.prefilling ? "back in line" : "refused", (long long)L.req.rid, gl_seq_pages(L.seq));
    emit_out(note);
    if (L.prefilling)
    {
      if (pcache.enabled && !L.req.cold)
        pcache.save(L.seq, {L.req.prompt.begin(), L.req.prompt.begin() + (ptrdiff_t)L.prompt_done});
      waiting.push_front({std::move(L.req), L.t_prompt_start});
    }
    else
    {
      emit_out(fmt_err_line(L.req.rid, multi, "KV cache pool full"));
      iq->clear_cancel(L.req.rid);
    }
    gl_seq_destroy(L.seq);
    lanes.erase(lanes.begin() + (ptrdiff_t)idx);
  };

  /* committed_pos is the sequence KV position after committing this token's anchor/draft (before rollback). */
  auto emit_and_check = [&](ActiveLane &L, int32_t tok, uint32_t committed_pos, bool &done_out, const char *&reason_out) {
    done_out = false;
    L.generated++;
    L.history.push_back(tok);
    L.mod.observe(tok);
    emit_out(fmt_tok_line(L.req.rid, multi, tok));
    if (is_stop_tok(tok, eos, L.req.stop_ids))
    {
      done_out = true;
      reason_out = "stop";
      return;
    }
    if (L.generated >= L.req.max_new || committed_pos + 1u >= eff_ctx)
    {
      done_out = true;
      reason_out = "length";
      return;
    }
    L.pending_tok = tok;
  };

  while (stdout_ok)
  {
    std::deque<InCmd> cmds;
    bool stop = false;
    bool wrap = false;
    bool quit_now = false;
    bool eof_done = false;
    size_t stop_gens = 0;
    {
      std::unique_lock<std::mutex> lk(iq->mu);
      if (lanes.empty() && waiting.empty())
      {
        /* Prune any stale cancel_rids from already-finished/unknown requests once idle. */
        if (iq->gens.empty())
          iq->cancel_rids.clear();
        iq->cv.wait(lk, [&]() {
          return !iq->gens.empty() || iq->quit_now.load() || iq->eof.load() || iq->stop_all || iq->wrap_all;
        });
      }
      if (iq->quit_now.load())
      {
        quit_now = true;
      }
      else if (iq->eof.load() && iq->gens.empty() && lanes.empty() && waiting.empty())
      {
        eof_done = true;
      }
      else
      {
        cmds.swap(iq->gens);
        std::swap(stop, iq->stop_all);
        std::swap(wrap, iq->wrap_all);
        std::swap(stop_gens, iq->stop_gens);
      }
    }

    if (quit_now)
    {
      while (!lanes.empty())
        finish_lane(lanes.size() - 1, "cancel");
      for (const Waiting &w : waiting)
        cancel_waiting(w.req);
      waiting.clear();
      break;
    }
    if (eof_done)
      break;

    if (wrap)
    {
      for (auto &L : lanes)
        if (L->mod.think.active && !L->mod.think_done && L->mod.in_think && L->mod.think.end_id >= 0)
          L->mod.force_end = true;
    }

    if (stop)
    {
      while (!lanes.empty())
        finish_lane(lanes.size() - 1, "cancel");
      for (const Waiting &w : waiting)
        cancel_waiting(w.req);
      waiting.clear();
    }

    /* Requests that can run join the line */
    for (size_t c = 0; c < cmds.size(); c++)
    {
      const InCmd &cmd = cmds[c];
      GenRequest req;
      std::string perr;
      if (!parse_gen_line(cmd.raw, multi, req, perr))
      {
        emit_out(fmt_err_line(req.rid, multi, perr));
        continue;
      }
      if (req.prompt.size() >= eff_ctx)
      {
        emit_out(fmt_err_line(req.rid, multi, "prompt length exceeds max_context"));
        continue;
      }
      auto tok_ok = [&](int32_t t) { return t >= 0 && (uint32_t)t < st.vocab; };
      bool bad_tok = false;
      for (int32_t t : req.prompt)
        if (!tok_ok(t))
          bad_tok = true;
      for (const auto &seq : req.starts)
        for (int32_t t : seq)
          if (!tok_ok(t))
            bad_tok = true;
      if (req.think.open_id >= 0 && !tok_ok(req.think.open_id))
        bad_tok = true;
      if (req.think.end_id >= 0 && !tok_ok(req.think.end_id))
        bad_tok = true;
      if (req.think.end_also >= 0 && !tok_ok(req.think.end_also))
        bad_tok = true;
      for (const auto &seq : req.think.after_seqs)
        for (int32_t t : seq)
          if (!tok_ok(t))
            bad_tok = true;
      if (bad_tok)
      {
        emit_out(fmt_err_line(req.rid, multi, "token id out of vocabulary"));
        continue;
      }

      if (!kv_prompt_fits_pool(kv_plan(), (uint32_t)req.prompt.size()))
      {
        emit_out(fmt_err_line(req.rid, multi, "prompt length exceeds the KV cache pool (--kv-tokens)"));
        continue;
      }
      if (stop && c < stop_gens)
      {
        cancel_waiting(req);
        continue;
      }
      waiting.push_back({std::move(req), std::nullopt});
    }

    for (size_t i = waiting.size(); i-- > 0;)
      if (iq->is_cancelled(waiting[i].req.rid))
      {
        cancel_waiting(waiting[i].req);
        waiting.erase(waiting.begin() + (ptrdiff_t)i);
      }

    /* Admit up to max_lanes, as the pool has room for their prompts */
    while (lanes.size() < max_lanes && !waiting.empty())
    {
      std::vector<uint32_t> prompts;
      for (const Waiting &w : waiting)
        prompts.push_back((uint32_t)w.req.prompt.size());
      const int pick = kv_pick_waiting(kv_plan(), prompts, wait_streak);
      if (pick < 0)
        break;
      Waiting w = std::move(waiting[(size_t)pick]);
      waiting.erase(waiting.begin() + pick);
      GenRequest &req = w.req;

      char err[GL_ERR_CAP] = "";
      GlSeq *seq = gl_seq_create(eng, err);
      if (!seq)
      {
        emit_out(fmt_err_line(req.rid, multi, err[0] ? err : "failed to allocate sequence"));
        iq->clear_cancel(req.rid);
        continue;
      }

      auto lane = std::make_unique<ActiveLane>();
      lane->req = std::move(req);
      lane->seq = seq;
      lane->mod.init(lane->req);
      lane->history = lane->req.prompt;
      lane->t_prompt_start = w.t0.value_or(Clock::now());
      lane->age = ++admitted;

      /* Prefix cache lookup */
      if (!lane->req.cold && pcache.enabled)
      {
        uint32_t matched = 0;
        const int slot_i = pcache.find_best(lane->req.prompt, matched);
        if (slot_i >= 0 && matched > 0)
        {
          char lerr[GL_ERR_CAP] = "";
          if (gl_seq_load_mem(lane->seq, pcache.slots[(size_t)slot_i].state.data(),
                              pcache.slots[(size_t)slot_i].state.size(), lerr))
          {
            pcache.slots[(size_t)slot_i].last_use = ++pcache.clock;
            lane->prompt_done = matched;
            lane->reused = matched;
          }
        }
      }
      lanes.push_back(std::move(lane));
    }

    /* Check cancellations before stepping, then pages for the step */
    for (size_t i = lanes.size(); i-- > 0;)
    {
      if (iq->is_cancelled(lanes[i]->req.rid))
        finish_lane(i, "cancel");
    }
    for (int v; (v = kv_pick_victim(kv_plan())) >= 0;)
      give_back((size_t)v);
    if (lanes.empty())
      continue;

    /* Answering lanes first: a round's lanes are [0, n_dec) */
    std::stable_partition(lanes.begin(), lanes.end(), [](const auto &L) { return !L->prefilling; });
    const KvPlan plan = kv_plan();
    const uint32_t n_dec = plan.answering();

    /* 1. Batched multi-lane prefill: pack prefilling lanes into one gl_engine_step_runs up to prefill_chunk tokens
       so concurrent arrivals prefill together while keeping chunks bounded for responsive STOP and PP progress. */
    struct PfItem
    {
      size_t lane_idx;
      uint32_t take;
      uint32_t off;
      int32_t pos0;
      bool is_last;
    };
    std::vector<PfItem> pf_items;
    std::vector<GlSeq *> pf_seqs;
    std::vector<uint32_t> pf_lens;
    std::vector<int32_t> pf_toks;
    uint32_t pf_tok_budget = !n_dec ? prefill_chunk : last_read ? 0u : std::min(prefill_chunk, kInterleaveTokens);
    uint32_t pf_pages = 0;
    uint32_t pf_fin_budget = st.round_tokens ? st.round_tokens : 1u;

    for (size_t i = 0; i < lanes.size() && pf_tok_budget > 0 && pf_items.size() < GL_MAX_LANES; i++)
    {
      ActiveLane &L = *lanes[i];
      if (!L.prefilling)
        continue;
      const uint32_t total = (uint32_t)L.req.prompt.size();
      const uint32_t rem = total - L.prompt_done;
      if (rem == 0)
        continue;
      uint32_t take = kv_piece(plan, plan.lanes[i], std::min(rem, pf_tok_budget), pf_pages);
      if (take == 0)
        continue;
      bool is_last = (L.prompt_done + take == total);
      if (is_last && pf_fin_budget == 0)
      {
        if (take <= 1u)
          continue;
        take--;
        is_last = false;
      }
      const uint32_t off = (uint32_t)pf_toks.size();
      gl_seq_prompt(L.seq, total);
      pf_items.push_back({i, take, off, gl_seq_position(L.seq), is_last});
      pf_seqs.push_back(L.seq);
      pf_lens.push_back(take);
      pf_toks.insert(pf_toks.end(), L.req.prompt.begin() + (ptrdiff_t)L.prompt_done,
                     L.req.prompt.begin() + (ptrdiff_t)(L.prompt_done + take));
      pf_tok_budget -= take;
      pf_pages += kv_need(plan, plan.lanes[i], take);
      if (is_last)
        pf_fin_budget--;
    }

    last_read = !pf_items.empty();
    if (last_read)
    {
      char err[GL_ERR_CAP] = "";
      bool step_ok = gl_engine_step_runs(eng, pf_seqs.data(), pf_lens.data(), (uint32_t)pf_seqs.size(),
                                         pf_toks.data(), err);
      std::vector<std::pair<size_t, std::string>> solo_failed;
      if (!step_ok && pf_items.size() > 1)
      {
        /* Retry lanes individually so a single lane's pre-launch validation error never kills healthy siblings;
           if a post-launch GPU failure marked all sequences broken, every solo retry fails cleanly. */
        const std::string batch_err = err[0] ? err : "prefill failed";
        for (size_t b = 0; b < pf_items.size(); b++)
        {
          char rerr[GL_ERR_CAP] = "";
          if (gl_engine_step_runs(eng, &pf_seqs[b], &pf_lens[b], 1u, pf_toks.data() + pf_items[b].off, rerr))
          {
            PfItem winner = pf_items[b];
            winner.off = 0u;
            pf_items.assign(1, winner);
            step_ok = true;
            break;
          }
          solo_failed.push_back({pf_items[b].lane_idx, rerr[0] ? std::string(rerr) : batch_err});
        }
        if (!step_ok)
        {
          std::sort(solo_failed.begin(), solo_failed.end(),
                    [](const auto &a, const auto &b) { return a.first > b.first; });
          for (const auto &sf : solo_failed)
            fail_lane(sf.first, sf.second);
          continue;
        }
      }
      if (!step_ok)
      {
        fail_lane(pf_items[0].lane_idx, err[0] ? err : "prefill failed");
        continue;
      }

      const auto t_pf_done = Clock::now();
      std::vector<int32_t> pf_picked(pf_items.size(), -1);
      std::vector<bool> pf_failed(pf_items.size(), false);
      std::vector<std::string> pf_err(pf_items.size());

      /* Sample final rows BEFORE DFlash-2 seeding (seeding reuses engine scratch buffers). */
      for (size_t b = 0; b < pf_items.size(); b++)
      {
        const PfItem &it = pf_items[b];
        ActiveLane &L = *lanes[it.lane_idx];
        L.prompt_done += it.take;
        const uint32_t total = (uint32_t)L.req.prompt.size();
        const double pms = elapsed_ms(L.t_prompt_start, t_pf_done);
        const uint32_t fresh = L.prompt_done - L.reused;
        const double ptps = pms > 0.0 ? (1000.0 * (double)fresh / pms) : 0.0;
        emit_out(fmt_pp_line(L.req.rid, multi, L.prompt_done, total, pms, ptps, L.reused));
        if (!it.is_last)
          continue;

        L.prompt_ms = pms;
        L.prefilling = false;
        L.t_decode_start = t_pf_done;
        L.decode_started = true;

        const uint32_t last_row = it.off + it.take - 1u;
        int32_t tok = -1;
        char serr[GL_ERR_CAP] = "";
        if (L.mod.needs_host())
        {
          if (!gl_engine_logits(eng, last_row, host_logits.data(), serr))
          {
            pf_failed[b] = true;
            pf_err[b] = serr[0] ? serr : "logits read failed";
            continue;
          }
          L.mod.next_constraints(allowed, banned);
          tok = host_sample_logits(host_logits, L.req.samp, (uint64_t)total, L.history, L.req.logit_bias,
                                   allowed.empty() ? nullptr : &allowed, banned.empty() ? nullptr : &banned);
        }
        else
        {
          if (!gl_engine_sample_batch(eng, last_row, 1u, &L.req.samp, (uint64_t)total, &tok, serr))
          {
            pf_failed[b] = true;
            pf_err[b] = serr[0] ? serr : "sampling failed";
            continue;
          }
        }
        if (tok < 0)
        {
          pf_failed[b] = true;
          pf_err[b] = "NaN in logits";
          continue;
        }
        pf_picked[b] = tok;
      }

      /* Batched DFlash-2 tail seeding across all prefilled chunks overlapping each lane's seed_window. */
      if (st.has_drafter && !args.draft_off && st.seed_window > 0)
      {
        std::vector<GlSeq *> s_seqs;
        std::vector<int32_t> s_from, s_to;
        std::vector<size_t> s_lanes;
        for (size_t b = 0; b < pf_items.size(); b++)
        {
          if (pf_failed[b])
            continue;
          const PfItem &it = pf_items[b];
          ActiveLane &L = *lanes[it.lane_idx];
          if (!L.req.spec)
            continue;
          const uint32_t total = (uint32_t)L.req.prompt.size();
          const int32_t tail_lo = (int32_t)(total > st.seed_window ? (total - st.seed_window) : 0u);
          const int32_t from = std::max(it.pos0, tail_lo);
          const int32_t to = it.pos0 + (int32_t)it.take;
          if (to > from)
          {
            s_seqs.push_back(L.seq);
            s_from.push_back(from);
            s_to.push_back(to);
            s_lanes.push_back(it.lane_idx);
          }
        }
        if (!s_seqs.empty())
        {
          char serr[GL_ERR_CAP] = "";
          if (gl_engine_draft_seed_all(eng, s_seqs.data(), s_from.data(), s_to.data(), (uint32_t)s_seqs.size(), serr))
          {
            for (size_t idx : s_lanes)
              lanes[idx]->seeded = true;
          }
        }
      }

      /* Save prefix snapshots, emit first tokens, and retire finished/failed lanes in reverse order. */
      struct PfRetire
      {
        size_t idx;
        bool is_err;
        std::string msg;
      };
      std::vector<PfRetire> pf_retire;
      for (const auto &sf : solo_failed)
        pf_retire.push_back({sf.first, true, sf.second});
      for (size_t b = 0; b < pf_items.size(); b++)
      {
        const PfItem &it = pf_items[b];
        if (!it.is_last)
          continue;
        ActiveLane &L = *lanes[it.lane_idx];
        if (pf_failed[b])
        {
          pf_retire.push_back({it.lane_idx, true, pf_err[b]});
          continue;
        }
        if (pcache.enabled && !L.req.cold)
          pcache.save(L.seq, L.req.prompt);
        bool done = false;
        const char *reason = "stop";
        emit_and_check(L, pf_picked[b], (uint32_t)gl_seq_position(L.seq), done, reason);
        if (done)
          pf_retire.push_back({it.lane_idx, false, reason});
      }
      std::sort(pf_retire.begin(), pf_retire.end(), [](const auto &a, const auto &b) { return a.idx > b.idx; });
      for (const auto &pr : pf_retire)
      {
        if (pr.is_err)
          fail_lane(pr.idx, pr.msg);
        else
          finish_lane(pr.idx, pr.msg.c_str());
      }
      continue;
    }

    /* 2. Decode step across the answering lanes (batched + optional DFlash-2 speculative verify) */
    if (!n_dec)
      continue;

    /* Determine which lanes can use DFlash-2 this round */
    const bool allow_spec = st.has_drafter && !args.draft_off && st.draft_block > 0;
    std::vector<GlSeq *> d_seqs;
    std::vector<int32_t> d_anchors;
    std::vector<uint32_t> d_lane_idx;
    if (allow_spec)
    {
      for (uint32_t i = 0; i < n_dec; i++)
      {
        ActiveLane &L = *lanes[i];
        const uint32_t rem_gen = L.req.max_new - L.generated;
        const uint32_t rem_ctx = eff_ctx - (uint32_t)gl_seq_position(L.seq) - 1u;
        if (L.req.spec && L.seeded && !L.mod.needs_host() && gl_seq_draft_ready(L.seq) && rem_gen > 1u && rem_ctx > 1u)
        {
          d_seqs.push_back(L.seq);
          d_anchors.push_back(L.pending_tok);
          d_lane_idx.push_back(i);
        }
      }
    }

    int32_t drafts[GL_MAX_LANES][GL_MAX_BLOCK] = {};
    float confs[GL_MAX_LANES][GL_MAX_BLOCK] = {};
    int d_cnt[GL_MAX_LANES] = {};
    std::vector<uint32_t> lane_draft_k(lanes.size(), 0u);

    if (!d_seqs.empty())
    {
      const uint32_t nd = (uint32_t)d_seqs.size();
      const uint32_t dmax = args.draft_max ? args.draft_max : st.draft_block;
      /* Adaptive cumulative confidence floor matching whole-resident B=16 DFlash-2 WMMA tiles:
         S=1 fills the 16-row tile (0.0); S=2 discrete / S<=4 APU uses 0.001; S=3..8 discrete uses 0.30;
         S>=9 uses 0.15. When --draft-widths is active, let the measured verify curve pick the width directly. */
      float dcum = 0.0f;
      if (args.draft_cum > 0.0f)
      {
        dcum = args.draft_cum;
      }
      else if (!(args.draft_widths && st.draft_widths.n > 0))
      {
        if (st.draft_block >= 15u)
        {
          if (n_dec <= 1u)
            dcum = 0.0f;
          else if (st.discrete ? (n_dec <= 2u) : (n_dec <= 4u))
            dcum = 0.001f;
          else if (n_dec >= 9u)
            dcum = 0.15f;
          else
            dcum = 0.30f;
        }
        else
        {
          dcum = (n_dec <= 1u) ? 0.10f : 0.30f;
        }
      }
      const float dconf = dcum < 0.10f ? dcum : 0.10f;
      char derr[GL_ERR_CAP] = "";
      if (gl_engine_draft_all(eng, d_seqs.data(), d_anchors.data(), nd, dmax, dconf, dcum, drafts, confs, d_cnt, derr))
      {
        uint32_t total_budget = st.round_tokens > n_dec ? (st.round_tokens - n_dec) : 0u;
        int cap_arr[GL_MAX_LANES] = {};
        for (uint32_t j = 0; j < nd; j++)
        {
          ActiveLane &L = *lanes[d_lane_idx[j]];
          const uint32_t rem_gen = L.req.max_new - L.generated - 1u;
          const uint32_t rem_ctx = eff_ctx - (uint32_t)gl_seq_position(L.seq) - 2u;
          uint32_t cap = std::min<uint32_t>((uint32_t)std::max(0, d_cnt[j]), std::min(rem_gen, rem_ctx));
          if (L.req.spec_max > 0)
            cap = std::min(cap, L.req.spec_max);
          cap_arr[j] = (int)cap;
        }
        if (args.draft_widths && st.draft_widths.n > 0 && total_budget > 0)
        {
          total_budget = draft_width_budget_cpp(&st.draft_widths, nd, n_dec, d_cnt, cap_arr, &confs[0][0],
                                                GL_MAX_BLOCK, total_budget);
        }
        /* Confidence-weighted greedy assignment across drafting lanes up to total_budget. */
        float lane_p[GL_MAX_LANES];
        int lane_used[GL_MAX_LANES] = {};
        for (uint32_t j = 0; j < nd; j++)
          lane_p[j] = 1.0f;
        for (uint32_t step = 0; step < total_budget; step++)
        {
          int best_j = -1;
          double best_g = -1.0;
          for (uint32_t j = 0; j < nd; j++)
          {
            if (lane_used[j] >= cap_arr[j])
              continue;
            const float c = confs[j][lane_used[j]];
            if (!std::isfinite(c) || c < 0.0f)
              continue;
            const double g = (double)lane_p[j] * (double)c;
            if (g > best_g)
            {
              best_g = g;
              best_j = (int)j;
            }
          }
          if (best_j < 0)
            break;
          lane_p[best_j] *= confs[best_j][lane_used[best_j]];
          lane_used[best_j]++;
        }
        std::vector<float> lane_conf(lanes.size() * GL_MAX_BLOCK, 0.0f);
        for (uint32_t j = 0; j < nd; j++)
        {
          lane_draft_k[d_lane_idx[j]] = (uint32_t)lane_used[j];
          std::copy_n(confs[j], GL_MAX_BLOCK, lane_conf.begin() + (ptrdiff_t)(d_lane_idx[j] * GL_MAX_BLOCK));
        }
        kv_trim_drafts(plan, lane_conf.data(), GL_MAX_BLOCK, lane_draft_k.data());
      }
    }

    /* Pack batched verify/decode step */
    std::vector<GlSeq *> step_seqs(n_dec);
    std::vector<uint32_t> step_lens(n_dec);
    std::vector<uint32_t> step_off(n_dec);
    std::vector<int32_t> step_pos0(n_dec);
    std::vector<int32_t> flat_toks;
    flat_toks.reserve(st.round_tokens);

    std::unordered_map<uint32_t, uint32_t> lane_to_didx;
    for (uint32_t j = 0; j < (uint32_t)d_lane_idx.size(); j++)
      lane_to_didx[d_lane_idx[j]] = j;

    for (uint32_t i = 0; i < n_dec; i++)
    {
      ActiveLane &L = *lanes[i];
      step_seqs[i] = L.seq;
      step_off[i] = (uint32_t)flat_toks.size();
      step_pos0[i] = gl_seq_position(L.seq);
      flat_toks.push_back(L.pending_tok);
      const uint32_t k = lane_draft_k[i];
      if (k > 0)
      {
        const uint32_t dj = lane_to_didx[i];
        for (uint32_t m = 0; m < k; m++)
          flat_toks.push_back(drafts[dj][m]);
      }
      step_lens[i] = 1u + k;
    }

    char err[GL_ERR_CAP] = "";
    if (!gl_engine_step_runs(eng, step_seqs.data(), step_lens.data(), n_dec, flat_toks.data(), err))
    {
      for (size_t i = n_dec; i-- > 0;)
        fail_lane(i, err[0] ? err : "decode step failed");
      continue;
    }

    /* Verify / sample each lane and collect drafter seed ranges */
    std::vector<GlSeq *> seed_seqs;
    std::vector<int32_t> seed_from, seed_to;
    struct RetireItem
    {
      size_t idx;
      bool is_err;
      std::string msg;
    };
    std::vector<RetireItem> to_retire;

    /* Fast path: when every active lane is greedy GPU-only, one argmax + one sync covers all rows. */
    bool all_gpu_greedy = true;
    for (uint32_t i = 0; i < n_dec; i++)
    {
      if (lanes[i]->req.samp.temperature > 0.0f || lanes[i]->mod.needs_host())
      {
        all_gpu_greedy = false;
        break;
      }
    }
    std::vector<int32_t> batch_picked;
    if (all_gpu_greedy && !flat_toks.empty())
    {
      batch_picked.resize(flat_toks.size(), -1);
      if (!gl_engine_greedy(eng, 0u, (uint32_t)flat_toks.size(), batch_picked.data(), err))
        all_gpu_greedy = false;
    }

    for (uint32_t i = 0; i < n_dec; i++)
    {
      ActiveLane &L = *lanes[i];
      const uint32_t k = lane_draft_k[i];
      const uint32_t row0 = step_off[i];
      const uint64_t pos_base = (uint64_t)L.history.size();
      int32_t picked[GL_MAX_BLOCK + 1u] = {};
      uint32_t valid_rows = 1u + k;
      std::string lane_err;

      if (all_gpu_greedy)
      {
        for (uint32_t m = 0; m <= k; m++)
          picked[m] = batch_picked[row0 + m];
      }
      else if (k == 0 && L.mod.needs_host())
      {
        if (!gl_engine_logits(eng, row0, host_logits.data(), err))
        {
          to_retire.push_back({i, true, err[0] ? err : "logits read failed"});
          continue;
        }
        L.mod.next_constraints(allowed, banned);
        picked[0] = host_sample_logits(host_logits, L.req.samp, pos_base, L.history, L.req.logit_bias,
                                       allowed.empty() ? nullptr : &allowed, banned.empty() ? nullptr : &banned);
        if (picked[0] < 0)
        {
          to_retire.push_back({i, true, "sampling failed (NaN or empty allowed set)"});
          continue;
        }
      }
      else
      {
        if (!gl_engine_sample_batch(eng, row0, 1u + k, &L.req.samp, pos_base, picked, err))
        {
          if (k == 0)
          {
            to_retire.push_back({i, true, err[0] ? err : "sampling failed"});
            continue;
          }
          /* Row-by-row fallback so NaN in a rejected tail draft row never poisons a healthy lane (spec=1 == spec=0). */
          const uint32_t dj = lane_to_didx[i];
          valid_rows = 0u;
          for (uint32_t m = 0; m <= k; m++)
          {
            char rerr[GL_ERR_CAP] = "";
            if (!gl_engine_sample_batch(eng, row0 + m, 1u, &L.req.samp, pos_base + m, &picked[m], rerr) ||
                picked[m] < 0)
            {
              lane_err = rerr[0] ? rerr : "sampling failed (NaN in logits)";
              break;
            }
            valid_rows = m + 1u;
            if (m < k && picked[m] != drafts[dj][m])
              break;
          }
          if (valid_rows == 0u)
          {
            to_retire.push_back({i, true, lane_err.empty() ? "sampling failed" : lane_err});
            continue;
          }
        }
      }

      if (k == 0)
      {
        if (picked[0] < 0)
        {
          to_retire.push_back({i, true, "NaN in logits"});
          continue;
        }
        bool done = false;
        const char *reason = "stop";
        emit_and_check(L, picked[0], (uint32_t)step_pos0[i] + 1u, done, reason);
        if (done)
          to_retire.push_back({i, false, reason});
        else if (allow_spec && L.req.spec && L.seeded)
        {
          seed_seqs.push_back(L.seq);
          seed_from.push_back(step_pos0[i]);
          seed_to.push_back(step_pos0[i] + 1);
        }
      }
      else
      {
        const uint32_t dj = lane_to_didx[i];
        L.drafts_offered += k;
        uint32_t accepted = 0;
        bool done = false;
        bool failed = false;
        const char *reason = "stop";
        for (uint32_t m = 0; m < valid_rows; m++)
        {
          const int32_t y = picked[m];
          if (y < 0)
          {
            if (m == 0)
            {
              failed = true;
              lane_err = "NaN in logits";
            }
            break; /* m >= 1: defer so valid prefix emits first and row m runs as row 0 next round (spec=1 == spec=0) */
          }
          emit_and_check(L, y, (uint32_t)step_pos0[i] + 1u + m, done, reason);
          if (done)
            break;
          /* Break immediately if observe() entered host-constrained mode (think_hard / think_soft / think_after). */
          if (L.mod.needs_host())
            break;
          if (m < k && m + 1u < valid_rows && picked[m + 1u] >= 0 && y == drafts[dj][m])
            accepted++;
          else
            break;
        }
        if (failed)
        {
          to_retire.push_back({i, true, lane_err});
          continue;
        }
        L.drafts_accepted += accepted;
        const uint32_t consumed = 1u + accepted; /* anchor + accepted drafts committed in KV */
        const uint32_t drop = (1u + k) - consumed;
        if (drop > 0 && !gl_seq_rollback(L.seq, drop))
        {
          to_retire.push_back({i, true, "KV rollback failed"});
          continue;
        }
        if (done)
          to_retire.push_back({i, false, reason});
        else if (allow_spec && L.req.spec && L.seeded)
        {
          seed_seqs.push_back(L.seq);
          seed_from.push_back(step_pos0[i]);
          seed_to.push_back(step_pos0[i] + (int32_t)consumed);
        }
      }
    }

    if (!seed_seqs.empty())
    {
      char serr[GL_ERR_CAP] = "";
      (void)gl_engine_draft_seed_all(eng, seed_seqs.data(), seed_from.data(), seed_to.data(),
                                     (uint32_t)seed_seqs.size(), serr);
    }

    /* Retire completed/failed lanes in reverse index order */
    std::sort(to_retire.begin(), to_retire.end(), [](const auto &a, const auto &b) { return a.idx > b.idx; });
    for (const auto &tr : to_retire)
    {
      if (tr.is_err)
        fail_lane(tr.idx, tr.msg);
      else
        finish_lane(tr.idx, tr.msg.c_str());
    }
  }

  for (size_t i = lanes.size(); i-- > 0;)
    if (lanes[i]->seq)
      gl_seq_destroy(lanes[i]->seq);
  iq->finish(!stdout_ok);
  return 0;
}

int run_bench(GlEngine *eng, const CliArgs &args)
{
  GlEngineStats st = {};
  gl_engine_stats(eng, &st);
  const uint32_t n_lanes = st.round_tokens ? std::min(args.parallel ? args.parallel : 1u, st.round_tokens)
                                           : (args.parallel ? args.parallel : 1u);
  const uint32_t prompt_len = args.bench_prompt ? args.bench_prompt : 2048u;
  const uint32_t gen_len = args.bench_tokens ? args.bench_tokens : 128u;
  const uint32_t chunk = std::min(args.prefill_chunk ? args.prefill_chunk : 2048u, st.max_context);

  const uint32_t voc = st.vocab ? st.vocab : 1u;
  std::vector<int32_t> prompt(prompt_len);
  prompt[0] = (st.bos_id >= 0 && (uint32_t)st.bos_id < voc) ? st.bos_id : (int32_t)(200000u % voc);
  for (uint32_t i = 1; i < prompt_len; i++)
    prompt[i] = voc > 2000u ? (int32_t)(1000u + (i * 131u) % std::min<uint32_t>(10000u, voc - 1000u))
                            : (int32_t)((i * 131u) % voc);

  char err[GL_ERR_CAP] = "";
  std::vector<GlSeq *> seqs(n_lanes, nullptr);
  struct SeqCleanup
  {
    std::vector<GlSeq *> &v;
    ~SeqCleanup()
    {
      for (GlSeq *s : v)
        if (s)
          gl_seq_destroy(s);
    }
  } seq_guard{seqs};
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    if (!(seqs[i] = gl_seq_create(eng, err)))
    {
      std::fprintf(stderr, "bench: seq_create failed: %s\n", err);
      return 1;
    }
  }

  /* 1. Prompt prefill */
  const auto tp0 = Clock::now();
  std::vector<int32_t> next_tok(n_lanes, 0);
  for (uint32_t i = 0; i < n_lanes; i++)
  {
    gl_seq_prompt(seqs[i], prompt_len);
    for (uint32_t off = 0; off < prompt_len; off += chunk)
    {
      const uint32_t take = std::min(chunk, prompt_len - off);
      const int32_t p0 = gl_seq_position(seqs[i]);
      if (!gl_engine_prefill(eng, seqs[i], prompt.data() + off, take, err))
      {
        std::fprintf(stderr, "bench: prefill failed: %s\n", err);
        return 1;
      }
      if (st.has_drafter && !args.draft_off && st.seed_window > 0)
      {
        const int32_t tail_lo = (int32_t)(prompt_len > st.seed_window ? (prompt_len - st.seed_window) : 0u);
        const int32_t sf = std::max(p0, tail_lo);
        const int32_t st_to = p0 + (int32_t)take;
        if (st_to > sf && !gl_engine_draft_seed(eng, seqs[i], sf, st_to, err))
        {
          std::fprintf(stderr, "bench: draft_seed failed: %s\n", err);
          return 1;
        }
      }
      if (off + take == prompt_len && !gl_engine_greedy(eng, take - 1u, 1u, &next_tok[i], err))
      {
        std::fprintf(stderr, "bench: greedy failed: %s\n", err);
        return 1;
      }
    }
  }
  const double pp_ms = elapsed_ms(tp0, Clock::now());
  const double pp_tps = pp_ms > 0.0 ? (1000.0 * (double)(prompt_len * n_lanes) / pp_ms) : 0.0;

  /* 2. Decode loop (greedy, with optional DFlash-2 + FNV-1a 64-bit token hash) */
  std::vector<uint32_t> gen_cnt(n_lanes, 1u);
  std::vector<uint64_t> hashes(n_lanes, 14695981039346656037ull);
  auto hash_tok = [](uint64_t &h, int32_t t) {
    const uint32_t u = (uint32_t)t;
    for (int b = 0; b < 4; b++)
      h = (h ^ ((u >> (8 * b)) & 0xFFu)) * 1099511628211ull;
  };
  for (uint32_t i = 0; i < n_lanes; i++)
    hash_tok(hashes[i], next_tok[i]);

  uint64_t tot_acc = 0, tot_off = 0, rounds = 0;
  const bool use_spec = st.has_drafter && !args.draft_off && st.draft_block > 0;
  const auto td0 = Clock::now();
  while (true)
  {
    std::vector<uint32_t> active;
    for (uint32_t i = 0; i < n_lanes; i++)
      if (gen_cnt[i] < gen_len)
        active.push_back(i);
    if (active.empty())
      break;
    const uint32_t na = (uint32_t)active.size();
    std::vector<GlSeq *> aseqs(na);
    std::vector<int32_t> aanchors(na), apos0(na);
    for (uint32_t j = 0; j < na; j++)
    {
      aseqs[j] = seqs[active[j]];
      aanchors[j] = next_tok[active[j]];
      apos0[j] = gl_seq_position(aseqs[j]);
    }

    int32_t dr[GL_MAX_LANES][GL_MAX_BLOCK] = {};
    float cf[GL_MAX_LANES][GL_MAX_BLOCK] = {};
    int cnt[GL_MAX_LANES] = {};
    std::vector<uint32_t> dk(na, 0u);
    if (use_spec)
    {
      const uint32_t dmax = args.draft_max ? args.draft_max : st.draft_block;
      if (gl_engine_draft_all(eng, aseqs.data(), aanchors.data(), na, dmax, 0.0f, args.draft_cum, dr, cf, cnt, err))
      {
        uint32_t budget = st.round_tokens > na ? (st.round_tokens - na) : 0u;
        uint32_t used = 0;
        for (uint32_t j = 0; j < na && used < budget; j++)
        {
          uint32_t k = (uint32_t)std::max(0, cnt[j]);
          k = std::min(k, gen_len - gen_cnt[active[j]] - 1u);
          if (k > budget - used)
            k = budget - used;
          dk[j] = k;
          used += k;
        }
      }
    }

    std::vector<uint32_t> lens(na), offs(na);
    std::vector<int32_t> flat;
    for (uint32_t j = 0; j < na; j++)
    {
      offs[j] = (uint32_t)flat.size();
      flat.push_back(aanchors[j]);
      for (uint32_t m = 0; m < dk[j]; m++)
        flat.push_back(dr[j][m]);
      lens[j] = 1u + dk[j];
    }
    if (!gl_engine_step_runs(eng, aseqs.data(), lens.data(), na, flat.data(), err))
    {
      std::fprintf(stderr, "bench: decode step failed: %s\n", err);
      return 1;
    }
    std::vector<int32_t> picked(flat.size(), -1);
    if (!gl_engine_greedy(eng, 0u, (uint32_t)flat.size(), picked.data(), err))
    {
      std::fprintf(stderr, "bench: greedy failed: %s\n", err);
      return 1;
    }

    std::vector<GlSeq *> sseqs;
    std::vector<int32_t> sfrom, sto;
    for (uint32_t j = 0; j < na; j++)
    {
      const uint32_t li = active[j];
      const uint32_t k = dk[j];
      tot_off += k;
      uint32_t acc = 0;
      for (uint32_t m = 0; m <= k; m++)
      {
        const int32_t y = picked[offs[j] + m];
        next_tok[li] = y;
        gen_cnt[li]++;
        hash_tok(hashes[li], y);
        if (gen_cnt[li] >= gen_len)
          break;
        if (m < k && y == dr[j][m])
          acc++;
        else
          break;
      }
      tot_acc += acc;
      const uint32_t consumed = 1u + acc;
      if (1u + k > consumed)
        (void)gl_seq_rollback(aseqs[j], (1u + k) - consumed);
      if (use_spec && gen_cnt[li] < gen_len)
      {
        sseqs.push_back(aseqs[j]);
        sfrom.push_back(apos0[j]);
        sto.push_back(apos0[j] + (int32_t)consumed);
      }
    }
    if (!sseqs.empty() && !gl_engine_draft_seed_all(eng, sseqs.data(), sfrom.data(), sto.data(), (uint32_t)sseqs.size(), err))
    {
      std::fprintf(stderr, "bench: draft_seed_all failed: %s\n", err);
      return 1;
    }
    rounds++;
  }
  const double dec_ms = elapsed_ms(td0, Clock::now());
  const uint64_t dec_toks = (uint64_t)(gen_len - 1u) * n_lanes;
  const double dec_tps = dec_ms > 0.0 ? (1000.0 * (double)dec_toks / dec_ms) : 0.0;

  std::printf("maya-glimmer bench: backend=%s quant=%s kv=%s spec=%s S=%u prompt=%u gen=%u\n",
              st.backend, st.int4 ? "w4a4" : st.w4a8 ? "w4a8" : "w4a16", st.kv_name,
              use_spec ? "dflash2" : "off", n_lanes, prompt_len, gen_len);
  std::printf("  PP:     %7.1f tok/s (%.2f ms)\n", pp_tps, pp_ms);
  std::printf("  Decode: %7.1f tok/s total | %6.1f tok/s/lane (%.2f ms, %llu rounds)\n",
              dec_tps, dec_tps / (double)n_lanes, dec_ms, (unsigned long long)rounds);
  if (use_spec && tot_off > 0)
    std::printf("  Draft:  %llu/%llu accepted (%.1f%%, %.2f tok/round/lane)\n",
                (unsigned long long)tot_acc, (unsigned long long)tot_off,
                100.0 * (double)tot_acc / (double)tot_off,
                (double)dec_toks / (double)(rounds * n_lanes));
  std::printf("  Hash[0]: %016llx\n", (unsigned long long)hashes[0]);
  return 0;
}

} // namespace glimmer
