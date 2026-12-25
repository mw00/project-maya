// serve/web/monitor.js - the Monitor: the model's speed and what it is doing now, where its experts live, what fills each
// GPU, the hardware, and the recent requests - all from the server's /metrics (every second) and the engine's STAT lines.
import {html, useRef, useState} from "./preact.js";
import {GIB, ago, ctxfmt, fmt, gb, isPhone, kfmt, rate, store} from "./lib.js";
import {S, copyText, emit, toast} from "./state.js";
import {closeRequestPrompt, fetchReport, liveRows, loadRequestPrompt, nemochonkOnCpu, qwen4moeOnCpu, reqAll, reqOpen, speculationView, tierShares} from "./server.js";
import {newChat} from "./chats.js";
import {setSide, status} from "./sidebar.js";
import {Icon} from "./ui.js";

// ------------------------------------------------------------------ a sparkline (nothing drawn when idle: all zeros)
function sparkPath(values, max) {
  const v = (values || []).map((x) => (x == null ? 0 : x));
  if (v.length < 2 || v.every((x) => x === 0)) return null;
  const top = Math.max(max || 0, ...v, 1e-9);
  const d = v.map((x, i) => `${i ? "L" : "M"}${((i / (v.length - 1)) * 100).toFixed(2)},${(30 - (x / top) * 26).toFixed(2)}`).join("");
  return {line: d, area: `${d}L100,32L0,32Z`};
}
const Spark = ({values, max, tone = "", cls = ""}) => {
  const p = sparkPath(values, max);
  return html`<svg class=${`spark ${cls}`} data-tone=${tone} viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
    ${p ? html`<path class="spark__area" d=${p.area}/><path class="spark__line" d=${p.line} vector-effect="non-scaling-stroke"/>` : null}</svg>`;
};
const Num = ({v, unit}) => html`<span class="stat__value">${v == null ? "–" : v}${v != null && unit ? html`<small>${unit}</small>` : null}</span>`;
const Badge = ({tone, children}) => html`<span class=${`badge badge--${tone}`}><i class="badge__dot"></i>${children}</span>`;

// ------------------------------------------------------------------ problems worth a line at the top
function Banners({m}) {
  const out = [];
  const rl = m.reload;
  if (rl && (rl.state === "waiting" || rl.state === "running")) {
    out.push(["info", `Reloading the model with a ${ctxfmt(rl.to)} context${rl.state === "waiting" ? ", after the answer being written" : ""}. Requests wait until it is back.`]);
  } else if (rl && rl.state === "failed" && rl.ended && Date.now() / 1000 - rl.ended < 600) {
    out.push(["danger", `The context change did not work: ${rl.error || "the engine did not start"}. It runs with ${ctxfmt(rl.context)} again.`]);
  }
  const eng = m.engine || {};
  if (eng.gpu_commit_capped_gb > 0) {   // (DeepSeek on a Windows APU: the page file kept experts off the GPU)
    out.push(["warn", `${fmt(eng.gpu_commit_capped_gb)} GB of experts stay off the GPU: Windows' page file is too small to hold them there. A page file of ${fmt(eng.pagefile_hint_gb)} GB keeps them on the GPU (System > About > Advanced system settings > Performance > Advanced > Virtual memory), then restart Maya.`]);
  }
  const gpus = (m.hardware || {}).gpus || [{index: null, temp: (m.hardware || {}).gpu_temp}];
  for (const g of gpus) {
    if (g.temp != null && g.temp >= 87) out.push(["warn", `${g.index == null ? "The GPU" : `GPU ${g.index}`} is at ${fmt(g.temp)} °C: it may slow itself down to cool off.`]);
  }
  if (!out.length) return null;
  return html`<div class="banners">${out.map(([k, t]) => html`<div class=${`callout callout--${k}`} role=${k === "danger" ? "alert" : "status"}>
    <${Icon} name=${k === "info" ? "info" : k === "danger" ? "error" : "warning"} sm/><span>${t}</span></div>`)}</div>`;
}

// ------------------------------------------------------------------ the speed, and what is happening now
// the prefill's peak: the highest live rate while a prompt is read, kept once its reading ends ("peak this request", then
// "peak last request"), reset when the next reading starts.  n: the requests served when it was read - the request it
// belongs to is the one running while that count stands, the last one finished once it is one more.  A request whose
// reading this page did not see (too quick for a poll, or the page opened later) shows its final rate.
const PF = {peak: null, reading: false, n: null};
function prefillPeak(m) {
  const live = m.live || {}, n = m.totals && m.totals.requests != null ? m.totals.requests : null;
  if (live.state === "reading") {
    if (!PF.reading) { PF.peak = null; PF.n = n; }
    PF.reading = true;
    if (live.prefill_tok_s_mean > 0) PF.peak = Math.max(PF.peak || 0, live.prefill_tok_s_mean);
    return {rate: PF.peak, now: true};
  }
  PF.reading = false;
  if (PF.peak == null || PF.n == null || n == null) return null;
  if (live.state !== "idle" && n === PF.n) return {rate: PF.peak, now: false, label: "peak this request"};
  if (live.state === "idle" && n === PF.n + 1) return {rate: PF.peak, now: false, label: "peak last request"};
  return null;
}

function Throughput({m}) {
  const live = m.live || {}, h = m.history || {}, last = (m.requests || [])[0], eng = m.engine || {}, tn = m.tiers && m.tiers.now;
  const gen = live.state === "generating";
  const many = live.active > 1;                  // several answers at once (--parallel): their total, the graph's newest point
  const speed = many ? (h.tok_s || []).at(-1) : gen ? live.tok_s : last ? last.decode_tok_s : null;
  // prefill: the engine's rate over the tokens it read (not the reused prefix): the peak of the reading this page saw
  // (prefillPeak), else live while a request runs, else the last request's final rate
  const pk = prefillPeak(m);
  const prefill = pk && pk.rate != null ? pk.rate : live.state !== "idle" ? live.prefill_tok_s_mean
    : last ? (last.prefill_tok_s != null ? last.prefill_tok_s
              : last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null)
    : null;
  const pwhat = live.state === "reading" ? "reading now" : pk && pk.label ? pk.label : gen ? "this request" : last ? "last request" : "waiting";
  const fresh = tn && tn.time && Date.now() / 1000 - tn.time <= 30;
  // (the time a token takes at the Decode figure beside it - one answer: its own rate's; several at once, the engine's
  //  step time: their total rate is not one answer's pace)
  const ms = many && tn && tn.ms_tok ? tn.ms_tok : speed ? 1000 / speed : null;
  const hit = fresh && tn.vram_hit != null ? 100 * tn.vram_hit : last && last.hit_rate != null ? 100 * last.hit_rate : null;
  const a = sparkPath(h.tok_s), b = sparkPath(h.prefill_tok_s_mean);
  // (the drafters on, and the share of their drafts the model kept: live from the engine's STAT lines, else the last answer's)
  const spec = speculationView(m);
  // the highest Decode figure since Maya started - live or a finished answer's (the server's, kept as each reading beats
  // it; from 32 tokens on: a few tokens' speed says little)
  const peak = m.totals && m.totals.peak_decode;
  const when = peak ? new Date(peak.time * 1000) : null;
  const at = when ? when.toLocaleString([], new Date().toDateString() === when.toDateString()
    ? {hour: "2-digit", minute: "2-digit"} : {weekday: "short", hour: "2-digit", minute: "2-digit"}) : "";
  // (as v1.1.52: the two figures side by side over one chart - decode the area and line, prefill the dashed line)
  return html`<section class="card card--wide tp" aria-label="Throughput">
    <div class="card__head"><span class="card__title">Throughput</span>${a || b ? html`<span class="card__sub">the last minute</span>` : null}</div>
    <div class="speeds">
      <div class="speed"><span class="speed__label"><i class="key key--line"></i>Decode · ${many ? `${live.writing} writing` : gen ? "writing now" : live.state === "reading" ? "reading the prompt" : last ? "last request" : "waiting for a request"}</span>
        <div class="speed__row"><span class="speed__big num">${speed == null ? "–" : fmt(speed, 1)}<small>tok/s</small></span>
          ${/* the peak beside the live Decode (below it on a phone), small: a reference, not a second headline */ ""}
          <span class="speed__peak num" title=${peak ? `The highest decode speed since Maya started: ${fmt(peak.tok_s, 1)} tok/s at ${at}, ${fmt(peak.tokens)} tokens into the answer. Live speeds and finished answers count, from 32 tokens on.`
              : "The highest decode speed since Maya started. Live speeds and finished answers count, from 32 tokens on."}>Peak ${peak ? `${fmt(peak.tok_s, 1)} tok/s` : "–"}</span></div></div>
      <div class="speed" title="Prompt tokens read per second (the prefill), counting only the tokens read - not the ones reused from the conversation cache. While a prompt is read and after: the highest rate of that reading.">
        <span class="speed__label"><i class="key key--dash"></i>Prefill · ${pwhat}</span>
        <div class="speed__row"><span class="speed__mid num">${prefill == null ? "–" : fmt(prefill)}<small>tok/s</small></span></div></div>
    </div>
    <div class=${`spark-wrap${a || b ? "" : " is-empty"}`}>
      <svg class="spark spark--hero" viewBox="0 0 100 32" preserveAspectRatio="none" aria-hidden="true">
        ${a ? html`<path class="spark__area" d=${a.area}/><path class="spark__line" d=${a.line} vector-effect="non-scaling-stroke"/>` : null}
        ${b ? html`<path class="spark__line spark__line--dash" d=${b.line} vector-effect="non-scaling-stroke"/>` : null}</svg>
      <span class="spark-wrap__empty">No activity in the last minute</span>
    </div>
    <div class="stats">
      <div class="stat"><span class="stat__label">Time per token</span><${Num} v=${ms == null ? null : fmt(ms, 1)} unit="ms"/></div>
      <div class="stat"><span class="stat__label">VRAM hit</span><${Num} v=${hit == null ? null : fmt(hit, 1)} unit="%"/></div>
      <div class="stat" title="Answers finished since the server started: the one being written counts when it ends"><span class="stat__label">Requests served</span><${Num} v=${m.totals && m.totals.requests != null ? fmt(m.totals.requests) : null}/></div>
      <div class="stat stat--spec" title=${spec.state === "off" ? "No drafter is running for this answer: every token comes from a full model step"
          : "Drafting: a small drafter proposes tokens and the full model checks them. Shown: the drafts the model kept of those offered, live while an answer is written, else the last answer's. A dash: nothing drafted yet."}>
        <span class="stat__label">Speculation</span>
        ${/* the share kept is the figure; the drafter (DSpark / MTP / DFlash2 - the prompt lookup beside it is not named) the note */ ""}
        <span class="stat__value num">${spec.state === "kept" ? spec.short : spec.state === "off" ? "off" : "–"}</span>
        ${spec.state === "none" || spec.state === "off" ? null : html`<span class="stat__note">${drafterName(spec.name)}${spec.state === "kept" ? " · drafts kept" : ""}</span>`}
        ${spec.state === "kept" && spec.detail ? html`<span class="stat__note num">${spec.detail}</span>` : null}</div>
    </div>
  </section>`;
}

// The Speculation note's drafter: the model drafter alone ("DSpark + Lookup" -> "DSpark"), the lookup only when it drafts alone
function drafterName(name) {
  const parts = String(name || "").split(" + ").filter((p) => p && p !== "Lookup");
  return parts.length ? parts.join(" + ") : name || "";
}

function RightNow({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], eng = m.engine || {};
  const took = (s) => (s == null ? "" : s < 90 ? ` · ${fmt(s, s < 10 ? 1 : 0)} s` : ` · ${fmt(Math.floor(s / 60))} min ${fmt(s % 60)} s`);
  const rows = liveRows(live);                       // one bar per request in the engine now (live.requests); [] without it
  let label = "Idle", tone = "muted", detail = "waiting for a request", pct = null, ptone = "accent";
  if (S.reload) {
    label = "Reloading"; tone = "info"; ptone = "info"; detail = `a ${ctxfmt(S.reload.to)} context`;
  } else if (live.state === "reading") {
    label = "Reading"; tone = "info"; ptone = "info";
    if (live.prompt_total) { pct = (100 * live.prompt_read) / live.prompt_total; detail = `${fmt(live.prompt_read)} / ${fmt(live.prompt_total)} prompt tokens`; }
    else detail = `${fmt(live.prompt_tokens)} prompt tokens`;
  } else if (live.state === "generating") {
    label = live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : "Writing"; tone = "accent";
    pct = live.max_tokens ? Math.min(100, (100 * live.generated) / live.max_tokens) : null;
    detail = `${fmt(live.generated)} tokens${took(live.elapsed_s)}`;
  } else if (last) {
    detail = `last answer: ${fmt(last.output_tokens)} tokens${took(last.duration_s)}`;
  }
  const running = live.state !== "idle";
  // the prompt read line: the one request's own (live.requests), else the engine's latest reading (an older server)
  const one = rows.length === 1 ? live.requests[0] : null;
  const promptRead = one && one.prompt_total ? [one.prompt_read || 0, one.prompt_total]
    : !rows.length && running && live.prompt_total ? [live.prompt_read || 0, live.prompt_total] : null;
  return html`<section class="card card--side" aria-label="Right now">
    <span class="card__title">Right now</span>
    ${rows.length ? html`<div class="reqs">${rows.map((r) => html`<div class="req" key=${r.id}>
      <div class="now"><${Badge} tone=${r.tone}>${r.label}<//><span class="now__detail num">${r.detail}</span></div>
      ${r.pct != null ? html`<div class="bar" data-tone=${r.ptone} role="progressbar" aria-valuenow=${Math.round(r.pct)} aria-valuemin="0" aria-valuemax="100"
        aria-label=${r.label}><span style=${`width:${r.pct}%`}></span></div>` : null}
    </div>`)}</div>`
      : html`<div class="now"><${Badge} tone=${tone}>${label}<//><span class="now__detail num">${detail}</span></div>
    ${pct != null ? html`<div class="bar" data-tone=${ptone} role="progressbar" aria-valuenow=${Math.round(pct)} aria-valuemin="0" aria-valuemax="100"
      aria-label=${label}><span style=${`width:${pct}%`}></span></div>` : null}`}
    <dl class="kv">
      ${promptRead ? html`<dt>Prompt read</dt><dd class="num">${fmt(promptRead[0])} of ${fmt(promptRead[1])}</dd>`
        : last && rows.length <= 1 ? html`<dt>Reused from the cache</dt><dd class="num">${fmt(last.reused || 0)} tokens</dd>` : null}
      <dt>Answers at once</dt><dd class="num">${fmt(live.active || 0)}</dd>
      <dt>Waiting</dt><dd class="num">${live.queued > 0 ? fmt(live.queued) : "none"}</dd>
    </dl>
  </section>`;
}

// ------------------------------------------------------------------ the context: what the conversation holds, of its size
// the prompt the conversation cache already held (reused), the prompt read new and what was written - of the request being
// answered, else of the last one; GLM's KV streaming keeps the first kv_resident positions of each layer in VRAM
function ContextCard({m}) {
  const live = m.live || {}, last = (m.requests || [])[0], eng = m.engine || {};
  const max = eng.max_context || 0;
  if (!max) return null;
  const rows = Array.isArray(live.requests) ? live.requests.filter((r) => r.state === "reading" || r.state === "generating") : [];
  const running = live.state === "reading" || live.state === "generating";
  let prompt = 0, reused = null, written = 0, what = "";
  if (rows.length) {
    // several answers at once (--parallel): the fullest one, nearest the context - its numbers stay put, where the
    // single live fields switched between the requests
    const pick = rows.reduce((a, b) => (b.prompt_tokens + b.generated) > (a.prompt_tokens + a.generated) ? b : a);
    prompt = pick.prompt_tokens || 0; reused = pick.prompt_reused; written = pick.generated || 0;
    what = rows.length > 1 ? `the fullest of ${fmt(rows.length)} answers at once` : "the request being answered";
  } else if (running) {
    prompt = live.prompt_tokens || 0; reused = live.prompt_reused; written = live.generated || 0;
    what = live.active > 1 ? `the newest of ${fmt(live.active)} answers being written` : "the request being answered";
  } else if (last) {
    prompt = last.prompt_tokens || 0; reused = last.reused; written = last.output_tokens || 0; what = "the last request";
  }
  const r = reused == null ? null : Math.min(reused, prompt);
  const segs = [...(r == null ? [] : [{k: "reused", label: "Reused from the cache", n: r}]),
                {k: "fresh", label: r == null ? "Prompt" : "Read new", n: prompt - (r || 0)}, {k: "written", label: "Written", n: written}];
  const used = Math.min(max, prompt + written), free = Math.max(0, max - used), pct = (100 * used) / max;
  const win = +eng.kv_resident || 0, showWin = win > 0 && win < max;
  // (the VRAM window is KV streaming's --kv-resident: Models > Engine settings > Prompts and cache, GLM and MiniMax alike)
  const W = ctxfmt(win), where = showWin
    ? "The window is a setting: Models › Engine settings › Prompts and cache › Positions each layer keeps in VRAM."
    : "The size is a setting: Settings › Chat defaults › Context size.";
  const note = !running && !last ? "No conversation yet: the context fills as a chat goes on, with every message, file and tool result in it."
    : showWin ? (used > win ? `This chat is past the ${W} VRAM window: its cache is kept in RAM (about ${fmt((used * 12288) / 1e9, 1)} GB), ${W} tokens of it in GPU memory and the rest copied in when needed.`
                            : `VRAM window: a chat up to ${W} tokens keeps its whole cache in GPU memory. A longer one keeps it in RAM, ${W} tokens of it in GPU memory and the rest copied in when needed.`)
    : "What the model holds at once: the chat, its files and tool results. A chat longer than this is refused: start a new one, or give the model a bigger context.";
  const aria = `${fmt(used)} of ${fmt(max)} tokens in use` + segs.map((s) => `, ${s.label.toLowerCase()} ${fmt(s.n)}`).join("");
  return html`<section class="card" aria-label="Context">
    <div class="card__head"><span class="card__title">Context</span><span class="card__sub">${what || ""}</span></div>
    <div class="ctx__nums"><span class="ctx__big num">${fmt(used)}<small>/ ${fmt(max)} tokens</small></span>
      <span class="ctx__pct num"><b>${pct > 0 && pct < 0.1 ? "< 0.1" : fmt(pct, pct > 0 && pct < 10 ? 1 : 0)}%</b> used · ${fmt(free)} left</span></div>
    <div class=${`ctx__track${showWin ? " ctx__track--win" : ""}`}>
      ${showWin ? html`<span class="ctx__win" style=${`left:${(100 * win) / max}%`}><span>VRAM window · ${ctxfmt(win)}</span></span>` : null}
      <div class="ctxbar" role="img" aria-label=${aria}>${segs.filter((s) => s.n > 0).map((s) => html`<span class=${`ctxbar__${s.k}`} style=${`flex-grow:${s.n}`}></span>`)}
        <span style=${`flex-grow:${free}`}></span></div></div>
    <div class="legend">${segs.map((s) => html`<span><i class=${`sw sw--${s.k}`}></i>${s.label} <b class="num">${fmt(s.n)}</b></span>`)}
      <span><i class="sw sw--free"></i>Free <b class="num">${fmt(free)}</b></span></div>
    <p class="card__note card__note--tip">${note} ${where}</p>
  </section>`;
}

// ------------------------------------------------------------------ where the experts live (the engine's STAT lines)
// GLM's engine: where each routed expert came from while the model writes; DeepSeek's (maya-ds4): the experts the CPU lane
// computed, what the storage read, the cache's moves and the n-gram memory (Engram) a token; MiniMax's (maya-mm3): the
// experts its CPU lane computed from the pinned pool; Hy4-Flash's (maya-hy4): the experts its CPU lane computed from RAM
// and its n-gram table's read time (DeepSeek's key names; no RAM tier to promote from, nothing read from the SSD)
const TIER_SETS = {
  glm: [
    {key: "ram_fetch", label: "Stored in RAM · run on the GPU", unit: "/tok", digits: 2, tone: "info", sub: "experts pulled over PCIe from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
  ds4: [
    {key: "ram_fetch", label: "Run on the CPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "n-gram lookups"},
  ],
  mm3: [
    {key: "ram_fetch", label: "Run on the CPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from pinned RAM"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts copied into the VRAM cache"},
  ],
  hy4: [
    {key: "cpu", label: "Run on the CPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "engram_ms", label: "N-gram memory", unit: " ms/tok", digits: 2, sub: "the n-gram table's read time"},
  ],
  // the maya engine's Qwen path (CYBER-FROST, Qwen3.8-Flash-Next): the CPU computes the experts VRAM does not hold, from
  // RAM or read from the model file - its "disk" counts every expert read from the file, through the page cache or from
  // the SSD (the engine cannot tell which); the drafts' windows count too
  qwen: [
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "completed expert moves into VRAM per generated token"},
    {key: "ram_fetch", label: "Run on the CPU", unit: "/tok", digits: 1, tone: "info", sub: "experts the CPU computed from RAM"},
    {key: "disk", label: "From the model file", unit: "/tok", digits: 2, tone: "warn",
     sub: "experts read from the model file (page cache or SSD)"},
  ],
  // Inkling 2 (maya-ik2): every expert in VRAM (the resident path), or a tier of them with the rest in pinned RAM -
  // fetched over PCIe by the GPU or computed by the CPU lane (the offload path)
  ik2: [
    {key: "ram_fetch", label: "Stored in RAM · run on the GPU", unit: "/tok", digits: 2, tone: "info", sub: "experts the GPUs copied from pinned RAM"},
    {key: "cpu", label: "Run on the CPU", unit: "/tok", digits: 2, sub: "experts the CPU lane computed from RAM"},
  ],
  // Ling-3.2-air (maya-ling's STAT lines): the experts VRAM does not hold, taken from RAM (computed on the CPU or copied
  // to the GPU), those read from the SSD, and those moved into VRAM - a token
  ling: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts taken from RAM, computed on the CPU or copied to the GPU"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the SSD"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
  // Qwen4-35B-A3B (maya-qwen4moe, its GGUF read in place): the GPU path's STAT tiers (docs/qwen4moe/PROTOCOL.md, 10.3) -
  // the experts VRAM does not hold, taken from RAM (computed on the CPU or copied to the GPU), those read from the model
  // file (through the page cache or from the SSD: read in place, the engine cannot tell which), and those moved into VRAM
  // - a token.  Its CPU backend sends none of them: the card stays hidden there (server.js' qwen4moeOnCpu, from INFO
  // backend=)
  qwen4moe: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts taken from RAM, computed on the CPU or copied to the GPU"},
    {key: "disk", label: "From the model file", unit: "/tok", digits: 2, tone: "warn", sub: "experts read from the model file (page cache or SSD)"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
  nemochonk: [
    {key: "ram_fetch", label: "From RAM", unit: "/tok", digits: 2, tone: "info", sub: "experts taken from pinned RAM and copied to the GPU"},
    {key: "disk", label: "From SSD", unit: "/tok", digits: 2, tone: "warn", sub: "experts staged from the model file (SSD or page cache)"},
    {key: "promo", label: "Promoted", unit: "/tok", digits: 2, sub: "experts moved into VRAM"},
  ],
};
export const tierSet = (eng) => TIER_SETS[eng && eng.engine_kind === "ds4" ? "ds4" : eng && eng.engine_kind === "mm3" ? "mm3"
                                           : eng && eng.engine_kind === "qwen" ? "qwen"
                                           : eng && eng.engine_kind === "ik2" ? "ik2"
                                           : eng && eng.engine_kind === "ling" ? "ling"
                                           : eng && eng.engine_kind === "qwen4moe" ? "qwen4moe"
                                           : eng && eng.engine_kind === "nemochonk" ? "nemochonk"
                                           : eng && eng.engine_kind === "hy4" ? "hy4" : "glm"];
// the card's advice, from the live reading n (stale: the last answer's), the SSD-only share (disk: experts with no home
// in VRAM or RAM) and the helper pool.  The "more RAM" advice only where experts really live on the SSD alone: a model
// read from its file (Qwen) can count file reads while every expert has a home in VRAM or RAM
export function tierTip(n, eng, {stale = false, disk = 0, helper = false} = {}) {
  const ds4 = !!(eng && eng.engine_kind === "ds4"), mm3 = !!(eng && eng.engine_kind === "mm3");
  const qwen = !!(eng && eng.engine_kind === "qwen"), hy4 = !!(eng && eng.engine_kind === "hy4");
  const ling = !!(eng && eng.engine_kind === "ling"), qwen4 = !!(eng && eng.engine_kind === "qwen4moe");
  const nc = !!(eng && eng.engine_kind === "nemochonk");
  if (stale) return "";
  if (ds4) {
    if (n.disk_mb != null && n.disk_mb >= 500) return "Much of every token is read from the SSD: more RAM keeps more of the model's experts cached, and answers get faster.";
    if (n.vram_hit != null && n.vram_hit < 0.5)
      return helper && !n.helper_dead ? "Most selections miss the primary cache; the helper handles some before CPU fallback."
                                      : "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.";
    return "";
  }
  if (n.disk != null && n.disk >= 3 && disk > 0)
    return "Many experts are read from the SSD for every token: more RAM, a smaller model or a shorter context makes answers faster.";
  if (mm3 || qwen || hy4 || ling || qwen4 || nc) {
    // (maya-qwen4moe / maya-nemochonk on their CPU backend: every expert on the CPU by design - no GPU to advise about)
    return n.vram_hit != null && n.vram_hit < 0.5 && !qwen4moeOnCpu(eng) && !nemochonkOnCpu(eng)
      ? (nc ? "Most experts miss VRAM and come from RAM over PCIe: more VRAM (or a second GPU) keeps more of them on the card."
            : "Most experts run on the CPU: more VRAM (or a second GPU) keeps more of them on the card.") : "";
  }
  if (n.vram_hit != null && n.vram_hit < 0.85 && (n.ram_fetch || 0) >= 4)
    return "Most misses come from RAM over PCIe: more VRAM (or a second GPU) keeps more experts on the card.";
  return "";
}
// Whether a model's non-VRAM experts in RAM live in evictable OS page cache ("cache") or in engine-owned/pinned RAM ("owned").
export function ramTierKind(n = {}, eng = {}) {
  if (n.ram_kind === "cache" || n.ram_kind === "owned") return n.ram_kind;
  if (eng && eng.engine_kind === "ds4" && eng.ram_experts != null && +eng.ram_experts === 0 && (n.ram_used || 0) > 0) {
    return "cache";
  }
  return "owned";
}

// Automatic memory topology from hardware + GPU map: "unified" (APU alone), "mixed" (APU + discrete GPU(s)),
// or "discrete" (discrete GPU(s) only), plus whether a unified APU uses a BIOS carve-out or shared system RAM.
export function memoryTopology(m = {}) {
  const hw = (m && m.hardware) || {}, gm = (m && m.gpu_map) || [];
  const hwGpus = hw.gpus || [];
  const cards = gm.length ? gm : hwGpus;
  let nInt = 0, nDisc = 0, vramDed = null;
  for (let i = 0; i < cards.length; ++i) {
    const c = cards[i] || {}, hg = hwGpus[i] || {};
    const integ = !!(c.integrated || hg.integrated || (cards.length === 1 && hw.gpu_integrated));
    if (integ) {
      ++nInt;
      const d = c.vram_dedicated != null ? c.vram_dedicated : (hg.vram_dedicated != null ? hg.vram_dedicated : hw.gpu_vram_dedicated);
      if (d != null) vramDed = (vramDed || 0) + d;
    } else {
      ++nDisc;
    }
  }
  if (!cards.length && hw.gpu_integrated) {
    nInt = 1;
    if (hw.gpu_vram_dedicated != null) vramDed = hw.gpu_vram_dedicated;
  }
  const mode = nInt > 0 && nDisc > 0 ? "mixed" : nInt > 0 ? "unified" : "discrete";
  const ramTotal = hw.ram_total || null;
  const gpuTotal = hw.gpu_mem_total || (cards.length ? cards.reduce((a, c) => a + ((c && (c.total || c.mem_total)) || 0), 0) || null : null);
  // Carve-out vs shared UMA: BIOS carve-out has >= 4 GiB dedicated VRAM separate from OS RAM, or GPU total > OS RAM
  const carveOut = mode === "unified" && (
    (vramDed != null && vramDed >= 4 * GIB) ||
    (vramDed == null && gpuTotal != null && ramTotal != null && gpuTotal > ramTotal * 1.05)
  );
  const physicalTotal = mode === "unified" && ramTotal
    ? (carveOut ? ramTotal + (vramDed != null ? vramDed : (gpuTotal || 0)) : ramTotal + (vramDed || 0))
    : ramTotal;
  return {mode, carveOut, ramTotal, gpuTotal, vramDed, physicalTotal};
}

function Tiers({t, eng, hw, gpuMap}) {
  const hy4 = !!(eng && eng.engine_kind === "hy4");
  const q4Gpu = !!(eng && eng.engine_kind === "qwen4moe" && !qwen4moeOnCpu(eng) && +eng.experts > 0 &&
                   (eng.vram_slots != null || eng.expert_slots != null || eng.ram_slots != null));
  // (NemoChonk: its INFO line has the experts' homes too (expert_slots, ram_slots) - shown before the first answer)
  const ncGpu = !!(eng && eng.engine_kind === "nemochonk" && !nemochonkOnCpu(eng) && +eng.experts > 0 &&
                   (eng.expert_slots != null || eng.ram_slots != null));
  // (Hy4-Flash, GPU Qwen4 and GPU NemoChonk: where their experts live is known at the start from INFO - shown from the
  //  start, before an answer's readings; the others' from their STAT lines)
  if (!(t && t.now) && !(hy4 && +eng.experts > 0) && !q4Gpu && !ncGpu) return null;
  // (STAT lines with no expert tiers - an engine's drafting figures alone: nothing to show here)
  if (!hy4 && !q4Gpu && !ncGpu && t.now.vram_used == null && t.now.ram_used == null) return null;
  const ds4 = !!(eng && eng.engine_kind === "ds4");
  const set = tierSet(eng);
  const n = (t && t.now) || {}, h = (t && t.history) || {};
  const helper = ds4 && ((n.helper_held || 0) > 0 || (n.helper || 0) > 0 || +eng.helper_allocated_bytes > 0);
  const helperHeld = n.helper_held != null ? n.helper_held : +eng.helper_slots || 0;
  const age = n.time ? Math.max(0, Date.now() / 1000 - n.time) : null;
  const stale = age != null && age > 30;               // a reading from the last answer, not live
  // VRAM, RAM and the rest on the SSD - DeepSeek's (maya-ds4) the same keys: its RAM the copies or the OS page cache
  const {vu, ru, total, disk, vramGb, ramGb, diskGb} = tierShares(n, eng || {});
  const rKind = ramTierKind(n, eng || {});
  const topo = memoryTopology({hardware: hw, gpu_map: gpuMap});
  const vramLabel = helper ? "Primary VRAM" : topo.mode === "unified" ? "GPU (unified)" : "VRAM";
  const ramLabel = rKind === "cache" ? "File cache (RAM)" : ds4 ? "RAM" : "Pinned RAM";
  const inMemGb = (vramGb || 0) + (ramGb || 0);
  let memNote = "";
  if (topo.mode === "unified") {
    const cachePart = rKind === "cache" && ru > 0 ? "; file-cached experts can be dropped by the OS and re-read from the SSD" : "";
    if (topo.carveOut && topo.ramTotal && (topo.vramDed || topo.gpuTotal)) {
      const gpuGiB = (topo.vramDed || topo.gpuTotal) / GIB;
      memNote = `Unified memory (${fmt(topo.physicalTotal / GIB, 0)} GB total: ${fmt(gpuGiB, 0)} GB assigned to GPU, ${fmt(topo.ramTotal / GIB, 0)} GB to system RAM)${cachePart}.`;
    } else if (topo.ramTotal) {
      memNote = `Unified memory: GPU and RAM share this PC's ${fmt(topo.physicalTotal / GIB, 0)} GB memory (${fmt(inMemGb, 1)} GB held by experts now${cachePart}).`;
    } else {
      memNote = `Unified memory: GPU and RAM share the same physical memory${cachePart}.`;
    }
  } else if (topo.mode === "mixed") {
    const cachePart = rKind === "cache" && ru > 0 ? " File-cached experts can be dropped by the OS and re-read from the SSD." : "";
    memNote = `Mixed GPUs: discrete card VRAM is separate; the built-in GPU shares system RAM.${cachePart}`;
  } else if (rKind === "cache" && ru > 0) {
    memNote = "File-cached experts live in the OS page cache, not pinned RAM: the OS can drop them under memory pressure and re-read them from the SSD.";
  }
  const tip = tierTip(n, eng, {stale, disk, helper});
  const pc = (x) => (100 * x) / total;
  return html`<section class=${`card${stale ? " is-stale" : ""}`} aria-label="Where the experts live">
    <div class="card__head"><span class="card__title">${helper ? "Primary cache and RAM backing" : "Where the experts live"}</span>
      <span class="card__sub">${age == null ? ((hy4 || q4Gpu || ncGpu) ? `${fmt(total)} routed experts · no answer yet` : "")
        : stale ? `last reading ${ago(age)} ago, from the last answer` : `live · ${fmt(total)} routed experts`}</span></div>
    <div class="tierbar" role="img" aria-label=${hy4 ? `${fmt(pc(vu), 0)}% of the experts in VRAM, ${fmt(pc(ru), 0)}% in RAM, computed on the CPU`
      : `${fmt(pc(vu), 0)}% of the experts in ${vramLabel}, ${fmt(pc(ru), 0)}% in ${ramLabel}, ${fmt(pc(disk), 0)}% on the SSD only`}>
      <span class="tierbar__vram" style=${`flex-grow:${vu}`}></span><span class="tierbar__ram" style=${`flex-grow:${ru}`}></span>
      <span class="tierbar__disk" style=${`flex-grow:${disk}`}></span></div>
    ${hy4 ? html`<div class="legend">
      <span><i class="sw sw--vram"></i>VRAM <b class="num">${fmt(vu)}</b></span>
      <span><i class="sw sw--ram"></i>RAM, computed on the CPU <b class="num">${fmt(ru)}</b></span></div>` : html`<div class="legend">
      <span><i class="sw sw--vram"></i>${vramLabel} <b class="num">${fmt(vu)}${vramGb == null ? "" : ` · ${fmt(vramGb, 1)} GB`}</b></span>
      <span><i class="sw sw--ram"></i>${ramLabel} <b class="num">${fmt(ru)}${ramGb == null ? "" : ` · ${fmt(ramGb, 1)} GB`}</b></span>
      <span><i class="sw sw--disk"></i>SSD only <b class="num">${fmt(disk)}${diskGb == null || disk == 0 ? "" : ` · ${fmt(diskGb, 1)} GB`}</b></span></div>`}
    <div class=${`tiles${set.length === 4 ? " tiles--4" : ""}`}>
      ${set.map((x) => {
        const v = n[x.key];
        let sub = x.sub, tip = null;
        if (x.key === "engram_ms" && eng && eng.engram_lookups) sub = `${fmt(+eng.engram_lookups)} n-gram lookups a token`;
        if (x.key === "engram_ms" && n.eg_lookup_rows > 0) {   // (its host cache, #522: the share found in RAM)
          sub += ` · ${fmt((100 * (n.eg_lookup_hits || 0)) / n.eg_lookup_rows, 0)}% from its RAM cache`;
          tip = `N-gram memory's RAM cache: ${fmt(n.eg_cache_rows || 0)} of ${fmt(n.eg_cache_cap || 0)} rows held; ` +
                `${fmt(n.eg_lookup_rows)} lookups since the start, ${fmt(n.eg_lookup_hits || 0)} found in RAM, ` +
                `${fmt(n.eg_lookup_reads || 0)} read from the SSD`;
        }
        if ((x.key === "disk" || x.key === "ram_fetch") && v == null && ds4) sub = "not measured on this system";
        // (Inkling 2's mode A - lane parity off: drafting, the split - has no CPU lane: every expert runs on a GPU)
        if (x.key === "cpu" && eng && eng.engine_kind === "ik2" && eng.lane === 0) sub = "no CPU lane in this mode: every expert runs on a GPU";
        return html`<div class="tile" title=${tip}><span class="stat__label">${x.label}</span>
          <${Num} v=${v == null ? null : fmt(v, x.digits)} unit=${x.unit}/>
          <span class="tile__sub">${stale ? "last answer: " : ""}${sub}</span>
          <${Spark} values=${(h[x.key] || []).map((y) => (y == null ? 0 : y))} tone=${x.tone || ""}/></div>`;
      })}
    </div>
    ${helper ? html`<p class="card__note">${n.helper_dead ? "Helper unavailable; its selections fall back to the CPU."
      : `Helper GPU: ${fmt(helperHeld)} profiled cached experts${n.helper == null ? "" : ` · ${fmt(n.helper, 2)} selections / evaluated token`}.`}
      The bar shows primary VRAM and RAM backing. The helper pool is separate; CPU backing remains available for fallback.</p>` : null}
    ${memNote ? html`<p class="card__note">${memNote}</p>` : null}
    ${tip ? html`<p class="card__note">${tip}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ what fills the GPUs (/metrics gpu_map)
// a row a GPU, its bar the whole card; with several, the parts' colours once above the rows with their GB over all of
// them, each row's load, power, temperature and PCIe link under its bar, and a row opened (a click) shows its parts with a
// sentence each - one GPU: its row, opened (the hardware cards have its readings).  No VRAM lines: NVML's memory, from five
const GPU_PARTS = [
  {key: "weights", label: "Model weights"}, {key: "kv", label: "KV cache"}, {key: "act", label: "Activations"},
  {key: "prompt", label: "Prompt buffers"}, {key: "tp", label: "Tensor parallel"},
  {key: "drafter", label: "Drafter"}, {key: "pool", label: "Expert pool"}, {key: "helper", label: "Helper experts"},
  {key: "vision", label: "Vision encoder"},
  {key: "rest", label: "CUDA and the rest"}, {key: "other", label: "Other programs"},
];
const GPU_PLAIN_FROM = 5;
const gpuKey = (g) => String(g.index != null ? g.index : `d${g.dev}`);
const gpuLabel = (g) => `GPU ${g.index ?? g.dev}`;
export const gpuName = (g) => {
  const raw = g.name || "";
  const short = raw.replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon (?=[A-Za-z])/, "");
  return short || raw;
};
export function gpuRestLabel(m, g = null) {
  const gname = String((g && g.name) || "");
  if (/\b(AMD|Radeon)\b/i.test(gname)) return "HIP and the rest";
  if (/\bIntel\b/i.test(gname)) return "SYCL and the rest";
  if (/\b(NVIDIA|GeForce|RTX|GTX|Tesla|Quadro|A100|H100|H200|B200|L40|V100)\b/i.test(gname)) return "CUDA and the rest";
  const be = String(((m || {}).hardware_static || {}).gpu_backend || ((m || {}).engine || {}).backend || "").toLowerCase();
  if (be === "hip" || be === "amd") return "HIP and the rest";
  if (be === "intel" || be === "sycl") return "SYCL and the rest";
  if (be === "cuda" || be === "nvidia") return "CUDA and the rest";
  const name = String(((m || {}).hardware_static || {}).gpu_name || "");
  if (/\b(AMD|Radeon)\b/i.test(name) && !/\b(NVIDIA|GeForce|RTX)\b/i.test(name)) return "HIP and the rest";
  if (/\bIntel\b/i.test(name) && !/\b(NVIDIA|GeForce|RTX)\b/i.test(name)) return "SYCL and the rest";
  return "CUDA and the rest";
}
export function gpuLinkLabel(r) {
  if (!r) return null;
  if (r.integrated) return "Built-in";
  const gen = r.pcie_gen_max || r.pcie_gen;
  if (!gen) return null;
  const width = r.pcie_width ? ` x${r.pcie_width}` : "";
  const mb = r.pcie_rx_mb == null ? "" : ` · ${rate(r.pcie_rx_mb)}`;
  if (r.pcie_tb) {
    const tb = r.pcie_tb_gen ? `Thunderbolt ${r.pcie_tb_gen}` : "Thunderbolt";
    return `${tb} · Gen${gen}${width}${mb}`;
  }
  return `PCIe Gen${gen}${width}${mb}`;
}
const gpuGb = (b) => `${gb(b, b < GIB ? 2 : 1)} GB`;
const gpuList = (gs) => gs.length === 1 ? gpuLabel(gs[0])
  : `GPUs ${gs.slice(0, -1).map((g) => g.index ?? g.dev).join(", ")} and ${gs[gs.length - 1].index ?? gs[gs.length - 1].dev}`;
// the layers a GPU holds: the GLM engine's VRAM lines say [first, end), DeepSeek's and MiniMax's (maya-ds4, maya-mm3)
// [first, last]
const dsparkEngine = (eng) => eng.engine_kind === "ds4" || eng.engine_kind === "mm3";
function gpuLayers(g, eng) {
  if (!g.layers) return "";
  const [a, b] = g.layers, last = dsparkEngine(eng) ? b : b - 1;
  return a < 0 || last < a ? "" : last > a ? `layers ${a}–${last}` : `layer ${a}`;
}
// the KV cache streams from RAM only beyond its VRAM window (DeepSeek's engine: a window as long as the context)
const kvWindow = (eng, ctx) => (+eng.kv_resident > 0 && +eng.kv_resident < ctx ? +eng.kv_resident : 0);
function gpuSegs(g, eng, restLabel = "CUDA and the rest") {
  const p = g.parts || {}, draft = eng.dflash ? "DFlash2" : +eng.mtp ? "MTP" : dsparkEngine(eng) ? "DSpark" : "";
  return GPU_PARTS.filter((d) => (p[d.key] || 0) > 0 || d.key === "pool" || d.key === "kv")
    .map((d) => ({key: d.key, bytes: p[d.key] || 0,
                  label: d.key === "drafter" && draft ? `Drafter (${draft})` : d.key === "rest" ? restLabel : d.label}))
    .concat([{key: "free", label: "Free", bytes: g.free || 0}]);
}
// a GPU's readings under its bar: load, power, temperature (warm from 80 °C, hot from 87) and link (PCIe, TB or built-in)
function GpuStats({r}) {
  if (!r) return null;
  const gen = r.pcie_gen_max || r.pcie_gen, mb = r.pcie_rx_mb;
  const width = r.pcie_width ? ` x${r.pcie_width}` : "";
  const heat = r.temp >= 87 ? "is-hot" : r.temp >= 80 ? "is-warm" : "";
  const link = r.integrated ? html`<span><b>Built-in</b></span>`
    : gen && r.pcie_tb ? html`<span><b>${r.pcie_tb_gen ? `Thunderbolt ${r.pcie_tb_gen}` : "Thunderbolt"}</b> · Gen${gen}${width}${mb == null ? "" : ` · ${rate(mb)}`}</span>`
    : gen ? html`<span>PCIe <b>Gen${gen}</b>${width}${mb == null ? "" : ` · ${rate(mb)}`}</span>` : null;
  return html`<span class="gpustat num">
    ${r.util != null ? html`<span><b>${fmt(r.util)}%</b> load</span>` : null}
    ${r.power != null ? html`<span><b>${fmt(r.power)}</b>${r.power_limit ? ` / ${fmt(r.power_limit)}` : ""} W</span>` : null}
    ${r.temp != null ? html`<span class=${heat}><b>${fmt(r.temp)}</b> °C</span>` : null}
    ${link}</span>`;
}
function gpuDetail(g, segs, m) {
  const eng = m.engine || {}, live = m.live || {}, last = (m.requests || [])[0];
  const ctx = g.ctx || eng.max_context || 0;
  const inUse = live.state !== "idle" ? (live.prompt_tokens || 0) + (live.generated || 0)
              : last ? (last.prompt_tokens || 0) + (last.output_tokens || 0) : 0;
  const sub = {
    weights: "attention, shared experts and the other dense tensors",
    kv: (kvWindow(eng, ctx) ? `${ctxfmt(kvWindow(eng, ctx))} of ${ctxfmt(ctx)} positions here, the rest in RAM` : `${ctxfmt(ctx)} positions`) +
        (inUse ? ` · ${kfmt(inUse)} in use` : "") + (g.kv_ram ? ` · ${gb(g.kv_ram)} GB pinned in RAM` : ""),
    act: "one token's working buffers",
    prompt: "a long prompt's chunks: their working buffers and the ring the CPU lane's experts stream through",
    tp: g.tp_n > 1 ? `the copies a group of ${g.tp_n} GPUs needs: the tensors each of them holds whole, and its layers' KV cache` : "",
    drafter: [g.drafter ? `weights ${gb(g.drafter, 2)} GB` : "", g.window ? `verify window ${gb(g.window, 2)} GB` : ""].filter(Boolean).join(" · "),
    pool: [g.slots ? `${fmt(g.slots)} expert slots` : "", g.borrow ? `prompts borrow up to ${gb(g.borrow)} GB of it` : ""].filter(Boolean).join(" · "),
    helper: "separate helper expert pool; CPU backing available for fallback",
    vision: g.vision_lent ? "the pool's tail, while it encodes" : g.vision_own ? "the vision tower, in the engine's process" : "its own process",
    rest: "the driver's reserve and context, conversation snapshots and small buffers",
    other: "processes that are not Maya's",
    free: (g.free || 0) < 1.5 * GIB ? "kept free for the driver and the sampler" : "unused",
    used: "",
  };
  return html`<div class="gpulegend">${segs.map((s) => html`<div class="gpulegend__item" data-k=${s.key}>
    <i class=${`sw${s.key === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${s.key})`}></i><span>${s.label}</span>
    <b class="num">${gpuGb(s.bytes)}</b><span class="gpulegend__sub">${sub[s.key] || ""}</span></div>`)}</div>`;
}
// Free VRAM the next start's expert pool can use.  A tensor-parallel group's members hold the same expert slots, so
// only the group's least free (tp_room, serve/gpu_map.py) grows them, counted once a group; a member's room beyond
// it stays idle - a restart gives no experts there, a DSpark block moved onto it (MAYA_DS4_DRAFT_DEV) can use it.
export function freeAdvice(frees, map, eng, where, pools, more) {
  const room = (g) => (g.tp_room != null ? Math.min(g.free, g.tp_room) : g.free);
  const grow = frees.filter((g) => room(g) >= 2 * GIB), idle = frees.filter((g) => g.free - room(g) >= 2 * GIB);
  const seen = new Set(), out = [];
  const n = grow.reduce((a, g) => { const k = g.tp_group ?? gpuKey(g); if (seen.has(k)) return a; seen.add(k); return a + more(g, room(g) - GIB); }, 0);
  if (grow.length) out.push(`${gb(grow.reduce((a, g) => a + room(g), 0))} GB of ${where(grow)} are free: a restart gives ${pools(grow)} about ${fmt(n)} more experts.`);
  if (idle.length) {
    const draft = eng.engine_kind === "ds4" && map.some((g) => (g.parts || {}).drafter > 0);
    out.push(`${gb(idle.reduce((a, g) => a + g.free - room(g), 0))} GB of ${where(idle)} sit idle: ` +
      `the members of a tensor-parallel group hold the same expert slots and ${idle.length > 1 ? "their partners are" : "its partner is"} full, so a restart gives no more experts there` +
      (draft ? `; moving DSpark drafter blocks onto ${idle.length > 1 ? "them" : "it"} (MAYA_DS4_DRAFT_DEV, see docs/SETTINGS.md) uses that room.` : "."));
  }
  return out.join(" ");
}
function GpuMap({m}) {
  const [open, setOpen] = useState(store.get("gpu-open", null));   // the row opened (several GPUs), remembered here
  const [focus, setFocus] = useState(null), [tip, setTip] = useState(null);
  const card = useRef(null);
  let map = m.gpu_map;
  const reads = (m.hardware || {}).gpus || [];
  const plain = !map || !map.length;   // (no VRAM lines: NVML's memory in use, from five GPUs)
  if (plain && reads.length >= GPU_PLAIN_FROM) {
    const names = ((m.hardware_static || {}).gpu_name || "").split(" + ");
    map = reads.map((r, i) => ({index: r.index, name: names.length === reads.length ? names[i] : "", total: r.mem_total || 0,
                                free: Math.max(0, (r.mem_total || 0) - (r.mem_used || 0)), parts: {used: r.mem_used || 0}}));
  }
  if (!map || !map.length) return null;
  const eng = m.engine || {}, live = m.live || {}, one = map.length === 1, fold = !one && !plain;
  const byIndex = Object.fromEntries(reads.map((r) => [String(r.index), r]));
  const rows = map.map((g) => ({g, key: gpuKey(g), read: one ? null : byIndex[String(g.index)],
                                segs: plain ? [{key: "used", label: "In use", bytes: g.parts.used}, {key: "free", label: "Free", bytes: g.free}] : gpuSegs(g, eng, gpuRestLabel(m, g))}));
  const isOpen = (r) => !plain && (one || r.key === open);
  const sum = (f) => map.reduce((a, g) => a + (f(g) || 0), 0);
  const total = sum((g) => g.total), used = sum((g) => g.total - (g.free || 0));
  const reading = live.state === "reading";
  // the key: each part's GB over all the GPUs
  const tot = {}, label = {};
  for (const r of rows) for (const s of r.segs) { tot[s.key] = (tot[s.key] || 0) + s.bytes; label[s.key] = s.label; }
  if (new Set(rows.map((r) => gpuRestLabel(m, r.g))).size > 1) label.rest = "Driver and the rest";
  // what is happening now: a prompt borrows the pools' tails, the vision encoder GPU 0's
  const vis = map.find((g) => g.vision_lent);
  const lentNow = reading ? sum((g) => !g.vision_lent && g.borrow > 0 && (g.parts || {}).pool > 0 ? Math.min(g.borrow, g.parts.pool) : 0) : 0;
  const now = vis ? `The vision encoder has ${gb(vis.parts.vision || vis.lendable)} GB of ${one ? "the" : `${gpuLabel(vis)}'s`} expert pool while it encodes.`
            : lentNow ? `Reading a prompt: the expert pool${one ? " lends" : "s lend"} it up to ${gb(lentNow)} GB (hatched).` : "";
  // advice: memory the expert pool could have at the next start
  const complete = eng.expert_slots && eng.experts && eng.expert_slots >= eng.experts;
  const more = (g, b) => (g.slots && g.parts.pool ? Math.max(0, Math.floor(b / (g.parts.pool / g.slots))) : 0);
  const where = (gs) => (one ? "this GPU" : gpuList(gs));
  const pools = (gs) => (one ? "the expert pool" : gs.length > 1 ? "their expert pools" : "its expert pool");
  // A dedicated helper (or drafter-only device) has no primary pool to grow on restart.
  const hasPrimaryPool = (g) => g.slots > 0 && (g.parts.pool || 0) > 0;
  const others = complete || plain ? [] : map.filter((g) => hasPrimaryPool(g) && (g.parts.other || 0) >= 0.5 * GIB);
  const frees = complete || plain ? [] : map.filter((g) => hasPrimaryPool(g) && !g.vision_lent && (g.free || 0) >= 2 * GIB);
  let advice = "";
  if (others.length) {
    const b = others.reduce((a, g) => a + g.parts.other, 0), n = others.reduce((a, g) => a + more(g, g.parts.other), 0);
    advice = `Other programs hold ${gb(b)} GB on ${where(others)}: with them closed, a restart gives ${pools(others)} about ${fmt(n)} more experts.`;
  } else if (frees.length) {
    advice = freeAdvice(frees, map, eng, where, pools, more);
  }
  const pick = (k) => { const v = open === k ? null : k; setOpen(v); store.set("gpu-open", v); };
  const move = (e, r) => {
    const seg = e.target.closest(".gpubar__seg");
    const s = seg && r.segs.find((x) => x.key === seg.dataset.k);
    setFocus(s && s.key !== "free" ? s.key : null);
    if (!s) { setTip(null); return; }
    const c = card.current.getBoundingClientRect(), bar = seg.parentElement.getBoundingClientRect();
    setTip({x: Math.min(Math.max(e.clientX - c.left, 130), c.width - 130), y: bar.top - c.top,
            text: `${rows.length > 1 ? `${gpuLabel(r.g)} · ` : ""}${s.label} · ${gpuGb(s.bytes)} · ${fmt((100 * s.bytes) / (r.g.total || 1), 1)}% of the card`});
  };
  return html`<section ref=${card} class=${`card gpumap${one ? " is-one" : ""}`} aria-label=${plain ? "GPUs" : one ? "What fills the GPU" : "What fills the GPUs"}>
    <div class="card__head"><span class="card__title">${plain ? "GPUs" : one ? "What fills the GPU" : "What fills the GPUs"}</span>
      <span class="card__sub">${[one ? "" : `${map.length} GPUs`, `${gb(used)} of ${gb(total, 0)} GB in use`,
                                 map.some((g) => g.measured === "start") ? "as measured at the start" : ""].filter(Boolean).join(" · ")}</span></div>
    ${one || plain ? null : html`<div class="legend legend--sm" onPointerLeave=${() => setFocus(null)}>
      ${GPU_PARTS.map((d) => d.key).concat(["free"]).filter((k) => tot[k] > 0).map((k) => html`
        <span class="legend__item" onPointerOver=${() => setFocus(k === "free" ? null : k)}>
          <i class=${`sw${k === "free" ? " sw--free" : ""}`} style=${`--gm-c:var(--gm-${k})`}></i>${label[k]} <b class="num">${gpuGb(tot[k])}</b></span>`)}</div>`}
    <div class="gpurows" data-focus=${focus || undefined} onPointerLeave=${() => { setFocus(null); setTip(null); }}>
      ${rows.map((r) => {
        const g = r.g, p = g.parts || {}, o = isOpen(r);
        const lent = reading && !g.vision_lent && g.borrow > 0 && p.pool > 0 ? Math.min(100, (100 * g.borrow) / p.pool) : 0;
        const line = html`
          <span class="gpurow__name"><b>${gpuLabel(g)}</b><span>${[gpuName(g), gpuLayers(g, eng)].filter(Boolean).join(" · ")}</span></span>
          <span class="gpurow__track"><span class="gpubar" role="img" onPointerMove=${(e) => move(e, r)}
              aria-label=${`${gpuLabel(g)}: ` + r.segs.map((s) => `${s.label} ${gpuGb(s.bytes)}`).join(", ")}>
              ${r.segs.map((s) => html`<span class="gpubar__seg" data-k=${s.key} style=${`--gm-c:var(--gm-${s.key});flex-grow:${s.bytes / (g.total || 1)}`}>
                ${s.key === "pool" ? html`<i class="gpubar__lent" style=${`width:${lent}%`}></i>` : null}</span>`)}</span>
            ${one ? null : html`<${GpuStats} r=${r.read}/>`}</span>
          <span class="gpurow__used num"><b>${gb(Math.max(0, g.total - (g.free || 0)))}</b><span> / ${gb(g.total, 0)} GB</span>
            ${fold ? html`<${Icon} name="chevron" sm cls=${o ? "chev" : "chev is-closed"}/>` : null}</span>`;
        return html`<div class=${`gpurow${o ? " is-open" : ""}`} key=${r.key}>
          ${fold ? html`<button type="button" class="gpurow__line" aria-expanded=${String(o)} onClick=${() => pick(r.key)}>${line}</button>`
                 : html`<div class="gpurow__line">${line}</div>`}
          ${o ? html`<div class="gpurow__detail">${gpuDetail(g, r.segs, m)}</div>` : null}</div>`;
      })}
    </div>
    ${now ? html`<p class="card__note">${now}</p>` : null}
    ${advice ? html`<p class="card__note card__note--tip">${advice}</p>` : null}
    ${tip ? html`<div class="gputip" role="tooltip" style=${`left:${tip.x}px;top:${tip.y}px`}>${tip.text}</div>` : null}
  </section>`;
}

// ------------------------------------------------------------------ the hardware cards
const METRICS = [
  {key: "gpu", label: "GPU active", unit: "%", series: "gpu_util", max: 100,
   tip: "NVIDIA's counter: the share of time any GPU kernel is running. While Maya answers it reads 100% - between bursts of work the GPU waits (inside a kernel) for experts from RAM and the CPU. Power shows how hard it really works."},
  {key: "vram", label: "VRAM", series: "gpu_mem_used"},
  {key: "power", label: "Power", unit: "W", series: "gpu_power"},
  {key: "temp", label: "GPU temp", unit: "°C", series: "gpu_temp", tone: "warn"},
  {key: "pcie", label: "PCIe", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", unit: "%", series: "cpu", max: 100},
  {key: "cputemp", label: "CPU temp", unit: "°C", series: "cpu_temp", max: 100, tone: "warn"},
  {key: "ram", label: "System RAM", series: "ram_used", tone: "info",
   tip: "The memory programs use. The file cache is not counted: model files the system keeps in RAM after a read (the n-gram table among them) are given back whenever a program needs the memory."},
  {key: "disk", label: "Disk read", series: "disk_read_mb", tone: "info",
   tip: "What the drives read this second. A file the system already holds in RAM (its file cache) needs no read, so a model or n-gram table read before shows 0."},
];
function Hardware({m, gpuEach}) {
  const hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  // the total (or the mean / the hottest) and its history; with several GPUs the line under it has every GPU's own value -
  // unless the GPU card's rows have them (gpuEach), each figure shown once
  const gpus = hw.gpus || [];
  const multi = gpus.length > 1, each = multi && !gpuEach;
  const per = (f) => gpus.map((g) => `GPU ${g.index} ${f(g)}`.replace(/ /g, " ")).join(" · ");
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  const link = (g) => g.integrated ? "Built-in"
    : g.pcie_tb ? `${g.pcie_tb_gen ? `TB${g.pcie_tb_gen}` : "TB"} Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`
    : `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const sameLink = gpus.every((g) => link(g) === link(gpus[0]));
  const tbLabel = hw.gpu_pcie_tb ? (hw.gpu_pcie_tb_gen ? `Thunderbolt ${hw.gpu_pcie_tb_gen}` : "Thunderbolt") : "";
  const big = hw.disk_read_mb != null && hw.disk_read_mb >= 1000;
  const limN = gpus.filter((g) => g.power_limit != null).length;
  const topo = memoryTopology(m);
  const vramUnifiedSub = topo.mode === "unified" ? (topo.carveOut ? "unified carve-out" : "shared with system RAM") : "";
  const ramUnifiedSub = topo.mode === "unified" && !topo.carveOut ? "includes GPU memory" : "";
  const v = {
    gpu: [hw.gpu_util == null ? null : fmt(hw.gpu_util), "%", each ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : multi ? `mean of ${gpus.length} cards` : st.gpu_name || ""],
    vram: [hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
           each ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`)) : [multi ? `${gpus.length} cards` : "", vramUnifiedSub, eng.expert_slots ? `${fmt(eng.expert_slots)} experts cached` : ""].filter(Boolean).join(" · ")],
    temp: [hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C", each ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : multi ? `hottest of ${gpus.length} cards` : ""],
    power: [hw.gpu_power == null ? null : fmt(hw.gpu_power), "W",
            each ? per((g) => (g.power == null ? "–" : `${fmt(g.power)}${g.power_limit ? `/${fmt(g.power_limit)}` : ""} W`))
                 : hw.gpu_power_limit ? `of ${fmt(hw.gpu_power_limit)} W limit${multi ? (limN === gpus.length ? ` (all ${gpus.length} cards)` : ` (${limN} of ${gpus.length} cards)`) : ""}` : ""],
    pcie: !gen && hw.gpu_integrated
      ? ["Built-in", "", "shared memory"]
      : [gen ? `Gen${gen}` : null, hw.gpu_pcie_width ? `x${hw.gpu_pcie_width}` : "",
         each ? per((g) => `${sameLink ? "" : `${link(g)} `}${g.pcie_rx_mb == null ? "" : rate(g.pcie_rx_mb)}`.trim())
              : [tbLabel, hw.gpu_pcie_rx_mb == null ? "" : `to GPU ${rate(hw.gpu_pcie_rx_mb)}` + (hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? ` · idle Gen${hw.gpu_pcie_gen}` : "")].filter(Boolean).join(" · ")],
    cpu: [hw.cpu == null ? null : fmt(hw.cpu), "%", st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : ""],
    cputemp: [hw.cpu_temp == null ? null : fmt(hw.cpu_temp), "°C", hw.cpu_temp == null ? "no CPU sensor" : "the hottest sensor"],
    ram: [hw.ram_used == null ? null : gb(hw.ram_used), hw.ram_total ? `/ ${gb(hw.ram_total, 0)} GB` : "GB", [ramUnifiedSub, eng.ram_gb ? `${fmt(+eng.ram_gb, 1)} GB pinned for experts` : ""].filter(Boolean).join(" · ")],
    disk: hw.disk_read_mb == null ? [null, "", st.psutil ? "" : "needs psutil (setup installs it)"]
      : [big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), big ? "GB/s" : "MB/s",
         hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`],
  };
  const nonNvidia = gpuRestLabel(m) !== "CUDA and the rest";
  const tipOf = (x) => (x.key === "gpu" && nonNvidia
    ? "The GPU's busy counter: the share of time any GPU kernel is running. While Maya answers it may read 100% while waiting for experts from RAM or the CPU. Power shows how hard it really works."
    : x.tip);
  const max = {vram: hw.gpu_mem_total, temp: 90, power: hw.gpu_power_limit, ram: hw.ram_total};
  return html`<h2 class="mon__h2">Hardware</h2>
    <div class="hw">${METRICS.map((x) => html`<div class="card hw__card" title=${tipOf(x)}>
      <span class="stat__label">${x.label}</span><${Num} v=${v[x.key][0]} unit=${v[x.key][1]}/>
      <span class=${`hw__sub${each && ["gpu", "vram", "temp", "power", "pcie"].includes(x.key) ? " is-each" : ""}`}>${v[x.key][2]}</span>
      <${Spark} values=${h[x.series]} max=${x.max || max[x.key]} tone=${x.tone || ""}/></div>`)}</div>`;
}

// ------------------------------------------------------------------ recent requests
const API_NAMES = {web: "Chat", openai: "OpenAI", anthropic: "Anthropic"};
const FINISH = {stop: ["ok", "Done"], length: ["ok", "Max tokens"], cancel: ["warn", "Stopped"], disconnect: ["warn", "Closed"], error: ["danger", "Error"]};
const promptText = (body) => {
  const p = body?.prompt;
  if (!p) return "";
  if (p.text != null) return p.text;
  return `${p.head || ""}\n\n… ${p.text_truncated ? "excerpt text limited; " : ""}${fmt(p.omitted)} tokens omitted …\n\n${p.tail || ""}`;
};
function totalsLine(t, lg = {}) {
  if (!t || !t.requests) return "";
  // the loop guard: the loops it saw and what it did about them (/metrics' maya:loop_guard_* counters, here only; the
  // request rows say where), or that it is off
  const did = [[lg.penalised, "cut with a short penalty"], [lg.thinking_closed, "closed the thinking"],
               [lg.stopped, "ended the answer"]].filter(([n]) => n > 0).map(([n, s]) => `${fmt(n)} ${s}`);
  // (and across turns: a tool call made again and again with the same result, a note after it)
  const tools = [lg.tool_repeats ? `${fmt(lg.tool_repeats)} repeated tool call${lg.tool_repeats === 1 ? "" : "s"} noted` : "",
                 lg.tool_blocked ? `${fmt(lg.tool_blocked)} blocked` : "",
                 lg.kept_going ? `${fmt(lg.kept_going)} kept going` : "",
                 lg.collapsed ? `${fmt(lg.collapsed)} prompt${lg.collapsed === 1 ? "" : "s"} without the repeats` : ""]
    .filter(Boolean).join(", ");
  const loops = lg.detected ? ` · loop guard: ${fmt(lg.detected)} loop${lg.detected === 1 ? "" : "s"} seen${did.length ? ` (${did.join(", ")})` : ""}${tools ? `, ${tools}` : ""}`
              : tools ? ` · loop guard: ${tools}` : lg.on === false ? " · loop guard off" : "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  // (every request's tokens over all their time: a mean over the requests, not the last one's - Throughput's figures)
  const pSpeed = t.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (t.prompt_ms / 1000))} tok/s overall` : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? ` at ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s overall` : "";
  // (the requests' count is the hero's Requests served)
  return `Since ${since}: ${fmt(read)} prompt tokens read${pSpeed} (${fmt(t.reused)} reused) · ${fmt(t.output_tokens)} written${oSpeed}${loops}`;
}
function Requests({m}) {
  const requests = m.requests || [], kept = m.requests_kept == null ? requests.length : m.requests_kept;
  const rows = requests.slice(0, reqAll.on ? requests.length : 12);
  const live = [...(m.queued || []), ...(m.inflight || [])];
  const open = (id) => reqOpen.id === id;
  const toggle = (r) => () => {
    if (open(r.id)) { closeRequestPrompt(); } else { loadRequestPrompt(r.id); }
  };
  const promptButton = (r) => html`<button type="button" class="btn btn--ghost btn--sm reqrow__toggle"
    aria-expanded=${String(open(r.id))} aria-controls=${`req-prompt-${r.id}`} onClick=${(e) => { e.stopPropagation(); toggle(r)(); }}>
    ${open(r.id) ? "Hide prompt" : "View prompt"}</button>`;
  const switchTime = (r) => r.switch_s > 0 ? html`<small class="reqrow__switch" title="Time held during model teardown and loading (excludes draining active requests)">Switch ${fmt(r.switch_s, 1)} s</small>` : null;
  const loadTime = (r) => r.load_s > 0 || r.load_phase === "cold_load" ? html`<small class="reqrow__switch" title="Time spent loading an unloaded model before reading the prompt">Load ${fmt(r.load_s, 1)} s</small>` : null;
  const promptRow = (r, key) => open(r.id) ? html`<tr class="reqrow__prompt" key=${key}><td colspan="10" id=${`req-prompt-${r.id}`}>
            <div class="reqrow__prompt-head"><b>Request prompt</b><span>${r.model || ""}</span></div>
            ${reqOpen.state === "loading" ? html`<span class="muted small">Fetching prompt…</span>`
              : reqOpen.body && reqOpen.body.error ? html`<span class="badge badge--danger">${reqOpen.body.error}</span>`
              : reqOpen.body?.state === "model_queue" ? html`<p class="muted small">The prompt will appear once the request reaches its model.</p>`
              : html`<pre class="reqrow__pre">${promptText(reqOpen.body)}</pre>`}
          </td></tr>` : null;
  return html`<section class="card" aria-label="Recent requests">
    <div class="card__head"><span class="card__title">Recent requests</span>
      ${kept > 12 ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => { reqAll.on = !reqAll.on; emit(); }}>
        ${reqAll.on ? "Show fewer" : `Show all ${kept}`}</button>` : null}</div>
    <div class=${`table-wrap${reqAll.on ? " is-all" : ""}`}><table class="table num">
      <thead><tr><th class="l">Time</th><th class="l">Status</th><th class="l">Model</th><th>Prompt</th><th title="Prompt tokens the conversation cache already held">Reused</th>
        <th title="Prompt tokens read per second (the reused ones not counted)">Prefill</th><th>Output</th>
        <th title="Answer tokens written per second">Decode</th><th title="While writing the answer: the share of the routed experts that were already in VRAM">VRAM hit</th><th>Took</th></tr></thead>
      <tbody>
        ${live.map((r) => {
          const modelQueue = r.state === "model_queue";
          const queued = modelQueue || r.state === "queued";
          const loading = modelQueue && r.load_phase === "cold_load" &&
            (!r.model || !m.swap?.target_model || r.model === m.swap.target_model);
          return [
            html`<tr class=${`reqrow${open(r.id) ? " is-open" : ""}`} key=${`l${r.id}`} title="Click to see the prompt"
                  onClick=${toggle(r)}><td class="l">–</td><td class="l nowrap"><span class=${`badge badge--${queued ? "warn" : "info"}`}>${loading ? "Loading model" : modelQueue ? "Admission queue" : queued ? "Queued" : r.phase || r.state}</span>
                ${r.api ? html` <span class="muted small">${API_NAMES[r.api] || r.api}</span>` : null}</td>
              <td class="l" title=${r.model || null}>${r.model || "–"}</td><td>${r.prompt_tokens == null ? "–" : fmt(r.prompt_tokens)}${promptButton(r)}</td><td>–</td><td>–</td>
              <td title=${queued ? null : `of max ${r.max_tokens == null ? "?" : r.max_tokens}`}>${queued ? "–" : fmt(r.output_tokens)}</td>
              <td class="strong">${queued ? "–" : fmt(r.decode_tok_s, 1)}</td><td>–</td>
              <td>${loading ? null : queued ? `Waiting ${fmt(r.waited_s, 1)} s` : `${fmt(r.elapsed_s, 1)} s`}${switchTime(r)}${loadTime(r)}</td></tr>`,
            promptRow(r, `lp${r.id}`),
          ];
        })}
        ${rows.length ? rows.map((r) => {
        const [tone, text] = FINISH[r.finish] || ["muted", r.finish || "–"];
        const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
        const pre = r.prefill_tok_s != null ? r.prefill_tok_s
          : r.prompt_ms > 0 && r.prompt_tokens > (r.reused || 0) ? (r.prompt_tokens - (r.reused || 0)) / (r.prompt_ms / 1000) : null;
        // (the row is the button: clicking it shows the request's prompt, a second click folds it away)
        return [
          html`<tr class=${`reqrow${open(r.id) ? " is-open" : ""}`} key=${`r${r.id}`} title="Click to see the prompt"
                onClick=${toggle(r)}><td class="l">${t}</td><td class="l nowrap"><span class=${`badge badge--${tone}`}>${text}</span>
            ${r.api ? html` <span class="muted small">${API_NAMES[r.api] || r.api}</span>` : null}
            ${r.loop_guard && r.loop_guard.length   /* (what the loop guard did in this answer: on hover) */
              ? html` <span class="badge badge--warn" title=${r.loop_guard.join("\n")}>Loop guard</span>` : null}</td>
          <td class="l" title=${r.model || null}>${r.model || "–"}</td><td>${fmt(r.prompt_tokens)}${promptButton(r)}</td><td>${fmt(r.reused)}</td><td>${fmt(pre)}</td><td>${fmt(r.output_tokens)}</td>
          <td class="strong">${fmt(r.decode_tok_s, 1)}</td><td>${r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%`}</td>
          <td>${fmt(r.duration_s, 1)} s${switchTime(r)}${loadTime(r)}</td></tr>`,
          promptRow(r, `p${r.id}`),
        ];
      }) : (live.length ? null : html`<tr><td colspan="10" class="l muted">No requests yet</td></tr>`)}</tbody>
    </table></div>
    ${m.totals && m.totals.requests ? html`<p class="card__note">${totalsLine(m.totals, m.loop_guard || {})}</p>` : null}
  </section>`;
}

// ------------------------------------------------------------------ the page
export function MonitorPage() {
  const m = S.metrics;
  const st = status(true), phone = isPhone();
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", "Report copied", "Paste it into a GitHub issue - read it first."); }
    catch (e) { toast("error", "No report", e.message, 5000); }
  };
  // the GPU card's rows carry each GPU's readings (several GPUs): the hardware cards then keep their totals
  const reads = (m && (m.hardware || {}).gpus) || [];
  const rowsN = (m && m.gpu_map && m.gpu_map.length) || (reads.length >= GPU_PLAIN_FROM ? reads.length : 0);
  const gpuEach = rowsN > 1 && reads.length > 1;
  return html`<main class="mon">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Monitor</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page">
      <div class="mon__head">
        <div><h1>Monitor</h1><p>The model, its experts and this machine, live.</p></div>
        <div class="mon__acts"><span class=${`pill pill--${st.tone}`} role="status"><i class="status__dot"></i>${st.text}</span>
          <button type="button" class="btn btn--secondary btn--sm" onClick=${copy}><${Icon} name="report" sm/>Copy report</button></div>
      </div>
      ${m ? html`
        <${Banners} m=${m}/>
        <div class="mon__top"><${Throughput} m=${m}/><${RightNow} m=${m}/></div>
        <${ContextCard} m=${m}/>
        <${Tiers} t=${m.tiers} eng=${m.engine || {}} hw=${m.hardware || {}} gpuMap=${m.gpu_map}/>
        <${GpuMap} m=${m}/>
        <${Hardware} m=${m} gpuEach=${gpuEach}/>
        <${Requests} m=${m}/>`
      : html`<div class="card mon__wait">${S.conn === "down" ? "The server is not reachable. It may be starting, or stopped."
                                        : S.conn === "key" ? "This server needs its API key: add it in Settings › Connect your tools."
                                        : "Waiting for the first reading…"}</div>`}
    </div></div>
  </main>`;
}
