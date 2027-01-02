// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/server.js - what the page asks the server: its health (the model, its defaults), the live metrics every
// second, the MCP servers, the context size and port (each a restart), the update, the shared settings and the report.
import {t} from "./i18n.js";
import {authedFetch, getSessionToken, hasControl, isDisconnected, requestJson, api, ctxfmt, esc, fmt, headers} from "./lib.js";
const auth = {fetch: authedFetch};
import {modelName, S as store, emit as notify, DEFAULTS, P, PENALTIES, S, THINKING, confirmDialog, emit, loadPrefs, modelId, newModelCheck, setFamily, toast} from "./state.js";

// ------------------------------------------------------------------ health: the model and its recommended settings
let onHealth = () => {};
export const whenHealth = (f) => { onHealth = f; };
export async function loadHealth() {
  try {
    const h = await (await auth.fetch("health")).json();
    if (hasControl()) {
      const doc = await api("api/models");
      const active = doc.models.find((m) => m.file === doc.active_file || m.running);
      Object.assign(h, {model: doc.active_model, model_label: active?.quant
        ? `${modelName(doc.active_model)} · ${active.quant}` : modelName(doc.active_model),
        defaults: doc.defaults, ablate: doc.ablate || h.ablate, images: doc.images, max_context: doc.max_context, max_text_file: doc.max_text_file,
        load_s: doc.load_s, load_phase: doc.load_phase, api_key: S.health.api_key});
    } else {
      h.api_key = true;
      const models = getSessionToken() ? await api("v1/models") : null;
      h.model = models?.data?.[0]?.id || "maya";
    }
    S.health = h;
    // the server's recommended settings for this model (its run config) replace the built-in defaults, and are what the
    // chat uses until its user picks settings of their own
    const d = h.defaults || {};
    setFamily(h.model, h.thinking_levels);
    if (THINKING.includes(d.reasoning_effort)) DEFAULTS.thinking = d.reasoning_effort;   // (the run config's level)
    if (d.temperature !== undefined) DEFAULTS.temperature = d.temperature;
    if (d.top_p !== undefined) DEFAULTS.top_p = d.top_p;
    if (d.temperature !== undefined || d.top_k !== undefined) DEFAULTS.top_k = d.top_k !== undefined ? d.top_k : 0;
    if (d.temperature !== undefined || d.min_p !== undefined) DEFAULTS.min_p = d.min_p !== undefined ? d.min_p : 0;
    const was = P.thinking;                        // (the level the empty chat on screen took from the defaults)
    const switched = newModelCheck();              // another model than last time: its own standard parameters
    loadPrefs();
    // ... made before the model was known: it starts at this model's default, as a change in Settings moves it
    if (S.current && !S.current.messages.length && (S.current.thinking === was || switched)) {
      S.current.thinking = P.thinking;
      S.current.thinkingFor = modelId();
    }
    if (switched) toast("info", `${h.model_label || h.model}: its own settings`, "A new model starts at its standard " +
                        "parameters and thinking level; change them in Settings › Chat defaults.", 6000);
    emit();
    onHealth();
    if (h.status === "reloading") watchReload();
    if (h.status === "updating" && !S.updateWatch) loadUpdate().then((u) => u && u.state && watchUpdate(u.state.to));
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ------------------------------------------------------------------ the live metrics (the Monitor, the status, the meter)
let fails = 0, mcpTick = 0;
export const reqAll = {on: false};
const history = {};
function remember(series, sample) {
  for (const [key, value] of Object.entries(sample)) {
    if (!Number.isFinite(value)) continue;
    const values = series[key] ||= [];
    values.push(value);
    if (values.length > 60) values.shift();
  }
}
export async function refreshMetrics() {
  if (!hasControl()) return null;
  const m = await (reqAll.on ? api("metrics?requests=all") : api("metrics"));
  if (!hasControl()) return null;
  m.engine = m.engine_info;
  m.history = history;
  remember(history, {...m.hardware, tok_s: m.live?.tok_s, prefill_tok_s_mean: m.live?.prefill_tok_s_mean});
  if (m.tiers?.now) {
    m.tiers.history = S.metrics?.tiers?.history || {};
    remember(m.tiers.history, m.tiers.now);
  }
  S.metrics = m;
  return m;
}
export async function poll() {
  try {
    if (hasControl()) {
      const m = await refreshMetrics();
      if (m) {
        S.conn = "ok";
        fails = 0;
        const mCtx = m.max_context || m.engine?.max_context || 0;
        if (S.health.model !== m.model || S.health.loaded !== m.load?.loaded || (mCtx > 0 && S.health.max_context !== mCtx)) await loadHealth();
      }
    } else {
      S.conn = getSessionToken() ? "forbidden" : "key";
      S.metrics = null;
      fails = 0;
    }
  } catch (e) {
    if (e && (e.status === 401 || e.status === 403)) {
      S.conn = e.status === 403 || getSessionToken() ? "forbidden" : "key";
      S.metrics = null;
      fails = 0;
    } else if (++fails >= 3) {
      S.conn = "down";
    }
  }
  if (!document.hidden) emit();
  if ((S.view === "monitor" || S.settings === "tools") && ++mcpTick % 10 === 0) loadMcp();
  setTimeout(poll, document.hidden ? 5000 : 1000);
}
globalThis.document?.addEventListener("visibilitychange", () => { if (!document.hidden) emit(); });

// ------------------------------------------------------------------ Monitor figures that are computed (unit-tested)
// The Speculation card: which drafters the engine runs with (the server's engine.speculation, empty: none) and how many of
// the tokens they drafted the model kept - live while an answer is written (the engine's STAT draft_acc / draft_off, the
// drafts since the request began), else the last answer's (its DONE line).  Three states, never a made-up 0%:
//   off      no drafter is configured, or the running request asked for none (spec=1)  -> "off", "off"
//   waiting  drafting is on, nothing drafted yet                                       -> the mode, "-"
//   kept     drafting is on and drafts were offered                                    -> the mode, "62% (124 of 200)"
export function speculationView(m, now = Date.now() / 1000) {
  const eng = (m && m.engine) || {}, live = (m && m.live) || {}, tn = m && m.tiers && m.tiers.now, last = ((m && m.requests) || [])[0];
  const modes = Array.isArray(eng.speculation) ? eng.speculation : null;
  if (modes == null) return {state: "none", name: null, text: ""};                  // (a server that does not say)
  const running = live.state === "generating";
  const reqOff = running ? !!live.spec_off : !!(last && last.spec_off);
  const off = modes.length === 0 || (running && !!live.spec_off);
  if (off) return {state: "off", name: "off", text: "off", pct: null};
  // the figures: this answer's while it is written (a reading from before it began is the last answer's: not this one's),
  // else the last answer's
  let acc = null, offered = null, pct = null;
  const since = running && live.elapsed_s != null ? now - live.elapsed_s - 1 : null;
  if (running) {
    if (tn && tn.time && (since == null || tn.time >= since) && now - tn.time <= 30) {
      if (tn.draft_off != null) { offered = +tn.draft_off; acc = +tn.draft_acc || 0; }
      else if (tn.drafts != null) pct = 100 * tn.drafts;                              // (an engine that gives the share only)
    }
  } else if (last && !reqOff && last.drafts_offered != null) {
    offered = +last.drafts_offered; acc = +last.drafts_accepted || 0;
  }
  const name = modes.join(" + ");
  if (reqOff && !running) return {state: "off", name, text: "off", pct: null};      // (the last answer asked for no drafting)
  if (offered != null && offered > 0) pct = 100 * acc / offered;
  if (pct == null) return {state: "waiting", name, text: "-", pct: null};
  const text = offered != null && offered > 0 ? `${fmt(pct, 0)}% (${fmt(acc)} of ${fmt(offered)})` : `${fmt(pct, 0)}%`;
  return {state: "kept", name, text, pct, accepted: acc, offered,
          short: `${fmt(pct, 0)}%`, detail: offered != null && offered > 0 ? `${fmt(acc)} of ${fmt(offered)} drafted` : ""};
}

// The requests in the engine now, one bar each (live.requests: the server's per-request live figures): each its own
// state and numbers - reading its prompt, writing with its phase, or waiting for its turn (queued, or between fair
// slices).  The server's single live fields follow the latest request, so when several answers run at once (--parallel)
// they switched between them (reading, writing, reading: in and out); a row per request keeps each bar still.  [] from
// an older server, or when nothing runs: the caller shows the one status as before.
export function liveRows(live = {}) {
  const rows = Array.isArray(live.requests) ? live.requests : [];
  const took = (s) => (s == null ? "" : s < 90 ? ` · ${fmt(s, s < 10 ? 1 : 0)} s` : ` · ${fmt(Math.floor(s / 60))} min ${fmt(s % 60)} s`);
  return rows.map((r, i) => {
    let label, tone = "accent", ptone = "accent", detail = "", pct = null;
    if (r.state === "reading") {
      label = "Reading"; tone = ptone = "info";
      if (r.prompt_total) {
        pct = (100 * (r.prompt_read || 0)) / r.prompt_total;
        detail = `${fmt(r.prompt_read || 0)} / ${fmt(r.prompt_total)} prompt tokens`;
      } else detail = `${fmt(r.prompt_tokens || 0)} prompt tokens`;
    } else if (r.state === "generating") {
      const phase = r.phase && r.phase !== "reading the prompt" ? r.phase : "";
      label = phase ? phase[0].toUpperCase() + phase.slice(1) : "Writing";
      pct = r.max_tokens ? Math.min(100, (100 * (r.generated || 0)) / r.max_tokens) : null;
      detail = `${fmt(r.generated || 0)} tokens${r.tok_s != null ? ` · ${fmt(r.tok_s, 1)} tok/s` : ""}${took(r.elapsed_s)}`;
    } else {                                          // (queued: waiting for its turn, or a fair slice)
      label = "Waiting"; tone = "muted"; detail = `for its turn${took(r.elapsed_s)}`;
    }
    return {id: r.id != null ? r.id : i, state: r.state, label, tone, ptone, pct, detail};
  });
}

// "Where the experts live": the experts in VRAM, in RAM and on the SSD only, each with its bytes (the engine's
// vram_gb / ram_gb / disk_gb; a count alone when an engine reports no bytes)
export function tierShares(n, eng = {}) {
  if (eng.engine_kind === "hy4") {   // (hy4's INFO: its routed experts and those in VRAM; the others in RAM, for the CPU)
    const total = Math.max(1, +eng.experts || 0), vu = Math.min(total, +eng.vram_slots || 0);
    return {vu, ru: total - vu, total, disk: 0, vramGb: null, ramGb: null, diskGb: null};
  }
  const ds4 = eng.engine_kind === "ds4";
  // Qwen4 and NemoChonk GPU placement comes from INFO until the corresponding STAT counts arrive.
  const q4Gpu = eng.engine_kind === "qwen4moe" && !qwen4moeOnCpu(eng);
  const ncGpu = eng.engine_kind === "nemochonk" && !nemochonkOnCpu(eng) && +eng.experts > 0 &&
                (eng.expert_slots != null || eng.ram_slots != null);
  const infoInit = q4Gpu || ncGpu;
  const q4VramInit = infoInit && n.vram_used == null;
  const q4RamInit = infoInit && n.ram_used == null;
  const vu = q4VramInit ? (+(eng.vram_slots ?? eng.expert_slots) || 0) : (n.vram_used || 0);
  const ru = q4RamInit ? (+eng.ram_slots || 0) : (n.ram_used || 0);
  const total = (ds4 ? vu + (n.cpu_n != null ? n.cpu_n : +eng.cpu_experts || 0) : eng.experts) || Math.max(1, vu + ru);
  const disk = Math.max(0, total - vu - ru);
  const gbOf = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
  const numOf = (x) => (x != null && x !== "" && Number.isFinite(+x) ? +x : null);
  return {vu, ru, total, disk,
          vramGb: gbOf(n.vram_gb) ?? (q4VramInit ? numOf(eng.vram_gb) : null),
          ramGb: gbOf(n.ram_gb) ?? (q4RamInit ? numOf(eng.ram_gb) : null),
          diskGb: gbOf(n.disk_gb) ??
                  (q4VramInit && q4RamInit ? numOf(eng.disk_gb) : null)};
}

// ------------------------------------------------------------------ MCP servers (GET /api/mcp)
// Tools from the MCP servers in the run config: the chat offers them to the model (opt-in per request, "maya_mcp":
// true, which only this page sends); Settings lists the servers and what they offer.
let mcpRetry = null;
export async function loadMcp() {
  try {
    S.mcp = await api("api/mcp");
  } catch (e) { return; /* an older server: no MCP */ }
  emit();
  clearTimeout(mcpRetry);                          // right after the start, servers may still be starting (npx downloads)
  if ((S.mcp.servers || []).some((s) => s.status === "starting")) mcpRetry = setTimeout(loadMcp, 3000);
}
export const mcpOn = () => P.mcp !== false && S.mcp.tools > 0;

// ------------------------------------------------------------------ the context size (a reload of the model)
export const GLM_KV_BYTES = 12288;   // GLM's attention cache per token (KV streaming keeps all of it in RAM)
// Qwen4-35B-A3B's (qwen4moe) attention cache a context token, from its GGUF's geometry: 10 attention layers (the
// other 30 keep a fixed-size state), each 2 KV heads x 256 for K and for V, and the sparse attention's 128-wide indexer
// key.  cpu: the CPU backend's - which keeps them in FP32 whatever --kv says, with 16 bytes a
// position for its cell and a quarter of a pooled key (src/qwen4moe/q4_backend_cpu.cpp: 47,376); f16 / q8: a GPU backend's, estimated with the MTP
// layer's cache and the pooled keys, until the server sends the engine's own (the Models page's m.qwen4moe_kv_bytes)
export const QWEN4MOE_KV_BYTES = {cpu: 47376, f16: 26048, q8: 15488};  // cpu: q4_backend_cpu.cpp kv_per_input (MTP off)
// NemoChonk-Nano-95B-A7B-Preview (nemochonk): 8 sparse-MQA attention layers + 1 MTP layer = 9 layers, each
// 1 KV head x 256 (K + V) + 128-wide indexer key.  cpu: FP32 in RAM; f16 / q8: VRAM
export const NEMOCHONK_KV_BYTES = {cpu: 23040, f16: 11520, q8: 6120};
// Include every active slot in the estimate. Auto caps the F16 cache at 512K,
// reserves enough for Q8 at the full length, and keeps the index keys in F16.
export function nemochonkKvPerToken(kv, parallel, mtp, n) {
  const layers = mtp ? 9 : 8;
  const row = kv === "auto" && n > 524288 ? 256 + Math.max(1024 * 524288 / n, 544)
    : (NEMOCHONK_KV_BYTES[kv === "f32" ? "cpu" : kv] || NEMOCHONK_KV_BYTES.f16) / 9;
  return row * layers * Math.max(1, +parallel || 1);
}
export function nemochonkLiveKv(eng, n) {
  const mtp = eng.mtp != null ? +eng.mtp > 0 : ["mtp", "mtp+lookup"].includes(eng.spec);
  return nemochonkKvPerToken(nemochonkOnCpu(eng) ? "cpu" : eng.kv, eng.parallel, mtp, n);
}
// qwen4moe / nemochonk computing on the CPU: INFO's backend=
export const qwen4moeOnCpu = (eng) => !!eng && eng.engine_kind === "qwen4moe" && String(eng.backend || "cpu").toLowerCase() === "cpu";
export const nemochonkOnCpu = (eng) => !!eng && eng.engine_kind === "nemochonk" && String(eng.backend || "cpu").toLowerCase() === "cpu";
export const CTX_STOPS = [4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144, 393216, 524288, 786432, 1048576];
export async function loadCtxInfo() {
  try {
    const c = await api("api/context");
    const eng = S.metrics?.engine || {}, hw = S.metrics?.hardware || {};
    S.ctxInfo = {...c, kv_resident: eng.kv_resident, kv_gb: eng.kv_gb, kv_ctx: eng.kv_ctx,
                 kv_ram_gb: eng.kv_ram_gb, ram_free_gb: hw.ram_total && hw.ram_used != null
                   ? (hw.ram_total - hw.ram_used) / 2 ** 30 : null};
  } catch (e) { S.ctxInfo = null; }
  emit();
  return S.ctxInfo;
}
// the Context size slider's stops (Settings > Chat defaults and the Models page's Engine settings): CTX_STOPS within a model's
// range ({min, max}: GET /api/context, or /api/models' context_range), and the sizes given (the one now, a draft's)
export function ctxStopsIn(r, ...sizes) {
  if (!r) return [];
  const own = sizes.map(Number).filter((n) => n > 0 && n <= 1048576);
  return [...new Set([...CTX_STOPS.filter((v) => v >= r.min && v <= r.max), ...own])].sort((a, b) => a - b);
}
export const ctxStops = () => (S.ctxInfo ? ctxStopsIn(S.ctxInfo, S.ctxInfo.context) : []);
// what a context size costs here: the engine's own measurement of the current size, scaled
export function ctxEstimate(n) {
  const c = S.ctxInfo;
  // a streamed cache - KV streaming - keeps a fixed window in VRAM and every position in pinned RAM: its RAM
  // scales (the engine's own count at this size, kv_ram_gb), against the RAM free now
  if (c && c.kv_resident && c.kv_ram_gb && c.context) {
    const est = (c.kv_ram_gb / c.context) * n;
    return {ram: true, gb: est, delta: est - c.kv_ram_gb, free: c.ram_free_gb != null ? +c.ram_free_gb : null};
  }
  // (... without its RAM count, scaling its fixed VRAM window by the context would mislead)
  if (!c || c.kv_resident) return null;
  if (!c.kv_gb || !c.kv_ctx) {
    const eng = S.metrics?.engine;
    if (eng?.engine_kind !== "nemochonk" || !c.context) return null;
    // Packed caches and rolling tails need the engine's measured allocation.
    if (!nemochonkOnCpu(eng) && !["auto", "f16", "q8"].includes(eng.kv)) return null;
    const gb = (size) => nemochonkLiveKv(eng, size) * size / 2 ** 30;
    return {gb: gb(n), delta: gb(n) - gb(c.context), vram: nemochonkOnCpu(eng) ? null : +c.vram_gb || null};
  }
  const perTok = c.kv_gb / c.kv_ctx;
  const est = perTok * n, now = perTok * c.context;
  const expertGb = c.vram_gb && c.vram_slots ? +c.vram_gb / c.vram_slots : null;
  return {gb: est, delta: est - now, experts: expertGb ? Math.round((est - now) / expertGb) : null, vram: +c.vram_gb || null};
}
// the Context size slider's line under it (Settings > Chat defaults and the Models page alike): what n tokens of context cost.
// `live`: the running engine's own measurement scaled (ctxEstimate); else from the cache's bytes per token - `ram`: a
// streamed cache, every position in pinned RAM and `win` of them in VRAM (`whole`: a context up to `win` is not streamed,
// GLM's), `vram`: a cache wholly in VRAM, `host`: a cache wholly in RAM, the model computed on the CPU (qwen4moe's CPU
// backend: no GPU memory taken, nothing streamed).  `now`: the size it has now (the change in GB is shown against it).
export function ctxHint(n, {live = false, now = null, win = 0, whole = false, ram = 0, vram = 0, keys = 0, host = 0} = {}) {
  const e = live ? ctxEstimate(n) : null, same = now == null || n === now;
  const more = (d) => (same || !d ? "" : " · " + t(d > 0 ? "web.ctxMore" : "web.ctxLess", {n: fmt(Math.abs(d), 1)}));
  const W = ctxfmt(win || (S.ctxInfo && S.ctxInfo.kv_resident) || 0);
  if (host) {   // (the engine's own measurement where it has one, else from the bytes a token)
    const g = e && !e.ram ? e.gb : (host * n) / 2 ** 30, d = e && !e.ram ? e.delta : (host * (n - (now || 0))) / 2 ** 30;
    return t("web.ctxCpu", {n: fmt(g, 1)}) + more(d);
  }
  if (e && e.ram) return t("web.ctxRam", {n: fmt(e.gb, 1), window: W}) + more(e.delta);
  if (e) return t("web.ctxGpu", {n: fmt(e.gb, 1)}) + (same || !e.experts ? "" : " · " +
    t(e.experts > 0 ? "web.ctxFewer" : "web.ctxExtra", {n: fmt(Math.abs(e.experts))}));
  const gb = (bytes, k) => (bytes * k) / 2 ** 30;
  if (ram && win) {
    if (whole && n <= win) return t("web.ctxFits", {window: W});
    return t("web.ctxRam", {n: fmt(gb(ram, n), 1), window: W}) +
      (keys ? " · " + t("web.ctxIndex", {n: fmt(gb(keys, n), 1)}) : "") +
      (now != null && whole && now <= win ? "" : more(gb(ram, n - (now || 0))));
  }
  if (vram) return t("web.ctxGpu", {n: fmt(gb(vram, n), 1)}) + more(gb(vram, n - (now || 0)));
  return t("web.contextText");
}
// how long loading the model takes here: as long as its last load (GET /api/context's load_s), else the usual 1-3 minutes
export function loadTime() {
  const s = S.ctxInfo && +S.ctxInfo.load_s;
  if (!(s > 0)) return "about 1-3 minutes";
  const m = Math.round(s / 60);
  return `about ${m <= 1 ? "a minute" : `${m} minutes`}, as its last load took`;
}
export async function confirmContext(n, chatTokens) {
  const c = S.ctxInfo, e = ctxEstimate(n);
  const reloads = !!(c && c.reloads);
  const parts = [];
  if (reloads) {
    parts.push(`<p>The engine restarts with a <b>${esc(ctxfmt(n))}</b>-token context (now ${esc(ctxfmt(c.context))}). ` +
               `That takes ${esc(loadTime())}.</p>`);
    parts.push("<ul><li>Your chats stay here; the next answer reads the chat again.</li>" +
               "<li>Requests from other apps get a \"try again\" until the model is back.</li>" +
               "<li>If the new size does not fit, the current one comes back by itself.</li>" +
               (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>");
  }
  const eng = S.metrics && S.metrics.engine;
  const cpuKv = qwen4moeOnCpu(eng) ? QWEN4MOE_KV_BYTES.cpu : nemochonkOnCpu(eng) ? nemochonkLiveKv(eng, n) : 0;
  if (cpuKv) parts.push(`<p class="muted">Its cost here: about ${esc(fmt(e && !e.ram ? e.gb : (cpuKv * n) / 2 ** 30, 1))} GB of RAM for the context, computed on the CPU.</p>`);
  else if (e && e.ram) parts.push(`<p class="muted">Its cost here: about ${esc(fmt(e.gb, 1))} GB of RAM, kept pinned for the context.</p>`);
  else if (e) parts.push(`<p class="muted">Its cost here: about ${esc(fmt(e.gb, 1))} GB of GPU memory` +
                    (e.experts ? `, ${esc(fmt(Math.abs(e.experts)))} ${e.experts > 0 ? "fewer" : "more"} experts in VRAM than now.` : ".") + "</p>");
  if (chatTokens > n) parts.push(`<p class="warn-text">The open chat holds about ${esc(fmt(chatTokens))} tokens: more than the new size, so it will not fit. Start a new chat after ${reloads ? "the reload" : "restarting"}, or keep a larger context.</p>`);
  if (!Number.isInteger(n) || n < c.min || n > Math.min(c.max, 1048576)) return false;
  const ok = reloads
    ? await confirmDialog(`Reload the model with a ${ctxfmt(n)} context?`, parts.join(""), `Reload with ${ctxfmt(n)}`)
    : await confirmDialog(`Save a ${ctxfmt(n)} context?`,
        `<p>This takes effect on the next start. The current context is ${esc(ctxfmt(c.context))}.</p>` + parts.join(""), "Save");
  if (!ok) return false;
  try {
    const out = await api("api/context", {method: "POST", body: {context: n}});
    if (out && out.reloading) {
      watchReload(n);
      return true;
    }
    await loadCtxInfo();
    toast("success", "Context saved", `Maya will use ${ctxfmt(n)} on its next start.`);
    return true;
  } catch (err) {
    toast("error", "The context did not change", err.message, 6000);
    return false;
  }
}
// a reload in progress: the message box waits, the status says so, and the page follows it to the end
export async function watchReload(to) {
  if (S.reload) return;
  S.reload = {to: to || (S.ctxInfo && S.ctxInfo.reload && S.ctxInfo.reload.to) || null};
  S.hint = `Reloading the model${S.reload.to ? ` with a ${ctxfmt(S.reload.to)} context` : ""}…`;
  emit();
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 2000));
    const info = await loadCtxInfo();
    const rl = info && info.reload;
    if (!info) continue;                           // the server is busy restarting: ask again
    if (!S.reload.to && rl) S.reload.to = rl.to;
    if (rl && (rl.state === "waiting" || rl.state === "running")) { emit(); continue; }
    S.reload = null;
    S.hint = "";
    await loadHealth();
    if (rl && rl.state === "failed") toast("error", "The context did not change", rl.error || "the engine did not start with it", 9000);
    else toast("success", "Model reloaded", `It runs with a ${ctxfmt(info.context)} context now.`, 5000);
    // (the same setting on the Models page: its Engine settings read the run config again)
    try { window.dispatchEvent(new Event("maya:context")); } catch (e) { /* (no window: a test) */ }
    emit();
    return;
  }
}

// ------------------------------------------------------------------ the thinking budget (applies at once, no restart)
export async function loadThinkBudget() {
  try { S.thinkBudget = await api("api/thinking-budget"); } catch (e) { S.thinkBudget = null; }
  emit();
  return S.thinkBudget;
}
export const budgetError = (text) => {
  const t = String(text).trim();
  if (!/^\d+$/.test(t)) return "Use a whole number of tokens.";
  const n = +t;
  return n === 0 || (n >= 256 && n <= 1048576) ? "" : "Use 0 (no limit) or 256 to 1048576 tokens.";
};
export async function saveThinkBudget(text) {
  const bad = budgetError(text);
  if (bad) { toast("error", "The thinking budget did not change", bad, 6000); return false; }
  try {
    S.thinkBudget = await api("api/thinking-budget", {method: "POST", body: {budget: +String(text).trim()}});
    emit();
    toast("success", "Thinking budget saved", +text ? `Thinking stops at ${fmt(+text)} tokens, from the next answer.` : "Thinking has no limit, from the next answer.", 5000);
    return true;
  } catch (e) {
    toast("error", "The thinking budget did not change", e.message, 6000);
    return false;
  }
}

// ------------------------------------------------------------------ the port (Maya starts again on it)
export async function loadPortInfo() {
  try {
    S.portInfo = await api("api/port");
  } catch (e) { S.portInfo = null; }
  emit();
  return S.portInfo;
}
export async function confirmPort(n) {
  const now = S.portInfo.port, url = `${location.protocol}//${location.hostname}:${n}${location.pathname}`;
  if (n < 1024 || n > 65535) { toast("error", "The port did not change", "Use a number from 1024 to 65535.", 6000); return false; }
  const ok = await confirmDialog(`Move Maya to port ${n}?`,
    `<p>Maya listens on port <b>${esc(String(now))}</b> now. ` + (S.portInfo.restarts
      ? `Saving starts it again on the new port: the model loads again, ${esc(loadTime())}.</p>` +
        "<ul><li>This page moves to <b>" + esc(url) + "</b> when Maya is back.</li>" +
        "<li>Apps that use the API need the new port.</li>" + (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"
      : "The new port is saved and applies from the next start.</p>"), `Use port ${n}`);
  if (!ok) return false;
  try {
    const out = await api("api/port", {method: "POST", body: {port: n}});
    if (!out.restarts) { toast("success", "Port saved", `Maya uses port ${n} from its next start.`, 6000); loadPortInfo(); return true; }
  } catch (err) {
    toast("error", "The port did not change", err.message, 6000);
    return false;
  }
  S.hint = `Moving Maya to port ${n}…`;
  emit();
  toast("info", "Starting again", `Maya moves to port ${n}; this page follows when it is back.`, 8000);
  // the new address answers once Maya is back (no-cors: another port is another origin; an answer at all is enough)
  for (let i = 0; i < 300; i++) {
    await new Promise((res) => setTimeout(res, 2000));
    try {
      await fetch(`${location.protocol}//${location.hostname}:${n}/health`, {mode: "no-cors", cache: "no-store"});
      location.href = url;
      return true;
    } catch (e) { /* not up yet */ }
  }
  S.hint = "";
  emit();
  toast("error", "Maya is not back yet", `Open ${url} when it is.`, 30000);
  return true;
}

// ------------------------------------------------------------------ "Use these for other apps too" (GET/POST /settings)
export async function loadShared() {
  try {
    const j = await api("settings");
    S.shared = {on: !!j.shared, now: j.defaults || null};
    emit();
  } catch (e) { /* an older server: the switch just stays off */ }
}
export function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking, temperature: +s.temperature};
  // (top-k and min-p even when off: 0 - an app's request then gets no cut, not the run config's)
  if (+s.temperature > 0) Object.assign(d, {top_p: +s.top_p, top_k: Math.max(0, +s.top_k || 0), min_p: Math.max(0, +s.min_p || 0)});
  for (const k of PENALTIES) if (s[k] !== "" && s[k] != null && Number.isFinite(+s[k])) d[k === "repetition_penalty" ? "repeat_penalty" : k] = +s[k];   // (only those set)
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  return d;
}
export async function saveShared(on) {
  const j = await api("settings", {method: "POST", body: {defaults: on ? sharedDefaults(P) : null}});
  S.shared = {on: !!j.shared, now: j.defaults || null};
  emit();
}
let sharedTimer = null;
// the chat settings changed: the server's copy follows (when they are shared)
export function syncShared() {
  if (!S.shared.on) return;
  clearTimeout(sharedTimer);
  sharedTimer = setTimeout(() => saveShared(true).catch((e) => toast("error", "Not saved for other apps", e.message, 6000)), 600);
}

// ------------------------------------------------------------------ updates
// the server asks GitHub for the latest release (at most every six hours) and says whether this folder can update itself
// (a git checkout without local changes, started by maya.sh / START-MAYA.bat); else the steps by hand
export async function loadUpdate(force = false) {
  try {
    S.update = await api(force ? "api/update?force=1" : "api/update");
  } catch (e) { S.update = null; }
  emit();
  return S.update;
}
export async function startUpdate() {
  const u = S.update;
  const offer = u && u.offer;
  const v = (offer && offer.version) || (u && u.latest && u.latest.version);
  if (!v || !offer || u.error || !u.can_update) return;
  const safeRepo = offer.repo && /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/.test(offer.repo) ? offer.repo : "";
  const src = safeRepo ? ` from <b>${safeRepo}</b>` : "";
  const ok = await confirmDialog(`Update MayaEngine to v${v}?`,
    `<p>Only Maya's code is updated${src}: <b>the model is not downloaded again</b>, and its files, your settings and the ` +
    "chats in this browser stay.</p><p>Maya finishes the answer it is writing, downloads the new code (git), compiles " +
    "only the engine files that changed (usually a few minutes; the terminal shows the progress) and loads the model " +
    "again. Apps using the API are asked to try again meanwhile.</p>", `Update to v${v}`);
  if (!ok) return;
  try {
    await api("api/update", {method: "POST", body: {
      version: offer.version,
      tag: offer.tag,
      repo: offer.repo,
      transport: offer.transport,
      verified: !!offer.verified,
      verified_repo: offer.verified_repo ?? null,
      token: offer.token,
    }});
  } catch (e) {
    toast("error", "The update did not start", e.message, 9000);
    loadUpdate();
    return;
  }
  watchUpdate(v);
}
// until the server answers with the new version (then the page reloads for its new files), or says it failed
export async function watchUpdate(to) {
  if (S.updateWatch) return;
  S.updateWatch = {to, down: false};
  emit();
  for (;;) {
    await new Promise((ok) => setTimeout(ok, 3000));
    let h = null;
    try {
      const r = await fetch("health", {cache: "no-store"});
      h = r.ok ? await r.json() : null;
    } catch (e) { h = null; }
    if (!h) {                                      // stopped: compiling, or loading the model
      if (!S.updateWatch.down) { S.updateWatch.down = true; emit(); }
      continue;
    }
    if (h.version === to) {
      toast("success", `Updated to v${to}`, "Reloading the page…", 4000);
      setTimeout(() => location.reload(), 1200);
      return;
    }
    if (h.status === "updating") continue;
    const restarted = S.updateWatch.down;
    S.updateWatch = null;
    await loadUpdate();
    if (!restarted) toast("error", "The update did not happen", (S.update && S.update.state && S.update.state.error) || "", 9000);
    else toast("warn", "Maya started again on the same version", "The update's files did not arrive; the terminal shows why.", 9000);
    return;
  }
}

// ------------------------------------------------------------------ the troubleshooting report (GET /api/report)
export async function fetchReport() {
  return api("api/report?format=text", {text: true});
}

let _upgradeNoticeRetryTimer = null;
let _upgradeNoticeRetryResolve = null;
let _upgradeNoticeSeq = 0;
let _upgradeNoticeDismissInFlight = null;
let _upgradeNoticeDismissEpoch = 0;

function _hasVisibleUpgradeNotice(notice) {
  return Boolean(
    notice
    && (notice.show === true || notice.operational_retry_active === true)
  );
}

function _cancelPendingUpgradeNoticeRetry() {
  if (_upgradeNoticeRetryTimer !== null) {
    window.clearTimeout(_upgradeNoticeRetryTimer);
    _upgradeNoticeRetryTimer = null;
  }
  if (_upgradeNoticeRetryResolve !== null) {
    const resolvePrev = _upgradeNoticeRetryResolve;
    _upgradeNoticeRetryResolve = null;
    resolvePrev(store.upgradeNotice);
  }
}

export async function refreshUpgradeNotice({ retryOnError = true } = {}) {
  _cancelPendingUpgradeNoticeRetry();
  // Serialize reads behind any in-flight dismissal so a GET started while POST
  // dismiss is pending can never race ahead of or invalidate a successful dismissal.
  while (_upgradeNoticeDismissInFlight !== null) {
    const pendingDismiss = _upgradeNoticeDismissInFlight;
    try {
      await pendingDismiss;
    } catch (_dismissErr) {
      // Failed dismissal stays retryable; proceed to reconcile server state.
    }
  }
  _cancelPendingUpgradeNoticeRetry();
  const seq = ++_upgradeNoticeSeq;
  const dismissEpoch = _upgradeNoticeDismissEpoch;
  const _isCurrent = () => (
    seq === _upgradeNoticeSeq
    && dismissEpoch === _upgradeNoticeDismissEpoch
    && _upgradeNoticeDismissInFlight === null
  );
  try {
    const data = await requestJson("api/upgrade-notice");
    if (!_isCurrent()) {
      return store.upgradeNotice;
    }
    store.upgradeNotice = data;
    notify();
    return store.upgradeNotice;
  } catch (_err) {
    if (!_isCurrent()) {
      return store.upgradeNotice;
    }
    if (!_hasVisibleUpgradeNotice(store.upgradeNotice)) {
      store.upgradeNotice = null;
      notify();
    }
    if (retryOnError) {
      return new Promise((resolve) => {
        _upgradeNoticeRetryResolve = resolve;
        _upgradeNoticeRetryTimer = window.setTimeout(async () => {
          _upgradeNoticeRetryTimer = null;
          const finish = _upgradeNoticeRetryResolve;
          _upgradeNoticeRetryResolve = null;
          if (!_isCurrent()) {
            if (finish) finish(store.upgradeNotice);
            return;
          }
          try {
            const retryData = await requestJson("api/upgrade-notice");
            if (_isCurrent()) {
              store.upgradeNotice = retryData;
              notify();
            }
          } catch (_retryErr) {
            if (_isCurrent() && !_hasVisibleUpgradeNotice(store.upgradeNotice)) {
              store.upgradeNotice = null;
              notify();
            }
          }
          if (finish) finish(store.upgradeNotice);
        }, 800);
      });
    }
    return store.upgradeNotice;
  }
}

export async function dismissUpgradeNotice() {
  _cancelPendingUpgradeNoticeRetry();
  if (_upgradeNoticeDismissInFlight !== null) {
    return _upgradeNoticeDismissInFlight;
  }
  _upgradeNoticeDismissEpoch += 1;
  _upgradeNoticeSeq += 1;
  const dismissPromise = (async () => {
    const out = await requestJson("api/upgrade-notice/dismiss", { method: "POST" });
    _cancelPendingUpgradeNoticeRetry();
    _upgradeNoticeDismissEpoch += 1;
    _upgradeNoticeSeq += 1;
    store.upgradeNotice = {
      ...(store.upgradeNotice || {}),
      ...out,
      show: false,
      dismissed: true,
      operational_retry_active: false,
    };
    notify();
    return store.upgradeNotice;
  })();
  _upgradeNoticeDismissInFlight = dismissPromise;
  try {
    return await dismissPromise;
  } finally {
    if (_upgradeNoticeDismissInFlight === dismissPromise) {
      _upgradeNoticeDismissInFlight = null;
    }
  }
}

export async function refreshSavings() {
  try {
    store.savings = savingsView(await requestJson("api/savings"));
  } catch (_err) {
    store.savings = null;
  }
  notify();
  return store.savings;
}


export function savingsView(doc) {
  const price = (p) => ({api: p.provider, input: p.input_per_m, cached: p.cached_per_m,
                          output: p.output_per_m, peak: p.peak_factor});
  const prices = Object.entries(doc.effective_prices).filter(([model]) => model !== "default").map(([model, p]) => {
    const def = price(doc.default_prices[model] || doc.default_prices.default);
    return {model, ...price(p), default: def, running: model === S.health.model,
            custom: Object.keys(def).some((k) => price(p)[k] !== def[k])};
  });
  return {...doc, usd: doc.total_usd, prices, price_list: prices,
    models: doc.models.map((m) => ({...m, key: m.model, usd: m.saved_usd,
      tokens: {input: m.prompt_tokens - m.cached_tokens, cached: m.cached_tokens, output: m.completion_tokens}}))};
}
export async function saveSavingsPrices(model, delta) {
  await requestJson("api/savings/prices", {method: "POST", body: {[model]: delta}});
  return savingsView(await api("api/savings"));
}
