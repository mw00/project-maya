// serve/web/models.js - the Models page: the models set up on this machine (the run configs the setup wrote, GET
// /api/models), the running one marked; switching to another (POST /api/models/switch: Maya starts again with it);
// each one's sheet - Overview (its facts), Engine (its engine settings: POST /api/models/settings, a dry run first for
// the command they make; the running model's context size alone reloads in place, as Settings > Chat defaults does) and
// Storage (what deleting it frees and what stays because another model uses it); deleting one (POST /api/models/delete:
// off the list, and with its downloaded files - ticked - the dialog naming them and the GB freed; the running one only
// after a switch to another); and the files in the models folders no model uses (POST /api/models/leftovers deletes one).
import {html, useEffect, useRef} from "./preact.js";
import {api, ctxfmt, esc, fmt, isPhone, modelName, relTime} from "./lib.js";
import {S, confirmDialog, copyText, emit, toast} from "./state.js";
import {estimateTokens, newChat} from "./chats.js";
import {setSide, showView} from "./sidebar.js";
import {GLM_KV_BYTES, nemochonkKvPerToken, QWEN4MOE_KV_BYTES, confirmContext, ctxHint, ctxStopsIn, loadCtxInfo} from "./server.js";
import {CtxSlider, Icon, ModelLogo, Seg, Switch, trapTab} from "./ui.js";

// the page's own state (beside S: nothing else reads it but the model menu's count).  sheet: the model sheet open
// ({file, tab: overview / engine / storage, from: the button}); plans: each model's files, as deleting it would go
// (the delete's dry run); want: the sheet to open on the running model once the list is read (Settings' link)
export const MS = {data: null, err: null, add: false, edit: null, draft: null, tab: 0, preview: null, sheet: null, plans: {},
                   want: null, check: "", saving: false, restart: null, del: null, gone: null, cat: null, catErr: null, loadBusy: null};

export async function loadModels() {
  try {
    MS.data = await api("api/models");
    MS.err = null;
    MS.plans = {};                                     // (read again when a Storage tab or a Delete asks)
    saidDeleted(MS.data.deleted);
    if (MS.want) {
      const m = MS.data.models.find((x) => x.running), tab = MS.want;
      MS.want = null;
      if (m) openSheet(m, tab);
    }
  } catch (e) {
    MS.err = e.message;
  }
  emit();
  return MS.data;
}

// Settings > Chat defaults' link: the Models page, the running model's sheet on its Engine settings
export function openModelSheet(tab = "engine") {
  const m = MS.data && MS.data.models.find((x) => x.running);
  if (m) openSheet(m, tab);
  else MS.want = tab;
  showView("models");
}

// the model that was running, deleted by the server after the switch (said once a start, not on every visit)
function saidDeleted(x) {
  if (!x || !x.time) return;
  try {
    if (sessionStorage.getItem("maya.deleted") === String(x.time)) return;
    sessionStorage.setItem("maya.deleted", String(x.time));
  } catch (e) { /* (no storage: said again on the next visit) */ }
  if (x.error) toast("error", `${x.file} was not deleted`, x.error, 12000);
  else MS.gone = {name: x.model ? `${modelName(x.model)} ${x.quant || ""}`.trim() : x.deleted, files: x.files, freed: x.freed,
                  folder: null, users: x.drafter_users || []};
}

// (m.shown: the server's own name for a model whose API id does not say it all - GLM-5.3 (744B); others: from the id)
const shownOf = (m) => m.shown || modelName(m.model);
const titleOf = (m) => `${shownOf(m)} ${m.quant}`;
const DRAFTS = {auto: "auto", mtp: "MTP", lookup: "Lookup", "mtp+lookup": "MTP + Lookup", dflash2: "DFlash2", dspark: "DSpark", dfly2: "DFly2", none: "off"};
const size = (b) => (b >= 1e8 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : null);
// where a model computes, as its card and Details say it: Qwen4-35B-A3B and NemoChonk by their command (qwen4moeBackend),
// the others by the setup's backend
export const backendOf = (m) => (m.family === "qwen4moe" || m.family === "nemochonk" ? qwen4moeBackend(m.command && m.command.args)
  : m.backend === "hip" ? "HIP" : m.backend === "intel" ? "Intel Arc (SYCL)" : m.backend === "metal" ? "Metal" : "CUDA");
// the GPUs row's cards: the list of THIS model's own backend - a CUDA config its NVIDIA cards, an Intel config its
// Arc cards (the server sends every engine's list: models.py listing's gpus_by_backend). The running backend's list
// stays `gpus` for an older server, or for a config that computes on the CPU (its GPUs are kept for a GPU build).
const BK_OF = {"cuda": "cuda", "intel": "intel", "hip": "hip", "CUDA": "cuda", "HIP": "hip", "SYCL": "intel",
               "Intel Arc (SYCL)": "intel"};
// the backend's list key: the server's own `backend` field first (a NemoChonk Intel config's args say --backend sycl,
// its backend field intel), else the command's (qwen4moeBackend / backendOf)
const backendKey = (m) => BK_OF[String(m.backend || "").toLowerCase()] || BK_OF[backendOf(m)] || "";
export const gpusFor = (m) => {
  const by = (MS.data && MS.data.gpus_by_backend) || {};
  const own = by[backendKey(m)];
  return own !== undefined ? own : ((MS.data && MS.data.gpus) || []);
};
// the other engines' cards on this PC (models.py listing's gpus_all): shown in the GPUs row greyed out and unclickable -
// this engine has no build for them yet
const GPU_VENDOR = {cuda: "NVIDIA (CUDA)", intel: "Intel Arc (SYCL)", hip: "AMD (HIP)"};
// the card a mixed run (this config: "mixed_gpus" on) uses as its experts helper: the other vendor's card, shown
// beside the lead card as a helper used automatically, not as a lead GPU you tick or as an "unsupported" one
export const helperGpus = (m) => {
  if (!m.mixed) return [];
  const own = backendKey(m);
  if (!own) return [];
  // (a helper card the server already named in this row's own list is not shown twice)
  const have = new Set(gpusFor(m).filter((g) => /\(experts helper\)/.test(g.name || ""))
    .map((g) => (g.name || "").replace(" (experts helper)", "")));
  return ((MS.data && MS.data.gpus_all) || []).filter((g) => g.backend !== own && g.name && !have.has(g.name));
};
export const otherGpus = (m) => {
  const own = backendKey(m);
  const all = (MS.data && MS.data.gpus_all) || [];
  if (!own) return [];
  // (the NVIDIA card a mixed run already names as its experts helper is the helper chip in this row, not an
  //  "unsupported" one of another engine)
  const helpers = new Set(gpusFor(m).filter((g) => /\(experts helper\)/.test(g.name || ""))
    .map((g) => (g.name || "").replace(" (experts helper)", "")));
  const help = new Set(helperGpus(m).map((g) => g.backend + "|" + g.name));
  return all.filter((g) => g.backend !== own && !helpers.has(g.name || "") && !help.has(g.backend + "|" + g.name));
};
// a mixed run's helper card: in the row, not ticked (the engine uses it by itself), said as the helper
const helperGpu = (g) => html`<span class="mdl-gpu is-helper" title="Experts helper: used automatically in a mixed run; not a lead GPU">
  <span class="mdl-gpu__box">${html`<${Icon} name="info" sm/>`}</span>
  <span><b>${GPU_VENDOR[g.backend] || g.backend} \u00b7 helper</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" \u00b7 ")}</span></span></span>`;
// a card of another engine: in the row, not pickable, said why.  NemoChonk's NVIDIA plan can use the Intel Arc only
// through its Intel plan's mixed run, which is a different config: say so instead of "not supported".
const offGpu = (g, m) => {
  const mixed = m && m.family === "nemochonk" && m.backend === "cuda" && g.backend === "intel"
    ? "Both GPUs: pick the Intel Arc (SYCL) plan above (the Arc leads, the NVIDIA card computes the experts)"
    : null;
  return html`<span class="mdl-gpu is-off" role="checkbox" aria-checked="false" aria-disabled="true"
  title=${mixed || `${GPU_VENDOR[g.backend] || g.backend}: not supported by this engine yet`}>
  <span class="mdl-gpu__box"></span>
  <span><b>${GPU_VENDOR[g.backend] || g.backend}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null, mixed ? "both GPUs: its Intel plan" : "not supported by this engine yet"].filter(Boolean).join(" \u00b7 ")}</span></span></span>`;
};
const setUpOn = (w) => {
  const d = w ? new Date(String(w).replace(" ", "T")) : null;
  return d && !Number.isNaN(d.getTime()) ? `set up ${d.toLocaleDateString([], {month: "short", day: "numeric"})}` : null;
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// one model card per model: family + model name, and the model files (pack) when the server names them - two configs
// of the same pack are two engine plans of one model, even when a hand-made config's quant label fell back to its
// file name (e.g. maya-qwen4-intel.json beside maya-qwen4.json)
export const modelKey = (m) => [m.family, m.model, m.pack || m.quant].join("|");
// a GPU as the Monitor names it: "RTX 5060 Ti", not "NVIDIA GeForce RTX 5060 Ti"
const shortGpu = (n) => (n || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// DeepSeek's --tp choices: 1, 2, the calibration's 4, 8 and 16 up to the GPUs picked, all of them as one group, and the
// config's own (serve/models.py takes 1 up to the GPUs picked, 2 on one GPU)
const tpChoices = (n, ...own) => [...new Set([1, 2, ...[4, 8, 16].filter((t) => t <= n), Math.max(1, n), ...own.map(Number)])]
  .filter((t) => t >= 1).sort((a, b) => a - b);

// ------------------------------------------------------------------ Maya starting again (a switch, or new settings)
async function watchRestart(r) {
  MS.restart = r;
  emit();
  let down = false;
  for (let i = 0; i < 450; i++) {                      // (15 minutes: a big model's first load can take a while)
    await new Promise((ok) => setTimeout(ok, 2000));
    let h = null;
    try {
      const res = await fetch("health", {cache: "no-store"});
      h = res.ok ? await res.json() : null;
    } catch (e) { h = null; }
    if (!h) { down = true; continue; }
    if (down && h.status === "ok") {                   // back: the page starts over with the model that runs now
      toast("success", r.why === "switch" ? `${r.name} is running` : "Maya is back", "Reloading the page…", 3000);
      setTimeout(() => location.reload(), 900);
      return;
    }
  }
  MS.restart = null;
  emit();
  toast("error", "Maya is not back yet", "The terminal it runs in shows why. This page reconnects when it is.", 30000);
}

async function switchTo(m) {
  const run = (MS.data.models || []).find((x) => x.running);
  const restarts = MS.data.restarts;
  const ok = await confirmDialog(`Switch to ${titleOf(m)}?`,
    (restarts
      ? `<p>Maya stops <b>${esc(run ? titleOf(run) : "the model running now")}</b> and loads <b>${esc(titleOf(m))}</b> from ` +
        `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>` +
        `<li>Your chats stay here. The chat settings start at ${esc(titleOf(m))}'s own standard parameters and thinking ` +
        "level: a model's are not another's.</li>" +
        `<li>Apps using the API get a “try again” until it is back, then the model name <code>${esc(m.model)}</code>.</li>` +
        (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"
      : `<p><b>${esc(titleOf(m))}</b> becomes the model Maya starts next. This server was not started by maya.sh or ` +
        "START-MAYA.bat, so it cannot start again by itself: stop it and start Maya again.</p>"),
    restarts ? "Switch model" : "Start it next");
  if (!ok) return;
  try {
    const out = await api("api/models/switch", {method: "POST", body: {file: m.file}});
    if (!out.restarts) {
      toast("success", "Saved as the next model", `${titleOf(m)} starts the next time Maya starts (./maya.sh or START-MAYA.bat).`, 8000);
      loadModels();
      return;
    }
  } catch (e) {
    toast("error", "The model did not change", e.message, 8000);
    return;
  }
  watchRestart({why: "switch", file: m.file, name: titleOf(m)});
}

// Unload: the engine ends and the GPU has its memory back (POST /models/unload); Load starts it again (/models/load, a
// few minutes).  Any request to the API loads it too.
async function loadOrUnload(op) {
  MS.loadBusy = op === "load" ? "load" : null;
  emit();
  try {
    await api(`models/${op}`, {method: "POST", body: {}});
  } catch (e) {
    toast("error", op === "load" ? "The model did not load" : "The model did not unload", e.message, 8000);
  }
  MS.loadBusy = null;
  await loadModels();
}

// ------------------------------------------------------------------ a model's sheet: Overview, Engine, Storage
// (the engine settings a draft while the sheet is open: Cancel, Close or Esc drop it)
const SHEET_TABS = [{id: "overview", label: "Overview"}, {id: "engine", label: "Engine"}, {id: "storage", label: "Storage"}];
function openSheet(m, tab) {
  MS.sheet = {file: m.file, tab: tab === "engine" && !m.ok ? "overview" : tab, from: document.activeElement};
  if (m.ok) openEditor(m);
  if (MS.sheet.tab === "storage") loadPlan(m);
  emit();
}
function closeSheet() {
  const s = MS.sheet;
  if (!s || MS.saving) return;
  MS.sheet = null;
  closeEditor();
  if (s.from && s.from.focus && document.contains(s.from)) s.from.focus();
}
function sheetTab(m, tab) {
  MS.sheet.tab = tab;
  if (tab === "storage") loadPlan(m);
  emit();
}

// a model's files as deleting it would go (the delete's dry run: nothing deleted), for its Storage tab and the dialog
async function loadPlan(m, again = false) {
  if (MS.plans[m.file] && !again) return MS.plans[m.file];
  MS.plans[m.file] = {loading: true, items: [], shared: [], kept: []};
  let p;
  try {
    p = await api("api/models/delete", {method: "POST", body: {file: m.file, files: true, dry_run: true}});
  } catch (e) {
    p = {ok: false, why: e.message, items: [], shared: [], kept: []};
  }
  MS.plans[m.file] = p;
  emit();
  return p;
}

// ------------------------------------------------------------------ the engine settings (the sheet's Engine tab, a draft)
function openEditor(m) {
  MS.edit = m.file;
  MS.draft = JSON.parse(JSON.stringify(m.settings));
  MS.tab = 0;
  MS.preview = m.command;
  MS.check = "";
  if (m.running) loadCtxInfo();                     // (the running engine's own measurement: the Context size's line)
  emit();
}
function closeEditor() {
  MS.edit = MS.draft = MS.preview = null;
  MS.check = "";
  emit();
}

// the draft as the server takes it: "" -> the default (null), a number typed -> a number
const NUMS = ["context", "parallel", "reserve_mib", "expert_cache", "prefill", "kv_resident", "tp", "prefill_chunk", "cpu_threads"];
const DECS = ["reserve_gb", "cache_gb", "dspark_conf"];   // (a decimal: 0.7, 1.5)
// a number field that is not a number (tp also takes "auto", Hy4-Flash's default: the server writes no flag for it)
function badField(k, v) {
  if (k === "tp" && v === "auto") return false;
  if (k === "reserve_gb" && reserveList(v)) return false;   // (one number, or one per GPU: 8,0)
  return (NUMS.includes(k) && !whole(v)) || (DECS.includes(k) && !decimal(v));
}
function toSend(d) {
  const out = {...d};
  for (const k of [...NUMS, ...DECS]) {
    if (!(k in out)) continue;
    const v = out[k];
    out[k] = v === "" || v == null ? null : (DECS.includes(k) ? decimal : whole)(v) ? Number(v) : v;
  }
  out.env = Object.fromEntries((d.envRows || Object.entries(d.env || {})).filter(([k]) => String(k).trim()));
  delete out.envRows;
  return out;
}

let checkTimer = null;
function setDraft(patch) {
  Object.assign(MS.draft, patch);
  emit();
  clearTimeout(checkTimer);
  const file = MS.edit;
  checkTimer = setTimeout(async () => {               // the server checks them and says the command they make
    try {
      const out = await api("api/models/settings", {method: "POST", body: {file, settings: toSend(MS.draft), dry_run: true}});
      if (MS.edit !== file) return;
      MS.preview = out.command;
      MS.check = "";
    } catch (e) {
      if (MS.edit !== file) return;
      MS.check = e.message;
    }
    emit();
  }, 300);
}

async function saveSettings(m) {
  if (MS.saving) return;
  // the running model's, where Maya starts again by itself: the reload is said and confirmed first, as a switch is
  if (m.running && MS.data.restarts) {
    const ok = await confirmDialog(`Restart ${titleOf(m)} with these engine settings?`,
      `<p>Maya saves them into <code>${esc(m.file)}</code> and loads the model again with them. That takes a few minutes.</p>` +
      "<ul><li>Your chats stay here; the next answer reads the chat again.</li>" +
      "<li>Apps using the API get a “try again” until it is back.</li>" +
      (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>", "Save and restart");
    if (!ok) return;
  }
  MS.saving = true;
  emit();
  try {
    const out = await api("api/models/settings", {method: "POST", body: {file: m.file, settings: toSend(MS.draft)}});
    MS.saving = false;
    closeSheet();
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m)}); return; }
    toast("success", "Engine settings saved", m.running
      ? `Saved into ${m.file}. They apply from Maya's next start (./maya.sh or START-MAYA.bat starts it again by itself).`
      : `Saved into ${m.file}. ${titleOf(m)} starts with them when you switch to it.`, 8000);
    loadModels();
  } catch (e) {
    MS.check = e.message;
    toast("error", "Not saved", e.message, 8000);
  } finally {
    MS.saving = false;
    emit();
  }
}

// the running model's context size alone: reloaded in place (POST /api/context, saved into its config), the same as
// Settings > Chat defaults > Context size - one setting in two places
async function reloadContext(n) {
  const tokens = S.ctx && S.ctx.tokens != null ? S.ctx.tokens : S.current ? estimateTokens(S.current.messages) : 0;
  if (await confirmContext(n, tokens)) closeSheet();
}

const whole = (v) => v === "" || v == null || /^\s*\d+\s*$/.test(String(v));
const decimal = (v) => v === "" || v == null || /^\s*(\d+\.?\d*|\.\d+)\s*$/.test(String(v));
// (a decimal, or one per GPU in order: --reserve-gb 8,0 on every engine that has it)
const reserveList = (v) => v === "" || v == null || /^\s*(\d+\.?\d*|\.\d+)(\s*,\s*(\d+\.?\d*|\.\d+)){0,15}\s*$/.test(String(v));

function Row({label, flag, hint, changed, children, below, warn, off}) {
  return html`<div class=${`mdl-field${off ? " mdl-field--off" : ""}`}>
    <div class="mdl-field__top">
      <span class="mdl-field__text"><span class="mdl-field__name"><span>${label}</span>${flag ? html`<code>${flag}</code>` : null}
        ${changed ? html`<i class="mdl-dot" role="img" aria-label="changed" title="Changed, not saved yet"></i>` : null}</span>
        ${hint ? html`<span class="mdl-field__hint">${hint}</span>` : null}</span>
      ${children ? html`<span class="mdl-field__ctl">${children}</span>` : null}
    </div>
    ${below}
    ${warn ? html`<div class="mdl-warn">${warn}</div>` : null}
  </div>`;
}
const Num = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${whole(value) ? "" : " is-bad"}`} inputmode="numeric" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value)}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
const Dec = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${decimal(value) ? "" : " is-bad"}`} inputmode="decimal" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value.replace(",", "."))}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
// (a decimal, or one per GPU: --reserve-gb "8,0" on every engine that has it)
const GBList = ({label, value, ph, unit, on}) => html`<span class="mdl-num">
  <input class=${`input input--num${reserveList(value) ? "" : " is-bad"}`} inputmode="decimal" aria-label=${label} value=${value ?? ""}
    placeholder=${ph} onInput=${(e) => on(e.target.value)}/>${unit ? html`<span>${unit}</span>` : null}</span>`;
// a drafter's confidence floor (DeepSeek's and MiniMax's --dspark-conf): only while DSpark drafts - otherwise the row
// stays in place (the universal schema has it for every model), greyed out
const draftConf = (d, ch, dflt) => html`<${Row} k="dspark_conf" label="Draft confidence" flag="--dspark-conf" changed=${ch("dspark_conf")}
  off=${d.draft !== "dspark"}
  hint=${d.draft === "dspark" ? `A draft is checked only while the drafter's confidence in it is at least this, from 0 to 1. Lower checks more drafts. Empty: the engine's ${dflt}.`
    : "With DSpark drafting on: pick DSpark under Drafting first."}
  warn=${d.draft === "dspark" && !(decimal(d.dspark_conf) && !(+d.dspark_conf > 1)) ? "A number from 0 to 1, or empty." : null}>
  <${Dec} label="Draft confidence" value=${d.dspark_conf} ph=${String(dflt)} on=${(v) => setDraft({dspark_conf: v})}/><//>`;
function Stepper({label, value, min, max, on}) {
  const v = Number(value) || min;
  return html`<span class="mdl-step" role="group" aria-label=${label}>
    <button type="button" aria-label="Fewer" disabled=${v <= min} onClick=${() => on(v - 1)}><${Icon} name="minus" sm/></button>
    <b aria-live="polite">${v}</b>
    <button type="button" aria-label="More" disabled=${v >= max} onClick=${() => on(v + 1)}><${Icon} name="plus" sm/></button></span>`;
}
// a choice of "auto" and a number of one's own (the expert cache, the prompt chunk)
function AutoOr({label, k, d, dflt, unit, subLabel}) {
  const set = d[k] != null && d[k] !== "";
  return {ctl: html`<${Seg} label=${label} value=${set ? "set" : "auto"} options=${[{id: "auto", label: "Auto"}, {id: "set", label: "Set"}]}
      onChange=${(v) => setDraft({[k]: v === "auto" ? null : String(dflt)})}/>`,
    below: set ? html`<div class="mdl-sub"><span>${subLabel}</span><${Num} label=${subLabel} value=${d[k]} ph=${String(dflt)} unit=${unit}
      on=${(v) => setDraft({[k]: v})}/></div>` : null};
}

// the Context size: Settings > Chat defaults's slider (ui.js' CtxSlider) over this model's own range (up to the context it was
// trained for: GET /api/models' context_range), with the same line under it (server.js' ctxHint). `cost`: the cache's
// bytes per token as the draft sets it (ctxHint's win / whole / ram / vram); `keys`: the settings that change it - while
// none does, the running model's line is the engine's own measurement, as in Settings
function contextRow(m, d, ch, cost, keys = [], extra = null, note = null) {
  const s = m.settings, r = m.context_range || {min: 4096, max: 262144, tested: 262144};
  const n = Number(d.context), now = Number(s.context), stops = ctxStopsIn(r, now, n);
  const warn = [n !== now && n > r.tested ? `Beyond ${ctxfmt(r.tested)} is untested on this engine.` : null, extra].filter(Boolean).join(" ");
  return html`<${Row} k="context" label="Context size" flag="--max-context" changed=${ch("context")} warn=${warn || null}
    hint=${[m.running ? "The same setting as Settings › Chat defaults › Context size: changed alone, the model reloads with it in place." : null, note].filter(Boolean).join(" ") || null}
    below=${html`<${CtxSlider} id=${`mdl-ctx-${m.file}`} label="" value=${n} now=${now} stops=${stops}
      hint=${ctxHint(n, {live: m.running && !ch(...keys), now, ...cost})} onChange=${(v) => setDraft({context: v})}/>`}/>`;
}

// refusal ablation's default for this model (requests that leave `ablate` out; each chat and app can still choose):
// in the Model section, only where the model has a direction file and an engine for it (or a default left on from
// earlier, so it can be switched off) - no switch otherwise
function ablateRow(m, d) {
  const c = (m.choices && m.choices.ablate) || {available: false, why: "this Maya has no refusal ablation"};
  const off = !c.available && !d.ablate;
  return html`<${Row} k="ablate" label="Refusal ablation" flag="--ablate" changed=${!same(d.ablate, m.settings.ablate)} off=${off}
    hint=${c.available ? "The default for chats and apps that do not choose: projects the model's refusal direction out of its answers. Takes effect at once, no restart."
      : `Not available for this model: ${c.why}.`}>
    <${Switch} label="Refusal ablation" on=${!!d.ablate} disabled=${off}
      onChange=${(v) => setDraft({ablate: v})}/><//>`;
}

function rawFieldsOf(m, d) {
  const s = m.settings, ch = (...ks) => ks.some((k) => !same(d[k], s[k])), glm = m.family === "glm";
  const per = Math.max(1, Number(d.parallel) || 1);   // (several answers at once: a cache each)
  // (a model the server sends its own cache size for - GLM-5.3 (744B): m.kv_bytes, of which m.kv_index_bytes - the
  //  indexer's keys - stay in VRAM under KV streaming; m.choices.kv_streaming false: the whole cache in VRAM)
  const kvb = m.kv_bytes || GLM_KV_BYTES, streams = d.kv_streaming && m.choices.kv_streaming !== false;
  const kvk = m.kv_index_bytes || 0;
  const context = contextRow(m, d, ch, !glm ? {} : streams
    ? {win: Number(d.kv_resident) || 32768, whole: true, ram: (kvb - kvk) * per, keys: kvk * per} : {vram: kvb * per},
    ["kv_streaming", "kv_resident", "parallel"]);
  const images = html`<${Row} k="images" label="Images" flag=${glm ? "vision" : "--vision"} changed=${ch("images")}
    hint=${m.choices.images ? "Reads images in chats. Off leaves its memory to the experts."
      : m.choices.text_only ? `${shownOf(m)} reads text only: the model has no vision tower.`
      : glm && m.backend === "hip" ? "The setup does not build GLM's image encoder for AMD GPUs (HIP) yet: this model reads text only."
      : glm ? "This model was set up without its image encoder: the setup adds it." : "This pack has no vision tower."}>
    <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`;
  // (Qwen4-35B-A3B / NemoChonk on the CPU: the GPUs are a setting for a build that carries their backend)
  const anyHelper = gpusFor(m).some((g) => /\(experts helper\)/.test(g.name || ""));
  // per-GPU VRAM guide (engines that take --reserve-gb as one value per GPU): each picked card's size, and how much
  // of it Maya may use - Auto (the engine decides) or a number of GB (written as that card's reserve: size less used)
  const reserveNums = (v) => (v === "" || v == null ? [] : String(v).split(",").map((x) => Number(String(x).trim())).filter((x) => !Number.isNaN(x)));
  const canUseGpu = "reserve_gb" in (m.settings || {});
  const gpuUseOf = (g) => {
    const list = reserveNums(d.reserve_gb);
    if (!list.length || g.vram_gb == null) return "";
    const i = d.gpus.indexOf(g.index), r = list.length === 1 ? list[0] : list[i];
    if (r == null) return "";
    return String(Math.max(0, Math.round((Number(g.vram_gb) - r) * 10) / 10));
  };
  const setGpuUse = (g, v) => {
    const list = reserveNums(d.reserve_gb), k = d.gpus.indexOf(g.index);
    if (k < 0) return;
    const out = d.gpus.map((idx, i) => {
      const cur = list.length === 1 ? list[0] : list[i];
      return cur == null ? 0 : cur;
    });
    if (v === "" || v == null) out[k] = 0;
    else {
      const want = Number(String(v).replace(",", "."));
      if (!(want >= 0) || g.vram_gb == null) return;
      out[k] = Math.max(0, Math.round((Number(g.vram_gb) - want) * 10) / 10);
    }
    setDraft({reserve_gb: out.every((x) => x === 0) && (v === "" || v == null) ? "" : out.join(",")});
  };
  const gpuHint = (m.family === "qwen4moe" || m.family === "nemochonk") && backendOf(m) === "CPU"
    ? `The GPUs a build that carries their backend will split the model across; none: the engine reads them from the config's --gpus. ${QWEN4MOE_CPU}`
    : (anyHelper && m.family === "nemochonk"
      ? "Pick the GPU(s) for the model. In a mixed Intel Arc + NVIDIA run the Arc leads and the NVIDIA card shown as experts helper computes the routed experts automatically; the card's Engine selector picks a single-vendor config instead."
      : "The engine splits the model across the GPUs picked. At least one.");
  // the per-GPU VRAM guide block, shared by the plain GPUs row and the engine-plan row
  const gpuUseBlock = () => (html`<div class="mdl-gpuuse">
      ${d.gpus.map((idx) => {
        const g = gpusFor(m).find((x) => x.index === idx) || {index: idx};
        const total = g.vram_gb != null ? Number(g.vram_gb) : null;
        return html`<label class="mdl-gpuuse__row"><span class="mdl-gpuuse__lbl"><b>GPU ${idx}</b> \u00b7 ${[shortGpu(g.name), total != null ? `${fmt(total)} GB` : null].filter(Boolean).join(" \u00b7 ")}</span>
          <span class="mdl-num"><input class=${`input input--num mdl-gpuuse__in${reserveList(d.reserve_gb) ? "" : " is-bad"}`} inputmode="decimal"
              aria-label=${`VRAM to use on GPU ${idx}`} placeholder="auto" value=${gpuUseOf(g)}
              onInput=${(e) => setGpuUse(g, e.target.value)}/><span>GB used${total != null ? ` of ${fmt(total)}` : ""}</span></span></label>`;
      })}
      <p class="mdl-gpuuse__hint">Auto lets the engine decide what fits on each card. A number caps how much VRAM Maya uses on that GPU (the rest stays free: <code>--reserve-gb</code>).</p></div>`);
  // this config's own cards: the GPUs of its backend (tickable lead cards), a mixed run's helper chip (used by the
  // engine by itself), and another engine's cards greyed out.  Shown in the plain GPUs row and under the engine plan
  // picked in a model that has more than one.
  const gpuCards = () => html`<div class="mdl-gpus">${gpusFor(m).map((g) => {
      const on = d.gpus.includes(g.index);
      if (!g.name) {   // (GPU a config names that this PC does not list: shown, not tickable - ticking it broke a start)
        return html`<span class="mdl-gpu is-off" role="checkbox" aria-checked=${on ? "true" : "false"} aria-disabled="true"
          title=${`This PC lists no GPU ${g.index} now: a config names it, so it is shown, not pickable`}>
          <span class="mdl-gpu__box"></span>
          <span><b>GPU ${g.index}</b><span>not on this PC now</span></span></span>`;
      }
      if (/\(experts helper\)/.test(g.name || "")) {   // (the mixed run's helper card: not a lead GPU you tick)
        return html`<span class="mdl-gpu is-helper" title="Experts helper: used automatically in a mixed run; not a lead GPU">
          <span class="mdl-gpu__box">${html`<${Icon} name="info" sm/>`}</span>
          <span><b>GPU ${g.index} \u00b7 helper</b><span>${[shortGpu((g.name || "").replace(" (experts helper)", "")), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" \u00b7 ")}</span></span></span>`;
      }
      return html`<button type="button" role="checkbox" aria-checked=${String(on)} class="mdl-gpu"
        onClick=${() => { if (on && d.gpus.length === 1) return; setDraft({gpus: on ? d.gpus.filter((x) => x !== g.index) : [...d.gpus, g.index].sort((a, b) => a - b)}); }}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" \u00b7 ") || "on this PC"}</span></span></button>`;
    })}${helperGpus(m).map(helperGpu)}${otherGpus(m).map((g) => offGpu(g, m))}</div>`;
  let gpus = html`<${Row} k="gpus" label="GPUs" flag="gpu" changed=${ch("gpus")} hint=${gpuHint}
    below=${html`${gpuCards()}${gpuUseBlock()}`}/>`;
  // One model, more than one engine build: the GPUs row is the engine chooser - each offered GPU/engine plan is a
  // checkbox; a plan whose engine is not built (config ok=false) can't be picked.  The same family + model name on
  // the same model files (pack) counts as one model even when a config's quant label falls back to its file name
  // (e.g. a hand-made Qwen4 Intel config beside its CUDA one).
  const _grp = (MS.data.models || []).filter((x) => x.family === m.family && x.model === m.model &&
    (x.quant === m.quant || (m.pack && x.pack === m.pack)));
  if (_grp.length > 1) {
    const _engName = (v) => { const b = backendOf(v); return b === "SYCL" ? "Intel Arc (SYCL)" : b === "CUDA" ? "NVIDIA (CUDA)" : b === "HIP" ? "AMD (HIP)" : b; };
    // the cards a plan uses, named (NVIDIA (CUDA) / RTX 3090 · 24 GB; Intel Arc (SYCL) / Arc Pro B70 · 32 GB)
    const _planGpus = (v) => {
      const by = (MS.data.gpus_by_backend || {})[backendKey(v)] || (MS.data.gpus || []);
      const own = (v.settings.gpus || []).length ? (v.settings.gpus || []).map((x) => {
        const g = by.find((q) => q.index === x);
        return [shortGpu(g && g.name) || `GPU ${x}`, g && g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" \u00b7 ");
      }).join(", ") : "CPU";
      const help = helperGpus(v)[0];
      return v.mixed && help && own !== "CPU" ? `${own} + ${shortGpu(help.name)} helper (both GPUs)` : own;
    };
    gpus = html`<${Row} k="gpus" label="GPUs" flag="gpu" changed=${ch("gpus")}
      hint="One engine build per vendor: pick the plan to edit and run. They are alternatives, not a split - pick a plan, then tick its cards below it. A model whose engine uses two vendors together (NemoChonk's Intel + NVIDIA) shows both cards: the lead ticked, the other vendor's card as its experts helper."
      below=${html`<div class="mdl-gpus">${_grp.map((v) => {
        const on = v.file === m.file;
        return html`<button type="button" role="radio" aria-checked=${String(on)} class="mdl-gpu" disabled=${!v.ok}
          title=${v.ok ? v.file : (v.missing || "engine not available")}
          onClick=${() => { if (on || !v.ok) return; MS.pick = {...(MS.pick || {}), [modelKey(m)]: v.file}; MS.sheet = {...MS.sheet, file: v.file}; MS.draft = JSON.parse(JSON.stringify(v.settings)); MS.preview = v.command; MS.check = ""; emit(); }}>
          <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
          <span><b>${_engName(v)}</b><span>${_planGpus(v)}${v.running ? " \u00b7 running" : ""}${!v.ok ? " \u00b7 not available" : ""}</span></span></button>`;
      })}</div>${gpuCards()}${gpuUseBlock()}`}/>`;
  }
  const reserve = html`<${Row} k="reserve" label="VRAM kept free" flag=${glm ? "--vram-reserve-mib" : "--reserve-mib"} changed=${ch("reserve_mib")}
    hint=${glm ? "For the driver, the desktop and other programs. Empty: 700 MiB." : "Per GPU, for the driver, the desktop and other programs. Empty: the engine's own."}
    warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
    <${Num} label="VRAM kept free" value=${d.reserve_mib} ph=${glm ? "700" : "default"} unit="MiB / GPU" on=${(v) => setDraft({reserve_mib: v})}/><//>`;
  if (m.family === "minimax") return mm3Fields(m, d, s, ch, images, gpus);
  if (m.family === "qwen") return qwenFields(m, d, s, ch, gpus);
  if (m.family === "hy4") return hy4Fields(m, d, s, ch, images, gpus);
  if (m.family === "ik2") return ik2Fields(m, d, ch);
  if (m.family === "ling") return lingFields(m, d, s, ch, gpus);
  if (m.family === "qwen4moe") return qwen4moeFields(m, d, s, ch, gpus);
  if (m.family === "nemochonk") return nemochonkFields(m, d, s, ch, gpus);
  if (glm) {
    const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 1200, unit: "experts", subLabel: "Experts in the first GPU's pool"});
    const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 8192, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
    const dflash = m.choices.draft.includes("dflash2");
    return [
      {label: "Model", rows: [context,
        html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
          hint=${"Up to 8. Each extra conversation keeps its own context in VRAM, which the expert cache gives up." +
            (m.choices.batched === false ? ` On ${shownOf(m)} they are answered one after another for now.` : "")}>
          <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
        html`<${Row} k="draft" label="Drafting" flag="--dflash" changed=${ch("draft")}
          hint=${dflash ? "MTP is built into the model. DFlash2 is a separate drafter, often faster for one answer at a time."
            : m.choices.dflash2 === false ? `MTP is built into the model: ${shownOf(m)} drafts with it (DFlash2's drafter is made for GLM-5.3-Flash).`
            : "MTP is built into the model. DFlash2 needs its drafter: the setup's --draft dflash2 downloads it (0.7 GB)."}
          warn=${d.draft === "dflash2" && d.parallel > 1 ? `DFlash2 drafts for one answer at a time: with ${d.parallel} at once the engine drafts with MTP.` : null}>
          <${Seg} label="Drafting" value=${d.draft} options=${[{id: "mtp", label: "MTP"}, ...(dflash ? [{id: "dflash2", label: "DFlash2"}] : [])]}
            onChange=${(v) => setDraft({draft: v})}/><//>`,
        images]},
      {label: "GPUs and memory", rows: [gpus, reserve,
        html`<${Row} k="expert_cache" label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
          hint="Auto takes the VRAM left free, less the reserve. A number caps the first GPU's pool at that many experts."
          below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`]},
      {label: "Prompts and cache", rows: [
        html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
          hint="Auto takes the largest chunk the expert pool can lend, up to 8,192 tokens."
          below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
        html`<${Row} k="kv_streaming" label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")} off=${m.choices.kv_streaming === false}
          hint=${m.choices.kv_streaming === false ? "Not available for this model: the whole KV cache stays in VRAM."
            : kvk ? `The attention cache's latent rows live in RAM, ${fmt((kvb - kvk) / 1024)} KB a token, with a window of them in VRAM; the indexer's keys stay in VRAM. Without a window the engine streams only when the whole cache does not fit. Off: all of it in VRAM.`
            : "The attention cache lives in RAM, 12 KB a token, with a window of it in VRAM. Off: all of it in VRAM."}
          below=${d.kv_streaming && m.choices.kv_streaming !== false ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
            <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
          warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
          <${Switch} label="KV streaming" on=${d.kv_streaming} disabled=${m.choices.kv_streaming === false} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`].filter(Boolean)},
    ];
  }
  const dspark = m.choices.draft.includes("dspark");
  return [
    {label: "Model", rows: [context,
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's caches in VRAM, which the experts give up. An answer written alone still drafts; several at once are decoded together."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} k="draft" label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="tp" label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="How many GPUs share each layer: equal GPUs, in groups of this size. On one GPU, 1. The calibration (--calibrate) picks the faster on this PC."
        warn=${Number(d.tp) === 2 && d.gpus.length < 2 ? "With one GPU picked, 2 runs its layers alone and reads prompts slower: use 1."
          : Number(d.tp) > Math.max(2, d.gpus.length) ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tpChoices(d.gpus.length, s.tp, d.tp).map((n) => ({id: n, label: String(n)}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      reserve,
      html`<${Row} k="mmap" label="Experts VRAM does not hold" flag="--mmap-experts" changed=${ch("mmap")}
        hint="Auto copies them into RAM when it holds them, else reads them from the SSD in place.">
        <${Seg} label="Experts VRAM does not hold" value=${d.mmap} options=${[{id: "auto", label: "Auto"}, {id: "on", label: "From the files"}, {id: "off", label: "In RAM"}]}
          onChange=${(v) => setDraft({mmap: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")} hint="Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="Set by the calibration (--calibrate) on this PC. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} k="prompt_lookup" label="Prompt lookup" flag="--suffix-draft" changed=${ch("prompt_lookup")}
        hint="Where the answer repeats earlier text (code edits, quotes), the words that followed it there are checked as drafts: the same answer, often much faster. Off: --suffix-draft 0.">
        <${Switch} label="Prompt lookup" on=${d.prompt_lookup} onChange=${(v) => setDraft({prompt_lookup: v})}/><//>`,
      html`<${Row} k="fast_prefill" label="Fast prompt reading" flag="--fast-prefill" changed=${ch("fast_prefill")}
        hint="Long prompts are read faster: the later layers leave out the work no later token needs. Off by default: answers can shift slightly.">
        <${Switch} label="Fast prompt reading" on=${d.fast_prefill} onChange=${(v) => setDraft({fast_prefill: v})}/><//>`,
      draftConf(d, ch, 0.5)].filter(Boolean)},
  ];
}

// The Engine settings page is ONE page for every model and every engine: the same sections, the same rows, in the
// same order.  Each row is a setting of this schema (the server's UNIVERSAL_ROWS says which config keys it writes on
// which engine - models.py's not_yet_of says which this engine does not have yet and why).  A family builder below
// fills the rows its engine has; fieldsOf() puts them in schema order and, for a row the engine does not have yet,
// keeps the row in place greyed out ("Not available for this engine yet").
const SHEET_SCHEMA = [
  {label: "Model", rows: ["context", "draft", "images", "parallel", "ablate"]},
  {label: "GPUs and memory", rows: ["gpus", "tp", "reserve", "expert_cache", "mmap", "ram_gb", "cache_gb"]},
  {label: "Prompts and cache", rows: ["kv", "kv_streaming", "prefill", "prompt_lookup", "fast_prefill"]},
  {label: "Speed", rows: ["cpu_threads", "dspark_conf"]},
];
const ROW_LABELS = {
  context: "Context size", draft: "Drafting", images: "Images", parallel: "Answers at once", ablate: "Refusal ablation",
  gpus: "GPUs", tp: "Tensor parallel", reserve: "VRAM kept free", expert_cache: "Expert cache",
  mmap: "Experts VRAM does not hold", ram_gb: "Experts in RAM", cache_gb: "Expert cache per GPU", kv: "KV cache",
  kv_streaming: "KV streaming", prefill: "Prompt chunk", prompt_lookup: "Prompt lookup",
  fast_prefill: "Fast prompt reading", cpu_threads: "CPU threads", dspark_conf: "Draft confidence",
};
// a row this engine does not have yet: the same place in the page as on every other engine, greyed out, its control
// inert, the server's reason (m.not_yet) under the label
function offRow(id, m) {
  const label = ROW_LABELS[id] || id;
  const raw = (m.not_yet || {})[id];
  const why = (raw || "").replace(new RegExp("^" + label + ":\\s*", "i"), "").trim();
  return html`<${Row} k=${id} label=${label} off=${true} hint=${why ? `Not available for this engine yet: ${why}${/[.!?]$/.test(why) ? "" : "."}` : "Not available for this engine yet."}>
    <span class="mdl-off" aria-disabled="true">Not available yet</span></${Row}>`;
}
// the raw tabs' names that differ from the schema's (Inkling's single GPU)
const SEC_OF = {"GPU and memory": "GPUs and memory", "GPU": "GPUs and memory"};

function fieldsOf(m, d) {
  const byId = new Map(), extras = [];
  for (const t of rawFieldsOf(m, d)) for (const r of t.rows || []) {
    if (!r || !r.props) continue;
    const k = r.props.k;
    if (k) byId.set(k, r);                    // (a family's own row for this setting)
    else extras.push({sec: SEC_OF[t.label] || t.label, row: r, after: r.props.after || null});
  }
  byId.set("ablate", ablateRow(m, d));
  return SHEET_SCHEMA.map((sec) => {
    const rows = [];
    for (const id of sec.rows) {
      rows.push(byId.get(id) || offRow(id, m));
      for (const x of extras) if (x.sec === sec.label && x.after === id) rows.push(x.row);
    }
    for (const x of extras) if (x.sec === sec.label && !x.after) rows.push(x.row);
    return {label: sec.label, rows};
  });
}

// MiniMax's (maya-mm3: it stops at a flag it does not know, so only its own are offered).  Its KV cache's pinned RAM a
// context token, by format (maya.py's MM3_KV_BYTES)
const MM3_KV = [{id: "bf16", label: "BF16", bytes: 122880}, {id: "int8", label: "INT8", bytes: 63360},
                {id: "fp8", label: "FP8", bytes: 63360}, {id: "fp4", label: "FP4", bytes: 34560}];
function mm3Fields(m, d, s, ch, images, gpus) {
  const dspark = m.choices.draft.includes("dspark"), win = Number(d.kv_resident) || 32768;
  const kv = MM3_KV.find((f) => f.id === d.kv_cache);
  const kvb = kv ? kv.bytes : 63360;                 // (a format of the config's own the page does not list: INT8's size)
  const tps = [...new Set([0, 1, 2, 4].filter((t) => t <= Math.max(1, d.gpus.length)).concat([Number(s.tp), Number(d.tp)]))].sort((a, b) => a - b);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, d.parallel > 1 ? {vram: d.parallel * kvb} : d.kv_streaming ? {win, ram: kvb} : {vram: kvb},
        ["kv_cache", "kv_streaming", "kv_resident", "parallel"],
        d.parallel > 1 ? `${d.parallel} answers at once: each keeps a whole cache of this size in VRAM. The engine shortens a context that does not fit.` : null),
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's cache in VRAM, which the experts give up. With more than one the answers are decoded together: no KV streaming and no DSpark."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      html`<${Row} k="draft" label="Drafting" flag="--dspark" changed=${ch("draft")}
        hint=${dspark ? "DSpark drafts a few tokens at a time for the model to check: the same answer. The speed calibration picks the faster on this PC."
          : "This pack has no DSpark drafter."}
        warn=${d.draft === "dspark" && d.parallel > 1 ? `DSpark drafts for one answer at a time: with ${d.parallel} at once the engine decodes without it.` : null}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(dspark ? [{id: "dspark", label: "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="tp" label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="Off splits the layers across the GPUs. 1, 2 or 4: each layer's work shared by a group of that many GPUs; the setup picks 4 or 2 when the GPUs make whole groups."
        warn=${Number(d.tp) > d.gpus.length ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${Number(d.tp)} options=${tps.map((n) => ({id: n, label: n ? String(n) : "Off"}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: 1 GB, 0.3 GB with tensor parallel."
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} k="cache_gb" label="Expert cache per GPU" flag="--cache-gb" changed=${ch("cache_gb")} off=${!(Number(d.tp) > 0)}
        hint=${Number(d.tp) > 0 ? "With tensor parallel: each GPU's expert cache, at least this. Where memory is tight the engine makes it larger. Empty: 1.5 GB."
          : "With tensor parallel on: pick a group of 2 or more under Tensor parallel first."}
        warn=${Number(d.tp) > 0 && !decimal(d.cache_gb) ? "A number of GB, or empty for the default." : null}>
        <${Dec} label="Expert cache per GPU" value=${d.cache_gb} ph="1.5" unit="GB / GPU" on=${(v) => setDraft({cache_gb: v})}/><//>`].filter(Boolean)},
    {label: "Prompts and cache", rows: [
      html`<${Row} k="kv" label="KV cache" flag="--kv-cache" changed=${ch("kv_cache")}
        hint="The attention cache's format: BF16 is the model's own, INT8 the engine's default, FP8 and FP4 smaller.">
        <${Seg} label="KV cache" value=${d.kv_cache} options=${(kv ? MM3_KV : [...MM3_KV, {id: d.kv_cache, label: d.kv_cache}]).map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv_cache: v})}/><//>`,
      html`<${Row} k="kv_streaming" label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
        hint=${d.parallel > 1 ? "Off while several answers are written at once (each conversation's whole cache is in VRAM); the choice below returns with one."
          : "The attention cache lives in pinned RAM, with each layer's newest positions in VRAM. Off: all of it in VRAM."}
        below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
          <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
        warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
        <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The CPU lane's threads, which compute the experts VRAM does not hold. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      html`<${Row} k="prefill" label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most. Empty: the size this PC's prompt calibration picked."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      draftConf(d, ch, 0.7)].filter(Boolean)},
  ];
}

// CYBER-FROST's (the `maya` engine's Qwen path; pictures through maya-vision and the base model's mmproj).  Its KV cache's VRAM a context token, by format: 12 attention
// layers' K and V plus the sparse attention's pooled keys (maya.py's QWEN_KV_BYTES for FP16)
const QWEN_KV = [{id: "fp16", label: "FP16", bytes: 26112}, {id: "int8", label: "INT8", bytes: 14208},
                 {id: "k8v4", label: "K8 V4", bytes: 11328}, {id: "q4_0", label: "Q4_0", bytes: 8448}];
function qwenFields(m, d, s, ch, gpus) {
  const mtp = m.choices.draft.includes("mtp");
  const kv = QWEN_KV.find((f) => f.id === d.kv) || QWEN_KV[0];
  const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 8000, unit: "experts", subLabel: "Experts in the GPU's pool"});
  const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 4096, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kv.bytes}, ["kv"]),
      html`<${Row} k="images" label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Reads images in chats: the image encoder starts when a picture arrives, no VRAM kept for it. Off reads text only."
          : "This model was set up without its image encoder: the setup adds it."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} k="draft" label="Drafting" flag="--mtp-max-t" changed=${ch("draft")}
        hint=${mtp ? "The model's own MTP block drafts a few tokens for the model to check: the same answer. Off keeps it loaded with its drafts off. The setup measures which is faster on this PC."
          : "This pack has no MTP drafter: the setup builds it from the model file."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(mtp ? [{id: "mtp", label: "MTP"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--vram-reserve-mib" changed=${ch("reserve_mib")}
        hint="For the driver, the desktop and other programs. Empty: 700 MiB."
        warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
        <${Num} label="VRAM kept free" value=${d.reserve_mib} ph="700" unit="MiB" on=${(v) => setDraft({reserve_mib: v})}/><//>`,
      html`<${Row} k="expert_cache" label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
        hint="Auto takes the VRAM left free, less the reserve. A number caps the GPU's pool at that many experts."
        below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`,
      html`<${Row} k="ram_gb" label="Experts in RAM" flag="MAYA_EXPERT_RAM_GB" changed=${ch("ram_gb")}
        hint="The experts the GPU does not hold stay in RAM, the most-used first, as far as the free RAM goes; the rest are read from the SSD. A number caps that RAM."
        warn=${whole(d.ram_gb) ? null : "A whole number of GB, or empty for all the engine can take."}>
        <${Num} label="Experts in RAM" value=${d.ram_gb} ph="auto" unit="GB" on=${(v) => setDraft({ram_gb: v})}/><//>`]},
    {label: "Prompts and cache", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
        hint="Auto takes the largest chunk the expert pool can lend."
        below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
      html`<${Row} k="kv" label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="The attention cache's format: INT8 the setup's (the model card's own), FP16 exact, K8 V4 and Q4_0 smaller - more VRAM for experts at long contexts.">
        <${Seg} label="KV cache" value=${kv.id} options=${QWEN_KV.map((f) => ({id: f.id, label: f.label}))}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}

// Inkling-2-Mini's (maya-ik2: it stops at a flag it does not know, so only its own are offered).
// Its cache's VRAM a context token: the 8 visits of the layers without a window, by its format (m.ik2_kv_bytes, the
// setup's figures); m.ik2_fit: whether each context keeps every expert in VRAM on its card; drafting auto / DSpark / off
function ik2Fields(m, d, ch) {
  const kvb = (m.ik2_kv_bytes || {})[d.kv] || 16384;
  const fit = ((m.ik2_fit || {})[d.kv] || {})[String(d.context)];
  // (Inkling-2-Small: the setup's own verdict on its cards and this PC's RAM - [word, line]; "fast": no line)
  const small = ((m.ik2_verdict || {})[d.kv] || {})[String(d.context)];
  // (Inkling-2-Small - m.ik2_size "small": one GPU or more (m.ik2_max_gpus), picked in turn - the first picked holds the dense weights;
  //  its hint and its drafter's name from the server.  Inkling-2-Mini's: one GPU, as before)
  const two = String(m.ik2_size || "").startsWith("small");
  const pick = (i) => {
    if (!two) return [i];
    if (d.gpus.includes(i)) return d.gpus.length > 1 ? d.gpus.filter((x) => x !== i) : d.gpus;
    return d.gpus.length >= (m.ik2_max_gpus || 2) ? [...d.gpus.slice(0, -1), i] : [...d.gpus, i];
  };
  const gpu = html`<${Row} k="gpus" label="GPUs" flag="gpu" changed=${ch("gpus")} hint=${m.ik2_gpu_hint || "Inkling 2 Mini runs on one GPU for now: NVIDIA 8 GB or more, AMD 12 GB or more (experts that do not fit stay in RAM), a Ryzen AI Max APU with 24 GB."}
    below=${html`<div class="mdl-gpus" role=${two ? "group" : "radiogroup"} aria-label="GPU">${gpusFor(m).map((g) => {
      const on = two ? d.gpus.includes(g.index) : d.gpus.length === 1 && d.gpus[0] === g.index;
      return html`<button type="button" role=${two ? "checkbox" : "radio"} aria-checked=${String(on)} class="mdl-gpu" onClick=${() => setDraft({gpus: pick(g.index)})}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" · ") || "on this PC"}</span></span></button>`;
    })}${otherGpus(m).map((g) => offGpu(g, m))}</div>`}/>`;
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kvb}, ["kv"],
        small ? (small[0] === "fast" ? null : `${small[1].charAt(0).toUpperCase()}${small[1].slice(1)}.`)
        : fit && !fit.resident ? `At this size the model and its cache do not all fit on the card: about ${fmt(fit.tier_gib)} GB of the experts stay on it, the others in RAM (the offload path), and ` +
          (fit.kv_streamed ? `about ${fmt(fit.kv_ram_gib)} GB of the cache stays in RAM too (KV streaming) - slower the deeper a chat goes.` : "the whole cache stays on the card, so the speed holds deep into a chat.")
        : fit && fit.kv_streamed ? `At this size about ${fmt(fit.kv_ram_gib)} GB of the cache stays in RAM (KV streaming): every expert stays on the card, but each token reads that part over the bus - slower the deeper a chat goes. The same answers.` : null),
      html`<${Row} k="draft" label="Drafting" flag=${"--drafting " + ({auto: "auto", dspark: "on"}[d.draft] || "off")} changed=${ch("draft")}
        hint=${(m.choices.draft.includes("dspark") ? `The model's own drafter (${m.ik2_drafter || "DSpark"}) and the prompt lookup draft tokens the model checks: the same answers, faster where the drafts are kept (code, edits). ` :
          "The prompt lookup drafts tokens the model checks (copied text): the same answers. ") +
          "Auto measures once on this PC which is fastest, or none, and keeps it. The drafter takes VRAM only where the model's plan stays as it is."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[{id: "auto", label: "Auto"}, ...(m.choices.draft.includes("dspark") ? [{id: "dspark", label: m.ik2_drafter || "DSpark"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      html`<${Row} k="images" label="Images" flag="vision" changed=${ch("images")}
        hint=${m.choices.images ? "Reads pictures in chats: the image encoder starts when a picture arrives, no VRAM kept for it (on the GPU where its free VRAM holds it, else on the CPU). Off reads text only."
          : "This model was set up without its image encoder: the setup adds it."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint=${"Several chats answered together, each with its own cache (the context shared out between them): more tokens a second in all, each answer a little slower. Where every expert stays on one GPU's VRAM; elsewhere (two GPUs, experts in RAM, the cache streamed) one at a time. Drafting is off while it is above 1. The same answers as one at a time."}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPU and memory", rows: [gpu,
      html`<${Row} k="kv" label="KV cache" flag="IK2_KV" changed=${ch("kv")}
        hint="FP8, the default: half the bytes of F16 and the faster one deep in a long context. F16: twice the VRAM a token, a little closer to the model's own numbers.">
        <${Seg} label="KV cache" value=${d.kv} options=${[{id: "fp8", label: "FP8"}, {id: "f16", label: "F16"}]}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}

// Ling-3.2-air's (maya-ling: it stops at a flag it does not know, so only its own are offered - the server's LING_KEYS;
// text only for now, one answer at a time).  Its cache's VRAM a context token: the 7 attention layers' rows by its format
// (m.ling_kv_bytes, tools/ling_fit.py's figures); m.ling_fit: the planner's split for the config's GPUs at each context.
// Drafting: On (--drafting on; a setup's --drafting auto - measured once on this PC, the faster kept - shows as On and
// stays auto until one is picked) or Off (--drafting off): the server's ling_draft_of
export function lingFitNote(fit) {
  if (!fit) return null;
  if (fit.fits_trunk === false) return "At this size the model's layers and their cache do not fit on these GPUs: a smaller context, the 8-bit cache or another GPU.";
  if (fit.resident === false) return `At this size about ${fmt(fit.vram_pct, 0)}% of the experts fit in VRAM; the others are taken from RAM${fit.ssd_gib > 0 ? " and the SSD" : ""} - slower answers.`;
  return null;
}
export const lingDraftOptions = () => [{id: "on", label: "On"}, {id: "none", label: "Off"}];
function lingFields(m, d, s, ch, gpus) {
  const kvb = (m.ling_kv_bytes || {})[d.kv] || 8064;
  const fit = same(d.gpus, s.gpus) ? ((m.ling_fit || {})[d.kv] || {})[String(d.context)] : null;   // (worked out for the config's GPUs)
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kvb}, ["kv"], lingFitNote(fit)),
      html`<${Row} k="draft" label="Drafting" flag=${"--drafting " + (d.draft === "on" ? "on" : "off")} changed=${ch("draft")}
        hint="The model's own draft block (MTP) and the prompt lookup propose tokens, and the model checks every one: the same answers, on or off. A new setup's drafting (auto: measured once on this PC, the faster kept) shows as On. A model file without the draft block runs without it.">
        <${Seg} label="Drafting" value=${d.draft} options=${lingDraftOptions()} onChange=${(v) => setDraft({draft: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: the engine's own."
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} k="kv" label="KV cache" flag="--kv" changed=${ch("kv")}
        hint=${`F16, the default: ${fmt((m.ling_kv_bytes || {}).f16 || 8064)} bytes a context token. 8-bit: ${fmt((m.ling_kv_bytes || {}).q8 || 4704)} bytes a token, more VRAM left to the experts; the engine has no measured choice between the two yet.`}>
        <${Seg} label="KV cache" value=${d.kv} options=${[{id: "f16", label: "F16"}, {id: "q8", label: "8-bit"}]}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most, from 64 to 8,192: larger reads long prompts faster and takes more VRAM. Empty: the engine's own, 2,048 or less where the VRAM is short."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The threads that compute the experts VRAM does not hold. Empty: the engine picks (the physical cores less two)."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Qwen4-35B-A3B's (maya-qwen4moe: it stops at a flag it does not know, so only its own are offered - the server's
// QWEN4MOE_KEYS; text only and one answer at a time for now, said as Hy4's are).  It computes on the GPU its build
// carries - --backend cuda / hip in the config (qwen4moeBackend) - or on the CPU, where this PC has no GPU the engine
// computes on (a config without --backend); the cache then in RAM, FP32 whatever --kv says, the GPU settings kept for
// a build that carries one; on a GPU, the cache in VRAM by its format (Q8, the default - int8 rows - or F16, the
// option: owner, 4 Dec 2026).  Its bytes a context token: the server's m.qwen4moe_kv_bytes (the fit planner's, where
// it sends them) else server.js' QWEN4MOE_KV_BYTES; m.qwen4moe_fit says at each context how the model runs there -
// resident, hybrid, unified memory or drive, with a rough speed note (a quant is never shown as too big).
// Drafting: Auto (measured once on this PC), MTP (the GGUF's own MTP layer) or Off - --drafting auto | mtp | off (the
// server's qwen4moe_draft_of)
const QWEN4MOE_CPU = "The engine runs on the CPU here (this PC has no GPU it computes on): the GPUs are a setting for a build that carries their backend.";
export function qwen4moeBackend(args) {
  const a = (args || []).map(String), i = a.indexOf("--backend");
  const b = i >= 0 && i + 1 < a.length ? a[i + 1].toLowerCase() : "cpu";
  return {cpu: "CPU", cuda: "CUDA", hip: "HIP", sycl: "SYCL"}[b] || b.toUpperCase();
}
export const qwen4moeDraftFlag = (draft) => ({auto: "auto", mtp: "mtp"}[draft] || "off");
export function qwen4moeDraftOptions(choices, now) {
  const ids = (choices && choices.draft) || [];
  return [{id: "auto", label: "Auto"}, {id: "mtp", label: "MTP"}, {id: "none", label: "Off"}]
    .filter((o) => o.id === "none" || ids.includes(o.id) || o.id === now);   // (the config's own stays shown)
}
function qwen4moeFields(m, d, s, ch, gpus) {
  const cpu = qwen4moeBackend(m.command && m.command.args) === "CPU";
  // (owner, 4 Dec 2026: int8 / Q8_0 rows are the default cache; F16 stays the option)
  const kb = {...QWEN4MOE_KV_BYTES, ...(m.qwen4moe_kv_bytes || {})}, kv = d.kv || "q8";
  const mtp = m.choices.draft.includes("mtp");
  const fit = ((m.qwen4moe_fit || {})[kv] || {})[String(d.context)];
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, cpu ? {host: kb.cpu} : {vram: kb[kv]}, cpu ? [] : ["kv"]),
      html`<${Row} after="context" label="Fit" hint=${kv === "custom" ? "No fit estimate for the custom cache in this configuration." : fit && fit.mode_name
        ? `Here the model runs ${fit.mode_name === "unified memory" ? "in unified memory" : "in " + fit.mode_name} mode: ${fit.speed}. It is never too big to offer - where the memory does not hold it, its experts are read from the drive, slower.`
        : "The memory this PC has at the context above; a quant is never refused as too big."}/>`,
      html`<${Row} k="draft" label="Drafting" flag=${"--drafting " + qwen4moeDraftFlag(d.draft)} changed=${ch("draft")}
        hint=${(mtp ? "The model's own MTP layer drafts a few tokens for the model to check: the same answers. Auto measures once on this PC whether drafting is faster, and keeps the faster. Off decodes token by token."
            : m.backend === "intel" ? "Intel GPUs decode token by token for now." : "This model file has no MTP layer: it decodes token by token.") +
          (cpu ? " The CPU backend drafts nothing yet: the choice applies once the engine runs on a GPU." : "")}>
        <${Seg} label="Drafting" value=${d.draft} options=${qwen4moeDraftOptions(m.choices, s.draft)} onChange=${(v) => setDraft({draft: v})}/><//>`,
      html`<${Row} k="images" label="Images" flag="--mmproj" changed=${ch("images")}
        hint=${m.choices.images ? "Reads pictures in chats using the vision projector (its tower runs in the engine on the CPU; holds 0 MiB of VRAM between pictures). Off reads text only."
          : "This Qwen4 config was set up without its vision projector (--mmproj): the setup adds it."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's cache in VRAM, which the experts give up. With more than one, Auto drafting leaves drafting off: pick MTP to draft several conversations.">
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint=${("One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: the engine's own." + (cpu ? ` ${QWEN4MOE_CPU}` : ""))}
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} k="kv" label="KV cache" flag="--kv" changed=${ch("kv")}
        hint=${s.kv === "custom" ? "Choosing Q8 or F16 replaces the custom cache options in this configuration."
          : cpu ? `The attention cache's format on a GPU: Q8, the default, or F16. The CPU backend keeps it in RAM at full precision (FP32, ${fmt(kb.cpu)} bytes a context token) whatever this says.`
          : `Q8, the default (int8 rows): about ${fmt(kb.q8)} bytes a context token. F16: about ${fmt(kb.f16)}, the sharper cache, more VRAM taken from the experts.`}>
        <${Seg} label="KV cache" value=${kv} options=${m.choices.kv.map((id) => ({id, label: id === "custom" ? "Custom" : id.toUpperCase()}))} onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most, from 16 to 65,536: larger reads long prompts faster, a stop waits for the pass. Empty: the engine's own, 512."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="512" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
        hint=${cpu ? "The threads that compute the model. Empty: the engine picks (one a physical core)." : "The threads that compute the experts VRAM does not hold. Empty: the engine picks (one a physical core)."}
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

function nemochonkFields(m, d, s, ch, gpus) {
  const backend = qwen4moeBackend(m.command && m.command.args), cpu = backend === "CPU";
  const kvOptions = (m.choices.kv || ["auto", "f16", "q8"]).map((id) => ({
    id, label: id === "custom" ? "Custom" : id === "auto" ? "Auto" : id.toUpperCase(),
  }));
  const mtp = m.choices.draft.includes("mtp");
  const slots = Number(d.parallel) || 1;
  const options = [{id: "auto", label: "Auto"}, {id: "mtp", label: "MTP"}, {id: "lookup", label: "Lookup"},
                   {id: "mtp+lookup", label: "Both"}, {id: "none", label: "Off"}]
    .filter(({id}) => m.choices.draft.includes(id) || id === s.draft);
  const draftHint = {
    auto: mtp ? "Auto uses the model’s MTP layer when available and looks for repeated text in each chat."
              : "This model has no MTP layer. Auto can still draft from repeated text in each chat.",
    mtp: "The model’s MTP layer proposes tokens independently for each chat.",
    lookup: "Lookup proposes text that already appeared in the same chat. It needs no MTP layer.",
    "mtp+lookup": "Each chat can use MTP and prompt lookup. This choice requires an MTP layer.",
    none: "Each chat generates one token at a time without drafting.",
  }[d.draft];
  const withMtp = mtp && d.draft !== "none" && d.draft !== "lookup";
  const bytes = !cpu && d.kv === "custom" ? 0 : nemochonkKvPerToken(cpu ? "cpu" : d.kv, slots, withMtp, d.context);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, cpu ? {host: bytes} : {vram: bytes}, ["kv", "parallel", "draft"]),
      html`<${Row} k="draft" label="Drafting" flag=${"--drafting " + (d.draft === "none" ? "off" : d.draft)} changed=${ch("draft")}
        hint=${draftHint + (d.draft === "none" ? "" : " The full model checks every proposal.")}>
        <${Seg} label="Drafting" value=${d.draft} options=${options} onChange=${(v) => setDraft({draft: v})}/><//>`,
      html`<${Row} k="images" label="Images" flag="--mmproj" changed=${ch("images")}
        hint=${m.choices.images ? "Reads pictures in chats using the vision projector (holds 0 MiB of VRAM between pictures). Off reads text only."
          : "This model was set up without its vision projector (--mmproj): the setup adds it."}>
        <${Switch} label="Images" on=${d.images} disabled=${!m.choices.images && !d.images} onChange=${(v) => setDraft({images: v})}/><//>`,
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint=${"Choose 1 to 8 conversations. Each has its own cache in " + (cpu ? "RAM." : "VRAM.") + " The drafting choice applies to every conversation."}
        warn=${slots > 8 ? "Your manual setting is preserved. Reducing it here selects 8."
          : slots > 1 && (backend === "CUDA" || backend === "HIP")
            ? "To use NVIDIA and AMD cards together, choose 1 conversation." : null}>
        <${Stepper} label="Answers at once" value=${slots} min=${1} max=${8} on=${(v) => setDraft({parallel: Math.min(8, v)})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint=${("One number for every GPU, or one per GPU in GPU order: GPU 0, GPU 1 → 2,4 (2 GB free on GPU 0, 4 GB on GPU 1). For the driver, the desktop, VR or other programs. Empty: the engine's own." + (cpu ? ` ${QWEN4MOE_CPU}` : ""))}
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU in order (e.g. 2,4), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} k="expert_cache" label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
        hint="VRAM on this model's GPU kept for the routed experts, in MiB. Auto takes all that fits. Lower it to move experts onto the helper GPU (in a mixed run, the other card)."
        below=${(() => { const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 19000, unit: "MiB", subLabel: "VRAM for experts on this model's GPU (MiB)"}); return ec.below; })()}
        warn=${whole(d.expert_cache) ? null : "A whole number of MiB, or Auto."}>
        ${(() => { const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 19000, unit: "MiB", subLabel: "VRAM for experts on this model's GPU (MiB)"}); return ec.ctl; })()}<//>`,
      html`<${Row} k="kv" label="KV cache" flag=${d.kv === "custom" ? null : "--kv"} changed=${ch("kv")}
        hint=${s.kv === "custom" ? "Choosing Auto, F16 or Q8 replaces all custom cache options, including the precision tail."
          : cpu ? `The CPU always keeps its cache in RAM at full precision (FP32, ${fmt(bytes / slots)} bytes per token per conversation).`
          : "Auto uses F16 up to 512K tokens and Q8 beyond that. Q8 leaves more GPU memory for experts."}>
        <${Seg} label="KV cache" value=${d.kv} options=${kvOptions} onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most, from 16 to 65,536: larger reads long prompts faster, a stop waits for the pass. Empty: the engine's own."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
        hint=${cpu ? "The threads that compute the model. Empty: the engine picks (one a physical core)." : "The threads that compute the experts VRAM does not hold. Empty: the engine picks (one a physical core)."}
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Hy4-flash's (maya-hy4: it stops at a flag it does not know, so only its own are offered; text only).  Its cache's VRAM a
// context token, on each GPU of a tensor-parallel group: 13 layers keep every position (maya.py's HY4_KV_BYTES)
// (... and in the smaller rows the engine takes by itself where these do not fit: serve/models.py's kv_small_from;
//  at a context KV streaming takes - kv_streamed: {ram: bytes a token, win: positions in VRAM} - the line counts RAM)
const HY4_KV_BYTES = 16640, HY4_KV_SMALL_BYTES = 9568, HY4_KV_4BIT_BYTES = 6864;
function hy4Fields(m, d, s, ch, images, gpus) {
  const mtp = m.choices.draft.includes("mtp"), dfly = m.choices.draft.includes("dfly2");
  const tpIds = [...new Set(["auto", 0].concat([s.tp, d.tp].filter((t) => t !== "auto" && t != null).map(Number)))];
  const kvSmall = d.kv === "q8" || (m.kv_small_from && Number(d.context) >= m.kv_small_from);
  const kvBytes = d.kv === "nvfp4" || d.kv === "rq4" ? HY4_KV_4BIT_BYTES : kvSmall ? HY4_KV_SMALL_BYTES : HY4_KV_BYTES;
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, (m.kv_streamed || {})[String(d.context)] || {vram: kvBytes}, ["kv"], null,
        m.context_more ? "A larger context needs more VRAM than this model's GPUs have." : null),
      html`<${Row} k="draft" label="Drafting" flag=${d.draft === "auto" ? "--drafting auto" : d.draft === "dfly2" ? "--dfly2" : "--mtp"} changed=${ch("draft")}
        hint=${mtp || dfly ? (mtp ? "The model's own MTP block drafts a few tokens for the model to check: the same answers, about twice as fast on code. " : "") +
            (dfly ? "DFly2, the model's small drafter (under 1 GB of VRAM, one GPU), drafts several tokens in one pass for the model to check: the same answers. " : "") +
            "Off decodes token by token, every byte of VRAM for the experts. Auto: measured once on this PC at the first start - whichever of these decodes fastest here is kept (another choice plans the VRAM otherwise and may word an answer slightly differently)."
          : "This pack names no MTP block."}>
        <${Seg} label="Drafting" value=${d.draft} options=${[...(mtp || dfly ? [{id: "auto", label: "Auto"}] : []), ...(mtp ? [{id: "mtp", label: "MTP"}] : []), ...(dfly ? [{id: "dfly2", label: "DFly2"}] : []), {id: "none", label: "Off"}]}
          onChange=${(v) => setDraft({draft: v})}/><//>`,
      images,
      html`<${Row} k="parallel" label="Answers at once" flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8 conversations at once in one engine: each keeps its own context's caches (in VRAM; with KV streaming on, the streamed layers in RAM as for one conversation) and its own answers' state, and each answer is decoded a step at a time in turn. The engine plans for all of them at every start, so a larger N leaves the routed experts less VRAM. Not with --gpu-fetch, --tp above 1, --snap-every, --kv-spill or HY4_KV_GROW."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label="Answers at once" value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} k="tp" label="Tensor parallel" flag="--tp" changed=${ch("tp")}
        hint="Auto: every layer shared by the largest group of equal GPUs, the fastest GPU holding the head and the drafts; where no group fits, the layers split across the GPUs. Off always splits the layers."
        warn=${typeof d.tp === "number" && d.tp > d.gpus.length ? `A group of ${d.tp} needs at least ${d.tp} GPUs picked.` : null}>
        <${Seg} label="Tensor parallel" value=${d.tp} options=${tpIds.map((t) => ({id: t, label: t === "auto" ? "Auto" : t ? String(t) : "Off"}))}
          onChange=${(v) => setDraft({tp: v})}/><//>`,
      html`<${Row} k="reserve" label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: the engine's own."
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} k="kv" label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="Auto, the default: F16 rows where the context fits with them, 8-bit rows only where it needs them. 8-bit: the smaller rows at every context - on a small card they leave room for the DFly2 drafter (the setup's --fast-drafting on): faster drafting, slightly different wording than the default. NVFP4 / RQ4: 4-bit latent rows (400 bytes a row, opt-in; slightly different wording than F16/Q8).">
        <${Seg} label="KV cache" value=${d.kv} options=${[{id: "auto", label: "Auto"}, ...(d.kv === "f16" || s.kv === "f16" ? [{id: "f16", label: "F16"}] : []), {id: "q8", label: "8-bit"}, {id: "nvfp4", label: "NVFP4"}, {id: "rq4", label: "RQ4"}]}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} k="prefill" label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most: larger reads long prompts faster and takes more VRAM. Empty: the engine picks at every start - 4096, 2048 or 1024, the largest that fits beside the model and the pictures. On a small card, a new context size puts the setup's own chunk back unless you changed it here."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} k="cpu_threads" label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The CPU lane's threads, which compute the experts VRAM does not hold. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// the command as "--flag value" pairs, one a line; the pairs the saved command does not have are the changes
function pairs(args) {
  const out = [];
  for (let i = 0; i < args.length; i += 1) {
    const a = String(args[i]), v = args[i + 1];
    if (v != null && a.startsWith("--") && !String(v).startsWith("--")) { out.push([a, String(v)]); i += 1; } else out.push([a, null]);
  }
  return out;
}
function Command({c, saved}) {
  if (!c) return null;
  const was = new Set(pairs(saved ? saved.args : []).map((p) => p.join(" ")));
  const envWas = (saved && saved.env) || {};       // (a variable is new when the saved command has it otherwise)
  const segs = [];
  for (const [k, v] of Object.entries(c.env || {})) segs.push({t: `${k}=${v} \\\n`, cls: saved && envWas[k] !== v ? "is-new" : "c-env"});
  segs.push({t: c.exe, cls: "c-exe"});
  for (const [a, v] of pairs(c.args)) {
    const isNew = saved && !was.has([a, v].join(" "));
    segs.push({t: " \\\n  ", cls: ""}, {t: a, cls: isNew ? "is-new" : "c-flag"});
    if (v != null) segs.push({t: ` ${v}`, cls: isNew ? "is-new" : ""});
  }
  return html`<pre class="mdl-cmd">${segs.map((x) => html`<span class=${x.cls}>${x.t}</span>`)}</pre>`;
}

function Editor({m}) {
  const d = MS.draft, s = m.settings;
  if (!d) return null;
  const rows = d.envRows || Object.entries(d.env || {});
  const setEnv = (r) => setDraft({envRows: r});
  const tabs = [...fieldsOf(m, d), {label: "Advanced", adv: true}];
  const tab = Math.min(MS.tab, tabs.length - 1);
  const sent = toSend(d);
  const keys = Object.keys(s);
  const changed = keys.filter((k) => !same(sent[k], s[k]));
  const envChanged = !same(sent.env, s.env);
  const bad = Object.entries(d).some(([k, v]) => badField(k, v));
  const canSave = changed.length > 0 && !bad && !MS.check && !MS.saving && !MS.restart;
  const restarts = m.running && MS.data.restarts;
  // (the running model's context size alone, on a server that reloads it in place: Settings' reload, not a restart)
  const ctxOnly = m.running && changed.length === 1 && changed[0] === "context" && !envChanged && !!S.ctxInfo && !S.reload;
  const tabDot = (t) => (t.adv ? envChanged : t.rows.some((r) => r && r.props && r.props.changed));
  const tabWarn = (t) => !t.adv && t.rows.some((r) => r && r.props && r.props.warn);
  const keysOf = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    MS.tab = (tab + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
    emit();
    setTimeout(() => { const b = e.currentTarget && e.currentTarget.querySelector('[aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const id = `mdl-${m.file.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<div class="mdl-edit" role="region" aria-label=${`Engine settings for ${titleOf(m)}`}>
    <div class="mdl-edit__head"><h3>Engine settings</h3><code>${m.file}</code></div>
    <div class="mdl-tabs" role="tablist" aria-label="Engine settings" onKeyDown=${keysOf}>
      ${tabs.map((t, i) => html`<button type="button" role="tab" id=${`${id}-t${i}`} aria-controls=${`${id}-p`} aria-selected=${String(i === tab)}
        tabIndex=${i === tab ? 0 : -1} onClick=${() => { MS.tab = i; emit(); }}>${t.label}
        ${tabWarn(t) ? html`<i class="mdl-dot mdl-dot--warn" role="img" aria-label="needs a look"></i>`
          : tabDot(t) ? html`<i class="mdl-dot" role="img" aria-label="changed"></i>` : null}</button>`)}
    </div>
    <div class="mdl-panel" role="tabpanel" id=${`${id}-p`} aria-labelledby=${`${id}-t${tab}`}>
      ${tabs[tab].adv ? html`
        <${Row} label="Environment" flag="env" changed=${envChanged} hint=${html`Variables the engine starts with, as the setup's <code>--env KEY=VALUE</code> writes them.`}
          below=${html`<div class="mdl-env">${rows.map(([k, v], i) => html`<div class="mdl-env__row" key=${i}>
              <input class="input mdl-mono" aria-label="Variable name" placeholder="NAME" value=${k}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [e.target.value.trim(), r[1]] : r)))}/>
              <span aria-hidden="true">=</span>
              <input class="input mdl-mono" aria-label=${`Value of ${k || "the variable"}`} placeholder="value" value=${v}
                onInput=${(e) => setEnv(rows.map((r, j) => (j === i ? [r[0], e.target.value] : r)))}/>
              <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Remove ${k || "this variable"}`}
                onClick=${() => setEnv(rows.filter((_, j) => j !== i))}><${Icon} name="close" sm/></button></div>`)}
            <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => setEnv([...rows, ["", ""]])}><${Icon} name="plus" sm/>Add a variable</button></div>`}/>
        <div class="mdl-field mdl-field--last"><span class="mdl-field__text"><span class="mdl-field__name"><span>The engine's command</span></span>
          <span class="mdl-field__hint">What Maya runs from this config, changes in purple. A setup run again keeps these settings.</span></span>
          <${Command} c=${MS.preview} saved=${m.command}/></div>`
      : tabs[tab].rows}
    </div>
    ${MS.check ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.check}</div>` : null}
    ${changed.length ? html`<p class="mdl-note">${ctxOnly
      ? `The model reloads with a ${ctxfmt(sent.context)} context in place (a few minutes), as Settings › Chat defaults does; ${m.file} keeps it for the next start too.`
      : restarts
      ? `Maya starts again with these settings after the answer being written; the model loads again (a few minutes). The settings before stay in ${m.file}.prev.`
      : m.running ? `Saved into ${m.file}; they apply from Maya's next start (this server was not started by maya.sh or START-MAYA.bat).`
      : `Saved into ${m.file}; ${titleOf(m)} starts with them when you switch to it.`}</p>` : null}
    <div class="mdl-edit__foot">
      <span class=${`mdl-count${changed.length ? " is-on" : ""}`}>${changed.length ? `${changed.length} change${changed.length === 1 ? "" : "s"}` : "No changes"}</span>
      <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => { MS.draft = JSON.parse(JSON.stringify(m.setup)); setDraft({}); }}
        disabled=${same(toSend(d), toSend(m.setup))}><${Icon} name="undo" sm/>Reset to the setup's values</button>
      <span class="mdl-grow"></span>
      <button type="button" class="btn btn--secondary" onClick=${closeSheet}>Cancel</button>
      ${ctxOnly ? html`<button type="button" class="btn btn--primary" disabled=${!canSave} onClick=${() => reloadContext(sent.context)}>
          Reload with ${ctxfmt(sent.context)}</button>`
        : html`<button type="button" class="btn btn--primary" disabled=${!canSave} onClick=${() => saveSettings(m)}>
        ${MS.saving ? "Saving…" : restarts ? "Save and restart" : "Save"}</button>`}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ deleting a model (POST /api/models/delete)
// MS.del: the dialog ({m, plan: what its files are (a dry run), files: the box ticked, then: the model to switch to
// when m is the one running, busy, err, from: the button}); MS.gone: what was deleted, said at the top of the page
const bytes = (b) => (b >= 1e9 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : b >= 1e6 ? `${fmt(b / 1e6)} MB`
  : b >= 1e3 ? `${fmt(b / 1e3)} KB` : `${fmt(b || 0)} bytes`);
const nameOf = (file) => { const x = MS.data && MS.data.models.find((m) => m.file === file); return x ? titleOf(x) : file; };
const and = (xs) => (xs.length > 1 ? `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}` : xs[0] || "");
// the models the running one can be switched to before it is deleted (the most recently used first)
const startable = () => (MS.data ? MS.data.models.filter((x) => !x.running && x.ok) : []);

// why a model's Delete is off, said beside it (null: it can be deleted). The running one: only by switching to another
// model first (Maya deletes it at the next start, once nothing runs from it); never while it is loaded.
function deleteBlock(m) {
  if (MS.restart) return "Maya is starting again: delete when it is back.";
  if (!m.running) return null;
  if (!MS.data.restarts) return "It is the model running now. This server cannot switch by itself: start Maya with another model, then delete this one.";
  if (!startable().length) return "It is the model running now, and no other model here can start instead: set up another one first.";
  return null;
}

async function askDelete(m) {
  if (deleteBlock(m)) return;
  const d = {m, plan: MS.plans[m.file] && !MS.plans[m.file].loading ? MS.plans[m.file] : null, files: false,
             then: m.running ? (startable()[0] || {}).file || null : null, busy: false, err: null, from: document.activeElement};
  d.files = !!(d.plan && d.plan.ok && d.plan.items.length);   // (Delete frees the disk: its files ticked, named first)
  MS.del = d;
  emit();
  if (d.plan) return;
  const p = await loadPlan(m, true);
  if (MS.del !== d) return;
  d.plan = p;
  d.files = !!(p.ok && p.items.length);
  emit();
}

function closeDelete() {
  const d = MS.del;
  if (!d || d.busy) return;
  MS.del = null;
  emit();
  if (d.from && d.from.focus && document.contains(d.from)) d.from.focus();
}

async function deleteModel() {
  const d = MS.del;
  if (!d || d.busy || !d.plan) return;
  d.busy = true;
  d.err = null;
  emit();
  try {
    const out = await api("api/models/delete", {method: "POST", body: {file: d.m.file, files: d.files, then: d.then}});
    if (out.deleting) {                              // (the running one: Maya switches, the next start deletes it)
      MS.del = null;
      MS.sheet = null;
      closeEditor();
      watchRestart({why: "switch", file: out.to, name: nameOf(out.to)});
      return;
    }
    MS.gone = {name: titleOf(d.m), files: d.files, freed: out.freed, folder: d.m.folder, users: []};
    MS.del = null;
    if (MS.sheet && MS.sheet.file === d.m.file) { MS.sheet = null; closeEditor(); }
    await loadModels();
    const h = document.querySelector(".mdl__page h1");
    if (h) { h.tabIndex = -1; h.focus(); }         // (its card is gone: the keyboard goes to the page's top)
  } catch (e) {
    d.busy = false;
    d.err = `It was not deleted: ${e.message}`;
    emit();
  }
}

// its files, said: "Its 3 GGUF files, the pack Maya built from them, its image encoder and its DFlash2 drafter (0.7 GB)."
function filesSaid(p) {
  const parts = [];
  if (p.gguf) parts.push(p.gguf === 1 ? "its GGUF file" : `its ${p.gguf} GGUF files`);
  if (p.pack) parts.push(p.gguf ? "the pack Maya built from them" : "the pack Maya built");
  if (p.vision) parts.push("its image encoder");
  if (p.drafter != null) parts.push(`its DFlash2 drafter (${bytes(p.drafter)})`);
  const s = and(parts);
  return s ? `${s[0].toUpperCase()}${s.slice(1)}.` : "";
}

// what deleting it deletes (each folder or file, its size) and what stays because another model uses it
const GOES = {folder: "Its folder", pack: "The pack Maya built", gguf: "A model file", vision: "Its image encoder", drafter: "Its DFlash2 drafter",
              calibration: "What it measured on this PC"};
const STAYS = {folder: "The folder", pack: "The pack", vision: "The image encoder", drafter: "The DFlash2 drafter"};
const baseName = (p) => String(p).split(/[\\/]/).filter(Boolean).pop() || String(p);
function PlanList({p}) {
  const shared = p.shared || [];
  return html`${p.items.length ? html`<ul class="mdl-files" aria-label="Deleted with it">${p.items.map((i) => html`<li key=${i.path}>
      <${Icon} name=${i.what === "folder" ? "folder" : "disk"} sm/>
      <span class="mdl-files__text"><span><b>${baseName(i.path)}</b> · ${GOES[i.what] || i.what}</span><code>${i.path}</code></span>
      <b class="mdl-files__size">${bytes(i.bytes)}</b></li>`)}</ul>` : null}
    ${shared.length ? html`<div class="mdl-files__cap">Kept: another model uses ${shared.length > 1 ? "them" : "it"}</div>
      <ul class="mdl-files mdl-files--kept" aria-label="Kept, another model uses them">${shared.map((s) => {
        const users = and((s.users || []).map(nameOf));
        return html`<li key=${`${s.what}:${s.path}`}><${Icon} name=${s.what === "folder" ? "folder" : "disk"} sm/>
          <span class="mdl-files__text"><span><b>${s.what === "gguf" ? `${s.files} model file${s.files === 1 ? "" : "s"}` : STAYS[s.what] || s.what}</b>
            ${" "}· ${users} ${(s.users || []).length > 1 ? "use" : "uses"} ${s.what === "gguf" && s.files > 1 ? "them" : "it"} too</span><code>${s.path}</code></span>
          <span class="mdl-files__size">stays</span></li>`;
      })}</ul>` : null}
    ${p.linked ? html`<p class="mdl-del__note">${p.linked} file${p.linked === 1 ? " in it is a hard link" : "s in it are hard links"} of another
      model's copy: deleting ${p.linked === 1 ? "it" : "them"} frees nothing, and that copy stays (not counted above).</p>` : null}
    ${(p.kept || []).map((k) => html`<p class="mdl-del__note">${k}</p>`)}`;
}

function DeleteDialog() {
  const box = useRef(null);
  useEffect(() => {   // (it destroys something: the keyboard starts on Cancel, so a stray Enter does not confirm it)
    setTimeout(() => { const b = box.current && box.current.querySelector(".dialog__actions .btn--secondary"); if (b) b.focus(); }, 0);
  }, []);
  const d = MS.del;
  if (!d) return null;
  const m = d.m, p = d.plan;
  const can = !!(p && p.ok && p.items.length);
  const files = can && d.files;
  const to = m.running ? startable() : [];
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape") { e.stopPropagation(); closeDelete(); }
  };
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeDelete(); }}>
    <div ref=${box} class="dialog mdl-del" role="dialog" aria-modal="true" aria-labelledby="mdl-del-title" onKeyDown=${keys}>
      <div class="dialog__head"><h2 id="mdl-del-title">Delete ${titleOf(m)}?</h2>
        <button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${closeDelete}><${Icon} name="close"/></button></div>
      <div class="dialog__body">
        <p>Maya takes it off this list: its config <code>${m.file}</code>${m.script ? html` and its start script <code>${m.script}</code>` : null}. Your chats stay.</p>
        ${m.running ? html`<div class="mdl-del__to" role="radiogroup" aria-labelledby="mdl-del-to">
          <p id="mdl-del-to">It is running now, so it is not deleted while it is loaded: Maya switches to another model first (a few minutes), then deletes it:</p>
          ${to.map((x) => html`<button type="button" role="radio" aria-checked=${String(d.then === x.file)} key=${x.file} disabled=${d.busy}
            class=${`mdl-del__box mdl-del__box--radio${d.then === x.file ? " is-on" : ""}`} onClick=${() => { d.then = x.file; emit(); }}>
            <span class="mdl-del__check" aria-hidden="true"></span>
            <span class="mdl-del__text"><span class="mdl-del__top"><b>${titleOf(x)}</b></span><code>${x.file}</code></span></button>`)}</div>` : null}
        ${!p ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
          : can ? html`<button type="button" role="checkbox" aria-checked=${String(files)} class=${`mdl-del__box${files ? " is-on" : ""}`}
              disabled=${d.busy} onClick=${() => { d.files = !d.files; emit(); }}>
              <span class="mdl-del__check" aria-hidden="true">${files ? html`<${Icon} name="check" sm/>` : null}</span>
              <span class="mdl-del__text">
                <span class="mdl-del__top"><b>Also delete its downloaded files</b><b class="mdl-del__size">${bytes(p.bytes)}</b></span>
                <span>${filesSaid(p)}${(p.shared || []).length ? "" : " No other model uses them."}</span></span></button>`
          : html`<p class="mdl-del__note">${p.ok ? "Its files are not on this PC any more." : `Its files stay: ${p.why}.`}</p>`}
        ${p && p.ok ? html`<${PlanList} p=${p}/>` : null}
        ${files ? html`<div class="mdl-warn">This cannot be undone. To use this model again, the setup ${p.gguf
          ? `downloads its ${bytes(p.bytes)} again` : "builds its pack again"}.</div>` : null}
        ${d.err ? html`<div class="mdl-warn mdl-warn--err" role="alert">${d.err}</div>` : null}
      </div>
      <div class="dialog__actions">
        <button type="button" class="btn btn--secondary" disabled=${d.busy} onClick=${closeDelete}>Cancel</button>
        <button type="button" class="btn btn--danger" disabled=${d.busy || !p || (m.running && !d.then)} onClick=${deleteModel}>
          ${d.busy ? (m.running ? "Switching…" : "Deleting…") : `${m.running ? "Switch, then delete " : "Delete "}${files ? `it and ${bytes(p.bytes)}` : "it from the list"}`}</button>
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ the sheet
function Overview({m}) {
  const about = [backendOf(m), size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const facts = [["Config", m.path, true], ["Start script", m.script ? `./${m.script}` : "–", !!m.script], ["Model folder", m.folder || "–", true],
                 ["Port", m.port ? String(m.port) : "8080"], ["API model name", m.model, true],
                 ["Last used", m.running ? "running now" : m.used ? relTime(m.used * 1000) : "not yet"]];
  return html`<div class="mdl-sheet__sec">
    ${m.missing ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./maya.sh --setup</code>).</div>` : null}
    <dl class="mdl-facts">${[["Setup", about], ...facts].map(([k, v, mono]) => html`<dt>${k}</dt><dd class=${mono ? "mdl-mono-dd" : ""}>${v}</dd>`)}</dl>
  </div>`;
}

function Storage({m}) {
  const p = MS.plans[m.file], why = deleteBlock(m), L = MS.data && MS.data.leftovers;
  const toLeft = () => {
    closeSheet();
    setTimeout(() => { const el = document.getElementById("mdl-left"); if (el) { el.scrollIntoView({block: "start", behavior: "smooth"}); el.focus(); } }, 0);
  };
  return html`<div class="mdl-sheet__sec">
    ${!p || p.loading ? html`<p class="mdl-del__note" role="status">Looking at its files…</p>`
      : !p.ok ? html`<p class="mdl-del__note">Deleting it takes it off the list only. Its files stay: ${p.why}.</p>`
      : html`<p class="mdl-sheet__lead">${p.items.length > 1 ? html`Deleting it with its files frees <b>${bytes(p.bytes)}</b> on the disk:`
          : p.items.length ? "Deleting it with its files frees this on the disk:"
          : "Its files are not on this PC any more: deleting it takes it off the list."}</p>
        <${PlanList} p=${p}/>`}
    <div class="mdl-sheet__del">
      <button type="button" class="btn btn--danger" aria-haspopup="dialog" disabled=${!!why} aria-describedby=${why ? "mdl-del-why" : undefined}
        onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete ${titleOf(m)}</button>
      ${why ? html`<span id="mdl-del-why" class="mdl-del__note">${why}</span>` : null}
    </div>
    ${L && L.items && L.items.length ? html`<button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${toLeft}>
      Files no model uses: ${bytes(L.bytes)}<${Icon} name="chevron-right" sm/></button>` : null}
  </div>`;
}

function Sheet() {
  const box = useRef(null);
  const s = MS.sheet, m = s && MS.data && MS.data.models.find((x) => x.file === s.file);
  useEffect(() => {
    setTimeout(() => { const b = box.current && box.current.querySelector('.mdl-sheet__tabs [aria-selected="true"]'); if (b) b.focus(); }, 0);
  }, []);
  if (!m) return null;
  const tabs = SHEET_TABS.map((t) => ({...t, off: t.id === "engine" && !m.ok}));
  const keys = (e) => {
    if (MS.del) return;                              // (the delete dialog over it has the keyboard)
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); closeSheet(); }
  };
  const tabKeys = (e) => {
    if (!["ArrowRight", "ArrowLeft"].includes(e.key)) return;
    e.preventDefault();
    const on = tabs.filter((t) => !t.off), i = on.findIndex((t) => t.id === s.tab);
    sheetTab(m, on[(i + (e.key === "ArrowRight" ? 1 : -1) + on.length) % on.length].id);
    setTimeout(() => { const b = box.current && box.current.querySelector('.mdl-sheet__tabs [aria-selected="true"]'); if (b) b.focus(); }, 0);
  };
  const r = MS.restart, stopping = m.running && r && r.why === "switch", restarting = m.running && r && r.why === "settings";
  const pill = m.running ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || MS.loadBusy ? "info" : MS.data.loaded ? "accent" : "warn"}`}>
      <i class="status__dot"></i>${stopping ? "Stopping…" : restarting ? "Restarting…" : MS.loadBusy ? "Loading…" : MS.data.loaded ? "Running" : "Unloaded"}</span>`
    : !m.ok ? html`<span class="pill pill--warn">${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>` : null;
  return html`<div class="dialog-scrim mdl-sheet-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) closeSheet(); }}>
    <div ref=${box} class="dialog mdl-sheet" role="dialog" aria-modal="true" aria-labelledby="mdl-sheet-title" onKeyDown=${keys}>
      <div class="dialog__head mdl-sheet__head"><${ModelLogo} model=${m.model} size=${40}/>
        <span class="mdl-sheet__name"><h2 id="mdl-sheet-title">${shownOf(m)}</h2><span class="mdl-badge">${m.quant}</span></span>
        ${pill}<button type="button" class="icon-btn dialog__close" aria-label="Close" onClick=${closeSheet}><${Icon} name="close"/></button></div>
      <div class="mdl-tabs mdl-sheet__tabs" role="tablist" aria-label=${`${titleOf(m)}`} onKeyDown=${tabKeys}>
        ${tabs.map((t) => html`<button type="button" role="tab" id=${`mdl-sheet-t-${t.id}`} aria-controls="mdl-sheet-p" aria-selected=${String(t.id === s.tab)}
          tabIndex=${t.id === s.tab ? 0 : -1} disabled=${t.off} title=${t.off ? "It can't start: its files are missing" : undefined}
          onClick=${() => sheetTab(m, t.id)}>${t.label}</button>`)}</div>
      <div class="dialog__body mdl-sheet__body" role="tabpanel" id="mdl-sheet-p" aria-labelledby=${`mdl-sheet-t-${s.tab}`}>
        ${s.tab === "engine" ? html`<${Editor} m=${m}/>` : s.tab === "storage" ? html`<${Storage} m=${m}/>` : html`<${Overview} m=${m}/>`}
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ downloading (GET /api/catalog, POST /api/pull)
// MS.cat: {models: what the setup can download, pull: the download running (or the last one)}.  The download is the
// setup's own (curl with resume, the sha256 check, the pack, the config), run by the server: it goes on if the page closes.
const pulling = (p) => !!p && (p.state === "starting" || p.state === "downloading");
let pullTimer = null;

export async function loadCatalog() {
  try { MS.cat = await api("api/catalog"); MS.catErr = null; } catch (e) { MS.catErr = e.message; }
  emit();
  watchPull();
}

function watchPull() {
  if (pullTimer || !pulling(MS.cat && MS.cat.pull)) return;
  pullTimer = setTimeout(async () => {
    pullTimer = null;
    try {
      const was = MS.cat.pull, out = await api("api/pull/status");
      MS.cat.pull = out.pull;
      if (was && out.pull && was.state !== out.pull.state && out.pull.state === "success") {
        toast("success", "Download finished", `${out.pull.model} is on this PC and in the list.`, 8000);
        await loadModels();
        loadCatalog();
        return;
      }
      if (out.pull && out.pull.state === "error") toast("error", "The download stopped", out.pull.error || "", 10000);
    } catch (e) { /* the server is busy or restarting: asked again */ }
    emit();
    watchPull();
  }, 2000);
}

async function startPull(c) {
  try {
    const out = await api("api/pull", {method: "POST", body: {model: c.id, detach: true}});
    MS.cat.pull = out.pull;
  } catch (e) {
    toast("error", "The download did not start", e.message, 8000);
  }
  emit();
  watchPull();
}

async function cancelPull() {
  if (!(await confirmDialog("Cancel the download?", "<p>What is downloaded stays; the next download continues from it.</p>", "Cancel the download"))) return;
  try { await api("api/pull/cancel", {method: "POST", body: {}}); } catch (e) { toast("error", "Not cancelled", e.message, 6000); }
  loadCatalog();
}

function Download() {
  const C = MS.cat, p = C && C.pull, busy = pulling(p);
  const row = (c) => {
    const mine = p && p.model === c.id && (busy || p.state === "error");
    const pct = mine && p.percent != null ? p.percent : null;
    return html`<div class="mdl-dl" key=${c.id}>
      <span class="mdl-dl__name"><b>${c.name}</b>${c.recommended ? html` <span class="pill pill--accent">Recommended</span>` : null}<span>${[c.group === "other" && c.by ? `by ${c.by}` : "",
        c.size_gb ? `about ${fmt(c.size_gb, 0)} GB` : "size shown when it starts", c.note || ""].filter(Boolean).join(" · ")}</span></span>
      ${c.installed ? html`<span class="pill pill--accent">Installed</span>`
        : mine && busy ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${cancelPull}>Cancel</button>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => startPull(c)}><${Icon} name="download" sm/>Download</button>`}
      ${mine ? html`<div class="mdl-dl__bar" role=${busy ? "progressbar" : "alert"} aria-valuemin="0" aria-valuemax="100" aria-valuenow=${pct == null ? undefined : pct}
          aria-label=${`Downloading ${c.name}`}><i style=${`width:${pct == null ? 4 : pct}%`}></i></div>
        <span class="mdl-dl__txt">${p.state === "error" ? `It stopped: ${p.error}`
          : p.total ? `${bytes(p.completed)} of ${bytes(p.total)}${pct != null ? ` (${pct}%)` : ""}${p.bytes_per_s ? ` · ${fmt(p.bytes_per_s / 1e6, 0)} MB/s` : ""}`
          : p.message || "The setup is starting…"}</span>` : null}
    </div>`;
  };
  return html`<section class="card mdl-add" aria-label="Download a model">
    <b>Download a model</b>
    <span>The setup's own download: it resumes where it stopped, checks every file's sha256, then builds the pack and writes the model's config, which appears in the list.</span>
    ${MS.catErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.catErr}</div>` : !C ? html`<span role="status">Reading the catalog…</span>`
      : html`${C.models.filter((c) => c.top).map(row)}
        ${C.models.filter((c) => !c.top && c.group !== "other" && !qwen4moeRow(c) && !ds1214Row(c)).map(row)}
        ${C.models.some(ds1214Row) ? html`<b class="mdl-add__group">DeepSeek-V4.1-Flash-1214</b>
          <span>${C.models.some((c) => ds1214Row(c) && c.group !== "other") ? DS1214_DOWNLOADS : DS1214_DOWNLOADS_SOON}</span>
          ${C.models.filter((c) => ds1214Row(c) && c.group !== "other").map(row)}
          ${C.models.filter((c) => ds1214Row(c) && c.group === "other").map(row)}` : null}
        ${C.models.some((c) => c.group === "other" && !qwen4moeRow(c) && !ds1214Row(c)) ? html`<b class="mdl-add__group">Other quants</b>
          <span>Files by other makers that the setup also downloads and runs: the same download, checks and pack.</span>
          ${C.models.filter((c) => c.group === "other" && !qwen4moeRow(c) && !ds1214Row(c)).map(row)}` : null}
        ${C.models.some((c) => qwen4moeRow(c) && !c.top) ? html`<b class="mdl-add__group">Qwen4-35B-A3B</b>
          <span>${QWEN4MOE_DOWNLOADS}</span>
          ${C.models.filter((c) => qwen4moeRow(c) && !c.top).map(row)}` : null}`}
  </section>`;
}
// Qwen4-35B-A3B's rows (the catalog's family qwen4moe: unsloth's GGUFs, the ids qwen4-<key> - tools/maya_quants.py
// QWEN4_QUANTS) under a heading of their own: no pack is built for them, the engine reads the files in place
const qwen4moeRow = (c) => c.family === "qwen4moe";
// DeepSeek-V4.1-Flash-1214's rows (the catalog's section "deepseek-1214"): a heading of their own, Maya's Maya-XS
// first (recommended), then unsloth's GGUFs - each with Maya's n-gram tables, drafter and vision tower
const ds1214Row = (c) => c.section === "deepseek-1214";
export const DS1214_DOWNLOADS = "The newer DeepSeek checkpoint. Maya's own Maya-XS, Maya-S and Maya-M first; unsloth's GGUFs and LibertAIDAI's EXL3 quants below them, " +
  "with Maya's n-gram tables, drafter and vision tower (GGUFs) or DeepSeek's 1214 Engram tables (EXL3).";
export const DS1214_DOWNLOADS_SOON = "The newer DeepSeek checkpoint in unsloth's GGUFs, each with Maya's n-gram tables, " +
  "drafter and vision tower. Maya's own Maya-XS appears here, recommended, once it is published.";
export const QWEN4MOE_DOWNLOADS = "FITQ and GGUF quants (including unsloth's and ISTA-DASLab's): the " +
  "same download and checks, then the engine reads the files in place (no pack). One answer at a time for now.";

// ------------------------------------------------------------------ files no model uses (POST /api/models/leftovers)
async function deleteLeftover(x) {
  const what = [x.pack ? "a pack Maya built" : null, x.hub ? "a download from Hugging Face" : null].filter(Boolean);
  const ok = await confirmDialog(`Delete ${x.name}?`,
    `<p>Maya deletes ${x.folder ? "this folder and everything in it" : "this file"}: <b>${esc(bytes(x.bytes))}</b> at ` +
    `<code>${esc(x.path)}</code>.</p><p>${what.length ? `It holds ${esc(and(what))}. ` : "Maya's setup may not have made it. "}` +
    "No model on this list runs from it. This cannot be undone.</p>", `Delete ${bytes(x.bytes)}`, true);
  if (!ok) return;
  try {
    const out = await api("api/models/leftovers", {method: "POST", body: {path: x.path}});
    toast("success", `${x.name} is deleted`, `${bytes(out.freed)} freed on the disk.`, 6000);
  } catch (e) {
    toast("error", `${x.name} was not deleted`, e.message, 10000);
  }
  loadModels();
}

function Leftovers({L}) {
  if (!L || !L.items || !L.items.length) return null;
  return html`<section class="card mdl-left" id="mdl-left" tabIndex="-1" aria-labelledby="mdl-left-title">
    <div class="mdl-left__head"><b id="mdl-left-title">Files no model uses</b><b class="mdl-del__size">${bytes(L.bytes)}</b></div>
    <span class="mdl-left__sub">In ${and(L.folders)}, and no model on this list runs from them: a model deleted by hand, or set up
      again somewhere else. Maya may not have downloaded all of them, so look before you delete.</span>
    <ul class="mdl-left__list">${L.items.map((x) => html`<li key=${x.path}>
      <span class="mdl-left__text"><span class="mdl-left__name"><${Icon} name=${x.folder ? "folder" : "disk"} sm/><b>${x.name}</b>
        ${x.pack ? html`<span class="mdl-badge">Maya pack</span>` : null}${x.hub ? html`<span class="mdl-badge">Hugging Face</span>` : null}</span>
        <code>${x.path}</code><span>${bytes(x.bytes)} · changed ${relTime(x.modified * 1000)}</span></span>
      <button type="button" class="btn btn--ghost btn--sm" aria-label=${`Delete ${x.name}`} disabled=${!!MS.restart}
        onClick=${() => deleteLeftover(x)}><${Icon} name="trash" sm/>Delete</button></li>`)}</ul>
  </section>`;
}

// ------------------------------------------------------------------ a model's card
function groupModels(list) {
  const by = new Map();
  for (const m of list) {
    const k = modelKey(m);
    if (!by.has(k)) by.set(k, []);
    by.get(k).push(m);
  }
  return [...by.values()];
}

// One card per model + quant, even when it has a config per engine (e.g. NemoChonk on CUDA or on Intel Arc SYCL): the
// card's Engine picker chooses the config the card's actions (Switch, Engine settings, ...) target; running wins by default.
function ModelCard({ms}) {
  const key = modelKey(ms[0]);
  const running = ms.find((x) => x.running);
  const chosen = (MS.pick && MS.pick[key]) || (running && running.file) ||
    (ms.slice().sort((a, b) => (b.used || 0) - (a.used || 0))[0] || ms[0]).file;
  const m = ms.find((x) => x.file === chosen) || ms[0];
  return html`<${Card} m=${m}/>`;
}

function Card({m}) {
  const s = m.settings, r = MS.restart, sheet = MS.sheet && MS.sheet.file === m.file ? MS.sheet.tab : null;
  const stopping = m.running && r && r.why === "switch", restarting = m.running && r && r.why === "settings";
  const loading = r && r.why === "switch" && r.file === m.file;
  // (Qwen4-35B-A3B on the CPU: no GPU computes it - its GPUs are kept for later)
  const chips = [["Context", ctxfmt(s.context)], ["Draft", DRAFTS[s.draft] || s.draft],
                 ["GPUs", (m.family === "qwen4moe" || m.family === "nemochonk") && backendOf(m) === "CPU" ? "none (CPU)" : s.gpus.join(", ") || "–"],
                 ["Images", s.images ? "on" : m.choices.text_only || m.family === "ling" || m.family === "qwen4moe" ? "text only" : "off"], ...(s.parallel > 1 ? [["At once", String(s.parallel)]] : [])];
  const about = [backendOf(m), size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const why = deleteBlock(m);
  return html`<section class=${`card mdl-card${m.running ? " is-running" : ""}${loading ? " is-loading" : ""}`} aria-label=${titleOf(m)}>
    <div class="mdl-card__head">
      <${ModelLogo} model=${m.model} size=${44}/>
      <span class="mdl-card__name"><span><b>${shownOf(m)}</b><span class="mdl-badge">${m.quant}</span></span>
        <span class="mdl-card__about">${about}</span></span>
      ${m.running ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || MS.loadBusy ? "info" : MS.data.loaded ? "accent" : "warn"}`} role="status">
          <i class=${`status__dot${stopping || restarting || MS.loadBusy ? " is-pulse" : ""}`}></i>${stopping ? "Stopping…" : restarting ? "Restarting…"
            : MS.loadBusy ? "Loading…" : MS.data.loaded ? "Running" : "Unloaded"}</span>`
        : loading ? html`<span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>Loading…</span>`
        : !m.ok ? html`<span class="pill pill--warn" title=${m.missing || ""}>${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${!!r} onClick=${() => switchTo(m)}><${Icon} name="swap" sm/>Switch to this</button>`}
    </div>
    <div class="mdl-chips">${chips.map(([k, v]) => html`<span class="mdl-chip"><span>${k}</span><b>${v}</b></span>`)}</div>
    ${m.missing && !m.running ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./maya.sh --setup</code>).</div>` : null}
    <div class="mdl-card__foot">
      <span class="mdl-card__file"><code>${m.file}</code><span>·</span><span>${m.running ? "running now" : m.used ? `last used ${relTime(m.used * 1000)}` : ""}</span></span>
      <span class="mdl-card__acts">
        ${m.running ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => showView("monitor")}><${Icon} name="activity" sm/>Monitor</button>` : null}
        ${m.running && MS.data.can_unload && !r ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${!!MS.loadBusy}
          onClick=${() => loadOrUnload(MS.data.loaded ? "unload" : "load")}><${Icon} name=${MS.data.loaded ? "stop" : "refresh"} sm/>${MS.data.loaded ? "Unload" : "Load"}</button>` : null}
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "engine" ? " is-on" : ""}`} aria-haspopup="dialog" disabled=${!m.ok}
          onClick=${() => openSheet(m, "engine")}><${Icon} name="sliders" sm/>Engine settings</button>
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "overview" ? " is-on" : ""}`} aria-haspopup="dialog"
          onClick=${() => openSheet(m, "overview")}><${Icon} name="info" sm/>Details</button>
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "storage" ? " is-on" : ""}`} aria-haspopup="dialog"
          onClick=${() => openSheet(m, "storage")}><${Icon} name="disk" sm/>Storage</button>
        <button type="button" class="btn btn--ghost btn--sm mdl-card__del" aria-haspopup="dialog" aria-label=${`Delete ${titleOf(m)}`}
          disabled=${!!why} title=${why || `Delete ${titleOf(m)} and free its disk space`} onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>Delete</button>
      </span>
    </div>
  </section>`;
}

// ------------------------------------------------------------------ the page
export function ModelsPage() {
  useEffect(() => {
    loadModels();
    const again = () => loadModels();             // (a context size reloaded from Settings: the configs say it now)
    window.addEventListener("maya:context", again);
    return () => window.removeEventListener("maya:context", again);
  }, []);
  const phone = isPhone(), D = MS.data, r = MS.restart;
  const cmds = [["Linux and macOS", "./maya.sh --setup"], ["Windows", "START-MAYA.bat --setup"]];
  return html`<main class="mon mdl">
    ${phone ? html`<header class="chat-head chat-head--float">
        <button type="button" class="glass-btn" aria-label="Chats" onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">Models</span>
        <button type="button" class="glass-btn" aria-label="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label="New chat" title="New chat" onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      <div class="mon__head">
        <div><h1>Models</h1><p>The models set up on this machine. Maya runs one at a time.</p></div>
        <div class="mon__acts"><button type="button" class=${`btn btn--secondary btn--sm${MS.add ? " is-on" : ""}`} aria-expanded=${String(MS.add)}
          onClick=${() => { MS.add = !MS.add; emit(); if (MS.add) loadCatalog(); }}><${Icon} name="plus" sm/>Add a model</button></div>
      </div>
      ${MS.add || pulling(D && D.pull) ? html`<${Download}/>` : null}
      ${MS.add ? html`<section class="card mdl-add" aria-label="Run the setup yourself">
        <b>Or run the setup yourself</b>
        <span>It asks which model and quant, shows the download's size first, then builds the model's pack and writes its config, which appears here.</span>
        ${cmds.map(([os, c]) => html`<div class="mdl-add__cmd"><span class="mdl-add__os">${os}</span><code>${c}</code>
          <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy ${c}`} onClick=${() => copyText(c)}><${Icon} name="copy" sm/></button></div>`)}
      </section>` : null}
      ${r ? html`<div class="callout callout--info" role="status"><${Icon} name="info" sm/><span>
          <b>${r.why === "switch" ? `Switching to ${r.name}.` : `Restarting ${r.name} with the new engine settings.`}</b>
          ${" "}Maya finishes the answer it is writing, then loads the model (a few minutes). This page reloads when it is back.</span></div>` : null}
      ${MS.gone ? html`<div class="callout callout--ok" role="status"><${Icon} name="check" sm/><span>
          <b>${MS.gone.name} is deleted.</b>${" "}${MS.gone.files ? `${bytes(MS.gone.freed)} freed on the disk.`
            : MS.gone.folder ? `Its files stay in ${MS.gone.folder}.` : ""}${MS.gone.users.length
            ? ` ${and(MS.gone.users)} ${MS.gone.users.length > 1 ? "draft" : "drafts"} with MTP now.` : ""}</span>
          <button type="button" class="icon-btn icon-btn--sm" aria-label="Dismiss" onClick=${() => { MS.gone = null; emit(); }}><${Icon} name="close" sm/></button></div>` : null}
      ${MS.err && !D ? html`<div class="card mon__wait">${MS.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the models…</div>`
        : !D.models.length ? html`<div class="card mon__wait">No model is set up in this folder yet. The setup writes one: <code>./maya.sh --setup</code> (Windows: <code>START-MAYA.bat --setup</code>)</div>`
        : groupModels(D.models).map((ms) => html`<${ModelCard} ms=${ms} key=${ms.map((x) => x.file).join("+")}/>`)}
      ${D ? html`<${Leftovers} L=${D.leftovers}/>` : null}
      ${D && D.models.length ? html`<p class="mdl-foot"><${Icon} name="info" sm/><span>${D.restarts
        ? "Switching, or saving the running model's engine settings, starts Maya again through its start script, as a port change does. Each model keeps its own chat settings."
        : "This server was not started by maya.sh or START-MAYA.bat, so it cannot start again by itself: a switch or new settings apply from Maya's next start."}</span></p>` : null}
    </div></div>
    ${MS.sheet ? html`<${Sheet}/>` : null}
    ${MS.del ? html`<${DeleteDialog} key=${MS.del.m.file}/>` : null}
  </main>`;
}
