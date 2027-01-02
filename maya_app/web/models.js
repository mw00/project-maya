// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/models.js - the Models page: the models set up on this machine (the run configs the setup wrote, GET
// /api/models), the running one marked; switching to another (POST /api/models/switch: Maya starts again with it);
// each one's sheet - Overview (its facts), Engine (its engine settings: POST /api/models/settings, a dry run first for
// the command they make; the running model's context size alone reloads in place, as Settings > Chat defaults does) and
// Storage (what deleting it frees and what stays because another model uses it); deleting one (POST /api/models/delete:
// off the list, and with its downloaded files - ticked - the dialog naming them and the GB freed; the running one only
// after a switch to another); and the files in the models folders no model uses (POST /api/models/leftovers deletes one).
import {uiText} from "./i18n.js";
import {t} from "./i18n.js";
import {loadHealth} from "./server.js";
import {requestJson} from "./lib.js";
import {MODEL_IDS, modelName} from "./state.js";
import {html, useEffect, useRef} from "./preact.js";
import {api, ctxfmt, esc, fmt, isPhone, relTime} from "./lib.js";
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

// Map sanitized config fields to the v1 controls. Only edits go back to the server.
export function modelView(m, doc) {
  const raw = m.settings || {};
  const family = m.model === "glm53" ? "glm" : m.model;
  const selected = m.file === doc.active_file;
  const draft = m.draft_mode || raw.draft || raw.drafting || "auto";
  const external = {glm: "dflash2", ds4: "dspark", ik2: "dspark", hy4: "dfly2"}[family];
  const ablate = m.ablate || {available: false};
  const settings = {
    context: raw.ctx_max || (selected && doc.max_context) || m.default_context || 32768,
    parallel: raw.parallel || 1, gpus: m.gpus || [], images: !!m.images, env: {},
    ablate: ablate.available && ablate.default, tp: m.tp, mmap: m.mmap, ram_gb: m.ram_gb ?? null,
    prompt_lookup: !!m.prompt_lookup, fast_prefill: m.fast_prefill, dspark_conf: m.dspark_conf ?? null,
    draft: draft === "on" ? "mtp+lookup" : draft, kv: raw.kv || "auto",
    reserve_mib: raw.vram_reserve_mib ?? null, reserve_gb: raw.reserve_gb ?? null,
    expert_cache: raw.expert_cache === "auto" ? null : raw.expert_cache ?? null,
    prefill: raw.prefill_chunk ?? null, prefill_chunk: raw.prefill_chunk ?? null,
    cpu_threads: raw.cpu_threads ?? null, kv_resident: raw.kv_resident ?? null,
    kv_streaming: raw.kv_streaming === "on",
  };
  return {...m, family, settings, setup: settings, running: m.running || selected,
          path: m.file, port: doc.port, quant: m.quant || "", missing: m.ok ? null : m.error,
          choices: {images: !!m.projector, ablate, draft: ["auto", "mtp", "lookup", "mtp+lookup", ...(external ? [external] : []), "off"],
                    kv: [...new Set(["auto", "q8", "f16", settings.kv])]}};
}
function settingsRequest(m, dry_run) {
  const next = toSend(MS.draft), settings = {};
  for (const [key, value] of Object.entries(next)) {
    if (same(value, m.settings[key])) continue;
    if (key === "prompt_lookup" && (m.family !== "ds4" || (next.draft !== "dspark" && next.draft !== m.settings.draft))) continue;
    if (key === "ablate") settings.ablate_default = value ? "on" : "off";
    else if (key === "gpus") continue;
    else if (key === "kv_streaming") settings[key] = value ? "on" : "off";
    else settings[key] = value;
  }
  const patch = {file: m.file, settings, expected_revision: m.revision, dry_run};
  if (!same(next.gpus, m.settings.gpus)) patch.gpus = next.gpus;
  return patch;
}

export async function loadModels() {
  try {
    const doc = await api("api/models");
    const cards = S.metrics?.hardware?.gpus || [];
    doc.gpus = cards.map((g) => ({...g, vram_gb: g.mem_total ? g.mem_total / 2 ** 30 : null}));
    doc.models = doc.models.filter((m) => MODEL_IDS.includes(m.model) || (!m.ok && !m.model)).map((m) => modelView(m, doc));
    if (!doc.gpus.length) {
      const indices = new Set(doc.models.flatMap((m) => m.settings.gpus));
      doc.gpus = [...indices].map((index) => ({index}));
    }
    MS.data = doc;
    if (doc.pull?.active) loadCatalog();
    try {
      if (doc.models.some((m) => !m.ok)) throw new Error("Check incomplete model configurations before removing unused files.");
      const left = await api("api/models/leftovers");
      doc.leftovers = {items: left.leftovers.map((f) => ({...f, path: f.rel_path, modified: f.mtime})),
                       folders: ["the models directory"], bytes: left.total_bytes};
    } catch (err) {
      doc.leftoverError = err.message;
    }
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


const shownOf = (m) => m.model ? modelName(m.model) : m.file;
const titleOf = (m) => !m.model ? m.file : `${shownOf(m)} ${m.quant}`;
const DRAFTS = {auto: "Auto", mtp: "MTP", lookup: "Lookup", "mtp+lookup": "MTP + Lookup", dflash2: "DFlash2", dspark: "DSpark", dfly2: "DFly2", off: "Off"};
const size = (b) => (b >= 1e8 ? `${fmt(b / 1e9, b < 1e10 ? 1 : 0)} GB` : null);
// where a model computes, as its card and Details say it: Qwen4-35B-A3B and NemoChonk by their command (qwen4moeBackend),
// the others by the setup's backend
export const backendOf = (m) => (m.backend || "auto").toUpperCase();
const setUpOn = (w) => {
  const d = w ? new Date(String(w).replace(" ", "T")) : null;
  return d && !Number.isNaN(d.getTime()) ? `set up ${d.toLocaleDateString([], {month: "short", day: "numeric"})}` : null;
};
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
// a GPU as the Monitor names it: "RTX 5060 Ti", not "NVIDIA GeForce RTX 5060 Ti"
const shortGpu = (n) => (n || "").replace(/^NVIDIA /, "").replace(/^GeForce /, "").replace(/^AMD /, "").replace(/^Radeon /, "");
// ------------------------------------------------------------------ Maya starting again (a switch, or new settings)
async function watchRestart(r) {
  MS.restart = r;
  emit();
  let sawReload = false;
  for (let i = 0; i < 450; i++) {                      // (15 minutes: a big model's first load can take a while)
    await new Promise((ok) => setTimeout(ok, 2000));
    let h = null;
    try {
      const res = await fetch("health", {cache: "no-store"});
      h = res.ok ? await res.json() : null;
    } catch (e) { h = null; }
    if (!h || h.status === "reloading" || h.loaded === false) { sawReload = true; continue; }
    if (h.reload && h.reload.state === "failed") {
      MS.restart = null;
      await loadHealth();
      await loadModels();
      emit();
      toast("error", "The settings did not apply", h.reload.error || "the engine did not start with them", 9000);
      return;
    }
    if ((sawReload || i >= 1) && h.status === "ok") {
      MS.restart = null;
      await loadHealth();
      await loadModels();
      emit();
      toast("success", r.why === "switch" ? `${r.name} is running` : "Maya is back",
            r.why === "settings" ? `${r.name} restarted with the new settings.` : "Model reloaded.", 4000);
      return;
    }
  }
  MS.restart = null;
  emit();
  toast("error", "Maya is not back yet", "The terminal it runs in shows why. This page reconnects when it is.", 30000);
}

async function switchTo(m) {
  const run = (MS.data.models || []).find((x) => x.running);
  const ok = await confirmDialog(`Switch to ${titleOf(m)}?`,
    (`<p>Maya stops <b>${esc(run ? titleOf(run) : "the model running now")}</b> and loads <b>${esc(titleOf(m))}</b> from ` +
        `<code>${esc(m.file)}</code>. That takes a few minutes.</p><ul>` +
        `<li>Your chats stay here. The chat settings start at ${esc(titleOf(m))}'s own standard parameters and thinking ` +
        "level: a model's are not another's.</li>" +
        `<li>Apps using the API get a “try again” until it is back, then the model name <code>${esc(m.model)}</code>.</li>` +
        (S.busy ? "<li>The answer being written finishes first.</li>" : "") + "</ul>"),
    uiText("Switch model"));
  if (!ok) return;
  try {
    const out = await api("api/models/switch", {method: "POST", body: {file: m.file}});
    if (out.ok) {
      await loadHealth();
      await loadModels();
      toast("success", "Model switched", titleOf(m));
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
    await api(`models/${op}`, {method: "POST"});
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
    if (m.running) { MS.plans[m.file] = {ok: false, why: deleteBlock(m)}; emit(); return MS.plans[m.file]; }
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
const NUMS = ["context", "parallel", "reserve_mib", "expert_cache", "prefill", "kv_resident", "prefill_chunk", "cpu_threads"];
const DECS = ["reserve_gb", "ram_gb", "dspark_conf"];   // (a decimal: 0.7, 1.5)
function badField(k, v) {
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
  if ("draft" in patch && patch.draft !== "dspark") patch.prompt_lookup = ["lookup", "mtp+lookup"].includes(patch.draft);
  if ("prompt_lookup" in patch && !("draft" in patch) && MS.draft.draft !== "dspark") {
    const mtp = ["mtp", "mtp+lookup"].includes(MS.draft.draft);
    patch.draft = patch.prompt_lookup ? (mtp ? "mtp+lookup" : "lookup") : (mtp ? "mtp" : "off");
  }
  Object.assign(MS.draft, patch);
  emit();
  clearTimeout(checkTimer);
  const file = MS.edit;
  checkTimer = setTimeout(async () => {               // the server checks them and says the command they make
    if (MS.edit !== file) return;
    try {
      const out = await api("api/models/settings", {method: "POST", body: settingsRequest(MS.data.models.find((m) => m.file === file), true)});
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
  if (m.running && MS.data.settings_restart) {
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
    const out = await api("api/models/settings", {method: "POST", body: settingsRequest(m, false)});
    if (!out.restarts) await loadModels();
    MS.saving = false;
    closeSheet();
    if (out.restarts) { watchRestart({why: "settings", file: m.file, name: titleOf(m)}); return; }
    toast("success", "Engine settings saved", m.running
      ? `Saved into ${m.file}. They apply from Maya's next start.`
      : `Saved into ${m.file}. ${titleOf(m)} starts with them when you switch to it.`, 8000);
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

function Row({label, flag, hint, changed, children, below, warn}) {
  return html`<div class="mdl-field">
    <div class="mdl-field__top">
      <span class="mdl-field__text"><span class="mdl-field__name"><span>${uiText(label)}</span>${flag ? html`<code>${flag}</code>` : null}
        ${changed ? html`<i class="mdl-dot" role="img" aria-label="changed" title="Changed, not saved yet"></i>` : null}</span>
        ${hint ? html`<span class="mdl-field__hint">${uiText(hint)}</span>` : null}</span>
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
  const s = m.settings, r = m.context_range || {min: 4096, max: 1048576, tested: 1048576};
  const n = Number(d.context), now = Number(s.context), stops = ctxStopsIn(r, now, n);
  const warn = [n !== now && n > r.tested ? `Beyond ${ctxfmt(r.tested)} is untested on this engine.` : null, extra].filter(Boolean).join(" ");
  return html`<${Row} label=${uiText("Context size")} flag="--max-context" changed=${ch("context")} warn=${warn || null}
    hint=${[m.running ? "This model uses the saved size at the next start unless a server context override is active." : null, note].filter(Boolean).join(" ") || null}
    below=${html`<${CtxSlider} id=${`mdl-ctx-${m.file}`} label="" value=${n} now=${now} stops=${stops}
      hint=${ctxHint(n, {live: m.running && !ch(...keys), now, ...cost})} onChange=${(v) => setDraft({context: v})}/>`}/>`;
}

// refusal ablation's default for this model (requests that leave `ablate` out; each chat and app can still choose):
// on the first tab, only where the model has a direction file and an engine for it (or a default left on from
// earlier, so it can be switched off) - no switch otherwise
function withAblate(tabs, m, d) {
  const c = (m.choices && m.choices.ablate) || {available: false, why: "this Maya has no refusal ablation"};
  if (!c.available && !d.ablate && !(m.settings && m.settings.ablate)) return tabs;
  const row = html`<${Row} label=${uiText("Refusal ablation")} flag="--ablate-default" changed=${!same(d.ablate, m.settings.ablate)}
    hint=${c.available ? "Default for chats and apps after the next model load. Each chat can override it."
      : `Not available: ${c.why}.`}>
    <${Switch} label=${uiText("Refusal ablation")} on=${!!d.ablate} disabled=${!c.available && !d.ablate}
      onChange=${(v) => setDraft({ablate: v})}/><//>`;
  return tabs.length ? [{...tabs[0], rows: [...tabs[0].rows, row]}, ...tabs.slice(1)] : tabs;
}

function imageRow(m, d, ch) {
  const missing = uiText("Install the vision projector to enable images.");
  return html`<${Row} label="Images" flag="--mmproj" changed=${ch("images")}
      hint=${m.choices.images ? "Turn off image input to leave memory for experts." : missing}>
    <${Switch} label=${uiText("Images")} on=${d.images} disabled=${!m.choices.images}
      title=${m.choices.images ? null : missing} onChange=${(images) => setDraft({images})}/><//>`;
}

function draftRow(m, d, ch) {
  const flag = {dspark: "--dspark", dfly2: "--dfly2", dflash2: "--draft dflash2"}[d.draft] || "--drafting";
  const external = m.choices.draft.find((id) => ["dflash2", "dspark", "dfly2"].includes(id));
  const missing = external && !m.external_draft;
  return html`<${Row} label="Drafting" flag=${flag} changed=${ch("draft")}
    hint=${missing ? t("engine.installDraft", {name: DRAFTS[external]}) : uiText("The full model checks the proposed tokens.")}
    below=${html`<${Seg} cls="mdl-draft" label=${uiText("Drafting")} value=${d.draft}
      options=${m.choices.draft.filter((id) => !missing || id !== external || id === d.draft).map((id) => ({id, label: DRAFTS[id]}))}
      onChange=${(draft) => setDraft({draft})}/>`}/>`;
}

function tuningRows(tabs, m, d) {
  const memory = tabs[1].rows, changed = (k) => !same(d[k], m.settings[k]);
  const modes = (key, label, flag, hint, yes, no) => html`<${Row} label=${label} flag=${flag} hint=${hint} changed=${changed(key)}>
    <${Seg} label=${uiText(label)} value=${d[key]} options=${[{id: "auto", label: "Auto"}, {id: "on", label: yes}, {id: "off", label: no}]}
      onChange=${(v) => setDraft({[key]: v})}/><//>`;
  if (m.tp != null) memory.push(modes("tp", "Tensor parallel", "MAYA_MULTI_GPU_MODE",
    "Split work across the selected GPUs. Off uses a layer pipeline.", "On", "Off"));
  if (m.family === "ds4") {
    memory.push(modes("mmap", "Experts VRAM does not hold", "MAYA_Q4_CPU_RAM_LANE",
      "Choose file reads or CPU processing in RAM for offloaded experts.", "From files", "In RAM"));
    const speed = tabs[2].rows;
    for (const [key, label, flag] of [["prompt_lookup", "Prompt lookup", "--drafting"], ["fast_prefill", "Fast prompt reading", "--prefill-chunk"]]) {
      speed.push(html`<${Row} label=${label} flag=${flag} changed=${changed(key)}
        hint=${key === "fast_prefill" ? "Read prompts in batches. Off reads one token at a time." : "Reuse repeated text in the prompt."}>
        <${Switch} label=${uiText(label)} on=${d[key]} onChange=${(v) => setDraft({[key]: v})}/><//>`);
    }
  }
  if (d.draft === "dspark") tabs[0].rows.push(html`<${Row} label="Draft confidence" flag="MAYA_DSPARK_MIN_P" changed=${changed("dspark_conf")}
    warn=${decimal(d.dspark_conf) && !(+d.dspark_conf > 1) ? null : uiText("Enter a value from 0 to 1.")}>
    <${Dec} label=${uiText("Draft confidence")} value=${d.dspark_conf} ph="0.65" on=${(dspark_conf) => setDraft({dspark_conf})}/><//>`);
  memory.push(html`<${Row} label="Experts in RAM" flag="MAYA_Q4_RAM_PIN_CAP_MIB" changed=${changed("ram_gb")}
    hint="Limit pinned RAM. Leave empty for automatic sizing.">
    <${Dec} label=${uiText("Experts in RAM")} value=${d.ram_gb} ph="auto" unit="GiB" on=${(ram_gb) => setDraft({ram_gb})}/><//>`);
  return tabs;
}

function fieldsOf(m, d) {
  const s = m.settings, ch = (...ks) => ks.some((k) => !same(d[k], s[k])), glm = m.family === "glm";
  const per = Math.max(1, Number(d.parallel) || 1);   // (several answers at once: a cache each)

  //  indexer's keys - stay in VRAM under KV streaming; m.choices.kv_streaming false: the whole cache in VRAM)
  const kvb = m.kv_bytes || GLM_KV_BYTES, streams = d.kv_streaming && m.choices.kv_streaming !== false;
  const kvk = m.kv_index_bytes || 0;
  const context = contextRow(m, d, ch, !glm ? {} : streams
    ? {win: Number(d.kv_resident) || 32768, whole: true, ram: (kvb - kvk) * per, keys: kvk * per} : {vram: kvb * per},
    ["kv_streaming", "kv_resident", "parallel"]);
  const images = imageRow(m, d, ch);
  // (Qwen4-35B-A3B / NemoChonk on the CPU: the GPUs are a setting for a build that carries their backend)
  const gpuHint = (m.family === "qwen4moe" || m.family === "nemochonk") && backendOf(m) === "CPU"
    ? `The GPUs a build that carries their backend will split the model across; none: the engine reads them from the config's --gpus. ${QWEN4MOE_CPU}`
    : "The engine splits the model across the GPUs picked. At least one.";
  const gpus = html`<${Row} label="GPUs" flag="gpu" changed=${ch("gpus")} hint=${gpuHint}
    below=${html`<div class="mdl-gpus">${(MS.data.gpus || []).map((g) => {
      const on = d.gpus.includes(g.index);
      return html`<button type="button" role="checkbox" aria-checked=${String(on)} class="mdl-gpu"
        onClick=${() => { if (on && d.gpus.length === 1) return; setDraft({gpus: on ? d.gpus.filter((x) => x !== g.index) : [...d.gpus, g.index].sort((a, b) => a - b)}); }}>
        <span class="mdl-gpu__box">${on ? html`<${Icon} name="check" sm/>` : null}</span>
        <span><b>GPU ${g.index}</b><span>${[shortGpu(g.name), g.vram_gb ? `${fmt(g.vram_gb)} GB` : null].filter(Boolean).join(" · ") || "on this PC"}</span></span></button>`;
    })}</div>`}/>`;
  const reserve = html`<${Row} label="VRAM kept free" flag="--vram-reserve-mib" changed=${ch("reserve_mib")}
    hint=${glm ? "For the driver, the desktop and other programs. Empty: 700 MiB." : "Per GPU, for the driver, the desktop and other programs. Empty: the engine's own."}
    warn=${whole(d.reserve_mib) ? null : "A whole number of MiB, or empty for the default."}>
    <${Num} label="VRAM kept free" value=${d.reserve_mib} ph=${glm ? "700" : "default"} unit="MiB / GPU" on=${(v) => setDraft({reserve_mib: v})}/><//>`;
  if (m.family === "hy4") return hy4Fields(m, d, s, ch, images, gpus);
  if (m.family === "ik2") return ik2Fields(m, d, ch, gpus);
  if (m.family === "qwen4moe") return qwen4moeFields(m, d, s, ch, gpus);
  if (m.family === "nemochonk") return nemochonkFields(m, d, s, ch, gpus);
  if (glm) {
    const ec = AutoOr({label: "Expert cache", k: "expert_cache", d, dflt: 1200, unit: "experts", subLabel: "Experts in the first GPU's pool"});
    const pf = AutoOr({label: "Prompt chunk", k: "prefill", d, dflt: 8192, unit: "tokens", subLabel: "Tokens a prompt is read in at a time"});
    return [
      {label: "Model", rows: [context,
        html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
          hint=${"Up to 8. Each extra conversation keeps its own context in VRAM, which the expert cache gives up." +
            (m.choices.batched === false ? ` On ${shownOf(m)} they are answered one after another for now.` : "")}>
          <${Stepper} label=${uiText("Answers at once")} value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
        draftRow(m, d, ch),
        images]},
      {label: "GPUs and memory", rows: [gpus, reserve,
        html`<${Row} label="Expert cache" flag="--expert-cache" changed=${ch("expert_cache")}
          hint="Auto takes the VRAM left free, less the reserve. A number caps the first GPU's pool at that many experts."
          below=${ec.below} warn=${whole(d.expert_cache) ? null : "A whole number, or Auto."}>${ec.ctl}<//>`]},
      {label: "Prompts and cache", rows: [
        html`<${Row} label="Prompt chunk" flag="--prefill" changed=${ch("prefill")}
          hint="Auto takes the largest chunk the expert pool can lend, up to 8,192 tokens."
          below=${pf.below} warn=${whole(d.prefill) ? null : "A whole number, or Auto."}>${pf.ctl}<//>`,
        m.choices.kv_streaming === false ? null :
        html`<${Row} label="KV streaming" flag="--kv-streaming" changed=${ch("kv_streaming", "kv_resident")}
          hint=${kvk ? `The attention cache's latent rows live in RAM, ${fmt((kvb - kvk) / 1024)} KB a token, with a window of them in VRAM; the indexer's keys stay in VRAM. Without a window the engine streams only when the whole cache does not fit. Off: all of it in VRAM.`
            : "The attention cache lives in RAM, 12 KB a token, with a window of it in VRAM. Off: all of it in VRAM."}
          below=${d.kv_streaming ? html`<div class="mdl-sub"><span>Positions each layer keeps in VRAM (--kv-resident)</span>
            <${Num} label="Positions each layer keeps in VRAM" value=${d.kv_resident} ph="32768" unit="tokens" on=${(v) => setDraft({kv_resident: v})}/></div>` : null}
          warn=${whole(d.kv_resident) ? null : "A whole number, or empty for 32,768."}>
          <${Switch} label="KV streaming" on=${d.kv_streaming} onChange=${(v) => setDraft({kv_streaming: v})}/><//>`].filter(Boolean)},
    ];
  }

  return [
    {label: "Model", rows: [context,
      html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's caches in VRAM, which the experts give up. An answer written alone still drafts; several at once are decoded together."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label=${uiText("Answers at once")} value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`,
      draftRow(m, d, ch),
      images]},
    {label: "GPUs and memory", rows: [gpus,
      reserve,
      ]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")} hint="Empty: the engine picks."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="Set by the calibration (--calibrate) on this PC. Empty: the engine picks."
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`,
      ]},
  ];
}

function ik2Fields(m, d, ch, gpus) {
  const kvb = (m.ik2_kv_bytes || {})[d.kv] || 16384;
  const estimate = m.ik2_verdict;
  const cards = MS.data.gpus.filter((g) => d.gpus.includes(g.index));
  const capacity = cards.reduce((sum, g) => sum + (g.vram_gb || 0), 0);
  const need = estimate && estimate.weights_gb + estimate.overhead_gb +
    estimate.kv_gb * (d.context / 32768) * d.parallel * (d.kv === "q8" ? 0.5 : 1) +
    (d.draft === "dspark" ? estimate.drafter_gb : 0) + (d.images ? estimate.vision_gb : 0);
  const verdict = need && capacity && cards.every((g) => g.vram_gb)
    ? t(need <= capacity ? "engine.fitYes" : "engine.fitNo", {need: fmt(need, 1), total: fmt(capacity, 1)})
    : uiText("Select GPUs with readable memory for an estimate.");
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, {vram: kvb}, ["kv"]),
      html`<${Row} label="Fit" hint=${verdict}/>`,
      draftRow(m, d, ch),
      imageRow(m, d, ch),
      html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
        hint=${"Several chats answered together, each with its own cache (the context shared out between them): more tokens a second in all, each answer a little slower. Where every expert stays on one GPU's VRAM; elsewhere (two GPUs, experts in RAM, the cache streamed) one at a time. Drafting is off while it is above 1. The same answers as one at a time."}>
        <${Stepper} label=${uiText("Answers at once")} value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="Q8: half the bytes of F16 and the faster one deep in a long context. F16: twice the VRAM a token, a little closer to the model's own numbers.">
        <${Seg} label="KV cache" value=${d.kv} options=${[{id: "auto", label: "Auto"}, {id: "q8", label: "Q8"}, {id: "f16", label: "F16"}]}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
  ];
}

// Qwen4-35B-A3B's (qwen4moe: it stops at a flag it does not know, so only its own are offered - the server's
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
function qwen4moeFields(m, d, s, ch, gpus) {
  const cpu = qwen4moeBackend(m.command && m.command.args) === "CPU";
  // (owner, 4 Dec 2026: int8 / Q8_0 rows are the default cache; F16 stays the option)
  const kb = {...QWEN4MOE_KV_BYTES, ...(m.qwen4moe_kv_bytes || {})}, kv = d.kv || "q8";
  const fit = ((m.qwen4moe_fit || {})[kv] || {})[String(d.context)];
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, cpu ? {host: kb.cpu} : {vram: kb[kv]}, cpu ? [] : ["kv"]),
      html`<${Row} label="Fit" hint=${kv === "custom" ? "No fit estimate for the custom cache in this configuration." : fit && fit.mode_name
        ? `Here the model runs ${fit.mode_name === "unified memory" ? "in unified memory" : "in " + fit.mode_name} mode: ${fit.speed}. It is never too big to offer - where the memory does not hold it, its experts are read from the drive, slower.`
        : "The memory this PC has at the context above; a quant is never refused as too big."}/>`,
      draftRow(m, d, ch),
      imageRow(m, d, ch),
      html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8. Each extra conversation keeps its own context's cache in VRAM, which the experts give up. With more than one, Auto drafting leaves drafting off: pick MTP to draft several conversations.">
        <${Stepper} label=${uiText("Answers at once")} value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint=${("One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: the engine's own." + (cpu ? ` ${QWEN4MOE_CPU}` : ""))}
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint=${s.kv === "custom" ? "Choosing Q8 or F16 replaces the custom cache options in this configuration."
          : cpu ? `The attention cache's format on a GPU: Q8, the default, or F16. The CPU backend keeps it in RAM at full precision (FP32, ${fmt(kb.cpu)} bytes a context token) whatever this says.`
          : `Q8, the default (int8 rows): about ${fmt(kb.q8)} bytes a context token. F16: about ${fmt(kb.f16)}, the sharper cache, more VRAM taken from the experts.`}>
        <${Seg} label="KV cache" value=${kv} options=${m.choices.kv.map((id) => ({id, label: id === "custom" ? "Custom" : id.toUpperCase()}))} onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most, from 16 to 65,536: larger reads long prompts faster, a stop waits for the pass. Empty: the engine's own, 512."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="512" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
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
  const withMtp = mtp && d.draft !== "off" && d.draft !== "lookup";
  const bytes = !cpu && d.kv === "custom" ? 0 : nemochonkKvPerToken(cpu ? "cpu" : d.kv, slots, withMtp, d.context);
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, cpu ? {host: bytes} : {vram: bytes}, ["kv", "parallel", "draft"]),
      draftRow(m, d, ch),
      imageRow(m, d, ch),
      html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
        hint=${"Choose 1 to 8 conversations. Each has its own cache in " + (cpu ? "RAM." : "VRAM.") + " The drafting choice applies to every conversation."}
        warn=${slots > 8 ? "Your manual setting is preserved. Reducing it here selects 8."
          : slots > 1 && (backend === "CUDA" || backend === "HIP")
            ? "To use NVIDIA and AMD cards together, choose 1 conversation." : null}>
        <${Stepper} label=${uiText("Answers at once")} value=${slots} min=${1} max=${8} on=${(v) => setDraft({parallel: Math.min(8, v)})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint=${("One number for every GPU, or one per GPU in GPU order: GPU 0, GPU 1 → 2,4 (2 GB free on GPU 0, 4 GB on GPU 1). For the driver, the desktop, VR or other programs. Empty: the engine's own." + (cpu ? ` ${QWEN4MOE_CPU}` : ""))}
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU in order (e.g. 2,4), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} label="KV cache" flag=${d.kv === "custom" ? null : "--kv"} changed=${ch("kv")}
        hint=${s.kv === "custom" ? "Choosing Auto, F16 or Q8 replaces all custom cache options, including the precision tail."
          : cpu ? `The CPU always keeps its cache in RAM at full precision (FP32, ${fmt(bytes / slots)} bytes per token per conversation).`
          : "Auto uses F16 up to 512K tokens and Q8 beyond that. Q8 leaves more GPU memory for experts."}>
        <${Seg} label="KV cache" value=${d.kv} options=${kvOptions} onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--prefill-chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most, from 16 to 65,536: larger reads long prompts faster, a stop waits for the pass. Empty: the engine's own."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")}
        hint=${cpu ? "The threads that compute the model. Empty: the engine picks (one a physical core)." : "The threads that compute the experts VRAM does not hold. Empty: the engine picks (one a physical core)."}
        warn=${whole(d.cpu_threads) ? null : "A whole number, or empty."}>
        <${Num} label="CPU threads" value=${d.cpu_threads} ph="auto" unit="threads" on=${(v) => setDraft({cpu_threads: v})}/><//>`]},
  ];
}

// Hy4.1-Flash's (hy4: it stops at a flag it does not know, so only its own are offered).  Its cache's VRAM a
// context token, on each GPU of a tensor-parallel group: 13 layers keep every position (maya.py's HY4_KV_BYTES)
// (... and in the smaller rows the engine takes by itself where these do not fit: serve/models.py's kv_small_from;
//  at a context KV streaming takes - kv_streamed: {ram: bytes a token, win: positions in VRAM} - the line counts RAM)
const HY4_KV_BYTES = 16640, HY4_KV_SMALL_BYTES = 9568, HY4_KV_4BIT_BYTES = 6864;
function hy4Fields(m, d, s, ch, images, gpus) {
  const kvSmall = d.kv === "q8" || (m.kv_small_from && Number(d.context) >= m.kv_small_from);
  const kvBytes = d.kv === "nvfp4" || d.kv === "rq4" ? HY4_KV_4BIT_BYTES : kvSmall ? HY4_KV_SMALL_BYTES : HY4_KV_BYTES;
  const par = Math.max(1, Number(d.parallel) || 1);
  const streamed = (m.kv_streamed || {})[String(d.context)];
  return [
    {label: "Model", rows: [
      contextRow(m, d, ch, streamed ? {ram: par * streamed.ram, win: streamed.win} : {vram: par * kvBytes}, ["kv", "parallel"], null,
        m.context_more ? "A larger context needs more VRAM than this model's GPUs have." : null),
      draftRow(m, d, ch),
      images,
      html`<${Row} label=${uiText("Answers at once")} flag="--parallel" changed=${ch("parallel")}
        hint="Up to 8 conversations at once in one engine (including tensor parallel): each keeps its own context's caches (in VRAM; with KV streaming on, the streamed layers in RAM as for one conversation) and its own answers' state, and active conversations decode together in batched steps. The engine plans for all of them at every start, so a larger N leaves the routed experts less VRAM. Not with --gpu-fetch, --snap-every, --kv-spill or HY4_KV_GROW."
        warn=${d.parallel > 1 && d.context * d.parallel > 1048576 ? `${d.parallel} conversations of ${ctxfmt(d.context)} each: a smaller context leaves the experts more VRAM.` : null}>
        <${Stepper} label=${uiText("Answers at once")} value=${d.parallel} min=${1} max=${8} on=${(v) => setDraft({parallel: v})}/><//>`]},
    {label: "GPUs and memory", rows: [gpus,
      html`<${Row} label="VRAM kept free" flag="--reserve-gb" changed=${ch("reserve_gb")}
        hint="One number for every GPU, or one per GPU in order (e.g. 8,0: the first GPU keeps 8 GB free, the second keeps none) - for the driver, the desktop and other programs. Empty: the engine's own."
        warn=${reserveList(d.reserve_gb) ? null : "A number of GB, or one per GPU (e.g. 8,0), or empty for the default."}>
        <${GBList} label="VRAM kept free" value=${d.reserve_gb} ph="default" unit="GB / GPU" on=${(v) => setDraft({reserve_gb: v})}/><//>`,
      html`<${Row} label="KV cache" flag="--kv" changed=${ch("kv")}
        hint="Auto, the default: F16 rows where the context fits with them, 8-bit rows only where it needs them. 8-bit: the smaller rows at every context - on a small card they leave room for the DFly2 drafter (the setup's --fast-drafting on): faster drafting, slightly different wording than the default. NVFP4 / RQ4: 4-bit latent rows (400 bytes a row, opt-in; slightly different wording than F16/Q8).">
        <${Seg} label="KV cache" value=${d.kv} options=${[{id: "auto", label: "Auto"}, ...(d.kv === "f16" || s.kv === "f16" ? [{id: "f16", label: "F16"}] : []), {id: "q8", label: "8-bit"}, {id: "nvfp4", label: "NVFP4"}, {id: "rq4", label: "RQ4"}]}
          onChange=${(v) => setDraft({kv: v})}/><//>`]},
    {label: "Speed", rows: [
      html`<${Row} label="Prompt chunk" flag="--chunk" changed=${ch("prefill_chunk")}
        hint="The prompt tokens one pass reads at most: larger reads long prompts faster and takes more VRAM. Empty: the engine picks at every start - 4096, 2048 or 1024, the largest that fits beside the model and the pictures. On a small card, a new context size puts the setup's own chunk back unless you changed it here."
        warn=${whole(d.prefill_chunk) ? null : "A whole number, or empty."}>
        <${Num} label="Prompt chunk" value=${d.prefill_chunk} ph="auto" unit="tokens" on=${(v) => setDraft({prefill_chunk: v})}/><//>`,
      html`<${Row} label="CPU threads" flag="--cpu-threads" changed=${ch("cpu_threads")} hint="The CPU lane's threads, which compute the experts VRAM does not hold. Empty: the engine picks."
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
  const tabs = [...withAblate(tuningRows(fieldsOf(m, d), m, d), m, d), {label: "Advanced", adv: true}];
  const tab = Math.min(MS.tab, tabs.length - 1);
  const sent = toSend(d);
  const keys = Object.keys(s);
  const changed = keys.filter((k) => !same(sent[k], s[k]));
  const envChanged = !same(sent.env, s.env);
  const bad = Object.entries(d).some(([k, v]) => badField(k, v));
  const canSave = changed.length > 0 && !bad && !MS.check && !MS.saving && !MS.restart;
  const restarts = m.running && MS.data.settings_restart;
  // (the running model's context size alone, on a server that reloads it in place: Settings' reload, not a restart)
  const ctxOnly = m.running && MS.data.context_reload && changed.length === 1 && changed[0] === "context";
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
    <div class="mdl-edit__head"><h3>${uiText("Engine settings")}</h3><code>${m.file}</code></div>
    <div class="mdl-tabs" role="tablist" aria-label=${uiText("Engine settings")} onKeyDown=${keysOf}>
      ${tabs.map((t, i) => html`<button type="button" role="tab" id=${`${id}-t${i}`} aria-controls=${`${id}-p`} aria-selected=${String(i === tab)}
        tabIndex=${i === tab ? 0 : -1} onClick=${() => { MS.tab = i; emit(); }}>${uiText(t.label)}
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
      : m.running ? `Saved into ${m.file}; they apply from Maya's next start.`
      : `Saved into ${m.file}; ${titleOf(m)} starts with them when you switch to it.`}</p>` : null}
    <div class="mdl-edit__foot">
      <span class=${`mdl-count${changed.length ? " is-on" : ""}`}>${changed.length ? `${changed.length} change${changed.length === 1 ? "" : "s"}` : "No changes"}</span>
      <button type="button" class="btn btn--ghost btn--sm mdl-link" onClick=${() => { MS.draft = JSON.parse(JSON.stringify(m.setup)); setDraft({}); }}
        disabled=${same(toSend(d), toSend(m.setup))}><${Icon} name="undo" sm/>${uiText("Reset to saved values")}</button>
      <span class="mdl-grow"></span>
      <button type="button" class="btn btn--secondary" onClick=${closeSheet}>${uiText("Cancel")}</button>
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
  return "Switch to another model before deleting this one.";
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
    MS.gone = {name: titleOf(d.m), files: d.files, freed: out.freed_bytes, folder: d.m.folder, users: []};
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
        <button type="button" class="icon-btn dialog__close" aria-label=${uiText("Close")} onClick=${closeDelete}><${Icon} name="close"/></button></div>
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
        <button type="button" class="btn btn--secondary" disabled=${d.busy} onClick=${closeDelete}>${uiText("Cancel")}</button>
        <button type="button" class="btn btn--danger" disabled=${d.busy || !p || (m.running && !d.then)} onClick=${deleteModel}>
          ${d.busy ? (m.running ? "Switching…" : "Deleting…") : `${m.running ? "Switch, then delete " : "Delete "}${files ? `it and ${bytes(p.bytes)}` : "it from the list"}`}</button>
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ the sheet
function Overview({m}) {
  const about = [backendOf(m), size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const facts = [["Config", m.path, true], ["Engine", m.command?.exe || "maya-core", true], ["Model folder", m.folder || "-", true],
                 ["Port", m.port ? String(m.port) : "-"], ["API model name", m.model, true],
                 ["Backend", backendOf(m)],
                 ...(m.command ? [["Launch command", [m.command.exe, ...m.command.args].join(" "), true]] : []),
                 ...(m.last_used ? [["Last used", new Date(m.last_used).toLocaleString()]] : [])];
  return html`<div class="mdl-sheet__sec">
    ${m.missing ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./maya.sh --setup</code>).</div>` : null}
    <dl class="mdl-facts">${[["Setup", about], ...facts].map(([k, v, mono]) => html`<dt>${uiText(k)}</dt><dd class=${mono ? "mdl-mono-dd" : ""}>${v}</dd>`)}</dl>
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
      : !p.ok ? html`<p class="mdl-del__note">${why ? "This model is in use." : p.why}</p>`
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
        <span class="mdl-sheet__name"><h2 id="mdl-sheet-title">${shownOf(m)}</h2>${m.quant ? html`<span class="mdl-badge">${m.quant}</span>` : null}</span>
        ${pill}<button type="button" class="icon-btn dialog__close" aria-label=${uiText("Close")} onClick=${closeSheet}><${Icon} name="close"/></button></div>
      <div class="mdl-tabs mdl-sheet__tabs" role="tablist" aria-label=${`${titleOf(m)}`} onKeyDown=${tabKeys}>
        ${tabs.map((t) => html`<button type="button" role="tab" id=${`mdl-sheet-t-${t.id}`} aria-controls="mdl-sheet-p" aria-selected=${String(t.id === s.tab)}
          tabIndex=${t.id === s.tab ? 0 : -1} disabled=${t.off} title=${t.off ? "It can't start: its files are missing" : undefined}
          onClick=${() => sheetTab(m, t.id)}>${uiText(t.label)}</button>`)}</div>
      <div class="dialog__body mdl-sheet__body" role="tabpanel" id="mdl-sheet-p" aria-labelledby=${`mdl-sheet-t-${s.tab}`}>
        ${s.tab === "engine" ? html`<${Editor} m=${m} key=${m.file}/>` : s.tab === "storage" ? html`<${Storage} m=${m}/>` : html`<${Overview} m=${m}/>`}
      </div>
    </div></div>`;
}

// ------------------------------------------------------------------ downloading (GET /api/catalog, POST /api/pull)
// MS.cat: {models: what the setup can download, pull: the download running (or the last one)}.  The download is the
// setup's own (curl with resume, the sha256 check, the pack, the config), run by the server: it goes on if the page closes.
export async function requestDownload(model, variant) {
  if (!MODEL_IDS.includes(model)) throw new Error(t("model.unavailable"));
  const options = { method: "POST", body: { model, variant } };
  try {
    return await requestJson("api/models/download", options);
  } catch (err) {
    if (err.status !== 404 && err.status !== 405) throw err;
    return requestJson("api/pull", options);
  }
}

function pullView(p) {
  if (!p) return null;
  return {...p, state: p.active ? "downloading" : p.status === "done" ? "success" : p.status,
          completed: p.bytes_done, total: p.bytes_total, percent: Math.round(100 * p.progress)};
}
const pulling = (p) => !!p && (p.state === "starting" || p.state === "downloading");
let pullTimer = null;

export async function loadCatalog() {
  try { const doc = await api("api/catalog");
    const models = doc.models.flatMap((c) => c.quants.map((q) => ({
      ...c, ...q, id: c.id, variant: q.id, name: q.id,
      installed: MS.data?.models.some((m) => m.ok && m.model === c.id && m.quant === q.id),
    })));
    MS.cat = {models, pull: pullView(doc.pull)};
    MS.catErr = null; } catch (e) { MS.catErr = e.message; }
  emit();
  watchPull();
}

function watchPull() {
  if (pullTimer || !pulling(MS.cat && MS.cat.pull)) return;
  pullTimer = setTimeout(async () => {
    pullTimer = null;
    try {
      const was = MS.cat.pull, out = {pull: pullView(await api("api/pull/status"))};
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
    MS.cat.pull = pullView(await requestDownload(c.id, c.variant));
  } catch (e) {
    toast("error", "The download did not start", e.message, 8000);
  }
  emit();
  watchPull();
}

async function cancelPull() {
  if (!(await confirmDialog("Cancel the download?", "<p>What is downloaded stays; the next download continues from it.</p>", "Cancel the download"))) return;
  try { await api("api/pull/cancel", {method: "POST"}); } catch (e) { toast("error", "Not cancelled", e.message, 6000); }
  loadCatalog();
}

function Download() {
  const C = MS.cat, p = C && C.pull, busy = pulling(p);
  const row = (c) => {
    const mine = p && p.model === c.id && p.variant === c.variant && (busy || p.state === "error");
    const pct = mine && p.percent != null ? p.percent : null;
    return html`<div class="mdl-dl" key=${c.id + "/" + c.variant}>
      <span class="mdl-dl__name"><b>${c.name}</b>${c.recommended ? html` <span class="pill pill--accent">${uiText("Recommended")}</span>` : null}<span>${[c.group === "other" && c.by ? `by ${c.by}` : "",
        c.size_gb ? `about ${fmt(c.size_gb, 0)} GB` : "size shown when it starts", c.note || ""].filter(Boolean).join(" · ")}</span></span>
      ${c.installed ? html`<span class="pill pill--accent">${uiText("Installed")}</span>`
        : mine && busy ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${cancelPull}>${uiText("Cancel")}</button>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${busy} onClick=${() => startPull(c)}><${Icon} name="download" sm/>${uiText("Download")}</button>`}
      ${mine ? html`<div class="mdl-dl__bar" role=${busy ? "progressbar" : "alert"} aria-valuemin="0" aria-valuemax="100" aria-valuenow=${pct == null ? undefined : pct}
          aria-label=${`Downloading ${c.name}`}><i style=${`width:${pct == null ? 4 : pct}%`}></i></div>
        <span class="mdl-dl__txt">${p.state === "error" ? `It stopped: ${p.error}`
          : p.total ? `${bytes(p.completed)} of ${bytes(p.total)}${pct != null ? ` (${pct}%)` : ""}${p.bytes_per_s ? ` · ${fmt(p.bytes_per_s / 1e6, 0)} MB/s` : ""}`
          : p.message || "The setup is starting…"}</span>` : null}
    </div>`;
  };
  return html`<section class="card mdl-add" aria-label=${uiText("Download a model")}>
    <b>${uiText("Download a model")}</b>
    <span>The setup's own download: it resumes where it stopped, checks every file's sha256, then registers the files and writes the model's config, which appears in the list.</span>
    ${MS.catErr ? html`<div class="mdl-warn mdl-warn--err" role="alert">${MS.catErr}</div>` : !C ? html`<span role="status">${uiText("Reading the catalog…")}</span>`
      : MODEL_IDS.map((id) => {
        const entries = C.models.filter((c) => c.id === id);
        return entries.length ? html`<section key=${id}><h3 class="mdl-add__group">${modelName(id)}</h3>${entries.map(row)}</section>` : null;
      })}
  </section>`;
}

// ------------------------------------------------------------------ files no model uses (POST /api/models/leftovers)
async function deleteLeftover(x) {
  const what = [x.pack ? "a pack Maya built" : null, x.hub ? "a download from Hugging Face" : null].filter(Boolean);
  const ok = await confirmDialog(`Delete ${x.name}?`,
    `<p>Maya deletes ${x.folder ? "this folder and everything in it" : "this file"}: <b>${esc(bytes(x.bytes))}</b> at ` +
    `<code>${esc(x.path)}</code>.</p><p>${what.length ? `It holds ${esc(and(what))}. ` : "Maya's setup may not have made it. "}` +
    "No model on this list runs from it. This cannot be undone.</p>", `Delete ${bytes(x.bytes)}`, true);
  if (!ok) return;
  try {
    const out = await api("api/models/leftovers", {method: "POST", body: {id: x.id}});
    toast("success", `${x.name} is deleted`, `${bytes(out.freed_bytes)} freed on the disk.`, 6000);
  } catch (e) {
    toast("error", `${x.name} was not deleted`, e.message, 10000);
  }
  loadModels();
}

function Leftovers({L}) {
  if (!L || !L.items || !L.items.length) return null;
  return html`<section class="card mdl-left" id="mdl-left" tabIndex="-1" aria-labelledby="mdl-left-title">
    <div class="mdl-left__head"><b id="mdl-left-title">${uiText("Files no model uses")}</b><b class="mdl-del__size">${bytes(L.bytes)}</b></div>
    <span class="mdl-left__sub">In ${and(L.folders)}, and no model on this list runs from them: a model deleted by hand, or set up
      again somewhere else. Maya may not have downloaded all of them, so look before you delete.</span>
    <ul class="mdl-left__list">${L.items.map((x) => html`<li key=${x.path}>
      <span class="mdl-left__text"><span class="mdl-left__name"><${Icon} name=${x.folder ? "folder" : "disk"} sm/><b>${x.name}</b>
        ${x.pack ? html`<span class="mdl-badge">Maya pack</span>` : null}${x.hub ? html`<span class="mdl-badge">Hugging Face</span>` : null}</span>
        <code>${x.path}</code><span>${bytes(x.bytes)} · changed ${relTime(x.modified * 1000)}</span></span>
      <button type="button" class="btn btn--ghost btn--sm" aria-label=${`Delete ${x.name}`} disabled=${!!MS.restart}
        onClick=${() => deleteLeftover(x)}><${Icon} name="trash" sm/>${uiText("Delete")}</button></li>`)}</ul>
  </section>`;
}

// ------------------------------------------------------------------ a model's card
function Card({m}) {
  const s = m.settings, r = MS.restart, sheet = MS.sheet && MS.sheet.file === m.file ? MS.sheet.tab : null;
  const stopping = m.running && r && r.why === "switch", restarting = m.running && r && r.why === "settings";
  const loading = r && r.why === "switch" && r.file === m.file;
  // (Qwen4-35B-A3B on the CPU: no GPU computes it - its GPUs are kept for later)
  const chips = [["Context", ctxfmt(s.context)], ["Draft", DRAFTS[s.draft] || s.draft],
                 ["GPUs", (m.family === "qwen4moe" || m.family === "nemochonk") && backendOf(m) === "CPU" ? "none (CPU)" : s.gpus.join(", ") || "-"],
                 ["Images", s.images ? "on" : m.choices.text_only ? "text only" : "off"], ...(s.parallel > 1 ? [["At once", String(s.parallel)]] : [])];
  const about = [backendOf(m), size(m.size), setUpOn(m.written)].filter(Boolean).join(" · ");
  const why = deleteBlock(m);
  return html`<section class=${`card mdl-card${m.running ? " is-running" : ""}${loading ? " is-loading" : ""}`} aria-label=${titleOf(m)}>
    <div class="mdl-card__head">
      <${ModelLogo} model=${m.model} size=${44}/>
      <span class="mdl-card__name"><span><b>${shownOf(m)}</b>${m.quant ? html`<span class="mdl-badge">${m.quant}</span>` : null}</span>
        <span class="mdl-card__about">${about}</span></span>
      ${m.running ? html`<span class=${`pill pill--${stopping ? "warn" : restarting || MS.loadBusy ? "info" : MS.data.loaded ? "accent" : "warn"}`} role="status">
          <i class=${`status__dot${stopping || restarting || MS.loadBusy ? " is-pulse" : ""}`}></i>${stopping ? "Stopping…" : restarting ? "Restarting…"
            : MS.loadBusy ? "Loading…" : MS.data.loaded ? "Running" : "Unloaded"}</span>`
        : loading ? html`<span class="pill pill--info" role="status"><i class="status__dot is-pulse"></i>Loading…</span>`
        : !m.ok ? html`<span class="pill pill--warn" title=${m.missing || ""}>${m.missing && m.missing.startsWith("its model files") ? "Files missing" : "Incomplete"}</span>`
        : html`<button type="button" class="btn btn--secondary btn--sm" disabled=${!!r} onClick=${() => switchTo(m)}><${Icon} name="swap" sm/>Switch to this</button>`}
    </div>
    <div class="mdl-chips">${chips.map(([k, v]) => html`<span class="mdl-chip"><span>${uiText(k)}</span><b>${v}</b></span>`)}</div>
    ${m.missing && !m.running ? html`<div class="mdl-warn">It can't start: ${m.missing}. Run the setup again to repair it (<code>./maya.sh --setup</code>).</div>` : null}
    <div class="mdl-card__foot">
      <span class="mdl-card__file"><code>${m.file}</code><span>·</span><span>${m.running ? "running now" : m.last_used ? `${uiText("Last used")} ${relTime(Date.parse(m.last_used))}` : ""}</span></span>
      <span class="mdl-card__acts">
        ${m.running ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => showView("monitor")}><${Icon} name="activity" sm/>${uiText("Monitor")}</button>` : null}
        ${m.running && MS.data.can_unload && !r ? html`<button type="button" class="btn btn--ghost btn--sm" disabled=${!!MS.loadBusy}
          onClick=${() => loadOrUnload(MS.data.loaded ? "unload" : "load")}><${Icon} name=${MS.data.loaded ? "stop" : "refresh"} sm/>${MS.data.loaded ? uiText("Unload") : uiText("Load")}</button>` : null}
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "engine" ? " is-on" : ""}`} aria-haspopup="dialog" disabled=${!m.ok}
          onClick=${() => openSheet(m, "engine")}><${Icon} name="sliders" sm/>${uiText("Engine settings")}</button>
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "overview" ? " is-on" : ""}`} aria-haspopup="dialog"
          onClick=${() => openSheet(m, "overview")}><${Icon} name="info" sm/>Details</button>
        <button type="button" class=${`btn btn--ghost btn--sm${sheet === "storage" ? " is-on" : ""}`} aria-haspopup="dialog"
          onClick=${() => openSheet(m, "storage")}><${Icon} name="disk" sm/>${uiText("Storage")}</button>
        <button type="button" class="btn btn--ghost btn--sm mdl-card__del" aria-haspopup="dialog" aria-label=${`Delete ${titleOf(m)}`}
          disabled=${!!why} title=${why || `Delete ${titleOf(m)} and free its disk space`} onClick=${() => askDelete(m)}><${Icon} name="trash" sm/>${uiText("Delete")}</button>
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
        <button type="button" class="glass-btn" data-chats aria-label=${uiText("Chats")} onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
        <span class="model-btn model-btn--phone">${uiText("Models")}</span>
        <button type="button" class="glass-btn" aria-label=${uiText("New chat")} onClick=${newChat}><${Icon} name="new-chat"/></button></header>`
      : !S.sideOpen ? html`<header class="chat-head"><div class="chat-head__left">
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label=${uiText("New chat")} title=${uiText("New chat")} onClick=${newChat}><${Icon} name="new-chat"/></button></div></header>` : null}
    <div class="mon__scroll"><div class="mon__page mdl__page">
      <div class="mon__head">
        <div><h1>${uiText("Models")}</h1><p>${uiText("The models set up on this machine. Maya runs one at a time.")}</p></div>
        <div class="mon__acts"><button type="button" class=${`btn btn--secondary btn--sm${MS.add ? " is-on" : ""}`} aria-expanded=${String(MS.add)}
          onClick=${() => { MS.add = !MS.add; emit(); if (MS.add) loadCatalog(); }}><${Icon} name="plus" sm/>${uiText("Add a model")}</button></div>
      </div>
      ${MS.add || pulling(MS.cat?.pull) ? html`<${Download}/>` : null}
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
          <button type="button" class="icon-btn icon-btn--sm" aria-label=${uiText("Dismiss")} onClick=${() => { MS.gone = null; emit(); }}><${Icon} name="close" sm/></button></div>` : null}
      ${MS.err && !D ? html`<div class="card mon__wait">${MS.err}</div>`
        : !D ? html`<div class="card mon__wait">Reading the models…</div>`
        : !D.models.length ? html`<div class="card mon__wait">No model is set up in this folder yet. The setup writes one: <code>./maya.sh --setup</code> (Windows: <code>START-MAYA.bat --setup</code>)</div>`
        : D.models.map((m) => html`<${Card} m=${m} key=${m.file}/>`)}
      ${D?.leftoverError ? html`<p class="mdl-note">${D.leftoverError}</p>` : null}
      ${D ? html`<${Leftovers} L=${D.leftovers}/>` : null}
      ${D && D.models.length ? html`<p class="mdl-foot"><${Icon} name="info" sm/><span>${D.restarts
        ? "Switching loads the selected model. Saved engine settings apply the next time the model starts."
        : "Saved engine settings apply the next time the model starts."}</span></p>` : null}
    </div></div>
    ${MS.sheet ? html`<${Sheet} key=${MS.sheet.file}/>` : null}
    ${MS.del ? html`<${DeleteDialog} key=${MS.del.m.file}/>` : null}
  </main>`;
}
