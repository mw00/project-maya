// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/state.js - the page's one state object, how the view learns that it changed, and the small things every part
// uses: toasts, dialogs (confirmations, a text to type, the HTML preview), the theme and the chat settings.
import {useEffect, useState} from "./preact.js";
import {uiText} from "./i18n.js";
import {store, writeClipboard} from "./lib.js";

export { S as store };
export const S = {
  // what the server says
  health: {model: "maya", images: false, max_context: 0, version: null, api_key: false, mcp_tools: false},
  metrics: null,            // GET /metrics, every second
  conn: "connecting",       // "ok", "connecting", "down" (three failed polls), "key" (an API key is needed)
  mcp: {servers: [], tools: 0},
  ctxInfo: null,            // GET /api/context
  portInfo: null,           // GET /api/port
  thinkBudget: null,        // GET /api/thinking-budget: {budget, supported, saved}
  upgradeNotice: null,
  update: null,             // GET /api/update
  updateWatch: null,        // {to, down}: an update in progress
  reload: null,             // {to}: a context reload in progress (the composer waits)
  shared: {on: false, now: null},   // GET /settings: these settings as every API client's defaults

  // the view
  view: "chat",             // "chat", "monitor" or "models"
  sideOpen: store.get("side-open", true),   // the sidebar on a wide screen
  drawer: false,            // the chats drawer on a phone
  savedSheet: false,        // the phone's Saved sheet (what the API would have charged)
  settings: null,           // the Settings dialog's open section, or null
  search: false,            // the search dialog
  dialog: null,             // a confirmation or a question
  toasts: [],

  // the chats (chats.js)
  chats: [], current: null, folders: store.get("folders", []), folderOpen: store.get("folders-open", {}),
  busy: null, editIndex: null, attachments: [], draft: "", hint: "",
  ctx: {tokens: null, approx: false, why: ""},
};

// ------------------------------------------------------------------ change -> one repaint (batched)
const subs = new Set();
let queued = false;
export function emit() {
  if (queued) return;
  queued = true;
  queueMicrotask(() => { queued = false; for (const f of subs) f(); });
}
export function useStore() {
  const [, force] = useState(0);
  useEffect(() => {
    const f = () => force((n) => n + 1);
    subs.add(f);
    return () => subs.delete(f);
  }, []);
  return S;
}
export const set = (patch) => { Object.assign(S, patch); emit(); };

// ------------------------------------------------------------------ toasts
let toastId = 0;
export function toast(kind, title, text = "", ms = 3500, action = null) {
  const t = {id: ++toastId, kind, title, text, action};
  S.toasts = [...S.toasts, t].slice(-4);
  emit();
  setTimeout(() => dismissToast(t.id), ms);
}
export function dismissToast(id) { S.toasts = S.toasts.filter((t) => t.id !== id); emit(); }
export async function copyText(text, quiet = false) {
  await writeClipboard(text);
  if (!quiet) toast("success", "Copied to clipboard", "", 1800);
}

// ------------------------------------------------------------------ dialogs
// {title, body (HTML text or a node), actions: [{label, primary, danger, run}], wide, onClose}
let dialogReturn = null;
export function openDialog(d) {
  dialogReturn = document.activeElement;
  S.dialog = d;
  emit();
}
export function closeDialog(byAction = false) {
  const d = S.dialog;
  if (!d) return;
  S.dialog = null;
  emit();
  if (d.onClose && !byAction) d.onClose();
  setTimeout(() => {   // the keyboard goes back where it was, else into the dialog still open (Settings)
    if (dialogReturn && dialogReturn.focus && document.contains(dialogReturn)) dialogReturn.focus();
    else { const b = document.querySelector('.dialog [aria-current="page"]'); if (b) b.focus(); }
  }, 0);
}
export function confirmDialog(title, body, okLabel, danger = false) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, body, onClose: () => { if (!answered) ok(false); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(false); }},
                          {label: okLabel, primary: !danger, danger, run: () => { answered = true; ok(true); }}]});
  });
}
// a text to type: resolves with it, or null
export function promptDialog({title, label = "", value = "", placeholder = "", okLabel = "Save", multiline = false, note = ""}) {
  return new Promise((ok) => {
    let answered = false;
    openDialog({title, prompt: {label, value, placeholder, multiline, note}, onClose: () => { if (!answered) ok(null); },
                actions: [{label: "Cancel", run: () => { answered = true; ok(null); }},
                          {label: okLabel, primary: true, run: (v) => { answered = true; ok(v); }}]});
  });
}

// ------------------------------------------------------------------ the theme: dark, light, or the system's
// (saved as "maya.theme"; the old dashboard's "maya.ui-theme" is not read - dark is the default for everyone)
export function themeChoice() { try { return localStorage.getItem("maya.theme") || "dark"; } catch (e) { return "dark"; } }
export function applyTheme() {
  const c = themeChoice();
  const t = c === "system" ? (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark") : c;
  document.documentElement.dataset.theme = t;
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = t === "dark" ? "#19191d" : "#ffffff";
}
export function setTheme(c) {
  try { localStorage.setItem("maya.theme", c); localStorage.removeItem("maya.ui-theme"); } catch (e) { /* ignore */ }
  applyTheme();
  emit();
}
globalThis.matchMedia?.("(prefers-color-scheme: light)").addEventListener("change", () => { if (themeChoice() === "system") applyTheme(); });
// the colours, in either theme: "default" (neutral greys, violet the accent) or "violet" (violet-tinted surfaces and a soft
// glow, the earlier dashboard's look) - saved as "maya.scheme" in this browser; <html data-scheme="violet"> (tokens.css)
export function schemeChoice() { try { return localStorage.getItem("maya.scheme") === "violet" ? "violet" : "default"; } catch (e) { return "default"; } }
export function applyScheme() {
  if (schemeChoice() === "violet") document.documentElement.dataset.scheme = "violet";
  else delete document.documentElement.dataset.scheme;
}
export function setScheme(c) {
  try { if (c === "violet") localStorage.setItem("maya.scheme", c); else localStorage.removeItem("maya.scheme"); } catch (e) { /* ignore */ }
  applyScheme();
  emit();
}

// ------------------------------------------------------------------ the chat settings (each model keeps its own)
export const DEFAULTS = {thinking: "high", temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0, max: "", seed: "", show: true,
                         mcp: true, system: "", sys_default: false, thinking_v: 2,
                         repetition_penalty: "", frequency_penalty: "", presence_penalty: ""};
export const PENALTIES = ["repetition_penalty", "frequency_penalty", "presence_penalty"];
export const MODEL_FAMILIES = {
  qwen4: {
    id: "qwen4moe",
    label: "Qwen4-35B-A3B",
    logo: "web/logo-qwen.svg",
    levels: [
      { id: "off", labelKey: "common.off", enableThinking: false, effort: "none" },
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
      { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 4096 },
  },
  ik2: {
    id: "ik2",
    label: "Inkling 2 Mini",
    logo: "web/logo-thinking-machines.svg",
    levels: [
      { id: "off", labelKey: "common.off", enableThinking: false, effort: "none" },
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "medium", labelKey: "mode.medium", enableThinking: true, effort: "medium" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
      { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.6, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 4096 },
  },
  nemochonk: {
    id: "nemochonk",
    label: "Mistral 5 Nano",
    logo: "web/logo-mistral.svg",
    levels: [
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
      { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 4096 },
  },
  glm: {
    id: "glm53",
    label: "GLM-5.3-Flash",
    logo: "web/logo-glm.svg",
    levels: [
      { id: "off", labelKey: "common.off", enableThinking: false, effort: "none" },
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
      { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
    ],
    defaultLevel: "max",
    sampling: { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
  deepseek: {
    id: "ds4",
    label: "DeepSeek-V4.1-Flash",
    logo: "web/logo-deepseek.svg",
    levels: [
      { id: "off", labelKey: "common.off", enableThinking: false, effort: "none" },
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
      { id: "max", labelKey: "mode.max", enableThinking: true, effort: "max" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.6, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
  hy4: {
    id: "hy4",
    label: "Hy4.1-Flash",
    logo: "web/logo-hy4.svg",
    levels: [
      { id: "no_think", labelKey: "common.off", enableThinking: false, effort: "none" },
      { id: "high", labelKey: "mode.high", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
};

// Keep public catalog IDs separate from the family aliases used by chat profiles.
export const MODEL_IDS = Object.values(MODEL_FAMILIES).map((profile) => profile.id);

export function familyOfModel(modelName) {
  const raw = String(modelName || "").toLowerCase();
  if (raw.includes("qwen4") || raw.includes("qwen")) return "qwen4";
  if (raw.includes("ik2") || raw.includes("inkling")) return "ik2";
  if (raw.includes("nemo") || raw.includes("mistral")) return "nemochonk";
  if (raw.includes("glm")) return "glm";
  if (raw.includes("ds4") || raw.includes("deepseek")) return "deepseek";
  if (raw.includes("hy4")) return "hy4";
  return "qwen4";
}

export function familyProfile(modelName) {
  return MODEL_FAMILIES[familyOfModel(modelName)] || MODEL_FAMILIES.qwen4;
}

export function modelLogo(name) {
  const p = name && name !== "maya" && familyProfile(name);
  return p ? {src: p.logo, mono: p.id === "glm53"} : null;
}
const SHORT_LABELS = {
  qwen4moe: "Qwen4-35B",
  ik2: "Inkling 2",
  nemochonk: "Mistral 5",
  glm53: "GLM-5.3",
  ds4: "DeepSeek V4.1",
  hy4: "Hy4.1-Flash",
};
export function modelName(id, short = false) {
  if (!id || id === "maya") return "Maya";
  const p = familyProfile(id);
  return short && SHORT_LABELS[p.id] ? SHORT_LABELS[p.id] : p.label;
}

// The chat API takes an effort name, including none for Off.
export const familyOf = (model = S.health.model) => familyOfModel(model);
const effort = (level) => level.enableThinking ? level.effort : "none";
const LEVEL = {none: ["Off", "Answers right away"], auto: ["Auto", "It decides whether to think"], low: ["Low", "A short think"],
               medium: ["Medium", "A moderate think"], high: ["High", "Thinks it through"], xhigh: ["XHigh", "Thinks hard"],
               max: ["Max", "The most thorough, and the longest"]};
export const THINK_TITLES = {
  glm: {none: "No thinking: it answers right away", low: "GLM's Low: a short think", high: "GLM's High: thinks it through",
        max: "GLM's Max: the most thorough, and the longest"},
  deepseek: {none: "No thinking: it answers right away", low: "DeepSeek's Low: reasoning effort 50",
             high: "DeepSeek's High: reasoning effort 75", max: "DeepSeek's Max: reasoning effort 100, the most thorough"},
  hy4: {none: "No thinking: it answers right away (Hy4.1-Flash's no_think)", high: "Hy4.1-Flash's High: thinks it through (its default)"},
  ik2: {none: "No thinking: it answers right away (effort 0)", low: "Effort 0.2: a short think",
        medium: "Effort 0.7: a moderate think", high: "Effort 0.9 (its default): thinks it through",
        max: "Effort 0.99: the most thorough, and the longest"},
  qwen4: {none: "No thinking: it answers right away (reasoning effort off)", low: "Reasoning effort low: a short think",
          high: "Reasoning effort high (its default): thinks it through",
          max: "Reasoning effort xhigh: the most thorough, and the longest"},
  nemochonk: {low: "Reasoning effort low: a short think",
              high: "Reasoning effort high (its default): thinks it through",
              max: "Reasoning effort max: the most thorough, and the longest"},
};
export let THINKING = [], LEVELS = [];
export function setFamily(model) {
  const profile = familyProfile(model);
  THINKING = profile.levels.map(effort);
  LEVELS = THINKING.map((id) => ({id, name: LEVEL[id][0], desc: LEVEL[id][1]}));
  DEFAULTS.thinking = effort(profile.levels.find((l) => l.id === profile.defaultLevel));
  for (const key of ["temperature", "top_p", "top_k", "min_p"]) DEFAULTS[key] = profile.sampling[key];
  return familyOf(model);
}
setFamily("");
export const thinkTitles = () => Object.fromEntries(LEVELS.map(({id, desc}) =>
  [id, uiText(desc) === desc ? THINK_TITLES[familyOf()][id] : uiText(desc)]));
// the thinking bar's pill (chat-view.js' ThinkingBar): over the chosen level's segment only, whatever the model's levels
// - `i` its place (the first when the level is not the model's), `at` / `width` in percent of the track
export function thinkPill(level) {
  const n = LEVELS.length, i = Math.max(0, LEVELS.findIndex((l) => l.id === level));
  return {i, n, at: (i * 100) / n, width: 100 / n};
}
export const PRESETS = {precise: {temperature: 0}, balanced: {temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0},
                        creative: {temperature: 1.0, top_p: 0.95, top_k: 0, min_p: 0.05}};
export const PRESET_NAMES = {precise: "Precise", balanced: "Balanced", creative: "Creative"};
export function presetOf(p) {
  const t = +p.temperature;
  for (const [k, v] of Object.entries(PRESETS)) {
    if (Object.entries(v).every(([kk, vv]) => (kk === "temperature" || t > 0) && Math.abs(+p[kk] - vv) < 1e-9)) return k;
  }
  return null;
}
const glmLevel = (v) => ({medium: "high", high: "max", xhigh: "max"}[v] || v);

const NEAREST = {xhigh: ["max", "high"], medium: ["high", "low"], max: ["xhigh", "high"], high: ["medium", "max"],
                 low: ["low"], none: ["none"]};
export function levelFor(level) {
  if (THINKING.includes(level)) return level;
  return (NEAREST[level] || []).find((l) => THINKING.includes(l)) || null;
}

export const prefsKey = () => familyOf() === "glm" ? "sampling" : "sampling_" + familyOf();
export let P = null;                     // the running model's chat settings: its defaults, then its user's own choices
// stored: only what the user chose (a preset, a slider, a level) - the model's own defaults fill the rest, so they apply
// until its user picks something.  Before (prefs_v 3) a change saved every value as it was then, the defaults too:
// those that equal this model's defaults are not a choice and follow the model from now on
const CHOSEN = ["thinking", "temperature", "top_p", "top_k", "min_p", ...PENALTIES];
export function loadPrefs(key = prefsKey()) {
  let own = store.get(key, {}) || {};
  if (own.prefs_v !== 3 && S.health && S.health.model) {   // (once, against this model's defaults - not the built-in)
    own = {...own, prefs_v: 3};
    for (const k of CHOSEN) if (k in own && String(own[k]) === String(DEFAULTS[k])) delete own[k];
    store.set(key, own);
  }
  const p = {...DEFAULTS, ...own};
  if (p.thinking_v !== 2) { p.thinking = glmLevel(p.thinking); p.thinking_v = 2; }
  if (!THINKING.includes(p.thinking)) p.thinking = levelFor(p.thinking) || DEFAULTS.thinking;
  P = p;
  return p;
}
export function savePrefs(patch) {
  P = {...P, ...patch};
  const key = prefsKey();
  store.set(key, {...(store.get(key, {}) || {}), ...patch, prefs_v: 3});
  emit();
}
// the model running: its id and its files (the label: "GLM-5.3-Flash · Maya-L") - another one is a model switch
export const modelId = () => `${S.health.model || ""}|${S.health.model_label || ""}`;
// a model switch (the Models page's, or another model found when the page loads - a setup that changed it): the
// user's sampling choices and level do not carry over - each model starts at its own standard parameters (the owner,
// 2026-10-27); within one model they stay, across reloads.  True when it was a switch.
export function newModelCheck() {
  const id = modelId(), was = store.get("model", null);
  store.set("model", id);
  if (!S.health.model || was === null || was === id) return false;
  let keys = [];                                  // (every model's stored settings: "maya.sampling", "maya.sampling_<family>")
  try { keys = Object.keys(localStorage).filter((k) => k.startsWith("maya.sampling")).map((k) => k.slice(5)); } catch (e) { /* none */ }
  for (const key of new Set([prefsKey(), ...keys])) {
    const own = {...(store.get(key, {}) || {})};
    for (const k of CHOSEN) delete own[k];
    store.set(key, own);
  }
  return true;
}

// back to the model's own for these settings (Settings' Reset): no longer the user's
export function resetPrefs(keys) {
  const key = prefsKey(), own = {...(store.get(key, {}) || {})};
  for (const k of keys) delete own[k];
  store.set(key, {...own, prefs_v: 3});
  P = {...P, ...Object.fromEntries(keys.map((k) => [k, DEFAULTS[k]]))};
  emit();
}
loadPrefs("sampling");
// the instructions new chats start with
export const defaultSystem = () => (P.sys_default ? P.system || "" : "");
