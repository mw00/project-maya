// serve/web/state.js - the page's one state object, how the view learns that it changed, and the small things every part
// uses: toasts, dialogs (confirmations, a text to type, the HTML preview), the theme and the chat settings.
import {useEffect, useState} from "./preact.js";
import {store, writeClipboard} from "./lib.js";

export const S = {
  // what the server says
  health: {model: "maya", images: false, max_context: 0, version: null, api_key: false, mcp_tools: false},
  metrics: null,            // GET /metrics, every second
  conn: "connecting",       // "ok", "connecting", "down" (three failed polls), "key" (an API key is needed)
  mcp: {servers: [], tools: 0},
  ctxInfo: null,            // GET /api/context
  portInfo: null,           // GET /api/port
  thinkBudget: null,        // GET /api/thinking-budget: {budget, supported, saved}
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
matchMedia("(prefers-color-scheme: light)").addEventListener("change", () => { if (themeChoice() === "system") applyTheme(); });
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
// thinking: GLM's own levels - none (Off), low, high, max - and DeepSeek's by the same names; MiniMax-M3.1's: Off, Auto
// (no effort named: its template's default, the default here) and its card's five efforts, each in its template's
// adaptive mode (the model decides whether to think).  The page before v1.0.18 saved Qwen-era names, where its
// "Medium" was GLM's High and its "High" GLM's Max: they are translated once (thinking_v 2)
// (the penalties: blank, none sent - no model has any as a standard; its user may set them)
export const DEFAULTS = {thinking: "high", temperature: 0.6, top_p: 0.95, top_k: 20, min_p: 0, max: "", seed: "", show: true,
                         mcp: true, system: "", sys_default: false, thinking_v: 2,
                         repetition_penalty: "", frequency_penalty: "", presence_penalty: ""};
export const PENALTIES = ["repetition_penalty", "frequency_penalty", "presence_penalty"];
// CYBER-FROST-3.8-PS (Qwen3.8's template, thinking always on): Off (the think block closed the way its Qwen base writes
// thinking off - frontend.ChatTemplate) and its three reasoning efforts, low / medium / xhigh
// Hy4-flash (Tencent's template): High, or Off (its no_think) - the only two it is made for
// Inkling 2 (thinkingmachines' template: an effort level 0 .. 0.99 by name, its author's levels): Off (effort 0, the
// answer's text opened at once - the server's), Low 0.2, Medium 0.7, High 0.9 (its template's default, "auto") and Max
// 0.99 (its xhigh is the same 0.99; its minimal, 0.1, the server reads as off - as a client's "minimal" for every model)
// Ling-3.2-air (inclusionAI's template, one switch): High, its default ("detailed thinking on"), or Off ("detailed
// thinking off" - really off)
// Qwen4-35B-A3B (Qwen's template: reasoning efforts off, low, high - its default - and xhigh; it refuses medium): Off,
// Low, High and Max.  The ids are the server's level names (serve/frontend.py EFFORT), which it turns into the
// template's: none -> thinking off (effort off), low -> low, high -> high, max -> xhigh - its Max is the template's
// xhigh, so every level sent is one the template takes (no Medium: the template raises on it)
const THINK_LEVELS = {glm: ["none", "low", "high", "max"], deepseek: ["none", "low", "high", "max"],
                      minimax: ["none", "auto", "low", "medium", "high", "xhigh", "max"], qwen: ["none", "low", "medium", "xhigh"],
                      hy4: ["none", "high"], ik2: ["none", "low", "medium", "high", "max"], ling: ["none", "high"],
                      qwen4: ["none", "low", "high", "max"], nemochonk: ["low", "high", "max"],
                      glimmer: ["low", "medium", "high", "max"]};
const THINK_DEFAULT = {glm: "max", deepseek: "high", minimax: "auto", qwen: "xhigh", hy4: "high", ik2: "high", ling: "high",
                       qwen4: "high", nemochonk: "high", glimmer: "high"};   // (the run config's level wins: loadHealth)
const LEVEL = {none: ["Off", "Answers right away"], auto: ["Auto", "It decides whether to think"], low: ["Low", "A short think"],
               medium: ["Medium", "A moderate think"], high: ["High", "Thinks it through"], xhigh: ["XHigh", "Thinks hard"],
               max: ["Max", "The most thorough, and the longest"]};
const LEVEL_MINIMAX = {low: "Effort low", medium: "Effort medium", high: "Effort high", xhigh: "Effort extra-high",
                       max: "Effort max, the most thorough"};   // (each: it decides whether to think, at that effort)
export const THINK_TITLES = {
  glm: {none: "No thinking: it answers right away", low: "GLM's Low: a short think", high: "GLM's High: thinks it through",
        max: "GLM's Max: the most thorough, and the longest"},
  deepseek: {none: "No thinking: it answers right away", low: "DeepSeek's Low: reasoning effort 50",
             high: "DeepSeek's High: reasoning effort 75", max: "DeepSeek's Max: reasoning effort 100, the most thorough"},
  minimax: {none: "No thinking: it answers right away", auto: "MiniMax's default: it decides whether to think, no effort set",
            low: "Effort low: it decides whether to think, and keeps it short", medium: "Effort medium: it decides whether to think",
            high: "Effort high: it decides whether to think, and thinks it through",
            xhigh: "Effort extra-high: it decides whether to think, and thinks hard",
            max: "Effort max: it decides whether to think - the most thorough, and the longest"},
  hy4: {none: "No thinking: it answers right away (Hy4's no_think)", high: "Hy4's High: thinks it through (its default)"},
  ik2: {none: "No thinking: it answers right away (effort 0)", low: "Effort 0.2: a short think",
        medium: "Effort 0.7: a moderate think", high: "Effort 0.9 (its default): thinks it through",
        max: "Effort 0.99: the most thorough, and the longest"},
  ling: {none: "No thinking: it answers right away (its template's \"detailed thinking off\")",
         high: "Ling's High: thinks it through (its default, \"detailed thinking on\")"},
  qwen: {none: "No thinking: it answers right away", low: "Reasoning effort low: a short think", medium: "Reasoning effort medium: thinks it through",
         xhigh: "Reasoning effort xhigh (its default): checks its assumptions and alternatives - the most thorough"},
  qwen4: {none: "No thinking: it answers right away (reasoning effort off)", low: "Reasoning effort low: a short think",
          high: "Reasoning effort high (its default): thinks it through",
          max: "Reasoning effort xhigh: the most thorough, and the longest"},
  nemochonk: {low: "Reasoning effort low: a short think",
              high: "Reasoning effort high (its default): thinks it through",
              max: "Reasoning effort max: the most thorough, and the longest"},
  glimmer: {low: "Reasoning effort low: a short think",
            medium: "Reasoning effort medium: a moderate think",
            high: "Reasoning effort high (its default): thinks it through",
            max: "Reasoning effort max (the template's xhigh): the most thorough, and the longest"},
};
// Qwen4 (Qwen4-35B-A3B on maya-qwen4moe) by any of its names: the API's qwen4-35b-a3b, Qwen's and unsloth's names
// (Qwen4-35B-A3B[-UD-Q4_K_XL], unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL), Maya's (the setup's qwen4-ud-q4_k_xl, the
// family's qwen4moe) - tested before Qwen3.8's rule, which every one of them also
// matches.  Never CYBER-FROST, nor a qwen4exp / qwen4next name (the GGUF architecture Qwen3.8-Flash-Next has too, and
// the `maya` engine's name for it: tools/maya_changed.py's NAME_EXCEPTIONS) - Qwen3.8 keeps "qwen"
const QWEN4_RX = /qwen[-_ ]?4(?!\d|exp|next)/i;
const isQwen4 = (model) => QWEN4_RX.test(model || "") && !/cyber-frost/i.test(model || "");
// the running model's family, its thinking levels (THINKING, LEVELS: live bindings) and their titles
export const familyOf = (model = S.health.model) =>
  (/deepseek/i.test(model || "") ? "deepseek" : /minimax/i.test(model || "") ? "minimax"
    : /nemochonk/i.test(model || "") ? "nemochonk"
    : /glimmer/i.test(model || "") ? "glimmer"
    : isQwen4(model) ? "qwen4" : /cyber-frost|qwen/i.test(model || "") ? "qwen" : /hy4/i.test(model || "") ? "hy4"
    : /inkling/i.test(model || "") ? "ik2" : /^ling-/i.test(model || "") ? "ling" : "glm");
export let THINKING = THINK_LEVELS.glm;
export let LEVELS = [];
export function setFamily(model) {
  const f = familyOf(model);
  THINKING = THINK_LEVELS[f];
  LEVELS = THINKING.map((id) => ({id, name: LEVEL[id][0], desc: (f === "minimax" && LEVEL_MINIMAX[id]) || LEVEL[id][1]}));
  DEFAULTS.thinking = THINK_DEFAULT[f];
  return f;
}
setFamily("");
export const thinkTitles = () => THINK_TITLES[familyOf()];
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

// a level this model does not offer (a chat started on another model): the nearest it has - MiniMax's XHigh is Max
// elsewhere, its Medium High (as the server maps them), Auto the model's own default - not the default whatever it was
const NEAREST = {xhigh: ["max", "high"], medium: ["high", "low"], max: ["xhigh", "high"], high: ["medium", "max"],
                 low: ["low"], none: ["none"]};
export function levelFor(level) {
  if (THINKING.includes(level)) return level;
  return (NEAREST[level] || []).find((l) => THINKING.includes(l)) || null;
}

// GLM-5.3 (744B, its API name "glm-5.3") keeps its own, apart from GLM-5.3-Flash's ("sampling"): before v1.1.59 both
// used "sampling", so the 744B's starts once from what was saved there (Flash's stays as it was)
const GLM53_KEY = "sampling_glm53";
const isGlm53 = (model = S.health.model) => /^glm-5\.3$/i.test(String(model || "").trim());
function ownKeyOnce(key) {
  if (key === GLM53_KEY && store.get(key, null) === null) {
    const was = store.get("sampling", null);
    if (was !== null) store.set(key, was);
  }
  return key;
}
export const prefsKey = () => ownKeyOnce(isGlm53() ? GLM53_KEY
  : {deepseek: "sampling_deepseek", minimax: "sampling_minimax", qwen: "sampling_qwen", hy4: "sampling_hy4",
     ik2: "sampling_ik2", ling: "sampling_ling", qwen4: "sampling_qwen4"}[familyOf()] || "sampling");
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
  ownKeyOnce(GLM53_KEY);                          // (the 744B's own first: a switch away from it clears what it chose)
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
