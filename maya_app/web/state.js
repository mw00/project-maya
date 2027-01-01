// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { useEffect, useState } from "./preact.js";
import { makeId, storeDel, storeGet, storeSet } from "./lib.js";
import { getLocale, getLocaleChoice, onLocaleChange } from "./i18n.js";

// Strict v2.0.0 six-model family profiles (including Hy4.1-Flash's no_think mode).
export const MODEL_FAMILIES = {
  qwen4: {
    id: "qwen4moe",
    label: "Qwen4-35B-A3B",
    logo: "web/logo-qwen.svg",
    levels: [
      { id: "off", labelKey: "mode.fast", enableThinking: false, effort: "none" },
      { id: "on", labelKey: "mode.think", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "on",
    sampling: { temperature: 0.7, top_p: 0.8, top_k: 20, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 4096 },
  },
  ik2: {
    id: "ik2",
    label: "Inkling 2 Mini",
    logo: "web/logo-thinking-machines.svg",
    levels: [
      { id: "off", labelKey: "mode.direct", enableThinking: false, effort: "none" },
      { id: "on", labelKey: "mode.think", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "on",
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
      { id: "off", labelKey: "mode.direct", enableThinking: false, effort: "none" },
      { id: "low", labelKey: "mode.low", enableThinking: true, effort: "low" },
      { id: "medium", labelKey: "mode.medium", enableThinking: true, effort: "medium" },
      { id: "high", labelKey: "mode.max", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "high",
    sampling: { temperature: 0.7, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
  deepseek: {
    id: "ds4",
    label: "DeepSeek-V4.1-Flash",
    logo: "web/logo-deepseek.svg",
    levels: [
      { id: "off", labelKey: "mode.direct", enableThinking: false, effort: "none" },
      { id: "on", labelKey: "mode.think", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "on",
    sampling: { temperature: 0.6, top_p: 0.95, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
  hy4: {
    id: "hy4",
    label: "Hy4.1-Flash",
    logo: "web/logo-hy4.svg",
    levels: [
      { id: "no_think", labelKey: "mode.noThink", enableThinking: false, effort: "no_think" },
      { id: "on", labelKey: "mode.think", enableThinking: true, effort: "high" },
    ],
    defaultLevel: "on",
    sampling: { temperature: 0.7, top_p: 0.9, top_k: 40, min_p: 0.0, repetition_penalty: 1.0, max_tokens: 8192 },
  },
};

// Keep public catalog IDs separate from the family aliases used by chat profiles.
export const MODEL_IDS = Object.values(MODEL_FAMILIES).map((profile) => profile.id);

export const DEFAULT_SAMPLING = {
  temperature: 0.7,
  top_p: 0.9,
  top_k: 40,
  min_p: 0.0,
  repetition_penalty: 1.0,
  frequency_penalty: 0.0,
  presence_penalty: 0.0,
  max_tokens: 4096,
  seed: "",
  system_prompt: "",
};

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

export function getTheme() {
  try {
    return window.localStorage.getItem("maya.theme") || "dark";
  } catch (_err) {
    return "dark";
  }
}

export function applyTheme(choice) {
  let effective = choice || "dark";
  if (effective === "system") {
    effective = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }
  document.documentElement.dataset.theme = effective === "light" ? "light" : "dark";
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) {
    meta.setAttribute("content", getComputedStyle(document.documentElement).getPropertyValue("--me-canvas").trim());
  }
}

export function setTheme(choice) {
  const val = choice === "light" || choice === "system" ? choice : "dark";
  try {
    window.localStorage.setItem("maya.theme", val);
  } catch (_err) {
    // Ignore storage errors.
  }
  applyTheme(val);
  store.theme = val;
  notify();
}

export function getScheme() {
  try {
    return window.localStorage.getItem("maya.scheme") === "violet" ? "violet" : "default";
  } catch (_err) {
    return "default";
  }
}

export function setScheme(choice) {
  const val = choice === "violet" ? "violet" : "default";
  try {
    if (val === "violet") {
      window.localStorage.setItem("maya.scheme", "violet");
      document.documentElement.dataset.scheme = "violet";
    } else {
      window.localStorage.removeItem("maya.scheme");
      delete document.documentElement.dataset.scheme;
    }
  } catch (_err) {
    // Ignore storage errors.
  }
  store.scheme = val;
  applyTheme(store.theme);
  notify();
}

export const store = {
  view: "chat",
  sidebarOpen: false,
  sidebarCollapsed: storeGet("sidebar_collapsed", false),
  settingsOpen: false,
  theme: getTheme(),
  scheme: getScheme(),
  locale: "en",
  localeChoice: "auto",
  health: null,
  metrics: null,
  mcp: null,
  mcpStatus: "loading",
  contextInfo: null,
  thinkBudget: null,
  portInfo: null,
  sharedSettings: null,
  updateInfo: null,
  upgradeNotice: null,
  savings: null,
  usage: null,
  mcpEnabled: storeGet("mcp_enabled", true),
  sampling: { ...DEFAULT_SAMPLING, ...(storeGet("sampling", {}) || {}) },
  chats: [],
  activeChatId: null,
  toasts: [],
  tokenPreview: null,
};

onLocaleChange((tag, choice) => {
  store.locale = tag || getLocale();
  store.localeChoice = choice || getLocaleChoice();
  notify();
});

const listeners = new Set();

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function notify() {
  for (const fn of listeners) {
    fn();
  }
}

export function useStore() {
  const [, setTick] = useState(0);
  useEffect(() => subscribe(() => setTick((t) => t + 1)), []);
  return store;
}

export function setActiveView(view) {
  store.settingsOpen = view === "settings";
  if (!store.settingsOpen) store.view = view;
  store.sidebarOpen = false;
  notify();
}

export function setSidebarOpen(open) {
  store.sidebarOpen = Boolean(open);
  notify();
}

export function setSidebarCollapsed(value) {
  store.sidebarCollapsed = value;
  storeSet("sidebar_collapsed", value);
  notify();
}

export function setMcpEnabled(enabled) {
  store.mcpEnabled = enabled;
  storeSet("mcp_enabled", enabled);
  notify();
}

export function getSampling() {
  return store.sampling;
}

export function setSampling(patch) {
  store.sampling = { ...store.sampling, ...patch };
  storeSet("sampling", store.sampling);
  notify();
}

export function resetSampling(modelName) {
  const prof = familyProfile(modelName);
  store.sampling = { ...DEFAULT_SAMPLING, ...prof.sampling };
  storeDel("sampling");
  notify();
}

export function pushToast(level, title, detail = "", durationMs = 4200) {
  const id = makeId("toast");
  store.toasts = [...store.toasts.slice(-4), { id, level, title, detail }];
  notify();
  if (durationMs > 0) {
    window.setTimeout(() => dismissToast(id), durationMs);
  }
  return id;
}

export function dismissToast(id) {
  store.toasts = store.toasts.filter((t) => t.id !== id);
  notify();
}
