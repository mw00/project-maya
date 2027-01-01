// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { storeDel, storeGet, storeSet } from "./lib.js";

export const SUPPORTED_LOCALES = Object.freeze(["en", "pt-BR", "zh-CN", "ja", "es", "de"]);

export const LOCALE_OPTIONS = Object.freeze([
  Object.freeze({ tag: "en", label: "English" }),
  Object.freeze({ tag: "pt-BR", label: "Portugu\u00eas (Brasil)" }),
  Object.freeze({ tag: "zh-CN", label: "\u7b80\u4f53\u4e2d\u6587" }),
  Object.freeze({ tag: "ja", label: "\u65e5\u672c\u8a9e" }),
  Object.freeze({ tag: "es", label: "Espa\u00f1ol" }),
  Object.freeze({ tag: "de", label: "Deutsch" }),
]);

const CANONICAL_MAP = Object.freeze({
  en: "en",
  "pt-br": "pt-BR",
  "zh-cn": "zh-CN",
  ja: "ja",
  es: "es",
  de: "de",
});

const TRADITIONAL_ZH = new Set(["hant", "tw", "hk", "mo"]);
const SIMPLIFIED_ZH = new Set(["hans", "cn", "sg"]);
const HOLE_RE = /\{([A-Za-z_][A-Za-z_0-9]*)\}/g;

const _catalogs = new Map();
const _numFormatCache = new Map();
const _dateFormatCache = new Map();
const _changeListeners = new Set();

let _currentLocale = "en";
let _explicitChoice = "auto";
let _loadSeq = 0;
let _listenersBound = false;
let _loadFailed = false;

export function normalizeExactLocale(raw) {
  if (typeof raw !== "string") return null;
  const cleaned = raw.trim().replace(/_/g, "-").toLowerCase();
  return CANONICAL_MAP[cleaned] || null;
}

function matchSinglePreference(raw) {
  if (typeof raw !== "string") return null;
  let cleaned = raw.trim().replace(/_/g, "-");
  if (!cleaned) return null;
  try {
    if (typeof Intl !== "undefined" && typeof Intl.getCanonicalLocales === "function") {
      const canon = Intl.getCanonicalLocales(cleaned);
      if (canon && canon.length) cleaned = canon[0];
    }
  } catch (_err) {
    return null;
  }
  const low = cleaned.toLowerCase();
  if (low === "c" || low === "posix") return "en";
  if (CANONICAL_MAP[low]) return CANONICAL_MAP[low];
  const parts = low.split("-").filter(Boolean);
  if (!parts.length) return null;
  const primary = parts[0];
  const rest = parts.slice(1);
  if (primary === "zh") {
    if (rest.some((p) => TRADITIONAL_ZH.has(p))) return null;
    if (rest.length === 0 || rest.some((p) => SIMPLIFIED_ZH.has(p))) return "zh-CN";
    return null;
  }
  if (primary === "pt") return "pt-BR";
  if (primary === "en" || primary === "es" || primary === "de" || primary === "ja") {
    return primary;
  }
  return null;
}

export function resolveLocale(preferences) {
  const list = Array.isArray(preferences)
    ? preferences
    : (typeof preferences === "string" ? [preferences] : browserPreferences());
  for (const item of list) {
    const matched = matchSinglePreference(item);
    if (matched) return matched;
  }
  return "en";
}

function browserPreferences() {
  const out = [];
  if (typeof navigator !== "undefined") {
    if (Array.isArray(navigator.languages)) {
      for (const l of navigator.languages) {
        if (typeof l === "string" && l.trim()) out.push(l);
      }
    }
    if (typeof navigator.language === "string" && navigator.language.trim()) {
      out.push(navigator.language);
    }
  }
  return out;
}

function readStoredLocaleChoice() {
  const fromStore = storeGet("locale", null);
  const validJson = normalizeExactLocale(fromStore);
  if (validJson) return validJson;
  try {
    const raw = window.localStorage.getItem("maya.locale");
    const validPlain = normalizeExactLocale(raw);
    if (validPlain) return validPlain;
  } catch (_err) {
    // Private browsing or disabled storage.
  }
  return "auto";
}

function clearFormatterCaches() {
  _numFormatCache.clear();
  _dateFormatCache.clear();
}

function notifyLocaleChange() {
  for (const fn of Array.from(_changeListeners)) {
    try {
      fn(_currentLocale, _explicitChoice);
    } catch (_err) {
      // Ignore subscriber errors.
    }
  }
}

export function onLocaleChange(fn) {
  if (typeof fn !== "function") return () => {};
  _changeListeners.add(fn);
  return () => _changeListeners.delete(fn);
}

export function getLocale() {
  return _currentLocale;
}

export function getLocaleChoice() {
  return _explicitChoice;
}

export function isLocaleLoadFailed() {
  return _loadFailed;
}

async function fetchCatalog(tag) {
  const canon = normalizeExactLocale(tag);
  if (!canon) throw new Error("Unsupported locale");
  if (_catalogs.has(canon)) return _catalogs.get(canon);
  const url = new URL("./locales/" + canon + ".json", import.meta.url);
  const resp = await fetch(url.href, {
    cache: "no-cache",
    credentials: "same-origin",
  });
  if (!resp.ok) {
    throw new Error("HTTP " + resp.status);
  }
  const parsed = await resp.json();
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("Invalid locale catalog");
  }
  const clean = Object.create(null);
  for (const [k, v] of Object.entries(parsed)) {
    if (typeof k === "string" && typeof v === "string") {
      clean[k] = v;
    }
  }
  _catalogs.set(canon, clean);
  return clean;
}

function applyDocumentLang(tag) {
  try {
    if (typeof document !== "undefined" && document.documentElement) {
      document.documentElement.lang = tag;
    }
  } catch (_err) {
    // Ignore non-DOM environments.
  }
}

export async function setLocale(tagOrAuto, opts = {}) {
  const persist = opts.persist !== false;
  const isAuto = !tagOrAuto || tagOrAuto === "auto";
  const target = isAuto ? resolveLocale(browserPreferences()) : normalizeExactLocale(tagOrAuto);
  if (!target) {
    return { ok: false, locale: _currentLocale };
  }
  const mySeq = ++_loadSeq;
  try {
    if (!_catalogs.has("en")) {
      await fetchCatalog("en");
    }
    if (target !== "en") {
      await fetchCatalog(target);
    }
    if (mySeq !== _loadSeq) {
      return { ok: true, stale: true, locale: _currentLocale };
    }
    _currentLocale = target;
    _explicitChoice = isAuto ? "auto" : target;
    _loadFailed = false;
    if (persist) {
      if (isAuto) storeDel("locale");
      else storeSet("locale", target);
    }
    clearFormatterCaches();
    applyDocumentLang(_currentLocale);
    notifyLocaleChange();
    return { ok: true, locale: _currentLocale };
  } catch (_err) {
    if (mySeq !== _loadSeq) {
      return { ok: false, stale: true, locale: _currentLocale };
    }
    _loadFailed = true;
    if (!_catalogs.has(_currentLocale)) {
      _currentLocale = "en";
    }
    applyDocumentLang(_currentLocale);
    notifyLocaleChange();
    return { ok: false, locale: _currentLocale };
  }
}

export async function resetLocaleToAuto() {
  storeDel("locale");
  _explicitChoice = "auto";
  return setLocale("auto", { persist: true });
}

export async function initLocale() {
  const saved = readStoredLocaleChoice();
  _explicitChoice = saved;
  const initialTag = saved === "auto" ? resolveLocale(browserPreferences()) : saved;
  const mySeq = ++_loadSeq;
  try {
    await fetchCatalog("en");
  } catch (_enErr) {
    // Keep last-resort empty cache if network unavailable.
  }
  let resolvedTag = initialTag;
  if (initialTag !== "en") {
    try {
      await fetchCatalog(initialTag);
      _loadFailed = false;
    } catch (_err) {
      _loadFailed = true;
      resolvedTag = "en";
    }
  }
  if (mySeq === _loadSeq) {
    _currentLocale = resolvedTag;
    clearFormatterCaches();
    applyDocumentLang(_currentLocale);
  }
  if (!_listenersBound && typeof window !== "undefined") {
    _listenersBound = true;
    window.addEventListener("storage", (ev) => {
      if (ev && ev.key === "maya.locale") {
        const next = readStoredLocaleChoice();
        setLocale(next, { persist: false });
      }
    });
    window.addEventListener("languagechange", () => {
      if (_explicitChoice === "auto") {
        setLocale("auto", { persist: false });
      }
    });
  }
  return _currentLocale;
}

// Resolve only labels selected by the view. Chat text, code, file names, server
// messages and editable inputs never go through this lookup.
let labelKeys;
export function uiText(label) {
  if (_currentLocale === "en" || typeof label !== "string") return label;
  if (!labelKeys) {
    labelKeys = new Map();
    for (const [key, value] of Object.entries(_catalogs.get("en") || {})) {
      if (!value.includes("{") && !labelKeys.has(value)) labelKeys.set(value, key);
    }
  }
  const key = labelKeys.get(label);
  return key ? t(key) : label;
}

export function t(key, vars = null) {
  const cur = _catalogs.get(_currentLocale);
  const en = _catalogs.get("en");
  let tmpl = (cur && Object.prototype.hasOwnProperty.call(cur, key)) ? cur[key] : undefined;
  if (tmpl === undefined && en && Object.prototype.hasOwnProperty.call(en, key)) {
    tmpl = en[key];
  }
  if (typeof tmpl !== "string") return key;
  if (!vars || tmpl.indexOf("{") === -1) return tmpl;
  return tmpl.replace(HOLE_RE, (full, name) => {
    if (Object.prototype.hasOwnProperty.call(vars, name) && vars[name] !== undefined && vars[name] !== null) {
      return String(vars[name]);
    }
    return full;
  });
}

function pluralRule(tag, count) {
  const n = Math.abs(Math.trunc(Number(count) || 0));
  if (tag === "ja" || tag === "zh-CN") return "other";
  if (tag === "pt-BR") return (n === 0 || n === 1) ? "one" : "other";
  return n === 1 ? "one" : "other";
}

export function plural(base, count, vars = null) {
  const cat = pluralRule(_currentLocale, count);
  const merged = { count: formatNumber(Math.trunc(Number(count) || 0)), ...(vars || {}) };
  const key = base + "." + cat;
  const cur = _catalogs.get(_currentLocale);
  const en = _catalogs.get("en");
  if ((cur && Object.prototype.hasOwnProperty.call(cur, key)) || (en && Object.prototype.hasOwnProperty.call(en, key))) {
    return t(key, merged);
  }
  return t(base + ".other", merged);
}

export function formatNumber(value, options = undefined) {
  const n = Number(value);
  if (!Number.isFinite(n)) return "-";
  const cacheKey = _currentLocale + "|" + (options ? JSON.stringify(options) : "");
  let fmt = _numFormatCache.get(cacheKey);
  if (!fmt) {
    try {
      fmt = new Intl.NumberFormat(_currentLocale, options);
      _numFormatCache.set(cacheKey, fmt);
    } catch (_err) {
      return String(n);
    }
  }
  return fmt.format(n);
}

export function formatDate(value, options = undefined) {
  const d = value instanceof Date ? value : new Date(value);
  if (Number.isNaN(d.getTime())) return "-";
  const cacheKey = _currentLocale + "|" + (options ? JSON.stringify(options) : "");
  let fmt = _dateFormatCache.get(cacheKey);
  if (!fmt) {
    try {
      fmt = new Intl.DateTimeFormat(_currentLocale, options);
      _dateFormatCache.set(cacheKey, fmt);
    } catch (_err) {
      return d.toISOString();
    }
  }
  return fmt.format(d);
}

export function formatPhase(code) {
  const raw = String(code || "").trim().toLowerCase();
  if (!raw) return t("phase.unknown");
  const key = "phase." + raw;
  const translated = t(key);
  return translated !== key ? translated : t("phase.unknown");
}

export function formatFinishReason(code) {
  const raw = String(code || "stop").trim().toLowerCase();
  const key = "finish." + raw;
  const translated = t(key);
  return translated !== key ? translated : t("phase.unknown");
}
