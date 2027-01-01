// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { formatNumber, t } from "./i18n.js";

const PREFIX = "maya.";

export function storeGet(key, fallback = null) {
  try {
    const raw = window.localStorage.getItem(PREFIX + key);
    if (raw === null) return fallback;
    return JSON.parse(raw);
  } catch (_err) {
    return fallback;
  }
}

export function storeSet(key, value) {
  try {
    window.localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch (_err) {
    // Private browsing or quota limit: keep state in memory only.
  }
}

export function storeDel(key) {
  try {
    window.localStorage.removeItem(PREFIX + key);
  } catch (_err) {
    // Ignore storage removal failures.
  }
}

export function storeKeys(subPrefix = "") {
  const full = PREFIX + subPrefix;
  try {
    const found = [];
    for (let i = 0; i < window.localStorage.length; i += 1) {
      const k = window.localStorage.key(i);
      if (k && k.startsWith(full)) {
        found.push(k.slice(PREFIX.length));
      }
    }
    return found;
  } catch (_err) {
    return [];
  }
}

// Short-lived in-memory session & bound CSRF tokens (NEVER persisted in localStorage; clears legacy maya.api_key on boot).
let _sessionToken = "";
let _csrfToken = "";
let _disconnected = false;
let _authEpoch = 0;
let _pendingSessionAbort = null;
const _disconnectListeners = new Set();

function _consumeInjectedMeta(name) {
  try {
    const meta = document.querySelector('meta[name="' + name + '"]');
    if (!meta) return "";
    const val = String(meta.getAttribute("content") || "").trim();
    meta.remove();
    return val;
  } catch (_err) {
    return "";
  }
}

try {
  storeDel("api_key");
  _sessionToken = _consumeInjectedMeta("maya-session-token");
  _csrfToken = _consumeInjectedMeta("maya-csrf-token");
} catch (_err) {
  _sessionToken = "";
  _csrfToken = "";
}

export function getSessionToken() {
  return _sessionToken;
}

export function getCsrfToken() {
  return _csrfToken;
}

export function isDisconnected() {
  return _disconnected;
}

export function onDisconnect(fn) {
  if (typeof fn !== "function") return () => {};
  _disconnectListeners.add(fn);
  return () => _disconnectListeners.delete(fn);
}

export function setSessionToken(tok, csrf = "") {
  _authEpoch += 1;
  _sessionToken = typeof tok === "string" ? tok.trim() : "";
  if (typeof csrf === "string") {
    _csrfToken = csrf.trim();
  }
  _disconnected = false;
}

export function clearSessionToken() {
  _authEpoch += 1;
  _sessionToken = "";
  _csrfToken = "";
  _disconnected = true;
  if (_pendingSessionAbort) {
    try {
      _pendingSessionAbort.abort();
    } catch (_err) {
      // Ignore abort errors.
    }
    _pendingSessionAbort = null;
  }
  storeDel("api_key");
  for (const fn of Array.from(_disconnectListeners)) {
    try {
      fn();
    } catch (_err) {
      // Ignore listener errors.
    }
  }
}

export async function establishSession(apiKey = "", opts = {}) {
  const keyText = typeof apiKey === "string" ? apiKey.trim() : "";
  const explicit = Boolean((opts && opts.explicit) || keyText);
  if (!explicit && _disconnected) {
    throw new Error("Session is disconnected");
  }
  if (explicit) {
    _authEpoch += 1;
    _disconnected = false;
  }
  const myEpoch = _authEpoch;
  if (_pendingSessionAbort) {
    try {
      _pendingSessionAbort.abort();
    } catch (_err) {
      // Ignore superseded exchange abort.
    }
  }
  const controller = new AbortController();
  _pendingSessionAbort = controller;
  const hdrs = {
    "Content-Type": "application/json",
    "X-Maya-Requested-With": "MayaUI",
  };
  if (_sessionToken) {
    hdrs["X-Maya-Session"] = _sessionToken;
  }
  if (_csrfToken) {
    hdrs["X-Maya-CSRF"] = _csrfToken;
  }
  const body = keyText ? { api_key: keyText } : {};
  try {
    const resp = await fetch("api/session", {
      method: "POST",
      headers: hdrs,
      body: JSON.stringify(body),
      cache: "no-store",
      credentials: "same-origin",
      signal: controller.signal,
    });
    const data = await resp.json().catch(() => ({}));
    if (_disconnected || myEpoch !== _authEpoch) {
      throw new Error("Session exchange cancelled by disconnect");
    }
    if (!resp.ok || !data.session_token) {
      throw new Error((data && data.error && data.error.message) || ("HTTP " + resp.status));
    }
    storeDel("api_key");
    _sessionToken = String(data.session_token);
    _csrfToken = String(data.csrf_token || "");
    _disconnected = false;
    return data;
  } finally {
    if (_pendingSessionAbort === controller) {
      _pendingSessionAbort = null;
    }
  }
}

export function authHeaders(withJson = false) {
  const hdrs = {
    "X-Maya-Requested-With": "MayaUI",
  };
  if (withJson) {
    hdrs["Content-Type"] = "application/json";
  }
  const tok = getSessionToken();
  if (tok) {
    hdrs["X-Maya-Session"] = tok;
  }
  const csrf = getCsrfToken();
  if (csrf) {
    hdrs["X-Maya-CSRF"] = csrf;
  }
  return hdrs;
}

export async function requestJson(path, opts = {}) {
  const method = opts.method || "GET";
  const hasBody = opts.body !== undefined;
  const runOnce = async () => {
    const init = {
      method,
      headers: authHeaders(hasBody),
      cache: "no-store",
      credentials: "same-origin",
    };
    if (opts.signal) {
      init.signal = opts.signal;
    }
    if (hasBody) {
      init.body = JSON.stringify(opts.body);
    }
    return fetch(path, init);
  };

  let resp = await runOnce();
  if ((resp.status === 401 || resp.status === 403) && !_disconnected && !opts._retried && path !== "api/session") {
    try {
      await establishSession("");
      if (!_disconnected) {
        resp = await runOnce();
      }
    } catch (_renewErr) {
      // Surface the original auth error below so the UI can prompt for API key if needed.
    }
  }
  const text = await resp.text();
  let parsed = null;
  if (text.trim()) {
    try {
      parsed = JSON.parse(text);
    } catch (_err) {
      parsed = null;
    }
  }
  if (!resp.ok) {
    const msg = (parsed && parsed.error && parsed.error.message)
      || (parsed && parsed.message)
      || (text && text.slice(0, 200))
      || ("HTTP " + resp.status);
    const err = new Error(msg);
    err.status = resp.status;
    err.payload = parsed;
    throw err;
  }
  return parsed || {};
}

export function fmtNumber(val, decimals = 0) {
  const n = Number(val);
  if (!Number.isFinite(n)) return "-";
  return formatNumber(n, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

export function fmtTokens(val) {
  const n = Number(val);
  if (!Number.isFinite(n) || n < 0) return "0";
  if (n >= 1000000) return formatNumber(n / 1000000, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + "M";
  if (n >= 10000) return formatNumber(n / 1000, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + "K";
  return formatNumber(Math.round(n));
}

// Context windows use binary multiples. Usage counters keep their decimal units.
export function fmtContext(tokens) {
  const n = Number(tokens);
  if (n > 0 && n % 1048576 === 0) return (n / 1048576) + "M";
  if (n > 0 && n % 1024 === 0) return (n / 1024) + "K";
  return fmtTokens(n);
}

export function fmtBytes(bytes) {
  const n = Number(bytes);
  if (!Number.isFinite(n) || n < 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let idx = 0;
  let cur = n;
  while (cur >= 1024 && idx < units.length - 1) {
    cur /= 1024;
    idx += 1;
  }
  const numStr = idx === 0
    ? formatNumber(Math.round(cur))
    : formatNumber(cur, { minimumFractionDigits: cur >= 100 ? 1 : 2, maximumFractionDigits: cur >= 100 ? 1 : 2 });
  return numStr + " " + units[idx];
}

export function fmtDuration(sec) {
  const n = Number(sec);
  if (!Number.isFinite(n) || n < 0) return "-";
  if (n < 1) return Math.round(n * 1000) + " ms";
  if (n < 60) return formatNumber(n, { minimumFractionDigits: 1, maximumFractionDigits: 1 }) + " s";
  const mins = Math.floor(n / 60);
  const rem = Math.round(n % 60);
  return t("format.duration", { minutes: mins, seconds: rem });
}

export function fmtUsd(amount) {
  const n = Number(amount);
  if (!Number.isFinite(n) || n < 0) return "$0.00";
  if (n < 0.01 && n > 0) return "$" + n.toFixed(4);
  return "$" + n.toFixed(2);
}

export function fmtRate(tps) {
  const n = Number(tps);
  if (!Number.isFinite(n) || n <= 0) return "-";
  const rateStr = n >= 100
    ? formatNumber(n, { maximumFractionDigits: 0 })
    : formatNumber(n, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  return t("format.rate", { rate: rateStr });
}

export function debounce(fn, delayMs) {
  let timer = null;
  return function debounced(...args) {
    if (timer !== null) {
      window.clearTimeout(timer);
    }
    timer = window.setTimeout(() => {
      timer = null;
      fn(...args);
    }, delayMs);
  };
}

export async function copyText(text) {
  if (navigator.clipboard && navigator.clipboard.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const el = document.createElement("textarea");
  el.value = text;
  el.className = "me-sr-copy";
  document.body.appendChild(el);
  el.select();
  document.execCommand("copy");
  document.body.removeChild(el);
}

export function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("file.image")));
    reader.readAsDataURL(file);
  });
}

export function readFileAsText(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error(t("file.text")));
    reader.readAsText(file);
  });
}

export function makeId(prefix = "id") {
  const rnd = Math.random().toString(36).slice(2, 10);
  return prefix + "-" + Date.now().toString(36) + "-" + rnd;
}
