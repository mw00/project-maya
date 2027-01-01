// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/lib.js - small helpers every part of the page uses: formatting, this browser's storage (localStorage for
// settings, IndexedDB for the chats), the server's address and key, the clipboard and file downloads.

export const SPRITE = "web/sprite.svg";
// where Maya can be supported (GitHub Sponsors): a heart by the model's name, beside an update, and on About - never a popup
export const SUPPORT_URL = "https://github.com/sponsors/mw00";

export const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
export const fmt = (n, d = 0) => (n == null || !Number.isFinite(Number(n)) ? "-"
  : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
export const kfmt = (n) => (n == null ? "-" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a token count in three figures: 96400 -> "96.4K", 1104000 -> "1.10M" (Settings > Token usage; the exact one in its title)
export const cfmt = (n) => {
  if (n == null || !Number.isFinite(Number(n))) return "-";
  const [v, u] = n >= 999.5e6 ? [n / 1e9, "B"] : n >= 999.5e3 ? [n / 1e6, "M"] : n >= 1e3 ? [n / 1e3, "K"] : [n, ""];
  return u ? `${fmt(v, v < 10 ? 2 : v < 100 ? 1 : 0)}${u}` : fmt(n);
};
// a context size: 32768 -> "32K", 1048576 -> "1M" (powers of two), else like kfmt
export const ctxfmt = (n) => (n && n % 1048576 === 0 ? `${fmt(n / 1048576)}M` : n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
// a token count as the context meter shows it (128K = 131,072)
export const tokfmt = (n) => (n == null ? "-" : n >= 1048576 ? ctxfmt(n) : n < 1000 ? fmt(n) : `${fmt(n / 1024, n < 10240 ? 1 : 0)}K`);
export const GIB = 1073741824;
export const gb = (b, d = 1) => (b == null ? "-" : fmt(b / GIB, d));   // memory: binary GB, as Windows shows it
export const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
// an age in seconds as people say it: "12 s", "4 min", "1 h 25 min"
export function ago(s) {
  if (s < 90) return `${fmt(s)} s`;
  if (s < 5400) return `${fmt(Math.round(s / 60))} min`;
  return `${fmt(Math.floor(s / 3600))} h ${fmt(Math.round((s % 3600) / 60))} min`;
}
export const timeStr = (t) => new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
export const rate = (mb) => (mb == null ? "-" : mb >= 1000 ? `${fmt(mb / 1024, 1)} GB/s` : `${fmt(mb, mb < 10 ? 1 : 0)} MB/s`);

// settings in localStorage ("maya.<key>", JSON)
export const store = {
  get(k, d) {
    try {
      let v = window.localStorage.getItem("maya." + k);
      return v === null ? d : JSON.parse(v);
    } catch (e) { return d; }
  },
  set(k, v) { try { window.localStorage.setItem("maya." + k, JSON.stringify(v)); } catch (e) { /* private mode: in memory only */ } },
};

// the chats' store (IndexedDB: no 5 MB cap, pictures and attached files kept, so a reopened chat sends exactly what it
// sent before)
export const db = (() => {
  let opening = null;
  const open = () => opening || (opening = new Promise((ok, bad) => {
    try {
      const r = indexedDB.open("maya", 1);
      r.onupgradeneeded = () => r.result.createObjectStore("chats", {keyPath: "id"});
      r.onsuccess = () => ok(r.result);
      r.onerror = () => bad(r.error);
    } catch (e) { bad(e); }
  }));
  const run = async (mode, fn) => {
    const d = await open();
    return new Promise((ok, bad) => {
      const t = d.transaction("chats", mode);
      const req = fn(t.objectStore("chats"));
      t.oncomplete = () => ok(req ? req.result : undefined);
      t.onerror = () => bad(t.error);
      t.onabort = () => bad(t.error);
    });
  };
  return {
    all: () => run("readonly", (s) => s.getAll()),
    put: (c) => run("readwrite", (s) => s.put(c)),
    del: (id) => run("readwrite", (s) => s.delete(id)),
    clear: () => run("readwrite", (s) => s.clear()),
  };
})();

export function storeDel(key) {
  try {
    window.localStorage.removeItem("maya." + key);
  } catch (_err) {
    // Ignore storage removal failures.
  }
}

// Short-lived in-memory session & bound CSRF tokens (NEVER persisted in localStorage; clears legacy maya.api_key on boot).
let _sessionToken = "";
let _scope = "control";
export const hasControl = () => !!_sessionToken && _scope === "control" && !_disconnected;
let _csrfToken = "";
let _disconnected = false;
let _authEpoch = 0;
let _pendingSessionAbort = null;
let _renewPromise = null;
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
  storeDel("apikey");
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
  _renewPromise = null;
}

export function clearSessionToken() {
  _authEpoch += 1;
  _sessionToken = "";
  _csrfToken = "";
  _disconnected = true;
  _renewPromise = null;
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

export async function disconnectSession() {
  try {
    await fetch("api/session/logout", {
      method: "POST",
      headers: authHeaders(false),
      cache: "no-store",
      credentials: "same-origin",
    });
  } catch (_err) {
    // Clear local state even if the logout request cannot be delivered.
  } finally {
    clearSessionToken();
  }
}

export async function establishSession(apiKey = "", opts = {}) {
  const keyText = typeof apiKey === "string" ? apiKey.trim() : "";
  const explicit = Boolean((opts && opts.explicit) || keyText);
  if (!explicit && _disconnected) {
    throw new Error("Session is disconnected");
  }
  // Concurrent renewal attempts (mount bootstrap, polling retries, 401 retry)
  // share one exchange instead of aborting each other.
  if (!explicit && _renewPromise) {
    return _renewPromise;
  }
  if (explicit) {
    _authEpoch += 1;
    _disconnected = false;
    _renewPromise = null;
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
  let requestPromise = null;
  requestPromise = (async () => {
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
        const err = new Error("Session exchange cancelled by disconnect");
        err.cancelled = true;
        throw err;
      }
      if (!resp.ok || !data.session_token) {
        throw new Error((data && data.error && data.error.message) || ("HTTP " + resp.status));
      }
      storeDel("api_key");
      _scope = data.scope;
      _sessionToken = String(data.session_token);
      _csrfToken = String(data.csrf_token || "");
      _disconnected = false;
      return data;
    } catch (err) {
      if (err && err.name === "AbortError") {
        const cancelled = new Error("Session exchange cancelled");
        cancelled.cancelled = true;
        throw cancelled;
      }
      throw err;
    } finally {
      if (_pendingSessionAbort === controller) {
        _pendingSessionAbort = null;
      }
      if (!explicit && _renewPromise === requestPromise) {
        _renewPromise = null;
      }
    }
  })();
  if (!explicit) {
    _renewPromise = requestPromise;
  }
  return requestPromise;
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
  if (typeof document !== "undefined" && !hasControl() && !path.startsWith("api/upgrade-notice") && path !== "api/tokens" && path !== "v1/models") {
    throw new Error("Connect with a control key in Settings to use this feature.");
  }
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
  return opts.text ? text : parsed || {};
}

export const storeGet = store.get, storeSet = store.set;
export const api = requestJson, headers = authHeaders, fmtContext = ctxfmt;

export async function writeClipboard(text) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
}

export function download(name, text, type = "text/plain") {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], {type}));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

// a chat's age in the sidebar's groups
export function dayGroup(t, now = new Date()) {
  const d = new Date(t);
  const start = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  if (t >= start) return "Today";
  if (t >= start - 86400000) return "Yesterday";
  if (t >= start - 7 * 86400000) return "Previous 7 days";
  if (t >= start - 30 * 86400000) return "Previous 30 days";
  return d.getFullYear() === now.getFullYear() ? d.toLocaleDateString([], {month: "long"})
                                               : d.toLocaleDateString([], {month: "long", year: "numeric"});
}
export function relTime(t) {
  const d = new Date(t), now = new Date();
  if (d.toDateString() === now.toDateString()) return timeStr(t);
  const y = new Date(now); y.setDate(now.getDate() - 1);
  if (d.toDateString() === y.toDateString()) return "Yesterday";
  return d.toLocaleDateString([], {month: "short", day: "numeric"});
}

// the platform's modifier key, as the shortcuts are shown
export const MOD = /Mac|iPhone|iPad/.test(globalThis.navigator?.platform || globalThis.navigator?.userAgent) ? "⌘" : "Ctrl";
export const isPhone = () => matchMedia("(max-width: 767px)").matches;
export const coarse = () => matchMedia("(pointer: coarse)").matches;
