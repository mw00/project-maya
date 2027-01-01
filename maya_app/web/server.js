// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { authHeaders, getSessionToken, isDisconnected, requestJson } from "./lib.js";
import { t } from "./i18n.js";
import { notify, pushToast, store } from "./state.js";

let pollTimer = null;

export async function refreshHealth() {
  try {
    const resp = await fetch("health", { cache: "no-store", headers: authHeaders(false), credentials: "same-origin" });
    const data = await resp.json();
    const prev = store.health || {};
    const merged = { ...prev, ...data, httpStatus: resp.status };
    if (resp.ok && !isDisconnected() && getSessionToken()) {
      try {
        const mDoc = await requestJson("api/models");
        if (mDoc) {
          merged.model = mDoc.active_model || merged.model;
          merged.quant = mDoc.models?.find((item) => item.running)?.quant || "";
          merged.load_phase = mDoc.load_phase || (merged.loaded ? "ready" : "unloaded");
          merged.load_progress = mDoc.load_progress != null ? mDoc.load_progress : merged.load_progress;
          merged.loading = Boolean(mDoc.loading);
          merged.loaded = Boolean(mDoc.loaded);
          merged.lazy_load = Boolean(mDoc.lazy_load);
          merged.load_s = mDoc.load_s != null ? mDoc.load_s : merged.load_s;
        }
      } catch (_authErr) {
        // Keep minimal public health when not yet authenticated.
      }
    }
    store.health = merged;
  } catch (_err) {
    store.health = { running: false, loaded: false, load_phase: "offline", httpStatus: 0 };
  }
  notify();
  return store.health;
}

export async function refreshMetrics() {
  if (isDisconnected() || !getSessionToken()) {
    return store.metrics;
  }
  try {
    store.metrics = await requestJson("metrics");
    store.metricsError = "";
  } catch (_err) {
    store.metricsError = t("monitor.metricsFail");
  }
  notify();
  return store.metrics;
}

export async function refreshMcp() {
  store.mcpStatus = "loading";
  notify();
  try {
    const doc = await requestJson("api/mcp");
    store.mcp = doc;
    store.mcpStatus = "ready";
  } catch (_err) {
    store.mcp = null;
    store.mcpStatus = "error";
  }
  notify();
  return store.mcp;
}

export async function refreshContext() {
  try {
    store.contextInfo = await requestJson("api/context");
  } catch (_err) {
    store.contextInfo = null;
  }
  notify();
  return store.contextInfo;
}

export async function updateContext(contextTokens) {
  const n = Math.round(Number(contextTokens));
  const out = await requestJson("api/context", { method: "POST", body: { context: n } });
  await refreshContext();
  return out;
}

export async function refreshThinkingBudget() {
  try {
    store.thinkBudget = await requestJson("api/thinking-budget");
  } catch (_err) {
    store.thinkBudget = null;
  }
  notify();
  return store.thinkBudget;
}

export async function updateThinkingBudget(rawValue) {
  const trimmed = String(rawValue == null ? "" : rawValue).trim();
  const payload = trimmed === "" ? { budget: null } : { budget: Math.max(0, Math.round(Number(trimmed))) };
  store.thinkBudget = await requestJson("api/thinking-budget", { method: "POST", body: payload });
  notify();
  return store.thinkBudget;
}

export async function refreshPort() {
  try {
    store.portInfo = await requestJson("api/port");
  } catch (_err) {
    store.portInfo = null;
  }
  notify();
  return store.portInfo;
}

export async function updatePort(portNum) {
  const n = Math.round(Number(portNum));
  const out = await requestJson("api/port", { method: "POST", body: { port: n } });
  await refreshPort();
  return out;
}

export async function refreshSharedSettings() {
  try {
    store.sharedSettings = await requestJson("settings");
  } catch (_err) {
    store.sharedSettings = null;
  }
  notify();
  return store.sharedSettings;
}

export async function updateSharedSettings(defaultsObj) {
  store.sharedSettings = await requestJson("settings", {
    method: "POST",
    body: { defaults: defaultsObj },
  });
  notify();
  return store.sharedSettings;
}

export async function refreshUpdateStatus(force = false) {
  try {
    store.updateInfo = await requestJson(force ? "api/update?force=1" : "api/update");
  } catch (_err) {
    store.updateInfo = null;
  }
  notify();
  return store.updateInfo;
}

export async function runUpdateAction(action = "check") {
  const out = await requestJson("api/update", { method: "POST", body: { action } });
  store.updateInfo = out;
  notify();
  return out;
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
    store.savings = await requestJson("api/savings");
  } catch (_err) {
    store.savings = null;
  }
  notify();
  return store.savings;
}

export async function resetSavings() {
  const out = await requestJson("api/savings/reset", { method: "POST" });
  await refreshSavings();
  return out;
}

export async function saveSavingsPrices(modelKey, prices) {
  const out = await requestJson("api/savings/prices", {
    method: "POST",
    body: { [modelKey || "default"]: prices },
  });
  await refreshSavings();
  return out;
}

export async function refreshUsage(period = "all") {
  try {
    store.usage = await requestJson("api/usage?period=" + encodeURIComponent(period));
  } catch (_err) {
    store.usage = null;
  }
  notify();
  return store.usage;
}

export async function resetUsage(period = "all") {
  const out = await requestJson("api/usage/reset", { method: "POST" });
  await refreshUsage(period);
  return out;
}

export async function downloadSanitizedReport() {
  const data = await requestJson("api/report");
  const blob = new Blob([JSON.stringify(data, null, 2) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "mayaengine-report.json";
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
  pushToast("info", t("monitor.downloaded"), t("monitor.sanitized"));
  return data;
}

export function startPolling() {
  if (pollTimer !== null) return;
  const tick = async () => {
    if (isDisconnected()) return;
    await refreshHealth();
    if (isDisconnected() || !getSessionToken()) return;
    if (store.view === "monitor" || (store.health && store.health.running)) {
      await refreshMetrics();
    }
  };
  tick();
  pollTimer = window.setInterval(tick, 2500);
}

export function stopPolling() {
  if (pollTimer !== null) {
    window.clearInterval(pollTimer);
    pollTimer = null;
  }
}
