// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, render, useEffect, useLayoutEffect, useRef, useState } from "./preact.js";
import { applyTheme, familyProfile, pushToast, setActiveView, setSidebarCollapsed, setSidebarOpen, setTheme, useStore, store, notify } from "./state.js";
import { getLocale, getLocaleChoice, initLocale, t } from "./i18n.js";
import { fmtContext, fmtTokens } from "./lib.js";
import { loadChats } from "./chats.js";
import {
  dismissUpgradeNotice,
  refreshContext,
  refreshMcp,
  refreshThinkingBudget,
  refreshUpgradeNotice,
  startPolling,
  stopPolling,
} from "./server.js";
import { Sidebar } from "./sidebar.js";
import { ChatView } from "./chat-view.js";
import { MonitorView } from "./monitor.js";
import { ModelsView } from "./models.js";
import { SettingsView } from "./settings.js";
import { Badge, Button, Icon, Modal, ModelStatus, ToastStack } from "./ui.js";

function TopBar({ mobile }) {
  const s = useStore();
  const chat = s.view === "chat";
  const model = s.health?.model;
  const name = model ? familyProfile(model).label : "Maya";
  const nextTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  const max = s.metrics?.max_context || s.contextInfo?.context || s.contextInfo?.max_context;
  const tokens = s.tokenPreview?.tokens;
  const percent = max ? Math.min(100, 100 * tokens / max) : 0;
  const count = t("format.tokens", { count: fmtTokens(tokens) + (max ? " / " + fmtContext(max) : "") });

  return html`
    <header class="chat-head">
      <div class="chat-head__left">
        ${(mobile || s.sidebarCollapsed) && html`
          <${Button} variant="ghost" size="icon" icon=${mobile ? "menu" : "panel-left"}
            id="menu-button" aria-expanded=${String(s.sidebarOpen)} aria-controls="navigation"
            title=${t("nav.open")} onClick=${() => mobile ? setSidebarOpen(true) : setSidebarCollapsed(false)} />
        `}
        ${chat ? html`
          <button type="button" class="model-btn" title=${t("chat.models")} onClick=${() => setActiveView("models")}>
            <span>${name}</span><${Icon} name="chevron" />
          </button>
        ` : html`<h1>${t(s.view === "models" ? "nav.models" : "nav.monitor")}</h1>`}
      </div>
      <div class="chat-head__right">
        ${chat && tokens != null && html`
          <span class="meter" title=${count} aria-label=${count}>
            ${max > 0 && html`<svg viewBox="0 0 24 24" class="meter__ring" aria-hidden="true">
              <circle cx="12" cy="12" r="10" class="meter__track" />
              <circle cx="12" cy="12" r="10" pathLength="100" class="meter__fill"
                stroke-dasharray=${percent + " 100"} />
            </svg>`}
            <span>${count}</span>
          </span>
        `}
        ${!chat && html`<${ModelStatus} health=${s.health} />`}
        <${Button} variant="ghost" size="icon" icon=${nextTheme === "light" ? "sun" : "moon"}
          title=${nextTheme === "light" ? t("theme.light") : t("theme.dark")} onClick=${() => setTheme(nextTheme)} />
        ${!chat && html`<${Button} variant="ghost" size="icon" icon="chat"
          title=${t("nav.chat")} onClick=${() => setActiveView("chat")} />`}
      </div>
    </header>
  `;
}

const UPGRADE_WARNING_REASON_KEYS = {
  pack_sources_missing: "upgrade.warn.pack_sources_missing",
  pack_without_raw_weights: "upgrade.warn.pack_without_raw_weights",
  weights_not_found: "upgrade.warn.weights_not_found",
  unverifiable_weight_file: "upgrade.warn.unverifiable_weight_file",
  incomplete_shards: "upgrade.warn.incomplete_shards",
  unsupported_config: "upgrade.warn.unsupported_config",
  bootstrap_failed: "upgrade.warn.bootstrap_failed",
};

const UPGRADE_WARNING_SUB_REASON_KEYS = {
  malformed_json: "upgrade.warn.sub.malformed_json",
  registry_mismatch: "upgrade.warn.sub.registry_mismatch",
  ik2_mtp_safetensors: "upgrade.warn.sub.ik2_mtp_safetensors",
  unsupported_drafter_format: "upgrade.warn.sub.unsupported_drafter_format",
  engram_override: "upgrade.warn.sub.engram_override",
  ple_engram_conflict: "upgrade.warn.sub.ple_engram_conflict",
  drafter_conflict: "upgrade.warn.sub.drafter_conflict",
  missing_companion: "upgrade.warn.sub.missing_companion",
  invalid_command: "upgrade.warn.sub.invalid_command",
  schema_invalid: "upgrade.warn.sub.schema_invalid",
  qwen4_missing_final_shard: "upgrade.warn.sub.qwen4_missing_final_shard",
};

function formatUpgradeWarning(w) {
  if (!w || typeof w !== "object") return "";
  const code = typeof w.reason_code === "string" ? w.reason_code : "";
  const subCode = typeof w.sub_reason === "string" ? w.sub_reason : "";
  const rawParams = w.params && typeof w.params === "object" ? w.params : {};
  const params = {
    model: rawParams.model || w.display_name || w.model_id || "",
    config: rawParams.config || w.config_file || "",
    file: rawParams.file || "",
    command: rawParams.command || "maya setup",
  };
  if ((code === "unsupported_config" || code === "incomplete_shards") && subCode && UPGRADE_WARNING_SUB_REASON_KEYS[subCode]) {
    return t(UPGRADE_WARNING_SUB_REASON_KEYS[subCode], params);
  }
  const locKey = UPGRADE_WARNING_REASON_KEYS[code];
  if (locKey) {
    return t(locKey, params);
  }
  return w.config_file || "";
}

function UpgradeNoticeModal() {
  const s = useStore();
  const [busy, setBusy] = useState(false);
  const [dismissError, setDismissError] = useState("");
  const notice = s.upgradeNotice;
  const showMigration = Boolean(notice && notice.show === true);
  const showRetryOnly = Boolean(notice && !showMigration && notice.operational_retry_active === true);
  const open = showMigration || showRetryOnly;
  if (!open) return null;

  const retiredList = Array.isArray(notice.retired_models) ? notice.retired_models : [];
  const linkedList = Array.isArray(notice.linked_models) ? notice.linked_models : [];
  const warningsList = showRetryOnly
    ? (Array.isArray(notice.operational_warnings) ? notice.operational_warnings : [])
    : (Array.isArray(notice.missing_weight_warnings) ? notice.missing_weight_warnings : []);
  const rollbackTag = String(notice.rollback_tag || "v1.2.48");
  const rollbackCmd = String(notice.rollback_command || "git checkout v1.2.48");
  const rawUrl = String(notice.rollback_url || "");
  const safeRollbackUrl = rawUrl.startsWith("https://") ? rawUrl : "";

  const handleDismiss = async () => {
    if (busy) return;
    setBusy(true);
    setDismissError("");
    try {
      await dismissUpgradeNotice();
    } catch (_err) {
      const msg = t("upgrade.dismissFail");
      setDismissError(msg);
      pushToast("error", msg);
    } finally {
      setBusy(false);
    }
  };

  const footer = html`
    <${Button} variant="primary" disabled=${busy} onClick=${handleDismiss}>
      ${showRetryOnly ? t("upgrade.retryDismiss") : t("upgrade.dismiss")}
    </${Button}>
  `;

  const renderWarningItem = (w, idx) => {
    const techDetail = typeof w?.technical_detail === "string" ? w.technical_detail.trim() : "";
    return html`
      <li key=${"warn-" + idx} class="me-upgrade-item me-upgrade-item-detected">
        <span>${formatUpgradeWarning(w)}</span>
        ${techDetail ? html`
          <details class="me-field-hint">
            <summary>${t("upgrade.warn.technicalDetail")}</summary>
            <div class="me-mono">${techDetail}</div>
          </details>
        ` : null}
      </li>
    `;
  };

  if (showRetryOnly) {
    return html`
      <${Modal} open=${open} title=${"\u26a0\ufe0f " + t("upgrade.retryTitle")} onClose=${handleDismiss} footer=${footer}>
        <p class="me-upgrade-lead">${t("upgrade.retryIntro")}</p>
        ${dismissError ? html`
          <div role="alert" class="me-upgrade-error">${dismissError}</div>
        ` : null}
        ${warningsList.length ? html`
          <div class="me-upgrade-section me-upgrade-warnings">
            <ul class="me-upgrade-list">
              ${warningsList.map(renderWarningItem)}
            </ul>
          </div>
        ` : null}
      </${Modal}>
    `;
  }

  return html`
    <${Modal} open=${open} title=${"\u26a0\ufe0f " + t("upgrade.noticeTitle")} onClose=${handleDismiss} footer=${footer}>
      <p class="me-upgrade-lead">${t("upgrade.noticeIntro")}</p>
      <p class="me-upgrade-safe">${t("upgrade.filesUntouched")}</p>
      ${dismissError ? html`
        <div role="alert" class="me-upgrade-error">${dismissError}</div>
      ` : null}

      <div class="me-upgrade-section">
        <h4 class="me-upgrade-heading">${t("upgrade.retiredHeading")}</h4>
        <ul class="me-upgrade-list">
          ${retiredList.map((item) => {
            const detected = Boolean(item && item.detected);
            const cfgs = Array.isArray(item && item.configs) ? item.configs : [];
            return html`
              <li key=${item.id} class=${detected ? "me-upgrade-item me-upgrade-item-detected" : "me-upgrade-item"}>
                <div class="me-upgrade-item-row">
                  <strong>${item.name}</strong>
                  ${detected ? html`<${Badge} tone="warn">${t("upgrade.detectedBadge")}</${Badge}>` : null}
                </div>
                ${cfgs.length ? html`
                  <div class="me-field-hint me-mono">${t("upgrade.detectedConfigs", { files: cfgs.join(", ") })}</div>
                ` : null}
              </li>
            `;
          })}
        </ul>
      </div>

      ${linkedList.length ? html`
        <div class="me-upgrade-section">
          <h4 class="me-upgrade-heading">${t("upgrade.linkedHeading")}</h4>
          <p class="me-field-hint">${t("upgrade.linkedNote")}</p>
          <ul class="me-upgrade-list">
            ${linkedList.map((m, idx) => html`
              <li key=${(m.managed_config || m.model_id || "m") + "-" + idx} class="me-upgrade-item">
                <div class="me-upgrade-item-row">
                  <strong>${m.display_name || m.model_id}</strong>
                  ${m.config_file ? html`<span class="me-field-hint me-mono">${m.config_file}</span>` : null}
                </div>
              </li>
            `)}
          </ul>
        </div>
      ` : null}

      ${warningsList.length ? html`
        <div class="me-upgrade-section me-upgrade-warnings">
          <h4 class="me-upgrade-heading">${t("upgrade.warningsHeading")}</h4>
          <ul class="me-upgrade-list">
            ${warningsList.map(renderWarningItem)}
          </ul>
        </div>
      ` : null}

      <div class="me-upgrade-section">
        <h4 class="me-upgrade-heading">${t("upgrade.rollbackHeading")}</h4>
        <p class="me-field-hint">${t("upgrade.rollbackBody", { version: rollbackTag })}</p>
        <code class="me-upgrade-code me-mono">${rollbackCmd}</code>
        ${safeRollbackUrl ? html`
          <div>
            <a class="me-upgrade-link" href=${safeRollbackUrl} target="_blank" rel="noopener noreferrer">
              ${t("upgrade.rollbackLink", { version: rollbackTag })}
            </a>
          </div>
        ` : null}
      </div>
    </${Modal}>
  `;
}

function App() {
  const s = useStore();
  const [mobile, setMobile] = useState(() => window.matchMedia("(max-width: 900px)").matches);
  const retriedNoticeRef = useRef(false);

  useEffect(() => {
    applyTheme(s.theme);
    loadChats();
    startPolling();
    refreshContext();
    refreshThinkingBudget();
    refreshMcp();
    refreshUpgradeNotice();
    return () => stopPolling();
  }, []);

  useEffect(() => {
    if (s.health && s.health.status === "ok" && s.upgradeNotice === null && !retriedNoticeRef.current) {
      retriedNoticeRef.current = true;
      refreshUpgradeNotice({ retryOnError: false });
    }
  }, [s.health && s.health.status, s.upgradeNotice]);

  useLayoutEffect(() => {
    const media = window.matchMedia("(max-width: 900px)");
    const resize = () => {
      setMobile(media.matches);
      setSidebarOpen(false);
    };
    media.addEventListener("change", resize);
    return () => media.removeEventListener("change", resize);
  }, []);

  useLayoutEffect(() => {
    if (!s.sidebarOpen) return;
    const button = document.getElementById("menu-button");
    document.querySelector(".side__head button")?.focus();
    const close = () => setSidebarOpen(false);
    const escape = (ev) => {
      if (ev.key === "Escape" && !document.querySelector("dialog[open]")) close();
    };
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("keydown", escape);
      button?.focus();
    };
  }, [s.sidebarOpen]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: light)");
    const sync = () => {
      if (store.theme === "system") {
        applyTheme("system");
        notify();
      }
    };
    media.addEventListener("change", sync);
    return () => media.removeEventListener("change", sync);
  }, []);

  let body = null;
  if (s.view === "monitor") body = html`<${MonitorView} />`;
  else if (s.view === "models") body = html`<${ModelsView} />`;
  else body = html`<${ChatView} mobile=${mobile} />`;

  return html`
    <div class=${"me-shell" + (s.sidebarOpen ? " is-open" : "")}>
      <${Sidebar} mobile=${mobile} />
      <main class="me-main" inert=${s.sidebarOpen || undefined}>
        <${TopBar} mobile=${mobile} />
        ${body}
      </main>
      ${s.settingsOpen && html`<${SettingsView} />`}
      <${UpgradeNoticeModal} />
      ${!s.settingsOpen && html`<${ToastStack} />`}
    </div>
  `;
}

const rootEl = document.getElementById("app");
if (rootEl) {
  initLocale().finally(() => {
    store.locale = getLocale();
    store.localeChoice = getLocaleChoice();
    render(html`<${App} />`, rootEl);
  });
}
