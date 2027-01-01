// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/app.js - the MayaEngine web app: the chat, the Monitor and Settings, built with Preact + htm (web/preact.js,
// local: the page needs nothing from the network).  The state lives in state.js; the server's side in server.js; the chats
// in chats.js.
import {html, render, useEffect, useRef, useState} from "./preact.js";
import {initLocale, onLocaleChange, t} from "./i18n.js";
import {refreshUpgradeNotice, dismissUpgradeNotice, refreshAuthConfig} from "./server.js";
import {Modal} from "./ui.js";
import {toast as pushToast} from "./state.js";
import {establishSession, getSessionToken, isPhone} from "./lib.js";
import {S, applyScheme, applyTheme, closeDialog, emit, useStore} from "./state.js";
import {loadHealth, loadMcp, loadUpdate, poll, whenHealth} from "./server.js";
import {cancelEdit, chatView, focusInput, loadChats, newChat, newChatObj, openChat, resumePending, resumePendingStreams, send, stopAnswer,
        updateCtxMeter} from "./chats.js";
import {DialogHost, Toasts, trapTab} from "./ui.js";
import {SavedSheet, SearchDialog, Sidebar, openSettings, setSide, showView} from "./sidebar.js";
import {ChatPage} from "./chat-view.js";
import {SettingsDialog} from "./settings.js";
import {MonitorPage} from "./monitor.js";
import {ModelsPage} from "./models.js";

applyTheme();
applyScheme();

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
    <button class="btn btn--primary" disabled=${busy} onClick=${handleDismiss}>
      ${showRetryOnly ? t("upgrade.retryDismiss") : t("upgrade.dismiss")}
    </button>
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
                  ${detected ? html`<span class="pill pill--warn">${t("upgrade.detectedBadge")}</span>` : null}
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

function AuthModal() {
  const s = useStore();
  const [apiKey, setApiKey] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  if (!s.authRequired) return null;
  const cfg = s.authConfig || {};
  const oidc = cfg.oidc || null;
  const useStaticKey = cfg.static_key !== false;
  const startOidc = () => {
    const ret = window.location.pathname + window.location.search;
    window.location.href = "auth/oidc/login?return=" + encodeURIComponent(ret || "/");
  };
  const connect = async () => {
    const key = apiKey.trim();
    if (busy || !key) return;
    setBusy(true);
    setError("");
    try {
      await establishSession(key, { explicit: true });
      setApiKey("");
      S.authRequired = false;
      S.authError = "";
      emit();
      loadHealth();
      loadMcp();
      refreshUpgradeNotice({ retryOnError: false });
      resumePendingStreams();
    } catch (err) {
      setError((err && err.message) || t("connection.failed"));
    } finally {
      setBusy(false);
    }
  };
  const shownError = error || s.authError || "";
  return html`<${Modal} open=${true} title=${t("connection.title")} onClose=${() => {}}>
    ${shownError ? html`<div role="alert" class="me-upgrade-error">${t("connection.failed")}: ${shownError}</div>` : null}
    ${oidc ? html`
      <div class="field">
        <button type="button" class="btn btn--primary" onClick=${startOidc}>
          ${t("connection.sso", { provider: oidc.provider || "SSO" })}
        </button>
      </div>
    ` : null}
    ${oidc && useStaticKey ? html`<div class="field__note">${t("connection.orKey")}</div>` : null}
    ${useStaticKey ? html`
      <div class="field">
        <label class="field__label" for="auth-api-key">${t("connection.key")}</label>
        <div style="display:flex;gap:8px;align-items:center">
          <input id="auth-api-key"
            class="input"
            type="password"
            autocomplete="current-password"
            placeholder=${t("connection.bearer")}
            value=${apiKey}
            onInput=${(ev) => setApiKey(ev.target.value)}
            onKeyDown=${(ev) => { if (ev.key === "Enter") connect(); }}
          />
          <button type="button" class=${oidc ? "btn" : "btn btn--primary"} disabled=${busy || !apiKey.trim()} onClick=${connect}>
            ${t("connection.connect")}
          </button>
        </div>
        <div class="field__note">${t("connection.hint")}</div>
      </div>
    ` : null}
    ${!oidc && !useStaticKey ? html`
      <div class="field__note">${cfg.trusted_network ? t("connection.trustedHint") : t("connection.noMethods")}</div>
    ` : null}
  </${Modal}>`;
}

function App() {
  useStore();
  const phone = isPhone();
  useEffect(() => {
    let cancelled = false;
    try {
      const url = new URL(window.location.href);
      const authError = url.searchParams.get("auth_error");
      if (authError) {
        S.authError = authError;
        url.searchParams.delete("auth_error");
        history.replaceState({}, "", url.pathname + (url.search || "") + url.hash);
      }
    } catch (_err) {
      // Ignore URL parsing failures.
    }
    (async () => {
      if (!getSessionToken()) {
        try {
          await establishSession("");
          if (cancelled) return;
          if (S.authRequired || S.authError) {
            S.authRequired = false;
            S.authError = "";
            emit();
          }
          refreshAuthConfig();
          loadHealth();
          loadMcp();
          refreshUpgradeNotice({ retryOnError: false });
          resumePendingStreams();
        } catch (err) {
          if (cancelled || (err && err.cancelled)) return;
          try {
            await refreshAuthConfig();
          } catch (_cfgErr) {
            // The modal falls back to the static-key form.
          }
          if (cancelled) return;
          S.authRequired = true;
          emit();
        }
      } else {
        refreshAuthConfig();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);
  useEffect(() => {
    // the address follows the view: #monitor, #models, #settings (an old #about opens Settings' About)
    const want = S.view === "monitor" ? "#monitor" : S.view === "models" ? "#models" : S.settings ? "#settings" : "";
    if (location.hash !== want) history.replaceState(null, "", want || location.pathname + location.search);
  });
  const page = S.view === "monitor" ? html`<${MonitorPage}/>` : S.view === "models" ? html`<${ModelsPage}/>` : html`<${ChatPage}/>`;
  return html`<div class=${`shell${S.sideOpen && !phone ? "" : " shell--closed"}`}>
    ${phone ? html`<${PhonePush} page=${page}/>` : S.sideOpen ? html`<${Sidebar}/>` : null}
    ${phone ? null : page}
    ${S.settings ? html`<${SettingsDialog}/>` : null}
    ${S.search ? html`<${SearchDialog}/>` : null}
    ${S.savedSheet && phone ? html`<${SavedSheet}/>` : null}
    <${AuthModal}/>
    <${UpgradeNoticeModal}/>
    <${DialogHost}/>
    <${Toasts}/>
  </div>`;
}

// a phone: the chats slide in from the left and push the page over (as ChatGPT's app), its edge left in view, dimmed; a
// tap there, a swipe to the left, Escape or × closes them.  Both stay in the page, so they slide back as well.
function PhonePush({page}) {
  const open = !!S.drawer;
  const [drag, setDrag] = useState(0);
  const touch = useRef(null);
  const close = () => { S.drawer = false; emit(); };
  const start = (e) => {
    touch.current = open && e.touches.length === 1 ? {x: e.touches[0].clientX, y: e.touches[0].clientY, on: false} : null;
  };
  const move = (e) => {
    const t = touch.current;
    if (!t) return;
    const dx = e.touches[0].clientX - t.x, dy = e.touches[0].clientY - t.y;
    if (!t.on) {
      if (Math.abs(dy) > 10 && Math.abs(dy) > Math.abs(dx)) { touch.current = null; return; }   // (a scroll)
      if (dx > -10) return;
      t.on = true;
    }
    setDrag(Math.min(0, dx));
  };
  const end = () => {
    const t = touch.current;
    touch.current = null;
    if (!t || !t.on) return;
    if (drag < -70) close();
    setDrag(0);
  };
  return html`<div class=${`push${open ? " is-open" : ""}${drag ? " is-drag" : ""}`} style=${drag ? `--push-drag:${drag}px` : ""}
      onTouchStart=${start} onTouchMove=${move} onTouchEnd=${end} onTouchCancel=${end}>
    <${Sidebar} drawer open=${open}/>
    <div class="push__main" inert=${open}>${page}</div>
    <button type="button" class="push__dim" tabindex="-1" aria-hidden="true" onClick=${close}></button>
  </div>`;
}

// ------------------------------------------------------------------ the keyboard
document.addEventListener("keydown", (e) => {
  const mod = e.ctrlKey || e.metaKey;
  if (mod && e.shiftKey && (e.key === "O" || e.key === "o")) { e.preventDefault(); newChat(); return; }
  if (mod && !e.shiftKey && (e.key === "k" || e.key === "K")) { e.preventDefault(); S.search = !S.search; emit(); return; }
  if (mod && e.key === ",") { e.preventDefault(); if (S.settings) S.settings = null; else openSettings(); emit(); return; }
  if (mod && e.shiftKey && (e.key === "S" || e.key === "s") && !isPhone()) { e.preventDefault(); setSide(!S.sideOpen); return; }
  if (e.key === "Tab" && S.drawer) { const d = document.querySelector(".side--drawer"); if (d) trapTab(e, d); return; }
  if (e.key !== "Escape" || e.defaultPrevented) return;
  // (menus, popovers and dialogs with the keyboard inside them close themselves first; this is Escape anywhere else)
  if (S.dialog) { closeDialog(); return; }
  if (S.search) { S.search = false; emit(); return; }
  if (S.settings) { S.settings = null; emit(); return; }
  if (S.drawer) { S.drawer = false; emit(); return; }
  if (S.editIndex != null) { cancelEdit(); return; }
  if (S.busy && S.busy.chat === S.current && S.view === "chat") stopAnswer();
});

// a phone turned into a tablet (or a window resized past the breakpoint) gets the other layout
let wasPhone = isPhone();
addEventListener("resize", () => { if (isPhone() !== wasPhone) { wasPhone = isPhone(); S.drawer = false; S.savedSheet = false; emit(); } });

// the address: #monitor, #models, #settings, #about
function route() {
  const h = location.hash.slice(1);
  if (h === "monitor" || h === "models") showView(h);
  else if (h === "settings" || h === "about") { S.view = S.view === "monitor" || S.view === "models" ? S.view : "chat"; openSettings(h === "about" ? "about" : "general"); }
  else if (!h && (S.view === "monitor" || S.view === "models")) showView("chat");
}
addEventListener("hashchange", route);

// ------------------------------------------------------------------ start
const startQuestion = new URLSearchParams(location.search).get("q");   // /?q=... starts a chat (a shortcut)
if (startQuestion) history.replaceState(null, "", location.pathname + location.hash);
await initLocale();
onLocaleChange(emit);
S.current = newChatObj();
render(html`<${App}/>`, document.getElementById("app"));
route();
whenHealth(() => updateCtxMeter());
loadChats().then(() => { if (S.view === "chat" && !S.settings) focusInput(); return loadHealth(); }).then(loadMcp).then(() => {
  if (getSessionToken()) refreshUpgradeNotice();
  loadUpdate();                                    // (Settings' dot when a new version is out)
  resumePending(true);
  if (startQuestion) {
    if (S.current.messages.length) openChat(newChatObj());
    S.draft = startQuestion;
    send();
  }
});
poll();
window.maya = {S, chatView};   // for a look from the browser's console
