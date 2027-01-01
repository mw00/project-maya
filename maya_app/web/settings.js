// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useRef, useState } from "./preact.js";
import { clearSessionToken, copyText, establishSession, fmtContext, fmtNumber, fmtTokens, fmtUsd } from "./lib.js";
import { LOCALE_OPTIONS, plural, setLocale, t } from "./i18n.js";
import {
  familyProfile,
  MODEL_FAMILIES,
  setActiveView,
  setMcpEnabled,
  pushToast,
  resetSampling,
  setSampling,
  setScheme,
  setTheme,
  useStore,
} from "./state.js";
import {
  refreshContext,
  refreshHealth,
  refreshMcp,
  refreshPort,
  refreshSavings,
  refreshSharedSettings,
  refreshThinkingBudget,
  refreshUpdateStatus,
  refreshUpgradeNotice,
  refreshUsage,
  resetUsage,
  runUpdateAction,
  saveSavingsPrices,
  updateContext,
  updatePort,
  updateSharedSettings,
  updateThinkingBudget,
} from "./server.js";
import { clearAllBrowserData, resumePendingStreams } from "./chats.js";
import { Badge, Button, Card, Field, Icon, Modal, Switch, ToastStack } from "./ui.js";

function formatMcpServerStatus(status) {
  if (status === "ok" || status === "connected") return t("mcp.connected");
  if (status === "error") return t("mcp.failed");
  if (status === "disabled") return t("mcp.disabled");
  return t("mcp.unavailable");
}

function buildPriceHint(sv, key) {
  const effTable = (sv && (sv.effective_prices || sv.prices)) || {};
  const defTable = (sv && sv.default_prices) || effTable;
  const entry = effTable[key] || effTable.default;
  const defEntry = defTable[key] || defTable.default;
  if (!entry) return t("usage.hint");
  const prov = entry.provider ? t("usage.provider", { provider: entry.provider }) : t("usage.reference");
  const peak = Number(entry.peak_factor || 1) > 1
    ? " (" + t("usage.peak", { factor: entry.peak_factor }) + ")"
    : "";
  const asOf = sv && sv.prices_as_of ? ", " + sv.prices_as_of : "";
  const defNote = defEntry && (
    Number(defEntry.input_per_m) !== Number(entry.input_per_m)
    || Number(defEntry.output_per_m) !== Number(entry.output_per_m)
  )
    ? " [" + t("usage.overrideTag", { input: "$" + defEntry.input_per_m, output: "$" + defEntry.output_per_m }) + "]"
    : " [" + t("usage.defaultTag") + "]";
  return prov + peak + asOf + defNote;
}

const PANELS = [
  ["appearance", "sun"],
  ["sampling", "sliders"],
  ["server", "cpu"],
  ["mcp", "tool"],
  ["usage", "chart"],
  ["api", "code"],
  ["storage", "disk"],
];

export function SettingsView() {
  const s = useStore();
  const [apiKey, setApiKey] = useState("");
  const [ctxDraft, setCtxDraft] = useState("");
  const ctxMin = s.contextInfo?.range?.min || 4096;
  const ctxMax = s.contextInfo?.range?.max || 1048576;
  const [budgetDraft, setBudgetDraft] = useState("");
  const [portDraft, setPortDraft] = useState("");
  const [panel, setPanel] = useState("appearance");
  const initialPriceModel = familyProfile(s.health?.model).id;
  const [usagePeriod, setUsagePeriod] = useState("all");
  const [priceModel, setPriceModel] = useState(initialPriceModel);
  const [priceIn, setPriceIn] = useState("0.06");
  const [priceCached, setPriceCached] = useState("0.003");
  const [priceOut, setPriceOut] = useState("0.36");
  const loadedPricesRef = useRef({ key: initialPriceModel, input_per_m: "0.06", cached_per_m: "0.003", output_per_m: "0.36" });

  const applyModelPrices = (sv, key) => {
    const effTable = (sv && (sv.effective_prices || sv.prices)) || {};
    const entry = effTable[key] || effTable.default;
    if (!entry) return;
    const inStr = String(entry.input_per_m);
    const cachedStr = String(entry.cached_per_m != null ? entry.cached_per_m : 0);
    const outStr = String(entry.output_per_m);
    loadedPricesRef.current = { key, input_per_m: inStr, cached_per_m: cachedStr, output_per_m: outStr };
    setPriceIn(inStr);
    setPriceCached(cachedStr);
    setPriceOut(outStr);
  };

  useEffect(() => {
    refreshContext().then((c) => c && setCtxDraft(String(c.context || c.max_context || "")));
    refreshThinkingBudget().then((b) => setBudgetDraft(b && b.budget != null ? String(b.budget) : ""));
    refreshPort().then((p) => p && setPortDraft(String(p.port || "")));
    refreshSharedSettings();
    refreshMcp();
    refreshUpdateStatus(false);
    refreshSavings().then((sv) => applyModelPrices(sv, initialPriceModel));
    refreshUsage(usagePeriod);
  }, []);

  const priceHint = buildPriceHint(s.savings, priceModel);
  const mcpLoaded = s.mcpStatus === "ready" && s.mcp && typeof s.mcp === "object";
  const servers = mcpLoaded && Array.isArray(s.mcp.servers) ? s.mcp.servers : [];
  const totalTools = mcpLoaded && Number.isInteger(s.mcp.tools) ? s.mcp.tools : 0;
  const origin = window.location.origin;
  const activeModel = (s.health && s.health.model) || "qwen4moe";
  const completionsSnippet = [
    "curl " + origin + "/v1/chat/completions \\",
    '  -H "Content-Type: application/json" \\',
    '  -d \'{"model":"' + activeModel + '","messages":[{"role":"user","content":"Hello"}]}\'',
  ].join("\n");

  const messagesSnippet = [
    "curl " + origin + "/v1/messages \\",
    '  -H "Content-Type: application/json" \\',
    '  -d \'{"model":"' + activeModel + '","max_tokens":256,"messages":[{"role":"user","content":"Hello"}]}\'',
  ].join("\n");

  const saveSharedToggle = async (enabled) => {
    try {
      const defaults = enabled
        ? {
            temperature: Number(s.sampling.temperature),
            top_p: Number(s.sampling.top_p),
            top_k: Math.round(Number(s.sampling.top_k) || 0),
            max_tokens: Math.round(Number(s.sampling.max_tokens) || 4096),
          }
        : null;
      await updateSharedSettings(defaults);
      pushToast("info", enabled ? t("sampling.enabled") : t("sampling.cleared"), "");
    } catch (err) {
      pushToast("error", t("sampling.failed"), err.message);
    }
  };

  const handleLanguageChange = async (ev) => {
    const val = ev.target.value;
    const res = await setLocale(val, { persist: true });
    if (!res.ok && !res.stale) {
      pushToast("warn", t("appearance.unavailable"), "");
    }
  };

  return html`
    <${Modal} open className="settings" title=${t("nav.settings")} onClose=${() => setActiveView(s.view)}>
      <div class="settings__main">
        <nav class="set-nav" aria-label=${t("nav.settings")}>
          ${PANELS.map(([id, icon]) => html`
            <button type="button" class="nav-item" key=${id} aria-current=${id === panel ? "page" : undefined}
              onClick=${() => setPanel(id)}>
              <${Icon} name=${icon} /><span>${t(id + ".title")}</span>
            </button>
          `)}
        </nav>
        <select class="me-select set-picker" aria-label=${t("nav.settings")} value=${panel}
          onChange=${(ev) => setPanel(ev.target.value)}>
          ${PANELS.map(([id]) => html`<option key=${id} value=${id}>${t(id + ".title")}</option>`)}
        </select>
        <div class="set-body" key=${panel}>
          ${panel === "appearance" && html`
            <${Card} title=${t("appearance.title")}>
              <div class="me-settings-fields me-appearance">
                <${Field} label=${t("appearance.theme")}>
                  <div class="me-seg" role="group" aria-label=${t("appearance.theme")}>
                    ${[
                      { id: "dark", key: "appearance.dark" },
                      { id: "light", key: "appearance.light" },
                      { id: "system", key: "common.system" },
                    ].map((mode) => html`
                      <button
                        key=${mode.id}
                        type="button"
                        class="me-seg-btn"
                        aria-pressed=${s.theme === mode.id ? "true" : "false"}
                        onClick=${() => setTheme(mode.id)}
                      >
                        ${t(mode.key)}
                      </button>
                    `)}
                  </div>
                </${Field}>
                <${Field} label=${t("appearance.accent")}>
                  <div class="me-seg" role="group" aria-label=${t("appearance.accentLabel")}>
                    ${[
                      { id: "default", key: "common.default" },
                      { id: "violet", key: "appearance.violet" },
                    ].map((sc) => html`
                      <button
                        key=${sc.id}
                        type="button"
                        class="me-seg-btn"
                        aria-pressed=${s.scheme === sc.id ? "true" : "false"}
                        onClick=${() => setScheme(sc.id)}
                      >
                        ${t(sc.key)}
                      </button>
                    `)}
                  </div>
                </${Field}>
                <${Field} label=${t("nav.language")} className="me-settings-span">
                  <select
                    aria-label=${t("nav.language")}
                    class="me-select"
                    value=${s.localeChoice || "auto"}
                    onChange=${handleLanguageChange}
                  >
                    <option value="auto">${t("appearance.detect")}</option>
                    ${LOCALE_OPTIONS.map((opt) => html`
                      <option key=${opt.tag} value=${opt.tag} lang=${opt.tag}>${opt.label}</option>
                    `)}
                  </select>
                </${Field}>
              </div>
            </${Card}>

            <${Card} title=${t("connection.title")}>
              <${Field} label=${t("connection.key")} hint=${t("connection.hint")}>
                <div class="me-row">
                  <input aria-label=${t("connection.key")}
                    class="me-input me-spacer"
                    type="password"
                    placeholder=${t("connection.bearer")}
                    value=${apiKey}
                    onInput=${(ev) => setApiKey(ev.target.value)}
                  />
                  <${Button}
                    variant="primary"
                    size="sm"
                    onClick=${async () => {
                      try {
                        await establishSession(apiKey.trim(), { explicit: true });
                        setApiKey("");
                        refreshHealth();
                        refreshMcp();
                        refreshUpgradeNotice({ retryOnError: false });
                        const resumed = resumePendingStreams();
                        pushToast(
                          "info",
                          t("connection.success"),
                          resumed > 0 ? plural("connection.resumed", resumed) : ""
                        );
                      } catch (err) {
                        pushToast("error", t("connection.failed"), err.message);
                      }
                    }}
                  >
                    ${t("connection.connect")}
                  </${Button}>
                  <${Button}
                    size="sm"
                    onClick=${() => {
                      clearSessionToken();
                      setApiKey("");
                      pushToast("info", t("connection.disconnected"), "");
                    }}
                  >
                    ${t("connection.disconnect")}
                  </${Button}>
                </div>
              </${Field}>
            </${Card}>
          `}

          ${panel === "sampling" && html`
            <${Card}
              title=${t("sampling.title")}
              subtitle=${t("sampling.hint")}
              actions=${html`
                <${Button} size="sm" onClick=${() => resetSampling(activeModel)}>${t("common.reset")}</${Button}>
              `}
            >
              <div class="me-settings-fields">
                <${Field} label=${t("sampling.temperature")}>
                  <input aria-label=${t("sampling.temperature")}
                  class="me-input"
                    type="number"
                    step="0.05"
                    min="0"
                    max="2"
                    value=${s.sampling.temperature}
                    onInput=${(ev) => setSampling({ temperature: Number(ev.target.value) })}
                  />
                </${Field}>
                <${Field} label=${t("sampling.topP")}>
                  <input aria-label=${t("sampling.topP")}
                  class="me-input"
                    type="number"
                    step="0.05"
                    min="0.05"
                    max="1"
                    value=${s.sampling.top_p}
                    onInput=${(ev) => setSampling({ top_p: Number(ev.target.value) })}
                  />
                </${Field}>
                <${Field} label=${t("sampling.topK")}>
                  <input aria-label=${t("sampling.topK")}
                  class="me-input"
                    type="number"
                    min="0"
                    value=${s.sampling.top_k}
                    onInput=${(ev) => setSampling({ top_k: Number(ev.target.value) })}
                  />
                </${Field}>
                <${Field} label=${t("sampling.max")}>
                  <input aria-label=${t("sampling.max")}
                  class="me-input"
                    type="number"
                    min="1"
                    value=${s.sampling.max_tokens}
                    onInput=${(ev) => setSampling({ max_tokens: Number(ev.target.value) })}
                  />
                </${Field}>
                <${Field} label=${t("sampling.prompt")} className="me-settings-span">
                  <textarea aria-label=${t("sampling.prompt")}
                    class="me-textarea"
                    rows="2"
                    placeholder=${t("sampling.instructions")}
                    value=${s.sampling.system_prompt || ""}
                    onInput=${(ev) => setSampling({ system_prompt: ev.target.value })}
                  ></textarea>
                </${Field}>
                <div class="me-row me-settings-span">
                  <${Switch}
                    checked=${Boolean(s.sharedSettings && s.sharedSettings.shared)}
                    label=${t("sampling.shareLabel")}
                    onChange=${saveSharedToggle}
                  />
                  <span>${t("sampling.share")}</span>
                </div>
              </div>
            </${Card}>
          `}

          ${panel === "server" && html`
            <${Card} title=${t("server.title")} subtitle=${t("server.hint")}>
              <div class="me-settings-fields me-runtime">
                <${Field} label=${t("server.context")} hint=${t("model.maximum", { context: fmtContext(ctxMax) })}>
                  <div class="me-row">
                    <input aria-label=${t("server.context")}
                      class="me-input me-spacer"
                      type="number"
                      min=${ctxMin}
                      max=${ctxMax}
                      value=${ctxDraft}
                      onInput=${(ev) => setCtxDraft(ev.target.value)}
                    />
                    <${Button}
                      size="sm"
                      disabled=${!Number.isInteger(Number(ctxDraft)) || Number(ctxDraft) < ctxMin || Number(ctxDraft) > ctxMax}
                      onClick=${() => updateContext(ctxDraft).then(() => pushToast("info", t("server.contextSaved"), "")).catch((e) => pushToast("error", t("server.contextFail"), e.message))}
                    >
                      ${t("common.apply")}
                    </${Button}>
                  </div>
                  <input class="me-context-range" type="range" aria-label=${t("server.context")}
                    min=${ctxMin} max=${ctxMax} value=${ctxDraft || ctxMin}
                    onInput=${(ev) => setCtxDraft(ev.target.value)}
                  />
                </${Field}>
                <${Field} label=${t("server.budget")}>
                  <div class="me-row">
                    <input aria-label=${t("server.budget")}
                      class="me-input me-spacer"
                      type="number"
                      placeholder=${t("server.unlimited")}
                      value=${budgetDraft}
                      onInput=${(ev) => setBudgetDraft(ev.target.value)}
                    />
                    <${Button}
                      size="sm"
                      onClick=${() => updateThinkingBudget(budgetDraft).then(() => pushToast("info", t("server.budgetSaved"), "")).catch((e) => pushToast("error", t("server.budgetFail"), e.message))}
                    >
                      ${t("common.apply")}
                    </${Button}>
                  </div>
                </${Field}>
                <${Field} label=${t("server.port")}>
                  <div class="me-row">
                    <input aria-label=${t("server.port")}
                      class="me-input me-spacer"
                      type="number"
                      value=${portDraft}
                      onInput=${(ev) => setPortDraft(ev.target.value)}
                    />
                    <${Button}
                      size="sm"
                      onClick=${() => updatePort(portDraft).then((r) => pushToast("info", t("server.portSaved"), r.restart_required ? t("server.restart") : "")).catch((e) => pushToast("error", t("server.portFail"), e.message))}
                    >
                      ${t("common.save")}
                    </${Button}>
                  </div>
                </${Field}>
                <${Field} label=${t("server.updates")} hint=${s.updateInfo && s.updateInfo.supported === false ? t("server.updateCliHint") : ""}>
                  <div class="me-row">
                    <${Badge}>${(s.updateInfo && s.updateInfo.current) || "v2.0.1"}</${Badge}>
                    <${Button}
                      size="sm"
                      disabled=${Boolean(s.updateInfo && s.updateInfo.supported === false)}
                      title=${s.updateInfo && s.updateInfo.supported === false ? t("server.updateCliHint") : ""}
                      onClick=${() => runUpdateAction("check").then(() => pushToast("info", t("server.checked"), "")).catch((e) => pushToast("error", t("server.checkFail"), e.message))}
                    >
                      ${s.updateInfo && s.updateInfo.supported === false ? t("model.cliOnly") : t("common.check")}
                    </${Button}>
                  </div>
                </${Field}>
              </div>
            </${Card}>
          `}

          ${panel === "mcp" && html`
            <${Card} title=${t("mcp.title")}>
              ${s.mcpStatus === "loading" ? html`
                <p class="me-muted">${t("status.loading")}</p>
              ` : !mcpLoaded ? html`
                <div class="me-row">
                  <span class="me-muted">${t("mcp.unavailable")}</span>
                  <div class="me-spacer"></div>
                  <${Button} size="sm" icon="refresh" onClick=${() => refreshMcp()}>${t("common.refresh")}</${Button}>
                </div>
              ` : servers.length === 0 ? html`
                <div class="me-mcp-empty">
                  <p class="me-muted me-mb-10">${t("mcp.noServers")}</p>
                  <p class="me-field-hint">${t("mcp.setup")}</p>
                </div>
              ` : html`
                <div class="me-row me-mb-10">
                  <${Switch}
                    checked=${Boolean(s.mcpEnabled && totalTools > 0)}
                    disabled=${totalTools === 0}
                    label=${t("mcp.label")}
                    onChange=${setMcpEnabled}
                  />
                  <span>${t("mcp.offer")}</span>
                </div>
                <div class="me-field-label me-mb-10"><span>${t("mcp.servers")}</span></div>
                <div class="me-mcp-list">
                  ${servers.map((srv) => {
                    const count = Number.isInteger(srv.tools) ? srv.tools : 0;
                    const detail = srv.status === "error"
                      ? (srv.error_code ? t("common.error", { error: srv.error_code }) : t("mcp.failed"))
                      : (count > 0 ? plural("mcp.tools", count) : t("mcp.none"));
                    const tone = srv.status === "error" ? "danger" : ((srv.status === "ok" || srv.status === "connected") ? "sky" : "default");
                    return html`
                      <div key=${srv.name} class="me-mcp-row">
                        <div>
                          <strong class="me-mono">${srv.name}</strong>
                          ${srv.transport ? html` <span class="me-field-hint">(${srv.transport})</span>` : null}
                          <div class="me-field-hint">${detail}</div>
                        </div>
                        <${Badge} tone=${tone}>${formatMcpServerStatus(srv.status)}</${Badge}>
                      </div>
                    `;
                  })}
                </div>
              `}
            </${Card}>
          `}

          ${panel === "usage" && html`
            <${Card}
              title=${t("usage.title")}
              actions=${html`
                <select
                  class="me-select me-w-auto"
                  aria-label=${t("usage.period")}
                  value=${usagePeriod}
                  onChange=${(ev) => {
                    setUsagePeriod(ev.target.value);
                    refreshUsage(ev.target.value);
                  }}
                >
                  <option value="all">${t("usage.all")}</option>
                  <option value="24h">${t("usage.day")}</option>
                  <option value="7d">${t("usage.week")}</option>
                  <option value="30d">${t("usage.month")}</option>
                </select>
              `}
            >
              <div class="me-row me-mb-12">
                <${Badge} tone="accent">${t("usage.requests", { count: fmtNumber((s.usage && s.usage.requests) || 0) })}</${Badge}>
                <${Badge}>${t("usage.in", { count: fmtTokens((s.usage && s.usage.prompt_tokens) || 0) })}</${Badge}>
                <${Badge}>${t("usage.out", { count: fmtTokens((s.usage && s.usage.completion_tokens) || 0) })}</${Badge}>
                <${Badge} tone="sky">${t("usage.saved", { amount: fmtUsd((s.usage && s.usage.saved_usd) || 0) })}</${Badge}>
              </div>
              <div class="me-settings-fields">
                <${Field} label=${t("usage.model")} hint=${priceHint}>
                  <select
                    aria-label=${t("usage.model")}
                    class="me-select"
                    value=${priceModel}
                    onChange=${(ev) => {
                      const key = ev.target.value;
                      setPriceModel(key);
                      applyModelPrices(s.savings, key);
                    }}
                  >
                    ${Object.values(MODEL_FAMILIES).map((m) => html`<option key=${m.id} value=${m.id}>${m.label}</option>`)}
                  </select>
                </${Field}>
                <${Field} label=${t("usage.input")}>
                  <input aria-label=${t("usage.input")}
                    class="me-input" type="number" step="0.001" min="0" value=${priceIn} onInput=${(ev) => setPriceIn(ev.target.value)} />
                </${Field}>
                <${Field} label=${t("usage.cached")}>
                  <input aria-label=${t("usage.cached")}
                    class="me-input" type="number" step="0.001" min="0" value=${priceCached} onInput=${(ev) => setPriceCached(ev.target.value)} />
                </${Field}>
                <${Field} label=${t("usage.output")}>
                  <input aria-label=${t("usage.output")}
                    class="me-input" type="number" step="0.001" min="0" value=${priceOut} onInput=${(ev) => setPriceOut(ev.target.value)} />
                </${Field}>
              </div>
              <div class="me-row me-mt-12">
                <${Button}
                  variant="primary"
                  size="sm"
                  onClick=${() => {
                    const base = loadedPricesRef.current || {};
                    const delta = {};
                    if (base.key !== priceModel || Number(priceIn) !== Number(base.input_per_m)) {
                      delta.input_per_m = Number(priceIn);
                    }
                    if (base.key !== priceModel || Number(priceCached) !== Number(base.cached_per_m)) {
                      delta.cached_per_m = Number(priceCached);
                    }
                    if (base.key !== priceModel || Number(priceOut) !== Number(base.output_per_m)) {
                      delta.output_per_m = Number(priceOut);
                    }
                    if (Object.keys(delta).length === 0) {
                      pushToast("info", t("usage.noChanges"), "");
                      return;
                    }
                    saveSavingsPrices(priceModel, delta)
                      .then((sv) => {
                        if (sv) applyModelPrices(sv, priceModel);
                        pushToast("info", t("usage.savedPrices"), "");
                      })
                      .catch((e) => pushToast("error", t("usage.priceFail"), e.message));
                  }}
                >
                  ${t("usage.savePrices")}
                </${Button}>
                <${Button} size="sm" onClick=${() => {
                  if (window.confirm(t("usage.confirm"))) {
                    resetUsage(usagePeriod).then(refreshSavings).catch((err) => pushToast("error", t("usage.failed"), err.message));
                  }
                }}>${t("usage.reset")}</${Button}>
              </div>
            </${Card}>
          `}

          ${panel === "api" && html`
            <${Card}
              title=${t("api.title")}
              subtitle=${t("api.subtitle")}
              className="me-settings-span"
            >
              <div class="me-settings-grid">
                <${Field}
                  label=${t("api.completions")}
                  right=${html`<${Button} size="sm" variant="ghost" icon="copy" onClick=${() => copyText(completionsSnippet).then(() => pushToast("info", t("copy.done"), "")).catch(() => pushToast("error", t("copy.failed")))}>${t("copy.button")}</${Button}>`}
                >
                  <pre class="me-snippet">${completionsSnippet}</pre>
                </${Field}>
                <${Field}
                  label=${t("api.messages")}
                  right=${html`<${Button} size="sm" variant="ghost" icon="copy" onClick=${() => copyText(messagesSnippet).then(() => pushToast("info", t("copy.done"), "")).catch(() => pushToast("error", t("copy.failed")))}>${t("copy.button")}</${Button}>`}
                >
                  <pre class="me-snippet">${messagesSnippet}</pre>
                </${Field}>
              </div>
            </${Card}>
          `}

          ${panel === "storage" && html`
            <${Card} title=${t("storage.title")} subtitle=${t("storage.subtitle")} className="me-settings-span">
              <div class="me-row">
                <span class="me-muted">${t("storage.note")}</span>
                <div class="me-spacer"></div>
                <${Button} variant="danger" size="sm" icon="trash" onClick=${() => window.confirm(t("storage.confirm")) && clearAllBrowserData().then(() => window.location.reload())}>
                  ${t("storage.clear")}
                </${Button}>
              </div>
            </${Card}>
          `}
        </div>
      </div>
      <${ToastStack} />
    </${Modal}>
  `;
}
