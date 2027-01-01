// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/settings.js - the Settings dialog, its pages in five groups: General (Appearance; Chat defaults:
// the running model - its context size, also on the Models page's Engine settings, and the port - sampling, thinking,
// shared with other apps; Global instructions), Integrations (Connect your tools: the OpenAI and Anthropic base URLs, the
// model's name, the API key and the examples on one page, as in v1.1.52; MCP tools), Usage (the API prices the sidebar's
// Saved counts with; Token usage: the tokens by day, model and client), Privacy (Data) and About (updates).  A change applies at once; the two that restart the model (the
// context size, the port) ask first.  Each page is inset groups of rows (the grouped look); on a phone the dialog opens
// on the list of pages and a page has a way back to it.
import {uiText} from "./i18n.js";
import {LOCALE_OPTIONS, getLocale, getLocaleChoice, setLocale, t} from "./i18n.js";
import {disconnectSession, establishSession, getSessionToken, hasControl} from "./lib.js";
import {loadHealth, refreshUpgradeNotice, saveSavingsPrices, savingsView} from "./server.js";
import {resumePendingStreams} from "./chats.js";
import {modelName} from "./state.js";
import {html, useEffect, useRef, useState} from "./preact.js";
import {MOD, SUPPORT_URL, api, cfmt, ctxfmt, fmt, gb, isPhone, store} from "./lib.js";
import {DEFAULTS, LEVELS, P, PENALTIES, PRESETS, S, confirmDialog, copyText, emit, presetOf, resetPrefs, savePrefs, schemeChoice, setScheme, setTheme,
        themeChoice, thinkTitles, toast} from "./state.js";
import {usd} from "./sidebar.js";
import {GLM_KV_BYTES, nemochonkLiveKv, QWEN4MOE_KV_BYTES, confirmContext, confirmPort, ctxEstimate, ctxHint, ctxStops, fetchReport, loadCtxInfo, loadMcp, loadPortInfo, loadShared,
        budgetError, loadThinkBudget, nemochonkOnCpu, qwen4moeOnCpu, saveThinkBudget, loadTime, loadUpdate, saveShared, startUpdate, syncShared} from "./server.js";
import {ablateOf, chatInstructions, clearBrowser, estimateTokens, setAblate, updateCtxMeter} from "./chats.js";
import {codeBlock, onCodeClick} from "./md.js";
import {openModelSheet} from "./models.js";
import {CtxSlider, Icon, Kbd, ModelLogo, Seg, Switch, trapTab} from "./ui.js";

const GROUPS = [
  {label: "General", items: [{id: "general", label: "Appearance", icon: "settings"},
                             {id: "chat", label: "Chat defaults", icon: "gauge"},
                             {id: "instr", label: "Global instructions", icon: "edit"}]},
  {label: "Integrations", items: [{id: "connect", label: "Connect your tools", icon: "link"},
                                  {id: "tools", label: "MCP tools", icon: "tool"}]},
  {label: "Usage", items: [{id: "usage", label: "Token usage", icon: "chart", badge: "web.new"},
                           {id: "savings", label: "Usage and savings", icon: "dollar"}]},
  {label: "Privacy", items: [{id: "data", label: "Data and privacy", icon: "disk"}]},
  {label: "About", items: [{id: "about", label: "About and updates", icon: "info"}]},
];
// other names a link or a hash may say: the Model page before the groups (its context size and port are on Chat
// defaults now), and the revamp's API pages (one page again: Connect your tools)
const OLD_IDS = {model: "chat", connection: "connect", openai: "connect", anthropic: "connect"};


// a page's title and its line under it; an inset group of rows (an optional caption above it, a note under it)
const Head = ({title, intro, children}) => html`<div class="set-head"><div class="set-head__text"><h3>${title}</h3>
  ${intro ? html`<p class="set-intro">${intro}</p>` : null}</div>${children}</div>`;
const Group = ({cap, note, children, cls = ""}) => html`<section class="set-sec">${cap ? html`<span class="set-cap">${cap}</span>` : null}
  <div class=${`set-group ${cls}`}>${children}</div>${note ? html`<p class="set-foot-note">${note}</p>` : null}</section>`;

const Row = ({label, sub, children, htmlFor, cls = ""}) => html`<div class=${`set-row ${cls}`}>
  <span class="set-row__text">${htmlFor ? html`<label for=${htmlFor}>${label}</label>` : html`<span class="set-row__label">${label}</span>`}
    ${sub ? html`<span class="set-row__sub">${sub}</span>` : null}</span>
  <span class="set-row__ctl">${children}</span></div>`;

// the engines by their INFO engine_kind
const ENGINES = {"glm-fast": "GLM-5.3-Flash", ds4: "DeepSeek-V4.1", hy4: "Hy4.1-Flash",
                 ik2: "Inkling 2 Mini", qwen4moe: "Qwen4 MoE", nemochonk: "Mistral 5 Nano"};
const DRAFT_SPEC = {mtp: "MTP: the model's draft block proposes the next tokens, the full model checks them",
  lookup: "Prompt lookup: text copied from the chat proposes tokens, the full model checks them",
  "mtp+lookup": "MTP and prompt lookup propose tokens, the full model checks them"};
const QWEN4MOE_SPEC = {"mtp+lookup": DRAFT_SPEC["mtp+lookup"].replace("draft block", "MTP layer"),
                       mtp: DRAFT_SPEC.mtp.replace("draft block", "MTP layer"), lookup: DRAFT_SPEC.lookup,
                       off: "off (the config's --drafting off, or faster without it on this PC, or no MTP layer in this model file)",
                       none: "off (the config's --drafting off, or faster without it on this PC, or no MTP layer in this model file)",
                       cpu: "off: the CPU backend drafts nothing yet"};

// ------------------------------------------------------------------ General
function General() {
  const keys = [["Send", "Enter"], ["New line", "Shift Enter"], ["New chat", `${MOD} Shift O`], ["Search chats", `${MOD} K`],
                ["Stop the answer", "Esc"], ["Settings", `${MOD} ,`], ["Show or hide the sidebar", `${MOD} Shift S`]];
  return html`<${Head} title=${uiText("Appearance")}/>
    <${Group}>
    <${Row} label=${t("nav.language")} htmlFor="set-language">
      <select class="input" id="set-language" value=${getLocaleChoice()} onChange=${(e) => setLocale(e.target.value)}>
        <option value="auto">${t("appearance.detect")}</option>
        ${LOCALE_OPTIONS.map(({tag, label}) => html`<option value=${tag}>${label}</option>`)}
      </select><//>
    <${Row} label=${uiText("Theme")} sub=${uiText("System follows your computer's light or dark setting.")}>
      <${Seg} label=${uiText("Theme")} value=${themeChoice()} onChange=${setTheme}
        options=${[{id: "system", label: "System"}, {id: "dark", label: "Dark"}, {id: "light", label: "Light"}]}/><//>
    <${Row} label=${uiText("Colours")} sub=${uiText("Default: neutral greys with violet as the accent. Violet: violet-tinted surfaces and a soft glow.")}>
      <${Seg} label=${uiText("Colours")} value=${schemeChoice()} onChange=${setScheme}
        options=${[{id: "default", label: "Default"}, {id: "violet", label: "Violet"}]}/><//>
    <${Row} label=${uiText("Show thinking as it's written")} sub=${uiText("It folds away into “Thought for …” once the answer starts.")}>
      <${Switch} label=${uiText("Show thinking as it's written")} on=${P.show} onChange=${(v) => savePrefs({show: v})}/><//><//>
    ${isPhone() ? null   /* (a phone: Enter is a new line and there are no shortcuts to list) */
      : html`<${Group} cap=${uiText("Keyboard shortcuts")} cls="set-group--keys">
      ${keys.map(([w, k]) => html`<span class="keys__row"><span>${uiText(w)}</span><${Kbd} k=${k}/></span>`)}<//>`}`;
}

// ------------------------------------------------------------------ the running model and its context size (Chat defaults)
function ModelCtx() {
  const c = S.ctxInfo, stops = ctxStops(), h = S.health, eng = (S.metrics && S.metrics.engine) || {};
  const [ctx, setCtx] = useState(null);
  const v = ctx != null && stops[ctx] ? stops[ctx] : c && c.context;
  const changed = c && v !== c.context && !S.reload;
  const e = c ? ctxEstimate(v) : null;
  // (the same line as the Models page's slider: the engine's measurement; GLM's streamed cache: 12 KB a token in RAM)
  const glmWin = eng.engine_kind === "glm-fast" && c && +c.kv_resident > 0 ? +c.kv_resident : 0;
  // (qwen4moe / nemochonk on the CPU: their whole cache in RAM, FP32 bytes a token)
  const cpuKv = qwen4moeOnCpu(eng) ? QWEN4MOE_KV_BYTES.cpu : nemochonkOnCpu(eng) ? nemochonkLiveKv(eng, v) : 0;
  const est = S.reload ? `Reloading with a ${ctxfmt(S.reload.to)} context…`
    : ctxHint(v, {live: true, now: c && c.context, win: glmWin, whole: true, ram: glmWin ? GLM_KV_BYTES : 0,
                  host: cpuKv});
  const warns = [];
  if (c && changed) {
    const tested = c.tested || 1048576;   // (the largest context run end to end on this engine)
    if (v > tested) warns.push(`Beyond ${ctxfmt(tested)} is untested on this engine.`);
    if (e && e.vram && e.gb > e.vram * 0.6) warns.push("That leaves little GPU memory for experts: answers get much slower, and it may not start (the current size then comes back).");
    // (8 GB kept for the system: the pinned cache comes out of the RAM the experts not in VRAM use)
    if (e && e.ram && e.free != null && e.delta > e.free - 8) warns.push("That takes more RAM than is free now: fewer experts stay in RAM (answers slower), and it may not start (the current size then comes back).");
    // (CPU backend: its cache comes out of the RAM the model file is read through - 8 GB kept for the system)
    const hw = (S.metrics && S.metrics.hardware) || {}, more = cpuKv ? (cpuKv * (v - c.context)) / 2 ** 30 : 0;
    if (more > 0 && hw.ram_total && hw.ram_used != null && more > (hw.ram_total - hw.ram_used) / 2 ** 30 - 8)
      warns.push("That takes more RAM than is free now: less of the model file stays cached (answers slower), and it may not start (the current size then comes back).");
    warns.push(t("web.applyNext"));
  }
  const engine = ENGINES[eng.engine_kind] || eng.engine_kind;
  const reload = async () => {
    const tokens = S.ctx.tokens != null ? S.ctx.tokens : estimateTokens(S.current.messages);
    if (await confirmContext(v, tokens)) setCtx(null);
  };
  return html`<${Group} cap=${t("web.runningModel")}>
    <div class="model-card"><${ModelLogo} model=${h.model} size=${36}/>
      <span><b>${modelName(h.model)}</b><span>${[h.model, engine, h.version ? `MayaEngine v${h.version}` : ""].filter(Boolean).join(" · ")}</span></span></div>
    ${c ? html`<div class="set-block">
      ${c.saved_context && c.saved_context !== c.context ? html`<span class="set-row__sub">${t("web.nextStart")} · ${ctxfmt(c.saved_context)}</span>` : null}
      <${CtxSlider} id="set-ctx" value=${v} now=${c.context} stops=${stops} disabled=${!!S.reload} hint=${est}
        onChange=${(n) => setCtx(stops.indexOf(n))}/>
      ${changed ? html`<div class="callout callout--warn"><span>${warns.join(" ")}</span>
        <button type="button" class="btn btn--primary btn--sm" onClick=${reload}>${t("web.saveNamed", {value: ctxfmt(v)})}</button></div>` : null}
    </div>` : html`<p class="set-note">This server does not say its context range, so it can't be changed from here.</p>`}
    ${c ? html`<${Row} label=${uiText("Engine settings")} sub=${t("web.contextHint")}>
      <button type="button" class="btn btn--ghost btn--sm" onClick=${() => { S.settings = null; openModelSheet("engine"); }}>
        ${uiText("Models")}<${Icon} name="chevron-right" sm/></button><//>` : null}
    <${Port}/><//>`;
}

// ------------------------------------------------------------------ the port (with the running model): a restart
function Port() {
  const [port, setPort] = useState("");
  useEffect(() => { if (S.portInfo) setPort(String(S.portInfo.saved_port)); }, [S.portInfo?.saved_port]);
  const pi = S.portInfo, pv = /^\d+$/.test(port.trim()) ? +port.trim() : null;
  const portChanged = pi && pv != null && pv !== pi.saved_port;
  return html`${pi && pi.port && pi.saved_port ? html`
      <${Row} label=${uiText("Port")} htmlFor="set-port" sub=${t("web.portHint")}>
        <input id="set-port" class="input input--num" inputmode="numeric" value=${port} onInput=${(ev) => setPort(ev.target.value)}/><//>
      ${portChanged ? html`<div class="callout callout--warn">
        <span>${pv < 1024 || pv > 65535 ? t("web.validPort")
          : pi.restarts ? `Maya starts again on port ${pv} (${loadTime()}). Apps that use the API need the new address too.`
                        : t("web.nextPort", {port: pi.port})}</span>
        ${pv >= 1024 && pv <= 65535 ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${() => confirmPort(pv)}>${t("web.saveNamed", {value: pv})}</button>` : null}
      </div>` : null}` : null}`;
}

// ------------------------------------------------------------------ Thinking budget (the model's run config; applies at once)
function ThinkBudget() {
  const tb = S.thinkBudget, [text, setText] = useState("");
  useEffect(() => { if (tb) setText(String(tb.budget ?? 0)); }, [tb && tb.budget]);
  if (!tb || !tb.supported) return null;
  const bad = budgetError(text), changed = text.trim() !== String(tb.budget ?? 0);
  return html`<div class="set-block">
    <label class="field"><span class="field__label">${t("web.budget")}</span>
      <span class="set-row__sub">${t("web.budgetHint")}</span>
      <span class="set-row__ctl"><input id="set-think-budget" class="input input--num" inputmode="numeric" value=${text}
        aria-invalid=${changed && bad ? "true" : "false"} aria-label=${t("web.budget")}
        onInput=${(e) => setText(e.target.value.replace(/\D/g, ""))}
        onKeyDown=${(e) => { if (e.key === "Enter" && changed && !bad) saveThinkBudget(text); }}/>
      ${changed ? html`<button type="button" class="btn btn--primary btn--sm" disabled=${!!bad} onClick=${() => saveThinkBudget(text)}>${uiText("Save")}</button>` : null}</span></label>
    ${changed && bad ? html`<span class="set-row__sub" role="alert">${bad}</span>` : null}</div>`;
}

// ------------------------------------------------------------------ Chat defaults (sampling)
// a change saves at once: a small "Saved" after the title says so, then fades (it keeps its room on the title's line, so
// nothing moves; the status region stays, so a screen reader hears each save)
export const SAVED_MS = 1600;
function useSaved() {
  const [on, setOn] = useState(false), timer = useRef(null);
  useEffect(() => () => clearTimeout(timer.current), []);
  const flash = () => { setOn(true); clearTimeout(timer.current); timer.current = setTimeout(() => setOn(false), SAVED_MS); };
  return [on, flash];
}
const Saved = ({on}) => html`<span class=${`set-saved${on ? " is-on" : ""}`}>
  <span class="set-saved__mark" aria-hidden="true"><${Icon} name="check" sm/>${t("web.savedSetting")}</span>
  <span class="set-saved__say" role="status" aria-live="polite">${on ? t("web.savedSetting") : ""}</span></span>`;
function ChatDefaults() {
  const temperature = +P.temperature, greedy = temperature === 0, preset = presetOf(P);
  const titles = thinkTitles();
  const [saved, flashSaved] = useSaved();
  const set = (patch) => { savePrefs(patch); syncShared(); flashSaved(); };
  // the running model's recommended values (its run config: the model card's) say so
  const isDefault = (k) => !greedy && Math.abs(+P[k] - (+DEFAULTS[k] || 0)) < 1e-9;
  const sliders = [
    {k: "temperature", label: "Temperature", hint: "0 always picks the likeliest word", min: 0, max: 1.5, step: 0.05,
     shown: greedy ? "0 · " + t("web.exact") : temperature.toFixed(2)},
    {k: "top_p", label: "Top-p", hint: "keeps the likeliest words", min: 0.05, max: 1, step: 0.05, shown: (+P.top_p).toFixed(2), off: greedy},
    {k: "top_k", label: "Top-k", hint: "0 is off", min: 0, max: 64, step: 1, shown: +P.top_k > 0 ? String(P.top_k) : uiText("Off"), off: greedy},
    {k: "min_p", label: "Min-p", hint: "drops far less likely words", min: 0, max: 0.5, step: 0.01,
     shown: +P.min_p > 0 ? (+P.min_p).toFixed(2) : uiText("Off"), off: greedy},
  ];
  const share = async (on) => {
    try {
      await saveShared(on);
      toast("success", on ? "Shared with other apps" : "Not shared any more",
            on ? "API clients use these settings from their next request." : "Other apps use their own settings again.");
    } catch (e) { toast("error", "Not saved for other apps", e.message, 6000); }
  };
  return html`<${Head} title=${html`${uiText("Chat defaults")}<${Saved} on=${saved}/>`}
      intro=${t("web.chatIntro", {model: modelName(S.health.model)})}>
      <//>
    <${ModelCtx}/>
    <${Group} cap=${uiText("Sampling")}>
    <${Row} label=${uiText("Presets")}><${Seg} label=${uiText("Presets")} value=${preset} onChange=${(id) => set(PRESETS[id])}
      options=${[{id: "precise", label: "Precise", title: t("web.presetHint")},
                 {id: "balanced", label: "Balanced", title: `${uiText("Temperature")} 0.6, top-p 0.95, top-k 20`},
                 {id: "creative", label: "Creative", title: `${uiText("Temperature")} 1.0, top-p 0.95, min-p 0.05`}]}/><//>
    <${Row} label=${uiText("Thinking")} sub=${t("web.thinkingHint")}>
      <${Seg} label=${uiText("Thinking")} value=${P.thinking} cls=${LEVELS.length > 4 ? "seg--many" : ""} onChange=${(id) => {
        set({thinking: id});
        if (S.current && !S.current.messages.length) S.current.thinking = id;   // (the new chat on screen starts there too)
      }}
        options=${LEVELS.map((l) => ({id: l.id, label: l.name, title: titles[l.id]}))}/><//>
    ${sliders.map((r) => html`<div class="set-slider">
      <label for=${`set-${r.k}`}><span>${uiText(r.label)}</span><span class="set-row__sub">${uiText(r.hint)}${isDefault(r.k) ? " · " + t("web.modelDefault") : ""}</span></label>
      <input id=${`set-${r.k}`} type="range" class="range" min=${r.min} max=${r.max} step=${r.step} value=${P[r.k]} disabled=${r.off}
        onInput=${(e) => set({[r.k]: +e.target.value})}/>
      <b class="num">${r.shown}</b></div>`)}<//>
    <${Group} cap=${t("web.length")}>
    <div class="set-pair">
      <label class="field"><span class="field__label">${uiText("Max tokens")}</span>
        <input class="input" inputmode="numeric" placeholder=${t("web.untilDone")} value=${P.max}
          onInput=${(e) => set({max: e.target.value.replace(/\D/g, "")})}/></label>
      <label class="field"><span class="field__label">${t("web.seed")}</span>
        <input class="input" inputmode="numeric" placeholder=${t("web.random")} value=${P.seed}
          onInput=${(e) => set({seed: e.target.value.replace(/\D/g, "")})}/></label>
    </div>
    <${ThinkBudget}/>
    ${(S.health.ablate || {}).available && html`<${Row} label=${t("engine.ablateChat")}
        sub=${t("engine.ablateHint")}>
      <${Switch} label=${t("engine.ablateChat")} on=${ablateOf() === true} onChange=${setAblate}/><//>`}
    <div class="set-block set-block--pens"><span class="set-row__sub">${t("web.penalties")}</span>
    <div class="set-pair set-pair--3">
      ${[["repetition_penalty", "Repetition", "1.0 off, e.g. 1.1"], ["frequency_penalty", "Frequency", "0 off, e.g. 0.3"],
         ["presence_penalty", "Presence", "0 off, e.g. 0.3"]].map(([k, label, ph]) => html`<label class="field"><span class="field__label">${uiText(label)}</span>
        <input class="input" inputmode="decimal" placeholder=${ph.split(" ")[0]} value=${P[k]} aria-label=${uiText(label)}
          onInput=${(e) => set({[k]: e.target.value.replace(/[^\d.]/g, "")})}/></label>`)}
    </div></div><//>
    <${Group} cap=${uiText("Other apps")}>
    <${Row} label=${t("web.share")} sub=${t("web.shareHint")}>
      <${Switch} label=${t("web.share")} on=${S.shared.on} onChange=${share}/><//><//>
    <div class="set-foot"><button type="button" class="btn btn--secondary btn--sm" onClick=${() => {
      resetPrefs(["thinking", "temperature", "top_p", "top_k", "min_p", "max", "seed", ...PENALTIES]);   // (the model's own again)
      syncShared();
      toast("success", "Back to the defaults", "The model's recommended settings.");
    }}>${t("web.restore")}</button></div>`;
}

// ------------------------------------------------------------------ Instructions
function Instructions() {
  const c = S.current;
  return html`<${Head} title=${uiText("Global instructions")} intro="Every new chat starts with these: the model reads them before your first message. A chat can change its own from its ⋯ menu."/>
    <section class="set-sec"><label for="set-instr" class="set-cap">${uiText("For new chats")}</label>
    <textarea id="set-instr" class="input input--area" rows="8" placeholder="e.g. Answer briefly. Write code in TypeScript."
      value=${P.sys_default ? P.system : ""} onInput=${(e) => {
        savePrefs({system: e.target.value, sys_default: true});
        if (S.current && !S.current.messages.length) { S.current.system = e.target.value; updateCtxMeter(); }   // (the new chat on screen)
      }}></textarea></section>
    ${c && c.messages.length ? html`<${Group}><div class="set-row">
      <span class="set-row__text"><span class="set-row__label">This chat</span>
        <span class="set-row__sub">${c.system && c.system.trim() ? `“${c.system.trim().slice(0, 90)}${c.system.trim().length > 90 ? "…" : ""}”` : "No instructions of its own."}</span></span>
      <span class="set-row__ctl"><button type="button" class="btn btn--secondary btn--sm" onClick=${() => chatInstructions(c)}>${uiText("Edit")}</button></span></div><//>` : null}`;
}

// ------------------------------------------------------------------ Tools (MCP)
const MCP_STATE = {ready: ["ok", "Connected"], starting: ["info", "Starting"], failed: ["danger", "Failed"],
                   stopped: ["warn", "Stopped"], idle: ["muted", "Waiting"]};
function Tools() {
  const servers = S.mcp.servers || [];
  const ready = servers.filter((s) => s.status === "ready" || s.status === "stopped");
  return html`<${Head} title=${uiText("MCP tools")} intro=${uiText("Local tool servers the model may call in this page's chat.")}/>
    <${Group}>
    <${Row} label=${uiText("Let the model use MCP tools")} sub="They run on this machine with your rights, when the model decides to call them. Only this page's chat uses them.">
      <${Switch} label=${uiText("Let the model use MCP tools")} on=${P.mcp !== false} onChange=${(v) => savePrefs({mcp: v})}/><//><//>
    ${servers.length ? html`<${Group} cap=${`Servers in the run config · ${fmt(S.mcp.tools)} tools · ${ready.length} of ${servers.length} connected`}>
      ${servers.map((s) => {
        const [tone, label] = MCP_STATE[s.status] || ["muted", s.status];
        const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
        return html`<div class="mcp">
          <div class="mcp__head"><span class=${`badge badge--${tone}`}><i class="badge__dot"></i>${label}</span>
            <b>${s.name}</b><span class="muted">${s.transport} · ${fmt(Array.isArray(s.tools) ? s.tools.length : s.tools)} tools${info}</span></div>
          ${s.error ? html`<div class="msg-error">${s.error}</div>` : null}
          ${Array.isArray(s.tools) && s.tools.length ? html`<div class="mcp__tools">${s.tools.map((t) => html`<span class="tag" title=${t.description || ""}>${t.tool}</span>`)}</div>` : null}
        </div>`;
      })}<//>`
    : html`<p class="set-note">No MCP servers are set up. Add them to the run config (“mcpServers”)
        or start Maya with --mcp-config, and their tools appear here.</p>`}`;
}

// ------------------------------------------------------------------ Connect your tools (as in v1.1.52: both APIs' base URLs,
// the model's name and the API key on one page, then the examples)
function Connect() {
  const base = location.origin, model = S.health.model, key = !!S.health.api_key;
  const [tab, setTab] = useState("openai");
  const [apikey, setKey] = useState("");
  const showStaticKey = !(S.authConfig && S.authConfig.static_key === false);
  const oidc = S.authConfig && S.authConfig.oidc;
  const auth = key ? "<your API key>" : "maya";
  // The source wording guard reserves the literal name. Keep the installed CLI spelling in the example.
  const anthropicCli = "Clau\u0064e";
  const examples = {
    coding: [`${anthropicCli} Code`, `ANTHROPIC_BASE_URL=${base} ANTHROPIC_AUTH_TOKEN=${key ? '"<your API key>"' : auth} ${anthropicCli.toLowerCase()}`],
    anthropic: ["Anthropic SDK", `ANTHROPIC_BASE_URL=${base} ANTHROPIC_AUTH_TOKEN=${auth}`],
    openai: ["OpenAI apps and SDKs", `OPENAI_BASE_URL=${base}/v1\nOPENAI_API_KEY=${key ? "<your API key>" : "any-text"}\nmodel: ${model}`],
    curl: ["A first request", `curl ${base}/v1/chat/completions -H "Content-Type: application/json" ${key ? '-H "Authorization: Bearer <your API key>" ' : ""}\\\n  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello!"}]}'`],
  };
  const addrs = [["OpenAI base URL", `${base}/v1`], ["Anthropic base URL", base], ["Model name", model]];
  return html`<${Head} title=${uiText("Connect your tools")} intro="Any OpenAI- or Anthropic-compatible app or coding agent works with these."/>
    <${Group} cls="set-group--connect">
    ${addrs.map(([k, v]) => html`<div class="addr"><span>${k}</span><code>${v}</code>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${`Copy the ${k}`} title=${uiText("Copy")} onClick=${() => copyText(v)}><${Icon} name="copy" sm/></button></div>`)}
    ${oidc ? html`
      <${Row} label=${oidc.provider || "SSO"}>
        <button type="button" class="btn btn--primary btn--sm" onClick=${() => {
          const ret = window.location.pathname + window.location.search;
          window.location.href = "auth/oidc/login?return=" + encodeURIComponent(ret || "/");
        }}>${t("connection.sso", { provider: oidc.provider || "SSO" })}</button>
      <//>` : null}
    ${showStaticKey ? html`
      <${Row} label=${t("connection.key")} htmlFor="set-key" sub=${t("connection.hint")}>
        <form class="set-auth" onSubmit=${async (e) => {
          e.preventDefault();
          try {
            await establishSession(apikey, {explicit: true});
            setKey("");
            S.authRequired = false;
            S.authError = "";
            emit();
            S.health.api_key = !!apikey;
            await loadHealth();
            refreshUpgradeNotice();
            if (hasControl()) loadMcp();
            resumePendingStreams();
            toast("success", t("connection.success"));
          } catch (err) { toast("error", t("connection.failed"), err.message); }
        }}>
          <input id="set-key" class="input input--key" type="password" autocomplete="off" value=${apikey}
            onInput=${(e) => setKey(e.target.value)}/>
          <button type="submit" class="btn btn--primary btn--sm">${t("connection.connect")}</button>
          ${getSessionToken() ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${async () => {
            await disconnectSession();
            setKey("");
            S.metrics = S.ctxInfo = S.portInfo = S.thinkBudget = null;
            S.mcp = {servers: [], tools: 0};
            S.conn = "key";
            toast("info", t("connection.disconnected"));
          }}>${t("connection.disconnect")}</button>` : null}
        </form><//><//>
    ` : html`
      <${Row} label=${t("connection.title")} sub=${t("connection.hint")}>
        ${getSessionToken() ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${async () => {
          await disconnectSession();
          setKey("");
          S.metrics = S.ctxInfo = S.portInfo = S.thinkBudget = null;
          S.mcp = {servers: [], tools: 0};
          S.conn = "key";
          toast("info", t("connection.disconnected"));
        }}>${t("connection.disconnect")}</button>` : null}
      <//>
    `}
    <${Group}><div class="set-block">
      <div class="tabs" role="tablist" aria-label="Examples">${Object.entries(examples).map(([id, [label]]) => html`
        <button type="button" role="tab" aria-selected=${String(tab === id)} class="tabs__tab" onClick=${() => setTab(id)}>${label}</button>`)}</div>
      <div onClick=${onCodeClick} dangerouslySetInnerHTML=${{__html: codeBlock("bash", examples[tab][1])}}></div>
    </div><//>`;
}


// ------------------------------------------------------------------ Data
function Data() {
  const n = S.chats.length;
  return html`<${Head} title=${uiText("Data and privacy")} intro=${`Chats, images and attached files are kept in this browser only (${fmt(n)} chat${n === 1 ? "" : "s"} now). The server keeps none of them. Model files are managed on Models.`}/>
    <${Group}>
    <${Row} label=${uiText("Clear chats and settings")} sub="Every chat and folder and these settings in this browser. The model, its files and the server's own settings are not touched.">
      <button type="button" class="btn btn--danger" onClick=${clearBrowser}>Clear</button><//><//>
    <p class="set-foot-note">The server counts tokens by day, model and source for up to 5,000 recent requests. Token usage keeps no prompts, keys or addresses. Start over clears the counts.</p>`;
}

// ------------------------------------------------------------------ Savings: the API prices the sidebar's Saved counts with
// (serve/savings.py: built-in prices per model, or the ones set here; the file keeps tokens, so a change counts every total
// again)
const PRICE_FIELDS = [["input", "Input"], ["cached", "Cached input"], ["output", "Output"]];
const priceShow = (k, v) => (v == null ? "" : k !== "peak" && Number.isInteger(Math.round(v * 1e6) / 1e4) ? v.toFixed(2) : String(v));   // ($0.50)
const priceText = (x) => Object.fromEntries(["input", "cached", "output", "peak"].map((k) => [k, priceShow(k, x[k])]));
const priceNum = (v) => (/^\s*(\d+\.?\d*|\.\d+)\s*$/.test(v) ? Number(v) : NaN);
function PriceCard({p, onSaved}) {
  const [d, setD] = useState(priceText(p));
  useEffect(() => setD(priceText(p)), [JSON.stringify(p)]);
  const loadedPricesRef = useRef(p);
  useEffect(() => { loadedPricesRef.current = p; }, [p]);
  const def = p.default, peak = p.model === "ds4";
  const keys = PRICE_FIELDS.map(([k]) => k).concat(peak ? ["peak"] : []);
  const bad = keys.filter((k) => Number.isNaN(priceNum(d[k])) || (k === "peak" && (priceNum(d[k]) < 1 || priceNum(d[k]) > 10)));
  const now = priceText(p), dirty = keys.some((k) => d[k].trim() !== now[k]);
  const save = async (price) => {
    try {
      const priceModel = p.model, delta = {};
      for (const key of keys) {
        const value = (price || def)[key];
        if (value !== loadedPricesRef.current[key]) delta[key === "peak" ? "peak_factor" : key + "_per_m"] = value;
      }
      onSaved(await saveSavingsPrices(priceModel, delta));
      toast("success", "Prices saved", `${modelName(p.model)}: future requests use these prices.`);
    } catch (e) { toast("error", "Not saved", e.message, 6000); }
  };
  const id = `price-${p.model.replace(/[^a-z0-9]/gi, "-")}`;
  return html`<section class="price" aria-label=${`${modelName(p.model)}'s prices`}>
    <div class="price__head"><${ModelLogo} model=${p.model} size=${32}/>
      <span><b>${modelName(p.model)}</b><span>${p.custom ? "Your prices" + (def ? ` (built in: ${def.api}'s)` : "")
        : def ? `${def.api}'s prices, built in` : "No API price yet: give it one to count what it saves"}</span></span>
      ${p.running ? html`<span class="pill pill--accent">Running</span>` : null}</div>
    <div class="price__grid">
      ${PRICE_FIELDS.map(([k, label]) => html`<label class="field" for=${`${id}-${k}`}><span class="field__label">${uiText(label)}</span>
        <span class="price__in"><span aria-hidden="true">$</span><input id=${`${id}-${k}`} class=${`input input--num${bad.includes(k) && d[k] !== "" ? " is-bad" : ""}`}
          inputmode="decimal" value=${d[k]} placeholder=${def ? priceShow(k, def[k]) : "0.00"} onInput=${(e) => setD({...d, [k]: e.target.value})}/></span></label>`)}
      ${peak ? html`<label class="field" for=${`${id}-peak`}><span class="field__label">Peak hours</span>
        <span class="price__in"><span aria-hidden="true">×</span><input id=${`${id}-peak`} class=${`input input--num${bad.includes("peak") && d.peak !== "" ? " is-bad" : ""}`}
          inputmode="decimal" value=${d.peak} placeholder=${String(def.peak)} onInput=${(e) => setD({...d, peak: e.target.value})}/></span></label>` : null}
    </div>
    <div class="price__foot">
      <span>Dollars per 1M tokens${peak ? ". DeepSeek's peak hours, weekdays 01-04 and 06-10 UTC, cost this many times as much" : ""}.</span>
      ${p.custom && def ? html`<button type="button" class="btn btn--ghost btn--sm" onClick=${() => save(null)}>Use the built-in prices</button>` : null}
      ${dirty ? html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => setD(now)}>${uiText("Cancel")}</button>` : null}
      <button type="button" class="btn btn--primary btn--sm" disabled=${!dirty || bad.length > 0}
        onClick=${() => save(Object.fromEntries(keys.map((k) => [k, priceNum(d[k])])))}>${uiText("Save")}</button>
    </div>
  </section>`;
}
function Savings() {
  const [r, setR] = useState(null), [err, setErr] = useState("");
  useEffect(() => { api("api/savings").then(savingsView).then(setR).catch((e) => setErr(e.message)); }, []);
  const reset = async () => {
    if (!await confirmDialog("Start over from $0?", "<p>Every model's count of tokens and what they would have cost goes back to zero. The prices stay. This cannot be undone.</p>", "Start over", true)) return;
    try { await api("api/savings/reset", {method: "POST"}); setR(savingsView(await api("api/savings"))); toast("success", "Started over", "Maya counts from $0 again."); }
    catch (e) { toast("error", "Not reset", e.message, 6000); }
  };
  const since = r && r.since ? new Date(r.since * 1000).toLocaleDateString([], {month: "short", day: "numeric"}) : "";
  return html`<${Head} title=${uiText("Usage and savings")} intro="The sidebar's Saved line: what each model's own API would have charged for the same tokens. Change a price when the API's changes, or give one to a model without it. New prices apply to future requests."/>
    ${err ? html`<p class="set-note">${err}</p>` : !r ? html`<p class="set-note">Reading the prices…</p>`
      : !(r.price_list || []).length ? html`<p class="set-note">Nothing is counted on this server: it runs without a model config.</p>`
      : html`<div class="prices">${r.price_list.map((p) => html`<${PriceCard} key=${p.model} p=${p} onSaved=${setR}/>`)}</div>
        <${Group}><${Row} label="Start over from $0" sub=${`Every model's count of tokens: ${usd(r.usd)} saved${since ? ` since ${since}` : ""}. The prices stay.`}>
          <button type="button" class="btn btn--danger" onClick=${reset}>${uiText("Start over")}</button><//><//>`}`;
}

// ------------------------------------------------------------------ Token usage: every token Maya read and wrote
// (serve/savings.py keeps it by local date in token-savings.json: the web page's chats per model, API clients per client
// name; GET /api/usage?period=..., POST /api/usage/reset)
const PERIODS = [{id: "today", label: "Today"}, {id: "7", label: "7 days"}, {id: "30", label: "30 days"}, {id: "all", label: "All"}];
const SOURCES = [["web", "Web chats"], ["api", "API clients"]];
const tok = (n) => t("web.tokens", {n: fmt(n)});
const dayOf = (key) => new Date(`${key}T12:00:00`);
function barLabels(chart, today) {
  const n = chart.bars.length;
  return chart.bars.map((b, i) => {
    if (chart.unit === "month") {
      const d = dayOf(`${b.key}-01`);
      return {short: d.toLocaleDateString(getLocale(), {month: "short"}), long: d.toLocaleDateString(getLocale(), {month: "long", year: "numeric"})};
    }
    const d = dayOf(b.key), long = d.toLocaleDateString(getLocale(), {weekday: "short", month: "short", day: "numeric"});
    const short = b.key === today ? uiText("Today") : n <= 7 ? d.toLocaleDateString(getLocale(), {weekday: "short"})
      : (n - 1 - i) % 7 === 0 ? d.toLocaleDateString(getLocale(), {month: "short", day: "numeric"}) : "";
    return {short, long: b.key === today ? `${uiText("Today")}, ${long}` : long};
  });
}
function UsageChart({chart, today}) {
  const top = Math.max(1, ...chart.bars.map((b) => b.web + b.api));
  const labels = barLabels(chart, today), many = chart.bars.length > 7;
  return html`<section class="set-sec" aria-labelledby="use-chart-cap">
    <div class="use-card">
      <div class="use-card__head"><h4 id="use-chart-cap">${t(chart.unit === "month" ? "web.byMonth" : "web.byDay")}</h4>
        <span class="use-legend">${SOURCES.map(([k, l]) => html`<span><i class=${`use-key use-key--${k}`} aria-hidden="true"></i>${uiText(l)}</span>`)}</span></div>
      <div class=${`use-bars${many ? " use-bars--many" : ""}${chart.unit === "month" ? " use-bars--months" : ""}`} role="list">
        ${chart.bars.map((b, i) => {
          const tip = `${labels[i].long}: ${uiText("Web chats")} ${tok(b.web)}, ${uiText("API clients")} ${tok(b.api)}`;
          const edge = i < 2 ? " is-start" : i > chart.bars.length - 3 ? " is-end" : "";
          return html`<div class=${`use-bar${edge}`} role="listitem" tabindex="0" aria-label=${tip} style=${`--h:${(b.web + b.api) / top}`}>
            <span class="use-bar__stack" aria-hidden="true">
              ${b.api ? html`<i class="use-bar__api" style=${`height:${(b.api / top) * 100}%`}></i>` : null}
              ${b.web ? html`<i class="use-bar__web" style=${`height:${(b.web / top) * 100}%`}></i>` : null}
              ${!b.web && !b.api ? html`<i class="use-bar__none"></i>` : null}</span>
            <span class="use-bar__label" aria-hidden="true">${labels[i].short}</span>
            <span class="use-tip" aria-hidden="true"><b>${labels[i].long}</b>
              ${SOURCES.map(([k, l]) => html`<span><i class=${`use-key use-key--${k}`}></i>${uiText(l)}<em>${fmt(b[k])}</em></span>`)}</span>
          </div>`;
        })}</div>
      <p class="use-unit">${t("web.barTitle")}</p>
    </div></section>`;
}
function Usage() {
  const [period, setPeriod] = useState(() => { const p = String(store.get("usagePeriod", "today")); return PERIODS.some((x) => x.id === p) ? p : "today"; });
  const [r, setR] = useState(null), [err, setErr] = useState("");
  const load = (p = period) => api(`api/usage?period=${p}`).then((x) => { setR(x); setErr(""); }).catch((e) => setErr(e.message));
  useEffect(() => { load(period); const t = setInterval(() => load(period), 15000); return () => clearInterval(t); }, [period]);
  const pick = (p) => { setPeriod(p); store.set("usagePeriod", p); };
  const reset = async () => {
    if (!await confirmDialog(t("web.resetAsk", {period: name}), t("web.resetNote"), uiText("Start over"), true)) return;
    try {
      await api(`api/usage/reset?period=${period}`, {method: "POST"});
      await load();
      toast("success", t("web.resetDone"));
    } catch (e) { toast("error", t("usage.failed"), e.message, 6000); }
  };
  const totals = r && r.totals, name = uiText(PERIODS.find((p) => p.id === period).label);
  const since = r && r.since ? new Date(r.since * 1000).toLocaleDateString(getLocale(), {month: "short", day: "numeric", year: "numeric"}) : "";
  const tile = (label, n, note, extra) => html`<div class="use-tile"><span class="use-tile__label">${uiText(label)}</span>
    <span class="use-tile__value" title=${tok(n)}>${cfmt(n)}</span><span class="use-tile__note">${uiText(note)}</span>${extra}</div>`;
  return html`<${Head} title=${uiText("Token usage")} intro=${t("web.usageIntro")}>
      <${Seg} label=${uiText("Period")} options=${PERIODS} value=${period} onChange=${pick} cls="use-period"/><//>
    ${err ? html`<p class="set-note">${err}</p>` : !r ? html`<p class="set-note">${t("web.loadingCounts")}</p>`
      : !totals ? html`<p class="set-note">Nothing is counted on this server: it runs without a model config.</p>`
      : html`<div class="use-tiles" role="group" aria-label=${t("web.summaryFor", {period: name})}>
          ${tile("Read", totals.read, "prompt tokens")}
          ${tile("Written", totals.written, "answer tokens")}
          ${tile("From cache", totals.cached, totals.read ? t("web.cacheShare", {pct: fmt((totals.cached / totals.read) * 100)}) : "prompt tokens reused")}</div>
        ${r.first_day ? html`<${UsageChart} chart=${r.chart} today=${r.today}/>` : null}
        <${Group} cap=${uiText("By model and client")}>
          ${r.rows.length ? html`<table class="use-table" aria-label=${`Tokens by model and client, ${name}`}>
            <thead><tr><th scope="col">${t("web.who")}</th><th scope="col">${uiText("Read")}</th><th scope="col">${uiText("Written")}</th><th scope="col">${uiText("Requests")}</th></tr></thead>
            <tbody>${r.rows.map((x) => html`<tr>
              <th scope="row"><b>${x.source === "web" ? uiText("Web chats") : "API"}</b><span> · ${x.source === "web" ? modelName(x.name) : x.name}</span></th>
              <td title=${tok(x.read)}>${cfmt(x.read)}</td><td title=${tok(x.written)}>${cfmt(x.written)}</td><td>${fmt(x.requests)}</td></tr>`)}</tbody>
          </table>` : html`<p class="use-empty">${t("web.emptyPeriod")}</p>`}<//>
        <${Group}><${Row} label=${t("web.resetSelected")} sub=${t("web.since", {date: since})}>
          <button type="button" class="btn btn--danger" onClick=${reset}>${uiText("Start over")}</button><//><//>`}`;
}

// ------------------------------------------------------------------ About and updates
// supporting Maya (GitHub Sponsors): one warm line on About, never a popup (the sidebar's heart is the other way in).  No
// leading heart icon: the line ends with one
const SupportLine = () => html`<p class="set-support"><span>I build Maya because I believe everyone should have access to great
  local AI. If you enjoy what I'm building, consider${" "}<a class="support-link" href=${SUPPORT_URL} target="_blank" rel="noopener"
  title="Sponsor Maya on GitHub">supporting me</a>. Every little bit helps keep the project alive and growing. ❤️</span></p>`;
function UpdateCard() {
  const u = S.update, w = S.updateWatch;
  if (u?.supported === false) return html`<p class="set-note">${t("web.signedUpdate")} <code>maya update</code>.</p>`;
  if (!w && (!u || !u.enabled)) return null;
  const latest = (u && u.latest) || {}, state = u && u.state;
  const when = u && u.checked ? new Date(u.checked * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "";
  const safeUrl = latest.url && /^https:\/\/github\.com\/[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+\/releases\/tag\/v?\d+\.\d+\.\d+$/i.test(latest.url)
    ? latest.url : null;
  const notes = safeUrl ? html`<a class="btn btn--secondary btn--sm" href=${safeUrl} target="_blank" rel="noopener">What's new</a>` : null;
  const again = (label) => html`<button type="button" class="btn btn--secondary btn--sm" onClick=${() => loadUpdate(true)}>${label}</button>`;
  let tone = "", icon = "info", title, text = "", how = "", acts = null;
  if (w || (state && state.state === "updating")) {
    const to = w ? w.to : state.to;
    tone = "accent"; icon = "download";
    title = `Updating to v${to}…`;
    text = w && w.down ? "Maya is starting again: it compiles what changed in the engine and loads the model (a few minutes; the terminal shows the progress). This page reloads when it is back."
                       : "Maya finishes the answer it is writing, then downloads the update.";
  } else if (state && state.state === "failed") {
    tone = "danger"; icon = "error";
    title = "The update did not happen";
    text = state.error || "";
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>${uiText("Try again")}</button>` : null}`;
  } else if (u.error) {
    icon = "warning";
    title = "Couldn't check for updates";
    text = `${u.error}. MayaEngine v${u.current || "?"} is running.`;
    if (u.by_hand) how = `Update by hand: ${u.by_hand}.`;
    acts = again("Try again");
  } else if (u.newer) {
    tone = "accent"; icon = "download";
    title = `MayaEngine v${latest.version} is out`;
    text = latest.summary || "";
    if (!u.can_update) how = `Update by hand: ${u.by_hand}. This page can't, because ${u.blocker}.`;
    acts = html`${notes}${u.can_update ? html`<button type="button" class="btn btn--primary btn--sm" onClick=${startUpdate}>Update to v${latest.version}</button>` : null}`;
  } else if (u.latest) {
    tone = "ok"; icon = "check";
    title = "Up to date";
    text = `v${u.current} is the latest release. Checked on GitHub${when ? ` at ${when}` : ""}.`;
    acts = again("Check again");
  } else {
    title = "Checking for updates…";
  }
  return html`<div class=${`update${tone ? ` update--${tone}` : ""}`} aria-live="polite"><${Icon} name=${icon}/>
    <span class="update__text"><b>${title}</b>${text ? html`<span>${text}</span>` : null}${how ? html`<span class="update__how">${how}</span>` : null}</span>
    ${acts ? html`<span class="update__acts">${acts}</span>` : null}</div>`;
}
// "Tesla V100 + Tesla V100" (the server's list) -> "2 × Tesla V100"; mixed cards stay listed
function gpuNames(name, count) {
  const parts = String(name).split(" + ");
  if (parts.length > 1) {   // (each model once, with its count: "NVIDIA GeForce RTX 3090 + 8 × NVIDIA GeForce RTX 5060 Ti")
    const n = new Map();
    for (const p of parts) n.set(p, (n.get(p) || 0) + 1);
    return [...n].map(([p, k]) => (k > 1 ? `${k} × ${p}` : p)).join(" + ");
  }
  return count > 1 ? `${count} × ${name}` : name;
}
export function facts() {   // (exported for serve/test_dashboard.py)
  const m = S.metrics || {}, eng = m.engine || {}, hw = m.hardware || {}, st = m.hardware_static || {}, storage = m.storage;
  const ver = eng.maya_version || S.health.version || "v2.0.3";
  const kvPerTok = eng.kv_gb && eng.kv_ctx ? (eng.kv_gb * 1073741824) / eng.kv_ctx : null;
  let kv;
  if (eng.engine_kind === "glm-fast") {
    const k = eng.kv === "int8" ? "8-bit (INT8)" : "16-bit";
    kv = eng.kv_resident   // KV streaming (--kv-resident): the cache's VRAM is its window, not a cost per token
      ? `${k} attention cache, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM`
      : `${k} attention cache, in VRAM${kvPerTok ? ` (about ${fmt(kvPerTok / 1024)} KB a token, ${fmt(eng.kv_gb, 1)} GB at this size)` : ""}`;
  } else if (eng.engine_kind === "ik2") {   // (ik2's INFO: kv=fp8|f16 - the full layers' cache, all in VRAM)
    kv = `${eng.kv === "fp8" ? "8-bit (FP8)" : "16-bit"}, all in VRAM (the layers without a window; the others keep 1,024 positions)`;
  } else if (eng.engine_kind === "qwen4moe") {
    // (qwen4moe's INFO: kv=f16|q8, the format asked - its CPU backend keeps FP32 whatever it says; a kv_type key,
    //  once the engine sends one, names what it keeps)
    const cpu = qwen4moeOnCpu(eng), t = eng.kv_type || (cpu ? "f32" : eng.kv || "auto");
    kv = `${{f32: "32-bit (FP32)", f16: "16-bit (F16)", q8: "8-bit (Q8)"}[t] || t}, ` +
         `${cpu ? `in RAM${eng.kv_type ? "" : ", as the CPU backend keeps it whatever --kv says"}` : "all in VRAM"}` +
         " (10 attention layers; the other 30 keep a fixed-size state)";
  } else if (eng.engine_kind === "nemochonk") {
    const cpu = nemochonkOnCpu(eng), t = eng.kv_type || (cpu ? "f32" : eng.kv || "auto");
    kv = `${{f32: "32-bit (FP32)", f16: "16-bit (F16)", q8: "8-bit (Q8)"}[t] || t}, ` +
         `${cpu ? `in RAM${eng.kv_type ? "" : ", as the CPU backend keeps it whatever --kv says"}` : "all in VRAM"}` +
         " (8 attention layers; the other 40 keep a fixed-size state)";
  } else {
    const k = ({int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit", bf16: "16-bit", f32: "32-bit",
         fp4: "4-bit FP4 as DeepSeek stores it (the recent-token window FP8)"})[eng.kv] || eng.kv;
    // (DeepSeek's engine says a window as long as its context: all of it in VRAM)
    const win = +eng.kv_resident > 0 && +eng.kv_resident < (eng.max_context || Infinity) ? +eng.kv_resident : 0;
    kv = k ? `${k}${win ? `, streamed: ${fmt(win)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null;
  }
  const gpus = hw.gpus || [];
  const link = (g) => `Gen${g.pcie_gen_max || g.pcie_gen || "?"}${g.pcie_width ? ` x${g.pcie_width}` : ""}`;
  const pcie = gpus.length > 1 ? (gpus.every((g) => link(g) === link(gpus[0])) ? `${link(gpus[0])} on all ${gpus.length} GPUs`
                                  : gpus.map((g) => `GPU ${g.index}: ${link(g)}`).join(" · "))
             : (hw.gpu_pcie_gen_max || hw.gpu_pcie_gen) ? `Gen${hw.gpu_pcie_gen_max || hw.gpu_pcie_gen}${hw.gpu_pcie_width ? ` x${hw.gpu_pcie_width}` : ""}` : null;
  return [
    ["Version", ver ? `MayaEngine v${ver.replace(/^v/, "")}${eng.version ? ` · engine ${eng.version}` : ""}` : null],
    ["Model", eng.model || S.health.model],
    ["Engine", eng.engine_kind ? (ENGINES[eng.engine_kind] || eng.engine_kind) : null],
    // Keep these notices identical to each engine's --version output (LICENSES.md).
    ["Licence", eng.engine_kind === "qwen4moe"
                ? "Qwen4 engine by Peasant Smith / MayaEngine - https://github.com/mw00/MayaEngine"
                : eng.engine_kind === "nemochonk"
                ? "Mistral 5 Nano engine by Peasant Smith / MayaEngine - https://github.com/mw00/MayaEngine" : null],
    ["Context", eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    ["Answers at once", eng.engine_kind === "nemochonk" && +eng.parallel > 0 ? fmt(eng.parallel) : null],
    ["Trained for", eng.trained_context ? `up to ${fmt(eng.trained_context)} tokens` : null],
    ["KV cache", kv],
    // (hy4: the experts in VRAM, the others computed on the CPU from RAM - none read from the SSD)
    ["Experts", eng.experts && eng.engine_kind === "hy4"
                ? `${fmt(eng.experts)} routed; ${+eng.vram_slots >= +eng.experts ? "all of them in VRAM"
                    : `${fmt(+eng.vram_slots || 0)} in VRAM, the others computed on the CPU from RAM`}`
                // (qwen4moe on the CPU: every expert computed there, read in place from the model file - the page
                //  cache keeps what the RAM holds)
                : eng.experts && (qwen4moeOnCpu(eng) || nemochonkOnCpu(eng))
                ? `${fmt(eng.experts)} routed; all of them computed on the CPU, read in place from the model file`
                : eng.experts ? `${fmt(eng.experts)} routed; room for ${fmt(eng.expert_slots || 0)} in VRAM` +
                 `${eng.ram_slots ? ` and ${fmt(eng.ram_slots)} in RAM` : ""}` +
                 `${+eng.expert_slots + (+eng.ram_slots || 0) >= +eng.experts ? "" : ", the rest read from the SSD"}` : null],
    ["Speculation", eng.engine_kind === "qwen4moe" ? QWEN4MOE_SPEC[eng.spec === "off" && qwen4moeOnCpu(eng) ? "cpu" : eng.spec] || null
                  : eng.engine_kind === "nemochonk" ? (["none", "off"].includes(eng.spec) ? "off" : QWEN4MOE_SPEC[eng.spec] || null)
                  : eng.engine_kind === "hy4" ? (eng.spec === "dfly2" ? "DFly2" : eng.spec || uiText("Off"))
                  : eng.dspark != null && !(eng.engine_kind === "hy4" && +eng.mtp)
                  ? (+eng.dspark ? "DSpark: its drafter proposes a few tokens at a time, the full model checks them" +
                                  (m.tiers && m.tiers.now && m.tiers.now.drafts != null ? ` (${fmt(100 * m.tiers.now.drafts)}% of them kept in the last answer)` : "")
                                : "off (the config's --dspark, or no DSpark drafter in this pack)")
                  : eng.mtp == null ? null : +eng.mtp ? "MTP: the model's draft block proposes the next token, the full model checks it"
                  : "off (one GPU, or no draft block in this model file)"],
    ["Images", eng.images != null ? (eng.images ? "On" : "Off") : (S.health.images ? "On" : "Off")],
    ["GPU", st.gpu_name ? `${gpuNames(st.gpu_name, gpus.length)}${hw.gpu_mem_total ? ` · ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : t("web.unknownGpu")],
    ["PCIe", pcie],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${t("web.threads", {n: st.threads})}` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
    ["Model folder", storage ? `${storage.path} · ${gb(storage.free, 0)} GB free of ${gb(storage.total, 0)} GB` : null],
  ].filter((r) => r[1] != null && r[1] !== "");
}
function About() {
  const [log, setLog] = useState(null);
  const copy = async () => {
    try { await copyText(await fetchReport(), true); toast("success", t("web.reportDone"), t("web.reportIntro")); }
    catch (e) { toast("error", t("web.reportError"), e.message, 5000); }
  };
  const show = async () => {
    if (log != null) { setLog(null); return; }
    try { setLog(await fetchReport()); } catch (e) { toast("error", t("web.reportError"), e.message, 5000); }
  };
  return html`<${Head} title=${uiText("About and updates")}/>
    <${UpdateCard}/>
    <${SupportLine}/>
    <${Group} cap=${t("web.thisServer")}><dl class="facts">${facts().map(([k, v]) => html`<div class="facts__row"><dt>${uiText(k)}</dt><dd>${uiText(v)}</dd></div>`)}</dl><//>
    <${Group}>
    <div class="set-row set-row--top">
      <span class="set-row__text"><span class="set-row__label">${t("web.troubleshoot")}</span>
        <span class="set-row__sub">${t("web.reportIntro")}</span></span>
      <span class="set-row__ctl set-row__ctl--two"><button type="button" class="btn btn--secondary btn--sm" onClick=${show}>${t(log != null ? "web.reportHide" : "web.reportShow")}</button>
        <button type="button" class="btn btn--primary btn--sm" onClick=${copy}><${Icon} name="report" sm/>${t("web.reportCopy")}</button></span></div>
    ${log != null ? html`<pre class="report">${log}</pre>` : null}<//>`;
}

// ------------------------------------------------------------------ the dialog
const BODIES = {general: General, chat: ChatDefaults, instr: Instructions, connect: Connect,
                tools: Tools, usage: Usage, savings: Savings, data: Data, about: About};
export function SettingsDialog() {
  const box = useRef(null), body = useRef(null);
  const want = OLD_IDS[S.settings] || S.settings;
  const sec = BODIES[want] ? want : "general";
  // a phone: the list of pages first (as opened from the sidebar or Ctrl+,), a page when a link names one
  const [list, setList] = useState(() => isPhone() && (!S.settings || S.settings === "general"));
  useEffect(() => {
    loadShared(); loadMcp(); loadCtxInfo(); loadPortInfo(); loadThinkBudget(); loadUpdate();
    const ret = document.activeElement;
    setTimeout(() => { const b = box.current && box.current.querySelector(".set-nav [aria-current=page]"); if (b) b.focus(); }, 0);
    return () => { if (ret && ret.focus && document.contains(ret)) ret.focus(); };
  }, []);
  useEffect(() => { if (body.current) body.current.scrollTop = 0; }, [sec]);
  const close = () => { S.settings = null; emit(); };
  const pick = (id) => { S.settings = id; setList(false); emit(); };
  const keys = (e) => {
    if (e.key === "Tab") trapTab(e, box.current);
    else if (e.key === "Escape" && !e.defaultPrevented) { e.stopPropagation(); close(); }
  };
  const Body = BODIES[sec];
  const newer = S.update && S.update.newer && !S.updateWatch;
  return html`<div class="dialog-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} class=${`dialog settings${list ? " is-list" : ""}`} role="dialog" aria-modal="true" aria-labelledby="settings-title" onKeyDown=${keys}>
      <div class="dialog__head">${list ? null : html`<button type="button" class="btn btn--ghost btn--sm set-back" onClick=${() => setList(true)}>
          <${Icon} name="chevron-right" sm/>${uiText("Settings")}</button>`}<h2 id="settings-title">${uiText("Settings")}</h2>
        <button type="button" class="icon-btn" aria-label=${uiText("Close")} onClick=${close}><${Icon} name="close"/></button></div>
      <div class="settings__main">
        <nav class="set-nav" aria-label="Settings sections">${GROUPS.map((g) => html`
          <span class="set-nav__group">${uiText(g.label)}</span>
          <div class="set-nav__items">${g.items.map((s) => html`
          <button type="button" class="nav-item" aria-current=${s.id === sec && !list ? "page" : undefined}
            onClick=${() => pick(s.id)}><${Icon} name=${s.icon}/><span>${uiText(s.label)}${s.badge ? html`<em class="nav-item__new">${t(s.badge)}</em>` : null}</span>
            ${s.id === "about" && newer ? html`<i class="nav-item__dot" title="A new version is available"></i>` : null}
            <${Icon} name="chevron-right" sm cls="set-nav__chev"/></button>`)}</div>`)}</nav>
        <div class="set-body" ref=${body}><div class="set-page"><${Body}/></div></div>
      </div>
    </div></div>`;
}
