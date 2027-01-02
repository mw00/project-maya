// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/chat-view.js - the chat: its header (the model menu, the context meter, the chat's ⋯ menu), the messages
// (an answer is painted in place while it streams), the message box with its thinking speedometer, and a new chat's
// greeting: the model that answers it and ideas to start from.
import {t, uiText} from "./i18n.js";
import {modelName} from "./state.js";
import {Component, html, useEffect, useLayoutEffect, useRef, useState} from "./preact.js";
import {SPRITE, coarse, ctxfmt, esc, fmt, isPhone, timeStr, tokfmt} from "./lib.js";
import {LEVELS, P, PRESET_NAMES, S, copyText, emit, presetOf, savePrefs, thinkPill, thinkTitles} from "./state.js";
import {mcpOn} from "./server.js";
import {addFiles, cancelEdit, chatView, ctxMeter, editMessage, focusInput, levelLeftAtDefault, newChat, painters,
        regenerate, removeAttachment, scrollDown, send, setThinking, stopAnswer, thinkingOf, updateCtxMeter} from "./chats.js";
import {markdown, onCodeClick, patchHtml, streamingMarkdown} from "./md.js";
import {ChatMenuItems, openSettings, setSide, showView, status, usd} from "./sidebar.js";
import {MS, loadModels} from "./models.js";
import {Gauge, Icon, Menu, MenuItem, MenuSep, ModelLogo, useDismiss} from "./ui.js";

// ------------------------------------------------------------------ the header
function MeterRing({c}) {
  const pct = Math.max(c.pct, 1.5);
  return html`<svg class="meter__ring" viewBox="0 0 20 20" aria-hidden="true"><circle class="meter__track" cx="10" cy="10" r="8"/>
    <circle class="meter__fill" cx="10" cy="10" r="8" pathLength="100" stroke-dasharray=${`${pct.toFixed(1)} 100`}/></svg>`;
}
function Meter() {
  const c = ctxMeter();
  if (!c) return null;
  return html`<span class=${`meter${c.level ? ` meter--${c.level}` : ""}`} title=${c.title} role="img" aria-label=${c.title}>
    <${MeterRing} c=${c}/>${c.approx ? "≈" : ""}${tokfmt(c.tokens)} / ${ctxfmt(c.max)}</span>`;
}

function ModelMenu({open, close, anchor}) {
  const h = S.health, preset = presetOf(P), c = ctxMeter();
  useEffect(() => { if (open && !MS.data) loadModels(); }, [open]);   // (the Models row says how many are set up)
  const go = (s) => () => { close(); openSettings(s); };
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label=${uiText("Model")} align="left" cls="model-menu" width=${340}>
    <div class="model-menu__card"><${ModelLogo} model=${h.model} size=${36}/>
      <span><b>${modelName(h.model, !!h.model_label)}</b><span>${h.model_label || h.model} · on this machine${h.version ? ` · v${h.version}` : ""}</span></span></div>
    <${MenuSep}/>
    ${c && isPhone() ? html`<div class="model-menu__meter"><${MeterRing} c=${c}/><span>${c.why}: ${c.approx ? "≈" : ""}${fmt(c.tokens)} of ${fmt(c.max)} tokens</span></div>` : null}
    <button type="button" role="menuitem" class="menu__item" onClick=${go("model")}><span class="menu__label">${uiText("Context size")}</span>
      <span class="menu__sub">${h.max_context ? ctxfmt(h.max_context) : "-"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <button type="button" role="menuitem" class="menu__item" onClick=${go("chat")}><span class="menu__label">${uiText("Sampling")}</span>
      <span class="menu__sub">${preset ? PRESET_NAMES[preset] : "Custom"}</span><${Icon} name="chevron" sm cls="chev is-closed"/></button>
    <${MenuSep}/>
    <button type="button" role="menuitem" class="menu__item" onClick=${() => { close(); showView("models"); }}>
      <span class="menu__label">${uiText("Models")}</span><span class="menu__sub">${MS.data ? `${MS.data.models.length} set up` : "Switch, settings"}</span>
      <${Icon} name="chevron" sm cls="chev is-closed"/></button>
  <//>`;
}

// (empty: a new chat - its model card says which model answers, so no model button or context meter up here)
function Header({empty}) {
  const [model, setModel] = useState(false), [opts, setOpts] = useState(false);
  const mBtn = useRef(null), oBtn = useRef(null);
  const name = modelName(S.health.model, true);
  if (isPhone()) {
    return html`<header class="chat-head chat-head--float">
      <button type="button" class="glass-btn" data-chats aria-label=${uiText("Chats")} onClick=${() => { S.drawer = true; emit(); }}><${Icon} name="menu"/></button>
      ${empty ? html`<span></span>` : html`<button type="button" ref=${mBtn} class="model-btn model-btn--phone" aria-haspopup="menu" aria-expanded=${String(model)}
        onClick=${() => setModel(!model)}>${name}<${Icon} name="chevron" sm/></button>`}
      <button type="button" class="glass-btn" aria-label=${uiText("New chat")} onClick=${newChat}><${Icon} name="new-chat"/></button>
      ${empty ? null : html`<${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>`}
    </header>`;
  }
  return html`<header class="chat-head">
    <div class="chat-head__left">
      ${S.sideOpen ? null : html`
        <button type="button" class="icon-btn" aria-label="Open the sidebar" title="Open the sidebar" onClick=${() => setSide(true)}><${Icon} name="panel-left"/></button>
        <button type="button" class="icon-btn" aria-label=${uiText("New chat")} title=${uiText("New chat")} onClick=${newChat}><${Icon} name="new-chat"/></button>`}
      ${empty ? null : html`<span class="anchor">
        <button type="button" ref=${mBtn} class=${`model-btn${model ? " is-open" : ""}`} aria-haspopup="menu" aria-expanded=${String(model)}
          title=${S.health.model} onClick=${() => setModel(!model)}>${name}<${Icon} name="chevron" sm/></button>
        <${ModelMenu} open=${model} close=${() => setModel(false)} anchor=${mBtn}/>
      </span>`}
    </div>
    <div class="chat-head__right">
      ${empty ? null : html`<${Meter}/>`}
      <span class="anchor">
        <button type="button" ref=${oBtn} class="icon-btn" aria-label=${uiText("Chat options")} title=${uiText("Chat options")} aria-haspopup="menu"
          aria-expanded=${String(opts)} onClick=${() => setOpts(!opts)}><${Icon} name="ellipsis"/></button>
        <${Menu} open=${opts} onClose=${() => setOpts(false)} anchor=${oBtn} label=${uiText("Chat options")} width=${250}>
          <${ChatMenuItems} c=${S.current} close=${() => { setOpts(false); if (oBtn.current) oBtn.current.focus(); }}/>
        <//>
      </span>
    </div>
  </header>`;
}

// ------------------------------------------------------------------ messages
function UserMsg({m, i}) {
  const [copied, setCopied] = useState(false);
  const copy = () => { copyText(m.text, true); setCopied(true); setTimeout(() => setCopied(false), 1500); };
  return MessageCard({msg: m, i, copied, copy});
}
function replyNotice(msg) {
  return msg.notice ? html`<p role="status">${msg.notice}</p>` : null;
}
function MessageCard({msg: m, i, copied, copy, owner = {}}) {
  if (m.role === "user") return html`<div class="you" data-id=${m.id}>
    ${(m.files || []).length || (m.images || []).length ? html`<div class="you__files">
      ${(m.files || []).map((f) => html`<span class="chip"><${Icon} name="attach" sm/>${f.name}</span>`)}
      ${(m.images || []).map((im) => im.url ? (im.kind === "video" ? html`<video src=${im.url} controls preload="metadata" aria-label=${im.name || "video"}></video>`
                                                                     : html`<img src=${im.url} alt=${im.name || "picture"}/>`)
                                            : html`<span class="chip"><${Icon} name="image" sm/>${im.name || "picture"}</span>`)}</div>` : null}
    ${m.text ? html`<div class="you__bubble">${m.text}</div>` : null}
    <div class="you__actions"><span class="you__time">${m.time ? timeStr(m.time) : ""}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label="Edit and send again" title=${uiText("Edit")} onClick=${() => editMessage(i)}><${Icon} name="edit" sm/></button>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${uiText("Copy")} title=${uiText("Copy")} onClick=${copy}><${Icon} name=${copied ? "check" : "copy"} sm/></button>
    </div></div>`;
  const rate = m.streaming ? liveSpeedText(m, S.metrics, true) : finalSpeedText(m);
  const Rate = rate ? "strong" : "span";
  const live = html`<div class="answer__live" hidden aria-live="off" ref=${(e) => { owner.live = e; }}>
        <span class="answer__live-dot" aria-hidden="true"></span>
        <${Rate} class=${rate ? "answer__rate" : "answer__live-text"} ref=${(e) => { owner.liveText = e; }}>${rate}<//></div>`;
  const actions = html`<div class="answer__actions" ref=${(e) => { owner.acts = e; }}>
        <button type="button" class="icon-btn icon-btn--sm" data-a="copy" aria-label=${uiText("Copy the answer")} title=${uiText("Copy")} onClick=${owner.copy}><${Icon} name="copy" sm/></button>
        <button type="button" class="icon-btn icon-btn--sm" data-a="regen" aria-label="Write this answer again" title=${uiText("Regenerate")} onClick=${regenerate}><${Icon} name="refresh" sm/></button>
        <span class="anchor">
          <button type="button" class="icon-btn icon-btn--sm" data-a="info" ref=${(e) => { owner.infoBtn = e; }} hidden aria-label="About this answer"
            title="Tokens and speed" aria-haspopup="dialog" aria-expanded="false" onClick=${() => owner.info(owner.pop.hidden)}><${Icon} name="info" sm/></button>
          <div class="answer__pop" role="dialog" aria-label="About this answer" hidden ref=${(e) => { owner.pop = e; }}></div></span>
        <${Rate} class=${rate ? "answer__rate" : "answer__meta"}>${rate}<//></div>`;
  return html`<article class="answer" data-id=${m.id}>
      <details class="think" hidden ref=${(e) => { owner.det = e; }} onToggle=${owner.onToggle}>
        <summary><span class="think__title"></span><${Icon} name="chevron" sm cls="chev"/></summary>
        <div class="think__body"></div></details>
      <div class="answer__body prose" ref=${(e) => { owner.body = e; }}></div>
      ${replyNotice(m)}
      ${m.streaming ? actions : live}
      ${m.streaming ? live : actions}
    </article>`;
}

// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and the
// result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["badge--info", "Writing"], running: ["badge--accent", "Running"], done: ["", "Done"],
                    error: ["badge--danger", "Error"], skipped: ["badge--warn", "Not run"]};
const ico = (name) => `<svg class="st-icon st-icon--sm" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
function toolHtml(t, k) {
  const [cls, label] = TOOL_STATE[t.state] || ["", t.state];
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool__label">Arguments</div><pre class="tool__pre">${esc(args || "(being written)")}</pre>`;
    if (t.result != null) {
      body += `<div class="tool__label">${t.ok ? "Result" : "Error"}${t.chars ? ` · ${fmt(t.chars)} characters` : ""}` +
              `${t.truncated ? ", cut for the model" : ""}</div><pre class="tool__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="tool" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${ico("tool")}<span class="tool__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="tool__server">${esc(t.server)}</span>` : "") +
    `<span class="tool__preview">${esc(preview.slice(0, 200))}</span>` +
    `<span class="badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="tool__ms">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${ico("chevron")}</summary><div class="tool__body">${body}</div></details>`;
}
// the answer's text with the tool blocks where the model called them
function answerHtml(m, streaming) {
  if (!m.tools || !m.tools.length) return streaming ? streamingMarkdown(m) : markdown(m.text || "");
  let out = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) out += markdown(m.text.slice(pos, at));
    pos = at;
    out += toolHtml(t, k);
  });
  return out + markdown(m.text.slice(pos));
}

// Live decode speed / prompt-reading line shown directly under a streaming answer
export function liveSpeedText(m, metrics, streaming) {
  if (!streaming || m.role !== "assistant") return "";
  if (Number.isFinite(m.decodeTokS) && m.decodeTokS > 0)
    return `${m.decodeEstimated ? "≈" : ""}${m.decodeTokS.toFixed(1)} tok/s`;
  const live = metrics?.live?.requests?.find((r) => r.id === m.requestId) || {};
  if (live.state === "reading" && !(m && m.text) && !(m && m.reasoning)) {
    const total = Number(live.prompt_total);
    if (Number.isFinite(total) && total > 0) {
      const pct = Math.round((100 * (Number(live.prompt_read) || 0)) / total);
      return `Reading prompt · ${pct}%`;
    }
    return "Reading prompt…";
  }
  return "";
}

// Clean final decode rate for .answer__meta once streaming completes (full stats stay inside the info popover)
export function finalSpeedText(m) {
  if (!m || m.role !== "assistant" || (m.streamState && m.streamState !== "completed")) return "";
  if (m.decodeTokS != null) return liveSpeedText(m, null, true);
  let speed = "";
  const pps = Number(m.timings && m.timings.predicted_per_second);
  if (Number.isFinite(pps) && pps > 0) {
    speed = `${fmt(pps, 1)} tok/s`;
  } else if (typeof m.meta === "string" && m.meta) {
    const match = m.meta.match(/(\d[\d,]*(?:\.\d+)?)\s*tok\/s/i);
    if (match) {
      const rate = Number(match[1].replace(/,/g, ""));
      if (Number.isFinite(rate) && rate > 0) speed = `${fmt(rate, 1)} tok/s`;
    }
  }
  const parts = [];
  if (speed) parts.push(speed);
  if (m.stopped) parts.push("Stopped");
  return parts.join(" · ");
}

// An answer: painted in place (it repaints up to every frame while it streams), not re-rendered by the page
class Answer extends Component {
  constructor() {
    super();
    this.bodySig = "";
    this.metaSig = "";
    this.paint = () => this.update(this.props, true);
    this.onToggle = () => {
      const d = this.det;
      if (d._auto) { d._auto = false; return; }          // our own open/close, not the reader's
      d.dataset.touched = "1";
      const body = d.querySelector(".think__body");
      if (d.open && body.dataset.pending) { body.textContent = this.props.m.reasoning; delete body.dataset.pending; }
    };
    // the answer's numbers (tokens, speed, the prompt read): behind the info button, a tap or a click shows them
    this.info = (open) => {
      const pop = this.pop, btn = this.infoBtn;
      if (!pop || open === !pop.hidden) return;
      pop.hidden = !open;
      btn.setAttribute("aria-expanded", String(open));
      btn.classList.toggle("is-on", open);
      const thread = this.base && this.base.closest(".thread");
      if (thread) thread.classList.toggle("has-pop", open);   // (room under the last answer for it, while open)
      if (open) {
        // (the last answer's would open under the message box: the chat scrolls it into sight above the box)
        const sc = chatView.el, dock = document.querySelector(".chat__dock");
        const over = sc && dock ? pop.getBoundingClientRect().bottom + 12 - dock.getBoundingClientRect().top : 0;
        if (over > 0) sc.scrollBy({top: over, behavior: "smooth"});
        this.away = (e) => { if (!pop.contains(e.target) && !btn.contains(e.target)) this.info(false); };
        this.esc = (e) => { if (e.key === "Escape") { e.stopPropagation(); this.info(false); btn.focus(); } };
        setTimeout(() => document.addEventListener("pointerdown", this.away, true), 0);
        document.addEventListener("keydown", this.esc, true);
      } else {
        document.removeEventListener("pointerdown", this.away, true);
        document.removeEventListener("keydown", this.esc, true);
      }
    };
    this.copy = () => {
      copyText(this.props.m.text, true);
      const use = this.base.querySelector("[data-a=copy] use");
      use.setAttribute("href", `${SPRITE}#i-check`);
      setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
    };
  }
  componentDidMount() { painters.set(this.props.m, this.paint); this.update(this.props, true); }
  componentWillUnmount() { this.info(false); if (painters.get(this.props.m) === this.paint) painters.delete(this.props.m); }
  shouldComponentUpdate(np) {
    if (np.m !== this.props.m || np.m.streaming !== this.streaming || np.m.notice !== this.notice) return true;
    this.update(np, false);
    return false;
  }
  componentDidUpdate(pp) {
    if (pp.m === this.props.m) { this.update(this.props, true); return; }
    if (painters.get(pp.m) === this.paint) painters.delete(pp.m);
    painters.set(this.props.m, this.paint);
    this.update(this.props, true);
  }
  update({m, last}, force) {
    if (!this.base) return;
    const streaming = !!S.busy && S.busy.msg === m;
    const bodySig = [m.text.length, (m.reasoning || "").length,
                     (m.tools || []).map((t) => `${t.state}${t.open ? 1 : 0}${t.result != null ? 1 : 0}`).join(),
                     m.error, streaming, P.show].join("|");
    const liveText = liveSpeedText(m, S.metrics, streaming);
    const metaSig = [liveText, m.decodeTokS, m.decodeEstimated, m.meta, m.timings && m.timings.predicted_per_second, m.stopped, streaming, last, !!S.busy, !!m.text].join("|");
    if (force || bodySig !== this.bodySig) {
      this.bodySig = bodySig;
      const det = this.det;
      if (m.reasoning) {
        det.hidden = false;
        const thinkingNow = streaming && !m.text;
        det.querySelector(".think__title").textContent = thinkingNow ? "Thinking…" :
          m.thinkSecs != null ? `Thought for ${fmt(m.thinkSecs, 1)} s` : "Thoughts";
        det.classList.toggle("is-live", thinkingNow);
        const body = det.querySelector(".think__body");
        if (det.open || thinkingNow) {
          // (live: the box's own scroll follows the newest thoughts down, as the chat does - unless the reader scrolled it up)
          const atEnd = body.scrollHeight - body.scrollTop - body.clientHeight < 24;
          body.textContent = m.reasoning;
          if (thinkingNow && atEnd) body.scrollTop = body.scrollHeight;
        } else body.dataset.pending = "1";
        // open while it streams (if wanted), closed once the answer starts - unless the reader toggled it themselves
        if (thinkingNow && P.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
        if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
      } else {
        det.hidden = true;
      }
      const body = this.body;
      if (m.error) {
        body.innerHTML = `<div class="msg-error"></div>`;
        body.firstChild.textContent = m.error;
      } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
        body.innerHTML = m.reasoning ? "" : `<p class="answer__wait"><span class="dot-pulse"></span></p>`;
      } else {
        patchHtml(body, answerHtml(m, streaming));
      }
      body.classList.toggle("is-streaming", streaming && !!m.text);
    }
    if (force || metaSig !== this.metaSig) {
      this.metaSig = metaSig;
      this.live.hidden = !streaming || !liveText;
      if (this.liveText.textContent !== liveText) this.liveText.textContent = liveText;
      const acts = this.acts;
      // (clean decode rate and any stop stay in sight; full token counts and prompt stats go behind the info button)
      acts.querySelector(".answer__meta, .answer__rate").textContent = streaming ? "" : finalSpeedText(m);
      const lines = streaming ? [] : (m.meta || "").split(" · ").filter(Boolean).map((t) => t[0].toUpperCase() + t.slice(1));
      this.infoBtn.hidden = !lines.length;
      if (!lines.length) this.info(false);
      if (this.pop.dataset.text !== lines.join("\n")) {
        this.pop.dataset.text = lines.join("\n");
        this.pop.replaceChildren(...lines.map((t) => { const d = document.createElement("div"); d.textContent = t; return d; }));
      }
      acts.querySelector("[data-a=copy]").hidden = streaming || !m.text;
      acts.querySelector("[data-a=regen]").hidden = streaming || !!S.busy || !last;   // the last answer only, when nothing runs
      acts.hidden = streaming;
    }
  }
  render() {
    this.streaming = this.props.m.streaming;
    this.notice = this.props.m.notice;
    return MessageCard({msg: this.props.m, owner: this});
  }
}

function Thread() {
  const ms = S.current.messages;
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const click = (e) => {
    onCodeClick(e);
    const sum = e.target.closest(".tool > summary");
    if (!sum) return;
    e.preventDefault();
    const id = sum.closest(".answer").dataset.id, m = ms.find((x) => x.id === id);
    const t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    const f = painters.get(m);
    if (f) f();
  };
  return html`<div class="thread" onClick=${click}>
    ${ms.map((m, i) => m.role === "user" ? html`<${UserMsg} key=${m.id} m=${m} i=${i}/>`
                                          : html`<${Answer} key=${m.id} m=${m} last=${i === ms.length - 1} busy=${!!S.busy}/>`)}
  </div>`;
}

// ------------------------------------------------------------------ the message box
let measureCtx = null;
function textWidth(t, el) {
  measureCtx = measureCtx || document.createElement("canvas").getContext("2d");
  const cs = getComputedStyle(el);
  measureCtx.font = `${cs.fontWeight} ${cs.fontSize} ${cs.fontFamily}`;
  return measureCtx.measureText(t).width;
}

// the thinking level: a thick bar hovering over the chat by the message box (above it; below it on a new chat's centred
// one), one segment a level - the model's own: GLM's Off, Low, High and Max - and a pill on the one set (that one
// only: a fill up to it read as every level before it chosen too).  A tap, a click or a drag along it sets another (one
// slider: the arrow keys, Home and End too).  On a phone it spans the message box.
function ThinkingBar({bar, below}) {
  const level = thinkingOf(), pill = thinkPill(level), n = pill.n, li = pill.i;
  const titles = thinkTitles();
  const track = useRef(null), dragging = useRef(false);
  // (GLM-5.3: a tap on the level already set picks it when it was only the default - a Max its user picks may think
  //  longer, levelLeftAtDefault; every other model: as before)
  const set = (i) => { const l = LEVELS[Math.min(n - 1, Math.max(0, i))]; if (l.id !== thinkingOf() || levelLeftAtDefault()) setThinking(l.id); };
  const leftMax = level === "max" && levelLeftAtDefault();
  const maxHint = leftMax && S.health.thinking_budget_max ? ` (${t("web.defaultMax", {n: fmt(S.health.thinking_budget_max)})})` : "";
  const from = (x) => { const r = track.current.getBoundingClientRect(); return Math.floor(((x - r.left) / r.width) * n); };
  const down = (e) => { dragging.current = true; e.currentTarget.setPointerCapture(e.pointerId); set(from(e.clientX)); };
  const move = (e) => { if (dragging.current) set(from(e.clientX)); };
  const up = () => { dragging.current = false; };
  const keys = (e) => {
    const to = {ArrowRight: li + 1, ArrowUp: li + 1, ArrowLeft: li - 1, ArrowDown: li - 1, Home: 0, End: n - 1}[e.key];
    if (to == null) return;
    e.preventDefault();
    set(to);
  };
  const cls = `think-bar${isPhone() ? "" : " think-bar--pop"}${below && !isPhone() ? " think-bar--below" : ""}${n > 5 ? " think-bar--many" : ""}`;
  return html`<div ref=${bar} class=${cls} style=${`--n:${n}`}>
    <div ref=${track} class="think-bar__track" role="slider" tabIndex="0" aria-label=${uiText("Thinking level, for this chat")} aria-valuemin="0"
      aria-valuemax=${n - 1} aria-valuenow=${li} aria-valuetext=${`${uiText(LEVELS[li].name)}: ${uiText(LEVELS[li].desc)}`}
      style=${`--at:${pill.at}%;--w:${pill.width}%`}
      onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up} onKeyDown=${keys}>
      <span class="think-bar__fill"></span>
      ${LEVELS.map((l, i) => html`<span class=${`think-bar__seg${i === li ? " is-sel" : ""}`}
        title=${titles[l.id] + (i === li ? maxHint : "")}>${uiText(l.name)}</span>`)}
    </div>
  </div>`;
}
function ThinkingPopover({open, close, anchor, below}) {
  const ref = useRef(null);
  useDismiss(open, close, ref, anchor);
  useEffect(() => { if (open && ref.current) { const b = ref.current.querySelector('[role="slider"]'); if (b) b.focus({preventScroll: true}); } }, [open]);
  return open ? html`<${ThinkingBar} bar=${ref} below=${below}/>` : null;
}

function PlusMenu({open, close, anchor, pickFiles}) {
  const servers = (S.mcp.servers || []).length;
  return html`<${Menu} open=${open} onClose=${close} anchor=${anchor} label="Add" align="left" width=${270} cls="plus-menu">
    <${MenuItem} icon="attach" label="Select file" onClick=${() => { close(); pickFiles(); }}/>
    ${servers ? html`<${MenuSep}/>
      <button type="button" role="menuitemcheckbox" aria-checked=${String(P.mcp !== false)} class="menu__item"
        onClick=${() => savePrefs({mcp: P.mcp === false})}>
        <${Icon} name="tool" sm/><span class="menu__label">${uiText("MCP tools")}<span class="menu__hint">${S.mcp.tools ? `${fmt(S.mcp.tools)} tools the model may call` : "no server connected yet"}</span></span>
        <span class="switch switch--sm" aria-hidden="true" data-on=${String(P.mcp !== false)}><span class="switch__knob"></span></span></button>` : null}
  <//>`;
}

function Composer({center}) {
  const ta = useRef(null), box = useRef(null), file = useRef(null), plusBtn = useRef(null), thinkBtn = useRef(null);
  const [tall, setTall] = useState(false), [plus, setPlus] = useState(false), [think, setThink] = useState(false);
  const compactW = useRef(0);
  const text = S.draft;
  const mine = S.busy && S.busy.chat === S.current;
  const canSend = (text.trim() || S.attachments.length) && !S.busy && !S.reload;
  useLayoutEffect(() => {
    const t = ta.current;
    if (!t) return;
    if (!tall) compactW.current = t.clientWidth - 8;
    const need = S.attachments.length > 0 || text.includes("\n") || (!!text && textWidth(text, t) > compactW.current);
    if (need !== tall) { setTall(need); return; }
    t.style.height = "auto";
    t.style.height = `${Math.min(t.scrollHeight, Math.round(innerHeight * 0.4))}px`;
  }, [text, S.attachments.length, tall]);   // (not on every repaint: the chat below must not jump while it streams)
  const keydown = (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229 && !coarse()) { e.preventDefault(); send(); }
  };
  const paste = (e) => {
    if (!S.health.images) return;
    const files = [...((e.clipboardData || {}).files || [])].filter((f) => f.type.startsWith("image/"));
    if (files.length) { e.preventDefault(); addFiles(files); }
  };
  const level = thinkingOf(), lv = LEVELS.find((l) => l.id === level) || LEVELS[2];
  return html`<div class="composer-wrap">
    ${S.editIndex != null ? html`<div class="edit-bar"><${Icon} name="edit" sm/><span>Editing a message: sending it replaces the answers after it.</span>
      <button type="button" class="btn btn--secondary btn--sm" onClick=${() => cancelEdit()}>${uiText("Cancel")}</button></div>` : null}
    <form ref=${box} class=${`composer${tall ? " is-tall" : ""}`} onSubmit=${(e) => { e.preventDefault(); send(); }}>
      ${S.attachments.length ? html`<div class="composer__files">${S.attachments.map((a, i) => html`
        <span class="chip chip--file">${a.kind === "image" && a.url ? html`<img src=${a.url} alt=""/>` : html`<${Icon} name=${a.kind === "file" ? "attach" : "image"} sm/>`}
          <span class="chip__name">${a.name}</span>
          <button type="button" class="chip__x" aria-label=${`Remove ${a.name}`} onClick=${() => removeAttachment(i)}><${Icon} name="close" sm/></button></span>`)}</div>` : null}
      <span class="anchor composer__plus">
        <button type="button" ref=${plusBtn} class="icon-btn icon-btn--round" aria-label=${uiText("Add files, images and tools")} title=${uiText("Add files, images and tools")}
          aria-haspopup="menu" aria-expanded=${String(plus)} onClick=${() => setPlus(!plus)}><${Icon} name="plus"/></button>
        <${PlusMenu} open=${plus} close=${() => setPlus(false)} anchor=${plusBtn} pickFiles=${() => file.current.click()}/>
      </span>
      <input class="me-file-input-hidden" type="file" ref=${file} multiple hidden onChange=${(e) => { addFiles(e.target.files); e.target.value = ""; focusInput(); }}/>
      <textarea id="composer-input" ref=${ta} class="composer__input" rows="1" placeholder=${uiText("Ask anything")} aria-label=${uiText("Ask anything")}
        value=${text} onInput=${(e) => { S.draft = e.target.value; emit(); updateCtxMeter(); }} onKeyDown=${keydown} onPaste=${paste}></textarea>
      <div class="composer__tools">
        <span class="anchor">
          <button type="button" ref=${thinkBtn} class=${`think-chip${think ? " is-open" : ""}`} aria-haspopup="dialog" aria-expanded=${String(think)}
            aria-label=${`Thinking: ${uiText(lv.name)}. Change it`} title="How long the model thinks" onClick=${() => setThink(!think)}>
            <${Gauge} level=${level}/><span><span class="think-chip__word">${uiText("Thinking")} · </span><b>${uiText(lv.name)}</b></span></button>
        </span>
        ${mine ? html`<button type="button" class="send send--stop" aria-label=${t("web.stopAnswerEsc")} title=${t("web.stopAnswerEsc")} onClick=${stopAnswer}>
                   <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor"/></svg></button>`
               : html`<button type="submit" class="send" aria-label=${uiText("Send")} title="Send (Enter)" disabled=${!canSend}><${Icon} name="arrow-up"/></button>`}
      </div>
      <${ThinkingPopover} open=${think} close=${() => setThink(false)} anchor=${thinkBtn} below=${center}/>
    </form>
    ${center ? null : html`<p class="composer-note">${note()}</p>`}
  </div>`;
}
function note() {
  if (S.hint) return S.hint;
  if (S.busy && S.busy.chat !== S.current) return "An answer is being written in another chat.";
  return S.health.mcp_tools && mcpOn() ? "Runs on this machine. Nothing leaves it, unless an MCP tool you turned on reaches the web."
                                       : uiText("Runs on this machine. Nothing leaves it.");
}

// ------------------------------------------------------------------ a new chat: the model, the box, ideas
// the model that answers here: ready or busy, its context, the last answer's speed, images, what it saved - and the Models
// page, to switch to another
function ModelCard({phone}) {
  const h = S.health || {}, m = S.metrics, st = status(true);
  const ready = S.conn === "ok" && st.text === "Idle";
  const last = m && (m.requests || [])[0], sv = m && m.savings;
  const name = h.model_label || modelName(h.model) || "The model", state = ready ? "Ready" : st.text;
  const pill = html`<span class=${`pill pill--${ready ? "ok" : st.tone}`}><i class="status__dot"></i>${uiText(state)}</span>`;
  if (phone) {   // (the whole card a button: the name, then its state and the facts on one line, short)
    // (the speed and what it saved; the context size when there is neither yet - a narrow line has room for two)
    let facts = [last && last.decode_tok_s ? `${fmt(last.decode_tok_s, last.decode_tok_s < 10 ? 1 : 0)} tok/s` : null,
                 sv && sv.priced ? `${usd(sv.usd)} saved` : null].filter(Boolean);
    if (!facts.length && h.max_context) facts = [`${ctxfmt(h.max_context)} context`];
    return html`<button type="button" class="model-card model-card--phone" onClick=${() => showView("models")}
        aria-label=${`${name}, ${state}${facts.length ? `, ${facts.join(", ")}` : ""}. Switch model`}>
      <${ModelLogo} model=${h.model} size=${40}/>
      <span class="model-card__text"><span class="model-card__name"><b>${name}</b></span>
        <span class="model-card__line num"><span class="model-card__state" data-tone=${ready ? "ok" : st.tone}><i></i>${uiText(state)}</span>${
          facts.length ? ` · ${facts.join(" · ")}` : ""}</span></span>
      <${Icon} name="chevron-right" sm/></button>`;
  }
  const facts = [h.max_context ? ["Context", ctxfmt(h.max_context)] : null,
                 last && last.decode_tok_s ? ["Last answer", `${fmt(last.decode_tok_s, 1)} tok/s`] : null,
                 h.model ? ["Images", h.images ? "on" : "off"] : null,
                 sv && sv.priced ? ["Saved", usd(sv.usd)] : null].filter(Boolean);
  return html`<section class="model-card" aria-label="The model">
    <${ModelLogo} model=${h.model} size=${44}/>
    <div class="model-card__text">
      <div class="model-card__name" role="status"><b title=${h.model || ""}>${name}</b>${pill}</div>
      ${facts.length ? html`<div class="model-card__facts num">${facts.map(([k, v]) => html`<span>${uiText(k)}<b>${v}</b></span>`)}</div>` : null}
    </div>
    <button type="button" class="btn btn--secondary btn--sm" onClick=${() => showView("models")}><${Icon} name="swap" sm/>${uiText("Switch model")}</button>
  </section>`;
}

// ideas to start from
export const THREE_SCENE_PROMPT = "Write one complete index.html: a fullscreen three.js scene of Neptune with its rings and moons. The user drags to rotate and pinches to zoom. Follow this spec. Copy every shader exactly as given. No explanations, no questions.\n\nPAGE\n- <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n- CSS: html,body{margin:0;height:100%;overflow:hidden;background:#000;touch-action:none}\n- <script type=\"importmap\"> mapping \"three\" to https://unpkg.com/three@0.160.0/build/three.module.js and \"three/addons/\" to https://unpkg.com/three@0.160.0/examples/jsm/. Then <script type=\"module\">, import * as THREE from 'three' and OrbitControls from 'three/addons/controls/OrbitControls.js'.\n\nSETUP\n- Renderer: antialias true, setPixelRatio(Math.min(devicePixelRatio,2)), full window size, toneMapping THREE.ACESFilmicToneMapping, append to body.\n- PerspectiveCamera(45, aspect, 0.01, 300) at (-1.2, 0.9, innerWidth<innerHeight ? 6.5 : 4.5).\n- OrbitControls: enableDamping true, minDistance 1.25, maxDistance 14, enablePan false, rotateSpeed 0.5.\n- const SUN = new THREE.Vector3(1,0.25,0.5).normalize(). Pass it as uniform uSun to every ShaderMaterial.\n- Window resize: update camera.aspect, updateProjectionMatrix, renderer.setSize.\n\nSHARED GLSL (JS string constants)\nNOISE:\nfloat h3(vec3 p){return fract(sin(dot(p,vec3(127.1,311.7,74.7)))*43758.5453);}\nfloat n3(vec3 x){vec3 i=floor(x),f=fract(x);f=f*f*(3.-2.*f);\nreturn mix(mix(mix(h3(i),h3(i+vec3(1,0,0)),f.x),mix(h3(i+vec3(0,1,0)),h3(i+vec3(1,1,0)),f.x),f.y),mix(mix(h3(i+vec3(0,0,1)),h3(i+vec3(1,0,1)),f.x),mix(h3(i+vec3(0,1,1)),h3(i+vec3(1,1,1)),f.x),f.y),f.z);}\nfloat fbm(vec3 p){float v=0.,a=.5;for(int i=0;i<6;i++){v+=a*n3(p);p*=2.03;a*=.5;}return v;}\nVS (vertex shader for every sphere):\nvarying vec3 vN,vP,vW;void main(){vN=normalize(mat3(modelMatrix)*normal);vP=position;vW=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}\n\nNEPTUNE\n- tilt = new THREE.Group(), tilt.rotation.z = 0.49, add to scene. Neptune, its halo and the rings go inside tilt.\n- SphereGeometry(1,192,192), ShaderMaterial uniforms uSun, uT (time). Fragment shader (NOISE inserted where marked):\nuniform vec3 uSun;uniform float uT;varying vec3 vN,vP,vW;\n/* NOISE */\nvoid main(){vec3 p=normalize(vP);\nvec3 q=p*vec3(2.,9.,2.);float warp=fbm(q+vec3(uT*0.01,0,0));float lat=p.y+0.06*(warp-0.5)+0.02*fbm(p*20.);\nfloat bands=sin(lat*18.)*0.5+0.5;float bands2=sin(lat*47.+warp*3.)*0.5+0.5;\nvec3 deep=vec3(0.04,0.13,0.45),mid=vec3(0.13,0.33,0.85),light=vec3(0.36,0.6,1.);\nvec3 col=mix(deep,mid,bands*0.7+0.3*warp);col=mix(col,light,bands2*0.25*smoothstep(0.7,0.2,abs(p.y)));\ncol=mix(col,deep*0.8,smoothstep(0.55,0.9,abs(p.y))*0.6);\nvec3 sc=normalize(vec3(0.6,-0.35,0.72));float ds=length((p-sc)*vec3(1.,1.8,1.));float sw=fbm(p*14.+uT*0.02)*0.04;\ncol=mix(col,vec3(0.02,0.05,0.22),smoothstep(0.17+sw,0.1,ds));\nfloat rimc=smoothstep(0.24,0.17,ds)*smoothstep(0.12,0.17,ds);col=mix(col,vec3(0.85,0.92,1.),rimc*0.6*smoothstep(0.,1.,p.x-sc.x+0.3));\nfloat st=fbm(vec3(p.x*3.+uT*0.03,p.y*40.,p.z*3.));float streak=smoothstep(0.62,0.78,st)*smoothstep(0.08,0.,abs(p.y+0.28))+smoothstep(0.63,0.8,fbm(vec3(p.x*4.-uT*0.02,p.y*50.,p.z*4.)+5.))*smoothstep(0.06,0.,abs(p.y-0.45));\ncol=mix(col,vec3(0.95,0.97,1.),streak*0.9);\nvec3 n=normalize(vN);float d=dot(n,uSun);vec3 V=normalize(cameraPosition-vW);\nfloat limb=pow(max(dot(n,V),0.),0.4);\nvec3 lit=col*(0.015+1.25*max(d,0.))*limb;lit+=vec3(0.2,0.4,1.)*pow(1.-max(dot(n,V),0.),3.)*smoothstep(-0.2,0.4,d)*0.6;\ngl_FragColor=vec4(lit,1.);}\n\nATMOSPHERE HALO\n- SphereGeometry(1.08,96,96), ShaderMaterial: transparent, side BackSide, blending AdditiveBlending, depthWrite false, vertex VS. Fragment:\nuniform vec3 uSun;varying vec3 vN,vP,vW;void main(){vec3 n=normalize(vN);vec3 V=normalize(cameraPosition-vW);\nfloat rim=pow(clamp(dot(-n,V),0.,1.),5.);float s=smoothstep(-0.5,0.6,dot(n,uSun));gl_FragColor=vec4(vec3(0.25,0.5,1.)*rim*s*1.4,1.);}\n\nRINGS\n- RingGeometry(1.5,2.6,256,1), rotation.x = -Math.PI/2. ShaderMaterial: transparent, side DoubleSide, depthWrite false, blending AdditiveBlending.\n- Vertex: varying vec3 vP,vW;void main(){vP=position;vW=(modelMatrix*vec4(position,1.)).xyz;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}\n- Fragment (NOISE inserted where marked):\nuniform vec3 uSun;varying vec3 vP,vW;\n/* NOISE */\nvoid main(){float r=length(vP.xy);float a=atan(vP.y,vP.x);\nfloat g=exp(-pow((r-1.69)/0.012,2.))*0.5+exp(-pow((r-2.1)/0.02,2.))*0.35+exp(-pow((r-2.36)/0.01,2.))*0.9+smoothstep(2.1,2.3,r)*smoothstep(2.5,2.3,r)*0.12;\nfloat arcs=1.+2.5*smoothstep(0.55,0.75,n3(vec3(a*6.,0.,0.)))*exp(-pow((r-2.36)/0.012,2.));\nfloat dust=0.6+0.4*fbm(vec3(r*60.,a*3.,0.));\nfloat sh=1.;float tt=dot(vW,uSun);if(tt<0.){sh=smoothstep(0.95,1.05,length(vW-uSun*tt));}\ngl_FragColor=vec4(vec3(0.75,0.78,0.85)*g*arcs*dust*sh*0.6,1.);}\n\nMOONS (added to scene, not tilt)\n- moonMat(baseRGB, darkRGB, scale): ShaderMaterial with vertex VS. Fragment (NOISE inserted where marked; write numbers as floats like 4.0):\nuniform vec3 uSun;varying vec3 vN,vP,vW;\n/* NOISE */\nvoid main(){vec3 p=normalize(vP);float c=fbm(p*SCALE);float cr=smoothstep(0.55,0.6,fbm(p*SCALE*2.5+3.));vec3 col=mix(DARK,BASE,c)*(1.-cr*0.35);\ngl_FragColor=vec4(col*(0.01+1.2*max(dot(normalize(vN),uSun),0.)),1.);}\n- Triton: SphereGeometry(0.12,96,96), pinkish ice. Orbits BACKWARDS: angle a=-t*0.06+1.9, position (cos(a)*3.4, sin(a)*1.1, sin(a)*3.1).\n- Proteus: IcosahedronGeometry(0.05,24). Make it lumpy: scale each vertex by 1+0.25*sin(x*40)*cos(y*35)+0.15*sin(z*60), then computeVertexNormals(). Dark grey. Angle a=t*0.25+1.2, position (cos(a)*1.9, 0.1*sin(t*0.25), sin(a)*1.9), slow tumble.\n- Nereid: SphereGeometry(0.03,48,48), light grey. Position (cos(t*0.02+4)*6, sin(t*0.02)*0.8, sin(t*0.02+4)*4.5).\n\nSTARS\n- 8000 Points at distance 120 to 180 in random directions; for half of them multiply direction.y by 0.15 before normalizing (a faint Milky Way band). Colors setHSL(0.55+rand*0.2, 0.6, 0.55+rand*0.45). PointsMaterial size 0.35, vertexColors, transparent, opacity 0.9.\n\nLOOP (renderer.setAnimationLoop)\n- t = clock.getElapsedTime(); neptune.rotation.y = t*0.03-1.1; neptune uT = t; update moon positions; controls.update(); render.\n\nYOUR CHOICES (decide quickly, do not deliberate)\n1. Exact moon colors: Triton pinkish-white, Proteus near-black grey, Nereid neutral grey. Pick values you like.\n2. Add exactly ONE finishing touch from this list: (a) a 3-second intro where the camera glides in from distance 12 to its start position, (b) a small \"NEPTUNE\" label at the bottom center in thin white letters with wide spacing, (c) a few faint shooting-star streaks crossing the background.\n3. Name the variables however you want.\nEverything else must match the spec.\n\nOUTPUT FORMAT\n- Reply with exactly one markdown code block.\n- The first line of your reply must be ```html and the last line must be ```.\n- Put the full index.html inside it. No text before or after the block.";

const IDEAS = [
  {icon: "box", label: "A three.js scene in one HTML file",
   q: THREE_SCENE_PROMPT},
  {icon: "code", label: "Explain and improve some code",
   q: "Explain step by step what this code does, then suggest two improvements:\n\n```\n\n```"},
  {icon: "tool", label: "Plan and write a small tool",
   q: "Plan a small Python command-line tool that renames photos by the date they were taken. List the steps, then write it."},
  {icon: "thinking", label: "Explain a topic clearly",
   q: "Summarize the key ideas of mixture-of-experts language models for a curious engineer, in five short paragraphs."},
];
const useIdea = (q) => { S.draft = q; emit(); updateCtxMeter(); focusInput(); };

// a new chat: what are we building, the model that answers it, the box, and ideas to start from
function Greeting({phone}) {
  return html`<div class=${`greeting${phone ? " greeting--phone" : ""}`}>
    <h1>${uiText("What are we building today?")}</h1>
    <${ModelCard} phone=${phone}/>
    ${phone ? null : html`<${Composer} center/>`}
    <div class="ideas" role="list" aria-label="Ideas to start with">
      ${IDEAS.map((it) => html`<div role="listitem"><button type="button" class="idea" onClick=${() => useIdea(it.q)}>
        <${Icon} name=${it.icon}/><span>${uiText(it.label)}</span></button></div>`)}
    </div>
  </div>`;
}

// ------------------------------------------------------------------ the page
export function ChatPage() {
  const scroller = useRef(null);
  const [jump, setJump] = useState(false), [drop, setDrop] = useState(false);
  const empty = !S.current.messages.length && S.editIndex == null;
  const phone = isPhone();
  useEffect(() => {
    const s = scroller.current;
    chatView.el = s;
    // (the arrow: whenever the chat does not follow and the end is out of sight)
    chatView.onJump = () => setJump(!!s && S.current.messages.length > 0
      && s.scrollHeight - s.scrollTop - s.clientHeight > (chatView.follow && !chatView.held ? 120 : 8));
    return () => { if (chatView.el === s) chatView.el = null; };
  });
  useEffect(() => { scrollDown(true); }, [S.current]);
  // the chat follows a streaming answer down until its reader takes over - a wheel or a swipe up, or a finger (or the
  // mouse button) held on it - and again once they are back at the end or press the arrow.  (Only the reader's own
  // input stops it: a smooth scroll's first small steps used to count as "still at the end" and pulled it back down.)
  useEffect(() => {
    const s = scroller.current, gap = () => s.scrollHeight - s.scrollTop - s.clientHeight;
    const jump = () => { if (chatView.onJump) chatView.onJump(); };
    let downAt = 0, downTop = 0;
    const hold = () => { chatView.held = true; downAt = performance.now(); downTop = s.scrollTop; jump(); };
    const release = () => {
      if (!chatView.held) return;
      chatView.held = false;
      const tap = performance.now() - downAt < 350 && Math.abs(s.scrollTop - downTop) < 4;   // (a tap on a button)
      if (gap() < 8 || (tap && chatView.follow)) scrollDown(true);
      else { chatView.follow = false; jump(); }
    };
    const wheel = (e) => { if (e.deltaY < 0) { chatView.follow = false; jump(); } };
    const opts = {passive: true}, ends = ["touchend", "touchcancel", "mouseup"];
    s.addEventListener("wheel", wheel, opts);
    s.addEventListener("touchstart", hold, opts);
    s.addEventListener("mousedown", hold, opts);
    for (const t of ends) addEventListener(t, release, opts);
    return () => {
      s.removeEventListener("wheel", wheel, opts);
      s.removeEventListener("touchstart", hold, opts);
      s.removeEventListener("mousedown", hold, opts);
      for (const t of ends) removeEventListener(t, release, opts);
      chatView.held = false;
    };
  }, []);
  const onScroll = () => {
    const s = scroller.current, gap = s.scrollHeight - s.scrollTop - s.clientHeight;
    if (s.scrollTop < chatView.lastTop - 2 && gap >= 8) chatView.follow = false;             // moved up: keys, scrollbar
    else if (s.scrollTop > chatView.lastTop && gap < 8 && !chatView.held) chatView.follow = true;   // back down at the end
    chatView.lastTop = s.scrollTop;
    chatView.onJump();
  };
  const files = (e) => [...((e.dataTransfer || {}).types || [])].includes("Files");
  return html`<main class=${`chat${empty ? " chat--empty" : ""}`}
    onDragOver=${(e) => { if (!files(e)) return; e.preventDefault(); setDrop(true); }}
    onDragLeave=${(e) => { if (e.target === e.currentTarget || !e.currentTarget.contains(e.relatedTarget)) setDrop(false); }}
    onDrop=${(e) => { setDrop(false); if (!e.dataTransfer || !e.dataTransfer.files.length) return; e.preventDefault(); addFiles(e.dataTransfer.files); focusInput(); }}>
    <${Header} empty=${empty}/>
    <div class="chat__scroll" ref=${scroller} onScroll=${onScroll}>
      ${empty ? html`<${Greeting} phone=${phone}/>` : html`<${Thread}/>`}
    </div>
    ${jump && !empty ? html`<button type="button" class="jump" onClick=${() => scrollDown(true)} aria-label="Scroll to the latest">
      <${Icon} name="arrow-down" sm/></button>` : null}
    ${empty && !phone ? html`<p class="composer-note composer-note--foot">${note()}</p>` : html`<div class="chat__dock"><${Composer}/></div>`}
    ${drop ? html`<div class="drop" aria-hidden="true"><${Icon} name="attach" lg/><span>Drop files${S.health.images ? " or images" : ""} to attach them</span></div>` : null}
  </main>`;
}
