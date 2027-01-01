// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useLayoutEffect, useMemo, useRef, useState } from "./preact.js";
import { copyText, debounce, fmtContext, fmtRate, fmtTokens } from "./lib.js";
import { t } from "./i18n.js";
import { familyProfile, pushToast, setActiveView, setMcpEnabled, useStore } from "./state.js";
import {
  cancelStream,
  createChat,
  estimateChatTokens,
  getActiveChat,
  isChatStreaming,
  prepareAttachments,
  regenerateLast,
  sendMessage,
  setChatLevel,
} from "./chats.js";
import { MarkdownView } from "./md.js";
import { Badge, Button, FamilyLogo, Icon, ModelStatus } from "./ui.js";

function formatToolPhase(phase) {
  if (phase === "call" || phase === "tool_call") return t("mcp.call");
  if (phase === "result") return t("mcp.result");
  if (phase === "error") return t("mcp.failed");
  return phase || "";
}

function MessageCard({ msg, onRegenerate, isLast }) {
  const isUser = msg.role === "user";
  const showRate = msg.streamState !== "cancelled" && Number.isFinite(msg.decodeTokS) && msg.decodeTokS > 0;

  const thinking = msg.streaming && !msg.content;
  const copy = msg.content && html`
    <${Button} variant="ghost" size="icon" icon="copy" title=${t("chat.copy")}
      onClick=${() => copyText(msg.content).then(() => pushToast("info", t("copy.done")))
        .catch(() => pushToast("error", t("copy.failed")))} />
  `;
  const content = msg.content && html`<${MarkdownView} text=${msg.content} />`;

  if (isUser) return html`
    <article class="you" aria-label=${t("chat.you")}>
      ${msg.images?.length > 0 && html`<div class="you__files">
        ${msg.images.map((img, idx) => html`<img key=${idx} src=${img.url} alt=${img.name || t("chat.image")} />`)}
      </div>`}
      ${content && html`<div class="you__bubble">${content}</div>`}
      <div class="you__actions">${copy}</div>
    </article>
  `;

  return html`
    <article class="answer" aria-label="MayaEngine">
      ${msg.reasoning && html`
        <details class=${thinking ? "think is-live" : "think"} open=${thinking}>
          <summary><span class="think__title">${t(thinking ? "chat.thinking" : "chat.reasoning")}</span>
            <${Icon} name="chevron" className="chev" /></summary>
          <div class="think__body">${msg.reasoning}</div>
        </details>
      `}

      ${(msg.tools && msg.tools.length) ? msg.tools.map((tool, idx) => html`
        <div key=${idx} class="me-tool-card">
          <strong>${t("chat.tool", { name: tool.name || "mcp" })}</strong>
          ${tool.phase ? html` <span class="me-muted">(${formatToolPhase(tool.phase)})</span>` : null}
          ${tool.truncated ? html` <${Badge} tone="warn">${t("mcp.capped")}</${Badge}>` : null}
          ${tool.content ? html`<div class="me-mono">${String(tool.content).slice(0, 400)}</div>` : null}
          ${tool.error ? html`<div class="me-muted">${t("common.error", { error: tool.error })}</div>` : null}
        </div>
      `) : null}

      ${msg.notice ? html`
        <${Badge} tone="warn" dot="warn">${msg.notice}</${Badge}>
      ` : null}

      ${msg.error ? html`
        <${Badge} tone="danger" dot="danger">${msg.error}</${Badge}>
      ` : null}

      ${content || (thinking && !msg.reasoning && html`<span class="me-muted">${t("chat.generating")}</span>`)}
      <div class=${msg.streaming ? "answer__live" : "answer__actions"}>
        ${msg.streaming ? html`<span class="answer__live-dot"></span>` : copy}
        ${isLast && !msg.streaming && html`
          <${Button} variant="ghost" size="icon" icon="refresh" title=${t("chat.again")} onClick=${onRegenerate} />
        `}
        ${showRate && html`<strong class="answer__rate">${msg.decodeEstimated ? "≈" : ""}${fmtRate(msg.decodeTokS)}</strong>`}
        ${msg.usage && html`<span class="answer__meta">${t("monitor.io", {
          input: fmtTokens(msg.usage.prompt_tokens), output: fmtTokens(msg.usage.completion_tokens)
        })}</span>`}
      </div>
    </article>
  `;
}

const IDEAS = [
  ["box", "chat.ideaScene"],
  ["code", "chat.ideaCode"],
  ["tool", "chat.ideaTool"],
];

function ActiveModel({ s, offline }) {
  const model = s.health?.model;
  const context = s.metrics?.max_context || s.contextInfo?.context || s.contextInfo?.max_context;
  const lastRate = s.metrics?.requests?.[0]?.decode_tok_s;
  return html`
    <section class="model-card" aria-label=${t("common.model")}>
      <${FamilyLogo} model=${model} />
      <div class="model-card__text">
        <div class="model-card__name">
          <b>${model ? familyProfile(model).label : "MayaEngine"}</b>
          <${ModelStatus} health=${s.health} />
        </div>
        <div class="model-card__facts">
          ${offline ? t("chat.offlineHint") : html`
            ${context > 0 && html`<span>${t("monitor.context", { context: fmtContext(context) })}</span>`}
            ${lastRate > 0 && html`<span>${t("chat.latest")}<b>${fmtRate(lastRate)}</b></span>`}
            ${s.health?.quant && html`<span class="model-quant">${s.health.quant}</span>`}
          `}
        </div>
      </div>
      <${Button} size="sm" icon="swap" title=${t("chat.switchModel")} aria-label=${t("chat.switchModel")}
        onClick=${() => setActiveView("models")}><span>${t("chat.switchModel")}</span></${Button}>
    </section>
  `;
}

export function ChatView({ mobile }) {
  const s = useStore();
  const chat = getActiveChat();
  const [draft, setDraft] = useState("");
  const [images, setImages] = useState([]);
  const [texts, setTexts] = useState([]);
  const scrollRef = useRef(null);
  const fileRef = useRef(null);
  const inputRef = useRef(null);
  const [jump, setJump] = useState(false);
  const [tall, setTall] = useState(false);
  const empty = !chat?.messages.length;
  const hasFiles = images.length + texts.length > 0;
  const center = empty && !mobile;

  useLayoutEffect(() => {
    const input = inputRef.current;
    if (!input) return;
    input.style.height = "auto";
    input.style.height = input.scrollHeight + "px";
    setTall(input.scrollHeight > 48);
  }, [draft, center, hasFiles]);

  const modelName = (s.health && s.health.model) || "qwen4moe";
  const prof = familyProfile(modelName);
  const activeLevel = prof.levels.find((lvl) => lvl.id === chat?.level)?.id || prof.defaultLevel;
  const offline = s.health && !s.health.running && !s.health.lazy_load && !s.health.loading;
  const follow = useRef(true);
  const streaming = chat ? isChatStreaming(chat.id) : false;

  const scheduleTokenCount = useMemo(
    () => debounce((c, txt, imgs) => estimateChatTokens(c, txt, imgs), 400),
    []
  );

  useEffect(() => {
    if (!streaming) scheduleTokenCount(chat, draft, images);
  }, [chat ? chat.id : "", chat ? chat.messages.length : 0, draft, images.length, streaming]);

  useLayoutEffect(() => {
    follow.current = true;
    setJump(false);
  }, [chat?.id, chat?.messages.length]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && !empty && follow.current) el.scrollTop = el.scrollHeight;
  }, [chat?.id, chat?.messages.length, chat?.messages.at(-1)?.content, chat?.messages.at(-1)?.reasoning, streaming]);

  const handleSend = async () => {
    if (streaming || offline) return;
    if (!draft.trim() && !images.length && !texts.length) return;
    const target = chat || createChat();
    const sendText = draft;
    const sendImgs = images;
    const sendTxts = texts;
    setDraft("");
    setImages([]);
    setTexts([]);
    await sendMessage(target, sendText, { images: sendImgs, texts: sendTxts });
  };

  const handleKeyDown = (ev) => {
    if (ev.key === "Escape" && streaming) cancelStream(chat.id);
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      handleSend();
    }
  };

  const handleFiles = async (ev) => {
    const picked = await prepareAttachments(ev.target.files).catch((err) => {
      pushToast("error", t("chat.read"), err.message);
      return { images: [], texts: [] };
    });
    if (picked.images.length) setImages((prev) => [...prev, ...picked.images]);
    if (picked.texts.length) setTexts((prev) => [...prev, ...picked.texts]);
    ev.target.value = "";
  };

  const composer = html`
    <div class="composer-wrap">
      <div class=${"composer" + (hasFiles || tall ? " is-tall" : "")}>
        ${hasFiles && html`
          <div class="composer__files">
            ${[...images, ...texts].map((file, idx) => html`
              <span key=${idx} class="chip--file" title=${file.name}>
                ${file.url ? html`<img src=${file.url} alt="" />` : html`<${Icon} name="attach" />`}
                <span class="chip__name">${file.name}</span>
                <button type="button" class="chip__x" aria-label=${t("common.delete") + " " + file.name}
                  onClick=${() => file.url ? setImages(images.filter((f) => f !== file)) : setTexts(texts.filter((f) => f !== file))}>
                  <${Icon} name="close" />
                </button>
              </span>
            `)}
            <${Button} variant="ghost" size="sm" onClick=${() => { setImages([]); setTexts([]); }}>
              ${t("chat.clear")}
            </${Button}>
          </div>
        `}
        <input ref=${fileRef} type="file" multiple class="me-file-input-hidden" onChange=${handleFiles}
          accept="image/*,.txt,.md,.json,.py,.js,.ts,.c,.cpp,.h,.css,.html" />
        <button type="button" class="composer__plus icon-btn icon-btn--round"
          title=${t("chat.attach")} aria-label=${t("chat.attach")} disabled=${streaming}
          onClick=${() => fileRef.current?.click()}><${Icon} name="plus" large /></button>
        <textarea ref=${inputRef} class="composer__input" rows="1"
          aria-label=${t("chat.label")} placeholder=${t(offline ? "chat.offline" : "chat.placeholder")}
          value=${draft} onInput=${(ev) => setDraft(ev.target.value)} onKeyDown=${handleKeyDown}></textarea>
        <div class="composer__tools">
          ${s.health?.mcp_tools && html`
            <button type="button" class="think-chip mcp-chip" role="switch" aria-checked=${String(s.mcpEnabled)}
              aria-label=${t("mcp.label")} title=${t("mcp.label")} onClick=${() => setMcpEnabled(!s.mcpEnabled)}>
              <${Icon} name="tool" /><span>MCP</span>
            </button>
          `}
          <label class="think-chip" title=${t("chat.mode")}>
            <${Icon} name="gauge" />
            <select aria-label=${t("chat.mode")} value=${activeLevel}
              onChange=${(ev) => setChatLevel((chat || createChat()).id, ev.target.value)}>
              ${prof.levels.map((lvl) => html`<option key=${lvl.id} value=${lvl.id}>${t(lvl.labelKey)}</option>`)}
            </select>
          </label>
          ${streaming ? html`
            <button type="button" class="send" aria-label=${t("chat.stopLabel")} title=${t("chat.stopLabel")}
              onClick=${() => cancelStream(chat.id)}><${Icon} name="stop" /></button>
          ` : html`
            <button type="button" class="send" aria-label=${t("chat.sendLabel")} title=${t("chat.sendLabel")}
              disabled=${offline || (!draft.trim() && !hasFiles)} onClick=${handleSend}><${Icon} name="arrow-up" /></button>
          `}
        </div>
      </div>
    </div>
  `;

  return html`
    <div class="chat">
      <div class="chat__scroll" ref=${scrollRef} role="region" aria-label=${t("chat.region")} tabindex="0"
        onScroll=${({ currentTarget: el }) => {
          follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48;
          setJump(!follow.current);
        }}>
        ${empty ? html`
          <div class="greeting">
            <h1>${t(offline ? "chat.noConnection" : "chat.welcome")}</h1>
            <${ActiveModel} s=${s} offline=${offline} />
            ${center && composer}
            <div class="ideas">
              ${IDEAS.map(([icon, key]) => html`
                <button key=${key} type="button" class="idea" onClick=${() => {
                  setDraft(t(key) + " ");
                  inputRef.current?.focus();
                }}>
                  <${Icon} name=${icon} /><span>${t(key)}</span>
                </button>
              `)}
            </div>
          </div>
        ` : html`
          <div class="thread">
            ${chat.messages.map((m, idx) => html`
              <${MessageCard} key=${m.id} msg=${m} isLast=${idx === chat.messages.length - 1}
                onRegenerate=${() => regenerateLast(chat)} />
            `)}
          </div>
        `}
      </div>
      ${!center && html`
        <div class="chat__dock">
          ${jump && !empty && html`
            <button type="button" class="jump icon-btn" aria-label=${t("chat.jump")}
              onClick=${() => { scrollRef.current.scrollTop = scrollRef.current.scrollHeight; }}>
              <${Icon} name="arrow-down" />
            </button>
          `}
          ${composer}
        </div>
      `}
      <p class="composer-note">${t("chat.hint")}</p>
    </div>
  `;
}
