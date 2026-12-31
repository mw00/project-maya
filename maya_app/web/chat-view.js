// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useLayoutEffect, useMemo, useRef, useState } from "./preact.js";
import { copyText, debounce, fmtTokens } from "./lib.js";
import { t } from "./i18n.js";
import { familyProfile, pushToast, setActiveView, useStore } from "./state.js";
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
import { Badge, Button, EmptyState } from "./ui.js";

function formatToolPhase(phase) {
  if (phase === "call" || phase === "tool_call") return t("mcp.call");
  if (phase === "result") return t("mcp.result");
  if (phase === "error") return t("mcp.failed");
  return phase || "";
}

function MessageCard({ msg, onRegenerate, isLast }) {
  const isUser = msg.role === "user";
  const showRate = Number.isFinite(msg.decodeTokS) && msg.decodeTokS > 0;

  return html`
    <article class=${"me-msg" + (isUser ? " me-msg-user" : "")}>
      <div class="me-msg-head">
        <strong>${!isUser && html`<img src="web/icon-32.png" alt="" />`}${isUser ? t("chat.you") : "MayaEngine"}</strong>
        <div class="me-row">
          ${msg.usage ? html`
            <span>${t("monitor.io", { input: fmtTokens(msg.usage.prompt_tokens), output: fmtTokens(msg.usage.completion_tokens) })}</span>
          ` : null}
          ${msg.content ? html`
            <${Button}
              variant="ghost"
              size="sm"
              icon="copy"
              title=${t("chat.copy")}
              onClick=${() => copyText(msg.content).then(() => pushToast("info", t("copy.done"), "")).catch(() => pushToast("error", t("copy.failed")))}
            />
          ` : null}
          ${(!isUser && isLast && !msg.streaming) ? html`
            <${Button}
              variant="ghost"
              size="sm"
              icon="refresh"
              title=${t("chat.again")}
              onClick=${onRegenerate}
            />
          ` : null}
        </div>
      </div>

      ${(msg.images && msg.images.length) ? html`
        <div class="me-thumbs">
          ${msg.images.map((img, idx) => html`
            <div key=${idx} class="me-thumb">
              <img src=${img.url} alt=${img.name || t("chat.image")} />
            </div>
          `)}
        </div>
      ` : null}

      ${msg.reasoning ? html`
        <details class="me-reason" open=${Boolean(msg.streaming && !msg.content)}>
          <summary>${msg.streaming && !msg.content ? t("chat.thinking") : t("chat.reasoning")}</summary>
          <div class="me-reason-body">${msg.reasoning}</div>
        </details>
      ` : null}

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

      ${msg.content ? html`<${MarkdownView} text=${msg.content} />` : (
        msg.streaming ? html`<span class="me-muted">${t("chat.generating")}</span>` : null
      )}
      ${!isUser && (msg.streaming || (msg.streamState === "completed" && msg.decodeTokS !== undefined)) ? html`
        <div class="me-row me-token-count" style=${{ visibility: showRate ? "visible" : "hidden", whiteSpace: "nowrap" }}>
          <${Badge} tone=${msg.streaming ? "accent" : "default"}>
            ${showRate ? (msg.decodeEstimated ? "≈" : "") + msg.decodeTokS.toFixed(1) + " tok/s" : "\u00a0"}
          </${Badge}>
        </div>
      ` : null}
    </article>
  `;
}

export function ChatView() {
  const s = useStore();
  const chat = getActiveChat();
  const [draft, setDraft] = useState("");
  const [images, setImages] = useState([]);
  const [texts, setTexts] = useState([]);
  const scrollRef = useRef(null);
  const fileRef = useRef(null);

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
  }, [chat?.id, chat?.messages.length]);

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (el && follow.current) el.scrollTop = el.scrollHeight;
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

  const maxCtx = (s.health && s.health.max_context) || (s.contextInfo && s.contextInfo.max_context) || 0;
  const tokUsed = streaming ? null : s.tokenPreview?.tokens;

  return html`
    <div class="me-chat-pane">
      <div class="me-chat-scroll" ref=${scrollRef} role="region" aria-label=${t("chat.region")} tabindex="0"
        onScroll=${({ currentTarget: el }) => { follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48; }}>
        <div class="me-chat-thread">
          ${(!chat || !chat.messages.length) ? html`
            <${EmptyState}
              icon="chat"
              title=${offline ? t("chat.noConnection") : t("chat.welcome")}
              detail=${offline ? t("chat.offlineHint") : t("chat.hint")}
              action=${offline && html`<${Button} onClick=${() => setActiveView("models")}>${t("chat.models")}</${Button}>`}
            />
          ` : chat.messages.map((m, idx) => html`
            <${MessageCard}
              key=${m.id}
              msg=${m}
              isLast=${idx === chat.messages.length - 1}
              onRegenerate=${() => regenerateLast(chat)}
            />
          `)}
        </div>
      </div>

      <div class="me-composer-wrap">
        <div class="me-composer">
          <div class="me-composer-bar">
            <select
              class="me-select"
              aria-label=${t("chat.mode")}
              value=${activeLevel}
              onChange=${(ev) => {
                const target = chat || createChat();
                setChatLevel(target.id, ev.target.value);
              }}
            >
              ${prof.levels.map((lvl) => html`
                <option key=${lvl.id} value=${lvl.id}>${t(lvl.labelKey)}</option>
              `)}
            </select>

            ${(s.mcpEnabled && s.health && s.health.mcp_tools) ? html`
              <${Badge} tone="sky" dot="sky">MCP</${Badge}>
            ` : null}

            <div class="me-spacer"></div>

            ${tokUsed != null ? html`
              <span class="me-muted me-token-count">
                ${t("format.tokens", { count: fmtTokens(tokUsed) + (maxCtx ? " / " + fmtTokens(maxCtx) : "") })}
              </span>
            ` : null}
          </div>

          ${(images.length > 0 || texts.length > 0) ? html`
            <div class="me-thumbs">
              ${images.map((img, idx) => html`
                <div key=${"i-" + idx} class="me-thumb" title=${img.name}>
                  <img src=${img.url} alt=${img.name} />
                </div>
              `)}
              ${texts.map((tf, idx) => html`
                <${Badge} key=${"t-" + idx} tone="accent">${tf.name}</${Badge}>
              `)}
              <${Button}
                variant="ghost"
                size="sm"
                icon="close"
                onClick=${() => { setImages([]); setTexts([]); }}
              >
                ${t("chat.clear")}
              </${Button}>
            </div>
          ` : null}

          <div class="me-composer-input-row">
            <input
              ref=${fileRef}
              type="file"
              multiple
              accept="image/*,.txt,.md,.json,.py,.js,.ts,.c,.cpp,.h,.css,.html"
              class="me-file-input-hidden"
              onChange=${handleFiles}
            />
            <${Button}
              variant="default"
              size="icon"
              icon="paperclip"
              title=${t("chat.attach")}
              disabled=${streaming}
              onClick=${() => fileRef.current && fileRef.current.click()}
            />
            <textarea
              class="me-textarea me-composer-box"
              rows="1"
              aria-label=${t("chat.label")}
              placeholder=${offline ? t("chat.offline") : t("chat.placeholder")}
              value=${draft}
              onInput=${(ev) => setDraft(ev.target.value)}
              onKeyDown=${handleKeyDown}
            ></textarea>
            ${streaming ? html`
              <${Button}
                variant="danger"
                icon="stop"
                aria-label=${t("chat.stopLabel")} title=${t("chat.stopLabel")}
                onClick=${() => chat && cancelStream(chat.id)}
              >
                <span>${t("chat.stop")}</span>
              </${Button}>
            ` : html`
              <${Button}
                variant="primary"
                icon="send"
                aria-label=${t("chat.sendLabel")} title=${t("chat.sendLabel")}
                disabled=${offline || (!draft.trim() && !images.length && !texts.length)}
                onClick=${handleSend}
              >
                <span>${t("chat.send")}</span>
              </${Button}>
            `}
          </div>
        </div>
      </div>
    </div>
  `;
}
