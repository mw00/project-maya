// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import {
  authHeaders,
  establishSession,
  isDisconnected,
  makeId,
  onDisconnect,
  readFileAsDataUrl,
  readFileAsText,
  requestJson,
  storeDel,
  storeGet,
  storeKeys,
  storeSet,
} from "./lib.js";
import { familyProfile, notify, pushToast, store } from "./state.js";
import { resetLocaleToAuto, t } from "./i18n.js";
import { refreshMetrics, refreshSavings } from "./server.js";

const DB_NAME = "maya-engine-chats";
const DB_VERSION = 1;
const DB_STORE = "chats";
const FALLBACK_KEY = "chats-fallback";
const STREAM_CKPT_PREFIX = "stream-ckpt.";

let dbHandle = null;
let dbUnavailable = false;
const activeStreams = new Map();
const pendingResumeChats = new Set();

function waitCancellable(ms, signal) {
  if (!signal) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }
  if (signal.aborted) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const onAbort = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal.removeEventListener("abort", onAbort);
      resolve();
    };
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      signal.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

function saveStreamCheckpoint(chatId, assistantMsg) {
  if (!assistantMsg || !assistantMsg.jobId) return;
  storeSet(STREAM_CKPT_PREFIX + chatId, {
    msgId: assistantMsg.id,
    jobId: assistantMsg.jobId,
    cursor: Number(assistantMsg.cursor || 0),
    content: String(assistantMsg.content || ""),
    reasoning: String(assistantMsg.reasoning || ""),
    tools: Array.isArray(assistantMsg.tools) ? assistantMsg.tools : [],
    usage: assistantMsg.usage || null,
    decodeTokS: assistantMsg.decodeTokS || null,
    decodeEstimated: Boolean(assistantMsg.decodeEstimated),
    finishReason: assistantMsg.finishReason || null,
    error: assistantMsg.error || null,
    notice: assistantMsg.notice || null,
    authRequired: Boolean(assistantMsg.authRequired),
    streamState: String(assistantMsg.streamState || (assistantMsg.streaming ? "streaming" : "interrupted")),
    streaming: Boolean(assistantMsg.streaming),
    updatedAt: Date.now(),
  });
}

function clearStreamCheckpoint(chatId) {
  storeDel(STREAM_CKPT_PREFIX + chatId);
}

onDisconnect(() => {
  pendingResumeChats.clear();
  for (const [chatId, entry] of activeStreams.entries()) {
    if (!entry) continue;
    entry.disconnected = true;
    entry.resumeAfterExit = false;
    if (entry.assistantMsg) {
      saveStreamCheckpoint(chatId, {
        ...entry.assistantMsg,
        streamState: "interrupted",
        streaming: false,
      });
    }
    try {
      entry.abort.abort();
    } catch (_err) {
      // Ignore abort errors.
    }
  }
});

if (typeof window !== "undefined") {
  const flushCheckpoints = () => {
    for (const [chatId, entry] of activeStreams.entries()) {
      if (entry && entry.assistantMsg) {
        saveStreamCheckpoint(chatId, entry.assistantMsg);
      }
    }
  };
  window.addEventListener("beforeunload", flushCheckpoints);
  window.addEventListener("pagehide", flushCheckpoints);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "hidden") flushCheckpoints();
  });
}

function openChatDb() {
  if (dbUnavailable || typeof window.indexedDB === "undefined") {
    dbUnavailable = true;
    return Promise.resolve(null);
  }
  if (dbHandle) return Promise.resolve(dbHandle);
  return new Promise((resolve) => {
    try {
      const req = window.indexedDB.open(DB_NAME, DB_VERSION);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(DB_STORE)) {
          db.createObjectStore(DB_STORE, { keyPath: "id" });
        }
      };
      req.onsuccess = () => {
        dbHandle = req.result;
        resolve(dbHandle);
      };
      req.onerror = () => {
        dbUnavailable = true;
        resolve(null);
      };
    } catch (_err) {
      dbUnavailable = true;
      resolve(null);
    }
  });
}

function slimChat(chat) {
  return {
    ...chat,
    messages: (chat.messages || []).map((m) => ({
      ...m,
      images: [],
    })),
  };
}

function persistFallback() {
  storeSet(FALLBACK_KEY, store.chats.slice(0, 30).map(slimChat));
}

export async function saveChat(chat) {
  chat.updatedAt = Date.now();
  const db = await openChatDb();
  if (!db) {
    persistFallback();
    return;
  }
  await new Promise((resolve) => {
    try {
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).put(chat);
      tx.oncomplete = () => resolve();
      tx.onerror = () => {
        persistFallback();
        resolve();
      };
    } catch (_err) {
      persistFallback();
      resolve();
    }
  });
}

async function removeChatFromDb(id) {
  const db = await openChatDb();
  if (!db) {
    persistFallback();
    return;
  }
  await new Promise((resolve) => {
    try {
      const tx = db.transaction(DB_STORE, "readwrite");
      tx.objectStore(DB_STORE).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
    } catch (_err) {
      resolve();
    }
  });
}

export async function loadChats() {
  const db = await openChatDb();
  let rows = [];
  if (db) {
    rows = await new Promise((resolve) => {
      try {
        const tx = db.transaction(DB_STORE, "readonly");
        const req = tx.objectStore(DB_STORE).getAll();
        req.onsuccess = () => resolve(Array.isArray(req.result) ? req.result : []);
        req.onerror = () => resolve([]);
      } catch (_err) {
        resolve([]);
      }
    });
  } else {
    const cached = storeGet(FALLBACK_KEY, []);
    rows = Array.isArray(cached) ? cached : [];
  }
  rows.sort((a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || (b.updatedAt || 0) - (a.updatedAt || 0));
  store.chats = rows;
  if (!store.activeChatId && rows.length) {
    store.activeChatId = rows[0].id;
  }
  for (const chat of rows) {
    const last = chat.messages?.at(-1);
    const ckpt = storeGet(STREAM_CKPT_PREFIX + chat.id, null);
    if (last && ckpt && ckpt.msgId === last.id && ckpt.jobId) {
      if ((ckpt.cursor || 0) >= (last.cursor || 0)) {
        last.jobId = ckpt.jobId;
        last.cursor = ckpt.cursor;
        last.content = ckpt.content;
        last.reasoning = ckpt.reasoning;
        if (Array.isArray(ckpt.tools)) last.tools = ckpt.tools;
        if (ckpt.usage) last.usage = ckpt.usage;
        last.decodeTokS = ckpt.decodeTokS || null;
        last.decodeEstimated = Boolean(ckpt.decodeEstimated);
        if (ckpt.finishReason) last.finishReason = ckpt.finishReason;
        if (ckpt.error) last.error = ckpt.error;
        if (ckpt.notice) last.notice = ckpt.notice;
        if (ckpt.authRequired) last.authRequired = true;
        if (ckpt.streamState) last.streamState = ckpt.streamState;
        if (ckpt.streaming || ckpt.streamState === "interrupted") {
          last.streaming = true;
        }
      }
    }
    const resumable = Boolean(last && (last.streaming || last.streamState === "interrupted"));
    if (!resumable || activeStreams.has(chat.id)) continue;
    if (last.jobId) {
      if (isDisconnected()) {
        last.streaming = false;
        last.streamState = "interrupted";
        continue;
      }
      last.streaming = true;
      runStream(chat, last);
    } else {
      last.streaming = false;
      last.streamState = "interrupted";
      last.notice = t("chat.interrupted");
      saveChat(chat);
    }
  }
  notify();
  return rows;
}

export function getActiveChat() {
  return store.chats.find((c) => c.id === store.activeChatId) || null;
}

export function createChat(title = "") {
  const model = (store.health && store.health.model) || "qwen4moe";
  const prof = familyProfile(model);
  const chat = {
    id: makeId("chat"),
    title: title || t("chat.new"),
    pinned: false,
    level: prof.defaultLevel,
    levelTouched: false,
    messages: [],
    createdAt: Date.now(),
    updatedAt: Date.now(),
  };
  store.chats = [chat, ...store.chats];
  store.activeChatId = chat.id;
  notify();
  saveChat(chat);
  return chat;
}

export function selectChat(chatId) {
  store.activeChatId = chatId;
  store.sidebarOpen = false;
  notify();
}

export async function togglePinChat(chatId) {
  const chat = store.chats.find((c) => c.id === chatId);
  if (!chat) return;
  chat.pinned = !chat.pinned;
  store.chats = [...store.chats].sort(
    (a, b) => (b.pinned ? 1 : 0) - (a.pinned ? 1 : 0) || (b.updatedAt || 0) - (a.updatedAt || 0)
  );
  notify();
  await saveChat(chat);
}

export async function renameChat(chatId, nextTitle) {
  const chat = store.chats.find((c) => c.id === chatId);
  if (!chat) return;
  const trimmed = String(nextTitle || "").trim();
  if (!trimmed) return;
  chat.title = trimmed.slice(0, 120);
  notify();
  await saveChat(chat);
}

export async function deleteChat(chatId) {
  cancelStream(chatId);
  store.chats = store.chats.filter((c) => c.id !== chatId);
  if (store.activeChatId === chatId) {
    store.activeChatId = store.chats.length ? store.chats[0].id : null;
  }
  notify();
  await removeChatFromDb(chatId);
}

export function setChatLevel(chatId, levelId) {
  const chat = store.chats.find((c) => c.id === chatId);
  if (!chat) return;
  chat.level = levelId;
  chat.levelTouched = true;
  notify();
  saveChat(chat);
}

export async function prepareAttachments(fileList) {
  const images = [];
  const texts = [];
  for (const file of Array.from(fileList || [])) {
    if (file.type && file.type.startsWith("image/")) {
      const dataUrl = await readFileAsDataUrl(file);
      images.push({ name: file.name, type: file.type, url: dataUrl });
    } else if (file.size <= 512 * 1024) {
      const content = await readFileAsText(file);
      texts.push({ name: file.name, content });
    } else {
      pushToast("warn", t("chat.skipped"), t("chat.limit", { file: file.name }));
    }
  }
  return { images, texts };
}

function buildWireMessages(chat, extraUserMsg = null) {
  const out = [];
  const sys = (store.sampling.system_prompt || "").trim();
  if (sys) {
    out.push({ role: "system", content: sys });
  }
  const list = extraUserMsg ? [...(chat.messages || []), extraUserMsg] : (chat.messages || []);
  for (const msg of list) {
    if (msg.role === "user" && msg.images && msg.images.length) {
      const parts = [];
      if (msg.content) {
        parts.push({ type: "text", text: msg.content });
      }
      for (const img of msg.images) {
        parts.push({ type: "image_url", image_url: { url: img.url } });
      }
      out.push({ role: "user", content: parts });
    } else {
      out.push({ role: msg.role, content: msg.content || "" });
    }
  }
  return out;
}

function buildRequestBody(chat, wireMessages, forTokenCount = false) {
  const model = (store.health && store.health.model) || "qwen4moe";
  const prof = familyProfile(model);
  const lvl = prof.levels.find((x) => x.id === chat.level) || prof.levels.find((x) => x.id === prof.defaultLevel);
  const s = store.sampling;
  const body = {
    model,
    messages: wireMessages,
    temperature: Number(s.temperature),
    top_p: Number(s.top_p),
    max_tokens: Math.max(1, Math.round(Number(s.max_tokens) || 4096)),
    enable_thinking: Boolean(lvl && lvl.enableThinking),
    reasoning_effort: lvl ? lvl.effort : "high",
  };
  if (Number(s.top_k) > 0) body.top_k = Math.round(Number(s.top_k));
  if (Number(s.min_p) > 0) body.min_p = Number(s.min_p);
  if (Number(s.repetition_penalty) && Number(s.repetition_penalty) !== 1) {
    body.repetition_penalty = Number(s.repetition_penalty);
  }
  if (Number(s.frequency_penalty)) body.frequency_penalty = Number(s.frequency_penalty);
  if (Number(s.presence_penalty)) body.presence_penalty = Number(s.presence_penalty);
  if (String(s.seed || "").trim() !== "") body.seed = Math.round(Number(s.seed));
  if (store.thinkBudget && store.thinkBudget.budget != null) {
    body.thinking_budget = Number(store.thinkBudget.budget);
  }
  if (store.mcpEnabled && store.health && store.health.mcp_tools) {
    body.maya_mcp = true;
  } else {
    body.maya_mcp = false;
  }
  if (!forTokenCount) {
    body.stream = true;
    body.stream_options = { include_usage: true };
    body.maya_resume = true;
    if (!chat.levelTouched && chat.level === prof.defaultLevel) {
      body.maya_level_default = true;
    }
  }
  return body;
}

export async function estimateChatTokens(chat, draftText, draftImages = []) {
  if (!chat && !draftText && !draftImages.length) {
    store.tokenPreview = null;
    notify();
    return null;
  }
  const baseChat = chat || { messages: [], level: "on" };
  const extra = (draftText || draftImages.length)
    ? { role: "user", content: draftText || "", images: draftImages }
    : null;
  const wireMessages = buildWireMessages(baseChat, extra);
  if (!wireMessages.length) {
    store.tokenPreview = null;
    notify();
    return null;
  }
  try {
    const res = await requestJson("api/tokens", {
      method: "POST",
      body: buildRequestBody(baseChat, wireMessages, true),
    });
    store.tokenPreview = res;
    notify();
    return res;
  } catch (_err) {
    return null;
  }
}

function recordToolEvent(assistantMsg, evt) {
  if (!Array.isArray(assistantMsg.tools)) {
    assistantMsg.tools = [];
  }
  assistantMsg.tools = [...assistantMsg.tools, evt];
}

// Monitor request IDs and resumable job IDs are independent. Never use aggregate
// throughput or a previous request's speed as the speed of an individual reply.
function trackDecode(msg, timing, frame) {
  if (frame.maya_request_id && timing.requestId !== frame.maya_request_id) {
    // A tool follow-up starts a new generation within the same completion.
    Object.assign(timing, {requestId: frame.maya_request_id, first: null, last: null, pieces: 0});
    msg.decodeTokS = null;
    msg.decodeEstimated = false;
  }
  if (timing.replay) return;
  const delta = frame.choices?.[0]?.delta;
  const text = delta?.reasoning_content || delta?.content;
  if (typeof text === "string" && text) {
    const now = performance.now();
    timing.first ??= now;
    timing.last = now;
    timing.pieces += 1;
    const row = timing.requestId && store.metrics?.live?.requests?.find((r) => r.id === timing.requestId);
    if (!store.metricsError && row?.state === "generating" && row.generated > 1 &&
        Number.isFinite(row.tok_s) && row.tok_s > 0) {
      msg.decodeTokS = row.tok_s;
      msg.decodeEstimated = false;
      return;
    }
    // Nonempty text deltas approximate tokens between samples. Exclude prefill,
    // role/tool frames and buffered replay, which can arrive in a single burst.
    const elapsed = now - timing.first;
    if (elapsed >= 100) {
      msg.decodeTokS = (timing.pieces - 1) * 1000 / elapsed;
      msg.decodeEstimated = true;
    }
  }
  const tokens = frame.usage?.completion_tokens;
  const span = timing.last - timing.first;
  if (Number.isFinite(tokens) && tokens > 0 && span >= 100) {
    msg.decodeTokS = tokens * 1000 / span;
    msg.decodeEstimated = true;
  }
}

async function refreshDecodeRate(chat, msg, timing) {
  const metrics = await refreshMetrics();
  if (msg.streamState !== "completed" || store.metricsError || !msg.usage ||
      !store.chats.includes(chat) || !chat.messages.includes(msg)) return;
  const history = metrics?.requests || [];
  const row = timing.requestId && history.find((item) => item.id === timing.requestId);
  if (row && row.output_tokens === msg.usage.completion_tokens && row.prompt_tokens === msg.usage.prompt_tokens &&
      Number.isFinite(row.decode_tok_s) && row.decode_tok_s > 0) {
    msg.decodeTokS = row.decode_tok_s;
    msg.decodeEstimated = false;
    notify();
    await saveChat(chat);
  }
}

function applyChunk(assistantMsg, parsed) {
  if (parsed.maya_job_id) {
    assistantMsg.jobId = parsed.maya_job_id;
  }
  if (parsed.maya_mcp) {
    recordToolEvent(assistantMsg, parsed.maya_mcp);
  }
  if (parsed.error && parsed.error.message) {
    assistantMsg.error = parsed.error.message;
  }
  if (parsed.usage) {
    assistantMsg.usage = parsed.usage;
  }
  const choice = Array.isArray(parsed.choices) ? parsed.choices[0] : null;
  if (!choice) return;
  const delta = choice.delta || {};
  if (typeof delta.reasoning_content === "string" && delta.reasoning_content) {
    assistantMsg.reasoning = (assistantMsg.reasoning || "") + delta.reasoning_content;
  }
  if (typeof delta.content === "string" && delta.content) {
    assistantMsg.content = (assistantMsg.content || "") + delta.content;
  }
  if (Array.isArray(delta.tool_calls)) {
    for (const tc of delta.tool_calls) {
      recordToolEvent(assistantMsg, {
        phase: "tool_call",
        id: tc.id || "",
        name: tc.function ? tc.function.name : "",
        arguments: tc.function ? tc.function.arguments : "",
      });
    }
  }
  if (choice.finish_reason) {
    assistantMsg.finishReason = choice.finish_reason;
  }
}

async function consumeSseStream(response, onPayload, signal) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    if (signal && signal.aborted) {
      reader.cancel().catch(() => {});
      break;
    }
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary = buffer.indexOf("\n\n");
    while (boundary !== -1) {
      const frame = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      for (const rawLine of frame.split("\n")) {
        const line = rawLine.trim();
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") {
          return true;
        }
        onPayload(JSON.parse(data));
      }
      boundary = buffer.indexOf("\n\n");
    }
  }
  return false;
}

export function isChatStreaming(chatId) {
  return activeStreams.has(chatId);
}

export function cancelStream(chatId) {
  pendingResumeChats.delete(chatId);
  const entry = activeStreams.get(chatId);
  if (!entry || entry.stopped) return;
  entry.stopped = true;
  entry.resumeAfterExit = false;
  // Keep the initial request alive until its job ID arrives so Stop reaches the engine.
  if (entry.jobId) {
    entry.abort.abort();
    stopJob(entry.jobId);
  }
  notify();
}

function stopJob(id) {
  requestJson("v1/maya/cancel", { method: "POST", body: { id } })
    .catch((err) => pushToast("warn", t("chat.cancelUnknown"), err.message));
}

export async function sendMessage(chat, text, attachments = { images: [], texts: [] }) {
  const target = chat || createChat();
  if (isChatStreaming(target.id)) return;
  const parts = [];
  if (text && text.trim()) parts.push(text.trim());
  for (const tf of (attachments.texts || [])) {
    parts.push("```" + tf.name + "\n" + tf.content + "\n```");
  }
  const combined = parts.join("\n\n");
  if (!combined && !(attachments.images && attachments.images.length)) {
    return;
  }

  if (target.messages.length === 0 && combined) {
    target.title = combined.replace(/\s+/g, " ").slice(0, 60);
  }

  const userMsg = {
    id: makeId("msg"),
    role: "user",
    content: combined,
    images: attachments.images || [],
    createdAt: Date.now(),
  };
  const assistantMsg = {
    id: makeId("msg"),
    role: "assistant",
    content: "",
    reasoning: "",
    tools: [],
    streaming: true,
    decodeTokS: null,
    createdAt: Date.now(),
  };

  target.messages = [...target.messages, userMsg];
  const wireMessages = buildWireMessages(target);
  const body = buildRequestBody(target, wireMessages, false);
  target.messages = [...target.messages, assistantMsg];
  return runStream(target, assistantMsg, body);
}

export function resumePendingStreams() {
  if (isDisconnected()) return 0;
  let resumed = 0;
  for (const chat of store.chats) {
    const last = chat.messages?.at(-1);
    if (!last || last.role !== "assistant" || !last.jobId) continue;
    const existing = activeStreams.get(chat.id);
    if (existing) {
      // A26: If an earlier disconnected/interrupted stream task is still unwinding
      // (for example during its retry backoff), mark it to schedule exactly ONE
      // resume as soon as it releases its activeStreams entry.
      if (!existing.stopped && (existing.disconnected || last.streamState === "interrupted" || last.authRequired)) {
        existing.resumeAfterExit = true;
        pendingResumeChats.add(chat.id);
        try {
          existing.abort.abort();
        } catch (_err) {
          // Ignore abort errors.
        }
        resumed += 1;
      }
      continue;
    }
    if (last.streamState === "interrupted" || last.authRequired) {
      pendingResumeChats.delete(chat.id);
      last.streaming = true;
      last.authRequired = false;
      last.notice = null;
      runStream(chat, last);
      resumed += 1;
    }
  }
  if (resumed > 0) notify();
  return resumed;
}

async function runStream(target, assistantMsg, body = null) {
  const abort = new AbortController();
  const timing = { first: null, last: null, pieces: 0, replay: !body };
  const state = {
    abort,
    jobId: assistantMsg.jobId,
    stopped: false,
    disconnected: false,
    resumeAfterExit: false,
    assistantMsg,
  };
  activeStreams.set(target.id, state);
  assistantMsg.streamState = "streaming";
  assistantMsg.notice = null;
  assistantMsg.authRequired = false;
  notify();

  // Keep the replay position on the same record as the text it describes.
  const onChunk = (parsed) => {
    // Successful live/replayed frame clears any transient reconnect notice while preserving genuine model errors (R3-10).
    assistantMsg.notice = null;
    assistantMsg.authRequired = false;
    applyChunk(assistantMsg, parsed);
    trackDecode(assistantMsg, timing, parsed);
    assistantMsg.cursor = (assistantMsg.cursor || 0) + 1;
    if (!state.jobId && assistantMsg.jobId) {
      state.jobId = assistantMsg.jobId;
    }
    // Synchronously checkpoint cursor + text + finishReason together so page refresh resumes accurately (R3-10).
    saveStreamCheckpoint(target.id, assistantMsg);
    if (assistantMsg.cursor === 1 || assistantMsg.cursor % 8 === 0) {
      saveChat(target);
    }
    notify();
  };

  let terminalReached = false;
  let renewedAuth = false;
  try {
    let response;
    if (body) {
      await saveChat(target);
      if (state.stopped || state.disconnected) return;
      response = await fetch("v1/chat/completions", {
        method: "POST",
        headers: authHeaders(true),
        body: JSON.stringify(body),
        signal: abort.signal,
        credentials: "same-origin",
      });
      if ((response.status === 401 || response.status === 403) && !renewedAuth && !isDisconnected() && !state.disconnected) {
        renewedAuth = true;
        try {
          await establishSession("");
        } catch (_renewErr) {
          const authErr = new Error(t("chat.authExpired"));
          authErr.authRequired = true;
          throw authErr;
        }
        if (isDisconnected() || state.disconnected) return;
        response = await fetch("v1/chat/completions", {
          method: "POST",
          headers: authHeaders(true),
          body: JSON.stringify(body),
          signal: abort.signal,
          credentials: "same-origin",
        });
      }
      if (response.status === 401 || response.status === 403) {
        const authErr = new Error(t("chat.authExpired"));
        authErr.authRequired = true;
        throw authErr;
      }
      if (!response.ok) {
        const error = await response.json().catch(() => null);
        const reqErr = new Error(error?.error?.message || "HTTP " + response.status);
        reqErr.terminal = true;
        throw reqErr;
      }
      state.jobId = response.headers.get("X-Maya-Job-Id");
      if (state.stopped) {
        if (state.jobId) stopJob(state.jobId);
        abort.abort();
        return;
      }
      if (state.jobId) {
        assistantMsg.jobId = state.jobId;
        saveStreamCheckpoint(target.id, assistantMsg);
        await saveChat(target);
      }
    }

    // A network failure may reject read() or end the response without a final frame.
    for (let attempt = 0; !state.stopped && !state.disconnected; attempt += 1) {
      try {
        if (!response) {
          timing.replay = true;
          assistantMsg.decodeTokS = null;
          if (isDisconnected() || state.disconnected) {
            state.disconnected = true;
            break;
          }
          response = await fetch(
            "v1/maya/stream?id=" + encodeURIComponent(state.jobId) + "&from=" + (assistantMsg.cursor || 0),
            { headers: authHeaders(), signal: abort.signal, credentials: "same-origin" }
          );
          if ((response.status === 401 || response.status === 403) && !renewedAuth && !isDisconnected() && !state.disconnected) {
            renewedAuth = true;
            try {
              await establishSession("");
            } catch (_renewErr) {
              const authErr = new Error(t("chat.authExpired"));
              authErr.authRequired = true;
              throw authErr;
            }
            if (isDisconnected() || state.disconnected) {
              state.disconnected = true;
              break;
            }
            response = await fetch(
              "v1/maya/stream?id=" + encodeURIComponent(state.jobId) + "&from=" + (assistantMsg.cursor || 0),
              { headers: authHeaders(), signal: abort.signal, credentials: "same-origin" }
            );
          }
        }
        if (response.status === 401 || response.status === 403) {
          const authErr = new Error(t("chat.authExpired"));
          authErr.authRequired = true;
          throw authErr;
        }
        if (response.status === 410) {
          assistantMsg.streamState = "expired";
          const expErr = new Error(t("chat.streamExpired"));
          expErr.terminal = true;
          throw expErr;
        }
        if (response.status === 404) {
          assistantMsg.streamState = "expired";
          const nfErr = new Error(t("chat.streamMissing"));
          nfErr.terminal = true;
          throw nfErr;
        }
        if (!response.ok) throw new Error(t("chat.resume", { status: response.status }));
        // Successful HTTP 200 reconnect clears any prior transient connection notice (R3-10).
        assistantMsg.notice = null;
        assistantMsg.authRequired = false;
        if (await consumeSseStream(response, onChunk, abort.signal)) {
          terminalReached = true;
          assistantMsg.notice = null;
          assistantMsg.authRequired = false;
          assistantMsg.streamState = assistantMsg.error ? "failed" : "completed";
          break;
        }
        if (state.stopped || state.disconnected) break;
        assistantMsg.streamState = "interrupted";
        throw new Error(t("chat.lost"));
      } catch (err) {
        if (state.stopped || state.disconnected || err?.terminal || err?.authRequired || !state.jobId || attempt >= 3) throw err;
        assistantMsg.notice = t("chat.reconnecting");
        notify();
        response = null;
        await waitCancellable(400 * 2 ** attempt, abort.signal);
        if (state.stopped || state.disconnected) break;
      }
    }
  } catch (err) {
    if (state.stopped) {
      assistantMsg.streamState = "cancelled";
      assistantMsg.notice = null;
      terminalReached = true;
    } else if (state.disconnected) {
      assistantMsg.streamState = "interrupted";
      assistantMsg.notice = t("chat.disconnected");
    } else if (err && err.authRequired) {
      assistantMsg.streamState = "interrupted";
      assistantMsg.authRequired = true;
      assistantMsg.notice = err.message || t("chat.authExpired");
      pushToast("warn", t("chat.authRequired"), assistantMsg.notice);
    } else if (err && err.name !== "AbortError") {
      if (err.terminal) {
        terminalReached = true;
        if (!assistantMsg.streamState || assistantMsg.streamState === "streaming") {
          assistantMsg.streamState = "failed";
        }
        assistantMsg.error = err.message || String(err);
        pushToast("error", t("chat.failed"), assistantMsg.error);
      } else {
        // Transient transport failure: record as notice (NEVER as a permanent model error, R3-10).
        assistantMsg.streamState = "interrupted";
        assistantMsg.notice = err.message || String(err);
        pushToast("warn", t("chat.interruptedTitle"), assistantMsg.notice);
      }
    }
  } finally {
    if (state.stopped) {
      assistantMsg.streamState = "cancelled";
      terminalReached = true;
    } else if (state.disconnected && !terminalReached) {
      assistantMsg.streamState = "interrupted";
      if (!assistantMsg.notice) {
        assistantMsg.notice = t("chat.disconnected");
      }
    }
    const keepResumable = !terminalReached && assistantMsg.streamState === "interrupted" && Boolean(assistantMsg.jobId);
    const shouldResumeOnce =
      keepResumable &&
      !state.stopped &&
      !isDisconnected() &&
      (state.resumeAfterExit || pendingResumeChats.has(target.id));
    pendingResumeChats.delete(target.id);
    assistantMsg.streaming = false;
    activeStreams.delete(target.id);
    if (terminalReached || assistantMsg.streamState === "expired" || assistantMsg.streamState === "failed" || assistantMsg.streamState === "completed") {
      clearStreamCheckpoint(target.id);
    } else if (keepResumable) {
      // Persist resumable interrupted checkpoint so refresh or reconnect resumes from exact cursor (P1-S5/R3-10).
      saveStreamCheckpoint(target.id, { ...assistantMsg, streamState: "interrupted", streaming: false });
    } else {
      saveStreamCheckpoint(target.id, assistantMsg);
    }
    notify();
    if (store.chats.includes(target)) await saveChat(target);
    refreshDecodeRate(target, assistantMsg, timing);
    refreshSavings();
    if (shouldResumeOnce && !isDisconnected() && !activeStreams.has(target.id) && store.chats.includes(target)) {
      queueMicrotask(() => {
        if (isDisconnected() || activeStreams.has(target.id) || !store.chats.includes(target)) return;
        const latest = target.messages?.at(-1);
        if (!latest || latest.id !== assistantMsg.id || !latest.jobId) return;
        if (latest.streamState !== "interrupted" && !latest.authRequired) return;
        latest.streaming = true;
        latest.authRequired = false;
        latest.notice = null;
        runStream(target, latest);
      });
    }
  }
}

export async function regenerateLast(chat) {
  if (!chat || !chat.messages.length || isChatStreaming(chat.id)) return;
  const msgs = [...chat.messages];
  if (msgs[msgs.length - 1].role === "assistant") {
    msgs.pop();
  }
  const lastUser = msgs.pop();
  if (!lastUser || lastUser.role !== "user") return;
  chat.messages = msgs;
  notify();
  await sendMessage(chat, lastUser.content, { images: lastUser.images || [], texts: [] });
}

export async function clearAllBrowserData() {
  for (const chatId of Array.from(activeStreams.keys())) {
    cancelStream(chatId);
  }
  store.chats = [];
  store.activeChatId = null;
  const db = await openChatDb();
  if (db) {
    await new Promise((resolve) => {
      try {
        const tx = db.transaction(DB_STORE, "readwrite");
        tx.objectStore(DB_STORE).clear();
        tx.oncomplete = () => resolve();
        tx.onerror = () => resolve();
      } catch (_err) {
        resolve();
      }
    });
  }
  for (const k of storeKeys("")) {
    if (k !== "theme" && k !== "scheme") {
      storeDel(k);
    }
  }
  await resetLocaleToAuto();
  notify();
  pushToast("info", t("chat.cleared"), t("chat.clearedDetail"));
}
