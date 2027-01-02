// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// maya_app/web/sidebar.js - the sidebar (new chat, search, Models, Monitor, Settings; the chats: pinned, in folders, then by day;
// the model's status and what it saved against its API), a chat's ⋯ menu, and the search dialog.
import {t, uiText} from "./i18n.js";
import {savingsView} from "./server.js";
import {modelName} from "./state.js";
import {html, useEffect, useLayoutEffect, useMemo, useRef, useState} from "./preact.js";
import {MOD, SUPPORT_URL, api, ctxfmt, dayGroup, fmt, isPhone, relTime, store} from "./lib.js";
import {S, confirmDialog, emit, toast} from "./state.js";
import {chatInstructions, chatTitle, deleteChat, exportChat, moveToFolder, newChat, newFolder, openChat, pinChat,
        renameChat, renameFolder, deleteFolder, toggleFolder} from "./chats.js";
import {Icon, Kbd, MayaMark, Menu, MenuItem, MenuLabel, MenuSep, ModelLogo, trapTab, useDismiss} from "./ui.js";

export const showView = (v) => { S.view = v; S.drawer = false; emit(); };
export const openSettings = (section = "general") => { S.settings = section; S.drawer = false; emit(); };
export const setSide = (open) => { S.sideOpen = open; store.set("side-open", open); emit(); };

// ------------------------------------------------------------------ the model's status, in words and a tone
// plain: the state alone - on the Monitor, whose hero and Context card show the speed and the context (every figure once)
export function status(plain = false) {
  const m = S.metrics, live = (m && m.live) || {};
  const ctx = S.health.max_context ? `${ctxfmt(S.health.max_context)} context` : "";
  if (S.conn === "down") return {tone: "danger", text: uiText("Server not reachable")};
  if (S.conn === "forbidden") return {tone: "warn", text: t("web.controlKeyNeeded")};
  if (S.conn === "key") return {tone: "warn", text: uiText("API key needed")};
  if (S.updateWatch) return {tone: "info", text: uiText("Updating")};
  if (S.reload) return {tone: "info", text: uiText("Reloading")};
  if (!m) return {tone: "muted", text: uiText("Connecting…")};
  // the requests themselves (live.requests: the server's per-request bars): writing, reading, or only waiting - counted
  // from them, not from the single status that follows the latest request and switches between them (--parallel)
  const rows = Array.isArray(live.requests) ? live.requests : null;
  if (rows && rows.length) {
    const writing = rows.filter((r) => r.state === "generating").length;
    const reading = rows.filter((r) => r.state === "reading").length;
    const liveN = writing + reading;                   // (holding the engine: the queued ones are counted below)
    const queue = live.queued > 0 && !plain ? ` · ${fmt(live.queued)} queued` : "";
    if (liveN > 0) {
      if (writing) {
        const rate = live.tok_s != null ? live.tok_s
          : rows.reduce((s, r) => s + (r.state === "generating" ? r.tok_s || 0 : 0), 0);
        return {tone: "accent", text: (rate && !plain ? `${uiText("Writing")} · ${fmt(rate, 1)} tok/s` : uiText("Writing"))
          + (liveN > 1 && !plain ? ` · ${liveN} at once` : "") + queue};
      }
      let pct = null;
      if (!plain && reading === 1) {
        const r = rows.find((x) => x.state === "reading");
        if (r.prompt_total) pct = Math.round((100 * (r.prompt_read || 0)) / r.prompt_total);
      }
      return {tone: "info", text: (pct != null ? `Reading · ${pct}%` : "Reading") + queue};
    }
  }
  if (live.queued > 0) return {tone: "warn", text: `${live.queued} queued`};
  if (live.state === "reading") {
    const pct = live.prompt_total && !plain ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    return {tone: "info", text: pct != null ? `Reading · ${pct}%` : "Reading"};
  }
  if (live.state === "generating") {
    const many = live.active > 1 && !plain ? ` · ${live.active} at once` : "";   // (--parallel: answers written together)
    return {tone: "accent", text: (live.tok_s && !plain ? `Writing · ${fmt(live.tok_s, 1)} tok/s` : "Writing") + many};
  }
  return {tone: "muted", text: [uiText("Idle"), plain ? "" : ctx].filter(Boolean).join(" · ")};
}

// ------------------------------------------------------------------ a chat's ⋯ menu (in the sidebar and the header)
export function ChatMenuItems({c, close}) {
  const run = (f) => () => { close(); f(); };
  if (!c.messages.length) {
    return html`<${MenuItem} icon="notebook-pen" label="Instructions for this chat" onClick=${run(() => chatInstructions(c))}/>`;
  }
  return html`
    <${MenuItem} icon=${c.pinned ? "pin-off" : "pin"} label=${c.pinned ? "Unpin" : "Pin"} onClick=${run(() => pinChat(c, !c.pinned))}/>
    <${MenuSep}/>
    <${MenuLabel}>${uiText("Move to folder")}<//>
    ${S.folders.map((f) => html`<${MenuItem} key=${f.id} icon="folder" label=${f.name} checked=${c.folder === f.id}
      onClick=${run(() => moveToFolder(c, c.folder === f.id ? null : f.id))}/>`)}
    <${MenuItem} icon="folder-plus" label=${uiText("New folder")} onClick=${run(() => newFolder(c))}/>
    ${c.folder ? html`<${MenuItem} icon="folder-minus" label="Take out of the folder" onClick=${run(() => moveToFolder(c, null))}/>` : null}
    <${MenuSep}/>
    <${MenuItem} icon="edit" label=${uiText("Rename")} onClick=${run(() => renameChat(c))}/>
    <${MenuItem} icon="notebook-pen" label=${uiText("Instructions")} onClick=${run(() => chatInstructions(c))}/>
    <${MenuItem} icon="download" label=${uiText("Export as Markdown")} onClick=${run(() => exportChat(c))}/>
    <${MenuItem} icon="trash" label=${uiText("Delete")} danger onClick=${run(() => deleteChat(c))}/>`;
}

function ChatRow({c, indent}) {
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const close = () => { setOpen(false); if (btn.current) btn.current.focus(); };   // (a dialog then returns here)
  const cur = c === S.current && S.view === "chat";
  const writing = S.busy && S.busy.chat === c;
  return html`<div class=${`row${cur ? " is-current" : ""}${open ? " is-menu" : ""}`}>
    <button type="button" class=${`row__open${indent ? " row__open--in" : ""}`} title=${chatTitle(c)} aria-current=${cur ? "page" : undefined}
      onClick=${() => openChat(c)}>${chatTitle(c)}</button>
    ${writing ? html`<span class="row__live" title="An answer is being written" aria-label=${uiText("Writing")}></span>`
      : c.pinned ? html`<span class="row__pin" title=${uiText("Pinned")}><${Icon} name="pin" sm/></span>` : null}
    <button type="button" ref=${btn} class="row__more" aria-label=${`Options for ${chatTitle(c)}`} aria-haspopup="menu"
      aria-expanded=${String(open)} onClick=${() => setOpen(!open)}><${Icon} name="ellipsis" sm/></button>
    <${Menu} open=${open} onClose=${() => setOpen(false)} anchor=${btn} label=${uiText("Chat options")} width=${240}>
      <${ChatMenuItems} c=${c} close=${close}/>
    <//>
  </div>`;
}

function FolderRow({f, n}) {
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  const expanded = !!S.folderOpen[f.id];
  return html`<div class=${`row row--folder${open ? " is-menu" : ""}`}>
    <button type="button" class="row__open row__folder" aria-expanded=${String(expanded)} onClick=${() => toggleFolder(f.id)}>
      <${Icon} name="chevron" sm cls=${expanded ? "chev" : "chev is-closed"}/><${Icon} name="folder" sm/>
      <span class="row__name">${f.name}</span><span class="row__count">${n}</span></button>
    <button type="button" ref=${btn} class="row__more" aria-label=${`Options for the folder ${f.name}`} aria-haspopup="menu"
      aria-expanded=${String(open)} onClick=${() => setOpen(!open)}><${Icon} name="ellipsis" sm/></button>
    <${Menu} open=${open} onClose=${() => setOpen(false)} anchor=${btn} label="Folder options" width=${220}>
      <${MenuItem} icon="edit" label=${uiText("Rename")} onClick=${() => { setOpen(false); btn.current.focus(); renameFolder(f); }}/>
      <${MenuItem} icon="trash" label="Delete folder" danger onClick=${() => { setOpen(false); btn.current.focus(); deleteFolder(f); }}/>
    <//>
  </div>`;
}

function ChatList() {
  const chats = S.chats;
  const pinned = chats.filter((c) => c.pinned);
  const byFolder = {};
  // (a folder lists all its chats - a pinned one under Pinned too, so a folder it was just moved to is not "Empty")
  for (const c of chats) if (c.folder) (byFolder[c.folder] = byFolder[c.folder] || []).push(c);
  const known = new Set(S.folders.map((f) => f.id));
  const rest = chats.filter((c) => !c.pinned && !(c.folder && known.has(c.folder)));
  const groups = [];
  for (const c of rest) {
    const g = dayGroup(c.updated);
    if (!groups.length || groups[groups.length - 1].label !== g) groups.push({label: g, chats: []});
    groups[groups.length - 1].chats.push(c);
  }
  return html`<div class="side__list" aria-label=${uiText("Chats")}>
    ${pinned.length ? html`<div class="side__label">${uiText("Pinned")}</div>${pinned.map((c) => html`<${ChatRow} key=${c.id} c=${c}/>`)}` : null}
    <div class="side__label side__label--row"><span>${uiText("Folders")}</span>
      <button type="button" class="icon-btn icon-btn--sm" aria-label=${uiText("New folder")} title=${uiText("New folder")} onClick=${() => newFolder()}>
        <${Icon} name="plus" sm/></button></div>
    ${S.folders.length ? null : html`<div class="side__note">${uiText("Keep chats together: add a folder with +.")}</div>`}
    ${S.folders.map((f) => {
      const inIt = byFolder[f.id] || [];
      return html`<${FolderRow} key=${f.id} f=${f} n=${inIt.length}/>
        ${S.folderOpen[f.id] ? (inIt.length ? inIt.map((c) => html`<${ChatRow} key=${c.id} c=${c} indent/>`)
                                             : html`<div class="side__note side__note--in">Empty. Move a chat here from its ⋯ menu.</div>`) : null}`;
    })}
    ${groups.map((g) => html`<div class="side__label">${uiText(g.label)}</div>${g.chats.map((c) => html`<${ChatRow} key=${c.id} c=${c}/>`)}`)}
    ${chats.length ? null : html`<div class="side__note">${uiText("Your chats appear here. They stay in this browser.")}</div>`}
  </div>`;
}

// ------------------------------------------------------------------ Saved: what the model's own API would have charged
// (serve/savings.py counts every request's tokens per model; /metrics carries the total, GET /api/savings the rest)
export const usd = (v) => (v == null ? "-" : v >= 1000 ? `$${fmt(v)}` : v === 0 || v >= 0.01 ? `$${v.toFixed(2)}` : "< $0.01");
const mtok = (n) => (n >= 1e6 ? `${fmt(n / 1e6, n < 1e7 ? 1 : 0)}M` : n >= 1e3 ? `${fmt(n / 1e3, n < 1e4 ? 1 : 0)}K` : fmt(n));
const dollars = (v) => (v < 0.01 ? `$${String(v)}` : `$${v.toFixed(2)}`);   // (a price: $0.50, $0.003)
function upFor(s) {
  const m = Math.max(0, Math.round((Date.now() / 1000 - s) / 60));
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
}

// the breakdown (GET /api/savings), read again when the total moves
function useSavings() {
  const [r, setR] = useState(null);
  const total = S.metrics && S.metrics.savings ? S.metrics.savings.usd : null;
  useEffect(() => { api("api/savings").then(savingsView).then(setR).catch((e) => setR({error: e.message})); }, [total]);
  return [r, setR];
}

// what the popover (a wide screen) and the bottom sheet (a phone) show: the total, this start, each model, the prices
function SavedBody({r, setR, close, sheet}) {
  const reset = async () => {
    if (!await confirmDialog("Start over from $0?", "<p>Every model's count of tokens and what they would have cost goes back to zero. This cannot be undone.</p>", "Start over", true)) return;
    try { await api("api/savings/reset", {method: "POST"}); setR(savingsView(await api("api/savings"))); toast("success", "Started over", "Maya counts from $0 again."); }
    catch (e) { toast("error", "Not reset", e.message, 6000); }
  };
  if (!r) return html`<p class="saved-pop__note">Counting…</p>`;
  if (r.error) return html`<p class="saved-pop__note">${r.error}</p>`;
  const apis = r.prices ? [...new Set(r.prices.map((p) => p.api))] : [];
  // (two configs of one model, e.g. two GPU layouts: each row says its config)
  const twin = (m) => r.models.filter((x) => x.model === m.model && x.quant === m.quant).length > 1;
  const nb = (q) => q.replace(/-/g, "‑");          // (a quant is not broken at its hyphens)
  const since = r.since ? new Date(r.since * 1000).toLocaleDateString([], {month: "short", day: "numeric"}) : null;
  const prices = r.prices && r.prices.length ? html`
    ${r.prices.map((p) => html`<div class="saved-pop__price"><span>${modelName(p.model)} (${p.custom ? "your prices" : p.api})</span><span>${dollars(p.input)} · ${dollars(p.cached)} · ${dollars(p.output)}</span></div>`)}
    <span>${r.prices.some((p) => p.peak) ? "DeepSeek charges twice that at its peak hours (weekdays 01-04 and 06-10 UTC), and Maya counts those tokens at that price. " : ""}The prompt Maya reads again from its own cache counts at the cached price. Electricity is not counted.</span>` : null;
  const change = () => { close(); openSettings("savings"); };
  return html`
    <div class="saved-pop__head">${sheet ? null : html`<span>${uiText("Saved, compared with the API")}</span>`}<b>${usd(r.usd)}</b>
      <span>What ${apis.map((a) => `${a}'s`).join(" and ") || "the model's"} own API${apis.length > 1 ? "s" : ""} would have charged for the same tokens${since ? `, since ${since}` : ""}.</span></div>
    ${r.start ? html`<div class="saved-pop__start"><span><b>This start</b><span>${modelName(r.start.model)}${r.start.quant ? ` ${r.start.quant}` : ""} · up ${upFor(r.start.started)}</span></span>
      <b>${r.start.usd == null ? "-" : usd(r.start.usd)}</b></div>` : null}
    ${r.models && r.models.length ? html`<div class="saved-pop__models"><span class="saved-pop__h">${uiText("By model")}</span>
      ${r.models.map((m) => html`<div class="saved-pop__model" key=${m.key}><${ModelLogo} model=${m.model} size=${sheet ? 36 : 28}/>
        ${sheet   /* (a phone: the quant on a line of its own, the counts shorter) */
          ? html`<span><b>${modelName(m.model)}</b>${m.quant ? html`<span>${nb(m.quant)}${twin(m) ? ` · ${m.key}` : ""}</span>` : null}
              <span>${mtok(m.tokens.input + m.tokens.cached)} read${m.tokens.cached ? ` (${mtok(m.tokens.cached)} cached)` : ""} · ${mtok(m.tokens.output)} written</span></span>`
          : html`<span><b>${modelName(m.model)}${m.quant ? ` · ${nb(m.quant)}` : ""}</b>
              <span>${twin(m) ? `${m.key} · ` : ""}read ${mtok(m.tokens.input + m.tokens.cached)}${m.tokens.cached ? `, ${mtok(m.tokens.cached)} of it cached` : ""} · wrote ${mtok(m.tokens.output)}</span></span>`}
        <b>${m.usd == null ? "no API price" : usd(m.usd)}</b></div>`)}</div>` : null}
    ${!prices ? null : sheet
      ? html`<details class="saved-pop__how"><summary>How it is counted<${Icon} name="chevron" sm cls="chev"/></summary>
          <div class="saved-pop__prices"><span class="saved-pop__h">Per 1M tokens: input · cached input · output</span>${prices}</div></details>`
      : html`<div class="saved-pop__prices"><span class="saved-pop__h">The prices, per 1M tokens: input · cached input · output</span>${prices}</div>`}
    ${sheet
      ? html`<div class="saved-sheet__acts"><button type="button" class="btn btn--secondary" onClick=${change}>${uiText("Change the prices")}</button>
          <button type="button" class="btn btn--danger" onClick=${reset}>${uiText("Start over")}</button></div>`
      : html`<div class="saved-pop__foot">
          <button type="button" class="btn btn--ghost btn--sm" onClick=${change}>${uiText("Change the prices")}</button>
          <button type="button" class="btn btn--ghost btn--sm" onClick=${reset}>Start over from $0</button></div>`}`;
}

// a wide screen: a popover above the line, as tall as the room above it
function SavedPop({anchor, close}) {
  const ref = useRef(null);
  const [r, setR] = useSavings();
  const [pos, setPos] = useState(null);
  useDismiss(true, close, ref, anchor);
  useLayoutEffect(() => {
    const place = () => {
      if (!anchor.current || !ref.current) return;
      const a = anchor.current.getBoundingClientRect(), w = ref.current.offsetWidth;
      setPos({left: Math.max(8, Math.min(a.left, innerWidth - w - 8)), bottom: innerHeight - a.top + 6, max: a.top - 14});
    };
    place();
    addEventListener("resize", place);
    return () => removeEventListener("resize", place);
  }, [!!r]);
  const style = pos ? `left:${pos.left}px;bottom:${pos.bottom}px;max-height:${pos.max}px` : "left:0;bottom:0;visibility:hidden";
  return html`<div ref=${ref} class="saved-pop" role="dialog" aria-label=${uiText("Saved, compared with the API")} style=${style}>
    <${SavedBody} r=${r} setR=${setR} close=${close}/></div>`;
}

// a phone: a bottom sheet over the page (the drawer closes for it), a drag down or the scrim closes it
export function SavedSheet() {
  const [r, setR] = useSavings();
  const ref = useRef(null), closeBtn = useRef(null), from = useRef(null);
  const [drag, setDrag] = useState(0);
  const close = () => { S.savedSheet = false; emit(); };
  useEffect(() => {
    setTimeout(() => closeBtn.current && closeBtn.current.focus(), 0);
    const key = (e) => {
      if (e.key === "Escape") { e.stopPropagation(); close(); }
      else if (e.key === "Tab" && ref.current) trapTab(e, ref.current);
    };
    document.addEventListener("keydown", key, true);
    return () => {
      document.removeEventListener("keydown", key, true);
      const b = document.querySelector('.chat-head--float button[data-chats]');   // (back where it was opened from)
      if (b) b.focus();
    };
  }, []);
  const down = (e) => {
    if (e.target.closest("button")) return;
    from.current = e.clientY;
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e) => { if (from.current != null) setDrag(Math.max(0, e.clientY - from.current)); };
  const up = () => {
    if (from.current == null) return;
    from.current = null;
    if (drag > 90) close(); else setDrag(0);
  };
  return html`<div class="sheet-scrim" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${ref} class="sheet saved-sheet" role="dialog" aria-modal="true" aria-labelledby="saved-sheet-title"
      style=${drag ? `transform:translateY(${drag}px);transition:none` : ""}>
      <div class="saved-sheet__grab" onPointerDown=${down} onPointerMove=${move} onPointerUp=${up} onPointerCancel=${up}>
        <span class="sheet__grip" aria-hidden="true"></span>
        <div class="saved-sheet__title"><h2 id="saved-sheet-title">${uiText("Saved, compared with the API")}</h2>
          <button type="button" ref=${closeBtn} class="icon-btn" aria-label=${uiText("Close")} onClick=${close}><${Icon} name="close"/></button></div>
      </div>
      <div class="saved-sheet__body"><${SavedBody} r=${r} setR=${setR} close=${close} sheet/></div>
    </div></div>`;
}

function SavedLine() {
  const sv = S.metrics && S.metrics.savings;
  const [open, setOpen] = useState(false);
  const btn = useRef(null);
  if (!sv || !sv.priced) return null;
  const phone = isPhone();
  const toggle = () => {
    if (phone) { S.drawer = false; S.savedSheet = true; emit(); return; }   // (a phone: the sheet, over the page)
    setOpen(!open);
  };
  return html`<div class="saved">
    <button type="button" ref=${btn} class="saved__line" aria-haspopup="dialog" aria-expanded=${String(phone ? !!S.savedSheet : open)}
      title="What the model's own API would have charged for the same tokens" onClick=${toggle}>
      <span class="saved__icon"><${Icon} name="dollar"/></span><span class="saved__text">${uiText("Saved")} <b>${usd(sv.usd)}</b></span>
      <span class="saved__vs">${uiText("vs the API")}</span><${Icon} name="chevron-right" sm/></button>
    ${open && !phone ? html`<${SavedPop} anchor=${btn} close=${() => setOpen(false)}/>` : null}
  </div>`;
}

export function StatusCard() {
  const st = status(S.view === "monitor" || (S.view === "chat" && !!S.busy && S.busy.chat === S.current));
  // the model with its files when the setup wrote the config ("GLM-5.3-Flash · Maya-XS": the server's model_label)
  const name = S.health.model_label || modelName(S.health.model);
  return html`<div class="side__foot">
    <${SavedLine}/>
    <div class="status-row">
    <button type="button" class="status-card" onClick=${() => showView("monitor")} aria-label=${`${name}, ${st.text}. Open the Monitor`}>
      <${ModelLogo} model=${S.health.model}/>
      <span class="status-card__text"><b title=${S.health.model}>${name}</b>
        <span class=${`status status--${st.tone}`}><i class="status__dot"></i>${st.text}</span></span>
    </button>
    ${/* a quiet way to support Maya, beside the model's name: a link, never a popup */ ""}
    <a class="icon-btn icon-btn--sm heart-link" href=${SUPPORT_URL} target="_blank" rel="noopener" aria-label="Support Maya" title="Support Maya">
      <${Icon} name="heart" sm/></a></div></div>`;
}

// drawer: the phone's chats (app.js's PhonePush), in the page whether open or not - shut, nothing in them is reached
export function Sidebar({drawer, open}) {
  const newer = S.update && S.update.newer && !S.updateWatch;
  const head = useRef(null), nav = useRef(null);
  const shown = drawer && open;
  useEffect(() => {   // the phone's chats: the keyboard goes into them, and back to the Chats button when they close
    if (!shown) return;
    const b = head.current && head.current.querySelector("button");
    if (b) b.focus({preventScroll: true});
    return () => {
      const a = document.activeElement;            // (unless it went somewhere since: a chat's message box)
      if (a && a !== document.body && !(nav.current && nav.current.contains(a))) return;
      const back = document.querySelector('.push__main .chat-head--float button[data-chats]');
      if (back) back.focus({preventScroll: true});
    };
  }, [shown]);
  return html`<nav ref=${nav} class=${`side${drawer ? " side--drawer" : ""}`} aria-label="Maya" role=${shown ? "dialog" : undefined}
    aria-modal=${shown ? "true" : undefined} inert=${drawer && !open}>
    <div class="side__head" ref=${head}>
      <span class="side__brand"><${MayaMark}/><span>Maya</span></span>
      ${drawer
        ? html`<button type="button" class="icon-btn" aria-label="Close the chats" onClick=${() => { S.drawer = false; emit(); }}><${Icon} name="close"/></button>`
        : html`<button type="button" class="icon-btn" aria-label="Close the sidebar" title="Close the sidebar" onClick=${() => setSide(false)}>
            <${Icon} name="panel-left"/></button>`}
    </div>
    <button type="button" class="nav-item" onClick=${newChat}><${Icon} name="new-chat"/><span>${uiText("New chat")}</span><${Kbd} k=${`${MOD} ⇧ O`}/></button>
    <button type="button" class="nav-item" onClick=${() => { S.search = true; S.drawer = false; emit(); }}>
      <${Icon} name="search"/><span>${uiText("Search chats")}</span><${Kbd} k=${`${MOD} K`}/></button>
    <button type="button" class=${`nav-item${S.view === "models" ? " is-current" : ""}`} aria-current=${S.view === "models" ? "page" : undefined}
      onClick=${() => showView("models")}><${Icon} name="boxes"/><span>${uiText("Models")}</span></button>
    <button type="button" class=${`nav-item${S.view === "monitor" ? " is-current" : ""}`} aria-current=${S.view === "monitor" ? "page" : undefined}
      onClick=${() => showView("monitor")}><${Icon} name="activity"/><span>${uiText("Monitor")}</span></button>
    <button type="button" class="nav-item" onClick=${() => openSettings(newer ? "about" : "general")}>
      <${Icon} name="settings"/><span>${uiText("Settings")}</span>${newer ? html`<i class="nav-item__dot" title="A new version is available"></i>` : null}
      <${Kbd} k=${`${MOD} ,`}/></button>
    <${ChatList}/>
    <${StatusCard}/>
  </nav>`;
}

// ------------------------------------------------------------------ search (Ctrl K)
function snippet(c, q) {
  const title = chatTitle(c);
  if (q) {
    for (const m of c.messages) {
      const t = (m.text || "").replace(/\s+/g, " "), i = t.toLowerCase().indexOf(q);
      if (i >= 0 && t.trim() !== title) return (i > 30 ? "…" : "") + t.slice(Math.max(0, i - 30), i + 90);
    }
  }
  const a = c.messages.find((m) => m.role === "assistant" && m.text);
  return [relTime(c.updated), a ? a.text.replace(/[#*`>|_-]+/g, " ").replace(/\s+/g, " ").trim().slice(0, 90) : ""].filter(Boolean).join(" · ");
}
export function SearchDialog() {
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const box = useRef(null), input = useRef(null);
  useEffect(() => { setTimeout(() => input.current && input.current.focus(), 0); }, []);
  const ql = q.trim().toLowerCase();
  const found = useMemo(() => (ql ? S.chats.filter((c) => chatTitle(c).toLowerCase().includes(ql) ||
    c.messages.some((m) => (m.text || "").toLowerCase().includes(ql))) : S.chats).slice(0, 50), [ql, S.chats.length]);
  const close = () => { S.search = false; emit(); };
  const go = (c) => { close(); openChat(c); };
  const keys = (e) => {
    if (e.key === "Escape") { e.stopPropagation(); close(); }
    else if (e.key === "ArrowDown") { e.preventDefault(); setSel(Math.min(found.length - 1, sel + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setSel(Math.max(0, sel - 1)); }
    else if (e.key === "Enter" && found[sel]) { e.preventDefault(); go(found[sel]); }
    else if (e.key === "Tab") trapTab(e, box.current);
  };
  useEffect(() => {
    const el = box.current && box.current.querySelector(`[data-i="${sel}"]`);
    if (el) el.scrollIntoView({block: "nearest"});
  }, [sel]);
  return html`<div class="dialog-scrim dialog-scrim--top" onPointerDown=${(e) => { if (e.target === e.currentTarget) close(); }}>
    <div ref=${box} class="dialog search" role="dialog" aria-modal="true" aria-label=${uiText("Search chats")} onKeyDown=${keys}>
      <div class="search__bar"><${Icon} name="search"/>
        <input ref=${input} class="search__input" placeholder=${uiText("Search chats")} aria-label=${uiText("Search chats")} value=${q}
          role="combobox" aria-expanded="true" aria-controls="search-results" aria-activedescendant=${found[sel] ? `sr-${sel}` : undefined}
          onInput=${(e) => { setQ(e.target.value); setSel(0); }}/>
        <button type="button" class="icon-btn" aria-label=${uiText("Close")} onClick=${close}><${Icon} name="close"/></button></div>
      <div class="search__results" id="search-results" role="listbox" aria-label=${uiText("Chats")}>
        ${!ql ? html`<button type="button" class="search__item search__item--new" onClick=${() => { close(); newChat(); }}>
          <${Icon} name="new-chat"/><span>${uiText("New chat")}</span></button>` : null}
        ${found.map((c, i) => html`<button type="button" key=${c.id} id=${`sr-${i}`} data-i=${i} role="option" aria-selected=${String(i === sel)}
          class=${`search__item${i === sel ? " is-sel" : ""}`} onClick=${() => go(c)} onPointerMove=${() => sel !== i && setSel(i)}>
          <${Icon} name=${c.pinned ? "pin" : c.folder ? "folder" : "chat"}/>
          <span class="search__text"><b>${chatTitle(c)}</b><span>${snippet(c, ql)}</span></span></button>`)}
        ${found.length ? null : html`<p class="search__none">${ql ? "No chat matches." : "No chats yet."}</p>`}
      </div>
    </div></div>`;
}
