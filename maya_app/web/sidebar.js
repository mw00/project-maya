// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useRef, useState } from "./preact.js";
import { fmtNumber, fmtUsd } from "./lib.js";
import { t } from "./i18n.js";
import { familyProfile, setActiveView, setSidebarCollapsed, setSidebarOpen, useStore } from "./state.js";
import { createChat, deleteChat, selectChat, togglePinChat } from "./chats.js";
import { refreshSavings, refreshUsage, resetSavings } from "./server.js";
import { Button, FamilyLogo, Icon, Modal, ModelStatus } from "./ui.js";

const NAV_ITEMS = [
  { id: "models", labelKey: "nav.models", icon: "boxes" },
  { id: "monitor", labelKey: "nav.monitor", icon: "activity" },
  { id: "settings", labelKey: "nav.settings", icon: "settings" },
];

function ChatRow({ chat, current }) {
  const title = chat.title || t("nav.untitled");
  return html`
    <div class=${"row" + (current ? " is-current" : "")}>
      <button type="button" class="row__open" aria-current=${current ? "true" : undefined}
        title=${title} onClick=${() => { selectChat(chat.id); setActiveView("chat"); }}>
        ${title}
      </button>
      ${chat.messages.at(-1)?.streaming && html`<span class="answer__live-dot" aria-label=${t("chat.generating")}></span>`}
      <div class="row__tools">
        <${Button} variant="ghost" size="icon" icon=${chat.pinned ? "pin-off" : "pin"}
          title=${t(chat.pinned ? "nav.unpin" : "nav.pin")} onClick=${() => togglePinChat(chat.id)} />
        <${Button} variant="ghost" size="icon" icon="trash" title=${t("nav.delete")}
          onClick=${() => window.confirm(t("nav.confirm")) && deleteChat(chat.id)} />
      </div>
    </div>
  `;
}

export function Sidebar({ mobile }) {
  const s = useStore();
  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [savingsModal, setSavingsModal] = useState(false);
  const search = useRef(null);
  const hidden = mobile ? !s.sidebarOpen : s.sidebarCollapsed;
  const model = s.health?.model;

  useEffect(() => { refreshSavings(); }, []);
  useEffect(() => {
    if (searching && !hidden) search.current?.focus();
  }, [searching, hidden]);

  const needle = query.trim().toLowerCase();
  const filtered = needle ? s.chats.filter((c) => c.title?.toLowerCase().includes(needle)) : s.chats;
  const totalUsd = s.savings?.total_usd ?? s.metrics?.savings?.total_usd ?? 0;
  const closeSearch = () => { setSearching(false); setQuery(""); };

  return html`
    <aside id="navigation" role=${s.sidebarOpen ? "dialog" : undefined} hidden=${hidden}
      aria-modal=${s.sidebarOpen ? "true" : undefined} aria-label=${t("nav.navigation")} class="side">
      <div class="side__head">
        <span class="side__brand"><img src="web/icon-192.png" width="30" height="30" alt="" />Maya</span>
        <${Button} variant="ghost" size="icon" icon=${mobile ? "close" : "panel-left"} title=${t("nav.close")}
          onClick=${() => mobile ? setSidebarOpen(false) : setSidebarCollapsed(true)} />
      </div>
      <nav aria-label=${t("nav.main")}>
        <button type="button" class="nav-item" onClick=${() => {
          closeSearch();
          createChat();
          setActiveView("chat");
        }}>
          <${Icon} name="new-chat" /><span>${t("nav.new")}</span>
        </button>
        ${searching ? html`
          <div class="side__search">
            <${Icon} name="search" />
            <input ref=${search} type="search" placeholder=${t("nav.search")} aria-label=${t("nav.filter")}
              value=${query} onInput=${(ev) => setQuery(ev.target.value)}
              onKeyDown=${(ev) => { if (ev.key === "Escape") { ev.stopPropagation(); closeSearch(); } }} />
            <${Button} variant="ghost" size="icon" icon="close" title=${t("common.close")} onClick=${closeSearch} />
          </div>
        ` : html`
          <button type="button" class="nav-item" onClick=${() => setSearching(true)}>
            <${Icon} name="search" /><span>${t("nav.search")}</span>
          </button>
        `}
        ${NAV_ITEMS.map((item) => html`
          <button key=${item.id} type="button" class="nav-item"
            aria-current=${(s.settingsOpen ? "settings" : s.view) === item.id ? "page" : undefined}
            onClick=${() => setActiveView(item.id)}>
            <${Icon} name=${item.icon} /><span>${t(item.labelKey)}</span>
          </button>
        `)}
      </nav>
      <div class="side__list">
        ${[true, false].map((pinned) => {
          const rows = filtered.filter((c) => Boolean(c.pinned) === pinned);
          if (!rows.length) return null;
          return html`<div class="side__label">${t(pinned ? "nav.pinned" : "nav.recent")}</div>
            ${rows.map((chat) => html`<${ChatRow} key=${chat.id} chat=${chat}
              current=${s.view === "chat" && chat.id === s.activeChatId} />`)}`;
        })}
        ${!filtered.length && html`<div class="side__note">${t(needle ? "nav.noResults" : "nav.empty")}</div>`}
      </div>
      <div class="side__foot">
        <button type="button" class="saved__line" title=${t("savings.view")}
          onClick=${() => { refreshSavings(); setSavingsModal(true); }}>
          <span class="saved__icon"><${Icon} name="dollar" /></span>
          <span class="saved__text">${t("savings.amount", { amount: fmtUsd(totalUsd) })}</span>
          <${Icon} name="chevron-right" />
        </button>
        <button type="button" class="status-card" title=${t("nav.monitor")} onClick=${() => setActiveView("monitor")}>
          <${FamilyLogo} model=${model} />
          <span class="status-card__text">
            <b>${model ? familyProfile(model).label : "MayaEngine"}</b>
            <${ModelStatus} health=${s.health} />
          </span>
        </button>
      </div>
    </aside>
    ${s.sidebarOpen && html`<div class="me-drawer-backdrop" onClick=${() => setSidebarOpen(false)}></div>`}
      <${Modal}
        open=${savingsModal}
        title=${t("savings.title")}
        onClose=${() => setSavingsModal(false)}
        footer=${html`
          <${Button} variant="danger" size="sm" onClick=${() => window.confirm(t("savings.confirm")) && resetSavings().then(() => refreshUsage(s.usage?.period)).catch((err) => window.alert(err.message))}>${t("common.reset")}</${Button}>
          <${Button} variant="primary" size="sm" onClick=${() => setSavingsModal(false)}>${t("common.done")}</${Button}>
        `}
      >
        <p class="me-muted">
          ${t("savings.summary", { amount: fmtUsd(totalUsd) })}
        </p>
        ${s.savings && Array.isArray(s.savings.models) && s.savings.models.length ? html`
          <div class="me-table-wrap">
            <table class="me-table">
              <thead>
                <tr>
                  <th>${t("common.model")}</th>
                  <th>${t("savings.requests")}</th>
                  <th>${t("savings.saved")}</th>
                </tr>
              </thead>
              <tbody>
                ${s.savings.models.map((row) => html`
                  <tr key=${row.model}>
                    <td>${row.model}</td>
                    <td>${fmtNumber(row.requests)}</td>
                    <td>${fmtUsd(row.saved_usd)}</td>
                  </tr>
                `)}
              </tbody>
            </table>
          </div>
        ` : html`<p class="me-muted">${t("savings.empty")}</p>`}
      </${Modal}>

  `;
}
