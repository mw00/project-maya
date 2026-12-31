// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useState } from "./preact.js";
import { fmtNumber, fmtUsd } from "./lib.js";
import { t } from "./i18n.js";
import { setActiveView, setSidebarOpen, useStore } from "./state.js";
import { createChat, deleteChat, selectChat, togglePinChat } from "./chats.js";
import { refreshSavings, refreshUsage, resetSavings } from "./server.js";
import { Button, Icon, Modal } from "./ui.js";

const NAV_ITEMS = [
  { id: "chat", labelKey: "nav.chat", icon: "chat" },
  { id: "monitor", labelKey: "nav.monitor", icon: "activity" },
  { id: "models", labelKey: "nav.models", icon: "boxes" },
  { id: "settings", labelKey: "nav.settings", icon: "settings" },
];

export function Sidebar() {
  const s = useStore();
  const [query, setQuery] = useState("");
  const [savingsModal, setSavingsModal] = useState(false);

  useEffect(() => {
    refreshSavings();
  }, []);

  const needle = query.trim().toLowerCase();
  const filtered = needle
    ? s.chats.filter((c) => (c.title || "").toLowerCase().includes(needle))
    : s.chats;

  const totalUsd = s.savings ? s.savings.total_usd : (s.metrics && s.metrics.savings ? s.metrics.savings.total_usd : 0);

  return html`
    ${s.sidebarOpen ? html`
      <div class="me-drawer-backdrop" onClick=${() => setSidebarOpen(false)}></div>
    ` : null}
    <aside id="navigation" role=${s.sidebarOpen ? "dialog" : undefined}
      aria-modal=${s.sidebarOpen ? "true" : undefined} aria-label=${t("nav.navigation")} class=${"me-sidebar" + (s.sidebarOpen ? " me-sidebar-open" : "")}>
      <div class="me-brand">
        <img class="me-brand-logo" src="web/icon-192.png" alt="" />
        <div class="me-spacer">
          <div class="me-brand-name">MayaEngine</div>
          <div class="me-brand-tag">${t("nav.local")}</div>
        </div>
        <${Button}
          variant="ghost"
          size="icon"
          icon="close"
          title=${t("nav.close")}
          onClick=${() => setSidebarOpen(false)}
        />
      </div>

      <nav class="me-nav" aria-label=${t("nav.main")}>
        ${NAV_ITEMS.map((item) => html`
          <button
            key=${item.id}
            type="button"
            class="me-nav-btn"
            aria-current=${s.view === item.id ? "page" : undefined}
            onClick=${() => setActiveView(item.id)}
          >
            <${Icon} name=${item.icon} />
            <span>${t(item.labelKey)}</span>
          </button>
        `)}
      </nav>

      <div class="me-chat-rail-actions">
        <${Button}
          variant="primary"
          size="sm"
          icon="new-chat"
          onClick=${() => {
            createChat();
            setActiveView("chat");
          }}
        >
          ${t("nav.new")}
        </${Button}>
        <input
          class="me-input"
          type="search"
          placeholder=${t("nav.search")}
          aria-label=${t("nav.filter")}
          value=${query}
          onInput=${(ev) => setQuery(ev.target.value)}
        />
      </div>

      <div class="me-chat-list" role="list">
        ${filtered.length === 0 ? html`
          <div class="me-empty">
            <span class="me-muted">${needle ? t("nav.noResults") : t("nav.empty")}</span>
          </div>
        ` : filtered.map((chat) => {
          const active = s.view === "chat" && chat.id === s.activeChatId;
          const displayTitle = chat.title || t("nav.untitled");
          return html`
            <div
              key=${chat.id}
              role="listitem"
              class=${"me-chat-item" + (active ? " me-chat-item-active" : "")}
            >
              <button type="button" class="me-chat-link" aria-current=${active ? "true" : undefined}
                title=${displayTitle} onClick=${() => {
                  selectChat(chat.id);
                  setActiveView("chat");
                }}>
                <${Icon} name=${chat.pinned ? "pin" : "chat"} />
                <span class="me-chat-item-title">${displayTitle}</span>
              </button>
              <div class="me-chat-item-tools">
                <${Button}
                  variant="ghost"
                  size="sm"
                  icon=${chat.pinned ? "pin-off" : "pin"}
                  title=${chat.pinned ? t("nav.unpin") : t("nav.pin")}
                  onClick=${() => togglePinChat(chat.id)}
                />
                <${Button}
                  variant="ghost"
                  size="sm"
                  icon="trash"
                  title=${t("nav.delete")}
                  onClick=${() => window.confirm(t("nav.confirm")) && deleteChat(chat.id)}
                />
              </div>
            </div>
          `;
        })}
      </div>

      <div class="me-rail-foot">
        <${Button}
          variant="ghost"
          size="sm"
          icon="dollar"
          title=${t("savings.view")}
          onClick=${() => {
            refreshSavings();
            setSavingsModal(true);
          }}
        >
          ${s.view === "settings" ? t("savings.estimate") : t("savings.amount", { amount: fmtUsd(totalUsd) })}
        </${Button}>
      </div>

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
    </aside>
  `;
}
