// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useLayoutEffect, useRef } from "./preact.js";
import { dismissToast, familyProfile, useStore } from "./state.js";
import { t } from "./i18n.js";

export function Icon({ name, large = false, className = "" }) {
  const cls = ["me-icon", large ? "me-icon-lg" : "", className].filter(Boolean).join(" ");
  return html`
    <svg class=${cls} aria-hidden="true">
      <use href=${"web/sprite.svg#i-" + name}></use>
    </svg>
  `;
}

export function Button({
  variant = "default",
  size = "md",
  icon = "",
  disabled = false,
  type = "button",
  title = "",
  onClick,
  children,
  ...attrs
}) {
  const cls = [
    "me-btn",
    variant === "primary" ? "me-btn-primary" : "",
    variant === "ghost" ? "me-btn-ghost" : "",
    variant === "danger" ? "me-btn-danger" : "",
    size === "sm" ? "me-btn-sm" : "",
    size === "icon" ? "me-btn-icon" : "",
  ].filter(Boolean).join(" ");

  return html`
    <button aria-label=${icon && !children ? title : undefined} ...${attrs} class=${cls} type=${type} disabled=${disabled} title=${title} onClick=${onClick}>
      ${icon ? html`<${Icon} name=${icon} />` : null}
      ${children}
    </button>
  `;
}

export function Badge({ tone = "default", dot = "", title, children }) {
  const cls = ["me-badge", tone !== "default" ? "me-badge-" + tone : ""].filter(Boolean).join(" ");
  const dotCls = dot ? "me-dot me-dot-" + dot : "";
  return html`
    <span class=${cls} title=${title}>
      ${dot ? html`<span class=${dotCls}></span>` : null}
      ${children}
    </span>
  `;
}

export function ModelStatus({ health }) {
  const key = !health ? "connecting" : health.loading ? "loading" : health.running ? "ready"
    : health.lazy_load ? "standby" : "offline";
  const tone = key === "ready" ? "accent" : key === "offline" ? "warn" : "sky";
  return html`<span role="status"><${Badge} tone=${tone} dot=${tone === "accent" ? "live" : tone}>
    ${t("status." + key)}
  </${Badge}></span>`;
}

export function Card({ title, subtitle = "", actions = null, className = "", children }) {
  return html`
    <section class=${"me-card " + className}>
      ${(title || actions) ? html`
        <div class="me-card-head">
          <div>
            ${title ? html`<h2 class="me-card-title">${title}</h2>` : null}
            ${subtitle ? html`<p class="me-card-sub">${subtitle}</p>` : null}
          </div>
          ${actions ? html`<div class="me-row">${actions}</div>` : null}
        </div>
      ` : null}
      ${children}
    </section>
  `;
}

export function Switch({ checked, onChange, label = "", disabled = false }) {
  return html`
    <button
      type="button"
      role="switch"
      class="me-switch"
      disabled=${disabled}
      aria-checked=${checked ? "true" : "false"}
      aria-label=${label}
      onClick=${() => !disabled && onChange(!checked)}
    >
      <span class="me-switch-knob"></span>
    </button>
  `;
}

export function Field({ label, hint = "", right = null, className = "", children }) {
  return html`
    <div class=${"me-field " + className}>
      <div class="me-field-label">
        <span>${label}</span>
        ${right}
      </div>
      ${children}
      ${hint ? html`<div class="me-field-hint">${hint}</div>` : null}
    </div>
  `;
}

export function ProgressBar({ value = 0 }) {
  const pct = Math.max(0, Math.min(100, Math.round(Number(value) * 100)));
  return html`
    <progress class="me-progress" max="100" value=${pct} aria-label=${t("common.progress")}></progress>
  `;
}

export function EmptyState({ icon = "info", title, detail = "", action = null }) {
  return html`
    <div class="me-empty">
      <${Icon} name=${icon} large=${true} />
      <strong>${title}</strong>
      ${detail ? html`<span class="me-muted">${detail}</span>` : null}
      ${action}
    </div>
  `;
}

export function Modal({ open, title, onClose, footer = null, className = "", children }) {
  const ref = useRef(null);
  const prevFocusRef = useRef(null);
  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!open || !dialog) return;
    prevFocusRef.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
    if (!dialog.open) {
      dialog.showModal();
    }
    return () => {
      if (dialog.open) {
        dialog.close();
      }
      const prev = prevFocusRef.current;
      prevFocusRef.current = null;
      if (prev && prev.isConnected && typeof prev.focus === "function") {
        try {
          prev.focus();
        } catch (_err) {
          // Ignore focus restore errors if element is no longer focusable.
        }
      }
    };
  }, [open]);
  if (!open) return null;
  const handleCancel = (ev) => {
    ev.preventDefault();
    if (typeof onClose === "function") onClose(ev);
  };
  return html`
    <dialog ref=${ref} class=${"me-modal " + className} aria-label=${title} onCancel=${handleCancel}
      onClick=${(ev) => {
        if (ev.target !== ev.currentTarget) return;
        const box = ev.currentTarget.getBoundingClientRect();
        if (ev.clientX < box.left || ev.clientX > box.right || ev.clientY < box.top || ev.clientY > box.bottom) {
          if (typeof onClose === "function") onClose(ev);
        }
      }}>
        <div class="me-modal-head">
          <h3 class="me-card-title">${title}</h3>
          <${Button} variant="ghost" size="icon" icon="close" title=${t("common.close")} onClick=${onClose} />
        </div>
        <div class="me-modal-body">${children}</div>
        ${footer ? html`<div class="me-modal-foot">${footer}</div>` : null}
    </dialog>
  `;
}

export function FamilyLogo({ model, className = "me-model-logo" }) {
  if (!model) return null;
  const prof = familyProfile(model);
  return html`<img class=${className} src=${prof.logo} alt="" />`;
}

export function ToastStack() {
  const s = useStore();
  if (!s.toasts.length) return null;
  return html`
    <div class="me-toasts" aria-live="polite">
      ${s.toasts.map((tItem) => html`
        <div key=${tItem.id} class=${"me-toast me-toast-" + (tItem.level || "info")}>
          <${Icon} name=${tItem.level === "error" ? "error" : tItem.level === "warn" ? "warning" : "info"} />
          <div class="me-spacer">
            <div><strong>${tItem.title}</strong></div>
            ${tItem.detail ? html`<div class="me-field-hint">${tItem.detail}</div>` : null}
          </div>
          <${Button} variant="ghost" size="icon" icon="close" title=${t("common.dismiss")} onClick=${() => dismissToast(tItem.id)} />
        </div>
      `)}
    </div>
  `;
}
