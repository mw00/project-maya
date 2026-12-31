// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect } from "./preact.js";
import { fmtDuration, fmtNumber, fmtRate, fmtTokens } from "./lib.js";
import { formatFinishReason, formatPhase, t } from "./i18n.js";
import { pushToast, useStore } from "./state.js";
import { downloadSanitizedReport, refreshMetrics } from "./server.js";
import { Badge, Button, Card, EmptyState, Icon } from "./ui.js";

export function MonitorView() {
  const s = useStore();

  useEffect(() => {
    refreshMetrics();
  }, []);

  const m = s.metrics || {};
  const live = m.live || {};
  const activeRows = Array.isArray(live.requests) ? live.requests : [];
  const historyRows = Array.isArray(m.requests) ? m.requests : [];
  const totals = m.totals || {};
  const nvme = Array.isArray(m.nvme_temps) ? m.nvme_temps : [];

  const showSpeed = activeRows.length > 1 || !(live.tok_s > 0);
  const liveSpeed = live.tok_s > 0 ? fmtRate(live.tok_s) : fmtRate(m.decode_peak);
  if (!s.metrics) return html`<div class="me-view">
    <${EmptyState} title=${s.metricsError ? t("monitor.missing") : t("monitor.loading")}
      detail=${s.metricsError} action=${s.metricsError && html`<${Button} onClick=${refreshMetrics}>${t("common.retry")}</${Button}>`} />
  </div>`;

  const lblSlot = t("monitor.slot");
  const lblState = t("monitor.state");
  const lblPrompt = t("monitor.prompt");
  const lblGenerated = t("monitor.generated");
  const lblSpeed = t("monitor.speed");
  const lblElapsed = t("monitor.elapsed");
  const lblReused = t("monitor.reused");
  const lblOutput = t("monitor.output");
  const lblDecode = t("monitor.decode");
  const lblPrefill = t("monitor.prefill");
  const lblDuration = t("monitor.duration");
  const lblFinish = t("monitor.finish");

  return html`
    <div class="me-view">
      <div class="me-view-inner">
        ${s.metricsError && html`<div role="status">${t("monitor.last", { error: s.metricsError })}</div>`}
        <div class="me-row">
          <strong>${t("monitor.context", { context: fmtTokens(m.max_context) })}</strong>
          <div class="me-spacer"></div>
          <${Button} size="sm" icon="refresh" onClick=${() => refreshMetrics()}>${t("common.refresh")}</${Button}>
          <${Button} size="sm" icon="report" onClick=${() => downloadSanitizedReport().catch((err) => pushToast("error", t("monitor.exportFail"), err.message))}>${t("monitor.export")}</${Button}>
        </div>

        <div class="me-kpi-grid">
          <div class="me-kpi">
            <div class="me-kpi-label"><${Icon} name="gauge" /> ${live.tok_s > 0 ? t("monitor.live") : t("monitor.peakDecode")}</div>
            <div class="me-kpi-value">${liveSpeed}</div>
          </div>
          <div class="me-kpi">
            <div class="me-kpi-label"><${Icon} name="bolt" /> ${t("monitor.peakPrefill")}</div>
            <div class="me-kpi-value">${fmtRate(m.prefill_peak)}</div>
          </div>
          <div class="me-kpi">
            <div class="me-kpi-label"><${Icon} name="activity" /> ${t("monitor.slots")}</div>
            <div class="me-kpi-value">${fmtNumber(live.active || 0)} / ${fmtNumber(m.parallel || 1)}</div>
            <div class="me-kpi-sub">${t("monitor.queued", { count: fmtNumber(live.queued || 0) })}</div>
          </div>
          <div class="me-kpi">
            <div class="me-kpi-label"><${Icon} name="chart" /> ${t("monitor.served")}</div>
            <div class="me-kpi-value">${fmtNumber(totals.requests || 0)}</div>
            <div class="me-kpi-sub">
              ${t("monitor.io", { input: fmtTokens(totals.prompt_tokens || 0), output: fmtTokens(totals.output_tokens || 0) })}
            </div>
          </div>
        </div>

        ${nvme.length > 0 ? html`
          <${Card} title=${t("monitor.temperatures")}>
            <div class="me-temp-strip">
              ${nvme.map((d) => html`
                <div key=${d.device} class="me-temp-chip">
                  <${Icon} name="thermometer" />
                  <strong>${d.device}</strong>
                  <span class="me-muted">${d.model || "NVMe"}</span>
                  <${Badge} tone=${d.temp_c >= 70 ? "warn" : "accent"}>${fmtNumber(d.temp_c)} °C</${Badge}>
                </div>
              `)}
            </div>
          </${Card}>
        ` : null}

        <${Card} title=${t("monitor.active")}>
          ${activeRows.length === 0 ? html`
            <${EmptyState} icon="activity" title=${t("monitor.idle")} detail=${t("monitor.idleHint")} />
          ` : html`
            <div class="me-table-wrap">
              <table class="me-table me-requests">
                <thead>
                  <tr>
                    <th>${lblSlot}</th>
                    <th>${lblState}</th>
                    <th>${lblPrompt}</th>
                    <th>${lblGenerated}</th>
                    ${showSpeed && html`<th>${lblSpeed}</th>`}
                    <th>${lblElapsed}</th>
                  </tr>
                </thead>
                <tbody>
                  ${activeRows.map((row) => html`
                    <tr key=${row.id}>
                      <td data-label=${lblSlot} class="me-mono">${row.slot_id != null ? row.slot_id : "-"}</td>
                      <td data-label=${lblState}><${Badge} tone="sky" title=${row.phase || row.state || ""}>${formatPhase(row.phase || row.state)}</${Badge}></td>
                      <td data-label=${lblPrompt}>${row.prompt_read === row.prompt_total ? fmtTokens(row.prompt_total) : fmtTokens(row.prompt_read) + " / " + fmtTokens(row.prompt_total)}</td>
                      <td data-label=${lblGenerated}>${fmtTokens(row.generated)} / ${fmtTokens(row.max_tokens)}</td>
                      ${showSpeed && html`<td data-label=${lblSpeed}>${fmtRate(row.tok_s || row.prefill_tok_s_mean)}</td>`}
                      <td data-label=${lblElapsed}>${fmtDuration(row.elapsed_s)}</td>
                    </tr>
                  `)}
                </tbody>
              </table>
            </div>
          `}
        </${Card}>

        <${Card} title=${t("monitor.recent")}>
          ${historyRows.length === 0 ? html`
            <${EmptyState} icon="clock" title=${t("monitor.none")} detail=${t("monitor.noneHint")} />
          ` : html`
            <div class="me-table-wrap">
              <table class="me-table me-requests">
                <thead>
                  <tr>
                    <th>${lblPrompt}</th>
                    <th>${lblReused}</th>
                    <th>${lblOutput}</th>
                    <th>${lblDecode}</th>
                    <th>${lblPrefill}</th>
                    <th>${lblDuration}</th>
                    <th>${lblFinish}</th>
                  </tr>
                </thead>
                <tbody>
                  ${historyRows.slice(0, 25).map((row) => html`
                    <tr key=${row.id}>
                      <td data-label=${lblPrompt}>${fmtTokens(row.prompt_tokens)}</td>
                      <td data-label=${lblReused}>${fmtTokens(row.reused)}</td>
                      <td data-label=${lblOutput}>${fmtTokens(row.output_tokens)}</td>
                      <td data-label=${lblDecode}>${fmtRate(row.decode_tok_s)}</td>
                      <td data-label=${lblPrefill}>${fmtRate(row.prefill_tok_s_mean)}</td>
                      <td data-label=${lblDuration}>${fmtDuration(row.duration_s)}</td>
                      <td data-label=${lblFinish}><${Badge} title=${row.finish_reason || "stop"}>${formatFinishReason(row.finish_reason || "stop")}</${Badge}></td>
                    </tr>
                  `)}
                </tbody>
              </table>
            </div>
          `}
        </${Card}>
      </div>
    </div>
  `;
}
