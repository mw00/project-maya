// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect } from "./preact.js";
import { fmtContext, fmtDuration, fmtNumber, fmtRate, fmtTokens } from "./lib.js";
import { formatFinishReason, formatPhase, t } from "./i18n.js";
import { familyProfile, pushToast, useStore } from "./state.js";
import { downloadSanitizedReport, refreshMetrics } from "./server.js";
import { Badge, Button, Card, EmptyState, Icon, ProgressBar } from "./ui.js";

function Speed({ label, value, rows, field }) {
  // The server sends newest first. Each line has its own scale because prefill
  // and decode rates can differ by several orders of magnitude.
  const rates = rows.slice(0, 25).reverse().map((row) => row[field]).filter((n) => Number.isFinite(n) && n >= 0);
  const peak = Math.max(1, ...rates);
  const points = rates.map((n, i) => (i * 240 / Math.max(1, rates.length - 1)) + "," + (60 - n * 56 / peak)).join(" ");
  return html`
    <div class="speed">
      <span class="speed__label">${label}</span>
      <div class="speed__big">${fmtRate(value)}</div>
      ${rates.length > 1 && html`
        <svg class="spark" viewBox="0 0 240 64" preserveAspectRatio="none" role="img"
          aria-label=${t("monitor.recent") + " · " + t(field === "decode_tok_s" ? "monitor.decode" : "monitor.prefill")}>
          <polygon class="spark__area" points=${"0,64 " + points + " 240,64"} />
          <polyline class="spark__line" vector-effect="non-scaling-stroke" points=${points} />
        </svg>
      `}
    </div>
  `;
}

function ActiveRequest({ row }) {
  const reading = row.state === "reading";
  const phase = reading ? t("phase.prefill") : row.phase === "thinking" ? t("mode.think")
    : row.state === "generating" ? t("phase.decode") : formatPhase(row.phase || row.state);
  const value = reading ? row.prompt_read : row.generated;
  const limit = reading ? row.prompt_total : row.max_tokens;
  return html`
    <div class="request">
      <div class="me-row">
        <strong>${t("monitor.slot")} ${row.slot_id ?? "-"}</strong>
        <${Badge} tone="sky" title=${row.phase || row.state}>${phase}</${Badge}>
        <span class="me-spacer"></span>
        <span title=${t("monitor.elapsed")}>${fmtDuration(row.elapsed_s)}</span>
      </div>
      ${limit > 0 && html`<${ProgressBar} value=${value / limit} />`}
      <dl>
        <dt>${t("monitor.prompt")}</dt>
        <dd>${row.prompt_read === row.prompt_total ? fmtTokens(row.prompt_total)
          : fmtTokens(row.prompt_read) + " / " + fmtTokens(row.prompt_total)}</dd>
        <dt>${t("monitor.generated")}</dt>
        <dd>${fmtTokens(row.generated)} / ${fmtTokens(row.max_tokens)}</dd>
        <dt>${t("monitor.speed")}</dt>
        <dd>${fmtRate(row.tok_s || row.prefill_tok_s_mean)}</dd>
      </dl>
    </div>
  `;
}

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

  if (!s.metrics) return html`<div class="me-view">
    <${EmptyState} title=${s.metricsError ? t("monitor.missing") : t("monitor.loading")}
      detail=${s.metricsError} action=${s.metricsError && html`<${Button} onClick=${refreshMetrics}>${t("common.retry")}</${Button}>`} />
  </div>`;

  const lblPrompt = t("monitor.prompt");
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
          <div class="monitor-model">
            <strong>${m.model ? familyProfile(m.model).label : "MayaEngine"}</strong>
            <span class="me-muted">${t("monitor.context", { context: fmtContext(m.max_context) })}</span>
          </div>
          <div class="me-spacer"></div>
          <${Button} size="sm" icon="refresh" onClick=${() => refreshMetrics()}>${t("common.refresh")}</${Button}>
          <${Button} size="sm" icon="report" onClick=${() => downloadSanitizedReport().catch((err) => pushToast("error", t("monitor.exportFail"), err.message))}>${t("monitor.export")}</${Button}>
        </div>

        <div class="monitor-top">
          <${Card} className="tp" title=${t("monitor.throughput")}>
            <div class="speeds">
              <${Speed} label=${t(live.tok_s > 0 ? "monitor.live" : "monitor.peakDecode")}
                value=${live.tok_s > 0 ? live.tok_s : m.decode_peak} field="decode_tok_s" rows=${historyRows} />
              <${Speed} label=${t("monitor.peakPrefill")} value=${m.prefill_peak} field="prefill_tok_s_mean" rows=${historyRows} />
            </div>
            <div class="stats">
              <div class="stat">
                <span class="stat__label">${t("monitor.slots")}</span>
                <strong class="stat__value">${fmtNumber(live.active || 0)} / ${fmtNumber(m.parallel || 1)}</strong>
                <span class="stat__note">${t("monitor.queued", { count: fmtNumber(live.queued || 0) })}</span>
              </div>
              <div class="stat">
                <span class="stat__label">${t("monitor.served")}</span>
                <strong class="stat__value">${fmtNumber(totals.requests || 0)}</strong>
                <span class="stat__note">
                  ${t("monitor.io", { input: fmtTokens(totals.prompt_tokens || 0), output: fmtTokens(totals.output_tokens || 0) })}
                </span>
              </div>
            </div>
          </${Card}>
          <${Card} className="requests-now" title=${t("monitor.active")}>
            ${activeRows.length === 0
              ? html`<${EmptyState} icon="activity" title=${t("monitor.idle")} detail=${t("monitor.idleHint")} />`
              : activeRows.map((row) => html`<${ActiveRequest} key=${row.id} row=${row} />`)}
          </${Card}>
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
