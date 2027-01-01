// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useEffect, useState } from "./preact.js";
import { fmtBytes, fmtContext, requestJson } from "./lib.js";
import { formatPhase, t } from "./i18n.js";
import { familyProfile, MODEL_IDS, pushToast, useStore } from "./state.js";
import { refreshHealth } from "./server.js";
import { Badge, Button, Card, EmptyState, FamilyLogo, Field, Modal, ProgressBar } from "./ui.js";

// Older v2 servers expose only the pull route. Retry only a missing route, never
// a rejected job, a network interruption or an ambiguous server error.
export async function requestDownload(model, variant) {
  if (!MODEL_IDS.includes(model)) throw new Error(t("model.unavailable"));
  const options = { method: "POST", body: { model, variant } };
  try {
    return await requestJson("api/models/download", options);
  } catch (err) {
    if (err.status !== 404 && err.status !== 405) throw err;
    return requestJson("api/pull", options);
  }
}

export function ModelsView() {
  useStore();
  const [modelsDoc, setModelsDoc] = useState(null);
  const [catalog, setCatalog] = useState(null);
  const [variants, setVariants] = useState({});
  const [starting, setStarting] = useState(false);
  const [downloadError, setDownloadError] = useState("");
  const [pullState, setPullState] = useState(null);
  const [leftovers, setLeftovers] = useState([]);
  const [failure, setFailure] = useState("");
  const [busy, setBusy] = useState(false);

  const [dialogError, setDialogError] = useState("");
  const [editTarget, setEditTarget] = useState(null);
  const [draftSettings, setDraftSettings] = useState({});
  const [previewCmd, setPreviewCmd] = useState(null);

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deletePreview, setDeletePreview] = useState(null);

  const reloadAll = async () => {
    try {
      const [mDoc, catDoc, pDoc, lDoc] = await Promise.all([
        requestJson("api/models"),
        requestJson("api/catalog").catch(() => null),
        requestJson("api/pull/status").catch(() => null),
        requestJson("api/models/leftovers").catch(() => ({ leftovers: [] })),
      ]);
      setFailure("");
      setModelsDoc(mDoc);
      setCatalog(catDoc);
      setPullState(pDoc);
      setLeftovers(Array.isArray(lDoc.leftovers) ? lDoc.leftovers : []);
    } catch (err) {
      setFailure(err.message);
    }
  };

  useEffect(() => {
    reloadAll();
  }, []);

  useEffect(() => {
    if (!modelsDoc?.loading) return;
    const timer = window.setTimeout(reloadAll, 1500);
    return () => window.clearTimeout(timer);
  }, [modelsDoc]);

  useEffect(() => {
    if (!pullState?.active) return;
    let disposed = false;
    let timer;
    const update = async () => {
      try {
        const next = await requestJson("api/pull/status");
        if (disposed) return;
        setPullState(next);
        if (!next.active) {
          await reloadAll();
          return;
        }
      } catch (_err) {
        // Keep the last known progress through a transient failure.
      }
      if (!disposed) timer = window.setTimeout(update, 1500);
    };
    timer = window.setTimeout(update, 1500);
    return () => { disposed = true; window.clearTimeout(timer); };
  }, [pullState?.active]);

  const handleSwitch = async (file) => {
    setBusy(true);
    try {
      const out = await requestJson("api/models/switch", { method: "POST", body: { file } });
      pushToast("info", t("model.switched"), t("model.activeName", { model: out.model || file }));
      await refreshHealth();
      await reloadAll();
    } catch (err) {
      pushToast("error", t("model.switchFail"), err.message);
    } finally {
      setBusy(false);
    }
  };

  const handleLoadToggle = async (op) => {
    setBusy(true);
    try {
      await requestJson("models/" + op, { method: "POST" });
      pushToast("info", op === "load" ? t("model.loaded") : t("model.unloaded"), "");
      await refreshHealth();
      await reloadAll();
    } catch (err) {
      pushToast("error", t("model.actionFail"), err.message);
    } finally {
      setBusy(false);
    }
  };

  const openSettings = (modelItem) => {
    const cur = modelItem.settings || {};
    setDialogError("");
    setEditTarget(modelItem);
    setDraftSettings({
      context: cur.ctx_max != null ? String(cur.ctx_max) : "",
      parallel: cur.parallel != null ? String(cur.parallel) : "",
      kv: cur.kv || "",
      drafting: cur.drafting || "",
      reserve_gb: cur.reserve_gb != null ? String(cur.reserve_gb) : "",
      vram_reserve_mib: cur.vram_reserve_mib != null ? String(cur.vram_reserve_mib) : "",
    });
    setPreviewCmd(modelItem.command || null);
  };

  const buildSettingsPayload = () => {
    const orig = (editTarget && editTarget.settings) || {};
    const payload = {};
    const numericMap = [
      ["context", "ctx_max"],
      ["parallel", "parallel"],
    ];
    for (const [draftKey, origKey] of numericMap) {
      if (draftSettings[draftKey] !== "") {
        payload[draftKey] = Math.round(Number(draftSettings[draftKey]));
      } else if (orig[origKey] != null && orig[origKey] !== "") {
        payload[draftKey] = null;
      }
    }
    const strKeys = ["kv", "drafting", "reserve_gb", "vram_reserve_mib"];
    for (const k of strKeys) {
      if (draftSettings[k] !== "") {
        payload[k] = draftSettings[k];
      } else if (orig[k] != null && orig[k] !== "") {
        payload[k] = null;
      }
    }
    return payload;
  };

  const previewSettings = async () => {
    if (!editTarget) return;
    try {
      const out = await requestJson("api/models/settings", {
        method: "POST",
        body: {
          file: editTarget.file,
          settings: buildSettingsPayload(),
          expected_revision: editTarget.revision || "",
          dry_run: true,
        },
      });
      setDialogError("");
      if (out.revision) {
        editTarget.revision = out.revision;
      }
      setPreviewCmd(out.command || null);
    } catch (err) {
      setDialogError(t("model.invalid", { error: err.message }));
    }
  };

  const saveSettings = async () => {
    if (!editTarget) return;
    try {
      await requestJson("api/models/settings", {
        method: "POST",
        body: {
          file: editTarget.file,
          settings: buildSettingsPayload(),
          expected_revision: editTarget.revision || "",
          dry_run: false,
        },
      });
      pushToast("info", t("model.saved"), editTarget.file);
      setEditTarget(null);
      await reloadAll();
    } catch (err) {
      setDialogError(t("model.saveFail", { error: err.message }));
    }
  };

  const openDelete = async (modelItem) => {
    setDialogError("");
    setDeleteTarget(modelItem);
    setDeletePreview(null);
    try {
      const preview = await requestJson("api/models/delete", {
        method: "POST",
        body: { file: modelItem.file, files: false, dry_run: true },
      });
      setDeletePreview(preview);
    } catch (err) {
      setDialogError(t("model.previewFail", { error: err.message }));
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      await requestJson("api/models/delete", {
        method: "POST",
        body: { file: deleteTarget.file, files: false, dry_run: false },
      });
      pushToast("info", t("model.removed"), deleteTarget.file);
      setDeleteTarget(null);
      await reloadAll();
    } catch (err) {
      setDialogError(t("model.deleteFail", { error: err.message }));
    }
  };

  const startPull = async (modelId, variant) => {
    if (starting || pullState?.active) return;
    setStarting(true);
    setDownloadError("");
    try {
      const out = await requestDownload(modelId, variant);
      const state = out.state || out;
      if (state.error || state.ok === false) throw new Error(state.error?.message || state.error || t("model.pullFail"));
      setPullState(state);
      if (!state.active) await reloadAll();
      pushToast("info", t("model.started"), familyProfile(modelId).label);
    } catch (err) {
      setDownloadError(err.status === 501 ? t("model.noDownload") : err.message);
    } finally {
      setStarting(false);
    }
  };

  const cancelPull = async () => {
    try {
      const out = await requestJson("api/pull/cancel", { method: "POST" });
      setPullState(out.state || { active: false, status: "cancelled" });
      pushToast("info", t("model.cancelled"), "");
    } catch (err) {
      pushToast("error", t("model.cancelFail"), err.message);
    }
  };

  const removeLeftover = async (id) => {
    try {
      await requestJson("api/models/leftovers", { method: "POST", body: { id } });
      pushToast("info", t("model.cleaned"), "");
      await reloadAll();
    } catch (err) {
      pushToast("error", t("model.fileFail"), err.message);
    }
  };

  const installed = Array.isArray(modelsDoc?.models)
    ? modelsDoc.models.filter((item) => MODEL_IDS.includes(item.model)) : [];
  // /api/models lists local configurations. /api/catalog supplies variants for
  // uninstalled families, including when this is the first run.
  const entries = Array.isArray(catalog?.models) ? catalog.models : [];
  const catalogList = MODEL_IDS.map((id) => entries.find((entry) => entry.id === id)).filter(Boolean);

  return html`
    <div class="me-view">
      <div class="me-view-inner">
        ${failure && html`<div role="alert">${t("model.refreshFail", { error: failure })}</div>`}
        <div class="me-row">
          <h2 class="me-card-title">${t("model.configured")}</h2>
          <div class="me-spacer"></div>
          ${modelsDoc && modelsDoc.loaded ? html`
            <${Button} size="sm" disabled=${busy || !modelsDoc || modelsDoc.loading} onClick=${() => handleLoadToggle("unload")}>${t("model.unload")}</${Button}>
          ` : html`
            <${Button} variant="primary" size="sm" disabled=${busy || !modelsDoc || modelsDoc.loading || (!modelsDoc.active_model && !installed.length)} onClick=${() => handleLoadToggle("load")}>${t("model.load")}</${Button}>
          `}
          <${Button} size="sm" icon="refresh" onClick=${reloadAll}>${t("common.refresh")}</${Button}>
        </div>

        ${modelsDoc && modelsDoc.loading ? html`
          <div class="me-load-banner">
            <div class="me-row">
              <strong>${modelsDoc.active_model ? t("model.loading", { model: modelsDoc.active_model }) : t("model.loadingDefault")}</strong>
              <span class="me-muted">${formatPhase(modelsDoc.load_phase || "loading")}</span>
              <div class="me-spacer"></div>
              <span>${Math.round((modelsDoc.load_progress || 0) * 100)}%</span>
            </div>
            <${ProgressBar} value=${modelsDoc.load_progress || 0} />
          </div>
        ` : null}

        ${(downloadError || pullState?.error) && html`<div role="alert" class="me-download-error">
          <${Badge} tone="warn">${t("model.pullFail")}</${Badge}> ${downloadError || pullState.error}
        </div>`}
        ${pullState && pullState.active ? html`
          <div class="me-load-banner">
            <div class="me-row">
              <strong>${t("model.downloading", { model: pullState.model || "" })}</strong>
              <span class="me-muted">${formatPhase(pullState.status)}</span>
              ${pullState.bytes_total > 0 && html`<span>${fmtBytes(pullState.bytes_done)} / ${fmtBytes(pullState.bytes_total)}</span>`}
              <div class="me-spacer"></div>
              <${Button} variant="danger" size="sm" onClick=${cancelPull}>${t("common.cancel")}</${Button}>
            </div>
            <${ProgressBar} value=${pullState.progress || 0} />
          </div>
        ` : null}

        ${!modelsDoc ? (!failure && html`<p role="status">${t("model.listLoading")}</p>`) : html`<section aria-label=${t("model.configured")}>
          ${installed.length === 0 ? html`
            <${EmptyState} icon="boxes" title=${t("model.empty")} detail=${t("model.emptyHint")} />
          ` : html`
            <div class="me-models-grid">
              ${installed.map((item) => html`
                <div key=${item.file} class=${"me-model-card" + (item.running ? " me-model-card-active" : "")}>
                  <div class="me-model-head">
                    <${FamilyLogo} model=${item.model} />
                    <div class="me-spacer">
                      <div class="me-card-title">${familyProfile(item.model).label}</div>
                      <div class="me-model-meta">
                        ${item.backend && html`<span>${item.backend}</span>`}
                        ${item.quant && html`<span>${item.quant}</span>`}
                        ${item.settings?.ctx_max > 0 && html`<span>${t("model.ctx", { context: fmtContext(item.settings.ctx_max) })}</span>`}
                      </div>
                    </div>
                    ${item.running && html`<${Badge} tone="accent" dot="live">${t("model.active")}</${Badge}>`}
                  </div>
                  <div class="me-model-actions">
                    <code class="me-mono">${item.file}</code>
                    ${!item.running ? html`
                      <${Button} variant="primary" size="sm" icon="swap" disabled=${busy} onClick=${() => handleSwitch(item.file)}>
                        ${t("model.switch")}
                      </${Button}>
                    ` : null}
                    <${Button} size="sm" icon="sliders" onClick=${() => openSettings(item)}>${t("nav.settings")}</${Button}>
                    <${Button} variant="ghost" size="icon" icon="trash" title=${t("model.remove", { file: item.file })} onClick=${() => openDelete(item)}></${Button}>
                  </div>
                </div>
              `)}
            </div>
          `}
        </section>`}

        ${modelsDoc && html`<section aria-label=${t("model.catalog")}>
          <h2 class="me-card-title me-catalog-title">${t("model.catalog")}</h2>
          ${!catalogList.length && html`<p role="status">${t("model.unavailable")}</p>`}
          <div class="me-models-grid me-catalog">
            ${catalogList.map((entry) => html`
              <div key=${entry.id} class="me-model-card">
                <div class="me-model-head">
                  <${FamilyLogo} model=${entry.id} />
                  <div class="me-spacer">
                    <div class="me-card-title">${entry.name}</div>
                    <div class="me-card-sub">${t("model.maximum", { context: fmtContext(entry.max_context) })}</div>
                  </div>
                  ${entry.images ? html`<${Badge} tone="sky">${t("model.vision")}</${Badge}>` : null}
                </div>
                <div class="me-model-actions">
                  ${entry.variants?.length > 0 && html`
                    <select class="me-select" aria-label=${t("model.variant", { model: entry.name })}
                      value=${variants[entry.id] || entry.variants[0]}
                      onChange=${(ev) => setVariants({ ...variants, [entry.id]: ev.target.value })}>
                      ${entry.variants.map((v) => html`<option key=${v} value=${v}>${v}</option>`)}
                    </select>
                  `}
                  <${Button}
                    variant="primary"
                    size="sm"
                    icon="download"
                    disabled=${starting || pullState?.active || entry.supported === false}
                    onClick=${() => startPull(entry.id, variants[entry.id] || entry.variants?.[0])}
                  >
                    ${t("model.download")}
                  </${Button}>
                </div>
              </div>
            `)}
          </div>
        </section>`}

        ${leftovers.length > 0 ? html`
          <${Card} title=${t("model.leftovers")} subtitle=${t("model.leftoversHint")}>
            <div class="me-mcp-list">
              ${leftovers.map((lf) => html`
                <div key=${lf.id} class="me-mcp-row">
                  <div>
                    <div class="me-mono">${lf.rel_path || lf.name}</div>
                    <div class="me-field-hint">${fmtBytes(lf.bytes)}</div>
                  </div>
                  <${Button} variant="danger" size="sm" icon="trash" onClick=${() => window.confirm(t("model.permanent", { file: lf.rel_path || lf.name })) && removeLeftover(lf.id)}>${t("common.delete")}</${Button}>
                </div>
              `)}
            </div>
          </${Card}>
        ` : null}

        <${Modal}
          open=${Boolean(editTarget)}
          title=${editTarget ? t("model.engineFile", { file: editTarget.file }) : t("model.engine")}
          onClose=${() => setEditTarget(null)}
          footer=${html`
            <${Button} size="sm" onClick=${previewSettings}>${t("model.preview")}</${Button}>
            <${Button} variant="primary" size="sm" onClick=${saveSettings}>${t("common.save")}</${Button}>
          `}
        >
          ${dialogError && html`<p role="alert">${dialogError}</p>`}
          <div class="me-settings-fields">
            <${Field} label=${t("model.max")}>
              <input aria-label=${t("model.max")}
                class="me-input"
                type="number"
                value=${draftSettings.context || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, context: ev.target.value })}
              />
            </${Field}>
            <${Field} label=${t("model.slots")}>
              <input aria-label=${t("model.slots")}
                class="me-input"
                type="number"
                value=${draftSettings.parallel || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, parallel: ev.target.value })}
              />
            </${Field}>
            <${Field} label=${t("model.kv")}>
              <input aria-label=${t("model.kv")}
                class="me-input"
                type="text"
                placeholder=${t("model.kvExample")}
                value=${draftSettings.kv || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, kv: ev.target.value })}
              />
            </${Field}>
            <${Field} label=${t("model.drafting")}>
              <input aria-label=${t("model.drafting")}
                class="me-input"
                type="text"
                placeholder=${t("model.draftExample")}
                value=${draftSettings.drafting || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, drafting: ev.target.value })}
              />
            </${Field}>
            <${Field} label=${t("model.reserveGb")}>
              <input aria-label=${t("model.reserveGb")}
                class="me-input"
                type="text"
                placeholder=${t("model.gbExample")}
                value=${draftSettings.reserve_gb || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, reserve_gb: ev.target.value })}
              />
            </${Field}>
            <${Field} label=${t("model.reserveMib")}>
              <input aria-label=${t("model.reserveMib")}
                class="me-input"
                type="text"
                placeholder=${t("model.mibExample")}
                value=${draftSettings.vram_reserve_mib || ""}
                onInput=${(ev) => setDraftSettings({ ...draftSettings, vram_reserve_mib: ev.target.value })}
              />
            </${Field}>
          </div>
          ${previewCmd ? html`
            <${Field} label=${t("model.command")}>
              <pre class="me-cmd-preview">${[previewCmd.exe, ...(previewCmd.args || [])].join(" ")}</pre>
            </${Field}>
          ` : null}
        </${Modal}>

        <${Modal}
          open=${Boolean(deleteTarget)}
          title=${t("model.removeTitle")}
          onClose=${() => setDeleteTarget(null)}
          footer=${html`
            <${Button} size="sm" onClick=${() => setDeleteTarget(null)}>${t("common.cancel")}</${Button}>
            <${Button} variant="danger" size="sm" disabled=${!deletePreview || deletePreview.file !== deleteTarget?.file} onClick=${confirmDelete}>${t("model.confirm")}</${Button}>
          `}
        >
          ${dialogError && html`<p role="alert">${dialogError}</p>`}
          <p>
            ${t("model.question", { file: deleteTarget ? deleteTarget.file : "" })}
            ${deletePreview ? " (" + fmtBytes(deletePreview.freed_bytes || 0) + ")" : ""}
          </p>
        </${Modal}>
      </div>
    </div>
  `;
}
