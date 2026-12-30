// Lazy local Mermaid preview and export; model-generated SVG is treated as an image.
import {download} from "./lib.js";

let ready, nextId = 0;
const pending = new Map(), states = new WeakMap();
const MAX_PIXELS = 16000000, MAX_SIDE = 4096;
const imageUrl = svg => "data:image/svg+xml;charset=utf-8," + encodeURIComponent(svg);
const escAttr = value => value.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

function renderer() {
  if (ready) return ready;
  ready = new Promise((resolve, reject) => {
    const f = document.createElement("iframe");
    f.title = "Local diagram renderer";
    f.className = "mermaid-renderer";
    f.tabIndex = -1;
    f.setAttribute("aria-hidden", "true");
    f.setAttribute("sandbox", "allow-scripts");
    const vendor = new URL("./mermaid-vendor.min.js", import.meta.url);
    const worker = new URL("./mermaid-frame.js", import.meta.url);
    // The only permitted scripts are the two files served by this Maya installation.
    // The opaque frame cannot access parent storage, cookies or authenticated APIs.
    const csp = `default-src 'none'; script-src ${vendor.href} ${worker.href}; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'`;
    const timer = setTimeout(() => {
      window.removeEventListener("message", receive);
      f.remove(); ready = null;
      reject(Error("Local diagram renderer did not start."));
    }, 15000);
    function receive(event) {
      if (event.source !== f.contentWindow || event.origin !== "null") return;
      const msg = event.data;
      if (msg?.type === "maya-mermaid-ready") { clearTimeout(timer); resolve(f); }
      if (msg?.type !== "maya-mermaid-result") return;
      const request = pending.get(msg.id);
      if (!request) return;
      clearTimeout(request.timer); pending.delete(msg.id);
      if (typeof msg.svg === "string" && msg.svg.length <= 2000000) request.resolve(msg.svg);
      else request.reject(Error(typeof msg.error === "string" ? msg.error : "Diagram rendering failed."));
    }
    window.addEventListener("message", receive);
    f.srcdoc = `<!doctype html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="${escAttr(csp)}"><script src="${escAttr(vendor.href)}"></script><script src="${escAttr(worker.href)}"></script>`;
    document.body.appendChild(f);
  });
  return ready;
}

async function requestRender(source, theme) {
  const f = await renderer();
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { pending.delete(id); reject(Error("Diagram rendering timed out.")); }, 20000);
    pending.set(id, {resolve, reject, timer});
    f.contentWindow.postMessage({type: "maya-mermaid-render", id, source,
      theme}, "*");
  });
}

function showView(block, diagram) {
  const state = states.get(block);
  if (!state?.svg) return;
  block.classList.toggle("is-mermaid-preview", diagram);
  block.querySelector("pre").hidden = diagram;
  block.querySelector(".mermaid__image").hidden = !diagram;
  const button = block.querySelector("[data-mermaid-toggle]");
  button.setAttribute("aria-pressed", String(diagram));
  button.querySelector("span").textContent = diagram ? "Source" : "Diagram";
  button.setAttribute("aria-label", diagram ? "Show Mermaid source" : "Show Mermaid diagram");
  button.title = button.getAttribute("aria-label");
}

export function renderMermaidBlocks(root) {
  for (const block of root.querySelectorAll(".code[data-mermaid-complete]")) {
    if (states.has(block)) continue;
    const state = {};
    states.set(block, state);
    const status = block.querySelector(".mermaid__status");
    const image = block.querySelector(".mermaid__image");
    const source = block.querySelector("pre code").textContent;
    const theme = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    image.dataset.diagramTheme = theme;
    requestRender(source, theme).then(async svg => {
      if (!block.isConnected) return;
      image.src = imageUrl(svg);
      await image.decode();
      if (!block.isConnected) return;
      state.svg = svg;
      status.hidden = true;
      block.querySelectorAll("[data-mermaid-action]").forEach(button => { button.disabled = false; });
      showView(block, true);
    }).catch(error => {
      if (!block.isConnected) return;
      image.hidden = true;
      status.textContent = "Diagram unavailable — source shown. " + String(error.message || error).slice(0, 250);
    });
  }
}

async function exportPng(svg) {
  const img = new Image();
  img.src = imageUrl(svg);
  await img.decode();
  const w = img.naturalWidth, h = img.naturalHeight;
  if (!(w > 0 && h > 0)) throw Error("Diagram has no dimensions.");
  const scale = Math.min(2, MAX_SIDE / Math.max(w, h), Math.sqrt(MAX_PIXELS / (w * h)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.floor(w * scale));
  canvas.height = Math.max(1, Math.floor(h * scale));
  canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
  if (!blob) throw Error("PNG export failed.");
  download("maya-diagram.png", blob, "image/png");
}

export function onMermaidClick(event) {
  const button = event.target.closest("[data-mermaid-action]");
  if (!button) return false;
  const block = button.closest(".code"), state = states.get(block);
  if (button.disabled || !state?.svg) return true;
  if (button.hasAttribute("data-mermaid-toggle")) showView(block, !block.classList.contains("is-mermaid-preview"));
  else if (button.hasAttribute("data-mermaid-svg")) download("maya-diagram.svg", state.svg, "image/svg+xml");
  else if (button.hasAttribute("data-mermaid-png")) {
    button.disabled = true;
    exportPng(state.svg).catch(error => {
      const status = block.querySelector(".mermaid__status");
      status.hidden = false;
      status.textContent = String(error.message || error);
    }).finally(() => { button.disabled = false; });
  }
  return true;
}
