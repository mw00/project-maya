// Runs only in an opaque-origin sandbox with a restrictive CSP. The source is
// received as data, never inserted as HTML. Return SVG, not a live diagram.
(() => {
  "use strict";
  const MAX_SOURCE = 40000, MAX_SVG = 2000000;
  const NS = "http://www.w3.org/2000/svg";
  const allowed = new Set(("svg g defs title desc style path rect circle ellipse line polyline " +
    "polygon text tspan textPath marker linearGradient radialGradient stop clipPath mask pattern symbol use").split(" "));
  // All references must stay inside this SVG. No external images, HTML labels,
  // script, animation, links or CSS imports. Reject rather than guess at repairs.
  function checkCss(value) {
    if (/[@\\]|\/\*|expression\s*\(|(?:https?|data|javascript|file):/i.test(value)) throw Error("External or active SVG styling is not supported.");
    const rest = value.replace(/url\(\s*["']?#[\w:.-]+["']?\s*\)/gi, "");
    if (/url\s*\(/i.test(rest)) throw Error("External SVG references are not supported.");
  }
  function safeSvg(markup, theme) {
    if (markup.length > MAX_SVG || /<!DOCTYPE|<!ENTITY|<\?/i.test(markup)) throw Error("Diagram output is too large or unsupported.");
    const doc = new DOMParser().parseFromString(markup, "image/svg+xml"), svg = doc.documentElement;
    if (svg.localName !== "svg" || svg.namespaceURI !== NS || doc.querySelector("parsererror")) throw Error("Invalid diagram SVG.");
    for (const el of [svg, ...svg.querySelectorAll("*")]) {
      if (el.namespaceURI !== NS || !allowed.has(el.localName)) throw Error("Diagram contains an unsupported SVG element: " + el.localName);
      for (const attr of [...el.attributes]) {
        const name = attr.localName.toLowerCase(), value = attr.value;
        if (name.startsWith("on") || name === "src" || name === "base" || name === "action") throw Error("Active SVG content is not supported.");
        if (name === "href" && !/^#[\w:.-]+$/.test(value)) throw Error("Only internal SVG links are supported.");
        if (name === "style" || /url\s*\(|\\/i.test(value)) checkCss(value);
      }
      if (el.localName === "style") checkCss(el.textContent);
    }
    const bounds = svg.getAttribute("viewBox")?.trim().split(/[\s,]+/).map(Number);
    if (!bounds || bounds.length !== 4 || !bounds.every(Number.isFinite) || !(bounds[2] > 0 && bounds[3] > 0) ||
        bounds[2] > 16384 || bounds[3] > 16384) throw Error("Invalid or oversized diagram dimensions.");
    // A standalone download must retain the contrast of the diagram's theme.
    const background = doc.createElementNS(NS, "rect");
    for (const [key, value] of Object.entries({x: bounds[0], y: bounds[1], width: bounds[2], height: bounds[3],
      fill: theme === "light" ? "#fff" : "#111114"})) background.setAttribute(key, String(value));
    svg.prepend(background);
    svg.setAttribute("width", String(Math.ceil(bounds[2])));
    svg.setAttribute("height", String(Math.ceil(bounds[3])));
    return new XMLSerializer().serializeToString(svg);
  }
  async function render(source, id, theme) {
    if (typeof source !== "string" || !source.trim() || source.length > MAX_SOURCE) throw Error("Empty or oversized diagram.");
    // Diagram-local configuration can weaken security or inject arbitrary CSS.
    // A plain diagram (including comments) is supported; config blocks are not.
    if (/^\s*---(?:\s|$)/.test(source) || /%%\s*\{/.test(source)) throw Error("Diagram configuration blocks are not supported.");
    const api = globalThis.mermaid;
    if (!api) throw Error("Local Mermaid library is unavailable.");
    api.initialize({ startOnLoad: false, securityLevel: "strict", htmlLabels: false,
      theme: theme === "light" ? "default" : "dark", maxTextSize: MAX_SOURCE, maxEdges: 500,
      suppressErrorRendering: true, flowchart: {htmlLabels: false} });
    const {svg} = await api.render("maya-diagram-" + id, source);
    return safeSvg(svg, theme);
  }
  let queue = Promise.resolve();
  window.addEventListener("message", event => {
    if (event.source !== parent || !event.data || event.data.type !== "maya-mermaid-render") return;
    const {id, source, theme} = event.data;
    if (!Number.isSafeInteger(id) || id < 1) return;
    queue = queue.then(async () => {
      try {
        const svg = await render(source, id, theme);
        parent.postMessage({type: "maya-mermaid-result", id, svg}, "*");
      } catch (e) {
        parent.postMessage({type: "maya-mermaid-result", id, error: String(e.message || e).slice(0, 250)}, "*");
      }
    });
  });
  parent.postMessage({type: "maya-mermaid-ready"}, "*");
})();
