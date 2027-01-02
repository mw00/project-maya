// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// Sandboxed HTML preview host: accepts the first HTML payload via postMessage
// and renders it inside a full-bleed double-sandboxed inner iframe.
(function () {
  let mounted = false;
  function mount(code) {
    if (mounted || typeof code !== "string") return;
    mounted = true;
    const inner = document.createElement("iframe");
    inner.setAttribute("sandbox", "allow-scripts allow-pointer-lock allow-modals");
    inner.setAttribute("title", "Preview content");
    inner.style.cssText = "position:fixed;inset:0;width:100%;height:100%;border:0;display:block;";
    inner.srcdoc = code;
    document.body.textContent = "";
    document.body.appendChild(inner);
  }
  window.addEventListener("message", function (ev) {
    if (ev.source !== window.parent) return;
    const data = ev.data;
    if (data && typeof data === "object" && typeof data.mayaPreviewHtml === "string") {
      mount(data.mayaPreviewHtml);
    }
  });
  try {
    window.parent.postMessage({mayaPreviewReady: true}, "*");
  } catch (_err) {
    // Ignore postMessage errors if detached.
  }
})();
