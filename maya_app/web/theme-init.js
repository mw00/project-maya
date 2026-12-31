// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md
// Externalised theme boot script for strict CSP (script-src 'self', zero inline script).
(function () {
  try {
    var root = document.documentElement;
    var savedTheme = localStorage.getItem("maya.theme") || "dark";
    if (savedTheme === "system") {
      savedTheme = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    }
    root.dataset.theme = savedTheme === "light" ? "light" : "dark";
    var savedScheme = localStorage.getItem("maya.scheme");
    if (savedScheme === "violet") {
      root.dataset.scheme = "violet";
    }
  } catch (_err) {}
})();
