// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/web-ui.md

import { html, useLayoutEffect, useRef } from "./preact.js";
import { copyText } from "./lib.js";
import { pushToast, useStore } from "./state.js";
import { t } from "./i18n.js";

export function escapeHtml(raw) {
  return String(raw || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function safeHrefRaw(url) {
  const trimmed = String(url || "").trim();
  if (!trimmed || /[\s"'<>`\u0000-\u001f]/.test(trimmed)) {
    return "";
  }
  if (/^(https?:\/\/|mailto:)/i.test(trimmed)) {
    return trimmed;
  }
  return "";
}

function parseInlineTokens(raw, allowLinks = true) {
  const text = String(raw || "");
  const nodes = [];
  let i = 0;

  const pushText = (s) => {
    if (!s) return;
    if (nodes.length && nodes[nodes.length - 1].type === "text") {
      nodes[nodes.length - 1].value += s;
    } else {
      nodes.push({ type: "text", value: s });
    }
  };

  while (i < text.length) {
    const ch = text[i];

    // Inline code span: `...` (no newlines)
    if (ch === "`") {
      const end = text.indexOf("`", i + 1);
      if (end > i + 1 && !text.slice(i + 1, end).includes("\n")) {
        nodes.push({ type: "code", value: text.slice(i + 1, end) });
        i = end + 1;
        continue;
      }
    }

    // Markdown link: [label](url) with full support for inline code inside label
    if (allowLinks && ch === "[") {
      let closeBracket = -1;
      let inCode = false;
      for (let j = i + 1; j < text.length; j += 1) {
        const c = text[j];
        if (c === "\n") break;
        if (c === "`") {
          inCode = !inCode;
        } else if (!inCode && c === "]") {
          closeBracket = j;
          break;
        }
      }
      if (closeBracket > i + 1 && text[closeBracket + 1] === "(") {
        const closeParen = text.indexOf(")", closeBracket + 2);
        if (closeParen > closeBracket + 2) {
          const urlStr = text.slice(closeBracket + 2, closeParen);
          const href = safeHrefRaw(urlStr);
          const labelStr = text.slice(i + 1, closeBracket);
          if (href) {
            nodes.push({
              type: "link",
              href,
              children: parseInlineTokens(labelStr, false),
            });
            i = closeParen + 1;
            continue;
          }
          // Unsafe href: render label as plain formatted inline content without creating an anchor.
          for (const child of parseInlineTokens(labelStr, false)) {
            nodes.push(child);
          }
          i = closeParen + 1;
          continue;
        }
      }
    }

    // Strong: **...** or __...__
    if ((ch === "*" && text[i + 1] === "*") || (ch === "_" && text[i + 1] === "_")) {
      const delim = ch + ch;
      const end = text.indexOf(delim, i + 2);
      if (end > i + 2 && !text.slice(i + 2, end).includes("\n")) {
        nodes.push({
          type: "strong",
          children: parseInlineTokens(text.slice(i + 2, end), allowLinks),
        });
        i = end + 2;
        continue;
      }
    }

    // Strikethrough: ~~...~~
    if (ch === "~" && text[i + 1] === "~") {
      const end = text.indexOf("~~", i + 2);
      if (end > i + 2 && !text.slice(i + 2, end).includes("\n")) {
        nodes.push({
          type: "del",
          children: parseInlineTokens(text.slice(i + 2, end), allowLinks),
        });
        i = end + 2;
        continue;
      }
    }

    // Emphasis: *...* at word/punctuation boundary
    if (ch === "*" && (i === 0 || /[\s(]/.test(text[i - 1]))) {
      const end = text.indexOf("*", i + 1);
      if (
        end > i + 1
        && !text.slice(i + 1, end).includes("\n")
        && (end + 1 === text.length || /[\s).,!?:;]/.test(text[end + 1]))
      ) {
        nodes.push({
          type: "em",
          children: parseInlineTokens(text.slice(i + 1, end), allowLinks),
        });
        i = end + 1;
        continue;
      }
    }

    pushText(ch);
    i += 1;
  }

  return nodes;
}

function renderInlineNodesHtml(nodes) {
  let out = "";
  for (const n of nodes) {
    if (n.type === "text") {
      out += escapeHtml(n.value);
    } else if (n.type === "code") {
      out += "<code>" + escapeHtml(n.value) + "</code>";
    } else if (n.type === "strong") {
      out += "<strong>" + renderInlineNodesHtml(n.children) + "</strong>";
    } else if (n.type === "del") {
      out += "<del>" + renderInlineNodesHtml(n.children) + "</del>";
    } else if (n.type === "em") {
      out += "<em>" + renderInlineNodesHtml(n.children) + "</em>";
    } else if (n.type === "link") {
      out += '<a href="' + escapeHtml(n.href) + '" target="_blank" rel="noopener noreferrer">'
        + renderInlineNodesHtml(n.children) + "</a>";
    }
  }
  return out;
}

function appendInlineDom(doc, parent, nodes) {
  for (const n of nodes) {
    if (n.type === "text") {
      parent.appendChild(doc.createTextNode(n.value));
    } else if (n.type === "code") {
      const codeEl = doc.createElement("code");
      codeEl.textContent = n.value;
      parent.appendChild(codeEl);
    } else if (n.type === "strong" || n.type === "del" || n.type === "em") {
      const el = doc.createElement(n.type);
      appendInlineDom(doc, el, n.children);
      parent.appendChild(el);
    } else if (n.type === "link") {
      const a = doc.createElement("a");
      a.setAttribute("href", n.href);
      a.setAttribute("target", "_blank");
      a.setAttribute("rel", "noopener noreferrer");
      appendInlineDom(doc, a, n.children);
      parent.appendChild(a);
    }
  }
}

function splitTableRow(line) {
  const stripped = line.trim().replace(/^\|/, "").replace(/\|$/, "");
  return stripped.split("|").map((cell) => cell.trim());
}

function isTableDivider(line) {
  const cells = splitTableRow(line);
  return cells.length > 0 && cells.every((c) => /^:?-{3,}:?$/.test(c));
}

function parseBlocks(source) {
  const lines = String(source || "").replace(/\r\n?/g, "\n").split("\n");
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Fenced code block
    const fence = line.match(/^```(.*)$/);
    if (fence) {
      const lang = fence[1].trim() || t("md.text");
      const codeLines = [];
      i += 1;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length) i += 1;
      blocks.push({ type: "code_block", lang, code: codeLines.join("\n") });
      continue;
    }

    if (!line.trim()) {
      i += 1;
      continue;
    }

    if (/^\s*([-*_])\1{2,}\s*$/.test(line)) {
      blocks.push({ type: "hr" });
      i += 1;
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      blocks.push({ type: "heading", level: heading[1].length, tokens: parseInlineTokens(heading[2]) });
      i += 1;
      continue;
    }

    if (line.includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1])) {
      const headers = splitTableRow(line).map((h) => parseInlineTokens(h));
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        const rawRow = splitTableRow(lines[i]);
        const cells = [];
        for (let c = 0; c < headers.length; c += 1) {
          cells.push(parseInlineTokens(rawRow[c] || ""));
        }
        rows.push(cells);
        i += 1;
      }
      blocks.push({ type: "table", headers, rows });
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(parseInlineTokens(lines[i].replace(/^\s*>\s?/, "")));
        i += 1;
      }
      blocks.push({ type: "blockquote", lines: quoteLines });
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        items.push(parseInlineTokens(lines[i].replace(/^\s*[-*+]\s+/, "")));
        i += 1;
      }
      blocks.push({ type: "ul", items });
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(parseInlineTokens(lines[i].replace(/^\s*\d+\.\s+/, "")));
        i += 1;
      }
      blocks.push({ type: "ol", items });
      continue;
    }

    const para = [];
    while (
      i < lines.length
      && lines[i].trim()
      && !/^```/.test(lines[i])
      && !(lines[i].includes("|") && i + 1 < lines.length && isTableDivider(lines[i + 1]))
      && !/^#{1,6}\s+/.test(lines[i])
      && !/^\s*[-*+]\s+/.test(lines[i])
      && !/^\s*\d+\.\s+/.test(lines[i])
      && !/^\s*>\s?/.test(lines[i])
    ) {
      para.push(parseInlineTokens(lines[i]));
      i += 1;
    }
    blocks.push({ type: "paragraph", lines: para });
  }

  return blocks;
}

export function renderMarkdownHtml(source) {
  const blocks = parseBlocks(source);
  const out = [];
  for (const blk of blocks) {
    if (blk.type === "code_block") {
      out.push(
        '<div class="me-code-box">'
        + '<div class="me-code-head"><span>' + escapeHtml(blk.lang) + "</span>"
        + '<button type="button" class="me-btn me-btn-sm me-btn-ghost" data-copy-code="1">' + escapeHtml(t("copy.button")) + "</button>"
        + "</div><pre><code>" + escapeHtml(blk.code) + "</code></pre></div>"
      );
    } else if (blk.type === "hr") {
      out.push("<hr>");
    } else if (blk.type === "heading") {
      out.push("<h" + blk.level + ">" + renderInlineNodesHtml(blk.tokens) + "</h" + blk.level + ">");
    } else if (blk.type === "table") {
      let tbl = '<div class="me-table-wrap" tabindex="0" role="region" aria-label="' + escapeHtml(t("md.table")) + '"><table class="me-table"><thead><tr>';
      for (const h of blk.headers) tbl += "<th>" + renderInlineNodesHtml(h) + "</th>";
      tbl += "</tr></thead><tbody>";
      for (const r of blk.rows) {
        tbl += "<tr>";
        for (const c of r) tbl += "<td>" + renderInlineNodesHtml(c) + "</td>";
        tbl += "</tr>";
      }
      tbl += "</tbody></table></div>";
      out.push(tbl);
    } else if (blk.type === "blockquote") {
      out.push("<blockquote><p>" + blk.lines.map(renderInlineNodesHtml).join("<br>") + "</p></blockquote>");
    } else if (blk.type === "ul" || blk.type === "ol") {
      out.push("<" + blk.type + ">" + blk.items.map((it) => "<li>" + renderInlineNodesHtml(it) + "</li>").join("") + "</" + blk.type + ">");
    } else if (blk.type === "paragraph") {
      out.push("<p>" + blk.lines.map(renderInlineNodesHtml).join("<br>") + "</p>");
    }
  }
  return out.join("\n");
}

export function buildMarkdownFragment(source, doc = document) {
  const frag = doc.createDocumentFragment();
  const blocks = parseBlocks(source);

  const appendLines = (parent, linesArr) => {
    linesArr.forEach((toks, idx) => {
      if (idx > 0) parent.appendChild(doc.createElement("br"));
      appendInlineDom(doc, parent, toks);
    });
  };

  for (const blk of blocks) {
    if (blk.type === "code_block") {
      const box = doc.createElement("div");
      box.className = "me-code-box";
      const head = doc.createElement("div");
      head.className = "me-code-head";
      const span = doc.createElement("span");
      span.textContent = blk.lang;
      const btn = doc.createElement("button");
      btn.type = "button";
      btn.className = "me-btn me-btn-sm me-btn-ghost";
      btn.setAttribute("data-copy-code", "1");
      btn.textContent = t("copy.button");
      head.appendChild(span);
      head.appendChild(btn);
      const pre = doc.createElement("pre");
      const code = doc.createElement("code");
      code.textContent = blk.code;
      pre.appendChild(code);
      box.appendChild(head);
      box.appendChild(pre);
      frag.appendChild(box);
    } else if (blk.type === "hr") {
      frag.appendChild(doc.createElement("hr"));
    } else if (blk.type === "heading") {
      const h = doc.createElement("h" + blk.level);
      appendInlineDom(doc, h, blk.tokens);
      frag.appendChild(h);
    } else if (blk.type === "table") {
      const wrap = doc.createElement("div");
      wrap.className = "me-table-wrap";
      wrap.setAttribute("tabindex", "0");
      wrap.setAttribute("role", "region");
      wrap.setAttribute("aria-label", t("md.table"));
      const table = doc.createElement("table");
      table.className = "me-table";
      const thead = doc.createElement("thead");
      const htr = doc.createElement("tr");
      for (const htoks of blk.headers) {
        const th = doc.createElement("th");
        appendInlineDom(doc, th, htoks);
        htr.appendChild(th);
      }
      thead.appendChild(htr);
      const tbody = doc.createElement("tbody");
      for (const row of blk.rows) {
        const tr = doc.createElement("tr");
        for (const ctoks of row) {
          const td = doc.createElement("td");
          appendInlineDom(doc, td, ctoks);
          tr.appendChild(td);
        }
        tbody.appendChild(tr);
      }
      table.appendChild(thead);
      table.appendChild(tbody);
      wrap.appendChild(table);
      frag.appendChild(wrap);
    } else if (blk.type === "blockquote") {
      const bq = doc.createElement("blockquote");
      const p = doc.createElement("p");
      appendLines(p, blk.lines);
      bq.appendChild(p);
      frag.appendChild(bq);
    } else if (blk.type === "ul" || blk.type === "ol") {
      const list = doc.createElement(blk.type);
      for (const item of blk.items) {
        const li = doc.createElement("li");
        appendInlineDom(doc, li, item);
        list.appendChild(li);
      }
      frag.appendChild(list);
    } else if (blk.type === "paragraph") {
      const p = doc.createElement("p");
      appendLines(p, blk.lines);
      frag.appendChild(p);
    }
  }
  return frag;
}

export function MarkdownView({ text }) {
  const s = useStore();
  const hostRef = useRef(null);

  useLayoutEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    el.replaceChildren(buildMarkdownFragment(text, el.ownerDocument));
    const handleClick = (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest("[data-copy-code]") : null;
      if (!btn) return;
      const box = btn.closest(".me-code-box");
      const code = box ? box.querySelector("pre code") : null;
      if (!code) return;
      copyText(code.textContent || "")
        .then(() => pushToast("info", t("copy.code"), ""))
        .catch(() => pushToast("error", t("copy.failed"), ""));
    };
    el.addEventListener("click", handleClick);
    return () => el.removeEventListener("click", handleClick);
  }, [text, s.locale]);

  return html`<div class="me-msg-body" ref=${hostRef}></div>`;
}
