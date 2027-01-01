# MayaEngine Web UI Specification

This document is the clean-room specification for the packaged web client under `maya_app/web/` and its HTTP/SSE contract with `maya_app/serve/http_server.py` and `maya_app/serve/web_api.py`. All JavaScript, CSS, HTML, and manifest source files in `maya_app/web/` are implemented strictly from this specification.

## 1. Visual Design and Branding

- **Brand identity:** MayaEngine (local inference engine and dashboard). Page title, web app manifest, headings, and status copy use "MayaEngine" and "Maya".
- **Theme default:** Dark-first violet palette (`data-theme="dark"` by default, with `light` and `system` overrides, plus `default` and `violet` accent schemes stored under `maya.theme` and `maya.scheme`).
- **Typography:** Local Outfit variable font (`fonts/outfit-latin-wght.woff2`, `fonts/outfit-latin-ext-wght.woff2`, OFL) with system sans fallback and monospace code font stack.
- **Colour palette (zero green):**
  - Dark surfaces: deep slate-violet canvas (`#101018`), elevated panels (`#171724`), raised controls (`#202033`), subtle borders (`#2d2d44`).
  - Light surfaces: cool alabaster canvas (`#f6f6fb`), white cards (`#ffffff`), soft borders (`#dcdce8`).
  - Accents: primary violet (`#7c6af7` dark / `#624de8` light), soft lavender highlight (`#a799ff`), secondary sky (`#38bdf8` dark / `#0284c7` light), warning amber (`#f59e0b`), error rose (`#f43f5e`).
  - No green hues (`#00ff00`, emerald, lime, teal-green) anywhere in tokens, badges, charts, or status dots. Active/ready indicators use violet or sky.
- **Information hygiene:**
  - Every metric is displayed once in its view (no duplicated KPIs across header, cards, and tables).
  - Card grids fill rows cleanly without orphan gaps across desktop (`1440x900`) and mobile (`375x812`) viewports.
  - Zero horizontal overflow at narrow widths; sidebar collapses into a slide-over drawer below `900px`.

- Navigation uses page buttons with a current state. Below 900px the closed drawer leaves the focus order, and the open drawer makes the workspace inert. Escape dismisses the topmost dialog or drawer and restores focus.
- At phone widths, controls provide at least 40px targets. Request tables reflow into labelled records. Message tables scroll locally when necessary, and code wraps without changing the copied text.
- The conversation follows incoming output while the reader stays near the end. Fences may include arbitrary escaped file names. Pending, failed and unavailable data remain distinguishable from measured zeroes.
- Usage and savings share a single reset action because both server routes clear the same tracker.

## 2. Architecture and Module Layout

The frontend is a build-free browser ES module application rendered with local Preact + htm (`preact.js`, MIT) and a local SVG icon sprite (`sprite.svg`, Lucide ISC).

| File | Responsibility |
| --- | --- |
| `index.html` | Document shell, pre-paint theme/scheme bootstrap (`maya.theme`, `maya.scheme`), stylesheet and module entry links. |
| `manifest.webmanifest` | PWA manifest with MayaEngine branding, icons, and `"spec"` reference. |
| `tokens.css` | Font faces and semantic CSS custom properties for dark/light themes and default/violet schemes. |
| `components.css` | Shared primitives: buttons, inputs, selects, switches, cards, modals, badges, progress bars, tables, toasts. |
| `app.css` | App shell layout, header, sidebar, chat workspace, message rows, reasoning disclosure, tool cards, composer, responsive rules. |
| `settings.css` | Settings workspace sections, sampling controls, MCP list, savings/usage panels, API snippet cards. |
| `monitor.css` | Monitor workspace KPI grid, live request table, history table, NVMe temperature badges. |
| `models.css` | Models workspace cards, load-phase banner, settings drawer, catalog grid, pull bar, leftovers and delete modals. |
| `i18n.js` | Six-language runtime loader (`en`, `pt-BR`, `zh-CN`, `ja`, `es`, `de`), placeholder interpolation, pluralization, and `Intl` formatters. |
| `lib.js` | `maya.*` localStorage wrapper, API key header builder, JSON fetch helper, formatters, clipboard and FileReader helpers. |
| `state.js` | Reactive state store, 6 in-scope model family profiles (`glm`, `deepseek`, `hy4`, `ik2`, `qwen4`, `nemochonk`), effort/thinking presets, theme/scheme helpers, toast queue. |
| `md.js` | Safe Markdown-to-VNode/HTML renderer with strict HTML escaping, fenced code blocks with copy buttons, tables, lists, and URL scheme allowlist. |
| `ui.js` | Shared Preact UI components (`Icon`, `Button`, `Badge`, `Card`, `Modal`, `Switch`, `Field`, `ProgressBar`, `EmptyState`, `ToastStack`, `FamilyLogo`). |
| `server.js` | HTTP polling and mutation helpers for `/health`, `/metrics`, `/api/*`, and `/settings`. |
| `chats.js` | IndexedDB (`maya-engine-chats`) + `maya.chats-fallback` storage, chat CRUD, token counting, SSE chat streaming with `maya_resume` / `maya_mcp` / `maya_level_default`, reconnect on `v1/maya/stream`, stop on `v1/maya/cancel`, inline image/text attachments. |
| `sidebar.js` | Navigation rail, conversation search/pin/delete list, savings pill, and mobile drawer toggle. |
| `chat-view.js` | Chat conversation pane, reasoning and tool-call rendering, effort control, vision/text attachment composer, token meter. |
| `monitor.js` | Live engine telemetry, active request rows, completed request log, NVMe temperatures, and sanitized report export. |
| `models.js` | Installed model management, switch/load/unload, engine settings editor with `dry_run` CLI preview, 6-model catalog pull with variant selection, leftover cleanup, delete flow. |
| `settings.js` | Theme/scheme, sampling and shared defaults, context limit, thinking budget, port, MCP overview, usage/savings pricing, updates, API snippets, reset. |
| `app.js` | Top-level application bootstrap, polling lifecycles, keyboard shortcuts, and view routing. |

## 3. Storage and Model Family Rules

- **Browser storage keys:** Every `localStorage` and `sessionStorage` key uses the `maya.` prefix (`maya.theme`, `maya.scheme`, `maya.locale`, `maya.api_key`, `maya.sampling`, `maya.chats-fallback`, `maya.deleted`, etc.). Legacy vendor prefixes are neither read nor written.
- **IndexedDB:** Database name `maya-engine-chats`, object store `chats`, keyed by `id`. Falls back to `maya.chats-fallback` in restricted private browsing contexts (omitting large binary image payloads).
- **Strict v2.0.0 6-model scope:** Only the six unified `maya-core` model families are modeled in UI presets and catalog views:
  1. `qwen4` (Qwen4-35B-A3B)
  2. `ik2` (Inkling 2 Mini)
  3. `nemochonk` (Mistral 5 Nano / NemoChonk-95B-A7B)
  4. `glm` (GLM-5.3-Flash)
  5. `deepseek` (DeepSeek-V4.1-Flash)
  6. `hy4` (Hy4.1-Flash / Hy4-Flash, including Hy4.1-Flash's no_think toggle)
  Retired models stay on release `v1.2.45` and are not listed as runnable targets in v2.0.0.

## 4. HTTP and SSE API Contract

All relative requests target the serving origin of the web UI. Machine clients send `Authorization: Bearer <key>` (or `X-API-Key`); browsers use the session flow below.
Browser sessions are exchanged through `POST /api/session` for a short-lived in-memory token and CSRF pair; a successful key or OIDC login also sets a signed HttpOnly `maya_session` cookie (30-day sliding expiry, `SameSite=Strict`) so page reloads and service restarts renew the session without re-entering credentials. Concurrent renewals share one exchange. `POST /api/session/logout` clears it.
`GET /api/auth/config` reports the enabled sign-in methods (`static_key`, `oidc`, `trusted_network`). With OIDC configured, `GET /auth/oidc/login` starts Authorization Code + PKCE and binds the login state to an HttpOnly `maya_oidc_state` cookie (`SameSite=Lax`, 10 minutes); `GET /auth/oidc/callback` verifies that cookie and the ID token/JWKS, maps claims to session scope, clears the state cookie, and sets the remembered-session cookie. OIDC sessions renew even when no static API keys are configured. `server.auth.trusted_networks` admits configured source CIDR clients without a key, equivalent to loopback trust.

### 4.1 Health and Telemetry

- `GET /health` -> `{running, loaded, loading, lazy_load, phase, load_phase, load_progress, load_detail, load_s, model, max_context, parallel, mcp_tools, api_key}`
- `GET /metrics` -> `{running, model, engine, max_context, parallel, live: {state, active, writing, reading, queued, tok_s, phase, prompt_tokens, prompt_read, prompt_total, prompt_reused, generated, max_tokens, prefill_tok_s_mean, elapsed_s, requests: [...]}, requests: [...], totals: {requests, prompt_tokens, output_tokens}, prefill_peak, decode_peak, nvme_temps: [{device, model, temp_c}], savings: {total_usd}, load: {...}}`
- `GET /api/report` -> `{schema, sanitized: true, platform, machine, python, engine, model_id, max_context, parallel, load_phase, loaded, load_s, prefill_peak_tps, decode_peak_tps, nvme_temps}`

### 4.2 Chat Streaming, Resumption, Cancellation, Vision, and Tokenization

- `POST /v1/chat/completions`
  - Request body: `{model, messages, stream: true, stream_options: {include_usage: true}, max_tokens, temperature, top_p, top_k, min_p, repetition_penalty, frequency_penalty, presence_penalty, seed, stop, enable_thinking, thinking_budget, reasoning_effort, maya_mcp, maya_resume, maya_level_default}`.
  - Vision images are encoded inline in `messages[].content[]` as `{type: "image_url", image_url: {url: "data:image/...;base64,..."}}`.
  - When `stream: true` and `maya_resume: true`, the server registers a resumable stream job, returns response header `X-Maya-Job-Id: <job_id>` and initial chunk field `maya_job_id`, continues engine generation to completion if the client socket drops, and buffers SSE chunks for replay.
  - When `maya_mcp: true` and server-side MCP tools execute, tool events are delivered on the chunk field `maya_mcp`.
- `GET /v1/maya/stream?id=<job_id>&from=<index>`
  - Replays buffered SSE chunks starting at 0-based chunk index `from` and tails live chunks until `[DONE]`. Returns `404` for unknown job IDs. Keep the next replay index with the partial answer in browser storage and reattach after a page reload. Only an explicit stop requests cancellation.
- `POST /v1/maya/cancel`
  - Request body: `{id: "<job_id>"}`. Signals the engine slot handle to stop and marks the resumable job cancelled. Returns `{ok, id, cancelled}`.
- `POST /api/tokens` and `POST /tokenize`
  - Request body: `{messages, tools?, add_generation_prompt?}` or `{content}`.
  - Returns exact text + vision token counts (`tokens`, `count`, `text_tokens`, `vision_tokens`, `images`, `exact`, `approx`).
- `POST /detokenize`
  - Request body: `{tokens: [int, ...]}` -> `{content, text}`.

### 4.3 Models, Settings, Catalog, Pull, and Leftovers

- `GET /api/models` -> `{models: [{file, ok, model, family, quant, backend, gpus, model_path, running, loaded, settings, command}], restarts, loaded, loading, load_phase, load_progress, load_detail, load_s, lazy_load, active_model, active_file}`
- `POST /api/models/switch` -> `{file}` -> `{ok, file, model, restarts}`
- `POST /api/models/settings` -> `{file, settings, dry_run?}` -> `{ok, dry_run, file, changed, diff, settings, env, command}`
- `POST /api/models/delete` -> `{file, files?, dry_run?}` -> `{ok, dry_run, deleted, file, delete_weights, freed_bytes, files}`
- `GET /api/models/leftovers` -> `{leftovers: [{path, name, bytes}], total_bytes}`
- `POST /api/models/leftovers` -> `{path}` -> `{ok, deleted, freed_bytes}`
- `POST /models/unload` -> `{ok, loaded: false, model}`
- `POST /models/load` -> `{ok, loaded: true, model}`
- `GET /api/catalog` -> `{schema: 2, models: [...6 in-scope entries...], retired_release: "v1.2.45", retired_url}`
- `POST /api/pull` -> `{model, variant?}` -> pull state snapshot (`400` with `v1.2.45` guidance for out-of-scope models)
- `GET /api/pull/status` -> `{active, status, model, variant, progress, bytes_done, bytes_total, error}`
- `POST /api/pull/cancel` -> `{ok, cancelled, state}`

### 4.4 Runtime Controls, Settings, MCP, Savings, Usage, and Updates

- `GET /api/context` -> `{context, max_context, range: {min, max}, load_s, model}`
- `POST /api/context` -> `{context}` -> `{ok, context, reloading}`
- `GET /api/thinking-budget` / `POST /api/thinking-budget` (`{budget: int | null}`) -> `{budget, supported, saved}`
- `GET /api/port` / `POST /api/port` (`{port: int}`) -> `{port, saved_port?, host?, restart_required?}`
- `GET /settings` / `POST /settings` (`{defaults: object | null}`) -> `{shared, defaults, engine, model, web_ui}`
- `GET /api/mcp` -> server MCP snapshot `{servers: [{name, status, tools: [name], error?}], tools: count}`. Also accept a list of tool descriptions.
- `GET /api/savings` -> `{total_usd, prompt_tokens, completion_tokens, models, prices}`
- `POST /api/savings/prices` -> `{<modelKey>: {input_per_m, cached_per_m, output_per_m}}` -> `{ok, prices}`
- `POST /api/savings/reset` -> `{ok, reset: true}`
- `GET /api/usage?period=<all|24h|7d|30d>` -> `{period, requests, prompt_tokens, cached_tokens, cache_write_tokens, completion_tokens, reasoning_tokens, saved_usd, models}`
- `POST /api/usage/reset` -> `{ok, reset: true}`
- `GET /api/update` / `POST /api/update` (`{action}`) -> release update status for `mw00/MayaEngine`

## 5. Security and Provenance Invariants

- All user-supplied Markdown and model output are HTML-escaped prior to formatting; raw HTML tags in assistant or user text are never injected unsanitized.
- Links in rendered Markdown only permit `http:`, `https:`, and `mailto:` schemes.
- Every rewritten `.js`, `.css`, and `.html` file under `maya_app/web/` carries `SPDX-License-Identifier: MIT` and `Spec: docs/maya-core/spec/web-ui.md` in its header.
- Third-party and binary assets (`preact.js`, `LICENSE.lucide.txt`, `fonts/OFL.txt`, `fonts/*.woff2`, `icon-*.png`, `logo-*.svg`, `sprite.svg`) retain their upstream licenses and declare `Spec: docs/maya-core/spec/web-ui.md` via header comment or `.spec` sidecar.
- Zero legacy wire paths, zero legacy browser storage prefixes, and zero banned wording appear anywhere in `maya_app/web/`.
