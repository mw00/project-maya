# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""Phase 3D tests: clean-room maya_app/web/ rewrite, route parity, and resumable Maya streams."""

from __future__ import annotations

import codecs
import hashlib
import http.client
import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping, Sequence

from maya_app.chat.dialects import NemoChonkDialect
from maya_app.serve import (
    DoneStats,
    EngineEvent,
    GenerationRequest,
    ReadyHandshake,
    SimpleTokenizer,
    create_server,
    default_web_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = REPO_ROOT / "maya_app" / "web"
LEGACY_WEB_DIR = REPO_ROOT / "serve" / "web"
HTTP_SERVER_PY = REPO_ROOT / "maya_app" / "serve" / "http_server.py"

BANNED_WORDS = tuple(codecs.decode(tok, "rot_13") for tok in ("fgengn", "pynhqr", "byynzn")) + ("niko" + "1221",)

REWRITTEN_CODE_FILES = (
    "index.html",
    "tokens.css",
    "components.css",
    "app.css",
    "settings.css",
    "monitor.css",
    "models.css",
    "i18n.js",
    "lib.js",
    "state.js",
    "md.js",
    "ui.js",
    "server.js",
    "chats.js",
    "sidebar.js",
    "chat-view.js",
    "monitor.js",
    "models.js",
    "settings.js",
    "app.js",
)


class _IndexParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.html_attrs: dict[str, str | None] = {}
        self.title: str = ""
        self._in_title = False
        self.stylesheets: list[str] = []
        self.scripts: list[str] = []
        self.manifest: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        adict = dict(attrs)
        if tag == "html":
            self.html_attrs = adict
        elif tag == "title":
            self._in_title = True
        elif tag == "link":
            rel = (adict.get("rel") or "").lower()
            href = adict.get("href") or ""
            if rel == "stylesheet" and href:
                self.stylesheets.append(href)
            elif rel == "manifest" and href:
                self.manifest = href
        elif tag == "script" and adict.get("src"):
            self.scripts.append(str(adict["src"]))

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data


class _DelayedSlotHandle:
    def __init__(self, events: Sequence[EngineEvent], *, delay_s: float = 0.0, rid: int = 1) -> None:
        self.rid = rid
        self.slot_id = 0
        self.finished = threading.Event()
        self._events = list(events)
        self._delay_s = delay_s
        self._stop = threading.Event()
        self.stopped = False

    def iter_events(self, timeout: float | None = None):
        for ev in self._events:
            if self._stop.is_set() and ev.kind != "done":
                continue
            if self._delay_s > 0.0 and ev.kind == "tok":
                if self._stop.wait(self._delay_s):
                    continue
            yield ev
        self.finished.set()

    def stop(self) -> None:
        self.stopped = True
        self._stop.set()
        self.finished.set()


class _ScriptedWebEngine:
    def __init__(self, responses: Sequence[list[EngineEvent]], *, delay_s: float = 0.0) -> None:
        self.model_id = "qwen4moe"
        self.arch = "qwen4moe"
        self.is_running = True
        self.parallel = 2
        self.max_context = 32768
        self._responses = list(responses)
        self._idx = 0
        self._delay_s = delay_s
        self.requests: list[GenerationRequest] = []
        self.handles: list[_DelayedSlotHandle] = []
        self._on_stderr_line = None
        self.last_crash = None
        self.info = {"model": self.model_id, "arch": self.arch}
        self.handshake = ReadyHandshake(max_context=32768, parallel=2, can_stop=True, can_pause=True)

    def start(self) -> ReadyHandshake:
        self.is_running = True
        return self.handshake

    def close(self) -> None:
        self.is_running = False

    def health(self) -> dict[str, Any]:
        return {"running": self.is_running, "max_context": self.max_context, "parallel": self.parallel, "model": self.model_id}

    def generate(self, req: GenerationRequest, *, slot_timeout: float | None = 30.0) -> _DelayedSlotHandle:
        self.requests.append(req)
        evs = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        h = _DelayedSlotHandle(evs, delay_s=self._delay_s, rid=len(self.requests))
        self.handles.append(h)
        return h


class _MapTokenizer(SimpleTokenizer):
    def __init__(self, extra: Mapping[int, str]) -> None:
        super().__init__()
        self._extra = dict(extra)

    def decode_token(self, token_id: int) -> str:
        return self._extra.get(int(token_id), super().decode_token(token_id))

    def decode(self, token_ids: Sequence[int]) -> str:
        return "".join(self.decode_token(int(t)) for t in token_ids)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_sse_json_lines(raw_text: str) -> list[Any]:
    out: list[Any] = []
    for line in raw_text.splitlines():
        s = line.strip()
        if not s.startswith("data:"):
            continue
        payload = s[5:].strip()
        if payload == "[DONE]":
            out.append("[DONE]")
        else:
            out.append(json.loads(payload))
    return out


class TestPhase3DCleanroomWebAssets(unittest.TestCase):
    def test_zero_identical_blobs_vs_legacy_serve_web_and_headers(self) -> None:
        wdir = default_web_dir()
        self.assertEqual(wdir, WEB_DIR)
        spec_path = REPO_ROOT / "docs" / "maya-core" / "spec" / "web-ui.md"
        self.assertTrue(spec_path.is_file(), "clean-room spec docs/maya-core/spec/web-ui.md must exist")

        for name in REWRITTEN_CODE_FILES:
            clean_file = WEB_DIR / name
            self.assertTrue(clean_file.is_file(), f"missing rewritten asset {name}")
            text = clean_file.read_text(encoding="utf-8")
            head = text[:512]
            self.assertIn("SPDX-License-Identifier: MIT", head, f"{name} missing MIT SPDX header")
            self.assertIn("Spec: docs/maya-core/spec/web-ui.md", head, f"{name} missing Spec header")

            legacy_file = LEGACY_WEB_DIR / name
            if legacy_file.is_file():
                self.assertNotEqual(
                    _sha256(clean_file),
                    _sha256(legacy_file),
                    f"maya_app/web/{name} is byte-identical to legacy serve/web/{name}",
                )

    def test_zero_banned_words_across_maya_app(self) -> None:
        maya_app_dir = REPO_ROOT / "maya_app"
        hits: list[str] = []
        for path in sorted(maya_app_dir.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            raw = path.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            low = raw.decode("utf-8", errors="replace").lower()
            for word in BANNED_WORDS:
                if word in low:
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{word}")
        self.assertEqual(hits, [], f"banned words found in maya_app/: {hits}")

    @unittest.skipUnless(shutil.which("node"), "Node is needed to run the Markdown module")
    def test_attachment_fences_and_tables(self) -> None:
        # A file name with punctuation must consume the opening line, even while streaming.
        checks = r"""
import assert from "node:assert/strict";
import { renderMarkdownHtml as render } from "./md.js";
const file = render("```my notes.py\nprint('<img>')\n```");
assert.ok(file.includes("my notes.py"));
assert.ok(file.includes("&lt;img&gt;"));
assert.ok(!file.includes("<img>"));
assert.ok(render("```<b>\npartial").includes("&lt;b&gt;"));
const table = render("Summary\nA | B\n--- | ---\n1 | 2");
assert.ok(table.includes("<th>A</th>"));
assert.ok(table.includes("<td>2</td>"));
assert.ok(!render("[test](javascript:alert)").includes("href="));
assert.ok(render("[test](https://example.org/?a=1&b=2)").includes("?a=1&amp;b=2"));
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            for name in ("md.js", "lib.js", "state.js", "preact.js", "i18n.js"):
                shutil.copyfile(WEB_DIR / name, root / name)
            proc = subprocess.run(
                ["node", "--input-type=module"], input=checks, cwd=root,
                # Allow 30 s for node startup on a busy shared CI runner; the checks are tiny.
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipUnless(shutil.which("node"), "Node is needed to exercise the model controls")
    def test_web_catalog_and_download_route_negotiation(self) -> None:
        checks = r"""
import assert from "node:assert/strict";
import { requestDownload } from "./models.js";
import { fmtContext } from "./lib.js";
import { familyProfile, MODEL_IDS } from "./state.js";
assert.equal(fmtContext(1048576), "1M");
assert.equal(fmtContext(32768), "32K");
const ids = ["qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"];
assert.deepEqual(MODEL_IDS, ids);
assert.deepEqual(ids.map(id => familyProfile(id).id), ids);
const sent = [];
let status = 200;
globalThis.fetch = async (url, opts) => {
  assert.equal(opts.method, "POST");
  assert.equal(opts.credentials, "same-origin");
  sent.push([url, JSON.parse(opts.body)]);
  const code = url === "api/pull" ? 200 : status;
  return { ok: code === 200, status: code, text: async () => '{"active":true}' };
};
const payload = {model: "nemochonk", variant: "Maya-XS"};
const start = () => requestDownload(payload.model, payload.variant);
await assert.rejects(requestDownload("unknown", "Maya-XS"));
assert.equal(sent.length, 0);
assert.equal((await start()).active, true);
assert.deepEqual(sent.splice(0), [["api/models/download", payload]]);
for (status of [404, 405]) {
  assert.equal((await start()).active, true);
  assert.deepEqual(sent.splice(0), [["api/models/download", payload], ["api/pull", payload]]);
}
for (status of [400, 409, 500, 503]) {
  await assert.rejects(start(), err => err.status === status);
  assert.deepEqual(sent.splice(0), [["api/models/download", payload]]);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "package.json").write_text('{"type":"module"}', encoding="utf-8")
            for src in WEB_DIR.glob("*.js"):
                shutil.copyfile(src, root / src.name)
            proc = subprocess.run(
                ["node", "--input-type=module"], input=checks, cwd=root,
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_every_frontend_route_exists_in_http_server(self) -> None:
        srv_src = HTTP_SERVER_PY.read_text(encoding="utf-8")
        server_routes = set(re.findall(r'"(/[a-zA-Z0-9_./-]+)"', srv_src))

        call_re = re.compile(r'\b(?:fetch|requestJson|api)\(\s*(?:"([^"]+)"|`([^`]+)`)')
        found_routes: set[str] = set()
        for js_file in sorted(WEB_DIR.glob("*.js")):
            if js_file.name == "preact.js":
                continue
            src = js_file.read_text(encoding="utf-8")
            for m in call_re.finditer(src):
                raw_url = (m.group(1) or m.group(2) or "").strip()
                if not raw_url or raw_url.startswith("http"):
                    continue
                route = "/" + raw_url.split("?", 1)[0].lstrip("/")
                if route == "/${location.protocol}//${location.hostname}:${n}/health":
                    found_routes.add("/health")
                elif route == "/models/${op}":
                    found_routes.add("/models/load")
                    found_routes.add("/models/unload")
                else:
                    found_routes.add(route)

        # Ensure key rewritten clean routes are explicitly exercised.
        for must_have in (
            "/health",
            "/metrics",
            "/v1/chat/completions",
            "/v1/maya/stream",
            "/v1/maya/cancel",
            "/api/tokens",
            "/attach",
            "/api/mcp",
            "/api/models",
            "/api/models/switch",
            "/api/models/settings",
            "/api/models/delete",
            "/api/models/leftovers",
            "/api/catalog",
            "/api/models/download",
            "/api/pull",
            "/api/pull/status",
            "/api/pull/cancel",
            "/api/context",
            "/api/thinking-budget",
            "/api/port",
            "/api/savings",
            "/api/savings/reset",
            "/api/savings/prices",
            "/api/usage",
            "/api/usage/reset",
            "/api/update",
            "/api/report",
            "/settings",
        ):
            self.assertIn(must_have, found_routes, f"frontend no longer references {must_have}")

        missing = sorted(r for r in found_routes if r not in server_routes)
        self.assertEqual(missing, [], f"frontend calls routes missing from http_server.py: {missing}")

    def test_html_css_manifest_and_js_structure_and_dark_violet_theme(self) -> None:
        parser = _IndexParser()
        parser.feed((WEB_DIR / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(parser.html_attrs.get("data-theme"), "dark")
        self.assertEqual(parser.title.strip(), "MayaEngine")
        self.assertEqual(parser.manifest, "web/manifest.webmanifest")
        self.assertIn("web/app.js", parser.scripts)
        for href in parser.stylesheets:
            self.assertTrue(href.startswith("web/"))
            self.assertTrue((WEB_DIR / href[4:]).is_file(), f"missing stylesheet {href}")

        manifest = json.loads((WEB_DIR / "manifest.webmanifest").read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "MayaEngine")
        self.assertEqual(manifest["short_name"], "MayaEngine")
        self.assertEqual(manifest["spec"], "docs/maya-core/spec/web-ui.md")

        # Every v2.0.0 model family must use its own company SVG logo with a .spec sidecar.
        state_src = (WEB_DIR / "state.js").read_text(encoding="utf-8")
        logos = re.findall(r'logo:\s*"([^"]+)"', state_src)
        expected_logos = {
            "web/logo-qwen.svg",
            "web/logo-thinking-machines.svg",
            "web/logo-mistral.svg",
            "web/logo-glm.svg",
            "web/logo-deepseek.svg",
            "web/logo-hy4.svg",
        }
        self.assertEqual(len(logos), 6, f"expected 6 family logos, got {logos}")
        self.assertEqual(set(logos), expected_logos)
        self.assertNotIn("web/icon-32.png", logos)
        for logo in logos:
            asset = WEB_DIR / logo[4:]
            self.assertTrue(asset.is_file(), f"missing family logo {logo}")
            spec = WEB_DIR / (logo[4:] + ".spec")
            self.assertTrue(spec.is_file(), f"missing sidecar {spec.name}")
            self.assertIn("Spec: docs/maya-core/spec/web-ui.md", spec.read_text(encoding="utf-8"))

        # Verify dark-first violet theme and reserve green for the original success status tokens.
        tokens_css = (WEB_DIR / "tokens.css").read_text(encoding="utf-8")
        self.assertIn('html[data-theme="dark"]', tokens_css)
        self.assertIn("--st-accent:#8b7cff", tokens_css)
        self.assertIn('data-scheme="violet"', tokens_css)
        forbidden_green_hex = ("#00ff00", "#22c55e", "#10b981", "#16a34a", "#4ade80", "#34d399")
        for css_file in sorted(WEB_DIR.glob("*.css")):
            css_text = css_file.read_text(encoding="utf-8")
            self.assertEqual(css_text.count("{"), css_text.count("}"), f"unbalanced braces in {css_file.name}")
            low_css = css_text.lower()
            low_css = re.sub(r"--st-ok:\s*#(?:34d399|10b981);", "", low_css)
            for ghex in forbidden_green_hex:
                self.assertNotIn(ghex, low_css, f"forbidden green color {ghex} in {css_file.name}")

        # Verify JS module graph and run node --check if available.
        import_re = re.compile(r'from\s+"(\./[^"]+\.js)"')
        node_bin = shutil.which("node")
        for js_file in sorted(WEB_DIR.glob("*.js")):
            if js_file.name == "preact.js":
                continue
            src = js_file.read_text(encoding="utf-8")
            for m in import_re.finditer(src):
                target = WEB_DIR / m.group(1)[2:]
                self.assertTrue(target.is_file(), f"{js_file.name} imports missing module {m.group(1)}")
            if node_bin:
                proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True, timeout=15)
                self.assertEqual(proc.returncode, 0, f"node --check failed on {js_file.name}:\n{proc.stderr}")


class TestPhase3DLiveWebAndMayaStreamRoutes(unittest.TestCase):
    def test_live_http_serves_clean_web_assets_and_resumable_stream_and_cancel(self) -> None:
        tok = _MapTokenizer({101: "Hello", 102: " Maya", 103: "Engine!"})
        fast_evs = [
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="tok", token_id=102),
            EngineEvent(kind="tok", token_id=103),
            EngineEvent(kind="done", done=DoneStats(generated=3, prompt_tokens=4, prompt_ms=5.0, decode_ms=8.0, finish="stop")),
        ]
        slow_evs = [
            EngineEvent(kind="tok", token_id=101),
            EngineEvent(kind="tok", token_id=102),
            EngineEvent(kind="tok", token_id=103),
            EngineEvent(kind="done", done=DoneStats(generated=3, prompt_tokens=4, prompt_ms=5.0, decode_ms=80.0, finish="stop")),
        ]
        eng = _ScriptedWebEngine([fast_evs, slow_evs], delay_s=0.0)
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)
        with srv:
            port = srv.bound_port

            # 1. Static asset checks over live loopback HTTP.
            for path, want_ct, want_sub in (
                ("/", "text/html", b"MayaEngine"),
                ("/web/app.js", "javascript", b"SPDX-License-Identifier: MIT"),
                ("/web/tokens.css", "text/css", b"--st-accent:#8b7cff"),
                ("/web/manifest.webmanifest", "application/manifest+json", b'"MayaEngine"'),
                ("/fonts/outfit-latin-wght.woff2", "font/woff2", b"wOF2"),
            ):
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read()
                ct = resp.getheader("Content-Type", "")
                conn.close()
                self.assertEqual(resp.status, 200, f"GET {path} failed with {resp.status}")
                self.assertIn(want_ct, ct)
                self.assertIn(want_sub, body)

            # 2. Resumable streaming chat completion (maya_resume=True) + replay via GET /v1/maya/stream.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            req_body = json.dumps(
                {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "maya_resume": True,
                    "maya_mcp": True,
                    "maya_level_default": True,
                }
            ).encode("utf-8")
            conn.request("POST", "/v1/chat/completions", body=req_body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            job_id = resp.getheader("X-Maya-Job-Id")
            sse_text = resp.read().decode("utf-8")
            conn.close()

            self.assertEqual(resp.status, 200)
            self.assertTrue(job_id and job_id.startswith("maya-"))
            chunks = _parse_sse_json_lines(sse_text)
            self.assertEqual(chunks[-1], "[DONE]")
            self.assertEqual(chunks[0]["maya_job_id"], job_id)
            request_id = chunks[-2]["maya_request_id"]
            self.assertEqual(request_id, srv.live_tracker.snapshot()["requests"][0]["id"])
            self.assertEqual(chunks[1]["maya_request_id"], request_id)
            combined = "".join(
                c["choices"][0]["delta"].get("content", "")
                for c in chunks
                if isinstance(c, dict) and c.get("choices")
            )
            self.assertEqual(combined, "Hello MayaEngine!")

            # Replay from chunk 0 and chunk 2 via /v1/maya/stream.
            conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn2.request("GET", f"/v1/maya/stream?id={job_id}&from=2")
            r2 = conn2.getresponse()
            replayed = _parse_sse_json_lines(r2.read().decode("utf-8"))
            conn2.close()
            self.assertEqual(r2.status, 200)
            self.assertEqual(len(replayed), len(chunks) - 2)
            self.assertEqual(replayed[-2]["maya_request_id"], request_id)
            self.assertEqual(replayed[-1], "[DONE]")

            # Unknown job ID returns 404.
            conn3 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn3.request("GET", "/v1/maya/stream?id=maya-missing&from=0")
            r3 = conn3.getresponse()
            r3.read()
            conn3.close()
            self.assertEqual(r3.status, 404)

            # 3. Cancel active resumable stream via POST /v1/maya/cancel.
            eng._delay_s = 0.25
            cancel_result: dict[str, Any] = {}
            stream_done = threading.Event()
            seen_job: list[str] = []

            # Mint local session BEFORE starting slow stream so both stream creation and cancel share the same owner (P0-S1/P1-S5)
            sc = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            sc.request("POST", "/api/session", body=b"{}", headers={"Content-Type": "application/json", "X-Maya-Requested-With": "MayaUI"})
            sr = sc.getresponse()
            sdoc = json.loads(sr.read().decode("utf-8"))
            sess_tok = sdoc["session_token"]
            csrf_tok = sdoc["csrf_token"]
            sc.close()

            def _run_slow() -> None:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                c.request(
                    "POST",
                    "/v1/chat/completions",
                    body=req_body,
                    headers={"Content-Type": "application/json", "X-Maya-Session": sess_tok, "X-Maya-CSRF": csrf_tok},
                )
                r = c.getresponse()
                jid = r.getheader("X-Maya-Job-Id") or ""
                if jid:
                    seen_job.append(jid)
                r.read()
                c.close()
                stream_done.set()

            t = threading.Thread(target=_run_slow, daemon=True)
            t.start()
            deadline = time.monotonic() + 5.0
            while not seen_job and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertTrue(seen_job, "resumable job did not start in time")

            cc = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            cc.request(
                "POST",
                "/v1/maya/cancel",
                body=json.dumps({"id": seen_job[0]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "X-Maya-Session": sess_tok, "X-Maya-CSRF": csrf_tok, "X-Maya-Requested-With": "MayaUI"},
            )
            cr = cc.getresponse()
            cancel_result.update(json.loads(cr.read().decode("utf-8")))
            cc.close()
            self.assertEqual(cr.status, 200)
            self.assertTrue(cancel_result.get("ok"))
            self.assertEqual(cancel_result.get("id"), seen_job[0])
            self.assertTrue(stream_done.wait(timeout=5.0))
            t.join(timeout=2.0)

    def test_maya_mcp_flag_controls_server_mcp_streaming_and_opt_out(self) -> None:
        turn1 = '[TOOL_CALLS]docs_lookup[ARGS]{"topic":"web"}'
        turn2 = "Clean-room web UI ready."
        tok = _MapTokenizer({201: turn1, 202: turn2})
        evs1 = [EngineEvent(kind="tok", token_id=201), EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=5, finish="stop"))]
        evs2 = [EngineEvent(kind="tok", token_id=202), EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=8, finish="stop"))]
        eng = _ScriptedWebEngine([evs1, evs2, evs2])
        srv = create_server(eng, host="127.0.0.1", port=0, model_id="nemochonk", tokenizer=tok, dialect=NemoChonkDialect())
        calls: list[Mapping[str, Any]] = []
        srv.mcp_manager.register_local_tool(
            server="docs",
            name="docs_lookup",
            description="Lookup internal docs",
            handler=lambda args: (calls.append(args) or "spec ok"),
        )
        with srv:
            port = srv.bound_port
            # Streaming with maya_mcp=True + maya_resume=True emits maya_mcp events.
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "model": "nemochonk",
                        "messages": [{"role": "user", "content": "check docs"}],
                        "stream": True,
                        "maya_resume": True,
                        "maya_mcp": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = conn.getresponse()
            chunks = _parse_sse_json_lines(resp.read().decode("utf-8"))
            conn.close()
            self.assertEqual(resp.status, 200)
            self.assertEqual(len(calls), 1)
            mcp_chunks = [c["maya_mcp"] for c in chunks if isinstance(c, dict) and "maya_mcp" in c]
            self.assertTrue(any(m.get("phase") == "result" and m.get("ok") for m in mcp_chunks))

            # Non-streaming with maya_mcp=False skips server MCP tools completely.
            conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            conn2.request(
                "POST",
                "/v1/chat/completions",
                body=json.dumps(
                    {
                        "model": "nemochonk",
                        "messages": [{"role": "user", "content": "plain chat"}],
                        "stream": False,
                        "maya_mcp": False,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            r2 = conn2.getresponse()
            doc2 = json.loads(r2.read().decode("utf-8"))
            conn2.close()
            self.assertEqual(r2.status, 200)
            self.assertEqual(len(calls), 1)
            self.assertNotIn("mcp_tool_results", doc2)

    def test_six_model_official_api_prices_savings_and_config_setup(self) -> None:
        import datetime as _dt
        from maya_app.config_store import migrate_legacy_config
        from maya_app.serve.web_api import (
            DEFAULT_API_PRICES,
            SavingsTracker,
            build_in_scope_catalog,
            canonical_price_key,
            default_api_price_for,
            is_deepseek_peak_utc,
        )

        expected = {
            "qwen4moe": (0.06, 0.003, 0.36, 1.0),
            "ik2": (0.15, 0.015, 0.50, 1.0),
            "nemochonk": (0.105, 0.0125, 0.30, 1.0),
            "glm53": (0.15, 0.03, 0.50, 1.0),
            "ds4": (0.15, 0.003, 0.60, 2.0),
            "hy4": (0.07, 0.003, 0.281, 1.0),
        }
        cat = build_in_scope_catalog()
        cat_map = {m["id"]: m for m in cat["models"]}
        self.assertEqual(set(cat_map.keys()), set(expected.keys()))
        for mid, (inp, cached, out, peak) in expected.items():
            p = DEFAULT_API_PRICES[mid]
            self.assertAlmostEqual(p["input_per_m"], inp, places=6)
            self.assertAlmostEqual(p["cached_per_m"], cached, places=6)
            self.assertAlmostEqual(p["output_per_m"], out, places=6)
            self.assertAlmostEqual(p["peak_factor"], peak, places=6)
            self.assertEqual(cat_map[mid]["api_price"], p)

            # Setup config migration populates api_price automatically and preserves overrides.
            mig = migrate_legacy_config({"model_id": mid, "model_path": f"/models/{mid}.gguf"})
            self.assertEqual(mig.config["api_price"], default_api_price_for(mid))
            mig_custom = migrate_legacy_config(
                {"model_id": mid, "model_path": f"/models/{mid}.gguf", "api_price": {"output_per_m": 1.25}}
            )
            self.assertAlmostEqual(mig_custom.config["api_price"]["output_per_m"], 1.25, places=6)
            self.assertAlmostEqual(mig_custom.config["api_price"]["input_per_m"], inp, places=6)

        self.assertEqual(canonical_price_key("Mistral 5 Nano (NemoChonk-95B-A7B)"), "nemochonk")
        self.assertEqual(canonical_price_key("Hy4.1-Flash-Maya-XS.gguf"), "hy4")

        # DeepSeek peak vs off-peak calculation (Mon 02:00 UTC vs Mon 14:00 UTC).
        peak_ts = _dt.datetime(2026, 12, 28, 2, 0, tzinfo=_dt.timezone.utc).timestamp()
        off_ts = _dt.datetime(2026, 12, 28, 14, 0, tzinfo=_dt.timezone.utc).timestamp()
        self.assertTrue(is_deepseek_peak_utc(peak_ts))
        self.assertFalse(is_deepseek_peak_utc(off_ts))

        tracker = SavingsTracker()
        tracker.record(
            model="DeepSeek-V4.1-Flash",
            prompt_tokens=2_000_000,
            cached_tokens=1_000_000,
            completion_tokens=1_000_000,
            now_ts=off_ts,
        )
        off_saved = tracker.savings_snapshot()["total_usd"]
        self.assertAlmostEqual(off_saved, 0.15 + 0.003 + 0.60, places=6)

        tracker.record(
            model="DeepSeek-V4.1-Flash",
            prompt_tokens=2_000_000,
            cached_tokens=1_000_000,
            completion_tokens=1_000_000,
            now_ts=peak_ts,
        )
        total_saved = tracker.savings_snapshot()["total_usd"]
        self.assertAlmostEqual(total_saved, 3.0 * (0.15 + 0.003 + 0.60), places=6)

        # Updating a display-name alias updates its canonical model price too.
        tracker.update_prices({"Hy4.1-Flash": {"output_per_m": 0.40}})
        self.assertAlmostEqual(tracker.savings_snapshot()["prices"]["hy4"]["output_per_m"], 0.40, places=6)


if __name__ == "__main__":
    unittest.main()
