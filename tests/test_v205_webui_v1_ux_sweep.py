# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Regression tests for MayaEngine v2.0.5 Web UI V1 Parity Sweep."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import struct
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from maya_app.serve import DoneStats, EngineEvent, SimpleTokenizer, create_server
from maya_app.serve import web_api
from maya_app.serve.models_control import LiveRequestTracker, _asset, _qwen4moe_fit_data
from maya_app.serve.supervisor import ModelRuntimeSpec
from tests.test_webui_v1_parity_smoke import _CDPSession, _write_minimal_gguf, find_chromium_binary


APP = Path(__file__).resolve().parents[1] / "maya_app"
WEB = APP / "web"


class _FakeEngine:
    def __init__(self, model_id: str = "qwen4moe", max_context: int = 32768) -> None:
        self.model_id = model_id
        self.arch = model_id
        self.max_context = max_context
        self.parallel = 2
        self.is_running = True
        self.info = {"model": model_id, "vision": "none", "vram_gb": 10.0, "kv_gb": 1.0, "vram_slots": 40}
        self.last_crash = None
        self.last_request = None
        self.handshake = SimpleNamespace(info=dict(self.info))

    def start(self):
        self.is_running = True
        return self.handshake

    def health(self):
        return {
            "model": self.model_id,
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "info": dict(self.info),
            "stats": {"vram_hit": 0.9},
        }

    def generate(self, req, **kwargs):
        self.last_request = req
        done = DoneStats(generated=2, prompt_tokens=4, prompt_ms=1.0, decode_ms=2.0, finish="stop")
        return SimpleNamespace(
            rid=1,
            slot_id=0,
            finished=threading.Event(),
            stop=lambda: None,
            close=lambda: None,
            iter_events=lambda **kw: iter([
                EngineEvent(kind="tok", token_id=10),
                EngineEvent(kind="tok", token_id=2),
                EngineEvent(kind="done", done=done),
            ]),
        )

    def close(self) -> None:
        self.is_running = False


class TestV205WebUIV1ParitySweep(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.configs = self.root / "configs"
        self.configs.mkdir()
        self.models_dir = self.root / "models" / "qwen4"
        self.models_dir.mkdir(parents=True)
        self.gguf = _write_minimal_gguf(
            self.models_dir / "qwen4-test.gguf",
            {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"},
        )
        self.mmproj = _write_minimal_gguf(
            self.models_dir / "mmproj-BF16.gguf",
            {"general.architecture": "clip"},
        )
        self.cfg_path = self.configs / "qwen4moe.json"
        self.cfg_path.write_text(json.dumps({
            "model_id": "qwen4moe",
            "model_path": str(self.gguf),
            "backend": "cuda",
            "gpus": [0],
            "quant": "Q4_K_M",
            "settings": {"ctx_max": 32768, "kv": "q8"},
        }), encoding="utf-8")

        self.tok = SimpleTokenizer(vocab={10: "hello", 11: " world"}, eos_ids=(2,), think_end_id=4)
        self.engine = _FakeEngine("qwen4moe", max_context=32768)
        self.server = create_server(
            self.engine,
            tokenizer=self.tok,
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            data_dir=self.root,
            configs_dir=self.configs,
            models_dir=self.root / "models",
            settings_file=self.root / "settings.json",
            active_config_file="qwen4moe.json",
            initial_spec=ModelRuntimeSpec(
                model_id="qwen4moe",
                model_path=str(self.gguf),
                config_file="qwen4moe.json",
                max_context=32768,
            ),
        )
        self.addCleanup(self.server.stop)
        self.server.start_background()
        self.port = self.server.bound_port
        self.headers = {"X-Maya-Requested-With": "MayaUI", "Content-Type": "application/json"}
        st, doc, hdrs = self._req("POST", "/api/session", b"{}")
        self.assertEqual(st, 200)
        self.session_cookie_hdr = hdrs.get("Set-Cookie", "")
        self.headers.update({
            "X-Maya-Session": doc["session_token"],
            "X-Maya-CSRF": doc["csrf_token"],
            "Cookie": self.session_cookie_hdr.split(";", 1)[0],
        })

    def _req(self, method: str, path: str, body: bytes | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            conn.request(method, path, body=body, headers=self.headers if headers is None else headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.headers.get_content_type() == "application/json" and raw:
                data = json.loads(raw.decode("utf-8"))
            else:
                data = raw.decode("utf-8", errors="replace")
            return resp.status, data, resp.headers
        finally:
            conn.close()

    def test_preview_frame_csp_and_index_strict_csp(self) -> None:
        st_idx, _, h_idx = self._req("GET", "/", headers={})
        self.assertEqual(st_idx, 200)
        self.assertIn("script-src 'self'", h_idx.get("Content-Security-Policy", ""))
        self.assertIn("frame-ancestors 'none'", h_idx.get("Content-Security-Policy", ""))
        self.assertEqual(h_idx.get("X-Frame-Options"), "DENY")
        self.assertIn("Max-Age=86400", h_idx.get("Set-Cookie", ""))

        st_pf, pf_html, h_pf = self._req("GET", "/web/preview-frame.html", headers={})
        self.assertEqual(st_pf, 200)
        self.assertIn("preview-frame.js", pf_html)
        csp = h_pf.get("Content-Security-Policy", "")
        self.assertIn("sandbox allow-scripts allow-pointer-lock allow-modals", csp)
        self.assertIn("default-src * data: blob: 'unsafe-inline' 'unsafe-eval'", csp)
        self.assertIn("frame-ancestors 'self'", csp)
        self.assertIsNone(h_pf.get("X-Frame-Options"))
        self.assertEqual(h_pf.get("Referrer-Policy"), "no-referrer")

        st_js, pf_js, _ = self._req("GET", "/web/preview-frame.js", headers={})
        self.assertEqual(st_js, 200)
        self.assertIn("mayaPreviewHtml", pf_js)
        self.assertIn("srcdoc", pf_js)

    def test_cookie_max_age_and_stream_ttl(self) -> None:
        self.assertIn("Max-Age=86400", self.session_cookie_hdr)
        self.assertGreaterEqual(self.server.session_manager._owner_ttl_s, 86400.0)
        self.assertEqual(self.server.stream_jobs._max_live_ttl_s, 86400.0)
        self.assertEqual(self.server.stream_jobs._ttl_s, 86400.0)

    def test_live_context_reload_and_running_model_settings_restart(self) -> None:
        created: list[_FakeEngine] = []

        def _factory(spec: ModelRuntimeSpec):
            ctx = int(spec.max_context or (spec.config.get("settings") or {}).get("ctx_max") or 32768)
            eng = _FakeEngine(spec.model_id, max_context=ctx)
            created.append(eng)
            return eng

        self.server.supervisor.set_engine_factory(_factory)

        # GET /api/models advertises settings_restart and context_reload + qwen4moe_fit + mmproj projector
        st_m, doc_m, _ = self._req("GET", "/api/models")
        self.assertEqual(st_m, 200)
        self.assertTrue(doc_m["settings_restart"])
        self.assertTrue(doc_m["context_reload"])
        q4_row = next(m for m in doc_m["models"] if m["file"] == "qwen4moe.json")
        self.assertTrue(q4_row["projector"])
        self.assertIn("qwen4moe_fit", q4_row)
        self.assertIn("qwen4moe_kv_bytes", q4_row)
        self.assertIn("q8", q4_row["qwen4moe_fit"])
        self.assertIn("f16", q4_row["qwen4moe_fit"])
        self.assertIn("131072", q4_row["qwen4moe_fit"]["q8"])

        # POST /api/context triggers live reload and persists to active config
        st_c, doc_c, _ = self._req("POST", "/api/context", json.dumps({"context": 65536}).encode())
        self.assertEqual(st_c, 200)
        self.assertTrue(doc_c["reloading"])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, ctx_g, _ = self._req("GET", "/api/context")
            rl = ctx_g.get("reload") or {}
            if rl.get("state") == "done":
                break
            time.sleep(0.05)
        self.assertEqual(self.server.engine.max_context, 65536)
        saved_cfg = json.loads(self.cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_cfg["settings"]["ctx_max"], 65536)

        # POST /api/models/settings on active model triggers live restart
        _, doc_m2, _ = self._req("GET", "/api/models")
        q4_row2 = next(m for m in doc_m2["models"] if m["file"] == "qwen4moe.json")
        st_s, doc_s, _ = self._req(
            "POST",
            "/api/models/settings",
            json.dumps({
                "file": "qwen4moe.json",
                "settings": {"kv": "f16", "images": True},
                "expected_revision": q4_row2["revision"],
                "dry_run": False,
            }).encode(),
        )
        self.assertEqual(st_s, 200, doc_s)
        self.assertTrue(doc_s["restarts"])
        self.assertTrue(doc_s["controls"]["images"])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            _, h_doc, _ = self._req("GET", "/health")
            if h_doc.get("status") != "reloading":
                break
            time.sleep(0.05)
        self.assertGreaterEqual(len(created), 2)

    def test_shared_defaults_applied_to_all_three_apis(self) -> None:
        st, doc, _ = self._req(
            "POST",
            "/settings",
            json.dumps({
                "defaults": {
                    "reasoning_effort": "high",
                    "temperature": 0.75,
                    "top_p": 0.91,
                    "top_k": 32,
                    "min_p": 0.06,
                    "repeat_penalty": 1.12,
                    "frequency_penalty": 0.2,
                    "presence_penalty": 0.3,
                    "seed": 42,
                    "max_tokens": 512,
                }
            }).encode(),
        )
        self.assertEqual(st, 200, doc)
        self.assertTrue(doc["shared"])

        # OpenAI /v1/chat/completions
        st1, _, _ = self._req("POST", "/v1/chat/completions", json.dumps({
            "model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}],
        }).encode())
        self.assertEqual(st1, 200)
        req1 = self.engine.last_request
        self.assertAlmostEqual(req1.temperature, 0.75)
        self.assertAlmostEqual(req1.top_p, 0.91)
        self.assertEqual(req1.top_k, 32)
        self.assertAlmostEqual(req1.min_p, 0.06)
        self.assertAlmostEqual(req1.penalty_repeat, 1.12)
        self.assertAlmostEqual(req1.penalty_freq, 0.2)
        self.assertAlmostEqual(req1.penalty_present, 0.3)
        self.assertEqual(req1.seed, 42)
        self.assertEqual(req1.max_new, 512)

        # OpenAI /v1/responses
        st2, _, _ = self._req("POST", "/v1/responses", json.dumps({
            "model": "qwen4moe", "input": "hi",
        }).encode())
        self.assertEqual(st2, 200)
        req2 = self.engine.last_request
        self.assertAlmostEqual(req2.temperature, 0.75)
        self.assertAlmostEqual(req2.top_p, 0.91)
        self.assertEqual(req2.top_k, 32)
        self.assertEqual(req2.seed, 42)
        self.assertEqual(req2.max_new, 512)

        # Anthropic /v1/messages
        st3, _, _ = self._req("POST", "/v1/messages", json.dumps({
            "model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}],
        }).encode())
        self.assertEqual(st3, 200)
        req3 = self.engine.last_request
        self.assertAlmostEqual(req3.temperature, 0.75)
        self.assertAlmostEqual(req3.top_p, 0.91)
        self.assertEqual(req3.top_k, 32)
        self.assertEqual(req3.seed, 42)
        self.assertEqual(req3.max_new, 512)

    def test_https_same_origin_accepted_and_evil_origin_rejected(self) -> None:
        https_hdrs = {
            **self.headers,
            "Host": f"127.0.0.1:{self.port}",
            "Origin": f"https://127.0.0.1:{self.port}",
            "Sec-Fetch-Site": "same-origin",
        }
        st_ok, _, _ = self._req("GET", "/metrics", headers=https_hdrs)
        self.assertEqual(st_ok, 200)

        evil_hdrs = {
            **self.headers,
            "Host": f"127.0.0.1:{self.port}",
            "Origin": "https://evil.example",
            "Sec-Fetch-Site": "cross-site",
        }
        st_bad, _, _ = self._req("GET", "/metrics", headers=evil_hdrs)
        self.assertEqual(st_bad, 403)

    def test_metrics_requests_all_gpu_map_loop_guard_and_pcie_width(self) -> None:
        for i in range(18):
            rid = self.server.live_tracker.begin_request(prompt_tokens=10, max_tokens=20)
            self.server.live_tracker.finish_request(rid, output_tokens=5)

        st1, m_def, _ = self._req("GET", "/metrics")
        self.assertEqual(st1, 200)
        self.assertEqual(len(m_def["requests"]), 12)
        self.assertEqual(m_def["requests_kept"], 18)
        self.assertIn("loop_guard", m_def)
        self.assertIn("gpu_map", m_def)
        self.assertIn("detected", m_def["loop_guard"])

        st2, m_all, _ = self._req("GET", "/metrics?requests=all")
        self.assertEqual(st2, 200)
        self.assertEqual(len(m_all["requests"]), 18)
        self.assertEqual(m_all["requests_kept"], 18)

        # PCIe 12-column nvidia-smi parsing: row[10] current width (8), row[11] max width (16)
        fake_csv = "0, NVIDIA GeForce RTX 3060, 4096, 12288, 12, 44, 25.0, 170.0, 1, 3, 8, 16\n"
        web_api._last_cards = (0.0, [])
        with patch.object(web_api.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             patch.object(web_api.subprocess, "run", return_value=SimpleNamespace(stdout=fake_csv)), \
             patch.object(web_api, "_drm_cards", return_value=[]):
            cards = web_api._gpu_readings()
        self.assertEqual(cards[0]["pcie_width"], 8.0)
        self.assertEqual(cards[0]["pcie_width_max"], 16.0)
        self.assertEqual(cards[0]["pcie_gen_max"], 3.0)
        readings = web_api.monitor_readings({"info": {"vram_gb": 4.0}, "gpus": cards}, "qwen4moe")
        self.assertEqual(readings["hardware"]["gpu_pcie_width"], 8.0)
        self.assertEqual(readings["hardware"]["gpu_pcie_width_max"], 16.0)
        self.assertEqual(len(readings["gpu_map"]), 1)

    def test_thinking_budget_validation_anthropic_and_glm_level_default(self) -> None:
        # Invalid small budget rejected (1..255)
        self.assertEqual(self._req("POST", "/api/thinking-budget", json.dumps({"budget": 100}).encode())[0], 400)
        self.assertEqual(self._req("POST", "/api/thinking-budget", json.dumps({"budget": 2000000}).encode())[0], 400)
        st_ok, doc_ok, _ = self._req("POST", "/api/thinking-budget", json.dumps({"budget": 1024}).encode())
        self.assertEqual(st_ok, 200)
        self.assertIs(doc_ok["saved"], True)

        # Anthropic /v1/messages applies _thinking_budget_default when thinking enabled without budget_tokens
        st_a, _, _ = self._req("POST", "/v1/messages", json.dumps({
            "model": "qwen4moe",
            "thinking": {"type": "enabled"},
            "messages": [{"role": "user", "content": "hi"}],
        }).encode())
        self.assertEqual(st_a, 200)
        self.assertEqual(self.engine.last_request.think_budget, 1024)

        # Reset thinking budget to None and switch server model_id to glm53 to verify maya_level_default cap
        self.server._thinking_budget_default = None
        self.server.config.model_id = "glm53"
        st_tb, tb_doc, _ = self._req("GET", "/api/thinking-budget")
        self.assertEqual(st_tb, 200)
        self.assertEqual(tb_doc["max_level"], 32768)

        self._req("POST", "/v1/chat/completions", json.dumps({
            "model": "glm53",
            "reasoning_effort": "max",
            "maya_level_default": True,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode())
        self.assertEqual(self.engine.last_request.think_budget, 16384)

        self._req("POST", "/v1/chat/completions", json.dumps({
            "model": "glm53",
            "reasoning_effort": "max",
            "maya_level_default": False,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode())
        self.assertEqual(self.engine.last_request.think_budget, 32768)

    def test_frontend_parity_strings_and_locales(self) -> None:
        chat_view = (WEB / "chat-view.js").read_text(encoding="utf-8")
        m = re.search(r'export const THREE_SCENE_PROMPT = ("(?:\\.|[^"\\])*");', chat_view)
        self.assertIsNotNone(m)
        prompt_val = json.loads(m.group(1))
        self.assertEqual(len(prompt_val), 6966)

        chats_js = (WEB / "chats.js").read_text(encoding="utf-8")
        self.assertIn('light ? "data:," : i.url', chats_js)
        self.assertIn("authedFetch", chats_js)
        self.assertIn("auth.fetch(", chats_js)

        lib_js = (WEB / "lib.js").read_text(encoding="utf-8")
        self.assertIn("export async function authedFetch(", lib_js)

        # All 6 locales have exact key-set parity including Prompt read & new dynamic keys
        catalogs = {
            tag: json.loads((APP / "locales" / f"{tag}.json").read_text(encoding="utf-8"))
            for tag in ("en", "pt-BR", "zh-CN", "ja", "es", "de")
        }
        en_keys = set(catalogs["en"].keys())
        for key in ("web.prompt_read", "web.showAll", "web.showFewer", "web.loopGuard",
                    "web.stopAnswerEsc", "web.controlKeyNeeded", "web.controlAccessMonitor", "web.modelUnloaded"):
            self.assertIn(key, en_keys)
        for tag, doc in catalogs.items():
            self.assertEqual(set(doc.keys()), en_keys, tag)
            for k, v in doc.items():
                self.assertNotIn("\u2014", v, (tag, k))
                self.assertNotIn("\u2013", v, (tag, k))


class _SlowStreamEngine(_FakeEngine):
    """Fake engine whose stream pauses until released, enabling mid-stream close/reopen tests."""

    def __init__(self, model_id: str = "qwen4moe", max_context: int = 32768) -> None:
        super().__init__(model_id=model_id, max_context=max_context)
        self.started_ev = threading.Event()
        self.release_ev = threading.Event()
        self.mode = "html"  # "html" or "slow"

    def generate(self, req, **kwargs):
        self.last_request = req
        finished = threading.Event()
        mode = self.mode

        def _iter(**_kw):
            if mode == "html":
                yield EngineEvent(kind="tok", token_id=4)
                yield EngineEvent(kind="tok", token_id=20)
                yield EngineEvent(kind="tok", token_id=2)
                done = DoneStats(generated=3, prompt_tokens=4, prompt_ms=1.0, decode_ms=2.0, finish="stop")
                finished.set()
                yield EngineEvent(kind="done", done=done)
            else:
                yield EngineEvent(kind="tok", token_id=4)
                yield EngineEvent(kind="tok", token_id=10)
                self.started_ev.set()
                self.release_ev.wait(timeout=15.0)
                yield EngineEvent(kind="tok", token_id=11)
                yield EngineEvent(kind="tok", token_id=2)
                done = DoneStats(generated=4, prompt_tokens=4, prompt_ms=1.0, decode_ms=2.0, finish="stop")
                finished.set()
                yield EngineEvent(kind="done", done=done)

        return SimpleNamespace(
            rid=1,
            slot_id=0,
            finished=finished,
            stop=lambda: self.release_ev.set(),
            close=lambda: self.release_ev.set(),
            iter_events=_iter,
        )


class TestV205HeadlessChromiumUXSweep(unittest.TestCase):
    """End-to-end live headless Chromium verification of all v2.0.5 UX fixes."""

    def _cdp_eval(self, sess: _CDPSession, expr: str, *, context_id: int | None = None, await_promise: bool = False):
        params: dict = {"expression": expr, "returnByValue": True, "awaitPromise": await_promise}
        if context_id is not None:
            params["contextId"] = context_id
        res = sess.send("Runtime.evaluate", params)
        if "exceptionDetails" in res:
            raise AssertionError(f"JS exception: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def _wait_js(self, sess: _CDPSession, expr: str, timeout: float = 10.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            last = self._cdp_eval(sess, expr)
            if last:
                return last
            time.sleep(0.1)
        body_snip = ""
        try:
            body_snip = self._cdp_eval(sess, "document.body ? document.body.innerText.slice(0, 600) : ''")
        except Exception:
            pass
        raise AssertionError(
            f"Timed out waiting for JS condition: {expr!r} (last={last!r}, "
            f"console={sess.console_errors}, page={sess.page_errors}, http={sess.http_errors}, body={body_snip!r})"
        )

    @unittest.skipUnless(find_chromium_binary() is not None, "Chromium binary not available")
    def test_headless_chromium_full_ux_sweep(self) -> None:
        chromium = find_chromium_binary()
        assert chromium is not None
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        configs = root / "configs"
        configs.mkdir()
        mdir = root / "models" / "qwen4"
        mdir.mkdir(parents=True)
        gguf = _write_minimal_gguf(mdir / "qwen4.gguf", {"general.architecture": "qwen4moe", "general.name": "Qwen4-35B-A3B"})
        _write_minimal_gguf(mdir / "mmproj-F16.gguf", {"general.architecture": "clip"})
        cfg_path = configs / "qwen4moe.json"
        cfg_path.write_text(json.dumps({
            "model_id": "qwen4moe",
            "model_path": str(gguf),
            "backend": "cuda",
            "gpus": [0],
            "quant": "Q4_K_M",
            "settings": {"ctx_max": 32768, "kv": "q8"},
        }), encoding="utf-8")

        preview_html_reply = (
            "```html\n"
            "<!DOCTYPE html><html><head>"
            "<style>body{background:#000;color:#0f0}</style>"
            "</head><body><div id='out'>before</div>"
            "<script type='module'>document.getElementById('out').textContent='MODULE_RAN_OK';</script>"
            "</body></html>\n"
            "```"
        )
        tok = SimpleTokenizer(
            vocab={10: "Hello ", 11: "resumed world!", 20: preview_html_reply},
            eos_ids=(2,),
            think_end_id=4,
        )
        eng = _SlowStreamEngine("qwen4moe", max_context=32768)
        srv = create_server(
            eng,
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            data_dir=root,
            configs_dir=configs,
            models_dir=root / "models",
            settings_file=root / "settings.json",
            active_config_file="qwen4moe.json",
            initial_spec=ModelRuntimeSpec(
                model_id="qwen4moe",
                model_path=str(gguf),
                config_file="qwen4moe.json",
                max_context=32768,
            ),
        )

        def _factory(spec: ModelRuntimeSpec):
            ctx = int(spec.max_context or (spec.config.get("settings") or {}).get("ctx_max") or 32768)
            return _SlowStreamEngine(spec.model_id, max_context=ctx)

        srv.supervisor.set_engine_factory(_factory)
        for _ in range(18):
            rid = srv.live_tracker.begin_request(prompt_tokens=12, max_tokens=20)
            srv.live_tracker.finish_request(rid, output_tokens=6)

        self.addCleanup(srv.stop)
        srv.start_background()
        base_url = f"http://127.0.0.1:{srv.bound_port}/"
        profile_dir = root / "chrome-profile"
        profile_dir.mkdir()

        # --- Session 1: IDEAS[0] 6966 chars, HTML Preview CSP/module execution, Context reload, Models fit/restart, Monitor, and start slow stream ---
        sess = _CDPSession(chromium, profile_dir)
        contexts: dict[str, int] = {}
        orig_handle = sess._handle_event

        def _track_ctx(msg):
            if msg.get("method") == "Runtime.executionContextCreated":
                ctx_obj = (msg.get("params") or {}).get("context") or {}
                aux = ctx_obj.get("auxData") or {}
                fid = aux.get("frameId")
                if fid and aux.get("isDefault", True):
                    contexts[str(fid)] = int(ctx_obj["id"])
            orig_handle(msg)

        sess._handle_event = _track_ctx  # type: ignore[assignment]
        try:
            sess.send("Page.navigate", {"url": base_url})
            self._wait_js(sess, "document.querySelectorAll('.idea').length === 4 && document.body.textContent.includes('Qwen4-35B-A3B')")

            # 1. Full 6,966-char IDEAS[0] Neptune GLSL prompt
            self._cdp_eval(sess, "document.querySelectorAll('.idea')[0].click()")
            idea_len = self._wait_js(sess, "(document.getElementById('composer-input')?.value || '').length")
            self.assertEqual(idea_len, 6966)

            # 2. HTML Preview: send prompt, receive HTML code block, click Preview, verify inner iframe style + module script + zero CSP errors
            eng.mode = "html"
            self._cdp_eval(
                sess,
                "(() => { const ta = document.getElementById('composer-input'); "
                "ta.value = 'render html'; ta.dispatchEvent(new Event('input', {bubbles:true})); "
                "document.querySelector('form.composer button[type=submit]').click(); })()",
            )
            self._wait_js(sess, "!!document.querySelector('[data-code-preview]')")
            self._cdp_eval(sess, "document.querySelector('[data-code-preview]').click()")
            self._wait_js(sess, "document.querySelector('iframe.preview__frame')?.getAttribute('src') === 'web/preview-frame.html'")

            # Find innermost srcdoc child frame under preview-frame.html and evaluate computed style + DOM mutation
            deadline = time.monotonic() + 10.0
            inner_result = None
            while time.monotonic() < deadline:
                tree = sess.send("Page.getFrameTree").get("frameTree", {})
                outer_frames = [
                    c for c in (tree.get("childFrames") or [])
                    if "preview-frame.html" in str((c.get("frame") or {}).get("url", ""))
                ]
                if outer_frames:
                    inner_children = outer_frames[0].get("childFrames") or []
                    if inner_children:
                        inner_fid = str((inner_children[0].get("frame") or {}).get("id", ""))
                        cid = contexts.get(inner_fid)
                        if cid is not None:
                            try:
                                val = self._cdp_eval(
                                    sess,
                                    "(() => ({bg: getComputedStyle(document.body).backgroundColor, text: document.getElementById('out')?.textContent || ''}))()",
                                    context_id=cid,
                                )
                                if val and val.get("text") == "MODULE_RAN_OK":
                                    inner_result = val
                                    break
                            except AssertionError:
                                pass
                time.sleep(0.1)
            self.assertIsNotNone(inner_result, "Inner HTML preview iframe failed to execute <script type='module'>")
            self.assertEqual(inner_result["bg"], "rgb(0, 0, 0)")
            self.assertEqual(inner_result["text"], "MODULE_RAN_OK")
            self.assertEqual(sess.console_errors, [], f"Unexpected console/CSP errors: {sess.console_errors}")
            # Close Preview dialog
            self._cdp_eval(sess, "document.querySelector('.dialog .icon-btn, dialog button')?.click()")

            # 3. Settings > Chat defaults > Context slider shows 'Reload with <size>' and triggers live reload
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.includes('Settings')); if (b) b.click(); })()",
            )
            self._wait_js(sess, "!!document.querySelector('.set-nav')")
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('.set-nav button')].find(x => x.textContent.includes('Chat defaults')); if (b) b.click(); })()",
            )
            self._wait_js(sess, "!!document.getElementById('set-ctx')")
            self._cdp_eval(
                sess,
                "(() => { const el = document.getElementById('set-ctx'); const idx = Number(el.value) + 1; "
                "Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, String(idx)); "
                "el.dispatchEvent(new Event('input', {bubbles:true})); el.dispatchEvent(new Event('change', {bubbles:true})); })()",
            )
            reload_btn_text = self._wait_js(
                sess,
                "([...document.querySelectorAll('.callout button')].find(b => b.textContent.includes('Reload with'))?.textContent || '')",
            )
            self.assertIn("Reload with", reload_btn_text)
            self._cdp_eval(
                sess,
                "([...document.querySelectorAll('.callout button')].find(b => b.textContent.includes('Reload with'))).click()",
            )
            self._wait_js(
                sess,
                "!!([...document.querySelectorAll('.dialog__actions button')].find(b => b.textContent.includes('Reload with')))",
            )
            self._cdp_eval(
                sess,
                "([...document.querySelectorAll('.dialog__actions button')].find(b => b.textContent.includes('Reload with'))).click()",
            )
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and srv.engine.max_context == 32768:
                time.sleep(0.1)
            self.assertGreater(srv.engine.max_context, 32768)
            # Close Settings modal
            self._cdp_eval(sess, "document.querySelector('.set__close, .dialog__close, [aria-label=\"Close\"]')?.click()")

            # 4. Models > Engine settings: verify qwen4moe_fit text + 'Reload with' / 'Save and restart'
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Models'); if (b) b.click(); })()",
            )
            self._wait_js(sess, "!![...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Engine settings')")
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Engine settings'); if (b) b.click(); })()",
            )
            self._wait_js(sess, "!!document.querySelector('.mdl-tabs')")
            fit_text = self._wait_js(sess, "document.body.textContent.includes('mode:') ? document.body.textContent : ''")
            self.assertIn("mode:", fit_text)
            # Change context alone first and confirm 'Reload with' button appears
            self._cdp_eval(
                sess,
                "(() => { const el = document.querySelector('.mdl-panel input[type=range]'); const idx = Number(el.value) + 1; "
                "Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(el, String(idx)); "
                "el.dispatchEvent(new Event('input', {bubbles:true})); el.dispatchEvent(new Event('change', {bubbles:true})); })()",
            )
            mdl_reload_txt = self._wait_js(
                sess,
                "([...document.querySelectorAll('.mdl-edit__foot button')].find(b => b.textContent.includes('Reload with'))?.textContent || '')",
            )
            self.assertIn("Reload with", mdl_reload_txt)
            # Toggle Images (enabled because mmproj-F16.gguf was discovered!) and verify 'Save and restart' button
            self._cdp_eval(
                sess,
                "(() => { const sw = [...document.querySelectorAll('.mdl-field')].find(r => r.textContent.includes('Images'))?.querySelector('button[role=switch], input[type=checkbox]'); if (sw) sw.click(); })()",
            )
            save_restart_txt = self._wait_js(
                sess,
                "([...document.querySelectorAll('.mdl-edit__foot button')].find(b => b.textContent.includes('Save and restart'))?.textContent || '')",
            )
            self.assertIn("Save and restart", save_restart_txt)
            # Close sheet
            self._cdp_eval(sess, "([...document.querySelectorAll('.mdl-edit__foot button')].find(b => b.textContent.trim() === 'Cancel'))?.click()")

            # 5. Monitor > Show all 18 + Stopped/unloaded banner
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Monitor'); if (b) b.click(); })()",
            )
            show_all_txt = self._wait_js(
                sess,
                "([...document.querySelectorAll('button')].find(b => b.textContent.includes('Show all 19'))?.textContent || '')",
            )
            self.assertIn("Show all 19", show_all_txt)
            self._cdp_eval(
                sess,
                "([...document.querySelectorAll('button')].find(b => b.textContent.includes('Show all 19'))).click()",
            )
            self._wait_js(sess, "document.querySelectorAll('.mon tbody tr').length === 19")

            # Mark engine stopped and verify unloaded banner appears
            srv.engine.is_running = False
            self._wait_js(sess, "document.body.textContent.includes('Model unloaded')")
            srv.engine.is_running = True

            # 6. Start a slow stream on New chat, wait for first token + checkpoint, then CLOSE browser completely!
            self._cdp_eval(
                sess,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.includes('New chat')); if (b) b.click(); })()",
            )
            self._wait_js(sess, "!!document.getElementById('composer-input')")
            cur_eng = srv.engine
            cur_eng.mode = "slow"
            cur_eng.started_ev.clear()
            cur_eng.release_ev.clear()
            self._cdp_eval(
                sess,
                "(() => { const ta = document.getElementById('composer-input'); "
                "ta.value = 'slow resume test'; ta.dispatchEvent(new Event('input', {bubbles:true})); })()",
            )
            self._wait_js(sess, "(() => { const b = document.querySelector('form.composer button[type=submit]'); return !!b && !b.disabled; })()")
            self._cdp_eval(sess, "document.querySelector('form.composer button[type=submit]').click()")
            self.assertTrue(cur_eng.started_ev.wait(timeout=8.0))
            self._wait_js(sess, "document.body.textContent.includes('Hello')")
            # Wait briefly so IndexedDB/localStorage checkpoint flushes before closing browser
            time.sleep(0.7)
        finally:
            sess.close()

        # --- Session 2: Reopen brand-new Chromium process on same --user-data-dir mid-stream! ---
        sess2 = _CDPSession(chromium, profile_dir)
        stream_statuses: list[int] = []
        orig_h2 = sess2._handle_event

        def _track_net(msg):
            if msg.get("method") == "Network.responseReceived":
                resp = (msg.get("params") or {}).get("response") or {}
                if "/v1/maya/stream" in str(resp.get("url", "")):
                    stream_statuses.append(int(resp.get("status") or 0))
            orig_h2(msg)

        sess2._handle_event = _track_net  # type: ignore[assignment]
        try:
            sess2.send("Page.navigate", {"url": base_url})
            time.sleep(0.8)
            srv.engine.release_ev.set()
            resumed = self._wait_js(sess2, "document.body.textContent.includes('resumed world!')", timeout=10.0)
            self.assertTrue(resumed)
            self.assertIn(200, stream_statuses, f"Expected HTTP 200 on /v1/maya/stream, got {stream_statuses}")
            self.assertEqual(sess2.http_errors, [], f"Unexpected HTTP errors on reopen: {sess2.http_errors}")
        finally:
            sess2.close()

        # --- Session 3: Inference-scoped key shows Monitor control-access message immediately (not stuck waiting) ---
        srv_keyed = create_server(
            _FakeEngine("qwen4moe", max_context=32768),
            tokenizer=tok,
            host="127.0.0.1",
            port=0,
            model_id="qwen4moe",
            api_key="inf-only-key",
            control_api_key="ctrl-only-key",
        )
        self.addCleanup(srv_keyed.stop)
        srv_keyed.start_background()
        prof3 = root / "chrome-profile-keyed"
        prof3.mkdir()
        sess3 = _CDPSession(chromium, prof3)
        try:
            sess3.send("Page.navigate", {"url": f"http://127.0.0.1:{srv_keyed.bound_port}/"})
            self._wait_js(sess3, "!!document.querySelector('.side')")
            # Open Settings > Connect your tools and connect with inference-only key
            self._cdp_eval(
                sess3,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.includes('Settings')); if (b) b.click(); })()",
            )
            self._wait_js(sess3, "!!document.querySelector('.set-nav')")
            self._cdp_eval(
                sess3,
                "(() => { const b = [...document.querySelectorAll('.set-nav button')].find(x => x.textContent.includes('Connect')); if (b) b.click(); })()",
            )
            self._wait_js(sess3, "!!document.querySelector('input[type=password]')")
            self._cdp_eval(
                sess3,
                "(() => { const inp = document.querySelector('input[type=password]'); "
                "Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set.call(inp, 'inf-only-key'); "
                "inp.dispatchEvent(new Event('input', {bubbles:true})); })()",
            )
            time.sleep(0.15)
            self._cdp_eval(
                sess3,
                "(() => { const btn = [...document.querySelectorAll('button')].find(b => b.textContent.trim() === 'Connect'); if (btn) btn.click(); })()",
            )
            self._wait_js(sess3, "document.body.textContent.includes('Disconnect') || document.body.textContent.includes('Connected')")
            self._cdp_eval(sess3, "document.querySelector('.set__close, .dialog__close, [aria-label=\"Close\"]')?.click()")
            self._cdp_eval(
                sess3,
                "(() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.trim() === 'Monitor'); if (b) b.click(); })()",
            )
            msg_ok = self._wait_js(
                sess3,
                "document.body.textContent.includes('Control access is required to view Monitor')",
                timeout=5.0,
            )
            self.assertTrue(msg_ok)
        finally:
            sess3.close()


if __name__ == "__main__":
    unittest.main()
