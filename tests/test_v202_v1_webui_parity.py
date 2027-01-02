# SPDX-License-Identifier: MIT
# Spec: docs/maya-core/spec/web-ui.md
"""Regression tests for the restored web client and its authenticated Maya routes."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import re
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from maya_app import cli
from maya_app.chat.dialects import get_dialect
from maya_app.serve import DoneStats, EngineEvent, SimpleTokenizer, create_server
from maya_app.serve.http_server import MayaHTTPServer, _parse_reasoning_effort_field
from maya_app.serve import attach, pdf, web_api


APP = Path(__file__).resolve().parents[1] / "maya_app"
WEB = APP / "web"
FAMILIES = {"qwen4moe", "ik2", "nemochonk", "glm53", "ds4", "hy4"}


class TestRestoredViews(unittest.TestCase):
    def test_component_and_asset_inventory(self):
        for name, components in {
            "chat-view": ("Greeting", "Composer", "Thread", "ThinkingPopover"),
            "sidebar": ("SavedSheet", "SearchDialog", "FolderRow"),
            "models": ("Overview", "Editor", "Storage", "Download", "Leftovers"),
            "monitor": ("GpuMap", "Hardware", "Tiers"),
            "settings": ("General", "ChatDefaults", "Tools", "Usage", "Savings", "About"),
        }.items():
            source = (WEB / (name + ".js")).read_text(encoding="utf-8")
            for component in components:
                self.assertIn("function " + component + "(", source)
        self.assertEqual({p.stem[5:] for p in WEB.glob("logo-*.svg")},
                         {"thinking-machines", "deepseek", "qwen", "mistral", "glm", "hy4"})
        self.assertFalse(list(WEB.glob("turbo*")))
        self.assertIn("Outfit", (WEB / "tokens.css").read_text(encoding="utf-8"))

    def test_translated_labels_and_placeholders(self):
        catalog = {}
        for tag in ("en", "pt-BR", "zh-CN", "ja", "es", "de"):
            catalog[tag] = json.loads((APP / "locales" / (tag + ".json")).read_text(encoding="utf-8"))
        placeholder = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*\}")
        for tag, doc in catalog.items():
            self.assertEqual(doc.keys(), catalog["en"].keys(), tag)
            for key, value in doc.items():
                self.assertTrue(value.strip(), (tag, key))
                self.assertEqual(sorted(placeholder.findall(value)),
                                 sorted(placeholder.findall(catalog["en"][key])), (tag, key))
        en = catalog["en"]
        for prompt in ("What are we building today?", "Add a model", "Chat defaults", "Hardware"):
            key = next(k for k, v in en.items() if v == prompt)
            for tag, doc in catalog.items():
                if tag != "en" and prompt != "Hardware":
                    self.assertNotEqual(doc[key], prompt, (tag, key))

    def test_restored_web_controls_and_branding(self):
        source = (WEB / "settings.js").read_text()
        self.assertIn("ANTHROPIC_BASE_URL=", source)
        self.assertIn("ANTHROPIC_AUTH_TOKEN=", source)
        self.assertNotIn("localStorage", source)
        self.assertIn("api/usage/reset?period=", source)
        for name in ("settings.js", "index.html", "manifest.webmanifest"):
            self.assertIn("MayaEngine", (WEB / name).read_text())
        self.assertEqual((WEB / "ui.js").read_text().count('from "./i18n.js"'), 1)
        models = (WEB / "models.js").read_text()
        for item in ("mdl-add__group", "Launch command", "Last used", "DFlash2", "DFly2", "DSpark"):
            self.assertIn(item, models)
        self.assertNotIn("settings.drafting", models)

    def test_pdf_fallback_without_external_programs(self):
        body = b"BT /F1 12 Tf 100 700 Td (A local PDF attachment.) Tj ET"
        raw = (b"%%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
               b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
               b"3 0 obj << /Type /Page /Parent 2 0 R /Contents 4 0 R >> endobj\n"
               b"4 0 obj << /Length %d >> stream\n%s\nendstream\nendobj\n"
               b"trailer << /Root 1 0 R >>\n%%%%EOF" % (len(body), body))
        with patch.object(pdf.shutil, "which", return_value=None):
            result = attach.extract("test.pdf", raw, want_images=False, text_limit=1024)
        self.assertEqual(result["format"], "PDF")
        self.assertIn("A local PDF attachment.", result["text"])

    def test_host_and_engine_fields_are_allowlisted(self):
        card = {"index": 1, "name": "Synthetic GPU", "mem_used": 4 << 30, "mem_total": 8 << 30, "secret": "hidden"}
        result = web_api.monitor_readings({
            "info": {"experts": 64, "spec": "mtp+lookup", "command": "hidden"},
            "stats": {"ram_used": 7, "vram_used": 42, "vram_hit": .9, "disk_gb": 2, "prompt": "hidden"},
            "gpus": [card],
        }, "qwen4moe")
        self.assertNotIn("hidden", json.dumps(result, allow_nan=False))
        self.assertEqual(result["hardware"]["gpu_mem_total"], 8 << 30)
        self.assertEqual(result["engine_info"]["speculation"], ["mtp", "lookup"])
        self.assertEqual(result["tiers"]["now"]["ram_used"], 7)

    def test_usage_and_savings_resets_are_independent(self):
        tracker = web_api.SavingsTracker()
        for source in ("web", "api"):
            tracker.record(model="ds4", prompt_tokens=500, completion_tokens=50, source=source)
        today = tracker.usage_snapshot("today")
        self.assertEqual(today["chart"]["bars"][0]["web"], 550)
        self.assertEqual(today["totals"]["read"], 1000)
        tracker.reset_savings()
        self.assertEqual(tracker.usage_snapshot("7")["requests"], 2)
        tracker.record(model="ik2", prompt_tokens=72, completion_tokens=9)
        tracker.reset_usage()
        self.assertEqual(tracker.usage_snapshot()["rows"], [])
        self.assertEqual(tracker.savings_snapshot()["prompt_tokens"], 72)


class _Engine:
    model_id = arch = "qwen4moe"
    max_context = 1048576
    parallel = 2
    is_running = True
    info = {"vision": "none"}
    last_crash = None

    def health(self):
        return dict(model=self.model_id, running=True, max_context=self.max_context,
                    parallel=2, info=self.info, stats={"vram_hit": .875})

    def generate(self, req, **kwargs):
        self.last_request = req
        done = DoneStats(generated=0, prompt_tokens=4, prompt_ms=1, decode_ms=1, finish="stop")
        return SimpleNamespace(rid=1, slot_id=0, finished=threading.Event(), stop=lambda: None, close=lambda: None,
                               iter_events=lambda **kw: iter([EngineEvent(kind="done", done=done)]))

    def close(self):
        pass


def _install_fixture(root, model):
    configs = root / "configs"
    configs.mkdir(exist_ok=True)
    path = configs / f"maya-{model}.json"
    data = {"model_id": model, "model_path": str(root / (model + ".gguf")), "backend": "hip",
            "gpus": [0], "settings": {"prefill_chunk": 256, "ablate_default": "off"}}
    for name in ("ablate", "mmproj", "drafter"):
        asset = root / f"{model}-{name}.gguf"
        asset.write_bytes(b"GGUF" + bytes(128))
        if name == "drafter":
            data["draft_model_path"] = str(asset)
        else:
            data["settings"][name] = str(asset)
    path.write_text(json.dumps(data))
    return path


class TestRestoredServer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.engine = _Engine()
        self.engine.info = {"vision": "none", "ablate": "1", "ablate_default": "0"}
        self.server = create_server(self.engine, tokenizer=SimpleTokenizer(), host="127.0.0.1", port=0, model_id="qwen4moe",
                                    data_dir=root, configs_dir=root / "configs", models_dir=root / "models",
                                    settings_file=root / "settings.json", max_body_mib=128)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(self.server.shutdown)
        self.headers = {"X-Maya-Requested-With": "MayaUI", "Content-Type": "application/json"}
        _, data, _ = self.request("/api/session", b"{}")
        self.headers.update({"X-Maya-Session": data["session_token"], "X-Maya-CSRF": data["csrf_token"]})

    def request(self, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            c.request("GET" if body is None else "POST", path, body=body,
                      headers=self.headers if headers is None else headers)
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw) if r.headers.get_content_type() == "application/json" else raw.decode(), r.headers
        finally:
            c.close()

    def test_bootstrap_keeps_strict_csp_and_meta_exchange(self):
        status, html, headers = self.request("/", headers={})
        self.assertEqual(status, 200)
        self.assertIn("script-src 'self'", headers["Content-Security-Policy"])
        self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
        self.assertIn('name="maya-session-token"', html)
        self.assertIn('name="maya-csrf-token"', html)
        self.assertIn('<script src="web/theme-init.js"></script>', html)
        self.assertNotRegex(html, r"<script(?![^>]*\bsrc=)[^>]*>")

    def test_attachment_requires_session_and_csrf(self):
        raw = br"{\rtf1\ansi Hello Maya}"
        headers = {"Content-Type": "application/octet-stream", "X-File-Name": "notes.rtf"}
        self.assertIn(self.request("/attach", raw, headers)[0], (401, 403))
        wrong = {**self.headers, **headers, "X-Maya-CSRF": "wrong"}
        self.assertEqual(self.request("/attach", raw, wrong)[0], 403)
        status, data, _ = self.request("/attach", raw, {**self.headers, **headers})
        self.assertEqual(status, 200)
        self.assertIn("Hello Maya", data["text"])

    def test_attachment_limit_and_errors(self):
        headers = {**self.headers, "Content-Type": "application/octet-stream"}
        status, _, _ = self.request("/attach", b"", {**headers, "Content-Length": str((64 << 20) + 1)})
        self.assertEqual(status, 413)
        self.assertEqual(self.request("/attach", b"", headers)[0], 400)
        self.assertEqual(self.request("/attach", b"{}")[0], 415)
        with patch.object(attach, "extract", side_effect=RuntimeError("private-path")):
            status, data, _ = self.request("/attach", b"text", headers)
        self.assertEqual(status, 400)
        self.assertNotIn("private-path", json.dumps(data))

    def test_control_routes_and_context(self):
        self.assertNotIn("model", self.request("/health", headers={})[1])
        self.assertIn(self.request("/api/mcp", headers={})[0], (401, 403))
        self.assertIn("servers", self.request("/api/mcp")[1])
        self.assertEqual(self.request("/api/context")[1]["max"], 1048576)
        self.assertEqual(self.request("/api/context", b'{"context":1048576}')[0], 200)
        catalog = self.request("/api/catalog")[1]["models"]
        self.assertEqual({m["id"] for m in catalog}, FAMILIES)
        self.assertTrue(all(m["quants"] for m in catalog))
        self.assertEqual(self.request("/api/models")[1]["max_context"], 1048576)
        self.assertEqual(self.request("/metrics")[1]["tiers"]["now"]["vram_hit"], .875)

    def test_every_effort_renders_a_distinct_prompt(self):
        for model in sorted(FAMILIES):
            levels = {"ik2": ("none", "low", "medium", "high", "max"),
                      "nemochonk": ("low", "high", "max"),
                      "hy4": ("none", "high")}.get(model, ("none", "low", "high", "max"))
            with self.subTest(model=model):
                dialect = get_dialect(model)
                renderer = MayaHTTPServer._build_template_renderer(
                    dialect, custom_renderer=cli._build_template_renderer(dialect))
                for level in levels:
                    self.assertEqual(_parse_reasoning_effort_field({"reasoning_effort": level}, dialect=dialect), level)
                prompts = [renderer([{"role": "user", "content": "Hello"}],
                                    enable_thinking=level != "none", reasoning_effort=level)
                           for level in levels]
                self.assertEqual(len(set(prompts)), len(levels), prompts)

    def test_ablation_capability_and_generation(self):
        self.assertNotIn("ablate", self.request("/health", headers={})[1])
        for route in ("/health", "/api/models"):
            self.assertEqual(self.request(route)[1]["ablate"], {"available": True, "default": False})
        body = {"messages": [{"role": "user", "content": "Hello"}]}
        for enabled in (False, True, None, "on"):
            status, response, _ = self.request("/v1/chat/completions", json.dumps({**body, "ablate": enabled}))
            self.assertEqual(status, 400 if enabled == "on" else 200, response)
            if status == 200:
                expected = {} if enabled is None else {"ablate": int(enabled)}
                self.assertEqual(self.engine.last_request.extra_params, expected)

    def save(self, path, settings):
        original = path.read_bytes()
        row = next(m for m in self.request("/api/models")[1]["models"] if m["file"] == path.name)
        self.assertTrue(row["ok"], row)
        self.assertNotIn(str(self.root), json.dumps(row))
        for preview in (True, False):
            req = {"file": path.name, "settings": settings, "dry_run": preview,
                   "expected_revision": row["revision"]}
            status, result, _ = self.request("/api/models/settings", json.dumps(req))
            self.assertEqual(status, 200, result)
            self.assertEqual(result["dry_run"], preview)
            if preview:
                self.assertEqual(path.read_bytes(), original)
                before = result["controls"]
            else:
                self.assertEqual(before, result["controls"])
        return result["controls"], json.loads(path.read_text())

    def test_companion_choices_round_trip_and_restore(self):
        for model, draft in (("ds4", "dspark"), ("glm53", "dflash2"), ("hy4", "dfly2"), ("ik2", "dspark")):
            with self.subTest(model=model):
                path = _install_fixture(self.root, model)
                controls, doc = self.save(path, {"draft": draft, "images": False, "ablate_default": "on"})
                self.assertFalse(controls["images"])
                self.assertTrue(controls["projector"])
                self.assertTrue(controls["ablate"]["default"])
                self.assertNotIn("mmproj", doc["settings"])
                self.assertEqual(controls["draft_mode"], draft)
                self.assertIn("draft_model" if draft == "dflash2" else draft, doc["settings"])
                controls, doc = self.save(path, {"draft": "off", "images": True})
                self.assertTrue(controls["images"])
                self.assertEqual(controls["external_draft"], draft)
                self.assertEqual(doc["settings"]["drafting"], "off")
                self.assertIsNone(controls["draft_mode"])
                self.assertEqual(self.save(path, {"draft": draft})[0]["draft_mode"], draft)

    def test_standard_drafting_and_paired_vision_files(self):
        path = _install_fixture(self.root, "ds4")
        cfg = json.loads(path.read_text())
        cfg["settings"]["mmproj"] = str(self.root)
        path.write_text(json.dumps(cfg))
        for name in ("vision.json", "vision.bin"):
            (self.root / name).write_bytes(b"fixture")
        for mode in ("off", "mtp", "lookup", "mtp+lookup", "auto"):
            _, doc = self.save(path, {"draft": mode})
            self.assertEqual(doc["settings"]["drafting"], mode)
        self.assertFalse(self.save(path, {"images": False})[0]["images"])
        self.assertTrue(self.save(path, {"images": True})[0]["images"])
        (self.root / "vision.bin").unlink()
        self.assertFalse(self.request("/api/models")[1]["models"][0]["projector"])

    def test_context_and_port_persist_without_live_restart(self):
        status, doc, _ = self.request("/api/context", b'{"context":8192}')
        self.assertEqual(status, 200)
        self.assertFalse(doc["reloading"])
        self.assertEqual(self.request("/api/context")[1]["saved_context"], 8192)
        self.assertEqual(self.request("/api/context")[1]["context"], self.engine.max_context)
        port = self.server.server_port
        saved = 47251 if port != 47251 else 47252
        status, doc, _ = self.request("/api/port", json.dumps({"port": saved}))
        self.assertEqual(status, 200)
        self.assertTrue(doc["restart_required"])
        live = self.request("/api/port")[1]
        self.assertEqual((live["port"], live["saved_port"]), (port, saved))

    def test_native_tuning_and_missing_assets(self):
        path = _install_fixture(self.root, "ds4")
        controls, doc = self.save(path, {"tp": "on", "mmap": "off", "fast_prefill": False,
                                         "prompt_lookup": True, "dspark_conf": 0.7, "ram_gb": 4.5})
        self.assertEqual(doc["env"]["MAYA_MULTI_GPU_MODE"], "tp")
        self.assertEqual(doc["env"]["MAYA_Q4_CPU_RAM_LANE"], "1")
        self.assertEqual(doc["env"]["MAYA_Q4_RAM_PIN_CAP_MIB"], "4608")
        self.assertEqual(doc["env"]["MAYA_DSPARK_MIN_P"], "0.7")
        self.assertEqual(doc["settings"]["prefill_chunk"], 1)
        self.assertTrue(controls["prompt_lookup"])
        _, doc = self.save(path, {"fast_prefill": True})
        self.assertEqual(doc["settings"]["prefill_chunk"], 256)
        (self.root / "ds4-mmproj.gguf").unlink()
        for settings in ({"images": True}, {"draft": "dfly2"}, {"dspark_conf": 3}, {"ram_gb": -2}):
            req = {"file": path.name, "settings": settings, "dry_run": True}
            self.assertEqual(self.request("/api/models/settings", json.dumps(req))[0], 400)

    def test_report_formats_and_period_reset(self):
        for query in ("", "?format=text"):
            status, text, headers = self.request("/api/report" + query)
            self.assertEqual(status, 200)
            self.assertEqual(headers.get_content_type(), "text/plain")
            self.assertTrue(text.startswith("MayaEngine "))
            self.assertNotIn(str(self.root), text)
        self.assertIn("model_id", self.request("/api/report?format=json")[1])
        tracker = self.server.savings_tracker
        for days in (40, 15, 3, 0):
            tracker.record(model="ds4", prompt_tokens=100, completion_tokens=10)
            tracker._events[-1]["ts"] -= 86400 * days
        for period, count in (("wrong", 4), ("today", 3), ("7", 2), ("30", 1), ("all", 0)):
            code, _, _ = self.request("/api/usage/reset?period=" + period, b"")
            self.assertEqual(code, 400 if period == "wrong" else 200)
            self.assertEqual(tracker.usage_snapshot("all")["requests"], count)
        self.assertEqual(tracker.savings_snapshot()["prompt_tokens"], 400)

    def test_amd_and_intel_drm_fallback(self):
        for i, vendor in enumerate(("0x1002", "0x8086")):
            dev = self.root / f"card{i}" / "device"
            dev.mkdir(parents=True)
            (dev / "vendor").write_text(vendor)
            (dev / ("lmem_total_bytes" if i else "mem_info_vram_total")).write_text(str(8 << 30))
            (dev / "gpu_busy_percent").write_text(str(13 + i))
            (dev / "temp1_input").write_text("46000")
            (dev / "power1_average").write_text("71000000")
        with patch.object(web_api, "_rocm_cards", return_value={}):
            cards = web_api._drm_cards(self.root)
        self.assertEqual([c["name"] for c in cards], ["AMD Radeon", "Intel Arc"])
        for i, card in enumerate(cards):
            self.assertEqual((card["util"], card["temp"], card["power"]), (13 + i, 46, 71))


    def test_rocm_indices_follow_pci_bus_not_drm_order(self):
        rocm = {"0000:03:00.0": {"name": "Discrete"}, "0000:04:00.0": {"name": "APU"}}
        for i, address in enumerate(reversed(rocm)):
            dev = self.root / address
            dev.mkdir()
            (dev / "vendor").write_text("0x1002")
            (dev / "mem_info_vram_total").write_text(str((1, 24)[i] << 30))
            drm = self.root / f"card{i}"
            drm.mkdir()
            (drm / "device").symlink_to(dev)
        with patch.object(web_api, "_rocm_cards", return_value=rocm):
            cards = web_api._drm_cards(self.root)
        self.assertEqual([(c["name"], c["mem_total"]) for c in cards],
                         [("Discrete", 24 << 30), ("APU", 1 << 30)])
