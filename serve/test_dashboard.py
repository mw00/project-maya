"""serve/test_dashboard.py - what the web app's Settings and Monitor ask the server for: the context size (its range, a
reload, the 503 while it reloads, the run config it is saved into), the engine's measured context cost, and the report.
Against the mock engine (no GPU, no pack).

    python -m unittest serve.test_dashboard -v
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (CONTEXT_MIN, MAYA_VERSION, ByteTokenizer, MockEngine, Service, StrataEngine, serve,  # noqa: E402
                          trained_context_ds4)

ROOT = Path(__file__).resolve().parents[1]


class Dashboard(unittest.TestCase):
    def setUp(self):
        os.environ["MAYA_MOCK_RELOAD_S"] = "0.3"
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nhello", max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Path(self.tmp.name) / "maya-test.json"
        self.cfg.write_text(json.dumps({"exe": "strata", "args": ["--glm-pack", "/x/pack", "--max-context", "32768"],
                                        "env": {"MAYA_GLM_RAM_GB": "20", "MY_API_KEY": "secret"}}, indent=1))
        self.svc.config_path = str(self.cfg)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                raw = resp.read()
                return resp.status, resp.headers, raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read()

    def wait_reload(self):
        for _ in range(100):
            s, _, b = self.req("GET", "/api/context")
            rl = json.loads(b)["reload"]
            if rl and rl["state"] in ("done", "failed"):
                return json.loads(b)
            time.sleep(0.05)
        self.fail("the reload did not end")

    def test_health_has_the_version(self):
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["version"], MAYA_VERSION)

    def test_health_history_thinking(self):
        """A Qwen3.x template keeps past thinking: the web chat is told to send it back (the GLM-5 one: not)."""
        s, _, b = self.req("GET", "/health")
        self.assertIs(json.loads(b)["history_thinking"], True)
        self.svc.template = ChatTemplate(ROOT / "serve/glm5_chat_template.jinja")
        s, _, b = self.req("GET", "/health")
        self.assertIs(json.loads(b)["history_thinking"], False)

    def test_context_range(self):
        s, _, b = self.req("GET", "/api/context")
        j = json.loads(b)
        self.assertEqual((s, j["context"], j["min"]), (200, 32768, CONTEXT_MIN))
        self.assertGreaterEqual(j["max"], 32768)
        self.assertEqual(j["tested"], 262144)                   # (the GLM engine's: the dashboard warns past it)

    def test_deepseek_context_range(self):
        """A DeepSeek pack: the context its ds4.txt says the model was trained for is the top (V4.1-Flash: 1M), and its
        engine is tested up to it."""
        pack = Path(self.tmp.name) / "maya-ds4"
        pack.mkdir()
        (pack / "ds4.txt").write_text("hidden_size 4096\nmax_position_embeddings 1048576\nsliding_window 128\n")
        self.assertEqual(trained_context_ds4(pack), 1048576)
        self.assertIsNone(trained_context_ds4(Path(self.tmp.name) / "nowhere"))
        (Path(self.tmp.name) / "bad").mkdir()
        (Path(self.tmp.name) / "bad" / "ds4.txt").write_text("max_position_embeddings many\n")
        self.assertIsNone(trained_context_ds4(Path(self.tmp.name) / "bad"))
        self.svc.trained_context = trained_context_ds4(pack)
        self.engine.info = dict(self.engine.info, engine_kind="ds4")
        s, _, b = self.req("GET", "/api/context")
        j = json.loads(b)
        self.assertEqual((j["max"], j["tested"]), (1048576, 1048576))
        s, _, _ = self.req("POST", "/api/context", {"max_context": 1048576})
        self.assertEqual(s, 202)
        self.assertEqual((self.wait_reload()["context"]), 1048576)
        s, _, _ = self.req("POST", "/api/context", {"max_context": 2097152})   # (past what it was trained for)
        self.assertEqual(s, 400)

    def test_reload_changes_the_context_and_saves_it(self):
        s, _, b = self.req("POST", "/api/context", {"max_context": 65536})
        self.assertEqual(s, 202)
        j = self.wait_reload()
        self.assertEqual((j["reload"]["state"], j["context"]), ("done", 65536))
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(json.loads(self.cfg.read_text())["env"]["MAYA_GLM_RAM_GB"], "20")   # the rest kept
        self.assertGreaterEqual(j["load_s"], 0.3)       # (how long that load took: the page's estimate of the next)
        # the setup's own size is kept for the Models page's "Reset to the setup's values", through later reloads
        self.assertEqual(json.loads(self.cfg.read_text())["installer"]["as_set_up"]["context"], 32768)
        self.req("POST", "/api/context", {"max_context": 16384})
        self.wait_reload()
        self.assertEqual(json.loads(self.cfg.read_text())["installer"]["as_set_up"]["context"], 32768)

    def test_metrics_say_whether_deepseek_drafts(self):
        # DeepSeek's engine does not say it drafts with DSpark: the server does (the Monitor's Speculation), and only
        # for a DeepSeek config
        s, _, b = self.req("GET", "/metrics")
        self.assertNotIn("dspark", json.loads(b)["engine"])
        for on in (True, False):
            self.svc.dspark = on
            s, _, b = self.req("GET", "/metrics")
            self.assertIs(json.loads(b)["engine"]["dspark"], on)

    def test_metrics_list_the_drafters_that_run(self):
        # the Monitor's Speculation: the drafters this engine runs with, per model engine; empty = drafting is off
        from serve.server import request_spec_off, speculation_modes
        cases = [
            ({"engine_kind": "glm-fast", "mtp": 1, "dflash": 0}, {}, ["MTP"]),
            ({"engine_kind": "glm-fast", "mtp": 1, "dflash": 1}, {}, ["DFlash2"]),      # (DFlash decode takes the request first)
            ({"engine_kind": "glm-fast", "mtp": 0, "dflash": 1}, {}, ["DFlash2"]),
            ({"engine_kind": "glm-fast", "mtp": 0, "dflash": 0}, {}, []),
            ({"engine_kind": "qwen", "mtp": 1, "lookup": 3}, {}, ["MTP", "Lookup"]),
            ({"engine_kind": "qwen", "mtp": 0, "lookup": 0}, {}, []),
            ({"engine_kind": "mm3", "dspark": 1}, {}, ["DSpark"]),
            ({"engine_kind": "mm3", "dspark": 0}, {}, []),
            ({"engine_kind": "hy4", "dspark": 0, "mtp": 0}, {}, []),                   # (maya-hy4: drafting off)
            ({"engine_kind": "hy4", "dspark": 0, "mtp": 0, "dfly2": 1}, {}, ["DFly2"]),
            ({"engine_kind": "hy4", "dspark": 0, "mtp": 0, "dfly2": 0}, {}, []),
            ({"engine_kind": "ds4"}, {"dspark": True, "lookup": True}, ["DSpark", "Lookup"]),
            ({"engine_kind": "ds4"}, {"dspark": False, "lookup": True}, ["Lookup"]),
            ({"engine_kind": "ds4"}, {"dspark": False, "lookup": False}, []),
            # (maya-ling: its INFO spec=, what its start decided - mtp= only says the draft block is loaded)
            ({"engine_kind": "ling", "dspark": 0, "mtp": 1, "spec": "mtp+lookup"}, {}, ["MTP", "Lookup"]),
            ({"engine_kind": "ling", "dspark": 0, "mtp": 1, "spec": "mtp"}, {}, ["MTP"]),
            ({"engine_kind": "ling", "dspark": 0, "mtp": 1, "spec": "lookup"}, {}, ["Lookup"]),
            ({"engine_kind": "ling", "dspark": 0, "mtp": 1, "spec": "off"}, {}, []),
            ({"engine_kind": "ling", "dspark": 0, "mtp": 0, "spec": "off"}, {}, []),
            ({"engine_kind": "glm-fast", "mtp": 1, "spec": "off"}, {}, ["MTP"]),       # (spec= read for Ling only)
        ]
        for info, kw, want in cases:
            with self.subTest(info=info, kw=kw):
                self.assertEqual(speculation_modes(info, **kw), want)
        self.assertTrue(request_spec_off({"strata_tune": {"spec": 1}}))
        self.assertFalse(request_spec_off({"strata_tune": {"spec": 4}}))
        self.assertFalse(request_spec_off({}))
        self.assertFalse(request_spec_off(None))
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["engine"]["speculation"], [])               # (the mock engine drafts nothing)
        self.engine.info.update(mtp=1)
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["engine"]["speculation"], ["MTP"])

    def test_nemochonk_running_capacity_and_drafters(self):
        self.engine.info.update(engine_kind="nemochonk", spec="mtp+lookup")
        self.engine.multi = 4
        engine = json.loads(self.req("GET", "/metrics")[2])["engine"]
        self.assertEqual((engine["parallel"], engine["speculation"]), (4, ["MTP", "Lookup"]))
        self.engine.multi = 0
        self.engine.info.update(spec="off")
        engine = json.loads(self.req("GET", "/metrics")[2])["engine"]
        self.assertEqual((engine["parallel"], engine["speculation"]), (1, []))

    def test_stat_lines_carry_the_draft_counts_and_the_ssd_bytes(self):
        # the engines' STAT lines (GLM, CYBER-FROST, DeepSeek, MiniMax): live draft_acc / draft_off and disk_gb reach the
        # Monitor's tiers.now as numbers
        class Stub:
            pass
        eng = Stub()
        StrataEngine._parse_stat(eng, "STAT tok_s=31.20 vram_hit=0.9100 vram_used=300 ram_used=500 ram_gb=20.3 "
                                      "vram_gb=12.5 disk_gb=31.4 draft_acc=124 draft_off=200")
        self.assertEqual((eng.stat["draft_acc"], eng.stat["draft_off"], eng.stat["disk_gb"]), (124.0, 200.0, 31.4))
        self.engine.stat = dict(eng.stat)
        now = json.loads(self.req("GET", "/metrics")[2])["tiers"]["now"]
        self.assertEqual((now["draft_acc"], now["draft_off"], now["disk_gb"]), (124.0, 200.0, 31.4))

    def test_requests_carry_the_drafts_offered_and_kept(self):
        # the page's last-answer acceptance: the engine's DONE counts reach the request row, None when it reported none
        self.engine.last = None
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        row = json.loads(self.req("GET", "/metrics")[2])["requests"][0]
        self.assertIn("drafts_offered", row)
        self.assertIn("spec_off", row)
        self.assertFalse(row["spec_off"])

    def test_chat_gets_503_while_reloading(self):
        os.environ["MAYA_MOCK_RELOAD_S"] = "1.5"
        self.req("POST", "/api/context", {"max_context": 16384})
        s, h, b = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 503)
        self.assertEqual(h.get("Retry-After"), "30")
        self.assertIn("reloading", json.loads(b)["error"]["message"])
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["status"], "reloading")
        self.wait_reload()
        s, _, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)

    def test_out_of_range_and_foreign_pages_are_refused(self):
        s, _, _ = self.req("POST", "/api/context", {"max_context": 100})
        self.assertEqual(s, 400)
        s, _, _ = self.req("POST", "/api/context", {"max_context": 65536}, {"Origin": "http://evil.example"})
        self.assertEqual(s, 403)
        r = urllib.request.Request(self.base + "/api/context", method="POST", data=b"max_context=65536",
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=10)
        self.assertEqual(cm.exception.code, 415)
        cm.exception.close()

    def test_report_leaves_secrets_out(self):
        s, h, b = self.req("GET", "/api/report")
        text = b.decode()
        self.assertEqual(s, 200)
        self.assertIn("Project Maya", text)
        self.assertIn("MAYA_GLM_RAM_GB", text)   # (a config's settings under the names users see)
        self.assertNotIn("secret", text)

    def test_token_count_matches_the_prompt(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello there"},
                {"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/api/tokens", {"messages": msgs, "reasoning_effort": "high"})
        j = json.loads(b)
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, j["tokens"], j["approximate"]), (200, len(ids), False))
        s, _, b = self.req("POST", "/api/tokens", {"messages": msgs + [{"role": "user", "content": [
            {"type": "text", "text": "and this"}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]})
        self.assertTrue(json.loads(b)["approximate"])

    def test_tokenize_and_detokenize(self):
        """POST /tokenize and /detokenize in llama.cpp's and vLLM's forms: a text's ids (its special tokens' text as
        those tokens unless parse_special is false), a chat request's prompt as prepare() makes it, and the text back."""
        tok = ByteTokenizer()
        s, _, b = self.req("POST", "/tokenize", {"content": "hi<|im_end|>"})
        self.assertEqual((s, json.loads(b)["tokens"]), (200, tok.encode("hi<|im_end|>", parse_special=True)))
        s, _, b = self.req("POST", "/tokenize", {"model": "m", "prompt": "hi<|im_end|>", "parse_special": False})
        j = json.loads(b)
        self.assertEqual((j["tokens"], j["count"]), (tok.encode("hi<|im_end|>"), len("hi<|im_end|>")))
        self.assertEqual(j["max_model_len"], self.svc.engine.max_context)
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/tokenize", {"messages": msgs, "reasoning_effort": "high"})
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, json.loads(b)["tokens"]), (200, ids))
        s, _, b = self.req("POST", "/detokenize", {"tokens": ids})
        j = json.loads(b)
        self.assertEqual((s, j["content"]), (200, tok.decode(ids)))
        self.assertEqual(j["prompt"], j["content"])
        for path, body in (("/tokenize", {"content": 3}), ("/tokenize", {}), ("/detokenize", {"tokens": [1, -1]}),
                           ("/detokenize", {"tokens": "1,2"})):
            s, _, _ = self.req("POST", path, body)
            self.assertEqual(s, 400, (path, body))

    def test_apply_template(self):
        """POST /apply-template renders messages through the loaded chat template without running inference."""
        msgs = [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "first"},
            {"role": "assistant", "reasoning_content": "thought", "content": "reply"},
            {"role": "user", "content": "second"},
        ]
        s, _, b = self.req("POST", "/apply-template", {"messages": msgs, "reasoning_effort": "high"})
        self.assertEqual(s, 200)
        j = json.loads(b)
        self.assertIsInstance(j["prompt"], str)
        messages, tools, kw = self.svc.chat_prompt({"messages": msgs, "reasoning_effort": "high"})
        expected = str(self.svc.template.render(messages, tools=tools, **kw))
        self.assertEqual(j["prompt"], expected)
        for bad in ({}, {"messages": "not-a-list"}, {"messages": 123}):
            s, _, _ = self.req("POST", "/apply-template", bad)
            self.assertEqual(s, 400, bad)

    def test_peak_decode_speed(self):
        # the Monitor's peak decode: the fastest answer since the server started, of PEAK_MIN_TOKENS tokens or more
        from serve.server import PEAK_MIN_TOKENS
        s, _, b = self.req("GET", "/metrics")
        self.assertIsNone(json.loads(b)["totals"]["peak_decode"])
        end = self.engine.script[-1:]                                  # (its end-of-turn token)
        self.engine.script = self.engine.scripts[0] = ByteTokenizer().encode("</think>\n\n" + "a long enough answer " * 3) + end
        self.engine.tok_s = 4000
        rows = []
        for _ in range(3):
            self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            rows.append(json.loads(self.req("GET", "/metrics")[2])["requests"][0])
        peak = json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"]
        top = max(rows, key=lambda r: r["decode_tok_s"])
        self.assertEqual((peak["tok_s"], peak["tokens"], peak["time"]), (top["decode_tok_s"], top["output_tokens"], top["time"]))
        self.assertGreaterEqual(peak["tokens"], PEAK_MIN_TOKENS)
        _, _, b = self.req("GET", "/metrics/prometheus")
        self.assertIn(f"maya:decode_peak_tokens_seconds {peak['tok_s']}", b.decode())
        # a short answer, however fast, is not the peak
        self.engine.tok_s = 400000
        self.req("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 5,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"], peak)

    def test_peak_decode_follows_the_live_figure(self):
        # a live Decode reading above the peak is the peak in the same /metrics answer (the owner's screenshot: 30.0
        # live, peak 27.8), rounded as shown; a reading before PEAK_MIN_TOKENS tokens is not
        from serve.server import PEAK_MIN_TOKENS, RequestStat
        svc, now = self.svc, time.time()
        svc.totals["peak_decode"] = {"tok_s": 27.8, "tokens": 400, "time": now - 60}
        r = RequestStat()
        r.first_token = now - 10
        with svc.status_lock:
            svc.status.update(busy=True, generated=PEAK_MIN_TOKENS - 1)
            svc.current_requests.add(r)
            svc.latest_request = r
        try:
            r.base = (now - 1, 0); r.samples.append((now, PEAK_MIN_TOKENS - 1))   # 31 tok/s, but only 31 tokens
            m = json.loads(self.req("GET", "/metrics")[2])
            self.assertEqual(m["totals"]["peak_decode"]["tok_s"], 27.8)
            for k, n in enumerate((300, 330, 310)):                   # 300, 330, 310 tok/s live, one a reading
                r.samples.clear(); r.base = (time.time() - 1, 1000 * k); r.samples.append((time.time(), 1000 * k + n))
                m = json.loads(self.req("GET", "/metrics")[2])
                self.assertGreaterEqual(m["totals"]["peak_decode"]["tok_s"], m["live"]["tok_s"])
            self.assertAlmostEqual(m["totals"]["peak_decode"]["tok_s"], 330, delta=2)
            self.assertEqual(m["totals"]["peak_decode"]["tokens"], 1330)
            self.assertEqual(round(m["totals"]["peak_decode"]["tok_s"], 1), m["totals"]["peak_decode"]["tok_s"])
        finally:
            with svc.status_lock:
                svc.status.update(busy=False)
                svc.current_requests.discard(r)

    def test_requests_record_their_api(self):
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["requests"][0]["api"], "openai")


class Port(unittest.TestCase):
    """The dashboard's Port: saved into the config and Maya's start script for it; a busy, a reserved or the same port is
    refused with nothing saved; only Maya's own page may move the server.  (No restart here: maya.py did not start this
    server, so the port applies from the next start - the restart itself is maya.py's RESTART_EXIT, tested there.)"""

    def setUp(self):
        os.environ.pop("MAYA_RESTART_ON_UPDATE", None)
        Dashboard.setUp(self)
        self.script = Path(self.tmp.name) / "run-maya-test.bat"
        self.script.write_bytes(b"@echo off\r\npython maya.py --config " + str(self.cfg).encode() + b" --port 8080 %*\r\n")

    tearDown = Dashboard.tearDown
    req = Dashboard.req

    @staticmethod
    def free_port():
        import socket
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def test_saved_and_reported(self):
        s, _, b = self.req("GET", "/api/port")
        info = json.loads(b)
        self.assertEqual((s, info["port"], info["restarts"]), (200, self.httpd.server_address[1], False))
        n = self.free_port()
        s, _, b = self.req("POST", "/api/port", {"port": n})
        self.assertEqual((s, json.loads(b)), (202, {"port": n, "restarts": False}))
        self.assertEqual(json.loads(self.cfg.read_text())["port"], n)
        self.assertEqual(json.loads(self.cfg.read_text())["args"][-1], "32768")   # (the rest kept)
        self.assertIn(f"--port {n} %*\r\n".encode(), self.script.read_bytes())   # (CR LF kept)

    def test_refused_with_nothing_saved(self):
        import socket
        busy = socket.socket()
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        try:
            for port in (busy.getsockname()[1], 80, self.httpd.server_address[1], "x"):
                s, _, b = self.req("POST", "/api/port", {"port": port})
                self.assertEqual(s, 400, port)
        finally:
            busy.close()
        s, _, _ = self.req("POST", "/api/port", {"port": self.free_port()}, {"Origin": "http://elsewhere.example"})
        self.assertEqual(s, 403)
        self.assertNotIn("port", json.loads(self.cfg.read_text()))
        self.assertIn(b"--port 8080 %*", self.script.read_bytes())


class ContextCost(unittest.TestCase):
    """The GLM engine's start lines give what its context costs in VRAM, summed over its GPUs."""

    def test_parsed_from_the_start_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "engine.log"
            log.write_text("old start\nglm fast: CUDA0 VRAM before the expert pool: 4.0 of 31.7 GB in use - dense weights 3.1, "
                           "state/KV (16384 ctx) 0.40, activations 0.1\n"
                           "this start\nglm fast: CUDA0 VRAM before the expert pool: 4.4 of 31.7 GB in use - dense weights 3.1, "
                           "state/KV (32768 ctx) 0.66, activations 0.1\n"
                           "glm fast: CUDA1 VRAM before the expert pool: 4.3 of 31.7 GB in use - dense weights 2.9, "
                           "state/KV (32768 ctx) 0.65, activations 0.1\n")
            eng = StrataEngine.__new__(StrataEngine)
            eng.log_path, eng.info = str(log), {}
            eng._context_cost(log.read_text().index("this start"))
            self.assertEqual((eng.info["kv_ctx"], eng.info["kv_gb"]), (32768, 1.31))

    def test_set_context_rewrites_the_command(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.spawn = ("strata", ["--glm-pack", "p", "--max-context", "32768"], None, None, None)
        eng.set_context(131072)
        self.assertEqual(eng.spawn[1], ["--glm-pack", "p", "--max-context", "131072"])


GB = 2**30
# the 3090 alone with EXL3-4.05bpw and DFlash2, as its start measured it (glm fast: CUDA0 VRAM before the expert pool ...)
LINE = ("VRAM dev=0 pci=0000:01:00.0 total=25296896000 free=751828992 weights=6678575104 kv=665719603 kv_ram=0 "
        "act=107374182 drafter=751828992 window=246415360 pool=15536793108 tail=7945689497 borrow=7945689497 "
        "vision=0 slots=1231 ctx=32768 layers=0-45\n")


class GpuMap(unittest.TestCase):
    """What fills each GPU: the engine's VRAM lines, joined with NVML's cards and processes (serve/gpu_map.py)."""

    def setUp(self):
        from serve import gpu_map
        self.gm = gpu_map
        self.r = gpu_map.parse(LINE)

    def card(self, used, procs, index=0, pci="0000:01:00"):
        return {"index": index, "pci": pci, "name": "NVIDIA GeForce RTX 3090", "used": used, "total": 25296896000,
                "procs": procs}

    def test_parse(self):
        self.assertEqual((self.r["dev"], self.r["pci"], self.r["layers"], self.r["slots"]), (0, "0000:01:00", [0, 45], 1231))
        self.assertEqual(self.r["pool"], 15536793108)
        self.assertIsNone(self.gm.parse("INFO context=32768"))
        self.assertEqual(self.gm.pci_key("00000000:0A:00.0"), "0000:0a:00")

    def test_hy4_tensor_parallel_lines(self):
        # maya-hy4's VRAM lines (Model::vram_lines): the head's GPU (the output head's share, the MTP block and its
        # scratch as the drafter, a helper's slices of the experts) and eight members of one tensor-parallel group, each
        # with slices of every layer's experts - layers [0, 42) - and its group's size; they hold the same slots, so the
        # room a member has beyond the group's least free stays idle
        head = self.gm.parse(f"VRAM dev=0 pci=0000:3b:00.0 total={24 * GB} free={4 * GB} weights={GB // 3} kv=0 kv_ram=0 "
                             f"act=0 drafter={6 * GB} window=0 pool={9 * GB} helper=0 tail=0 borrow=0 vision=0 "
                             f"vision_own=0 prompt={2 * GB} tp=0 tp_n=1 slots=13981 ctx=262144 layers=0-42")
        members = [self.gm.parse(f"VRAM dev={d} pci=0000:{0x40 + d:02x}:00.0 total={16 * GB} free={GB // (2 + d % 2)} "
                                 f"weights={GB} kv={2 * GB} kv_ram=0 act=0 drafter={GB // 50} window=0 pool={9 * GB} "
                                 f"helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt={GB} tp=0 tp_n=8 slots=14022 "
                                 f"ctx=262144 layers=0-42") for d in range(1, 9)]
        self.assertEqual((head["tp_n"], head["layers"], head["slots"], head["drafter"]), (1, [0, 42], 13981, 6 * GB))
        gs = self.gm.view([head] + members, [], engine_pid=100)
        self.assertEqual(len(gs), 9)
        self.assertEqual({k: v for k, v in gs[0]["parts"].items() if v and k != "rest"},
                         {"weights": GB // 3, "prompt": 2 * GB, "drafter": 6 * GB, "pool": 9 * GB})
        self.assertNotIn("tp_group", gs[0])                                  # (the head's GPU: no group)
        self.assertEqual({g["tp_group"] for g in gs[1:]}, {1})
        self.assertEqual({g["tp_room"] for g in gs[1:]}, {min(g["free"] for g in gs[1:])})
        self.assertEqual(gs[1]["parts"]["kv"], 2 * GB)

    def test_helper_pool_is_accounted_separately_from_drafter_and_rest(self):
        helper = 20_000_000_000
        r = self.gm.parse(f"VRAM dev=2 pci=0000:0f:00.0 total={32 * GB} free={5 * GB} "
                          f"weights=0 kv=0 act=0 drafter={4 * GB} pool=0 helper={helper} slots=0 layers=-1--1")
        (g,) = self.gm.view([r], [], engine_pid=100)
        self.assertEqual(g["parts"]["helper"], helper)
        self.assertEqual(g["parts"]["drafter"], 4 * GB)
        self.assertEqual(g["parts"]["rest"], 23 * GB - helper)
        self.assertIsNone(g["layers"])
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])
        merged = self.gm.merge([r, dict(dev=2, helper=1024, free=5 * GB)])
        self.assertEqual(merged[0]["helper"], helper + 1024)

    def test_helper_pool_and_primary_pool_on_one_card_do_not_overlap(self):
        r = dict(self.r, helper=2 * GB)
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool", "helper"))
        card = dict(self.card(engine + GB, {100: engine + GB}), total=32 * GB)
        (g,) = self.gm.view([r], [card], engine_pid=100)
        self.assertEqual(g["parts"]["helper"], 2 * GB)
        self.assertEqual(g["parts"]["pool"], r["pool"])
        self.assertEqual(g["parts"]["rest"], GB)
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])

    def test_nvml_tells_the_engine_from_other_programs(self):
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, other = engine + 400 * 2**20, 600 * 2**20
        (g,) = self.gm.view([self.r], [self.card(own + other, {100: own, 200: other})], engine_pid=100)
        self.assertEqual((g["index"], g["measured"]), (0, "nvml"))
        self.assertEqual(g["parts"]["rest"], 400 * 2**20)        # the CUDA context and the small buffers
        self.assertEqual(g["parts"]["other"], other)
        self.assertEqual(g["parts"]["drafter"], self.r["drafter"] + self.r["window"])
        self.assertEqual(g["free"], g["total"] - own - other)
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])

    def test_the_drivers_reserve_is_not_another_program(self):
        # (9 GPUs, the engine alone on each: NVML's used memory ~0.58 GB beyond its process - the driver's reserve)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, reserve = engine + 500 * 2**20, 590 * 2**20
        (g,) = self.gm.view([self.r], [self.card(own + reserve, {100: own})], engine_pid=100)
        self.assertEqual((g["parts"]["other"], g["parts"]["rest"]), (0, 500 * 2**20 + reserve))

    def test_found_by_pci_not_by_place(self):
        cards = [self.card(1 * GB, {}, index=0, pci="0000:02:00"), self.card(23 * GB, {100: 22 * GB}, index=1)]
        (g,) = self.gm.view([self.r], cards, engine_pid=100)
        self.assertEqual(g["index"], 1)

    def test_without_nvml_the_start_measurement(self):
        (g,) = self.gm.view([self.r], [], engine_pid=100)
        start = self.r["total"] - self.r["free"]
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        self.assertEqual((g["measured"], g["parts"]["rest"], g["parts"]["other"]), ("start", start - engine, 0))
        self.assertEqual(g["free"], self.r["free"])

    def test_the_vision_encoder_has_the_tail(self):
        r = dict(self.r, vision=self.r["tail"])
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool")) - r["tail"]
        own, enc = engine + 400 * 2**20, r["tail"] - 50 * 2**20
        (g,) = self.gm.view([r], [self.card(own + enc, {100: own, 300: enc})], 100, vision_pid=300, vision_lent=True)
        self.assertTrue(g["vision_lent"])
        self.assertEqual((g["parts"]["pool"], g["parts"]["vision"]), (r["pool"] - r["tail"], enc))
        self.assertEqual(g["parts"]["other"], 0)

    def test_a_vision_tower_in_the_engines_process(self):
        # (strata-ds4: the tower on the first GPU inside the engine - vision_own, not a pool tail lent to another process)
        r = dict(self.r, vision_own=318 * 2**20)
        engine = sum(r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own = engine + r["vision_own"] + 400 * 2**20
        (g,) = self.gm.view([r], [self.card(own, {100: own})], engine_pid=100)
        self.assertEqual((g["parts"]["vision"], g["vision_own"]), (r["vision_own"], r["vision_own"]))
        self.assertEqual((g["parts"]["rest"], g["parts"]["other"]), (400 * 2**20, 0))   # the CUDA context, not vision
        (s,) = self.gm.view([r], [], engine_pid=100)             # (no NVML: the start's measurement)
        self.assertEqual(s["parts"]["vision"], r["vision_own"])
        self.assertEqual(sum(s["parts"].values()) + s["free"], s["total"])

    def test_an_engine_run_through_a_launcher(self):
        # (the engine's command a script that runs `nsys launch` (pid 63), which starts the engine (85) as a grandchild:
        # NVML lists 85 - found among the launcher's tree; the launcher's pid alone found nothing, and the engine's own
        # growth since the start's measurement was drawn as other programs)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        own, reserve, other = engine + 500 * 2**20, 128 * 2**20, 600 * 2**20
        tree = {63, 84, 85}
        (g,) = self.gm.view([self.r], [self.card(own + reserve, {85: own})], engine_pid=tree)
        self.assertEqual((g["measured"], g["parts"]["other"], g["parts"]["rest"]), ("nvml", 0, 500 * 2**20 + reserve))
        (g,) = self.gm.view([self.r], [self.card(own + reserve + other, {85: own, 200: other})], engine_pid=tree)
        self.assertEqual((g["parts"]["other"], g["parts"]["rest"]), (other, 500 * 2**20 + reserve))   # a real one
        r = dict(self.r, vision=self.r["tail"])                  # (the on-demand encoder, run through one too)
        enc = r["tail"] - 50 * 2**20
        own = engine - r["tail"] + 400 * 2**20
        (g,) = self.gm.view([r], [self.card(own + enc, {85: own, 301: enc})], tree, vision_pid={300, 301},
                            vision_lent=True)
        self.assertEqual((g["parts"]["vision"], g["parts"]["other"], g["parts"]["rest"]), (enc, 0, 400 * 2**20))

    def test_the_engine_not_listed_the_start_measurement(self):
        # (NVML lists the engine under a pid the server can't name - a pid namespace it does not share: the card is
        # drawn from the start's measurement, as without NVML)
        engine = sum(self.r[k] for k in ("weights", "kv", "act", "drafter", "window", "pool"))
        (g,) = self.gm.view([self.r], [self.card(engine + GB, {450462: engine + GB})], engine_pid=65)
        start = self.r["total"] - self.r["free"]
        self.assertEqual((g["measured"], g["parts"]["rest"]), ("start", start - engine))

    def test_never_more_than_the_card(self):
        (g,) = self.gm.view([self.r], [self.card(26 * GB, {100: 25 * GB, 200: 2 * GB})], engine_pid=100)
        self.assertLessEqual(sum(g["parts"].values()), g["total"])
        self.assertEqual(g["free"], 0)

    def test_strata_ds4s_prompt_buffers_and_tensor_parallel(self):
        # (strata-ds4 at --tp 8: a 5060 Ti of the group of 8 - its prompt chunks' buffers and tensor parallel's copies
        # told apart, the GLM engine's lines without them)
        r = self.gm.parse("VRAM dev=3 pci=0000:05:00.0 total=16610951168 free=301989888 weights=268435456 kv=33554432 "
                          "kv_ram=0 act=134217728 drafter=0 window=0 pool=13421772800 tail=0 borrow=0 vision=0 "
                          "vision_own=0 prompt=1610612736 tp=805306368 tp_n=8 slots=3343 ctx=262144 layers=3-39")
        (g,) = self.gm.view([r], [], engine_pid=100)
        self.assertEqual((g["parts"]["prompt"], g["parts"]["tp"], g["tp_n"]), (1610612736, 805306368, 8))
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])
        (h,) = self.gm.view([self.r], [], engine_pid=100)
        self.assertEqual((h["parts"]["prompt"], h["parts"]["tp"], h["tp_n"]), (0, 0, 0))

    def test_tensor_parallel_room_is_the_groups_least_free(self):
        # (a --tp 2 pair holds the same expert slots: the 8 GB GPU 1 has beyond GPU 0's 1 GB give no expert more)
        def line(dev, free, layers):
            return self.gm.parse(f"VRAM dev={dev} pci=0000:0{dev + 1}:00.0 total={24 * GB} free={free} weights={GB} "
                                 f"kv=0 kv_ram=0 act=0 drafter=0 window=0 pool={10 * GB} tail=0 borrow=0 vision=0 "
                                 f"vision_own=0 prompt=0 tp=0 tp_n=2 slots=2000 ctx=65536 layers={layers}")
        a, b, c, d = self.gm.view([line(0, GB, "0-20"), line(1, 9 * GB, "0-20"), line(2, 5 * GB, "21-42"),
                                   line(3, 3 * GB, "21-42")], [], engine_pid=100)
        self.assertEqual((a["tp_group"], b["tp_group"], c["tp_group"], d["tp_group"]), (0, 0, 2, 2))
        self.assertEqual((a["tp_room"], b["tp_room"]), (a["free"], a["free"]))
        self.assertGreater(b["free"] - b["tp_room"], 7 * GB)
        self.assertEqual((c["tp_room"], d["tp_room"]), (d["free"], d["free"]))
        (h,) = self.gm.view([self.r], [], engine_pid=100)        # (no group: as before)
        self.assertNotIn("tp_room", h)

    def test_two_parts_on_one_card_add_up(self):
        a = dict(self.r, layers=[0, 20], slots=500)
        b = dict(self.r, layers=[20, 45], slots=700, free=self.r["free"] - GB)
        (m,) = self.gm.merge([a, b])
        self.assertEqual((m["layers"], m["slots"], m["pool"], m["free"]), ([0, 45], 1200, 2 * self.r["pool"], b["free"]))

    def test_metrics_carry_it(self):
        from types import SimpleNamespace
        tok = ByteTokenizer()
        eng = MockEngine(tok, "hi", max_context=32768)
        eng.vram, eng.proc = [self.r], SimpleNamespace(pid=100)
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        card = self.card(24 * GB, {100: 23 * GB})
        svc.telemetry = SimpleNamespace(snapshot=lambda: {"now": {"gpu_mem_used": 24 * GB, "vram": [card]},
                                                          "history": {}, "static": {}})
        m = svc.metrics()
        self.assertNotIn("vram", m["hardware"])                  # (the processes stay in the server)
        self.assertEqual(m["gpu_map"][0]["slots"], 1231)
        json.dumps(m)
        eng.vram = []
        self.assertIsNone(svc.metrics()["gpu_map"])             # (an engine without VRAM lines: no card)

    def test_remote_helper_has_its_own_card_even_when_both_engines_call_it_zero(self):
        from types import SimpleNamespace
        tok = ByteTokenizer()
        eng = MockEngine(tok, "hi")
        eng.proc = SimpleNamespace(pid=100)
        eng.part = SimpleNamespace(pid=200, poll=lambda: None)
        eng.helper_mode = True
        eng.vram = [self.r, dict(self.r, dev=1, pci="0000:02:00")]
        row = self.gm.parse(f"VRAM dev=0 pci=00000000:C5:00.0 total={24 * GB} free={12 * GB} helper={8 * GB}")
        eng.helper_vram = row
        svc = Service(eng, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cards = [self.card(24 * GB, {100: 23 * GB}), self.card(24 * GB, {}, index=1, pci="0000:02:00"),
                 dict(index=2, name="helper", pci="0000:c5:00", total=24 * GB, used=13 * GB,
                      procs={200: 9 * GB, 300: 3 * GB})]
        svc.telemetry = SimpleNamespace(snapshot=lambda: {"now": {"vram": cards}, "history": {}, "static": {}})
        a, b, h = svc.metrics()["gpu_map"]
        self.assertEqual((a["parts"]["helper"], b["parts"]["helper"]), (0, 0))
        self.assertEqual((h["index"], h["name"], h["parts"]["helper"]), (2, "helper", 8 * GB))
        self.assertEqual((h["free"], h["parts"]["other"], h["parts"]["rest"]), (11 * GB, 3 * GB, 2 * GB))
        self.assertEqual((len(eng.vram), row["dev"]), (2, 0))  # snapshots don't change either engine's report
        self.assertEqual(len(svc._gpu_map([])), 3)  # start's measurement works without NVML
        eng.vram.append(row)                   # the lead already forwards the helper's local dev=0
        self.assertEqual(svc.metrics()["gpu_map"], [a, b, h])
        eng.vram.pop()
        eng.helper_vram = None
        legacy = svc.metrics()["gpu_map"]
        self.assertEqual(len(legacy), 3)
        self.assertEqual(legacy[-1]["parts"]["helper"], 0)  # no guesses from process memory
        self.assertEqual(len(svc._gpu_map(cards[:2])), 2)
        eng.helper_mode = False
        self.assertEqual(len(svc.metrics()["gpu_map"]), 2)
        eng.helper_mode = True
        del eng.helper_vram
        self.assertEqual(len(svc.metrics()["gpu_map"]), 2)  # a different engine without helper VRAM reporting
        eng.helper_vram = row
        eng.part.poll = lambda: 1
        self.assertEqual(len(svc.metrics()["gpu_map"]), 2)

    def test_apu_shared_memory_totals_add_up_without_blaming_other_programs(self):
        # Sun's Gorgon Halo APU: engine's VRAM line may report the 512 MiB carve-out while its expert pool lives in
        # GTT (106.4 GiB) and telemetry counts VRAM + GTT (109.6 / 176.5 GiB). The bar's parts + free must equal total,
        # and the GTT overhead above the pool goes to "rest", not "other".
        pool = 114274105344
        r = self.gm.parse(f"VRAM dev=1 pci=0000:49:00.0 total={512 << 20} free={256 << 20} "
                          f"weights=0 kv=0 kv_ram=0 act=0 drafter=0 window=0 pool={pool}")
        card = {"index": 0, "pci": "0000:49:00", "name": "AMD Radeon 8065S",
                "used": (256 << 20) + (109 << 30), "total": (512 << 20) + (176 << 30), "procs": None}
        (g,) = self.gm.view([r], [card], engine_pid=100)
        self.assertEqual(g["total"], card["total"])
        self.assertEqual(g["parts"]["pool"], pool)
        self.assertEqual(g["parts"]["other"], 0)
        self.assertEqual(g["parts"]["rest"], card["used"] - pool)
        self.assertEqual(sum(g["parts"].values()) + g["free"], g["total"])

    def test_later_lines_follow_a_picture(self):
        """maya-ds4 prints its VRAM lines again when a picture's room is lent to its vision tower and when it is given
        back: the map of that GPU follows them, the others stay."""
        from types import SimpleNamespace
        from serve.server import StrataEngine
        other = dict(self.r, dev=1, pci="0000:02:00")
        eng = SimpleNamespace(vram=[self.r, other])
        lent = LINE.replace("vision=0", "vision=0 vision_own=334495744").replace("pool=15536793108", "pool=15202297364")
        StrataEngine._vram_line(eng, lent)
        self.assertEqual((eng.vram[0]["vision_own"], eng.vram[0]["pool"], eng.vram[1]), (334495744, 15202297364, other))
        StrataEngine._vram_line(eng, LINE)
        self.assertEqual(eng.vram, [self.r, other])
        StrataEngine._vram_line(eng, "VRAM nonsense\n")      # (not a GPU's line: nothing changes)
        self.assertEqual(eng.vram, [self.r, other])


class GpuRelease(unittest.TestCase):
    """A reload starts the new engine only once the GPUs have dropped the old one (its memory is freed after it ends)."""

    def test_waits_until_no_gpu_lists_the_engine(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        seen = [{4242, 7}, {4242, 7}, {7}]
        with mock.patch.object(T, "gpu_pids", side_effect=lambda: seen.pop(0) if len(seen) > 1 else seen[0]), \
                mock.patch.object(SV.time, "sleep") as sleep, \
                mock.patch.object(SV.sys, "platform", "linux"):
            SV.wait_gpu_release(4242, timeout=30)
        self.assertEqual(seen, [{7}])
        self.assertEqual(sleep.call_count, 2)

    def test_without_nvml_a_short_wait(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        with mock.patch.object(T, "gpu_pids", return_value=None), mock.patch.object(SV.time, "sleep") as sleep, \
             mock.patch.object(SV.sys, "platform", "linux"), mock.patch.object(SV, "pid_gone", return_value=True), \
             mock.patch.object(SV, "linux_avail_bytes", return_value=100 << 30):
            SV.wait_gpu_release(4242)
        self.assertEqual(sleep.call_count, 2)                    # (one memory read apart, then the rest of the 5 s)

    def test_amd_linux_waits_for_the_old_engine_and_its_memory(self):
        """AMD on Linux (no NVML): the old engine's process gone, then MemAvailable no longer rising (an APU's memory
        is the RAM: 100+ GB come back over seconds), within the time limit."""
        from unittest import mock
        from serve import server as SV, telemetry as T
        gb = 1 << 30
        alive = [False, False, False, True]                      # (gone on the 4th look)
        avail = [20 * gb, 60 * gb, 120 * gb, 150 * gb, 150 * gb]
        clock = [0.0]

        def sleep(s):
            clock[0] += s
        with mock.patch.object(T, "gpu_pids", return_value=None), mock.patch.object(SV.time, "sleep", side_effect=sleep), \
                mock.patch.object(SV.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(SV.sys, "platform", "linux"), \
                mock.patch.object(SV, "pid_gone", side_effect=lambda pid: alive.pop(0)), \
                mock.patch.object(SV, "linux_avail_bytes", side_effect=lambda: avail.pop(0)):
            SV.wait_gpu_release(4242, timeout=60)
        self.assertEqual(alive, [])                              # (asked until gone)
        self.assertEqual(avail, [])                              # (read until it stopped rising)
        # a process that never ends: the time limit, then on
        clock[0] = 0.0
        with mock.patch.object(T, "gpu_pids", return_value=None), mock.patch.object(SV.time, "sleep", side_effect=sleep), \
                mock.patch.object(SV.time, "time", side_effect=lambda: clock[0]), \
                mock.patch.object(SV.sys, "platform", "linux"), mock.patch.object(SV, "pid_gone", return_value=False), \
                mock.patch.object(SV, "linux_avail_bytes", return_value=10 * gb):
            SV.wait_gpu_release(4242, timeout=30)
        self.assertGreaterEqual(clock[0], 30)
        self.assertLess(clock[0], 32)

    def test_pid_gone(self):
        import subprocess as sp
        from serve import server as SV
        self.assertFalse(SV.pid_gone(os.getpid()))
        p = sp.Popen(["true"])
        p.wait()
        self.assertTrue(SV.pid_gone(p.pid))

    def test_mac_waits_until_free_memory_stops_rising(self):
        from unittest import mock
        from serve import server as SV
        gb = 1 << 30
        free = [4 * gb, 20 * gb, 40 * gb, 40 * gb, 90 * gb]
        with mock.patch.object(SV, "mac_free_bytes", side_effect=lambda: free.pop(0)), \
                mock.patch.object(SV.time, "sleep") as sleep, mock.patch.object(SV.sys, "platform", "darwin"):
            SV.wait_gpu_release(4242)
        self.assertEqual(sleep.call_count, 3)                   # rising, rising, settled: started
        self.assertEqual(free, [90 * gb])

    def test_mac_free_bytes_reads_vm_stat(self):
        from unittest import mock
        from serve import server as SV
        out = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:      10.\n"
               "Pages active:   99.\nPages inactive:  20.\nPages speculative:  3.\nPages purgeable:  2.\n")
        with mock.patch.object(SV.subprocess, "run", return_value=mock.Mock(stdout=out)):
            self.assertEqual(SV.mac_free_bytes(), 35 * 16384)
        with mock.patch.object(SV.subprocess, "run", return_value=mock.Mock(stdout="")):
            self.assertIsNone(SV.mac_free_bytes())


class NvmlPids(unittest.TestCase):
    """The GPU map finds an engine run through a launcher: NVML lists a process the launcher started, not it."""

    def test_its_own_pid_when_listed_or_nothing_is(self):
        from unittest import mock
        from serve import server as SV
        with mock.patch.dict(sys.modules, {"psutil": None}):     # (nothing is looked up then)
            self.assertEqual(SV.nvml_pids(85, {85, 200}), {85})
            self.assertEqual(SV.nvml_pids(63, set()), {63})
            self.assertEqual(SV.nvml_pids(None, {85}), set())
            self.assertEqual(SV.nvml_pids(63, {85}), {63})        # (no psutil: the pid alone)

    def test_the_processes_a_launcher_started(self):
        try:
            import psutil
        except ImportError:
            self.skipTest("psutil is not installed")
        import subprocess
        from serve import server as SV
        # (a launcher that does not exec: python starting python, which sleeps)
        launcher = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; subprocess.run([sys.executable, "
                                     "'-c', 'import sys, time; print(flush=True); time.sleep(60)'])"],
                                    stdout=subprocess.PIPE, text=True)
        try:
            launcher.stdout.readline()                           # (the grandchild runs)
            pids = SV.nvml_pids(launcher.pid, {1 << 30})
            self.assertIn(launcher.pid, pids)
            self.assertGreater(len(pids), 1)                     # (and the grandchild: a venv's on Windows, more)
        finally:
            for p in psutil.Process(launcher.pid).children(recursive=True):
                p.kill()
            launcher.kill()
            launcher.wait()
            launcher.stdout.close()


class Offline(unittest.TestCase):
    """The page works without the internet: its scripts, styles, fonts and icons are all in serve/web (Preact, htm
    and Lucide vendored with their notices) - nothing is loaded from another host."""
    WEB = ROOT / "serve" / "web"

    def test_nothing_loaded_from_the_network(self):
        import re
        remote = re.compile(r"""(?:\b(?:src|href|action)\s*=\s*|\burl\(\s*|\bfrom\s+|\bimport\s*\(\s*|"""
                            r"""\bfetch\(\s*|@import\s+|new\s+(?:WebSocket|EventSource|Worker)\(\s*)["'`]?(?:https?:)?//""",
                            re.I)
        found = []
        for p in sorted(self.WEB.rglob("*")):
            if p.suffix not in (".js", ".css", ".html", ".svg", ".webmanifest"):
                continue
            for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                if remote.search(line) and "w3.org/" not in line:
                    found.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
        self.assertEqual(found, [])

    def test_the_vendored_code_keeps_its_notices(self):
        self.assertIn("The MIT License", (self.WEB / "preact.js").read_text(encoding="utf-8")[:3000])
        self.assertIn("Apache License, Version 2.0", (self.WEB / "preact.js").read_text(encoding="utf-8")[:3000])
        self.assertIn("ISC License", (self.WEB / "LICENSE.lucide.txt").read_text(encoding="utf-8"))
        self.assertTrue((self.WEB / "fonts" / "OFL.txt").is_file())
        index = (self.WEB.parent / "web" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("fonts.googleapis", index)


# the page's own modules in Node (skipped without it), the browser's few globals they touch at load stubbed out
PAGE_STUBS = """
const noop = () => {};
const el = new Proxy({}, {get: (t, k) => (k in t ? t[k] : k === "dataset" || k === "style" ? (t[k] = {})
  : k === "classList" ? (t[k] = {add: noop, remove: noop, toggle: noop}) : noop)});
globalThis.matchMedia = () => ({matches: false, addEventListener: noop, addListener: noop});
globalThis.localStorage = {getItem: () => null, setItem: noop, removeItem: noop};
globalThis.document = {documentElement: el, body: el, head: el, addEventListener: noop, querySelector: () => null,
                       createElement: () => el};
globalThis.window = globalThis; globalThis.addEventListener = noop;
globalThis.location = {href: "http://x/", hash: "", search: "", pathname: "/"};
const web = process.argv[2];
const st = await import(web + "/state.js"), sv = await import(web + "/server.js");
"""


@unittest.skipUnless(__import__("shutil").which("node"), "Node.js is not installed")
class PageLogic(unittest.TestCase):
    def node(self, body, fields=False):
        # (fields: models.js's fieldsOf exported too - from a copy of the page, as serve/test_glm_dsa_models.py does)
        import shutil
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            web = ROOT / "serve" / "web"
            if fields:
                web = shutil.copytree(web, Path(d) / "web")
                with open(web / "models.js", "a", encoding="utf-8") as f:
                    f.write("\nexport {fieldsOf};\n")
            p = Path(d) / "t.mjs"
            p.write_text(PAGE_STUBS + body, encoding="utf-8")
            r = subprocess.run(["node", str(p), web.resolve().as_uri()], capture_output=True, encoding="utf-8",
                               timeout=60)
        self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        return json.loads(r.stdout.strip().splitlines()[-1])

    def test_glm53_keeps_its_own_chat_defaults(self):
        # GLM-5.3 (744B, "glm-5.3") and GLM-5.3-Flash shared "maya.sampling" before v1.1.59: the 744B gets its own
        # key, which starts once from what was saved there - Flash's stays as it was, and nothing is lost
        got = self.node("""
const mem = new Map();
globalThis.localStorage = {getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
                           removeItem: (k) => mem.delete(k), key: (i) => [...mem.keys()][i], get length() { return mem.size; }};
const read = (k) => JSON.parse(mem.get("maya." + k) || "null");
const out = {};
mem.set("maya.sampling", JSON.stringify({prefs_v: 3, temperature: 0.3, system: "Be brief", sys_default: true}));
st.S.health = {model: "glm-5.3", model_label: "GLM-5.3 (744B) · Maya-XS"};
mem.set("maya.model", JSON.stringify(st.modelId()));
out.key744 = st.prefsKey();
out.migrated = read("sampling_glm53");
st.loadPrefs(); st.savePrefs({temperature: 0.9});
out.after744 = read("sampling_glm53").temperature; out.flashKept = read("sampling").temperature;
mem.set("maya.sampling", JSON.stringify({prefs_v: 3, temperature: 0.5}));
st.prefsKey();
out.once = read("sampling_glm53").temperature;              // (only once: never over the 744B's own again)
st.S.health = {model: "glm-5.3-flash", model_label: "GLM-5.3-Flash · Maya-L"};
out.keyFlash = st.prefsKey();
st.S.health = {model: "deepseek-v4.1-flash", model_label: "x"};
out.keyDs = st.prefsKey();
// a first start after the update straight on another model: the 744B's copy is made before a switch clears choices
mem.clear();
mem.set("maya.sampling", JSON.stringify({prefs_v: 3, temperature: 0.3, system: "Be brief"}));
mem.set("maya.model", JSON.stringify("glm-5.3|GLM-5.3 (744B) · Maya-XS"));
st.S.health = {model: "glm-5.3-flash", model_label: "GLM-5.3-Flash · Maya-L"};
out.switched = st.newModelCheck();
out.switch744 = read("sampling_glm53");
console.log(JSON.stringify(out));""")
        self.assertEqual(got["key744"], "sampling_glm53")
        self.assertEqual(got["migrated"], {"prefs_v": 3, "temperature": 0.3, "system": "Be brief", "sys_default": True})
        self.assertEqual((got["after744"], got["flashKept"]), (0.9, 0.3))
        self.assertEqual(got["once"], 0.9)
        self.assertEqual((got["keyFlash"], got["keyDs"]), ("sampling", "sampling_deepseek"))
        self.assertTrue(got["switched"])
        self.assertEqual(got["switch744"]["system"], "Be brief")                 # (kept: not a sampling choice)

    def test_thinking_pill_covers_the_chosen_level_only(self):
        # the owner's phone: Low chosen, the fill spanned Off and Low.  Every model's levels, every level: the pill sits
        # on that level's segment alone
        got = self.node("""
const out = {};
for (const model of ["glm-5.3-flash", "deepseek-v4.1-flash", "minimax-m3.1-flash", "cyber-frost-3.8-ps"]) {
  st.setFamily(model);
  out[model] = st.LEVELS.map((l) => [l.id, st.thinkPill(l.id)]);
}
console.log(JSON.stringify(out));""")
        self.assertEqual([lv for lv, _ in got["glm-5.3-flash"]], ["none", "low", "high", "max"])
        self.assertEqual(len(got["minimax-m3.1-flash"]), 7)
        for model, levels in got.items():
            n = len(levels)
            for i, (lv, pill) in enumerate(levels):
                with self.subTest(model=model, level=lv):
                    self.assertEqual((pill["i"], pill["n"]), (i, n))
                    self.assertAlmostEqual(pill["at"], 100 * i / n)
                    self.assertAlmostEqual(pill["width"], 100 / n)      # (one segment wide: not from 0 up to it)
        self.assertEqual(got["glm-5.3-flash"][1][1]["at"], 25)            # Low: the second quarter only

    def test_free_room_a_tensor_parallel_partner_cannot_use_promises_no_experts(self):
        # a --tp 2 pair: GPU 1 has 9 GB free, GPU 0 (with the drafter) 1 GB - the members hold the same expert slots, so
        # a restart gives none more; the room is idle, a DSpark block moved there can use it
        got = self.node("""
const {freeAdvice} = await import(web + "/monitor.js");
const G = 2 ** 30, more = (g, b) => Math.max(0, Math.floor(b / (g.parts.pool / g.slots)));
const where = (gs) => gs.map((g) => "GPU " + g.index).join(" and "), pools = () => "the pools";
const m = (index, free, room, drafter) => ({index, dev: index, free, tp_room: room, tp_group: 0, slots: 1000,
                                           parts: {pool: 10 * G, drafter}});
const pair = [m(0, G, G, G), m(1, 9 * G, G, 0)], both = [m(0, 5 * G, 5 * G, 0), m(1, 7 * G, 5 * G, 0)];
const plain = [{index: 0, dev: 0, free: 5 * G, slots: 1000, parts: {pool: 10 * G}}];
console.log(JSON.stringify({
  pair: freeAdvice([pair[1]], pair, {engine_kind: "ds4"}, where, pools, more),
  mm3: freeAdvice([pair[1]], pair, {engine_kind: "mm3"}, where, pools, more),
  both: freeAdvice(both, both, {engine_kind: "ds4"}, where, pools, more),
  plain: freeAdvice(plain, plain, {engine_kind: "ds4"}, where, pools, more)}));""")
        self.assertNotIn("restart gives the pools", got["pair"])
        self.assertIn("GB of GPU 1 sit idle", got["pair"])
        self.assertIn("MAYA_DS4_DRAFT_DEV", got["pair"])
        self.assertNotIn("MAYA_DS4_DRAFT_DEV", got["mm3"])
        # (both have room: 5 GB each grows the pair's slots once - 400 experts, not 800; GPU 1's other 2 GB idle)
        self.assertIn("are free: a restart gives the pools about 400 more experts.", got["both"])
        self.assertIn("GB of GPU 1 sit idle", got["both"])
        self.assertTrue(got["plain"].endswith("GB of GPU 0 are free: a restart gives the pools about 400 more experts."))

    def test_amd_tb_apu_labels_and_names(self):
        # "What fills the GPUs" on AMD/Thunderbolt/APU vs NVIDIA: TB link format, built-in APU, HIP vs CUDA rest label,
        # and AMD card names never stripped to an empty string
        got = self.node("""
const {gpuLinkLabel, gpuRestLabel, gpuName} = await import(web + "/monitor.js");
console.log(JSON.stringify({
  links: {
    tb5: gpuLinkLabel({pcie_tb: true, pcie_tb_gen: 5, pcie_gen_max: 4, pcie_width: 4}),
    tbUnknown: gpuLinkLabel({pcie_tb: true, pcie_tb_gen: null, pcie_gen_max: 4, pcie_width: 4}),
    apu: gpuLinkLabel({integrated: true, pcie_gen: null}),
    nv: gpuLinkLabel({pcie_gen_max: 4, pcie_width: 16, pcie_rx_mb: 2048}),
    amdDiscrete: gpuLinkLabel({pcie_gen_max: 4, pcie_width: 16}),
  },
  rest: {
    hip: gpuRestLabel({hardware_static: {gpu_backend: "hip"}}),
    cuda: gpuRestLabel({hardware_static: {gpu_backend: "cuda"}}),
    intel: gpuRestLabel({hardware_static: {gpu_backend: "intel"}}),
    amdName: gpuRestLabel({hardware_static: {gpu_name: "AMD Radeon RX 7900 XTX"}}),
    fallback: gpuRestLabel({}),
  },
  names: ["AMD Radeon RX 7900 XTX", "AMD Radeon 8065S", "AMD Radeon", "NVIDIA GeForce RTX 3090"]
    .map((name) => gpuName({name})),
}));""")
        self.assertEqual(got["links"]["tb5"], "Thunderbolt 5 · Gen4 x4")
        self.assertEqual(got["links"]["tbUnknown"], "Thunderbolt · Gen4 x4")
        self.assertEqual(got["links"]["apu"], "Built-in")
        self.assertEqual(got["links"]["nv"], "PCIe Gen4 x16 · 2.0 GB/s")
        self.assertEqual(got["links"]["amdDiscrete"], "PCIe Gen4 x16")
        self.assertEqual(got["rest"]["hip"], "HIP and the rest")
        self.assertEqual(got["rest"]["cuda"], "CUDA and the rest")
        self.assertEqual(got["rest"]["intel"], "SYCL and the rest")
        self.assertEqual(got["rest"]["amdName"], "HIP and the rest")
        self.assertEqual(got["rest"]["fallback"], "CUDA and the rest")
        self.assertEqual(got["names"], ["RX 7900 XTX", "Radeon 8065S", "Radeon", "RTX 3090"])

    def test_speculation_says_off_waiting_or_the_acceptance(self):
        # the Monitor's Speculation, three states: off (no drafter, or the request asked for none: "off" in the field and
        # in the figure), drafting on with nothing drafted yet ("-", never a fake 0%), drafting on with drafts (accepted of
        # drafted, %) - live from the STAT draft counts, else the last answer's
        got = self.node("""
const now = 1000;
const eng = (modes) => ({speculation: modes});
const live = (o) => ({state: "generating", elapsed_s: 5, ...o});
const stat = (o) => ({now: {time: now - 1, ...o}});
const v = (m) => sv.speculationView(m, now);
const out = {
  none: v({engine: eng([]), live: {state: "idle"}, requests: []}),
  noneLive: v({engine: eng([]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  specOne: v({engine: eng(["MTP"]), live: live({spec_off: true}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  lastSpecOne: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{spec_off: true, drafts_offered: 0, drafts_accepted: 0}]}),
  idleNever: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: []}),
  idleZero: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{drafts_offered: 0, drafts_accepted: 0}]}),
  idleNull: v({engine: eng(["DFlash2"]), live: {state: "idle"}, requests: [{drafts_offered: null, drafts_accepted: null}]}),
  liveNone: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 0}), requests: []}),
  liveNoKeys: v({engine: eng(["Lookup"]), live: live({}), tiers: stat({vram_hit: 1}), requests: []}),
  liveOld: v({engine: eng(["MTP"]), live: live({elapsed_s: 5}), tiers: {now: {time: now - 100, draft_acc: 9, draft_off: 10}}, requests: []}),
  beforeThis: v({engine: eng(["MTP"]), live: live({elapsed_s: 2}), tiers: {now: {time: now - 20, draft_acc: 9, draft_off: 10}}, requests: []}),
  live: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 124, draft_off: 200}), requests: []}),
  liveAllKept: v({engine: eng(["DSpark", "Lookup"]), live: live({}), tiers: stat({draft_acc: 50, draft_off: 50}), requests: []}),
  liveRatio: v({engine: eng(["DSpark"]), live: live({}), tiers: stat({drafts: 0.5}), requests: []}),
  zeroKept: v({engine: eng(["MTP"]), live: live({}), tiers: stat({draft_acc: 0, draft_off: 40}), requests: []}),
  last: v({engine: eng(["MTP"]), live: {state: "idle"}, requests: [{drafts_offered: 1200, drafts_accepted: 600}]}),
  oldServer: v({engine: {}, live: {state: "idle"}, requests: []}),
};
console.log(JSON.stringify(out));""")
        for k in ("none", "noneLive", "specOne"):                              # state 1: off, in the field and the figure
            self.assertEqual((got[k]["state"], got[k]["name"], got[k]["text"]), ("off", "off", "off"), k)
        self.assertEqual((got["lastSpecOne"]["state"], got["lastSpecOne"]["name"], got["lastSpecOne"]["text"]),
                         ("off", "MTP", "off"))                                # (idle: the engine's drafter, the last answer had none)
        for k in ("idleNever", "idleZero", "idleNull", "liveNone", "liveNoKeys", "liveOld", "beforeThis"):
            self.assertEqual((got[k]["state"], got[k]["text"]), ("waiting", "\u2014"), k)   # state 2: on, nothing drafted yet
        self.assertEqual(got["idleNever"]["name"], "MTP")
        self.assertEqual(got["idleNull"]["name"], "DFlash2")
        self.assertEqual((got["live"]["state"], got["live"]["text"], got["live"]["name"]), ("kept", "62% (124 of 200)", "MTP"))
        self.assertEqual(got["liveAllKept"]["text"], "100% (50 of 50)")
        self.assertEqual(got["liveAllKept"]["name"], "DSpark + Lookup")
        self.assertEqual(got["liveRatio"]["text"], "50%")                       # (an engine that gives the share only)
        self.assertEqual(got["zeroKept"]["text"], "0% (0 of 40)")                  # a real 0%: drafted, none kept
        self.assertEqual(got["last"]["text"], "50% (600 of 1,200)")
        self.assertEqual(got["oldServer"]["state"], "none")

    def test_experts_on_the_ssd_have_their_bytes_like_the_other_tiers(self):
        got = self.node("""
const n = {vram_used: 300, ram_used: 500, vram_gb: 12.5, ram_gb: 20.25, disk_gb: 31.4};
const ds = {vram_used: 40, ram_used: 100, cpu_n: 400, vram_gb: 9, ram_gb: 25, disk_gb: 75.5};
console.log(JSON.stringify({glm: sv.tierShares(n, {experts: 2000}), none: sv.tierShares({vram_used: 5, ram_used: 5}, {experts: 10}),
  ds4: sv.tierShares(ds, {engine_kind: "ds4"}), full: sv.tierShares({vram_used: 10, ram_used: 0, disk_gb: 0}, {experts: 10})}));""")
        self.assertEqual((got["glm"]["vu"], got["glm"]["ru"], got["glm"]["disk"]), (300, 500, 1200))
        self.assertEqual((got["glm"]["vramGb"], got["glm"]["ramGb"], got["glm"]["diskGb"]), (12.5, 20.25, 31.4))
        self.assertEqual((got["ds4"]["total"], got["ds4"]["disk"], got["ds4"]["diskGb"]), (440, 300, 75.5))
        self.assertIsNone(got["none"]["diskGb"])                                   # (an engine that reports no bytes: the count alone)
        self.assertEqual((got["full"]["disk"], got["full"]["diskGb"]), (0, 0))

    def test_live_requests_are_a_bar_each_when_several_answer_at_once(self):
        # The Monitor's Right now (and the sidebar's status): one bar per request in the engine now (live.requests) -
        # each its own state and figures: reading its prompt, writing with its phase, or waiting for its turn - where
        # the single live fields switch between the requests when several answer at once (--parallel: in and out)
        got = self.node("""
const sb = await import(web + "/sidebar.js");
const live = {state: "generating", active: 2, queued: 1, tok_s: 15.5, requests: [
  {id: 4, state: "reading", phase: "reading the prompt", prompt_tokens: 10000, prompt_read: 6144, prompt_total: 10000,
   prompt_reused: 4096, generated: 0, max_tokens: 32768, elapsed_s: 20, tok_s: null},
  {id: 5, state: "generating", phase: "thinking", prompt_tokens: 500, prompt_read: 500, prompt_total: 500,
   prompt_reused: 100, generated: 2177, max_tokens: 32768, elapsed_s: 581.2, tok_s: 4.3},
  {id: 6, state: "queued", phase: "reading the prompt", prompt_tokens: 8000, prompt_read: null, prompt_total: null,
   prompt_reused: null, generated: 0, max_tokens: 4096, elapsed_s: 65.4, tok_s: null}]};
const one = {id: 7, state: "generating", phase: "answering", prompt_tokens: 20, prompt_read: 20, prompt_total: 20,
  prompt_reused: 0, generated: 40, max_tokens: 100, elapsed_s: 5.2, tok_s: 9};
st.S.conn = "ok"; st.S.health = {max_context: 32768}; st.S.reload = null; st.S.updateWatch = null;
st.S.metrics = {live};
const out = {rows: sv.liveRows(live), plain: sv.liveRows({state: "generating", requests: [one]}),
             none: sv.liveRows({state: "idle"})};
out.status = sb.status().text; out.statusPlain = sb.status(true).text;
// one reading its prompt alone: percentage and detail from its own progress
st.S.metrics = {live: {state: "reading", active: 1, queued: 0, tok_s: null, requests: [
  {id: 8, state: "reading", phase: "reading the prompt", prompt_tokens: 10000, prompt_read: 6144, prompt_total: 10000,
   prompt_reused: 4096, generated: 0, max_tokens: 32768, elapsed_s: 20, tok_s: null}]}};
out.read = sb.status().text; out.readPlain = sb.status(true).text;
// only a request waiting for its turn
st.S.metrics = {live: {state: "idle", active: 0, queued: 1, requests: [{id: 9, state: "queued", elapsed_s: 5}]}};
out.queued = sb.status().text;
// an older server: no live.requests, the one status as before
st.S.metrics = {live: {state: "generating", active: 2, queued: 0, tok_s: 9.5}};
out.old = sb.status().text;
st.S.metrics = {live: {state: "idle", active: 0, queued: 0}};
out.idle = sb.status().text;
console.log(JSON.stringify(out));""")
        r = got["rows"]
        self.assertEqual((r[0]["state"], r[0]["label"], r[0]["tone"], r[0]["detail"]), ("reading", "Reading", "info", "6,144 / 10,000 prompt tokens"))
        self.assertAlmostEqual(r[0]["pct"], 61.44)
        self.assertEqual((r[1]["state"], r[1]["label"], r[1]["tone"]), ("generating", "Thinking", "accent"))
        self.assertEqual(r[1]["detail"], "2,177 tokens · 4.3 tok/s · 9 min 41 s")
        self.assertAlmostEqual(r[1]["pct"], 100 * 2177 / 32768)
        self.assertEqual((r[2]["state"], r[2]["label"], r[2]["tone"], r[2]["pct"], r[2]["detail"]),
                         ("queued", "Waiting", "muted", None, "for its turn · 65 s"))
        self.assertEqual([x["id"] for x in r], [4, 5, 6])             # (each its own key: the bars keep their order)
        self.assertEqual(got["plain"][0]["label"], "Answering")
        self.assertEqual(got["plain"][0]["detail"], "40 tokens · 9.0 tok/s · 5.2 s")
        self.assertEqual(got["none"], [])                              # (an older server - or idle: no rows)
        self.assertEqual(got["status"], "Writing · 15.5 tok/s · 2 at once · 1 queued")
        self.assertEqual(got["statusPlain"], "Writing")
        self.assertEqual(got["read"], "Reading · 61%")
        self.assertEqual(got["readPlain"], "Reading")
        self.assertEqual(got["queued"], "1 queued")
        self.assertEqual(got["old"], "Writing · 9.5 tok/s · 2 at once")
        self.assertEqual(got["idle"], "Idle · 32K context")

    def test_nemochonk_expert_homes_show_from_info_before_any_answer(self):
        # Nano (maya-nemochonk): the INFO line carries the experts' homes (expert_slots in VRAM, ram_slots in RAM) - the
        # Monitor's "Where the experts live" card shows from the start, before the first STAT reading; a STAT wins once
        # it arrives; the CPU backend keeps no GPU placement (the card stays off there).
        got = self.node("""
const m = await import(web + "/monitor.js");
const eng = {engine_kind: "nemochonk", backend: "cuda", experts: 14336, expert_slots: 12993, ram_slots: 1343,
             vram_gb: "24.64", ram_gb: "2.59"};
const info = sv.tierShares({}, eng);
const stat = sv.tierShares({vram_used: 12000, ram_used: 2336, vram_gb: 22.9, ram_gb: 4.6}, eng);
const cpu = sv.tierShares({}, {engine_kind: "nemochonk", backend: "cpu", experts: 14336, expert_slots: 0, ram_slots: 14336});
console.log(JSON.stringify({info, stat, cpu, set: m.tierSet(eng).map((x) => x.key)}));""")
        self.assertEqual((got["info"]["vu"], got["info"]["ru"], got["info"]["total"], got["info"]["disk"]), (12993, 1343, 14336, 0))
        self.assertEqual((got["info"]["vramGb"], got["info"]["ramGb"]), (24.64, 2.59))
        self.assertEqual((got["stat"]["vu"], got["stat"]["ru"]), (12000, 2336))    # (a STAT reading wins)
        self.assertEqual(got["cpu"]["vu"], 0)                                     # (no GPU placement guessed on the CPU backend)
        self.assertEqual(got["set"], ["ram_fetch", "disk", "promo"])

    def test_qwen_file_reads_are_named_for_what_they_count_and_the_ssd_tip_needs_ssd_only_experts(self):
        # Mercury's Monitor, Qwen3.8 UD-IQ2_XS on 1x V100: 13,199 experts in VRAM, 11,377 in pinned RAM, none on the SSD
        # alone - but 8.23 experts a token read from the model file; the card said "From SSD" and advised more RAM
        got = self.node("""
const m = await import(web + "/monitor.js");
const q = {engine_kind: "qwen", experts: 24576}, n = {vram_used: 13199, ram_used: 11377, disk: 8.23, vram_hit: 0.93};
const g = {experts: 2000}, gn = {vram_used: 300, ram_used: 500, disk: 4, vram_hit: 0.9};
console.log(JSON.stringify({set: m.tierSet(q).find((x) => x.key === "disk"), glmSet: m.tierSet(g).find((x) => x.key === "disk"),
  homes: m.tierTip(n, q, {disk: sv.tierShares(n, q).disk}),
  ssdOnly: m.tierTip({...n, ram_used: 9000}, q, {disk: sv.tierShares({...n, ram_used: 9000}, q).disk}),
  glm: m.tierTip(gn, g, {disk: sv.tierShares(gn, g).disk}), stale: m.tierTip(gn, g, {disk: 1200, stale: true}),
  cfCpu: m.tierTip({vram_used: 100, ram_used: 24476, disk: 0, vram_hit: 0.3}, q, {disk: 0})}));""")
        self.assertEqual(got["set"]["label"], "From the model file")
        self.assertIn("page cache or SSD", got["set"]["sub"])
        self.assertEqual(got["glmSet"]["label"], "From SSD")                    # (GLM's own reads: unchanged)
        self.assertEqual(got["homes"], "")                                      # every expert has a home: no "more RAM"
        self.assertTrue(got["ssdOnly"].startswith("Many experts are read from the SSD"))   # 2,377 on the SSD alone
        self.assertTrue(got["glm"].startswith("Many experts are read from the SSD"))
        self.assertEqual(got["stale"], "")
        self.assertTrue(got["cfCpu"].startswith("Most experts run on the CPU"))

    def test_hy4_its_two_levels_its_own_settings_and_its_monitor_tiers(self):
        # Hy4-Flash ("hy4-flash", maya-hy4): the two levels it is made for (High, Off), High the default; chat settings of
        # its own; a level of another model's goes to High; the Monitor: the CPU lane and the n-gram table's
        # read, the experts in VRAM from its INFO line - no SSD tier, no promotions
        got = self.node("""
const m = await import(web + "/monitor.js"), lib = await import(web + "/lib.js"), tc = await import(web + "/turbo-core.js");
const out = {family: st.familyOf("hy4-flash"), others: ["glm-5.3-flash", "glm-5.3", "deepseek-v4.1-flash", "minimax-m3.1-flash",
  "cyber-frost-3.8-ps", "qwen3.8-flash-next", ""].map((x) => st.familyOf(x))};
st.setFamily("hy4-flash");
st.S.health = {model: "hy4-flash"};
out.levels = st.LEVELS; out.dflt = st.DEFAULTS.thinking; out.titles = st.thinkTitles(); out.key = st.prefsKey();
out.nearest = ["none", "auto", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l));
out.pills = st.LEVELS.map((l) => st.thinkPill(l.id).i);
out.fastest = tc.fastestThinking(st.THINKING);
out.name = lib.modelName("hy4-flash"); out.logo = lib.modelLogo("hy4-flash"); out.catalogLogo = lib.modelLogo("Hy4-Flash · Maya-XS");
const eng = {engine_kind: "hy4", experts: "6144", vram_slots: "1900"}, n = {vram_hit: 0.31, cpu: 5.52, engram_ms: 0.42};
out.set = m.tierSet(eng).map((x) => [x.key, x.label]); out.shares = sv.tierShares(n, eng);
out.tip = m.tierTip(n, eng, {disk: 0}); out.calm = m.tierTip({...n, vram_hit: 0.9}, eng, {disk: 0});
out.sets = ["ds4", "mm3", "qwen", "glm-fast"].map((k) => m.tierSet({engine_kind: k}).map((x) => x.key).join());
// its INFO line as the server parses it (numbers): tensor parallel (every expert's slices on the members: all in VRAM),
// a layer split with all of them in VRAM, one GPU with the CPU lane (Jupiter's V100, Maya-XS)
const info = (line) => Object.fromEntries(line.split(" ").slice(1).map((kv) => kv.split("=")).map(([k, v]) => [k, /^-?\\d+$/.test(v) ? +v : v]));
const lay = {tp: "INFO engine=hy4 engine_kind=hy4 model=Hy4-flash ctx=32768 vram_gb=49.40 dspark=0 mtp=1 experts=20992 vram_slots=20992",
             one: "INFO engine=hy4 engine_kind=hy4 model=Hy4-flash ctx=32768 vram_gb=31.40 dspark=0 mtp=1 experts=20992 vram_slots=8118"};
out.lay = Object.fromEntries(Object.entries(lay).map(([k, l]) => [k, sv.tierShares({vram_hit: 1, cpu: 0}, info(l))]));
out.layTip = m.tierTip({vram_hit: 1, cpu: 0, engram_ms: 0.07}, info(lay.tp), {disk: 0});
console.log(JSON.stringify(out));""")
        self.assertEqual(got["family"], "hy4")
        self.assertEqual(got["others"], ["glm", "glm", "deepseek", "minimax", "qwen", "qwen", "glm"])   # (as before)
        self.assertEqual([(lv["id"], lv["name"]) for lv in got["levels"]], [("none", "Off"), ("high", "High")])
        self.assertEqual((got["dflt"], got["key"], got["fastest"]), ("high", "sampling_hy4", "none"))
        self.assertEqual(sorted(got["titles"]), ["high", "none"])
        self.assertEqual(got["titles"]["none"], "No thinking: it answers right away (Hy4.1-Flash's no_think)")
        self.assertEqual(got["nearest"], ["none", None, None, "high", "high", "high", "high"])   # (None: its default, High)
        self.assertEqual(len(got["pills"]), 2)
        self.assertEqual((got["name"], got["logo"], got["catalogLogo"]),
                         ("Hy4 Flash", {"src": "web/logo-hy4.svg", "mono": False}, {"src": "web/logo-hy4.svg", "mono": False}))
        self.assertTrue((ROOT / "serve" / "web" / "logo-hy4.svg").is_file())
        self.assertEqual(got["set"], [["cpu", "Run on the CPU"], ["engram_ms", "N-gram memory"]])
        self.assertEqual(got["shares"], {"vu": 1900, "ru": 4244, "total": 6144, "disk": 0, "vramGb": None, "ramGb": None,
                                         "diskGb": None})
        self.assertTrue(got["tip"].startswith("Most experts run on the CPU"))
        self.assertEqual(got["calm"], "")
        # (maya-hy4 before the fix said vram_slots=0 in tensor parallel: the bar all RAM beside a 100% VRAM hit)
        self.assertEqual({k: (v["vu"], v["ru"], v["total"], v["disk"]) for k, v in got["lay"].items()},
                         {"tp": (20992, 0, 20992, 0), "one": (8118, 12874, 20992, 0)})
        self.assertEqual(got["layTip"], "")
        self.assertEqual(got["sets"], ["ram_fetch,disk,promo,engram_ms", "ram_fetch,disk,promo",
                                       "promo,ram_fetch,disk",                    # (Qwen: Promoted since #1103)
                                       "ram_fetch,disk,promo"])                   # (the other engines': unchanged)

    def test_ik2_its_levels_its_own_settings_its_name_and_its_monitor(self):
        # Inkling 2 Mini ("inkling-2-mini", maya-ik2): its template's effort levels by name -
        # Off, Low, Medium, High (its default: 0.9), Max - chat settings of its own; a level of another model's goes to
        # the nearest it has; its name from its id; no maker's mark in lobe-icons (the page's chip); the Monitor: no
        # tiers card (maya-ik2 writes no STAT lines) and the other engines' sets as they were
        got = self.node("""
const m = await import(web + "/monitor.js"), lib = await import(web + "/lib.js"), tc = await import(web + "/turbo-core.js");
const out = {family: st.familyOf("inkling-2-mini"), small: st.familyOf("inkling-2-small"),
  others: ["glm-5.3-flash", "deepseek-v4.1-flash", "minimax-m3.1-flash", "cyber-frost-3.8-ps", "hy4-flash", ""].map((x) => st.familyOf(x))};
st.setFamily("inkling-2-mini");
st.S.health = {model: "inkling-2-mini"};
out.levels = st.LEVELS.map((l) => [l.id, l.name]); out.dflt = st.DEFAULTS.thinking; out.titles = st.thinkTitles(); out.key = st.prefsKey();
out.nearest = ["none", "auto", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l));
out.fastest = tc.fastestThinking(st.THINKING);
out.name = lib.modelName("inkling-2-mini"); out.short = lib.modelName("inkling-2-mini", true);
out.logo = lib.modelLogo("inkling-2-mini");
const eng = {engine_kind: "ik2", model: "Inkling-2", kv: "fp8", ctx: 262144, gpus: 1};
out.set = m.tierSet(eng).map((x) => x.key).join(); out.setLabels = m.tierSet(eng).map((x) => [x.key, x.label]);
out.ramLabels = Object.fromEntries(["glm-fast", "ds4", "mm3", "qwen", "hy4", "ik2", "ling", "qwen4moe"].map((k) => [
  k, m.tierSet({engine_kind: k}).filter((x) => x.key === "ram_fetch" || x.key === "cpu").map((x) => [x.key, x.label])]));
out.tip = m.tierTip({}, eng, {disk: 0});
out.sets = ["ds4", "mm3", "qwen", "hy4", "glm-fast"].map((k) => m.tierSet({engine_kind: k}).map((x) => x.key).join());
console.log(JSON.stringify(out));""")
        self.assertEqual((got["family"], got["small"]), ("ik2", "ik2"))
        self.assertEqual(got["others"], ["glm", "deepseek", "minimax", "qwen", "hy4", "glm"])   # (as before)
        self.assertEqual(got["levels"], [["none", "Off"], ["low", "Low"], ["medium", "Medium"], ["high", "High"],
                                         ["max", "Max"]])
        self.assertEqual((got["dflt"], got["key"], got["fastest"]), ("high", "sampling_ik2", "none"))
        self.assertEqual(sorted(got["titles"]), ["high", "low", "max", "medium", "none"])
        self.assertIn("its default", got["titles"]["high"])
        self.assertEqual(got["nearest"], ["none", None, "low", "medium", "high", "max", "max"])   # (None: its default)
        self.assertEqual((got["name"], got["short"], got["logo"]), ("Inkling 2 Mini", "Inkling 2 Mini", None))
        self.assertEqual(got["tip"], "")
        self.assertEqual(got["setLabels"], [["ram_fetch", "Stored in RAM \u00b7 run on the GPU"], ["cpu", "Run on the CPU"]])
        self.assertEqual(got["ramLabels"], {
            "glm-fast": [["ram_fetch", "Stored in RAM \u00b7 run on the GPU"]],
            "ds4": [["ram_fetch", "Run on the CPU"]],
            "mm3": [["ram_fetch", "Run on the CPU"]],
            "qwen": [["ram_fetch", "Run on the CPU"]],
            "hy4": [["cpu", "Run on the CPU"]],
            "ik2": [["ram_fetch", "Stored in RAM \u00b7 run on the GPU"], ["cpu", "Run on the CPU"]],
            "ling": [["ram_fetch", "From RAM"]],
            "qwen4moe": [["ram_fetch", "From RAM"]],
        })
        self.assertEqual(got["sets"], ["ram_fetch,disk,promo,engram_ms", "ram_fetch,disk,promo",
                                       "promo,ram_fetch,disk",                    # (Qwen: Promoted since #1103)
                                       "cpu,engram_ms", "ram_fetch,disk,promo"])

    def test_ling_its_levels_its_own_settings_its_name_and_its_monitor(self):
        # Ling-3.2-air ("ling-3.2-air", maya-ling): its template's one switch - Off ("detailed thinking off") and High
        # (its default); chat settings of its own, its sampling the health's (the config's, from tools/ling/download.json)
        # - none written in the page; its name as inclusionAI writes it; the Monitor: maya-ling's STAT tiers (its SSD
        # bytes ssd_gb), its INFO cache and spec=; the other models' as they were
        dl = json.loads((ROOT / "tools/ling/download.json").read_text(encoding="utf-8"))
        health = {"model": "ling-3.2-air", "model_label": "Ling-3.2-air · Maya-S",
                  "defaults": {**dl["sampling"], "reasoning_effort": dl["reasoning_effort"]}}
        got = self.node("""
const m = await import(web + "/monitor.js"), lib = await import(web + "/lib.js"), tc = await import(web + "/turbo-core.js");
const set = await import(web + "/settings.js");
const others = ["glm-5.3-flash", "glm-5.3", "deepseek-v4.1-flash", "minimax-m3.1-flash", "cyber-frost-3.8-ps", "hy4-flash",
  "inkling-2-mini", "", "lingo-7b", "glm-ling"];
const out = {family: st.familyOf("ling-3.2-air"), upper: st.familyOf("Ling-3.2-air"), others: others.map((x) => st.familyOf(x)),
  names: others.map((x) => lib.modelName(x))};
globalThis.fetch = async () => ({ok: true, json: async () => (HEALTH)});
await sv.loadHealth();
out.levels = st.LEVELS.map((l) => [l.id, l.name]); out.dflt = st.DEFAULTS.thinking; out.titles = st.thinkTitles(); out.key = st.prefsKey();
out.sampling = {temperature: st.DEFAULTS.temperature, top_p: st.DEFAULTS.top_p, top_k: st.DEFAULTS.top_k, min_p: st.DEFAULTS.min_p};
out.p = {temperature: st.P.temperature, top_p: st.P.top_p, top_k: st.P.top_k, thinking: st.P.thinking};
out.nearest = ["none", "auto", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l));
out.fastest = tc.fastestThinking(st.THINKING);
out.name = lib.modelName("ling-3.2-air"); out.short = lib.modelName("ling-3.2-air", true); out.logo = lib.modelLogo("ling-3.2-air");
const eng = {engine_kind: "ling", model: "Ling-3.2-air", kv: "f16", experts: 20480, expert_slots: 12000, ram_slots: 8480,
  dspark: 0, mtp: 1, spec: "mtp+lookup"};
const n = {vram_used: 12000, ram_used: 8000, vram_gb: 9.5, ram_gb: 6.3, ssd_gb: 0.4, vram_hit: 0.4, ram_fetch: 3, disk: 0.2, promo: 0.1};
out.set = m.tierSet(eng).map((x) => x.key).join(); out.subs = m.tierSet(eng).map((x) => x.sub);
out.tip = m.tierTip(n, eng, {disk: 480}); out.shares = sv.tierShares(n, eng);
out.glmShares = sv.tierShares(n, {engine_kind: "glm-fast", experts: 20480});
out.sets = ["ds4", "mm3", "qwen", "hy4", "ik2", "glm-fast"].map((k) => m.tierSet({engine_kind: k}).map((x) => x.key).join());
const row = (k) => (set.facts().find((r) => r[0] === k) || [k, null])[1];
st.S.metrics = {engine: eng}; out.facts = {engine: row("Engine"), kv: row("KV cache"), spec: row("Speculation")};
out.specs = ["mtp", "lookup", "off", "weird"].map((s) => { st.S.metrics = {engine: {...eng, spec: s}}; return row("Speculation"); });
st.S.metrics = {engine: {...eng, kv: "q8"}}; out.kvQ8 = row("KV cache");
st.S.metrics = {engine: {engine_kind: "ik2", kv: "fp8", dspark: 0}}; out.ik2 = [row("KV cache"), row("Speculation")];
console.log(JSON.stringify(out));""".replace("HEALTH", json.dumps(health)))
        self.assertEqual((got["family"], got["upper"]), ("ling", "ling"))
        self.assertEqual(got["others"], ["glm", "glm", "deepseek", "minimax", "qwen", "hy4", "ik2", "glm", "glm", "glm"])
        self.assertEqual(got["names"][:7], ["GLM 5.3 Flash", "GLM 5.3", "DeepSeek V4.1 Flash", "MiniMax M3.1 Flash",
                                            "Qwen-3.8-Flash-Next (CYBER-FROST)", "Hy4 Flash", "Inkling 2 Mini"])
        self.assertEqual(got["levels"], [["none", "Off"], ["high", "High"]])
        self.assertEqual((got["dflt"], got["key"], got["fastest"]), ("high", "sampling_ling", "none"))
        self.assertEqual(sorted(got["titles"]), ["high", "none"])
        self.assertIn("detailed thinking off", got["titles"]["none"])
        self.assertIn("its default", got["titles"]["high"])
        self.assertEqual(got["nearest"], ["none", None, None, "high", "high", "high", "high"])
        # (its sampling: download.json's, through the health - the page has no numbers of its own for Ling)
        want = {**dl["sampling"], "min_p": dl["sampling"].get("min_p", 0)}
        self.assertEqual(got["sampling"], want)
        self.assertEqual(got["p"], {**{k: dl["sampling"][k] for k in ("temperature", "top_p", "top_k")},
                                    "thinking": dl["reasoning_effort"]})
        state = (ROOT / "serve/web/state.js").read_text(encoding="utf-8")
        self.assertNotRegex(state, r"ling[^\n]*temperature")
        self.assertEqual((got["name"], got["short"], got["logo"]), ("Ling-3.2-air", "Ling-3.2-air", None))
        self.assertEqual(got["set"], "ram_fetch,disk,promo")
        self.assertIn("computed on the CPU or copied to the GPU", got["subs"][0])
        self.assertTrue(got["tip"].startswith("Most experts run on the CPU"))
        self.assertEqual(got["shares"], {"vu": 12000, "ru": 8000, "total": 20480, "disk": 480, "vramGb": 9.5,
                                         "ramGb": 6.3, "diskGb": 0.4})
        self.assertIsNone(got["glmShares"]["diskGb"])                     # (the others' disk_gb, as before)
        self.assertEqual(got["sets"], ["ram_fetch,disk,promo,engram_ms", "ram_fetch,disk,promo", "promo,ram_fetch,disk",
                                       "cpu,engram_ms", "ram_fetch,cpu", "ram_fetch,disk,promo"])
        self.assertEqual(got["facts"]["engine"], "Ling-3.2-air (maya-ling)")
        self.assertTrue(got["facts"]["kv"].startswith("16-bit (F16), all in VRAM"))
        self.assertTrue(got["kvQ8"].startswith("8-bit, all in VRAM"))
        self.assertTrue(got["facts"]["spec"].startswith("MTP and the prompt lookup"))
        self.assertNotIn("DSpark", got["facts"]["spec"])                  # (its INFO dspark=0: not DeepSeek's drafter)
        self.assertEqual([x.split(":")[0] for x in got["specs"][:2]], ["MTP", "The prompt lookup"])
        self.assertTrue(got["specs"][2].startswith("off"))
        self.assertIsNone(got["specs"][3])                                # (a spec= it does not know: no row)
        # (every key the page reads for Ling is one maya-ling prints: its INFO and STAT lines)
        src = (ROOT / "src/ling/ling_main.cu").read_text(encoding="utf-8")
        info = src[src.index('"INFO engine=ling'):src.index('READY %d')]
        stat = src[src.index('"STAT tok_s='):src.index('"T %d')]
        for k in ("engine_kind=ling", "kv=%s", "spec=%s", "experts=%zu", "expert_slots=%zu", "ram_slots=%zu"):
            self.assertIn(k, info)
        for k in ("vram_hit=", "ram_fetch=", "disk=", "promo=", "vram_used=", "ram_used=", "vram_gb=", "ram_gb=",
                  "ssd_gb=", "draft_acc=", "draft_off="):
            self.assertIn(k, stat)
        self.assertIn('model.kv_q8() ? "q8" : "f16"', info)
        self.assertIn('cal_dec.use_mtp ? (cal_dec.use_lookup ? "mtp+lookup" : "mtp")\n'
                      '                                           : (cal_dec.use_lookup ? "lookup" : "off")', src)
        self.assertTrue(got["ik2"][0].startswith("8-bit (FP8)"))          # (Inkling 2's, as before)
        self.assertTrue(got["ik2"][1].startswith("off (the config's --dspark"))

    def test_ling_models_page_offers_only_what_maya_ling_takes(self):
        # Ling-3.2-air's engine settings: context, drafting (On / Off; a setup's auto shows as On), GPUs, KV cache (F16 / 8-bit), prompt chunk and CPU threads; no answers at once,
        # no tensor parallel, no pictures; the planner's note where a context leaves experts outside VRAM
        got = self.node("""
const md = await import(web + "/models.js");
const out = {opts: [md.lingDraftOptions().map((o) => o.id + ":" + o.label)],
  fit: md.lingFitNote({fits_trunk: true, resident: true, vram_pct: 100, ssd_gib: 0}),
  part: md.lingFitNote({fits_trunk: true, resident: false, vram_pct: 58.4, ssd_gib: 0}),
  ssd: md.lingFitNote({fits_trunk: true, resident: false, vram_pct: 20, ssd_gib: 3.2}),
  none: md.lingFitNote({fits_trunk: false, resident: false, vram_pct: 0, ssd_gib: 0}), empty: md.lingFitNote(undefined)};
console.log(JSON.stringify(out));""")
        self.assertEqual(got["opts"], [["on:On", "none:Off"]])
        self.assertIsNone(got["fit"])
        self.assertIsNone(got["empty"])
        self.assertIn("about 58% of the experts fit in VRAM", got["part"])
        self.assertNotIn("SSD", got["part"])
        self.assertIn("from RAM and the SSD", got["ssd"])
        self.assertIn("do not fit on these GPUs", got["none"])
        js = (ROOT / "serve/web/models.js").read_text(encoding="utf-8")
        body = js[js.index("function lingFields"):js.index("\n}\n", js.index("function lingFields"))]
        flags = set(re.findall(r'flag=(?:"([^"]+)"|\$\{"([^"]+) ")', body))
        self.assertEqual({a or b for a, b in flags}, {"--drafting", "--reserve-gb", "--kv", "--prefill-chunk", "--cpu-threads"})
        self.assertIn("contextRow(", body)                                  # (--max-context)
        self.assertIn("gpus,", body)                                        # (the GPUs row: the layers split over them)
        for word in ("--parallel", "Answers at once", "Images", "--vision", "Tensor", "--tp", "Windows", "AMD", "Mac"):
            self.assertNotIn(word, body)
        # (the server's keys for it are the page's; the other models' fields as they were)
        from serve import models as M
        sent = {"context", "draft", "gpus", "reserve_gb", "kv", "prefill_chunk", "cpu_threads"}
        self.assertTrue(sent <= set(M.LING_KEYS))
        self.assertIn('if (m.family === "ik2") return ik2Fields(m, d, ch);\n  if (m.family === "ling") return lingFields(', js)

    # Qwen4-35B-A3B (maya-qwen4moe) by every name it has: the API's id, Qwen's and unsloth's names, Maya's names for
    # them (tools/maya_quants.py QWEN4_NAMES: the full names, shown names and config stems; the setup ids of the ones
    # offered, QWEN4_QUANTS) - and Qwen3.8's (CYBER-FROST, the `maya` engine's Qwen path), which keep their "qwen"
    # family
    @staticmethod
    def qwen4_names():
        sys.path.insert(0, str(ROOT / "tools"))
        import maya_quants as Q
        setup = (ROOT / "tools/qwen4moe_setup.py").read_text(encoding="utf-8")
        api_id = re.search(r'^MODEL_NAME = "([^"]+)"', setup, re.M).group(1)
        q4 = [api_id, api_id.upper(), Q.MODEL[Q.QWEN4], Q.SHOWN[Q.QWEN4], Q.QWEN4, *Q.QWEN4_IDS, "Qwen/Qwen4-35B-A3B",
              Q.QWEN4_REPO, f"hf.co/{Q.QWEN4_REPO}", Q.config_stem(Q.QWEN4, None)]
        for key, name in Q.QWEN4_NAMES.items():         # (all of them: BF16 has no setup id, its names still are)
            fam, ident = Q.QWEN4, Q.setup_id(Q.QWEN4, key)
            q4 += ([ident] if ident else []) + [Q.full_name(fam, key), Q.shown(fam, key), Q.config_stem(fam, key),
                                                f"{Q.MODEL[fam]}-{name}", f"{Q.QWEN4_REPO}:{name}",
                                                f"hf.co/{Q.QWEN4_REPO}:{name}", f"qwen4moe-{key}"]
        maya = (ROOT / "maya.py").read_text(encoding="utf-8")
        q38 = [re.search(rf'^{v} = "([^"]+)"', maya, re.M).group(1) for v in ("QWEN_MODEL_NAME", "QWEN_UD_MODEL_NAME")]
        q38 += [x.upper() for x in q38] + [Q.MODEL["qwen"], Q.SHOWN["qwen"], "Qwen3.8-Flash-Next", "qwen4exp",
                                           "qwen4next", "Qwen4Next-80B", "CYBER-FROST-3.8-PS-qwen4exp",
                                           "cyber-frost-qwen4-tune"]
        # (Qwen3.8's setup ids - CYBER-FROST's and unsloth's UD-IQ2_XS - with their shown names and config stems)
        q38 += [*Q.QWEN_IDS, *Q.QWEN_UD_IDS] + [y for key in ("q5_k_m", "ud-iq2_xs")
                                                for y in (Q.shown("qwen", key), Q.config_stem("qwen", key)) if y]
        return Q, q4, q38

    def test_qwen4_its_levels_its_own_settings_its_name_and_its_monitor(self):
        # Qwen4-35B-A3B ("qwen4-35b-a3b", maya-qwen4moe): a family of its own, told apart before Qwen3.8's rule - its
        # template's efforts off / low / high (its default) / xhigh as the server's levels Off, Low, High and Max (Max
        # the template's xhigh; no Medium, which the template refuses), its own titles, its own chat settings
        # ("sampling_qwen4"), its sampling the health's (MODEL_DEFAULTS); its name as Qwen writes it, Qwen's mark; the
        # Monitor: maya-qwen4moe's INFO (on its CPU backend: the cache FP32 in RAM, all experts on the CPU, no drafting)
        # and the GPU path's STAT tiers; CYBER-FROST / Qwen3.8 and every other model as they were
        Q, q4, q38 = self.qwen4_names()
        sampling, effort = Q.MODEL_DEFAULTS[Q.QWEN4]
        template = ChatTemplate(ROOT / "tools/qwen4/chat_template.jinja")
        health = {"model": "qwen4-35b-a3b", "model_label": Q.shown(Q.QWEN4, "ud-q4_k_xl"),
                  "defaults": {**sampling, "reasoning_effort": template.effort_shown(effort)}}
        got = self.node("""
const m = await import(web + "/monitor.js"), lib = await import(web + "/lib.js"), tc = await import(web + "/turbo-core.js");
const set = await import(web + "/settings.js");
const others = ["glm-5.3-flash", "glm-5.3", "deepseek-v4.1-flash", "minimax-m3.1-flash", "hy4-flash", "inkling-2-mini",
  "ling-3.2-air", ""];
const out = {q4: Q4NAMES.map((x) => [x, st.familyOf(x)]), q38: Q38NAMES.map((x) => [x, st.familyOf(x)]),
  others: others.map((x) => st.familyOf(x))};
st.S.health = {model: "cyber-frost-3.8-ps"}; st.setFamily("cyber-frost-3.8-ps");
out.q38Key = st.prefsKey(); out.q38Levels = st.THINKING.slice(); out.q38Dflt = st.DEFAULTS.thinking;
out.q38Titles = Object.keys(st.thinkTitles());
globalThis.fetch = async () => ({ok: true, json: async () => (HEALTH)});
await sv.loadHealth();
out.levels = st.LEVELS.map((l) => [l.id, l.name]); out.dflt = st.DEFAULTS.thinking; out.titles = st.thinkTitles(); out.key = st.prefsKey();
out.sampling = {temperature: st.DEFAULTS.temperature, top_p: st.DEFAULTS.top_p, top_k: st.DEFAULTS.top_k, min_p: st.DEFAULTS.min_p};
out.p = {temperature: st.P.temperature, top_p: st.P.top_p, top_k: st.P.top_k, thinking: st.P.thinking};
out.nearest = ["none", "auto", "low", "medium", "high", "xhigh", "max"].map((l) => st.levelFor(l));
out.fastest = tc.fastestThinking(st.THINKING);
out.pills = st.LEVELS.map((l) => st.thinkPill(l.id).i);
out.name = lib.modelName("qwen4-35b-a3b"); out.short = lib.modelName("qwen4-35b-a3b", true); out.logo = lib.modelLogo("qwen4-35b-a3b");
out.q38Name = lib.modelName("cyber-frost-3.8-ps"); out.q38Logo = lib.modelLogo("cyber-frost-3.8-ps");
const cpu = {engine_kind: "qwen4moe", model: "qwen4-35b-a3b", kv: "f16", experts: 10240, expert_slots: 0, ram_slots: 10240,
  spec: "off", mtp: 0};
const gpu = {...cpu, backend: "cuda", expert_slots: 4000, ram_slots: 6240, spec: "mtp", mtp: 1};
const n = {vram_used: 4000, ram_used: 6000, vram_hit: 0.4, ram_fetch: 3, disk: 0.2, promo: 0.1};
out.set = m.tierSet(cpu).map((x) => x.key).join(); out.subs = m.tierSet(cpu).map((x) => x.sub);
out.tipCpu = m.tierTip(n, cpu, {disk: 240}); out.tipGpu = m.tierTip(n, gpu, {disk: 240});
out.shares = sv.tierShares(n, gpu);
out.sets = ["ds4", "mm3", "qwen", "hy4", "ik2", "ling", "glm-fast"].map((k) => m.tierSet({engine_kind: k}).map((x) => x.key).join());
out.onCpu = [cpu, gpu, {...cpu, backend: "CPU"}, {engine_kind: "ling"}, null].map((e) => sv.qwen4moeOnCpu(e));
const row = (k) => (set.facts().find((r) => r[0] === k) || [k, null])[1];
st.S.metrics = {engine: cpu}; out.cpu = {engine: row("Engine"), kv: row("KV cache"), experts: row("Experts"), spec: row("Speculation"), licence: row("Licence")};
st.S.metrics = {engine: {...cpu, kv: "q8"}}; out.cpuQ8 = row("KV cache");
st.S.metrics = {engine: gpu}; out.gpu = {kv: row("KV cache"), experts: row("Experts"), spec: row("Speculation")};
st.S.metrics = {engine: {...gpu, kv: "q8"}}; out.gpuQ8 = row("KV cache");
out.specs = ["mtp+lookup", "lookup", "off", "weird"].map((s) => { st.S.metrics = {engine: {...gpu, spec: s}}; return row("Speculation"); });
st.S.metrics = {engine: {engine_kind: "ling", kv: "f16", spec: "off"}}; out.ling = [row("KV cache"), row("Speculation")];
out.lingLicence = row("Licence");
st.S.metrics = {engine: {engine_kind: "nemochonk", kv: "f16"}}; out.ncLicence = row("Licence");
st.S.metrics = {engine: {engine_kind: "hy4", experts: 100, vram_slots: 40}}; out.hy4 = row("Experts");
out.kvb = sv.QWEN4MOE_KV_BYTES;
out.host = sv.ctxHint(32768, {host: sv.QWEN4MOE_KV_BYTES.cpu, now: 32768});
out.hostMore = sv.ctxHint(131072, {host: sv.QWEN4MOE_KV_BYTES.cpu, now: 32768});
out.vram = sv.ctxHint(131072, {vram: 26048, now: 32768});
out.plain = sv.ctxHint(131072, {});
// the reload's question says its RAM; the other engines' as before
st.S.ctxInfo = {context: 32768, min: 4096, max: 1048576};
const ask = async (engine, n) => {
  st.S.metrics = {engine};
  const answer = sv.confirmContext(n, 0), body = st.S.dialog.body;
  st.S.dialog.actions[0].run();
  await answer;
  return body.match(/<p class="muted">[^<]*<[/]p>/g) || [];
};
out.ask = [await ask(cpu, 131072), await ask(gpu, 131072)];
console.log(JSON.stringify(out));""".replace("HEALTH", json.dumps(health)).replace("Q4NAMES", json.dumps(q4))
                        .replace("Q38NAMES", json.dumps(q38)))
        self.assertEqual([x for x, f in got["q4"] if f != "qwen4"], [])            # (every Qwen4 name: its own family)
        self.assertGreaterEqual(len(got["q4"]), 8 * 22)
        self.assertEqual([x for x, f in got["q38"] if f != "qwen"], [])            # (Qwen3.8 / CYBER-FROST: as before)
        self.assertEqual(got["others"], ["glm", "glm", "deepseek", "minimax", "hy4", "ik2", "ling", "glm"])
        self.assertEqual((got["q38Key"], got["q38Levels"], got["q38Dflt"]),
                         ("sampling_qwen", ["none", "low", "medium", "xhigh"], "xhigh"))
        self.assertEqual(got["q38Titles"], ["none", "low", "medium", "xhigh"])
        self.assertEqual(got["levels"], [["none", "Off"], ["low", "Low"], ["high", "High"], ["max", "Max"]])
        self.assertEqual((got["dflt"], got["key"], got["fastest"]), ("high", "sampling_qwen4", "none"))
        self.assertEqual(got["pills"], [0, 1, 2, 3])
        self.assertEqual(sorted(got["titles"]), ["high", "low", "max", "none"])
        self.assertIn("reasoning effort off", got["titles"]["none"])
        self.assertIn("its default", got["titles"]["high"])
        self.assertIn("xhigh", got["titles"]["max"])
        # (a chat from another model: the nearest level Qwen4 has - Qwen3.8's Medium and MiniMax's XHigh included)
        self.assertEqual(got["nearest"], ["none", None, "low", "high", "high", "max", "max"])
        self.assertEqual(got["sampling"], {**sampling, "min_p": 0})
        self.assertEqual(got["p"], {**sampling, "thinking": effort})
        self.assertEqual((got["name"], got["short"]), ("Qwen4-35B-A3B", "Qwen4-35B-A3B"))
        self.assertEqual(got["logo"], {"src": "web/logo-qwen.svg", "mono": False})
        self.assertEqual((got["q38Name"], got["q38Logo"]), ("Qwen-3.8-Flash-Next (CYBER-FROST)", got["logo"]))
        # every level the page sends reaches Qwen4's template as an effort it takes (off, low, high, xhigh: the
        # server's map - serve/frontend.py, serve/qwen4moe_chat.py), in order; the template itself refuses Medium
        from serve.frontend import openai_to_messages
        sent = {}
        for level, _ in got["levels"] + [[x, ""] for x in got["nearest"] if x]:
            messages, tools, kwargs = openai_to_messages({"messages": [{"role": "user", "content": "Hi"}],
                                                          "reasoning_effort": level}, qwen4=True)
            sent[level] = re.search(r"Reasoning effort is set to (\w+)\.", template.render(messages, tools, **kwargs)).group(1)
        self.assertEqual(sent, {"none": "off", "low": "low", "high": "high", "max": "xhigh"})
        self.assertTrue(set(sent.values()) <= {"off", "low", "high", "xhigh"})
        with self.assertRaisesRegex(Exception, "Supported efforts are xhigh, high, low and off"):
            template.template.render(messages=[{"role": "user", "content": "Hi"}], add_generation_prompt=True,
                                     reasoning_effort="medium")
        # (a run config's level, any spelling: /health says one of the page's levels)
        self.assertTrue({template.effort_shown(v) for v in ("none", "off", "low", "medium", "high", "xhigh", "max",
                                                            "auto")} <= {lv for lv, _ in got["levels"]})
        self.assertEqual(template.thinking_levels(), [lv for lv, _ in got["levels"]])
        # the Monitor: maya-qwen4moe's GPU-path STAT tiers; no "more VRAM" advice where it computes on the CPU
        self.assertEqual(got["set"], "ram_fetch,disk,promo")
        self.assertIn("page cache or SSD", got["subs"][1])
        self.assertEqual(got["tipCpu"], "")
        self.assertTrue(got["tipGpu"].startswith("Most experts run on the CPU"))
        self.assertEqual(got["shares"], {"vu": 4000, "ru": 6000, "total": 10240, "disk": 240, "vramGb": None,
                                         "ramGb": None, "diskGb": None})
        self.assertEqual(got["sets"], ["ram_fetch,disk,promo,engram_ms", "ram_fetch,disk,promo", "promo,ram_fetch,disk",
                                       "cpu,engram_ms", "ram_fetch,cpu", "ram_fetch,disk,promo", "ram_fetch,disk,promo"])
        self.assertEqual(got["onCpu"], [True, False, True, False, False])
        self.assertEqual(got["cpu"]["engine"], "Qwen4 MoE (maya-qwen4moe)")
        self.assertEqual(got["cpu"]["licence"], "Qwen4 engine by Peasant Smith / Project Maya - "
                                               "https://github.com/mw00/project-maya")   # (its licence's notice)
        self.assertEqual(got["ncLicence"], "Mistral 5 Nano engine by Peasant Smith / Project Maya - "
                                          "https://github.com/mw00/project-maya")
        self.assertIsNone(got["lingLicence"], "another engine's information shows a Qwen4 licence")
        self.assertTrue(got["cpu"]["kv"].startswith("32-bit (FP32), in RAM, as the CPU backend keeps it whatever --kv"))
        self.assertEqual(got["cpuQ8"], got["cpu"]["kv"])                   # (on the CPU --kv changes nothing yet)
        self.assertIn("10 attention layers; the other 30 keep a fixed-size state", got["cpu"]["kv"])
        self.assertEqual(got["cpu"]["experts"], "10,240 routed; all of them computed on the CPU, read in place from the model file")
        self.assertEqual(got["cpu"]["spec"], "off: the CPU backend drafts nothing yet")
        self.assertTrue(got["gpu"]["kv"].startswith("16-bit (F16), all in VRAM"))
        self.assertTrue(got["gpuQ8"].startswith("8-bit (Q8), all in VRAM"))
        self.assertEqual(got["gpu"]["experts"], "10,240 routed; room for 4,000 in VRAM and 6,240 in RAM")
        self.assertTrue(got["gpu"]["spec"].startswith("MTP: the model's MTP layer proposes"))
        self.assertTrue(got["specs"][0].startswith("MTP and the prompt lookup: the model's MTP layer"))
        self.assertTrue(got["specs"][1].startswith("The prompt lookup"))
        self.assertTrue(got["specs"][2].startswith("off (the config's --drafting off"))
        self.assertIsNone(got["specs"][3])
        self.assertTrue(got["ling"][0].startswith("16-bit (F16), all in VRAM (7 attention layers"))   # (as before)
        self.assertTrue(got["ling"][1].startswith("off (the config's --drafting off"))
        self.assertEqual(got["hy4"], "100 routed; 40 in VRAM, the others computed on the CPU from RAM")
        # the context on the CPU: its cache in RAM, FP32 - the CPU backend's own count (src/qwen4moe), for Qwen4's 10
        # attention layers of 2 KV heads x 256 (K and V) and the 128-wide indexer key (its GGUFs' header)
        cpu_src = (ROOT / "src/qwen4moe/q4_backend_cpu.cpp").read_text(encoding="utf-8")
        self.assertIn('info_.kv_type       = "f32";', cpu_src)
        # (one input: its 16-byte cell; per attention layer K and V and the raw indexer key, and 1 / kpool (4) of a
        # pooled indexer key; the MTP block off)
        self.assertIn("mem_.kv_per_input  = per_input_ + (per_pool_ + kpool_ - 1) / kpool_;", cpu_src)
        self.assertEqual(got["kvb"]["cpu"], 16 + 10 * 4 * (2 * 2 * 256 + 128) + (10 * 4 * 128 + 3) // 4)
        self.assertEqual(got["host"], "≈ 1.4 GB of RAM for the context, computed on the CPU.")
        self.assertEqual(got["hostMore"], "≈ 5.8 GB of RAM for the context, computed on the CPU · 4.3 GB more than now.")
        self.assertTrue(got["vram"].startswith("≈ 3.2 GB of GPU memory for the context, taken from the experts"))
        self.assertTrue(got["plain"].startswith("How much text the model holds at once"))
        self.assertEqual(got["ask"], [['<p class="muted">Its cost here: about 5.8 GB of RAM for the context, computed on the '
                                       'CPU.</p>'], []])
        # (every key the page reads for Qwen4 is one maya-qwen4moe prints in its INFO line)
        serve_src = (ROOT / "src/qwen4moe/q4_serve.cpp").read_text(encoding="utf-8")
        info = serve_src[serve_src.index('"INFO engine=%s engine_kind=qwen4moe'):serve_src.index("std::string serve_ready_line")]
        for k in ("engine_kind=qwen4moe", "kv=%s", "experts=%llu", "expert_slots=%llu", "ram_slots=%llu", "spec=%s",
                  "mtp=%d", "backend=%s", "vram_slots=%llu", "vram_gb=%s", "ram_gb=%s", "disk_gb=%s"):
            self.assertIn(k, info)
        for k in ("vram_hit=", "ram_fetch=", "disk=", "promo=", "vram_used=", "ram_used=", "vram_gb=", "ram_gb=",
                  "disk_gb=", "VRAM dev="):
            self.assertIn(k, serve_src)
        draft_src = (ROOT / "src/qwen4moe/q4_draft.cpp").read_text(encoding="utf-8")
        for k in ("draft_acc=", "draft_off="):
            self.assertIn(k, draft_src)
        # GPU Qwen4: pre-STAT tierShares fallback from INFO and live speculationView from STAT draft_acc/draft_off
        q4_live = self.node("""
const gpu = {engine_kind: "qwen4moe", model: "qwen4-35b-a3b", backend: "cuda", kv: "f16", max_context: 131072,
  experts: 10240, expert_slots: 6464, vram_slots: 6464, ram_slots: 3776,
  vram_gb: "9.85", ram_gb: "5.76", disk_gb: "0.00", spec: "mtp", mtp: 1, speculation: ["MTP"]};
const cpu = {engine_kind: "qwen4moe", model: "qwen4-35b-a3b", backend: "cpu", kv: "f16", experts: 10240,
  expert_slots: 0, ram_slots: 10240, spec: "off", mtp: 0};
const now = 1000;
const liveSpec = sv.speculationView({engine: gpu, live: {state: "generating", elapsed_s: 5, spec_off: false},
  tiers: {now: {time: now - 1, draft_acc: 30, draft_off: 40}}}, now);
console.log(JSON.stringify({preGpu: sv.tierShares({}, gpu), preCpu: sv.tierShares({}, cpu), liveSpec}));""")
        self.assertEqual(q4_live["preGpu"], {"vu": 6464, "ru": 3776, "total": 10240, "disk": 0,
                                             "vramGb": 9.85, "ramGb": 5.76, "diskGb": 0.0})
        self.assertEqual(q4_live["preCpu"]["vu"], 0)
        self.assertEqual(q4_live["liveSpec"]["state"], "kept")
        self.assertEqual(q4_live["liveSpec"]["short"], "75%")
        self.assertEqual(q4_live["liveSpec"]["detail"], "30 of 40 drafted")
        turbo = (ROOT / "serve/web/turbo.js").read_text(encoding="utf-8")
        self.assertIn('["hy4", "ik2", "ling", "qwen4"].includes(familyOf())', turbo)   # (no expert skipping to promise)

    def test_qwen4_models_page_offers_only_what_maya_qwen4moe_takes(self):
        # Qwen4-35B-A3B's engine settings: context, drafting (Auto / MTP / Off where its GGUF has the MTP layer), GPUs,
        # VRAM kept free, KV cache (F16 / Q8), prompt chunk and CPU threads - each one maya-qwen4moe takes; images and
        # answers at once said as coming; its card says where it computes (CPU without --backend); its downloads, by
        # maya_quants' ids, under a heading of their own
        Q, _q4, _q38 = self.qwen4_names()
        got = self.node("""
const md = await import(web + "/models.js");
const out = {be: [[], ["--serve", "--backend", "cuda"], ["--backend", "hip"], ["--backend", "sycl"], ["--backend"], undefined]
  .map((a) => md.qwen4moeBackend(a)),
  beOf: [{family: "ik2", backend: "cuda"}, {family: "ik2", backend: "hip"}, {family: "ik2", backend: "intel"},
         {family: "glm", backend: "metal"}, {family: "qwen4moe", command: {args: ["--backend", "sycl"]}}]
    .map((x) => md.backendOf(x)),
  opts: [[["auto", "mtp", "none"], "auto"], [["none"], "auto"], [["none"], "none"], [["auto", "mtp", "none"], "mtp"]]
    .map(([d, now]) => md.qwen4moeDraftOptions({draft: d}, now).map((o) => o.id + ":" + o.label)),
  flag: ["auto", "mtp", "none"].map((d) => md.qwen4moeDraftFlag(d)), downloads: md.QWEN4MOE_DOWNLOADS};
// its Engine settings as the sheet builds them (the rows, their flags and lines): a config the setup writes today (no
// --backend: the CPU) at 128K, and one on a GPU with the 8-bit cache (the default - owner, 4 Dec 2026)
md.MS.data = {gpus: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}]};
const m = {family: "qwen4moe", model: "qwen4-35b-a3b", file: "maya-qwen4-ud-q4_k_xl.json", running: false, backend: "cuda",
  choices: {draft: ["auto", "mtp", "none"], images: false, kv: ["q8", "f16"]},
  context_range: {min: 4096, max: 1048576, tested: 32768},
  qwen4moe_kv_bytes: {q8: 12342, f16: 23232},
  qwen4moe_fit: {
    q8: {131072: {mode: "gpu", mode_name: "resident", speed: "the fastest: every weight stays on the GPU",
                  cache_gb: 1.8, fits: true, runs: true},
         1048576: {mode: "drive", mode_name: "drive", cache_gb: 12.9, fits: false, runs: true,
                   speed: "slower: 21.3 GiB are read from the drive as they are used"}},
    f16: {131072: {mode: "gpu", mode_name: "resident", speed: "the fastest: every weight stays on the GPU",
                   cache_gb: 3.4, fits: true, runs: true}}},
  settings: {context: 32768, gpus: [0], env: {}, images: false, parallel: 1, kv: "q8", draft: "auto", reserve_gb: null,
             prefill_chunk: null, cpu_threads: null}, command: {exe: "maya-qwen4moe", args: ["--serve", "--model", "/m/a.gguf"]}};
const walk = (v, rows) => {
  if (!v || typeof v !== "object") return;
  if (Array.isArray(v)) { v.forEach((x) => walk(x, rows)); return; }
  const n = v.type && v.type.name;
  if (n === "Row") rows.push([v.props.label, v.props.flag || null, v.props.hint || "", v.props.warn || ""]);
  if (n === "CtxSlider") rows.push(["slider", null, v.props.hint, ""]);
  if (n === "Seg") rows.push(["options", v.props.label, v.props.options.map((o) => o.id).join(), ""]);
  if (v.props) { walk(v.props.children, rows); walk(v.props.below, rows); }
};
const tabs = (mm, d) => md.fieldsOf(mm, d).map((t) => { const rows = []; walk(t.rows, rows); return [t.label, rows]; });
out.cpu = tabs(m, {...m.settings, context: 131072});
out.gpu = tabs({...m, command: {exe: "maya-qwen4moe", args: ["--serve", "--backend", "cuda"]}}, {...m.settings, kv: "q8"});
out.drive = tabs({...m, command: {exe: "maya-qwen4moe", args: ["--serve", "--backend", "cuda"]}},
                 {...m.settings, kv: "q8", context: 1048576});
out.defaults = md.QWEN4MOE_KV_BYTES;
out.intel = tabs({...m, backend: "intel", choices: {draft: ["none"], images: false, kv: ["q8", "f16"]}}, m.settings);
console.log(JSON.stringify(out));""", fields=True)
        self.assertEqual(got["be"], ["CPU", "CUDA", "HIP", "SYCL", "CPU", "CPU"])
        self.assertEqual(got["beOf"], ["CUDA", "HIP", "Intel Arc (SYCL)", "Metal", "SYCL"])
        self.assertEqual(got["opts"], [["auto:Auto", "mtp:MTP", "none:Off"], ["auto:Auto", "none:Off"], ["none:Off"],
                                       ["auto:Auto", "mtp:MTP", "none:Off"]])
        self.assertEqual(got["flag"], ["auto", "mtp", "off"])
        self.assertIn("in place (no pack)", got["downloads"])
        rows = {t: {r[0]: r[1:] for r in rs} for t, rs in got["cpu"]}
        self.assertEqual([t for t, _ in got["cpu"]], ["Model", "GPUs and memory", "Speed"])
        self.assertEqual([r[0] for _, rs in got["cpu"] for r in rs if r[0] not in ("slider", "options")],
                         ["Context size", "Fit", "Drafting", "Images", "Answers at once", "GPUs", "VRAM kept free",
                          "KV cache", "Prompt chunk", "CPU threads"])
        model, mem, speed = rows["Model"], rows["GPUs and memory"], rows["Speed"]
        self.assertEqual(model["slider"][1], "≈ 5.8 GB of RAM for the context, computed on the CPU · 4.3 GB more than now.")
        self.assertEqual(model["Context size"][2], "Beyond 32K is untested on this engine.")
        self.assertIn("in resident mode: the fastest: every weight stays on the GPU", model["Fit"][1])
        self.assertIn("never too big to offer", model["Fit"][1])
        self.assertEqual(model["Drafting"][0], "--drafting auto")
        self.assertIn("The CPU backend drafts nothing yet", model["Drafting"][1])
        self.assertEqual(model["Images"][0], "--mmproj")                       # (a switch now: the vision tower is in the engine)
        self.assertIn("without its vision projector", model["Images"][1])            # (this config was set up without --mmproj)
        self.assertEqual(model["Answers at once"][0], "--parallel")
        self.assertIn("Up to 8", model["Answers at once"][1])
        self.assertIn("The engine runs on the CPU here", mem["GPUs"][1])
        self.assertIn("The engine runs on the CPU here", mem["VRAM kept free"][1])
        self.assertIn("FP32, 47,376 bytes a context token", mem["KV cache"][1])
        self.assertIn("Q8, the default", mem["KV cache"][1])
        self.assertEqual(mem["options"][1], "q8,f16")
        self.assertIn("Empty: the engine's own, 512.", speed["Prompt chunk"][1])
        self.assertIn("one a physical core", speed["CPU threads"][1])
        gpu = {t: {r[0]: r[1:] for r in rs} for t, rs in got["gpu"]}
        self.assertEqual(gpu["Model"]["slider"][1], "≈ 0.4 GB of GPU memory for the context, taken from the experts.")
        self.assertNotIn("CPU backend", gpu["Model"]["Drafting"][1])
        self.assertEqual(gpu["GPUs and memory"]["GPUs"][1], "The engine splits the model across the GPUs picked. At least one.")
        self.assertIn("Q8, the default (int8 rows): about 12,342 bytes a context token. F16: about 23,232",
                      gpu["GPUs and memory"]["KV cache"][1])
        # (owner, 4 Dec 2026: a quant is never too big - at 1M the page says the drive, slower)
        drive = {t: {r[0]: r[1:] for r in rs} for t, rs in got["drive"]}
        self.assertIn("in drive mode: slower: 21.3 GiB are read from the drive", drive["Model"]["Fit"][1])
        intel = {t: {r[0]: r[1:] for r in rs} for t, rs in got["intel"]}
        self.assertEqual(intel["Model"]["options"][1], "auto,none")      # (the config's own auto stays shown)
        self.assertTrue(intel["Model"]["Drafting"][1].startswith("Intel GPUs decode token by token for now."))
        js = (ROOT / "serve/web/models.js").read_text(encoding="utf-8")
        body = js[js.index("function qwen4moeFields"):js.index("\n}\n", js.index("function qwen4moeFields"))]
        flags = {a or b for a, b in re.findall(r'flag=(?:"([^"]+)"|\$\{"([^"]+) ")', body)}
        self.assertEqual(flags, {"--drafting", "--mmproj", "--parallel", "--reserve-gb", "--kv", "--prefill-chunk", "--cpu-threads"})
        # (each one a flag maya-qwen4moe takes - its own usage text - and a setting the server writes for it)
        usage = (ROOT / "src/qwen4moe/q4_main.cpp").read_text(encoding="utf-8")
        for f in flags | {"--max-context", "--gpus"}:
            self.assertRegex(usage, r'"  [^"]*' + re.escape(f) + r"\b", f)
        self.assertIn("contextRow(", body)                                  # (--max-context)
        self.assertIn("gpus,", body)                                        # (--gpus: the GPUs row)
        for word in ("--vision", "--tp", "--ple", "--mtp", "Tensor"):
            self.assertNotIn(word, body)
        from serve import models as M
        sent = {"context", "images", "draft", "gpus", "kv", "parallel", "reserve_gb", "prefill_chunk", "cpu_threads"}
        self.assertTrue(sent <= set(M.QWEN4MOE_KEYS))
        self.assertEqual(M.QWEN4MOE_KV, ("q8", "f16"))                    # (int8 first: the default)
        self.assertEqual(M.QWEN4MOE_CONTEXTS, [8192, 32768, 65536, 131072, 262144, 524288, 1048576])
        self.assertIn('if (m.family === "ling") return lingFields(m, d, s, ch, gpus);\n'
                      '  if (m.family === "qwen4moe") return qwen4moeFields(m, d, s, ch, gpus);', js)
        self.assertIn('if (m.family === "ik2") return ik2Fields(m, d, ch);\n  if (m.family === "ling") return lingFields(', js)
        # (its card: text only, and where it computes - CUDA / HIP / Intel Arc / Metal)
        self.assertIn('m.family === "ling" || m.family === "qwen4moe" ? "text only"', js)
        self.assertIn('m.backend === "intel" ? "Intel Arc (SYCL)" : m.backend === "metal" ? "Metal" : "CUDA"', js)
        self.assertEqual(js.count("[backendOf(m), size(m.size), setUpOn(m.written)]"), 2)
        # (its downloads: the catalog's family - maya_quants' - and its ids, qwen4-<key>, Qwen4's own to the page)
        self.assertIn(f'const qwen4moeRow = (c) => c.family === "{Q.QWEN4}";', js)
        self.assertEqual({ident.split("-", 1)[0] for _f, _k, _t, ident in Q.QWEN4_QUANTS}, {"qwen4"})
        # (the rows offered: all but BF16 - the owner's decision of 4 Dec 2026 - and any HELD quants, in OFFERED order)
        held = {n.lower() for n in Q._qwen4moe_setup.HELD}
        self.assertEqual([k for _f, k, _t, _i in Q.QWEN4_QUANTS],
                         [n.lower() for n in Q._qwen4moe_setup.OFFERED])
        self.assertEqual({k for _f, k, _t, _i in Q.QWEN4_QUANTS},
                         {k for k in Q.QWEN4_NAMES if k != "bf16" and k not in held})
        self.assertEqual(len(Q.QWEN4_QUANTS), len(Q.QWEN4_NAMES) - 1 - len(held))

    def test_about_has_the_support_line_always_and_the_update_card_none(self):
        # owner 2026-11-05: one line on About (always, also while an update shows), its link on "supporting me" in bold
        # violet; no row under an update's button; the sidebar's heart stays
        web = ROOT / "serve" / "web"
        js = (web / "settings.js").read_text(encoding="utf-8")
        line = js[js.index("const SupportLine"):js.index("function UpdateCard")]
        body = line.split("<span>", 1)[1].split("</span></p>", 1)[0].replace('${" "}', " ")
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", body))
        self.assertEqual(text, "I build Maya because I believe everyone should have access to great local AI. If you enjoy "
                               "what I'm building, consider supporting me. Every little bit helps keep the project alive "
                               "and growing. ❤️")
        self.assertRegex(line, r'<a class="support-link" href=\$\{SUPPORT_URL\} target="_blank" rel="noopener"\s+'
                               r'title="[^"]*">supporting me</a>')
        self.assertNotIn('name="heart"', line)                               # (no second heart before the text)
        card = js[js.index("function UpdateCard"):js.index("\n}\n", js.index("function UpdateCard"))]
        self.assertNotIn("SupportLine", card)
        self.assertIn("<${UpdateCard}/>\n    <${SupportLine}/>", js)               # (About: always, under the update)
        css = (web / "settings.css").read_text(encoding="utf-8")
        rule = re.search(r"\.set-support \.support-link \{([^}]*)\}", css).group(1)
        self.assertIn("font-weight: 700", rule)
        self.assertIn("color: var(--st-accent-text)", rule)
        self.assertEqual(len(re.findall(r"--st-accent-text:\s*#", (web / "tokens.css").read_text(encoding="utf-8"))), 2)
        self.assertIn("heart-link", (web / "sidebar.js").read_text(encoding="utf-8"))   # (the sidebar's heart stays)

    def test_context_slider_reaches_each_models_own_top(self):
        # the Models page's Context size: Settings > Model's stops over each model's range (its trained context, up to
        # 1M), the size a config has kept as a stop of its own
        got = self.node("""
const r1m = {min: 4096, max: 1048576}, r256 = {min: 4096, max: 262144};
st.S.ctxInfo = {...r1m, context: 131072};
console.log(JSON.stringify({m1: sv.ctxStopsIn(r1m, 131072), m256: sv.ctxStopsIn(r256, 131072, 100000),
                            settings: sv.ctxStops(), none: sv.ctxStopsIn(null, 1),
                            win: sv.ctxHint(16384, {now: 131072, win: 32768, whole: true, ram: sv.GLM_KV_BYTES}),
                            past: sv.ctxHint(131072, {now: 131072, win: 32768, whole: true, ram: sv.GLM_KV_BYTES})}));""")
        self.assertEqual((got["m1"][0], got["m1"][-1]), (4096, 1048576))
        self.assertEqual(got["m1"], got["settings"])                     # (the same stops as Settings > Model's)
        self.assertEqual(got["m256"][-1], 262144)
        self.assertIn(100000, got["m256"])
        self.assertEqual(got["none"], [])
        self.assertEqual(got["win"], "Up to 32K the whole cache stays in VRAM.")
        self.assertTrue(got["past"].startswith("≈ 1.5 GB of RAM for the context"), got["past"])

    def test_monitor_uma_topology_and_ram_tier_kind(self):
        # Automatic unified / carve-out / mixed / discrete detection and owned vs OS page-cache RAM classification
        from serve import gpu_map
        parsed = gpu_map.parse("VRAM dev=0 pci=0000:49:00.0 integrated=1 total=188978561024 free=106715052852 "
                               "weights=6846494976 kv=33055744 kv_ram=0 act=1234956288 drafter=4129658880 window=0 "
                               "pool=54244270080 helper=0 tail=0 borrow=0 vision=0 vision_own=0 prompt=1360433152 "
                               "tp=0 tp_n=1 slots=7628 ctx=32768 layers=0-39")
        self.assertEqual(parsed["integrated"], 1)
        gm = gpu_map.view([parsed], [{"index": 0, "pci": "0000:49:00", "name": "AMD Gorgon Halo",
                                      "used": 64 << 30, "total": 176 << 30, "integrated": True,
                                      "vram_dedicated": 512 << 20, "procs": None}], engine_pid=None)
        self.assertTrue(gm[0]["integrated"])
        self.assertEqual(gm[0]["vram_dedicated"], 512 << 20)
        got = self.node("""
const m = await import(web + "/monitor.js");
const GiB = 2 ** 30;
console.log(JSON.stringify({
  kindCache: m.ramTierKind({ram_used: 800, ram_kind: "cache"}, {engine_kind: "ds4"}),
  kindOwned: m.ramTierKind({ram_used: 800, ram_kind: "owned"}, {engine_kind: "ds4"}),
  kindLegacyCache: m.ramTierKind({ram_used: 800}, {engine_kind: "ds4", ram_experts: 0}),
  kindLegacyOwned: m.ramTierKind({ram_used: 800}, {engine_kind: "ds4", ram_experts: 800}),
  kindGlm: m.ramTierKind({ram_used: 800}, {engine_kind: "glm-fast"}),
  haloShared: m.memoryTopology({
    hardware: {ram_total: 125 * GiB, gpu_mem_total: 120 * GiB, gpu_integrated: true,
               gpus: [{index: 0, integrated: true, vram_dedicated: 0.5 * GiB, mem_total: 120 * GiB}]},
  }),
  haloCarve: m.memoryTopology({
    hardware: {ram_total: 32 * GiB, gpu_mem_total: 96 * GiB, gpu_integrated: true,
               gpus: [{index: 0, integrated: true, vram_dedicated: 96 * GiB, mem_total: 96 * GiB}]},
  }),
  haloCarve64: m.memoryTopology({
    hardware: {ram_total: 64 * GiB, gpu_mem_total: 64 * GiB,
               gpus: [{index: 0, integrated: true, vram_dedicated: 64 * GiB, mem_total: 64 * GiB}]},
  }),
  mixed: m.memoryTopology({
    hardware: {ram_total: 188 * GiB, gpu_mem_total: 200 * GiB,
               gpus: [{index: 0, integrated: true, vram_dedicated: 0.5 * GiB, mem_total: 176 * GiB},
                      {index: 1, integrated: false, mem_total: 24 * GiB}]},
  }),
  discrete: m.memoryTopology({
    hardware: {ram_total: 183 * GiB, gpu_mem_total: 32 * GiB,
               gpus: [{index: 0, mem_total: 32 * GiB}]},
  }),
  winViaMap: m.memoryTopology({
    hardware: {ram_total: 32 * GiB, gpu_mem_total: 96 * GiB},
    gpu_map: [{dev: 0, integrated: true, total: 96 * GiB}],
  }),
}));""")
        self.assertEqual(got["kindCache"], "cache")
        self.assertEqual(got["kindOwned"], "owned")
        self.assertEqual(got["kindLegacyCache"], "cache")
        self.assertEqual(got["kindLegacyOwned"], "owned")
        self.assertEqual(got["kindGlm"], "owned")
        self.assertEqual((got["haloShared"]["mode"], got["haloShared"]["carveOut"]), ("unified", False))
        self.assertEqual((got["haloCarve"]["mode"], got["haloCarve"]["carveOut"]), ("unified", True))
        self.assertEqual(got["haloCarve"]["physicalTotal"], (32 + 96) * (2 ** 30))
        self.assertEqual((got["haloCarve64"]["mode"], got["haloCarve64"]["carveOut"]), ("unified", True))
        self.assertEqual(got["haloCarve64"]["physicalTotal"], 128 * (2 ** 30))
        self.assertEqual((got["mixed"]["mode"], got["mixed"]["carveOut"]), ("mixed", False))
        self.assertEqual((got["discrete"]["mode"], got["discrete"]["carveOut"]), ("discrete", False))
        self.assertEqual((got["winViaMap"]["mode"], got["winViaMap"]["carveOut"]), ("unified", True))

    def test_nemochonk_ui_models_monitor_settings_and_thinking(self):
        got = self.node("""
const lib = await import(web + "/lib.js");
const mon = await import(web + "/monitor.js");
const md = await import(web + "/models.js");
const set = await import(web + "/settings.js");
const fam = st.setFamily("nemochonk-nano-95b-a7b-preview");
const titles = st.THINK_TITLES.nemochonk;
const mCpu = {
  file: "maya-nemochonk-maya-l.json", family: "nemochonk", backend: "cpu",
  model: "nemochonk-nano-95b-a7b-preview", quant: "Maya-L",
  command: {args: ["--serve", "--backend", "cpu", "--model", "/m.gguf", "--mmproj", "/v.gguf", "--kv", "f16"]},
  settings: {context: 32768, draft: "auto", images: true, gpus: [], kv: "f16", reserve_gb: "", prefill_chunk: "", cpu_threads: ""},
  choices: {draft: ["auto", "mtp", "none"], images: true, context_range: {min: 4096, max: 1048576}},
};
const mHip = {...mCpu, backend: "hip", command: {args: ["--serve", "--backend", "hip", "--model", "/m.gguf"]}};
md.MS.data = {gpus: [{index: 0, name: "AMD Radeon RX 7900 XTX", vram_gb: 24}]};
const groups = md.fieldsOf(mCpu, mCpu.settings);
const byLabel = (m, parallel, label) => md.fieldsOf(m, {...m.settings, parallel})
  .flatMap((g) => g.rows).find((r) => r?.props?.label === label).props;
const slots = {
  cpu: byLabel(mCpu, 2, "Answers at once").hint,
  gpu: byLabel(mHip, 2, "Answers at once").hint,
  mixed: byLabel(mHip, 2, "Answers at once").warn,
  cpuWarning: byLabel(mCpu, 2, "Answers at once").warn,
  draft: byLabel(mHip, 2, "Drafting").hint,
  manual: byLabel(mHip, 16, "Answers at once").warn,
  solo: byLabel(mHip, 1, "Answers at once").warn,
};
const flags = groups.flatMap((g) => g.rows).map((r) => r && r.props && r.props.flag).filter(Boolean);
const custom = {...mCpu, backend: "cuda", command: {args: ["--backend", "cuda", "--k", "kvarn3", "--v", "kvarn6"]},
  choices: {...mCpu.choices, kv: ["auto", "f16", "q8", "custom"]}, settings: {...mCpu.settings, kv: "custom"}};
const row = md.fieldsOf(custom, custom.settings).flatMap(g => g.rows).find(r => r?.props?.label === "KV cache");
const seg = [row.props.children].flat()[0].props;
st.S.health = {model: "nemochonk-nano-95b-a7b-preview", version: "1.2.24", images: true};
st.S.metrics = {engine: {engine_kind: "nemochonk", backend: "cpu", kv: "f16", experts: 128, spec: "none", max_context: 32768, trained_context: 1048576, images: true}};
const cpuFacts = Object.fromEntries(set.facts());
st.S.metrics = {engine: {engine_kind: "nemochonk", backend: "hip", kv: "f16", experts: 128, expert_slots: 64, ram_slots: 64, spec: "mtp+lookup", parallel: 4, max_context: 32768, trained_context: 1048576, images: true}};
const hipFacts = Object.fromEntries(set.facts());
st.S.ctxInfo = {context: 32768};
const fourChats = sv.ctxEstimate(65536);
const noHead = sv.nemochonkLiveKv({engine_kind: "nemochonk", backend: "cpu", parallel: 2, spec: "lookup"}, 65536);
const autoLong = sv.nemochonkKvPerToken("auto", 2, true, 1048576);
const running = {...custom, running: true, settings: {...custom.settings, parallel: 2}};
const liveHint = () => byLabel(running, 2, "Context size").below.props.hint;
st.S.metrics.engine = {...st.S.metrics.engine, backend: "cuda", parallel: 2, mtp: 1,
  kv: "kvarn3/kvarn6-it16-pt0-d256-i4x128-g128"};
const liveCustom = liveHint();
st.S.metrics.engine.kv = "q8-pt1024-d256-i4x128-g128";
const liveTail = sv.ctxEstimate(32768);
st.S.ctxInfo = {context: 32768, kv_ctx: 32768, kv_gb: 0.5};
const measured = liveHint();
console.log(JSON.stringify({
  name: lib.modelName("nemochonk-nano-95b-a7b-preview"),
  shortName: lib.modelName("nemochonk-nano-95b"),
  fam, thinking: st.THINKING, titles,
  kv: sv.NEMOCHONK_KV_BYTES,
  onCpu: sv.nemochonkOnCpu({engine_kind: "nemochonk", backend: "cpu"}),
  onHip: sv.nemochonkOnCpu({engine_kind: "nemochonk", backend: "hip"}),
  backCpu: md.backendOf(mCpu), backHip: md.backendOf(mHip),
  customContext: byLabel(custom, 2, "Context size").below.props.hint,
  selected: seg.value, options: seg.options.map(o => o.id), hint: row.props.hint,
  flags, slots,
  tierKeys: mon.tierSet({engine_kind: "nemochonk"}).map((x) => x.key),
  tipCpu: mon.tierTip({vram_hit: 0.1}, {engine_kind: "nemochonk", backend: "cpu"}),
  tipGpu: mon.tierTip({vram_hit: 0.2}, {engine_kind: "nemochonk", backend: "hip"}),
  cpuFacts, hipFacts, fourChats, noHead, autoLong, liveCustom, liveTail, measured,
  mistralFam: st.setFamily("mistral-5-nano"),
  mistralThinking: st.THINKING.slice(),
  mistralKey: (st.S.health = {model: "mistral-5-nano"}, st.prefsKey()),
  mistralNoOffOverride: (st.setFamily("mistral-5-nano", ["none", "low", "high", "max"]), st.THINKING.slice()),
  mistral50Fam: st.familyOf("mistral-50"),
  mistral5LargeFam: st.familyOf("mistral-5-large"),
  glmHealthIgnored: (st.setFamily("glm-5.3-flash", ["low", "high", "max"]), st.THINKING.slice()),
  glmThinking: (st.setFamily("glm-5.3-flash"), st.THINKING.slice()),
}));""", fields=True)
        self.assertEqual(got["name"], "NemoChonk Nano 95B-A7B")
        self.assertEqual(got["shortName"], "NemoChonk Nano 95B")
        self.assertEqual(got["fam"], "nemochonk")
        self.assertEqual(got["thinking"], ["low", "high", "max"])
        self.assertFalse(any("GLM" in v for v in got["titles"].values()))
        self.assertEqual(got["kv"], {"cpu": 23040, "f16": 11520, "q8": 6120})
        self.assertTrue(got["onCpu"])
        self.assertFalse(got["onHip"])
        self.assertEqual(got["backCpu"], "CPU")
        self.assertEqual(got["backHip"], "HIP")
        self.assertEqual(got["selected"], "custom")
        self.assertEqual(got["options"], ["auto", "f16", "q8", "custom"])
        self.assertNotIn("GB", got["customContext"])
        self.assertNotIn("GB", got["liveCustom"])
        self.assertIsNone(got["liveTail"])
        self.assertIn("0.5 GB", got["measured"])
        self.assertIn("precision tail", got["hint"])
        self.assertIn("in RAM", got["slots"]["cpu"])
        self.assertIn("in VRAM", got["slots"]["gpu"])
        self.assertIn("NVIDIA and AMD", got["slots"]["mixed"])
        self.assertIsNone(got["slots"]["cpuWarning"])
        self.assertIn("MTP", got["slots"]["draft"])
        self.assertIn("each chat", got["slots"]["draft"])
        self.assertIn("every conversation", got["slots"]["gpu"])
        self.assertIn("preserved", got["slots"]["manual"])
        self.assertIsNone(got["slots"]["solo"])
        for want in ("--drafting auto", "--mmproj", "--parallel", "--reserve-gb", "--kv", "--prefill-chunk", "--cpu-threads"):
            self.assertIn(want, got["flags"])
        for forbid in ("--dspark", "--mmap-experts", "--tp"):
            self.assertNotIn(forbid, got["flags"])
        self.assertEqual(got["tierKeys"], ["ram_fetch", "disk", "promo"])
        self.assertEqual(got["tipCpu"], "")
        self.assertIn("PCIe", got["tipGpu"])
        self.assertEqual(got["cpuFacts"]["Engine"], "NemoChonk (maya-nemochonk)")
        self.assertIn("FP32", got["cpuFacts"]["KV cache"])
        self.assertTrue(got["cpuFacts"]["Speculation"].startswith("off"))
        self.assertIn("F16", got["hipFacts"]["KV cache"])
        self.assertEqual(got["hipFacts"]["Answers at once"], "4")
        self.assertIn("MTP", got["hipFacts"]["Speculation"])
        self.assertEqual(got["fourChats"]["gb"], 4 * 11520 * 65536 / 2**30)
        self.assertEqual(got["fourChats"]["delta"], 4 * 11520 * 32768 / 2**30)
        self.assertEqual(got["noHead"], 2 * 8 * 2560)
        self.assertEqual(got["autoLong"], 2 * 9 * (544 + 256))
        self.assertEqual(got["mistralFam"], "nemochonk")
        self.assertEqual(got["mistralThinking"], ["low", "high", "max"])
        self.assertEqual(got["mistralKey"], "sampling_nemochonk")
        self.assertEqual(got["mistralNoOffOverride"], ["low", "high", "max"])
        self.assertNotEqual(got["mistral50Fam"], "nemochonk")
        self.assertNotEqual(got["mistral5LargeFam"], "nemochonk")
        self.assertEqual(got["glmHealthIgnored"], ["none", "low", "high", "max"])
        self.assertEqual(got["glmThinking"], ["none", "low", "high", "max"])

    def test_chat_live_speed_helpers_and_sidebar_dedup(self):
        # Chat view live decode speed: liveSpeedText during streaming, finalSpeedText after completion, and
        # StatusCard plain-mode deduplication while the active chat is already showing the live rate.
        got = self.node("""
const cv = await import(web + "/chat-view.js");
const sb = await import(web + "/sidebar.js");
const live = {
  readingPct: cv.liveSpeedText({text: "", reasoning: ""}, {live: {state: "reading", prompt_read: 400, prompt_total: 1000}}, true),
  readingNoTotal: cv.liveSpeedText({text: "", reasoning: ""}, {live: {state: "reading", prompt_read: 0, prompt_total: 0}}, true),
  readingMissingTotal: cv.liveSpeedText({text: "", reasoning: ""}, {live: {state: "reading"}}, true),
  readingAfterText: cv.liveSpeedText({text: "hi", reasoning: ""}, {live: {state: "reading", prompt_read: 50, prompt_total: 100}}, true),
  readingAfterReasoning: cv.liveSpeedText({text: "", reasoning: "hmm"}, {live: {state: "reading", prompt_read: 50, prompt_total: 100}}, true),
  genSingle: cv.liveSpeedText({text: "hi"}, {live: {state: "generating", tok_s: 42.84, active: 1}}, true),
  genParallel: cv.liveSpeedText({text: "hi"}, {live: {state: "generating", tok_s: 61.5, active: 3}}, true),
  genZero: cv.liveSpeedText({text: "hi"}, {live: {state: "generating", tok_s: 0, active: 1}}, true),
  genMissing: cv.liveSpeedText({text: "hi"}, {live: {state: "generating", active: 1}}, true),
  notStreaming: cv.liveSpeedText({text: "hi"}, {live: {state: "generating", tok_s: 42.8, active: 1}}, false),
  idleStreaming: cv.liveSpeedText({text: ""}, {live: {state: "idle"}}, true),
  nullMetrics: cv.liveSpeedText({text: ""}, null, true),
};
const fin = {
  timings: cv.finalSpeedText({timings: {predicted_per_second: 42.84}}),
  metaFallback: cv.finalSpeedText({meta: "120 tokens · 31.4 tok/s · Read 40 new prompt tokens in 0.2 s"}),
  metaComma: cv.finalSpeedText({meta: "500 tokens · 1,234.5 tok/s"}),
  stoppedWithTimings: cv.finalSpeedText({timings: {predicted_per_second: 18.26}, stopped: true}),
  stoppedWithMeta: cv.finalSpeedText({meta: "80 tokens · 24.0 tok/s · Stopped", stopped: true}),
  stoppedNoTimings: cv.finalSpeedText({meta: "Stopped", stopped: true}),
  missingTimings: cv.finalSpeedText({meta: "120 tokens"}),
  zeroTimings: cv.finalSpeedText({timings: {predicted_per_second: 0}}),
  emptyObj: cv.finalSpeedText({}),
};
const findStatus = (node) => {
  if (!node || typeof node !== "object") return "";
  if (node.props && typeof node.props.class === "string" && node.props.class.startsWith("status status--")) {
    const ch = Array.isArray(node.props.children) ? node.props.children : [node.props.children];
    return ch.filter((x) => typeof x === "string").join("");
  }
  const ch = node.props && node.props.children;
  for (const c of Array.isArray(ch) ? ch : [ch]) {
    const r = findStatus(c);
    if (r) return r;
  }
  return "";
};
const c1 = {id: "c1", messages: []}, c2 = {id: "c2", messages: []};
st.S.conn = "ok";
st.S.health = {model: "glm-5.3-flash", max_context: 32768};
st.S.metrics = {live: {state: "generating", tok_s: 42.8, active: 1,
                       requests: [{id: "r1", state: "generating", tok_s: 42.8}]}};
const card = (view, current, busy) => {
  st.S.view = view; st.S.current = current; st.S.busy = busy;
  return findStatus(sb.StatusCard());
};
const side = {
  activeChatBusy: card("chat", c1, {chat: c1}),
  otherChatBusy: card("chat", c2, {chat: c1}),
  modelsBusy: card("models", c1, {chat: c1}),
  chatIdleExternal: card("chat", c1, null),
  monitorBusy: card("monitor", c1, null),
};
st.S.metrics = {live: {state: "reading", prompt_read: 50, prompt_total: 100,
                       requests: [{id: "r1", state: "reading", prompt_read: 50, prompt_total: 100}]}};
side.activeChatReading = card("chat", c1, {chat: c1});
side.modelsReading = card("models", c1, {chat: c1});
console.log(JSON.stringify({live, fin, side}));""")
        self.assertEqual(got["live"]["readingPct"], "Reading prompt · 40%")
        self.assertEqual(got["live"]["readingNoTotal"], "Reading prompt\u2026")
        self.assertEqual(got["live"]["readingMissingTotal"], "Reading prompt\u2026")
        self.assertEqual(got["live"]["readingAfterText"], "")
        self.assertEqual(got["live"]["readingAfterReasoning"], "")
        self.assertEqual(got["live"]["genSingle"], "42.8 tok/s")
        self.assertEqual(got["live"]["genParallel"], "61.5 tok/s · 3 at once")
        self.assertEqual(got["live"]["genZero"], "")
        self.assertEqual(got["live"]["genMissing"], "")
        self.assertEqual(got["live"]["notStreaming"], "")
        self.assertEqual(got["live"]["idleStreaming"], "")
        self.assertEqual(got["live"]["nullMetrics"], "")
        self.assertEqual(got["fin"]["timings"], "42.8 tok/s")
        self.assertEqual(got["fin"]["metaFallback"], "31.4 tok/s")
        self.assertEqual(got["fin"]["metaComma"], "1,234.5 tok/s")
        self.assertEqual(got["fin"]["stoppedWithTimings"], "18.3 tok/s · Stopped")
        self.assertEqual(got["fin"]["stoppedWithMeta"], "24.0 tok/s · Stopped")
        self.assertEqual(got["fin"]["stoppedNoTimings"], "Stopped")
        self.assertEqual(got["fin"]["missingTimings"], "")
        self.assertEqual(got["fin"]["zeroTimings"], "")
        self.assertEqual(got["fin"]["emptyObj"], "")
        self.assertEqual(got["side"]["activeChatBusy"], "Writing")
        self.assertEqual(got["side"]["otherChatBusy"], "Writing · 42.8 tok/s")
        self.assertEqual(got["side"]["modelsBusy"], "Writing · 42.8 tok/s")
        self.assertEqual(got["side"]["chatIdleExternal"], "Writing · 42.8 tok/s")
        self.assertEqual(got["side"]["monitorBusy"], "Writing")
        self.assertEqual(got["side"]["activeChatReading"], "Reading")
        self.assertEqual(got["side"]["modelsReading"], "Reading · 50%")

    def test_qwen38_custom_kvarn_ui_no_fp16_fallback_and_facts(self):
        """Models page shows exact KVarN+PT memory (never FP16 fallback) and About facts format kv_tail/iters/mib."""
        got = self.node("""
const md = await import(web + "/models.js");
const set = await import(web + "/settings.js");
const state = await import(web + "/state.js");
md.MS.data = {gpus: [{index: 0, name: "NVIDIA GeForce RTX 3090", vram_gb: 24}]};
const walk = (v, rows) => {
  if (!v || typeof v !== "object") return;
  if (Array.isArray(v)) { v.forEach((x) => walk(x, rows)); return; }
  const n = v.type && v.type.name;
  if (n === "Row") rows.push([v.props.label, v.props.flag || null, v.props.hint || ""]);
  if (n === "CtxSlider") rows.push(["slider", null, v.props.hint || ""]);
  if (n === "Seg") rows.push(["seg", v.props.label, v.props.options.map((o) => o.id).join()]);
  if (v.props) { walk(v.props.children, rows); walk(v.props.below, rows); }
};
const base = {
  family: "qwen", model: "cyber-frost-3.8-ps", file: "maya-cyber-frost.json", running: false, backend: "cuda",
  choices: {draft: ["mtp", "none"], images: false, kv: ["fp16", "int8", "k8v4", "q4_0", "custom"]},
  context_range: {min: 4096, max: 262144, tested: 262144},
  settings: {context: 65536, gpus: [0], env: {}, images: false, reserve_mib: null, draft: "mtp",
             expert_cache: null, prefill: null, kv: "custom", ram_gb: null},
};
const customKnown = {...base, qwen_kv_bytes: 9792, qwen_kv_ring_bytes: 9437184,
  qwen_kv_info: {kv: "kvarn6_v4", k_bits: 6, v_bits: 4, tail: 128, kvarn_iters: 16,
                 ring_cap: 384, ring_bytes: 9437184, bytes_per_token: 9792, total_bytes: 651165696}};
const customUnknown = {...base, qwen_kv_bytes: null, qwen_kv_ring_bytes: null, qwen_kv_info: null};
const rowsOf = (m) => { const r = []; md.fieldsOf(m, m.settings).forEach((t) => walk(t.rows, r)); return r; };
const row = (k) => (set.facts().find((r) => r[0] === k) || [k, null])[1];
state.S.metrics = {engine: {max_context: 65536, kv: "kvarn6_v4", kv_tail: 128, kv_kvarn_iters: 16, kv_mib: "525.0"}};
const fAsym = row("KV cache");
state.S.metrics = {engine: {max_context: 65536, kv: "int8", kv_tail: 128, kv_mib: "798.0"}};
const fStdPt = row("KV cache");
console.log(JSON.stringify({known: rowsOf(customKnown), unknown: rowsOf(customUnknown), fAsym, fStdPt}));""", fields=True)
        known_slider = next(h for k, _, h in got["known"] if k == "slider")
        known_kv_row = next(h for k, _, h in got["known"] if k == "KV cache")
        known_kv_seg = next(h for k, l, h in got["known"] if k == "seg" and l == "KV cache")
        unknown_slider = next(h for k, _, h in got["unknown"] if k == "slider")
        unknown_kv_row = next(h for k, _, h in got["unknown"] if k == "KV cache")
        self.assertIn("0.61 GB", known_slider)
        self.assertIn("9.0 MiB FP16 ring", known_slider)
        self.assertIn("kvarn6_v4", known_kv_row)
        self.assertIn("tail 128", known_kv_row)
        self.assertEqual(known_kv_seg, "fp16,int8,k8v4,q4_0,custom")
        self.assertNotIn("1.6 GB", unknown_slider)
        self.assertIn("preserved", unknown_kv_row)
        self.assertEqual(got["fAsym"], "KVarN K6/V4 (tail 128, 16 iters, 525.0 MiB), all in VRAM")
        self.assertEqual(got["fStdPt"], "8-bit (tail 128, 798.0 MiB), all in VRAM")


if __name__ == "__main__":
    unittest.main()
