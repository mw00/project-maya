"""serve/test_model_api.py - Maya's model API: /api/tags, /api/ps, /api/show, /api/chat, /api/generate, /api/pull,
/api/delete, the swap on request and keep_alive - against the mock engine, no GPU.

    python -m unittest serve.test_model_api -v
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import model_api, model_pull  # noqa: E402
from serve.server import Service  # noqa: E402
from serve.test_models import Served, glm_quant  # noqa: E402


class Pure(unittest.TestCase):
    def test_keep_alive(self):
        k = model_api.parse_keep_alive
        self.assertEqual((k(None), k(""), k(0), k(-1), k("-1"), k("0")), (None, None, 0.0, -1.0, -1.0, 0.0))
        self.assertEqual((k("5m"), k("1h30m"), k(30), k("90s"), k("-5m")), (300.0, 5400.0, 30.0, 90.0, -1.0))
        for bad in ("soon", "5x", True, [1]):
            with self.assertRaises(ValueError):
                k(bad)

    def test_requests_translate(self):
        o = model_api.chat_to_openai({"messages": [{"role": "user", "content": "hi", "images": ["QUJD"]}],
                                   "options": {"temperature": 0.2, "num_predict": 7, "stop": ["x"], "repeat_penalty": 1.1},
                                   "stream": False, "format": "json"})
        self.assertEqual((o["stream"], o["temperature"], o["max_tokens"], o["stop"], o["repetition_penalty"]),
                         (False, 0.2, 7, ["x"], 1.1))
        self.assertEqual(o["response_format"], {"type": "json_object"})
        self.assertEqual(o["messages"][0]["content"][1]["image_url"]["url"], "data:image/png;base64,QUJD")
        g = model_api.generate_to_openai({"prompt": "p", "system": "s"})
        self.assertEqual([m["role"] for m in g["messages"]], ["system", "user"])
        self.assertTrue(g["stream"])                      # (streamed unless told not to)

    def test_translator(self):
        t = model_api.Translator("m:latest", "chat")
        ch = lambda d, **k: {"choices": [{"delta": d, "finish_reason": k.get("fin")}], **k.get("x", {})}   # noqa: E731
        out = t.feed(ch({"content": "he"})) + t.feed(ch({"reasoning_content": "hm"})) + t.feed(None)
        self.assertEqual([o["message"].get("content") or o["message"].get("thinking") for o in out], ["he", "hm"])
        t.feed(ch({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{\"a\":"}}]}))
        t.feed(ch({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}, fin="tool_calls",
                  x={"usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
        calls = t.finish_calls()[0]["message"]["tool_calls"]
        self.assertEqual(calls, [{"function": {"name": "f", "arguments": {"a": 1}}}])
        d = t.done()
        self.assertEqual((d["done"], d["prompt_eval_count"], d["eval_count"]), (True, 3, 2))

    def test_names(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p = glm_quant(d, "Maya-L")
            self.assertEqual(model_api.public_name(p), p.stem)
            for n in (p.stem, p.stem + ":latest", p.name, p.stem.removeprefix("maya-")):
                self.assertEqual(model_api.find_config(d, n), p, n)
            for n in ("", None, "../x", "nope", "maya-"):
                self.assertIsNone(model_api.find_config(d, n), n)


class Api(Served):
    def setUp(self):
        super().setUp()
        self.svc.model_management = True
        self.run_name = model_api.public_name(self.cfg)

    def raw(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                return resp.status, resp.read().decode(), resp.headers
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode(), e.headers

    def test_tags_ps_show(self):
        s, b = self.req("GET", "/api/tags")
        names = {m["name"] for m in b["models"]}
        self.assertEqual((s, names), (200, {self.run_name + ":latest", model_api.public_name(self.other) + ":latest"}))
        s, b = self.req("GET", "/api/ps")
        self.assertEqual([m["name"] for m in b["models"]], [self.run_name + ":latest"])
        s, b = self.req("POST", "/api/show", {"model": self.run_name, "verbose": True})
        self.assertEqual((s, b["maya"]["file"]), (200, self.cfg.name))
        self.assertIn("delete_plan", b["maya"])
        self.assertEqual(self.req("POST", "/api/show", {"model": "nope"})[0], 404)

    def test_chat_and_generate(self):
        s, b = self.req("POST", "/api/chat", {"model": self.run_name, "stream": False,
                                              "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual((s, b["done"], b["message"]["role"]), (200, True, "assistant"))
        self.assertIn("hello", b["message"]["content"])
        s, body, h = self.raw("POST", "/api/chat", {"model": self.run_name + ":latest",
                                                    "messages": [{"role": "user", "content": "hi"}]})
        lines = [json.loads(x) for x in body.splitlines()]
        self.assertTrue(lines[-1]["done"])
        self.assertIn("hello", "".join(x["message"]["content"] for x in lines[:-1]))
        self.assertTrue(h["Content-Type"].startswith("application/x-ndjson"))
        s, b = self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False})
        self.assertEqual((s, b["done"]), (200, True))
        self.assertIn("hello", b["response"])
        self.assertEqual(self.req("POST", "/api/chat", {"model": "nope", "messages": [{"role": "user", "content": "x"}]})[0], 404)

    def test_messages_of_the_wrong_shape_are_a_400(self):
        """A `messages` list with an item that is no object (or no list at all): a 400 in plain words on the OpenAI
        path, the Anthropic one, the Responses one and Maya's model API - no AttributeError, no dropped connection."""
        import contextlib
        import io
        good = {"role": "user", "content": "hi"}
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            for path, key in (("/v1/chat/completions", "messages"), ("/v1/messages", "messages"),
                              ("/v1/responses", "input"), ("/api/chat", "messages")):
                for bad, word in (([good, 7], f"`{key}[1]` must be an object"), (["hi"], f"`{key}[0]` must be an object"),
                                  ([None], "not null"), ({"role": "user"}, f"`{key}` must be a list")):
                    body = {"model": self.run_name, "max_tokens": 8, "stream": False, key: bad}
                    s, text, _ = self.raw("POST", path, body)
                    self.assertEqual(s, 400, (path, bad, text))
                    e = json.loads(text)["error"]
                    msg = e if isinstance(e, str) else e["message"]
                    self.assertIn(word, msg, (path, bad))
                    self.assertNotIn("AttributeError", msg)
        self.assertNotIn("Traceback", err.getvalue())
        s, b = self.req("POST", "/api/chat", {"model": self.run_name, "stream": False, "messages": [good]})
        self.assertEqual((s, b["done"]), (200, True))   # (the server answers on)

    def test_think_false_turns_thinking_off(self):
        """"think": false reaches the template as enable_thinking False, also over the web app's shared thinking level;
        true or no "think" leave thinking on (v1.1.56 dropped the false: thinking stayed on)."""
        seen, real = [], Service.prepare

        def spy(svc, messages, tools, kw, *a, **k):
            r = real(svc, messages, tools, dict(kw), *a, **k)
            seen.append((kw.get("enable_thinking"), r[1]))
            return r
        bodies = (("/api/chat", {"messages": [{"role": "user", "content": "hi"}]}), ("/api/generate", {"prompt": "hi"}))
        with mock.patch.object(Service, "prepare", spy):
            for shared in ({}, {"reasoning_effort": "high"}):
                self.svc.shared = shared
                for path, body in bodies:
                    for think in (False, True, None):
                        b = {"model": self.run_name, "stream": False, **body}
                        if think is not None:
                            b["think"] = think
                        self.assertEqual(self.req("POST", path, b)[0], 200, (path, think, shared))
        self.assertEqual(seen, [(False, False), (None, True), (None, True)] * 4)

    def test_keep_alive(self):
        self.svc.idle_unload_s = 600.0
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False, "keep_alive": "5m"})
        self.assertEqual(self.svc.idle_limit(), 300.0)
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False, "keep_alive": -1})
        self.assertEqual(self.svc.idle_limit(), 0.0)           # (for ever: never unloaded)
        self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "hi", "stream": False})
        self.assertEqual(self.svc.idle_limit(), 600.0)         # (none given: the config's own)
        s, b = self.req("POST", "/api/generate", {"model": self.run_name, "prompt": "x", "keep_alive": "soon"})
        self.assertEqual(s, 400)
        with mock.patch.object(Service, "unload", return_value="unloaded") as un:
            s, b = self.req("POST", "/api/generate", {"model": self.run_name, "keep_alive": 0})
            self.assertEqual((s, b["done_reason"]), (200, "unload"))
            un.assert_called_once()

    def test_swap_on_request(self):
        other = model_api.public_name(self.other)
        msg = [{"role": "user", "content": "hi"}]
        s, b = self.req("POST", "/api/chat", {"model": other, "messages": msg})
        self.assertEqual(s, 409)                                 # (not started by maya.sh: cannot switch itself)
        os.environ["MAYA_RESTART_ON_UPDATE"] = "1"
        with mock.patch.object(Service, "_restart_into") as restart:
            s, body, h = self.raw("POST", "/api/chat", {"model": other, "messages": msg})
            self.assertEqual((s, h["Retry-After"]), (503, "30"))
            self.assertIn("loading", json.loads(body))
            restart.assert_called_once()
            s, body, _ = self.raw("POST", "/models/load", {"model": other})   # (llama.cpp's load names it too)
        self.assertEqual(s, 503)

    def test_delete_keeps_what_another_model_runs_from(self):
        l = glm_quant(self.d, "Maya-L")
        m = glm_quant(self.d, "Maya-L2", folder=l.parent / "GLM-5.3-Flash" / "Maya-L", pack_name="pack2")
        folder = self.d / "GLM-5.3-Flash" / "Maya-L"
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(m)})
        self.assertEqual(s, 200)
        self.assertFalse(m.exists())
        self.assertTrue((folder / "pack" / "index.txt").exists())            # the other model's pack stays
        self.assertTrue((folder / "vision" / "mmproj.gguf").exists())        # a file both run from stays
        self.assertTrue(l.exists())
        # not the running model; not a name that is not here
        self.assertEqual(self.req("DELETE", "/api/delete", {"model": self.run_name})[0], 409)
        self.assertTrue(self.cfg.exists())
        self.assertEqual(self.req("DELETE", "/api/delete", {"model": "nope"})[0], 404)

    def test_delete_with_files_linked_from_another_model(self):
        """The Engram tables are hard linked (or symlinked) between model folders: a hard link frees nothing and the
        other folder keeps its data; a symlink into this folder keeps the file it points at."""
        l = glm_quant(self.d, "Maya-L")
        m = glm_quant(self.d, "Maya-L2")
        lf, mf = self.d / "GLM-5.3-Flash" / "Maya-L", self.d / "GLM-5.3-Flash" / "Maya-L2"
        shard = lf / "GLM-5.3-Flash-Maya-L-00001-of-00003.gguf"
        try:
            os.link(shard, mf / "tables-hard.bin")
            os.symlink(lf / "GLM-5.3-Flash-Maya-L-00002-of-00003.gguf", mf / "tables-sym.bin")
        except (OSError, NotImplementedError):
            self.skipTest("this file system cannot link")
        from serve import models as M
        plan = M.delete_plan(self.d, l)
        total = sum(f.stat().st_size for f in lf.rglob("*") if f.is_file())
        self.assertTrue(plan["ok"])
        self.assertIn(total - 1000, [plan["bytes"], sum(i["bytes"] for i in plan["items"])])   # (the hard link not counted)
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(l)})
        self.assertEqual(s, 200)
        self.assertEqual((mf / "tables-hard.bin").read_bytes(), b"g" * 1000)                 # the link's data is intact
        self.assertEqual((mf / "tables-sym.bin").read_bytes(), b"g" * 1000)                  # the symlink still reads
        self.assertTrue((lf / "GLM-5.3-Flash-Maya-L-00002-of-00003.gguf").exists())          # what it points at stayed
        self.assertTrue(m.exists())

    def test_api_key(self):
        self.svc.api_key = "k"
        for method, path in (("GET", "/api/tags"), ("POST", "/api/pull"), ("DELETE", "/api/delete"),
                             ("POST", "/api/chat")):
            self.assertEqual(self.raw(method, path, {} if method != "GET" else None)[0], 401, path)
        self.assertEqual(self.raw("GET", "/api/tags", None, {"Authorization": "Bearer k"})[0], 200)

    def test_off_when_model_management_is_off(self):
        self.svc.model_management = False
        self.assertEqual(self.raw("GET", "/api/tags")[0], 404)


class Pull(Api):
    SCRIPT = ("import sys,time\n"
              "for i in (1,2,3):\n"
              "    sys.stdout.write('\\r  %d.0 / 3.0 GB (%d%%) · 10 MB/s · 4 files at once   ' % (i, i*33)); "
              "sys.stdout.flush(); time.sleep(0.1)\n"
              "print('\\n  done {model}')\n")

    def hook(self, script=None, code=0):
        script = (script or self.SCRIPT) + (f"sys.exit({code})\n" if code else "")
        os.environ["MAYA_PULL_COMMAND"] = json.dumps([sys.executable, "-c", script])
        self.addCleanup(os.environ.pop, "MAYA_PULL_COMMAND", None)

    def test_catalog_and_pull_stream(self):
        s, b = self.req("GET", "/api/catalog")
        ids = {m["id"] for m in b["models"]}
        self.assertTrue({"glm-maya-s", "deepseek-maya-xs", "minimax-maya-s", "cyber-frost"} <= ids)
        self.hook()
        s, body, _ = self.raw("POST", "/api/pull", {"model": "glm-maya-s"})
        ev = [json.loads(x) for x in body.splitlines()]
        self.assertEqual(ev[-1], {"status": "success"})
        down = [e for e in ev if e.get("total")]
        self.assertTrue(down and down[-1]["total"] == 3 * 10 ** 9)
        self.assertEqual(self.req("GET", "/api/pull/status")[1]["pull"]["state"], "success")

    def test_pull_not_in_catalog_and_failure(self):
        self.assertEqual(self.req("POST", "/api/pull", {"model": "llama3"})[0], 400)
        self.hook("import sys\nprint('the disk is full')\n", code=3)
        s, body, _ = self.raw("POST", "/api/pull", {"model": "glm-maya-s", "stream": False})
        self.assertEqual(s, 500)
        self.assertIn("disk is full", body)

    def test_one_download_at_a_time_and_cancel(self):
        self.hook("import time\ntime.sleep(30)\n")
        first = self.svc.pull_slot().start("glm-maya-s", None)
        s, b = self.req("POST", "/api/pull", {"model": "deepseek-maya-xs", "stream": False})
        self.assertEqual(s, 409)
        s, b = self.req("DELETE", "/api/delete", {"model": model_api.public_name(self.other)})
        self.assertEqual(s, 409)                                  # (no deleting while a download runs)
        self.assertEqual(self.req("POST", "/api/pull/cancel", {})[1], {"cancelled": True})
        first.proc.wait(10)
        self.assertEqual(first.snapshot()["state"], "cancelled")

    def test_progress_line(self):
        m = model_pull.PROGRESS.search("  12.3 / 96.5 GB (13%) · 40 MB/s · 4 files at once")
        self.assertEqual((m.group(1), m.group(2), m.group(3), m.group(4)), ("12.3", "96.5", "13", "40"))
        cmd = model_pull.setup_command("glm-maya-s", {"installer": {"models_dir": "/m"}, "backend": "hip"})
        self.assertIn("--download-model", cmd)
        self.assertEqual(cmd[cmd.index("--models-dir") + 1], "/m")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "hip")


class OtherQuantsTest(unittest.TestCase):
    """The Models page's "Other quants": the other files the setup offers, each through the setup's own flags."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)

    def cat(self, backend="cuda", ccs=(86,)):
        return model_pull.catalog(self.root, {}, {"backend": backend}, list(ccs), other_sizes={})

    def test_the_setup_lists_match(self):
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        ds4 = {k for k, _ in model_pull.DS4_OTHER}
        self.assertEqual(ds4, set(maya.DS4_QUANTS) - set(maya.DS4_MAYA) - set(maya.DS4_RETIRED))
        self.assertEqual({k for k, _ in model_pull.DS4_MANUAL}, set(maya.DS4_RETIRED))
        self.assertEqual(set(model_pull.GLM_EXL3), {k for k in maya.MODELS if maya.is_exl3(k)} - set(maya.MODELS_BY_HAND))
        self.assertIn("exl3", maya.MM3_QUANTS)
        self.assertEqual(set(model_pull.GATED), set())

    def test_groups_names_and_notes(self):
        c = {m["id"]: m for m in self.cat()}
        self.assertEqual(c["glm-maya-s"]["group"], "maya")
        self.assertEqual(c["deepseek-1214-exl3-2.9bpw"]["group"], "other")
        self.assertEqual(c["deepseek-1214-exl3-2.9bpw"]["name"], "DeepSeek V4.1 1214 · EXL3 2.9 bpw")
        self.assertEqual(c["deepseek-1214-exl3-2.9bpw"]["by"], "LibertAIDAI")
        self.assertEqual(c["deepseek-1214-exl3-2.9bpw"]["section"], model_pull.DS4_1214_SECTION)
        self.assertEqual(c["deepseek-1214-exl3-3.5bpw"]["group"], "other")
        self.assertEqual(c["deepseek-1214-exl3-3.5bpw"]["name"], "DeepSeek V4.1 1214 · EXL3 3.5 bpw")
        self.assertEqual(c["deepseek-1214-exl3-3.5bpw"]["by"], "LibertAIDAI")
        self.assertEqual(c["deepseek-1214-exl3-3.5bpw"]["section"], model_pull.DS4_1214_SECTION)
        self.assertIn("deepseek-maya-s", c)
        self.assertIn("deepseek-maya-xs", c)
        self.assertIn("deepseek-exl3-2.25", c)
        self.assertIn("deepseek-1214-maya-xs", c)
        self.assertIn("deepseek-1214-maya-s", c)
        self.assertIn("deepseek-1214-maya-m", c)
        self.assertIn("deepseek-1214-ud-q8_k_xl", c)
        for hidden in ("deepseek-exl3", "deepseek-exl3-3.5",
                       "deepseek-gguf-q8", "deepseek-gguf-q4", "deepseek-gguf-iq1_s", "deepseek-gguf-iq1_m",
                       "deepseek-gguf-iq2_xxs", "deepseek-gguf-q2_k_xl", "deepseek-gguf-iq3_xxs",
                       "deepseek-gguf-iq3_s", "deepseek-gguf-q3_k_xl",
                       "deepseek-abliterated-128g", "deepseek-abliterated-256g",
                       "deepseek-1214-ud-iq1_s", "deepseek-1214-ud-iq1_m",
                       "deepseek-1214-ud-iq2_xxs", "deepseek-1214-ud-q2_k_xl",
                       "deepseek-1214-ud-iq3_xxs", "deepseek-1214-ud-iq3_s", "deepseek-1214-ud-q3_k_xl"):
            self.assertNotIn(hidden, c)
        self.assertNotIn("glm-exl3-sc_4.10bpw", c)
        self.assertEqual(c["minimax-exl3"]["name"], "MiniMax M3.1 · EXL3 3.5 bpw")
        self.assertEqual(c["glm-exl3-3.05bpw"]["name"], "GLM-5.3-Flash · EXL3 3.05 bpw")
        self.assertEqual(c["deepseek-1214-exl3-2.9bpw"]["note"], "")
        self.assertEqual(c["glm-exl3-4.05bpw"]["note"], "")         # (the EXL3 quants: no longer experimental)
        ids = [m["id"] for m in self.cat()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_backends(self):
        old = {m["id"] for m in self.cat(ccs=(61,))}             # (Pascal only: no EXL3, no DeepSeek GGUFs)
        self.assertNotIn("deepseek-1214-exl3-2.9bpw", old)
        self.assertNotIn("deepseek-1214-exl3-3.5bpw", old)
        self.assertNotIn("minimax-exl3", old)
        self.assertNotIn("deepseek-1214-maya-m", old)
        self.assertNotIn("deepseek-1214-ud-q8_k_xl", old)
        self.assertIn("glm-exl3-3.05bpw", old)
        self.assertIn("deepseek-1214-exl3-2.9bpw", {m["id"] for m in self.cat(ccs=())})   # (no GPU readable: the setup's check says)
        amd = {m["id"]: m for m in self.cat("hip", ())}
        self.assertIn("deepseek-1214-maya-m", amd)
        self.assertEqual(amd["deepseek-1214-exl3-2.9bpw"]["note"], "")
        self.assertEqual(amd["minimax-exl3"]["note"], "")
        intel = {m["id"] for m in self.cat("intel", ())}
        self.assertNotIn("deepseek-1214-maya-m", intel)
        self.assertNotIn("deepseek-1214-exl3-2.9bpw", intel)
        self.assertEqual({m["group"] for m in self.cat("metal", ())}, {"maya"})

    def test_installed(self):
        (self.root / "maya-deepseek-1214-exl3-3.5bpw.json").write_text(json.dumps(
            {"exe": "x", "args": ["--pack", "p"], "installer": {"family": "deepseek", "ds4_quant": "1214-exl3-3.5"}}))
        c = {m["id"]: m for m in self.cat()}
        self.assertTrue(c["deepseek-1214-exl3-3.5bpw"]["installed"])
        self.assertFalse(c["deepseek-1214-exl3-2.9bpw"]["installed"])

    def test_setup_commands(self):
        def which(ident, backend="cuda"):
            cmd = model_pull.setup_command(ident, {"installer": {"models_dir": "/m"}, "backend": backend})
            return cmd[cmd.index("--model"):cmd.index("--download-model")], cmd
        self.assertEqual(which("deepseek-1214-exl3-2.9bpw")[0], ["--model", "deepseek-1214-exl3-2.9bpw"])
        self.assertEqual(which("deepseek-1214-exl3-3.5bpw")[0], ["--model", "deepseek-1214-exl3-3.5bpw"])
        self.assertEqual(which("deepseek-exl3")[0], ["--model", "DeepSeek-V4.1-Flash-1017", "--ds4-quant", "exl3"])
        self.assertEqual(which("deepseek-exl3-3.5")[0], ["--model", "DeepSeek-V4.1-Flash-1017", "--ds4-quant", "exl3-3.5"])
        self.assertEqual(which("deepseek-1214-ud-iq3_s")[0], ["--model", "deepseek-1214-ud-iq3_s"])
        self.assertEqual(which("deepseek-gguf-iq3_s")[0], ["--model", "DeepSeek-V4.1-Flash-1017", "--ds4-quant", "gguf-iq3_s"])
        self.assertEqual(which("deepseek-abliterated-256g")[0],
                         ["--model", "DeepSeek-V4.1-Flash-1017", "--ds4-quant", "abliterated-256g"])
        self.assertEqual(which("minimax-exl3")[0], ["--model", "MiniMax-M3.1-Flash", "--mm3-quant", "exl3"])
        self.assertEqual(which("glm-exl3-4.05bpw")[0], ["--model", "EXL3-4.05bpw"])
        self.assertEqual(which("glm-maya-s")[0], ["--model", "glm-maya-s"])
        _, cmd = which("deepseek-1214-exl3-2.9bpw", "hip")
        self.assertEqual(cmd[cmd.index("--backend") + 1], "hip")
        self.assertEqual(cmd[cmd.index("--models-dir") + 1], "/m")

    def test_the_setup_takes_the_commands(self):
        """maya.py's own argument check takes each command's --model / --ds4-quant / --mm3-quant."""
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        for ident, fam, key, _ in (*model_pull.OTHER, *model_pull.MANUAL_OTHER):
            cmd = model_pull.setup_command(ident, None)
            a = argparse.Namespace(model=cmd[cmd.index("--model") + 1], ds4_quant=None, mm3_quant=None)
            if "--ds4-quant" in cmd:
                a.ds4_quant = cmd[cmd.index("--ds4-quant") + 1]
                self.assertIn(a.ds4_quant, maya.DS4_QUANTS)
            if "--mm3-quant" in cmd:
                a.mm3_quant = cmd[cmd.index("--mm3-quant") + 1]
                self.assertIn(a.mm3_quant, maya.MM3_QUANTS)
            self.assertIsNone(maya.model_option(a), ident)

    def test_hy4_only_its_published_sizes_on_nvidia(self):
        """Hy4-Flash: a size is listed once its files are uploaded (the setup's data), on NVIDIA from V100 on,
        AMD HIP and Intel Arc - not on a Mac; pulled by its setup id."""
        hy4 = lambda rows: {m["id"]: m for m in rows if m["family"] == "hy4"}   # noqa: E731
        with mock.patch.object(model_pull, "_hy4_downloads", return_value={}):
            self.assertEqual(hy4(self.cat()), {})                              # (nothing uploaded: nothing offered)
            with self.assertRaises(ValueError):
                model_pull.Puller(self.root, lambda i, c: []).start("hy4-flash-maya-xs", None)
        up = {"maya-xs": {"download_gb": 78.44, "memory_gb": 84, "files": {"a.gguf": 1}, "sha256": {"a.gguf": "0" * 64},
                          "repo": "peasantsmith/Hy4-Flash-Maya-GGUF", "revision": "abc"}}
        with mock.patch.object(model_pull, "_hy4_downloads", return_value=up):
            got = hy4(self.cat())
            self.assertEqual(list(got), ["hy4-flash-maya-xs"])                 # (S, M, L: not uploaded)
            self.assertEqual(got["hy4-flash-maya-xs"], {
                "id": "hy4-flash-maya-xs", "family": "hy4", "name": "Hy4-Flash · Maya-XS", "group": "maya", "by": "Maya",
                "note": "reads pictures", "installed": False, "size_gb": 78.4})
            self.assertIn("hy4-flash-maya-xs", hy4(self.cat(ccs=(70,))))
            self.assertIn("hy4-flash-maya-xs", hy4(self.cat(ccs=())))          # (no GPU readable: the setup's check says)
            self.assertEqual(hy4(self.cat(ccs=(61,))), {})                     # (Pascal: before maya-hy4's kernels)
            self.assertIn("hy4-flash-maya-xs", hy4(self.cat("hip", ())))
            intel_hy4 = hy4(self.cat("intel", ()))
            self.assertIn("hy4-flash-maya-xs", intel_hy4)
            self.assertIn("text only", intel_hy4["hy4-flash-maya-xs"]["note"])
            self.assertEqual(hy4(self.cat("metal", ())), {})
            (self.root / "maya-hy4-flash-maya-xs.json").write_text(json.dumps(
                {"exe": "maya-hy4", "args": ["--pack", "p"], "installer": {"family": "hy4", "hy4_quant": "maya-xs"}}))
            self.assertTrue(hy4(self.cat())["hy4-flash-maya-xs"]["installed"])
        cmd = model_pull.setup_command("hy4-flash-maya-xs", {"installer": {"models_dir": "/m"}})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", "hy4-flash-maya-xs"])

    def test_hy4_downloads_read_from_the_setup(self):
        """_hy4_downloads: maya.py's own table - the published sizes only; a setup without it offers none."""
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        entry = {"download_gb": 78.4, "memory_gb": 84, "files": {}, "sha256": {}, "repo": "r", "revision": "c"}
        with mock.patch.object(maya, "HY4_QUANTS", {"maya-xs": "Hy4-Flash-Maya-XS", "maya-s": "Hy4-Flash-Maya-S"},
                               create=True), \
                mock.patch.object(maya, "hy4_published", lambda k: k == "maya-xs", create=True), \
                mock.patch.object(maya, "hy4_entry", lambda k: dict(entry, key=k), create=True):
            self.assertEqual(model_pull._hy4_downloads(), {"maya-xs": dict(entry, key="maya-xs")})
        with mock.patch.object(maya, "HY4_QUANTS", {"maya-xs": "x"}, create=True), \
                mock.patch.object(maya, "hy4_published", mock.Mock(side_effect=SystemExit(1)), create=True):
            self.assertEqual(model_pull._hy4_downloads(), {})

    def test_pull_takes_an_other_id(self):
        slot = model_pull.Puller(self.root, lambda ident, cfg: [sys.executable, "-c", "print('ok')"])
        p = slot.start("deepseek-exl3", {"backend": "cuda"})
        p.proc.wait(10)
        # Hidden 1017 & low-bit 1214 GGUFs stay out of /api/catalog, but /api/pull accepts exact manual ids on supported backends.
        with mock.patch.object(model_pull, "_nvidia_ccs", return_value=[86]):
            for ident in ("deepseek-gguf-q4", "deepseek-gguf-q8", "deepseek-gguf-iq1_m",
                          "deepseek-abliterated-128g", "deepseek-abliterated-256g",
                          "deepseek-1214-ud-iq1_s", "deepseek-1214-ud-iq1_m",
                          "deepseek-1214-ud-iq2_xxs", "deepseek-1214-ud-q2_k_xl",
                          "deepseek-1214-ud-iq3_xxs", "deepseek-1214-ud-iq3_s", "deepseek-1214-ud-q3_k_xl"):
                p = slot.start(ident, {"backend": "cuda"})
                p.proc.wait(10)
                t0 = time.monotonic()
                while p.active() and time.monotonic() - t0 < 5.0:
                    time.sleep(0.02)
                self.assertEqual(p.snapshot()["state"], "success", ident)
        with self.assertRaises(ValueError):
            model_pull.Puller(self.root, lambda i, c: []).start("deepseek-gguf-q8", {"backend": "metal"})
        with self.assertRaises(ValueError):
            model_pull.Puller(self.root, lambda i, c: []).start("deepseek-1214-ud-iq1_s", {"backend": "intel"})
        with self.assertRaises(ValueError):
            model_pull.Puller(self.root, lambda i, c: []).start("deepseek-gguf-nope", None)

    def test_inkling_2_mini_note(self):
        """Inkling-2-Mini (maya-ik2): Maya's Maya-L among Maya's, unsloth's UD-Q4_K_XL (the setup's file before
        v1.1.82) under "Other quants" by unsloth; offered on NVIDIA V100 / RTX 20 on (Linux or Windows), AMD HIP on
        Linux, and Intel Arc (not AMD on Windows or a Mac); its setup id on the command line; the size the setup's
        manifest says."""
        mine, old = "inkling-2-mini-maya-l", "inkling-2-mini-ud-q4_k_xl"
        with mock.patch.object(model_pull.sys, "platform", "linux"):
            c = {m["id"]: m for m in self.cat()}
            self.assertNotIn("inkling-2-mini", c)                              # (the model's id: no row of its own)
            ik = c[mine]
            self.assertEqual((ik["family"], ik["group"], ik["by"]), ("ik2", "maya", "Maya"))
            self.assertEqual(ik["name"], "Inkling 2 Mini · Maya-L")
            ik = c[old]
            self.assertEqual((ik["family"], ik["group"], ik["by"]), ("ik2", "other", "unsloth"))
            self.assertEqual(ik["name"], "Inkling 2 Mini · unsloth UD-Q4_K_XL")
            hip_ids = {m["id"] for m in self.cat("hip", ())}
            intel_rows = {m["id"]: m for m in self.cat("intel", ())}
            for ident in (mine, old):
                self.assertIn("reads pictures", c[ident]["note"])
                self.assertIn("an NVIDIA GPU of 8 GB or more", c[ident]["note"])
                self.assertNotIn(ident, {m["id"] for m in self.cat(ccs=(61,))})   # (Pascal: IK2_MIN_CC)
                self.assertIn(ident, {m["id"] for m in self.cat(ccs=(70,))})      # (a V100: Volta on)
                self.assertIn(ident, {m["id"] for m in self.cat(ccs=(70, 89))})
                self.assertIn(ident, {m["id"] for m in self.cat(ccs=())})       # (not read: the setup says)
                self.assertIn(ident, hip_ids)                                   # (Linux AMD HIP: supported)
                self.assertIn(ident, intel_rows)
                self.assertIn("text only", intel_rows[ident]["note"])
                self.assertNotIn(ident, {m["id"] for m in self.cat("metal", ())})
            self.assertIn("glm-maya-xs", intel_rows)
            self.assertNotIn("glm-maya-s", intel_rows)
            self.assertNotIn("cyber-frost", intel_rows)
        with mock.patch.object(model_pull.sys, "platform", "win32"):   # (Windows + NVIDIA: as on Linux; HIP: Linux only)
            self.assertTrue({mine, old} <= {m["id"] for m in self.cat()})
            self.assertFalse({mine, old} & {m["id"] for m in self.cat("hip", ())})
        with mock.patch.object(model_pull.sys, "platform", "darwin"):
            self.assertFalse({mine, old} & {m["id"] for m in self.cat()})
        for ident in (mine, old):
            cmd = model_pull.setup_command(ident, {"installer": {"models_dir": "/m"}})
            self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", ident])
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        self.assertEqual(model_pull.IK2_MIN_CC, maya.IK2_MIN_CC)
        model_pull._other_gb.clear()
        try:
            sizes = model_pull._other_sizes()
            self.assertAlmostEqual(sizes[mine], 18.7, places=1)                 # (the GGUF + mmproj + drafter)
            self.assertAlmostEqual(sizes[old], 18.7, places=1)
        finally:
            model_pull._other_gb.clear()

    def test_inkling_2_mini_installed(self):
        """An install of unsloth's file shows as installed on its own row (not Maya's); one of Maya's on Maya's."""
        with tempfile.TemporaryDirectory() as t, mock.patch.object(model_pull.sys, "platform", "linux"):
            root = Path(t)
            cfg = {"exe": "/b/maya-ik2", "args": [], "installer": {"family": "ik2", "ik2_quant": "ud-q4_k_xl"}}
            (root / "maya-inkling-2-mini.json").write_text(json.dumps(cfg), encoding="utf-8")
            c = {m["id"]: m for m in model_pull.catalog(root, glm_sizes={}, ccs=(80,), other_sizes={})}
            self.assertEqual((c["inkling-2-mini-ud-q4_k_xl"]["installed"], c["inkling-2-mini-maya-l"]["installed"]),
                             (True, False))
            cfg["installer"]["ik2_quant"] = "maya-l"
            (root / "maya-inkling-2-mini.json").write_text(json.dumps(cfg), encoding="utf-8")
            c = {m["id"]: m for m in model_pull.catalog(root, glm_sizes={}, ccs=(80,), other_sizes={})}
            self.assertEqual((c["inkling-2-mini-ud-q4_k_xl"]["installed"], c["inkling-2-mini-maya-l"]["installed"]),
                             (False, True))

    def test_qwen_unsloth_ud_iq2_xs(self):
        """unsloth's Qwen3.8-Flash-Next GGUFs: UD-IQ2_XS only, under "Other quants" by unsloth (CYBER-FROST stays
        Maya's row); offered from V100 on and on AMD as the setup's check_pc; its setup id on the command line; the
        size the setup's list says (its files and the vision tower); installed by its own config."""
        c = {m["id"]: m for m in self.cat()}
        ud = c["qwen-ud-iq2_xs"]
        self.assertEqual((ud["family"], ud["group"], ud["by"], ud["note"]), ("qwen", "other", "unsloth", ""))
        self.assertEqual(ud["name"], "Qwen-3.8-Flash-Next · unsloth UD-IQ2_XS")
        self.assertEqual(c["cyber-frost"]["group"], "maya")
        self.assertEqual(sorted(i for i, m in c.items() if m["family"] == "qwen"), ["cyber-frost", "qwen-ud-iq2_xs"])
        self.assertNotIn("qwen-ud-iq2_xs", {m["id"] for m in self.cat(ccs=(61,))})   # (Pascal: QWEN_MIN_CC)
        self.assertIn("qwen-ud-iq2_xs", {m["id"] for m in self.cat(ccs=(70,))})
        self.assertIn("qwen-ud-iq2_xs", {m["id"] for m in self.cat("hip", ())})
        self.assertNotIn("qwen-ud-iq2_xs", {m["id"] for m in self.cat("metal", ())})
        cmd = model_pull.setup_command("qwen-ud-iq2_xs", {"installer": {"models_dir": "/m"}})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", "qwen-ud-iq2_xs"])
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        self.assertEqual(model_pull.QWEN_MIN_CC, maya.QWEN_MIN_CC)
        model_pull._other_gb.clear()
        try:
            self.assertAlmostEqual(model_pull._other_sizes()["qwen-ud-iq2_xs"], 80.9, delta=0.1)   # (80.0 + the 0.9 GB mmproj)
        finally:
            model_pull._other_gb.clear()
        self.assertFalse(ud["installed"])
        (self.root / "maya-qwen-ud-iq2_xs.json").write_text(json.dumps(
            {"exe": "x", "args": ["--pack", "p", "--ple-gguf", "g"],
             "installer": {"family": "qwen", "quant": "Qwen3.8-Flash-Next-UD-IQ2_XS", "qwen_quant": "ud-iq2_xs"}}))
        c = {m["id"]: m for m in self.cat()}
        self.assertTrue(c["qwen-ud-iq2_xs"]["installed"])
        self.assertFalse(c["cyber-frost"]["installed"])


FLASH = "nemochonk-flash-exl3-3.0"


def flash_manifest(d: Path, **over) -> Path:
    """A fake Mistral 5 Flash manifest (tools/nemochonk/download-flash-exl3-3.0.json's shape) with tiny files."""
    man = {"repo": "Org/Flash-EXL3", "revision": "a" * 40, "folder": "Flash-EXL3", "format": "nemochonk-exl3",
           "files": {"params.json": [10, "1" * 64], "model-00001-of-00002.safetensors": [100, "2" * 64],
                     "model-00002-of-00002.safetensors": [100, "3" * 64]},
           "pack": {"name": "Flash-EXL3-3.0bpw", "dense": "exl3"},
           "mtp": {"base": {"repo": "ggml-org/X", "revision": "b" * 40, "file": "mtp-X-MXFP4.gguf", "bytes": 50,
                            "sha256": "4" * 64},
                   "experts": {"repo": "tf/X", "revision": "c" * 40, "file": "head-mtp.safetensors", "bytes": 20,
                               "sha256": "5" * 64},
                   "out": "mtp-X-TF-EXL3.gguf"},
           "needs": {"gpus": 2, "gpu_gb": 24}, "env": {"MAYA_NC_TP_MIXED": "1", "MAYA_NC_EXL3_WMMA": "16"},
           "contexts": [131072, 1048576], "default_context": 131072,
           "long_context": {"above": 131072, "args": ["--kv-streaming", "on", "--kv-resident", "32768"],
                            "env": {"MAYA_NC_KV_IDX_HOST": "1", "MAYA_NC_UMA_HEADROOM_GIB": "22"}}}
    man.update(over)
    p = d / "download-flash-exl3-3.0.json"
    p.write_text(json.dumps(man))
    return p


class NemoChonkFlash(unittest.TestCase):
    """Mistral 5 Flash (NemoChonk-Flash-422B-A24B-Preview, Mia-AiLab's EXL3 3.0 bpw + TensorFold's EXL3 drafter) on
    maya-nemochonk: its row on the Models page (only once its manifest pins every file), its names, and the setup's
    own steps - the download, the pack and the drafter made on the machine (skipped when current, by stat), the config
    with the manifest's engine settings - with a fake manifest and stubbed tools, no real files."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.addCleanup(shutil.rmtree, self.root, True)
        sys.path.insert(0, str(model_pull.ROOT))
        import maya
        self.maya = maya

    def cat(self, backend="hip", ccs=()):
        return {m["id"]: m for m in model_pull.catalog(self.root, {}, {"backend": backend}, list(ccs), other_sizes={})}

    def test_the_real_manifest_is_offered_only_when_pinned(self):
        """tools/nemochonk/download-flash-exl3-3.0.json: the recipe's engine settings, and offered exactly when no
        value is still TODO(pins)."""
        p = self.maya.NEMOCHONK_FLASH_MANIFESTS["flash-exl3-3.0"]
        self.assertEqual(self.maya.nemochonk_flash_published("flash-exl3-3.0"), "TODO(pins)" not in p.read_text())
        man = json.loads(p.read_text())
        self.assertEqual(man["repo"], "Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw")
        self.assertEqual(man["mtp"]["experts"]["repo"], "jayleaton/NemoChonk-Flash-422B-A24B-EXL3-TensorFold")
        self.assertEqual(man["env"]["MAYA_NC_DENSE_EXL3"], "1")
        self.assertEqual(len(man["env"]), 25)
        self.assertEqual(man["env"]["MAYA_NC_SETTLE_IDLE_MS"], "500")
        self.assertEqual((man["contexts"], man["default_context"], man["long_context"]["above"]),
                         ([131072, 1048576], 131072, 131072))
        self.assertEqual(man["long_context"]["args"], ["--kv-streaming", "on", "--kv-resident", "32768"])
        self.assertEqual(man["long_context"]["env"], {
            "MAYA_NC_UMA_HEADROOM_GIB": "22", "MAYA_NC_KV_RING_GROW": "32768,262144", "MAYA_NC_KV_IDX_HOST": "1",
            "MAYA_NC_KV_IDX_RESIDENT": "32768", "MAYA_Q4_SNAPSHOT_MIB": "1983"})
        self.assertEqual(sum(1 for n in man["files"] if n.endswith(".safetensors")), 36)

    def test_row_only_when_pinned(self):
        with mock.patch.object(model_pull.sys, "platform", "linux"), \
                mock.patch.object(model_pull, "_nemochonk_flash_downloads", return_value={}):
            self.assertNotIn(FLASH, self.cat())
            with self.assertRaises(ValueError):
                model_pull.Puller(self.root, lambda i, c: []).start(FLASH, {"backend": "hip"})
        mp = flash_manifest(self.root)
        with mock.patch.object(model_pull.sys, "platform", "linux"), \
                mock.patch.object(self.maya, "NEMOCHONK_FLASH_MANIFESTS", {"flash-exl3-3.0": mp}):
            row = self.cat()[FLASH]
            self.assertEqual((row["family"], row["group"], row["by"], row["section"]),
                             ("nemochonk", "other", "Mia-AiLab", model_pull.NEMOCHONK_FLASH_SECTION))
            self.assertEqual(row["name"], "Mistral 5 Flash · EXL3 3.0 bpw (Mia-AiLab) + EXL3 drafter (TensorFold)")
            self.assertAlmostEqual(row["size_gb"], 0.0, places=1)             # (280 bytes: the three downloads)
            self.assertIn("needs 2 GPUs of 24 GB or more and a helper", row["note"])
            self.assertIn("converts the download into Maya's pack", row["note"])
            self.assertFalse(row["installed"])
            self.assertIn(FLASH, self.cat("cuda", (86,)))
            self.assertIn(FLASH, self.cat("cuda", ()))                      # (no GPU readable: the setup says)
            for backend, ccs in (("cuda", (61,)), ("intel", ()), ("metal", ())):
                self.assertNotIn(FLASH, self.cat(backend, ccs), backend)
            (self.root / "maya-nemochonk-flash-exl3-3.0.json").write_text(json.dumps(
                {"exe": "/b/maya-nemochonk", "args": ["--model", "/m/p-00001-of-00003.gguf"],
                 "installer": {"family": "nemochonk", "nemochonk_quant": "flash-exl3-3.0"}}))
            self.assertTrue(self.cat()[FLASH]["installed"])
            slot = model_pull.Puller(self.root, lambda i, c: [sys.executable, "-c", "print('ok')"])
            slot.start(FLASH, {"backend": "hip"}).proc.wait(10)
        with mock.patch.object(model_pull.sys, "platform", "win32"), \
                mock.patch.object(self.maya, "NEMOCHONK_FLASH_MANIFESTS", {"flash-exl3-3.0": mp}):
            self.assertNotIn(FLASH, self.cat())                             # (Linux only)
        todo = flash_manifest(self.root, revision="TODO(pins)")
        with mock.patch.object(model_pull.sys, "platform", "linux"), \
                mock.patch.object(self.maya, "NEMOCHONK_FLASH_MANIFESTS", {"flash-exl3-3.0": todo}):
            self.assertNotIn(FLASH, self.cat())
        cmd = model_pull.setup_command(FLASH, {"installer": {"models_dir": "/m"}, "backend": "hip"})
        self.assertEqual(cmd[cmd.index("--model"):cmd.index("--download-model")], ["--model", FLASH])

    def test_names_resolve(self):
        Q = model_pull.Q
        for n in (FLASH, "mistral-5-flash", "nemochonk-flash", "NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw"):
            self.assertEqual(Q.resolve(n), ("nemochonk", "flash-exl3-3.0"), n)
        self.assertEqual(Q.resolve("mistral-5-nano"), ("nemochonk", "maya-l"))
        self.assertEqual(Q.config_stem("nemochonk", "flash-exl3-3.0"), "maya-nemochonk-flash-exl3-3.0")
        a = argparse.Namespace(model="mistral-5-flash", ds4_quant=None, mm3_quant=None, nemochonk_quant=None)
        with mock.patch.object(self.maya, "nemochonk_flash_published", return_value=False):
            self.assertIn("not available yet", self.maya.model_option(a))
        with mock.patch.object(self.maya, "nemochonk_flash_published", return_value=True):
            self.assertIsNone(self.maya.model_option(a))
        self.assertEqual((a.model, a.nemochonk_quant), (self.maya.NEMOCHONK, "flash-exl3-3.0"))

    def setup_run(self, mp, pc, a, prev=None):
        """set_up_nemochonk_flash with every tool stubbed: the downloads write files of the pinned sizes, the pack
        writes three parts, cmake builds the drafter's tool, the tool writes the drafter."""
        M, t = self.maya, self.root
        exe = t / "build" / "maya-nemochonk"
        exe.parent.mkdir(exist_ok=True)
        exe.write_text("")
        self.calls = []

        def run(cmd, **_):
            self.calls.append(cmd)
            if any(str(c).endswith("pack_exl3.py") for c in cmd):
                pre = Path(cmd[4])
                pre.parent.mkdir(parents=True, exist_ok=True)
                for i in (1, 2, 3):
                    pre.with_name(f"{pre.name}-{i:05d}-of-00003.gguf").write_bytes(b"x" * i)
            elif "--target" in cmd:
                (exe.parent / M.NC_TF_MTP_PACK).write_text("")
            else:
                Path(cmd[cmd.index("--out") + 1]).write_bytes(b"d")
            return argparse.Namespace(returncode=0)

        def offer(_a, _what, where, files, mm):
            where.mkdir(parents=True, exist_ok=True)
            for f in files:
                f.write_bytes(b"\0" * mm["files"][f.name])
            return True
        with mock.patch.object(M, "NEMOCHONK_FLASH_MANIFESTS", {"flash-exl3-3.0": mp}), \
                mock.patch.object(M, "ROOT", t), mock.patch.object(M, "NEMOCHONK_EXE", exe), \
                mock.patch.object(M, "check_pc", return_value=pc), mock.patch.object(M, "tools_step", return_value=t), \
                mock.patch.object(M, "build_step", return_value={}), mock.patch.object(M, "mixed_builds", return_value=False), \
                mock.patch.object(M, "preflight_download", return_value=True), \
                mock.patch.object(M, "offer_download", side_effect=offer), \
                mock.patch.object(M, "sha256_checked", return_value=True), \
                mock.patch.object(M, "pick_cmake", return_value="cmake"), \
                mock.patch.object(M, "nemochonk_tokenizer_step", return_value=t / "tok"), \
                mock.patch.object(M, "nemochonk_engine_flags", return_value=set()), \
                mock.patch.object(M.subprocess, "run", side_effect=run), \
                mock.patch.object(M, "say"), mock.patch.object(M, "ok"), mock.patch.object(M, "step"), \
                mock.patch.object(M, "warn"):
            return M.set_up_nemochonk_flash(a, prev or {})

    def args(self, **over):
        a = dict(nemochonk_quant="flash-exl3-3.0", models_dir=str(self.root / "models"), model_dir=None, kv=None,
                 context=131072, drafting=None, yes=True, download_model=True, rebuild=False, env=None,
                 force_fit=False, mixed_gpus=None, port=None, host=None, api_key=None, vram_reserve_mib=None,
                 no_vision=False)
        a.update(over)
        return argparse.Namespace(**a)

    PC = {"backend": "hip", "gpus": [{"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"},
                                     {"index": 1, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"},
                                     {"index": 2, "name": "Radeon 8060S", "vram_gb": 96.0, "arch": "gfx1151"}]}

    def test_setup_packs_makes_the_drafter_and_writes_the_recipe(self):
        mp = flash_manifest(self.root)
        p = self.setup_run(mp, self.PC, self.args(env=["MAYA_NC_EXL3_WMMA=8", "MAYA_X=1"]))
        self.assertEqual(p.name, "maya-nemochonk-flash-exl3-3.0.json")
        cfg = json.loads(p.read_text())
        d = self.root / "models" / "Flash-EXL3"
        pack = d / "maya-nemochonk" / "Flash-EXL3-3.0bpw"
        self.assertEqual(cfg["args"][cfg["args"].index("--model") + 1], str(pack) + "-00001-of-00003.gguf")
        self.assertEqual(cfg["args"][cfg["args"].index("--drafting") + 1], "mtp")
        self.assertEqual(cfg["args"][cfg["args"].index("--mtp") + 1], str(d / "mtp" / "mtp-X-TF-EXL3.gguf"))
        self.assertEqual(cfg["args"][cfg["args"].index("--gpus") + 1], "0,1,2")
        # (the manifest's settings, under the user's --env: theirs win)
        self.assertEqual(cfg["env"], {"MAYA_NC_TP_MIXED": "1", "MAYA_NC_EXL3_WMMA": "8", "MAYA_X": "1"})
        self.assertEqual((cfg["model_name"], cfg["installer"]["nemochonk_quant"], cfg["installer"]["mtp"]),
                         ("mistral-5-flash", "flash-exl3-3.0", "file"))
        self.assertEqual(model_pull.Q.config_label(cfg),
                         "Mistral 5 Flash · EXL3 3.0 bpw (Mia-AiLab) + EXL3 drafter (TensorFold)")
        pk = next(c for c in self.calls if str(c[2]).endswith("pack_exl3.py"))
        self.assertEqual(pk[3:], [str(d), str(pack), "--dense", "exl3", "--meta-from", str(d / "mtp" / "mtp-X-MXFP4.gguf"),
                                  "--name", "Flash-EXL3-3.0bpw", "--consume"])
        tf = self.calls[-1]
        self.assertEqual(tf[tf.index("--tf") + 1:tf.index("--tf") + 2], [str(d / "mtp" / "head-mtp.safetensors")])
        self.assertEqual(len(self.calls), 3)                                 # (pack, the tool's build, the drafter)
        # set up again: the pack and the drafter are current (stat only) - nothing downloaded, packed or made; the
        # recipe written again, the user's earlier --env kept
        p2 = self.setup_run(mp, self.PC, self.args())
        self.assertEqual(self.calls, [])
        self.assertEqual(json.loads(p2.read_text())["env"]["MAYA_NC_EXL3_WMMA"], "8")
        # a part that changed (its size): packed again
        part = pack.with_name(pack.name + "-00002-of-00003.gguf")
        part.write_bytes(b"changed")
        self.setup_run(mp, self.PC, self.args())
        self.assertEqual([str(c[2]).endswith("pack_exl3.py") for c in self.calls], [True])
        # a new release: another source revision (packed again) and another recipe value - written, while the
        # user's own value of a recipe key stays
        mp = flash_manifest(self.root, revision="d" * 40, env={"MAYA_NC_TP_MIXED": "2", "MAYA_NC_EXL3_WMMA": "16"})
        p3 = self.setup_run(mp, self.PC, self.args())
        self.assertTrue(any(str(c[2]).endswith("pack_exl3.py") for c in self.calls if len(c) > 2))
        self.assertEqual(json.loads(p3.read_text())["env"],
                         {"MAYA_NC_TP_MIXED": "2", "MAYA_NC_EXL3_WMMA": "8", "MAYA_X": "1"})

    def test_setup_at_1m_then_128k(self):
        """1M: KV streaming with a 32K resident window and the long-context settings; at 128K none of them are
        written - a setup again at 128K takes the earlier setup's ones out, the user's own stay."""
        mp = flash_manifest(self.root)
        p = self.setup_run(mp, self.PC, self.args(context=1048576))
        cfg = json.loads(p.read_text())
        a = cfg["args"]
        for flag, v in (("--max-context", "1048576"), ("--kv", "auto"), ("--kv-streaming", "on"),
                        ("--kv-resident", "32768"), ("--drafting", "mtp")):
            self.assertEqual(a[a.index(flag) + 1], v, flag)
        self.assertIn("--mtp", a)
        self.assertEqual(cfg["env"], {"MAYA_NC_TP_MIXED": "1", "MAYA_NC_EXL3_WMMA": "16", "MAYA_NC_KV_IDX_HOST": "1",
                                      "MAYA_NC_UMA_HEADROOM_GIB": "22"})
        cfg["env"]["MAYA_NC_UMA_HEADROOM_GIB"] = "26"                        # (the user's own value)
        p.write_text(json.dumps(cfg))
        p = self.setup_run(mp, self.PC, self.args(context=131072))
        cfg = json.loads(p.read_text())
        a = cfg["args"]
        self.assertEqual(a[a.index("--max-context") + 1], "131072")
        self.assertNotIn("--kv-streaming", a)
        self.assertNotIn("--kv-resident", a)
        self.assertEqual(cfg["env"], {"MAYA_NC_TP_MIXED": "1", "MAYA_NC_EXL3_WMMA": "16",
                                      "MAYA_NC_UMA_HEADROOM_GIB": "26"})

    def test_setup_without_drafting(self):
        p = self.setup_run(flash_manifest(self.root), self.PC, self.args(drafting="off", context=None))
        cfg = json.loads(p.read_text())
        self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], "131072")   # (the default, --yes)
        self.assertNotIn("--mtp", cfg["args"])
        self.assertEqual(cfg["args"][cfg["args"].index("--drafting") + 1], "off")
        self.assertEqual(len(self.calls), 1)                                 # (the pack alone)

    def test_gate(self):
        one = {"backend": "hip", "gpus": [{"index": 0, "name": "RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"},
                                          {"index": 1, "name": "Radeon 8060S", "vram_gb": 96.0, "arch": "gfx1151"}]}
        with self.assertRaises(SystemExit):
            self.setup_run(flash_manifest(self.root), one, self.args())
        self.assertFalse((self.root / "models").exists())                    # (stopped before any download)
        p = self.setup_run(flash_manifest(self.root), one, self.args(force_fit=True))
        self.assertTrue(p.is_file())
        near = {"backend": "cuda", "gpus": [{"index": i, "name": "RTX 3090", "vram_gb": 23.7, "arch": "86"}
                                            for i in range(2)]}
        self.assertTrue(self.setup_run(flash_manifest(self.root), near, self.args()).is_file())
        small = {"backend": "cuda", "gpus": [{"index": i, "name": "RTX 4080", "vram_gb": 16.0, "arch": "89"}
                                             for i in range(4)]}
        with self.assertRaises(SystemExit):
            self.setup_run(flash_manifest(self.root), small, self.args())

    def test_switch_takes_the_config_and_its_settings_reach_the_engine(self):
        """A Flash config as the setup writes it: listed with its drafter, a switch to it is taken, and its engine
        settings are in the engine's environment."""
        from serve import models as MD
        from serve import server as SV
        p = self.setup_run(flash_manifest(self.root), self.PC, self.args())
        cfg = MD.read(p)
        self.assertIsNone(MD.missing(cfg))
        self.assertEqual(MD.nemochonk_draft_of(cfg["args"]), "mtp")
        self.assertIn(Path(cfg["args"][cfg["args"].index("--mtp") + 1]), MD.nemochonk_files(cfg))
        env = SV.child_env(cfg)
        self.assertEqual((env["MAYA_NC_TP_MIXED"], env["MAYA_NC_EXL3_WMMA"]), ("1", "16"))
        svc = mock.Mock(spec=Service)
        svc._model_path.return_value = p
        svc._is_running.return_value = False
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAYA_RESTART_ON_UPDATE", None)
            out = Service.switch_model(svc, p.name)
        self.assertEqual((out["to"], out["model"], out["restarts"]), (p.name, "mistral-5-flash", False))


if __name__ == "__main__":
    unittest.main()
