"""POST /v1/vram: the DeepSeek engine's experts give VRAM back for another program and take it again
(MAYA_DS4_VRAM_ELASTIC=1).  No GPU: a scripted engine that answers the VRAM command.

    python -m unittest serve.test_vram -v
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve import server  # noqa: E402
from serve.server import EngineDied, MockEngine, Service, StrataEngine, make_handler  # noqa: E402
from serve.test_ds4_restore_points import Tok  # noqa: E402
from serve.test_multi import script_exe  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# 2 GPUs, 100 slots of 100 MiB a GPU, 1,000 MiB free at the start; every command it gets goes to the log
ENGINE = r'''#!/usr/bin/env python3
import sys

log = open(__file__ + ".log", "a")


def out(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


slots = 100
out("READY 4096 stop multi=2")
for line in sys.stdin:
    f = line.split()
    log.write(line)
    log.flush()
    if not f or f[0] == "QUIT":
        break
    if f[0] != "VRAM":
        continue
    if f[1] == "77":
        out("ERR VRAM: the experts leaving VRAM need 9.0 GB of RAM, 1.0 GB can be had")
        continue
    if f[1] == "99":
        sys.exit(3)
    was = slots
    ask = 1000 if f[1] == "default" else int(f[1])
    slots = max(20, min(100, 100 - (ask - 1000 + 99) // 100))
    free = 1000 + (100 - slots) * 100
    out("VRAM dev=0 used=1")
    out("VRAMSET reserve_mib=%d expert_slots=%d expert_slots_full=200 moved_out=%d moved_in=%d gpus=0,1 free_mib=%d,%d "
        "experts_mib=%d,%d experts_full_mib=10000,10000 ms=1500" % (
            ask, 2 * slots, max(0, was - slots), max(0, slots - was), free, free + 50, slots * 100, slots * 100))
'''


class Vram(unittest.TestCase):
    def setUp(self):
        # (serve/test_stop.py ends servers in this process: an engine started after that is ended at once)
        ending = mock.patch.object(server, "_ENDING", [False])
        ending.start()
        self.addCleanup(ending.stop)
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.log = self.dir / "vram-engine.py.log"
        self.log.write_text("")
        path = self.dir / "vram-engine.py"
        path.write_text(ENGINE)
        path.chmod(0o755)
        self.engine = StrataEngine(script_exe(path), [])
        self.svc = self.service(self.engine)
        self.addCleanup(lambda: self.engine.alive() and self.engine.close())

    @staticmethod
    def service(engine):
        svc = Service(engine, Tok(), ChatTemplate(ROOT / "tools/ds4/chat_template.jinja"))
        svc.fifo.set_capacity(max(1, int(getattr(engine, "multi", 0) or 1)))
        return svc

    def url(self, svc=None):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc or self.svc))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    @staticmethod
    def post(url, body, headers=None):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        req = urllib.request.Request(url + "/v1/vram", data=data,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def commands(self):
        return [x for x in self.log.read_text().splitlines() if x.startswith("VRAM")]

    def test_shrink_then_the_start_again(self):
        url = self.url()
        code, r = self.post(url, {"reserve_mib": 4000})
        self.assertEqual((code, r["status"], r["reserve_mib"]), (200, "ok", 4000))
        self.assertEqual((r["expert_slots"], r["expert_slots_full"], r["moved_out"]), (140, 200, 30))
        self.assertEqual(r["vram_free_mib"], 4000)                       # the fuller GPU's
        self.assertEqual(r["per_device"]["1"], {"free_mib": 4050, "experts_mib": 7000, "experts_full_mib": 10000})
        with urllib.request.urlopen(url + "/v1/status", timeout=30) as s:
            self.assertEqual(json.loads(s.read())["vram"]["expert_slots"], 140)
        code, r = self.post(url, {"reserve_mib": None})
        self.assertEqual((code, r["expert_slots"], r["moved_in"]), (200, 200, 30))
        self.assertEqual(self.commands(), ["VRAM 4000", "VRAM default"])
        self.assertIsNone(self.svc.vram_reserve)

    def test_bad_requests_reach_no_engine(self):
        url = self.url()
        for body in ({"reserve_mib": -1}, {"reserve_mib": True}, {"reserve_mib": "8000"}, {"reserve_mib": 1.5},
                     {"reserve_mib": 10 ** 9}, {}, [], b"nope"):
            code, r = self.post(url, body)
            self.assertEqual((code, r["error"]["type"]), (400, "invalid_request_error"), body)
        self.assertEqual(self.post(url, {"reserve_mib": 1}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.post(url, {"reserve_mib": 1}, {"Origin": "http://elsewhere.example"})[0], 403)
        self.assertEqual(self.commands(), [])

    def test_the_engine_refuses(self):
        code, r = self.post(self.url(), {"reserve_mib": 77})
        self.assertEqual(code, 400)
        self.assertIn("9.0 GB of RAM", r["error"]["message"])
        self.assertIsNone(self.svc.vram_reserve)                         # (nothing changed: nothing to send again)
        self.assertFalse(self.svc.fifo.locked())
        self.assertTrue(self.engine.alive())

    def test_an_engine_that_ends(self):
        code, r = self.post(self.url(), {"reserve_mib": 99})
        self.assertEqual((code, r["error"]["type"]), (503, "server_error"))
        self.assertFalse(self.svc.fifo.locked())

    def test_waits_for_the_requests_in_flight(self):
        self.assertTrue(self.svc.fifo.acquire(units=1))                  # one answer running (of two places)
        with self.assertRaises(TimeoutError):
            self.svc.set_vram(4000, wait_s=0.2)
        self.assertEqual(self.commands(), [])
        got = []
        t = threading.Thread(target=lambda: got.append(self.svc.set_vram(4000, wait_s=20)))
        t.start()
        time.sleep(0.3)
        self.assertEqual((got, self.commands()), ([], []))
        self.svc.fifo.release(units=1)
        t.join(20)
        self.assertEqual(got[0]["reserve_mib"], 4000)
        self.assertFalse(self.svc.fifo.locked())

    def test_sent_again_after_an_unload(self):
        self.svc.set_vram(4000)
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertEqual(self.svc.set_vram(5000)["status"], "not loaded")
        with self.svc.fifo:
            self.svc.ensure_engine()
        self.assertEqual(self.commands(), ["VRAM 4000", "VRAM 5000"])
        self.assertEqual(self.svc.vram_state["reserve_mib"], 5000)

    def test_an_engine_without_it(self):
        svc = self.service(MockEngine(Tok(), "Fine."))
        code, r = self.post(self.url(svc), {"reserve_mib": 4000})
        self.assertEqual(code, 400)
        self.assertIn("cannot give VRAM back", r["error"]["message"])
        with self.assertRaises(ValueError):
            svc.set_vram(1)
        self.assertTrue(issubclass(EngineDied, RuntimeError))


if __name__ == "__main__":
    unittest.main()
