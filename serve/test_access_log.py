"""Tests for serve/access_log.py and its handler wiring.

Chloe's rule for this log: keep EVERYTHING (every unique prompt and every answer), delete nothing; a repeat is
only a hash, not a second copy. The API answer itself must stay exactly as before - nothing about the log shows
to the endpoint's users.
"""
import http.client
import http.server
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from serve import access_log
from serve.access_log import AccessLog, ResponseTee


def files_in(folder):
    return [p for p in folder.rglob("*") if p.is_file()] if folder.is_dir() else []


class AccessLogUnit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.log = AccessLog(self.root / "api-access.jsonl")   # defaults: no rotation, no trimming, no limits
    def tearDown(self):
        self.tmp.cleanup()

    def ctx(self, **kw):
        c = {"t": 1700000000.0, "peer": "127.0.0.1", "ip": "", "method": "POST", "path": "/v1/chat/completions",
             "ua": "test", "status": None}
        c.update(kw)
        return c

    def test_repeat_body_stored_once_readable(self):
        log = self.log
        c1, c2 = self.ctx(), self.ctx()
        body = b'{"messages":[{"role":"user","content":"same prompt with a code block"}]}'
        log.store_body(c1, body)
        log.store_body(c2, body)
        self.assertTrue(c1["body_new"])
        self.assertFalse(c2["body_new"])
        kept = files_in(self.root / "api-access-bodies")
        self.assertEqual(len(kept), 1, kept)
        self.assertTrue(kept[0].name.endswith(".json"))
        self.assertIn("_", kept[0].name)
        self.assertIn("same prompt with a code block", kept[0].read_text())   # readable, not gzipped
        c1["row"] = {"api": "openai", "model": "m", "finish": "stop", "prompt_tokens": 12, "reused": 4,
                     "output_tokens": 9, "duration_s": 1.5, "prompt_ms": 100.0, "decode_ms": 200.0,
                     "decode_tok_s": 45.0, "prefill_tok_s": 80.0}
        log.note(c1)
        log.note(c2)
        lines = [json.loads(x) for x in (self.root / "api-access.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["body_new"], True)
        self.assertEqual(lines[1]["body_new"], False)
        self.assertEqual(lines[0]["decode_tok_s"], 45.0)
        self.assertEqual(lines[0]["finish"], "stop")
        self.assertEqual(lines[0]["body_sha"], c1["body_sha"])

    def test_nothing_deleted_by_default(self):
        for i in range(30):
            self.log.note(self.ctx(path=f"/v1/poll/{i}"))
        p = self.root / "api-access.jsonl"
        self.assertFalse(Path(str(p) + ".1").exists(), "no rotation: old lines are never moved away")
        for i in range(6):
            self.log.store_body(self.ctx(), (f"body-{i}-" * 40).encode())
        self.assertEqual(len(files_in(self.root / "api-access-bodies")), 6, "no trimming either")

    def test_optional_caps_still_work_when_set(self):
        rotating = AccessLog(self.root / "rot.jsonl", log_bytes=400, backups=2)
        for i in range(30):
            rotating.note(self.ctx(path=f"/v1/poll/{i}"))
        self.assertTrue((self.root / "rot.jsonl.1").exists())
        capped = AccessLog(self.root / "cap.jsonl", store_bytes=500, body_max=1000)
        for i in range(6):
            capped.store_body(self.ctx(), (f"body-{i}-" * 40).encode())
        total = sum(p.stat().st_size for p in files_in(self.root / "cap-bodies"))
        self.assertLessEqual(total, 500)
        big = self.ctx()
        capped.store_body(big, b"x" * 5000)
        self.assertIn("body_sha", big)
        self.assertNotIn("body_new", big)                   # over body_max: hash + size only

    def test_capture_response_splits_headers_and_keeps_it(self):
        class Raw:
            def write(self, b):
                return len(b)
            def flush(self):
                pass
        ctx = self.ctx()
        tee = ResponseTee(Raw())
        ctx["_tee"] = tee
        tee.write(b"HTTP/1.0 200 OK\r\nContent-Type: application/json\r\n\r\n")
        tee.write(b'{"ok": true}')
        self.log.capture_response(ctx)
        self.assertIn("resp_sha", ctx)
        self.assertTrue(ctx["resp_new"])
        kept = files_in(self.root / "api-access-responses")
        self.assertEqual(len(kept), 1, kept)
        self.assertTrue(kept[0].name.endswith(".json"))
        self.assertEqual(kept[0].read_text(), '{"ok": true}')
        self.log.capture_response(ctx)                      # a second capture of the same answer: no copy
        self.assertEqual(len(files_in(self.root / "api-access-responses")), 1)

    def test_from_config(self):
        self.assertIsNone(access_log.from_config({}, environ={}))
        self.assertIsNone(access_log.from_config({"access_log": False}, environ={}))
        self.assertIsNone(access_log.from_config({}, environ={"MAYA_ACCESS_LOG": "0"}))
        self.assertIsNone(access_log.from_config({"access_log": True}, "/tmp/cfg/maya.json",
                                                 environ={"MAYA_ACCESS_LOG": "0"}))
        on = access_log.from_config({"access_log": True}, "/tmp/cfg/maya.json", environ={})
        self.assertEqual(on.path, Path("/tmp/cfg/api-access.jsonl"))
        custom = access_log.from_config({}, "/tmp/cfg/maya.json", environ={"MAYA_ACCESS_LOG": "D:/x/log.jsonl"})
        self.assertEqual(custom.path, Path("D:/x/log.jsonl"))


class AccessLogHandler(unittest.TestCase):
    """A real HTTP server with a stub Service: the API answer must be exactly as before, while the local log
    keeps the request body and the answer it got."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.svc = MagicMock()
        self.svc.api_key = ""
        self.svc.access = AccessLog(self.root / "api-access.jsonl")
        from serve import server
        handler = server.make_handler(self.svc)
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        data = resp.read()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return resp.status, headers, data

    def lines(self, want=None):
        # finish() writes the line just after the answer goes out: wait briefly rather than race it
        for _ in range(40):
            p = self.root / "api-access.jsonl"
            lines = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
            if want is None or len(lines) >= want:
                return lines
            time.sleep(0.05)
        return lines

    def test_post_keeps_prompt_and_answer_nothing_visible(self):
        body = b"{}"
        status, headers, data = self.request("POST", "/v1/nope", body)
        self.assertEqual(status, 404)
        self.assertFalse(any("access" in k for k in headers), headers)   # nothing about the log in the answer
        self.assertEqual(json.loads(data), {"error": {"message": "not found"}})
        status2, _h, _d = self.request("POST", "/v1/nope", body)
        self.assertEqual(status2, 404)
        lines = self.lines(want=2)
        self.assertEqual(len(lines), 2, lines)
        for line in lines:
            self.assertEqual(line["path"], "/v1/nope")
            self.assertEqual(line["status"], 404)
            self.assertIn("body_sha", line)
            self.assertIn("resp_sha", line)
            self.assertIn("resp_len", line)
        self.assertEqual(lines[0]["body_new"], True)
        self.assertEqual(lines[1]["body_new"], False)
        self.assertEqual(lines[0]["resp_new"], True)
        self.assertEqual(lines[1]["resp_new"], False)       # the same 404 answer: kept once
        self.assertEqual(len(files_in(self.root / "api-access-bodies")), 1)
        answers = files_in(self.root / "api-access-responses")
        self.assertEqual(len(answers), 1, answers)
        self.assertEqual(json.loads(answers[0].read_text()), {"error": {"message": "not found"}})

    def test_unauthorized_still_logged(self):
        self.svc.api_key = "secret"
        try:
            status, _headers, _data = self.request("POST", "/v1/nope", b"{}")
            self.assertEqual(status, 401)
            lines = self.lines(want=1)
            self.assertEqual(len(lines), 1, lines)
            self.assertEqual(lines[0]["status"], 401)
            self.assertEqual(lines[0]["path"], "/v1/nope")
        finally:
            self.svc.api_key = ""

    def test_get_v1_logged(self):
        status, _headers, _data = self.request("GET", "/v1/nonexistent")
        self.assertEqual(status, 404)
        lines = self.lines(want=1)
        self.assertEqual(len(lines), 1, lines)
        self.assertEqual(lines[0]["method"], "GET")
        self.assertEqual(lines[0]["path"], "/v1/nonexistent")


if __name__ == "__main__":
    unittest.main()
