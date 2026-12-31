# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/contract-gates.md
"""Exercise the v2 server's failure and recovery paths through the installed APIs."""

from __future__ import annotations

import http.client
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from maya_app.chat import DS4Dialect
from maya_app.serve import create_server, http_server as httpd, mcp
from maya_app.serve.engine_process import EngineProcess, EngineStartupError
from maya_app.serve.web_api import SavingsTracker
from test_maya_app_serve_h16 import InProcessMockEngine


class TestStreamAndBudget(unittest.TestCase):
    def test_held_prefix_released_before_literal_marker(self):
        text = "hello ST<|im_end|> before STOP hidden"
        for width in range(1, len(text) + 1):
            filt = httpd._StopSequenceFilter(["STOP"])
            parts = [filt.feed(text[i:i + width])[0] for i in range(0, len(text), width)]
            self.assertEqual("".join(parts) + filt.flush(), "hello ST<|im_end|> before ")
            self.assertEqual(filt.matched, "STOP")
            self.assertEqual(filt.feed("late data"), ("", "STOP"))

    def test_eof_flushes_partial_marker_once(self):
        filt = httpd._StopSequenceFilter(["END"])
        self.assertEqual(filt.feed("line EN"), ("line ", None))
        self.assertEqual(filt.flush(), "EN")
        self.assertEqual(filt.flush(), "")

    def test_first_stop_wins_even_when_list_is_reversed(self):
        filt = httpd._StopSequenceFilter(["END", "STOP", "STOP!"])
        self.assertEqual(filt.feed("aSTOP!bEND"), ("a", "STOP!"))

    def test_reject_malformed_stops(self):
        for bad in (1, {"stop": 1}, ["ok", False]):
            with self.subTest(bad=bad), self.assertRaises(httpd.BadRequestError):
                httpd._parse_stop_sequences(bad)
        self.assertEqual(httpd._parse_stop_sequences(["", "done"]), ["done"])

    def test_budget_and_answer_reserve(self):
        for thinking, budget, reserve, expected in (
            (True, 0, 0, (True, None)), (True, None, 24, (True, 76)),
            (True, 90, 24, (True, 76)), (True, 10, 24, (True, 10)),
            (True, 20, 100, (False, None)), (False, 20, 0, (False, None)),
        ):
            with self.subTest(thinking=thinking, budget=budget, reserve=reserve):
                actual = httpd._apply_budget_and_reserve(in_thinking=thinking, raw_budget=budget,
                                                          answer_reserve=reserve, max_new=100)
                self.assertEqual(actual, expected)

    def test_dsml_parameter_type_and_chunk_boundaries(self):
        raw = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="search">\n'
               '<｜DSML｜ parameter name="q" string="true">42</｜DSML｜ parameter>\n'
               '<｜DSML｜ parameter name="limit" string="false">7</｜DSML｜ parameter>\n'
               '</｜DSML｜ invoke>\n</｜DSML｜ calls>')
        for width in (1, 5, 17, len(raw)):
            msg = DS4Dialect().parse(raw, chunk_size=width)
            self.assertEqual([(c.name, c.arguments) for c in msg.tool_calls], [("search", {"q": "42", "limit": 7})])


class TestMcpContainment(unittest.TestCase):
    def test_protocol_errors_do_not_escape_as_type_errors(self):
        for value in ([], {"tools": 7}, {"tools": [None]}, {"tools": [{"name": ""}]},
                      {"tools": [{"name": "x", "inputSchema": {"type": "array"}}]},
                      {"nextCursor": []}, {"nextCursor": "x" * (mcp.MAX_CURSOR_BYTES + 1)}):
            with self.subTest(value=str(value)[:50]), self.assertRaises(mcp.MCPTransportError) as error:
                mcp._parse_tools_list_page("test", value, set())
            self.assertEqual(error.exception.code, "protocol_error")

    def test_duplicate_name_across_pages(self):
        names = set()
        page = {"tools": [{"name": "t"}], "nextCursor": "opaque"}
        tools, cursor = mcp._parse_tools_list_page("test", page, names)
        self.assertEqual((tools[0].name, cursor), ("t", "opaque"))
        with self.assertRaises(mcp.MCPTransportError):
            mcp._parse_tools_list_page("test", page, names)

    def test_tool_error_preserves_cause(self):
        response = {"isError": True, "content": [{"type": "text", "text": "cancelled"}]}
        self.assertEqual(mcp._format_mcp_call_response(response), (False, "", "cancelled"))

    def test_binary_content_is_summarized(self):
        ok, text, err = mcp._format_mcp_call_response(
            {"content": [{"type": "image", "data": "AQID", "mimeType": "image/png"}]})
        self.assertTrue(ok)
        self.assertIsNone(err)
        self.assertNotIn("AQID", text)
        self.assertIn("image/png", text)


class TestSavings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "prices.json"
        self.tracker = SavingsTracker(prices_path=self.path)
        self.tracker.update_prices({"default": {"input_per_m": 17.5}})
        self.before = self.tracker.savings_snapshot()
        self.saved = self.path.read_bytes()

    def test_malformed_updates_leave_neighbor_unchanged(self):
        for bad in ([], {"default": []}, {"default": {"input_per_m": -1}}, {"": {}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.tracker.update_prices(bad)
            self.assertEqual(self.tracker.savings_snapshot(), self.before)
            self.assertEqual(self.path.read_bytes(), self.saved)

    def test_failed_write_does_not_publish_uncommitted_prices(self):
        with mock.patch.object(self.tracker, "_persist_overrides_atomic_locked", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.tracker.update_prices({"default": {"input_per_m": 9.5}})
        self.assertEqual(self.tracker.savings_snapshot(), self.before)
        self.assertEqual(self.path.read_bytes(), self.saved)

    def test_reload_keeps_committed_prices(self):
        self.assertEqual(SavingsTracker(prices_path=self.path).savings_snapshot()["prices"], self.before["prices"])


class TestServerRecovery(unittest.TestCase):
    def test_wedged_startup_reaps_child(self):
        engine = EngineProcess([sys.executable, "-u", "-c", "import time; time.sleep(60)"],
                               ready_timeout=0.2, quit_timeout=0.1, auto_serve_flag=False)
        self.addCleanup(engine.close)
        with self.assertRaises(EngineStartupError):
            engine.start()
        self.assertFalse(engine.is_running)

    def setUp(self):
        self.engine = InProcessMockEngine(token_producer=lambda req, h: [10, 11, 2])
        server = create_server(self.engine, host="127.0.0.1", port=0)
        self.addr = server.start_background()
        self.addCleanup(server.stop)

    def request(self, path, data=None):
        conn = http.client.HTTPConnection(*self.addr, timeout=5)
        try:
            conn.request("GET" if data is None else "POST", path, data, {"Content-Type": "application/json"})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_bad_json_and_bad_stop_then_healthy_request(self):
        path = "/v1/chat/completions"
        valid = {"model": "maya-core", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4}
        for body in (b"{", json.dumps(dict(valid, stop=[42])), json.dumps(dict(valid, reasoning_budget=-1)),
                     json.dumps(dict(valid, answer_reserve=-1))):
            status, data = self.request(path, body)
            self.assertEqual(status, 400, data)
            self.assertIn("error", data)
        status, data = self.request(path, json.dumps(valid))
        self.assertEqual(status, 200, data)
        self.assertTrue(data["choices"])
        self.assertGreater(data["usage"]["completion_tokens"], 0)

    def test_responses_negative_output_limit_keeps_server_available(self):
        status, data = self.request("/v1/responses", json.dumps({"model": "maya-core", "input": "hi", "max_output_tokens": -1}))
        self.assertEqual(status, 400, data)
        self.assertIn("error", data)
        status, data = self.request("/health")
        self.assertEqual(status, 200)
        self.assertTrue(data["running"])


if __name__ == "__main__":
    unittest.main()
