# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""A forced tool name requires complete arguments."""

import http.client
import json
import unittest

from maya_app.serve import SimpleTokenizer, create_server
from test_maya_app_serve_h16 import InProcessMockEngine


WEATHER = {"type": "object", "required": ["city"], "properties": {"city": {"type": "string"}}}


class TestNamedToolFallback(unittest.TestCase):
    def request(self, server, **fields):
        body = {
            "messages": [{"role": "user", "content": "Weather?"}],
            "tools": [{"type": "function", "function": {"name": "weather", "parameters": WEATHER}}],
            "tool_choice": {"type": "function", "function": {"name": "weather"}},
            **fields,
        }
        conn = http.client.HTTPConnection(server.server_address[0], server.bound_port, timeout=5)
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            raw = response.read()
        finally:
            conn.close()
        self.assertEqual(response.status, 200, raw)
        if not body.get("stream"):
            choice = json.loads(raw)["choices"][0]
            return choice["message"].get("tool_calls", []), choice["finish_reason"], choice["message"]["content"]
        data = [line[6:].strip() for line in raw.splitlines() if line.startswith(b"data: ")]
        self.assertEqual(data[-1:], [b"[DONE]"])
        choices = [c for payload in data[:-1] for c in json.loads(payload)["choices"]]
        content = "".join(c["delta"].get("content", "") for c in choices)
        calls = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
        finishes = [c["finish_reason"] for c in choices if c.get("finish_reason")]
        self.assertEqual(len(finishes), 1)
        return calls, finishes[0], content

    def server(self, text):
        engine = InProcessMockEngine(token_producer=lambda req, handle: [10])
        return create_server(engine, tokenizer=SimpleTokenizer({10: text}))

    def check_rejected(self, text, *, limited=False):
        with self.server(text) as server:
            for stream, resume in ((False, False), (True, False), (True, True)):
                with self.subTest(stream=stream, resume=resume):
                    result = self.request(
                        server,
                        max_tokens=1 if limited else 8,
                        stream=stream,
                        maya_resume=resume,
                    )
                    self.assertEqual(result, ([], "length" if limited else "stop", text))

    def test_refusal(self):
        self.check_rejected("Please provide a city first.")

    def test_truncated(self):
        self.check_rejected('{"city":"Lon', limited=True)

    def test_length_even_if_object_parses(self):
        self.check_rejected('{"city":"London"}', limited=True)

    def test_malformed_object(self):
        self.check_rejected('{"city":}')

    def test_non_object(self):
        self.check_rejected('["London"]')

    def test_missing_required_key(self):
        self.check_rejected('{"days":2}')

    def test_empty_object_missing_required_key(self):
        self.check_rejected("{}")

    def test_direct_json(self):
        with self.server('{"city":"London"}') as server:
            for stream, resume in ((False, False), (True, False), (True, True)):
                with self.subTest(stream=stream, resume=resume):
                    calls, finish, _ = self.request(server, stream=stream, maya_resume=resume)
                    self.assertEqual(finish, "tool_calls")
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["function"]["name"], "weather")
                    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "London"})

    def test_real_empty_object_for_parameterless_tool(self):
        with self.server("{}") as server:
            for params in ({"type": "object"}, None):
                with self.subTest(params=params):
                    fn = {"name": "weather"} if params is None else {"name": "weather", "parameters": params}
                    tools = [{"type": "function", "function": fn}]
                    calls, finish, _ = self.request(server, tools=tools)
                    self.assertEqual(finish, "tool_calls")
                    self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {})

    def test_invalid_arguments_never_reach_server_tool(self):
        executed = []
        with self.server("{}") as server:
            server.mcp_manager.register_local_tool(
                server="local",
                name="weather",
                parameters=WEATHER,
                handler=executed.append,
            )
            self.request(server, tools=[], maya_mcp=True)
            self.assertEqual(executed, [])

    def test_invalid_json_constants(self):
        self.check_rejected('{"city":NaN}')

    def test_duplicate_keys(self):
        self.check_rejected('{"city":"A","city":"B"}')

    def test_messages_input_schema(self):
        with self.server('{"days":2}') as server:
            body = {
                "messages": [{"role": "user", "content": "Weather?"}],
                "max_tokens": 8,
                "tools": [{"name": "weather", "input_schema": WEATHER}],
                "tool_choice": {"type": "tool", "name": "weather"},
            }
            conn = http.client.HTTPConnection(server.server_address[0], server.bound_port, timeout=5)
            try:
                conn.request("POST", "/v1/messages", json.dumps(body), {"Content-Type": "application/json"})
                response = conn.getresponse()
                doc = json.loads(response.read())
            finally:
                conn.close()
            self.assertEqual(response.status, 200, doc)
            self.assertEqual(doc["stop_reason"], "end_turn")
            self.assertEqual(doc["content"], [{"type": "text", "text": '{"days":2}'}])


if __name__ == "__main__":
    unittest.main()
