# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""Unit and live HTTP/1.1 tests for explicit id_slot / slot forwarding in maya_app/serve (#1863)."""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import textwrap
import threading
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.serve import (  # noqa: E402
    EngineError,
    EngineProcess,
    GenerationRequest,
    ServeConfig,
    SimpleTokenizer,
    create_server,
)
from maya_app.serve.engine_process import format_gen_line  # noqa: E402


MOCK_SLOT_ENGINE = textwrap.dedent(
    r"""
    import sys

    sys.stdout.write("INFO engine=mock-h41k engine_kind=glm53 context=4096\n")
    sys.stdout.write("READY 4096 stop pause multi=2\n")
    sys.stdout.flush()

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        parts = line.split()
        if parts[0] != "GEN":
            continue
        rid = None
        slot_val = None
        for tok in parts[2:-1]:
            if tok.startswith("rid="):
                rid = int(tok.split("=", 1)[1])
            elif tok.startswith("slot=") or tok.startswith("id_slot="):
                slot_val = int(tok.split("=", 1)[1])
        prompt_ids = [int(x) for x in parts[-1].split(",")]
        # Echo slot_val + 100 as token id (or 99 if no slot= forwarded)
        out_tok = (100 + slot_val) if slot_val is not None else 99
        sys.stdout.write(f"PP {rid} {len(prompt_ids)} {len(prompt_ids)} 0.5 1000.0 0\n")
        sys.stdout.write(f"T {rid} {out_tok}\n")
        sys.stdout.write(f"DONE {rid} 1 {len(prompt_ids)} 0.5 0.5 stop 0 0 0 0 0\n")
        sys.stdout.flush()
    """
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestH41kIdSlotServe(unittest.TestCase):
    def test_format_gen_line_id_slot(self) -> None:
        req_pin = GenerationRequest(prompt_ids=[1, 2, 3], max_new=8, id_slot=1)
        line_pin = format_gen_line(req_pin, rid=7, slot_id=1)
        self.assertIn("rid=7", line_pin)
        self.assertIn("slot=1", line_pin)

        req_auto = GenerationRequest(prompt_ids=[1, 2, 3], max_new=8, id_slot=-1)
        line_auto = format_gen_line(req_auto, rid=8, slot_id=0)
        self.assertNotIn("slot=", line_auto)

        req_none = GenerationRequest(prompt_ids=[1, 2, 3], max_new=8)
        line_none = format_gen_line(req_none, rid=9, slot_id=0)
        self.assertNotIn("slot=", line_none)

        with self.assertRaises(ValueError):
            format_gen_line(GenerationRequest(prompt_ids=[1], max_new=4, id_slot=-2), rid=1)

    def test_engine_process_and_http_id_slot_forwarding(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "mock_slot_engine.py"
            script.write_text(MOCK_SLOT_ENGINE, encoding="utf-8")

            eng = EngineProcess(
                [sys.executable, "-u", str(script)],
                ready_timeout=10.0,
            )
            eng.start()
            try:
                self.assertEqual(eng.parallel, 2)

                # Direct EngineProcess pinned slot=1 check.
                h1 = eng.generate(GenerationRequest(prompt_ids=[1, 2], max_new=4, id_slot=1))
                self.assertEqual(h1.slot_id, 1)
                toks1 = [ev.token_id for ev in h1.iter_events(timeout=5.0) if ev.kind == "tok"]
                self.assertEqual(toks1, [101])

                # Out-of-range slot raises EngineError cleanly.
                with self.assertRaises(EngineError):
                    eng.generate(GenerationRequest(prompt_ids=[1, 2], max_new=4, id_slot=5))

                # Live HTTP server tests for both OpenAI and Anthropic payloads (id_slot & slot keys).
                tok = SimpleTokenizer(
                    vocab={
                        100: "slot0",
                        101: "slot1",
                        99: "auto",
                    }
                )
                port = _free_port()
                srv = create_server(
                    eng,
                    host="127.0.0.1",
                    port=port,
                    model_id="glm53-test",
                    tokenizer=tok,
                    enable_loop_guard=False,
                    enable_web_ui=False,
                )
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    # 1. OpenAI chat/completions with id_slot=1
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(
                            {
                                "model": "glm53-test",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 4,
                                "id_slot": 1,
                            }
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["choices"][0]["message"]["content"], "slot1")
                    conn.close()

                    # 2. OpenAI chat/completions with slot=0
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(
                            {
                                "model": "glm53-test",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 4,
                                "slot": 0,
                            }
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["choices"][0]["message"]["content"], "slot0")
                    conn.close()

                    # 3. OpenAI invalid id_slot=-2 -> 400
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(
                            {
                                "model": "glm53-test",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 4,
                                "id_slot": -2,
                            }
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 400)
                    conn.close()

                    # 4. Anthropic /v1/messages with id_slot=1
                    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                    conn.request(
                        "POST",
                        "/v1/messages",
                        body=json.dumps(
                            {
                                "model": "glm53-test",
                                "messages": [{"role": "user", "content": "hi"}],
                                "max_tokens": 4,
                                "id_slot": 1,
                            }
                        ),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["content"][0]["text"], "slot1")
                    conn.close()
                finally:
                    srv.shutdown()
                    srv.server_close()
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main()
