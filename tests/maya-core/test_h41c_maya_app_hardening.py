# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive regression tests for Wave-4B Tier-1 H41c:
maya_app/ request isolation, real tokenizer + incremental UTF-8, single-pass
dialect tool_calls (#2143 DSML), stop-marker prefix buffer + guard.flush(),
cumulative MAYA_MAX_BODY_MIB, HTTP 400 validation, reasoning_budget/answer_reserve,
HTTP/1.0 SSE, usage summation across continuations, detect_tool_loop, and
auto_restart policy.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app import chat, cli, registry, serve, tok  # noqa: E402
from maya_app.chat.dialects import DS4Dialect, Qwen4MoEDialect  # noqa: E402
from maya_app.serve import (  # noqa: E402
    DoneStats,
    EngineProcess,
    GenerationRequest,
    LOOP_PENALTY,
    SimpleTokenizer,
    SlotHandle,
    TokAdapter,
    create_server,
)
from maya_app.tok import (  # noqa: E402
    ByteLevelBPETokenizer,
    SentencePieceBPETokenizer,
    bytes_to_unicode,
)

# Reuse mock engine & SSE parsers from test_maya_app_serve_h16
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
from test_maya_app_serve_h16 import (  # noqa: E402
    InProcessMockEngine,
    parse_anthropic_sse,
    parse_openai_sse,
)


def _build_byte_bpe_tokenizer(extra_tokens: dict[str, int] | None = None) -> ByteLevelBPETokenizer:
    """Build a minimal real ByteLevelBPETokenizer covering all 256 byte tokens + specials."""
    b2u = bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b
    specials = {
        "<|im_end|>": 300,
        "<think>": 301,
        "</think>": 302,
        "<｜end▁of▁sentence｜>": 303,
    }
    vocab.update(specials)
    if extra_tokens:
        vocab.update(extra_tokens)
    return ByteLevelBPETokenizer(
        vocab=vocab,
        merges=[],
        special_tokens=specials,
        eos_token_id=300,
    )


class TestEngineProcessIsolationH41c(unittest.TestCase):
    def _make_engine(self) -> EngineProcess:
        eng = EngineProcess([sys.executable, "-c", "pass"], parallel=4, auto_serve_flag=False)
        eng.handshake = serve.ReadyHandshake(max_context=4096, parallel=4, can_stop=True, can_pause=True)
        eng._process_generation = 1
        eng._free_slots.extend(range(4))
        return eng

    def test_resolve_handle_fails_closed_on_unknown_explicit_rid_and_slot(self) -> None:
        eng = self._make_engine()
        _, rid1, h1 = eng._acquire_slot(10, timeout=1.0)
        self.assertEqual(h1.generation, 1)

        # Known rid resolves to h1
        self.assertIs(eng._resolve_handle(rid=rid1, generation=1), h1)

        # Unknown explicit rid MUST return None (never leak into sibling h1!)
        self.assertIsNone(eng._resolve_handle(rid=999, generation=1))
        self.assertIsNone(eng._resolve_handle(rid=999, slot_id=h1.slot_id, generation=1))

        # Unknown explicit slot_id MUST return None (never leak into sibling h1!)
        self.assertIsNone(eng._resolve_handle(slot_id=3, generation=1))

        # Dispatching TOK/DONE for unknown rid must NOT deliver events to h1
        eng._dispatch_line("TOK 999 42", generation=1)
        eng._dispatch_line("DONE 999 1 10 1.0 1.0 stop", generation=1)
        self.assertTrue(h1.events.empty())
        self.assertFalse(h1.finished.is_set())

    def test_rid_and_handle_scoped_to_process_generation(self) -> None:
        eng = self._make_engine()
        _, rid_old, h_old = eng._acquire_slot(5, timeout=1.0)
        self.assertEqual(h_old.generation, 1)

        # Simulate restart advancing process generation to 2 and reusing slot 0
        eng._process_generation = 2
        eng._slots_by_rid.clear()
        eng._slots_by_id.clear()
        eng._free_slots.clear()
        eng._free_slots.extend(range(4))
        _, rid_new, h_new = eng._acquire_slot(5, timeout=1.0)
        self.assertEqual(h_new.generation, 2)

        # Stale stdout line from generation 1 is ignored completely
        eng._dispatch_line(f"TOK {rid_new} 77", generation=1)
        eng._dispatch_line(f"DONE {rid_new} 1 5 1.0 1.0 stop", generation=1)
        self.assertTrue(h_new.events.empty())
        self.assertFalse(h_new.finished.is_set())

        # Stale handle from generation 1 cannot stop/pause/release generation 2
        self.assertFalse(h_old.stop())
        self.assertFalse(h_old.pause())
        eng._release_slot(rid_new, generation=1)
        self.assertIn(rid_new, eng._slots_by_rid)
        self.assertFalse(h_new.cancelled.is_set())

        # Current generation resolves and delivers cleanly
        eng._dispatch_line(f"TOK {rid_new} 88", generation=2)
        ev = h_new.events.get(timeout=1.0)
        self.assertEqual(ev.kind, "tok")
        self.assertEqual(ev.token_id, 88)


class TestIncrementalUtf8DecoderH41c(unittest.TestCase):
    def test_byte_bpe_multibyte_utf8_streaming_and_isolation(self) -> None:
        bpe = _build_byte_bpe_tokenizer()
        adapter = TokAdapter(bpe)

        text_a = "Hello 你好 🚀 café!"
        text_b = "日本語 🎉 résumé"
        ids_a = adapter.encode(text_a)
        ids_b = adapter.encode(text_b)

        # Interleave two per-request decoders token-by-token to verify zero cross-request state
        dec_a = adapter.create_stream_decoder()
        dec_b = adapter.create_stream_decoder()
        out_a: list[str] = []
        out_b: list[str] = []
        for idx in range(max(len(ids_a), len(ids_b))):
            if idx < len(ids_a):
                piece = dec_a.decode_token(ids_a[idx])
                self.assertNotIn("\ufffd", piece)
                out_a.append(piece)
            if idx < len(ids_b):
                piece = dec_b.decode_token(ids_b[idx])
                self.assertNotIn("\ufffd", piece)
                out_b.append(piece)
        out_a.append(dec_a.flush())
        out_b.append(dec_b.flush())

        self.assertEqual("".join(out_a), text_a)
        self.assertEqual("".join(out_b), text_b)

    def test_sentencepiece_byte_fallback_incremental_utf8(self) -> None:
        vocab = {f"<0x{b:02X}>": b for b in range(256)}
        vocab["\u2581hi"] = 256
        sp = SentencePieceBPETokenizer(vocab=vocab, add_dummy_prefix=True, byte_fallback=True)
        adapter = TokAdapter(sp)
        dec = adapter.create_stream_decoder()
        # "hi" followed by 4-byte UTF-8 rocket emoji split into 4 <0xXX> tokens
        rocket_bytes = "🚀".encode("utf-8")
        tids = [256] + list(rocket_bytes)
        chunks = [dec.decode_token(t) for t in tids] + [dec.flush()]
        self.assertNotIn("\ufffd", "".join(chunks))
        self.assertEqual("".join(chunks), "hi🚀")


class TestDS4QuotedDSMLAndSalvageH41c(unittest.TestCase):
    def test_2143_quoted_nested_invoke_stays_literal_data(self) -> None:
        dialect = DS4Dialect()
        quoted_example = (
            '<｜DSML｜ invoke name="inner">\n'
            '<｜DSML｜ parameter name="x" string="true">nested_val</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>"
        )
        raw = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="write_doc">\n'
            f'<｜DSML｜ parameter name="body" string="true">Example:\n{quoted_example}\nDone</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="count" string="false">2</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
        )
        for csize in (None, 1, 7):
            parsed = dialect.parse(raw, thinking=False, chunk_size=csize)
            self.assertEqual(len(parsed.tool_calls), 1)
            self.assertEqual(parsed.tool_calls[0].name, "write_doc")
            self.assertEqual(parsed.tool_calls[0].arguments["body"], f"Example:\n{quoted_example}\nDone")
            self.assertEqual(parsed.tool_calls[0].arguments["count"], 2)

    def test_2143_unclosed_invoke_and_stray_param_closer(self) -> None:
        dialect = DS4Dialect()
        raw = (
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="first_tool">\n'
            '<｜DSML｜ parameter name="a" string="true">1</｜DSML｜ parameter>\n'
            "</｜DSML｜ parameter>\n"
            '<｜DSML｜ invoke name="second_tool">\n'
            '<｜DSML｜ parameter name="b" string="false">true</｜DSML｜ parameter>\n'
            "</｜DSML｜ calls>"
        )
        parsed = dialect.parse(raw, thinking=False, chunk_size=5)
        self.assertEqual([tc.name for tc in parsed.tool_calls], ["first_tool", "second_tool"])
        self.assertEqual(parsed.tool_calls[0].arguments, {"a": "1"})
        self.assertEqual(parsed.tool_calls[1].arguments, {"b": True})

    def test_2143_salvages_last_complete_reasoning_call_when_no_answer(self) -> None:
        dialect = DS4Dialect()
        raw = (
            "First draft:\n"
            '<｜DSML｜ invoke name="old_tool">\n'
            '<｜DSML｜ parameter name="q" string="true">stale</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "Better call:\n"
            '<｜DSML｜ invoke name="final_tool">\n'
            '<｜DSML｜ parameter name="q" string="true">fresh</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</think>"
        )
        parsed = dialect.parse(raw, thinking=True, chunk_size=3)
        self.assertIn("old_tool", parsed.reasoning_content)
        self.assertEqual(parsed.content.strip(), "")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "final_tool")
        self.assertEqual(parsed.tool_calls[0].arguments, {"q": "fresh"})


class TestCliHardeningH41c(unittest.TestCase):
    def test_load_tokenizer_fails_closed_without_real_tokenizer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_gguf = Path(tmp) / "not-a-gguf.bin"
            fake_gguf.write_bytes(b"invalid")
            with self.assertRaises(RuntimeError):
                cli._load_tokenizer_for_model(fake_gguf, env={})

            # Explicit test-only fallback succeeds
            sim = cli._load_tokenizer_for_model(fake_gguf, env={"MAYA_TEST_SIMPLE_TOKENIZER": "1"})
            self.assertIsInstance(sim, SimpleTokenizer)

            # Real HF tokenizer.json loads cleanly as TokAdapter
            hf_tok = {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "<|im_end|>": 2},
                    "merges": [],
                },
                "added_tokens": [{"id": 2, "content": "<|im_end|>", "special": True}],
            }
            tok_path = Path(tmp) / "tokenizer.json"
            tok_path.write_text(json.dumps(hf_tok), encoding="utf-8")
            real = cli._load_tokenizer_for_model(fake_gguf, env={})
            self.assertIsInstance(real, TokAdapter)

    def test_resolve_dialect_from_info_and_manifest(self) -> None:
        reg = registry.load_registry(REPO_ROOT / "models")

        d1 = cli._resolve_dialect_for_serve(
            explicit_dialect=None,
            model_id=None,
            engine_info={"module": "ds4", "arch": "deepseek41"},
            reg=reg,
            env={},
        )
        self.assertIsNotNone(d1)
        assert d1 is not None
        self.assertEqual(d1.name, "ds4")

        d2 = cli._resolve_dialect_for_serve(
            explicit_dialect=None,
            model_id=None,
            engine_info={"arch": "qwen4exp"},
            reg=reg,
            env={},
        )
        self.assertIsNotNone(d2)
        assert d2 is not None
        self.assertEqual(d2.name, "qwen4moe")

        with self.assertRaises(RuntimeError):
            cli._resolve_dialect_for_serve(
                explicit_dialect=None,
                model_id=None,
                engine_info={"arch": "unknown_xyz"},
                reg=reg,
                env={},
            )

    def test_cmd_serve_enables_auto_restart_and_wires_dialect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_file = root / "model.gguf"
            from maya_app.tok import write_gguf_metadata

            model_file.write_bytes(write_gguf_metadata({"general.architecture": "deepseek4"}))
            hf_tok = {
                "model": {
                    "type": "BPE",
                    "vocab": {"a": 0, "b": 1, "<|im_end|>": 2},
                    "merges": [],
                },
                "added_tokens": [{"id": 2, "content": "<|im_end|>", "special": True}],
            }
            (root / "tokenizer.json").write_text(json.dumps(hf_tok), encoding="utf-8")
            core_bin = root / "maya-core"
            core_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            core_bin.chmod(0o755)

            captured_engine_kwargs: dict[str, Any] = {}
            captured_server_kwargs: dict[str, Any] = {}

            class _StubEngine:
                is_running = False

                def __init__(self, cmd: Any, **kwargs: Any) -> None:
                    captured_engine_kwargs.update(kwargs)
                    self.info = {"module": "ds4", "eos": "2"}

                def start(self) -> Any:
                    return serve.ReadyHandshake(max_context=4096, parallel=1, can_stop=True, can_pause=True)

                def close(self) -> None:
                    pass

            class _StubServer:
                web_dir = None

                def start_background(self) -> tuple[str, int]:
                    return ("127.0.0.1", 18080)

                def serve_forever(self) -> None:
                    raise KeyboardInterrupt()

                def stop(self) -> None:
                    pass

            def _stub_create_server(eng: Any, **kwargs: Any) -> _StubServer:
                captured_server_kwargs.update(kwargs)
                return _StubServer()

            with mock.patch.object(serve, "EngineProcess", _StubEngine), mock.patch.object(
                serve, "create_server", _stub_create_server
            ):
                rc = cli._cmd_serve(
                    ["--allow-dev-binary", "--core-bin", str(core_bin), "--model-path", str(model_file), "--no-web-ui"],
                    repo_root=REPO_ROOT,
                    data_dir=root,
                    env={},
                )
            self.assertEqual(rc, 0)
            self.assertTrue(captured_engine_kwargs.get("auto_restart"))
            self.assertEqual(captured_engine_kwargs.get("max_restarts"), 3)
            self.assertIsNotNone(captured_server_kwargs.get("dialect"))
            self.assertEqual(captured_server_kwargs["dialect"].name, "ds4")


class TestHTTPServerHardeningH41c(unittest.TestCase):
    def test_single_pass_dialect_tool_calls_openai_and_anthropic(self) -> None:
        bpe = _build_byte_bpe_tokenizer()
        adapter = TokAdapter(bpe, eos_ids=(303,), think_end_id=302)
        dialect = DS4Dialect()

        dsml_reply = (
            "plan call</think>"
            "<｜DSML｜ calls>\n"
            '<｜DSML｜ invoke name="get_weather">\n'
            '<｜DSML｜ parameter name="city" string="true">Tokyo 東京</｜DSML｜ parameter>\n'
            '<｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>\n'
            "</｜DSML｜ invoke>\n"
            "</｜DSML｜ calls>"
            "<｜end▁of▁sentence｜>"
        )
        reply_ids = adapter.encode(dsml_reply)

        engine = InProcessMockEngine(parallel=2, token_producer=lambda req, h: list(reply_ids))
        server = create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            tokenizer=adapter,
            dialect=dialect,
            enable_loop_guard=False,
        )
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                # 1) OpenAI non-streaming
                req = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                        "enable_thinking": True,
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                oai = json.loads(resp.read().decode("utf-8"))
                choice = oai["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertEqual(choice["message"]["reasoning_content"], "plan call")
                tcs = choice["message"]["tool_calls"]
                self.assertEqual(len(tcs), 1)
                self.assertEqual(tcs[0]["function"]["name"], "get_weather")
                self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"city": "Tokyo 東京", "days": 3})

                # 2) OpenAI streaming SSE
                req_s = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                        "enable_thinking": True,
                        "stream": True,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=req_s, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                _, reasoning, chunks, saw_done = parse_openai_sse(resp.read())
                self.assertTrue(saw_done)
                self.assertEqual(reasoning, "plan call")
                tc_deltas = [
                    c["choices"][0]["delta"]["tool_calls"][0]
                    for c in chunks
                    if c.get("choices") and c["choices"][0].get("delta", {}).get("tool_calls")
                ]
                self.assertEqual(len(tc_deltas), 1)
                self.assertEqual(tc_deltas[0]["function"]["name"], "get_weather")
                self.assertEqual(json.loads(tc_deltas[0]["function"]["arguments"]), {"city": "Tokyo 東京", "days": 3})
                finishes = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")]
                self.assertEqual(finishes[-1], "tool_calls")

                # 3) Anthropic non-streaming
                anth_req = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                        "max_tokens": 256,
                        "thinking": {"type": "enabled", "budget_tokens": 0},
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/messages", body=anth_req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                anth = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(anth["stop_reason"], "tool_use")
                tool_blocks = [b for b in anth["content"] if b.get("type") == "tool_use"]
                self.assertEqual(len(tool_blocks), 1)
                self.assertEqual(tool_blocks[0]["name"], "get_weather")
                self.assertEqual(tool_blocks[0]["input"], {"city": "Tokyo 東京", "days": 3})

                # 4) Anthropic streaming SSE
                anth_s = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
                        "max_tokens": 256,
                        "thinking": {"type": "enabled", "budget_tokens": 0},
                        "stream": True,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/messages", body=anth_s, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                _, anth_think, events = parse_anthropic_sse(resp.read())
                self.assertEqual(anth_think, "plan call")
                tu_starts = [p for n, p in events if n == "content_block_start" and p["content_block"]["type"] == "tool_use"]
                self.assertEqual(len(tu_starts), 1)
                self.assertEqual(tu_starts[0]["content_block"]["name"], "get_weather")
                md = [p for n, p in events if n == "message_delta"]
                self.assertEqual(md[-1]["delta"]["stop_reason"], "tool_use")
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()

    def test_stop_prefix_buffering_and_guard_flush_stop_matching(self) -> None:
        # Tokens split stop marker "<|STOP|>" across 3 tokens, plus a near-miss "<|ST" + "AY"
        tok_s = SimpleTokenizer(
            vocab={
                10: "Hello ",
                11: "<|ST",
                12: "AY ",
                13: "world",
                14: "<|ST",
                15: "OP",
                16: "|>",
                17: "LEAK",
            },
            eos_ids=(2,),
            think_end_id=4,
        )
        # First test: streaming split stop marker never leaks partial prefix "<|ST"
        engine = InProcessMockEngine(
            parallel=2,
            token_producer=lambda req, h: [10, 11, 12, 13, 14, 15, 16, 17, 2],
        )
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=tok_s, enable_loop_guard=False)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                req = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "hi"}],
                        "stop": ["<|STOP|>"],
                        "stream": True,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/chat/completions", body=req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                ans, _, _, saw_done = parse_openai_sse(resp.read())
                self.assertTrue(saw_done)
                self.assertEqual(ans, "Hello <|STAY world")
                self.assertNotIn("<|STOP", ans)
                self.assertNotIn("LEAK", ans)
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()

        # Second test: stop sequence inside tokens held back by LoopGuard and flushed at EOF!
        # Tokens [20, 21, 20, 21, 20, 21, 20, 21] build up LoopGuard holdback, followed by stop token 30!
        tok_g = SimpleTokenizer(
            vocab={20: "a", 21: "b", 30: "HALT", 31: "TAIL"},
            eos_ids=(2,),
            think_end_id=4,
        )
        # No EOS token; ends at max_tokens so guard.flush() runs at end of _run_generation!
        held_seq = [20, 21] * 6 + [30, 31]
        engine_g = InProcessMockEngine(parallel=2, token_producer=lambda req, h: list(held_seq))
        server_g = create_server(engine_g, host="127.0.0.1", port=0, tokenizer=tok_g, enable_loop_guard=True)  # type: ignore[arg-type]
        try:
            host, port = server_g.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                req = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "hold"}],
                        "max_tokens": 32,
                        "stop_sequences": ["HALT"],
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/messages", body=req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(obj["stop_reason"], "stop_sequence")
                self.assertEqual(obj["stop_sequence"], "HALT")
                self.assertNotIn("HALT", obj["content"][0]["text"])
                self.assertNotIn("TAIL", obj["content"][0]["text"])
            finally:
                conn.close()
        finally:
            server_g.stop()
            engine_g.close()

    def test_cumulative_max_body_limit_content_length_chunks_and_trailers(self) -> None:
        tok_s = SimpleTokenizer(vocab={10: "ok"}, eos_ids=(2,))
        engine = InProcessMockEngine(parallel=2, token_producer=lambda req, h: [10, 2])
        server = create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            tokenizer=tok_s,
            max_body_bytes=256,
        )
        try:
            host, port = server.start_background()

            # 1) Oversized Content-Length -> 413
            with socket.create_connection((host, port), timeout=5.0) as s:
                body = b'{"messages":[{"role":"user","content":"' + b"x" * 300 + b'"}]}'
                req = (
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                    + b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n".encode("ascii")
                    + b"Connection: close\r\n\r\n"
                    + body
                )
                s.sendall(req)
                raw = s.recv(4096)
                self.assertIn(b"413", raw.split(b"\r\n", 1)[0])

            # 2) Oversized chunked payload -> 413
            with socket.create_connection((host, port), timeout=5.0) as s:
                chunk_data = b"a" * 300
                chunked = f"{len(chunk_data):x}\r\n".encode("ascii") + chunk_data + b"\r\n0\r\n\r\n"
                req = (
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                    + b"Content-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                    + chunked
                )
                s.sendall(req)
                raw = s.recv(4096)
                self.assertIn(b"413", raw.split(b"\r\n", 1)[0])

            # 3) Small chunk payload + oversized chunk trailers pushing cumulative bytes > 256 -> 413
            with socket.create_connection((host, port), timeout=5.0) as s:
                small_json = b'{"messages":[{"role":"user","content":"hi"}]}'
                trailer = b"X-Big-Trailer: " + b"t" * 260 + b"\r\n"
                chunked = (
                    f"{len(small_json):x}\r\n".encode("ascii")
                    + small_json
                    + b"\r\n0\r\n"
                    + trailer
                    + b"\r\n"
                )
                req = (
                    b"POST /v1/messages HTTP/1.1\r\n"
                    + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                    + b"Content-Type: application/json\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                    + chunked
                )
                s.sendall(req)
                raw = s.recv(4096)
                self.assertIn(b"413", raw.split(b"\r\n", 1)[0])
        finally:
            server.stop()
            engine.close()

    def test_http_400_validation_and_reasoning_budget_zero_and_answer_reserve(self) -> None:
        tok_s = SimpleTokenizer(vocab={10: "ok"}, eos_ids=(2,), think_end_id=4)
        engine = InProcessMockEngine(parallel=2, token_producer=lambda req, h: [10, 2])
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=tok_s)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                bad_payloads = [
                    {"messages": [{"role": "user", "content": "hi"}], "temperature": "not-a-float"},
                    {"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5},
                    {"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0},
                    {"messages": [{"role": "user", "content": "hi"}], "top_p": 1.5},
                    {"messages": [{"role": "user", "content": "hi"}], "top_k": True},
                    {"messages": [{"role": "user", "content": "hi"}], "min_p": -0.1},
                    {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
                    {"messages": [{"role": "user", "content": "hi"}], "reasoning_budget": -1},
                    {"messages": [{"role": "user", "content": "hi"}], "answer_reserve": "bad"},
                    {"messages": [{"role": "user", "content": "hi"}], "stop": 123},
                ]
                for payload in bad_payloads:
                    conn.request(
                        "POST",
                        "/v1/chat/completions",
                        body=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    resp = conn.getresponse()
                    body = resp.read()
                    self.assertEqual(resp.status, 400, f"expected 400 for {payload}, got {resp.status}: {body!r}")

                # Anthropic bad temperature / budget -> 400
                conn.request(
                    "POST",
                    "/v1/messages",
                    body=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 32,
                            "temperature": "hot",
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 400)

                # reasoning_budget=0 means uncapped (think_budget=None)
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "think"}],
                            "enable_thinking": True,
                            "reasoning_budget": 0,
                            "max_tokens": 100,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200)
                self.assertIsNone(engine.recorded_requests[-1].think_budget)

                # answer_reserve=20 with max_tokens=100 caps think_budget to 80
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "think"}],
                            "enable_thinking": True,
                            "reasoning_budget": 0,
                            "answer_reserve": 20,
                            "max_tokens": 100,
                        }
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                resp.read()
                self.assertEqual(resp.status, 200)
                self.assertEqual(engine.recorded_requests[-1].think_budget, 80)
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()

    def test_http10_sse_not_chunked_and_usage_summed_across_continuations(self) -> None:
        vocab = {500 + i: f"t{i} " for i in range(32)}
        vocab.update({600: "Done"})
        tok_s = SimpleTokenizer(vocab=vocab, eos_ids=(2,), think_end_id=4)

        call_no = {"n": 0}
        loop_block = [500 + i for i in range(32)]

        def _producer(req: GenerationRequest, h: SlotHandle) -> list[int]:
            call_no["n"] += 1
            if call_no["n"] == 1:
                return loop_block * 7
            if call_no["n"] == 2:
                return [500, 4, 600, 2]
            return [600, 2]

        engine = InProcessMockEngine(parallel=2, token_producer=_producer)
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=tok_s)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            # 1) HTTP/1.0 streaming SSE MUST NOT use Transfer-Encoding: chunked
            payload = json.dumps(
                {
                    "messages": [{"role": "user", "content": "stream http10"}],
                    "enable_thinking": True,
                    "max_tokens": 512,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                }
            ).encode("utf-8")
            with socket.create_connection((host, port), timeout=10.0) as s:
                req = (
                    b"POST /v1/chat/completions HTTP/1.0\r\n"
                    + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                    + b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii")
                    + payload
                )
                s.sendall(req)
                raw = bytearray()
                while True:
                    chunk = s.recv(4096)
                    if not chunk:
                        break
                    raw.extend(chunk)
            hdr_bytes, body_bytes = bytes(raw).split(b"\r\n\r\n", 1)
            self.assertNotIn(b"Transfer-Encoding: chunked", hdr_bytes)
            self.assertIn(b"Connection: close", hdr_bytes)
            # Raw SSE body starts directly with "data: " (no hex chunk length!)
            self.assertTrue(body_bytes.startswith(b"data: "), f"unexpected HTTP/1.0 body prefix: {body_bytes[:40]!r}")
            ans, _, chunks, saw_done = parse_openai_sse(body_bytes)
            self.assertTrue(saw_done)
            self.assertEqual(ans, "Done")
            usage_chunks = [c["usage"] for c in chunks if "usage" in c]
            self.assertEqual(len(usage_chunks), 1)
            # All 3 continuation segments must be summed (segment 1 >= 192 tokens + seg 2 + seg 3)
            self.assertGreater(usage_chunks[0]["completion_tokens"], 190)
        finally:
            server.stop()
            engine.close()

    def test_detect_tool_loop_wired_in_http_server(self) -> None:
        tok_s = SimpleTokenizer(vocab={10: "different approach"}, eos_ids=(2,))
        captured_prompts: list[str] = []

        def _capture_renderer(messages: Any, **kwargs: Any) -> str:
            rendered = serve.apply_chat_template(messages, **kwargs)
            captured_prompts.append(rendered)
            return rendered

        engine = InProcessMockEngine(parallel=2, token_producer=lambda req, h: [10, 2])
        server = create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            tokenizer=tok_s,
            template_renderer=_capture_renderer,
        )
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                repeated_msgs = [
                    {"role": "user", "content": "Find the bug"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "function": {"name": "grep", "arguments": '{"q":"foo"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "c1", "content": "<system-reminder>step 1</system-reminder>\n0 hits"},
                    {"role": "user", "content": "[Step 2/10]"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c2", "function": {"name": "grep", "arguments": '{"q":"foo"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "c2", "content": "0 hits"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c3", "function": {"name": "grep", "arguments": '{"q":"foo"}'}}],
                    },
                    {"role": "tool", "tool_call_id": "c3", "content": "0 hits"},
                ]
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps({"messages": repeated_msgs, "stream": False}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                resp.read()
                self.assertEqual(len(captured_prompts), 1)
                self.assertIn("Tool 'grep' was called 3 times", captured_prompts[0])
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()


if __name__ == "__main__":
    unittest.main()
