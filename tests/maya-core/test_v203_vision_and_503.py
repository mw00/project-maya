# SPDX-License-Identifier: Apache-2.0
# Spec: docs/maya-core/spec/web-ui.md
"""v2.0.3 Lane B tests: multimodal vision protocol, authoritative sizing, 503 classification, and slot containment."""

from __future__ import annotations

import base64
import http.client
import io
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from maya_app.serve import (
    DoneStats,
    EngineBusyError,
    EngineCrashError,
    EngineCrashReport,
    EngineError,
    EngineEvent,
    EngineProcess,
    GenerationRequest,
    ReadyHandshake,
    SimpleTokenizer,
    create_server,
)
from maya_app.serve.engine_process import (
    EngineInactivityTimeoutError,
    EngineModelTransitionError,
    EngineRefusalError,
)
from maya_app.serve.web_api import (
    VisionTokenCounter,
    compute_vision_image_grid,
    parse_vision_protocol_info,
    vision_smart_resize,
)


def _make_png(width: int, height: int, rgb: tuple[int, int, int] = (10, 20, 30)) -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I4s", len(data), ctype) + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_rows = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    idat = zlib.compress(raw_rows)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _post_json(
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = 10.0,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        raw = resp.read()
        return resp.status, headers, json.loads(raw) if raw else {}
    finally:
        conn.close()


# Scripted real-subprocess fake maya-core engine for end-to-end slot containment & crash recovery.
_SUBPROCESS_ENGINE_SCRIPT = r"""
import os, sys, time

state_file = sys.argv[1]
mode = sys.argv[2]

def read_count():
    try:
        with open(state_file, "r", encoding="utf-8") as fh:
            return int(fh.read().strip() or "0")
    except Exception:
        return 0

def write_count(n):
    with open(state_file, "w", encoding="utf-8") as fh:
        fh.write(str(n))

run_idx = read_count() + 1
write_count(run_idx)

sys.stdout.write(
    "INFO vision_patch=16 vision_merge=2 vision_min_pixels=8192 vision_max_pixels=4194304 "
    "image_token=248056 image_start=248054 image_end=248055\n"
)
sys.stdout.write("READY 4096 stop pause\n")
sys.stdout.flush()

req_num = 0
for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    if line == "QUIT":
        break
    if line.startswith("STOP") or line.startswith("PAUSE"):
        continue
    if line.startswith("GENI "):
        req_num += 1
        if mode == "reject_pic":
            sys.stdout.write("ERR GENI: the prompt's ids from 10 are not the picture's image tokens (id 248056)\n")
            sys.stdout.write("DONE 0 error\n")
            sys.stdout.flush()
            continue
        sys.stdout.write("T 10\nDONE 1 stop\n")
        sys.stdout.flush()
        continue
    if line.startswith("GEN "):
        req_num += 1
        if mode == "long_gen" and req_num == 1:
            # Emit prefill progress and multiple spaced tokens exceeding a short request_timeout
            # cumulatively while staying within per-event inactivity budget.
            for done_pp in (2, 4, 6):
                time.sleep(0.05)
                sys.stdout.write(f"PP {done_pp} 6 10.0 600.0 0\n")
                sys.stdout.flush()
            for _ in range(5):
                time.sleep(0.05)
                sys.stdout.write("T 10\n")
                sys.stdout.flush()
            sys.stdout.write("DONE 5 stop\n")
            sys.stdout.flush()
            continue
        if mode == "cancel_slot" and req_num == 1:
            # Wait for STOP, then emit DONE cleanly to retire the slot.
            sys.stdout.write("PP 1 4 5.0 200.0 0\n")
            sys.stdout.flush()
            for ctrl in sys.stdin:
                if ctrl.strip().startswith("STOP"):
                    sys.stdout.write("DONE 0 stop\n")
                    sys.stdout.flush()
                    break
            continue
        if mode == "crash_once" and run_idx == 1 and req_num == 1:
            # Simulate abrupt child exit mid-request on first run only.
            sys.stderr.write("fatal backend fault on /secret/path/model.gguf\n")
            sys.stderr.flush()
            os._exit(7)
        if mode == "wedge_then_done" and req_num == 1:
            # Ignore STOP initially so inactivity timeout expires leaving slot unretired,
            # then retire after a short delay when triggered by a sentinel file.
            release_flag = state_file + ".release"
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and not os.path.exists(release_flag):
                time.sleep(0.02)
            sys.stdout.write("DONE 0 stop\n")
            sys.stdout.flush()
            continue
        sys.stdout.write("T 10\nDONE 1 stop\n")
        sys.stdout.flush()
"""


class TestAuthoritativeVisionGeometryAndProtocol(unittest.TestCase):
    def test_qwen4_exact_row_counts_64x64_and_576x800(self) -> None:
        # Matches maya-core/q4_vision.cpp vision_smart_resize & n_rows.
        tw1, th1, nx1, ny1, rows1 = compute_vision_image_grid(
            64,
            64,
            vision_patch=16,
            vision_merge=2,
            vision_min_pixels=8192,
            vision_max_pixels=4194304,
        )
        self.assertEqual((tw1, th1, nx1, ny1, rows1), (96, 96, 3, 3, 9))

        tw2, th2, nx2, ny2, rows2 = compute_vision_image_grid(
            576,
            800,
            vision_patch=16,
            vision_merge=2,
            vision_min_pixels=8192,
            vision_max_pixels=4194304,
        )
        self.assertEqual((tw2, th2, nx2, ny2, rows2), (576, 800, 18, 25, 450))

        # Max-pixel cap downscales cleanly to multiples of factor.
        tw3, th3 = vision_smart_resize(4000, 4000, 32, 8192, 1024 * 1024)
        self.assertEqual(tw3 % 32, 0)
        self.assertEqual(th3 % 32, 0)
        self.assertLessEqual(tw3 * th3, 1024 * 1024)

    def test_parse_vision_protocol_info_validation_and_fallbacks(self) -> None:
        # Absent IDs fall back to 0 for image_token and None for delimiters.
        spec_empty = parse_vision_protocol_info({})
        self.assertEqual(spec_empty.image_token, 0)
        self.assertIsNone(spec_empty.image_start)
        self.assertIsNone(spec_empty.image_break)
        self.assertIsNone(spec_empty.image_end)
        self.assertFalse(spec_empty.has_authoritative_geometry)

        # C++ -1 unset sentinel treated as absent.
        spec_unset = parse_vision_protocol_info(
            {"image_token": 248056, "image_start": -1, "image_break": -1, "image_end": -1}
        )
        self.assertEqual(spec_unset.image_token, 248056)
        self.assertIsNone(spec_unset.image_start)
        self.assertIsNone(spec_unset.image_break)
        self.assertIsNone(spec_unset.image_end)

        # Explicit negative (< -1), bool, or out-of-vocab IDs are rejected (never silently 0).
        with self.assertRaises(ValueError):
            parse_vision_protocol_info({"image_token": -5})
        with self.assertRaises(ValueError):
            parse_vision_protocol_info({"image_token": True})
        with self.assertRaises(ValueError):
            parse_vision_protocol_info({"image_token": 500000}, vocab_size=250000)

    def test_576x800_and_64x64_span_parity_across_routes_and_model_switch(self) -> None:
        tok = SimpleTokenizer({10: "ok"})

        class _FakeEngine:
            def __init__(self, model_id: str, info: dict[str, Any]) -> None:
                self.model_id = model_id
                self.info = dict(info)
                self.handshake = ReadyHandshake(8192, can_stop=True, can_pause=True, parallel=1, info=dict(info))
                self.is_running = True
                self.max_context = 8192
                self.parallel = 1
                self.requests: list[GenerationRequest] = []

            def generate(self, req: GenerationRequest, *, slot_timeout: float | None = None):
                self.requests.append(req)

                class _H:
                    rid = len(self.requests)
                    slot_id = 0
                    finished = threading.Event()
                    cancelled = threading.Event()
                    generation = 1

                    def stop(self_h):
                        return True

                    def iter_events(self_h, timeout=None):
                        yield EngineEvent(kind="tok", token_id=10)
                        yield EngineEvent(kind="done", done=DoneStats(generated=1, prompt_tokens=len(req.prompt_ids), finish="stop"))
                        self_h.finished.set()

                return _H()

            def health(self) -> dict[str, Any]:
                return {"status": "ok", "running": True, "max_context": 8192, "parallel": 1}

        q4_info = {
            "image_start": 248054,
            "image_token": 248056,
            "image_end": 248055,
            "vision_patch": 16,
            "vision_merge": 2,
            "vision_min_pixels": 8192,
            "vision_max_pixels": 4194304,
        }
        eng = _FakeEngine("qwen4moe", q4_info)
        png_64 = base64.b64encode(_make_png(64, 64, (1, 2, 3))).decode("ascii")
        png_576 = base64.b64encode(_make_png(576, 800, (4, 5, 6))).decode("ascii")

        with create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok) as srv:
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "page"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_576}"}},
                        {"type": "text", "text": "thumb"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_64}"}},
                        {"type": "text", "text": "done"},
                    ],
                }
            ]
            st_t, _, doc_t = _post_json(srv.bound_port, "/tokenize", {"messages": msgs})
            self.assertEqual(st_t, 200)
            self.assertTrue(doc_t["exact"])
            self.assertEqual(doc_t["images"][0]["span_tokens"], 450)
            self.assertEqual(doc_t["images"][1]["span_tokens"], 9)
            self.assertEqual(doc_t["vision_tokens"], 459)

            st_a, _, doc_a = _post_json(srv.bound_port, "/api/tokens", {"messages": msgs})
            self.assertEqual(st_a, 200)
            self.assertEqual(doc_a["tokens"], doc_t["count"])
            self.assertEqual(doc_a["vision_tokens"], 459)

            st_c, _, _ = _post_json(
                srv.bound_port,
                "/v1/chat/completions",
                {"model": "qwen4moe", "messages": msgs},
            )
            self.assertEqual(st_c, 200)
            pids = list(eng.requests[0].prompt_ids)
            self.assertEqual(pids, doc_t["tokens"])
            s0 = doc_t["images"][0]["start_pos"]
            s1 = doc_t["images"][1]["start_pos"]
            self.assertEqual(pids[s0 - 1], 248054)
            self.assertEqual(pids[s0 : s0 + 450], [248056] * 450)
            self.assertEqual(pids[s0 + 450], 248055)
            self.assertEqual(pids[s1 - 1], 248054)
            self.assertEqual(pids[s1 : s1 + 9], [248056] * 9)
            self.assertEqual(pids[s1 + 9], 248055)

            # Simulate a model switch to Pixtral (different image_token, break, end, patch=14).
            px_info = {
                "image_token": 10,
                "image_break": 12,
                "image_end": 13,
                "vision_patch": 14,
                "vision_merge": 2,
                "vision_min_pixels": 784,
                "vision_max_pixels": 4096 * 784,
            }
            eng_px = _FakeEngine("nemochonk", px_info)
            with srv._runtime_lock:
                srv.engine = eng_px
                srv.config.model_id = "nemochonk"
                srv._runtime_generation += 1
            srv.vision_counter.invalidate_cache(exact_probe=None, vision_info=px_info)

            # Stale snapshot acquired before a model switch must be rejected with model_transition!
            srv.supervisor.admission_gate.freeze()
            try:
                st_tr, hdr_tr, doc_tr = _post_json(
                    srv.bound_port,
                    "/v1/chat/completions",
                    {"model": "nemochonk", "messages": [{"role": "user", "content": "hi"}]},
                )
            finally:
                srv.supervisor.admission_gate.unfreeze()
            self.assertEqual(st_tr, 503)
            self.assertEqual(doc_tr["error"]["code"], "model_transition")
            self.assertEqual(doc_tr["error"]["reason"], "model_transition")
            self.assertEqual(hdr_tr.get("x-maya-error-reason"), "model_transition")

            # Also verify stale-generation snapshot rejection inside _run_generation when a switch
            # commits between snapshot capture and generation admission.
            orig_acquire = srv.acquire_runtime_snapshot

            def _stale_acquire(requested_model=None):
                snap = orig_acquire(requested_model)
                with srv._runtime_lock:
                    srv._runtime_generation += 1
                return snap

            srv.acquire_runtime_snapshot = _stale_acquire  # type: ignore[method-assign]
            try:
                st_stale, hdr_stale, doc_stale = _post_json(
                    srv.bound_port,
                    "/v1/chat/completions",
                    {
                        "model": "nemochonk",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_64}"}},
                                ],
                            }
                        ],
                    },
                )
            finally:
                srv.acquire_runtime_snapshot = orig_acquire  # type: ignore[method-assign]
            self.assertEqual(st_stale, 503)
            self.assertEqual(doc_stale["error"]["code"], "model_transition")
            self.assertEqual(hdr_stale.get("x-maya-error-reason"), "model_transition")
            self.assertEqual(len(eng_px.requests), 0)

            # Post-switch request uses new Pixtral IDs and geometry (64x64 with factor=28 -> 2x2 -> 5 span + end).
            st_px, _, _ = _post_json(
                srv.bound_port,
                "/v1/chat/completions",
                {
                    "model": "nemochonk",
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_64}"}},
                            ],
                        }
                    ],
                },
            )
            self.assertEqual(st_px, 200)
            p_px = list(eng_px.requests[0].prompt_ids)
            i_px = p_px.index(10)
            self.assertEqual(p_px[i_px : i_px + 6], [10, 10, 12, 10, 10, 13])
            self.assertNotIn(248056, p_px)


class Test503ClassificationAndSlotContainment(unittest.TestCase):
    def test_all_five_sanitised_503_reason_categories(self) -> None:
        tok = SimpleTokenizer({10: "ok"})

        class _ErrEngine:
            def __init__(self, exc: BaseException) -> None:
                self._exc = exc
                self.info: dict[str, Any] = {}
                self.is_running = True
                self.max_context = 4096
                self.parallel = 1

            def generate(self, req: GenerationRequest, *, slot_timeout: float | None = None):
                raise self._exc

            def health(self) -> dict[str, Any]:
                return {"status": "ok", "running": True, "max_context": 4096, "parallel": 1}

        cases = [
            (
                EngineRefusalError("GENI: /secret/model.gguf failed token check"),
                "engine_refusal",
            ),
            (
                EngineBusyError("all 1 engine slots are busy"),
                "slot_busy_timeout",
            ),
            (
                EngineInactivityTimeoutError("slot 0 timed out waiting for engine"),
                "generation_inactivity_timeout",
            ),
            (
                EngineModelTransitionError("model transition in progress; retry shortly"),
                "model_transition",
            ),
            (
                EngineCrashError(
                    EngineCrashReport(
                        timestamp=time.time(),
                        exit_code=7,
                        reason="unexpected EOF on engine stdout (exit_code=7)",
                        stderr_tail="crash at /private/secret/path",
                    )
                ),
                "engine_child_exit",
            ),
        ]

        for exc, expected_code in cases:
            with self.subTest(category=expected_code):
                eng = _ErrEngine(exc)
                with create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok) as srv:
                    st_oai, hdr_oai, doc_oai = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(st_oai, 503)
                    self.assertEqual(doc_oai["error"]["code"], expected_code)
                    self.assertEqual(doc_oai["error"]["reason"], expected_code)
                    self.assertEqual(hdr_oai.get("x-maya-error-reason"), expected_code)
                    self.assertNotIn("/secret/", doc_oai["error"]["message"])
                    self.assertNotIn("/private/", doc_oai["error"]["message"])

                    st_ant, hdr_ant, doc_ant = _post_json(
                        srv.bound_port,
                        "/v1/messages",
                        {"model": "qwen4moe", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    self.assertEqual(st_ant, 503)
                    self.assertEqual(doc_ant["error"]["code"], expected_code)
                    self.assertEqual(doc_ant["error"]["reason"], expected_code)
                    self.assertEqual(hdr_ant.get("x-maya-error-reason"), expected_code)

    def test_terminal_done_and_eof_generation_correlation(self) -> None:
        engine = EngineProcess(["unused"], parallel=1)
        proc_gen1 = SimpleNamespace(stdin=io.StringIO(), poll=lambda: 9, wait=lambda timeout=None: 9)
        proc_gen2 = SimpleNamespace(stdin=io.StringIO(), poll=lambda: None, wait=lambda timeout=None: None)
        engine._proc = proc_gen2
        engine._started = True
        engine._process_generation = 2
        engine.handshake = ReadyHandshake(4096, can_stop=True, can_pause=True, parallel=1)
        engine._free_slots.append(0)

        h2 = engine.generate(GenerationRequest([1, 2]))
        self.assertEqual(h2.generation, 2)
        self.assertEqual(engine.active_slot_count, 1)

        # Stale DONE from generation 1 must be ignored and MUST NOT retire generation 2's slot.
        engine._dispatch_line("DONE 1 stop", generation=1)
        self.assertFalse(h2.finished.is_set())
        self.assertEqual(engine.active_slot_count, 1)

        # Stale EOF from generation 1 must be ignored and MUST NOT fail generation 2's slot.
        engine._handle_unexpected_eof(proc_gen1, generation=1)
        self.assertFalse(engine._crashed)
        self.assertFalse(h2.finished.is_set())
        self.assertEqual(engine.active_slot_count, 1)

        # Matching generation 2 DONE retires slot and records correlated terminal metadata.
        engine._dispatch_line("DONE 1 stop", generation=2)
        self.assertTrue(h2.finished.is_set())
        self.assertEqual(h2.terminal_kind, "done")
        self.assertEqual(h2.terminal_generation, 2)
        self.assertEqual(engine.active_slot_count, 0)

    def _start_subprocess_engine(self, tmpdir: Path, mode: str, *, auto_restart: bool = False) -> tuple[EngineProcess, Path]:
        script_path = tmpdir / f"fake_engine_{mode}.py"
        script_path.write_text(_SUBPROCESS_ENGINE_SCRIPT, encoding="utf-8")
        state_file = tmpdir / f"state_{mode}.txt"
        eng = EngineProcess(
            [sys.executable, "-u", str(script_path), str(state_file), mode],
            auto_serve_flag=False,
            parallel=1,
            ready_timeout=10.0,
            auto_restart=auto_restart,
            max_restarts=2,
        )
        eng.start()
        return eng, state_file

    def _assert_two_healthy_text_calls(self, port: int) -> None:
        for i in range(2):
            st, _, doc = _post_json(
                port,
                "/v1/chat/completions",
                {
                    "model": "qwen4moe",
                    "messages": [{"role": "user", "content": f"healthy follow-up {i}"}],
                },
            )
            self.assertEqual(st, 200, doc)
            self.assertEqual(doc["choices"][0]["message"]["content"], "ok")

    def test_two_healthy_calls_after_long_generation(self) -> None:
        tok = SimpleTokenizer({10: "ok"})
        with tempfile.TemporaryDirectory(prefix="maya-v203-long-") as td:
            eng, _ = self._start_subprocess_engine(Path(td), "long_gen")
            try:
                srv = create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)
                # Cumulative duration (~0.40s) exceeds request_timeout (0.20s), but each
                # PP and TOK event refreshes inactivity so the long generation succeeds.
                srv.config.request_timeout = 0.20
                srv.config.first_progress_timeout = 1.0
                with srv:
                    st, _, doc = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "long"}]},
                    )
                    self.assertEqual(st, 200, doc)
                    self.assertEqual(doc["choices"][0]["message"]["content"], "okokokokok")
                    self._assert_two_healthy_text_calls(srv.bound_port)
            finally:
                eng.close()

    def test_two_healthy_calls_after_rejected_picture(self) -> None:
        tok = SimpleTokenizer({10: "ok"})
        png64 = base64.b64encode(_make_png(64, 64, (1, 2, 3))).decode("ascii")
        with tempfile.TemporaryDirectory(prefix="maya-v203-rej-") as td:
            eng, _ = self._start_subprocess_engine(Path(td), "reject_pic")
            try:
                with create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok) as srv:
                    st, hdr, doc = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {
                            "model": "qwen4moe",
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {"type": "text", "text": "bad pic"},
                                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png64}"}},
                                    ],
                                }
                            ],
                        },
                    )
                    self.assertEqual(st, 503, doc)
                    self.assertEqual(doc["error"]["code"], "engine_refusal")
                    self.assertEqual(hdr.get("x-maya-error-reason"), "engine_refusal")
                    self.assertTrue(eng.is_running)
                    self.assertEqual(eng.active_slot_count, 0)
                    self._assert_two_healthy_text_calls(srv.bound_port)
            finally:
                eng.close()

    def test_two_healthy_calls_after_cancelled_slot(self) -> None:
        tok = SimpleTokenizer({10: "ok"})
        with tempfile.TemporaryDirectory(prefix="maya-v203-cancel-") as td:
            eng, _ = self._start_subprocess_engine(Path(td), "cancel_slot")
            try:
                srv = create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)
                srv.config.request_timeout = 0.25
                srv.config.first_progress_timeout = 0.25
                with srv:
                    st, hdr, doc = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "stall then stop"}]},
                    )
                    self.assertEqual(st, 503, doc)
                    self.assertEqual(doc["error"]["code"], "generation_inactivity_timeout")
                    self.assertEqual(hdr.get("x-maya-error-reason"), "generation_inactivity_timeout")
                    self.assertEqual(eng.active_slot_count, 0)
                    self._assert_two_healthy_text_calls(srv.bound_port)
            finally:
                eng.close()

    def test_unretired_slot_never_reused_until_done(self) -> None:
        tok = SimpleTokenizer({10: "ok"})
        with tempfile.TemporaryDirectory(prefix="maya-v203-wedge-") as td:
            eng, state_file = self._start_subprocess_engine(Path(td), "wedge_then_done")
            try:
                srv = create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok)
                srv.config.request_timeout = 0.15
                srv.config.first_progress_timeout = 0.15
                srv.config.slot_timeout = 0.15
                with srv:
                    # First request times out and engine has NOT emitted DONE yet.
                    st1, _, doc1 = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "wedged"}]},
                    )
                    self.assertEqual(st1, 503, doc1)
                    self.assertEqual(doc1["error"]["code"], "generation_inactivity_timeout")
                    # Slot MUST remain occupied (unretired) before DONE arrives!
                    self.assertEqual(eng.active_slot_count, 1)

                    # Second request MUST fail with slot_busy_timeout rather than reusing the unretired slot!
                    st2, hdr2, doc2 = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "while wedged"}]},
                    )
                    self.assertEqual(st2, 503, doc2)
                    self.assertEqual(doc2["error"]["code"], "slot_busy_timeout")
                    self.assertEqual(hdr2.get("x-maya-error-reason"), "slot_busy_timeout")

                    # Now let the engine emit DONE; slot retires and two healthy calls succeed!
                    Path(str(state_file) + ".release").write_text("1", encoding="utf-8")
                    deadline = time.monotonic() + 3.0
                    while eng.active_slot_count > 0 and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertEqual(eng.active_slot_count, 0)
                    srv.config.request_timeout = 5.0
                    srv.config.first_progress_timeout = 5.0
                    srv.config.slot_timeout = 5.0
                    self._assert_two_healthy_text_calls(srv.bound_port)
            finally:
                eng.close()

    def test_two_healthy_calls_after_child_loss_and_recovery(self) -> None:
        tok = SimpleTokenizer({10: "ok"})
        with tempfile.TemporaryDirectory(prefix="maya-v203-crash-") as td:
            eng, _ = self._start_subprocess_engine(Path(td), "crash_once", auto_restart=True)
            try:
                with create_server(eng, host="127.0.0.1", port=0, model_id="qwen4moe", tokenizer=tok) as srv:
                    st1, hdr1, doc1 = _post_json(
                        srv.bound_port,
                        "/v1/chat/completions",
                        {"model": "qwen4moe", "messages": [{"role": "user", "content": "trigger crash"}]},
                    )
                    self.assertEqual(st1, 503, doc1)
                    self.assertEqual(doc1["error"]["code"], "engine_child_exit")
                    self.assertEqual(hdr1.get("x-maya-error-reason"), "engine_child_exit")
                    self.assertNotIn("/secret/", doc1["error"]["message"])
                    self.assertEqual(eng.active_slot_count, 0)

                    # Next two text calls auto-restart the child and succeed cleanly with HTTP 200!
                    self._assert_two_healthy_text_calls(srv.bound_port)
                    self.assertGreaterEqual(eng.restart_count, 1)
                    self.assertTrue(eng.is_running)
            finally:
                eng.close()


if __name__ == "__main__":
    unittest.main()
