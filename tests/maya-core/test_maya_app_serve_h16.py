# Spec: docs/maya-core/spec/test-runner.md
# SPDX-License-Identifier: Apache-2.0
"""Clean-room unit and live HTTP/1.1 integration tests for maya_app/serve/ (Task H16)."""

from __future__ import annotations

import http.client
import json
import os
import queue
import socket
import sys
import textwrap
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from maya_app.serve.loop_guard import BOS_ID, BOS_REPS
from maya_app.serve.http_server import _guard_bos_id
from maya_app.serve import (  # noqa: E402
    ACTION_CLOSE_THINKING,
    ACTION_PENALTY,
    ACTION_STOP,
    DEFAULT_P_MAX,
    HOLD_MAX,
    HOLD_MIN_RUN,
    LOOP_PENALTY,
    MAYA_LOOP_P_MAX_ENV,
    DoneStats,
    EngineCrashReport,
    EngineEvent,
    EngineProcess,
    GenerationRequest,
    LegacyEngineAdapter,
    LoopGuard,
    ReadyHandshake,
    ServeConfig,
    SimpleTokenizer,
    SlotHandle,
    create_server,
    detect_tool_loop,
    resolve_p_max,
    strip_harness_reminders,
)


# ---------------------------------------------------------------------------
# Subprocess mock engine script for live EngineProcess stdio protocol tests
# ---------------------------------------------------------------------------

MOCK_ENGINE_SCRIPT = textwrap.dedent(
    r"""
    import os
    import sys
    import threading
    import time

    mode = os.environ.get("MOCK_ENGINE_MODE", "multi")
    parallel = 1
    args = sys.argv[1:]
    for idx, a in enumerate(args):
        if a == "--parallel" and idx + 1 < len(args):
            parallel = max(1, int(args[idx + 1]))

    write_lock = threading.Lock()

    def send(line: str) -> None:
        with write_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    if mode == "legacy_no_stop":
        send("INFO engine_kind=ling arch=ling context=4096")
        send("READY 4096")
    else:
        send("NOTE mock engine booting")
        send(f"INFO engine=mock-1.0 engine_kind=qwen4moe context=8192 logprobs=20")
        if parallel > 1:
            send(f"READY 8192 stop pause multi={parallel}")
        else:
            send("READY 8192 stop pause")

    cancel_events = {}
    pause_events = {}
    workers = []
    state_lock = threading.Lock()
    slot_wire = (mode == "slot_prefix")

    def run_gen(rid, slot_id, max_new, prompt_ids, kv):
        ev = cancel_events[rid]
        p_ev = pause_events[rid]
        if mode == "crash_once":
            flag_file = os.environ.get("MOCK_CRASH_FLAG", "")
            if flag_file and not os.path.exists(flag_file):
                with open(flag_file, "w", encoding="utf-8") as fh:
                    fh.write("crashed\n")
                sys.stderr.write("mock fatal fault: simulated crash\n")
                sys.stderr.flush()
                os._exit(17)

        # Prompt progress
        if parallel > 1 and not slot_wire:
            send(f"PP {rid} {len(prompt_ids)} {len(prompt_ids)} 1.5 500.0 0")
        elif slot_wire:
            send(f"SLOT {slot_id} PP {len(prompt_ids)} {len(prompt_ids)} 1.5 500.0 0")
        else:
            send(f"PP {len(prompt_ids)} {len(prompt_ids)} 1.5 500.0 0")

        # Determine token sequence from first prompt id so sibling slots emit distinct tokens
        base = (prompt_ids[0] % 100) * 1000
        count = min(max_new, 20)
        generated = 0
        finish = "stop"
        delay = float(os.environ.get("MOCK_TOK_DELAY", "0.015"))
        for i in range(count):
            if ev.is_set() or p_ev.is_set():
                finish = "cancel"
                break
            tok = base + i + 10
            if slot_wire:
                send(f"SLOT {slot_id} TOK {tok}")
            elif parallel > 1:
                send(f"TOK {rid} {tok}")
            else:
                verb = "T" if (i % 2 == 0) else "TOK"
                send(f"{verb} {tok}")
            generated += 1
            if generated == 4:
                send("STAT tok_s=120.5 ms_tok=8.3")
            time.sleep(delay)

        if finish == "stop" and generated == max_new:
            finish = "length"

        if mode == "legacy_no_stop":
            send(f"DONE {generated} {len(prompt_ids)} 1.5 5.0 {finish}")
        elif slot_wire:
            send(f"SLOT {slot_id} DONE {generated} {len(prompt_ids)} 1.5 5.0 {finish} 0 0 0 0 0")
        elif parallel > 1:
            send(f"DONE {rid} {generated} {len(prompt_ids)} 1.5 5.0 {finish} 0 0 0 0 0")
        else:
            send(f"DONE {generated} {len(prompt_ids)} 1.5 5.0 {finish} 0 0 0 0 0")

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        explicit_slot = 0
        if parts[0] == "SLOT" and len(parts) >= 3:
            explicit_slot = int(parts[1])
            parts = parts[2:]
        verb = parts[0]
        if verb == "QUIT":
            with state_lock:
                for ev in cancel_events.values():
                    ev.set()
            break
        elif verb == "STOP":
            with state_lock:
                if len(parts) >= 2 and parts[1].isdigit():
                    target = int(parts[1])
                    if target in cancel_events:
                        cancel_events[target].set()
                else:
                    for ev in cancel_events.values():
                        ev.set()
        elif verb == "PAUSE":
            with state_lock:
                if len(parts) >= 2 and parts[1].isdigit():
                    target = int(parts[1])
                    if target in pause_events:
                        pause_events[target].set()
                else:
                    for ev in pause_events.values():
                        ev.set()
        elif verb == "GEN":
            max_new = int(parts[1])
            kv = {}
            for tok in parts[2:-1]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    kv[k] = v
            rid = int(kv.get("rid", "1"))
            prompt_ids = [int(x) for x in parts[-1].split(",") if x]
            with state_lock:
                cancel_events[rid] = threading.Event()
                pause_events[rid] = threading.Event()
            t = threading.Thread(
                target=run_gen,
                args=(rid, explicit_slot, max_new, prompt_ids, kv),
                daemon=True,
            )
            workers.append(t)
            t.start()

    for t in workers:
        t.join(timeout=2.0)
    """
)


# ---------------------------------------------------------------------------
# In-process mock EngineProcess for deterministic HTTP/1.1 integration tests
# ---------------------------------------------------------------------------


class InProcessMockEngine:
    """In-process mock implementing the ``EngineProcess`` contract for HTTP tests."""

    def __init__(
        self,
        *,
        parallel: int = 4,
        max_context: int = 8192,
        token_producer: Any = None,
        token_delay: float = 0.0,
    ) -> None:
        self.parallel = parallel
        self.max_context = max_context
        self.can_stop = True
        self.can_pause = True
        self.is_running = True
        self.info: dict[str, Any] = {"engine": "mock-inproc", "engine_kind": "qwen4moe"}
        self.stats: dict[str, Any] = {"tok_s": 250.0}
        self.restart_count = 0
        self.last_crash = None
        self._token_producer = token_producer
        self._token_delay = token_delay

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._free_slots = list(range(parallel))
        self._active: dict[int, SlotHandle] = {}
        self._next_rid = 1
        self._threads: list[threading.Thread] = []
        self.recorded_requests: list[GenerationRequest] = []
        self.stop_calls: list[int | None] = []

    @property
    def active_slot_count(self) -> int:
        with self._lock:
            return len(self._active)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_running else "stopped",
            "running": self.is_running,
            "max_context": self.max_context,
            "parallel": self.parallel,
            "active_slots": self.active_slot_count,
            "can_stop": self.can_stop,
            "can_pause": self.can_pause,
            "info": dict(self.info),
            "stats": dict(self.stats),
            "restart_count": self.restart_count,
            "last_crash": None,
        }

    def generate(
        self,
        req: GenerationRequest,
        *,
        slot_timeout: float | None = 30.0,
    ) -> SlotHandle:
        deadline = None if slot_timeout is None else (time.monotonic() + slot_timeout)
        with self._cond:
            while not self._free_slots:
                rem = None if deadline is None else (deadline - time.monotonic())
                if rem is not None and rem <= 0:
                    raise TimeoutError("all mock slots busy")
                self._cond.wait(timeout=0.1 if rem is None else min(0.1, rem))
            slot_id = self._free_slots.pop(0)
            rid = self._next_rid
            self._next_rid += 1
            handle = SlotHandle(self, slot_id=slot_id, rid=rid, prompt_tokens=len(req.prompt_ids))  # type: ignore[arg-type]
            self._active[rid] = handle
            self.recorded_requests.append(req)

        t = threading.Thread(
            target=self._run_slot,
            args=(handle, req),
            name=f"mock-slot-{rid}",
            daemon=True,
        )
        with self._lock:
            self._threads.append(t)
        t.start()
        return handle

    def _run_slot(self, handle: SlotHandle, req: GenerationRequest) -> None:
        try:
            tokens = (
                list(self._token_producer(req, handle))
                if self._token_producer is not None
                else [10, 11, 12, 2]
            )
            generated = 0
            finish = "stop"
            for tid in tokens:
                if handle.cancelled.is_set():
                    finish = "cancel"
                    break
                if generated >= req.max_new:
                    finish = "length"
                    break
                handle.generated_tokens += 1
                generated += 1
                handle.events.put(
                    EngineEvent(kind="tok", slot_id=handle.slot_id, rid=handle.rid, token_id=tid)
                )
                if tid == 2:
                    finish = "stop"
                    break
                if self._token_delay > 0:
                    # Sleep in small slices so STOP reacts immediately.
                    end = time.monotonic() + self._token_delay
                    while time.monotonic() < end:
                        if handle.cancelled.is_set():
                            break
                        time.sleep(min(0.005, max(0.0, end - time.monotonic())))
            else:
                if handle.cancelled.is_set():
                    finish = "cancel"
                elif generated >= req.max_new:
                    finish = "length"

            stats = DoneStats(
                generated=generated,
                prompt_tokens=len(req.prompt_ids),
                prompt_ms=1.0,
                decode_ms=2.0,
                finish=finish,
            )
            handle.done_stats = stats
            handle.events.put(
                EngineEvent(kind="done", slot_id=handle.slot_id, rid=handle.rid, done=stats)
            )
        finally:
            with self._cond:
                self._active.pop(handle.rid, None)
                if handle.slot_id not in self._free_slots:
                    self._free_slots.append(handle.slot_id)
                handle.finished.set()
                self._cond.notify_all()

    def stop(self, *, rid: int | None = None, slot_id: int | None = None) -> bool:
        with self._lock:
            self.stop_calls.append(rid)
            if rid is not None:
                h = self._active.get(rid)
                if h is not None:
                    h.cancelled.set()
                    return True
                return False
            for h in self._active.values():
                h.cancelled.set()
            return True

    def pause(self, *, rid: int | None = None, slot_id: int | None = None, keep: bool = False) -> bool:
        return self.stop(rid=rid, slot_id=slot_id)

    def close(self) -> None:
        self.stop()
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=2.0)


# ---------------------------------------------------------------------------
# Wire helpers for HTTP/1.1 raw socket & SSE parsing
# ---------------------------------------------------------------------------


def parse_openai_sse(raw: bytes) -> tuple[str, str, list[dict[str, Any]], bool]:
    """Parse OpenAI SSE body -> (answer_text, reasoning_text, chunks, saw_done)."""
    answer: list[str] = []
    reasoning: list[str] = []
    chunks: list[dict[str, Any]] = []
    saw_done = False
    for block in raw.decode("utf-8").split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                saw_done = True
                continue
            obj = json.loads(payload)
            chunks.append(obj)
            for ch in obj.get("choices", []):
                delta = ch.get("delta", {})
                if "content" in delta:
                    answer.append(delta["content"])
                if "reasoning_content" in delta:
                    reasoning.append(delta["reasoning_content"])
    return "".join(answer), "".join(reasoning), chunks, saw_done


def parse_anthropic_sse(raw: bytes) -> tuple[str, str, list[tuple[str, dict[str, Any]]]]:
    """Parse Anthropic SSE body -> (text, thinking, [(event_name, payload), ...])."""
    text_parts: list[str] = []
    think_parts: list[str] = []
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw.decode("utf-8").split("\n\n"):
        ev_name = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                ev_name = line[7:].strip()
            elif line.startswith("data: "):
                ev_data = line[6:].strip()
        if not ev_data:
            continue
        obj = json.loads(ev_data)
        events.append((ev_name, obj))
        if ev_name == "content_block_delta":
            delta = obj.get("delta", {})
            if delta.get("type") == "text_delta":
                text_parts.append(delta.get("text", ""))
            elif delta.get("type") == "thinking_delta":
                think_parts.append(delta.get("thinking", ""))
    return "".join(text_parts), "".join(think_parts), events


def read_raw_http_chunked_response(sock: socket.socket) -> tuple[bytes, bytes, list[int]]:
    """Read one HTTP/1.1 chunked response from a raw socket without closing it.

    Returns ``(header_bytes, decoded_body_bytes, chunk_sizes)``.
    """
    buf = bytearray()
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise EOFError("socket closed while reading headers")
        buf.extend(chunk)
    hdr_end = buf.index(b"\r\n\r\n") + 4
    headers = bytes(buf[:hdr_end])
    rest = bytearray(buf[hdr_end:])

    def _ensure(n: int) -> None:
        while len(rest) < n:
            more = sock.recv(4096)
            if not more:
                raise EOFError("socket closed mid-chunk")
            rest.extend(more)

    def _readline() -> bytes:
        while b"\r\n" not in rest:
            more = sock.recv(4096)
            if not more:
                raise EOFError("socket closed waiting for chunk size")
            rest.extend(more)
        idx = rest.index(b"\r\n") + 2
        line = bytes(rest[:idx])
        del rest[:idx]
        return line

    body = bytearray()
    sizes: list[int] = []
    while True:
        size_line = _readline().strip()
        size = int(size_line.split(b";", 1)[0], 16)
        sizes.append(size)
        if size == 0:
            # Consume final CRLF terminating chunked stream.
            _readline()
            break
        _ensure(size + 2)
        body.extend(rest[:size])
        del rest[: size + 2]
    return headers, bytes(body), sizes


# ---------------------------------------------------------------------------
# Test Suite 1: LoopGuard (4096-token cycles, smooth holdback, #2155, #2164)
# ---------------------------------------------------------------------------


class TestLoopGuardH16(unittest.TestCase):
    def test_default_p_max_is_4096_and_detects_4096_token_cycle(self) -> None:
        old = os.environ.pop(MAYA_LOOP_P_MAX_ENV, None)
        try:
            self.assertEqual(resolve_p_max(), DEFAULT_P_MAX)
            self.assertEqual(resolve_p_max(), 4096)

            guard = LoopGuard()
            self.assertEqual(guard.p_max, 4096)

            # Construct a 4096-token aperiodic block and repeat it 3 times.
            block = [10000 + i for i in range(4096)]
            triggered = None
            for rep in range(3):
                for tok in block:
                    res = guard.feed(tok)
                    if res.action is not None:
                        triggered = res.action
                        break
                if triggered is not None:
                    break

            self.assertIsNotNone(triggered)
            assert triggered is not None
            self.assertEqual(triggered.period, 4096)
            self.assertEqual(triggered.kind, ACTION_PENALTY)
            self.assertEqual(triggered.where, "answer")
            self.assertIsNotNone(triggered.penalty)
            assert triggered.penalty is not None
            self.assertAlmostEqual(triggered.penalty.penalty_repeat, LOOP_PENALTY)
            self.assertEqual(triggered.penalty.penalty_last_n, 4096)
        finally:
            if old is not None:
                os.environ[MAYA_LOOP_P_MAX_ENV] = old

    def test_maya_loop_p_max_env_override(self) -> None:
        old = os.environ.get(MAYA_LOOP_P_MAX_ENV)
        os.environ[MAYA_LOOP_P_MAX_ENV] = "128"
        try:
            self.assertEqual(resolve_p_max(), 128)
            guard = LoopGuard()
            self.assertEqual(guard.p_max, 128)

            # A 200-token cycle is above MAYA_LOOP_P_MAX=128 -> must not trigger.
            block_200 = [5000 + i for i in range(200)]
            for _ in range(3):
                for tok in block_200:
                    res = guard.feed(tok)
                    self.assertIsNone(res.action)

            # A 64-token cycle is within MAYA_LOOP_P_MAX=128 -> must trigger.
            block_64 = [9000 + i for i in range(64)]
            hit = None
            for _ in range(3):
                for tok in block_64:
                    res = guard.feed(tok)
                    if res.action is not None:
                        hit = res.action
                        break
                if hit is not None:
                    break
            self.assertIsNotNone(hit)
            assert hit is not None
            self.assertEqual(hit.period, 64)
        finally:
            if old is None:
                os.environ.pop(MAYA_LOOP_P_MAX_ENV, None)
            else:
                os.environ[MAYA_LOOP_P_MAX_ENV] = old

    def test_smooth_holdback_min_run_and_max(self) -> None:
        guard = LoopGuard(hold_min_run=HOLD_MIN_RUN, hold_max=HOLD_MAX)
        block = [200 + i for i in range(120)]

        # First copy: zero holdback, every token streams immediately.
        for tok in block:
            res = guard.feed(tok)
            self.assertEqual(res.held, 0)
            self.assertEqual(res.emitted, [tok])

        # Second copy: zero holdback for first HOLD_MIN_RUN - 1 tokens, then smooth
        # ramp up to HOLD_MAX; tokens past HOLD_MAX continue streaming smoothly.
        max_seen_held = 0
        streamed_after_cap = 0
        for idx, tok in enumerate(block):
            res = guard.feed(tok)
            if idx < HOLD_MIN_RUN - 1:
                self.assertEqual(res.held, 0)
                self.assertEqual(res.emitted, [tok])
            else:
                self.assertLessEqual(res.held, HOLD_MAX)
                max_seen_held = max(max_seen_held, res.held)
                if idx >= HOLD_MIN_RUN + HOLD_MAX:
                    streamed_after_cap += len(res.emitted)

        self.assertEqual(max_seen_held, HOLD_MAX)
        self.assertGreater(streamed_after_cap, 0)

        # Breaking the repeat immediately flushes all held-back tokens.
        res_break = guard.feed(999999)
        self.assertEqual(res_break.held, 0)
        self.assertGreater(len(res_break.emitted), 1)
        self.assertEqual(res_break.emitted[-1], 999999)

    def test_issue_2155_thinking_penalty_terminated_at_think_end(self) -> None:
        think_end_id = 4
        guard = LoopGuard(in_thinking=True, think_end=think_end_id)

        # Trigger a thinking-phase loop (period=32 needs MIN_SPAN_THINK=192 -> 6 copies).
        block = [300 + i for i in range(32)]
        loop_action = None
        for _ in range(7):
            for tok in block:
                res = guard.feed(tok)
                if res.action is not None:
                    loop_action = res.action
                    break
            if loop_action is not None:
                break

        self.assertIsNotNone(loop_action)
        assert loop_action is not None
        self.assertEqual(loop_action.kind, ACTION_PENALTY)
        self.assertEqual(loop_action.where, "thinking")
        self.assertIsNotNone(guard.penalty)
        assert guard.penalty is not None
        self.assertEqual(guard.penalty.origin, "thinking")
        self.assertIn("penalty_repeat", guard.active_sampling_overrides())

        # Emit one more normal thinking token, then </think> (think_end_id).
        mid = guard.feed(777)
        self.assertFalse(mid.split_answer)
        self.assertIsNotNone(guard.penalty)

        # #2155: hitting think_end MUST call split_answer and clear thinking penalty.
        boundary = guard.feed(think_end_id)
        self.assertTrue(boundary.split_answer)
        self.assertTrue(boundary.penalty_cleared)
        self.assertIn(think_end_id, boundary.emitted)
        self.assertFalse(guard.in_thinking)
        self.assertIsNone(guard.penalty)
        self.assertEqual(guard.active_sampling_overrides(), {})
        self.assertEqual(guard.penalties_cleared_at_think_end, 1)

        # Answer tokens now stream without thinking penalty and can still detect answer loops.
        ans_loop = None
        ans_block = [800 + i for i in range(40)]
        for _ in range(4):
            for tok in ans_block:
                res = guard.feed(tok)
                if res.action is not None:
                    ans_loop = res.action
                    break
            if ans_loop is not None:
                break
        self.assertIsNotNone(ans_loop)
        assert ans_loop is not None
        self.assertEqual(ans_loop.where, "answer")
        self.assertEqual(ans_loop.kind, ACTION_PENALTY)

        # Second answer loop escalates cleanly to ACTION_STOP.
        stop_act = None
        ans_block_2 = [1200 + i for i in range(40)]
        for _ in range(4):
            for tok in ans_block_2:
                res = guard.feed(tok)
                if res.action is not None:
                    stop_act = res.action
                    break
            if stop_act is not None:
                break
        self.assertIsNotNone(stop_act)
        assert stop_act is not None
        self.assertEqual(stop_act.kind, ACTION_STOP)

    def test_issue_2155_thinking_close_after_max_penalties(self) -> None:
        guard = LoopGuard(in_thinking=True, think_end=4, think_penalties=2)
        actions = []
        for idx in range(3):
            block = [4000 + idx * 100 + i for i in range(32)]
            for _ in range(7):
                hit = None
                for tok in block:
                    res = guard.feed(tok)
                    if res.action is not None:
                        hit = res.action
                        break
                if hit is not None:
                    actions.append(hit)
                    break

        self.assertEqual([a.kind for a in actions], [ACTION_PENALTY, ACTION_PENALTY, ACTION_CLOSE_THINKING])
        self.assertFalse(guard.in_thinking)
        self.assertIsNone(guard.penalty)

    def test_bos_loop_default_disabled(self) -> None:
        guard = LoopGuard()
        emitted: list[int] = []
        for _ in range(BOS_REPS + 4):
            res = guard.feed(BOS_ID)
            self.assertIsNone(res.action)
            emitted.extend(res.emitted)
        emitted.extend(guard.flush())
        self.assertEqual(emitted, [BOS_ID] * (BOS_REPS + 4))

    def test_bos_loop_holds_then_releases_below_threshold(self) -> None:
        guard = LoopGuard(bos_id=BOS_ID, bos_reps=BOS_REPS)
        prefix = [10, 11]
        emitted: list[int] = []
        for tok in prefix:
            emitted.extend(guard.feed(tok).emitted)
        self.assertEqual(emitted, prefix)
        for i in range(BOS_REPS - 1):
            res = guard.feed(BOS_ID)
            self.assertIsNone(res.action)
            self.assertEqual(res.emitted, [])
            self.assertEqual(guard.bos_run, i + 1)
        res = guard.feed(12)
        self.assertIsNone(res.action)
        self.assertEqual(guard.bos_run, 0)
        emitted.extend(res.emitted)
        emitted.extend(guard.flush())
        self.assertEqual(emitted, prefix + [BOS_ID] * (BOS_REPS - 1) + [12])

    def test_bos_loop_aborts_in_answer_and_thinking(self) -> None:
        for in_thinking in (False, True):
            guard = LoopGuard(in_thinking=in_thinking, think_end=4, bos_id=BOS_ID, bos_reps=BOS_REPS)
            emitted: list[int] = []
            emitted.extend(guard.feed(10).emitted)
            res = None
            for _ in range(BOS_REPS):
                res = guard.feed(BOS_ID)
                emitted.extend(res.emitted)
            assert res is not None
            self.assertIsNotNone(res.action)
            assert res.action is not None
            self.assertEqual(res.action.kind, ACTION_STOP)
            self.assertTrue(res.action.bos)
            self.assertEqual(res.action.drop, BOS_REPS)
            self.assertEqual(emitted, [10])
            self.assertEqual(guard.flush(), [])
            self.assertEqual(guard.history, [10])

    def test_bos_loop_split_answer_resets_run(self) -> None:
        guard = LoopGuard(in_thinking=True, think_end=4, bos_id=BOS_ID, bos_reps=BOS_REPS)
        for _ in range(BOS_REPS - 1):
            self.assertIsNone(guard.feed(BOS_ID).action)
        res = guard.feed(4)
        self.assertTrue(res.split_answer)
        self.assertEqual(guard.bos_run, 0)
        for _ in range(BOS_REPS - 1):
            self.assertIsNone(guard.feed(BOS_ID).action)

    def test_guard_bos_id_selection(self) -> None:
        class _Dialect:
            def __init__(self, name: str) -> None:
                self.name = name

        class _Tok:
            def __init__(self, bos_token_id: int | None) -> None:
                self.bos_token_id = bos_token_id

        class _Wrap:
            def __init__(self, inner: _Tok) -> None:
                self._tok = inner

        self.assertIsNone(_guard_bos_id(_Tok(0), _Dialect("qwen4moe")))
        self.assertIsNone(_guard_bos_id(_Tok(0), None))
        self.assertEqual(_guard_bos_id(_Tok(None), _Dialect("ds4")), BOS_ID)
        self.assertEqual(_guard_bos_id(_Tok(7), _Dialect("ds4")), 7)
        self.assertEqual(_guard_bos_id(_Wrap(_Tok(5)), _Dialect("ds4")), 5)

    def test_issue_2164_harness_reminder_stripping_and_tool_loop_detection(self) -> None:
        raw = (
            "<system-reminder>\nYou are in step 4 of 20. Stay concise.\n</system-reminder>\n"
            "[Step 4/20] [Clock: 14:22:05]\n"
            "Step 4 of 20\n"
            "Elapsed: 12.4s\n"
            "You have 16 steps remaining.\n"
            "[maya loop guard] repeated tool warning\n"
            "Warning: repeated tool call detected for read_file\n"
            "<repeated-tool-warning>Do not repeat read_file</repeated-tool-warning>\n"
            "File contents: alpha=1\n"
        )
        self.assertEqual(strip_harness_reminders(raw), "File contents: alpha=1")

        # OpenAI-style conversation with differing harness reminders on every turn,
        # plus a reminder-only user message that must NOT reset the loop window.
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": "Inspect config.toml"},
        ]
        for turn in range(1, 4):
            call_id = f"call_{turn}"
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "config.toml"}',
                            },
                        }
                    ],
                }
            )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": (
                        f"<system-reminder>Turn {turn} reminder</system-reminder>\n"
                        f"[Step {turn}/20]\n"
                        f"Warning: repeated tool call #{turn}\n"
                        "port = 8080\n"
                    ),
                }
            )
            if turn == 2:
                # Ephemeral reminder-only user turn must be ignored by #2164.
                messages.append(
                    {
                        "role": "user",
                        "content": "<system-reminder>Budget checkpoint</system-reminder>\n[Step 2/20]",
                    }
                )

        finding = detect_tool_loop(messages, min_repeats=3)
        self.assertTrue(finding.detected)
        self.assertEqual(finding.tool_name, "read_file")
        self.assertEqual(finding.repetitions, 3)

        # A substantive user message resets the loop window.
        messages.append({"role": "user", "content": "Now check server.py instead"})
        self.assertFalse(detect_tool_loop(messages, min_repeats=3).detected)

        # Anthropic-style tool_use / tool_result conversation with harness reminders.
        anth_msgs: list[dict[str, Any]] = [{"role": "user", "content": "Run status"}]
        for turn in range(1, 4):
            anth_msgs.append(
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": f"tu_{turn}",
                            "name": "git_status",
                            "input": {"short": True},
                        }
                    ],
                }
            )
            anth_msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": f"tu_{turn}",
                            "content": f"[Turn {turn}/15]\n<system-reminder>tick {turn}</system-reminder>\nclean",
                        }
                    ],
                }
            )
        anth_finding = detect_tool_loop(anth_msgs, min_repeats=3)
        self.assertTrue(anth_finding.detected)
        self.assertEqual(anth_finding.tool_name, "git_status")
        self.assertEqual(anth_finding.repetitions, 3)


# ---------------------------------------------------------------------------
# Test Suite 2: EngineProcess & LegacyEngineAdapter (real mock subprocess)
# ---------------------------------------------------------------------------


class TestEngineProcessH16(unittest.TestCase):
    def test_only_advancing_prefill_refreshes_idle_timeout(self) -> None:
        engine = InProcessMockEngine(parallel=1)
        handle = SlotHandle(engine, slot_id=0, rid=1, prompt_tokens=100)
        handle.first_progress_timeout = 600
        with patch("maya_app.serve.engine_process.time.monotonic", return_value=0) as clock:
            events = handle.iter_events(timeout=120)
            # Simulate queue polling without waiting hundreds of seconds.
            def poll(timeout):
                clock.return_value += timeout
                if clock.return_value in updates:
                    return EngineEvent(kind="pp", data={"read": updates[clock.return_value]})
                raise queue.Empty

            updates = {180: 10, 270: 20, 360: 20}
            with patch.object(handle.events, "get", side_effect=poll):
                for _ in range(3):
                    self.assertEqual(next(events).kind, "pp")
                with self.assertRaises(TimeoutError):
                    next(events)
                self.assertEqual(clock.return_value, 390)
            self.assertEqual(engine.stop_calls, [1])

    def test_single_slot_protocol_lifecycle_and_stat(self) -> None:
        notes: list[str] = []
        stats_seen: list[dict[str, Any]] = []
        with EngineProcess(
            [sys.executable, "-u", "-c", MOCK_ENGINE_SCRIPT],
            parallel=1,
            env={"MOCK_TOK_DELAY": "0.002"},
            on_note=notes.append,
            on_stat=stats_seen.append,
        ) as eng:
            self.assertEqual(eng.max_context, 8192)
            self.assertTrue(eng.can_stop)
            self.assertTrue(eng.can_pause)
            self.assertEqual(eng.info.get("engine_kind"), "qwen4moe")
            self.assertIn("mock engine booting", notes)

            handle = eng.generate(GenerationRequest(prompt_ids=[5, 6, 7], max_new=6))
            toks = []
            done = None
            for ev in handle.iter_events(timeout=5.0):
                if ev.kind == "tok":
                    toks.append(ev.token_id)
                elif ev.kind == "done":
                    done = ev.done

            self.assertEqual(toks, [5010, 5011, 5012, 5013, 5014, 5015])
            self.assertIsNotNone(done)
            assert done is not None
            self.assertEqual(done.generated, 6)
            self.assertEqual(done.finish, "length")
            self.assertTrue(stats_seen)
            self.assertAlmostEqual(float(eng.stats["tok_s"]), 120.5)

            # Test PAUSE on a longer request.
            h2 = eng.generate(GenerationRequest(prompt_ids=[9, 10], max_new=20))
            got = []
            for ev in h2.iter_events(timeout=5.0):
                if ev.kind == "tok":
                    got.append(ev.token_id)
                    if len(got) == 2:
                        h2.pause(keep=True)
                elif ev.kind == "done":
                    self.assertEqual(ev.done.finish if ev.done else "", "cancel")
            self.assertGreaterEqual(len(got), 2)
            self.assertLess(len(got), 20)

    def test_parallel_4_concurrent_and_isolated_stop_rid_and_slot_wire(self) -> None:
        for mode, slot_prefix in (("multi", False), ("slot_prefix", True)):
            with self.subTest(mode=mode):
                with EngineProcess(
                    [sys.executable, "-u", "-c", MOCK_ENGINE_SCRIPT],
                    parallel=4,
                    slot_prefix_wire=slot_prefix,
                    env={"MOCK_ENGINE_MODE": mode, "MOCK_TOK_DELAY": "0.015"},
                ) as eng:
                    self.assertEqual(eng.parallel, 4)
                    results: dict[int, tuple[list[int], str]] = {}
                    errors: list[BaseException] = []
                    barrier = threading.Barrier(4)

                    def _worker(idx: int) -> None:
                        try:
                            prompt_seed = idx + 1  # yields tokens (idx+1)*1000 + 10 + i
                            handle = eng.generate(
                                GenerationRequest(prompt_ids=[prompt_seed, 1, 2], max_new=12)
                            )
                            barrier.wait(timeout=5.0)
                            toks: list[int] = []
                            finish = ""
                            for ev in handle.iter_events(timeout=10.0):
                                if ev.kind == "tok" and ev.token_id is not None:
                                    toks.append(ev.token_id)
                                    # Cancel ONLY slot index 1 after 3 tokens.
                                    if idx == 1 and len(toks) == 3:
                                        handle.stop()
                                elif ev.kind == "done" and ev.done is not None:
                                    finish = ev.done.finish
                            results[idx] = (toks, finish)
                        except BaseException as exc:  # noqa: BLE001
                            errors.append(exc)

                    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join(timeout=10.0)

                    self.assertEqual(errors, [])
                    self.assertEqual(eng.active_slot_count, 0)

                    # Cancelled slot #1 stopped early with finish=="cancel".
                    toks_1, fin_1 = results[1]
                    self.assertEqual(fin_1, "cancel")
                    self.assertGreaterEqual(len(toks_1), 3)
                    self.assertLess(len(toks_1), 12)
                    self.assertTrue(all(2010 <= t < 2030 for t in toks_1))

                    # Sibling slots 0, 2, 3 finished completely with zero cross-talk.
                    for sib in (0, 2, 3):
                        toks_s, fin_s = results[sib]
                        base = (sib + 1) * 1000
                        expected = [base + 10 + i for i in range(12)]
                        self.assertEqual(toks_s, expected)
                        self.assertEqual(fin_s, "length")

    def test_crash_eof_reporting_and_auto_recovery(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            flag_path = os.path.join(tmpdir, "crashed.flag")
            crashes: list[EngineCrashReport] = []

            with EngineProcess(
                [sys.executable, "-u", "-c", MOCK_ENGINE_SCRIPT],
                parallel=1,
                auto_restart=True,
                max_restarts=2,
                env={
                    "MOCK_ENGINE_MODE": "crash_once",
                    "MOCK_CRASH_FLAG": flag_path,
                    "MOCK_TOK_DELAY": "0.002",
                },
                on_crash=crashes.append,
            ) as eng:
                h1 = eng.generate(GenerationRequest(prompt_ids=[7, 8], max_new=4))
                ev_kinds = [ev.kind for ev in h1.iter_events(timeout=5.0)]
                self.assertIn("crash", ev_kinds)
                self.assertEqual(len(crashes), 1)
                report = crashes[0]
                self.assertEqual(report.exit_code, 17)
                self.assertIn("simulated crash", report.stderr_tail)
                self.assertEqual(eng.health()["status"], "crashed")

                # Next generate() transparently auto-restarts and succeeds.
                h2 = eng.generate(GenerationRequest(prompt_ids=[3, 4], max_new=4))
                toks = [ev.token_id for ev in h2.iter_events(timeout=5.0) if ev.kind == "tok"]
                self.assertEqual(toks, [3010, 3011, 3012, 3013])
                self.assertEqual(eng.restart_count, 1)
                self.assertIsNotNone(eng.last_crash)
                assert eng.last_crash is not None
                self.assertTrue(eng.last_crash.recovered)
                self.assertEqual(eng.health()["status"], "ok")

    def test_legacy_engine_adapter(self) -> None:
        adapter = LegacyEngineAdapter(
            [sys.executable, "-u", "-c", MOCK_ENGINE_SCRIPT, "--max-context", "4096"],
            legacy_kind="ling",
            env={"MOCK_ENGINE_MODE": "legacy_no_stop", "MOCK_TOK_DELAY": "0.001"},
        )
        built = adapter.build_command()
        self.assertIn("--ctx", built)
        self.assertNotIn("--max-context", built)

        with adapter:
            self.assertEqual(adapter.max_context, 4096)
            self.assertFalse(adapter.can_stop)
            # Request includes maya-core-only extra keys; adapter filters them safely.
            req = GenerationRequest(
                prompt_ids=[2, 3],
                max_new=3,
                logprobs=5,
                extra_params={"ablate": 1, "cvec": 1},
            )
            line = adapter._format_request_line(req, rid=None, slot_id=0)
            self.assertNotIn("ablate=", line)
            self.assertNotIn("cvec=", line)
            self.assertNotIn("logprobs=", line)

            h = adapter.generate(req)
            toks = [ev.token_id for ev in h.iter_events(timeout=5.0) if ev.kind == "tok"]
            self.assertEqual(toks, [2010, 2011, 2012])


# ---------------------------------------------------------------------------
# Test Suite 3: Live HTTP/1.1 Server Integration Tests (bound to 127.0.0.1:0)
# ---------------------------------------------------------------------------


class TestMayaHTTPServerH16(unittest.TestCase):
    def _build_tokenizer(self) -> SimpleTokenizer:
        return SimpleTokenizer(
            vocab={
                10: "Hello",
                11: " ",
                12: "Maya",
                13: "!",
                20: "step",
                21: " ",
                22: "done",
                30: "Alpha",
                31: "Beta",
                32: "Gamma",
                33: "Delta",
            },
            eos_ids=(2,),
            think_end_id=4,
        )

    def test_stream_progress_and_stall_reuse(self) -> None:
        def produce(req, handle):
            if handle.rid == 1:
                time.sleep(0.25)  # Silent prefill exceeds the decode idle budget.
            elif handle.rid == 2:
                handle.events.put(EngineEvent(kind="tok", slot_id=0, rid=2, token_id=10))
                handle.cancelled.wait(3)
            return [10, 11, 12, 13, 2]

        engine = InProcessMockEngine(parallel=1, token_producer=produce, token_delay=0.06)
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=self._build_tokenizer())
        server.config.request_timeout = 0.15
        server.config.first_progress_timeout = 1.0
        self.addCleanup(engine.close)
        host, port = server.start_background()
        self.addCleanup(server.stop)
        conn = http.client.HTTPConnection(host, port, timeout=5)
        self.addCleanup(conn.close)
        payload = json.dumps({"messages": [{"role": "user", "content": "test"}], "stream": True})
        conn.connect()
        sock = conn.sock
        for rid in (1, 2, 3):
            with self.subTest(rid=rid):
                conn.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
                response = conn.getresponse()
                self.assertTrue(response.chunked)
                body = response.read()  # Raises IncompleteRead on missing final zero chunk.
                self.assertIs(conn.sock, sock)
                self.assertTrue(body.rstrip().endswith(b"data: [DONE]"))
                if rid == 2:
                    self.assertIn(b'"engine_error"', body)
                    self.assertIn(b"timed out", body)
                    self.assertEqual(engine.stop_calls, [2])
                else:
                    self.assertNotIn(b'"error"', body)
                    self.assertEqual(parse_openai_sse(body)[0], "Hello Maya!")
                self.assertEqual(engine.active_slot_count, 0)

    def test_http11_chunked_keepalive_reuse_and_endpoints(self) -> None:
        tok = self._build_tokenizer()
        engine = InProcessMockEngine(
            parallel=4,
            token_producer=lambda req, h: [10, 11, 12, 13, 2],
        )
        server = create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            model_id="maya-qwen4-test",
            tokenizer=tok,
        )
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                local_addrs: list[tuple[str, int]] = []

                # 1) GET /health (P1-06: minimal public health)
                conn.request("GET", "/health")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(body["status"], "ok")
                self.assertTrue(body["running"])
                self.assertNotIn("model", body)
                assert conn.sock is not None
                local_addrs.append(conn.sock.getsockname())

                # 2) GET /v1/models
                conn.request("GET", "/v1/models")
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertEqual(body["object"], "list")
                self.assertEqual(body["data"][0]["id"], "maya-qwen4-test")
                local_addrs.append(conn.sock.getsockname())

                # 3) POST /apply-template (#2015)
                tpl_req = json.dumps(
                    {
                        "messages": [
                            {"role": "system", "content": "Be brief."},
                            {"role": "user", "content": "Hi"},
                        ],
                        "add_generation_prompt": True,
                        "enable_thinking": False,
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/apply-template",
                    body=tpl_req,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(resp.status, 200)
                self.assertIn("<|im_start|>system\nBe brief.<|im_end|>\n", body["prompt"])
                self.assertTrue(body["prompt"].endswith("<|im_start|>assistant\n<think></think>\n"))
                local_addrs.append(conn.sock.getsockname())

                # 4) OpenAI POST /v1/chat/completions (streaming SSE, Transfer-Encoding: chunked)
                oai_stream_req = json.dumps(
                    {
                        "model": "maya-qwen4-test",
                        "messages": [{"role": "user", "content": "Say hi"}],
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=oai_stream_req,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Transfer-Encoding"), "chunked")
                self.assertIn("text/event-stream", resp.getheader("Content-Type") or "")
                raw_sse = resp.read()
                ans, _, chunks, saw_done = parse_openai_sse(raw_sse)
                self.assertEqual(ans, "Hello Maya!")
                self.assertTrue(saw_done)
                self.assertTrue(any("usage" in c for c in chunks))
                local_addrs.append(conn.sock.getsockname())

                # 5) Anthropic POST /v1/messages (streaming SSE, Transfer-Encoding: chunked)
                anth_stream_req = json.dumps(
                    {
                        "model": "maya-qwen4-test",
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "Say hi"}],
                        "stream": True,
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/messages",
                    body=anth_stream_req,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Transfer-Encoding"), "chunked")
                raw_anth = resp.read()
                text, _, events = parse_anthropic_sse(raw_anth)
                self.assertEqual(text, "Hello Maya!")
                ev_names = [e[0] for e in events]
                self.assertEqual(ev_names[0], "message_start")
                self.assertIn("content_block_start", ev_names)
                self.assertIn("content_block_delta", ev_names)
                self.assertIn("content_block_stop", ev_names)
                self.assertIn("message_delta", ev_names)
                self.assertEqual(ev_names[-1], "message_stop")
                local_addrs.append(conn.sock.getsockname())

                # 6) OpenAI POST /v1/chat/completions (non-streaming)
                oai_nonstream = json.dumps(
                    {
                        "model": "maya-qwen4-test",
                        "messages": [{"role": "user", "content": "Non stream"}],
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=oai_nonstream,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIsNotNone(resp.getheader("Content-Length"))
                oai_obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(oai_obj["choices"][0]["message"]["content"], "Hello Maya!")
                self.assertEqual(oai_obj["choices"][0]["finish_reason"], "stop")
                local_addrs.append(conn.sock.getsockname())

                # 7) Anthropic POST /v1/messages (non-streaming)
                anth_nonstream = json.dumps(
                    {
                        "model": "maya-qwen4-test",
                        "max_tokens": 32,
                        "system": "You are helpful.",
                        "messages": [{"role": "user", "content": "Non stream"}],
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/messages",
                    body=anth_nonstream,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertIsNotNone(resp.getheader("Content-Length"))
                anth_obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(anth_obj["type"], "message")
                self.assertEqual(anth_obj["content"][0]["text"], "Hello Maya!")
                self.assertEqual(anth_obj["stop_reason"], "end_turn")
                local_addrs.append(conn.sock.getsockname())

                # All 7 mixed requests MUST reuse the exact same persistent TCP socket!
                self.assertEqual(len(set(local_addrs)), 1, f"socket was not reused: {local_addrs}")
            finally:
                conn.close()

            # Raw socket verification of wire-level HTTP/1.1 Transfer-Encoding: chunked
            # framing and keep-alive reuse across two consecutive streaming requests.
            with socket.create_connection((host, port), timeout=10.0) as raw_sock:
                payload = json.dumps(
                    {
                        "model": "maya-qwen4-test",
                        "messages": [{"role": "user", "content": "wire check"}],
                        "stream": True,
                    }
                ).encode("utf-8")
                req_wire = (
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                    + b"Content-Type: application/json\r\n"
                    + f"Content-Length: {len(payload)}\r\n".encode("ascii")
                    + b"Connection: keep-alive\r\n\r\n"
                    + payload
                )
                for _ in range(2):
                    raw_sock.sendall(req_wire)
                    hdrs, decoded, sizes = read_raw_http_chunked_response(raw_sock)
                    self.assertIn(b"HTTP/1.1 200 OK", hdrs)
                    self.assertIn(b"Transfer-Encoding: chunked", hdrs)
                    self.assertEqual(sizes[-1], 0)
                    self.assertGreater(len(sizes), 2)
                    ans, _, _, saw_done = parse_openai_sse(decoded)
                    self.assertEqual(ans, "Hello Maya!")
                    self.assertTrue(saw_done)
        finally:
            server.stop()
            engine.close()

    def test_apply_template_tools_and_validation_2015(self) -> None:
        engine = InProcessMockEngine(parallel=1)
        server = create_server(engine, host="127.0.0.1", port=0)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=5.0)
            try:
                req = json.dumps(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": [{"type": "text", "text": "What is the weather?"}],
                            }
                        ],
                        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                        "add_generation_prompt": True,
                        "enable_thinking": True,
                    }
                ).encode("utf-8")
                conn.request("POST", "/apply-template", body=req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("<tools>", data["prompt"])
                self.assertIn("get_weather", data["prompt"])
                self.assertTrue(data["prompt"].endswith("<|im_start|>assistant\n<think>\n"))

                # Missing messages -> 400
                conn.request("POST", "/apply-template", body=b"{}", headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 400)
                resp.read()
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()

    def test_issue_2155_thinking_penalty_reset_end_to_end_http(self) -> None:
        # Build vocab covering a 32-token thinking loop + </think> (4) + clean answer tokens.
        vocab = {500 + i: f"t{i} " for i in range(32)}
        vocab.update({600: "Final", 601: " ", 602: "Answer"})
        tok = SimpleTokenizer(vocab=vocab, eos_ids=(2,), think_end_id=4)

        call_no = {"n": 0}
        loop_block = [500 + i for i in range(32)]

        def _producer(req: GenerationRequest, handle: SlotHandle) -> list[int]:
            call_no["n"] += 1
            if call_no["n"] == 1:
                # Segment 1: thinking loops 6x (32 * 6 = 192 >= MIN_SPAN_THINK) -> penalty.
                return loop_block * 7
            if call_no["n"] == 2:
                # Segment 2 (penalized thinking): emits one more thought then </think> (4) + extra.
                return [500, 4, 600, 601, 602, 2]
            # Segment 3 (post-split_answer, MUST have penalty cleared!): emits clean answer + EOS.
            return [600, 601, 602, 2]

        engine = InProcessMockEngine(parallel=2, token_producer=_producer)
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=tok)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                body = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Think then answer"}],
                        "enable_thinking": True,
                        "max_tokens": 512,
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=body,
                    headers={"Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(obj["choices"][0]["message"]["content"], "Final Answer")
                self.assertIn("reasoning_content", obj["choices"][0]["message"])

                # Verify #2155: 3 engine calls:
                # 1) clean thinking, 2) temporary thinking penalty, 3) clean answer (no penalty!).
                self.assertEqual(len(engine.recorded_requests), 3)
                self.assertIsNone(engine.recorded_requests[0].penalty_repeat)
                self.assertAlmostEqual(engine.recorded_requests[1].penalty_repeat or 0.0, LOOP_PENALTY)
                self.assertIsNone(engine.recorded_requests[2].penalty_repeat)
                self.assertIsNone(engine.recorded_requests[2].penalty_last_n)
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()

    def test_http_parallel_4_concurrent_and_isolated_cancel(self) -> None:
        tok = SimpleTokenizer(
            vocab={
                100: "S0-",
                101: "S1-",
                102: "S2-",
                103: "S3-",
                200: "a",
                201: "b",
                202: "c",
                203: "d",
                204: "e",
                205: "f",
            },
            eos_ids=(2,),
            think_end_id=4,
        )
        # Register tag markers so the mock producer identifies each client's stream.
        for tag in ("TAG0", "TAG1", "TAG2", "TAG3"):
            tok.register(tag)

        started_barrier = threading.Barrier(4)

        def _producer(req: GenerationRequest, handle: SlotHandle) -> list[int]:
            prompt_text = tok.decode(req.prompt_ids)
            slot_tag = 100
            for idx in range(4):
                if f"TAG{idx}" in prompt_text:
                    slot_tag = 100 + idx
                    break
            started_barrier.wait(timeout=5.0)
            return [slot_tag, 200, 201, 202, 203, 204, 205, 2]

        engine = InProcessMockEngine(
            parallel=4,
            token_producer=_producer,
            token_delay=0.025,
        )
        server = create_server(
            engine,  # type: ignore[arg-type]
            host="127.0.0.1",
            port=0,
            tokenizer=tok,
            enable_loop_guard=False,
        )
        try:
            host, port = server.start_background()
            outputs: dict[int, str] = {}
            done_flags: dict[int, bool] = {}
            errors: list[BaseException] = []

            def _client(idx: int) -> None:
                try:
                    if idx == 1:
                        # Cancel slot #1 mid-stream by abruptly closing its TCP socket.
                        with socket.create_connection((host, port), timeout=10.0) as s:
                            payload = json.dumps(
                                {
                                    "messages": [{"role": "user", "content": f"run TAG{idx}"}],
                                    "stream": True,
                                }
                            ).encode("utf-8")
                            s.sendall(
                                b"POST /v1/chat/completions HTTP/1.1\r\n"
                                + f"Host: 127.0.0.1:{port}\r\n".encode("ascii")
                                + b"Content-Type: application/json\r\n"
                                + f"Content-Length: {len(payload)}\r\n".encode("ascii")
                                + b"Connection: close\r\n\r\n"
                                + payload
                            )
                            # Wait until slot #1 is actively streaming content tokens
                            # (proving all 4 slots are running concurrently), then disconnect.
                            seen = bytearray()
                            while b"S1-" not in seen:
                                chunk = s.recv(1024)
                                if not chunk:
                                    break
                                seen.extend(chunk)
                            self.assertIn(b"200 OK", seen)
                            self.assertIn(b"S1-", seen)
                        outputs[idx] = "<cancelled>"
                        done_flags[idx] = False
                        return

                    conn = http.client.HTTPConnection(host, port, timeout=10.0)
                    try:
                        payload = json.dumps(
                            {
                                "messages": [{"role": "user", "content": f"run TAG{idx}"}],
                                "stream": True,
                            }
                        ).encode("utf-8")
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            body=payload,
                            headers={"Content-Type": "application/json"},
                        )
                        resp = conn.getresponse()
                        self.assertEqual(resp.status, 200)
                        raw = resp.read()
                        ans, _, _, saw_done = parse_openai_sse(raw)
                        outputs[idx] = ans
                        done_flags[idx] = saw_done
                    finally:
                        conn.close()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            threads = [threading.Thread(target=_client, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=15.0)

            self.assertEqual(errors, [])
            # Verify isolated STOP was issued for the cancelled request, while
            # sibling slots 0, 2, 3 all completed with 100% intact streams.
            self.assertTrue(len(engine.stop_calls) >= 1)
            for sib in (0, 2, 3):
                self.assertEqual(outputs[sib], f"S{sib}-abcdef")
                self.assertTrue(done_flags[sib])

            # Wait briefly for cancelled slot cleanup, then verify 0 active slots.
            deadline = time.monotonic() + 2.0
            while engine.active_slot_count > 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(engine.active_slot_count, 0)
        finally:
            server.stop()
            engine.close()

    def test_anthropic_thinking_and_stop_sequences_stream_and_nonstream(self) -> None:
        tok = SimpleTokenizer(
            vocab={
                10: "plan",
                11: " ",
                12: "ok",
                13: "Hello",
                14: " STOP",
                15: " trailing",
            },
            eos_ids=(2,),
            think_end_id=4,
        )
        engine = InProcessMockEngine(
            parallel=2,
            token_producer=lambda req, h: [10, 11, 12, 4, 13, 14, 15, 2],
        )
        server = create_server(engine, host="127.0.0.1", port=0, tokenizer=tok)  # type: ignore[arg-type]
        try:
            host, port = server.start_background()
            conn = http.client.HTTPConnection(host, port, timeout=10.0)
            try:
                # Non-streaming with thinking + stop_sequences
                req = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Think and stop"}],
                        "max_tokens": 64,
                        "thinking": {"type": "enabled", "budget_tokens": 32},
                        "stop_sequences": [" STOP"],
                        "stream": False,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/messages", body=req, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                obj = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(obj["stop_reason"], "stop_sequence")
                self.assertEqual(obj["stop_sequence"], " STOP")
                self.assertEqual(obj["content"][0], {"type": "thinking", "thinking": "plan ok"})
                self.assertEqual(obj["content"][1], {"type": "text", "text": "Hello"})

                # Streaming with thinking + stop_sequences on the same keep-alive socket
                req_s = json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Think and stop"}],
                        "max_tokens": 64,
                        "thinking": {"type": "enabled", "budget_tokens": 32},
                        "stop_sequences": [" STOP"],
                        "stream": True,
                    }
                ).encode("utf-8")
                conn.request("POST", "/v1/messages", body=req_s, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.getheader("Transfer-Encoding"), "chunked")
                text, thinking, events = parse_anthropic_sse(resp.read())
                self.assertEqual(thinking, "plan ok")
                self.assertEqual(text, "Hello")
                delta_evs = [p for n, p in events if n == "message_delta"]
                self.assertEqual(delta_evs[-1]["delta"]["stop_reason"], "stop_sequence")
                self.assertEqual(delta_evs[-1]["delta"]["stop_sequence"], " STOP")
            finally:
                conn.close()
        finally:
            server.stop()
            engine.close()


if __name__ == "__main__":
    unittest.main()
