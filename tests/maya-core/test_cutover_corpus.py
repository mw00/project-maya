#!/usr/bin/env python3
# Spec: docs/maya-core/spec/contract-gates.md
# SPDX-License-Identifier: Apache-2.0
"""Wave-4C PR H42a: Automated Cutover Functional Corpus & Alternating Bench Gate Tests.

Supports two execution modes:
  1. Deterministic CI / mock-engine mode (default under unittest / pytest):
     Exercises real maya_app.serve.EngineProcess, maya_app.serve.MayaHTTPServer,
     maya_app.chat dialects, maya_app.registry manifests, and a faithful
     subprocess mock engine matching maya-core/q4_serve.cpp across all 6 launch
     models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4) with zero weight files.
  2. Live-server / live-binary mode (CLI or environment variables):
     Run directly via:
       python3 tests/maya-core/test_cutover_corpus.py --live-url http://127.0.0.1:8080 --models qwen4moe
       python3 tests/maya-core/test_cutover_corpus.py --engine-bin ./build/maya-core --model-config cfg.json
     Or configure MAYA_CUTOVER_LIVE_URL / MAYA_CUTOVER_ENGINE_BIN / MAYA_CUTOVER_MODEL_CONFIG.

Covers all 7 cutover corpus categories plus full unit tests for
tools/cutover_bench_gate.py (ABBA/ABAB alternation and strict per-cell >= 100% gate).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import http.client
import io
import json
import os
import re
import socket
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cutover_bench_gate as BG  # noqa: E402
from maya_app import chat as maya_chat  # noqa: E402
from maya_app import cli as maya_cli  # noqa: E402
from maya_app import registry as maya_registry  # noqa: E402
from maya_app.serve import (  # noqa: E402
    EngineBusyError,
    EngineError,
    EngineProcess,
    GenerationRequest,
    MayaHTTPServer,
    SimpleTokenizer,
    SlotHandle,
    create_server,
)

LAUNCH_MODELS: Tuple[str, ...] = (
    "qwen4moe",
    "ik2",
    "nemochonk",
    "glm53",
    "ds4",
    "hy4",
)

CORPUS_CATEGORIES: Tuple[str, ...] = (
    "multi_slot",
    "late_errors",
    "client_cancel",
    "stop_boundaries",
    "malformed_oversized",
    "tight_vram",
    "followup_recovery",
)

# Dedicated vocabulary token IDs used by the deterministic mock engine and tokenizer.
VOCAB_PAD = 0
VOCAB_BOS = 1
VOCAB_EOS = 2
VOCAB_THINK_OPEN = 3
VOCAB_THINK_CLOSE = 4

# Sentinel trigger token IDs embedded in prompts during deterministic CI tests.
TOK_TRIG_LATE_BACKEND_ERR = 9001
TOK_TRIG_LATE_OOM = 9002
TOK_TRIG_LATE_INVALID_TOK = 9003
TOK_TRIG_TIGHT_VRAM_REFUSAL = 9004
TOK_TRIG_SLOW_STREAM = 9005
TOK_TRIG_STOP_SINGLE = 9006
TOK_TRIG_STOP_MULTI = 9007
TOK_TRIG_THINKING = 9008
TOK_TRIG_EOS_EARLY = 9009
TOK_TRIG_SLOT_ECHO = 9010
TOK_TRIG_FALSE_STOP_PREFIX = 9011
TOK_TRIG_LONG_GEN = 9012

# Output tokens emitted by the mock engine.
MOCK_VOCAB: Dict[int, str] = {
    VOCAB_PAD: "<pad>",
    VOCAB_BOS: "<bos>",
    VOCAB_EOS: "<|im_end|>",
    VOCAB_THINK_OPEN: "<think>",
    VOCAB_THINK_CLOSE: "</think>",
    100: "Canary",
    101: " ",
    102: "OK",
    103: "Alpha",
    104: "Beta",
    105: "<STOP>",
    106: "LEAKED",
    107: "<END",
    108: "_MARKER",
    109: ">",
    110: "_NORMAL",
    111: "step1",
    112: "step2",
    113: "Final",
    114: "Answer",
    115: "Short",
    116: "Reply",
    117: "AFTER_EOS",
    118: "tok",
    119: "S0:",
    120: "S1:",
    121: "S2:",
    122: "S3:",
    123: "A",
    124: "B",
    125: "C",
    126: "D",
    TOK_TRIG_LATE_BACKEND_ERR: "__TRIG_LATE_ERR__",
    TOK_TRIG_LATE_OOM: "__TRIG_LATE_OOM__",
    TOK_TRIG_LATE_INVALID_TOK: "__TRIG_LATE_INVALID__",
    TOK_TRIG_TIGHT_VRAM_REFUSAL: "__TRIG_VRAM_REFUSE__",
    TOK_TRIG_SLOW_STREAM: "__TRIG_SLOW__",
    TOK_TRIG_STOP_SINGLE: "__TRIG_STOP_SINGLE__",
    TOK_TRIG_STOP_MULTI: "__TRIG_STOP_MULTI__",
    TOK_TRIG_THINKING: "__TRIG_THINK__",
    TOK_TRIG_EOS_EARLY: "__TRIG_EOS__",
    TOK_TRIG_SLOT_ECHO: "__TRIG_SLOT_ECHO__",
    TOK_TRIG_FALSE_STOP_PREFIX: "__TRIG_FALSE_PREFIX__",
    TOK_TRIG_LONG_GEN: "__TRIG_LONG_GEN__",
}


_TRIGGER_TOKEN_RE = re.compile(r"__TRIG_[A-Z_]+__|[^\s<>|\]\[]+")


class CorpusTokenizer(SimpleTokenizer):
    """Reversible tokenizer that extracts sentinel triggers across all 6 chat dialects."""

    def encode(self, text: str) -> list[int]:
        if not text:
            return [VOCAB_BOS]
        tokens: list[int] = []
        with self._lock:
            for piece in _TRIGGER_TOKEN_RE.findall(text):
                if not piece:
                    continue
                tid = self._text_to_id.get(piece)
                if tid is None:
                    tid = self._next_id
                    self._next_id += 1
                    self._id_to_text[tid] = piece
                    self._text_to_id[piece] = tid
                tokens.append(tid)
        return tokens or [VOCAB_BOS]


def build_corpus_tokenizer() -> SimpleTokenizer:
    """Create a deterministic reversible tokenizer for CI corpus tests."""
    return CorpusTokenizer(
        vocab=dict(MOCK_VOCAB),
        eos_ids=(VOCAB_EOS,),
        think_end_id=VOCAB_THINK_CLOSE,
    )


def build_dialect_renderer(model_id: str) -> Callable[..., str]:
    """Return a template renderer backed by maya_app.chat.get_dialect(model_id)."""
    dialect = maya_chat.get_dialect(model_id)

    def _render(
        messages: Sequence[Mapping[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: Sequence[Mapping[str, Any]] | None = None,
        enable_thinking: bool | None = None,
        chat_template: str | None = None,
    ) -> str:
        kwargs: Dict[str, Any] = {}
        if enable_thinking is not None:
            kwargs["enable_thinking"] = enable_thinking
        return dialect.render(
            list(messages),
            tools=list(tools) if tools is not None else None,
            add_generation_prompt=add_generation_prompt,
            template_source=chat_template,
            **kwargs,
        )

    return _render


# ---------------------------------------------------------------------------
# Multi-token stop sequence holdback filter (clean-room streaming verifier)
# ---------------------------------------------------------------------------


class StopSequenceHoldback:
    """Streaming text holdback buffer that prevents leaking partial stop markers.

    Holds back the shortest trailing suffix that could be a prefix of any stop
    sequence so multi-token stop boundaries (for example '<END' + '_MARKER' + '>')
    never leak '<END' before the boundary completes.
    """

    def __init__(self, stop_sequences: Sequence[str]) -> None:
        self.stop_sequences: Tuple[str, ...] = tuple(s for s in stop_sequences if s)
        self._max_hold = max((len(s) - 1 for s in self.stop_sequences), default=0)
        self._buf: str = ""
        self.matched_stop: Optional[str] = None
        self.stopped: bool = False

    def feed(self, piece: str) -> str:
        """Feed one decoded piece and return safe-to-emit text."""
        if self.stopped or not piece:
            return ""
        self._buf += piece
        if not self.stop_sequences:
            out = self._buf
            self._buf = ""
            return out

        earliest_idx: Optional[int] = None
        earliest_seq: Optional[str] = None
        for seq in self.stop_sequences:
            idx = self._buf.find(seq)
            if idx != -1 and (earliest_idx is None or idx < earliest_idx):
                earliest_idx = idx
                earliest_seq = seq

        if earliest_idx is not None:
            out = self._buf[:earliest_idx]
            self._buf = ""
            self.matched_stop = earliest_seq
            self.stopped = True
            return out

        # Retain the longest suffix matching any proper prefix of a stop sequence.
        hold = 0
        max_check = min(len(self._buf), self._max_hold)
        for length in range(max_check, 0, -1):
            suffix = self._buf[-length:]
            if any(seq.startswith(suffix) for seq in self.stop_sequences):
                hold = length
                break

        emit_len = len(self._buf) - hold
        if emit_len <= 0:
            return ""
        out = self._buf[:emit_len]
        self._buf = self._buf[emit_len:]
        return out

    def flush(self) -> str:
        """Flush buffered text when generation ends without matching a stop sequence."""
        if self.stopped:
            self._buf = ""
            return ""
        out = self._buf
        self._buf = ""
        return out


# ---------------------------------------------------------------------------
# Faithful mock maya-core --serve engine matching q4_serve.cpp protocol
# ---------------------------------------------------------------------------

CORPUS_MOCK_ENGINE_SCRIPT = textwrap.dedent(
    r"""
    import math
    import os
    import sys
    import threading
    import time

    args = sys.argv[1:]
    parallel = 1
    max_context = int(os.environ.get("MOCK_MAX_CONTEXT", "2048"))
    model_id = os.environ.get("MOCK_MODEL_ID", "qwen4moe")
    vram_budget_mib = int(os.environ.get("MOCK_VRAM_BUDGET_MIB", "24576"))
    tok_delay = float(os.environ.get("MOCK_TOK_DELAY", "0.004"))
    slot_wire = os.environ.get("MOCK_SLOT_WIRE", "0") == "1"
    vocab_limit = 65536

    idx = 0
    while idx < len(args):
        a = args[idx]
        if a == "--parallel" and idx + 1 < len(args):
            parallel = max(1, int(args[idx + 1]))
            idx += 2
        elif a == "--max-context" and idx + 1 < len(args):
            max_context = max(64, int(args[idx + 1]))
            idx += 2
        elif a == "--model" and idx + 1 < len(args):
            model_id = args[idx + 1]
            idx += 2
        else:
            idx += 1

    # Tight-VRAM headroom clamping (simulating real memory planner clamping).
    clamped = 0
    if vram_budget_mib < 12288:
        max_context = min(max_context, 512)
        parallel = min(parallel, 2)
        clamped = 1

    write_lock = threading.Lock()
    state_lock = threading.Lock()
    active_by_rid = {}
    active_by_slot = {}
    cancel_events = {}
    pause_events = {}
    workers = []

    def send(line: str) -> None:
        with write_lock:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    vram_gb = vram_budget_mib / 1024.0
    send(
        f"INFO engine=maya-core-mock engine_kind={model_id} arch={model_id} "
        f"context={max_context} kv=q8_0 backend=mock vram_gb={vram_gb:.2f} "
        f"clamped_context={clamped} eos=2"
    )
    if parallel > 1:
        send(f"READY {max_context} stop pause multi={parallel}")
    else:
        send(f"READY {max_context} stop pause")

    def emit_prefix(rid, slot_id):
        if slot_wire:
            return f"SLOT {slot_id} "
        return ""

    def emit_err_done(rid, slot_id, n_gen, n_prompt, finish, msg):
        pref = emit_prefix(rid, slot_id)
        if parallel > 1 and not slot_wire and rid is not None:
            send(f"ERR {rid} {msg}")
            send(f"DONE {rid} {n_gen} {n_prompt} 0.8 1.2 {finish} 0 0 0 0 0")
        else:
            send(f"{pref}ERR {msg}")
            send(f"{pref}DONE {n_gen} {n_prompt} 0.8 1.2 {finish} 0 0 0 0 0")

    def emit_tok(rid, slot_id, tid):
        if slot_wire:
            send(f"SLOT {slot_id} TOK {tid}")
        elif parallel > 1 and rid is not None:
            send(f"TOK {rid} {tid}")
        else:
            send(f"T {tid}")

    def emit_done(rid, slot_id, n_gen, n_prompt, finish):
        if slot_wire:
            send(f"SLOT {slot_id} DONE {n_gen} {n_prompt} 1.0 2.0 {finish} 0 0 0 0 0")
        elif parallel > 1 and rid is not None:
            send(f"DONE {rid} {n_gen} {n_prompt} 1.0 2.0 {finish} 0 0 0 0 0")
        else:
            send(f"DONE {n_gen} {n_prompt} 1.0 2.0 {finish} 0 0 0 0 0")

    def release_slot(rid, slot_id):
        with state_lock:
            active_by_rid.pop(rid, None)
            if active_by_slot.get(slot_id) == rid:
                active_by_slot.pop(slot_id, None)
            cancel_events.pop(rid, None)
            pause_events.pop(rid, None)

    def run_gen(rid, slot_id, max_new, prompt_ids, kv, stop_ids):
        ev = cancel_events[rid]
        p_ev = pause_events[rid]
        n_prompt = len(prompt_ids)
        pset = set(prompt_ids)

        if 9004 in pset:
            release_slot(rid, slot_id)
            emit_err_done(
                rid, slot_id, 0, n_prompt, "cancel",
                "insufficient VRAM budget (available 2048 MiB, required 6144 MiB); "
                "reduce --max-context, lower --parallel, or enable --kv q8_0"
            )
            return

        if slot_wire:
            send(f"SLOT {slot_id} PP {n_prompt} {n_prompt} 1.0 1000.0 0")
        elif parallel > 1 and rid is not None:
            send(f"PP {rid} {n_prompt} {n_prompt} 1.0 1000.0 0")
        else:
            send(f"PP {n_prompt} {n_prompt} 1.0 1000.0 0")

        # Select deterministic token stream based on trigger sentinel or slot isolation.
        late_error = None
        step_sleep = tok_delay
        if 9001 in pset:
            seq = [103, 101, 104]
            late_error = "backend fault: simulated mid-stream device error"
        elif 9002 in pset:
            seq = [103, 101]
            late_error = "out of VRAM headroom during KV cache growth; reduce --max-context or --parallel"
        elif 9003 in pset:
            seq = [103, 101]
            late_error = "invalid token id -1 outside vocabulary [0, 65536)"
        elif 9005 in pset:
            seq = [118] * 40 + [2]
            step_sleep = max(0.025, tok_delay)
        elif 9006 in pset:
            seq = [103, 101, 104, 105, 106, 2]
        elif 9007 in pset:
            seq = [103, 101, 104, 107, 108, 109, 106, 2]
        elif 9011 in pset:
            seq = [103, 107, 110, 2]
        elif 9008 in pset:
            seq = [111, 101, 112, 4, 113, 101, 114, 2]
        elif 9009 in pset:
            seq = [115, 101, 116, 2, 117]
        elif 9012 in pset:
            seq = [118] * 64
        elif 9010 in pset:
            # Encode slot_id and prompt tag cleanly so any cross-slot bleed is caught.
            tag_tok = 123
            for cand in (123, 124, 125, 126):
                if cand in pset:
                    tag_tok = cand
                    break
            slot_tok = 119 + (slot_id % 4)
            seq = [slot_tok, tag_tok, tag_tok, tag_tok, 2]
            step_sleep = max(0.012, tok_delay)
        else:
            seq = [100, 101, 102, 2]

        generated = 0
        finish = "stop"
        for tid in seq:
            if generated >= max_new:
                finish = "length"
                break
            if ev.is_set() or p_ev.is_set():
                finish = "cancel"
                break
            emit_tok(rid, slot_id, tid)
            generated += 1
            if tid == 2 or tid in stop_ids:
                finish = "stop"
                break
            if step_sleep > 0:
                time.sleep(step_sleep)

        if late_error is not None and finish != "cancel":
            release_slot(rid, slot_id)
            emit_err_done(rid, slot_id, generated, n_prompt, "error", late_error)
            return

        if finish == "stop" and generated >= max_new and (not seq or seq[min(generated - 1, len(seq) - 1)] != 2):
            finish = "length"

        send(f"STAT tok_s=185.0 vram_gb={vram_gb:.2f} active_slots={len(active_by_rid)}")
        release_slot(rid, slot_id)
        emit_done(rid, slot_id, generated, n_prompt, finish)

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        explicit_wire_slot = None
        if parts[0] == "SLOT" and len(parts) >= 3:
            explicit_wire_slot = int(parts[1])
            parts = parts[2:]
        verb = parts[0]

        if verb == "QUIT":
            with state_lock:
                for ev in cancel_events.values():
                    ev.set()
            break

        if verb == "STOP":
            with state_lock:
                if len(parts) >= 2 and parts[1].isdigit():
                    target = int(parts[1])
                    if target in cancel_events:
                        cancel_events[target].set()
                else:
                    for ev in cancel_events.values():
                        ev.set()
            continue

        if verb == "PAUSE":
            with state_lock:
                if len(parts) >= 2 and parts[1].isdigit():
                    target = int(parts[1])
                    if target in pause_events:
                        pause_events[target].set()
                else:
                    for ev in pause_events.values():
                        ev.set()
            continue

        if verb != "GEN":
            send(f"ERR unknown command '{verb}'")
            continue

        # Parse GEN line matching q4_serve.cpp validation rules.
        if len(parts) < 3:
            emit_err_done(None, 0, 0, 0, "cancel", "GEN needs max_new and the prompt's ids")
            continue

        kv = {}
        parse_err = None
        for tok in parts[2:-1]:
            if "=" not in tok:
                parse_err = f"'{tok}' is not a key=value field"
                break
            k, v = tok.split("=", 1)
            kv[k] = v

        rid = None
        if "rid" in kv:
            try:
                rid = int(kv["rid"])
            except ValueError:
                parse_err = f"rid={kv['rid']}: invalid integer"
        elif parallel > 1 and not slot_wire:
            rid = 0

        if parse_err is not None:
            emit_err_done(rid, explicit_wire_slot or 0, 0, 0, "cancel", parse_err)
            continue

        # Parse prompt IDs.
        prompt_ids = []
        raw_ids = parts[-1].split(",")
        for idx_tok, item in enumerate(raw_ids, 1):
            try:
                val = int(item)
            except ValueError:
                parse_err = f"the prompt's ids: '{item}' (number {idx_tok} of the list) is not a token id"
                break
            if val < 0 or val >= vocab_limit:
                parse_err = f"the prompt's ids: token {val} out of vocabulary range [0, {vocab_limit})"
                break
            prompt_ids.append(val)
        if parse_err is not None:
            emit_err_done(rid, explicit_wire_slot or 0, 0, 0, "cancel", parse_err)
            continue

        # Parse max_new.
        try:
            max_new = int(parts[1])
        except ValueError:
            emit_err_done(rid, explicit_wire_slot or 0, 0, len(prompt_ids), "cancel",
                          f"max_new '{parts[1]}' is not a whole number")
            continue
        if max_new < 1:
            emit_err_done(rid, explicit_wire_slot or 0, 0, len(prompt_ids), "cancel",
                          f"max_new must be at least 1, not {max_new}")
            continue

        # Validate finite floats (temperature, top_p, min_p).
        for fkey in ("temperature", "top_p", "min_p"):
            if fkey in kv:
                try:
                    fv = float(kv[fkey])
                    if not math.isfinite(fv):
                        parse_err = f"{fkey}={kv[fkey]}: a finite number is needed"
                        break
                except ValueError:
                    parse_err = f"{fkey}={kv[fkey]}: a finite number is needed"
                    break
        if parse_err is not None:
            emit_err_done(rid, explicit_wire_slot or 0, 0, len(prompt_ids), "cancel", parse_err)
            continue

        # Exact q4_serve.cpp:1969 room check: len(ids) + max_new + 8 > max_context.
        if len(prompt_ids) + max_new + 8 > max_context:
            emit_err_done(
                rid, explicit_wire_slot or 0, 0, len(prompt_ids), "cancel",
                f"the prompt's {len(prompt_ids)} tokens and max_new {max_new} do not fit "
                f"the context of {max_context} positions with 8 kept"
            )
            continue

        # Parse stop_ids.
        stop_ids = set()
        if "stop_ids" in kv and kv["stop_ids"]:
            for s in kv["stop_ids"].split(","):
                if s.isdigit():
                    stop_ids.add(int(s))

        # Resolve slot pinning (slot=<N> or id_slot=<N> or wire SLOT <N>).
        requested_slot = explicit_wire_slot
        for skey in ("slot", "id_slot"):
            if skey in kv:
                try:
                    sv = int(kv[skey])
                except ValueError:
                    parse_err = f"{skey}={kv[skey]}: invalid integer"
                    break
                if sv != -1:
                    requested_slot = sv
        if parse_err is not None:
            emit_err_done(rid, 0, 0, len(prompt_ids), "cancel", parse_err)
            continue

        with state_lock:
            eff_rid = rid if rid is not None else 1
            if requested_slot is not None:
                if requested_slot < 0 or requested_slot >= parallel:
                    parse_err = f"slot {requested_slot} out of range [0, {parallel})"
                    chosen_slot = 0
                elif requested_slot in active_by_slot:
                    parse_err = f"slot {requested_slot} is busy"
                    chosen_slot = requested_slot
                else:
                    chosen_slot = requested_slot
            else:
                chosen_slot = None
                for cand in range(parallel):
                    if cand not in active_by_slot:
                        chosen_slot = cand
                        break
                if chosen_slot is None:
                    parse_err = f"all {parallel} slots are busy"
                    chosen_slot = 0

            if parse_err is None:
                active_by_rid[eff_rid] = chosen_slot
                active_by_slot[chosen_slot] = eff_rid
                cancel_events[eff_rid] = threading.Event()
                pause_events[eff_rid] = threading.Event()

        if parse_err is not None:
            emit_err_done(rid, chosen_slot, 0, len(prompt_ids), "cancel", parse_err)
            continue

        t = threading.Thread(
            target=run_gen,
            args=(eff_rid, chosen_slot, max_new, prompt_ids, kv, stop_ids),
            daemon=True,
        )
        workers.append(t)
        t.start()

    for t in workers:
        t.join(timeout=2.0)
    """
)


# ---------------------------------------------------------------------------
# HTTP / SSE client helpers (stdlib only, works for mock & live servers)
# ---------------------------------------------------------------------------


def _http_post_json(
    host: str,
    port: int,
    path: str,
    payload: Any,
    *,
    raw_body: Optional[bytes] = None,
    api_key: Optional[str] = None,
    timeout: float = 15.0,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        body = raw_body if raw_body is not None else json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, data
    finally:
        conn.close()


def _http_get_json(
    host: str,
    port: int,
    path: str,
    *,
    api_key: Optional[str] = None,
    timeout: float = 10.0,
) -> Tuple[int, Dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"Connection": "close"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


def _parse_sse_events(raw_bytes: bytes) -> List[Tuple[Optional[str], str]]:
    """Parse SSE text into a list of (event_name_or_None, data_str) tuples."""
    text = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n")
    events: List[Tuple[Optional[str], str]] = []
    cur_event: Optional[str] = None
    cur_data: List[str] = []
    for line in text.split("\n"):
        if line == "":
            if cur_data:
                events.append((cur_event, "\n".join(cur_data)))
            cur_event = None
            cur_data = []
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            cur_data.append(line[5:].strip())
    if cur_data:
        events.append((cur_event, "\n".join(cur_data)))
    return events


def _disconnect_mid_sse_stream(
    host: str,
    port: int,
    path: str,
    payload: Mapping[str, Any],
    *,
    api_key: Optional[str] = None,
    read_chunks: int = 2,
    timeout: float = 10.0,
) -> bytes:
    """Open a raw HTTP/1.1 streaming request, read initial chunks, then abruptly close TCP."""
    body = json.dumps(payload).encode("utf-8")
    req_lines = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if api_key:
        req_lines.append(f"Authorization: Bearer {api_key}")
    raw_req = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8") + body

    received = bytearray()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(raw_req)
        for _ in range(max(1, read_chunks)):
            chunk = sock.recv(1024)
            if not chunk:
                break
            received.extend(chunk)
        # Abrupt close without reading remainder of stream.
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
    return bytes(received)


# ---------------------------------------------------------------------------
# Dual-mode Cutover Corpus Harness (Mock CI + Live Server / Live Binary)
# ---------------------------------------------------------------------------


@dataclass
class CorpusCheckOutcome:
    """Result of one corpus category check for one model."""

    model: str
    category: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "category": self.category,
            "passed": self.passed,
            "detail": self.detail,
        }


class CutoverServerHarness:
    """Lifecycle wrapper for mock-engine, live-binary, or live-URL corpus targets."""

    def __init__(
        self,
        *,
        model_id: str = "qwen4moe",
        parallel: int = 4,
        max_context: int = 2048,
        vram_budget_mib: int = 24576,
        tok_delay: float = 0.004,
        slot_wire: bool = False,
        live_url: Optional[str] = None,
        engine_bin: Optional[Path] = None,
        model_path: Optional[Path] = None,
        api_key: Optional[str] = None,
        extra_engine_args: Sequence[str] = (),
    ) -> None:
        self.model_id = model_id
        self.parallel = parallel
        self.max_context = max_context
        self.vram_budget_mib = vram_budget_mib
        self.tok_delay = tok_delay
        self.slot_wire = slot_wire
        self.live_url = live_url
        self.engine_bin = engine_bin
        self.model_path = model_path
        self.api_key = api_key
        self.extra_engine_args = list(extra_engine_args)

        self._tmp_dir: Optional[tempfile.TemporaryDirectory[str]] = None
        self.engine: Optional[EngineProcess] = None
        self.server: Optional[MayaHTTPServer] = None
        self.host: str = "127.0.0.1"
        self.port: int = 0

    @property
    def is_live_url(self) -> bool:
        return bool(self.live_url)

    def start(self) -> "CutoverServerHarness":
        if self.live_url:
            parsed = urlsplit(self.live_url)
            self.host = parsed.hostname or "127.0.0.1"
            self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
            return self

        if self.engine_bin is not None:
            if self.model_path is None:
                raise ValueError("model_path is required when launching live engine_bin")
            cmd = [
                str(self.engine_bin),
                "--serve",
                "--model",
                str(self.model_path),
                "--max-context",
                str(self.max_context),
            ]
            if self.parallel > 1:
                cmd.extend(["--parallel", str(self.parallel)])
            cmd.extend(self.extra_engine_args)
            self.engine = EngineProcess(
                cmd,
                parallel=self.parallel,
                auto_serve_flag=False,
                ready_timeout=60.0,
            )
            self.engine.start()
            tokenizer = maya_cli._load_tokenizer_for_model(self.model_path)
        else:
            self._tmp_dir = tempfile.TemporaryDirectory(prefix=f"maya-corpus-{self.model_id}-")
            script_path = Path(self._tmp_dir.name) / "mock_engine.py"
            script_path.write_text(CORPUS_MOCK_ENGINE_SCRIPT, encoding="utf-8")
            env = {
                "MOCK_MODEL_ID": self.model_id,
                "MOCK_MAX_CONTEXT": str(self.max_context),
                "MOCK_VRAM_BUDGET_MIB": str(self.vram_budget_mib),
                "MOCK_TOK_DELAY": str(self.tok_delay),
                "MOCK_SLOT_WIRE": "1" if self.slot_wire else "0",
            }
            self.engine = EngineProcess(
                [sys.executable, str(script_path), "--model", self.model_id, "--max-context", str(self.max_context)],
                env=env,
                parallel=self.parallel,
                auto_serve_flag=True,
                slot_prefix_wire=self.slot_wire,
                ready_timeout=15.0,
            )
            self.engine.start()
            tokenizer = build_corpus_tokenizer()

        renderer = build_dialect_renderer(self.model_id)
        self.server = create_server(
            self.engine,
            host="127.0.0.1",
            port=0,
            model_id=self.model_id,
            tokenizer=tokenizer,
            enable_loop_guard=True,
            template_renderer=renderer,
            enable_web_ui=False,
            api_key=self.api_key,
        )
        self.host, self.port = self.server.start_background()
        return self

    def stop(self) -> None:
        if self.server is not None:
            self.server.stop()
            self.server = None
        if self.engine is not None:
            self.engine.close()
            self.engine = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def __enter__(self) -> "CutoverServerHarness":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()

    def wait_idle_slots(self, timeout: float = 5.0) -> bool:
        if self.engine is None:
            return True
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.engine.active_slot_count == 0:
                return True
            time.sleep(0.02)
        return self.engine.active_slot_count == 0

    def post_chat(self, payload: Any, *, raw_body: Optional[bytes] = None) -> Tuple[int, Dict[str, str], bytes]:
        return _http_post_json(
            self.host,
            self.port,
            "/v1/chat/completions",
            payload,
            raw_body=raw_body,
            api_key=self.api_key,
        )

    def post_messages(self, payload: Any, *, raw_body: Optional[bytes] = None) -> Tuple[int, Dict[str, str], bytes]:
        return _http_post_json(
            self.host,
            self.port,
            "/v1/messages",
            payload,
            raw_body=raw_body,
            api_key=self.api_key,
        )

    def get_health(self) -> Tuple[int, Dict[str, Any]]:
        return _http_get_json(self.host, self.port, "/health", api_key=self.api_key)

    def get_models(self) -> Tuple[int, Dict[str, Any]]:
        return _http_get_json(self.host, self.port, "/v1/models", api_key=self.api_key)


def run_corpus_against_target(harness: CutoverServerHarness) -> List[CorpusCheckOutcome]:
    """Execute core functional corpus checks against either mock or live HTTP targets."""
    outcomes: List[CorpusCheckOutcome] = []
    model = harness.model_id

    # 1. Sequential & concurrent multi-slot requests.
    try:
        st_h, health = harness.get_health()
        assert st_h == 200 and health.get("running") is True, f"unhealthy: {st_h} {health}"
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(
                    harness.post_chat,
                    {
                        "model": model,
                        "id_slot": idx,
                        "slot": idx,
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": f"hello slot {idx}"}],
                    },
                )
                for idx in range(4)
            ]
            for fut in futs:
                code, _, raw = fut.result(timeout=20.0)
                assert code == 200, f"expected 200, got {code}: {raw[:160]!r}"
                obj = json.loads(raw.decode("utf-8"))
                assert obj["choices"][0]["message"]["content"] is not None
        outcomes.append(CorpusCheckOutcome(model, "multi_slot", True, "4 concurrent requests ok"))
    except Exception as exc:  # noqa: BLE001
        outcomes.append(CorpusCheckOutcome(model, "multi_slot", False, str(exc)))

    # 2. Client cancel / disconnect & reconnect.
    try:
        prompt_text = "__TRIG_SLOW__" if not harness.is_live_url else "Count from 1 to 200 slowly."
        _disconnect_mid_sse_stream(
            harness.host,
            harness.port,
            "/v1/chat/completions",
            {
                "model": model,
                "stream": True,
                "max_tokens": 48,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": prompt_text}],
            },
            api_key=harness.api_key,
            read_chunks=2,
        )
        assert harness.wait_idle_slots(timeout=5.0), "slot wedged after client disconnect"
        code, _, raw = harness.post_chat(
            {
                "model": model,
                "max_tokens": 16,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "canary after cancel"}],
            }
        )
        assert code == 200, f"reconnect failed with {code}"
        outcomes.append(CorpusCheckOutcome(model, "client_cancel", True, "disconnect + reconnect ok"))
    except Exception as exc:  # noqa: BLE001
        outcomes.append(CorpusCheckOutcome(model, "client_cancel", False, str(exc)))

    # 3. Stop boundaries (stop sequence & max_tokens).
    try:
        stop_prompt = "__TRIG_STOP_SINGLE__" if not harness.is_live_url else "Output Alpha Beta <STOP> LEAKED"
        code, _, raw = harness.post_chat(
            {
                "model": model,
                "max_tokens": 16,
                "temperature": 0.0,
                "stop": ["<STOP>"],
                "messages": [{"role": "user", "content": stop_prompt}],
            }
        )
        assert code == 200, f"stop request failed: {code}"
        txt = json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"]
        assert "<STOP>" not in txt, f"stop marker leaked into output: {txt!r}"

        code2, _, raw2 = harness.post_chat(
            {
                "model": model,
                "max_tokens": 2,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "__TRIG_LONG_GEN__" if not harness.is_live_url else "Write an essay"}],
            }
        )
        assert code2 == 200
        obj2 = json.loads(raw2.decode("utf-8"))
        assert obj2["usage"]["completion_tokens"] <= 2
        outcomes.append(CorpusCheckOutcome(model, "stop_boundaries", True, "stop sequence + max_tokens ok"))
    except Exception as exc:  # noqa: BLE001
        outcomes.append(CorpusCheckOutcome(model, "stop_boundaries", False, str(exc)))

    # 4. Malformed & oversized inputs -> clean 4xx/503, never 500 or crash.
    try:
        code_bad, _, raw_bad = harness.post_chat(None, raw_body=b"{invalid json")
        assert code_bad == 400, f"expected 400 for invalid JSON, got {code_bad}"
        assert "error" in json.loads(raw_bad.decode("utf-8"))

        code_empty, _, _ = harness.post_chat({"model": model, "messages": []})
        assert code_empty == 400, f"expected 400 for empty messages, got {code_empty}"

        code_big, _, _ = harness.post_chat(
            {
                "model": model,
                "max_tokens": 99999999,
                "messages": [{"role": "user", "content": "oversized max_tokens"}],
            }
        )
        assert code_big in (400, 413, 422, 503), f"unexpected status {code_big} for oversized max_tokens"
        assert code_big != 500
        outcomes.append(CorpusCheckOutcome(model, "malformed_oversized", True, "rejected cleanly without 500"))
    except Exception as exc:  # noqa: BLE001
        outcomes.append(CorpusCheckOutcome(model, "malformed_oversized", False, str(exc)))

    # 5. Clean follow-up recovery after failures.
    try:
        code_ok, _, raw_ok = harness.post_chat(
            {
                "model": model,
                "max_tokens": 16,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": "final canary"}],
            }
        )
        assert code_ok == 200, f"follow-up failed with {code_ok}"
        obj_ok = json.loads(raw_ok.decode("utf-8"))
        assert obj_ok["choices"][0]["message"]["content"]
        outcomes.append(CorpusCheckOutcome(model, "followup_recovery", True, "healthy follow-up ok"))
    except Exception as exc:  # noqa: BLE001
        outcomes.append(CorpusCheckOutcome(model, "followup_recovery", False, str(exc)))

    return outcomes


# ---------------------------------------------------------------------------
# Unit Test Suite: All 6 Launch Models + 7 Cutover Corpus Categories
# ---------------------------------------------------------------------------


class TestCutoverModelRegistryAndDialects(unittest.TestCase):
    """Verify all 6 launch models load cleanly across registry, chat dialects, and HTTP."""

    def test_all_six_launch_models_manifests_and_dialects(self) -> None:
        reg = maya_registry.load_registry(REPO_ROOT / "models")
        loaded = set(reg.ids())
        for mid in LAUNCH_MODELS:
            self.assertIn(mid, loaded, f"launch model {mid} missing from models/ registry")
            manifest = reg.get(mid)
            self.assertEqual(manifest.id, mid)
            dialect = maya_chat.get_dialect(mid)
            rendered = dialect.render(
                [{"role": "user", "content": "hello"}],
                add_generation_prompt=True,
            )
            self.assertIsInstance(rendered, str)
            self.assertGreater(len(rendered), 0)

    def test_http_endpoints_across_all_six_launch_models(self) -> None:
        for mid in LAUNCH_MODELS:
            with CutoverServerHarness(model_id=mid, parallel=2, tok_delay=0.0) as h:
                st_h, health = h.get_health()
                self.assertEqual(st_h, 200)
                self.assertTrue(health["running"])
                self.assertNotIn("model", health)

                st_m, models_resp = h.get_models()
                self.assertEqual(st_m, 200)
                self.assertEqual(models_resp["data"][0]["id"], mid)

                code, _, raw = h.post_chat(
                    {
                        "model": mid,
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": "ping"}],
                    }
                )
                self.assertEqual(code, 200)
                obj = json.loads(raw.decode("utf-8"))
                self.assertEqual(obj["model"], mid)
                self.assertEqual(obj["choices"][0]["message"]["content"], "Canary OK")


class TestCorpusCategory1MultiSlot(unittest.TestCase):
    """Category 1: Sequential & interleaved multi-slot requests with zero cross-slot bleed."""

    def test_interleaved_parallel_4_explicit_slot_pinning_zero_contamination(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-slot-") as tmp:
            script = Path(tmp) / "mock_engine.py"
            script.write_text(CORPUS_MOCK_ENGINE_SCRIPT, encoding="utf-8")
            with EngineProcess(
                [sys.executable, str(script), "--model", "qwen4moe"],
                env={"MOCK_MODEL_ID": "qwen4moe", "MOCK_TOK_DELAY": "0.01"},
                parallel=4,
                ready_timeout=10.0,
            ) as eng:
                self.assertEqual(eng.parallel, 4)

                # Launch 4 concurrent interleaved requests with explicit slot=0..3 and distinct tags.
                slot_tags = {0: 123, 1: 124, 2: 125, 3: 126}
                handles: Dict[int, SlotHandle] = {}
                for slot_id, tag in slot_tags.items():
                    req = GenerationRequest(
                        prompt_ids=[TOK_TRIG_SLOT_ECHO, tag],
                        max_new=8,
                        temperature=0.0,
                        extra_params={"slot": slot_id, "id_slot": slot_id},
                    )
                    handles[slot_id] = eng.generate(req, slot_timeout=10.0)

                def _drain(h: SlotHandle) -> List[int]:
                    return [ev.token_id for ev in h.iter_events(timeout=10.0) if ev.kind == "tok" and ev.token_id is not None]

                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futs = {s: pool.submit(_drain, h) for s, h in handles.items()}
                    for slot_id, fut in futs.items():
                        toks = fut.result(timeout=10.0)
                        expected_slot_tok = 119 + slot_id
                        expected_tag = slot_tags[slot_id]
                        self.assertEqual(
                            toks,
                            [expected_slot_tok, expected_tag, expected_tag, expected_tag, VOCAB_EOS],
                            f"slot {slot_id} saw contaminated tokens: {toks}",
                        )

                # Out-of-range explicit slot must fail cleanly with ERR and never wedge engine.
                bad_h = eng.generate(
                    GenerationRequest(prompt_ids=[100], max_new=4, extra_params={"slot": 99}),
                    slot_timeout=5.0,
                )
                evs = list(bad_h.iter_events(timeout=5.0))
                self.assertTrue(any(e.kind == "err" and "out of range" in (e.error or "") for e in evs))
                self.assertEqual(eng.active_slot_count, 0)

    def test_slot_prefix_wire_and_http_interleaved_requests(self) -> None:
        with CutoverServerHarness(model_id="glm53", parallel=4, tok_delay=0.008, slot_wire=True) as h:
            tags = ["A", "B", "C", "D"]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = []
                for idx, tag in enumerate(tags):
                    futs.append(
                        pool.submit(
                            h.post_chat,
                            {
                                "model": "glm53",
                                "id_slot": idx,
                                "slot": idx,
                                "stream": (idx % 2 == 0),
                                "max_tokens": 12,
                                "temperature": 0.0,
                                "messages": [{"role": "user", "content": f"__TRIG_SLOT_ECHO__ {tag}"}],
                            },
                        )
                    )
                for idx, fut in enumerate(futs):
                    code, _, raw = fut.result(timeout=15.0)
                    self.assertEqual(code, 200)
                    tag = tags[idx]
                    if idx % 2 == 0:
                        sse = _parse_sse_events(raw)
                        pieces = []
                        for _, data in sse:
                            if data == "[DONE]":
                                continue
                            obj = json.loads(data)
                            pieces.append(obj["choices"][0]["delta"].get("content", ""))
                        text = "".join(pieces)
                    else:
                        text = json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"]
                    # Must contain ONLY this request's 3x tag and none of sibling tags.
                    self.assertIn(tag * 3, text, f"missing expected tag in {text!r}")
                    for other in tags:
                        if other != tag:
                            self.assertNotIn(other * 2, text, f"cross-slot leak of {other} in {text!r}")

            self.assertTrue(h.wait_idle_slots(timeout=5.0))


class TestCorpusCategory2LateErrors(unittest.TestCase):
    """Category 2: Mid-stream backend error / invalid token / OOM with clean framing & slot recovery."""

    def test_late_backend_error_openai_sse_and_nonstream(self) -> None:
        with CutoverServerHarness(model_id="qwen4moe", parallel=2, tok_delay=0.002) as h:
            # 2a. Streaming OpenAI SSE late backend fault.
            code, hdrs, raw = h.post_chat(
                {
                    "model": "qwen4moe",
                    "stream": True,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "__TRIG_LATE_ERR__"}],
                }
            )
            self.assertEqual(code, 200)
            self.assertIn("text/event-stream", hdrs.get("content-type", ""))
            events = _parse_sse_events(raw)
            self.assertEqual(events[-1][1], "[DONE]")
            deltas = []
            err_frames = []
            for _, data in events[:-1]:
                obj = json.loads(data)
                if "error" in obj:
                    err_frames.append(obj["error"])
                elif obj.get("choices"):
                    c = obj["choices"][0].get("delta", {}).get("content")
                    if c:
                        deltas.append(c)
            self.assertEqual("".join(deltas), "Alpha Beta")
            self.assertEqual(len(err_frames), 1)
            self.assertIn("backend fault", err_frames[0]["message"])
            self.assertTrue(h.wait_idle_slots(timeout=5.0))

            # 2b. Non-streaming JSON late OOM error -> structured 503 error, never 500.
            code_ns, _, raw_ns = h.post_chat(
                {
                    "model": "qwen4moe",
                    "stream": False,
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "__TRIG_LATE_OOM__"}],
                }
            )
            self.assertEqual(code_ns, 503)
            err_obj = json.loads(raw_ns.decode("utf-8"))
            self.assertIn("VRAM headroom", err_obj["error"]["message"])
            self.assertTrue(h.wait_idle_slots(timeout=5.0))

    def test_late_invalid_token_anthropic_sse_and_sibling_isolation(self) -> None:
        with CutoverServerHarness(model_id="ds4", parallel=4, tok_delay=0.006) as h:
            # Run a failing Anthropic stream concurrently with a healthy OpenAI sibling.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_bad = pool.submit(
                    h.post_messages,
                    {
                        "model": "ds4",
                        "stream": True,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "__TRIG_LATE_INVALID__"}],
                    },
                )
                fut_good = pool.submit(
                    h.post_chat,
                    {
                        "model": "ds4",
                        "stream": False,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "__TRIG_SLOT_ECHO__ B"}],
                    },
                )

                code_bad, _, raw_bad = fut_bad.result(timeout=15.0)
                code_good, _, raw_good = fut_good.result(timeout=15.0)

            self.assertEqual(code_bad, 200)
            ant_events = _parse_sse_events(raw_bad)
            err_ev = [json.loads(d) for ev, d in ant_events if ev == "error"]
            self.assertEqual(len(err_ev), 1)
            self.assertIn("invalid token id", err_ev[0]["error"]["message"])

            self.assertEqual(code_good, 200)
            good_txt = json.loads(raw_good.decode("utf-8"))["choices"][0]["message"]["content"]
            self.assertIn("BBB", good_txt)
            self.assertTrue(h.wait_idle_slots(timeout=5.0))


class TestCorpusCategory3ClientCancelAndReconnect(unittest.TestCase):
    """Category 3: Mid-stream client cancel / TCP disconnect and immediate clean reconnect."""

    def test_midstream_tcp_disconnect_releases_slot_and_reconnect_succeeds(self) -> None:
        with CutoverServerHarness(model_id="ik2", parallel=2, tok_delay=0.025) as h:
            partial = _disconnect_mid_sse_stream(
                h.host,
                h.port,
                "/v1/chat/completions",
                {
                    "model": "ik2",
                    "stream": True,
                    "max_tokens": 40,
                    "messages": [{"role": "user", "content": "__TRIG_SLOW__"}],
                },
                read_chunks=2,
            )
            self.assertIn(b"200", partial)
            self.assertTrue(h.wait_idle_slots(timeout=5.0), "engine slot remained wedged after TCP disconnect")

            # Immediate reconnect must succeed cleanly.
            code, _, raw = h.post_chat(
                {
                    "model": "ik2",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "reconnect canary"}],
                }
            )
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"], "Canary OK")

    def test_concurrent_disconnect_preserves_siblings_and_repeated_stop_cycles(self) -> None:
        with CutoverServerHarness(model_id="nemochonk", parallel=4, tok_delay=0.02) as h:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                fut_disc = pool.submit(
                    _disconnect_mid_sse_stream,
                    h.host,
                    h.port,
                    "/v1/chat/completions",
                    {
                        "model": "nemochonk",
                        "stream": True,
                        "max_tokens": 40,
                        "messages": [{"role": "user", "content": "__TRIG_SLOW__"}],
                    },
                    read_chunks=2,
                )
                sib_futs = [
                    pool.submit(
                        h.post_chat,
                        {
                            "model": "nemochonk",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": f"__TRIG_SLOT_ECHO__ {tag}"}],
                        },
                    )
                    for tag in ("A", "B", "C")
                ]
                fut_disc.result(timeout=15.0)
                for tag, sf in zip(("A", "B", "C"), sib_futs):
                    code, _, raw = sf.result(timeout=15.0)
                    self.assertEqual(code, 200)
                    self.assertIn(tag * 3, json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"])

            self.assertTrue(h.wait_idle_slots(timeout=5.0))

            # Repeated EngineProcess SlotHandle.stop() cycles must leak 0 slots.
            assert h.engine is not None
            for _ in range(4):
                sh = h.engine.generate(GenerationRequest(prompt_ids=[TOK_TRIG_SLOW_STREAM], max_new=40))
                got_one = False
                for ev in sh.iter_events(timeout=5.0):
                    if ev.kind == "tok":
                        got_one = True
                        sh.stop()
                        break
                self.assertTrue(got_one)
                self.assertTrue(sh.finished.wait(timeout=5.0))
            self.assertEqual(h.engine.active_slot_count, 0)


class TestCorpusCategory4StopBoundaries(unittest.TestCase):
    """Category 4: Stop sequences, multi-token boundaries, max_tokens, EOS, and thinking-end."""

    def test_single_token_stop_sequence_openai_and_anthropic(self) -> None:
        with CutoverServerHarness(model_id="hy4", parallel=2, tok_delay=0.0) as h:
            # OpenAI non-streaming + streaming.
            for stream in (False, True):
                code, _, raw = h.post_chat(
                    {
                        "model": "hy4",
                        "stream": stream,
                        "max_tokens": 16,
                        "stop": ["<STOP>"],
                        "messages": [{"role": "user", "content": "__TRIG_STOP_SINGLE__"}],
                    }
                )
                self.assertEqual(code, 200)
                if not stream:
                    obj = json.loads(raw.decode("utf-8"))
                    self.assertEqual(obj["choices"][0]["message"]["content"], "Alpha Beta")
                    self.assertEqual(obj["choices"][0]["finish_reason"], "stop")
                else:
                    events = _parse_sse_events(raw)
                    text = "".join(
                        json.loads(d)["choices"][0]["delta"].get("content", "")
                        for _, d in events
                        if d != "[DONE]" and json.loads(d).get("choices")
                    )
                    self.assertEqual(text, "Alpha Beta")
                    self.assertNotIn("<STOP>", text)
                    self.assertNotIn("LEAKED", text)

            # Anthropic stop_sequences.
            code_a, _, raw_a = h.post_messages(
                {
                    "model": "hy4",
                    "max_tokens": 16,
                    "stop_sequences": ["<STOP>"],
                    "messages": [{"role": "user", "content": "__TRIG_STOP_SINGLE__"}],
                }
            )
            self.assertEqual(code_a, 200)
            a_obj = json.loads(raw_a.decode("utf-8"))
            self.assertEqual(a_obj["stop_reason"], "stop_sequence")
            self.assertEqual(a_obj["stop_sequence"], "<STOP>")
            self.assertEqual(a_obj["content"][0]["text"], "Alpha Beta")

    def test_multi_token_stop_boundary_holdback_zero_partial_leak(self) -> None:
        tok = build_corpus_tokenizer()
        with CutoverServerHarness(model_id="qwen4moe", parallel=2, tok_delay=0.0) as h:
            assert h.engine is not None
            # Stream spanning 3 tokens: "<END" + "_MARKER" + ">" followed by "LEAKED".
            sh = h.engine.generate(GenerationRequest(prompt_ids=[TOK_TRIG_STOP_MULTI], max_new=16))
            filt = StopSequenceHoldback(["<END_MARKER>"])
            emitted_chunks: List[str] = []
            for ev in sh.iter_events(timeout=10.0):
                if ev.kind == "tok" and ev.token_id is not None and ev.token_id != VOCAB_EOS:
                    chunk = filt.feed(tok.decode_token(ev.token_id))
                    if chunk:
                        emitted_chunks.append(chunk)
                    if filt.stopped:
                        sh.stop()
                        break
            emitted_chunks.append(filt.flush())
            final_text = "".join(emitted_chunks)
            self.assertTrue(filt.stopped)
            self.assertEqual(filt.matched_stop, "<END_MARKER>")
            self.assertEqual(final_text, "Alpha Beta")
            self.assertNotIn("<END", final_text)
            self.assertNotIn("LEAKED", final_text)
            self.assertTrue(h.wait_idle_slots(timeout=5.0))

            # False prefix ("<END" + "_NORMAL") must NOT be dropped on flush!
            sh2 = h.engine.generate(GenerationRequest(prompt_ids=[TOK_TRIG_FALSE_STOP_PREFIX], max_new=16))
            filt2 = StopSequenceHoldback(["<END_MARKER>"])
            out2: List[str] = []
            for ev in sh2.iter_events(timeout=10.0):
                if ev.kind == "tok" and ev.token_id is not None and ev.token_id != VOCAB_EOS:
                    c = filt2.feed(tok.decode_token(ev.token_id))
                    if c:
                        out2.append(c)
            out2.append(filt2.flush())
            self.assertFalse(filt2.stopped)
            self.assertEqual("".join(out2), "Alpha<END_NORMAL")

    def test_max_tokens_eos_and_thinking_end_boundaries(self) -> None:
        with CutoverServerHarness(model_id="glm53", parallel=2, tok_delay=0.0) as h:
            # 4c. max_tokens boundary -> finish_reason == "length" / "max_tokens".
            code_l, _, raw_l = h.post_chat(
                {
                    "model": "glm53",
                    "max_tokens": 3,
                    "messages": [{"role": "user", "content": "__TRIG_LONG_GEN__"}],
                }
            )
            self.assertEqual(code_l, 200)
            obj_l = json.loads(raw_l.decode("utf-8"))
            self.assertEqual(obj_l["choices"][0]["finish_reason"], "length")
            self.assertEqual(obj_l["usage"]["completion_tokens"], 3)

            # 4d. EOS boundary -> stops cleanly without leaking EOS or trailing tokens.
            code_e, _, raw_e = h.post_chat(
                {
                    "model": "glm53",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "__TRIG_EOS__"}],
                }
            )
            self.assertEqual(code_e, 200)
            obj_e = json.loads(raw_e.decode("utf-8"))
            self.assertEqual(obj_e["choices"][0]["message"]["content"], "Short Reply")
            self.assertEqual(obj_e["choices"][0]["finish_reason"], "stop")

            # 4e. Thinking-end boundary across OpenAI and Anthropic without leaking </think>.
            code_t, _, raw_t = h.post_chat(
                {
                    "model": "glm53",
                    "max_tokens": 16,
                    "enable_thinking": True,
                    "messages": [{"role": "user", "content": "__TRIG_THINK__"}],
                }
            )
            self.assertEqual(code_t, 200)
            msg_t = json.loads(raw_t.decode("utf-8"))["choices"][0]["message"]
            self.assertEqual(msg_t["reasoning_content"], "step1 step2")
            self.assertEqual(msg_t["content"], "Final Answer")
            self.assertNotIn("</think>", msg_t["reasoning_content"])
            self.assertNotIn("</think>", msg_t["content"])

            code_at, _, raw_at = h.post_messages(
                {
                    "model": "glm53",
                    "stream": True,
                    "max_tokens": 16,
                    "thinking": {"type": "enabled", "budget_tokens": 16},
                    "messages": [{"role": "user", "content": "__TRIG_THINK__"}],
                }
            )
            self.assertEqual(code_at, 200)
            ant_ev = _parse_sse_events(raw_at)
            think_parts = []
            text_parts = []
            for ev_name, data in ant_ev:
                if ev_name == "content_block_delta":
                    delta = json.loads(data)["delta"]
                    if delta["type"] == "thinking_delta":
                        think_parts.append(delta["thinking"])
                    elif delta["type"] == "text_delta":
                        text_parts.append(delta["text"])
            self.assertEqual("".join(think_parts), "step1 step2")
            self.assertEqual("".join(text_parts), "Final Answer")


class TestCorpusCategory5MalformedAndOversizedInputs(unittest.TestCase):
    """Category 5: Malformed JSON, missing fields, negative/huge max_tokens, context overflow."""

    def test_http_malformed_and_oversized_never_500_or_crash(self) -> None:
        with CutoverServerHarness(model_id="qwen4moe", parallel=2, max_context=128, tok_delay=0.0) as h:
            # Invalid JSON body -> 400.
            st, _, raw = h.post_chat(None, raw_body=b"{not valid json")
            self.assertEqual(st, 400)
            self.assertIn("error", json.loads(raw.decode("utf-8")))

            # Empty body -> 400.
            st_e, _, _ = h.post_chat(None, raw_body=b"")
            self.assertEqual(st_e, 400)

            # Non-object JSON -> 400.
            st_arr, _, _ = h.post_chat(None, raw_body=b"[1, 2, 3]")
            self.assertEqual(st_arr, 400)

            # Missing messages / empty messages -> 400.
            st_miss, _, _ = h.post_chat({"model": "qwen4moe"})
            self.assertEqual(st_miss, 400)
            st_empty, _, _ = h.post_chat({"model": "qwen4moe", "messages": []})
            self.assertEqual(st_empty, 400)

            # Non-integer max_tokens -> 400.
            st_bad_mt, _, _ = h.post_chat(
                {"model": "qwen4moe", "max_tokens": "not_an_int", "messages": [{"role": "user", "content": "hi"}]}
            )
            self.assertEqual(st_bad_mt, 400)

            # Huge max_tokens exceeding context window -> clean refusal, never 500.
            st_huge, _, raw_huge = h.post_chat(
                {"model": "qwen4moe", "max_tokens": 9999999, "messages": [{"role": "user", "content": "hi"}]}
            )
            self.assertIn(st_huge, (400, 413, 503))
            self.assertNotEqual(st_huge, 500)
            self.assertIn("error", json.loads(raw_huge.decode("utf-8")))

            # Prompt exceeding max_context (128 tokens) -> clean refusal, never 500 or crash.
            oversized_prompt = " ".join(f"w{i}" for i in range(180))
            st_over, _, raw_over = h.post_chat(
                {"model": "qwen4moe", "max_tokens": 16, "messages": [{"role": "user", "content": oversized_prompt}]}
            )
            self.assertIn(st_over, (400, 413, 503))
            self.assertNotEqual(st_over, 500)
            self.assertIn("context", json.loads(raw_over.decode("utf-8"))["error"]["message"])

            # Engine process must still be alive and idle.
            assert h.engine is not None
            self.assertTrue(h.engine.is_running)
            self.assertTrue(h.wait_idle_slots(timeout=5.0))

    def test_engine_protocol_malformed_gen_lines_return_err_without_crash(self) -> None:
        with tempfile.TemporaryDirectory(prefix="maya-malformed-") as tmp:
            script = Path(tmp) / "mock_engine.py"
            script.write_text(CORPUS_MOCK_ENGINE_SCRIPT, encoding="utf-8")
            with EngineProcess(
                [sys.executable, str(script), "--max-context", "64"],
                env={"MOCK_MAX_CONTEXT": "64", "MOCK_TOK_DELAY": "0.0"},
                parallel=1,
                ready_timeout=10.0,
            ) as eng:
                # 1. Prompt exceeding context window via GenerationRequest.
                sh_over = eng.generate(GenerationRequest(prompt_ids=list(range(10, 75)), max_new=8))
                evs_over = list(sh_over.iter_events(timeout=5.0))
                self.assertTrue(any(e.kind == "err" and "do not fit the context" in (e.error or "") for e in evs_over))

                # 2. Direct malformed wire lines (negative max_new, bad ids, nan temperature, missing fields).
                bad_lines = [
                    "GEN -5 100,101",
                    "GEN 0 100,101",
                    "GEN 999999 100,101",
                    "GEN 10",
                    "GEN 10 not_an_id,101",
                    "GEN 10 temperature=nan 100,101",
                    "GEN 10 temperature=inf 100,101",
                ]
                for raw_line in bad_lines:
                    slot_id, rid, handle = eng._acquire_slot(2, timeout=5.0)
                    _ = slot_id
                    eng._write_line(raw_line)
                    evs = list(handle.iter_events(timeout=5.0))
                    self.assertTrue(
                        any(e.kind == "err" for e in evs),
                        f"expected ERR for malformed line {raw_line!r}, got {evs}",
                    )
                    self.assertTrue(eng.is_running, f"engine crashed on {raw_line!r}")

                # Immediate healthy GEN after all malformed inputs.
                sh_ok = eng.generate(GenerationRequest(prompt_ids=[100], max_new=8))
                toks = [e.token_id for e in sh_ok.iter_events(timeout=5.0) if e.kind == "tok"]
                self.assertEqual(toks, [100, 101, 102, VOCAB_EOS])


class TestCorpusCategory6TightVRAM(unittest.TestCase):
    """Category 6: Graceful headroom clamping, queueing, and actionable low-VRAM refusal."""

    def test_tight_vram_headroom_clamping_and_queueing(self) -> None:
        # Budget 6144 MiB (< 12288 MiB threshold) clamps context to 512 and parallel to 2.
        with CutoverServerHarness(
            model_id="hy4",
            parallel=4,
            max_context=4096,
            vram_budget_mib=6144,
            tok_delay=0.01,
        ) as h:
            assert h.engine is not None
            self.assertEqual(h.engine.max_context, 512)
            self.assertEqual(h.engine.parallel, 2)
            self.assertEqual(h.engine.info.get("clamped_context"), 1)

            # 4 concurrent requests against clamped parallel=2 must queue cleanly with 0 corruption.
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futs = [
                    pool.submit(
                        h.post_chat,
                        {
                            "model": "hy4",
                            "max_tokens": 12,
                            "messages": [{"role": "user", "content": f"__TRIG_SLOT_ECHO__ {tag}"}],
                        },
                    )
                    for tag in ("A", "B", "C", "D")
                ]
                for tag, fut in zip(("A", "B", "C", "D"), futs):
                    code, _, raw = fut.result(timeout=15.0)
                    self.assertEqual(code, 200)
                    txt = json.loads(raw.decode("utf-8"))["choices"][0]["message"]["content"]
                    self.assertIn(tag * 3, txt)

            # Request exceeding clamped 512-token context is refused cleanly (never silently corrupted).
            big_prompt = " ".join(f"p{i}" for i in range(520))
            st_clamp, _, raw_clamp = h.post_chat(
                {"model": "hy4", "max_tokens": 16, "messages": [{"role": "user", "content": big_prompt}]}
            )
            self.assertIn(st_clamp, (400, 413, 503))
            self.assertIn("512", json.loads(raw_clamp.decode("utf-8"))["error"]["message"])

    def test_tight_vram_actionable_refusal_and_slot_busy_timeout(self) -> None:
        with CutoverServerHarness(
            model_id="nemochonk",
            parallel=1,
            max_context=1024,
            vram_budget_mib=4096,
            tok_delay=0.025,
        ) as h:
            # 6a. Actionable VRAM refusal names budget and concrete mitigation flags.
            st, _, raw = h.post_chat(
                {
                    "model": "nemochonk",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "__TRIG_VRAM_REFUSE__"}],
                }
            )
            self.assertEqual(st, 503)
            msg = json.loads(raw.decode("utf-8"))["error"]["message"]
            self.assertIn("VRAM budget", msg)
            self.assertIn("--max-context", msg)
            self.assertIn("--kv", msg)

            # 6b. Tight slot_timeout when single slot is busy raises EngineBusyError cleanly.
            assert h.engine is not None
            busy_h = h.engine.generate(GenerationRequest(prompt_ids=[TOK_TRIG_SLOW_STREAM], max_new=30))
            try:
                with self.assertRaises(EngineBusyError):
                    h.engine.generate(GenerationRequest(prompt_ids=[100], max_new=4), slot_timeout=0.05)
            finally:
                busy_h.stop()
                self.assertTrue(busy_h.finished.wait(timeout=5.0))
            self.assertEqual(h.engine.active_slot_count, 0)


class TestCorpusCategory7CleanFollowupRecovery(unittest.TestCase):
    """Category 7: Immediate healthy follow-up with exact output after EVERY failure mode."""

    def _assert_healthy_canary(self, h: CutoverServerHarness, label: str) -> None:
        self.assertTrue(h.wait_idle_slots(timeout=5.0), f"slot not idle after {label}")
        code, _, raw = h.post_chat(
            {
                "model": h.model_id,
                "max_tokens": 16,
                "temperature": 0.0,
                "messages": [{"role": "user", "content": f"canary after {label}"}],
            }
        )
        self.assertEqual(code, 200, f"canary failed after {label}: {code} {raw[:160]!r}")
        obj = json.loads(raw.decode("utf-8"))
        self.assertEqual(obj["choices"][0]["message"]["content"], "Canary OK", f"wrong canary output after {label}")
        self.assertEqual(obj["choices"][0]["finish_reason"], "stop")

    def test_recovery_matrix_after_every_failure_mode(self) -> None:
        with CutoverServerHarness(model_id="ds4", parallel=2, max_context=256, tok_delay=0.015) as h:
            # 1. After late backend error (streaming SSE).
            st1, _, _ = h.post_chat(
                {"model": "ds4", "stream": True, "max_tokens": 16, "messages": [{"role": "user", "content": "__TRIG_LATE_ERR__"}]}
            )
            self.assertEqual(st1, 200)
            self._assert_healthy_canary(h, "late_backend_error")

            # 2. After late OOM error (non-streaming).
            st2, _, _ = h.post_chat(
                {"model": "ds4", "stream": False, "max_tokens": 16, "messages": [{"role": "user", "content": "__TRIG_LATE_OOM__"}]}
            )
            self.assertEqual(st2, 503)
            self._assert_healthy_canary(h, "late_oom_error")

            # 3. After mid-stream client disconnect cancel.
            _disconnect_mid_sse_stream(
                h.host,
                h.port,
                "/v1/chat/completions",
                {"model": "ds4", "stream": True, "max_tokens": 40, "messages": [{"role": "user", "content": "__TRIG_SLOW__"}]},
                read_chunks=2,
            )
            self._assert_healthy_canary(h, "client_cancel")

            # 4. After malformed JSON input.
            st4, _, _ = h.post_chat(None, raw_body=b"{broken")
            self.assertEqual(st4, 400)
            self._assert_healthy_canary(h, "malformed_json")

            # 5. After oversized context prompt.
            big = " ".join(f"tok{i}" for i in range(300))
            st5, _, _ = h.post_chat(
                {"model": "ds4", "max_tokens": 16, "messages": [{"role": "user", "content": big}]}
            )
            self.assertIn(st5, (400, 413, 503))
            self._assert_healthy_canary(h, "oversized_prompt")

            # 6. After tight VRAM refusal.
            st6, _, _ = h.post_chat(
                {"model": "ds4", "max_tokens": 16, "messages": [{"role": "user", "content": "__TRIG_VRAM_REFUSE__"}]}
            )
            self.assertEqual(st6, 503)
            self._assert_healthy_canary(h, "tight_vram_refusal")

    def test_dual_mode_corpus_runner_passes_all_six_models(self) -> None:
        for mid in LAUNCH_MODELS:
            with CutoverServerHarness(model_id=mid, parallel=4, tok_delay=0.005) as h:
                outcomes = run_corpus_against_target(h)
                self.assertEqual(len(outcomes), 5)
                for oc in outcomes:
                    self.assertTrue(oc.passed, f"{mid}/{oc.category} failed: {oc.detail}")

    def test_live_url_cli_mode_end_to_end(self) -> None:
        with CutoverServerHarness(model_id="qwen4moe", parallel=4, tok_delay=0.008) as h:
            url = f"http://{h.host}:{h.port}"
            with tempfile.TemporaryDirectory(prefix="maya-livecli-") as tmp:
                out_json = Path(tmp) / "live_report.json"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = _run_live_cli(["--live-url", url, "--models", "qwen4moe", "--json-out", str(out_json)])
                self.assertEqual(rc, 0, buf.getvalue())
                rep = json.loads(out_json.read_text(encoding="utf-8"))
                self.assertTrue(rep["passed"])
                self.assertEqual(rep["mode"], "live_url")
                self.assertEqual(rep["passed_checks"], rep["total_checks"])


# ---------------------------------------------------------------------------
# Unit Test Suite: Alternating --bench --compare Parity Gate (tools/cutover_bench_gate.py)
# ---------------------------------------------------------------------------


class TestAlternatingBenchGate(unittest.TestCase):
    """Comprehensive tests for tools/cutover_bench_gate.py."""

    def test_abba_and_abab_alternation_ordering(self) -> None:
        abba_2 = BG.build_alternating_schedule(2, pattern="abba")
        self.assertEqual(abba_2, [(0, "legacy"), (0, "core"), (1, "core"), (1, "legacy")])
        abba_4 = BG.build_alternating_schedule(4, pattern="abba")
        self.assertEqual(
            [side for _, side in abba_4],
            ["legacy", "core", "core", "legacy", "legacy", "core", "core", "legacy"],
        )

        abab_3 = BG.build_alternating_schedule(3, pattern="abab")
        self.assertEqual(
            [side for _, side in abab_3],
            ["legacy", "core", "legacy", "core", "legacy", "core"],
        )

        self.assertTrue(BG.is_valid_alternating_order(["legacy", "core", "core", "legacy"], pattern="abba"))
        self.assertFalse(BG.is_valid_alternating_order(["legacy", "legacy", "core", "core"], pattern="abba"))
        self.assertFalse(BG.is_valid_alternating_order(["legacy", "core", "legacy", "core"], pattern="abba"))
        self.assertTrue(BG.is_valid_alternating_order(["legacy", "core", "legacy", "core"], pattern="abab"))

    def test_strict_per_cell_failure_when_aggregate_mean_exceeds_100pct(self) -> None:
        # 5 cells well above 100% (~119% each -> mean ~115.6%) + 1 regressed cell at 98.5%.
        # Gate MUST FAIL and print the exact regressed cell in BOTH Markdown and JSON!
        payload = {
            "pattern": "abba",
            "rounds": 2,
            "cells": [
                {
                    "model": "qwen4moe",
                    "cell_id": "p512",
                    "legacy_samples": [1000.0, 1000.0],
                    "core_samples": [1200.0, 1200.0],
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
                {
                    "model": "ik2",
                    "cell_id": "p4096",
                    "legacy_samples": [1000.0, 1000.0],
                    "core_samples": [1190.0, 1190.0],
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
                {
                    "model": "nemochonk",
                    "cell_id": "p32768",
                    "legacy_samples": [1000.0, 1000.0],
                    "core_samples": [1180.0, 1180.0],
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
                {
                    "model": "glm53",
                    "cell_id": "tg128_draft_off",
                    "legacy_samples": [100.0, 100.0],
                    "core_samples": [120.0, 120.0],
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
                {
                    "model": "ds4",
                    "cell_id": "tg128_draft_on",
                    "legacy_samples": [100.0, 100.0],
                    "core_samples": [118.0, 118.0],
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
                {
                    "model": "hy4",
                    "cell_id": "par4",
                    "legacy_samples": [200.0, 200.0],
                    "core_samples": [197.0, 197.0],  # 98.5% -> REGRESSION
                    "run_order": ["legacy", "core", "core", "legacy"],
                },
            ],
        }
        with tempfile.TemporaryDirectory(prefix="maya-gate-test-") as tmp:
            in_path = Path(tmp) / "input.json"
            json_out = Path(tmp) / "report.json"
            md_out = Path(tmp) / "report.md"
            in_path.write_text(json.dumps(payload), encoding="utf-8")

            buf_gate = io.StringIO()
            with contextlib.redirect_stdout(buf_gate):
                rc = BG.main(["--input-json", str(in_path), "--json-out", str(json_out), "--md-out", str(md_out)])
            self.assertEqual(rc, 1)

            rep = json.loads(json_out.read_text(encoding="utf-8"))
            md = md_out.read_text(encoding="utf-8")

            self.assertFalse(rep["passed"])
            self.assertGreater(rep["aggregate_mean_ratio"], 1.15)
            self.assertTrue(rep["aggregate_masked_regression"])
            self.assertEqual(rep["failed_cells"], 1)
            self.assertEqual(rep["failing_cells"][0]["model"], "hy4")
            self.assertEqual(rep["failing_cells"][0]["cell_id"], "par4")
            self.assertAlmostEqual(rep["failing_cells"][0]["parity_pct"], 98.5, places=2)

            self.assertIn("## Failing Cells", md)
            self.assertIn("`hy4` / `par4`", md)
            self.assertIn("98.50%", md)
            self.assertIn("**FAIL**", md)

    def test_boundary_fail_closed_and_token_mismatch(self) -> None:
        cell = BG.DEFAULT_CELL_MAP["tg128_draft_off"]

        # Exact 100.0% passes.
        ok = BG.evaluate_cell(
            "qwen4moe",
            cell,
            [100.0, 100.0],
            [100.0, 100.0],
            min_ratio=1.00,
            pattern="abba",
            run_order=["legacy", "core", "core", "legacy"],
            legacy_tokens=[1, 2, 3],
            core_tokens=[1, 2, 3],
        )
        self.assertTrue(ok.passed)

        # 99.9% fails under default min_ratio=1.00.
        low = BG.evaluate_cell("qwen4moe", cell, [1000.0, 1000.0], [999.0, 999.0], min_ratio=1.00)
        self.assertFalse(low.passed)

        # Non-finite / zero / missing samples fail closed.
        for bad_core in ([], [0.0, 0.0], [float("nan"), 100.0], [float("inf"), 100.0]):
            res = BG.evaluate_cell("ik2", cell, [100.0, 100.0], bad_core)
            self.assertFalse(res.passed, f"expected fail-closed for core={bad_core!r}")

        # Greedy token mismatch fails even when core is faster.
        mismatch = BG.evaluate_cell(
            "glm53",
            cell,
            [100.0, 100.0],
            [130.0, 130.0],
            legacy_tokens=[1, 2, 3],
            core_tokens=[1, 2, 999],
        )
        self.assertFalse(mismatch.passed)
        self.assertFalse(mismatch.tokens_match)
        self.assertTrue(any("token mismatch" in f for f in mismatch.failures))

        # Out-of-scope model raises ValueError.
        for oos in ("mm3", "ling", "qwen38", "glm53-744b", "ik2-small"):
            with self.assertRaises(ValueError):
                BG.normalize_launch_model(oos)

    def test_live_config_subprocess_runner_abba_order_and_cold_env(self) -> None:
        observed_calls: List[Tuple[str, str, str, str]] = []

        def fake_runner(cmd: Sequence[str], env: Mapping[str, str]) -> Tuple[int, str, str]:
            self.assertEqual(env.get("MAYA_PROFILE_RESET"), "1")
            self.assertEqual(env.get("MAYA_Q4_NO_REUSE"), "1")
            side = env["MAYA_BENCH_SIDE"]
            model = env["MAYA_BENCH_MODEL"]
            cell = env["MAYA_BENCH_CELL"]
            observed_calls.append((model, cell, side, cmd[0]))
            # Exercise JSON, DONE, and text output formats across cells.
            if cell == "p512":
                tps = 1520.0 if side == "core" else 1480.0
                return 0, json.dumps({"prefill_tps": tps, "tokens": [10, 20, 30]}) + "\n", ""
            if cell == "tg128_draft_off":
                # DONE produced prompt prompt_ms decode_ms finish
                dec_ms = 1200.0 if side == "core" else 1280.0
                return 0, f"DONE 128 128 50.0 {dec_ms:.1f} stop 0 0 0 0 0\n", ""
            tps = 225.0 if side == "core" else 210.0
            return 0, f"decode: {tps:.2f} tok/s\n", ""

        cfg = {
            "rounds": 2,
            "pattern": "abba",
            "cells": ["p512", "tg128_draft_off", "par4"],
            "models": [
                {
                    "model": m,
                    "legacy_cmd": ["legacy-bin", "--model", "{model}", "--cell", "{cell_id}"],
                    "core_cmd": ["core-bin", "--model", "{model}", "--cell", "{cell_id}"],
                }
                for m in LAUNCH_MODELS
            ],
        }
        report = BG.run_live_config(cfg, runner=fake_runner, require_all_models=True)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.models_evaluated), 6)
        self.assertEqual(len(report.cells), 18)

        # Verify every single (model, cell) ran in exact ABBA order (legacy, core, core, legacy).
        for idx in range(0, len(observed_calls), 4):
            chunk = [c[2] for c in observed_calls[idx : idx + 4]]
            self.assertEqual(chunk, ["legacy", "core", "core", "legacy"])

    def test_dry_run_and_selftest_cli(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(BG.main(["--selftest"]), 0)
        with tempfile.TemporaryDirectory(prefix="maya-dry-") as tmp:
            j_out = Path(tmp) / "dry.json"
            m_out = Path(tmp) / "dry.md"
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc = BG.main(["--dry-run", "--require-all-models", "--json-out", str(j_out), "--md-out", str(m_out)])
            self.assertEqual(rc, 0)
            rep = json.loads(j_out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertEqual(rep["models_evaluated"], list(LAUNCH_MODELS))
            self.assertEqual(rep["total_cells"], 6 * len(BG.DEFAULT_WORKLOAD_CELLS))
            md = m_out.read_text(encoding="utf-8")
            self.assertNotIn("\u2014", md)
            self.assertNotIn("\u2013", md)


# ---------------------------------------------------------------------------
# Live-server / live-binary CLI runner entry point
# ---------------------------------------------------------------------------


def _run_live_cli(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(
        description="Run H42a cutover functional corpus against a live HTTP server or live maya-core binary."
    )
    ap.add_argument("--live-url", default=os.environ.get("MAYA_CUTOVER_LIVE_URL", ""), help="Running server base URL")
    ap.add_argument("--engine-bin", default=os.environ.get("MAYA_CUTOVER_ENGINE_BIN", ""), help="Path to maya-core binary")
    ap.add_argument("--model-config", default=os.environ.get("MAYA_CUTOVER_MODEL_CONFIG", ""), help="JSON mapping model_id -> model_path")
    ap.add_argument("--models", default=os.environ.get("MAYA_CUTOVER_MODELS", ",".join(LAUNCH_MODELS)), help="Comma-separated models")
    ap.add_argument("--parallel", type=int, default=4, help="Parallel slot count for live binary mode")
    ap.add_argument("--max-context", type=int, default=4096, help="Context size for live binary mode")
    ap.add_argument("--api-key", default=os.environ.get("MAYA_CUTOVER_API_KEY", ""), help="Optional bearer API key")
    ap.add_argument("--json-out", type=Path, help="Optional path to write JSON corpus report")
    ns = ap.parse_args(list(argv))

    models = [BG.normalize_launch_model(m) for m in ns.models.split(",") if m.strip()]
    model_paths: Dict[str, Path] = {}
    if ns.model_config:
        cfg_obj = json.loads(Path(ns.model_config).read_text(encoding="utf-8"))
        for k, v in cfg_obj.items():
            model_paths[BG.normalize_launch_model(k)] = Path(v)

    all_outcomes: List[CorpusCheckOutcome] = []
    for mid in models:
        if ns.live_url:
            harness = CutoverServerHarness(
                model_id=mid,
                live_url=ns.live_url,
                api_key=ns.api_key or None,
            )
        elif ns.engine_bin:
            if mid not in model_paths:
                all_outcomes.append(
                    CorpusCheckOutcome(mid, "startup", False, f"no model_path configured for {mid}")
                )
                continue
            harness = CutoverServerHarness(
                model_id=mid,
                parallel=ns.parallel,
                max_context=ns.max_context,
                engine_bin=Path(ns.engine_bin),
                model_path=model_paths[mid],
                api_key=ns.api_key or None,
            )
        else:
            harness = CutoverServerHarness(model_id=mid, parallel=ns.parallel)

        with harness as h:
            all_outcomes.extend(run_corpus_against_target(h))

    passed = all(o.passed for o in all_outcomes)
    report = {
        "schema": 1,
        "mode": "live_url" if ns.live_url else ("live_binary" if ns.engine_bin else "mock"),
        "passed": passed,
        "total_checks": len(all_outcomes),
        "passed_checks": sum(1 for o in all_outcomes if o.passed),
        "outcomes": [o.to_dict() for o in all_outcomes],
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if ns.json_out is not None:
        ns.json_out.parent.mkdir(parents=True, exist_ok=True)
        ns.json_out.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0 if passed else 1


if __name__ == "__main__":
    live_flags = {"--live-url", "--engine-bin", "--model-config", "--models", "--json-out"}
    if any(arg.split("=", 1)[0] in live_flags for arg in sys.argv[1:]):
        raise SystemExit(_run_live_cli(sys.argv[1:]))
    unittest.main()
